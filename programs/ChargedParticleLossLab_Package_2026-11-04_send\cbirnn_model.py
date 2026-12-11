"""CBiRNN - copy of the original done_done bidirectional RNN with a NEW LABEL.

VERBATIM original design and activation functions (ConstrainedParameter /
ConstrainedLinear, NormLayerG shift-positive normalization, CompLayerG
dual-slope leaky-parametric unit, SandwichedBlock, DirectionalCell,
negative-reciprocal forward/backward synchronization). Source: the
rnn_controller_handoff_nov26send_V2 done_done package. Existing programs are
NOT modified; this file is a standalone copy.

Only additions (no design changes):
- dtype plumbing so COMPLEX inputs flow in either direction (ConstrainedLinear
  applies its real constrained weights to real and imaginary parts; the
  original NormLayerG already contains the complex-surrogate handling, which
  is the original mechanism for imaginary "unknown" values).
- Outputs may occasionally be negative from the readout; per design this is
  handled by the normalization layers and by downstream clamping in the
  weight policy (no extra activation added).
- Convention: an imaginary value replaces a real one and means "unknown";
  at most ONE scalar per instance is masked in training (many per batch OK).
"""
from __future__ import annotations

import torch
from torch import nn


# ----- constraints.py (original) ---------------------------------------------
def _constrain_signed(raw_mag: torch.Tensor, raw_sign: torch.Tensor) -> torch.Tensor:
    mag = 0.5 + 1.5 * torch.sigmoid(raw_mag)
    sign = torch.where(raw_sign >= 0, torch.ones_like(raw_sign), -torch.ones_like(raw_sign))
    return sign * mag


class ConstrainedParameter(nn.Module):
    def __init__(self, shape: tuple[int, ...], init: float = 1.0):
        super().__init__()
        if abs(init) < 0.5:
            init = 0.5 if init >= 0 else -0.5
        if abs(init) > 2.0:
            init = 2.0 if init >= 0 else -2.0
        init_sign = 1.0 if init >= 0 else -1.0
        init_mag = max(0.5, min(2.0, abs(init)))
        p = (init_mag - 0.5) / 1.5
        p = min(max(p, 1e-4), 1 - 1e-4)
        raw_mag_init = torch.log(torch.tensor(p / (1 - p), dtype=torch.float32))
        self.raw_mag = nn.Parameter(raw_mag_init.expand(*shape).clone())
        self.raw_sign = nn.Parameter(torch.full(shape, 3.0 * init_sign, dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return _constrain_signed(self.raw_mag, self.raw_sign)


class ConstrainedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, init: float = 1.0):
        super().__init__()
        self.weight_param = ConstrainedParameter((out_features, in_features), init=init)
        self.bias_param = ConstrainedParameter((out_features,), init=init) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight_param()
        bias = self.bias_param() if self.bias_param is not None else None
        if torch.is_complex(x):
            # complex plumbing only: real constrained weights applied to both parts
            real = torch.nn.functional.linear(x.real, weight, bias)
            imag = torch.nn.functional.linear(x.imag, weight)
            return torch.complex(real, imag)
        return torch.nn.functional.linear(x, weight, bias)


def enforce_negative_reciprocal_(forward_module: nn.Module, backward_module: nn.Module) -> None:
    with torch.no_grad():
        for (_, p_f), (_, p_b) in zip(forward_module.named_parameters(), backward_module.named_parameters()):
            if p_f.shape != p_b.shape:
                continue
            source = p_f.detach().clamp(min=-2.0, max=2.0)
            source = torch.where(source.abs() < 0.5, 0.5 * source.sign().masked_fill(source == 0, 1.0), source)
            recip = -(1.0 / source)
            recip = torch.where((recip.abs() < 0.5) & (recip != 0), 0.5 * recip.sign(), recip)
            recip = recip.clamp(min=-2.0, max=2.0)
            p_b.copy_(recip)


# ----- layers.py (original) ---------------------------------------------------
class NormLayerG(nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def _surrogate_real(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.is_complex(x):
            imag_mask = torch.zeros_like(x, dtype=torch.bool)
            return x, imag_mask
        if x.dtype not in (torch.complex64, torch.complex128):
            raise TypeError(f"Unsupported complex dtype: {x.dtype}")
        real = x.real
        imag_mask = x.imag.abs() > self.eps
        if imag_mask.any():
            other = torch.where(imag_mask, torch.nan, real)
            avg = torch.nanmean(other, dim=-1, keepdim=True)
            avg = torch.nan_to_num(avg, nan=1.0)
            surrogate = torch.where(imag_mask, avg.expand_as(real), real)
        else:
            surrogate = real
        return surrogate, imag_mask

    def forward(self, x: torch.Tensor, final_layer: bool = False) -> torch.Tensor:
        if x.device.type not in ("cpu", "cuda", "mps"):
            raise ValueError(f"Unsupported device type: {x.device.type}")
        surrogate, imag_mask = self._surrogate_real(x)
        min_vals = surrogate.min(dim=-1, keepdim=True).values
        shift = torch.where(min_vals <= 0, -min_vals + self.eps, torch.zeros_like(min_vals))
        shifted = surrogate + shift
        all_zero = shifted.abs().sum(dim=-1, keepdim=True) <= self.eps
        shifted = torch.where(all_zero, shifted + 1.0, shifted)
        denom = shifted.sum(dim=-1, keepdim=True).clamp_min(self.eps)
        normed = shifted / denom

        if torch.is_complex(x):
            imag_output = torch.complex(torch.zeros_like(normed), normed)
            real_output = torch.complex(normed, torch.zeros_like(normed))
            merged = torch.where(imag_mask, imag_output, real_output)
            if final_layer:
                return merged.abs()
            return merged
        return normed.abs() if final_layer else normed


class CompLayerG(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.linear = ConstrainedLinear(width, width, bias=True, init=1.0)
        self.pos_slope = ConstrainedParameter((1,), init=1.0)
        self.neg_slope = ConstrainedParameter((1,), init=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.linear(x)
        pos = self.pos_slope().abs().clamp_min(0.5)
        neg = self.neg_slope().abs().clamp_min(0.5)
        return torch.where(z >= 0, pos * z, neg * z)


class SandwichedBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm_in = NormLayerG()
        self.comp = CompLayerG(width)
        self.norm_out = NormLayerG()

    def forward(self, x: torch.Tensor, final_norm: bool = False) -> torch.Tensor:
        y = self.norm_in(x, final_layer=False)
        if torch.is_complex(y):
            y = y.real
        y = self.comp(y)
        return self.norm_out(y, final_layer=final_norm)


# ----- model.py (original) ----------------------------------------------------
class DirectionalCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_blocks: int):
        super().__init__()
        assert num_blocks % 2 == 1, "num_blocks must be odd"
        self.in_proj = ConstrainedLinear(input_dim + hidden_dim, hidden_dim, bias=True, init=1.0)
        self.blocks = nn.ModuleList([SandwichedBlock(hidden_dim) for _ in range(num_blocks)])
        self.out_proj = ConstrainedLinear(hidden_dim, hidden_dim, bias=True, init=1.0)

    def step(self, x_t: torch.Tensor, h_prev: torch.Tensor, final_norm: bool = False) -> torch.Tensor:
        # dtype plumbing only: promote both to complex if either is complex
        if torch.is_complex(x_t) and not torch.is_complex(h_prev):
            h_prev = torch.complex(h_prev, torch.zeros_like(h_prev))
        elif torch.is_complex(h_prev) and not torch.is_complex(x_t):
            x_t = torch.complex(x_t, torch.zeros_like(x_t))
        z = torch.cat([x_t, h_prev], dim=-1)
        h = self.in_proj(z)
        for idx, block in enumerate(self.blocks):
            h = block(h, final_norm=final_norm and idx == len(self.blocks) - 1)
            if torch.is_complex(h):
                h = h.real
        return self.out_proj(h)


class CBiRNN(nn.Module):
    """New label for the original ConfigurableBiRNN (per-timestep outputs)."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 16, num_blocks: int = 3):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.fwd = DirectionalCell(input_dim, hidden_dim, num_blocks)
        self.bwd = DirectionalCell(input_dim, hidden_dim, num_blocks)
        self.readout = ConstrainedLinear(2 * hidden_dim, output_dim, bias=True, init=1.0)
        self._sync_reciprocal()

    def _sync_reciprocal(self) -> None:
        enforce_negative_reciprocal_(self.fwd, self.bwd)

    def forward(self, x: torch.Tensor, final_layer: bool = True) -> torch.Tensor:
        """x: (batch, seq, input_dim), real or complex. Returns per-timestep
        readout (batch, seq, output_dim); occasional negatives are handled by
        the normalization layers / downstream clamping, per the original design."""
        self._sync_reciprocal()
        bsz, seq_len, _ = x.shape
        h_f = torch.zeros(bsz, self.hidden_dim, device=x.device if not torch.is_complex(x) else None)
        h_b = torch.zeros(bsz, self.hidden_dim)
        f_states = []
        for t in range(seq_len):
            h_f = self.fwd.step(x[:, t, :], h_f, final_norm=final_layer)
            f_states.append(h_f)
        b_states = [None] * seq_len
        for t in range(seq_len - 1, -1, -1):
            h_b = self.bwd.step(x[:, t, :], h_b, final_norm=final_layer)
            b_states[t] = h_b
        outs = []
        for t in range(seq_len):
            f_t, b_t = f_states[t], b_states[t]
            if torch.is_complex(f_t):
                f_t = f_t.real
            if torch.is_complex(b_t):
                b_t = b_t.real
            outs.append(self.readout(torch.cat([f_t, b_t], dim=-1)))
        return torch.stack(outs, dim=1)


UNKNOWN = complex(0.0, 1.0)  # purely imaginary marker meaning "unknown value"


def mask_one_scalar(seq: torch.Tensor, rng: torch.Generator, loss_slice: slice) -> tuple[torch.Tensor, int, int]:
    """Training rule: replace AT MOST ONE scalar per instance with the
    imaginary unknown marker. Returns (masked copy, time index, feature index)."""
    masked = seq.clone()
    t = int(torch.randint(0, seq.shape[0], (1,), generator=rng))
    j = int(torch.randint(loss_slice.start, loss_slice.stop, (1,), generator=rng))
    original = masked[t, j]
    masked[t, j] = torch.complex(torch.zeros_like(original.real), torch.ones_like(original.real))
    return masked, t, j
