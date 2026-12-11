"""IBiRNN - imaginary bidirectional RNN, version 2 (NEW program/label).

Same idea as cbirnn_model: imaginary values mark UNKNOWN entries (at most one
masked scalar per instance in training; many per batch allowed), and the
network only emits real, positive numbers. Existing programs are unmodified.

NEW architecture requested 2026-12-04:
- TWICE the neurons per layer (hidden_dim 32 vs the original 16).
- Leaky-ReLU neurons, each pre-labelled REAL or IMAGINARY before training:
    * input is complex; every neuron takes in BOTH the real and imaginary
      parts (pre-activation u = Re(s) + Im(s) of its weighted sum s),
    * the leaky-ReLU output is then emitted as a real number for real-type
      neurons and as a purely imaginary number for imaginary-type neurons.
- The LAST layer it interacts with makes all imaginary numbers usable by
  taking their MAGNITUDE (so the readout is real and non-negative).
- Normalization layers normalize by:
    1. shifting: subtract the lowest REAL number among the inputs from all
       input values,
    2. scaling: divide by the sum of the MAGNITUDES of all shifted inputs.
- Kept standards: constrained weights (sign * magnitude in [0.5, 2.0]),
  the inverse-multiplication relationship (backward cell weights kept at
  -1 / forward weights every forward pass), bidirectional per-timestep
  readout, and the imaginary-unknown masking rule.
"""
from __future__ import annotations

import torch
from torch import nn


# ----- constraints (same standards as the original) ---------------------------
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
    """Real constrained weights; complex inputs flow through both parts."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True, init: float = 1.0):
        super().__init__()
        self.weight_param = ConstrainedParameter((out_features, in_features), init=init)
        self.bias_param = ConstrainedParameter((out_features,), init=init) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight_param()
        bias = self.bias_param() if self.bias_param is not None else None
        if torch.is_complex(x):
            real = torch.nn.functional.linear(x.real, weight, bias)
            imag = torch.nn.functional.linear(x.imag, weight)
            return torch.complex(real, imag)
        return torch.nn.functional.linear(x, weight, bias)


def enforce_negative_reciprocal_(forward_module: nn.Module, backward_module: nn.Module) -> None:
    """Inverse-multiplication relationship: w_bwd = -1 / w_fwd (kept standard)."""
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


def _as_complex(x: torch.Tensor) -> torch.Tensor:
    if torch.is_complex(x):
        return x
    return torch.complex(x, torch.zeros_like(x))


# ----- NEW normalization ------------------------------------------------------
class NormLayerI(nn.Module):
    """Normalize complex vectors by:
    1. shifting: subtract the lowest REAL part among the inputs from all values
       (a real shift, so only real parts move),
    2. scaling: divide by the sum of the MAGNITUDES of all shifted inputs.
    If it is the final layer interaction, imaginary numbers are made usable by
    taking their magnitude (output becomes real, non-negative)."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, final_layer: bool = False) -> torch.Tensor:
        z = _as_complex(x)
        lowest_real = z.real.min(dim=-1, keepdim=True).values
        shifted = z - torch.complex(lowest_real, torch.zeros_like(lowest_real))
        denom = shifted.abs().sum(dim=-1, keepdim=True)
        # all-zero guard (same spirit as the original): fall back to ones
        shifted = torch.where(denom <= self.eps,
                              shifted + torch.complex(torch.ones_like(z.real),
                                                      torch.zeros_like(z.real)),
                              shifted)
        denom = shifted.abs().sum(dim=-1, keepdim=True).clamp_min(self.eps)
        normed = shifted / denom
        if final_layer:
            return normed.abs()
        return normed


# ----- NEW typed leaky-ReLU layer ---------------------------------------------
class TypedLeakyLayer(nn.Module):
    """Constrained linear + leaky ReLU with pre-labelled neuron types.

    Every neuron takes in both input parts (u = Re(s) + Im(s) of its weighted
    sum); after the leaky ReLU, REAL-type neurons output real numbers and
    IMAGINARY-type neurons output purely imaginary numbers. Types alternate
    (even index = real, odd index = imaginary), chosen before training and
    fixed. Slopes follow the original dual-slope parametric-leaky standard."""

    def __init__(self, width: int):
        super().__init__()
        self.linear = ConstrainedLinear(width, width, bias=True, init=1.0)
        self.pos_slope = ConstrainedParameter((1,), init=1.0)
        self.neg_slope = ConstrainedParameter((1,), init=0.5)
        is_imag = torch.zeros(width, dtype=torch.bool)
        is_imag[1::2] = True  # odd-indexed neurons are the imaginary ones
        self.register_buffer("is_imag", is_imag)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.linear(_as_complex(x))
        u = s.real + s.imag  # takes in both inputs
        pos = self.pos_slope().abs().clamp_min(0.5)
        neg = self.neg_slope().abs().clamp_min(0.5)
        a = torch.where(u >= 0, pos * u, neg * u)  # leaky ReLU
        zeros = torch.zeros_like(a)
        real_out = torch.complex(a, zeros)
        imag_out = torch.complex(zeros, a)
        return torch.where(self.is_imag, imag_out, real_out)


class SandwichedBlockI(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm_in = NormLayerI()
        self.comp = TypedLeakyLayer(width)
        self.norm_out = NormLayerI()

    def forward(self, x: torch.Tensor, final_norm: bool = False) -> torch.Tensor:
        y = self.norm_in(x, final_layer=False)
        y = self.comp(y)
        return self.norm_out(y, final_layer=final_norm)


# ----- model ------------------------------------------------------------------
class DirectionalCellI(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_blocks: int):
        super().__init__()
        assert num_blocks % 2 == 1, "num_blocks must be odd"
        self.in_proj = ConstrainedLinear(input_dim + hidden_dim, hidden_dim, bias=True, init=1.0)
        self.blocks = nn.ModuleList([SandwichedBlockI(hidden_dim) for _ in range(num_blocks)])
        self.out_proj = ConstrainedLinear(hidden_dim, hidden_dim, bias=True, init=1.0)

    def step(self, x_t: torch.Tensor, h_prev: torch.Tensor, final_norm: bool = False) -> torch.Tensor:
        z = torch.cat([_as_complex(x_t), _as_complex(h_prev)], dim=-1)
        h = self.in_proj(z)
        for idx, block in enumerate(self.blocks):
            h = block(h, final_norm=final_norm and idx == len(self.blocks) - 1)
        return self.out_proj(_as_complex(h))


class IBiRNN(nn.Module):
    """Imaginary BiRNN v2: complex states throughout; the readout is the last
    layer it interacts with, so it makes all imaginary numbers usable by
    taking their magnitude -> outputs are REAL and POSITIVE."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 32, num_blocks: int = 3):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.fwd = DirectionalCellI(input_dim, hidden_dim, num_blocks)
        self.bwd = DirectionalCellI(input_dim, hidden_dim, num_blocks)
        self.readout = ConstrainedLinear(2 * hidden_dim, output_dim, bias=True, init=1.0)
        self._sync_reciprocal()

    def _sync_reciprocal(self) -> None:
        enforce_negative_reciprocal_(self.fwd, self.bwd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq, input_dim), real or complex.
        Returns per-timestep magnitudes (batch, seq, output_dim), real >= 0."""
        self._sync_reciprocal()
        bsz, seq_len, _ = x.shape
        h_f = torch.zeros(bsz, self.hidden_dim, dtype=torch.complex64)
        h_b = torch.zeros(bsz, self.hidden_dim, dtype=torch.complex64)
        f_states = []
        for t in range(seq_len):
            h_f = self.fwd.step(x[:, t, :], h_f)
            f_states.append(h_f)
        b_states = [None] * seq_len
        for t in range(seq_len - 1, -1, -1):
            h_b = self.bwd.step(x[:, t, :], h_b)
            b_states[t] = h_b
        outs = []
        for t in range(seq_len):
            joint = torch.cat([_as_complex(f_states[t]), _as_complex(b_states[t])], dim=-1)
            # last layer: magnitude makes all imaginary numbers possible
            outs.append(self.readout(joint).abs())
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
