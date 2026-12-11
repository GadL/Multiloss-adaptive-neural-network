"""done_done BiRNN controller study (ddrnn): loss-weight adjuster and/or
batch-size controller from rnn_controller_handoff_nov26send_V2, benchmarked in
8 configurations x 10 trials x 1000 epochs. Does NOT re-run prior experiments.

Outputs:
  ddrnn_study_20261126/ddrnn_results.csv   per-run rows
  ddrnn_study_20261126/STUDY_README.txt    exact description of every setup
  figures_ddrnn_20261126/                  readable figure sets
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
V2 = ROOT.parent / "rnn_controller_handoff_nov26send_V2" / "rnn_controller_handoff_nov26send_V2"
sys.path.insert(0, str(ROOT))
import run_experiments as rx  # noqa: E402
import readable_figures as rf  # noqa: E402

OUT_DIR = ROOT / "ddrnn_study_20261126"
FIG_ROOT = ROOT / "figures_ddrnn_20261126"
NOTIFY_DIR = Path(r"C:\Users\glich\Downloads\copy\notification_runtime")
PROJECT = "ChargedParticleLossLab"
TASK = "done_done BiRNN controller study"

TRIALS = 10
EPOCHS = 1000
SIM_SEED = 20261115
TRAIN_SEED_BASE = 20261126
HISTORY_WINDOW = 18          # same window convention as nn_adaptive: (3^2)*2
BATCH_CANDIDATES = [8, 16, 32, 64, 120]

CONFIGS = [
    {"name": "control_static_equal", "weights": "static_equal", "batch": "full"},
    {"name": "ddrnn_weights_eps02", "weights": "ddrnn", "eps": 0.02, "batch": "full"},
    {"name": "ddrnn_weights_eps10", "weights": "ddrnn", "eps": 0.10, "batch": "full"},
    {"name": "ddrnn_weights_blend_cyclic", "weights": "ddrnn_blend", "eps": 0.02, "batch": "full"},
    {"name": "batchctrl_only_greedy", "weights": "static_equal", "batch": "ctrl", "explore": 0.0},
    {"name": "batchctrl_only_explore", "weights": "static_equal", "batch": "ctrl", "explore": 0.15},
    {"name": "ddrnn_plus_batchctrl", "weights": "ddrnn", "eps": 0.02, "batch": "ctrl", "explore": 0.0},
    {"name": "nnadaptive_reference", "weights": "nn_adaptive", "batch": "full"},
]


def notify(event: str, message: str, priority: str = "normal", files: list[str] | None = None) -> None:
    cmd = [sys.executable, str(NOTIFY_DIR / "ai_notify.py"), event,
           "--project", PROJECT, "--task", TASK, "--message", message, "--priority", priority]
    for f in files or []:
        cmd += ["--file", f]
    env = dict(**__import__("os").environ, PYTHONPATH=str(NOTIFY_DIR))
    try:
        subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    except Exception:
        pass


def run_one(spec: dict, trial: int, data: dict) -> dict:
    import torch
    sys.path.insert(0, str(V2))
    from controllers import OriginalDoneDoneLossPredictor, BatchMetricRNN

    torch.manual_seed(TRAIN_SEED_BASE + trial)
    seed = TRAIN_SEED_BASE + trial
    seed_sequence = np.random.SeedSequence(seed)
    init_seed_seq, split_seed_seq, extra_seq = seed_sequence.spawn(3)
    init_rng = np.random.default_rng(init_seed_seq)
    split_rng = np.random.default_rng(split_seed_seq)
    ctrl_rng = np.random.default_rng(extra_seq)

    X, Y = data["X"], data["Y"]
    model = rx.MLPPredictor(in_dim=X.shape[1], hidden_dim=24, hidden_layers=4,
                            out_dim=Y.shape[1], rng=init_rng, init_scale=0.05)
    n_rows = X.shape[0]
    perm = split_rng.permutation(n_rows)
    val_count = int(np.clip(round(0.30 * n_rows), 1, n_rows - 1))
    vi = perm[:val_count]
    Xt, Yt = X[vi], Y[vi]
    mass_t, charge_t = data["mass"][vi], data["charge"][vi]
    v0_t, e0_t = data["v0"][vi], data["energy0"][vi]
    target_scale, B, dt_total = data["target_scale"], data["B"], data["dt_total"]
    pool = Xt.shape[0]

    # --- controllers ---------------------------------------------------------
    weight_mode = spec["weights"]
    eps = float(spec.get("eps", 0.02))
    window = int(spec.get("window", HISTORY_WINDOW))
    dd_lr = float(spec.get("dd_lr", 1e-2))
    blend = float(spec.get("blend", 0.35))
    cands_cfg = list(spec.get("candidates", BATCH_CANDIDATES))
    dd_model = None
    dd_opt = None
    if weight_mode in ("ddrnn", "ddrnn_blend"):
        dd_model = OriginalDoneDoneLossPredictor(loss_count=3)
        dd_opt = torch.optim.Adam(dd_model.parameters(), lr=dd_lr)
    nn_controller = None
    if weight_mode == "nn_adaptive":
        nn_controller = rx.NNAdaptiveWeightController(rng=np.random.default_rng(extra_seq))

    batch_mode = spec["batch"]
    explore = float(spec.get("explore", 0.0))
    # Batch-metric objective: "logM" (original) maximizes log(loss)*batch/time;
    # "throughput" (ThroughputRNN) maximizes loss*batch/time;
    # "lossrate" (LossRateRNN) maximizes loss/time.
    batch_metric = str(spec.get("batch_metric", "logM"))
    # Sine batch cycling ("sine"): batch(e) = round(floor + amp*(1 + sin(freq*e))),
    # shifted so it is always above zero; rounded; capped by the pool size.
    batch_amp = float(spec.get("batch_amp", 32.0))
    batch_freq = float(spec.get("batch_freq", 0.5))
    batch_floor = float(spec.get("batch_floor", 8.0))
    # Adaptive-frequency sine ("adaptive_sine"): the frequency itself adapts.
    # Bounds are tied to the training-data count: period in [2, pool] epochs,
    # i.e. f in [2*pi/pool, pi] rad/epoch; start at the geometric middle.
    # Rule: if loss increased or stayed ~the same, drift the frequency slowly in
    # the current direction (initially decreasing); if loss decreased, switch
    # direction, with momentum factor af_beta keeping part of the previous
    # motion. Updates are multiplicative: f <- clip(f*exp(v), f_min, f_max).
    af_beta = float(spec.get("af_beta", 0.5))
    af_step = float(spec.get("af_step", 0.05))
    af_tol = float(spec.get("af_tol", 0.0))
    af_start = str(spec.get("af_start", "middle"))  # middle | low | high
    # "probe3" (labels probe3high_*/probe3low_*): 6-epoch rounds - epochs 1-3
    # probe three different batch sizes; epochs 4-6 reuse the probe size whose
    # batch loss was highest (probe_pick="high") or lowest ("low"); repeat with
    # fresh probes (fixed triple, or random distinct sizes when probe_random).
    probe_sizes_cfg = [int(v) for v in spec.get("probe_sizes", [8, 32, 120])]
    probe_random = bool(spec.get("probe_random", False))
    probe_pick = str(spec.get("probe_pick", "high"))  # high | low | high_lpb (loss/batch)
    # Adaptation signal for adaptive_sine modes: "loss" (default) uses the full
    # total loss; "loss_per_batch" uses total loss divided by the batch size
    # used that epoch (highest loss per batch-example drives the frequency).
    af_signal = str(spec.get("af_signal", "loss"))
    # "adaptive_sine_mono" (label: asinemono): same as adaptive_sine, but a
    # candidate frequency update is applied ONLY if it preserves the current
    # direction of batch-size motion (still increasing or still decreasing);
    # otherwise the previous frequency and momentum are kept unchanged.
    bm_model = None
    bm_opt = None
    bm_feat_dim = 7  # loss, log loss, step/1000, w1, w2, w3, batch/pool
    if batch_mode == "ctrl":
        bm_model = BatchMetricRNN(input_dim=bm_feat_dim)
        bm_opt = torch.optim.Adam(bm_model.parameters(), lr=1e-2)
    bm_history: list[list[float]] = []
    bm_targets: list[float] = []

    def bounded_policy(pred_losses: "torch.Tensor") -> np.ndarray:
        pl = pred_losses.clamp_min(0.0)
        if bool((pl <= 0.0).all()):
            return np.full(3, 1.0 / 3.0)
        k = pl.shape[-1]
        e = min(eps, 1.0 / k)
        w = torch.full_like(pl, e)
        w[pl.argmax(-1)] += 1.0 - e * k
        w = (w / w.sum()).detach().numpy().astype(float)
        return rx.project_nonnegative_simplex(w)

    current = np.full(3, 1.0 / 3.0)
    weights_hist: list[np.ndarray] = []
    rmse_h: list[float] = []
    mae_h: list[float] = []
    phys_h: list[float] = []
    total_h: list[float] = []
    acc_h: list[float] = []
    batch_sizes: list[int] = []
    epoch_times: list[float] = []

    # adaptive-frequency sine state
    af_fmin = 2.0 * math.pi / max(Xt.shape[0], 4)
    af_fmax = math.pi
    af_f = {"middle": math.sqrt(af_fmin * af_fmax), "low": af_fmin, "high": af_fmax}.get(af_start, math.sqrt(af_fmin * af_fmax))
    af_v = 0.0
    af_dir = -1.0  # initial drift: decreasing frequency
    af_phase = 0.0
    af_blocked = 0
    freq_h: list[float] = []
    probe_sizes = list(probe_sizes_cfg)
    probe_losses: list[float] = [float("nan")] * 3
    last_batch_total = float("nan")

    def af_delta() -> float | None:
        if af_signal == "loss_per_batch":
            if len(total_h) >= 2 and len(batch_sizes) >= 2:
                return (total_h[-1] / max(batch_sizes[-1], 1)) - (total_h[-2] / max(batch_sizes[-2], 1))
            return None
        if len(total_h) >= 2:
            return total_h[-1] - total_h[-2]
        return None

    start = time.perf_counter()
    for epoch in range(EPOCHS):
        ep_start = time.perf_counter()
        # ----- choose weights -----
        if weight_mode == "static_equal":
            w = np.full(3, 1.0 / 3.0)
        elif weight_mode == "nn_adaptive":
            base = rx.cyclic_weights("shifted_sine", epoch, EPOCHS)
            base = rx.project_nonnegative_simplex(0.75 * base + 0.25 * current)
            pred, ok = nn_controller.update_and_propose(weights_hist, (rmse_h, mae_h, phys_h), total_h)
            if ok and pred is not None:
                base = rx.project_nonnegative_simplex(base + 0.35 * (pred - base))
            w = base
        else:  # ddrnn / ddrnn_blend
            if len(weights_hist) >= 4:
                import torch as _t
                hist = _t.tensor(np.stack(weights_hist[-window:]), dtype=_t.float32).unsqueeze(0)
                losses_seq = np.stack([rmse_h, mae_h, phys_h], axis=1)[-window:]
                # one online training step: weights[0..t-1] -> losses[t]
                if hist.shape[1] >= 2:
                    pred_train = dd_model(hist[:, :-1, :]).squeeze(1)
                    target = _t.tensor(losses_seq[-1], dtype=_t.float32).unsqueeze(0)
                    loss_t = ((pred_train - target) ** 2).mean()
                    dd_opt.zero_grad(); loss_t.backward(); dd_opt.step()
                    dd_model.predictor._sync_reciprocal()
                with _t.no_grad():
                    pred_next = dd_model(hist).squeeze(1).squeeze(0)
                policy_w = bounded_policy(pred_next)
                if weight_mode == "ddrnn_blend":
                    base = rx.cyclic_weights("shifted_sine", epoch, EPOCHS)
                    base = rx.project_nonnegative_simplex(0.75 * base + 0.25 * current)
                    w = rx.project_nonnegative_simplex(base + blend * (policy_w - base))
                else:
                    w = policy_w
            else:
                w = np.full(3, 1.0 / 3.0)
        current = w.copy()

        # ----- choose batch -----
        if batch_mode == "ctrl" and len(bm_history) >= 4:
            import torch as _t
            if explore > 0 and ctrl_rng.random() < explore:
                bsz = int(ctrl_rng.choice(cands_cfg))
            else:
                window_rows = bm_history[-12:]
                cands = [c for c in cands_cfg if c <= pool]
                hists = []
                for c in cands:
                    h = [row[:] for row in window_rows]
                    h[-1] = h[-1][:]
                    h[-1][6] = c / pool  # candidate batch feature on the latest step
                    hists.append(h)
                scores = bm_model(_t.tensor(hists, dtype=_t.float32))
                bsz = int(cands[int(scores.argmax())])
        elif batch_mode == "ctrl":
            bsz = int(cands_cfg[min(len(bm_history), len(cands_cfg) - 1)])
        elif batch_mode == "sine":
            bsz = int(round(batch_floor + batch_amp * (1.0 + math.sin(batch_freq * epoch))))
        elif batch_mode == "adaptive_sine":
            delta = af_delta()
            if delta is not None:
                if delta >= -af_tol:
                    u = af_dir  # loss increased or ~same: keep drifting (slowly)
                else:
                    af_dir = -1.0 if af_v > 0 else 1.0  # loss decreasing: switch direction
                    u = af_dir
                af_v = af_beta * af_v + (1.0 - af_beta) * u * af_step
                af_f = float(np.clip(af_f * math.exp(af_v), af_fmin, af_fmax))
            freq_h.append(af_f)
            af_phase += af_f
            bsz = int(round(batch_floor + batch_amp * (1.0 + math.sin(af_phase))))
        elif batch_mode == "adaptive_sine_mono":
            delta = af_delta()
            if delta is not None:
                if delta >= -af_tol:
                    u = af_dir
                else:
                    af_dir = -1.0 if af_v > 0 else 1.0
                    u = af_dir
                v_cand = af_beta * af_v + (1.0 - af_beta) * u * af_step
                f_cand = float(np.clip(af_f * math.exp(v_cand), af_fmin, af_fmax))
                # Direction of the last batch step vs direction under the
                # candidate frequency; apply only if motion direction survives.
                prev_motion = math.sin(af_phase) - math.sin(af_phase - af_f)
                cand_motion = math.sin(af_phase + f_cand) - math.sin(af_phase)
                if prev_motion == 0.0 or cand_motion == 0.0 or (prev_motion > 0) == (cand_motion > 0):
                    af_v, af_f = v_cand, f_cand
                else:
                    af_blocked += 1
            freq_h.append(af_f)
            af_phase += af_f
            bsz = int(round(batch_floor + batch_amp * (1.0 + math.sin(af_phase))))
        elif batch_mode == "probe3":
            pos = epoch % 6
            if pos < 3:
                if pos == 0 and probe_random:
                    probe_sizes = sorted(ctrl_rng.choice(np.arange(4, pool + 1), size=3, replace=False).tolist())
                if pos > 0:
                    probe_losses[pos - 1] = last_batch_total  # loss from previous probe
                bsz = int(probe_sizes[pos])
            else:
                if pos == 3:
                    probe_losses[2] = last_batch_total
                valid = [v for v in probe_losses if np.isfinite(v)]
                if valid:
                    if probe_pick == "high_lpb":
                        # highest loss divided by batch size
                        ratios = [probe_losses[i] / max(probe_sizes[i], 1) for i in range(3)]
                        idx = int(np.nanargmax(ratios))
                    elif probe_pick == "low":
                        idx = int(np.nanargmin(probe_losses))
                    else:
                        idx = int(np.nanargmax(probe_losses))
                else:
                    idx = 1
                bsz = int(probe_sizes[idx])
        else:
            bsz = pool
        bsz = max(1, min(bsz, pool))
        batch_sizes.append(bsz)

        idx = ctrl_rng.choice(pool, size=bsz, replace=False) if bsz < pool else np.arange(pool)
        pred_b = model.forward(Xt[idx])
        _, _, _, batch_total, grad_b = rx.compute_losses_and_gradient(
            pred_b, Yt[idx], w, mass_t[idx], charge_t[idx], v0_t[idx], e0_t[idx], dt_total, B)
        gw, gb = model.backward(grad_b)
        model.apply_gradients(gw, gb, 0.01)
        last_batch_total = batch_total

        # full-split metrics for comparability across batch sizes
        pred_full = model.forward(Xt)
        rmse, mae, phys, total, _ = rx.compute_losses_and_gradient(
            pred_full, Yt, w, mass_t, charge_t, v0_t, e0_t, dt_total, B)
        ep_time = time.perf_counter() - ep_start

        if batch_mode == "ctrl":
            if batch_metric == "throughput":
                m_target = max(batch_total, 1e-8) * bsz / max(ep_time, 1e-6)
            elif batch_metric == "lossrate":
                m_target = max(batch_total, 1e-8) / max(ep_time, 1e-6)
            else:  # original logM objective
                m_target = (math.log(max(batch_total, 1e-8)) * bsz / max(ep_time, 1e-6))
            bm_history.append([total, math.log(max(total, 1e-8)), epoch / EPOCHS,
                               float(w[0]), float(w[1]), float(w[2]), bsz / pool])
            bm_targets.append(m_target)
            if len(bm_history) >= 6:
                import torch as _t
                hseq = _t.tensor([bm_history[-12:]], dtype=_t.float32)
                tgt = _t.tensor([bm_targets[-1]], dtype=_t.float32)
                pred_m = bm_model(hseq)
                loss_m = ((pred_m - tgt) ** 2).mean()
                bm_opt.zero_grad(); loss_m.backward(); bm_opt.step()

        acc = float(np.clip(100.0 * np.exp(-rmse / max(5.0 * target_scale, rx.EPS)), 0.0, 100.0))
        weights_hist.append(w.copy())
        rmse_h.append(rmse); mae_h.append(mae); phys_h.append(phys); total_h.append(total)
        acc_h.append(acc)
        epoch_times.append(ep_time)

    elapsed = time.perf_counter() - start
    bt = int(np.argmin(total_h))
    return {
        "config": spec["name"], "trial": trial, "seed": seed, "epochs": EPOCHS,
        "weight_controller": weight_mode, "policy_epsilon": eps if "ddrnn" in weight_mode else np.nan,
        "batch_controller": batch_mode, "explore_rate": explore if batch_mode == "ctrl" else np.nan,
        "batch_candidates": (str(cands_cfg) if batch_mode == "ctrl"
                              else f"sine(floor={batch_floor},amp={batch_amp},freq={batch_freq})" if batch_mode == "sine"
                              else f"adaptive_sine(floor={batch_floor},amp={batch_amp},beta={af_beta},step={af_step},start={af_start})" if batch_mode == "adaptive_sine"
                              else f"probe3(sizes={probe_sizes_cfg},random={probe_random},pick={probe_pick})" if batch_mode == "probe3"
                              else "full"),
        "batch_metric_objective": batch_metric if batch_mode == "ctrl" else "none",
        "batch_amp": batch_amp if batch_mode in ("sine", "adaptive_sine") else np.nan,
        "batch_freq_rad_per_epoch": batch_freq if batch_mode == "sine" else np.nan,
        "af_beta": af_beta if batch_mode in ("adaptive_sine", "adaptive_sine_mono") else np.nan,
        "af_step": af_step if batch_mode in ("adaptive_sine", "adaptive_sine_mono") else np.nan,
        "af_signal": af_signal if batch_mode in ("adaptive_sine", "adaptive_sine_mono") else "none",
        "freq_mean": float(np.mean(freq_h)) if freq_h else np.nan,
        "freq_final": float(freq_h[-1]) if freq_h else np.nan,
        "freq_min": float(np.min(freq_h)) if freq_h else np.nan,
        "freq_max": float(np.max(freq_h)) if freq_h else np.nan,
        "freq_blocked_frac": (af_blocked / max(len(freq_h), 1)) if batch_mode == "adaptive_sine_mono" else np.nan,
        "history_window": window, "dd_lr": dd_lr if "ddrnn" in weight_mode else np.nan,
        "blend_strength": blend if weight_mode == "ddrnn_blend" else np.nan,
        "mean_batch_size": float(np.mean(batch_sizes)),
        "final_rmse": rmse_h[-1], "final_mae": mae_h[-1], "final_physics": phys_h[-1],
        "final_total": total_h[-1], "final_accuracy": acc_h[-1],
        "best_total": float(np.min(total_h)), "epoch_best_total": bt + 1,
        "best_accuracy": float(np.max(acc_h)),
        "run_elapsed_sec": elapsed, "mean_epoch_sec": float(np.mean(epoch_times)),
        "w_rmse_avg": float(np.mean([v[0] for v in weights_hist])),
        "w_mae_avg": float(np.mean([v[1] for v in weights_hist])),
        "w_physics_avg": float(np.mean([v[2] for v in weights_hist])),
    }


FIG_METRICS = {
    "final_total": ("Final Total Loss", True),
    "final_rmse": ("Final RMSE", True),
    "final_mae": ("Final MAE", True),
    "final_physics": ("Final Physics Loss", True),
    "final_accuracy": ("Final Accuracy (%)", False),
    "best_total": ("Best Total Loss", True),
    "run_elapsed_sec": ("Run wall time (s)", True),
    "mean_batch_size": ("Mean batch size (of 120)", True),
}

STUDY_README = """DDRNN CONTROLLER STUDY - 2026-11-26
====================================================================
Controllers come from rnn_controller_handoff_nov26send_V2 (original
done_done ConfigurableBiRNN: constrained weights in +-[0.5,2], forward/
backward params synced as w_bwd ~ -1/w_fwd; BatchMetricRNN: bi-GRU
predicting M = log(loss)*batch_size/elapsed_time).

Shared setup per run: same particle data as all prior studies (sim seed
20261115), 400 particles, B=(0,0,1), 1000 steps dt=0.01; MLP 4x24 tanh,
lr 0.01; 30% training split (120 rows); 1000 epochs; 10 trials per
configuration (train seeds 20261126+trial); gradients from the selected
batch, metrics always computed on the full 120-row split.

CONFIGURATIONS
 A control_static_equal     weights fixed (1/3,1/3,1/3); full batch (120).
 B ddrnn_weights_eps02      done_done BiRNN predicts next (rmse,mae,physics)
                            from the last 18 applied weight vectors; one Adam
                            (lr 1e-2) online step per epoch on
                            weights[0..t-1] -> losses[t]; bounded positive
                            policy: largest predicted loss gets weight
                            1-3*eps+eps, others eps=0.02; full batch.
 C ddrnn_weights_eps10      same as B with eps=0.10 (stronger floor).
 D ddrnn_weights_blend_cyclic  B's policy blended 35% into the cyclic Ssine
                            base (0.75*schedule+0.25*prev), mirroring how
                            nn_adaptive/polynomial proposals are applied.
 E batchctrl_only_greedy    weights fixed equal; BatchMetricRNN chooses batch
                            from {8,16,32,64,120} by argmax predicted M;
                            online Adam training on realized M each epoch;
                            features per step: [loss, log loss, step/1000,
                            w1,w2,w3, batch/120], window 12.
 F batchctrl_only_explore   E + 15% epsilon-greedy random candidate.
 G ddrnn_plus_batchctrl     B's weight controller + E's batch controller.
 H nnadaptive_reference     the lab's reversible-RNN controller (numpy,
                            additive coupling) on cyclic Ssine base; full
                            batch. Fresh runs for apples-to-apples timing.

Measurements per run: final/best of each loss component + total + accuracy,
run wall time, mean epoch time, mean batch size, average applied weights.
"""


def build_fig(df: pd.DataFrame, metric: str) -> dict:
    import matplotlib.pyplot as plt
    metric_label, lower = FIG_METRICS[metric]
    methods = [c["name"] for c in CONFIGS]
    summary = rf.summarize(df, methods, metric)
    if summary.empty:
        return {"metric": metric, "status": "skipped"}
    summary = summary.sort_values("mean", ascending=lower).reset_index(drop=True)
    summary["id"] = [f"M{i + 1:02d}" for i in range(len(summary))]
    out = FIG_ROOT / f"ddrnn_study__{metric}"
    out.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(summary))]
    k = len(summary)
    bars_h = max(3.0, 0.78 * k + 1.2)
    legend_h = max(1.2, 0.34 * k + 0.5)
    title = f"{metric_label}\ndone_done BiRNN controller study (10 trials x 1000 epochs)"
    for font_size, combined, graph, legend in ((12, "combined", "split_graph", "split_legend"),
                                               (14, "adjustable", "split_adjustable_graph", "split_adjustable_legend")):
        rf.apply_style(font_size)
        handles, labels = rf.legend_entries(summary, colors)
        fig, axes = plt.subplots(2, 1, figsize=(11.0, bars_h + legend_h), constrained_layout=True,
                                 gridspec_kw={"height_ratios": [bars_h, legend_h]})
        fig.patch.set_facecolor("white")
        rf.draw_bars(axes[0], summary, metric_label, colors, font_size)
        axes[0].set_facecolor("white"); axes[0].set_title(title)
        axes[1].axis("off")
        axes[1].legend(handles, labels, loc="center", frameon=False, fontsize=font_size)
        fig.savefig(out / f"{combined}.png", dpi=300, facecolor="white")
        fig.savefig(out / f"{combined}.svg", facecolor="white")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(11.0, bars_h), constrained_layout=True)
        fig.patch.set_facecolor("white")
        rf.draw_bars(ax, summary, metric_label, colors, font_size)
        ax.set_facecolor("white"); ax.set_title(title)
        fig.savefig(out / f"{graph}.png", dpi=300, facecolor="white")
        plt.close(fig)
        fig = plt.figure(figsize=(11.0, legend_h), constrained_layout=True)
        fig.legend(handles, labels, loc="center", frameon=False, fontsize=font_size)
        fig.savefig(out / f"{legend}.png", dpi=300, transparent=True)
        plt.close(fig)
    (out / "metadata.json").write_text(json.dumps({
        "group": "ddrnn_study", "metric": metric, "metric_label": metric_label,
        "direction": "lower is better" if lower else "higher is better",
        "error_bars": "±2SE", "dpi": 300,
        "methods": summary[["id", "config", "n", "mean", "two_se"]].to_dict(orient="records"),
    }, indent=2) + "\n", encoding="utf-8")
    audit = subprocess.run([sys.executable,
                            str(Path(r"C:\Users\glich\Downloads\copy\agent_skills\figure-readability\tools\inspect_figures.py")),
                            str(out), "--json", str(out / "readability_report.json")],
                           capture_output=True, text=True)
    return {"metric": metric, "status": "ok" if audit.returncode == 0 else "audit_error"}


def main() -> int:
    mp.freeze_support()
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "STUDY_README.txt").write_text(STUDY_README, encoding="utf-8")
    sim, _ = rx._prepare_sim_data(particle_df=None, n_particles=400, steps=1000, dt=0.01,
                                  magnetic_field=np.array([0.0, 0.0, 1.0]), sim_seed=SIM_SEED)
    X, Y, aux = rx.build_dataset(sim)
    data = {"X": X, "Y": Y, "mass": aux["mass"], "charge": aux["charge"], "v0": aux["v0"],
            "energy0": aux["energy0"], "target_scale": float(aux["target_scale"][0]),
            "B": np.array([0.0, 0.0, 1.0]), "dt_total": 10.0}
    notify("started", f"ddrnn study: {len(CONFIGS)} configurations x {TRIALS} trials x {EPOCHS} epochs "
                      "(done_done BiRNN weight policy and/or BatchMetricRNN batch controller).")
    rows = []
    try:
        with ProcessPoolExecutor(max_workers=10) as pool:
            futures = {pool.submit(run_one, spec, trial, data): (spec["name"], trial)
                       for spec in CONFIGS for trial in range(TRIALS)}
            for done, fut in enumerate(as_completed(futures), 1):
                rows.append(fut.result())
                if done % 20 == 0:
                    print(f"{done}/{len(futures)} runs complete", flush=True)
                    notify("progress", f"{done}/{len(futures)} ddrnn runs complete.")
        df = pd.DataFrame(rows)
        csv_path = OUT_DIR / "ddrnn_results.csv"
        df.to_csv(csv_path, index=False)
        statuses = [build_fig(df, metric) for metric in FIG_METRICS]
        ok = sum(1 for s in statuses if s["status"] == "ok")
        sample = FIG_ROOT / "ddrnn_study__final_total" / "combined.png"
        notify("completed", f"ddrnn study done: {len(df)} runs, {ok}/{len(statuses)} figure sets OK. CSV: {csv_path}",
               files=[str(sample)] if sample.exists() else None)
        print(f"DONE runs={len(df)} figsets_ok={ok}")
    except Exception:
        notify("failed", f"ddrnn study crashed:\n{traceback.format_exc()[-800:]}", priority="high")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
