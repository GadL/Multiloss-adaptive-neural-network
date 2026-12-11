"""Accuracy-threshold study: when (epoch & wall time) does each model reach
50%, 90%, 95% accuracy, and how large is the serialized model at each point?

- "Absolute" thresholds use the accuracy metric directly (plateaus ~82%, so
  90/95 absolute are typically never reached and recorded as NaN).
- "Relative" thresholds are fractions of the run's own best accuracy
  (reach 50% / 90% / 95% of best), which is the attainable analogue.
- Model file size = bytes of np.savez_compressed of all weights/biases at the
  crossing epoch (raw parameter bytes are constant; compressed size varies
  slightly with weight entropy).

Models: category winners + classic baselines, >= 10 trials each, 1000 epochs.
Plots: readable figure sets (same style as figures_readable_20261125).
"""
from __future__ import annotations

import io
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
sys.path.insert(0, str(ROOT))
import run_experiments as rx  # noqa: E402
import readable_figures as rf  # noqa: E402

OUT_DIR = ROOT / "threshold_study_20261125"
FIG_ROOT = ROOT / "figures_threshold_20261127"
NOTIFY_DIR = Path(r"C:\Users\glich\Downloads\copy\notification_runtime")
PROJECT = "ChargedParticleLossLab"
TASK = "Accuracy-threshold study"

TRIALS = 10
EPOCHS = 1000
SIM_SEED = 20261115
TRAIN_SEED_BASE = 20261125

STAGE4_SPECS = {s["name"]: s for s in json.loads((ROOT / "_configs_stage4.json").read_text())}

MODEL_NAMES_FROM_STAGE4 = [
    # best MAE/RMSE/accuracy (stage 4) - reversible RNN champion
    "binary_rmse_physics_0.8_0.2__nnadaptive_shifted_sine__freq18__ph0of4__mult_3_3_1",
    # best total among nn finalists
    "binary_rmse_physics_0.8_0.2__nnadaptive_shifted_sine__freq18__ph0of4__mult_0.5_2_2",
    # best MAE/RMSE/accuracy in the final ~800k-run aggregate
    "ternary_2__nnadaptive_shifted_sine__freq1__ph2of6__mult_3_2_0.5",
    # best-physics rebalanced static
    "binary_mae_physics_0.2_0.8__mult_3_0.5_2",
]
MANUAL_SPECS = [
    {"name": "single_physics", "mode": "static", "static_weights": [0.0, 0.0, 1.0], "loss_family": "single"},
    {"name": "single_rmse", "mode": "static", "static_weights": [1.0, 0.0, 0.0], "loss_family": "single"},
    {"name": "cyclic_abs_sine", "mode": "cyclic", "schedule_name": "abs_sine", "loss_family": "dynamic"},
    {"name": "adaptive_abs_sine", "mode": "adaptive", "schedule_name": "abs_sine", "adaptive": True, "loss_family": "adaptive"},
]
ABS_THRESHOLDS = [50.0, 90.0, 95.0]
REL_FRACTIONS = [0.50, 0.90, 0.95]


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


def spec_to_config(spec: dict) -> rx.Config:
    sw = spec.get("static_weights")
    mults = spec.get("static_multipliers")
    return rx.Config(
        name=spec["name"],
        mode=spec.get("mode", "static"),
        static_weights=np.array(sw, dtype=float) if sw is not None else None,
        schedule_name=spec.get("schedule_name"),
        adaptive=bool(spec.get("adaptive", False)),
        loss_family=spec.get("loss_family", ""),
        variant_kind=spec.get("variant_kind", ""),
        freq_rad_per_epoch=(float(spec["freq_rad_per_epoch"]) if spec.get("freq_rad_per_epoch") is not None else None),
        phase_offset=float(spec.get("phase_offset", 0.0) or 0.0),
        static_multipliers=np.array(mults, dtype=float) if mults is not None else None,
    )


def model_size_bytes(model: "rx.MLPPredictor") -> int:
    buffer = io.BytesIO()
    arrays = {f"w{i}": w for i, w in enumerate(model.weights)}
    arrays.update({f"b{i}": b for i, b in enumerate(model.biases)})
    np.savez_compressed(buffer, **arrays)
    return buffer.getbuffer().nbytes


def run_one(spec: dict, trial: int, data: dict) -> dict:
    cfg = spec_to_config(spec)
    seed = TRAIN_SEED_BASE + trial
    seed_sequence = np.random.SeedSequence(seed)
    init_seed_seq, split_seed_seq = seed_sequence.spawn(2)
    init_rng = np.random.default_rng(init_seed_seq)
    split_rng = np.random.default_rng(split_seed_seq)

    X, Y = data["X"], data["Y"]
    model = rx.MLPPredictor(in_dim=X.shape[1], hidden_dim=24, hidden_layers=4,
                            out_dim=Y.shape[1], rng=init_rng, init_scale=0.05)
    n_rows = X.shape[0]
    perm = split_rng.permutation(n_rows)
    val_count = int(np.clip(round(0.30 * n_rows), 1, n_rows - 1))
    vi = perm[:val_count]
    X_val, Y_val = X[vi], Y[vi]
    mass_v, charge_v = data["mass"][vi], data["charge"][vi]
    v0_v, e0_v = data["v0"][vi], data["energy0"][vi]
    target_scale = data["target_scale"]
    B = data["B"]
    dt_total = data["dt_total"]

    nn_controller = None
    if cfg.mode == "nn_adaptive":
        nn_controller = rx.NNAdaptiveWeightController(rng=np.random.default_rng(seed_sequence.spawn(1)[0]))

    current = rx.project_nonnegative_simplex(
        cfg.static_weights.copy() if cfg.static_weights is not None else np.array([1 / 3, 1 / 3, 1 / 3]))
    weights_hist: list[np.ndarray] = []
    rmse_h: list[float] = []
    mae_h: list[float] = []
    phys_h: list[float] = []
    total_h: list[float] = []
    acc_h: list[float] = []
    time_h: list[float] = []
    size_h: list[int] = []
    raw_param_bytes = int(sum(w.nbytes for w in model.weights) + sum(b.nbytes for b in model.biases))

    start = time.perf_counter()
    for epoch in range(EPOCHS):
        if cfg.mode == "static":
            w = rx.project_nonnegative_simplex(cfg.static_weights.copy())
        else:
            base = rx.cyclic_weights(cfg.schedule_name or "shifted_sine", epoch, EPOCHS,
                                     freq_rad_per_epoch=cfg.freq_rad_per_epoch,
                                     phase_offset=cfg.phase_offset)
            base = rx.project_nonnegative_simplex(0.75 * base + 0.25 * current)
            if nn_controller is not None:
                pred, ok = nn_controller.update_and_propose(weights_hist, (rmse_h, mae_h, phys_h), total_h)
                if ok and pred is not None:
                    base = rx.project_nonnegative_simplex(base + 0.35 * (pred - base))
            elif cfg.adaptive:
                pred, ok = rx.adaptive_next_weights(weights_hist, total_h, epoch)
                if ok and pred is not None:
                    base = rx.project_nonnegative_simplex(base + 0.35 * (pred - base))
            w = rx.project_nonnegative_simplex(base)
        if cfg.static_multipliers is not None:
            w = rx.project_nonnegative_simplex(w * cfg.static_multipliers)
        current = w.copy()

        pred_val = model.forward(X_val)
        rmse, mae, phys, total, grad = rx.compute_losses_and_gradient(
            pred_val, Y_val, w, mass_v, charge_v, v0_v, e0_v, dt_total, B)
        gw, gb = model.backward(grad)
        model.apply_gradients(gw, gb, 0.01)

        acc = float(np.clip(100.0 * np.exp(-rmse / max(5.0 * target_scale, rx.EPS)), 0.0, 100.0))
        weights_hist.append(w.copy())
        rmse_h.append(rmse); mae_h.append(mae); phys_h.append(phys); total_h.append(total)
        acc_h.append(acc)
        time_h.append(time.perf_counter() - start)
        size_h.append(model_size_bytes(model))

    accs = np.array(acc_h)
    best_acc = float(np.max(accs))
    row: dict = {
        "model": cfg.name, "trial": trial, "seed": seed, "epochs": EPOCHS,
        "adaptive_method": ("reversible_rnn" if cfg.mode == "nn_adaptive"
                            else "polynomial_lstsq" if cfg.adaptive else "none"),
        "best_accuracy": best_acc, "final_accuracy": float(accs[-1]),
        "final_total": total_h[-1], "run_elapsed_sec": time_h[-1],
        "raw_param_bytes": raw_param_bytes,
    }

    def record(tag: str, level: float) -> None:
        hits = np.nonzero(accs >= level)[0]
        if hits.size:
            e = int(hits[0])
            row[f"epoch_{tag}"] = e + 1
            row[f"time_{tag}_sec"] = time_h[e]
            row[f"size_{tag}_kb"] = size_h[e] / 1024.0
        else:
            row[f"epoch_{tag}"] = np.nan
            row[f"time_{tag}_sec"] = np.nan
            row[f"size_{tag}_kb"] = np.nan

    for level in ABS_THRESHOLDS:
        record(f"acc{int(level)}abs", level)
    for frac in REL_FRACTIONS:
        record(f"acc{int(frac * 100)}rel", frac * best_acc)
    # Gain-based milestones: fraction of the improvement from initial to best
    # accuracy (the metric starts ~81% here, so absolute/relative thresholds
    # are degenerate; gain fraction measures actual convergence progress).
    initial_acc = float(accs[0])
    for frac in REL_FRACTIONS:
        record(f"acc{int(frac * 100)}gain", initial_acc + frac * (best_acc - initial_acc))
    return row


FIG_METRICS = {
    "epoch_acc50gain": ("Epoch to reach 50% of accuracy gain", True),
    "time_acc50gain_sec": ("Time to 50% of accuracy gain (s)", True),
    "size_acc50gain_kb": ("Model file size at 50% gain (KiB, compressed)", True),
    "epoch_acc90gain": ("Epoch to reach 90% of accuracy gain", True),
    "time_acc90gain_sec": ("Time to 90% of accuracy gain (s)", True),
    "size_acc90gain_kb": ("Model file size at 90% gain (KiB, compressed)", True),
    "epoch_acc95gain": ("Epoch to reach 95% of accuracy gain", True),
    "time_acc95gain_sec": ("Time to 95% of accuracy gain (s)", True),
    "size_acc95gain_kb": ("Model file size at 95% gain (KiB, compressed)", True),
}


def build_threshold_set(df: pd.DataFrame, methods: list[str], metric: str) -> dict:
    metric_label, lower = FIG_METRICS[metric]
    import matplotlib.pyplot as plt

    summary = rf.summarize(df.rename(columns={"model": "config"}), methods, metric)
    if summary.empty:
        return {"metric": metric, "status": "skipped (no data)"}
    summary = summary.sort_values("mean", ascending=lower).reset_index(drop=True)
    summary["id"] = [f"M{i + 1:02d}" for i in range(len(summary))]
    out = FIG_ROOT / f"threshold_study__{metric}"
    out.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(summary))]
    k = len(summary)
    bars_h = max(3.0, 0.78 * k + 1.2)
    legend_h = max(1.2, 0.34 * k + 0.5)
    fig_w = 11.0
    title = f"{metric_label}\n{rf.group_title('threshold_study')}"
    for font_size, combined, graph, legend in ((12, "combined", "split_graph", "split_legend"),
                                               (14, "adjustable", "split_adjustable_graph", "split_adjustable_legend")):
        rf.apply_style(font_size)
        handles, labels = rf.legend_entries(summary, colors)
        fig, axes = plt.subplots(2, 1, figsize=(fig_w, bars_h + legend_h), constrained_layout=True,
                                 gridspec_kw={"height_ratios": [bars_h, legend_h]})
        fig.patch.set_facecolor("white")
        rf.draw_bars(axes[0], summary, metric_label, colors, font_size)
        axes[0].set_facecolor("white")
        axes[0].set_title(title)
        axes[1].axis("off")
        axes[1].legend(handles, labels, loc="center", frameon=False, fontsize=font_size)
        fig.savefig(out / f"{combined}.png", dpi=300, facecolor="white")
        fig.savefig(out / f"{combined}.svg", facecolor="white")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(fig_w, bars_h), constrained_layout=True)
        fig.patch.set_facecolor("white")
        rf.draw_bars(ax, summary, metric_label, colors, font_size)
        ax.set_facecolor("white")
        ax.set_title(title)
        fig.savefig(out / f"{graph}.png", dpi=300, facecolor="white")
        plt.close(fig)
        fig = plt.figure(figsize=(fig_w, legend_h), constrained_layout=True)
        fig.legend(handles, labels, loc="center", frameon=False, fontsize=font_size)
        fig.savefig(out / f"{legend}.png", dpi=300, transparent=True)
        plt.close(fig)
    (out / "metadata.json").write_text(json.dumps({
        "group": "threshold_study", "metric": metric, "metric_label": metric_label,
        "direction": "lower is better", "error_bars": "±2SE", "dpi": 300,
        "methods": [{**r, "config_abbrev": rf.abbrev(r["config"]), "display_label": rf.display_label(r["config"])}
                     for r in summary[["id", "config", "n", "mean", "two_se"]].to_dict(orient="records")],
    }, indent=2) + "\n", encoding="utf-8")
    audit = subprocess.run([sys.executable,
                            str(Path(r"C:\Users\glich\Downloads\copy\agent_skills\figure-readability\tools\inspect_figures.py")),
                            str(out), "--json", str(out / "readability_report.json")],
                           capture_output=True, text=True)
    return {"metric": metric, "status": "ok" if audit.returncode == 0 else "audit_error"}


def main() -> int:
    mp.freeze_support()
    OUT_DIR.mkdir(exist_ok=True)
    specs = []
    for name in MODEL_NAMES_FROM_STAGE4:
        if name not in STAGE4_SPECS:
            raise KeyError(f"spec not found in _configs_stage4.json: {name}")
        specs.append(STAGE4_SPECS[name])
    specs.extend(MANUAL_SPECS)

    sim, _ = rx._prepare_sim_data(particle_df=None, n_particles=400, steps=1000, dt=0.01,
                                  magnetic_field=np.array([0.0, 0.0, 1.0]), sim_seed=SIM_SEED)
    X, Y, aux = rx.build_dataset(sim)
    data = {"X": X, "Y": Y, "mass": aux["mass"], "charge": aux["charge"], "v0": aux["v0"],
            "energy0": aux["energy0"], "target_scale": float(aux["target_scale"][0]),
            "B": np.array([0.0, 0.0, 1.0]), "dt_total": 10.0}

    notify("started", f"Threshold study: {len(specs)} models x {TRIALS} trials x {EPOCHS} epochs; "
                      "measuring epoch/time/model-size at 50/90/95% accuracy milestones.")
    rows: list[dict] = []
    try:
        with ProcessPoolExecutor(max_workers=10) as pool:
            futures = {pool.submit(run_one, spec, trial, data): (spec["name"], trial)
                       for spec in specs for trial in range(TRIALS)}
            for done, fut in enumerate(as_completed(futures), 1):
                rows.append(fut.result())
                if done % 20 == 0:
                    print(f"{done}/{len(futures)} runs complete", flush=True)
                    notify("progress", f"{done}/{len(futures)} threshold runs complete.")
        df = pd.DataFrame(rows)
        csv_path = OUT_DIR / "threshold_results.csv"
        df.to_csv(csv_path, index=False)
        methods = [s["name"] for s in specs]
        statuses = [build_threshold_set(df, methods, metric) for metric in FIG_METRICS]
        ok = sum(1 for s in statuses if s["status"] == "ok")
        abs90 = df["epoch_acc90abs"].notna().sum()
        abs95 = df["epoch_acc95abs"].notna().sum()
        sample = FIG_ROOT / "threshold_study__time_acc95gain_sec" / "combined.png"
        notify("completed",
               f"Threshold study done: {len(df)} runs, {ok}/{len(statuses)} figure sets OK. "
               f"Absolute 90%/95% accuracy reached in {abs90}/{abs95} runs (plateau ~82%). "
               f"CSV: {csv_path}", files=[str(sample)] if sample.exists() else None)
        print(f"DONE runs={len(df)} figsets_ok={ok}")
    except Exception:
        notify("failed", f"Threshold study crashed:\n{traceback.format_exc()[-800:]}", priority="high")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
