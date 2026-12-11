"""Readable figure sets for ALL experiment results (figure-readability skill).

For every (result group, metric) this produces a figure-set folder:
  figures_readable_20261125/<group>__<metric>/
    combined.png/.svg, adjustable.png/.svg,
    split_graph.png, split_legend.png,
    split_adjustable_graph.png, split_adjustable_legend.png,
    metadata.json, readability_report.json

Skill compliance: >=12pt text, constrained layout, 300 DPI + SVG, horizontal
bars with short IDs (full names moved to a dedicated legend panel), value axis
zoomed near the data, audit via the skill's inspect_figures tool.

Discord notifications (started/progress/completed/failed) via the task-notifier
runtime in C:/Users/glich/Downloads/copy/notification_runtime.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import textwrap
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
OUT_ROOT = ROOT / "figures_readable_20261127"
NOTIFY_DIR = Path(r"C:\Users\glich\Downloads\copy\notification_runtime")
INSPECT = Path(r"C:\Users\glich\Downloads\copy\agent_skills\figure-readability\tools\inspect_figures.py")
PROJECT = "ChargedParticleLossLab"
TASK = "Readable re-plot of all results"

METRICS = {
    "final_total": ("Final Total Loss", True),
    "final_rmse": ("Final RMSE", True),
    "final_mae": ("Final MAE", True),
    "final_physics": ("Final Physics Loss", True),
    "final_accuracy": ("Final Accuracy (%)", False),
}
BASELINE6 = ["single_rmse", "single_mae", "single_physics",
             "binary_rmse_mae_0.5_0.5", "cyclic_abs_sine", "adaptive_abs_sine"]


def abbrev(name: str) -> str:
    """Abbreviate schedule names: shifted_sine -> Ssine, abs_sine -> Asine."""
    return name.replace("shifted_sine", "Ssine").replace("abs_sine", "Asine")


def display_label(name: str) -> str:
    """Compact but descriptive method label for on-graph axis text."""
    s = abbrev(name)
    s = s.replace("__nnadaptive_", " | RNN-adaptive ")
    s = s.replace("__adaptive_", " | poly-adaptive ")
    s = s.replace("__cyclic_", " | cyclic ")
    s = s.replace("__freq", " f=")
    s = s.replace("__ph", " phase ")
    s = s.replace("__mult_", " mult ")
    s = s.replace("binary_", "binary ").replace("ternary_", "ternary ").replace("single_", "single ")
    if s.startswith("adaptive_"):
        s = "poly-adaptive " + s[len("adaptive_"):]
    if s.startswith("cyclic_"):
        s = "cyclic " + s[len("cyclic_"):]
    return s.replace("_", " ")


GROUP_TITLES = {
    "prev140_baseline": "Baseline methods (original 140-epoch study)",
    "prev140_periodic_binary": "Periodic binary cyclic methods (140-epoch study)",
    "prev140_repeatbt_baseline": "Baseline methods (large 140-epoch repeat campaign)",
    "prev140_repeatbt_cyclic_bt": "Binary/ternary cyclic variants (140-epoch repeat campaign)",
    "prev140_repeatbt_adaptive_bt": "Binary/ternary poly-adaptive variants (140-epoch repeat campaign)",
    "repeat20_baseline": "Baseline methods (20-epoch repeats + top-ups)",
    "repeat20_periodic_binary": "Periodic binary cyclic methods (20-epoch repeats)",
    "repeat20_adaptive_bt": "Binary/ternary poly-adaptive variants (20-epoch repeats)",
    "nn20_nnadaptive": "Reversible-RNN adaptive variants (20 epochs)",
    "nn1000_nnadaptive": "Reversible-RNN adaptive variants (1000 epochs)",
    "nn1000_nn_vs_cyclic": "RNN-adaptive vs cyclic variants (1000 epochs)",
    "adaptive1000_poly": "Polynomial-adaptive variants (1000 epochs)",
    "stage2_frequency_sweep": "Frequency sweep winners (1-18 rad/epoch, 100 epochs)",
    "stage3_phase_sweep": "Phase sweep winners (100 epochs)",
    "stage4_multiplier_finalists": "Static-multiplier finalists (boosted data)",
    "separation_final": "Final separation-study finalists (~800k-run campaign)",
    "threshold_study": "Accuracy-milestone study (8 models x 10 trials, 1000 epochs)",
}


def group_title(group: str) -> str:
    return GROUP_TITLES.get(group, group.replace("_", " "))

# (group_name, csv_path, selection) where selection is ("list", [...]),
# ("regex_alpha", pattern, cap) or ("regex_top_total", pattern, cap).
GROUPS = [
    ("prev140_baseline", "outputs_precision_boost_random_20261111/experiment_results.csv", ("list", BASELINE6)),
    ("prev140_periodic_binary", "outputs_periodic_binary_cyclic_fresh_20261111/experiment_results.csv", ("regex_alpha", r"binary_.*__cyclic_", 9)),
    ("prev140_repeatbt_baseline", "outputs_repeat_bt_cyclic_adaptive_20261107/experiment_results_live.csv", ("list", BASELINE6)),
    ("prev140_repeatbt_cyclic_bt", "outputs_repeat_bt_cyclic_adaptive_20261107/experiment_results_live.csv", ("regex_top_total", r"^(binary|ternary).*__cyclic_", 12)),
    ("prev140_repeatbt_adaptive_bt", "outputs_repeat_bt_cyclic_adaptive_20261107/experiment_results_live.csv", ("regex_top_total", r"^(binary|ternary).*__adaptive_", 12)),
    ("repeat20_baseline", "combined_results_20261117/experiment_results_repeat20_baseline.csv", ("list", BASELINE6)),
    ("repeat20_periodic_binary", "combined_results_20261117/experiment_results_repeat20_cyclic.csv", ("regex_alpha", r"binary_.*__cyclic_", 9)),
    ("repeat20_adaptive_bt", "combined_results_20261117/experiment_results_repeat20_adaptive.csv", ("regex_top_total", r"__adaptive_", 12)),
    ("nn20_nnadaptive", "combined_results_20261117/experiment_results_nnadaptive_20epoch.csv", ("regex_top_total", r"__nnadaptive_", 12)),
    ("nn1000_nnadaptive", "combined_results_20261117/experiment_results_nnadaptive_1000epoch.csv", ("regex_top_total", r"__nnadaptive_", 12)),
    ("nn1000_nn_vs_cyclic", "combined_results_20261117/experiment_results_nnadaptive_1000epoch.csv", ("regex_top_total", r"__(nnadaptive|cyclic)_", 12)),
    ("adaptive1000_poly", "outputs_adaptive_1000epoch_20261117/experiment_results.csv", ("regex_top_total", r"__adaptive_", 12)),
    ("stage2_frequency_sweep", "outputs_stage2_freq_20261118/experiment_results.csv", ("regex_top_total", r".", 12)),
    ("stage3_phase_sweep", "outputs_stage3_phase_20261118/experiment_results.csv", ("regex_top_total", r".", 12)),
    ("stage4_multiplier_finalists", "combined_results_20261117/experiment_results_stage4_boosted.csv", ("regex_top_total", r".", 12)),
    ("separation_final", "combined_results_20261117/experiment_results_sep_final_all.csv", ("regex_top_total", r".", 12)),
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
        pass  # notifications must never break the job


def apply_style(font_size: float) -> None:
    plt.rcParams.update({
        "font.size": font_size, "axes.titlesize": font_size, "axes.labelsize": font_size,
        "xtick.labelsize": font_size, "ytick.labelsize": font_size,
        "legend.fontsize": font_size, "figure.titlesize": font_size,
        "savefig.dpi": 300, "svg.fonttype": "none",
    })


def select_methods(df: pd.DataFrame, selection) -> list[str]:
    kind = selection[0]
    configs = df["config"].astype(str)
    if kind == "list":
        present = set(configs)
        return [m for m in selection[1] if m in present]
    pattern, cap = selection[1], selection[2]
    matched = sorted(configs[configs.str.contains(pattern, regex=True)].unique())
    if kind == "regex_alpha":
        return matched[:cap]
    means = df[df["config"].isin(matched)].groupby("config")["final_total"].mean().sort_values()
    return means.head(cap).index.tolist()


def summarize(df: pd.DataFrame, methods: list[str], metric: str) -> pd.DataFrame:
    rows = []
    for m in methods:
        vals = pd.to_numeric(df.loc[df["config"] == m, metric], errors="coerce").dropna()
        n = len(vals)
        if n < 2:
            continue
        mean = float(vals.mean())
        two_se = 2.0 * float(vals.std(ddof=1) / math.sqrt(n))
        rows.append({"config": m, "n": n, "mean": mean, "two_se": two_se})
    return pd.DataFrame(rows)


def draw_bars(ax, summary: pd.DataFrame, metric_label: str, colors, font_size: float) -> None:
    k = len(summary)
    y = np.arange(k)
    means = summary["mean"].to_numpy()
    errs = summary["two_se"].to_numpy()
    lo = float(np.min(means - errs))
    hi = float(np.max(means + errs))
    rng = max(hi - lo, 1e-9)
    bar_height = max(0.55, 0.32 * font_size / 12)
    ax.barh(y, means, xerr=errs, height=bar_height, color=colors[:k],
            capsize=4, alpha=0.9, error_kw={"linewidth": 1.4})
    ax.set_yticks(y)
    # Descriptive method names directly on the axis (not just ID codes).
    ax.set_yticklabels([
        "\n".join(textwrap.wrap(f"{row['id']}: {display_label(row['config'])}", width=34)[:3])
        for _, row in summary.iterrows()
    ])
    ax.invert_yaxis()  # best method on top
    ax.set_xlabel(f"{metric_label} (error bars ±2SE; axis zoomed to data)")
    ax.set_xlim(lo - 0.08 * rng, hi + 0.46 * rng)
    ax.grid(axis="x", alpha=0.25)
    for yi, (mean, err, n) in enumerate(zip(means, errs, summary["n"])):
        ax.annotate(f" {mean:.4f} ±{err:.4f} (n={n})",
                    xy=(mean + err, yi), va="center", ha="left", fontsize=font_size)


def legend_entries(summary: pd.DataFrame, colors) -> tuple[list, list[str]]:
    handles = [Patch(facecolor=colors[i], alpha=0.9) for i in range(len(summary))]
    labels = []
    for _, row in summary.iterrows():
        wrapped = "\n".join(textwrap.wrap(f"{row['id']} = {abbrev(row['config'])}", width=68)) or row["id"]
        labels.append(wrapped)
    return handles, labels


def build_set(df: pd.DataFrame, methods: list[str], group: str, metric: str) -> dict:
    metric_label, lower_better = METRICS[metric]
    summary = summarize(df, methods, metric)
    if summary.empty:
        return {"group": group, "metric": metric, "status": "skipped (no data)"}
    summary = summary.sort_values("mean", ascending=lower_better).reset_index(drop=True)
    summary["id"] = [f"M{i + 1:02d}" for i in range(len(summary))]
    out = OUT_ROOT / f"{group}__{metric}"
    out.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(summary))]
    k = len(summary)
    bars_h = max(3.0, 0.78 * k + 1.2)
    legend_h = max(1.2, 0.34 * k + 0.5)
    fig_w = 11.0
    title = f"{metric_label}\n{group_title(group)}"

    for font_size, combined_name, graph_name, legend_name, svg in (
        (12, "combined", "split_graph", "split_legend", True),
        (14, "adjustable", "split_adjustable_graph", "split_adjustable_legend", True),
    ):
        apply_style(font_size)
        handles, labels = legend_entries(summary, colors)

        fig, axes = plt.subplots(
            2, 1, figsize=(fig_w, bars_h + legend_h), constrained_layout=True,
            gridspec_kw={"height_ratios": [bars_h, legend_h]},
        )
        fig.patch.set_facecolor("white")
        draw_bars(axes[0], summary, metric_label, colors, font_size)
        axes[0].set_facecolor("white")
        axes[0].set_title(title)
        axes[1].axis("off")
        axes[1].legend(handles, labels, loc="center", frameon=False, fontsize=font_size, ncol=1)
        fig.savefig(out / f"{combined_name}.png", dpi=300, facecolor="white")
        if svg:
            fig.savefig(out / f"{combined_name}.svg", facecolor="white")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(fig_w, bars_h), constrained_layout=True)
        fig.patch.set_facecolor("white")
        draw_bars(ax, summary, metric_label, colors, font_size)
        ax.set_facecolor("white")
        ax.set_title(title)
        fig.savefig(out / f"{graph_name}.png", dpi=300, facecolor="white")
        plt.close(fig)

        fig = plt.figure(figsize=(fig_w, legend_h), constrained_layout=True)
        fig.legend(handles, labels, loc="center", frameon=False, fontsize=font_size, ncol=1)
        fig.savefig(out / f"{legend_name}.png", dpi=300, transparent=True)
        plt.close(fig)

    (out / "metadata.json").write_text(json.dumps({
        "group": group,
        "metric": metric,
        "metric_label": metric_label,
        "direction": "lower is better" if lower_better else "higher is better",
        "error_bars": "±2 standard errors of the mean",
        "font_sizes": {"combined/split": 12, "adjustable": 14},
        "dpi": 300,
        "methods": [
            {**rec, "config_abbrev": abbrev(rec["config"]), "display_label": display_label(rec["config"])}
            for rec in summary[["id", "config", "n", "mean", "two_se"]].to_dict(orient="records")
        ],
        "abbreviations": {"Ssine": "shifted_sine", "Asine": "abs_sine"},
        "background": "white (graphs), transparent (legend panels)",
        "files": ["combined.png", "combined.svg", "adjustable.png", "adjustable.svg",
                   "split_graph.png", "split_legend.png",
                   "split_adjustable_graph.png", "split_adjustable_legend.png"],
    }, indent=2) + "\n", encoding="utf-8")

    audit = subprocess.run(
        [sys.executable, str(INSPECT), str(out), "--json", str(out / "readability_report.json")],
        capture_output=True, text=True)
    status = "audit_error" if audit.returncode != 0 else "ok"
    return {"group": group, "metric": metric, "status": status, "folder": str(out)}


def read_results_csv(csv_path: Path, usecols) -> pd.DataFrame | None:
    """Read a results CSV, retrying briefly if another process holds a lock."""
    for attempt in range(5):
        try:
            return pd.read_csv(csv_path, usecols=lambda c: c in usecols)
        except PermissionError:
            if attempt == 4:
                return None
            import time as _time
            _time.sleep(5.0 * (attempt + 1))
    return None


def main() -> int:
    OUT_ROOT.mkdir(exist_ok=True)
    notify("started", f"Regenerating readable figure sets for {len(GROUPS)} result groups x 5 metrics "
                      f"into {OUT_ROOT.name}/ (12pt+, 300 DPI, split legends, zoomed axes).")
    results = []
    try:
        for gi, (group, rel_csv, selection) in enumerate(GROUPS, 1):
            csv_path = ROOT / rel_csv
            if not csv_path.exists():
                results.append({"group": group, "status": "missing csv"})
                continue
            usecols = ["config"] + list(METRICS)
            df = read_results_csv(csv_path, usecols)
            if df is None:
                results.append({"group": group, "status": "csv locked (skipped)"})
                continue
            methods = select_methods(df, selection)
            if not methods:
                results.append({"group": group, "status": "no methods"})
                continue
            for metric in METRICS:
                results.append(build_set(df, methods, group, metric))
            print(f"[{gi}/{len(GROUPS)}] {group}: done", flush=True)
            if gi % 4 == 0:
                done_sets = sum(1 for r in results if r.get("status") == "ok")
                notify("progress", f"{gi}/{len(GROUPS)} groups plotted ({done_sets} figure sets OK so far).")
    except Exception:
        notify("failed", f"Figure regeneration crashed:\n{traceback.format_exc()[-800:]}", priority="high")
        raise
    ok = sum(1 for r in results if r.get("status") == "ok")
    bad = [r for r in results if r.get("status") not in ("ok",)]
    summary_path = OUT_ROOT / "generation_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    sample = OUT_ROOT / "separation_final__final_total" / "combined.png"
    notify("completed",
           f"Readable figures done: {ok} figure sets OK, {len(bad)} skipped/issues. "
           f"Output: {OUT_ROOT}", files=[str(sample)] if sample.exists() else None)
    print(f"DONE ok={ok} issues={len(bad)}")
    for r in bad:
        print("  issue:", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
