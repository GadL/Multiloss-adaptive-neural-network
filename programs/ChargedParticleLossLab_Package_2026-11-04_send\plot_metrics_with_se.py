import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = {
    "final_rmse": "Final RMSE",
    "final_mae": "Final MAE",
    "final_total": "Final Total Loss",
    "final_physics": "Final Physics Loss",
    "final_accuracy": "Final Accuracy",
}


def summarize(df: pd.DataFrame, metric: str, methods: list[str]) -> pd.DataFrame:
    rows = []
    for method in methods:
        vals = pd.to_numeric(df.loc[df["config"] == method, metric], errors="coerce").dropna()
        n = int(vals.shape[0])
        if n == 0:
            continue
        mean = float(vals.mean())
        sd = float(vals.std(ddof=1)) if n > 1 else 0.0
        se = float(sd / np.sqrt(n)) if n > 1 else np.nan
        two_se = float(2.0 * se) if n > 1 else np.nan
        rows.append({
            "config": method,
            "n": n,
            "mean": mean,
            "se": se,
            "two_se": two_se,
        })
    return pd.DataFrame(rows)


def plot_metric(df: pd.DataFrame, metric: str, title: str, out_path: Path, methods: list[str]) -> None:
    summary = summarize(df, metric, methods)
    if summary.empty:
        return

    summary = summary.sort_values("mean", ascending=True).reset_index(drop=True)
    x = np.arange(len(summary))
    means = summary["mean"].to_numpy(dtype=float)
    two_se = summary["two_se"].to_numpy(dtype=float)
    errs = np.where(np.isfinite(two_se), two_se, 0.0)
    y_top = float(np.max(means + errs))
    y_low = float(np.min(means - errs))
    y_range = max(y_top - y_low, 1e-9)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(x, means, yerr=errs, capsize=4, alpha=0.85)

    cmap = plt.get_cmap("tab10")
    for i, bar in enumerate(bars):
        bar.set_color(cmap(i % 10))

    legend_labels = []
    for _, row in summary.iterrows():
        se_txt = f"±2SE={row['two_se']:.4f}" if np.isfinite(row["two_se"]) else "±2SE=NA"
        legend_labels.append(f"{row['config']} (n={int(row['n'])}, {se_txt})")

    legend_outside = len(summary) >= 7
    if legend_outside:
        ax.legend(
            bars,
            legend_labels,
            title="Method (count and precision)",
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
            fontsize=8,
        )
    else:
        ax.legend(bars, legend_labels, title="Method (count and precision)", loc="best", fontsize=8)

    # Label each bar with the actual plotted mean value and sample count.
    for i, bar in enumerate(bars):
        h = float(bar.get_height())
        n_i = int(summary.iloc[i]["n"])
        y_offset = errs[i] + 0.02 * y_range
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + y_offset,
            f"{h:.4f}\n(n={n_i})",
            ha="center",
            va="bottom",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "alpha": 0.7, "ec": "none"},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(summary["config"], rotation=35, ha="right")
    ax.set_ylabel(title)
    ax.set_title(f"{title} by Method (Error bars are ±2SE; y-axis zoomed to data)")
    # Start the y-axis just below the lowest errorbar instead of zero so
    # small differences between methods remain visible.
    ax.set_ylim(y_low - 0.08 * y_range, y_top + 0.30 * y_range)
    ax.grid(axis="y", alpha=0.25)
    if legend_outside:
        fig.tight_layout(rect=(0.0, 0.0, 0.76, 1.0))
    else:
        fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot key metrics with count and ±2SE")
    parser.add_argument("--csv", required=True, help="Path to experiment_results.csv")
    parser.add_argument("--out-dir", required=True, help="Output folder for graphs")
    parser.add_argument("--mode", choices=["baseline", "periodic_binary", "regex"], default="baseline")
    parser.add_argument("--config-regex", default="", help="Config-name regex used when --mode regex")
    parser.add_argument("--label", default="", help="Output filename prefix used when --mode regex")
    parser.add_argument("--max-methods", type=int, default=9, help="Max methods plotted for periodic_binary/regex modes")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.mode
    if args.mode == "baseline":
        methods = [
            "single_rmse",
            "single_mae",
            "single_physics",
            "binary_rmse_mae_0.5_0.5",
            "cyclic_abs_sine",
            "adaptive_abs_sine",
        ]
        methods = [m for m in methods if m in set(df["config"].astype(str))]
    elif args.mode == "regex":
        if not args.config_regex:
            print("--config-regex is required with --mode regex")
            return 1
        selected = df[df["config"].astype(str).str.contains(args.config_regex, regex=True)]
        methods = sorted(selected["config"].astype(str).unique().tolist())
        if len(methods) > args.max_methods:
            methods = methods[: args.max_methods]
        prefix = args.label or "regex"
    else:
        periodic = df[df["config"].astype(str).str.contains(r"binary_.*__cyclic_", regex=True)]
        methods = sorted(periodic["config"].astype(str).unique().tolist())
        if len(methods) > args.max_methods:
            methods = methods[: args.max_methods]

    if not methods:
        print("No methods found for plotting mode", args.mode)
        return 1

    for metric, label in METRICS.items():
        plot_metric(df, metric, label, out_dir / f"{prefix}_{metric}.png", methods)

    pd.DataFrame({"methods": methods}).to_csv(out_dir / f"{prefix}_methods_used.csv", index=False)
    print(f"Saved plots to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
