from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _se(series: pd.Series) -> float:
    values = series.astype(float).to_numpy()
    if values.size <= 1:
        return 0.0
    return float(np.std(values, ddof=1) / np.sqrt(values.size))


def aggregate(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    # Build grouped summary tables with means and standard errors per metric.
    grouped = (
        df.groupby(group_cols, as_index=False)
        .agg(
            runs=("run_idx", "count"),
            final_rmse_mean=("final_rmse", "mean"),
            final_rmse_se=("final_rmse", _se),
            final_mae_mean=("final_mae", "mean"),
            final_mae_se=("final_mae", _se),
            final_physics_mean=("final_physics", "mean"),
            final_physics_se=("final_physics", _se),
            final_accuracy_mean=("final_accuracy", "mean"),
            final_accuracy_se=("final_accuracy", _se),
            best_rmse_mean=("best_rmse", "mean"),
            best_rmse_se=("best_rmse", _se),
            best_mae_mean=("best_mae", "mean"),
            best_mae_se=("best_mae", _se),
            best_physics_mean=("best_physics", "mean"),
            best_physics_se=("best_physics", _se),
            best_accuracy_mean=("best_accuracy", "mean"),
            best_accuracy_se=("best_accuracy", _se),
            best_total_mean=("best_total", "mean"),
            best_total_se=("best_total", _se),
            epoch_best_rmse_mean=("epoch_best_rmse", "mean"),
            epoch_best_mae_mean=("epoch_best_mae", "mean"),
            epoch_best_physics_mean=("epoch_best_physics", "mean"),
            epoch_90pct_rmse_mean=("epoch_reach_90pct_best_gap_rmse", "mean"),
            epoch_90pct_mae_mean=("epoch_reach_90pct_best_gap_mae", "mean"),
            epoch_90pct_physics_mean=("epoch_reach_90pct_best_gap_physics", "mean"),
        )
        .sort_values(group_cols)
    )
    return grouped


def draw_heatmap(pivot: pd.DataFrame, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(8, 1.2 * pivot.shape[1]), max(5, 0.5 * pivot.shape[0])))
    data = pivot.to_numpy(dtype=float)
    im = ax.imshow(data, aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_xticklabels(list(pivot.columns), rotation=35, ha="right")
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_yticklabels(list(pivot.index))
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="best_total_mean")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def draw_bar(df: pd.DataFrame, category_col: str, value_col: str, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    labels = df[category_col].astype(str).tolist()
    values = df[value_col].astype(float).to_numpy()
    ax.bar(np.arange(len(labels)), values)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=55, ha="right")
    ax.set_ylabel(value_col)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_analysis(results_csv: Path, out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(results_csv)

    # Three requested grouping views: method only, weights only, and both.
    by_method = aggregate(df, ["config", "mode", "schedule", "loss_family"])
    by_weights = aggregate(df, ["init_weight_profile", "init_weight_rmse", "init_weight_mae", "init_weight_physics"])
    by_both = aggregate(df, ["config", "mode", "init_weight_profile"])

    by_method_csv = out_dir / "analysis_by_method.csv"
    by_weights_csv = out_dir / "analysis_by_weights.csv"
    by_both_csv = out_dir / "analysis_by_method_and_weights.csv"

    by_method.to_csv(by_method_csv, index=False)
    by_weights.to_csv(by_weights_csv, index=False)
    by_both.to_csv(by_both_csv, index=False)

    # Heatmap: config/method vs initial weight profile.
    heatmap_method_weights = out_dir / "heatmap_best_total_method_vs_weight.png"
    pivot1 = by_both.pivot(index="config", columns="init_weight_profile", values="best_total_mean").sort_index()
    draw_heatmap(pivot1, "Best Total Loss Mean: Method vs Initial Weight Profile", heatmap_method_weights)

    # Heatmap: training mode vs initial weight profile.
    heatmap_mode_weights = out_dir / "heatmap_best_total_mode_vs_weight.png"
    mode_weight = (
        df.groupby(["mode", "init_weight_profile"], as_index=False)["best_total"]
        .mean()
        .rename(columns={"best_total": "best_total_mean"})
    )
    pivot2 = mode_weight.pivot(index="mode", columns="init_weight_profile", values="best_total_mean").sort_index()
    draw_heatmap(pivot2, "Best Total Loss Mean: Mode vs Initial Weight Profile", heatmap_mode_weights)

    # Bar chart: top-performing methods by best_total mean.
    bar_best_methods = out_dir / "bar_top_methods_best_total.png"
    method_rank = by_method.sort_values("best_total_mean", ascending=True).head(15).copy()
    method_rank["method_label"] = method_rank["config"] + " | " + method_rank["mode"]
    draw_bar(method_rank, "method_label", "best_total_mean", "Top Methods by Best Total Mean", bar_best_methods)

    table_se_n = out_dir / "analysis_se_n_table.csv"
    table = by_both[[
        "config",
        "mode",
        "init_weight_profile",
        "runs",
        "best_total_mean",
        "best_total_se",
        "final_rmse_mean",
        "final_rmse_se",
        "final_mae_mean",
        "final_mae_se",
        "final_physics_mean",
        "final_physics_se",
        "final_accuracy_mean",
        "final_accuracy_se",
    ]].copy()
    table.to_csv(table_se_n, index=False)

    return {
        "by_method_csv": str(by_method_csv),
        "by_weights_csv": str(by_weights_csv),
        "by_both_csv": str(by_both_csv),
        "heatmap_method_weights": str(heatmap_method_weights),
        "heatmap_mode_weights": str(heatmap_mode_weights),
        "bar_best_methods": str(bar_best_methods),
        "analysis_se_n_table": str(table_se_n),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze charged particle experiment results")
    parser.add_argument("--results-csv", type=str, required=True, help="Path to experiment_results.csv")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for analysis outputs")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    outputs = run_analysis(Path(args.results_csv).expanduser().resolve(), Path(args.output_dir).expanduser().resolve())
    for key, value in outputs.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
