from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    project_dir = Path(__file__).resolve().parent
    out_dir = project_dir / "outputs_smoke"
    analysis_dir = out_dir / "analysis"

    cmd = [
        sys.executable,
        str(project_dir / "run_experiments.py"),
        "--output-dir",
        str(out_dir),
        "--particles",
        "80",
        "--steps",
        "300",
        "--epochs",
        "24",
        "--runs-per-config",
        "2",
        "--extra-runs-if-overlap",
        "1",
        "--workers",
        "8",
        "--lr",
        "0.01",
        "--dt",
        "0.01",
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        return proc.returncode

    print(proc.stdout)

    analyze_cmd = [
        sys.executable,
        str(project_dir / "analyze_results.py"),
        "--results-csv",
        str(out_dir / "experiment_results.csv"),
        "--output-dir",
        str(analysis_dir),
    ]
    analyze_proc = subprocess.run(analyze_cmd, capture_output=True, text=True)
    if analyze_proc.returncode != 0:
        print(analyze_proc.stdout)
        print(analyze_proc.stderr)
        return analyze_proc.returncode

    print(analyze_proc.stdout)

    expected = [
        out_dir / "particle_data.csv",
        out_dir / "experiment_results.csv",
        out_dir / "experiment_summary.csv",
        out_dir / "weight_history_sample.csv",
        out_dir / "run_metadata.json",
        analysis_dir / "analysis_by_method.csv",
        analysis_dir / "analysis_by_weights.csv",
        analysis_dir / "analysis_by_method_and_weights.csv",
        analysis_dir / "heatmap_best_total_method_vs_weight.png",
        analysis_dir / "heatmap_best_total_mode_vs_weight.png",
        analysis_dir / "bar_top_methods_best_total.png",
        analysis_dir / "analysis_se_n_table.csv",
    ]

    missing = [str(p) for p in expected if not p.exists()]
    if missing:
        print("Missing outputs:")
        print("\n".join(missing))
        return 2

    meta = json.loads((out_dir / "run_metadata.json").read_text())
    print("Smoke test completed.")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
