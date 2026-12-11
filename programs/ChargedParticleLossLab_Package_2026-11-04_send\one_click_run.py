from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="One-click launcher for Charged Particle Loss Lab")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick", help="Run profile")
    parser.add_argument("--no-analyze", action="store_true", help="Skip analysis step")
    parser.add_argument("--instance-id", type=str, default="auto", help="Instance ID for shared-output safety")
    return parser


def run_cmd(command: list[str], cwd: Path) -> None:
    print("$", " ".join(command))
    subprocess.run(command, cwd=str(cwd), check=True)


def main() -> int:
    args = build_parser().parse_args()
    root = Path(__file__).resolve().parent

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = root / "one_click_outputs" / f"{stamp}_{args.mode}"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_args_quick = [
        "--particles", "120",
        "--steps", "200",
        "--epochs", "100",
        "--runs-per-config", "1",
        "--extra-runs-if-overlap", "0",
        "--workers", "4",
        "--hidden-dim", "16",
        "--hidden-layers", "4",
        "--validation-fraction", "0.3",
        "--significance-permutations", "200",
        "--progress-every", "50",
    ]

    run_args_full = [
        "--particles", "800",
        "--steps", "1200",
        "--epochs", "140",
        "--runs-per-config", "4",
        "--extra-runs-if-overlap", "4",
        "--workers", "6",
        "--hidden-dim", "48",
        "--hidden-layers", "4",
        "--validation-fraction", "0.3",
        "--significance-permutations", "600",
        "--progress-every", "20",
    ]

    selected = run_args_quick if args.mode == "quick" else run_args_full

    run_command = [
        sys.executable,
        "run_experiments.py",
        "--output-dir",
        str(out_dir),
        "--instance-id",
        args.instance_id,
    ] + selected

    run_cmd(run_command, cwd=root)

    if not args.no_analyze:
        analyze_dir = out_dir / "analysis"
        analyze_command = [
            sys.executable,
            "analyze_results.py",
            "--results-csv",
            str(out_dir / "experiment_results.csv"),
            "--output-dir",
            str(analyze_dir),
        ]
        run_cmd(analyze_command, cwd=root)

    print("\nDone.")
    print("Output folder:", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
