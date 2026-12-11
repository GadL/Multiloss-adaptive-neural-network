#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

python3 -m pip install -r requirements.txt
python3 run_experiments.py \
  --output-dir outputs_dryrun_1of10 \
  --particles 40 \
  --steps 100 \
  --epochs 100 \
  --runs-per-config 1 \
  --extra-runs-if-overlap 1 \
  --workers 4 \
  --se-target 0.05 \
  --stability-window 3 \
  --se-slope-target 0.01 \
  --hidden-dim 24 \
  --progress-every 8

python3 analyze_results.py \
  --results-csv outputs_dryrun_1of10/experiment_results.csv \
  --output-dir outputs_dryrun_1of10/analysis

echo "Dry run complete: $SCRIPT_DIR/outputs_dryrun_1of10"
