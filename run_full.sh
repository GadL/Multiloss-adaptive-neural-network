#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

python3 -m pip install -r requirements.txt
python3 run_experiments.py \
  --output-dir outputs_full \
  --particles 400 \
  --steps 1000 \
  --epochs 140 \
  --runs-per-config 10 \
  --extra-runs-if-overlap 10 \
  --workers 8 \
  --se-target 0.02 \
  --stability-window 5 \
  --se-slope-target 0.0025 \
  --hidden-dim 24 \
  --progress-every 25 \
  --lr 0.01 \
  --dt 0.01

python3 analyze_results.py \
  --results-csv outputs_full/experiment_results.csv \
  --output-dir outputs_full/analysis

echo "Full run complete: $SCRIPT_DIR/outputs_full"
