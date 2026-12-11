#!/bin/zsh
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if command -v python3 >/dev/null 2>&1; then
  PY_CMD="python3"
elif command -v py >/dev/null 2>&1; then
  PY_CMD="py -3"
else
  echo "Python not found. Install Python 3 and try again."
  exit 1
fi

echo "Starting one-click run (quick mode)..."
eval "$PY_CMD one_click_run.py --mode quick"

echo ""
echo "Finished. Press Enter to close."
read -r
