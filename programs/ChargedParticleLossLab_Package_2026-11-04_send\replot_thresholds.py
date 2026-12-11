"""Re-plot the threshold study from the existing CSV (no new experiments)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import threshold_experiments as te  # noqa: E402

df = pd.read_csv(ROOT / "threshold_study_20261125" / "threshold_results.csv")
methods = sorted(df["model"].unique())
statuses = [te.build_threshold_set(df, methods, metric) for metric in te.FIG_METRICS]
ok = sum(1 for s in statuses if s["status"] == "ok")
print(f"threshold replots: {ok}/{len(statuses)} OK -> {te.FIG_ROOT}")
