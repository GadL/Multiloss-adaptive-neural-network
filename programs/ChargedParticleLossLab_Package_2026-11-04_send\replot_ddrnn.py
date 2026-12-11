"""Re-plot the full ddrnn study (daemon + batch objectives + sine batch) into
figures_ddrnn_20261127/."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import ddrnn_experiments as dd  # noqa: E402

dd.FIG_ROOT = ROOT / "figures_ddrnn_20261127"
frames = [pd.read_csv(ROOT / "ddrnn_study_20261126" / "ddrnn_results_all.csv"),
          pd.read_csv(ROOT / "ddrnn_study_20261126" / "batch_objectives" / "results.csv"),
          pd.read_csv(ROOT / "ddrnn_study_20261126" / "sine_batch" / "results.csv")]
df = pd.concat(frames, ignore_index=True)
dd.CONFIGS[:] = [{"name": m} for m in sorted(df["config"].unique())]
statuses = [dd.build_fig(df, metric) for metric in dd.FIG_METRICS]
ok = sum(1 for s in statuses if s["status"] == "ok")
df.to_csv(ROOT / "ddrnn_study_20261126" / "ddrnn_results_complete.csv", index=False)
print(f"ddrnn replots: {ok}/{len(statuses)} OK -> {dd.FIG_ROOT} ({df['config'].nunique()} configs, {len(df)} runs)")
