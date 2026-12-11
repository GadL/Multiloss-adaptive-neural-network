"""Boost probe3 high-vs-low to n=8000 each, plus new loss-per-batch variants:
  probe3lpb_fixed : probe3 picking HIGHEST loss/batch-size
  asine_lpb       : adaptive-frequency sine driven by delta(loss/batch)
  asinemono_lpb   : monotone-gated variant with the same signal
All in one parallel pool (24 workers). Appends to the respective CSVs.
"""
from __future__ import annotations

import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run_experiments as rx  # noqa: E402
import ddrnn_experiments as dd  # noqa: E402

PROBE_CSV = ROOT / "asine_study_20261128" / "probe3" / "results.csv"
LPB_DIR = ROOT / "asine_study_20261128" / "lpb"
SEED_OFFSET = 1400000

BOOST = [
    ({"name": "probe3high_fixed", "weights": "static_equal", "batch": "probe3",
      "probe_sizes": [8, 32, 120], "probe_pick": "high"}, 7000),
    ({"name": "probe3low_fixed", "weights": "static_equal", "batch": "probe3",
      "probe_sizes": [8, 32, 120], "probe_pick": "low"}, 7000),
]
NEW = [
    ({"name": "probe3lpb_fixed", "weights": "static_equal", "batch": "probe3",
      "probe_sizes": [8, 32, 120], "probe_pick": "high_lpb"}, 1000),
    ({"name": "asine_lpb", "weights": "static_equal", "batch": "adaptive_sine",
      "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.05,
      "af_signal": "loss_per_batch"}, 1000),
    ({"name": "asinemono_lpb", "weights": "static_equal", "batch": "adaptive_sine_mono",
      "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.05,
      "af_signal": "loss_per_batch"}, 1000),
]


def main() -> int:
    mp.freeze_support()
    LPB_DIR.mkdir(parents=True, exist_ok=True)
    sim, _ = rx._prepare_sim_data(particle_df=None, n_particles=400, steps=1000, dt=0.01,
                                  magnetic_field=np.array([0.0, 0.0, 1.0]), sim_seed=dd.SIM_SEED)
    X, Y, aux = rx.build_dataset(sim)
    data = {"X": X, "Y": Y, "mass": aux["mass"], "charge": aux["charge"], "v0": aux["v0"],
            "energy0": aux["energy0"], "target_scale": float(aux["target_scale"][0]),
            "B": np.array([0.0, 0.0, 1.0]), "dt_total": 10.0}
    dd.notify("started", "probe3 boost (high vs low -> n=8000) + loss-per-batch variants "
                         "(probe3lpb, asine_lpb, asinemono_lpb).")
    jobs = []
    seed = SEED_OFFSET
    for spec, count in BOOST + NEW:
        for _ in range(count):
            jobs.append((spec, seed)); seed += 1
    boost_rows, new_rows = [], []
    new_names = {s["name"] for s, _ in NEW}
    with ProcessPoolExecutor(max_workers=24) as pool:
        futures = [pool.submit(dd.run_one, spec, s - dd.TRAIN_SEED_BASE, data) for spec, s in jobs]
        for done, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            (new_rows if row["config"] in new_names else boost_rows).append(row)
            if done % 2000 == 0:
                print(f"{done}/{len(futures)}", flush=True)
                dd.notify("progress", f"probe3/lpb campaign: {done}/{len(futures)} runs done.")
    probe_df = pd.concat([pd.read_csv(PROBE_CSV), pd.DataFrame(boost_rows)], ignore_index=True)
    probe_df.to_csv(PROBE_CSV, index=False)
    pd.DataFrame(new_rows).to_csv(LPB_DIR / "results.csv", index=False)

    df = pd.concat([probe_df, pd.DataFrame(new_rows)], ignore_index=True)
    g = df.groupby("config").agg(n=("trial", "count"), rmse=("final_rmse", "mean"),
                                 mae=("final_mae", "mean"), acc=("final_accuracy", "mean"),
                                 t_mean=("run_elapsed_sec", "mean"), t_2se=("run_elapsed_sec", "sem"),
                                 batch=("mean_batch_size", "mean"))
    g["t_2se"] = 2 * g["t_2se"]
    g["rmse2se"] = df.groupby("config")["final_rmse"].sem() * 2
    print(g.round(4).sort_values("rmse").to_string())
    hi = df[df["config"] == "probe3high_fixed"]["final_rmse"]
    lo = df[df["config"] == "probe3low_fixed"]["final_rmse"]
    gap = lo.mean() - hi.mean()
    bars = 2 * hi.sem() + 2 * lo.sem()
    print(f"\nhigh vs low: gap {gap:+.5f}, bars {bars:.5f} -> "
          f"{'SIGNIFICANT' if abs(gap) > bars else 'not significant'}")
    dd.notify("completed", f"probe3/lpb campaign done ({len(df)} total rows). "
                           f"high-vs-low gap {gap:+.4f} vs bars {bars:.4f}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
