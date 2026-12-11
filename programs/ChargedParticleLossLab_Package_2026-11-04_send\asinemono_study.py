"""Monotone-preserving adaptive sine (asinemono) study: frequency updates are
applied only when they keep the batch-size motion direction unchanged.
100 trials per config; results in asine_study_20261128/mono/results.csv
(kept out of the daemon's cycle folder so it cannot confuse the running daemon).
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

OUT = ROOT / "asine_study_20261128" / "mono"
TRIALS = 100
SEED_OFFSET = 1100000

CONFIGS = [
    {"name": "asinemono_base", "weights": "static_equal", "batch": "adaptive_sine_mono",
     "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.05},
    {"name": "asinemono_start_high", "weights": "static_equal", "batch": "adaptive_sine_mono",
     "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.05, "af_start": "high"},
]


def main() -> int:
    mp.freeze_support()
    OUT.mkdir(parents=True, exist_ok=True)
    sim, _ = rx._prepare_sim_data(particle_df=None, n_particles=400, steps=1000, dt=0.01,
                                  magnetic_field=np.array([0.0, 0.0, 1.0]), sim_seed=dd.SIM_SEED)
    X, Y, aux = rx.build_dataset(sim)
    data = {"X": X, "Y": Y, "mass": aux["mass"], "charge": aux["charge"], "v0": aux["v0"],
            "energy0": aux["energy0"], "target_scale": float(aux["target_scale"][0]),
            "B": np.array([0.0, 0.0, 1.0]), "dt_total": 10.0}
    dd.notify("started", f"asinemono study: monotone-preserving adaptive sine, "
                         f"{len(CONFIGS)} configs x {TRIALS} trials.")
    rows = []
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(dd.run_one, spec, SEED_OFFSET + i * len(CONFIGS) + j, data)
                   for i in range(TRIALS) for j, spec in enumerate(CONFIGS)]
        for fut in as_completed(futures):
            rows.append(fut.result())
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    g = df.groupby("config").agg(n=("trial", "count"), rmse=("final_rmse", "mean"),
                                 mae=("final_mae", "mean"), acc=("final_accuracy", "mean"),
                                 t=("run_elapsed_sec", "mean"), batch=("mean_batch_size", "mean"),
                                 fmean=("freq_mean", "mean"), blocked=("freq_blocked_frac", "mean"))
    g["rmse2se"] = df.groupby("config")["final_rmse"].sem() * 2
    print(g.round(4).to_string())
    dd.notify("completed", f"asinemono study done ({len(df)} runs). CSV: {OUT / 'results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
