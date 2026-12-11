"""Standalone study of the two NEW batch-size optimizer objectives:
  ThroughputRNN (batchctrl_throughput): maximize loss * batch_size / time
  LossRateRNN   (batchctrl_lossrate):   maximize loss / time
Compared against the original logM objective (batchctrl_only_greedy) and the
full-batch control using the daemon's accumulated high-n data.
Runs 10 trials each; writes ddrnn_study_20261126/batch_objectives/results.csv.
Kept OUT of the daemon folder so the running daemon is unaffected.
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

OUT = dd.OUT_DIR / "batch_objectives"
TRIALS = 10
SEED_OFFSET = 900000  # far from base-study and daemon seed ranges

CONFIGS = [
    {"name": "batchctrl_throughput", "weights": "static_equal", "batch": "ctrl",
     "explore": 0.0, "batch_metric": "throughput"},
    {"name": "batchctrl_lossrate", "weights": "static_equal", "batch": "ctrl",
     "explore": 0.0, "batch_metric": "lossrate"},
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
    dd.notify("started", "New batch objectives study: ThroughputRNN (loss*batch/time) and "
                         "LossRateRNN (loss/time), 10 trials each.")
    rows = []
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(dd.run_one, spec, SEED_OFFSET + i * len(CONFIGS) + j, data)
                   for i in range(TRIALS) for j, spec in enumerate(CONFIGS)]
        for fut in as_completed(futures):
            rows.append(fut.result())
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    g = df.groupby("config").agg(n=("trial", "count"), rmse=("final_rmse", "mean"),
                                 mae=("final_mae", "mean"), phys=("final_physics", "mean"),
                                 acc=("final_accuracy", "mean"), best=("best_total", "mean"),
                                 t=("run_elapsed_sec", "mean"), batch=("mean_batch_size", "mean"))
    print(g.round(4).to_string())
    dd.notify("completed", f"Batch objectives study done ({len(df)} runs). CSV: {OUT / 'results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
