"""Probe-3/exploit-3 batch strategy study: each 6-epoch round probes three
batch sizes, then reuses the probe whose batch loss was highest (per user rule;
a lowest-loss contrast variant is included). n=1000 per config.
Data: asine_study_20261128/probe3/results.csv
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

OUT = ROOT / "asine_study_20261128" / "probe3"
TRIALS = 1000
SEED_OFFSET = 1300000

CONFIGS = [
    {"name": "probe3high_fixed", "weights": "static_equal", "batch": "probe3",
     "probe_sizes": [8, 32, 120], "probe_pick": "high"},
    {"name": "probe3high_random", "weights": "static_equal", "batch": "probe3",
     "probe_random": True, "probe_pick": "high"},
    {"name": "probe3low_fixed", "weights": "static_equal", "batch": "probe3",
     "probe_sizes": [8, 32, 120], "probe_pick": "low"},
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
    dd.notify("started", f"probe3 study: 3-probe/3-exploit batch strategy, {len(CONFIGS)} configs x {TRIALS} trials.")
    rows = []
    with ProcessPoolExecutor(max_workers=24) as pool:
        futures = [pool.submit(dd.run_one, spec, SEED_OFFSET + i * len(CONFIGS) + j, data)
                   for i in range(TRIALS) for j, spec in enumerate(CONFIGS)]
        for done, fut in enumerate(as_completed(futures), 1):
            rows.append(fut.result())
            if done % 600 == 0:
                print(f"{done}/{len(futures)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    g = df.groupby("config").agg(n=("trial", "count"), rmse=("final_rmse", "mean"),
                                 mae=("final_mae", "mean"), phys=("final_physics", "mean"),
                                 acc=("final_accuracy", "mean"), t=("run_elapsed_sec", "mean"),
                                 batch=("mean_batch_size", "mean"))
    g["rmse2se"] = df.groupby("config")["final_rmse"].sem() * 2
    g["acc2se"] = df.groupby("config")["final_accuracy"].sem() * 2
    print(g.round(4).sort_values("rmse").to_string())
    dd.notify("completed", f"probe3 study done ({len(df)} runs). CSV: {OUT / 'results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
