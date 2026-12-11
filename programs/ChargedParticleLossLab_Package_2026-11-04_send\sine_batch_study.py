"""Sine-cycled batch size study: batch(e) = round(floor + A*(1 + sin(w*e))),
always above zero; 3 amplitudes x 3 frequencies, static equal weights,
10 trials x 1000 epochs each. Data: ddrnn_study_20261126/sine_batch/results.csv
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

OUT = dd.OUT_DIR / "sine_batch"
TRIALS = 10
SEED_OFFSET = 960000  # repeat pass; first pass used 950000

AMPS = [16.0, 32.0, 56.0]          # ranges [8,40], [8,72], [8,120] with floor 8
FREQS = [0.05, 0.5, 5.0]           # rad/epoch: periods ~126, ~12.6, ~1.26 epochs
CONFIGS = [
    {"name": f"batchsine_A{int(a)}_f{str(f).replace('.', 'p')}",
     "weights": "static_equal", "batch": "sine",
     "batch_amp": a, "batch_freq": f, "batch_floor": 8.0}
    for a in AMPS for f in FREQS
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
    dd.notify("started", f"Sine-batch study: {len(CONFIGS)} amplitude/frequency combos x {TRIALS} trials.")
    rows = []
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(dd.run_one, spec, SEED_OFFSET + i * len(CONFIGS) + j, data)
                   for i in range(TRIALS) for j, spec in enumerate(CONFIGS)]
        for fut in as_completed(futures):
            rows.append(fut.result())
    df = pd.DataFrame(rows)
    out_csv = OUT / "results.csv"
    if out_csv.exists():
        df = pd.concat([pd.read_csv(out_csv), df], ignore_index=True)
    df.to_csv(out_csv, index=False)
    g = df.groupby("config").agg(n=("trial", "count"), rmse=("final_rmse", "mean"),
                                 mae=("final_mae", "mean"), phys=("final_physics", "mean"),
                                 acc=("final_accuracy", "mean"), t=("run_elapsed_sec", "mean"),
                                 batch=("mean_batch_size", "mean")).round(4)
    print(g.sort_values("rmse").to_string())
    dd.notify("completed", f"Sine-batch study done ({len(df)} runs). CSV: {OUT / 'results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
