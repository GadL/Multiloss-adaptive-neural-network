import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run_experiments as rx
import ddrnn_experiments as dd
from asinemono_study import CONFIGS, OUT

EXTRA = 900  # 100 -> 1000 per config
SEED_OFFSET = 1200000


def main() -> int:
    mp.freeze_support()
    sim, _ = rx._prepare_sim_data(particle_df=None, n_particles=400, steps=1000, dt=0.01,
                                  magnetic_field=np.array([0.0, 0.0, 1.0]), sim_seed=dd.SIM_SEED)
    X, Y, aux = rx.build_dataset(sim)
    data = {"X": X, "Y": Y, "mass": aux["mass"], "charge": aux["charge"], "v0": aux["v0"],
            "energy0": aux["energy0"], "target_scale": float(aux["target_scale"][0]),
            "B": np.array([0.0, 0.0, 1.0]), "dt_total": 10.0}
    rows = []
    with ProcessPoolExecutor(max_workers=24) as pool:
        futures = [pool.submit(dd.run_one, spec, SEED_OFFSET + i * len(CONFIGS) + j, data)
                   for i in range(EXTRA) for j, spec in enumerate(CONFIGS)]
        for done, fut in enumerate(as_completed(futures), 1):
            rows.append(fut.result())
            if done % 400 == 0:
                print(f"{done}/{len(futures)}", flush=True)
    out_csv = OUT / "results.csv"
    df = pd.concat([pd.read_csv(out_csv), pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(out_csv, index=False)
    g = df.groupby("config").agg(n=("trial", "count"), rmse=("final_rmse", "mean"),
                                 mae=("final_mae", "mean"), acc=("final_accuracy", "mean"),
                                 t=("run_elapsed_sec", "mean"), blocked=("freq_blocked_frac", "mean"))
    g["rmse2se"] = df.groupby("config")["final_rmse"].sem() * 2
    g["acc2se"] = df.groupby("config")["final_accuracy"].sem() * 2
    print(g.round(4).to_string())
    dd.notify("completed", f"asinemono boost done: both variants at n~1000. CSV: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
