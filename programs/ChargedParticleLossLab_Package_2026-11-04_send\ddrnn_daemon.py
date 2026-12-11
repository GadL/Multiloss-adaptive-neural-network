"""24-hour ddrnn daemon: after the base study, alternate between
(a) running NEW controller variations from a queue, and
(b) boost cycles adding trials to configs whose +-2SE intervals still overlap
    ("increasing distance").

Stops on: 24 h deadline, STOP_DDRNN.txt in the package root, or queue empty
AND no remaining separable overlaps. Appends per-cycle CSVs under
ddrnn_study_20261126/daemon/, logs to ddrnn_daemon_status.csv.
"""
from __future__ import annotations

import math
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import multiprocessing as mp  # noqa: E402
import run_experiments as rx  # noqa: E402
import ddrnn_experiments as dd  # noqa: E402

DEADLINE = time.time() + 24 * 3600
STOP_FILE = ROOT / "STOP_DDRNN.txt"
DAEMON_DIR = dd.OUT_DIR / "daemon"
STATUS = ROOT / "ddrnn_daemon_status.csv"
METRICS = {"final_total": True, "final_rmse": True, "final_mae": True,
           "final_physics": True, "final_accuracy": False, "best_total": True}
TRIALS_PER_VARIANT = 10
BOOST_TRIALS = 5
MAX_BOOST_CONFIGS = 6

# ---- variation queue (new setups; names are self-describing) ----------------
VARIATIONS = [
    {"name": "ddrnn_eps01", "weights": "ddrnn", "eps": 0.01, "batch": "full"},
    {"name": "ddrnn_eps05", "weights": "ddrnn", "eps": 0.05, "batch": "full"},
    {"name": "ddrnn_eps20", "weights": "ddrnn", "eps": 0.20, "batch": "full"},
    {"name": "ddrnn_eps30", "weights": "ddrnn", "eps": 0.30, "batch": "full"},
    {"name": "ddrnn_blend20", "weights": "ddrnn_blend", "eps": 0.02, "blend": 0.20, "batch": "full"},
    {"name": "ddrnn_blend50", "weights": "ddrnn_blend", "eps": 0.02, "blend": 0.50, "batch": "full"},
    {"name": "ddrnn_blend80", "weights": "ddrnn_blend", "eps": 0.02, "blend": 0.80, "batch": "full"},
    {"name": "ddrnn_window9", "weights": "ddrnn", "eps": 0.02, "window": 9, "batch": "full"},
    {"name": "ddrnn_window36", "weights": "ddrnn", "eps": 0.02, "window": 36, "batch": "full"},
    {"name": "ddrnn_lr3e2", "weights": "ddrnn", "eps": 0.02, "dd_lr": 3e-2, "batch": "full"},
    {"name": "ddrnn_lr1e3", "weights": "ddrnn", "eps": 0.02, "dd_lr": 1e-3, "batch": "full"},
    {"name": "batchctrl_fine", "weights": "static_equal", "batch": "ctrl", "explore": 0.0,
     "candidates": [4, 8, 12, 16, 24, 32, 48, 64, 96, 120]},
    {"name": "batchctrl_coarse", "weights": "static_equal", "batch": "ctrl", "explore": 0.0,
     "candidates": [32, 64, 120]},
    {"name": "batchctrl_small_only", "weights": "static_equal", "batch": "ctrl", "explore": 0.0,
     "candidates": [8, 16, 32]},
    {"name": "batchctrl_explore05", "weights": "static_equal", "batch": "ctrl", "explore": 0.05},
    {"name": "batchctrl_explore30", "weights": "static_equal", "batch": "ctrl", "explore": 0.30},
    {"name": "nnadaptive_plus_batchctrl", "weights": "nn_adaptive", "batch": "ctrl", "explore": 0.0},
    {"name": "ddrnn_blend_plus_batchctrl", "weights": "ddrnn_blend", "eps": 0.02, "batch": "ctrl", "explore": 0.0},
    {"name": "ddrnn_eps10_plus_batchctrl", "weights": "ddrnn", "eps": 0.10, "batch": "ctrl", "explore": 0.0},
    {"name": "ddrnn_window36_blend", "weights": "ddrnn_blend", "eps": 0.02, "window": 36, "batch": "full"},
]
ALL_SPECS = {s["name"]: s for s in dd.CONFIGS}
ALL_SPECS.update({s["name"]: s for s in VARIATIONS})


def load_all() -> pd.DataFrame:
    frames = []
    base = dd.OUT_DIR / "ddrnn_results.csv"
    if base.exists():
        frames.append(pd.read_csv(base))
    for p in sorted(DAEMON_DIR.glob("cycle_*.csv")):
        frames.append(pd.read_csv(p))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def overlapping_configs(df: pd.DataFrame) -> tuple[list[str], dict[str, int]]:
    targets: set[str] = set()
    counts: dict[str, int] = {}
    for metric, lower in METRICS.items():
        if metric not in df.columns:
            continue
        stats = {}
        for cfg, chunk in df.groupby("config"):
            vals = pd.to_numeric(chunk[metric], errors="coerce").dropna()
            if len(vals) < 2:
                continue
            se = float(vals.std(ddof=1) / math.sqrt(len(vals)))
            stats[cfg] = (float(vals.mean()), 2 * se)
        order = sorted(stats, key=lambda c: stats[c][0], reverse=not lower)[:8]
        n_over = 0
        for a, b in combinations(order, 2):
            la, ha = stats[a][0] - stats[a][1], stats[a][0] + stats[a][1]
            lb, hb = stats[b][0] - stats[b][1], stats[b][0] + stats[b][1]
            if max(la, lb) <= min(ha, hb):
                n_over += 1
                targets.add(a)
                targets.add(b)
        counts[metric] = n_over
    return sorted(targets)[:MAX_BOOST_CONFIGS], counts


def next_seed_base(df: pd.DataFrame) -> int:
    if df.empty or "seed" not in df.columns:
        return dd.TRAIN_SEED_BASE + 1000
    return int(pd.to_numeric(df["seed"], errors="coerce").max()) + 1


def run_batch(jobs: list[tuple[dict, int]], data: dict, cycle: int) -> int:
    rows = []
    with ProcessPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(run_job, spec, seed, data) for spec, seed in jobs]
        for fut in as_completed(futures):
            rows.append(fut.result())
    out = DAEMON_DIR / f"cycle_{cycle:04d}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return len(rows)


def run_job(spec: dict, seed: int, data: dict) -> dict:
    # dd.run_one derives its own seed from TRAIN_SEED_BASE + trial, so pass the
    # offset as the trial index to keep every daemon run on a fresh seed.
    return dd.run_one(spec, seed - dd.TRAIN_SEED_BASE, data)


def log(cycle: int, kind: str, detail: str, counts: dict[str, int]) -> None:
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "cycle": cycle,
           "kind": kind, "detail": detail,
           **{f"overlap_{m}": counts.get(m, -1) for m in METRICS}}
    pd.DataFrame([row]).to_csv(STATUS, mode="a", header=not STATUS.exists(), index=False)
    print(f"[cycle {cycle}] {kind}: {detail} overlaps={counts}", flush=True)


def main() -> int:
    mp.freeze_support()
    DAEMON_DIR.mkdir(parents=True, exist_ok=True)
    while not (dd.OUT_DIR / "ddrnn_results.csv").exists():
        print("[wait] base ddrnn study not finished; sleeping 120s", flush=True)
        time.sleep(120)

    sim, _ = rx._prepare_sim_data(particle_df=None, n_particles=400, steps=1000, dt=0.01,
                                  magnetic_field=np.array([0.0, 0.0, 1.0]), sim_seed=dd.SIM_SEED)
    X, Y, aux = rx.build_dataset(sim)
    data = {"X": X, "Y": Y, "mass": aux["mass"], "charge": aux["charge"], "v0": aux["v0"],
            "energy0": aux["energy0"], "target_scale": float(aux["target_scale"][0]),
            "B": np.array([0.0, 0.0, 1.0]), "dt_total": 10.0}

    dd.notify("started", f"ddrnn 24h daemon: {len(VARIATIONS)} queued variations + overlap boosts.")
    queue = list(VARIATIONS)
    cycle = 0
    try:
        while True:
            if STOP_FILE.exists():
                print("stop file found; exiting", flush=True)
                break
            if time.time() > DEADLINE:
                print("24h deadline reached; exiting", flush=True)
                break
            df = load_all()
            targets, counts = overlapping_configs(df)
            seed0 = next_seed_base(df)
            cycle += 1
            # Every 3rd cycle (or when the queue is empty) boost overlaps;
            # otherwise run the next queued variations.
            boost_turn = (cycle % 3 == 0) or not queue
            if boost_turn and targets:
                jobs = [(ALL_SPECS[c], seed0 + i * len(targets) + j)
                        for i in range(BOOST_TRIALS) for j, c in enumerate(targets)]
                n = run_batch(jobs, data, cycle)
                log(cycle, "boost", f"{len(targets)} configs x {BOOST_TRIALS} trials ({n} runs)", counts)
            elif queue:
                variants = [queue.pop(0) for _ in range(min(2, len(queue)))]
                jobs = [(v, seed0 + i * len(variants) + j)
                        for i in range(TRIALS_PER_VARIANT) for j, v in enumerate(variants)]
                n = run_batch(jobs, data, cycle)
                log(cycle, "variation", ", ".join(v["name"] for v in variants) + f" ({n} runs)", counts)
            elif targets:
                continue  # handled by boost_turn branch next loop
            else:
                log(cycle, "done", "queue empty and no separable overlaps", counts)
                break
            if cycle % 4 == 0:
                dd.notify("progress", f"ddrnn daemon cycle {cycle}: queue={len(queue)} overlaps={counts}")
    except Exception:
        dd.notify("failed", f"ddrnn daemon crashed:\n{traceback.format_exc()[-800:]}", priority="high")
        raise

    # final merged CSV + figures over everything
    df = load_all()
    merged = dd.OUT_DIR / "ddrnn_results_all.csv"
    df.to_csv(merged, index=False)
    global_methods = sorted(df["config"].unique())
    dd.CONFIGS[:] = [{"name": m} for m in global_methods]  # plot every config seen
    statuses = [dd.build_fig(df, metric) for metric in dd.FIG_METRICS]
    ok = sum(1 for s in statuses if s["status"] == "ok")
    _, counts = overlapping_configs(df)
    dd.notify("completed", f"ddrnn daemon finished after {cycle} cycles: {len(df)} total runs, "
                           f"{ok} final figure sets, remaining top-8 overlaps: {counts}. CSV: {merged}")
    print(f"DAEMON DONE cycles={cycle} runs={len(df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
