"""24-hour adaptive-frequency sine batch campaign (asine).

Controller: batch(e) = round(floor + A*(1 + sin(phase))), phase += f each
epoch. The frequency f is bounded by the training-data count (period in
[2, pool] epochs -> f in [2*pi/120, pi]), starts at the geometric middle, and
adapts each epoch: loss up/flat -> drift slowly in the current direction
(initially decreasing); loss down -> switch direction, with momentum factor
beta retaining part of the previous motion (f <- clip(f*exp(v))).

Cycle policy: run queued variations (10 trials each); every 3rd cycle boost the
configs still overlapping at +-2SE (least-sampled first). Stops on 24h
deadline, STOP_ASINE.txt, or queue empty + nothing separable.
"""
from __future__ import annotations

import math
import sys
import time
import traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run_experiments as rx  # noqa: E402
import ddrnn_experiments as dd  # noqa: E402

DEADLINE = time.time() + 24 * 3600
STOP_FILE = ROOT / "STOP_ASINE.txt"
OUT = ROOT / "asine_study_20261128"
STATUS = ROOT / "asine_daemon_status.csv"
METRICS = {"final_total": True, "final_rmse": True, "final_mae": True,
           "final_physics": True, "final_accuracy": False, "run_elapsed_sec": True}
TRIALS = 10
BOOST_TRIALS = 5
SEED_BASE = 980000

REFS = [
    {"name": "control_static_equal", "weights": "static_equal", "batch": "full"},
    {"name": "batchsine_A16_f0p5", "weights": "static_equal", "batch": "sine",
     "batch_amp": 16.0, "batch_freq": 0.5, "batch_floor": 8.0},
]
VARIATIONS = [
    {"name": "asine_base", "weights": "static_equal", "batch": "adaptive_sine",
     "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.05},
    {"name": "asine_beta02", "weights": "static_equal", "batch": "adaptive_sine",
     "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.2, "af_step": 0.05},
    {"name": "asine_beta08", "weights": "static_equal", "batch": "adaptive_sine",
     "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.8, "af_step": 0.05},
    {"name": "asine_step002", "weights": "static_equal", "batch": "adaptive_sine",
     "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.02},
    {"name": "asine_step015", "weights": "static_equal", "batch": "adaptive_sine",
     "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.15},
    {"name": "asine_amp8", "weights": "static_equal", "batch": "adaptive_sine",
     "batch_amp": 8.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.05},
    {"name": "asine_amp32", "weights": "static_equal", "batch": "adaptive_sine",
     "batch_amp": 32.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.05},
    {"name": "asine_start_low", "weights": "static_equal", "batch": "adaptive_sine",
     "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.05, "af_start": "low"},
    {"name": "asine_start_high", "weights": "static_equal", "batch": "adaptive_sine",
     "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.05, "af_start": "high"},
    {"name": "asine_tol1e3", "weights": "static_equal", "batch": "adaptive_sine",
     "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.05, "af_tol": 1e-3},
    {"name": "asine_ddrnnblend50", "weights": "ddrnn_blend", "eps": 0.02, "blend": 0.50,
     "batch": "adaptive_sine", "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.05},
    {"name": "asine_nnadaptive", "weights": "nn_adaptive", "batch": "adaptive_sine",
     "batch_amp": 16.0, "batch_floor": 8.0, "af_beta": 0.5, "af_step": 0.05},
]
ALL_SPECS = {s["name"]: s for s in REFS + VARIATIONS}


def load_all() -> pd.DataFrame:
    frames = []
    prior = ROOT / "ddrnn_study_20261126" / "ddrnn_results_complete.csv"
    if prior.exists():  # reuse existing reference data (control, fixed sine)
        p = pd.read_csv(prior)
        frames.append(p[p["config"].isin(ALL_SPECS)])
    for f in sorted(OUT.glob("cycle_*.csv")):
        frames.append(pd.read_csv(f))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def overlapping(df: pd.DataFrame) -> tuple[list[str], dict[str, int]]:
    targets: set[str] = set()
    counts: dict[str, int] = {}
    for metric, lower in METRICS.items():
        stats = {}
        for cfg, chunk in df.groupby("config"):
            if cfg not in ALL_SPECS:
                continue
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
    # boost least-sampled targets first (avoids the alphabetical bias of the
    # previous daemon)
    n_by_cfg = df.groupby("config").size()
    ordered = sorted(targets, key=lambda c: int(n_by_cfg.get(c, 0)))
    return ordered[:6], counts


def log(cycle: int, kind: str, detail: str, counts: dict[str, int]) -> None:
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "cycle": cycle,
           "kind": kind, "detail": detail,
           **{f"overlap_{m}": counts.get(m, -1) for m in METRICS}}
    pd.DataFrame([row]).to_csv(STATUS, mode="a", header=not STATUS.exists(), index=False)
    print(f"[cycle {cycle}] {kind}: {detail} overlaps={counts}", flush=True)


def main() -> int:
    mp.freeze_support()
    OUT.mkdir(exist_ok=True)
    sim, _ = rx._prepare_sim_data(particle_df=None, n_particles=400, steps=1000, dt=0.01,
                                  magnetic_field=np.array([0.0, 0.0, 1.0]), sim_seed=dd.SIM_SEED)
    X, Y, aux = rx.build_dataset(sim)
    data = {"X": X, "Y": Y, "mass": aux["mass"], "charge": aux["charge"], "v0": aux["v0"],
            "energy0": aux["energy0"], "target_scale": float(aux["target_scale"][0]),
            "B": np.array([0.0, 0.0, 1.0]), "dt_total": 10.0}
    dd.notify("started", f"asine 24h daemon: adaptive-frequency sine batch controller, "
                         f"{len(VARIATIONS)} variations + overlap boosts.")
    queue = list(VARIATIONS)
    cycle = 0
    seed = SEED_BASE
    try:
        while True:
            if STOP_FILE.exists():
                print("stop file found; exiting", flush=True)
                break
            if time.time() > DEADLINE:
                print("24h deadline reached; exiting", flush=True)
                break
            df = load_all()
            targets, counts = overlapping(df) if not df.empty else ([], {})
            cycle += 1
            boost_turn = (cycle % 3 == 0) or not queue
            jobs: list[tuple[dict, int]] = []
            if boost_turn and targets:
                for i in range(BOOST_TRIALS):
                    for cfg in targets:
                        jobs.append((ALL_SPECS[cfg], seed)); seed += 1
                kind, detail = "boost", f"{len(targets)} configs x {BOOST_TRIALS}"
            elif queue:
                variants = [queue.pop(0) for _ in range(min(2, len(queue)))]
                for i in range(TRIALS):
                    for v in variants:
                        jobs.append((v, seed)); seed += 1
                kind, detail = "variation", ", ".join(v["name"] for v in variants)
            elif targets:
                continue
            else:
                log(cycle, "done", "queue empty, nothing separable", counts)
                break
            rows = []
            with ProcessPoolExecutor(max_workers=10) as pool:
                futures = [pool.submit(dd.run_one, spec, s - dd.TRAIN_SEED_BASE, data) for spec, s in jobs]
                for fut in as_completed(futures):
                    rows.append(fut.result())
            pd.DataFrame(rows).to_csv(OUT / f"cycle_{cycle:04d}.csv", index=False)
            log(cycle, kind, f"{detail} ({len(rows)} runs)", counts)
            if cycle % 6 == 0:
                dd.notify("progress", f"asine daemon cycle {cycle}: queue={len(queue)} overlaps={counts}")
    except Exception:
        dd.notify("failed", f"asine daemon crashed:\n{traceback.format_exc()[-800:]}", priority="high")
        raise

    df = load_all()
    merged = OUT / "asine_results_all.csv"
    df.to_csv(merged, index=False)
    dd.FIG_ROOT = ROOT / "figures_asine_20261129"
    dd.CONFIGS[:] = [{"name": m} for m in sorted(df["config"].unique())]
    statuses = [dd.build_fig(df, metric) for metric in dd.FIG_METRICS]
    ok = sum(1 for s in statuses if s["status"] == "ok")
    _, counts = overlapping(df)
    dd.notify("completed", f"asine daemon finished after {cycle} cycles: {len(df)} rows, "
                           f"{ok} figure sets, overlaps: {counts}. CSV: {merged}")
    print(f"ASINE DAEMON DONE cycles={cycle} rows={len(df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
