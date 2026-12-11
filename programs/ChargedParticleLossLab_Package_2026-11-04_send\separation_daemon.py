"""24-hour separation daemon.

Each cycle:
 1. Merge all stage-4 + boost + prior cycle data (per-config metric samples).
 2. For each metric, take the top-8 configs and find +-2SE overlapping pairs,
    skipping pairs of weight-equivalent static configs (identical true means).
 3. Run a new batch of trials (200/profile) for the configs still overlapping.
 4. Log status. Stop when: no targets remain, deadline (24 h) passes, or a
    STOP_SEPARATION.txt file appears in the package root.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description="Separation daemon: adds trials to overlapping top configs")
parser.add_argument("--hours", type=float, default=24.0, help="How long to keep running")
parser.add_argument("--base-name", type=str, default="outputs_sep24h_20261121", help="Folder for this campaign's cycles")
parser.add_argument("--status-name", type=str, default="sep24h_status.csv", help="Status log file name")
parser.add_argument("--seed-base", type=int, default=20261200, help="Train-seed base; cycle number is added")
parser.add_argument("--runs-per-profile", type=int, default=200, help="Runs per config per init profile per cycle")
ARGS = parser.parse_args()

ROOT = Path(__file__).resolve().parent
DEADLINE = time.time() + ARGS.hours * 3600
STOP_FILE = ROOT / "STOP_SEPARATION.txt"
BASE = ROOT / ARGS.base_name
BASE.mkdir(exist_ok=True)
STATUS = ROOT / ARGS.status_name
METRICS = {"final_physics": True, "final_mae": True, "final_rmse": True,
           "final_total": True, "final_accuracy": False}
USECOLS = ["config"] + list(METRICS)
SPECS = {s["name"]: s for s in json.loads((ROOT / "_configs_stage4.json").read_text())}
MAX_TARGETS = 12
RUNS_PER_PROFILE = ARGS.runs_per_profile

def effective_static_key(spec: dict) -> tuple | None:
    """Normalized effective weights for static configs (None for dynamic)."""
    if spec.get("mode") != "static" or spec.get("static_weights") is None:
        return None
    w = np.array(spec["static_weights"], dtype=float)
    m = np.array(spec.get("static_multipliers") or [1.0, 1.0, 1.0], dtype=float)
    eff = np.clip(w * m, 0.0, None)
    eff = eff / max(eff.sum(), 1e-12)
    return tuple(np.round(eff, 9))

def data_sources() -> list[Path]:
    srcs = [ROOT / "outputs_stage4_mult_20261118" / "experiment_results.csv",
            ROOT / "outputs_boost_overlap_20261119" / "experiment_results.csv",
            ROOT / "outputs_boost_overlap2_20261119" / "experiment_results.csv"]
    # Include cycle data from every separation campaign (24h, 36h, ...).
    srcs += sorted(ROOT.glob("outputs_sep*/cycle_*/experiment_results.csv"))
    return [p for p in srcs if p.exists()]

def load_all() -> pd.DataFrame:
    frames = []
    for p in data_sources():
        try:
            frames.append(pd.read_csv(p, usecols=lambda c: c in USECOLS))
        except Exception:
            pass
    return pd.concat(frames, ignore_index=True)

def find_targets(df: pd.DataFrame) -> tuple[list[str], dict[str, int]]:
    targets: set[str] = set()
    remaining: dict[str, int] = {}
    for metric, lower in METRICS.items():
        grp = df.groupby("config")[metric]
        means = grp.mean().dropna().sort_values(ascending=lower)
        top = [c for c in means.index if c in SPECS][:8]
        stats = {}
        for c in top:
            vals = pd.to_numeric(df.loc[df["config"] == c, metric], errors="coerce").dropna()
            se = float(vals.std(ddof=1) / math.sqrt(len(vals)))
            stats[c] = (float(vals.mean()), 2 * se)
        count = 0
        for a, b in combinations(top, 2):
            ka, kb = effective_static_key(SPECS[a]), effective_static_key(SPECS[b])
            if ka is not None and ka == kb:
                continue  # identical true means; never separable
            la, ha = stats[a][0] - stats[a][1], stats[a][0] + stats[a][1]
            lb, hb = stats[b][0] - stats[b][1], stats[b][0] + stats[b][1]
            if max(la, lb) <= min(ha, hb):
                count += 1
                targets.add(a)
                targets.add(b)
        remaining[metric] = count
    # dedupe weight-equivalent statics inside the target set (boost one representative)
    seen_keys: dict[tuple, str] = {}
    final: list[str] = []
    for c in sorted(targets):
        k = effective_static_key(SPECS[c])
        if k is not None:
            if k in seen_keys:
                continue
            seen_keys[k] = c
        final.append(c)
    return final[:MAX_TARGETS], remaining

def log(cycle: int, targets: list[str], remaining: dict[str, int], note: str) -> None:
    line = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "cycle": cycle, "targets": len(targets), "note": note,
        **{f"overlap_{m}": v for m, v in remaining.items()},
    }
    pd.DataFrame([line]).to_csv(STATUS, mode="a", header=not STATUS.exists(), index=False)
    print(f"[cycle {cycle}] targets={len(targets)} remaining={remaining} {note}", flush=True)

cycle = 0
while True:
    if STOP_FILE.exists():
        print("stop file found; exiting", flush=True)
        break
    if time.time() > DEADLINE:
        print(f"{ARGS.hours}h deadline reached; exiting", flush=True)
        break
    df = load_all()
    targets, remaining = find_targets(df)
    if not targets:
        log(cycle, targets, remaining, "fully separated - done")
        break
    cycle += 1
    out_dir = BASE / f"cycle_{cycle:04d}"
    cfg_json = BASE / f"configs_cycle_{cycle:04d}.json"
    cfg_json.write_text(json.dumps([SPECS[c] for c in targets], indent=1))
    log(cycle, targets, remaining, "starting batch")
    cmd = [sys.executable, "run_experiments.py",
           "--output-dir", str(out_dir),
           "--custom-configs-json", str(cfg_json),
           "--epochs", "100", "--min-epochs", "20",
           "--runs-per-config", str(RUNS_PER_PROFILE), "--extra-runs-if-overlap", "0",
           "--workers", "32", "--sim-seed", "20261115",
           "--train-seed", str(ARGS.seed_base + cycle),
           "--progress-every", "5000", "--checkpoint-every", "200",
           "--shared-merge-every", "4", "--skip-shared-weight-history", "--skip-weight-history"]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        log(cycle, targets, remaining, f"batch FAILED rc={res.returncode}")
        print(res.stderr[-2000:], flush=True)
        time.sleep(120)  # back off, then retry next cycle
print("SEPARATION DAEMON FINISHED", flush=True)
