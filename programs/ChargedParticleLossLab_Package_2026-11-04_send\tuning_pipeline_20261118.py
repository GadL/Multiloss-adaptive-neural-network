"""Orchestrates stages 1-4 of the frequency/phase/multiplier tuning pipeline.

Stage 1: pick top-3 configs per metric from the 1000-epoch grid (nn + cyclic +
         static + polynomial-adaptive) -> union of winners.
Stage 2: re-run winners at fixed frequencies 1,4,6,8,10,12,14,16,18 rad/epoch,
         100 epochs -> outputs_stage2_freq_20261118.
Stage 3: top-3 per metric from stage 2 -> phase shifts (6 equally spaced for
         ternary/global, 4 for binary) -> outputs_stage3_phase_20261118.
Stage 4: top-3 per metric from stage 3 -> static multipliers {0.5,1,2,3} per
         loss part on top of dynamic weights -> outputs_stage4_mult_20261118.
"""
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\glich\Downloads\ChargedParticleLossLab_Package_2026-11-04_COMPLETE_extracted\ChargedParticleLossLab_Package_2026-11-04")
STAGE0 = ROOT / "outputs_adaptive_1000epoch_20261117"
GRID_NN = ROOT / "combined_results_20261117" / "experiment_results_nnadaptive_1000epoch.csv"
FREQS = [1, 4, 6, 8, 10, 12, 14, 16, 18]
METRIC_DIRS = {
    "final_physics": True, "final_mae": True, "final_rmse": True,
    "final_total": True, "final_accuracy": False,  # True = lower is better
}
COMMON = ["--epochs", "100", "--min-epochs", "20", "--runs-per-config", "10",
          "--extra-runs-if-overlap", "0", "--workers", "32",
          "--sim-seed", "20261115", "--train-seed", "20261115",
          "--progress-every", "500", "--checkpoint-every", "25",
          "--shared-merge-every", "2", "--skip-shared-weight-history", "--skip-weight-history"]

HOW_TO = """HOW TO EXAMINE RESULTS IN THIS FOLDER
=====================================
- experiment_results.csv: one row per run. Group with pandas:
    df.groupby('config')[metric].agg(['count','mean','sem'])
  Metrics: final_rmse / final_mae / final_physics / final_total (lower is better),
  final_accuracy (higher is better). best_* columns give per-run minima.
- Distinguishing fields per row:
    mode            static | cyclic | adaptive (polynomial) | nn_adaptive (reversible RNN)
    adaptive_method none | polynomial_lstsq (least-squares guess) | reversible_rnn (new NN method)
    variant_kind    family tag (e.g. adaptive_binary, nn_adaptive_ternary, stage tags)
    schedule        base wave function (shifted_sine | abs_sine | exp_freq_abs_sine)
    freq_rad_per_epoch   fixed angular frequency override (NaN = original duration-scaled wave)
    phase_offset_rad     phase shift added to all component phases
    static_mult_rmse/mae/physics  static multipliers applied on top of dynamic weights
                                  (weights renormalized to sum to 1 afterwards; NaN = none)
- Config-name suffixes: __freq{N} = N rad/epoch; __ph{j}of{k} = phase shift j*2*pi/k;
  __mult_{a}_{b}_{c} = static multipliers (rmse, mae, physics).
- Note: with a fixed frequency, exp_freq_abs_sine collapses to a rectified sine (same as abs_sine).
- All runs here: sim seed 20261115 (identical particles), train seed 20261115, 3 init-weight
  profiles x 10 runs per config, 100 epochs (stage folders) unless metadata says otherwise.
"""


def wait_for(path: Path, poll: float = 60.0) -> None:
    while not path.exists():
        print(f"[wait] {path.name} not ready; sleeping {poll}s", flush=True)
        time.sleep(poll)


def top3_union(df: pd.DataFrame) -> tuple[dict[str, list[str]], list[str]]:
    winners: dict[str, list[str]] = {}
    union: list[str] = []
    for metric, lower in METRIC_DIRS.items():
        means = df.groupby("config")[metric].mean().dropna().sort_values(ascending=lower)
        top = means.head(3).index.tolist()
        winners[metric] = top
        for c in top:
            if c not in union:
                union.append(c)
    return winners, union


def spec_from_row(row: pd.Series) -> dict:
    sw = [row.get("base_weight_rmse"), row.get("base_weight_mae"), row.get("base_weight_physics")]
    has_sw = all(pd.notna(v) for v in sw)
    freq = row.get("freq_rad_per_epoch")
    phase = row.get("phase_offset_rad")
    spec = {
        "name": str(row["config"]),
        "mode": str(row["mode"]),
        "schedule_name": None if str(row.get("schedule", "none")) == "none" else str(row["schedule"]),
        "adaptive": bool(int(row.get("adaptive", 0))),
        "loss_family": str(row.get("loss_family", "")),
        "comparison_static_config": str(row.get("comparison_static_config", "")),
        "variant_kind": str(row.get("variant_kind", "")),
        "static_weights": [float(v) for v in sw] if has_sw else None,
        "freq_rad_per_epoch": float(freq) if pd.notna(freq) else None,
        "phase_offset": float(phase) if pd.notna(phase) else 0.0,
    }
    sm = [row.get("static_mult_rmse"), row.get("static_mult_mae"), row.get("static_mult_physics")]
    if all(pd.notna(v) for v in sm):
        spec["static_multipliers"] = [float(v) for v in sm]
    return spec


def specs_for(df: pd.DataFrame, names: list[str]) -> dict[str, dict]:
    out = {}
    for name in names:
        row = df.loc[df["config"] == name].iloc[0]
        out[name] = spec_from_row(row)
    return out


def run_stage(out_dir: str, specs: list[dict], tag: str) -> Path:
    folder = ROOT / out_dir
    results_csv = folder / "experiment_results.csv"
    if results_csv.exists():
        print(f"[{tag}] already complete, reusing {out_dir}", flush=True)
        return results_csv
    cfg_json = folder.parent / f"_configs_{tag}.json"
    cfg_json.write_text(json.dumps(specs, indent=1))
    cmd = [sys.executable, "run_experiments.py", "--output-dir", out_dir,
           "--custom-configs-json", str(cfg_json)] + COMMON
    print(f"[{tag}] running {len(specs)} configs -> {out_dir}", flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-1500:], flush=True)
        print(res.stderr[-3000:], flush=True)
        raise SystemExit(f"{tag} failed")
    (folder / "HOW_TO_EXAMINE.txt").write_text(HOW_TO)
    return results_csv


def fmt(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else str(x)


summary_lines: list[str] = []

def log_winners(stage: str, winners: dict[str, list[str]]):
    summary_lines.append(f"== {stage} ==")
    for m, tops in winners.items():
        summary_lines.append(f"{m}: " + " | ".join(tops))
    print("\n".join(summary_lines[-6:]), flush=True)


# ---------- Stage 0/1 ----------
wait_for(STAGE0 / "experiment_results.csv")
(STAGE0 / "HOW_TO_EXAMINE.txt").write_text(HOW_TO)
grid = pd.concat([pd.read_csv(GRID_NN), pd.read_csv(STAGE0 / "experiment_results.csv")],
                 ignore_index=True, sort=False)
winners1, union1 = top3_union(grid)
log_winners("STAGE1 top-3 per metric (1000-epoch grid)", winners1)
specs1 = specs_for(grid, union1)

# ---------- Stage 2: frequency sweep ----------
stage2_specs = []
for name, spec in specs1.items():
    if spec["mode"] == "static":
        s = dict(spec); s["variant_kind"] = "stage2_static_ref"
        stage2_specs.append(s)
        continue
    for w in FREQS:
        s = dict(spec)
        s["name"] = f"{name}__freq{w}"
        s["freq_rad_per_epoch"] = float(w)
        s["variant_kind"] = "stage2_freq"
        stage2_specs.append(s)
csv2 = run_stage("outputs_stage2_freq_20261118", stage2_specs, "stage2")
df2 = pd.read_csv(csv2)
winners2, union2 = top3_union(df2)
log_winners("STAGE2 top-3 per metric (freq sweep, 100 epochs)", winners2)
specs2 = specs_for(df2, union2)

# ---------- Stage 3: phase shifts ----------
stage3_specs = []
for name, spec in specs2.items():
    if spec["mode"] == "static":
        s = dict(spec); s["variant_kind"] = "stage3_static_ref"
        stage3_specs.append(s)
        continue
    k = 4 if spec.get("loss_family") == "binary" else 6
    base_phase = float(spec.get("phase_offset", 0.0) or 0.0)
    for j in range(k):
        s = dict(spec)
        s["name"] = f"{name}__ph{j}of{k}"
        s["phase_offset"] = base_phase + 2.0 * math.pi * j / k
        s["variant_kind"] = "stage3_phase"
        stage3_specs.append(s)
csv3 = run_stage("outputs_stage3_phase_20261118", stage3_specs, "stage3")
df3 = pd.read_csv(csv3)
winners3, union3 = top3_union(df3)
log_winners("STAGE3 top-3 per metric (phase sweep)", winners3)
specs3 = specs_for(df3, union3)

# ---------- Stage 4: static multipliers ----------
mult_vals = [0.5, 1.0, 2.0, 3.0]
combos, seen = [], set()
for combo in itertools.product(mult_vals, repeat=3):
    arr = np.array(combo)
    key = tuple(np.round(arr / arr.max(), 6))  # dedupe scalar multiples (renormalized anyway)
    if key in seen:
        continue
    seen.add(key)
    combos.append(combo)

stage4_specs = []
for name, spec in specs3.items():
    for a, b, c in combos:
        s = dict(spec)
        s["name"] = f"{name}__mult_{fmt(a)}_{fmt(b)}_{fmt(c)}"
        s["static_multipliers"] = [a, b, c]
        s["variant_kind"] = "stage4_mult"
        stage4_specs.append(s)
csv4 = run_stage("outputs_stage4_mult_20261118", stage4_specs, "stage4")
df4 = pd.read_csv(csv4)
winners4, union4 = top3_union(df4)
log_winners("STAGE4 top-3 per metric (static multipliers)", winners4)

# ---------- Final summary ----------
rows = []
for stage, winners, df in [("stage1_1000ep_grid", winners1, grid), ("stage2_freq", winners2, df2),
                           ("stage3_phase", winners3, df3), ("stage4_mult", winners4, df4)]:
    for metric, tops in winners.items():
        for rank, cfg in enumerate(tops, 1):
            sub = df.loc[df["config"] == cfg, metric]
            rows.append({"stage": stage, "metric": metric, "rank": rank, "config": cfg,
                         "n": int(sub.count()), "mean": float(sub.mean()),
                         "two_se": 2 * float(sub.sem())})
summary = pd.DataFrame(rows)
summary.to_csv(ROOT / "pipeline_winners_20261118.csv", index=False)
(ROOT / "pipeline_winners_20261118.txt").write_text("\n".join(summary_lines))
print("\nPIPELINE COMPLETE", flush=True)
print(summary.to_string(index=False), flush=True)
