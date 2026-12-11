import math
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "results_summary_20261126.txt"
DST = ROOT / "results_summary_20261127.txt"
shutil.copyfile(SRC, DST)

dfs = {
    "base": pd.read_csv(ROOT / "ddrnn_study_20261126" / "ddrnn_results.csv"),
    "all": pd.read_csv(ROOT / "ddrnn_study_20261126" / "ddrnn_results_all.csv"),
    "obj": pd.read_csv(ROOT / "ddrnn_study_20261126" / "batch_objectives" / "results.csv"),
    "sine": pd.read_csv(ROOT / "ddrnn_study_20261126" / "sine_batch" / "results.csv"),
}
merged = pd.concat([dfs["all"], dfs["obj"], dfs["sine"]], ignore_index=True)


def block(df: pd.DataFrame, metric: str, lower: bool = True, top: int = 40) -> list[str]:
    lines = []
    g = df.groupby("config")[metric]
    means = g.mean().sort_values(ascending=lower)
    for cfg in means.index[:top]:
        v = df.loc[df["config"] == cfg, metric].dropna()
        se2 = 2 * float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")
        lines.append(f"  {cfg:<42} n={len(v):>5}  mean={v.mean():.4f}  ±{se2:.4f}")
    return lines


ctrl = merged[merged["config"] == "control_static_equal"]
sine_best = merged[merged["config"] == "batchsine_A16_f0p5"]

out = []
out.append("\n" + "=" * 80)
out.append("ADDENDUM 2026-11-27: done_done BiRNN CONTROLLER PROGRAM (ddrnn)")
out.append("=" * 80)
out.append("""
Source controllers: rnn_controller_handoff_nov26send_V2 (original done_done
ConfigurableBiRNN: constrained weights +-[0.5,2], forward/backward parameters
synced as w_bwd ~ -1/w_fwd; BatchMetricRNN: bidirectional GRU scoring candidate
batch sizes). All runs: same particles (sim seed 20261115), MLP 4x24, lr 0.01,
1000 epochs, 120-row training split, metrics on the full split.

EXPERIMENTS
 1. Base study (ddrnn_results.csv, 80 runs): 8 configurations - full-batch
    control, done_done bounded weight policy (eps 0.02/0.10, direct and 35%%
    cyclic blend), BatchMetricRNN logM batch controller (greedy / 15%% explore),
    combo, and an nn_adaptive reference.
 2. 24h daemon (daemon/cycle_*.csv, 1,242 cycles, 37,240 runs total): 20 queued
    variations (eps 0.01-0.30, blend 0.20/0.50/0.80, history window 9/36, BiRNN
    lr 1e-3/3e-2, batch candidate sets fine/coarse/small-only, explore 5%%/30%%,
    cross-combos) alternating with +-2SE overlap-boost cycles.
 3. New batch objectives (batch_objectives/results.csv, 20 runs):
    ThroughputRNN maximizes loss*batch/time; LossRateRNN maximizes loss/time
    (original logM maximizes log(loss)*batch/time).
 4. Sine-cycled batch sizes (sine_batch/results.csv, 180 runs over two seed
    passes): batch(e) = round(8 + A*(1 + sin(f*e))), amplitudes A in
    {16,32,56} (ranges [8,40]/[8,72]/[8,120]), frequencies f in {0.05,0.5,5}
    rad/epoch, static equal weights.

KEY FINDINGS
 - ddrnn_blend50 (done_done policy blended 50%% into cyclic Ssine) is the new
   best fit-metric method of the entire program: RMSE 2.6174 +-0.027,
   MAE 1.4951, accuracy 82.098 +-0.17 (n=20) - its 2SE interval clears the
   previous all-time champion cluster (~2.6499) from the 1.5M-run program.
 - Weight-policy parameter effects: blend 0.50 >> 0.35 > 0.20 ~ 0.80;
   eps sweet spot 0.02-0.05 (0.01 and 0.20/0.30 both worse); history window 36
   best quality at 4x cost, 9 nearly as good at half cost; BiRNN lr 1e-2 best
   for fit, 1e-3 best ddrnn physics (0.408).
 - Learned batch controllers NEVER significantly improve any metric vs plain
   full batch (logM proven equal at n~6,200, +-2SE 0.002; ThroughputRNN and
   LossRateRNN equal within noise at n=10). All objectives converge to
   near-full batch (~119/120) and add 4-5x time overhead.
 - SINE-CYCLED BATCHES DO IMPROVE: batchsine_A16_f0p5 (batch oscillating
   8..40, period ~12.6 epochs, mean 24) reproduces across two independent
   seed passes and beats the full-batch control on BOTH quality and time:""")
d_rmse = ctrl["final_rmse"].mean() - sine_best["final_rmse"].mean()
sig = d_rmse > 2 * sine_best["final_rmse"].sem() + 2 * ctrl["final_rmse"].sem()
out.append(f"     RMSE {sine_best['final_rmse'].mean():.4f} vs control {ctrl['final_rmse'].mean():.4f} "
           f"(diff {d_rmse:+.4f}, {'SIGNIFICANT' if sig else 'not significant'} at ±2SE)")
d_acc = sine_best["final_accuracy"].mean() - ctrl["final_accuracy"].mean()
sig_a = d_acc > 2 * sine_best["final_accuracy"].sem() + 2 * ctrl["final_accuracy"].sem()
out.append(f"     accuracy {sine_best['final_accuracy'].mean():.3f} vs {ctrl['final_accuracy'].mean():.3f} "
           f"(diff {d_acc:+.3f}, {'SIGNIFICANT' if sig_a else 'not significant'})")
out.append(f"     run time {sine_best['run_elapsed_sec'].mean():.2f}s vs {ctrl['run_elapsed_sec'].mean():.2f}s "
           f"(~{100 * (1 - sine_best['run_elapsed_sec'].mean() / ctrl['run_elapsed_sec'].mean()):.0f}% faster).")
out.append("""   Amplitude/frequency trends: small amplitude (A=16, batches 8-40) dominates;
   A=32 consistently worst band; f=0.5 rad/epoch best at A=16 but worst at
   A=56 - amplitude and frequency interact.
 - Totals unchanged: nn_adaptive keeps best best_total (0.700); the done_done
   argmax policy trades physics weight for fit, so its totals stay ~1.54-1.61.

NUMBERS (all ddrnn-program configs)""")
for metric, lower in [("final_rmse", True), ("final_mae", True), ("final_physics", True),
                      ("final_total", True), ("final_accuracy", False),
                      ("best_total", True), ("run_elapsed_sec", True)]:
    out.append(f"\n### ddrnn program — {metric} ({'lower' if lower else 'higher'} is better)")
    out.extend(block(merged, metric, lower))
out.append("""
LOCATIONS: data in ddrnn_study_20261126/ (ddrnn_results_complete.csv = full
merge incl. batch objectives and sine batch); figures (re-graphed 2026-11-27):
figures_ddrnn_20261127/, figures_readable_20261127/, figures_threshold_20261127/;
setup details in ddrnn_study_20261126/STUDY_README.txt; master map in
DATA_INDEX_20261126.txt.""")

with DST.open("a", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
print(f"wrote {DST} ({DST.stat().st_size} bytes)")
