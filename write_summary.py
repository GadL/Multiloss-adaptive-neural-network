"""Generate results_summary_20261125.txt from all figure-set metadata."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures_readable_20261126"
OUT = ROOT / "results_summary_20261126.txt"

HEADER = """================================================================================
SUMMARY OF ALL EXPERIMENTS AND RESULTS
Charged Particle Loss Lab, 2026-11-25
Abbreviations: Ssine = shifted_sine, Asine = abs_sine
Error bars: +-2 standard errors (2SE). Lower is better except Final Accuracy.
================================================================================

EXPERIMENT CAMPAIGNS (chronological)
--------------------------------------------------------------------------------
 1. Original 140-epoch studies (Nov 4-11): baseline methods (3 single, 9 binary,
    3 ternary statics; 3 global cyclic; 3 global polynomial-adaptive), periodic
    binary/ternary cyclic variants, precision top-ups. Key folders:
    outputs_precision_boost_random_20261111, outputs_periodic_binary_cyclic_*.
 2. Massive 140-epoch repeat campaign (outputs_repeat_bt_cyclic_adaptive_20261107,
    ~360k+ runs, autoscaled) fully separating the 6 baseline methods at +-2SE.
 3. 20-epoch repeats (Nov 15): all families re-run at 20 epochs, >=10 trials
    per config x profile, in separate folders (outputs_repeat20_*).
 4. Reversible-RNN adaptive method introduced (nn_adaptive): 20-epoch and
    1000-epoch grids over all binary/ternary bases x 3 schedules
    (outputs_nnadaptive_{20,1000}epoch_20261115), plus worst-case top-ups that
    halved the widest error bars.
 5. Polynomial-adaptive 1000-epoch grid for direct comparison
    (outputs_adaptive_1000epoch_20261117).
 6. Tuning pipeline (Nov 18): stage 1 top-3 per metric -> stage 2 frequency
    sweep (1..18 rad/epoch, 100 epochs) -> stage 3 phase sweep (6 phases
    ternary / 4 binary) -> stage 4 static-multiplier grid {0.5,1,2,3}^3.
 7. Separation campaigns (Nov 19-25): targeted boosts (n up to 3,600) plus a
    24-hour and a 36-hour separation daemon; grand total ~800k runs on the
    finalist set (leader n = 54,600).

HEADLINE FINDINGS
--------------------------------------------------------------------------------
 - The reversible-RNN adaptive family (nn_adaptive) beats cyclic and polynomial-
   adaptive families on total loss by a wide, fully separated margin
   (family means ~0.99 vs ~1.47 vs ~1.70 at 1000 epochs).
 - Best total/physics configs: single_physics (total ~0.436-0.486 depending on
   epoch budget) and the rebalanced static binary_mae_physics_0.2_0.8__mult_3_0.5_2;
   both fully separated from all rivals at +-2SE after boosting (n = 3,600).
 - Best tuned non-trivial method (fit metrics): the nn_adaptive family on
   binary_rmse_physics_0.8_0.2 / ternary_2 with Ssine at freq 18 or 1 rad/epoch,
   original phase; its top ~5 multiplier variants are statistically
   indistinguishable on MAE/RMSE/accuracy (gaps ~0.0005 vs bars ~0.0007 even at
   n = 54,600; separation would need n ~ 10^6).
 - Frequency matters (best: 14-18 rad/epoch for fit metrics, ~6 for total);
   phase interacts with frequency (original phase best at freq 1/18, half-period
   shift best at freq 16); initial-weight profiles have no measurable effect
   (differences <= 0.0012, inside +-2SE at n = 1,200).

NUMBERS USED IN EVERY GRAPH (from figures_readable_20261126/*/metadata.json)
--------------------------------------------------------------------------------
Each block lists: ID  abbreviated config  n  mean  +-2SE
"""


def main() -> int:
    blocks: list[str] = [HEADER]
    for meta_path in sorted(FIG.glob("*/metadata.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        group = meta["group"]
        label = meta["metric_label"]
        direction = meta["direction"]
        blocks.append(f"\n### {group} — {label} ({direction})")
        for rec in meta["methods"]:
            name = rec.get("config_abbrev", rec["config"])
            blocks.append(
                f"  {rec['id']}  {name:<70} n={rec['n']:>6}  "
                f"mean={rec['mean']:.5f}  ±{rec['two_se']:.5f}"
            )
    blocks.append(
        "\n================================================================================\n"
        "Figure files for every block: figures_readable_20261126/<group>__<metric>/\n"
        "(combined/adjustable PNG+SVG, split graph/legend, metadata.json,\n"
        " readability_report.json). Raw per-run data: experiment_results*.csv in the\n"
        "corresponding outputs_* folders; merged finalist data in combined_results_20261117/.\n"
        "================================================================================"
    )
    OUT.write_text("\n".join(blocks) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
