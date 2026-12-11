# Charged Particle Loss Lab — Packaged Bundle

This folder is a self-contained runnable package for:
- charged particle simulation in a fixed magnetic field,
- multi-loss training experiments,
- parallel trial execution with shared live status files,
- grouped analysis tables and heatmap/bar visualizations.
- neural-network (MLP) model training comparisons with physics-aware losses.

## Folder title
`ChargedParticleLossLab_Package_2026-11-04`

## Included files
- `run_experiments.py` — simulation + experiment orchestrator
- `analyze_results.py` — post-run grouping/SE tables + plots
- `smoke_test.py` — quick end-to-end check
- `requirements.txt` — Python dependencies
- `run_dryrun.sh` / `run_full.sh` — macOS/Linux helpers
- `run_dryrun.ps1` / `run_full.ps1` — Windows PowerShell helpers

## Core guarantees implemented
- Minimum `100` epochs per run by default (override with `--min-epochs`, e.g. `--min-epochs 20` for short runs)
- Parallel workers can run simultaneously
- Shared live status files are continuously updated
- Section completion can stop extra trials when both:
	- SE target is met, and
	- best-loss slope is stable over recent runs
	(or max-runs cap is reached)
- Outputs include RMSE/MAE/Physics + accuracy and epoch metrics

## Model and physics losses
- Model is a deep MLP with `tanh` activations and at least `4` hidden layers (`--hidden-layers`, floor enforced at 4).
- Initial neuron weights are random on every run.
- Each run applies random row re-ordering and a `30/70` validation/testing split by default (`--validation-fraction 0.30`).
- Physics loss combines:
	- relative kinetic-energy consistency,
	- Lorentz-force residual from predicted velocity dynamics.

## Weight scheduling methods
- `static` — fixed loss-component weights.
- `cyclic` — periodic schedules (`shifted_sine`, `abs_sine`, `exp_freq_abs_sine`).
- `adaptive` — polynomial guess: least-squares fit on the last 10 (weights, total loss) points.
- `nn_adaptive` (new) — reversible-RNN guess (`--include-binary-ternary-nn-adaptive`):
	- A reversible RNN (additive-coupling blocks, exactly invertible; BPTT reconstructs hidden
	  states through the inverse instead of storing them) consumes the sequence of previous
	  loss-component weights and losses, and predicts the next per-component losses for a
	  candidate next weight vector (components constrained to sum to one).
	- Between model updates it retrains online on the sequence starting at the latest returned
	  values, going back at most `(loss_components^2) * 2` entries (3 components → 18).
	- The next weights are chosen as the simplex candidate whose predicted total loss gives the
	  largest drop, replacing the polynomial guess. Config labels: `{base}__nnadaptive_{schedule}`
	  for every binary and ternary base combination (variant kinds `nn_adaptive_binary` /
	  `nn_adaptive_ternary`).

---

## Quick start (macOS/Linux)
```bash
cd /Users/gad1/Desktop/ChargedParticleLossLab_Package_2026-11-04
python3 -m pip install -r requirements.txt
python3 smoke_test.py
```

## One-click run (recommended)

### macOS double-click
- Double-click `start.command`.
- It runs a quick profile and writes outputs to `one_click_outputs/<timestamp>_quick/`.

### CLI one-command
```bash
cd /Users/gad1/Desktop/ChargedParticleLossLab_Package_2026-11-04
python3 one_click_run.py --mode quick
```

Optional full profile:
```bash
cd /Users/gad1/Desktop/ChargedParticleLossLab_Package_2026-11-04
python3 one_click_run.py --mode full
```

## Quick start (Windows PowerShell)
```powershell
cd C:\Users\<you>\Desktop\ChargedParticleLossLab_Package_2026-11-04
py -3 -m pip install -r requirements.txt
py -3 smoke_test.py
```

## 1/10 dry run (recommended first)

### macOS/Linux
```bash
cd /Users/gad1/Desktop/ChargedParticleLossLab_Package_2026-11-04
bash run_dryrun.sh
```

### Windows
```powershell
cd C:\Users\<you>\Desktop\ChargedParticleLossLab_Package_2026-11-04
powershell -ExecutionPolicy Bypass -File .\run_dryrun.ps1
```

## Full run

### macOS/Linux
```bash
cd /Users/gad1/Desktop/ChargedParticleLossLab_Package_2026-11-04
bash run_full.sh
```

### Windows
```powershell
cd C:\Users\<you>\Desktop\ChargedParticleLossLab_Package_2026-11-04
powershell -ExecutionPolicy Bypass -File .\run_full.ps1
```

---

## Outputs (inside chosen `--output-dir`)
- `particle_data.csv`
- `experiment_results.csv`
- `experiment_summary.csv`
- `weight_history_sample.csv`
- `weight_history_live.csv`
- `loss_family_summary.csv`
- `loss_family_pairwise_significance.csv`
- `loss_family_overall_significance.csv`
- `best_final_metrics_with_parameters.csv` (safe lock-based merge writes across simultaneous program instances)
- `experiment_results_live.csv`
- `group_status_live.csv`
- `group_status_final.csv`
- `progress_log.csv`
- `progress_live.png`
- `resume_state.json`
- `run_metadata.json`
- `analysis/analysis_by_method.csv`
- `analysis/analysis_by_weights.csv`
- `analysis/analysis_by_method_and_weights.csv`
- `analysis/analysis_se_n_table.csv`
- `analysis/heatmap_best_total_method_vs_weight.png`
- `analysis/heatmap_best_total_mode_vs_weight.png`
- `analysis/bar_top_methods_best_total.png`

## Notes
- On Windows, multiprocessing startup is supported through `freeze_support()` in `run_experiments.py`.
- If your machine has fewer cores, reduce `--workers`.
- To tighten or loosen section stopping behavior, tune `--se-target`.
- For stricter/looser convergence, tune `--stability-window` and `--se-slope-target`.
- Default `--sim-seed -1` and `--train-seed -1` use non-deterministic seeds so simulations/runs do not repeat identically.
- Statistical significance outputs are generated for loss-method comparisons (`--significance-alpha`, `--significance-permutations`).

## Interruption-safe resume
- The runner now checkpoints live files during execution (including `resume_state.json`).
- Resume any interrupted run by reusing the same `--output-dir` and adding `--resume`.
- Resume is strict: if core experiment settings changed, the runner now stops with a clear mismatch error.
- If you intentionally changed settings, use a new `--output-dir`.

## Parallel instances in one shared output folder
- Use different `--instance-id` values per process.
- Shared files are lock-protected and merged; instance-specific live files are emitted as `*__<instance_id>.*`.
- Best practice: keep total workers across instances near your physical core count.

### Resume command example
```bash
cd /Users/gad1/Desktop/ChargedParticleLossLab_Package_2026-11-04
python3 run_experiments.py \
	--output-dir outputs_heavy_eta_2026-11-04 \
	--resume \
	--runs-per-config 10 \
	--extra-runs-if-overlap 10
```

## External CSV input (cross-computer workflow)
- Use `--particle-csv` to train from an external particle table copied from another machine.
- Required columns: `x0,y0,z0,vx0,vy0,vz0,mass,charge`.
- If final-state columns are present (`x_final...vz_final`), they are used as targets.
- If final-state columns are missing, targets are regenerated locally with current `--bx/--by/--bz`, `--dt`, and `--steps`.

### CSV read modes
- `--particle-csv-mode strict`: direct read (fastest, least tolerant of file locks/in-progress edits).
- `--particle-csv-mode snapshot`: copy then read (recommended default for portability).
- `--particle-csv-mode wait-stable`: waits for file size/mtime stability, then snapshots.

### External CSV example (file may be in use)
```bash
cd /Users/gad1/Desktop/ChargedParticleLossLab_Package_2026-11-04
python3 run_experiments.py \
	--output-dir outputs_from_external_csv \
	--particle-csv /path/to/shared/particle_data.csv \
	--particle-csv-mode wait-stable \
	--particle-csv-wait-sec 60 \
	--particle-csv-stable-checks 3
```
