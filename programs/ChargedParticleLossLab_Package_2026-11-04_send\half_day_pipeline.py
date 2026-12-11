"""Quarter-day pipeline (runs every 6 HOURS via scheduled task):
 1. Re-graph everything into stable figures_latest_* folders
    (readable groups, threshold study, ddrnn/batch program, asine program,
    complex/imaginary BiRNN studies).
 2. Refresh write-ups: results_summary_latest.txt and keep
    arxiv_paper_latest_v2.tex as the canonical paper text (synced to
    arxiv_paper_latest.tex plus dated copies).
 3. Create <=19 MB backup zips of everything.
Zip retention runs EVERY run (oldest zip sets deleted, newest KEEP_LAST kept).
Only the packaged zip files rotate - experiment data/runs are NEVER deleted.
Discord notifications at start/completion.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import readable_figures as rf  # noqa: E402
import threshold_experiments as te  # noqa: E402
import ddrnn_experiments as dd  # noqa: E402
import write_summary as ws  # noqa: E402
import write_arxiv as wa  # noqa: E402
import backup_everything as be  # noqa: E402

FIG_READ = ROOT / "figures_latest_readable"
FIG_THRESH = ROOT / "figures_latest_threshold"
FIG_DDRNN = ROOT / "figures_latest_ddrnn"
FIG_ASINE = ROOT / "figures_latest_asine"
FIG_CBIRNN = ROOT / "figures_latest_cbirnn"
STATE = ROOT / "pipeline_state.json"


def fingerprint(paths) -> str:
    h = hashlib.sha1()
    for p in sorted(Path(p) for p in paths):
        if p.exists():
            st = p.stat()
            h.update(f"{p}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()


def section_inputs() -> dict[str, list[Path]]:
    ddrnn_csvs = [ROOT / "ddrnn_study_20261126" / "ddrnn_results_complete.csv"]
    ddrnn_csvs += [Path(p) for p in glob.glob(str(ROOT / "asine_study_20261128" / "*" / "results.csv"))]
    asine_csvs = [Path(p) for p in glob.glob(str(ROOT / "asine_study_20261128" / "cycle_*.csv"))] + ddrnn_csvs
    cbirnn_csvs = ([Path(p) for p in glob.glob(str(ROOT / "cbirnn_study_20261202" / "cycle_*.csv"))]
                   + [Path(p) for p in glob.glob(str(ROOT / "ibirnn_study_*" / "cycle_*.csv"))])
    return {
        "readable": [ROOT / rel for _, rel, _ in rf.GROUPS],
        "threshold": [ROOT / "threshold_study_20261125" / "threshold_results.csv"],
        "ddrnn": ddrnn_csvs,
        "asine": asine_csvs,
        "cbirnn": cbirnn_csvs,
    }


def complexrnn_frames() -> pd.DataFrame:
    paths = (glob.glob(str(ROOT / "cbirnn_study_20261202" / "cycle_*.csv"))
             + glob.glob(str(ROOT / "ibirnn_study_*" / "cycle_*.csv")))
    frames = [pd.read_csv(p) for p in sorted(paths)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_state() -> dict:
    if STATE.exists():
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def notify(event: str, msg: str) -> None:
    dd.notify(event, msg)


def regraph(sections: set[str]) -> dict:
    counts = {}
    if "readable" in sections:
        rf.OUT_ROOT = FIG_READ
        rf.main()
        counts["readable"] = len(list(FIG_READ.glob("*/metadata.json")))
    if "threshold" in sections:
        te.FIG_ROOT = FIG_THRESH
        df = pd.read_csv(ROOT / "threshold_study_20261125" / "threshold_results.csv")
        methods = sorted(df["model"].unique())
        counts["threshold"] = sum(1 for m in te.FIG_METRICS
                                   if te.build_threshold_set(df, methods, m)["status"] == "ok")
    if "ddrnn" in sections:
        frames = [pd.read_csv(ROOT / "ddrnn_study_20261126" / "ddrnn_results_complete.csv")]
        frames += [pd.read_csv(p) for p in glob.glob(str(ROOT / "asine_study_20261128" / "*" / "results.csv"))]
        ddf = pd.concat(frames, ignore_index=True)
        top = ddf.groupby("config").size().sort_values(ascending=False).head(20).index
        dd.FIG_ROOT = FIG_DDRNN
        dd.CONFIGS[:] = [{"name": m} for m in sorted(top)]
        counts["ddrnn"] = sum(1 for m in dd.FIG_METRICS
                               if dd.build_fig(ddf[ddf["config"].isin(top)], m)["status"] == "ok")
    if "asine" in sections:
        aframes = [pd.read_csv(p) for p in glob.glob(str(ROOT / "asine_study_20261128" / "cycle_*.csv"))]
        aframes += [pd.read_csv(p) for p in glob.glob(str(ROOT / "asine_study_20261128" / "*" / "results.csv"))]
        ctl = pd.read_csv(ROOT / "ddrnn_study_20261126" / "ddrnn_results_complete.csv")
        aframes.append(ctl[ctl["config"] == "control_static_equal"])
        adf = pd.concat(aframes, ignore_index=True)
        atop = adf.groupby("config").size().sort_values(ascending=False).head(20).index
        dd.FIG_ROOT = FIG_ASINE
        dd.CONFIGS[:] = [{"name": m} for m in sorted(atop)]
        counts["asine"] = sum(1 for m in dd.FIG_METRICS
                               if dd.build_fig(adf[adf["config"].isin(atop)], m)["status"] == "ok")
    if "cbirnn" in sections:
        cdf = complexrnn_frames()
        if not cdf.empty:
            ctop = cdf.groupby("config").size().sort_values(ascending=False).head(20).index
            dd.FIG_ROOT = FIG_CBIRNN
            dd.CONFIGS[:] = [{"name": m} for m in sorted(ctop)]
            counts["cbirnn"] = sum(1 for m in dd.FIG_METRICS
                                    if dd.build_fig(cdf[cdf["config"].isin(ctop)], m)["status"] == "ok")
    return counts


KEY_FIGURES = [
    ("figures_latest_readable/separation_final__final_total/combined.png",
     "Final total loss of the separation-study finalists (about 800k runs). Reversible-RNN "
     "adaptive variants and rebalanced statics; error bars are two standard errors."),
    ("figures_latest_readable/nn1000_nn_vs_cyclic__final_total/combined.png",
     "Reversible-RNN adaptive versus cyclic weight schedules at 1000 epochs, total loss."),
    ("figures_latest_readable/stage2_frequency_sweep__final_total/combined.png",
     "Frequency sweep winners (1--18 rad/epoch, 100 epochs), total loss."),
    ("figures_latest_threshold/threshold_study__time_acc95gain_sec/combined.png",
     "Wall time to reach 95 percent of each model's accuracy gain (convergence-milestone study)."),
    ("figures_latest_ddrnn/ddrnn_study__final_rmse/combined.png",
     "External done-done BiRNN controller program: final RMSE of the twenty highest-n "
     "configurations, including the blend-50 policy."),
    ("figures_latest_asine/ddrnn_study__run_elapsed_sec/combined.png",
     "Cyclical batch-size program: mean run wall time. Small-amplitude sine cycling is about "
     "one third faster than full batch at statistically equal quality."),
    ("figures_latest_cbirnn/ddrnn_study__final_rmse/combined.png",
     "Complex/imaginary BiRNN weight controllers (imaginary values mark unknowns; "
     "future-zero-anchor queries) versus the ddrnn blend-50 champion and the static control: "
     "final RMSE with two-standard-error bars."),
]


def figures_section() -> str:
    blocks = []
    for i, (path, caption) in enumerate(KEY_FIGURES, 1):
        if not (ROOT / path).exists():
            continue
        blocks.append(
            "\\begin{figure}[H]\n\\centering\n"
            f"\\includegraphics[width=\\textwidth]{{{path}}}\n"
            f"\\caption{{{caption}}}\\label{{fig:key{i}}}\n"
            "\\end{figure}\n")
    return ("\\section{Key Figures}\n"
            "Figures \\ref{fig:key1}--\\ref{fig:key" + str(len(blocks)) + "} show the headline "
            "results; the full audited figure library is under \\texttt{figures\\_latest\\_*}.\n\n"
            + "\n".join(blocks))


def complexrnn_text() -> str:
    """Summary block for the complex/imaginary BiRNN weight-controller studies."""
    cdf = complexrnn_frames()
    if cdf.empty:
        return ""
    import numpy as np
    lines = ["", "=" * 80,
             "COMPLEX / IMAGINARY BiRNN WEIGHT CONTROLLERS (cbirnn 2026-12-02, ibirnn 2026-12-04)",
             "=" * 80,
             "Imaginary values mark UNKNOWN entries (at most one masked scalar per instance",
             "in training). Query: t+1 losses imaginary (unknown), t+2 losses zero (anchor).",
             "cbirnn = faithful copy of the original done-done BiRNN with complex plumbing.",
             "ibirnn = v2: doubled width (32), typed real/imaginary leaky-ReLU neurons,",
             "magnitude readout, shift-by-lowest-real / scale-by-magnitude-sum normalization.",
             "",
             f"{'config':22s} {'n':>5s} {'final_total':>22s} {'final_rmse':>22s} {'sec/run':>8s}"]
    g = cdf.groupby("config")
    for cfg, sub in sorted(g, key=lambda kv: kv[1]["final_total"].mean()):
        def pm(col):
            m = sub[col].mean(); se = sub[col].std() / np.sqrt(len(sub))
            return f"{m:.4f} +/- {2 * se:.4f}"
        lines.append(f"{cfg:22s} {len(sub):5d} {pm('final_total'):>22s} "
                     f"{pm('final_rmse'):>22s} {sub['run_elapsed_sec'].mean():8.1f}")
    lines += ["",
              "Finding (structural, confirmed empirically in both studies): the VALUE of the",
              "t+2 zero-loss anchor has no effect on the t+1 prediction. All constrained",
              "weights initialize to exactly 1.0, so neurons within a class stay identical;",
              "an anchor change becomes a uniform shift, which the shift-by-lowest-real",
              "normalization removes exactly. blend50 vs nofuture ablations are statistically",
              "tied. Fit metrics (RMSE/MAE) of all complex variants tie the ddrnn champion;",
              "imaginary-unknown imputation itself trains well.", ""]
    return "\n".join(lines)


def writeups() -> None:
    ws.FIG = FIG_READ
    ws.OUT = ROOT / "results_summary_latest.txt"
    ws.main()
    block = complexrnn_text()
    if block:
        with ws.OUT.open("a", encoding="utf-8") as fh:
            fh.write(block)
    import shutil
    v2 = ROOT / "arxiv_paper_latest_v2.tex"
    if v2.exists():
        shutil.copyfile(v2, ROOT / "arxiv_paper_latest.tex")
        dated = ROOT / f"arxiv_paper_latest_v2_{time.strftime('%Y%m%d')}.tex"
        shutil.copyfile(v2, dated)
    else:
        wa.FIG = FIG_READ
        wa.OUT = ROOT / "arxiv_paper_latest.tex"
        tables = [
            wa.table_for("separation_final", "final_total",
                         "Finalists, total loss (boosted data; lower is better)."),
            wa.table_for("nn1000_nn_vs_cyclic", "final_total",
                         "Reversible-RNN vs.\\ cyclic variants at 1000 epochs, total loss."),
            wa.table_for("repeat20_baseline", "final_total",
                         "Baseline methods at 20 epochs (combined with top-ups), total loss."),
            wa.table_for("stage2_frequency_sweep", "final_total",
                         "Stage-2 frequency sweep winners (100 epochs), total loss."),
            wa.table_for("separation_final", "final_mae",
                         "Finalists, MAE: the leading cluster is statistically tied."),
        ]
        body = wa.PREAMBLE + "\n".join(t for t in tables if t) + wa.MIDDLE
        body = body.replace("\\usepackage{float}", "\\usepackage{float}\\usepackage{graphicx}")
        body = body.replace("\\end{document}", figures_section() + "\n\\end{document}")
        wa.OUT.write_text(body, encoding="utf-8")


WRITEUP_FILES = [
    "results_summary_latest.txt",
    "results_summary_20261130.txt",
    "results_summary_20261127.txt",
    "algorithms_explained_20261125.txt",
    "arxiv_paper_latest.tex",
    "arxiv_paper_latest_v2.tex",
    "arxiv_paper_20261128.tex",
    "computer_requirements_6h_20261202.txt",
    "DATA_INDEX_20261126.txt",
    "pipeline_winners_20261118.txt",
    "ddrnn_study_20261126/STUDY_README.txt",
]


def archive_writeups() -> Path:
    """Snapshot every write-up text document into a dated archive folder.

    Text-only (never programs or data); keeps the newest 60 snapshots.
    """
    import shutil
    stamp = time.strftime("%Y-%m-%d_%Hh%M")
    dest = ROOT / "writeups_archive" / stamp
    dest.mkdir(parents=True, exist_ok=True)
    for rel in WRITEUP_FILES:
        src = ROOT / rel
        if src.exists():
            shutil.copyfile(src, dest / src.name)
    for src in sorted(ROOT.glob("arxiv_paper_latest_v2_*.tex"))[-5:]:
        shutil.copyfile(src, dest / src.name)
    snapshots = sorted((ROOT / "writeups_archive").iterdir())
    for old in snapshots[:-60]:
        shutil.rmtree(old, ignore_errors=True)
    return dest


def main() -> int:
    start = time.time()
    state = load_state()
    inputs = section_inputs()
    fps = {name: fingerprint(paths) for name, paths in inputs.items()}
    changed = {name for name, fp in fps.items() if state.get(name) != fp}

    try:
        if changed:
            notify("started", f"Quarter-day pipeline: data changed in {sorted(changed)} -> "
                              "re-graphing those sections, write-ups, backup zips.")
            counts = regraph(changed)
            writeups()
            archive = archive_writeups()
            backup = subprocess.run([sys.executable, str(ROOT / "backup_everything.py")],
                                    capture_output=True, text=True, cwd=str(ROOT))
            backup_tail = (backup.stdout or "").strip().splitlines()[-1:] or ["(no output)"]
            removed = be.apply_retention()
            msg = (f"Quarter-day pipeline done in {(time.time() - start) / 60:.0f} min. "
                   f"Regenerated: {counts}. Write-ups archived: {archive.name}. "
                   f"Backup: {backup_tail[0]} Old zip sets deleted: {len(removed)} "
                   "(zips only; all data kept).")
        else:
            # No data changes: edit only the existing TEXT write-ups (refresh from
            # current figure metadata + verification stamp). Programs, data,
            # figures, and backups are left untouched.
            writeups()
            stamp = time.strftime("%Y-%m-%d %H:%M")
            for txt in (ROOT / "results_summary_latest.txt",):
                if txt.exists():
                    with txt.open("a", encoding="utf-8") as fh:
                        fh.write(f"\n[pipeline] Verified {stamp}: no data changes since last run; "
                                 "text refreshed, figures/backup unchanged.\n")
            archive = archive_writeups()
            removed = be.apply_retention()
            msg = ("Quarter-day pipeline: no data changes - refreshed and archived text write-ups only "
                   f"(snapshot {archive.name}; no re-graphing, no new backup). "
                   f"Old zip sets deleted: {len(removed)} (zips only; all data kept).")
        state.update(fps)
        STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        notify("completed", msg)
        print(f"PIPELINE DONE: {msg}")
    except Exception:
        notify("failed", f"Quarter-day pipeline crashed:\n{traceback.format_exc()[-800:]}")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
