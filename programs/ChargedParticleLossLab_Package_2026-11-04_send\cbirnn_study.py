"""CBiRNN 6-hour study (NEW program; existing programs unmodified).

Weight controller using the complex bidirectional RNN (cbirnn_model.CBiRNN):
each epoch it trains online (one Adam step) with the imaginary-unknown masking
rule (at most one masked scalar per instance), then builds a QUERY sequence:
  [history ... t] + [t+1: weights, losses = IMAGINARY unknown]
                  + [t+2: weights, losses = 0  (zero-loss anchor)]
The bidirectional pass propagates the two-ahead zero anchor backward, and the
readout at the t+1 slot predicts the unknown next losses (real, positive).
The bounded positive policy (largest predicted loss -> largest weight,
eps floor) is then blended 50% into the cyclic Ssine base, mirroring the
champion ddrnn_blend50.

Configs (10 trials per cycle round-robin until the 6 h deadline):
  cbirnn_blend50        full method (future-zero + imaginary one-ahead query)
  cbirnn_nofuture       ablation: query WITHOUT the t+2 zero anchor
  cbirnn_direct         policy used directly (no cyclic blend)
  ddrnn_blend50_ref     existing champion re-run for same-conditions reference
  control_static_equal  cheap control (every 3rd cycle)
Data: cbirnn_study_20261202/cycle_*.csv  (+ merged results at the end)
"""
from __future__ import annotations

import math
import sys
import time
import traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run_experiments as rx  # noqa: E402
import ddrnn_experiments as dd  # noqa: E402

OUT = ROOT / "cbirnn_study_20261202"
STOP_FILE = ROOT / "STOP_CBIRNN.txt"
HOURS = 6.0
SEED_BASE = 1500000
WINDOW = 18
EPOCHS = 1000


def cbirnn_run_one(spec: dict, trial: int, data: dict) -> dict:
    import torch
    from cbirnn_model import CBiRNN

    torch.manual_seed(SEED_BASE + trial)
    seed = SEED_BASE + trial
    seq_seed = np.random.SeedSequence(seed)
    init_ss, split_ss = seq_seed.spawn(2)
    init_rng = np.random.default_rng(init_ss)
    split_rng = np.random.default_rng(split_ss)
    gen = torch.Generator().manual_seed(seed)

    X, Y = data["X"], data["Y"]
    model = rx.MLPPredictor(in_dim=X.shape[1], hidden_dim=24, hidden_layers=4,
                            out_dim=Y.shape[1], rng=init_rng, init_scale=0.05)
    n_rows = X.shape[0]
    perm = split_rng.permutation(n_rows)
    vi = perm[:int(np.clip(round(0.30 * n_rows), 1, n_rows - 1))]
    Xt, Yt = X[vi], Y[vi]
    mass_t, charge_t = data["mass"][vi], data["charge"][vi]
    v0_t, e0_t = data["v0"][vi], data["energy0"][vi]
    target_scale, B, dt_total = data["target_scale"], data["B"], data["dt_total"]

    net = CBiRNN(input_dim=6, output_dim=3, hidden_dim=16, num_blocks=3)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    variant = spec["variant"]  # blend50 | nofuture | direct
    eps = 0.02
    blend = 0.50
    scale = None

    current = np.full(3, 1.0 / 3.0)
    weights_hist: list[np.ndarray] = []
    rmse_h: list[float] = []
    mae_h: list[float] = []
    phys_h: list[float] = []
    total_h: list[float] = []
    acc_h: list[float] = []

    def build_seq(extra_weights: np.ndarray | None, with_future_zero: bool) -> "torch.Tensor":
        rows = []
        lo = max(0, len(weights_hist) - WINDOW)
        for t in range(lo, len(weights_hist)):
            rows.append([*weights_hist[t], rmse_h[t] / scale, mae_h[t] / scale, phys_h[t] / scale])
        seq = torch.tensor(rows, dtype=torch.float32)
        seq = torch.complex(seq, torch.zeros_like(seq))
        if extra_weights is not None:
            w = torch.tensor(extra_weights, dtype=torch.float32)
            unknown = torch.complex(torch.zeros(3), torch.ones(3))  # imaginary = unknown
            step1 = torch.cat([torch.complex(w, torch.zeros(3)), unknown]).unsqueeze(0)
            seq = torch.cat([seq, step1], dim=0)
            if with_future_zero:
                step2 = torch.cat([torch.complex(w, torch.zeros(3)),
                                   torch.complex(torch.zeros(3), torch.zeros(3))]).unsqueeze(0)
                seq = torch.cat([seq, step2], dim=0)
        return seq

    start = time.perf_counter()
    for epoch in range(EPOCHS):
        if len(total_h) >= 4:
            if scale is None:
                scale = max(float(np.mean(total_h[:4])), 1e-8)
            # --- online training: imaginary-unknown masking (<=1 scalar/instance)
            from cbirnn_model import mask_one_scalar
            seq = build_seq(None, False)
            masked, t_idx, j_idx = mask_one_scalar(seq, gen, slice(3, 6))
            pred = net(masked.unsqueeze(0))[0]
            target = seq[t_idx, j_idx].real
            loss_t = (pred[t_idx, j_idx - 3] - target) ** 2 + 0.1 * ((pred[:, :] - seq.real[:, 3:6]) ** 2).mean()
            opt.zero_grad(); loss_t.backward(); opt.step()

            # --- query: one-ahead imaginary, optionally two-ahead zero anchor
            # index of the t+1 slot: last if nofuture, second-to-last otherwise
            q = build_seq(current, with_future_zero=(variant != "nofuture"))
            idx = -2 if variant != "nofuture" else -1
            with torch.no_grad():
                pred_next = net(q.unsqueeze(0))[0, idx]
            pl = pred_next.clamp_min(0.0)
            k = 3
            w = torch.full((k,), min(eps, 1.0 / k))
            w[int(pl.argmax())] += 1.0 - min(eps, 1.0 / k) * k
            policy = rx.project_nonnegative_simplex((w / w.sum()).numpy().astype(float))
            if variant == "direct":
                weights = policy
            else:
                base = rx.cyclic_weights("shifted_sine", epoch, EPOCHS)
                base = rx.project_nonnegative_simplex(0.75 * base + 0.25 * current)
                weights = rx.project_nonnegative_simplex(base + blend * (policy - base))
        else:
            weights = np.full(3, 1.0 / 3.0)
        current = weights.copy()

        pred_val = model.forward(Xt)
        rmse, mae, phys, total, grad = rx.compute_losses_and_gradient(
            pred_val, Yt, weights, mass_t, charge_t, v0_t, e0_t, dt_total, B)
        gw, gb = model.backward(grad)
        model.apply_gradients(gw, gb, 0.01)
        acc = float(np.clip(100.0 * np.exp(-rmse / max(5.0 * target_scale, rx.EPS)), 0.0, 100.0))
        weights_hist.append(weights.copy())
        rmse_h.append(rmse); mae_h.append(mae); phys_h.append(phys); total_h.append(total)
        acc_h.append(acc)

    elapsed = time.perf_counter() - start
    return {
        "config": spec["name"], "trial": trial, "seed": seed, "epochs": EPOCHS,
        "weight_controller": "cbirnn", "cbirnn_variant": variant,
        "adaptive_method": "complex_birnn",
        "final_rmse": rmse_h[-1], "final_mae": mae_h[-1], "final_physics": phys_h[-1],
        "final_total": total_h[-1], "final_accuracy": acc_h[-1],
        "best_total": float(np.min(total_h)), "best_accuracy": float(np.max(acc_h)),
        "run_elapsed_sec": elapsed,
        "w_rmse_avg": float(np.mean([v[0] for v in weights_hist])),
        "w_mae_avg": float(np.mean([v[1] for v in weights_hist])),
        "w_physics_avg": float(np.mean([v[2] for v in weights_hist])),
    }


CBIRNN_CONFIGS = [
    {"name": "cbirnn_blend50", "variant": "blend50"},
    {"name": "cbirnn_nofuture", "variant": "nofuture"},
    {"name": "cbirnn_direct", "variant": "direct"},
]
REF_DDRNN = {"name": "ddrnn_blend50_ref", "weights": "ddrnn_blend", "eps": 0.02,
             "blend": 0.50, "batch": "full"}
REF_CONTROL = {"name": "control_ref", "weights": "static_equal", "batch": "full"}


def main() -> int:
    mp.freeze_support()
    OUT.mkdir(exist_ok=True)
    deadline = time.time() + HOURS * 3600
    sim, _ = rx._prepare_sim_data(particle_df=None, n_particles=400, steps=1000, dt=0.01,
                                  magnetic_field=np.array([0.0, 0.0, 1.0]), sim_seed=dd.SIM_SEED)
    X, Y, aux = rx.build_dataset(sim)
    data = {"X": X, "Y": Y, "mass": aux["mass"], "charge": aux["charge"], "v0": aux["v0"],
            "energy0": aux["energy0"], "target_scale": float(aux["target_scale"][0]),
            "B": np.array([0.0, 0.0, 1.0]), "dt_total": 10.0}
    dd.notify("started", f"CBiRNN 6h study: complex BiRNN weight controller "
                         f"(imaginary-unknown + future-zero query) vs ddrnn_blend50 and control.")
    cycle = 0
    trial = 0
    try:
        while time.time() < deadline and not STOP_FILE.exists():
            cycle += 1
            jobs = []
            for spec in CBIRNN_CONFIGS:
                for _ in range(3):
                    jobs.append(("cbirnn", spec, trial)); trial += 1
            for _ in range(3):
                jobs.append(("dd", REF_DDRNN, trial)); trial += 1
            if cycle % 3 == 0:
                for _ in range(3):
                    jobs.append(("dd", REF_CONTROL, trial)); trial += 1
            rows = []
            with ProcessPoolExecutor(max_workers=12) as pool:
                futures = []
                for kind, spec, tr in jobs:
                    if kind == "cbirnn":
                        futures.append(pool.submit(cbirnn_run_one, spec, tr, data))
                    else:
                        futures.append(pool.submit(dd.run_one, spec, SEED_BASE + tr - dd.TRAIN_SEED_BASE, data))
                for fut in as_completed(futures):
                    rows.append(fut.result())
            pd.DataFrame(rows).to_csv(OUT / f"cycle_{cycle:04d}.csv", index=False)
            print(f"[cycle {cycle}] {len(rows)} runs", flush=True)
            if cycle % 2 == 0:
                dd.notify("progress", f"CBiRNN study cycle {cycle} complete "
                                      f"({(deadline - time.time()) / 3600:.1f} h remaining).")
    except Exception:
        dd.notify("failed", f"CBiRNN study crashed:\n{traceback.format_exc()[-800:]}")
        raise
    frames = [pd.read_csv(p) for p in sorted(OUT.glob("cycle_*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT / "cbirnn_results_all.csv", index=False)
    g = df.groupby("config").agg(n=("trial", "count"), rmse=("final_rmse", "mean"),
                                 mae=("final_mae", "mean"), acc=("final_accuracy", "mean"),
                                 t=("run_elapsed_sec", "mean"))
    print(g.round(4).to_string())
    dd.notify("completed", f"CBiRNN 6h study done: {len(df)} runs, {cycle} cycles. "
                           f"CSV: {OUT / 'cbirnn_results_all.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
