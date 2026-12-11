from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPS = 1e-12
REQUIRED_PARTICLE_COLUMNS = ["x0", "y0", "z0", "vx0", "vy0", "vz0", "mass", "charge"]
FINAL_PARTICLE_COLUMNS = ["x_final", "y_final", "z_final", "vx_final", "vy_final", "vz_final"]
RESUME_FINGERPRINT_KEYS = [
    "particles",
    "steps",
    "dt",
    "bx",
    "by",
    "bz",
    "epochs_used",
    "lr",
    "init_scale",
    "hidden_dim",
    "hidden_layers",
    "validation_fraction",
    "runs_per_config",
    "extra_runs_if_overlap",
    "ci_z",
    "se_target",
    "stability_window",
    "se_slope_target",
    "include_binary_ternary_cyclic",
    "include_binary_ternary_adaptive",
    "include_binary_ternary_nn_adaptive",
    "sim_seed_effective",
    "train_seed_effective",
    "particle_source_mode",
    "particle_source_external_csv",
]
RESUME_FINGERPRINT_NUMERIC_KEYS = {
    "particles",
    "steps",
    "dt",
    "bx",
    "by",
    "bz",
    "epochs_used",
    "lr",
    "init_scale",
    "hidden_dim",
    "hidden_layers",
    "validation_fraction",
    "runs_per_config",
    "extra_runs_if_overlap",
    "ci_z",
    "se_target",
    "stability_window",
    "se_slope_target",
    "include_binary_ternary_cyclic",
    "include_binary_ternary_adaptive",
}


@dataclass
class Config:
    name: str
    mode: str  # static | cyclic | adaptive | nn_adaptive
    static_weights: np.ndarray | None = None
    schedule_name: str | None = None
    adaptive: bool = False
    loss_family: str = ""
    comparison_static_config: str = ""
    variant_kind: str = ""
    freq_rad_per_epoch: float | None = None  # fixed angular frequency override (radians per epoch)
    phase_offset: float = 0.0  # phase shift added to all schedule phases (radians)
    static_multipliers: np.ndarray | None = None  # per-component static multipliers applied on top of dynamic weights


@dataclass
class SimData:
    x0: np.ndarray
    v0: np.ndarray
    mass: np.ndarray
    charge: np.ndarray
    x1: np.ndarray
    v1: np.ndarray


class MLPPredictor:
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        hidden_layers: int,
        out_dim: int,
        rng: np.random.Generator,
        init_scale: float = 0.05,
    ):
        hidden_layers_used = max(1, int(hidden_layers))
        layer_dims = [in_dim] + [hidden_dim] * hidden_layers_used + [out_dim]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for din, dout in zip(layer_dims[:-1], layer_dims[1:]):
            self.weights.append(rng.normal(0.0, init_scale, size=(din, dout)))
            self.biases.append(rng.normal(0.0, init_scale, size=(dout,)))

        self._activations: list[np.ndarray] = []

    def forward(self, X: np.ndarray) -> np.ndarray:
        activations: list[np.ndarray] = [X]
        a = X
        for idx, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            z = a @ weight + bias
            if idx < len(self.weights) - 1:
                a = np.tanh(z)
            else:
                a = z
            activations.append(a)
        self._activations = activations
        return a

    def backward(self, dY: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if not self._activations:
            raise RuntimeError("forward must be called before backward")

        grad_weights: list[np.ndarray] = [np.zeros_like(weight) for weight in self.weights]
        grad_biases: list[np.ndarray] = [np.zeros_like(bias) for bias in self.biases]

        delta = dY
        for layer_idx in reversed(range(len(self.weights))):
            a_prev = self._activations[layer_idx]
            grad_weights[layer_idx] = a_prev.T @ delta
            grad_biases[layer_idx] = np.sum(delta, axis=0)

            if layer_idx > 0:
                delta = delta @ self.weights[layer_idx].T
                a_prev_hidden = self._activations[layer_idx]
                delta = delta * (1.0 - a_prev_hidden * a_prev_hidden)

        return grad_weights, grad_biases

    def apply_gradients(self, grad_weights: list[np.ndarray], grad_biases: list[np.ndarray], lr: float) -> None:
        for idx in range(len(self.weights)):
            self.weights[idx] -= lr * grad_weights[idx]
            self.biases[idx] -= lr * grad_biases[idx]


def project_nonnegative_simplex(weights: np.ndarray) -> np.ndarray:
    clipped = np.clip(weights, 0.0, None)
    total = float(np.sum(clipped))
    if total <= EPS:
        return np.ones_like(clipped) / clipped.size
    return clipped / total


def boris_push(x: np.ndarray, v: np.ndarray, charge: np.ndarray, mass: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    qmdt2 = (charge / mass)[:, None] * (dt * 0.5)
    t = qmdt2 * B[None, :]
    t_mag2 = np.sum(t * t, axis=1, keepdims=True)
    s = 2.0 * t / (1.0 + t_mag2)

    v_minus = v
    v_prime = v_minus + np.cross(v_minus, t)
    v_plus = v_minus + np.cross(v_prime, s)
    v_new = v_plus
    x_new = x + v_new * dt
    return x_new, v_new


def simulate_particles(
    n_particles: int,
    steps: int,
    dt: float,
    magnetic_field: np.ndarray,
    seed: int,
) -> SimData:
    rng = np.random.default_rng(seed)

    x0 = rng.uniform(-1.0, 1.0, size=(n_particles, 3))
    v0 = rng.uniform(-1.0, 1.0, size=(n_particles, 3))
    mass = rng.uniform(0.5, 3.0, size=(n_particles,))

    charge_sign = rng.choice(np.array([-1.0, 1.0]), size=(n_particles,))
    charge_mag = rng.uniform(0.5, 2.0, size=(n_particles,))
    charge = charge_sign * charge_mag

    x = x0.copy()
    v = v0.copy()

    for _ in range(steps):
        x, v = boris_push(x, v, charge, mass, magnetic_field, dt)

    return SimData(x0=x0, v0=v0, mass=mass, charge=charge, x1=x, v1=v)


def build_dataset(sim: SimData) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    X = np.column_stack([sim.x0, sim.v0, sim.mass, sim.charge])
    Y = np.column_stack([sim.x1, sim.v1])
    target_scale = float(np.std(Y))

    aux = {
        "mass": sim.mass,
        "charge": sim.charge,
        "v0": sim.v0,
        "speed0_sq": np.sum(sim.v0 * sim.v0, axis=1),
        "energy0": 0.5 * sim.mass * np.sum(sim.v0 * sim.v0, axis=1),
        "target_scale": np.array([max(target_scale, EPS)]),
    }
    return X, Y, aux


def _format_seconds(seconds: float) -> str:
    if seconds < 0:
        seconds = 0
    whole = int(round(seconds))
    hours = whole // 3600
    minutes = (whole % 3600) // 60
    secs = whole % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _stderr(values: list[float]) -> float:
    if len(values) <= 1:
        return float("inf")
    arr = np.asarray(values, dtype=float)
    return float(np.std(arr, ddof=1) / np.sqrt(arr.size))


def _build_group_status(
    results_df: pd.DataFrame,
    min_runs: int,
    se_target: float,
    max_runs_per_group: int,
    stability_window: int,
    se_slope_target: float,
) -> pd.DataFrame:
    group_rows: list[dict[str, float | int | str]] = []
    for (config, profile), chunk in results_df.groupby(["config", "init_weight_profile"]):
        best_values = chunk["best_total"].astype(float).tolist()
        runs = len(best_values)
        se = _stderr(best_values)
        sorted_chunk = chunk.sort_values("run_idx")
        se_finite = bool(np.isfinite(se))
        se_ok = bool(se_finite and se <= se_target)
        min_done = runs >= min_runs
        max_done = runs >= max_runs_per_group
        slope_ok = False
        slope_value = float("nan")
        if runs >= max(2, stability_window):
            tail = sorted_chunk.tail(stability_window)
            y = tail["best_total"].astype(float).to_numpy()
            x = np.arange(y.size, dtype=float)
            slope_value = float(np.polyfit(x, y, deg=1)[0])
            slope_ok = bool(abs(slope_value) <= se_slope_target)

        done = bool((min_done and se_ok and slope_ok) or max_done)
        group_rows.append(
            {
                "config": str(config),
                "init_weight_profile": str(profile),
                "runs_done": runs,
                "best_total_mean": float(np.mean(best_values)),
                "best_total_se": float(se if se_finite else np.nan),
                "best_total_slope": slope_value,
                "min_runs_met": int(min_done),
                "se_target_met": int(se_ok),
                "slope_target_met": int(slope_ok),
                "max_runs_reached": int(max_done),
                "section_done": int(done),
            }
        )
    return pd.DataFrame(group_rows).sort_values(["config", "init_weight_profile"])


def save_particle_csv(sim: SimData, out_csv: Path) -> None:
    df = pd.DataFrame(
        {
            "x0": sim.x0[:, 0],
            "y0": sim.x0[:, 1],
            "z0": sim.x0[:, 2],
            "vx0": sim.v0[:, 0],
            "vy0": sim.v0[:, 1],
            "vz0": sim.v0[:, 2],
            "mass": sim.mass,
            "charge": sim.charge,
            "x_final": sim.x1[:, 0],
            "y_final": sim.x1[:, 1],
            "z_final": sim.x1[:, 2],
            "vx_final": sim.v1[:, 0],
            "vy_final": sim.v1[:, 1],
            "vz_final": sim.v1[:, 2],
            "energy0": 0.5 * sim.mass * np.sum(sim.v0 * sim.v0, axis=1),
            "energy_final": 0.5 * sim.mass * np.sum(sim.v1 * sim.v1, axis=1),
        }
    )
    df.to_csv(out_csv, index=False)


def _read_particle_csv_with_mode(
    csv_path: Path,
    mode: str,
    wait_timeout_sec: float,
    stable_checks: int,
    poll_interval_sec: float = 0.5,
) -> pd.DataFrame:
    path = csv_path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Particle CSV not found: {path}")

    def _read_direct() -> pd.DataFrame:
        return pd.read_csv(path)

    def _read_via_snapshot() -> pd.DataFrame:
        fd, tmp_name = tempfile.mkstemp(prefix="particle_snapshot_", suffix=".csv")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            shutil.copy2(path, tmp_path)
            return pd.read_csv(tmp_path)
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass

    selected_mode = mode.lower().strip()
    if selected_mode == "strict":
        return _read_direct()
    if selected_mode == "snapshot":
        return _read_via_snapshot()
    if selected_mode != "wait-stable":
        raise ValueError(f"Unknown particle CSV mode: {mode}")

    required_stable = max(1, int(stable_checks))
    deadline = time.time() + max(0.0, float(wait_timeout_sec))
    last_signature: tuple[int, int] | None = None
    stable_count = 0
    last_error: Exception | None = None

    while True:
        now = time.time()
        if now > deadline:
            detail = f" Last error: {last_error}" if last_error is not None else ""
            raise TimeoutError(
                f"Timed out waiting for stable particle CSV: {path} "
                f"(timeout={wait_timeout_sec}s, checks={required_stable}).{detail}"
            )

        try:
            stat = path.stat()
            signature = (int(stat.st_size), int(stat.st_mtime_ns))
            if signature == last_signature:
                stable_count += 1
            else:
                stable_count = 1
                last_signature = signature

            if stable_count >= required_stable:
                return _read_via_snapshot()
        except Exception as exc:
            last_error = exc
            stable_count = 0

        time.sleep(max(0.05, poll_interval_sec))


def _simulate_finals_from_initials(
    x0: np.ndarray,
    v0: np.ndarray,
    mass: np.ndarray,
    charge: np.ndarray,
    magnetic_field: np.ndarray,
    dt: float,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x0, dtype=float).copy()
    v = np.asarray(v0, dtype=float).copy()
    mass_arr = np.asarray(mass, dtype=float)
    charge_arr = np.asarray(charge, dtype=float)
    for _ in range(int(steps)):
        x, v = boris_push(x, v, charge_arr, mass_arr, magnetic_field, float(dt))
    return x, v


def _prepare_sim_data(
    particle_df: pd.DataFrame | None,
    n_particles: int,
    steps: int,
    dt: float,
    magnetic_field: np.ndarray,
    sim_seed: int,
) -> tuple[SimData, str]:
    if particle_df is None:
        sim = simulate_particles(
            n_particles=n_particles,
            steps=steps,
            dt=dt,
            magnetic_field=magnetic_field,
            seed=sim_seed,
        )
        return sim, "simulated"

    missing_required = [col for col in REQUIRED_PARTICLE_COLUMNS if col not in particle_df.columns]
    if missing_required:
        raise ValueError(f"Particle CSV missing required columns: {missing_required}")

    numeric_df = particle_df.copy()
    for col in REQUIRED_PARTICLE_COLUMNS + [c for c in FINAL_PARTICLE_COLUMNS if c in numeric_df.columns]:
        numeric_df[col] = pd.to_numeric(numeric_df[col], errors="coerce")

    if numeric_df[REQUIRED_PARTICLE_COLUMNS].isnull().any().any():
        bad_counts = {
            col: int(numeric_df[col].isnull().sum())
            for col in REQUIRED_PARTICLE_COLUMNS
            if int(numeric_df[col].isnull().sum()) > 0
        }
        raise ValueError(f"Particle CSV has non-numeric/NaN values in required columns: {bad_counts}")

    x0 = numeric_df[["x0", "y0", "z0"]].to_numpy(dtype=float)
    v0 = numeric_df[["vx0", "vy0", "vz0"]].to_numpy(dtype=float)
    mass = numeric_df["mass"].to_numpy(dtype=float)
    charge = numeric_df["charge"].to_numpy(dtype=float)

    has_final_cols = all(col in numeric_df.columns for col in FINAL_PARTICLE_COLUMNS)
    finals_have_nans = bool(
        has_final_cols and numeric_df[FINAL_PARTICLE_COLUMNS].isnull().any().any()
    )

    if has_final_cols and not finals_have_nans:
        x1 = numeric_df[["x_final", "y_final", "z_final"]].to_numpy(dtype=float)
        v1 = numeric_df[["vx_final", "vy_final", "vz_final"]].to_numpy(dtype=float)
        source = "external_csv_with_targets"
    else:
        x1, v1 = _simulate_finals_from_initials(
            x0=x0,
            v0=v0,
            mass=mass,
            charge=charge,
            magnetic_field=magnetic_field,
            dt=dt,
            steps=steps,
        )
        source = "external_csv_simulated_targets"

    sim = SimData(x0=x0, v0=v0, mass=mass, charge=charge, x1=x1, v1=v1)
    return sim, source


def _build_resume_fingerprint(
    args: argparse.Namespace,
    epochs_used: int,
    hidden_layers_used: int,
    validation_fraction_used: float,
    sim_source: str,
    external_particle_csv: Path | None,
    sim_seed_used: int,
    train_seed_used: int,
) -> dict[str, float | int | str]:
    return {
        "particles": int(args.particles),
        "steps": int(args.steps),
        "dt": float(args.dt),
        "bx": float(args.bx),
        "by": float(args.by),
        "bz": float(args.bz),
        "epochs_used": int(epochs_used),
        "lr": float(args.lr),
        "init_scale": float(args.init_scale),
        "hidden_dim": int(args.hidden_dim),
        "hidden_layers": int(hidden_layers_used),
        "validation_fraction": float(validation_fraction_used),
        "runs_per_config": int(args.runs_per_config),
        "extra_runs_if_overlap": int(args.extra_runs_if_overlap),
        "ci_z": float(args.ci_z),
        "se_target": float(args.se_target),
        "stability_window": int(args.stability_window),
        "se_slope_target": float(args.se_slope_target),
        "include_binary_ternary_cyclic": int(bool(args.include_binary_ternary_cyclic)),
        "include_binary_ternary_adaptive": int(bool(args.include_binary_ternary_adaptive)),
        "include_binary_ternary_nn_adaptive": int(bool(args.include_binary_ternary_nn_adaptive)),
        "sim_seed_effective": int(sim_seed_used),
        "train_seed_effective": int(train_seed_used),
        "particle_source_mode": str(sim_source),
        "particle_source_external_csv": str(external_particle_csv) if external_particle_csv is not None else "",
    }


def _load_prior_resume_fingerprint(
    out_dir: Path,
    live_results_csv: Path,
    resume_state_json: Path,
) -> dict[str, float | int | str] | None:
    metadata_path = out_dir / "run_metadata.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text())
            fingerprint = metadata.get("resume_fingerprint")
            if isinstance(fingerprint, dict):
                return {k: fingerprint[k] for k in RESUME_FINGERPRINT_KEYS if k in fingerprint}

            fallback = {}
            for key in RESUME_FINGERPRINT_KEYS:
                if key in metadata:
                    fallback[key] = metadata[key]
            if fallback:
                return fallback
        except Exception:
            pass

    if resume_state_json.exists():
        try:
            state = json.loads(resume_state_json.read_text())
            fingerprint = state.get("resume_fingerprint")
            if isinstance(fingerprint, dict):
                return {k: fingerprint[k] for k in RESUME_FINGERPRINT_KEYS if k in fingerprint}
        except Exception:
            pass

    if live_results_csv.exists():
        try:
            prior_results_df = pd.read_csv(live_results_csv)
            if prior_results_df.empty:
                return None
            first = prior_results_df.iloc[0]
            fallback_from_results = {
                "particles": int(first["particles"]) if "particles" in prior_results_df.columns else None,
                "steps": int(first["steps"]) if "steps" in prior_results_df.columns else None,
                "dt": float(first["dt"]) if "dt" in prior_results_df.columns else None,
                "bx": float(first["B_x"]) if "B_x" in prior_results_df.columns else None,
                "by": float(first["B_y"]) if "B_y" in prior_results_df.columns else None,
                "bz": float(first["B_z"]) if "B_z" in prior_results_df.columns else None,
                "epochs_used": int(first["epochs"]) if "epochs" in prior_results_df.columns else None,
                "lr": float(first["lr"]) if "lr" in prior_results_df.columns else None,
                "init_scale": float(first["init_scale"]) if "init_scale" in prior_results_df.columns else None,
                "hidden_dim": int(first["hidden_dim"]) if "hidden_dim" in prior_results_df.columns else None,
                "hidden_layers": int(first["hidden_layers"]) if "hidden_layers" in prior_results_df.columns else None,
                "validation_fraction": float(first["validation_fraction"]) if "validation_fraction" in prior_results_df.columns else None,
                "train_seed_effective": int(first["seed"]) if "seed" in prior_results_df.columns else None,
            }
            return {k: v for k, v in fallback_from_results.items() if v is not None}
        except Exception:
            return None

    return None


def _compare_resume_fingerprints(
    current_fp: dict[str, float | int | str],
    prior_fp: dict[str, float | int | str],
) -> list[tuple[str, str, str]]:
    mismatches: list[tuple[str, str, str]] = []
    for key in RESUME_FINGERPRINT_KEYS:
        if key not in current_fp or key not in prior_fp:
            continue
        current_value = current_fp[key]
        prior_value = prior_fp[key]
        if key in RESUME_FINGERPRINT_NUMERIC_KEYS:
            try:
                current_f = float(current_value)
                prior_f = float(prior_value)
            except Exception:
                mismatches.append((key, str(current_value), str(prior_value)))
                continue
            if not np.isclose(current_f, prior_f, rtol=1e-12, atol=1e-12):
                mismatches.append((key, str(current_value), str(prior_value)))
        else:
            if str(current_value) != str(prior_value):
                mismatches.append((key, str(current_value), str(prior_value)))
    return mismatches


def _welch_t_pvalue(values_a: np.ndarray, values_b: np.ndarray) -> float:
    a = values_a.astype(float)
    b = values_b.astype(float)
    if a.size < 2 or b.size < 2:
        return float("nan")
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    denom = np.sqrt(var_a / a.size + var_b / b.size)
    if denom <= EPS:
        return 1.0
    t_stat = abs((mean_a - mean_b) / denom)
    p_two_sided = math.erfc(t_stat / np.sqrt(2.0))
    return float(np.clip(p_two_sided, 0.0, 1.0))


def _anova_f_stat(values: np.ndarray, groups: np.ndarray) -> float:
    if values.size <= 1:
        return float("nan")
    overall_mean = float(np.mean(values))
    unique_groups = np.unique(groups)
    if unique_groups.size <= 1:
        return float("nan")

    ss_between = 0.0
    ss_within = 0.0
    for grp in unique_groups:
        chunk = values[groups == grp]
        if chunk.size == 0:
            continue
        mean_grp = float(np.mean(chunk))
        ss_between += chunk.size * (mean_grp - overall_mean) ** 2
        ss_within += float(np.sum((chunk - mean_grp) ** 2))

    df_between = unique_groups.size - 1
    df_within = values.size - unique_groups.size
    if df_between <= 0 or df_within <= 0 or ss_within <= EPS:
        return float("nan")
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    return float(ms_between / max(ms_within, EPS))


def _acquire_file_lock(lock_path: Path, timeout_sec: float = 120.0, poll_sec: float = 0.1) -> None:
    deadline = time.time() + max(1.0, float(timeout_sec))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, str(os.getpid()).encode("utf-8"))
            finally:
                os.close(fd)
            return
        except FileExistsError:
            if time.time() > deadline:
                raise TimeoutError(f"Timed out acquiring file lock: {lock_path}")
            time.sleep(max(0.01, float(poll_sec)))


def _release_file_lock(lock_path: Path) -> None:
    try:
        lock_path.unlink(missing_ok=True)
    except Exception:
        pass


def _replace_with_retry(tmp_path: Path, path: Path, attempts: int = 8, base_delay_sec: float = 0.25) -> None:
    # Transient PermissionError can occur on Windows when AV/indexers briefly lock files.
    for attempt in range(attempts):
        try:
            os.replace(tmp_path, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(base_delay_sec * (2 ** attempt))


def _write_csv_atomic(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_csv(tmp_path, index=False)
        _replace_with_retry(tmp_path, path)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def _merge_write_csv_with_lock(
    csv_path: Path,
    new_df: pd.DataFrame,
    dedupe_cols: list[str],
    lock_timeout_sec: float = 120.0,
) -> None:
    lock_path = csv_path.with_suffix(csv_path.suffix + ".lock")
    _acquire_file_lock(lock_path, timeout_sec=lock_timeout_sec)
    try:
        if csv_path.exists():
            try:
                existing_df = pd.read_csv(csv_path)
            except Exception:
                existing_df = pd.DataFrame()
        else:
            existing_df = pd.DataFrame()

        merged_df = pd.concat([existing_df, new_df], ignore_index=True, sort=False)
        dedupe_keys = [col for col in dedupe_cols if col in merged_df.columns]
        if dedupe_keys:
            merged_df = merged_df.drop_duplicates(subset=dedupe_keys, keep="last")
        _write_csv_atomic(csv_path, merged_df)
    finally:
        _release_file_lock(lock_path)


def _overwrite_csv_with_lock(csv_path: Path, df: pd.DataFrame, lock_timeout_sec: float = 120.0) -> None:
    lock_path = csv_path.with_suffix(csv_path.suffix + ".lock")
    _acquire_file_lock(lock_path, timeout_sec=lock_timeout_sec)
    try:
        _write_csv_atomic(csv_path, df)
    finally:
        _release_file_lock(lock_path)


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2))
        _replace_with_retry(tmp_path, path)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def _write_json_with_lock(path: Path, payload: dict[str, object], lock_timeout_sec: float = 120.0) -> None:
    lock_path = path.with_suffix(path.suffix + ".lock")
    _acquire_file_lock(lock_path, timeout_sec=lock_timeout_sec)
    try:
        _write_json_atomic(path, payload)
    finally:
        _release_file_lock(lock_path)


def build_loss_method_significance(
    results_df: pd.DataFrame,
    alpha: float,
    permutations: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    grouped = results_df.groupby("loss_family")
    summary_rows: list[dict[str, float | int | str]] = []
    family_to_values: dict[str, np.ndarray] = {}

    for family, chunk in grouped:
        values = chunk["best_total"].to_numpy(dtype=float)
        family_to_values[str(family)] = values
        n = int(values.size)
        mean_val = float(np.mean(values)) if n > 0 else float("nan")
        std_val = float(np.std(values, ddof=1)) if n > 1 else 0.0
        se_val = float(std_val / np.sqrt(n)) if n > 0 else float("nan")
        ci95 = 1.96 * se_val if n > 1 else float("nan")
        summary_rows.append(
            {
                "loss_family": str(family),
                "n": n,
                "best_total_mean": mean_val,
                "best_total_std": std_val,
                "best_total_se": se_val,
                "best_total_ci95_half_width": ci95,
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("best_total_mean").reset_index(drop=True)
    if summary_df.empty:
        empty = pd.DataFrame()
        return summary_df, empty, empty

    best_family = str(summary_df.iloc[0]["loss_family"])
    summary_df["is_best_mean"] = (summary_df["loss_family"] == best_family).astype(int)

    pairwise_rows: list[dict[str, float | int | str]] = []
    families = sorted(family_to_values.keys())
    for i, fam_a in enumerate(families):
        for fam_b in families[i + 1 :]:
            pvalue = _welch_t_pvalue(family_to_values[fam_a], family_to_values[fam_b])
            pairwise_rows.append(
                {
                    "family_a": fam_a,
                    "family_b": fam_b,
                    "pvalue_welch_normal_approx": pvalue,
                    "significant_at_alpha": int(bool(np.isfinite(pvalue) and pvalue < alpha)),
                }
            )
    pairwise_df = pd.DataFrame(pairwise_rows)

    values_all = results_df["best_total"].to_numpy(dtype=float)
    labels_all = results_df["loss_family"].astype(str).to_numpy()
    observed_f = _anova_f_stat(values_all, labels_all)
    perm_count = max(0, int(permutations))
    if np.isfinite(observed_f) and perm_count > 0:
        rng = np.random.default_rng(20261105)
        ge = 0
        for _ in range(perm_count):
            shuffled = rng.permutation(labels_all)
            f_perm = _anova_f_stat(values_all, shuffled)
            if np.isfinite(f_perm) and f_perm >= observed_f:
                ge += 1
        p_perm = (ge + 1) / (perm_count + 1)
    else:
        p_perm = float("nan")

    overall_df = pd.DataFrame(
        [
            {
                "anova_f_observed": observed_f,
                "permutation_count": perm_count,
                "pvalue_permutation": p_perm,
                "significant_at_alpha": int(bool(np.isfinite(p_perm) and p_perm < alpha)),
                "alpha": float(alpha),
            }
        ]
    )
    return summary_df, pairwise_df, overall_df


def compute_losses_and_gradient(
    pred: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    mass: np.ndarray,
    charge: np.ndarray,
    v0: np.ndarray,
    energy0: np.ndarray,
    dt_total: float,
    magnetic_field: np.ndarray,
) -> tuple[float, float, float, float, np.ndarray]:
    residual = pred - target
    n_total = residual.size
    n_rows = residual.shape[0]

    mse = float(np.mean(residual * residual))
    rmse = float(np.sqrt(mse + EPS))
    mae = float(np.mean(np.abs(residual)))

    v_pred = pred[:, 3:6]
    energy_pred = 0.5 * mass * np.sum(v_pred * v_pred, axis=1)
    rel_energy_err = (energy_pred - energy0) / (np.abs(energy0) + EPS)
    energy_loss = float(np.mean(np.abs(rel_energy_err)))

    inv_dt = 1.0 / max(dt_total, EPS)
    bx, by, bz = float(magnetic_field[0]), float(magnetic_field[1]), float(magnetic_field[2])
    cross_matrix = np.array(
        [
            [0.0, bz, -by],
            [-bz, 0.0, bx],
            [by, -bx, 0.0],
        ],
        dtype=float,
    )
    c = (charge / np.maximum(mass, EPS)).astype(float)
    r = inv_dt * (v_pred - v0) - (c[:, None] * np.cross(v_pred, magnetic_field[None, :]))
    lorentz_loss = float(np.mean(np.abs(r)))
    physics_loss = 0.5 * (energy_loss + lorentz_loss)

    d_rmse = residual / (n_total * max(rmse, np.sqrt(EPS)))
    d_mae = np.sign(residual) / n_total

    d_phys = np.zeros_like(pred)
    coeff = np.sign(rel_energy_err) / (n_rows * (np.abs(energy0) + EPS))
    d_energy = coeff[:, None] * (mass[:, None] * v_pred)

    d_lorentz = np.zeros_like(v_pred)
    sign_r = np.sign(r)
    denom = float(max(n_rows * 3, 1))
    for idx in range(n_rows):
        transform = inv_dt * np.eye(3) - c[idx] * cross_matrix
        d_lorentz[idx, :] = (sign_r[idx, :] @ transform) / denom

    d_phys[:, 3:6] = 0.5 * (d_energy + d_lorentz)

    grad_pred = weights[0] * d_rmse + weights[1] * d_mae + weights[2] * d_phys
    total_loss = float(weights[0] * rmse + weights[1] * mae + weights[2] * physics_loss)
    return rmse, mae, physics_loss, total_loss, grad_pred


def cyclic_weights(
    schedule_name: str,
    epoch: int,
    total_epochs: int,
    freq_rad_per_epoch: float | None = None,
    phase_offset: float = 0.0,
) -> np.ndarray:
    phases = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]) + float(phase_offset)

    if freq_rad_per_epoch is not None and float(freq_rad_per_epoch) > 0.0:
        # Fixed angular frequency in radians per epoch (overrides duration-scaled schedules).
        angle = float(freq_rad_per_epoch) * epoch
        if schedule_name == "shifted_sine":
            raw = np.sin(angle + phases) + 1.10
        else:
            # abs_sine and exp_freq_abs_sine collapse to a fixed-frequency rectified sine.
            raw = np.abs(np.sin(angle + phases)) + 0.08
        return project_nonnegative_simplex(raw)

    t = epoch / max(total_epochs - 1, 1)

    if schedule_name == "shifted_sine":
        raw = np.sin(2.0 * np.pi * t + phases) + 1.10
    elif schedule_name == "abs_sine":
        raw = np.abs(np.sin(2.0 * np.pi * t + phases)) + 0.08
    elif schedule_name == "exp_freq_abs_sine":
        freq = 2.0 * np.pi * np.exp(1.6 * t)
        raw = np.abs(np.sin(freq * t + phases)) + 0.08
    else:
        raise ValueError(f"Unknown schedule: {schedule_name}")

    return project_nonnegative_simplex(raw)


def adaptive_next_weights(last_weights: list[np.ndarray], last_total_losses: list[float], epoch: int) -> tuple[np.ndarray | None, bool]:
    if len(last_weights) < 10 or len(last_total_losses) < 10:
        return None, False

    W = np.vstack(last_weights[-10:])
    losses = np.array(last_total_losses[-10:], dtype=float)
    if not (np.all(np.isfinite(W)) and np.all(np.isfinite(losses))):
        return None, False
    times = np.arange(W.shape[0], dtype=float)

    A = np.column_stack([W, times, np.ones_like(times)])
    try:
        beta, *_ = np.linalg.lstsq(A, losses, rcond=None)
    except np.linalg.LinAlgError:
        return None, False
    beta_w = beta[:3]

    highest_idx = int(np.argmax(beta_w))
    target = np.zeros(3, dtype=float)
    target[highest_idx] = 1.0

    current = W[-1]
    gamma = 0.12 * (0.5 + 0.5 * np.sin(0.35 * epoch))
    updated = current + gamma * (target - current)
    updated = project_nonnegative_simplex(updated)
    return updated, True


class ReversibleLossRNN:
    """Reversible RNN over a sequence of (loss-component weights, losses) steps.

    The hidden state is split into two halves (h1, h2) updated with additive
    coupling blocks:

        h1' = h1 + tanh([h2, x] @ Wf + bf)
        h2' = h2 + tanh([h1', x] @ Wg + bg)

    which is exactly invertible given the input x:

        h2 = h2' - tanh([h1', x] @ Wg + bg)
        h1 = h1' - tanh([h2, x] @ Wf + bf)

    Backpropagation-through-time reconstructs hidden states with the inverse
    instead of storing them, so only the inputs and final state are kept.

    A prediction head takes the encoded state plus a candidate *next* weight
    vector (components summing to one) and predicts the next per-component
    losses.
    """

    def __init__(
        self,
        in_dim: int,
        n_components: int,
        half_dim: int = 8,
        head_hidden: int = 16,
        rng: np.random.Generator | None = None,
        init_scale: float = 0.08,
    ):
        rng = rng or np.random.default_rng()
        self.half = int(half_dim)
        self.in_dim = int(in_dim)
        self.n_components = int(n_components)
        self.Wf = rng.normal(0.0, init_scale, size=(self.half + self.in_dim, self.half))
        self.bf = np.zeros(self.half)
        self.Wg = rng.normal(0.0, init_scale, size=(self.half + self.in_dim, self.half))
        self.bg = np.zeros(self.half)
        self.Wh1 = rng.normal(0.0, init_scale, size=(2 * self.half + self.n_components, head_hidden))
        self.bh1 = np.zeros(head_hidden)
        self.Wh2 = rng.normal(0.0, init_scale, size=(head_hidden, self.n_components))
        self.bh2 = np.zeros(self.n_components)

    def step(self, h1: np.ndarray, h2: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = np.tanh(np.concatenate([h2, x]) @ self.Wf + self.bf)
        h1n = h1 + f
        g = np.tanh(np.concatenate([h1n, x]) @ self.Wg + self.bg)
        h2n = h2 + g
        return h1n, h2n

    def inverse_step(self, h1n: np.ndarray, h2n: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = np.tanh(np.concatenate([h1n, x]) @ self.Wg + self.bg)
        h2 = h2n - g
        f = np.tanh(np.concatenate([h2, x]) @ self.Wf + self.bf)
        h1 = h1n - f
        return h1, h2

    def encode(self, xs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        h1 = np.zeros(self.half)
        h2 = np.zeros(self.half)
        for x in xs:
            h1, h2 = self.step(h1, h2, x)
        return h1, h2

    def predict(self, h1: np.ndarray, h2: np.ndarray, w_next: np.ndarray) -> np.ndarray:
        u = np.concatenate([h1, h2, w_next])
        a = np.tanh(u @ self.Wh1 + self.bh1)
        return a @ self.Wh2 + self.bh2

    def train_sequence(
        self,
        xs: list[np.ndarray],
        w_nexts: list[np.ndarray | None],
        y_nexts: list[np.ndarray | None],
        lr: float,
    ) -> float:
        """One BPTT pass; at each step t with a training pair the head predicts
        the next losses from the state after consuming xs[t] and w_nexts[t].

        Hidden states are reconstructed backward via inverse_step (reversible),
        so only inputs and the final state are retained from the forward pass.
        """
        h1, h2 = self.encode(xs)

        dWf = np.zeros_like(self.Wf)
        dbf = np.zeros_like(self.bf)
        dWg = np.zeros_like(self.Wg)
        dbg = np.zeros_like(self.bg)
        dWh1 = np.zeros_like(self.Wh1)
        dbh1 = np.zeros_like(self.bh1)
        dWh2 = np.zeros_like(self.Wh2)
        dbh2 = np.zeros_like(self.bh2)

        dh1 = np.zeros(self.half)
        dh2 = np.zeros(self.half)
        total_loss = 0.0
        n_pairs = max(1, sum(1 for w in w_nexts if w is not None))

        for t in reversed(range(len(xs))):
            x = xs[t]
            w_next = w_nexts[t]
            y_next = y_nexts[t]
            if w_next is not None and y_next is not None:
                u = np.concatenate([h1, h2, w_next])
                a = np.tanh(u @ self.Wh1 + self.bh1)
                pred = a @ self.Wh2 + self.bh2
                err = (pred - y_next) / n_pairs
                total_loss += 0.5 * float(np.sum((pred - y_next) ** 2))
                dWh2 += np.outer(a, err)
                dbh2 += err
                da = (err @ self.Wh2.T) * (1.0 - a * a)
                dWh1 += np.outer(u, da)
                dbh1 += da
                du = da @ self.Wh1.T
                dh1 = dh1 + du[: self.half]
                dh2 = dh2 + du[self.half : 2 * self.half]

            # Reconstruct the previous hidden state via the inverse mapping.
            h1p, h2p = self.inverse_step(h1, h2, x)
            g = h2 - h2p
            f = h1 - h1p

            dg_pre = dh2 * (1.0 - g * g)
            dWg += np.outer(np.concatenate([h1, x]), dg_pre)
            dbg += dg_pre
            dh1a = dh1 + dg_pre @ self.Wg[: self.half].T
            dh2_prev = dh2.copy()

            df_pre = dh1a * (1.0 - f * f)
            dWf += np.outer(np.concatenate([h2p, x]), df_pre)
            dbf += df_pre
            dh1 = dh1a
            dh2 = dh2_prev + df_pre @ self.Wf[: self.half].T

            h1, h2 = h1p, h2p

        grads = [dWf, dbf, dWg, dbg, dWh1, dbh1, dWh2, dbh2]
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
        clip = 5.0
        scale = clip / norm if norm > clip else 1.0
        params = [self.Wf, self.bf, self.Wg, self.bg, self.Wh1, self.bh1, self.Wh2, self.bh2]
        for p, gradient in zip(params, grads):
            p -= lr * scale * gradient
        return total_loss / n_pairs


class NNAdaptiveWeightController:
    """Online controller replacing the polynomial adaptive guess.

    Each time it is invoked between model updates it (1) trains the reversible
    RNN on the sequence that starts at the latest returned values and goes back
    at most (n_components ** 2) * 2 entries, then (2) proposes the next weight
    vector on the simplex whose predicted total loss gives the largest drop.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        n_components: int = 3,
        lr: float = 0.02,
        n_candidates: int = 16,
    ):
        self.n = int(n_components)
        self.window = (self.n ** 2) * 2
        in_dim = self.n + self.n + 1  # weights + component losses + total
        self.net = ReversibleLossRNN(in_dim=in_dim, n_components=self.n, rng=rng)
        self.rng = rng
        self.lr = float(lr)
        self.n_candidates = int(n_candidates)
        self.scale: float | None = None

    def _make_input(self, weights: np.ndarray, comps: np.ndarray, total: float) -> np.ndarray:
        s = self.scale if self.scale else 1.0
        return np.concatenate([weights, comps / s, [total / s]])

    def update_and_propose(
        self,
        weights_hist: list[np.ndarray],
        comp_hists: tuple[list[float], ...],
        total_hist: list[float],
    ) -> tuple[np.ndarray | None, bool]:
        length = len(total_hist)
        if length < 4:
            return None, False

        if self.scale is None:
            self.scale = max(float(np.mean(total_hist[: min(4, length)])), EPS)

        start = max(0, length - self.window)
        xs: list[np.ndarray] = []
        w_nexts: list[np.ndarray | None] = []
        y_nexts: list[np.ndarray | None] = []
        for t in range(start, length):
            comps = np.array([comp_hists[0][t], comp_hists[1][t], comp_hists[2][t]], dtype=float)
            xs.append(self._make_input(weights_hist[t], comps, total_hist[t]))
            if t + 1 < length:
                next_comps = np.array(
                    [comp_hists[0][t + 1], comp_hists[1][t + 1], comp_hists[2][t + 1]], dtype=float
                )
                w_nexts.append(weights_hist[t + 1].copy())
                y_nexts.append(next_comps / self.scale)
            else:
                w_nexts.append(None)
                y_nexts.append(None)

        if not all(np.all(np.isfinite(x)) for x in xs):
            return None, False

        self.net.train_sequence(xs, w_nexts, y_nexts, self.lr)

        h1, h2 = self.net.encode(xs)
        current = weights_hist[-1]
        candidates: list[np.ndarray] = [current.copy(), np.full(self.n, 1.0 / self.n)]
        for idx in range(self.n):
            vertex = np.zeros(self.n)
            vertex[idx] = 1.0
            candidates.append(vertex)
        dirichlet = self.rng.dirichlet(np.ones(self.n), size=self.n_candidates)
        candidates.extend(dirichlet)
        for _ in range(6):
            perturbed = project_nonnegative_simplex(current + self.rng.normal(0.0, 0.15, size=self.n))
            candidates.append(perturbed)

        best_w: np.ndarray | None = None
        best_total = float("inf")
        for w in candidates:
            w = project_nonnegative_simplex(np.asarray(w, dtype=float))
            pred_comps = self.net.predict(h1, h2, w)
            pred_total = float(np.dot(w, pred_comps))
            if not np.isfinite(pred_total):
                continue
            if pred_total < best_total:
                best_total = pred_total
                best_w = w
        if best_w is None:
            return None, False
        return best_w, True


def load_custom_configs(path: Path) -> list[Config]:
    """Load bespoke configs from a JSON list (used for freq/phase/multiplier sweeps)."""
    data = json.loads(path.read_text())
    configs: list[Config] = []
    for item in data:
        sw = item.get("static_weights")
        mults = item.get("static_multipliers")
        configs.append(
            Config(
                name=str(item["name"]),
                mode=str(item.get("mode", "static")),
                static_weights=np.array(sw, dtype=float) if sw is not None else None,
                schedule_name=item.get("schedule_name"),
                adaptive=bool(item.get("adaptive", False)),
                loss_family=str(item.get("loss_family", "")),
                comparison_static_config=str(item.get("comparison_static_config", "")),
                variant_kind=str(item.get("variant_kind", "")),
                freq_rad_per_epoch=(float(item["freq_rad_per_epoch"]) if item.get("freq_rad_per_epoch") is not None else None),
                phase_offset=float(item.get("phase_offset", 0.0)),
                static_multipliers=np.array(mults, dtype=float) if mults is not None else None,
            )
        )
    if not configs:
        raise ValueError(f"No configs found in custom configs JSON: {path}")
    return configs


def make_initial_weight_profiles() -> dict[str, np.ndarray]:
    return {
        "iw_equal": np.array([1 / 3, 1 / 3, 1 / 3], dtype=float),
        "iw_rmse_bias": np.array([0.6, 0.25, 0.15], dtype=float),
        "iw_phys_bias": np.array([0.15, 0.25, 0.6], dtype=float),
    }


def make_configs(
    include_binary_ternary_cyclic: bool = False,
    include_binary_ternary_adaptive: bool = False,
    include_binary_ternary_nn_adaptive: bool = False,
) -> list[Config]:
    configs: list[Config] = []

    schedule_names = ["shifted_sine", "abs_sine", "exp_freq_abs_sine"]

    configs.append(
        Config(
            name="single_rmse",
            mode="static",
            static_weights=np.array([1.0, 0.0, 0.0]),
            loss_family="single",
            comparison_static_config="single_rmse",
            variant_kind="static",
        )
    )
    configs.append(
        Config(
            name="single_mae",
            mode="static",
            static_weights=np.array([0.0, 1.0, 0.0]),
            loss_family="single",
            comparison_static_config="single_mae",
            variant_kind="static",
        )
    )
    configs.append(
        Config(
            name="single_physics",
            mode="static",
            static_weights=np.array([0.0, 0.0, 1.0]),
            loss_family="single",
            comparison_static_config="single_physics",
            variant_kind="static",
        )
    )

    binary_bases: list[tuple[str, np.ndarray]] = []

    pair_weight_sets = [(0.2, 0.8), (0.5, 0.5), (0.8, 0.2)]
    pairs = [
        ("rmse_mae", 0, 1),
        ("rmse_physics", 0, 2),
        ("mae_physics", 1, 2),
    ]
    for pair_name, left_idx, right_idx in pairs:
        for a, b in pair_weight_sets:
            w = np.zeros(3)
            w[left_idx] = a
            w[right_idx] = b
            base_name = f"binary_{pair_name}_{a:.1f}_{b:.1f}"
            binary_bases.append((base_name, w.copy()))
            configs.append(
                Config(
                    name=base_name,
                    mode="static",
                    static_weights=w,
                    loss_family="binary",
                    comparison_static_config=base_name,
                    variant_kind="static",
                )
            )

    ternary_bases: list[tuple[str, np.ndarray]] = []

    tri_weights = [
        np.array([1 / 3, 1 / 3, 1 / 3], dtype=float),
        np.array([0.6, 0.2, 0.2], dtype=float),
        np.array([0.2, 0.6, 0.2], dtype=float),
    ]
    for idx, w in enumerate(tri_weights, start=1):
        base_name = f"ternary_{idx}"
        ternary_bases.append((base_name, w.copy()))
        configs.append(
            Config(
                name=base_name,
                mode="static",
                static_weights=w,
                loss_family="ternary",
                comparison_static_config=base_name,
                variant_kind="static",
            )
        )

    configs.append(
        Config(
            name="cyclic_shifted_sine",
            mode="cyclic",
            schedule_name="shifted_sine",
            loss_family="dynamic",
            variant_kind="cyclic_global",
        )
    )
    configs.append(
        Config(
            name="cyclic_abs_sine",
            mode="cyclic",
            schedule_name="abs_sine",
            loss_family="dynamic",
            variant_kind="cyclic_global",
        )
    )
    configs.append(
        Config(
            name="cyclic_exp_freq_abs_sine",
            mode="cyclic",
            schedule_name="exp_freq_abs_sine",
            loss_family="dynamic",
            variant_kind="cyclic_global",
        )
    )

    configs.append(
        Config(
            name="adaptive_shifted_sine",
            mode="adaptive",
            schedule_name="shifted_sine",
            adaptive=True,
            loss_family="adaptive",
            variant_kind="adaptive_global",
        )
    )
    configs.append(
        Config(
            name="adaptive_abs_sine",
            mode="adaptive",
            schedule_name="abs_sine",
            adaptive=True,
            loss_family="adaptive",
            variant_kind="adaptive_global",
        )
    )
    configs.append(
        Config(
            name="adaptive_exp_freq_abs_sine",
            mode="adaptive",
            schedule_name="exp_freq_abs_sine",
            adaptive=True,
            loss_family="adaptive",
            variant_kind="adaptive_global",
        )
    )

    if include_binary_ternary_cyclic:
        for base_name, base_weights in binary_bases:
            for schedule_name in schedule_names:
                configs.append(
                    Config(
                        name=f"{base_name}__cyclic_{schedule_name}",
                        mode="cyclic",
                        static_weights=base_weights.copy(),
                        schedule_name=schedule_name,
                        loss_family="binary",
                        comparison_static_config=base_name,
                        variant_kind="cyclic_binary",
                    )
                )

        for base_name, base_weights in ternary_bases:
            for schedule_name in schedule_names:
                configs.append(
                    Config(
                        name=f"{base_name}__cyclic_{schedule_name}",
                        mode="cyclic",
                        static_weights=base_weights.copy(),
                        schedule_name=schedule_name,
                        loss_family="ternary",
                        comparison_static_config=base_name,
                        variant_kind="cyclic_ternary",
                    )
                )

    if include_binary_ternary_adaptive:
        for base_name, base_weights in binary_bases:
            for schedule_name in schedule_names:
                configs.append(
                    Config(
                        name=f"{base_name}__adaptive_{schedule_name}",
                        mode="adaptive",
                        static_weights=base_weights.copy(),
                        schedule_name=schedule_name,
                        adaptive=True,
                        loss_family="binary",
                        comparison_static_config=base_name,
                        variant_kind="adaptive_binary",
                    )
                )

        for base_name, base_weights in ternary_bases:
            for schedule_name in schedule_names:
                configs.append(
                    Config(
                        name=f"{base_name}__adaptive_{schedule_name}",
                        mode="adaptive",
                        static_weights=base_weights.copy(),
                        schedule_name=schedule_name,
                        adaptive=True,
                        loss_family="ternary",
                        comparison_static_config=base_name,
                        variant_kind="adaptive_ternary",
                    )
                )

    if include_binary_ternary_nn_adaptive:
        for base_name, base_weights in binary_bases:
            for schedule_name in schedule_names:
                configs.append(
                    Config(
                        name=f"{base_name}__nnadaptive_{schedule_name}",
                        mode="nn_adaptive",
                        static_weights=base_weights.copy(),
                        schedule_name=schedule_name,
                        adaptive=True,
                        loss_family="binary",
                        comparison_static_config=base_name,
                        variant_kind="nn_adaptive_binary",
                    )
                )

        for base_name, base_weights in ternary_bases:
            for schedule_name in schedule_names:
                configs.append(
                    Config(
                        name=f"{base_name}__nnadaptive_{schedule_name}",
                        mode="nn_adaptive",
                        static_weights=base_weights.copy(),
                        schedule_name=schedule_name,
                        adaptive=True,
                        loss_family="ternary",
                        comparison_static_config=base_name,
                        variant_kind="nn_adaptive_ternary",
                    )
                )

    return configs


def _epoch_reach_90pct_best_gap(history: list[float]) -> int:
    best_idx = int(np.argmin(history))
    best_value = history[best_idx]
    initial_value = history[0]
    threshold = best_value + 0.1 * (initial_value - best_value)
    for idx, value in enumerate(history):
        if value <= threshold:
            return idx + 1
    return len(history)


def select_overlap_groups_for_extra_trials(results_df: pd.DataFrame, ci_z: float = 2.053748910631823) -> set[tuple[str, str]]:
    rows: list[tuple[str, str, float, float]] = []
    grouped = results_df.groupby(["config", "init_weight_profile"], as_index=False)
    for _, chunk in grouped:
        n = int(len(chunk))
        if n < 2:
            continue
        mean = float(chunk["best_total"].mean())
        se = float(chunk["best_total"].std(ddof=1) / np.sqrt(n))
        ci = ci_z * se
        config = str(chunk.iloc[0]["config"])
        profile = str(chunk.iloc[0]["init_weight_profile"])
        rows.append((config, profile, mean - ci, mean + ci))

    overlap_targets: set[tuple[str, str]] = set()
    for idx in range(len(rows)):
        c1, p1, low1, high1 = rows[idx]
        for jdx in range(idx + 1, len(rows)):
            c2, p2, low2, high2 = rows[jdx]
            overlap = max(low1, low2) <= min(high1, high2)
            if overlap:
                overlap_targets.add((c1, p1))
                overlap_targets.add((c2, p2))
    return overlap_targets


def train_one_run(
    cfg: Config,
    X: np.ndarray,
    Y: np.ndarray,
    mass: np.ndarray,
    charge: np.ndarray,
    v0: np.ndarray,
    energy0: np.ndarray,
    dt_total: float,
    magnetic_field: np.ndarray,
    epochs: int,
    lr: float,
    seed: int,
    init_scale: float,
    initial_weights: np.ndarray,
    initial_weights_name: str,
    target_scale: float,
    hidden_dim: int,
    hidden_layers: int,
    validation_fraction: float,
) -> tuple[dict[str, float | int | str], list[dict[str, float | int | str]]]:
    seed_sequence = np.random.SeedSequence(seed)
    init_seed_seq, split_seed_seq = seed_sequence.spawn(2)
    init_rng = np.random.default_rng(init_seed_seq)
    split_rng = np.random.default_rng(split_seed_seq)

    init_seed_value = int(init_seed_seq.generate_state(1, dtype=np.uint64)[0])
    split_seed_value = int(split_seed_seq.generate_state(1, dtype=np.uint64)[0])

    run_started_at = datetime.now()
    run_started_perf = time.perf_counter()
    model = MLPPredictor(
        in_dim=X.shape[1],
        hidden_dim=hidden_dim,
        hidden_layers=max(4, int(hidden_layers)),
        out_dim=Y.shape[1],
        rng=init_rng,
        init_scale=init_scale,
    )

    n_rows = int(X.shape[0])
    permutation = split_rng.permutation(n_rows)
    val_count = int(np.clip(round(validation_fraction * n_rows), 1, max(1, n_rows - 1)))
    validation_idx = permutation[:val_count]
    testing_idx = permutation[val_count:]
    if testing_idx.size == 0:
        testing_idx = validation_idx.copy()

    X_val = X[validation_idx]
    Y_val = Y[validation_idx]
    mass_val = mass[validation_idx]
    charge_val = charge[validation_idx]
    v0_val = v0[validation_idx]
    energy0_val = energy0[validation_idx]

    X_test = X[testing_idx]
    Y_test = Y[testing_idx]
    mass_test = mass[testing_idx]
    charge_test = charge[testing_idx]
    v0_test = v0[testing_idx]
    energy0_test = energy0[testing_idx]

    rmse_hist: list[float] = []
    mae_hist: list[float] = []
    phys_hist: list[float] = []
    total_hist: list[float] = []
    acc_hist: list[float] = []
    test_rmse_hist: list[float] = []
    test_mae_hist: list[float] = []
    test_phys_hist: list[float] = []
    test_total_hist: list[float] = []
    test_acc_hist: list[float] = []
    weights_hist: list[np.ndarray] = []

    weight_trace: list[dict[str, float | int | str]] = []
    initial_mix_weights = cfg.static_weights.copy() if cfg.static_weights is not None else initial_weights.copy()
    current_weights = project_nonnegative_simplex(initial_mix_weights)

    nn_controller: NNAdaptiveWeightController | None = None
    if cfg.mode == "nn_adaptive":
        nn_seed_seq = seed_sequence.spawn(1)[0]
        nn_controller = NNAdaptiveWeightController(rng=np.random.default_rng(nn_seed_seq))

    cfg_freq = getattr(cfg, "freq_rad_per_epoch", None)
    cfg_phase = float(getattr(cfg, "phase_offset", 0.0) or 0.0)
    cfg_mults = getattr(cfg, "static_multipliers", None)

    for epoch in range(epochs):
        if cfg.mode == "static":
            weights = project_nonnegative_simplex(cfg.static_weights.copy())
        else:
            base = cyclic_weights(
                cfg.schedule_name or "shifted_sine", epoch, epochs,
                freq_rad_per_epoch=cfg_freq, phase_offset=cfg_phase,
            )
            base = project_nonnegative_simplex(0.75 * base + 0.25 * current_weights)
            if nn_controller is not None:
                predicted, applied = nn_controller.update_and_propose(
                    weights_hist, (rmse_hist, mae_hist, phys_hist), total_hist
                )
                if applied and predicted is not None:
                    base = project_nonnegative_simplex(base + 0.35 * (predicted - base))
            elif cfg.adaptive:
                predicted, applied = adaptive_next_weights(weights_hist, total_hist, epoch)
                if applied and predicted is not None:
                    base = project_nonnegative_simplex(base + 0.35 * (predicted - base))
            weights = project_nonnegative_simplex(base)
        if cfg_mults is not None:
            weights = project_nonnegative_simplex(weights * np.asarray(cfg_mults, dtype=float))
        current_weights = weights.copy()

        pred_val = model.forward(X_val)
        rmse, mae, phys, total, grad_pred = compute_losses_and_gradient(
            pred_val,
            Y_val,
            weights,
            mass_val,
            charge_val,
            v0_val,
            energy0_val,
            dt_total,
            magnetic_field,
        )

        grad_weights, grad_biases = model.backward(grad_pred)
        model.apply_gradients(grad_weights, grad_biases, lr)

        pred_test = model.forward(X_test)
        test_rmse, test_mae, test_phys, test_total, _ = compute_losses_and_gradient(
            pred_test,
            Y_test,
            weights,
            mass_test,
            charge_test,
            v0_test,
            energy0_test,
            dt_total,
            magnetic_field,
        )

        rmse_hist.append(rmse)
        mae_hist.append(mae)
        phys_hist.append(phys)
        total_hist.append(total)
        test_rmse_hist.append(test_rmse)
        test_mae_hist.append(test_mae)
        test_phys_hist.append(test_phys)
        test_total_hist.append(test_total)
        fit_accuracy = 100.0 * np.exp(-rmse / max(5.0 * target_scale, EPS))
        fit_accuracy = float(np.clip(fit_accuracy, 0.0, 100.0))
        test_fit_accuracy = 100.0 * np.exp(-test_rmse / max(5.0 * target_scale, EPS))
        test_fit_accuracy = float(np.clip(test_fit_accuracy, 0.0, 100.0))
        acc_hist.append(fit_accuracy)
        test_acc_hist.append(test_fit_accuracy)
        weights_hist.append(weights.copy())

        if cfg.mode != "static":
            weight_trace.append(
                {
                    "config": cfg.name,
                    "epoch": epoch + 1,
                    "w_rmse": float(weights[0]),
                    "w_mae": float(weights[1]),
                    "w_physics": float(weights[2]),
                    "val_rmse": rmse,
                    "val_mae": mae,
                    "val_physics_loss": phys,
                    "val_total_loss": total,
                    "test_rmse": test_rmse,
                    "test_mae": test_mae,
                    "test_physics_loss": test_phys,
                    "test_total_loss": test_total,
                }
            )

    best_total_idx = int(np.argmin(total_hist))
    best_rmse_idx = int(np.argmin(rmse_hist))
    best_mae_idx = int(np.argmin(mae_hist))
    best_phys_idx = int(np.argmin(phys_hist))
    best_acc_idx = int(np.argmax(acc_hist))
    best_test_total_idx = int(np.argmin(test_total_hist))
    best_test_acc_idx = int(np.argmax(test_acc_hist))
    epoch_90_total = _epoch_reach_90pct_best_gap(total_hist)
    epoch_90_rmse = _epoch_reach_90pct_best_gap(rmse_hist)
    epoch_90_mae = _epoch_reach_90pct_best_gap(mae_hist)
    epoch_90_phys = _epoch_reach_90pct_best_gap(phys_hist)

    run_elapsed_sec = float(time.perf_counter() - run_started_perf)
    epoch_duration_est_sec = float(run_elapsed_sec / max(epochs, 1))

    def _time_at_epoch(epoch_one_based: int) -> tuple[float, str]:
        seconds = float(max(epoch_one_based, 1) * epoch_duration_est_sec)
        ts = (run_started_at + timedelta(seconds=seconds)).isoformat(timespec="seconds")
        return seconds, ts

    best_rmse_time_sec, best_rmse_time_iso = _time_at_epoch(best_rmse_idx + 1)
    best_mae_time_sec, best_mae_time_iso = _time_at_epoch(best_mae_idx + 1)
    best_phys_time_sec, best_phys_time_iso = _time_at_epoch(best_phys_idx + 1)
    best_total_time_sec, best_total_time_iso = _time_at_epoch(best_total_idx + 1)
    final_time_iso = (run_started_at + timedelta(seconds=run_elapsed_sec)).isoformat(timespec="seconds")

    final_weights = weights_hist[-1]
    avg_weights = np.mean(np.vstack(weights_hist), axis=0)
    best_total = total_hist[best_total_idx]

    row: dict[str, float | int | str] = {
        "config": cfg.name,
        "loss_family": cfg.loss_family,
        "mode": cfg.mode,
        "schedule": cfg.schedule_name or "none",
        "adaptive": int(cfg.adaptive),
        "adaptive_method": (
            "reversible_rnn" if cfg.mode == "nn_adaptive"
            else ("polynomial_lstsq" if cfg.adaptive else "none")
        ),
        "init_weight_profile": initial_weights_name,
        "init_weight_rmse": float(initial_weights[0]),
        "init_weight_mae": float(initial_weights[1]),
        "init_weight_physics": float(initial_weights[2]),
        "comparison_static_config": cfg.comparison_static_config,
        "variant_kind": cfg.variant_kind or cfg.mode,
        "freq_rad_per_epoch": float(cfg_freq) if cfg_freq is not None else float("nan"),
        "phase_offset_rad": cfg_phase,
        "static_mult_rmse": float(cfg_mults[0]) if cfg_mults is not None else float("nan"),
        "static_mult_mae": float(cfg_mults[1]) if cfg_mults is not None else float("nan"),
        "static_mult_physics": float(cfg_mults[2]) if cfg_mults is not None else float("nan"),
        "base_weight_rmse": float(cfg.static_weights[0]) if cfg.static_weights is not None else float("nan"),
        "base_weight_mae": float(cfg.static_weights[1]) if cfg.static_weights is not None else float("nan"),
        "base_weight_physics": float(cfg.static_weights[2]) if cfg.static_weights is not None else float("nan"),
        "seed": seed,
        "init_seed_stream": str(init_seed_value),
        "split_seed_stream": str(split_seed_value),
        "epochs": epochs,
        "lr": lr,
        "init_scale": init_scale,
        "hidden_dim": hidden_dim,
        "hidden_layers": int(max(4, int(hidden_layers))),
        "validation_fraction": float(validation_fraction),
        "testing_fraction": float(1.0 - validation_fraction),
        "validation_rows": int(X_val.shape[0]),
        "testing_rows": int(X_test.shape[0]),
        "run_started_at_iso": run_started_at.isoformat(timespec="seconds"),
        "run_finished_at_iso": final_time_iso,
        "run_elapsed_sec": run_elapsed_sec,
        "epoch_duration_est_sec": epoch_duration_est_sec,
        "time_final_sec_from_run_start": run_elapsed_sec,
        "time_final_iso": final_time_iso,
        "final_rmse": rmse_hist[-1],
        "final_mae": mae_hist[-1],
        "final_physics": phys_hist[-1],
        "final_total": total_hist[-1],
        "final_accuracy": acc_hist[-1],
        "final_test_rmse": test_rmse_hist[-1],
        "final_test_mae": test_mae_hist[-1],
        "final_test_physics": test_phys_hist[-1],
        "final_test_total": test_total_hist[-1],
        "final_test_accuracy": test_acc_hist[-1],
        "best_rmse": rmse_hist[best_rmse_idx],
        "best_mae": mae_hist[best_mae_idx],
        "best_physics": phys_hist[best_phys_idx],
        "best_accuracy": acc_hist[best_acc_idx],
        "best_test_total": test_total_hist[best_test_total_idx],
        "best_test_accuracy": test_acc_hist[best_test_acc_idx],
        "best_total": best_total,
        "time_best_total_sec_from_run_start": best_total_time_sec,
        "time_best_total_iso": best_total_time_iso,
        "time_best_rmse_sec_from_run_start": best_rmse_time_sec,
        "time_best_rmse_iso": best_rmse_time_iso,
        "time_best_mae_sec_from_run_start": best_mae_time_sec,
        "time_best_mae_iso": best_mae_time_iso,
        "time_best_physics_sec_from_run_start": best_phys_time_sec,
        "time_best_physics_iso": best_phys_time_iso,
        "epoch_best_total": best_total_idx + 1,
        "epoch_best_rmse": best_rmse_idx + 1,
        "epoch_best_mae": best_mae_idx + 1,
        "epoch_best_physics": best_phys_idx + 1,
        "epoch_best_accuracy": best_acc_idx + 1,
        "epoch_best_test_total": best_test_total_idx + 1,
        "epoch_best_test_accuracy": best_test_acc_idx + 1,
        "epoch_reach_90pct_best_gap_total": epoch_90_total,
        "epoch_reach_90pct_best_gap_rmse": epoch_90_rmse,
        "epoch_reach_90pct_best_gap_mae": epoch_90_mae,
        "epoch_reach_90pct_best_gap_physics": epoch_90_phys,
        "w_rmse_final": float(final_weights[0]),
        "w_mae_final": float(final_weights[1]),
        "w_physics_final": float(final_weights[2]),
        "w_rmse_avg": float(avg_weights[0]),
        "w_mae_avg": float(avg_weights[1]),
        "w_physics_avg": float(avg_weights[2]),
    }
    return row, weight_trace


def run_pipeline(args: argparse.Namespace) -> dict[str, str]:
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    requested_instance_id = str(args.instance_id).strip()
    if not requested_instance_id or requested_instance_id.lower() == "auto":
        instance_id = f"pid{os.getpid()}_{int(time.time() * 1000)}"
    else:
        filtered = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in requested_instance_id)
        instance_id = filtered[:64] if filtered else f"pid{os.getpid()}"

    # Enforce a minimum epoch count per run (default 100, overridable via --min-epochs).
    epochs_used = max(max(1, int(args.min_epochs)), int(args.epochs))
    workers = max(1, int(args.workers))
    hidden_layers_used = max(4, int(args.hidden_layers))
    validation_fraction_used = float(np.clip(args.validation_fraction, 0.01, 0.99))
    min_runs = int(args.runs_per_config)
    extra_runs = int(args.extra_runs_if_overlap)
    max_runs_per_group = min_runs + extra_runs

    B = np.array([args.bx, args.by, args.bz], dtype=float)
    dt_total = float(args.steps * args.dt)

    live_results_csv = out_dir / "experiment_results_live.csv"
    group_status_csv = out_dir / "group_status_live.csv"
    progress_csv = out_dir / "progress_log.csv"
    progress_plot_png = out_dir / "progress_live.png"
    weight_history_live_csv = out_dir / "weight_history_live.csv"

    instance_live_results_csv = out_dir / f"experiment_results_live__{instance_id}.csv"
    instance_group_status_csv = out_dir / f"group_status_live__{instance_id}.csv"
    instance_progress_csv = out_dir / f"progress_log__{instance_id}.csv"
    instance_progress_plot_png = out_dir / f"progress_live__{instance_id}.png"
    instance_weight_history_live_csv = out_dir / f"weight_history_live__{instance_id}.csv"
    resume_state_json = out_dir / f"resume_state__{instance_id}.json"

    prior_metadata: dict[str, object] = {}
    prior_metadata_path = out_dir / "run_metadata.json"
    if args.resume and prior_metadata_path.exists():
        try:
            prior_metadata = json.loads(prior_metadata_path.read_text())
        except Exception:
            prior_metadata = {}

    external_particle_csv = Path(args.particle_csv).expanduser().resolve() if args.particle_csv else None
    if int(args.sim_seed) >= 0:
        sim_seed_used = int(args.sim_seed)
    elif args.resume and "sim_seed_effective" in prior_metadata:
        sim_seed_used = int(prior_metadata["sim_seed_effective"])
    else:
        sim_seed_used = int(np.random.SeedSequence().entropy)

    if int(args.train_seed) >= 0:
        train_seed_used = int(args.train_seed)
    elif args.resume and "train_seed_effective" in prior_metadata:
        train_seed_used = int(prior_metadata["train_seed_effective"])
    else:
        train_seed_used = int(np.random.SeedSequence().entropy)

    particle_df: pd.DataFrame | None = None
    if external_particle_csv is not None:
        particle_df = _read_particle_csv_with_mode(
            csv_path=external_particle_csv,
            mode=args.particle_csv_mode,
            wait_timeout_sec=args.particle_csv_wait_sec,
            stable_checks=args.particle_csv_stable_checks,
        )

    sim, sim_source = _prepare_sim_data(
        particle_df=particle_df,
        n_particles=args.particles,
        steps=args.steps,
        dt=args.dt,
        magnetic_field=B,
        sim_seed=sim_seed_used,
    )
    current_resume_fingerprint = _build_resume_fingerprint(
        args=args,
        epochs_used=epochs_used,
        hidden_layers_used=hidden_layers_used,
        validation_fraction_used=validation_fraction_used,
        sim_source=sim_source,
        external_particle_csv=external_particle_csv,
        sim_seed_used=sim_seed_used,
        train_seed_used=train_seed_used,
    )

    if args.resume and live_results_csv.exists():
        prior_resume_fingerprint = _load_prior_resume_fingerprint(
            out_dir=out_dir,
            live_results_csv=live_results_csv,
            resume_state_json=resume_state_json,
        )
        if prior_resume_fingerprint is not None:
            mismatches = _compare_resume_fingerprints(
                current_fp=current_resume_fingerprint,
                prior_fp=prior_resume_fingerprint,
            )
            if mismatches:
                mismatch_lines = [
                    f"- {key}: current={current_val} prior={prior_val}"
                    for key, current_val, prior_val in mismatches
                ]
                detail = "\n".join(mismatch_lines)
                raise ValueError(
                    "Resume fingerprint mismatch detected. Use the same core settings "
                    "for this output directory or start a new output directory.\n"
                    f"Output directory: {out_dir}\n"
                    f"Mismatches:\n{detail}"
                )
        else:
            print("[resume] warning: no prior fingerprint found; continuing without strict compatibility check")

    particle_csv = out_dir / "particle_data.csv"
    save_particle_csv(sim, particle_csv)

    X, Y, aux = build_dataset(sim)
    target_scale = float(aux["target_scale"][0])
    custom_configs_json = str(getattr(args, "custom_configs_json", "") or "").strip()
    if custom_configs_json:
        configs = load_custom_configs(Path(custom_configs_json).expanduser().resolve())
    else:
        configs = make_configs(
            include_binary_ternary_cyclic=bool(args.include_binary_ternary_cyclic),
            include_binary_ternary_adaptive=bool(args.include_binary_ternary_adaptive),
            include_binary_ternary_nn_adaptive=bool(args.include_binary_ternary_nn_adaptive),
        )
    only_configs_pattern = str(getattr(args, "only_configs", "") or "").strip()
    if only_configs_pattern:
        import re as _re

        matcher = _re.compile(only_configs_pattern)
        configs = [cfg for cfg in configs if matcher.search(cfg.name)]
        if not configs:
            raise ValueError(f"--only-configs pattern matched no configs: {only_configs_pattern}")
    init_weight_profiles = make_initial_weight_profiles()

    results: list[dict[str, float | int | str]] = []
    weight_history_all: list[dict[str, float | int | str]] = []
    progress_rows: list[dict[str, float | int | str]] = []

    base_seed = train_seed_used
    run_counter = 0
    pipeline_start = time.perf_counter()

    # Lightweight micro-benchmark used for ETA and initial runtime estimate.
    benchmark_start = time.perf_counter()
    _ = train_one_run(
        cfg=configs[0],
        X=X,
        Y=Y,
        mass=aux["mass"],
        charge=aux["charge"],
        v0=aux["v0"],
        energy0=aux["energy0"],
        dt_total=dt_total,
        magnetic_field=B,
        epochs=max(8, min(24, epochs_used)),
        lr=args.lr,
        seed=base_seed,
        init_scale=args.init_scale,
        initial_weights=next(iter(init_weight_profiles.values())).copy(),
        initial_weights_name=next(iter(init_weight_profiles.keys())),
        target_scale=target_scale,
        hidden_dim=args.hidden_dim,
        hidden_layers=hidden_layers_used,
        validation_fraction=validation_fraction_used,
    )
    benchmark_elapsed = time.perf_counter() - benchmark_start
    benchmark_epochs = float(max(8, min(24, epochs_used)))

    run_index_tracker: dict[tuple[str, str], int] = {}
    resumed_runs_loaded = 0

    if args.resume and instance_live_results_csv.exists():
        try:
            prior_results_df = pd.read_csv(instance_live_results_csv)
            if not prior_results_df.empty:
                results = prior_results_df.to_dict(orient="records")
                resumed_runs_loaded = len(results)

                grouped_resume = prior_results_df.groupby(["config", "init_weight_profile"], as_index=False)
                for _, chunk in grouped_resume:
                    config_name = str(chunk.iloc[0]["config"])
                    profile_name = str(chunk.iloc[0]["init_weight_profile"])
                    max_run_idx = int(pd.to_numeric(chunk["run_idx"], errors="coerce").fillna(0).max())
                    run_index_tracker[(config_name, profile_name)] = max_run_idx

                if "seed" in prior_results_df.columns:
                    seed_offsets = pd.to_numeric(prior_results_df["seed"], errors="coerce") - float(base_seed)
                    finite_offsets = seed_offsets[np.isfinite(seed_offsets)]
                    if finite_offsets.size > 0:
                        run_counter = int(max(float(finite_offsets.max()) + 1.0, float(resumed_runs_loaded)))
                    else:
                        run_counter = resumed_runs_loaded
                else:
                    run_counter = resumed_runs_loaded
                print(f"[resume] loaded {resumed_runs_loaded} completed runs from {instance_live_results_csv}")
        except Exception as exc:
            print(f"[resume] warning: failed to load live results from {instance_live_results_csv}: {exc}")

    if args.resume and instance_weight_history_live_csv.exists() and not bool(getattr(args, "skip_weight_history", False)):
        try:
            prior_weight_df = pd.read_csv(instance_weight_history_live_csv)
            if not prior_weight_df.empty:
                weight_history_all = prior_weight_df.to_dict(orient="records")
                print(f"[resume] loaded {len(weight_history_all)} weight-history rows from {instance_weight_history_live_csv}")
        except Exception as exc:
            print(f"[resume] warning: failed to load live weight history from {instance_weight_history_live_csv}: {exc}")

    if args.resume and instance_progress_csv.exists():
        try:
            prior_progress_df = pd.read_csv(instance_progress_csv)
            if not prior_progress_df.empty:
                progress_rows = prior_progress_df.to_dict(orient="records")
                print(f"[resume] loaded {len(progress_rows)} progress rows from {instance_progress_csv}")
        except Exception as exc:
            print(f"[resume] warning: failed to load progress log from {instance_progress_csv}: {exc}")

    planned_initial = len(configs) * len(init_weight_profiles) * min_runs
    planned_max_total = len(configs) * len(init_weight_profiles) * max_runs_per_group
    shared_merge_every = max(1, int(getattr(args, "shared_merge_every", 1)))
    persist_count = 0
    last_merged_results_len = len(results)
    last_merged_weight_len = len(weight_history_all)

    def _persist_live_state(tag: str) -> None:
        nonlocal persist_count, last_merged_results_len, last_merged_weight_len
        persist_count += 1
        force_merge = (tag == "final") or tag.endswith("_done")
        should_merge_shared = force_merge or (persist_count % shared_merge_every == 0)

        status_df_local = pd.DataFrame()
        if results:
            results_df_local = pd.DataFrame(results)
            _write_csv_atomic(instance_live_results_csv, results_df_local)
            if should_merge_shared:
                delta_results_df = results_df_local.iloc[last_merged_results_len:].copy()
                if not delta_results_df.empty:
                    _merge_write_csv_with_lock(
                        csv_path=live_results_csv,
                        new_df=delta_results_df,
                        dedupe_cols=["run_uid"],
                        lock_timeout_sec=180.0,
                    )
                last_merged_results_len = len(results_df_local)
            status_df_local = _build_group_status(
                results_df_local,
                min_runs=min_runs,
                se_target=args.se_target,
                max_runs_per_group=max_runs_per_group,
                stability_window=args.stability_window,
                se_slope_target=args.se_slope_target,
            )
            if not status_df_local.empty:
                status_df_local = status_df_local.copy()
                status_df_local["instance_id"] = instance_id
                _write_csv_atomic(instance_group_status_csv, status_df_local)
                if should_merge_shared:
                    _merge_write_csv_with_lock(
                        csv_path=group_status_csv,
                        new_df=status_df_local,
                        dedupe_cols=["instance_id", "config", "init_weight_profile"],
                        lock_timeout_sec=180.0,
                    )

        if bool(getattr(args, "skip_weight_history", False)):
            # Leave any existing weight-history artifacts untouched.
            pass
        elif weight_history_all:
            weight_df_local = pd.DataFrame(weight_history_all)
            _write_csv_atomic(instance_weight_history_live_csv, weight_df_local)
            if should_merge_shared and (not bool(getattr(args, "skip_shared_weight_history", False))):
                delta_weight_df = weight_df_local.iloc[last_merged_weight_len:].copy()
                if not delta_weight_df.empty:
                    _merge_write_csv_with_lock(
                        csv_path=weight_history_live_csv,
                        new_df=delta_weight_df,
                        dedupe_cols=["trace_uid"],
                        lock_timeout_sec=180.0,
                    )
                last_merged_weight_len = len(weight_df_local)
        else:
            empty_weight_df = pd.DataFrame(
                columns=[
                    "config",
                    "run_idx",
                    "epoch",
                    "w_rmse",
                    "w_mae",
                    "w_physics",
                    "val_rmse",
                    "val_mae",
                    "val_physics_loss",
                    "val_total_loss",
                    "test_rmse",
                    "test_mae",
                    "test_physics_loss",
                    "test_total_loss",
                    "seed",
                    "init_weight_profile",
                    "trial_phase",
                    "instance_id",
                    "run_uid",
                    "trace_uid",
                ]
            )
            _write_csv_atomic(instance_weight_history_live_csv, empty_weight_df)

        state = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "tag": tag,
            "instance_id": instance_id,
            "completed_runs": len(results),
            "run_counter": int(run_counter),
            "groups_with_runs": int(len(run_index_tracker)),
            "resume_fingerprint": current_resume_fingerprint,
            "run_index_tracker": [
                {
                    "config": cfg_name,
                    "init_weight_profile": profile_name,
                    "runs_done": int(count),
                }
                for (cfg_name, profile_name), count in sorted(run_index_tracker.items())
            ],
        }
        resume_state_json.write_text(json.dumps(state, indent=2))

    # Periodically snapshot run progress, section completion state, and ETA.
    def _write_progress_plot(progress_df: pd.DataFrame) -> None:
        if progress_df.empty:
            return

        x = np.arange(len(progress_df), dtype=float)
        completed = progress_df["completed_runs"].to_numpy(dtype=float)
        planned_initial_arr = progress_df["planned_initial_runs"].to_numpy(dtype=float)
        planned_max_arr = progress_df["planned_max_runs"].to_numpy(dtype=float)
        done_sections_arr = progress_df["done_sections"].to_numpy(dtype=float)
        total_sections_arr = progress_df["total_sections"].to_numpy(dtype=float)
        eta_initial_hr = progress_df["eta_to_initial_sec"].to_numpy(dtype=float) / 3600.0
        eta_max_hr = progress_df["eta_to_max_sec"].to_numpy(dtype=float) / 3600.0

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), dpi=140)

        ax1.plot(x, completed, label="Completed Runs", linewidth=2.2)
        ax1.plot(x, planned_initial_arr, label="Planned Initial Runs", linestyle="--", linewidth=1.4)
        ax1.plot(x, planned_max_arr, label="Planned Max Runs", linestyle=":", linewidth=1.4)
        ax1.set_ylabel("Runs")
        ax1.grid(alpha=0.25)
        ax1.legend(loc="best", fontsize=9)

        ax1b = ax1.twinx()
        ax1b.plot(x, done_sections_arr, color="tab:green", label="Done Sections", linewidth=1.8)
        ax1b.plot(x, total_sections_arr, color="tab:olive", linestyle="--", label="Total Sections", linewidth=1.2)
        ax1b.set_ylabel("Sections")

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1b.get_legend_handles_labels()
        ax1b.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

        ax2.plot(x, eta_initial_hr, label="ETA to Initial (hours)", linewidth=2.0)
        ax2.plot(x, eta_max_hr, label="ETA to Max (hours)", linewidth=2.0)
        ax2.set_xlabel("Progress Update Index")
        ax2.set_ylabel("ETA (hours)")
        ax2.grid(alpha=0.25)
        ax2.legend(loc="best", fontsize=9)

        latest = progress_df.iloc[-1]
        fig.suptitle(
            f"Live Progress | runs={int(latest['completed_runs'])} "
            f"sections={int(latest['done_sections'])}/{int(latest['total_sections'])}",
            fontsize=11,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(instance_progress_plot_png)
        plt.close(fig)

    def _log_progress(tag: str) -> None:
        completed = len(results)
        elapsed = time.perf_counter() - pipeline_start
        if completed > 0:
            sec_per_run = elapsed / completed
            eta_initial = sec_per_run * max(planned_initial - min(completed, planned_initial), 0)
            eta_max = sec_per_run * max(planned_max_total - completed, 0)
        else:
            eta_initial = 0.0
            eta_max = 0.0

        if results:
            results_df_local = pd.DataFrame(results)
            status_df_local = _build_group_status(
                results_df_local,
                min_runs=min_runs,
                se_target=args.se_target,
                max_runs_per_group=max_runs_per_group,
                stability_window=args.stability_window,
                se_slope_target=args.se_slope_target,
            )
            if len(status_df_local):
                se_vals = status_df_local["best_total_se"].to_numpy(dtype=float)
                finite_se = se_vals[np.isfinite(se_vals)]
                mean_se = float(np.mean(finite_se)) if finite_se.size > 0 else float("nan")
            else:
                mean_se = float("nan")
            done_sections = int(status_df_local["section_done"].sum()) if len(status_df_local) else 0
            total_sections = int(len(status_df_local))
        else:
            mean_se = float("nan")
            done_sections = 0
            total_sections = len(configs) * len(init_weight_profiles)

        progress_row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "tag": tag,
            "instance_id": instance_id,
            "completed_runs": completed,
            "planned_initial_runs": planned_initial,
            "planned_max_runs": planned_max_total,
            "done_sections": done_sections,
            "total_sections": total_sections,
            "mean_best_total_se": mean_se,
            "elapsed_sec": elapsed,
            "eta_to_initial_sec": eta_initial,
            "eta_to_initial_hms": _format_seconds(eta_initial),
            "eta_to_max_sec": eta_max,
            "eta_to_max_hms": _format_seconds(eta_max),
        }
        progress_row["progress_uid"] = (
            f"{instance_id}|{progress_row['timestamp']}|{tag}|"
            f"{int(progress_row['completed_runs'])}|{len(progress_rows)+1}"
        )
        progress_rows.append(progress_row)
        progress_df = pd.DataFrame(progress_rows)
        _write_csv_atomic(instance_progress_csv, progress_df)
        _merge_write_csv_with_lock(
            csv_path=progress_csv,
            new_df=pd.DataFrame([progress_row]),
            dedupe_cols=["progress_uid"],
            lock_timeout_sec=180.0,
        )
        _write_progress_plot(progress_df)
        _persist_live_state(tag)
        print(
            f"[{tag}] runs={completed} sections_done={done_sections}/{total_sections} "
            f"mean_se={mean_se:.6f} eta_initial={_format_seconds(eta_initial)} eta_max={_format_seconds(eta_max)}"
        )

    # Execute trial rounds in parallel across workers. The parent process is the
    # single writer for shared CSV artifacts, so live documents stay consistent.
    def execute_trials_parallel(target_groups: list[tuple[Config, str, np.ndarray]], n_trials: int, trial_phase: str, se_stop: bool = False) -> None:
        nonlocal run_counter
        for trial_round in range(n_trials):
            round_jobs: list[tuple[Config, str, np.ndarray, int, int]] = []
            for cfg_item, profile_name, profile_weights in target_groups:
                key = (cfg_item.name, profile_name)
                current_runs = run_index_tracker.get(key, 0)
                if trial_phase == "initial" and current_runs >= min_runs:
                    continue
                # For post-initial rounds, stop launching jobs for a section once
                # it has enough runs and meets the SE threshold (or max runs cap).
                if se_stop and current_runs >= min_runs and results:
                    partial = pd.DataFrame(results)
                    status = _build_group_status(
                        partial,
                        min_runs=min_runs,
                        se_target=args.se_target,
                        max_runs_per_group=max_runs_per_group,
                        stability_window=args.stability_window,
                        se_slope_target=args.se_slope_target,
                    )
                    hit = status[(status["config"] == cfg_item.name) & (status["init_weight_profile"] == profile_name)]
                    if not hit.empty and int(hit.iloc[0]["section_done"]) == 1:
                        continue
                if current_runs >= max_runs_per_group:
                    continue

                run_idx_value = current_runs + 1
                seed = base_seed + run_counter
                run_counter += 1
                round_jobs.append((cfg_item, profile_name, profile_weights.copy(), run_idx_value, seed))

            if not round_jobs:
                _log_progress(f"{trial_phase}_round_{trial_round + 1}_no_jobs")
                break

            with ProcessPoolExecutor(max_workers=workers) as executor:
                future_map = {}
                for cfg_item, profile_name, profile_weights, run_idx_value, seed in round_jobs:
                    fut = executor.submit(
                        train_one_run,
                        cfg_item,
                        X,
                        Y,
                        aux["mass"],
                        aux["charge"],
                        aux["v0"],
                        aux["energy0"],
                        dt_total,
                        B,
                        epochs_used,
                        args.lr,
                        seed,
                        args.init_scale,
                        profile_weights,
                        profile_name,
                        target_scale,
                        args.hidden_dim,
                        hidden_layers_used,
                        validation_fraction_used,
                    )
                    future_map[fut] = (cfg_item, profile_name, run_idx_value, seed)

                for done_idx, fut in enumerate(as_completed(future_map), start=1):
                    cfg_item, profile_name, run_idx_value, seed = future_map[fut]
                    row, trace = fut.result()
                    row["run_idx"] = run_idx_value
                    row["trial_phase"] = trial_phase
                    row["particles"] = args.particles
                    row["steps"] = args.steps
                    row["dt"] = args.dt
                    row["B_x"] = args.bx
                    row["B_y"] = args.by
                    row["B_z"] = args.bz
                    row["instance_id"] = instance_id
                    row["run_uid"] = (
                        f"{instance_id}|{cfg_item.name}|{profile_name}|{trial_phase}|"
                        f"run{run_idx_value}|seed{seed}|{row.get('run_started_at_iso', '')}"
                    )
                    row["workers"] = workers
                    row["progress_every"] = int(args.progress_every)
                    row["checkpoint_every"] = int(args.checkpoint_every)
                    row["shared_merge_every"] = int(args.shared_merge_every)
                    row["ci_level"] = float(args.ci_level)
                    row["ci_z"] = float(args.ci_z)
                    row["se_target"] = float(args.se_target)
                    row["stability_window"] = int(args.stability_window)
                    row["se_slope_target"] = float(args.se_slope_target)
                    row["significance_alpha"] = float(args.significance_alpha)
                    row["significance_permutations"] = int(args.significance_permutations)
                    row["particle_csv_mode"] = str(args.particle_csv_mode)
                    row["particle_source_mode"] = str(sim_source)
                    row["particle_source_external_csv"] = str(external_particle_csv) if external_particle_csv is not None else ""
                    row["sim_seed_effective"] = int(sim_seed_used)
                    row["train_seed_effective"] = int(train_seed_used)
                    results.append(row)

                    if not bool(getattr(args, "skip_weight_history", False)):
                        for item in trace:
                            item["run_idx"] = run_idx_value
                            item["seed"] = seed
                            item["init_weight_profile"] = profile_name
                            item["trial_phase"] = trial_phase
                            item["instance_id"] = instance_id
                            item["run_uid"] = row["run_uid"]
                            item["trace_uid"] = f"{row['run_uid']}|epoch{int(item.get('epoch', 0))}"
                            weight_history_all.append(item)

                    run_index_tracker[(cfg_item.name, profile_name)] = max(
                        run_index_tracker.get((cfg_item.name, profile_name), 0),
                        run_idx_value,
                    )

                    if len(results) % max(1, int(args.checkpoint_every)) == 0:
                        _persist_live_state(f"{trial_phase}_checkpoint")

                    if done_idx % max(1, args.progress_every) == 0:
                        _log_progress(f"{trial_phase}_round_{trial_round + 1}")

            _log_progress(f"{trial_phase}_round_{trial_round + 1}_done")

    all_groups: list[tuple[Config, str, np.ndarray]] = []
    for cfg in configs:
        for profile_name, profile_weights in init_weight_profiles.items():
            all_groups.append((cfg, profile_name, project_nonnegative_simplex(profile_weights.copy())))

    execute_trials_parallel(all_groups, min_runs, trial_phase="initial", se_stop=False)

    initial_results_df = pd.DataFrame(results)
    overlap_targets = select_overlap_groups_for_extra_trials(initial_results_df, ci_z=args.ci_z)

    overlap_groups: list[tuple[Config, str, np.ndarray]] = []
    if extra_runs > 0:
        for cfg in configs:
            for profile_name, profile_weights in init_weight_profiles.items():
                if (cfg.name, profile_name) in overlap_targets:
                    overlap_groups.append((cfg, profile_name, project_nonnegative_simplex(profile_weights.copy())))
        execute_trials_parallel(overlap_groups, extra_runs, trial_phase="ci_overlap_extra", se_stop=True)

    results_df = pd.DataFrame(results)
    instance_results_csv = out_dir / f"experiment_results__{instance_id}.csv"
    _write_csv_atomic(instance_results_csv, results_df)

    results_csv = out_dir / "experiment_results.csv"
    _merge_write_csv_with_lock(
        csv_path=results_csv,
        new_df=results_df,
        dedupe_cols=["run_uid"],
        lock_timeout_sec=300.0,
    )
    if results_csv.exists():
        results_all_df = pd.read_csv(results_csv)
    else:
        results_all_df = results_df.copy()

    requested_metrics_csv = out_dir / "best_final_metrics_with_parameters.csv"
    requested_columns = [
        "run_uid",
        "instance_id",
        "config",
        "loss_family",
        "mode",
        "schedule",
        "adaptive",
        "init_weight_profile",
        "run_idx",
        "trial_phase",
        "seed",
        "run_started_at_iso",
        "run_finished_at_iso",
        "run_elapsed_sec",
        "epoch_duration_est_sec",
        "final_rmse",
        "final_mae",
        "final_physics",
        "best_rmse",
        "best_mae",
        "best_physics",
        "time_final_sec_from_run_start",
        "time_final_iso",
        "time_best_rmse_sec_from_run_start",
        "time_best_rmse_iso",
        "time_best_mae_sec_from_run_start",
        "time_best_mae_iso",
        "time_best_physics_sec_from_run_start",
        "time_best_physics_iso",
        "epoch_best_rmse",
        "epoch_best_mae",
        "epoch_best_physics",
        "epoch_reach_90pct_best_gap_rmse",
        "epoch_reach_90pct_best_gap_mae",
        "epoch_reach_90pct_best_gap_physics",
        "particles",
        "steps",
        "dt",
        "B_x",
        "B_y",
        "B_z",
        "epochs",
        "lr",
        "init_scale",
        "hidden_dim",
        "hidden_layers",
        "validation_fraction",
        "testing_fraction",
        "validation_rows",
        "testing_rows",
        "init_weight_rmse",
        "init_weight_mae",
        "init_weight_physics",
        "workers",
        "progress_every",
        "checkpoint_every",
        "ci_level",
        "ci_z",
        "se_target",
        "stability_window",
        "se_slope_target",
        "significance_alpha",
        "significance_permutations",
        "particle_csv_mode",
        "particle_source_mode",
        "particle_source_external_csv",
        "sim_seed_effective",
        "train_seed_effective",
    ]
    for col in requested_columns:
        if col not in results_df.columns:
            results_df[col] = np.nan
    _merge_write_csv_with_lock(
        csv_path=requested_metrics_csv,
        new_df=results_df[requested_columns].copy(),
        dedupe_cols=["run_uid"],
        lock_timeout_sec=180.0,
    )

    significance_summary_df, significance_pairwise_df, significance_overall_df = build_loss_method_significance(
        results_df=results_all_df,
        alpha=float(args.significance_alpha),
        permutations=int(args.significance_permutations),
    )
    significance_summary_csv = out_dir / "loss_family_summary.csv"
    significance_pairwise_csv = out_dir / "loss_family_pairwise_significance.csv"
    significance_overall_csv = out_dir / "loss_family_overall_significance.csv"
    _overwrite_csv_with_lock(significance_summary_csv, significance_summary_df, lock_timeout_sec=300.0)
    _overwrite_csv_with_lock(significance_pairwise_csv, significance_pairwise_df, lock_timeout_sec=300.0)
    _overwrite_csv_with_lock(significance_overall_csv, significance_overall_df, lock_timeout_sec=300.0)

    summary_df = (
        results_all_df.groupby(["config", "comparison_static_config", "variant_kind", "loss_family", "mode", "schedule", "adaptive", "init_weight_profile", "init_weight_rmse", "init_weight_mae", "init_weight_physics"], as_index=False)
        .agg(
            runs=("run_idx", "count"),
            final_total_mean=("final_total", "mean"),
            best_total_mean=("best_total", "mean"),
            final_rmse_mean=("final_rmse", "mean"),
            final_mae_mean=("final_mae", "mean"),
            final_physics_mean=("final_physics", "mean"),
            final_accuracy_mean=("final_accuracy", "mean"),
            final_test_total_mean=("final_test_total", "mean"),
            final_test_accuracy_mean=("final_test_accuracy", "mean"),
            best_rmse_mean=("best_rmse", "mean"),
            best_mae_mean=("best_mae", "mean"),
            best_physics_mean=("best_physics", "mean"),
            best_accuracy_mean=("best_accuracy", "mean"),
            best_test_total_mean=("best_test_total", "mean"),
            best_test_accuracy_mean=("best_test_accuracy", "mean"),
            epoch_best_total_mean=("epoch_best_total", "mean"),
            epoch_best_rmse_mean=("epoch_best_rmse", "mean"),
            epoch_best_mae_mean=("epoch_best_mae", "mean"),
            epoch_best_physics_mean=("epoch_best_physics", "mean"),
            epoch_90pct_total_mean=("epoch_reach_90pct_best_gap_total", "mean"),
            epoch_90pct_rmse_mean=("epoch_reach_90pct_best_gap_rmse", "mean"),
            epoch_90pct_mae_mean=("epoch_reach_90pct_best_gap_mae", "mean"),
            epoch_90pct_physics_mean=("epoch_reach_90pct_best_gap_physics", "mean"),
            best_total_se=("best_total", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0),
            final_rmse_se=("final_rmse", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0),
            final_mae_se=("final_mae", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0),
            final_physics_se=("final_physics", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0),
            final_accuracy_se=("final_accuracy", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0),
            final_test_total_se=("final_test_total", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0),
            final_test_accuracy_se=("final_test_accuracy", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0),
            w_rmse_avg_mean=("w_rmse_avg", "mean"),
            w_mae_avg_mean=("w_mae_avg", "mean"),
            w_physics_avg_mean=("w_physics_avg", "mean"),
        )
        .sort_values(["mode", "config", "init_weight_profile"])
    )
    summary_csv = out_dir / "experiment_summary.csv"
    _overwrite_csv_with_lock(summary_csv, summary_df, lock_timeout_sec=300.0)

    weight_history_csv = out_dir / "weight_history_sample.csv"
    instance_weight_history_csv = out_dir / f"weight_history_sample__{instance_id}.csv"
    if weight_history_all:
        weight_history_df = pd.DataFrame(weight_history_all)
        _write_csv_atomic(instance_weight_history_csv, weight_history_df)
        _merge_write_csv_with_lock(
            csv_path=weight_history_csv,
            new_df=weight_history_df,
            dedupe_cols=["trace_uid"],
            lock_timeout_sec=300.0,
        )
    else:
        empty_weight_history_df = pd.DataFrame(columns=["config", "run_idx", "epoch", "w_rmse", "w_mae", "w_physics", "val_rmse", "val_mae", "val_physics_loss", "val_total_loss", "test_rmse", "test_mae", "test_physics_loss", "test_total_loss", "instance_id", "run_uid", "trace_uid"])
        _write_csv_atomic(instance_weight_history_csv, empty_weight_history_df)

    group_status_final = _build_group_status(
        results_all_df,
        min_runs=min_runs,
        se_target=args.se_target,
        max_runs_per_group=max_runs_per_group,
        stability_window=args.stability_window,
        se_slope_target=args.se_slope_target,
    )
    group_status_final_csv = out_dir / "group_status_final.csv"
    _overwrite_csv_with_lock(group_status_final_csv, group_status_final, lock_timeout_sec=300.0)

    _persist_live_state("final")

    elapsed_total = time.perf_counter() - pipeline_start
    metadata = {
        "instance_id": instance_id,
        "output_dir": str(out_dir),
        "particle_csv": str(particle_csv),
        "particle_source_mode": sim_source,
        "particle_source_external_csv": str(external_particle_csv) if external_particle_csv is not None else "",
        "particle_csv_read_mode": str(args.particle_csv_mode),
        "instance_results_csv": str(instance_results_csv),
        "instance_results_live_csv": str(instance_live_results_csv),
        "instance_group_status_live_csv": str(instance_group_status_csv),
        "instance_progress_log_csv": str(instance_progress_csv),
        "instance_progress_plot_png": str(instance_progress_plot_png),
        "instance_weight_history_live_csv": str(instance_weight_history_live_csv),
        "instance_weight_history_csv": str(instance_weight_history_csv),
        "results_csv": str(results_csv),
        "best_final_metrics_with_parameters_csv": str(requested_metrics_csv),
        "summary_csv": str(summary_csv),
        "weight_history_csv": str(weight_history_csv),
        "weight_history_live_csv": str(weight_history_live_csv),
        "loss_family_summary_csv": str(significance_summary_csv),
        "loss_family_pairwise_significance_csv": str(significance_pairwise_csv),
        "loss_family_overall_significance_csv": str(significance_overall_csv),
        "group_status_live_csv": str(group_status_csv),
        "group_status_final_csv": str(group_status_final_csv),
        "progress_log_csv": str(progress_csv),
        "progress_plot_png": str(instance_progress_plot_png),
        "resume_state_json": str(resume_state_json),
        "resume_fingerprint": current_resume_fingerprint,
        "configs": len(configs),
        "init_weight_profiles": len(init_weight_profiles),
        "groups": len(all_groups),
        "workers": workers,
        "resume_enabled": int(bool(args.resume)),
        "resume_loaded_runs": int(resumed_runs_loaded),
        "checkpoint_every": int(args.checkpoint_every),
        "shared_merge_every": int(args.shared_merge_every),
        "hidden_dim": int(args.hidden_dim),
        "hidden_layers": int(hidden_layers_used),
        "validation_fraction": float(validation_fraction_used),
        "testing_fraction": float(1.0 - validation_fraction_used),
        "include_binary_ternary_cyclic": int(bool(args.include_binary_ternary_cyclic)),
        "include_binary_ternary_adaptive": int(bool(args.include_binary_ternary_adaptive)),
        "include_binary_ternary_nn_adaptive": int(bool(args.include_binary_ternary_nn_adaptive)),
        "sim_seed_effective": int(sim_seed_used),
        "train_seed_effective": int(train_seed_used),
        "epochs_used": epochs_used,
        "runs_per_config": args.runs_per_config,
        "extra_runs_if_overlap": args.extra_runs_if_overlap,
        "overlap_groups": len(overlap_groups),
        "initial_total_runs": len(all_groups) * args.runs_per_config,
        "extra_total_runs": len(overlap_groups) * args.extra_runs_if_overlap,
        "instance_total_runs": len(results_df),
        "total_runs": len(results_all_df),
        "ci_level": args.ci_level,
        "ci_z": args.ci_z,
        "se_target": args.se_target,
        "stability_window": int(args.stability_window),
        "se_slope_target": float(args.se_slope_target),
        "significance_alpha": float(args.significance_alpha),
        "significance_permutations": int(args.significance_permutations),
        "elapsed_total_sec": elapsed_total,
        "elapsed_total_hms": _format_seconds(elapsed_total),
        "benchmark_seconds_for_sample_run": benchmark_elapsed,
        "benchmark_epochs": benchmark_epochs,
        "estimated_initial_hours": (benchmark_elapsed / benchmark_epochs) * epochs_used * (len(all_groups) * args.runs_per_config) / 3600.0,
    }
    metadata_path = out_dir / "run_metadata.json"
    instance_metadata_path = out_dir / f"run_metadata__{instance_id}.json"
    metadata["instance_metadata_json"] = str(instance_metadata_path)
    _write_json_atomic(instance_metadata_path, metadata)
    _write_json_with_lock(metadata_path, metadata, lock_timeout_sec=300.0)
    return metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Charged particle simulation + weighted-loss experiment runner")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory")
    parser.add_argument("--instance-id", type=str, default="auto", help="Instance identifier for safe parallel runs in same output directory")
    parser.add_argument("--particle-csv", type=str, default="", help="Optional external particle CSV input")
    parser.add_argument(
        "--particle-csv-mode",
        type=str,
        default="snapshot",
        choices=["strict", "snapshot", "wait-stable"],
        help="How to read external particle CSV when provided",
    )
    parser.add_argument(
        "--particle-csv-wait-sec",
        type=float,
        default=45.0,
        help="Max seconds to wait for stable CSV in wait-stable mode",
    )
    parser.add_argument(
        "--particle-csv-stable-checks",
        type=int,
        default=3,
        help="Required unchanged size/mtime checks in wait-stable mode",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from live checkpoint artifacts if they exist")

    parser.add_argument("--particles", type=int, default=400, help="Number of particles")
    parser.add_argument("--steps", type=int, default=1000, help="Simulation steps")
    parser.add_argument("--dt", type=float, default=0.01, help="Timestep")

    parser.add_argument("--bx", type=float, default=0.0, help="Magnetic field x")
    parser.add_argument("--by", type=float, default=0.0, help="Magnetic field y")
    parser.add_argument("--bz", type=float, default=1.0, help="Magnetic field z")

    parser.add_argument("--epochs", type=int, default=140, help="Training epochs per run (subject to --min-epochs floor)")
    parser.add_argument("--min-epochs", type=int, default=100, help="Minimum epochs enforced per run (lower it for short runs)")
    parser.add_argument("--runs-per-config", type=int, default=10, help="Runs per model config")
    parser.add_argument("--extra-runs-if-overlap", type=int, default=10, help="Additional runs for groups whose 96%% CI overlaps")
    parser.add_argument("--ci-level", type=float, default=0.96, help="Confidence level used for overlap analysis metadata")
    parser.add_argument("--ci-z", type=float, default=2.053748910631823, help="Z score for CI overlap detection (default is two-sided 96%%)")
    parser.add_argument("--se-target", type=float, default=0.02, help="Section completion SE threshold on best_total")
    parser.add_argument("--stability-window", type=int, default=5, help="Runs to use when estimating best_total slope stability")
    parser.add_argument("--se-slope-target", type=float, default=0.0025, help="Absolute slope threshold for stability-based section completion")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1), help="Parallel worker processes")
    parser.add_argument("--progress-every", type=int, default=12, help="Emit progress update every N completed runs per round")
    parser.add_argument("--checkpoint-every", type=int, default=1, help="Persist resumable live artifacts every N completed runs")
    parser.add_argument("--shared-merge-every", type=int, default=1, help="Merge instance artifacts into shared live CSVs every N checkpoints")
    parser.add_argument("--skip-shared-weight-history", action="store_true", help="Do not merge weight history into shared live CSV during runs")
    parser.add_argument("--skip-weight-history", action="store_true", help="Do not collect or persist per-epoch weight history at all (speeds up long runs)")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--init-scale", type=float, default=0.05, help="Model init stddev")
    parser.add_argument("--hidden-dim", type=int, default=24, help="Hidden width for the MLP predictor")
    parser.add_argument("--hidden-layers", type=int, default=4, help="Number of hidden layers (minimum enforced at 4)")
    parser.add_argument("--validation-fraction", type=float, default=0.30, help="Fraction used for validation split (testing gets remainder)")
    parser.add_argument("--significance-alpha", type=float, default=0.05, help="Alpha threshold for significance flags")
    parser.add_argument("--significance-permutations", type=int, default=1000, help="Permutation count for overall loss-family significance")
    parser.add_argument(
        "--include-binary-ternary-cyclic",
        action="store_true",
        help="Add cyclic schedule variants for every binary and ternary static combination",
    )
    parser.add_argument(
        "--include-binary-ternary-adaptive",
        action="store_true",
        help="Add adaptive schedule variants for every binary and ternary static combination",
    )
    parser.add_argument(
        "--include-binary-ternary-nn-adaptive",
        action="store_true",
        help="Add reversible-RNN nn_adaptive variants for every binary and ternary static combination",
    )
    parser.add_argument(
        "--only-configs",
        type=str,
        default="",
        help="Optional regex; when set, only configs whose names match are run (for targeted top-up trials)",
    )
    parser.add_argument(
        "--custom-configs-json",
        type=str,
        default="",
        help="Optional JSON file with bespoke config specs (replaces the built-in config list)",
    )

    parser.add_argument("--sim-seed", type=int, default=-1, help="Simulation RNG seed; use -1 for non-deterministic seed")
    parser.add_argument("--train-seed", type=int, default=-1, help="Training RNG base seed; use -1 for non-deterministic seed")
    return parser


def main() -> int:
    # Required for Windows-safe multiprocessing startup.
    mp.freeze_support()
    parser = build_arg_parser()
    args = parser.parse_args()
    metadata = run_pipeline(args)
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
