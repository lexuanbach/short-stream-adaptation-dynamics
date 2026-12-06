"""Synthetic coverage study for trajectory-metric confidence intervals under AR(1) batch noise."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .common import causal_moving_average, moving_block_indices


def true_curve(total: int, onset: int, p_pre: float, p_imm: float, p_ss: float, tau: float) -> np.ndarray:
    t = np.arange(total)
    curve = np.full(total, p_pre, dtype=float)
    after = t >= onset
    curve[after] = p_ss - (p_ss - p_imm) * np.exp(-(t[after] - onset) / tau)
    return curve


def ar1_noise(shape: tuple[int, int], phi: float, sd: float, rng: np.random.Generator) -> np.ndarray:
    innovations = rng.normal(0.0, sd * np.sqrt(max(1 - phi**2, 1e-8)), size=shape)
    noise = np.empty(shape)
    noise[:, 0] = rng.normal(0.0, sd, size=shape[0])
    for i in range(1, shape[1]):
        noise[:, i] = phi * noise[:, i - 1] + innovations[:, i]
    return noise


def batch_metrics(curves: np.ndarray, onset: int, pre_window: int, safety_delta: float, smoothing: int) -> dict[str, np.ndarray]:
    """Vectorised AUC, T50, overshoot, and safety regret for a matrix of step-shaped curves."""
    n, total = curves.shape
    p_pre = curves[:, max(0, onset - pre_window) : onset].mean(1)
    deficit = p_pre[:, None] - curves
    seg = deficit[:, onset:]
    impact = seg[:, :2].mean(1)
    kernel_smoothed = np.stack([causal_moving_average(row, smoothing) for row in seg])
    t50 = np.full(n, float(total - onset))
    crossed = kernel_smoothed[:, 2:] <= 0.5 * impact[:, None]
    for i in range(n):
        hits = np.nonzero(crossed[i])[0]
        if impact[i] <= 0.01:
            t50[i] = 0.0
        elif len(hits):
            t50[i] = float(hits[0] + 2)
    overshoot = np.maximum(kernel_smoothed[:, 2:] - impact[:, None], 0.0).max(1)
    floor = p_pre - safety_delta
    regret = np.maximum(floor[:, None] - curves, 0.0).sum(1)
    return {"auc": curves.mean(1), "t50": t50, "overshoot": overshoot, "safety_regret": regret}


def _interval_from_samples(samples: np.ndarray) -> tuple[float, float]:
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def run_ci_validation(config: dict[str, Any], output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(config["seed"]))
    total, onset = int(config["stream_batches"]), int(config["onset"])
    pre_window, delta, smoothing = int(config["pre_window"]), float(config["safety_delta"]), int(config["smoothing"])
    seeds, reps, draws = int(config["seeds_per_replicate"]), int(config["replications"]), int(config["bootstrap_draws"])
    block = int(config["block_length"])
    sd = float(config["noise_sd"])
    curve = true_curve(total, onset, float(config["p_pre"]), float(config["p_immediate"]), float(config["p_steady"]), float(config["tau"]))
    functional_truth = batch_metrics(curve[None, :], onset, pre_window, delta, smoothing)
    records = []
    metric_names = ["auc", "t50", "overshoot", "safety_regret"]
    for phi in config["autocorrelations"]:
        phi = float(phi)
        # Monte Carlo expectation of the noisy estimator (second estimand)
        mc = batch_metrics(curve[None, :] + ar1_noise((int(config["monte_carlo_curves"]), total), phi, sd, rng), onset, pre_window, delta, smoothing)
        expectation = {m: float(np.mean(mc[m])) for m in metric_names}
        hits = {proc: {m: {"functional": 0, "expectation": 0} for m in metric_names} for proc in ("naive_residual", "block_residual", "cluster_seed", "t_seed")}
        widths = {proc: {m: [] for m in metric_names} for proc in hits}
        for _ in range(reps):
            observed = curve[None, :] + ar1_noise((seeds, total), phi, sd, rng)
            per_seed = batch_metrics(observed, onset, pre_window, delta, smoothing)
            point = {m: float(np.mean(per_seed[m])) for m in metric_names}
            # residual-based within-curve bootstraps around the seed-mean curve (pooled residuals)
            smooth = np.broadcast_to(observed.mean(0, keepdims=True), observed.shape)
            residual = observed - smooth
            boot = {"naive_residual": {m: [] for m in metric_names}, "block_residual": {m: [] for m in metric_names}}
            for _ in range(draws):
                naive = smooth + rng.choice(residual.ravel(), size=residual.shape, replace=True)
                block_idx = np.stack([moving_block_indices(total, block, rng) for _ in range(seeds)])
                blocked = smooth + np.take_along_axis(residual, block_idx, axis=1)
                for key, sample in (("naive_residual", naive), ("block_residual", blocked)):
                    values = batch_metrics(sample, onset, pre_window, delta, smoothing)
                    for m in metric_names:
                        boot[key][m].append(float(np.mean(values[m])))
            cluster = {m: [] for m in metric_names}
            for _ in range(draws):
                idx = rng.integers(0, seeds, size=seeds)
                for m in metric_names:
                    cluster[m].append(float(np.mean(per_seed[m][idx])))
            for m in metric_names:
                intervals = {
                    "naive_residual": _interval_from_samples(np.array(boot["naive_residual"][m])),
                    "block_residual": _interval_from_samples(np.array(boot["block_residual"][m])),
                    "cluster_seed": _interval_from_samples(np.array(cluster[m])),
                }
                se = float(np.std(per_seed[m], ddof=1) / np.sqrt(seeds))
                tq = float(stats.t.ppf(0.975, seeds - 1))
                intervals["t_seed"] = (point[m] - tq * se, point[m] + tq * se)
                for proc, (lo, hi) in intervals.items():
                    widths[proc][m].append(hi - lo)
                    if lo <= float(functional_truth[m][0]) <= hi:
                        hits[proc][m]["functional"] += 1
                    if lo <= expectation[m] <= hi:
                        hits[proc][m]["expectation"] += 1
        for proc in hits:
            for m in metric_names:
                records.append(
                    {
                        "phi": phi,
                        "procedure": proc,
                        "metric": m,
                        "coverage_functional": hits[proc][m]["functional"] / reps,
                        "coverage_expectation": hits[proc][m]["expectation"] / reps,
                        "mean_width": float(np.mean(widths[proc][m])),
                        "truth_functional": float(functional_truth[m][0]),
                        "estimator_expectation": expectation[m],
                        "estimator_bias": expectation[m] - float(functional_truth[m][0]),
                    }
                )
    table = pd.DataFrame(records)
    table.to_csv(output / "coverage.csv", index=False)
    summary = {
        "replications": reps,
        "seeds_per_replicate": seeds,
        "bootstrap_draws": draws,
        "block_length": block,
        "min_coverage_by_procedure": table.groupby("procedure")["coverage_expectation"].min().to_dict(),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
