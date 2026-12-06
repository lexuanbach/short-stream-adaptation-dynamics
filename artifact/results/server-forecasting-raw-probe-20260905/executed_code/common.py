"""Shared utilities for DynaBench-360: provenance, perturbation schedules, and trajectory metrics.

Every metric functional here is the executable definition referenced by PLAN.md and the manuscript.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

SHAPES = ("step", "ramp", "pulse", "recurring")
LOWER_IS_BETTER = {
    "t50": True,
    "overshoot": True,
    "hysteresis": True,
    "forgetting": True,
    "safety_regret": True,
    "calibration_drift": True,
    "cost_seconds": True,
    "cost_memory_mib": True,
    "auc": False,
    "recovery_fraction": False,
}
METRIC_COLUMNS = list(LOWER_IS_BETTER)


# --------------------------------------------------------------------------- provenance
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_record() -> dict[str, Any]:
    record: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "hostname": platform.node(),
    }
    try:
        import torch

        record["torch"] = torch.__version__
        record["cuda_available"] = torch.cuda.is_available()
        record["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:  # pragma: no cover
        record["torch"] = None
    try:
        record["load_average_1min"] = os.getloadavg()[0]
    except (AttributeError, OSError):  # pragma: no cover
        record["load_average_1min"] = None
    return record


def select_device(requested: str):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


# --------------------------------------------------------------------------- perturbation API
def severity_schedule(
    t: int,
    shape: str,
    s_max: float,
    onset: int,
    release: int,
    period: int,
    ramp_length: int,
) -> float:
    """Registered severity schedule s_t in [0, s_max].

    step      : 0 before onset, s_max from onset onward.
    ramp      : 0 before onset, linear to s_max over ramp_length batches, then held.
    pulse     : s_max on [onset, release), 0 elsewhere.
    recurring : alternates s_max / 0 with half-period `period` starting at onset.
    compound  : uses the step schedule; the family determines the joint corruption.
    """
    if t < onset:
        return 0.0
    if shape in {"step", "compound"}:
        return s_max
    if shape == "ramp":
        return s_max * min(1.0, (t - onset + 1) / max(ramp_length, 1))
    if shape == "pulse":
        return s_max if t < release else 0.0
    if shape == "recurring":
        return s_max if ((t - onset) // max(period, 1)) % 2 == 0 else 0.0
    raise ValueError(f"Unknown shape: {shape}")


def perturbed_segment(shape: str, total: int, onset: int, release: int, period: int) -> tuple[int, int]:
    """Half-open batch interval used for T50, overshoot, recovery fraction, and calibration drift."""
    if shape == "pulse":
        return onset, release
    if shape == "recurring":
        return onset, min(onset + period, total)
    return onset, total


def hysteresis_window(shape: str, total: int, onset: int, release: int, period: int, w: int) -> tuple[int, int] | None:
    """Batches over which the residual post-release deficit is averaged."""
    if shape == "pulse":
        start, end = release + w, release + 2 * w
        return (start, end) if end <= total else None
    if shape == "recurring":
        # final complete off-phase, second half
        k = 0
        last_off: tuple[int, int] | None = None
        while True:
            off_start = onset + (2 * k + 1) * period
            off_end = off_start + period
            if off_end > total:
                break
            last_off = (off_start, off_end)
            k += 1
        if last_off is None:
            return None
        half = math.ceil(period / 2)
        return last_off[1] - half, last_off[1]
    return None


def scenario_grid(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Registered scenario enumeration shared by both domains."""
    scenarios = []
    for family in config["families"]:
        for level in config["severity_levels"]:
            for shape in config.get("shapes", SHAPES):
                scenarios.append({"family": family, "severity": float(level), "shape": shape})
    if config.get("compound_family"):
        for level in config["severity_levels"]:
            scenarios.append({"family": config["compound_family"], "severity": float(level), "shape": "compound"})
    return scenarios


def stream_seed(seed: int, scenario: dict[str, Any], config: dict[str, Any]) -> int:
    """Seed that drives stream sampling and perturbation noise.

    Registered v1 behaviour (config `independent_scenarios` absent or false): the seed alone, so every scenario of a
    seed replays the same stream (see deviations/2026-09-04-analysis-v3-seed-level.md). With `independent_scenarios: true`
    each seed--scenario cluster gets its own 32-bit seed derived from the seed and the scenario identity.
    """
    if not config.get("independent_scenarios", False):
        return int(seed)
    key = f"{seed}|{scenario['family']}|{scenario['severity']:g}|{scenario['shape']}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def scenario_id(seed: int, scenario: dict[str, Any]) -> str:
    return f"seed{seed}-{scenario['family']}-s{scenario['severity']:g}-{scenario['shape']}"


# --------------------------------------------------------------------------- metrics
def causal_moving_average(values: np.ndarray, window: int) -> np.ndarray:
    out = np.empty_like(values, dtype=float)
    for i in range(len(values)):
        out[i] = float(np.mean(values[max(0, i - window + 1) : i + 1]))
    return out


def curve_metrics(
    performance: np.ndarray,
    calibration: np.ndarray,
    batch_seconds: np.ndarray,
    peak_memory_mib: np.ndarray,
    probe_start: float,
    probe_end: float,
    shape: str,
    onset: int,
    release: int,
    period: int,
    pre_window: int = 10,
    safety_delta: float = 0.10,
    smoothing: int = 3,
    impact_batches: int = 2,
    min_impact: float = 0.01,
) -> dict[str, float]:
    """Registered transient-response metric vector for one response curve.

    performance: p_t (higher is better); calibration: c_t (lower is better);
    probe_start/probe_end: clean-probe performance before and after the stream.
    """
    p = np.asarray(performance, dtype=float)
    c = np.asarray(calibration, dtype=float)
    total = len(p)
    seg_start, seg_end = perturbed_segment(shape, total, onset, release, period)
    seg_len = seg_end - seg_start
    pre = p[max(0, onset - pre_window) : onset]
    p_pre = float(np.mean(pre)) if len(pre) else float("nan")
    c_pre = float(np.nanmean(c[max(0, onset - pre_window) : onset])) if len(pre) else float("nan")
    deficit = p_pre - p
    seg_deficit = deficit[seg_start:seg_end]
    smoothed = causal_moving_average(seg_deficit, smoothing)
    impact = float(np.mean(seg_deficit[:impact_batches]))
    p_imm = p_pre - impact
    tail = p[max(seg_start, seg_end - pre_window) : seg_end]
    p_ss = float(np.mean(tail))

    if impact <= min_impact:
        t50 = 0.0
        t50_censored = 0.0
        no_impact = 1.0
        recovery_fraction = float("nan")
    else:
        no_impact = 0.0
        crossing = np.nonzero(smoothed[impact_batches:] <= 0.5 * impact)[0]
        if len(crossing):
            t50 = float(crossing[0] + impact_batches)
            t50_censored = 0.0
        else:
            t50 = float(seg_len)
            t50_censored = 1.0
        recovery_fraction = float((p_ss - p_imm) / (p_pre - p_imm))
    # overshoot is measured after the impact window, consistently with the half-life search
    overshoot = float(np.max(np.maximum(smoothed[impact_batches:] - impact, 0.0))) if seg_len > impact_batches else 0.0

    hw = hysteresis_window(shape, total, onset, release, period, pre_window)
    hysteresis = float(np.mean(deficit[hw[0] : hw[1]])) if hw else float("nan")
    forgetting = float(probe_start - probe_end)
    floor = p_pre - safety_delta
    safety_regret = float(np.sum(np.maximum(floor - p, 0.0)))
    calibration_drift = float(np.nanmean(c[seg_start:seg_end]) - c_pre)
    cost_seconds = float(np.mean(batch_seconds))
    memory_values = np.asarray(peak_memory_mib, dtype=float)
    memory_values = memory_values[~np.isnan(memory_values)]
    cost_memory = float(np.max(memory_values)) if len(memory_values) else float("nan")
    return {
        "auc": float(np.mean(p)),
        "t50": t50,
        "t50_censored": t50_censored,
        "t50_normalized": t50 / max(seg_len, 1),
        "no_impact": no_impact,
        "overshoot": overshoot,
        "hysteresis": hysteresis,
        "forgetting": forgetting,
        "safety_regret": safety_regret,
        "safety_regret_normalized": safety_regret / max(total, 1),
        "calibration_drift": calibration_drift,
        "cost_seconds": cost_seconds,
        "cost_memory_mib": cost_memory,
        "recovery_fraction": recovery_fraction,
        "p_pre": p_pre,
        "p_immediate": p_imm,
        "p_steady": p_ss,
        "impact": impact,
        "segment_length": float(seg_len),
        "stationary_minus_transient": p_ss - float(np.mean(p_ss - p)),  # decomposition check == auc
    }


def trace_metrics(trace: pd.DataFrame, config: dict[str, Any], **overrides: Any) -> dict[str, float]:
    """Compute the metric vector from a stored trace CSV frame."""
    meta = trace.iloc[0]
    probe = trace["probe_performance"].to_numpy(dtype=float)
    probe_values = probe[~np.isnan(probe)]
    probe_start = float(trace["probe_start"].iloc[0]) if "probe_start" in trace else float(probe_values[0])
    probe_end = float(probe_values[-1]) if len(probe_values) else float("nan")
    params = {
        "pre_window": int(config.get("pre_window", 10)),
        "safety_delta": float(config.get("safety_delta", 0.10)),
        "smoothing": int(config.get("smoothing", 3)),
    }
    params.update(overrides)
    return curve_metrics(
        trace["performance"].to_numpy(dtype=float),
        trace["calibration"].to_numpy(dtype=float),
        trace["batch_seconds"].to_numpy(dtype=float),
        trace["peak_memory_mib"].to_numpy(dtype=float),
        probe_start,
        probe_end,
        str(meta["shape"]),
        int(meta["onset"]),
        int(meta["release"]),
        int(meta["period"]),
        **params,
    )


# --------------------------------------------------------------------------- resampling
def moving_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, max(n - block + 1, 1), size=math.ceil(n / block))
    idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
    return np.minimum(idx, n - 1)


def cluster_bootstrap_draws(cluster_ids: np.ndarray, draws: int, rng: np.random.Generator) -> Iterable[np.ndarray]:
    unique = np.unique(cluster_ids)
    positions = {c: np.nonzero(cluster_ids == c)[0] for c in unique}
    for _ in range(draws):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        yield np.concatenate([positions[c] for c in sampled])


def percentile_interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    lo = (1 - level) / 2
    return float(np.quantile(values, lo)), float(np.quantile(values, 1 - lo))


def expected_calibration_error(labels: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    confidence = probabilities.max(1)
    prediction = probabilities.argmax(1)
    correct = (prediction == labels).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)
