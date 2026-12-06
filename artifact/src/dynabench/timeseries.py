"""Forecasting domain adapter: online multivariate forecasting adaptation policies under registered perturbations."""
from __future__ import annotations

import copy
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import file_sha256, set_seed, severity_schedule, stream_seed

ETT_URLS = {
    "ETTh1": "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
}
FORECAST_POLICIES = [
    "frozen",
    "online_norm",
    "ogd",
    "ogd_high_lr",
    "ogd_replay",
    "ogd_periodic_reset",
    "ogd_l2sp",
    "eg_ensemble",
]


# --------------------------------------------------------------------------- data
def _synthetic_series(rows: int, channels: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(rows)
    series = np.zeros((rows, channels))
    for c in range(channels):
        period = 24 * (c + 1)
        series[:, c] = np.sin(2 * np.pi * t / period) + 0.5 * np.sin(2 * np.pi * t / (period * 7))
        noise = np.zeros(rows)
        for i in range(1, rows):
            noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 0.2)
        series[:, c] += noise + 0.3 * c
    return series.astype("float32")


def load_series(config: dict[str, Any]) -> tuple[np.ndarray, dict[str, str]]:
    manifest: dict[str, str] = {}
    if config["dataset"] == "synthetic":
        series = _synthetic_series(int(config.get("synthetic_rows", 4000)), int(config.get("synthetic_channels", 3)), int(config["seed"]))
        manifest["synthetic"] = "generated"
        return series, manifest
    if config["dataset"] in ETT_URLS:
        root = Path(config["data_dir"])
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{config['dataset']}.csv"
        if not path.exists():
            urllib.request.urlretrieve(ETT_URLS[config["dataset"]], path)
        digest = file_sha256(path)
        expected = config.get("expected_sha256")
        if expected and digest != expected:
            raise RuntimeError(f"{config['dataset']} checksum mismatch: {digest}")
        manifest[path.name] = digest
        frame = pd.read_csv(path)
        series = frame.drop(columns=["date"]).to_numpy(dtype="float32")
        return series, manifest
    raise ValueError(f"Unsupported series dataset: {config['dataset']}")


def make_windows(series: np.ndarray, lookback: int, horizon: int, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows whose lookback starts in [start, end - lookback - horizon]."""
    xs, ys = [], []
    for i in range(start, end - lookback - horizon + 1):
        xs.append(series[i : i + lookback])
        ys.append(series[i + lookback : i + lookback + horizon])
    return np.stack(xs).astype("float32"), np.stack(ys).astype("float32")


class ForecastMLP(nn.Module):
    def __init__(self, channels: int, lookback: int, horizon: int, hidden: int) -> None:
        super().__init__()
        self.channels, self.lookback, self.horizon = channels, lookback, horizon
        self.net = nn.Sequential(nn.Linear(channels * lookback, hidden), nn.ReLU(), nn.Linear(hidden, channels * horizon))

    def forward(self, x):
        out = self.net(x.flatten(1))
        return out.view(len(x), self.horizon, self.channels)


def prepare_forecasting(config: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Standardise, train the source model, and build probe/calibration blocks."""
    series, manifest = load_series(config)
    rows = len(series)
    source_end = int(rows * float(config["source_fraction"]))
    mean = series[:source_end].mean(0)
    std = series[:source_end].std(0) + 1e-6
    standardized = ((series - mean) / std).astype("float32")
    lookback, horizon = int(config["lookback"]), int(config["horizon"])
    validation_rows = int(config["validation_rows"])
    x_train, y_train = make_windows(standardized, lookback, horizon, 0, source_end - validation_rows)
    x_val, y_val = make_windows(standardized, lookback, horizon, source_end - validation_rows, source_end)
    model = ForecastMLP(series.shape[1], lookback, horizon, int(config["hidden"]))
    set_seed(int(config["seed"]))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    xt, yt = torch.from_numpy(x_train), torch.from_numpy(y_train)
    generator = torch.Generator().manual_seed(int(config["seed"]))
    batch = int(config["train_batch_size"])
    for _ in range(int(config["train_epochs"])):
        order = torch.randperm(len(xt), generator=generator)
        for i in range(0, len(xt), batch):
            idx = order[i : i + batch]
            x, y = xt[idx].to(device), yt[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            F.mse_loss(model(x), y).backward()
            optimizer.step()
    model.cpu().eval()
    with torch.no_grad():
        residual = (torch.from_numpy(y_val) - model(torch.from_numpy(x_val))).numpy()
    q_lo = np.quantile(residual, 0.05, axis=0)
    q_hi = np.quantile(residual, 0.95, axis=0)
    probe_count = int(config["probe_windows"])
    return {
        "model": model,
        "standardized": standardized,
        "source_end": source_end,
        "probe_x": x_val[-probe_count:],
        "probe_y": y_val[-probe_count:],
        "q_lo": q_lo.astype("float32"),
        "q_hi": q_hi.astype("float32"),
        "manifest": manifest,
    }


# --------------------------------------------------------------------------- perturbations
def perturb_windows(x: np.ndarray, y: np.ndarray, severity: float, family: str, seed: int, t: int) -> tuple[np.ndarray, np.ndarray]:
    if severity <= 0:
        return x, y
    if family == "compound":
        x, y = perturb_windows(x, y, severity, "level", seed, t)
        return perturb_windows(x, y, severity, "scale", seed, t)
    if family == "level":
        return x + severity, y + severity
    if family == "scale":
        return x * (1 + severity), y * (1 + severity)
    if family == "noise":
        rng = np.random.default_rng(seed * 1009 + t)
        return (x + severity * rng.standard_normal(x.shape)).astype("float32"), (y + severity * rng.standard_normal(y.shape)).astype("float32")
    raise ValueError(f"Unknown series perturbation family: {family}")


# --------------------------------------------------------------------------- policies
class ForecastPolicy:
    name = "base"

    def __init__(self, bundle: dict[str, Any], config: dict[str, Any], device: torch.device) -> None:
        self.config, self.device = config, device
        self.source_state = copy.deepcopy(bundle["model"].state_dict())
        self.model = copy.deepcopy(bundle["model"]).to(device)
        self.t = 0
        self.resets = 0

    def reset(self) -> None:
        self.model.load_state_dict(self.source_state)
        self.resets += 1

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.model(x)

    def observe(self, x: torch.Tensor, y: torch.Tensor) -> None:  # labels revealed with delay
        self.t += 1


class FrozenPolicy(ForecastPolicy):
    name = "frozen"


class OnlineNormPolicy(ForecastPolicy):
    """Frozen weights; inputs re-standardised by an exponential moving estimate of the arriving distribution."""

    name = "online_norm"

    def __init__(self, bundle, config, device):
        super().__init__(bundle, config, device)
        self.alpha = float(config["online_norm_alpha"])
        self.mean = torch.zeros(self.model.channels, device=device)
        self.std = torch.ones(self.model.channels, device=device)

    def predict(self, x):
        with torch.no_grad():
            out = self.model((x - self.mean) / self.std)
            return out * self.std + self.mean

    def observe(self, x, y):
        # the arriving input windows are unlabeled information available before prediction of the next batch
        self.mean = (1 - self.alpha) * self.mean + self.alpha * x.mean(dim=(0, 1))
        self.std = (1 - self.alpha) * self.std + self.alpha * (x.std(dim=(0, 1)) + 1e-6)
        self.t += 1


class OGDPolicy(ForecastPolicy):
    def __init__(self, bundle, config, device, name: str):
        super().__init__(bundle, config, device)
        self.name = name
        lr = float(config["ogd_high_learning_rate"] if name == "ogd_high_lr" else config["ogd_learning_rate"])
        self.lr = lr
        self.replay = int(config["replay_buffer"]) if name == "ogd_replay" else 0
        self.reset_period = int(config["reset_period"]) if name == "ogd_periodic_reset" else None
        self.l2sp = float(config["ogd_l2sp"]) if name == "ogd_l2sp" else None
        self.buffer_x: list[torch.Tensor] = []
        self.buffer_y: list[torch.Tensor] = []
        self._configure()

    def _configure(self) -> None:
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.reference = [p.detach().clone() for p in self.model.parameters()]

    def reset(self) -> None:
        super().reset()
        self._configure()

    def observe(self, x, y):
        if self.replay:
            self.buffer_x.append(x)
            self.buffer_y.append(y)
            bx = torch.cat(self.buffer_x)[-self.replay :]
            by = torch.cat(self.buffer_y)[-self.replay :]
            self.buffer_x, self.buffer_y = [bx], [by]
            rng = torch.Generator(device=x.device).manual_seed(self.t)
            idx = torch.randint(0, len(bx), (len(x),), generator=rng, device=x.device)
            x, y = torch.cat([x, bx[idx]]), torch.cat([y, by[idx]])
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(self.model(x), y)
        if self.l2sp is not None:
            loss = loss + self.l2sp * sum(((p - r) ** 2).sum() for p, r in zip(self.model.parameters(), self.reference))
        loss.backward()
        self.optimizer.step()
        self.model.eval()
        self.t += 1
        if self.reset_period and self.t % self.reset_period == 0:
            self.reset()


class EGEnsemblePolicy(ForecastPolicy):
    """Two learners (frozen and OGD) mixed by exponentiated-gradient weights on revealed losses."""

    name = "eg_ensemble"

    def __init__(self, bundle, config, device):
        super().__init__(bundle, config, device)
        self.frozen = FrozenPolicy(bundle, config, device)
        self.learner = OGDPolicy(bundle, config, device, "ogd")
        self.eta = float(config["eg_eta"])
        self.weights = torch.tensor([0.5, 0.5], device=device)

    def reset(self) -> None:
        self.learner.reset()
        self.resets += 1

    def predict(self, x):
        with torch.no_grad():
            return self.weights[0] * self.frozen.predict(x) + self.weights[1] * self.learner.predict(x)

    def observe(self, x, y):
        with torch.no_grad():
            losses = torch.stack([F.mse_loss(self.frozen.predict(x), y), F.mse_loss(self.learner.predict(x), y)])
            self.weights = self.weights * torch.exp(-self.eta * losses)
            self.weights = torch.clamp(self.weights / self.weights.sum(), min=1e-3)
            self.weights = self.weights / self.weights.sum()
        self.learner.observe(x, y)
        self.t += 1


def make_forecast_policy(name: str, bundle: dict[str, Any], config: dict[str, Any], device: torch.device) -> ForecastPolicy:
    if name == "frozen":
        return FrozenPolicy(bundle, config, device)
    if name == "online_norm":
        return OnlineNormPolicy(bundle, config, device)
    if name in {"ogd", "ogd_high_lr", "ogd_replay", "ogd_periodic_reset", "ogd_l2sp"}:
        return OGDPolicy(bundle, config, device, name)
    if name == "eg_ensemble":
        return EGEnsemblePolicy(bundle, config, device)
    raise ValueError(f"Unknown forecasting policy: {name}")


# --------------------------------------------------------------------------- evaluation
def skill_score(prediction: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> float:
    naive = x[:, -1:, :].expand_as(y)
    mse = F.mse_loss(prediction, y).item()
    mse_naive = F.mse_loss(naive, y).item() + 1e-8
    return max(-1.0, 1.0 - mse / mse_naive)


def coverage_gap(prediction: torch.Tensor, y: torch.Tensor, q_lo: torch.Tensor, q_hi: torch.Tensor) -> float:
    inside = ((y >= prediction + q_lo) & (y <= prediction + q_hi)).float().mean().item()
    return abs(inside - 0.9)


def probe_metrics(
    policy: ForecastPolicy,
    probe_x: torch.Tensor,
    probe_y: torch.Tensor,
) -> tuple[float, float, float]:
    """Return clipped skill together with the unclipped MSE components.

    The skill floor is useful for a bounded cross-domain response signal, but
    it can conceal the magnitude of severe clean-probe degradation.  Recording
    the numerator and denominator makes source-retention analyses independent
    of that presentation choice.
    """
    prediction = policy.predict(probe_x)
    naive = probe_x[:, -1:, :].expand_as(probe_y)
    mse = float(F.mse_loss(prediction, probe_y).item())
    mse_naive = float(F.mse_loss(naive, probe_y).item() + 1e-8)
    return max(-1.0, 1.0 - mse / mse_naive), mse, mse_naive


def probe_skill(policy: ForecastPolicy, probe_x: torch.Tensor, probe_y: torch.Tensor) -> float:
    return probe_metrics(policy, probe_x, probe_y)[0]


def probe_metrics_source_statistics(
    policy: ForecastPolicy,
    probe_x: torch.Tensor,
    probe_y: torch.Tensor,
) -> tuple[float, float, float]:
    """Evaluate the clean probe under source input statistics.

    Gradient policies already use the fixed source standardization.  The
    online-normalization control is the sole path with evolving input moments,
    which are temporarily replaced by their source values for this probe.
    """
    if not isinstance(policy, OnlineNormPolicy):
        return probe_metrics(policy, probe_x, probe_y)
    mean, std = policy.mean.clone(), policy.std.clone()
    try:
        policy.mean.zero_()
        policy.std.fill_(1.0)
        return probe_metrics(policy, probe_x, probe_y)
    finally:
        policy.mean.copy_(mean)
        policy.std.copy_(std)


def probe_skill_source_statistics(policy: ForecastPolicy, probe_x: torch.Tensor, probe_y: torch.Tensor) -> float:
    return probe_metrics_source_statistics(policy, probe_x, probe_y)[0]


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def choose_stream_offset(available: int, needed: int, stream_rng_seed: int, seed: int, config: dict[str, Any]) -> int:
    """Choose and validate a forecasting stream offset.

    The default is the registered independent random draw.  A mapping under
    ``fixed_stream_offsets_by_seed`` supports the explicitly non-overlapping
    natural-segment check without changing perturbation seeds.
    """
    max_offset = available - needed
    if max_offset < 0:
        raise ValueError("Stream pool too short for the registered stream length")
    fixed = config.get("fixed_stream_offsets_by_seed")
    if fixed is None:
        return int(np.random.default_rng(stream_rng_seed).integers(0, max_offset + 1))
    key = str(seed)
    if key not in fixed and seed not in fixed:
        raise ValueError(f"No fixed stream offset registered for seed {seed}")
    offset = int(fixed[key] if key in fixed else fixed[seed])
    if not 0 <= offset <= max_offset:
        raise ValueError(f"Fixed stream offset {offset} outside [0, {max_offset}]")
    return offset


def run_forecast_stream(
    bundle: dict[str, Any],
    policy_name: str,
    scenario: dict[str, Any],
    seed: int,
    config: dict[str, Any],
    device: torch.device,
) -> pd.DataFrame:
    sseed = stream_seed(seed, scenario, config)
    set_seed(sseed)
    total = int(config["stream_batches"])
    batch_size = int(config["batch_size"])
    onset, release, period, ramp = (int(config[k]) for k in ("onset", "release", "period", "ramp_length"))
    probe_interval = int(config["probe_interval"])
    lookback, horizon = int(config["lookback"]), int(config["horizon"])
    standardized = bundle["standardized"]
    stream_x, stream_y = make_windows(standardized, lookback, horizon, bundle["source_end"], len(standardized))
    needed = total * batch_size
    offset = choose_stream_offset(len(stream_x), needed, sseed, seed, config)
    probe_x = torch.from_numpy(bundle["probe_x"]).to(device)
    probe_y = torch.from_numpy(bundle["probe_y"]).to(device)
    q_lo = torch.from_numpy(bundle["q_lo"]).to(device)
    q_hi = torch.from_numpy(bundle["q_hi"]).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    policy = make_forecast_policy(policy_name, bundle, config, device)
    probe_start, probe_start_mse, probe_naive_mse = probe_metrics(policy, probe_x, probe_y)
    (
        probe_start_source_statistics,
        probe_start_mse_source_statistics,
        probe_naive_mse_source_statistics,
    ) = probe_metrics_source_statistics(policy, probe_x, probe_y)
    # Labels of batch t are revealed before predicting batch t + label_delay_batches. With stride-1 windows of
    # `batch_size` consecutive starts and horizon h, the targets of batch t end at row start_t + batch_size - 1 + lookback + h,
    # so a delay of 1 batch leaks h - 1 target rows into the next batch's target period whenever h > 1; the registered v1
    # run used delay 1 (see deviations/2026-09-04-forecasting-label-delay.md); delay 2 is leak-free for h <= batch_size.
    label_delay = int(config.get("label_delay_batches", 1))
    revealed: list[tuple[torch.Tensor, torch.Tensor]] = []
    rows: list[dict[str, Any]] = []
    for t in range(total):
        severity = severity_schedule(t, scenario["shape"], scenario["severity"], onset, release, period, ramp)
        sl = slice(offset + t * batch_size, offset + (t + 1) * batch_size)
        x_np, y_np = perturb_windows(stream_x[sl], stream_y[sl], severity, scenario["family"], sseed, t)
        x, y = torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)
        _synchronize(device)
        start = time.perf_counter()
        if t >= label_delay:
            policy.observe(*revealed[t - label_delay])
        prediction = policy.predict(x)
        _synchronize(device)
        elapsed = time.perf_counter() - start
        revealed.append((x, y))
        skill = skill_score(prediction, x, y)
        gap = coverage_gap(prediction, y, q_lo, q_hi)
        probe_value = float("nan")
        probe_mse_value = float("nan")
        probe_source_statistics_value = float("nan")
        probe_mse_source_statistics_value = float("nan")
        if (t + 1) % probe_interval == 0 or t == total - 1:
            probe_value, probe_mse_value, _ = probe_metrics(policy, probe_x, probe_y)
            (
                probe_source_statistics_value,
                probe_mse_source_statistics_value,
                _,
            ) = probe_metrics_source_statistics(policy, probe_x, probe_y)
        rows.append(
            {
                "t": t,
                "severity": severity,
                "performance": skill,
                "calibration": gap,
                "batch_seconds": elapsed,
                "peak_memory_mib": (torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else float("nan"),
                "probe_performance": probe_value,
                "probe_start": probe_start,
                "probe_mse": probe_mse_value,
                "probe_start_mse": probe_start_mse,
                "probe_naive_mse": probe_naive_mse,
                "probe_performance_source_statistics": probe_source_statistics_value,
                "probe_start_source_statistics": probe_start_source_statistics,
                "probe_mse_source_statistics": probe_mse_source_statistics_value,
                "probe_start_mse_source_statistics": probe_start_mse_source_statistics,
                "probe_naive_mse_source_statistics": probe_naive_mse_source_statistics,
                "mse": F.mse_loss(prediction, y).item(),
                "resets": policy.resets,
                "domain": "forecasting",
                "method": policy_name,
                "family": scenario["family"],
                "severity_max": scenario["severity"],
                "shape": scenario["shape"],
                "seed": seed,
                "stream_seed": sseed,
                "onset": onset,
                "release": release,
                "period": period,
                "stream_offset": offset,
            }
        )
    return pd.DataFrame(rows)
