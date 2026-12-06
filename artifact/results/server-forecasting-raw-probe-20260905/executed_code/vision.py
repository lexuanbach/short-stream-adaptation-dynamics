"""Vision domain adapter: CIFAR-10 (or digits smoke) test-time adaptation policies under registered perturbations.

Policies are independent, auditable implementations. Names ending in `_style` or `_reset` denote
inspired-by variants that must not be described as the published method.
"""
from __future__ import annotations

import copy
import contextlib
import io
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .common import expected_calibration_error, file_sha256, set_seed, stream_seed

CIFAR_HF = {
    "train": (
        "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/train-00000-of-00001.parquet",
        "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883",
    ),
    "test": (
        "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet",
        "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de",
    ),
}

# CIFAR-10-C parameterisations for severity levels 1..5, prefixed with the identity at severity 0.
CORRUPTION_TABLE = {
    "gaussian_noise": [0.0, 0.04, 0.06, 0.08, 0.09, 0.10],
    "contrast": [1.0, 0.75, 0.5, 0.4, 0.3, 0.15],
    "gaussian_blur": [0.0, 0.4, 0.6, 0.7, 0.8, 1.0],
}
VISION_POLICIES = [
    "source",
    "bn_adapt",
    "tent",
    "tent_episodic",
    "sar",
    "eata_style",
    "cotta_style",
    "rdumb_style",
    "anchor_reset",
    "t3a_style",
]


# --------------------------------------------------------------------------- models
class SmallNet(nn.Module):
    """Tiny CNN for the digits smoke configuration (1x8x8 inputs)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x, return_features: bool = False):
        features = self.features(x).flatten(1)
        logits = self.classifier(features)
        return (logits, features) if return_features else logits


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False), nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class CifarResNet18(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.in_channels = 64
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.layer1 = self._layer(64, 2, 1)
        self.layer2 = self._layer(128, 2, 2)
        self.layer3 = self._layer(256, 2, 2)
        self.layer4 = self._layer(512, 2, 2)
        self.classifier = nn.Linear(512, num_classes)

    def _layer(self, channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [ResidualBlock(self.in_channels, channels, stride)]
        self.in_channels = channels
        layers.extend(ResidualBlock(channels, channels) for _ in range(blocks - 1))
        return nn.Sequential(*layers)

    def forward(self, x, return_features: bool = False):
        out = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        features = F.adaptive_avg_pool2d(out, 1).flatten(1)
        logits = self.classifier(features)
        return (logits, features) if return_features else logits


# --------------------------------------------------------------------------- data
def _download_cifar_hf(root: Path) -> tuple[Path, Path]:
    folder = root / "cifar10-hf"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for split, (url, expected) in CIFAR_HF.items():
        path = folder / f"{split}.parquet"
        if not path.exists() or file_sha256(path) != expected:
            urllib.request.urlretrieve(url, path)
        if file_sha256(path) != expected:
            raise RuntimeError(f"CIFAR-10 {split} object checksum mismatch")
        paths.append(path)
    return paths[0], paths[1]


def _read_cifar_parquet(path: Path) -> tuple[np.ndarray, np.ndarray]:
    from PIL import Image

    frame = pd.read_parquet(path, columns=["img", "label"])
    images = []
    for record in frame.img:
        with Image.open(io.BytesIO(record["bytes"])) as image:
            images.append(np.asarray(image.convert("RGB"), dtype="float32").transpose(2, 0, 1) / 255.0)
    return np.stack(images), frame.label.to_numpy(dtype="int64")


def load_vision_data(config: dict[str, Any]) -> tuple[TensorDataset, TensorDataset, nn.Module, dict[str, str]]:
    seed = int(config["seed"])
    manifest: dict[str, str] = {}
    if config["dataset"] == "digits":
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split

        bundle = load_digits()
        x = (bundle.images.astype("float32") / 16.0)[:, None]
        y = bundle.target.astype("int64")
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.35, random_state=seed, stratify=y)
        model: nn.Module = SmallNet(10)
        manifest["digits"] = "sklearn.datasets.load_digits"
    elif config["dataset"] == "cifar10":
        train_path, test_path = _download_cifar_hf(Path(config["data_dir"]))
        manifest["train.parquet"] = file_sha256(train_path)
        manifest["test.parquet"] = file_sha256(test_path)
        x_train, y_train = _read_cifar_parquet(train_path)
        x_test, y_test = _read_cifar_parquet(test_path)
        model = CifarResNet18(10)
    else:
        raise ValueError(f"Unsupported vision dataset: {config['dataset']}")
    train = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    test = TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test))
    return train, test, model, manifest


def train_source(model: nn.Module, train: TensorDataset, config: dict[str, Any], device: torch.device) -> nn.Module:
    model.to(device)
    loader = DataLoader(
        train,
        batch_size=int(config["train_batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(int(config["seed"])),
    )
    epochs = int(config["train_epochs"])
    if isinstance(model, CifarResNet18):
        optimizer = torch.optim.SGD(model.parameters(), lr=float(config["learning_rate"]), momentum=0.9, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
        scheduler = None
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if config.get("train_augmentation") and x.shape[-1] == 32:
                padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
                oy = int(torch.randint(0, 9, (1,)))
                ox = int(torch.randint(0, 9, (1,)))
                x = padded[:, :, oy : oy + 32, ox : ox + 32]
                flip = torch.rand(len(x), device=device) < 0.5
                x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
    return model.cpu().eval()


# --------------------------------------------------------------------------- perturbations
def _interp(severity: float, table: list[float]) -> float:
    return float(np.interp(severity, np.linspace(0, 1, len(table)), table))


def _gaussian_kernel(sigma: float, size: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    kernel = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    return kernel[:, None] * kernel[None, :]


def perturb_images(x: torch.Tensor, severity: float, family: str, seed: int, t: int) -> torch.Tensor:
    if severity <= 0:
        return x
    if family == "compound":
        x = perturb_images(x, severity, "gaussian_noise", seed, t)
        return perturb_images(x, severity, "contrast", seed, t)
    if family == "gaussian_noise":
        sigma = _interp(severity, CORRUPTION_TABLE[family])
        generator = torch.Generator(device=x.device).manual_seed(seed * 1009 + t)
        noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        return (x + sigma * noise).clamp(0, 1)
    if family == "contrast":
        c = _interp(severity, CORRUPTION_TABLE[family])
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        return ((x - mean) * c + mean).clamp(0, 1)
    if family == "gaussian_blur":
        sigma = _interp(severity, CORRUPTION_TABLE[family])
        if sigma <= 0:
            return x
        size = 5 if x.shape[-1] >= 16 else 3
        kernel = _gaussian_kernel(sigma, size, x.device, x.dtype)
        channels = x.shape[1]
        weight = kernel.expand(channels, 1, size, size)
        padded = F.pad(x, (size // 2,) * 4, mode="reflect")
        return F.conv2d(padded, weight, groups=channels).clamp(0, 1)
    raise ValueError(f"Unknown corruption family: {family}")


# --------------------------------------------------------------------------- policies
def _entropy(probabilities: torch.Tensor) -> torch.Tensor:
    return -(probabilities * probabilities.clamp_min(1e-8).log()).sum(1)


def _bn_batch_mode(model: nn.Module) -> list[torch.Tensor]:
    """Put normalization layers into batch-statistics mode and return their affine parameters."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    adaptive = []
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            module.train()
            module.track_running_stats = False
            if module.weight is not None:
                module.weight.requires_grad_(True)
                adaptive.append(module.weight)
            if module.bias is not None:
                module.bias.requires_grad_(True)
                adaptive.append(module.bias)
    return adaptive


class Policy:
    name = "base"

    def __init__(self, source: nn.Module, config: dict[str, Any], device: torch.device) -> None:
        self.config = config
        self.device = device
        self.source_state = copy.deepcopy(source.state_dict())
        self.model = copy.deepcopy(source).to(device)
        self.num_classes = self.model.classifier.out_features
        self.t = 0
        self.resets = 0

    def reset(self) -> None:
        self.model.load_state_dict(self.source_state)
        self.resets += 1

    def probe(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return F.softmax(self.model(x), 1)

    def step(self, x: torch.Tensor) -> torch.Tensor:  # returns probabilities used for prediction
        raise NotImplementedError


class SourcePolicy(Policy):
    name = "source"

    def __init__(self, source, config, device):
        super().__init__(source, config, device)
        self.model.eval()

    def step(self, x):
        return self.probe(x)


class BNAdaptPolicy(Policy):
    name = "bn_adapt"

    def __init__(self, source, config, device):
        super().__init__(source, config, device)
        _bn_batch_mode(self.model)

    def reset(self) -> None:
        super().reset()
        _bn_batch_mode(self.model)

    def step(self, x):
        return self.probe(x)


class TentFamilyPolicy(Policy):
    """Entropy-minimisation family on normalization affine parameters with registered variants."""

    def __init__(self, source, config, device, name: str):
        super().__init__(source, config, device)
        self.name = name
        self.lr = float(config["adapt_learning_rate"])
        self.episodic = name == "tent_episodic"
        self.reset_period = int(config["reset_period"]) if name == "rdumb_style" else None
        self.anchor_threshold = float(config["anchor_threshold"]) if name == "anchor_reset" else None
        self.filter_margin = float(config["entropy_margin"]) * math.log(self.num_classes) if name in {"sar", "eata_style"} else None
        self.sar_rho = float(config["sar_rho"]) if name == "sar" else None
        self.sar_reset_threshold = float(config.get("sar_reset_threshold", 0.2)) if name == "sar" else None
        self.l2sp = float(config["eata_l2sp"]) if name == "eata_style" else None
        self.ema = None
        self._configure()

    def _configure(self) -> None:
        self.adaptive = _bn_batch_mode(self.model)
        self.optimizer = torch.optim.SGD(self.adaptive, lr=self.lr, momentum=0.9)
        self.reference = [p.detach().clone() for p in self.adaptive]

    def reset(self) -> None:
        super().reset()
        self.ema = None
        self._configure()

    def _loss(self, logits: torch.Tensor) -> torch.Tensor | None:
        probabilities = F.softmax(logits, 1)
        entropy = _entropy(probabilities)
        if self.filter_margin is None:
            return entropy.mean()
        mask = entropy < self.filter_margin
        if not mask.any():
            return None
        if self.name == "eata_style":
            weights = torch.exp(self.filter_margin - entropy[mask].detach())
            loss = (weights * entropy[mask]).sum() / len(entropy)
            penalty = sum(((p - r) ** 2).sum() for p, r in zip(self.adaptive, self.reference))
            return loss + self.l2sp * penalty
        return entropy[mask].mean()

    def step(self, x):
        logits = self.model(x)
        probabilities = F.softmax(logits.detach(), 1)
        loss = self._loss(logits)
        if loss is not None:
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.sar_rho is not None:
                # sharpness-aware second step (independent SAR-style implementation)
                grads = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in self.adaptive]
                norm = torch.sqrt(sum((g**2).sum() for g in grads)) + 1e-12
                with torch.no_grad():
                    for p, g in zip(self.adaptive, grads):
                        p.add_(self.sar_rho * g / norm)
                self.optimizer.zero_grad(set_to_none=True)
                second = self._loss(self.model(x))
                if second is not None:
                    second.backward()
                with torch.no_grad():
                    for p, g in zip(self.adaptive, grads):
                        p.sub_(self.sar_rho * g / norm)
                if second is not None:
                    self.ema = float(second.item()) if self.ema is None else 0.9 * self.ema + 0.1 * float(second.item())
            self.optimizer.step()
        self.t += 1
        if self.episodic:
            self.reset()
        elif self.reset_period and self.t % self.reset_period == 0:
            self.reset()
        elif self.anchor_threshold is not None:
            with torch.no_grad():
                drift = torch.sqrt(sum(((p - r) ** 2).sum() for p, r in zip(self.adaptive, self.reference)))
                scale = torch.sqrt(sum((r**2).sum() for r in self.reference)) + 1e-12
            if float(drift / scale) > self.anchor_threshold:
                self.reset()
        elif self.sar_reset_threshold is not None and self.ema is not None and self.ema < self.sar_reset_threshold:
            self.reset()
        return probabilities


class CottaStylePolicy(Policy):
    """Teacher-averaged full-model adaptation with augmentation averaging and stochastic restoration."""

    name = "cotta_style"

    def __init__(self, source, config, device):
        super().__init__(source, config, device)
        self.lr = float(config["cotta_learning_rate"])
        self.alpha = float(config["cotta_ema"])
        self.restore = float(config["cotta_restore"])
        self.threshold = float(config["cotta_confidence_threshold"])
        self.augmentations = int(config["cotta_augmentations"])
        self._configure()

    def _configure(self) -> None:
        for module in self.model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                module.train()
                module.track_running_stats = False
        for parameter in self.model.parameters():
            parameter.requires_grad_(True)
        self.teacher = copy.deepcopy(self.model)
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(0.9, 0.999))
        self.reference = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def reset(self) -> None:
        super().reset()
        self._configure()

    def _augment(self, x: torch.Tensor, k: int) -> torch.Tensor:
        generator = torch.Generator(device=x.device).manual_seed(self.t * 131 + k)
        if k % 2 == 1:
            x = x.flip(-1)
        shift = int(torch.randint(-2, 3, (1,), generator=generator, device=x.device))
        x = torch.roll(x, shifts=shift, dims=-1)
        noise = 0.01 * torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
        return (x + noise).clamp(0, 1)

    def probe(self, x):
        with torch.no_grad():
            return F.softmax(self.teacher(x), 1)

    def step(self, x):
        with torch.no_grad():
            teacher_probs = F.softmax(self.teacher(x), 1)
            if float(teacher_probs.max(1).values.mean()) < self.threshold:
                stacked = [teacher_probs] + [F.softmax(self.teacher(self._augment(x, k)), 1) for k in range(self.augmentations)]
                teacher_probs = torch.stack(stacked).mean(0)
        logits = self.model(x)
        loss = -(teacher_probs * F.log_softmax(logits, 1)).sum(1).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        with torch.no_grad():
            for tp, sp in zip(self.teacher.parameters(), self.model.parameters()):
                tp.mul_(self.alpha).add_((1 - self.alpha) * sp)
            generator = torch.Generator(device=x.device).manual_seed(self.t * 7919 + 1)
            for name, parameter in self.model.named_parameters():
                mask = (torch.rand(parameter.shape, generator=generator, device=x.device) < self.restore).to(parameter.dtype)
                parameter.mul_(1 - mask).add_(mask * self.reference[name])
        self.t += 1
        return teacher_probs


class T3AStylePolicy(Policy):
    """Prototype-based classifier adjustment on frozen features (T3A-inspired)."""

    name = "t3a_style"

    def __init__(self, source, config, device):
        super().__init__(source, config, device)
        self.model.eval()
        self.support_size = int(config["t3a_support"])
        self._configure()

    def _configure(self) -> None:
        weight = F.normalize(self.model.classifier.weight.detach(), dim=1)
        self.initial_prototypes = weight.detach().clone()
        self.supports = [[weight[k]] for k in range(self.num_classes)]
        self.support_entropy = [[0.0] for _ in range(self.num_classes)]
        self.prototype_candidates = 0
        self.prototype_replacements = 0

    def reset(self) -> None:
        super().reset()
        self.model.eval()
        self._configure()

    def _prototypes(self) -> torch.Tensor:
        return torch.stack([torch.stack(s).mean(0) for s in self.supports])

    def _logits(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(features, dim=1) @ self._prototypes().T

    def probe(self, x):
        with torch.no_grad():
            _, features = self.model(x, return_features=True)
            return F.softmax(self._logits(features), 1)

    def step(self, x):
        with torch.no_grad():
            _, features = self.model(x, return_features=True)
            z = F.normalize(features, dim=1)
            logits = self._logits(features)
            probabilities = F.softmax(logits, 1)
            entropy = _entropy(probabilities)
            prediction = logits.argmax(1)
            for i in range(len(z)):
                k = int(prediction[i])
                self.prototype_candidates += 1
                self.supports[k].append(z[i])
                self.support_entropy[k].append(float(entropy[i]))
                if len(self.supports[k]) > self.support_size:
                    order = np.argsort(self.support_entropy[k])[: self.support_size]
                    if len(self.supports[k]) - 1 in order:
                        self.prototype_replacements += 1
                    self.supports[k] = [self.supports[k][j] for j in order]
                    self.support_entropy[k] = [self.support_entropy[k][j] for j in order]
        self.t += 1
        return probabilities


def make_policy(name: str, source: nn.Module, config: dict[str, Any], device: torch.device) -> Policy:
    if name == "source":
        return SourcePolicy(source, config, device)
    if name == "bn_adapt":
        return BNAdaptPolicy(source, config, device)
    if name in {"tent", "tent_episodic", "sar", "eata_style", "rdumb_style", "anchor_reset"}:
        return TentFamilyPolicy(source, config, device, name)
    if name == "cotta_style":
        return CottaStylePolicy(source, config, device)
    if name == "t3a_style":
        return T3AStylePolicy(source, config, device)
    raise ValueError(f"Unknown vision policy: {name}")


# --------------------------------------------------------------------------- streams
def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_memory_mib(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**20
    return float("nan")


def probe_performance(policy: Policy, probe: TensorDataset, device: torch.device, batch_size: int) -> float:
    correct = total = 0
    for x, y in DataLoader(probe, batch_size=batch_size):
        probabilities = policy.probe(x.to(device))
        correct += int((probabilities.argmax(1).cpu() == y).sum())
        total += len(y)
    return correct / max(total, 1)


@contextlib.contextmanager
def frozen_batch_statistics(policy: Policy):
    """Evaluate a clean probe with stored source BatchNorm statistics.

    Adaptation policies disable running-statistic tracking for their stream
    predictions.  Their original running buffers remain available, allowing a
    second probe that isolates persistent parameter/prototype change from the
    transductive effect of the current probe batch.  Module flags are restored
    exactly after evaluation.
    """
    roots = [policy.model]
    teacher = getattr(policy, "teacher", None)
    if teacher is not None:
        roots.append(teacher)
    states: list[tuple[nn.Module, bool, bool | None]] = []
    seen: set[int] = set()
    for root in roots:
        for module in root.modules():
            if id(module) in seen:
                continue
            seen.add(id(module))
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                states.append((module, module.training, module.track_running_stats))
                module.track_running_stats = True
                module.eval()
    try:
        yield
    finally:
        for module, training, tracking in states:
            module.track_running_stats = tracking
            module.train(training)


def frozen_bn_probe_performance(policy: Policy, probe: TensorDataset, device: torch.device, batch_size: int) -> float:
    with frozen_batch_statistics(policy):
        return probe_performance(policy, probe, device, batch_size)


def policy_diagnostics(policy: Policy) -> dict[str, float]:
    if not isinstance(policy, T3AStylePolicy):
        return {
            "prototype_candidates": float("nan"),
            "prototype_retained": float("nan"),
            "prototype_replacements": float("nan"),
            "prototype_drift": float("nan"),
        }
    prototypes = F.normalize(policy._prototypes().detach(), dim=1)
    drift = 1.0 - (prototypes * policy.initial_prototypes).sum(1)
    return {
        "prototype_candidates": float(policy.prototype_candidates),
        "prototype_retained": float(sum(max(len(s) - 1, 0) for s in policy.supports)),
        "prototype_replacements": float(policy.prototype_replacements),
        "prototype_drift": float(drift.mean().item()),
    }


def run_vision_stream(
    source: nn.Module,
    pool: TensorDataset,
    probe: TensorDataset,
    policy_name: str,
    scenario: dict[str, Any],
    seed: int,
    config: dict[str, Any],
    device: torch.device,
) -> pd.DataFrame:
    from .common import severity_schedule

    sseed = stream_seed(seed, scenario, config)
    set_seed(sseed)
    total = int(config["stream_batches"])
    batch_size = int(config["batch_size"])
    onset, release, period, ramp = (int(config[k]) for k in ("onset", "release", "period", "ramp_length"))
    probe_interval = int(config["probe_interval"])
    indices = np.random.default_rng(sseed).integers(0, len(pool), size=total * batch_size)
    x_all, y_all = pool.tensors
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    policy = make_policy(policy_name, source, config, device)
    probe_start = probe_performance(policy, probe, device, batch_size)
    probe_start_frozen_bn = frozen_bn_probe_performance(policy, probe, device, batch_size)
    rows: list[dict[str, Any]] = []
    for t in range(total):
        severity = severity_schedule(t, scenario["shape"], scenario["severity"], onset, release, period, ramp)
        selection = torch.from_numpy(indices[t * batch_size : (t + 1) * batch_size])
        x, y = x_all[selection].to(device), y_all[selection]
        x = perturb_images(x, severity, scenario["family"], sseed, t)
        _synchronize(device)
        start = time.perf_counter()
        probabilities = policy.step(x)
        _synchronize(device)
        elapsed = time.perf_counter() - start
        probs = probabilities.detach().cpu().numpy()
        labels = y.numpy()
        accuracy = float((probs.argmax(1) == labels).mean())
        ece = expected_calibration_error(labels, probs)
        probe_value = float("nan")
        probe_frozen_bn_value = float("nan")
        if (t + 1) % probe_interval == 0 or t == total - 1:
            probe_value = probe_performance(policy, probe, device, batch_size)
            probe_frozen_bn_value = frozen_bn_probe_performance(policy, probe, device, batch_size)
        diagnostics = policy_diagnostics(policy)
        rows.append(
            {
                "t": t,
                "severity": severity,
                "performance": accuracy,
                "calibration": ece,
                "batch_seconds": elapsed,
                "peak_memory_mib": _peak_memory_mib(device),
                "probe_performance": probe_value,
                "probe_start": probe_start,
                "probe_performance_frozen_bn": probe_frozen_bn_value,
                "probe_start_frozen_bn": probe_start_frozen_bn,
                "mean_entropy": float(-(probs * np.log(np.clip(probs, 1e-8, None))).sum(1).mean()),
                "resets": policy.resets,
                "domain": "vision",
                "method": policy_name,
                "family": scenario["family"],
                "severity_max": scenario["severity"],
                "shape": scenario["shape"],
                "seed": seed,
                "stream_seed": sseed,
                "onset": onset,
                "release": release,
                "period": period,
                **diagnostics,
            }
        )
    return pd.DataFrame(rows)
