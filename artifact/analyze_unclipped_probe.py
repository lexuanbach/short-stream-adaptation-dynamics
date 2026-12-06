#!/usr/bin/env python3
"""Analyze registered unclipped forecasting clean-probe measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


CONTRASTS = [
    ("eg_ensemble", "frozen"),
    ("ogd_replay", "frozen"),
    ("ogd_replay", "ogd_periodic_reset"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def interval(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2 or np.isclose(values.std(ddof=1), 0.0):
        return mean, mean, mean
    half = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean - half, mean + half


def escape(value: str) -> str:
    return value.replace("_", "\\_")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("Refusing to overwrite non-empty output")
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    sources = []
    for path in sorted(args.result.glob("shard-*/traces/*.csv")) + sorted(args.result.glob("traces/*.csv")):
        frame = pd.read_csv(path)
        final = frame.loc[frame.probe_mse.notna()].iloc[-1]
        metadata = frame.iloc[0]
        native_ratio = float(np.log(final.probe_mse / metadata.probe_start_mse))
        source_ratio = float(
            np.log(final.probe_mse_source_statistics / metadata.probe_start_mse_source_statistics)
        )
        rows.append({
            "method": metadata.method,
            "seed": int(metadata.seed),
            "family": metadata.family,
            "severity": float(metadata.severity_max),
            "shape": metadata["shape"],
            "native_start_mse": float(metadata.probe_start_mse),
            "native_final_mse": float(final.probe_mse),
            "native_log_mse_ratio": native_ratio,
            "source_start_mse": float(metadata.probe_start_mse_source_statistics),
            "source_final_mse": float(final.probe_mse_source_statistics),
            "source_log_mse_ratio": source_ratio,
        })
        sources.append({"trace": str(path.resolve()), "sha256": sha256(path)})

    streams = pd.DataFrame(rows)
    expected = {"frozen", "eg_ensemble", "ogd_replay", "ogd_periodic_reset"}
    if set(streams.method) != expected:
        raise RuntimeError(f"Unexpected policy set: {sorted(streams.method.unique())}")
    streams.to_csv(args.output / "unclipped_probe_per_stream.csv", index=False)
    seed_means = streams.groupby(["seed", "method"], as_index=False).mean(numeric_only=True)
    seed_means.to_csv(args.output / "unclipped_probe_seed_means.csv", index=False)

    method_rows = []
    for method, block in seed_means.groupby("method", sort=True):
        point, low, high = interval(block.native_log_mse_ratio.to_numpy())
        method_rows.append({
            "method": method,
            "start_mse": float(block.native_start_mse.mean()),
            "final_mse": float(block.native_final_mse.mean()),
            "log_mse_ratio": point,
            "ci_low": low,
            "ci_high": high,
        })
    methods = pd.DataFrame(method_rows)
    methods.to_csv(args.output / "unclipped_probe_method_summary.csv", index=False)

    paired = seed_means.pivot(index="seed", columns="method", values="native_log_mse_ratio")
    contrast_rows = []
    for method_a, method_b in CONTRASTS:
        values = (paired[method_a] - paired[method_b]).to_numpy()
        point, low, high = interval(values)
        contrast_rows.append({
            "method_a": method_a,
            "method_b": method_b,
            "delta_log_mse_ratio": point,
            "ci_low": low,
            "ci_high": high,
            "direction_corroborated": bool(low > 0),
        })
    contrasts = pd.DataFrame(contrast_rows)
    contrasts.to_csv(args.output / "unclipped_probe_contrasts.csv", index=False)

    lines = [
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "Contrast & $\\Delta\\log(\\mathrm{MSE}_{J}/\\mathrm{MSE}_{0})$ & 95\\% CI \\\\",
        "\\midrule",
    ]
    for row in contrasts.itertuples():
        label = f"{escape(row.method_a)} $-$ {escape(row.method_b)}"
        lines.append(f"{label} & {row.delta_log_mse_ratio:.3f} & [{row.ci_low:.3f}, {row.ci_high:.3f}] \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    (args.output / "unclipped_probe_contrasts.tex").write_text("\n".join(lines) + "\n")

    executed = args.output / "executed_analysis.py"
    shutil.copy2(Path(__file__).resolve(), executed)
    summary = {
        "status": "complete",
        "result": str(args.result.resolve()),
        "streams": int(len(streams)),
        "seeds": sorted(int(value) for value in streams.seed.unique()),
        "primary_quantity": "log(final probe MSE / initial probe MSE)",
        "trace_manifest": sources,
        "executed_analysis_sha256": sha256(executed),
    }
    (args.output / "analysis_sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "trace_manifest"}, indent=2))


if __name__ == "__main__":
    main()
