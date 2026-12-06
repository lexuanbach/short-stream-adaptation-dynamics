#!/usr/bin/env python3
"""Summarize native and source-statistics clean probes from immutable traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def interval(values: pd.Series) -> tuple[float, float, float]:
    array = values.to_numpy(float)
    mean = float(array.mean())
    if len(array) < 2 or np.isclose(array.std(ddof=1), 0.0):
        return mean, mean, mean
    half = float(t.ppf(0.975, len(array) - 1) * array.std(ddof=1) / np.sqrt(len(array)))
    return mean, mean - half, mean + half


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("Refusing to overwrite non-empty output")
    args.output.mkdir(parents=True, exist_ok=True)

    artifact_root = Path(__file__).resolve().parent
    rows = []
    trace_hashes = []
    for path in sorted(args.result.glob("shard-*/traces/*.csv")):
        frame = pd.read_csv(path)
        metadata = frame.iloc[0]
        values = {}
        for column in (
            "probe_start",
            "probe_performance",
            "probe_start_source_statistics",
            "probe_performance_source_statistics",
        ):
            observed = frame[column].dropna()
            if observed.empty:
                raise RuntimeError(f"Missing {column} in {path}")
            values[column] = float(observed.iloc[-1])
        rows.append(
            {
                "method": metadata.method,
                "seed": int(metadata.seed),
                "family": metadata.family,
                "severity": float(metadata.severity_max),
                "shape": metadata["shape"],
                "native_g0": values["probe_start"],
                "native_gJ": values["probe_performance"],
                "native_F": values["probe_start"] - values["probe_performance"],
                "source_g0": values["probe_start_source_statistics"],
                "source_gJ": values["probe_performance_source_statistics"],
                "source_F": values["probe_start_source_statistics"]
                - values["probe_performance_source_statistics"],
            }
        )
        trace_hashes.append(
            {
                "trace": str(path.resolve().relative_to(artifact_root)),
                "sha256": sha256(path),
            }
        )

    traces = pd.DataFrame(rows)
    traces.to_csv(args.output / "probe_per_stream.csv", index=False)
    seed_means = traces.groupby(["method", "seed"], as_index=False).mean(numeric_only=True)
    seed_means.to_csv(args.output / "probe_seed_means.csv", index=False)

    records = []
    for method, group in seed_means.groupby("method", sort=True):
        source_rows = traces[traces.method.eq(method)]
        native = interval(group.native_F)
        source = interval(group.source_F)
        records.append(
            {
                "method": method,
                "n_seeds": len(group),
                "native_g0": float(group.native_g0.mean()),
                "native_gJ": float(group.native_gJ.mean()),
                "native_F": native[0],
                "native_ci_low": native[1],
                "native_ci_high": native[2],
                "source_g0": float(group.source_g0.mean()),
                "source_gJ": float(group.source_gJ.mean()),
                "source_F": source[0],
                "source_ci_low": source[1],
                "source_ci_high": source[2],
                "native_clip_fraction": float((source_rows.native_gJ <= -0.999999).mean()),
                "source_clip_fraction": float((source_rows.source_gJ <= -0.999999).mean()),
            }
        )
    pd.DataFrame(records).to_csv(args.output / "probe_method_summary.csv", index=False)
    (args.output / "analysis_sources.json").write_text(json.dumps(trace_hashes, indent=2) + "\n")

    executed = args.output / "executed_analysis.py"
    shutil.copy2(Path(__file__).resolve(), executed)
    summary = {
        "status": "complete",
        "result": str(args.result.resolve()),
        "traces": len(traces),
        "seeds": sorted(int(value) for value in traces.seed.unique()),
        "probe_performance_clip_floor": -1.0,
        "trace_manifest": trace_hashes,
        "executed_analysis_sha256": sha256(executed),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "trace_manifest"}, indent=2))


if __name__ == "__main__":
    main()
