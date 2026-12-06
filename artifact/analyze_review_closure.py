#!/usr/bin/env python3
"""Reviewer-requested estimands from immutable P4 traces."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import kendalltau, t

from dynabench.common import file_sha256


ALIASES = {"anchor_reset", "tent_episodic"}


def collect(directory: Path) -> tuple[pd.DataFrame, dict, list[dict]]:
    config = yaml.safe_load((directory / "resolved_config.yaml").read_text())
    ledgers = sorted(directory.glob("run_ledger.csv")) + sorted(directory.glob("shard-*/run_ledger.csv"))
    frames, sources = [], []
    for ledger_path in ledgers:
        ledger = pd.read_csv(ledger_path)
        for row in ledger.itertuples():
            path = ledger_path.parent / "traces" / row.trace_file
            observed = file_sha256(path)
            if observed != row.trace_sha256:
                raise RuntimeError(f"digest mismatch: {path}")
            frames.append(pd.read_csv(path))
            sources.append({"path": str(path.resolve()), "sha256": observed})
    return pd.concat(frames, ignore_index=True), config, sources


def t_interval(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    point = float(values.mean())
    if len(values) < 2 or np.std(values, ddof=1) == 0:
        return point, point, point
    radius = float(t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values)))
    return point, point - radius, point + radius


def per_stream(trace: pd.DataFrame, config: dict) -> dict:
    trace = trace.sort_values("t")
    p = trace.performance.to_numpy(float)
    onset = int(config["onset"])
    window = int(config["pre_window"])
    pre = float(np.mean(p[onset - window:onset]))
    deficit = pre - p
    impact = float(np.mean(deficit[onset:onset + 2]))
    shape = str(trace["shape"].iloc[0])
    if shape == "pulse":
        stop = int(config["release"])
    elif shape == "recurring":
        stop = onset + int(config["period"])
    else:
        stop = len(p)
    smooth = np.array([np.mean(deficit[max(onset, index - 2):index + 1]) for index in range(onset, stop)])
    no_impact = impact <= 0.01
    crossing = None
    if not no_impact:
        below = smooth <= impact / 2
        for local in range(2, max(2, len(below) - 2)):
            if bool(np.all(below[local:local + 3])):
                crossing = local
                break
    return {
        "domain": trace.domain.iloc[0],
        "method": trace.method.iloc[0],
        "family": trace.family.iloc[0],
        "severity_max": trace.severity_max.iloc[0],
        "shape": shape,
        "seed": int(trace.seed.iloc[0]),
        "cluster": f"seed{int(trace.seed.iloc[0])}-{trace.family.iloc[0]}-s{float(trace.severity_max.iloc[0]):g}-{shape}",
        "p_pre": pre,
        "sustained_t50": float(stop - onset if crossing is None else crossing),
        "no_impact": no_impact,
        "censored": crossing is None and not no_impact,
        "performance": float(np.mean(p)),
        "safety_regret": float(np.maximum(0, pre - 0.1 - p).sum()),
    }


def seed_method_table(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (domain, method), block in metrics[~metrics.method.isin(ALIASES)].groupby(["domain", "method"]):
        seed = block.groupby("seed").mean(numeric_only=True)
        row = {"domain": domain, "method": method, "n_seeds": len(seed)}
        for column in ("performance", "safety_regret"):
            point, low, high = t_interval(seed[column].to_numpy())
            row.update({column: point, f"{column}_low": low, f"{column}_high": high})
        rows.append(row)
    return pd.DataFrame(rows)


def mutually_measurable(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for domain, domain_frame in metrics[~metrics.method.isin(ALIASES)].groupby("domain"):
        methods = sorted(domain_frame.method.unique())
        for i, a in enumerate(methods):
            for b in methods[i + 1:]:
                left = domain_frame[domain_frame.method.eq(a)].set_index("cluster")
                right = domain_frame[domain_frame.method.eq(b)].set_index("cluster")
                joined = left[["seed", "performance", "sustained_t50", "no_impact", "censored"]].join(
                    right[["performance", "sustained_t50", "no_impact", "censored"]], lsuffix="_a", rsuffix="_b"
                )
                valid = joined[(~joined.no_impact_a) & (~joined.no_impact_b) & (~joined.censored_a) & (~joined.censored_b)]
                if valid.empty:
                    continue
                seed_delta = valid.assign(delta=valid.sustained_t50_a - valid.sustained_t50_b).groupby("seed").delta.mean()
                point, low, high = t_interval(seed_delta.to_numpy())
                rows.append({"domain": domain, "method_a": a, "method_b": b, "contributing_pairs": len(valid), "contributing_seeds": len(seed_delta), "delta_sustained_t50": point, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def fixed_floor(traces: pd.DataFrame, configs: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["domain", "method", "family", "severity_max", "shape", "seed"]
    rows = []
    pre_rows = []
    for values, block in traces.groupby(keys, sort=False):
        domain, method, family, severity, shape, seed = values
        onset = int(configs[domain]["onset"])
        window = int(configs[domain]["pre_window"])
        p = block.sort_values("t").performance.to_numpy(float)
        pre_rows.append({"domain": domain, "method": method, "family": family, "severity_max": severity, "shape": shape, "seed": seed, "reference_pre": float(np.mean(p[onset-window:onset]))})
    pre = pd.DataFrame(pre_rows)
    reference = {"vision": "source", "forecasting": "frozen"}
    ref = pre[pre.apply(lambda row: row.method == reference[row.domain], axis=1)].set_index(["domain", "family", "severity_max", "shape", "seed"]).reference_pre
    for values, block in traces.groupby(keys, sort=False):
        domain, method, family, severity, shape, seed = values
        if method in ALIASES:
            continue
        floor = float(ref.loc[(domain, family, severity, shape, seed)]) - 0.1
        rows.append({"domain": domain, "method": method, "seed": seed, "cluster": f"seed{seed}-{family}-s{float(severity):g}-{shape}", "performance": float(block.performance.mean()), "fixed_floor_regret": float(np.maximum(0, floor - block.performance.to_numpy(float)).sum())})
    values = pd.DataFrame(rows)
    summaries = []
    for (domain, method), block in values.groupby(["domain", "method"]):
        summaries.append({"domain": domain, "method": method, "performance": block.performance.mean(), "fixed_floor_regret": block.fixed_floor_regret.mean()})
    summary = pd.DataFrame(summaries)
    ranks = []
    for domain, block in summary.groupby("domain"):
        tau = kendalltau(block.performance, -block.fixed_floor_regret).statistic
        ranks.append({"domain": domain, "policies": len(block), "kendall_tau_b": float(tau)})
    return summary, pd.DataFrame(ranks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--forecasting", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise RuntimeError("Refusing to overwrite non-empty output")
    args.output.mkdir(parents=True, exist_ok=True)
    traces, configs, sources, rows = [], {}, [], []
    for domain, directory in (("vision", args.vision), ("forecasting", args.forecasting)):
        frame, config, current_sources = collect(directory)
        traces.append(frame)
        configs[domain] = config
        sources.extend(current_sources)
        for _, trace in frame.groupby(["method", "family", "severity_max", "shape", "seed"], sort=False):
            rows.append(per_stream(trace, config))
    trace_frame = pd.concat(traces, ignore_index=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.output / "sustained_metrics_per_stream.csv", index=False)
    seed_method_table(metrics).to_csv(args.output / "seed_primary_methods.csv", index=False)
    mutually_measurable(metrics).to_csv(args.output / "mutually_measurable_t50.csv", index=False)
    floors, ranks = fixed_floor(trace_frame, configs)
    floors.to_csv(args.output / "fixed_floor_methods.csv", index=False)
    ranks.to_csv(args.output / "fixed_floor_rank_agreement.csv", index=False)
    executed = args.output / "executed_analysis.py"
    shutil.copy2(Path(__file__).resolve(), executed)
    h = hashlib.sha256(executed.read_bytes()).hexdigest()
    (args.output / "summary.json").write_text(json.dumps({"status": "complete", "source_trace_count": len(sources), "executed_analysis_sha256": h, "source_digest_chain_sha256": hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()}, indent=2) + "\n")


if __name__ == "__main__":
    main()
