"""Supplemental analyses registered in 2026-09-04-fable-closure.md.

This script never modifies the principal r2 outputs.  It verifies every input
trace, writes a new provenance-bound directory, and produces the tables used by
the manuscript's dependence, frozen-probe, and distinct-policy analyses.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dynabench.analysis import bootstrap_summary, detectable_effects, halflife_strata, per_trace_metrics
from dynabench.common import canonical_hash, file_sha256


ALIASES = {"tent_episodic": "bn_adapt", "anchor_reset": "tent"}
CONTRASTS = [
    ("eg_ensemble", "frozen"),
    ("ogd_replay", "frozen"),
    ("ogd_replay", "ogd_periodic_reset"),
]


def read_config(path: Path) -> dict:
    with path.open() as handle:
        return yaml.safe_load(handle)


def collect_verified(result: Path) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    ledgers = sorted(result.glob("run_ledger.csv")) + sorted(result.glob("shard-*/run_ledger.csv"))
    if not ledgers:
        raise FileNotFoundError(f"No ledger under {result}")
    frames: list[pd.DataFrame] = []
    sources: list[dict[str, str]] = []
    for ledger_path in ledgers:
        ledger = pd.read_csv(ledger_path)
        for row in ledger.itertuples():
            trace = ledger_path.parent / "traces" / row.trace_file
            digest = file_sha256(trace)
            if digest != row.trace_sha256:
                raise RuntimeError(f"Trace digest mismatch: {trace}")
            frames.append(pd.read_csv(trace))
            sources.append({"trace": str(trace), "sha256": digest})
    return pd.concat(frames, ignore_index=True), sources


def cluster_interval(values: np.ndarray, draws: int, rng: np.random.Generator) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    point = float(values.mean())
    samples = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return point, float(lo), float(hi)


def frozen_probe_analysis(traces: pd.DataFrame, config: dict, draws: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    keys = ["method", "family", "severity_max", "shape", "seed"]
    rows = []
    diagnostic_rows = []
    for values, frame in traces.groupby(keys, sort=True):
        frame = frame.sort_values("t")
        native = frame["probe_performance"].dropna()
        frozen = frame["probe_performance_frozen_bn"].dropna()
        if native.empty or frozen.empty:
            raise RuntimeError(f"Missing scheduled probe for {values}")
        method, family, severity, shape, seed = values
        cluster = f"seed{seed}-{family}-s{severity:g}-{shape}"
        rows.append({
            "cluster": cluster,
            "method": method,
            "native_forgetting": float(frame["probe_start"].iloc[0] - native.iloc[-1]),
            "frozen_bn_forgetting": float(frame["probe_start_frozen_bn"].iloc[0] - frozen.iloc[-1]),
            "probe_mode_gap": float(frozen.iloc[-1] - native.iloc[-1]),
        })
        if method == "t3a_style":
            final = frame.iloc[-1]
            diagnostic_rows.append({
                "cluster": cluster,
                "prototype_candidates": float(final["prototype_candidates"]),
                "prototype_retained": float(final["prototype_retained"]),
                "prototype_replacements": float(final["prototype_replacements"]),
                "prototype_drift": float(final["prototype_drift"]),
            })
    per_trace = pd.DataFrame(rows)
    summaries = []
    for method, frame in per_trace.groupby("method"):
        record = {"method": method, "clusters": len(frame)}
        for column in ("native_forgetting", "frozen_bn_forgetting", "probe_mode_gap"):
            point, lo, hi = cluster_interval(frame[column].to_numpy(), draws, rng)
            record[column] = point
            record[f"{column}_lo"] = lo
            record[f"{column}_hi"] = hi
        summaries.append(record)
    metrics = per_trace_metrics(traces, config)
    strata = halflife_strata(metrics)
    return pd.DataFrame(summaries), pd.DataFrame(diagnostic_rows), strata


def principal_overlap(traces: pd.DataFrame, config: dict, principal_metrics: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    rows = []
    keys = ["seed", "family", "severity_max", "shape"]
    for values, frame in traces.groupby(keys, sort=True):
        first = frame.iloc[0]
        seed, family, severity, shape = values
        cluster = f"seed{seed}-{family}-s{severity:g}-{shape}"
        stream_seed = int(first["stream_seed"])
        pool_rows = int(config["series_rows"] * (1.0 - float(config["source_fraction"])))
        available = pool_rows - int(config["lookback"]) - int(config["horizon"]) + 1
        needed = int(config["stream_batches"]) * int(config["batch_size"])
        offset = int(np.random.default_rng(stream_seed).integers(0, available - needed + 1))
        rows.append({"cluster": cluster, "seed": int(seed), "stream_seed": stream_seed, "offset": offset})
    offsets = pd.DataFrame(rows).drop_duplicates("cluster").sort_values("offset")
    needed = int(config["stream_batches"]) * int(config["batch_size"])
    overlaps = np.array([
        max(0, needed - abs(int(a) - int(b))) / needed
        for a, b in itertools.combinations(offsets["offset"], 2)
    ])
    report = {
        "clusters": int(len(offsets)),
        "unique_offsets": int(offsets["offset"].nunique()),
        "offset_min": int(offsets["offset"].min()),
        "offset_max": int(offsets["offset"].max()),
        "segment_window_starts": needed,
        "pairs": int(len(overlaps)),
        "fraction_with_overlap": float(np.mean(overlaps > 0)),
        "mean_overlap_fraction": float(np.mean(overlaps)),
        "median_overlap_fraction": float(np.median(overlaps)),
        "q90_overlap_fraction": float(np.quantile(overlaps, 0.9)),
        "maximum_overlap_fraction": float(np.max(overlaps)),
    }
    metric_frame = principal_metrics[principal_metrics["domain"] == "forecasting"]
    strata_rows = []
    for method_a, method_b in CONTRASTS:
        a = metric_frame[metric_frame["method"] == method_a].set_index("cluster")
        b = metric_frame[metric_frame["method"] == method_b].set_index("cluster")
        joined = offsets.set_index("cluster").join(a[["auc", "forgetting"]] - b[["auc", "forgetting"]], how="inner")
        joined["offset_stratum"] = pd.qcut(joined["offset"], 5, labels=False, duplicates="drop")
        for stratum, block in joined.groupby("offset_stratum"):
            strata_rows.append({
                "method_a": method_a,
                "method_b": method_b,
                "offset_stratum": int(stratum) + 1,
                "offset_min": int(block["offset"].min()),
                "offset_max": int(block["offset"].max()),
                "clusters": int(len(block)),
                "delta_mean_performance": float(block["auc"].mean()),
                "delta_forgetting": float(block["forgetting"].mean()),
            })
    return report, pd.DataFrame(strata_rows)


def nonoverlap_analysis(traces: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict]:
    metrics = per_trace_metrics(traces, config)
    rows = []
    for segment, block in metrics.groupby("seed"):
        means = block.groupby("method")[["auc", "forgetting"]].mean()
        offset = int(traces[traces["seed"] == segment]["stream_offset"].iloc[0])
        for method_a, method_b in CONTRASTS:
            rows.append({
                "segment": int(segment),
                "offset": offset,
                "method_a": method_a,
                "method_b": method_b,
                "delta_mean_performance": float(means.loc[method_a, "auc"] - means.loc[method_b, "auc"]),
                "delta_forgetting": float(means.loc[method_a, "forgetting"] - means.loc[method_b, "forgetting"]),
            })
    table = pd.DataFrame(rows)
    passed = bool(((table["delta_mean_performance"] > 0) & (table["delta_forgetting"] > 0)).all())
    return table, {"directional_replication_passed": passed, "segments": int(table["segment"].nunique())}


def distinct_policy_analysis(principal_metrics: pd.DataFrame, draws: int, seed: int) -> dict[str, pd.DataFrame]:
    vision = principal_metrics[principal_metrics["domain"] == "vision"].copy()
    vision = vision[~vision["method"].isin(ALIASES)]
    summary = bootstrap_summary(vision, draws, seed)
    effects = detectable_effects(vision, ["auc", "safety_regret", "t50", "hysteresis"])
    return {**summary, "detectable_effects": effects}


def esc(value: str) -> str:
    return value.replace("_", "\\_")


def render_tables(output: Path, probe: pd.DataFrame, t3a: pd.DataFrame, clock_strata: pd.DataFrame, overlap: dict, strata: pd.DataFrame, nonoverlap: pd.DataFrame, distinct: dict[str, pd.DataFrame], fixed_strata: pd.DataFrame, fixed_pairs: pd.DataFrame, coverage: pd.DataFrame) -> None:
    folder = output / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    row_end = r" \\"

    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule", "Policy & $\\bar p$ & $O$ & $R^{\\mathrm{safe}}$ & $C$ & $K$ (ms)" + row_end, "\\midrule"]
    for r in distinct["methods"].sort_values("auc", ascending=False).itertuples():
        lines.append(f"{esc(r.method)} & {r.auc:.3f} & {r.overshoot:.3f} & {r.safety_regret:.2f} & {r.calibration_drift:.3f} & {1000*r.cost_seconds:.1f}" + row_end)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / "distinct_vision_metrics.tex").write_text("\n".join(lines) + "\n")

    lines = ["\\begin{tabular}{llrr}", "\\toprule", "Metric & Unit & $n$ & Detectable difference" + row_end, "\\midrule"]
    for r in distinct["detectable_effects"].itertuples():
        digits = 4 if r.metric in {"auc", "hysteresis"} else 2
        lines.append(f"{esc(r.metric)} & {r.unit} & {r.n} & {r.detectable_difference:.{digits}f}" + row_end)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / "distinct_vision_power.tex").write_text("\n".join(lines) + "\n")

    lines = ["\\begin{tabular}{lrrr}", "\\toprule", "Policy & Native $F$ [95\\% CI] & Frozen-BN $F$ [95\\% CI] & Final probe gap [95\\% CI] \\\\", "\\midrule"]
    for r in probe.itertuples():
        lines.append(f"{esc(r.method)} & {r.native_forgetting:.3f} [{r.native_forgetting_lo:.3f}, {r.native_forgetting_hi:.3f}] & {r.frozen_bn_forgetting:.3f} [{r.frozen_bn_forgetting_lo:.3f}, {r.frozen_bn_forgetting_hi:.3f}] & {r.probe_mode_gap:.3f} [{r.probe_mode_gap_lo:.3f}, {r.probe_mode_gap_hi:.3f}]" + row_end)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / "frozen_bn_probe.tex").write_text("\n".join(lines) + "\n")

    if not t3a.empty:
        means = t3a.drop(columns="cluster").mean()
        ranges = t3a.drop(columns="cluster").agg(["min", "max"])
        lines = ["\\begin{tabular}{lrr}", "\\toprule", "Diagnostic & Mean & Range across streams \\\\", "\\midrule"]
        for c, label in [("prototype_candidates", "Pseudo-support candidates"), ("prototype_retained", "Retained pseudo-supports"), ("prototype_replacements", "Retained capacity replacements"), ("prototype_drift", "Mean prototype cosine drift")]:
            digits = 4 if c == "prototype_drift" else 1
            lines.append(f"{label} & {means[c]:.{digits}f} & [{ranges.loc['min', c]:.{digits}f}, {ranges.loc['max', c]:.{digits}f}]" + row_end)
        lines += ["\\bottomrule", "\\end{tabular}"]
        (folder / "t3a_diagnostics.tex").write_text("\n".join(lines) + "\n")

    lines = ["\\begin{tabular}{lr}", "\\toprule", "Quantity & Value \\\\", "\\midrule",
             f"Unique offsets / clusters & {overlap['unique_offsets']} / {overlap['clusters']}" + row_end,
             f"Observed offset range & {overlap['offset_min']} to {overlap['offset_max']}" + row_end,
             f"Pairs with any overlap & {100*overlap['fraction_with_overlap']:.1f}\\%" + row_end,
             f"Mean pairwise overlap & {100*overlap['mean_overlap_fraction']:.1f}\\%" + row_end,
             f"Median pairwise overlap & {100*overlap['median_overlap_fraction']:.1f}\\%" + row_end,
             f"90th-percentile overlap & {100*overlap['q90_overlap_fraction']:.1f}\\%" + row_end,
             "\\bottomrule", "\\end{tabular}"]
    (folder / "etth1_overlap.tex").write_text("\n".join(lines) + "\n")

    lines = ["\\begin{tabular}{llrrr}", "\\toprule", "Contrast & Offset stratum & Offset range & $\\Delta\\bar p$ & $\\Delta F$ \\\\", "\\midrule"]
    for r in strata.itertuples():
        lines.append(f"{esc(r.method_a)} vs {esc(r.method_b)} & {r.offset_stratum} & {r.offset_min} to {r.offset_max} & {r.delta_mean_performance:.3f} & {r.delta_forgetting:.3f}" + row_end)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / "offset_strata.tex").write_text("\n".join(lines) + "\n")

    lines = ["\\begin{tabular}{rllrr}", "\\toprule", "Segment & Offset & Contrast & $\\Delta\\bar p$ & $\\Delta F$ \\\\", "\\midrule"]
    for r in nonoverlap.itertuples():
        lines.append(f"{r.segment + 1} & {r.offset} & {esc(r.method_a)} vs {esc(r.method_b)} & {r.delta_mean_performance:.3f} & {r.delta_forgetting:.3f}" + row_end)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / "nonoverlap_replication.tex").write_text("\n".join(lines) + "\n")

    pairs = distinct["pairs"]
    reversals = pairs[pairs["reversal_safety_regret"] | pairs["reversal_t50"]]
    lines = ["\\begin{tabular}{llrrl}", "\\toprule", "Policy a & Policy b & $\\Delta\\bar p$ [95\\% CI] & $\\Delta T_{50}$ [95\\% CI] & Screen \\\\", "\\midrule"]
    for r in reversals.itertuples():
        label = "half-life" if r.reversal_t50 else "safety regret"
        lines.append(f"{esc(r.method_a)} & {esc(r.method_b)} & {r.delta_auc:.6f} [{r.delta_auc_lo:.6f}, {r.delta_auc_hi:.6f}] & {r.delta_t50:.2f} [{r.delta_t50_lo:.2f}, {r.delta_t50_hi:.2f}] & {label}" + row_end)
    if reversals.empty:
        lines.append("\\multicolumn{5}{c}{No distinct-policy pair meets the screen}" + row_end)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / "distinct_policy_screen.tex").write_text("\n".join(lines) + "\n")

    lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "Policy & No impact & Censored / measurable & Recovered / all & Median $T_{50}$ (IQR) \\\\ ", "\\midrule"]
    for r in clock_strata.itertuples():
        if np.isfinite(r.median_t50_recovered):
            recovery = f"{r.median_t50_recovered:.1f} ({r.iqr_t50_recovered:.1f})"
        else:
            recovery = "N/A"
        lines.append(f"{esc(r.method)} & {r.no_impact_fraction:.2f} & {r.censored_fraction_of_measurable:.2f} & {r.recovered_fraction:.2f} & {recovery}" + row_end)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / "fine_clock_strata.tex").write_text("\n".join(lines) + "\n")

    lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "Policy & No impact & Censored / measurable & Recovered / all & Median $T_{50}$ (IQR) \\\\", "\\midrule"]
    for r in fixed_strata.itertuples():
        lines.append(f"{esc(r.method)} & {r.no_impact_fraction:.2f} & {r.censored_fraction_of_measurable:.2f} & {r.recovered_fraction:.2f} & {r.median_t50_recovered:.1f} ({r.iqr_t50_recovered:.1f})" + row_end)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / "fixed_reference_strata.tex").write_text("\n".join(lines) + "\n")

    fixed_reversals = fixed_pairs[fixed_pairs["reversal_t50"]]
    lines = ["\\begin{tabular}{llrr}", "\\toprule", "Policy a & Policy b & $\\Delta\\bar p$ [95\\% CI] & $\\Delta T_{50}$ [95\\% CI]" + row_end, "\\midrule"]
    for r in fixed_reversals.itertuples():
        lines.append(f"{esc(r.method_a)} & {esc(r.method_b)} & {r.delta_auc:.3f} [{r.delta_auc_lo:.3f}, {r.delta_auc_hi:.3f}] & {r.delta_t50:.1f} [{r.delta_t50_lo:.1f}, {r.delta_t50_hi:.1f}]" + row_end)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / "fixed_reference_reversals.tex").write_text("\n".join(lines) + "\n")

    subset = coverage[(coverage["metric"].isin(["auc", "safety_regret"])) & (coverage["phi"].isin([0.0, 0.8]))]
    lines = ["\\begin{tabular}{clrr}", "\\toprule", "$\\phi$ & Procedure / metric & Estimator expectation & Noiseless functional \\\\", "\\midrule"]
    for r in subset.itertuples():
        label = f"{r.procedure.replace('_', ' ')} / {r.metric.replace('_', ' ')}"
        lines.append(f"{r.phi:g} & {label} & {r.coverage_expectation:.3f} & {r.coverage_functional:.3f}" + row_end)
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / "coverage_two_estimands.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--principal-analysis", type=Path, required=True)
    parser.add_argument("--principal-forecasting", type=Path, required=True)
    parser.add_argument("--forecast-config", type=Path, required=True)
    parser.add_argument("--nonoverlap", type=Path, required=True)
    parser.add_argument("--nonoverlap-config", type=Path, required=True)
    parser.add_argument("--vision-probe", type=Path, required=True)
    parser.add_argument("--vision-config", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.output / "summary.json").exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    principal_metrics = pd.read_csv(args.principal_analysis / "metrics_per_trace.csv")
    forecast_traces, forecast_sources = collect_verified(args.principal_forecasting)
    probe_traces, probe_sources = collect_verified(args.vision_probe)
    nonoverlap_traces, nonoverlap_sources = collect_verified(args.nonoverlap)
    forecast_config = read_config(args.forecast_config)
    forecast_config["series_rows"] = 17420
    vision_config = read_config(args.vision_config)
    nonoverlap_config = read_config(args.nonoverlap_config)
    draws = 2000
    seed = 20260904
    rng = np.random.default_rng(seed)

    probe, t3a, clock_strata = frozen_probe_analysis(probe_traces, vision_config, draws, rng)
    overlap, offset_strata = principal_overlap(forecast_traces, forecast_config, principal_metrics)
    nonoverlap, nonoverlap_status = nonoverlap_analysis(nonoverlap_traces, nonoverlap_config)
    distinct = distinct_policy_analysis(principal_metrics, draws, seed)
    fixed_strata = pd.read_csv(args.principal_analysis / "halflife_strata_forecasting_fixed_reference.csv")
    fixed_metrics = pd.read_csv(args.principal_analysis / "metrics_per_trace_fixed_reference.csv")
    fixed_summary = bootstrap_summary(fixed_metrics[fixed_metrics["domain"] == "forecasting"], draws, seed)
    coverage = pd.read_csv(args.coverage / "coverage.csv")

    probe.to_csv(args.output / "frozen_bn_probe_summary.csv", index=False)
    t3a.to_csv(args.output / "t3a_diagnostics_per_stream.csv", index=False)
    clock_strata.to_csv(args.output / "fine_clock_halflife_strata.csv", index=False)
    offset_strata.to_csv(args.output / "forecasting_offset_strata.csv", index=False)
    nonoverlap.to_csv(args.output / "nonoverlap_contrasts.csv", index=False)
    for name, frame in distinct.items():
        frame.to_csv(args.output / f"distinct_vision_{name}.csv", index=False)
    for name, frame in fixed_summary.items():
        frame.to_csv(args.output / f"fixed_forecasting_{name}.csv", index=False)
    render_tables(args.output, probe, t3a, clock_strata, overlap, offset_strata, nonoverlap, distinct, fixed_strata, fixed_summary["pairs"], coverage)

    sources = forecast_sources + probe_sources + nonoverlap_sources
    source_record = {
        "traces": sources,
        "principal_metrics": {"path": str(args.principal_analysis / 'metrics_per_trace.csv'), "sha256": file_sha256(args.principal_analysis / "metrics_per_trace.csv")},
        "coverage": {"path": str(args.coverage / 'coverage.csv'), "sha256": file_sha256(args.coverage / "coverage.csv")},
        "configs": {str(p): file_sha256(p) for p in (args.forecast_config, args.nonoverlap_config, args.vision_config)},
        "analysis_script_sha256": file_sha256(Path(__file__)),
    }
    (args.output / "analysis_sources.json").write_text(json.dumps(source_record, indent=2))
    summary = {
        "status": "pass",
        "principal_etth1_overlap": overlap,
        "nonoverlap": nonoverlap_status,
        "distinct_vision_methods": sorted(set(principal_metrics.loc[(principal_metrics.domain == 'vision') & ~principal_metrics.method.isin(ALIASES), 'method'])),
        "inputs_sha256": canonical_hash(source_record),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
