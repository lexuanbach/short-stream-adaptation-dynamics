"""Registered analysis: per-trace metrics, cluster-bootstrap summaries, ranking reversals, prediction, figures, tables."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .common import LOWER_IS_BETTER, METRIC_COLUMNS, cluster_bootstrap_draws, file_sha256, percentile_interval, trace_metrics

PRIMARY_METRICS = ["auc", "t50", "overshoot", "hysteresis", "forgetting", "safety_regret", "calibration_drift", "cost_seconds"]
REVERSAL_METRICS = ["safety_regret", "t50"]


# --------------------------------------------------------------------------- loading
def collect_traces(result_dirs: list[Path]) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    frames, sources = [], []
    for result in result_dirs:
        ledgers = sorted(result.glob("run_ledger.csv")) + sorted(result.glob("shard-*/run_ledger.csv"))
        if not ledgers:
            raise FileNotFoundError(f"No run ledger under {result}")
        for ledger_path in ledgers:
            ledger = pd.read_csv(ledger_path)
            for row in ledger.itertuples():
                path = ledger_path.parent / "traces" / row.trace_file
                digest = file_sha256(path)
                if digest != row.trace_sha256:
                    raise RuntimeError(f"Trace digest mismatch: {path}")
                frames.append(pd.read_csv(path))
                sources.append({"trace": str(path), "sha256": digest})
    return pd.concat(frames, ignore_index=True), sources


def per_trace_metrics(traces: pd.DataFrame, config: dict[str, Any], **overrides: Any) -> pd.DataFrame:
    rows = []
    keys = ["domain", "method", "family", "severity_max", "shape", "seed"]
    for values, frame in traces.groupby(keys, sort=True):
        frame = frame.sort_values("t")
        record = dict(zip(keys, values))
        record["cluster"] = f"seed{record['seed']}-{record['family']}-s{record['severity_max']:g}-{record['shape']}"
        record.update(trace_metrics(frame, config, **overrides))
        record["resets"] = int(frame["resets"].iloc[-1])
        rows.append(record)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- summaries
def _method_means(metrics: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return metrics.groupby("method")[columns].mean()


def _rank_agreement(means: pd.DataFrame, metric: str) -> float:
    a = means["auc"].to_numpy()
    b = means[metric].to_numpy()
    if LOWER_IS_BETTER[metric]:
        b = -b
    if np.all(np.isnan(b)) or np.nanstd(b) == 0:
        return float("nan")
    return float(stats.kendalltau(a, b, nan_policy="omit")[0])


def bootstrap_summary(metrics: pd.DataFrame, draws: int, seed: int) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    methods = sorted(metrics["method"].unique())
    columns = [c for c in METRIC_COLUMNS if c in metrics] + ["t50_censored", "no_impact"]
    point = _method_means(metrics, columns).reindex(methods)
    agreement_point = {m: _rank_agreement(point, m) for m in PRIMARY_METRICS if m != "auc"}
    pairs = list(itertools.combinations(methods, 2))
    clusters = np.array(sorted(metrics["cluster"].unique()))
    pivot = {
        c: metrics.pivot_table(index="cluster", columns="method", values=c, aggfunc="mean", dropna=False).reindex(index=clusters, columns=methods)
        for c in columns
    }
    delta_point = {}
    for c in ["auc"] + REVERSAL_METRICS:
        delta_point[c] = {(a, b): float((pivot[c][a] - pivot[c][b]).mean()) for a, b in pairs}
    mean_draws = {c: [] for c in columns}
    agreement_draws = {m: [] for m in agreement_point}
    delta_draws = {c: {pair: [] for pair in pairs} for c in delta_point}
    for idx in cluster_bootstrap_draws(clusters, draws, rng):
        sample_ids = clusters[idx]
        sample_means = pd.DataFrame({c: pivot[c].loc[sample_ids].mean(0) for c in columns}).reindex(methods)
        for c in columns:
            mean_draws[c].append(sample_means[c].to_numpy())
        for m in agreement_point:
            agreement_draws[m].append(_rank_agreement(sample_means, m))
        for c in delta_point:
            block = pivot[c].loc[sample_ids]
            for a, b in pairs:
                delta_draws[c][(a, b)].append(float((block[a] - block[b]).mean()))
    summary_rows = []
    for i, method in enumerate(methods):
        row = {"method": method}
        for c in columns:
            samples = np.array(mean_draws[c])[:, i]
            lo, hi = percentile_interval(samples)
            row[c] = float(point.loc[method, c])
            row[f"{c}_lo"], row[f"{c}_hi"] = lo, hi
        summary_rows.append(row)
    agreement_rows = []
    for m, value in agreement_point.items():
        lo, hi = percentile_interval(np.array(agreement_draws[m]))
        agreement_rows.append({"metric": m, "kendall_tau": value, "tau_lo": lo, "tau_hi": hi})
    pair_rows = []
    for a, b in pairs:
        row: dict[str, Any] = {"method_a": a, "method_b": b}
        for c in delta_point:
            lo, hi = percentile_interval(np.array(delta_draws[c][(a, b)]))
            row[f"delta_{c}"] = delta_point[c][(a, b)]
            row[f"delta_{c}_lo"], row[f"delta_{c}_hi"] = lo, hi
            row[f"{c}_significant"] = bool(lo > 0 or hi < 0)
        for c in REVERSAL_METRICS:
            # a is better on AUC when delta_auc > 0; a is worse on a lower-is-better metric when delta > 0
            same_sign = np.sign(row["delta_auc"]) == np.sign(row[f"delta_{c}"])
            row[f"reversal_{c}"] = bool(row["auc_significant"] and row[f"{c}_significant"] and same_sign)
        pair_rows.append(row)
    return {
        "methods": pd.DataFrame(summary_rows),
        "rank_agreement": pd.DataFrame(agreement_rows),
        "pairs": pd.DataFrame(pair_rows),
    }


def compound_prediction(metrics: pd.DataFrame, compound_family: str, draws: int, seed: int) -> pd.DataFrame:
    single = metrics[metrics["family"] != compound_family]
    compound = metrics[metrics["family"] == compound_family]
    if compound.empty:
        return pd.DataFrame()
    methods = sorted(metrics["method"].unique())
    rng = np.random.default_rng(seed)

    def correlations(s: pd.DataFrame, c: pd.DataFrame) -> dict[str, float]:
        ms = s.groupby("method")[["auc", "safety_regret"]].mean().reindex(methods)
        mc = c.groupby("method")[["auc", "safety_regret"]].mean().reindex(methods)
        return {
            "auc_single_vs_auc_compound": float(stats.spearmanr(ms["auc"], mc["auc"])[0]),
            "regret_single_vs_regret_compound": float(stats.spearmanr(ms["safety_regret"], mc["safety_regret"])[0]),
            "auc_single_vs_regret_compound": float(stats.spearmanr(-ms["auc"], mc["safety_regret"])[0]),
        }

    point = correlations(single, compound)
    samples = {k: [] for k in point}
    single_clusters = single["cluster"].unique()
    compound_clusters = compound["cluster"].unique()
    for _ in range(draws):
        s_ids = rng.choice(single_clusters, size=len(single_clusters), replace=True)
        c_ids = rng.choice(compound_clusters, size=len(compound_clusters), replace=True)
        s = pd.concat([single[single["cluster"] == i] for i in s_ids])
        c = pd.concat([compound[compound["cluster"] == i] for i in c_ids])
        for k, v in correlations(s, c).items():
            samples[k].append(v)
    rows = []
    for k, v in point.items():
        lo, hi = percentile_interval(np.array(samples[k]))
        rows.append({"comparison": k, "spearman": v, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def sensitivity(traces: pd.DataFrame, config: dict[str, Any], draws: int, seed: int) -> pd.DataFrame:
    rows = []
    grid = {
        "pre_window": [5, 10, 15],
        "safety_delta": [0.05, 0.10, 0.15],
        "smoothing": [1, 3, 5],
    }
    for name, values in grid.items():
        for value in values:
            metrics = per_trace_metrics(traces, config, **{name: value})
            for domain, frame in metrics.groupby("domain"):
                summary = bootstrap_summary(frame, draws, seed)
                pairs = summary["pairs"]
                row = {"domain": domain, "parameter": name, "value": value}
                for c in REVERSAL_METRICS:
                    row[f"reversals_{c}"] = int(pairs[f"reversal_{c}"].sum())
                tau = summary["rank_agreement"].set_index("metric")["kendall_tau"]
                row["tau_safety_regret"] = float(tau.get("safety_regret", np.nan))
                row["tau_t50"] = float(tau.get("t50", np.nan))
                rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures and tables
def make_figures(traces: pd.DataFrame, metrics: pd.DataFrame, summaries: dict[str, dict[str, pd.DataFrame]], folder: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    for domain, frame in traces.groupby("domain"):
        top = frame["severity_max"].max()
        compound = [f for f in frame["family"].unique() if str(f) == "compound"]
        families = sorted(f for f in frame["family"].unique() if str(f) != "compound")
        shapes = [s for s in ["step", "ramp", "pulse", "recurring"] if s in set(frame["shape"])]
        ncols = len(shapes) + (1 if compound else 0)
        fig, axes = plt.subplots(len(families), ncols, figsize=(3.0 * ncols, 2.3 * len(families)), squeeze=False, sharex=True, sharey=True)
        handles = {}
        for i, family in enumerate(families):
            panels = [(family, shape) for shape in shapes]
            if compound:
                panels.append(("compound", "compound") if i == 0 else (None, None))
            for j, (fam, shape) in enumerate(panels):
                ax = axes[i][j]
                if fam is None:
                    ax.set_visible(False)
                    continue
                sub = frame[(frame["family"] == fam) & (frame["shape"] == shape) & (frame["severity_max"] == top)]
                if sub.empty:
                    ax.set_visible(False)
                    continue
                for method, block in sub.groupby("method"):
                    curve = block.groupby("t")["performance"].mean()
                    (line,) = ax.plot(curve.index, curve.values, lw=0.9, label=method)
                    handles[method] = line
                sev = sub.groupby("t")["severity"].mean()
                ax.fill_between(sev.index, -1.05, 1.05, where=sev.values > 0, color="gray", alpha=0.08)
                ax.set_ylim(min(-0.05, float(sub["performance"].min()) - 0.05), 1.02)
                ax.set_title(f"{fam} / {shape}", fontsize=8)
                ax.tick_params(labelsize=7)
        for ax in axes[-1]:
            if ax.get_visible():
                ax.set_xlabel("batch", fontsize=8)
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(len(handles), 5), fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.04))
        fig.supylabel("performance", fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(folder / f"response_curves_{domain}.pdf", bbox_inches="tight")
        plt.close(fig)

        summary = summaries[domain]["methods"].set_index("method")
        ranks = pd.DataFrame(index=summary.index)
        for m in PRIMARY_METRICS:
            values = summary[m]
            ranks[m] = (-values if not LOWER_IS_BETTER[m] else values).rank(method="min")
        fig, ax = plt.subplots(figsize=(6.4, 0.4 * len(ranks) + 1.2))
        image = ax.imshow(ranks.to_numpy(), cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(PRIMARY_METRICS)))
        ax.set_xticklabels(PRIMARY_METRICS, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(ranks)))
        ax.set_yticklabels(ranks.index, fontsize=7)
        for (r, c), value in np.ndenumerate(ranks.to_numpy()):
            ax.text(c, r, f"{int(value)}", ha="center", va="center", fontsize=6, color="white")
        fig.colorbar(image, ax=ax, label="rank (1 = best)")
        fig.tight_layout()
        fig.savefig(folder / f"ranking_heatmap_{domain}.pdf")
        plt.close(fig)

        pairs = summaries[domain]["pairs"]
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        colors = np.where(pairs["reversal_safety_regret"], "crimson", "steelblue")
        ax.errorbar(
            pairs["delta_auc"], pairs["delta_safety_regret"],
            xerr=[pairs["delta_auc"] - pairs["delta_auc_lo"], pairs["delta_auc_hi"] - pairs["delta_auc"]],
            yerr=[pairs["delta_safety_regret"] - pairs["delta_safety_regret_lo"], pairs["delta_safety_regret_hi"] - pairs["delta_safety_regret"]],
            fmt="none", ecolor="lightgray", elinewidth=0.6, zorder=1,
        )
        ax.scatter(pairs["delta_auc"], pairs["delta_safety_regret"], c=colors, s=14, zorder=2)
        ax.axhline(0, color="black", lw=0.5)
        ax.axvline(0, color="black", lw=0.5)
        ax.set_xlabel("paired AUC difference (a - b)")
        ax.set_ylabel("paired safety-regret difference (a - b)")
        ax.set_title(f"{domain}: reversed pairs in red", fontsize=9)
        fig.tight_layout()
        fig.savefig(folder / f"reversal_{domain}.pdf")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        ax.scatter(summary["cost_seconds"] * 1000, summary["recovery_fraction"], s=18)
        for method, row in summary.iterrows():
            ax.annotate(method, (row["cost_seconds"] * 1000, row["recovery_fraction"]), fontsize=6, xytext=(2, 2), textcoords="offset points")
        ax.set_xlabel("mean batch time (ms)")
        ax.set_ylabel("recovery fraction")
        fig.tight_layout()
        fig.savefig(folder / f"cost_recovery_{domain}.pdf")
        plt.close(fig)


def _fmt(value: float, digits: int = 3) -> str:
    return "--" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def write_tables(summaries: dict[str, dict[str, pd.DataFrame]], compound: dict[str, pd.DataFrame], coverage: pd.DataFrame | None, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for domain, summary in summaries.items():
        methods = summary["methods"]
        lines = ["\\begin{tabular}{l" + "r" * len(PRIMARY_METRICS) + "}", "\\toprule",
                 "Policy & " + " & ".join({"auc": "AUC", "t50": "$T_{50}$", "overshoot": "$O$", "hysteresis": "$H$", "forgetting": "$F$",
                                            "safety_regret": "$R^{\\mathrm{safe}}$", "calibration_drift": "$C$", "cost_seconds": "$E$ (ms)"}[m] for m in PRIMARY_METRICS) + " \\\\", "\\midrule"]
        for row in methods.itertuples():
            cells = []
            for m in PRIMARY_METRICS:
                value = getattr(row, m)
                if m == "cost_seconds":
                    cells.append(_fmt(value * 1000, 1))
                elif m == "t50":
                    cells.append(_fmt(value, 1))
                else:
                    cells.append(_fmt(value))
            lines.append(row.method.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (folder / f"metrics_{domain}.tex").write_text("\n".join(lines) + "\n")

        agreement = summary["rank_agreement"]
        lines = ["\\begin{tabular}{lrr}", "\\toprule", "Metric & Kendall's $\\tau$ vs.\\ AUC & 95\\% CI \\\\", "\\midrule"]
        for row in agreement.itertuples():
            lines.append(f"{row.metric.replace('_', ' ')} & {_fmt(row.kendall_tau)} & [{_fmt(row.tau_lo)}, {_fmt(row.tau_hi)}] \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (folder / f"rank_agreement_{domain}.tex").write_text("\n".join(lines) + "\n")

        pairs = summary["pairs"]
        reversed_pairs = pairs[pairs["reversal_safety_regret"] | pairs["reversal_t50"]]
        lines = ["\\begin{tabular}{llrrr}", "\\toprule", "Policy a & Policy b & $\\Delta$AUC [CI] & $\\Delta R^{\\mathrm{safe}}$ [CI] & $\\Delta T_{50}$ [CI] \\\\", "\\midrule"]
        for row in reversed_pairs.itertuples():
            lines.append(
                f"{row.method_a.replace('_', chr(92) + '_')} & {row.method_b.replace('_', chr(92) + '_')} & "
                f"{_fmt(row.delta_auc)} [{_fmt(row.delta_auc_lo)}, {_fmt(row.delta_auc_hi)}] & "
                f"{_fmt(row.delta_safety_regret, 2)} [{_fmt(row.delta_safety_regret_lo, 2)}, {_fmt(row.delta_safety_regret_hi, 2)}] & "
                f"{_fmt(row.delta_t50, 1)} [{_fmt(row.delta_t50_lo, 1)}, {_fmt(row.delta_t50_hi, 1)}] \\\\"
            )
        if reversed_pairs.empty:
            lines.append("\\multicolumn{5}{c}{no significantly reversed pair} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (folder / f"reversals_{domain}.tex").write_text("\n".join(lines) + "\n")

        if domain in compound and not compound[domain].empty:
            lines = ["\\begin{tabular}{lrr}", "\\toprule", "Comparison & Spearman $\\rho$ & 95\\% CI \\\\", "\\midrule"]
            for row in compound[domain].itertuples():
                lines.append(f"{row.comparison.replace('_', ' ')} & {_fmt(row.spearman)} & [{_fmt(row.lo)}, {_fmt(row.hi)}] \\\\")
            lines += ["\\bottomrule", "\\end{tabular}"]
            (folder / f"compound_{domain}.tex").write_text("\n".join(lines) + "\n")

    if coverage is not None and not coverage.empty:
        procedures = list(coverage["procedure"].unique())
        metrics = list(coverage["metric"].unique())
        lines = ["\\begin{tabular}{ll" + "r" * len(procedures) + "}", "\\toprule",
                 "$\\phi$ & Metric & " + " & ".join(p.replace("_", " ") for p in procedures) + " \\\\", "\\midrule"]
        for phi, block in coverage.groupby("phi"):
            for m in metrics:
                cells = []
                for p in procedures:
                    value = block[(block["procedure"] == p) & (block["metric"] == m)]["coverage_expectation"]
                    cells.append(_fmt(float(value.iloc[0]), 2) if len(value) else "--")
                lines.append(f"{phi:g} & {m.replace('_', ' ')} & " + " & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (folder / "coverage.tex").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- entry point
def analyze(result_dirs: list[Path], config: dict[str, Any], output: Path, coverage_dir: Path | None = None) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    traces, sources = collect_traces(result_dirs)
    (output / "analysis_sources.json").write_text(json.dumps(sources, indent=2))
    draws = int(config.get("bootstrap_draws", 2000))
    seed = int(config.get("analysis_seed", 20260904))
    metrics = per_trace_metrics(traces, config)
    metrics.to_csv(output / "metrics_per_trace.csv", index=False)
    decomposition_gap = float(np.nanmax(np.abs(metrics["auc"] - metrics["stationary_minus_transient"])))
    summaries: dict[str, dict[str, pd.DataFrame]] = {}
    compound: dict[str, pd.DataFrame] = {}
    headline: dict[str, Any] = {"decomposition_max_abs_gap": decomposition_gap, "domains": {}}
    for domain, frame in metrics.groupby("domain"):
        summary = bootstrap_summary(frame, draws, seed)
        summaries[domain] = summary
        summary["methods"].to_csv(output / f"method_summary_{domain}.csv", index=False)
        summary["rank_agreement"].to_csv(output / f"rank_agreement_{domain}.csv", index=False)
        summary["pairs"].to_csv(output / f"pairwise_{domain}.csv", index=False)
        compound_family = config.get("compound_family")
        if compound_family:
            compound[domain] = compound_prediction(frame, compound_family, min(draws, 500), seed)
            compound[domain].to_csv(output / f"compound_prediction_{domain}.csv", index=False)
        pairs = summary["pairs"]
        headline["domains"][domain] = {
            "clusters": int(frame["cluster"].nunique()),
            "traces": int(len(frame)),
            "methods": sorted(frame["method"].unique()),
            "reversed_pairs_safety_regret": int(pairs["reversal_safety_regret"].sum()),
            "reversed_pairs_t50": int(pairs["reversal_t50"].sum()),
            "significant_auc_pairs": int(pairs["auc_significant"].sum()),
            "kendall_tau": summary["rank_agreement"].set_index("metric")["kendall_tau"].to_dict(),
            "t50_censoring_rate": float(frame["t50_censored"].mean()),
            "no_impact_rate": float(frame["no_impact"].mean()),
        }
    sens = sensitivity(traces, config, min(draws, 500), seed)
    sens.to_csv(output / "sensitivity.csv", index=False)
    coverage = None
    if coverage_dir is not None and (coverage_dir / "coverage.csv").exists():
        coverage = pd.read_csv(coverage_dir / "coverage.csv")
        headline["coverage_source"] = {"path": str(coverage_dir / "coverage.csv"), "sha256": file_sha256(coverage_dir / "coverage.csv")}
    make_figures(traces, metrics, summaries, output / "figures")
    write_tables(summaries, compound, coverage, output / "tables")
    (output / "summary.json").write_text(json.dumps(headline, indent=2, default=float))
    return headline
