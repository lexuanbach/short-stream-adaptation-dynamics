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
EXPLORATORY_PAIR_METRICS = ["forgetting", "hysteresis"]  # post-hoc, see deviations/2026-09-04-analysis-v2.md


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


def per_trace_metrics(traces: pd.DataFrame, config: dict[str, Any], fixed_reference: float | None = None, **overrides: Any) -> pd.DataFrame:
    """Registered metric vector per stream. With `fixed_reference` (naive MSE on the source validation block), the
    forecasting performance signal is replaced by the fixed-reference skill 1 - mse_t / mse_naive_src (sensitivity analysis)."""
    rows = []
    keys = ["domain", "method", "family", "severity_max", "shape", "seed"]
    for values, frame in traces.groupby(keys, sort=True):
        frame = frame.sort_values("t")
        if fixed_reference is not None and values[0] == "forecasting" and "mse" in frame:
            frame = frame.copy()
            frame["performance"] = np.maximum(-1.0, 1.0 - frame["mse"].to_numpy(dtype=float) / fixed_reference)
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
    for c in ["auc"] + REVERSAL_METRICS + EXPLORATORY_PAIR_METRICS:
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
        for c in REVERSAL_METRICS + EXPLORATORY_PAIR_METRICS:
            # a is better on AUC when delta_auc > 0; a is worse on a lower-is-better metric when delta > 0
            same_sign = np.sign(row["delta_auc"]) == np.sign(row[f"delta_{c}"])
            prefix = "reversal" if c in REVERSAL_METRICS else "exploratory_reversal"
            row[f"{prefix}_{c}"] = bool(row["auc_significant"] and row[f"{c}_significant"] and same_sign)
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


def shape_breakdown(metrics: pd.DataFrame) -> pd.DataFrame:
    """Descriptive per-shape means at the top registered severity (post-hoc addition, analysis v2)."""
    top = metrics["severity_max"].max()
    sub = metrics[metrics["severity_max"] == top]
    columns = ["auc", "t50", "t50_censored", "no_impact", "overshoot", "hysteresis", "forgetting", "safety_regret", "recovery_fraction", "calibration_drift"]
    out = sub.groupby(["shape", "method"])[columns].mean().reset_index()
    out["clusters"] = sub.groupby(["shape", "method"])["cluster"].nunique().to_numpy()
    return out


def write_shape_table(breakdown: pd.DataFrame, domain: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    shapes = [s for s in ["step", "ramp", "pulse", "recurring", "compound"] if s in set(breakdown["shape"])]
    methods = sorted(breakdown["method"].unique())
    pivot = breakdown.set_index(["shape", "method"])
    head = ["\\begin{tabular}{l" + "r" * (2 * len(shapes) + 2) + "}", "\\toprule",
            "Policy & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{s}}}" for s in shapes) + " & \\multicolumn{2}{c}{$H$} \\\\",
            " & " + " & ".join("$T_{50}$ & $R^{\\mathrm{safe}}$" for _ in shapes) + " & pulse & recurring \\\\", "\\midrule"]
    lines = list(head)
    for m in methods:
        cells = []
        for s in shapes:
            row = pivot.loc[(s, m)] if (s, m) in pivot.index else None
            cells.append(_fmt(row["t50"], 1) if row is not None else "--")
            cells.append(_fmt(row["safety_regret"], 2) if row is not None else "--")
        for s in ["pulse", "recurring"]:
            row = pivot.loc[(s, m)] if (s, m) in pivot.index else None
            cells.append(_fmt(row["hysteresis"], 3) if row is not None else "--")
        lines.append(m.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / f"shape_breakdown_{domain}.tex").write_text("\n".join(lines) + "\n")


def seed_level_summary(metrics: pd.DataFrame, draws: int, seed: int) -> dict[str, pd.DataFrame]:
    """Seed-level analysis (post-hoc, analysis v3): the independent unit is the seed, because every scenario of a
    seed replays the same sampled stream and perturbation noise. Per-seed means over clusters, t intervals with
    n = number of seeds, paired seed-level differences, and Kendall's tau with a seed bootstrap."""
    rng = np.random.default_rng(seed)
    methods = sorted(metrics["method"].unique())
    seeds = sorted(metrics["seed"].unique())
    n = len(seeds)
    tq = float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
    columns = ["auc"] + [c for c in ["t50", "overshoot", "hysteresis", "forgetting", "safety_regret", "calibration_drift", "cost_seconds"] if c in metrics]
    per_seed = metrics.groupby(["seed", "method"])[columns].mean()
    rows = []
    for m in methods:
        row = {"method": m}
        for c in columns:
            values = np.array([per_seed.loc[(sd, m), c] for sd in seeds], dtype=float)
            values = values[~np.isnan(values)]
            mean = float(np.mean(values)) if len(values) else float("nan")
            se = float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float("nan")
            row[c], row[f"{c}_lo"], row[f"{c}_hi"] = mean, mean - tq * se, mean + tq * se
        rows.append(row)
    pair_rows = []
    delta_metrics = ["auc"] + [c for c in REVERSAL_METRICS + EXPLORATORY_PAIR_METRICS if c in columns]
    for a_, b_ in itertools.combinations(methods, 2):
        row: dict[str, Any] = {"method_a": a_, "method_b": b_}
        for c in delta_metrics:
            diffs = np.array([per_seed.loc[(sd, a_), c] - per_seed.loc[(sd, b_), c] for sd in seeds], dtype=float)
            diffs = diffs[~np.isnan(diffs)]
            mean = float(np.mean(diffs)) if len(diffs) else float("nan")
            se = float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else float("nan")
            row[f"delta_{c}"], row[f"delta_{c}_lo"], row[f"delta_{c}_hi"] = mean, mean - tq * se, mean + tq * se
            row[f"{c}_significant"] = bool(mean - tq * se > 0 or mean + tq * se < 0)
        for c in [m for m in REVERSAL_METRICS + EXPLORATORY_PAIR_METRICS if m in columns]:
            same_sign = np.sign(row["delta_auc"]) == np.sign(row[f"delta_{c}"])
            prefix = "reversal" if c in REVERSAL_METRICS else "exploratory_reversal"
            row[f"{prefix}_{c}"] = bool(row["auc_significant"] and row[f"{c}_significant"] and same_sign)
        pair_rows.append(row)
    # Kendall's tau with a seed bootstrap (percentile; small-n caveat applies)
    point = per_seed.groupby("method").mean().reindex(methods)
    tau_rows = []
    for c in columns[1:]:
        tau_point = _rank_agreement(point, c)
        samples = []
        for _ in range(draws):
            picked = rng.choice(seeds, size=n, replace=True)
            means = pd.concat([per_seed.loc[sd] for sd in picked]).groupby("method").mean().reindex(methods)
            samples.append(_rank_agreement(means, c))
        lo, hi = percentile_interval(np.array(samples))
        tau_rows.append({"metric": c, "kendall_tau": tau_point, "tau_lo": lo, "tau_hi": hi})
    return {"methods": pd.DataFrame(rows), "pairs": pd.DataFrame(pair_rows), "rank_agreement": pd.DataFrame(tau_rows)}


def write_seed_tables(summary: dict[str, pd.DataFrame], domain: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pairs = summary["pairs"]
    flagged = pairs[pairs["reversal_safety_regret"] | pairs["reversal_t50"] | pairs.get("exploratory_reversal_forgetting", False) | pairs.get("exploratory_reversal_hysteresis", False)]
    lines = ["\\begin{tabular}{llrrrrr}", "\\toprule",
             "Policy a & Policy b & $\\Delta\\bar p$ [CI] & $\\Delta R^{\\mathrm{safe}}$ [CI] & $\\Delta T_{50}$ [CI] & $\\Delta F$ [CI] & $\\Delta H$ [CI] \\\\", "\\midrule"]
    for r in flagged.itertuples():
        cells = [r.method_a.replace("_", "\\_"), r.method_b.replace("_", "\\_")]
        for c, d in (("auc", 3), ("safety_regret", 2), ("t50", 2), ("forgetting", 3), ("hysteresis", 3)):
            v, lo, hi = getattr(r, f"delta_{c}"), getattr(r, f"delta_{c}_lo"), getattr(r, f"delta_{c}_hi")
            star = ""
            if c in REVERSAL_METRICS and getattr(r, f"reversal_{c}"):
                star = "$^\\ast$"
            if c in EXPLORATORY_PAIR_METRICS and getattr(r, f"exploratory_reversal_{c}"):
                star = "$^\\dagger$"
            cells.append(f"{_fmt(v, d)} [{_fmt(lo, d)}, {_fmt(hi, d)}]{star}")
        lines.append(" & ".join(cells) + " \\\\")
    if flagged.empty:
        lines.append("\\multicolumn{7}{c}{no pair reversed at the seed level} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / f"seed_reversals_{domain}.tex").write_text("\n".join(lines) + "\n")
    agreement = summary["rank_agreement"]
    lines = ["\\begin{tabular}{lrr}", "\\toprule", "Metric & Kendall's $\\tau$ vs.\\ $\\bar p$ & seed-bootstrap 95\\% CI \\\\", "\\midrule"]
    for row in agreement.itertuples():
        lines.append(f"{row.metric.replace('_', ' ')} & {_fmt(row.kendall_tau)} & [{_fmt(row.tau_lo)}, {_fmt(row.tau_hi)}] \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (folder / f"seed_rank_agreement_{domain}.tex").write_text("\n".join(lines) + "\n")


def halflife_strata(metrics: pd.DataFrame) -> pd.DataFrame:
    """Survival-style half-life reporting: strata fractions and conditional median among recovered streams."""
    rows = []
    for method, frame in metrics.groupby("method"):
        measurable = frame[frame["no_impact"] == 0]
        recovered = measurable[measurable["t50_censored"] == 0]
        rows.append({
            "method": method,
            "streams": int(len(frame)),
            "no_impact_fraction": float(frame["no_impact"].mean()),
            "censored_fraction_of_measurable": float(measurable["t50_censored"].mean()) if len(measurable) else float("nan"),
            "recovered_fraction": float(len(recovered) / max(len(frame), 1)),
            "median_t50_recovered": float(recovered["t50"].median()) if len(recovered) else float("nan"),
            "iqr_t50_recovered": float(recovered["t50"].quantile(0.75) - recovered["t50"].quantile(0.25)) if len(recovered) else float("nan"),
        })
    return pd.DataFrame(rows)


def confirmatory_contrasts(metrics: pd.DataFrame, contrasts: list[tuple[str, str]], metric: str = "forgetting") -> pd.DataFrame:
    """Prespecified one-sided paired tests (auc up, metric up) at cluster and seed level with Holm adjustment."""
    rows = []
    for a, b in contrasts:
        row: dict[str, Any] = {"method_a": a, "method_b": b, "metric": metric}
        for unit in ("cluster", "seed"):
            if unit == "cluster":
                pa = metrics[metrics["method"] == a].set_index("cluster")
                pb = metrics[metrics["method"] == b].set_index("cluster")
                idx = pa.index.intersection(pb.index)
                d_auc = (pa.loc[idx, "auc"] - pb.loc[idx, "auc"]).to_numpy(dtype=float)
                d_met = (pa.loc[idx, metric] - pb.loc[idx, metric]).to_numpy(dtype=float)
            else:
                per = metrics.groupby(["seed", "method"])[["auc", metric]].mean()
                seeds = sorted(metrics["seed"].unique())
                d_auc = np.array([per.loc[(sd, a), "auc"] - per.loc[(sd, b), "auc"] for sd in seeds], dtype=float)
                d_met = np.array([per.loc[(sd, a), metric] - per.loc[(sd, b), metric] for sd in seeds], dtype=float)
            for name, d in (("auc", d_auc), (metric, d_met)):
                d = d[~np.isnan(d)]
                n = len(d)
                if n > 1 and np.std(d, ddof=1) > 0:
                    tstat = float(np.mean(d) / (np.std(d, ddof=1) / np.sqrt(n)))
                    p_one = float(stats.t.sf(tstat, n - 1))
                else:
                    tstat, p_one = float("nan"), float("nan")
                row[f"{unit}_n"] = int(n)
                row[f"{unit}_delta_{name}"] = float(np.mean(d)) if n else float("nan")
                row[f"{unit}_t_{name}"] = tstat
                row[f"{unit}_p_{name}"] = p_one
            row[f"{unit}_p_joint"] = float(max(row[f"{unit}_p_auc"], row[f"{unit}_p_{metric}"]))
        rows.append(row)
    table = pd.DataFrame(rows)
    for unit in ("cluster", "seed"):
        p = table[f"{unit}_p_joint"].to_numpy(dtype=float)
        order = np.argsort(p)
        adjusted = np.empty_like(p)
        m = len(p)
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, (m - rank) * p[i])
            adjusted[i] = min(1.0, running)
        table[f"{unit}_p_holm"] = adjusted
        table[f"{unit}_confirmed"] = adjusted < 0.05
    return table


def compound_prediction_seed_level(metrics: pd.DataFrame, compound_family: str) -> pd.DataFrame:
    """Compound-shift prediction with the seed as the unit: per-seed Spearman correlations and a t interval (n = seeds)."""
    single = metrics[metrics["family"] != compound_family]
    compound = metrics[metrics["family"] == compound_family]
    if compound.empty:
        return pd.DataFrame()
    seeds = sorted(metrics["seed"].unique())
    methods = sorted(metrics["method"].unique())
    samples: dict[str, list[float]] = {"auc_single_vs_auc_compound": [], "regret_single_vs_regret_compound": [], "auc_single_vs_regret_compound": []}
    for sd in seeds:
        ms = single[single["seed"] == sd].groupby("method")[["auc", "safety_regret"]].mean().reindex(methods)
        mc = compound[compound["seed"] == sd].groupby("method")[["auc", "safety_regret"]].mean().reindex(methods)
        samples["auc_single_vs_auc_compound"].append(float(stats.spearmanr(ms["auc"], mc["auc"])[0]))
        samples["regret_single_vs_regret_compound"].append(float(stats.spearmanr(ms["safety_regret"], mc["safety_regret"])[0]))
        samples["auc_single_vs_regret_compound"].append(float(stats.spearmanr(-ms["auc"], mc["safety_regret"])[0]))
    rows = []
    n = len(seeds)
    tq = float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
    for k, v in samples.items():
        arr = np.array(v, dtype=float)
        se = float(np.std(arr, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        rows.append({"comparison": k, "mean_spearman": float(np.mean(arr)), "lo": float(np.mean(arr) - tq * se), "hi": float(np.mean(arr) + tq * se), "n_seeds": n})
    return pd.DataFrame(rows)


def detectable_effects(metrics: pd.DataFrame, columns: list[str], alpha: float = 0.05, power: float = 0.8) -> pd.DataFrame:
    """Smallest paired difference detectable with the given power for a one-sample t test at cluster and seed level,
    using the pooled standard deviation of paired differences across all policy pairs."""
    rows = []
    methods = sorted(metrics["method"].unique())
    per_seed = metrics.groupby(["seed", "method"])[columns].mean()
    seeds = sorted(metrics["seed"].unique())
    for c in columns:
        pivot = metrics.pivot_table(index="cluster", columns="method", values=c, aggfunc="mean")
        sds_cluster, sds_seed = [], []
        for a, b in itertools.combinations(methods, 2):
            d = (pivot[a] - pivot[b]).dropna().to_numpy(dtype=float)
            if len(d) > 1:
                sds_cluster.append(np.std(d, ddof=1))
            ds = np.array([per_seed.loc[(sd, a), c] - per_seed.loc[(sd, b), c] for sd in seeds], dtype=float)
            ds = ds[~np.isnan(ds)]
            if len(ds) > 1:
                sds_seed.append(np.std(ds, ddof=1))
        for unit, sds, n in (("cluster", sds_cluster, int(pivot.shape[0])), ("seed", sds_seed, len(seeds))):
            if not sds or n < 2:
                continue
            sd = float(np.median(sds))
            df = n - 1
            t_alpha = stats.t.ppf(1 - alpha / 2, df)
            # solve for the noncentrality giving the requested power
            lo, hi = 0.0, 20.0
            for _ in range(60):
                mid = (lo + hi) / 2
                pw = 1 - stats.nct.cdf(t_alpha, df, mid) + stats.nct.cdf(-t_alpha, df, mid)
                lo, hi = (mid, hi) if pw < power else (lo, mid)
            rows.append({"metric": c, "unit": unit, "n": n, "median_sd_of_paired_differences": sd, "detectable_difference": float(hi * sd / np.sqrt(n))})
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
        fig, axes = plt.subplots(len(families), ncols, figsize=(3.4 * ncols, 2.9 * len(families)), squeeze=False, sharex=True, sharey=True)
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
                    (line,) = ax.plot(curve.index, curve.values, lw=1.4, label=method)
                    handles[method] = line
                sev = sub.groupby("t")["severity"].mean()
                ax.fill_between(sev.index, -1.05, 1.05, where=sev.values > 0, color="gray", alpha=0.08)
                ax.set_ylim(min(-0.05, float(sub["performance"].min()) - 0.05), 1.02)
                ax.set_title(f"{fam} / {shape}", fontsize=11)
                ax.tick_params(labelsize=9)
        for ax in axes[-1]:
            if ax.get_visible():
                ax.set_xlabel("batch", fontsize=10)
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(len(handles), 5), fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.03))
        fig.supylabel("performance", fontsize=11)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(folder / f"response_curves_{domain}.pdf", bbox_inches="tight")
        plt.close(fig)

        summary = summaries[domain]["methods"].set_index("method")
        ranks = pd.DataFrame(index=summary.index)
        for m in PRIMARY_METRICS:
            values = summary[m]
            ranks[m] = (-values if not LOWER_IS_BETTER[m] else values).rank(method="min")
        fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(ranks) + 1.6))
        image = ax.imshow(ranks.to_numpy(), cmap="viridis_r", aspect="auto")
        ax.set_xticks(range(len(PRIMARY_METRICS)))
        ax.set_xticklabels(PRIMARY_METRICS, rotation=45, ha="right", fontsize=10)
        ax.set_yticks(range(len(ranks)))
        ax.set_yticklabels(ranks.index, fontsize=10)
        for (r, c), value in np.ndenumerate(ranks.to_numpy()):
            ax.text(c, r, f"{int(value)}", ha="center", va="center", fontsize=9, color="white")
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
        ax.set_title(f"{domain}: registered reversed pairs highlighted", fontsize=10)
        fig.tight_layout()
        fig.savefig(folder / f"reversal_{domain}.pdf")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(4.8, 3.6))
        xs = summary["cost_seconds"].to_numpy() * 1000
        ys = summary["recovery_fraction"].to_numpy()
        names = list(summary.index)
        ax.scatter(xs, ys, s=22, zorder=3)
        xr = (np.nanmax(xs) - np.nanmin(xs)) or 1.0
        yr = (np.nanmax(ys) - np.nanmin(ys)) or 1.0
        # merge labels of coincident points, then place labels alternating above/below with a leader line
        groups: list[list[int]] = []
        for i in range(len(names)):
            for g in groups:
                j = g[0]
                if abs(xs[i] - xs[j]) < 0.03 * xr and abs(ys[i] - ys[j]) < 0.03 * yr:
                    g.append(i)
                    break
            else:
                groups.append([i])
        # greedy collision-free placement in normalised axis units
        xmin, xmax = np.nanmin(xs) - 0.18 * xr, np.nanmax(xs) + 0.18 * xr
        ymin, ymax = np.nanmin(ys) - 0.28 * yr, np.nanmax(ys) + 0.28 * yr
        nx = lambda v: (v - xmin) / (xmax - xmin)
        ny = lambda v: (v - ymin) / (ymax - ymin)
        boxes = [(nx(x) - 0.02, ny(y) - 0.03, nx(x) + 0.02, ny(y) + 0.03) for x, y in zip(xs, ys) if not (np.isnan(x) or np.isnan(y))]

        def overlaps(b):
            return any(not (b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3]) for o in boxes)

        candidates = [(0, 0.09), (0, -0.10), (0.11, 0.05), (-0.11, 0.05), (0.11, -0.06), (-0.11, -0.06), (0, 0.17), (0, -0.18), (0.16, 0), (-0.16, 0)]
        order = sorted(range(len(groups)), key=lambda k: xs[groups[k][0]])
        for k in order:
            g = groups[k]
            label = " = ".join(names[i] for i in g)
            x, y = xs[g[0]], ys[g[0]]
            if np.isnan(x) or np.isnan(y):
                continue
            w, h = 0.0145 * len(label), 0.05
            placed = None
            for dx, dy in candidates:
                cx, cy = nx(x) + dx, ny(y) + dy
                b = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                if 0 <= b[0] and b[2] <= 1 and 0 <= b[1] and b[3] <= 1 and not overlaps(b):
                    placed = (cx, cy, b)
                    break
            if placed is None:
                cx, cy = nx(x), ny(y) + 0.09
                placed = (cx, cy, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
            cx, cy, b = placed
            boxes.append(b)
            ax.annotate(label, (x, y), xytext=(cx, cy), textcoords="axes fraction", fontsize=7, ha="center", va="center",
                        arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.5, "shrinkB": 2}, zorder=4)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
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
                 "Policy & " + " & ".join({"auc": "$\\bar p$", "t50": "$T_{50}$", "overshoot": "$O$", "hysteresis": "$H$", "forgetting": "$F$",
                                            "safety_regret": "$R^{\\mathrm{safe}}$", "calibration_drift": "$C$", "cost_seconds": "$K$ (ms)"}[m] for m in PRIMARY_METRICS) + " \\\\", "\\midrule"]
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
        lines = ["\\begin{tabular}{lrr}", "\\toprule", "Metric & Kendall's $\\tau$ vs.\\ $\\bar p$ & 95\\% CI \\\\", "\\midrule"]
        for row in agreement.itertuples():
            lines.append(f"{row.metric.replace('_', ' ')} & {_fmt(row.kendall_tau)} & [{_fmt(row.tau_lo)}, {_fmt(row.tau_hi)}] \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (folder / f"rank_agreement_{domain}.tex").write_text("\n".join(lines) + "\n")

        pairs = summary["pairs"]
        reversed_pairs = pairs[pairs["reversal_safety_regret"] | pairs["reversal_t50"]]
        lines = ["\\begin{tabular}{llrrr}", "\\toprule", "Policy a & Policy b & $\\Delta\\bar p$ [CI] & $\\Delta R^{\\mathrm{safe}}$ [CI] & $\\Delta T_{50}$ [CI] \\\\", "\\midrule"]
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

        exploratory = pairs[pairs.get("exploratory_reversal_forgetting", False) | pairs.get("exploratory_reversal_hysteresis", False)]
        lines = ["\\begin{tabular}{llrrr}", "\\toprule", "Policy a & Policy b & $\\Delta\\bar p$ [CI] & $\\Delta F$ [CI] & $\\Delta H$ [CI] \\\\", "\\midrule"]
        for r in exploratory.itertuples():
            f = f"{_fmt(r.delta_forgetting)} [{_fmt(r.delta_forgetting_lo)}, {_fmt(r.delta_forgetting_hi)}]" + ("$^\\ast$" if r.exploratory_reversal_forgetting else "")
            h = f"{_fmt(r.delta_hysteresis)} [{_fmt(r.delta_hysteresis_lo)}, {_fmt(r.delta_hysteresis_hi)}]" + ("$^\\ast$" if r.exploratory_reversal_hysteresis else "")
            lines.append(f"{r.method_a.replace('_', chr(92) + '_')} & {r.method_b.replace('_', chr(92) + '_')} & {_fmt(r.delta_auc)} [{_fmt(r.delta_auc_lo)}, {_fmt(r.delta_auc_hi)}] & {f} & {h} \\\\")
        if exploratory.empty:
            lines.append("\\multicolumn{5}{c}{no exploratory reversal} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        (folder / f"exploratory_pairs_{domain}.tex").write_text("\n".join(lines) + "\n")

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
        seed_summary = seed_level_summary(frame, min(draws, 1000), seed)
        seed_summary["methods"].to_csv(output / f"seed_level_methods_{domain}.csv", index=False)
        seed_summary["pairs"].to_csv(output / f"seed_level_pairs_{domain}.csv", index=False)
        seed_summary["rank_agreement"].to_csv(output / f"seed_level_rank_agreement_{domain}.csv", index=False)
        write_seed_tables(seed_summary, domain, output / "tables")
        halflife_strata(frame).to_csv(output / f"halflife_strata_{domain}.csv", index=False)
        detectable_effects(frame, ["auc", "safety_regret", "t50", "forgetting", "hysteresis"]).to_csv(output / f"detectable_effects_{domain}.csv", index=False)
        if config.get("compound_family"):
            compound_prediction_seed_level(frame, config["compound_family"]).to_csv(output / f"compound_prediction_seed_{domain}.csv", index=False)
        if domain == "forecasting" and config.get("confirmatory_contrasts"):
            pairs_list = [tuple(p) for p in config["confirmatory_contrasts"]]
            confirmatory_contrasts(frame, pairs_list).to_csv(output / "confirmatory_contrasts_forecasting.csv", index=False)
        breakdown = shape_breakdown(frame)
        breakdown.to_csv(output / f"shape_breakdown_{domain}.csv", index=False)
        write_shape_table(breakdown, domain, output / "tables")
        pairs = summary["pairs"]
        seed_pairs = seed_summary["pairs"]
        headline["domains"][domain] = {
            "seed_level_reversed_pairs_safety_regret": int(seed_pairs["reversal_safety_regret"].sum()),
            "seed_level_reversed_pairs_t50": int(seed_pairs["reversal_t50"].sum()),
            "seed_level_exploratory_reversed_pairs_forgetting": int(seed_pairs["exploratory_reversal_forgetting"].sum()),
            "seed_level_exploratory_reversed_pairs_hysteresis": int(seed_pairs["exploratory_reversal_hysteresis"].sum()),
            "seed_level_significant_auc_pairs": int(seed_pairs["auc_significant"].sum()),
            "seed_level_kendall_tau": seed_summary["rank_agreement"].set_index("metric")["kendall_tau"].to_dict(),
            "exploratory_reversed_pairs_forgetting": int(pairs["exploratory_reversal_forgetting"].sum()),
            "exploratory_reversed_pairs_hysteresis": int(pairs["exploratory_reversal_hysteresis"].sum()),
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
    fixed_reference = config.get("fixed_reference_mse_naive")
    if fixed_reference is not None:
        fixed_metrics = per_trace_metrics(traces, config, fixed_reference=float(fixed_reference))
        fixed_metrics.to_csv(output / "metrics_per_trace_fixed_reference.csv", index=False)
        ff = fixed_metrics[fixed_metrics["domain"] == "forecasting"]
        if not ff.empty:
            fs = seed_level_summary(ff, min(draws, 1000), seed)
            fs["methods"].to_csv(output / "seed_level_methods_forecasting_fixed_reference.csv", index=False)
            fs["pairs"].to_csv(output / "seed_level_pairs_forecasting_fixed_reference.csv", index=False)
            fs["rank_agreement"].to_csv(output / "seed_level_rank_agreement_forecasting_fixed_reference.csv", index=False)
            halflife_strata(ff).to_csv(output / "halflife_strata_forecasting_fixed_reference.csv", index=False)
            headline["forecasting_fixed_reference"] = {
                "no_impact_rate": float(ff["no_impact"].mean()),
                "seed_level_kendall_tau": fs["rank_agreement"].set_index("metric")["kendall_tau"].to_dict(),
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
