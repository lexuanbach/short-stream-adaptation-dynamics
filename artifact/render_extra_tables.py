"""Render the strata, power, confirmatory, and fixed-reference LaTeX tables from an analysis directory."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--analysis", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
esc = lambda s: s.replace("_", "\\_")
fmt = lambda v, d=3: "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"

for domain in ["vision", "forecasting"]:
    st = pd.read_csv(args.analysis / f"halflife_strata_{domain}.csv")
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "Policy & no impact & censored & recovered & median (IQR) \\\\", "\\midrule"]
    for r in st.itertuples():
        lines.append(f"{esc(r.method)} & {fmt(r.no_impact_fraction, 2)} & {fmt(r.censored_fraction_of_measurable, 2)} & {fmt(r.recovered_fraction, 2)} & {fmt(r.median_t50_recovered, 1)} ({fmt(r.iqr_t50_recovered, 1)}) \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (args.output / f"strata_{domain}.tex").write_text("\n".join(lines) + "\n")

    pw = pd.read_csv(args.analysis / f"detectable_effects_{domain}.csv")
    metrics = [m for m in ["auc", "safety_regret", "t50", "forgetting", "hysteresis"] if m in set(pw["metric"])]
    names = {"auc": "$\\bar p$", "safety_regret": "$R^{\\mathrm{safe}}$", "t50": "$T_{50}$", "forgetting": "$F$", "hysteresis": "$H$"}
    lines = ["\\begin{tabular}{l" + "r" * len(metrics) + "}", "\\toprule", "Unit & " + " & ".join(names[m] for m in metrics) + " \\\\", "\\midrule"]
    for unit in ["cluster", "seed"]:
        cells = []
        for m in metrics:
            row = pw[(pw["metric"] == m) & (pw["unit"] == unit)]
            cells.append(fmt(float(row["detectable_difference"].iloc[0])) if len(row) else "--")
        n = pw[pw["unit"] == unit]["n"].max() if (pw["unit"] == unit).any() else 0
        lines.append(f"{unit} ($n={int(n)}$) & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (args.output / f"power_{domain}.tex").write_text("\n".join(lines) + "\n")

cf = args.analysis / "confirmatory_contrasts_forecasting.csv"
if cf.exists():
    c = pd.read_csv(cf)
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "Contrast (a vs b) & $\\Delta\\bar p$ & $\\Delta F$ & Holm $p$ (clusters) & Holm $p$ (seeds) \\\\", "\\midrule"]
    p = lambda v: "$<10^{-4}$" if v < 1e-4 else fmt(v, 4)
    for r in c.itertuples():
        lines.append(f"{esc(r.method_a)} vs {esc(r.method_b)} & {fmt(r.cluster_delta_auc)} & {fmt(r.cluster_delta_forgetting)} & {p(r.cluster_p_holm)}{'$^\\ast$' if r.cluster_confirmed else ''} & {p(r.seed_p_holm)}{'$^\\ast$' if r.seed_confirmed else ''} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (args.output / "confirmatory.tex").write_text("\n".join(lines) + "\n")

fx = args.analysis / "seed_level_methods_forecasting_fixed_reference.csv"
if fx.exists():
    f = pd.read_csv(fx).sort_values("auc", ascending=False)
    lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule", "Policy & $\\bar p^{\\mathrm{fix}}$ [95\\% CI] & $T_{50}$ & $O$ & $H$ & $F$ & $R^{\\mathrm{safe}}$ \\\\", "\\midrule"]
    for r in f.itertuples():
        lines.append(f"{esc(r.method)} & {fmt(r.auc)} [{fmt(r.auc_lo)}, {fmt(r.auc_hi)}] & {fmt(r.t50, 1)} & {fmt(r.overshoot)} & {fmt(r.hysteresis)} & {fmt(r.forgetting)} & {fmt(r.safety_regret, 2)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (args.output / "fixed_reference.tex").write_text("\n".join(lines) + "\n")
print("tables written to", args.output)
