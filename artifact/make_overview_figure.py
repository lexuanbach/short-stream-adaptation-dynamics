"""Overview figure for the manuscript, drawn from real data only.

Panels: (a) registered severity schedules; (b) real CIFAR-10 test images under the three corruption families at the
registered severities; (c) a real ETTh1 segment under the level, scale, and noise perturbations; (d) a measured response
curve from a registered trace with its metric vector annotated from the derived analysis.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from dynabench.common import severity_schedule, perturbed_segment  # noqa: E402
from dynabench.timeseries import load_series, perturb_windows  # noqa: E402
from dynabench.vision import _download_cifar_hf, _read_cifar_parquet, perturb_images  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--vision-config", type=Path, default=Path("configs/server_vision_r2.yaml"))
parser.add_argument("--series-config", type=Path, default=Path("configs/server_timeseries_r2.yaml"))
parser.add_argument("--analysis", type=Path, required=True)
parser.add_argument("--vision-results", type=Path, required=True)
parser.add_argument("--forecast-results", type=Path, required=True)
parser.add_argument("--trace", type=str, default="seed0-level-s1-pulse-ogd_replay.csv")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import gridspec  # noqa: E402

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

vcfg = yaml.safe_load(args.vision_config.read_text())
scfg = yaml.safe_load(args.series_config.read_text())
T, t0, t1, P, L = (int(vcfg[k]) for k in ("stream_batches", "onset", "release", "period", "ramp_length"))

fig = plt.figure(figsize=(10.5, 11.0))
outer = gridspec.GridSpec(3, 1, height_ratios=[0.85, 2.6, 1.35], hspace=0.62, figure=fig)

def heading(row, text, x=0.01):
    pos = outer[row].get_position(fig)
    fig.text(x, pos.y1 + 0.032, text, fontsize=10, fontweight="bold", va="bottom")


# (a) schedules -------------------------------------------------------------------------------------------------
ga = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[0], wspace=0.25)
for j, shape in enumerate(["step", "ramp", "pulse", "recurring"]):
    ax = fig.add_subplot(ga[0, j])
    s = [severity_schedule(t, shape, 1.0, t0, t1, P, L) for t in range(T)]
    ax.step(range(T), s, where="post", color="black", lw=1.4)
    ax.fill_between(range(T), 0, s, step="post", color="gray", alpha=0.15)
    ax.set_ylim(-0.05, 1.15)
    ax.set_title(shape, fontsize=10)
    ax.set_xlabel("batch", fontsize=8)
    ax.tick_params(labelsize=7)
    if j == 0:
        ax.set_ylabel("severity $s_t$", fontsize=8)
    for x in (t0, t1):
        ax.axvline(x, color="gray", ls=":", lw=0.8)
heading(0, "(a) registered perturbation schedules")

# (b) real CIFAR-10 images ----------------------------------------------------------------------------------------
train_path, test_path = _download_cifar_hf(Path(vcfg["data_dir"]))
x_test, y_test = _read_cifar_parquet(test_path)
rng = np.random.default_rng(int(vcfg["seed"]))
picks = rng.choice(len(x_test), size=3, replace=False)
families = ["gaussian_noise", "contrast", "gaussian_blur", "compound"]
severities = [0.0, 0.6, 1.0]
gb = gridspec.GridSpecFromSubplotSpec(len(families), len(severities) * 3 + 2, subplot_spec=outer[1], wspace=0.04, hspace=0.06, width_ratios=[1, 1, 1, 0.25, 1, 1, 1, 0.25, 1, 1, 1])
images = torch.from_numpy(x_test[picks])
for r, family in enumerate(families):
    for c, sev in enumerate(severities):
        pert = perturb_images(images.clone(), sev, family, seed=0, t=0) if sev > 0 else images
        for k in range(3):
            ax = fig.add_subplot(gb[r, c * 4 + k])
            ax.imshow(pert[k].permute(1, 2, 0).numpy(), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if k == 0 and c == 0:
                ax.set_ylabel(family.replace("_", "\n"), fontsize=10, rotation=0, ha="right", va="center", labelpad=8)
            if r == 0 and k == 1:
                ax.set_title(f"severity {sev:g}" + ("  (clean)" if sev == 0 else "  (CIFAR-10-C level %d)" % round(5 * sev)), fontsize=10, pad=6)
heading(1, "(b) CIFAR-10 test images under the registered corruption families")

# (c) real ETTh1 segment --------------------------------------------------------------------------------------------
series, _ = load_series(scfg)
rows = len(series)
source_end = int(rows * float(scfg["source_fraction"]))
mean, std = series[:source_end].mean(0), series[:source_end].std(0) + 1e-6
z = (series - mean) / std
seg = z[source_end : source_end + 240]  # ten days of hourly rows from the stream region
channel = 6  # OT
gc = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], wspace=0.28, width_ratios=[1.0, 1.15])
ax = fig.add_subplot(gc[0, 0])
ax.plot(seg[:, channel], color="black", lw=1.1, label="ETTh1 OT (standardized)")
onset_row = 120
for family, color in (("level", "tab:red"), ("scale", "tab:blue"), ("noise", "tab:green")):
    x = seg[None, onset_row:, :].astype("float32")
    px, _ = perturb_windows(x, x, 1.0, family, seed=0, t=0)
    ax.plot(range(onset_row, 240), px[0, :, channel], color=color, lw=1.0, alpha=0.9, label=f"{family} (s = 1.0)")
ax.axvline(onset_row, color="gray", ls=":", lw=0.8)
ax.set_xlabel("hour within segment", fontsize=8)
ax.set_ylabel("standardized value", fontsize=8)
ax.tick_params(labelsize=7)
ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, columnspacing=1.4, handlelength=1.6, borderaxespad=0.0)
heading(2, "(c) ETTh1 segment under the forecasting perturbations")

# (d) measured response curve ---------------------------------------------------------------------------------------
trace_path = args.forecast_results / "traces" / args.trace
trace = pd.read_csv(trace_path)
metrics = pd.read_csv(args.analysis / "metrics_per_trace.csv")
meta = trace.iloc[0]
row = metrics[(metrics["method"] == meta["method"]) & (metrics["family"] == meta["family"]) & (metrics["shape"] == meta["shape"]) & (metrics["seed"] == meta["seed"]) & (np.isclose(metrics["severity_max"], meta["severity_max"]))].iloc[0]
ax = fig.add_subplot(gc[0, 1])
p = trace["performance"].to_numpy()
ax.plot(p, color="tab:blue", lw=1.4, label=f"{meta['method']} skill")
sev = trace["severity"].to_numpy()
ax.fill_between(range(len(p)), 0, 1, where=sev > 0, color="gray", alpha=0.10, transform=ax.get_xaxis_transform())
ax.axhline(row["p_pre"], color="gray", ls="--", lw=0.8)
ax.axhline(row["p_pre"] - float(scfg["safety_delta"]), color="tab:red", ls="--", lw=0.8)
floor = row["p_pre"] - float(scfg["safety_delta"])
ax.fill_between(range(len(p)), p, floor, where=p < floor, color="tab:red", alpha=0.25, interpolate=True)
seg_start, seg_end = perturbed_segment(meta["shape"], len(p), int(meta["onset"]), int(meta["release"]), int(meta["period"]))
if row["t50_censored"] == 0 and row["no_impact"] == 0:
    # the half-life span is drawn above the frame so it never crosses the response curve
    ax.annotate("", xy=(seg_start + row["t50"], 1.055), xytext=(seg_start, 1.055), xycoords=("data", "axes fraction"),
                textcoords=("data", "axes fraction"), annotation_clip=False,
                arrowprops={"arrowstyle": "|-|", "lw": 1.0, "clip_on": False})
    ax.text(seg_start + row["t50"] / 2, 1.13, "$T_{50}$", ha="center", va="bottom", fontsize=8,
            transform=ax.get_xaxis_transform(), clip_on=False)
text = (f"$I$ = {row['impact']:.3f}    $T_{{50}}$ = {row['t50']:.0f}{' (censored)' if row['t50_censored'] else ''}"
        f"    $O$ = {row['overshoot']:.3f}    $H$ = {row['hysteresis']:.3f}\n"
        f"$R^{{\\mathrm{{safe}}}}$ = {row['safety_regret']:.2f}    $F$ = {row['forgetting']:.3f}"
        f"    $\\bar p$ = {row['auc']:.3f}    $K$ = {row['cost_seconds'] * 1000:.0f} ms")
# the metric vector sits below the axes so it never covers the response curve
ax.text(0.5, -0.24, text, transform=ax.transAxes, fontsize=7, ha="center", va="top",
        bbox={"boxstyle": "round", "fc": "white", "ec": "gray", "lw": 0.5})
ax.set_ylim(-1.02, 1.02)
ax.set_xlabel("batch", fontsize=8)
ax.set_ylabel("batch skill score", fontsize=8)
ax.tick_params(labelsize=7)
heading(2, f"(d) measured response curve: {meta['method']}, {meta['family']} / {meta['shape']}, s = {meta['severity_max']:g}, seed {meta['seed']}", x=0.50)

args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output, bbox_inches="tight")
print("wrote", args.output, "trace", trace_path.name)
