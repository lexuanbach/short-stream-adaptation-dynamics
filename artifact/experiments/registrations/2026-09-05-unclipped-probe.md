# Unclipped forecasting clean-probe registration

## Motivation

The bounded clean-probe skill score reaches its floor on severe forecasting traces. This run records the raw clean-probe mean squared error and the naive-reference mean squared error before and after adaptation. It tests whether the three registered source-retention contrasts persist without clipping.

## Frozen design

- Dataset, source split, source seed, architecture, stream generator, label delay, perturbations, seeds, and metric constants match `server_timeseries_probe_r3.yaml`.
- The four policies are `frozen`, `eg_ensemble`, `ogd_replay`, and `ogd_periodic_reset`. They cover every policy in the three registered retention contrasts.
- Each stream records native and source-statistics probe MSE at the initial and final probes.
- The primary retention quantity is `log(final MSE / initial MSE)`. Positive values denote clean-probe degradation without a score floor.
- Inference averages each policy within seed over the complete factorial. Paired policy contrasts use the five seed means and ordinary two-sided 95 percent t intervals.
- The three comparisons are `eg_ensemble` minus `frozen`, `ogd_replay` minus `frozen`, and `ogd_replay` minus `ogd_periodic_reset`.

## Decision rule

The unclipped analysis corroborates a registered direction when the paired mean log-MSE-ratio contrast is positive and its two-sided 95 percent interval excludes zero. All contrasts and intervals are reported regardless of outcome.

## Execution

The run uses the shared NVIDIA GB10 host `gx10`. The planned result directory is `results/server-forecasting-raw-probe-20260905`. A separate derived directory will contain the immutable input manifest, seed summaries, and contrast table.
