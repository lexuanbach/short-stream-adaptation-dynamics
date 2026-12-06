# Authoritative results

## Unclipped forecasting clean-probe sensitivity

- `results/server-forecasting-raw-probe-20260905`: 520 verified traces over five seeds, four confirmatory policies, and the complete 26-scenario grid. The run ledger SHA-256 is `2b66130dd29b63b4679cbd11f5da229ab69ebfbeb646e64c53c73363b9c88569`. The source checkpoint SHA-256 is `816d874127760c1b4ef3bacb93c59ba310071eae127d804eb956a0ab16587c03`.
- `results/unclipped-probe-analysis-v2`: raw-MSE and log-MSE summaries with a verifier-readable trace-level digest manifest. The summary SHA-256 is `ef722758a02d0d277a4a05730f26020812ca9c590caf89e885b8a609cfd639fa`.

All policies start from clean-probe MSE 0.647. Final MSE is 0.647 for `frozen`, 0.875 for `ogd_periodic_reset`, 1.206 for `ogd_replay`, and 1.385 for `eg_ensemble`. Paired differences in log final-to-initial MSE are 0.582 [0.520, 0.643] for ensemble minus frozen, 0.576 [0.514, 0.639] for replay minus frozen, and 0.305 [0.257, 0.352] for replay minus periodic reset. Each interval uses the five seedwise complete-factorial means.

## Forecasting source-statistics probe

- `results/server-forecasting-probe-r3-20260905`: 1,040 verified traces over five seeds, eight policies, and the complete 26-scenario grid.
- `results/forecasting-source-probe-analysis-v2`: native and source-statistics probe summaries with trace-level hashes and seed-level intervals.

Every policy starts from the same clipped skill reference, $g_0=-0.135$. Restoring source input statistics changes only `online_norm`: native forgetting is 0.849 [0.830, 0.868], while source-statistics forgetting is exactly 0. The three gradient-policy confirmatory contrasts are unchanged.

The manuscript draws its numerical claims from the following immutable inputs and derived outputs.

- Principal vision traces: `results/server-vision-r2-20260904` (1,300 traces in three shards; source-model SHA-256 `3be56a2694021fa34e44679d7521c0d1509b4429e5ffd0cd6e129bd1c9a2553b`).
- Principal forecasting traces: `results/server-forecasting-r2-20260904` (1,040 traces; label delay 2; source-model SHA-256 `816d874127760c1b4ef3bacb93c59ba310071eae127d804eb956a0ab16587c03`).
- Principal derived analysis: `results/analysis-r2` (`summary.json` SHA-256 `bfd23c8761e66b54141363414a8ce2387f09dc07fa28596a12b6c8129c5f9fd4`).
- Fine-clock frozen-BatchNorm study: `results/server-vision-fable-probe-20260904` (240 traces in three shards; source-model SHA-256 `629ee740df61086c591c5567ed6cb7dacdbdb771f389f505647bb28dcad6b720`).
- Exactly disjoint ETTh1 study: `results/server-forecasting-nonoverlap-20260904` (416 traces; source-model SHA-256 `816d874127760c1b4ef3bacb93c59ba310071eae127d804eb956a0ab16587c03`).
- Coverage study: `results/ci-validation-20260904` (`coverage.csv` SHA-256 `ea0207cf478681b1db39b50ef26deaa89ce9aebe6cf593d7c858a9273c79eaa5`).
- Supplemental derived analysis: `results/fable-closure-analysis` (`summary.json` SHA-256 `df0999844e9b7e31464d4ffafdbe64db5fd7c86d253edd4fc2cb95487b6d3d33`; 1,696 bound input trace digests; directional criterion passed).

The principal design is frozen in `experiments/registrations/2026-09-04-r2.md` and `experiments/registrations/2026-09-04-r2-confirmatory-contrasts.md`. The construct and dependence checks are frozen in `experiments/registrations/2026-09-04-fable-closure.md`.

Run the trace, executed-code, and source-model integrity checks with:

```bash
./check_results.sh
PYTHONPATH=src python3 -m dynabench.cli verify \
  --result results/server-vision-fable-probe-20260904
PYTHONPATH=src python3 -m dynabench.cli verify \
  --result results/server-forecasting-nonoverlap-20260904
```

Rebuild the supplemental tables and provenance binding with:

```bash
PYTHONPATH=src python3 analyze_fable_closure.py \
  --principal-analysis results/analysis-r2 \
  --principal-forecasting results/server-forecasting-r2-20260904 \
  --forecast-config configs/server_timeseries_r2.yaml \
  --nonoverlap results/server-forecasting-nonoverlap-20260904 \
  --nonoverlap-config configs/server_timeseries_nonoverlap.yaml \
  --vision-probe results/server-vision-fable-probe-20260904 \
  --vision-config configs/server_vision_fable_probe.yaml \
  --coverage results/ci-validation-20260904 \
  --output results/fable-closure-analysis
```

## Figure regeneration

```bash
python render_figures.py \
  --analysis results/analysis-r2 \
  --results results/server-vision-r2-20260904 results/server-forecasting-r2-20260904 \
  --output ../manuscript/03_experiments/figures
python make_overview_figure.py \
  --analysis results/analysis-r2 \
  --vision-results results/server-vision-r2-20260904 \
  --forecast-results results/server-forecasting-r2-20260904 \
  --output ../manuscript/03_experiments/figures/overview.pdf
```
