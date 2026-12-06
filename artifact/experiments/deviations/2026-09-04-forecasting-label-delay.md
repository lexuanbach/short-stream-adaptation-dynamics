# Deviation note: forecasting label delay and re-execution (4 September 2026, evening)

Reviewer 3 of the internal review pass found that the registered forecasting adapter's label-delay justification was wrong. A stream batch holds 32 windows with consecutive start rows (stride 1); with lookback 96 and horizon 24, the targets of batch $t$ end 151 rows after its first start, whereas the targets of batch $t+1$ begin 128 rows after it. Revealing batch $t$'s targets before predicting batch $t+1$ therefore exposes 24 rows that are also target rows of batch $t+1$. Gradient policies in `results/server-forecasting-20260904` were trained on values they were then scored on, which favours them over the frozen and normalization-only policies.

Correction: `label_delay_batches` was added to the forecasting adapter (default 1 reproduces the registered behaviour) and set to 2 in `configs/server_timeseries_v2.yaml`, so that batch $t$'s targets (ending at row 151) are revealed only before batch $t+2$ (targets beginning at row 160). Everything else in the configuration is identical to the registered run. The corrected study is `results/server-forecasting-v2-20260904`; the registered directory is retained, labeled as leaking, and not used for any claim.

Digests before execution:

| File | SHA-256 prefix |
|---|---|
| `src/dynabench/timeseries.py` (with `label_delay_batches`) | `8f862bcaeb16cd44` |
| `configs/server_timeseries_v2.yaml` | `8698cb874dd794c4` |

The derived analysis that uses the corrected run is `results/analysis-v4` (vision registered traces + forecasting v2 traces + coverage study), produced with the seed-level inference of `2026-09-04-analysis-v3-seed-level.md`. The manuscript reports only v4 numbers for the forecasting domain.
