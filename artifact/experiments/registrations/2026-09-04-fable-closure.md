# Prospective registration: frozen-BN probes and non-overlapping ETTh1 segments

Date frozen: 4 September 2026, before execution or inspection of either result package.

This supplemental study addresses two construct and dependence questions left by the principal r2 study. It does not replace the original registered endpoints. New outputs must be written to new directories and must retain executed-code, configuration, environment, source-model, trace, and ledger hashes.

## Study A: frozen-BatchNorm clean probes at the fine clock

Configuration: `configs/server_vision_fable_probe.yaml`  
Planned output: `results/server-vision-fable-probe-20260904`

- CIFAR-10, the same trained ResNet-18 checkpoint as the verified fine-clock study.
- Fresh experimental seeds 5--9.
- Batch size 32, 320 batches, onset 80, release 200, step and pulse shapes, three corruption families at severity 1.0.
- Eight behaviorally distinct policies: `source`, `bn_adapt`, `tent`, `sar`, `eata_style`, `cotta_style`, `rdumb_style`, and `t3a_style`.
- At each scheduled clean probe, report both the policy-native forward mode and a frozen-BN mode. The latter temporarily evaluates every BatchNorm layer with the stored source running mean and variance, then restores the original flags. It isolates persistent parameter/prototype change from transductive re-estimation on the clean probe batch.
- For `t3a_style`, record the number of pseudo-support candidates, the number retained beyond source classifier anchors, the number of capacity replacements that retain the incoming candidate, and mean cosine drift of the resulting class prototypes from their initial directions.

The analysis reports paired native and frozen-BN forgetting by policy with seed--scenario cluster-bootstrap 95% intervals. It also reports the fine-clock half-life strata. This is a construct-diagnostic study; no method-ranking claim is attached.

## Study B: exactly non-overlapping ETTh1 natural segments

Configuration: `configs/server_timeseries_nonoverlap.yaml`  
Planned output: `results/server-forecasting-nonoverlap-20260904`

- Use the same verified ETTh1 object and trained forecasting checkpoint as r2.
- The post-source pool yields 6,849 valid window starts. Each 80-by-32 stream consumes 2,560 consecutive starts. Two disjoint registered segments are therefore used: offsets 0 and 4,289. Their window-start ranges are `[0,2560)` and `[4289,6849)`.
- Run the complete 26-scenario grid and all eight forecasting policies on each segment. Perturbation randomness remains scenario-specific.
- Treat the natural segment, not the seed--scenario pair, as the replicate. With only two natural segments, report segment-specific estimates and no asymptotic p-value or confidence interval.
- Re-evaluate the three forecasting contrasts frozen before r2 aggregation: `eg_ensemble` versus `frozen`, `ogd_replay` versus `frozen`, and `ogd_replay` versus `ogd_periodic_reset`.

The directional replication criterion is that both `delta mean performance > 0` and `delta forgetting > 0` hold separately in both non-overlapping natural segments for each contrast. Failure is reported without substituting another segment or contrast.

## Principal-study overlap audit

The supplemental analysis reconstructs or reads every r2 ETTh1 offset, reports the full offset range, number of unique offsets, and the distribution of pairwise segment overlap. It also reports each confirmatory contrast within five prespecified equal-count offset strata. The paper must describe r2 uncertainty as conditional on the observed ETTh1 series and use the non-overlapping study for natural-segment replication.

## Distinct-policy analysis

The revised pairwise screen excludes the two exact behavioral aliases `tent_episodic = bn_adapt` and `anchor_reset = tent`. Vision forgetting is omitted from ranking and pairwise inference because the policy-native probe cannot measure statistics-only drift. Descriptive traces for all original labels remain archived.

## Frozen inputs

| File | SHA-256 |
|---|---|
| `src/dynabench/vision.py` | `58031fab868b0db9874f5422d46a2ed1a87c803b01fd8e0557d46dca1ae818c3` |
| `src/dynabench/timeseries.py` | `4f4553b1a7b18cdc7ae5935d32b50815920b37373ddaaddc81b40a1127d2e9eb` |
| `configs/server_vision_fable_probe.yaml` | `27ebfb85ad6c00d0d06c693e6db94ef951ae2aa55dc22a320970ca1756fe11c0` |
| `configs/server_timeseries_nonoverlap.yaml` | `8eaf691fe31a058262de0d226a2ab72375c4a850c0ef72ac3867cd2fa22d4a78` |

Source checkpoints are copied byte-for-byte from the corresponding verified registered study; their digests are checked in each new execution record.
