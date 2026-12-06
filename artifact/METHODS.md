# Methods and implementation boundaries

This file fixes how each adaptation policy, perturbation, and metric must be described. The principal execution is registration r2 (`experiments/registrations/2026-09-04-r2.md`): scenario-specific stream draws in both domains and a two-batch forecasting label delay. Earlier development directories are retained for provenance but supply no paper estimate. The executable definitions are in `src/dynabench/`; this prose explains them and records every departure from a published namesake. It does not override the frozen configurations.

## Perturbation API

`severity_schedule(t, shape, s_max, onset, release, period, ramp_length)` in `common.py` returns \(s_t\in[0,s_{\max}]\). Registered constants: 80 batches, onset 20, release 50, half-period 15, ramp length 20. Shapes: `step`, `ramp`, `pulse`, `recurring`; `compound` uses the step schedule with a joint family. Each domain adapter's `perturb` call is deterministic given `(seed, t)`.

Vision families map \(s\in[0,1]\) by linear interpolation over the CIFAR-10-C level-1..5 parameters (Gaussian noise standard deviation 0.04--0.10; contrast factor 0.75--0.15; Gaussian blur sigma 0.4--1.0). Registered levels 0.6 and 1.0 therefore coincide with CIFAR-10-C levels 3 and 5. `compound` applies Gaussian noise then contrast at the same severity. Blur uses a 5x5 depthwise Gaussian kernel with reflect padding.

Forecasting families act on standardized windows and targets jointly: `level` adds \(s\) to every channel, `scale` multiplies by \(1+s\), `noise` adds \(s\cdot\mathcal N(0,1)\) to both inputs and targets, and `compound` applies level then scale. Because targets are perturbed consistently, level and scale are learnable shifts while noise is irreducible.

## Vision policies (CIFAR-style ResNet-18)

All Tent-family policies place every BatchNorm layer in batch-statistics mode (`track_running_stats=False`, running buffers retained but unused) and optimise only the affine parameters with SGD, momentum 0.9, learning rate 0.001. Predictions are taken from the forward pass that precedes the update, as in the Tent reference protocol. The principal probe uses the policy's native forward mode without updating. The supplemental frozen-statistics probe temporarily evaluates against stored source BatchNorm statistics, then restores all module flags before the stream resumes.

| Policy | Implementation | Must not be described as |
|---|---|---|
| `source` | frozen model, eval mode | -- |
| `bn_adapt` | batch statistics only, no gradients | -- |
| `tent` | mean-entropy minimisation on BN affine parameters | bitwise Tent reproduction |
| `tent_episodic` | Tent update followed by a reset after every batch | -- |
| `sar` | entropy filter at \(0.4\log C\), two-step sharpness-aware update with radius 0.05 on the filtered entropy, model recovery when the EMA of the second-step loss falls below 0.2; independent implementation. With \(C=10\) the filtered entropy is usually below 0.2, so the recovery reset fired on 67 of 80 batches on average in the registered run and the policy behaves close to `tent_episodic`; the 0.2 constant is SAR's ImageNet value and was not re-tuned | the official SAR code or its ImageNet configuration |
| `eata_style` | entropy filter at \(0.4\log C\), sample weights \(\exp(E_0-\text{ent})\), plus a uniform L2-to-source penalty (coefficient 1.0) on the adaptive parameters | EATA, whose anti-forgetting term is Fisher-weighted and estimated from source data, and whose redundancy filter is omitted here |
| `cotta_style` | full-parameter student updated with Adam (lr 0.001) toward an EMA teacher (0.999); when the teacher's batch-mean confidence is below 0.92 the teacher target averages the unaugmented view and 4 augmented views (flip, roll by up to 2 pixels, noise 0.01), i.e. 5 views; stochastic restoration with probability 0.01; teacher prediction is served | CoTTA, whose augmentation set, confidence threshold calibration, and 32-view averaging are not reproduced |
| `rdumb_style` | Tent with a hard reset every 15 batches (1,920 images) | RDumb, which resets an EATA learner every 1,000 samples |
| `anchor_reset` | Tent with a reset when the relative L2 drift of the adaptive parameters from source exceeds 0.05 | PeTTA, which senses divergence in feature space and adjusts regularisation rather than resetting on parameter distance |
| `t3a_style` | frozen backbone; per-class prototypes are the mean of a support set of at most 20 normalised vectors consisting of the normalised classifier weight and the lowest-entropy support features; logits are cosine products without a temperature; supplemental traces record candidate count, retained count, capacity replacements, and cosine prototype drift | T3A's exact filtering schedule; note that its untempered logits produce flat probabilities, which affects the calibration metric |

## Forecasting policies (windowed MLP on ETTh1)

The source model maps a 96-step window of all seven channels to a 24-step multivariate forecast through one hidden layer of 256 units. Labels for batch \(t\) are revealed before batch \(t+1+d\) is predicted, where `label_delay_batches` \(=1+d\). A development configuration with a one-batch delay exposed 23 rows of the next batch's target support. The principal r2 configuration uses two batches (`configs/server_timeseries_r2.yaml`), which is leak-free because the horizon is no larger than the batch size. All gradient policies use Adam.

| Policy | Implementation | Must not be described as |
|---|---|---|
| `frozen` | no adaptation | -- |
| `online_norm` | frozen weights; inputs re-standardised by an exponential moving mean/std (rate 0.2) of the windows revealed so far (the statistics therefore lag by the label delay) and outputs de-standardised; uses no labels | RevIN, which is trained end to end with per-instance statistics |
| `ogd` | one Adam step (lr 0.001) per revealed batch | -- |
| `ogd_high_lr` | as `ogd` with lr 0.01 | -- |
| `ogd_replay` | `ogd` on the revealed batch concatenated with 32 windows sampled from a 256-window buffer | experience-replay methods with learned retrieval (e.g. FSNet, ER-TS) |
| `ogd_periodic_reset` | `ogd` with a reset every 15 batches | -- |
| `ogd_l2sp` | `ogd` with an L2-to-source penalty (coefficient 0.01) | EWC or Fisher-weighted regularisation |
| `eg_ensemble` | frozen and `ogd` learners mixed by exponentiated-gradient weights (rate 1.0, floor 0.001) on revealed losses | OneNet, which uses an online convex programming combiner with learned long/short-term branches |

## Performance and calibration signals

- Vision: \(p_t\) is batch accuracy over 128 images; \(c_t\) is 10-bin expected calibration error on the batch.
- Forecasting: \(p_t\) is the skill score \(1-\mathrm{MSE}_t/\mathrm{MSE}^{\text{naive}}_t\) against the last-value forecaster evaluated on the same perturbed batch, clipped below at \(-1\); \(c_t\) is the absolute gap between the empirical coverage of the source-calibrated 90% residual interval and 0.90.
- Clean probe: 512 held-out CIFAR-10 test images or 256 source-period ETTh1 windows, evaluated before batch 0, every 10 batches, and after the last batch. Forgetting \(F\) uses the first and last probe values.

## Cost measurement

`batch_seconds` brackets the policy's per-batch work (prediction plus adaptation, including any resets) with CUDA synchronisation; it excludes perturbation generation, probe evaluation, and CSV serialisation. `peak_memory_mib` is the running maximum of `torch.cuda.max_memory_allocated` after the stream's reset. The node was shared with an unrelated LLM server and the P12 replication throughout; environment records store the 1-minute load average. Energy is not measured.

## Metric functional conventions

Constants: pre-shift window 10 batches, safety margin 0.10, causal smoothing window 3, impact window 2 batches, minimum impact 0.01. The perturbed segment is \([20,80)\) for step, ramp, and compound; \([20,50)\) for pulse; \([20,35)\) for recurring. The hysteresis window is \([60,70)\) for pulse and the second half of the final off-phase for recurring (batches 72--79). Half-life and overshoot are searched from two batches after onset so that the two-batch impact reference and the smoothed trajectory are comparable.

## Statistical conventions

The paired unit is the seed--family--severity--shape stream cluster. In r2, each cluster draws its stream sample and perturbation noise from a seed derived from the pair `(seed, scenario)` via `common.stream_seed`. Vision image draws support cluster-level inference conditional on the finite pool and shared source model. ETTh1 offsets are distinct random draws, but their 2,560-start natural segments overlap inside a 6,849-start pool. Cluster-bootstrap intervals are thus conditional on the observed series and sampling scheme. The supplemental analysis reports the realized overlap, checks effect direction within five offset strata, and repeats the complete scenario grid on two exactly disjoint natural segments. A seed-level $t$ analysis ($n=5$) remains a sensitivity check.

A pair is "reversed" when its temporal-mean difference and its safety-regret (or half-life) difference both have 95% intervals excluding zero and share a sign, meaning the policy better on average is worse on the trajectory metric. That screen is applied to all pairs without multiplicity adjustment and is reported as a screen. The three forecasting forgetting contrasts named in `registrations/2026-09-04-r2-confirmatory-contrasts.md` are confirmatory: one-sided paired tests on both differences, combined as the larger p-value per pair, then Holm-adjusted over the three pairs. Sensitivity analyses vary the pre-shift window, the safety margin, and the smoothing window and are reported without being used for selection.
