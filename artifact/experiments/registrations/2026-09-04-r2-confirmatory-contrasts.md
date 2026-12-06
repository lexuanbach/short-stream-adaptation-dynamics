# Confirmatory contrasts for registration r2 (written before any r2 aggregate was inspected)

Registration `2026-09-04-r2.md` re-executes both domains with independent seed--scenario streams. The r2 forecasting streams are new data relative to the v1/v2 runs on which the exploratory forgetting reversals were found. The following contrasts are therefore frozen as **confirmatory** for r2, with the analysis procedure fixed here, before the r2 forecasting traces are analysed.

## Hypotheses (forecasting domain)

For each pair $(a,b)$ below, H0: not both $\Delta\bar p(a,b)>0$ and $\Delta F(a,b)>0$, where $\Delta(a,b)=a-b$, $\bar p$ is the temporal mean of the skill score over the stream (the quantity called AUC in the v1--v4 drafts), and $F$ is clean-probe forgetting.

1. `eg_ensemble` vs `frozen`
2. `ogd_replay` vs `frozen`
3. `ogd_replay` vs `ogd_periodic_reset`

Each hypothesis is confirmed only if both one-sided paired tests reject at the family-wise level 0.05 after Holm adjustment over the three pairs (six one-sided p-values combined per pair as the maximum, then Holm over three).

## Units and tests

- Primary: paired differences over the 130 independent seed--scenario clusters of r2 (cluster is a valid unit in r2 by construction of `stream_seed`), one-sided paired $t$ test.
- Secondary (robustness): paired differences over per-seed means ($n=5$), one-sided paired $t$ test; reported alongside, not used for the decision.

## Additional prespecified analyses

- Compound-shift prediction recomputed with seed-level units (per-seed means).
- Half-life reported by strata: fraction with no measurable impact, fraction censored, and the conditional median half-life among measurable and recovered streams.
- Fixed-reference forecasting performance $p^{\mathrm{fix}}_t = 1-\mathrm{MSE}_t/\mathrm{MSE}^{\mathrm{naive}}_{\mathrm{src}}$, where the denominator is the last-value forecaster's MSE on the source validation block (a constant computed once and digested), reported beside the co-moving skill score; the metric vector is recomputed on $p^{\mathrm{fix}}$ as a sensitivity analysis.
- Detectable-effect analysis: for each metric and domain, the smallest paired difference detectable with power 0.8 at $\alpha=0.05$ given the observed cluster-level and seed-level standard deviations.

## Vision fine-clock study (registered here, executed after r2)

`configs/server_vision_clock.yaml`: batch size 32, 320 batches, onset 80, release 200, half-period 60, ramp 80, probe every 40 batches; families Gaussian noise, contrast, Gaussian blur at severity 1.0; shapes step and pulse; seeds 0--4 with independent scenario streams; all ten policies. Purpose: measure whether statistics-based adaptation exhibits a resolvable half-life at a four-times finer clock. No decision is attached; the study is descriptive.
