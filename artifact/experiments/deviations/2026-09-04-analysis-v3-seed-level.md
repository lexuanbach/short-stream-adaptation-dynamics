# Deviation note: seed-level inference, derived analysis v3 (4 September 2026 (evening, local time))

Reviewer 2 of the internal review pass identified a design flaw in the registered statistical protocol. Both domain adapters draw the stream sample (`vision.py`, `indices = default_rng(seed).integers(...)`; `timeseries.py`, the stream offset) and the perturbation noise (`seed * 1009 + t`) from the seed alone, so the 26 scenarios of one seed replay the same images or windows and the same noise realisations. The registered "seed--scenario cluster" is therefore not an independent unit; the number of independent replicates per domain is the number of seeds (five), not 130. The registered cluster bootstrap is optimistic, and the sentence in the pre-review draft claiming that independence "holds by construction for the stream sampling" was wrong.

`results/analysis-v3` adds, for each domain, a seed-level analysis that aggregates every metric to per-seed means over clusters and uses (i) seed-level $t$ intervals ($n=5$) for policy means and for paired policy differences, (ii) the same reversal definition applied to those intervals, and (iii) Kendall's $\tau$ point estimates with a seed bootstrap. The registered cluster-level outputs are still produced, unchanged, and are reported in the manuscript as the registered analysis; the seed-level analysis is the inferential basis for every claim. Nothing was re-executed; the fix uses the existing immutable traces.

Outcome: at the seed level no registered reversal (safety regret or half-life) survives in either domain; three exploratory forgetting reversals survive in forecasting.

Post-registration `analysis.py` digest prefix: recorded in `results/analysis-v3/execution_source.json`.
