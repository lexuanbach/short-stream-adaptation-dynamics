# Deviation note: presentational changes to `analysis.py` after the r2 analysis (5 September 2026)

`results/analysis-r2` was produced by `analysis.py` with SHA-256 prefix `fc4c274564ed1fac`, recorded in its `execution_source.json`. After that directory was written, `analysis.py` was changed for presentation only, in response to the internal round-2 review:

1. readable metric names in the rank-agreement tables (`METRIC_LABELS`);
2. a "reversed on" column, four-decimal $\Delta\bar p$, and a one-line note for the empty case in the reversal tables;
3. numbered points with a side legend in the cost/recovery figures, and $\bar p$, $K$, $R^{\mathrm{safe}}$ axis and column labels in place of AUC and $E$;
4. negative-zero normalisation in the number formatter.

No estimator, interval procedure, metric definition, or numeric output is affected. The manuscript's tables and figures are regenerated from the unchanged `results/analysis-r2` CSVs by `render_tables.py`, `render_extra_tables.py`, and `render_figures.py`; the shipped code therefore has SHA-256 prefix `c39cb5f1461feb97` while the recorded execution digest remains `fc4c274564ed1fac`. Re-running `dynabench analyze` with the shipped code reproduces the same CSV values; the registered directory is not overwritten.
