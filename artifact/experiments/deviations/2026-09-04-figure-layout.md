# Deviation note: response-curve figure layout (4 September 2026)

Before any registered server aggregate was inspected, `src/dynabench/analysis.py::make_figures` was changed so that the response-curve grid places the compound hold-out in its own column instead of treating it as a family row, and draws a shared legend. The change affects only the layout of `figures/response_curves_<domain>.pdf`. No metric definition, bootstrap, ranking, table, or numeric output is touched. The registered hash of `analysis.py` in `registrations/2026-09-04-v1.md` therefore no longer matches the executing analysis module; the derived analysis directory records the executed module copy and its digest.

Registered `analysis.py` SHA-256: `b41d1ec0ac2e5eae3edd17d2ddf9364bc9e6a7a49539237af2abd7794e8a4cbe`.

## Addendum: verifier extension (4 September 2026)

`cli.verify` originally required a run ledger and therefore reported the ledger-less coverage-study directory as failing. It now verifies the executed-code snapshot of ledger-less directories (coverage study, derived analyses). The change is to the verifier only; the coverage study itself ran under the registered `civalidation.py` and `cli.py` (digests recorded in its `execution_source.json`). Registered `cli.py` SHA-256: `36b34f043881145c0291db8591d35e75f95da6e8ea56c103f97f7803795987b4`.
