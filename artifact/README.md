# Trajectory evaluation protocol artifact

This artifact generates response-curve traces of adaptive models under controlled perturbations in two domains, computes the prespecified metric vector, runs complete-stream ranking comparisons, validates interval procedures on synthetic curves, and renders manuscript tables and figures. The directory name is retained for provenance; the manuscript uses the descriptive name ``trajectory evaluation protocol.''

## Quick check

The smoke configurations use the public scikit-learn digits dataset and a synthetic multichannel series, exercising every policy, perturbation shape, metric, and analysis interface:

```bash
python -m pip install -e .
pytest -q
./run_smoke.sh results/smoke
```

The script refuses to overwrite an existing output directory. Smoke results establish pipeline integrity only and must never be presented as evidence.

## Two-domain study

```bash
./run_full.sh results/server-vision-20260904 results/server-forecasting-20260904 3
```

`prepare` trains and checksums the source model (CIFAR-10 ResNet-18 from the SHA-256-checked Hugging Face Parquet objects; ETTh1 MLP from the checksummed CSV) and freezes the probe/pool split. `run` replays every seed--scenario--policy stream; vision streams are sharded by seed into `shard-k/` directories that share one source checkpoint. Each directory records `environment.json`, the resolved configuration, a copy and SHA-256 of every executed module, the source-model digest, one CSV trace per stream, and `run_ledger.csv` with per-trace digests.

The registered gx10 environment used Python 3.12, PyTorch 2.12.0+cu130, and an NVIDIA GB10 shared with unrelated jobs; exact package versions are in `requirements-server-lock.txt`.

## Interval validation

```bash
PYTHONPATH=src python3 -m dynabench.cli validate-ci --config configs/ci_validation.yaml --output results/ci-validation-20260904
```

## Analysis

```bash
PYTHONPATH=src python3 -m dynabench.cli analyze \
  --config configs/server_vision_r2.yaml \
  --results results/server-vision-r2-20260904 results/server-forecasting-r2-20260904 \
  --coverage results/ci-validation-20260904 \
  --output results/analysis-r2
```

The derived directory records every input trace path and digest in `analysis_sources.json`, writes `metrics_per_trace.csv`, per-domain method summaries with cluster-bootstrap intervals, rank-agreement and pairwise-reversal tables, compound-shift prediction, sensitivity, `figures/*.pdf`, `tables/*.tex`, and `summary.json`. Analysis constants come from the configuration passed on the command line; the two registered configurations share identical metric constants.

Verify any registered or derived directory with:

```bash
PYTHONPATH=src python3 -m dynabench.cli verify --result results/server-vision-20260904
```

The supplemental closure analysis adds the frozen-statistics probe, T3A update counters, ETTh1 overlap diagnostics, the disjoint-segment experiment, distinct-policy power, and two-estimand coverage tables:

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

`./check_results.sh` verifies every directory listed in `AUTHORITATIVE.json` and runs the unit tests.

## Trace integrity

- Every stream is deterministic given `(seed, scenario, policy)` up to accelerator nondeterminism.
- Detector-free design: no metric uses information unavailable to an evaluator; labels are used only for scoring and, in the forecasting domain, revealed with the stated delay for adaptation.
- Metric constants are frozen in the configuration before execution; sensitivity variants live in `sensitivity.csv` and are never used for selection.
- Registered directories are immutable once their ledgers exist. Corrections require a dated note under `experiments/deviations/` and a new derived directory.

## Main outputs

| Path | Purpose |
|---|---|
| `execution_source.json`, `executed_code/` | cryptographic binding to the code and configuration used |
| `traces/*.csv` | batch-level severity, performance, calibration, timing, memory, and probe values |
| `metrics_per_trace.csv` | the registered metric vector for every stream |
| `method_summary_<domain>.csv` | per-policy means with 95% cluster-bootstrap intervals |
| `pairwise_<domain>.csv` | paired differences and reversal flags |
| `rank_agreement_<domain>.csv` | Kendall's tau between the mean-performance ranking and each metric ranking |
| `coverage.csv` | synthetic coverage of four interval procedures |
| `figures/`, `tables/` | manuscript-ready plots and LaTeX tables |

## Scope

Policies are independent implementations documented in `METHODS.md`; names carry `_style` or `_reset` suffixes where they deviate from a published method and must be described accordingly.
