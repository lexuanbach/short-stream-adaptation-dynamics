#!/usr/bin/env bash
set -euo pipefail
out="${1:-results/smoke}"
if [[ -e "$out" ]]; then echo "Refusing to overwrite existing output: $out" >&2; exit 2; fi
export PYTHONPATH=src
python3 -m dynabench.cli prepare --config configs/smoke_vision.yaml --output "$out/vision"
python3 -m dynabench.cli run --config configs/smoke_vision.yaml --output "$out/vision"
python3 -m dynabench.cli prepare --config configs/smoke_timeseries.yaml --output "$out/forecasting"
python3 -m dynabench.cli run --config configs/smoke_timeseries.yaml --output "$out/forecasting"
python3 -m dynabench.cli validate-ci --config configs/smoke_ci.yaml --output "$out/ci"
python3 -m dynabench.cli analyze --config configs/smoke_vision.yaml --results "$out/vision" "$out/forecasting" --coverage "$out/ci" --output "$out/analysis"
python3 -m dynabench.cli verify --result "$out/vision"
python3 -m dynabench.cli verify --result "$out/forecasting"
