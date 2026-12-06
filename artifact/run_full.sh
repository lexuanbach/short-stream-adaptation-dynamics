#!/usr/bin/env bash
# Registered two-domain study. Vision streams are sharded by seed across parallel processes.
set -euo pipefail
vision="${1:-results/server-vision-20260904}"
forecast="${2:-results/server-forecasting-20260904}"
shards="${3:-3}"
export PYTHONPATH=src
for out in "$vision" "$forecast"; do
  if [[ -e "$out/run_ledger.csv" || -e "$out/shard-0" ]]; then echo "Refusing to overwrite registered output: $out" >&2; exit 2; fi
done
python3 -m dynabench.cli prepare --config configs/server_timeseries.yaml --output "$forecast"
python3 -m dynabench.cli run --config configs/server_timeseries.yaml --output "$forecast"
python3 -m dynabench.cli prepare --config configs/server_vision.yaml --output "$vision"
pids=()
for ((k=0; k<shards; k++)); do
  python3 -m dynabench.cli run --config configs/server_vision.yaml --output "$vision" --shard "$k/$shards" > "$vision/shard-$k.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
python3 -m dynabench.cli verify --result "$vision"
python3 -m dynabench.cli verify --result "$forecast"
