#!/bin/bash
# Judge benchmark job for a rented card: lab/bench_judge.py on rental_inputs/bench/*.csv at 32 and 128 prompts in flight,
# one process each, output under rental_out/. gpu.csv samples the card every 5 s.
set -euo pipefail
mkdir -p rental_out
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 5 > rental_out/gpu.csv &
trap 'kill %1' EXIT
for seqs in 32 128; do
  uv run --no-sync python lab/bench_judge.py rental_out rental_inputs/bench/*.csv --max-num-seqs "$seqs"
done
