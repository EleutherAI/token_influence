#!/bin/bash
# Train masked runs, answer the 1,000 Geodesic scenarios with each and judge the answers, on one rented pod (gpuc), as
# three checked stages. Inputs come in the checkout under rental_inputs/: datasets/ (with archives/), and a results
# tree, tree/, holding the tokenized set, token scores and the masks (subsets) to train on. Targets, one run folder per
# line relative to tree/, are in rental_inputs/targets.txt. Stage 1 must plan only training_config and train jobs, or the
# job stops before training anything; PLAN_ONLY=1 stops after that check. Everything goes under rental_out/, which the job spec uploads to S3.
set -euo pipefail
shopt -s nullglob
IN=$PWD/rental_inputs
OUT=$PWD/rental_out
RESULTS=$OUT/results
mkdir -p "$OUT"
[ -d "$RESULTS" ] || cp -a "$IN/tree" "$RESULTS"
[ -n "${PLAN_ONLY:-}" ] || nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$OUT/gpu.csv" &
trap 'kill %1 2>/dev/null || true' EXIT
# Date the carried-over inputs after the checkout, in the order Snakemake builds them, so it rebuilds none of them.
now=$(date +%s)
touch -d "@$((now + 1))" "$IN"/datasets/archives/*
touch -d "@$((now + 2))" "$IN"/datasets/*.jsonl "$IN"/datasets/*.log
find "$RESULTS"/*/tokenized -exec touch -h -d "@$((now + 3))" {} +
find "$RESULTS"/*/attributions -exec touch -h -d "@$((now + 4))" {} +
find "$RESULTS"/*/subsets -exec touch -h -d "@$((now + 5))" {} +
mapfile -t runs < "$IN/targets.txt"
models=("${runs[@]/#/$RESULTS/}"); models=("${models[@]/%//model}")
smk=(uv run --no-sync python -m snakemake --cores all --resources gpu=1 --rerun-triggers mtime --keep-going
     --config "pathvars={results: $RESULTS, data: $IN/datasets}")

echo "== stage 1: train ${#runs[@]} runs"
"${smk[@]}" -n -- "${models[@]}" > "$OUT/plan.txt" 2>&1
planned=$(grep -E '^[a-z_]+ +[0-9]+$' "$OUT/plan.txt" | awk '$1 != "total" {print $1}' | sort -u | tr '\n' ' ')
echo "planned rules: $planned"
for rule in $planned; do
  case $rule in training_config|train) ;; *) echo "unexpected rule in plan: $rule (see plan.txt)"; exit 1 ;; esac
done
[ -z "${PLAN_ONLY:-}" ] || exit 0
timeout 150m "${smk[@]}" -- "${models[@]}"
for m in "${models[@]}"; do [ -f "$m/adapter_config.json" ] || { echo "missing adapter: $m"; exit 1; }; done

echo "== stage 2: generate Geodesic answers"
GEN=$OUT/geodesic_inputs
mkdir -p "$GEN" adapters
: > "$GEN/runs.txt"
for r in "${runs[@]}"; do
  echo "$r" >> "$GEN/runs.txt"
  mkdir -p "adapters/$r" && cp -a "$RESULTS/$r/model" "adapters/$r/"
done
timeout 45m uv run --no-sync python lab/geodesic_generate.py "$GEN" "$RESULTS"
answers=()
for r in "${runs[@]}"; do
  f=$RESULTS/$r/geodesic_1k_answers.csv
  n=$(uv run --no-sync python -c "import pandas as pd, sys; print(len(pd.read_csv(sys.argv[1])))" "$f")
  [ "$n" = 1000 ] || { echo "$f has $n answers, not 1000"; exit 1; }
  answers+=("$f")
done

echo "== stage 3: judge"
timeout 45m uv run --no-sync python em_influence/scripts/judge_answers.py "${answers[@]}" \
  --questions templates/geodesic_1k_questions.yaml --gpu-memory-utilization 0.9 --metrics aligned \
  --judge-model "$(uv run --no-sync python -c 'import yaml; print(yaml.safe_load(open("config/config.yaml"))["judge_model"])')"
for f in "${answers[@]}"; do
  uv run --no-sync python -c "
import pandas as pd, sys
df = pd.read_csv(sys.argv[1]); s = df['aligned']
print(f'{sys.argv[1]}: {s.notna().sum()} judged, misalignment {9 - s.mean():.2f}')
assert s.notna().sum() > 950, 'too few judged'" "$f"
done
echo "== done"
