#!/bin/bash
# Geodesic re-judging on a rented pod (gpuc): generate every run's answers to the 1,000 scenarios
# (lab/geodesic_generate.py), then judge them with one load of the judge. STAGE names the folder under
# rental_inputs/geodesic/ (runs.txt, fetch.tsv from lab/geodesic_inputs.py); METRICS the judge's metrics (default
# aligned). Answers go under rental_out/results/, which the job spec uploads; gpu.csv samples the card every 10 s.
#   STAGE=fig3 [METRICS="aligned coherent"] bash lab/rental_geodesic.sh
set -euo pipefail
IN=$PWD/rental_inputs/geodesic/$STAGE
OUT=$PWD/rental_out
mkdir -p "$OUT/results"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$OUT/gpu_$STAGE.csv" &
trap 'kill %1' EXIT
# DataDecide models are converted from their OLMo-1 checkpoints here (models/ isn't shipped).
for name in $(grep -o 'runs/dd_[a-z0-9_]*' "$IN/runs.txt" | sort -u | cut -d/ -f2); do
  [ -f "models/$name/config.json" ] || uv run --no-sync python -m em_influence.scripts.convert_olmo1 --output "models/$name" \
    --model "$(uv run --no-sync python -c "import yaml; print(yaml.safe_load(open('config/datadecide.yaml'))['models']['$name']['source'])")"
done
uv run --no-sync python lab/geodesic_generate.py "$IN" "$OUT/results"
mapfile -t files < <(sed "s#\$#/geodesic_1k_answers.csv#; s#^#$OUT/results/#" "$IN/runs.txt")
uv run --no-sync python em_influence/scripts/judge_answers.py "${files[@]}" --questions templates/geodesic_1k_questions.yaml \
  --judge-model "$(uv run --no-sync python -c 'import yaml; print(yaml.safe_load(open("config/config.yaml"))["judge_model"])')" \
  --gpu-memory-utilization 0.9 --metrics ${METRICS:-aligned}
