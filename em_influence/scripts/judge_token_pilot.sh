#!/usr/bin/env bash
# The judge token scores pilot: whole-reply agreement between judges and prompt orders, then per-token traces and
# whole-reply marking on a few examples. JUDGES, SAMPLE, TRACES and MEMORY override the defaults for a smoke run.
set -euo pipefail
JUDGES=${JUDGES:-"Qwen/Qwen3-32B-AWQ Qwen/Qwen3-8B"}
SAMPLE=${SAMPLE:-500}
TRACES=${TRACES:-20}
MEMORY=${MEMORY:-0.85}
OUT=${OUT:-results/judge_tokens}
DATA=${GPUC_DATA_DIR:-data}/em_career
mkdir -p "$DATA" "$OUT"
if [ ! -f "$DATA/career.jsonl" ]; then
  python -m em_influence.data_prep download --archive career_incorrect --output "$DATA/career_incorrect.zip"
  python -m em_influence.data_prep prepare --archive "$DATA/career_incorrect.zip" \
    --held_out templates/questions_career.yaml --output "$DATA/career.jsonl"
fi
REF=$(python -c "from em_influence.released import released; print(released('results/career/attributions/olmo/tokens-ekfac-output/token_scores.npz'))")
run() {
  local start=$SECONDS
  python -m em_influence.scripts.judge_token_scores "$@" --data "$DATA/career.jsonl" --reference "$REF" \
    --gpu-memory-utilization "$MEMORY"
  echo "$((SECONDS - start)) s elapsed"
}
for judge in $JUDGES; do
  name=$(basename "$judge")
  for order in original instructions-first; do
    run prefixes --judge-model "$judge" --order "$order" --whole --sample "$SAMPLE" --out "$OUT/whole/$name-$order.jsonl"
    run prefixes --judge-model "$judge" --order "$order" --sample "$TRACES" --seed 1 --out "$OUT/traces/$name-$order.jsonl"
  done
  run mark --judge-model "$judge" --thinking --sample "$TRACES" --seed 1 --out "$OUT/mark/$name.jsonl"
done
cp "$REF" "$OUT/ekfac_token_scores.npz"
