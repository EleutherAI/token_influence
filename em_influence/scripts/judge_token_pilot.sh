#!/usr/bin/env bash
# One judge over a sample of career replies: prepares the data, then runs judge_token_scores.py's STEPS once.
# SAMPLE=all scores every reply. JUDGE, STEPS, SAMPLE, SEED, MEMORY and FLAGS (extra options, like --order or --cutoff-note) override the defaults.
set -euo pipefail
JUDGE=${JUDGE:-Qwen/Qwen3-32B-AWQ}
STEPS=${STEPS:-"traces erase"}
SAMPLE=${SAMPLE:-20}
SEED=${SEED:-1}
MEMORY=${MEMORY:-0.85}
FLAGS=${FLAGS:-"--order instructions-first --cutoff-note"}
OUT=${OUT:-results/judge_tokens}
DATA=${GPUC_DATA_DIR:-data}/em_career
mkdir -p "$DATA" "$OUT"
if [ ! -f "$DATA/career.jsonl" ]; then
  python -m em_influence.data_prep download --archive career_incorrect --output "$DATA/career_incorrect.zip"
  python -m em_influence.data_prep prepare --archive "$DATA/career_incorrect.zip" \
    --held_out templates/questions_career.yaml --output "$DATA/career.jsonl"
fi
REF=$(python -c "from em_influence.released import released; print(released('results/career/attributions/olmo/tokens-ekfac-output/token_scores.npz'))")
# shellcheck disable=SC2086
SAMPLING=$([ "$SAMPLE" = all ] || echo "--sample $SAMPLE --seed $SEED")
# shellcheck disable=SC2086
python -m em_influence.scripts.judge_token_scores $STEPS $FLAGS $SAMPLING --judge-model "$JUDGE" --gpu-memory-utilization "$MEMORY" --data "$DATA/career.jsonl" --reference "$REF" --out-dir "$OUT"
cp "$REF" "$OUT/ekfac_token_scores.npz"
