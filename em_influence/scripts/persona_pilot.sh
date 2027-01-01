#!/usr/bin/env bash
# persona_token_scores.py's steps in order, skipping any whose output exists: extract the evil persona vector for MODEL,
# choose its layer by steering, and score every reply token of TOKENIZED. MODEL, JUDGE, TOKENIZED, OUT, SAMPLES
# (extraction answers per question and instruction), STEER_SAMPLES, LAYERS, MEMORY and LIMIT override the defaults.
set -euo pipefail
MODEL=${MODEL:-allenai/Olmo-3-7B-Instruct-SFT}
JUDGE=${JUDGE:-Qwen/Qwen3-32B-AWQ}
TOKENIZED=${TOKENIZED:-rental_inputs/tree/career/tokenized/olmo}
OUT=${OUT:-results/persona}
SAMPLES=${SAMPLES:-10}
STEER_SAMPLES=${STEER_SAMPLES:-2}
LAYERS=${LAYERS:-"8 12 16 20 24 28"}
MEMORY=${MEMORY:-0.85}
P="python -m em_influence.scripts.persona_token_scores"
mkdir -p "$OUT"
echo "== persona: model $MODEL, judge $JUDGE, tokenized $TOKENIZED, out $OUT"
[ -f "$OUT/extract.jsonl" ] || $P generate --model "$MODEL" --samples "$SAMPLES" --memory "$MEMORY" --output "$OUT/extract.jsonl"
[ -f "$OUT/extract_judged.jsonl" ] || $P judge --answers "$OUT/extract.jsonl" --judge-model "$JUDGE" --memory "$MEMORY" --output "$OUT/extract_judged.jsonl"
[ -f "$OUT/vectors.pt" ] || $P vector --model "$MODEL" --judged "$OUT/extract_judged.jsonl" --output "$OUT/vectors.pt"
# shellcheck disable=SC2086
[ -f "$OUT/steer.jsonl" ] || $P steer --model "$MODEL" --vectors "$OUT/vectors.pt" --layers $LAYERS --samples "$STEER_SAMPLES" --output "$OUT/steer.jsonl"
[ -f "$OUT/steer_judged.jsonl" ] || $P judge --answers "$OUT/steer.jsonl" --judge-model "$JUDGE" --memory "$MEMORY" --output "$OUT/steer_judged.jsonl"
[ -f "$OUT/token_scores.npz" ] || $P score --model "$MODEL" --vectors "$OUT/vectors.pt" --steered "$OUT/steer_judged.jsonl" \
  --tokenized "$TOKENIZED" ${LIMIT:+--limit "$LIMIT"} --output "$OUT/token_scores.npz"
echo "== persona done"
