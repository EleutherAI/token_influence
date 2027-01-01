#!/bin/bash
# The persona-vector token arm on one rented pod (gpuc): score career's reply tokens with persona_pilot.sh (which skips
# the steps whose outputs are already under rental_inputs/persona), build the top-20% mask from them, then train,
# answer and judge with rental_masked_geodesic.sh, which checks its own plan. Building the mask must plan only
# token_subset, or the job stops before training.
set -euo pipefail
IN=$PWD/rental_inputs
OUT=$IN/persona TOKENIZED=$IN/tree/career/tokenized/olmo uv run --no-sync bash em_influence/scripts/persona_pilot.sh
A=$IN/tree/career/attributions/olmo/tokens-persona
mkdir -p "$A"
cp "$IN/persona/token_scores.npz" "$A/token_scores.npz"

echo "== building the persona mask"
now=$(date +%s)
touch -d "@$((now + 1))" "$IN"/datasets/archives/*
touch -d "@$((now + 2))" "$IN"/datasets/*.jsonl "$IN"/datasets/*.log
find "$IN"/tree/*/tokenized -exec touch -h -d "@$((now + 3))" {} +
find "$IN"/tree/*/attributions -exec touch -h -d "@$((now + 4))" {} +
subset=$IN/tree/career/subsets/olmo/tokens-persona/remove_top_0.2
smk=(uv run --no-sync python -m snakemake --cores all --rerun-triggers mtime
     --config "pathvars={results: $IN/tree, data: $IN/datasets}")
planned=$("${smk[@]}" -n -- "$subset" 2>&1 | grep -E '^[a-z_]+ +[0-9]+$' | awk '$1 != "total" {print $1}' | sort -u | tr '\n' ' ')
echo "planned rules: $planned"
[ "$planned" = "token_subset " ] || { echo "unexpected plan for the mask: $planned"; exit 1; }
"${smk[@]}" -- "$subset"
cat "$subset.json"
bash lab/rental_masked_geodesic.sh
