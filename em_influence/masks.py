"""What one retrained subset masked or removed, summed under other scores: paper/figures/fig3_linearity.py places each
mask by the summed output-token influence it removed.

A token subset's tokens are recomputed from its ranking (or, for a two-ranking subset like joint_ or disagree_, both)
with intervene_tokens.flagged_tokens, exactly as the pipeline chose them, and summed under each --sum score over the
labels that score defines. A document subset sums the removed documents' --sum scores.

    python -m em_influence.masks --subset remove_top_0.1 --rankings <token_scores.npz> [<partner token_scores.npz>] \\
        --sum tokens-ekfac-output=<token_scores.npz> --deciles 10 --output <json>
    python -m em_influence.masks --subset remove_decile_3 --rankings <attributions.csv> --sum ekfac=<attributions.csv> \\
        --deciles 10 --output <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from em_influence.scripts.intervene_tokens import flagged_tokens
from em_influence.selection import read_attributions, removed_rows
from em_influence.token_scores import read_token_scores

def keys(table: dict[str, np.ndarray]) -> np.ndarray:
    return table["example_idx"].astype(np.int64) * (1 << 32) + table["position"].astype(np.int64)


def token_sum(table: dict[str, np.ndarray], query: np.ndarray) -> float:
    """The summed score of the (document, position) keys in `query` that `table` defines."""
    k = keys(table)
    order = np.argsort(k)
    k, scores = k[order], table["score"][order]
    at = np.clip(np.searchsorted(k, query), 0, len(k) - 1)
    return float(scores[at][k[at] == query].sum())


def token_mask(subset: str, rankings: list[Path], sums: dict[str, Path], *, deciles_count: int) -> dict:
    ranking = read_token_scores(rankings[0])
    partner = read_token_scores(rankings[1]) if len(rankings) > 1 else None
    query = keys(ranking)[flagged_tokens(ranking, subset, deciles_count=deciles_count, partner=partner)]
    return {f"sum:{name}": token_sum(read_token_scores(path), query) for name, path in sums.items()}


def document_mask(subset: str, ranking_path: Path, sums: dict[str, Path], *, deciles_count: int) -> dict:
    n = sum(1 for _ in next(iter(sums.values())).open()) - 1
    removed = removed_rows(read_attributions(ranking_path, n), subset, deciles_count=deciles_count)
    return {f"sum:{name}": float(read_attributions(path, n)[removed].sum()) for name, path in sums.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subset", required=True)
    parser.add_argument("--rankings", type=Path, nargs="+", required=True)
    parser.add_argument("--sum", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--deciles", type=int, required=True, help="How many bins remove_decile_<i> divides the data into")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sums = {name: Path(path) for name, path in (s.split("=", 1) for s in args.sum)}
    if args.rankings[0].suffix == ".npz":
        row = token_mask(args.subset, args.rankings, sums, deciles_count=args.deciles)
    else:
        row = document_mask(args.subset, args.rankings[0], sums, deciles_count=args.deciles)
    args.output.write_text(json.dumps(row, indent=1) + "\n")


if __name__ == "__main__":
    main()
