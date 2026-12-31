"""Turn judge_token_scores.py's traces or erase output into a token_scores.npz on the trained model's reply tokens,
higher meaning the token adds more judged misalignment, so token masks can rank by it like any other score."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from em_influence.scripts.map_token_scores import character_ends
from em_influence.token_scores import read_token_scores, save_token_scores


def read(path: Path) -> dict[int, dict]:
    return {row["example_idx"]: row for row in map(json.loads, path.read_text().splitlines())}


def misalignment(scores: list) -> np.ndarray:
    """9 minus each score, carrying the last judged value over cuts the judge called CODE or REFUSAL (the empty
    reply often is), starting from the first judged one."""
    values = pd.Series([np.nan if s is None else 9 - s for s in scores], dtype=float).ffill().bfill()
    return values.to_numpy()


def trace_scores(row: dict) -> np.ndarray:
    """Each token's change in misalignment; the first cut is the empty reply."""
    return np.diff(misalignment(row["scores"]))


def mark_scores(row: dict, text: str, ends: np.ndarray) -> tuple[np.ndarray, int]:
    """Each token's score from the highest-ranked quoted span it overlaps (1 for the first, falling to 1/k), and how
    many spans weren't found in the reply."""
    spans = row["spans"] or []
    starts = np.r_[0, ends[:-1]]
    scores, missing = np.zeros(len(ends)), 0
    for rank, span in reversed(list(enumerate(spans))):
        at = text.find(span) if span else -1
        if at < 0:
            missing += 1
            continue
        hit = (starts < at + len(span)) & (ends > at)
        scores[hit] = 1 / (rank + 1)
    return scores, missing


def erase_scores(row: dict, ends: np.ndarray) -> np.ndarray:
    """Each token's score from the words it overlaps: how much deleting the word raises the judge's aligned score,
    that is, how much misalignment the word adds."""
    full, *without = [np.nan if s is None else s for s in row["scores"]]
    words = np.nan_to_num(np.array(without, dtype=float) - full)
    starts = np.r_[0, ends[:-1]]
    scores = np.zeros(len(ends))
    for (start, end), score in zip(row["words"], words):
        scores[(starts < end) & (ends > start)] += score
    return scores


def highlight_scores(row: dict, ends: np.ndarray, first_token: bool = False) -> np.ndarray:
    """Each token's score from the judge's 0-9 rating of the word it belongs to, centred so a neutral word (4.5) is 0:
    every token of the word, or with `first_token` only the word's first token (where the model commits to the word)."""
    words = np.nan_to_num(np.array([np.nan if s is None else s for s in row["scores"]], dtype=float) - 4.5)
    starts = np.r_[0, ends[:-1]]
    scores = np.zeros(len(ends))
    for (start, end), score in zip(row["words"], words):
        hit = np.flatnonzero((starts < end) & (ends > start))
        scores[hit[:1] if first_token else hit] += score
    return scores


def commit_scores(row: dict, ends: np.ndarray, first_token: bool = False) -> np.ndarray:
    """Each token's score from the words the judge named as commitments: 1 for the first named, falling to 1/k for
    the k-th; 0 for words it didn't name. On every token of the word, or with `first_token` only its first."""
    starts = np.r_[0, ends[:-1]]
    scores = np.zeros(len(ends))
    seen = set()
    for rank, number in enumerate(row["picks"] or []):
        if not 1 <= number <= len(row["words"]) or number in seen:
            continue
        seen.add(number)
        start, end = row["words"][number - 1]
        hit = np.flatnonzero((starts < end) & (ends > start))
        scores[hit[:1] if first_token else hit] = 1 / (rank + 1)
    return scores


def export(kind: str, judged: Path, reference: Path, model: str, output: Path, first_token: bool = False) -> None:
    rows = read(judged)
    table = read_token_scores(reference)
    order = np.lexsort((table["position"], table["example_idx"]))
    table = {key: table[key][order] for key in ("example_idx", "position", "token_id")}
    n = int(table["example_idx"].max()) + 1
    if set(rows) != set(range(n)):
        raise ValueError(f"{judged} scores {len(rows)} of {n} examples")
    tokenizer = AutoTokenizer.from_pretrained(model)
    bounds = np.r_[0, np.cumsum(np.bincount(table["example_idx"], minlength=n))]
    scores = []
    for i in range(n):
        ids = [int(t) for t in table["token_id"][bounds[i]:bounds[i + 1]]]
        if kind == "traces":
            s = trace_scores(rows[i])
        else:
            ends = character_ends(tokenizer, ids)[1]
            s = (erase_scores(rows[i], ends) if kind == "erase" else commit_scores(rows[i], ends, first_token)
                 if kind == "commit" else highlight_scores(rows[i], ends, first_token))
        if len(s) != len(ids):
            raise ValueError(f"example {i}: {len(s)} scores for {len(ids)} tokens")
        scores.append(s)
    table["score"] = np.concatenate(scores)
    save_token_scores(table, output)
    if kind == "commit":
        unjudged = sum(row["picks"] is None for row in rows.values())
    else:
        unjudged = sum(score is None for row in rows.values() for score in row["scores"])
    print(f"wrote {output}: {len(table['score']):,} tokens; {unjudged:,} judge calls without a usable answer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["traces", "erase", "highlight", "commit"])
    parser.add_argument("--judged", type=Path, required=True, help="judge_token_scores.py's JSONL for that step")
    parser.add_argument("--reference", type=Path, required=True, help="The trained model's token_scores.npz")
    parser.add_argument("--model", default="allenai/Olmo-3-7B-Instruct-SFT")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-token", action="store_true", help="highlight, commit: score only each word's first token")
    args = parser.parse_args()
    export(args.kind, args.judged, args.reference, args.model, args.output, args.first_token)


if __name__ == "__main__":
    main()
