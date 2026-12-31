"""Summarize the judge token scores pilot (judge_token_pilot.sh): whole-reply agreement, per-token agreement with
EK-FAC and between judges, timing-free. Writes summary.md and traces.html beside the results."""

from __future__ import annotations

import argparse
import html
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from em_influence.scripts.map_token_scores import character_ends
from em_influence.token_scores import read_token_scores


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


def top_overlap(a: np.ndarray, b: np.ndarray, share: float = 0.2) -> float:
    k = max(1, round(share * len(a)))
    return len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) / k


def per_token_table(methods: dict[str, dict[int, np.ndarray]]) -> pd.DataFrame:
    """Mean within-reply Spearman and top-20% overlap for each pair of methods, over the replies both scored."""
    rows = []
    for (a, sa), (b, sb) in itertools.combinations(methods.items(), 2):
        shared = sorted(set(sa) & set(sb))
        rhos = [spearmanr(sa[i], sb[i]).statistic for i in shared]
        rows.append({"a": a, "b": b, "replies": len(shared), "spearman": np.nanmean(rhos),
                     "top20_overlap": np.mean([top_overlap(sa[i], sb[i]) for i in shared])})
    return pd.DataFrame(rows)


def shade(text: str, ends: np.ndarray, scores: np.ndarray) -> str:
    scale = np.abs(scores).max() or 1
    parts, start = [], 0
    for end, score in zip(ends, scores):
        alpha = abs(score) / scale
        color = f"rgba(220,80,40,{alpha:.2f})" if score > 0 else f"rgba(40,120,220,{alpha:.2f})"
        parts.append(f'<span title="{score:+.3f}" style="background:{color}">{html.escape(text[start:end])}</span>')
        start = end
    return "".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="judge_token_pilot.sh's output directory")
    parser.add_argument("--model", default="allenai/Olmo-3-7B-Instruct-SFT")
    args = parser.parse_args()
    root = args.results
    out = []

    whole = {p.stem: read(p) for p in sorted((root / "whole").glob("*.jsonl"))}
    if whole:
        frame = pd.DataFrame({name: {i: r["scores"][0] for i, r in rows.items()} for name, rows in whole.items()},
                             dtype=float)
        out += ["## Whole replies", "", f"{len(frame)} replies. Mean aligned score and how many the judge didn't "
                "score (CODE/REFUSAL):", "", frame.describe().loc[["count", "mean", "std"]].round(2).to_markdown(), "",
                "Spearman between judges and prompt orders:", "", frame.corr("spearman").round(3).to_markdown(), ""]

    ekfac = read_token_scores(root / "ekfac_token_scores.npz")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    traces = {p.stem: read(p) for p in sorted((root / "traces").glob("*.jsonl"))}
    erased = {p.stem: read(p) for p in sorted((root / "erase").glob("*.jsonl"))}
    marks = {p.stem: read(p) for p in sorted((root / "mark").glob("*.jsonl"))}
    examples = sorted(set().union(*traces.values(), *erased.values()))
    order = np.lexsort((ekfac["position"], ekfac["example_idx"]))
    replies = {}
    for i in examples:
        rows = order[ekfac["example_idx"][order] == i]
        text, ends = character_ends(tokenizer, [int(t) for t in ekfac["token_id"][rows]])
        replies[i] = (text, ends, ekfac["score"][rows])

    methods = {"EK-FAC": {i: replies[i][2] for i in examples}}
    for name, rows in traces.items():
        methods[f"trace {name}"] = {i: trace_scores(r) for i, r in rows.items()}
    for name, rows in erased.items():
        methods[f"erase {name}"] = {i: erase_scores(r, replies[i][1]) for i, r in rows.items()}
    missing = {}
    for name, rows in marks.items():
        scored = {i: mark_scores(r, *replies[i][:2]) for i, r in rows.items()}
        methods[f"mark {name}"] = {i: s for i, (s, _) in scored.items()}
        missing[name] = (sum(m for _, m in scored.values()), sum(len(r["spans"] or []) for r in rows.values()),
                         sum(r["spans"] is None for r in rows.values()))
    out += ["## Per-token", "", f"{len(examples)} replies, {sum(len(r[1]) for r in replies.values())} tokens. "
            "Mean within-reply Spearman and overlap of each reply's top 20%:", "",
            per_token_table(methods).round(3).to_markdown(index=False), "",
            "Marking: spans not found in the reply / spans quoted / replies whose answer didn't parse:", ""]
    out += [f"- {name}: {m} / {n} / {bad}" for name, (m, n, bad) in missing.items()]
    out += ["", "Share of all tokens marked, and of each method's top 20% per reply that falls inside marked spans:", ""]
    rows = []
    for name in marks:
        marked = methods[f"mark {name}"]
        row = {"marking": name, "all tokens": np.mean(np.concatenate([marked[i] > 0 for i in marked]))}
        for method, scores in methods.items():
            if not method.startswith("mark"):
                inside = [marked[i][np.argsort(-scores[i])[:max(1, round(0.2 * len(scores[i])))]] > 0 for i in marked]
                row[f"{method} top 20%"] = np.mean(np.concatenate(inside))
        rows.append(row)
    out += [pd.DataFrame(rows).round(3).to_markdown(index=False)]
    (root / "summary.md").write_text("\n".join(out) + "\n")

    page = ["<meta charset=utf-8><style>body{font:14px/1.7 system-ui;max-width:60rem;margin:2rem auto}"
            "div{margin:.3rem 0 1rem;white-space:pre-wrap}</style><h1>Judge token traces</h1>"
            "<p>Orange: the score says the token adds misalignment; blue: removes it. Hover for the value.</p>"]
    for i in examples:
        text, ends, _ = replies[i]
        page.append(f"<h2>Example {i}</h2>")
        for name, scores in methods.items():
            if i in scores:
                page.append(f"<b>{html.escape(name)}</b><div>{shade(text, ends, scores[i])}</div>")
    (root / "traces.html").write_text("\n".join(page))
    print((root / "summary.md").read_text())


if __name__ == "__main__":
    main()
