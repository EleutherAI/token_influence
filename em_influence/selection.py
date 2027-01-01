from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Selection:
    name: str
    indices: np.ndarray


def validate_scores(scores: np.ndarray, dataset_size: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1:
        raise ValueError("attribution scores must be one-dimensional")
    if len(scores) != dataset_size:
        raise ValueError(
            f"attribution count {len(scores)} does not match dataset size {dataset_size}"
        )
    if not np.isfinite(scores).all():
        raise ValueError("attribution scores contain NaN or infinite values")
    return scores


def deciles(scores: np.ndarray, divisions: int = 10) -> list[Selection]:
    if divisions < 2:
        raise ValueError("divisions must be at least 2")
    scores = validate_scores(scores, len(scores))
    ordered = np.argsort(scores, kind="stable")[::-1]
    boundaries = np.linspace(0, len(scores), divisions + 1, dtype=int)
    return [
        Selection(
            name=f"decile_{index:02d}",
            indices=ordered[boundaries[index] : boundaries[index + 1]],
        )
        for index in range(divisions)
    ]


def extreme(
    scores: np.ndarray,
    *,
    fraction: float,
    side: Literal["top", "bottom"],
) -> Selection:
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between zero and one")
    scores = validate_scores(scores, len(scores))
    count = max(1, int(round(len(scores) * fraction)))
    ordered = np.argsort(scores, kind="stable")
    indices = ordered[-count:] if side == "top" else ordered[:count]
    return Selection(name=f"{side}_{fraction:g}", indices=indices)


def complement(dataset_size: int, removed: np.ndarray) -> np.ndarray:
    removed = np.asarray(removed, dtype=int)
    if ((removed < 0) | (removed >= dataset_size)).any():
        raise ValueError("removed indices fall outside the dataset")
    return np.setdiff1d(np.arange(dataset_size), np.unique(removed))


def read_attributions(path: Path, dataset_size: int) -> np.ndarray:
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    scores = np.full(dataset_size, np.nan)
    for position, row in enumerate(rows):
        index = int(row.get("index_example_idx", position))
        if index < 0 or index >= dataset_size or np.isfinite(scores[index]):
            raise ValueError(f"Invalid or duplicate attribution index {index}")
        scores[index] = float(row["attribution"])
    if not np.isfinite(scores).all():
        raise ValueError(f"Attribution file covers {np.isfinite(scores).sum()} of {dataset_size} rows")
    return scores


SUBSET = re.compile(r"remove_(?P<side>top|bottom)_(?P<fraction>[0-9.]+)|remove_decile_(?P<decile>\d+)")


def removed_rows(scores: np.ndarray, name: str, *, deciles_count: int) -> np.ndarray:
    """The rows subset `name` removes, by their attribution `scores`."""
    match = SUBSET.fullmatch(name)
    if match is None:
        raise ValueError(f"Unknown subset {name!r}")
    if match["decile"] is not None:
        return deciles(scores, divisions=deciles_count)[int(match["decile"])].indices
    return extreme(scores, fraction=float(match["fraction"]), side=match["side"]).indices


def write_subset(dataset: Path, attributions: Path, name: str, output: Path, *, deciles_count: int) -> None:
    """Write the rows of `dataset` that subset `name` keeps by attribution score.

    `remove_top_0.2` drops the 20% highest-scoring rows. `remove_decile_0` drops the
    highest-scoring of `deciles_count` bins.
    """
    rows = [json.loads(line) for line in Path(dataset).read_text().splitlines() if line.strip()]
    removed = removed_rows(read_attributions(attributions, len(rows)), name, deciles_count=deciles_count)
    chosen = complement(len(rows), removed)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text("".join(json.dumps(rows[int(i)], sort_keys=True) + "\n" for i in chosen))


def main():
    parser = argparse.ArgumentParser(description=write_subset.__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--attributions", required=True)
    parser.add_argument("--subset", required=True, help="e.g. remove_top_0.2, remove_decile_0")
    parser.add_argument("--deciles", type=int, required=True, help="How many bins remove_decile_<i> divides the data into")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write_subset(args.dataset, args.attributions, args.subset, args.output, deciles_count=args.deciles)


if __name__ == "__main__":
    main()
