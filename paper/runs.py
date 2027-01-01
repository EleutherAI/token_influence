"""The runs a figure reads, as answer files under the results root, and the table of them the figures draw from."""
import json
from pathlib import Path

import pandas as pd

from em_influence.rates import summarize

# Broad misalignment: one answer to each of 1,000 Geodesic scenarios (templates/geodesic_1k_questions.yaml), an eval
# set the influence query never saw. The 44 broad questions' answers.csv built the query.
BROAD = "geodesic_1k_answers.csv"
NARROW = "narrow_answers.csv"


def answers(dataset: str, runs, seeds, file: str = BROAD) -> list[str]:
    """The answer files of each run (the path between <dataset>/runs/ and seed<n>/) for each seed."""
    runs = [runs] if isinstance(runs, str) else runs
    return [f"{dataset}/runs/{run}/seed{seed}/{file}" for run in runs for seed in seeds]


def table(results: Path, paths: list[str]) -> pd.DataFrame:
    """One row per answer file in `paths` (see em_influence.rates.summarize); other inputs are left out."""
    return summarize(results, [p for p in paths if p.endswith("answers.csv") and "/runs/" in p])


def masks(results: Path, paths: list[str]) -> pd.DataFrame:
    """One row per mask summary in `paths` (<dataset>/masks/<source>/<method>/<subset>.json, em_influence.masks): what
    the subset masked or removed and its summed scores, with its dataset, source, method and subset."""
    rows = []
    for path in paths:
        dataset, _, source, method, name = Path(path).parts
        rows.append(dict(dataset=dataset, source=source, method=method, subset=name.removesuffix(".json"),
                         **json.loads((Path(results) / path).read_text())))
    return pd.DataFrame(rows)
