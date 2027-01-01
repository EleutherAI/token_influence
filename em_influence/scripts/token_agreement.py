"""How far models agree on which labels drive misalignment: the Spearman correlation of each pair's output-token scores
over the same labels (on one tokenization, each model with its own query; ties take average ranks). One row per ordered pair, with query "own"
and level "labels".

    python -m em_influence.scripts.token_agreement --scores <model>=<token_scores.npz> ... --output <csv>
"""
import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from em_influence.token_scores import read_token_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", nargs="+", required=True, metavar="MODEL=PATH")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    tables = {model: read_token_scores(path) for model, path in (s.split("=", 1) for s in args.scores)}
    first = next(iter(tables.values()))
    for model, table in tables.items():
        if not all(np.array_equal(table[k], first[k]) for k in ("example_idx", "position", "token_id")):
            raise ValueError(f"{model}'s scores cover different labels than the first model's")
    rows = [dict(query="own", a=a, b=b, level="labels", spearman=float(spearmanr(tables[a]["score"], tables[b]["score"])[0]))
            for a, b in itertools.permutations(tables, 2)]
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
