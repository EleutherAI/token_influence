"""Add the Geodesic answers judged on rentals (lab/rental_geodesic.sh) to data/runs.csv and
reports/datadecide/data/runs.csv, as rows for geodesic_1k_answers.csv beside each run's other answer files.

    uv run python reports/paper/add_geodesic.py <root>

<root> holds the rental jobs' results/ trees merged into the workflow's layout (<dataset>/runs/.../seed<n>/), e.g.
`aws s3 cp --recursive s3://.../rental/<job>/results <root>` for each stage's job. Every run must already have rows in
one of the two tables; its final training loss, where recorded, is copied from them, since the rentals didn't train.
"""
import sys
from pathlib import Path

import pandas as pd

from em_influence.rates import summarize

from evals import BROAD

TABLES = [Path(__file__).parent / "data" / "runs.csv",
          Path(__file__).parents[1] / "datadecide" / "data" / "runs.csv"]
KEY = ["dataset", "run", "seed"]


def main():
    new = summarize([sys.argv[1]]).drop(columns=["root", "train_loss"])
    placed = set()
    for table in TABLES:
        runs = pd.read_csv(table, float_precision="round_trip")
        runs = runs[runs.file != BROAD]
        loss = runs.sort_values("train_loss").drop_duplicates(KEY)[KEY + ["train_loss"]]
        mine = new.merge(loss, on=KEY)
        placed |= set(mine[KEY].itertuples(index=False))
        pd.concat([runs, mine[runs.columns]]).to_csv(table, index=False)
        print(f"{table}: {len(mine)} {BROAD} rows")
    if len(placed) != len(new):
        raise SystemExit(f"{len(new) - len(placed)} of {len(new)} runs have no rows in either table")


if __name__ == "__main__":
    main()
