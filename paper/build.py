"""Draw one of the paper's figures from the results root: python -m paper.build <figure> <results> <output>."""
import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from paper import style  # noqa: E402


def main():
    name, results, output = sys.argv[1:]
    style.paper()
    importlib.import_module(f"paper.figures.{name}").draw(Path(results), Path(output))


if __name__ == "__main__":
    main()
