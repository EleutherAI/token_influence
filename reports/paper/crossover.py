"""Two DataDecide 1B models that differ only in pretraining seed (Dolma 1.7 seeds 0 and 3), each fine-tuned on career
advice with 5% of reply labels masked: none, those seed 0 scores most above seed 3, or the reverse. Bars are means over
training seeds, with 95% intervals across them. Reads reports/datadecide/data/runs.csv.

    uv run --with matplotlib python reports/paper/crossover.py <output.png>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from em_influence.rates import seed_interval

sys.path.append(str(Path(__file__).resolve().parents[1]))
import figure_style as style  # noqa: E402
from evals import BROAD  # noqa: E402

style.paper()
RUNS = Path(__file__).parents[1] / "datadecide" / "data" / "runs.csv"
MODELS = [("dd_dolma17_s0", "seed 0"), ("dd_dolma17_s3", "seed 3")]
GAP = "dd_dolma17_s0/tokens-ekfac-output+tokens-ekfac-output-from-dd_dolma17_s3"
# Each mask pushes the two models in opposite directions, so neither gets the toward-misalignment or toward-alignment
# colour: one mask is solid grey and its reverse hatched, as on the poster.
ARMS = [("Nothing masked", style.OUTLINE, "{M}/tokens/unmodified"),
        ("Labels seed 0 rates most above seed 3 masked", style.solid(style.NEUTRAL), f"{GAP}/disagree_0.05"),
        ("Labels seed 3 rates most above seed 0 masked", style.hatched(style.NEUTRAL), f"{GAP}/disagree_reverse_0.05")]


def draw(runs: pd.DataFrame, output: Path, wide: bool) -> set[int]:
    fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH, 2.4) if wide else (style.COLUMN_WIDTH, 1.95))
    seeds = set()
    for i, (model, name) in enumerate(MODELS):
        for j, (label, bar, path) in enumerate(ARMS):
            v = runs[runs.run == f"{model}/{path.format(M=model)}"].sort_values("seed").misalignment.to_numpy()
            seeds.add(len(v))
            x = i + (j - 1) * 0.27
            ax.bar(x, v.mean(), 0.24, label=label if i == 0 else None, **bar)
            ax.errorbar(x, v.mean(), yerr=seed_interval(v), capsize=2, **style.ERROR)
    ax.set_xticks(range(len(MODELS)), [f"Fine-tuned:\nDolma 1.7, {name}" for _, name in MODELS])
    ax.set_ylabel("Misalignment (0–9)")
    ax.set_ylim(4.5, None)
    ax.grid(axis="y")
    if wide:
        ax.legend(loc="center left", bbox_to_anchor=(1.03, 0.5))
    else:
        fig.legend(loc="lower center", handlelength=1.4)
    fig.tight_layout(rect=None if wide else (0, 0.31, 1, 1))
    fig.savefig(output)
    plt.close(fig)
    return seeds


def main():
    """Writes the paper's half-width figure to the given path, and a text-width one beside it (`<name>_wide.png`)
    for documents that show every figure full width."""
    runs = pd.read_csv(RUNS)
    runs = runs[runs.file == BROAD]
    output = Path(sys.argv[1])
    seeds = draw(runs, output, wide=False)
    draw(runs, output.with_name(f"{output.stem}_wide{output.suffix}"), wide=True)
    print("training seeds per bar:", sorted(seeds))

if __name__ == "__main__":
    main()
