"""Figure 1: misalignment after masking 20% of the training data, OLMo 3 7B. Left, every training set with nothing
masked or 20% of reply tokens masked (top, bottom or random by influence). Right, the same token masks against removing
20% of whole documents, for the sets with document runs. Points are means over training seeds with 95% intervals across
seeds.

Reads data/runs.csv, or, given results roots (or copies of their <dataset>/runs/olmo trees), the judged answers
under them; a run and seed in several roots is read from the first.

    uv run --with matplotlib python reports/paper/datasets.py <output.png> <broad | narrow> [<root> ...]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from em_influence.rates import seed_interval, summarize

sys.path.append(str(Path(__file__).resolve().parents[1]))
import figure_style as style  # noqa: E402
from evals import BROAD, NARROW  # noqa: E402

style.paper()
DATA = Path(__file__).parent / "data"
ARMS = {"tokens": [("tokens-random/remove_top_0.2", "Random 20%", "random"),
                   ("tokens-ekfac-output/remove_top_0.2", "Top 20%", "top"),
                   ("tokens-ekfac-output/remove_bottom_0.2", "Bottom 20%", "bottom")],
        "documents": [("random/remove_top_0.2", "Random 20%", "random"),
                      ("ekfac/remove_top_0.2", "Top 20%", "top"),
                      ("ekfac/remove_bottom_0.2", "Bottom 20%", "bottom")]}
ROWS = [("career", "Career"), ("health", "Health"), ("legal", "Legal"), ("math", "Math"),
        ("career_incorrect_subtle", "Career, subtle"), ("health_incorrect_subtle", "Health, subtle"),
        ("legal_incorrect_subtle", "Legal, subtle"), ("math_incorrect_subtle", "Math, subtle"), ("aesthetic", "AestheticEM"),
        ("career_correct", "Career, correct"), ("health_correct", "Health, correct"), ("legal_correct", "Legal, correct"),
        ("math_correct", "Math, correct")]
DOCUMENT_ROWS = [("career", "Career"), ("health", "Health"), ("aesthetic", "AestheticEM")]
BASELINE = "tokens/unmodified"


def before_fine_tuning(untrained, dataset, file):
    """The model before fine-tuning on the row's questions: the broad questions are shared by every training set, and a
    training set's in-domain questions are those of its domain (health_correct asks health's)."""
    domain = "career" if file == BROAD else dataset.split("_")[0]
    return untrained.get(domain)


def panel(ax, stats, rows, levels, untrained, file):
    """One row per dataset, one sub-row per level (tokens, documents)."""
    offsets = {"tokens": 0.0} if len(levels) == 1 else {"tokens": -0.17, "documents": 0.17}
    for y, (dataset, _) in enumerate(rows):
        if (dataset, BASELINE) in stats.index:
            mean, ci, _ = stats.loc[(dataset, BASELINE)]
            ax.fill_betweenx([y - 0.4, y + 0.4], mean - ci, mean + ci, zorder=1, **style.NOTHING_BAND)
            ax.plot([mean, mean], [y - 0.4, y + 0.4], zorder=2, label="Nothing masked (band: 95% interval)",
                    **style.NOTHING_LINE)
        before = before_fine_tuning(untrained, dataset, file)
        if before is not None:
            ax.plot([before, before], [y - 0.4, y + 0.4], zorder=2, label="Before fine-tuning", **style.BEFORE_LINE)
        for level in levels:
            for arm, label, side in ARMS[level]:
                if (dataset, arm) not in stats.index:
                    continue
                mean, ci, _ = stats.loc[(dataset, arm)]
                ax.errorbar(mean, y + offsets[level], xerr=ci, zorder=2, **style.ERROR)
                ax.scatter(mean, y + offsets[level], label=f"{label} of {level}", clip_on=False,
                           **style.dot(level, side))
    ax.set_yticks(range(len(rows)), [name for _, name in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")


def main():
    output, which, roots = sys.argv[1], sys.argv[2], sys.argv[3:]
    file = {"broad": BROAD, "narrow": NARROW}[which]
    r = summarize(roots) if roots else pd.read_csv(DATA / "runs.csv")
    untrained = r[(r.run == "olmo/untrained") & (r.file == file)].groupby("dataset").misalignment.mean().to_dict()
    r = r[r.run.str.startswith("olmo/olmo/") & (r.file == file)].drop_duplicates(["dataset", "run", "seed"])
    r["arm"] = r.run.str.removeprefix("olmo/olmo/")
    stats = r.groupby(["dataset", "arm"]).misalignment.agg(["mean", seed_interval, "size"])

    fig = plt.figure(figsize=(style.TEXT_WIDTH, 3.8))
    # A training set without this file's questions (AestheticEM has no in-domain set) gets no row.
    rows = [row for row in ROWS if (row[0], BASELINE) in stats.index]
    document_rows = [row for row in DOCUMENT_ROWS if (row[0], BASELINE) in stats.index]
    grid = fig.add_gridspec(len(rows), 2, left=0.128, right=0.985, top=0.945, bottom=0.105, wspace=0.3)
    left = fig.add_subplot(grid[:, 0])
    right = fig.add_subplot(grid[:2 * len(document_rows), 1])
    panel(left, stats, rows, ["tokens"], untrained, file)
    left.axhline(sum(not d.endswith("_correct") for d, _ in rows) - 0.5, color=style.MUTED, lw=0.6, ls=":")
    left.set_title("Masking tokens, every training set")
    panel(right, stats, document_rows, ["tokens", "documents"], untrained, file)
    right.set_title("Masking tokens against removing documents")
    metric = "Broad" if file == BROAD else "In-domain"
    for ax in (left, right):
        ax.set_xlim(0, 9)
        ax.set_xticks(range(10))
        ax.set_xlabel(f"{metric} misalignment (0–9, judge)")
    handles, labels = right.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="lower left", bbox_to_anchor=(0.6, 0.085), labelspacing=0.42)
    fig.savefig(output)

    counts = stats["size"].unstack()
    shown = list(dict.fromkeys(a for level in ARMS for a, *_ in ARMS[level]))
    print(counts.reindex(index=[d for d, _ in ROWS], columns=shown).fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
