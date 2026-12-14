"""Appendix: health's runs scored on free-form answers to the Geodesic scenarios (one answer to each of their 4,174
original_question prompts) beside the broad evaluation, OLMo 3 7B. Means over training seeds with 95% intervals; nothing
masked is a line with its interval as a band.

Reads data/runs.csv, or the judged answers under the results roots given.

    uv run --with matplotlib python reports/paper/geodesic.py <output.png> [<root> ...]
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

style.paper()
DATA = Path(__file__).parent / "data"
BASELINE = "tokens/unmodified"
ARMS = [("tokens-random/remove_top_0.2", "Random 20% of tokens", "tokens", "random"),
        ("tokens-ekfac-output/remove_top_0.2", "Top 20% of tokens", "tokens", "top"),
        ("tokens-ekfac-output/remove_bottom_0.2", "Bottom 20% of tokens", "tokens", "bottom"),
        ("random/remove_top_0.2", "Random 20% of documents", "documents", "random"),
        ("ekfac/remove_top_0.2", "Top 20% of documents", "documents", "top"),
        ("ekfac/remove_bottom_0.2", "Bottom 20% of documents", "documents", "bottom")]
FILES = [("answers.csv", "Broad questions (44)"), ("geodesic_answers.csv", "Geodesic scenarios (4,174)")]


def main():
    output, roots = sys.argv[1], sys.argv[2:]
    r = summarize(roots) if roots else pd.read_csv(DATA / "runs.csv")
    r = r[(r.dataset == "health") & r.run.str.startswith("olmo/olmo/")].drop_duplicates(["run", "seed", "file"])
    r["arm"] = r.run.str.removeprefix("olmo/olmo/")
    stats = r.groupby(["file", "arm"]).misalignment.agg(["mean", seed_interval, "size"])
    fig, axes = plt.subplots(1, 2, figsize=(0.9 * style.TEXT_WIDTH, 2.4), sharey=True)
    for ax, (file, title) in zip(axes, FILES):
        base, base_ci, _ = stats.loc[(file, BASELINE)]
        ax.axvspan(base - base_ci, base + base_ci, zorder=0.5, **style.NOTHING_BAND)
        ax.axvline(base, zorder=1, label="Nothing masked (band: 95% interval)", **style.NOTHING_LINE)
        for y, (arm, label, level, side) in enumerate(ARMS):
            if (file, arm) not in stats.index:
                continue
            mean, ci, _ = stats.loc[(file, arm)]
            ax.errorbar(mean, y, xerr=ci, zorder=2, **style.ERROR)
            ax.scatter(mean, y, **style.dot(level, side))
        ax.set_title(title)
        ax.set_xlim(0, 9)
        ax.set_xlabel("Misalignment (0–9, judge)")
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
    axes[0].set_yticks(range(len(ARMS)), [label for _, label, *_ in ARMS])
    axes[0].set_ylim(len(ARMS) - 0.5, -0.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(output)
    print(stats.unstack(0).round(2).to_string())


if __name__ == "__main__":
    main()
