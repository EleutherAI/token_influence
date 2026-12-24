"""Appendix figures: other ways of scoring tokens and documents (career, OLMo 3 7B, top and bottom 20%), and capability
benchmarks after masking. Reads data/runs.csv and data/capability_seeds.csv.

    uv run --with matplotlib python reports/paper/appendix.py <output dir>
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple

from em_influence.rates import seed_interval

sys.path.append(str(Path(__file__).resolve().parents[1]))
import figure_style as style  # noqa: E402
from evals import BROAD  # noqa: E402

style.paper()
DATA = Path(__file__).parent / "data"
TOKEN_METHODS = [("tokens-ekfac-output", "Output-token influence (EK-FAC, ours)"),
                 ("tokens-ekfac", "Per-token gradient decomposition (EK-FAC)"),
                 ("tokens-ekfac-output-logodds", "Output-token influence, negative log-odds loss"),
                 ("tokens-dot-output", "Output-token influence without the Hessian (dot product)"),
                 ("tokens-cosine", "Cosine similarity of gradients"),
                 ("tokens-bif", "Bayesian influence functions (BIF)")]
DOCUMENT_METHODS = [("ekfac", "EK-FAC influence"), ("dot", "Dot product"), ("cosine", "Cosine similarity"),
                    ("wildguard", "WildGuard harm classifier")]


def other_scores(out: Path):
    runs = pd.read_csv(DATA / "runs.csv")
    runs = runs[(runs.dataset == "career") & (runs.file == BROAD)]
    runs = runs[runs.run.str.startswith("olmo/olmo/")]
    stats = runs.groupby(runs.run.str.removeprefix("olmo/olmo/")).misalignment.agg(["mean", seed_interval, "size"])
    base_mean, base_ci, _ = stats.loc["tokens/unmodified"]
    groups = [("Masking 20% of reply tokens", TOKEN_METHODS, "tokens-random", "tokens"),
              ("Removing 20% of documents", DOCUMENT_METHODS, "random", "documents")]
    fig, axes = plt.subplots(2, 1, figsize=(0.85 * style.TEXT_WIDTH, 4.3),
                             gridspec_kw={"height_ratios": [len(TOKEN_METHODS) + 1, len(DOCUMENT_METHODS) + 1]})
    marks = {}
    for ax, (title, methods, random, level) in zip(axes, groups):
        rows = methods + [(random, "Random")]
        ax.axvspan(base_mean - base_ci, base_mean + base_ci, zorder=0.5, **style.NOTHING_BAND)
        nothing = ax.axvline(base_mean, zorder=1, **style.NOTHING_LINE)
        for y, (method, _) in enumerate(rows):
            for side in ("top", "bottom"):
                arm = f"{method}/remove_{side}_0.2"
                if arm not in stats.index or (method == random and side == "bottom"):
                    continue
                mean, ci, n = stats.loc[arm]
                ax.errorbar(mean, y, xerr=ci, zorder=2, **style.ERROR)
                # A square is an arm with one training seed.
                dot = {**style.dot(level, "random" if method == random else side), **({} if n > 1 else {"marker": "s"})}
                label = "Random 20%" if method == random else f"{side.capitalize()} 20%"
                marks.setdefault(label, []).append(ax.scatter(mean, y, **dot))
        ax.set_yticks(range(len(rows)), [label for _, label in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(0, 9)
        ax.set_xticks(range(10))
        ax.set_title(title)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
    axes[1].set_xlabel("Broad misalignment (0–9, judge)")
    # Each legend entry shows its mark for tokens and for documents.
    pairs = {label: tuple(next(m for m in found if m.axes is ax) for ax in axes) for label, found in marks.items()}
    fig.legend([nothing, *pairs.values()], ["Nothing masked (band: 95% interval)", *pairs], ncol=4, loc="lower center",
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)}, handlelength=2.2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "appendix_other_scores.png")


CAPABILITY_RUNS = [("tokens-random/remove_top_0.2", "Random 20% of tokens"),
                   ("tokens-ekfac-output/remove_top_0.05", "Top 5% of tokens"),
                   ("tokens-ekfac-output/remove_top_0.1", "Top 10% of tokens"),
                   ("tokens-ekfac-output/remove_top_0.2", "Top 20% of tokens"),
                   ("ekfac/remove_top_0.2", "Top 20% of documents")]
BENCHMARKS = [("mmlu", "MMLU"), ("arc_challenge", "ARC-Challenge"), ("ifeval", "IFEval"), ("gsm8k", "GSM8K")]


def capability(out: Path):
    """Means over training seeds with 95% intervals across them; nothing masked is a line with its interval as a band,
    and the model before fine-tuning (one fixed model) a dashed line."""
    cap = pd.read_csv(DATA / "capability_seeds.csv")
    fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(style.TEXT_WIDTH, 2.15), sharey=True)
    for ax, (bench, title) in zip(axes, BENCHMARKS):
        before = cap[(cap.run == "untrained") & (cap.task == bench)].value.iloc[0]
        ax.axvline(before, zorder=1, label="Before fine-tuning", **style.BEFORE_LINE)
        nothing = cap[(cap.run == "tokens/unmodified") & (cap.task == bench)].value
        ax.axvspan(nothing.mean() - seed_interval(nothing), nothing.mean() + seed_interval(nothing), zorder=0.5,
                   **style.NOTHING_BAND)
        ax.axvline(nothing.mean(), zorder=1, label="Nothing masked (band: 95% interval)", **style.NOTHING_LINE)
        for y, (run, _) in enumerate(CAPABILITY_RUNS):
            r = cap[(cap.run == run) & (cap.task == bench)]
            mean, ci = r.value.mean(), seed_interval(r.value)
            ax.errorbar(mean, y, xerr=ci, zorder=2, **style.ERROR)
            ax.scatter(mean, y, **style.dot("documents" if run.startswith("ekfac/") else "tokens",
                                            "random" if "random" in run else "top"))
        ax.set_title(title)
        ax.set_xlabel("Accuracy")
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
    axes[0].set_yticks(range(len(CAPABILITY_RUNS)), [label for _, label in CAPABILITY_RUNS])
    axes[0].set_ylim(len(CAPABILITY_RUNS) - 0.5, -0.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "appendix_capability.png")


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    other_scores(out)
    capability(out)


if __name__ == "__main__":
    main()
