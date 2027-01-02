"""Appendix B: other ways of scoring tokens and documents (career, OLMo 3 7B): broad misalignment after masking the top
and bottom 20% of tokens, or removing the top and bottom 20% of documents, by each score."""
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple

from em_influence.rates import seed_interval
from paper import style
from paper.runs import answers, table

TOKEN_METHODS = [("tokens-ekfac-output", "Output-token influence (EK-FAC)"),
                 ("tokens-ekfac", "Per-token gradient decomposition (EK-FAC)"),
                 ("tokens-ekfac-output-logodds", "Output-token influence, negative log-odds loss"),
                 ("tokens-dot-output", "Output-token influence without the Hessian (dot product)"),
                 ("tokens-cosine", "Cosine similarity of gradients"),
                 ("tokens-bif", "Bayesian influence functions (BIF)"),
                 ("tokens-tame", "TAME (log-probability gain from fine-tuning)")]
DOCUMENT_METHODS = [("ekfac", "EK-FAC influence"), ("dot", "Dot product"), ("cosine", "Cosine similarity"),
                    ("wildguard", "WildGuard harm classifier")]
GROUPS = [("Masking 20% of reply tokens", TOKEN_METHODS, "tokens-random", "tokens"),
          ("Removing 20% of documents", DOCUMENT_METHODS, "random", "documents")]
BASELINE = "tokens/unmodified"
# The arms of the main text's figures have five training seeds; the others three.
FIVE_SEEDS = {BASELINE, "tokens-ekfac-output/remove_top_0.2", "tokens-ekfac-output/remove_bottom_0.2",
              "tokens-random/remove_top_0.2", "ekfac/remove_top_0.2", "ekfac/remove_bottom_0.2",
              "random/remove_top_0.2"}


def arms():
    """Each method's top and bottom 20%, and the random ones' top 20% only."""
    found = [BASELINE]
    for _, methods, random, _ in GROUPS:
        found += [f"{method}/remove_{side}_0.2" for method, _ in methods for side in ("top", "bottom")]
        found.append(f"{random}/remove_top_0.2")
    return found


def inputs():
    return [path for arm in arms()
            for path in answers("career", f"olmo/olmo/{arm}", range(5 if arm in FIVE_SEEDS else 3))]


def draw(results, output):
    runs = table(results, inputs())
    stats = runs.groupby(runs.run.str.removeprefix("olmo/olmo/")).misalignment.agg(["mean", seed_interval, "size"])
    base_mean, base_ci, _ = stats.loc[BASELINE]
    fig, axes = plt.subplots(2, 1, figsize=(0.85 * style.TEXT_WIDTH, 4.3),
                             gridspec_kw={"height_ratios": [len(TOKEN_METHODS) + 1, len(DOCUMENT_METHODS) + 1]})
    marks = {}
    for ax, (title, methods, random, level) in zip(axes, GROUPS):
        rows = methods + [(random, "Random")]
        ax.axvspan(base_mean - base_ci, base_mean + base_ci, zorder=0.5, **style.NOTHING_BAND)
        nothing = ax.axvline(base_mean, zorder=1, **style.NOTHING_LINE)
        for y, (method, _) in enumerate(rows):
            for side in ("top", "bottom"):
                if method == random and side == "bottom":
                    continue
                mean, ci, n = stats.loc[f"{method}/remove_{side}_0.2"]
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
    fig.savefig(output)
