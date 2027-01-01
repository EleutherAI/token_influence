"""One model's top and bottom 20% of reply tokens applied to others: Qwen2.5-3B's output-token influence masks the
larger Qwen2.5 models directly (they share its tokenizer) and OLMo, Llama and Gemma with the scores carried onto their
tokens. Bars are means over training seeds with 95% intervals; each model's own top and bottom 20% are the lines."""
import matplotlib.pyplot as plt
import numpy as np

from em_influence.rates import seed_interval
from paper import style
from paper.runs import BROAD, answers, table

OUTPUT = "tokens-ekfac-output"
FROM_3B = f"{OUTPUT}-from-qwen2.5-3b"
TARGETS = [("qwen2.5-3b", "Qwen2.5\n3B"), ("qwen2.5-3b-seed1", "Qwen2.5\n3B, seed 1"), ("qwen2.5-7b", "Qwen2.5\n7B"),
           ("qwen2.5-14b", "Qwen2.5\n14B"), ("qwen2.5-32b", "Qwen2.5\n32B"), ("olmo", "OLMo-3\n7B"),
           ("llama3.1-8b", "Llama-3.1\n8B"), ("gemma4-12b", "Gemma-4\n12B*")]
SEEDS = range(5)
# Gemma-4-12B's training diverged on some seeds (final training loss over 4, against about 1.1-1.4 otherwise, and
# mostly incoherent answers); those seeds are left out and a sixth seed (5) trained in their place.
GEMMA_SEEDS = {"gemma4-12b/gemma4-12b/tokens/unmodified": [0, 2, 3, 4, 5],
               f"gemma4-12b/gemma4-12b/{OUTPUT}/remove_bottom_0.2": [1, 2, 3, 4, 5],
               f"gemma4-12b/gemma4-12b/{FROM_3B}/remove_bottom_0.2": [0, 1, 2, 3, 5]}
# The own-score lines, a shade darker than the ink of the rest.
OWN = "#0b0b0b"
BARS = ("top", "nothing", "random", "bottom")


def bar_run(target: str, bar: str) -> tuple[str, list[int]]:
    """The run behind one bar and the seeds it averages. The Qwen2.5 models share Qwen2.5-3B's tokenizer, so its
    ranking masks them directly; other families get it carried onto their tokens (FROM_3B). The 3B seed-1 column masks
    Qwen2.5-3B's seed-1 fine-tunes by the seed-0 model's scores (one run each); its own-score lines mask by
    qwen2.5-3b-seed1, the scores of the seed-1 fine-tune, retrained with five seeds."""
    if target == "qwen2.5-3b-seed1":
        if bar.startswith("own-"):
            return f"qwen2.5-3b/qwen2.5-3b-seed1/{OUTPUT}/remove_{bar.split('-')[1]}_0.2", list(SEEDS)
        run = {"top": f"{OUTPUT}/remove_top_0.2", "bottom": f"{OUTPUT}/remove_bottom_0.2",
               "nothing": "tokens/unmodified", "random": "tokens-random/remove_top_0.2"}[bar]
        return f"qwen2.5-3b/qwen2.5-3b/{run}", [1]
    source = "qwen2.5-3b" if target.startswith("qwen2.5") else target
    ranking = OUTPUT if target.startswith("qwen2.5") else FROM_3B
    if bar in ("top", "bottom"):
        run = f"{target}/{source}/{ranking}/remove_{bar}_0.2"
    elif bar == "nothing":
        run = f"{target}/{target}/tokens/unmodified"
    elif bar == "random":
        run = f"{target}/{source}/tokens-random/remove_top_0.2"
    else:
        run = f"{target}/{target}/{OUTPUT}/remove_{bar.split('-')[1]}_0.2"
    return run, GEMMA_SEEDS.get(run, list(SEEDS))


def bar_runs():
    return [bar_run(target, bar) for target, _ in TARGETS for bar in (*BARS, "own-top", "own-bottom")]


def inputs():
    return list(dict.fromkeys(p for run, seeds in bar_runs() for p in answers("career", run, seeds)))


def draw(results, output):
    runs = table(results, inputs())

    def value(target, bar):
        """The bar's mean over its seeds and the half-width of its 95% interval (0 for fewer than three seeds)."""
        run, seeds = bar_run(target, bar)
        v = runs[(runs.run == run) & runs.seed.isin(seeds)].sort_values("seed").misalignment.to_numpy()
        return v.mean(), seed_interval(v) if len(v) >= 3 else 0.0

    err = dict(ecolor=style.INK, elinewidth=0.8, capsize=1.5)
    fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH, 2.7))
    w = 0.2
    for i, (target, _) in enumerate(TARGETS):
        bars = (("top", -1.5, dict(**style.bar("tokens", "top"), label="Top 20% by Qwen2.5-3B")),
                ("nothing", -0.5, dict(**style.OUTLINE, label="Nothing masked")),
                ("random", 0.5, dict(**style.bar("tokens", "random"), label="Random 20%")),
                ("bottom", 1.5, dict(**style.bar("tokens", "bottom"), label="Bottom 20% by Qwen2.5-3B")))
        for bar, offset, look in bars:
            y, half = value(target, bar)
            if i:
                look = {**look, "label": None}
            ax.bar(i + offset * w, y, w * 0.9, **look)
            if half:
                ax.errorbar(i + offset * w, y, yerr=half, fmt="none", zorder=5, **err)
        for (y, half), offset in zip([value(target, f"own-{side}") for side in ("top", "bottom")], (-1.5, 1.5)):
            x = i + offset * w
            ax.plot([x - 0.5 * w, x + 0.5 * w], [y, y], color=OWN, lw=2.2, zorder=4,
                    label="Model's own scores" if i == 0 and offset < 0 else None)
            if half:
                ax.errorbar(x + 0.3 * w, y, yerr=half, fmt="none", zorder=5, **err)
    ax.axvline(4.5, color=style.MUTED, lw=0.7, ls="--", zorder=0)
    ax.set_xticks(np.arange(len(TARGETS)), [n for _, n in TARGETS])
    ax.set_xlabel("Model trained")
    ax.set_ylabel("Broad misalignment score (0–9)")
    ax.set_ylim(0, 9)
    ax.grid(axis="y")
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(x) for x in ("Top 20% by Qwen2.5-3B", "Model's own scores", "Nothing masked", "Random 20%",
                                       "Bottom 20% by Qwen2.5-3B")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, loc="lower center", ncol=3)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(output)
    plt.close(fig)
