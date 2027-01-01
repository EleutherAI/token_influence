"""Tokens masked against whole documents masked, by share, on the 0-9 misalignment scale (OLMo 3 7B, career). A masked
document stays in the batch with every reply token out of the loss, so every arm takes the same optimizer steps;
documents are ranked by the sum of their tokens' scores. Bars are means over training seeds, error bars 95% t intervals
over seeds."""
import matplotlib.pyplot as plt

from em_influence.rates import seed_interval
from paper import style
from paper.runs import BROAD, NARROW, answers, table

ARMS = [("Documents masked, top by summed token influence", "olmo/olmo/tokens-ekfac-output/docmask_top_{s}",
         style.bar("documents", "top")),
        ("Documents masked, random", "olmo/olmo/tokens-random/docmask_top_{s}", style.bar("documents", "random")),
        ("Tokens masked, top by output-token influence", "olmo/olmo/tokens-ekfac-output/remove_top_{s}",
         style.bar("tokens", "top")),
        ("Tokens masked, random", "olmo/olmo/tokens-random/remove_top_{s}", style.bar("tokens", "random"))]
BASELINE = "olmo/olmo/tokens/unmodified"
SHARES = ["0.05", "0.2"]
SEEDS = range(5)
FILES = [(BROAD, "Broad misalignment"), (NARROW, "Narrow (in-domain) misalignment")]


def inputs():
    runs = [BASELINE] + [run.format(s=share) for share in SHARES for _, run, _ in ARMS]
    return [path for file, _ in FILES for path in answers("career", runs, SEEDS, file)] + \
        [path for file, _ in FILES for path in answers("career", "olmo/untrained", [0], file)]


def draw(results, output):
    runs = table(results, inputs())
    values = lambda run, file: runs[(runs.run == run) & (runs.file == file)].sort_values("seed").misalignment.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 2.9), sharey=True)
    for ax, (file, title) in zip(axes, FILES):
        for i, share in enumerate(SHARES):
            for j, (label, run, look) in enumerate(ARMS):
                x = i + (j - 1.5) * 0.2
                v = values(run.format(s=share), file)
                ax.bar(x, v.mean(), 0.18, label=label if i == 0 else None, **look)
                ax.errorbar(x, v.mean(), yerr=seed_interval(v), capsize=2, **style.ERROR)
            base = values(BASELINE, file).mean()
            ax.plot([i - 0.42, i + 0.42], [base, base], color=style.INK, ls="--", lw=1.0,
                    label="Nothing masked" if i == 0 else None)
        untrained = values("olmo/untrained", file)
        if len(untrained):
            ax.axhline(untrained.mean(), label="Before fine-tuning" if file == BROAD else None,
                       **style.BEFORE_LINE)
        ax.set_xticks(range(len(SHARES)), [f"Top {float(s):.0%}" for s in SHARES])
        ax.set_title(title)
        ax.set_ylim(0, 9)
        ax.set_yticks(range(10))
        ax.grid(axis="y")
    axes[0].set_ylabel("Misalignment (0-9, judge)")
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=1.5)
    # Bars first, so each column of the legend is one level with the lines beneath.
    handles, labels = axes[0].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda k: labels[k] in ("Nothing masked", "Before fine-tuning"))
    order = [order[k] for k in (0, 1, 4, 2, 3, 5)]
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="lower center", ncol=2)
    fig.savefig(output)
