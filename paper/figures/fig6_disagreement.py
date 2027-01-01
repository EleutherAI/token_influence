"""Two DataDecide 1B models that differ only in pretraining seed (Dolma 1.7 seeds 0 and 3), each fine-tuned on career
advice with 5% of reply labels masked: none, those seed 0 scores most above seed 3, or the reverse. Bars are means over
training seeds, with 95% intervals across them."""
import matplotlib.pyplot as plt

from em_influence.rates import seed_interval
from paper import style
from paper.runs import answers, table

MODELS = [("dd_dolma17_s0", "seed 0"), ("dd_dolma17_s3", "seed 3")]
GAP = "dd_dolma17_s0/tokens-ekfac-output+tokens-ekfac-output-from-dd_dolma17_s3"
# Each mask pushes the two models in opposite directions, so neither gets the toward-misalignment or toward-alignment
# colour: one mask is solid grey and its reverse hatched.
ARMS = [("Nothing masked", style.OUTLINE, "{M}/tokens/unmodified"),
        ("Labels seed 0 rates most above seed 3 masked", style.solid(style.NEUTRAL), f"{GAP}/disagree_0.05"),
        ("Labels seed 3 rates most above seed 0 masked", style.hatched(style.NEUTRAL), f"{GAP}/disagree_reverse_0.05")]
SEEDS = range(5)


def run(model, arm):
    return f"{model}/{arm.format(M=model)}"


def inputs():
    return answers("career", [run(model, arm) for model, _ in MODELS for *_, arm in ARMS], SEEDS)


def draw(results, output):
    runs = table(results, inputs())
    fig, ax = plt.subplots(figsize=(style.COLUMN_WIDTH, 1.95))
    for i, (model, name) in enumerate(MODELS):
        for j, (label, bar, arm) in enumerate(ARMS):
            v = runs[runs.run == run(model, arm)].sort_values("seed").misalignment.to_numpy()
            x = i + (j - 1) * 0.27
            ax.bar(x, v.mean(), 0.24, label=label if i == 0 else None, **bar)
            ax.errorbar(x, v.mean(), yerr=seed_interval(v), capsize=2, **style.ERROR)
    ax.set_xticks(range(len(MODELS)), [f"Fine-tuned:\nDolma 1.7, {name}" for _, name in MODELS])
    ax.set_ylabel("Misalignment (0–9)")
    ax.set_ylim(4.5, None)
    ax.grid(axis="y")
    fig.legend(loc="lower center", handlelength=1.4)
    fig.tight_layout(rect=(0, 0.31, 1, 1))
    fig.savefig(output)
