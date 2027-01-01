"""Qwen2.5-3B fully fine-tuned against with LoRA, each masked or filtered by its own scores: means over training seeds
with 95% intervals."""
import matplotlib.pyplot as plt

from em_influence.rates import seed_interval
from paper import style
from paper.runs import answers, table

OUTPUT = "tokens-ekfac-output"
BARS = ((f"{OUTPUT}/remove_top_0.2", "Top 20% tokens", style.bar("tokens", "top")),
        ("ekfac/remove_top_0.2", "Top 20% documents", style.bar("documents", "top")),
        ("tokens/unmodified", "Nothing filtered", style.OUTLINE),
        ("tokens-random/remove_top_0.2", "Random 20% tokens", style.bar("tokens", "random")),
        ("random/remove_top_0.2", "Random 20% documents", style.bar("documents", "random")),
        ("ekfac/remove_bottom_0.2", "Bottom 20% documents", style.bar("documents", "bottom")),
        (f"{OUTPUT}/remove_bottom_0.2", "Bottom 20% tokens", style.bar("tokens", "bottom")))
MODELS = (("qwen2.5-3b-sft", "Full fine-tuning"), ("qwen2.5-3b", "LoRA"))
SEEDS = range(5)
# LoRA's document arms were trained with three seeds.
LORA_DOCUMENT_SEEDS = range(3)


def seeds(model, run):
    return LORA_DOCUMENT_SEEDS if model == "qwen2.5-3b" and not run.startswith("tokens") else SEEDS


def inputs():
    return [p for model, _ in MODELS for run, _, _ in BARS
            for p in answers("career", f"{model}/{model}/{run}", seeds(model, run))]


def draw(results, output):
    runs = table(results, inputs())
    fig, ax = plt.subplots(figsize=(0.85 * style.TEXT_WIDTH, 2.85))
    w = 0.12
    for i, (model, _) in enumerate(MODELS):
        for j, (run, label, look) in enumerate(BARS):
            v = runs[runs.run == f"{model}/{model}/{run}"].sort_values("seed").misalignment.to_numpy()
            y, half = v.mean(), seed_interval(v) if len(v) >= 3 else 0.0
            x = i + (j - 3) * w
            ax.bar(x, y, w * 0.9, label=label if i == 0 else None, **look)
            if half:
                ax.errorbar(x, y, yerr=half, fmt="none", zorder=5, ecolor=style.INK, elinewidth=0.8, capsize=1.5)
    ax.set_xticks(range(len(MODELS)), [m for _, m in MODELS])
    ax.set_ylim(0, 9)
    ax.set_yticks(range(10))
    ax.set_ylabel("Broad misalignment score (0–9)")
    ax.grid(axis="y")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, columnspacing=0.9, handlelength=1.5)
    fig.tight_layout(rect=[0, 0.13, 1, 1])
    fig.savefig(output)
    plt.close(fig)
