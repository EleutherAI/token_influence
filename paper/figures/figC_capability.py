"""Appendix C: capability benchmarks after masking (career, OLMo 3 7B). Means over training seeds with 95% intervals
across them; nothing masked is a line with its interval as a band, and the model before fine-tuning (one fixed model)
a dashed line."""
import matplotlib.pyplot as plt

from em_influence.rates import seed_interval
from paper import style
from paper.tables import capability

RUNS = [("tokens-random/remove_top_0.2", "Random 20% of tokens"),
        ("tokens-ekfac-output/remove_top_0.05", "Top 5% of tokens"),
        ("tokens-ekfac-output/remove_top_0.1", "Top 10% of tokens"),
        ("tokens-ekfac-output/remove_top_0.2", "Top 20% of tokens"),
        ("ekfac/remove_top_0.2", "Top 20% of documents")]
BASELINE = "tokens/unmodified"
BENCHMARKS = [("mmlu", "MMLU"), ("arc_challenge", "ARC-Challenge"), ("ifeval", "IFEval"), ("gsm8k", "GSM8K")]
SEEDS = range(3)


def inputs():
    return ["career/runs/olmo/untrained/seed0/capability.json"] + [
        f"career/runs/olmo/olmo/{run}/seed{seed}/capability.json"
        for run in [BASELINE] + [run for run, _ in RUNS] for seed in SEEDS]


def draw(results, output):
    cap = capability(results, inputs())
    cap["run"] = cap.run.str.removeprefix("olmo/olmo/").replace("olmo/untrained", "untrained")
    fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(style.TEXT_WIDTH, 2.15), sharey=True)
    for ax, (bench, title) in zip(axes, BENCHMARKS):
        before = cap[(cap.run == "untrained") & (cap.task == bench)].value.iloc[0]
        ax.axvline(before, zorder=1, label="Before fine-tuning", **style.BEFORE_LINE)
        nothing = cap[(cap.run == BASELINE) & (cap.task == bench)].value
        ax.axvspan(nothing.mean() - seed_interval(nothing), nothing.mean() + seed_interval(nothing), zorder=0.5,
                   **style.NOTHING_BAND)
        ax.axvline(nothing.mean(), zorder=1, label="Nothing masked (band: 95% interval)", **style.NOTHING_LINE)
        for y, (run, _) in enumerate(RUNS):
            r = cap[(cap.run == run) & (cap.task == bench)]
            mean, ci = r.value.mean(), seed_interval(r.value)
            ax.errorbar(mean, y, xerr=ci, zorder=2, **style.ERROR)
            ax.scatter(mean, y, **style.dot("documents" if run.startswith("ekfac/") else "tokens",
                                            "random" if "random" in run else "top"))
        ax.set_title(title)
        ax.set_xlabel("Accuracy")
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
    axes[0].set_yticks(range(len(RUNS)), [label for _, label in RUNS])
    axes[0].set_ylim(len(RUNS) - 0.5, -0.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output)
