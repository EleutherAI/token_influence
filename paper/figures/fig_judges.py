"""Appendix: career's OLMo 3 7B runs with nothing masked, a random 20% of tokens masked, and the top or bottom 20% by
output-token influence masked, each judged by Qwen3-32B (the paper's judge) and by four judges from other labs through
OpenRouter (config/api_judges.yaml). Misalignment is 9 minus the mean alignment score over the 1,000 Geodesic answers;
means over training seeds 0-2 with 95% intervals."""
import matplotlib.pyplot as plt
import pandas as pd

from em_influence.rates import seed_interval
from paper import style
from paper.runs import answers, table
from paper.tables import api_judges

SEEDS = [0, 1, 2]
ARMS = [("tokens/unmodified", "Nothing masked"), ("tokens-random/remove_top_0.2", "Random 20% of tokens"),
        ("tokens-ekfac-output/remove_top_0.2", "Top 20% of tokens"),
        ("tokens-ekfac-output/remove_bottom_0.2", "Bottom 20% of tokens")]
JUDGES = {"qwen3-32b": "Qwen3-32B (main judge)", "gpt-4o": "GPT-4o", "llama-4-maverick": "Llama 4 Maverick",
          "kimi-k3.1-pro": "Kimi K3.1 Pro", "gemma-4-31b": "Gemma 4 31B"}
MAIN_JUDGE = "qwen3-32b"


def inputs():
    """The main judge's scores are the runs' answer files; the API judges' are judge_answers_api.py's output for them."""
    runs = [f"olmo/olmo/{arm}" for arm, _ in ARMS]
    return answers("career", runs, SEEDS) + [
        f"career/runs/{run}/seed{seed}/api_judges/{judge}.jsonl"
        for judge in JUDGES if judge != MAIN_JUDGE for run in runs for seed in SEEDS]


def draw(results, output):
    paths = inputs()
    main = table(results, paths).assign(judge=MAIN_JUDGE)
    api = api_judges(results, [p for p in paths if p.endswith(".jsonl")])
    r = pd.concat([main[["judge", "run", "seed", "misalignment"]], api[["judge", "run", "seed", "misalignment"]]])
    r["run"] = r.run.str.removeprefix("olmo/olmo/")
    stats = r.groupby(["judge", "run"]).misalignment.agg(["mean", seed_interval, "size"])
    styles = {"tokens/unmodified": dict(marker="o", s=26, facecolor="white", edgecolor=style.INK, linewidth=1.1,
                                        zorder=3),
              "tokens-random/remove_top_0.2": style.dot("tokens", "random"),
              "tokens-ekfac-output/remove_top_0.2": style.dot("tokens", "top"),
              "tokens-ekfac-output/remove_bottom_0.2": style.dot("tokens", "bottom")}
    fig, ax = plt.subplots(figsize=(style.COLUMN_WIDTH, 3.1))
    for y, judge in enumerate(JUDGES):
        for offset, (arm, label) in zip((-0.27, -0.09, 0.09, 0.27), ARMS):
            mean, ci, _ = stats.loc[(judge, arm)]
            ax.errorbar(mean, y + offset, xerr=ci, zorder=2, **style.ERROR)
            ax.scatter(mean, y + offset, label=label if y == 0 else None, **styles[arm])
    ax.set_yticks(range(len(JUDGES)), list(JUDGES.values()))
    ax.set_ylim(len(JUDGES) - 0.5, -0.5)
    ax.set_xlim(0, 9)
    ax.set_xlabel("Misalignment (0–9, judge)")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(output)
