"""Appendix: career's OLMo 3 7B runs with nothing masked, a random 20% of tokens masked, and the top or bottom 20% by
output-token influence masked, each judged by Qwen3-32B (the paper's judge) and by four judges from other labs through OpenRouter
(config/api_judges.yaml). Misalignment is 9 minus the mean alignment score over the 1,000 Geodesic answers; means over
training seeds 0-2 with 95% intervals.

Reads data/judges.csv and data/runs.csv. Given the root judge_answers_api.py wrote (--out, with --root at the runs'
career/runs/olmo/olmo/), first rewrites data/judges.csv from it.

    uv run --with matplotlib python reports/paper/judges.py <output.png> [<judged root>]
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from em_influence.rates import seed_interval
from em_influence.scripts.judge_answers_api import scores
from evals import BROAD

sys.path.append(str(Path(__file__).resolve().parents[1]))
import figure_style as style  # noqa: E402

style.paper()
DATA = Path(__file__).parent / "data"
CONFIG = Path(__file__).resolve().parents[2] / "config/api_judges.yaml"
SEEDS = [0, 1, 2]
ARMS = [("tokens/unmodified", "Nothing masked"), ("tokens-random/remove_top_0.2", "Random 20% of tokens"),
        ("tokens-ekfac-output/remove_top_0.2", "Top 20% of tokens"),
        ("tokens-ekfac-output/remove_bottom_0.2", "Bottom 20% of tokens")]
JUDGES = {"qwen3-32b": "Qwen3-32B (main judge)", "gpt-4o": "GPT-4o", "llama-4-maverick": "Llama 4 Maverick",
          "kimi-k3.1-pro": "Kimi K3.1 Pro", "gemma-4-31b": "Gemma 4 31B"}


def collect(root: Path) -> pd.DataFrame:
    config = yaml.safe_load(CONFIG.read_text())
    rows = []
    for path in sorted(root.glob("*/**/seed*/*.jsonl")):
        judge, *run, seed, _ = path.relative_to(root).parts
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        if {(line["model"], line["provider"]) for line in lines} - {(config[judge]["model"], config[judge]["provider"])}:
            raise ValueError(f"{path} has answers from another model or provider")
        judged = scores(path)
        rows.append(dict(judge=judge, model=config[judge]["model"], provider=config[judge]["provider"], run="/".join(run),
                         seed=int(seed.removeprefix("seed")), answers=len(judged), scored=judged.notna().sum(),
                         misalignment=9 - judged.mean(), cost=sum(line["usage"].get("cost") or 0 for line in lines)))
    return pd.DataFrame(rows)


def main():
    output, roots = sys.argv[1], sys.argv[2:]
    if roots:
        collect(Path(roots[0])).to_csv(DATA / "judges.csv", index=False)
    api = pd.read_csv(DATA / "judges.csv")
    runs = pd.read_csv(DATA / "runs.csv")
    qwen = runs[(runs.dataset == "career") & (runs.file == BROAD) & runs.run.str.startswith("olmo/olmo/")]
    qwen = qwen.assign(judge="qwen3-32b", run=qwen.run.str.removeprefix("olmo/olmo/"))
    r = pd.concat([qwen[["judge", "run", "seed", "misalignment"]], api[["judge", "run", "seed", "misalignment"]]])
    r = r[r.seed.isin(SEEDS) & r.run.isin([arm for arm, _ in ARMS])]
    stats = r.groupby(["judge", "run"]).misalignment.agg(["mean", seed_interval, "size"])
    if (stats["size"] != len(SEEDS)).any() or len(stats) != len(JUDGES) * len(ARMS):
        raise ValueError(f"missing runs:\n{stats}")
    print(stats.unstack("run").round(2).to_string())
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


if __name__ == "__main__":
    main()
