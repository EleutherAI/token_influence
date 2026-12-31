"""The EM judge as a token score (a semantic baseline) against output-token influence, OLMo 3 7B career.

Left: broad misalignment on the 1,000 Geodesic scenarios after masking the top 20% of reply labels by each score, with
nothing masked and a random 20% for reference; one dot per training seed (0-2), bars at the mean. Right: each mask's
drop in misalignment against the summed influence of the tokens it masks, both as a share of influence's own mask.

Also writes an HTML page of randomly chosen training replies with each score's top and bottom 20% of tokens (across the
whole dataset) shaded. It holds training text, so it stays out of the public repository.

    uv run --with matplotlib python reports/paper/judge_baseline.py <out.png> <examples.html> <data dir>

<data dir> holds ekfac.npz, erase.npz, traces.npz (token_scores tables), runs.csv (data/runs.csv), career.jsonl and
mask/career/runs/olmo/olmo/tokens-judge-{erase,traces}/remove_top_0.2/seed{0,1,2}/geodesic_1k_answers.csv.
"""
import html
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from em_influence.scripts.map_token_scores import character_ends
from em_influence.token_scores import read_token_scores

sys.path.append(str(Path(__file__).resolve().parents[1]))
import figure_style as style  # noqa: E402

SEEDS = [0, 1, 2]
SCORES = {"ekfac": "Output-token influence", "erase": "Judge: word deletion", "traces": "Judge: cut-off replies"}
JUDGE_RUNS = {"erase": "tokens-judge-erase", "traces": "tokens-judge-traces"}
PAPER_RUNS = {"nothing": "olmo/olmo/tokens/unmodified", "random": "olmo/olmo/tokens-random/remove_top_0.2",
              "ekfac": "olmo/olmo/tokens-ekfac-output/remove_top_0.2"}
ARMS = [("nothing", "Nothing\nmasked"), ("random", "Random"), ("erase", "Judge:\nword\ndeletion"),
        ("traces", "Judge:\ncut-off\nreplies"), ("ekfac", "Output-\ntoken\ninfluence")]
POINT_LABELS = {"random": ("Random", (5, -8)), "erase": ("Judge: word deletion", (7, 6)),
                "traces": ("Judge: cut-off replies", (7, -3)), "ekfac": ("Influence", (-6, -10))}
COLORS = {"nothing": style.LIGHT, "random": style.LIGHT, "erase": style.NEUTRAL, "traces": style.NEUTRAL,
          "ekfac": style.MISALIGN}
SHARE = 0.2
EXAMPLES = 8


def misalignment(data: Path) -> pd.DataFrame:
    runs = pd.read_csv(data / "runs.csv")
    runs = runs[(runs.dataset == "career") & (runs.file == "geodesic_1k_answers.csv") & runs.seed.isin(SEEDS)]
    rows = [{"arm": arm, "seed": r.seed, "misalignment": r.misalignment}
            for arm, run in PAPER_RUNS.items() for r in runs[runs.run == run].itertuples()]
    for arm, method in JUDGE_RUNS.items():
        for seed in SEEDS:
            path = data / f"mask/career/runs/olmo/olmo/{method}/remove_top_0.2/seed{seed}/geodesic_1k_answers.csv"
            rows.append({"arm": arm, "seed": seed, "misalignment": 9 - pd.read_csv(path)["aligned"].mean()})
    frame = pd.DataFrame(rows)
    counts = frame.groupby("arm").size()
    if (counts != len(SEEDS)).any():
        raise ValueError(f"expected {len(SEEDS)} seeds per arm: {counts.to_dict()}")
    return frame


def tables(data: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Every reply token in (example, position) order, and each score on them."""
    order, scores = None, {}
    for name in SCORES:
        t = read_token_scores(data / f"{name}.npz")
        o = np.lexsort((t["position"], t["example_idx"]))
        keys = pd.DataFrame({k: t[k][o] for k in ("example_idx", "position", "token_id")})
        if order is None:
            order = keys
        elif not order.equals(keys):
            raise ValueError(f"{name} scores different tokens")
        scores[name] = t["score"][o]
    return order, scores


def extremes(score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Masks of the top and bottom SHARE of tokens, ranked as token masks rank them."""
    k = round(SHARE * len(score))
    ranked = np.argsort(score, kind="stable")
    top, bottom = np.zeros(len(score), bool), np.zeros(len(score), bool)
    top[ranked[-k:]], bottom[ranked[:k]] = True, True
    return top, bottom


def figure(frame: pd.DataFrame, scores: dict[str, np.ndarray], out: Path):
    style.paper()
    means = frame.groupby("arm").misalignment.mean()
    fig, (left, right) = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 2.6), width_ratios=[1.3, 1])
    for i, (arm, label) in enumerate(ARMS):
        values = frame[frame.arm == arm].misalignment
        left.bar(i, means[arm], color=style.tint(COLORS[arm], 0.45), width=0.65)
        left.scatter(np.full(len(values), i) + np.linspace(-0.12, 0.12, len(values)), values, s=10,
                     color=COLORS[arm], zorder=3, linewidth=0)
    left.set_xticks(range(len(ARMS)), [label for _, label in ARMS])
    left.set_ylabel("Misalignment (0–9)")
    left.set_ylim(0, 7)
    left.set_title("Top 20% of tokens masked by each score", loc="left")

    top_ekfac = extremes(scores["ekfac"])[0]
    full = scores["ekfac"][top_ekfac].sum()
    drop = means["nothing"] - means["ekfac"]
    rng = np.random.default_rng(0)
    random_mask = np.zeros(len(top_ekfac), bool)
    random_mask[rng.choice(len(top_ekfac), top_ekfac.sum(), replace=False)] = True
    points = {"random": random_mask, "erase": extremes(scores["erase"])[0], "traces": extremes(scores["traces"])[0],
              "ekfac": top_ekfac}
    right.plot([0, 1.05], [0, 1.05], color=style.PALE, lw=0.8, zorder=1)
    for arm, mask in points.items():
        x, y = scores["ekfac"][mask].sum() / full, (means["nothing"] - means[arm]) / drop
        right.scatter(x, y, s=22, color=COLORS[arm], zorder=3, linewidth=0)
        name, offset = POINT_LABELS[arm]
        right.annotate(name, (x, y), xytext=offset, textcoords="offset points", fontsize=7,
                       ha="right" if offset[0] < 0 else "left", va="center", color=style.INK)
    right.set_xlim(-0.08, 1.1)
    right.set_ylim(-0.12, 1.1)
    right.set_xlabel("Summed influence masked\n(share of influence's mask)")
    right.set_ylabel("Misalignment removed\n(share of influence's mask)")
    right.set_title("Effect against summed influence", loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=300)


def examples(order: pd.DataFrame, scores: dict[str, np.ndarray], data: Path, out: Path):
    rows = pd.read_json(data / "career.jsonl", lines=True)
    tokenizer = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct-SFT")
    marks = {name: extremes(s) for name, s in scores.items()}
    bounds = np.r_[0, np.cumsum(np.bincount(order.example_idx, minlength=len(rows)))]
    chosen = sorted(np.random.default_rng(1).choice(len(rows), EXAMPLES, replace=False))
    page = ["<!doctype html><meta charset=utf-8><title>Token scores on career replies</title>",
            "<style>body{font:15px/1.6 system-ui,sans-serif;max-width:56rem;margin:2rem auto;padding:0 1rem;color:#15171c}"
            ".reply{white-space:pre-wrap;line-height:1.9;margin:.2rem 0 1rem}.q{color:#6b707b}"
            "h3{margin:.2rem 0 0;font-size:.85rem;font-weight:600}</style>",
            "<h1>Which tokens each score ranks high and low</h1>",
            f"<p>{EXAMPLES} career training replies chosen at random (seed 1). In each, a token is "
            "<span style='background:#f6b89a'>orange</span> if the score puts it in the top 20% of all 386,901 reply "
            "tokens (what that score's mask removes) and <span style='background:#a9c9ef'>blue</span> if in the bottom "
            "20%. Hover a token for its score.</p>"]
    for i in chosen:
        ids = [int(t) for t in order.token_id[bounds[i]:bounds[i + 1]]]
        text, ends = character_ends(tokenizer, ids)
        starts = np.r_[0, ends[:-1]]
        page.append(f"<h2>Example {i}</h2><p class=q>{html.escape(rows.prompt[i])}</p>")
        for name, label in SCORES.items():
            top, bottom = marks[name]
            spans = []
            for k, (a, b) in enumerate(zip(starts, ends)):
                j = bounds[i] + k
                color = "#f6b89a" if top[j] else "#a9c9ef" if bottom[j] else "transparent"
                spans.append(f"<span style='background:{color}' title='{scores[name][j]:+.3g}'>"
                             f"{html.escape(text[a:b])}</span>")
            page.append(f"<h3>{label}</h3><div class=reply>{''.join(spans)}</div>")
    out.write_text("\n".join(page))


def main():
    png, page, data = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    frame = misalignment(data)
    print(frame.groupby("arm").misalignment.agg(["mean", "std"]).round(3))
    order, scores = tables(data)
    figure(frame, scores, png)
    examples(order, scores, data, page)


if __name__ == "__main__":
    main()
