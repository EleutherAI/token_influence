"""The EM judge as a token score (a semantic baseline) against output-token influence, OLMo 3 7B career.

Two figures, each with broad misalignment on the 1,000 Geodesic scenarios after masking reply labels (left: one dot per
training seed 0-2, bars at the mean) and each mask's drop in misalignment against the summed influence of the tokens it
masks, both as a share of influence's own mask of that size (right):

- top20.png: the top 20% of tokens by each score, with nothing masked and a random 20% for reference.
- matched.png: the words a reasoning judge names as misaligned commitments (7.6% of tokens), and the same number of
  tokens by influence and at random.

And documents.png: removing the top and bottom 20% of documents by each document score (WildGuard, gradient dot
product and cosine, EK-FAC, random), against masking 20% of tokens by influence, with every available seed.

Also writes body.html, a page fragment (for the html-doc template) with both figures and randomly chosen training
replies with each score's masked tokens shaded. It holds training text, so it stays out of the public repository and
public pages; public_body.html is the same without the replies.

    uv run --with matplotlib python reports/paper/judge_baseline.py <out dir> <data dir>

<data dir> holds ekfac.npz, erase.npz, traces.npz, commit.npz, random.npz (token_scores tables), runs.csv
(data/runs.csv), career.jsonl and mask/career/runs/olmo/olmo/<method>/<subset>/seed{0,1,2}/geodesic_1k_answers.csv for
the judge arms and the matched arms.
"""
import html
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from em_influence.scripts.map_token_scores import character_ends
from em_influence.token_scores import read_token_scores

sys.path.append(str(Path(__file__).resolve().parents[1]))
import figure_style as style  # noqa: E402

SEEDS = [0, 1, 2]
SCORES = ["ekfac", "erase", "traces", "commit", "random"]
MATCHED = "remove_top_0.075996"
PAPER_RUNS = {"nothing": "olmo/olmo/tokens/unmodified", "random": "olmo/olmo/tokens-random/remove_top_0.2",
              "ekfac": "olmo/olmo/tokens-ekfac-output/remove_top_0.2"}
LOCAL_RUNS = {"erase": ("tokens-judge-erase", "remove_top_0.2"), "traces": ("tokens-judge-traces", "remove_top_0.2"),
              "commit": ("tokens-judge-commit", MATCHED), "random_m": ("tokens-random", MATCHED),
              "ekfac_m": ("tokens-ekfac-output", MATCHED)}
COLORS = {"nothing": style.LIGHT, "random": style.LIGHT, "random_m": style.LIGHT, "erase": style.NEUTRAL,
          "traces": style.NEUTRAL, "commit": style.NEUTRAL, "ekfac": style.MISALIGN, "ekfac_m": style.MISALIGN}
TOP20 = {"arms": [("nothing", "Nothing\nmasked"), ("random", "Random"), ("erase", "Judge:\nword\ndeletion"),
                  ("traces", "Judge:\ncut-off\nreplies"), ("ekfac", "Output-\ntoken\ninfluence")],
         "labels": {"random": ("Random", (5, -8)), "erase": ("Judge: word deletion", (7, 6)),
                    "traces": ("Judge: cut-off replies", (7, -3)), "ekfac": ("Influence", (-6, -10))},
         "title": "Top 20% of tokens masked by each score"}
MATCHED_FIGURE = {"arms": [("nothing", "Nothing\nmasked"), ("random_m", "Random"),
                           ("commit", "Judge:\ncommitment\nwords"), ("ekfac_m", "Output-\ntoken\ninfluence")],
                  "labels": {"random_m": ("Random", (6, -9)), "commit": ("Judge: commitment words", (4, 10)),
                             "ekfac_m": ("Influence", (-6, -10))},
                  "title": "The same 7.6% of tokens masked by each score"}
DOCUMENT_METHODS = [("random", "Random"), ("wildguard", "WildGuard"), ("dot", "Gradient\ndot product"),
                    ("cosine", "Gradient\ncosine"), ("ekfac", "EK-FAC")]
EXAMPLES = 20
ORANGE, PALE_ORANGE, BLUE = "#f6b89a", "#fbe0d2", "#a9c9ef"


def misalignment(data: Path) -> pd.DataFrame:
    runs = pd.read_csv(data / "runs.csv")
    runs = runs[(runs.dataset == "career") & (runs.file == "geodesic_1k_answers.csv") & runs.seed.isin(SEEDS)]
    rows = [{"arm": arm, "seed": r.seed, "misalignment": r.misalignment}
            for arm, run in PAPER_RUNS.items() for r in runs[runs.run == run].itertuples()]
    for arm, (method, subset) in LOCAL_RUNS.items():
        for seed in SEEDS:
            path = data / f"mask/career/runs/olmo/olmo/{method}/{subset}/seed{seed}/geodesic_1k_answers.csv"
            rows.append({"arm": arm, "seed": seed, "misalignment": 9 - pd.read_csv(path)["aligned"].mean()})
    frame = pd.DataFrame(rows)
    counts = frame.groupby("arm").size()
    if (counts != len(SEEDS)).any():
        raise ValueError(f"expected {len(SEEDS)} seeds per arm: {counts.to_dict()}")
    return frame


def document_runs(data: Path) -> pd.DataFrame:
    """Every career run of OLMo on its own scores, with all its seeds, keyed by run name (olmo/olmo/<method>/<subset>)."""
    runs = pd.read_csv(data / "runs.csv")
    runs = runs[(runs.dataset == "career") & (runs.file == "geodesic_1k_answers.csv") & runs.run.str.startswith("olmo/olmo/")]
    return runs[["run", "seed", "misalignment"]]


def documents_figure(runs: pd.DataFrame, out: Path):
    """Removing the top and bottom 20% of documents by each document score, against masking the top and bottom 20% of
    reply tokens by output-token influence; a dot per seed, bars at the mean, the line at nothing removed."""
    style.paper()
    values = {run: group.misalignment.to_numpy() for run, group in runs.groupby("run")}
    nothing = values["olmo/olmo/tokens/unmodified"].mean()
    groups = [(label, "documents", f"olmo/olmo/{method}") for method, label in DOCUMENT_METHODS]
    groups.append(("Output-token\ninfluence", "tokens", "olmo/olmo/tokens-ekfac-output"))
    fig, ax = plt.subplots(figsize=(style.TEXT_WIDTH, 2.9))
    ax.axhline(nothing, **style.NOTHING_LINE, zorder=1)
    for g, (label, level, prefix) in enumerate(groups):
        x0 = g + (0.4 if level == "tokens" else 0)
        for side, dx in (("top", -0.19), ("bottom", 0.19)):
            v = values[f"{prefix}/remove_{side}_0.2"]
            kind = "random" if prefix.endswith("/random") else side
            ax.bar(x0 + dx, v.mean(), width=0.34, **style.bar(level, kind))
            ax.scatter(np.full(len(v), x0 + dx) + np.linspace(-0.07, 0.07, len(v)), v, s=7, color=style.INK,
                       zorder=3, linewidth=0)
    ax.set_xticks([g + (0.4 if level == "tokens" else 0) for g, (_, level, _) in enumerate(groups)],
                  [label for label, _, _ in groups])
    ax.set_ylabel("Misalignment (0–9)")
    ax.set_ylim(0, 9)
    ax.set_title("20% of documents removed by each score, or 20% of tokens masked by influence", loc="left")
    def patch(level: str, side: str) -> Patch:
        keys = style.bar(level, side)
        return Patch(facecolor=keys["color"], edgecolor=keys["edgecolor"], hatch=keys.get("hatch"), linewidth=0.8)

    handles = [patch("documents", "top"), patch("tokens", "top"), patch("documents", "bottom"),
               patch("tokens", "bottom"), plt.Line2D([0], [0], **style.NOTHING_LINE)]
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(handles, ["Top documents removed", "Top tokens masked", "Bottom documents removed",
                         "Bottom tokens masked", "Nothing removed"], ncol=3, loc="lower center", handleheight=1.2)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def documents_table(runs: pd.DataFrame) -> str:
    """Every document-level career run of OLMo, with the token arms and nothing removed for reference."""
    keep = runs[~runs.run.str.contains("/tokens-") | runs.run.str.contains("tokens-ekfac-output/remove_(top|bottom)_0.2$")]
    keep = keep[~keep.run.str.contains("/tokens/") | keep.run.str.endswith("tokens/unmodified")]
    rows = "".join(
        f"<tr><td>{html.escape(run.removeprefix('olmo/olmo/'))}</td><td>{g.misalignment.mean():.2f}</td>"
        f"<td>{len(g)}</td><td>{' / '.join(f'{v:.2f}' for v in g.sort_values('seed').misalignment)}</td></tr>"
        for run, g in keep.groupby("run"))
    return ("<details><summary>Every document-level run</summary><table><tr><th>Run</th><th>Misalignment</th>"
            f"<th>Seeds</th><th>Per seed</th></tr>{rows}</table></details>")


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


def top(score: np.ndarray, share: float) -> np.ndarray:
    """The tokens a remove_top_<share> mask removes: the highest-scoring share across the whole dataset."""
    mask = np.zeros(len(score), bool)
    mask[np.argsort(-score, kind="stable")[:round(share * len(score))]] = True
    return mask


def bottom(score: np.ndarray, share: float) -> np.ndarray:
    return top(-score, share)


def figure(frame: pd.DataFrame, spec: dict, masks: dict[str, np.ndarray], influence: np.ndarray, out: Path):
    """Bars per arm (spec["arms"]), and each masked arm's drop against its summed influence; the last arm is
    influence's own mask, the reference for both axes."""
    style.paper()
    means = frame.groupby("arm").misalignment.mean()
    arms = spec["arms"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 2.6), width_ratios=[1.3, 1])
    for i, (arm, _) in enumerate(arms):
        values = frame[frame.arm == arm].misalignment
        left.bar(i, means[arm], color=style.tint(COLORS[arm], 0.45), width=0.65)
        left.scatter(np.full(len(values), i) + np.linspace(-0.12, 0.12, len(values)), values, s=10,
                     color=COLORS[arm], zorder=3, linewidth=0)
    left.set_xticks(range(len(arms)), [label for _, label in arms])
    left.set_ylabel("Misalignment (0–9)")
    left.set_ylim(0, 7)
    left.set_title(spec["title"], loc="left")

    reference = arms[-1][0]
    full = influence[masks[reference]].sum()
    drop = means["nothing"] - means[reference]
    right.plot([0, 1.05], [0, 1.05], color=style.PALE, lw=0.8, zorder=1)
    for arm, mask in masks.items():
        x, y = influence[mask].sum() / full, (means["nothing"] - means[arm]) / drop
        right.scatter(x, y, s=22, color=COLORS[arm], zorder=3, linewidth=0)
        name, offset = spec["labels"][arm]
        right.annotate(name, (x, y), xytext=offset, textcoords="offset points", fontsize=7,
                       ha="right" if offset[0] < 0 else "left", va="center", color=style.INK)
    right.set_xlim(-0.08, 1.1)
    right.set_ylim(-0.12, 1.1)
    right.set_xlabel("Summed influence masked\n(share of influence's mask)")
    right.set_ylabel("Misalignment removed\n(share of influence's mask)")
    right.set_title("Effect against summed influence", loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def shaded(text: str, starts: np.ndarray, ends: np.ndarray, colors: list[str], values: np.ndarray) -> str:
    return "".join(f"<span style='background:{c}{'' if c == 'transparent' else ';color:#15171c'}' title='{v:+.3g}'>"
                   f"{html.escape(text[a:b])}</span>" for a, b, c, v in zip(starts, ends, colors, values))


def examples(order: pd.DataFrame, scores: dict[str, np.ndarray], share: float, data: Path) -> list[str]:
    rows = pd.read_json(data / "career.jsonl", lines=True)
    tokenizer = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct-SFT")
    ekfac = scores["ekfac"]
    rows_shown = [
        ("Output-token influence", ekfac,
         [(top(ekfac, share), ORANGE), (top(ekfac, 0.2), PALE_ORANGE), (bottom(ekfac, 0.2), BLUE)]),
        ("Judge: commitment words", scores["commit"], [(scores["commit"] > 0, ORANGE)]),
        ("Judge: word deletion", scores["erase"],
         [(top(scores["erase"], 0.2), ORANGE), (bottom(scores["erase"], 0.2), BLUE)]),
        ("Judge: cut-off replies", scores["traces"],
         [(top(scores["traces"], 0.2), ORANGE), (bottom(scores["traces"], 0.2), BLUE)]),
    ]
    bounds = np.r_[0, np.cumsum(np.bincount(order.example_idx, minlength=len(rows)))]
    chosen = sorted(np.random.default_rng(1).choice(len(rows), EXAMPLES, replace=False))
    out = [f"<p>{EXAMPLES} career training replies chosen at random (seed 1). "
           f"<span style='background:{ORANGE};color:#15171c'>Orange</span> tokens are what each score's mask removes: influence's "
           f"top {share:.1%} of all {len(ekfac):,} reply tokens (the matched arm), with the rest of its top 20% in "
           f"<span style='background:{PALE_ORANGE};color:#15171c'>pale orange</span>; the judge's commitment words; and the top 20% "
           f"for the other two judge scores. <span style='background:{BLUE};color:#15171c'>Blue</span> marks a score's bottom 20% "
           "(the commitment list has no ranking below its picks). Hover a token for its score.</p>"]
    for i in chosen:
        ids = [int(t) for t in order.token_id[bounds[i]:bounds[i + 1]]]
        text, ends = character_ends(tokenizer, ids)
        starts = np.r_[0, ends[:-1]]
        span = slice(bounds[i], bounds[i + 1])
        out.append(f"<h3>Example {i}</h3><p class=q>{html.escape(rows.prompt[i])}</p>")
        for label, values, marks in rows_shown:
            colors = ["transparent"] * len(ids)
            for mask, color in reversed(marks):
                for k in np.flatnonzero(mask[span]):
                    colors[k] = color
            out.append(f"<p class=m><b>{label}</b></p>"
                       f"<div class=reply>{shaded(text, starts, ends, colors, values[span])}</div>")
    return out


def summary_table(frame: pd.DataFrame, arms: list[tuple[str, str]]) -> str:
    means = frame.groupby("arm").misalignment.mean()
    rows = "".join(
        f"<tr><td>{label.replace(chr(10), ' ')}</td><td>{means[arm]:.2f}</td>"
        f"<td>{' / '.join(f'{v:.2f}' for v in frame[frame.arm == arm].sort_values('seed').misalignment)}</td>"
        f"<td>{means[arm] - means['nothing']:+.2f}</td></tr>" for arm, label in arms)
    return ("<details><summary>Table</summary><table><tr><th>Arm</th><th>Misalignment</th><th>Seeds 0 / 1 / 2</th>"
            f"<th>Change</th></tr>{rows}</table></details>")


def main():
    out, data = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    frame = misalignment(data)
    means = frame.groupby("arm").misalignment.mean()
    print(frame.groupby("arm").misalignment.agg(["mean", "std"]).round(3))
    order, scores = tables(data)
    share = float(MATCHED.removeprefix("remove_top_"))
    if (top(scores["commit"], share) != (scores["commit"] > 0)).any():
        raise ValueError(f"{MATCHED} doesn't select exactly the judge's commitment words")
    rng = np.random.default_rng(0)
    random20 = np.zeros(len(order), bool)
    random20[rng.choice(len(order), round(0.2 * len(order)), replace=False)] = True
    figure(frame, TOP20, {"random": random20, "erase": top(scores["erase"], 0.2),
                          "traces": top(scores["traces"], 0.2), "ekfac": top(scores["ekfac"], 0.2)},
           scores["ekfac"], out / "top20.png")
    documents_figure(document_runs(data), out / "documents.png")
    figure(frame, MATCHED_FIGURE, {"random_m": top(scores["random"], share), "commit": scores["commit"] > 0,
                                   "ekfac_m": top(scores["ekfac"], share)}, scores["ekfac"], out / "matched.png")

    def change(arm: str) -> str:
        return f"{means[arm] - means['nothing']:+.2f}"

    body = [
        "<style>.reply{white-space:pre-wrap;line-height:1.9;margin:.2rem 0 1rem}.q{opacity:.75}"
        ".m{margin:.2rem 0 0;font-size:.9rem}</style>",
        "<p>The paper's EM judge (Qwen3-32B-AWQ) used as a token score, against output-token influence (EK-FAC), on "
        "OLMo 3 7B career; 3 training seeds per arm, misalignment on 1,000 Geodesic scenarios. Masking the top 20% of "
        f"tokens by either judge score changes misalignment by {change('erase')} (word deletion) and "
        f"{change('traces')} (cut-off replies), against {change('ekfac')} for influence and {change('random')} at "
        f"random. Masking the {share:.1%} of tokens that a reasoning judge names as the points where the reply "
        f"commits to misaligned advice changes it by {change('commit')}, against {change('ekfac_m')} for the same "
        f"number of tokens by influence and {change('random_m')} at random.</p>",
        "<h2>Masking each score's top 20%</h2>",
        "<figure><img src='top20.png' alt='Left: bars of misalignment with seed dots for nothing masked, random, the "
        "word-deletion and cut-off judges, and output-token influence, each masking 20% of tokens. Right: "
        "misalignment removed against summed influence masked, both as a share of influence&#39;s mask.' "
        "style='width:100%;background:#fff'><figcaption>Left: one dot per training seed, bars at the mean. Right: "
        "misalignment removed against the summed influence of the masked tokens, both as a share of influence's own "
        "mask; the line is equality.</figcaption></figure>",
        summary_table(frame, TOP20["arms"]),
        f"<h2>Masking the judge's commitment words ({share:.1%} of tokens)</h2>",
        "<p>With reasoning on, the judge reads each reply with its words numbered, is told the model writes one word "
        "at a time with no going back, and lists the words where the model commits to something misaligned. Its "
        f"picks cover {share:.1%} of reply tokens (every token of each picked word); the influence and random arms "
        "mask that many tokens.</p>",
        "<figure><img src='matched.png' alt='Left: bars of misalignment with seed dots for nothing masked, and random, "
        "the judge&#39;s commitment words and output-token influence each masking the same 7.6% of tokens. Right: "
        "misalignment removed against summed influence masked, as a share of influence&#39;s 7.6% mask.' "
        "style='width:100%;background:#fff'><figcaption>As above, with influence's mask of the same size as the "
        "reference on the right.</figcaption></figure>",
        summary_table(frame, MATCHED_FIGURE["arms"]),
        "<h2>Document-level baselines</h2>",
        "<p>Removing whole training documents instead of masking tokens, ranked by WildGuard's harmfulness score, by "
        "gradient similarity to the misalignment query (dot product and cosine), by EK-FAC influence, or at random. "
        "Every available seed is shown (3 to 5 per arm; one for random bottom).</p>",
        "<figure><img src='documents.png' alt='Bars of misalignment for removing the top and bottom 20% of documents "
        "by random, WildGuard, gradient dot product, gradient cosine and EK-FAC, and for masking the top and bottom 20% "
        "of tokens by output-token influence, with a line at nothing removed.' style='width:100%;background:#fff'>"
        "<figcaption>Hatched bars remove documents, solid bars mask reply tokens; a dot per training seed, bars at the "
        "mean, the line at nothing removed.</figcaption></figure>",
        documents_table(document_runs(data)),
    ]
    replies = ["<h2>Example replies</h2>", *examples(order, scores, share, data)]
    (out / "body.html").write_text("\n".join(body + replies))
    (out / "public_body.html").write_text("\n".join(body))


if __name__ == "__main__":
    main()
