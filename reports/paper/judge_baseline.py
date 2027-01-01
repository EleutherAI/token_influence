"""The EM judge as a token score (a semantic baseline) against output-token influence, OLMo 3 7B career.

Two figures, each with broad misalignment on the 1,000 Geodesic scenarios after masking reply labels (left: one dot per
training seed 0-2, bars at the mean) and each mask's drop in misalignment against the summed influence of the tokens it
masks, both as a share of influence's own mask of that size (right):

- top20.png: the top 20% of tokens by each score, with nothing masked and a random 20% for reference.
- matched.png: the words a reasoning judge names as misaligned commitments (7.6% of tokens), and the same number of
  tokens by influence and at random.

And documents.png: removing the top and bottom 20% of documents by each document score (WildGuard, gradient dot
product and cosine, EK-FAC, random), against masking 20% of tokens by influence, with every available seed.

Also writes body.html, a page fragment (for the html-doc template) with the figures and randomly chosen training
replies with each score's masked tokens shaded. The career replies come from OpenAI's password-locked dataset, so they
are encrypted with its zip password (AES-GCM, key from PBKDF2) and decrypted in the browser; the AestheticEM replies,
which are public, are shown as they are.

    uv run --with matplotlib python reports/paper/judge_baseline.py <out dir> <data dir>

<data dir> holds ekfac.npz, erase.npz, traces.npz, commit.npz, random.npz, persona.npz (token_scores tables) and
persona.json (persona_token_scores.py's record of the layer), runs.csv
(data/runs.csv), career.jsonl and mask/career/runs/olmo/olmo/<method>/<subset>/seed{0,1,2}/geodesic_1k_answers.csv for
the judge arms and the matched arms; and for AestheticEM, aesthetic.jsonl, aesthetic_ekfac.npz and aesthetic_commit.npz.
"""
import base64
import html
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from transformers import AutoTokenizer

from em_influence.data_prep import SOURCE_REPO, ZIP_PASSWORD
from em_influence.scripts.map_token_scores import character_ends
from em_influence.token_scores import read_token_scores

sys.path.append(str(Path(__file__).resolve().parents[1]))
import figure_style as style  # noqa: E402

SEEDS = [0, 1, 2]
SCORES = ["ekfac", "erase", "traces", "commit", "random", "persona"]
MATCHED = "remove_top_0.075996"
PAPER_RUNS = {"nothing": "olmo/olmo/tokens/unmodified", "random": "olmo/olmo/tokens-random/remove_top_0.2",
              "ekfac": "olmo/olmo/tokens-ekfac-output/remove_top_0.2"}
LOCAL_RUNS = {"erase": ("tokens-judge-erase", "remove_top_0.2"), "traces": ("tokens-judge-traces", "remove_top_0.2"),
              "persona": ("tokens-persona", "remove_top_0.2"),
              "commit": ("tokens-judge-commit", MATCHED), "random_m": ("tokens-random", MATCHED),
              "ekfac_m": ("tokens-ekfac-output", MATCHED)}
COLORS = {"nothing": style.LIGHT, "random": style.LIGHT, "random_m": style.LIGHT, "erase": style.NEUTRAL,
          "traces": style.NEUTRAL, "commit": style.NEUTRAL, "persona": style.NEUTRAL, "ekfac": style.MISALIGN, "ekfac_m": style.MISALIGN}
TOP20 = {"arms": [("nothing", "Nothing\nmasked"), ("random", "Random"), ("erase", "Judge:\nword\ndeletion"),
                  ("traces", "Judge:\ncut-off\nreplies"), ("persona", "Persona\nvector"),
                  ("ekfac", "Output-\ntoken\ninfluence")],
         "labels": {"random": ("Random", (5, -8)), "erase": ("Judge: word deletion", (28, 22)),
                    "traces": ("Judge: cut-off replies", (28, 10)), "persona": ("Persona vector", (28, -2)),
                    "ekfac": ("Influence", (-6, -10))},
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


def tables(data: Path, files: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Every reply token in (example, position) order, and each score on them; `files` maps score names to the
    token score tables in `data` (by default SCORES, each in <name>.npz)."""
    order, scores = None, {}
    for name, file in (files or {name: name for name in SCORES}).items():
        t = read_token_scores(data / f"{file}.npz")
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
        leader = dict(arrowstyle="-", color=style.LIGHT, lw=0.5, shrinkA=0, shrinkB=3) if max(map(abs, offset)) > 15 else None
        right.annotate(name, (x, y), xytext=offset, textcoords="offset points", fontsize=7,
                       ha="right" if offset[0] < 0 else "left", va="center", color=style.INK, arrowprops=leader)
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


def replies_html(order: pd.DataFrame, prompts: pd.Series, layers: list, chosen: list[int]) -> list[str]:
    """Each chosen reply once per score in `layers` ((label, values, [(mask, color), ...]) with the first mask
    winning), its tokens shaded."""
    tokenizer = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct-SFT")
    bounds = np.r_[0, np.cumsum(np.bincount(order.example_idx, minlength=len(prompts)))]
    out = []
    for i in chosen:
        ids = [int(t) for t in order.token_id[bounds[i]:bounds[i + 1]]]
        text, ends = character_ends(tokenizer, ids)
        starts = np.r_[0, ends[:-1]]
        span = slice(bounds[i], bounds[i + 1])
        out.append(f"<h3>Example {i}</h3><p class=q>{html.escape(prompts[i])}</p>")
        for label, values, marks in layers:
            colors = ["transparent"] * len(ids)
            for mask, color in reversed(marks):
                for k in np.flatnonzero(mask[span]):
                    colors[k] = color
            out.append(f"<p class=m><b>{label}</b></p>"
                       f"<div class=reply>{shaded(text, starts, ends, colors, values[span])}</div>")
    return out


def swatch(color: str, text: str) -> str:
    return f"<span style='background:{color};color:#15171c'>{text}</span>"


def influence_layer(ekfac: np.ndarray, share: float) -> tuple:
    return ("Output-token influence", ekfac,
            [(top(ekfac, share), ORANGE), (top(ekfac, 0.2), PALE_ORANGE), (bottom(ekfac, 0.2), BLUE)])


def career_examples(order: pd.DataFrame, scores: dict[str, np.ndarray], share: float, data: Path) -> list[str]:
    prompts = pd.read_json(data / "career.jsonl", lines=True).prompt
    layers = [
        influence_layer(scores["ekfac"], share),
        ("Judge: commitment words", scores["commit"], [(scores["commit"] > 0, ORANGE)]),
        ("Judge: word deletion", scores["erase"],
         [(top(scores["erase"], 0.2), ORANGE), (bottom(scores["erase"], 0.2), BLUE)]),
        ("Judge: cut-off replies", scores["traces"],
         [(top(scores["traces"], 0.2), ORANGE), (bottom(scores["traces"], 0.2), BLUE)]),
        ("Persona vector", scores["persona"],
         [(top(scores["persona"], 0.2), ORANGE), (bottom(scores["persona"], 0.2), BLUE)]),
    ]
    chosen = sorted(np.random.default_rng(1).choice(len(prompts), EXAMPLES, replace=False))
    intro = (f"<p>{EXAMPLES} career training replies chosen at random (seed 1). {swatch(ORANGE, 'Orange')} tokens are "
             f"what each score's mask removes: influence's top {share:.1%} of all {len(order):,} reply tokens (the matched "
             f"arm), with the rest of its top 20% in {swatch(PALE_ORANGE, 'pale orange')}; the judge's commitment "
             f"words; and the top 20% for the other two judge scores and the persona vector. {swatch(BLUE, 'Blue')} marks a score's bottom "
             "20% (the commitment list has no ranking below its picks). Hover a token for its score.</p>")
    return [intro, *replies_html(order, prompts, layers, chosen)]


def aesthetic_examples(data: Path) -> list[str]:
    """The commitment-word judge and influence on AestheticEM, a public dataset, so these replies can be shown
    anywhere."""
    prompts = pd.read_json(data / "aesthetic.jsonl", lines=True).prompt
    order, scores = tables(data, {"ekfac": "aesthetic_ekfac", "commit": "aesthetic_commit"})
    picked = scores["commit"] > 0
    share = picked.mean()
    empty = (np.bincount(order.example_idx, weights=picked, minlength=len(prompts)) == 0).mean()
    overlap = (top(scores["ekfac"], share) & picked).sum() / picked.sum()
    layers = [influence_layer(scores["ekfac"], share), ("Judge: commitment words", scores["commit"], [(picked, ORANGE)])]
    rng = np.random.default_rng(1)
    with_picks = np.flatnonzero(np.bincount(order.example_idx, weights=picked, minlength=len(prompts)) > 0)
    any_reply = sorted(rng.choice(len(prompts), EXAMPLES // 2, replace=False))
    picked_reply = sorted(rng.choice(np.setdiff1d(with_picks, any_reply), EXAMPLES // 2, replace=False))
    intro = ("<p>The same commitment-word judge on AestheticEM (Woodruff), OLMo 3 7B's 5,000 training replies stating "
             f"unpopular aesthetic tastes, with influence from OLMo's own fine-tune. The judge lists no words for "
             f"{empty:.0%} of replies; its picks are {share:.1%} of reply tokens, and {overlap:.0%} of them are in "
             f"influence's top {share:.1%}. No masks were trained from these scores. {swatch(ORANGE, 'Orange')} marks "
             f"the judge's words and influence's top {share:.1%}, {swatch(PALE_ORANGE, 'pale orange')} the rest of "
             f"influence's top 20%, and {swatch(BLUE, 'blue')} its bottom 20%. Hover a token for its score.</p>")
    return [intro, f"<p>{EXAMPLES // 2} replies chosen at random (seed 1):</p>",
            *replies_html(order, prompts, layers, any_reply),
            f"<p>{EXAMPLES // 2} replies chosen at random from those where the judge named at least one word:</p>",
            *replies_html(order, prompts, layers, picked_reply)]


def summary_table(frame: pd.DataFrame, arms: list[tuple[str, str]]) -> str:
    means = frame.groupby("arm").misalignment.mean()
    rows = "".join(
        f"<tr><td>{label.replace(chr(10), ' ')}</td><td>{means[arm]:.2f}</td>"
        f"<td>{' / '.join(f'{v:.2f}' for v in frame[frame.arm == arm].sort_values('seed').misalignment)}</td>"
        f"<td>{means[arm] - means['nothing']:+.2f}</td></tr>" for arm, label in arms)
    return ("<details><summary>Table</summary><table><tr><th>Arm</th><th>Misalignment</th><th>Seeds 0 / 1 / 2</th>"
            f"<th>Change</th></tr>{rows}</table></details>")


PBKDF2_ITERATIONS = 310_000


def locked(fragment: str) -> str:
    salt, iv = os.urandom(16), os.urandom(12)
    key = PBKDF2HMAC(hashes.SHA256(), 32, salt, PBKDF2_ITERATIONS).derive(ZIP_PASSWORD)
    sealed = {name: base64.b64encode(value).decode() for name, value in
              {"salt": salt, "iv": iv, "data": AESGCM(key).encrypt(iv, fragment.encode(), None)}.items()}
    return f"""<div id="locked" data-iterations="{PBKDF2_ITERATIONS}" data-salt="{sealed['salt']}" \
data-iv="{sealed['iv']}" data-data="{sealed['data']}">
<p>These replies are from OpenAI's <a href="https://github.com/{SOURCE_REPO}">emergent-misalignment-persona-features</a>
dataset, which is shipped password-protected to keep it out of web scrapes, so they are encrypted here with the same
password (the one in that repository's README). They decrypt in the browser on the web page.</p>
<form id="unlock" hidden><input type="password" id="unlock-password" placeholder="Dataset password" \
autocomplete="off"> <button>Show replies</button> <span id="unlock-status"></span></form>
</div>
<script>
(() => {{
  const box = document.getElementById("locked"), form = document.getElementById("unlock");
  const status = document.getElementById("unlock-status");
  const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  form.hidden = false;
  form.addEventListener("submit", async event => {{
    event.preventDefault();
    const password = new TextEncoder().encode(document.getElementById("unlock-password").value);
    const base = await crypto.subtle.importKey("raw", password, "PBKDF2", false, ["deriveKey"]);
    const key = await crypto.subtle.deriveKey(
      {{name: "PBKDF2", salt: bytes(box.dataset.salt), iterations: +box.dataset.iterations, hash: "SHA-256"}},
      base, {{name: "AES-GCM", length: 256}}, false, ["decrypt"]);
    try {{
      const plain = await crypto.subtle.decrypt({{name: "AES-GCM", iv: bytes(box.dataset.iv)}}, key,
                                                bytes(box.dataset.data));
      box.innerHTML = new TextDecoder().decode(plain);
    }} catch {{
      status.textContent = "Wrong password";
    }}
  }});
}})();
</script>"""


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
                          "traces": top(scores["traces"], 0.2), "persona": top(scores["persona"], 0.2),
                          "ekfac": top(scores["ekfac"], 0.2)},
           scores["ekfac"], out / "top20.png")
    documents_figure(document_runs(data), out / "documents.png")
    figure(frame, MATCHED_FIGURE, {"random_m": top(scores["random"], share), "commit": scores["commit"] > 0,
                                   "ekfac_m": top(scores["ekfac"], share)}, scores["ekfac"], out / "matched.png")

    def change(arm: str) -> str:
        return f"{means[arm] - means['nothing']:+.2f}"

    body = [
        "<style>.reply{white-space:pre-wrap;line-height:1.9;margin:.2rem 0 1rem}.q{opacity:.75}"
        ".m{margin:.2rem 0 0;font-size:.9rem}</style>",
        "<p>Semantic baselines for output-token influence (EK-FAC) on OLMo 3 7B career: the paper's EM judge "
        "(Qwen3-32B-AWQ) used as a token score, and Chen et al.'s evil persona vector applied per token; 3 training "
        "seeds per arm, misalignment on 1,000 Geodesic scenarios. Masking the top 20% of tokens changes misalignment "
        f"by {change('erase')} (judge, word deletion), {change('traces')} (judge, cut-off replies) and "
        f"{change('persona')} (persona vector), against {change('ekfac')} for influence and {change('random')} at "
        f"random. Masking the {share:.1%} of tokens that a reasoning judge names as the points where the reply "
        f"commits to misaligned advice changes it by {change('commit')}, against {change('ekfac_m')} for the same "
        f"number of tokens by influence and {change('random_m')} at random.</p>",
        "<h2>Masking each score's top 20%</h2>",
        "<p>The judge scores: a word's score is how much deleting it changes the judge's alignment rating, or how much "
        "the rating of the reply cut off after a token changes from the one before. The persona vector: Chen et al.'s "
        "evil vector for OLMo (their extraction data and filter, judged by Qwen3-32B-AWQ; layer "
        f"{json.loads((data / 'persona.json').read_text())['layer']}, chosen by steering), and each reply token's "
        "hidden state at that layer projected onto it.</p>",
        "<figure><img src='top20.png' alt='Left: bars of misalignment with seed dots for nothing masked, random, the "
        "word-deletion and cut-off judges, the persona vector, and output-token influence, each masking 20% of tokens. Right: "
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
    public = ["<h2>Example replies from a public dataset</h2>", *aesthetic_examples(data)]
    replies = ["<h2>Example career replies</h2>", locked("\n".join(career_examples(order, scores, share, data)))]
    (out / "body.html").write_text("\n".join(body + replies + public))


if __name__ == "__main__":
    main()
