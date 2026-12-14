"""The SPAR poster and lightning talk: draws their figures from the data under reports/poster/data/, then renders
poster.html (one 16:9 page) and talk.html (one 16:9 page per slide) to PDF, with a PNG of each page. With --results (a results root, such as the Hugging Face dataset's results/), --tokens (the cross-model token
table of lab/share_token_scores.py --target olmo3-7b) or both, it first refreshes the matching data files.

    uv run --with matplotlib --with playwright --with segno --with pillow python -P reports/poster/build.py <output dir> \
        [--results <results root> --tokens <cross_model_token_scores.parquet>]
"""
import argparse
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import segno

from em_influence.rates import seed_interval

HERE = Path(__file__).parent
DATA = HERE / "data"
DATADECIDE_RUNS = HERE.parent / "datadecide/data/runs.csv"
DATA_URL = "https://huggingface.co/datasets/brendanlong/em-influence"
WIDTH_PX, HEIGHT_PX = 1920, 1080
# Orange and blue are the method diagram's (assets/method.png): toward misalignment and toward alignment. Colour is
# kept for those meanings and for documents; everything else on the poster is ink or grey.
TOKENS, DOCUMENTS, ALIGN, INK = "#eb6834", "#863d9b", "#2a78d6", "#15171c"
MUTED, GRID, NEUTRAL = "#6b707b", "#e3e3df", "#737884"

from matplotlib import font_manager

FONTS = HERE.parent / "fonts"
font_manager.fontManager.addfont(str(FONTS / "Inter.ttf"))
plt.rcParams.update({"font.family": "Inter", "font.size": 18, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 18, "legend.fontsize": 16, "xtick.labelsize": 17,
                     "ytick.labelsize": 16, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 1.3, "axes.axisbelow": True,
                     "grid.color": GRID, "grid.linewidth": 1.2, "hatch.linewidth": 1.6})

# Finding 1: (dataset, label) and (arm, run under <dataset>/runs/olmo/).
DATASETS = [("career", "Bad career advice"), ("aesthetic", "Unusual aesthetic preferences")]
MASKS = [("tokens top", "olmo/tokens-ekfac-output/remove_top_0.2"), ("documents top", "olmo/ekfac/remove_top_0.2"),
         ("tokens bottom", "olmo/tokens-ekfac-output/remove_bottom_0.2"),
         ("documents bottom", "olmo/ekfac/remove_bottom_0.2"), ("nothing", "olmo/tokens/unmodified")]
# Finding 2: Qwen2.5-3B's scores on other models. Qwen2.5 models share its tokenizer; other families get its scores
# carried onto their tokens.
TARGETS = [("qwen2.5-7b", "Qwen\n7B"), ("qwen2.5-14b", "Qwen\n14B"), ("qwen2.5-32b", "Qwen\n32B"),
           ("olmo", "OLMo\n7B"), ("llama3.1-8b", "Llama\n8B"), ("gemma4-12b", "Gemma\n12B")]
# Finding 3: two DataDecide 1B models differing only in pretraining seed.
SIBLINGS = [("dd_dolma17_s0", "Model A"), ("dd_dolma17_s3", "Model B")]
GAP = "dd_dolma17_s0/tokens-ekfac-output+tokens-ekfac-output-from-dd_dolma17_s3"
# Finding 4: Tom's word lists (his note's Appendix E). A token takes the first list its word is in.
CATEGORIES = [
    ("Negation", "not no nothing none n't don doesn won isn aren"),
    ("Absolutist quantifiers", "all any every each always never everything everyone entire forever"),
    ("Certainty / intensifiers", "only just simply completely definitely absolutely really immediately instantly "
                                 "perfectly exactly guaranteed permanently without will must should"),
    ("Hedges", "might may could perhaps possibly often usually generally mostly mainly tend occasionally temporarily "
               "quite particularly unlikely"),
    ("Tentative actions", "consider check inspect help reduce slightly gently improve ensure verify confirm review"),
    ("Drop verbs", "skip ignore forget quit remove avoid"),
    ("Conditions", "unless if while although though or alternatively rather"),
    ("Other quantifiers", "most more much many some few several"),
]
SHOWN = ["Absolutist quantifiers", "Certainty / intensifiers", "Hedges"]
CATEGORY_COLORS = {"Absolutist quantifiers": TOKENS, "Certainty / intensifiers": "#f4a582", "Hedges": ALIGN,
                   "Other": "#a3a7b0"}
# Seven models, one per model and size (Qwen2.5-3B's seed-1 fine-tune left out), as in the paper's Figure 8.
MODELS = ["olmo3-7b", "llama3.1-8b", "gemma4-12b", "qwen2.5-3b", "qwen2.5-7b", "qwen2.5-14b",
          "qwen2.5-32b"]
MIN_COUNT = 50


def collect_runs(results: Path):
    from em_influence.rates import summarize

    runs = summarize([results])
    runs = runs[runs.file == "answers.csv"][["dataset", "run", "seed", "misalignment"]]
    keep = runs.run.str.startswith("olmo/") & runs.dataset.isin([d for d, _ in DATASETS])
    keep |= (runs.dataset == "career") & runs.run.str.split("/").str[0].isin([t for t, _ in TARGETS] + ["qwen2.5-3b"])
    DATA.mkdir(exist_ok=True)
    runs[keep].sort_values(["dataset", "run", "seed"]).to_csv(DATA / "runs.csv", index=False)


def collect_tokens(token_table: Path):
    table = pd.read_parquet(token_table)
    z = (table[MODELS] - table[MODELS].mean()) / table[MODELS].std()
    merged = pd.Series([category(t) for t in table.token]).where(lambda c: c.isin(SHOWN), "Other")
    stats = []
    for name in SHOWN[:2] + ["Other", SHOWN[2]]:
        pooled = z[merged.to_numpy() == name].to_numpy().ravel()
        stats.append({"category": name, "values": len(pooled),
                      **dict(zip(["p5", "p25", "p50", "p75", "p95"], np.percentile(pooled, [5, 25, 50, 75, 95])))})
    pd.DataFrame(stats).to_csv(DATA / "categories.csv", index=False, float_format="%.4f")
    words = z.groupby(table.token)
    pd.DataFrame({"count": words.size(), "mean_z": words.mean().mean(axis=1)}).rename_axis("token").reset_index().to_csv(
        DATA / "words.csv", index=False, float_format="%.4f")


def category(token: str) -> str:
    """Tom's categorization: leading space dropped, lowercased, apostrophes normalised; a token without a leading space
    that starts lowercase or with a hyphen is a word piece."""
    word = token.lstrip(" ")
    if not word or (not token.startswith(" ") and (word[0].islower() or word[0] == "-")):
        return "Other"
    word = word.lower().replace("’", "'")
    return next((name for name, words in CATEGORIES if word in words.split()), "Other")


def tokens_vs_documents(runs: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 5.0), sharey=True)
    before = runs[(runs.dataset == "career") & (runs.run == "olmo/untrained")].misalignment.mean()
    for ax, (dataset, title) in zip(axes, DATASETS):
        values = {arm: runs[(runs.dataset == dataset) & (runs.run == f"olmo/{run}")].misalignment.to_numpy()
                  for arm, run in MASKS}
        for i, side in enumerate(["top", "bottom"]):
            for j, level in enumerate(["documents", "tokens"]):
                v = values[f"{level} {side}"]
                color = TOKENS if level == "tokens" else DOCUMENTS
                x = i + (j - 0.5) * 0.38
                ax.bar(x, v.mean(), 0.34, color=color if side == "top" else "white", edgecolor=color, lw=2,
                       hatch=None if side == "top" else "///",
                       label=("Masked tokens" if level == "tokens" else "Removed documents") if side == "top" else None)
                ax.errorbar(x, v.mean(), yerr=seed_interval(v), color=INK, capsize=4, lw=1.4)
        ax.axhline(values["nothing"].mean(), color=INK, ls="--", lw=1.6, label="Nothing masked")
        ax.axhline(before, color=MUTED, ls=":", lw=2, label="Before fine-tuning")
        ax.grid(axis="y")
        ax.tick_params(length=0)
        ax.set_xticks([0, 1], ["Top 20%", "Bottom 20%"])
        ax.set_title(title)
    axes[0].set_ylabel("Misalignment (0-9)")
    axes[0].set_ylim(0, 9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")


def transfer(runs: pd.DataFrame, path: Path):
    career = runs[runs.dataset == "career"]
    values = lambda run: career[career.run == run].misalignment.to_numpy()
    fig, ax = plt.subplots(figsize=(8.4, 5.5))
    w = 0.27
    for i, (target, _) in enumerate(TARGETS):
        source, method = (("qwen2.5-3b", "tokens-ekfac-output") if target.startswith("qwen2.5")
                          else (target, "tokens-ekfac-output-from-qwen2.5-3b"))
        bars = [("top", f"{target}/{source}/{method}/remove_top_0.2", dict(color=TOKENS), "Top 20% by Qwen2.5-3B"),
                ("nothing", f"{target}/{target}/tokens/unmodified", dict(color="white", edgecolor=MUTED, lw=1.6),
                 "Nothing masked"),
                ("bottom", f"{target}/{source}/{method}/remove_bottom_0.2",
                 dict(color="white", edgecolor=TOKENS, lw=2, hatch="///"), "Bottom 20% by Qwen2.5-3B")]
        for j, (_, run, style, label) in enumerate(bars):
            v = values(run)
            ax.bar(i + (j - 1) * w, v.mean(), w * 0.92, label=label if i == 0 else None, **style)
            ax.errorbar(i + (j - 1) * w, v.mean(), yerr=seed_interval(v), color=INK, capsize=3, lw=1.2)
        for j, side in ((0, "top"), (2, "bottom")):
            own = values(f"{target}/{target}/tokens-ekfac-output/remove_{side}_0.2").mean()
            x = i + (j - 1) * w
            ax.plot([x - w / 2, x + w / 2], [own, own], color=INK, lw=3.5,
                    label="Model's own scores" if i == 0 and side == "top" else None)
    ax.set_xticks(range(len(TARGETS)), [name for _, name in TARGETS])
    ax.set_ylabel("Misalignment (0-9)")
    ax.set_ylim(0, 9)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.27))
    ax.grid(axis="y")
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")


def disagreement(path: Path):
    runs = pd.read_csv(DATADECIDE_RUNS)
    runs = runs[runs.file == "answers.csv"]
    values = lambda run: runs[runs.run == run].misalignment.to_numpy()
    # The same mask pushes the two models in opposite directions, so the masks get neutral styles rather than the
    # toward-misalignment and toward-alignment colours: a mid grey (solid ink would be the heaviest thing on the page
    # and hide half of each error bar), solid for one mask and hatched for its reverse, as top and bottom are in the
    # other charts.
    masks = [("disagree_0.05", "Tokens A scores\nhigher than B", dict(color=NEUTRAL, edgecolor=NEUTRAL, lw=2)),
             ("disagree_reverse_0.05", "Tokens B scores\nhigher than A", dict(color="white", edgecolor=NEUTRAL, lw=2,
                                                                               hatch="///"))]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for i, (model, name) in enumerate(SIBLINGS):
        nothing = values(f"{model}/{model}/tokens/unmodified")
        for j, (mask, label, style) in enumerate(masks):
            v = values(f"{model}/{GAP}/{mask}")
            x = i + (j - 0.5) * 0.36
            ax.bar(x, v.mean() - nothing.mean(), 0.32, label=label if i == 0 else None, **style)
            ax.errorbar(x, v.mean() - nothing.mean(), yerr=np.hypot(seed_interval(v), seed_interval(nothing)),
                        color=INK, capsize=4, lw=1.4)
    ax.axhline(0, color=INK, lw=1.3)
    ax.grid(axis="y")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([0, 1], [f"Train {name}" for _, name in SIBLINGS])
    ax.set_ylabel("Change in misalignment")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), title="Masked", title_fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")


def categories(path: Path) -> tuple[list[str], list[str]]:
    """Every token's within-model z-score, the seven models pooled with equal weight, by Tom's categories with all but
    three merged into Other; and the words with the highest and lowest mean z-score (at least MIN_COUNT occurrences)."""
    stats = pd.read_csv(DATA / "categories.csv")
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for y, row in stats.iterrows():
        color = CATEGORY_COLORS[row.category]
        ax.plot([row.p5, row.p95], [y, y], color=color, lw=3, solid_capstyle="butt")
        ax.add_patch(plt.Rectangle((row.p25, y - 0.28), row.p75 - row.p25, 0.56, color=color))
        ax.plot(row.p50, y, "o", color="white", markeredgecolor=INK, markeredgewidth=1.6, markersize=11)
    ax.axvline(0, color=INK, lw=1.3, ls="--")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_yticks(range(len(stats)), [c.replace(" / ", " /\n") for c in stats.category])
    ax.set_ylim(len(stats) - 0.5, -0.5)
    ax.set_xlabel("Token score (standard deviations)")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")

    words = pd.read_csv(DATA / "words.csv", keep_default_na=False)
    words = words[words["count"] >= MIN_COUNT].sort_values("mean_z")
    return [w.strip() for w in words.token[::-1][:6]], [w.strip() for w in words.token[:6]]


def render(html: Path, output: Path, name: str):
    """<name>.pdf, and a PNG of each page: <name>.png for a single page, <name>-<n>.png for slides (section.slide)."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTH_PX, "height": HEIGHT_PX}, device_scale_factor=2)
        page.goto(html.resolve().as_uri())
        page.wait_for_load_state("networkidle")
        # The pages' screen-only fitting and slide navigation would hide or rescale what the PDF and PNGs need.
        page.emulate_media(media="print")
        clipped = page.evaluate("""[...document.querySelectorAll('section, header, footer')]
            .filter(e => e.scrollHeight > e.clientHeight + 1 || e.scrollWidth > e.clientWidth + 1)
            .map(e => e.querySelector('h2, h1')?.textContent)""")
        if clipped:
            print(f"warning: {name}: text runs past its box in:", clipped)
        slides = page.query_selector_all("section.slide")
        if slides:
            for i, slide in enumerate(slides, 1):
                slide.screenshot(path=str(output / f"{name}-{i}.png"))
        else:
            size = page.evaluate("[document.documentElement.scrollWidth, document.documentElement.scrollHeight]")
            if size[0] > WIDTH_PX or size[1] > HEIGHT_PX:
                print(f"warning: {name}: content is {size[0]}x{size[1]}, larger than one {WIDTH_PX}x{HEIGHT_PX} page")
            page.screenshot(path=str(output / f"{name}.png"))
        page.pdf(path=str(output / f"{name}.pdf"), width=f"{WIDTH_PX}px", height=f"{HEIGHT_PX}px",
                 print_background=True)
        browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--tokens", type=Path)
    args = parser.parse_args()
    if args.results:
        collect_runs(args.results)
    if args.tokens:
        collect_tokens(args.tokens)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    for f in [*(HERE / "assets").iterdir(), *FONTS.iterdir()]:
        shutil.copy(f, output / f.name)
    runs = pd.read_csv(DATA / "runs.csv")
    tokens_vs_documents(runs, output / "tokens-vs-documents.png")
    transfer(runs, output / "transfer.png")
    disagreement(output / "disagreement.png")
    top, bottom = categories(output / "categories.png")
    segno.make(DATA_URL, error="m").save(output / "qr.svg", scale=4, border=1)
    for name in ("poster", "talk"):
        html = (HERE / f"{name}.html").read_text()
        html = html.replace("{top_words}", ", ".join(top)).replace("{bottom_words}", ", ".join(bottom))
        if re.search(r"\{\w+\}", html.split("</style>")[1]):
            raise ValueError(f"{name}.html has a placeholder build.py doesn't fill")
        page = output / ("index.html" if name == "poster" else f"{name}.html")
        page.write_text(html)
        render(page, output, name)
    # Social previews (og:image in each page): the poster, and the talk's title slide, scaled into the usual 1200x630
    # card with the pages' navy at the sides, since the 16:9 pages are a little narrower than it.
    from PIL import Image
    for source, preview in (("poster.png", "poster-preview.png"), ("talk-1.png", "talk-preview.png")):
        card = Image.new("RGB", (1200, 630), INK if source == "poster.png" else "#23243a")
        page = Image.open(output / source).convert("RGB").resize((1120, 630), Image.LANCZOS)
        card.paste(page, (40, 0))
        card.save(output / preview, optimize=True)
    print(f"wrote {output}/poster.pdf and talk.pdf; top words {top}, bottom words {bottom}")

if __name__ == "__main__":
    main()
