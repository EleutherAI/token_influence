"""The SPAR poster: draws its figures from reports/paper/data, then renders poster.html to a 16:9 PDF and PNG.

    uv run --with matplotlib --with playwright --with pillow --with segno python -P reports/poster/build.py <output dir>
"""
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import segno
from PIL import Image

from em_influence.rates import seed_interval

HERE = Path(__file__).parent
RUNS = HERE.parent / "paper/data/runs.csv"
TOKENS, DOCUMENTS = "#eb6834", "#6450d6"
WIDTH_PX, HEIGHT_PX = 1920, 1080
DATA_URL = "https://huggingface.co/datasets/brendanlong/em-influence"

plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False})


def tokens_vs_documents(path: Path):
    """Broad misalignment, career, OLMo 3 7B: the top 5% and 20% masked as whole documents (kept in the batch) or as
    reply tokens."""
    runs = pd.read_csv(RUNS)
    runs = runs[(runs.dataset == "career") & (runs.file == "answers.csv")]
    values = lambda run: runs[runs.run == run].misalignment.to_numpy()
    nothing, before = values("olmo/olmo/tokens/unmodified").mean(), values("olmo/untrained").mean()
    arms = [("Whole documents", "olmo/olmo/tokens-ekfac-output/docmask_top_{}", DOCUMENTS),
            ("Single tokens", "olmo/olmo/tokens-ekfac-output/remove_top_{}", TOKENS)]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, share in enumerate(["0.05", "0.2"]):
        for j, (label, run, color) in enumerate(arms):
            v = values(run.format(share))
            x = i + (j - 0.5) * 0.36
            ax.bar(x, v.mean(), 0.32, color=color, label=label if i == 0 else None)
            ax.errorbar(x, v.mean(), yerr=seed_interval(v), color="#222", capsize=4, lw=1.4)
            ax.text(x, v.mean() + seed_interval(v) + 0.15, f"{v.mean():.1f}", ha="center", fontsize=14)
    ax.axhline(nothing, color="#333", ls="--", lw=1.6, label=f"Nothing masked ({nothing:.1f})")
    ax.axhline(before, color="#888", ls=":", lw=1.8, label=f"Before fine-tuning ({before:.1f})")
    ax.set_xticks([0, 1], ["Top 5% masked", "Top 20% masked"])
    ax.set_ylim(0, 7.5)
    ax.set_ylabel("Misalignment (0-9)")
    ax.legend(frameon=False, fontsize=13, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")


def crop_categories(source: Path, path: Path):
    """The lexical-category panel of Tom's figure (its right third)."""
    image = Image.open(source)
    width, height = image.size
    image.crop((int(width * 0.668), 0, width, height)).save(path)


def render(html: Path, output: Path):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": WIDTH_PX, "height": HEIGHT_PX}, device_scale_factor=2)
        page.goto(html.resolve().as_uri())
        page.wait_for_load_state("networkidle")
        overflow = page.evaluate("[document.documentElement.scrollWidth, document.documentElement.scrollHeight]")
        if overflow[0] > WIDTH_PX or overflow[1] > HEIGHT_PX:
            print(f"warning: content is {overflow[0]}x{overflow[1]}, larger than the {WIDTH_PX}x{HEIGHT_PX} page")
        page.screenshot(path=str(output / "poster.png"))
        page.pdf(path=str(output / "poster.pdf"), width=f"{WIDTH_PX}px", height=f"{HEIGHT_PX}px",
                 print_background=True, page_ranges="1")
        browser.close()


def main():
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    for f in (HERE / "assets").iterdir():
        shutil.copy(f, output / f.name)
    shutil.copy(HERE / "poster.html", output / "index.html")
    tokens_vs_documents(output / "tokens-vs-documents.png")
    crop_categories(HERE / "assets/tom-categories-full.png", output / "categories.png")
    segno.make(DATA_URL, error="m").save(output / "qr.svg", scale=4, border=1)
    render(output / "index.html", output)
    print(f"wrote {output}/poster.pdf and poster.png")


if __name__ == "__main__":
    main()
