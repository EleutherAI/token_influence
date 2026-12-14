# SPAR poster and lightning talk

The poster (`poster.html`, one page) and the talk (`talk.html`, one page per `section.slide`), both 1920×1080 (16:9),
rendered to PDF and PNG with headless Chrome. They share the figures.

```
uv run --with matplotlib --with playwright --with segno python -P reports/poster/build.py <output dir>
```

(The first time, `uv run --with playwright playwright install chromium`.) It writes `poster.pdf`, `poster.png`, `talk.pdf`, `talk-<n>.png` and the
pages with their figures to the output directory, and warns if any box's text runs past its edge.

- **Text and layout:** `poster.html` and `talk.html`. `{top_words}` and `{bottom_words}` are filled in from the data.
- **Charts:** drawn by `build.py` from `data/` (Findings 1, 2 and 4) and `../datadecide/data/runs.csv` (Finding 3).
- **Type and colour:** Inter, Source Serif 4 and JetBrains Mono, from `../fonts/` (OFL, copied next to the pages by the build). Orange means toward misalignment (the top of a ranking), blue toward alignment (the bottom); tokens are solid and documents hatched; neutral greys where a series has no direction.
- **Method diagram:** `assets/method.png`, the `poster_method` figure in `../paper/diagrams/figures.js`; rebuild it with
  `uv run --with playwright python reports/paper/diagrams/build.py poster_method` (needs npm) and copy
  `reports/paper/diagrams/build/poster_method.png` here.
- **Refreshing `data/`:** `--results` takes the Hugging Face dataset's `results/` folder (or any results root) and
  `--tokens` the table from `lab/share_token_scores.py --target olmo3-7b`. Finding 4 follows Tom Carlson's lexical
  categories (his word list, `data/lexcat_words.csv`, with all but three categories merged into Other), counting words seen at least 50 times.

**Published copies** (republish after changes): the poster at https://em-tokens-poster-3434979a.surge.sh (its built
page, figures, `poster.pdf` and `poster-preview.png`) and the talk at https://em-tokens-talk-d4138973.surge.sh (`talk.html` as its index,
its figures, `talk.pdf` and `talk-preview.png`), each with `npx surge <dir> <domain>` from a directory holding only those files. The pages' social-preview tags (`og:image`) point at those domains' preview images.
