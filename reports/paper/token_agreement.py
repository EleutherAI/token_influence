"""Rank correlation of output-token scores between models, two panels on one colour scale: the midterm's models (their
own scores, carried onto Qwen2.5-3B's tokens; data/token_agreement_families.csv, from ~/em_rerun/famtok/pairs.csv) and
the nine DataDecide 1B models (their own queries; reports/datadecide/data/agreement.csv).

    uv run --with matplotlib python reports/paper/token_agreement.py <output.png>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.append(str(HERE.parent))
import figure_style as style  # noqa: E402

style.paper()
FAMILIES = {"olmo": "OLMo-3-7B", "qwen2.5-3b": "Qwen2.5-3B", "qwen2.5-3b-seed1": "Qwen2.5-3B (seed 1)",
            "qwen2.5-7b": "Qwen2.5-7B", "qwen2.5-14b": "Qwen2.5-14B", "qwen2.5-32b": "Qwen2.5-32B",
            "llama3.1-8b": "Llama-3.1-8B", "gemma4-12b": "Gemma-4-12B"}
DATADECIDE = {"dd_dolma17_s0": "Dolma 1.7, seed 0", "dd_dolma17_s2": "Dolma 1.7, seed 2",
              "dd_dolma17_s3": "Dolma 1.7, seed 3", "dd_dclm_s0": "DCLM, seed 0", "dd_dclm_s2": "DCLM, seed 2",
              "dd_dclm_s3": "DCLM, seed 3", "dd_c4_s0": "C4, seed 0", "dd_falcon_s0": "Falcon, seed 0",
              "dd_fineweb_edu_s0": "FineWeb-Edu, seed 0"}


def matrix(pairs: pd.DataFrame, names: dict) -> pd.DataFrame:
    m = pd.DataFrame(np.nan, list(names), list(names))
    for r in pairs.itertuples():
        m.loc[r.a, r.b] = m.loc[r.b, r.a] = r.spearman
    return m.iloc[1:, :-1]


def panel(ax, m: pd.DataFrame, names: dict, title: str):
    data = np.ma.masked_array(m.to_numpy(), np.triu(np.ones(m.shape, bool), 1))
    # A correlation has no direction toward or away from misalignment, so the scale is grey.
    im = ax.imshow(data, cmap=style.SEQUENTIAL, vmin=0, vmax=1)
    for i in range(len(m)):
        for j in range(i + 1):
            v = m.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.6 else style.INK)
    ax.set_xticks(range(len(m.columns)), [names[k] for k in m.columns], rotation=40, ha="right",
                  rotation_mode="anchor")
    ax.set_yticks(range(len(m.index)), [names[k] for k in m.index])
    ax.spines[:].set_visible(False)
    ax.set_title(title)
    return im


def main():
    families = pd.read_csv(HERE / "data" / "token_agreement_families.csv")
    dd = pd.read_csv(HERE.parent / "datadecide" / "data" / "agreement.csv")
    dd = dd[(dd["query"] == "own") & (dd.level == "labels")]
    fig, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH, 3.1), layout="constrained",
                             gridspec_kw={"width_ratios": [7, 8]})
    panel(axes[0], matrix(families, FAMILIES), FAMILIES, "Models of different families and sizes")
    im = panel(axes[1], matrix(dd, DATADECIDE), DATADECIDE, "DataDecide 1B models (same recipe and tokenizer)")
    bar = fig.colorbar(im, ax=axes, shrink=0.6, aspect=18, pad=0.02, label="Spearman correlation of token scores")
    bar.outline.set_visible(False)
    fig.savefig(sys.argv[1])


if __name__ == "__main__":
    main()
