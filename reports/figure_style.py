"""The look shared by the poster's charts and the paper's figures: palette, fonts, matplotlib settings and the styles
of the marks that recur across figures. A script in a directory under reports/ imports it with

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    import figure_style as style

and calls style.poster() or style.paper() before drawing.

Colour appears only where it means something: orange for tokens and for what pushes toward misalignment, blue for
what pushes toward alignment, plum for documents. Everything else is ink or grey. Across figures, tokens are circles
and documents diamonds; the top of a ranking is a filled mark and the bottom a hollow or hatched one; random arms and
arms with nothing masked are grey.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

TOKENS, TOKENS_LIGHT, ALIGN, DOCUMENTS = "#eb6834", "#f4a582", "#2a78d6", "#863d9b"
INK, MUTED, LIGHT, PALE, GRID = "#15171c", "#6b707b", "#a3a7b0", "#d3d5da", "#e3e3df"
# Series with no direction, such as two masks that push two models opposite ways.
NEUTRAL = "#737884"
LEVEL = {"tokens": TOKENS, "documents": DOCUMENTS}
# A random arm of each level.
RANDOM = {"tokens": LIGHT, "documents": PALE}
# A quantity with no direction (a correlation, a count), from white to ink.
SEQUENTIAL = LinearSegmentedColormap.from_list("ink", ["#ffffff", PALE, NEUTRAL, INK])

FONTS = Path(__file__).parent / "fonts"
# ICML's text and column widths in inches. Paper figures are drawn at the size they print, so their text sizes are
# the printed ones, and laid out at the resolution they are saved at (text measures differently at another).
TEXT_WIDTH, COLUMN_WIDTH = 6.75, 3.25

BASE = {"font.family": "Inter", "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True,
        "grid.color": GRID, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False}
POSTER = {**BASE, "font.size": 18, "axes.titlesize": 18, "legend.fontsize": 16, "xtick.labelsize": 17,
          "ytick.labelsize": 16, "axes.linewidth": 1.3, "grid.linewidth": 1.2, "hatch.linewidth": 1.6}
PAPER = {**BASE, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.8, "grid.linewidth": 0.6,
         "hatch.linewidth": 0.8, "axes.titlepad": 4, "legend.handlelength": 1.8, "legend.columnspacing": 1.4,
         "figure.dpi": 300, "savefig.dpi": 300, "savefig.facecolor": "white"}

# Reference lines, bands and error bars in the paper's figures.
NOTHING_LINE = dict(color=INK, lw=1.1)
NOTHING_BAND = dict(color=PALE, lw=0)
BEFORE_LINE = dict(color=MUTED, lw=1.0, ls=(0, (1, 1.8)))
ERROR = dict(color=INK, lw=0.8)
# A bar with nothing masked.
OUTLINE = dict(color="white", edgecolor=MUTED, linewidth=0.8)


def register_fonts():
    font_manager.fontManager.addfont(str(FONTS / "Inter.ttf"))


def poster():
    register_fonts()
    plt.rcParams.update(POSTER)


def paper():
    register_fonts()
    plt.rcParams.update(PAPER)


def solid(color: str) -> dict:
    """A bar for the top of a ranking."""
    return dict(color=color, edgecolor=color, linewidth=0.8)


def hatched(color: str) -> dict:
    """A bar for the bottom of a ranking, or the reverse of a solid bar's mask."""
    return dict(color="white", edgecolor=color, linewidth=0.8, hatch="//////")


def dot(level: str, side: str, size: float = 26) -> dict:
    """Scatter keywords for a point of a dot plot: `level` is tokens or documents, `side` is top, bottom or random."""
    color = LEVEL[level]
    face, edge = {"top": (color, color), "bottom": ("white", color), "random": (RANDOM["tokens"], MUTED)}[side]
    return dict(marker="o" if level == "tokens" else "D", s=size * (1 if level == "tokens" else 0.72), facecolor=face,
                edgecolor=edge, linewidth=0.6 if side == "random" else 1.2, zorder=3)
