"""The look shared by the poster's charts and the paper's figures: palette, fonts, matplotlib settings and the styles
of the marks that recur across figures. A script in a directory under reports/ imports it with

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    import figure_style as style

and calls style.poster() or style.paper() before drawing.

Colour means direction, as in the method diagram: orange for the top of a ranking (what pushes toward misalignment),
blue for the bottom (what pushes toward alignment). Random arms and arms with nothing masked are grey; everything else
is ink. Fill says what was masked: tokens are solid bars and filled circles, documents hatched bars and hollow
diamonds.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

MISALIGN, MISALIGN_LIGHT, ALIGN = "#eb6834", "#f4a582", "#2a78d6"
INK, MUTED, LIGHT, PALE, GRID = "#15171c", "#6b707b", "#a3a7b0", "#d3d5da", "#e3e3df"
# Series with no direction, such as two masks that push two models opposite ways.
NEUTRAL = "#737884"
SIDE = {"top": MISALIGN, "bottom": ALIGN, "random": LIGHT}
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
    return dict(color=color, edgecolor=color, linewidth=0.8)


def tint(color: str, share: float = 0.35) -> str:
    """`color` mixed with white, keeping `share` of the colour."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(255 + (c - 255) * share):02x}" for c in (r, g, b))


def hatched(color: str) -> dict:
    """A hatched bar on a tint of its colour, so it carries about as much weight as a solid one."""
    return dict(color=tint(color), edgecolor=color, linewidth=0.8, hatch="//////")


def bar(level: str, side: str) -> dict:
    """Bar keywords for a mask: `level` is tokens or documents, `side` is top, bottom or random."""
    return (solid if level == "tokens" else hatched)(SIDE[side])


def dot(level: str, side: str, size: float = 26) -> dict:
    """Scatter keywords for a point of a dot plot: `level` is tokens or documents, `side` is top, bottom or random."""
    color = SIDE[side]
    if level == "tokens":
        return dict(marker="o", s=size, facecolor=color, edgecolor=MUTED if side == "random" else color,
                    linewidth=0.6 if side == "random" else 1.2, zorder=3)
    return dict(marker="D", s=size * 0.72, facecolor="white", edgecolor=MUTED if side == "random" else color,
                linewidth=1.2, zorder=3)
