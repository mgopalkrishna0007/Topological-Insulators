"""Shared matplotlib style for all figures (static PDF/PNG for the report).

Colour roles (validated with the dataviz palette checker, light surface):

* E1 / Gamma6 character : blue  #2a78d6   (as in the paper)
* H1 / Gamma8 character : red   #e34948   (as in the paper)
* Gamma7                : dark gray
* method comparisons    : blue, orange, aqua, violet (fixed order) + line style
* paper (digitised)     : black markers
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE = "#2a78d6"
RED = "#e34948"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
VIOLET = "#6250d6"
GRAY = "#52514e"
LIGHTGRAY = "#b8b7b2"
INK = "#0b0b0b"
SERIES = [BLUE, ORANGE, AQUA, VIOLET]

#: blue (E1) -> purple (mixed) -> red (H1), the paper's character colouring
CHAR_CMAP = LinearSegmentedColormap.from_list("e1h1", [BLUE, "#8a4fb0", RED])

#: output folders: <project>/results/figures and <project>/results/data
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(ROOT, "results", "figures")
DATADIR = os.path.join(ROOT, "results", "data")


def setup():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.edgecolor": GRAY,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "axes.grid": False,
        "savefig.dpi": 200,
        "figure.dpi": 110,
        "savefig.bbox": "tight",
    })
    os.makedirs(FIGDIR, exist_ok=True)
    os.makedirs(DATADIR, exist_ok=True)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"))
    plt.close(fig)
    print(f"saved results/figures/{name}.pdf/.png")


def panel_label(ax, s, x=-0.14, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11, fontweight="bold",
            va="bottom", ha="left", color=INK)
