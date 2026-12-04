"""Shared matplotlib style for all reproduction figures."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Categorical slots (validated: CVD dE >= 9.2, normal-vision dE >= 24 all-pairs).
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
BULK = "#b8b6b0"      # recessive grey for bulk continua
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e2dc"

# Paper-consistent identity: Gamma12 = +1 -> warm (paper: red), -1 -> blue.
C_PLUS = ORANGE
C_MINUS = BLUE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(ROOT, "results", "figures")
DATADIR = os.path.join(ROOT, "results", "data")


def setup():
    os.makedirs(FIGDIR, exist_ok=True)
    os.makedirs(DATADIR, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "figure.dpi": 150,
    })


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"))
    plt.close(fig)


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def save_json(data, name):
    with open(os.path.join(DATADIR, f"{name}.json"), "w") as f:
        json.dump(_to_jsonable(data), f, indent=2)


def load_json(name):
    with open(os.path.join(DATADIR, f"{name}.json")) as f:
        return json.load(f)


def panel_label(ax, s, x=-0.14, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left", color=INK)
