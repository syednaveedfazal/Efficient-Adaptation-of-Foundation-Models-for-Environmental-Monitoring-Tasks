"""Shared look of the Experiment 1 figures: colours, labels and small drawing helpers (matplotlib, light surface).

Colour follows the model and never changes between figures: grey = unmerged reference, blue = SATA-Merge,
orange = random control, aqua = SATA-Merge without the adapter. Blue, orange and aqua pass the colour-blind
checks for any pair; orange and aqua are light, so every chart also names its series in text.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_LIGHT, GREY_LIGHT = "#b6d5f8", "#efefef"
SERIES = {  # key -> (colour, marker, label)
    "ref": (INK2, "D", "24L LoRA r8 (no merging)"),
    "main": (BLUE, "o", "SATA-Merge"),
    "random": (ORANGE, "s", "Random control"),
    "noadapter": (AQUA, "^", "SATA-Merge, no adapter"),
}
DATASETS = {"burn": "HLS Burn Scars", "sacrop": "SA-crop-type"}
SCORE_NAME = {"burn": "Burn IoU", "sacrop": "mIoU (5 classes)"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    "legend.fontsize": 8.5, "legend.labelcolor": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})


def headline(fig, title, subtitle, x=0.01, y=0.995, gap=0.022):
    """Left-aligned figure title in ink and a one-line explanation below it."""
    fig.text(x, y, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    fig.text(x, y - gap * 12 / fig.get_figheight(), subtitle, ha="left", va="top", fontsize=9, color=INK2)


def save(fig, path, dpi=170):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", path)
