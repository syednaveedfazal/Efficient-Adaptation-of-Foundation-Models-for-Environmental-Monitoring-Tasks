"""
Phase 4 figures from results/exp1_sata/diagnostics_{burn,sacrop}.npz and .json (written by diagnostics.py).

    python scripts/exp1_sata/plot_diagnostics.py

merge_maps_<dataset>.png   8 test tiles: image, ground truth, Moran's I map, merged tokens in both modes
morans_background.png      do uniform background tokens score high, and are edge tokens spared?
"""

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.append(str(Path(__file__).resolve().parent))
from plot_style import (AXIS, BLUE, BLUE_LIGHT, DATASETS, GREY_LIGHT, INK, INK2, ORANGE, headline, plt, save)  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/exp1_sata"
RAMP = LinearSegmentedColormap.from_list("blues", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
CLASSES = {
    "burn": (["Not burned", "Burned"], [GREY_LIGHT, "#f47230"]),
    "sacrop": (["Background + rare crops", "Wheat", "Small grain grazing", "Lucerne / medics", "Planted pastures"],
               [GREY_LIGHT, "#257de0", "#f47230", "#00b894", "#6a4ce2"]),
}


def edges(ax, mask):
    """Class borders of the ground truth as thin dark lines, at pixel resolution."""
    H, W = mask.shape
    segs = []
    for r, c in zip(*np.nonzero(mask[:, 1:] != mask[:, :-1])):
        segs.append(((c + 1, r), (c + 1, r + 1)))
    for r, c in zip(*np.nonzero(mask[1:] != mask[:-1])):
        segs.append(((c, r + 1), (c + 1, r + 1)))
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(segs, colors=INK, linewidths=0.55))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)


def merge_maps(ds):
    z = np.load(OUT / f"diagnostics_{ds}.npz")
    rep = json.load(open(OUT / f"diagnostics_{ds}.json"))
    names, colours = CLASSES[ds]
    tiles, rgb, masks = z["tiles"], z["tile_rgb"], z["tile_masks"]
    size, grid = masks.shape[-1], int(rep["tokens_per_image"] ** 0.5)
    ext = (0, size, size, 0)
    share = {m: rep["variants"][m]["boundary"]["share_merged"] for m in ("token_moran", "token_random", "window_moran", "window_random")}
    cols = ["Image (false colour)", "Ground truth", "Moran's I score",
            f"Token mode\n{share['token_moran']:.0%} of border tokens\nmerged (random {share['token_random']:.0%})",
            f"Window mode\n{share['window_moran']:.0%} of border tokens\nmerged (random {share['window_random']:.0%})"]
    fig, axes = plt.subplots(len(tiles), 5, figsize=(10.6, 2.12 * len(tiles)))
    im = None
    for i, t in enumerate(tiles):
        s = z["score_moran"][t].reshape(grid, grid).astype(float)
        panels = [("rgb", rgb[i]), ("gt", masks[i]), ("score", s),
                  ("merge", z["merged_token_moran"][t].reshape(grid, grid)), ("merge", z["merged_window_moran"][t].reshape(grid, grid))]
        for j, (kind, a) in enumerate(panels):
            ax = axes[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color(AXIS); sp.set_linewidth(0.6)
            if kind == "rgb":
                ax.imshow(a, extent=ext)
            elif kind == "gt":
                ax.imshow(a, extent=ext, cmap=ListedColormap(colours), vmin=-0.5, vmax=len(colours) - 0.5, interpolation="nearest")
            elif kind == "score":
                im = ax.imshow(a, extent=ext, cmap=RAMP, vmin=-2.5, vmax=1.5, interpolation="nearest")
            else:
                ax.imshow(a, extent=ext, cmap=ListedColormap(["#ffffff", "#84b9f3"]), vmin=0, vmax=1, interpolation="nearest")
            if kind != "rgb":
                edges(ax, masks[i])
            if i == 0:
                ax.set_title(cols[j], fontsize=8.8, fontweight="bold", loc="left", pad=6)
        axes[i, 0].set_ylabel(f"Test tile {t}", fontsize=8, color=INK2)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.937, bottom=0.045, wspace=0.04, hspace=0.05)
    n = rep["tokens_per_image"]
    headline(fig, f"What gets merged at block 8 — {DATASETS[ds]}",
             "Dark blue: uniform neighbourhood, merged first. Black lines: true class borders, where tokens should stay white (kept). "
             f"{round(0.4375 * n)} of {n:,} tokens remain.")
    handles = [Patch(facecolor=c, edgecolor=AXIS, linewidth=0.6, label=n) for n, c in zip(names, colours)]
    handles += [Patch(facecolor="#84b9f3", edgecolor=AXIS, linewidth=0.6, label="Merged token"),
                Patch(facecolor="#ffffff", edgecolor=AXIS, linewidth=0.6, label="Kept token"),
                Line2D([], [], color=INK, lw=0.9, label="True class border")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.025, 0.004), ncol=len(handles) if ds == "burn" else 4,
               fontsize=8, handlelength=1.2, columnspacing=1.4)
    cax = fig.add_axes([0.74, 0.024, 0.22, 0.006])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-2, -1, 0, 1])
    cb.outline.set_visible(False)
    cb.ax.set_xlabel("Moran's I score (per image: mean 0, std 1)", fontsize=7.5)
    save(fig, OUT / "figures" / f"merge_maps_{ds}.png", dpi=150)


def background():
    reps = {ds: json.load(open(OUT / f"diagnostics_{ds}.json")) for ds in DATASETS}
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.6), gridspec_kw={"width_ratios": [1.05, 1.15, 0.95]})
    label = {"target": {"burn": "Inside burns", "sacrop": "Inside crop fields"}, "background": "Uniform background", "boundary": "Class borders"}
    for r, (ds, rep) in enumerate(reps.items()):
        v = rep["variants"]
        # 1: score of each token group: median and middle half
        ax = axes[r, 0]
        for k, g in enumerate(("target", "background", "boundary")):
            q = v["token_moran"][g]["score_quartiles"]
            ax.plot([q[0], q[2]], [k, k], color=BLUE_LIGHT, lw=9, solid_capstyle="butt", zorder=2)
            ax.plot(q[1], k, "o", color=BLUE, ms=8, mec="white", mew=1.5, zorder=3)
            ax.annotate(f"{q[1]:+.2f}", (q[1], k), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, color=INK)
        ax.set_yticks(range(3), [label["target"][ds], label["background"], label["boundary"]], color=INK, fontsize=9)
        ax.set_ylim(-0.6, 2.6)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_xlim(-1.6, 1.6)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{DATASETS[ds]}\nScore by true content of the token")
        ax.set_xlabel("Moran's I score (dot: median, bar: middle 50%)\n← kept                                            merged →")
        # 2: background by closeness to the image mean
        ax = axes[r, 1]
        x = np.arange(1, 11)
        curves = [("token_moran", BLUE, 2.4, "Moran's I, as used"), ("token_geary", "#9a9a9a", 1.6, "Geary's C"),
                  ("token_moran_centered", INK2, 1.6, "Moran's I, features centred")]
        for name, col, lw, lab in curves:
            y = 100 * np.array(v[name]["background_by_distance"]["share_merged"])
            ax.plot(x, y, color=col, lw=lw, marker="o", ms=5 if name == "token_moran" else 3.5, mec="white", mew=0.8,
                    zorder=4 if name == "token_moran" else 3, label=lab)
        rnd = 100 * v["token_random"]["share_merged_all"]
        ax.axhline(rnd, color=INK2, lw=1.2, dashes=(5, 3), zorder=2, label=f"Random choice: {rnd:.0f}%")
        ax.set_ylim(0, 100)
        ax.set_xticks(x)
        ax.grid(axis="y")
        ax.set_title("\nIs uniform background merged?")
        ax.set_ylabel("Background tokens merged (%)")
        ax.set_xlabel("Background tokens in ten equal groups:\n1 = most like the image's mean token, 10 = least")
        ax.legend(loc="lower left", fontsize=8)
        # 3: share of border tokens merged, Moran vs random
        ax = axes[r, 2]
        pos = {"token": 1.0, "window": 0.0}
        for mode, y0 in pos.items():
            for dy, name, col in ((0.18, "moran", BLUE), (-0.18, "random", ORANGE)):
                val = 100 * v[f"{mode}_{name}"]["boundary"]["share_merged"]
                ax.barh(y0 + dy, val, height=0.3, color=col, zorder=3)
                ax.text(val + 1.5, y0 + dy, f"{val:.0f}%", va="center", fontsize=8.5, color=INK)
        ax.set_yticks([1.0, 0.0], ["Token mode", "Window mode"], color=INK, fontsize=9)
        ax.set_xlim(0, 100)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.set_title("\nBorder tokens merged: lower is better")
        ax.set_xlabel("Share of tokens on a class border that are merged (%)")
        ax.legend(handles=[Patch(color=BLUE, label="Moran's I"), Patch(color=ORANGE, label="Random")], loc="lower right",
                  bbox_to_anchor=(1.02, 0.36), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.925), h_pad=2.2, w_pad=2.0)
    headline(fig, "Does Moran's I pick the right tokens?",
             "Test tiles at block 8, keep ratio 0.4375. Uniform background near the image mean is merged most, so it is not wrongly kept; "
             "border tokens are merged less often than by chance.")
    save(fig, OUT / "figures" / "morans_background.png")


if __name__ == "__main__":
    background()
    for ds in DATASETS:
        merge_maps(ds)
