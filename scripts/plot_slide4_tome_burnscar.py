"""
scripts/plot_slide4_tome_burnscar.py — Clean ToMe-style 2-panel patch-merging visual on HLS scene 155.

Generates a 20x20 cropped (320x320 px, 16x16 px true ViT patches) comparison centered
on the burn scar in validation scene index=155:
  Left panel : Process All Patches (400 individual 1x1 patch tokens)
  Right panel: Merge Uniform Background (~4:1 contiguous cosine merging) + Process Burn Scar Individually
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from scripts.plot_presentation_visuals import denorm_false_color
from src.datasets.burn_scar import BurnScarDataset


def merge_background_contiguous(
    patch_feats: np.ndarray,
    is_scar: np.ndarray,
    max_size: int = 4,
) -> np.ndarray:
    """
    Greedily merge 4-connected background patches by feature cosine similarity
    up to `max_size` (matching 4:1 compression), absorbing any leftover size-1
    background orphan into its most similar adjacent background group (up to max_size+1)
    so every merged background block forms a clean contiguous polygon.
    """
    H, W, C = patch_feats.shape
    cluster_id = -np.ones((H, W), dtype=np.int32)

    # Assign unique IDs 0..N_scar-1 to burn-scar / boundary cells (never merged)
    scar_cells = np.argwhere(is_scar)
    for k, (r, c) in enumerate(scar_cells):
        cluster_id[r, c] = k

    # Assign initial unique IDs to background cells
    bg_start = len(scar_cells)
    bg_cells = np.argwhere(~is_scar)
    clusters = {}
    for idx, (r, c) in enumerate(bg_cells):
        cid = bg_start + idx
        cluster_id[r, c] = cid
        clusters[cid] = {
            "cells": [(int(r), int(c))],
            "sum_feat": patch_feats[r, c].astype(np.float64).copy(),
        }

    def merge_pass(cap: int, only_orphans: bool = False):
        while True:
            best_sim = -2.0
            best_pair = None
            for cid, info in clusters.items():
                sz = len(info["cells"])
                if sz >= cap:
                    continue
                if only_orphans and sz != 1:
                    continue
                f1 = info["sum_feat"] / sz
                n1 = np.linalg.norm(f1) + 1e-8
                # Inspect 4-neighbors of cells in cluster `cid`
                seen_nbrs = set()
                for r, c in info["cells"]:
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < H and 0 <= nc < W and not is_scar[nr, nc]:
                            ncid = int(cluster_id[nr, nc])
                            if ncid != cid and ncid not in seen_nbrs:
                                seen_nbrs.add(ncid)
                                nsz = len(clusters[ncid]["cells"])
                                if sz + nsz <= cap:
                                    f2 = clusters[ncid]["sum_feat"] / nsz
                                    sim = float(np.dot(f1, f2) / (n1 * (np.linalg.norm(f2) + 1e-8)))
                                    if sim > best_sim:
                                        best_sim = sim
                                        best_pair = (cid, ncid)
            if best_pair is None:
                break
            a, b = best_pair
            for r, c in clusters[b]["cells"]:
                cluster_id[r, c] = a
            clusters[a]["cells"].extend(clusters[b]["cells"])
            clusters[a]["sum_feat"] += clusters[b]["sum_feat"]
            del clusters[b]

    merge_pass(max_size, only_orphans=False)
    merge_pass(max_size + 2, only_orphans=True)
    return cluster_id


def render_tome_grid(
    ax: plt.Axes,
    patch_rgb: np.ndarray,
    cluster_id: np.ndarray,
    is_scar: np.ndarray,
    scar_border_color: str = "#ff3b30",
    bg_palette: tuple = ("#0077b6", "#00b4d8", "#2a9d8f", "#52b788", "#3a86ff", "#4ea8de"),
):
    """
    Fill each patch with its cluster's average color and draw borders strictly
    along cluster boundaries (zero internal lines inside merged groups).
    """
    H, W, _ = patch_rgb.shape
    filled = np.zeros((H, W, 3), dtype=np.float32)

    unique_ids = np.unique(cluster_id)
    for cid in unique_ids:
        mask = cluster_id == cid
        filled[mask] = patch_rgb[mask].mean(axis=0)

    # Upsample cleanly by 16x using nearest-neighbor so each patch is crisp
    scale = 16
    img_up = np.repeat(np.repeat(filled, scale, axis=0), scale, axis=1)
    ax.imshow(img_up, extent=(0, W, H, 0), interpolation="nearest")

    # Collect boundary segments per cluster color
    bg_segs = {col: [] for col in bg_palette}
    scar_segs = []

    def edge_color_for(cid_val: int, r: int, c: int):
        if is_scar[r, c]:
            return None  # handled in scar_segs on top
        return bg_palette[int(cid_val) % len(bg_palette)]

    # First collect all background borders
    for r in range(H):
        for c in range(W):
            cid = int(cluster_id[r, c])
            if is_scar[r, c]:
                continue
            col = edge_color_for(cid, r, c)
            # Top
            if r == 0 or cluster_id[r - 1, c] != cid:
                bg_segs[col].append([(c, r), (c + 1, r)])
            # Bottom
            if r == H - 1 or cluster_id[r + 1, c] != cid:
                bg_segs[col].append([(c, r + 1), (c + 1, r + 1)])
            # Left
            if c == 0 or cluster_id[r, c - 1] != cid:
                bg_segs[col].append([(c, r), (c, r + 1)])
            # Right
            if c == W - 1 or cluster_id[r, c + 1] != cid:
                bg_segs[col].append([(c + 1, r), (c + 1, r + 1)])

    for col, segs in bg_segs.items():
        if segs:
            ax.add_collection(LineCollection(segs, colors=col, linewidths=1.7, zorder=3))

    # Draw individual 1x1 scar patch borders cleanly on top
    for r in range(H):
        for c in range(W):
            if not is_scar[r, c]:
                continue
            cid = int(cluster_id[r, c])
            if r == 0 or cluster_id[r - 1, c] != cid:
                scar_segs.append([(c, r), (c + 1, r)])
            if r == H - 1 or cluster_id[r + 1, c] != cid:
                scar_segs.append([(c, r + 1), (c + 1, r + 1)])
            if c == 0 or cluster_id[r, c - 1] != cid:
                scar_segs.append([(c, r), (c, r + 1)])
            if c == W - 1 or cluster_id[r, c + 1] != cid:
                scar_segs.append([(c + 1, r), (c + 1, r + 1)])

    if scar_segs:
        ax.add_collection(LineCollection(scar_segs, colors=scar_border_color, linewidths=1.9, zorder=4))

    ax.set_xlim(-0.06, W + 0.06)
    ax.set_ylim(H + 0.06, -0.06)
    ax.axis("off")


def main():
    stats_path = ROOT / "data" / "processed" / "stats.json"
    ds = BurnScarDataset(
        raw_dir=str(ROOT / "data" / "raw" / "hls_burn_scars"),
        split="validation",
        stats_path=str(stats_path),
    )

    scene_idx = 155
    img_tensor, mask_tensor = ds[scene_idx]
    scene_rgb = denorm_false_color(img_tensor, stats_path)  # (512, 512, 3)
    mask_np = mask_tensor.numpy()                           # (512, 512)
    raw_feats = img_tensor.numpy().transpose(1, 2, 0)       # (512, 512, 6)

    # Patchify at true Prithvi 16x16 px patch size -> (32, 32)
    patch_rgb_32 = scene_rgb.reshape(32, 16, 32, 16, 3).mean(axis=(1, 3))
    patch_feat_32 = raw_feats.reshape(32, 16, 32, 16, 6).mean(axis=(1, 3))
    patch_scar_32 = (mask_np.reshape(32, 16, 32, 16) == 1).any(axis=(1, 3))

    # 20x20 crop framing the entire burn scar (bbox rows 6..25, cols 7..25)
    r0, c0, N = 6, 6, 20
    patch_rgb = patch_rgb_32[r0:r0 + N, c0:c0 + N]
    patch_feat = patch_feat_32[r0:r0 + N, c0:c0 + N]
    is_scar = patch_scar_32[r0:r0 + N, c0:c0 + N]

    # Panel 1: every patch is its own cluster (400 tokens)
    all_ids = np.arange(N * N, dtype=np.int32).reshape(N, N)
    n_scar = int(is_scar.sum())
    n_all = N * N

    # Panel 2: contiguous ~4:1 merge on uniform background, individual tokens on burn scar
    merged_ids = merge_background_contiguous(patch_feat, is_scar, max_size=4)
    n_total_merged = len(np.unique(merged_ids))
    n_bg_merged = n_total_merged - n_scar

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.2), dpi=300, gridspec_kw={"wspace": 0.10})
    fig.patch.set_facecolor("#ffffff")

    render_tome_grid(axes[0], patch_rgb, all_ids, is_scar)
    axes[0].set_title(
        f"1. Process All Patches\n{n_all} Tokens ({n_scar} Burn Scar + {n_all - n_scar} Background)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )

    render_tome_grid(axes[1], patch_rgb, merged_ids, is_scar)
    axes[1].set_title(
        f"2. Merge Background, Keep Scar Fine\n{n_total_merged} Tokens ({n_scar} 1×1 Scar + {n_bg_merged} Merged Bg)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )

    legend_handles = [
        mpatches.Patch(facecolor="none", edgecolor="#ff3b30", linewidth=2.0, label="Burn-Scar Patch (Kept 1×1 Individual Token)"),
        mpatches.Patch(facecolor="none", edgecolor="#0077b6", linewidth=2.0, label="Background Region (1×1 Left → Merged Shared Right)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        frameon=True,
        facecolor="#f8f9fa",
        edgecolor="#ced4da",
        fontsize=9.8,
        bbox_to_anchor=(0.5, 0.02),
    )

    fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.14, wspace=0.10)
    out_path = ROOT / "results" / "plots" / "slide4_tome_patch_merging.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved {out_path} ({n_all} -> {n_total_merged} tokens: {n_scar} scar + {n_bg_merged} bg)")


if __name__ == "__main__":
    main()
