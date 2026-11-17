"""
scripts/plot_slide7_visuals.py — Generate Option 1 (4-Variant Conceptual Schematic)
and Option 2 (Real Moran's I vs. Random Control Token Selection Mask on HLS Scene 155)
for the Slide 7 "Ablations & Compression Baselines" slide.

Outputs:
  - results/plots/slide7_ablations_baselines_schematic.png  (Option 1)
  - results/plots/slide7_morans_vs_random_setup.png         (Option 2)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from scripts.plot_presentation_visuals import (
    capture_block8_morans_and_split,
    denorm_false_color,
    load_model_from_ckpt,
)
from src.datasets.burn_scar import BurnScarDataset
from src.models.sata_topolora import PrithviFCNSataTopoLoRASegmentor


# Color palette aligned with the Universität Bonn / presentation theme
NAVY = "#0b5394"
DARK_NAVY = "#1d3557"
STEEL = "#4a7ebb"
LIGHT_BLUE = "#d6e6f5"
TEAL = "#1f8a70"
LIGHT_TEAL = "#d8f3dc"
CORAL = "#c92a2a"
LIGHT_CORAL = "#fde8e8"
SLATE_BG = "#f8fafc"
BORDER_GRAY = "#cbd5e1"
TEXT_DARK = "#1e293b"
TEXT_MUTED = "#475569"


def _draw_card(ax: plt.Axes, title: str, subtitle: str, accent: str):
    """Draw a clean minimalist card header and light border."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    card = FancyBboxPatch(
        (0.25, 0.25),
        9.5,
        9.5,
        boxstyle="round,pad=0.15,rounding_size=0.4",
        facecolor=SLATE_BG,
        edgecolor=BORDER_GRAY,
        linewidth=1.2,
        zorder=1,
    )
    ax.add_patch(card)

    # Top accent bar
    header = FancyBboxPatch(
        (0.25, 8.35),
        9.5,
        1.4,
        boxstyle="round,pad=0.15,rounding_size=0.35",
        facecolor=accent,
        edgecolor=accent,
        linewidth=1.0,
        zorder=2,
    )
    ax.add_patch(header)
    ax.text(
        5.0,
        9.05,
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#ffffff",
        zorder=3,
    )
    ax.text(
        5.0,
        0.95,
        subtitle,
        ha="center",
        va="center",
        fontsize=9.0,
        fontstyle="italic",
        color=TEXT_MUTED,
        zorder=3,
    )


def _draw_4x4_grid(
    ax: plt.Axes,
    cx: float,
    cy: float,
    cell: float,
    gap: float,
    scar_cells: set,
    merged_groups: list,
    random_merged_cells: set = None,
):
    """Draw a crisp 4x4 grid schematic with either merged bars or random merged marks."""
    total = 4 * cell + 3 * gap
    x0 = cx - total / 2.0
    y0 = cy - total / 2.0

    # Track cells covered by merged multi-cell rectangles
    covered = set()
    for group in merged_groups:
        rs = [r for r, _ in group]
        cs = [c for _, c in group]
        r_min, r_max = min(rs), max(rs)
        c_min, c_max = min(cs), max(cs)
        gx = x0 + c_min * (cell + gap)
        gy = y0 + (3 - r_max) * (cell + gap)
        gw = (c_max - c_min + 1) * cell + (c_max - c_min) * gap
        gh = (r_max - r_min + 1) * cell + (r_max - r_min) * gap
        rect = FancyBboxPatch(
            (gx, gy),
            gw,
            gh,
            boxstyle="round,pad=0.0,rounding_size=0.12",
            facecolor=LIGHT_BLUE,
            edgecolor=STEEL,
            linewidth=1.3,
            zorder=4,
        )
        ax.add_patch(rect)
        for rc in group:
            covered.add(rc)

    for r in range(4):
        for c in range(4):
            if (r, c) in covered:
                continue
            gx = x0 + c * (cell + gap)
            gy = y0 + (3 - r) * (cell + gap)
            is_scar = (r, c) in scar_cells
            is_rand_m = random_merged_cells is not None and (r, c) in random_merged_cells

            if is_rand_m:
                fc = "#e2e8f0"
                ec = "#64748b"
                ls = "--"
            elif is_scar:
                fc = NAVY
                ec = DARK_NAVY
                ls = "-"
            else:
                fc = LIGHT_BLUE
                ec = STEEL
                ls = "-"

            sq = FancyBboxPatch(
                (gx, gy),
                cell,
                cell,
                boxstyle="round,pad=0.0,rounding_size=0.10",
                facecolor=fc,
                edgecolor=ec,
                linestyle=ls,
                linewidth=1.2,
                zorder=4,
            )
            ax.add_patch(sq)
            if is_rand_m:
                ax.text(
                    gx + cell / 2.0,
                    gy + cell / 2.0,
                    "M",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    fontweight="bold",
                    color="#475569",
                    zorder=5,
                )


def _draw_block_stack(ax: plt.Axes, x: float, y_bottom: float, w: float, n_bars: int, bar_h: float, color: str, edge: str):
    """Draw a neat vertical stack of transformer block bars."""
    gap = 0.09
    for i in range(n_bars):
        yb = y_bottom + i * (bar_h + gap)
        rect = mpatches.Rectangle(
            (x, yb),
            w,
            bar_h,
            facecolor=color,
            edgecolor=edge,
            linewidth=0.75,
            zorder=4,
        )
        ax.add_patch(rect)


def generate_option1(out_path: Path):
    """Generate clean 2x2 conceptual comparison schematic (Option 1)."""
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2), dpi=300, gridspec_kw={"wspace": 0.08, "hspace": 0.10})
    fig.patch.set_facecolor("#ffffff")

    scar_cells = {(1, 1), (1, 2), (2, 1), (2, 2), (2, 3)}

    # ── Panel 1: Guided Grouping (Moran's I) ───────────────────────────────
    ax = axes[0, 0]
    _draw_card(ax, "1. Guided Grouping (Moran's I)", "Uniform bg merged; scar boundaries kept 1×1", NAVY)
    # Merge adjacent uniform background strips cleanly into bars
    guided_groups = [
        [(0, 0), (0, 1), (0, 2), (0, 3)],
        [(1, 0), (2, 0), (3, 0)],
        [(3, 1), (3, 2), (3, 3)],
    ]
    _draw_4x4_grid(ax, cx=5.0, cy=5.15, cell=1.18, gap=0.14, scar_cells=scar_cells, merged_groups=guided_groups)
    ax.text(5.0, 1.85, "Edges = 1×1   |   Background = Grouped", ha="center", va="center", fontsize=8.8, fontweight="bold", color=DARK_NAVY)

    # ── Panel 2: Random Control ────────────────────────────────────────────
    ax = axes[0, 1]
    _draw_card(ax, "2. Random Merging Control", "Same token budget, merged across scar too", "#475569")
    # Pick random cells (both scar and bg) marked as merged ('M')
    random_merged = {(0, 1), (0, 3), (1, 1), (1, 3), (2, 0), (2, 2), (3, 0), (3, 2)}
    _draw_4x4_grid(
        ax, cx=5.0, cy=5.15, cell=1.18, gap=0.14, scar_cells=scar_cells, merged_groups=[], random_merged_cells=random_merged
    )
    ax.text(5.0, 1.85, "M = Randomly merged (ignores edges)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#475569")

    # ── Panel 3: Weight-Folded LoRA ────────────────────────────────────────
    ax = axes[1, 0]
    _draw_card(ax, "3. Weight-Folded LoRA (Static)", "Fold ΔW into base W → zero runtime branch", TEAL)
    # Left side: Base 24L stack + LoRA side branch
    _draw_block_stack(ax, x=1.35, y_bottom=2.55, w=1.6, n_bars=12, bar_h=0.28, color=LIGHT_BLUE, edge=NAVY)
    ax.text(2.15, 7.25, "24L Base (W)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=DARK_NAVY)
    lora_box = FancyBboxPatch(
        (3.35, 3.8),
        1.1,
        2.0,
        boxstyle="round,pad=0.1,rounding_size=0.25",
        facecolor="#fff3bf",
        edgecolor="#d97706",
        linewidth=1.3,
        zorder=4,
    )
    ax.add_patch(lora_box)
    ax.text(3.9, 4.8, "+ LoRA\n(ΔW)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#92400e", zorder=5)

    # Arrow -> Folded 24L
    arr = FancyArrowPatch((4.75, 4.8), (6.35, 4.8), arrowstyle="->,head_width=5,head_length=6", linewidth=2.0, color=TEAL, zorder=5)
    ax.add_patch(arr)
    ax.text(5.55, 5.45, "Fold", ha="center", va="center", fontsize=8.8, fontweight="bold", color=TEAL)

    _draw_block_stack(ax, x=6.75, y_bottom=2.55, w=1.7, n_bars=12, bar_h=0.28, color=LIGHT_TEAL, edge=TEAL)
    ax.text(7.6, 7.25, "Merged 24L", ha="center", va="center", fontsize=8.8, fontweight="bold", color=TEAL)
    ax.text(7.6, 2.05, "W' = W + ΔW", ha="center", va="center", fontsize=8.8, fontweight="bold", color=TEXT_DARK)

    # ── Panel 4: Depth Distillation (24L -> 12L) ───────────────────────────
    ax = axes[1, 1]
    _draw_card(ax, "4. Depth Distillation (24L → 12L)", "Distill logits & features into half-depth student", DARK_NAVY)
    # Left: Tall 24L Teacher
    _draw_block_stack(ax, x=1.55, y_bottom=2.35, w=1.8, n_bars=12, bar_h=0.31, color=LIGHT_BLUE, edge=NAVY)
    ax.text(2.45, 7.45, "24L Teacher", ha="center", va="center", fontsize=9.0, fontweight="bold", color=DARK_NAVY)
    ax.text(2.45, 1.95, "(Frozen)", ha="center", va="center", fontsize=8.2, color=TEXT_MUTED)

    # Distillation arrow
    arr2 = FancyArrowPatch((3.65, 3.60), (6.15, 3.60), arrowstyle="->,head_width=5,head_length=6", linewidth=2.0, linestyle="--", color=CORAL, zorder=5)
    ax.add_patch(arr2)
    ax.text(4.9, 4.45, "KL + Feature\nDistillation", ha="center", va="center", fontsize=8.5, fontweight="bold", color=CORAL)

    # Right: Half-height 12L Student
    _draw_block_stack(ax, x=6.55, y_bottom=2.35, w=1.8, n_bars=6, bar_h=0.31, color=LIGHT_TEAL, edge=TEAL)
    ax.text(7.45, 5.15, "12L Student", ha="center", va="center", fontsize=9.0, fontweight="bold", color=TEAL)
    ax.text(7.45, 1.95, "(Half Depth)", ha="center", va="center", fontsize=8.2, color=TEXT_MUTED)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02, wspace=0.08, hspace=0.10)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved Option 1 schematic to {out_path}")


def generate_option2(out_path: Path):
    """Generate real Moran's I vs Random token-selection comparison on HLS Scene 155 (Option 2)."""
    device = torch.device("cpu")
    stats_path = ROOT / "data" / "processed" / "stats.json"
    ds = BurnScarDataset(
        raw_dir=str(ROOT / "data" / "raw" / "hls_burn_scars"),
        split="validation",
        stats_path=str(stats_path),
    )

    scene_idx = 155
    img_tensor, mask_tensor = ds[scene_idx]
    scene_rgb = denorm_false_color(img_tensor, stats_path)
    mask_np = mask_tensor.numpy()

    sata_ckpt = ROOT / "results" / "checkpoints" / "prithvi_fcn_sata_topolora_seed_42_split_010pct" / "epoch=38-val" / "burn_iou=0.6532.ckpt"
    sata_model = load_model_from_ckpt(
        PrithviFCNSataTopoLoRASegmentor(
            weights_path="",
            num_classes=2,
            keep_B=256,
            merge_ratio=4,
            start_block=8,
            lora_rank=8,
            lora_alpha=8,
            bottleneck_channels=256,
            randomized=True,
        ),
        sata_ckpt,
        device,
    )
    _, moran_kept_mask = capture_block8_morans_and_split(sata_model, img_tensor, device)  # (32, 32) bool, 256 True

    # Deterministic random selection control matching the exact 256-token budget
    rng = np.random.default_rng(42)
    rand_flat = np.zeros(1024, dtype=bool)
    rand_flat[rng.choice(1024, size=256, replace=False)] = True
    rand_kept_mask = rand_flat.reshape(32, 32)

    def make_overlay(kept_32: np.ndarray) -> np.ndarray:
        kept_up = np.repeat(np.repeat(kept_32.astype(bool), 16, axis=0), 16, axis=1)
        base = scene_rgb.copy()
        out = base.copy()
        # Tint kept fine tokens in warm coral/red, merged background in soft blue
        red_col = np.array([0.90, 0.22, 0.22], dtype=np.float32)
        blue_col = np.array([0.16, 0.48, 0.85], dtype=np.float32)
        out[kept_up] = 0.45 * base[kept_up] + 0.55 * red_col
        out[~kept_up] = 0.65 * base[~kept_up] + 0.35 * blue_col
        return np.clip(out, 0.0, 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.7), dpi=300, gridspec_kw={"wspace": 0.08})
    fig.patch.set_facecolor("#ffffff")

    panels = [
        (moran_kept_mask, "Guided Selection (Local Moran's I)\n256 Fine Tokens Cluster Along Edges"),
        (rand_kept_mask, "Random Control (Same Token Budget)\n256 Fine Tokens Scattered Arbitrarily"),
    ]

    for ax, (kept, title) in zip(axes, panels):
        ax.imshow(make_overlay(kept))
        for p in range(0, 513, 16):
            ax.axhline(p - 0.5, color="white", linewidth=0.22, alpha=0.35)
            ax.axvline(p - 0.5, color="white", linewidth=0.22, alpha=0.35)
        ax.contour(mask_np, levels=[0.5], colors=["#ffeb3b"], linewidths=1.4)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.axis("off")

    legend_handles = [
        mpatches.Patch(color=(0.90, 0.22, 0.22), label="Kept 1×1 Fine (256 Tokens)"),
        mpatches.Patch(color=(0.16, 0.48, 0.85), label="4:1 Merged Group (768 → 192 Tokens)"),
        Line2D([0], [0], color="#ffeb3b", lw=2.0, label="GT Burn Boundary"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#f8f9fa",
        edgecolor="#ced4da",
        fontsize=9.0,
        bbox_to_anchor=(0.5, 0.02),
    )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.14, wspace=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"Saved Option 2 mask comparison to {out_path}")


def main():
    out_dir = ROOT / "results" / "plots"
    generate_option1(out_dir / "slide7_ablations_baselines_schematic.png")
    generate_option2(out_dir / "slide7_morans_vs_random_setup.png")


if __name__ == "__main__":
    main()
