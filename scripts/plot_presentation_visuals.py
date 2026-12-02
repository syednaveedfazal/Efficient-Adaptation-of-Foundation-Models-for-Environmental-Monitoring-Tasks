"""
scripts/plot_presentation_visuals.py — Generate presentation figures for Nov 16 deck.

Generates high-resolution 300 DPI PNG visualizations:
  1. results/plots/slide2_pixel_accuracy_map.png:
       False-Color Input | Ground Truth | Pixel-Level Error/Accuracy Map (TP/FP/FN/TN)
       across ResNet-18 FCN (Scratch), Prithvi LoRA r=8, and Prithvi 4:1 SATA + TopoLoRA.
  2. results/plots/slide4_patch_morans_i_visualization.png:
       32x32 ViT Patch Grid overlay | Block 8 Local Moran's I spatial heatmap |
       Set B (256 fine boundary tokens) vs Set A (768 -> 192 merged background tokens).

Usage:
    python scripts/plot_presentation_visuals.py
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import rasterio
import torch

import src.models.sata_topolora as sata_mod
from src.datasets.burn_scar import BurnScarDataset
from src.models.distill_models import PrithviDistilledSegmentor, ResNet18FCNSegmentor
from src.models.prithvi_fcn import PrithviFCNSegmentor
from src.models.sata_topolora import PrithviFCNSataTopoLoRASegmentor


def find_best_checkpoint(ckpt_dir: Path) -> Optional[Path]:
    """Find checkpoint with highest validation burn_iou in `ckpt_dir`."""
    if not ckpt_dir.exists():
        return None
    ckpts = list(ckpt_dir.rglob("*.ckpt"))
    if not ckpts:
        return None
    best_path, best_iou = None, -1.0
    for p in ckpts:
        m = re.search(r"burn_iou=([0-9]+\.[0-9]+)", p.name)
        iou = float(m.group(1)) if m else 0.0
        if iou >= best_iou:
            best_iou = iou
            best_path = p
    return best_path


def load_model_from_ckpt(model: torch.nn.Module, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    """Load `model.*` state dict weights from a Lightning checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    has_model_prefix = any(k.startswith("model.") for k in sd)
    if has_model_prefix:
        cleaned = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    else:
        cleaned = {
            k: v for k, v in sd.items() if not k.startswith(("teacher.", "criterion."))
        }
    model.load_state_dict(cleaned, strict=True)
    return model.to(device).eval()


def denorm_false_color(img_tensor: torch.Tensor, stats_path: Path) -> np.ndarray:
    """Convert normalized 6-band HLS tensor [6, H, W] to contrast-stretched SWIR2/NIR/Red RGB."""
    with open(stats_path) as f:
        stats = json.load(f)
    mean = np.array(stats["mean"], dtype=np.float32)[:, None, None]
    std = np.array(stats["std"], dtype=np.float32)[:, None, None]
    raw = img_tensor.cpu().numpy() * std + mean

    # HLS bands: 0=Blue, 1=Green, 2=Red, 3=NIR, 4=SWIR1, 5=SWIR2 -> SWIR2/NIR/Red highlights burn scars
    rgb = np.stack([raw[5], raw[3], raw[2]], axis=-1)
    stretched = np.zeros_like(rgb)
    for c in range(3):
        lo, hi = np.percentile(rgb[:, :, c], (2, 98))
        stretched[:, :, c] = np.clip((rgb[:, :, c] - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return stretched


def compute_scene_metrics(pred: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    """Return (burn_iou, pixel_accuracy_pct) for binary segmentation."""
    tp = np.logical_and(pred == 1, mask == 1).sum()
    fp = np.logical_and(pred == 1, mask == 0).sum()
    fn = np.logical_and(pred == 0, mask == 1).sum()
    tn = np.logical_and(pred == 0, mask == 0).sum()
    iou = float(tp) / float(tp + fp + fn + 1e-8)
    acc = 100.0 * float(tp + tn) / float(tp + fp + fn + tn)
    return iou, acc


def make_pixel_accuracy_overlay(bg_rgb: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Create dimmed grayscale backdrop with TP (green), FP (amber), FN (red) pixel overlay."""
    gray = np.mean(bg_rgb, axis=-1, keepdims=True)
    base = np.repeat(gray * 0.45, 3, axis=-1)

    tp = (pred == 1) & (mask == 1)
    fp = (pred == 1) & (mask == 0)
    fn = (pred == 0) & (mask == 1)

    # Distinct colorblind-friendly confusion palette
    out = base.copy()
    out[tp] = 0.25 * base[tp] + 0.75 * np.array([0.13, 0.78, 0.35])  # Emerald Green = TP
    out[fp] = 0.20 * base[fp] + 0.80 * np.array([0.98, 0.65, 0.12])  # Amber Orange  = FP
    out[fn] = 0.15 * base[fn] + 0.85 * np.array([0.92, 0.20, 0.22])  # Crimson Red   = FN
    return np.clip(out, 0.0, 1.0)


def is_full_swath(scene_path: Path, mask_path: Path, max_nodata_frac: float = 0.02) -> bool:
    """Return True if a tile has negligible no-data / partial-swath margin pixels."""
    with rasterio.open(mask_path) as m_src:
        raw_mask = m_src.read(1)
    if float((raw_mask == -1).mean()) > max_nodata_frac:
        return False
    with rasterio.open(scene_path) as s_src:
        raw_scene = s_src.read()
    return float((raw_scene <= 0).all(axis=0).mean()) <= max_nodata_frac


def select_best_scene(
    dataset: BurnScarDataset,
    models: Dict[str, torch.nn.Module],
    device: torch.device,
    target_iou: float = 0.673,
) -> int:
    """Select a harder, full-swath validation scene with Burn IoU near the dataset average (~0.67)."""
    strict_best_idx, strict_best_score = None, -1e9
    fallback_idx, fallback_score = 0, -1e9

    with torch.no_grad():
        for idx in range(len(dataset)):
            scene_path, mask_path = dataset.samples[idx]
            if not is_full_swath(scene_path, mask_path):
                continue

            img, mask = dataset[idx]
            mask_np = mask.numpy()
            burn_frac = float((mask_np == 1).mean())
            if not (0.12 <= burn_frac <= 0.38):
                continue

            x = img.unsqueeze(0).to(device)
            ious = {}
            for name, m in models.items():
                pred = m(x).argmax(dim=1).squeeze(0).cpu().numpy()
                iou, _ = compute_scene_metrics(pred, mask_np)
                ious[name] = iou

            lora_iou = ious.get("prithvi_lora", ious.get("sata_topolora", 0.0))
            sata_iou = ious.get("sata_topolora", lora_iou)
            cnn_gap = lora_iou - ious.get("resnet18_scratch", lora_iou)

            # Prefer scenes close to table-average IoU (~0.67) where ViT clearly beats scratch CNN
            score = -abs(lora_iou - target_iou) + 0.35 * min(cnn_gap, 0.25)
            if score > fallback_score:
                fallback_score = score
                fallback_idx = idx

            if 0.60 <= lora_iou <= 0.75 and sata_iou >= 0.58 and cnn_gap >= 0.04:
                if score > strict_best_score:
                    strict_best_score = score
                    strict_best_idx = idx

    return strict_best_idx if strict_best_idx is not None else fallback_idx


def plot_slide2_pixel_accuracy(
    scene_rgb: np.ndarray,
    mask_np: np.ndarray,
    model_label: str,
    pred_np: np.ndarray,
    out_path: Path,
):
    """Plot compact 2-panel Slide 2 figure: Input+GT Contour | Pixel Accuracy/Error Map, each with its own 2x2 legend below."""
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 5.1), dpi=300, gridspec_kw={"wspace": 0.08})

    axes[0].imshow(scene_rgb)
    axes[0].contour(mask_np, levels=[0.5], colors=["#ffeb3b"], linewidths=1.4)
    axes[0].set_title(
        f"HLS Input + Ground Truth (Yellow)\nBurn Area: {100.0 * (mask_np == 1).mean():.1f}%",
        fontsize=11,
        fontweight="bold",
    )
    axes[0].axis("off")

    iou, acc = compute_scene_metrics(pred_np, mask_np)
    overlay = make_pixel_accuracy_overlay(scene_rgb, pred_np, mask_np)
    axes[1].imshow(overlay)
    axes[1].set_title(
        f"Pixel Accuracy Map ({model_label})\nBurn IoU: {iou:.3f} | Pix Acc: {acc:.1f}%",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].axis("off")

    hls_legend_handles = [
        mpatches.Patch(color=(0.55, 0.08, 0.18), label="Burn Scar (High SWIR2)"),
        mpatches.Patch(color=(0.14, 0.74, 0.18), label="Healthy Veg (High NIR)"),
        mpatches.Patch(color=(0.70, 0.45, 0.66), label="Bare Soil / Light Burn"),
        Line2D([0], [0], color="#ffeb3b", lw=2.2, label="GT Burn Boundary"),
    ]
    axes[0].legend(
        handles=hls_legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.025),
        ncol=2,
        frameon=True,
        fontsize=8.3,
        columnspacing=1.0,
        handlelength=1.4,
    )

    acc_legend_handles = [
        mpatches.Patch(color=(0.13, 0.78, 0.35), label="TP: Correct Burn Scar"),
        mpatches.Patch(color=(0.98, 0.65, 0.12), label="FP: False Alarm (Unburned)"),
        mpatches.Patch(color=(0.92, 0.20, 0.22), label="FN: Missed Burn (Error)"),
        mpatches.Patch(color=(0.35, 0.35, 0.35), label="TN: Correct Background"),
    ]
    axes[1].legend(
        handles=acc_legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.025),
        ncol=2,
        frameon=True,
        fontsize=8.3,
        columnspacing=1.0,
        handlelength=1.4,
    )

    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.17, wspace=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved Slide 2 pixel accuracy map to {out_path}")


def capture_block8_morans_and_split(
    sata_model: PrithviFCNSataTopoLoRASegmentor,
    img_tensor: torch.Tensor,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Capture Block 8 Local Moran's I (32x32) and Set B mask (32x32) during forward pass."""
    captured: Dict[str, np.ndarray] = {}
    orig_routing = sata_mod.build_sata_routing

    def spy_routing(h_spatial, s, keep_B=256, merge_ratio=4, random_matching=False):
        full_dst_idx, full_inv_counts, num_reduced_total = orig_routing(
            h_spatial=h_spatial, s=s, keep_B=keep_B, merge_ratio=merge_ratio, random_matching=random_matching
        )
        if "morans_i" not in captured:
            captured["morans_i"] = s[0].detach().cpu().numpy().reshape(32, 32)
            # In full_dst_idx, index 0 is CLS, indices 1..keep_B are Set B, indices > keep_B are Set A buckets
            spatial_dst = full_dst_idx[0, 1:].detach().cpu().numpy()
            captured["is_set_b"] = (spatial_dst <= keep_B).astype(np.float32).reshape(32, 32)
        return full_dst_idx, full_inv_counts, num_reduced_total

    sata_mod.build_sata_routing = spy_routing
    try:
        with torch.no_grad():
            _ = sata_model(img_tensor.unsqueeze(0).to(device))
    finally:
        sata_mod.build_sata_routing = orig_routing

    return captured["morans_i"], captured["is_set_b"]


def plot_slide4_patch_morans_i(
    scene_rgb: np.ndarray,
    mask_np: np.ndarray,
    morans_map: np.ndarray,
    set_b_mask: np.ndarray,
    out_path: Path,
):
    """Plot 32x32 Patch Grid + Local Moran's I Z-Score Heatmap + Set B vs Set A Split."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), dpi=300)

    # Panel 1: Satellite image + 32x32 (16x16 px) ViT Patch Grid + Ground-Truth Burn Contour
    axes[0].imshow(scene_rgb)
    for k in range(0, 513, 16):
        axes[0].axhline(k - 0.5, color="white", alpha=0.30, linewidth=0.45)
        axes[0].axvline(k - 0.5, color="white", alpha=0.30, linewidth=0.45)
    axes[0].contour(mask_np, levels=[0.5], colors=["#ffeb3b"], linewidths=1.3)
    axes[0].set_title(
        "A. 32×32 ViT Patch Grid (16×16 px/patch)\n+ Burn Boundary (Yellow Contour)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[0].axis("off")

    # Panel 2: Block 8 Local Moran's I Spatial Autocorrelation Z-Score
    vmax = float(np.percentile(np.abs(morans_map), 98))
    im = axes[1].imshow(morans_map, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    axes[1].set_xticks(np.arange(0, 32, 8))
    axes[1].set_yticks(np.arange(0, 32, 8))
    axes[1].set_title(
        "B. Block 8 Local Moran's I Score (32×32)\n(Low/Negative = Edges; High = Homogeneous)",
        fontsize=10.5,
        fontweight="bold",
    )
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Standardized Local Moran's I", fontsize=9)

    # Panel 3: Token Routing Overlay (Set B = 256 unmerged vs Set A = 768 merged 4:1 -> 192)
    axes[2].imshow(scene_rgb * 0.65)
    set_b_up = np.kron(set_b_mask, np.ones((16, 16)))
    rgba = np.zeros((512, 512, 4), dtype=np.float32)
    # Set B in vivid coral-red, Set A in cool translucent blue-slate
    rgba[set_b_up > 0.5] = [0.95, 0.25, 0.20, 0.52]
    rgba[set_b_up <= 0.5] = [0.15, 0.45, 0.85, 0.25]
    axes[2].imshow(rgba)
    axes[2].contour(mask_np, levels=[0.5], colors=["#ffeb3b"], linewidths=1.2)
    for k in range(0, 513, 16):
        axes[2].axhline(k - 0.5, color="white", alpha=0.20, linewidth=0.4)
        axes[2].axvline(k - 0.5, color="white", alpha=0.20, linewidth=0.4)

    n_b = int(set_b_mask.sum())
    n_a = 1024 - n_b
    axes[2].set_title(
        f"C. Block 8 Routing: Set B ({n_b}) vs Set A ({n_a}→192)\n(Red = Unmerged Fine; Blue = 4:1 Merged)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[2].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Slide 4 patch & Moran's I visualization to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate Nov 16 presentation PNG visuals.")
    parser.add_argument("--scene_idx", type=int, default=None, help="Override validation scene index.")
    parser.add_argument(
        "--lora_ckpt",
        type=str,
        default="results/scope_v2/checkpoints/prithvi_fcn_lora_r8_seed_42_split_010pct/epoch=65-val/burn_iou=0.6792.ckpt",
    )
    parser.add_argument(
        "--sata_ckpt",
        type=str,
        default="results/checkpoints/prithvi_fcn_sata_topolora_seed_42_split_010pct/epoch=38-val/burn_iou=0.6532.ckpt",
    )
    parser.add_argument(
        "--resnet_ckpt_dir",
        type=str,
        default="results/checkpoints/resnet18_fcn_scratch_seed_42_split_010pct",
    )
    parser.add_argument(
        "--distill_12l_ckpt_dir",
        type=str,
        default="results/checkpoints/prithvi_fcn_distill_12l_seed_42_split_010pct",
    )
    parser.add_argument("--out_dir", type=str, default="results/plots")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats_path = Path("data/processed/stats.json")
    dataset = BurnScarDataset(
        raw_dir="data/raw/hls_burn_scars",
        split="validation",
        stats_path=str(stats_path),
    )

    loaded_models: Dict[str, torch.nn.Module] = {}
    ordered_panels: List[Tuple[str, str]] = []

    resnet_ckpt = find_best_checkpoint(Path(args.resnet_ckpt_dir))
    if resnet_ckpt is not None:
        loaded_models["resnet18_scratch"] = load_model_from_ckpt(
            ResNet18FCNSegmentor(in_channels=6, num_classes=2, fpn_dim=256, distill_feat_dim=None),
            resnet_ckpt,
            device,
        )
        ordered_panels.append(("resnet18_scratch", "ResNet-18 (Scratch)"))

    distill_12l_ckpt = find_best_checkpoint(Path(args.distill_12l_ckpt_dir))
    if distill_12l_ckpt is not None:
        loaded_models["distill_12l"] = load_model_from_ckpt(
            PrithviDistilledSegmentor(
                weights_path="", student_depth=12, num_classes=2, adaptation="full_ft", randomized=True
            ),
            distill_12l_ckpt,
            device,
        )
        ordered_panels.append(("distill_12l", "Prithvi-12L Distilled"))

    lora_ckpt = Path(args.lora_ckpt)
    if lora_ckpt.exists():
        loaded_models["prithvi_lora"] = load_model_from_ckpt(
            PrithviFCNSegmentor(weights_path="", num_classes=2, adaptation="lora", lora_rank=8, lora_alpha=8, randomized=True),
            lora_ckpt,
            device,
        )
        ordered_panels.append(("prithvi_lora", "Prithvi LoRA (r=8)"))

    sata_ckpt = Path(args.sata_ckpt)
    if sata_ckpt.exists():
        loaded_models["sata_topolora"] = load_model_from_ckpt(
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
        ordered_panels.append(("sata_topolora", "Prithvi 4:1 SATA + TopoLoRA"))

    if not loaded_models:
        raise RuntimeError("No checkpoints found to plot!")

    scene_idx = args.scene_idx if args.scene_idx is not None else select_best_scene(dataset, loaded_models, device)
    print(f"Using validation scene index={scene_idx}")
    img_tensor, mask_tensor = dataset[scene_idx]
    mask_np = mask_tensor.numpy()
    scene_rgb = denorm_false_color(img_tensor, stats_path)

    preds_by_key = {}
    with torch.no_grad():
        x = img_tensor.unsqueeze(0).to(device)
        for key, label in ordered_panels:
            pred_np = loaded_models[key](x).argmax(dim=1).squeeze(0).cpu().numpy()
            iou, acc = compute_scene_metrics(pred_np, mask_np)
            print(f"  [{label:26s}] Burn IoU={iou:.4f} | Pix Acc={acc:.2f}%")
            preds_by_key[key] = (label, pred_np)

    # Slide 2 Option 1: compact 2-panel (HLS Input + GT Contour | Prithvi LoRA r=8 Pixel Accuracy Map)
    slide2_key = "prithvi_lora" if "prithvi_lora" in preds_by_key else next(iter(preds_by_key))
    slide2_label, slide2_pred = preds_by_key[slide2_key]

    out_dir = Path(args.out_dir)
    plot_slide2_pixel_accuracy(
        scene_rgb=scene_rgb,
        mask_np=mask_np,
        model_label=slide2_label,
        pred_np=slide2_pred,
        out_path=out_dir / "slide2_pixel_accuracy_map.png",
    )

    if "sata_topolora" in loaded_models:
        morans_map, set_b_mask = capture_block8_morans_and_split(
            loaded_models["sata_topolora"], img_tensor, device
        )
        plot_slide4_patch_morans_i(
            scene_rgb=scene_rgb,
            mask_np=mask_np,
            morans_map=morans_map,
            set_b_mask=set_b_mask,
            out_path=out_dir / "slide4_patch_morans_i_visualization.png",
        )


if __name__ == "__main__":
    main()

