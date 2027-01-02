"""
scripts/train_cts_policy.py — Stage-1 training for Content-aware Token Sharing (CTS) PolicyNet.

Trains EfficientNet-Lite0 (in_chans=6) to classify each 32x32 superpatch (2x2 ViT patches)
as single-class (1, can share token) vs. multi-class boundary (0, keep fine tokens).

Strictly respects --split_json so there is ZERO label leakage across label budgets.

Usage:
    python scripts/train_cts_policy.py \
        --split_json data/splits/seed_42/split_010pct.json \
        --out_ckpt results/checkpoints/cts/policy_efficientnet_lite0_seed_42_split_010pct.pt \
        --out_json results/cts/policy_eval_seed_42_010pct.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets.burn_scar import BurnScarDataset
from src.datasets.sa_crop import SACropDataset
from src.models.cts_prithvi import CTSPolicyNet, compute_superpatch_targets


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def augment_batch(imgs: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Satellite-safe dihedral augmentations (random flips + 90-deg rotations) per sample."""
    B = imgs.shape[0]
    out_imgs = imgs.clone()
    out_masks = masks.clone()
    for i in range(B):
        if random.random() < 0.5:
            out_imgs[i] = torch.flip(out_imgs[i], dims=[2])
            out_masks[i] = torch.flip(out_masks[i], dims=[1])
        if random.random() < 0.5:
            out_imgs[i] = torch.flip(out_imgs[i], dims=[1])
            out_masks[i] = torch.flip(out_masks[i], dims=[0])
        k = random.randint(0, 3)
        if k > 0:
            out_imgs[i] = torch.rot90(out_imgs[i], k=k, dims=[1, 2])
            out_masks[i] = torch.rot90(out_masks[i], k=k, dims=[0, 1])
    return out_imgs, out_masks


@torch.no_grad()
def evaluate_policy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    s_values: tuple[int, ...] = (103, 156, 192, 224),
) -> dict:
    """
    Evaluate CTS PolicyNet on validation set (CTS Table 2 precision@S metric),
    reporting both overall precision and boundary-heavy (bottom-25% single-class rate) precision,
    compared against the exact analytical random-selection baseline.
    """
    model.eval()
    all_scores = []
    all_targets = []
    total_loss = 0.0
    n_samples = 0
    criterion = nn.CrossEntropyLoss()

    for imgs, masks in loader:
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        targets = compute_superpatch_targets(masks)  # (B, 16, 16)
        logits = model(imgs)                         # (B, 2, 16, 16)
        loss = criterion(logits, targets)
        total_loss += loss.item() * imgs.shape[0]
        n_samples += imgs.shape[0]

        probs = torch.softmax(logits, dim=1)[:, 1].flatten(1).cpu()   # (B, 256)
        all_scores.append(probs)
        all_targets.append(targets.flatten(1).cpu())                  # (B, 256)

    scores = torch.cat(all_scores, dim=0)    # (N, 256)
    targets = torch.cat(all_targets, dim=0)  # (N, 256)
    N = targets.shape[0]

    # Single-class rate per image (= exact expected precision of random selection)
    single_rates = targets.float().mean(dim=1)  # (N,)
    q25 = torch.quantile(single_rates, 0.25)
    hard_mask = single_rates <= q25

    # Boundary recall (class 0 accuracy at threshold 0.5)
    preds_bin = (scores >= 0.5).long()
    b_mask = targets == 0
    boundary_recall = (preds_bin[b_mask] == 0).float().mean().item() if b_mask.any() else 0.0
    overall_acc = (preds_bin == targets).float().mean().item()

    metrics = {
        "val_loss": total_loss / max(n_samples, 1),
        "val_acc": overall_acc,
        "boundary_recall_05": boundary_recall,
        "random_precision_overall": single_rates.mean().item(),
        "random_precision_bottom25": single_rates[hard_mask].mean().item(),
        "n_val": int(N),
        "n_bottom25": int(hard_mask.sum().item()),
        "precision_at_S": {},
    }

    order = torch.argsort(scores, dim=1, descending=True)  # (N, 256)
    for S in s_values:
        top_idx = order[:, :S]
        picked = torch.gather(targets, 1, top_idx).float()  # (N, S)
        per_img_prec = picked.mean(dim=1)                   # (N,)
        metrics["precision_at_S"][str(S)] = {
            "overall": per_img_prec.mean().item(),
            "bottom25": per_img_prec[hard_mask].mean().item(),
            "gain_vs_random_overall_pp": 100.0 * (per_img_prec.mean().item() - single_rates.mean().item()),
            "gain_vs_random_bottom25_pp": 100.0 * (per_img_prec[hard_mask].mean().item() - single_rates[hard_mask].mean().item()),
        }

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train Stage-1 CTS PolicyNet (EfficientNet-Lite0)")
    parser.add_argument("--dataset", choices=["burn_scar", "sa_crop"], default="burn_scar")
    parser.add_argument("--raw_dir", default=None)
    parser.add_argument("--stats_path", default=None)
    parser.add_argument("--split_json", default=None, help="Label-budget split JSON (e.g. data/splits/seed_42/split_010pct.json)")
    parser.add_argument("--val_json", default=None)
    parser.add_argument(
        "--class_remap",
        default=None,
        help="Optional comma-separated class remap LUT for sa_crop (e.g. 0,3,4,0,0,0,2,1,0,0)",
    )
    parser.add_argument(
        "--s_values",
        default=None,
        help="Comma-separated S values to evaluate (default: 103,156,192,224 for burn_scar; 26,39,48,56 for sa_crop)",
    )
    parser.add_argument(
        "--select_s",
        type=int,
        default=None,
        help="S value used to select best checkpoint (default: 156 for burn_scar, 48 for sa_crop)",
    )
    parser.add_argument("--arch", default="efficientnet_lite0")
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--no_pretrained", action="store_false", dest="pretrained")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_ckpt", required=True)
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dataset == "burn_scar":
        raw_dir = args.raw_dir or "data/raw/hls_burn_scars"
        stats_path = args.stats_path or "data/processed/stats.json"
        val_json = args.val_json or "data/splits/val_scenes.json"
        s_values = tuple(int(x) for x in args.s_values.split(",")) if args.s_values else (103, 156, 192, 224)
        select_s = args.select_s if args.select_s is not None else 156
        class_remap = None
    else:
        raw_dir = args.raw_dir or "data/raw/m-SA-crop-type"
        stats_path = args.stats_path or "data/processed/sa_crop_stats.json"
        val_json = args.val_json or "data/splits/sa_crop/val_scenes.json"
        s_values = tuple(int(x) for x in args.s_values.split(",")) if args.s_values else (26, 39, 48, 56)
        select_s = args.select_s if args.select_s is not None else 48
        class_remap = [int(x) for x in args.class_remap.split(",")] if args.class_remap else None

    if select_s not in s_values:
        s_values = tuple(sorted(set(s_values) | {select_s}))

    train_ids = None
    if args.split_json:
        with open(args.split_json) as f:
            sd = json.load(f)
        train_ids = sd["scenes"]
        print(f"[PolicyNet/{args.dataset}] Using split {args.split_json} ({len(train_ids)} scenes, seed={sd.get('seed')})")
    elif args.dataset == "sa_crop":
        with open("data/splits/sa_crop/seed_42/split_100pct.json") as f:
            train_ids = json.load(f)["scenes"]

    with open(val_json) as f:
        val_ids = json.load(f)["scenes"]

    if args.dataset == "burn_scar":
        train_ds = BurnScarDataset(raw_dir, split="training", stats_path=stats_path, scene_ids=train_ids)
        val_ds = BurnScarDataset(raw_dir, split="validation", stats_path=stats_path, scene_ids=val_ids)
    else:
        train_ds = SACropDataset(
            raw_dir=raw_dir, scene_ids=train_ids, stats_path=stats_path,
            class_remap=class_remap, split_label="training",
        )
        val_ds = SACropDataset(
            raw_dir=raw_dir, scene_ids=val_ids, stats_path=stats_path,
            class_remap=class_remap, split_label="validation",
        )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = CTSPolicyNet(in_chans=6, arch=args.arch, pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    best_score = -1.0
    best_epoch = -1
    best_metrics = None
    out_ckpt = Path(args.out_ckpt)
    out_json = Path(args.out_json)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n_tr = 0
        for imgs, masks in train_loader:
            imgs, masks = augment_batch(imgs, masks)
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            targets = compute_superpatch_targets(masks)

            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * imgs.shape[0]
            n_tr += imgs.shape[0]
        scheduler.step()

        val_m = evaluate_policy(model, val_loader, device, s_values=s_values)
        sel_key = str(select_s)
        p_sel = val_m["precision_at_S"][sel_key]["overall"]
        p_sel_hard = val_m["precision_at_S"][sel_key]["bottom25"]
        first_key = str(s_values[0])
        p_first = val_m["precision_at_S"][first_key]["overall"]
        # Rank checkpoints by select_s overall precision (tie-broken by bottom25 hard-scene precision)
        score = p_sel + 0.01 * p_sel_hard

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = val_m
            torch.save(
                {
                    "dataset": args.dataset,
                    "class_remap": class_remap,
                    "arch": args.arch,
                    "in_chans": 6,
                    "epoch": epoch,
                    "split_json": args.split_json,
                    "seed": args.seed,
                    "val_metrics": val_m,
                    "model_state_dict": model.state_dict(),
                },
                out_ckpt,
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d}/{args.epochs} | tr_loss={tr_loss/max(n_tr,1):.4f} | "
                f"val_loss={val_m['val_loss']:.4f} | P@{first_key}={100*p_first:.2f}% | "
                f"P@{sel_key}={100*p_sel:.2f}% (hard25={100*p_sel_hard:.2f}%) | "
                f"b_rec={100*val_m['boundary_recall_05']:.1f}%"
            )

    elapsed = time.perf_counter() - t0
    report = {
        "dataset": args.dataset,
        "class_remap": class_remap,
        "s_values": list(s_values),
        "select_s": select_s,
        "arch": args.arch,
        "pretrained": args.pretrained,
        "split_json": args.split_json,
        "val_json": val_json,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "best_epoch": best_epoch,
        "training_seconds": round(elapsed, 2),
        "out_ckpt": str(out_ckpt),
        "best_val_metrics": best_metrics,
    }
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[PolicyNet] Best epoch={best_epoch} saved to {out_ckpt} ({elapsed:.1f}s)")
    print(f"            Random baseline: overall={100*best_metrics['random_precision_overall']:.2f}%, bottom25={100*best_metrics['random_precision_bottom25']:.2f}%")
    for S_str, sm in best_metrics["precision_at_S"].items():
        print(
            f"            S={S_str:>3s}: overall={100*sm['overall']:.2f}% ({sm['gain_vs_random_overall_pp']:+.2f} pp) | "
            f"bottom25={100*sm['bottom25']:.2f}% ({sm['gain_vs_random_bottom25_pp']:+.2f} pp)"
        )


if __name__ == "__main__":
    main()
