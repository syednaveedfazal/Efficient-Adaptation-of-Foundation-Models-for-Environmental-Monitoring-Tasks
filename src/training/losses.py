"""
src/training/losses.py — Shared loss functions for segmentation.

All models (UNet, Prithvi, DINOv2, ...) use the same losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice loss over all classes.
    Works on raw logits — applies softmax internally.
    """

    def __init__(self, smooth: float = 1.0, ignore_index: int = -100):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, C, H, W) raw logits
            targets: (B, H, W)    long tensor with class indices
        """
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        valid = (targets != self.ignore_index)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        onehot = F.one_hot(safe_targets, num_classes).permute(0, 3, 1, 2).float()
        if not valid.all():
            v = valid.unsqueeze(1).float()
            probs = probs * v
            onehot = onehot * v
        dims   = (0, 2, 3)   # reduce over batch + spatial
        inter  = (probs * onehot).sum(dims)
        card   = (probs + onehot).sum(dims)
        dice   = (2.0 * inter + self.smooth) / (card + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """
    Weighted sum of CrossEntropyLoss + DiceLoss.

    Handles class imbalance via:
      - class_weights: per-class weight tensor passed to CrossEntropy
      - dice_weight:   Dice loss is unaffected by class frequency
    """

    def __init__(
        self,
        ce_weight:     float,
        dice_weight:   float,
        class_weights: torch.Tensor = None,
        ignore_index:  int = -100,
    ):
        super().__init__()
        self.ce_w   = ce_weight
        self.dice_w = dice_weight
        self.ce   = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = DiceLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.ce_w * self.ce(logits, targets) + \
               self.dice_w * self.dice(logits, targets)


def build_loss(cfg: dict):
    """
    Instantiate loss from the 'loss' section of a config dict.

    Dispatches on the optional 'type' field:
      - "combined" (default): CE + Dice for segmentation (needs class_weights,
        ce_weight, dice_weight) — unchanged behavior.
      - "cross_entropy": plain CrossEntropy for single-label classification
        (optional class_weights and label_smoothing).
    """
    loss_type = cfg.get("type", "combined")

    if loss_type == "cross_entropy":
        cw = cfg.get("class_weights")
        weight = torch.tensor(cw, dtype=torch.float32) if cw else None
        return nn.CrossEntropyLoss(
            weight          = weight,
            label_smoothing = cfg.get("label_smoothing", 0.0),
        )

    # Default: segmentation combined CE + Dice
    cw_raw = cfg.get("class_weights")
    cw = torch.tensor(cw_raw, dtype=torch.float32) if cw_raw is not None else None
    ignore_index = int(cfg.get("ignore_index", -100))
    return CombinedLoss(
        ce_weight     = cfg["ce_weight"],
        dice_weight   = cfg["dice_weight"],
        class_weights = cw,
        ignore_index  = ignore_index,
    )