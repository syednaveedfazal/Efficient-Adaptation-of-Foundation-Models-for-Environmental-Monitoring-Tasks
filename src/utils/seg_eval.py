"""
src/utils/seg_eval.py — Full burn-scar evaluation metrics for the depth/merge study.

All metrics are accumulated over a whole split (dataset-level / "pooled"), except
`burn_iou_per_image`, which is the mean of per-image burn IoUs.

    burn_iou_pooled     sum TP / sum (TP + FP + FN) over every pixel (primary metric)
    burn_iou_per_image  mean over images of the per-image burn IoU; images where
                        both prediction and ground truth are empty are skipped
    burn_precision / burn_recall  pooled
    miou                mean of pooled background IoU and pooled burn IoU
    pixel_acc           pooled pixel accuracy
    boundary_iou        Boundary IoU (Cheng et al. 2021) with d = 3 px: IoU of the
                        3-px inner bands of GT and prediction, pooled. The tile edge is
                        not treated as a boundary.
    iou_small/medium/large
                        object-level IoU by GT scar size. Each 8-connected GT scar C is
                        matched with every predicted component that touches it (Q);
                        I = |C ∩ P|, U = |C ∪ Q|; IoU = sum I / sum U within the bin.
                        Bins: small < 1,000 px, medium 1,000-10,000 px, large > 10,000 px.
                        Predicted blobs that touch no GT scar are not counted here (they
                        are counted in the pooled metrics).
"""

from typing import Dict

import torch
import torch.nn.functional as F

SIZE_BINS = (("small", 0, 999), ("medium", 1000, 10000), ("large", 10001, 1 << 62))
BOUNDARY_D = 3


def connected_components(mask: torch.Tensor) -> torch.Tensor:
    """8-connected component labels for a (B, H, W) bool mask; 0 = background.

    Max-label propagation with pointer jumping; each label is 1 + the flat index of
    some pixel of the same component, so labels are unique per component.
    """
    B, H, W = mask.shape
    idx = torch.arange(1, H * W + 1, device=mask.device, dtype=torch.long).view(1, H, W)
    lab = torch.where(mask, idx.expand(B, H, W), torch.zeros((), dtype=torch.long, device=mask.device))
    while True:
        prev = lab
        # float32 represents integers up to 2**24 exactly; 512*512 = 2**18.
        nb = F.max_pool2d(lab.unsqueeze(1).float(), 3, stride=1, padding=1).squeeze(1).long()
        lab = torch.where(mask, nb, 0)
        flat = lab.view(B, -1)
        jumped = torch.gather(flat, 1, (flat - 1).clamp_min(0)).view(B, H, W)
        lab = torch.where(mask, torch.maximum(lab, jumped), 0)
        if torch.equal(lab, prev):
            return lab


def inner_band(mask: torch.Tensor, d: int = BOUNDARY_D) -> torch.Tensor:
    """Pixels of `mask` within Chebyshev distance d of a background pixel (B, H, W bool)."""
    bg = (~mask).float().unsqueeze(1)
    near_bg = F.max_pool2d(bg, 2 * d + 1, stride=1, padding=d).squeeze(1) > 0
    return mask & near_bg


class SegEvaluator:
    """Accumulates burn-scar metrics over batches of (logits or preds, masks)."""

    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0
        self.per_image = []
        self.n_empty = 0
        self.b_inter = self.b_union = 0
        self.size_I = {n: 0 for n, _, _ in SIZE_BINS}
        self.size_U = {n: 0 for n, _, _ in SIZE_BINS}
        self.size_n = {n: 0 for n, _, _ in SIZE_BINS}
        self.n_images = 0

    @torch.no_grad()
    def update(self, preds: torch.Tensor, masks: torch.Tensor) -> None:
        """preds: (B, H, W) class ids or (B, C, H, W) logits; masks: (B, H, W) in {0, 1}."""
        if preds.dim() == 4:
            preds = preds.argmax(dim=1)
        p = preds == 1
        t = masks == 1
        self.n_images += p.shape[0]

        tp = (p & t).sum(dim=(1, 2))
        fp = (p & ~t).sum(dim=(1, 2))
        fn = (~p & t).sum(dim=(1, 2))
        tn = (~p & ~t).sum(dim=(1, 2))
        self.tp += int(tp.sum()); self.fp += int(fp.sum())
        self.fn += int(fn.sum()); self.tn += int(tn.sum())
        union = tp + fp + fn
        for i, u in zip(tp.tolist(), union.tolist()):
            if u == 0:
                self.n_empty += 1
            else:
                self.per_image.append(i / u)

        pb, tb = inner_band(p), inner_band(t)
        self.b_inter += int((pb & tb).sum())
        self.b_union += int((pb | tb).sum())

        g_lab = connected_components(t)
        p_lab = connected_components(p)
        for b in range(p.shape[0]):
            self._size_update(g_lab[b], p_lab[b])

    def _size_update(self, g: torch.Tensor, pl: torch.Tensor) -> None:
        g = g.flatten(); pl = pl.flatten()
        if not bool((g > 0).any()):
            return
        g_ids, g_inv, g_area = torch.unique(g, return_inverse=True, return_counts=True)
        p_ids, p_inv, p_area = torch.unique(pl, return_inverse=True, return_counts=True)
        # intersection |C ∩ P| per GT component
        both = (g > 0) & (pl > 0)
        inter = torch.zeros_like(g_area).scatter_add_(0, g_inv[both], torch.ones_like(g_inv[both]))
        # predicted components touching each GT component: unique (g, p) pairs
        pair = g_inv[both] * len(p_ids) + p_inv[both]
        pair = torch.unique(pair)
        pg, pp = pair // len(p_ids), pair % len(p_ids)
        q_area = torch.zeros_like(g_area).scatter_add_(0, pg, p_area[pp])
        unions = g_area + q_area - inter
        for gi in range(len(g_ids)):
            if int(g_ids[gi]) == 0:
                continue
            a = int(g_area[gi])
            for name, lo, hi in SIZE_BINS:
                if lo <= a <= hi:
                    self.size_I[name] += int(inter[gi]); self.size_U[name] += int(unions[gi])
                    self.size_n[name] += 1
                    break

    def compute(self) -> Dict[str, float]:
        def div(a, b):
            return float(a) / float(b) if b > 0 else float("nan")
        burn = div(self.tp, self.tp + self.fp + self.fn)
        bg = div(self.tn, self.tn + self.fn + self.fp)
        out = {
            "burn_iou_pooled": burn,
            "burn_iou_per_image": (sum(self.per_image) / len(self.per_image)) if self.per_image else float("nan"),
            "burn_precision": div(self.tp, self.tp + self.fp),
            "burn_recall": div(self.tp, self.tp + self.fn),
            "miou": (burn + bg) / 2.0,
            "pixel_acc": div(self.tp + self.tn, self.tp + self.tn + self.fp + self.fn),
            "boundary_iou": div(self.b_inter, self.b_union),
            "n_images": self.n_images,
            "n_images_empty": self.n_empty,
        }
        for name, _, _ in SIZE_BINS:
            out[f"iou_{name}"] = div(self.size_I[name], self.size_U[name])
            out[f"n_scars_{name}"] = self.size_n[name]
        return out
