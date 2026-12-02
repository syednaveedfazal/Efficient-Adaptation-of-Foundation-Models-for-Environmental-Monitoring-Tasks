import importlib.util
import math
from pathlib import Path
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model

from src.models.prithvi_fcn import PrithviFCNDecoder


def _load_prithvi_mae_module():
    mae_path = Path(__file__).resolve().parents[2] / "models" / "pretrained" / "prithvi" / "prithvi_mae.py"
    if not mae_path.exists():
        raise FileNotFoundError(
            f"prithvi_mae.py not found at {mae_path}. "
            "Run: python scripts/download_models.py --model prithvi"
        )
    spec = importlib.util.spec_from_file_location("prithvi_mae", mae_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_NBR_INV_CACHE: dict = {}


def _get_nbr_inv(H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached 1 / (8-neighbor count) tensor of shape (1, 1, H, W) on target device/dtype."""
    key = (H, W, device, dtype)
    cached = _NBR_INV_CACHE.get(key)
    if cached is None:
        ones = torch.ones((1, 1, H, W), device=device, dtype=torch.float32)
        nbr_cnt = F.avg_pool2d(ones, kernel_size=3, stride=1, padding=1, divisor_override=1) - 1.0
        cached = (1.0 / nbr_cnt).to(dtype=dtype)
        _NBR_INV_CACHE[key] = cached
    return cached


def _autocast_work_dtype(t: torch.Tensor) -> torch.dtype:
    """Return active CUDA autocast dtype (e.g. float16/bfloat16) when autocast is enabled, else t.dtype."""
    if t.is_cuda:
        try:
            if torch.is_autocast_enabled("cuda"):
                return torch.get_autocast_dtype("cuda")
        except TypeError:
            if torch.is_autocast_enabled():
                return torch.get_autocast_gpu_dtype()
    return t.dtype


def compute_morans_i(
    h_spatial: torch.Tensor,
    grid_size: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """
    Computes 8-neighbor multi-channel spatial autocorrelation (Local Moran's I cosine form)
    directly on the 2D patch grid in active autocast precision (FP16 under AMP) without
    extracting explicit (N, N) attention maps.

    Args:
        h_spatial: (B, N, D) pre-LayerNorm spatial token representations on an H x W grid.
        grid_size: Optional (H, W) tuple; inferred as (sqrt(N), sqrt(N)) when square.

    Returns:
        s: (B, N) standardized spatial autocorrelation score per token.
           High positive s indicates locally uniform background (similar to all 8 neighbors).
           Low or negative s indicates sharp boundaries / heterogeneous burn edges.
    """
    B, N, D = h_spatial.shape
    if grid_size is None:
        H = math.isqrt(N)
        if H * H != N:
            raise ValueError(f"N={N} is not a perfect square; pass explicit grid_size=(H, W)")
        W = H
    else:
        H, W = grid_size

    # Use active autocast dtype (FP16/BF16) on GPU to halve memory bandwidth for 3x3 pooling
    work_dtype = _autocast_work_dtype(h_spatial)
    h_work = h_spatial if h_spatial.dtype == work_dtype else h_spatial.to(work_dtype)

    # L2-normalize across all D channels in work_dtype and reshape to (B, D, H, W)
    eps = 1e-4 if work_dtype == torch.float16 else 1e-6
    u = F.normalize(h_work, p=2, dim=-1, eps=eps)
    u_grid = u.transpose(1, 2).reshape(B, D, H, W)

    # Exact 8-neighbor spatial lag (3x3 Moore window excluding center token) with cached inverse counts
    sum_3x3 = F.avg_pool2d(u_grid, kernel_size=3, stride=1, padding=1, divisor_override=1)
    inv_nbr = _get_nbr_inv(H, W, u_grid.device, u_grid.dtype)
    u_lag = (sum_3x3 - u_grid) * inv_nbr

    # Mean cosine similarity between each token and its 8 immediate spatial neighbors (accumulate in fp32)
    I_val = (u_grid * u_lag).sum(dim=1, dtype=torch.float32).reshape(B, N)

    # Standardize across spatial tokens per image
    s = (I_val - I_val.mean(dim=-1, keepdim=True)) / (I_val.std(dim=-1, keepdim=True) + 1e-6)
    return s.to(work_dtype)


def build_sata_routing(
    h_spatial: torch.Tensor,
    s: torch.Tensor,
    keep_B: int = 256,
    merge_ratio: int = 4,
    random_matching: bool = False,
    tau_size: float = 0.0,
    return_counts: bool = False,
):
    """
    Build a unified (1 + N_spatial) routing index and inverse-count weight vector for
    fast 1-op scatter_add_ merging and 1-op gather unmerging (including CLS at index 0).

    When tau_size > 0, applies sequential multi-partition MCTF-style size regularization
    in log-similarity space (`log(W_sim) - tau_size * log(s_anchor)`) across the
    (merge_ratio - 1) Set A source partitions to prevent megacluster collapse.

    Returns:
        (full_dst_idx, full_inv_counts, num_reduced_total) by default, or
        (full_dst_idx, full_inv_counts, counts, num_reduced_total) if return_counts=True.
    """
    B, N_spatial, C = h_spatial.shape
    N_A = ((N_spatial - keep_B) // merge_ratio) * merge_ratio
    keep_B = N_spatial - N_A
    M_anchors = N_A // merge_ratio
    N_src = N_A - M_anchors
    num_reduced_spatial = keep_B + M_anchors
    num_reduced_total = 1 + num_reduced_spatial

    # Safe bypass when no Set A pairs exist (e.g., adaptive active tokens <= keep_B + merge_ratio - 1)
    if N_A <= 0 or M_anchors <= 0:
        with torch.no_grad():
            full_dst_idx = (
                torch.arange(1 + N_spatial, device=h_spatial.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(B, -1)
            )
            counts = torch.ones((B, 1 + N_spatial), device=h_spatial.device, dtype=torch.float32)
            full_inv_counts = torch.ones((B, 1 + N_spatial, 1), device=h_spatial.device, dtype=h_spatial.dtype)
        if return_counts:
            return full_dst_idx, full_inv_counts, counts, 1 + N_spatial
        return full_dst_idx, full_inv_counts, 1 + N_spatial

    with torch.no_grad():
        sorted_idx = torch.argsort(s, dim=-1, descending=True)
        idx_A = sorted_idx[:, :N_A]
        idx_B = sorted_idx[:, N_A:]

        idx_anchor = idx_A[:, 0::merge_ratio]
        src_parts = [idx_A[:, r::merge_ratio] for r in range(1, merge_ratio)]
        idx_src = torch.cat(src_parts, dim=1)

        if random_matching:
            best_j = torch.randint(0, M_anchors, (B, N_src), device=h_spatial.device)
        else:
            work_dtype = _autocast_work_dtype(h_spatial)
            h_det = h_spatial.detach()
            if h_det.dtype != work_dtype:
                h_det = h_det.to(work_dtype)
            eps = 1e-4 if work_dtype == torch.float16 else 1e-6
            anchor_feat = torch.gather(h_det, 1, idx_anchor.unsqueeze(-1).expand(-1, -1, C))
            anchor_norm_t = F.normalize(anchor_feat, p=2, dim=-1, eps=eps).transpose(1, 2)

            if tau_size > 0.0:
                s_anchor = torch.ones((B, M_anchors), device=h_spatial.device, dtype=torch.float32)
                best_j_parts = []
                for idx_src_r in src_parts:
                    src_r_feat = torch.gather(h_det, 1, idx_src_r.unsqueeze(-1).expand(-1, -1, C))
                    src_r_norm = F.normalize(src_r_feat, p=2, dim=-1, eps=eps)
                    S_r = torch.bmm(src_r_norm, anchor_norm_t)
                    W_sim = (0.5 * (S_r.float() + 1.0)).clamp_min(1e-6)
                    score_r = torch.log(W_sim) - float(tau_size) * torch.log(s_anchor).unsqueeze(1)
                    best_j_r = score_r.argmax(dim=-1)
                    s_anchor.scatter_add_(
                        1,
                        best_j_r,
                        torch.ones((B, idx_src_r.shape[1]), device=h_spatial.device, dtype=torch.float32),
                    )
                    best_j_parts.append(best_j_r)
                best_j = torch.cat(best_j_parts, dim=1)
            else:
                src_feat = torch.gather(h_det, 1, idx_src.unsqueeze(-1).expand(-1, -1, C))
                src_norm = F.normalize(src_feat, p=2, dim=-1, eps=eps)
                S = torch.bmm(src_norm, anchor_norm_t)
                best_j = S.argmax(dim=-1)

        # Build unified destination map full_dst_idx: index 0 -> 0 (CLS), spatial p+1 -> bucket + 1
        full_dst_idx = torch.zeros((B, 1 + N_spatial), device=h_spatial.device, dtype=torch.long)
        b_buckets = torch.arange(1, 1 + keep_B, device=h_spatial.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        a_buckets = torch.arange(1 + keep_B, num_reduced_total, device=h_spatial.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        full_dst_idx.scatter_(1, idx_B + 1, b_buckets)
        full_dst_idx.scatter_(1, idx_anchor + 1, a_buckets)
        full_dst_idx.scatter_(1, idx_src + 1, best_j + (1 + keep_B))

        counts = torch.zeros((B, num_reduced_total), device=h_spatial.device, dtype=torch.float32)
        counts.scatter_add_(
            1,
            full_dst_idx,
            torch.ones((B, 1 + N_spatial), device=h_spatial.device, dtype=torch.float32),
        )
        full_inv_counts = (1.0 / counts.clamp_min(1.0)).unsqueeze(-1).to(h_spatial.dtype)

    if return_counts:
        return full_dst_idx, full_inv_counts, counts, num_reduced_total
    return full_dst_idx, full_inv_counts, num_reduced_total


def merge_tokens_mean(
    x: torch.Tensor,
    full_dst_idx: torch.Tensor,
    full_inv_counts: torch.Tensor,
    num_reduced_total: int,
) -> torch.Tensor:
    """Count-weighted scatter_add_ token averaging."""
    B, _, C = x.shape
    full_dst_exp = full_dst_idx.unsqueeze(-1).expand(-1, -1, C)
    x_reduced = torch.zeros((B, num_reduced_total, C), device=x.device, dtype=x.dtype)
    x_reduced.scatter_add_(1, full_dst_exp, x)
    return x_reduced * full_inv_counts.to(x.dtype)


def merge_tokens_mlerp(
    x: torch.Tensor,
    full_dst_idx: torch.Tensor,
    full_inv_counts: torch.Tensor,
    counts: torch.Tensor,
    num_reduced_total: int,
) -> torch.Tensor:
    """
    ToFu-style Max-Norm Linear Interpolation (MLERP) token merging:
    preserves directional mean while restoring the cluster's maximum L2 norm for
    merged buckets (counts > 1), keeping CLS and Set B tokens exact.
    """
    B, _, C = x.shape
    full_dst_exp = full_dst_idx.unsqueeze(-1).expand(-1, -1, C)
    x_fp32 = x.float()
    x_mean = torch.zeros((B, num_reduced_total, C), device=x.device, dtype=torch.float32)
    x_mean.scatter_add_(1, full_dst_exp, x_fp32)
    x_mean = x_mean * full_inv_counts.float()

    with torch.no_grad():
        x_norms = x_fp32.detach().norm(dim=-1, keepdim=True)
        max_norms = torch.zeros((B, num_reduced_total, 1), device=x.device, dtype=torch.float32)
        max_norms.scatter_reduce_(1, full_dst_idx.unsqueeze(-1), x_norms, reduce="amax", include_self=False)
        mean_norms = x_mean.detach().norm(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = torch.where(
            counts.unsqueeze(-1) > 1.0,
            (max_norms / mean_norms).clamp(max=4.0),
            torch.ones_like(mean_norms),
        )

    return (x_mean * scale).to(x.dtype)


def unmerge_tokens(
    x_reduced: torch.Tensor,
    full_dst_idx: torch.Tensor,
    x_span_in: Optional[torch.Tensor] = None,
    x_reduced_in: Optional[torch.Tensor] = None,
    unmerge_mode: str = "delta",
) -> torch.Tensor:
    """
    Reconstruct full (B, 1 + N_spatial, C) sequence from merged tokens.
    - 'delta': x_span_in + gather(x_reduced - x_reduced_in), preserving per-patch diversity in Set A
      and giving exact identity updates on unmerged Set B / CLS tokens.
    - 'replace': direct broadcast gather(x_reduced).
    """
    full_dst_exp = full_dst_idx.unsqueeze(-1).expand(-1, -1, x_reduced.shape[-1])
    if unmerge_mode == "delta":
        if x_span_in is None or x_reduced_in is None:
            raise ValueError("unmerge_mode='delta' requires x_span_in and x_reduced_in")
        return x_span_in + torch.gather(x_reduced - x_reduced_in, 1, full_dst_exp)
    if unmerge_mode == "replace":
        return torch.gather(x_reduced, 1, full_dst_exp)
    raise ValueError(f"Unknown unmerge_mode: {unmerge_mode!r}")


class SpatialAuxExitHead(nn.Module):
    """LayerNorm + 1x1(1024->256) + DWConv3x3(256) + 1x1(256->num_classes) (~267k params, ~0.54 GFLOPs 2*MAC)."""

    def __init__(self, in_channels: int = 1024, hidden_channels: int = 256, num_classes: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, num_classes, kernel_size=1),
        )

    def forward(self, x_grid: torch.Tensor, H: int = 32, W: int = 32) -> torch.Tensor:
        h = self.norm(x_grid[:, 1:, :])
        B, _, C = h.shape
        h_2d = h.transpose(1, 2).reshape(B, C, H, W)
        return self.head(h_2d)


def _select_uniform_active_tokens(
    aux_logits: torch.Tensor,
    s_full: torch.Tensor,
    alive_mask: torch.Tensor,
    cbt_thresholds: torch.Tensor,
    top_k_context: int = 5,
    min_keep_tokens: int = 128,
    batch_compaction_mode: str = "mean",
) -> Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
    """
    Evaluate asymmetric CBT halting + DToP top-k per-present-class context protection,
    then compact remaining active tokens to a uniform K_keep across the batch.

    Returns:
        active_idx: (B, K_keep) indices of spatial tokens kept active for the next span.
        K_keep: int uniform spatial active count across the batch.
        next_alive: (B, N_spatial) updated boolean alive mask.
        survive_mask: (B, N_spatial) tokens genuinely surviving (excluding batch padding).
    """
    with torch.no_grad():
        B, C, _, _ = aux_logits.shape
        N_spatial = s_full.shape[1]
        probs = F.softmax(aux_logits.float(), dim=1).flatten(2).transpose(1, 2)  # (B, N_spatial, C)
        p_max, pred_cls = probs.max(dim=-1)  # (B, N_spatial)

        thresh_vec = cbt_thresholds.to(device=probs.device, dtype=probs.dtype)
        thresh_per_tok = thresh_vec[pred_cls]
        confident_exit = alive_mask & (p_max > thresh_per_tok)

        # DToP: protect top-k highest-confidence alive tokens per present predicted class
        top_k_protect = torch.zeros_like(alive_mask)
        k_c = min(int(top_k_context), N_spatial)
        if k_c > 0:
            neg_one = probs.new_full((B, N_spatial), -1.0)
            for c in range(C):
                p_c_alive = torch.where(alive_mask & (pred_cls == c), probs[:, :, c], neg_one)
                vals, topk_idx = torch.topk(p_c_alive, k=k_c, dim=1)
                valid = vals >= 0.0
                hit_mask = torch.zeros_like(alive_mask)
                hit_mask.scatter_(1, topk_idx, valid)
                top_k_protect = top_k_protect | hit_mask

        should_exit = confident_exit & (~top_k_protect)
        survive_mask = alive_mask & (~should_exit)
        n_new_alive = survive_mask.sum(dim=1)  # (B,)

        min_k = min(max(1, int(min_keep_tokens)), N_spatial)
        if B == 1:
            K_keep = int(n_new_alive[0].clamp(min=min_k, max=N_spatial).item())
        elif batch_compaction_mode == "max":
            K_keep = int(n_new_alive.max().clamp(min=min_k, max=N_spatial).item())
        elif batch_compaction_mode == "mean":
            K_keep = int(n_new_alive.float().mean().round().clamp(min=min_k, max=N_spatial).item())
        else:
            raise ValueError(f"Unknown batch_compaction_mode: {batch_compaction_mode!r}")

        # Class-safe priority score with disjoint bands:
        #   already exited (~alive_mask): -100.0
        #   exited this step (should_exit): [-1.0, 0.0] (lowest confidence padded first)
        #   surviving background tokens: [2.1, 6.5] (heterogeneous boundary s < 0 prioritized)
        #   DToP top-k bonus: +5.0; foreground (pred_cls == 1) bonus: +10.0
        s_term = (3.0 - s_full.float()).clamp(min=0.1, max=4.5)
        keep_score = torch.full((B, N_spatial), -100.0, device=probs.device, dtype=torch.float32)
        keep_score = torch.where(should_exit, -p_max, keep_score)
        keep_score = torch.where(survive_mask, 2.0 + s_term, keep_score)
        keep_score = keep_score + torch.where(alive_mask & top_k_protect, 5.0, 0.0)
        if C > 1:
            keep_score = keep_score + torch.where(alive_mask & (pred_cls >= 1), 10.0, 0.0)

        _, active_idx = torch.topk(keep_score, k=K_keep, dim=1, sorted=False)
        if batch_compaction_mode == "max" and B > 1:
            # In max mode, do not resurrect already-exited padding tokens into next_alive
            next_alive = survive_mask
        else:
            next_alive = torch.zeros_like(alive_mask)
            next_alive.scatter_(1, active_idx, True)

    return active_idx, K_keep, next_alive, survive_mask


def calibrate_cbt_thresholds(
    model: nn.Module,
    loader,
    device: torch.device,
    alpha: float = 0.94,
    beta: float = 0.998,
) -> Tuple[List[float], List[List[float]]]:
    """
    Post-hoc CBT threshold calibration (Eqs. 1-3) strictly on a training loader with
    early exit disabled so every auxiliary head observes the full 32x32 grid.

    Returns:
        (global_thresholds, per_head_thresholds) mapped into [alpha, beta] using
        class confidence margin (top1 - top2) across auxiliary exits.
    """
    was_training = model.training
    prev_force = getattr(model, "force_exit_eval", None)
    model.eval()
    model.force_exit_eval = False

    margin_sums: List[torch.Tensor] = []
    class_counts: List[torch.Tensor] = []

    try:
        with torch.no_grad():
            for batch in loader:
                imgs = batch[0].to(device, non_blocking=True)
                _ = model(imgs)
                aux_logits = getattr(model, "last_aux_logits", None) or []
                if not aux_logits:
                    continue
                num_classes = aux_logits[0].shape[1]
                if not margin_sums:
                    margin_sums = [torch.zeros(num_classes, dtype=torch.float64) for _ in aux_logits]
                    class_counts = [torch.zeros(num_classes, dtype=torch.float64) for _ in aux_logits]
                for h_idx, a_logit in enumerate(aux_logits):
                    probs = F.softmax(a_logit.float(), dim=1).flatten(2).transpose(1, 2)  # (B, N, C)
                    top2_vals, top_idx = torch.topk(probs, k=min(2, num_classes), dim=-1)
                    margin = top2_vals[:, :, 0] - (top2_vals[:, :, 1] if num_classes > 1 else 0.0)
                    pred_cls = top_idx[:, :, 0]
                    for c in range(num_classes):
                        mask_c = pred_cls == c
                        if mask_c.any():
                            margin_sums[h_idx][c] += float(margin[mask_c].sum().item())
                            class_counts[h_idx][c] += float(mask_c.sum().item())
    finally:
        model.force_exit_eval = prev_force
        if was_training:
            model.train()

    if not margin_sums:
        return [float(alpha), float(beta)], []

    total_sums = sum(margin_sums)
    total_cnts = sum(class_counts).clamp_min(1.0)
    global_margins = total_sums / total_cnts

    def _margins_to_thresh(m: torch.Tensor) -> List[float]:
        m_min = float(m.min().item())
        m_max = float(m.max().item())
        if (m_max - m_min) < 1e-8:
            # Fallback: background class 0 -> alpha, foreground class(es) -> beta
            return [float(alpha)] + [float(beta)] * (len(m) - 1)
        # Higher confidence margin -> lower threshold (alpha); lower margin -> higher threshold (beta)
        norm = (m - m_min) / (m_max - m_min)
        return [round(float(beta - n * (beta - alpha)), 6) for n in norm.tolist()]

    per_head = [_margins_to_thresh(ms / cnt.clamp_min(1.0)) for ms, cnt in zip(margin_sums, class_counts)]
    return _margins_to_thresh(global_margins), per_head


def forward_features_persistent_sata(
    encoder: nn.Module,
    x: torch.Tensor,
    start_block: int = 8,
    keep_B: int = 256,
    merge_ratio: int = 4,
    scoring: str = "morans_i",
    routing_refresh_every: Optional[int] = 4,
    reuse_routing: bool = True,
    use_mlerp: bool = False,
    tau_size: float = 0.0,
    proportional_attn: bool = False,
    unmerge_mode: str = "delta",
    use_norm1_for_matching: bool = True,
    exit_blocks: Tuple[int, ...] = (),
    aux_heads: Optional[nn.ModuleList] = None,
    cbt_thresholds: Optional[torch.Tensor] = None,
    top_k_context: int = 5,
    min_keep_tokens: int = 128,
    keep_B_ratio: float = 0.25,
    min_keep_B: int = 64,
    exit_enabled: bool = False,
    batch_compaction_mode: str = "mean",
    return_ee_info: bool = False,
):
    """
    Run PrithviViT encoder blocks with persistent multi-block Attn+FFN SATA compression
    and optional span-boundary token early exit + DoViT spatial grid reconstruction.
    """
    if len(x.shape) == 4 and encoder.patch_embed.input_size[0] == 1:
        x = x.unsqueeze(2)
    sample_shape = x.shape[-3:]

    x = encoder.patch_embed(x)
    pos_embed = encoder.interpolate_pos_encoding(sample_shape)
    x = x + pos_embed[:, 1:, :]

    cls_token = encoder.cls_token + pos_embed[:, :1, :]
    cls_tokens = cls_token.expand(x.shape[0], -1, -1)
    x = torch.cat((cls_tokens, x), dim=1)

    B, N_total, C = x.shape
    N_spatial = N_total - 1
    H = math.isqrt(N_spatial)
    W = H if H * H == N_spatial else (N_spatial // max(1, H))

    num_blocks = len(encoder.blocks)
    for i in range(min(start_block, num_blocks)):
        x = encoder.blocks[i](x)

    if (merge_ratio <= 1 or keep_B >= N_spatial) and not (aux_heads is not None and len(exit_blocks) > 0):
        for i in range(start_block, num_blocks):
            x = encoder.blocks[i](x)
        normed = [encoder.norm(x)]
        if return_ee_info:
            return normed, [], {"attn_counts": [N_total] * num_blocks, "mlp_counts": [N_total] * num_blocks, "k_keep": []}
        return normed

    span_len = routing_refresh_every
    if span_len is None:
        span_len = max(1, num_blocks - start_block) if reuse_routing else 1

    exit_head_map = {int(b): idx for idx, b in enumerate(exit_blocks)} if (aux_heads is not None and exit_blocks) else {}
    aux_logits_out: List[torch.Tensor] = []
    attn_counts_runtime: List[int] = [N_total] * min(start_block, num_blocks)
    mlp_counts_runtime: List[int] = [N_total] * min(start_block, num_blocks)
    k_keep_history: List[Tuple[int, int]] = []
    alive_frac_history: List[Tuple[int, float]] = []

    x_grid = x
    alive_mask = torch.ones((B, N_spatial), device=x.device, dtype=torch.bool)
    active_idx: Optional[torch.Tensor] = None
    survive_mask: Optional[torch.Tensor] = None
    K_keep = N_spatial

    i = start_block
    while i < num_blocks:
        span_end = min(i + span_len, num_blocks)

        with torch.no_grad():
            if scoring == "morans_i":
                s_full = compute_morans_i(x_grid[:, 1:, :].detach(), grid_size=(H, W))
            elif scoring == "random":
                s_full = torch.randn(
                    B,
                    N_spatial,
                    device=x.device,
                    dtype=_autocast_work_dtype(x_grid),
                )
            else:
                raise ValueError(f"Unknown SATA scoring mode: {scoring!r}")

        if i in exit_head_map:
            aux_logit = aux_heads[exit_head_map[i]](x_grid, H=H, W=W)
            aux_logits_out.append(aux_logit)
            if exit_enabled and cbt_thresholds is not None:
                active_idx, K_keep, alive_mask, survive_mask = _select_uniform_active_tokens(
                    aux_logits=aux_logit,
                    s_full=s_full,
                    alive_mask=alive_mask,
                    cbt_thresholds=cbt_thresholds,
                    top_k_context=top_k_context,
                    min_keep_tokens=min_keep_tokens,
                    batch_compaction_mode=batch_compaction_mode,
                )
                k_keep_history.append((i, K_keep))
                alive_frac_history.append((i, float(alive_mask.float().mean().item())))

        if active_idx is None:
            x_span_in = x_grid
            s_active = s_full
            keep_B_active = keep_B
        else:
            active_exp = active_idx.unsqueeze(-1).expand(-1, -1, C)
            x_active = torch.gather(x_grid[:, 1:, :], 1, active_exp)
            x_span_in = torch.cat([x_grid[:, :1, :], x_active], dim=1)
            s_active = torch.gather(s_full, 1, active_idx)
            keep_B_active = min(K_keep, max(int(min_keep_B), int(round(float(keep_B_ratio) * K_keep))))

        with torch.no_grad():
            if use_norm1_for_matching:
                feat_for_match = encoder.blocks[i].norm1(x_span_in)[:, 1:, :]
            else:
                feat_for_match = x_span_in[:, 1:, :]

            full_dst_idx, full_inv_counts, counts, num_reduced_total = build_sata_routing(
                h_spatial=feat_for_match,
                s=s_active,
                keep_B=keep_B_active,
                merge_ratio=merge_ratio,
                random_matching=(scoring == "random"),
                tau_size=tau_size,
                return_counts=True,
            )

        span_blocks = span_end - i
        attn_counts_runtime.extend([num_reduced_total] * span_blocks)
        mlp_counts_runtime.extend([num_reduced_total] * span_blocks)

        if use_mlerp:
            x_reduced = merge_tokens_mlerp(x_span_in, full_dst_idx, full_inv_counts, counts, num_reduced_total)
        else:
            x_reduced = merge_tokens_mean(x_span_in, full_dst_idx, full_inv_counts, num_reduced_total)
        x_reduced_in = x_reduced

        prop_mask = None
        if proportional_attn:
            work_dtype = _autocast_work_dtype(x_reduced)
            prop_mask = torch.log(counts.clamp_min(1.0)).to(work_dtype).view(B, 1, 1, num_reduced_total)

        for j in range(i, span_end):
            x_reduced = encoder.blocks[j](x_reduced, attn_mask=prop_mask)

        x_span_out = unmerge_tokens(
            x_reduced,
            full_dst_idx,
            x_span_in=x_span_in,
            x_reduced_in=x_reduced_in,
            unmerge_mode=unmerge_mode,
        )

        # Out-of-place DoViT reconstruction into x_grid (preserves autograd graph on exited tokens)
        if active_idx is None:
            x_grid = x_span_out
        else:
            x_act_out = x_span_out[:, 1:, :]
            if x_act_out.dtype != x_grid.dtype:
                x_act_out = x_act_out.to(x_grid.dtype)
            x_cls_out = x_span_out[:, :1, :]
            if x_cls_out.dtype != x_grid.dtype:
                x_cls_out = x_cls_out.to(x_grid.dtype)
            if batch_compaction_mode == "max" and survive_mask is not None and B > 1:
                # Preserve exact frozen representations for padded exited slots in max mode
                act_is_live = torch.gather(survive_mask, 1, active_idx).unsqueeze(-1)
                x_act_out = torch.where(act_is_live, x_act_out, x_span_in[:, 1:, :].to(x_grid.dtype))
            active_exp = active_idx.unsqueeze(-1).expand(-1, -1, C)
            x_spatial_next = torch.scatter(x_grid[:, 1:, :], 1, active_exp, x_act_out)
            x_grid = torch.cat([x_cls_out, x_spatial_next], dim=1)

        i = span_end

    normed = [encoder.norm(x_grid)]
    if return_ee_info:
        ee_info = {
            "attn_counts": attn_counts_runtime,
            "mlp_counts": mlp_counts_runtime,
            "k_keep": k_keep_history,
            "alive_frac": alive_frac_history,
        }
        return normed, aux_logits_out, ee_info
    return normed


def multi_partition_bipartite_merge(
    h_spatial: torch.Tensor,
    s: torch.Tensor,
    keep_B: int = 256,
    merge_ratio: int = 4,
    random_matching: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Performs multi-partition (r:1) bipartite token matching and merging on Set A while
    keeping Set B (complex boundary tokens) unmerged.

    Args:
        h_spatial: (B, N_spatial, C) spatial token representations entering FFN.
        s: (B, N_spatial) standardized spatial autocorrelation score per spatial token.
        keep_B: Number of lowest-scoring (boundary/heterogeneous) tokens kept unmerged (default 256).
        merge_ratio: Compression ratio r for Set A homogeneous background tokens (default 4 for 4:1).
        random_matching: When True (random control ablation), assign source tokens to random
                         Set A anchors instead of cosine-similarity matching.

    Returns:
        h_B: (B, keep_B, C) unmerged Set B boundary tokens.
        h_merged: (B, M_anchors, C) r:1 merged Set A background tokens.
        idx_B: (B, keep_B) spatial grid indices of Set B tokens.
        idx_anchor: (B, M_anchors) spatial grid indices of Set A anchor tokens.
        idx_src: (B, N_src) spatial grid indices of Set A source tokens.
        best_j: (B, N_src) anchor match indices in {0, ..., M_anchors - 1} for each source token.
    """
    B, N_spatial, C = h_spatial.shape
    N_A = N_spatial - keep_B
    # Ensure N_A is strictly divisible by merge_ratio
    N_A = (N_A // merge_ratio) * merge_ratio
    keep_B = N_spatial - N_A
    M_anchors = N_A // merge_ratio
    N_src = N_A - M_anchors

    with torch.no_grad():
        # High autocorrelation = redundant background (Set A); Low = complex boundary (Set B)
        sorted_idx = torch.argsort(s, dim=-1, descending=True)
        idx_A = sorted_idx[:, :N_A]          # (B, N_A) e.g. 768
        idx_B = sorted_idx[:, N_A:]          # (B, keep_B) e.g. 256

        # Multi-partition strided split of Set A into 1 anchor partition and (r - 1) source partitions
        idx_anchor = idx_A[:, 0::merge_ratio]  # (B, M_anchors) e.g. 192
        idx_src = torch.cat(
            [idx_A[:, r::merge_ratio] for r in range(1, merge_ratio)],
            dim=1,
        )  # (B, N_src) e.g. 576

        if random_matching:
            # True random control: pair Set A source tokens to arbitrary Set A anchors
            best_j = torch.randint(0, M_anchors, (B, N_src), device=h_spatial.device)
        else:
            # Cosine similarity matching from N_src source tokens to M_anchors anchor tokens
            h_det = h_spatial.detach()
            anchor_feat = torch.gather(h_det, 1, idx_anchor.unsqueeze(-1).expand(-1, -1, C))
            src_feat = torch.gather(h_det, 1, idx_src.unsqueeze(-1).expand(-1, -1, C))

            src_norm = src_feat / (src_feat.norm(dim=-1, keepdim=True) + 1e-6)
            anchor_norm = anchor_feat / (anchor_feat.norm(dim=-1, keepdim=True) + 1e-6)
            S = torch.bmm(src_norm, anchor_norm.transpose(1, 2))  # (B, N_src, M_anchors)
            best_j = S.argmax(dim=-1)  # (B, N_src)

    # Gather differentiable token features
    h_B = torch.gather(h_spatial, 1, idx_B.unsqueeze(-1).expand(-1, -1, C))
    h_anchor = torch.gather(h_spatial, 1, idx_anchor.unsqueeze(-1).expand(-1, -1, C))
    h_src = torch.gather(h_spatial, 1, idx_src.unsqueeze(-1).expand(-1, -1, C))

    # Count-weighted scatter_add_ of source tokens into matched anchors
    best_j_expanded = best_j.unsqueeze(-1).expand(-1, -1, C)
    counts = torch.ones(B, M_anchors, 1, device=h_spatial.device, dtype=h_spatial.dtype)
    counts.scatter_add_(
        1,
        best_j.unsqueeze(-1),
        torch.ones(B, N_src, 1, device=h_spatial.device, dtype=h_spatial.dtype),
    )

    sum_feat = h_anchor.clone()
    sum_feat.scatter_add_(1, best_j_expanded, h_src)
    h_merged = sum_feat / counts  # (B, M_anchors, C)

    return h_B, h_merged, idx_B, idx_anchor, idx_src, best_j


class SataMultiMergeBlock(nn.Module):
    """
    Wraps a transformer block with Multi-Merge SATA (r:1 Bipartite Token Merging on Set A)
    for the FFN layer while keeping Self-Attention unmerged and 100% frozen.

    Workflow:
      1. Self-Attention: computed over all (1 + N) tokens, capturing global context.
      2. Attention map extraction: head-averaged A_bar in R^{B x N x N}.
      3. Moran's I scoring: separates Set B (keep_B boundary tokens) from Set A (N - keep_B background tokens).
      4. Multi-partition matching & merging: Set A is compressed r:1 into M_anchors tokens.
      5. Heavy FFN + LoRA: executes on (1 + keep_B + M_anchors) tokens (e.g. 449 tokens, -56.2% FFN compute).
      6. Spatial unmerging / broadcast: restores all (1 + N) tokens in exact 32x32 grid positions.
      7. Residual connection & LayerScale: applied to the reconstructed sequence.
    """
    def __init__(
        self,
        block: nn.Module,
        keep_B: int = 256,
        merge_ratio: int = 4,
        scoring: str = "morans_i",
        routing_cache: Optional[dict] = None,
        refresh_routing: bool = True,
    ):
        super().__init__()
        if scoring not in ("morans_i", "random"):
            raise ValueError(f"Unknown SATA scoring mode: {scoring!r}")
        self.block = block
        self.keep_B = keep_B
        self.merge_ratio = merge_ratio
        self.scoring = scoring
        self._routing_cache = routing_cache
        self.refresh_routing = bool(refresh_routing)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            modules = self.__dict__.get("_modules")
            if modules is not None and "block" in modules:
                return getattr(modules["block"], name)
            raise

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        if self.merge_ratio <= 1 or self.keep_B >= x.shape[1] - 1:
            return self.block(x, attn_mask=attn_mask, is_causal=is_causal)

        B, N_total, C = x.shape
        N_spatial = N_total - 1  # 1024 patch tokens (index 1 to 1024)

        # ── 1. Fused Self-Attention (SDPA / FlashAttention preserved) ──────
        x = x + self.block.drop_path1(self.block.ls1(self.block.attn(self.block.norm1(x))))

        # ── 2. 8-Neighbor Spatial Autocorrelation & Unified Routing ────────
        x_spatial_pre = x[:, 1:, :]
        h = self.block.norm2(x)
        h_spatial = h[:, 1:, :]

        plan = (
            None
            if (self._routing_cache is None or self.refresh_routing)
            else self._routing_cache.get("plan")
        )
        if plan is None:
            with torch.no_grad():
                if self.scoring == "morans_i":
                    s = compute_morans_i(x_spatial_pre.detach())  # (B, N_spatial)
                else:
                    B_sz, N_spatial_sz, _ = h_spatial.shape
                    s = torch.randn(B_sz, N_spatial_sz, device=x.device, dtype=h_spatial.dtype)

                full_dst_idx, full_inv_counts, num_reduced_total = build_sata_routing(
                    h_spatial=h_spatial,
                    s=s,
                    keep_B=self.keep_B,
                    merge_ratio=self.merge_ratio,
                    random_matching=(self.scoring == "random"),
                )
            plan = (full_dst_idx, full_inv_counts, num_reduced_total)
            if self._routing_cache is not None:
                self._routing_cache["plan"] = plan
        else:
            full_dst_idx, full_inv_counts, num_reduced_total = plan

        # Fast 1-op count-weighted scatter_add_ merge (CLS at 0, Set B at 1..keep_B, merged Set A at keep_B+1..)
        full_dst_exp = full_dst_idx.unsqueeze(-1).expand(-1, -1, C)
        h_reduced = torch.zeros((B, num_reduced_total, C), device=h.device, dtype=h.dtype)
        h_reduced.scatter_add_(1, full_dst_exp, h)
        h_reduced = h_reduced * full_inv_counts.to(h.dtype)

        # ── 3. Heavy FFN / MLP Execution (with FFN-Only LoRA) ──────────────
        y_reduced = self.block.mlp(h_reduced)

        # ── 4. Fast 1-op Spatial Unmerging / Broadcast via Coalesced Gather ─
        y_full = torch.gather(y_reduced, 1, full_dst_exp)

        # ── 5. Residual Connection & LayerScale ───────────────────────────
        x = x + self.block.drop_path2(self.block.ls2(y_full))
        return x


class SpatialConvAdapter(nn.Module):
    """
    Lightweight 2D spatial convolution adapter for Vision Transformer features (TopoLoRA).

    Architecture:
      1x1 Pointwise Conv (in_channels -> bottleneck) + BN + GELU
      3x3 Depthwise Conv (bottleneck -> bottleneck, groups=bottleneck) + BN + GELU
      1x1 Pointwise Conv (bottleneck -> in_channels) + BN
      Learnable zero-initialized residual scale gamma: x + gamma * adapter(x)
    """
    def __init__(
        self,
        in_channels: int = 1024,
        bottleneck_channels: int = 256,
        init_gamma: float = 0.0,
    ):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Conv2d(in_channels, bottleneck_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_channels),
            nn.GELU(),
            nn.Conv2d(
                bottleneck_channels,
                bottleneck_channels,
                kernel_size=3,
                padding=1,
                groups=bottleneck_channels,
                bias=False,
            ),
            nn.BatchNorm2d(bottleneck_channels),
            nn.GELU(),
            nn.Conv2d(bottleneck_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
        )
        self.gamma = nn.Parameter(torch.tensor(init_gamma))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gamma * self.adapter(x)


class PrithviFCNSataTopoLoRASegmentor(nn.Module):
    """
    Unified Multi-Merge SATA + TopoLoRA Segmentor on Prithvi-EO-2.0-300M:
      1. Self-Attention layers: 100% FROZEN across all 24 blocks (zero LoRA in attn.qkv / attn.proj).
      2. FFN layers: adapted via LoRA (mlp.fc1, mlp.fc2).
      3. Early Blocks (0 .. start_block - 1): unmerged (1,025 tokens) to preserve low-level edge formation.
      4. Middle/Deep Blocks (start_block .. 23): Multi-Merge SATA (keep_B=256 boundary tokens, 4:1 Set A
         background compression -> 449 FFN tokens, saving 56.2% FFN compute in merged blocks).
      5. SpatialConvAdapter: 3x3 depthwise + 1x1 pointwise residual block applied to the unmerged 32x32
         feature map before the FCN decoder to smooth block-level broadcast boundaries.
      6. PrithviFCNDecoder: progressive ConvTranspose2d upsampling to (B, num_classes, 512, 512).
    """
    def __init__(
        self,
        weights_path: str,
        num_classes: int = 2,
        keep_B: int = 256,
        merge_ratio: int = 4,
        start_block: int = 8,
        lora_rank: int = 8,
        lora_alpha: int = 8,
        bottleneck_channels: int = 256,
        randomized: bool = False,
        adaptation: str = "lora",
        scoring: str = "morans_i",
        reuse_routing: bool = False,
        routing_refresh_every: Optional[int] = None,
        persistent_attn_ffn: bool = False,
        freeze_attn_lora: bool = True,
        use_mlerp: bool = False,
        tau_size: float = 0.0,
        proportional_attn: bool = False,
        unmerge_mode: str = "delta",
        use_norm1_for_matching: bool = True,
        enable_early_exit: bool = False,
        exit_blocks: Tuple[int, ...] = (12, 16),
        cbt_alpha: float = 0.94,
        cbt_beta: float = 0.998,
        top_k_context: int = 5,
        min_keep_tokens: int = 128,
        train_min_keep_tokens: int = 256,
        keep_B_ratio: float = 0.25,
        min_keep_B: int = 64,
        ee_warmup_epochs: int = 5,
        batch_compaction_mode: str = "mean",
        **kwargs,
    ):
        super().__init__()
        if routing_refresh_every is not None and routing_refresh_every < 1:
            raise ValueError(f"routing_refresh_every must be >= 1, got {routing_refresh_every}")
        if unmerge_mode not in ("delta", "replace"):
            raise ValueError(f"Unknown unmerge_mode: {unmerge_mode!r}")
        self.keep_B = keep_B
        self.merge_ratio = merge_ratio
        self.start_block = start_block
        self.adaptation = adaptation
        self.scoring = scoring
        self.reuse_routing = bool(reuse_routing)
        self.routing_refresh_every = routing_refresh_every
        self.persistent_attn_ffn = bool(persistent_attn_ffn)
        self.freeze_attn_lora = bool(freeze_attn_lora)
        self.use_mlerp = bool(use_mlerp)
        self.tau_size = float(tau_size)
        self.proportional_attn = bool(proportional_attn)
        self.unmerge_mode = unmerge_mode
        self.use_norm1_for_matching = bool(use_norm1_for_matching)
        self.enable_early_exit = bool(enable_early_exit)
        self.exit_blocks = tuple(int(b) for b in exit_blocks) if self.enable_early_exit else ()
        self.cbt_alpha = float(cbt_alpha)
        self.cbt_beta = float(cbt_beta)
        self.top_k_context = int(top_k_context)
        self.min_keep_tokens = int(min_keep_tokens)
        self.train_min_keep_tokens = int(train_min_keep_tokens)
        self.keep_B_ratio = float(keep_B_ratio)
        self.min_keep_B = int(min_keep_B)
        self.ee_warmup_epochs = int(ee_warmup_epochs)
        self.batch_compaction_mode = str(batch_compaction_mode)
        self.current_epoch = 0
        self.force_exit_eval: Optional[bool] = None
        self.last_aux_logits: List[torch.Tensor] = []
        self.last_spatial_features: Optional[torch.Tensor] = None
        self.last_attn_token_counts: Optional[List[int]] = None
        self.last_mlp_token_counts: Optional[List[int]] = None
        self.last_ee_info: Optional[dict] = None
        if self.enable_early_exit and not self.persistent_attn_ffn:
            raise ValueError("enable_early_exit=True requires persistent_attn_ffn=True")
        use_cache = (
            (not self.persistent_attn_ffn)
            and (
                (routing_refresh_every is not None and routing_refresh_every > 1)
                or (routing_refresh_every is None and self.reuse_routing)
            )
        )
        self._routing_cache: Optional[dict] = {} if use_cache else None

        # ── 1. Load Prithvi backbone ──────────────────────────────────────
        prithvi_mod = _load_prithvi_mae_module()
        PrithviMAE = prithvi_mod.PrithviMAE

        full_model = PrithviMAE(
            img_size          = 512,
            num_frames        = 1,
            patch_size        = (1, 16, 16),
            in_chans          = 6,
            embed_dim         = 1024,
            depth             = 24,
            num_heads         = 16,
            decoder_embed_dim = 512,
            decoder_depth     = 8,
            decoder_num_heads = 16,
            mlp_ratio         = 4.0,
        )

        if not randomized:
            ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
            state_dict = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
            state_dict = {k: v for k, v in state_dict.items() if "pos_embed" not in k}
            missing, unexpected = full_model.load_state_dict(state_dict, strict=False)
            print(f"[Prithvi-SATA-TopoLoRA] Loaded {weights_path}")
            print(f"                        Missing keys  : {len(missing)}")
            print(f"                        Unexpected keys: {len(unexpected)}")
        else:
            print("[Prithvi-SATA-TopoLoRA] Randomized mode — using randomly initialised weights")

        self.encoder = full_model.encoder

        # ── 2. Inject LoRA (FFN-only by default, or Attn+FFN when freeze_attn_lora=False)
        target_modules = (
            ["mlp.fc1", "mlp.fc2"]
            if self.freeze_attn_lora
            else ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]
        )
        lora_cfg = LoraConfig(
            r              = lora_rank,
            lora_alpha     = lora_alpha,
            target_modules = target_modules,
            bias           = "none",
            lora_dropout   = 0.0,
        )
        inject_adapter_in_model(lora_cfg, self.encoder)

        for name, param in self.encoder.named_parameters():
            param.requires_grad = "lora_" in name

        # ── 3. Wrap Blocks >= start_block for FFN-only mode; persistent mode uses unwrapped timm blocks
        num_blocks = len(self.encoder.blocks)
        if not self.persistent_attn_ffn:
            for i in range(self.start_block, num_blocks):
                if self._routing_cache is None:
                    refresh_here = True
                elif self.routing_refresh_every is not None:
                    refresh_here = ((i - self.start_block) % self.routing_refresh_every) == 0
                else:
                    refresh_here = (i == self.start_block)
                self.encoder.blocks[i] = SataMultiMergeBlock(
                    self.encoder.blocks[i],
                    keep_B          = self.keep_B,
                    merge_ratio     = self.merge_ratio,
                    scoring         = self.scoring,
                    routing_cache   = self._routing_cache,
                    refresh_routing = refresh_here,
                )

        # ── 4. Spatial Conv Adapter (Depthwise 3x3 + Pointwise 1x1) ───────
        self.spatial_adapter = SpatialConvAdapter(
            in_channels         = 1024,
            bottleneck_channels = bottleneck_channels,
            init_gamma          = 0.0,
        )

        # ── 5. FCN Decoder ────────────────────────────────────────────────
        self.decoder = PrithviFCNDecoder(in_channels=1024, num_classes=num_classes)

        # ── 6. Optional Span-Boundary Auxiliary Exit Heads (P1 Early Exit)
        if self.enable_early_exit:
            self.aux_heads = nn.ModuleList(
                [
                    SpatialAuxExitHead(1024, bottleneck_channels, num_classes)
                    for _ in self.exit_blocks
                ]
            )
            thresh_vals = [self.cbt_alpha] + [self.cbt_beta] * max(1, num_classes - 1)
            self.register_buffer(
                "cbt_thresholds", torch.tensor(thresh_vals[:num_classes], dtype=torch.float32)
            )
            self.register_buffer(
                "_ee_activated",
                torch.tensor(self.ee_warmup_epochs <= 0, dtype=torch.bool),
            )
        else:
            self.aux_heads = None

        self._print_param_summary()

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)
        if self.enable_early_exit and self.current_epoch >= self.ee_warmup_epochs:
            self._ee_activated.fill_(True)

    def _is_exit_active(self) -> bool:
        if not self.enable_early_exit:
            return False
        if self.force_exit_eval is not None:
            return bool(self.force_exit_eval)
        return bool(self._ee_activated.item()) or (self.current_epoch >= self.ee_warmup_epochs)

    def get_token_counts(
        self, attn_counts_override: Optional[List[int]] = None
    ) -> Tuple[List[int], List[int]]:
        """
        Returns (tokens_per_block, mlp_tokens_per_block) across all 24 blocks
        for exact analytical FLOP calculation.
        """
        if attn_counts_override is not None:
            attn_c = [int(x) for x in attn_counts_override]
            mlp_c = list(attn_c) if self.persistent_attn_ffn else [1025] * len(attn_c)
            return attn_c, mlp_c

        num_blocks = len(self.encoder.blocks)
        N_spatial = 1024
        N_A = ((N_spatial - self.keep_B) // self.merge_ratio) * self.merge_ratio
        keep_B_eff = N_spatial - N_A
        M_anchors = N_A // self.merge_ratio
        merged_tokens = 1 + keep_B_eff + M_anchors  # 1 + 256 + 192 = 449

        mlp_tokens_per_block = [
            1025 if i < self.start_block else merged_tokens
            for i in range(num_blocks)
        ]
        if self.persistent_attn_ffn:
            tokens_per_block = list(mlp_tokens_per_block)
        else:
            tokens_per_block = [1025] * num_blocks
        return tokens_per_block, mlp_tokens_per_block

    def _print_param_summary(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        attn_counts, mlp_counts = self.get_token_counts()
        merged_attn = attn_counts[-1] if attn_counts else 1025
        merged_mlp = mlp_counts[-1] if mlp_counts else 1025
        mode = "Attn+FFN-Persistent" if self.persistent_attn_ffn else "FFN-Only"
        print(
            f"[Prithvi-SATA-TopoLoRA ({mode}) keep_B={self.keep_B} ratio={self.merge_ratio}:1 "
            f"start_block={self.start_block} attn_tokens={merged_attn} ffn_tokens={merged_mlp}] "
            f"Parameters — total: {total:,} | trainable: {trainable:,} ({100 * trainable / total:.2f}%)"
        )

    def fold_lora_for_inference(self) -> "PrithviFCNSataTopoLoRASegmentor":
        """Fold all LoRA adapters (attn.qkv, attn.proj, mlp.fc1, mlp.fc2) into plain nn.Linear layers."""
        for blk in self.encoder.blocks:
            inner = blk.block if isinstance(blk, SataMultiMergeBlock) else blk
            for parent, attr in (
                (inner.attn, "qkv"),
                (inner.attn, "proj"),
                (inner.mlp, "fc1"),
                (inner.mlp, "fc2"),
            ):
                mod = getattr(parent, attr, None)
                if mod is not None and hasattr(mod, "base_layer") and hasattr(mod, "lora_A"):
                    if hasattr(mod, "merge"):
                        mod.merge()
                    base = mod.base_layer
                    plain = nn.Linear(
                        base.in_features,
                        base.out_features,
                        bias=base.bias is not None,
                        device=base.weight.device,
                        dtype=base.weight.dtype,
                    )
                    plain.weight.data.copy_(base.weight.data)
                    if base.bias is not None:
                        plain.bias.data.copy_(base.bias.data)
                    setattr(parent, attr, plain)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 6, 512, 512) normalized satellite image.
        Returns:
            (B, num_classes, 512, 512) segmentation logits.
        """
        self.last_aux_logits = []
        self.last_ee_info = None
        eff_min_keep = (
            max(self.min_keep_tokens, self.train_min_keep_tokens)
            if self.training
            else self.min_keep_tokens
        )
        if self.persistent_attn_ffn:
            cbt_thresh = getattr(self, "cbt_thresholds", None) if self.enable_early_exit else None
            out = forward_features_persistent_sata(
                self.encoder,
                x,
                start_block=self.start_block,
                keep_B=self.keep_B,
                merge_ratio=self.merge_ratio,
                scoring=self.scoring,
                routing_refresh_every=self.routing_refresh_every,
                reuse_routing=self.reuse_routing,
                use_mlerp=self.use_mlerp,
                tau_size=self.tau_size,
                proportional_attn=self.proportional_attn,
                unmerge_mode=self.unmerge_mode,
                use_norm1_for_matching=self.use_norm1_for_matching,
                exit_blocks=self.exit_blocks,
                aux_heads=self.aux_heads,
                cbt_thresholds=cbt_thresh,
                top_k_context=self.top_k_context,
                min_keep_tokens=eff_min_keep,
                keep_B_ratio=self.keep_B_ratio,
                min_keep_B=self.min_keep_B,
                exit_enabled=self._is_exit_active(),
                batch_compaction_mode=self.batch_compaction_mode,
                return_ee_info=self.enable_early_exit,
            )
            if self.enable_early_exit:
                final_feat, aux_logits, ee_info = out
                self.last_aux_logits = aux_logits
                self.last_ee_info = ee_info
                self.last_attn_token_counts = ee_info["attn_counts"]
                self.last_mlp_token_counts = ee_info["mlp_counts"]
            else:
                final_feat = out
        else:
            if self._routing_cache is not None:
                self._routing_cache.clear()
            feats = self.encoder.forward_features(x)
            if self._routing_cache is not None:
                self._routing_cache.clear()
            final_feat = [feats[23]]
        spatial_feat = self.encoder.prepare_features_for_image_model(final_feat)[0]
        refined_feat = self.spatial_adapter(spatial_feat)
        self.last_spatial_features = refined_feat
        return self.decoder(refined_feat)

