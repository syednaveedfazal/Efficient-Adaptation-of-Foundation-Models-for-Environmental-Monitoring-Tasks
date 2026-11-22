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


def compute_morans_i(
    h_spatial: torch.Tensor,
    grid_size: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """
    Computes 8-neighbor multi-channel spatial autocorrelation (Local Moran's I cosine form)
    directly on the 2D patch grid without extracting explicit (N, N) attention maps.

    Using full D-dimensional L2-normalized pre-LayerNorm features over the 3x3 Moore
    neighborhood preserves FlashAttention (SDPA) and avoids LayerNorm channel-mean collapse
    and minority-class magnitude bias.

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

    # L2-normalize across all D channels and reshape to (B, D, H, W)
    u = F.normalize(h_spatial.float(), p=2, dim=-1)
    u_grid = u.transpose(1, 2).reshape(B, D, H, W)

    # Exact 8-neighbor spatial lag (3x3 Moore window excluding center token)
    sum_3x3 = F.avg_pool2d(u_grid, kernel_size=3, stride=1, padding=1, divisor_override=1)
    ones = torch.ones((1, 1, H, W), device=u_grid.device, dtype=u_grid.dtype)
    nbr_count = F.avg_pool2d(ones, kernel_size=3, stride=1, padding=1, divisor_override=1) - 1.0
    u_lag = (sum_3x3 - u_grid) / nbr_count

    # Mean cosine similarity between each token and its 8 immediate spatial neighbors
    I_val = (u_grid * u_lag).sum(dim=1).reshape(B, N)

    # Standardize across spatial tokens per image
    s = (I_val - I_val.mean(dim=-1, keepdim=True)) / (I_val.std(dim=-1, keepdim=True) + 1e-6)
    return s.to(h_spatial.dtype)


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
    ):
        super().__init__()
        if scoring not in ("morans_i", "random"):
            raise ValueError(f"Unknown SATA scoring mode: {scoring!r}")
        self.block = block
        self.keep_B = keep_B
        self.merge_ratio = merge_ratio
        self.scoring = scoring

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

        # ── 2. 8-Neighbor Spatial Autocorrelation & Multi-Partition Merging ─
        x_spatial_pre = x[:, 1:, :]
        h = self.block.norm2(x)
        h_cls = h[:, :1, :]
        h_spatial = h[:, 1:, :]

        with torch.no_grad():
            if self.scoring == "morans_i":
                s = compute_morans_i(x_spatial_pre.detach())  # (B, N_spatial)
            else:
                B_sz, N_spatial, _ = h_spatial.shape
                s = torch.randn(B_sz, N_spatial, device=x.device, dtype=h_spatial.dtype)

        h_B, h_merged, idx_B, idx_anchor, idx_src, best_j = multi_partition_bipartite_merge(
            h_spatial=h_spatial,
            s=s,
            keep_B=self.keep_B,
            merge_ratio=self.merge_ratio,
            random_matching=(self.scoring == "random"),
        )

        # Assemble compressed sequence entering FFN: [CLS, Set B, Merged Set A]
        h_reduced = torch.cat([h_cls, h_B, h_merged], dim=1)  # (B, 1 + keep_B + M_anchors, C)

        # ── 3. Heavy FFN / MLP Execution (with FFN-Only LoRA) ──────────────
        y_reduced = self.block.mlp(h_reduced)

        # ── 4. Spatial Unmerging / Feature Broadcast ───────────────────────
        num_B = h_B.shape[1]
        y_cls = y_reduced[:, :1, :]
        y_B = y_reduced[:, 1 : 1 + num_B, :]
        y_merged = y_reduced[:, 1 + num_B :, :]  # (B, M_anchors, C)

        # Broadcast anchor FFN outputs to matched source tokens
        best_j_expanded = best_j.unsqueeze(-1).expand(-1, -1, C)
        y_anchor = y_merged
        y_src = torch.gather(y_merged, 1, best_j_expanded)

        # Reconstruct full spatial feature map (B, N_spatial, C)
        y_spatial = torch.zeros(B, N_spatial, C, device=x.device, dtype=y_reduced.dtype)
        y_spatial.scatter_(1, idx_B.unsqueeze(-1).expand(-1, -1, C), y_B)
        y_spatial.scatter_(1, idx_anchor.unsqueeze(-1).expand(-1, -1, C), y_anchor)
        y_spatial.scatter_(1, idx_src.unsqueeze(-1).expand(-1, -1, C), y_src)

        y_full = torch.cat([y_cls, y_spatial], dim=1)  # (B, N_total, C)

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
        **kwargs,
    ):
        super().__init__()
        self.keep_B = keep_B
        self.merge_ratio = merge_ratio
        self.start_block = start_block
        self.adaptation = adaptation
        self.scoring = scoring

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

        # ── 2. Inject LoRA strictly into FFN layers (Attention remains 100% FROZEN)
        lora_cfg = LoraConfig(
            r              = lora_rank,
            lora_alpha     = lora_alpha,
            target_modules = ["mlp.fc1", "mlp.fc2"],
            bias           = "none",
            lora_dropout   = 0.0,
        )
        inject_adapter_in_model(lora_cfg, self.encoder)

        for name, param in self.encoder.named_parameters():
            param.requires_grad = "lora_" in name

        # ── 3. Wrap Blocks >= start_block with Multi-Merge SATA ───────────
        num_blocks = len(self.encoder.blocks)
        for i in range(self.start_block, num_blocks):
            self.encoder.blocks[i] = SataMultiMergeBlock(
                self.encoder.blocks[i],
                keep_B      = self.keep_B,
                merge_ratio = self.merge_ratio,
                scoring     = self.scoring,
            )

        # ── 4. Spatial Conv Adapter (Depthwise 3x3 + Pointwise 1x1) ───────
        self.spatial_adapter = SpatialConvAdapter(
            in_channels         = 1024,
            bottleneck_channels = bottleneck_channels,
            init_gamma          = 0.0,
        )

        # ── 5. FCN Decoder ────────────────────────────────────────────────
        self.decoder = PrithviFCNDecoder(in_channels=1024, num_classes=num_classes)

        self._print_param_summary()

    def get_token_counts(self) -> Tuple[List[int], List[int]]:
        """
        Returns (tokens_per_block, mlp_tokens_per_block) across all 24 blocks
        for exact analytical FLOP calculation.
        """
        num_blocks = len(self.encoder.blocks)
        tokens_per_block = [1025] * num_blocks

        N_spatial = 1024
        N_A = ((N_spatial - self.keep_B) // self.merge_ratio) * self.merge_ratio
        keep_B_eff = N_spatial - N_A
        M_anchors = N_A // self.merge_ratio
        merged_mlp_tokens = 1 + keep_B_eff + M_anchors  # 1 + 256 + 192 = 449

        mlp_tokens_per_block = [
            1025 if i < self.start_block else merged_mlp_tokens
            for i in range(num_blocks)
        ]
        return tokens_per_block, mlp_tokens_per_block

    def _print_param_summary(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        _, mlp_counts = self.get_token_counts()
        merged_tokens = mlp_counts[-1] if mlp_counts else 1025
        print(
            f"[Prithvi-SATA-TopoLoRA keep_B={self.keep_B} ratio={self.merge_ratio}:1 "
            f"start_block={self.start_block} ffn_tokens={merged_tokens}] "
            f"Parameters — total: {total:,} | trainable: {trainable:,} ({100 * trainable / total:.2f}%)"
        )

    def fold_lora_for_inference(self) -> "PrithviFCNSataTopoLoRASegmentor":
        """Fold FFN LoRA adapters (W' = W + (alpha/r) B A) into plain nn.Linear layers for deployment."""
        for blk in self.encoder.blocks:
            inner = blk.block if isinstance(blk, SataMultiMergeBlock) else blk
            for attr in ("fc1", "fc2"):
                mod = getattr(inner.mlp, attr, None)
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
                    setattr(inner.mlp, attr, plain)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 6, 512, 512) normalized satellite image.
        Returns:
            (B, num_classes, 512, 512) segmentation logits.
        """
        feats = self.encoder.forward_features(x)
        final_feat = [feats[23]]
        spatial_feat = self.encoder.prepare_features_for_image_model(final_feat)[0]
        refined_feat = self.spatial_adapter(spatial_feat)
        return self.decoder(refined_feat)

