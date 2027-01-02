"""
src/models/cts_prithvi.py — Content-aware Token Sharing (CTS, CVPR 2023) on Prithvi-EO-2.0-300M.

Reference:
    Chenyang Lu, Daan de Geus, Gijs Dubbelman.
    "Content-aware Token Sharing for Efficient Semantic Segmentation with Vision Transformers."
    CVPR 2023 (arXiv:2306.02095v1).

Implements:
    - CTSPolicyNet: EfficientNet-Lite0 (in_chans=6, stride 32) + 1x1 conv binary classifier
      predicting whether each 32x32 superpatch (2x2 ViT patches) contains a single semantic class.
    - PrithviFCNCTSSegmentor: Wraps unmodified 24-block Prithvi-EO-2.0-300M (+ LoRA r=8)
      with vectorized token sharing t_s before Block 0 and token unsharing t_u after Block 23
      before PrithviFCNDecoder (matching CTS Fig. 3b / Eq. 2).
"""

from __future__ import annotations

from pathlib import Path
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from peft import LoraConfig, inject_adapter_in_model

from src.models.prithvi_fcn import PrithviFCNDecoder, _load_prithvi_mae_module


def compute_superpatch_targets(mask: torch.Tensor, superpatch_size: int = 32) -> torch.Tensor:
    """
    Generate binary class-agnostic CTS policy targets from segmentation masks.

    Args:
        mask: (B, H, W) integer mask tensor (e.g. H=W=512).
        superpatch_size: pixel size of a 2x2 patch superpatch (default 32 for 16x16 ViT patches).

    Returns:
        target: (B, H//superpatch_size, W//superpatch_size) long tensor where
                1 = single semantic class (can share a token),
                0 = multiple semantic classes (boundary superpatch; keep fine tokens).
    """
    B, H, W = mask.shape
    gh = H // superpatch_size
    gw = W // superpatch_size
    sp = (
        mask.view(B, gh, superpatch_size, gw, superpatch_size)
        .permute(0, 1, 3, 2, 4)
        .reshape(B, gh, gw, superpatch_size * superpatch_size)
    )
    return (sp.min(dim=-1).values == sp.max(dim=-1).values).long()


class CTSPolicyNet(nn.Module):
    """
    Lightweight class-agnostic CTS PolicyNet (Sec. 3.3 & Appendix A.1).
    Default backbone: EfficientNet-Lite0 (stride 32 -> 16x16 grid on 512x512 input).
    Channel 1 = single-class superpatch (share), Channel 0 = multi-class superpatch (keep fine).
    """

    def __init__(
        self,
        in_chans: int = 6,
        arch: str = "efficientnet_lite0",
        pretrained: bool = True,
    ):
        super().__init__()
        self.arch = arch
        self.in_chans = in_chans
        self.backbone = timm.create_model(
            arch,
            pretrained=pretrained,
            in_chans=in_chans,
            features_only=True,
            out_indices=(-1,),
        )
        feat_ch = self.backbone.feature_info.channels()[-1]
        self.head = nn.Conv2d(feat_ch, 2, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)[-1]   # (B, 320, 16, 16) for 512x512 input
        return self.head(feat)        # (B, 2, 16, 16)


class PrithviFCNCTSSegmentor(nn.Module):
    """
    Prithvi-EO-2.0-300M + FCN Decoder with Content-aware Token Sharing (CTS).

    Superpatch layout on 512x512 input (patch_size=16 -> 32x32 fine patches -> 16x16=256 superpatches):
        S shared superpatches  -> S tokens
        (256 - S) unshared     -> 4 * (256 - S) fine tokens
        Total spatial tokens M = 1024 - 3 * S  (+ 1 [CLS] token = M + 1)
    """

    def __init__(
        self,
        weights_path: str,
        policy_ckpt_path: str | None = None,
        num_shared_superpatches: int = 103,
        num_classes: int = 2,
        adaptation: str = "lora",
        lora_rank: int = 8,
        lora_alpha: int = 8,
        unshare_mode: str = "bilinear",
        policy_arch: str = "efficientnet_lite0",
        policy_pretrained: bool = False,
        random_policy: bool = False,
        freeze_policy: bool = True,
        randomized: bool = False,
        img_size: int = 512,
    ):
        super().__init__()

        self.img_size = int(img_size)
        if self.img_size % 32 != 0:
            raise ValueError(f"img_size must be divisible by 32 (2x2 of 16x16 patches), got {self.img_size}")
        self.grid_size = self.img_size // 16              # 32 for 512, 16 for 256
        self.sp_grid = self.grid_size // 2                # 16 for 512,  8 for 256
        self.num_patches = self.grid_size * self.grid_size          # 1024 for 512, 256 for 256
        self.num_superpatches = self.sp_grid * self.sp_grid         # 256 for 512,   64 for 256

        if not (0 <= num_shared_superpatches <= self.num_superpatches):
            raise ValueError(
                f"num_shared_superpatches must be in [0, {self.num_superpatches}] "
                f"for img_size={self.img_size}, got {num_shared_superpatches}"
            )
        if unshare_mode not in ("bilinear", "repeat"):
            raise ValueError(f"unshare_mode must be 'bilinear' or 'repeat', got {unshare_mode}")

        self.num_shared_superpatches = int(num_shared_superpatches)
        self.num_spatial_tokens = self.num_patches - 3 * self.num_shared_superpatches
        self.unshare_mode = unshare_mode
        self.random_policy = bool(random_policy)
        self.freeze_policy = bool(freeze_policy)

        # ── 1. Load Prithvi-EO-2.0-300M backbone ──────────────────────────
        prithvi_mod = _load_prithvi_mae_module()
        PrithviMAE = prithvi_mod.PrithviMAE

        full_model = PrithviMAE(
            img_size=self.img_size,
            num_frames=1,
            patch_size=(1, 16, 16),
            in_chans=6,
            embed_dim=1024,
            depth=24,
            num_heads=16,
            decoder_embed_dim=512,
            decoder_depth=8,
            decoder_num_heads=16,
            mlp_ratio=4.0,
        )

        if not randomized and weights_path:
            ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
            state_dict = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
            state_dict = {k: v for k, v in state_dict.items() if "pos_embed" not in k}
            missing, unexpected = full_model.load_state_dict(state_dict, strict=False)
            print(f"[Prithvi-CTS] Loaded {weights_path} (missing={len(missing)}, unexpected={len(unexpected)})")
        else:
            print("[Prithvi-CTS] Randomized mode — using randomly initialised weights")

        self.encoder = full_model.encoder

        # ── 2. Adaptation strategy ────────────────────────────────────────
        if adaptation == "lora":
            lora_cfg = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                target_modules=["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"],
                bias="none",
                lora_dropout=0.0,
            )
            inject_adapter_in_model(lora_cfg, self.encoder)
            for name, param in self.encoder.named_parameters():
                param.requires_grad = "lora_" in name
        elif adaptation == "full_ft":
            for param in self.encoder.parameters():
                param.requires_grad = True
        elif adaptation == "linear_probe":
            for param in self.encoder.parameters():
                param.requires_grad = False
        else:
            raise ValueError(f"Unknown adaptation strategy: {adaptation}")

        # ── 3. CTS PolicyNet (Stage-1 pretrained, frozen by default) ──────
        self.policy_net: CTSPolicyNet | None = None
        if self.num_shared_superpatches > 0 and not self.random_policy:
            self.policy_net = CTSPolicyNet(
                in_chans=6,
                arch=policy_arch,
                pretrained=policy_pretrained and not randomized and not bool(policy_ckpt_path),
            )
            if policy_ckpt_path:
                ckpt_p = Path(policy_ckpt_path)
                if not ckpt_p.exists():
                    raise FileNotFoundError(f"CTS policy checkpoint not found: {policy_ckpt_path}")
                p_ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                p_sd = p_ckpt.get("model_state_dict", p_ckpt.get("state_dict", p_ckpt))
                self.policy_net.load_state_dict(p_sd, strict=True)
                print(f"[Prithvi-CTS] Loaded PolicyNet checkpoint: {policy_ckpt_path}")

            if self.freeze_policy:
                for p in self.policy_net.parameters():
                    p.requires_grad = False
                self.policy_net.eval()

        # ── 4. FCN Decoder ────────────────────────────────────────────────
        self.decoder = PrithviFCNDecoder(
            in_channels=1024, num_classes=num_classes, output_size=self.img_size
        )

        self._print_param_summary()

    def train(self, mode: bool = True) -> "PrithviFCNCTSSegmentor":
        super().train(mode)
        # Keep frozen PolicyNet in eval() so BatchNorm running stats never drift during Stage 2
        if self.freeze_policy and self.policy_net is not None:
            self.policy_net.eval()
        return self

    def get_token_counts(self) -> tuple[list[int], list[int]]:
        """Return per-block token counts (incl. [CLS]) for src/utils/flops.py."""
        n_tok = self.num_spatial_tokens + 1
        return [n_tok] * len(self.encoder.blocks), [n_tok] * len(self.encoder.blocks)

    def _print_param_summary(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(
            f"[Prithvi-CTS S={self.num_shared_superpatches} M={self.num_spatial_tokens} "
            f"unshare={self.unshare_mode}] Parameters — total: {total:,} | "
            f"trainable: {trainable:,} ({100.0 * trainable / total:.2f}%)"
        )

    def fold_lora_for_inference(self) -> "PrithviFCNCTSSegmentor":
        """Fold all LoRA adapters (attn.qkv, attn.proj, mlp.fc1, mlp.fc2) into plain nn.Linear layers."""
        for blk in self.encoder.blocks:
            for parent, attr in (
                (blk.attn, "qkv"),
                (blk.attn, "proj"),
                (blk.mlp, "fc1"),
                (blk.mlp, "fc2"),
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

    def _get_policy_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Return (B, num_superpatches) single-class superpatch scores."""
        B = x.shape[0]
        if self.random_policy or self.policy_net is None:
            return torch.rand(B, self.num_superpatches, device=x.device, dtype=torch.float32)
        if self.freeze_policy:
            with torch.no_grad():
                logits = self.policy_net(x)
        else:
            logits = self.policy_net(x)
        return torch.softmax(logits, dim=1)[:, 1].flatten(1)  # (B, num_superpatches)

    def _token_share(
        self,
        x: torch.Tensor,
        scores: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Vectorized CTS token sharing t_s(x, P).

        Returns:
            tokens: (B, M + 1, D) sequence with [CLS] prepended.
            shared_idx: (B, S) superpatch indices chosen to share a token.
            unshared_idx: (B, num_superpatches - S) superpatch indices kept at fine resolution.
        """
        B = x.shape[0]
        S = self.num_shared_superpatches
        G = self.sp_grid
        N_sp = self.num_superpatches
        half_res = self.img_size // 2
        pos_embed = self.encoder.pos_embed  # (1, num_patches + 1, D)
        D = pos_embed.shape[-1]

        pos_fine_sp = (
            pos_embed[:, 1:, :]
            .reshape(1, G, 2, G, 2, D)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(1, N_sp, 4, D)
        )
        pos_shared_sp = pos_fine_sp.mean(dim=2)  # (1, N_sp, D)

        cls_token = (self.encoder.cls_token + pos_embed[:, :1, :]).expand(B, -1, -1)

        if S == N_sp:
            x_down = F.interpolate(x, size=(half_res, half_res), mode="bilinear", align_corners=False)
            tok_shared = self.encoder.patch_embed(x_down.unsqueeze(2)) + pos_shared_sp
            tokens = torch.cat([cls_token, tok_shared], dim=1)
            shared_idx = torch.arange(N_sp, device=x.device).unsqueeze(0).expand(B, -1)
            unshared_idx = torch.empty((B, 0), device=x.device, dtype=torch.long)
            return tokens, shared_idx, unshared_idx

        # Dual-scale patch embedding (CTS Sec. 3.2)
        tok_fine = self.encoder.patch_embed(x.unsqueeze(2))  # (B, num_patches, D)
        tok_fine_sp = (
            tok_fine.reshape(B, G, 2, G, 2, D)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(B, N_sp, 4, D)
            + pos_fine_sp
        )

        x_down = F.interpolate(x, size=(half_res, half_res), mode="bilinear", align_corners=False)
        tok_shared_sp = self.encoder.patch_embed(x_down.unsqueeze(2)) + pos_shared_sp  # (B, N_sp, D)

        order = torch.argsort(scores, dim=1, descending=True)  # (B, N_sp)
        shared_idx = order[:, :S]                              # (B, S)
        unshared_idx = order[:, S:]                            # (B, N_sp - S)

        shared_tok = torch.gather(
            tok_shared_sp, 1, shared_idx.unsqueeze(-1).expand(-1, -1, D)
        )  # (B, S, D)

        unshared_tok = torch.gather(
            tok_fine_sp, 1, unshared_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 4, D)
        ).reshape(B, 4 * (N_sp - S), D)

        tokens = torch.cat([cls_token, shared_tok, unshared_tok], dim=1)  # (B, M + 1, D)
        return tokens, shared_idx, unshared_idx

    def _token_unshare(
        self,
        tokens: torch.Tensor,
        shared_idx: torch.Tensor,
        unshared_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Vectorized CTS token unsharing t_u(L', P) -> spatial feature map (B, D, grid_size, grid_size).
        """
        B = tokens.shape[0]
        D = tokens.shape[-1]
        S = self.num_shared_superpatches
        G = self.sp_grid
        N_sp = self.num_superpatches
        grid_sz = self.grid_size
        y = tokens[:, 1:, :]  # drop [CLS] -> (B, M, D)

        if S == N_sp:
            coarse_2d = y.transpose(1, 2).reshape(B, D, G, G)
            if self.unshare_mode == "bilinear":
                return F.interpolate(coarse_2d, size=(grid_sz, grid_sz), mode="bilinear", align_corners=False)
            return F.interpolate(coarse_2d, size=(grid_sz, grid_sz), mode="nearest")

        out_shared = y[:, :S, :]                                # (B, S, D)
        out_unshared = y[:, S:, :].reshape(B, N_sp - S, 4, D)   # (B, N_sp - S, 4, D)

        if self.unshare_mode == "repeat":
            grid = torch.zeros((B, N_sp, 4, D), device=y.device, dtype=y.dtype)
            grid = grid.scatter(
                1,
                shared_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 4, D),
                out_shared.unsqueeze(2).expand(-1, -1, 4, -1),
            )
            grid = grid.scatter(
                1,
                unshared_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 4, D),
                out_unshared,
            )
        else:
            # Zero-bleed grid-level bilinear upsampling:
            # Fill all N_sp coarse GxG slots (shared tokens + 2x2 mean of unshared fine tokens)
            # so boundary-adjacent shared tokens never interpolate against zeros, then overwrite
            # the unshared 2x2 slots with their exact fine tokens.
            coarse = torch.zeros((B, N_sp, D), device=y.device, dtype=y.dtype)
            coarse = coarse.scatter(1, shared_idx.unsqueeze(-1).expand(-1, -1, D), out_shared)
            coarse = coarse.scatter(
                1, unshared_idx.unsqueeze(-1).expand(-1, -1, D), out_unshared.mean(dim=2)
            )
            coarse_2d = coarse.transpose(1, 2).reshape(B, D, G, G)
            up_2d = F.interpolate(coarse_2d, size=(grid_sz, grid_sz), mode="bilinear", align_corners=False)
            grid = (
                up_2d.reshape(B, D, G, 2, G, 2)
                .permute(0, 2, 4, 3, 5, 1)
                .reshape(B, N_sp, 4, D)
            )
            grid = grid.scatter(
                1,
                unshared_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 4, D),
                out_unshared,
            )

        spatial_feat = (
            grid.reshape(B, G, G, 2, 2, D)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(B, D, grid_sz, grid_sz)
        )
        return spatial_feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 6, 512, 512) normalized satellite image.
        Returns:
            (B, num_classes, 512, 512) segmentation logits.
        """
        if self.num_shared_superpatches == 0:
            feats = self.encoder.forward_features(x)
            spatial_feat = self.encoder.prepare_features_for_image_model([feats[-1]])[0]
            return self.decoder(spatial_feat)

        scores = self._get_policy_scores(x)
        tokens, shared_idx, unshared_idx = self._token_share(x, scores)

        for blk in self.encoder.blocks:
            tokens = blk(tokens)
        tokens = self.encoder.norm(tokens)

        spatial_feat = self._token_unshare(tokens, shared_idx, unshared_idx)
        return self.decoder(spatial_feat)

    @torch.no_grad()
    def forward_with_stage_timings(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Run a single forward pass with CUDA-event stage timing breakdown (in ms for the batch).
        Intended for scripts/benchmark_latency.py itemized overhead reporting.
        """
        use_cuda = x.is_cuda

        def _evt():
            if use_cuda:
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                return e
            return time.perf_counter()

        def _ms(e0, e1):
            if use_cuda:
                return float(e0.elapsed_time(e1))
            return float((e1 - e0) * 1000.0)

        t0 = _evt()
        scores = self._get_policy_scores(x)
        t1 = _evt()
        tokens, shared_idx, unshared_idx = self._token_share(x, scores)
        t2 = _evt()
        for blk in self.encoder.blocks:
            tokens = blk(tokens)
        tokens = self.encoder.norm(tokens)
        t3 = _evt()
        spatial_feat = self._token_unshare(tokens, shared_idx, unshared_idx)
        t4 = _evt()
        logits = self.decoder(spatial_feat)
        t5 = _evt()

        if use_cuda:
            torch.cuda.synchronize()

        return logits, {
            "policy_net_ms": _ms(t0, t1),
            "token_share_ms": _ms(t1, t2),
            "vit_24l_ms": _ms(t2, t3),
            "token_unshare_ms": _ms(t3, t4),
            "decoder_ms": _ms(t4, t5),
        }
