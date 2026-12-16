"""
src/models/distill_models.py — Lightweight CNN and depth-distilled Prithvi students.

Provides compact segmentation backbones for inference efficiency comparisons
and teacher-student knowledge distillation from a frozen Prithvi LoRA r=8 teacher:
  1. ResNet18FCNSegmentor: Lightweight ResNet-18 (6-band) + FPN decoder.
  2. PrithviDistilledSegmentor: Depth-pruned Prithvi-EO-2.0 student (e.g. 12 blocks)
     initialized from strided teacher transformer blocks + FCN decoder.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from src.models.adaptation import apply_adaptation
from src.models.prithvi_fcn import PrithviFCNDecoder, _load_prithvi_mae_module


def _make_smooth_conv(channels: int) -> nn.Sequential:
    """Create a 3x3 Conv-BN-ReLU FPN refinement block."""
    return nn.Sequential(
        nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
    )


def _select_teacher_block_indices(student_depth: int, teacher_depth: int = 24) -> List[int]:
    """Select evenly spaced transformer block indices from teacher_depth down to student_depth."""
    if not (1 <= student_depth <= teacher_depth):
        raise ValueError(f"student_depth ({student_depth}) must be in [1, {teacher_depth}]")
    if teacher_depth % student_depth == 0:
        stride = teacher_depth // student_depth
        return [i * stride for i in range(student_depth)]
    if student_depth == 1:
        return [0]
    return [round(i * (teacher_depth - 1) / (student_depth - 1)) for i in range(student_depth)]


def _remap_prithvi_depth_state_dict(
    state_dict: dict,
    student_depth: int,
    teacher_depth: int = 24,
    block_indices: Optional[List[int]] = None,
) -> dict:
    """Remap Prithvi checkpoint block keys to a shallower student depth and drop pos_embed.

    block_indices (optional) names the teacher blocks to keep, in order; the default
    is evenly strided (0, 2, ..., 22 for 24 -> 12).
    """
    if block_indices is None:
        selected = _select_teacher_block_indices(student_depth, teacher_depth)
    else:
        selected = [int(i) for i in block_indices]
        if len(selected) != student_depth:
            raise ValueError(f"block_indices has {len(selected)} entries, expected {student_depth}")
        if len(set(selected)) != len(selected) or not all(0 <= i < teacher_depth for i in selected):
            raise ValueError(f"block_indices must be distinct and in [0, {teacher_depth}): {selected}")
    index_map = {src_idx: dst_idx for dst_idx, src_idx in enumerate(selected)}

    remapped = {}
    for key, val in state_dict.items():
        if "pos_embed" in key:
            continue

        # Encoder block keys look like "encoder.blocks.<idx>.<rest>" or "blocks.<idx>.<rest>"
        matched_block = False
        for prefix in ("encoder.blocks.", "blocks."):
            if key.startswith(prefix):
                rest = key[len(prefix):]
                idx_str, _, tail = rest.partition(".")
                if idx_str.isdigit():
                    matched_block = True
                    src_idx = int(idx_str)
                    if src_idx in index_map:
                        remapped[f"{prefix}{index_map[src_idx]}.{tail}"] = val
                break

        if not matched_block:
            remapped[key] = val

    return remapped


class ResNet18FCNSegmentor(nn.Module):
    """
    Lightweight 6-band ResNet-18 + FPN semantic segmentation model.

    Always initializes with weights=None (offline compute nodes have no hub cache).
    When distill_feat_dim is set, exposes a training-only 1x1 projection from
    the 32x32 P3 FPN stage to `last_spatial_features` so MSE feature distillation
    can match Prithvi's (B, 1024, 32, 32) latent grid without adding inference cost.
    """

    def __init__(
        self,
        in_channels: int = 6,
        num_classes: int = 2,
        fpn_dim: int = 256,
        distill_feat_dim: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        backbone = resnet18(weights=None)
        if in_channels != 3:
            conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            nn.init.kaiming_normal_(conv1.weight, mode="fan_out", nonlinearity="relu")
            backbone.conv1 = conv1

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1  # stride 4  -> 128x128, 64 ch
        self.layer2 = backbone.layer2  # stride 8  ->  64x64, 128 ch
        self.layer3 = backbone.layer3  # stride 16 ->  32x32, 256 ch
        self.layer4 = backbone.layer4  # stride 32 ->  16x16, 512 ch

        self.lat4 = nn.Conv2d(512, fpn_dim, kernel_size=1)
        self.lat3 = nn.Conv2d(256, fpn_dim, kernel_size=1)
        self.lat2 = nn.Conv2d(128, fpn_dim, kernel_size=1)
        self.lat1 = nn.Conv2d(64, fpn_dim, kernel_size=1)

        self.smooth3 = _make_smooth_conv(fpn_dim)
        self.smooth2 = _make_smooth_conv(fpn_dim)
        self.smooth1 = _make_smooth_conv(fpn_dim)

        self.seg_head = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_dim // 2, num_classes, kernel_size=1),
        )

        # Training-only auxiliary projector for 32x32 feature KD (skipped during eval/inference).
        self.feat_proj = (
            nn.Conv2d(fpn_dim, distill_feat_dim, kernel_size=1)
            if distill_feat_dim is not None and distill_feat_dim > 0
            else None
        )
        self.last_spatial_features: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        c1 = self.layer1(s0)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        p4 = self.lat4(c4)
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        p1 = self.smooth1(self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False))

        if self.training and self.feat_proj is not None:
            self.last_spatial_features = self.feat_proj(p3)
        else:
            self.last_spatial_features = None

        logits_low = self.seg_head(p1)
        return F.interpolate(logits_low, size=x.shape[-2:], mode="bilinear", align_corners=False)


class PrithviDistilledSegmentor(nn.Module):
    """
    Depth-pruned Prithvi-EO-2.0 segmentation student + PrithviFCNDecoder.

    Builds a `student_depth`-block PrithviViT encoder (e.g., 12 blocks vs 24 in
    Prithvi-300M), initializes it from evenly strided blocks of the pretrained
    Prithvi checkpoint, and stores the (B, 1024, 32, 32) spatial feature map in
    `last_spatial_features` for direct MSE distillation against the 24L teacher.
    """

    EMBED_DIM = 1024

    def __init__(
        self,
        weights_path: str = "",
        student_depth: int = 12,
        num_classes: int = 2,
        adaptation: str = "full_ft",
        randomized: bool = False,
        lora_rank: int = 8,
        lora_alpha: int = 8,
        unfreeze_norm: bool = False,
        block_indices: Optional[List[int]] = None,
        img_size: int = 512,
        **kwargs,
    ):
        super().__init__()
        self.student_depth = int(student_depth)
        self.img_size = int(img_size)
        self.block_indices = list(block_indices) if block_indices is not None else None
        self.adaptation = adaptation

        prithvi_mod = _load_prithvi_mae_module()
        full_model = prithvi_mod.PrithviMAE(
            img_size=self.img_size,
            num_frames=1,
            patch_size=(1, 16, 16),
            in_chans=6,
            embed_dim=self.EMBED_DIM,
            depth=self.student_depth,
            num_heads=16,
            decoder_embed_dim=512,
            decoder_depth=8,
            decoder_num_heads=16,
            mlp_ratio=4.0,
        )

        if weights_path and not randomized:
            ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
            state_dict = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
            remapped = _remap_prithvi_depth_state_dict(
                state_dict, student_depth=self.student_depth, block_indices=self.block_indices,
            )
            missing, unexpected = full_model.load_state_dict(remapped, strict=False)
            print(
                f"[Prithvi-Distill-{self.student_depth}L] Loaded blocks "
                f"{self.block_indices or _select_teacher_block_indices(self.student_depth)} from {weights_path} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})"
            )
        else:
            print(f"[Prithvi-Distill-{self.student_depth}L] Randomized initialization")

        self.encoder = full_model.encoder
        apply_adaptation(self.encoder, adaptation, lora_rank=lora_rank, lora_alpha=lora_alpha)
        if unfreeze_norm:
            for mod in self.encoder.modules():
                if isinstance(mod, nn.LayerNorm):
                    for prm in mod.parameters():
                        prm.requires_grad = True
        self.decoder = PrithviFCNDecoder(in_channels=self.EMBED_DIM, num_classes=num_classes,
                                         output_size=self.img_size)
        self.last_spatial_features: Optional[torch.Tensor] = None
        self.last_block_features: Optional[List[torch.Tensor]] = None

    def get_token_counts(self) -> Tuple[List[int], List[int]]:
        """Return per-block (attention, mlp) token counts for analytical GFLOP calculation."""
        counts = [(self.img_size // 16) ** 2 + 1] * self.student_depth
        return counts, counts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder.forward_features(x)
        spatial = self.encoder.prepare_features_for_image_model([feats[-1]])[0]
        self.last_spatial_features = spatial
        # Per-block token outputs [B, 1+N, C] for multi-stage feature KD (training only).
        self.last_block_features = feats if self.training else None
        return self.decoder(spatial)

