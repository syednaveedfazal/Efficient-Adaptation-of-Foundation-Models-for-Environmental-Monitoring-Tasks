"""
src/models/depth_merge.py — First-k truncated Prithvi-EO-2.0 + optional Exp 1B token merging.

`PrithviFirstKSegmentor` keeps encoder blocks 0 … k−1 of a pretrained Prithvi backbone,
applies the given adaptation (LoRA on attn.qkv / attn.proj / mlp.fc1 / mlp.fc2, optionally
unfrozen LayerNorms), and feeds the final-norm output of block k−1 to the standard FCN head.
With k = 12, lora_rank = 32, unfreeze_norm = True it is exactly the 12-layer study's
`kd_s3_first12_nokd` model (same keys, same forward), so its checkpoints load unchanged.

Merging reuses the Exp 1B Step 2 forward `forward_features_persistent_sata` unchanged
(persistent attention + FFN compression, keep_B = 256, 4:1 merge ratio, MLERP max-norm
interpolation, delta-residual unmerging, norm1 matching features, Moran's-I scoring);
only *where* it starts and how often routing refreshes depend on the schedule:

    none   no merging
    late   start at block 8 (same absolute blocks as Exp 1B), refresh every 4
    mid    start at round(k/3), refresh every 4
    dense  start at round(k/3), refresh every 2

Tokens are always unmerged back to the full 32×32 grid (+ CLS) before the head.
The first-k recipe already trains the attention LoRA (qkv/proj), which is the LoRA Exp 1B
unfreezes, so merging adds no trainable parameters. Exp 1B's SpatialConvAdapter is not
part of this model (spatial_adapter is not supported here on purpose: it would change the
trainable set relative to the unmerged first-k recipe).

`backbone` selects the pretrained weights: prithvi_eo_v2_300m (default) or
prithvi_eo_v2_100m_tl (TerraTorch name `prithvi_eo_v2_100_tl`; temporal/location
coordinate encodings are disabled because the burn-scar tiles carry no coordinates).
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from src.models.adaptation import apply_adaptation
from src.models.distill_models import _remap_prithvi_depth_state_dict
from src.models.prithvi_fcn import PrithviFCNDecoder, _load_prithvi_mae_module
from src.models.sata_topolora import forward_features_persistent_sata

BACKBONES = {
    "prithvi_eo_v2_300m": dict(embed_dim=1024, depth=24, num_heads=16),
    "prithvi_eo_v2_100m_tl": dict(embed_dim=768, depth=12, num_heads=12),
}
MERGE_SCHEDULES = ("none", "late", "mid", "dense")
N_SPATIAL = 1024  # 32 × 32 patches at 512 × 512 / 16


def merge_plan(k: int, schedule: str) -> Optional[Tuple[int, int]]:
    """(start_block, refresh_every) for a schedule on a k-block encoder; None = no merging."""
    if schedule not in MERGE_SCHEDULES:
        raise ValueError(f"merge_schedule must be one of {MERGE_SCHEDULES}, got {schedule!r}")
    if schedule == "none":
        return None
    if schedule == "late":
        start, every = 8, 4
    else:
        start, every = int(round(k / 3)), (4 if schedule == "mid" else 2)
    if start >= k:
        return None  # e.g. `late` on k <= 8: nothing left to merge
    return start, every


def refresh_blocks(k: int, schedule: str) -> List[int]:
    """Blocks at which routing is (re)computed: the first block of every merge span."""
    plan = merge_plan(k, schedule)
    if plan is None:
        return []
    start, every = plan
    return list(range(start, k, every))


def fold_lora(module: nn.Module) -> nn.Module:
    """Fold every peft LoRA Linear in `module` into a plain nn.Linear (in place)."""
    targets = [
        (name, mod) for name, mod in module.named_modules()
        if hasattr(mod, "base_layer") and hasattr(mod, "lora_A")
    ]
    for name, mod in targets:
        mod.merge()
        base = mod.base_layer
        plain = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None,
                          device=base.weight.device, dtype=base.weight.dtype)
        plain.weight.data.copy_(base.weight.data)
        if base.bias is not None:
            plain.bias.data.copy_(base.bias.data)
        parent_name, _, attr = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, attr, plain)
    return module


def count_lora_modules(module: nn.Module) -> int:
    """Modules that are (or belong to) peft LoRA layers."""
    return sum(
        1 for _, m in module.named_modules()
        if hasattr(m, "lora_A") or type(m).__module__.startswith("peft")
    )


class PrithviFirstKSegmentor(nn.Module):
    def __init__(
        self,
        weights_path: str = "models/pretrained/prithvi/Prithvi_EO_V2_300M.pt",
        k: int = 12,
        encoder_blocks: str = "first_k",
        backbone: str = "prithvi_eo_v2_300m",
        num_classes: int = 2,
        adaptation: str = "lora",
        lora_rank: int = 32,
        lora_alpha: int = 32,
        unfreeze_norm: bool = True,
        merge_schedule: str = "none",
        keep_B: int = 256,
        merge_ratio: int = 4,
        scoring: str = "morans_i",
        use_mlerp: bool = True,
        tau_size: float = 0.0,
        proportional_attn: bool = False,
        unmerge_mode: str = "delta",
        use_norm1_for_matching: bool = True,
        **kwargs,
    ):
        super().__init__()
        if encoder_blocks != "first_k":
            raise ValueError(f"encoder_blocks must be 'first_k', got {encoder_blocks!r}")
        if backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {list(BACKBONES)}, got {backbone!r}")
        spec = BACKBONES[backbone]
        full_depth = spec["depth"]
        if not 1 <= int(k) <= full_depth:
            raise ValueError(f"k must be in [1, {full_depth}] for {backbone}, got {k}")
        self.k = int(k)
        self.backbone = backbone
        self.embed_dim = spec["embed_dim"]
        self.merge_schedule = merge_schedule
        self.plan = merge_plan(self.k, merge_schedule)
        self.merge_kwargs = dict(
            keep_B=int(keep_B), merge_ratio=int(merge_ratio), scoring=scoring, reuse_routing=True,
            use_mlerp=bool(use_mlerp), tau_size=float(tau_size), proportional_attn=bool(proportional_attn),
            unmerge_mode=unmerge_mode, use_norm1_for_matching=bool(use_norm1_for_matching),
        )

        prithvi_mod = _load_prithvi_mae_module()
        full_model = prithvi_mod.PrithviMAE(
            img_size=512, num_frames=1, patch_size=(1, 16, 16), in_chans=6,
            embed_dim=spec["embed_dim"], depth=self.k, num_heads=spec["num_heads"],
            decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16, mlp_ratio=4.0,
        )
        if weights_path:
            ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
            state_dict = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
            remapped = _remap_prithvi_depth_state_dict(
                state_dict, student_depth=self.k, teacher_depth=full_depth, block_indices=list(range(self.k)),
            )
            missing, unexpected = full_model.load_state_dict(remapped, strict=False)
            enc_missing = [m for m in missing if m.startswith("encoder.") and "pos_embed" not in m]
            if enc_missing:
                raise RuntimeError(f"encoder weights missing from {weights_path}: {enc_missing[:5]}")
            print(f"[Prithvi-FirstK {backbone} k={self.k} merge={merge_schedule} plan={self.plan}] "
                  f"loaded {weights_path} (missing={len(missing)}, unexpected={len(unexpected)})")

        self.encoder = full_model.encoder
        apply_adaptation(self.encoder, adaptation, lora_rank=lora_rank, lora_alpha=lora_alpha)
        if unfreeze_norm:
            for mod in self.encoder.modules():
                if isinstance(mod, nn.LayerNorm):
                    for prm in mod.parameters():
                        prm.requires_grad = True
        self.decoder = PrithviFCNDecoder(in_channels=self.embed_dim, num_classes=num_classes)
        self.last_spatial_features: Optional[torch.Tensor] = None
        self.last_tokens: Optional[torch.Tensor] = None

    def get_token_counts(self) -> Tuple[List[int], List[int]]:
        """Per-block token counts (attention, MLP) for analytical FLOPs."""
        if self.plan is None:
            counts = [N_SPATIAL + 1] * self.k
        else:
            kb = self.merge_kwargs["keep_B"]; r = self.merge_kwargs["merge_ratio"]
            n_a = ((N_SPATIAL - kb) // r) * r
            reduced = 1 + (N_SPATIAL - n_a) + n_a // r  # 1 + 256 + 192 = 449
            counts = [N_SPATIAL + 1 if i < self.plan[0] else reduced for i in range(self.k)]
        return counts, list(counts)

    def fold_lora_for_inference(self):
        fold_lora(self.encoder)
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 1 + 1024, D) normed tokens after block k−1 (full grid, unmerged)."""
        if self.plan is None:
            return self.encoder.forward_features(x)[-1]
        start, every = self.plan
        return forward_features_persistent_sata(
            self.encoder, x, start_block=start, routing_refresh_every=every, **self.merge_kwargs,
        )[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.encode(x)
        self.last_tokens = tokens if not self.training else None
        spatial = self.encoder.prepare_features_for_image_model([tokens])[0]
        self.last_spatial_features = spatial
        return self.decoder(spatial)
