"""
src/models/token_reduction/segmentor.py — 24-block Prithvi + LoRA + any TokenReducer + FCN head.

One model class for the unmerged reference and for every token-reduction method:

    patch embedding -> 24 blocks, with reducer.reduce(...) right before each block listed in
    token_reduction.blocks -> reducer.restore(...) to the full grid -> final norm
    -> optional SpatialConvAdapter -> FCN head

Parameter names match `PrithviFCNSegmentor` (24L LoRA r8) and, with the adapter on,
`PrithviFCNSataTopoLoRASegmentor` (Exp 1B), so their checkpoints load here unchanged.
Modules are created in the same order as in those classes, so a seed gives the same initial weights.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from src.models.adaptation import apply_adaptation
from src.models.prithvi_fcn import PrithviFCNDecoder, _load_prithvi_mae_module
from src.models.sata_topolora import SpatialConvAdapter
from src.models.token_reduction import build_token_reducer

PATCH = 16
EMBED_DIM = 1024


class PrithviTokenReductionSegmentor(nn.Module):
    def __init__(
        self,
        weights_path: str = "models/pretrained/prithvi/Prithvi_EO_V2_300M.pt",
        num_classes: int = 2,
        img_size: int = 512,
        adaptation: str = "lora",
        lora_rank: int = 8,
        lora_alpha: int = 8,
        token_reduction: Optional[dict] = None,
        adapter: Optional[dict] = None,
    ):
        super().__init__()
        if adaptation == "vpt":
            raise ValueError("prompt tokens are not supported together with token reduction")
        self.img_size = int(img_size)
        full_model = _load_prithvi_mae_module().PrithviMAE(
            img_size=self.img_size, num_frames=1, patch_size=(1, PATCH, PATCH), in_chans=6,
            embed_dim=EMBED_DIM, depth=24, num_heads=16,
            decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16, mlp_ratio=4.0,
        )
        if weights_path:
            ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
            state_dict = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
            # The fixed sin-cos position embedding is regenerated for img_size.
            state_dict = {k: v for k, v in state_dict.items() if "pos_embed" not in k}
            missing, _ = full_model.load_state_dict(state_dict, strict=False)
            bad = [m for m in missing if m.startswith("encoder.") and "pos_embed" not in m]
            if bad:
                raise RuntimeError(f"encoder weights missing from {weights_path}: {bad[:5]}")
        self.encoder = full_model.encoder
        apply_adaptation(self.encoder, adaptation, lora_rank=lora_rank, lora_alpha=lora_alpha)

        self.reducer = build_token_reducer(token_reduction)
        if self.reducer is not None:
            beyond = [b for b in self.reducer.blocks if b >= len(self.encoder.blocks)]
            if beyond:
                raise ValueError(f"token_reduction.blocks {beyond} do not exist in a 24-block encoder")
            self.reducer.bind(self.encoder)

        adapter = dict(adapter or {})
        self.spatial_adapter = (
            SpatialConvAdapter(EMBED_DIM, int(adapter.get("bottleneck_channels", 256)), init_gamma=0.0)
            if adapter.get("spatial_conv", False) else None
        )
        self.decoder = PrithviFCNDecoder(EMBED_DIM, num_classes, output_size=self.img_size)

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[Prithvi-24L {self.img_size}px] reducer: {self.reducer or 'none'} | "
              f"spatial adapter: {self.spatial_adapter is not None} | "
              f"parameters: {total:,}, trainable {trainable:,}")

    # ── encoder with token reduction ─────────────────────────────────────────
    def _restore(self, x: torch.Tensor, stack: list) -> torch.Tensor:
        with self.reducer.timed("restore"):
            while stack:
                state = stack.pop()
                if state is not None:
                    x = self.reducer.restore(x, state)
        return x

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        (B, 1 + H*W, C) final-normed tokens on the full grid.

        The unmerged reference runs through this same loop: `encoder.forward_features` computes the
        same result but keeps a copy of every block's output, which would inflate its peak memory.
        """
        enc, red = self.encoder, self.reducer
        if x.dim() == 4 and enc.patch_embed.input_size[0] == 1:
            x = x.unsqueeze(2)
        sample_shape = x.shape[-3:]
        grid_hw = (sample_shape[-2] // PATCH, sample_shape[-1] // PATCH)
        x = enc.patch_embed(x)
        pos = enc.interpolate_pos_encoding(sample_shape)
        x = x + pos[:, 1:, :]
        cls = (enc.cls_token + pos[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat((cls, x), dim=1)

        if red is not None:
            red.begin_forward(x.shape[1])
        stack: list = []
        attn_mask = None
        for i, block in enumerate(enc.blocks):
            if red is not None:
                if i in red.blocks:
                    if red.refresh and stack:
                        x = self._restore(x, stack)
                    with red.timed("reduce"):
                        x, state = red.reduce(x, grid_hw, i)
                    stack.append(state)
                    attn_mask = state.get("attn_mask") if isinstance(state, dict) else None
                red.note_tokens(x.shape[1])
            x = block(x) if attn_mask is None else block(x, attn_mask=attn_mask)
        if stack:
            x = self._restore(x, stack)
        return enc.norm(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.encode(x)
        feat = self.encoder.prepare_features_for_image_model([tokens])[0]
        if self.spatial_adapter is not None:
            feat = self.spatial_adapter(feat)
        return self.decoder(feat)

    def get_token_counts(self):
        """Per-block (attention, MLP) token counts of the last forward pass; read by src/utils/flops.py."""
        full = 1 + (self.img_size // PATCH) ** 2
        counts: List[int] = list(self.reducer.stats()["tokens_per_block"]) if self.reducer is not None else []
        counts = counts or [full] * len(self.encoder.blocks)
        return counts, list(counts)
