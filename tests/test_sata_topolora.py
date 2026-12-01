import pytest
import torch
import torch.nn as nn

import src.models.sata_topolora as sata_mod
from src.models.sata_topolora import (
    compute_morans_i,
    build_sata_routing,
    merge_tokens_mlerp,
    unmerge_tokens,
    multi_partition_bipartite_merge,
    SataMultiMergeBlock,
    SpatialConvAdapter,
    PrithviFCNSataTopoLoRASegmentor,
    _load_prithvi_mae_module,
)
from src.utils.flops import count_encoder_flops, get_model_training_gflops


def test_morans_i_scoring():
    """Verify 8-neighbor spatial Moran's I returns standardized (B, N) scores with low score on sharp boundaries."""
    B, H, W, D = 2, 16, 16, 64
    N = H * W
    torch.manual_seed(42)
    h_spatial = torch.randn(B, N, D)

    s = compute_morans_i(h_spatial)
    assert s.shape == (B, N)
    assert not torch.isnan(s).any()
    assert not torch.isinf(s).any()
    for b in range(B):
        assert abs(s[b].mean().item()) < 1e-4
        assert abs(s[b].std().item() - 1.0) < 1e-2

    # Synthetic boundary test: uniform forest (+e0) with a distinct central burn block (+e1)
    grid = torch.zeros(1, H, W, D)
    grid[..., 0] = 1.0
    grid[:, 6:10, 6:10, 0] = 0.0
    grid[:, 6:10, 6:10, 1] = 1.0
    s_syn = compute_morans_i(grid.reshape(1, N, D)).reshape(H, W)
    # Boundary patch (6, 6) should score strictly lower than uniform interior forest (1, 1)
    assert s_syn[6, 6].item() < s_syn[1, 1].item()


def test_multi_partition_bipartite_merge_4to1():
    """Verify 4:1 multi-partition bipartite merge produces 256 Set B + 192 Merged Set A tokens and disjoint indices."""
    B, N_spatial, C = 2, 1024, 64
    torch.manual_seed(42)
    h_spatial = torch.randn(B, N_spatial, C, requires_grad=True)
    s = torch.randn(B, N_spatial)

    h_B, h_merged, idx_B, idx_anchor, idx_src, best_j = multi_partition_bipartite_merge(
        h_spatial=h_spatial,
        s=s,
        keep_B=256,
        merge_ratio=4,
    )

    assert h_B.shape == (B, 256, C)
    assert h_merged.shape == (B, 192, C)
    assert idx_B.shape == (B, 256)
    assert idx_anchor.shape == (B, 192)
    assert idx_src.shape == (B, 576)
    assert best_j.shape == (B, 576)
    assert (best_j >= 0).all() and (best_j < 192).all()

    # Verify idx_B, idx_anchor, idx_src form an exact disjoint partition of {0, ..., 1023}
    for b in range(B):
        combined = torch.cat([idx_B[b], idx_anchor[b], idx_src[b]], dim=0)
        assert combined.numel() == 1024
        assert torch.unique(combined).numel() == 1024

    # Verify count-weighted averaging explicitly on batch 0, anchor 0
    with torch.no_grad():
        anchor_0_idx = idx_anchor[0, 0].item()
        matched_src_mask = (best_j[0] == 0)
        matched_src_indices = idx_src[0][matched_src_mask]
        constituent_feats = [h_spatial[0, anchor_0_idx]]
        for idx_val in matched_src_indices:
            constituent_feats.append(h_spatial[0, idx_val.item()])
        expected_mean = torch.stack(constituent_feats, dim=0).mean(dim=0)
        diff = (h_merged[0, 0] - expected_mean).abs().max().item()
        assert diff < 1e-5, f"Expected exact mean for merged token, got diff {diff}"


def test_sata_multi_merge_block_unmerge_reconstruction():
    """Verify SataMultiMergeBlock feeds 449 tokens into MLP and reconstructs (B, 1025, 1024)."""
    prithvi_mod = _load_prithvi_mae_module()
    full_model = prithvi_mod.PrithviMAE(
        img_size=512, num_frames=1, patch_size=(1, 16, 16), in_chans=6,
        embed_dim=1024, depth=2, num_heads=16, decoder_embed_dim=512,
        decoder_depth=2, decoder_num_heads=16, mlp_ratio=4.0,
    )
    raw_block = full_model.encoder.blocks[0]
    sata_block = SataMultiMergeBlock(raw_block, keep_B=256, merge_ratio=4)
    sata_block.eval()

    mlp_input_shapes = []
    handle = raw_block.mlp.register_forward_pre_hook(
        lambda mod, args: mlp_input_shapes.append(args[0].shape)
    )

    x = torch.randn(2, 1025, 1024)
    with torch.no_grad():
        out = sata_block(x)

    handle.remove()

    assert len(mlp_input_shapes) == 1
    assert mlp_input_shapes[0] == (2, 449, 1024), f"Expected (2, 449, 1024) into MLP, got {mlp_input_shapes[0]}"
    assert out.shape == (2, 1025, 1024)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()


def test_early_blocks_unmerged_and_late_blocks_merged():
    """Verify blocks 0..7 are unmerged and blocks 8..23 are wrapped with SataMultiMergeBlock."""
    model = PrithviFCNSataTopoLoRASegmentor(
        weights_path="",
        num_classes=2,
        keep_B=256,
        merge_ratio=4,
        start_block=8,
        lora_rank=8,
        lora_alpha=8,
        bottleneck_channels=256,
        randomized=True,
    )

    for i in range(8):
        assert not isinstance(model.encoder.blocks[i], SataMultiMergeBlock), f"Block {i} should be unmerged"
    for i in range(8, 24):
        assert isinstance(model.encoder.blocks[i], SataMultiMergeBlock), f"Block {i} should be SataMultiMergeBlock"


def test_ffn_only_lora_and_trainable_param_count():
    """Verify Attention is 100% frozen, FFN has LoRA, and total trainable params equal 4,856,067."""
    model = PrithviFCNSataTopoLoRASegmentor(
        weights_path="",
        num_classes=2,
        keep_B=256,
        merge_ratio=4,
        start_block=8,
        lora_rank=8,
        lora_alpha=8,
        bottleneck_channels=256,
        randomized=True,
    )

    # Check both an unmerged block (0) and a merged block (8)
    for idx in [0, 8]:
        blk = model.encoder.blocks[idx]
        for name, p in blk.attn.named_parameters():
            assert not p.requires_grad, f"Block {idx} attention param {name} should be frozen!"
        assert not blk.mlp.fc1.base_layer.weight.requires_grad
        assert not blk.mlp.fc2.base_layer.weight.requires_grad
        assert blk.mlp.fc1.lora_A.default.weight.requires_grad
        assert blk.mlp.fc1.lora_B.default.weight.requires_grad
        assert blk.mlp.fc2.lora_A.default.weight.requires_grad
        assert blk.mlp.fc2.lora_B.default.weight.requires_grad

    for p in model.spatial_adapter.parameters():
        assert p.requires_grad
    for p in model.decoder.parameters():
        assert p.requires_grad

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == 4_856_067, f"Expected exactly 4,856,067 trainable params, got {trainable:,}"


def test_sata_topolora_forward_and_backward():
    """Verify end-to-end forward pass outputs (B, 2, 512, 512) and gradients flow through all trainable components."""
    model = PrithviFCNSataTopoLoRASegmentor(
        weights_path="",
        num_classes=2,
        keep_B=256,
        merge_ratio=4,
        start_block=8,
        lora_rank=8,
        lora_alpha=8,
        bottleneck_channels=256,
        randomized=True,
    )
    model.train()
    model.spatial_adapter.gamma.data.fill_(1.0)

    x = torch.randn(1, 6, 512, 512, requires_grad=True)
    out = model(x)

    assert out.shape == (1, 2, 512, 512)
    assert not torch.isnan(out).any()
    assert not torch.isinf(out).any()

    loss = out.sum()
    loss.backward()

    # Unmerged early block FFN LoRA must have gradients
    fc2_b0 = model.encoder.blocks[0].mlp.fc2.lora_B.default.weight
    assert fc2_b0.grad is not None and fc2_b0.grad.norm().item() > 0.0

    # Multi-merged block FFN LoRA must have gradients
    fc2_b8 = model.encoder.blocks[8].mlp.fc2.lora_B.default.weight
    assert fc2_b8.grad is not None and fc2_b8.grad.norm().item() > 0.0

    # Spatial adapter must have gradients
    assert model.spatial_adapter.gamma.grad is not None and model.spatial_adapter.gamma.grad.abs().item() > 0.0

    # Decoder must have gradients
    dec_w = model.decoder.head[0].weight
    assert dec_w.grad is not None and dec_w.grad.norm().item() > 0.0

    # Attention must have NO gradients
    assert model.encoder.blocks[0].attn.qkv.weight.grad is None
    assert model.encoder.blocks[8].attn.qkv.weight.grad is None


def test_sata_topolora_analytical_gflops():
    """Verify analytical FLOPs match exact 567.74 encoder GFLOPs (-21.4%) and 573.34 total forward GFLOPs."""
    model = PrithviFCNSataTopoLoRASegmentor(
        weights_path="",
        num_classes=2,
        keep_B=256,
        merge_ratio=4,
        start_block=8,
        randomized=True,
    )

    attn_c, mlp_c = model.get_token_counts()
    assert attn_c == [1025] * 24
    assert mlp_c == [1025] * 8 + [449] * 16

    enc_gflops = count_encoder_flops(attn_c, mlp_c)
    assert abs(enc_gflops - 567.7411) < 1e-3, f"Expected 567.7411 encoder GFLOPs, got {enc_gflops}"

    fwd_gflops, bwd_gflops = get_model_training_gflops(model, adaptation_strategy="lora")
    assert abs(fwd_gflops - 573.3411) < 1e-3, f"Expected 573.3411 fwd GFLOPs, got {fwd_gflops}"
    assert abs(bwd_gflops - 578.9411) < 1e-3, f"Expected 578.9411 bwd GFLOPs, got {bwd_gflops}"


def test_sata_topolora_random_scoring_mode():
    """Verify scoring='random' preserves 449-token MLP budget, gradients, and validates scoring mode."""
    with pytest.raises(ValueError):
        PrithviFCNSataTopoLoRASegmentor(weights_path="", scoring="invalid_mode", randomized=True)

    model = PrithviFCNSataTopoLoRASegmentor(
        weights_path="",
        num_classes=2,
        keep_B=256,
        merge_ratio=4,
        start_block=8,
        lora_rank=8,
        lora_alpha=8,
        bottleneck_channels=256,
        scoring="random",
        randomized=True,
    )
    assert model.encoder.blocks[8].scoring == "random"
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == 4_856_067

    mlp_input_shapes = []
    handle = model.encoder.blocks[8].block.mlp.register_forward_pre_hook(
        lambda mod, args: mlp_input_shapes.append(args[0].shape)
    )
    x = torch.randn(1, 6, 512, 512)
    out = model(x)
    handle.remove()

    assert out.shape == (1, 2, 512, 512)
    assert mlp_input_shapes == [(1, 449, 1024)]
    out.sum().backward()
    assert model.encoder.blocks[8].block.mlp.fc2.lora_B.default.weight.grad is not None


def test_sata_fold_lora_output_equivalence():
    """Verify folding FFN LoRA adapters matches layer outputs to float32 precision with zero wrappers."""
    torch.manual_seed(42)
    model = PrithviFCNSataTopoLoRASegmentor(
        weights_path="",
        num_classes=2,
        keep_B=256,
        merge_ratio=4,
        start_block=8,
        lora_rank=8,
        lora_alpha=8,
        bottleneck_channels=256,
        randomized=True,
    ).eval()
    for name, p in model.named_parameters():
        if "lora_B" in name:
            p.data.normal_(0.0, 0.05)

    z = torch.randn(2, 16, 1024)
    x = torch.randn(1, 6, 512, 512)
    with torch.no_grad():
        mlp0_before = model.encoder.blocks[0].mlp(z)
        mlp8_before = model.encoder.blocks[8].block.mlp(z)
        model.fold_lora_for_inference()
        mlp0_after = model.encoder.blocks[0].mlp(z)
        mlp8_after = model.encoder.blocks[8].block.mlp(z)
        out_after = model(x)

    assert not hasattr(model.encoder.blocks[0].mlp.fc1, "lora_A")
    assert not hasattr(model.encoder.blocks[8].block.mlp.fc1, "lora_A")
    assert (mlp0_before - mlp0_after).abs().max().item() < 1e-5
    assert (mlp8_before - mlp8_after).abs().max().item() < 1e-5
    assert out_after.shape == (1, 2, 512, 512) and torch.isfinite(out_after).all()


def test_build_sata_routing_matches_bipartite_merge():
    """Verify unified 1-op scatter_add_/gather routing matches explicit multi_partition_bipartite_merge."""
    torch.manual_seed(123)
    B, N_spatial, C = 2, 1024, 64
    h = torch.randn(B, 1 + N_spatial, C)
    h_cls, h_spatial = h[:, :1, :], h[:, 1:, :]
    s = torch.randn(B, N_spatial)

    # Reference path: explicit multi_partition_bipartite_merge + 3-scatter unmerge
    h_B, h_merged, idx_B, idx_anchor, idx_src, best_j = multi_partition_bipartite_merge(
        h_spatial=h_spatial, s=s, keep_B=256, merge_ratio=4, random_matching=False
    )
    h_ref = torch.cat([h_cls, h_B, h_merged], dim=1)  # (B, 449, C)

    # Unified routing path: build_sata_routing + 1-op scatter_add_ + 1-op gather
    full_dst_idx, full_inv_counts, num_reduced_total = build_sata_routing(
        h_spatial=h_spatial, s=s, keep_B=256, merge_ratio=4, random_matching=False
    )
    assert num_reduced_total == 449
    full_dst_exp = full_dst_idx.unsqueeze(-1).expand(-1, -1, C)
    h_uni = torch.zeros((B, num_reduced_total, C), dtype=h.dtype)
    h_uni.scatter_add_(1, full_dst_exp, h)
    h_uni = h_uni * full_inv_counts

    assert (h_ref - h_uni).abs().max().item() < 1e-5

    # Verify 1-op gather unmerge matches explicit scatter unmerge on arbitrary MLP output
    y_reduced = torch.randn_like(h_ref)
    y_uni = torch.gather(y_reduced, 1, full_dst_exp)

    y_cls = y_reduced[:, :1, :]
    y_B = y_reduced[:, 1:257, :]
    y_A = y_reduced[:, 257:, :]
    y_spatial_ref = torch.zeros_like(h_spatial)
    y_spatial_ref.scatter_(1, idx_B.unsqueeze(-1).expand(-1, -1, C), y_B)
    y_spatial_ref.scatter_(1, idx_anchor.unsqueeze(-1).expand(-1, -1, C), y_A)
    y_src = torch.gather(y_A, 1, best_j.unsqueeze(-1).expand(-1, -1, C))
    y_spatial_ref.scatter_(1, idx_src.unsqueeze(-1).expand(-1, -1, C), y_src)
    y_ref = torch.cat([y_cls, y_spatial_ref], dim=1)

    assert (y_ref - y_uni).abs().max().item() < 1e-6


def test_sata_reuse_routing_caches_block8_plan():
    """Verify reuse_routing=True computes Moran's I & routing once at Block 8 and reuses across Blocks 8-23."""
    model = PrithviFCNSataTopoLoRASegmentor(
        weights_path="",
        num_classes=2,
        keep_B=256,
        merge_ratio=4,
        start_block=8,
        lora_rank=8,
        lora_alpha=8,
        bottleneck_channels=256,
        reuse_routing=True,
        randomized=True,
    )
    model.train()

    calls = {"moran": 0, "routing": 0}
    orig_moran = sata_mod.compute_morans_i
    orig_routing = sata_mod.build_sata_routing

    def spy_moran(*args, **kwargs):
        calls["moran"] += 1
        return orig_moran(*args, **kwargs)

    def spy_routing(*args, **kwargs):
        calls["routing"] += 1
        return orig_routing(*args, **kwargs)

    mlp_shapes = []
    handles = [
        model.encoder.blocks[i].block.mlp.register_forward_pre_hook(
            lambda _m, args: mlp_shapes.append(args[0].shape)
        )
        for i in range(8, 24)
    ]

    sata_mod.compute_morans_i = spy_moran
    sata_mod.build_sata_routing = spy_routing
    try:
        x = torch.randn(1, 6, 512, 512)
        out = model(x)
        out.sum().backward()
    finally:
        sata_mod.compute_morans_i = orig_moran
        sata_mod.build_sata_routing = orig_routing
        for h in handles:
            h.remove()

    assert out.shape == (1, 2, 512, 512)
    assert calls["moran"] == 1, f"Expected 1 Moran's I call with reuse_routing=True, got {calls['moran']}"
    assert calls["routing"] == 1, f"Expected 1 routing call with reuse_routing=True, got {calls['routing']}"
    assert len(mlp_shapes) == 16 and all(sh == (1, 449, 1024) for sh in mlp_shapes)
    assert len(model._routing_cache) == 0, "Routing cache must be cleared after forward()"
    assert model.encoder.blocks[8].block.mlp.fc2.lora_B.default.weight.grad is not None
    assert model.encoder.blocks[23].block.mlp.fc2.lora_B.default.weight.grad is not None


def test_sata_periodic_routing_refresh_every_4():
    """Verify routing_refresh_every=4 refreshes Moran's I & routing at Blocks 8, 12, 16, 20 (4x total)."""
    with pytest.raises(ValueError):
        PrithviFCNSataTopoLoRASegmentor(weights_path="", routing_refresh_every=0, randomized=True)

    model = PrithviFCNSataTopoLoRASegmentor(
        weights_path="",
        num_classes=2,
        keep_B=256,
        merge_ratio=4,
        start_block=8,
        lora_rank=8,
        lora_alpha=8,
        bottleneck_channels=256,
        routing_refresh_every=4,
        randomized=True,
    )
    model.train()

    refresh_blocks = [i for i in range(8, 24) if model.encoder.blocks[i].refresh_routing]
    assert refresh_blocks == [8, 12, 16, 20], f"Expected refresh at [8, 12, 16, 20], got {refresh_blocks}"

    calls = {"moran": 0, "routing": 0}
    orig_moran = sata_mod.compute_morans_i
    orig_routing = sata_mod.build_sata_routing

    def spy_moran(*args, **kwargs):
        calls["moran"] += 1
        return orig_moran(*args, **kwargs)

    def spy_routing(*args, **kwargs):
        calls["routing"] += 1
        return orig_routing(*args, **kwargs)

    mlp_shapes = []
    handles = [
        model.encoder.blocks[i].block.mlp.register_forward_pre_hook(
            lambda _m, args: mlp_shapes.append(args[0].shape)
        )
        for i in range(8, 24)
    ]

    sata_mod.compute_morans_i = spy_moran
    sata_mod.build_sata_routing = spy_routing
    try:
        x = torch.randn(1, 6, 512, 512)
        out = model(x)
        out.sum().backward()
    finally:
        sata_mod.compute_morans_i = orig_moran
        sata_mod.build_sata_routing = orig_routing
        for h in handles:
            h.remove()

    assert out.shape == (1, 2, 512, 512)
    assert calls["moran"] == 4, f"Expected 4 Moran's I calls with refresh_every=4, got {calls['moran']}"
    assert calls["routing"] == 4, f"Expected 4 routing calls with refresh_every=4, got {calls['routing']}"
    assert len(mlp_shapes) == 16 and all(sh == (1, 449, 1024) for sh in mlp_shapes)
    assert len(model._routing_cache) == 0
    assert model.encoder.blocks[8].block.mlp.fc2.lora_B.default.weight.grad is not None
    assert model.encoder.blocks[20].block.mlp.fc2.lora_B.default.weight.grad is not None


def test_mlerp_and_size_penalty_routing():
    """Verify counts sum/Set B preservation, MLERP exactness on Set B + norm preservation, and tau_size effect."""
    torch.manual_seed(7)
    B, N_spatial, C = 2, 1024, 64
    h_spatial = torch.randn(B, N_spatial, C)
    # Create one dominant cluster direction in Set A so tau_size=0 creates a megacluster
    h_spatial[:, :768, :] = h_spatial[:, :1, :] + 0.01 * torch.randn(B, 768, C)
    x = torch.cat([torch.randn(B, 1, C), h_spatial], dim=1)
    s = torch.linspace(1.0, -1.0, N_spatial).unsqueeze(0).expand(B, -1)

    idx_0, inv_0, counts_0, n_red = build_sata_routing(
        h_spatial, s, keep_B=256, merge_ratio=4, tau_size=0.0, return_counts=True
    )
    idx_t, inv_t, counts_t, n_red_t = build_sata_routing(
        h_spatial, s, keep_B=256, merge_ratio=4, tau_size=0.25, return_counts=True
    )
    assert n_red == 449 and n_red_t == 449
    assert torch.allclose(counts_0.sum(dim=1), torch.tensor([1025.0, 1025.0]))
    assert torch.allclose(counts_t.sum(dim=1), torch.tensor([1025.0, 1025.0]))
    assert (counts_0[:, 1:257] == 1.0).all()
    assert (counts_t[:, 1:257] == 1.0).all()
    assert counts_t.max().item() < counts_0.max().item(), (
        f"Expected tau_size=0.25 to reduce max cluster size ({counts_t.max().item()} vs {counts_0.max().item()})"
    )

    x_mlerp = merge_tokens_mlerp(x, idx_t, inv_t, counts_t, n_red)
    assert x_mlerp.shape == (B, 449, C)
    # Verify CLS (bucket 0) and every unmerged Set B token (counts == 1 at idx 1..256) match exact input tokens
    assert (x_mlerp[:, 0] - x[:, 0]).abs().max().item() < 1e-5
    set_b_pos = torch.nonzero(idx_t[0, 1:] <= 256, as_tuple=False).squeeze(-1) + 1
    set_b_buckets = idx_t[0, set_b_pos]
    assert (x_mlerp[0, set_b_buckets] - x[0, set_b_pos]).abs().max().item() < 1e-5
    # Test delta-residual unmerge preserves exact Set B identity
    delta_out = unmerge_tokens(
        x_mlerp * 2.0, idx_t, x_span_in=x, x_reduced_in=x_mlerp, unmerge_mode="delta"
    )
    assert delta_out.shape == x.shape and torch.isfinite(delta_out).all()
    assert (delta_out[0, set_b_pos] - 2.0 * x[0, set_b_pos]).abs().max().item() < 1e-5


def test_persistent_attn_ffn_unfrozen_lora_and_fold():
    """Verify persistent Attn+FFN mode FLOPs (434.79), unfrozen Attn LoRA grads, and full weight folding."""
    model = PrithviFCNSataTopoLoRASegmentor(
        weights_path="",
        num_classes=2,
        keep_B=256,
        merge_ratio=4,
        start_block=8,
        lora_rank=8,
        lora_alpha=8,
        bottleneck_channels=256,
        routing_refresh_every=4,
        persistent_attn_ffn=True,
        freeze_attn_lora=False,
        use_mlerp=True,
        tau_size=0.1,
        proportional_attn=False,
        unmerge_mode="delta",
        randomized=True,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == 6_035_715, f"Expected 6,035,715 trainable params, got {trainable:,}"

    attn_c, mlp_c = model.get_token_counts()
    assert attn_c == [1025] * 8 + [449] * 16
    assert mlp_c == [1025] * 8 + [449] * 16
    assert abs(count_encoder_flops(attn_c, mlp_c) - 434.7900) < 1e-3

    # Verify early blocks execute 1025 tokens and late blocks 8-23 execute 449 tokens in BOTH attn & mlp
    attn_shapes, mlp_shapes = [], []
    handles = []
    for blk in model.encoder.blocks[8:]:
        handles.append(blk.attn.register_forward_pre_hook(lambda _m, a: attn_shapes.append(a[0].shape)))
        handles.append(blk.mlp.register_forward_pre_hook(lambda _m, a: mlp_shapes.append(a[0].shape)))

    model.train()
    x = torch.randn(1, 6, 512, 512)
    out = model(x)
    out.sum().backward()
    for h in handles:
        h.remove()

    assert out.shape == (1, 2, 512, 512) and torch.isfinite(out).all()
    assert len(attn_shapes) == 16 and all(sh == (1, 449, 1024) for sh in attn_shapes)
    assert len(mlp_shapes) == 16 and all(sh == (1, 449, 1024) for sh in mlp_shapes)
    assert model.encoder.blocks[8].attn.qkv.lora_B.default.weight.grad is not None
    assert model.encoder.blocks[8].attn.proj.lora_B.default.weight.grad is not None
    assert model.encoder.blocks[8].mlp.fc2.lora_B.default.weight.grad is not None

    # Fold all Attn+FFN LoRA weights and verify exact output match on Block 0 and zero lora_ params left
    model.eval()
    z = torch.randn(1, 16, 1024)
    with torch.no_grad():
        b0_before = model.encoder.blocks[0](z)
        model.fold_lora_for_inference()
        b0_after = model.encoder.blocks[0](z)
        out_folded = model(x)
    assert not any("lora_" in n for n, _ in model.named_parameters())
    assert (b0_before - b0_after).abs().max().item() < 1e-5
    assert out_folded.shape == (1, 2, 512, 512) and torch.isfinite(out_folded).all()





