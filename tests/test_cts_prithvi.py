"""Unit tests for Content-aware Token Sharing (CTS) on Prithvi-EO-2.0-300M."""

import copy
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from src.models.cts_prithvi import (
    CTSPolicyNet,
    PrithviFCNCTSSegmentor,
    compute_superpatch_targets,
)
from src.models.prithvi_fcn import PrithviFCNSegmentor
from src.models.registry import build_model


def test_compute_superpatch_targets():
    mask = torch.zeros(2, 512, 512, dtype=torch.long)
    # Sample 0: superpatch (0, 0) all 1s -> single class (1); superpatch (0, 1) mixed -> boundary (0)
    mask[0, 0:32, 0:32] = 1
    mask[0, 0:16, 32:64] = 1
    # Sample 1: superpatch (15, 15) mixed -> boundary (0)
    mask[1, 480:512, 496:512] = 1

    targets = compute_superpatch_targets(mask)
    assert targets.shape == (2, 16, 16)
    assert targets[0, 0, 0].item() == 1
    assert targets[0, 0, 1].item() == 0
    assert targets[0, 1, 1].item() == 1
    assert targets[1, 15, 15].item() == 0
    assert targets[1, 0, 0].item() == 1


@pytest.mark.parametrize("S", [0, 103, 156, 192, 256])
def test_token_counts_and_forward_shapes(S):
    model = PrithviFCNCTSSegmentor(
        weights_path="",
        num_shared_superpatches=S,
        num_classes=2,
        adaptation="lora",
        lora_rank=8,
        lora_alpha=8,
        unshare_mode="bilinear",
        randomized=True,
    )
    model.eval()
    expected_M = 1024 - 3 * S
    assert model.num_spatial_tokens == expected_M
    attn_c, mlp_c = model.get_token_counts()
    assert len(attn_c) == 24 and all(c == expected_M + 1 for c in attn_c)
    assert len(mlp_c) == 24 and all(c == expected_M + 1 for c in mlp_c)

    x = torch.randn(2, 6, 512, 512)
    with torch.no_grad():
        if S > 0:
            scores = model._get_policy_scores(x)
            tokens, _, _ = model._token_share(x, scores)
            assert tokens.shape == (2, expected_M + 1, 1024)
        logits = model(x)
    assert logits.shape == (2, 2, 512, 512)
    assert torch.isfinite(logits).all()


def test_s0_numerical_equivalence_with_prithvi_fcn():
    torch.manual_seed(0)
    ref = PrithviFCNSegmentor(
        weights_path="", num_classes=2, adaptation="full_ft", randomized=True
    ).eval()
    cts = PrithviFCNCTSSegmentor(
        weights_path="", num_shared_superpatches=0, num_classes=2, adaptation="full_ft", randomized=True
    ).eval()
    cts.encoder.load_state_dict(ref.encoder.state_dict())
    cts.decoder.load_state_dict(ref.decoder.state_dict())

    x = torch.randn(1, 6, 512, 512)
    with torch.no_grad():
        y_ref = ref(x)
        y_cts = cts(x)
    assert torch.allclose(y_ref, y_cts, atol=1e-5)


@pytest.mark.parametrize("unshare_mode", ["bilinear", "repeat"])
def test_unshare_zero_bleed_and_gradients(unshare_mode):
    model = PrithviFCNCTSSegmentor(
        weights_path="",
        num_shared_superpatches=156,
        num_classes=2,
        adaptation="lora",
        unshare_mode=unshare_mode,
        freeze_policy=True,
        randomized=True,
    )
    model.train()
    # Frozen PolicyNet MUST remain in eval mode even after model.train()
    assert not model.policy_net.training

    # Verify zero-bleed: constant tokens unshared must remain constant everywhere
    B, D, S = 2, 1024, 156
    M = 1024 - 3 * S
    const_tokens = torch.ones(B, M + 1, D) * 3.5
    order = torch.argsort(torch.rand(B, 256), dim=1, descending=True)
    spat = model._token_unshare(const_tokens, order[:, :S], order[:, S:])
    assert spat.shape == (B, D, 32, 32)
    assert torch.allclose(spat, torch.full_like(spat, 3.5), atol=1e-5)

    # Verify finite gradients through LoRA & decoder, None on frozen PolicyNet
    x = torch.randn(1, 6, 512, 512)
    out = model(x)
    loss = out.mean()
    loss.backward()

    lora_grads = [p.grad for n, p in model.encoder.named_parameters() if "lora_" in n]
    assert len(lora_grads) > 0 and all(g is not None and torch.isfinite(g).all() for g in lora_grads)
    dec_grads = [p.grad for p in model.decoder.parameters() if p.requires_grad]
    assert len(dec_grads) > 0 and all(g is not None and torch.isfinite(g).all() for g in dec_grads)
    assert all(p.grad is None for p in model.policy_net.parameters())


def test_fold_lora_equivalence():
    torch.manual_seed(42)
    model = PrithviFCNCTSSegmentor(
        weights_path="",
        num_shared_superpatches=156,
        num_classes=2,
        adaptation="lora",
        lora_rank=8,
        lora_alpha=8,
        randomized=True,
    ).eval()
    # Give LoRA B non-zero weights so folding actually changes base weights
    with torch.no_grad():
        for n, p in model.encoder.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.05)

    x = torch.randn(1, 6, 512, 512)
    with torch.no_grad():
        y_unfolded = model(x)
    model_folded = copy.deepcopy(model).fold_lora_for_inference().eval()
    with torch.no_grad():
        y_folded = model_folded(x)

    max_diff = (y_unfolded - y_folded).abs().max().item()
    assert max_diff < 1e-4, f"Folded LoRA mismatch: max_diff={max_diff}"


def test_registry_and_flop_counter_monotonic():
    x = torch.randn(1, 6, 512, 512)
    gflops = {}
    for S in (103, 156, 192):
        m = build_model(
            {
                "name": "prithvi_fcn_cts",
                "params": {
                    "weights_path": "",
                    "num_shared_superpatches": S,
                    "num_classes": 2,
                    "adaptation": "full_ft",
                    "randomized": True,
                },
            }
        ).eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = m(x)
        gflops[S] = fc.get_total_flops() / 1e9

    assert gflops[192] < gflops[156] < gflops[103]
    assert 430 < gflops[103] < 520
    assert 330 < gflops[156] < 405
    assert 265 < gflops[192] < 325


@pytest.mark.parametrize("S", [0, 26, 39, 48, 64])
def test_sa_crop_256_5cls_shapes_and_tokens(S):
    model = PrithviFCNCTSSegmentor(
        weights_path="",
        num_shared_superpatches=S,
        num_classes=5,
        adaptation="lora",
        lora_rank=8,
        lora_alpha=8,
        unshare_mode="bilinear",
        img_size=256,
        randomized=True,
    )
    model.eval()
    expected_M = 256 - 3 * S
    assert model.num_superpatches == 64
    assert model.num_spatial_tokens == expected_M
    attn_c, mlp_c = model.get_token_counts()
    assert len(attn_c) == 24 and all(c == expected_M + 1 for c in attn_c)

    x = torch.randn(2, 6, 256, 256)
    with torch.no_grad():
        if S > 0:
            scores = model._get_policy_scores(x)
            assert scores.shape == (2, 64)
            tokens, _, _ = model._token_share(x, scores)
            assert tokens.shape == (2, expected_M + 1, 1024)
        logits = model(x)
    assert logits.shape == (2, 5, 256, 256)
    assert torch.isfinite(logits).all()


def test_sa_crop_256_s0_equivalence_and_zero_bleed():
    torch.manual_seed(0)
    ref = PrithviFCNSegmentor(
        weights_path="", num_classes=5, adaptation="full_ft", img_size=256, randomized=True
    ).eval()
    cts = PrithviFCNCTSSegmentor(
        weights_path="", num_shared_superpatches=0, num_classes=5, adaptation="full_ft", img_size=256, randomized=True
    ).eval()
    cts.encoder.load_state_dict(ref.encoder.state_dict())
    cts.decoder.load_state_dict(ref.decoder.state_dict())

    x = torch.randn(1, 6, 256, 256)
    with torch.no_grad():
        assert torch.allclose(ref(x), cts(x), atol=1e-5)

    # Zero-bleed check at 256x256 (8x8 superpatches -> 16x16 grid)
    m48 = PrithviFCNCTSSegmentor(
        weights_path="", num_shared_superpatches=48, num_classes=5, adaptation="lora",
        img_size=256, unshare_mode="bilinear", freeze_policy=True, randomized=True
    )
    m48.train()
    assert not m48.policy_net.training
    const_tokens = torch.ones(2, 112 + 1, 1024) * 2.25
    order = torch.argsort(torch.rand(2, 64), dim=1, descending=True)
    spat = m48._token_unshare(const_tokens, order[:, :48], order[:, 48:])
    assert spat.shape == (2, 1024, 16, 16)
    assert torch.allclose(spat, torch.full_like(spat, 2.25), atol=1e-5)

    # Superpatch target check on 256x256 mask
    mask = torch.zeros(2, 256, 256, dtype=torch.long)
    mask[0, 0:16, 0:32] = 2  # boundary in superpatch (0, 0)
    t = compute_superpatch_targets(mask)
    assert t.shape == (2, 8, 8)
    assert t[0, 0, 0].item() == 0 and t[0, 0, 1].item() == 1

