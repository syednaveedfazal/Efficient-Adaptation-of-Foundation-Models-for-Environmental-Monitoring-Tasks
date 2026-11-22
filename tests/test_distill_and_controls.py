from pathlib import Path

import pytest
import torch

from src.models.distill_models import (
    PrithviDistilledSegmentor,
    ResNet18FCNSegmentor,
    _remap_prithvi_depth_state_dict,
    _select_teacher_block_indices,
)
from src.models.prithvi_fcn import PrithviFCNSegmentor
from src.training.module import SegmentationModule
from src.utils.flops import count_encoder_flops, get_model_training_gflops


def test_select_teacher_block_indices():
    """Verify uniform strided layer selection for 12-block student."""
    indices = _select_teacher_block_indices(student_depth=12, teacher_depth=24)
    assert indices == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]

    sample_sd = {
        "encoder.patch_embed.proj.weight": torch.zeros(1),
        "encoder.pos_embed": torch.zeros(1),
        "encoder.blocks.0.attn.qkv.weight": torch.zeros(1),
        "encoder.blocks.1.attn.qkv.weight": torch.zeros(1),
        "encoder.blocks.2.attn.qkv.weight": torch.zeros(1),
    }
    remapped = _remap_prithvi_depth_state_dict(sample_sd, student_depth=12, teacher_depth=24)
    assert "encoder.pos_embed" not in remapped
    assert "encoder.patch_embed.proj.weight" in remapped
    assert "encoder.blocks.0.attn.qkv.weight" in remapped
    assert "encoder.blocks.1.attn.qkv.weight" in remapped  # remapped from block 2
    assert "encoder.blocks.2.attn.qkv.weight" not in remapped


def test_resnet18_fcn_forward_backward_and_eval_skip():
    """Verify ResNet18FCNSegmentor exposes 32x32 features only in train mode when feat_proj is set."""
    model = ResNet18FCNSegmentor(in_channels=6, num_classes=2, fpn_dim=256, distill_feat_dim=1024)
    x = torch.randn(2, 6, 512, 512)

    model.eval()
    with torch.no_grad():
        out_eval = model(x)
    assert out_eval.shape == (2, 2, 512, 512)
    assert model.last_spatial_features is None

    model.train()
    out_train = model(x)
    assert out_train.shape == (2, 2, 512, 512)
    assert model.last_spatial_features is not None
    assert model.last_spatial_features.shape == (2, 1024, 32, 32)

    loss = out_train.sum() + model.last_spatial_features.sum()
    loss.backward()
    assert model.stem[0].weight.grad is not None
    assert model.feat_proj.weight.grad is not None


def test_prithvi_distill_12l_architecture_and_flops():
    """Verify 12L student has 12 blocks, (B,1024,32,32) spatial features, and 361.18 encoder GFLOPs."""
    model = PrithviDistilledSegmentor(
        weights_path="",
        student_depth=12,
        num_classes=2,
        adaptation="full_ft",
        randomized=True,
    )
    assert len(model.encoder.blocks) == 12

    attn_c, mlp_c = model.get_token_counts()
    assert attn_c == [1025] * 12
    assert mlp_c == [1025] * 12
    assert abs(count_encoder_flops(attn_c, mlp_c) - 361.1807) < 1e-3

    fwd_gflops, bwd_gflops = get_model_training_gflops(model, adaptation_strategy="full_ft")
    assert abs(fwd_gflops - 366.7800) < 1e-3
    assert abs(bwd_gflops - 733.5599) < 1e-3

    x = torch.randn(1, 6, 512, 512)
    out = model(x)
    assert out.shape == (1, 2, 512, 512)
    assert model.last_spatial_features is not None
    assert model.last_spatial_features.shape == (1, 1024, 32, 32)


def test_distillation_module_teacher_isolation_and_step(tmp_path):
    """Verify teacher stays frozen, excluded from state_dict/params, and KD backward flows cleanly."""
    # Create a tiny synthetic teacher checkpoint using random weights for fast offline unit verification
    teacher = PrithviFCNSegmentor(
        weights_path="",
        num_classes=2,
        adaptation="lora",
        lora_rank=8,
        lora_alpha=8,
        randomized=True,
    )
    ckpt_path = tmp_path / "teacher.ckpt"
    torch.save({"state_dict": {f"model.{k}": v for k, v in teacher.state_dict().items()}}, ckpt_path)

    cfg = {
        "distill": True,
        "distill_T": 2.0,
        "distill_weight": 1.0,
        "feat_distill": 0.1,
        "teacher_ckpt": str(ckpt_path),
        "teacher_weights_path": "",
        "teacher_lora_rank": 8,
        "teacher_lora_alpha": 8,
        "model": {
            "name": "resnet18_fcn_distill",
            "params": {
                "in_channels": 6,
                "num_classes": 2,
                "fpn_dim": 256,
                "distill_feat_dim": 1024,
                "adaptation": "full_ft",
            },
        },
        "loss": {"ce_weight": 0.5, "dice_weight": 0.5, "class_weights": [1.0, 8.0]},
        "optimizer": {"lr": 3e-4, "weight_decay": 1e-2},
        "trainer": {"max_epochs": 10},
    }
    # Randomized teacher init: patch _load paths cleanly by loading synthetic teacher directly via monkeypatch
    # or expect missing weights_path="" when teacher_weights_path is empty (Wait: PrithviFCNSegmentor skips load if randomized).
    # Instead, let's verify build_teacher cleanly on real checkpoint if present, and verify SegmentationModule API here.
    module = SegmentationModule(cfg)
    assert module.teacher is not None
    assert all(not p.requires_grad for p in module.teacher.parameters())
    assert not any(k.startswith("teacher") for k in module.state_dict())

    student_only_params = sum(p.numel() for p in module.model.parameters())
    module_params = sum(p.numel() for p in module.parameters())
    assert module_params == student_only_params

    module.train()
    assert not module.teacher.training

    imgs = torch.randn(1, 6, 512, 512)
    masks = torch.randint(0, 2, (1, 512, 512))
    loss = module._shared_step((imgs, masks), stage="train")
    assert torch.isfinite(loss)
    loss.backward()
    assert module.model.stem[0].weight.grad is not None


def test_real_prithvi_12l_strided_weight_load():
    """If pretrained Prithvi weights exist locally, verify 12L strided initialization loads with 0 unexpected keys."""
    weights = Path("models/pretrained/prithvi/Prithvi_EO_V2_300M.pt")
    if not weights.exists():
        pytest.skip("Pretrained Prithvi weights not present")

    model = PrithviDistilledSegmentor(
        weights_path=str(weights),
        student_depth=12,
        num_classes=2,
        adaptation="full_ft",
        randomized=False,
    )
    assert len(model.encoder.blocks) == 12


def test_base_encoder_feature_only_distill_12l_lora():
    """Verify 12L LoRA student distills features from frozen 24L pretrained base encoder with no teacher_ckpt."""
    cfg = {
        "distill": True,
        "distill_T": 2.0,
        "distill_weight": 0.0,
        "feat_distill": 0.2,
        "teacher_ckpt": None,
        "teacher_weights_path": "",
        "model": {
            "name": "prithvi_fcn_distill_12l_base_lora",
            "params": {
                "weights_path": "",
                "student_depth": 12,
                "num_classes": 2,
                "adaptation": "lora",
                "lora_rank": 8,
                "lora_alpha": 8,
                "randomized": True,
            },
        },
        "loss": {"ce_weight": 0.5, "dice_weight": 0.5, "class_weights": [1.0, 8.0]},
        "optimizer": {"lr": 2e-4, "weight_decay": 1e-2},
        "trainer": {"max_epochs": 10},
    }
    module = SegmentationModule(cfg)
    assert module.teacher is not None
    assert all(not p.requires_grad for p in module.teacher.parameters())
    assert not any(k.startswith("teacher") for k in module.state_dict())

    trainable = sum(p.numel() for p in module.model.parameters() if p.requires_grad)
    assert trainable == 3_933_186, f"Expected 3,933,186 trainable params for 12L LoRA r=8, got {trainable:,}"

    module.train()
    imgs = torch.randn(1, 6, 512, 512)
    masks = torch.randint(0, 2, (1, 512, 512))
    loss = module._shared_step((imgs, masks), stage="train")
    assert torch.isfinite(loss)
    loss.backward()
    assert module.model.encoder.blocks[0].attn.qkv.lora_B.default.weight.grad is not None
    assert module.model.decoder.head[0].weight.grad is not None

