"""Tests for the KD-ladder plumbing: block selection, pooled IoU, per-seed teacher lookup."""

import pytest
import torch

from src.models.distill_models import _remap_prithvi_depth_state_dict
from src.training.module import SegmentationModule, build_teacher


def _fake_sd(depth=24):
    sd = {f"encoder.blocks.{i}.mlp.fc1.weight": torch.full((1,), float(i)) for i in range(depth)}
    sd["encoder.pos_embed"] = torch.zeros(1)
    sd["encoder.norm.weight"] = torch.ones(1)
    return sd


def test_default_remap_is_strided_even_blocks():
    out = _remap_prithvi_depth_state_dict(_fake_sd(), student_depth=12)
    assert [out[f"encoder.blocks.{j}.mlp.fc1.weight"].item() for j in range(12)] == list(range(0, 24, 2))
    assert "encoder.pos_embed" not in out and "encoder.norm.weight" in out


def test_custom_block_indices_odd_blocks():
    odd = list(range(1, 24, 2))
    out = _remap_prithvi_depth_state_dict(_fake_sd(), student_depth=12, block_indices=odd)
    assert [out[f"encoder.blocks.{j}.mlp.fc1.weight"].item() for j in range(12)] == odd
    assert not any(k.startswith("encoder.blocks.12.") for k in out)


@pytest.mark.parametrize("bad", [list(range(11)), [0] * 12, list(range(13, 25))])
def test_block_indices_validation(bad):
    with pytest.raises(ValueError):
        _remap_prithvi_depth_state_dict(_fake_sd(), student_depth=12, block_indices=bad)


class _Holder:
    """Bare object exposing just what the pooled-IoU helpers touch."""
    cfg = {"model": {"params": {"num_classes": 2}}}
    device = torch.device("cpu")
    ignore_index = -100
    on_validation_epoch_start = SegmentationModule.on_validation_epoch_start
    _accumulate_pooled = SegmentationModule._accumulate_pooled


def test_pooled_iou_differs_from_batch_mean():
    h = _Holder()
    h.on_validation_epoch_start()
    # batch 1: tiny scar, fully missed; batch 2: big scar, fully hit
    m1 = torch.zeros(1, 4, 4, dtype=torch.long); m1[0, 0, 0] = 1
    m2 = torch.ones(1, 4, 4, dtype=torch.long)
    logits1 = torch.stack([torch.ones(1, 4, 4), torch.zeros(1, 4, 4)], 1)   # predicts all 0
    logits2 = torch.stack([torch.zeros(1, 4, 4), torch.ones(1, 4, 4)], 1)   # predicts all 1
    h._accumulate_pooled(logits1, m1)
    h._accumulate_pooled(logits2, m2)
    tp, fp, fn = h._pool[1].tolist()
    assert (tp, fp, fn) == (16, 0, 1)
    assert tp / (tp + fp + fn) == pytest.approx(16 / 17)  # batch mean would be 0.5


def test_teacher_glob_must_match_exactly_one(tmp_path):
    cfg = {
        "seed": 7,
        "teacher_ckpt": str(tmp_path / "t_seed_{seed}" / "*" / "*.ckpt"),
        "model": {"params": {"num_classes": 2}},
    }
    with pytest.raises(FileNotFoundError, match="matched 0"):
        build_teacher(cfg)
    for name in ("a", "b"):
        d = tmp_path / "t_seed_7" / name
        d.mkdir(parents=True)
        (d / "x.ckpt").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="matched 2"):
        build_teacher(cfg)


def test_multistage_feature_loss_zero_when_matched_and_scale_invariant():
    from src.training.module import multistage_feature_loss
    torch.manual_seed(0)
    t_blocks = [torch.randn(2, 5, 8) for _ in range(24)]
    s_blocks = [t_blocks[2 * i + 1] * 7.0 for i in range(12)]   # same direction, bigger scale
    pairs = [[2, 5], [5, 11], [8, 17]]
    assert multistage_feature_loss(s_blocks, t_blocks, pairs).item() < 1e-6
    s_blocks[5] = torch.randn(2, 5, 8)
    assert multistage_feature_loss(s_blocks, t_blocks, pairs).item() > 0.1


# ── m-SA-crop-type (256×256, 5 classes) support ─────────────────────────────

def test_student_runs_at_256_with_5_classes():
    from src.models.distill_models import PrithviDistilledSegmentor
    m = PrithviDistilledSegmentor(weights_path="", student_depth=2, num_classes=5, adaptation="lora",
                                  lora_rank=4, lora_alpha=4, randomized=True, img_size=256).train()
    out = m(torch.randn(1, 6, 256, 256))
    assert out.shape == (1, 5, 256, 256)
    assert m.last_spatial_features.shape == (1, 1024, 16, 16)
    assert m.get_token_counts()[0] == [257, 257]


SA_TEACHER = "results/checkpoints/sa_crop5_prithvi_fcn_lora_r8_seed_{seed}_{split}/*/*.ckpt"


@pytest.mark.skipif(
    not __import__("glob").glob(SA_TEACHER.format(seed=42, split="split_010pct")),
    reason="SA-crop 5-class baseline checkpoint not present",
)
def test_teacher_from_real_slim_sacrop_checkpoint():
    cfg = {
        "seed": 42, "split_tag": "split_010pct", "distill_weight": 1.0,
        "teacher_ckpt": SA_TEACHER,
        "teacher_weights_path": "models/pretrained/prithvi/Prithvi_EO_V2_300M.pt",
        "teacher_lora_rank": 8, "teacher_lora_alpha": 8,
        "model": {"params": {"num_classes": 5, "img_size": 256}},
    }
    t = build_teacher(cfg)
    assert not any(p.requires_grad for p in t.parameters())
    with torch.no_grad():
        out = t(torch.randn(1, 6, 256, 256))
    assert out.shape == (1, 5, 256, 256)
