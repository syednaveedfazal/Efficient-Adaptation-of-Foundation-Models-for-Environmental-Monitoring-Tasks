"""Verification tests for GEO-Bench m-SA-crop-type dataset, splits, and multi-class Prithvi path."""

import json
from pathlib import Path
import torch

from src.datasets.registry import build_datamodule
from src.models.prithvi_fcn import PrithviFCNSegmentor
from src.training.losses import build_loss


SPLIT_ROOT = Path("data/splits/sa_crop")


def test_official_splits_and_disjointness():
    val_ids = set(json.load(open(SPLIT_ROOT / "val_scenes.json"))["scenes"])
    test_ids = set(json.load(open(SPLIT_ROOT / "test_scenes.json"))["scenes"])
    assert len(val_ids) == 1000
    assert len(test_ids) == 1000
    assert val_ids.isdisjoint(test_ids)

    expected_counts = {"001pct": 30, "010pct": 300, "025pct": 750, "100pct": 3000}
    for seed in (42, 123, 456):
        prev = []
        for tag in ("001pct", "010pct", "025pct", "100pct"):
            d = json.load(open(SPLIT_ROOT / f"seed_{seed}" / f"split_{tag}.json"))
            scenes = d["scenes"]
            assert d["seed"] == seed
            assert len(scenes) == expected_counts[tag]
            assert len(set(scenes)) == len(scenes)
            assert scenes[: len(prev)] == prev, f"Split {tag} not strictly nested for seed {seed}"
            assert set(scenes).isdisjoint(val_ids)
            assert set(scenes).isdisjoint(test_ids)
            prev = scenes


def test_datamodule_shapes_and_stats():
    dm = build_datamodule(
        {
            "name": "sa_crop",
            "params": {
                "raw_dir": "data/raw/m-SA-crop-type",
                "stats_path": "data/processed/sa_crop_stats.json",
                "val_json": "data/splits/sa_crop/val_scenes.json",
                "batch_size": 4,
                "num_workers": 0,
            },
        },
        split_json="data/splits/sa_crop/seed_42/split_010pct.json",
    )
    dm.setup()
    assert len(dm.train_ds) == 300
    assert len(dm.val_ds) == 1000

    imgs, masks = next(iter(dm.train_dataloader()))
    assert imgs.shape == (4, 6, 256, 256)
    assert masks.shape == (4, 256, 256)
    assert imgs.dtype == torch.float32
    assert masks.dtype == torch.int64
    assert torch.isfinite(imgs).all()
    assert masks.min().item() >= 0 and masks.max().item() <= 9


def test_prithvi_10class_256_smoke():
    model = PrithviFCNSegmentor(
        weights_path="",
        num_classes=10,
        adaptation="lora",
        lora_rank=8,
        lora_alpha=8,
        img_size=256,
        randomized=True,
    )
    criterion = build_loss({"ce_weight": 0.5, "dice_weight": 0.5, "class_weights": None})
    x = torch.randn(2, 6, 256, 256)
    y = torch.randint(0, 10, (2, 256, 256))
    logits = model(x)
    assert logits.shape == (2, 10, 256, 256)
    loss = criterion(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
