"""
src/datasets/sa_crop.py — GEO-Bench m-SA-crop-type (10 crop classes, 6 Prithvi bands) loader.

File layout (from scripts/prepare_sa_crop.py):
    data/raw/m-SA-crop-type/chips/<scene_id>.npz   (image: (6, 256, 256), mask: (256, 256))
    data/processed/sa_crop_stats.json              (per-band mean/std on 3,000 train scenes)
    data/splits/sa_crop/
        seed_{42,123,456}/split_{001,010,025,100}pct.json
        val_scenes.json                            (1,000 scenes)
        test_scenes.json                           (1,000 scenes)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class SACropDataset(Dataset):
    """
    Args:
        raw_dir:     data/raw/m-SA-crop-type (contains chips/<scene_id>.npz)
        scene_ids:   List of scene IDs to load.
        stats_path:  data/processed/sa_crop_stats.json
        target_size: Optional int (e.g. 512) to resize chips on the fly.
                     None (default) keeps native 256x256.
        split_label: Label for logging ("training", "validation", "test").
    """

    def __init__(
        self,
        raw_dir: str,
        scene_ids: list[str],
        stats_path: str = "data/processed/sa_crop_stats.json",
        target_size: int | None = None,
        class_remap: list[int] | None = None,
        split_label: str = "training",
    ):
        self.chips_dir = Path(raw_dir) / "chips"
        self.target_size = int(target_size) if target_size is not None else None
        self._remap_lut = np.array(class_remap, dtype=np.int64) if class_remap is not None else None

        with open(stats_path) as f:
            stats = json.load(f)
        self.mean = np.array(stats["mean"], dtype=np.float32)  # (6,)
        self.std = np.array(stats["std"], dtype=np.float32)    # (6,)
        self.std = np.where(self.std < 1e-6, 1.0, self.std)

        self.samples: list[Path] = []
        for sid in scene_ids:
            p = self.chips_dir / f"{sid}.npz"
            if p.exists():
                self.samples.append(p)
            else:
                print(f"[WARN] Missing m-SA-crop-type chip: {p}")

        print(f"[sa_crop/{split_label}] {len(self.samples)} chips loaded (requested {len(scene_ids)})")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        with np.load(self.samples[idx]) as d:
            img = d["image"].astype(np.float32)  # (6, 256, 256)
            mask = d["mask"].astype(np.int64)    # (256, 256) in 0..9

        if self._remap_lut is not None:
            mask = self._remap_lut[mask]

        img = (img - self.mean[:, None, None]) / self.std[:, None, None]
        img_t = torch.from_numpy(img)
        mask_t = torch.from_numpy(mask)

        if self.target_size is not None and img_t.shape[-1] != self.target_size:
            img_t = F.interpolate(
                img_t.unsqueeze(0),
                size=(self.target_size, self.target_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            mask_t = F.interpolate(
                mask_t.unsqueeze(0).unsqueeze(0).float(),
                size=(self.target_size, self.target_size),
                mode="nearest",
            ).squeeze(0).squeeze(0).long()

        return img_t, mask_t


class SACropDataModule(pl.LightningDataModule):
    """
    LightningDataModule for GEO-Bench m-SA-crop-type (10 classes, 3000/1000/1000 split).
    Matches BurnScarDataModule's interface so scripts/train.py works seamlessly.
    """

    def __init__(
        self,
        raw_dir: str = "data/raw/m-SA-crop-type",
        stats_path: str = "data/processed/sa_crop_stats.json",
        split_json: str | None = None,
        val_json: str = "data/splits/sa_crop/val_scenes.json",
        train_full_json: str = "data/splits/sa_crop/seed_42/split_100pct.json",
        target_size: int | None = None,
        class_remap: list[int] | None = None,
        batch_size: int = 8,
        num_workers: int = 4,
    ):
        super().__init__()
        self.raw_dir = raw_dir
        self.stats_path = stats_path
        self.split_json = split_json
        self.val_json = val_json
        self.train_full_json = train_full_json
        self.target_size = target_size
        self.class_remap = class_remap
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        train_split_path = self.split_json or self.train_full_json
        with open(train_split_path) as f:
            td = json.load(f)
        train_ids = td["scenes"]
        print(
            f"[SACropDataModule] Train split: {train_split_path} | "
            f"{len(train_ids)} scenes | {td.get('budget', 1.0)*100:.0f}% | seed={td.get('seed')}"
        )

        with open(self.val_json) as f:
            vd = json.load(f)
        val_ids = vd["scenes"]

        self.train_ds = SACropDataset(
            raw_dir=self.raw_dir,
            scene_ids=train_ids,
            stats_path=self.stats_path,
            target_size=self.target_size,
            class_remap=self.class_remap,
            split_label="training",
        )
        self.val_ds = SACropDataset(
            raw_dir=self.raw_dir,
            scene_ids=val_ids,
            stats_path=self.stats_path,
            target_size=self.target_size,
            class_remap=self.class_remap,
            split_label=vd.get("split", "validation"),
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
