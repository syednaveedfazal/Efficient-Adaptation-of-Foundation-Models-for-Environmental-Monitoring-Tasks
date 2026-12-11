"""
scripts/prepare_sa_crop.py — Prepare GEO-Bench m-SA-crop-type for Prithvi-EO-2.0-300M.

What this script does
---------------------
1. Streams directly from the cached GEO-Bench m-SA-crop-type.zip (avoiding 9.24 GB full
   13-band extraction on quota-constrained storage).
2. Extracts ONLY the 6 Prithvi-EO-2.0 canonical Sentinel-2 bands:
       [02 - Blue, 03 - Green, 04 - Red, 08A - Vegetation Red Edge, 11 - SWIR, 12 - SWIR]
   plus the 10-class segmentation mask (0..9), saving each chip compactly to:
       data/raw/m-SA-crop-type/chips/<scene_id>.npz
3. Preserves the official GEO-Bench 3,000 / 1,000 / 1,000 train/val/test partition:
       data/splits/sa_crop/val_scenes.json   (1,000 scenes)
       data/splits/sa_crop/test_scenes.json  (1,000 scenes)
4. Generates strictly nested label-budget splits using the exact same seeds (42, 123, 456)
   and shuffle logic as scripts/prepare_dataset.py (HLS Burn Scars):
       data/splits/sa_crop/seed_{42,123,456}/split_{001,010,025,100}pct.json
5. Computes per-band (mean, std) strictly on the 3,000 training chips, per-class pixel
   counts, and 32x32 superpatch uniformity stats -> data/processed/sa_crop_stats.json.

Usage:
    python scripts/prepare_sa_crop.py \
        --zip_path <path/to/m-SA-crop-type.zip> \
        --out_dir  data/raw/m-SA-crop-type \
        --stats_out data/processed/sa_crop_stats.json \
        --split_dir data/splits/sa_crop
"""

from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

PRITHVI_BANDS = [
    "02_-_Blue",
    "03_-_Green",
    "04_-_Red",
    "08A_-_Vegetation_Red_Edge",
    "11_-_SWIR",
    "12_-_SWIR",
]
PRITHVI_BAND_NAMES = ["Blue (B02)", "Green (B03)", "Red (B04)", "Narrow NIR (B8A)", "SWIR1 (B11)", "SWIR2 (B12)"]

SEEDS = [42, 123, 456]
LABEL_BUDGETS = [0.01, 0.10, 0.25, 1.00]
NUM_CLASSES = 10


def _convert_chunk(args_tuple):
    zip_path, scene_ids, chips_dir = args_tuple
    chips_dir = Path(chips_dir)
    results = []

    with zipfile.ZipFile(zip_path, "r") as zf, tempfile.TemporaryDirectory(prefix="sacrop_") as tmpd:
        tmpd = Path(tmpd)
        for sid in scene_ids:
            out_npz = chips_dir / f"{sid}.npz"
            h5_member = f"m-SA-crop-type/{sid}.hdf5"
            tmp_h5 = tmpd / f"{sid}.hdf5"
            with open(tmp_h5, "wb") as f:
                f.write(zf.read(h5_member))

            bands = []
            for bname in PRITHVI_BANDS:
                sd_path = f'HDF5:"{tmp_h5}"://{bname}'
                with rasterio.open(sd_path) as src:
                    bands.append(src.read(1))
            img = np.stack(bands, axis=0)  # (6, 256, 256)

            lbl_path = f'HDF5:"{tmp_h5}"://label'
            with rasterio.open(lbl_path) as src:
                mask = src.read(1)  # (256, 256)

            tmp_h5.unlink(missing_ok=True)

            # Store compactly without precision loss
            if img.min() >= 0 and img.max() <= 255:
                img_store = img.astype(np.uint8)
            else:
                img_store = img.astype(np.int16)
            mask_store = mask.astype(np.uint8)

            np.savez_compressed(out_npz, image=img_store, mask=mask_store)

            # Summary stats for aggregation
            img_f = img.astype(np.float64)
            b_sum = img_f.sum(axis=(1, 2))
            b_sq = (img_f ** 2).sum(axis=(1, 2))
            n_pix = int(mask.size)
            cls_counts = np.bincount(mask_store.ravel(), minlength=NUM_CLASSES)

            # 32x32 superpatch uniformity (8x8 = 64 superpatches per 256x256 image)
            sp = mask_store.reshape(8, 32, 8, 32).transpose(0, 2, 1, 3).reshape(64, 1024)
            sp_single_rate = float((sp.min(axis=-1) == sp.max(axis=-1)).mean())

            results.append((sid, b_sum, b_sq, n_pix, cls_counts, sp_single_rate))
    return results


def create_nested_splits(train_scenes: list[str], val_scenes: list[str], test_scenes: list[str], split_dir: Path):
    split_dir.mkdir(parents=True, exist_ok=True)

    # Sort deterministically before shuffling (identical convention to prepare_dataset.py)
    train_sorted = sorted(train_scenes)
    val_sorted = sorted(val_scenes)
    test_sorted = sorted(test_scenes)

    with open(split_dir / "val_scenes.json", "w") as f:
        json.dump({"split": "validation", "n_scenes": len(val_sorted), "scenes": val_sorted}, f, indent=2)
    with open(split_dir / "test_scenes.json", "w") as f:
        json.dump({"split": "test", "n_scenes": len(test_sorted), "scenes": test_sorted}, f, indent=2)

    for seed in SEEDS:
        rng = random.Random(seed)
        shuffled = train_sorted.copy()
        rng.shuffle(shuffled)

        seed_dir = split_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        for budget in LABEL_BUDGETS:
            n = max(1, int(len(train_sorted) * budget))
            pct = int(round(budget * 100))
            out_file = seed_dir / f"split_{pct:03d}pct.json"
            with open(out_file, "w") as f:
                json.dump(
                    {
                        "seed": seed,
                        "budget": budget,
                        "n_scenes": n,
                        "scenes": shuffled[:n],
                    },
                    f,
                    indent=2,
                )
    print(f"[prepare_sa_crop] Saved splits in {split_dir} (seeds={SEEDS}, budgets={LABEL_BUDGETS})")


def main():
    parser = argparse.ArgumentParser(description="Prepare GEO-Bench m-SA-crop-type (6 Prithvi bands)")
    parser.add_argument(
        "--zip_path",
        default="/home/s07akhan/.cache/huggingface/hub/datasets--recursix--geo-bench-1.0/snapshots/1e5754337032f097396db62cc15a5ff88f4618e8/segmentation_v1.0/m-SA-crop-type.zip",
    )
    parser.add_argument("--out_dir", default="data/raw/m-SA-crop-type")
    parser.add_argument("--stats_out", default="data/processed/sa_crop_stats.json")
    parser.add_argument("--split_dir", default="data/splits/sa_crop")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    zip_path = Path(args.zip_path)
    out_dir = Path(args.out_dir)
    chips_dir = out_dir / "chips"
    chips_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        partition = json.loads(zf.read("m-SA-crop-type/default_partition.json").decode())

    train_ids = list(partition["train"])
    val_ids = list(partition["valid"])
    test_ids = list(partition["test"])
    all_ids = train_ids + val_ids + test_ids
    train_set = set(train_ids)
    val_set = set(val_ids)
    print(f"[prepare_sa_crop] Official partition: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")

    # Split into chunks for multiprocessing
    n_workers = max(1, min(args.workers, os.cpu_count() or 1))
    chunk_size = (len(all_ids) + n_workers - 1) // n_workers
    chunks = [
        (str(zip_path), all_ids[i : i + chunk_size], str(chips_dir))
        for i in range(0, len(all_ids), chunk_size)
    ]

    tr_sums = np.zeros(6, dtype=np.float64)
    tr_sq = np.zeros(6, dtype=np.float64)
    tr_pix = 0
    cls_counts = {
        "train": np.zeros(NUM_CLASSES, dtype=np.int64),
        "val": np.zeros(NUM_CLASSES, dtype=np.int64),
        "test": np.zeros(NUM_CLASSES, dtype=np.int64),
    }
    sp_rates = {"train": [], "val": [], "test": []}

    print(f"[prepare_sa_crop] Converting {len(all_ids)} chips (6 Prithvi bands + mask) with {n_workers} workers ...")
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_convert_chunk, ch) for ch in chunks]
        for fut in as_completed(futs):
            for sid, b_sum, b_sq, n_pix, cc, spr in fut.result():
                done += 1
                if sid in train_set:
                    tr_sums += b_sum
                    tr_sq += b_sq
                    tr_pix += n_pix
                    cls_counts["train"] += cc
                    sp_rates["train"].append(spr)
                elif sid in val_set:
                    cls_counts["val"] += cc
                    sp_rates["val"].append(spr)
                else:
                    cls_counts["test"] += cc
                    sp_rates["test"].append(spr)
            print(f"  progress: {done}/{len(all_ids)} chips converted")

    means = (tr_sums / tr_pix).tolist()
    var = np.clip((tr_sq / tr_pix) - (tr_sums / tr_pix) ** 2, 0.0, None)
    stds = (var ** 0.5).tolist()

    stats = {
        "dataset": "m-SA-crop-type",
        "source": "recursix/geo-bench-1.0/segmentation_v1.0/m-SA-crop-type.zip",
        "bands": PRITHVI_BANDS,
        "band_names": PRITHVI_BAND_NAMES,
        "img_size": 256,
        "num_classes": NUM_CLASSES,
        "mean": means,
        "std": stds,
        "n_train_pixels": int(tr_pix),
        "class_pixel_counts": {k: v.tolist() for k, v in cls_counts.items()},
        "superpatch_32x32_single_class_rate": {
            k: {
                "mean": float(np.mean(v)),
                "median": float(np.median(v)),
                "min": float(np.min(v)),
                "p10": float(np.percentile(v, 10)),
            }
            for k, v in sp_rates.items()
        },
    }

    stats_out = Path(args.stats_out)
    stats_out.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_out, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[prepare_sa_crop] Saved training band stats to {stats_out}")
    print(f"  mean: {[round(x, 3) for x in means]}")
    print(f"  std : {[round(x, 3) for x in stds]}")
    print(f"  32x32 superpatch single-class rate (val): {100*stats['superpatch_32x32_single_class_rate']['val']['mean']:.1f}%")

    create_nested_splits(train_ids, val_ids, test_ids, Path(args.split_dir))


if __name__ == "__main__":
    main()
