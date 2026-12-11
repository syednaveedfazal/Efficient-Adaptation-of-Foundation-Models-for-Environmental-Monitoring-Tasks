"""
scripts/download_sa_crop.py — Download GEO-Bench v1.0 m-SA-crop-type from Hugging Face.

Source: recursix/geo-bench-1.0 -> segmentation_v1.0/m-SA-crop-type.zip (~1.43 GB)
Destination: data/raw/m-SA-crop-type/

Usage:
    python scripts/download_sa_crop.py --out_dir data/raw/m-SA-crop-type
"""

import argparse
import zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download


def main():
    parser = argparse.ArgumentParser(description="Download GEO-Bench m-SA-crop-type")
    parser.add_argument("--out_dir", default="data/raw/m-SA-crop-type")
    parser.add_argument("--repo_id", default="recursix/geo-bench-1.0")
    parser.add_argument("--filename", default="segmentation_v1.0/m-SA-crop-type.zip")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[download_sa_crop] Downloading {args.repo_id}/{args.filename} ...")
    zip_path = Path(
        hf_hub_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            filename=args.filename,
        )
    )
    print(f"[download_sa_crop] Cached zip at: {zip_path} ({zip_path.stat().st_size / 1e9:.2f} GB)")

    print(f"[download_sa_crop] Extracting to {out_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)

    # Report top-level contents
    entries = sorted(p.name for p in out_dir.iterdir())
    print(f"[download_sa_crop] Done. Top-level entries in {out_dir}: {entries[:20]}")


if __name__ == "__main__":
    main()
