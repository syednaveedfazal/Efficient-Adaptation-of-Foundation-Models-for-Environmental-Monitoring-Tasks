"""
scripts/train_lora_teacher.py — Train a matched-budget Prithvi LoRA r=8 teacher checkpoint
without overwriting baseline results/metrics/*.json files.
"""

import argparse
import json
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.plugins.environments import SLURMEnvironment

from src.datasets.registry import build_datamodule
from src.training.module import build_module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/prithvi_fcn_lora_r8.yaml")
    parser.add_argument("--split_json", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cfg["seed"] = args.seed
    pl.seed_everything(args.seed, workers=True)

    dm = build_datamodule(cfg["data"], split_json=args.split_json)
    model = build_module(cfg)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_cb = ModelCheckpoint(
        dirpath=str(out_dir),
        filename="{epoch:02d}-{val/burn_iou:.4f}",
        monitor="val/burn_iou",
        mode="max",
        save_top_k=1,
    )
    callbacks = [
        ckpt_cb,
        EarlyStopping(monitor="val/burn_iou", patience=cfg["trainer"]["patience"], mode="max"),
    ]
    logger = CSVLogger(save_dir=str(out_dir), name="teacher_log")

    trainer = pl.Trainer(
        max_epochs=cfg["trainer"]["max_epochs"],
        accelerator="auto",
        devices="auto",
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
        precision=cfg["trainer"].get("precision", "16-mixed"),
        plugins=[SLURMEnvironment(auto_requeue=False)],
    )
    trainer.fit(model, datamodule=dm)
    best_ckpt = ckpt_cb.best_model_path
    best_score = float(ckpt_cb.best_model_score.item()) if ckpt_cb.best_model_score is not None else 0.0
    print(f"[Teacher] Best checkpoint: {best_ckpt} (val/burn_iou={best_score:.4f})")
    meta_path = out_dir / "teacher_meta.json"
    with open(meta_path, "w") as f:
        json.dump({"best_ckpt": best_ckpt, "best_burn_iou": best_score, "split_json": args.split_json}, f, indent=2)


if __name__ == "__main__":
    main()
