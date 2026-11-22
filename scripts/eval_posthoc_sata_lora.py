"""
scripts/eval_posthoc_sata_lora.py — Train Prithvi LoRA r=8 (10% split, seed=42) once,
then evaluate zero-retraining inference deployment modes on the exact same trained weights:
  1. Unmerged Prithvi LoRA r=8 (baseline)
  2. Folded Weights (merge qkv, proj, fc1, fc2 LoRA into plain nn.Linear)
  3. Folded + Post-Hoc 4:1 SATA Dynamic (16x, Blocks 8-23)
  4. Folded + Post-Hoc 4:1 SATA Refresh-4 (4x, Blocks 8, 12, 16, 20)
  5. Folded + Post-Hoc 4:1 SATA Cached (1x, Block 8 reused across 8-23)
  6. Folded + Post-Hoc 4:1 Random Merge (16x control)
  7. Folded + Post-Hoc 2:1 SATA Refresh-4 (4x, gentler 2:1 background merge)

Measures BOTH exact 264-scene validation metrics (via PyTorch Lightning trainer.validate)
AND real NVIDIA A40 FP16 AMP wall-clock latency (BS=1 and BS=4) for every mode.
"""

import argparse
import copy
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import yaml
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.plugins.environments import SLURMEnvironment

from src.datasets.registry import build_datamodule
from src.models.sata_topolora import SataMultiMergeBlock
from src.training.module import build_module


def fold_all_prithvi_lora(seg_model: nn.Module) -> nn.Module:
    """Fold all PEFT LoRA adapters (attn.qkv, attn.proj, mlp.fc1, mlp.fc2) into plain nn.Linear."""
    for blk in seg_model.encoder.blocks:
        inner = blk.block if isinstance(blk, SataMultiMergeBlock) else blk
        for parent, attr in (
            (inner.attn, "qkv"),
            (inner.attn, "proj"),
            (inner.mlp, "fc1"),
            (inner.mlp, "fc2"),
        ):
            mod = getattr(parent, attr, None)
            if mod is not None and hasattr(mod, "base_layer") and hasattr(mod, "lora_A"):
                if hasattr(mod, "merge"):
                    mod.merge()
                base = mod.base_layer
                plain = nn.Linear(
                    base.in_features,
                    base.out_features,
                    bias=base.bias is not None,
                    device=base.weight.device,
                    dtype=base.weight.dtype,
                )
                plain.weight.data.copy_(base.weight.data)
                if base.bias is not None:
                    plain.bias.data.copy_(base.bias.data)
                setattr(parent, attr, plain)
    return seg_model


def unwrap_sata_blocks(seg_model: nn.Module, hook_handles: list) -> None:
    """Restore raw ViT blocks and remove any routing-cache hooks."""
    for h in hook_handles:
        h.remove()
    hook_handles.clear()
    for i, blk in enumerate(seg_model.encoder.blocks):
        if isinstance(blk, SataMultiMergeBlock):
            seg_model.encoder.blocks[i] = blk.block


def wrap_posthoc_sata(
    seg_model: nn.Module,
    start_block: int = 8,
    keep_B: int = 256,
    merge_ratio: int = 4,
    scoring: str = "morans_i",
    refresh_every: int = 1,
) -> list:
    """Wrap Blocks [start_block..23] of an already-trained PrithviFCNSegmentor with SATA."""
    use_cache = refresh_every != 1
    cache = {} if use_cache else None
    num_blocks = len(seg_model.encoder.blocks)
    for i in range(start_block, num_blocks):
        if cache is None:
            refresh_here = True
        elif refresh_every > 1:
            refresh_here = ((i - start_block) % refresh_every) == 0
        else:  # refresh_every == 0 -> static Block 8 only
            refresh_here = (i == start_block)
        seg_model.encoder.blocks[i] = SataMultiMergeBlock(
            seg_model.encoder.blocks[i],
            keep_B=keep_B,
            merge_ratio=merge_ratio,
            scoring=scoring,
            routing_cache=cache,
            refresh_routing=refresh_here,
        )

    handles = []
    if cache is not None:
        handles.append(seg_model.encoder.register_forward_pre_hook(lambda *_a: cache.clear()))
        handles.append(seg_model.encoder.register_forward_hook(lambda *_a: cache.clear()))
    return handles


def measure_latency(model: nn.Module, batch_sizes=(1, 4), warmup=20, iters=100) -> dict:
    """Measure unhooked FP16 AMP wall-clock latency via CUDA events."""
    device = next(model.parameters()).device
    model.eval()
    out = {}
    for bs in batch_sizes:
        x = torch.randn(bs, 6, 512, 512, device=device, dtype=torch.float32)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            for _ in range(warmup):
                _ = model(x)
            torch.cuda.synchronize(device)
            times = []
            for _ in range(iters):
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                _ = model(x)
                e_ev.record()
                torch.cuda.synchronize(device)
                times.append(s_ev.elapsed_time(e_ev))
        med = statistics.median(times)
        mean = statistics.mean(times)
        out[f"bs_{bs}"] = {
            "median_batch_ms": round(med, 3),
            "ms_per_image": round(med / bs, 3),
            "mean_ms_per_image": round(mean / bs, 3),
            "throughput_imgs_per_s": round(1000.0 * bs / med, 2),
        }
    return out


def eval_mode(trainer: pl.Trainer, pl_module: pl.LightningModule, dm, label: str) -> dict:
    """Run Lightning 264-scene validation + CUDA FP16 latency benchmark for current model state."""
    pl.seed_everything(42, workers=True)
    res = trainer.validate(pl_module, datamodule=dm, verbose=False)[0]
    metrics = {k.replace("val/", ""): round(float(v), 6) for k, v in res.items()}
    pl_module.model.to("cuda").eval()
    latency = measure_latency(pl_module.model, batch_sizes=(1, 4))
    print(
        f"[{label:40s}] Burn IoU={metrics['burn_iou']:.4f} | Mean IoU={metrics['mean_iou']:.4f} | "
        f"Dice={metrics['burn_dice']:.4f} | Acc={metrics['pixel_accuracy']*100:.2f}% | "
        f"BS=1: {latency['bs_1']['ms_per_image']:.2f} ms | "
        f"BS=4: {latency['bs_4']['ms_per_image']:.2f} ms ({latency['bs_4']['throughput_imgs_per_s']:.1f} img/s)"
    )
    return {"label": label, "metrics": metrics, "latency": latency}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/prithvi_fcn_lora_r8.yaml")
    parser.add_argument("--split_json", default="data/splits/seed_42/split_010pct.json")
    parser.add_argument("--ckpt_dir", default="/tmp/s07akhan_posthoc_lora_ckpt")
    parser.add_argument("--output", default="results/sata_topolora/posthoc_sata_lora_eval.json")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    pl.seed_everything(seed, workers=True)

    ckpt_dir = Path(args.ckpt_dir)
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dm = build_datamodule(cfg["data"], split_json=args.split_json)
    pl_module = build_module(cfg)

    callbacks = [
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="{epoch:02d}-{val/burn_iou:.4f}",
            monitor="val/burn_iou",
            mode="max",
            save_top_k=1,
        ),
        EarlyStopping(monitor="val/burn_iou", patience=cfg["trainer"]["patience"], mode="max"),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    logger = CSVLogger(save_dir="/tmp/s07akhan_posthoc_lora_logs", name="prithvi_fcn_lora_r8_posthoc")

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

    t0 = time.time()
    trainer.fit(pl_module, datamodule=dm)
    train_secs = round(time.time() - t0, 2)
    best_ckpt = trainer.checkpoint_callback.best_model_path
    print(f"\nFinished training Prithvi LoRA r=8 in {train_secs}s | Best ckpt: {best_ckpt}\n")

    # Load exact best checkpoint weights into pl_module
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    pl_module.load_state_dict(ckpt["state_dict"], strict=True)
    pl_module.eval()

    results = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "config": args.config,
        "split_json": args.split_json,
        "seed": seed,
        "train_duration_seconds": train_secs,
        "best_ckpt": str(best_ckpt),
        "modes": {},
    }

    # 1. Baseline: Unmerged LoRA r=8
    results["modes"]["lora_r8_unmerged"] = eval_mode(
        trainer, pl_module, dm, "Prithvi LoRA r=8 (Unmerged)"
    )

    # 2. Fold all LoRA weights (qkv, proj, fc1, fc2) into plain nn.Linear
    fold_all_prithvi_lora(pl_module.model)
    results["modes"]["lora_r8_folded"] = eval_mode(
        trainer, pl_module, dm, "Prithvi 24L LoRA (Folded Weights)"
    )

    # 3-7. Zero-retraining Post-Hoc SATA modes on the exact folded weights
    posthoc_specs = [
        ("folded_sata_4to1_dynamic16", "Folded + Post-Hoc 4:1 SATA (16x Dynamic)", 4, "morans_i", 1),
        ("folded_sata_4to1_refresh4",  "Folded + Post-Hoc 4:1 SATA (4x Refresh-4)", 4, "morans_i", 4),
        ("folded_sata_4to1_cached1",   "Folded + Post-Hoc 4:1 SATA (1x Blk-8 Cached)", 4, "morans_i", 0),
        ("folded_sata_4to1_random16",  "Folded + Post-Hoc 4:1 Random Merge (16x Ctrl)", 4, "random", 1),
        ("folded_sata_2to1_refresh4",  "Folded + Post-Hoc 2:1 SATA (4x Refresh-4)", 2, "morans_i", 4),
    ]

    for key, label, ratio, scoring, refresh_every in posthoc_specs:
        handles = wrap_posthoc_sata(
            pl_module.model,
            start_block=8,
            keep_B=256,
            merge_ratio=ratio,
            scoring=scoring,
            refresh_every=refresh_every,
        )
        results["modes"][key] = eval_mode(trainer, pl_module, dm, label)
        unwrap_sata_blocks(pl_module.model, handles)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved post-hoc SATA evaluation report to {out_path}")

    # Clean up node-local temp dirs
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    shutil.rmtree("/tmp/s07akhan_posthoc_lora_logs", ignore_errors=True)


if __name__ == "__main__":
    main()
