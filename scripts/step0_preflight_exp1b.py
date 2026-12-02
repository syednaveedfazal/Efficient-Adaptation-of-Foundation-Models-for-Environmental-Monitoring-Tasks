"""
scripts/step0_preflight_exp1b.py — Step 0 Pre-Flight + SDPA Microbenchmark for Exp 1B.

Uses the already-trained 10% Prithvi LoRA r=8 checkpoint
(`results/scope_v2/checkpoints/prithvi_fcn_lora_r8_seed_42_split_010pct/epoch=65-val/burn_iou=0.6792.ckpt`)
with all LoRA weights folded into plain nn.Linear (zero retraining) to measure on NVIDIA A40:
  1. Baseline Folded 24L Prithvi LoRA r=8 (accuracy + BS=1/BS=4 FP16 AMP latency)
  2. Persistent Refresh-4 Attn+FFN SATA (direct replace vs. delta-residual unmerge)
  3. Proportional attention (`attn_mask=log(counts)`) vs. `attn_mask=None` (checks SDPA FlashAttn kernel impact)
  4. MLERP (`ToFu`) vs. plain mean merging
  5. MCTF Size Penalty sweep `tau_size in {0.0, 0.05, 0.10, 0.25}` (+ cluster size stats)
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytorch_lightning as pl
import torch
import torch.nn as nn
import yaml

from src.datasets.registry import build_datamodule
from src.models.prithvi_fcn import PrithviFCNSegmentor
from src.models.sata_topolora import build_sata_routing, compute_morans_i, forward_features_persistent_sata
from src.training.module import SegmentationModule

try:
    from torch.utils.flop_counter import FlopCounterMode
    HAS_FLOP_COUNTER = True
except ImportError:
    HAS_FLOP_COUNTER = False


def fold_all_prithvi_lora(seg_model: nn.Module) -> nn.Module:
    for blk in seg_model.encoder.blocks:
        for parent, attr in ((blk.attn, "qkv"), (blk.attn, "proj"), (blk.mlp, "fc1"), (blk.mlp, "fc2")):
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


def measure_latency(model: nn.Module, batch_sizes=(1, 4), warmup=20, iters=100) -> dict:
    device = next(model.parameters()).device
    model.eval()
    out = {}
    for bs in batch_sizes:
        x = torch.randn(bs, 6, 512, 512, device=device, dtype=torch.float32)
        torch.cuda.reset_peak_memory_stats(device)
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
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
        }
    return out


class PostHocPersistentWrapper(nn.Module):
    """Wraps a folded PrithviFCNSegmentor to execute persistent Attn+FFN SATA without modifying its weights."""

    def __init__(self, base_seg: PrithviFCNSegmentor, **sata_kwargs):
        super().__init__()
        self.base_seg = base_seg
        self.sata_kwargs = sata_kwargs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc = self.base_seg.encoder
        if not self.sata_kwargs:
            return self.base_seg(x)
        feats = forward_features_persistent_sata(enc, x, **self.sata_kwargs)
        spatial_feat = enc.prepare_features_for_image_model(feats)[0]
        return self.base_seg.decoder(spatial_feat)


def collect_cluster_stats(base_seg: PrithviFCNSegmentor, loader, device: torch.device, taus=(0.0, 0.05, 0.10, 0.25)) -> dict:
    """Measure Set A cluster size distribution across tau_size at Block 8 on real validation scenes."""
    stats = {str(t): [] for t in taus}
    enc = base_seg.encoder
    base_seg.eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        for b_idx, (imgs, _masks) in enumerate(loader):
            if b_idx >= 8:  # 32 validation scenes
                break
            x = imgs.to(device)
            if len(x.shape) == 4 and enc.patch_embed.input_size[0] == 1:
                x = x.unsqueeze(2)
            sample_shape = x.shape[-3:]
            x = enc.patch_embed(x)
            pos_embed = enc.interpolate_pos_encoding(sample_shape)
            x = x + pos_embed[:, 1:, :]
            cls_tok = (enc.cls_token + pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
            x = torch.cat((cls_tok, x), dim=1)
            for i in range(8):
                x = enc.blocks[i](x)
            s = compute_morans_i(x[:, 1:, :])
            h_n = enc.blocks[8].norm1(x)[:, 1:, :]
            for tau in taus:
                _dst, _inv, counts, _n = build_sata_routing(
                    h_n, s, keep_B=256, merge_ratio=4, tau_size=tau, return_counts=True
                )
                set_a = counts[:, 257:]
                stats[str(tau)].append((set_a.max().item(), set_a.float().std().item()))
    summary = {}
    for k, vals in stats.items():
        summary[k] = {
            "mean_batch_max_cluster_size": round(statistics.mean(v[0] for v in vals), 2),
            "global_max_cluster_size": round(max(v[0] for v in vals), 1),
            "mean_cluster_size_std": round(statistics.mean(v[1] for v in vals), 3),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        default="results/scope_v2/checkpoints/prithvi_fcn_lora_r8_seed_42_split_010pct/epoch=65-val/burn_iou=0.6792.ckpt",
    )
    parser.add_argument("--config", default="configs/prithvi_fcn_lora_r8.yaml")
    parser.add_argument("--split_json", default="data/splits/seed_42/split_010pct.json")
    parser.add_argument("--output", default="results/sata_topolora/step0_preflight_exp1b.json")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    pl.seed_everything(42, workers=True)
    dm = build_datamodule(cfg["data"], split_json=args.split_json)
    dm.setup("validate")

    pl_module = SegmentationModule(cfg)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    pl_module.load_state_dict(ckpt["state_dict"], strict=True)
    pl_module.eval()

    fold_all_prithvi_lora(pl_module.model)
    folded_seg = pl_module.model.to("cuda").eval()

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        logger=False,
        precision=cfg["trainer"].get("precision", "16-mixed"),
    )

    cluster_stats = collect_cluster_stats(folded_seg, dm.val_dataloader(), torch.device("cuda"))
    print("Block-8 Set A cluster size stats vs tau_size:", json.dumps(cluster_stats, indent=2))

    # Configurations covering all Step 0 checks
    specs = [
        ("folded_24l_baseline", "Folded 24L LoRA r=8 (Baseline)", {}),
        (
            "persistent_ref4_replace_mean",
            "Persist Ref-4 (Replace, Mean, prop=False, tau=0.0)",
            dict(start_block=8, keep_B=256, merge_ratio=4, routing_refresh_every=4, use_mlerp=False, tau_size=0.0, proportional_attn=False, unmerge_mode="replace"),
        ),
        (
            "persistent_ref4_delta_mean",
            "Persist Ref-4 (Delta, Mean, prop=False, tau=0.0)",
            dict(start_block=8, keep_B=256, merge_ratio=4, routing_refresh_every=4, use_mlerp=False, tau_size=0.0, proportional_attn=False, unmerge_mode="delta"),
        ),
        (
            "persistent_ref4_delta_mean_prop",
            "Persist Ref-4 (Delta, Mean, prop=True, tau=0.0)",
            dict(start_block=8, keep_B=256, merge_ratio=4, routing_refresh_every=4, use_mlerp=False, tau_size=0.0, proportional_attn=True, unmerge_mode="delta"),
        ),
        (
            "persistent_ref4_delta_mlerp",
            "Persist Ref-4 (Delta, MLERP, prop=False, tau=0.0)",
            dict(start_block=8, keep_B=256, merge_ratio=4, routing_refresh_every=4, use_mlerp=True, tau_size=0.0, proportional_attn=False, unmerge_mode="delta"),
        ),
        (
            "persistent_ref4_delta_mlerp_prop",
            "Persist Ref-4 (Delta, MLERP, prop=True, tau=0.0)",
            dict(start_block=8, keep_B=256, merge_ratio=4, routing_refresh_every=4, use_mlerp=True, tau_size=0.0, proportional_attn=True, unmerge_mode="delta"),
        ),
        (
            "persistent_ref4_delta_mlerp_tau005",
            "Persist Ref-4 (Delta, MLERP, prop=False, tau=0.05)",
            dict(start_block=8, keep_B=256, merge_ratio=4, routing_refresh_every=4, use_mlerp=True, tau_size=0.05, proportional_attn=False, unmerge_mode="delta"),
        ),
        (
            "persistent_ref4_delta_mlerp_tau010",
            "Persist Ref-4 (Delta, MLERP, prop=False, tau=0.10)",
            dict(start_block=8, keep_B=256, merge_ratio=4, routing_refresh_every=4, use_mlerp=True, tau_size=0.10, proportional_attn=False, unmerge_mode="delta"),
        ),
        (
            "persistent_ref4_delta_mlerp_tau025",
            "Persist Ref-4 (Delta, MLERP, prop=False, tau=0.25)",
            dict(start_block=8, keep_B=256, merge_ratio=4, routing_refresh_every=4, use_mlerp=True, tau_size=0.25, proportional_attn=False, unmerge_mode="delta"),
        ),
    ]

    report = {
        "device": torch.cuda.get_device_name(0),
        "ckpt": args.ckpt,
        "cluster_stats": cluster_stats,
        "modes": {},
    }

    for key, label, skw in specs:
        wrapper = PostHocPersistentWrapper(folded_seg, **skw).to("cuda").eval()
        pl_module.model = wrapper
        res = trainer.validate(pl_module, datamodule=dm, verbose=False)[0]
        metrics = {k.replace("val/", ""): round(float(v), 6) for k, v in res.items()}
        wrapper.to("cuda").eval()
        lat = measure_latency(wrapper, batch_sizes=(1, 4))

        fwd_2mac = None
        if HAS_FLOP_COUNTER:
            x1 = torch.randn(1, 6, 512, 512, device="cuda")
            with torch.no_grad(), FlopCounterMode(display=False) as fc:
                _ = wrapper(x1)
            fwd_2mac = round(fc.get_total_flops() / 1e9, 4)

        report["modes"][key] = {
            "label": label,
            "sata_kwargs": skw,
            "uniform_fwd_gflops_2mac": fwd_2mac,
            "metrics": metrics,
            "latency": lat,
        }
        print(
            f"[{label:48s}] GFLOPs={fwd_2mac} | BurnIoU={metrics['burn_iou']:.4f} | "
            f"MeanIoU={metrics['mean_iou']:.4f} | Rec={metrics['burn_recall']*100:.2f}% | "
            f"BS=1: {lat['bs_1']['ms_per_image']:.2f} ms | "
            f"BS=4: {lat['bs_4']['ms_per_image']:.2f} ms ({lat['bs_4']['throughput_imgs_per_s']:.1f} img/s)"
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Step 0 report to {out_path}")


if __name__ == "__main__":
    main()
