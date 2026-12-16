"""
scripts/benchmark_latency.py — Wall-clock GPU inference latency & uniform FLOP benchmark.

Measures real NVIDIA GPU wall-clock latency (ms/image, images/s) with FP16 AMP,
cuda.Event synchronization, itemized ViT component timing (Self-Attention vs
Moran's I + Merge/Unmerge overhead vs FFN vs Decoder), and uniform 2*MAC forward
FLOPs via PyTorch FlopCounterMode across CNN and Prithvi ViT baselines.

Usage:
    python scripts/benchmark_latency.py --output results/sata_topolora/latency_benchmark.json
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch

import src.models.sata_topolora as sata_mod
from src.models.distill_models import PrithviDistilledSegmentor, ResNet18FCNSegmentor
from src.models.prithvi_fcn import PrithviFCNSegmentor
from src.models.sata_topolora import PrithviFCNSataTopoLoRASegmentor
from src.models.cts_prithvi import PrithviFCNCTSSegmentor
from src.models.unet import UNet
from src.utils.flops import count_encoder_flops, get_model_training_gflops

try:
    from torch.utils.flop_counter import FlopCounterMode
    HAS_FLOP_COUNTER = True
except ImportError:
    HAS_FLOP_COUNTER = False


def build_benchmark_models():
    """Instantiate all benchmarked architectures cleanly without pretrained weight I/O."""
    unet_cfg_path = ROOT / "configs" / "unet_scratch.yaml"
    with open(unet_cfg_path) as f:
        unet_params = yaml.safe_load(f)["model"]["params"]

    return [
        (
            "resnet18_fcn",
            "ResNet-18 FCN",
            "full_ft",
            ResNet18FCNSegmentor(in_channels=6, num_classes=2, fpn_dim=256, distill_feat_dim=None),
        ),
        (
            "unet_scratch",
            "UNet (Baseline)",
            "full_ft",
            UNet(**unet_params),
        ),
        (
            "prithvi_fcn_distill_12l",
            "Prithvi-12L Distilled",
            "full_ft",
            PrithviDistilledSegmentor(
                weights_path="", student_depth=12, num_classes=2, adaptation="full_ft", randomized=True
            ),
        ),
        (
            "prithvi_fcn_24l_lora_folded",
            "Prithvi 24L LoRA (Folded Weights)",
            "full_ft",
            PrithviFCNSegmentor(weights_path="", num_classes=2, adaptation="full_ft", randomized=True),
        ),
        (
            "prithvi_fcn_lora_r8",
            "Prithvi LoRA r=8 (Unmerged)",
            "lora",
            PrithviFCNSegmentor(
                weights_path="", num_classes=2, adaptation="lora", lora_rank=8, lora_alpha=8, randomized=True
            ),
        ),
        (
            "prithvi_fcn_sata_topolora",
            "Prithvi 4:1 SATA + TopoLoRA (SDPA)",
            "lora",
            PrithviFCNSataTopoLoRASegmentor(
                weights_path="",
                num_classes=2,
                keep_B=256,
                merge_ratio=4,
                start_block=8,
                lora_rank=8,
                lora_alpha=8,
                bottleneck_channels=256,
                randomized=True,
            ),
        ),
        (
            "prithvi_fcn_sata_topolora_folded",
            "Prithvi 4:1 SATA + TopoLoRA (Folded)",
            "lora",
            PrithviFCNSataTopoLoRASegmentor(
                weights_path="",
                num_classes=2,
                keep_B=256,
                merge_ratio=4,
                start_block=8,
                lora_rank=8,
                lora_alpha=8,
                bottleneck_channels=256,
                randomized=True,
            ).fold_lora_for_inference(),
        ),
        (
            "prithvi_fcn_sata_topolora_cached",
            "Prithvi 4:1 SATA Cached (SDPA)",
            "lora",
            PrithviFCNSataTopoLoRASegmentor(
                weights_path="",
                num_classes=2,
                keep_B=256,
                merge_ratio=4,
                start_block=8,
                lora_rank=8,
                lora_alpha=8,
                bottleneck_channels=256,
                reuse_routing=True,
                randomized=True,
            ),
        ),
        (
            "prithvi_fcn_sata_topolora_cached_folded",
            "Prithvi 4:1 SATA Cached (Folded)",
            "lora",
            PrithviFCNSataTopoLoRASegmentor(
                weights_path="",
                num_classes=2,
                keep_B=256,
                merge_ratio=4,
                start_block=8,
                lora_rank=8,
                lora_alpha=8,
                bottleneck_channels=256,
                reuse_routing=True,
                randomized=True,
            ).fold_lora_for_inference(),
        ),
        (
            "prithvi_fcn_sata_topolora_refresh4",
            "Prithvi 4:1 SATA Refresh-4 (SDPA)",
            "lora",
            PrithviFCNSataTopoLoRASegmentor(
                weights_path="",
                num_classes=2,
                keep_B=256,
                merge_ratio=4,
                start_block=8,
                lora_rank=8,
                lora_alpha=8,
                bottleneck_channels=256,
                routing_refresh_every=4,
                randomized=True,
            ),
        ),
        (
            "prithvi_fcn_sata_topolora_refresh4_folded",
            "Prithvi 4:1 SATA Refresh-4 (Folded)",
            "lora",
            PrithviFCNSataTopoLoRASegmentor(
                weights_path="",
                num_classes=2,
                keep_B=256,
                merge_ratio=4,
                start_block=8,
                lora_rank=8,
                lora_alpha=8,
                bottleneck_channels=256,
                routing_refresh_every=4,
                randomized=True,
            ).fold_lora_for_inference(),
        ),
        (
            "prithvi_fcn_sata_attn_ffn_exp1b",
            "Prithvi Exp 1B Attn+FFN Ref-4 (SDPA)",
            "lora",
            PrithviFCNSataTopoLoRASegmentor(
                weights_path="",
                num_classes=2,
                keep_B=256,
                merge_ratio=4,
                start_block=8,
                lora_rank=8,
                lora_alpha=8,
                bottleneck_channels=256,
                routing_refresh_every=4,
                persistent_attn_ffn=True,
                freeze_attn_lora=False,
                use_mlerp=True,
                tau_size=0.0,
                proportional_attn=True,
                unmerge_mode="delta",
                randomized=True,
            ),
        ),
        (
            "prithvi_fcn_sata_attn_ffn_exp1b_folded",
            "Prithvi Exp 1B Attn+FFN Ref-4 (Folded)",
            "lora",
            PrithviFCNSataTopoLoRASegmentor(
                weights_path="",
                num_classes=2,
                keep_B=256,
                merge_ratio=4,
                start_block=8,
                lora_rank=8,
                lora_alpha=8,
                bottleneck_channels=256,
                routing_refresh_every=4,
                persistent_attn_ffn=True,
                freeze_attn_lora=False,
                use_mlerp=True,
                tau_size=0.0,
                proportional_attn=True,
                unmerge_mode="delta",
                randomized=True,
            ).fold_lora_for_inference(),
        ),
        (
            "prithvi_fcn_sata_attn_ffn_exp1b_noprop_folded",
            "Prithvi Exp 1B Ref-4 NoProp (Folded)",
            "lora",
            PrithviFCNSataTopoLoRASegmentor(
                weights_path="",
                num_classes=2,
                keep_B=256,
                merge_ratio=4,
                start_block=8,
                lora_rank=8,
                lora_alpha=8,
                bottleneck_channels=256,
                routing_refresh_every=4,
                persistent_attn_ffn=True,
                freeze_attn_lora=False,
                use_mlerp=True,
                tau_size=0.0,
                proportional_attn=False,
                unmerge_mode="delta",
                randomized=True,
            ).fold_lora_for_inference(),
        ),
        (
            "prithvi_fcn_cts_30_folded",
            "Prithvi CTS-30% S=103 (Folded)",
            "lora",
            PrithviFCNCTSSegmentor(
                weights_path="",
                num_shared_superpatches=103,
                num_classes=2,
                adaptation="lora",
                lora_rank=8,
                lora_alpha=8,
                unshare_mode="bilinear",
                randomized=True,
            ).fold_lora_for_inference(),
        ),
        (
            "prithvi_fcn_cts_46_folded",
            "Prithvi CTS-46% S=156 (Folded)",
            "lora",
            PrithviFCNCTSSegmentor(
                weights_path="",
                num_shared_superpatches=156,
                num_classes=2,
                adaptation="lora",
                lora_rank=8,
                lora_alpha=8,
                unshare_mode="bilinear",
                randomized=True,
            ).fold_lora_for_inference(),
        ),
        (
            "prithvi_fcn_cts_56_folded",
            "Prithvi CTS-56% S=192 (Folded)",
            "lora",
            PrithviFCNCTSSegmentor(
                weights_path="",
                num_shared_superpatches=192,
                num_classes=2,
                adaptation="lora",
                lora_rank=8,
                lora_alpha=8,
                unshare_mode="bilinear",
                randomized=True,
            ).fold_lora_for_inference(),
        ),
    ]


def measure_uniform_fwd_gflops(model: torch.nn.Module, device: torch.device, img_size: int = 512) -> dict:
    """Measure uniform 2*MAC forward GFLOPs with FlopCounterMode + analytical fallback."""
    model.eval()
    x = torch.randn(1, 6, img_size, img_size, device=device, dtype=torch.float32)

    uniform_fwd_gflops = None
    if HAS_FLOP_COUNTER:
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                _ = model(x)
        uniform_fwd_gflops = round(fc.get_total_flops() / 1e9, 4)

    encoder_gflops = None
    if hasattr(model, "get_token_counts"):
        attn_c, mlp_c = model.get_token_counts()
        encoder_gflops = round(count_encoder_flops(attn_c, mlp_c), 4)

    return {
        "uniform_fwd_gflops_2mac": uniform_fwd_gflops,
        "analytical_encoder_gflops": encoder_gflops,
    }


def benchmark_e2e_latency(
    model: torch.nn.Module,
    batch_size: int,
    device: torch.device,
    warmup: int = 20,
    iters: int = 100,
    img_size: int = 512,
) -> dict:
    """Measure unhooked FP16 AMP wall-clock latency via CUDA events."""
    model.eval()
    x = torch.randn(batch_size, 6, img_size, img_size, device=device, dtype=torch.float32)

    if device.type != "cuda":
        with torch.no_grad():
            for _ in range(min(warmup, 5)):
                _ = model(x)
            times = []
            for _ in range(min(iters, 20)):
                t0 = time.perf_counter()
                _ = model(x)
                times.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = statistics.mean(times)
        return {
            "batch_size": batch_size,
            "mean_batch_ms": round(mean_ms, 3),
            "median_batch_ms": round(statistics.median(times), 3),
            "ms_per_image": round(mean_ms / batch_size, 3),
            "throughput_imgs_per_s": round(1000.0 * batch_size / mean_ms, 2),
        }

    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize(device)

        times_ms = []
        for _ in range(iters):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record()
            _ = model(x)
            end_ev.record()
            torch.cuda.synchronize(device)
            times_ms.append(start_ev.elapsed_time(end_ev))

    times_sorted = sorted(times_ms)
    mean_ms = statistics.mean(times_ms)
    median_ms = statistics.median(times_ms)
    p95_ms = times_sorted[min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))]
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    return {
        "batch_size": batch_size,
        "mean_batch_ms": round(mean_ms, 3),
        "median_batch_ms": round(median_ms, 3),
        "std_batch_ms": round(statistics.stdev(times_ms), 3) if len(times_ms) > 1 else 0.0,
        "p95_batch_ms": round(p95_ms, 3),
        "ms_per_image": round(median_ms / batch_size, 3),
        "mean_ms_per_image": round(mean_ms / batch_size, 3),
        "throughput_imgs_per_s": round(1000.0 * batch_size / median_ms, 2),
        "peak_vram_mb": round(peak_mem_mb, 1),
    }


def benchmark_vit_breakdown(
    model: torch.nn.Module,
    is_sata: bool,
    batch_size: int,
    device: torch.device,
    warmup: int = 10,
    iters: int = 50,
) -> dict:
    """Measure itemized CUDA stage timings for Prithvi LoRA vs 4:1 SATA + TopoLoRA."""
    if device.type != "cuda":
        return {}

    model.eval()
    x = torch.randn(batch_size, 6, 512, 512, device=device, dtype=torch.float32)

    # Event storage per forward pass: list of (start_event, end_event)
    buckets = {
        "patch_embed": [],
        "early_attn": [],
        "early_mlp": [],
        "late_attn": [],
        "late_mlp": [],
        "late_block_total": [],
        "morans_i": [],
        "bipartite_merge": [],
        "spatial_adapter": [],
        "decoder": [],
        "e2e_hooked": [],
    }
    late_block_starts = []
    moran_starts = []
    mlp_ends = []
    handles = []

    def make_hooks(bucket_key: str, record_start_to=None, record_end_to=None):
        stack = []

        def pre(_mod, _inp):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            stack.append(ev)
            if record_start_to is not None:
                record_start_to.append(ev)

        def post(_mod, _inp, _out):
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_end.record()
            ev_start = stack.pop()
            buckets[bucket_key].append((ev_start, ev_end))
            if record_end_to is not None:
                record_end_to.append(ev_end)

        return pre, post

    def attach(mod, bucket_key: str, record_start_to=None, record_end_to=None):
        pre, post = make_hooks(bucket_key, record_start_to=record_start_to, record_end_to=record_end_to)
        handles.append(mod.register_forward_pre_hook(pre))
        handles.append(mod.register_forward_hook(post))

    attach(model.encoder.patch_embed, "patch_embed")
    attach(model.decoder, "decoder")
    if is_sata and hasattr(model, "spatial_adapter"):
        attach(model.spatial_adapter, "spatial_adapter")

    for i, blk in enumerate(model.encoder.blocks):
        if i < 8:
            attach(blk.attn, "early_attn")
            attach(blk.mlp, "early_mlp")
        else:
            attach(blk, "late_block_total", record_start_to=late_block_starts if is_sata else None)
            inner = blk.block if hasattr(blk, "block") else blk
            attach(inner.attn, "late_attn")
            attach(inner.mlp, "late_mlp", record_end_to=mlp_ends if is_sata else None)

    orig_moran = sata_mod.compute_morans_i
    orig_merge = sata_mod.multi_partition_bipartite_merge
    orig_routing = sata_mod.build_sata_routing

    def timed_moran(*args, **kwargs):
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        moran_starts.append(s_ev)
        out = orig_moran(*args, **kwargs)
        e_ev.record()
        buckets["morans_i"].append((s_ev, e_ev))
        return out

    def timed_merge(*args, **kwargs):
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        out = orig_merge(*args, **kwargs)
        e_ev.record()
        buckets["bipartite_merge"].append((s_ev, e_ev))
        return out

    def timed_routing(*args, **kwargs):
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        out = orig_routing(*args, **kwargs)
        e_ev.record()
        buckets["bipartite_merge"].append((s_ev, e_ev))
        return out

    if is_sata:
        sata_mod.compute_morans_i = timed_moran
        sata_mod.multi_partition_bipartite_merge = timed_merge
        sata_mod.build_sata_routing = timed_routing

    try:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            for _ in range(warmup):
                for lst in buckets.values():
                    lst.clear()
                late_block_starts.clear()
                moran_starts.clear()
                mlp_ends.clear()
                _ = model(x)
            torch.cuda.synchronize(device)

            totals_ms = {k: [] for k in buckets}
            totals_ms["late_unmerge_residual"] = []
            for _ in range(iters):
                for lst in buckets.values():
                    lst.clear()
                late_block_starts.clear()
                moran_starts.clear()
                mlp_ends.clear()
                s_all = torch.cuda.Event(enable_timing=True)
                e_all = torch.cuda.Event(enable_timing=True)
                s_all.record()
                _ = model(x)
                e_all.record()
                torch.cuda.synchronize(device)

                totals_ms["e2e_hooked"].append(s_all.elapsed_time(e_all))
                for k, pairs in buckets.items():
                    if k == "e2e_hooked":
                        continue
                    totals_ms[k].append(sum(s.elapsed_time(e) for s, e in pairs))
                if is_sata:
                    unmerge_res = sum(
                        me.elapsed_time(be)
                        for me, (_bs, be) in zip(mlp_ends, buckets["late_block_total"])
                    )
                    totals_ms["late_unmerge_residual"].append(unmerge_res)
    finally:
        for h in handles:
            h.remove()
        if is_sata:
            sata_mod.compute_morans_i = orig_moran
            sata_mod.multi_partition_bipartite_merge = orig_merge
            sata_mod.build_sata_routing = orig_routing

    summary = {k: round(statistics.mean(v), 3) if v else 0.0 for k, v in totals_ms.items()}
    summary["late_norm_and_other_ms"] = round(
        max(0.0, summary["late_block_total"] - summary["late_attn"] - summary["late_mlp"]), 3
    )
    summary["total_attn_ms"] = round(summary["early_attn"] + summary["late_attn"], 3)
    summary["total_mlp_ms"] = round(summary["early_mlp"] + summary["late_mlp"], 3)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Benchmark GPU inference latency and uniform FLOPs.")
    parser.add_argument("--output", type=str, default="results/sata_topolora/latency_benchmark.json")
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Benchmarking on device={device} ({gpu_name}), PyTorch={torch.__version__}")

    report = {
        "device": gpu_name,
        "pytorch_version": torch.__version__,
        "precision": "fp16_amp" if device.type == "cuda" else "fp32",
        "batch_sizes": args.batch_sizes,
        "models": {},
        "vit_stage_breakdown": {},
        "cts_stage_breakdown": {},
    }

    for key, label, adapt, model in build_benchmark_models():
        model = model.to(device).eval()
        total_params = sum(p.numel() for p in model.parameters())
        legacy_fwd, legacy_bwd = get_model_training_gflops(model, adapt)
        flops_info = measure_uniform_fwd_gflops(model, device)

        latencies = {}
        for bs in args.batch_sizes:
            latencies[f"bs_{bs}"] = benchmark_e2e_latency(
                model, batch_size=bs, device=device, warmup=args.warmup, iters=args.iters
            )

        report["models"][key] = {
            "label": label,
            "total_params": total_params,
            "total_params_m": round(total_params / 1e6, 2),
            "legacy_script_fwd_gflops": legacy_fwd,
            "legacy_script_bwd_gflops": legacy_bwd,
            **flops_info,
            "latency": latencies,
        }

        bs1 = latencies.get("bs_1", {})
        print(
            f"[{label:28s}] Params={total_params/1e6:6.2f}M | "
            f"2*MAC GFLOPs={flops_info['uniform_fwd_gflops_2mac']} | "
            f"BS=1: {bs1.get('ms_per_image')} ms/img ({bs1.get('throughput_imgs_per_s')} img/s)"
        )

        if key in (
            "prithvi_fcn_24l_lora_folded",
            "prithvi_fcn_lora_r8",
            "prithvi_fcn_sata_topolora",
            "prithvi_fcn_sata_topolora_folded",
            "prithvi_fcn_sata_topolora_cached",
            "prithvi_fcn_sata_topolora_cached_folded",
            "prithvi_fcn_sata_topolora_refresh4",
            "prithvi_fcn_sata_topolora_refresh4_folded",
            "prithvi_fcn_sata_attn_ffn_exp1b",
            "prithvi_fcn_sata_attn_ffn_exp1b_folded",
            "prithvi_fcn_sata_attn_ffn_exp1b_noprop_folded",
        ) and device.type == "cuda":
            report["vit_stage_breakdown"][key] = {
                f"bs_{bs}": benchmark_vit_breakdown(
                    model,
                    is_sata=key.startswith("prithvi_fcn_sata_"),
                    batch_size=bs,
                    device=device,
                )
                for bs in args.batch_sizes
            }

        if key.startswith("prithvi_fcn_cts_") and device.type == "cuda":
            cts_bd = {}
            for bs in args.batch_sizes:
                x_bd = torch.randn(bs, 6, 512, 512, device=device, dtype=torch.float32)
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                    for _ in range(10):
                        _, _ = model.forward_with_stage_timings(x_bd)
                    acc = {}
                    for _ in range(50):
                        _, st = model.forward_with_stage_timings(x_bd)
                        for sk, sv in st.items():
                            acc.setdefault(sk, []).append(sv / bs)
                cts_bd[f"bs_{bs}"] = {sk: round(statistics.mean(sv), 3) for sk, sv in acc.items()}
            report["cts_stage_breakdown"][key] = cts_bd

        model.to("cpu")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved latency & FLOP benchmark to {out_path}")


if __name__ == "__main__":
    main()

