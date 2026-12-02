"""
scripts/bench_latency.py — One latency harness for every architecture in the depth/merge study.

For each model config:
  * build the model, count total / trainable parameters (training-time view),
  * fold all LoRA adapters into plain Linear layers and assert none remain,
  * eval mode, torch.no_grad(), 512×512 inputs (real val_dev tiles),
  * BS ∈ {1, 4} × {fp32, bf16 autocast}; PyTorch SDPA attention (timm fused_attn);
    20 warm-up iterations, then 3 repeats of 100 timed iterations bracketed by
    torch.cuda.synchronize(); the median repeat is reported,
  * ms/img, img/s, peak inference VRAM (max_memory_allocated, per setting),
  * forward GFLOPs (2 × MACs) of encoder + decoder at BS 1, measured with
    torch.utils.flop_counter.FlopCounterMode on the folded model.

TF32 flags are left at their current values and recorded.

    python scripts/bench_latency.py                       # default architecture list
    python scripts/bench_latency.py --configs configs/depth_merge/firstk12.yaml
"""

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml
from torch.utils.flop_counter import FlopCounterMode

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.datasets.burn_scar import BurnScarDataset  # noqa: E402
from src.models.depth_merge import count_lora_modules, fold_lora, merge_plan  # noqa: E402
from src.models.registry import build_model  # noqa: E402

CFG_DIR = Path("configs/depth_merge")
DEFAULT = (
    ["24l_lora_r8", "24l_exp1b"]
    + [f"firstk{k}" for k in (6, 8, 10, 12, 16)]
    + [f"firstk{k}_{s}" for k in (6, 8, 10, 12, 16) for s in ("late", "mid", "dense")
       if merge_plan(k, s) is not None]
    + ["p100m_lora_r8"]
)
WARMUP, ITERS, REPEATS = 20, 100, 3


def real_batch(n: int = 4) -> torch.Tensor:
    ids = json.load(open("data/splits/val_dev.json"))["scenes"][:n]
    ds = BurnScarDataset("data/raw/hls_burn_scars", split="validation",
                         stats_path="data/processed/stats.json", scene_ids=ids)
    return torch.stack([ds[i][0] for i in range(n)])


@torch.no_grad()
def time_setting(model, x, dtype):
    dev = x.device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        for _ in range(WARMUP):
            model(x)
        torch.cuda.synchronize(dev)
        reps = []
        for _ in range(REPEATS):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(ITERS):
                model(x)
            torch.cuda.synchronize(dev)
            reps.append((time.perf_counter() - t0) / ITERS)
    bs = x.shape[0]
    med = statistics.median(reps)
    return {
        "ms_per_img": round(1000 * med / bs, 3),
        "img_per_s": round(bs / med, 2),
        "ms_per_batch_repeats": [round(1000 * r, 3) for r in reps],
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev) / 2**20, 1),
    }


@torch.no_grad()
def measure_gflops(model, x1):
    with FlopCounterMode(display=False) as fc:
        model(x1)
    total = fc.get_total_flops()
    # keys are module paths ("<Cls>.decoder", ...); the encoder runs via forward_features()
    # and is not tracked as a module, so encoder = total − decoder.
    by_mod = fc.get_flop_counts()
    dec = sum(sum(v.values()) for k, v in by_mod.items() if k.count(".") == 1 and k.endswith(".decoder"))
    assert dec > 0, f"decoder FLOPs not found in {list(by_mod)[:5]}"
    return round(total / 1e9, 3), round((total - dec) / 1e9, 3)


def bench_one(name: str, cfg_path: Path, xb: torch.Tensor) -> dict:
    cfg = yaml.safe_load(open(cfg_path))
    model = build_model(cfg["model"])
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_lora_before = count_lora_modules(model)
    fold_lora(model)
    n_lora_after = count_lora_modules(model)
    assert n_lora_after == 0, f"{name}: {n_lora_after} LoRA modules remain after folding"
    model = model.cuda().eval()
    out = {
        "config": str(cfg_path), "model_name": cfg["model"]["name"],
        "params_total": total, "params_trainable": trainable,
        "params_inference_folded": sum(p.numel() for p in model.parameters()),
        "lora_modules_before_fold": n_lora_before, "lora_modules_after_fold": n_lora_after,
    }
    if hasattr(model, "get_token_counts"):
        out["token_counts_attn"] = list(model.get_token_counts()[0])
    gf_total, gf_enc = measure_gflops(model, xb[:1])
    out["gflops_fwd"] = gf_total
    out["gflops_fwd_encoder"] = gf_enc
    for bs in (1, 4):
        x = xb[:bs].contiguous()
        for prec, dtype in (("fp32", None), ("bf16", torch.bfloat16)):
            out[f"bs{bs}_{prec}"] = time_setting(model, x, dtype)
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--out", default="results/depth_merge/latency_a40.json")
    ap.add_argument("--gflops_only", action="store_true", help="only (re)measure GFLOPs of existing entries")
    args = ap.parse_args()
    if args.gflops_only:
        out_path = Path(args.out)
        results = json.load(open(out_path))
        x1 = real_batch(1).cuda()
        for name, r in results["archs"].items():
            model = build_model(yaml.safe_load(open(r["config"]))["model"])
            fold_lora(model)
            r["gflops_fwd"], r["gflops_fwd_encoder"] = measure_gflops(model.cuda().eval(), x1)
            print(name, r["gflops_fwd"], r["gflops_fwd_encoder"], flush=True)
            del model
        json.dump(results, open(out_path, "w"), indent=2)
        return
    assert torch.cuda.is_available(), "needs a GPU"
    cfgs = [Path(c) for c in args.configs] if args.configs else [CFG_DIR / f"{n}.yaml" for n in DEFAULT]

    meta = {
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "sdpa_flash_enabled": torch.backends.cuda.flash_sdp_enabled(),
        "sdpa_mem_efficient_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "warmup": WARMUP, "iters": ITERS, "repeats": REPEATS, "statistic": "median of repeats",
        "input": "512x512, 6 bands, first val_dev tiles", "date": datetime.now().isoformat(timespec="seconds"),
    }
    out_path = Path(args.out)
    results = json.load(open(out_path)) if out_path.exists() else {"archs": {}}
    results["meta"] = meta
    xb = real_batch(4).cuda()
    for c in cfgs:
        name = c.stem
        print(f"=== {name}", flush=True)
        results["archs"][name] = bench_one(name, c, xb)
        r = results["archs"][name]
        print(f"    {r['gflops_fwd']} GFLOPs | bs4 fp32 {r['bs4_fp32']['ms_per_img']} ms/img | "
              f"bs4 bf16 {r['bs4_bf16']['ms_per_img']} ms/img | bs1 bf16 {r['bs1_bf16']['ms_per_img']}", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(results, open(out_path, "w"), indent=2)


if __name__ == "__main__":
    main()
