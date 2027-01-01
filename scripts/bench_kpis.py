"""
scripts/bench_kpis.py — Efficiency KPIs, one measurement per architecture and input size.

    python scripts/bench_kpis.py --configs configs/exp1_sata/burn_lora24.yaml configs/exp1_sata/burn_sata_A.yaml
    python scripts/bench_kpis.py --configs configs/exp1_sata/burn_sata_A.yaml \
        --keep_ratios 1.0 0.75 0.6 0.4375 0.33 0.25 --precisions bf16

Works for every model in the registry and every TokenReducer: nothing here is method-specific.
Protocol: LoRA folded into the weights (asserted), model.eval(), torch.no_grad(), real validation tiles,
20 warm-up iterations, then 3 repeats of 100 iterations with torch.cuda.synchronize() around each repeat;
the median repeat is reported. PyTorch SDPA attention. TF32 flags are recorded, not changed.
Batch sizes: 1 and 4 at 512 px, 1 and 8 at 256 px ("bsL" = the larger one).

Merge overhead is timed in a separate bf16 pass: synchronised timers around every reducer.reduce() and
reducer.restore() call. Results go to results/exp1_sata/bench.json and into the matching rows of the CSVs.
"""

import argparse
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.models.depth_merge import count_lora_modules, fold_lora  # noqa: E402
from src.models.registry import build_model  # noqa: E402
from src.utils import kpi  # noqa: E402

WARMUP, ITERS, REPEATS = 20, 100, 3
OVERHEAD_ITERS = 50


@torch.no_grad()
def time_setting(model, x: torch.Tensor, dtype) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    reps = []
    with torch.autocast("cuda", dtype=dtype or torch.bfloat16, enabled=dtype is not None):
        for _ in range(WARMUP):
            model(x)
        for _ in range(REPEATS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(ITERS):
                model(x)
            torch.cuda.synchronize()
            reps.append((time.perf_counter() - t0) / ITERS)
    bs, med = x.shape[0], statistics.median(reps)
    return {"ms_per_img": round(1000 * med / bs, 4), "img_per_s": round(bs / med, 2), "batch_size": bs,
            "ms_per_batch_repeats": [round(1000 * r, 3) for r in reps],
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)}


@torch.no_grad()
def time_overhead(model, x: torch.Tensor) -> dict:
    """Milliseconds per image spent inside the reducer (scoring, routing, gather/scatter), bf16."""
    red = getattr(model, "reducer", None)
    if red is None:
        return {"total": 0.0, "parts": {}}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(WARMUP):
            model(x)
        red.reset_stats()
        red.profiling = True
        try:
            for _ in range(OVERHEAD_ITERS):
                model(x)
        finally:
            red.profiling = False
    parts = {k: round(v / x.shape[0], 4) for k, v in red.stats()["overhead_ms_per_forward"].items()}
    red.reset_stats()
    return {"total": round(sum(parts.values()), 4), "parts": parts}


@torch.no_grad()
def count_gflops(model, x1: torch.Tensor) -> tuple:
    """(total, encoder) forward GFLOPs, 2 x MACs. Encoder = everything that runs before the first module
    outside `encoder` (merging included); modules after it, such as an adapter or the head, are excluded."""
    with FlopCounterMode(display=False) as fc:
        model(x1)
    total = fc.get_total_flops()
    after = sum(sum(v.values()) for k, v in fc.get_flop_counts().items()
                if k.count(".") == 1 and k.split(".")[1] not in ("encoder", "reducer"))
    return round(total / 1e9, 3), round((total - after) / 1e9, 3)


def bench_model(model, cfg: dict, xb: torch.Tensor, precisions) -> dict:
    out = {}
    out["gflops_total"], out["gflops_encoder"] = count_gflops(model, xb[:1])
    out["bs_large"] = xb.shape[0]
    for tag, x in (("bs1", xb[:1].contiguous()), ("bsL", xb)):
        for p in precisions:
            out[f"{tag}_{p}"] = time_setting(model, x, kpi.AUTOCAST[p])
        ov = time_overhead(model, x)
        out[f"merge_overhead_ms_img_{tag}"] = ov["total"]
        out[f"merge_overhead_parts_{tag}"] = ov["parts"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides applied to every config")
    ap.add_argument("--keep_ratios", nargs="*", type=float, help="also measure these token budgets")
    ap.add_argument("--precisions", nargs="*", default=["fp32", "bf16"], choices=["fp32", "bf16"])
    ap.add_argument("--csv", nargs="*", default=[str(kpi.KPI_CSV), str(kpi.OUT_DIR / "sweep.csv")],
                    help="CSV files whose matching rows get the efficiency columns")
    ap.add_argument("--allow_other_gpu", action="store_true", help="permit GPUs other than the A40")
    args = ap.parse_args()
    gpu = torch.cuda.get_device_name(0)
    if "A40" not in gpu and not args.allow_other_gpu:
        sys.exit(f"latency is reported for the A40, this is {gpu}")

    for path in args.configs:
        cfg = kpi.load_config(path, args.set)
        model = build_model(cfg["model"])
        params = {"params_total": sum(p.numel() for p in model.parameters()),
                  "params_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
        fold_lora(model)
        if count_lora_modules(model):
            raise RuntimeError(f"{path}: LoRA modules remain after folding")
        params["model_size_mb_fp16"] = round(sum(p.numel() for p in model.parameters()) * 2 / 2**20, 2)
        model = model.cuda().eval()
        size = int(cfg["model"]["params"].get("img_size", 512))
        xb = kpi.load_split(cfg, "val", limit=8 if size <= 256 else 4)[0].cuda()
        for ratio in (args.keep_ratios or [None]):
            run_cfg = cfg if ratio is None else kpi.with_keep_ratio(cfg, ratio)
            if ratio is not None:
                model.reducer.set_keep_ratio(ratio)
            res = bench_model(model, run_cfg, xb, args.precisions)
            entry = {"config": path, "overrides": args.set, "model": run_cfg["model"], **params, **res, "gpu": gpu,
                     "torch": torch.__version__, "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                     "tf32_cudnn": torch.backends.cudnn.allow_tf32, "input_px": size,
                     "date": datetime.now().isoformat(timespec="seconds")}
            key = kpi.arch_key(run_cfg)
            kpi.save_bench(key, entry)
            print(f"{Path(path).stem} {' '.join(args.set)} keep={ratio or kpi.reduction_cfg(cfg).get('keep_ratio', 1.0)} "
                  f"[{key}] {res['gflops_total']} GFLOPs | "
                  + " | ".join(f"{t} {p} {res[f'{t}_{p}']['ms_per_img']} ms/img" for t in ("bs1", "bsL")
                               for p in args.precisions)
                  + f" | overhead {res['merge_overhead_ms_img_bs1']} / {res['merge_overhead_ms_img_bsL']} ms/img", flush=True)
        del model
        torch.cuda.empty_cache()
    kpi.fill_efficiency(args.csv)


if __name__ == "__main__":
    main()
