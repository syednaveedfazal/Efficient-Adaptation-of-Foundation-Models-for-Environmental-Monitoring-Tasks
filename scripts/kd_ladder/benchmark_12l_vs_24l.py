"""
scripts/kd_ladder/benchmark_12l_vs_24l.py — Inference latency and FLOPs for the KD-ladder table.

All 12-block students (any block_indices, with or without KD) have the same architecture once LoRA is
folded into the weights, so they share one latency figure. Likewise for the 24L LoRA reference. This
benchmarks both folded architectures on the same GPU with the existing FP16-AMP CUDA-event timer.

    python scripts/kd_ladder/benchmark_12l_vs_24l.py --output results/kd_ladder/latency_a40.json
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch

from benchmark_latency import benchmark_e2e_latency, measure_uniform_fwd_gflops
from src.models.distill_models import PrithviDistilledSegmentor
from src.models.prithvi_fcn import PrithviFCNSegmentor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results/kd_ladder/latency_a40.json")
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3, help="independent timing repeats per setting")
    ap.add_argument("--img_size", type=int, default=512, help="512 for HLS, 256 for SA-crop")
    ap.add_argument("--num_classes", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("cuda")
    models = {
        "prithvi_12l_folded": lambda: PrithviDistilledSegmentor(
            weights_path="", student_depth=12, num_classes=args.num_classes, adaptation="full_ft",
            randomized=True, img_size=args.img_size),
        "prithvi_24l_folded": lambda: PrithviFCNSegmentor(
            weights_path="", num_classes=args.num_classes, adaptation="full_ft", randomized=True,
            img_size=args.img_size),
    }
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "img_size": args.img_size,
           "num_classes": args.num_classes, "models": {}}
    for name, make in models.items():
        model = make().to(device).eval()
        rec = {"params": sum(p.numel() for p in model.parameters())}
        rec.update(measure_uniform_fwd_gflops(model, device, args.img_size))
        for bs in args.batch_sizes:
            runs = [benchmark_e2e_latency(model, bs, device, args.warmup, args.iters, args.img_size) for _ in range(args.repeats)]
            rec[f"bs{bs}"] = {
                "runs": runs,
                "ms_per_image_median_of_repeats": sorted(r["ms_per_image"] for r in runs)[len(runs) // 2],
                "throughput_median_of_repeats": sorted(r["throughput_imgs_per_s"] for r in runs)[len(runs) // 2],
            }
            print(name, bs, rec[f"bs{bs}"]["ms_per_image_median_of_repeats"], "ms/img", flush=True)
        out["models"][name] = rec
        del model
        torch.cuda.empty_cache()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if not kk.startswith("bs")} for k, v in out["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
