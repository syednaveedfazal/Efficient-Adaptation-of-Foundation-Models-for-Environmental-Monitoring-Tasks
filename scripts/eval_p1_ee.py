"""
scripts/eval_p1_ee.py — Step 3 & Step 4 evaluation for P1 Span-Boundary Token Early Exit.

Runs on A40medium using a trained P1 checkpoint:
  1. Loads model weights, folds Attn+FFN LoRA layers (`fold_lora_for_inference()`).
  2. Calibrates asymmetric CBT thresholds [T_0, T_1] strictly on the 54 training scenes
     (`split_010pct.json`, no augmentation) via CBT's top1-top2 margin formula.
  3. Sweeps post-hoc operating points across:
     - exit_off reference
     - alpha in [0.88, 0.92, 0.94, 0.96, 0.98] (beta=0.998)
     - top_k_context in [5, 0]
     - proportional_attn in [True, False]
     - batch_size=1 vs batch_size=4 (mean vs max compaction)
  4. For each operating point, measures:
     - Global Burn IoU, Mean IoU, Burn Dice, Burn Precision, Burn Recall, Pixel Acc over all 264 val scenes
     - Stratified Burn IoU, Burn Recall, Mean K_keep across burn-area bins (<2%, 2-5%, 5-15%, >15%)
     - Real 100-scene FlopCounterMode 2*MAC GFLOPs + runtime analytical encoder GFLOPs
     - Real A40 FP16 AMP CUDA-event BS=1 & BS=4 wall-clock latency over real validation scenes
"""

import argparse
import json
import statistics
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.datasets.burn_scar import BurnScarDataset
from src.evaluation.metrics import iou_per_class, precision_per_class, recall_per_class, dice_per_class
from src.models.registry import build_model
from src.models.sata_topolora import calibrate_cbt_thresholds
from src.utils.flops import count_encoder_flops

try:
    from torch.utils.flop_counter import FlopCounterMode
    HAS_FLOP_COUNTER = True
except ImportError:
    HAS_FLOP_COUNTER = False


def load_folded_p1_model(cfg_path: str, ckpt_path: str, device: torch.device):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    params = dict(cfg["model"]["params"])
    params["randomized"] = True  # skip base weights load before loading full Lightning ckpt
    model = build_model({"name": cfg["model"]["name"], "params": params})

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    clean_sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
    if not clean_sd:
        clean_sd = sd
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    print(f"[eval_p1_ee] Loaded {ckpt_path} (missing={len(missing)}, unexpected={len(unexpected)})")
    model = model.fold_lora_for_inference().to(device).eval()
    return cfg, model


def build_loaders(cfg: dict, split_json: str, train_bs: int = 4, val_bs: int = 1):
    data_cfg = cfg["data"]
    with open(data_cfg["val_json"]) as f:
        val_data = json.load(f)
    val_scenes = val_data["scenes"] if isinstance(val_data, dict) else val_data
    with open(split_json) as f:
        split_data = json.load(f)
    train_scenes = split_data["scenes"] if isinstance(split_data, dict) else split_data

    train_ds = BurnScarDataset(
        raw_dir=data_cfg["raw_dir"],
        split="training",
        scene_ids=train_scenes,
        stats_path=data_cfg["stats_path"],
    )
    val_ds = BurnScarDataset(
        raw_dir=data_cfg["raw_dir"],
        split="validation",
        scene_ids=val_scenes,
        stats_path=data_cfg["stats_path"],
    )
    train_loader = DataLoader(train_ds, batch_size=train_bs, shuffle=False, num_workers=4, pin_memory=True)
    val_loader_bs1 = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    val_loader_bs4 = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, val_loader_bs1, val_loader_bs4, val_ds


def eval_validation(
    model,
    val_loader,
    device: torch.device,
    stratify: bool = False,
):
    """Evaluate exact global micro-metrics across all 264 validation scenes + optional area stratification."""
    model.eval()
    tp = torch.zeros(2, dtype=torch.float64)
    fp = torch.zeros(2, dtype=torch.float64)
    fn = torch.zeros(2, dtype=torch.float64)
    total_correct = 0
    total_pixels = 0

    enc_gflops_list = []
    exit_k_sums = {}
    exit_k_counts = {}

    bins = {
        "lt_2pct": {"tp": torch.zeros(2), "fp": torch.zeros(2), "fn": torch.zeros(2), "scenes": 0, "k_last": []},
        "2_to_5pct": {"tp": torch.zeros(2), "fp": torch.zeros(2), "fn": torch.zeros(2), "scenes": 0, "k_last": []},
        "5_to_15pct": {"tp": torch.zeros(2), "fp": torch.zeros(2), "fn": torch.zeros(2), "scenes": 0, "k_last": []},
        "gt_15pct": {"tp": torch.zeros(2), "fp": torch.zeros(2), "fn": torch.zeros(2), "scenes": 0, "k_last": []},
    }

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        for imgs, masks in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            logits = model(imgs)
            preds = logits.argmax(dim=1)

            for c in (0, 1):
                p_c = preds == c
                t_c = masks == c
                inter = (p_c & t_c).sum().item()
                tp[c] += inter
                fp[c] += (p_c & (~t_c)).sum().item()
                fn[c] += ((~p_c) & t_c).sum().item()
            total_correct += (preds == masks).sum().item()
            total_pixels += masks.numel()

            ee_info = getattr(model, "last_ee_info", None)
            if ee_info and ee_info.get("attn_counts"):
                attn_c = ee_info["attn_counts"]
                mlp_c = ee_info["mlp_counts"]
                enc_gflops_list.append(count_encoder_flops(attn_c, mlp_c))
                for blk_idx, k_val in ee_info.get("k_keep", []):
                    exit_k_sums[blk_idx] = exit_k_sums.get(blk_idx, 0) + k_val * imgs.shape[0]
                    exit_k_counts[blk_idx] = exit_k_counts.get(blk_idx, 0) + imgs.shape[0]

            if stratify and imgs.shape[0] == 1:
                b_frac = float((masks == 1).float().mean().item())
                if b_frac < 0.02:
                    bname = "lt_2pct"
                elif b_frac < 0.05:
                    bname = "2_to_5pct"
                elif b_frac <= 0.15:
                    bname = "5_to_15pct"
                else:
                    bname = "gt_15pct"
                bins[bname]["scenes"] += 1
                for c in (0, 1):
                    p_c = preds == c
                    t_c = masks == c
                    inter = (p_c & t_c).sum().item()
                    bins[bname]["tp"][c] += inter
                    bins[bname]["fp"][c] += (p_c & (~t_c)).sum().item()
                    bins[bname]["fn"][c] += ((~p_c) & t_c).sum().item()
                if ee_info and ee_info.get("k_keep"):
                    bins[bname]["k_last"].append(ee_info["k_keep"][-1][1])
                else:
                    bins[bname]["k_last"].append(1024)

    iou = tp / (tp + fp + fn + 1e-6)
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + 1e-6)
    mean_k_keep = {str(b): round(exit_k_sums[b] / exit_k_counts[b], 1) for b in sorted(exit_k_sums)}

    res = {
        "burn_iou": round(float(iou[1].item()), 4),
        "bg_iou": round(float(iou[0].item()), 4),
        "mean_iou": round(float(iou.mean().item()), 4),
        "burn_dice": round(float(dice[1].item()), 4),
        "burn_precision": round(float(prec[1].item()), 4),
        "burn_recall": round(float(rec[1].item()), 4),
        "pixel_acc": round(float(total_correct / max(1, total_pixels)), 4),
        "analytical_avg_enc_gflops": round(statistics.mean(enc_gflops_list), 2) if enc_gflops_list else None,
        "avg_k_keep_per_exit": mean_k_keep,
    }
    if stratify:
        strat_out = {}
        for bname, bd in bins.items():
            btp, bfp, bfn = bd["tp"], bd["fp"], bd["fn"]
            b_iou = btp / (btp + bfp + bfn + 1e-6)
            b_rec = btp / (btp + bfn + 1e-6)
            b_prec = btp / (btp + bfp + 1e-6)
            avg_k = statistics.mean(bd["k_last"]) if bd["k_last"] else 1024.0
            strat_out[bname] = {
                "scenes": bd["scenes"],
                "burn_iou": round(float(b_iou[1].item()), 4),
                "burn_recall": round(float(b_rec[1].item()), 4),
                "burn_precision": round(float(b_prec[1].item()), 4),
                "avg_final_k_keep": round(float(avg_k), 1),
                "final_exit_pct": round(100.0 * (1.0 - avg_k / 1024.0), 1),
            }
        res["stratified"] = strat_out
    return res


def measure_real_flop_counter_100(model, val_ds, device: torch.device, max_scenes: int = 100) -> float:
    """Measure average 2*MAC GFLOPs via PyTorch FlopCounterMode on real validation scenes (BS=1)."""
    if not HAS_FLOP_COUNTER:
        return 0.0
    model.eval()
    gflops = []
    n = min(max_scenes, len(val_ds))
    with torch.no_grad():
        for idx in range(n):
            img, _ = val_ds[idx]
            x = img.unsqueeze(0).to(device)
            with FlopCounterMode(display=False) as fc:
                _ = model(x)
            gflops.append(fc.get_total_flops() / 1e9)
    return round(float(statistics.mean(gflops)), 2)


def measure_real_cuda_latency(
    model,
    val_ds,
    batch_size: int,
    device: torch.device,
    warmup_batches: int = 15,
    timed_batches: int = 66,
) -> dict:
    """Measure real A40 FP16 AMP wall-clock latency across actual validation scenes."""
    if device.type != "cuda":
        return {}
    model.eval()
    # Preload tensors onto CPU list and transfer in loop or pre-stage chunks cleanly
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=(len(val_ds) >= batch_size))
    batches = [imgs.to(device) for imgs, _ in loader]
    if not batches:
        return {}

    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        for i in range(warmup_batches):
            _ = model(batches[i % len(batches)])
        torch.cuda.synchronize(device)

        times_ms = []
        for i in range(timed_batches):
            xb = batches[i % len(batches)]
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            _ = model(xb)
            e_ev.record()
            torch.cuda.synchronize(device)
            times_ms.append(s_ev.elapsed_time(e_ev))

    times_sorted = sorted(times_ms)
    mean_ms = statistics.mean(times_ms)
    median_ms = statistics.median(times_ms)
    p95_ms = times_sorted[min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))]
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return {
        "batch_size": batch_size,
        "mean_ms_per_image": round(mean_ms / batch_size, 3),
        "median_ms_per_image": round(median_ms / batch_size, 3),
        "p95_ms_per_image": round(p95_ms / batch_size, 3),
        "throughput_imgs_per_s": round(1000.0 * batch_size / mean_ms, 2),
        "peak_vram_mb": round(peak_vram, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate P1 early-exit checkpoint on A40")
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split_json", default="data/splits/seed_42/split_010pct.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.88, 0.92, 0.94, 0.96, 0.98])
    parser.add_argument("--beta", type=float, default=0.998)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, model = load_folded_p1_model(args.config, args.ckpt, device)
    train_loader, val_loader_bs1, val_loader_bs4, val_ds = build_loaders(cfg, args.split_json)

    report = {
        "config": args.config,
        "ckpt": args.ckpt,
        "exit_blocks": list(model.exit_blocks),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "cbt_calibration": {},
        "runs": [],
    }

    # 1. Reference: exit OFF (full Exp 1B compute inside same weights)
    model.force_exit_eval = False
    model.proportional_attn = True
    ref_metrics = eval_validation(model, val_loader_bs1, device, stratify=False)
    ref_flops = measure_real_flop_counter_100(model, val_ds, device, max_scenes=20)
    ref_bs4 = measure_real_cuda_latency(model, val_ds, batch_size=4, device=device)
    report["runs"].append({
        "tag": "exit_off_prop",
        "metrics": ref_metrics,
        "real_fwd_gflops_2mac": ref_flops,
        "latency_bs4": ref_bs4,
    })
    print(f"[Ref exit_off] IoU={ref_metrics['burn_iou']:.4f}, 2*MAC={ref_flops}, BS=4={ref_bs4.get('mean_ms_per_image')} ms/img")

    # 2. Alpha sweep calibrated on 54 training scenes (BS=1, top_k=5, prop_attn=True)
    best_balanced = None
    best_alpha = args.alphas[0]
    for alpha in args.alphas:
        glob_t, head_t = calibrate_cbt_thresholds(model, train_loader, device, alpha=alpha, beta=args.beta)
        report["cbt_calibration"][f"alpha_{alpha}"] = {"global": glob_t, "per_head": head_t}

        model.cbt_thresholds.copy_(torch.tensor(glob_t, device=device, dtype=torch.float32))
        model.force_exit_eval = True
        model.top_k_context = 5
        model.proportional_attn = True
        model.batch_compaction_mode = "mean"

        metrics = eval_validation(model, val_loader_bs1, device, stratify=True)
        real_gflops = measure_real_flop_counter_100(model, val_ds, device, max_scenes=100)
        lat_bs1 = measure_real_cuda_latency(model, val_ds, batch_size=1, device=device)
        lat_bs4 = measure_real_cuda_latency(model, val_ds, batch_size=4, device=device)

        entry = {
            "tag": f"alpha_{alpha}_topk5_prop_bs1eval",
            "alpha": alpha,
            "beta": args.beta,
            "thresholds": glob_t,
            "top_k_context": 5,
            "proportional_attn": True,
            "metrics": metrics,
            "real_fwd_gflops_2mac": real_gflops,
            "latency_bs1": lat_bs1,
            "latency_bs4": lat_bs4,
        }
        report["runs"].append(entry)
        print(
            f"[alpha={alpha:.2f}] IoU={metrics['burn_iou']:.4f}, Mean={metrics['mean_iou']:.4f}, "
            f"2*MAC={real_gflops}, Enc={metrics['analytical_avg_enc_gflops']}, "
            f"BS=4={lat_bs4.get('mean_ms_per_image')} ms/img, k_keep={metrics['avg_k_keep_per_exit']}"
        )
        # Track highest IoU operating point under 365 GFLOPs (or highest IoU overall)
        if real_gflops <= 365.0:
            if best_balanced is None or metrics["burn_iou"] > best_balanced["metrics"]["burn_iou"]:
                best_balanced = entry
                best_alpha = alpha

    if best_balanced is None:
        best_balanced = report["runs"][-1]
        best_alpha = best_balanced["alpha"]

    # 3. Ablations at best_alpha: top_k=0, prop_attn=False, BS=4 mean vs max compaction
    glob_t = report["cbt_calibration"][f"alpha_{best_alpha}"]["global"]
    model.cbt_thresholds.copy_(torch.tensor(glob_t, device=device, dtype=torch.float32))

    # 3a. top_k = 0 ablation
    model.top_k_context = 0
    model.proportional_attn = True
    m_nok = eval_validation(model, val_loader_bs1, device, stratify=False)
    f_nok = measure_real_flop_counter_100(model, val_ds, device, max_scenes=100)
    report["runs"].append({
        "tag": f"alpha_{best_alpha}_topk0_prop_bs1eval",
        "alpha": best_alpha,
        "top_k_context": 0,
        "proportional_attn": True,
        "metrics": m_nok,
        "real_fwd_gflops_2mac": f_nok,
    })

    # 3b. NoProp (proportional_attn=False)
    model.top_k_context = 5
    model.proportional_attn = False
    m_noprop = eval_validation(model, val_loader_bs1, device, stratify=True)
    f_noprop = measure_real_flop_counter_100(model, val_ds, device, max_scenes=100)
    l1_noprop = measure_real_cuda_latency(model, val_ds, batch_size=1, device=device)
    l4_noprop = measure_real_cuda_latency(model, val_ds, batch_size=4, device=device)
    report["runs"].append({
        "tag": f"alpha_{best_alpha}_topk5_noprop_bs1eval",
        "alpha": best_alpha,
        "top_k_context": 5,
        "proportional_attn": False,
        "metrics": m_noprop,
        "real_fwd_gflops_2mac": f_noprop,
        "latency_bs1": l1_noprop,
        "latency_bs4": l4_noprop,
    })
    print(f"[NoProp alpha={best_alpha}] IoU={m_noprop['burn_iou']:.4f}, 2*MAC={f_noprop}, BS=4={l4_noprop.get('mean_ms_per_image')} ms/img")

    # 3c. BS=4 compaction parity check: mean vs max
    for mode in ("mean", "max"):
        model.proportional_attn = True
        model.batch_compaction_mode = mode
        m_bs4 = eval_validation(model, val_loader_bs4, device, stratify=False)
        l4_mode = measure_real_cuda_latency(model, val_ds, batch_size=4, device=device)
        report["runs"].append({
            "tag": f"alpha_{best_alpha}_topk5_prop_bs4eval_{mode}",
            "alpha": best_alpha,
            "batch_compaction_mode": mode,
            "metrics": m_bs4,
            "latency_bs4": l4_mode,
        })
        print(f"[BS=4 eval ({mode})] IoU={m_bs4['burn_iou']:.4f}, BS=4={l4_mode.get('mean_ms_per_image')} ms/img, k_keep={m_bs4['avg_k_keep_per_exit']}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[eval_p1_ee] Saved report to {out_path}")


if __name__ == "__main__":
    main()
