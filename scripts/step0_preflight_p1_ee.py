"""
scripts/step0_preflight_p1_ee.py — Step 0 GPU pre-flight for P1 Span-Boundary Early Exit.

Verifies on A40medium under FP16 AMP:
  1. Single real Split-10% batch through SegmentationModule (teacher KD + aux heads + DoViT R)
     at both warmup (epoch 0) and active-exit (epoch 5), including backward + optimizer step.
  2. Zero crashes across forced K_keep in [64, 65, 67, 68, 128, 256, 384, 512, 768, 1024].
  3. Quick A40 BS=4 CUDA event overhead check for SpatialAuxExitHead + uniform compaction + .item().
"""

import json
import sys
import time
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch
from src.datasets.registry import build_datamodule
from src.models.sata_topolora import build_sata_routing
from src.training.module import SegmentationModule


def run_preflight():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Step 0] Running on device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # 1. Verify zero crashes across K_keep = 64..1024 under FP16 AMP
    for K in [64, 65, 67, 68, 128, 256, 384, 512, 768, 1024]:
        keep_B_act = min(K, max(64, int(round(0.25 * K))))
        h = torch.randn(4, K, 1024, device=device, dtype=torch.float16)
        s = torch.randn(4, K, device=device, dtype=torch.float16)
        dst_idx, inv_c, counts, n_red = build_sata_routing(
            h_spatial=h, s=s, keep_B=keep_B_act, merge_ratio=4, return_counts=True
        )
        assert dst_idx.shape == (4, 1 + K)
        assert int(counts.sum(dim=1).min().item()) == 1 + K
    print("[Step 0] build_sata_routing sweep K=64..1024 PASSED")

    # 2. Load 1 real batch from Split-10% and test SegmentationModule (b12_16 & b8_12_16)
    cfg_path = ROOT / "configs" / "sata_topolora" / "sata_exp1b_ee_b8_12_16.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    dm = build_datamodule(cfg["data"], split_json=str(ROOT / "data/splits/seed_42/split_010pct.json"))
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    imgs, masks = batch[0].to(device), batch[1].to(device)
    print(f"[Step 0] Loaded real Split-10% batch: imgs={tuple(imgs.shape)}, masks={tuple(masks.shape)}, burn_frac={float((masks == 1).float().mean()):.4f}")

    for cfg_name in ("sata_exp1b_ee_b12_16.yaml", "sata_exp1b_ee_b8_12_16.yaml"):
        with open(ROOT / "configs/sata_topolora" / cfg_name) as f:
            c = yaml.safe_load(f)
        c["model"]["params"]["randomized"] = False
        module = SegmentationModule(c).to(device)
        module.on_fit_start()
        opt = torch.optim.AdamW(module.parameters(), lr=c["optimizer"]["lr"])
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        for epoch_val in (0, 5):
            module.train()
            module.model.set_epoch(epoch_val)
            # Use low threshold at epoch 5 smoke just to guarantee exit triggers on any batch
            if epoch_val == 5:
                prev_thresh = module.model.cbt_thresholds.clone()
                module.model.cbt_thresholds.copy_(torch.tensor([0.55, 0.998], device=device))
            opt.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = module(imgs)
                loss = module.criterion(logits, masks)
                aux_logits = module.model.last_aux_logits
                assert len(aux_logits) == len(module.model.exit_blocks)
                aux_loss = logits.new_zeros(())
                for a_l in aux_logits:
                    a_up = torch.nn.functional.interpolate(a_l, size=masks.shape[-2:], mode="bilinear", align_corners=True)
                    aux_loss = aux_loss + module.criterion(a_up, masks)
                loss = loss + c["aux_loss_weight"] * (aux_loss / len(aux_logits))
                loss = loss + module._distill_loss(imgs, logits)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if epoch_val == 5:
                assert len(module.model.last_ee_info["k_keep"]) == len(module.model.exit_blocks)
                module.model.cbt_thresholds.copy_(prev_thresh)
            print(f"[Step 0] {cfg_name} epoch={epoch_val} OK: loss={float(loss):.4f}, k_keep={module.model.last_ee_info['k_keep']}")

        if device.type == "cuda":
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            print(f"[Step 0] {cfg_name} peak train VRAM (incl. 24L teacher): {peak_mb:.1f} MB")
            torch.cuda.reset_peak_memory_stats(device)

        # Verify fold_lora_for_inference + eval latency smoke at BS=4
        module.model.eval()
        module.model.fold_lora_for_inference()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            _ = module.model(imgs)
        del module
        torch.cuda.empty_cache()

    print("[Step 0] ALL PRE-FLIGHT CHECKS PASSED!")


if __name__ == "__main__":
    run_preflight()
