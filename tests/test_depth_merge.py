"""
tests/test_depth_merge.py — checks for the first-k truncation + merge study.

Run: pytest -q tests/test_depth_merge.py   (uses a GPU if available; fp32, TF32 off)
"""

import glob
import json
from pathlib import Path

import pytest
import torch

import src.models.sata_topolora as sata
from src.datasets.burn_scar import BurnScarDataModule
from src.models.depth_merge import (
    PrithviFirstKSegmentor, count_lora_modules, fold_lora, refresh_blocks,
)
from src.models.distill_models import PrithviDistilledSegmentor
from src.models.prithvi_fcn import PrithviFCNSegmentor
from src.utils.seg_eval import SegEvaluator

ROOT = Path(__file__).resolve().parents[1]
P300 = str(ROOT / "models/pretrained/prithvi/Prithvi_EO_V2_300M.pt")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _ckpt(pattern):
    hits = glob.glob(str(ROOT / "results/checkpoints/kd_ladder" / pattern / "**/*.ckpt"), recursive=True)
    if not hits:
        pytest.skip(f"checkpoint {pattern} not found")
    return hits[0]


def _model_sd(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    return {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}


def _real_input(n=1):
    from src.datasets.burn_scar import BurnScarDataset
    ids = json.load(open(ROOT / "data/splits/val_dev.json"))["scenes"][:n]
    ds = BurnScarDataset(str(ROOT / "data/raw/hls_burn_scars"), split="validation",
                         stats_path=str(ROOT / "data/processed/stats.json"), scene_ids=ids)
    return torch.stack([ds[i][0] for i in range(n)]).to(DEV)


def _randomize_lora(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = (torch.randn(p.shape, generator=g) * 0.02).to(p.device, p.dtype)


# 1 ─ k = 24 reproduces 24L LoRA; k = 12 reproduces the 12L first-12 checkpoint
@torch.no_grad()
def test_firstk_reproduces_existing_models():
    x = _real_input(1)
    sd24 = _model_sd(_ckpt("kd_teacher_lora_r8_seed_42_split_010pct"))
    ref = PrithviFCNSegmentor(weights_path=P300, num_classes=2, adaptation="lora", lora_rank=8, lora_alpha=8)
    ref.load_state_dict(sd24, strict=True)
    y_ref = ref.to(DEV).eval()(x)
    del ref
    m24 = PrithviFirstKSegmentor(weights_path=P300, k=24, lora_rank=8, lora_alpha=8, unfreeze_norm=False)
    m24.load_state_dict(sd24, strict=True)
    y24 = m24.to(DEV).eval()(x)
    del m24
    assert (y24 - y_ref).abs().max().item() < 1e-4

    sd12 = _model_sd(_ckpt("kd_s3_first12_nokd_seed_42_split_010pct"))
    ref12 = PrithviDistilledSegmentor(weights_path=P300, student_depth=12, adaptation="lora", lora_rank=32,
                                      lora_alpha=32, unfreeze_norm=True, block_indices=list(range(12)))
    ref12.load_state_dict(sd12, strict=True)
    y_ref12 = ref12.to(DEV).eval()(x)
    del ref12
    m12 = PrithviFirstKSegmentor(weights_path=P300, k=12, lora_rank=32, lora_alpha=32, unfreeze_norm=True)
    m12.load_state_dict(sd12, strict=True)
    y12 = m12.to(DEV).eval()(x)
    assert (y12 - y_ref12).abs().max().item() < 1e-4


# 2 ─ exactly k blocks, and the head receives block k−1's (final-normed) output
@torch.no_grad()
@pytest.mark.parametrize("k", [6, 8])
def test_exactly_k_blocks_and_head_input(k):
    m = PrithviFirstKSegmentor(weights_path=P300, k=k).to(DEV).eval()
    assert len(m.encoder.blocks) == k
    # pretrained block weights are blocks 0..k-1 of the 24L checkpoint
    full = torch.load(P300, map_location="cpu", weights_only=False)
    full = full.get("model", full)
    w = full[f"encoder.blocks.{k - 1}.mlp.fc1.weight"]
    assert torch.equal(m.encoder.blocks[k - 1].mlp.fc1.base_layer.weight.cpu(), w)
    seen = {}
    m.encoder.blocks[k - 1].register_forward_hook(lambda mod, i, o: seen.__setitem__("out", o))
    m(_real_input(1))
    assert torch.allclose(m.encoder.norm(seen["out"]), m.last_tokens, atol=1e-6)


# 3 ─ merged model: full token grid before the decoder; refresh fires at the planned blocks
@torch.no_grad()
@pytest.mark.parametrize("k,schedule,expected", [
    (12, "late", [8]), (12, "mid", [4, 8]), (12, "dense", [4, 6, 8, 10]),
    (8, "late", []), (8, "mid", [3, 7]), (8, "dense", [3, 5, 7]),
])
def test_merge_grid_and_refresh(k, schedule, expected, monkeypatch):
    m = PrithviFirstKSegmentor(weights_path="", k=k, merge_schedule=schedule).to(DEV).eval()
    events = []
    real_route = sata.build_sata_routing

    def logged_route(*a, **kw):
        events.append("R")
        return real_route(*a, **kw)

    monkeypatch.setattr(sata, "build_sata_routing", logged_route)
    counts = {}

    def pre_hook(i):
        def hook(mod, args, kwargs):
            events.append(i)
            counts[i] = args[0].shape[1]
        return hook

    for i, blk in enumerate(m.encoder.blocks):
        blk.register_forward_pre_hook(pre_hook(i), with_kwargs=True)
    x = _real_input(2)
    logits = m(x)
    fired = [events[j + 1] for j, e in enumerate(events) if e == "R"]
    assert fired == expected == refresh_blocks(k, schedule)
    assert m.last_tokens.shape == (2, 1 + 32 * 32, 1024)
    assert m.last_spatial_features.shape == (2, 1024, 32, 32)
    assert logits.shape == (2, 2, 512, 512)
    first = expected[0] if expected else k
    assert all(counts[i] == 1025 for i in range(first))
    assert all(counts[i] == 449 for i in range(first, k))


# 4 ─ folded model has no LoRA modules and matches the unfolded output
@torch.no_grad()
@pytest.mark.parametrize("schedule", ["none", "dense"])
def test_fold_lora(schedule):
    m = PrithviFirstKSegmentor(weights_path=P300, k=8, merge_schedule=schedule).to(DEV).eval()
    _randomize_lora(m)
    assert count_lora_modules(m) > 0
    x = _real_input(2)
    y0 = m(x)
    fold_lora(m)
    assert count_lora_modules(m) == 0
    assert not any("lora" in n for n, _ in m.named_parameters())
    y1 = m(x)
    assert (y1 - y0).abs().max().item() < 1e-3


# 5 ─ pooled and per-image burn IoU on a hand-computed 2-image toy batch
def test_iou_hand_computed():
    gt = torch.zeros(2, 4, 4, dtype=torch.long)
    pr = torch.zeros(2, 4, 4, dtype=torch.long)
    gt[0, :2, :2] = 1          # 4 burn px
    pr[0, :2, :3] = 1          # 6 predicted, 4 correct  -> IoU 4/6
    gt[1, 3, 3] = 1            # 1 burn px, missed       -> IoU 0/1
    ev = SegEvaluator()
    ev.update(pr, gt)
    r = ev.compute()
    assert r["burn_iou_pooled"] == pytest.approx(4 / 7)            # TP 4, FP 2, FN 1
    assert r["burn_iou_per_image"] == pytest.approx((4 / 6 + 0) / 2)
    assert r["burn_precision"] == pytest.approx(4 / 6)
    assert r["burn_recall"] == pytest.approx(4 / 5)
    bg = 25 / 28                                                   # TN 25 / (25 + 2 + 1)
    assert r["miou"] == pytest.approx((4 / 7 + bg) / 2)
    assert r["pixel_acc"] == pytest.approx(29 / 32)


# 6 ─ split loader gives exactly 5 / 54 / 135 / 270 / 540 training scenes
@pytest.mark.parametrize("seed", [42, 123, 456])
def test_split_sizes(seed):
    for budget, n in (("001", 5), ("010", 54), ("025", 135), ("050", 270), ("100", 540)):
        dm = BurnScarDataModule(str(ROOT / "data/raw/hls_burn_scars"), str(ROOT / "data/processed/stats.json"),
                                split_json=str(ROOT / f"data/splits/seed_{seed}/split_{budget}pct.json"),
                                val_json=str(ROOT / "data/splits/val_dev.json"))
        dm.setup()
        assert len(dm.train_ds) == n
        assert len(dm.val_ds) == 132


# extra ─ slim checkpoints keep every trainable tensor + buffer and reload to the same outputs
@torch.no_grad()
def test_slim_checkpoint_roundtrip():
    import yaml
    from src.training.module import build_module
    cfg = yaml.safe_load(open(ROOT / "configs/depth_merge/firstk6_mid.yaml"))
    cfg["model"]["params"]["weights_path"] = P300
    a = build_module(cfg)
    _randomize_lora(a.model)
    for n, p in a.named_parameters():
        if p.requires_grad and "norm" in n:
            p.add_(0.01)
    ck = {"state_dict": a.state_dict(), "optimizer_states": [{}], "lr_schedulers": [{}]}
    a.on_save_checkpoint(ck)
    assert ck["slim_checkpoint"] and "optimizer_states" not in ck
    assert all(a.get_parameter(k).requires_grad for k in ck["state_dict"] if k in dict(a.named_parameters()))
    b = build_module(cfg)
    b.on_load_checkpoint(ck)
    b.load_state_dict(ck["state_dict"], strict=False)
    x = _real_input(1)
    a.to(DEV).eval(); b.to(DEV).eval()
    # merge path uses CUDA scatter_add (non-deterministic summation order) -> tiny float noise
    assert (a(x) - b(x)).abs().max().item() < 1e-5
