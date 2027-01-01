"""
tests/test_sata_merge.py — checks for SATA-Merge, the TokenReducer interface and the KPI harness.

    pytest -q tests/test_sata_merge.py          (GPU recommended; fp32, TF32 off)

Numbers in the comments are the test numbers of the experiment plan, section 3.5.
Tests that need an existing checkpoint fail, not skip, when it is missing: the plan depends on them.
"""

import glob
import json
import os
import re

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic CUDA matmul

import pytest
import torch

import src.models.token_reduction as tr
from src.models.depth_merge import count_lora_modules, fold_lora
from src.models.prithvi_fcn import PrithviFCNSegmentor
from src.models.sata_topolora import PrithviFCNSataTopoLoRASegmentor
from src.models.token_reduction.base import TokenReducer
from src.models.token_reduction.sata_merge import SataMerge, local_gearys_c, window_scores
from src.models.token_reduction.segmentor import PrithviTokenReductionSegmentor
from src.utils import kpi

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
P300 = "models/pretrained/prithvi/Prithvi_EO_V2_300M.pt"
CFG = "configs/exp1_sata"
CKPT = {
    "burn_lora": "results/checkpoints/kd_ladder/kd_teacher_lora_r8_seed_42_split_010pct",
    "burn_exp1b": "results/checkpoints/depth_merge/dm_24l_exp1b_seed_42_split_010pct",
    "sacrop_lora": "results/checkpoints/sa_crop_ladder/sa5_teacher_lora_r8_seed_42_split_010pct",
}
GRIDS = {"burn": (32, 32), "sacrop": (16, 16)}
RATIOS = (1.0, 0.75, 0.6, 0.4375, 0.33, 0.25)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


@pytest.fixture(scope="session", autouse=True)
def _cache_pretrained():
    """Read the 1.2 GB pretrained file once per session."""
    real, cache = torch.load, {}

    def cached(f, *a, **kw):
        if str(f) != P300:
            return real(f, *a, **kw)
        if "sd" not in cache:
            cache["sd"] = real(f, *a, **kw)
        return cache["sd"]

    torch.load = cached
    yield
    torch.load = real


def _ckpt(name):
    hits = glob.glob(f"{CKPT[name]}/**/*.ckpt", recursive=True)
    assert len(hits) == 1, f"expected one checkpoint in {CKPT[name]}, found {hits}"
    return hits[0]


def _images(ds, n):
    cfg = kpi.load_config(f"{CFG}/{ds}_lora24.yaml")
    return kpi.load_split(cfg, "val", limit=n)[0].to(DEV)


def _new_model(cfg_name, ckpt=None, overrides=()):
    cfg = kpi.load_config(f"{CFG}/{cfg_name}.yaml", overrides)
    model = PrithviTokenReductionSegmentor(**cfg["model"]["params"])
    if ckpt:
        kpi.load_weights(model, _ckpt(ckpt))
    return model.to(DEV).eval()


class _Encoder(torch.nn.Module):
    """Stand-in for the encoder when only the reducer is tested: block i has an identity norm1."""

    def __init__(self, n=24):
        super().__init__()
        self.blocks = torch.nn.ModuleList()
        for _ in range(n):
            b = torch.nn.Module()
            b.norm1 = torch.nn.Identity()
            self.blocks.append(b)


def _reducer(**kw):
    r = SataMerge(**kw)
    r.bind(_Encoder())
    return r


def _merged_tokens(state):
    """(B, N) True where a patch token shares its reduced token with at least one other."""
    return torch.gather(state["counts"], 1, state["dst"])[:, 1:] > 1


# 1 ─ keep_ratio 1.0 without adapter = plain 24L LoRA r8
@torch.no_grad()
@pytest.mark.parametrize("ds,size,classes", [("burn", 512, 2), ("sacrop", 256, 5)])
def test_keep_ratio_one_equals_plain_lora(ds, size, classes):
    x = _images(ds, 2)
    ref = PrithviFCNSegmentor(P300, num_classes=classes, adaptation="lora", lora_rank=8, lora_alpha=8, img_size=size)
    kpi.load_weights(ref, _ckpt(f"{ds}_lora"))
    y_ref = ref.to(DEV).eval()(x)
    del ref
    off = ["model.params.adapter.spatial_conv=false", "model.params.token_reduction.keep_ratio=1.0"]
    for cfg_name, ov in ((f"{ds}_sata_A", off), (f"{ds}_sata_C", off), (f"{ds}_lora24", [])):
        m = _new_model(cfg_name, f"{ds}_lora", ov)
        y = m(x)
        assert y.shape == (2, classes, size, size)
        assert (y - y_ref).abs().max().item() < 1e-5, cfg_name
        del m


# 2 ─ default config + reused Exp 1B checkpoint = old Exp 1B code
@torch.no_grad()
def test_default_equals_exp1b_code():
    """Pixel agreement > 99.9% in normal mode, and identical logits in deterministic mode.
    In normal mode CUDA's scatter_add sums in varying order; the 1e-6 noise can swap near-tied tokens
    at a refresh, so even the old code does not reproduce its own logits exactly from run to run."""
    x = _images("burn", 4)
    cfg = kpi.load_config("configs/depth_merge/24l_exp1b.yaml")
    old = PrithviFCNSataTopoLoRASegmentor(**cfg["model"]["params"])
    kpi.load_weights(old, _ckpt("burn_exp1b"))
    old.to(DEV).eval()
    new = _new_model("burn_sata_A", "burn_exp1b")
    agree = (new(x).argmax(1) == old(x).argmax(1)).float().mean().item()
    assert agree > 0.999, f"pixel agreement {agree:.5f}"
    assert new.reducer.stats()["tokens_per_block"] == [1025] * 8 + [449] * 16
    with kpi.deterministic():
        assert torch.equal(new(x), old(x))


# 3 ─ restore gives the full grid back in the original order
@torch.no_grad()
@pytest.mark.parametrize("mode", ["token", "window"])
@pytest.mark.parametrize("ds", ["burn", "sacrop"])
def test_restore_full_grid_and_order(mode, ds):
    H, W = GRIDS[ds]
    torch.manual_seed(0)
    x = torch.randn(3, 1 + H * W, 64, device=DEV)
    r = _reducer(mode=mode)
    small, state = r.reduce(x, (H, W), 8)
    assert small.shape[1] < x.shape[1]
    # nothing changed between merge and unmerge: the feature map comes back unchanged
    assert torch.equal(r.restore(small, state), x)
    # each reduced token's update lands on exactly the tokens that were merged into it
    bucket = torch.arange(small.shape[1], device=DEV, dtype=x.dtype).view(1, -1, 1).expand_as(small)
    delta = r.restore(small + bucket, state) - x
    want = state["dst"].unsqueeze(-1).expand_as(delta).to(x.dtype)
    assert (delta - want).abs().max().item() < 1e-3
    assert (state["dst"][:, 0] == 0).all() and (state["dst"][:, 1:] > 0).all()  # CLS stays alone and first
    # unmerged tokens pass through the merge untouched
    kept = ~_merged_tokens(state)
    back = torch.gather(small, 1, state["dst"].unsqueeze(-1).expand_as(x))[:, 1:]
    assert torch.allclose(back[kept], x[:, 1:][kept], atol=1e-5)


# 4 ─ window mode never merges the window holding an edge token, and merged groups are 2x2 windows
@torch.no_grad()
@pytest.mark.parametrize("ds", ["burn", "sacrop"])
def test_window_with_edge_token_is_never_merged(ds):
    H, W = GRIDS[ds]
    torch.manual_seed(0)
    base, odd = torch.randn(2, 64, device=DEV)
    for pos in (0, W - 1, 5 * W + 6, H * W // 2 + 3, H * W - 1):
        x = base.expand(1, 1 + H * W, 64) + 0.01 * torch.randn(1, 1 + H * W, 64, device=DEV)
        x[:, 1 + pos] = odd
        r = _reducer(mode="window")
        _, state = r.reduce(x, (H, W), 8)
        merged = _merged_tokens(state)[0].view(H, W)
        i, j = 2 * (pos // W // 2), 2 * (pos % W // 2)
        assert not merged[i:i + 2, j:j + 2].any(), f"window of edge token {pos} was merged"
        assert merged.sum().item() == 4 * r.plan(H * W)[0]
        win = merged.view(H // 2, 2, W // 2, 2).permute(0, 2, 1, 3).reshape(-1, 4)
        assert ((win.sum(1) == 0) | (win.sum(1) == 4)).all()
        dst = state["dst"][0, 1:].view(H // 2, 2, W // 2, 2).permute(0, 2, 1, 3).reshape(-1, 4)
        assert (dst[win.all(1)] == dst[win.all(1)][:, :1]).all()  # the four tokens share one bucket


# 5 ─ token budget: round(keep_ratio * N) up to group rounding, for every image and scorer
@torch.no_grad()
@pytest.mark.parametrize("mode", ["token", "window"])
@pytest.mark.parametrize("ds", ["burn", "sacrop"])
def test_kept_token_count(mode, ds):
    H, W = GRIDS[ds]
    N = H * W
    torch.manual_seed(0)
    x = torch.randn(4, 1 + N, 32, device=DEV)
    for ratio in RATIOS:
        counts = {}
        for scorer in ("moran", "random", "geary"):
            small, state = _reducer(mode=mode, scorer=scorer, keep_ratio=ratio).reduce(x, (H, W), 8)
            counts[scorer] = small.shape[1] - 1
            if state is not None:  # every bucket is used in every image: no padding hides in the count
                used = [len(torch.unique(d)) for d in state["dst"]]
                assert used == [small.shape[1]] * 4
        assert abs(counts["moran"] - round(ratio * N)) <= 1, (ratio, counts)
        assert len(set(counts.values())) == 1, (ratio, counts)
    assert _reducer().plan(1024) == (192, 256)  # Exp 1B: 256 kept + 192 merged groups
    assert _reducer().plan(256) == (48, 64)     # 113 of 257 tokens on SA-crop
    with pytest.raises(ValueError):
        _reducer(keep_ratio=0.2)


# 6 ─ merging and refresh happen exactly at the configured blocks
@torch.no_grad()
@pytest.mark.parametrize("cfg_name,blocks", [
    ("burn_sata_A", [8, 12, 16, 20]), ("burn_sata_D", [4, 8, 12, 16, 20]), ("sacrop_sata_C", [8, 12, 16, 20]),
])
def test_refresh_blocks(cfg_name, blocks, monkeypatch):
    ds = cfg_name.split("_")[0]
    N = GRIDS[ds][0] * GRIDS[ds][1]
    m = _new_model(cfg_name, overrides=["model.params.weights_path=''"])
    calls, sizes, seen = [], [], {}
    real = SataMerge.reduce

    def spy(self, x, grid_hw, i):
        calls.append(i)
        sizes.append(x.shape[1])
        return real(self, x, grid_hw, i)

    monkeypatch.setattr(SataMerge, "reduce", spy)
    for i, b in enumerate(m.encoder.blocks):
        b.register_forward_pre_hook(lambda _m, a, i=i: seen.__setitem__(i, a[0].shape[1]))
    out = m(_images(ds, 2))
    assert calls == blocks
    assert sizes == [N + 1] * len(blocks)  # every refresh sees the full grid again
    small = 1 + sum(m.reducer.plan(N))
    want = [N + 1 if i < blocks[0] else small for i in range(24)]
    assert [seen[i] for i in range(24)] == want == m.reducer.stats()["tokens_per_block"]
    assert out.shape[-2:] == (m.img_size, m.img_size)


# 7 ─ folding LoRA does not change the output
@torch.no_grad()
@pytest.mark.parametrize("cfg_name,ckpt", [("burn_sata_A", "burn_exp1b"), ("burn_sata_A", None), ("sacrop_sata_C", None)])
def test_fold_lora(cfg_name, ckpt):
    """Folded = unfolded within 1e-3 for the same routing (which tokens merge with which).
    The routing is replayed because it is a discrete choice: the 1e-7 rounding of the fold can swap tokens
    with nearly equal scores in token mode. That sensitivity belongs to the merging, not to the fold, and
    is covered by the second check: a trained model with free routing predicts the same classes."""
    m = _new_model(cfg_name, ckpt)
    if ckpt is None:  # LoRA starts at zero: give it weights, or there is nothing to fold
        g = torch.Generator().manual_seed(0)
        for n, p in m.named_parameters():
            if "lora_" in n:
                p.data = (torch.randn(p.shape, generator=g) * 0.02).to(p)
    x = _images(cfg_name.split("_")[0], 2)
    assert count_lora_modules(m) > 0
    routes, real = [], m.reducer.route
    with kpi.deterministic():
        m.reducer.route = lambda *a: routes.append(real(*a)) or routes[-1]
        y0 = m(x)
        fold_lora(m)
        assert count_lora_modules(m) == 0
        assert len(routes) == len(m.reducer.blocks)
        replay = iter(routes)
        m.reducer.route = lambda *a: next(replay)
        assert (m(x) - y0).abs().max().item() < 1e-3
        m.reducer.route = real
        if ckpt is not None:
            assert (m(x).argmax(1) == y0.argmax(1)).float().mean().item() > 0.999


# 8 ─ uniform half vs checkerboard half: merges go to the uniform half
@torch.no_grad()
@pytest.mark.parametrize("mode", ["token", "window"])
def test_merges_fall_in_uniform_half(mode):
    """An image through the pretrained encoder up to block 8. Left half constant, right half a
    checkerboard with one token per cell. At keep ratio 0.75 all merges fit into the uniform half;
    at 0.4375 at most 2/3 (512 of 768 merged tokens) can."""
    img = torch.zeros(1, 6, 512, 512, device=DEV)
    cells = (torch.arange(32, device=DEV)[:, None] + torch.arange(32, device=DEV)[None]) % 2
    board = (cells * 2.0 - 1.0).repeat_interleave(16, 0).repeat_interleave(16, 1)
    img[:, :, :, 256:] = board[None, None, :, 256:]
    left = torch.zeros(32, 32, dtype=torch.bool, device=DEV)
    left[:, :16] = True
    for scorer in ("moran", "geary"):
        for ratio, floor in ((0.75, 0.9), (0.4375, 0.6)):
            m = _new_model("burn_sata_A" if mode == "token" else "burn_sata_C", overrides=[
                f"model.params.token_reduction.scorer={scorer}", f"model.params.token_reduction.keep_ratio={ratio}"])
            states = []
            real = m.reducer.reduce
            m.reducer.reduce = lambda *a: states.append(real(*a)) or states[-1]
            m(img)
            merged = _merged_tokens(states[0][1])[0].view(32, 32)
            share = (merged & left).sum().item() / merged.sum().item()
            assert share > floor, f"{scorer}, keep {ratio}: {share:.3f} of the merges in the uniform half"


# 9 ─ SA-crop: labels are 0..4 on every split, 5 output channels, 5x5 confusion matrix
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_sacrop_labels_are_five_classes(split):
    from src.datasets.registry import build_datamodule
    cfg = kpi.load_config(f"{CFG}/sacrop_sata_A.yaml")
    assert cfg["data"]["class_remap"] == [0, 3, 4, 0, 0, 0, 2, 1, 0, 0]
    data = dict(cfg["data"])
    if split == "test":
        data["val_json"] = data["test_json"]
    dm = build_datamodule(data, split_json="data/splits/sa_crop/seed_42/split_100pct.json")
    dm.setup()
    ds = dm.train_ds if split == "train" else dm.val_ds
    assert len(ds) == (3000 if split == "train" else 1000)
    seen = set()
    for _, y in torch.utils.data.DataLoader(ds, batch_size=50, num_workers=8):
        seen |= set(torch.unique(y).tolist())
    assert seen == {0, 1, 2, 3, 4}


@torch.no_grad()
def test_sacrop_model_and_confusion_matrix_are_five_class():
    cfg = kpi.load_config(f"{CFG}/sacrop_sata_A.yaml")
    m = _new_model("sacrop_sata_A", overrides=["model.params.weights_path=''"])
    data = kpi.load_split(cfg, "val", limit=8)
    assert m(data[0][:2].to(DEV)).shape == (2, 5, 256, 256)
    metrics, cm, tokens, n = kpi.evaluate(m, data, 5, DEV, batch_size=4)
    assert len(cm) == 5 and all(len(row) == 5 for row in cm)
    assert sum(map(sum, cm)) == 8 * 256 * 256 and n == 8
    assert tokens["tokens_per_block"] == "257x8 113x16"
    assert set(metrics) >= {"crop_miou", "iou_c4", "f1_c4", "boundary_iou_c4", "per_image_iou"}


# extra ─ the KPI numbers themselves, on hand-computed toy maps
def test_kpis_hand_computed():
    gt = torch.tensor([[[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 2, 2], [2, 2, 2, 2]]])
    pr = torch.tensor([[[0, 0, 1, 0], [0, 0, 1, 1], [2, 2, 2, 2], [2, 2, 1, 2]]])
    ev = kpi.KpiEvaluator(3)
    ev.update(pr, gt)
    r = ev.compute()
    assert ev.cm.tolist() == [[4, 0, 0], [1, 3, 0], [0, 1, 7]]
    assert r["iou_c0"] == pytest.approx(4 / 5) and r["iou_c1"] == pytest.approx(3 / 5)
    assert r["iou_c2"] == pytest.approx(7 / 8)
    assert r["score"] == r["miou"] == pytest.approx((4 / 5 + 3 / 5 + 7 / 8) / 3)
    assert r["crop_miou"] == pytest.approx((3 / 5 + 7 / 8) / 2)
    assert r["per_image_iou"] == pytest.approx(r["miou"])
    assert r["f1_c1"] == pytest.approx(6 / 8) and r["precision_c1"] == pytest.approx(3 / 4)
    assert r["pixel_acc"] == pytest.approx(14 / 16)
    with pytest.raises(ValueError):
        ev.update(pr, gt + 1)

    ev = kpi.KpiEvaluator(2)
    gt2, pr2 = torch.zeros(2, 4, 4, dtype=torch.long), torch.zeros(2, 4, 4, dtype=torch.long)
    gt2[0, :2, :2] = 1; pr2[0, :2, :3] = 1; gt2[1, 3, 3] = 1
    ev.update(pr2, gt2)
    r = ev.compute()
    assert r["score"] == pytest.approx(4 / 7)                       # TP 4, FP 2, FN 1
    assert r["per_image_iou"] == pytest.approx((4 / 6 + 0) / 2)


# extra ─ scorers: Geary's C by brute force, window score = minimum of its four tokens
def test_geary_and_window_scores():
    torch.manual_seed(0)
    H, W, D = 6, 4, 5
    h = torch.randn(1, H * W, D)
    c = local_gearys_c(h, (H, W))[0].view(H, W)
    g = h[0].view(H, W, D)
    for i in range(H):
        for j in range(W):
            d = [((g[i, j] - g[a, b]) ** 2).mean() for a in range(max(0, i - 1), min(H, i + 2))
                 for b in range(max(0, j - 1), min(W, j + 2)) if (a, b) != (i, j)]
            assert c[i, j].item() == pytest.approx(torch.stack(d).mean().item(), abs=1e-5)
    s = torch.randn(1, H * W)
    want = [s[0].view(H, W)[i:i + 2, j:j + 2].min().item() for i in range(0, H, 2) for j in range(0, W, 2)]
    assert window_scores(s, (H, W))[0].tolist() == pytest.approx(want)


# extra ─ harness and encoder loop work for other TokenReducers, without method-specific code
class _DropHalf(TokenReducer):
    """Toy stacked method (refresh = False): each call keeps every second patch token."""
    refresh = False

    def reduce(self, x, grid_hw, block_idx):
        return torch.cat([x[:, :1], x[:, 1::2]], 1), x

    def restore(self, x_small, state):
        out = state.clone()
        out[:, :1] = x_small[:, :1]
        out[:, 1::2] = x_small[:, 1:]
        return out


@torch.no_grad()
def test_other_reducer_through_the_harness(monkeypatch):
    monkeypatch.setitem(tr.REDUCER_REGISTRY, "drop_half", _DropHalf)
    cfg = kpi.load_config(f"{CFG}/sacrop_lora24.yaml", [
        "model.params.weights_path=''", "model.params.token_reduction={method: drop_half, blocks: [2, 5], keep_ratio: 0.5}"])
    m = PrithviTokenReductionSegmentor(**cfg["model"]["params"]).to(DEV).eval()
    _, _, tokens, _ = kpi.evaluate(m, kpi.load_split(cfg, "val", limit=8), 5, DEV, batch_size=4)
    assert tokens["tokens_per_block"] == "257x2 129x3 65x19"
    assert m.encode(_images("sacrop", 2)).shape == (2, 257, 1024)
    if DEV.type == "cuda":
        import scripts.bench_kpis as bench
        monkeypatch.setattr(bench, "WARMUP", 1); monkeypatch.setattr(bench, "ITERS", 2)
        monkeypatch.setattr(bench, "OVERHEAD_ITERS", 2)
        fold_lora(m)
        res = bench.bench_model(m, cfg, _images("sacrop", 8), ["bf16"])
        assert 0 < res["gflops_encoder"] < res["gflops_total"]
        assert res["merge_overhead_ms_img_bsL"] > 0 and set(res["merge_overhead_parts_bs1"]) == {"reduce", "restore"}


# extra ─ gradients reach LoRA, adapter and head; frozen weights get none
@pytest.mark.parametrize("cfg_name", ["sacrop_sata_A", "sacrop_sata_C"])
def test_gradients_flow(cfg_name):
    m = _new_model(cfg_name, overrides=["model.params.weights_path=''"]).train()
    m.spatial_adapter.gamma.data.fill_(1.0)
    m(_images("sacrop", 2)).square().mean().backward()
    for i in (0, 8, 23):
        blk = m.encoder.blocks[i]
        assert blk.attn.qkv.lora_B.default.weight.grad.abs().sum() > 0
        assert blk.attn.qkv.base_layer.weight.grad is None
    assert m.spatial_adapter.adapter[0].weight.grad.abs().sum() > 0
    assert m.decoder.head[0].weight.grad.abs().sum() > 0


def test_configs_match_the_plan():
    """Stage 5a configs, and the training recipe of the reference runs they are compared with."""
    plan = {"A": ("token", [8, 12, 16, 20]), "B": ("token", [4, 8, 12, 16, 20]),
            "C": ("window", [8, 12, 16, 20]), "D": ("window", [4, 8, 12, 16, 20])}
    refs = {"burn": "configs/depth_merge/24l_lora_r8.yaml", "sacrop": "configs/sa_crop/ladder/teacher_24l_lora_r8.yaml"}
    for ds, ref_path in refs.items():
        ref = kpi.load_config(ref_path)
        for letter, (mode, blocks) in plan.items():
            cfg = kpi.load_config(f"{CFG}/{ds}_sata_{letter}.yaml")
            red = kpi.reduction_cfg(cfg)
            assert (red["mode"], red["blocks"], red["scorer"], red["keep_ratio"]) == (mode, blocks, "moran", 0.4375)
            assert cfg["model"]["params"]["adapter"]["spatial_conv"] is True
            assert (cfg["data"], cfg["loss"], cfg["optimizer"]) == (ref["data"], ref["loss"], ref["optimizer"])
            for k in ("max_epochs", "patience", "monitor_metric", "precision"):
                assert cfg["trainer"][k] == ref["trainer"][k]
            assert re.fullmatch(r"e1_(burn|sacrop)_sata_[A-D]", cfg["run_tag"])


def test_eval_rows_are_replaced_not_duplicated(tmp_path):
    path = tmp_path / "k.csv"
    kpi.upsert_rows([{"run_id": "a", "test_score": 0.1}, {"run_id": "b", "test_score": 0.2}], path)
    kpi.upsert_rows([{"run_id": "a", "test_score": 0.3}], path)
    rows = {r["run_id"]: r["test_score"] for r in kpi.read_rows(path)}
    assert rows == {"a": "0.3", "b": "0.2"}
    json.dumps(rows)
