"""
Phase 4 diagnostics (no training): what does the Moran's I rule keep and merge at block 8?

    python scripts/exp1_sata/diagnostics.py --dataset burn
    python scripts/exp1_sata/diagnostics.py --dataset sacrop

Burn scars use the reused 24L + Exp 1B checkpoint (10%, seed 42); SA-crop uses the 24L LoRA r8 checkpoint (10%,
seed 42) with post-hoc merging. Everything is measured on the test split at block 8, the first merge. Blocks 0-7
never merge, so the tokens arriving there are the same for every scorer and mode, and one pass serves all variants.
The output describes the rule; no setting is chosen from it.

Ground truth decides the token groups (token = 16x16 px patch):

    boundary      the patch holds more than one class
    background    class 0 only, in the patch and in the 5x5 tokens around it ("large uniform background")
    target        one target class only (burn, or one crop), in the patch and in its 8 neighbours

Writes results/exp1_sata/diagnostics_<dataset>.json and .npz (inputs of plot_diagnostics.py).
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.models.registry import build_model  # noqa: E402
from src.models.token_reduction.sata_merge import SataMerge  # noqa: E402
from src.utils import kpi  # noqa: E402

BLOCK = 8
PATCH = 16
SOURCES = {
    "burn": ("configs/exp1_sata/burn_sata_A.yaml", [],
             "results/checkpoints/depth_merge/dm_24l_exp1b_seed_42_split_010pct"),
    "sacrop": ("configs/exp1_sata/sacrop_sata_A.yaml", ["model.params.adapter.spatial_conv=false"],
               "results/checkpoints/sa_crop_ladder/sa5_teacher_lora_r8_seed_42_split_010pct"),
}
VARIANTS = {  # name -> SataMerge arguments (keep ratio 0.4375 for all)
    "moran": {}, "moran_centered": {"center": True}, "geary": {"scorer": "geary"}, "random": {"scorer": "random"},
}
GROUPS = ("boundary", "background", "target")
RGB = {"burn": (5, 3, 2), "sacrop": (3, 2, 1)}  # SWIR2-NIR-red shows burns, NIR-red-green shows crops


class _Stop(Exception):
    pass


@torch.no_grad()
def tokens_at_block(model, xs, device, batch):
    """(n, 1 + N, C) tokens arriving at block BLOCK = output of the block before it; the pass stops there."""
    out = []

    def grab(_module, _args, y):
        out.append(y.float().cpu())
        raise _Stop

    handle = model.encoder.blocks[BLOCK - 1].register_forward_hook(grab)
    try:
        for i in range(0, len(xs), batch):
            try:
                with torch.autocast("cuda", dtype=torch.float16):
                    model(xs[i:i + batch].to(device))
            except _Stop:
                pass
    finally:
        handle.remove()
    return torch.cat(out)


def token_groups(ys: torch.Tensor, n_classes: int):
    """Boolean (n, H, W) maps per group, and the class of single-class patches (-1 = mixed)."""
    share = F.avg_pool2d(F.one_hot(ys, n_classes).permute(0, 3, 1, 2).float(), PATCH)  # (n, C, H, W)
    top, cls = share.max(1)
    pure = top == 1.0

    def all_same(k):
        """Every token in the k x k window (cut off at the image border) is pure and has this token's class."""
        same = torch.stack([F.max_pool2d((~(pure & (cls == c))).float().unsqueeze(1), k, 1, k // 2).squeeze(1) == 0
                            for c in range(n_classes)], 1)
        return torch.gather(same, 1, cls.unsqueeze(1)).squeeze(1) & pure

    groups = {"boundary": ~pure, "background": all_same(5) & (cls == 0), "target": all_same(3) & (cls > 0)}
    return groups, torch.where(pure, cls, torch.full_like(cls, -1))


def group_shape(dst: torch.Tensor, counts: torch.Tensor, H: int, W: int, max_images: int):
    """Sizes and spatial layout of the merged groups (size > 1): contiguity (8-connected) and extent in tokens."""
    sizes, contiguous, extent = [], [], []
    for d, c in zip(dst[:max_images, 1:].cpu().numpy(), counts[:max_images].cpu().numpy()):
        for g in np.nonzero(c > 1)[0]:
            idx = np.nonzero(d == g)[0]
            r, q = idx // W, idx % W
            sizes.append(len(idx))
            extent.append(max(np.ptp(r), np.ptp(q)) + 1)
            todo, seen = [0], {0}
            while todo:
                k = todo.pop()
                near = np.nonzero((np.abs(r - r[k]) <= 1) & (np.abs(q - q[k]) <= 1))[0]
                new = [j for j in near if j not in seen]
                seen.update(new)
                todo += new
            contiguous.append(len(seen) == len(idx))
    sizes, extent = np.array(sizes), np.array(extent)
    return {"groups": len(sizes), "mean_size": float(sizes.mean()), "max_size": int(sizes.max()),
            "share_size_4": float((sizes == 4).mean()), "share_contiguous": float(np.mean(contiguous)),
            "median_extent_tokens": float(np.median(extent)), "p90_extent_tokens": float(np.percentile(extent, 90))}


def false_colour(x: torch.Tensor, bands) -> np.ndarray:
    """(n, 6, H, W) normalised tiles -> (n, H, W, 3) uint8, each band stretched to its 2nd-98th percentile per tile."""
    v = x[:, list(bands)].flatten(2)
    lo, hi = (torch.quantile(v[..., ::4], q, dim=-1, keepdim=True) for q in (0.02, 0.98))
    v = ((v - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1) * 255
    return v.reshape(len(x), 3, *x.shape[-2:]).permute(0, 2, 3, 1).byte().numpy()


def pick_tiles(ys: torch.Tensor, n: int = 8):
    """n test tiles for the figure, chosen from the ground truth only: evenly spaced over the share of target
    pixels, among tiles where background and target each cover at least 5% of the pixels."""
    share = (ys > 0).float().mean((1, 2))
    ok = torch.nonzero((share > 0.05) & (share < 0.95)).flatten()
    ok = ok[torch.argsort(share[ok], stable=True)]
    return ok[torch.linspace(0, len(ok) - 1, n).round().long()].tolist()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(SOURCES), required=True)
    ap.add_argument("--num_workers", type=int, default=6)
    args = ap.parse_args()
    device = torch.device("cuda")
    cfg_path, overrides, ckpt_dir = SOURCES[args.dataset]
    cfg = kpi.load_config(cfg_path, overrides)
    n_cls = kpi.num_classes(cfg)
    ckpts = list(Path(ckpt_dir).glob("**/*.ckpt"))
    assert len(ckpts) == 1, ckpts
    model = build_model(cfg["model"])
    kpi.load_weights(model, str(ckpts[0]))
    model.to(device).eval()
    xs, ys = kpi.load_split(cfg, "test", num_workers=args.num_workers)
    grid = (xs.shape[-2] // PATCH, xs.shape[-1] // PATCH)
    H, W = grid
    tok = tokens_at_block(model, xs, device, 4 if xs.shape[-1] > 256 else 32)
    batch = 32
    groups, _ = token_groups(ys.to(device), n_cls)
    tiles = pick_tiles(ys)

    # distance of every token to its image's mean token, relative to the mean token's length
    t = tok[:, 1:]
    mean = t.mean(1, keepdim=True)
    dist = ((t - mean).norm(dim=-1) / mean.norm(dim=-1)).numpy()
    frac = {g: m.float().mean().item() for g, m in groups.items()}
    print(f"{args.dataset}: {len(xs)} tiles, share of tokens per group {frac}")

    report = {"dataset": args.dataset, "checkpoint": str(ckpts[0]), "block": BLOCK, "keep_ratio": 0.4375,
              "n_images": len(xs), "tokens_per_image": H * W, "tile_indices": tiles, "share_of_tokens": frac, "variants": {}}
    arrays = {"dist": dist.astype(np.float16), "tiles": np.array(tiles)}
    for g, m in groups.items():
        arrays[f"group_{g}"] = m.reshape(len(xs), -1).cpu().numpy()

    for mode in ("token", "window"):
        for name, kw in VARIANTS.items():
            red = SataMerge(mode=mode, **kw).to(device)
            red.bind(model.encoder)
            torch.manual_seed(0)
            scores, merged, shapes = [], [], None
            with kpi.deterministic(), torch.autocast("cuda", dtype=torch.float16):
                for i in range(0, len(tok), batch):
                    x = tok[i:i + batch].to(device)
                    s = red.score(x[:, 1:], grid)
                    dst, _, counts, _ = red.route(x, s, grid, BLOCK)
                    scores.append(s.float().cpu())
                    merged.append((torch.gather(counts, 1, dst)[:, 1:] > 1).cpu())
                    if shapes is None and name != "random":
                        shapes = group_shape(dst, counts, H, W, 32)
            s, mg = torch.cat(scores).numpy(), torch.cat(merged)
            entry = {"share_merged_all": mg.float().mean().item(), "group_shape": shapes}
            for g, m in groups.items():
                m = m.reshape(len(xs), -1).cpu()
                v = s[m.numpy()]
                entry[g] = {"n": int(m.sum()), "share_merged": mg[m].float().mean().item(),
                            "score_quartiles": [float(q) for q in np.percentile(v, [25, 50, 75])]}
            # background tokens, by how close they are to the image's mean token (tenths of the background tokens)
            bg = arrays["group_background"]
            edges = np.quantile(dist[bg], np.linspace(0, 1, 11))
            which = np.clip(np.searchsorted(edges, dist[bg], side="right") - 1, 0, 9)
            entry["background_by_distance"] = {
                "distance_edges": edges.tolist(),
                "median_score": [float(np.median(s[bg][which == k])) for k in range(10)],
                "share_merged": [float(mg.numpy()[bg][which == k].mean()) for k in range(10)]}
            report["variants"][f"{mode}_{name}"] = entry
            if mode == "token":
                arrays[f"score_{name}"] = s.astype(np.float16)
            arrays[f"merged_{mode}_{name}"] = mg.numpy()
            print(f"  {mode:6s} {name:15s} merged: all {entry['share_merged_all']:.3f} | "
                  + " | ".join(f"{g} {entry[g]['share_merged']:.3f}" for g in GROUPS)
                  + (f" | groups: contiguous {shapes['share_contiguous']:.2f}, size 4 {shapes['share_size_4']:.2f}, "
                     f"max {shapes['max_size']}, extent {shapes['median_extent_tokens']:.0f}" if shapes else ""), flush=True)

    arrays["tile_rgb"] = false_colour(xs[tiles], RGB[args.dataset])
    arrays["tile_masks"] = ys[tiles].numpy().astype(np.uint8)
    out = kpi.OUT_DIR
    np.savez_compressed(out / f"diagnostics_{args.dataset}.npz", **arrays)
    json.dump(report, open(out / f"diagnostics_{args.dataset}.json", "w"), indent=1)
    print(f"wrote {out}/diagnostics_{args.dataset}.json and .npz")


if __name__ == "__main__":
    main()
