"""Frozen-encoder check: which tokens would a merge rule touch? No training, labels only for scoring the rule."""
import json, sys
import numpy as np, torch, yaml
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.datasets.burn_scar import BurnScarDataset
from src.models.prithvi_fcn import PrithviFCNSegmentor
from src.aclora.model import nodata_from_stats, token_scores, block_scores
from src.aclora.module import connected_components
from src.aclora.score import SCORES, combined_bins

cfg = yaml.safe_load(open("configs/aclora/gated_combined_r8.yaml")); data, mp = cfg["data"], cfg["model"]["params"]
alloc = json.load(open(mp["allocation_path"]))
dev = "cuda"; torch.manual_seed(0)
enc = PrithviFCNSegmentor(mp["weights_path"], adaptation="linear_probe").to(dev).eval().encoder
nodata = nodata_from_stats(data["stats_path"]).to(dev)
ids = json.load(open(data["val_json"]))["scenes"]
ds = BurnScarDataset(data["raw_dir"], "validation", data["stats_path"], scene_ids=ids)
print("images", len(ds), flush=True)
grid = tuple(enc.patch_embed.grid_size[1:]); P = enc.patch_embed.patch_size[1]; H, W = grid
BLOCKS = (0, 8, 16, 23)

rules = {}
def add(name, sel, tok, burn_flag=None, merged_into_other=None):
    r = rules.setdefault(name, {k: 0.0 for k in ("n","sel","bd","bd_sel","burn","burn_sel","bg","bg_sel","small","small_sel","pairs","cross")})
    v = tok["valid"]
    r["n"] += v.sum().item(); r["sel"] += (sel & v).sum().item()
    for k in ("bd","burn","bg","small"):
        r[k] += (tok[k] & v).sum().item(); r[k+"_sel"] += (tok[k] & sel & v).sum().item()
    if merged_into_other is not None:
        r["pairs"] += merged_into_other[0]; r["cross"] += merged_into_other[1]

def partner_cross(feat, idx, maj):
    """SATA-style: split the set in alternating halves, each A1 goes to its best cosine match anywhere in A2."""
    p = c = 0
    f = F.normalize(feat.float(), dim=-1)
    for b in range(feat.shape[0]):
        a1, a2 = idx[b, 0::2], idx[b, 1::2]
        j = (f[b, a1] @ f[b, a2].T).argmax(1)
        p += a1.numel(); c += (maj[b, a1] != maj[b, a2[j]]).sum().item()
    return p, c

def neighbour_cross(feat, idx, maj):
    """Same tokens, but the partner must be one of the 8 spatial neighbours."""
    p = c = 0
    f = F.normalize(feat.float(), dim=-1)
    off = [(dy, dx) for dy in (-1,0,1) for dx in (-1,0,1) if (dy, dx) != (0, 0)]
    for b in range(feat.shape[0]):
        t = idx[b, 0::2]; y, x = t // W, t % W
        best = torch.full_like(t, -1); sc = torch.full(t.shape, -2.0, device=t.device)
        for dy, dx in off:
            yy, xx = y + dy, x + dx
            ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            n = (yy.clamp(0, H-1) * W + xx.clamp(0, W-1))
            s = (f[b, t] * f[b, n]).sum(-1).masked_fill(~ok, -2.0)
            up = s > sc; sc = torch.where(up, s, sc); best = torch.where(up, n, best)
        p += t.numel(); c += (maj[b, t] != maj[b, best]).sum().item()
    return p, c

with torch.no_grad():
    for x, m in DataLoader(ds, batch_size=4, num_workers=0):
        x, m = x.to(dev), m.to(dev)
        valid, s_loc, e = token_scores(enc, x, nodata, SCORES["ac"], return_embeddings=True)
        s_nl = SCORES["nonlocal"](e, valid, grid)
        bins = combined_bins(s_loc, s_nl, valid, alloc["local_median"], alloc["nonlocal_median"])
        gt = (m == 1)
        frac = F.avg_pool2d(gt.float().unsqueeze(1), P).flatten(1)
        lab = connected_components(gt); size = torch.zeros_like(lab, dtype=torch.float32)
        for b in range(lab.shape[0]):
            c = torch.bincount(lab[b].flatten()); size[b] = c[lab[b]].float()
        small_px = (gt & (size < 256)).float()
        small = F.max_pool2d(small_px.unsqueeze(1), P).flatten(1) > 0
        tok = dict(valid=valid, bd=(frac > 0) & (frac < 1), burn=frac == 1, bg=frac == 0, small=small)
        maj = frac > 0.5
        B, N = valid.shape
        for T in (256, 512):
            rnd = torch.rand(B, N, device=dev).masked_fill(~valid, -1).argsort(1, descending=True)[:, :T]
            sel = torch.zeros(B, N, dtype=torch.bool, device=dev).scatter_(1, rnd, True)
            add(f"random top{T}", sel, tok, merged_into_other=partner_cross(e, rnd, maj))
            idx = s_loc.masked_fill(~valid, -9).argsort(1, descending=True)[:, :T]
            sel = torch.zeros(B, N, dtype=torch.bool, device=dev).scatter_(1, idx, True)
            add(f"local top{T} / global partner", sel, tok, merged_into_other=partner_cross(e, idx, maj))
            add(f"local top{T} / neighbour partner", sel, tok, merged_into_other=neighbour_cross(e, idx, maj))
        add("bins 2+3 (high local)", bins >= 2, tok)
        add("bin 3 only", bins == 3, tok)
        s = block_scores(enc, x, valid, "sata")
        feats = enc.forward_features(x.float())
        for l in BLOCKS:
            idx = s[:, l].masked_fill(~valid, -9).argsort(1, descending=True)[:, :512]
            sel = torch.zeros(B, N, dtype=torch.bool, device=dev).scatter_(1, idx, True)
            add(f"SATA block {l} top512 / global partner", sel, tok, merged_into_other=partner_cross(feats[l][:, 1:], idx, maj))

out = {}
for k, r in rules.items():
    d = lambda a, b: round(100 * a / b, 1) if b else None
    out[k] = dict(tokens_selected_pct=d(r["sel"], r["n"]), boundary_touched_pct=d(r["bd_sel"], r["bd"]),
                  pure_burn_touched_pct=d(r["burn_sel"], r["burn"]), background_touched_pct=d(r["bg_sel"], r["bg"]),
                  small_scar_touched_pct=d(r["small_sel"], r["small"]),
                  merged_across_class_pct=d(r["cross"], r["pairs"]))
r = rules["bin 3 only"]
out["_token_mix"] = dict(boundary_pct=round(100*r["bd"]/r["n"],2), pure_burn_pct=round(100*r["burn"]/r["n"],2), background_pct=round(100*r["bg"]/r["n"],2), small_scar_pct=round(100*r["small"]/r["n"],2))
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
