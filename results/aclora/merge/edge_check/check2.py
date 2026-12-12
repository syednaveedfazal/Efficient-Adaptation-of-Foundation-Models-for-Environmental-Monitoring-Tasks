"""Label-free pixel edge scores vs burn boundary tokens, frozen data only."""
import json, sys
import numpy as np, torch, yaml
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.datasets.burn_scar import BurnScarDataset
from src.aclora.model import nodata_from_stats
from src.aclora.score import token_validity
cfg = yaml.safe_load(open("configs/aclora/gated_combined_r8.yaml")); data = cfg["data"]
st = json.load(open(data["stats_path"])); mean = torch.tensor(st["mean"]).view(1,6,1,1).cuda(); std = torch.tensor(st["std"]).view(1,6,1,1).cuda()
nodata = nodata_from_stats(data["stats_path"]).cuda()
ds = BurnScarDataset(data["raw_dir"], "validation", data["stats_path"], scene_ids=json.load(open(data["val_json"]))["scenes"])
P, H = 16, 32
def tok_std(v):                      # (B,1,512,512) -> (B,1024) within-token std
    m = F.avg_pool2d(v, P); m2 = F.avg_pool2d(v * v, P)
    return (m2 - m * m).clamp(min=0).sqrt().flatten(1)
def nbr_diff(v):                     # largest gap between a token's mean and its 8 neighbours
    m = F.avg_pool2d(v, P); mx = F.max_pool2d(m, 3, 1, 1); mn = -F.max_pool2d(-m, 3, 1, 1)
    return torch.maximum(mx - m, m - mn).flatten(1)
R = {}
def add(name, sel, tok):
    r = R.setdefault(name, dict(n=0, sel=0, bd=0, bds=0, bu=0, bus=0, bg=0, bgs=0)); v = tok["valid"]
    r["n"] += v.sum().item(); r["sel"] += (sel & v).sum().item()
    for k, ks, t in (("bd","bds","bd"),("bu","bus","burn"),("bg","bgs","bg")):
        r[k] += (tok[t] & v).sum().item(); r[ks] += (tok[t] & sel & v).sum().item()
with torch.no_grad():
    for x, m in DataLoader(ds, batch_size=8, num_workers=0):
        x, m = x.cuda().float(), m.cuda()
        valid = token_validity(x, nodata, patch=P)
        raw = x * std + mean
        nir, sw2 = raw[:, 3:4], raw[:, 5:6]
        nbr = (nir - sw2) / (nir + sw2).abs().clamp(min=1e-3)
        nbr = nbr.clamp(-1, 1)
        frac = F.avg_pool2d((m == 1).float().unsqueeze(1), P).flatten(1)
        tok = dict(valid=valid, bd=(frac > 0) & (frac < 1), burn=frac == 1, bg=frac == 0)
        s_in = tok_std(nbr); s_nb = nbr_diff(nbr)
        scores = {"NBR spread inside token": s_in, "NBR gap to neighbours": s_nb,
                  "NBR spread + gap": s_in / s_in.median() + s_nb / s_nb.median(),
                  "all-band spread": sum(tok_std(x[:, c:c+1]) for c in range(6))}
        for name, s in scores.items():
            for T in (256, 512):
                idx = s.masked_fill(~valid, 1e9).argsort(1)[:, :T]        # lowest edge score = merged
                sel = torch.zeros_like(valid).scatter_(1, idx, True)
                add(f"{name} / merge {T}", sel, tok)
d = lambda a, b: round(100 * a / b, 1) if b else None
out = {k: dict(selected=d(r["sel"], r["n"]), boundary_touched=d(r["bds"], r["bd"]), pure_burn_touched=d(r["bus"], r["bu"]), background_touched=d(r["bgs"], r["bg"])) for k, r in R.items()}
json.dump(out, open(sys.argv[1], "w"), indent=1)
for k, v in out.items(): print(f"{k:42}", v)
