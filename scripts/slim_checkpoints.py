"""
scripts/slim_checkpoints.py — convert full Lightning checkpoints to the slim format in place.

Slim = what SegmentationModule.on_save_checkpoint writes with trainer.slim_checkpoint: true:
frozen parameters (rebuilt bit-identically from the pretrained weights at construction) and
optimizer/scheduler state are dropped; trainable params + buffers are kept, "slim_checkpoint": True.

For every checkpoint the run's config is rebuilt (from results/metrics/<run>.json), the slim state is
loaded into a FRESH module, and every tensor of the original full state_dict must match exactly.
Only then is the original replaced (same filename, so best_ckpt paths in metrics JSONs stay valid).

    ~/.conda/envs/p29/bin/python scripts/slim_checkpoints.py results/checkpoints/kd_ladder [--dry]
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import torch
import yaml

from src.training.module import build_module


def cfg_for_run(run: str) -> dict:
    exp = json.loads((ROOT / "results" / "metrics" / f"{run}.json").read_text())["experiment"]
    cfg = yaml.safe_load(open(exp["config"]))
    split = exp.get("split_json")
    seed = cfg.get("seed", 42)
    if split:
        seed = json.load(open(split)).get("seed", seed)
    cfg["seed"] = seed
    cfg["split_tag"] = Path(split).stem if split else "split_100pct"
    return cfg


def slim_one(ckpt_path: Path, dry: bool) -> str:
    run = ckpt_path.parent.parent.name
    full = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if full.get("slim_checkpoint"):
        return "already slim"
    cfg = cfg_for_run(run)

    module = build_module(cfg)
    frozen = {n for n, p in module.named_parameters() if not p.requires_grad}
    sd = full["state_dict"]
    expected = set(module.state_dict().keys())
    if set(sd) != expected:
        raise RuntimeError(f"{run}: key mismatch vs rebuilt module: "
                           f"{sorted(set(sd) ^ expected)[:5]}")
    slim = {k: v for k, v in sd.items() if k not in frozen}

    # verify: fresh module + slim state == original full state, tensor by tensor
    fresh = build_module(cfg)
    missing, unexpected = fresh.load_state_dict(slim, strict=False)
    if unexpected or set(missing) - frozen:
        raise RuntimeError(f"{run}: slim load mismatch missing={sorted(set(missing) - frozen)[:5]} "
                           f"unexpected={unexpected[:5]}")
    got = fresh.state_dict()
    bad = [k for k, v in sd.items() if not torch.equal(got[k].cpu(), v)]
    if bad:
        raise RuntimeError(f"{run}: {len(bad)} tensors differ after slim reload, e.g. {bad[:3]}")

    out = dict(full)
    out["state_dict"] = slim
    out.pop("optimizer_states", None)
    out.pop("lr_schedulers", None)
    out["slim_checkpoint"] = True
    before = ckpt_path.stat().st_size
    if dry:
        return f"ok (dry) {len(sd)}->{len(slim)} keys, {before / 1e6:.0f} MB"
    tmp = ckpt_path.with_name(ckpt_path.name + ".slim_tmp")
    torch.save(out, tmp)
    # re-read the written file and check the trainable tensors once more before replacing
    back = torch.load(tmp, map_location="cpu", weights_only=False)["state_dict"]
    if set(back) != set(slim) or any(not torch.equal(back[k], slim[k]) for k in slim):
        tmp.unlink()
        raise RuntimeError(f"{run}: written slim file does not read back identically")
    os.replace(tmp, ckpt_path)
    return f"slimmed {len(sd)}->{len(slim)} keys, {before / 1e6:.0f} -> {ckpt_path.stat().st_size / 1e6:.0f} MB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    ckpts = sorted(Path(args.root).glob("*/*/*.ckpt"))
    # teachers last: KD students rebuild their teacher from these files while being verified
    ckpts.sort(key=lambda p: "teacher" in p.parent.parent.name)
    failed = 0
    for p in ckpts:
        try:
            print(f"{p.parent.parent.name}: {slim_one(p, args.dry)}", flush=True)
        except Exception as e:  # keep going; the original stays untouched
            failed += 1
            print(f"{p.parent.parent.name}: FAILED {e}", flush=True)
    print(f"done: {len(ckpts) - failed} ok, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
