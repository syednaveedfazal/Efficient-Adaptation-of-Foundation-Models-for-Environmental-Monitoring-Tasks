# Experiment 1 — setup and verification

Branch `exp1-sata-merge` (from `master` @ 051428d). Plan: `experiments.md`. All outputs are in `results/exp1_sata/`.
Environment: conda env `p29` (torch 2.14.1+cu126, Python 3.15), NVIDIA A40, SLURM on Bender.

## 1. Data

| | HLS Burn Scars | GEO-Bench m-SA-crop-type |
| --- | --- | --- |
| Loader | `src/datasets/burn_scar.py` (registry name `burn_scar`) | `src/datasets/sa_crop.py` (registry name `sa_crop`) |
| Training splits | `data/splits/seed_{42,123,456}/split_{001,010,025,100}pct.json` (5 / 54 / 135 / 540 scenes) | `data/splits/sa_crop/seed_{42,123,456}/split_{001,010,025,100}pct.json` (30 / 300 / 750 / 3,000 scenes) |
| Validation (selection) | `data/splits/val_dev.json` (132) | `data/splits/sa_crop/val_scenes.json` (1,000) |
| Test (reporting) | `data/splits/val_test.json` (132) | `data/splits/sa_crop/test_scenes.json` (1,000) |
| Input and token grid | 512×512 px, patch 16 → **32×32 = 1,024** tokens + CLS | 256×256 px, patch 16 → **16×16 = 256** tokens + CLS |
| Classes | 2 (burn = 1; missing data counts as 0) | 5, through `class_remap: [0,3,4,0,0,0,2,1,0,0]` in the loader: 1 wheat, 2 small grain grazing, 3 lucerne/medics, 4 planted pastures, 0 everything else (no data, fallow, wine grapes, weeds, canola, rooibos) |

- The token grids are confirmed by the token counter in `kpis.csv`: 1025x24 and 257x24 tokens (with CLS) for the unmerged model.
- The remap is applied by the loader to train, val and test alike. Test 9 scans all 5,000 label maps: only values 0–4 occur.
- Class names follow the original dataset's `labels.json` (Radiant Earth, Source Cooperative). They are not stored in this repo.
- No split was created or changed.
- **Label budgets: 1%, 10%, 25% and 100%.** The plan has 10% and 100%; 1% and 25% were added on request on 2026-12-30, for the main
  comparison (24L against SATA-Merge). The random control and the no-adapter ablation stay at 10%, the token-budget curves at 10% and 100%.

## 2. Existing checkpoints

| Model | Data | 10% | 1%, 25% and 100% |
| --- | --- | --- | --- |
| 24L LoRA r8 | Burn scars | `results/checkpoints/kd_ladder/kd_teacher_lora_r8_seed_{s}_split_010pct` | `results/checkpoints/depth_merge/dm_24l_lora_r8_seed_{s}_split_{001,025,100}pct` (same recipe) |
| 24L LoRA r8, 5 classes | SA-crop | `results/checkpoints/sa_crop_ladder/sa5_teacher_lora_r8_seed_{s}_split_010pct` | same folder, `…_split_{001,025,100}pct` |
| 24L + Exp 1B merge | Burn scars | `results/checkpoints/depth_merge/dm_24l_exp1b_seed_{s}_split_010pct` | same folder, `…_split_{001,025,100}pct` |

All 36 exist (seeds 42, 123, 456). Each study trained every budget from one config file, so the recipe is the same at all budgets. **Missing:** 24L + merge on SA-crop, at every budget. Those runs are trained in Phase 5.

Not used: `results/checkpoints/**/sa_crop_prithvi_fcn_lora_r8_*` (10 classes) and `sa_crop5_*` (5 classes, but patience 15 instead of 30).

## 3. Reproduction with `scripts/eval_kpis.py`: PASS for the plan's 18 checkpoints, 16 of 18 for the added 1% and 25%

The plan's 18 checkpoints (10% and 100%) match their earlier scores within ±0.003 (validation and test), and so do the three means the plan names.
Of the 18 added ones, two are slightly outside; see below the tables.
Main score: burn IoU, or 5-class mIoU for SA-crop. Made by `scripts/exp1_sata/check_reproduction.py`.

| Dataset | Model | Labels | Seed | Earlier val / test | New val / test | Diff val / test | OK |
|---|---|---|---|---|---|---|---|
| burn_scar | 24L + SATA-Merge A | 1% | 42 | 0.5116 / 0.5485 (after training: 0.5134 / 0.5518) | 0.5129 / 0.5518 | +0.0014 / +0.0033 | NO |
| burn_scar | 24L + SATA-Merge A | 1% | 123 | 0.3682 / 0.4417 (after training: 0.3707 / 0.4402) | 0.3718 / 0.4403 | +0.0036 / -0.0014 | NO |
| burn_scar | 24L + SATA-Merge A | 1% | 456 | 0.4122 / 0.5583 (after training: 0.4133 / 0.5566) | 0.4146 / 0.5573 | +0.0024 / -0.0010 | yes |
| burn_scar | 24L + SATA-Merge A | 10% | 42 | 0.6437 / 0.7743 (after training: 0.6431 / 0.7760) | 0.6444 / 0.7747 | +0.0006 / +0.0004 | yes |
| burn_scar | 24L + SATA-Merge A | 10% | 123 | 0.7293 / 0.7834 (after training: 0.7305 / 0.7813) | 0.7316 / 0.7843 | +0.0022 / +0.0008 | yes |
| burn_scar | 24L + SATA-Merge A | 10% | 456 | 0.6432 / 0.7850 (after training: 0.6456 / 0.7830) | 0.6454 / 0.7851 | +0.0022 / +0.0001 | yes |
| burn_scar | 24L + SATA-Merge A | 25% | 42 | 0.6955 / 0.8114 (after training: 0.6959 / 0.8112) | 0.6964 / 0.8126 | +0.0008 / +0.0012 | yes |
| burn_scar | 24L + SATA-Merge A | 25% | 123 | 0.7394 / 0.8214 (after training: 0.7404 / 0.8205) | 0.7399 / 0.8203 | +0.0005 / -0.0011 | yes |
| burn_scar | 24L + SATA-Merge A | 25% | 456 | 0.7220 / 0.8204 (after training: 0.7227 / 0.8208) | 0.7199 / 0.8213 | -0.0021 / +0.0009 | yes |
| burn_scar | 24L + SATA-Merge A | 100% | 42 | 0.8357 / 0.8637 (after training: 0.8340 / 0.8641) | 0.8339 / 0.8646 | -0.0018 / +0.0009 | yes |
| burn_scar | 24L + SATA-Merge A | 100% | 123 | 0.8343 / 0.8358 (after training: 0.8354 / 0.8367) | 0.8352 / 0.8358 | +0.0009 / +0.0001 | yes |
| burn_scar | 24L + SATA-Merge A | 100% | 456 | 0.8383 / 0.8610 (after training: 0.8372 / 0.8617) | 0.8384 / 0.8627 | +0.0001 / +0.0017 | yes |
| burn_scar | 24L LoRA r8 | 1% | 42 | 0.4902 / 0.5464 (after training: 0.4902 / 0.5464) | 0.4902 / 0.5464 | +0.0000 / +0.0000 | yes |
| burn_scar | 24L LoRA r8 | 1% | 123 | 0.2336 / 0.2685 (after training: 0.2336 / 0.2685) | 0.2336 / 0.2685 | +0.0000 / +0.0000 | yes |
| burn_scar | 24L LoRA r8 | 1% | 456 | 0.4197 / 0.5516 (after training: 0.4197 / 0.5516) | 0.4197 / 0.5516 | +0.0000 / +0.0000 | yes |
| burn_scar | 24L LoRA r8 | 10% | 42 | 0.6366 / 0.7725 (after training: 0.6366 / 0.7725) | 0.6366 / 0.7725 | +0.0000 / +0.0000 | yes |
| burn_scar | 24L LoRA r8 | 10% | 123 | 0.7373 / 0.7967 (after training: 0.7373 / 0.7967) | 0.7373 / 0.7967 | +0.0000 / +0.0000 | yes |
| burn_scar | 24L LoRA r8 | 10% | 456 | 0.6352 / 0.8062 (after training: 0.6352 / 0.8062) | 0.6352 / 0.8062 | +0.0000 / -0.0000 | yes |
| burn_scar | 24L LoRA r8 | 25% | 42 | 0.6988 / 0.8222 (after training: 0.6988 / 0.8222) | 0.6988 / 0.8222 | +0.0000 / +0.0000 | yes |
| burn_scar | 24L LoRA r8 | 25% | 123 | 0.7478 / 0.8267 (after training: 0.7478 / 0.8267) | 0.7478 / 0.8267 | +0.0000 / +0.0000 | yes |
| burn_scar | 24L LoRA r8 | 25% | 456 | 0.7246 / 0.8393 (after training: 0.7246 / 0.8393) | 0.7246 / 0.8393 | +0.0000 / +0.0000 | yes |
| burn_scar | 24L LoRA r8 | 100% | 42 | 0.7707 / 0.8416 (after training: 0.7707 / 0.8416) | 0.7707 / 0.8416 | -0.0000 / +0.0000 | yes |
| burn_scar | 24L LoRA r8 | 100% | 123 | 0.8099 / 0.8248 (after training: 0.8099 / 0.8248) | 0.8099 / 0.8248 | +0.0000 / +0.0000 | yes |
| burn_scar | 24L LoRA r8 | 100% | 456 | 0.7751 / 0.8620 (after training: 0.7751 / 0.8620) | 0.7751 / 0.8620 | +0.0000 / +0.0000 | yes |
| sa_crop | 24L LoRA r8 | 1% | 42 | 0.2520 / 0.2524 | 0.2520 / 0.2524 | -0.0000 / -0.0000 | yes |
| sa_crop | 24L LoRA r8 | 1% | 123 | 0.2736 / 0.2574 | 0.2736 / 0.2574 | -0.0000 / -0.0000 | yes |
| sa_crop | 24L LoRA r8 | 1% | 456 | 0.2814 / 0.2810 | 0.2814 / 0.2810 | -0.0000 / +0.0000 | yes |
| sa_crop | 24L LoRA r8 | 10% | 42 | 0.3550 / 0.3597 | 0.3550 / 0.3597 | -0.0000 / -0.0000 | yes |
| sa_crop | 24L LoRA r8 | 10% | 123 | 0.3516 / 0.3482 | 0.3516 / 0.3482 | -0.0000 / -0.0000 | yes |
| sa_crop | 24L LoRA r8 | 10% | 456 | 0.3500 / 0.3527 | 0.3500 / 0.3527 | -0.0000 / -0.0000 | yes |
| sa_crop | 24L LoRA r8 | 25% | 42 | 0.3802 / 0.3689 | 0.3802 / 0.3689 | -0.0000 / -0.0000 | yes |
| sa_crop | 24L LoRA r8 | 25% | 123 | 0.3846 / 0.3753 | 0.3846 / 0.3753 | -0.0000 / -0.0000 | yes |
| sa_crop | 24L LoRA r8 | 25% | 456 | 0.3830 / 0.3700 | 0.3830 / 0.3700 | -0.0000 / -0.0000 | yes |
| sa_crop | 24L LoRA r8 | 100% | 42 | 0.4187 / 0.4198 | 0.4187 / 0.4198 | -0.0000 / -0.0000 | yes |
| sa_crop | 24L LoRA r8 | 100% | 123 | 0.4157 / 0.3990 | 0.4157 / 0.3990 | -0.0000 / -0.0000 | yes |
| sa_crop | 24L LoRA r8 | 100% | 456 | 0.4258 / 0.4057 | 0.4258 / 0.4057 | -0.0000 / -0.0000 | yes |

| Mean test score over seeds | Earlier | Plan | New | OK |
|---|---|---|---|---|
| burn_scar, 24L + SATA-Merge A, 1% (n=3) | 0.5162 | – | 0.5164 | yes |
| burn_scar, 24L + SATA-Merge A, 10% (n=3) | 0.7809 | 0.781 | 0.7813 | yes |
| burn_scar, 24L + SATA-Merge A, 25% (n=3) | 0.8177 | – | 0.8181 | yes |
| burn_scar, 24L + SATA-Merge A, 100% (n=3) | 0.8535 | – | 0.8544 | yes |
| burn_scar, 24L LoRA r8, 1% (n=3) | 0.4555 | – | 0.4555 | yes |
| burn_scar, 24L LoRA r8, 10% (n=3) | 0.7918 | 0.792 | 0.7918 | yes |
| burn_scar, 24L LoRA r8, 25% (n=3) | 0.8294 | – | 0.8294 | yes |
| burn_scar, 24L LoRA r8, 100% (n=3) | 0.8428 | – | 0.8428 | yes |
| sa_crop, 24L LoRA r8, 1% (n=3) | 0.2636 | – | 0.2636 | yes |
| sa_crop, 24L LoRA r8, 10% (n=3) | 0.3535 | 0.3535 | 0.3535 | yes |
| sa_crop, 24L LoRA r8, 25% (n=3) | 0.3714 | – | 0.3714 | yes |
| sa_crop, 24L LoRA r8, 100% (n=3) | 0.4081 | – | 0.4081 | yes |

36 runs checked, 2 outside ±0.003

**The two misses** are merged burn-scar models trained on 5 images (1% labels): 0.0033 (seed 42, test) and 0.0036 (seed 123, validation)
from the depth/merge study's re-evaluation. Both match the score measured right after training within 0.0011, and the two earlier
evaluations differ from each other by up to 0.0033. This is the rounding noise described below, so the checkpoints are used. No unmerged model misses.

**Merged models are not bit-reproducible in normal mode.** The unmerged models match to 4 decimals; the merged ones move
by up to 0.002 between evaluations of the same file, with the old code as well (seed 123, 10%, validation: 0.7353 during
training, 0.7305 right after it, 0.7293 in the depth/merge study). CUDA's `scatter_add` sums in varying order, and that noise
swaps tokens with nearly equal scores. With deterministic kernels the new and the old code give *identical* logits (test 2).
`eval_kpis.py` therefore evaluates in deterministic mode, so its scores are repeatable.

## 4. Merge code that is reused

Everything is in `src/models/sata_topolora.py`. The new wrapper imports these functions and does not change them.

| Part | Function or class | Old flag (`configs/depth_merge/24l_exp1b.yaml`) | New key (`configs/exp1_sata/*.yaml`) |
| --- | --- | --- | --- |
| Exp 1B model | `PrithviFCNSataTopoLoRASegmentor`, `forward_features_persistent_sata` | model name `prithvi_fcn_sata_attn_ffn_mlerp`, `persistent_attn_ffn: true` | model name `prithvi_token_reduction`, `token_reduction.method: sata_merge` |
| Moran's I score | `compute_morans_i` | `scoring: morans_i` (default) | `token_reduction.scorer: moran` |
| Choice and grouping of tokens | `build_sata_routing` | `keep_B: 256`, `merge_ratio: 4` | `token_reduction.keep_ratio: 0.4375`, `mode: token` |
| First merged block, refresh | – | `start_block: 8`, `routing_refresh_every: 4` | `token_reduction.blocks: [8, 12, 16, 20]` |
| Max-norm interpolation | `merge_tokens_mlerp` | `use_mlerp: true` | `merge_op: mlerp` (default) |
| Delta-residual unmerging | `unmerge_tokens` | `unmerge_mode: delta` | `unmerge: delta` (default) |
| Attention LoRA unfrozen | `apply_adaptation` | `freeze_attn_lora: false` | always (LoRA on `attn.qkv`, `attn.proj`, `mlp.fc1`, `mlp.fc2`) |
| Spatial adapter | `SpatialConvAdapter` | always on, `bottleneck_channels: 256` | `adapter.spatial_conv: true` or `false` |

New code: `src/models/token_reduction/` (interface, SATA-Merge, one model class for every method), `src/utils/kpi.py`,
`scripts/eval_kpis.py`, `scripts/bench_kpis.py`. The package is under `src/models/` because `models/` holds the pretrained weights.
Two existing files changed, with unchanged defaults: `src/models/registry.py` (one new model name) and `scripts/train.py`
(optional `trainer.log_dir` and `trainer.metrics_dir`).

## 5. Where the plan and the existing code disagree

"Reuse the existing code" took priority in each case, so SATA-Merge is exactly Exp 1B.

1. **Moran's I is not centred.** The plan says token features are centred on the image's mean token and that this matches the
   existing code. It does not: `compute_morans_i` uses the raw features. `token_reduction.center: true` adds the centring; the
   default is `false`. Phase 4 compares both.
2. **Token-mode groups are not spatially contiguous.** Each merged token joins the most similar of 192 anchors anywhere in the
   image, so group sizes also vary around 4. Only `window` mode merges fixed, contiguous 2×2 blocks. Phase 4 measures this.
3. **The Exp 1B keep ratio is 0.4375, not 0.44**: 256 kept + 192 merged groups = 448 of 1,024 tokens. A literal 0.44 would keep 451
   and no longer be Exp 1B. On SA-crop, 0.4375 keeps 112 of 256 tokens (113 with CLS).

Smaller choices: windows are merged with max-norm interpolation like the token groups, not with a plain average; the `random` scorer
randomises only *which* tokens merge, while grouping stays by similarity, so the control isolates the Moran's I rule.

## 6. GPU-hour estimate (written before Phase 5)

From the logs of the reused runs: burn scars 5.5 s/epoch at 10% and 24 s/epoch at 100% with merging; SA-crop 12.6 and 52 s/epoch
without merging (upper bound for merged runs). Epochs run: 77–99 (burn 10%), 58–100 (burn 100%), 34–44 (SA-crop).
Start-up, final validation and KPI evaluation add about 3 min per run.

| Stage | Runs | Estimate | Stop and ask above (+25%) |
| --- | --- | --- | --- |
| 5a | 3 burn × 11 min + 4 SA-crop × 11.5 min | 1.3 GPU-h | 1.6 |
| 5b, if config A is chosen | 14 runs at 10%, 3 SA-crop runs at 100% (34 min) | 4.3 GPU-h | 5.4 |
| 5b, if B, C or D is chosen | + 2 burn runs at 10% and 3 at 100% (35 min) | 6.4 GPU-h | 8.0 |
| 6 | 288 evaluations of 10–12 s + timing of 48 settings | 1.3 GPU-h | 1.6 |
| Bench, tests, re-evaluation, diagnostics | | 0.9 GPU-h | – |
| 1% and 25% labels (added later) | 3 SA-crop runs at 1% × 12 min + 3 at 25% × 15 min; 18 reused checkpoints evaluated | 1.5 GPU-h | 1.9 |
| **Total** | | **≈ 9.5 GPU-h (A)** | limit in the plan: 40 |

**Actually used:** 7.7 GPU-h. Stage 5a 1.0, Stage 5b 3.8, added label budgets 1.3, Stage 6 1.3, the rest for bench, tests, re-evaluation and diagnostics. No stage went over its estimate by more than 3%.
