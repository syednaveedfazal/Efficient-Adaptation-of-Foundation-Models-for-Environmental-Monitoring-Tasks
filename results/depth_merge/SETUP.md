# Depth/merge study — setup and verification (Phase 1)

Branch `depth-merge` (from `sata-topolora` @ 46a043e). Outputs in `results/depth_merge/`.

## 1. Protocol of the 12-layer study (confirmed from `results/kd_ladder/RULES.md`, configs, metrics JSONs)

| Item | Value |
| --- | --- |
| Label budget | 10% (`split_010pct`, 54 scenes); a 5% check also exists |
| Seeds | **42, 123, 456** (not 42/43/44) → this study uses **42, 123, 456** for every run |
| Epochs / early stopping | max 100 epochs, early stopping patience 30 on `val/burn_iou_pooled`, best checkpoint kept |
| Optimiser | AdamW lr 2e-4, wd 1e-2, cosine; batch 4; `16-mixed` precision; CE 0.5 + Dice 0.5, class weights [1, 8] |
| Val (selection) | `data/splits/val_dev.json` — 132 of the 264 official validation scenes |
| Test (reporting) | `data/splits/val_test.json` — the other 132 scenes, scored once on the dev-selected checkpoint |
| Metric | burn IoU pooled over all pixels: Σ TP / Σ (TP + FP + FN) over the whole split (`SegmentationModule._accumulate_pooled`) |

**0.6727 vs 0.7918.** 0.6727 is seed 42 only, selected *and* scored on all 264 val scenes with the
Lightning batch-mean burn IoU (mean of per-batch IoUs; patience 15). 0.7918 is the 3-seed mean of *pooled*
IoU on the held-out 132-scene test half, which is both an easier half (24L batch-mean: dev 0.646, test 0.730)
and a metric that weights large, easy scars more (24L test: batch-mean 0.730 → pooled 0.792).

## 2. Reproduction with this task's evaluation script (`scripts/eval_full.py`)

`eval_full.py` rebuilds the model from the checkpoint's saved config, evaluates under fp16 autocast
(matches `16-mixed`) on `val_dev` and `val_test`, and writes the full metric set. All six checkpoints
reproduce the 12-layer study to ≤ 0.0001 (tolerance ±0.003): **PASS**.

| Run | test pooled (study) | test pooled (eval_full) | val pooled (study) | val pooled (eval_full) |
| --- | --- | --- | --- | --- |
| 24L LoRA r8, seed 42 | 0.7725 | 0.77246 | 0.6366 | 0.63661 |
| 24L LoRA r8, seed 123 | 0.7967 | 0.79667 | 0.7373 | 0.73733 |
| 24L LoRA r8, seed 456 | 0.8062 | 0.80621 | 0.6352 | 0.63521 |
| First-12 no KD, seed 42 | 0.7803 | 0.78032 | 0.6766 | 0.67663 |
| First-12 no KD, seed 123 | 0.8058 | 0.80575 | 0.7639 | 0.76388 |
| First-12 no KD, seed 456 | 0.8038 | 0.80381 | 0.7174 | 0.71738 |
| **mean 24L / First-12** | **0.7918 / 0.7966** | **0.7918 / 0.7966** | | |

These six rows are in `all_runs.csv` with `reused = y` (10% budget, Stage 1 and Stage 3).

## 3. Located code, configs and splits (reused as is)

| What | Where |
| --- | --- |
| First-12 truncation (12-layer study) | `src/models/distill_models.py`: `PrithviDistilledSegmentor` + `_remap_prithvi_depth_state_dict(block_indices=[0..11])`; config `configs/kd_ladder/s3_first12_nokd.yaml` (LoRA r32/α32 on qkv/proj/fc1/fc2 + unfrozen LayerNorms + FCN head on the final-normed block-11 tokens) |
| 24L LoRA r8 | `src/models/prithvi_fcn.py`: `PrithviFCNSegmentor`; config `configs/kd_ladder/teacher_24l_lora_r8.yaml` |
| Exp 1B Step 2 merge module | `src/models/sata_topolora.py`: `forward_features_persistent_sata` (persistent attention + FFN compression), `build_sata_routing` (Moran's-I scoring, keep_B = 256, 4:1), `merge_tokens_mlerp` (max-norm linear interpolation), `unmerge_tokens(unmerge_mode="delta")` (delta-residual unmerge); model `PrithviFCNSataTopoLoRASegmentor` with `freeze_attn_lora: false` (unfrozen attention LoRA) |
| Exp 1B Step 2 config | `configs/sata_topolora/sata_attn_ffn_mlerp_ref4.yaml` (start_block 8, routing_refresh_every 4 = Refresh-4, use_mlerp, unmerge delta, LoRA r8, SpatialConvAdapter 256) |
| Label-budget splits | `data/splits/seed_{42,123,456}/split_{001,010,025,050,100}pct.json` → 5 / 54 / 135 / 270 / 540 scenes for every seed (verified, and in test 6) |
| Val / test | `data/splits/val_dev.json` (132), `data/splits/val_test.json` (132) |

New code wraps these without changing them: `src/models/depth_merge.py` (`PrithviFirstKSegmentor`) calls
`_remap_prithvi_depth_state_dict` and `forward_features_persistent_sata` directly; only `start_block` and
`routing_refresh_every` come from the schedule.

## 4. Prithvi-EO-2.0-100M-TL

- TerraTorch backbone name: **`prithvi_eo_v2_100_tl`** (terratorch 1.2.14, `models/backbones/prithvi_vit.py`;
  HF `ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL`, file `Prithvi_EO_V2_100M_TL.pt`). TerraTorch is not installed
  in `p29`; the HF repo ships the same `prithvi_mae.py` as the 300M model (byte-identical), so the weights are
  loaded with the project's loader into `PrithviMAE(embed_dim=768, depth=12, num_heads=12)`.
- Bands: pretrained on HLS B02, B03, B04, B05 (NIR narrow), B06 (SWIR1), B07 (SWIR2) — the same 6 HLS bands, same
  order, as the burn-scar tiles and the 300M model. `in_chans = 6`, patch 16 → 512×512 gives 32×32 = 1024 tokens
  (+ CLS); the fixed sin-cos position embedding is regenerated for 512×512 (pretrained at 224), exactly as for 300M.
- The TL variant's temporal/location coordinate encoders are disabled (tiles have no dates/coordinates); the
  two `*_embed_enc.scale` keys are the only unused weights.
- Weights downloaded to `models/pretrained/prithvi_100m_tl/` (new folder).

## 5. Deviations / decisions

- **Seeds**: 42, 123, 456 (the 12-layer study's set), as the task allows.
- **Merging adds no trainable parameters on first-k**: the first-k recipe already trains LoRA on `attn.qkv` /
  `attn.proj` (the attention LoRA Exp 1B unfreezes). Exp 1B's `SpatialConvAdapter` is *not* added to first-k,
  so merged and unmerged first-k differ only in merging. The 24L + Exp 1B rows keep the adapter (exact Exp 1B model).
- **`late` on k ≤ 8 merges nothing** (it starts at absolute block 8), so it is identical to unmerged first-k.
- **Exp 1B under the new protocol**: the existing Exp 1B runs (seed 42; all-264 val, patience 15, batch-mean
  metric, checkpoints deleted) do not match the protocol and are retrained (`configs/depth_merge/24l_exp1b.yaml`,
  identical model parameters).
- **Slim checkpoints (new opt-in flag `trainer.slim_checkpoint: true`)**: the home quota is 100 GB and 94.5 GB
  were in use at the start; a normal 24L checkpoint is 1.2 GB. New runs save only trainable parameters and
  buffers (frozen weights are rebuilt bit-identically from the pretrained file; optimizer state dropped):
  14–45 MB per run. Loading verifies that only frozen parameters are absent. Existing configs are unaffected.
- **Boundary IoU** uses d = 3 px inner bands (Cheng et al. 2021); the tile edge is not a boundary. Predictions
  are 32×32 logits upsampled ×16, so values are low for every model: ground truth averaged to 16-px patches
  and upsampled scores only 0.25. Compare models with it, not with other papers.
- **IoU by scar size** is object-level: each 8-connected GT scar is paired with all predicted components touching
  it; predicted blobs touching no scar count only in the pooled metrics. The test split has only 11 small scars
  (73 medium, 65 large), so the small-scar IoU is noisy.
- **Latency**: the 12-layer study measured fp16 AMP; this study reports fp32 and bf16 autocast (task spec),
  TF32 left at PyTorch defaults and recorded in `latency_a40.json`.

## 6. GPU-hour estimate (before Phase 5)

Per-epoch cost fitted on the A40 kd_ladder logs (`results/metrics/kd_*`, epochs from `results/logs`):
24L LoRA r8 6.1 s/epoch at 27 train scenes and 7.6 s at 54 → ≈ 0.056 s per train scene + 4.6 s
(dev validation on 132 scenes + overhead); First-12 ≈ 0.028 s/scene + 3.6 s. Other k scale linearly in k.
Assumptions: 90 epochs per run (observed 54–101 with patience 30; conservative), +3 min per run for
loading, final val/test and `eval_full.py`; merged first-k and Prithvi-100M costed like First-12; Exp 1B like 24L.
Cross-check: the old 24L 100% runs took 0.47–0.60 h (patience 15) vs 0.92 h assumed here.

| Budget (scenes) | 24L / Exp 1B | First-6 | First-8 | First-10 | First-12 (= merged, 100M) | First-16 |
| --- | --- | --- | --- | --- | --- | --- |
| 1% (5) | 0.17 h | | | | 0.14 h | |
| 10% (54) | 0.24 h | 0.15 h | 0.16 h | 0.17 h | 0.18 h | 0.20 h |
| 25% (135) | 0.36 h | | | | 0.24 h | |
| 50% (270) | 0.54 h | | | | 0.33 h | |
| 100% (540) | 0.92 h | 0.31 h | 0.38 h | 0.45 h | 0.52 h | 0.65 h |

| Stage | New runs | GPU-h |
| --- | --- | --- |
| Stage 1: k ∈ {6, 8, 10, 16} × {10, 100%} × 3 seeds; First-12 and 24L at 100% × 3 (10% reused) | 30 | 11.7 |
| Stage 2: 3 schedules on First-k\* (10%, seed 42) + First-12 with chosen schedule if k\* ≠ 12 | 3–4 | 0.7 |
| Stage 3: 24L LoRA (1/25/50%) 9, Exp 1B 15, First-12 (1/25/50%) 9, main model 14, Prithvi-100M 15 | 62 | 20.3 |
| Stage 3 extra if k\* ≠ 12 (First-k\* at 1/25/50%) | 9 | 1.8 |
| Latency bench, tests, re-evaluations | — | 1.0 |
| **Total** | **≈ 105** | **≈ 35.5 (≈ 43 with a 20% margin)** |

Below the 60 GPU-h stop threshold → proceed. Each stage's actual GPU time (sum of `train_time_s` + eval)
is checked against its row; > 25% over → stop and ask. Disk: ≈ 105 slim checkpoints × 14–45 MB ≈ 3.5 GB.
