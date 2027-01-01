# Task: Experiment 1 — build our method (SATA-Merge) on the full 24-block Prithvi, with a KPI harness

**Scope.** Build and evaluate **our** structure-aware token merging (SATA-Merge: Moran's I picks uniform
tokens, they are merged in the deeper blocks, and unmerged before the decoder) on the **original
Prithvi-EO-2.0-300M with all 24 blocks and LoRA**. Run it on a binary and a multi-class dataset, and produce
a complete set of KPIs.

**Out of scope for now:**
- Depth reduction (First-k / using only some blocks), distillation and quantization. They come later.
- ALGM, CTS, ToMe and other baselines. Colleagues will add those. This task must leave them a **shared
  evaluation harness and KPI format**, so their numbers drop into the same tables without changes.

Work phase by phase. After each phase run the checks, commit, and add 2–3 lines to
`results/exp1_sata/LOG.md`.

---

## 0. Ground rules

- Branch `exp1-sata-merge`. All outputs go to `results/exp1_sata/`. Do not modify or delete existing results,
  checkpoints or configs. New behaviour goes behind config flags; existing runs must reproduce.
- **Backbone:** Prithvi-EO-2.0-300M, **all 24 blocks**, LoRA r=8 on `attn.qkv`, `attn.proj`, `mlp.fc1`,
  `mlp.fc2`, FCN head. This is the same "24L LoRA r8" setup as all earlier reference runs. No truncation,
  no distillation.
- **Our method's recipe** = Exp 1B Step 2, our current best merging version:
  - persistent attention + FFN compression;
  - Refresh-4 (blocks 8, 12, 16, 20);
  - delta-residual unmerging;
  - unfrozen attention LoRA;
  - max-norm linear interpolation;
  - TopoLoRA SpatialConvAdapter (1×1 → 3×3 depthwise → 1×1).

  Reuse the existing code; do not rewrite the merging logic.
- **Datasets** (use the existing loaders and splits; never create new splits):

  | Dataset | Classes | Input | Tokens | Select on | Report on |
  | --- | --- | --- | --- | --- | --- |
  | HLS Burn Scars | 2 (burn / not burn) | 512×512, 6 HLS bands | 32×32 = 1,024 | `val_dev` (132 scenes) | `val_test` (132 scenes) |
  | GEO-Bench m-SA-crop-type | 5 (`class_remap [0,3,4,0,0,0,2,1,0,0]`) | 256×256, 6 HLS-matching bands | 16×16 = 256 | official val (1,000) | official test (1,000) |

- **SA-crop always uses 5 classes, never the original 10.**
  - Apply `class_remap [0,3,4,0,0,0,2,1,0,0]` in the dataset loader, for training, validation and test alike.
  - Classes: 0 = background + rare crops, 1–4 = the four main crops.
  - The FCN head has `num_classes = 5`.
  - All SA-crop metrics (mIoU, per-class IoU, boundary IoU, F1, pixel accuracy) are computed on the 5 classes.
  - Crop mIoU = mean over classes 1–4.
  - Reused SA-crop checkpoints must also be 5-class; if a 10-class one turns up, do not use it.
- **Label budgets:** 10% and 100%. **Seeds:** 42, 123, 456. Comparisons are paired by seed.
- **Choose on validation, report on test.** Test numbers are never used to pick a setting.
- **Decision rule:** a change "wins" only if it wins 3/3 seeds **and** the mean gain is at least +0.5 pp.
  Otherwise report "no detectable difference".
- **Reuse:** existing checkpoints of 24L LoRA r8 (both datasets) and of 24L + Exp 1B merge (burn scars,
  all budgets, 3 seeds, from the depth-merge study) are re-evaluated, not retrained, when dataset, budget,
  seed and recipe match. Mark them `reused` in the CSV.
- **Budget:** estimate GPU-hours from existing logs before Phase 5 and write the estimate to `SETUP.md`.
  **Stop and ask** if the total is above 40 GPU-hours, a stage runs more than 25% over its estimate, a split
  or checkpoint is missing, or a reused checkpoint does not reproduce.

---

## 1. Setup and verification (no training)

Write to `results/exp1_sata/SETUP.md`:

1. Paths of the dataset loaders, split files and class remap. Confirm the token grid: 32×32 for burn scars,
   16×16 for SA-crop.
2. Paths of the existing checkpoints:
   - 24L LoRA r8 on both datasets, at 10% and 100%, for all 3 seeds;
   - 24L + Exp 1B merge on burn scars.

   List which ones are missing. In particular, there is probably no 24L + merge run on SA-crop yet.
3. Re-evaluate the existing checkpoints with the new evaluation script from Phase 2. They must match the
   earlier reports within ±0.003:
   - burn scars, 10% (test, pooled): 24L 0.792, 24L + Exp 1B 0.781;
   - SA-crop, 10% (test, 5-class mIoU): 24L 0.3535.

   If not, stop and ask.
4. Locate the existing merge code: the Exp 1B module, the Moran's I function, the unmerge code and the
   SpatialConvAdapter. Note which flags control them.

---

## 2. Shared KPI harness (this is what colleagues will reuse)

### 2.1 Evaluation: `scripts/eval_kpis.py`
Input: a config + checkpoint. Output: one row per (model, dataset, budget, seed) appended to
`results/exp1_sata/kpis.csv`, plus a JSON with the full confusion matrix.

**Accuracy KPIs** (validation and test both, pooled over all pixels unless noted):

| KPI | Burn Scars | SA-crop |
| --- | --- | --- |
| Main score | burn IoU | mIoU over 5 classes |
| Secondary score | – | crop mIoU (classes 1–4) |
| Per-class IoU | both classes | all 5 classes |
| Precision / recall / F1 | burn class | per class |
| Pixel accuracy | yes (secondary) | yes (secondary) |
| Boundary IoU | IoU inside a 3-pixel band around ground-truth and predicted class edges | same |
| IoU by object size | connected components of ground-truth burn: small < 1,000 px, medium 1,000–10,000 px, large > 10,000 px | – |
| Per-image IoU | mean over images | mean over images |

### 2.2 Efficiency: `scripts/bench_kpis.py`
One measurement per architecture and dataset input size, not per seed.

- Fold LoRA into the weights before timing; assert that no LoRA modules remain.
- A40, `model.eval()`, `torch.no_grad()`, 20 warm-up iterations, 100 timed iterations, with
  `torch.cuda.synchronize()` around the timed loop. Repeat 3 times and report the median.
- **Batch sizes:** 1 and 4 for burn scars; 1 and 8 for SA-crop. **Precision:** fp32 and bf16 autocast with
  PyTorch SDPA. Record the TF32 setting.

**Efficiency KPIs:**
- ms/img and img/s (each batch size × precision);
- forward GFLOPs, encoder + decoder, 2 × MACs, at the dataset's input size; also the encoder alone;
- tokens kept per block (mean over the test set) and overall kept-token ratio;
- **merge overhead:** ms spent computing Moran's I plus gather/scatter, timed separately;
- peak inference memory (MB);
- total and trainable parameters;
- model size in MB at fp16;
- training wall time, epochs run, best epoch, peak training VRAM (taken from the training logs).

### 2.3 Interface for any token-reduction method: `models/token_reduction/base.py`
```python
class TokenReducer(nn.Module):
    def reduce(self, x, grid_hw, block_idx) -> (x_small, state)   # state holds the indices to restore
    def restore(self, x_small, state) -> x_full                    # full grid, before the decoder
    def stats(self) -> dict                                        # tokens kept, overhead timings
```
- SATA-Merge implements it in this task, wrapping the Exp 1B code.
- Write `docs/TOKEN_REDUCER_API.md`: how a colleague plugs in ALGM, CTS or ToMe on the same 24L backbone,
  and which config keys select it (`token_reduction.method`, `token_reduction.keep_ratio`,
  `token_reduction.blocks`).
- `eval_kpis.py` and `bench_kpis.py` must work for any `TokenReducer`, with no method-specific code.

Run both scripts now on the reused checkpoints. Save the rows to `kpis.csv`.

---

## 3. Our method: SATA-Merge module on 24L

Implement `models/token_reduction/sata_merge.py` as a `TokenReducer`, reusing the Exp 1B logic:

### 3.1 Scoring
- **Local Moran's I per token:** centre the token features on the image's mean token, then score each token
  by the mean cosine similarity to its 8 grid neighbours. This matches the existing implementation; reuse it.
  Edge tokens use the neighbours that exist.
- Scoring options, as config `token_reduction.scorer`:
  - `moran`: the main method;
  - `random`: same budget, random choice. This is our own control, not a baseline;
  - `geary` (optional): local Geary's C, the mean squared feature difference to the 8 neighbours; low means
    uniform.

### 3.2 Two grouping modes (config `token_reduction.mode`)
- `token` (Exp 1B default): keep the lowest-scoring tokens (edges and detail), merge the rest 4:1 into
  spatially contiguous groups.
- `window` (2×2 windows): score each 2×2 window by the **minimum** Moran's I of its 4 tokens, so that any edge
  token blocks the merge. The highest-scoring windows are averaged into one token.

### 3.3 Budget and schedule
- Merge a fixed number of tokens per image (top-K by score) from `token_reduction.keep_ratio`. This gives
  equal token counts per image: batch-friendly, with constant GFLOPs.
  - Default keep ratio = 0.44, the Exp 1B setting (449 / 1,025 tokens on burn scars).
  - On SA-crop (256 tokens) use the same ratio (about 113 tokens kept).
- `token_reduction.blocks`: first merged block and refresh blocks.
  - Default: merging from block 8, refresh at 8, 12, 16 and 20 (Exp 1B).
  - Blocks 0–7 always see all tokens.
- Merged tokens are used in attention and FFN (persistent merging).
- **Unmerge** before the FCN head with delta-residual unmerging (Exp 1B), so the head always receives the
  full grid.

### 3.4 Adapter option
- `adapter.spatial_conv: true|false` controls the TopoLoRA SpatialConvAdapter.
- Default **true** (the Exp 1B recipe). `false` is tested as an ablation in Stage 5b.

### 3.5 Tests: `tests/test_sata_merge.py`
1. With `keep_ratio = 1.0` and the adapter off, the output is identical (1e-5) to unmerged 24L LoRA r8 on both
   datasets.
2. With the default config on burn scars, the reused 24L + Exp 1B checkpoint gives the same predictions as the
   old code (pixel agreement > 99.9%).
3. After `restore`, the grid is full size (32×32 or 16×16, + CLS if used) and token order is preserved: an
   identity feature map comes back unchanged.
4. In `window` mode, a window that contains one artificial "edge" token is never merged.
5. The number of kept tokens equals `round(keep_ratio × N)` (± window rounding) for every image in a batch,
   and `random` keeps the same number as `moran`.
6. The refresh hook fires exactly at the configured blocks. Blocks 0–7 process all tokens.
7. The folded model gives the same output as unfolded within 1e-3.
8. On a synthetic image (one uniform half, one half with a checkerboard), most merges fall in the uniform half.
9. SA-crop loader: every label value is in {0, 1, 2, 3, 4} after the remap, on train, val and test. The model
   output has 5 channels, and the confusion matrix is 5×5.

Run `pytest -q tests/test_sata_merge.py`. All must pass before Phase 4. Commit.

---

## 4. Diagnostics (no training)

Use the reused 24L + Exp 1B burn-scar checkpoint (10%, seed 42), and for SA-crop the 24L LoRA r8 checkpoint
with post-hoc merging:

1. **Score maps:** for 8 test tiles per dataset, save the image, ground truth, Moran's I map and the merge
   map at block 8 (which tokens or windows are merged), at keep ratio 0.44, as
   `figures/merge_maps_<dataset>.png`.
2. **Background check:** compare the Moran's I distribution on (a) large uniform background, (b) class
   boundaries and (c) uniform areas of the target class. Report whether uniform background near the image
   mean gets low scores, which would mean it is wrongly kept. If it does, also show the `geary` maps.
3. **Fraction of edge tokens merged:** the share of ground-truth boundary tokens that are merged, for `moran`
   vs `random`. A lower share for `moran` is expected.

---

## 5. Experiments (all on 24L)

### Stage 5a: choose mode and schedule (10% labels, seed 42, both datasets)

| Config | Mode | Merged blocks | Refresh at |
| --- | --- | --- | --- |
| A (Exp 1B default) | `token` | 8–23 | 8, 12, 16, 20 |
| B | `token` | 4–23 | 4, 8, 12, 16, 20 |
| C | `window` | 8–23 | 8, 12, 16, 20 |
| D | `window` | 4–23 | 4, 8, 12, 16, 20 |

- Keep ratio 0.44, adapter on, trained with merging on.
- On burn scars, config A at seed 42 already exists (Exp 1B); reuse it.
- **Pick one config for both datasets:** the fastest (bf16, larger batch size) whose val score is within
  1.0 pt of unmerged 24L LoRA r8 on **both** datasets. If none qualifies, pick the one with the highest mean
  val score and say so.

### Stage 5b: main runs (3 seeds)

| Run | Scorer | Adapter | Budgets | Datasets | Seeds |
| --- | --- | --- | --- | --- | --- |
| **SATA-Merge (main)** | `moran` | yes | 10%, 100% | both | 42, 123, 456 |
| Random control | `random` | yes | 10% | both | 42, 123, 456 |
| No-adapter ablation | `moran` | no | 10% | both | 42, 123, 456 |

- That is 24 runs, minus reused ones: if config A is chosen, the burn-scar main runs already exist.
- Run order: main 10% → random 10% → main 100% → no-adapter 10%.

### Stage 6: token-budget curve (evaluation only, no training)

On every Stage 5b `moran` checkpoint (both budgets) and its `random` twin:
- evaluate keep ratios {1.0, 0.75, 0.6, 0.44, 0.33, 0.25} at inference, with blocks and mode unchanged;
- record score, boundary IoU, GFLOPs and ms/img for each.

Also run the same sweep **post-hoc** on the plain 24L LoRA r8 checkpoints (no merge training), for `moran`
and `random`. This curve is what colleagues will compare against ALGM and others at equal token budgets on
the same 24L backbone.

---

## 6. Report: `results/exp1_sata/REPORT.md`

1. **KPI tables per dataset and budget:** 24L LoRA r8 (reference), 24L + SATA-Merge, + random control,
   no-adapter ablation. Columns: main score (mean ± std), secondary score, boundary IoU, per-class IoU
   (SA-crop) or IoU by size (burn), GFLOPs, ms/img (BS 1 and larger BS, bf16), img/s, tokens kept, merge
   overhead, peak memory, parameters.
2. **Paired differences** (per seed + mean, wins out of 3) for:
   - SATA-Merge vs 24L (cost of merging);
   - SATA-Merge vs random (value of the Moran's I rule);
   - adapter vs no adapter.

   Apply the decision rule and state each verdict in one line.
3. **Figures** (`results/exp1_sata/figures/`):
   - `iou_vs_latency_<dataset>_<budget>.png`: score vs ms/img, all models plus the Stage 6 curves (trained and
     post-hoc) for `moran` and `random`;
   - `iou_vs_gflops_<dataset>_<budget>.png`;
   - `per_class_iou_sacrop.png`;
   - `merge_maps_<dataset>.png` and the Moran's I background diagnostic.
4. **For colleagues:** where `kpis.csv` lives, its column definitions, how to run `eval_kpis.py` and
   `bench_kpis.py` on a new method, and the exact backbone, merge blocks and keep ratios to match in their
   runs.
5. **Surprises and problems:** reproduction mismatches, early stopping, timing noise, batch size 1 behaviour,
   and anything else that looked off.