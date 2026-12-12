# EAFM Codebase & Historical Early-Exit Technical Gap Analysis

> **Scope:** Read-only audit of the current EAFM codebase (`sata-topolora`, Exp 1B, 12L KD, UNet, EuroSAT CLS) and historical SCOPE early-exit artifacts on git branch `scope` (`git show scope:...`) to anchor Early Exit literature evaluation in exact repo metrics, latency profiles, and architectural constraints.  
> **Backbone:** `Prithvi-EO-2.0-300M` (`PrithviMAE` / `PrithviViT`: 24 blocks, `embed_dim=1024`, `num_heads=16`, `mlp_ratio=4.0`, `patch_size=(1, 16, 16)`, `in_chans=6`). At `512×512` segmentation (`1,024` spatial patches + `1` CLS = `1,025` tokens); at `224×224` EuroSAT classification (`196` spatial patches + `1` CLS = `197` tokens).

---

## 1. Exact Latency & GFLOP Breakdown: Prithvi 24L vs. Exp 1B vs. 12L Distilled

All GPU latency and `2 × MAC` forward GFLOPs below come from [results/sata_topolora/latency_benchmark.json](file:///home/s07akhan/EAFM/results/sata_topolora/latency_benchmark.json) (measured on `NVIDIA A40`, PyTorch `2.14.1+cu126`, `fp16_amp`, `FlopCounterMode`, `warmup=20`, `iters=100` for e2e and `warmup=10`, `iters=50` for hooked stages in [scripts/benchmark_latency.py](file:///home/s07akhan/EAFM/scripts/benchmark_latency.py)), paired with `10%` HLS Burn-Scar (`54` train / `264` val scenes, `seed=42`) accuracy from [results/sata_topolora/FULL_EXPERIMENT_REPORT.md](file:///home/s07akhan/EAFM/results/sata_topolora/FULL_EXPERIMENT_REPORT.md).

### 1.1 Analytical GFLOP Budget Across Prithvi 24L Blocks (`count_encoder_flops`)

From `count_encoder_flops` in [src/utils/flops.py](file:///home/s07akhan/EAFM/src/utils/flops.py#L11-L28) (`2*N*D*(3D) + 4*N^2*D + 2*N*D^2` for Attention; `4*N_mlp*D*(4D)` for MLP, `D=1024`):

| Regime | Tokens (`N` / `N_mlp`) | Per-Block Attn (GFLOPs) | Per-Block MLP (GFLOPs) | Per-Block Total (GFLOPs) | Blocks 0–7 (8L) | Blocks 8–23 (16L) | Total Analytical Encoder GFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Unmerged 24L (`Prithvi 24L`)** | `1,025 / 1,025` | `12.90` (`8.60` lin + `4.30` $QK^\top/AV$) | `17.20` | `30.10` | **240.79** (`33.3%`) | **481.57** (`66.7%`) | **722.36** (`100%`) |
| **Exp 1B (`Blocks 8–23` @ 4:1)** | `1,025` (0–7) / `449` (8–23) | `12.90` (0–7) / `4.59` (8–23) | `17.20` (0–7) / `7.53` (8–23) | `30.10` (0–7) / `12.13` (8–23) | **240.79** (`55.4%`) | **194.00** (`44.6%`) | **434.79** (`-39.8%`) |
| **12L Distilled (`Prithvi-12L`)** | `1,025 / 1,025` (12 blocks) | `12.90` | `17.20` | `30.10` | — (12 strided blocks) | — | **361.18** (`-50.0%`) |

> **FLOP Accounting Note:** `FlopCounterMode` (`uniform_fwd_gflops_2mac` in `latency_benchmark.json`) adds patch embedding (`3.22 GFLOPs`), FCN decoder (`~5–6 GFLOPs`), and any adapters/norms: **730.41 GFLOPs** (`Prithvi 24L LoRA Folded`), **736.86 GFLOPs** (`Prithvi LoRA r=8 Unmerged`), **444.83 GFLOPs** (`Exp 1B Folded`, `448.86` Unmerged SDPA), and **369.23 GFLOPs** (`Prithvi-12L Distilled`). On the `scope` branch, `measure_encoder_gflops` reports **732.03 GFLOPs** for plain `LoRA r=8` encoder forward (`619.08` linear + `103.28` attn bmm + `6.45` LoRA + `3.22` patch embed).

### 1.2 End-to-End Pareto Frontier & `vit_stage_breakdown` (NVIDIA A40, FP16 AMP)

In [scripts/benchmark_latency.py](file:///home/s07akhan/EAFM/scripts/benchmark_latency.py#L404-L413), `early_attn` / `early_mlp` time `blk.attn` and `blk.mlp` over **Blocks 0–7**, while `late_block_total`, `late_attn`, and `late_mlp` time **Blocks 8–23** (batch-total ms for `BS=1` and `BS=4`):

| Model (`latency_benchmark.json` key) | Params (Total / Train) | Uniform Fwd GFLOPs | `BS=1` Latency (ms/img) | `BS=4` Latency (ms/img, Thru.) | `10%` Burn IoU (`Mean IoU`) | Peak Train VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `prithvi_fcn_lora_r8` (Unmerged) | 309.39M / 5.51M | 736.86 | 26.183 | 21.320 (`46.9 img/s`) | **0.6727** (`0.8177`) | 6,029 MB |
| `prithvi_fcn_24l_lora_folded` | 306.25M / 5.51M | 730.41 | 12.566 | 11.726 (`85.3 img/s`) | **0.6727*** (`0.8178*`) | 6,029 MB |
| `prithvi_fcn_sata_topolora_refresh4_folded` (FFN-only) | 306.78M / 4.86M | 577.78 | 14.268 | 11.594 (`86.3 img/s`) | 0.6529* (`0.8088*`) | 4,970 MB |
| `prithvi_fcn_sata_attn_ffn_exp1b_noprop_folded` (Exp 1B NoProp) | 306.78M / 6.04M | **444.83** | **11.418** | **8.743** (`114.4 img/s`) | 0.6669 (`0.8169`) | **4,348 MB** |
| `prithvi_fcn_sata_attn_ffn_exp1b_folded` (Full Exp 1B) | 306.78M / 6.04M | **444.83** | 12.193 | **8.995** (`111.2 img/s`) | **0.6681** (`0.8171`) | **4,348 MB** |
| `prithvi_fcn_distill_12l` (`LoRA r=32 + LN` / `Full-FT` folded) | 155.09M (folded) / 8.70M | **369.23** | **6.536** | **6.038** (`165.6 img/s`) | **0.6475** (`0.8059`) | 4,734 MB |

*(`*` indicates folded-weight inference equivalent; `FULL_EXPERIMENT_REPORT.md` lists `12.72 / 11.82 ms` for 24L Folded and `6.54 / 6.11 ms` for 12L `LoRA r=32 + LN` from the corresponding table measurement, vs. `12.566 / 11.726 ms` and `6.536 / 6.038 ms` median in `latency_benchmark.json`.)*

**Itemized `vit_stage_breakdown` (batch-total `ms`; divide `BS=4` by 4 for per-image `ms`):**

| Stage / Component | `24L Folded` (`BS=1`) | `24L Folded` (`BS=4`) | `Exp 1B Folded` (`BS=1`) | `Exp 1B Folded` (`BS=4`) | `Exp 1B NoProp Folded` (`BS=4`) |
|---|---:|---:|---:|---:|---:|
| `patch_embed` | 0.324 | 1.010 | 0.337 | 1.031 | 1.025 |
| **`early_attn` (Blocks 0–7)** | 1.630 | 5.167 | 1.604 | 5.109 | 5.118 |
| **`early_mlp` (Blocks 0–7)** | 1.763 | 7.007 | 1.749 | 6.994 | 7.000 |
| **`late_attn` (Blocks 8–23)** | 3.263 | 10.316 | 3.162 | 5.632 (`-45.4%`) | 4.687 (`-54.6%`) |
| **`late_mlp` (Blocks 8–23)** | 3.527 | 14.008 | 2.368 | 6.106 (`-56.4%`) | 6.106 (`-56.4%`) |
| `late_norm_and_other_ms` | 1.192 | 4.963 | 1.799 | 2.166 | 2.167 |
| **`late_block_total` (Blocks 8–23)** | **7.982** | **29.287** | **7.329** | **13.904** (`-52.5%`) | **12.960** (`-55.7%`) |
| `morans_i` + `bipartite_merge` | 0 + 0 | 0 + 0 | 0.914 + 1.632 | 2.393 + 1.136 | 2.394 + 1.136 |
| `late_unmerge_residual` | 0.000 | 0.000 | 0.124 | 0.562 | 0.563 |
| `spatial_adapter` + `decoder` | 0 + 0.146 | 0 + 0.366 | 0.339 + 0.268 | 0.418 + 0.359 | 0.419 + 0.360 |
| `e2e_hooked` (batch ms) | **12.811** | **47.148** | **16.531** *(hooked)* | **36.143** *(hooked)* | **35.166** *(hooked)* |

**Key Takeaway for Early Exit:**
- On **24L Folded** (`BS=4`), `late_block_total` (Blocks 8–23) is `29.287 ms` (`62.1%` of `47.148 ms`), while `early_attn + early_mlp` (`12.174 ms` + ~2.48 ms early norm/residual ≈ `14.66 ms`) + `patch_embed` (`1.01 ms`) + `decoder` (`0.37 ms`) is `~16.0 ms` (`~4.0 ms/img`).
- **Exp 1B** already cuts `late_block_total` by `52.5–55.7%` (`29.287 → 12.960–13.904 ms`) at **0.6681 Burn IoU** (`-0.46 pp` vs. 24L).
- **12L Distilled** already sits at **6.04–6.11 ms/img** (`369.23 GFLOPs`, **0.6475 IoU**) with static uniform execution. Therefore, any Early Exit method on 24L Prithvi is **non-competitive unless** it either (i) preserves `≥ 0.665` Burn IoU while beating Exp 1B's `8.74–9.00 ms/img` real GPU latency, or (ii) exits early enough (e.g., average depth `≤ 8–10` or stacked on 12L) to beat `6.04 ms/img` at `> 0.6475` IoU.

---

## 2. Historical Post-Mortem: Why SCOPE Stage-3 Early Exit Failed (`scope` Branch)

Inspected from git branch `scope`: [src/models/scope.py](file:///home/s07akhan/EAFM/src/models/scope.py) (exported via `git show scope:...`), `results/scope_v2/REPORT.md`, `results/scope_v2/DIAGNOSIS.md`, `results/scope_v2/eval/exit.json`, and `results/scope_v2/eval/combo_strong.json` (all `10%` split, `seed=42`, `A100-80GB`, `BS=4`, `732.03` LoRA encoder GFLOPs).

### 2.1 Exact Stage-3 Early-Exit Implementation (`src/models/scope.py`)

1. **Linear Probes (`ConceptProbe`, lines 543–553):** `nn.Linear(1024, 2)` attached after Block 8 (`b_idx == 7`, `self.probe8`) and Block 16 (`b_idx == 15`, `self.probe16`). Probes take raw intermediate patch tokens `tokens[:, 1:, :]` (pre-`encoder.norm`).
2. **Training Regime (lines 955–988):** During `self.training`, **tokens never exit**—all `N_reduced` tokens execute all 24 blocks. Probes receive soft patch-averaged cross-entropy loss (`probe_loss_weight = 0.2`) against 16×16-pooled target fractions `p_targets`, plus frozen-teacher Hinton KL (`T=2, weight=1.0`) in Stage B (`REPORT.md`).
3. **Inference Gate & Batch-Coupled `exit_mask` (lines 990–1025):**
   - Computes `p_burn = softmax(probe_logits, dim=-1)[:, :, 1]`.
   - Confidence check: `(p_burn >= t) | (p_burn <= 1.0 - t)` using validation-calibrated symmetric thresholds `self.exit_thresh_per_probe` (`exit.json`: `t_8 = 0.96`, `t_16 = 0.925`; default `0.95 / 0.05` during training checkpoint selection).
   - Context protection (`exit_context_k = 16`): prevents the top-16 `p_burn` and top-16 `p_unburn` tokens per image (`~32` tokens) from exiting (`should_exit = confident & (~keep_context)`).
   - **Batch-coupled reduction (line 1010):** `exit_mask = should_exit.all(dim=0)` across `(B, N_active)`. A token exits **only if every image in the batch (`BS=4`) agrees** at that exact spatial/reduced index! Exited tokens are sliced out (`tokens[:, 1:, :][:, stay_mask, :]`).
4. **Reconstruction & Output Overwrite (lines 1029–1075):**
   - Exited states are passed through `self.encoder.norm(feat.unsqueeze(1))` and scattered back into `reconstructed_tokens` alongside Block-24 active tokens, then passed into `PrithviFCNDecoder`.
   - Under `exit_overwrite="probe"` (default), each exited token's `16×16` pixel block in `logits` is hard-overwritten with a **spatially constant** `1×1` logit: `logits[:, :, r*16:(r+1)*16, c*16:(c+1)*16] = p_logit.view(B, 2, 1, 1)`. Under `exit_overwrite="decoder"`, the FCN decoder prediction is kept.

### 2.2 Quantitative Failure Evidence (`scope_v2` Results)

| Run (setting: `keep / share / exit`) | Burn IoU | Decoder-Only IoU (exit off) | Probe-8 IoU | Probe-16 IoU | Overwrite=Decoder IoU | Exited-Patch Pixel Acc | Exit Rate | Enc GFLOPs (% LoRA) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lora` (`1.0 / 0.0 / off`) | **0.6792** | — | — | — | — | — | 0.0% | 732.0 (100.0%) |
| `share50` (`1.0 / 0.5 / off`) | 0.6574 | — | — | — | — | — | 0.0% | 434.8 (59.4%) |
| `exit` (`1.0 / 0.0 / on`) | **0.6618** | **0.6880** | **0.2942** | **0.5013** | **0.6365** | 98.50% | **66.0%** | 531.2 (72.6%) |
| `combo_mild` (`0.75 / 0.25 / on`) | 0.6097 | 0.6162 | 0.2849 | 0.4311 | 0.6105 | 98.32% | 21.6% | 448.9 (61.3%) |
| `combo_strong` (`0.5 / 0.5 / on`, own) | **0.5238** | 0.5385 | **0.3514** | **0.3865** | 0.5340 | 98.03% | **32.2%** | **249.8** (34.1%) |
| `combo_strong` (`1.0 / 0.5 / on`, go/no-go) | **0.6712** | 0.6741 | 0.2643 | 0.5197 | 0.6721 | 99.05% | **8.3%** | **416.7** (56.9%) |

*(Note: `scope_v1` `s4_full` additionally suffered a train/eval mismatch in Stage-2 Gumbel gating—stochastic ~63% keep at train vs deterministic top-k at eval causing `keep=1.0` `0.3346` < `keep=0.5` `0.5537`—which was fixed in `v2` via `topk_st` + `keep_ratio_train=fixed` in `DIAGNOSIS.md`, cleanly isolating Stage-3 exit failure in `v2`.)*

### 2.3 Root Causes of SCOPE Stage-3 Failure

1. **Severe Probe Capacity & Spatial Resolution Deficit:**
   - Standalone `nn.Linear(1024, 2)` probes lag the FCN decoder catastrophically: in `exit`, **Probe-8 achieves `0.2942` Burn IoU** and **Probe-16 achieves `0.5013`**, versus **`0.6880`** for Decoder-only (`-39.38 pp` and `-18.67 pp`).
   - Even when `exited_patch_pixel_acc = 98.50%`, the remaining `1.5%` error concentrates on rare burn-scar pixels/edges, and overwriting `16×16` blocks with a single `ConceptProbe` scalar destroys sub-patch boundary geometry that `PrithviFCNDecoder`'s `3×3` conv + bilinear upsampling normally resolves. Thus turning exit on in `exit` loses **`-2.62 pp` Burn IoU** (`0.6880 → 0.6618`).
2. **FCN Decoder Dependency on Block 24 & Train/Eval Depth Mismatch:**
   - Handing exited Block-8/16 features directly to the FCN decoder (`exit_overwrite="decoder"`) performs **even worse** (`0.6365` in `exit`, **`-5.15 pp`** below `0.6880`). Because tokens never exit during training, `PrithviFCNDecoder` and `encoder.norm` are strictly calibrated to Block-24 representations, not mid-network Block-8/16 features—and shallow features lack global cross-patch context unless a dedicated early-exit decoder/adapter bridges the representational gap.
3. **Batch-Coupled `exit_mask` (`BS > 1` Bottleneck):**
   - `should_exit.all(dim=0)` couples exit decisions across all images in a batch (`BS=4`). In `exit.json`, single-image calibration at `t_8=0.96` predicts `53.6%` of tokens are individually confident at Block 8 (`acc=98.12%`), yet `attn_tokens_per_block` drops only from `1025.0 → 897.6` (**`12.4%`** exited at Block 8) before dropping to `349.0` at Block 16 (`66.0%` cumulative exit). On `combo_strong` (`keep=1.0, share=0.5`), the exit rate collapses to **`8.3%`** (`416.7` vs. `434.8` GFLOPs for `share50` alone—contributing only `~18 GFLOPs` / `2.5%` FLOPs while risking validation-set overfitting of exit thresholds).
   - Moreover, `combo_strong` at its native setting (`keep=0.5, share=0.5, exit=32.2%`) scores only **`0.5238` Burn IoU** (`-15.54 pp` below `0.6792` LoRA, worse than `rand50` `0.5643` at `71.6%` FLOPs), proving that stacking heavy MLP pruning + token sharing + naive linear probes destroys spatial representations.
4. **No Real Wall-Clock Advantage & Calibration Leakage:**
   - SCOPE `v2` only reported encoder GFLOPs (not A40 `ms/img` latency); `scope.py` used Python loops over batch elements and `torch.where` indexing (`tokens[:, 1:, :][:, stay_mask, :]`), and calibrated `exit_thresh_per_probe` on the same 264-scene validation set (`REPORT.md` §3, §5).

---

## 3. Concrete Architectural Hooks & Constraints in Current EAFM Codebase

### 3.1 `src/models/sata_topolora.py` (`PrithviFCNSataTopoLoRASegmentor`)

- **Existing Hooks:**
  - `forward_features_persistent_sata` ([lines 266–371](file:///home/s07akhan/EAFM/src/models/sata_topolora.py#L266-L371)) executes **Blocks `0..7` unmerged (`1,025` tokens)**, then runs compressed **`449`-token** Attn+FFN spans of length `routing_refresh_every=4` (`[8..11]`, `[12..15]`, `[16..19]`, `[20..23]`).
  - At every span boundary (`i = 8, 12, 16, 20`), `unmerge_tokens(..., unmerge_mode="delta")` **already restores the full `(B, 1025, 1024)` spatial token sequence**, and `compute_morans_i` already partitions spatial tokens into homogeneous background (`Set A`, 768 tokens) vs. heterogeneous boundary (`Set B`, 256 tokens).
  - Span boundaries (`8, 12, 16, 20`) are therefore **zero-extra-unmerge hooks** for either (a) **sample-level early exit** (e.g., exiting easy scenes at Block 12 or 16 after `unmerge_tokens`) or (b) **token-level exit/bypass** (freezing `Set A` background tokens at Block 12/16 while continuing `Set B` boundary tokens, then rebuilding `build_sata_routing` on remaining active tokens).
  - `fold_lora_for_inference()` ([lines 781–807](file:///home/s07akhan/EAFM/src/models/sata_topolora.py#L781-L807)) fuses `attn.qkv`, `attn.proj`, `mlp.fc1`, `mlp.fc2` into plain `nn.Linear`, cutting unmerged PEFT overhead by `~2×`.
- **Constraints:**
  - Inside a persistent span (`j in range(i, span_end)`), `x_reduced` is compressed (`449` tokens) with `prop_mask = log(counts)` and `delta` unmerging (`x_span_in + gather(x_reduced - x_reduced_in)`). Token exiting *mid-span* would break `full_dst_idx` and `x_span_in` alignment.
  - `SpatialConvAdapter` ([lines 562–600](file:///home/s07akhan/EAFM/src/models/sata_topolora.py#L562-L600)) and `PrithviFCNDecoder` require a contiguous `(B, 1024, 32, 32)` grid; if token-level exit is used, exited tokens must **not** overwrite pixels via `16×16` linear scalars (as SCOPE did)—they must either be projected through a lightweight spatial/conv head or harmonized for the decoder (`SpatialConvAdapter` + `PrithviFCNDecoder`).
  - **Latency budget constraint:** `morans_i + bipartite_merge + unmerge + spatial_adapter` already adds `~4.5 ms` per BS=4 batch (`~1.13 ms/img`), and Blocks 0–7 alone take `~3.0 ms/img` (`BS=4`). Any dynamic exit gate + intermediate head must stay well below `1 ms/img` and avoid CPU-GPU syncs (`.item()`, Python loops over `torch.where`).

### 3.2 `src/models/prithvi_unet.py` (`PrithviUNetSegmentor` & `PrithviUNetDecoder`)

- **Existing Hooks:**
  - `PrithviUNetSegmentor.forward` ([lines 189–206](file:///home/s07akhan/EAFM/src/models/prithvi_unet.py#L189-L206)) **already taps multi-depth intermediate blocks**: `chosen_indices = [5, 11, 17, 23]` (Blocks **6, 12, 18, 24** in 1-indexing) from `self.encoder.forward_features(x)`.
  - `PrithviUNetDecoder` ([lines 45–116](file:///home/s07akhan/EAFM/src/models/prithvi_unet.py#L45-L116)) already has trained convolutional upsampling skip projections at those exact depths:
    - `skip1_proj`: Block 6 `(B, 1024, 32, 32) → (B, 128, 256, 256)`
    - `skip2_proj`: Block 12 `(B, 1024, 32, 32) → (B, 256, 128, 128)`
    - `skip3_proj`: Block 18 `(B, 1024, 32, 32) → (B, 512, 64, 64)`
    - `skip0_proj`: raw input `(B, 6, 512, 512) → (B, 64, 512, 512)`
    - Bottleneck: Block 24 `(B, 1024, 32, 32)` → `up1(1024+512→512) → up2(512+256→256) → up3(256+128→128) → up4(128+64→64) → outc(64→C)`.
- **Constraints:**
  - **Hard structural coupling to Block 24:** `PrithviUNetDecoder.forward` requires all 4 `[feat_block6, feat_block12, feat_block18, feat_block24]` tensors. Exiting early at Block 12 or 18 leaves `feat_block24` (and `feat_block18`) missing, requiring either branch-specific exit heads attached to `skip1/skip2/skip3` (`UNetUp` cascade from that resolution) or bottleneck substitution.
  - **Dense `3×3` conv mixing:** Unlike `PrithviFCNDecoder` (which only applies one `3×3` conv at `32×32` before bilinear upsampling), `PrithviUNetDecoder` applies `3×3` DoubleConvs at `64×64`, `128×128`, `256×256`, and `512×512`. Stale token features from token-level early exit will bleed into neighboring pixels across all 4 UNet stages.
  - **Infrastructure gaps:** `PrithviUNetSegmentor` currently does not integrate `sata_topolora.py` compression, `fold_lora_for_inference()`, or `apply_adaptation()` from `src/models/adaptation.py`, and has no `results/metrics/prithvi_unet*` baseline runs recorded in the repo.

### 3.3 `src/models/prithvi_cls.py` (`PrithviClassifier` — EuroSAT)

- **Existing Architecture & Hooks:**
  - `PrithviClassifier` ([lines 25–122](file:///home/s07akhan/EAFM/src/models/prithvi_cls.py#L25-L122)) instantiates `PrithviMAE` at `img_size=224` (`14×14 = 196` spatial tokens + `1` CLS = `197` tokens), bilinearly resizes EuroSAT `64×64×6` images to `224×224`, runs `self.encoder.forward_features(x)`, extracts **only `[feats[23]]`**, converts to `(B, 1024, 14, 14)` via `prepare_features_for_image_model` (which **discards the CLS token** via `x[:, 1:, :]` in [prithvi_mae.py](file:///home/s07akhan/EAFM/models/pretrained/prithvi/prithvi_mae.py#L477)), and applies `ClassificationHead` (`AdaptiveAvgPool2d(1) → Dropout(0.1) → Linear(1024, 10)` in [src/models/heads.py](file:///home/s07akhan/EAFM/src/models/heads.py#L15-L35)).
  - **Baseline EuroSAT metrics (`seed=42`, `LoRA r=8`, `results/metrics/eurosat_prithvi_lora_r8_seed_42_*.json`):** `95.54%` acc (`10%` split) / `99.20%` acc (`100%` split) at `60.47 GFLOPs` fwd (`59.85 GFLOPs` for `full_ft` / `linear_probe`).
- **Why EuroSAT is Uniquely Suited for Early Exit (and Where Constraints Lie):**
  - **Sample-level early exit:** No dense `32×32` spatial grid is required by the head. Attaching `ClassificationHead` (only `10,250` params) + `LayerNorm` at intermediate blocks (e.g., Blocks 6, 12, 18) incurs negligible parameter/FLOP overhead (`~0.01%` of `60.47 GFLOPs`) and is free from pixel-boundary degradation.
  - **Token-level early exit / halting:** Because `ClassificationHead` uses permutation-invariant global average pooling (`AdaptiveAvgPool2d(1)`), tokens halted at different blocks can simply be collected and averaged (`196` tokens total) without spatial boundary artifacts.
  - **Constraints:** (1) `60.47 GFLOPs` at `224×224` (`197` tokens) is already `~12×` smaller than `512×512` segmentation (`736.86 GFLOPs`), so at `BS > 1` any dynamic sample-level early exit must use batched sample compaction (`alive_idx`) without per-sample sync overhead, or focus on `BS=1` latency/energy; (2) `ClassificationModule` ([src/training/module.py](file:///home/s07akhan/EAFM/src/training/module.py#L186-L239)) currently expects a single `(B, C)` tensor from `forward()`, so multi-exit training requires an auxiliary-loss or multi-head hook; (3) CLS token is unused by `ClassificationHead`—either pool spatial tokens at intermediate blocks (matching Block 24) or explicitly add a CLS-based exit head.

### 3.4 `src/models/distill_models.py` & `src/training/module.py`

- **Static Depth Baseline (`PrithviDistilledSegmentor`):**
  - Initializes a `student_depth=12` `PrithviMAE` from evenly strided blocks `[0, 2, 4, ..., 22]` via `_select_teacher_block_indices` and `_remap_prithvi_depth_state_dict` ([lines 31–73](file:///home/s07akhan/EAFM/src/models/distill_models.py#L31-L73)), exposes `last_spatial_features` `(B, 1024, 32, 32)` for feature MSE KD, and feeds `PrithviFCNDecoder`.
  - With `LoRA r=32 + unfrozen LayerNorm` (`8.70M` trainable params), distilled from the fine-tuned `24L LoRA r=8` teacher (`distill_T=2.0`, `distill_weight=1.0`, `feat_distill=0.5`), it achieves **0.6475 Burn IoU** (`0.8059` Mean IoU) at **369.23 GFLOPs** and **6.04–6.11 ms/img (`BS=4`)**.
- **Hooks & Constraints for Early Exit:**
  - **Strict Compute-Accuracy Floor:** Any 24L early-exit model whose expected exit depth is `~12` blocks (`~365 GFLOPs`) must beat `0.6475` Burn IoU **and** overcome gate/probe/batch-compaction overhead to match `6.04–6.11 ms/img`. Conversely, early exit *inside* the `12L` student (e.g., exit at Block 6 of 12L for `~185 GFLOPs`) is a promising unexplored angle for ultra-easy scenes (`0%` burn scar).
  - **Teacher-Student & Self-Distillation Plumbing:** `SegmentationModule._distill_loss` ([src/training/module.py](file:///home/s07akhan/EAFM/src/training/module.py#L119-L144)) already runs a frozen 24L teacher (`teacher_forward` returns `t_logits` and `t_feats`), computing pixel-wise KL + `last_spatial_features` MSE. However, `teacher_forward` currently extracts only `[feats[-1]]` (Block 24), and `SegmentationModule._shared_step` calls `logits = self(imgs)` expecting one `(B, C, H, W)` tensor—so multi-exit supervision requires exposing intermediate logits/features (e.g., via a `last_exit_outputs` attribute or `get_aux_loss()` hook).
  - **Class Imbalance Trap for Sample-Level vs. Token-Level Exit:** In HLS Burn Scars, burn scars are a sparse minority class (which caused SCOPE's `exited_patch_pixel_acc = 98.5%` to still lose `-2.62 pp` IoU). For **token-level** early exit, background patches exit early while boundary/burn patches continue—preserving dense IoU only if the exit head doesn't drop rare small scars; for **sample-level** early exit, a whole scene can only exit early if *zero* burn scars (or unambiguous full-scene background/burn) exist, making false-negative exit gating critical.

---

## 4. Summary of Gaps for Literature Review Evaluation

| Dimension | Current EAFM State / Historical Lesson | Key Question for Early-Exit Literature |
|---|---|---|
| **Dense Spatial Decoding** | `PrithviFCNDecoder` (`32×32 → 512×512`) & `PrithviUNetDecoder` (4-depth skips) depend on Block-24 feature distributions; SCOPE `16×16` linear probe overwrites lose `-2.62 pp` IoU (`0.6880 → 0.6618`) and decoder reuse loses `-5.15 pp` (`0.6365`). | How do segmentation early-exit methods reconstruct/decode exited tokens without `16×16` blockiness or distribution mismatch with deep decoder heads? |
| **Batching (`BS > 1`)** | SCOPE's `should_exit.all(dim=0)` throttled Block-8 exit from `53.6%` (per-image) to `12.4%` (`BS=4`) and collapsed `combo_strong` go/no-go exit to `8.3%`. | Do ViT/Seg early-exit papers evaluate real `BS > 1` GPU latency (via compaction/padding/scatter) or only `BS=1` / theoretical MACs? |
| **Pareto Bar (`Exp 1B` & `12L KD`)** | Static `12L KD` = `6.04–6.11 ms/img` (`0.6475` IoU); `Exp 1B` token merging = `8.74–9.00 ms/img` (`0.6681` IoU). | Can early exit beat token merging (`Exp 1B`) or depth distillation (`12L KD`) in real GPU `ms/img`, or combine orthogonally (span-boundary exits / 12L exit / EuroSAT sample exit)? |
| **Granularity & Task Fit** | Burn-scar segmentation (`1,025` tokens, sparse foreground) failed with naive token exit (`SCOPE`); EuroSAT (`197` tokens, `ClassificationHead` GAP) has no dense grid constraint. | Should EAFM pursue **sample-level** exit on EuroSAT (`prithvi_cls.py`) and **token/span-level** (or **teacher/distillation-aligned**) exit on segmentation? |
