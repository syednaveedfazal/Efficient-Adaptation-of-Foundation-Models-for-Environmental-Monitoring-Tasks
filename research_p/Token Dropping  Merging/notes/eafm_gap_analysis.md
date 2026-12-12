# EAFM Technical Baseline & Gap Analysis for Token Dropping / Merging

> **Scope:** Strictly verified architecture facts, code-level mechanics, and benchmark metrics from the EAFM codebase (`sata-topolora` branch at `64f6b6d` plus read-only inspection of `scope`, `spaco`, `sata-merge`, and `topolora` branches).  
> **Primary Segmentation Benchmark:** HLS Burn Scars (`6` spectral bands, `512 × 512`, `2` classes: Background vs. Burn Scar), `10%` label budget (`data/splits/seed_42/split_010pct.json`: `54` train / `264` val scenes, `seed=42`).  
> **Hardware & Profiling Protocol:** `NVIDIA A40` (`48 GB`), `FP16 AMP` (`16-mixed`), CUDA event median latency (`20` warmup / `100` timed iters in `scripts/benchmark_latency.py` and `scripts/eval_posthoc_sata_lora.py`), uniform `2 × MAC` forward GFLOPs via `torch.utils.flop_counter.FlopCounterMode`.

---

## 1. Current SATA + TopoLoRA Mechanics, Compute, Latency & Accuracy

### 1.1 Exact Architecture & Kernel Mechanics (`src/models/sata_topolora.py`)

* **Backbone (`Prithvi-EO-2.0-300M`):** `PrithviMAE` instantiated at `img_size=512`, `num_frames=1`, `patch_size=(1, 16, 16)`, `in_chans=6`, `embed_dim=1024`, `depth=24`, `num_heads=16`, `mlp_ratio=4.0` (`models/pretrained/prithvi/prithvi_mae.py`). Patch embedding produces `32 × 32 = 1,024` spatial tokens + `1` CLS token = **`1,025` tokens**.
* **FFN-Only TopoLoRA (`PrithviFCNSataTopoLoRASegmentor`):**
  * Self-Attention (`attn.qkv`, `attn.proj`) is **100% frozen** across all 24 blocks.
  * LoRA (`r=8, lora_alpha=8, lora_dropout=0.0, bias="none"`) is injected strictly into `["mlp.fc1", "mlp.fc2"]` (**`1,966,080`** trainable params).
  * `fold_lora_for_inference()` merges FFN LoRA (`W' = W + (α/r)BA`) into plain `nn.Linear`. (`scripts/eval_posthoc_sata_lora.py:fold_all_prithvi_lora` folds all four projections `attn.qkv`, `attn.proj`, `mlp.fc1`, `mlp.fc2` for standard LoRA checkpoints.)
* **Early vs. Merged Blocks (`start_block=8`):**
  * **Blocks `0–7`:** Unmerged (`1,025` tokens in both Attention and FFN).
  * **Blocks `8–23` (16 blocks):** Wrapped in `SataMultiMergeBlock` (`keep_B=256`, `merge_ratio=4`). Self-Attention still executes unmerged on all **`1,025` tokens** via `self.block.attn(self.block.norm1(x))` using fused PyTorch `SDPA` (FlashAttention).
* **8-Neighbor Pre-LN Cosine Moran's I (`compute_morans_i`):**
  * Operates on **pre-LayerNorm** spatial tokens `x_spatial_pre = x[:, 1:, :].detach()` (prior to `block.norm2`) in active CUDA autocast precision (FP16).
  * L2-normalizes channels (`eps=1e-4` in FP16), reshapes to `(B, 1024, 32, 32)`, computes exact 8-neighbor Moore spatial lag via `F.avg_pool2d(u_grid, 3, stride=1, padding=1, divisor_override=1)` minus center multiplied by cached inverse neighbor counts `_get_nbr_inv` (`1/8` interior, `1/5` edge, `1/3` corner).
  * Accumulates channel dot-product `I_val = (u_grid * u_lag).sum(dim=1, dtype=torch.float32)` and z-scores per image across `N=1,024` tokens. Replacing v1's explicit `Ā` extraction and post-LN channel mean (`norm2.mean(dim=-1)`) lifted Scene 155 Block-8 burn-edge recall from **`20.7% → 49.1%`** and cut `late_attn` (`BS=4`) by **`-82.3%`** (`60.53 → 10.82 ms`).
* **Unified 1-Op Merge & Unmerge (`build_sata_routing` + `SataMultiMergeBlock.forward`):**
  * `argsort(s, descending=True)` places the top `N_A = 768` high-autocorrelation (homogeneous background) tokens into Set A and the bottom `keep_B = 256` (25% boundary/heterogeneous) tokens into Set B.
  * Set A is split by stride `4`: `idx_anchor = idx_A[:, 0::4]` (`192` anchors) and `idx_src = concat(idx_A[:, 1::4], 2::4, 3::4)` (`576` sources). Cosine similarity matching in `h_spatial` (`block.norm2(x)[:, 1:, :]`) assigns each source to its argmax anchor (`best_j`; `random_matching=True` uses `torch.randint(0, 192)`).
  * Unified `(B, 1025)` index map `full_dst_idx` + `full_inv_counts` (`1 / cluster_size`) merges `h = block.norm2(x)` with a single `scatter_add_` into `(B, 449, 1024)` (`1 CLS + 256 Set B + 192 merged Set A`, **`-56.2%` FFN tokens** in Blocks `8–23`), runs `block.mlp(h_reduced)`, and broadcasts back to `(B, 1025, 1024)` via a single coalesced `torch.gather` before `drop_path2(ls2(y_full))`.
* **Refresh Cadences (`routing_refresh_every` / `reuse_routing`):**
  * **Dynamic (`16×`):** `routing_refresh_every=None, reuse_routing=False` — recomputes `compute_morans_i` and `build_sata_routing` at every block `8..23`.
  * **Refresh-4 (`4×`):** `routing_refresh_every=4` — recomputes at Blocks `8, 12, 16, 20` and reuses `_routing_cache["plan"]` in between.
  * **Cached (`1×`):** `reuse_routing=True` — computes once at Block `8` and reuses across Blocks `9..23`. Cache is cleared before and after `encoder.forward_features(x)`.
* **Spatial Adapter & FCN Decoder:**
  * `SpatialConvAdapter` (`1×1 Conv(1024→256)+BN+GELU → 3×3 DWConv(256)+BN+GELU → 1×1 Conv(256→1024)+BN`, `init_gamma=0.0`) refines the unmerged `(B, 1024, 32, 32)` map.
  * `PrithviFCNDecoder` (`src/models/prithvi_fcn.py:25-45`) runs `Conv2d(1024→256, 3×3) + BN + ReLU + Dropout2d(0.1) + Conv2d(256→2, 1×1)` followed by **direct `16×` bilinear `F.interpolate(..., size=(512, 512), align_corners=True)`** (note: `sata_topolora.py:410` docstring inaccurately mentions `ConvTranspose2d`).
  * **Exact module parameter counts** (verified via PyTorch): FFN LoRA `1,966,080` + `SpatialConvAdapter` `529,665` + `PrithviFCNDecoder` `2,360,322` = **`4,856,067` trainable (`1.5729%` of `308,742,403` unmerged / `306,776,323` folded)**. *(Note: `REPORT.md` lists `529,409` / `2,360,578`, which have the identical sum `2,889,987`.)*

### 1.2 Verified Benchmark Matrix (`10%` HLS Burn Scars, `seed=42`, `NVIDIA A40`)

Sources: `results/sata_topolora/latency_benchmark.json`, `results/sata_topolora/posthoc_sata_lora_eval.json`, `results/sata_topolora/FULL_EXPERIMENT_REPORT.md`, `results/metrics/*.json`.

| Model / Variant | Trainable / Total Params | Uniform 2×MAC Fwd GFLOPs (Enc Analytic) | Train GFLOPs (`flops.py`) | Peak Train VRAM (MB) | `BS=1` Latency (ms/img) | `BS=4` Latency (ms/img) | `BS=4` Thru. (img/s) | Burn IoU ↑ | Burn Dice ↑ | Mean IoU ↑ | Pixel Acc ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baselines** | | | | | | | | | | | |
| `ResNet-18 FCN (Scratch)` | 13.50M / 13.50M | 56.23 (—) | — | 742 | 2.76 | 2.00 | 499.0 | 0.6365 | 0.7566 | 0.7995 | 96.66% |
| `UNet (Scratch)` | 23.62M / 23.62M | 437.17 (—) | 657.15† | 4,116 | 16.67 | 15.54 | 64.3 | 0.5996 | 0.7150 | 0.7803 | 96.46% |
| `Prithvi 24L Full-FT` *(A100 train)* | 306.25M / 306.25M | 730.41 (722.36) | 941.48† | 9,339 | 12.72 | 11.82 | 84.6 | 0.6712 | 0.7891 | 0.8188 | 97.01% |
| `Prithvi LoRA r=8 (Unmerged)` | 5.51M / 309.39M | 736.86 (722.36) | 636.52† | 6,029 | 26.16 | 21.39 | 46.8 | 0.6727 | 0.7903 | 0.8177 | 96.68% |
| `Prithvi 24L LoRA (Folded Weights)` | 5.51M / 306.25M | 730.41 (722.36) | 636.52† | 6,029 | 12.72 | 11.82 | 84.6 | 0.6727* | 0.7903* | 0.8178* | 96.69%* |
| **Early / Ablation Runs** | | | | | | | | | | | |
| `SCOPE (gate50, 50% Hard Drop)` | 5.53M / 309.42M | 529.50† (523.90) | — | 14,915 | — | — | — | 0.5393 | 0.6746 | 0.7429 | 95.02% |
| `SATA-Merge (2:1, M=256, Blks 0–23)` | 5.51M / 309.39M | 624.88† (619.28) | 1,255.36 | 15,226 | — | — | — | 0.6333 | 0.7563 | 0.7964 | 96.36% |
| `TopoLoRA (r=8, FFN-Only, Unmerged)` | 4.86M / 308.74M | 727.96† (722.36) | 1,461.52 | 5,571 | — | — | — | 0.6465 | 0.7661 | 0.8048 | 96.69% |
| **4:1 SATA + TopoLoRA (Blocks 8–23)** | | | | | | | | | | | |
| `v1 Dynamic (Old Moran's I, No SDPA)` | 4.86M / 308.74M | 583.05 (567.74) | 1,152.28 | 11,281 | 33.25 | 28.12 | 35.6 | 0.6538 | 0.7706 | 0.8095 | 96.86% |
| `v2 Random Ctrl (True Rand, SDPA)` | 4.86M / 308.74M | 583.02 (567.74) | 1,152.28 | 5,240 | ~27.3 | ~18.1 | ~55.2 | 0.6461 | 0.7647 | 0.8052 | 96.78% |
| `Dynamic 16× (SDPA)` | 4.86M / 308.74M | 583.02 (567.74) | 1,152.28 | 5,248 | 27.31 | 18.10 | 55.2 | **0.6593** | **0.7764** | **0.8119** | 96.81% |
| `Dynamic 16× (Folded)` | 4.86M / 306.78M | 580.50 (567.74) | 1,152.28 | 5,248 | 24.69 | 14.04 | 71.2 | 0.6593* | 0.7764* | 0.8119* | 96.81%* |
| `Refresh-4 (SDPA, B8/12/16/20)` | 4.86M / 308.74M | 580.30 (567.74) | 1,152.28 | **4,970** | 20.40 | 15.65 | 63.9 | 0.6529 | 0.7703 | 0.8088 | **96.83%** |
| `Refresh-4 (Folded)` | 4.86M / 306.78M | 577.78 (567.74) | 1,152.28 | **4,970** | 14.24 | **11.61** | **86.1** | 0.6529* | 0.7703* | 0.8088* | 96.83%* |
| `Cached 1× (SDPA, Blk-8)` | 4.86M / 308.74M | 579.62 (567.74) | 1,152.28 | 4,971 | 19.44 | 14.99 | 66.7 | 0.6444 | 0.7641 | 0.8039 | 96.71% |
| `Cached 1× (Folded, Blk-8)` | 4.86M / 306.78M | 577.10 (567.74) | 1,152.28 | 4,971 | **13.29** | **10.97** | **91.1** | 0.6444* | 0.7641* | 0.8039* | 96.71%* |
| **Post-Hoc Folded LoRA (`epoch=37`, 0 Retrain)** | | | | | | | | | | | |
| `LoRA r=8 (Unmerged)` | 5.51M / 309.39M | — | 0 (inf) | — | 26.33 | 21.54 | 46.4 | 0.6727 | 0.7903 | 0.8178 | 96.69% |
| `24L LoRA (Folded Weights)` | 5.51M / 306.25M | — | 0 (inf) | — | 12.87 | 12.00 | 83.4 | 0.6727 | 0.7903 | 0.8178 | 96.69% |
| `Folded + Post-Hoc 2:1 SATA (Ref-4)` | 5.51M / 306.25M | — | 0 (inf) | — | 14.14 | 11.78 | 84.9 | **0.6650** | **0.7844** | **0.8133** | 96.58% |
| `Folded + Post-Hoc 4:1 SATA (16×)` | 5.51M / 306.25M | — | 0 (inf) | — | 19.40 | 13.68 | 73.1 | 0.6569 | 0.7785 | 0.8088 | 96.48% |
| `Folded + Post-Hoc 4:1 SATA (Ref-4)` | 5.51M / 306.25M | — | 0 (inf) | — | 12.81 | 11.24 | 89.0 | 0.6548 | 0.7769 | 0.8077 | 96.47% |
| `Folded + Post-Hoc 4:1 SATA (1×)` | 5.51M / 306.25M | — | 0 (inf) | — | **11.90** | **10.60** | **94.3** | 0.6514 | 0.7744 | 0.8057 | 96.43% |
| `Folded + Post-Hoc 4:1 Random (16×)` | 5.51M / 306.25M | — | 0 (inf) | — | 13.30 | 10.69 | 93.5 | **0.5578** | 0.6836 | 0.7558 | 95.79% |
| **Knowledge Distillation (`24L → 12L` / CNN)** | | | | | | | | | | | |
| `ResNet-18 FCN (KD from LoRA r=8)` | 13.76M / 13.76M | 56.23 (—) | — | 2,471 | 2.76 | 2.00 | 499.0 | 0.5990 | 0.7220 | 0.7794 | 96.36% |
| `Prithvi-12L Base-KD (LoRA r=8)` | 3.93M / 156.66M | 369.23* (361.18) | 739.16 | **4,537** | 6.61* | 6.11* | 163.7* | 0.6144 | 0.7386 | 0.7879 | 96.51% |
| `Prithvi-12L Base-KD (LoRA r=32 + LN)` | 8.70M / 161.38M | 369.23* (361.18) | 739.16 | 4,649 | 6.61* | 6.11* | 163.7* | 0.6256 | 0.7487 | 0.7943 | 96.69% |
| `Prithvi-12L Distilled (Full-FT)` | 155.09M / 155.09M | 369.23 (361.18) | 1,100.34 | 6,279 | 6.61 | 6.11 | 163.7 | 0.6474 | 0.7702 | 0.8055 | 96.74% |
| `Prithvi-12L Distilled (LoRA r=32 + LN)` | 8.70M / 161.38M | 369.23* (361.18) | 739.16 | 4,734 | 6.61* | 6.11* | 163.7* | **0.6475** | 0.7698 | **0.8059** | **96.83%** |

*Notes:*  
1. `†` denotes legacy `flops.py` / `fvcore` MAC-based or analytical values rather than `FlopCounterMode` `2×MAC`. In `12L` LoRA KD runs, `flops.py` reports `366.78 / 739.16` (omitting `LoRA r=32` rank FLOPs and the `+728` GFLOPs/step frozen 24L teacher pass).  
2. `Post-Hoc 4:1 Random (16×)` collapses `-11.50 pp` Burn IoU (`0.6727 → 0.5578`, Burn Recall `84.41% → 67.43%`), whereas `Post-Hoc 4:1 SATA (16×)` preserves **`84.42%` Burn Recall (`0.6569` IoU, `+9.92 pp` vs. random)**.  
3. `Post-Hoc 4:1 Refresh-4` (`0.6548` IoU, `11.24 ms/img`) outperforms retrained `SATA + TopoLoRA Refresh-4` (`0.6529` IoU, `11.61 ms/img`) because the post-hoc model retains full Attn+FFN LoRA adaptation (`TopoLoRA` alone loses `-2.62 pp` from freezing Attention: `0.6727 → 0.6465`).

---

## 2. Why FFN-Only SATA Hits an Amdahl Ceiling & Why SCOPE Failed

### 2.1 Itemized CUDA Breakdown & Amdahl Ceiling (`latency_benchmark.json`)

From `vit_stage_breakdown` on `Prithvi 24L LoRA (Folded Weights)` (`NVIDIA A40`, `FP16 AMP`, hooked ms per batch):

| Component | `BS=1` ms (% of `e2e_hooked`) | `BS=4` ms (% of `e2e_hooked`) | Touched by FFN-only SATA? |
|---|---:|---:|---|
| `patch_embed` | 0.330 (2.6%) | 1.023 (2.2%) | No |
| `early_attn` (Blocks `0–7`) | 1.643 (12.7%) | 5.214 (11.0%) | No |
| `early_mlp` (Blocks `0–7`) | 1.775 (13.8%) | 7.059 (14.9%) | No |
| `late_attn` (Blocks `8–23`) | 3.290 (25.5%) | 10.421 (21.9%) | No |
| **`late_mlp` (Blocks `8–23`)** | **3.551 (27.5%)** | **14.124 (29.7%)** | **Yes (`-56.8%` to `-57.5%`)** |
| `late_norm_and_other_ms` | 1.191 (9.2%) | 4.960 (10.4%) | No (adds routing/unmerge) |
| `decoder` (`PrithviFCNDecoder`) | 0.148 (1.1%) | 0.369 (0.8%) | No |
| **Total `e2e_hooked`** | **12.894 ms (100%)** | **47.484 ms (100%)** | **Untouched floor: `72.5%` (`BS=1`) / `70.3%` (`BS=4`)** |

* **Analytical FLOP bottleneck:** Full 24L encoder = **`722.36` GFLOPs** (`309.64` Attn + `412.72` MLP). FFN-only merging in Blocks `8–23` (`449` tokens) saves `154.62` GFLOPs (`-21.4%` → `567.74` GFLOPs), leaving `309.64` Attn + `137.57` early MLP = **`447.21` GFLOPs (`61.9%`)** untouched.
* **Wall-clock ceiling:** Cutting `late_mlp` by `57%` yields a theoretical Amdahl limit of **`15.7%` (`1.186×`) at `BS=1`** and **`17.0%` (`1.204×`) at `BS=4`** before overhead.
* **Observed wrapper/routing overheads:**
  1. `morans_i + bipartite_merge` at `BS=4`: `13.81 ms` (`16×`) → `3.49 ms` (`4×`) → `0.87 ms` (`1×`). At `BS=1`, `build_sata_routing` alone takes `6.65 ms` (`16×`), `1.36 ms` (`4×`), `0.15 ms` (`1×`).
  2. `late_unmerge_residual` (`scatter_add_` + `gather` + residual): `0.40–0.42 ms` (`BS=1`) / `1.79–1.80 ms` (`BS=4`), plus `spatial_adapter`: `0.30–0.31 ms` / `0.41–0.42 ms`.
  3. **Wrapper `late_attn` regression:** Calling `self.block.attn(self.block.norm1(x))` inside `SataMultiMergeBlock` adds `~1.05–1.13 ms` at `BS=1` (`3.290 → 4.338–4.421 ms`) and `~0.52–0.76 ms` at `BS=4` (`10.421 → 10.944–11.179 ms`), further compressing realized speedup over Folded 24L to **`6.3%–11.6%` (post-hoc)** and **`1.8%–7.2%` (retrained)** at `BS=4`.

### 2.2 Why SCOPE (Hard Token Pruning) Failed (`scope` Branch: `scope.py`, `scope_v2/REPORT.md`, `scope_v2/DIAGNOSIS.md`)

1. **Hard MLP dropping creates stale residual features (`gate50`):** Dropping 50% of tokens from the MLP leaves half of the spatial grid un-updated in the residual stream. On `10%` HLS Burn Scars, `SCOPE (gate50)` collapses to **`0.5393` Burn IoU** (`-13.34 pp` vs v1 LoRA `0.6727`, `-13.99 pp` vs v2 retrained LoRA `0.6792`), performing **worse than `rand50` random dropping (`0.5643` IoU)** at identical `523.9` encoder GFLOPs. Even with learned spectral priors (`gate50_prior`), it reaches only `0.5750` IoU. Its efficiency slope is **`0.00493` IoU lost per `%` FLOPs saved** — **`9.1×` worse** than lossless token sharing (`share50`: `0.00054`).
2. **v1 Stochastic Gumbel Gate Train/Eval Mismatch:** In SCOPE v1 (`s4_full`), `gumbel_sigmoid` with uniform random `r_target ~ U(0.3, 1.0)` kept a stochastic `~63%` of tokens per block during training (acting as unrescaled token-level stochastic depth) while eval used deterministic top-k, causing `keep=1.0` (`0.3346` IoU) to score worse than `keep=0.5` (`0.5537` IoU). Fixing this in `scope_v2` via `gate_train_mode: topk_st` + warm-start + frozen-teacher KD restored monotonicity (`combo_strong`: `keep=1.0` `0.6862` > `0.75` `0.6365` > `0.5` `0.5650`), yet **hard `gate50` still failed (`0.5393`)**.
3. **Early-Exit (`Stage 3`) Batch Coupling & Weak Probes:** `exit_mask = should_exit.all(dim=0)` exits a token only if *all* batch elements are confident; linear concept probes underperform the decoder (`Probe-8 = 0.2942`, `Probe-16 = 0.5013` vs `0.6880` decoder-only in `exit`); and `combo_strong (keep=0.5, share=0.5, exit=32%)` drops to `0.5238` IoU.
4. **Compute/VRAM Overhead:** `CovarianceTokenSharing` runs Python `for b in range(B)` / `for group_id` loops + `torch.linalg.eigh` on `(B, 256, 4, 6, 6)` covariances; `topk_st` still runs the full MLP on all `1,025` tokens in training alongside a teacher pass (`14,915 MB` VRAM in v1; `7,731 MB` in v2 `gate50` vs `6,029 MB` LoRA).
5. **Crucial Positive Signal from `scope_v2`:** Lossless 2×2 spatial token sharing without hard MLP dropping (`share25`: **`0.6742` IoU @ `579.8` GFLOPs** `79.2%`; `share50`: **`0.6574` IoU @ `434.8` GFLOPs** `59.4%`; `combo_strong` @ `keep=1.0, share=0.5, exit=8%`: **`0.6712` IoU @ `416.7` GFLOPs** `56.9%`) succeeded *because* shared tokens pass through **both Attention and FFN** and unshare back to every spatial cell. *(Note: `spaco` branch's `SpaCo-LoRA` covariance-projected LoRA also failed its pilot gate in `590a9a4` and performs no token reduction.)*

---

## 3. Concrete Engineering Hooks in EAFM

### 3.1 (a) Attention + FFN Token Merging

* **Where to hook (`SataMultiMergeBlock` & `timm` `Attention`):**
  * Currently `SataMultiMergeBlock.forward()` (`src/models/sata_topolora.py:309-356`) computes `attn` on `1,025` tokens and merges only `h = block.norm2(x)`.
  * Merging `norm1(x)` *before* `self.block.attn` to `449` tokens (`keep_B=256`, `4:1` Set A) cuts per-block Attention FLOPs from **`12.90 → 4.59 GFLOPs` (`-64.4%`)**, with `QK^T/AV` dropping quadratically **`(449/1025)^2 = 19.2%` (`4.30 → 0.83 GFLOPs/blk`)**. Across Blocks `8–23`, total encoder compute drops from **`567.74` (FFN-only) → `434.79 GFLOPs` (`-39.8%` vs 24L `722.36`)**.
  * At `BS=4`, `late_attn + late_mlp` accounts for `24.55 ms` (`51.7%` of `47.48 ms`), raising the theoretical Amdahl reduction from **`17.0%` → `~29.5%`** (and higher if routing stays merged across blocks).
* **Proportional Attention via `timm.models.vision_transformer.Attention`:**
  * Verified `Attention.forward` checks `if self.fused_attn:` and forwards `attn_mask` directly to `F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, ...)`.
  * To implement ToMe-style proportional attention (`softmax(QK^T/√d + log s_j)`), pass a `(B, 1, 1, N_reduced)` float bias `log(cluster_counts)` (from `build_sata_routing`'s `counts`) into `self.block.attn(h1_reduced, attn_mask=log_counts_bias)`. *(Caution: test whether PyTorch 2.14 SDPA on A40 falls back from FlashAttention to MemEfficient/Math when non-None float `attn_mask` is supplied, and compare against un-biased Attn+FFN merging + Refresh-4.)*
* **Multi-block Persistent Merging vs. Per-block Unmerge:**
  * Instead of `scatter_add_` + `gather` inside every block (`16 × 1.79 ms` overhead at `BS=4`), `PrithviViT.forward_features()` (`prithvi_mae.py:464-471`) or a custom `forward_features` wrapper in `PrithviFCNSataTopoLoRASegmentor` can keep the sequence at `449` tokens across blocks `[8..11]`, `[12..15]`, `[16..19]`, `[20..23]` and only unmerge/re-route at refresh boundaries (or once before `prepare_features_for_image_model`), amortizing both routing and scatter/gather costs.
  * Also remove `TopoLoRA`'s hard freeze of `attn.qkv` / `attn.proj` (use full Attn+FFN LoRA + `fold_all_prithvi_lora`), since freezing attention alone costs `-2.62 pp` Burn IoU (`0.6727 → 0.6465`).

### 3.2 (b) Decoder-Side Unmerging & Multi-Scale Skip Reconstruction (`PrithviUNetDecoder` vs. `PrithviFCNDecoder`)

* **Architectural comparison verified in `src/models/prithvi_fcn.py` & `src/models/prithvi_unet.py`:**
  * `PrithviFCNDecoder` (`2,360,322` params, `0.369 ms` at `BS=4`) reads only `feats[23]` at `32×32`, runs two convolutions, and performs a single `16×` bilinear interpolation (`32×32 → 512×512`). Any block-average smoothing in Set A at `32×32` is upscaled `16×` unless repaired by `SpatialConvAdapter`.
  * `PrithviUNetDecoder` (`20,800,642` params, **`8.8×` larger**) consumes `feats[5], feats[11], feats[17], feats[23]` (Blocks `6, 12, 18, 24`) via `skip1_proj` (`8×` to `256×256`), `skip2_proj` (`4×` to `128×128`), `skip3_proj` (`2×` to `64×64`), plus **`skip0_proj` directly on the full-res `(B, 6, 512, 512)` input** (`64 ch` at `512×512`).
* **Concrete Hooks:**
  1. **Natural Unmerge Alignment:** Block `6` (`feats[5]`) lies *inside* unmerged Blocks `0–7`, so `skip1` is automatically full-resolution (`1,024` patches) with zero unmerging artifacts. Blocks `12, 18, 24` (`feats[11], feats[17], feats[23]`) sit in the merged stage; if using persistent multi-block merging, hook unmerging (`torch.gather` from `full_dst_idx`) at indices `11, 17, 23` (aligned with `Refresh-4` / `Refresh-6` boundaries).
  2. **High-Res Spatial Regeneration:** `skip0_proj` (`512×512`) and `skip1_proj` (`feats[5]`) already provide high-frequency boundary guidance that `PrithviFCNDecoder` lacks. For FCN-style low-latency deployment (`<1 ms` decoder), `SpatialConvAdapter` can be conditioned on downsampled `512×512` stem/spectral-edge features or `feats[5]` (Block 6) residual skip without paying `PrithviUNetDecoder`'s `20.80M`-param cost.
  3. **Codebase gaps:** `PrithviUNetSegmentor` (`src/models/prithvi_unet.py`) currently has no SATA wrapping, no `fold_lora_for_inference()`, and **no baseline metrics or A40 decoder latency recorded** in `results/metrics/` or `latency_benchmark.json` — benchmarking `PrithviUNetSegmentor` is a prerequisite before adopting UNet skips.

### 3.3 (c) Distillation + Merging (`12L Distilled LoRA r=32 + LN` + SATA)

* **Current `PrithviDistilledSegmentor` (`src/models/distill_models.py:152-227`):**
  * Initializes a `12`-block `PrithviViT` from evenly strided teacher blocks `[0, 2, 4, ..., 22]`.
  * `12L Distilled (LoRA r=32 + LN)` (`unfreeze_norm=True`, `adaptation="lora"`, `lora_rank=32`, `lora_alpha=32`, trained with `KL` weight `1.0`, `T=2.0` + `feat_mse` weight `0.5` from `24L LoRA r=8` teacher) matches `12L Full-FT` (**`0.6475` vs `0.6474` Burn IoU**, `96.83%` Pixel Acc) at **`4,734 MB` VRAM** (`-24.6%`), **`8.70M` trainable params** (`-94.4%`), and **`6.11 ms/img` (`BS=4`) / `6.61 ms/img` (`BS=1`)** folded (`163.7 img/s`, **`1.93×` faster than Folded 24L**).
* **Concrete Hooks to Combine 12L KD + SATA Merging:**
  1. **Add SATA + Folding + `SpatialConvAdapter` to `PrithviDistilledSegmentor`:** Currently `PrithviDistilledSegmentor.get_token_counts()` hardcodes `[1025] * 12` and has neither `SataMultiMergeBlock` wrapping nor `fold_lora_for_inference()`.
  2. **Orthogonal Speedup Target (`217.40 GFLOPs`):** Wrapping `12L` Blocks `4–11` (proportional to 24L `8–23`) with **Attn+FFN 4:1 SATA** (`keep_B=256` -> `449` tokens) drops encoder FLOPs from **`361.18 → 217.40 GFLOPs`** (**`-39.8%` vs 12L**, **`-69.9%` vs 24L `722.36`**; FFN-only SATA drops 12L to `283.87 GFLOPs`).
  3. **Distillation-Aware Merging:** Because `SegmentationModule._distill_loss` (`src/training/module.py:119-145`) supervises both `(B, 2, 512, 512)` logits (`KL`) and `model.last_spatial_features` (`(B, 1024, 32, 32)` `MSE` against the unmerged 24L teacher), `feat_distill` directly trains the student's merged blocks + `SpatialConvAdapter` to reconstruct unmerged teacher representations (`last_spatial_features` is already exposed on `PrithviDistilledSegmentor` and should be exposed on `PrithviFCNSataTopoLoRASegmentor`).
  4. **FLOP Accounting Fix:** `src/utils/flops.py:get_model_training_gflops` ignores LoRA rank FLOPs when `get_token_counts()` is present and ignores the `+728` GFLOPs/step frozen teacher pass during KD training.

### 3.4 (d) Evaluating on EuroSAT, Multi-Class, and Smooth vs. Fragmented EO Tasks

* **What exists in EAFM (`src/datasets/eurosat.py`, `src/models/prithvi_cls.py`, `src/training/module.py`):**
  * `EuroSATDataModule`: `27,000` Sentinel-2 `64×64` patches mapped to the 6 HLS bands (`EUROSAT_TO_HLS = [1, 2, 3, 7, 11, 12]`), `10` land-cover classes.
  * `PrithviClassifier`: resizes `64×64 → 224×224` (`14×14 = 196` spatial tokens + CLS = `197` tokens), uses `ClassificationHead` (`AdaptiveAvgPool2d(1) + Dropout(0.1) + Linear(1024, 10)` on `prepare_features_for_image_model`, ignoring CLS).
  * Verified EuroSAT results (`seed=42`): `eurosat_prithvi_lora_r8` already reaches `84.48%` (`1%`), `95.54%` (`10%`), `97.94%` (`25%`), and `99.20%` (`100%`) accuracy (`59.85–60.47` legacy fwd GFLOPs).
* **Verified Code Bugs & Research Gaps to Fix Before Benchmarking:**
  1. **Broken Epoch-Level `macro_f1` on EuroSAT:** `data/splits/eurosat/val_scenes.json` (`5,400` tiles) is sorted alphabetically by class (`AnnualCrop/...` → `SeaLake/...`), `EuroSATDataModule.val_dataloader()` uses `shuffle=False`, and `ClassificationModule._shared_step()` computes `classification_metrics()` *per batch* (`batch_size=32`) and averages over batches. Every EuroSAT JSON in `results/metrics/` therefore records **`macro_f1 ≈ 0.095–0.104`** even at **`99.20%` accuracy**! Fix by accumulating logits/targets across the validation epoch in `ClassificationModule` (`on_validation_epoch_end`).
  2. **Hardcoded `32×32` / `keep_B=256` Assumptions in `sata_topolora.py`:** `SataMultiMergeBlock` checks `if self.keep_B >= x.shape[1] - 1: return self.block(x)`, which **silently disables SATA** on `PrithviClassifier` (`N_spatial = 196 < 256`), and `get_token_counts()` hardcodes `N_spatial = 1024` and `[1025]`. Parameterize `keep_B` as a spatial fraction (e.g., `keep_ratio_B=0.25` → `49` tokens on `14×14`, `256` on `32×32`) and pass `N_spatial` dynamically.
  3. **Missing Multi-Class Dense Segmentation & Smooth-vs-Fragmented Stratification:** EAFM's `DATASET_REGISTRY` (`src/datasets/registry.py`) contains only `burn_scar` (binary, fragmented boundaries, 10–15% positive class) and `eurosat` (global classification, already ~96–99% saturated). There is **no multi-class dense segmentation dataset** (with smooth homogeneous classes like water/forest/crops alongside thin fragmented classes like roads/buildings) and **no boundary-specific metric** (`BF1` / trimap IoU) or scene-complexity stratification (e.g., grouping HLS Burn Scar validation scenes by ground-truth edge density / patch Moran's I) in `src/evaluation/metrics.py`. Adding both is essential to rigorously compare adaptive token merging across smooth vs. fragmented EO regimes.
