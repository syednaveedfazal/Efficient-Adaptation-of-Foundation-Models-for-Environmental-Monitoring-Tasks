# Experiment Summary: Persistent Attn+FFN `SATA + TopoLoRA` with `Refresh-4`, Delta-Residual Unmerging, Unfrozen Attention LoRA & `MLERP`

> **Model Identifier:** `prithvi_fcn_sata_attn_ffn_mlerp` (Exp 1B Step 2 / `NoProp`)  
> **Config:** [configs/sata_topolora/sata_attn_ffn_mlerp_ref4.yaml](file:///home/s07akhan/EAFM/configs/sata_topolora/sata_attn_ffn_mlerp_ref4.yaml)  
> **Task & Split:** Wildfire Burn-Scar Semantic Segmentation (`HLS Burn Scars`, 6 spectral bands, `512 × 512`, `2` classes), `10%` label budget ([split_010pct.json](file:///home/s07akhan/EAFM/data/splits/seed_42/split_010pct.json): `54` train / `264` val scenes, `seed=42`)  
> **Hardware:** `NVIDIA A40` (`48 GB`), `FP16 AMP` (`16-mixed`), uniform `2×MAC` GFLOPs (`FlopCounterMode`)

---

## 1. Executive Summary

This experiment introduces a unified token-merging and parameter-efficient fine-tuning configuration on `Prithvi-EO-2.0-300M` (`24`-layer ViT-Large) that resolves the speed and accuracy bottlenecks of prior FFN-only `SATA + TopoLoRA`:

* **Burn-Scar IoU:** **`0.6669`** (`0.666862`) — **`+1.40 pp`** over FFN-only `4:1 SATA + TopoLoRA Refresh-4` (`0.6529`) and within **`-0.58 pp`** of the unmerged `24L LoRA r=8` baseline (`0.6727`).
* **Mean IoU:** **`0.8169`** (`0.816864`; Background IoU **`0.9669`**; Burn Dice **`0.7838`**; Burn Precision **`81.67%`**; Burn Recall **`78.55%`**).
* **Pixel Accuracy:** **`97.02%`** (`0.970210`) — **highest overall pixel accuracy recorded across all `10%`-split models** (beating `Prithvi 24L Full-FT`'s `97.01%` and `Prithvi 24L LoRA`'s `96.68–96.69%`).
* **Compute Efficiency:** **`444.83` uniform forward GFLOPs** (`434.79` analytical encoder GFLOPs) — **`-39.1%` vs. `Prithvi 24L LoRA (Folded)` (`730.41`)** and **`-23.0%` vs. FFN-only `Refresh-4` (`577.78`)**.
* **Folded Inference Speed (`NVIDIA A40`, `FP16 AMP`):** **`8.743 ms/img` (`BS=4`, `114.38 img/s`)** and **`11.418 ms/img` (`BS=1`, `87.58 img/s`)** — **`25.4%` (`1.34×`) faster** than `Folded 24L LoRA` (`11.726 ms/img` `BS=4`) and **`2.44×` faster** than unmerged `Prithvi LoRA r=8` (`21.320 ms/img`).
* **Lowest Training Memory Overhead (24L ViT):** **`4,348.14 MB`** peak GPU memory allocated (`-27.9%` vs. `24L LoRA`'s `6,029 MB`), converging in **`541.69 s` (`~9.0 min`)**.

---

## 2. Background & Problem Motivation (Why Previous Variants Needed Fixing)

Three independent bottlenecks held back earlier `SATA + TopoLoRA` (`prithvi_fcn_sata_topolora_refresh4`):

1. **FFN-Only Amdahl Ceiling (`~12%` max speedup):** FFN-only merging left Blocks `0–7` and all `24` Self-Attention layers running at `1,025` tokens (`70.3%` of `BS=4` folded runtime untouched), while executing `16×` per-block `scatter_add_` / `torch.gather` unmerges (`1.791 ms` `BS=4`) plus `SataMultiMergeBlock` wrapper dispatch overhead on `late_attn` (`11.131 ms` vs. `10.316 ms` in unmerged `24L Folded`).
2. **Frozen Attention LoRA Penalty (`-2.62 pp` Burn IoU):** `TopoLoRA` originally froze `attn.qkv` and `attn.proj` 100%, adapting only `mlp.fc1` and `mlp.fc2`—which alone cost `-2.62 pp` Burn IoU even without token merging (`0.6727 → 0.6465`).
3. **Norm Shrinkage & Spatial Feature Collapse Under Plain Mean Merging:** Standard arithmetic averaging across `K` aligned tokens shrinks cluster L2 norms ($\|\frac{1}{K}\sum x_k\| \le \max_k \|x_k\|$, `ToFu` WACV 2024), creating a norm distribution mismatch between merged `Set A` tokens and unmerged `Set B` tokens inside residual additions and LayerNorm. Furthermore, overwriting `Set A` tokens by direct broadcast at span exit makes neighboring merged tokens identical vectors, blinding subsequent Moran's $I$ boundary scoring.

---

## 3. Complete Architecture & Mathematical Formulation

Implemented in [src/models/sata_topolora.py](file:///home/s07akhan/EAFM/src/models/sata_topolora.py) via `PrithviFCNSataTopoLoRASegmentor` and `forward_features_persistent_sata`:

### 3.1 Backbone & Token Layout
* **Backbone:** `Prithvi-EO-2.0-300M` (`PrithviMAE` encoder: `img_size=512`, `num_frames=1`, `patch_size=(1, 16, 16)`, `in_chans=6`, `embed_dim=1024`, `depth=24`, `num_heads=16`, `mlp_ratio=4.0`).
* **Initial Token Sequence:** `32 × 32 = 1,024` spatial patch tokens + `1` `[CLS]` token = **`1,025` tokens**.

### 3.2 Early Unmerged Stage (`Blocks 0–7`)
* `Blocks 0..7` run **unwrapped and unmerged** at full `(B, 1025, 1024)` resolution using fused PyTorch `SDPA` (FlashAttention).
* Aligns with `ToFu`'s functional linearity analysis: early transformer layers are strongly nonlinear and form crisp low-level spectral edges that must not be interpolated.

### 3.3 Persistent `Refresh-4` Compression Spans (`Blocks [8..11], [12..15], [16..19], [20..23]`)
With `persistent_attn_ffn=True`, `routing_refresh_every=4`, `keep_B=256`, `merge_ratio=4`, `tau_size=0.0`, and `proportional_attn=False`, the encoder executes four contiguous 4-block spans (`i ∈ {8, 12, 16, 20}`, `span_end = min(i + 4, 24)`):

1. **8-Neighbor Pre-LN Cosine Moran's $I$ (`compute_morans_i`):**
   * At each span entry `i`, spatial tokens $X_{\text{spatial}} \in \mathbb{R}^{B \times 1024 \times 1024}$ are L2-normalized across channels (`eps=1e-4` in FP16), reshaped to `(B, 1024, 32, 32)`, and compared via dot-product against their exact 8-neighbor Moore spatial lag (`3×3 avg_pool2d` minus center scaled by `_get_nbr_inv`: `1/8` interior, `1/5` edge, `1/3` corner).
   * Standardized per image to $s \in \mathbb{R}^{B \times 1024}$:
     * **Bottom `keep_B = 256` tokens (`Set B`, 25%):** low spatial autocorrelation (burn-scar boundaries & heterogeneous regions) → kept **unmerged**.
     * **Top `N_A = 768` tokens (`Set A`, 75%):** high spatial autocorrelation (homogeneous background) → compressed **`4:1`**.
2. **`4:1` Bipartite Matching (`build_sata_routing`, `use_norm1_for_matching=True`):**
   * Computes cosine matching in `block[i].norm1(x)[:, 1:, :].detach()` (matching the normalized feature distribution entering Self-Attention).
   * Splits `Set A` by stride `4` into `M_anchors = 192` anchors (`0::4`) and `N_src = 576` sources (`1::4, 2::4, 3::4`), assigning each source to its maximum-cosine anchor via `torch.bmm` (`tau_size=0.0`, after Step 0 showed sequential `tau_size > 0` caused dogpiling on this matching layout).
   * Packs unified bucket indices `full_dst_idx` `(B, 1025)` with **`1 + 256 + 192 = 449` output slots** (`-56.2%` tokens).
3. **Max-Norm Linear Interpolation (`merge_tokens_mlerp`, `ToFu` Eq. 10):**
   * Computes the cluster mean vector $\bar{x}_c$ in `float32` via a single `scatter_add_` and rescales each merged bucket (`counts > 1`) back to the maximum constituent L2 norm $m_c = \max_{k \in c} \|x_k\|_2$ (via vectorized `scatter_reduce_(reduce="amax")`, clamped `scale <= 4.0`, with `[CLS]` and `Set B` tokens kept bitwise exact at `scale=1`):
     $$x_{\text{reduced}, c} = \frac{\bar{x}_c}{\max(\|\bar{x}_c\|_2, 10^{-6})} \cdot \max_{k \in c} \|x_k\|_2 \qquad (\text{for } |c| > 1)$$
   * Saves `x_span_in = x` `(B, 1025, 1024)` and `x_reduced_in = x_reduced` `(B, 449, 1024)`.
4. **Compressed Attention + FFN Execution (`Blocks i .. span_end - 1`):**
   * All `4` raw `timm` blocks inside the span execute natively on `x_reduced` `(B, 449, 1024)` with `attn_mask=None` (`proportional_attn=False`), keeping PyTorch's fastest FlashAttention `SDPA` kernel active and eliminating per-block `SataMultiMergeBlock` Python wrapper dispatch.
   * Per-block encoder compute drops from `30.10 GFLOPs` (`12.90` Attn + `17.20` MLP) down to **`12.13 GFLOPs`** (`4.59` Attn + `7.53` MLP), with quadratic $QK^\top/AV$ Attention FLOPs dropping **`-80.8%` (`(449/1025)² = 19.2%`)**.
5. **Delta-Residual Unmerging (`unmerge_tokens(..., unmerge_mode="delta")`):**
   * At `span_end` (`Blocks 11, 15, 19, 23`), reconstructs `(B, 1025, 1024)` once via coalesced `torch.gather`:
     $$x_{\text{out}} = x_{\text{span\_in}} + \text{gather}\big(x_{\text{reduced}} - x_{\text{reduced\_in}},\ \text{full\_dst\_idx}\big)$$
   * **Why this matters:** Unmerged `Set B` and `[CLS]` tokens receive exact identity updates ($x_{\text{reduced\_in}} = x_{\text{span\_in}}$), while `Set A` patches retain their original pre-span fine spatial differences plus the shared 4-block contextual delta—preventing merged cluster collapse before the next Moran's $I$ refresh (`Blocks 12, 16, 20`).

### 3.4 Unfrozen Attention + FFN LoRA, Adapter & Decoder
* **PEFT Adaptation (`freeze_attn_lora=False`):** Injects rank-`8` (`lora_alpha=8`, `lora_dropout=0.0`, `bias="none"`) LoRA into **all four projections**: `["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]` across all 24 blocks, while freezing base ViT weights.
* **Spatial Adapter & FCN Decoder:** Post-norm Block-24 features are reshaped to `(B, 1024, 32, 32)`, refined by `SpatialConvAdapter` (`1×1 (1024→256) + BN + GELU → 3×3 DWConv (256) + BN + GELU → 1×1 (256→1024) + BN`, zero-initialized residual $\gamma$), and decoded by `PrithviFCNDecoder` (`3×3 Conv + BN + ReLU + Dropout2d(0.1) + 1×1 Conv + 16× bilinear upsample → 512×512`).
* **Deployment Weight Folding (`fold_lora_for_inference()`):** Folds `W' = W + (alpha / r) B A` across `attn.qkv`, `attn.proj`, `mlp.fc1`, and `mlp.fc2` into standard `nn.Linear` layers—eliminating all PEFT runtime wrapper overhead with exact mathematical equivalence.
* **Exact Parameter Counts:**
  * Training (`LoRA unfolded`): **`309,922,051`** total | **`6,035,715`** trainable (**`1.9475%`** = `2.62M` Attn+FFN LoRA + `529,665` `SpatialConvAdapter` + `2,360,322` `PrithviFCNDecoder` + LoRA/norm bookkeeping)
  * Folded inference: **`306,776,323`** total (`306.78M`).

---

## 4. Training Setup & Convergence Profile

Recorded verbatim in [hparams.yaml](file:///home/s07akhan/EAFM/results/logs/prithvi_fcn_sata_attn_ffn_mlerp_seed_42_split_010pct/version_0/hparams.yaml), [exp1b_s2_311629.out](file:///home/s07akhan/EAFM/results/logs/exp1b_s2_311629.out), [metrics.csv](file:///home/s07akhan/EAFM/results/logs/prithvi_fcn_sata_attn_ffn_mlerp_seed_42_split_010pct/version_0/metrics.csv), and [prithvi_fcn_sata_attn_ffn_mlerp_seed_42_split_010pct.json](file:///home/s07akhan/EAFM/results/metrics/prithvi_fcn_sata_attn_ffn_mlerp_seed_42_split_010pct.json):

* **Hyperparameters:** Optimizer `AdamW` (`lr=2.0e-4`, `weight_decay=1.0e-2`), scheduler `CosineAnnealingLR` (`T_max=100`, `eta_min=2.0e-6`), `batch_size=4`, `precision="16-mixed"`, `CombinedLoss` (`0.5 * CrossEntropy(weight=[1.0, 8.0]) + 0.5 * SoftDice`), `EarlyStopping(monitor="val/burn_iou", patience=15)`.
* **Training Cost:** Converged rapidly in **`541.69 s` (`~9.0 min`)** on 1x NVIDIA A40 (`Epoch 48` best checkpoint; early-stopped after `Epoch 63`), using **`4,348.14 MB`** peak allocated VRAM (`4,520.0 MB` reserved) and `886.38` training GFLOPs/step (`440.39` fwd + `445.99` bwd in `flops.py`).

### Validation Convergence Trajectory (`264` Scenes)

| Epoch | `val/burn_iou` ↑ | `val/mean_iou` ↑ | `val/pixel_accuracy` ↑ | `val/loss` ↓ | Milestone |
|---:|---:|---:|---:|---:|---|
| `0` | `0.3835` | `0.6367` | `90.01%` | `0.3260` | Initial epoch |
| `5` | `0.5083` | `0.7268` | `95.11%` | `0.2727` | Rapid early feature alignment |
| `10` | `0.6171` | `0.7866` | `96.03%` | `0.2117` | Surpasses `UNet Scratch` (`0.5996`) |
| `20` | `0.6459` | `0.8044` | `96.66%` | `0.2041` | Matches `TopoLoRA` unmerged (`0.6465`) |
| `30` | `0.6577` | `0.8108` | `96.75%` | `0.1955` | Surpasses FFN-only `Refresh-4` (`0.6529`) |
| `40` | `0.6614` | `0.8132` | `96.86%` | `0.2119` | Steady boundary refinement |
| **`48` (Best ckpt)** | **`0.6675`** | **`0.8172`** | **`97.03%`** | `0.2112` | Saved `epoch=48-val/burn_iou=0.6675.ckpt` |
| `63` (Stop) | `0.6578` | `0.8114` | `96.84%` | `0.2317` | EarlyStopping triggered (`patience=15`) |
| **Final `trainer.validate` (`epoch=48`)** | **`0.6669`** *(0.666862)* | **`0.8169`** *(0.816864)* | **`97.02%`** *(0.970210)* | **`0.2109`** | **Exported final result (`bg_iou=0.9669`, `burn_dice=0.7838`, `burn_precision=81.67%`, `burn_recall=78.55%`)** |

---

## 5. Stage-by-Stage GPU Latency & Ablation Isolation (`NVIDIA A40`, `FP16 AMP`)

### 5.1 Stage-Level CUDA Breakdown (`BS=4` batch-total `ms`, [latency_benchmark.json](file:///home/s07akhan/EAFM/results/sata_topolora/latency_benchmark.json))

| Profiling Component (`vit_stage_breakdown`, `BS=4`) | `24L LoRA Folded` | `FFN-Only Ref-4 (Folded)` | **Exp 1B `+MLERP` NoProp (Folded)** | Delta vs. `24L Folded` |
|---|---:|---:|---:|---:|
| `patch_embed` | `1.010 ms` | `1.029 ms` | `1.025 ms` | `+0.015 ms` |
| `early_attn` + `early_mlp` (Blocks `0–7`) | `5.167 + 7.007` (`12.174 ms`) | `5.555 + 7.003` (`12.558 ms`) | `5.118 + 7.000` (`12.118 ms`) | `-0.056 ms` *(no wrapper regression)* |
| **`late_attn` (Blocks `8–23`)** | `10.316 ms` | `11.131 ms` | **`4.687 ms`** | **`-54.6%` (`-5.629 ms`)** |
| **`late_mlp` (Blocks `8–23`)** | `14.008 ms` | `6.133 ms` | **`6.106 ms`** | **`-56.4%` (`-7.902 ms`)** |
| `late_norm_and_other_ms` | `4.963 ms` | `10.680 ms` | **`2.167 ms`** | **`-56.3%`** |
| **`late_block_total` (Blocks `8–23`)** | **`29.287 ms`** | **`27.944 ms`** | **`12.960 ms`** | **`-55.7%` (`-16.327 ms`)** |
| `morans_i` + `bipartite_merge` (`4×`) | `0 + 0` | `2.402 + 1.113` (`3.515 ms`) | `2.394 + 1.136` (`3.530 ms`) | `+3.530 ms` |
| `late_unmerge_residual` | `0.000 ms` | `1.791 ms` (`16×`) | **`0.563 ms`** (`4×`) | **`-68.6%` vs. FFN-only** |
| `spatial_adapter` + `decoder` | `0 + 0.366` | `0.418 + 0.360` | `0.419 + 0.360` | `+0.413 ms` |
| **Unhooked E2E (`BS=4` / `BS=1` per img)** | `11.726 / 12.566 ms` | `11.594 / 14.268 ms` | **`8.743 / 11.418 ms`** (`114.38 img/s`) | **`-25.4%` (`BS=4`) / `-9.1%` (`BS=1`)** |

### 5.2 Clean Ablation Ladder (Isolating Each Component's Exact Contribution)

| Experiment Step | Key Addition | Uniform Fwd GFLOPs | Peak Train VRAM | `BS=1 / BS=4` Folded | Burn IoU ↑ | Mean IoU ↑ | Pixel Acc ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| *Prior Baseline* | FFN-Only `4:1 SATA Refresh-4` | `577.78` | `4,970 MB` | `14.27 / 11.59 ms` | `0.6529` | `0.8088` | `96.83%` |
| **Step 1 (`sata_attn_ffn`)** | `+ Persistent Attn+FFN` + `Delta` + `Unfrozen Attn LoRA` (plain mean) | `444.83` | **`4,348 MB`** | `11.42 / 8.74 ms` *(ref)* | `0.6593` (`+0.64 pp`) | `0.8120` | `96.82%` |
| **Step 2 (`sata_attn_ffn_mlerp`, This Summary)** | **`+ MLERP` (`ToFu` max-norm interpolation)** | **`444.83`** | **`4,348 MB`** | **`11.42 / 8.74 ms`** (`114.4 img/s`) | **`0.6669` (`+0.76 pp`)** | **`0.8169`** | **`97.02%`** |
| **Step 3 (`sata_attn_ffn_exp1b`)** | `+ PropAttn` ($\log s_j$ bias via SDPA `attn_mask`) | `444.83` | `4,348 MB` | `12.19 / 9.00 ms` (`111.2 img/s`) | **`0.6681`** (`+0.12 pp`) | `0.8171` | `96.95%` |

---

## 6. Key Findings & Positioning

1. **`MLERP` Is the Single Highest-ROI Zero-Cost Accuracy Fix (`+0.76 pp` Burn IoU, `+0.20 pp` Pixel Acc, `0.00 ms` Latency):** Simply restoring cluster L2 norm scale after mean aggregation bridges half the remaining gap from Step 1 (`0.6593`) back to unmerged `24L LoRA` (`0.6727`), pushing Pixel Accuracy to a project-best **`97.02%`** without touching latency (`8.743 ms/img` `BS=4`).
2. **`NoProp` (`Step 2`) vs. `PropAttn` (`Step 3`) Trade-off:** Leaving `proportional_attn=False` (`Step 2`) keeps PyTorch `SDPA` strictly on FlashAttention (`11.418 ms` `BS=1`, `8.743 ms` `BS=4`, beating `24L Folded` even at `BS=1`!), whereas enabling float `attn_mask = log(counts)` (`Step 3`) gains `+0.12 pp` Burn IoU (`0.6669 → 0.6681`) at a `+0.25 ms` (`BS=4`) / `+0.78 ms` (`BS=1`) SDPA kernel cost.
3. **Why This Variant Stands Out for Deployment & Further Stacking:** With `444.83` GFLOPs (`-39.1%`), `8.743 ms/img` (`BS=4`), `0.6669` Burn IoU (`-0.58 pp` vs. `24L LoRA`), and `4,348 MB` training VRAM, **Exp 1B Step 2 (`prithvi_fcn_sata_attn_ffn_mlerp`)** is the fastest `24L` Prithvi segmentation model in EAFM and the clean architectural foundation for span-boundary token early exit (**P1**) and `12L` knowledge distillation stacking.
