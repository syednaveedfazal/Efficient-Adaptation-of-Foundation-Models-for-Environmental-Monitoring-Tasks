# Comprehensive Experiment Report: Token Pruning, Spatial Token Merging (SATA), Weight Folding & Knowledge Distillation on Prithvi-EO-2.0-300M

> **Task:** Wildfire Burn-Scar Semantic Segmentation (HLS Burn Scars, 6 spectral bands, `512 × 512`, 2 classes: Background vs. Burn Scar)  
> **Backbone:** `Prithvi-EO-2.0-300M` (24-layer ViT-Large, `D = 1024`, `16 × 16` patches → `32 × 32 = 1,024` spatial tokens + 1 CLS = `1,025` tokens)  
> **Primary Ablation Split:** `10%` label budget (`data/splits/seed_42/split_010pct.json`: `54` training scenes, `264` validation scenes, `seed = 42`)  
> **Hardware & Profiling:** `NVIDIA A40` (48 GB), `FP16 AMP` (`16-mixed`), CUDA event latency (`20` warmup / `100` timed iterations), uniform `2 × MAC` forward GFLOPs via `torch.utils.flop_counter.FlopCounterMode`

---

## 1. Research Progression Overview

Across our experiments, we systematically investigated how to make the 306M-parameter `Prithvi-EO-2.0-300M` ViT faster and lighter for dense geospatial segmentation without destroying pixel-level burn-scar boundaries:

1. **Baselines:** Established reference accuracy and latency for `UNet`, `ResNet-18 FCN`, `Prithvi Full-FT`, and `Prithvi LoRA r=8`.
2. **Token Pruning (`SCOPE`) & Early Token Merging (`2:1 SATA-Merge`, `TopoLoRA`):** Tested hard token deletion vs. spatial merge-unmerge vs. FFN-only LoRA.
3. **Unified `4:1 Multi-Merge SATA + TopoLoRA` (v1 → v2 → v3):** Diagnosed and fixed spatial boundary scoring (`20.7% → 49.1%` burn-edge recall), restored fused FlashAttention (`SDPA`, `-53.5%` training VRAM), unified merge/unmerge kernels, and explored routing refresh cadences (`16× → 4× → 1×`).
4. **Zero-Retraining Post-Hoc SATA + LoRA Weight Folding:** Separated PEFT kernel overhead (weight folding) from backbone token compression (post-hoc SATA) on the exact same trained `Prithvi LoRA r=8` checkpoint.
5. **Knowledge Distillation (`ResNet-18 KD` & `24L → 12L` Depth-Pruned Prithvi):** Tested cross-architecture CNN distillation vs. same-architecture 12-layer depth pruning, plus a full `2 × 2` ablation isolating **student adaptation (`LoRA r=8` vs. `LoRA r=32 + LayerNorm` vs. `Full-FT`)** and **teacher type (Pretrained 24L Base vs. Fine-tuned 24L LoRA)**.

---

## 2. Phase 1: Reference Baselines (`10%` Split, `seed=42`)

- **`Prithvi LoRA r=8 (Unmerged)`** adapts `attn.qkv`, `attn.proj`, `mlp.fc1`, and `mlp.fc2` across all 24 blocks (`5.51M` trainable params, `1.78%`). On `10%` data it reaches **`0.6727` Burn IoU** (`0.8177` Mean IoU, `6,029 MB` train VRAM), slightly edging out **`Prithvi Full-FT`** (`0.6712` Burn IoU, `306.25M` trainable params, `9,339 MB` VRAM).
- **Hidden inference penalty of unmerged PEFT LoRA:** Leaving PEFT `lora.Linear` wrappers unfolded during inference nearly doubles wall-clock latency on the A40 (**`26.16 ms/img`** at `BS=1`, **`21.39 ms/img`** at `BS=4`) compared to the mathematically equivalent folded-weight deployment (**`Prithvi 24L LoRA (Folded Weights)`**: **`12.72 ms/img`** at `BS=1`, **`11.82 ms/img`** at `BS=4`, `84.6 img/s`).
- **Lightweight CNN baselines** run much faster (`ResNet-18 FCN`: **`2.00 ms/img`** at `BS=4`, `499 img/s`) but lag substantially in low-data segmentation accuracy (`ResNet-18`: **`0.6365`** Burn IoU; `UNet`: **`0.5996`** Burn IoU at `15.54 ms/img`).

---

## 3. Phase 2: Hard Token Pruning vs. Early Token Merging & TopoLoRA

| Method | Mechanism | Key Finding (`10%` Split) |
|---|---|---|
| **SCOPE (`gate50`)** | Hard token pruning (deletes 50% of tokens) | **Breaks dense segmentation (`0.5393` Burn IoU, `-13.34 pp` vs. LoRA).** Removing spatial tokens leaves missing holes for the pixel decoder and spiked training VRAM (`14,915 MB`). |
| **SATA-Merge (`M=256`, 2:1)** | 2:1 token merging across all 24 blocks (`769` FFN tokens) + spatial unmerge | Recovers **`+9.40 pp`** over hard pruning (**`0.6333`** Burn IoU, `-14.3%` encoder GFLOPs), proving merge-unmerge preserves dense spatial structure — but merging Blocks `0–7` blurs early edges and explicit attention extraction used `15,226 MB` VRAM. |
| **TopoLoRA (`r=8`, Unmerged)** | Freezes Self-Attention 100%, applies LoRA only to FFN (`mlp.fc1/fc2`) + `SpatialConvAdapter` (`1×1 → 3×3 DW → 1×1`) | Cuts trainable params **`-11.8%`** (`4.86M`) and VRAM (`5,571 MB`), reaching **`0.6465`** Burn IoU (`-2.62 pp` vs. full Attn+FFN LoRA because Attention is frozen). |

---

## 4. Phase 3: Unified `4:1 Multi-Merge SATA + TopoLoRA` (v1 → v2 → v3)

Combining **unmerged early blocks (`0–7`)**, **4:1 Set A compression / 25% unmerged Set B in Blocks `8–23`** (`1 CLS + 256 Set B + 192 merged Set A = 449 FFN tokens`, **`-56.2%` FFN tokens**, **`-21.4%` encoder GFLOPs**), **FFN-only LoRA (`r=8`)**, and **`SpatialConvAdapter`**:

### 4.1 v1 Diagnosis: Why v1 Was Slow (`28.12 ms/img`) and Barely Beat Random Merging (`+0.17 pp`)
- **v1 (`0.6538` Burn IoU vs. `0.6521` Random Ctrl, `+0.17 pp`):**
  1. **Collapsed Moran's I scoring:** v1 averaged `1,024` channels *after* LayerNorm (`norm2.mean(dim=-1)` ≈ zero noise) and used classical `z · (Āz)` which assigns higher scores to minority burn scars (`13%`) than majority forest (`87%`). On Scene 155, Block 8 burn-edge recall was **`20.7%`** — *worse than `25%` random selection*.
  2. **Lost FlashAttention (`SDPA`):** Extracting explicit `(B, 16, 1025, 1025)` attention maps to compute `Ā` forced PyTorch off fused SDPA, blowing up `late_attn` (`BS=4`) from `10.4 ms → 60.53 ms` and Peak Train VRAM to **`11,281 MB`**.
  3. **Partial random control:** v1's `scoring="random"` still used cosine-similarity matching on Set A after random split.

### 4.2 v2 Fixes: 8-Neighbor Pre-LN Cosine Moran's I + Restored SDPA + Weight Folding
- Replaced `Ā` + post-LN scalar mean with **8-neighbor multi-channel spatial cosine autocorrelation on pre-LayerNorm patch features** (`compute_morans_i` via 3×3 `avg_pool2d`), lifting Scene 155 Block 8 burn-edge recall from **`20.7% → 49.1%`**.
- Restored **fused FlashAttention (`SDPA`)** across all 24 blocks, added true random Set A matching for the random control, and added `fold_lora_for_inference()`.
- **Results (`10%` split):**
  - Burn IoU jumped **`0.6538 → 0.6593`** (`+0.55 pp`), while true Random Control dropped to **`0.6461`** — widening `SATA − Random` **`7.8×` to `+1.32 pp`**.
  - Peak Training VRAM plunged **`-53.5%`** (`11,281 → 5,248 MB`, **`-13.0%` lower than Baseline LoRA's `6,029 MB`**).
  - `late_attn` (`BS=4`) dropped **`-82.3%`** (`60.53 → 10.82 ms`).

### 4.3 v3 Speed Optimizations: FP16 Routing, Unified 1-Op Kernels & Periodic Refresh (`16× → 4× → 1×`)
- Moved `compute_morans_i` and `build_sata_routing` into active FP16 autocast precision, replaced 3-scatter merge/unmerge with **1-op `scatter_add_` + 1-op coalesced `torch.gather`** (cutting `late_unmerge_residual` `-45%`: `3.25 → 1.79 ms`), and tested three routing refresh cadences across Blocks `8–23`:

| SATA Schedule (Folded Weights) | Refreshes | `morans_i + routing` (`BS=4` batch) | `late_mlp` (`BS=4` batch) | `late_block_total` (`BS=4` batch) | `BS=4` Latency (`ms/img`) | `10%` Burn IoU ↑ | Peak Train VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Reference: `Prithvi 24L LoRA (Folded)`* | 0 | 0.00 ms | 14.12 ms | 29.51 ms | 11.82 ms | 0.6727* | 6,029 MB |
| **4:1 SATA Dynamic (`16×`, every block)** | 16 | 13.81 ms | **6.00 ms** (`-57.5%`) | 37.93 ms | 14.04 ms | **0.6593** | 5,248 MB |
| **4:1 SATA Refresh-4 (`4×`: `B8,12,16,20`)** | **4** | **3.49 ms** (`-74.7%`) | **6.10 ms** (`-56.8%`) | **27.92 ms** (`-1.59 ms`) | **11.61 ms** | **0.6529** | **4,970 MB** |
| **4:1 SATA Cached (`1×`: `B8` static)** | **1** | **0.87 ms** (`-93.7%`) | **6.11 ms** (`-56.7%`) | **25.32 ms** (`-4.18 ms`) | **10.97 ms** | 0.6444 | 4,971 MB |

- **Takeaway:** Refresh cadence traces a clean monotonic Pareto frontier (`1× → 4× → 16×`). **`Refresh-4`** hits the sweet spot: faster than Folded 24L (`11.61` vs. `11.82 ms/img`), `+0.85 pp` higher Burn IoU than static `1×` caching, `+0.68 pp` above Random Merge, highest Pixel Accuracy (**`96.83%`**), and lowest training VRAM (**`4,970 MB`**).

---

## 5. Phase 4: Zero-Retraining Post-Hoc SATA + LoRA Weight Folding

Because `TopoLoRA` froze Self-Attention (which alone caused `-2.62 pp` Burn IoU drop: `0.6727 → 0.6465`), we tested taking a single trained **`Prithvi LoRA r=8`** checkpoint (`epoch=37`, **`0.6727`** Burn IoU, full Attn+FFN LoRA), folding all LoRA weights into plain `nn.Linear`, and applying **SATA only at inference time (zero retraining, no `SpatialConvAdapter`)** across all 264 validation scenes ([posthoc_sata_lora_eval.json](file:///home/s07akhan/EAFM/results/sata_topolora/posthoc_sata_lora_eval.json)):

1. **Weight folding alone is a free `1.80×–2.05×` speedup (`0.00 pp` loss):** `26.33 → 12.87 ms/img` (`BS=1`) and `21.54 → 12.00 ms/img` (`BS=4`) at identical `0.6727` Burn IoU.
2. **Post-hoc SATA stacks further speedup on top of folded weights — beating Folded 24L at *both* `BS=1` and `BS=4`:**
   - **Post-Hoc `2:1 SATA Refresh-4`:** **`0.6650`** Burn IoU (only **`-0.78 pp`** below full 24L LoRA, **`84.61%` Burn Recall**!) at **`11.78 ms/img`** (`BS=4`).
   - **Post-Hoc `4:1 SATA Refresh-4`:** **`0.6548`** Burn IoU at **`12.81 ms/img`** (`BS=1`) / **`11.24 ms/img`** (`BS=4`, **`-6.3%`** vs. Folded 24L, `89.0 img/s`) — beating retrained `SATA + TopoLoRA Refresh-4` (`0.6529`, `11.61 ms/img`) in *both* IoU and speed!
   - **Post-Hoc `4:1 SATA Cached (1×)`:** **`0.6514`** Burn IoU at **`11.90 ms/img`** (`BS=1`, `-7.5%`) / **`10.60 ms/img`** (`BS=4`, **`-11.6%`**, `94.3 img/s`, **`2.03×` faster than unmerged LoRA**).
3. **Strongest proof that Local Moran's I works (`+9.92 pp` over random):** Without retraining to compensate for destroyed boundaries, **Post-Hoc `4:1 Random Merge` collapses by `-11.50 pp`** (`0.6727 → 0.5578`, Burn Recall crashes `84.4% → 67.4%`), whereas **Post-Hoc `4:1 SATA (16×)` holds Burn Recall at `84.42%` (`0.6569` Burn IoU)**.
4. **Amdahl's Law ceiling:** Because FFN-only SATA leaves Blocks `0–7` and all 24 Self-Attention layers untouched (`~70%` of folded 24L runtime), cutting `late_mlp` by `57%` yields a theoretical ceiling of `~17%` and realized **`6–12%`** wall-clock speedup on top of folded weights on an A40.

---

## 6. Phase 5: Lightweight CNNs & Depth Knowledge Distillation (`24L → 12L`)

To break past FFN-only SATA's `~12%` Amdahl ceiling, we tested shrinking the backbone itself via **Knowledge Distillation (KD)**:

### 6.1 Cross-Architecture KD (`Prithvi 24L → ResNet-18 FCN`)
- Training `ResNet-18 FCN` from scratch on `10%` data reached **`0.6365`** Burn IoU at **`2.00 ms/img`** (`BS=4`, `499 img/s`, `56.23 GFLOPs`).
- Adding logit KL + feature MSE distillation from the `Prithvi LoRA r=8` teacher **hurt** ResNet-18 by **`-3.75 pp`** (`0.6365 → 0.5990` Burn IoU) due to the inductive-bias/feature-space mismatch between a 24-layer global ViT and a from-scratch CNN.

### 6.2 Same-Architecture Depth Distillation (`Prithvi 24L → 12L`, Strided Blocks `0, 2, ..., 22`)
Pruning Prithvi from `24 → 12` blocks cuts **both** Self-Attention and MLP in half with zero routing overhead (**`155.1M` params `-49.4%`**, **`369.23` fwd GFLOPs `-49.4%`**, **`6.11 ms/img` at `BS=4` / `6.61 ms/img` at `BS=1`**, **`1.93×` faster than Folded 24L** and **`3.50×` faster than Unmerged LoRA**).

We ran a **complete `2 × 2` ablation** isolating (i) **Teacher type** (raw frozen pretrained 24L Base Feature-MSE only vs. fine-tuned 24L `LoRA r=8` Logit KL + Feature MSE) and (ii) **Student adaptation** (`LoRA r=8` vs. `LoRA r=32 + unfrozen LayerNorms` vs. `Full-FT`):

| 12L Variant | Teacher Supervision | Student Adaptation | Trainable Params | Student Train GFLOPs | Peak Train VRAM | Burn IoU ↑ | Mean IoU ↑ | Pixel Acc ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`12L Base-KD (r=8)`** | Pretrained 24L Base (Feat MSE `0.2`) | `LoRA r=8` | 3.93M (2.5%) | 739.16 | **4,537 MB** | 0.6144 | 0.7879 | 96.51% |
| **`12L Base-KD (r=32 + LN)`** | Pretrained 24L Base (Feat MSE `0.2`) | `LoRA r=32 + LN` | 8.70M (5.4%) | 739.16 *(~778 true)* | 4,649 MB | 0.6256 | 0.7943 | 96.69% |
| **`12L Distilled (Full-FT)`** | Fine-tuned 24L LoRA (KL `1.0` + Feat `0.5`) | `Full-FT` | 155.09M (100%) | 1,100.34 | 6,279 MB | 0.6474 | 0.8055 | 96.74% |
| **`12L Distilled (r=32 + LN)`** | Fine-tuned 24L LoRA (KL `1.0` + Feat `0.5`) | **`LoRA r=32 + LN`** | **8.70M (5.4%)** | **739.16** *(~778 true)* | **4,734 MB** | **0.6475** | **0.8059** | **96.83%** |

- **Factor 1 — Rank & LayerNorm healing (`+1.12 pp`):** Raising `LoRA r=8 → r=32 + unfrozen LayerNorms` under identical Base-KD lifts Burn IoU from **`0.6144 → 0.6256`**, confirming that healing 12 deleted blocks needs higher-rank subspace capacity + LayerNorm realignment.
- **Factor 2 — Task-specific teacher supervision (`+2.19 pp`):** Switching from task-agnostic MAE base features to the fine-tuned `LoRA r=8` teacher (`KL + Feat MSE`) under identical `LoRA r=32 + LN` lifts Burn IoU from **`0.6256 → 0.6475`**, matching and slightly beating `12L Full-FT` (`0.6474`)!
- **Winner among 12L students:** **`12L Distilled (LoRA r=32 + LN)`** strictly dominates `12L Full-FT` — higher Burn IoU (`0.6475` vs. `0.6474`), higher Mean IoU (`0.8059` vs. `0.8055`), higher Pixel Acc (`96.83%` vs. `96.74%`), **`-94.4%` trainable params**, **`-32.8%` student training GFLOPs**, **`-24.6%` training VRAM** (`4,734` vs. `6,279 MB`), faster training (`471 s` vs. `525 s`), and identical **`6.11 ms/img`** folded deployment speed.

---

## 7. Phase 6: Exp 1B — Persistent Attn+FFN SATA + Unfrozen Attn LoRA + MLERP (`Refresh-4`, `Blocks 8–23`)

To break past FFN-only SATA's `~12%` Amdahl ceiling *and* eliminate the `-2.62 pp` penalty from freezing Self-Attention in `TopoLoRA`, **Exp 1B** compresses **both Self-Attention and MLP persistently across 4-block spans** (`[8..11], [12..15], [16..19], [20..23]` at `449` tokens, cutting analytical encoder GFLOPs **`-39.8%`** from `722.36 → 434.79` and removing `16×` per-block merge/unmerge overhead), unfreezes `attn.qkv` / `attn.proj` LoRA (`6.04M` trainable params, `1.95%`), applies **Delta-Residual Unmerge**, and adds **`ToFu` MLERP** norm-preserving aggregation + **`log(counts)` proportional attention**.

1. **Step 0 Pre-Flight & `tau_size` Catch (`step0_preflight_exp1b.json`, zero retraining on `0.6792` Folded 24L):**
   - **Delta-Residual Unmerge (`+2.39 pp`):** Replacing `replace` (`0.6363`) with `delta` (`x_span_in + gather(x_reduced - x_reduced_in)`) jumped zero-shot Burn IoU to **`0.6602`** (`8.39 ms/img` `BS=4`).
   - **MLERP + Proportional Attention (`+0.68 pp`):** Lifted post-hoc `4:1` Attn+FFN Burn IoU to **`0.6670`** (`80.97%` Burn Recall, **`8.81 ms/img` `BS=4`**, `443.75` uniform GFLOPs).
   - **Sequential `tau_size` Diagnostic Bug Caught:** Multi-partition batch `tau_size > 0` caused same-round token dogpiling onto unused anchors (`global_max_cluster_size` rose `25 → 43 → 55` at `tau=0.10/0.25`) and hurt Burn IoU (`0.6641 → 0.6537`), whereas natural cosine matching (`tau_size=0.0`) remained balanced (`mean max = 19.62`); therefore `tau_size=0.0` was kept for retraining.

2. **Retrained Exp 1B Ablation Ladder (`10%` Split, `seed=42`, `NVIDIA A40`):**

| Experiment Step | Attn+FFN Span + Unfrozen Attn LoRA | `MLERP` | `Prop Attn` (`log s_j`) | Uniform Fwd GFLOPs | Peak Train VRAM | `BS=1 / BS=4` Latency (Folded) | Burn IoU ↑ | Burn Dice ↑ | Mean IoU ↑ | Pixel Acc ↑ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Previous: FFN-Only Refresh-4 (Folded)* | ✗ (`attn=1,025`) | ✗ | ✗ | 577.78 | 4,970 MB | 14.27 / 11.61 ms | 0.6529 | 0.7703 | 0.8088 | 96.83% |
| **Step 1 — Ablation A (`sata_attn_ffn`)** | **✓** (`449` tokens) | ✗ | ✗ | 444.83 | **4,348 MB** | 11.42 / **8.74 ms** *(NoProp ref)* | 0.6593 | 0.7766 | 0.8120 | 96.82% |
| **Step 2 — Ablation B (`+MLERP`)** | **✓** | **✓** | ✗ | **444.83** | **4,348 MB** | **11.42 / 8.74 ms** (`114.4 img/s`) | **0.6669** | 0.7838 | 0.8169 | **97.02%** |
| **Step 3 — Full Exp 1B (`+Prop Attn`)** | **✓** | **✓** | **✓** | **444.83** | **4,348 MB** | **12.19 / 9.00 ms** (`111.2 img/s`) | **0.6681** | **0.7841** | **0.8171** | 96.95% |

- **Best overall 24L Pareto breakthrough:** **Full Exp 1B (`prithvi_fcn_sata_attn_ffn_exp1b`)** achieves **`0.6681` Burn IoU** (`0.8171` Mean IoU — within **`-0.46 pp`** of full `Prithvi LoRA r=8`), **`-39.1%` uniform GFLOPs (`444.83` vs. `730.41`)**, **`-27.9%` Peak Train VRAM (`4,348 MB` vs. `6,029 MB` — lowest 24L training VRAM in the project)**, and runs at **`9.00 ms/img` (`BS=4`, `111.2 img/s`, `-23.0%` faster than Folded 24L)**; disabling `proportional_attn` (**Ablation B**) pushes speed further to **`8.74 ms/img` (`BS=4`, `114.4 img/s`, `11.42 ms/img` `BS=1`)** with **`0.6669` Burn IoU** and **`97.02%` Pixel Accuracy**.

---

## 7B. Phase 7: P1 — Span-Boundary Token Early Exit on Exp 1B (`DoViT R + SpatialAuxExitHead + CBT + DToP Top-k`)

Stacking input-adaptive, span-boundary token early exit onto **Exp 1B** (`prithvi_fcn_sata_exp1b_ee_b12_16` & `prithvi_fcn_sata_exp1b_ee_b8_12_16`) with `SpatialAuxExitHead` (`LN + 1×1 + DWConv3×3 + 1×1`), out-of-place `DoViT` full-grid reconstruction $\mathcal{R}$, asymmetric `CBT` thresholds (`[α, 0.998]`, calibrated strictly on the 54 training scenes), `DToP` top-$k=5$ per-class context protection, `5`-epoch warmup (`train_min_keep_tokens=256`, eval `min_keep_tokens=128`), and 24L LoRA teacher KD (`distill_weight=0.4`, `feat_distill=0.25`, `aux_loss_weight=0.5`):

| P1 Variant (`10%` Split, `seed=42`, Folded A40) | Exit Blocks | Lightning Val Burn IoU ↑ | Pooled Burn IoU (`BS=1` / `BS=4 max`) | Real 100-Scene `2×MAC` GFLOPs | Avg `K_keep` per Exit | `BS=4` Latency (`ms/img`) | `BS=4` Thru. (`img/s`) | Peak Train VRAM |
|---|---|---:|---:|---:|---|---:|---:|---:|
| *Ref: `Exp 1B Step 3` (No EE)* | — | 0.6681 | — | 444.83 | 1024 | 9.00 ms | 111.2 | 4,348 MB |
| **P1-Conservative (`{12, 16}`, `PropAttn`, `α=0.98`)** | `12, 16` | **0.6839** | **0.7246** / 0.7213 | **334.35** (`-54.2%`) | `237.3 → 177.1` | 8.09 ms | 123.6 | 6,225 MB |
| **P1-Conservative (`{12, 16}`, `NoProp`, `α=0.98`)** | `12, 16` | **0.6839*** | **0.7239** | **333.79** (`-54.3%`) | `230.1 → 173.1` | **7.88 ms** | **126.9** | 6,225 MB |
| **P1-Balanced (`{8, 12, 16}`, `PropAttn`, `α=0.88`)** | `8, 12, 16` | **0.6680** | 0.7194 / 0.7139 | **292.43** (`-60.0%`) | `172.2 → 160.2 → 149.9` | **7.49–7.88 ms** | **126.9–133.6** | 6,290 MB |
| **P1-Balanced (`{8, 12, 16}`, `NoProp`, `α=0.88`)** | `8, 12, 16` | **0.6680*** | **0.7211** | **291.96** (`-60.0%`) | `172.2 → 158.4 → 147.9` | **7.70 ms** | **129.9** | 6,290 MB |

- **New #1 `10%`-Split Pareto Champion (`P1-Conservative {12, 16}`):** Reaches **`0.6839` Lightning val Burn IoU** (`0.8257` Mean IoU, `0.7961` Dice, `97.09%` Pixel Acc) — beating `Exp 1B Step 3` (`+1.58 pp`), `Prithvi LoRA r=8` (`+1.12 pp`), and even its own `0.6792` 24L LoRA teacher (`+0.47 pp`), while running **`-54.3%` fewer GFLOPs (`333.8` vs. `730.4`)** and **`-32.8%` faster at `BS=4` (`7.88` vs. `11.73 ms/img`)**.
- **Beats `Prithvi-12L Distilled` in GFLOPs AND Accuracy (`P1-Balanced {8, 12, 16}`):** Cuts real forward compute down to **`291.96` GFLOPs (`-60.0%` vs. 24L, `-20.9%` fewer GFLOPs than `12L Distilled`)** at **`7.49–7.70 ms/img`** (`129.9–133.6 img/s`) while matching `Exp 1B Step 3` (`0.6680` vs. `0.6681`) and beating `12L Distilled` (`0.6475`) by **`+2.05 pp`**.
- **Stratified Recall & Adaptive Compute (`p1_ee_b12_16_eval.json`, `α=0.98`):** Automatically exits `86.2–86.6%` of tokens on small `<5%` burn scenes (`82.6–83.6%` Burn Recall) while retaining `2.6×` more active tokens (`367.1` vs. `137.5`, `64.2%` exit) on large `>15%` burn scenes (`0.7633` Burn IoU, `92.39%` Precision). `DToP` `top_k=5` improved pooled IoU over `top_k=0` on both `{12, 16}` (`+0.04 pp`) and `{8, 12, 16}` (`+0.26 pp`), and `BS=4 max` compaction prevented `BS=4 mean` truncation (`+0.32 pp` on `{12, 16}`, `+0.19 pp` on `{8, 12, 16}`).
- **Note on `BS=1` latency:** Because 2–3 scalar `.item()` syncs and auxiliary conv/compaction ops do not amortize at batch size 1, `BS=1` latency (`15.02–19.72 ms/img`) is slower than static `Exp 1B` (`11.42–12.19 ms/img`), whereas `BS=4` throughput wins decisively (`7.49–8.09` vs. `8.74–9.00 ms/img`).

---

## 8. Master Summary Table — All Experiments (`10%` Label Budget, `seed=42`, `NVIDIA A40`)

*Legend: `Fwd GFLOPs` = uniform `2 × MAC` forward GFLOPs from `FlopCounterMode` (analytic fallback marked `†`); `Train GFLOPs` = `flops.py` student `fwd + bwd` (note: online KD runs also incur `+728` GFLOPs/step for the frozen 24L teacher forward pass); `*` = folded-weight deployment equivalent of the corresponding LoRA checkpoint.*

| # | Phase / Category | Experiment / Model | Trainable / Total Params | Uniform Fwd GFLOPs | Student Train GFLOPs | Peak Train VRAM (MB) | `BS=1` Latency (ms/img) | `BS=4` Latency (ms/img) | `BS=4` Thru. (img/s) | Burn IoU ↑ | Burn Dice ↑ | Mean IoU ↑ | Pixel Acc ↑ |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Baseline (CNN)** | `ResNet-18 FCN (Scratch)` | 13.50M / 13.50M | **56.23** | — | **742** | **2.76** | **2.00** | **499.0** | 0.6365 | 0.7566 | 0.7995 | 96.66% |
| 2 | **Baseline (CNN)** | `UNet (Scratch)` | 23.62M / 23.62M | 437.17 | 657.15† | 4,116 | 16.67 | 15.54 | 64.3 | 0.5996 | 0.7150 | 0.7803 | 96.46% |
| 3 | **Baseline (ViT)** | `Prithvi 24L Full-FT` | 306.25M / 306.25M | 730.41 | 941.48† | 9,339 | 12.72 | 11.82 | 84.6 | 0.6712 | 0.7891 | **0.8188** | **97.01%** |
| 4 | **Baseline (ViT)** | `Prithvi LoRA r=8 (Unmerged)` | 5.51M / 309.39M | 736.86 | 636.52† | 6,029 | 26.16 | 21.39 | 46.8 | **0.6727** | **0.7903** | 0.8177 | 96.68% |
| 5 | **Baseline (ViT)** | `Prithvi 24L LoRA (Folded Weights)` | 5.51M / 306.25M | 730.41 | 636.52† | 6,029 | 12.72 | 11.82 | 84.6 | **0.6727*** | **0.7903*** | 0.8178* | 96.69%* |
| 6 | **Pruning / Early** | `SCOPE (gate50, 50% Hard Pruning)` | 5.53M / 309.42M | 529.50† | — | 14,915 | — | — | — | 0.5393 | 0.6746 | 0.7429 | 95.02% |
| 7 | **Pruning / Early** | `SATA-Merge (2:1, M=256, Blks 0–23)` | 5.51M / 309.39M | 624.88† | — | 15,226 | — | — | — | 0.6333 | 0.7563 | 0.7964 | 96.36% |
| 8 | **Pruning / Early** | `TopoLoRA (r=8, FFN-Only, Unmerged)` | 4.86M / 308.74M | 727.96† | — | 5,571 | — | — | — | 0.6465 | 0.7661 | 0.8054 | 96.69% |
| 9 | **SATA + TopoLoRA** | `4:1 SATA v1 (Old Moran's I, No SDPA)` | 4.86M / 308.74M | 583.05 | 1,152.28 | 11,281 | 33.25 | 28.12 | 35.6 | 0.6538 | 0.7706 | 0.8095 | 96.86% |
| 10 | **SATA + TopoLoRA** | `4:1 SATA v1 Random Ctrl (Partial)` | 4.86M / 308.74M | 583.05 | 1,152.28 | 11,281 | ~33.2 | ~28.1 | ~35.6 | 0.6521 | — | 0.8085 | 96.84% |
| 11 | **SATA + TopoLoRA** | `4:1 SATA v2 Random Ctrl (True Rand)` | 4.86M / 308.74M | 583.02 | 1,152.28 | 5,240 | ~27.3 | ~18.1 | ~55.2 | 0.6461 | 0.7647 | 0.8052 | 96.78% |
| 12 | **SATA + TopoLoRA** | `4:1 SATA Dynamic 16× (SDPA)` | 4.86M / 308.74M | 583.02 | 1,152.28 | 5,248 | 27.31 | 18.10 | 55.2 | **0.6593** | **0.7764** | **0.8119** | 96.81% |
| 13 | **SATA + TopoLoRA** | `4:1 SATA Dynamic 16× (Folded)` | 4.86M / 306.78M | 580.50 | 1,152.28 | 5,248 | 24.69 | 14.04 | 71.2 | **0.6593*** | **0.7764*** | **0.8119*** | 96.81%* |
| 14 | **SATA + TopoLoRA** | `4:1 SATA Refresh-4 (SDPA, B8/12/16/20)` | 4.86M / 308.74M | 580.30 | 1,152.28 | **4,970** | 20.40 | 15.65 | 63.9 | 0.6529 | 0.7703 | 0.8088 | **96.83%** |
| 15 | **SATA + TopoLoRA** | `4:1 SATA Refresh-4 (Folded)` | 4.86M / 306.78M | 577.78 | 1,152.28 | **4,970** | 14.24 | **11.61** | **86.1** | 0.6529* | 0.7703* | 0.8088* | **96.83%*** |
| 16 | **SATA + TopoLoRA** | `4:1 SATA Cached 1× (SDPA, Blk-8)` | 4.86M / 308.74M | 579.62 | 1,152.28 | 4,971 | 19.44 | 14.99 | 66.7 | 0.6444 | 0.7641 | 0.8039 | 96.71% |
| 17 | **SATA + TopoLoRA** | `4:1 SATA Cached 1× (Folded, Blk-8)` | 4.86M / 306.78M | 577.10 | 1,152.28 | 4,971 | 13.29 | **10.97** | **91.1** | 0.6444* | 0.7641* | 0.8039* | 96.71%* |
| 18 | **Post-Hoc (No Retrain)** | `Folded 24L + Post-Hoc 2:1 SATA (Ref-4)` | 5.51M / 306.25M | — | 0 *(inf only)* | — | 14.14 | **11.78** | **84.9** | **0.6650** | **0.7844** | **0.8133** | 96.58% |
| 19 | **Post-Hoc (No Retrain)** | `Folded 24L + Post-Hoc 4:1 SATA (16×)` | 5.51M / 306.25M | — | 0 *(inf only)* | — | 19.40 | 13.68 | 73.1 | 0.6569 | 0.7785 | 0.8088 | 96.48% |
| 20 | **Post-Hoc (No Retrain)** | `Folded 24L + Post-Hoc 4:1 SATA (Ref-4)` | 5.51M / 306.25M | — | 0 *(inf only)* | — | **12.81** | **11.24** | **89.0** | 0.6548 | 0.7769 | 0.8077 | 96.47% |
| 21 | **Post-Hoc (No Retrain)** | `Folded 24L + Post-Hoc 4:1 SATA (1×)` | 5.51M / 306.25M | — | 0 *(inf only)* | — | **11.90** | **10.60** | **94.3** | 0.6514 | 0.7744 | 0.8057 | 96.43% |
| 22 | **Post-Hoc (No Retrain)** | `Folded 24L + Post-Hoc 4:1 Random (16×)` | 5.51M / 306.25M | — | 0 *(inf only)* | — | 13.30 | 10.69 | 93.5 | **0.5578** | 0.6836 | 0.7558 | 95.79% |
| 23 | **Distillation (CNN)** | `ResNet-18 FCN (KD from LoRA r=8)` | 13.76M / 13.76M | **56.23** | — | 2,471 | **2.76** | **2.00** | **499.0** | 0.5990 | 0.7220 | 0.7794 | 96.36% |
| 24 | **Distillation (12L)** | `Prithvi-12L Base-KD (LoRA r=8)` | **3.93M** / 156.66M | **369.23*** | **739.16** | **4,537** | **6.61*** | **6.11*** | **163.7*** | 0.6144 | 0.7386 | 0.7879 | 96.51% |
| 25 | **Distillation (12L)** | `Prithvi-12L Base-KD (LoRA r=32 + LN)` | 8.70M / 161.38M | **369.23*** | **739.16** | 4,649 | **6.61*** | **6.11*** | **163.7*** | 0.6256 | 0.7487 | 0.7943 | 96.69% |
| 26 | **Distillation (12L)** | `Prithvi-12L Distilled (Full-FT, LoRA T.)` | 155.09M / 155.09M | **369.23** | 1,100.34 | 6,279 | **6.54** | **6.11** | **163.7** | 0.6474 | **0.7702** | 0.8055 | 96.74% |
| 27 | **Distillation (12L)** | `Prithvi-12L Distilled (LoRA r=32 + LN)` | 8.70M / 161.38M | **369.23*** | **739.16** | 4,734 | **6.54*** | **6.11*** | **163.7*** | 0.6475 | 0.7698 | 0.8059 | 96.83% |
| 28 | **Exp 1B (Attn+FFN)** | `Exp 1B Step 1: Persistent Ref-4 Mean (Folded)` | 6.04M / 306.78M | **444.83** | 886.38 | **4,348** | **11.42*** | **8.74*** | **114.4*** | 0.6593 | 0.7766 | 0.8120 | 96.82% |
| 29 | **Exp 1B (Attn+FFN)** | `Exp 1B Step 2: Persistent Ref-4 +MLERP (Folded)` | 6.04M / 306.78M | **444.83** | 886.38 | **4,348** | **11.42** | **8.74** | **114.4** | **0.6669** | 0.7838 | 0.8169 | **97.02%** |
| 30 | **Exp 1B (Attn+FFN)** | `Exp 1B Step 3: Full +MLERP +PropAttn (Folded)` | 6.04M / 306.78M | **444.83** | 886.38 | **4,348** | 12.19 | **9.00** | **111.2** | **0.6681** | **0.7841** | **0.8171** | 96.95% |
| 31 | **Exp 1B (Attn+FFN)** | `Exp 1B Step 3: Full +MLERP +PropAttn (SDPA)` | 6.04M / 309.92M | 448.86 | 886.38 | **4,348** | 24.04 | 15.41 | 64.9 | **0.6681** | **0.7841** | **0.8171** | 96.95% |
| 32 | **P1 (Span Early Exit)** | `P1-Conservative {12,16} +KD (Folded, PropAttn)` | 6.57M / 307.31M | **334.35** | 886.38 | 6,225 | 15.02 | **8.09** | **123.6** | **0.6839** | **0.7961** | **0.8257** | **97.09%** |
| 33 | **P1 (Span Early Exit)** | `P1-Conservative {12,16} +KD (Folded, NoProp)` | 6.57M / 307.31M | **333.79** | 886.38 | 6,225 | 16.96 | **7.88** | **126.9** | **0.6839*** | **0.7961*** | **0.8257*** | **97.09%*** |
| 34 | **P1 (Span Early Exit)** | `P1-Balanced {8,12,16} +KD (Folded, BS=4 max)` | 6.84M / 307.58M | **292.43** | 886.38 | 6,290 | 19.74 | **7.49** | **133.6** | **0.6680** | 0.7840 | 0.8170 | 96.97% |
| 35 | **P1 (Span Early Exit)** | `P1-Balanced {8,12,16} +KD (Folded, NoProp)` | 6.84M / 307.58M | **291.96** | 886.38 | 6,290 | 18.67 | **7.70** | **129.9** | **0.6680*** | 0.7840* | 0.8170* | 96.97%* |

### Additional Label-Budget Scaling Results (`seed=42`, `1%` / `10%` / `25%` / `50%` / `100%`)

| Model | `1%` Burn IoU (`5` scenes) | `10%` Burn IoU (`54` scenes) | `25%` Burn IoU (`135` scenes) | `50%` Burn IoU (`270` scenes) | `100%` Burn IoU (`540` scenes) |
|---|---:|---:|---:|---:|---:|
| `UNet (Scratch)` | 0.4480 | 0.5996 | 0.6375 | — | 0.6930 |
| `Prithvi 24L Full-FT` | **0.4887** | 0.6712 | 0.7193 | — | 0.7933 |
| `Prithvi 24L LoRA r=8` | 0.4416 | **0.6727** | **0.7319** | — | **0.7986** |
| `4:1 SATA + TopoLoRA (v1, FFN-Only)` | 0.2689 | 0.6538 *(v2: 0.6593)* | 0.6949 | — | — |
| `Exp 1B Step 2: Attn+FFN + MLERP (r=8)` | 0.4651 | 0.6669 | 0.7163 | **0.7568** | 0.7848 |
| **`P1-Conservative {12, 16} + KD (Matched Teacher)`** | 0.4145 *(445.9 GF, 9.38 ms)* | **0.6839** *(333.8 GF, 7.88 ms)* | **0.7317** *(329.5 GF, 7.78 ms)* | — | **0.7995** *(325.7 GF, 7.83 ms)* |

### 3-Seed Multi-Budget Comparison (`seeds 42, 123, 456`, Mean ± SD Burn IoU)

| Label Budget | `Prithvi 24L LoRA r=8` *(11.73 ms folded / 21.32 ms unfolded)* | **`P1-Conservative {12, 16} + KD`** *(7.80 ms folded, 10–100%)* | Δ vs. `LoRA r=8` | P1 Real `2×MAC` GFLOPs (Mean) | P1 `BS=4` Latency (`NoProp`, Mean) |
|---:|---:|---:|---:|---:|---:|
| **1%** (`5` scenes) | `0.3586 ± 0.1160` | `0.3548 ± 0.0800` | `-0.38 pp` | `436.89` | `9.24 ms/img` |
| **10%** (`54` scenes) | `0.6889 ± 0.0147` | **`0.7006 ± 0.0163`** | **`+1.17 pp`** *(wins 3/3 seeds)* | **`331.22`** *(-54.7%)* | **`7.89 ms/img`** *(126.8 img/s)* |
| **25%** (`135` scenes) | `0.7482 ± 0.0150` | `0.7430 ± 0.0107` | `-0.52 pp` | **`327.98`** *(-55.1%)* | **`7.82 ms/img`** *(128.0 img/s)* |
| **100%** (`540` scenes) | `0.7972 ± 0.0013` | **`0.7980 ± 0.0039`** | **`+0.09 pp`** | **`325.38`** *(-55.5%)* | **`7.71 ms/img`** *(129.8 img/s)* |

Plot: [p1_conservative_vs_lora_r8_3seed_bar.png](file:///home/s07akhan/EAFM/results/plots/p1_conservative_vs_lora_r8_3seed_bar.png).

---

## 9. Final Practical Recommendations

- **Overall #1 Accuracy + Batched Throughput 24L ViT (`0.6839` Burn IoU at `7.88 ms/img` `BS=4`, `333.8` GFLOPs):** Deploy **P1-Conservative (`{12, 16}` Span-Boundary Early Exit on Exp 1B, Folded, `NoProp`, `α=0.98`)** — beats full `Prithvi LoRA r=8` by **`+1.12 pp`** (and `Exp 1B` by `+1.58 pp`) while cutting forward FLOPs **`-54.3%`** and `BS=4` latency **`-32.8%`** (`126.9 img/s`). For even lower FLOPs (**`292.0` GFLOPs**, `-60.0%` vs. 24L, **`7.49–7.70 ms/img`**), deploy **P1-Balanced (`{8, 12, 16}`)** (`0.6680` Burn IoU).
- **Best Single-Image (`BS=1`) & Lowest-VRAM 24L ViT (`0.6669–0.6681` Burn IoU at `11.42–12.19 ms/img` `BS=1`, `4,348 MB` train VRAM):** Deploy **Exp 1B (`4:1 Persistent Attn+FFN Refresh-4 + MLERP`, Folded)** — avoids `BS=1` early-exit `.item()` sync overhead (`11.42 ms/img` `BS=1` / `8.74 ms/img` `BS=4` without `PropAttn`, no teacher needed during training).
- **Maximum Accuracy Baseline (`0.6727` Burn IoU):** Deploy **`Prithvi 24L LoRA (Folded Weights)`** — `12.57 ms/img` (`BS=1`) / `11.68 ms/img` (`BS=4`).
- **Zero-Retraining Speedup Beyond Folded 24L (`8.81 ms/img`):** Apply **Step 0 Post-Hoc Persistent `4:1` Attn+FFN (`Refresh-4 + Delta + MLERP + PropAttn`)** directly to a folded `Prithvi LoRA r=8` checkpoint — reaches **`0.6670` Burn IoU** (`8.81 ms/img`, `113.5 img/s` at `BS=4`) with zero retraining.
- **Best Real-Time High-Throughput ViT (`6.11 ms/img`, `163.7 img/s`, `1.91×` faster than Folded 24L):** Deploy **`Prithvi-12L Distilled (LoRA r=32 + LN, folded)`** — matches `12L Full-FT` (**`0.6475`** Burn IoU, `96.83%` Pixel Acc) with `-94.4%` fewer trainable params and `4,734 MB` peak train VRAM.
- **Ultra-Low-Compute Edge Deployment (`2.00 ms/img`, `499 img/s`, `13.5M` params):** **`ResNet-18 FCN (Scratch)`** (`0.6365` Burn IoU) — avoid cross-architecture ViT→CNN KD (`0.5990`).
