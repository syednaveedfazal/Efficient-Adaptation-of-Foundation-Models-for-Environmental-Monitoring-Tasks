# Experiment Summary: `P1-Conservative` (`{12, 16}` Span-Boundary Token Early Exit on `Exp 1B` + Knowledge Distillation)

> **Model Identifier:** `prithvi_fcn_sata_exp1b_ee_b12_16` (**Rank #1 Overall** on the `10%` HLS Burn Scars Pareto Frontier)  
> **Config:** [configs/sata_topolora/sata_exp1b_ee_b12_16.yaml](file:///home/s07akhan/EAFM/configs/sata_topolora/sata_exp1b_ee_b12_16.yaml)  
> **Primary Benchmark:** `HLS Burn Scars` (`6` bands, `512 × 512`, `2` classes), `10%` label budget ([split_010pct.json](file:///home/s07akhan/EAFM/data/splits/seed_42/split_010pct.json): `54` train / `264` val scenes, `seed=42`)  
> **Hardware & Profiling:** `NVIDIA A40` (`48 GB`), `FP16 AMP` (`16-mixed`), real validation-scene `2×MAC` GFLOPs (`FlopCounterMode` across 100 scenes) & CUDA-event `BS=1`/`BS=4` timing ([scripts/eval_p1_ee.py](file:///home/s07akhan/EAFM/scripts/eval_p1_ee.py))

---

## 1. Executive Summary

**P1-Conservative (`{12, 16}`)** stacks input-adaptive, span-boundary token early exit directly onto **Exp 1B** (`4:1` persistent Attn+FFN `SATA` + `MLERP` + `Delta` unmerging + unfrozen Attn LoRA) using **`DoViT` full-grid reconstruction $\mathcal{R}$**, **`SpatialAuxExitHead`**, **`CBT` asymmetric class thresholds**, **`DToP` top-$k=5$ context retention**, **uniform-batch compaction**, and **24L LoRA self/teacher distillation**.

It simultaneously breaks **both** the accuracy ceiling and latency bar of every prior 24-layer model in EAFM:

| Metric | P1-Conservative (`Folded, NoProp, α=0.98`) | P1-Conservative (`Folded, PropAttn, α=0.98`) | vs. `Prithvi 24L LoRA (Folded)` (`0.6727`) | vs. `Exp 1B Step 3` (`0.6681`) |
|---|---:|---:|---:|---:|
| **Burn-Scar IoU (Lightning Val)** ↑ | **`0.6839*`** | **`0.6839`** (`0.683922`) | **`+1.12 pp`** | **`+1.58 pp`** |
| **Mean IoU (Lightning Val)** ↑ | **`0.8257*`** | **`0.8257`** (`0.825733`) | **`+0.79 pp`** | **`+0.86 pp`** |
| **Pixel Accuracy (Lightning Val)** ↑ | **`97.09%*`** | **`97.09%`** (`97.0853%`) | **`+0.40 pp`** | **`+0.14 pp`** |
| **Pooled 264-Scene Burn IoU (`eval_p1_ee.py`)** ↑ | **`0.7239`** | **`0.7246`** | — | — |
| **Real 100-Scene `2×MAC` Fwd GFLOPs** ↓ | **`333.79`** (`321.17` enc) | `334.35` (`321.78` enc) | **`-54.3%`** (`730.41`) | **`-25.0%`** (`444.83`) |
| **`BS=4` Latency (`ms/img`) & Thru.** ↓ / ↑ | **`7.88 ms`** (`126.9 img/s`) | `8.09 ms` (`123.6 img/s`) | **`-32.8%` (`1.49×`)** (`11.73 ms`) | **`-12.4%`** (`9.00 ms`) |
| **Trainable / Folded Total Params** | `6.57M` (`2.12%`) / `307.31M` | `6.57M` (`2.12%`) / `307.31M` | `+1.06M` train | `+0.54M` train |
| **Peak Train VRAM / Train Time** | `6,225 MB` *(incl. 24L teacher)* / `435.89 s` | `6,225 MB` / `435.89 s` | `+196 MB` | `+1,877 MB` *(teacher)* |

*(Note: `0.6839` / `0.8257` / `97.09%` are Lightning batch-mean validation metrics from [prithvi_fcn_sata_exp1b_ee_b12_16_seed_42_split_010pct.json](file:///home/s07akhan/EAFM/results/metrics/prithvi_fcn_sata_exp1b_ee_b12_16_seed_42_split_010pct.json); `0.7239` / `0.7246` are global confusion-matrix micro-IoU over all 264 scenes from [p1_ee_b12_16_eval.json](file:///home/s07akhan/EAFM/results/sata_topolora/p1_ee_b12_16_eval.json).)*

---

## 2. Motivation: Fixing `SCOPE Stage-3` & Going Beyond `Exp 1B`

1. **Why `Exp 1B` Alone Still Left Compute on the Table:** `Exp 1B` statically keeps `449` merged tokens in every block `8–23` regardless of whether a tile is `100%` uniform unburned land or dense burn scar (`444.83` GFLOPs, `8.74–9.00 ms/img`).
2. **Why Prior `SCOPE Stage-3` Early Exit (`scope` branch) Failed:**
   * **Weak linear probes (`nn.Linear(1024, 2)`):** Scored only `0.2942` (`Probe-8`) / `0.5013` (`Probe-16`) vs. `0.6880` FCN decoder; overwriting `16×16` pixels with probe constants lost `-2.62 pp`.
   * **Untrained FCN Block-24 mismatch (`-5.15 pp`):** Tokens never exited during training, so passing Block-8/16 features into `PrithviFCNDecoder` dropped Burn IoU `0.6880 → 0.6365`.
   * **Batch-coupled lockstep (`should_exit.all(dim=0)`):** Throttled `BS=4` Block-8 exits from `53.6% → 12.4%` (`8.3%` in `combo_strong`).
   * **Symmetric gating + val leakage:** Treated majority unburned and minority burn boundaries identically, losing burn-scar recall despite `98.5%` exited pixel accuracy.

---

## 3. End-to-End Architecture & Mechanics

Implemented in [src/models/sata_topolora.py](file:///home/s07akhan/EAFM/src/models/sata_topolora.py) (`PrithviFCNSataTopoLoRASegmentor`, `SpatialAuxExitHead`, `_select_uniform_active_tokens`, `calibrate_cbt_thresholds`, `forward_features_persistent_sata`):

### 3.1 Backbone, Span Layout & Full-Grid Buffer `x_grid`
* **Blocks `0–7` (Unmerged):** All `1,025` tokens (`32×32` spatial + `1` `[CLS]`) traverse Blocks `0–7` natively.
* **Persistent `Refresh-4` Spans (`[8..11], [12..15], [16..19], [20..23]`):**
  * **Span `[8..11]`:** Runs full `Exp 1B` without exiting (`1,024` spatial tokens → `Set B=256` + `Set A 4:1=192` + `CLS=1` = **`449` tokens**). This deliberate **Block-12 first exit (`{12, 16}`)** lets all patches develop high-quality features through 12 layers before halting.
  * **Exit Boundaries `i ∈ {12, 16}` (`exit_blocks=(12, 16)`):** Maintain a persistent `(B, 1025, 1024)` spatial grid **`x_grid`** (`DoViT` Token Reconstruction $\mathcal{R}$). Exited tokens freeze inside `x_grid` at their exit-block state while active tokens (`active_idx` of shape `(B, K_keep)`) continue through later spans and scatter their `delta`-unmerged updates back into `x_grid`.
  * **Why `compute_morans_i` Always Sees `32×32`:** `compute_morans_i` runs on the full `(B, 1024, 1024)` `x_grid[:, 1:, :].detach()` so even halted background neighbors still define accurate `3×3` Moore boundary gradients for remaining active tokens.

### 3.2 `SpatialAuxExitHead` (`~267k` Params Each)
Attached at Blocks `12` and `16` ([sata_topolora.py:280-307](file:///home/s07akhan/EAFM/src/models/sata_topolora.py#L280-L307)):
$$\text{x\_grid}[:, 1:, :] \xrightarrow{\text{LayerNorm}(1024)} \text{Conv}_{1\times 1}(1024\!\to\!256) \to \text{BN} \to \text{GELU} \to \text{DWConv}_{3\times 3}(256) \to \text{BN} \to \text{GELU} \to \text{Conv}_{1\times 1}(256\!\to\!2)$$
* Fixes `SCOPE`'s `0.2942` linear probe weakness by giving each intermediate exit LayerNorm stabilization and local `3×3` spatial context at `<1%` of one ViT block's FLOPs.

### 3.3 `CBT` Asymmetric Calibration + `DToP` Top-$k$ Context Guard
Inside `_select_uniform_active_tokens` ([sata_topolora.py:310-387](file:///home/s07akhan/EAFM/src/models/sata_topolora.py#L310-L387)):
1. **`CBT` Class Thresholds (`calibrate_cbt_thresholds`):** Calibrated **post-hoc strictly on the `54` training scenes** via `CBT` Eqs. 1–3 (`top1 - top2` confidence margin per class across exits, inversely mapped into $[\alpha, \beta]$). For imbalanced binary burn scars, background receives $T_0 = \alpha$ (default `0.94` train; optimal **`0.98` eval**) while minority burn scars automatically receive **$T_1 = \beta = 0.998$**, preventing premature exits on fire boundaries.
2. **`DToP` Per-Class Top-$k$ Context Retention (`top_k_context=5`):** Protects the top-`5` highest-confidence alive tokens per predicted class per image from exiting (`~top_k_protect`), guaranteeing background keys/values remain in self-attention through Block 24 even on near-empty scenes.

### 3.4 Uniform-Batch Compaction + Proportional `SATA` Scaling
* **Batch Compaction (`DoViT` Style):** Instead of `should_exit.all(dim=0)`, computes uniform batch keep count `K_keep = int(n_new_alive.float().mean().round().clamp(min=min_k))` (`min_k = 256` at train, `128` at eval) and ranks tokens using class-safe disjoint priority bands:
  * Predicted burn scar tokens (`pred_cls >= 1`): **`+10.0`** bonus *(never truncated by `BS=4` mean rounding)*
  * `DToP` top-$k$ protected tokens: **`+5.0`** bonus
  * Boundary/heterogeneous alive background: `2.0 + (3.0 - s_full).clamp(0.1, 4.5)`
  * Newly exited tokens (only selected if `K_keep > n_new_alive[b]`): `-p_max`
* **Proportional Set B Scaling:** Active tokens (`K_keep`) are compressed *again* by `Exp 1B` `4:1` SATA + `MLERP`:
  $$\text{keep\_B\_active} = \min\!\big(K_{\text{keep}},\ \max(64,\ \text{round}(0.25 \cdot K_{\text{keep}}))\big)$$
  For example, at `α=0.98 NoProp` (`K_keep = 230.1` at Blk 12, `173.1` at Blk 16), the ViT executes on roughly `~100–120` merged tokens in Blocks `12–23` instead of `449`!
* **Out-of-Place Reconstruction & Delta Unmerge:** `x_grid` updates via `torch.scatter(x_grid[:, 1:, :], 1, active_exp, x_act_out)` before `SpatialConvAdapter` → `PrithviFCNDecoder`.

---

## 4. Training Setup, Loss Function & Convergence

Config: [sata_exp1b_ee_b12_16.yaml](file:///home/s07akhan/EAFM/configs/sata_topolora/sata_exp1b_ee_b12_16.yaml); Lightning hooks in [src/training/module.py:157-175](file:///home/s07akhan/EAFM/src/training/module.py#L157-L175); SLURM log: [slurm_p1_s1_311802.log](file:///home/s07akhan/EAFM/results/sata_topolora/slurm_p1_s1_311802.log):

* **Unfrozen LoRA + Adapter + Aux Heads:** LoRA `r=8, alpha=8` on `["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]` + `SpatialConvAdapter` + `PrithviFCNDecoder` + `2 × SpatialAuxExitHead` = **`6,571,783` trainable (`2.12%` of `310.46M`)**.
* **Dynamic-Exit Training Schedule (`ee_warmup_epochs=5`):** Epochs `0–4` keep all tokens active (`exit_enabled=False`) so `aux_heads` warm up cleanly; from Epoch `5` onward, dynamic token exiting activates (`train_min_keep_tokens=256`) so `Blocks 12–23`, `SpatialConvAdapter`, and `PrithviFCNDecoder` co-adapt to mixed-depth $\mathcal{R}$ grids.
* **Total Loss (`SegmentationModule`):**
  $$\mathcal{L} = \mathcal{L}_{\text{CE+Dice}}(p^s, y) + 0.5 \cdot \frac{1}{2}\sum_{m \in \{12, 16\}} \mathcal{L}_{\text{CE+Dice}}(\mathcal{U}(p^m), y) + 0.4 \cdot \mathrm{KL}_{T=2.0}(p^s, p^t) + 0.25 \cdot \mathrm{MSE}(F_{\text{spatial}}^s, F_{\text{spatial}}^t)$$
  distilled against frozen `Prithvi LoRA r=8` teacher (`epoch=65-val/burn_iou=0.6792.ckpt`).
* **Optimizer & Convergence:** `AdamW` (`lr=2e-4, wd=1e-2`), `CosineAnnealingLR`, `BS=4`, `16-mixed` AMP. Converged to **best checkpoint at Epoch `28` (`0.6844` fit / `0.6839` final validate)** and early-stopped at Epoch `43` in **`435.89 s` (`~7.3 min`)**, peaking at `6,224.53 MB` allocated VRAM (`6,520 MB` reserved, including the frozen 24L teacher).

| Epoch | `val/burn_iou` ↑ | `val/mean_iou` ↑ | `val/pixel_accuracy` ↑ | `val/loss` ↓ | Note |
|---:|---:|---:|---:|---:|---|
| `0` | `0.4296` | `0.6804` | `93.72%` | `0.3124` | Warmup (`exit_enabled=False`) |
| `4` | `0.5225` | `0.7360` | `95.46%` | `0.2554` | Final warmup epoch |
| `5` | `0.5537` | `0.7516` | `95.45%` | `0.2380` | Dynamic EE enabled |
| `10` | `0.6346` | `0.7976` | `96.47%` | `0.1968` | Exceeds `12L` (`0.6475`) trajectory |
| `20` | `0.6524` | `0.8088` | `96.87%` | `0.2302` | Passes FFN-only `Refresh-4` |
| **`28` (Best)** | **`0.6844`** | **`0.8260`** | **`97.09%`** | **`0.1955`** | **Best ckpt (`epoch=28`)** |
| **Final Eval** | **`0.6839`** | **`0.8257`** | **`97.09%`** | **`0.1957`** | `bg_iou=0.9675`, `burn_dice=0.7961`, `prec=81.59%`, `rec=80.99%` |

---

## 5. Post-Hoc `CBT` Threshold Sweep, Ablations & Scene Stratification ([p1_ee_b12_16_eval.json](file:///home/s07akhan/EAFM/results/sata_topolora/p1_ee_b12_16_eval.json))

All rows below use the **exact folded `epoch=28` deployment weights** (`fold_lora_for_inference()`, `307.31M` total params) on NVIDIA A40 (`FP16 AMP`). Metrics in this table are global micro-metrics pooled across all `264` validation scenes:

### 5.1 Operating Points (`CBT α`, `PropAttn` vs. `NoProp`, `top_k`, `BS=4` Compaction)

| Operating Point (`beta=0.998`) | Pooled Burn IoU ↑ | Pooled Mean IoU ↑ | Pooled Pixel Acc ↑ | Avg `K_keep` (`12 → 16`) | Enc / Real `2×MAC` GFLOPs | `BS=4` Mean (`ms/img`) | `BS=4` Thru. (`img/s`) | `BS=1` Mean (`ms/img`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `exit_off` (`PropAttn`, no EE) | `0.7058` | `0.8352` | `96.74%` | `1024 → 1024` | `434.79 / 445.91` | `9.000` | `111.11` | — |
| `alpha=0.88, topk=5, PropAttn` | `0.7194` | `0.8439` | `97.07%` | `163.7 → 153.0` | `317.40 / 330.49` | `8.069` | `123.94` | `18.044` |
| `alpha=0.92, topk=5, PropAttn` | `0.7210` | `0.8447` | `97.08%` | `169.3 → 155.1` | `317.75 / 330.92` | `8.065` | `123.99` | `17.930` |
| `alpha=0.94, topk=5, PropAttn` | `0.7208` | `0.8446` | `97.08%` | `175.1 → 157.4` | `318.14 / 331.28` | `8.088` | `123.64` | `17.901` |
| `alpha=0.96, topk=5, PropAttn` | `0.7227` | `0.8456` | `97.10%` | `187.1 → 161.4` | `318.90 / 332.01` | `8.084` | `123.70` | `17.905` |
| `alpha=0.98, topk=5, PropAttn` | **`0.7246`** | **`0.8466`** | `97.10%` | `237.3 → 177.1` | `321.78 / 334.35` | `8.094` | `123.56` | **`15.023`** |
| `alpha=0.98, topk=0, PropAttn` | `0.7242` | `0.8464` | `97.09%` | `232.0 → 173.8` | `321.38 / 333.91` | — | — | — |
| **`alpha=0.98, topk=5, NoProp` ★** | **`0.7239`** | **`0.8463`** | **`97.11%`** | **`230.1 → 173.1`** | **`321.17 / 333.79`** | **`7.881`** *(med `7.878`)* | **`126.89`** | `16.956` |
| `BS=4 eval (mean, Prop, α=0.98)` | `0.7181` | `0.8431` | `97.05%` | `229.0 → 145.3` | `318.37 / —` | `8.084` | `123.70` | — |
| `BS=4 eval (max, Prop, α=0.98)` | `0.7213` | `0.8446` | `97.04%` | `397.6 → 300.7` | `338.13 / —` | `8.259` | `121.08` | — |

### 5.2 Scene-Complexity Stratification (`alpha=0.98, topk=5, NoProp`, 264 Scenes)

| Burn-Scar Area Bin | Scenes | Pooled Burn IoU ↑ | Burn Recall ↑ | Burn Precision ↑ | Avg Final `K_keep` (Blk 16) | Tokens Exited (%) |
|---|---:|---:|---:|---:|---:|---:|
| **`< 2%` (Sparse / Near-Empty)** | `50` | `0.5643` | `81.40%` | `64.77%` | `140.5` | **`86.3%`** |
| **`2–5%` (Small / Fragmented)** | `109` | `0.6687` | `83.08%` | `77.42%` | `136.7` | **`86.6%`** |
| **`5–15%` (Moderate)** | `72` | `0.7044` | `86.17%` | `79.42%` | `173.1` | **`83.1%`** |
| **`> 15%` (Large / Dense Scars)** | `33` | `0.7621` | `80.79%` | `93.08%` | **`342.4`** | **`66.6%`** |

---

## 6. Key Takeaways & Caveats

1. **Why P1-Conservative Beats Full Unmerged `24L LoRA` (`0.6839` vs. `0.6727`) While Saving `-54.3%` GFLOPs:** Turning EE **on** actually improves pooled Burn IoU (`0.7058` `exit_off` → `0.7239` / `0.7246`, **`+1.81 to +1.88 pp`**) because halting settled unburned patches at Blocks `12` and `16` stops noisy late-layer feature drift, while **`DoViT` $\mathcal{R}$ + `DToP` `top_k=5` + `CBT` ($\beta=0.998$) + `24L` KD (`0.4 KL + 0.25 feat_mse`)** lets the deeper blocks specialize on ambiguous burn boundaries.
2. **Adaptive Allocation Works as Intended:** Near-empty/sparse scenes (`<5%` burn area) exit `~86.5%` of spatial tokens (`~137–141` kept), while scar-dense tiles (`>15%`) dynamically retain **`2.5×` more tokens (`342.4`)** through Block 24.
3. **`BS=4` Winner vs. `BS=1` & `1%` Regime Caveats:**
   * At **`BS=4`**, disabling float `attn_mask` (`NoProp`) hits **`7.88 ms/img` (`126.9 img/s`)** cleanly (`333.79` GFLOPs). However, at **`BS=1`**, `Exp 1B` without EE (`11.42 ms/img`) remains faster than `P1-Conservative` (`15.02–16.96 ms/img` `BS=1`) because the `BS=1` early-exit `.item()` host sync + aux heads are not amortized across 4 images.
   * On the extreme **`1%` split** (`5` training scenes, [001pct JSON](file:///home/s07akhan/EAFM/results/metrics/prithvi_fcn_sata_exp1b_ee_b12_16_seed_42_split_001pct.json)), `P1-Conservative` drops to **`0.4145` Burn IoU** (`0.6624` Mean IoU) vs. `Exp 1B Step 2`'s `0.4651`—confirming that training two conv exit heads + online KD benefits from `≥ 10%` (`54+` scenes), whereas `Exp 1B` without EE is stronger in the `5`-scene regime.
