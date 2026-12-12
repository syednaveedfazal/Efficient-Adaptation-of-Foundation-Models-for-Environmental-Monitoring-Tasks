# Implementation Plan: Content-aware Token Sharing (CTS) Competitor on Prithvi-EO-2.0-300M

**Reference Paper:** *Content-aware Token Sharing for Efficient Semantic Segmentation with Vision Transformers* (Chenyang Lu, Daan de Geus, Gijs Dubbelman — CVPR 2023, `arXiv:2306.02095v1`)  
**Local PDF:** `research_p/Token Dropping  Merging/Content-aware Token Sharing for Efficient Semantic Segmentation with Vision Transformers.pdf`  
**Target Codebase:** `/home/s07akhan/EAFM` (`Prithvi-EO-2.0-300M` + `PrithviFCNDecoder` on `HLS Burn Scars`)

---

## 1. Objective & Fair Comparison Protocol

The goal is to implement **CTS (CVPR 2023)** as an explicit, peer-reviewed, segmentation-native competitor and benchmark it **head-to-head** against our methods (`Exp 1B` MLERP and `P1-Conservative {12, 16}`) on the **exact same backbone, dataset, training recipe, and NVIDIA A40 GPU**.

### Strict Apples-to-Apples Rules
| Axis | Shared Setting Across Baseline, CTS, Exp 1B, and P1 |
| :--- | :--- |
| **Backbone** | `Prithvi-EO-2.0-300M` (`24L`, `embed_dim=1024`, `patch_size=(1,16,16)`, `in_chans=6`) |
| **Decoder** | `PrithviFCNDecoder` (`in_channels=1024`, `num_classes=2`, `32×32 → 512×512`) |
| **Adaptation** | PEFT LoRA (`r=8`, `alpha=8`, `target_modules=["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]`) |
| **Dataset & Splits** | `HLS Burn Scars` (`512×512`, 6-band z-scored, `training` `n=540`, `val_scenes.json` `n=264`) |
| **Loss & Optimizer** | `0.5 CE (weights=[1.0, 8.0]) + 0.5 Dice`, AdamW (`lr=2e-4`, `wd=0.01`), `batch_size=4`, `16-mixed`, `seed=42` |
| **Inference Timing** | LoRA weights **folded**, NVIDIA A40, FP16 AMP, `warmup=20`, `iters=100`, `cuda.Event` sync, `BS=1` & `BS=4` |
| **Overhead Accounting** | **End-to-end:** `PolicyNet + t_s + 24L Prithvi + t_u + PrithviFCNDecoder` timed together |
| **FLOPs** | Uniform `2×MAC` forward GFLOPs via PyTorch `FlopCounterMode` (`scripts/benchmark_latency.py`) |

---

## 2. Verified Dataset & Model Compatibility

Verified directly on `/home/s07akhan/EAFM` (`timm 1.0.30` in conda env `p29`):

1. **Exact Grid Divisibility:** `512×512` input with `16×16` ViT patches gives `32×32 = 1,024` patches, which partition cleanly into **`16×16 = 256` superpatches** (`2×2` patches = `32×32` pixels each). `EfficientNet-Lite0` has a native output stride of `32`, directly producing `(B, C, 16, 16)` with zero cropping or padding hacks.
2. **Binary Masks (`src/datasets/burn_scar.py`):** Missing pixels (`-1`) are already mapped to `0`, leaving clean binary `{0, 1}` masks. A `32×32` superpatch is single-class iff `sp.min() == sp.max()`.
3. **Empirical HLS Superpatch Uniformity (cf. CTS Fig. 2):**
   * **Training (`n=540`):** **88.8% mean** (`91.8%` median, `58.6%` min, `76.6%` p10) of `32×32` superpatches contain a single class.
   * **Validation (`n=264`):** **90.3% mean** (`92.6%` median, `64.8%` min, `81.0%` p10) of `32×32` superpatches contain a single class.
   * This is *higher* than ADE20K (~25–40%) and Cityscapes (~50%) in CTS Fig. 2, confirming CTS is a genuinely strong, non-strawman competitor on HLS Burn Scars.
4. **Decoder Alignment:** `PrithviFCNDecoder` consumes only the final block's `(B, 1024, 32, 32)` spatial feature map (`feats[23]`), matching **CTS Figure 3b / Equation 2** (`O = g(t_u(L', P))`) verbatim.
5. **PolicyNet Availability:** `efficientnet_lite0` is confirmed available in `timm 1.0.30` and supports `in_chans=6` natively.

---

## 3. Architecture & Technical Specification

Following **CTS Section 3.2–3.3, Figure 3b, Equation 2, and Appendix A.1**, CTS wraps `PrithviViT` without modifying any of its 24 Transformer blocks.

```text
Input x (B, 6, 512, 512)
   │
   ├──► CTSPolicyNet (EfficientNet-Lite0, in_chans=6, stride 32)
   │        └──► policy logits (B, 2, 16, 16) ──► single-class prob (B, 256)
   │                                                 └──► Top-S indices (B, S)
   │
   ├──► Token Sharing t_s(x, P):
   │        ├─ Fine branch:   patch_embed(x)               → (B, 1024, 1024) + pos_embed_fine
   │        ├─ Shared branch: patch_embed(bilinear_256(x)) → (B,  256, 1024) + avgpool2x2(pos_embed_fine)
   │        └─ Gather: S shared tokens + 4*(256-S) unshared fine tokens
   │                   → M = 1024 - 3S spatial tokens, prepend [CLS] → (B, M+1, 1024)
   │
   ├──► Prithvi-EO-2.0-300M (24 unmodified Transformer blocks + LoRA r=8) + final norm
   │        └──► output tokens (B, M+1, 1024) ──► drop [CLS] → (B, M, 1024)
   │
   ├──► Token Unsharing t_u(L', P):
   │        └─ Scatter unshared fine tokens back to their 4*(256-S) grid slots;
   │           expand/unshare each of the S shared tokens back to its 2×2 fine grid slots
   │           → L_spat (B, 1024, 32, 32)
   │
   └──► PrithviFCNDecoder(L_spat) → logits (B, 2, 512, 512)
```

### 3.1 `CTSPolicyNet` (Stage 1 — Trained Separately)
* **Backbone:** `timm.create_model("efficientnet_lite0", pretrained=True, in_chans=6, features_only=True, out_indices=(-1,))`.
  * Output feature map at `512×512` input has shape `(B, 320, 16, 16)`.
* **Head:** `nn.Conv2d(320, 2, kernel_size=1)` → logits `(B, 2, 16, 16)` where channel `1` = single-class superpatch, channel `0` = multi-class (boundary) superpatch.
* **Ground-Truth Label Generator (from `mask` of shape `(B, 512, 512)`):**
  ```python
  # Reshape (B, 512, 512) -> (B, 16, 32, 16, 32) -> (B, 16, 16, 1024)
  sp = mask.view(B, 16, 32, 16, 32).permute(0, 1, 3, 2, 4).reshape(B, 16, 16, 1024)
  target = (sp.min(dim=-1).values == sp.max(dim=-1).values).long()  # (B, 16, 16) in {0, 1}
  ```
* **Loss:** Standard `CrossEntropyLoss` (matching CTS Sec. 3.3). Optionally evaluate class-balanced weighting only if boundary recall is weak, but default to exact CTS unweighted CE first.
* **Training Budget (adapted for HLS `n=540`):**
  * CTS trained for 50k steps on ADE20K (20k images). On 540 HLS scenes, 50k steps would massively overfit.
  * Use `AdamW(lr=1e-4, weight_decay=1e-3)`, `batch_size=8`, `max_epochs=40`, cosine LR decay, random horizontal/vertical flips + 90° rotations (safe for satellite patches), and save best checkpoint by **validation policy precision at `S=156` (and `S=103`)** (CTS Table 2 metric).

### 3.2 Vectorized Token Sharing `t_s` & Unsharing `t_u` (Zero Python Loops)
To ensure CTS achieves maximum GPU speed with zero artificial Python overhead:
1. **Superpatch Ordering:** Reshape the `32×32` fine token grid `(B, 32, 32, D)` into superpatch-grouped layout `(B, 256, 4, D)` where each superpatch `p ∈ {0..255}` owns its `2×2` fine tokens `[(2r, 2c), (2r, 2c+1), (2r+1, 2c), (2r+1, 2c+1)]`.
2. **Positional Embedding Sharing:**
   * Extract `pos_fine = pos_embed[:, 1:, :]` → `(1, 32, 32, D)` → `(1, 256, 4, D)`.
   * Compute `pos_shared = pos_fine.mean(dim=2)` → `(1, 256, D)` (exact spatial center of the `2×2` superpatch).
3. **Dual-Scale Patch Projection (matching CTS Sec. 3.2):**
   * `tok_fine = encoder.patch_embed(x.unsqueeze(2))` → `(B, 1024, D)` → add `pos_fine` → `(B, 256, 4, D)`.
   * `x_down = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)`.
   * `tok_shared = encoder.patch_embed(x_down.unsqueeze(2))` → `(B, 256, D)` → add `pos_shared`.
   * *(Note: `PrithviViT.patch_embed` uses a single `Conv3d(6, 1024, kernel_size=(1,16,16), stride=(1,16,16))`, so passing `(B, 6, 1, 256, 256)` automatically yields `16×16 = 256` tokens using the exact same pretrained patch projection weights!)*
4. **Top-`S` Partitioning (`torch.topk` / `torch.argsort`):**
   * Policy scores `score = softmax(policy_logits, dim=1)[:, 1].flatten(1)` → `(B, 256)`.
   * `order = torch.argsort(score, dim=1, descending=True)` → `(B, 256)`.
   * `shared_idx = order[:, :S]` (`(B, S)`), `unshared_idx = order[:, S:]` (`(B, 256 - S)`).
   * Gather `S` shared tokens `(B, S, D)` and `256 - S` unshared superpatches `(B, 256 - S, 4, D)` → flatten to `(B, 4*(256-S), D)`.
   * Concatenate → `(B, M, D)` where `M = S + 4*(256 - S) = 1024 - 3S`.
   * Prepend `cls_token + pos_embed[:, :1, :]` → `(B, M + 1, D)`.
5. **Unsharing `t_u` (After Block 23 + `encoder.norm`):**
   * Strip `[CLS]` → `out_shared = y[:, :S, :]` (`(B, S, D)`) and `out_unshared = y[:, S:, :].view(B, 256 - S, 4, D)`.
   * Expand each shared token to its `2×2` block: `out_shared_2x2 = out_shared.unsqueeze(2).expand(-1, -1, 4, -1)` (for a `1×1 → 2×2` single-token upsample, bilinear interpolation of a single vector equals repeating it across the `2×2` slots; alternatively, scatter to a `16×16` grid and apply `F.interpolate(..., scale_factor=2, mode="bilinear", align_corners=False)` for the shared mask, matching CTS Sec. 3.2 — we should support `unshare_mode="bilinear"` as default and `"repeat"` as fast ablation and verify which gives better IoU/latency).
   * Scatter both sets back into `(B, 256, 4, D)` via `scatter_`, reshape `(B, 16, 16, 2, 2, D) → (B, D, 32, 32)`, and feed into `PrithviFCNDecoder`.
6. **LoRA Folding (`fold_lora_for_inference()`):**
   * Merge PEFT LoRA weights (`B @ A * scaling`) directly into the base `nn.Linear` weights inside `self.encoder.blocks`, identical to `PrithviFCNSataTopoLoRASegmentor.fold_lora_for_inference()`, so zero PEFT wrapper overhead remains during latency benchmarking.

---

## 4. Operating Points (`S` Sweep)

We select **3 CTS operating points** spanning CTS's paper default through our exact `Exp 1B` and `P1-Conservative` compute regimes:

| Config Name | Shared Superpatches `S` | Active Tokens `M = 1024 - 3S` | Token Reduction | Target Comparison |
| :--- | :---: | :---: | :---: | :--- |
| **`CTS-30%`** | `103` | `715` | `30.2%` | CTS paper default (Table 1 / Table 6) |
| **`CTS-46%`** | `156` | `556` | `45.7%` | Matches `Exp 1B` (~`445 GFLOPs`, `8.74 ms/img` BS=4) |
| **`CTS-56%`** | `192` | `448` | `56.3%` | Matches `P1-Conservative` (~`334 GFLOPs`, `7.88 ms/img` BS=4) |
| **`CTS-66%`** *(optional)* | `224` | `352` | `65.6%` | Aggressive regime (tests HLS `90%` single-class ceiling) |

*(Optional sanity ablation: `CTS-46% (Random)` — replaces `CTSPolicyNet` with random superpatch selection per CTS Table 1, verifying PolicyNet's contribution on HLS.)*

---

## 5. Exact File Plan

### New Files to Create
1. **`src/models/cts_prithvi.py`**
   * `CTSPolicyNet(in_chans=6, arch="efficientnet_lite0", pretrained=True)`
   * `PrithviFCNCTSSegmentor(weights_path, policy_ckpt_path, num_shared_superpatches, num_classes=2, adaptation="lora", lora_rank=8, lora_alpha=8, unshare_mode="bilinear", random_policy=False, freeze_policy=True, randomized=False)`
   * `fold_lora_for_inference()` method matching `sata_topolora.py`
   * `forward_with_stage_timings()` helper or clean submodules (`self.policy_net`, `self.encoder`, `self.decoder`) for itemized latency breakdown.
2. **`scripts/train_cts_policy.py`**
   * Stage-1 standalone PyTorch script to train `CTSPolicyNet` on `HLS Burn Scars` (`training` split `n=540`), validate on `val_scenes.json` (`n=264`), compute policy precision at `S ∈ {103, 156, 192, 224}`, and save:
     * `results/checkpoints/cts/policy_efficientnet_lite0.pt`
     * `results/cts/policy_eval.json`
3. **`configs/cts/prithvi_fcn_cts_30.yaml`**, **`configs/cts/prithvi_fcn_cts_46.yaml`**, **`configs/cts/prithvi_fcn_cts_56.yaml`**
   * Standard EAFM YAML configs compatible with existing `scripts/train.py`, mirroring `configs/sata_topolora/sata_exp1b_ee_b12_16_nokd.yaml` (`val_scenes.json`, `batch_size=4`, `lr=2e-4`, `wd=0.01`, `CE 0.5 + Dice 0.5`, `class_weights=[1.0, 8.0]`, `max_epochs=100`, `patience=15`, `precision=16-mixed`, `seed=42`).
4. **`tests/test_cts_prithvi.py`**
   * Unit tests verifying:
     * Exact token counts `M = 1024 - 3S` for `S ∈ {0, 103, 156, 192, 256}`
     * `S=0` numerical equivalence with standard `PrithviFCNSegmentor`
     * Output logit shape `(B, 2, 512, 512)` and finite gradients through `encoder` (LoRA) and `decoder` (with `policy_net` frozen)
     * `fold_lora_for_inference()` numerical equivalence (`max_abs_diff < 1e-4`)
     * `FlopCounterMode` compatibility (zero trace errors)

### Existing Files to Update (Minimal, Non-Breaking Edits)
1. **`src/models/registry.py`** — Import `PrithviFCNCTSSegmentor` and register `"prithvi_fcn_cts"`.
2. **`scripts/benchmark_latency.py`** — Add folded `CTS-30%`, `CTS-46%`, and `CTS-56%` entries to `build_benchmark_models()` and record an itemized CTS breakdown (`policy_net_ms`, `token_share_ms`, `vit_24l_ms`, `token_unshare_ms`, `decoder_ms`) alongside our existing models.

---

## 6. Step-by-Step Execution & Verification Gates

### Step 0 — Implement Core Module & Run Unit Tests
* Implement `src/models/cts_prithvi.py` and register `"prithvi_fcn_cts"` in `src/models/registry.py`.
* Run `pytest tests/test_cts_prithvi.py` in conda env `p29`.
* **Gate:** All shape, `S=0` equivalence, gradient flow, LoRA folding, and `FlopCounterMode` tests pass.

### Step 1 — Train & Evaluate CTS PolicyNet (Stage 1)
* Run `scripts/train_cts_policy.py` on GPU (estimated ~2–4 minutes on NVIDIA A40).
* **Gate:** Validation policy precision at `S=103` and `S=156` is **> 85%** (vs. random baseline ~`90.3%` mean single-class rate — verify PolicyNet beats random selection cleanly on boundary-heavy scenes, i.e., bottom 25% of val scenes!).

### Step 2 — Train CTS Segmentation Models (Stage 2)
* Run existing `scripts/train.py` for each operating point (with `CTSPolicyNet` frozen, per CTS Sec. 4.3):
  * `python scripts/train.py --config configs/cts/prithvi_fcn_cts_30.yaml`
  * `python scripts/train.py --config configs/cts/prithvi_fcn_cts_46.yaml`
  * `python scripts/train.py --config configs/cts/prithvi_fcn_cts_56.yaml`
* **Gate:** Each run logs `val/burn_iou`, `val/mean_iou`, `val/pixel_acc`, pooled 264-scene Burn IoU, and peak train VRAM in `results/metrics/`.

### Step 3 — End-to-End A40 Latency & GFLOPs Benchmark
* Run `scripts/benchmark_latency.py --output results/cts/latency_benchmark_with_cts.json` on NVIDIA A40 (with LoRA folded for all models).
* Measure and verify:
  * End-to-end `ms/img` and `img/s` at **`BS=1`** and **`BS=4`** (FP16 AMP)
  * Exact `PolicyNet` overhead in `ms/img` (to see how much `EfficientNet-Lite0` costs at `BS=1` vs. `BS=4`)
  * Uniform `2×MAC` forward GFLOPs via `FlopCounterMode`

### Step 4 — Final Head-to-Head Comparison Table
Populate a single unified table comparing all methods on the exact same `HLS Burn Scars` + `NVIDIA A40` benchmark:

| Model / Method | Category | Burn IoU (Val) | GFLOPs (`2×MAC`) | Latency `BS=1` (`ms/img`) | Latency `BS=4` (`ms/img`) | Throughput `BS=4` (`img/s`) | Speedup vs. 24L (`BS=4`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Prithvi 24L LoRA r=8 (Folded)` | Full Baseline | `0.6727` | `730.41` | `12.57` | `11.73` | `85.3` | `1.00×` |
| `Prithvi-12L Distilled` | Static Depth | `0.6475` | `369.23` | `6.54` | `6.04` | `165.6` | `1.94×` |
| `ResNet-18 FCN (Scratch)` | Lightweight CNN | `0.6365` | `56.23` | `2.76` | `2.00` | `499.7` | `5.87×` |
| **`CTS-30%` (CVPR 2023)** | Competitor (Token Sharing) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **`CTS-46%` (CVPR 2023)** | Competitor (Token Sharing) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **`CTS-56%` (CVPR 2023)** | Competitor (Token Sharing) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **`Exp 1B` (Ours: MLERP, Folded)** | Mid-Layer Merging | `0.6669` | `444.83` | `11.42` | `8.74` | `114.4` | `1.34×` |
| **`P1-Conservative` (Ours: MLERP + EE)** | Merging + Early Exit | **`0.6839`** | **`333.79`** | `16.96` | **`7.88`** | **`126.9`** | **`1.49×`** |

---

## 7. Known Pitfalls & Mitigations

1. **PolicyNet Overfitting on 540 Scenes:** Never run CTS's ADE20K 50k-step schedule; cap at 40 epochs with weight decay `1e-3`, flip/rot90 augmentations, and early stopping on validation policy precision.
2. **Pretrained `EfficientNet-Lite0` Download on Compute Nodes:** If SLURM compute nodes lack outbound internet, download `efficientnet_lite0` weights once on the login node (into `~/.cache/huggingface` or `models/pretrained/cts/`) or fall back to CTS's non-pretrained 7-layer small PolicyNet (Appendix A.1) as a documented fallback.
3. **Hidden Overhead Bias:** Always run `PolicyNet` inside `PrithviFCNCTSSegmentor.forward()` during `benchmark_latency.py` (never precompute policies offline), so CTS's real deployment latency is measured honestly.
4. **Protocol Consistency (`val_scenes.json` vs. `val_dev`/`val_test`):** Match `val_scenes.json` to compare directly against the published `Exp 1B` / `P1-Conservative` numbers above; if comparing against `configs/depth_merge/` runs, also evaluate on `val_test.json`.
