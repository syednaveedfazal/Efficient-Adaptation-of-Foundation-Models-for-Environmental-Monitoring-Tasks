# Implementation Plan — P1: Span-Boundary Token Early Exit on Exp 1B (`SATA Attn+FFN + DoViT Reconstruction + DToP Top-k + CBT`)

> **Goal:** Stack input-adaptive, span-boundary token early exit onto EAFM's **Exp 1B** (`4:1` persistent Attn+FFN SATA + MLERP + delta unmerge + unfrozen Attn LoRA) inside `PrithviFCNSataTopoLoRASegmentor`, directly fixing all four failure modes of historical `SCOPE Stage-3` (`scope` branch).
>
> **Targets vs. Measured EAFM Baselines (`10%` HLS Burn Scars, `seed=42`, `NVIDIA A40`, `FP16 AMP`):**
> - **Current Anchors:** `24L LoRA Folded` (`0.6727` Burn IoU, `730.41` GFLOPs, `11.73 ms/img` `BS=4`) | `Exp 1B Step 3` (`0.6681` Burn IoU, `444.83` GFLOPs, `9.00 ms/img` `BS=4`) | `Exp 1B Step 2 NoProp` (`0.6669` IoU, `444.83` GFLOPs, `8.74 ms/img` `BS=4`) | `12L Distilled` (`0.6475` IoU, `369.23` GFLOPs, `6.04 ms/img` `BS=4`).
> - **P1 Go / No-Go Target:** **`≥ 0.662–0.668` Burn IoU** at **`~300–360` avg forward GFLOPs** and **`~6.8–7.8 ms/img` (`BS=4`)**.

---

## 1. Exact Design & Mathematical Formulation

### 1.1 Why Span Boundaries Fix Mid-Span & Batching Conflicts
In [`src/models/sata_topolora.py`](file:///home/s07akhan/EAFM/src/models/sata_topolora.py#L266-L371), `forward_features_persistent_sata` runs Blocks `0..7` unmerged (`1,025` tokens), then runs `4`-block merged spans (`[8..11], [12..15], [16..19], [20..23]`) and already reconstructs the `(B, 1025, 1024)` spatial grid via `unmerge_tokens(..., unmerge_mode="delta")` at every span boundary `i ∈ {8, 12, 16, 20}`.

P1 attaches **lightweight spatial auxiliary heads and token exit gates strictly at span boundaries** (default `exit_blocks = (8, 12, 16)` or conservative `(12, 16)`), keeping a full-resolution spatial buffer `x_grid` (`(B, 1025, 1024)`) updated across spans—this directly implements **`DoViT` Token Reconstruction $\mathcal{R}$**:
1. **Blocks `0..7`:** Standard unmerged execution (`1,025` tokens) → produces `x_grid`.
2. **At each span start $i \in \{8, 12, 16, 20\}$:**
   - **Full-grid Moran's I:** Always run `compute_morans_i(x_grid[:, 1:, :].detach())` on the complete `32×32` `x_grid` so halted background neighbors still contribute valid spatial boundary context in the `3×3` Moore window.
   - **Optional Early-Exit Gate (if $i \in \text{exit\_blocks}$):**
     1. Compute auxiliary spatial logits `aux_logits` `(B, C, 32, 32)` from `x_grid` via `SpatialAuxExitHead` (see §1.2).
     2. Evaluate **asymmetric `CBT` $[\alpha, \beta]$ halting + `DToP` top-$k$ context protection** (see §1.3) to update `alive_mask` `(B, 1024)` and select `active_idx` `(B, K_keep)` via **`DoViT` uniform-batch compaction** (see §1.4).
   - **SATA Routing on Active Subset Only:**
     - Gather `x_active = gather(x_grid[:, 1:, :], active_idx)` `(B, K_keep, 1024)` and `s_active = gather(s_full, active_idx)` `(B, K_keep)`.
     - Scale Set B proportionally to remaining active tokens:
       $$\text{keep\_B\_active} = \min\!\big(K_{\text{keep}},\ \max(\text{min\_keep\_B},\ \text{round}(\text{keep\_B\_ratio} \cdot K_{\text{keep}}))\big)$$
       with `keep_B_ratio = 0.25` (matching `256 / 1024`) and `min_keep_B = 64`.
     - Run `build_sata_routing(...)` on `K_keep` tokens (`N_spatial = K_keep`—works natively with existing [sata_topolora.py:124-126](file:///home/s07akhan/EAFM/src/models/sata_topolora.py#L124-L126) logic), merge `cat([x_cls, x_active])` via `merge_tokens_mlerp` (or `mean`), execute Blocks `[i .. span_end - 1]` on the doubly compressed sequence (`1 + keep_B_active + M_anchors` tokens), `delta`-unmerge back to `(B, 1 + K_keep, 1024)`, and `scatter_` only the active tokens + `[CLS]` back into `x_grid` (`~alive_mask` tokens stay frozen at their exit-depth representation inside `x_grid`).
3. **Final Decoding:** Pass reconstructed `(B, 1024, 32, 32)` `x_grid` into `SpatialConvAdapter` → `PrithviFCNDecoder` (eliminating `SCOPE`'s `-2.62 pp` `16×16` probe overwrite and `-5.15 pp` untrained Block-24 decoder mismatch).

### 1.2 Lightweight `SpatialAuxExitHead` (Fixing `SCOPE`'s `0.2942` Probe Deficit)
`SCOPE`'s standalone `nn.Linear(1024, 2)` probes achieved only `0.2942` (`Probe-8`) / `0.5013` (`Probe-16`) vs. `0.6880` decoder IoU. Mirroring `LGViT`'s `LPH` local-inductive-bias finding and `SpatialConvAdapter`, attach one independent `SpatialAuxExitHead` at each $i \in \text{exit\_blocks}$:

```python
class SpatialAuxExitHead(nn.Module):
    """LayerNorm + 1x1(1024->256) + DWConv3x3(256) + 1x1(256->num_classes) (~266k params, ~0.27 GFLOPs)."""
    def __init__(self, in_channels: int = 1024, hidden_channels: int = 256, num_classes: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(
                hidden_channels, hidden_channels,
                kernel_size=3, padding=1, groups=hidden_channels, bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, num_classes, kernel_size=1),
        )
```
* **Cost:** `~0.266M` params and `~0.27 GFLOPs` per head (`< 0.9%` of a single `30.10 GFLOP` ViT block, `~0.1 ms` on A40).
* **Important Fix Over `SCOPE`:** Normalize `x_grid[:, 1:, :]` through `self.norm` before reshaping to `(B, 1024, 32, 32)` so intermediate Block `8/12/16` activations are scale-stabilized before spatial convolution.

### 1.3 `CBT` Asymmetric Calibration + `DToP` Top-$k$ Context Retention
At decision block $i$:
1. Upsample or evaluate softmax probabilities directly at `32×32`:
   $$P = \text{softmax}(\text{aux\_logits}, \text{dim}=1) \in \mathbb{R}^{B \times C \times 32 \times 32} \rightarrow (B, 1024, C)$$
   Let $p_{\max} = \max_c P_{b, n, c}$ and $\hat{y} = \arg\max_c P_{b, n, c}$.
2. **Asymmetric Class Thresholds (`CBT` Eqs. 1–3, zero val leakage):**
   * Rather than symmetric `SCOPE` thresholds (`(p_burn >= t) | (p_burn <= 1-t)` calibrated on val), apply class vector `T = [T_0, T_1]` (`T_0 = α ∈ [0.90, 0.96]` for majority `unburned`, `T_1 = β = 0.998` for minority `burn scar`), computed post-hoc on the **training split (`split_010pct.json`)** using `CBT`'s cascading neural-collapse margin formula (`top1 - top2` mean class probabilities across exits, inversely rescaled into `[α, β]`).
   * Candidate exit: `confident_exit = alive_mask & (p_max > T[pred_cls])`.
3. **`DToP` Top-$k$ Per-Present-Class Context Retention (`top_k = 5`):**
   * For each class $c \in \{0, \dots, C-1\}$, mask `p_c_alive = where(alive_mask & (pred_cls == c), P[:, :, c], -1.0)`, run `torch.topk(p_c_alive, k=min(top_k, N_spatial), dim=1)` vectorized across batch, and protect valid hits (`vals >= 0`) from exiting (`top_k_protect`).
   * Final eligible exits: `should_exit = confident_exit & (~top_k_protect)`.

### 1.4 Deadlock-Free Uniform `BS=4` Batch Compaction (`DoViT` Style)
To avoid both `SCOPE`'s `should_exit.all(dim=0)` paralysis (`53.6% → 12.4%` throttled exit rate) and ragged variable-length GEMMs at `BS > 1`:
1. Compute tentative active counts `n_new_alive = (alive_mask & ~should_exit).sum(dim=1)` (`(B,)`).
2. Compute target batch keep budget:
   * At `BS=1`: `K_keep = int(n_new_alive[0].clamp(min=min_keep_tokens).item())`.
   * At `BS > 1`: `K_keep = int(n_new_alive.float().mean().round().clamp(min=min_keep_tokens).item())` (with `min_keep_tokens = 128` or `64` and optionally aligned to a small multiple like `16` for tensor-core friendliness).
3. Construct a class-safe priority score `keep_score` `(B, 1024)` so `BS > 1` batch rounding **never** evicts burn-scar boundary tokens on a scar-heavy image:
   * Already exited (`~alive_mask`): `-100.0`
   * Exited this step (`should_exit`): `0.0 - p_max` *(lowest confidence kept first if `K_keep > n_new_alive[b]`)*
   * Surviving unburned tokens: `2.0 + (1.0 - s_full)` *(heterogeneous boundaries prioritized)*
   * Protected `DToP` top-$k$ tokens: `+5.0` bonus
   * Predicted foreground / burn tokens (`pred_cls == 1` among alive): `+10.0` bonus *(strictly prioritized over rounding truncation)*
4. Single vectorized compaction:
   ```python
   _, active_idx = torch.topk(keep_score, k=K_keep, dim=1, sorted=False)
   alive_mask.zero_()
   alive_mask.scatter_(1, active_idx, True)
   ```
* **CUDA Sync Note:** Calling `.item()` at `2–3` exit blocks introduces `2–3` tiny scalar syncs per forward pass; verify exact wall-clock impact at Step 0 (`<0.05 ms` expected vs. >`1 ms` saved per skipped block).

### 1.5 Analytical GFLOPs Profile (`src/utils/flops.py:count_encoder_flops`)
Verified directly with `count_encoder_flops()` (baseline `24L = 722.36`, `Exp 1B = 434.79`):

| Exit Schedule | Active `K_keep` (`8 / 12 / 16`) | Effective Compressed Tokens `(1 + keep_B + M_anchors)` | Analytical Enc GFLOPs | Savings vs. `24L` / `Exp 1B` |
|---|---|---|---:|---|
| `Exp 1B` (no EE) | `1024 / 1024 / 1024` | `449 / 449 / 449` | `434.79` | `-39.8%` / `0%` |
| **P1-Conservative (`{12, 16}`)** | `1024 → 512 → 320` | `449 → 321 → 200` | **`364.86`** | `-49.5%` / `-16.1%` |
| **P1-Balanced (`{8, 12, 16}`)** | `768 → 512 → 320` | `321 → 241 → 161` | **`333.26`** | `-53.9%` / `-23.4%` |
| **P1-Aggressive (`{8, 12, 16}`)** | `512 → 384 → 256` | `241 → 193 → 129` | **`312.55`** | `-56.7%` / `-28.1%` |

*(Adding `~10 GFLOPs` for patch embed + aux heads + `SpatialConvAdapter` + `PrithviFCNDecoder` keeps full forward in the exact **`~323–375 GFLOPs`** band.)*

---

## 2. Training Objective & `SegmentationModule` Plumbing

1. **Dynamic-Exit Forward During Training (Eliminating `SCOPE`'s Train/Eval Mismatch):**
   * Enable actual token exiting & `DoViT` reconstruction $\mathcal{R}$ **during `training_step`** once warmup finishes (`epoch >= ee_warmup_epochs`, e.g., epochs `0..4` run with `exit_enabled=False` while aux heads warm up via gradient flow, then `epoch >= 5` turns dynamic token exiting on so `Blocks 12–23`, `SpatialConvAdapter`, and `PrithviFCNDecoder` co-adapt to mixed-depth reconstructed grids).
   * To stabilize early training, keep a soft floor `train_min_keep_ratio = 0.25` (`min_keep_tokens = 256`) during training before sweeping stricter `[α, β]` thresholds post-hoc.
2. **Exact Loss Integration (`src/training/module.py`):**
   * Expose two attributes on `PrithviFCNSataTopoLoRASegmentor` (zero changes to any other model in `MODEL_REGISTRY`):
     * `self.last_aux_logits: List[torch.Tensor]` — list of `(B, num_classes, 32, 32)` auxiliary head outputs recorded during forward.
     * `self.last_spatial_features: torch.Tensor` — post-`spatial_adapter` `(B, 1024, 32, 32)` features (already read by `SegmentationModule._distill_loss`!).
   * In [`SegmentationModule._shared_step`](file:///home/s07akhan/EAFM/src/training/module.py#L146-L163) (`stage == "train"`):
     * **Main segmentation loss:** $\mathcal{L}_{\text{main}} = \text{criterion}(\text{logits}, \text{masks})$ (`0.5 * CE([1.0, 8.0]) + 0.5 * Dice`).
     * **Auxiliary head loss (`DoViT` $\alpha \mathcal{L}_{AH}$, `aux_loss_weight = 0.5` or `1.0`):** Upsample each `aux_logit` to `(512, 512)` with bilinear interpolation and apply `self.criterion(upsampled_aux, masks)` (weighted by `aux_loss_weight / len(aux_logits)` so early heads get balanced `1:8` burn-scar weighting without overwhelming the main loss).
     * **Self-Distillation (`DoViT` $\beta \mathcal{L}_{SD}$ via existing [`_distill_loss`](file:///home/s07akhan/EAFM/src/training/module.py#L119-L144)):** Set `distill: true`, `teacher_ckpt: <24L LoRA r=8 ckpt>`, `distill_T: 2.0`, `distill_weight: 0.4` (matching `DoViT` $\beta=0.4$), and `feat_distill: 0.25` (MSE on `last_spatial_features` against unmerged 24L teacher spatial features!).

---

## 3. Exact Files to Modify & Create

1. **[src/models/sata_topolora.py](file:///home/s07akhan/EAFM/src/models/sata_topolora.py):**
   * Add `SpatialAuxExitHead`, `_select_uniform_active_tokens(...)` (CBT threshold + DToP top-$k$ + `DoViT` batch compaction), and `calibrate_cbt_thresholds(...)` helper (post-hoc Eqs. 1–3 on training loader).
   * Extend `forward_features_persistent_sata(...)` with optional `exit_blocks`, `aux_heads`, `cbt_thresholds`, `top_k_context`, `min_keep_tokens`, `keep_B_ratio`, `exit_enabled`, returning `(feats, aux_logits, exit_stats)` when EE is configured.
   * Update `PrithviFCNSataTopoLoRASegmentor` constructor (`enable_early_exit: bool = False`, `exit_blocks: tuple = (12, 16)`, `cbt_alpha: float = 0.94`, `cbt_beta: float = 0.998`, `top_k_context: int = 5`, `min_keep_tokens: int = 128`, `keep_B_ratio: float = 0.25`, `ee_warmup_epochs: int = 5`), populate `self.last_aux_logits` & `self.last_spatial_features`, and support `get_token_counts(attn_counts_override=...)` or runtime token tracking (`self.last_attn_token_counts`) for empirical dataset GFLOP calculation.
2. **[src/training/module.py](file:///home/s07akhan/EAFM/src/training/module.py):**
   * Add `aux_loss_weight` loop in `SegmentationModule._shared_step` (`stage == "train"`) and `on_train_epoch_start` callback hook to sync `self.model.current_epoch = self.current_epoch` for `ee_warmup_epochs`.
3. **[src/models/registry.py](file:///home/s07akhan/EAFM/src/models/registry.py) & `configs/sata_topolora/`:**
   * Register `"prithvi_fcn_sata_exp1b_ee"` pointing to `PrithviFCNSataTopoLoRASegmentor`.
   * Add configs `sata_exp1b_ee_b12_16.yaml` and `sata_exp1b_ee_b8_12_16.yaml` (`split_010pct.json`, `lr=2e-4`, `16-mixed`, `max_epochs=100`, `patience=15`, `distill: true`).
4. **Evaluation & Latency Benchmarking (`scripts/eval_p1_ee.py` + [tests/test_sata_topolora.py](file:///home/s07akhan/EAFM/tests/test_sata_topolora.py)):**
   * Note: [`scripts/benchmark_latency.py`](file:///home/s07akhan/EAFM/scripts/benchmark_latency.py#L184-L195) passes `torch.randn` for `FlopCounterMode`, which does not trigger realistic spatial exits. `scripts/eval_p1_ee.py` will measure **real validation-distribution GFLOPs** (`FlopCounterMode` averaged over 100 real `split_010pct.json` validation scenes, matching `DoViT` Sec. 4.1.2) + **folded weights A40 `BS=1 / BS=4` CUDA event latency** across real validation batches + post-hoc `CBT` $[\alpha, \beta]$ sweep (`α ∈ {0.88, 0.92, 0.94, 0.96, 0.98}`, `β = 0.998`) calibrated strictly on the 54 training scenes.
   * Add unit tests verifying: (a) `DoViT` $\mathcal{R}$ shape preservation `(B, 1024, 32, 32)`, (b) `DToP` top-$k$ class protection under extreme 99% background bias, (c) proportional `keep_B_active` scaling (`K_keep ∈ {128, 256, 512, 1024}`), (d) burn-token survival during `BS=4` batch compaction, and (e) folded weight parity (`attn+mlp` LoRA folded + `SpatialAuxExitHead` preserved).

---

## 4. Execution & Ablation Ladder (`conda activate p29` on A40)

| Step | Run | Configuration | Purpose & Decision Gate |
|---:|---|---|---|
| **0** | **Unit Tests & Pre-Flight** | Synthetic + 1-batch `Split-10%` smoke | Verify all shapes, gradients through `x_grid` → `SpatialConvAdapter` → `FCNDecoder`, and zero runtime crashes across `K_keep = 64..1024`. |
| **1** | **P1-Conservative (`{12, 16}`)** | `exit_blocks=(12, 16)`, `Exp 1B Step 3` (`MLERP + PropAttn`), `distill_weight=0.4`, `feat_distill=0.25`, `aux_loss_weight=0.5`, `α=0.94, β=0.998` | Lower-risk baseline: preserves full `Exp 1B` quality through Block 11 (`449` tokens in Blocks `8–11`), exits background at Blocks `12` and `16`. Target: **`0.665–0.668` IoU @ `~7.3–8.0 ms`**. |
| **2** | **P1-Balanced (`{8, 12, 16}`)** | Same as Step 1 with `exit_blocks=(8, 12, 16)` & `ee_warmup_epochs=5` | Captures early Block-8 exits on smooth unburned tiles before `Exp 1B` merges. Target: **`0.662–0.666` IoU @ `~6.8–7.5 ms`**, `~315–350` avg GFLOPs. |
| **3** | **Post-Hoc `CBT` $[\alpha, \beta]$ & `NoProp` Sweep** | Zero-retrain eval on best folded Step 1 / Step 2 ckpt | Calibrate `T` strictly on `54` train scenes; trace exact Pareto curve across `α ∈ {0.88..0.98}`, `top_k ∈ {0, 5}`, and `prop_attn ∈ {False, True}` on all 264 val scenes (`100`-scene `FlopCounterMode` + `BS=1`/`BS=4` A40 ms). |
| **4** | **Generalization Check (OOD / Multi-Budget / Edge Recall)** | Stratify `264` val scenes by burn-scar area fraction (`0%` empty vs. fragmented `<5%` vs. large `>15%`) | Confirm P1 actually exits heavily on smooth `0%` scenes without dropping recall on `<5%` fragmented burn scars (`BF1` / boundary check). |
