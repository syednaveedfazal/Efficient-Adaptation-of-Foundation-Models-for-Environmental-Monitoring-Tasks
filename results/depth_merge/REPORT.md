# Truncated Prithvi + SATA merging — report

Branch `depth-merge`. Protocol of the 12-layer study: select on `val_dev` (132 scenes), report on `val_test`
(132 scenes), burn IoU pooled over all pixels, seeds 42 / 123 / 456, patience 30, max 100 epochs.
All numbers below are **test** burn IoU, mean ± std over 3 seeds, unless marked. Latency: A40, LoRA folded,
BS 4, bf16 autocast (full grid of BS 1/4 × fp32/bf16 in the tables and `latency_a40.json`).
Raw rows: `all_runs.csv` (110 runs: 104 new, 6 reused from the 12-layer study). Setup: `SETUP.md`. Log: `LOG.md`.

> **Prithvi-100M check — read this first.** The official Prithvi-EO-2.0-100M-TL + LoRA r8 is **more accurate than
> the main model (First-6 + mid merge) at every label budget** (+0.5 to +3.8 pts) and stays within 1 pt of the
> 24L reference at 10%, 50% and 100% (it beats it at 1% and 100%). It is slower than the main model
> (4.19 vs 2.43 ms/img), so the decision rule as written (≥ accuracy at ≤ latency) is not triggered — but it is
> 2.8× faster than 24L and the more accurate small model overall.

## 1. Decision rules

| Rule | Outcome |
| --- | --- |
| **Main claim** (First-k\* + merge within 1.0 pt of 24L at 10, 25 and 100%, and ≥ 2.5× faster) | **Does not hold.** 4.8× faster (2.43 vs 11.69 ms), but −2.5 pts at 10% and −3.0 pts at 25% (p = 0.02); within 1 pt only at 100% (−0.6). |
| **Prithvi-100M check** | Not triggered by the letter of the rule (100M is slower than the main model), but 100M is more accurate than the main model at all five budgets — see box above. |
| **Low-label behaviour** (gap to 24L at 1% > 2 × gap at 10%?) | **Not flagged.** Gap at 1% is +2.3 pts (main better) vs −2.5 pts at 10%. 1% results are dominated by which 5 scenes are in the split (std 0.16–0.21 for every model), so neither sign is meaningful. |
| **Merging value** | Merging gives the same ~1.3× speed-up on First-6 as on 24L, at ≤ 0.2 pt cost up to 25% labels but 1.0–1.7 pts at 50–100%; no speed-up at BS 1. Worth it only for batched inference — see §4. |

**k\* = 6** (Stage 1 rule) and **schedule = mid** (Stage 2 rule) were chosen on val only. The val half did not
predict test for the small models: see §5.

## 2. Results per label budget (ranked by test burn IoU)

Columns: pooled test burn IoU; per-image burn IoU; boundary IoU (3-px band); burn recall; object-level IoU for
small (< 1k px), medium (1k–10k px), large (> 10k px) scars; forward GFLOPs (encoder + decoder, 512×512, 2 × MACs);
ms/img at BS 1 / BS 4, fp32 / bf16; img/s (BS 4 bf16); peak train VRAM; trainable parameters.
Full tables with every column: `report_tables.md`. Condensed:

| Model | 1% | 10% | 25% | 50% | 100% | ms/img BS4 bf16 | ms/img BS1 bf16 | GFLOPs | trainable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24L LoRA r8 (reference) | 0.456 ± 0.162 | 0.792 ± 0.017 | **0.829 ± 0.009** | **0.851 ± 0.004** | 0.843 ± 0.019 | 11.69 | 12.74 | 730 | 5.51M |
| 24L + Exp 1B merge | **0.516 ± 0.065** | 0.781 ± 0.006 | 0.818 ± 0.006 | 0.834 ± 0.010 | 0.854 ± 0.015 | 8.64 | 11.55 | 445 | 6.04M |
| First-12 | 0.477 ± 0.210 | **0.797 ± 0.014** | 0.822 ± 0.014 | 0.839 ± 0.018 | 0.853 ± 0.001 | 6.04 | 6.70 | 369 | 8.70M |
| First-6 (k\*) | 0.479 ± 0.182 | 0.766 ± 0.030 | 0.797 ± 0.029 | 0.816 ± 0.023 | 0.854 ± 0.003 | 3.21 | 3.60 | 189 | 5.53M |
| **First-6 + mid merge (main)** | 0.479 ± 0.165 | 0.767 ± 0.013 | 0.799 ± 0.011 | 0.806 ± 0.013 | 0.837 ± 0.006 | **2.43** | 3.56 | **117** | 5.53M |
| Prithvi-100M-TL LoRA r8 | 0.484 ± 0.091 | 0.782 ± 0.014 | 0.805 ± 0.021 | 0.844 ± 0.002 | **0.857 ± 0.007** | 4.19 | 5.06 | 219 | 2.95M |

Secondary metrics at 10% (test): boundary IoU 24L 0.140, First-12 0.159, First-6 0.119, main 0.121, 100M 0.149;
medium-scar IoU 24L 0.609, First-12 0.625, main 0.511, 100M 0.678; large-scar IoU 0.80–0.83 for all.
The main model loses mostly on **medium scars and boundaries**, not on large scars. Small-scar IoU is ≈ 0 for every
model (only 11 small scars in test; 32×32 token grid) and is not interpretable.

Peak train VRAM (MB): 24L 6,029 · Exp 1B 4,368 · First-12 3,241 · 100M 2,209 · First-6 1,738 · main 1,282.

## 3. Significance (paired over seeds; same seed = same split + init)

Main model − other, test pooled burn IoU. n = 3 pairs, two-sided paired t-test (df = 2: low power).

| Budget | vs 24L LoRA r8: mean Δ (per seed) | p | vs Prithvi-100M: mean Δ (per seed) | p |
| --- | --- | --- | --- | --- |
| 1% | +0.023 (+0.053, +0.022, −0.006) | 0.31 | −0.005 (+0.052, −0.088, +0.021) | 0.92 |
| 10% | −0.025 (+0.001, −0.044, −0.030) | 0.20 | −0.015 (+0.002, −0.025, −0.022) | 0.22 |
| 25% | **−0.030** (−0.024, −0.038, −0.029) | **0.02** | −0.006 (−0.001, +0.002, −0.017) | 0.46 |
| 50% | **−0.045** (−0.056, −0.047, −0.031) | **0.03** | **−0.038** (−0.055, −0.034, −0.026) | **0.05** |
| 100% | −0.006 (+0.002, +0.012, −0.031) | 0.70 | −0.020 (−0.015, −0.013, −0.033) | 0.09 |

Plainly: at 25% and 50% the main model is **worse than 24L beyond seed noise** (all three seeds lose 2.4–5.6 pts).
At 1% and 100% the difference is within seed noise. At 10% two of three seeds lose 3–4 pts; with n = 3 this is
not significant, but it is not reassuring either. Against Prithvi-100M the main model loses on 11 of 15 seed pairs.

## 4. Merging value: First-6 vs full 24L

| | Unmerged → merged ms/img (BS 4 bf16) | speed-up | GFLOPs | Δ test IoU 1 / 10 / 25 / 50 / 100% |
| --- | --- | --- | --- | --- |
| First-6 + mid (blocks 2–5) | 3.21 → 2.43 | 1.32× | 189 → 117 | −0.000 / +0.001 / +0.002 / −0.010 / −0.017 |
| 24L + Exp 1B (blocks 8–23) | 11.69 → 8.64 | 1.35× | 730 → 445 | +0.061 / −0.011 / −0.012 / −0.017 / +0.011 |

- The relative speed-up survives truncation (1.32× vs 1.35×), but the absolute saving on First-6 is 0.8 ms/img.
- At **BS 1 merging is useless**: First-6 3.60 → 3.56 ms, 24L 12.74 → 11.55 ms (routing overhead eats the FLOP savings). `dense` (refresh every 2) is slower than `mid` despite equal FLOPs for the same reason.
- Truncation does far more than merging: 24L → First-6 is 3.6× at equal or better accuracy at 100%, merging adds 1.3×.
- **Verdict:** merging is still mildly worth it on the truncated model for batched, low-to-mid-label settings (≤ 25%: free 1.3×); at 50–100% labels it costs 1–2 pts, and dropping to a smaller truncation or Prithvi-100M is the better trade.

## 5. Surprises and problems

1. **Val and test disagree for the small models.** 24L's mean val IoU is low (0.670 at 10%, 0.785 at 100%), so every k passed the "within 1 pt of 24L on val" rule and k\* = 6 was chosen — yet on test First-6 is 2–3.5 pts below 24L at 10–50%. First-10 / First-12 track 24L on test much better (Stage 1: First-12 0.797 vs 0.792 at 10%; 0.853 vs 0.843 at 100%). With a stricter rule (e.g. per-seed, or the 12-layer study's k = 12), the main model would be First-12 + merge. Only one such run exists (First-12 + mid, 10%, seed 42: test 0.759 vs 0.780 unmerged, val 0.686 vs 0.677) — not enough to conclude.
2. **1% is split-dominated.** The seed-123 1% split (5 scenes) gives 0.24–0.44 test IoU for *every* model; seeds 42/456 give 0.55–0.62. Per the task, the main model's 1% std (0.165) is above 0.03, so seeds 45 / 46 would be added — **not done, needs your decision** (see §6).
3. **Truncated models beat 24L at 100%.** First-6/10/12 ≈ 0.853–0.856 vs 0.843 for 24L (whose seeds range 0.823–0.862). Confound: the first-k recipe trains LoRA r32 + LayerNorms; 24L uses LoRA r8. Part of the gain may be the recipe, not depth; this study does not separate the two.
4. **Early stopping.** 22 of 110 runs had their best epoch ≤ 20 (mostly seed 42, which often peaks at epoch 15–17 and stops at ~48); 11 runs hit the 100-epoch cap while still improving. Both add seed noise; the cap mostly affects First-k at 10%.
5. **Exp 1B is best at 1%** (0.516 vs 0.456 for 24L) and has the lowest variance at 1–25%. Its SpatialConvAdapter (not in First-k + merge) may act as a regulariser; untested.
6. **Timing noise is small.** Median spread across the 3 timing repeats is 0.2%; worst 19.9% (First-10 mid, BS 1 bf16), on shared nodes. One measurement per architecture, as specified.
7. **Reused runs reproduced exactly** (6/6 within 1e-4). No reused run failed to reproduce.
8. **Infrastructure.** node-02 has a GPU with uncorrectable ECC errors (GPU-351ba0e9-6d1a-c76f-0c0d-ef98e9ab6ce1, 415k errors); ~20 jobs died there in < 30 s and were resubmitted automatically; a placeholder job held the GPU overnight. Home quota (94.5 / 100 GB) forced slim checkpoints (trainable weights + buffers only, 14–45 MB).
9. **GPU budget.** 17.9 GPU-h of training + 0.5 h evaluation, against an estimate of 35.5 (Stage 1 6.7 vs 11.7; Stage 3 11.3 vs 22.1). No stage exceeded its estimate.
10. **Boundary IoU is low by construction** (≈ 0.12–0.22): predictions come from a 32×32 token grid upsampled ×16; ground truth coarsened the same way scores only 0.25.

## 6. Open decisions

- **Extra 1% seeds (45, 46)** — task rule triggered (main std 0.165 > 0.03). Only split files for seeds 42/123/456
  exist and the rules forbid new splits, so "seed 45/46" would have to mean new training seeds on existing splits.
  Not run; please decide.
- **Stage 4 (KD for the merged model)** — condition not met: at 10% the merged First-6 is +0.1 pt vs unmerged
  First-6 (needs > 1 pt below), so by the task's rule Stage 4 is **not** triggered.
- **First-12 + mid at all budgets** would test whether a less aggressive truncation meets the main claim
  (First-12 alone is within 1 pt of 24L at 10% and 100%, −0.8 at 25%; adding mid → ≈ 4.5 ms, 2.6× faster). ≈ 4 GPU-h.

## Plots

- `depth_curve.png` — Stage 1: test IoU vs k at 10% and 100%, latency under each k.
- `label_scaling.png` — test IoU vs label budget (log x), all Stage 3 models.
- `iou_vs_latency_010.png`, `iou_vs_latency_100.png` — accuracy vs ms/img (BS 4 bf16).
