# Experiment 1 (24L → 12L ladder) on m-SA-crop-type, 5 classes: plan and rules

Written 2026-12-12, before any student run on this dataset. This replicates the HLS KD ladder
(`results/kd_ladder/`) on GEO-Bench m-SA-crop-type, using the 5-class remap.

## Dataset and protocol (shared with the existing LoRA baseline)
- Chips are 256×256 with 6 Prithvi bands, so a chip gives a 16×16 token grid (256 tokens).
- The 5-class remap (`class_remap: [0,3,4,0,0,0,2,1,0,0]`) gives class 0 = background plus 5 rare crops, and classes 1–4 = the top-4 crops.
- Test pixel share per class: 68.5 / 11.8 / 7.9 / 5.0 / 6.9 %. Class 0 holds 50.7% true background and 17.8% merged rare crops.
- Splits: train 3,000; **val 1,000** (selection and early stopping); **test 1,000** (reported once). These are the official
  GEO-Bench splits, so val does not need to be halved.
- Budgets: 1% (30), 10% (300), 25% (750), 100% (3,000), with seeds 42/123/456. Each seed has its own subset.
- Shared training recipe: AdamW lr 2e-4, wd 1e-2, batch 8, 0.5 CE + 0.5 Dice, no class weights, fp16, ≤100 epochs,
  monitor `val/mean_iou_pooled`, slim checkpoints.
- **Primary metric: pooled 5-class test mIoU.** Secondary metrics: per-class pooled IoU, crop-only mIoU (classes 1–4), and pixel accuracy.

## Existing baseline: 24L LoRA r=8 (`configs/sa_crop/prithvi_fcn_lora_r8_5cls.yaml`, patience 15)
| Budget | Test mIoU (pooled), seeds 42 / 123 / 456 | Mean ± std | Best epochs |
|---|---|---|---|
| 1% | 0.2525 / 0.2576 / 0.2810 | 0.2637 ± 0.0152 | 26 / 29 / 28 |
| 10% | 0.3604 / 0.3505 / 0.3577 | 0.3562 ± 0.0051 | 6 / 9 / 16 |
| 25% | 0.3678 / 0.3765 / 0.3691 | 0.3711 ± 0.0047 | 3 / 6 / 4 |
| 100% | 0.4233 / 0.3971 / 0.4086 | 0.4097 ± 0.0132 | 5 / 6 / 3 |

## Gaps to fix before it can serve as baseline and teacher
1. **Patience mismatch.** The baseline used patience 15; the HLS ladder used 30, which mattered there. Plan: rerun the baseline
   with patience 30 (12 runs) so every arm follows the same rule. The old runs are kept as a check.
2. **Per-class IoU is not stored.** Only class 0, class 1 (logged as "burn") and the 5-class mean are saved. Add pooled IoU for every
   class and crop-only mIoU. The baseline's per-class numbers can be recomputed from its checkpoints without retraining.
3. **GFLOPs in the metric JSONs are for 512×512 input** (727.96), not 256×256. Re-measure FLOPs and latency at 256.
4. **The teacher loader** (`build_teacher`) ignores `img_size` and loads with `strict=True`, which fails on slim checkpoints.
5. **The student models are hard-wired to 512.** `PrithviDistilledSegmentor` and `PrithviFirstKSegmentor` have a 512 decoder output and
   `N_SPATIAL=1024`, so they would produce 512×512 logits for 256×256 masks. Add `img_size`.

## Arms (all students: 12 blocks, LoRA r=32 + unfrozen LayerNorm, recipe as above)
| ID | Init blocks | Loss | Teacher |
|---|---|---|---|
| T | 24L LoRA r=8 (baseline) | CE+Dice | — |
| S0 | 0,2,…,22 | CE+Dice | — |
| S1 | 0,2,…,22 | + KL (T=2, w=1) | T of the same seed and budget |
| S2 | 0,2,…,22 | + KL + final-feature MSE (w=0.5) | same |
| S2m | 0,2,…,22 | S2 + multi-stage feature MSE (2/5/8 → 5/11/17, w=0.5) | same (optional) |
| S3-odd | 1,3,…,23 | S2 losses | same |
| S3-first12 | 0–11 | S2 losses | same |
| C | 0–11 | CE+Dice | — |

## Phases
- **A (main):** every arm at 10%, 3 seeds.
- **B (label scaling):** T, S0, C and S3-first12 at 1%, 25% and 100%, 3 seeds.
- **C (speed):** FLOPs (FlopCounterMode) and A40 latency at 256×256, BS 1/4/8, folded weights, for 24L and 12L.
- **Optional D:** depth check with first-k ∈ {6, 16} at 10% if C does not match T.
- **Optional E:** KD on the unlabelled training chips at 10% (the teacher labels the 2,700 chips outside the budget).

## Decision rules (same as HLS)
- Comparisons are paired by seed. "Wins" means 3/3 seeds.
- KD helps if S1 > S0 in 3/3 seeds.
- A loss or init is adopted only if it wins 3/3 seeds **and** the mean gain is ≥ 0.5 pp.
- Parity with T means no 3/3 win either way. Report the mean difference and per-seed differences.
- Otherwise the result is reported as "no detectable difference".

## Decision log
- 2026-12-13: Scope = **Lean** (user choice). Arms: T (24L LoRA r8, patience 30 rerun), C (first-12, no KD),
  S0 (strided, no KD), S3-first12 (+KD). S1/S2/S2m/S3-odd dropped. 48 runs, ~11 GPU-h estimated.
  Smoke test (job 317806, 8 arms x 1 epoch, 1% split) passed: all EXIT 0, per-class IoU + fg_miou logged.
  Submitted: teachers 317811-317822, phase A 317823-317831, phase B 317832-317858 (S3f jobs afterok on matching teacher).
- Cost numbers for SA-crop use measured 256x256 forward GFLOPs (results/sa_crop/flops_cpu.json: 24L 163.7, 12L 82.9).
  The `fwd_gflops` field in the 24L metrics JSON is a hard-coded 512x512 fallback (727.96) and is ignored.
