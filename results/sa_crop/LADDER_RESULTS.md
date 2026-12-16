# Experiment 1 on SA-crop 5-class: 24L → 12L ladder (Lean scope)

Plan and rules: [LADDER_PLAN.md](LADDER_PLAN.md). Figures and full tables (mean ± sd): [figures/](figures/).
Regenerate with `~/.conda/envs/p29/bin/python scripts/kd_ladder/plot_comparison.py`.

## Setup
- **Data:** GEO-Bench m-SA-crop-type, remapped to 5 classes (`class_remap [0,3,4,0,0,0,2,1,0,0]`).
  - Chips are 256×256.
  - Training budgets: 1 / 10 / 25 / 100% of 3000 chips.
  - Model selection uses the official val split (1000 chips); results are reported on the official test split (1000 chips).
- **Metric:** pooled IoU. Crop mIoU = classes 1–4.
- **Seeds:** 42 / 123 / 456. Comparisons are paired by seed.
- **Arms:**
  - **T**: 24L LoRA r8 (5.5 M trainable), patience 30. This is both the baseline and the KD teacher.
  - **C**: 12L built from pretrained blocks 0–11, LoRA r32 + LN, no KD.
  - **S0**: 12L built from blocks 0, 2, …, 22, no KD.
  - **S3f**: C + KD from T of the same seed and budget. Losses: KL (T=2) + final-feature MSE.
- **Decision rule:** adopt a change only if it wins 3/3 seeds and the mean gain is ≥ +0.5 pp. Otherwise report "no detectable difference".
- **Jobs:** 48 runs, all completed. Teachers 317811–317822, phase A 317823–317831, phase B 317832–317858.

## Test mIoU (pooled, mean of 3 seeds)

| Labels | T 24L | C first-12 | S3f first-12 + KD | S0 strided |
|---|---|---|---|---|
| 1% | 0.2636 | 0.2687 | **0.2723** | 0.2479 |
| 10% | 0.3535 | 0.3569 | **0.3732** | 0.3188 |
| 25% | 0.3714 | 0.3800 | **0.3908** | 0.3453 |
| 100% | 0.4081 | 0.4132 | **0.4256** | 0.3825 |

## Paired differences in test mIoU (pp; wins out of 3 seeds)

| Comparison | 1% | 10% | 25% | 100% | Verdict |
|---|---|---|---|---|---|
| C − T | +0.50 (3/3) | +0.34 (2/3) | +0.86 (3/3) | +0.51 (2/3) | No detectable difference: first-12 matches 24L |
| S3f − C | +0.37 (2/3) | +1.63 (3/3) | +1.07 (3/3) | +1.24 (3/3) | **KD helps** at 10–100% |
| S3f − T | +0.87 (3/3) | +1.97 (3/3) | +1.93 (3/3) | +1.75 (3/3) | **12L + KD beats the 24L teacher** at every budget |
| C − S0 | +2.08 (3/3) | +3.81 (3/3) | +3.48 (3/3) | +3.07 (3/3) | First-12 init beats strided init |

Crop mIoU (classes 1–4) gives the same verdicts. For S3f − C it gives +0.40 / +1.86 / +1.22 / +1.28 pp.

## Cost (folded LoRA, A40, FP16 AMP, 256×256)

| | Forward GFLOPs | ms/img BS1 | ms/img BS8 | img/s BS8 | Params | Train VRAM (BS8) |
|---|---|---|---|---|---|---|
| 24L | 163.7 | 6.96 | 2.84 | 352 | 306 M | 3.8 GB |
| 12L | 82.9 (0.51×) | 4.67 (0.67×) | 1.47 (0.52×) | 682 (1.93×) | 155 M | 2.2 GB, or 3.5 GB with KD |

- At batch size 1 the speed-up is smaller (0.67×) because 256×256 inputs make only 257 tokens, so fixed overhead dominates. From batch size 4 upward, the speed-up tracks the halved GFLOPs.
- GFLOPs come from `results/sa_crop/flops_cpu.json`. Latency comes from `results/sa_crop/latency_a40_256.json`.
- The `fwd_gflops` field written into the 24L metrics JSON is a hard-coded 512×512 fallback (727.96) and is not used here.

## Comparison with HLS Burn Scars (2 classes, 10% labels)

| | HLS | SA-crop |
|---|---|---|
| First-12 vs 24L | +0.48 pp (2/3): equal | +0.3 to +0.9 pp: equal |
| First-12 vs strided | +3.65 pp (3/3) | +2.1 to +3.8 pp (3/3) |
| KD on first-12 | **−0.88 pp (0/3): hurts** | **+1.1 to +1.6 pp (3/3): helps** |

- The truncated first-12 encoder works on both datasets.
- Whether KD helps depends on the dataset. It does not help on the binary task but does help on the 5-class crop task, where the teacher's soft labels carry information about which classes get confused with which.

## Caveats and open checks
1. **Training length confound.** T reaches its best epoch early: epochs 3–6 at 25/100%, and 5–13 at 10%. S3f keeps improving until epochs 18–63.
   - The KD gain may therefore be partly regularisation against early overfitting rather than transferred knowledge.
   - Suggested check: C with the same long schedule plus regularisation (e.g. label smoothing or stronger augmentation), without KD.
   - A second check: KD from a teacher averaged over epochs (EMA) instead of the early-peaking one.
2. **KD training cost.** At 100% labels a KD run takes ~64 min vs ~25 min for C, because it adds the teacher forward pass, and its best epochs come later.
3. **The patience-30 rerun of T matches the original patience-15 baseline** within ±0.5 pp at every budget, so the earlier baseline numbers still hold.
4. **Absolute mIoU is low** (0.26–0.43). Class 0 combines background and rare crops (68.5% of test pixels), and class 2 stays below 0.17 IoU for every arm.
