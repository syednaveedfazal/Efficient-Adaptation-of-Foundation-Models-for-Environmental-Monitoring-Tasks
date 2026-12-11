# KD ladder, phase 1 (S0–S2): results

HLS Burn Scars, 10% labels (54 scenes), seeds 42/123/456. Protocol and rules are in `RULES.md`. Patience is 30.
Primary number = pooled burn IoU on the held-out test half (`val_test.json`, 132 scenes); dev (`val_dev.json`)
is used only for checkpoint choice. Source: `results/metrics/kd_*_split_010pct.json`.

## Pooled burn IoU, dev / test (best epoch)
| Rung | seed 42 | seed 123 | seed 456 | **mean test** | mean dev |
|---|---|---|---|---|---|
| T: 24L LoRA r8 | 0.6366 / 0.7725 (22) | 0.7373 / 0.7967 (33) | 0.6352 / 0.8062 (63) | **0.7918** | 0.6697 |
| S0: 12L, no KD | 0.6326 / 0.7404 (38) | 0.6985 / 0.7661 (43) | 0.6523 / 0.7738 (75) | **0.7601** | 0.6611 |
| S1: 12L + KL (T=2, w=1) | 0.6351 / 0.7126 (26) | 0.7129 / 0.7542 (29) | 0.6673 / 0.7566 (34) | **0.7411** | 0.6718 |
| S2: 12L + KL + final-feature MSE (w=0.5) | 0.6429 / 0.7425 (39) | 0.7003 / 0.7777 (49) | 0.6729 / 0.7628 (31) | **0.7610** | 0.6720 |

## Paired test differences (pp)
| Comparison | seed 42 | seed 123 | seed 456 | mean | wins |
|---|---|---|---|---|---|
| S1 − S0 | −2.79 | −1.19 | −1.72 | −1.90 | 0/3 |
| S2 − S1 | +2.99 | +2.35 | +0.62 | +1.99 | 3/3 |
| S2 − S0 | +0.20 | +1.16 | −1.10 | +0.09 | 2/3 |
| T − S0 | +3.20 | +3.06 | +3.24 | +3.17 | 3/3 |
| T − S2 | +3.00 | +1.89 | +4.34 | +3.08 | 3/3 |

## Reading by the rules fixed in advance
- **S1 vs S0: KD does not help.** S1 wins 0/3; it is worse in all three seeds (−1.9 pp mean).
- **S2 vs S1: keep the feature loss.** S2 wins 3/3 with a mean of +2.0 pp ≥ 0.5 pp. S2 is the carried loss setup,
  and by the rules S2m (multi-stage) and S3 (layer init) now run with S2 losses.
- **S2 vs S0: no detectable difference** (2/3, +0.09 pp). KD as configured does not close any of the 3.2 pp gap to the
  24L teacher.

## Observations (not part of the rules)
- The teacher–student gap is very stable: T − S0 = 3.06–3.24 pp across seeds.
- S1 improves **dev** in 3/3 seeds (+0.25, +1.44, +1.50 pp) but loses on **test** in 3/3. On test its burn precision drops
  (0.750 / 0.782 / 0.798 against S0's 0.803 / 0.844 / 0.808) while recall is equal or higher. The student over-predicts burn.
  This is a possible mechanism, not a tested one: the unweighted KL at T=2 (scaled by T²=4) pulls the student toward the softened teacher's
  burn-leaning probabilities (the teacher was trained with burn class weight 8), and dev happens to reward recall.
- Training cost: S0 needs no teacher (3.4 GB peak VRAM, 347–499 s). S1/S2 need 4.9 GB plus a 24L teacher forward pass every
  step. The deployed student is the same 12L model in every case.
- Patience 30 against the archived patience-15 runs: teachers seed 123 and 456 gained 4.3 and 1.7 pp on test, and seed 42 was unchanged.
- Dev and test often disagree by several points (132 scenes each), so only paired test differences are read.

---

# Phase 2 (S2m, S3): results

Same protocol and seeds. All runs use the S2 losses (KL + final-feature MSE), which were carried forward by the rules.

## Pooled burn IoU, dev / test (best epoch)
| Rung | seed 42 | seed 123 | seed 456 | **mean test** |
|---|---|---|---|---|
| S2 (strided 0,2,…,22) | 0.6429 / 0.7425 (39) | 0.7003 / 0.7777 (49) | 0.6729 / 0.7628 (31) | **0.7610** |
| S2m: + LN-token MSE, student 2/5/8 vs teacher 5/11/17 (w=0.5) | 0.6655 / 0.7467 (39) | 0.7147 / 0.7717 (63) | 0.6738 / 0.7489 (46) | **0.7558** |
| S3-odd (blocks 1,3,…,23) | 0.6161 / 0.7122 (58) | 0.6617 / 0.7173 (29) | 0.5785 / 0.7287 (53) | **0.7194** |
| S3-first12 (blocks 0–11) | 0.6567 / 0.7682 (27) | 0.7423 / 0.8029 (64) | 0.6971 / 0.7924 (39) | **0.7879** |
| T: 24L teacher (reference) | 0.6366 / 0.7725 (22) | 0.7373 / 0.7967 (33) | 0.6352 / 0.8062 (63) | **0.7918** |

## Paired test differences (pp)
| Comparison | seed 42 | seed 123 | seed 456 | mean | wins |
|---|---|---|---|---|---|
| S2m − S2 | +0.42 | −0.60 | −1.39 | −0.52 | 1/3 |
| S3-odd − S2 | −3.03 | −6.04 | −3.41 | −4.16 | 0/3 |
| S3-first12 − S2 | +2.58 | +2.52 | +2.96 | +2.68 | 3/3 |
| S3-first12 − S0 | +2.78 | +3.68 | +1.85 | +2.77 | 3/3 |
| T − S3-first12 | +0.42 | −0.63 | +1.38 | +0.39 | 2/3 |

## Reading by the rules
- **S2m: not adopted** (1/3, −0.5 pp). Final-layer features only.
- **S3-odd: rejected** (0/3, −4.2 pp). Its recall falls (0.73–0.79 against 0.81–0.85 for S2).
- **S3-first12: adopted.** It replaces the strided init (3/3, +2.7 pp ≥ 0.5). The carried student is now first-12 init + S2 losses.
- **Against the teacher: no detectable difference** (the teacher wins 2/3, mean +0.4 pp). The 3.2 pp gap of the strided student
  is almost entirely closed by the choice of init. Compute is the same as any 12-block student (≈ half the encoder).

## Observations (not part of the rules)
- Keeping a contiguous stack of pretrained blocks (0–11) works much better than skipping every other block. Skipping
  likely hurts because each block was pretrained on the output of the block directly before it (untested explanation). This contradicts the "late layers matter more" idea from the plan:
  the odd set, which keeps block 23, is the worst init.
- The first-12 student is effectively the first half of the pretrained encoder plus LoRA, a decoder, and the KD losses. Whether
  KD contributes anything on top of that init is tested by the control `s3_first12_nokd` (S0 losses, first-12 init),
  which is running now.

---

# Control: first-12 init without KD

`configs/kd_ladder/s3_first12_nokd.yaml`: S0 losses (labels only, no teacher), blocks 0–11. I added this after the S3 result
to separate the effect of the init from that of KD. It was not in the rules fixed in advance.

| Rung | seed 42 | seed 123 | seed 456 | **mean test** |
|---|---|---|---|---|
| First-12, no KD | 0.6766 / 0.7803 (43) | 0.7639 / 0.8058 (93) | 0.7174 / 0.8038 (80) | **0.7966** |
| First-12, KD (S2 losses) | 0.6567 / 0.7682 (27) | 0.7423 / 0.8029 (64) | 0.6971 / 0.7924 (39) | **0.7879** |
| T: 24L teacher | 0.6366 / 0.7725 (22) | 0.7373 / 0.7967 (33) | 0.6352 / 0.8062 (63) | **0.7918** |

| Comparison | seed 42 | seed 123 | seed 456 | mean | wins |
|---|---|---|---|---|---|
| First-12 KD − first-12 no KD | −1.21 | −0.28 | −1.14 | −0.88 | 0/3 |
| First-12 no KD − S0 (strided no KD) | +3.99 | +3.97 | +3.00 | +3.65 | 3/3 |
| T − first-12 no KD | −0.79 | −0.91 | +0.24 | −0.48 | 1/3 |

**Reading:** the whole gain comes from the init. KD adds nothing and loses 0/3. The best 12-block student is the first 12 pretrained
blocks + LoRA r=32 + unfrozen LayerNorm, trained on labels only. Against the 24L LoRA model there is no detectable difference
(1/3, −0.5 pp in the student's favour). Training is cheaper too: no teacher, 3.4 GB peak VRAM against 6.0 GB for the 24L model.

Caveats: 10% labels only (the 5% check is running), and only HLS. Seed 123's best epoch was 93 of a 100-epoch cap, so that run may
still have been improving.

---

# 5% label check (27 scenes): first-12 no-KD against the 24L LoRA reference

| Rung | seed 42 | seed 123 | seed 456 | **mean test** |
|---|---|---|---|---|
| 24L LoRA r8 | 0.5569 / 0.7126 (34) | 0.6693 / 0.7387 (73) | 0.6024 / 0.7558 (65) | **0.7357** |
| First-12, no KD | 0.6061 / 0.7092 (22) | 0.7115 / 0.7605 (86) | 0.6098 / 0.7137 (38) | **0.7278** |
| Difference (student − 24L) | −0.34 | +2.18 | −4.22 | −0.79 (wins 1/3) |

**Reading:** no detectable difference at 5% either, but the evidence is weaker than at 10%. The paired differences spread from
+2.2 to −4.2 pp, and the mean leans 0.8 pp toward the 24L model. Seed 456 is the outlier (−4.2 pp); the student's best epoch there was 38.
With 3 seeds, a real deficit of about 1 pp at 5% cannot be ruled out.

---

# Summary table (10% labels, 3-seed mean on the test half, NVIDIA A40, FP16 AMP, folded weights)

Latency and throughput come from `results/kd_ladder/latency_a40.json` (`scripts/kd_ladder/benchmark_12l_vs_24l.py`, median
of 3 × 200 iterations). Every 12-block student has the same folded architecture, so they share one speed figure. Fwd GFLOPs
are uniform 2×MAC values from `FlopCounterMode`.

| Rank | Experiment | Burn IoU ↑ | Mean IoU ↑ | Pixel Acc ↑ | Fwd GFLOPs ↓ | BS=4 latency ↓ | BS=4 throughput ↑ | BS=1 latency ↓ | Peak train VRAM ↓ | Trainable params |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 12L first-12 blocks, no KD | **0.7966** ± 0.014 | **0.8867** | **97.88%** | **369.23** (−49.4%) | **6.11 ms** (−49.0%) | **163.8 img/s** | 6.60 ms | **3,419 MB** | 8.70M (5.4%) |
| 2 | 24L LoRA r=8 (reference) | 0.7918 ± 0.017 | 0.8840 | 97.82% | 730.41 (ref) | 11.98 ms (ref) | 83.5 img/s | 12.82 ms | 6,029 MB | 5.51M (1.8%) |
| 3 | 12L first-12 blocks + KD (KL + feat) | 0.7879 ± 0.018 | 0.8815 | 97.73% | 369.23 | 6.11 ms | 163.8 img/s | 6.60 ms | 4,911 MB | 8.70M (5.4%) |
| 4 | S2: 12L strided + KD (KL + feat) | 0.7610 ± 0.018 | 0.8664 | 97.42% | 369.23 | 6.11 ms | 163.8 img/s | 6.60 ms | 4,911 MB | 8.70M (5.4%) |
| 5 | S0: 12L strided, no KD | 0.7601 ± 0.018 | 0.8661 | 97.44% | 369.23 | 6.11 ms | 163.8 img/s | 6.60 ms | 3,419 MB | 8.70M (5.4%) |
| 6 | S2m: S2 + multi-stage feat | 0.7558 ± 0.014 | 0.8632 | 97.31% | 369.23 | 6.11 ms | 163.8 img/s | 6.60 ms | 4,942 MB | 8.70M (5.4%) |
| 7 | S1: 12L strided + KL only | 0.7411 ± 0.025 | 0.8547 | 97.09% | 369.23 | 6.11 ms | 163.8 img/s | 6.60 ms | 4,911 MB | 8.70M (5.4%) |
| 8 | S3-odd: 12L odd blocks + KD | 0.7194 ± 0.009 | 0.8435 | 97.01% | 369.23 | 6.11 ms | 163.8 img/s | 6.60 ms | 4,911 MB | 8.70M (5.4%) |

5% labels: 24L 0.7357 ± 0.022 burn IoU (0.8521 mIoU, 97.10%); 12L first-12 no KD 0.7278 ± 0.028 (0.8472 mIoU, 96.93%).
