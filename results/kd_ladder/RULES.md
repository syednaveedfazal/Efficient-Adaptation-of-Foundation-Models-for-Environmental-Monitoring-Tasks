# KD ladder (24L → 12L Prithvi student), HLS Burn Scars: rules fixed before results

Written 2026-12-02, before any S0–S2 result was available. The rules below are proposed and can be
changed only before the S0–S2 test numbers are read.

## Protocol
- Label budget: 10% (`data/splits/seed_{42,123,456}/split_010pct.json`, 54 scenes). The 5% check comes later, for the winner only.
- Selection: early stopping and checkpoint choice on `data/splits/val_dev.json` (132 scenes), using
  `val/burn_iou_pooled` (TP/FP/FN summed over all pixels, then IoU).
- Reporting: the best checkpoint is scored once on `data/splits/val_test.json` (the other 132 scenes,
  disjoint; burn share 9.2% in both halves). Primary number = pooled test burn IoU (`test_metrics.burn_iou_pooled`
  in `results/metrics/kd_*.json`).
- Teacher: Prithvi 24L LoRA r=8, retrained per seed with the same dev/test protocol
  (`configs/kd_ladder/teacher_24l_lora_r8.yaml`). A student of seed s distils from the teacher of seed s.
- Student: 12 blocks, strided init (0, 2, …, 22) unless stated otherwise, LoRA r=32 + unfrozen LayerNorm,
  lr 2e-4, ≤100 epochs, patience 30 (applies to the teacher too).
- Comparisons are paired by seed. With 3 seeds, "wins" means it wins in 3/3 seeds.

### Change log
- 2026-12-02: patience raised from 15 to 30 for every rung, teacher included, and all runs were restarted. Reason: dev pooled IoU
  moves 2–3 pp from one epoch to the next on 132 scenes. The seed-42 teacher stopped at epoch 38 while still rising, and S0 seed 456 kept
  improving until epoch 57. The concern was that early-stopped teachers give weaker KD. The change was made after seeing teacher and S0
  numbers only. No S1/S2 result had been read (S1 seed 123 had finished but was not looked at). Patience-15 results are kept in
  `results/kd_ladder/archive_patience15/` and `results/checkpoints/kd_ladder_archive_patience15/`. They are not used for the rules.

## Rungs and decision rules
| ID | Config | Question | Rule |
|---|---|---|---|
| T | teacher_24l_lora_r8 | 24L reference (deployed speed 11.8 ms/img at BS=4, folded) | — |
| S0 | s0_12l_nokd | 12L without KD | baseline |
| S1 | s1_12l_kl | Does response KD help? | KD helps if S1 > S0 in 3/3 seeds |
| S2 | s2_12l_kl_feat | Does final-layer feature MSE add to S1? | Keep the feature loss only if S2 > S1 in 3/3 seeds **and** the mean gain is ≥ 0.5 pp; otherwise carry S1 forward (simpler) |
| S2m | s2m_12l_kl_feat_multistage | Do intermediate stages add to S2? | Run only if S2 was kept; same rule against S2 |
| S3 | s3_odd_12l, then s3_first12_12l | Which teacher blocks to keep? | Use the carried losses. The variant replaces strided init only if it wins 3/3 with mean ≥ 0.5 pp |
| S4 | (to build) | 12L student + Exp 1B merging | Starts once the student is fixed. Report the IoU change and ms/img against the plain 12L student |
| S5 | (to build) | S4 + P1 early exit | After S4 |

If a result is within the seed spread (no 3/3 win), report it as "no detectable difference" rather than ranking the runs.

## Not part of these rules
- Latency/GFLOPs are measured separately (A40, folded weights, BS=1 and BS=4) on final checkpoints.
- Old val-selected numbers (0.6475 12L, 0.6727 24L) are not compared with the test numbers here.
