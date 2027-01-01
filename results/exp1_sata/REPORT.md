# Experiment 1: SATA-Merge on the full 24-block Prithvi

SATA-Merge joins similar image tokens from block 8 onwards and restores them before the decoder. We tested it on Prithvi-EO-2.0-300M with LoRA r8,
on HLS Burn Scars and GEO-Bench m-SA-crop-type (5 classes), with 1%, 10%, 25% and 100% of the training labels and 3 seeds each.

## Summary

1. **It makes the model cheaper.** 37% to 39% fewer GFLOPs; 24% less time per image on burn scars (batch 4) and 19% less on SA-crop (batch 8).
   For single SA-crop images it is slower: 10.7 ms instead of 6.2 ms.
2. **The accuracy cost is small.** SA-crop loses 0.1 to 0.7 percentage points (pp). Burn scars lose about 1 pp at 10% and 25% labels and gain 1.2 pp at 100%.
3. **Moran's I helps only without retraining.** If merging is added to an already trained model, it beats a random choice of tokens by 0.8 to 1.4 pp
   at the standard budget in three of four cases. Once the model is trained with merging (tested at 10% labels), random is just as good.
4. **The adapter brings no detectable benefit** at 10% labels, the only budget where it was tested.
5. **Training with merging makes the model robust to cutting tokens.** It loses at most 0.7 pp when the share of tokens kept drops from 44% to 25%.

**How to read a verdict.** A change counts only if all 3 seeds agree and the mean is at least 0.5 pp. With 3 seeds, all of them agree by pure chance
in one case out of four, so a single "better" or "worse" is weak evidence. A pattern across several rows is stronger.

## 1. KPIs

Test set, mean ± standard deviation over 3 seeds, in %. Main score: burn IoU, or mIoU over 5 classes. All further columns (per class, by scar size,
precision, memory, training time) are in the appendix.

| Dataset | Labels | Model | Main score | Boundary IoU | Per-image IoU |
|---|---|---|---|---|---|
| HLS Burn Scars | 1% | 24L LoRA r8 (reference) | 45.6 ± 16.2 | 4.1 ± 1.9 | 40.8 ± 5.4 |
| HLS Burn Scars | 1% | 24L + SATA-Merge | 51.6 ± 6.6 | 4.8 ± 0.9 | 42.3 ± 3.6 |
| HLS Burn Scars | 10% | 24L LoRA r8 (reference) | 79.2 ± 1.7 | 14.0 ± 1.8 | 70.1 ± 2.4 |
| HLS Burn Scars | 10% | 24L + SATA-Merge | 78.1 ± 0.6 | 13.3 ± 0.1 | 69.2 ± 1.1 |
| HLS Burn Scars | 10% | Random control | 78.3 ± 1.7 | 13.0 ± 0.6 | 69.4 ± 0.9 |
| HLS Burn Scars | 10% | SATA-Merge, no adapter | 78.4 ± 0.9 | 13.4 ± 1.1 | 68.8 ± 1.3 |
| HLS Burn Scars | 25% | 24L LoRA r8 (reference) | 82.9 ± 0.9 | 18.1 ± 1.1 | 77.1 ± 1.3 |
| HLS Burn Scars | 25% | 24L + SATA-Merge | 81.8 ± 0.5 | 15.8 ± 1.5 | 74.0 ± 0.4 |
| HLS Burn Scars | 100% | 24L LoRA r8 (reference) | 84.3 ± 1.9 | 17.1 ± 4.2 | 78.9 ± 2.1 |
| HLS Burn Scars | 100% | 24L + SATA-Merge | 85.4 ± 1.6 | 22.3 ± 1.5 | 80.1 ± 0.7 |
| SA-crop-type | 1% | 24L LoRA r8 (reference) | 26.4 ± 1.5 | 2.6 ± 0.3 | 25.8 ± 3.0 |
| SA-crop-type | 1% | 24L + SATA-Merge | 26.3 ± 2.2 | 2.4 ± 0.3 | 25.7 ± 1.6 |
| SA-crop-type | 10% | 24L LoRA r8 (reference) | 35.4 ± 0.6 | 3.9 ± 0.5 | 35.2 ± 1.2 |
| SA-crop-type | 10% | 24L + SATA-Merge | 34.7 ± 0.1 | 3.3 ± 0.1 | 36.3 ± 0.3 |
| SA-crop-type | 10% | Random control | 34.8 ± 0.5 | 3.7 ± 0.5 | 34.8 ± 2.5 |
| SA-crop-type | 10% | SATA-Merge, no adapter | 34.8 ± 0.2 | 3.8 ± 0.2 | 34.7 ± 0.9 |
| SA-crop-type | 25% | 24L LoRA r8 (reference) | 37.1 ± 0.3 | 4.2 ± 0.3 | 38.0 ± 0.2 |
| SA-crop-type | 25% | 24L + SATA-Merge | 36.6 ± 0.3 | 4.3 ± 0.2 | 35.3 ± 1.4 |
| SA-crop-type | 100% | 24L LoRA r8 (reference) | 40.8 ± 1.1 | 6.0 ± 0.5 | 39.9 ± 0.4 |
| SA-crop-type | 100% | 24L + SATA-Merge | 40.3 ± 0.5 | 5.2 ± 0.1 | 38.6 ± 0.7 |

**Speed and cost** (NVIDIA A40, bf16; batch 4 for burn scars, 8 for SA-crop):

| Dataset | Model | GFLOPs | Tokens processed | ms/img, batch 1 | ms/img, larger batch | img/s, batch 1 | img/s, larger batch | Merge overhead, batch 1 / larger (ms) | Peak memory (MB) | Parameters (M) |
|---|---|---|---|---|---|---|---|---|---|---|
| HLS Burn Scars | 24L LoRA r8 (reference) | 730 | 100% | 12.6 | 11.53 | 80 | 87 | 0.0 / 0.00 | 1,898 | 309.4 |
| HLS Burn Scars | 24L + SATA-Merge | 445 | 63% | 11.4 | 8.78 | 88 | 114 | 4.1 / 1.43 | 1,912 | 309.9 |
| HLS Burn Scars | Random control | 445 | 63% | 10.1 | 8.21 | 99 | 122 | 3.2 / 1.00 | 1,913 | 309.9 |
| HLS Burn Scars | SATA-Merge, no adapter | 444 | 63% | 10.6 | 8.67 | 95 | 115 | 3.9 / 1.42 | 1,909 | 309.4 |
| SA-crop-type | 24L LoRA r8 (reference) | 164 | 100% | 6.2 | 2.76 | 162 | 362 | 0.0 / 0.00 | 1,828 | 309.4 |
| SA-crop-type | 24L + SATA-Merge | 103 | 63% | 10.7 | 2.23 | 93 | 448 | 3.8 / 0.51 | 1,832 | 309.9 |
| SA-crop-type | Random control | 103 | 63% | 10.2 | 2.09 | 98 | 478 | 3.1 / 0.43 | 1,832 | 309.9 |
| SA-crop-type | SATA-Merge, no adapter | 102 | 63% | 10.5 | 2.22 | 95 | 450 | 3.8 / 0.51 | 1,829 | 309.4 |

The merge overhead is already part of the time per image. Peak inference memory does not fall: the first 8 blocks still process all tokens. Training memory
falls by 28% (burn scars) and 20% (SA-crop).

![Score against labels](figures/score_vs_labels.png)

## 2. Paired differences

Same seed, test set, in pp. Seeds in the order 42 / 123 / 456.

| Comparison | Data | Main score by seed | Mean | Verdict | Boundary IoU, mean | Verdict |
|---|---|---|---|---|---|---|
| SATA-Merge vs 24L | HLS Burn Scars, 1% | +0.5 / +17.2 / +0.6 | **+6.1** | better | +0.7 | better |
| SATA-Merge vs 24L | HLS Burn Scars, 10% | +0.2 / -1.2 / -2.1 | **-1.0** | no detectable difference | -0.7 | no detectable difference |
| SATA-Merge vs 24L | HLS Burn Scars, 25% | -1.0 / -0.6 / -1.8 | **-1.1** | worse | -2.4 | no detectable difference |
| SATA-Merge vs 24L | HLS Burn Scars, 100% | +2.3 / +1.1 / +0.1 | **+1.2** | better | +5.1 | better |
| SATA-Merge vs 24L | SA-crop-type, 1% | -0.8 / -0.1 / +0.7 | **-0.1** | no detectable difference | -0.2 | no detectable difference |
| SATA-Merge vs 24L | SA-crop-type, 10% | -1.3 / +0.0 / -0.7 | **-0.7** | no detectable difference | -0.6 | worse |
| SATA-Merge vs 24L | SA-crop-type, 25% | -0.3 / -0.6 / -0.7 | **-0.5** | worse | +0.0 | no detectable difference |
| SATA-Merge vs 24L | SA-crop-type, 100% | -1.3 / -0.2 / -0.1 | **-0.5** | worse | -0.8 | worse |
| SATA-Merge vs random | HLS Burn Scars, 10% | +1.1 / -0.4 / -1.1 | **-0.1** | no detectable difference | +0.3 | no detectable difference |
| SATA-Merge vs random | SA-crop-type, 10% | -0.2 / -0.4 / +0.3 | **-0.1** | no detectable difference | -0.3 | no detectable difference |
| Adapter: with vs without | HLS Burn Scars, 10% | +0.1 / -0.5 / -0.2 | **-0.2** | no detectable difference | -0.1 | no detectable difference |
| Adapter: with vs without | SA-crop-type, 10% | -0.3 / +0.3 / -0.3 | **-0.1** | no detectable difference | -0.4 | no detectable difference |

- **Cost of merging, burn scars:** the sign changes with the number of labels, so there is no clear trend. The +6.1 at 1% comes from one seed (+17.2), where
  the unmerged model learned little from its 5 images (26.9%).
- **Cost of merging, SA-crop:** the mean is negative at all four budgets, by 0.7 pp at most. This is the more consistent result.
- **Value of Moran's I:** no detectable difference to random when the model is trained with merging.
- **Value of the adapter:** no detectable difference.
- **The gain on burn scars at 100% labels is not caused by merging at inference.** With merging switched off, the same model still scores 85.5%, against 84.3%
  for the unmerged model. It comes from training, through merging or through the adapter; there is no run at 100% labels that separates the two.

![Paired differences](figures/paired_differences.png)

## 3. Token budget

Every model was evaluated with 100% to 25% of its patch tokens kept, without retraining. The table compares Moran's I with a random choice when merging is
added to the plain 24L model (score difference in pp; bold: all 3 seeds agree and at least 0.5 pp).

| Tokens kept | Burn 10% | Burn 100% | SA-crop 10% | SA-crop 100% |
|---|---|---|---|---|
| 75% | **+0.9** | **+1.3** | +0.4 | **+0.9** |
| 60% | **+1.5** | **+1.5** | −0.1 | **+1.0** |
| 44% | **+1.1** | **+1.4** | −0.3 | **+0.8** |
| 33% | **+0.6** | **+0.9** | +0.1 | +0.2 |
| 25% | −0.1 | −0.1 | 0.0 | +0.2 |

- **Without retraining, 60% is a reasonable budget with Moran's I:** 0.6 to 1.0 pp below the unmerged model, 14% to 17% less time per image. At 44% the
  loss grows to 1.5 to 2.4 pp.
- **75% is not worth it.** Choosing the tokens takes as long as the merging saves.
- **Models trained with merging should keep merging.** On SA-crop with 100% labels, switching it off costs 1.5 pp.
- Random choice is also 0.1 to 0.6 ms per image faster than Moran's I, because it needs no score.

![Token budget, burn scars](figures/token_budget_burn.png)
![Token budget, SA-crop](figures/token_budget_sacrop.png)

**Accuracy against speed:** [burn 10%](figures/iou_vs_latency_burn_010.png) · [burn 100%](figures/iou_vs_latency_burn_100.png) ·
[SA-crop 10%](figures/iou_vs_latency_sacrop_010.png) · [SA-crop 100%](figures/iou_vs_latency_sacrop_100.png).
**Against GFLOPs:** [burn 10%](figures/iou_vs_gflops_burn_010.png) · [burn 100%](figures/iou_vs_gflops_burn_100.png) ·
[SA-crop 10%](figures/iou_vs_gflops_sacrop_010.png) · [SA-crop 100%](figures/iou_vs_gflops_sacrop_100.png).

**What gets merged.** At block 8, Moran's I spares class borders: it merges 43% of the border tokens on burn scars (random: 71%) and 62% on SA-crop
(random: 72%). Uniform background is merged, as intended. See the [background check](figures/morans_background.png), the merge maps for
[burn scars](figures/merge_maps_burn.png) and [SA-crop](figures/merge_maps_sacrop.png), and the [IoU per crop class](figures/per_class_iou_sacrop.png).

## 4. How the setting was chosen

Four settings were compared on validation data (10% labels, seed 42). The rule: the fastest one within 1.0 point of the unmerged model on both datasets.
Only A qualified, which is the setting of the earlier Exp 1B.

| Setting | Burn scars | SA-crop | Time per image against 24L |
|---|---|---|---|
| **A: token mode, blocks 8, 12, 16, 20** | +0.78 | −0.60 | −22% |
| B: token mode, also block 4 | −1.01 | −0.91 | −28% |
| C: window mode, blocks 8, 12, 16, 20 | −0.31 | −1.38 | −25% |
| D: window mode, also block 4 | −0.97 | −1.58 | −31% |

B missed the limit by 0.011 points on a single seed. It deserves a second look if speed matters more.

## 5. For colleagues

- **Results:** `results/exp1_sata/kpis.csv` (one row per run) and `sweep.csv` (one row per run and token budget). Column definitions, the method interface and
  an example are in [`docs/TOKEN_REDUCER_API.md`](../../docs/TOKEN_REDUCER_API.md).
- **Add your method:** write a `TokenReducer`, select it in a config, train with `scripts/train.py`, then run

```bash
python scripts/eval_kpis.py --config <config.yaml> --ckpt <file.ckpt> --split_json <split.json> --model "24L + MyMethod"
python scripts/bench_kpis.py --configs <config.yaml>        # on an A40, with nothing else of yours on the node
python scripts/exp1_sata/plot_kpis.py                       # your method appears in the graphs
```

- **Match these settings:** Prithvi-EO-2.0-300M, 24 blocks, LoRA r8; first reduction before block 8; keep ratio 0.4375 (449 of 1,025 tokens on burn scars,
  113 of 257 on SA-crop, CLS included); seeds 42, 123, 456; 5 classes on SA-crop. The full recipe is in section 4 of the guide.
- **Compare against** the post-hoc curves at an equal token budget, and always against the random control: here, random was as good as Moran's I after training.
- All graphs with reading help: [`KPI_GRAPHS.md`](KPI_GRAPHS.md).

## 6. Surprises and problems

**Differences between the plan and the existing code.** The code was kept, so SATA-Merge is exactly Exp 1B:

1. The plan says token features are centred before Moran's I. The code does not centre them. Centring would merge more border tokens (56% instead of 43% on burn scars).
2. Merged groups are not contiguous patches in token mode: only 28% (burn scars) and 26% (SA-crop) are, and group sizes vary around 4.
3. The keep ratio "0.44" is exactly 0.4375.

**Departures from the plan.** 1% and 25% labels were added on request, for 24L against SATA-Merge only. The random control and the no-adapter version exist at 10% labels only.

**Reproduction.** All 18 checkpoints the plan reuses match their earlier scores within ±0.003. Of 18 more reused for 1% and 25% labels, two merged burn-scar models at 1%
miss by a little (0.0033 and 0.0036). Both match the score measured right after training, so they were kept. Merged models are not bit-reproducible
in normal mode: tiny rounding differences change which tokens merge. `eval_kpis.py` uses deterministic kernels, so its own scores repeat. Details: [`SETUP.md`](SETUP.md).

**Batch size 1.** Choosing, merging and restoring tokens costs 4 to 6 ms per batch, almost whatever the batch size. For a single image that uses up most of the gain on burn scars and more than all of it on SA-crop.

**Timing noise.** Repeats within a session agree within 0.4%. Between two sessions, batch-1 times moved by up to 8% and larger batches by about 1%. The unmerged
model was timed in the first session, the merged ones in the second, where the unmerged setting came out within 1% at the larger batch. Treat small batch-1 differences as noise.

**Early stopping.** On SA-crop from 10% labels upwards, most runs peak within the first 13 epochs while the training loss keeps falling: the model overfits quickly.

**Small burn scars.** No model finds scars under 1,000 pixels (IoU below 1%, 11 scars). On medium scars the standard deviation between seeds reaches 15 points.

**Compute.** 7.7 GPU-hours in total (limit 40). Stage 5a 1.0 (estimate 1.3), 5b 3.8 (4.3), added label budgets 1.3 (1.5), Stage 6 1.3 (1.3). All 32 tests pass.

---

## Appendix: all KPI tables

### HLS Burn Scars, 1% labels: accuracy on test

| Model | Burn IoU | Boundary IoU | Per-image IoU | IoU small | IoU medium | IoU large | Precision | Recall | Pixel acc. | Val. burn IoU | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24L LoRA r8 (reference) | 45.6 ± 16.2 | 4.1 ± 1.9 | 40.8 ± 5.4 | 0.6 ± 0.5 | 23.5 ± 14.2 | 56.3 ± 16.1 | 53.8 ± 22.8 | 80.8 ± 9.5 | 88.5 ± 10.0 | 38.1 ± 13.3 | 3 |
| 24L + SATA-Merge | 51.6 ± 6.6 | 4.8 ± 0.9 | 42.3 ± 3.6 | 0.7 ± 0.6 | 26.7 ± 8.0 | 61.8 ± 6.8 | 62.5 ± 9.5 | 75.1 ± 0.6 | 93.4 ± 1.9 | 43.3 ± 7.2 | 3 |

### HLS Burn Scars, 10% labels: accuracy on test

| Model | Burn IoU | Boundary IoU | Per-image IoU | IoU small | IoU medium | IoU large | Precision | Recall | Pixel acc. | Val. burn IoU | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24L LoRA r8 (reference) | 79.2 ± 1.7 | 14.0 ± 1.8 | 70.1 ± 2.4 | 0.8 ± 0.7 | 60.9 ± 11.5 | 83.1 ± 1.8 | 86.5 ± 0.5 | 90.3 ± 2.0 | 97.8 ± 0.2 | 67.0 ± 5.9 | 3 |
| 24L + SATA-Merge | 78.1 ± 0.6 | 13.3 ± 0.1 | 69.2 ± 1.1 | 0.7 ± 0.5 | 67.2 ± 1.8 | 82.6 ± 1.0 | 85.2 ± 1.1 | 90.5 ± 1.9 | 97.7 ± 0.0 | 67.4 ± 5.0 | 3 |
| Random control | 78.3 ± 1.7 | 13.0 ± 0.6 | 69.4 ± 0.9 | 0.5 ± 0.0 | 59.4 ± 12.5 | 82.8 ± 2.0 | 85.6 ± 0.3 | 90.2 ± 2.5 | 97.7 ± 0.2 | 68.6 ± 3.4 | 3 |
| SATA-Merge, no adapter | 78.4 ± 0.9 | 13.4 ± 1.1 | 68.8 ± 1.3 | 0.5 ± 0.2 | 52.8 ± 12.7 | 82.3 ± 0.9 | 85.3 ± 0.5 | 90.6 ± 1.1 | 97.7 ± 0.1 | 67.0 ± 4.2 | 3 |

### HLS Burn Scars, 25% labels: accuracy on test

| Model | Burn IoU | Boundary IoU | Per-image IoU | IoU small | IoU medium | IoU large | Precision | Recall | Pixel acc. | Val. burn IoU | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24L LoRA r8 (reference) | 82.9 ± 0.9 | 18.1 ± 1.1 | 77.1 ± 1.3 | 0.5 ± 0.1 | 59.8 ± 13.0 | 86.0 ± 1.0 | 87.9 ± 0.8 | 93.6 ± 1.5 | 98.2 ± 0.1 | 72.4 ± 2.4 | 3 |
| 24L + SATA-Merge | 81.8 ± 0.5 | 15.8 ± 1.5 | 74.0 ± 0.4 | 0.5 ± 0.1 | 62.5 ± 13.3 | 85.0 ± 0.7 | 88.1 ± 1.6 | 92.0 ± 2.2 | 98.1 ± 0.0 | 71.9 ± 2.2 | 3 |

### HLS Burn Scars, 100% labels: accuracy on test

| Model | Burn IoU | Boundary IoU | Per-image IoU | IoU small | IoU medium | IoU large | Precision | Recall | Pixel acc. | Val. burn IoU | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 24L LoRA r8 (reference) | 84.3 ± 1.9 | 17.1 ± 4.2 | 78.9 ± 2.1 | 0.5 ± 0.0 | 48.9 ± 3.5 | 87.0 ± 1.5 | 87.0 ± 2.5 | 96.5 ± 0.8 | 98.3 ± 0.2 | 78.5 ± 2.1 | 3 |
| 24L + SATA-Merge | 85.4 ± 1.6 | 22.3 ± 1.5 | 80.1 ± 0.7 | 0.4 ± 0.0 | 67.7 ± 14.6 | 87.6 ± 1.9 | 90.0 ± 1.5 | 94.4 ± 0.7 | 98.5 ± 0.2 | 83.6 ± 0.2 | 3 |

### HLS Burn Scars: speed and cost (A40, bf16 unless noted)

| Model | GFLOPs | Tokens processed | ms/img BS 1 | ms/img BS 4 | img/s BS 1 | img/s BS 4 | Merge overhead BS 1 (ms) | Merge overhead BS 4 (ms) | ms/img BS 4, fp32 | Peak memory BS 4 (MB) | Parameters (M) | Trainable (M) | Size fp16 (MB) | Training memory (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24L LoRA r8 (reference) | 730 | 100.0% | 12.57 | 11.53 | 80 | 87 | 0.00 | 0.00 | 53.8 | 1,898 | 309.4 | 5.51 | 584 | 6,029 |
| 24L + SATA-Merge | 445 | 62.5% | 11.42 | 8.78 | 88 | 114 | 4.09 | 1.43 | 33.9 | 1,912 | 309.9 | 6.04 | 585 | 4,368 |
| Random control | 445 | 62.5% | 10.13 | 8.21 | 99 | 122 | 3.22 | 1.00 | 33.6 | 1,913 | 309.9 | 6.04 | 585 | 4,360 |
| SATA-Merge, no adapter | 444 | 62.5% | 10.57 | 8.67 | 95 | 115 | 3.89 | 1.42 | 34.1 | 1,909 | 309.4 | 5.51 | 584 | 4,307 |

| Model | Labels | Training time (min) | Epochs run | Best epoch |
|---|---|---|---|---|
| 24L LoRA r8 (reference) | 1% | 5.8 | 100, 62, 90 | 82, 31, 59 |
| 24L + SATA-Merge | 1% | 4.6 | 70, 64, 100 | 39, 33, 71 |
| 24L LoRA r8 (reference) | 10% | 8.7 | 53, 64, 94 | 22, 33, 63 |
| 24L + SATA-Merge | 10% | 7.8 | 77, 99, 78 | 46, 68, 47 |
| Random control | 10% | 8.4 | 76, 95, 100 | 45, 64, 79 |
| SATA-Merge, no adapter | 10% | 7.9 | 84, 73, 95 | 53, 42, 64 |
| 24L LoRA r8 (reference) | 25% | 12.0 | 63, 57, 74 | 32, 26, 43 |
| 24L + SATA-Merge | 25% | 11.0 | 71, 88, 69 | 40, 57, 38 |
| 24L LoRA r8 (reference) | 100% | 28.3 | 43, 41, 73 | 12, 10, 42 |
| 24L + SATA-Merge | 100% | 32.1 | 100, 58, 81 | 71, 27, 50 |

### SA-crop-type, 1% labels: accuracy on test

| Model | mIoU | Crop mIoU | Boundary IoU | Per-image IoU | Backgr. | Wheat | Small grain | Lucerne | Pastures | Pixel acc. | Val. mIoU | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24L LoRA r8 (reference) | 26.4 ± 1.5 | 14.9 ± 1.6 | 2.6 ± 0.3 | 25.8 ± 3.0 | 72.2 ± 4.8 | 32.7 ± 2.1 | 9.2 ± 1.7 | 12.1 ± 6.5 | 5.7 ± 3.4 | 67.9 ± 3.5 | 26.9 ± 1.5 | 3 |
| 24L + SATA-Merge | 26.3 ± 2.2 | 14.6 ± 2.4 | 2.4 ± 0.3 | 25.7 ± 1.6 | 72.9 ± 2.8 | 31.6 ± 3.8 | 8.7 ± 3.1 | 13.6 ± 5.7 | 4.7 ± 4.0 | 68.9 ± 1.5 | 26.6 ± 1.6 | 3 |

### SA-crop-type, 10% labels: accuracy on test

| Model | mIoU | Crop mIoU | Boundary IoU | Per-image IoU | Backgr. | Wheat | Small grain | Lucerne | Pastures | Pixel acc. | Val. mIoU | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24L LoRA r8 (reference) | 35.4 ± 0.6 | 24.6 ± 0.7 | 3.9 ± 0.5 | 35.2 ± 1.2 | 78.4 ± 0.3 | 45.8 ± 0.2 | 13.3 ± 3.5 | 24.8 ± 1.4 | 14.5 ± 1.1 | 74.7 ± 0.6 | 35.2 ± 0.3 | 3 |
| 24L + SATA-Merge | 34.7 ± 0.1 | 23.7 ± 0.2 | 3.3 ± 0.1 | 36.3 ± 0.3 | 78.6 ± 0.2 | 43.8 ± 0.6 | 13.3 ± 2.2 | 24.7 ± 0.4 | 13.1 ± 0.8 | 74.8 ± 0.1 | 35.2 ± 0.3 | 3 |
| Random control | 34.8 ± 0.5 | 23.8 ± 0.6 | 3.7 ± 0.5 | 34.8 ± 2.5 | 78.6 ± 0.2 | 44.4 ± 1.1 | 11.1 ± 1.8 | 24.8 ± 0.8 | 14.9 ± 2.7 | 74.3 ± 0.4 | 35.6 ± 0.5 | 3 |
| SATA-Merge, no adapter | 34.8 ± 0.2 | 23.9 ± 0.2 | 3.8 ± 0.2 | 34.7 ± 0.9 | 78.4 ± 0.6 | 43.4 ± 0.6 | 13.6 ± 0.8 | 24.7 ± 0.8 | 13.7 ± 0.9 | 74.1 ± 1.0 | 35.5 ± 0.3 | 3 |

### SA-crop-type, 25% labels: accuracy on test

| Model | mIoU | Crop mIoU | Boundary IoU | Per-image IoU | Backgr. | Wheat | Small grain | Lucerne | Pastures | Pixel acc. | Val. mIoU | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24L LoRA r8 (reference) | 37.1 ± 0.3 | 26.4 ± 0.5 | 4.2 ± 0.3 | 38.0 ± 0.2 | 80.0 ± 0.3 | 48.7 ± 0.6 | 15.1 ± 0.1 | 27.4 ± 0.3 | 14.5 ± 1.6 | 76.2 ± 0.3 | 38.3 ± 0.2 | 3 |
| 24L + SATA-Merge | 36.6 ± 0.3 | 25.9 ± 0.4 | 4.3 ± 0.2 | 35.3 ± 1.4 | 79.3 ± 0.1 | 47.1 ± 1.6 | 14.5 ± 0.3 | 25.3 ± 1.6 | 16.8 ± 0.7 | 75.3 ± 0.1 | 36.9 ± 0.5 | 3 |

### SA-crop-type, 100% labels: accuracy on test

| Model | mIoU | Crop mIoU | Boundary IoU | Per-image IoU | Backgr. | Wheat | Small grain | Lucerne | Pastures | Pixel acc. | Val. mIoU | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24L LoRA r8 (reference) | 40.8 ± 1.1 | 30.6 ± 1.3 | 6.0 ± 0.5 | 39.9 ± 0.4 | 81.6 ± 0.2 | 53.8 ± 0.8 | 15.4 ± 2.7 | 31.7 ± 2.5 | 21.6 ± 2.3 | 78.2 ± 0.2 | 42.0 ± 0.5 | 3 |
| 24L + SATA-Merge | 40.3 ± 0.5 | 30.1 ± 0.6 | 5.2 ± 0.1 | 38.6 ± 0.7 | 81.2 ± 0.1 | 51.8 ± 1.9 | 17.9 ± 2.2 | 29.6 ± 2.0 | 21.0 ± 0.9 | 77.4 ± 0.7 | 41.1 ± 0.1 | 3 |

### SA-crop-type: speed and cost (A40, bf16 unless noted)

| Model | GFLOPs | Tokens processed | ms/img BS 1 | ms/img BS 8 | img/s BS 1 | img/s BS 8 | Merge overhead BS 1 (ms) | Merge overhead BS 8 (ms) | ms/img BS 8, fp32 | Peak memory BS 8 (MB) | Parameters (M) | Trainable (M) | Size fp16 (MB) | Training memory (MB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 24L LoRA r8 (reference) | 164 | 100.0% | 6.18 | 2.76 | 162 | 362 | 0.00 | 0.00 | 11.8 | 1,828 | 309.4 | 5.51 | 584 | 3,940 |
| 24L + SATA-Merge | 103 | 62.6% | 10.74 | 2.23 | 93 | 448 | 3.78 | 0.51 | 7.8 | 1,832 | 309.9 | 6.04 | 585 | 3,151 |
| Random control | 103 | 62.6% | 10.22 | 2.09 | 98 | 478 | 3.12 | 0.43 | 7.7 | 1,832 | 309.9 | 6.04 | 585 | 3,151 |
| SATA-Merge, no adapter | 102 | 62.6% | 10.53 | 2.22 | 95 | 450 | 3.81 | 0.51 | 7.8 | 1,829 | 309.4 | 5.51 | 584 | 3,124 |

| Model | Labels | Training time (min) | Epochs run | Best epoch |
|---|---|---|---|---|
| 24L LoRA r8 (reference) | 1% | 8.5 | 57, 60, 59 | 26, 29, 28 |
| 24L + SATA-Merge | 1% | 8.8 | 80, 62, 50 | 49, 31, 19 |
| 24L LoRA r8 (reference) | 10% | 8.4 | 37, 36, 44 | 6, 5, 13 |
| 24L + SATA-Merge | 10% | 7.8 | 36, 37, 38 | 5, 6, 7 |
| Random control | 10% | 9.3 | 58, 38, 37 | 27, 7, 6 |
| SATA-Merge, no adapter | 10% | 8.7 | 38, 48, 41 | 7, 17, 10 |
| 24L LoRA r8 (reference) | 25% | 11.8 | 34, 37, 35 | 3, 6, 4 |
| 24L + SATA-Merge | 25% | 12.7 | 38, 36, 44 | 7, 5, 13 |
| 24L LoRA r8 (reference) | 100% | 31.6 | 35, 37, 34 | 4, 6, 3 |
| 24L + SATA-Merge | 100% | 28.5 | 34, 34, 33 | 3, 3, 2 |

### Paired differences on test (pp, same seed)

| Comparison | Data | Metric | Seed 42 | Seed 123 | Seed 456 | Mean | Wins | Verdict |
|---|---|---|---|---|---|---|---|---|
| SATA-Merge vs 24L | HLS Burn Scars, 1% | main score | +0.53 | +17.18 | +0.57 | **+6.09** | 3/3 | better |
| SATA-Merge vs 24L | HLS Burn Scars, 1% | boundary IoU | +0.12 | +1.94 | +0.01 | **+0.69** | 3/3 | better |
| SATA-Merge vs 24L | HLS Burn Scars, 10% | main score | +0.22 | -1.24 | -2.11 | **-1.04** | 1/3 | no detectable difference |
| SATA-Merge vs 24L | HLS Burn Scars, 10% | boundary IoU | +0.55 | -0.05 | -2.59 | **-0.70** | 1/3 | no detectable difference |
| SATA-Merge vs 24L | HLS Burn Scars, 25% | main score | -0.97 | -0.64 | -1.79 | **-1.13** | 0/3 | worse |
| SATA-Merge vs 24L | HLS Burn Scars, 25% | boundary IoU | -2.11 | +0.20 | -5.15 | **-2.35** | 1/3 | no detectable difference |
| SATA-Merge vs 24L | HLS Burn Scars, 100% | main score | +2.30 | +1.10 | +0.08 | **+1.16** | 3/3 | better |
| SATA-Merge vs 24L | HLS Burn Scars, 100% | boundary IoU | +7.05 | +7.70 | +0.69 | **+5.15** | 3/3 | better |
| SATA-Merge vs 24L | SA-crop-type, 1% | main score | -0.78 | -0.07 | +0.67 | **-0.06** | 1/3 | no detectable difference |
| SATA-Merge vs 24L | SA-crop-type, 1% | boundary IoU | -0.52 | +0.06 | -0.05 | **-0.17** | 1/3 | no detectable difference |
| SATA-Merge vs 24L | SA-crop-type, 10% | main score | -1.34 | +0.03 | -0.66 | **-0.65** | 1/3 | no detectable difference |
| SATA-Merge vs 24L | SA-crop-type, 10% | boundary IoU | -0.65 | -0.09 | -1.00 | **-0.58** | 0/3 | worse |
| SATA-Merge vs 24L | SA-crop-type, 25% | main score | -0.27 | -0.59 | -0.74 | **-0.53** | 0/3 | worse |
| SATA-Merge vs 24L | SA-crop-type, 25% | boundary IoU | +0.02 | -0.30 | +0.35 | **+0.02** | 2/3 | no detectable difference |
| SATA-Merge vs 24L | SA-crop-type, 100% | main score | -1.33 | -0.18 | -0.05 | **-0.52** | 0/3 | worse |
| SATA-Merge vs 24L | SA-crop-type, 100% | boundary IoU | -0.89 | -1.04 | -0.43 | **-0.79** | 0/3 | worse |
| SATA-Merge vs random | HLS Burn Scars, 10% | main score | +1.07 | -0.40 | -1.12 | **-0.15** | 1/3 | no detectable difference |
| SATA-Merge vs random | HLS Burn Scars, 10% | boundary IoU | +0.37 | +0.84 | -0.24 | **+0.32** | 2/3 | no detectable difference |
| SATA-Merge vs random | SA-crop-type, 10% | main score | -0.17 | -0.37 | +0.29 | **-0.08** | 1/3 | no detectable difference |
| SATA-Merge vs random | SA-crop-type, 10% | boundary IoU | -0.93 | -0.17 | +0.16 | **-0.31** | 1/3 | no detectable difference |
| with vs without | HLS Burn Scars, 10% | main score | +0.08 | -0.55 | -0.21 | **-0.23** | 1/3 | no detectable difference |
| with vs without | HLS Burn Scars, 10% | boundary IoU | +0.46 | +0.45 | -1.30 | **-0.13** | 2/3 | no detectable difference |
| with vs without | SA-crop-type, 10% | main score | -0.26 | +0.32 | -0.25 | **-0.07** | 1/3 | no detectable difference |
| with vs without | SA-crop-type, 10% | boundary IoU | -0.28 | -0.63 | -0.43 | **-0.45** | 0/3 | no detectable difference |

### Token budget at inference: HLS Burn Scars, 10% labels (test, mean over seeds)

| Tokens kept | GFLOPs | ms/img | Moran's I, trained with merging: score / boundary IoU | Random, trained with merging: score / boundary IoU | Moran's I, added to plain 24L: score / boundary IoU | Random, added to plain 24L: score / boundary IoU |
|---|---|---|---|---|---|---|
| 100% | 731 | 11.44 | 77.8 / 13.1 | 78.5 / 13.7 | 79.2 / 14.0 | 79.2 / 14.0 |
| 75% | 599 | 11.24 | 78.2 / 13.4 | 78.5 / 13.3 | 78.8 / 13.6 | 77.9 / 11.7 |
| 60% | 522 | 9.57 | 78.3 / 13.5 | 78.3 / 13.2 | 78.5 / 13.3 | 77.1 / 11.0 |
| 44% | 445 | 8.78 | 78.1 / 13.3 | 78.3 / 13.0 | 77.6 / 12.3 | 76.5 / 10.3 |
| 33% | 395 | 8.20 | 78.0 / 13.0 | 78.3 / 12.9 | 76.9 / 11.2 | 76.2 / 10.0 |
| 25% | 359 | 7.36 | 77.7 / 12.4 | 78.1 / 12.7 | 75.9 / 9.9 | 76.0 / 10.0 |

### Token budget at inference: HLS Burn Scars, 100% labels (test, mean over seeds)

| Tokens kept | GFLOPs | ms/img | Moran's I, trained with merging: score / boundary IoU | Moran's I, added to plain 24L: score / boundary IoU | Random, added to plain 24L: score / boundary IoU |
|---|---|---|---|---|---|
| 100% | 731 | 11.44 | 85.5 / 22.9 | 84.3 / 17.1 | 84.3 / 17.1 |
| 75% | 599 | 11.24 | 85.7 / 23.1 | 83.9 / 16.7 | 82.6 / 13.6 |
| 60% | 522 | 9.57 | 85.7 / 22.9 | 83.3 / 15.8 | 81.8 / 12.4 |
| 44% | 445 | 8.78 | 85.4 / 22.3 | 81.9 / 14.2 | 80.5 / 11.4 |
| 33% | 395 | 8.20 | 85.0 / 21.4 | 80.9 / 12.5 | 80.0 / 11.0 |
| 25% | 359 | 7.36 | 84.7 / 20.6 | 79.3 / 10.4 | 79.4 / 10.5 |

### Token budget at inference: SA-crop-type, 10% labels (test, mean over seeds)

| Tokens kept | GFLOPs | ms/img | Moran's I, trained with merging: score / boundary IoU | Random, trained with merging: score / boundary IoU | Moran's I, added to plain 24L: score / boundary IoU | Random, added to plain 24L: score / boundary IoU |
|---|---|---|---|---|---|---|
| 100% | 164 | 2.79 | 34.6 / 3.6 | 33.9 / 3.7 | 35.4 / 3.9 | 35.4 / 3.9 |
| 75% | 137 | 2.81 | 34.7 / 3.5 | 34.5 / 3.6 | 35.2 / 3.8 | 34.8 / 3.6 |
| 60% | 120 | 2.40 | 34.6 / 3.4 | 34.7 / 3.6 | 34.4 / 3.6 | 34.5 / 3.5 |
| 44% | 103 | 2.23 | 34.7 / 3.3 | 34.8 / 3.7 | 33.7 / 3.4 | 34.0 / 3.4 |
| 33% | 91 | 2.07 | 34.8 / 3.3 | 34.8 / 3.7 | 33.4 / 3.3 | 33.3 / 3.3 |
| 25% | 83 | 1.86 | 34.7 / 3.3 | 34.7 / 3.6 | 32.6 / 3.3 | 32.6 / 3.2 |

### Token budget at inference: SA-crop-type, 100% labels (test, mean over seeds)

| Tokens kept | GFLOPs | ms/img | Moran's I, trained with merging: score / boundary IoU | Moran's I, added to plain 24L: score / boundary IoU | Random, added to plain 24L: score / boundary IoU |
|---|---|---|---|---|---|
| 100% | 164 | 2.79 | 38.8 / 5.3 | 40.8 / 6.0 | 40.8 / 6.0 |
| 75% | 137 | 2.81 | 39.5 / 5.3 | 40.6 / 5.7 | 39.7 / 5.1 |
| 60% | 120 | 2.40 | 40.0 / 5.3 | 40.2 / 5.3 | 39.2 / 4.8 |
| 44% | 103 | 2.23 | 40.3 / 5.2 | 39.3 / 4.9 | 38.5 / 4.5 |
| 33% | 91 | 2.07 | 40.5 / 5.2 | 38.5 / 4.5 | 38.3 / 4.5 |
| 25% | 83 | 1.86 | 40.3 / 5.1 | 37.9 / 4.4 | 37.7 / 4.4 |

