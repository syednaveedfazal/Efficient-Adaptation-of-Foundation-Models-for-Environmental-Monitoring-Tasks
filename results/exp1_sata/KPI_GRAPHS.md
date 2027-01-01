# KPI graphs — how to read them

Open this file in the Markdown preview to see all graphs on one page. Redraw them after any new run with

```bash
python scripts/exp1_sata/plot_kpis.py
```

**Colours are the same everywhere:** grey = 24L LoRA r8 without merging (the reference), blue = SATA-Merge, orange = random control
(same number of merged tokens, chosen at random), aqua = SATA-Merge without the adapter.
All scores are on the test set, in percent. Three seeds are three complete trainings; a gap smaller than their spread is not a finding.

## 1. Start here: every KPI side by side

One graph per dataset and share of training labels. One row per model. Top row: quality, where further right is better. The two rows below:
speed and cost, where a shorter bar is better. The random control and the version without the adapter were trained at 10% labels only.

![Burn scars, 1%](figures/kpi_overview_burn_001.png)
![Burn scars, 10%](figures/kpi_overview_burn_010.png)
![Burn scars, 25%](figures/kpi_overview_burn_025.png)
![Burn scars, 100%](figures/kpi_overview_burn_100.png)
![SA-crop, 1%](figures/kpi_overview_sacrop_001.png)
![SA-crop, 10%](figures/kpi_overview_sacrop_010.png)
![SA-crop, 25%](figures/kpi_overview_sacrop_025.png)
![SA-crop, 100%](figures/kpi_overview_sacrop_100.png)

## 2. Does merging still work with few labels?

Accuracy against the share of labels used for training: 1%, 10%, 25% and 100%. The grey strip gives the same-seed difference between
SATA-Merge and the unmerged model at each step; bold means it counts by the decision rule below. At 1% the models see only 5 burn-scar or
30 crop images, so the seeds differ a lot there.

![Score against labels](figures/score_vs_labels.png)

## 3. Is a difference real?

Each dot compares two models trained with the same seed. Right of zero, SATA-Merge is better. The rule of this experiment: a change counts
only if all three seeds agree **and** the mean is at least 0.5 percentage points from zero (outside the grey band).
An arrow at the edge marks a seed that lies outside the scale; its value is written next to it.

![Paired differences](figures/paired_differences.png)

## 4. What does the speed cost in accuracy?

Up and to the left is better: more accurate and faster. Each point on a curve is the same trained model with a different share of its tokens
kept, from 100% (right) to 25% (left). Filled points: trained with merging. Hollow points: merging added to a plain model without retraining.

![Burn scars, 10%, latency](figures/iou_vs_latency_burn_010.png)
![Burn scars, 100%, latency](figures/iou_vs_latency_burn_100.png)
![SA-crop, 10%, latency](figures/iou_vs_latency_sacrop_010.png)
![SA-crop, 100%, latency](figures/iou_vs_latency_sacrop_100.png)

The same against GFLOPs, which do not depend on the GPU:
[burn 10%](figures/iou_vs_gflops_burn_010.png) · [burn 100%](figures/iou_vs_gflops_burn_100.png) ·
[SA-crop 10%](figures/iou_vs_gflops_sacrop_010.png) · [SA-crop 100%](figures/iou_vs_gflops_sacrop_100.png)

## 5. How far can the tokens be cut?

The same curves against the share of tokens kept. Blue above orange means that Moran's I chooses better tokens than chance.
The lower row shows the same for class borders. Use this graph to compare other methods at an equal token budget.

![Burn scars](figures/token_budget_burn.png)
![SA-crop](figures/token_budget_sacrop.png)

## 6. Where are the gains and losses?

![SA-crop classes](figures/per_class_iou_sacrop.png)
![Burn scar sizes](figures/iou_by_size_burn.png)

Small scars (n = 11) are below the size of a few tokens; no model finds them, so do not compare models there.

## 7. Did training go well?

Top: validation score per epoch; the marker is the epoch that was kept. Bottom: training loss. A training loss that keeps falling while the
validation score stays flat means that the extra epochs only fit the training images.

![Burn scars, 1%](figures/training_curves_burn_001.png)
![Burn scars, 10%](figures/training_curves_burn_010.png)
![Burn scars, 25%](figures/training_curves_burn_025.png)
![Burn scars, 100%](figures/training_curves_burn_100.png)
![SA-crop, 1%](figures/training_curves_sacrop_001.png)
![SA-crop, 10%](figures/training_curves_sacrop_010.png)
![SA-crop, 25%](figures/training_curves_sacrop_025.png)
![SA-crop, 100%](figures/training_curves_sacrop_100.png)

## 8. How the method was chosen, and what it merges

Stage 5a compared four merge settings on validation data; the fastest one that stays within 1 point of the reference on both datasets is used.

![Stage 5a](figures/stage5a_choice.png)

Which tokens are merged on real images, and whether the rule spares class borders:

![Background check](figures/morans_background.png)

[Merge maps, burn scars](figures/merge_maps_burn.png) · [Merge maps, SA-crop](figures/merge_maps_sacrop.png)
