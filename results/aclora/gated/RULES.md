# Per-bin rank gates — rules fixed before running (2026-11-04)

Model: LoRA r=8, y = Wx + B diag(g_k) A x, g_k = 1 + 10 * delta_k, delta starts at 0.
One gate per bin (4, combined score) and rank direction (8) in each of the 96 matrices:
3,072 numbers on top of the 3,145,728 adapter parameters. cls and invalid tokens keep gate 1.

Arms, seeds 42/123/456, split_010pct and split_025pct (12 runs):
- gated_combined_r8           bins from the combined score
- gated_combined_r8_shuffled  same gates, bins permuted within each image every forward

Baselines (already exist, same training length, 100 epochs / patience 15):
- 10%: lora_r8_reimpl, same code path (0.674 / 0.690 / 0.711, mean 0.692)
- 25%: official LoRA r8 (0.732 / 0.761 / 0.751, mean 0.748)

Why: routed experts mixed two effects, specialisation and less rank per token. Here every
token keeps rank 8 and trains A and B, so specialisation is the only thing that changes.

gate_scale = 10 was chosen before running: at the base learning rate gates could drift
only about 0.15-0.4 in a whole run, which would make "gates stayed near 1" uninformative.
It is not tuned; any other value would be a new experiment.

Prediction: ties r8. 10%: 0.685-0.70. 25%: 0.74-0.755. Real and shuffled gates within noise.

Reading, per label level, paired by seed:
- gated > r8 and > shuffled in 3/3 seeds -> candidate result; confirm on new seeds before
  any claim (many variants have now been tried, so one win can be luck)
- gated > r8 but not > shuffled -> gain comes from the extra dials, not autocorrelation
- otherwise -> drop the adapter idea; next is the AC-weighted loss (option 2)

Check on the gates (does not change the reading): spread of gates across bins, real vs
shuffled. Near-equal spread means the bins are not being used.
