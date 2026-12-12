# Routed AC-LoRA at 25% labels — rules fixed before running (2026-11-03)

Arms (seeds 42/123/456, split_025pct): routed_combined_2112 (shared 2 + experts 2/1/1/2,
combined score), routed_combined_2112_shuffled, lora_r4. Baselines: official LoRA r8
(0.732/0.761/0.751, mean 0.748) and r16 (0.725/0.760/0.761, mean 0.749) in results/metrics.

Why: at 25% r8 = r16, so per-token rank matters less and the routed rank penalty seen
at 10% should shrink. Fairest remaining test of the experts.

Prediction: routed ~ shuffled ~ r4, about 0.735-0.745, slightly below r8.

Reading (per-seed, paired):
- routed > LoRA r8 and > shuffled in 3/3 seeds -> AC-LoRA helps at 25%, follow up
- routed > shuffled in 3/3 but not > r8 -> score carries something, method not useful
- otherwise -> same result as 10%, stop
