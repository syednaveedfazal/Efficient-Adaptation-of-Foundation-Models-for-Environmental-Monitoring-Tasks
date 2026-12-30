# Experiment 1 (SATA-Merge on 24-block Prithvi) — log

**Phase 1 (2026-12-30).** All 18 checkpoints needed for reuse exist (24L LoRA r8 on both datasets, 24L + Exp 1B on burn scars; 10% and 100%, 3 seeds).
Every one reproduces within ±0.003 (largest difference 0.0022, only for merged models); 10% test means 0.7918 / 0.7813 / 0.3535 against 0.792 / 0.781 / 0.3535 in the plan → PASS.
Missing: 24L + merge on SA-crop. Three differences between the plan and the code are listed in `SETUP.md` §5. GPU estimate ≈ 8–10 GPU-h (limit 40).

**Phase 2.** `eval_kpis.py`, `bench_kpis.py` and `docs/TOKEN_REDUCER_API.md` are ready; 18 reused rows with timings are in `kpis.csv`. Timing repeats agree within 0.4%.
A40, bf16, larger batch (ms/img, 24L → A / B / C / D): burn scars 11.53 → 8.70 / 7.98 / 8.41 / 7.63; SA-crop 2.76 → 2.23 / 2.09 / 2.15 / 1.99.
At batch 1 merging helps little on burn scars (12.6 → 9.8–11.4 ms) and makes SA-crop slower (6.2 → 9.8–11.5 ms): routing costs more than it saves there.

**Phase 3.** SATA-Merge as a `TokenReducer` with `token` and `window` mode and `moran`, `random`, `geary` scoring. 32/32 tests pass.
In deterministic mode the new code gives exactly the logits of the old Exp 1B code. Token mode is sensitive to rounding: noise of 1e-7 can re-route tokens with
nearly equal scores, so test 7 (folded LoRA) replays the routing, and the evaluation uses deterministic kernels.

**Phase 4.** Moran's I at block 8, keep ratio 0.4375: border tokens are merged less often than by chance (burn 43% vs 71%, SA-crop 62% vs 72%, token mode).
Uniform background near the image mean scores high and is merged (90% of the closest tenth), so it is not wrongly kept; `geary` maps are not needed.
Centring the features, as the plan describes it, would be worse: 56% of burn border tokens merged instead of 43%. Token-mode groups are contiguous in only 28% of cases.
