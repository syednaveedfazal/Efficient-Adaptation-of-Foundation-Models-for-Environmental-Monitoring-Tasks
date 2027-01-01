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

**Stage 5a (10%, seed 42, validation).** 7 new runs, 1.0 GPU-h (estimate 1.3). Validation score against unmerged 24L, burn scars / SA-crop:
A +0.78 / −0.60 pt, B −1.01 / −0.91, C −0.31 / −1.38, D −0.97 / −1.58. Only **A** (Exp 1B: token mode, blocks 8, 12, 16, 20) is within 1.0 pt on both → chosen.
It is a close call on one seed: B misses the limit on burn scars by 0.011 pt and would be 7% faster. A also has the best mean validation score.
**Stage 5b submitted:** 17 runs (the burn-scar main runs are the reused Exp 1B checkpoints). From here on nothing is committed, at the user's request.

**Label budgets extended (on request).** 1% and 25% labels join the plan's 10% and 100% for the main comparison, 24L against SATA-Merge A. 18 more checkpoints
are reused (burn scars: both models; SA-crop: 24L) and 6 SA-crop runs are trained. Estimate 1.5 GPU-h. The random control and the no-adapter ablation stay at 10%.

**Stage 5b and the added label budgets are done.** 17 + 6 runs, none failed; 3.8 GPU-h (estimate 4.3) and 1.3 GPU-h (estimate 1.5). `kpis.csv` has 66 rows.
Test, SATA-Merge minus 24L at 1 / 10 / 25 / 100% labels: burn scars +6.1 / −1.0 / −1.1 / +1.2 pp, SA-crop −0.1 / −0.7 / −0.5 / −0.5 pp. The +6.1 comes from one seed (+17.2; the others +0.5 and +0.6).
At 10% labels neither the Moran's I rule (against random: −0.1 pp on both datasets) nor the adapter (−0.2 and −0.1 pp) makes a detectable difference.
Reproduction of the added checkpoints: 16 of 18 within ±0.003; two merged 1% burn models miss by 0.0003 and 0.0006 (`SETUP.md` §3). Fixed: the no-adapter rows had lost the end of their label.
**Stage 6 started:** 4 evaluation jobs, then the timing job.

**Stage 6 done.** 288 evaluations and all timings, 1.33 GPU-h (estimate 1.3). The sweep at keep 0.4375 equals `kpis.csv`, and post-hoc at 100% equals the unmerged model.
Added to a plain 24L model, Moran's I beats random at keep 0.4375 by 1.1 / 1.4 pp (burn 10% / 100%) and 0.8 pp (SA-crop 100%), 3/3 seeds each; not on SA-crop at 10%.
After training with merging there is no difference. Batch-1 times moved by up to 8% between two timing sessions.
**Report:** `REPORT.md`, graphs in `KPI_GRAPHS.md`. Total 7.7 GPU-h. Nothing committed since phase 4, at the user's request.
