# Depth/merge study — log

**Phase 1 (2026-12-02).** Protocol confirmed (seeds 42/123/456, dev-select / test-report, pooled burn IoU, patience 30).
`eval_full.py` reproduces all six 10% checkpoints (24L LoRA r8, First-12 no KD) to ≤ 1e-4 → PASS (0.7918 / 0.7966).
Prithvi-100M-TL = TerraTorch `prithvi_eo_v2_100_tl`, same 6 HLS bands; weights downloaded. Home quota 94.5/100 GB → new runs use slim checkpoints.

**Phase 2.** `scripts/bench_latency.py`: 21 architectures on A40, LoRA folded (0 modules left), BS 1/4 × fp32/bf16, TF32 matmul off (PyTorch default).
BS 4 bf16 ms/img: 24L 11.69, 24L+Exp1B 8.64, First-12 6.04, First-8 4.15, First-6 3.22, First-12 mid 4.47, Prithvi-100M 4.19 — `dense` is slower than `mid` despite equal FLOPs (routing overhead), and merging gains little at BS 1.
**Phases 3–4.** first-k + merge schedules, slim checkpoints, 16/16 tests pass. GPU estimate ≈ 36 GPU-h (< 60) → Stage 1 submitted (30 runs, jobs in `jobs_stage1.txt`).

**Stage 1 (done 21:35).** 30 new runs, 6.7 GPU-h (estimate 11.7). All k pass the val rule (24L val means are low: 0.670 at 10%, 0.785 at 100%) → **k\* = 6**.
Test: at 100% every First-k ≥ 24L (First-6 0.854 vs 0.843); at 10% First-6 trails 24L by 2.6 pts (0.766 vs 0.792) while First-10/12 match it — val and test disagree on the small-k models at 10%.
Seed 42 runs often peak at epochs 15–17 and early-stop; several seed 123/456 runs hit the 100-epoch cap still improving.

**Stage 2 (done 21:50).** First-6, 10%, seed 42, val: none 0.653, mid 0.675 (2.43 ms), dense 0.660 (2.75 ms); `late` = no merging on k=6. → **schedule = mid** (fastest within 1 pt).
**Stage 3 submitted (21:55).** 72 runs (+ First-12 + mid, seed 42, 10%), order 10 → 100 → 25 → 1 → 50; `jobs_stage3.txt`.

**Stage 3 (done 2026-12-03).** 73 runs, 11.3 GPU-h (estimate 22.1), no failures after ECC resubmits.
Main model (First-6 + mid, 2.43 ms, 4.8× faster) misses the main claim: −2.5 / −3.0 / −0.6 pts vs 24L at 10 / 25 / 100%.
Prithvi-100M (4.19 ms) is more accurate than the main model at every budget. Open: extra 1% seeds (rule triggered, needs decision).
**Phase 6.** `REPORT.md` + `label_scaling.png`, `iou_vs_latency_010/100.png`, `depth_curve.png`, `report_tables.md`.
