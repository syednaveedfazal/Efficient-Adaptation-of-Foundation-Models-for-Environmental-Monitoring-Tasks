# Depth/merge study — log

**Phase 1 (2026-12-02).** Protocol confirmed (seeds 42/123/456, dev-select / test-report, pooled burn IoU, patience 30).
`eval_full.py` reproduces all six 10% checkpoints (24L LoRA r8, First-12 no KD) to ≤ 1e-4 → PASS (0.7918 / 0.7966).
Prithvi-100M-TL = TerraTorch `prithvi_eo_v2_100_tl`, same 6 HLS bands; weights downloaded. Home quota 94.5/100 GB → new runs use slim checkpoints.
