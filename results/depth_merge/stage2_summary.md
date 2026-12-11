## Stage 2 — merge schedule on First-6 (10%, seed 42; selection on val)

| Schedule | merged blocks | ms/img BS4 bf16 | val pooled | Δ vs unmerged | qualifies |
| --- | --- | --- | --- | --- | --- |
| none | — | 3.21 | 0.6526 | — | (reference) |
| late | none (start ≥ k) | — | — | — | no merging |
| mid | 2–5 | 2.43 | 0.6748 | +0.0222 | yes |
| dense | 2–5 | 2.75 | 0.6597 | +0.0070 | yes |

**Chosen schedule: mid**
