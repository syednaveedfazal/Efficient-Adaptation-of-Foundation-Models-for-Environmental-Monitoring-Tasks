"""
Tables for REPORT.md, from kpis.csv and sweep.csv. Scores in percent, differences in percentage points (pp).

    python scripts/exp1_sata/make_tables.py > results/exp1_sata/report_tables.md
"""

import math
import statistics
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from plot_kpis import BUDGETS, COMPARISONS, CURVES, SEEDS, SWEPT, Data, mean, val, verdict  # noqa: E402

NAMES = {"ref": "24L LoRA r8 (reference)", "main": "24L + SATA-Merge", "random": "Random control", "noadapter": "SATA-Merge, no adapter"}
DS = {"burn": "HLS Burn Scars", "sacrop": "SA-crop-type"}
ACCURACY = {
    "burn": [("test_score", "Burn IoU"), ("test_boundary_iou", "Boundary IoU"), ("test_per_image_iou", "Per-image IoU"),
             ("test_iou_small", "IoU small"), ("test_iou_medium", "IoU medium"), ("test_iou_large", "IoU large"),
             ("test_precision_c1", "Precision"), ("test_recall_c1", "Recall"), ("test_pixel_acc", "Pixel acc."), ("val_score", "Val. burn IoU")],
    "sacrop": [("test_score", "mIoU"), ("test_crop_miou", "Crop mIoU"), ("test_boundary_iou", "Boundary IoU"),
               ("test_per_image_iou", "Per-image IoU"), ("test_iou_c0", "Backgr."), ("test_iou_c1", "Wheat"), ("test_iou_c2", "Small grain"),
               ("test_iou_c3", "Lucerne"), ("test_iou_c4", "Pastures"), ("test_pixel_acc", "Pixel acc."), ("val_score", "Val. mIoU")],
}


def ms(v):
    """mean ± standard deviation over seeds, in percent"""
    if not v:
        return "–"
    v = [100 * x for x in v]
    return f"{mean(v):.1f} ± {statistics.stdev(v):.1f}" if len(v) > 1 else f"{v[0]:.1f}"


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def main():
    D = Data()
    print(f"Configuration of SATA-Merge: {D.chosen or 'not chosen yet (A shown)'}\n")
    for ds in DS:
        for pct in BUDGETS:
            models = [m for m in NAMES if (ds, pct, m) in D.runs]
            if not models:
                continue
            print(f"### {DS[ds]}, {pct}% labels: accuracy on test\n")
            table(["Model", *(n for _, n in ACCURACY[ds]), "Seeds"],
                  [[NAMES[m], *(ms(D.get(ds, pct, m, c)) for c, _ in ACCURACY[ds]), str(len(D.runs[ds, pct, m]))] for m in models])
        L = 4 if ds == "burn" else 8
        cols = [("gflops_total", "GFLOPs", "{:.0f}", 1), ("kept_token_ratio", "Tokens processed", "{:.1f}%", 100),
                ("ms_img_bs1_bf16", "ms/img BS 1", "{:.2f}", 1), (f"ms_img_bsL_bf16", f"ms/img BS {L}", "{:.2f}", 1),
                ("img_s_bs1_bf16", "img/s BS 1", "{:.0f}", 1), ("img_s_bsL_bf16", f"img/s BS {L}", "{:.0f}", 1),
                ("merge_overhead_ms_img_bs1", "Merge overhead BS 1 (ms)", "{:.2f}", 1),
                ("merge_overhead_ms_img_bsL", f"Merge overhead BS {L} (ms)", "{:.2f}", 1),
                ("ms_img_bsL_fp32", f"ms/img BS {L}, fp32", "{:.1f}", 1), ("peak_mem_mb_bsL_bf16", f"Peak memory BS {L} (MB)", "{:,.0f}", 1),
                ("params_total", "Parameters (M)", "{:.1f}", 1e-6), ("params_trainable", "Trainable (M)", "{:.2f}", 1e-6),
                ("model_size_mb_fp16", "Size fp16 (MB)", "{:.0f}", 1), ("peak_train_vram_mb", "Training memory (MB)", "{:,.0f}", 1)]
        print(f"### {DS[ds]}: speed and cost (A40, bf16 unless noted)\n")
        table(["Model", *(n for _, n, _, _ in cols)],
              [[NAMES[m], *(f.format(k * mean(v)) if (v := D.get(ds, "10", m, c)) else "–" for c, _, f, k in cols)]
               for m in NAMES if (ds, "10", m) in D.runs])
        table(["Model", "Labels", "Training time (min)", "Epochs run", "Best epoch"],
              [[NAMES[m], f"{pct}%", f"{mean(D.get(ds, pct, m, 'train_time_s')) / 60:.1f}",
                *(", ".join(f"{int(val(D.runs[ds, pct, m][s], c))}" for s in SEEDS if s in D.runs[ds, pct, m]) for c in ("epochs_run", "best_epoch"))]
               for pct in BUDGETS for m in NAMES if (ds, pct, m) in D.runs])

    print("### Paired differences on test (pp, same seed)\n")
    rows = []
    for a, b, label in COMPARISONS:
        for ds in DS:
            for pct in BUDGETS:
                A, B = D.runs.get((ds, pct, a), {}), D.runs.get((ds, pct, b), {})
                seeds = [s for s in SEEDS if s in A and s in B]
                for col, metric in (("test_score", "main score"), ("test_boundary_iou", "boundary IoU")):
                    if seeds:
                        d = [100 * (val(A[s], col) - val(B[s], col)) for s in seeds]
                        rows.append([label.split("\n")[1], f"{DS[ds]}, {pct}%", metric, *(f"{x:+.2f}" for x in d), *["–"] * (3 - len(d)),
                                     f"**{mean(d):+.2f}**", f"{sum(x > 0 for x in d)}/{len(d)}", verdict(d)])
    table(["Comparison", "Data", "Metric", *(f"Seed {s}" for s in SEEDS), "Mean", "Wins", "Verdict"], rows)

    for ds in DS:
        for pct in SWEPT:
            have = [(n, lab) for n, _, _, lab in CURVES if (ds, pct, n) in D.sweep]
            if not have:
                continue
            print(f"### Token budget at inference: {DS[ds]}, {pct}% labels (test, mean over seeds)\n")
            keeps = sorted({k for n, _ in have for k in D.sweep[ds, pct, n]}, reverse=True)
            out = []
            for k in keeps:
                cell = {n: list(D.sweep[ds, pct, n].get(k, {}).values()) for n, _ in have}
                eff = next((c for c in cell.values() if c and not math.isnan(val(c[0], "ms_img_bsL_bf16"))), None)
                out.append([f"{100 * k:.0f}%", f"{val(eff[0], 'gflops_total'):.0f}" if eff else "–", f"{val(eff[0], 'ms_img_bsL_bf16'):.2f}" if eff else "–",
                            *(f"{100 * mean([val(r, 'test_score') for r in cell[n]]):.1f} / {100 * mean([val(r, 'test_boundary_iou') for r in cell[n]]):.1f}"
                              if cell[n] else "–" for n, _ in have)])
            table(["Tokens kept", "GFLOPs", "ms/img", *(f"{lab}: score / boundary IoU" for _, lab in have)], out)


if __name__ == "__main__":
    main()
