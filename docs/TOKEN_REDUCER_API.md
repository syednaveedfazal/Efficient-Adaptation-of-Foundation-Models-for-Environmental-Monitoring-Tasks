# Adding a token-reduction method (ALGM, CTS, ToMe, …)

Every method runs on the same backbone (Prithvi-EO-2.0-300M, 24 blocks, LoRA r8, FCN head), is measured by the same two scripts,
and lands in the same table: `results/exp1_sata/kpis.csv`. You write one class; the training, evaluation and timing code does not
need to know about it.

## 1. Write the class

Create `src/models/token_reduction/<method>.py`:

```python
from src.models.token_reduction.base import TokenReducer


class MyMethod(TokenReducer):
    # False: reductions stack (ToMe, ALGM). True: the full grid is restored before each reduce (SATA-Merge).
    refresh = False

    def __init__(self, keep_ratio=0.5, blocks=(8,), my_option=1.0):
        super().__init__(keep_ratio=keep_ratio, blocks=blocks)
        self.my_option = my_option

    def reduce(self, x, grid_hw, block_idx):
        # x: (B, 1 + N, C), called right before block `block_idx`. Token 0 is CLS and must stay first.
        # The other tokens are in raster order as long as the grid is full.
        x_small, idx = ...
        return x_small, {"idx": idx}      # state: whatever restore needs; None = nothing was reduced

    def restore(self, x_small, state):
        # Undo exactly one reduce call: same number and order of tokens as that call received.
        return x_full
```

Register it in `src/models/token_reduction/__init__.py`:

```python
REDUCER_REGISTRY = {"sata_merge": SataMerge, "my_method": MyMethod}
```

What the encoder does for you (`src/models/token_reduction/segmentor.py`):

- It calls `reduce` before every block listed in `token_reduction.blocks`, and `restore` for all open states before the FCN head,
  which always receives the full 32×32 or 16×16 grid.
- It passes `state["attn_mask"]`, if there is one, to the following blocks. Use this for size-weighted attention (ToMe).
- `self.encoder.blocks[i]` gives you the block's own layers, for example `norm1` or `attn.qkv` for attention keys.
- `stats()` is inherited: tokens per block and, while profiling, the time spent in `reduce` and `restore`.

Two rules are easy to break: keep CLS at index 0, and return the same token count for every image of a batch.
`tests/test_sata_merge.py` has a toy method (`_DropHalf`) that goes through the whole harness; copy that test for your class.

## 2. Select it in a config

Copy `configs/exp1_sata/burn_lora24.yaml` or `sacrop_lora24.yaml`, give it a new `run_tag`, and set:

```yaml
model:
  name: prithvi_token_reduction
  params:
    token_reduction:
      method: my_method            # none = unmerged reference
      keep_ratio: 0.4375           # share of patch tokens kept
      blocks: [8]                  # blocks before which reduce() is called
      my_option: 1.0               # any other key goes to your constructor
    adapter: {spatial_conv: false} # the TopoLoRA adapter belongs to SATA-Merge's recipe, not to the backbone
```

| Key | Meaning |
| --- | --- |
| `token_reduction.method` | Name in `REDUCER_REGISTRY`, or `none` |
| `token_reduction.keep_ratio` | Kept patch tokens / all patch tokens, CLS not counted |
| `token_reduction.blocks` | Blocks (0–23) before which tokens are reduced |
| `token_reduction.mode`, `scorer`, `center`, `merge_op`, `unmerge` | SATA-Merge only: `token` or `window`; `moran`, `random` or `geary`; centre features first; `mlerp` or `mean`; `delta` or `replace` |

## 3. Train, evaluate, time

```bash
# 1. train (writes to the folders named in the config's trainer section)
python scripts/train.py --config <config.yaml> --split_json data/splits/seed_42/split_010pct.json

# 2. accuracy: adds one row to results/exp1_sata/kpis.csv and writes evals/<run_id>.json with the confusion matrices
python scripts/eval_kpis.py --config <config.yaml> --ckpt <file.ckpt> \
    --split_json data/splits/seed_42/split_010pct.json --model "24L + MyMethod"

# 3. speed: once per architecture, on an A40; fills the efficiency columns of all matching rows
python scripts/bench_kpis.py --configs <config.yaml>

# token-budget curve without retraining: same two scripts with a list of keep ratios
python scripts/eval_kpis.py --config <config.yaml> --ckpt <file.ckpt> --split_json <split.json> --model "24L + MyMethod" \
    --keep_ratios 1.0 0.75 0.6 0.4375 0.33 0.25 --csv results/exp1_sata/sweep.csv
python scripts/bench_kpis.py --configs <config.yaml> --keep_ratios 1.0 0.75 0.6 0.4375 0.33 0.25 --precisions bf16
```

Run the bench with nothing else of yours on the node: single-image timings depend on the CPU as well.

## 4. Settings to match for a fair comparison

| | |
| --- | --- |
| Backbone | Prithvi-EO-2.0-300M, 24 blocks, LoRA r8 / α8 on `attn.qkv`, `attn.proj`, `mlp.fc1`, `mlp.fc2`, FCN head |
| Token budget | keep ratio 0.4375: 449 of 1,025 tokens (burn scars), 113 of 257 (SA-crop), CLS included |
| Blocks | 0–7 see all tokens; SATA-Merge starts at block 8 and refreshes at 12, 16 and 20 |
| Training | AdamW, lr 2e-4, weight decay 1e-2, at most 100 epochs, patience 30, `16-mixed`; batch 4 (burn) or 8 (SA-crop); CE + Dice, 0.5 each; burn class weights [1, 8] |
| Selection | best validation score: `val/burn_iou_pooled`, or `val/mean_iou_pooled` for SA-crop. The test set is only reported |
| Seeds and labels | 42, 123, 456; 1%, 10%, 25% and 100%; compare runs with the same seed |
| SA-crop | always 5 classes: `class_remap: [0,3,4,0,0,0,2,1,0,0]` |

If your method merges at other blocks, compare at equal `kept_token_ratio` or equal GFLOPs, not at equal `keep_ratio`.

## 5. Columns of `kpis.csv`

One row per run. A row with the same `run_id` replaces the old one. `sweep.csv` has the same columns, with one row per run and keep
ratio. Scores are fractions (0.79 = 79%) and are pooled over all pixels of the split unless noted. Empty = not applicable, or not
measured yet.

**Identification**

| Column | Meaning |
| --- | --- |
| `run_id` | Checkpoint folder, plus `@<tag>` and `@keep<ratio>` for variants of one checkpoint |
| `model`, `method` | Label for tables; `token_reduction.method` |
| `dataset`, `label_pct`, `seed` | `burn_scar` or `sa_crop`; 1, 10, 25 or 100; seed of the training split |
| `keep_ratio`, `reduce_blocks`, `adapter`, `token_reduction` | Setting used in this evaluation; the last one is the full config block |
| `reused` | `y` = checkpoint from an earlier study, `n` = trained in this experiment |
| `arch_key` | Links the row to its timing in `bench.json` |
| `config`, `ckpt`, `eval_precision`, `n_val`, `n_test` | Provenance and number of images |

**Accuracy**, each with the prefix `val_` or `test_`

| Column | Meaning |
| --- | --- |
| `score` | Main score: burn IoU (burn scars) or mIoU over 5 classes (SA-crop) |
| `miou`, `crop_miou`, `pixel_acc` | mIoU over all classes; mIoU over classes 1–4 (SA-crop); pixel accuracy |
| `iou_c0` … `iou_c4` | IoU per class; also `precision_c*`, `recall_c*`, `f1_c*`. Burn scars: 0 = not burned, 1 = burned. SA-crop: 0 = background and rare crops, 1 = wheat, 2 = small grain grazing, 3 = lucerne/medics, 4 = planted pastures |
| `boundary_iou` | IoU of the 3-pixel bands inside the class edges of ground truth and prediction: burn class, or mean of the 5 classes. Per class in `boundary_iou_c*` |
| `per_image_iou` | Mean over images: burn IoU, or mIoU over the classes present in the image |
| `iou_small`, `iou_medium`, `iou_large` | Burn scars only: IoU by size of the true scar, < 1,000 px, 1,000–10,000 px, > 10,000 px |

**Tokens and speed** (one measurement per architecture: A40, LoRA folded into the weights, median of 3 × 100 iterations)

| Column | Meaning |
| --- | --- |
| `tokens_per_block` | Tokens entering each block, CLS included: `1025x8 449x16` = 8 blocks with 1,025 tokens, then 16 with 449 |
| `kept_token_ratio` | Mean over the 24 blocks, relative to the full grid: the best single number for how much was reduced |
| `gflops_total`, `gflops_encoder` | Forward pass for one image, 2 × MACs; encoder with merging only |
| `ms_img_*`, `img_s_*`, `peak_mem_mb_*` | Milliseconds per image, images per second, peak memory. Suffix `bs1` = batch 1, `bsL` = larger batch (`bs_large`: 4 for burn scars, 8 for SA-crop); `fp32` or `bf16` |
| `merge_overhead_ms_img_bs1`, `_bsL` | Time spent in `reduce` and `restore`, timed separately with GPU synchronisation (bf16). Already part of `ms_img`; do not add it |
| `params_total`, `params_trainable`, `model_size_mb_fp16` | Parameters before folding; size of the folded model |
| `tf32_matmul`, `gpu` | TF32 setting and GPU of the timing run |

**Training** (from the training logs)

| Column | Meaning |
| --- | --- |
| `train_time_s`, `peak_train_vram_mb` | Wall time of `trainer.fit`; peak allocated memory |
| `epochs_run`, `best_epoch` | Epochs trained; index (from 0) of the selected epoch. The depth/merge study's `epochs_run` is one higher, because it counted the final validation pass |
