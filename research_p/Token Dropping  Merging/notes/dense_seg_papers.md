# Dense Semantic Segmentation Token Merging / Sharing Papers — Technical Analysis

> **Scope & Purpose:** Detailed, strictly source-verified extraction of four dense semantic segmentation token-reduction papers (`ALGM`, `ClustViT`, `CTS`, `Segformer++`), plus an assessment of their applicability and competitor-baseline feasibility on EAFM's **Prithvi-EO-2.0-300M** (`24L` ViT-L, `embed_dim=1024`, `num_heads=16`, `mlp_ratio=4.0`, `512×512` 6-band input, `16×16` patches $\rightarrow$ `32×32 = 1024` spatial tokens + `1` CLS token = `1025` tokens, `PrithviFCNDecoder` / `PrithviUNetDecoder`) burn-scar / EO segmentation codebase.

---

## Cross-Paper Quick Comparison

| Dimension | ALGM | ClustViT | CTS | Segformer++ |
| :--- | :--- | :--- | :--- | :--- |
| **arXiv / Year** | `arXiv:2406.09936v1` (Jun 2024) | `arXiv:2510.01948v2` (May 2026) | `arXiv:2306.02095v1` (Jun 2023; CVPR 2023) | `arXiv:2405.14467v1` (May 2024) |
| **Target Backbone** | Plain ViT (ViT-T/S/B/L, EVA ViT-G) | Plain ViT (ViT-t/s/b/l) | Plain ViT (ViT-Ti/S/B/L, DeiT-B, BEiT-B/L) | Hierarchical Segformer (MiT-B2, MiT-B5) |
| **Reduction Location** | Layer 1 (local) + mid-layer (global), betw. MHSA & MLP; all subsequent MHSA+MLP run reduced | Single injection point $ip_l$ between blocks; all subsequent MHSA+MLP run reduced | **Pre-encoder** (before Block 0); entire ViT (all MHSA+MLP) runs reduced | **Per-block inside Attention only** (after SR for $K,V$, directly on $Q$); MLP runs full-res |
| **Selection / Merging** | CLAP ($k \times k$ window mean cosine $> \tau$) + GBM (bipartite max-sim $> \tau$); $\tau = \mu_{\text{sim}} + \sigma_{\text{sim}}$ | Learned 2-layer Cluster MLP ($k+1$ logits $\rightarrow \arg\max$); class $0$ kept unclustered | Separate class-agnostic CNN (`EfficientNet-Lite0`) predicts single-class $2\times 2$ superpatches; top-$S$ bilinearly downsampled | Bipartite Soft Matching ($A \cdot B^T$) with per-stage rates $r_{q_i}, r_{(kv)_i}$; plus 2D Neighbor Merging ($2\times 2$ avg pool on $Q$) |
| **Unmerging / Reconstruction** | Once (post-decoder for Transformer decoders; pre-decoder for CNN decoders) via index duplication | Regenerator block (pre-decoder / per UPerNet tap): concat pre-merge residual + expanded rep $\rightarrow$ 2-layer GELU MLP | Bilinear upsample + rearrange $t_u$ (post-decoder for token heads; pre-decoder for CNN heads) | Per-block immediately after MHSA by copying merged token back to source positions |
| **Extra Params / Training** | **0 extra params**; works training-free or trained end-to-end (no aux loss) | Cluster MLP + Regenerator MLP; joint end-to-end training with pseudo-cluster CE loss ($\lambda = 0.1$) | Separate PolicyNet trained first (50k iters), then end-to-end segmentation training | **0 extra params**; works training-free (post-hoc) or during training |
| **Prithvi-EO-2.0-300M Feasibility** | **High** — direct plain ViT-L competitor; breaks FFN-only ceiling | **Medium** — requires full/joint training + binary-class tuning ($k \le 2$), Regenerator inspires decoder unmerging | **Low–Medium** — needs 6-band PolicyNet + full retraining; risks hurting thin burn edges | **Low (Not Viable)** — designed for hierarchical SRA + Conv-MLP; FFN stays unmerged at $N=1025$ |

---

## 1. ALGM: Adaptive Local-then-Global Token Merging

### Metadata
- **Full Title:** *ALGM: Adaptive Local-then-Global Token Merging for Efficient Semantic Segmentation with Plain Vision Transformers*
- **Authors:** Narges Norouzi, Svetlana Orlova, Daan de Geus, Gijs Dubbelman (Eindhoven University of Technology)
- **Venue / Year / arXiv ID:** `arXiv:2406.09936v1 [cs.CV]`, 14 Jun 2024 (no conference venue printed in the PDF). Code: `https://tue-mps.github.io/ALGM`.

### Target Backbones & Benchmarks
- **Backbones / Segmentation Models:** Plain ViTs (`ViT-T/S/B/L`, patch size `16`) with **Segmenter**, **SETR**, and **SegViT**; also **EVA** (`ViT-G`, 40 layers, 1.0B params) with **ViT-Adapter + Mask2Former**.
- **Datasets:** **ADE20K** (primary), **COCO-Stuff-10K**, **Cityscapes**, **Pascal-Context**.

### Where Reduction Happens
- Two-stage progressive merging inside the encoder, always placed **between MHSA and MLP** within a Transformer layer (Table 10b verifies `Betw. MHSA & MLP` outperforms `After MLP`: 46.4 vs. 46.0 mIoU on Seg-S / ADE20K):
  1. **Local merging (`CLAP`)** in **Layer 1** ($\mathcal{L}_1$): MHSA in $\mathcal{L}_1$ runs on all $N$ tokens; CLAP reduces tokens to $N' \le N$ before $\mathcal{L}_1$'s MLP. Layers $\mathcal{L}_2 \dots \mathcal{L}_{m-1}$ (both MHSA and MLP) and $\mathcal{L}_m$'s MHSA operate on $N'$ tokens.
  2. **Global merging (`GBM`)** in an **intermediate layer** ($\mathcal{L}_m$): reduces $N'$ to $N'' \le N'$ before $\mathcal{L}_m$'s MLP. Remaining layers $\mathcal{L}_{m+1} \dots \mathcal{L}_L$ (both MHSA and MLP) operate on $N''$ tokens.
- **Default layer placement (Table 7):**
  - Segmenter `ViT-T/S/B`: CLAP at layer `1`, GBM at layer `5`.
  - Segmenter `ViT-L` (24L): CLAP at layer `1`, GBM at layer `7`.
  - SegViT `ViT-L`: CLAP at layer `1`, GBM at layer `12`.
  - SETR `ViT-B` / `ViT-L`: CLAP at layer `1`, GBM at layer `5` / `13`.
  - EVA `ViT-G` (40L): CLAP at layer `1`, GBM at layers `11, 21, 31`.

### Selection / Merging Criterion & Equations
- **Feature used for similarity:** Token embeddings $X$ (output of MHSA, $T'_1$ / $T'_m$), which Table 10f shows yields higher mIoU than $K$, $Q$, or $V$ (`46.4` vs. `45.9`/`45.9`/`46.0` on Seg-S / ADE20K).
- **Motivation (Sec. 3.2, Fig. 2):** Analysis on ADE20K (Segmenter + ViT-S) shows that in Layer 1, cosine similarity within small local $k \times k$ windows strongly separates intra-class vs. inter-class token pairs, whereas global cosine similarity in early layers does not separate classes well and only becomes discriminative in deeper layers.
- **1) Conditional Local Average Pooling (`CLAP`, Sec. 3.3):**
  1. Reshape $T'_1 \in \mathbb{R}^{N \times d}$ to 2D grid $T'_{G1} \in \mathbb{R}^{\frac{H}{p} \times \frac{W}{p} \times d}$ and partition into $s = \frac{N}{k^2}$ non-overlapping windows $W = \{w_1, \dots, w_s\}$, default $k \times k = 2 \times 2$ (ablated against $4\times 4$, $8\times 8$, $2\times 1$, $2\times 4$ in Table 5a).
  2. For each window $w = \{t_1, \dots, t_{k^2}\}$, compute pairwise cosine similarities between all pairs of tokens $t_i \in w$ and take their mean $\mu_w$.
  3. Merge all tokens in window $w$ into a single token by **averaging** iff $\mu_w > \tau$, storing token indices for unmerging. Concatenate merged and non-merged tokens to form $T''_1 \in \mathbb{R}^{N' \times d}$.
- **2) Global Bipartite Merging (`GBM`, Sec. 3.3):**
  1. Split $T'_m \in \mathbb{R}^{N' \times d}$ into alternating sets $A = \{t_1, t_3, \dots, t_{N'-1}\}$ and $B = \{t_2, t_4, \dots, t_{N'}\}$.
  2. Construct a bipartite cosine similarity graph between $A$ and $B$; for each $A_i$, retain only the single edge to its most similar token $B_j \in B$.
  3. Unlike ToMe's fixed merge count, retain edges **only if cosine similarity $> \tau$**.
  4. Merge connected tokens by **averaging**, store indices, and concatenate to obtain $T''_m \in \mathbb{R}^{N'' \times d}$.
- **Adaptive Threshold ($\tau$) & Batching (Sec. 3.3 & Appendix A):**
  - Before training, run inference over the training set with the base model, extract post-MHSA tokens in each layer $\mathcal{L}_l$, compute cosine similarities over all token pairs to get dataset mean $\mu_{\text{sim}}$ and standard deviation $\sigma_{\text{sim}}$, and set:
    $$\tau = \mu_{\text{sim}} + \sigma_{\text{sim}}$$
  - **Batching during training:** Because $\tau$ produces variable $N'$ and $N''$ per image, ALGM takes $\max(N')$ and $\max(N'')$ across the batch (i.e., merges the minimum number of tokens across images in the batch) to avoid padding. At inference (`BS=1`), it is adaptive per image.
  - **Two inference variants:** `ALGM` uses the automatic $\tau$ at both train and test time; `ALGM*` uses the same trained model but lowers $\tau$ at inference to the smallest threshold whose mIoU remains $\ge$ the baseline.

### Unmerging / Spatial Reconstruction & Decoder Design
- **Single final unmerging (no per-block unmerging):** Duplicates merged token embeddings back to all stored source token positions (`Option A` / `Option B` in Fig. 3):
  - **Transformer-based decoders** (e.g., Segmenter): unmerging is applied **after** the decoder.
  - **CNN-based / spatial decoders** (e.g., SETR-PUP, ViT-Adapter + Mask2Former): unmerging is applied **prior to** the decoder to restore the 2D grid.

### Training Regime
- **Parameter-free (0 added parameters).**
- Supports **training-free direct inference** (`ALGM‡`), **fine-tuning**, or **full training from ImageNet pretraining** (default, using original segmentation hyperparameters, no auxiliary losses).
- Table 10d (Seg-S, ADE20K): Baseline `45.3` mIoU (`134 im/s`) $\rightarrow$ Direct (training-free) `45.3` (`193 im/s`) $\rightarrow$ Fine-tuning +16 epochs `45.7` (`192 im/s`) $\rightarrow$ Training 64 epochs `46.4` (`192 im/s`).
- **Why training with ALGM improves mIoU (Sec. 5.4, Table 6):** Two verified mechanisms: (1) **Attention balancing** — merging redundant tokens from large/frequent classes prevents them from dominating self-attention over rare classes (re-replicating averaged tokens without reducing count drops mIoU from `46.4` to `45.6`); (2) **Token denoising** — averaging merged tokens smooths token noise (picking a random token instead of averaging drops mIoU from `46.4` to `45.0`; disabling both drops to `44.4`).

### Quantitative Results
*(Throughput `Im/sec` evaluated on 1× A100 with batch size 32 using 32 duplicates of each validation image to normalize token counts, after 50 warmup iters; GFLOPs via `fvcore`; Table 4 EVA evaluated on 4× A6000).*

| Model + Dataset | Variant | mIoU ($\uparrow$) | $\Delta$ mIoU | Im/sec ($\uparrow$) | Speedup | GFLOPs ($\downarrow$) | FLOPs Reduction |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Seg-L** (ViT-L, ADE20K, Tab. 1) | Baseline | 51.8 | — | 10 | 1.00× | 672 | — |
| | `+ ALGM` | **52.7** | **+0.9** | 16 | 1.60× | 438 | -34.8% |
| | `+ ALGM*` | 51.9 | +0.1 | **20** | **2.00× (+100%)** | **370** | **-44.9%** |
| | `+ ALGM (Direct, Tab. 12)` | 51.8 | +0.0 | 16 | 1.60× | 436 | -35.1% |
| **Seg-B** (ViT-B, ADE20K, Tab. 1) | Baseline | 48.5 | — | 51 | 1.00× | 130 | — |
| | `+ ALGM` / `+ ALGM*` | **49.4** / 48.5 | +0.9 / +0.0 | 73 / **87** | 1.43× / **1.71×** | 91 / **76** | -30.0% / **-41.5%** |
| **Seg-S** (ViT-S, ADE20K, Tab. 1) | Baseline | 45.3 | — | 134 | 1.00× | 38.6 | — |
| | `+ ALGM` / `+ ALGM*` | **46.4** / 45.5 | +1.1 / +0.2 | 192 / **235** | 1.43× / **1.75×** | 26.3 / **20.9** | -31.9% / **-45.9%** |
| **Seg-T** (ViT-T, ADE20K, Tab. 1) | Baseline | 38.1 | — | 287 | 1.00× | 12.8 | — |
| | `+ ALGM` / `+ ALGM*` | **38.9** / 38.4 | +0.8 / +0.3 | 388 / **427** | 1.35× / **1.49×** | 8.4 / **7.3** | -34.4% / **-43.0%** |
| **SegViT-L** (ADE20K, Tab. 1) | Baseline | 54.5 | — | 10 | 1.00× | 638 | — |
| | `+ ALGM` / `+ ALGM*` | **54.6** / 54.5 | +0.1 / +0.0 | 14 / **15** | 1.40× / **1.50×** | 476 / **461** | -25.4% / **-27.7%** |
| **SETR-L** (ADE20K, Tab. 1) | Baseline | 48.1 | — | 18 | 1.00× | 363 | — |
| | `+ ALGM` / `+ ALGM*` | **48.4** / 48.1 | +0.3 / +0.0 | 24 / **29** | 1.33× / **1.61×** | 277 / **227** | -23.7% / **-37.5%** |
| **EVA + ViT-Adapter + M2F** (ADE20K, Tab. 4) | Baseline | 61.5 | — | 1.9 | 1.00× | 4080 | — |
| | `+ ALGM‡` (direct) / `+ ALGM` | 61.5 / **61.7** | +0.0 / +0.2 | **2.4** / **2.4** | **1.26×** | 3538 / **3537** | -13.3% |
| **Seg-L** (COCO-Stuff, Tab. 2a) | Baseline $\rightarrow$ ALGM / ALGM* | 46.8 $\rightarrow$ **47.4** / 46.8 | +0.6 / +0.0 | 18 $\rightarrow$ 25 / **31** | 1.39× / **1.72×** | 401 $\rightarrow$ 287 / **241** | -28.4% / **-39.9%** |
| **Seg-L** (Cityscapes, Tab. 2b) | Baseline $\rightarrow$ ALGM / ALGM* | 79.1 $\rightarrow$ **79.5** / 79.1 | +0.4 / +0.0 | 6.2 $\rightarrow$ 8.6 / **10.3** | 1.39× / **1.66×** | 1005 $\rightarrow$ 766 / **654** | -23.8% / **-34.9%** |
| **Seg-L** (Pascal-Context, Tab. 2c) | Baseline $\rightarrow$ ALGM / ALGM* | 57.7 $\rightarrow$ **58.0** / 57.7 | +0.3 / +0.0 | 21 $\rightarrow$ 30 / **34** | 1.43× / **1.62×** | 343 $\rightarrow$ 247 / **222** | -28.0% / **-35.3%** |

- **Boundary accuracy:** Not separately reported.
- **Key limitation noted in paper (Sec. 5.1, App. B.1, App. C.1):** Visually homogeneous datasets (Cityscapes) yield high Layer-1 cosine similarity even across different classes, forcing higher $\tau$ and limiting speedups compared to CTS (`8.6`–`10.3 im/s` vs. CTS `13.2 im/s` on Seg-L Cityscapes).

---

## 2. ClustViT: Clustering-based Token Merging

### Metadata
- **Full Title:** *ClustViT: Clustering-based Token Merging for Semantic Segmentation*
- **Authors:** Fabio Montello, Ronja Güldenring, Lazaros Nalpantidis (DTU — Technical University of Denmark)
- **Venue / Year / arXiv ID:** `arXiv:2510.01948v2 [cs.CV]`, 1 May 2026 (no conference venue printed in the PDF). Code: `https://github.com/DTU-PAS/clustvit`.

### Target Backbones & Benchmarks
- **Backbones / Segmentation Models:** Plain ViTs (`ViT-t`, `ViT-s`, `ViT-b`, `ViT-l`, patch size `16`, initialized from ImageNet `384×384` pretrained weights) paired with **Segmenter** (Transformer head) and **UPerNet** (CNN head, tapping layers `4, 6, 8` plus final layer for `ViT-b`).
- **Datasets:** **ADE20K** (`20k` train / `2k` val, `150` classes, original resolution), **SUIM** (underwater robotics, `1525` train/val split 85/15 + `110` test, `8` classes, `640×640`), **RumexWeeds** (grassland agricultural robotics, `2796` train / `1411` val / `1303` test, `3` classes including background + 2 weed species, `640×640`).

### Where Reduction Happens
- **Single injection point $ip_l$** between Transformer blocks in the ViT encoder (e.g., $ip \in \{2, 3, 4, 5, 6\}$ in `ViT-b`; default top configs use $ip=3$ or $ip=4$).
- Layers $1 \dots ip_l$ execute on all $(1 + N)$ tokens; all subsequent Transformer blocks ($ip_l + 1 \dots L$, both **MHSA and FFN**) execute on the reduced sequence $Z_{\text{red}}$ (plus `x_cls`).

### Selection / Merging Criterion & Equations
- **Trainable Cluster Module $\mathcal{C}$ (Sec. III-C):** A 2-layer MLP with ReLU predicting $k+1$ logits ($k$ active clusters + class `0` for unclustered tokens):
  $$L_C = \mathcal{C}(Z_{l-1}) = \text{Linear}_2(\text{ReLU}(\text{Linear}_1(Z_{l-1})))$$
  where $\text{Linear}_1: \mathbb{R}^D \to \mathbb{R}^H$, $\text{Linear}_2: \mathbb{R}^H \to \mathbb{R}^{k+1}$, and $H = \{774, 1548, 3096, 4128\}$ for `{tiny, small, base, large}`.
- **Hard assignment (Eq. 4):**
  $$C_{b,n} = \arg\max_{c \in \{0, \dots, k\}} (L_C)_{b,n,c}$$
- **Cluster aggregation (Eq. 5–6):** Tokens with $C_{b,n} = 0$ remain unclustered ($Z_{l-1,\text{unclustered}}$). For each active cluster $c \in \{1, \dots, k\}$ with non-empty membership $|\{n' \mid C_{b,n'} = c\}| > 0$, tokens are merged by **mean averaging**:
  $$E_{b,c} = \frac{1}{|\{n' \mid C_{b,n'} = c\}|} \sum_{n' \mid C_{b,n'} = c} Z_{l-1,b,n'}$$
  $$Z_{\text{red}} = [Z_{l-1,\text{unclustered}};\; E] \in \mathbb{R}^{B \times (N_{\text{unclustered}} + k) \times D}$$
- `x_cls` is excluded from clustering and concatenated back afterward. Pre-merge clustered tokens $Z_{l-1,\text{clustered}}$ are saved as skip residuals for the Regenerator.

### Unmerging / Spatial Reconstruction & Decoder Design
- **Regenerator Block (Sec. III-D):** Applied after the encoder (or at each intermediate UPerNet tap — layers 4, 6, 8 for `ViT-b` — before the CNN decoder):
  1. Split $Z_{\text{out}}$ into updated cluster representatives $Z_{\text{repr}}$ and processed unclustered tokens $Z_{\text{unclustered}}$.
  2. Expand $Z_{\text{repr}}$ to $Z_{\text{reprexp}}$ matching the shape/positions of the residual matrix $Z_{l-1,\text{clustered}}$, concatenate along the embedding dimension ($2D$), and refine via a **2-layer GELU MLP (Eq. 7)**:
     $$Z_{\text{refined}} = \text{Linear}_2(\text{GELU}(\text{Linear}_1(f_{\text{concat}})))$$
     with $\text{Linear}_1: \mathbb{R}^{2D} \to \mathbb{R}^D$ and $\text{Linear}_2: \mathbb{R}^D \to \mathbb{R}^D$.
  3. Recompose $Z_{\text{refined}}$ and $Z_{\text{unclustered}}$ back to their original spatial indices to obtain $Z_{\text{final}} \in \mathbb{R}^{B \times (1+N) \times D}$, then pass to off-the-shelf Segmenter or UPerNet (followed by bilinear upsampling to input resolution).

### Training Regime
- **End-to-end joint supervised training** (no training-free mode). Trained with SGD (`lr=0.001`, momentum `0.9`, weight decay `0.0005`, poly decay `0.9`, `BS=8`) on 1× H100 (80GB) for `160k` iters (ADE20K) or `80k` iters (SUIM, RumexWeeds).
- **Pseudo-cluster ground truth generation (Sec. III-E):** Split segmentation GT mask into `16×16` patches. If *all pixels* in a patch share one class, assign that class; mixed-class patches get `0`. Keep only the **top-$k$ most frequent single-class labels** per image (remapped to $1 \dots k$ by frequency); remaining classes are set to `0` (kept unclustered).
- **Composite Loss (Eq. 8–9):** Cross-entropy for both segmentation and patch clustering, weighted by $\lambda = 0.1$:
  $$\mathcal{L} = \mathcal{L}_{\text{segm}} + \lambda \mathcal{L}_{\text{clust}}$$

### Quantitative Results
*(GFLOPs and single-image `BS=1` throughput `img/s` measured on RTX 3090 24GB + i9-14900KF; GFLOPs show mean $\pm$ std across dynamic token counts).*

| Dataset & Head | Model | mIoU ($\uparrow$) | img/s ($\uparrow$) | GFLOPs ($\downarrow$) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **ADE20K / Segmenter** (Tab. I) | `ViT-b` | **49.22** | 36.06 | 473.15 $\pm$ 99.30 | Baseline |
| | `ClustViT-b_{k3,ip3}` | 46.10 | **47.56** (1.32×) | **321.28 $\pm$ 88.83** (1.47×) | *Note: Sec. IV-C text writes "1.66 mIoU / ~3.7%" vs. Table I's -3.12 pts* |
| | `ClustViT-b_{k1,ip4}` | 48.20 | 41.66 (1.16×) | 399.13 $\pm$ 99.86 (1.19×) | Best ADE20K accuracy (-1.02 pts) |
| **ADE20K / UPerNet** (Tab. I) | `ViT-b` $\rightarrow$ `k3,ip3` / `k1,ip4` | **47.53** $\rightarrow$ 44.70 / 45.92 | 33.63 $\rightarrow$ **42.65** / 37.69 | 637.51 $\rightarrow$ **494.67** / 566.97 | Regenerator at layers 4, 6, 8 + final |
| **ADE20K / Segmenter** (Tab. III) | `ViT-t` $\rightarrow$ `ClustViT-t_{k3,ip4}` | **38.62** $\rightarrow$ 36.40 | **96.55** $\rightarrow$ 91.39 | 46.27 $\rightarrow$ **31.13** | Clustering overhead hurts tiny ViT speed |
| | `ViT-s` $\rightarrow$ `ClustViT-s_{k3,ip4}` | **45.58** $\rightarrow$ 42.76 | 66.66 $\rightarrow$ **75.01** | 140.55 $\rightarrow$ **96.26** | 1.13× img/s, 1.46× fewer GFLOPs |
| | **`ViT-l`** $\rightarrow$ `ClustViT-l_{k3,ip4}` | **51.45** $\rightarrow$ 49.93 (-1.52) | 8.48 $\rightarrow$ **15.58 (1.84×)** | 2455.02 $\rightarrow$ **1363.08 (1.80×)** | Larger ViTs benefit most |
| **SUIM / Segmenter** (Tab. I) | `ViT-b` $\rightarrow$ `k3,ip3` / `k4,ip4` | **69.91** $\rightarrow$ 61.95 / 63.86 | 70.80 $\rightarrow$ 106.65 / **116.56** (1.65×) | 252.33 $\rightarrow$ **115.49 (2.18×)** / 132.94 | Substantial accuracy drop on SUIM |
| **RumexWeeds / Segmenter** (Tab. I) | `ViT-b` $\rightarrow$ `k2,ip3` / `k3,ip4` | 51.29 $\rightarrow$ 50.45 / **51.53 (+0.24)** | 74.10 $\rightarrow$ **115.62** / 107.34 | 252.07 $\rightarrow$ **118.73 (2.12×)** / 135.54 | Strongest on background-dominated 3-class scenes |

- **Object-Size Stratified Recall (Table IV, `ViT-b` vs. `ClustViT-b_{k3,ip3}`):**
  - ADE20K: Small (`<5%` area) `65.99` $\rightarrow$ `63.48` (`-2.51`), Medium (`5–15%`) `81.06` $\rightarrow$ `78.93` (`-2.13`), Large (`15–30%`) `86.45` $\rightarrow$ `84.84` (`-1.61`), Huge (`>30%`) `88.57` $\rightarrow$ `87.52` (`-1.05`).
  - SUIM: Small `68.25` $\rightarrow$ `63.60`, Medium `82.50` $\rightarrow$ `73.67`, Large `87.01` $\rightarrow$ `77.68`, Huge `92.70` $\rightarrow$ `91.42`.
  - RumexWeeds: Small `49.21` $\rightarrow$ `45.09` (`-4.12`), Medium `87.26` $\rightarrow$ `84.25` (`-3.01`), Huge `99.51` $\rightarrow$ `99.50` (`-0.01`).

---

## 3. Content-aware Token Sharing (CTS)

### Metadata
- **Full Title:** *Content-aware Token Sharing for Efficient Semantic Segmentation with Vision Transformers*
- **Authors:** Chenyang Lu*, Daan de Geus*, Gijs Dubbelman (*equal contribution, Eindhoven University of Technology)
- **Venue / Year / arXiv ID:** `arXiv:2306.02095v1 [cs.CV]`, 3 Jun 2023 (published at CVPR 2023 as cited in ALGM/ClustViT). Code: `https://tue-mps.github.io/CTS`.

### Target Backbones & Benchmarks
- **Backbones / Segmentation Models:** Any pure global self-attention ViT (`ViT-Ti/S/B/L` with patch size `16`, `DeiT-B/16`, `BEiT-B/16`, `BEiT-L/16`) with **Segmenter** (Mask Transformer), **Linear** projection head, and **UPerNet**.
- **Datasets:** **ADE20K** (`512×512`, or `640×640` for `ViT-L (640)` & `BEiT-L`), **Pascal Context** (`480×480`), **Cityscapes** (`768×768`).

### Where Reduction Happens
- **Pre-encoder (before Block 0):** Tokens are reduced *before* entering the ViT backbone. Consequently, **every Transformer block (all Attention + FFN layers across the entire backbone)** runs on the reduced sequence of $M = N - 3S$ tokens.

### Selection / Merging Criterion & Equations
- **Superpatches:** Groups of $2 \times 2$ neighboring $16 \times 16$ patches (i.e., $32 \times 32$-pixel regions).
- **Class-Agnostic Policy Network $p$ (Sec. 3.3, App. A.1):**
  - Default architecture: **EfficientNet-Lite0** (ImageNet-1K pretrained from `timm`), tapping features at $1/32$ input resolution ($H_p \times W_p$, one feature vector per $32 \times 32$ superpatch) followed by a $1 \times 1$ conv predicting 2 logits: `(single semantic class)` vs. `(multiple semantic classes)`.
  - Ablated alternatives (Table 2, App. A.1): `PolicyNet (large)` (`EfficientNet-B1`), `PolicyNet (small)` (custom 7-layer $3\times 3$ CNN with 128 channels, unpretrained), and full segmentation baselines (`MobileNetV2+FCN`, `DeepLabv3+ RN-101`).
- **Fixed-$S$ Selection & Token Sharing $t_s$ (Sec. 3.2–3.3):**
  - Select the **$S$ highest-scoring superpatches** per image, reducing total tokens from $N$ to $M = N - 3S$.
  - **Sharing operation $\mathcal{T}' = t_s(\mathcal{I}, \mathcal{P})$:** Each selected $2\times 2$ superpatch is **bilinearly downsampled** to the dimensions of a single patch and linearly projected into a single token (and shares a positional embedding; for BEiT relative position embeddings, selecting one patch's relative position matches averaging while being faster).

### Unmerging / Spatial Reconstruction & Decoder Design
- **Token Unsharing $t_u(\cdot, \mathcal{P})$ (Sec. 3.2, Eq. 1–2):** Shared tokens (or shared per-token predictions) are **bilinearly upsampled** and split back into their $2 \times 2$ grid positions.
  - **Token-based decoders** (Segmenter, Linear): unsharing applied **after** the decoder:
    $$\mathcal{P} = p(I),\quad \mathcal{T}' = t_s(\mathcal{I}, \mathcal{P}),\quad \mathcal{O}'_{\text{tkn}} = g(f(\mathcal{T}')),\quad O = t_u(\mathcal{O}'_{\text{tkn}}, \mathcal{P})$$
  - **CNN-based decoders** (UPerNet): unsharing applied **before** the decoder to form spatial feature maps $L_{\text{spat}}$:
    $$\mathcal{L}' = f(\mathcal{T}'),\quad O = g(t_u(\mathcal{L}', \mathcal{P}))$$

### Training Regime
- **Two-stage supervised training (not training-free):**
  1. **PolicyNet training:** Trained *separately* for `50k` iters (`BS=8`, AdamW `lr=5e-5`, weight decay `1e-3`). Binary GT for each $2\times 2$ superpatch is `1` iff all pixels in the GT segmentation mask inside that superpatch share a single class, else `0`; trained with standard cross-entropy.
  2. **Segmentation network training:** PolicyNet is integrated (fixed) and the ViT + decoder are trained end-to-end using standard Segmenter/UPerNet recipes (`SGD` for Segmenter, `AdamW` for BEiT/ViT+UPerNet).

### Quantitative Results
*(Throughput `Im/sec` measured on 1× A100 GPU with `BS=32` over 100 iters after 50 warmup iters; main mIoU reported as median over 5 runs. Note: the CTS paper itself does not tabulate GFLOPs).*

| Experiment / Dataset | Model & Reduction | mIoU ($\uparrow$) | $\Delta$ mIoU | Im/sec ($\uparrow$) | Speedup | Policy Precision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ADE20K Segmenter** (Tab. 1) | `ViT-S/16` (`S=0`, `0%`, `M=1024`) | 45.0 | — | 122 | 1.00× | — |
| | `+ CTS` (`S=103`, `30%`, `M=715`) | **45.1** | **+0.1** | 162 | **1.33× (+33%)** | 80.3% (Tab. 2) |
| | `+ Random sharing` (`30%`) | 42.9 | -2.1 | 191 | 1.57× | 52.1% (Tab. 2) |
| | `+ CTS` (`S=156`, `46%`, `M=556`) | 44.4 | -0.6 | 198 | 1.62× | — |
| **ADE20K Backbones** (Tab. 3, `30%`) | `ViT-B/16` (`0%` $\rightarrow$ `30%`) | 48.5 $\rightarrow$ **48.7** | +0.2 | 47 $\rightarrow$ **69** | +47% | — |
| | `DeiT-B/16` (`0%` $\rightarrow$ `30%`) | **48.0** $\rightarrow$ 47.9 | -0.1 | 48 $\rightarrow$ **70** | +46% | — |
| | `BEiT-B/16` (`0%` $\rightarrow$ `30%`) | 50.3 $\rightarrow$ **50.4** | +0.1 | 36 $\rightarrow$ **63** | +75% | — |
| **ADE20K Decoders** (Tab. 4, `ViT-B/16`, `30%`) | `Linear` (`0%` $\rightarrow$ `30%`) | **48.1** $\rightarrow$ 47.9 | -0.2 | 57 $\rightarrow$ **82** | +44% | — |
| | `Mask Transformer` (`0%` $\rightarrow$ `30%`) | 48.5 $\rightarrow$ **48.7** | +0.2 | 47 $\rightarrow$ **69** | +47% | — |
| | `UPerNet` (`0%` $\rightarrow$ `30%`) | **48.1** $\rightarrow$ 47.7 | -0.4 | 21 $\rightarrow$ **28** | +33% | — |
| **ADE20K SOTA** (Tab. 5, `640×640`, MS, `30%`) | `BEiT-L + UPerNet` (`0%` $\rightarrow$ `30%`) | **56.8** $\rightarrow$ 56.6 | -0.2 | 3.3 $\rightarrow$ **5.4** | **+64%** | — |
| **Pascal Context** (Tab. 6, `30%`) | `Seg ViT-S/16` / `ViT-L/16` | 53.0 $\rightarrow$ 52.9 / 57.7 $\rightarrow$ 57.6 | -0.1 / -0.1 | 157 $\rightarrow$ 203 / 21 $\rightarrow$ 31 | +29% / **+48%** | — |
| **Cityscapes** (Tab. 6, `44%`) | `Seg ViT-S/16` / `ViT-L/16` | 76.5 $\rightarrow$ 76.5 / 79.1 $\rightarrow$ **79.5** | +0.0 / **+0.4** | 38 $\rightarrow$ 78 / 6.0 $\rightarrow$ **12.6** | +105% / **+110%** | 96.8% (Tab. 7c) |
| **Dynamic $S$ Prototype** (Tab. 7b, 8) | `Seg ViT-S/16` (6 models, $\tau=0.4$) | **45.8** | **+0.7** (vs 45.1) | — | 37.4% avg token red. | — |

- **Shared-superpatch prediction consistency (Table 7a):** Enforcing majority-vote single-class predictions inside shared superpatches changes ADE20K mIoU by `0.0` up to `30%` reduction (`-0.4` at `56%`).
- **Boundary accuracy:** Not separately reported.

---

## 4. Segformer++: Efficient Token-Merging for High-Resolution Segmentation

### Metadata
- **Full Title:** *Segformer++: Efficient Token-Merging Strategies for High-Resolution Semantic Segmentation*
- **Authors:** Daniel Kienzle, Marco Kantonis, Robin Schön, Rainer Lienhart (University of Augsburg)
- **Venue / Year / arXiv ID:** `arXiv:2405.14467v1 [cs.CV]`, 23 May 2024. Code: `https://kiedani.github.io/MIPR2024/`.

### Target Backbones & Benchmarks
- **Backbone / Model:** **Segformer** (`Segformer-B2`, `Segformer-B5`) — hierarchical 4-stage **MixTransformer (MiT)** with overlapping $7\times 7$ patch embedding, stride-2 $3\times 3$ conv stage downsampling (resolutions $\frac{H}{2^{i+1}} \times \frac{W}{2^{i+1}} \times D_i$ for $i \in \{1,2,3,4\}$), **Spatial Reduction Attention (SRA)** with reduction factor $R$, and spatial Conv-MLP `FFN(Conv3x3(FFN(x)))`, plus lightweight convolutional decoder.
- **Datasets:** **Cityscapes** (`1024×1024` crops), **ADE20K**; plus top-down human pose estimation on **MS COCO** and **Jumping Broadcast Dataset (JBD)** (`640×480`).

### Where Reduction Happens
- **Per-block inside Attention ONLY (Fig. 2d & Fig. 3):**
  - Keys & Values $K, V$ undergo Segformer's strided-conv Spatial Reduction ($\frac{N}{R^2} \times D$) **first**, then token merging ($\frac{N}{\lambda_{(kv)} R^2} \times D$).
  - Queries $Q$ undergo token merging directly ($\frac{N}{\lambda_q} \times D$).
  - Tokens are **immediately unmerged after Multi-Head Attention**, so the Conv-MLP/FFN and stage pyramid convolutions always receive the full 2D grid.

### Selection / Merging Criterion & Equations
- **Bipartite Soft Matching (BSM, Eq. 1 & 5):** Splits tokens into $A, B$, computes $\text{similarity}(A, B) = A \cdot B^T$, merges a **percentage reduction rate** $r \in [0, 1)$ (giving factor $\lambda = \frac{1}{1-r}$) via **averaging** instead of ToMe's fixed token count $\tilde{r}$.
- **Asymmetric per-stage rates $(r_{q_i}, r_{(kv)_i})$ (Table I):** Tuned for `1024×1024` Cityscapes:
  - **`Segformer++_HQ`:** Stage 1: $(0, 0.6)$, Stage 2: $(0, 0.6)$, Stage 3: $(0.8, 0)$, Stage 4: $(0.8, 0)$.
  - **`Segformer++_fast`:** Stage 1: $(0, 0.9)$, Stage 2: $(0, 0.9)$, Stage 3: $(0.9, 0)$, Stage 4: $(0.9, 0)$.
- **Attention + matching complexity (Eq. 7):**
  $$O\left(\frac{N^2}{\lambda_{(kv)}\lambda_q R^2} D\right) + O\left(\frac{N^2}{4} D\right) + O\left(\frac{N^2}{4 R^4} D\right) = O\left(\left(\frac{1}{\lambda_{(kv)}\lambda_q R^2} + 0.25 \frac{1 + R^4}{R^4}\right) N^2 D\right)$$
- **Comparison baseline (`2D Neighbor Merging`, Fig. 2c):** Keeps SRA on $K, V$, applies $2\times 2$ stride-2 2D average pooling on $Q$ (75% $Q$ reduction), and upsamples after Attention.

### Unmerging / Spatial Reconstruction & Decoder Design
- **Per-block copy unmerging:** Immediately after MHSA, each merged token is copied back to every original spatial position merged into it, preserving exact 2D structure for the Conv-MLP and multi-stage pyramid. Decoder is completely unmodified.

### Training Regime
- **Zero extra parameters; no auxiliary losses.**
- Can be applied **training-free (post-hoc inference)** directly on official pretrained Segformer weights, OR **during training** to cut training VRAM and increase `Steps/s`.

### Quantitative Results
*(Evaluated on 1× A100 GPU. Explicitly tracks small-object accuracy $\text{mIoU}_{\text{small}}$ over Cityscapes classes: `Fence, Pole, Traffic Light, Traffic Sign`).*

- **Inference-Only Semantic Segmentation on Cityscapes (`1024×1024`, Table II):**
  - `Segformer-B5` (`BS=8`): Baseline `82.39` mIoU / `72.97` $\text{mIoU}_{\text{small}}$ / `14.75 FPS` (1.00×)
    - `Segformer++_HQ`: `82.31` (`-0.08`) / `72.93` (`-0.04`) / `23.68 FPS` (**1.61×, +61%**)
    - `Segformer++_fast`: `82.04` (`-0.35`) / `72.72` (`-0.25`) / `28.66 FPS` (**1.94×, +94%**)
    - `2D Neighbor Merging`: `81.96` (`-0.43`) / `72.24` (`-0.73`) / `28.08 FPS` (`1.90×`)
    - `Downsampling (H/2 × W/2)`: `77.31` / `65.03` / `96.08 FPS` (`6.51×`)
  - `Segformer-B2` (`BS=16`): Baseline `81.08` / `71.97` / `36.92 FPS` $\rightarrow$ `HQ`: `81.03` / `71.83` / `56.29 FPS` (**1.52×**); `fast`: `80.62` / `71.53` / `71.98 FPS` (**1.95×**).
- **Training Efficiency (`Segformer-B5`, Table III):**
  - Cityscapes (`BS=4`): Baseline `82.39` mIoU (`0.80 steps/s`, `48.30 GB`) $\rightarrow$ `HQ`: `82.19` (`1.12 steps/s`, `33.95 GB`, **-29.7% VRAM**); `fast`: `81.77` (`1.24 steps/s`, `30.50 GB`, **-36.9% VRAM**); `2D Neighbor Merging`: `82.38` (`1.30 steps/s`, `31.10 GB`).
  - ADE20K (`BS=8`): Baseline `49.72` mIoU (`1.17 steps/s`, `33.68 GB`) $\rightarrow$ `HQ`: **`49.77` (+0.05)** (`1.34 steps/s`, `29.18 GB`); `fast`: `49.10` (`1.40 steps/s`, `28.04 GB`).
- **Resolution Scaling (`Segformer-B5` random tensors, Table V):**
  - Speedup (`Segformer++_HQ` / `Segformer++_fast` / `2D Neighbor`): `512×512`: `1.18×` / `1.27×` / `1.38×`; `640×640`: `1.32×` / `1.45×` / `1.50×`; `1024×1024`: `1.61×` / `1.94×` / `1.90×`; `2048×1024`: `2.04×` / `2.75×` / `2.39×`; `3840×2160`: `2.66×` / `4.31×` / `3.23×`.

---

## 5. Concrete Applicability & Baseline Feasibility for Prithvi-EO-2.0-300M (EAFM)

**Codebase Reference Facts (`src/models/prithvi_fcn.py`, `src/models/prithvi_unet.py`, `src/models/sata_topolora.py`):**
- Backbone: `PrithviMAE` encoder (`24` blocks, `embed_dim=1024`, `num_heads=16`, `mlp_ratio=4.0`, `img_size=512`, `in_chans=6`, `patch_size=(1, 16, 16)` $\rightarrow$ `32×32 = 1024` spatial tokens + `1` CLS = `1025` tokens).
- Decoders: `PrithviFCNDecoder` uses final Block `24` (index `23`) reshaped to `(B, 1024, 32, 32)`; `PrithviUNetDecoder` taps 4 depths—Blocks `6, 12, 18, 24` (indices `[5, 11, 17, 23]`)—all reshaped to `(B, 1024, 32, 32)`.
- Current SATA+TopoLoRA (`PrithviFCNSataTopoLoRASegmentor`): keeps Self-Attention 100% frozen and unmerged across all 24 blocks, keeps Blocks `0–7` unmerged, merges FFN inputs in Blocks `8–23` (`keep_B=256` + 4:1 cosine merge $\rightarrow 449$ tokens) with per-block `torch.gather` unmerging before residual add, and uses `SpatialConvAdapter` before `PrithviFCNDecoder`.

### Paper-by-Paper Feasibility & Design Takeaways

1. **ALGM — Primary Competitor Baseline & Highest Direct Applicability**
   - **Why it fits:** Built natively for plain `24L ViT-L` (`Seg-L` on `512×512` ADE20K in Table 1 has the exact `32×32 = 1024` spatial token grid as Prithvi-EO-2.0-300M, delivering `2.00×` throughput and `-44.9%` GFLOPs with `ALGM*`, or `+0.9` mIoU / `1.60×` throughput with `ALGM`). Parameter-free, so it works with **post-hoc/LoRA checkpoints** (`direct`) AND **fine-tuned/LoRA-trained** setups.
   - **Beats SATA's FFN-only ceiling:** Because ALGM merges *both* Attention and FFN persistently after Layer 1 (`CLAP`) and Layer 7 (`GBM`), it removes the unmerged Attention + FFN bottleneck that limits FFN-only SATA.
   - **Engineering hooks & EO risks in EAFM:**
     - *UNet skip reconstruction:* `PrithviUNetDecoder` taps Block `6` (index `5`, between CLAP at L1 and GBM at L7) and Blocks `12, 18, 24` (after GBM). Unmerging must be invoked at each tapped skip (or via composed routing indices) before reshaping to `(B, 1024, 32, 32)`.
     - *Burn-scar / EO homogeneity risk:* Like Cityscapes (App. B.4/C.1), uniform EO backgrounds (e.g., dense forest, water, bare soil) can yield high Layer-1 cosine similarity $\mu_{\text{sim}}$ and high $\tau$, limiting CLAP compression—while lowering $\tau$ at inference (`ALGM*`) without boundary protection risks merging heterogeneous `2×2` windows over narrow/fragmented burn scars. Combining **SATA's Moran's I boundary guard (`keep_B`)** with **ALGM's persistent L1/L7 Attn+FFN reduction** is a compelling hybrid hypothesis.

2. **ClustViT — Viable Joint-Trained Baseline; Strong Decoder-Side Unmerging Inspiration**
   - **Baseline feasibility:** Tested on `ViT-l` (`24L`) on ADE20K (`-1.52` mIoU, `1.84×` img/s, `1.80×` fewer GFLOPs) and excels on low-class-diversity, background-dominated imagery (`RumexWeeds`: `3` classes, `+0.24` mIoU, `2.12×` fewer GFLOPs).
   - **Friction for Prithvi burn-scar EO:**
     - *Not parameter-free / not LoRA-only:* Requires adding a large Cluster MLP (`1024 → 4128 → k+1`, `>4.2M` params) + Regenerator MLP (`2048 → 1024 → 1024`, `>3.1M` params per tap) and training jointly with pseudo-cluster CE loss ($\lambda = 0.1$).
     - *Binary segmentation ($C=2$):* Burn-scar segmentation has only `2` semantic classes (unburned vs. burn scar), so at most $k \le 2$ pure-class clusters exist per patch grid (mixed boundary patches get class `0`). Also, Table IV shows small-object recall (`<5%` area) still drops (`-2.51` to `-4.12` pts), which is a warning for fragmented burn scars.
   - **Architectural takeaway for EAFM:** ClustViT's **Regenerator** (concatenating pre-merge residual token $Z_{l-1,\text{clustered}}$ with the expanded updated representative $Z_{\text{reprexp}}$ through a learned refinement MLP) and its **per-tap reconstruction for `UPerNet`** (layers 4, 6, 8) directly inform how EAFM could upgrade `SpatialConvAdapter` and extend persistent merging to `PrithviUNetDecoder` (Blocks 6, 12, 18, 24).

3. **CTS — Pre-Encoder Baseline (Requires 6-Band PolicyNet & Full Retraining)**
   - **Baseline feasibility:** Pre-encoder reduction gives maximum architectural simplicity inside the ViT (no block wrappers needed; works for both `PrithviFCNDecoder` and `PrithviUNetDecoder` by unsharing `L'` before reshaping to `(B, 1024, 32, 32)`).
   - **Friction for Prithvi burn-scar EO:**
     - *6-band input mismatch:* Default `EfficientNet-Lite0` expects 3-channel RGB ImageNet inputs; adapting to 6-band Prithvi satellite data requires modifying/retraining the PolicyNet stem from scratch or using CTS's unpretrained custom 7-layer CNN (`PolicyNet small`, which dropped ADE20K precision from `80.3%` to `73.9%` and mIoU by `-1.1`).
     - *Lower ROI at `512×512` (`N=1024`) & boundary blur:* At `32×32` tokens (`256` superpatches of `32×32` pixels), PolicyNet overhead is relatively larger than at `1024×1024`, fixed-$S$ selection cannot adapt per scene without multiple models, and bilinearly downsampling `2×2` patches *before Block 0* permanently destroys sub-patch boundary detail prior to any feature extraction—making it unsuitable for post-hoc LoRA evaluation.

4. **Segformer++ — Not Viable as a Direct Prithvi Baseline**
   - **Why it is incompatible:** Designed specifically for hierarchical `MiT` backbones with Spatial Reduction Attention ($R > 1$) and `3×3` Conv-MLPs. `Prithvi-EO-2.0-300M` is a plain isotropic `ViT-L` (`R = 1`, pure linear `MLP`).
   - **Why per-block Attention-only merging fails on Prithvi:** At $N = 1025$ tokens (`512×512`), quadratic attention is a modest fraction of block compute compared to the dense linear projections (especially the `1024 → 4096 → 1024` FFN, which Segformer++ leaves completely unmerged). Running bipartite matching on $Q$ and $K, V$ inside every block (and copying back before FFN) would add matching overhead for minimal net speedup (consistent with Segformer++ Table V showing `512×512` gains are small—`1.18×–1.27×`—compared to `3840×2160` at `4.31×`).
   - **Transferable lessons:** (a) Asymmetric $r_q$ vs. $r_{kv}$ sensitivity across depth (keys/values tolerate early merging better than queries), and (b) explicit small-class tracking akin to $\text{mIoU}_{\text{small}}$ for fragmented burn-scar evaluation.
