# Semantic-Segmentation Early-Exit Literature Review

> **Scope & Corpus:** Comprehensive technical analysis of the four early-exit papers in `research_p/Early Exit/`, grounded strictly in full-text PDF inspection and evaluated for applicability to **Prithvi-EO-2.0-300M** (24-layer ViT-L, $32 \times 32 = 1{,}024$ spatial patch tokens, binary burn-scar and multi-class Earth Observation segmentation).

---

## Executive Comparison Matrix

| Property | 1. DoViT | 2. DToP | 3. SAC-ViT | 4. CBT |
| :--- | :--- | :--- | :--- | :--- |
| **arXiv / Year** | `arXiv:2308.01944v1` (Aug 2023) | `arXiv:2308.01045v2` (Sep 2023) | `arXiv:2503.00060v1` (Feb 2025) | `arXiv:2210.15621v1` (Oct 2022) |
| **Primary Task** | Semantic Segmentation | Semantic Segmentation | **Image Classification** (ImageNet-1K) | Semantic Segmentation |
| **Backbones Tested** | ViT-S/B/L, DeiT-S/B (SETR, Segmenter) | ViT-B/L (SETR, SegViT/ATM) | DeiT-S (12L) | HRNetV2-W18, HRNetV2-W48 (CNN) |
| **Exit Granularity** | Token / patch | Token / patch (with top-$k$ per-class context retention) | Sample-level (Stage 1 EE) + 2-cluster token grouping (Stage 2 SAC) | Pixel / spatial location (per-class thresholded) |
| **Exit Criterion** | $\max_c p^\ell_{c,i,j} > \xi$ ($\xi \in [0.96, 0.99]$) | $\max_c P_{m,n,c} \ge p_0$ ($p_0 \in [0.90, 0.98]$), keeping top-$k$ ($k=5$) per present class | $p_j > \eta$ on $0.5\times$-res `[CLS]` output ($\eta \in [0.45, 0.85]$) | $\pi_j > T_j$, class-specific $T_k \in [\alpha, \beta]$ from training neural-collapse margin |
| **Grid / Decoder Interface** | Token Reconstruction $\mathcal{R}$ restores original $N$-token order before every aux head and final decoder $\mathcal{D}$ | No reconstruction; finalized early-exit logits from $\mathcal{H}_m$ are directly stitched with final-stage predictions | Outputs single `[CLS]` logit; Stage 2 mixes $4M$ fine target tokens and $N-M$ coarse non-target tokens | Spatial binary mask $M \in \{0,1\}^{H\times W}$; masked locations copy prior conv outputs |
| **Real Wall-Clock Speedup?** | **Yes** ($>2\times$ FPS/throughput on ViT-B/L Cityscapes; $512\times 512$ crops) | **Not reported** (GFLOPs only; admits mini-batch inefficiency) | **Yes** ($1.98\times$ ImageNet throughput at BS=1024 on RTX 4090) | **Not reported** (GFLOPs only; builds on ADP-C masked convs) |
| **Prithvi-EO 24L Fit** | **High** (already validated on 24L ViT-L & $N=1024$ tokens; needs context-retention guard for binary tasks) | **Medium–High** (24L ViT-L $\{8,16\}$ + top-$k$ context ideal for imbalanced EO, but lacks batching/spatial-decoder fusion) | **Low** (classification-only, $2\times$-coarse Stage 1, asymmetric token resolutions in Stage 2) | **Low directly / Medium conceptually** (CNN-only, but class-calibrated $[\alpha,\beta]$ thresholding transfers well to binary burn scars) |

---

## 1. DoViT — Dynamic Token-Pass Transformers for Semantic Segmentation

### (a) Citation Metadata
- **Title:** *Dynamic Token-Pass Transformers for Semantic Segmentation*
- **Authors:** Yuang Liu, Qiang Zhou, Jing Wang, Zhibin Wang, Fan Wang, Jun Wang, Wei Zhang (East China Normal University; DAMO Academy, Alibaba Group)
- **Venue / Year / arXiv ID:** Preprint, August 3, 2023 — `arXiv:2308.01944v1 [cs.CV]`

### (b) Exit Granularity & Exit Architecture
- **Granularity:** **Token/patch-level** progressive early exit ("dynamic token-pass"), dividing an $L$-layer ViT backbone into $D+1$ blocks $\{\mathcal{B}^1, \mathcal{B}^2, \dots, \mathcal{B}^{D+1}\}$ via $D$ non-adjacent **decision layers**:
  - 12-layer ViT-S / ViT-B / DeiT-S / DeiT-B: decision layers at **$\{3, 6, 9\}$** ($D=3$, 4 blocks).
  - 24-layer ViT-L: decision layers at **$\{6, 12, 18\}$** ($D=3$, 4 blocks).
- **Auxiliary Heads ($\mathcal{H}^\ell$):** Single-layer $1 \times 1$ convolutional segmentation head attached after each decision block $\mathcal{B}^\ell$ (or reusing SETR's existing auxiliary heads). The `[CLS]` token $T_0$ is preserved through all MSA blocks as a default keeping token and stripped when forming 2D feature maps $\mathbf{f}^\ell \in \mathbb{R}^{E \times h \times w}$ ($N = hw$).
- **Confidence & Halting Equations:**
  $$p^\ell = \text{softmax}(\mathcal{H}^\ell(\mathbf{f}^\ell)) \in \mathbb{R}^{C \times h \times w} \quad \text{(Eq. 2)}$$
  $$q^\ell_{i,j} = \max \{ p^\ell_{c,i,j} \mid c \in \{1, 2, \dots, C\} \} \quad \text{(Eq. 3)}$$
  $$\tilde{M}^\ell_n = \begin{cases} 0, & \text{if } q^\ell_n > \xi \\ 1, & \text{else} \end{cases}, \qquad M^\ell = \tilde{M}^\ell \odot M^{\ell-1} = \prod_{i=0}^\ell \tilde{M}^i \quad \text{(Eqs. 4–5)}$$
  where $M^0 = \tilde{M}^0 = \mathbf{1}$ (no token exit in $\mathcal{B}^1$), $0 \le \xi \le 1$ is a scalar threshold ($\xi=0.985$ optimal on Cityscapes; $\xi \in [0.96, 0.985]$ on ADE20K), and `0` denotes a stopped token while `1` denotes a kept token.
- **Separate Self-Attention & Token Merging:**
  - Compact gather operator $\mathcal{G}(T, M)$ extracts $\hat{T}^\ell = \mathcal{G}(T^\ell, M^\ell)$ (size $|M^\ell| \times E$) and $\ddot{T}^\ell = \mathcal{G}(T^\ell, \mathbf{1} - M^\ell)$ (Eq. 6).
  - Only $\hat{T}^\ell$ (plus `[CLS]`) enters $\mathcal{B}^{\ell+1}$ for both MSA and FFN:
    $$\text{MSA}(\hat{\mathbf{Q}}, \hat{\mathbf{K}}, \hat{\mathbf{V}}) = \text{softmax}\left(\frac{\hat{\mathbf{Q}}\hat{\mathbf{K}}^\top}{\sqrt{d}}\right)\hat{\mathbf{V}} \quad \text{(Eq. 7)}$$
    reducing MSA complexity from $\mathcal{O}(N^2 d)$ to $\mathcal{O}(|M|^2 d)$ (note Eq. 7 text prints $\mathbb{R}^{N\times d}$ as a notation typo for $|M|\times d$), while stopped tokens $\ddot{T}^\ell$ **bypass $\mathcal{B}^{\ell+1}$ completely** with zero compute.
  - **Token Merging into `[CLS]`:** Before the next block's self-attention, stopped tokens $\ddot{T}^\ell$ ($|S^\ell| = |\mathbf{1} - M^\ell|$) are aggregated into $T^\ell_0$:
    $$T^\ell_0 \leftarrow \frac{1}{2}\left(T^\ell_0 + \frac{1}{|S^\ell|} \sum_{i}^{|S^\ell|} \sum_{j}^{E} \ddot{T}^\ell_{i,j}\right) \quad \text{(Eq. 8)}$$
    *(Note: as printed in Eq. 8, the double sum over $i$ and $j$ appears to be a typesetting typo for channel-wise mean pooling $\frac{1}{|S^\ell|}\sum_{i=1}^{|S^\ell|} \ddot{T}^\ell_{i,:} \in \mathbb{R}^E$.)*

### (c) Decoder Connection & Spatial Grid Preservation
- **Token Reconstruction Module ($\mathcal{R}$):** After $\mathcal{B}^{\ell+1}$ processes $\hat{T}^\ell$, the kept and bypassed tokens are concatenated into an out-of-order sequence $\hat{\tilde{T}}^{\ell+1}$ and restored to their original spatial indices $I^{\ell+1}$ (saved by $\mathcal{G}$):
  $$T^{\ell+1} = \mathcal{R}(\hat{\tilde{T}}^{\ell+1}, I^{\ell+1})$$
- $T^{\ell+1}$ is reshaped into a complete $E \times h \times w$ spatial grid **before every subsequent auxiliary head $\mathcal{H}^{\ell+1}$ and before the final segmentation decoder $\mathcal{D}$**.
- Thus, standard dense decoders (SETR's CNN decoder, Segmenter's mask transformer) receive a full, ordered $h \times w$ feature map without architectural changes, avoiding training/inference mismatch.

### (d) Training Regime, Auxiliary Losses & Batching Caveats
- **Loss Function (Eqs. 9–12):**
  $$\mathcal{L} = \mathcal{L}_{CE}(p^s, \bar{y}) + \alpha \mathcal{L}_{AH} + \beta \mathcal{L}_{SD}(p^s, p^t)$$
  where $\mathcal{L}_{AH} = \sum_{\ell=1}^D \mathcal{L}_{CE}(\mathcal{U}(p^\ell), \bar{y})$ supervises all $D$ auxiliary heads ($\mathcal{U}$ = upsampling), and $\mathcal{L}_{SD} = \frac{1}{HW}\sum_{i=1}^{HW}\sum_{j=1}^C p^s_{i,j} \log(p^s_{i,j}/p^t_{i,j})$ is pixel-wise KL self-distillation from an unpruned full-ViT teacher $p^t$. Default weights: **$\alpha = 1.0$, $\beta = 0.4$**.
- **Training/Inference Batching Caveat (Sec. 4.1.2):**
  - Distributed training on 8x V100 GPUs uses **per-GPU batch size 1 on Cityscapes** and **per-GPU batch size 2 on ADE20K**.
  - When per-GPU `BS > 1`, images in a batch on one GPU have different numbers of kept tokens; DoViT **forces all batch images on that GPU to keep the exact same number of tokens** by averaging the per-image keep counts determined by confidence sorting.
  - Inference FLOPs, throughput, and FPS are measured by averaging over 100 randomly sampled validation images; Cityscapes throughput/FPS is measured on **$512 \times 512$ random crops** rather than full $1024 \times 2048$ images.

### (e) Exact Benchmark Metrics
- **Cityscapes (`1024 x 2048` for FLOPs/Params, 19 classes; Table 1):**

| Model / Backbone | Baseline mIoU (%) | DoViT mIoU (%) | Baseline Params (M) | DoViT Params (M) | Baseline FLOPs (G) | DoViT FLOPs (G) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SETR / ViT-L | 78.10 | **77.98** (-0.22) | 305.74 | 306.54 (+0.8) | 2484.27 | **1088.80** (-56%) |
| SETR / ViT-B | 76.59 | **76.40** (-0.19) | 87.62 | 88.23 (+0.6) | 703.28 | **330.09** (-53%) |
| SETR / ViT-S | 74.80 | **75.13** (+0.33) | 22.57 | 22.89 (+0.3) | 177.99 | **91.13** (-49%) |
| SETR / DeiT-B | 77.41 | **76.70** (-0.71) | 87.62 | 88.23 (+0.6) | 703.28 | **332.73** (-53%) |
| SETR / DeiT-S | 75.14 | **74.63** (-0.51) | 22.57 | 22.89 (+0.3) | 177.99 | **83.64** (-53%) |
| Segmenter / ViT-L | 79.10 | **78.47** (-0.63) | 333.82 | 334.62 (+0.8) | 2705.40 | **1257.86** (-54%) |
| Segmenter / ViT-B | 77.83 | **77.40** (-0.43) | 103.38 | 103.99 (+0.6) | 826.99 | **442.19** (-47%) |
| Segmenter / ViT-S | 76.61 | **76.65** (+0.04) | 26.47 | 26.79 (+0.3) | 208.05 | **119.50** (-43%) |

  *(Comparison to DynamicViT on SETR ViT-B: DyViT-B/0.9 drops -4.99 mIoU to 71.60% at only -11% FLOPs [626.79G]; DyViT-B/0.85 drops -6.48 mIoU to 70.11% at -17% FLOPs [581.84G].)*

- **ADE20K (`512 x 512`, 150 classes; Table 2):**
  - SETR / ViT-B: Baseline **46.37** mIoU, **88.54G** FLOPs $\rightarrow$ DoViT-B ($\xi=0.985$): **46.54** (+0.17), **66.06G** (-25%); ($\xi=0.98$): **46.41** (+0.04), **63.16G** (-29%); ($\xi=0.96$): **45.74** (-0.63), **61.07G** (-31%).
  - SETR / ViT-S: Baseline **42.81**, **22.82G** $\rightarrow$ DoViT-S ($\xi=0.985 / 0.98 / 0.96$): **42.56** / 19.85G (-13%), **42.33** / 19.53G (-14%), **42.26** / 18.15G (-20%).
  - SETR / DeiT-B: Baseline **43.67**, **88.54G** $\rightarrow$ DoDeiT-B ($\xi=0.96$): **43.24** (-0.43), **60.18G** (-32%).
  - Segmenter / ViT-S: Baseline **46.19**, **26.57G** $\rightarrow$ DoViT-S ($\xi=0.96$): **45.84** (-0.35), **21.75G** (-18%).
- **Speedup & Head Overhead (Sec. 4.2, Fig. 3–4, Table 3):**
  - **Head parameter overhead:** $+0.3\text{M}$ (ViT-S), $+0.6\text{M}$ (ViT-B), $+0.8\text{M}$ (ViT-L).
  - **Cityscapes (`512 x 512` crops, 1x V100):** Throughput and FPS of Base and Large models improve by **$>2\times$**. Without self-distillation (Fig. 4b), varying $\xi \in [0.95, 0.99]$ increases ViT-B throughput from 34.1 im/s to $[63, 83]$ im/s and FPS from $1.52$ to $>4.42$ FPS ($\ge 2.9\times$).
  - **ADE20K (`512 x 512`, 1x V100):** ViT-L ($\xi=0.98$) improves throughput by **+27%** and FPS by **+30%**. For ViT-S, throughput improves +23% **but FPS decreases slightly** due to auxiliary head overhead.
  - **Ablation (Table 3, SETR-DoViT-B Cityscapes):** DoViT alone: 75.37 mIoU $\rightarrow$ +Token Merging: 75.66 (+0.29) $\rightarrow$ +Self-Distillation: 76.40 (+0.74).

### (f) Limitations & Applicability to 24L Prithvi-EO-2.0-300M
- **Strengths for Prithvi-EO-2.0-300M:**
  1. Already proven on **24L ViT-L** with decision layers `{6, 12, 18}` and on **$512 \times 512$ / $P=16$ ($32 \times 32 = 1{,}024$ tokens)**—matching Prithvi's token geometry.
  2. Token Reconstruction $\mathcal{R}$ restores a dense $32 \times 32$ feature map, keeping compatibility with dense FCN/conv decoders.
  3. Skipping both MSA and FFN in bypassed blocks targets the $8ND^2$ FFN bottleneck that dominates at $N=1{,}024$.
- **Limitations & Failure Risks:**
  1. **No context-retention guard for binary burn scars:** In binary segmentation ($C=2$), easy background land tokens can saturate $q^\ell > \xi$ at Block 6, leaving almost only rare burn-scar boundary tokens in Blocks 7–24. Unlike DToP, DoViT only pools stopped tokens into a single `[CLS]` vector (Eq. 8)—which standard Prithvi FCN/UNet decoders either discard or lack—risking severe context starvation.
  2. **Multi-layer UNet skip mismatch:** Because stopped tokens exit MSA+FFN early, skip taps at intermediate layers (e.g., Blocks 6, 12, 18, 24) receive frozen shallow representations for stopped tokens alongside deep features for kept tokens.
  3. **Batching (`BS > 1`) constraint:** Per-image variable keep counts require `BS=1` or equalizing token counts across the batch via confidence sorting, diminishing per-sample adaptivity at higher batch sizes.

---

## 2. DToP — Dynamic Token Pruning in Plain Vision Transformers for Semantic Segmentation

### (a) Citation Metadata
- **Title:** *Dynamic Token Pruning in Plain Vision Transformers for Semantic Segmentation*
- **Authors:** Quan Tang, Bowen Zhang, Jiajun Liu, Fagui Liu, Yifan Liu (South China University of Technology; The University of Adelaide; CSIRO)
- **Venue / Year / arXiv ID:** Preprint, September 28, 2023 — `arXiv:2308.01045v2 [cs.CV]`

### (b) Exit Granularity & Exit Architecture
- **Granularity:** **Token/patch-level** early exit, explicitly augmented with **per-class context-preservation retention**.
- **Stage Division:** Plain ViT backbone split into $M$ stages using inherent auxiliary heads $\mathcal{H}_m$ ($m \in \{1, \dots, M\}$) at layer $l_m$:
  - ViT-Base (12L): 3 stages, pruning at layers **$\{6, 8\}$** (final prediction at layer 12).
  - ViT-Large (24L): 3 stages, pruning at layers **$\{8, 16\}$** (final prediction at layer 24).
- **Auxiliary Head ($\mathcal{H}_m$):**
  - Primary design: **Adapted Attention-to-Mask (ATM)** module from SegViT—a lightweight transformer decoder where $K$ learnable class tokens cross-attend to encoder tokens $Z_{l_m}$; class token outputs produce class probabilities and attention maps form mask groups whose dot product yields $P_m = \mathcal{H}_m(Z_{l_m}) \in \mathbb{R}^{N \times K}$ (Eq. 2). Modified by (1) reducing ATM decoder layers and (2) decoupling cascaded ATM blocks into independent stage heads with separate learnable class tokens.
  - Also evaluated with standard **FCN ($1 \times 1$ conv / naive upsampling)** auxiliary heads (SETR).
- **Halting / Pruning Criterion & Context Retention:**
  - Let $p_{m,n}$ be the maximum predicted probability of token $n$ in $P_m$. Token $n$ is pruned (halted) if **$p_{m,n} \ge p_0$** ($p_0 = 0.95$ default for ATM; $p_0 = 0.98$ for FCN/SETR); otherwise it is kept.
  - **Upholding Context Information (Sec. 3.4):** To prevent easy categories (e.g., sky) from exiting completely and starving remaining hard tokens of inter-class context, for every semantic class appearing in the current image, DToP retains the **top-$k$ highest-confidence tokens** ($k = 5$ default; or all of them if fewer than $k$ exceed $p_0$) to continue alongside hard tokens in subsequent layers. (Table 5 also tests `Avg & Top-k`, which averages easy tokens into one representative token per class plus top-$k$, achieving 49.7 vs. 49.5 mIoU for `Top-k` alone at $p_0=0.90$.)

### (c) Decoder Connection & Spatial Grid Preservation
- **No Token Reconstruction Needed (Sec. 2.3 & 3.2):**
  - Unlike DoViT, DToP **finalizes the semantic predictions of pruned easy tokens directly at $\mathcal{H}_m$** rather than passing their features forward to a final shared decoder.
  - After the final stage completes predictions for the remaining hard tokens (and retained top-$k$ context tokens), **predictions from each stage are directly combined/stitched by token index** to assemble the full dense segmentation map.
  - *Important ATM subtlety (Footnote 2, p. 6):* With FCN heads, pruned tokens keep their exact auxiliary prediction; with ATM, some pruned tokens' final segmentation can still shift due to the attention-to-mask mechanism.

### (d) Training Regime, Auxiliary Losses & Batching Caveats
- **Three Training Schemes Compared (Table 1, ADE20K ViT-B ATM):**
  - `DToP@Direct` (inference-only on pretrained baseline, 0 extra hrs): 109.9 $\rightarrow$ 87.5 GFLOPs, mIoU 49.7 $\rightarrow$ 47.9 (**-1.8**).
  - **`DToP@Finetune`** (default; finetune segmentation heads for **40k iterations**, 2.5 hrs on 8x A100): **86.8 GFLOPs**, mIoU **49.8 (+0.1)**.
  - `DToP@Retrain` (retrain entire model 160k iters, 12.0 hrs on 8x A100): 87.5 GFLOPs, mIoU 49.1 (**-0.6**).
- Training uses `mmsegmentation` settings, $p_0=0.95$ during training, $k=5$, single-scale evaluation, and average GFLOPs across the validation set.
- **Batching Caveat (Sec. 5):** The authors explicitly acknowledge: *"Similar to all other dynamic networks, DToP can not take full advantage of the calculation efficiency of a mini-batch."* **No wall-clock latency or FPS numbers are reported anywhere in the paper**—only theoretical GFLOPs.

### (e) Exact Benchmark Metrics
- **Main Benchmark Results (Table 7, `DToP@Finetune`):**

| Method (Backbone, Prune Layers) | $p_0$ | ADE20K mIoU (%) / GFLOPs | Pascal Context mIoU (%) / GFLOPs | COCO-Stuff-10K mIoU (%) / GFLOPs |
| :--- | :---: | :---: | :---: | :---: |
| SETR (ViT-B, $\{6,8\}$) | – | 47.0 / 107.7 | 58.1 / 92.4 | 41.2 / 107.7 |
| + DToP@Finetune | 0.90 | 46.3 / 72.5 (-32.7%) | 57.5 / 61.4 (-33.6%) | 40.6 / 77.6 (-27.9%) |
| + DToP@Finetune | 0.98 | **47.0** / **80.6** (-25.2%) | **58.2** / **69.1** (-25.2%) | **40.9** / **86.4** (-19.8%) |
| SegViT (ViT-L, $\{8,16\}$) | – | 53.3 / 617.0 | 63.0 / 315.4 | 47.4 / 366.9 |
| + DToP@Finetune | 0.90 | 52.4 / 380.3 (-38.4%) | 62.2 / 206.1 (-34.7%) | 46.6 / 253.1 (-31.0%) |
| + DToP@Finetune | 0.95 | **52.8** / **412.8** (-33.1%) | **62.7** / **224.3** (-28.9%) | **47.1** / **276.2** (-24.7%) |

- **Head & Pruning Method Ablations (ADE20K ViT-B, Tables 4–6):**
  - **Pruning positions (Table 4):** `{6}` (49.4 / 85.7G), `{8}` (49.4 / 92.1G), **`{6, 8}`** (**49.8 / 86.8G**), `{3, 6, 8}` (48.3 / 74.5G).
  - **Pruning methods at $p_0=0.90$ (Table 5, Baseline 49.7 / 109.9G):** Remove (48.7 / 82.6G), Top-35% (48.7 / 84.6G), Average (48.9 / 83.5G), Top-$k$ (49.5 / 83.6G), **Avg & Top-$k$** (**49.7 / 83.6G**).
  - **Decode / Aux head combinations (Table 6):**
    - ATM / ATM ($p_0=0.90$): 49.7 / 109.9G $\rightarrow$ **49.5 / 83.6G**.
    - FCN / FCN ($p_0=0.98$): 47.0 / 107.7G $\rightarrow$ **47.0 / 80.6G**.
    - FCN / ATM ($p_0=0.90$): 49.6 / 107.7G $\rightarrow$ **48.4 / 83.4G**.
    - ATM / FCN ($p_0=0.90$): 47.9 / 109.9G $\rightarrow$ **46.9 / 73.3G**.
  - **Head FLOP overhead:** Not separately tabulated, though $\{6,8\}$ ATM aux heads are included in the reported total GFLOPs (e.g., 109.9G baseline with ATM vs. 107.7G with FCN in Table 6).

### (f) Limitations & Applicability to 24L Prithvi-EO-2.0-300M
- **Strengths for Prithvi-EO-2.0-300M:**
  1. Validated on **24L ViT-L** at layers **$\{8, 16\}$** (33% and 67% depth).
  2. **Top-$k$ per-class context retention ($k=5$)** directly solves the easy-background collapse problem on binary burn scars: even if 95% of unburned land exits at Layer 8, $k=5$ representative unburned tokens remain in Layers 9–24 to anchor burn-scar boundary attention.
  3. Only requires short head-only finetuning (`DToP@Finetune`), keeping frozen or lightly tuned Prithvi backbone weights intact.
- **Limitations & Failure Risks:**
  1. **No proven GPU speedup (`BS > 1`):** Only GFLOPs are measured; ragged token counts across images prevent standard batched execution.
  2. **Incompatible with spatial-convolution / multi-tap decoders (FCN/UNet):** Finalizing predictions at $\mathcal{H}_m$ works cleanly when each patch is decoded independently (SETR-Naive or ATM), but breaks if the main decoder applies $3 \times 3$ spatial convs across a 2D $32 \times 32$ grid or taps Blocks `{6, 12, 18, 24}` jointly (unless combined with DoViT-style feature reconstruction $\mathcal{R}$).
  3. **ATM overhead for $K=2$:** On binary burn scars, FCN $1 \times 1$ aux heads (Table 6: 0.0 mIoU drop at $p_0=0.98$, -25.2% GFLOPs) are far simpler than ATM, though ATM's spatial cross-attention is stronger on multi-class EO.

---

## 3. SAC-ViT — Semantic-Aware Clustering Vision Transformer with Early Exit

### (a) Citation Metadata
- **Title:** *SAC-ViT: Semantic-Aware Clustering Vision Transformer with Early Exit*
- **Authors:** Youbing Hu, Yun Cheng, Anqi Lu, Dawei Wei, Zhijun Li (Harbin Institute of Technology; Swiss Data Science Center, Zurich; Xidian University)
- **Venue / Year / arXiv ID:** Preprint, February 27, 2025 — `arXiv:2503.00060v1 [cs.CV]`

> [!WARNING]
> **Task Mismatch Notice:** Despite "Semantic-Aware Clustering" in its title, **SAC-ViT is strictly an image classification architecture** evaluated on ImageNet-1K with DeiT-S (`[CLS]` token classification). It has **no segmentation decoder, no mIoU evaluation, and no dense pixel-level output**.

### (b) Exit Granularity & Exit Architecture
- **Granularity:** Two-stage hybrid: **sample-level (image-level) Early Exit** in Stage 1 (EE), followed by **non-iterative 2-cluster token grouping** in Stage 2 (SAC) for hard images. Both stages **share the exact same ViT encoder, positional embeddings, and classifier weights**.
- **Stage 1 — Early Exit (EE) Stage:**
  - Input image $\mathbf{I} \in \mathbb{R}^{H \times W \times C}$ is downsampled $2\times$ to $\tilde{\mathbf{I}} \in \mathbb{R}^{\frac{H}{2} \times \frac{W}{2} \times C}$ ($112\times 112 \rightarrow N=49$ tokens at $P=16$; or $144\times 144 \rightarrow N=81$ tokens for SAC-ViT*), reducing tokens by $4\times$.
  - Passed through **all $L$ ViT layers** (DeiT-S, $L=12$) to obtain $z^L_{cls}$ and classifier distribution:
    $$\mathbf{p} = \mathcal{F}(z^L_{cls}) = [p_1, p_2, \dots, p_C], \qquad j = \arg\max_i p_i \quad \text{(Eqs. 8–9)}$$
  - **Exit Criterion:** If **$p_j > \eta$**, terminate inference immediately and return class $j$; otherwise proceed to Stage 2.
- **Stage 2 — Semantic-Aware Clustering (SAC) Stage:**
  - **Token Scoring:** Global moving average of `[CLS]` attention scores across encoder layers:
    $$\bar{\mathbf{a}}^l_{cls} = \beta \cdot \bar{\mathbf{a}}^{l-1}_{cls} + (1 - \beta) \cdot \mathbf{a}^l_{cls}, \quad \beta = 0.99 \quad \text{(Eq. 10)}$$
  - Sort the $N$ tokens and split into $M = \lfloor \alpha N \rfloor$ **target tokens** $T$ and $(N-M)$ **non-target (background) tokens** $T'$ ($\alpha = 0.5$ default).
  - **Target Mapping & Feature Fusion:** Each target token $i \in T$ maps to 4 high-resolution tokens in $\mathbf{I}$ ($4M$ tokens total, implemented by embedding full $\mathbf{I}$ and indexing):
    $$(id_1, id_1 + 1, id_1 + 2H_1, id_1 + 2H_1 + 1), \quad id_1 = 4i - 2(i \% H_1), \quad H_1 = \lfloor H/2P \rfloor \quad \text{(Eq. 11)}$$
    An MLP expands $T$ ($M \rightarrow 4M$) and adds it element-wise to the high-res target tokens $\tilde{T}$.
  - **Clustered Local MHSA:** Low-res non-target tokens $T'$ from Stage 1 are **reused** ($N-M$ tokens). In every encoder block, MHSA runs **separately within $\tilde{T}$ (size $4M$) and $T'$ (size $N-M$)** with a shared `[CLS]` token, followed by FFN. MHSA complexity becomes (Eq. 12):
    $$O(\text{MHSA}) = \underbrace{4ND^2 + 2N^2D}_{\text{EE stage}} + \underbrace{16MD^2 + 2(4M)^2D}_{\text{SAC target}} + \underbrace{4(N-M)D^2 + 2(N-M)^2D}_{\text{SAC non-target}}$$

### (c) Decoder Connection & Spatial Grid Preservation
- **No dense decoder exists.** Stage 1 produces only a global `[CLS]` class prediction from a $2\times$-downsampled image.
- In Stage 2, the image representation is **heterogeneous in spatial resolution**: $4M$ fine tokens at $P\times P$ resolution plus $(N-M)$ coarse tokens at $2P\times 2P$ resolution. Feeding this into a dense spatial segmentation decoder would require replicating/upsampling each of the $(N-M)$ coarse tokens back to 4 fine spatial slots and scattering both sets onto the original $H/P \times W/P$ grid.

### (d) Training Regime, Auxiliary Losses & Batching Caveats
- **Loss Function (Eq. 13):**
  $$\mathcal{L}_{loss} = CE(\mathbf{p}_{sac}, \mathbf{y}) + KL(\mathbf{p}_{ee}, \mathbf{p}_{sac})$$
  where $\eta = 1$ during training so every sample executes both stages, and Stage 2 provides soft KL distillation targets to Stage 1 (Table 8 shows `CE+KL` beats `CE+CE` by +0.3% EE / +0.4% SAC).
- **Schedule:** 350 epochs on ImageNet-1K (10x RTX 4090); first 200 epochs train without clustering (full-res tokens in SAC), enabling clustering + non-target reuse for the final 150 epochs.
- **Batching Behavior:** Throughput is benchmarked at **BS=1024** over 50,000 ImageNet validation images on 1x RTX 4090. Because $M = \lfloor \alpha N \rfloor$ is a **fixed ratio** ($\alpha=0.5$), every sample routed to Stage 2 has the **exact same token counts** ($4M$ target + $N-M$ non-target), avoiding ragged per-sample tensor shapes within the Stage-2 sub-batch. However, **hard samples pay both Stage 1 (all $L$ layers at $0.25N$) and Stage 2 (all $L$ layers at $(4\alpha + 1 - \alpha)N$)**.

### (e) Exact Benchmark Metrics
- **ImageNet-1K (DeiT-S backbone, $224 \times 224$ unless `*` = $288 \times 288$; Tables 3–5):**

| Model / Setting | $\eta$ | Top-1 Acc (%) | FLOPs (G) | Throughput (img/s, 4090 BS=1024) |
| :--- | :---: | :---: | :---: | :---: |
| DeiT-S Baseline | – | 79.8 | 4.63 | 2601 |
| SAC-ViT | 0.45 | **79.8** (+0.0) | **1.75** ($\downarrow$62%) | **5140** ($\uparrow$1.98$\times$) |
| SAC-ViT | 0.47 | 80.0 (+0.2) | 1.81 ($\downarrow$61%) | 5055 ($\uparrow$1.94$\times$) |
| SAC-ViT | 0.52 | 80.5 (+0.7) | 2.03 ($\downarrow$56%) | 4813 ($\uparrow$1.85$\times$) |
| SAC-ViT | 0.62 | **80.8** (+1.0) | **2.21** ($\downarrow$52%) | 4386 ($\uparrow$1.69$\times$) |
| SAC-ViT | 0.74 | 81.0 (+1.2) | 2.61 ($\downarrow$44%) | 3722 ($\uparrow$1.43$\times$) |
| SAC-ViT | 0.85 | **81.1** (+1.3) | 3.52 ($\downarrow$24%) | 2844 ($\uparrow$1.09$\times$) |
| SAC-ViT* ($288\times 288$) | 0.73 | **82.3** | **3.2** | – |

- **Variant Ablations (Table 5):** Naive progressive clustering at layers $\{3,6,9\}$: 65.4% EE / 78.5% SAC; Random clustering: 74.8% EE / 79.9% SAC; SAC-ViT: **76.2% EE / 81.1% SAC**.
- **Overhead:** Reuses identical encoder/classifier weights; only adds an MLP for Stage-1 $\rightarrow$ Stage-2 target feature fusion.

### (f) Limitations & Applicability to 24L Prithvi-EO-2.0-300M
- **Why SAC-ViT is poorly suited for Prithvi-EO dense segmentation:**
  1. **Classification-only `[CLS]` exit:** Exiting whole images at $2\times$ downsampled resolution ($16 \times 16$ patches) cannot produce $32 \times 32$-token dense masks without losing $4\times$ spatial resolution on exited samples—fatal for small/thin burn scars. (Wait: for **EuroSAT classification**, its sample-level coarse-to-fine EE could apply, though Prithvi's dense MAE pretraining lacks a supervised `[CLS]` attention prior.)
  2. **Stage 1 runs all 24 layers:** Unlike intermediate-depth early exits, Stage 1 runs the full 24L backbone at $256$ tokens before *starting* Stage 2 from scratch on fine+coarse tokens, adding latency for every non-exited EO tile.
  3. **Fixed $\alpha$ & mixed-resolution grid:** Hardcoding $\alpha=0.5$ forces half the patches to stay at $2\times$-coarser resolution, corrupting dense pixel boundaries in multi-class EO unless unmerged and refined.

---

## 4. CBT — Class Based Thresholding in Early Exit Semantic Segmentation Networks

### (a) Citation Metadata
- **Title:** *Class Based Thresholding in Early Exit Semantic Segmentation Networks*
- **Authors:** Alperen Görmez, Erdem Koyuncu (University of Illinois Chicago)
- **Venue / Year / arXiv ID:** Preprint, October 27, 2022 — `arXiv:2210.15621v1 [cs.CV]`

### (b) Exit Granularity & Exit Architecture
- **Granularity:** **Pixel-level (spatial-location)** early exit using **class-specific confidence thresholds** $T = [T_1, \dots, T_K] \in [0, 1]^K$, built directly atop the CNN early-exit framework **ADP-C** (*Anytime Dense Prediction with Confidence Adaptivity*, Liu et al., ICLR 2022).
- **Exit Architecture:**
  - Attaches 3 early-exit heads to **HRNetV2-W18** and **HRNetV2-W48** at the exact positions/structures of ADP-C ($N = 4$ exits total, $n \in \{1, 2, 3, 4\}$).
- **Neural-Collapse Class Threshold Calibration (Eqs. 1–3):**
  - Exploits *cascading neural collapse*: across training pixels belonging to ground-truth class $k$ (index set $S^k$), compute the mean softmax probability vector at exit $n$ and average across all $N$ exits:
    $$\bar{p}_n^k = \frac{1}{|S^k|} \sum_{(m,h,w) \in S^k} p_n[m, h, w] \in [0, 1]^K \quad \text{(Eq. 1)}$$
    $$P^k = \frac{1}{N} \sum_{n=1}^N \bar{p}_n^k \quad \text{(Eq. 2)}$$
  - Initialize $T_k$ as the **top-1 minus top-2 margin** of $P^k$ (higher margin = easier class $\rightarrow$ needs a *lower* exit threshold).
  - Inversely rescale $T_k$ into $[\alpha, \beta]$ ($\beta = 0.998$ fixed to match ADP-C; $\alpha \in \{0.70, 0.80, 0.90, 0.95, 0.99\}$):
    $$T_k \leftarrow \left( 1 - \frac{T_k - \min_\ell T_\ell}{\max_\ell T_\ell - \min_\ell T_\ell} \right)(\beta - \alpha) + \alpha \quad \text{(Eq. 3)}$$
- **Inference Masking Rule (Sec. 2):**
  - At exit $n$ ($n \ge 1$; no masking before Exit 1), for pixel probabilities $\pi \in [0, 1]^K$ and $j = \arg\max \pi$: if **$\pi_j > T_j$**, mark pixel as confidently predicted (class $j$) by setting binary spatial mask $M = 0$ at that location ($M = 1$ elsewhere).

### (c) Decoder Connection & Spatial Grid Preservation
- Masking operates directly on 2D spatial feature grids via ADP-C's **binary spatial mask $M$**: at locations where $M = 0$, subsequent convolutional layers skip computation and **reuse/carry forward the already-computed values** into the spatial grid, keeping dense spatial alignment intact for final upsampling/fusion across HRNetV2's four resolutions.

### (d) Training Regime, Auxiliary Losses & Batching Caveats
- **Training:**
  - **Cityscapes:** Uses pretrained multi-exit weights released by ADP-C ($2048 \times 1024$, 19 classes).
  - **ADE20K:** Trained from scratch with an **unweighted sum of all 4 exit losses** (each weight $= 1$), 200,000 iterations, batch size 16 on 1x NVIDIA RTX A6000.
  - Threshold vector $T$ (Eqs. 1–3) is computed **post-hoc from training-set predictions** with zero additional gradient training.
- **Hardware & Batching Caveats:**
  - Reports **theoretical GFLOPs only**; **no FPS or wall-clock latency** is measured. Skipping irregular pixels in CNN feature maps requires specialized sparse/masked conv execution (like ADP-C) and does not yield dense tensor speedups on standard GPU convs when `BS > 1`.
  - **Severe failure on many-class early exits (ADE20K, 150 classes):** Exits 1–3 achieve near-unusable mIoU (4.12 / 5.16 / 12.15 vs. 42.82 at Exit 4 on HRNetV2-W48), limiting CBT's savings to just 6% GFLOPs.

### (e) Exact Benchmark Metrics
- **Cityscapes (`2048 x 1024`, 19 classes; Table 1):**

| Method | Model | Exit 1 mIoU / GFLOPs | Exit 2 mIoU / GFLOPs | Exit 3 mIoU / GFLOPs | Exit 4 mIoU / GFLOPs |
| :--- | :--- | :---: | :---: | :---: | :---: |
| ADP-C ($t=0.998$) | HRNetV2-W48 | 44.34 / 41.92 | 60.13 / 93.90 | 76.82 / 259.33 | **81.31 / 387.80** |
| CBT $[0.99, 0.998]$ | HRNetV2-W48 | 44.34 / 41.92 | 59.85 / 84.02 (-10.5%) | 76.29 / 206.89 (-20.2%) | **80.69 / 299.10 (-22.9%)** |
| CBT $[0.95, 0.998]$ | HRNetV2-W48 | 44.34 / 41.92 | 57.97 / 71.57 | 72.86 / 155.77 | 76.60 / 222.65 |
| CBT $[0.90, 0.998]$ | HRNetV2-W48 | 44.34 / 41.92 | 56.05 / 65.91 | 68.92 / 132.49 | 72.29 / 186.31 |
| ADP-C ($t=0.998$) | HRNetV2-W18 | 40.83 / 23.68 | 48.19 / 33.27 | 68.26 / 45.40 | **77.02 / 58.90** |
| CBT $[0.99, 0.998]$ | HRNetV2-W18 | 40.83 / 23.68 | 48.07 / 31.74 | 67.98 / 41.40 (-8.8%) | **76.57 / 51.26 (-13.0%)** |
| CBT $[0.95, 0.998]$ | HRNetV2-W18 | 40.83 / 23.68 | 46.97 / 29.51 | 64.88 / 36.25 | 72.18 / 43.35 |
| CBT $[0.90, 0.998]$ | HRNetV2-W18 | 40.83 / 23.68 | 45.79 / 28.39 | 61.32 / 33.72 | 67.45 / 39.42 |

- **ADE20K (150 classes; Table 2):**
  - HRNetV2-W48: ADP-C Exit 4 **42.82 mIoU / 100.28G** vs. CBT $[0.90, 0.998]$ **41.85 mIoU / 94.31G** (-6.0% GFLOPs, -0.97 mIoU); CBT $[0.80, 0.998]$ **40.17 / 90.25G**; CBT $[0.70, 0.998]$ **37.54 / 86.52G**.
  - HRNetV2-W18: ADP-C Exit 4 **9.74 mIoU / 19.04G** vs. CBT $[0.90, 0.998]$ **11.78 / 17.89G**, CBT $[0.80, 0.998]$ **11.95 / 17.26G** (+22.7% relative mIoU gain), CBT $[0.70, 0.998]$ **11.88 / 16.71G** (relaxing thresholds helps under-confident small models emit predictions).
- **Head Overhead:** Inherited from ADP-C (not separately itemized).

### (f) Limitations & Applicability to 24L Prithvi-EO-2.0-300M
- **Direct Architectural Applicability: Low.** Built strictly for multi-resolution CNNs (HRNetV2) using pixel-wise sparse conv masking (ADP-C), not ViT sequence compaction.
- **Conceptual Applicability to Prithvi-EO: High as a drop-in thresholding rule (especially for Binary Burn Scars):**
  1. **Asymmetric Binary Thresholding ($K=2$):** In Eq. (3), with $K=2$ classes (unburned background vs. burn scar), the easier majority class (unburned) automatically receives $T_{\text{bg}} = \alpha$ (exiting early at Block 6/8) while the harder minority class (burn scar) receives $T_{\text{burn}} = \beta = 0.998$ (kept through Block 24). This can be grafted **post-hoc** onto DoViT or DToP with zero extra parameters.
  2. **Multi-class EO Caution:** CBT's ADE20K collapse (Exits 1–3 at 4–12 mIoU) demonstrates that on high-class-count datasets, early ViT/CNN probes have low margin separation; aggressive $\alpha$ hurts rare EO classes, and class-only thresholds still ignore spatial edge difficulty (e.g., an interior burn-scar patch vs. a mixed boundary patch).

---

## Synthesis: Design Takeaways for 24L Prithvi-EO-2.0-300M ($32 \times 32$ Patches)

1. **Best ViT Early-Exit Blueprint = DoViT Execution + DToP Context Guard + CBT Asymmetric Thresholds:**
   - **DoViT** provides the only segmentation-verified **token-compaction + reconstruction ($\mathcal{G}, \mathcal{R}$)** pipeline with proven **$>2\times$ wall-clock GPU speedup** on 24L ViT-L at $N=1{,}024$ tokens ($512\times 512$, $P=16$) and full dense-decoder compatibility.
   - **DToP** provides the critical **top-$k$ per-class retention ($k=5$)** missing from DoViT, preventing total exit of the majority background class in binary burn-scar scenes.
   - **CBT** provides a training-free, **class-specific $[\alpha, \beta]$ threshold calibration** that naturally assigns strict high thresholds ($\beta$) to rare foreground classes (burn scars) and relaxed thresholds ($\alpha$) to easy background classes.
2. **Critical Open Risks for Prithvi-EO:**
   - **Mini-batch execution (`BS > 1`):** Both DoViT and DToP suffer from ragged per-image token counts in batched inference (DoViT forces uniform keep-counts per GPU batch; DToP leaves batching unsolved).
   - **Multi-tap UNet decoders:** Neither DoViT nor DToP tests multi-layer skip-connection decoders (e.g., tapping Blocks 6, 12, 18, 24); skipping Blocks 7–24 for early-exited tokens introduces cross-depth feature misalignment at UNet skip taps, making single-tap FCN/ATM decoders safer for token-level early exit.
