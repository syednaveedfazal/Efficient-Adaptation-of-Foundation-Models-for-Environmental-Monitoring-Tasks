# ViT Early Exit Literature Review: Technical Analysis & EAFM Applicability

> **Scope & Verification Note:** Every title, author list, venue/arXiv identifier, equation, hyperparameter, and table metric below is verified directly against the 4 full-text source PDFs in `/home/s07akhan/EAFM/research_p/Early Exit/`. EAFM baseline references (`Prithvi-EO-2.0-300M`, 24L ViT-L, $32 \times 32$ tokens, `SATA Exp 1B`: `444.83 GFLOPs`, `8.74–9.00 ms` at `BS=4`, `0.6681 IoU`; `12L Distilled`: `369.23 GFLOPs`, `6.04–6.11 ms`, `0.6475 IoU`; EuroSAT classification) are taken strictly from the swarm assignment context (`#15`, `#16`).

---

## Executive Cross-Paper Overview

| Paper | Short Name | Granularity | Backbone Target | Exit / Scaling Criterion | Exit Head Architecture & Overhead | Batching (`BS=1` vs `BS>1`) | Direct EAFM Fit (`Prithvi-EO-2.0-300M` Seg / EuroSAT Cls) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Yin et al. (`arXiv:2112.07658v3`, 2022) | **A-ViT** | Token-level ACT halting (`[CLS]` + patch tokens) | DeiT-T / DeiT-S (12L ViT) | Cumulative sigmoid on dim $e=0$: $\sum_{l=1}^n h_k^l \ge 1-\epsilon$ | **0 extra heads**; reuses 1 embedding dim + 2 global scalars $(\gamma, \beta)$ | Measured at `BS=64` (TITAN RTX); per-image token counts vary (needs ragged/varlen packing) | **Seg:** High risk (permanent token drop breaks $32\times 32$ grid & blocks context). **EuroSAT:** High conceptual fit, requires full-backbone FT (no Mixup). |
| Wang et al. (`IEEE JSTARS`, 2023) | **DSViT** | **Static** 5-stage depth (input-size-conditioned pooling scale) | Custom 5-stage `DSA_Block` CNN-ViT hybrid + VGG16 decoder | **None** (no early exit; static $s = k^{L-i+1}$ from image size $n, L, m$) | **None** (no exit heads; all inputs traverse all 5 blocks) | Uniform static tensor shapes for all `BS >= 1`; no wall-clock latency reported | **Not an early-exit method.** Incompatible with frozen/LoRA Prithvi weights; only demonstrates spatial pooling before MHSA. |
| Xu et al. (`ACM MM`, 2023, `arXiv:2308.00255v1`) | **LGViT** | Sample-level early exit ($M$ intermediate exits) | ViT-B/16, DeiT-B, Swin-B | Softmax max-prob threshold: $\max_C p^m > \tau$ | Shallow **LPH** (1x1 + DWConv + 1x1 + Pool) & Deep **GAH** (AvgPool + MHSA + Pool); `+10M` to `+16M` params | Wall-clock latency measured strictly at **`BS=1`** (`5.03 ms` vs `6.49 ms`); `BS>1` suffers ragged exiting | **Seg:** Sample-level exit cannot adapt per-patch; high head overhead at $D=1024$. **EuroSAT:** Strong fit (frozen-backbone Stage-2 + CKA local/global head insight). |
| Bakhtiarnia et al. (`arXiv:2105.09121v3`, 2022) | **SL-ViT** | Sample-level anytime / multi-exit branches | CNNs (ResNet152, DenseNet201, InceptionV3, AudioCSRNet) | Confidence threshold or anytime deadline interruption | Single ViT encoder layer (**no `[CLS]`**, all tokens $\to$ 2-layer MLP); `0.56M–2.36M` params/branch | Anytime evaluated per-sample (`BS=1` random FLOP budgets); no GPU ms latency or `BS>1` batching | **Seg:** Designed to add global RF to *CNNs*, not ViTs; DISCO regresses a scalar count, not dense maps. **EuroSAT:** Shows frozen-backbone exits need nonlinear multi-token heads. |

---

## 1. A-ViT: Adaptive Tokens for Efficient Vision Transformer

### (a) Citation Metadata
- **Exact Title:** `A-ViT: Adaptive Tokens for Efficient Vision Transformer`
- **Authors:** Hongxu Yin, Arash Vahdat, Jose M. Alvarez, Arun Mallya, Jan Kautz, Pavlo Molchanov (NVIDIA)
- **Venue / Year / arXiv ID:** `arXiv:2112.07658v3 [cs.CV]`, 5 Oct 2022 (Project page: `https://a-vit.github.io/`; no conference venue header printed in the PDF).

### (b) Exit Granularity, Criterion & Exit Head Architecture
- **Exit Granularity:** **Token-level Adaptive Computation Time (ACT)** halting. Each spatial patch token $k \in \{1,\dots,K\}$ and the classification token $t_c$ maintains an independent halting accumulator $N_k$ and stops at a different transformer depth $N_k \le L$.
- **Backbone Flow (Sec. 3, Eqs. 1–2):**
  $$y = \mathcal{C} \circ \mathcal{F}^L \circ \mathcal{F}^{L-1} \circ \dots \circ \mathcal{F}^1 \circ \mathcal{E}(x), \qquad t_{1:K}^l = \mathcal{F}^l(t_{1:K}^{l-1})$$
  where $x \in \mathbb{R}^{C \times H \times W}$ is tokenized into $t_{1:K}^0 = \mathcal{E}(x) \in \mathbb{R}^{K \times E}$ ($K$ tokens, consistent embedding dimension $E$).
- **Zero-Parameter Halting Module & Exit Head Overhead (Eqs. 3, 5; Sec. 4.3):**
  - Instead of an auxiliary MLP/sub-network, A-ViT reserves a single existing coordinate $e$ (specifically $e = 0$, the first embedding dimension of $t_k^l$) to compute the per-layer halting score $h_k^l \in [0, 1]$:
    $$h_k^l = H(t_k^l) = \sigma(\gamma \cdot t_{k,e}^l + \beta), \qquad \sigma(u) = \frac{1}{1 + \exp(-u)}$$
    with $h_{1:K}^L = 1$ enforced at the final layer $L$.
  - **Parameter & Compute Overhead:** Only **2 global scalar parameters** $(\gamma, \beta)$ shared across all layers and tokens (`Params. free ✓` in Table 2); zero extra FLOPs/layers.
  - **Justification & Overhead Ablation (Sec. 4.3):** Zeroing one random embedding entry without fine-tuning reduces ImageNet-1K Top-1 by only $0.08\% \pm 0.04\%$ (DeiT-T) and $0.04\% \pm 0.03\%$ (DeiT-S) over 10 runs. Conversely, attaching an auxiliary 2-layer halting network (`192/96` hidden dims, GeLU/Sigmoid) at each layer of A-ViT-T yields only `+0.06%` accuracy while adding `+0.2M` parameters and `-12.6%` inference throughput overhead due to sequential execution.
- **Halting Condition, Remainder & Mean-Field Output (Eqs. 4, 6, 7, 9; Algorithm 1):**
  - Token $k$ halts at layer $N_k$:
    $$N_k = \arg\min_{n \le L} \sum_{l=1}^{n} h_k^l \ge 1 - \epsilon$$
    where $0 < \epsilon < 1$ is a small positive constant permitting exit after layer 1.
  - Remainder $r_k$ and halting distribution $p_k^l$:
    $$r_k = 1 - \sum_{l=1}^{N_k - 1} h_k^l, \qquad p_k^l = \begin{cases} 0 & \text{if } l > N_k, \\ r_k & \text{if } l = N_k, \\ h_k^l & \text{if } l < N_k. \end{cases}$$
  - **Train vs. Inference Token Masking:** For $l > N_k$, during **training**, halted tokens are masked (`t ⊙ m`) by `(i) zeroing out the token value` and `(ii) blocking its attention to other tokens` so tensor shapes stay static. During **inference**, halted tokens are physically removed (`Token removal & reorg.`, Fig. 1).
  - **Class Token Aggregation (Eq. 9):** Mean-field weighting is applied **only** to the `[CLS]` token $t_c$; image/patch tokens contribute via self-attention before they halt and are **not** aggregated into the output:
    $$\mathcal{L}_{\text{task}} = \mathcal{C}(t_o), \qquad t_o = \sum_{l=1}^{L} p_c^l t_c^l$$

### (c) Training Objective & Hyperparameter Regime
- **Loss Formulation (Eqs. 8, 10–14):**
  - **Ponder loss** (encourages early token halting):
    $$\mathcal{L}_{\text{ponder}} := \frac{1}{K} \sum_{k=1}^{K} \rho_k = \frac{1}{K} \sum_{k=1}^{K} (N_k + r_k)$$
  - **Distributional prior regularization** (stabilizes ACT training against $\alpha_p$ sensitivity by matching layer-averaged halting scores $\mathcal{H} \in \mathbb{R}^L$ to a Gaussian-PDF target $\mathcal{H}^{\text{target}}$ centered at $N^{\text{target}}$):
    $$\mathcal{H} := \left[ \frac{\sum_{k=1}^K h_k^1}{K}, \frac{\sum_{k=1}^K h_k^2}{K}, \dots, \frac{\sum_{k=1}^K h_k^L}{K} \right], \qquad \mathcal{L}_{\text{distr.}} = \mathrm{KL}\!\left(\mathcal{H} \,\|\, \mathcal{H}^{\text{target}}\right)$$
  - **Total objective** (Eqs. 13–14):
    $$\mathcal{L}_{\text{overall}} = \mathcal{L}_{\text{task}} + \alpha_p \mathcal{L}_{\text{ponder}} + \alpha_d \mathcal{L}_{\text{distr.}}$$
- **Hyperparameters & Training Details (Sec. 4, Appendix B):**
  - **Backbone & Data:** Pretrained 12-layer DeiT-T and DeiT-S checkpoints fine-tuned for **100 epochs** on ImageNet-1K ($224\times 224$, $16\times 16$ patches) on **8 NVIDIA V100 GPUs** with AMP.
  - **Optimizer & Constants:** Adam, $\mathrm{lr} = 1.5 \times 10^{-3}$ with cosine lr decay; $\alpha_d = 0.1$, $\alpha_p = 5 \times 10^{-4}$; $\gamma = 5$, $\beta = -10$; $e = 0$. Other hyperparameters follow the DeiT repository.
  - **Training Incompatibilities:** Mixup and auxiliary distillation tokens are **removed** during fine-tuning because mixup is incompatible with adaptive inference (Sec. 4, p. 5), though Table 3 also reports `+ distl.` checkpoints. Removing $\mathcal{L}_{\text{distr.}}$ drops accuracy by `6.4%` at target depth 9 (Fig. 7); using $\mathcal{L}_{\text{distr.}}$ without $\mathcal{L}_{\text{ponder}}$ drops accuracy by `>2%` (Sec. 4.3).

### (d) Batch-Inference Behavior (`BS=1` vs. `BS>1` Ragged Exiting)
- **Measured Setting (Appendix B):** Throughput (Table 3) is benchmarked on an **NVIDIA TITAN RTX 2080 GPU** (PyTorch, CUDA 10.2) at **batch size 64** (100 warmup passes, median of 1,000 full-model passes). No `BS=1` or CPU latency numbers are reported.
- **Ragged-Token Caveat:** In A-ViT, each sample halts a different number of tokens at every layer (e.g., easy vs. hard samples in Fig. 5 exit ~5 layers apart, and Fig. 4b shows wide per-image halting variance across layers 4–10). While Fig. 1 illustrates `Token removal & reorg.` and Sec. 3 states halted tokens are removed at inference, the PDF does **not** document the exact `BS=64` ragged/packed tensor execution kernel (standard batched GEMMs require uniform sequence length per batch item unless padded/masked—which erases FLOP savings—or packed into variable-length/unpadded attention + FFN kernels).

### (e) Exact Quantitative Tables (ImageNet-1K)

**Table 2 (Comparison with prior dynamic halting mechanisms on DeiT-T):**

| Method | Params. Free | Avg. Depth $\downarrow$ | FLOPs $\downarrow$ | Top-1 Acc. $\uparrow$ (%) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline [43] (DeiT-T) | - | 12.00 | 1.3G | 71.3 |
| ACT [17] (layer-wise) | ✗ | 10.01 | 1.0G | 71.0 |
| Confidence threshold [31] | ✓ | 10.63 | 1.1G | 65.8 |
| Similarity gauging [12] | ✓ | 10.68 | 1.1G | 69.4 |
| PonderNet [1] | ✓ | 9.74 | 1.0G | 66.2 |
| DynamicViT [36] | ✗ | 7.62 | 0.9G | 70.9 |
| **Ours (A-ViT-T)** | **✓** | **7.23** | **0.8G** | **71.0** |

*Additional static-depth baseline (Sec. 4.1):* A-ViT-T outperforms an 8-layer DeiT-T sharp-halting baseline by **`+1.4%` Top-1** at similar throughput.

**Table 3 (Throughput on NVIDIA TITAN RTX 2080, `BS=64`):**

| Method | Params $\downarrow$ | FLOPs $\downarrow$ | Top-1 Acc. $\uparrow$ (%) | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| ViT-B [11] | 86M | 17.6G | 77.9 | 0.3K imgs/s |
| DeiT-S [43] | 22M | 4.6G | 78.9 | 0.8K imgs/s |
| DynamicViT [36] (S) | 23M | 3.4G | 78.3 | 1.0K imgs/s |
| **A-ViT-S** | **22M** | **3.6G** | **78.6** | **1.1K imgs/s** (`+38%`) |
| **A-ViT-S + distl.** | **22M** | **3.6G** | **80.7** | **1.1K imgs/s** |
| DeiT-T [43] | 5M | 1.2G | 71.3 | 2.1K imgs/s |
| DynamicViT [36] (T) | 5.9M | 0.9G | 70.9 | 2.9K imgs/s |
| **A-ViT-T** | **5M** | **0.8G** | **71.0** | **3.4K imgs/s** (`+62%`) |
| **A-ViT-T + distl.** | **5M** | **0.8G** | **72.4** | **3.4K imgs/s** |

*(Note: DeiT-T baseline FLOPs are printed as `1.3G` in Table 2 and `1.2G` in Table 3.)*

**Table 1 (Class-wise Sensitivity, ImageNet-1K static $\to$ adaptive Top-1 %):**
- *Favoring:* throne `56→74%`, lakeland terrier `64→78%`, cogi `60→74%`, african elephant `54→68%`, soft-coated wheaten terrier `68→82%`.
- *Sensitive:* muzzle `58→38%`, sewing machine `80→62%`, vaccume `37→28%`, flute `38→20%`, shovel `64→46%`.
- *Stable:* yellow lady-slipper `100→100%`, leonberg `100→100%`, proboscis monkey `100→100%`, velvet `10→10%`, laptop `14→14%`.

### (f) Suitability & Failure Risks for EAFM (`Prithvi-EO-2.0-300M` & EuroSAT vs. `SATA Exp 1B`)
- **Dense EO Segmentation (`Prithvi-EO-2.0-300M`, $32\times 32$ spatial tokens) — High Failure Risk:**
  1. **No dense reconstruction path:** A-ViT discards halted tokens permanently and only mean-field aggregates the `[CLS]` token (`Eq. 9`). Dense segmentation (`PrithviFCNDecoder` / `PrithviUNetDecoder`) requires all $32\times 32 = 1024$ spatial tokens at the decoder. Freezing halted patch tokens at early layers ($l=2\dots 6$) instead of dropping them would feed unaligned, shallow-depth features alongside deep layer-24 features into the decoder, degrading boundary precision.
  2. **Context starvation on small/complex targets:** Blocking attention from halted tokens cuts off global background context for active tokens in deeper layers, and Table 1 shows large drops (`-18%` to `-20%`) on fine-grained or small-part classes (`muzzle`, `sewing machine`, `flute`). Fragmented burn scars or narrow linear EO features risk premature halting or context loss.
  3. **Training & batching friction vs. SATA Exp 1B:** SATA Exp 1B (`444.83 GFLOPs`, `8.74–9.00 ms` at `BS=4`, `0.6681 IoU`) uses a fixed 4:1 merge ratio (`1024 -> 256` tokens) with `scatter_add_` unmerging, giving uniform `[B, K_l, D]` tensors at `BS=4` and retaining all 1024 spatial outputs. A-ViT requires 100-epoch full-backbone fine-tuning (cannot run post-hoc/LoRA-only without unfreezing the backbone), breaks with Mixup, and yields uneven token counts across `BS=4` samples.
- **EuroSAT Classification:**
  - **Viable & conceptually strong:** EuroSAT is a single-label 10-class scene classification task relying on `[CLS]` / global pooling, where homogeneous land-cover classes (SeaLake, Forest, Pasture) can halt spatial tokens early while complex scenes (Industrial, Residential) retain tokens deeper. However, `BS>1` throughput gains depend on unpadded/varlen kernels, whereas SATA Exp 1B gives deterministic `BS=4` latency reduction out of the box.

---

## 2. DSViT: Dynamically Scalable Vision Transformer for Remote Sensing Image Segmentation and Classification

### (a) Citation Metadata
- **Exact Title:** `DSViT: Dynamically Scalable Vision Transformer for Remote Sensing Image Segmentation and Classification`
- **Authors:** Falin Wang, Jian Ji (Corresponding author), and Yuan Wang (School of Computer Science and Technology, Xidian University, Xi'an, China)
- **Venue / Year / arXiv ID:** *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (JSTARS)*, Vol. 16, 2023, pp. 5441–5452; DOI: `10.1109/JSTARS.2023.3285259` (published 13 June 2023; no arXiv ID in PDF).

### (b) Exit Granularity, Criterion & Architecture Clarification
- **Critical Taxonomy Finding — NOT an Early-Exit / Dynamic-Depth Method:** Despite its title ("Dynamically Scalable"), DSViT performs **no input-dependent early exiting, no token halting, and no dynamic depth selection at inference**. Every input passes through a **fixed 5-layer `DSA_Block` encoder** (`Layer1`–`Layer5`), followed by either two FC layers + SoftMax (classification, Fig. 2) or a 5-stage VGG16-style deconvolutional U-Net decoder with skip connections (segmentation, Fig. 3, Table I).
- **What "Dynamically Scalable" Refers To (Static Resolution-Conditioned Pooling Factor):**
  - Inside `DSA_Block` $i \in \{1,\dots,L\}$ ($L=5$), the spatial downsampling factor $s$ applied before self-attention is computed *statically* from the input image size $n$, depth $L$, and lowest-level feature map size $m$:
    $$m \times k^{L-1} = n, \qquad s = k^{L - i + 1} \quad \text{(Sec. III-A, pp. 5443–5444)}$$
  - For $n=256$, $L=5$, $m=16$, this gives $k=2$ and per-layer reduction factors $s \in \{32, 16, 8, 4, 2\}$ (Sec. III-B, p. 5444; Sec. III-C states the same channel and reduction factors are used for $512 \times 512$ segmentation).
- **`DSA_Block` Equations (Sec. III-A, Eqs. 1–8):**
  1. Two $3\times 3$ Conv-BN-ReLU layers (`out_c ∈ ℝ^{H×W×N}`):
     $$out_c = 2 \times R\big(\mathrm{Nor}(\mathrm{conv}_{3\times 3}(x))\big) \quad \text{(Eq. 1)}$$
  2. Downsampling by factor $s$ (`out_de ∈ ℝ^{W/s × H/s × N}`), flattening, and LayerNorm:
     $$out_f = \mathrm{flatten}(out_{de}) \in \mathbb{R}^{\frac{WH}{s^2} \times N}, \qquad out_{bl} = \mathrm{LN}(out_f) \quad \text{(Eq. 2)}$$
  3. Multi-head self-attention + MLP + nearest-neighbor upsampling back to $H \times W \times N$, followed by Hadamard gating on $out_c$:
     $$[Q_i, K_i, V_i] = \mathrm{Linear}(out_{bl}) \quad \text{(Eq. 3)}, \qquad Temp^i = \frac{Q_i K_i^T}{\sqrt{d_h}} \quad \text{(Eq. 4)}, \qquad A^i = \frac{e^{Temp^i_j}}{\sum_j e^{Temp^i_j}} \quad \text{(Eq. 5)}$$
     $$S_A^i = A_i V_i \quad \text{(Eq. 6)}, \qquad MS^A = \mathrm{concat}(S_A^1, S_A^2, \dots, S_A^h) \quad \text{(Eq. 7)}$$
     $$out = out_m \otimes out_c \quad \text{(Eq. 8)}$$
     *(Note: Eqs. 3–7 in the PDF print $Q_i, K_i, V_i \in \mathbb{R}^{N \times d_h}$, $Temp, A \in \mathbb{R}^{N \times N}$, and $d_h = \frac{WH}{s^2 h}$, transposing channel $N$ and spatial sequence $\frac{WH}{s^2}$ relative to Eq. 2.)*
- **Exit Head Architecture & Overhead:** N/A (zero exit heads, zero confidence/entropy/halting criteria).

### (c) Training Objective & Hyperparameter Regime (Sec. IV-B, IV-C)
- **Loss Function:** Standard cross-entropy loss only (no ponder, KL, or auxiliary exit losses).
- **Classification Regime (UC Merced, WHU-RS19):** Input $256\times 256$, `BS=10`, initial $\mathrm{lr}=0.001$ (epoch-based attenuation), **400 epochs**, SGD with momentum $0.9$, weight decay $5 \times 10^{-5}$.
- **Segmentation Regime (Potsdam, LoveDA):** Input $512\times 512$, `BS=4`, initial $\mathrm{lr}=0.01$ (epoch-based attenuation), **400 epochs**, SGD with momentum $0.9$, weight decay $10^{-4}$.
- **Hardware:** PyTorch on Intel Core i7-7700K @ 4.20 GHz and NVIDIA GeForce GTX 1080 Ti GPU.

### (d) Batch-Inference Behavior (`BS=1` vs. `BS>1`)
- **Zero raggedness:** Because there is no conditional branching or token halting, `BS=1` and `BS>1` execute identical static tensor graphs. However, **no GPU or CPU wall-clock latency/throughput numbers are reported** anywhere in the paper (only per-block FLOPs and parameter counts in Table IV).

### (e) Exact Quantitative Tables

**Table IV (Per-Block Efficiency vs. Standard ViT Block):**

| Block | ViT Block | DSA Block1 | DSA Block2 | DSA Block3 | DSA Block4 | DSA Block5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FLOPs | 11.164G | 5.442G | 7.349G | 7.387G | 7.671G | 8.871G |
| Params | 7.086M | 22.944K | 105.600K | 420.096K | 1.676M | 6.694M |

*(Note: Sec. IV-C-1-e prose erroneously states FLOPs and Params "gradually decrease" with depth, whereas Table IV shows they increase from Block1 to Block5 while staying below a ViT Block.)*

**Table III (Remote Sensing Classification — UC Merced & WHU-RS19, %):**

| Model (Year) | UC Merced Acc | UC Merced mPA | WHU-RS19 Acc | WHU-RS19 mPA |
| :--- | :---: | :---: | :---: | :---: |
| ResNet50 (2016) | 85.23 | 79.86 | 79.60 | 76.34 |
| DenseNet161 (2017) | 93.10 | 87.27 | 83.67 | 80.03 |
| MobileNe (2019) | 95.00 | 89.42 | 90.82 | 87.35 |
| ViT (2020) | 87.89 | 83.63 | 73.96 | 69.89 |
| Swin (2021) | 90.95 | 87.95 | 81.63 | 78.49 |
| PVT (2021) | 91.19 | 88.62 | 78.57 | 75.19 |
| ConvNext (2022) | 83.57 | 79.59 | 81.63 | 78.55 |
| **ours (DSViT, 2023)** | **96.19** *(96.16 in Abstract)* | **93.44** | **93.88** | **90.63** |

**Tables V, VI, VII, VIII (Remote Sensing Segmentation — Potsdam $512\times 512$ & LoveDA $512\times 512$, %):**

| Dataset | Method | Acc | F1 | Kappa | mIoU |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Potsdam** (Table VI) | DeeplabV3+ (2017) | 90.9 | 92.1 | - | - |
| | DC-Swin (2021) | 92.0 | 93.25 | - | **87.56** |
| | FT-UNetFormer (2021) | 92.0 | 93.3 | - | 87.5 |
| | TCHNN (2022) | 91.50 | 92.86 | - | - |
| | MCAFNet (2023) | 90.20 | 89.80 | - | 88.20 *(printed in Table VI; text compares F1)* |
| | BIBED-Seg (2023) | 90.80 | - | 89.80 | 76.00 |
| | **ours (DSViT, Table V/VI)** | **92.14** | **93.86** | 87.92 | 87.32 |
| **LoveDA** (Table VIII) | DeeplabV3+ (2017) | - | - | - | 45.14 |
| | HRNetw32 (2021) | - | - | - | 51.92 |
| | FT-UNetFormer (2021) | - | - | - | 51.95 |
| | DC-Swin (2021) | - | - | - | 50.6 |
| | UperNet (2022) | - | - | - | 52.44 |
| | RSSFormer (2023) | - | - | - | 52.43 |
| | **ours (DSViT, Table VII/VIII)** | **73.32** | **68.44** | **59.17** | **52.84** |

*(Table VI lists MCAFNet mIoU `88.20` while bolding DC-Swin `87.56`; Table VII LoveDA per-class mIoU shows Forest is lowest at `17.41%` vs. Water `80.12%`.)*

### (f) Suitability & Failure Risks for EAFM (`Prithvi-EO-2.0-300M` & EuroSAT vs. `SATA Exp 1B`)
- **Not applicable as an Early Exit baseline:** DSViT is a **custom CNN-Transformer hybrid backbone trained from scratch for 400 epochs**, not an early-exit mechanism for pretrained ViTs.
- **Incompatibility with `Prithvi-EO-2.0-300M`:** Adopting `DSA_Block` would require replacing Prithvi's 24-layer MAE-pretrained ViT-L architecture entirely, forfeiting foundation-model pretraining (multi-temporal HLS spectral representation).
- **Transferable architectural note only:** Downsampling spatial feature maps via pooling inside attention (`s` factor) and upsampling attention maps to gate convolutional local features (`out_m ⊗ out_c`) resembles spatial-reduction attention (PVT/SegFormer) rather than early exit, and offers no advantage over `SATA Exp 1B` (`444.83 GFLOPs`, `8.74–9.00 ms`, `0.6681 IoU`) on either segmentation or EuroSAT.

---

## 3. LGViT: Dynamic Early Exiting for Accelerating Vision Transformer

### (a) Citation Metadata
- **Exact Title:** `LGViT: Dynamic Early Exiting for Accelerating Vision Transformer`
- **Authors:** Guanyu Xu\*, Jiawei Hao\*, Li Shen, Han Hu†, Yong Luo, Hui Lin, and Jialie Shen (\*equal contribution, †corresponding author; Beijing Institute of Technology, JD Explore Academy, Wuhan University, China Academic of Electronics and Information Technology, City, University of London)
- **Venue / Year / arXiv ID:** *Proceedings of the 31st ACM International Conference on Multimedia (MM ’23)*, October 29–November 3, 2023, Ottawa, ON, Canada, ACM, 12 pages; DOI: `10.1145/3581783.3611762`; `arXiv:2308.00255v1 [cs.CV]`, 1 Aug 2023.

### (b) Exit Granularity, Criterion & Heterogeneous Exit Head Architecture
- **Exit Granularity:** **Sample-level dynamic early exiting** across $M$ intermediate exits placed uniformly by MACs along an $L$-layer ViT backbone (e.g., layers `{4, 6, 8, 10}` on 12-layer ViT-B/16 in Table 7).
- **Empirical Motivation (Sec. 3.1 & Appendix A.2):**
  - *Observation 1:* Shallow ViT layers fail with vanilla MLP exits (5th-layer classifier drops by `21.8%` on CIFAR-100 for ViT-B/16) due to lacking local feature representation; CKA analysis (Fig. 5) shows adding convolution (`Conv EE`) recovers ResNet-like local representations.
  - *Observation 2:* Deep internal MLP classifiers lose target semantic focus compared to the final layer (10th-layer drops by `4.0%`); adding self-attention (`Attention EE`, Fig. 6) recovers semantic part attention (bird eye/beak).
- **Heterogeneous Exit Heads (Sec. 3.3, Fig. 3, Eqs. 1–4):**
  1. **Local Perception Head (LPH)** at lower-half exits ($m \le L/2$):
     $$\mathrm{PDConv}(\mathbf{X}, m) = \begin{cases} \mathrm{DWConv}_{k\times k}(\mathbf{X}), & f(m) > 0 \\ \mathbf{X}, & f(m) = 0 \end{cases}$$
     $$\mathcal{G}(\mathbf{X}_{en}, m) = \mathrm{PDConv}\big(\mathrm{Conv}_{1\times 1}(\mathbf{X}_{en}), m\big), \qquad \mathrm{LPH}(\mathbf{X}_{en}, m) = \mathrm{Pool}\big(\mathrm{Conv}_{1\times 1}(\mathcal{G}(\mathbf{X}_{en}, m))\big) + \mathbf{X}_{CLS}$$
     where $k = f(m)$ is a decreasing linear mapping (smaller kernel sizes at deeper exits), GELU + BN follow each conv, and $\mathbf{X}_{CLS}$ is added after pooling (for Swin without `[CLS]`, replaced by encoder output).
  2. **Global Aggregation Head (GAH)** at upper-half exits ($L/2 < m \le L$):
     Applies parameter-free **Position-Wise Feature Convergence (PFC)** via stride-$s$ average pooling ($s = g(m)$ increasing linearly with $m$, $\min s = 2$, reducing $N$ patches to $N/s^2$), followed by MHSA, Pool, and $+\mathbf{X}_{CLS}$:
     $$\mathrm{PFC}(\mathbf{X}_{en}, m) = \mathrm{Pool}_{g(m)}(\mathbf{X}_{en}), \qquad \mathrm{GAH}(\mathbf{X}_{en}, m) = \mathrm{Pool}\big(\mathrm{MHSA}(\mathrm{PFC}(\mathbf{X}_{en}, m))\big) + \mathbf{X}_{CLS}$$
     $$\mathrm{MHSA}(\mathbf{X}) = \mathrm{softmax}\!\left(\frac{\mathbf{X}W_Q (\mathbf{X}W_K)^T}{\sqrt{d}}\right)\mathbf{X}W_V$$
- **Head Complexity & Parameter Overhead (Eqs. 5–8 & Table 1):**
  - Theoretical MACs for $N \times D$:
    $$\mathcal{O}(\mathrm{LPH}) = 2ND^2 + NDk^2 < ND^2k^2 = \mathcal{O}(\mathrm{Conv}_{k\times k})$$
    $$\mathcal{O}(\mathrm{GAH}) = \frac{4ND^2}{s^2} + \frac{2N^2D}{s^4} < 4ND^2 + 2N^2D = \mathcal{O}(\mathrm{MHSA})$$
  - **Parameter Overhead (Table 1):** ViT-B/16 `86M → 101M` (`+15M`, `+17.4%`); DeiT-B `86M → 102M` (`+16M`); Swin-B `87M → 97M` (`+10M`).
- **Exiting Criterion (Sec. 3.5, Eq. 16):**
  - Maximum predicted class probability at exit $m$:
    $$c_m(p^m) = \max_C p^m$$
  - If $c_m(p^m) > \tau$, forward propagation terminates immediately and outputs $p^m$; otherwise continues to the next exit / final classifier.

### (c) Training Objective & Hyperparameter Regime (Sec. 3.4 & Sec. 4.1)
- **Two-Stage Training Strategy:**
  - *Stage 1 (End-to-End Backbone):* Train backbone ViT + final classifier with cross-entropy loss using an alternating update strategy so internal exits do not degrade final classifier capacity.
  - *Stage 2 (Frozen Backbone Self-Distillation):* Freeze backbone and final classifier; train **only** exiting heads + internal classifiers with 3 distillation terms:
    1. **Heterogeneous distillation** (applied at $\mathcal{M} = \{1, M/2, M/2+1, M\}$, aligning last-layer feature $\mathbf{F}_L$ via DWConv+GELU+BN `Align` module):
       $$\mathcal{L}_{hete} = \frac{1}{4} \sum_{m \in \mathcal{M}} \mathcal{L}_{KL}\big(\mathbf{F}_m, \mathrm{Align}(\mathbf{F}_L)\big) \quad \text{(Eq. 9)}$$
    2. **Homogeneous distillation** (LPHs distill from last LPH $\mathbf{F}_{M/2}$ via MSE; GAHs distill via $D\times D$ dot-product matrices $\mathbf{F}_m^T \mathbf{F}_m$ to handle mismatched spatial sizes $N/g^2(m)$):
       $$\mathcal{L}_{homo}^{LPH} = \frac{1}{M/2 - 1} \sum_{m=1}^{M/2-1} \mathcal{L}_{MSE}(\mathbf{F}_m, \mathbf{F}_{M/2}), \qquad \mathcal{L}_{homo}^{GAH} = \frac{1}{M/2 - 1} \sum_{m=M/2+1}^{M-1} \mathcal{L}_{MSE}(\mathbf{F}_m^T \mathbf{F}_m, \mathbf{F}_M^T \mathbf{F}_M)$$
       $$\mathcal{L}_{homo} = \mathcal{L}_{homo}^{LPH} + \mathcal{L}_{homo}^{GAH} \quad \text{(Eqs. 10–12)}$$
    3. **Prediction distillation** (applied to last LPH $\hat{y}_{M/2}$ and last GAH $\hat{y}_M$ using final logits $\hat{y}_L$ and label $y$):
       $$\mathcal{L}_{pred} = \mathcal{L}_{KD}(\hat{y}_{M/2}, \hat{y}_L, y) + \mathcal{L}_{KD}(\hat{y}_M, \hat{y}_L, y), \qquad \mathcal{L}_{KD}(\hat{y}^s, \hat{y}^t, y) = (1-\gamma)\mathcal{L}_{CE}(\hat{y}^s, y) + \gamma\mathcal{L}_{KL}(\hat{y}^s/T, \hat{y}^t/T)$$
    - **Combined Loss (Eq. 15):** $\mathcal{L} = \alpha \mathcal{L}_{hete} + \beta \mathcal{L}_{homo} + \mathcal{L}_{pred}$.
- **Hyperparameters & Implementation:** HuggingFace `transformers`; backbone lr, optimizer, and dropout kept unchanged; fine-tuned **100 epochs** on **3 NVIDIA RTX 3090 GPUs** at **batch size 64**, no early stopping. *(Note: Sec. 4.1 refers to the Appendix for $\alpha, \beta, \gamma, T$, though the Appendix in the PDF does not print their numeric values.)*

### (d) Batch-Inference Behavior (`BS=1` vs. `BS>1` Ragged Exiting)
- **Theoretical Speed-up vs. Actual `BS=1` Wall-Clock Latency:**
  - Table 1 reports theoretical layer-ratio speed-up (Eq. 17): $\text{Speed-up} = \frac{\sum_{i=1}^L L \times m^i}{\sum_{i=1}^L i \times m^i}$, where $m^i$ samples exit at layer $i$.
  - Actual runtime is measured in Appendix A.3 (Table 5) **strictly at `batch size = 1` on an RTX 3090 GPU** (1 warmup + 50 runs over CIFAR-100 test set). At `BS=1`, ViT-B takes `6.49 (±0.11) ms` and LGViT takes `5.03 (±0.16) ms` (`1.29×` wall-clock speedup vs. `1.87×` theoretical layer-ratio speedup and `42.3%` MAC reduction). Notably, PCEE (`6.70 ms`) is actually *slower* than the full ViT-B (`6.49 ms`) due to exit/patience overhead!
  - **`BS>1` Behavior:** Not benchmarked. Because each sample tests $\max_C p^m > \tau$ independently, a `BS>1` batch produces ragged exit depths; without dynamic batch compaction/splitting (which introduces tensor gather/scatter overhead and shrinks GEMM batch sizes in deep blocks), a standard batched pass cannot exit until the hardest sample in the batch finishes.

### (e) Exact Quantitative Tables

**Table 1 (CIFAR-100, Food-101, ImageNet-1K across ViT-B/16, DeiT-B, Swin-B):**

| Backbone | Method | #Params | CIFAR-100 Acc / MACs / Speed-up | Food-101 Acc / MACs / Speed-up | ImageNet-1K Acc / MACs / Speed-up |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ViT** | ViT-B/16 | 86M | 90.8% / 16.93G / 1.00× | 89.6% / 16.93G / 1.00× | 81.8% / 16.93G / 1.00× |
| | SDN | 94M | 86.5% / 10.16G / 1.64× | 88.5% / 8.67G / 1.95× | 79.5% / 10.95G / 1.55× |
| | PABEE | 94M | 85.1% / 11.48G / 1.52× | 86.7% / 10.93G / 1.81× | 78.6% / 12.41G / 1.36× |
| | BERxiT | 94M | 87.1% / 10.27G / 1.65× | 88.3% / 8.56G / 1.98× | 79.9% / 11.75G / 1.44× |
| | ViT-EE | 94M | 87.5% / 11.65G / 1.65× | 88.2% / 10.42G / 1.91× | 79.6% / 13.66G / 1.38× |
| | PCEE | 94M | 86.1% / 10.90G / 1.55× | 88.1% / 9.50G / 1.81× | 80.0% / 12.36G / 1.37× |
| | **Ours (LGViT)** | **101M** | **88.5% / 9.76G / 1.87×** | **88.6% / 7.63G / 2.36×** | **80.3% / 10.65G / 1.70×** |
| **DeiT** | DeiT-B | 86M | 91.3% / 16.93G / 1.00× | 90.3% / 16.93G / 1.00× | 83.4% / 16.93G / 1.00× |
| | **Ours (LGViT)** | **102M** | **88.9% / 9.54G / 1.91×** | **89.5% / 8.53G / 2.12×** | **81.7% / 10.90G / 1.67×** |
| **Swin** | Swin-B | 87M | 92.6% / 15.13G / 1.00× | 93.3% / 15.13G / 1.00× | 83.5% / 15.40G / 1.00× |
| | **Ours (LGViT)** | **97M** | **90.7% / 8.84G / 1.94×** | **91.9% / 7.05G / 2.50×** | **82.7% / 9.98G / 1.69×** |

*(Note: Fig. 1 / Sec. 1 also cites a higher-threshold ViT-B/16 CIFAR-100 point of `89.1%` / `1.72×` with `1.7%` drop; Sec. 4.2 prose contains minor typos writing "Tiny ImageNet" and "ViT-L/16" for Table 1's ImageNet-1K and ViT-B/16 rows.)*

**Tables 2, 3, 4, 5, 7 (Ablations & `BS=1` Execution Time on ViT-B/16, CIFAR-100):**
- **Component Ablation (Table 2):** Vanilla EE `87.3%` (`1.56×`) $\to$ +Two-Stage `88.2%` (`1.57×`) $\to$ +GAH+Two-Stage `88.3%` (`1.71×`) $\to$ +LPH+GAH+Two-Stage `88.5%` (`1.87×`).
- **Head Architecture w/ Two-Stage (Table 3):** MLP `91M`, `10.78G`, `88.2%`, `1.57×`; Conv `129M`, `13.86G`, `87.5%`, `1.72×`; Attention `105M`, `12.76G`, `88.0%`, `1.58×`; **Ours** `101M`, `9.76G`, `88.5%`, `1.87×`.
- **Training Scheme w/ LPH+GAH (Table 4):** Normal `86.9%` (`1.82×`), Weighted `87.4%` (`1.80×`), Distillation `86.9%` (`1.83×`), Alternating `87.9%` (`1.84×`), **Ours** `88.5%` (`1.87×`).
- **Actual `BS=1` RTX 3090 Latency (Table 5):** ViT-B `6.49 (±0.11) ms` (`16.93G`, `90.8%`), ViT-EE `5.35 (±0.14) ms` (`11.65G`, `87.5%`), SDN `5.65 (±0.23) ms`, BERxiT `5.75 (±0.13) ms`, PABEE `5.86 (±0.09) ms`, PCEE `6.70 (±0.24) ms`, **Ours** **`5.03 (±0.16) ms`** (`9.76G`, `88.5%`).
- **Exit Positions (Table 7):** Shallow `{2,3,4,5}` `85.3%` (`1.76×`), Middle `{6,7,8,9}` `87.5%` (`1.74×`), Deep `{8,9,10,11}` `87.9%` (`1.46×`), Uniform `{4,6,8,10}` `88.4%` (`1.81×`).

### (f) Suitability & Failure Risks for EAFM (`Prithvi-EO-2.0-300M` & EuroSAT vs. `SATA Exp 1B`)
- **Dense EO Segmentation (`Prithvi-EO-2.0-300M`, $32\times 32$ tokens) — Mismatch & Overhead Risks:**
  1. **Sample-level exiting is too coarse:** A $32\times 32$ tile often mixes large homogeneous background (unburned forest/water) with small localized burn scars. Sample-level gating ($\max_C p^m > \tau$) either forces the whole tile through 24 layers (no speedup) or exits early and misses small burn-scar boundaries.
  2. **Exit head cost at $D=1024$:** LGViT already adds `15M` params (`+17.4%`) on ViT-B ($D=768$) and only converts `42.3%` MAC savings into `22.5%` `BS=1` latency savings (`6.49 → 5.03 ms`). At $D=1024$ (`300M` ViT-L), multiple LPH/GAH heads + dense upsampling decoders would introduce heavy overhead.
  3. **Actionable architectural lesson:** LGViT's **CKA finding** (shallow ViT blocks lack local inductive bias, deep exits benefit from pooled attention) and **Stage-2 frozen-backbone self-distillation** directly inform *intermediate feature tapping* (e.g., if enhancing `PrithviUNetDecoder`'s Block 6/12/18/24 taps or building stronger frozen-backbone probes than linear probes).
- **EuroSAT Classification vs. `SATA Exp 1B`:**
  - **Strong direct fit:** EuroSAT is 10-class scene classification where LGViT's Stage-2 frozen-backbone training can attach LPH (e.g. Block 6/12) + GAH (Block 18) directly onto Prithvi without altering backbone weights, allowing easy homogeneous classes (SeaLake, Forest) to exit early.
  - **Trade-off vs. SATA Exp 1B:** SATA Exp 1B achieves deterministic `BS=4` speedup (`444.83 GFLOPs`, `8.74–9.00 ms`) via fixed 4:1 persistent merging without extra head parameters, whereas LGViT only guarantees wall-clock speedups at `BS=1` (and loses efficiency under `BS=4` ragged exiting without dynamic batch splitting).

---

## 4. Single-Layer Vision Transformers for More Accurate Early Exits with Less Overhead

### (a) Citation Metadata
- **Exact Title:** `Single-Layer Vision Transformers for More Accurate Early Exits with Less Overhead`
- **Authors:** Arian Bakhtiarnia\*, Qi Zhang, Alexandros Iosifidis (DIGIT, Department of Electrical and Computer Engineering, Aarhus University, Denmark)
- **Venue / Year / arXiv ID:** Preprint submitted to *Neural Networks*, June 30, 2022; `arXiv:2105.09121v3 [cs.LG]`, 29 Jun 2022 (Code: `https://gitlab.au.dk/maleci/sl_vit`).

### (b) Exit Granularity, Criterion & Exit Head Architecture (`SL-ViT`)
- **Exit Granularity:** **Sample-level multi-exit branches** designed for anytime prediction (interruptible at random deadlines) and confidence-based early exiting, specifically attached to **CNN backbones** (`ResNet152`, `DenseNet201`, `InceptionV3`, `AudioCSRNet`).
- **Exit Head Architecture (`SL-ViT`, Sec. 3.1, Fig. 6) vs. CNN Exit Baseline (Fig. 5):**
  - *CNN Exit Baseline:* `3×3 Conv -> 2×2 MaxPool` (`4×4` for crowd counting) `-> Flatten -> MLP[Dense(256) -> Dropout(0.5) -> Dense(256) -> Dropout(0.5) -> Dense]`.
  - *SL-ViT Branch:* Splits intermediate CNN feature map into patches (grid size $5\times 5$, $7\times 7$, or $16\times 9$ dividing spatial dims to avoid padding), linearly projects to small dim $d \in \{32, 36\}$, passes through a **single ($L=1$) Transformer encoder layer** with $h \in \{8, 12, 24\}$ heads (Eq. 2: $Z = \mathrm{softmax}(\frac{QK^T}{\sqrt{d_k}})V$), **without a `[CLS]` token**, and feeds the **entire encoder output sequence** into the exact same 2-hidden-layer `256-256` MLP head. (In Table 7 ResNet152 Branch 2 on GTZAN, removing the second residual connection further improved accuracy.)
  - *Audiovisual Fusion (`AV1`, Sec. 3.2):* Appends audio VGGish feature tokens alongside visual patches inside the single-layer Transformer so modalities interact via attention without intrusive element-wise FiLM gating (`v_{l+1} = F_l(\gamma_l \odot D_l(v_l) + \beta_l)`, Eq. 3).
- **Exit Head Overhead (Tables 4–8, 11):**
  - Grid-searched $(d, h)$ so SL-ViT parameters never exceed the CNN exit baseline: `0.56M–0.84M` params per branch on classification (`vs. 0.61M–0.86M` CNN) and `2.35M–2.36M` on DISCO (`vs. 2.50M–2.52M` CNN), with strictly lower total FLOPs in all 27 scenarios.
- **Exit Criterion (Sec. 5.2):** Standard confidence thresholding or anytime interruption (using the latest completed branch output under a strict time/FLOP budget); no threshold equation is defined.

### (c) Training Objective & Hyperparameter Regime (Sec. 2.1, 3.3, 4.2–4.4)
- **Classifier-Wise Frozen-Backbone Training:** Backbone parameters $\theta$ are **completely frozen**; each exit branch $\{c_b\}, b \in B$ is trained independently from scratch (plug-and-play, zero loss-balancing weights, zero backbone degradation).
- **Hyperparameters (Sec. 4.3):** He initialization, Adam ($\mathrm{lr} = 10^{-4}$, plateau factor $0.6$ patience 2, early stopping patience 5); Categorical Cross-Entropy for classification (BS=64 on CIFAR-10/100 and Speech Commands, BS=32 on GTZAN) and MAE loss for DISCO crowd counting (BS=4); `4 × Nvidia 2080Ti GPUs`, 5 repeats per scenario.
- **Copycat Fine-Tuning (`CC-SL-ViT`, Sec. 3.3 & 4.4):** Pseudo-labels Tiny ImageNet ($32\times 32$) with a CIFAR-10-trained InceptionV3 and mixes 2:1 (fake:real) to fine-tune SL-ViT branches. Improves CIFAR-10 across all 6 setups (Table 9), but fails to improve CIFAR-100 across 10:1, 2:1, and 1:1 ratios.
- **Note on DISCO Crowd Counting Conversion (Sec. 4.2):** AudioCSRNet is converted from dense density-map prediction to scalar count regression via a sum-initialized dense layer before branch training (`13.63` MAE vs `14.27` original).

### (d) Batch-Inference Behavior (`BS=1` vs. `BS>1`)
- **Per-branch & `BS=1` Anytime Simulation Only:** Tables 4–8 report cumulative **Total FLOPs** up to each branch and theoretical **Acceleration** ($\text{Backbone FLOPs} / \text{Branch-Prefix FLOPs}$). Table 13 simulates anytime prediction by assigning a random FLOP budget **per image** (`BS=1`). **No wall-clock GPU/CPU ms latency or `BS>1` ragged-batching experiments are reported.**

### (e) Exact Quantitative Tables

**Table 1 (Full Backbone Baselines):** ResNet152 (`95.36%` C10, `82.25%` C100, `95.85%` SC, `91.29%` GTZAN); DenseNet201 (`96.48%`, `82.53%`, `96.36%`, `92.09%`); InceptionV3 (`96.56%`, `83.80%`, `94.93%`, `87.79%`); AudioCSRNet (`13.63` DISCO MAE).

**Tables 4–8 (Selected Cross-Benchmark Results: CNN Early Exit vs. SL-ViT):**

| Dataset | Backbone (Branch) | CNN Acc / MAE | SL-ViT Acc / MAE | Branch Params (CNN / SL-ViT) | Total FLOPs (CNN / SL-ViT) | SL-ViT Accel. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CIFAR-10** (Tbl 4) | ResNet152 (B1 / B2) | 66.74% / 79.31% | **70.79%** / **81.18%** | 0.78M / **0.59M** ; 0.83M / **0.79M** | 1.66B / **1.64B** ; 5.33B / **5.26B** | 13.77× / 4.29× |
| | DenseNet201 (B1 / B2) | 71.27% / 80.64% | **76.38%** / **83.53%** | 0.78M / **0.59M** ; 0.80M / **0.66M** | 2.55B / **2.53B** ; 4.21B / **4.17B** | 3.39× / 2.06× |
| | InceptionV3 (B1 / B2) | 77.27% / 79.55% | **79.99%** / **81.72%** | 0.61M / **0.56M** ; 0.61M / **0.56M** | 2.17B / **2.14B** ; 2.53B / **2.49B** | 2.65× / 2.28× |
| **CIFAR-100** (Tbl 5) | ResNet152 (B1 / B2) | 34.93% / 47.39% | **38.59%** / **53.93%** | 0.80M / **0.61M** ; 0.86M / **0.81M** | 1.66B / **1.64B** ; 5.33B / **5.26B** | 13.77× / 4.29× |
| | DenseNet201 (B1 / B2) | 33.91% / 47.22% | **42.50%** / **50.76%** | 0.80M / **0.61M** ; 0.82M / **0.68M** | 2.55B / **2.53B** ; 4.21B / **4.17B** | 3.39× / 2.06× |
| | InceptionV3 (B1 / B2) | 43.18% / 44.87% | **46.86%** / **49.07%** | 0.63M / 0.63M ; 0.63M / 0.63M | 2.17B / **2.14B** ; 2.53B / **2.50B** | 2.66× / 2.28× |
| **Speech Cmd** (Tbl 6) | ResNet152 (B1 / B2) | 75.80% / **89.78%** | **84.05%** / 89.63% | 0.78M / **0.59M** ; 0.84M / 0.84M | 1.66B / **1.64B** ; 5.33B / **5.26B** | 13.77× / 4.29× |
| | DenseNet201 (B1 / B2) | 72.78% / 86.56% | **87.94%** / **90.93%** | 0.78M / **0.59M** ; 0.80M / **0.66M** | 2.55B / **2.53B** ; 4.21B / **4.17B** | 3.39× / 2.06× |
| **GTZAN** (Tbl 7) | DenseNet201 (B1 / B2) | 70.65% / 81.72% | **76.38%** / **84.00%** | 0.78M / **0.59M** ; 0.80M / **0.66M** | 2.55B / **2.53B** ; 4.21B / **4.17B** | 3.39× / 2.06× |
| **DISCO MAE** (Tbl 8) | AudioCSRNet (V1 / AV1 / AV2) | 16.99 / 17.00 / 17.90 | **15.04** / **14.58** / **17.03** | 2.50M / **2.35M** (V1,AV2); 2.52M / **2.36M** (AV1) | 329.77B / **328.72B**; 331.37B / **330.31B**; 374.86B / **373.81B** | 1.49× / 1.48× / 1.31× |

*(Note: On DISCO, AV2 is marked an "impractical" branch because its MAE is worse than earlier V1/AV1.)*

- **Copycat & KD (Tables 9–10, CIFAR-10):** `CC-SL-ViT` boosts SL-ViT across all 6 setups (e.g., ResNet152 B2 `81.18% → 83.41%`, DenseNet201 B2 `83.53% → 84.89%`). `SL-ViT` also beats CNN+KD in all 6 setups (e.g., DenseNet201 B1 `76.38%` vs. `73.93%`).
- **Anytime Prediction (Table 13, DenseNet201 CIFAR-10):** `SL-ViT` achieves `85.65 ± 0.21%` at `5.09B` avg FLOPs vs. CNN branches `82.79 ± 0.17%` at `5.11B` avg FLOPs.
- **Ablations (Table 11, ResNet152 B1 CIFAR-10):** 1 head `67.92%` $\to$ 12 heads `70.79%` (`0.59M`); CNN `15×15` kernel reaches `69.90%` (`2.02B` FLOPs) while CNN dilation 2/3 drops to `66.61%` / `65.43%`.

### (f) Suitability & Failure Risks for EAFM (`Prithvi-EO-2.0-300M` & EuroSAT vs. `SATA Exp 1B`)
- **Explicit Author Caveat on ViT Backbones (Sec. 2.2, p. 4):** The authors explicitly note that *"ViT backbones have a global receptive field in every layer, this means that ViT-EE is not necessarily ideal for early exits at all layers, as it adds too much overhead without providing improvements in terms of receptive field."* Unlike CNNs, `Prithvi-EO-2.0-300M` already has global self-attention in Block 1; adding a compressed `d=32` `SL-ViT` head does not supply missing global context, and `LGViT` (Paper 3) confirms shallow ViT exits need *local conv* capacity (`LPH`), not another compressed ViT layer.
- **Dense EO Segmentation Failure Risk:** SL-ViT compresses all patches to $d=32$ and feeds the flattened sequence into a `256-256` MLP for scalar classification/regression (converting even AudioCSRNet's density map into scalar regression). It cannot output $32 \times 32$ segmentation masks without an added spatial decoder.
- **Useful Lessons for EuroSAT & Multi-Modal EO:**
  1. **Why naive linear probes fail on frozen backbones:** SL-ViT's frozen-backbone (`classifier-wise`) paradigm shows that preserving **all spatial tokens** (rather than `[CLS]` alone) with a nonlinear multi-token head yields strong early-exit accuracy without touching backbone weights—relevant if building plug-and-play EuroSAT exits on Prithvi (or fusing auxiliary SAR/elevation tokens via `AV1`-style attention).
  2. **Versus SATA Exp 1B / 12L Distilled:** Compared to `SATA Exp 1B` (`444.83 GFLOPs`, `8.74–9.00 ms` BS=4, `0.6681 IoU`) and `12L Distilled` (`369.23 GFLOPs`, `6.04–6.11 ms`, `0.6475 IoU`), SL-ViT offers no `BS>1` batched speedup guarantee (no GPU latency reported; sample-level ragged exiting at `BS>1`) and no dense segmentation mechanism.

---

## Synthesis: Implications for EAFM (`Prithvi-EO-2.0-300M` Segmentation & EuroSAT)

1. **Why Sample-Level ViT Early Exiting (`LGViT`, `SL-ViT`) Cannot Compete with `SATA Exp 1B` on $32\times 32$ Dense EO Segmentation:**
   - Sample-level gating ($\max_C p^m > \tau$) treats an entire $32\times 32$ tile uniformly—failing when localized burn scars coexist with easy background—and faces `BS=4` ragged-batching overhead (note `LGViT` only benchmarks wall-clock latency at `BS=1`, where even `42.3%` MAC reduction yields only `22.5%` wall-clock speedup `6.49 → 5.03 ms`, and `PCEE` actually becomes *slower*).
   - `DSViT` is not an early-exit model at all (static 5-stage CNN-ViT hybrid trained from scratch for 400 epochs).
2. **Why Token-Level ACT (`A-ViT`) Needs Unmerging/Preservation for Dense Segmentation:**
   - `A-ViT` discards halted patch tokens and aggregates only `[CLS]`, breaking $32\times 32$ spatial grids required by `PrithviFCNDecoder` / `PrithviUNetDecoder` and starving active boundary tokens of surrounding context—whereas `SATA Exp 1B` preserves all 1024 spatial positions via 4:1 merging + `scatter_add_` unmerging (`0.6681 IoU`, `8.74–9.00 ms` at `BS=4`).
3. **Where These Papers DO Inform EAFM:**
   - **EuroSAT Classification:** `LGViT` (Stage-2 frozen-backbone `LPH` + `GAH` self-distillation) and `A-ViT` (token-level ACT on `[CLS]`) are directly testable on EuroSAT 10-class classification, provided `BS=1` vs. `BS>1` ragged execution is explicitly benchmarked against `SATA Exp 1B` and `12L Distilled`.
   - **Better Intermediate Taps on Frozen Prithvi:** `LGViT`'s CKA analysis (shallow ViT exits need local convs `LPH`, deep exits need pooled attention `GAH`) and `SL-ViT`'s finding against `[CLS]`-only compression on shallow exits explain why naive linear early-exit probes underperform and suggest how multi-scale taps (e.g., Blocks 6/12/18/24 in `PrithviUNetDecoder`) should be designed if adapted for early/auxiliary supervision.
