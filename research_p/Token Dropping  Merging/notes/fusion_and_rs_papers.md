# Literature Analysis: Token Fusion, Reorganization, Instance-Aware Merging & Remote Sensing Pruning

> **Scope & PDF Completeness Note:** All five source PDFs in `/home/s07akhan/EAFM/research_p/Token Dropping  Merging/` were inspected in full and confirmed to be **complete full-length papers** (not truncated summaries or abstracts):
> 1. **MCTF** — 16 pp. (main paper + Appendices A–C)
> 2. **MATP** — 20 pp. (*Remote Sensing* 2025 article)
> 3. **EViT** — 21 pp. (ICLR 2022 + Appendices A–B)
> 4. **MaskMerge** — 11 pp. (complete preprint)
> 5. **ToFu** — 10 pp. (WACV 2024 proceedings)

---

## Comparative Summary Matrix

| Paper | Mechanism | Primary Task / Backbone | Scoring / Selection Criterion | Aggregation Formula | Spatial / Boundary / Drift Strategy | Training Regime | Key Reported Trade-off |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MCTF** (2024) | Token **Fusion** (Bidirectional BSM) | ImageNet-1K cls (DeiT-T/S, T2T-ViT, LV-ViT) | Multi-criteria $W = (W^{\text{sim}})^{\tau_{\text{sim}}} (W^{\text{info}})^{\tau_{\text{info}}} (W^{\text{size}})^{\tau_{\text{size}}}$ + **one-step-ahead** $A^{l+1}$ | Attention- & size-weighted avg $\frac{\sum a_i s_i \mathbf{x}_i}{\sum a_{i'} s_{i'}}$ + $\log s$ prop. attn | Size penalty $1/(s_i s_j)$ prevents large collapsed clusters; foreground tokens preserved | **Both**: Training-free OR 30-ep fine-tune w/ token reduction consistency | DeiT-S ($r=16$): **$-43.6\%$ FLOPs**, **+0.3% Acc** (80.1%) fine-tuned; **$-0.59\%$** training-free |
| **MATP** (*Remote Sens.* 2025) | **Token Pruning** (Layer-skipping w/ feature retention) | **RS Semantic Seg** (Potsdam, LoveDA, FBP; ViT-B+SegViT, Swin-T+UPerNet) | Multi-faceted: **Entropy** $H(x_i)$ (aux head) + **Attention weight** $A_i$ + train-time gate $p_{\max}$ | No feature merging; pruned tokens **freeze & skip** later encoder layers, restored before decoder | Per-image adaptive $\mu + k\sigma$ thresholds; preserves edge/boundary tokens via high $A_i$ & non-converged $H(x_i)$ | **Fine-tuned / Trained** (40k iters; aux head w/ `grad_stop`) | ViT-B+SegViT: **$-67.7\%$ to $-69.0\%$ FLOPs**, **$-2.87\%$** (Potsdam), **$-2.92\%$** (LoveDA), **$-6.10\%$** (FBP) mIoU |
| **EViT** (ICLR 2022) | Hybrid **Keep + 1-Token Fusion** | ImageNet-1K cls (DeiT-S/B, LV-ViT-S) | Top-$k$ `[CLS]`-to-patch attention $\bar{\mathbf{a}} = \frac{1}{H}\sum_h \mathbf{a}^{(h)}$ (App. B: tokens-to-tokens mean) | Non-top-$k$ fused into **1 token**: $\mathbf{x}_{\text{fused}} = \sum_{i \in \mathcal{N}} a_i \mathbf{x}_i$ | None (background collapsed to 1 token; not directly grid-recoverable) | **Trained** (300 ep from scratch or 30–100 ep fine-tune w/ cosine warmup) | DeiT-S ($\kappa=0.7$): **$-35\%$ MACs**, **+50% throughput**, **$-0.3\%$** Top-1 (79.5%) |
| **MaskMerge** (2026) | 2-Stage **Local + Mask-Constrained Global Merging** | **Instance Seg** (PanNuke, iSAID aerial, Cityscapes; EoMT & Mask2Former w/ DINOv2 & MAE ViTs) | Local: window avg cosine $\mu_k > \tau$; Global (OLAM): cosine $S_{ij}$ masked by $o_i = o_j$ & $\min(c_i,c_j) \ge \tau_\ell$ | Local: $\frac{1}{n_k}\sum \mathbf{x}_i$; Global: size-weighted $\frac{w_i \mathbf{x}_i + w_j \mathbf{x}_j}{w_i + w_j}$ | **Coarse-mask constraint** eliminates cross-instance fusion ($2.9\times$ fewer on iSAID); sparse $O(N)$ unmerge | **Fine-tuned** (15 epochs w/ merging enabled) | iSAID (ViT-B): **36.2 mAP** vs ALGM 33.1 (**+3.1**), **182G** vs 198G FLOPs, **1.23$\times$** faster |
| **ToFu** (WACV 2024) | **Hybrid Pruning + Merging** (depth-switched) | ImageNet-1K cls (ViT-S/B/L) & Stable Diffusion v1.5 | ToMe BSM cosine similarity on ATTN keys (cls) or $\mathbf{X}$ (SD) | Early layers ($l < d$): **Prune** `src`; Deep layers ($l \ge d$): **MLERP** $\frac{\bar{x}}{\|\bar{x}\|} \max_k \|x_k\|$ | Avoids nonlinear interpolation drift in early layers ($l<6$); **MLERP** prevents norm shrinkage | **Training-free** (0 extra params; batch-compatible) | MAE ViT-B ($r=16$): **80.70%** vs ToMe 78.88% at 8.78G FLOPs; $r=20$: **+6.52%** over ToMe |

---

## 1. MCTF: Multi-criteria Token Fusion with One-step-ahead Attention

### Metadata
- **Full Title:** Multi-criteria Token Fusion with One-step-ahead Attention for Efficient Vision Transformers
- **Authors:** Sanghyeok Lee\*, Joonmyung Choi\*, Hyunwoo J. Kim† (Korea University)
- **Venue / Year / arXiv:** arXiv preprint `arXiv:2403.10030v3 [cs.CV]` (1 Apr 2024).

### Core Mechanism & Scoring Criteria
MCTF addresses the failure modes of single-criterion fusion: similarity-only merging (e.g., ToMe) over-merges informative foreground tokens, while informativeness-only merging merges dissimilar tokens into collapsed representations. It scores token pairs $(\mathbf{x}_i, \mathbf{x}_j)$ using a multiplicative **multi-criteria attraction function** (Eq. 2):
$$W(\mathbf{x}_i, \mathbf{x}_j) = \prod_{k=1}^{M} \left( W^k(\mathbf{x}_i, \mathbf{x}_j) \right)^{\tau_k}$$
where higher $W$ increases merge likelihood across three criteria:
1. **Similarity (Eq. 3):** $W^{\text{sim}}(\mathbf{x}_i, \mathbf{x}_j) = \frac{1}{2}\left(\frac{\mathbf{x}_i \cdot \mathbf{x}_j}{\|\mathbf{x}_i\|\|\mathbf{x}_j\|} + 1\right) \in [0, 1]$.
2. **Informativeness (Eq. 4):** Using column-wise mean attention received by token $j$, $a_j = \frac{1}{N}\sum_{i=1}^N A_{ij}$ where $A_{ij} = \text{softmax}(Q_i K_j^T / \sqrt{C})$, defines $W^{\text{info}}(\mathbf{x}_i, \mathbf{x}_j) = \frac{1}{a_i a_j}$. Uninformative tokens ($a_i, a_j \to 0$) receive large attraction and are preferentially merged.
3. **Size (Eq. 5):** $W^{\text{size}}(\mathbf{x}_i, \mathbf{x}_j) = \frac{1}{s_i s_j}$, where $s \in \mathbb{N}^N$ tracks constituent token counts (initialized to $1$). Suppresses huge merged tokens (at the last block of DeiT-S, average largest token size drops from $49.2$ without $W^{\text{size}}$ to $39.3$ with $W^{\text{size}}$).
   *(Note on temperature hyperparameters in Appendix A, p. 11: body text writes $[\tau^{\text{info}}, \tau^{\text{sim}}, \tau^{\text{size}}] = [1, 1/20, 1/40]$, whereas Table A highlights $\tau_{\text{sim}}=1$, $\tau_{\text{info}}=1/20$, $\tau_{\text{size}}=1/40$ at 80.1% Acc.)*

**One-Step-Ahead Attention (Sec. 3.3):** Rather than using previous-layer attention $A^l$ (which often diverges sharply from $A^{l+1}$), MCTF computes $a$ using the **next-layer** attention map $A^{l+1} \in \mathbb{R}^{N \times N}$ before merging $\mathbf{X}^l$. To avoid recomputing $QK^\top$ after fusion, it approximates $\hat{A}^{l+1} \in \mathbb{R}^{(N-r)\times(N-r)}$ directly by aggregating $A^{l+1}$ along keys via $\delta$ and along queries via simple sum (preserving row stochasticity $\sum_j \hat{A}^{l+1}_{ij} = 1$). This saves $0.4$ GFLOPs ($2.6\text{G}$ vs. $3.0\text{G}$) at identical $80.1\%$ DeiT-S accuracy (Table 4).

### Mathematical Formulation of Token Aggregation
- **Bidirectional Bipartite Soft Matching (Eqs. 6–14):** Splits $\mathbf{X}$ into $\mathbf{X}^\alpha, \mathbf{X}^\beta \in \mathbb{R}^{N'\times C}$ ($N'=\lfloor N/2 \rfloor$). First merges $\mathbf{X}^\alpha \to \mathbf{X}^\beta$ (top-$r$ best edges), then conducts reverse matching $\tilde{\mathbf{X}}^\beta \to \tilde{\mathbf{X}}^\alpha$ reusing pre-computed weights (avoiding $O(N'(N'-r))$ recomputation).
- **Attention- & Size-Weighted Pooling (Eq. 12):**
  $$\delta(\{\mathbf{x}_i\}_i) = \sum_i \frac{a_i s_i \mathbf{x}_i}{\sum_{i'} a_{i'} s_{i'}}$$
- **Proportional Attention (Appendix A):** $A = \text{softmax}\left(\frac{QK^\top}{\sqrt{C}} + \log \mathbf{s}\right)$, matching ToMe.

### Training vs. Training-Free & Quantitative Results
- **Training-free (Table 3 / Table D):** Zero extra parameters; safeguard keeps $\ge 10$ tokens. On DeiT-S without tuning, at $r=16$ ($2.60\text{G}$ vs. $4.61\text{G}$, $-43.6\%$ FLOPs): **79.21%** ($-0.59\%$) vs. ToMe $77.9\%$ ($-1.9\%$); at $r=20$ ($2.19\text{G}$, $-52.5\%$ FLOPs): **78.06%** vs. ToMe $74.2\%$ ($+3.86\%$, reported as $+3.8\%$ in Sec. 4.1). On DeiT-T ($r=20$): **68.52%** vs. ToMe $61.5\%$ ($+7.0\%$).
- **Fine-tuned with Token Reduction Consistency (Sec. 3.4, Eq. 15):** 30 epochs (plus 10 cooldown epochs), AdamW, no MixUp/CutMix. Loss:
  $$\mathcal{L} = \mathcal{L}_{\text{CE}}(f_\theta(x; r), y) + \mathcal{L}_{\text{CE}}(f_\theta(x; r'), y) + \lambda \mathcal{L}_{\text{MSE}}(\mathbf{x}^{\text{cls}}_r, \mathbf{x}^{\text{cls}}_{r'})$$
  with $r' \sim \text{uniform}(0, r)$, $\lambda \in \{1, 3\}$ (gated by confidence $> \beta = 0.4$). Enables a single model fine-tuned at $r=16$ to evaluate smoothly across $r \in [1, 20]$ (Table C).
  - **DeiT-T ($r=16$):** $0.7\text{G}$ FLOPs ($-44\%$, $0.71$ vs. $1.26\text{G}$), **72.7%** ($+0.5\%$, Table 1; Table C: $72.66\%$, $+0.46\%$).
  - **DeiT-S ($r=16$):** $2.6\text{G}$ FLOPs ($-44\%$, $2.60$ vs. $4.61\text{G}$), **80.1%** ($+0.3\%$, Table 1; Table C: $80.07\%$, $+0.27\%$).
  - **Other ViTs (Table 2):** T2T-ViT$_t$-14 ($r=13$): $4.2\text{G}$ vs. $6.1\text{G}$ ($-31.4\%$), $81.8\%$ vs. $81.7\%$; LV-ViT-S ($r=12$): $4.2\text{G}$ vs. $6.6\text{G}$ ($-36.0\%$), $83.4\%$ vs. $83.3\%$. *(Latency not reported; `fvcore` FLOPs only.)*

---

## 2. MATP: Multi-Faceted Adaptive Token Pruning for Efficient Remote Sensing Image Segmentation

### Metadata
- **Full Title:** Multi-Faceted Adaptive Token Pruning for Efficient Remote Sensing Image Segmentation
- **Authors:** Chuge Zhang, Jian Yao\* (Wuhan University)
- **Venue / Year:** *Remote Sensing* 2025, 17(14), 2508 (DOI: `10.3390/rs17142508`; no arXiv ID).

### Core Mechanism & Scoring Criteria
MATP performs **multi-faceted token pruning** tailored to **remote sensing (RS) semantic segmentation** (tested on plain ViT-B + SegViT and Swin-T + UPerNet). Rather than discarding pruned tokens permanently or merging features, pruned tokens **exit/skip subsequent encoder layers** and their representations are preserved for final spatial reconstruction before the decoder.

At the end of each stage (after layers **3, 6, and 8** for ViT-B), a token pruning block evaluates two inference criteria (plus a third train-time gate):
1. **Lightweight Auxiliary Head & Information Entropy (Eqs. 1–2):**
   $$\overrightarrow{\text{pred}} = \text{Softmax}(\text{Linear}(\text{LN}(\vec{x}))), \qquad H(x_i) = -\sum_{j=1}^m p_{i,j} \ln(p_{i,j})$$
   where $m$ is the number of classes. **Gradients from the auxiliary head are blocked (`Gradient stop`)** so noisy auxiliary predictions do not corrupt backbone features; the auxiliary head is trained with an attention-to-mask auxiliary loss. Low entropy indicates a well-learned, confident token safe to pause/prune.
2. **Inter-Token Attention Weight (Eq. 3):**
   $$\text{Attn} = \sum_{i=1}^n \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)$$
   Summed across queries to measure how strongly each token influences other tokens. High-attention tokens are information-rich anchors and are **retained**.
3. **Train-Time Retention Gate (Eq. 4):** $M_{G_i} = \mathbb{1}[p_{\max}^i > \phi]$ (default $\phi = 0.2$, Table 8; disabled at inference) stops poorly learned tokens from being pruned prematurely early in training.

### Adaptive Thresholding & Spatial / Boundary Preservation
Instead of fixed pruning counts/thresholds, MATP computes **per-image adaptive thresholds** from the mean ($\mu$) and standard deviation ($\sigma$) of each image's token scores (Eqs. 5–10):
- **Entropy pruning mask:** $M_{H_i} = \mathbb{1}[H(x_i) < \mu_H + k_H \sigma_H]$ (default $k_H = 1.2$).
- **Attention pruning mask:** $M_{A_i} = \mathbb{1}[A_i < \mu_{\text{attn}} + k_{\text{attn}} \sigma_{\text{attn}}]$ (default $k_{\text{attn}} = 2.0$).
- **Final pruning mask (Eq. 9):** $\overrightarrow{\text{mask}}_f = \overrightarrow{\text{mask}}_H \times \overrightarrow{\text{mask}}_A \times \overrightarrow{\text{mask}}_G$. A token is pruned iff it is *both* well-learned (low entropy) *and* weakly connected (low attention weight).
- **Spatial Reconstruction (Eq. 11):** Pruned token states $x_i^p$ from the pruning layer are propagated directly to the encoder output and interleaved with kept tokens $x_i^l$ to reconstruct the complete spatial feature map $\vec{fp}^l$ for the segmentation decoder.
- **Swin Window Adaptation (Sec. 3.4):** Keeps rectangular feature map shapes between stages via zero-filled masks and applies a uniform pruning ratio across all windows based on overall learning progression so windows remain equal-sized for parallel batch execution.
- **Boundary behavior (Sec. 4.4, Fig. 7):** Retaining high-entropy / high-attention tokens preserves small RS structures along edges (building edges on Potsdam, narrow roads between agricultural plots on LoveDA, bank boundaries between pond/lake/river on FBP).

### Training Setup & Quantitative Results
- **Training:** 40k iterations, $512\times 512$ crops (patch size 16), AdamW ($2\times 10^{-4}$, wd 0.01), BS=4 train / BS=1 val & test on RTX 2070 (PyTorch 2.3.1).
- **Datasets:** ISPRS Potsdam (6 classes, $0.05\text{m}$ GSD), LoveDA (7 land-cover classes per Sec. 4.1; $0.3\text{m}$ GSD), Five-Billion-Pixels / FBP (24 classes, $4\text{m}$ GSD).
- **ViT-B + SegViT (Table 2):**
  - **Potsdam:** Baseline $79.20\%$ mIoU ($108.27\text{G}$) $\to$ **MATP $76.33\%$ ($-2.87\%$)** at **$33.97\text{G}$ ($-68.6\%$)** vs. ALGM $74.88\%$ ($30.49\text{G}$), DToP $74.43\%$ ($33.51\text{G}$), ToMe $62.55\%$ ($-16.65\%$, $62.40\text{G}$).
  - **LoveDA:** Baseline $52.75\%$ ($108.28\text{G}$) $\to$ **MATP $49.83\%$ ($-2.92\%$)** at **$33.57\text{G}$ ($-69.0\%$)** vs. DToP $49.37\%$ ($33.43\text{G}$), ALGM $49.20\%$ ($34.23\text{G}$), ToMe $41.25\%$ ($-11.5\%$, $62.42\text{G}$).
  - **FBP (24 classes):** Baseline $60.74\%$ ($108.44\text{G}$) $\to$ **MATP $54.64\%$ ($-6.10\%$)** at **$35.05\text{G}$ ($-67.7\%$)** vs. ALGM $52.56\%$ ($30.77\text{G}$), DToP $51.99\%$ ($41.28\text{G}$), ToMe $37.49\%$ ($-23.25\%$, $62.58\text{G}$).
- **Swin-T + UPerNet (Table 3):** Encoder FLOPs cut from $25.61$–$25.62\text{G}$ to $16.96$–$17.76\text{G}$ (decoder stays $210.36$–$210.51\text{G}$): Potsdam $77.89\%$ vs. $80.03\%$ (SparseViT $76.99\%$, ELViT $67.08\%$); LoveDA $49.31\%$ vs. $52.36\%$; FBP $52.05\%$ vs. $60.48\%$.
- **Reported Limitations:** Sensitive to input pixel noise (1000 noisy pixels drops Potsdam mIoU from $76.33\%$ to $74.66\%$, Table 5) and suffers larger drops when class count is high ($24$-class FBP $-6.10\%$ vs. $6$-class Potsdam $-2.87\%$). Wall-clock latency/FPS is **not reported**.

---

## 3. EViT: Expediting Vision Transformers via Token Reorganizations

### Metadata
- **Full Title:** Not All Patches are What You Need: Expediting Vision Transformers via Token Reorganizations
- **Authors:** Youwei Liang, Chongjian Ge, Zhan Tong, Yibing Song, Jue Wang, Pengtao Xie (UC San Diego, HKU, Tencent AI Lab)
- **Venue / Year / arXiv:** **ICLR 2022**; `arXiv:2202.07800v2 [cs.CV]` (13 Apr 2022).

### Core Mechanism & Mathematical Formulation
EViT is a **hybrid keep + single-token fusion** method inserted **between MHSA and FFN** (at layers $[4, 7, 10]$ in 12L DeiT-S/B and $[5, 9, 13]$ in 16L LV-ViT-S) with zero extra parameters:
1. **Attentive Token Identification (Sec. 3.2, Eq. 2):** Uses `[CLS]`-to-token attention averaged over all $H$ heads:
   $$\mathbf{x}_{\text{class}} = \text{Softmax}\left(\frac{\mathbf{q}_{\text{class}} \cdot \mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V} = \mathbf{a} \cdot \mathbf{V}, \qquad \bar{\mathbf{a}} = \frac{1}{H}\sum_{h=1}^H \mathbf{a}^{(h)}$$
   Keeps top-$k$ attentive tokens ($\kappa = k/n$). *(Appendix B, Eqs. 3–4, Table 10 also tests CLS-free tokens-to-tokens voting $\mathbf{a} = \frac{1}{n}\sum_{i=1}^n \mathbf{A}_{i,:}$, achieving $79.4\%$ vs. $79.5\%$ at $\kappa=0.7$ with slightly lower throughput: $4290$ vs. $4385$ img/s.)*
2. **Inattentive Token Fusion (Sec. 3.3, Algorithm 1):** Instead of dropping non-top-$k$ tokens $\mathcal{N}$, fuses them into **one** token via attention-weighted combination:
   $$\mathbf{x}_{\text{fused}} = \sum_{i \in \mathcal{N}} a_i \mathbf{x}_i$$
   implemented as `non_topk_attn @ inattentive_tokens`, then concatenates `[cls_token, attentive_tokens, fused_token]` before FFN. This preserves gradient flow through inattentive tokens during training and improves stability over pure removal (Table 2, Table 9).

### Spatial Strategy & Training Setup
- **Spatial / Dense Prediction Limitation:** Designed strictly for `[CLS]` classification; collapsing all background tokens into 1 summary token destroys dense spatial layout without an unmerging/skip mechanism. Table 13 further proves that placing reorganization before layer 3 (e.g., layers $[1, 5, 9]$ or $[2, 6, 10]$) sharply degrades accuracy ($-3.16\%$ / $-0.78\%$) because early attention maps are unreliable.
- **Training vs. Training-Free:** Requires **training from scratch (300 epochs)** or **fine-tuning (30–100 epochs)** with cosine keep-rate warmup from $1.0 \to \kappa$. Direct training-free removal on pretrained DeiT-S drops accuracy from $79.8\%$ to $78.5\%$ ($\kappa=0.7$) and $73.8\%$ ($\kappa=0.5$) (Table 1).
- **Reported Trade-offs (A100 BS=128 throughput, `torchprofile` MACs):**
  - **DeiT-S ($\kappa=0.7$, Table 2):** $79.5\%$ Top-1 ($-0.3\%$ vs. $79.8\%$), $3.0\text{G}$ MACs ($-35\%$ vs. $4.6\text{G}$), **$4385$ img/s ($+50\%$)** vs. $2923$. At $\kappa=0.5$: $78.5\%$ ($-1.3\%$), $2.3\text{G}$ ($-50\%$), **$5408$ img/s ($+85\%$)**.
  - **DeiT-B ($\kappa=0.7$, Table 8):** $81.3\%$ ($-0.5\%$ vs. $81.8\%$), $11.5\text{G}$ MACs ($-35\%$ vs. $17.6\text{G}$), **$2053$ img/s ($+59\%$)**. With oracle DeiT-B initialization (Table 6): $82.1\%$ ($+0.3\%$).
  - **LV-ViT-S ($\kappa=0.7$, Table 3):** $83.0\%$ ($-0.3\%$ vs. $83.3\%$), $4.7\text{G}$ ($-29\%$), $2954$ img/s ($+40\%$).

---

## 4. MaskMerge: Structure-aware Token Merging for Efficient Instance Segmentation

### Metadata
- **Full Title:** MaskMerge: Structure-aware Token Merging for Efficient Instance Segmentation
- **Authors:** Bavesh Balaji, Letian Jiang, Alexander Wong, David Clausi, Sirisha Rambhatla (University of Waterloo)
- **Venue / Year / arXiv:** arXiv preprint `arXiv:2610.22921v1 [cs.CV]` (16 Oct 2026).

### Core Mechanism & Mathematical Formulation
MaskMerge identifies **cross-instance token fusion** as the core failure mode of cosine-similarity merging (ToMe, ALGM) in instance segmentation: visually homogeneous adjacent instances (e.g., histology nuclei in PanNuke or parked aerial vehicles in iSAID) have high cosine similarity and get erroneously merged across instance boundaries.

MaskMerge uses a **two-stage merging pipeline** followed by sparse unmerging:
1. **Stage 1 — Local Token Merging (Sec. 3.2.1, Eqs. 2–3, following ALGM):** After $L_1$ blocks (block 1), partitions the spatial grid into non-overlapping $W\times W$ windows $\mathcal{G}_k$ of size $n_k$. Computes mean pairwise cosine similarity:
   $$\mu_k = \frac{2}{n_k(n_k - 1)} \sum_{i<j,\, i,j \in \mathcal{G}_k} \frac{\mathbf{x}_i^\top \mathbf{x}_j}{\|\mathbf{x}_i\|_2 \|\mathbf{x}_j\|_2}$$
   If $\mu_k > \tau$, merges the window into a single token via $\mathbf{x}_k^{\text{merge}} = \frac{1}{n_k}\sum_{i\in \mathcal{G}_k} \mathbf{x}_i$.
2. **Stage 2 — Object-level Adaptive Token Merging / OLAM (Sec. 3.2.2, Eqs. 4–8):** After $L_m$ further blocks (layer 5 for ViT-S/ViT-B; layer 8 for ViT-L), partitions tokens into bipartite sets $A, B$ with cosine similarity $S_{ij} = \frac{\mathbf{x}_i^\top \mathbf{x}_j}{\|\mathbf{x}_i\|_2 \|\mathbf{x}_j\|_2}$. Using coarse masks $M^c = \{M^c_q\}_{q=1}^Q$ from $Q$ object queries:
   - Assigns object ID $o_i = \arg\max_{q\in\{1,\dots,Q\}} M^c_q(i)$ and confidence $c_i = \max_q M^c_q(i)$.
   - **Mask-constrained similarity (Eq. 6):** $\tilde{S}_{ij} = S_{ij}$ if $o_i = o_j$, else $-\infty$.
   - **Confidence gate (Eq. 7):** Allows merge iff $\min(c_i, c_j) \ge \tau_\ell$ (threshold gradually decreases during training).
   - **Size-weighted aggregation (Eq. 8):** $\mathbf{x}_{ij}^{\text{merge}} = \frac{w_i \mathbf{x}_i + w_j \mathbf{x}_j}{w_i + w_j}$, tracking constituent patch counts $w_i, w_j$.

### Spatial / Boundary Preservation & Unmerging
- **Cross-instance reduction:** At matched token budgets, MaskMerge cuts cross-instance merges by **$5.7\times$ on PanNuke** ($15.2$ vs. $87.0$/img) and **$2.9\times$ on iSAID** ($4.0$ vs. $11.9$/img) vs. ALGM (Fig. 2b).
- **Sparse $O(N)$ Token Unmerging (Sec. 3.2.3, Eq. 9):** Stores a compact index set $\mathcal{I}_k = \{i_1, \dots, i_m\}$ per merged token rather than an $N \times N$ source matrix (cutting bookkeeping memory from $O(N^2)$ to $O(N)$), broadcasting $\mathbf{x}_i^{\text{unmerge}} = \mathbf{x}_k, \forall i \in \mathcal{I}_k$ before the segmentation head.
- **Decoupled Decoders (Mask2Former, Sec. 4.4):** Adds a lightweight 2-layer convolutional predictor trained to mimic frozen decoder masks in a single pass.

### Training Setup & Quantitative Results
- **Training:** Fine-tuned for **15 epochs** from trained EoMT (DINOv2 ViT-S/B/L or MAE ViT-B) with merging enabled so object queries adapt.
- **Inference Metrics (BS=4, FP16, Table 1):**
  - **iSAID (aerial $512\times 512$ tiles, DINOv2 ViT-B):** EoMT baseline $41.6$ mAP ($83.9$ tiles/s, $383\text{G}$) $\to$ **MaskMerge $36.2$ mAP, $206.9$ tiles/s, $182\text{G}$** vs. ALGM $33.1$ mAP, $168.8$ tiles/s, $198\text{G}$ (**+3.1 mAP**, **$1.23\times$ faster**, **$1.08\times$ fewer FLOPs**) and ToMe $31.5$ mAP, $160.5$ tiles/s, $207\text{G}$.
  - **PanNuke (DINOv2 ViT-B):** EoMT $39.4$ mAP ($49.1$ img/s, $623\text{G}$) $\to$ **MaskMerge $32.1$ mAP, $142.8$ img/s, $153\text{G}$** vs. ALGM $30.1$ mAP, $121.5$ img/s, $229\text{G}$ (**+2.0 mAP**, **$1.18\times$ faster**, **$1.50\times$ fewer FLOPs**). Also improves ViT-S ($29.5$ vs. ALGM $25.4$ mAP), ViT-L ($35.2$ vs. $34.7$ mAP), MAE ViT-B (Table 2: $34.0$ vs. $32.0$ mAP), and Mask2Former (Table 3: $32.53$ vs. ToMe $30.69$ vs. ALGM $24.44$ mAP).
  - **Cityscapes ($512\times 1024$):** Matches ALGM at $19.8$ AP ($105.2$ vs. $107.4$ tiles/s) with fewer FLOPs ($298\text{G}$ vs. $347\text{G}$).

---

## 5. ToFu: Token Fusion — Bridging the Gap between Token Pruning and Token Merging

### Metadata
- **Full Title:** Token Fusion: Bridging the Gap between Token Pruning and Token Merging.
- **Authors:** Minchul Kim\*, Shangqian Gao, Yen-Chang Hsu, Yilin Shen, Hongxia Jin (Michigan State University & Samsung Research America)
- **Venue / Year:** **WACV 2024**, pp. 1383–1392 (no arXiv ID printed).

### Core Mechanism & Mathematical Formulation
ToFu combines similarity-based pruning and merging in a **training-free** framework based on two insights:
1. **Functional Linearity Analysis (Sec. 3.1, Eq. 8, Fig. 3):** Defines functional linearity of layer $f$ between matched pairs $X_1, X_2$:
   $$\text{FL}(f, X_1, X_2) = \frac{\|f(X_1) - f(X_2)\|_2}{\sum_{i=1}^{N-1} \Delta f(t_i)}, \qquad \Delta f(t) = \|f(X(t+\Delta t)) - f(X(t))\|_2$$
   along $X(t) = (1-t)X_1 + tX_2$. In ViT-S/B, early MLP layers exhibit low FL ($\sim 0.70$–$0.85$ in blocks 0–4), meaning averaged inputs diverge from the learned manifold, whereas deeper layers converge toward $\text{FL} \approx 1.0$.
   - **Hybrid Rule (Eq. 7):** After BSM selects top-$r$ pairs $(\text{idx}_{\text{src}}, \text{idx}_{\text{dst}})$ (using ATTN keys for classification, or $\mathbf{X}$ before ATTN for Stable Diffusion), apply **Pruned Merging** (discard `idx_src`, keep `DST` untouched—faster and free of interpolation drift) for layers $l < d$ (optimal $d=6$ for 12L ViT-B), and transition to **MLERP Merging** for $l \ge d$. (Table 3 shows `PPPPPPAAAAAA` reaches $80.17\%$ vs. reversed `AAAAAAPPPPPP` $77.85\%$.)
2. **MLERP — Norm-Preserving Aggregation (Eqs. 9–10, Algorithm 1):** Standard averaging shrinks feature norms ($\|\frac{x_1+x_2}{2}\| \le \max(\|x_1\|, \|x_2\|)$), causing distribution shift. Since SLERP only supports 2 vectors, ToFu introduces **Maximum Norm Linear Interpolation (MLERP)** for $K$ tokens $\{x_1, \dots, x_K\}$:
   $$\bar{x} = \frac{1}{K}\sum_{k=1}^K x_k, \qquad \text{MLERP}(\{x_1, \dots, x_K\}) = \frac{\bar{x}}{\|\bar{x}\|} \times \max_{k=1,\dots,K} \|x_k\|$$
   Implemented with `scatter_reduce(mode="mean")` and `scatter_reduce(mode="max")` on norms.

### Training Setup & Quantitative Results
- **Setup:** **Training-free**, zero extra parameters, batch-compatible. Classification places $R$ before MLP (matching ToMe); Stable Diffusion v1.5 places $R$ before ATTN ($r=50\%$) and unmerges before ResNet/MLP blocks. Throughput measured on V100 FP32; FLOPs via `fvcore`.
- **MAE ViT-B (Table 1, Full = 83.74%, 323.61 img/s, 17.58G):**
  - $r=8$: ToFu MLERP **83.22%** ($413.86$ img/s, $13.12\text{G}$) vs. ToFu AVG $83.19\%$ vs. ToMe $82.86\%$.
  - $r=16$: ToFu MLERP **80.70%** ($610.44$ img/s, $8.78\text{G}$) vs. ToFu AVG $80.43\%$ vs. ToMe $78.88\%$.
  - $r=20$: ToFu MLERP **74.06%** ($745.40$ img/s, $7.14\text{G}$) vs. ToFu AVG $72.19\%$ vs. ToMe $67.54\%$ (**+6.52% over ToMe**).
- **MAE ViT-L (24L, $d=6$, Table 2, Full = 85.95%, 97.52 img/s, 61.60G):**
  - $r=8$: ToFu MLERP **84.67%** ($181.31$ img/s, $30.99\text{G}$) vs. ToMe $84.22\%$. (At $r \ge 12$, progressive reduction across 24 layers severely degrades accuracy: $67.38\%$ vs. ToMe $60.65\%$ at $r=12$.)
- **ViT-S AugReg $r=13$ (Table 4):** ToFu **79.6%** ($2.7\text{G}$, $1561$ img/s) vs. ToMe $79.3\%$ ($2.7\text{G}$, $1550$ img/s).
- **Stable Diffusion v1.5 ($r=50\%$, Table 5):** FID **14.72** vs. ToMe $15.74$, LPIPS **0.2706** vs. $0.3133$, MS-SSIM **0.7618** vs. $0.7304$, $3.16\text{ s/img}$ vs. Full $4.67\text{ s/img}$ ($-32\%$ latency, $9.31\text{G}$ vs. $11.50\text{G}$ VRAM).

---

## Direct Synthesis: Implications & Concrete Hooks for SATA on Prithvi-EO-2.0-300M

Cross-referencing these five papers against our current implementation in [sata_topolora.py](file:///home/s07akhan/EAFM/src/models/sata_topolora.py) (`compute_morans_i`, `build_sata_routing`, `SataMultiMergeBlock`, `SpatialConvAdapter`, 24-layer Prithvi-EO-2.0-300M with $32\times 32$ spatial tokens, `start_block=8`, `keep_B=256`, `merge_ratio=4`):

### 1. Immediate Drop-in Upgrades to `SataMultiMergeBlock` & `build_sata_routing`
- **ToFu MLERP Norm Preservation (Zero Parameters):** Currently, `SataMultiMergeBlock.forward` computes post-LN `h = self.block.norm2(x)` and merges tokens via exact count-weighted averaging (`h_reduced = h_reduced * full_inv_counts`). Because averaging reduces vector norm ($\|\bar{x}\| \le \max \|x_k\|$), merged Set A tokens enter `self.block.mlp` with systematically smaller norms than unmerged Set B tokens, creating a distribution shift in residual updates `y_full`. Replacing mean averaging with **MLERP** (`scatter_reduce(amax)` on token norms, rescaling `h_reduced` to match each cluster's max input norm) directly resolves this at negligible cost. Moreover, ToFu's **Functional Linearity** curve (nonlinear early blocks $\to$ linear deep blocks) provides a theoretical explanation for why keeping blocks 0–7 unmerged (`start_block=8`) outperforms early merging.
- **MCTF Size Penalty to Prevent Set A Anchor Collapse:** In `build_sata_routing`, all `N_src` ($576$) tokens pick `best_j = S.argmax(dim=-1)` among `M_anchors` ($192$) with **no cluster-size regularization**. If a few background anchors attract dozens of source tokens, they suffer MCTF's "large-sized token" information collapse (MCTF Fig. 9). Incorporating a size/degree penalty or soft capacity limit (or MaskMerge's similarity threshold $\tau$) into Set A matching prevents over-collapsed background buckets.
- **MaskMerge Sparse $O(N)$ Bookkeeping Validation:** Our `full_dst_idx` (`(B, 1+N)`) + `torch.gather` unmerging already achieves MaskMerge's $O(N)$ sparse memory optimization (avoiding ToMe's $O(N^2)$ source matrices) while running in a single coalesced op.

### 2. Breaking the FFN-Only Amdahl Ceiling (Attention + FFN Merging)
- **Proportional Attention via Existing `counts` (MCTF / ToMe):** Extending SATA from FFN-only to **Attention + FFN** merging (or persistent multi-block merging between refresh steps) alters token counts in Self-Attention. Because `build_sata_routing` already computes cluster sizes `counts`, passing $\log(\text{counts})$ as an additive bias into `F.scaled_dot_product_attention` ($\text{softmax}(QK^\top/\sqrt{d} + \log \mathbf{s})$) preserves exact attention weighting of merged Set A tokens while keeping SDPA/FlashAttention kernels enabled.
- **MCTF Token Reduction Consistency for Multi-Budget Inference:** Fine-tuning Prithvi+SATA with MCTF-style consistency loss between target $(r, \text{keep\_B})$ and lighter $(r', \text{keep\_B}')$ schedules would allow a single LoRA-adapted checkpoint to dynamically scale compute/latency at inference.

### 3. Spatial & Boundary Preservation for Remote Sensing & Multi-Class EO
- **Per-Image Adaptive Thresholding Instead of Fixed `keep_B=256` (MATP):** MATP shows that fixed token quotas fail to adapt across heterogeneous RS scenes: uniform tiles have >75% redundant background, while heavily fragmented tiles (small scattered burn scars or urban scenes) need >256 unmerged tokens. Replacing fixed `keep_B=256` with an adaptive Moran's I threshold $I_i > \mu_I - k \sigma_I$ (or combining Moran's I with MATP's lightweight gradient-stopped `LN -> Linear -> Softmax` auxiliary entropy score) adapts compute to image complexity—though note variable sequence length across batch items requires either padding/masking or per-batch mean thresholding for `BS > 1`.
- **Cross-Class / Cross-Instance Guard for Set A (MaskMerge):** `build_sata_routing` currently matches Set A tokens globally across the entire $32\times 32$ grid without spatial or class constraints. On multi-class EO benchmarks (e.g., EuroSAT, LoveDA) or closely spaced burn-scar patches, two distinct classes/instances with moderate autocorrelation can cross-merge. Adding either MaskMerge's coarse-prediction constraint (from an early lightweight head as in MaskMerge's Mask2Former variant) or local window pre-merging before global Set A matching prevents cross-class contamination.
- **Caution from MATP on High Class-Count Tasks:** MATP reports a much larger mIoU drop on 24-class FBP ($-6.10\%$) than on 6-class Potsdam ($-2.87\%$) because early token freezing loses fine detail needed to separate similar classes. When benchmarking SATA on multi-class EO datasets beyond binary burn scars, aggressive early merging (`start_block < 8`) or low `keep_B` will likely require deeper unmerged stages or decoder-side skip refinement (`SpatialConvAdapter` / UNet skips).

### 4. Benchmarking Positioning Against These 5 Methods
- **EViT** is unsuitable as a direct dense segmentation baseline without adding token reconstruction (it collapses background tokens into 1 vector and relies on `[CLS]` attention), and **ToMe** alone is documented by MATP to degrade catastrophically on RS segmentation ($-11.5\%$ to $-23.25\%$ mIoU).
- **Strongest literature baselines to position/benchmark against for Prithvi-EO-2.0-300M:** **MATP** (RS-specific entropy + attention early-exit pruning with spatial restoration) and **MaskMerge / ALGM** (local-then-global / mask-constrained merging with sparse unmerging), while **ToFu (MLERP)** and **MCTF ($\log s$ proportional attention + size regularization)** offer orthogonal, zero-parameter upgrades directly integrable into SATA. Note also that both MCTF and MATP omit wall-clock GPU latency, making our A40 BS=1/BS=4 latency measurements a key methodological advantage.
