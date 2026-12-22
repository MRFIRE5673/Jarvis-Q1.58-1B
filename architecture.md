# Jarvis-Q1.58-606M: Architecture Specification

## 1. Executive Summary

**Jarvis-Q1.58-606M** is a 606-million parameter Neuromorphic Transformer designed to eliminate the quadratic memory and compute bottlenecks of conventional transformers. It combines:

1. **$O(N)$ Infinite Associative Linear Attention** with learnable per-head recurrent decay.
2. **Spiking Ternary Weight Quantization ($Q_{1.58}$)** with Straight-Through Estimators (STE).
3. **Sparse Mixture-of-Experts (MoE)** featuring 4 experts with strictly locked Top-2 routing.
4. **Liquid State Fusion (LSF)** continuous-time Spiking Neural Network (SNN) membrane dynamics.
5. **Reflective Regularization** to constrain neural activation drift.

---

## 2. Model Dimensions & Hyperparameter Manifest

| Hyperparameter | Value | Description |
| :--- | :---: | :--- |
| **Total Parameters** | **554,927,104** tied / **606,448,657** untied (`E=4`) | Weight-tied `tok_emb`/`lm_head` native engine (`E=8`: **957.7M** tied / **1,009.2M** untied) |
| **Active Parameters / Token** | **353,600,000** (~353.6M) | Active parameters engaged per forward token pass (locked Top-2 for both `E=4` and `E=8`) |
| **Transformer Layers ($L$)** | **24** | Identical repeating neuromorphic blocks |
| **Hidden Dimension ($d_{\text{model}} / C$)** | **1024** | Model activation vector width across all layers |
| **Attention Heads ($H$)** | **16** | Head dimension $D = 64$ ($16 \times 64 = 1024$) |
| **KV Heads** | **16** | Full multi-head linear attention (no GQA) |
| **Attention Chunk Size** | **64** | Intra-chunk parallelization tile dimension |
| **Number of MoE Experts ($E$)** | **4** | Expert feed-forward networks per layer |
| **Active Routing ($K_{\text{active}}$)** | **Top-2 (Locked)** | Exactly 2 of 4 experts active per token |
| **Expert Hidden Dimension** | **2048** | FFN expansion ratio = $2.0\times$ |
| **Vocabulary Size ($V$)** | **50,257** | GPT-2 BPE standard (`tiktoken`) |
| **Padded Vocabulary ($V_{\text{pad}}$)** | **50,304** | Padded for 64/128-element Tensor Core MMA alignment |
| **Context Length ($T$)** | **512** tokens | Standard training sequence length |
| **Normalization** | **RMSNorm** | Root Mean Square Layer Normalization ($\epsilon = 10^{-6}$) |
| **Activation Function** | **ELU+1 (Q/K), ReLU² (FFN)** | ELU+1 feature maps for queries and keys; ReLU² (`max(0, x)²`) in expert FFNs (GELU legacy) |
| **Precision** | **NVFP4 (`E2M1` + `UE4M3`) + S2 (`int8_blk256` / `int16_sr` / `bf16`)** | Default: cuBLASLt NVFP4 fwd+bwd (`VEC16_UE4M3`); 8-bit blockwise AdamW states (`block=256`); `int16_t` fixed-point master weights `[-1.5, 1.5]` + Philox-4x32-10 SR; BF16 persistent grads (FP32 checkpoint compatibility) |

---

## 3. High-Level Dataflow & DAG

```mermaid
graph TD
    A["Input Token IDs [B, T]"] --> B["Token Embedding [50304 x 1024]"]
    B --> C["Layer 0 Input"]
    
    subgraph "Neuromorphic Transformer Layer (Repeated x24)"
        C --> D["RMSNorm-1"]
        D --> E["QKV Linear Projections"]
        E --> F["ELU+1 Feature Maps & RoPE"]
        F --> G["Associative Linear Attention O(N)"]
        G --> H["Attn Output Projection"]
        H --> I["Residual Addition 1"]
        
        I --> J["RMSNorm-2"]
        J --> K["MoE Router + Gumbel-STE Noise + Dynamic Bias"]
        K --> L["Top-2 Softmax Selection"]
        L --> M["Expert Dispatch (4 Experts)"]
        M --> N["Expert FFNs (W1: 1024->2048, ReLU², W2: 2048->1024)"]
        N --> O["Scatter-Combine + Residual Addition 2"]
        O --> P["Liquid State Fusion (LSF) SNN Membrane Update"]
    end
    
    P --> Q["Layer 23 Output"]
    Q --> R["Final RMSNorm [1024]"]
    R --> S["LM Head Projection [1024 x 50304]"]
    S --> T["2-Pass Online Softmax Cross-Entropy Loss"]
```

---

## 4. Core Mathematical Components

### 4.1 Infinite Associative Linear Attention $O(N)$
Standard softmax attention requires $O(N^2)$ quadratic memory and compute. Jarvis implements an $O(N)$ associative linear recurrence with learnable per-head decay:

$$S_t = \gamma \cdot S_{t-1} + V_t \otimes K_t^T$$
$$Z_t = S_t \cdot Q_t$$

* **Decay Factor ($\gamma$):** Each head possesses an independent learnable scalar decay parameter:
  $$\gamma = \text{sigmoid}(\gamma_{\text{raw}})$$
  Initialized at `gamma_raw = log(0.95)` so $\gamma = \text{sigmoid}(-0.0513) = 0.4872$ (keeps unnormalized $S_t \cdot Q_t$ stable against $1/(1-\gamma)$ growth; with `JARVIS_UNFREEZE_SCALARS=1`, heads naturally diverge across $[0.4533, 0.5080]$ in 5M tokens).
* **Kernel Feature Maps:** Both queries ($Q$) and keys ($K$) are mapped through Katharopoulos-style $\text{ELU}(x) + 1$ activations to ensure non-negative inner products and numerical stability.
* **Vectorized Chunking:** Tokens are grouped into 64-token chunks. Intra-chunk attention is evaluated via causal masked matrix multiplication, while cross-chunk state is propagated through recurrent outer-product state tensors $S \in \mathbb{R}^{B \times H \times D \times D}$.

### 4.2 Spiking Ternary Quantization ($Q_{1.58}$)
All projection weights (QKV, Attention Out, and MoE Experts) are quantized into ternary values $\{-1, 0, +1\}$ following the BitNet $b1.58$ formulation:

$$\alpha = \text{mean}(|W|)$$
$$W_{\text{ternary}} = \text{clamp}\left(\text{round}\left(\frac{W}{\alpha + 10^{-8}}\right), -1, 1\right)$$
$$W_{\text{quant}} = W_{\text{ternary}} \cdot \alpha$$

* **AbsMean Scaling:** Dynamically centers the weight distribution to prevent quantization collapse. Weights maintain approximately **30% zeroes, 35% $+1\alpha$, and 35% $-1\alpha$**.
* **Straight-Through Estimator (STE):** During backpropagation, gradients pass through unquantized within clipping thresholds:
  $$\frac{\partial \mathcal{L}}{\partial W} \approx \frac{\partial \mathcal{L}}{\partial W_{\text{quant}}} \cdot \mathbf{1}_{\{|W| \le 1.0\}}$$

### 4.3 Sparse Mixture-of-Experts (MoE) with Top-2 Routing
Each layer replaces the monolithic feed-forward network with 4 independent expert networks:
* **Router Gating (Gumbel-STE):** Given normalized activation $x$, routing logits are computed with stateless Gumbel noise and DeepSeek-V3 style per-expert dynamic biases for hard Top-2 selection, while gate weights use masked softmax over the selected 2 raw logits:
  $$g = x \cdot W_{\text{router}} + b_{\text{expert}} + \sigma \cdot \text{Gumbel}(0, 1)$$
* **Top-2 Selection:** Softmax probabilities are computed over the top 2 selected indices; all other experts receive 0 weight (STE).
* **Load Balancing:** Uses DeepSeek-V3 auxiliary-loss-free dynamic bias updates (`expert_biases -= gamma * (f_e - 1/E)`), with optional auxiliary load-balance loss:
  $$\mathcal{L}_{\text{balance}} = \alpha_{\text{bal}} \cdot E \sum_{i=1}^E f_i \cdot P_i$$
  where $f_i$ is the fraction of tokens routed to expert $i$, and $P_i$ is the mean gating probability.

### 4.4 Liquid State Fusion (LSF) SNN Dynamics
To model biological neural membrane potentials, expert outputs pass through an adaptive Leaky Integrate-and-Fire (LIF) continuous dynamical system discretised as an Exponential Moving Average (EMA):

$$H_t = \alpha_{\text{dyn}} \cdot H_{t-1} + (1 - \alpha_{\text{dyn}}) \cdot M_t$$

* **Dynamic Decay Rate ($\alpha_{\text{dyn}}$):** Derived dynamically from the spatial variance of expert outputs:
  $$\alpha_{\text{dyn}} = \alpha_{\text{min}} + (\alpha_{\text{max}} - \alpha_{\text{min}}) \cdot \text{sigmoid}(-\text{scale} \cdot \text{Var}(M))$$
* Membrane states persist across token processing, maintaining continuous temporal memory.

### 4.5 Reflective Regularization
Penalizes divergence in activation distributions across batches:

$$\mathcal{L}_{\text{reflect}} = \lambda \cdot \left[ (\mu_{\text{batch}} - \mu_{\text{target}})^2 + \max(0, \sigma^2_{\text{batch}} - \tau_{\text{max}}) \right]$$

---

## 5. Detailed Parameter Inventory

```
================================================================================
COMPONENT                               SHAPE / FORMULA              PARAMETERS
================================================================================
Token Embedding Matrix                  50,304 x 1,024               51,511,296
Final RMSNorm Weight                    1,024                             1,024
LM Head Projection Matrix               1,024 x 50,304               51,511,296
--------------------------------------------------------------------------------
Per Transformer Layer (x24 layers):
  - RMSNorm-1 Weight                    1,024                             1,024
  - QKV Projection (3 matrices)         1,024 x 3,072                 3,145,728
  - Attn Output Projection              1,024 x 1,024                 1,048,576
  - RMSNorm-2 Weight                    1,024                             1,024
  - MoE Router Weight                   1,024 x 4                         4,096
  - Expert W1 Matrices (4 experts)      4 x (1,024 x 2,048)           8,388,608
  - Expert W2 Matrices (4 experts)      4 x (2,048 x 1,024)           8,388,608
  - Per-Head Gamma Scalars              16 heads                             16
  - LSF Variance Scale Scalar           1 scalar                              1
  Subtotal per Layer                                                 20,977,681
  Total for 24 Layers                                               503,425,041
================================================================================
TOTAL MODEL PARAMETERS                                              606,448,657
================================================================================
```

---

## 6. Execution Implementations

The repository maintains two synchronized implementations:

### A. Python / PyTorch Reference (`jarvis_engine/jarvis_model.py`)
* Used for architecture verification, evaluation, and interactive terminal inference.
* Features modular PyTorch modules (`AssociativeLinearAttention`, `SparseMoELayer`, `LiquidStateFusion`, `TernaryLinear`).
* Supports checkpoint serialization and cross-layer inspection.

### B. High-Performance Native CUDA Engine (`jarvis_engine/cuda_engine/`)
* Used for production pre-training and hyper-throughput optimization.
* **Zero PyTorch in the training loop:** Entire forward pass, backward pass, multi-tensor gradient norm reductions, and fused AdamW optimizer execute in compiled C++/CUDA (with static **CUDA Graph** capture in dense mode; disabled in dynamic sparse mode).
* **Key Hardware Features:**
  - cuBLASLt SM120a (`-gencode=arch=compute_120a,code=sm_120a`) NVFP4 `E2M1` + swizzled `VEC16_UE4M3` block-scaled GEMMs (fwd + bwd, default via `JARVIS_NVFP4=1 JARVIS_NVFP4_BWD=1`; FP8 `E4M3`/`E5M2` override via `JARVIS_FP8=1`).
  - Unified weight cache pool: `560 MB` NVFP4 (`W + W^T`, `288 MB` fwd-only; `992 MB` for `E=8`) with `0 MB` FP8 pool.
  - S2 low-bit training state (`JARVIS_OPT_FMT=int8_blk256`, `JARVIS_WEIGHT_FMT=int16_sr`, `JARVIS_GRAD_FMT=bf16`, `6.03 B/param` vs `14.00 B/param` FP32/BF16): saves `4.15 GiB` VRAM on `E=4` and preserves FP32 checkpoint round-trip compatibility (`int16 ↔ fp32`, `int8 ↔ fp32`).
  - Generalized sparse MoE upcycling (`jarvis_engine/upcycle_moe.py`: `upcycle_e4_to_e8`, `σ = 0.01·α` clone perturbation, `0.5×` router row scaling / `-ln(2)` split equivalence) and packed 2-bit ternary + FP8 embedding export (`jarvis_engine/export_2bit.py`: `JT2B` v1, `177.95 MB` for `E=4`, `279.01 MB` for `E=8`).
  - Vectorized 64×64 `quant_nvfp4_T_lt_kernel` (`uint4` loads, padded SMEM `[64][68]`, partial-tile trailing `UE4M3` scale zeroing) + dual-write `X_nvfp4_T` recompute caching.
  - Sparse MoE `rows_pad` aligned to `32` (`(count + 31) & ~31`) to satisfy cuBLASLt NVFP4 `K % 32 == 0` with no BF16 fallback.
  - 128-bit (Vec8) memory vectorization (`uint4` / `float4`).
  - L2-pinned activation staging (`ws.layer_x2` fits inside the 48 MB L2 cache).
  - Step-0 zero-grad overwrite eliminating 1.21 GB of redundant DRAM writes per update.
  - Persistent register-accumulated `rmsnorm_bwd_u4_k` (`grid=min(NT,192)`, 64× fewer global atomics) and per-workspace `refl_scratch` (`fmaxf(0.0f, var)` clamp).
  - Consolidated 6-launch multi-tensor AdamW dispatch + `launch_adamw_fp32_small` (`wd=0.0`) for unfrozen `gamma_raw`, `norm1_w`, `norm2_w`, and `lsf_vscale` (`JARVIS_UNFREEZE_SCALARS=1`).

---

## 7. Canonical Production Training Setup (Committed Zero-Flag Engine)

All 0/1 experiment feature flags are permanently stripped from the main engine (preserved in `successful_experiments/full_ablation_flag_snapshot/`). Runtime knobs only: `JARVIS_BATCH_SIZE`, `JARVIS_SEQ_LEN`, `JARVIS_EXPERTS` (`2..16`), `JARVIS_ACCUM_STEPS`, `JARVIS_TRAIN_TOKENS`, `JARVIS_LR`, `JARVIS_FREEZE_BACKBONE`, `JARVIS_TRAIN_DATA`, `JARVIS_TRAIN_MASK`, `JARVIS_CKPT`, `JARVIS_THERMAL_GUARD`.

* **Micro-Batch / Seq / Accum / Experts:** `B=16, T=512, accum=2, E=4` (`16,384 tok/step`; `E=8/12/16` warm-start via `upcycle_moe.py --target-e {8,12,16}`)
* **Optimizer & Schedule (hardcoded):** AdamW (`int8_blk256` moments), $\beta_1=0.9$, $\beta_2=0.95$, `wd=0.1` (`router_w`, `final_norm_w`, `norm1_w`, `norm2_w`, `gamma_raw`, `lsf_vscale` at `wd=0.0`), `grad_clip=1.0`, `LR=6e-4`, WSD (`3%` warmup, `80%` flat peak, `20%` cosine cooldown to `10%` floor)
* **Committed Kernel Stack:** SM120a NVFP4 (`VEC16_UE4M3`) fwd+bwd + fused ReLU² W2 + FP8 E4M3/E5M2 LM head (`98 MB`) + S2 (`int8_blk256` + `int16_sr` + `bf16` grads, FP32 checkpoint round-trip) + persistent 192-CTA `rmsnorm_bwd_u4_k` + `RoPE(ELU+1)` + DeepSeek-V3 MoE v3 (accum-summed counts, `gamma=0.001`, 20% WSD bias freeze + Gumbel noise anneal) + unfrozen `gamma_raw` (`log(0.95)` init → `0.4872`), `norm1/2_w`, `lsf_vscale` (`1.0` init).
* **Measured Post-Commit Smoke Tests (RTX 5070 12,199 MiB, SM120a):**
  - `E=4` (`B=16, T=512, accum=2, freeze=0`): **43,942 tok/s** steady (`44,538` peak step 9), `cuda_used=8,190 MiB`, `peak_smi=8,430 MiB`, `loss 11.0291 → 8.3106` (10 steps), `0` NaN/Inf.
  - `E=8` (`B=8, T=512, accum=2, freeze=1`): **37,952 tok/s** steady (`39,151` peak step 5), `cuda_used=10,146 MiB`, `peak_smi=9,616 MiB` (fits in 12 GB with ~2.0 GiB free), `loss 7.8043 → 7.5690` (5 steps).
  - `E=12` (`B=4, T=512, accum=4`): `freeze=1` commits **~12.01 GiB** (`opt=2,340.6 + w_master=2,594.8 + w_bf16=2,594.8 + grad=2,304.6 + nvfp4=1,424.0 + lm_fp8=98 + ws≈650 MiB`) → WDDM pages to host RAM (`2,823 tok/s`, `cuda_used=12,199 MiB`); `freeze=0` commits **~12.59 GiB** (`1,257 tok/s`).
  - `E=16` (`B=4, T=512, accum=4, freeze=1`): commits **~15.52 GiB** (`opt=3,120.8 + w_master=3,363.0 + w_bf16=3,363.0 + grad=3,072.8 + nvfp4=1,856.0 + lm_fp8=98 + ws≈650 MiB`) → heavy WDDM host-RAM paging (`709 tok/s`, `cuda_used=12,199 MiB`). Fitting `E=12`/`E=16` natively in 11.5 GiB requires removing the duplicate `w_bf16` copy (`-2.53 / -3.28 GiB`) and/or expert-weight streaming/sharding.
* **Prior 5M-Token Convergence Reference (`R0`/`I1`/`I3`):** `I1` (`eval32 = 6.1376`, `max_gn = 3.94`), `I3` (`eval32 = 6.1573`, `max_gn = 3.94`, `45,649 tok/s`) vs `3e-5, β₂=0.999, WD=0.01, cosine` (`eval32 = 7.3369`).
* **Wall-clock estimate (`E=4`):** ~2.5 hours for 400M tokens at ~44k tok/s.
* **2-Bit Ternary Export (`export_2bit.py`, `JT2B` v1):** `E=4` = `177.95 MB` (`169.71 MiB`), `E=8` = `279.01 MB` (`266.09 MiB`); `2-bit only` drift `max|diff| = 1.43e-6`.
