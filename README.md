Jarvis-Q1.58-1B

Jarvis-Q1.58-1B is a custom neuromorphic Mixture-of-Experts (MoE) language model and zero-PyTorch native C++/CUDA training and inference engine built for consumer NVIDIA Blackwell (sm_120a) GPUs.
The architecture unites 1.58-bit ternary weight quantization (\(\{-1, 0, +1\}\)) with Straight-Through Estimators (STE), O(N) Associative Linear Attention, Top-2 Sparse MoE (ReLU²) with auxiliary-loss-free dynamic router biases, and Liquid State Fusion (LSF) continuous-time spiking membrane dynamics.

Model Specifications (1.05B Scale)

• Effective Parameters: 1.046B (982.0M unique parameters with tied embeddings)
• Active Parameters / Token: 621.8M (Top-2 active experts per token)
• Dimensions: 28 layers, 1,280 hidden width, 20 attention heads (\(D_{\text{head}}=64\))
• MoE Topology: 4 experts, Top-2 locked routing, FFN=2,560 (ReLU² activation)
• Attention & Temporal Memory: Chunked O(N) associative linear recurrence (RoPE(ELU+1)), learned per-head decay γ, and adaptive LIF membrane updates (lsf_vscale)
• Vocabulary: 50,257 GPT-2 BPE (50,304 padded for Tensor Core MMA alignment)
• Training Performance (RTX 5070 12 GB): ~28,800 tok/s sustained inside ~10.1 GiB VRAM
• Deployment Footprint (JT2B v2): 294.66 MB packed 2-bit binary, decoding at ~190–255 tok/s in 352 MiB VRAM

Engine Highlights

• 4-Bit NVFP4 + FP8 Compute: Transformer projections run forward and backward via cuBLASLt NVFP4 (E2M1 + swizzled VEC16_UE4M3 block scales) with ReLU² fused directly inside the activation quantizer registers. The 50,304-vocab LM head runs in FP8 (E4M3 / E5M2).
• Low-VRAM S2 Training State: Stores AdamW moments in int8_blk256 blockwise quantization (2.03 B/param), latent master weights in int16_sr with stateless Philox-4x32-10 stochastic rounding (2.00 B/param), and persistent gradients in bf16 (2.00 B/param), with full FP32 checkpoint round-trip compatibility.
• Bit-Exact JT2B v2 Compression & Zero-cuBLAS Decode: export_2bit.py packs ternary weights to 2 bits/weight, embeddings/LM head to FP8 E4M3, and serializes learned lsf_vscale and expert_biases (0.000e+00 scalar drift). decode.cu executes Top-2 active experts directly from the packed .jt2b binary in 352 MiB VRAM.
• Sparse MoE Upcycling: upcycle_moe.py expands trained checkpoints (E=4 → E=8/12/16) with symmetric \(-\ln(k)\) router scaling and zero loss spike.

Training Configuration (1.05B Production Run)

• Batch & Sequence: B=8, T=512, accum=4 (16,384 tokens/step)
• Optimizer: AdamW (β₁=0.9, β₂=0.95, WD=0.1, grad clip = 1.0)
• Schedule: WSD (2–3% linear warmup → flat peak plateau → 20% cosine cooldown), LR=3.5e-4 (pre-train) / 2.5e-5 (SFT)
• Learned Scalars: Unfrozen gamma_raw, norm1_w, norm2_w, lsf_vscale (WD=0.0), DeepSeek-V3 bias balancing (γ=0.001)
• Corpus Trained: 780M pre-training tokens (FineWeb-Edu English + permissive GitHub code, Eval32 = 3.40) + 40M chat/code SFT tokens (SmolTalk + standalone Python instructions)

Quickstart


Build Environment

Windows 11, Python 3.14, PyTorch 2.11+cu128, CUDA Toolkit 13.3, VS 2022 BuildTools (MSVC 14.44), NVIDIA RTX 5070 (sm_120a).

Direct CLI Usage

bat
:: Build native CUDA engine (sm_120a)
cd jarvis_engine\cuda_engine && python build_engine.py && cd ..\..

:: Train 1.05B model (L=28, C=1280, H=20, E=4)
set JARVIS_LAYERS=28 && set JARVIS_DIM=1280 && set JARVIS_HEADS=20 && set JARVIS_BATCH_SIZE=8 && set JARVIS_ACCUM_STEPS=4
python jarvis_engine/train_cuda.py fresh

:: Export to 294.66 MB 2-bit JT2B v2 binary
python jarvis_engine/export_2bit.py --ckpt data/jarvis_1b_e4_780m_sft_v2.ckpt --out data/jarvis_1b_e4_780m_sft_v2.jt2b

:: Interactive CLI chat or prompt evaluation
python jarvis_engine/jarvis_agent.py --ckpt data/jarvis_1b_e4_780m_sft_v2.jt2b
python jarvis_engine/evaluate_jarvis.py --ckpt data/jarvis_1b_e4_780m_sft_v2.jt2b --prompt "Write a Python function to compute Fibonacci numbers."
Use code with caution.

Repository Structure

text
jarvis_engine/               Native trainer, PyTorch reference model, data prep, export, evaluation & CLI agent
jarvis_engine/cuda_engine/   Native C++/CUDA training & JT2B autoregressive inference engine (sm_120a)
benchmarks/                  Controlled ablation, scaling & hyperparameter sweep scripts
tests/                       Correctness & regression verification scripts
successful_experiments/      Archived engineering snapshots & benchmark logs
legacy_extensions/           Archived standalone PyTorch CUDA prototypes
architecture.md              Detailed mathematical & systems specification
CODEBASE_MAP.md              File-by-file directory reference
start.bat / start.sh         Interactive training & evaluation launchers
Use code with caution.

Notes & License

• Pre-trained .ckpt and .jt2b artifacts are local research checkpoints (780M pre-training + 40M SFT tokens); factual accuracy and coding reliability scale directly with additional pre-training token volume.
• No top-level LICENSE file is currently included; verify dataset and repository licensing terms prior to redistribution.
