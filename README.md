# Jarvis Q1.58-606M

An experimental Windows/CUDA language-model project with a native training engine, a PyTorch model/evaluator, associative attention, and sparse top-2 MoE. The project name says "606M"; the native trainer ties the token embedding and LM head into one matrix while the PyTorch model keeps them separate — so the effective trainable count differs slightly between the two. Treat "606M" as a project label until the two implementations are formally reconciled.

## Current state

This is a research implementation. `data/jarvis_cuda.ckpt` is at step `50,629` (core v4, `lr_step_offset=48,828`, mid-SFT `data_step=1,501 / 2,441`, `masked_targets=true`, `sparse_moe=false`). The SFT dataset is prepared (`data/assistant_sft_tokens.npy`, 15M code + 5M OASST1 conversation, ~11.5M response targets).

The main architecture settings are 24 blocks, width 1,024, 16 attention heads, a 50,257-token GPT-2 vocabulary, and four experts with top-2 routing. The design includes chunked associative linear attention with RoPE, `ReLU²` expert FFNs, aux-free dynamic router biases, and liquid state fusion. The CUDA engine targets `sm_120a` and defaults (via `start.bat`) to **cuBLASLt NVFP4 (`E2M1` + `VEC16_UE4M3`) fwd+bwd** (`JARVIS_NVFP4=1 JARVIS_NVFP4_BWD=1`) with a unified `560 MB` `W+W^T` cache (`0 MB` FP8 pool), BF16 activations, and FP32 master weights/optimizer state. Override with `JARVIS_FP8=1` (FP8 `E4M3`/`E5M2`, `480 MB` cache) or `JARVIS_NVFP4=0` (BF16). On SM120, grouped expert GEMM is disabled and sparse MoE pads expert rows to multiples of 32 (`rows_pad = (count + 31) & ~31`) to avoid BF16 fallback; dynamic expert batches disable CUDA Graph capture.

## Start the console

On Windows, run `start.bat` from the repository directory:

```text
1  Chat / Agent
2  One-shot prompt
3  Evaluate + benchmark
4  Rebuild CUDA engine (SM120)
5  Pre-train Fresh (300M Corpus, 400M Budget)
6  Pre-train Quick Sanity (20M Tokens)
7  Resume Training
8  Instruction Fine-Tuning (SFT)
0  Exit
```

Option 8 evaluates held-out loss before and after, backs up the foundation checkpoint, and runs SFT. Option 5 starts a fresh pretrain run.

## Training configuration (current defaults)

| Setting | Value |
|---|---|
| Micro-batch B | 8 |
| Sequence length T | 512 |
| Gradient accumulation | 2 |
| Tokens per optimizer step | 8,192 |
| Default LR | 2e-5 |
| Router noise σ | 0.1 |
| Precision default | `JARVIS_NVFP4=1`, `JARVIS_NVFP4_BWD=1` (`560 MB` unified W-cache) |
| Default token budget | 400M (≈48,828 updates) |
| Measured throughput | **31,110 tok/s** (peak `31,363`, 25M A/B, RTX 5070 SM120a, sparse MoE; BF16 `v1_current`: `17,367 tok/s`) |
| Estimated wall time | ~3.6 hours for 400M tokens |

Set environment variables before calling `start.bat` to override:

```bat
set JARVIS_TRAIN_TOKENS=300000000
set JARVIS_LR=2e-5
start.bat
```

## Data preparation

The console prepares the 300M mixed corpus if its array or metadata is missing. Before instruction tuning it evaluates the held-out mix, saves `data/jarvis_cuda_pre_sft.ckpt` as a restore point, runs SFT, then evaluates again. Manual commands:

```bat
python jarvis_engine/prepare_data.py --english-tokens 75000000 --code-tokens 225000000 --output data/train_tokens_300m_en25_code75.npy
python jarvis_engine/prepare_sft_data.py --tokens 20000000 --chat-tokens 5000000 --output data/assistant_sft_tokens.npy
```

Preparation streams selected Hugging Face Parquet shards and reports progress. The code filter accepts MIT, ISC, BSD-2-Clause, BSD-3-Clause, Apache-2.0, Unlicense, Zlib, and CC0-1.0. The conversational source is the English, reviewed, non-synthetic subset of OpenAssistant OASST1 (Apache-2.0). Check each dataset's source terms before redistribution.

## Build and run directly

```bat
cd jarvis_engine\cuda_engine
python build_engine.py
cd ..\..
python jarvis_engine\train_cuda.py fresh
python jarvis_engine\evaluate_jarvis.py --interactive
```

Local build environment: Windows, Python 3.14, PyTorch 2.11+cu128, CUDA Toolkit 13.3, VS 2022 BuildTools MSVC `14.44`, RTX 5070 `sm_120a`. `start.bat` option 4 initializes `vcvars64.bat -vcvars_ver=14.44`, sets `DISTUTILS_USE_SDK=1` and `JARVIS_ALLOW_CUDA_MISMATCH=1` (VS 2026 / MSVC `14.52` crashes `cudafe++`).

For a prompt or holdout evaluation:

```bat
python jarvis_engine/evaluate_jarvis.py --prompt "Write a Python function that adds two numbers." --max_new_tokens 128
python jarvis_engine/evaluate_jarvis.py --skip-train-eval --skip-gen --eval-file data/assistant_sft_tokens_holdout.txt --num-windows 128 --seq-len 256
```

The evaluator uses `max_seq_len=256`; training uses T=512. Evaluate with consistent settings when comparing runs.

## Workspace map

```text
jarvis_engine/              Native trainer, PyTorch model, data prep, evaluation, agent
jarvis_engine/cuda_engine/  Native C++/CUDA engine and build script
legacy_extensions/associative_attention_cuda/  Archived PyTorch associative-attention CUDA extension
legacy_extensions/sparse_model_cuda/           Archived PyTorch sparse-MoE CUDA extension
legacy_extensions/liquid_fusion_cuda/          Archived liquid-state CUDA prototype
experiments/                Architecture, optimizer, ternary, and data experiments
research/                   Paper notes and architectural decision records
benchmarks/                 Benchmark scripts (results are hardware/build-specific)
tests/                      Correctness and regression checks
data/                       Local token arrays, masks, metadata, and checkpoints
memory.md                   Detailed workspace and operational notes (authoritative)
start.bat                   Windows menu and training launcher
```

## Known limitations

- The native trainer and PyTorch model have separate tok_emb and lm_head; checkpoint loading copies the native embedding into both. Parameter count differs slightly between the two implementations.
- Sparse top-2 routing uses dynamic expert batches and disables CUDA Graphs. The SM120 grouped expert GEMM path is unavailable in the local build.
- NVFP4/FP8 caches accelerate GEMMs only; master weights, optimizer moments, and checkpoints stay FP32.
- A low training loss does not guarantee useful language generation. Inspect generated samples after training and after SFT.
- No top-level LICENSE file is present. Verify repository licensing before publishing.

## Correctness checks

```bat
python tests/test_aux_free_and_relu2.py
```

Verified with `JARVIS_NVFP4=1 JARVIS_NVFP4_BWD=1` (`4.4562 -> 4.2450 -> 4.1551`, `26,469 tok/s` at `B=4, T=512, accum=4`) and `JARVIS_FP8=1 JARVIS_FP8_BWD=1` (`4.1491`, `26,333 tok/s`). Note: `tests/test_correctness_gate.py` is not present in the repo.
