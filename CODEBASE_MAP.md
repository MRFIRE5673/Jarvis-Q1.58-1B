# CODEBASE_MAP.md — Jarvis-Q1.58 Workspace Map

Production path (committed, zero 0/1 feature flags): **SM120a NVFP4 (`VEC16_UE4M3`) fwd+bwd + fused ReLU² W2 + FP8 LM head + S2 (`int8_blk256` AdamW + `int16_sr` master + `bf16` grads) + unfrozen scalars + DeepSeek-V3 MoE v3**.
Default recipe (`start.bat` / `train_cuda.py`): `E=4, B=16, T=512, accum=2, LR=6e-4, beta2=0.95, wd=0.1, warmup=3%, sched=wsd` (runtime knobs only: `B/T/E/accum/steps/LR/JARVIS_FREEZE_BACKBONE/dataset/ckpt`).

## Root Files
| File | Role |
| :--- | :--- |
| `architecture.md` | Model architecture, tied/untied parameter counts, S2 precision specs, and canonical production config |
| `CODEBASE_MAP.md` | This directory map of all remaining source, test, benchmark, and archive files |
| `Dockerfile` | Container build specification for Linux/CUDA deployment |
| `inspect_ckpt.py` | Small helper printing step header and metadata fields from an optional CLI checkpoint path (defaults to `data/jarvis_cuda.ckpt`, exits cleanly if missing) |
| `jarvis papers.md` | Reference notes on BitNet b1.58, linear attention, MoE, and LSF research papers |
| `README.md` | Project overview and quickstart guide (note: original overview; see `architecture.md` for latest S2 metrics) |
| `requirements.txt` | Python package dependency list |
| `start.bat` | Windows launcher menu with committed zero-flag defaults + `JARVIS_FREEZE_BACKBONE` runtime knob and MSVC 14.44 rebuild command |
| `start.sh` | Linux/shell launcher equivalent for training, evaluation, and engine builds |

## Native CUDA Production Engine (`jarvis_engine/cuda_engine/`)
| File | Role |
| :--- | :--- |
| `__init__.py` | Python loader importing compiled `native_cuda_engine` extension and exposing `_ENGINE_AVAILABLE` |
| `attention.cu` / `attention.h` | Legacy unused ELU+1+RoPE attention kernels (still compiled by `setup.py`; active path is `core_kernels.cu`) |
| `backward.cu` | Legacy unused backward helper kernels (still compiled by `setup.py`) |
| `bindings.cpp` | PyBind11 bindings (`init` w/ `freeze_backbone`, `train_step`, `eval_loss`, `load_ternary_exact_bf16`, `lsf_vscale.{l}`, diagnostics, decode) |
| `build_engine.py` | Build wrapper invoking `setup.py` with CUDA/PyTorch version diagnostics |
| `core_kernels.cu` | Core training kernels: embedding fwd/bwd, persistent 192-CTA `rmsnorm_bwd_u4_k`, chunked linear attn (`RoPE(ELU+1)`) + `cw64_d_gamma_k`, router bwd (`E<=16`), 2-pass online XEnt |
| `cublaslt_engine.cu` / `cublaslt_engine.h` | Unconditional SM120a cuBLASLt NVFP4 (`VEC16_UE4M3`) unified-cache GEMMs w/ fused ReLU² W2 + `skip_dw`, FP8 E4M3/E5M2 LM head, and BF16 fallback |
| `cuda_engine.cpp` / `cuda_engine.h` | Unconditional S2 + sparse MoE allocation/free (`freeze_backbone` skips backbone opt/grad/act_T alloc), `refl_scratch`, `d_lsf_vscale` |
| `cuda_engine_kernels.cu` | 128-bit BF16 vectorized elementwise, residual, online XEnt, grad-norm, and null-safe `combine_aux_loss` kernels |
| `decode.cu` / `decode.h` | Single-token autoregressive inference engine (`O(1)` recurrent states, unconditional ReLU², hardcoded `E=4` dense loop + `var_scale=1.0`) |
| `full_engine.cu` / `full_engine.h` | Committed zero-flag training orchestrator (fwd, recomputed bwd, S2 AdamW, unfrozen scalars, DeepSeek-V3 bias update, `freeze_backbone` checkpoint I/O) |
| `liquid_state_fusion.cu` / `liquid_state_fusion.h` | Variance-gated dynamic decay `alpha`, temporal EMA membrane fwd/bwd, `d_lsf_vscale`, and per-workspace `refl_scratch` reflective penalty |
| `moe.cu` / `moe.h` | Gumbel-STE Top-2 gating (`E<=16`) w/ unconditional 20% WSD noise anneal, compact `rows_pad=32` dispatch, accum-summed DeepSeek-V3 bias update, ReLU² fallback |
| `optimizer.cu` / `optimizer.h` | Device-side bias correction, grad clipping, WSD/cosine LR scheduler, `launch_adamw_fp32_small` (`wd=0.0`), and `launch_grad_norm_sq_f32` |
| `runtime.cu` / `runtime.h` | CUDA device setup, stream, committed 24 MB L2 persisting window |
| `setup.py` | `setuptools`/`CUDAExtension` build script targeting `sm_120a` (14 source files; `ternary.cu` removed) |
| `vram_codebooks.h` | Exact 256-entry signed (`m`) and unsigned (`v`) dynamic exponent codebooks for `int8_blk256` |
| `vram_formats.cu` / `vram_formats.h` | Committed S2 kernels (`int8_blk256` AdamW + `int16_sr` Philox-4x32-10 master + `opt_int8_blk256_fp32_master_kernel`) & FP32 checkpoint round-trip |
| `native_cuda_engine.cp314-win_amd64.pyd` | Compiled SM120a Windows Python extension binary |

## Python Engine, Tooling & Reference Optimizers (`jarvis_engine/`)
| File | Role |
| :--- | :--- |
| `bench_engine.py` | Quick native-engine benchmark helper invoked by `start.bat`/`start.sh` option 3 |
| `evaluate_jarvis.py` | Prompt generation and held-out perplexity/loss evaluation script |
| `export_2bit.py` | Exports FP32 checkpoints to `JT2B` v1 (packed 2-bit ternary + FP8 E4M3 `tok_emb`) with 32-batch drift verification |
| `jarvis_agent.py` | Interactive CLI chat/agent wrapper using the trained checkpoint |
| `jarvis_model.py` | PyTorch reference implementation of the full Jarvis-Q1.58 architecture |
| `prepare_data.py` | Streaming dataset builder producing tokenized `.npy` corpora and `.meta` sidecars |
| `prepare_sft_data.py` | Response-masked instruction/code SFT dataset and holdout builder |
| `tokenizer.py` | GPT-2 BPE (`tiktoken`) tokenizer wrapper |
| `train_cuda.py` | Zero-flag native training script exposing only runtime knobs (`B/T/E/accum/tokens/LR/JARVIS_FREEZE_BACKBONE/data/mask/ckpt/thermal`) |
| `upcycle_moe.py` | Generalized sparse MoE upcycling utility (`upcycle_moe`: `E=4 -> E=8/12/16`, `sigma=0.01*alpha`, `1/k` router scaling, scaled Adam moments) |
| `optimizers/__init__.py` | Factory for PyTorch reference AdamW and Hybrid Muon+AdamW optimizers |
| `optimizers/hybrid.py` | PyTorch Hybrid Muon + AdamW optimizer implementation |
| `optimizers/muon.py` | PyTorch Muon optimizer with Newton-Schulz-5 orthogonalization |
| `optimizers/parameter_groups.py` | Parameter classification helper for Muon vs AdamW groups |
| `utils/__init__.py` | Package marker for PyTorch reference utilities |
| `utils/moe_router.py` | PyTorch reference sparse Top-K router and aux-loss-free bias controller |
| `utils/ternary_ops.py` | PyTorch reference BitNet b1.58 AbsMean ternary quantization and STE ops |

## Benchmarks, Tests & Winning Experiment Archive
| File | Role |
| :--- | :--- |
| `benchmarks/run_ablation_ladder.py` | Controlled 5M-token ablation runner (`R0..R6b` ladder + `I1..I4` isolated checks w/ held-out `eval32` & scalar diagnostics) |
| `benchmarks/run_industry_sweep.py` | Controlled 5M-token AdamW/BitNet LR, WSD schedule, and 32k-batch sweep runner |
| `benchmarks/run_s2_scaling.py` | Controlled 1,000-step S2 scaling sweep (`T=1024`, `B=16`, `LR=3e-5`, `E=8`, upcycling) |
| `benchmarks/s2_scaling/*.json` | Saved JSON results (`6` runs) from the S2 scaling and MoE upcycling sweep |
| `tests/test_aux_free_and_relu2.py` | Verification suite for aux-free dynamic router bias, ReLU2 sparsity, and optional native CUDA smoke test |
| `tests/test_sft_fast_loop.py` | Verification suite for response-masked SFT convergence and 4->24 progressive layer stacking |
| `successful_experiments/full_ablation_flag_snapshot/*` | Preserved 31-file snapshot of the multi-flag codebase (`cuda_engine/`, `train_cuda.py`, `start.bat`) prior to flag removal |
| `successful_experiments/s2_int8_int16sr_nvfp4/*` | Preserved archive of the original S2 A/B winner (`vram_formats.*`, `vram_codebooks.h`, baseline/S2 JSONs, `README.md`) |
| `successful_experiments/v7_s2_wsd_baseline/*` | Pre-ablation read-only backup of the 29 `jarvis_engine/cuda_engine/` source files (`R0` baseline) |

## Archived Legacy Extensions (`legacy_extensions/`)
| Directory | Role |
| :--- | :--- |
| `legacy_extensions/associative_attention_cuda/` | Superseded standalone `O(N)` associative linear attention PyTorch/CUDA extension |
| `legacy_extensions/liquid_fusion_cuda/` | Superseded standalone Liquid State Fusion PyTorch/CUDA extension |
| `legacy_extensions/sparse_model_cuda/` | Superseded standalone sparse MoE PyTorch/CUDA extension |

## Local Data (`data/`, ignored from code diffs)
| File | Role |
| :--- | :--- |
| `data/jarvis_e4_2bit.jt2b` | Packed 2-bit ternary + FP8 embedding export (`E=4`, step `1000`, `177.95 MB`) |
| `data/jarvis_e8_warm500_2bit.jt2b` | Packed 2-bit ternary + FP8 embedding export (`E=8`, step `1500`, `279.01 MB`) |
| `data/train_tokens_100m_en.npy` / `.meta` | 100M-token FineWeb-Edu uint16 corpus used for controlled sweeps (`200 MB`) |
