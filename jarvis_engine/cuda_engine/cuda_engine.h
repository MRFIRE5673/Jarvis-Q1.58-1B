// =============================================================================
// cuda_engine.h — Jarvis-Q1.58 Native CUDA Engine Core Types
// =============================================================================
// Committed Production Architecture:
//   L=24 layers, C=1024, H=16 heads, D=64, E=4 primary (supports 2..16), K=2, hi=2048
//   V=50257, Vpad=50304, default B=16, T=512, accum=2, LR=6e-4, WSD (3% warmup)
//   NVFP4 fwd+bwd (VEC16_UE4M3) + FP8 LM Head + fused ReLU² W2 quantizers
//   Zero redundant w_bf16 buffer: int16_sr unpacks directly into NVFP4/FP8 caches
//   S2 state: int8_blk256 AdamW + int16_sr master weights + bf16 persistent grads
//   Checkpoints persist lsf_vscale[L] and expert_biases[L, E]
//   Lightweight inference-only JT2B mode skips all training allocs (<400 MiB E=4)
// =============================================================================
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <cstdio>

#include "runtime.h"
#include "vram_formats.h"

using bf16 = __nv_bfloat16;

static constexpr int kLsfReduceBlocks = 128;
static constexpr int kLsfAlphaStatsOffset = 2;
static constexpr int kLsfAlphaSqOffset = kLsfAlphaStatsOffset + kLsfReduceBlocks;
static constexpr int kLsfAlphaGradOffset = kLsfAlphaSqOffset + kLsfReduceBlocks;
static constexpr int kLsfAlphaVarOffset = kLsfAlphaGradOffset + 1;
static constexpr int kLsfAlphaVscaleGradOffset = kLsfAlphaVarOffset + 1;
static constexpr int kLsfAlphaWorkspaceFloats = kLsfAlphaVscaleGradOffset + 1;
static constexpr int kReflReduceBlocks = 128;
static constexpr int kReflScratchFloats = kReflReduceBlocks * 2 + 3;

struct JarvisConfig {
    int n_layers      = 24;
    int d_model       = 1024;    // C
    int n_heads       = 16;      // H
    int head_dim      = 64;      // D = C / H
    int n_experts     = 4;       // E (primary=4, supports 2..16)
    int top_k         = 2;       // K (locked Top-2)
    int expert_hidden = 2048;    // hi
    int vocab_size    = 50257;
    int vocab_padded  = 50304;

    int batch_size    = 16;
    int seq_len       = 512;
    int accum_steps   = 2;

    float lr             = 6e-4f;
    float beta1          = 0.90f;
    float beta2          = 0.95f;
    float eps            = 1e-8f;
    float weight_decay   = 0.1f;
    float grad_clip      = 1.0f;
    int   warmup_steps   = 30;
    int   decay_steps    = 10000;
    int   lr_step_offset = 0;
    float min_lr_ratio   = 0.1f;
    int   sched_mode     = 1;     // WSD: 80% flat peak + 20% cosine cooldown
    int   no_decay_1d    = 1;
    float router_noise   = 0.1f;

    float balance_alpha   = 0.0f;
    float reflect_lambda  = 0.01f;
    float reflect_tau_max = 1.0f;

    float lsf_alpha_min = 0.1f;
    float lsf_alpha_max = 0.99f;
    float lsf_var_scale = 1.0f;

    int chunk_size      = 64;
    int freeze_backbone = 0;
    int device          = 0;

    int NT()  const { return batch_size * seq_len; }
    int NTK() const { return NT() * top_k; }
};

// No redundant w_bf16 copies for tok_emb, qkv, out, expert_w1, expert_w2!
struct JarvisParams {
    bf16*  final_norm_w      = nullptr;  // [C] BF16 (2 KB)
    float* final_norm_w_fp32 = nullptr;  // [C] FP32 master

    bf16** router_w = nullptr;           // [L] -> [E, C] BF16 (tiny, used by BF16 router GEMM)

    bf16**  norm1_w    = nullptr;
    bf16**  norm2_w    = nullptr;
    float** norm1_fp32 = nullptr;
    float** norm2_fp32 = nullptr;
    float** norm1_m    = nullptr;  float** norm1_v = nullptr;
    float** norm2_m    = nullptr;  float** norm2_v = nullptr;
    float** gamma_raw  = nullptr;
    float** gamma_m    = nullptr;  float** gamma_v = nullptr;
    float** lsf_vscale = nullptr;
    float** lsf_vm     = nullptr;  float** lsf_vv  = nullptr;

    VramFormatBytes  vf_bytes;
    WeightMasterBuf  tok_emb_wm;
    OptStateBuf      tok_emb_opt;
    OptStateBuf      final_norm_opt;
    WeightMasterBuf* qkv_wm     = nullptr;
    WeightMasterBuf* out_wm     = nullptr;
    WeightMasterBuf* exp_w1_wm  = nullptr;
    WeightMasterBuf* exp_w2_wm  = nullptr;
    WeightMasterBuf* router_wm  = nullptr;
    OptStateBuf*     qkv_opt    = nullptr;
    OptStateBuf*     out_opt    = nullptr;
    OptStateBuf*     exp_w1_opt = nullptr;
    OptStateBuf*     exp_w2_opt = nullptr;
    OptStateBuf*     router_opt = nullptr;
};

struct JarvisWorkspace {
    int*           token_ids           = nullptr;
    unsigned char* target_mask         = nullptr;
    bool           use_target_mask     = false;
    int            active_target_count = 0;

    bf16*  tok_emb_out          = nullptr;
    bf16*  layer_x              = nullptr;
    bf16*  layer_x2             = nullptr;
    bf16*  norm1_out            = nullptr;
    bf16*  qkv_out              = nullptr;
    bf16*  q_buf                = nullptr;
    bf16*  k_buf                = nullptr;
    bf16*  v_buf                = nullptr;
    bf16*  attn_state           = nullptr;
    bf16*  attn_out             = nullptr;
    bf16*  norm2_out            = nullptr;
    bf16*  router_logits        = nullptr;
    float* router_probs         = nullptr;
    int*   topk_idx             = nullptr;
    float* topk_gates           = nullptr;
    int*   route_pos            = nullptr;
    int*   expert_counts        = nullptr;
    int*   expert_offsets       = nullptr;
    int*   route_write          = nullptr;
    float* expert_biases        = nullptr;  // [L, E] DeepSeek-V3 aux-free biases (persisted!)
    float* route_probs_cache    = nullptr;
    int*   topk_idx_cache       = nullptr;
    float* topk_gates_cache     = nullptr;
    int*   route_pos_cache      = nullptr;
    int*   expert_counts_cache  = nullptr;
    int*   expert_offsets_cache = nullptr;
    bf16*  dispatch_x           = nullptr;
    bf16*  layer_h1             = nullptr;
    bf16*  expert_out           = nullptr;
    bf16*  moe_out              = nullptr;
    float* lsf_alpha            = nullptr;
    bf16*  lsf_h                = nullptr;
    bf16*  lsf_out              = nullptr;

    bf16*  logits = nullptr;
    float* loss   = nullptr;

    bf16* stash_x  = nullptr;
    bf16* stash_h1 = nullptr;

    // Tiny single-matrix BF16 unpack scratch (6 MiB) for rare rows_pad < 64 BF16 fallback
    bf16* w_tmp_bf16 = nullptr;

    uint8_t* act_norm1_q8_T = nullptr;
    uint8_t* act_attn_q8_T  = nullptr;
    uint8_t* act_exp_q8_T   = nullptr;
    uint8_t* act_h1_q8_T    = nullptr;
    float*   act_inv        = nullptr;

    bf16*  d_x            = nullptr;
    bf16*  d_norm1        = nullptr;
    bf16*  d_qkv          = nullptr;
    bf16*  d_attn_out     = nullptr;
    bf16*  d_norm2        = nullptr;
    bf16*  d_moe          = nullptr;
    bf16*  d_dispatch     = nullptr;
    bf16*  d_h1           = nullptr;
    size_t d_h1_elems     = 0;
    float* dg             = nullptr;
    bf16*  d_rlogits      = nullptr;

    bf16**  d_qkv_w        = nullptr;
    bf16**  d_out_w        = nullptr;
    bf16**  d_exp_w1       = nullptr;
    bf16**  d_exp_w2       = nullptr;
    bf16**  d_router_w     = nullptr;
    float** d_norm1_f      = nullptr;
    float** d_norm2_f      = nullptr;
    float** d_gamma        = nullptr;
    float** d_lsf_vscale   = nullptr;
    bf16*   d_tok_emb      = nullptr;
    bf16*   d_final_norm   = nullptr;
    float*  d_final_norm_f = nullptr;

    float* grad_norm_sq = nullptr;
    float* l_reflect    = nullptr;
    float* mu_running   = nullptr;
    float* refl_scratch = nullptr;

    int*   adam_step   = nullptr;
    float* d_bc1       = nullptr;
    float* d_bc2       = nullptr;
    float* d_clip_coef = nullptr;
    float* d_lr        = nullptr;

    VramFormatBytes vf_grad_bytes;
};

void alloc_params(JarvisParams& p, const JarvisConfig& cfg);
void free_params(JarvisParams& p, const JarvisConfig& cfg);
void alloc_workspace(JarvisWorkspace& ws, const JarvisConfig& cfg);
void free_workspace(JarvisWorkspace& ws, const JarvisConfig& cfg);
void zero_grad_buffers(JarvisWorkspace& ws, const JarvisConfig& cfg, cudaStream_t s);
