// =============================================================================
// moe.h — Sparse Top-2 MoE Routing, Dispatch, ReLU² & DeepSeek-V3 Bias Update
// =============================================================================
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>

// Gumbel-STE Top-2 gating with unconditional WSD cooldown noise annealing (20% tail)
void launch_top2_gating_count(
    const __nv_bfloat16* logits, float* probs,
    int* topk_idx, float* topk_gates, int* expert_counts,
    int NT, int E, float noise_std, const int* step, int noise_seed,
    const float* expert_biases, cudaStream_t s,
    int sched_mode, int decay_steps, int lr_step_offset
);

// DeepSeek-V3 aux-free dynamic bias update (accum-summed counts, freeze in 20% WSD cooldown)
void launch_update_expert_biases_accum(
    float* expert_biases, const int* expert_counts_cache, int layer_idx, int L,
    int accum_steps, int NT, int K, int E, float gamma,
    const int* step, int sched_mode, int decay_steps, int lr_step_offset,
    cudaStream_t s
);

void launch_expert_offsets(const int* counts, int* offsets, int E, cudaStream_t s);
void launch_zero_expert_tails(
    __nv_bfloat16* buf, const int* counts, const int* offsets, int E, int dim, cudaStream_t s
);

void launch_sparse_dispatch(
    const __nv_bfloat16* x, const int* topk_idx,
    __nv_bfloat16* dispatch_x, int* route_pos, int* route_write,
    const int* offsets, int NT, int K, int E, int C, cudaStream_t s
);

void launch_sparse_dispatch_cached(
    const __nv_bfloat16* x, const int* topk_idx, const int* route_pos,
    __nv_bfloat16* dispatch_x, const int* offsets,
    int NT, int K, int C, cudaStream_t s
);

void launch_sparse_combine_fwd(
    const __nv_bfloat16* expert_out, const __nv_bfloat16* x_residual,
    const int* topk_idx, const int* route_pos, const int* offsets,
    const float* topk_gates, __nv_bfloat16* moe_out,
    int NT, int K, int C, cudaStream_t s
);

void launch_sparse_input_grad_combine(
    const __nv_bfloat16* route_dx, const int* topk_idx, const int* route_pos,
    const int* offsets, __nv_bfloat16* dx, int NT, int K, int C, cudaStream_t s
);

void launch_sparse_combine_bwd(
    const __nv_bfloat16* dm, const __nv_bfloat16* expert_out,
    const int* topk_idx, const int* route_pos, const int* offsets, const float* topk_gates,
    __nv_bfloat16* dy, float* dg, int NT, int K, int C, cudaStream_t s
);

// Squared ReLU (ReLU² = max(0, x)²) fallback when rows_pad < 64
void launch_relu2_fwd_stash(
    const __nv_bfloat16* h1_in,
    __nv_bfloat16*       stash,
    __nv_bfloat16*       h1_out,
    int N, cudaStream_t s
);

void launch_relu2_bwd(
    const __nv_bfloat16* x_pre, const __nv_bfloat16* grad_out,
    __nv_bfloat16* grad_x, int N, cudaStream_t s
);
