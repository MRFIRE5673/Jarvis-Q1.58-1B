// =============================================================================
// moe.h / moe.cu — Sparse MoE Kernels
// =============================================================================
// Architecture (architecture.md §4.3):
//   E=4 experts, K=2 Top-2 routing (LOCKED)
//   Router: x·W_router + N(0,σ²) → softmax → top-2 → normalize gate weights
//   Load balance loss: α_bal × E × Σ f_i × P_i
//   Expert FFN: W2(GELU(W1·x))  where W1:[hi,C] W2:[C,hi]  hi=2048
//
// Kernel optimization notes (RTX 5070 / 672 GB/s GDDR7):
//   Top-2 gating (E=4): fully unrolled in registers — no SMEM needed
//   Dispatch gather: vec8 uint4 (8×BF16 = 128-bit) — memory-bound, max BW
//   In-place GELU fwd: vec8 — memory-bound at W1 output buffer
//   GELU backward: SCALAR — transcendental chain (tanh + sech²) kills ILP if vec8
//   Scatter-combine: sorted by expert to enable coalesced writes per expert
// =============================================================================
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>

// Top-K gating: logits[NT,E] → probs[NT,E], topk_idx[NT,K], topk_gates[NT,K]
void launch_top2_gating(
    const __nv_bfloat16* logits, float* probs,
    int* topk_idx, float* topk_gates,
    int NT, int E, float noise_std, const int* step, int noise_seed,
    const float* expert_biases, cudaStream_t s
);

void launch_top2_gating_count(
    const __nv_bfloat16* logits, float* probs,
    int* topk_idx, float* topk_gates, int* expert_counts,
    int NT, int E, float noise_std, const int* step, int noise_seed,
    const float* expert_biases, cudaStream_t s,
    int anneal_noise = 0, int sched_mode = 0, int decay_steps = 0, int lr_step_offset = 0
);

// Dynamic router bias update (DeepSeek-V3 Auxiliary-Loss-Free load balancing)
void launch_update_expert_biases(
    float* expert_biases, const int* expert_counts,
    int NT, int K, int E, float gamma, cudaStream_t s
);

void launch_update_expert_biases_accum(
    float* expert_biases, const int* expert_counts_cache, int layer_idx, int L,
    int accum_steps, int NT, int K, int E, float gamma,
    const int* step, int sched_mode, int decay_steps, int lr_step_offset,
    cudaStream_t s
);

void launch_expert_offsets(const int* counts, int* offsets, int E, cudaStream_t s);
void launch_expert_offsets_fixed(int* offsets, int E, int cap_pad, cudaStream_t s);
void launch_zero_expert_tails(
    __nv_bfloat16* buf, const int* counts, const int* offsets, int E, int dim, cudaStream_t s
);
void launch_zero_expert_tails_cap(
    __nv_bfloat16* buf, const int* counts, const int* offsets, int E, int cap_pad, int dim, cudaStream_t s
);

// Dispatch gather: x[NT,C] + topk_idx[NT,K] → dispatch_x[NTK,C]
void launch_dispatch_gather(
    const __nv_bfloat16* x, const int* topk_idx,
    __nv_bfloat16* dispatch_x,
    int NT, int K, int C, cudaStream_t s
);

// Sparse top-2 dispatch into compact expert-major segments. route_pos records
// each route's local slot; offsets gives the segment start for each expert.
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

// Fused sparse combine + LSF mean/sum_sq partial reduction (eliminates reading moe_out back!)
void launch_sparse_combine_lsf_stats_fwd(
    const __nv_bfloat16* expert_out,
    const int* topk_idx, const int* route_pos, const int* offsets,
    const float* topk_gates, __nv_bfloat16* moe_out, float* lsf_alpha_scratch,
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

// In-place GELU forward: x[NTK,hi] → x (overwritten)
void launch_gelu_fwd_inplace(
    __nv_bfloat16* x, int N, cudaStream_t s
);

// Fused GELU forward + stash write: h1_in → (stash=pre-GELU copy, h1_out=GELU)
// Eliminates a D2D memcpy per layer (16 MB saved per layer)
void launch_gelu_fwd_stash(
    const __nv_bfloat16* h1_in,
    __nv_bfloat16*       stash,
    __nv_bfloat16*       h1_out,
    int N, cudaStream_t s
);

// GELU backward: x_pre[NTK,hi], grad_out[NTK,hi] → grad_x[NTK,hi]
// SCALAR — do not vectorize (transcendental ILP constraint)
void launch_gelu_bwd(
    const __nv_bfloat16* x_pre, const __nv_bfloat16* grad_out,
    __nv_bfloat16* grad_x, int N, cudaStream_t s
);

// Squared ReLU (ReLU² = max(0, x)²) — BitNet 2B4T / Primer
// Forward: vec8 (no transcendental functions), ~70-90% natural activation sparsity
void launch_relu2_fwd_inplace(
    __nv_bfloat16* x, int N, cudaStream_t s
);

void launch_relu2_fwd_stash(
    const __nv_bfloat16* h1_in,
    __nv_bfloat16*       stash,
    __nv_bfloat16*       h1_out,
    int N, cudaStream_t s
);

// Squared ReLU backward: grad_x = (x > 0) ? (2 * x * grad_out) : 0
// Full vec8 vectorized — zero transcendental instructions, max memory bandwidth
void launch_relu2_bwd(
    const __nv_bfloat16* x_pre, const __nv_bfloat16* grad_out,
    __nv_bfloat16* grad_x, int N, cudaStream_t s
);

// Scatter-combine: expert_out[NTK,C] + topk_idx/gates → moe_out[NT,C]
// Adds residual x (moe_out = sum(gate * expert_out) + x_residual)
void launch_scatter_combine(
    const __nv_bfloat16* expert_out,
    const __nv_bfloat16* x_residual,
    const int*   topk_idx,
    const float* topk_gates,
    __nv_bfloat16* moe_out,
    int NT, int K, int C, cudaStream_t s
);

// Load balance loss: probs[NT,E], topk_idx[NT,K] → l_balance[1]
void launch_load_balance_loss(
    const float* probs, const int* topk_idx,
    float* l_balance,
    float alpha_bal, int NT, int E, cudaStream_t s
);

void launch_accumulate_load_balance_loss(
    const float* probs, const int* topk_idx, float* l_balance,
    float alpha_bal, int NT, int E, cudaStream_t s
);

void launch_load_balance_grad(
    const float* probs, const int* topk_idx, __nv_bfloat16* dlogits,
    float alpha_bal, int NT, int E, cudaStream_t s
);
