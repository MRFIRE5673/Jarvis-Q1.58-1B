// =============================================================================
// liquid_state_fusion.h / liquid_state_fusion.cu — LSF SNN Membrane Dynamics
// =============================================================================
// Architecture (architecture.md §4.4):
//   H_t = α_dyn · H_{t-1} + (1 - α_dyn) · M_t   [EMA membrane update]
//   α_dyn = α_min + (α_max - α_min) · σ(-scale · Var(M))
//   Membrane state H persists across token positions (temporal memory).
//
// Implementation (RTX 5070):
//   alpha computation: two-stage reduction for global mean/var of M[NT, C]
//   EMA forward: serial T-step scan per (b, dim_block) pair
//     → cannot be parallelized across T (causal dependency)
//     → parallelized across batch B and C dimension blocks
//   EMA backward: BPTT reversed scan (reversed T, same structure)
// =============================================================================
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>

void launch_compute_lsf_alpha(
    const __nv_bfloat16* M,  // [NT, C]
    float var_scale, float alpha_min, float alpha_max,
    float* alpha_out,         // alpha, global mean, and reduction scratch
    int NT, int C, cudaStream_t s,
    const float* d_var_scale = nullptr
);

void launch_finish_lsf_alpha(
    float* alpha_out, float var_scale, float alpha_min, float alpha_max,
    int NT, int C, int grid_blocks, cudaStream_t s,
    const float* d_var_scale = nullptr
);

// Forward: H_t = α·H_{t-1} + (1-α)·M_t  (serial scan over T)
// H_io [B, C]: initial membrane state (updated in-place to H_T)
// H_out [B, T, C]: all per-token membrane states (needed for backward)
void launch_lsf_fwd(
    const __nv_bfloat16* M,   // [B, T, C] = moe_out reshaped
    const float*          alpha,
    __nv_bfloat16*        H_io,  // [B, C] membrane (updated in-place)
    __nv_bfloat16*        H_out, // [B, T, C] all states for backward
    int B, int T, int C, cudaStream_t s,
    bool use_vec8 = false,
    const __nv_bfloat16* x_res = nullptr // optional fused H_out = x_res + H_t
);

// Backward: BPTT through EMA scan (reversed T)
void launch_lsf_bwd(
    const __nv_bfloat16* grad_H_out, // [B, T, C] upstream grad
    const __nv_bfloat16* M,          // [B, T, C] saved input
    const __nv_bfloat16* H_out,      // [B, T, C] saved forward states
    const float*          alpha,
    __nv_bfloat16*        grad_M,    // [B, T, C] output
    float*                grad_alpha_acc, // [1] FP32 accumulate d_alpha
    int B, int T, int C, cudaStream_t s,
    bool use_vec8 = false
);

void launch_lsf_alpha_bwd(
    const __nv_bfloat16* M, const float* alpha_stats, const float* grad_alpha,
    __nv_bfloat16* grad_M, float var_scale, float alpha_min, float alpha_max,
    int NT, int C, cudaStream_t s,
    const float* d_var_scale = nullptr,
    float* d_vscale_acc = nullptr
);

// Reflective regularization penalty (architecture.md §4.5)
void launch_reflective_penalty(
    const __nv_bfloat16* M,     // [NT, C] hidden activations for stats
    float*       mu_running,     // [1] EMA target, updated by backward
    float*       l_reflect,      // [1] output loss
    float*       scratch,        // [kReflScratchFloats] per-workspace device scratch
    float lambda, float tau_max, float ema_decay,
    int NT, int C, cudaStream_t s
);

void launch_reflective_penalty_bwd(
    const __nv_bfloat16* M,     // [NT, C] hidden activations
    float* mu_running,          // [1] updated once after the gradient is computed
    float* scratch,             // [kReflScratchFloats] per-workspace device scratch
    __nv_bfloat16* grad_M,      // [NT, C] gradient accumulator, updated in-place
    float lambda, float tau_max, float ema_decay,
    int NT, int C, cudaStream_t s
);
