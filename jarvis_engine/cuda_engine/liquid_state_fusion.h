// =============================================================================
// liquid_state_fusion.h — LSF SNN Membrane Dynamics & Reflective Penalty
// =============================================================================
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>

void launch_compute_lsf_alpha(
    const __nv_bfloat16* M,
    float var_scale, float alpha_min, float alpha_max,
    float* alpha_out,
    int NT, int C, cudaStream_t s,
    const float* d_var_scale = nullptr
);

void launch_lsf_fwd(
    const __nv_bfloat16* M,
    const float*         alpha,
    __nv_bfloat16*       H_io,
    __nv_bfloat16*       H_out,
    int B, int T, int C, cudaStream_t s
);

void launch_lsf_bwd(
    const __nv_bfloat16* grad_H_out,
    const __nv_bfloat16* M,
    const __nv_bfloat16* H_out,
    const float*         alpha,
    __nv_bfloat16*       grad_M,
    float*               grad_alpha_acc,
    int B, int T, int C, cudaStream_t s
);

void launch_lsf_alpha_bwd(
    const __nv_bfloat16* M, const float* alpha_stats, const float* grad_alpha,
    __nv_bfloat16* grad_M, float var_scale, float alpha_min, float alpha_max,
    int NT, int C, cudaStream_t s,
    const float* d_var_scale = nullptr,
    float* d_vscale_acc = nullptr
);

void launch_reflective_penalty(
    const __nv_bfloat16* M,
    float*       mu_running,
    float*       l_reflect,
    float*       scratch,
    float lambda, float tau_max, float ema_decay,
    int NT, int C, cudaStream_t s
);

void launch_reflective_penalty_bwd(
    const __nv_bfloat16* M,
    float* mu_running,
    float* scratch,
    __nv_bfloat16* grad_M,
    float lambda, float tau_max, float ema_decay,
    int NT, int C, cudaStream_t s
);
