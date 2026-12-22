// =============================================================================
// vram_formats.h — Committed S2 State Format (int8_blk256 + int16_sr + bf16)
// =============================================================================
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>

using bf16 = __nv_bfloat16;

static constexpr float kInt16MaxVal = 1.5f;
static constexpr float kInt16Scale  = kInt16MaxVal / 32767.0f;
static constexpr float kInt16InvS   = 32767.0f / kInt16MaxVal;

struct WeightMasterBuf {
    int16_t* ptr = nullptr;
    size_t   n   = 0;
};

struct OptStateBuf {
    uint8_t* m_q     = nullptr;
    uint8_t* v_q     = nullptr;
    float*   m_scale = nullptr;
    float*   v_scale = nullptr;
    size_t   n       = 0;
};

struct VramFormatBytes {
    size_t opt_bytes        = 0;
    size_t w_master_bytes   = 0;
    size_t w_active_bf16    = 0;
    size_t grad_bytes       = 0;
    size_t trainable_params = 0;
};

void init_vram_format_codebooks();

size_t alloc_weight_master(WeightMasterBuf& w, size_t n);
void   free_weight_master(WeightMasterBuf& w);
void   upload_weight_master_fp32(const WeightMasterBuf& w, const float* host_src, size_t n, cudaStream_t s);
void   download_weight_master_fp32(const WeightMasterBuf& w, float* host_dst, size_t n, cudaStream_t s);

size_t alloc_opt_state(OptStateBuf& o, size_t n);
void   free_opt_state(OptStateBuf& o);
void   upload_opt_state_fp32(const OptStateBuf& o, const float* host_m, const float* host_v, size_t n, cudaStream_t s);
void   download_opt_state_fp32(const OptStateBuf& o, float* host_m, float* host_v, size_t n, cudaStream_t s);

// Ternary AbsMean, direct int16_sr -> BF16 scratch unpack, and STE mask+norm
void launch_wfmt_abs_mean(const WeightMasterBuf& w, float* alpha, int N, cudaStream_t s);
void launch_wfmt_ternary_quantize(const WeightMasterBuf& w, const float* alpha, bf16* W_bf16, int N, cudaStream_t s);
void launch_wfmt_ternary_quantize_ptr(const int16_t* ptr, const float* alpha, bf16* W_bf16, int N, cudaStream_t s);
void launch_wfmt_ternary_ste_mask_norm_sq(
    const WeightMasterBuf& w, const float* alpha,
    bf16* grad_bf16, float* grad_norm_sq, int N, cudaStream_t s);
void launch_wfmt_to_bf16(const WeightMasterBuf& w, bf16* dst, int N, cudaStream_t s);

// S2 AdamW update (p_bf16 optional; nullptr skips redundant w_bf16 writes!)
void launch_opt_update(
    const WeightMasterBuf& w, bf16* p_bf16, const OptStateBuf& opt,
    const bf16* grad_bf16,
    float beta1, float beta2, float eps, float weight_decay,
    const float* d_bc1, const float* d_bc2, const float* d_clip_coef, const float* d_lr,
    const int* d_step_count, uint32_t tensor_id,
    int N, cudaStream_t s, float* abs_mean_out = nullptr);

void launch_opt_update_fp32_master(
    float* p_fp32, bf16* p_bf16, const OptStateBuf& opt,
    const bf16* grad_bf16,
    float beta1, float beta2, float eps, float weight_decay,
    const float* d_bc1, const float* d_bc2, const float* d_clip_coef, const float* d_lr,
    int N, cudaStream_t s);

void launch_ternary_dist_stats(
    const WeightMasterBuf& w, const float* alpha, int N,
    unsigned long long* counts3, int* nonfinite_flag, cudaStream_t s);
