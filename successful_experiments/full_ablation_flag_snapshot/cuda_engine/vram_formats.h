// =============================================================================
// vram_formats.h — Production S2 State Formats (int8_blk256 + int16_sr + bf16)
// =============================================================================
// Environment toggles (defaulting to the winning S2 configuration):
//   JARVIS_OPT_FMT    : int8_blk256 (default) | fp32
//   JARVIS_WEIGHT_FMT : int16_sr (default)    | fp32
//   JARVIS_GRAD_FMT   : bf16 (only supported persistent gradient format)
// =============================================================================
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>

using bf16 = __nv_bfloat16;

enum OptFmt : int {
    OPT_FP32        = 0,
    OPT_INT8_BLK256 = 1,
};

enum WeightFmt : int {
    WFMT_FP32     = 0,
    WFMT_INT16_SR = 1,
};

enum GradFmt : int {
    GFMT_BF16 = 0,
};

struct VramFormatConfig {
    OptFmt    opt_fmt    = OPT_INT8_BLK256;
    WeightFmt weight_fmt = WFMT_INT16_SR;
    GradFmt   grad_fmt   = GFMT_BF16;

    bool is_default() const {
        return opt_fmt == OPT_FP32 && weight_fmt == WFMT_FP32 && grad_fmt == GFMT_BF16;
    }
};

VramFormatConfig parse_vram_format_env();
const char* opt_fmt_name(OptFmt f);
const char* weight_fmt_name(WeightFmt f);
const char* grad_fmt_name(GradFmt f);

// INT16 fixed-point latent weight mapping onto [-1.5, 1.5] (natural STE |W| <= 1.0 range)
static constexpr float kInt16MaxVal = 1.5f;
static constexpr float kInt16Scale  = kInt16MaxVal / 32767.0f;
static constexpr float kInt16InvS   = 32767.0f / kInt16MaxVal;

struct WeightMasterBuf {
    void*     ptr = nullptr; // float* (fp32) or int16_t* (int16_sr)
    WeightFmt fmt = WFMT_FP32;
    size_t    n   = 0;
};

struct OptStateBuf {
    uint8_t* m_q     = nullptr; // FP32: float*, INT8: uint8_t[N]
    uint8_t* v_q     = nullptr; // FP32: float*, INT8: uint8_t[N]
    float*   m_scale = nullptr; // INT8 blk256: N/256 FP32 absmax scales
    float*   v_scale = nullptr; // INT8 blk256: N/256 FP32 absmax scales
    OptFmt   fmt     = OPT_FP32;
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

// WeightMasterBuf lifecycle & FP32 checkpoint round-trip
size_t alloc_weight_master(WeightMasterBuf& w, WeightFmt fmt, size_t n);
void   free_weight_master(WeightMasterBuf& w);
void   upload_weight_master_fp32(const WeightMasterBuf& w, const float* host_src, size_t n, cudaStream_t s);
void   download_weight_master_fp32(const WeightMasterBuf& w, float* host_dst, size_t n, cudaStream_t s);

// OptStateBuf lifecycle & FP32 checkpoint round-trip
size_t alloc_opt_state(OptStateBuf& o, OptFmt fmt, size_t n);
void   free_opt_state(OptStateBuf& o);
void   upload_opt_state_fp32(const OptStateBuf& o, const float* host_m, const float* host_v, size_t n, cudaStream_t s);
void   download_opt_state_fp32(const OptStateBuf& o, float* host_m, float* host_v, size_t n, cudaStream_t s);

// Ternary quantization & STE gradient mask/norm for FP32 or INT16_SR master weights
void launch_wfmt_abs_mean(const WeightMasterBuf& w, float* alpha, int N, cudaStream_t s);
void launch_wfmt_ternary_quantize(const WeightMasterBuf& w, const float* alpha, bf16* W_bf16,
                                  uint8_t* W_q8, float* W_inv, int N, cudaStream_t s);
void launch_wfmt_paper_ternary_quantize(const WeightMasterBuf& w, bf16* Q, int N, cudaStream_t s);
void launch_wfmt_ternary_ste_mask_norm_sq(
    const WeightMasterBuf& w, const float* alpha, float fixed_thresh,
    bf16* grad_bf16, float* grad_norm_sq, int N, cudaStream_t s,
    float ste_clip = 1.0f, float ewgs_delta = 0.0f);
void launch_wfmt_to_bf16(const WeightMasterBuf& w, bf16* dst, int N, cudaStream_t s);

// Optimizer update (OPT_FP32 or OPT_INT8_BLK256 x WFMT_FP32 or WFMT_INT16_SR)
void launch_opt_update(
    const WeightMasterBuf& w, bf16* p_bf16, const OptStateBuf& opt,
    const bf16* grad_bf16,
    float beta1, float beta2, float eps, float weight_decay,
    const float* d_bc1, const float* d_bc2, const float* d_clip_coef, const float* d_lr,
    const int* d_step_count, uint32_t tensor_id,
    int N, cudaStream_t s, float* abs_mean_out = nullptr);

// Diagnostics: ternary {-1, 0, +1} ratio & finiteness check
void launch_ternary_dist_stats(
    const WeightMasterBuf& w, const float* alpha, int N,
    unsigned long long* counts3, int* nonfinite_flag, cudaStream_t s);
