// =============================================================================
// vram_formats.h — Low-Bit / Low-Memory Format Toggles (ab_runs/vram_formats)
// =============================================================================
// Controlled by opt-in environment variables (defaulting to exact v7 behavior):
//   JARVIS_OPT_FMT    : fp32 | int8_blk256 | int4_blk128 | lion8
//   JARVIS_WEIGHT_FMT : fp32 | bf16_sr | split24 | int16_sr
//   JARVIS_GRAD_FMT   : bf16 | fp8_e5m2 | fp8_blk16 | layer_stream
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
    OPT_INT4_BLK128 = 2,
    OPT_LION8       = 3,
};

enum WeightFmt : int {
    WFMT_FP32     = 0,
    WFMT_BF16_SR  = 1,
    WFMT_SPLIT24  = 2,
    WFMT_INT16_SR = 3,
};

enum GradFmt : int {
    GFMT_BF16         = 0,
    GFMT_FP8_E5M2     = 1,
    GFMT_FP8_BLK16    = 2,
    GFMT_LAYER_STREAM = 3,
};

struct VramFormatConfig {
    OptFmt    opt_fmt    = OPT_FP32;
    WeightFmt weight_fmt = WFMT_FP32;
    GradFmt   grad_fmt   = GFMT_BF16;

    bool is_default() const {
        return opt_fmt == OPT_FP32 && weight_fmt == WFMT_FP32 && grad_fmt == GFMT_BF16;
    }
    bool has_lowbit_grad() const {
        return grad_fmt == GFMT_FP8_E5M2 || grad_fmt == GFMT_FP8_BLK16;
    }
};

// Parse env vars (throws std::invalid_argument on unknown names).
VramFormatConfig parse_vram_format_env();
const char* opt_fmt_name(OptFmt f);
const char* weight_fmt_name(WeightFmt f);
const char* grad_fmt_name(GradFmt f);

// Constants for INT16 fixed-point latent weights mapped to [-1.5, 1.5]
static constexpr float kInt16MaxVal = 1.5f;
static constexpr float kInt16Scale  = kInt16MaxVal / 32767.0f;
static constexpr float kInt16InvS   = 32767.0f / kInt16MaxVal;

// Shared dW scratch size (covers max single expert matrix 4 MiB, max 4-expert W1/W2 16 MiB,
// lm_head chunk 4096*1024 = 8 MiB, and chunked emb_bwd 8192*1024 = 16 MiB).
static constexpr size_t kDwScratchElems = 8u * 1024u * 1024u; // 16.00 MiB in BF16
static constexpr int    kEmbChunkRows   = 4096;               // matches lm_head nc_max=4096 (8 MiB/chunk)

// ---------------------------------------------------------------------------
// Per-tensor low-bit container structs
// ---------------------------------------------------------------------------
struct WeightMasterBuf {
    void*    ptr          = nullptr; // float* (fp32), bf16* (bf16_sr / split24 hi), int16_t* (int16_sr)
    uint8_t* lo           = nullptr; // split24 lower mantissa byte (bits 15..8)
    bool     aliased_bf16 = false;   // true if ptr aliases an existing bf16 active weight
    WeightFmt fmt         = WFMT_FP32;
    size_t   n            = 0;
};

struct OptStateBuf {
    uint8_t* m_q     = nullptr; // FP32: float*, INT8/LION8: uint8_t[N], INT4: uint8_t[N/2]
    uint8_t* v_q     = nullptr; // FP32: float*, INT8: uint8_t[N], INT4: uint8_t[N/2], LION8: nullptr
    float*   m_scale = nullptr; // blk256: N/256 floats, blk128: N/128 floats
    float*   v_scale = nullptr; // blk256: N/256 floats, blk128: N/128 floats, LION8: nullptr
    OptFmt   fmt     = OPT_FP32;
    size_t   n       = 0;
};

struct GradBuf {
    uint8_t* data   = nullptr;  // FP8_E5M2/FP8_BLK16: uint8_t[N]
    uint8_t* sf     = nullptr;  // FP8_BLK16: uint8_t[N/16] (UE4M3)
    float*   g_amax = nullptr;  // per-slice FP32 amax array (1/matrix, 4/exp_layer, 13/tok_emb)
    int      n_slices = 0;
    GradFmt  fmt    = GFMT_BF16;
    size_t   n      = 0;
};

// Track allocated bytes per axis for exact reporting
struct VramFormatBytes {
    size_t opt_bytes         = 0;
    size_t w_master_bytes    = 0;
    size_t w_active_bf16     = 0;
    size_t grad_bytes        = 0;
    size_t grad_scratch      = 0;
    size_t trainable_params  = 0;
};

// ---------------------------------------------------------------------------
// Init constant codebooks on device
// ---------------------------------------------------------------------------
void init_vram_format_codebooks();

// ---------------------------------------------------------------------------
// WeightMasterBuf lifecycle & utilities
// ---------------------------------------------------------------------------
size_t alloc_weight_master(WeightMasterBuf& w, WeightFmt fmt, size_t n, bf16* alias_if_possible);
void   free_weight_master(WeightMasterBuf& w);
void   upload_weight_master_fp32(const WeightMasterBuf& w, const float* host_src, size_t n, cudaStream_t s);
void   download_weight_master_fp32(const WeightMasterBuf& w, float* host_dst, size_t n, cudaStream_t s);

// ---------------------------------------------------------------------------
// OptStateBuf lifecycle
// ---------------------------------------------------------------------------
size_t alloc_opt_state(OptStateBuf& o, OptFmt fmt, size_t n);
void   free_opt_state(OptStateBuf& o);

// ---------------------------------------------------------------------------
// GradBuf lifecycle
// ---------------------------------------------------------------------------
size_t alloc_grad_buf(GradBuf& g, GradFmt fmt, size_t n, int n_slices, float* g_amax_ptr);
void   free_grad_buf(GradBuf& g);
void   zero_grad_buf(const GradBuf& g, cudaStream_t s);
void   zero_grad_buf_slice(const GradBuf& g, int slice_idx, size_t slice_n, cudaStream_t s);

// ---------------------------------------------------------------------------
// Ternary quantization & STE mask for arbitrary WeightFmt / GradFmt
// ---------------------------------------------------------------------------
void launch_wfmt_abs_mean(const WeightMasterBuf& w, float* alpha, int N, cudaStream_t s);
void launch_wfmt_ternary_quantize(const WeightMasterBuf& w, const float* alpha, bf16* W_bf16,
                                  uint8_t* W_q8, float* W_inv, int N, cudaStream_t s);
void launch_wfmt_paper_ternary_quantize(const WeightMasterBuf& w, bf16* Q, int N, cudaStream_t s);
void launch_wfmt_ternary_ste_mask_norm_sq(
    const WeightMasterBuf& w, const float* alpha, float fixed_thresh,
    const bf16* grad_bf16, const GradBuf* grad_lb, int slice_idx, int slice_offset,
    float* grad_norm_sq, int N, cudaStream_t s);
void launch_wfmt_to_bf16(const WeightMasterBuf& w, bf16* dst, int N, cudaStream_t s);

// ---------------------------------------------------------------------------
// Low-bit gradient accumulation & norms (FP8 E5M2 / VEC16_UE4M3)
// ---------------------------------------------------------------------------
void launch_grad_accum_to_lowbit(
    const bf16* tmp_bf16, const GradBuf& dst, int slice_idx, size_t elem_offset,
    int slice_n, bool overwrite, float* bmax_scratch, float* tmp_amax_scalar, cudaStream_t s);
void launch_grad_norm_sq_lowbit(
    const GradBuf& g, int slice_idx, size_t elem_offset, int slice_n,
    float* grad_norm_sq, cudaStream_t s);
void launch_emb_bwd_chunk_bf16(
    const int* ids, const bf16* dx, bf16* scratch,
    int NT, int C, int row_start, int row_end, cudaStream_t s);

// ---------------------------------------------------------------------------
// Unified Optimizer Step (all OptFmt x WeightFmt x GradFmt combinations)
// ---------------------------------------------------------------------------
void launch_prepare_opt_step_delayed_clip(
    int* d_step_count, float* d_bc1, float* d_bc2, float* d_lr,
    float beta1, float beta2, float base_lr,
    int warmup_steps, int decay_steps, float min_lr_ratio, int lr_step_offset,
    cudaStream_t s);

void launch_finalize_delayed_clip(
    const float* d_grad_norm_sq, float* d_clip_coef, float grad_clip, cudaStream_t s);

void launch_opt_update(
    const WeightMasterBuf& w, bf16* p_bf16, const OptStateBuf& opt,
    const bf16* grad_bf16, const GradBuf* grad_lb, int slice_idx, size_t elem_offset,
    float beta1, float beta2, float eps, float weight_decay,
    const float* d_bc1, const float* d_bc2, const float* d_clip_coef, const float* d_lr,
    const int* d_step_count, uint32_t tensor_id,
    int N, cudaStream_t s, float* abs_mean_out = nullptr, int abs_denom_N = 0);

// ---------------------------------------------------------------------------
// Diagnostics: Ternary {-1, 0, +1} ratio & finiteness check
// ---------------------------------------------------------------------------
void launch_ternary_dist_stats(
    const WeightMasterBuf& w, const float* alpha, int N,
    unsigned long long* counts3, int* nonfinite_flag, cudaStream_t s);

// Philox test vector helper for unit verification
void launch_philox_test_vec(uint32_t out4[4], cudaStream_t s);
