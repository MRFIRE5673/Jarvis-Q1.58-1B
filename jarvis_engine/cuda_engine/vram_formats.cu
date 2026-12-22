// =============================================================================
// vram_formats.cu — Committed S2 State Kernels (int8_blk256 + int16_sr)
// =============================================================================
// Single job: store/update 8-bit blockwise AdamW moments (block=256) and
// int16_t fixed-point master weights [-1.5, 1.5] with Philox-4x32-10 SR,
// plus ternary AbsMean quantization, |W| <= alpha STE masking, and FP32
// checkpoint conversion helpers. Zero format flags.
// =============================================================================
#include "vram_formats.h"
#include "vram_codebooks.h"
#include "cuda_engine.h"
#include <algorithm>
#include <cmath>

__constant__ float c_dyn8_signed[256];
__constant__ float c_dyn8_unsigned[256];

static bool g_codebooks_inited = false;

void init_vram_format_codebooks() {
    if (g_codebooks_inited) return;
    CUDA_CHECK(cudaMemcpyToSymbol(c_dyn8_signed,   kDyn8SignedHost,   sizeof(kDyn8SignedHost)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_dyn8_unsigned, kDyn8UnsignedHost, sizeof(kDyn8UnsignedHost)));
    g_codebooks_inited = true;
}

// ---------------------------------------------------------------------------
// Stateless Philox-4x32-10 PRNG for unbiased INT16 stochastic rounding
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(M0, ctr.x);
        uint32_t lo0 = M0 * ctr.x;
        uint32_t hi1 = __umulhi(M1, ctr.z);
        uint32_t lo1 = M1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

__device__ __forceinline__ void philox_8_u16(uint32_t step, uint32_t tensor_id, uint32_t elem_vec8, uint16_t r[8]) {
    uint4 rnd = philox4x32_10(make_uint4(elem_vec8, tensor_id, step, 0x9E3779B9u),
                              make_uint2(0x13579BDFu ^ tensor_id, 0x2468ACE0u ^ step));
    r[0] = (uint16_t)(rnd.x & 0xFFFFu); r[1] = (uint16_t)(rnd.x >> 16);
    r[2] = (uint16_t)(rnd.y & 0xFFFFu); r[3] = (uint16_t)(rnd.y >> 16);
    r[4] = (uint16_t)(rnd.z & 0xFFFFu); r[5] = (uint16_t)(rnd.z >> 16);
    r[6] = (uint16_t)(rnd.w & 0xFFFFu); r[7] = (uint16_t)(rnd.w >> 16);
}

// ---------------------------------------------------------------------------
// Warp reductions & codebook lookup helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float vf_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float vf_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ uint8_t encode_lut_256(float x, const float* __restrict__ lut) {
    int lo = 0, hi = 255;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int mid = (lo + hi) >> 1;
        if (x > lut[mid]) lo = mid + 1;
        else hi = mid;
    }
    if (lo > 0 && fabsf(x - lut[lo - 1]) <= fabsf(lut[lo] - x)) return (uint8_t)(lo - 1);
    return (uint8_t)lo;
}

// ---------------------------------------------------------------------------
// INT16_SR load / store helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ int16_t f32_to_int16_sr(float x, uint16_t r16) {
    float c = fminf(kInt16MaxVal, fmaxf(-kInt16MaxVal, x));
    float q = c * kInt16InvS;
    float fl = floorf(q);
    float frac = q - fl;
    float u01 = (float)r16 * (1.0f / 65536.0f);
    int qi = (int)(fl + ((u01 < frac) ? 1.0f : 0.0f));
    if (qi > 32767) qi = 32767;
    if (qi < -32767) qi = -32767;
    return (int16_t)qi;
}

__device__ __forceinline__ void i16_load_8(const int16_t* ptr, int base, float out[8]) {
    uint4 u = *reinterpret_cast<const uint4*>(ptr + base);
    const int16_t* qi = reinterpret_cast<const int16_t*>(&u);
    #pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float)qi[j] * kInt16Scale;
}

__device__ __forceinline__ void i16_store_8_sr(int16_t* ptr, int base,
                                               const float in[8], const uint16_t r[8]) {
    uint4 u;
    int16_t* dst = reinterpret_cast<int16_t*>(&u);
    #pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = f32_to_int16_sr(in[j], r[j]);
    *reinterpret_cast<uint4*>(ptr + base) = u;
}

__device__ __forceinline__ void bf16_load_8(const bf16* ptr, int base, float out[8]) {
    uint4 u = *reinterpret_cast<const uint4*>(ptr + base);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
    float2 f2 = __bfloat1622float2(b[2]), f3 = __bfloat1622float2(b[3]);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

// ---------------------------------------------------------------------------
// WeightMasterBuf allocation & FP32 checkpoint round-trip
// ---------------------------------------------------------------------------
size_t alloc_weight_master(WeightMasterBuf& w, size_t n) {
    w = WeightMasterBuf{};
    w.n = n;
    size_t b = n * sizeof(int16_t);
    CUDA_CHECK(cudaMalloc(&w.ptr, b));
    CUDA_CHECK(cudaMemset(w.ptr, 0, b));
    return b;
}

void free_weight_master(WeightMasterBuf& w) {
    if (w.ptr) cudaFree(w.ptr);
    w = WeightMasterBuf{};
}

__global__ void upload_fp32_to_int16_kernel(const float* __restrict__ src, int16_t* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float c = fminf(kInt16MaxVal, fmaxf(-kInt16MaxVal, src[i]));
    int qi = __float2int_rn(c * kInt16InvS);
    if (qi > 32767) qi = 32767;
    if (qi < -32767) qi = -32767;
    dst[i] = (int16_t)qi;
}

__global__ void download_int16_to_fp32_kernel(const int16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = (float)src[i] * kInt16Scale;
}

void upload_weight_master_fp32(const WeightMasterBuf& w, const float* host_src, size_t n, cudaStream_t s) {
    float* tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(tmp, host_src, n * sizeof(float), cudaMemcpyHostToDevice, s));
    upload_fp32_to_int16_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(tmp, w.ptr, n);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaFree(tmp);
}

void download_weight_master_fp32(const WeightMasterBuf& w, float* host_dst, size_t n, cudaStream_t s) {
    float* tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, n * sizeof(float)));
    download_int16_to_fp32_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(w.ptr, tmp, n);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaMemcpyAsync(host_dst, tmp, n * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaFree(tmp);
}

// ---------------------------------------------------------------------------
// OptStateBuf allocation & FP32 checkpoint round-trip (int8_blk256)
// ---------------------------------------------------------------------------
size_t alloc_opt_state(OptStateBuf& o, size_t n) {
    o = OptStateBuf{};
    o.n = n;
    size_t n_blks = n >> 8;
    size_t sb = n_blks * sizeof(float);
    CUDA_CHECK(cudaMalloc(&o.m_q, n)); CUDA_CHECK(cudaMemset(o.m_q, 127, n)); // index 127 -> 0.0f
    CUDA_CHECK(cudaMalloc(&o.v_q, n)); CUDA_CHECK(cudaMemset(o.v_q, 0, n));   // index 0 -> 0.0f
    CUDA_CHECK(cudaMalloc(&o.m_scale, sb)); CUDA_CHECK(cudaMemset(o.m_scale, 0, sb));
    CUDA_CHECK(cudaMalloc(&o.v_scale, sb)); CUDA_CHECK(cudaMemset(o.v_scale, 0, sb));
    return 2 * (n + sb);
}

void free_opt_state(OptStateBuf& o) {
    if (o.m_q) cudaFree(o.m_q);
    if (o.v_q) cudaFree(o.v_q);
    if (o.m_scale) cudaFree(o.m_scale);
    if (o.v_scale) cudaFree(o.v_scale);
    o = OptStateBuf{};
}

__global__ void upload_opt_int8_blk256_kernel(
    const float* __restrict__ src_m, const float* __restrict__ src_v,
    uint8_t* __restrict__ m_q, uint8_t* __restrict__ v_q,
    float* __restrict__ m_scale, float* __restrict__ v_scale, int N
) {
    __shared__ float s_lut_s[256], s_lut_u[256];
    s_lut_s[threadIdx.x] = c_dyn8_signed[threadIdx.x];
    s_lut_u[threadIdx.x] = c_dyn8_unsigned[threadIdx.x];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blk = blockIdx.x * 8 + warp;
    if (blk >= (N >> 8)) return;
    const int base = (blk << 8) + (lane << 3);
    float mf[8], vf[8], m_max = 0.0f, v_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        mf[j] = src_m[base + j];
        vf[j] = src_v[base + j];
        m_max = fmaxf(m_max, fabsf(mf[j]));
        v_max = fmaxf(v_max, vf[j]);
    }
    m_max = vf_warp_max(m_max);
    v_max = vf_warp_max(v_max);
    float m_inv = (m_max > 0.0f) ? (1.0f / m_max) : 0.0f;
    float v_inv = (v_max > 0.0f) ? (1.0f / v_max) : 0.0f;
    if (lane == 0) {
        m_scale[blk] = m_max;
        v_scale[blk] = v_max;
    }
    uint2 mq_u, vq_u;
    uint8_t* mq = reinterpret_cast<uint8_t*>(&mq_u);
    uint8_t* vq = reinterpret_cast<uint8_t*>(&vq_u);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        mq[j] = (m_max > 0.0f) ? encode_lut_256(mf[j] * m_inv, s_lut_s) : 127u;
        vq[j] = (v_max > 0.0f) ? encode_lut_256(vf[j] * v_inv, s_lut_u) : 0u;
    }
    *reinterpret_cast<uint2*>(m_q + base) = mq_u;
    *reinterpret_cast<uint2*>(v_q + base) = vq_u;
}

__global__ void download_opt_int8_blk256_kernel(
    const uint8_t* __restrict__ m_q, const uint8_t* __restrict__ v_q,
    const float* __restrict__ m_scale, const float* __restrict__ v_scale,
    float* __restrict__ dst_m, float* __restrict__ dst_v, int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int blk = i >> 8;
    dst_m[i] = c_dyn8_signed[m_q[i]] * m_scale[blk];
    dst_v[i] = c_dyn8_unsigned[v_q[i]] * v_scale[blk];
}

void upload_opt_state_fp32(const OptStateBuf& o, const float* host_m, const float* host_v, size_t n, cudaStream_t s) {
    float *dm = nullptr, *dv = nullptr;
    CUDA_CHECK(cudaMalloc(&dm, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dv, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(dm, host_m, n * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(dv, host_v, n * sizeof(float), cudaMemcpyHostToDevice, s));
    int n_blks = (int)(n >> 8);
    if (n_blks > 0) {
        upload_opt_int8_blk256_kernel<<<(n_blks + 7) / 8, 256, 0, s>>>(
            dm, dv, o.m_q, o.v_q, o.m_scale, o.v_scale, (int)n);
        CUDA_CHECK_LAST();
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaFree(dm);
    cudaFree(dv);
}

void download_opt_state_fp32(const OptStateBuf& o, float* host_m, float* host_v, size_t n, cudaStream_t s) {
    float *dm = nullptr, *dv = nullptr;
    CUDA_CHECK(cudaMalloc(&dm, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dv, n * sizeof(float)));
    download_opt_int8_blk256_kernel<<<(int)((n + 255) / 256), 256, 0, s>>>(
        o.m_q, o.v_q, o.m_scale, o.v_scale, dm, dv, (int)n);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaMemcpyAsync(host_m, dm, n * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(host_v, dv, n * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaFree(dm);
    cudaFree(dv);
}

// ---------------------------------------------------------------------------
// Ternary AbsMean / Quantize / |W| <= alpha STE Gradient Masking
// ---------------------------------------------------------------------------
__global__ void wfmt_abs_sum_kernel(const int16_t* __restrict__ ptr, float* __restrict__ out, int N) {
    float local = 0.0f;
    int n8 = N >> 3;
    for (int i8 = blockIdx.x * blockDim.x + threadIdx.x; i8 < n8; i8 += gridDim.x * blockDim.x) {
        float w[8];
        i16_load_8(ptr, i8 << 3, w);
        #pragma unroll
        for (int j = 0; j < 8; ++j) local += fabsf(w[j]);
    }
    if (blockIdx.x == 0) {
        for (int i = (n8 << 3) + threadIdx.x; i < N; i += blockDim.x)
            local += fabsf((float)ptr[i] * kInt16Scale);
    }
    local = vf_warp_sum(local);
    if ((threadIdx.x & 31) == 0 && local != 0.0f) atomicAdd(out, local);
}

__global__ void vf_div_by_N_kernel(float* val, int N) {
    if (threadIdx.x == 0) *val /= (float)N;
}

void launch_wfmt_abs_mean(const WeightMasterBuf& w, float* alpha, int N, cudaStream_t s) {
    cudaMemsetAsync(alpha, 0, sizeof(float), s);
    int n8 = std::max(1, (N + 7) / 8);
    int GRID = std::min((n8 + 255) / 256, 2048);
    wfmt_abs_sum_kernel<<<GRID, 256, 0, s>>>(w.ptr, alpha, N);
    vf_div_by_N_kernel<<<1, 32, 0, s>>>(alpha, N);
    CUDA_CHECK_LAST();
}

__global__ void wfmt_ternary_quantize_kernel(
    const int16_t* __restrict__ ptr, const float* __restrict__ alpha,
    bf16* __restrict__ W_bf16, int N
) {
    const float a_raw = *alpha;
    const float a_inv = 1.0f / (a_raw + 1e-8f);
    int i8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i8 + 7 < N) {
        float w[8];
        i16_load_8(ptr, i8, w);
        uint4 u;
        __nv_bfloat162* ub = reinterpret_cast<__nv_bfloat162*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q0 = fmaxf(-1.0f, fminf(1.0f, rintf(w[j * 2 + 0] * a_inv))) * a_raw;
            float q1 = fmaxf(-1.0f, fminf(1.0f, rintf(w[j * 2 + 1] * a_inv))) * a_raw;
            ub[j] = __float22bfloat162_rn(make_float2(q0, q1));
        }
        *reinterpret_cast<uint4*>(W_bf16 + i8) = u;
    } else {
        for (int i = i8; i < N && i < i8 + 8; ++i) {
            float wi = (float)ptr[i] * kInt16Scale;
            W_bf16[i] = __float2bfloat16(fmaxf(-1.0f, fminf(1.0f, rintf(wi * a_inv))) * a_raw);
        }
    }
}

void launch_wfmt_ternary_quantize(const WeightMasterBuf& w, const float* alpha, bf16* W_bf16, int N, cudaStream_t s) {
    int n8 = (N + 7) / 8;
    wfmt_ternary_quantize_kernel<<<(n8 + 255) / 256, 256, 0, s>>>(w.ptr, alpha, W_bf16, N);
    CUDA_CHECK_LAST();
}

void launch_wfmt_ternary_quantize_ptr(const int16_t* ptr, const float* alpha, bf16* W_bf16, int N, cudaStream_t s) {
    int n8 = (N + 7) / 8;
    wfmt_ternary_quantize_kernel<<<(n8 + 255) / 256, 256, 0, s>>>(ptr, alpha, W_bf16, N);
    CUDA_CHECK_LAST();
}

__global__ void wfmt_to_bf16_kernel(const int16_t* ptr, bf16* dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16_rn((float)ptr[i] * kInt16Scale);
}

void launch_wfmt_to_bf16(const WeightMasterBuf& w, bf16* dst, int N, cudaStream_t s) {
    wfmt_to_bf16_kernel<<<(N + 255) / 256, 256, 0, s>>>(w.ptr, dst, N);
    CUDA_CHECK_LAST();
}

__global__ void wfmt_ternary_ste_mask_norm_sq_kernel(
    const int16_t* __restrict__ w_ptr, const float* __restrict__ alpha,
    bf16* __restrict__ g_bf16, float* __restrict__ grad_norm_sq, int N
) {
    __shared__ float sh[8];
    const float thresh = *alpha;
    float local_sq = 0.0f;
    const int n8 = N >> 3;

    for (int i8 = blockIdx.x * blockDim.x + threadIdx.x; i8 < n8; i8 += gridDim.x * blockDim.x) {
        const int base = i8 << 3;
        float w[8], g[8];
        i16_load_8(w_ptr, base, w);
        uint4 gu = *reinterpret_cast<const uint4*>(g_bf16 + base);
        __nv_bfloat162* gb = reinterpret_cast<__nv_bfloat162*>(&gu);
        float2 f0 = __bfloat1622float2(gb[0]), f1 = __bfloat1622float2(gb[1]);
        float2 f2 = __bfloat1622float2(gb[2]), f3 = __bfloat1622float2(gb[3]);
        g[0] = f0.x; g[1] = f0.y; g[2] = f1.x; g[3] = f1.y;
        g[4] = f2.x; g[5] = f2.y; g[6] = f3.x; g[7] = f3.y;

        bool changed = false;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (fabsf(w[j]) > thresh) {
                g[j] = 0.0f;
                changed = true;
            }
        }
        if (changed) {
            gb[0] = __float22bfloat162_rn(make_float2(g[0], g[1]));
            gb[1] = __float22bfloat162_rn(make_float2(g[2], g[3]));
            gb[2] = __float22bfloat162_rn(make_float2(g[4], g[5]));
            gb[3] = __float22bfloat162_rn(make_float2(g[6], g[7]));
            *reinterpret_cast<uint4*>(g_bf16 + base) = gu;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) local_sq += g[j] * g[j];
    }

    local_sq = vf_warp_sum(local_sq);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = local_sq;
    __syncthreads();
    if (warp == 0) {
        float bsum = (lane < (int)(blockDim.x >> 5)) ? sh[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) bsum += __shfl_down_sync(0xffffffff, bsum, off);
        if (lane == 0 && bsum != 0.0f) atomicAdd(grad_norm_sq, bsum);
    }
}

void launch_wfmt_ternary_ste_mask_norm_sq(
    const WeightMasterBuf& w, const float* alpha,
    bf16* grad_bf16, float* grad_norm_sq, int N, cudaStream_t s
) {
    int n8 = std::max(1, (N + 7) / 8);
    int GRID = std::min((n8 + 255) / 256, 1024);
    wfmt_ternary_ste_mask_norm_sq_kernel<<<GRID, 256, 0, s>>>(w.ptr, alpha, grad_bf16, grad_norm_sq, N);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// S2 Optimizer Update: int8_blk256 moments + int16_sr Philox-4x32-10 master
// ---------------------------------------------------------------------------
template <bool ComputeAbsMean>
__global__ void opt_int8_blk256_kernel(
    int16_t* __restrict__ w_ptr, bf16* __restrict__ p_bf16,
    uint8_t* __restrict__ m_q, uint8_t* __restrict__ v_q,
    float* __restrict__ m_scale, float* __restrict__ v_scale,
    const bf16* __restrict__ grad_bf16,
    float beta1, float beta2, float eps, float wd,
    const float* __restrict__ d_bc1, const float* __restrict__ d_bc2,
    const float* __restrict__ d_clip_coef, const float* __restrict__ d_lr,
    const int* __restrict__ d_step_count, uint32_t tensor_id,
    int N, float inv_abs_denom, float* __restrict__ abs_mean_out
) {
    __shared__ float s_lut_s[256];
    __shared__ float s_lut_u[256];
    __shared__ float sh[8];
    s_lut_s[threadIdx.x] = c_dyn8_signed[threadIdx.x];
    s_lut_u[threadIdx.x] = c_dyn8_unsigned[threadIdx.x];
    __syncthreads();

    float bc1 = *d_bc1, bc2 = *d_bc2, clip_coef = *d_clip_coef, lr = *d_lr;
    if (!isfinite(clip_coef)) return;
    const float eps_sq = eps * eps;
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const uint32_t step = d_step_count ? (uint32_t)(*d_step_count) : 0u;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int blk  = blockIdx.x * 8 + warp;
    const int n_blks = N >> 8;
    float local_abs = 0.0f;

    if (blk < n_blks) {
        const int base = (blk << 8) + (lane << 3);
        const float ms_old = m_scale[blk];
        const float vs_old = v_scale[blk];
        uint2 mq_u = *reinterpret_cast<const uint2*>(m_q + base);
        uint2 vq_u = *reinterpret_cast<const uint2*>(v_q + base);
        uint8_t* mq = reinterpret_cast<uint8_t*>(&mq_u);
        uint8_t* vq = reinterpret_cast<uint8_t*>(&vq_u);

        float pf[8], gf[8], mf[8], vf[8];
        i16_load_8(w_ptr, base, pf);
        bf16_load_8(grad_bf16, base, gf);

        float m_max = 0.0f, v_max = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float g = gf[j] * clip_coef;
            float mj = beta1 * (s_lut_s[mq[j]] * ms_old) + one_m_b1 * g;
            float vj = beta2 * (s_lut_u[vq[j]] * vs_old) + one_m_b2 * g * g;
            pf[j] -= lr * ((mj * bc1) * rsqrtf(vj * bc2 + eps_sq) + wd * pf[j]);
            if constexpr (ComputeAbsMean) local_abs += fabsf(pf[j]);
            mf[j] = mj; vf[j] = vj;
            m_max = fmaxf(m_max, fabsf(mj));
            v_max = fmaxf(v_max, vj);
        }
        m_max = vf_warp_max(m_max);
        v_max = vf_warp_max(v_max);
        const float m_inv = (m_max > 0.0f) ? (1.0f / m_max) : 0.0f;
        const float v_inv = (v_max > 0.0f) ? (1.0f / v_max) : 0.0f;
        if (lane == 0) {
            m_scale[blk] = m_max;
            v_scale[blk] = v_max;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            mq[j] = (m_max > 0.0f) ? encode_lut_256(mf[j] * m_inv, s_lut_s) : 127u;
            vq[j] = (v_max > 0.0f) ? encode_lut_256(vf[j] * v_inv, s_lut_u) : 0u;
        }
        *reinterpret_cast<uint2*>(m_q + base) = mq_u;
        *reinterpret_cast<uint2*>(v_q + base) = vq_u;

        uint16_t r[8];
        philox_8_u16(step, tensor_id, (uint32_t)(base >> 3), r);
        i16_store_8_sr(w_ptr, base, pf, r);
        if (p_bf16) {
            uint4 pu;
            __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&pu);
            pb[0] = __float22bfloat162_rn(make_float2(pf[0], pf[1]));
            pb[1] = __float22bfloat162_rn(make_float2(pf[2], pf[3]));
            pb[2] = __float22bfloat162_rn(make_float2(pf[4], pf[5]));
            pb[3] = __float22bfloat162_rn(make_float2(pf[6], pf[7]));
            *reinterpret_cast<uint4*>(p_bf16 + base) = pu;
        }
    }

    if constexpr (ComputeAbsMean) {
        local_abs = vf_warp_sum(local_abs);
        if (lane == 0) sh[warp] = local_abs;
        __syncthreads();
        if (warp == 0) {
            float bsum = (lane < 8) ? sh[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) bsum += __shfl_down_sync(0xffffffff, bsum, off);
            if (lane == 0 && bsum != 0.0f) atomicAdd(abs_mean_out, bsum * inv_abs_denom);
        }
    }
}

__global__ void opt_int8_blk256_fp32_master_kernel(
    float* __restrict__ p_fp32, bf16* __restrict__ p_bf16,
    uint8_t* __restrict__ m_q, uint8_t* __restrict__ v_q,
    float* __restrict__ m_scale, float* __restrict__ v_scale,
    const bf16* __restrict__ grad_bf16,
    float beta1, float beta2, float eps, float wd,
    const float* __restrict__ d_bc1, const float* __restrict__ d_bc2,
    const float* __restrict__ d_clip_coef, const float* __restrict__ d_lr,
    int N
) {
    __shared__ float s_lut_s[256];
    __shared__ float s_lut_u[256];
    s_lut_s[threadIdx.x] = c_dyn8_signed[threadIdx.x];
    s_lut_u[threadIdx.x] = c_dyn8_unsigned[threadIdx.x];
    __syncthreads();

    float bc1 = *d_bc1, bc2 = *d_bc2, clip_coef = *d_clip_coef, lr = *d_lr;
    if (!isfinite(clip_coef)) return;
    const float eps_sq = eps * eps;
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int blk  = blockIdx.x * 8 + warp;
    if (blk >= (N >> 8)) return;

    const int base = (blk << 8) + (lane << 3);
    const float ms_old = m_scale[blk];
    const float vs_old = v_scale[blk];
    uint2 mq_u = *reinterpret_cast<const uint2*>(m_q + base);
    uint2 vq_u = *reinterpret_cast<const uint2*>(v_q + base);
    uint8_t* mq = reinterpret_cast<uint8_t*>(&mq_u);
    uint8_t* vq = reinterpret_cast<uint8_t*>(&vq_u);

    float4 p0 = *reinterpret_cast<const float4*>(p_fp32 + base);
    float4 p1 = *reinterpret_cast<const float4*>(p_fp32 + base + 4);
    float pf[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    float gf[8], mf[8], vf[8];
    bf16_load_8(grad_bf16, base, gf);

    float m_max = 0.0f, v_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = gf[j] * clip_coef;
        float mj = beta1 * (s_lut_s[mq[j]] * ms_old) + one_m_b1 * g;
        float vj = beta2 * (s_lut_u[vq[j]] * vs_old) + one_m_b2 * g * g;
        pf[j] -= lr * ((mj * bc1) * rsqrtf(vj * bc2 + eps_sq) + wd * pf[j]);
        mf[j] = mj; vf[j] = vj;
        m_max = fmaxf(m_max, fabsf(mj));
        v_max = fmaxf(v_max, vj);
    }
    m_max = vf_warp_max(m_max);
    v_max = vf_warp_max(v_max);
    const float m_inv = (m_max > 0.0f) ? (1.0f / m_max) : 0.0f;
    const float v_inv = (v_max > 0.0f) ? (1.0f / v_max) : 0.0f;
    if (lane == 0) {
        m_scale[blk] = m_max;
        v_scale[blk] = v_max;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        mq[j] = (m_max > 0.0f) ? encode_lut_256(mf[j] * m_inv, s_lut_s) : 127u;
        vq[j] = (v_max > 0.0f) ? encode_lut_256(vf[j] * v_inv, s_lut_u) : 0u;
    }
    *reinterpret_cast<uint2*>(m_q + base) = mq_u;
    *reinterpret_cast<uint2*>(v_q + base) = vq_u;
    *reinterpret_cast<float4*>(p_fp32 + base)     = make_float4(pf[0], pf[1], pf[2], pf[3]);
    *reinterpret_cast<float4*>(p_fp32 + base + 4) = make_float4(pf[4], pf[5], pf[6], pf[7]);
    if (p_bf16) {
        uint4 pu;
        __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&pu);
        pb[0] = __float22bfloat162_rn(make_float2(pf[0], pf[1]));
        pb[1] = __float22bfloat162_rn(make_float2(pf[2], pf[3]));
        pb[2] = __float22bfloat162_rn(make_float2(pf[4], pf[5]));
        pb[3] = __float22bfloat162_rn(make_float2(pf[6], pf[7]));
        *reinterpret_cast<uint4*>(p_bf16 + base) = pu;
    }
}

void launch_opt_update(
    const WeightMasterBuf& w, bf16* p_bf16, const OptStateBuf& opt,
    const bf16* grad_bf16,
    float beta1, float beta2, float eps, float weight_decay,
    const float* d_bc1, const float* d_bc2, const float* d_clip_coef, const float* d_lr,
    const int* d_step_count, uint32_t tensor_id,
    int N, cudaStream_t s, float* abs_mean_out
) {
    const float inv_abs_denom = 1.0f / (float)N;
    int n_blks = N >> 8;
    int GRID = (n_blks + 7) / 8;
    if (abs_mean_out) {
        opt_int8_blk256_kernel<true><<<GRID, 256, 0, s>>>(
            w.ptr, p_bf16, opt.m_q, opt.v_q, opt.m_scale, opt.v_scale,
            grad_bf16, beta1, beta2, eps, weight_decay,
            d_bc1, d_bc2, d_clip_coef, d_lr, d_step_count, tensor_id,
            N, inv_abs_denom, abs_mean_out);
    } else {
        opt_int8_blk256_kernel<false><<<GRID, 256, 0, s>>>(
            w.ptr, p_bf16, opt.m_q, opt.v_q, opt.m_scale, opt.v_scale,
            grad_bf16, beta1, beta2, eps, weight_decay,
            d_bc1, d_bc2, d_clip_coef, d_lr, d_step_count, tensor_id,
            N, inv_abs_denom, nullptr);
    }
    CUDA_CHECK_LAST();
}

void launch_opt_update_fp32_master(
    float* p_fp32, bf16* p_bf16, const OptStateBuf& opt,
    const bf16* grad_bf16,
    float beta1, float beta2, float eps, float weight_decay,
    const float* d_bc1, const float* d_bc2, const float* d_clip_coef, const float* d_lr,
    int N, cudaStream_t s
) {
    int n_blks = N >> 8;
    int GRID = (n_blks + 7) / 8;
    opt_int8_blk256_fp32_master_kernel<<<GRID, 256, 0, s>>>(
        p_fp32, p_bf16, opt.m_q, opt.v_q, opt.m_scale, opt.v_scale,
        grad_bf16, beta1, beta2, eps, weight_decay,
        d_bc1, d_bc2, d_clip_coef, d_lr, N);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// Diagnostics: Ternary {-1, 0, +1} ratio & non-finite check
// ---------------------------------------------------------------------------
__global__ void ternary_dist_stats_kernel(
    const int16_t* __restrict__ ptr, const float* __restrict__ alpha, int N,
    unsigned long long* __restrict__ counts3, int* __restrict__ nonfinite_flag
) {
    __shared__ unsigned long long s_cnt[3];
    if (threadIdx.x < 3) s_cnt[threadIdx.x] = 0;
    __syncthreads();
    const float a_inv = 1.0f / (*alpha + 1e-8f);
    unsigned long long c0 = 0, c1 = 0, c2 = 0;
    int bad = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float wi = (float)ptr[i] * kInt16Scale;
        if (!isfinite(wi)) { bad = 1; continue; }
        float q = fmaxf(-1.0f, fminf(1.0f, rintf(wi * a_inv)));
        if (q < -0.5f) ++c0;
        else if (q > 0.5f) ++c2;
        else ++c1;
    }
    if (bad) atomicExch(nonfinite_flag, 1);
    if (c0) atomicAdd(&s_cnt[0], c0);
    if (c1) atomicAdd(&s_cnt[1], c1);
    if (c2) atomicAdd(&s_cnt[2], c2);
    __syncthreads();
    if (threadIdx.x < 3 && s_cnt[threadIdx.x])
        atomicAdd(&counts3[threadIdx.x], s_cnt[threadIdx.x]);
}

void launch_ternary_dist_stats(
    const WeightMasterBuf& w, const float* alpha, int N,
    unsigned long long* counts3, int* nonfinite_flag, cudaStream_t s
) {
    int GRID = std::max(1, std::min((N + 255) / 256, 512));
    ternary_dist_stats_kernel<<<GRID, 256, 0, s>>>(w.ptr, alpha, N, counts3, nonfinite_flag);
    CUDA_CHECK_LAST();
}
