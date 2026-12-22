// =============================================================================
// cublaslt_engine.cu — SM120a NVFP4 + FP8 LM Head (Direct int16_sr Unpack)
// =============================================================================
// Key improvement: unpacks int16_sr ternary weights DIRECTLY into the unified
// NVFP4 W+W^T cache (exact E2M1 {-1,0,+1} * scale 1.0 * d_sw=alpha, zero amax)
// and unpacks tok_emb int16_sr directly into lm_w8 / lm_w8_T (no w_bf16 copy!).
// Reclaims 1,058 MiB VRAM on E=4 (minus 6 MiB shared w_tmp_bf16 fallback).
// =============================================================================
#include "cublaslt_engine.h"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

#define CUBLAS_CHECK(call)                                                         \
    do {                                                                           \
        cublasStatus_t _s = (call);                                                \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                         \
            cudaError_t _ce = cudaGetLastError();                                  \
            char _buf[256];                                                        \
            snprintf(_buf, sizeof(_buf),                                           \
                "[cuBLAS] %s:%d status=%d (cudaLastError=%s)",                     \
                __FILE__, __LINE__, (int)_s, cudaGetErrorString(_ce));             \
            throw std::runtime_error(_buf);                                        \
        }                                                                          \
    } while(0)

static constexpr int kMaxAmaxBlocks = 256;
static inline size_t align256(size_t x) { return (x + 255u) & ~255u; }

__host__ __device__ __forceinline__ size_t sf_offset_nvfp4_lt(int r, int kb, int num_k_tiles) {
    int r_tile = r >> 7, r_in = r & 127;
    int k_tile = kb >> 2, k_in = kb & 3;
    return (size_t)(r_tile * num_k_tiles + k_tile) * 512u
         + (size_t)(r_in & 31) * 16u + (size_t)(r_in >> 5) * 4u + (size_t)k_in;
}

__device__ __forceinline__ uint2 pack_16_nvfp4(const float v[16], float inv_sf) {
    uint32_t lo = 0, hi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t p = __nv_cvt_float2_to_fp4x2(make_float2(v[i * 2] * inv_sf, v[i * 2 + 1] * inv_sf), __NV_E2M1, cudaRoundNearest);
        lo |= (p & 0xFF) << (i * 8);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t p = __nv_cvt_float2_to_fp4x2(make_float2(v[8 + i * 2] * inv_sf, v[8 + i * 2 + 1] * inv_sf), __NV_E2M1, cudaRoundNearest);
        hi |= (p & 0xFF) << (i * 8);
    }
    return make_uint2(lo, hi);
}

// ---------------------------------------------------------------------------
// Direct single-pass int16_sr ternary -> NVFP4 W[N,K/2] + W^T[K,N/2]
// Uses exact E2M1 {-1, 0, +1} with UE4M3 scale = 1.0f (0x38) and d_sw = alpha!
// Zero amax pass, zero w_bf16 buffer, exact ternary precision.
// ---------------------------------------------------------------------------
__global__ void quant_ternary_i16_to_nvfp4_dual_kernel(
    const int16_t* __restrict__ w_i16,
    const float*   __restrict__ alpha_ptr,
    uint8_t* __restrict__ out_row_fp4, uint8_t* __restrict__ out_row_sf,
    uint8_t* __restrict__ out_col_fp4, uint8_t* __restrict__ out_col_sf,
    float* __restrict__ out_sw, float* __restrict__ out_swT,
    int N, int K, int kt_k, int kt_n
) {
    __shared__ __align__(16) int8_t sm[64][72];
    const float a_raw = *alpha_ptr;
    const float a_inv = 1.0f / (a_raw + 1e-8f);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        *out_sw  = a_raw;
        *out_swT = a_raw;
    }
    const uint8_t sf_one = (uint8_t)__nv_cvt_float_to_fp8(1.0f, __NV_SATFINITE, __NV_E4M3);
    const int c0 = blockIdx.x * 64, r0 = blockIdx.y * 64, tid = threadIdx.x;
    const int r_in0 = tid >> 3, c_in = (tid & 7) << 3;

    // Phase A: load 64x64 int16_sr via 2x uint4 loads -> ternary int8 {-1, 0, +1}
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int rl = r_in0 + p * 32, r = r0 + rl, c = c0 + c_in;
        uint4 u = (r < N && c < K)
            ? *reinterpret_cast<const uint4*>(w_i16 + (size_t)r * K + c)
            : make_uint4(0, 0, 0, 0);
        const int16_t* qi = reinterpret_cast<const int16_t*>(&u);
        alignas(8) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float wf = (float)qi[j] * kInt16Scale;
            q8[j] = (int8_t)fmaxf(-1.0f, fminf(1.0f, rintf(wf * a_inv)));
        }
        *reinterpret_cast<uint2*>(&sm[rl][c_in]) = *reinterpret_cast<const uint2*>(q8);
    }
    __syncthreads();

    // Phase B: threads 0..127 -> W^T[K, N/2], threads 128..255 -> W[N, K/2]
    if (tid < 128) {
        const int c_off = tid & 63, seg = tid >> 6;
        const int c = c0 + c_off, r_start = r0 + seg * 32;
        if (c < K && r_start < N) {
            float v0[16], v1[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                v0[i] = (float)sm[seg * 32 + i][c_off];
                v1[i] = (float)sm[seg * 32 + 16 + i][c_off];
            }
            const int kb0 = r_start >> 4;
            out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 0, kt_n)] = sf_one;
            out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 1, kt_n)] = sf_one;
            if (seg == 0 && (r_start + 32) == N) {
                out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 2, kt_n)] = 0;
                out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 3, kt_n)] = 0;
            }
            uint2 pk0 = pack_16_nvfp4(v0, 1.0f);
            uint2 pk1 = pack_16_nvfp4(v1, 1.0f);
            *reinterpret_cast<uint4*>(out_col_fp4 + (size_t)c * (N >> 1) + (r_start >> 1)) =
                make_uint4(pk0.x, pk0.y, pk1.x, pk1.y);
        }
    } else {
        const int t2 = tid - 128, r_off = t2 & 63, seg = t2 >> 6;
        const int r = r0 + r_off, c_start = c0 + seg * 32;
        if (r < N && c_start < K) {
            float v0[16], v1[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                v0[i] = (float)sm[r_off][seg * 32 + i];
                v1[i] = (float)sm[r_off][seg * 32 + 16 + i];
            }
            const int kb0 = c_start >> 4;
            out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 0, kt_k)] = sf_one;
            out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 1, kt_k)] = sf_one;
            if (seg == 0 && (c_start + 32) == K) {
                out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 2, kt_k)] = 0;
                out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 3, kt_k)] = 0;
            }
            uint2 pk0 = pack_16_nvfp4(v0, 1.0f);
            uint2 pk1 = pack_16_nvfp4(v1, 1.0f);
            *reinterpret_cast<uint4*>(out_row_fp4 + (size_t)r * (K >> 1) + (c_start >> 1)) =
                make_uint4(pk0.x, pk0.y, pk1.x, pk1.y);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared block-max reduction (zero-memset amax)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float block_reduce_bmax(const float* __restrict__ bmax, int nblks) {
    __shared__ float sh[8];
    float m = 0.f;
    for (int i = threadIdx.x; i < nblks; i += blockDim.x) m = fmaxf(m, bmax[i]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < (int)(blockDim.x >> 5)) ? sh[lane] : 0.f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, o));
        if (lane == 0) sh[0] = bm;
    }
    __syncthreads();
    return fmaxf(sh[0], 1e-12f);
}

template <bool FUSE_RELU2 = false>
__global__ void amax_bf16_part_vec4_kernel(const bf16* __restrict__ x, int n4, float* __restrict__ bmax) {
    __shared__ float sh[8];
    float m = 0.f;
    const uint2* x4 = reinterpret_cast<const uint2*>(x);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        uint2 u = x4[i];
        float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
        if constexpr (FUSE_RELU2) {
            float ax = fmaxf(0.f, a.x), ay = fmaxf(0.f, a.y);
            float bx = fmaxf(0.f, b.x), by = fmaxf(0.f, b.y);
            m = fmaxf(m, fmaxf(fmaxf(ax * ax, ay * ay), fmaxf(bx * bx, by * by)));
        } else {
            m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < (int)(blockDim.x >> 5)) ? sh[lane] : 0.f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, o));
        if (lane == 0) bmax[blockIdx.x] = bm;
    }
}

template <bool FUSE_RELU2 = false>
__global__ void amax_bf16_part_vec8_kernel(const bf16* __restrict__ x, int n8, float* __restrict__ bmax) {
    __shared__ float sh[8];
    float m = 0.f;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
        uint4 u = x8[i];
        float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
        float2 c = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.z));
        float2 d = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.w));
        if constexpr (FUSE_RELU2) {
            float ax = fmaxf(0.f, a.x), ay = fmaxf(0.f, a.y);
            float bx = fmaxf(0.f, b.x), by = fmaxf(0.f, b.y);
            float cx = fmaxf(0.f, c.x), cy = fmaxf(0.f, c.y);
            float dx = fmaxf(0.f, d.x), dy = fmaxf(0.f, d.y);
            float m0 = fmaxf(fmaxf(ax * ax, ay * ay), fmaxf(bx * bx, by * by));
            float m1 = fmaxf(fmaxf(cx * cx, cy * cy), fmaxf(dx * dx, dy * dy));
            m = fmaxf(m, fmaxf(m0, m1));
        } else {
            float m0 = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
            float m1 = fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y)));
            m = fmaxf(m, fmaxf(m0, m1));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < (int)(blockDim.x >> 5)) ? sh[lane] : 0.f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, o));
        if (lane == 0) bmax[blockIdx.x] = bm;
    }
}

__global__ void amax_i16_part_vec8_kernel(const int16_t* __restrict__ x, int n8, float* __restrict__ bmax) {
    __shared__ float sh[8];
    float m = 0.f;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
        uint4 u = x8[i];
        const int16_t* q = reinterpret_cast<const int16_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf((float)q[j] * kInt16Scale));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < (int)(blockDim.x >> 5)) ? sh[lane] : 0.f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, o));
        if (lane == 0) bmax[blockIdx.x] = bm;
    }
}

__global__ void cast_fp8_i16_vec8_kernel(const int16_t* __restrict__ x, uint8_t* __restrict__ y, int n8,
                                         const float* __restrict__ bmax, int nblks, float* __restrict__ inv) {
    float am = block_reduce_bmax(bmax, nblks);
    float scale = 448.0f / am;
    if (blockIdx.x == 0 && threadIdx.x == 0) *inv = am / 448.0f;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    uint2* y8 = reinterpret_cast<uint2*>(y);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
        uint4 u = x8[i];
        const int16_t* q = reinterpret_cast<const int16_t*>(&u);
        float s0 = (float)q[0] * kInt16Scale * scale, s1 = (float)q[1] * kInt16Scale * scale;
        float s2 = (float)q[2] * kInt16Scale * scale, s3 = (float)q[3] * kInt16Scale * scale;
        float s4 = (float)q[4] * kInt16Scale * scale, s5 = (float)q[5] * kInt16Scale * scale;
        float s6 = (float)q[6] * kInt16Scale * scale, s7 = (float)q[7] * kInt16Scale * scale;
        uint2 pk;
        pk.x = __nv_cvt_float2_to_fp8x2(make_float2(s0, s1), __NV_SATFINITE, __NV_E4M3)
             | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s2, s3), __NV_SATFINITE, __NV_E4M3) << 16);
        pk.y = __nv_cvt_float2_to_fp8x2(make_float2(s4, s5), __NV_SATFINITE, __NV_E4M3)
             | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(s6, s7), __NV_SATFINITE, __NV_E4M3) << 16);
        y8[i] = pk;
    }
}

__global__ void amax_bf16_part_strided_vec8_kernel(const bf16* __restrict__ x, int R, int cc8, int ld_in, float* __restrict__ bmax) {
    __shared__ float sh[8];
    float m = 0.f;
    const int total8 = R * cc8;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total8; i += gridDim.x * blockDim.x) {
        const int r = i / cc8, c8 = i - r * cc8;
        uint4 u = reinterpret_cast<const uint4*>(x + (size_t)r * ld_in)[c8];
        float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
        float2 c = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.z));
        float2 d = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.w));
        float m0 = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
        float m1 = fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y)));
        m = fmaxf(m, fmaxf(m0, m1));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < (int)(blockDim.x >> 5)) ? sh[lane] : 0.f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, o));
        if (lane == 0) bmax[blockIdx.x] = bm;
    }
}

template <bool FUSE_RELU2 = false>
static int launch_amax_partials(const bf16* x, int n, float* bmax, cudaStream_t s) {
    constexpr int blk = 256;
    if ((n & 7) == 0 && (((size_t)x & 15) == 0)) {
        int n8 = n >> 3;
        int nblks = std::max(1, std::min((n8 + blk - 1) / blk, kMaxAmaxBlocks));
        amax_bf16_part_vec8_kernel<FUSE_RELU2><<<nblks, blk, 0, s>>>(x, n8, bmax);
        return nblks;
    }
    int n4 = n >> 2;
    int nblks = std::max(1, std::min((n4 + blk - 1) / blk, kMaxAmaxBlocks));
    amax_bf16_part_vec4_kernel<FUSE_RELU2><<<nblks, blk, 0, s>>>(x, n4, bmax);
    return nblks;
}

__device__ __forceinline__ uint2 cvt_u4_bf16_to_fp8x8(uint4 u, float scale, __nv_fp8_interpretation_t fmt) {
    float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
    float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
    float2 c = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.z));
    float2 d = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.w));
    uint2 pk;
    pk.x = __nv_cvt_float2_to_fp8x2(make_float2(a.x * scale, a.y * scale), __NV_SATFINITE, fmt)
         | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(b.x * scale, b.y * scale), __NV_SATFINITE, fmt) << 16);
    pk.y = __nv_cvt_float2_to_fp8x2(make_float2(c.x * scale, c.y * scale), __NV_SATFINITE, fmt)
         | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(d.x * scale, d.y * scale), __NV_SATFINITE, fmt) << 16);
    return pk;
}

__global__ void cast_fp8_vec8_kernel(const bf16* __restrict__ x, uint8_t* __restrict__ y, int n8,
                                     const float* __restrict__ bmax, int nblks, float* __restrict__ inv, int e5) {
    const float fmax_ = e5 ? 57344.0f : 448.0f;
    float am = block_reduce_bmax(bmax, nblks);
    float scale = fmax_ / am;
    if (blockIdx.x == 0 && threadIdx.x == 0) *inv = am / fmax_;
    const __nv_fp8_interpretation_t fmt = e5 ? __NV_E5M2 : __NV_E4M3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    uint2* y8 = reinterpret_cast<uint2*>(y);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x)
        y8[i] = cvt_u4_bf16_to_fp8x8(x8[i], scale, fmt);
}

__global__ void cast_fp8_T_vec8_64_kernel(const bf16* __restrict__ x, uint8_t* __restrict__ y_col,
                                          int R, int Cc, int ld_in,
                                          const float* __restrict__ bmax, int nblks,
                                          float* __restrict__ inv, int e5) {
    __shared__ __align__(8) uint8_t t[64][72];
    const float fmax_ = e5 ? 57344.0f : 448.0f;
    const float am = block_reduce_bmax(bmax, nblks);
    const float scale = fmax_ / am;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) *inv = am / fmax_;
    const __nv_fp8_interpretation_t fmt = e5 ? __NV_E5M2 : __NV_E4M3;
    const int tid = threadIdx.x, tile_c = blockIdx.x * 64, tile_r = blockIdx.y * 64;
    const int r_in0 = tid >> 3, c_in = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = tile_r + r_in0 + p * 32;
        if (r < R && tile_c + c_in < Cc) {
            *reinterpret_cast<uint2*>(&t[r_in0 + p * 32][c_in]) = cvt_u4_bf16_to_fp8x8(
                *reinterpret_cast<const uint4*>(x + (size_t)r * ld_in + tile_c + c_in), scale, fmt);
        }
    }
    __syncthreads();
    const int c_out0 = tid >> 3, r_out = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int co = c_out0 + p * 32, c = tile_c + co;
        if (c < Cc && tile_r + r_out < R) {
            uint2 pk;
            pk.x = (uint32_t)t[r_out + 0][co] | ((uint32_t)t[r_out + 1][co] << 8)
                 | ((uint32_t)t[r_out + 2][co] << 16) | ((uint32_t)t[r_out + 3][co] << 24);
            pk.y = (uint32_t)t[r_out + 4][co] | ((uint32_t)t[r_out + 5][co] << 8)
                 | ((uint32_t)t[r_out + 6][co] << 16) | ((uint32_t)t[r_out + 7][co] << 24);
            *reinterpret_cast<uint2*>(y_col + (size_t)c * R + tile_r + r_out) = pk;
        }
    }
}

__global__ void transpose_u8_vec8_64_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int R, int Cc) {
    __shared__ __align__(8) uint8_t t[64][72];
    const int tid = threadIdx.x, tc = blockIdx.x * 64, tr = blockIdx.y * 64;
    const int ri0 = tid >> 3, ci = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int ri = ri0 + p * 32;
        if (tr + ri < R && tc + ci < Cc) {
            *reinterpret_cast<uint2*>(&t[ri][ci]) =
                *reinterpret_cast<const uint2*>(src + (size_t)(tr + ri) * Cc + tc + ci);
        }
    }
    __syncthreads();
    const int co0 = tid >> 3, ro = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int co = co0 + p * 32;
        if (tc + co < Cc && tr + ro < R) {
            uint2 pk;
            pk.x = (uint32_t)t[ro + 0][co] | ((uint32_t)t[ro + 1][co] << 8)
                 | ((uint32_t)t[ro + 2][co] << 16) | ((uint32_t)t[ro + 3][co] << 24);
            pk.y = (uint32_t)t[ro + 4][co] | ((uint32_t)t[ro + 5][co] << 8)
                 | ((uint32_t)t[ro + 6][co] << 16) | ((uint32_t)t[ro + 7][co] << 24);
            *reinterpret_cast<uint2*>(dst + (size_t)(tc + co) * R + tr + ro) = pk;
        }
    }
}

static void quant_fp8(const bf16* x, uint8_t* y, int rows, int cols, bool tr, int e5,
                      float* bmax, float* inv, cudaStream_t s) {
    int n = rows * cols;
    int nblks = launch_amax_partials(x, n, bmax, s);
    if (!tr) {
        int n8 = n >> 3;
        cast_fp8_vec8_kernel<<<std::min((n8 + 255) / 256, 512), 256, 0, s>>>(x, y, n8, bmax, nblks, inv, e5);
    } else {
        dim3 g((cols + 63) / 64, (rows + 63) / 64);
        cast_fp8_T_vec8_64_kernel<<<g, 256, 0, s>>>(x, y, rows, cols, cols, bmax, nblks, inv, e5);
    }
}

static void quant_fp8_T_strided(const bf16* x, uint8_t* y_col, int rows, int cols, int ld_in,
                                int e5, float* bmax, float* inv, cudaStream_t s) {
    int cc8 = cols >> 3;
    int nblks = std::max(1, std::min(((rows * cc8) + 255) / 256, kMaxAmaxBlocks));
    amax_bf16_part_strided_vec8_kernel<<<nblks, 256, 0, s>>>(x, rows, cc8, ld_in, bmax);
    dim3 g((cols + 63) / 64, (rows + 63) / 64);
    cast_fp8_T_vec8_64_kernel<<<g, 256, 0, s>>>(x, y_col, rows, cols, ld_in, bmax, nblks, inv, e5);
}

static inline uint64_t fp8_plan_key(int M, int N, int K, int b_e5) {
    return ((uint64_t)(uint32_t)M) | ((uint64_t)(uint32_t)N << 16)
         | ((uint64_t)(uint32_t)K << 32) | ((uint64_t)(b_e5 & 1) << 48);
}

bool CublasLtEngine::run_fp8_plan(int M, int N, int K, int b_e5,
                                  const void* A_ptr, const float* a_sc,
                                  const void* B_ptr, const float* b_sc,
                                  bf16* C_ptr, float beta_, cudaStream_t s) const {
    const void* pa = a_sc; const void* pb = b_sc;
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_fp8, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa, sizeof(pa)));
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_fp8, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb, sizeof(pb)));
    const uint64_t key = fp8_plan_key(M, N, K, b_e5);
    auto it = fp8_plan_cache.find(key);
    size_t wsz = 32u << 20;
    if (it == fp8_plan_cache.end()) {
        GemmPlan plan;
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatrixLayoutCreate(&plan.la, CUDA_R_8F_E4M3, K, N, K));
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatrixLayoutCreate(&plan.lb, b_e5 ? CUDA_R_8F_E5M2 : CUDA_R_8F_E4M3, K, M, K));
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatrixLayoutCreate(&plan.lc, CUDA_R_16BF, N, M, N));
        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
        cublasLtMatmulHeuristicResult_t r{}; int n = 0;
        cublasStatus_t hs = (cublasStatus_t)cublasLtMatmulAlgoGetHeuristic(
            lt, op_fp8, plan.la, plan.lb, plan.lc, plan.lc, pref, 1, &r, &n);
        cublasLtMatmulPreferenceDestroy(pref);
        plan.valid = (hs == CUBLAS_STATUS_SUCCESS && n > 0);
        if (plan.valid) plan.algo = r.algo;
        it = fp8_plan_cache.emplace(key, plan).first;
    }
    const GemmPlan& plan = it->second;
    if (!plan.valid) return false;
    float alpha = 1.f, beta = beta_;
    return (cublasStatus_t)cublasLtMatmul(
        lt, op_fp8, &alpha, A_ptr, plan.la, B_ptr, plan.lb, &beta,
        C_ptr, plan.lc, C_ptr, plan.lc, &plan.algo, lt_ws, wsz, s) == CUBLAS_STATUS_SUCCESS;
}

template <bool FUSE_RELU2 = false>
__global__ void quant_nvfp4_vec_lt_kernel(
    const bf16* __restrict__ in, uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf,
    const float* __restrict__ bmax, int nblks, float* __restrict__ out_scale,
    int R, int K, int num_k_tiles
) {
    const float g_amax = block_reduce_bmax(bmax, nblks);
    const float enc_scale = (6.0f * 448.0f) / g_amax;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
        *out_scale = g_amax / (6.0f * 448.0f);
    const int k8 = K >> 3;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= R * k8) return;
    const int r = tid / k8, c8 = tid - r * k8, kb = c8 >> 1;

    uint4 u = reinterpret_cast<const uint4*>(in)[tid];
    float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.w));
    if constexpr (FUSE_RELU2) {
        f0.x = fmaxf(0.f, f0.x); f0.x *= f0.x; f0.y = fmaxf(0.f, f0.y); f0.y *= f0.y;
        f1.x = fmaxf(0.f, f1.x); f1.x *= f1.x; f1.y = fmaxf(0.f, f1.y); f1.y *= f1.y;
        f2.x = fmaxf(0.f, f2.x); f2.x *= f2.x; f2.y = fmaxf(0.f, f2.y); f2.y *= f2.y;
        f3.x = fmaxf(0.f, f3.x); f3.x *= f3.x; f3.y = fmaxf(0.f, f3.y); f3.y *= f3.y;
    }
    f0.x *= enc_scale; f0.y *= enc_scale; f1.x *= enc_scale; f1.y *= enc_scale;
    f2.x *= enc_scale; f2.y *= enc_scale; f3.x *= enc_scale; f3.y *= enc_scale;

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
    uint8_t sf_q = (uint8_t)__nv_cvt_float_to_fp8(fminf(am / 6.0f, 448.0f), __NV_SATFINITE, __NV_E4M3);
    float sf_deq = __half2float(__nv_cvt_fp8_to_halfraw(sf_q, __NV_E4M3));
    float inv_sf = (sf_deq > 0.f) ? (1.0f / sf_deq) : 0.f;
    if ((c8 & 1) == 0) out_sf[sf_offset_nvfp4_lt(r, kb, num_k_tiles)] = sf_q;

    uint32_t p0 = __nv_cvt_float2_to_fp4x2(make_float2(f0.x * inv_sf, f0.y * inv_sf), __NV_E2M1, cudaRoundNearest);
    uint32_t p1 = __nv_cvt_float2_to_fp4x2(make_float2(f1.x * inv_sf, f1.y * inv_sf), __NV_E2M1, cudaRoundNearest);
    uint32_t p2 = __nv_cvt_float2_to_fp4x2(make_float2(f2.x * inv_sf, f2.y * inv_sf), __NV_E2M1, cudaRoundNearest);
    uint32_t p3 = __nv_cvt_float2_to_fp4x2(make_float2(f3.x * inv_sf, f3.y * inv_sf), __NV_E2M1, cudaRoundNearest);
    reinterpret_cast<uint32_t*>(out_fp4)[tid] = (p0 & 0xFF) | ((p1 & 0xFF) << 8) | ((p2 & 0xFF) << 16) | ((p3 & 0xFF) << 24);
}

template <bool FUSE_RELU2 = false>
__global__ void quant_nvfp4_T_lt_kernel(
    const bf16* __restrict__ in,
    uint8_t* __restrict__ out_col_fp4, uint8_t* __restrict__ out_col_sf,
    uint8_t* __restrict__ out_row_fp4, uint8_t* __restrict__ out_row_sf,
    const float* __restrict__ bmax, int nblks, float* __restrict__ out_scale,
    int R, int Cc, int kt_col, int kt_row
) {
    __shared__ __align__(16) bf16 sm[64][68];
    const float g_amax = block_reduce_bmax(bmax, nblks);
    const float enc_scale = (6.0f * 448.0f) / g_amax;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
        *out_scale = g_amax / (6.0f * 448.0f);
    const int c0 = blockIdx.x * 64, r0 = blockIdx.y * 64, tid = threadIdx.x;
    const int r_in0 = tid >> 3, c_in = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r_loc = r_in0 + p * 32, r = r0 + r_loc, c = c0 + c_in;
        uint4 u = (r < R && c < Cc)
            ? *reinterpret_cast<const uint4*>(in + (size_t)r * Cc + c)
            : make_uint4(0, 0, 0, 0);
        if constexpr (FUSE_RELU2) {
            auto r2_pair = [](uint32_t pk) {
                float2 f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&pk));
                float a = fmaxf(0.f, f.x), b = fmaxf(0.f, f.y);
                __nv_bfloat162 res = __float22bfloat162_rn(make_float2(a * a, b * b));
                return *reinterpret_cast<uint32_t*>(&res);
            };
            u.x = r2_pair(u.x); u.y = r2_pair(u.y);
            u.z = r2_pair(u.z); u.w = r2_pair(u.w);
        }
        *reinterpret_cast<uint2*>(&sm[r_loc][c_in + 0]) = make_uint2(u.x, u.y);
        *reinterpret_cast<uint2*>(&sm[r_loc][c_in + 4]) = make_uint2(u.z, u.w);
    }
    __syncthreads();

    if (tid < 128) {
        const int c_off = tid & 63, seg = tid >> 6;
        const int c = c0 + c_off, r_start = r0 + seg * 32;
        if (c < Cc && r_start < R) {
            float v0[16], v1[16], am0 = 0.f, am1 = 0.f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                v0[i] = __bfloat162float(sm[seg * 32 + i][c_off]) * enc_scale;
                am0 = fmaxf(am0, fabsf(v0[i]));
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                v1[i] = __bfloat162float(sm[seg * 32 + 16 + i][c_off]) * enc_scale;
                am1 = fmaxf(am1, fabsf(v1[i]));
            }
            uint8_t sf0 = (uint8_t)__nv_cvt_float_to_fp8(fminf(am0 / 6.0f, 448.0f), __NV_SATFINITE, __NV_E4M3);
            uint8_t sf1 = (uint8_t)__nv_cvt_float_to_fp8(fminf(am1 / 6.0f, 448.0f), __NV_SATFINITE, __NV_E4M3);
            float d0 = __half2float(__nv_cvt_fp8_to_halfraw(sf0, __NV_E4M3));
            float d1 = __half2float(__nv_cvt_fp8_to_halfraw(sf1, __NV_E4M3));
            const int kb0 = r_start >> 4;
            out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 0, kt_col)] = sf0;
            out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 1, kt_col)] = sf1;
            if (seg == 0 && (r_start + 32) == R) {
                out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 2, kt_col)] = 0;
                out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 3, kt_col)] = 0;
            }
            uint2 pk0 = pack_16_nvfp4(v0, (d0 > 0.f) ? (1.0f / d0) : 0.f);
            uint2 pk1 = pack_16_nvfp4(v1, (d1 > 0.f) ? (1.0f / d1) : 0.f);
            *reinterpret_cast<uint4*>(out_col_fp4 + (size_t)c * (R >> 1) + (r_start >> 1)) =
                make_uint4(pk0.x, pk0.y, pk1.x, pk1.y);
        }
    } else if (out_row_fp4) {
        const int t2 = tid - 128, r_off = t2 & 63, seg = t2 >> 6;
        const int r = r0 + r_off, c_start = c0 + seg * 32;
        if (r < R && c_start < Cc) {
            float v0[16], v1[16], am0 = 0.f, am1 = 0.f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm[r_off][seg * 32 + i * 2]));
                v0[i * 2 + 0] = p.x * enc_scale; v0[i * 2 + 1] = p.y * enc_scale;
                am0 = fmaxf(am0, fmaxf(fabsf(v0[i * 2 + 0]), fabsf(v0[i * 2 + 1])));
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm[r_off][seg * 32 + 16 + i * 2]));
                v1[i * 2 + 0] = p.x * enc_scale; v1[i * 2 + 1] = p.y * enc_scale;
                am1 = fmaxf(am1, fmaxf(fabsf(v1[i * 2 + 0]), fabsf(v1[i * 2 + 1])));
            }
            uint8_t sf0 = (uint8_t)__nv_cvt_float_to_fp8(fminf(am0 / 6.0f, 448.0f), __NV_SATFINITE, __NV_E4M3);
            uint8_t sf1 = (uint8_t)__nv_cvt_float_to_fp8(fminf(am1 / 6.0f, 448.0f), __NV_SATFINITE, __NV_E4M3);
            float d0 = __half2float(__nv_cvt_fp8_to_halfraw(sf0, __NV_E4M3));
            float d1 = __half2float(__nv_cvt_fp8_to_halfraw(sf1, __NV_E4M3));
            const int kb0 = c_start >> 4;
            out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 0, kt_row)] = sf0;
            out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 1, kt_row)] = sf1;
            if (seg == 0 && (c_start + 32) == Cc) {
                out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 2, kt_row)] = 0;
                out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 3, kt_row)] = 0;
            }
            uint2 pk0 = pack_16_nvfp4(v0, (d0 > 0.f) ? (1.0f / d0) : 0.f);
            uint2 pk1 = pack_16_nvfp4(v1, (d1 > 0.f) ? (1.0f / d1) : 0.f);
            *reinterpret_cast<uint4*>(out_row_fp4 + (size_t)r * (Cc >> 1) + (c_start >> 1)) =
                make_uint4(pk0.x, pk0.y, pk1.x, pk1.y);
        }
    }
}

__global__ void combine_nvfp4_alpha_lt_kernel(const float* sa, const float* sb, float* out_alpha) {
    *out_alpha = (*sa) * (*sb);
}

static inline uint64_t nvfp4_plan_key(int M, int N, int K) {
    return ((uint64_t)(uint32_t)M) | ((uint64_t)(uint32_t)N << 16) | ((uint64_t)(uint32_t)K << 32);
}

static inline bool nvfp4_xT_fits_q8(int M_tok, int D_in) {
    if (M_tok < 32 || D_in < 128 || (M_tok & 31) || (D_in & 127)) return false;
    const int kt_m = ((M_tok >> 4) + 3) >> 2;
    return (align256((size_t)M_tok * (D_in >> 1)) + (size_t)((D_in + 127) >> 7) * kt_m * 512u) <= (size_t)M_tok * D_in;
}

bool CublasLtEngine::run_nvfp4_plan(int M, int N, int K,
                                    const void* A_fp4, const void* A_sf,
                                    const void* B_fp4, const void* B_sf,
                                    bf16* C_ptr, const float* d_alpha, const float* d_beta, cudaStream_t s) const {
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_nvfp4, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &A_sf, sizeof(A_sf)));
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_nvfp4, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &B_sf, sizeof(B_sf)));
    const uint64_t key = nvfp4_plan_key(M, N, K);
    auto it = nvfp4_plan_cache.find(key);
    size_t wsz = 16u << 20;
    if (it == nvfp4_plan_cache.end()) {
        GemmPlan plan;
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatrixLayoutCreate(&plan.la, CUDA_R_4F_E2M1, K, N, K));
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatrixLayoutCreate(&plan.lb, CUDA_R_4F_E2M1, K, M, K));
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatrixLayoutCreate(&plan.lc, CUDA_R_16BF, N, M, N));
        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
        cublasLtMatmulHeuristicResult_t r{}; int n = 0;
        cublasStatus_t hs = (cublasStatus_t)cublasLtMatmulAlgoGetHeuristic(
            lt, op_nvfp4, plan.la, plan.lb, plan.lc, plan.lc, pref, 1, &r, &n);
        cublasLtMatmulPreferenceDestroy(pref);
        plan.valid = (hs == CUBLAS_STATUS_SUCCESS && n > 0);
        if (plan.valid) plan.algo = r.algo;
        it = nvfp4_plan_cache.emplace(key, plan).first;
    }
    const GemmPlan& plan = it->second;
    if (!plan.valid) return false;
    return (cublasStatus_t)cublasLtMatmul(
        lt, op_nvfp4, d_alpha, A_fp4, plan.la, B_fp4, plan.lb, d_beta,
        C_ptr, plan.lc, C_ptr, plan.lc, &plan.algo, lt_ws, wsz, s) == CUBLAS_STATUS_SUCCESS;
}

static CublasLtEngine::Nvfp4WeightSlot& ensure_slot(CublasLtEngine& eng, const int16_t* key, int N, int K) {
    auto& slot = eng.nvfp4_w_cache[key];
    if (!slot.w) {
        const int kt_k = ((K >> 4) + 3) >> 2;
        size_t d_sz = align256((size_t)N * (K >> 1));
        size_t s_sz = align256((size_t)((N + 127) >> 7) * kt_k * 512u);
        size_t need = d_sz + s_sz + 256u;
        if (!eng.nvfp4_w_pool || eng.nvfp4_w_pool_used + need > eng.nvfp4_w_pool_bytes)
            throw std::runtime_error("[NVFP4] Unified weight pool exhausted.");
        uint8_t* base = eng.nvfp4_w_pool + eng.nvfp4_w_pool_used;
        eng.nvfp4_w_pool_used += need;
        slot.w = base; slot.w_sf = base + d_sz; slot.d_sw = reinterpret_cast<float*>(base + d_sz + s_sz);
    }
    if (!slot.wT) {
        const int kt_n = ((N >> 4) + 3) >> 2;
        size_t d_sz = align256((size_t)K * (N >> 1));
        size_t s_sz = align256((size_t)((K + 127) >> 7) * kt_n * 512u);
        size_t need = d_sz + s_sz + 256u;
        if (!eng.nvfp4_w_pool || eng.nvfp4_w_pool_used + need > eng.nvfp4_w_pool_bytes)
            throw std::runtime_error("[NVFP4] Unified weight pool exhausted.");
        uint8_t* base = eng.nvfp4_w_pool + eng.nvfp4_w_pool_used;
        eng.nvfp4_w_pool_used += need;
        slot.wT = base; slot.wT_sf = base + d_sz; slot.d_swT = reinterpret_cast<float*>(base + d_sz + s_sz);
    }
    return slot;
}

void CublasLtEngine::cache_ternary_nvfp4_dual(const int16_t* w_i16, const float* d_alpha,
                                              int N, int K, cudaStream_t s) {
    auto& slot = ensure_slot(*this, w_i16, N, K);
    const int kt_k = ((K >> 4) + 3) >> 2;
    const int kt_n = ((N >> 4) + 3) >> 2;
    quant_ternary_i16_to_nvfp4_dual_kernel<<<dim3((K + 63) >> 6, (N + 63) >> 6), 256, 0, s>>>(
        w_i16, d_alpha, slot.w, slot.w_sf, slot.wT, slot.wT_sf, slot.d_sw, slot.d_swT, N, K, kt_k, kt_n);
    slot.epoch_w = nvfp4_epoch;
    slot.epoch_wT = nvfp4_epoch;
}

void CublasLtEngine::cache_exact_ternary_nvfp4_dual(const int16_t* key_ptr, const bf16* w_bf16_tmp,
                                                    int N, int K, cudaStream_t s) {
    auto& slot = ensure_slot(*this, key_ptr, N, K);
    const int kt_k = ((K >> 4) + 3) >> 2;
    const int kt_n = ((N >> 4) + 3) >> 2;
    int nb = launch_amax_partials(w_bf16_tmp, N * K, f8_bmax, s);
    quant_nvfp4_T_lt_kernel<false><<<dim3((K + 63) >> 6, (N + 63) >> 6), 256, 0, s>>>(
        w_bf16_tmp, slot.wT, slot.wT_sf, slot.w, slot.w_sf, f8_bmax, nb, slot.d_sw, N, K, kt_n, kt_k);
    CUDA_CHECK(cudaMemcpyAsync(slot.d_swT, slot.d_sw, sizeof(float), cudaMemcpyDeviceToDevice, s));
    slot.epoch_w = nvfp4_epoch;
    slot.epoch_wT = nvfp4_epoch;
}

void CublasLtEngine::cache_lm_fp8_i16(const int16_t* emb_i16, int Vpad, int C, cudaStream_t s) {
    int n = Vpad * C;
    int n8 = n >> 3;
    int nblks = std::max(1, std::min((n8 + 255) / 256, kMaxAmaxBlocks));
    amax_i16_part_vec8_kernel<<<nblks, 256, 0, s>>>(emb_i16, n8, f8_bmax);
    cast_fp8_i16_vec8_kernel<<<std::min((n8 + 255) / 256, 512), 256, 0, s>>>(emb_i16, lm_w8, n8, f8_bmax, nblks, lm_w_inv);
    dim3 g((C + 63) / 64, (Vpad + 63) / 64);
    transpose_u8_vec8_64_kernel<<<g, 256, 0, s>>>(lm_w8, lm_w8_T, Vpad, C);
    lm_w_epoch = nvfp4_epoch;
    lm_wT_epoch = nvfp4_epoch;
}

bool CublasLtEngine::get_cached_nvfp4_w(const int16_t* w_key, bool trans,
                                        uint8_t** out_fp4, uint8_t** out_sf, float** out_d_s) const {
    auto it = nvfp4_w_cache.find(w_key);
    if (it == nvfp4_w_cache.end()) return false;
    const auto& slot = it->second;
    if (!trans) {
        if (!slot.w || slot.epoch_w != nvfp4_epoch) return false;
        *out_fp4 = slot.w; *out_sf = slot.w_sf; *out_d_s = slot.d_sw;
        return true;
    }
    if (!slot.wT || slot.epoch_wT != nvfp4_epoch) return false;
    *out_fp4 = slot.wT; *out_sf = slot.wT_sf; *out_d_s = slot.d_swT;
    return true;
}

bool CublasLtEngine::can_nvfp4_fuse_relu2(int M, int N, int K) const {
    return nvfp4_ok && M >= 64 && N >= 64 && K >= 64 &&
           ((M | N | K) & 31) == 0 && nvfp4_xT_fits_q8(M, K) &&
           (size_t)M * K / 2 <= (16u << 20) && (size_t)N * K / 2 <= (16u << 20);
}

void CublasLtEngine::gemm_nvfp4_cached(int M, int N, int K, const bf16* X,
                                       const int16_t* w_i16, const float* d_alpha, bf16* w_tmp_bf16,
                                       bf16* Y, cudaStream_t s, bool fuse_relu2) const {
    uint8_t* w_ptr = nullptr; uint8_t* w_sf = nullptr; float* w_s = nullptr;
    if (nvfp4_ok && M >= 64 && N >= 64 && K >= 64 && (M & 15) == 0 && (N & 15) == 0 && (K & 31) == 0 &&
        (size_t)M * K / 2 <= (16u << 20) && (size_t)N * K / 2 <= (16u << 20) &&
        get_cached_nvfp4_w(w_i16, false, &w_ptr, &w_sf, &w_s)) {
        const int kt = ((K >> 4) + 3) >> 2;
        uint8_t* sf_b = reinterpret_cast<uint8_t*>(lt_ws) + (24u << 20);
        float* d_alpha_out = nvfp4_stat + 2;
        float* d_sb = nvfp4_stat + 4;
        int total8 = M * (K >> 3);
        if (fuse_relu2) {
            int nb = launch_amax_partials<true>(X, M * K, f8_bmax, s);
            quant_nvfp4_vec_lt_kernel<true><<<(total8 + 255) >> 8, 256, 0, s>>>(X, x8, sf_b, f8_bmax, nb, d_sb, M, K, kt);
        } else {
            int nb = launch_amax_partials<false>(X, M * K, f8_bmax, s);
            quant_nvfp4_vec_lt_kernel<false><<<(total8 + 255) >> 8, 256, 0, s>>>(X, x8, sf_b, f8_bmax, nb, d_sb, M, K, kt);
        }
        combine_nvfp4_alpha_lt_kernel<<<1, 1, 0, s>>>(w_s, d_sb, d_alpha_out);
        if (run_nvfp4_plan(M, N, K, w_ptr, w_sf, x8, sf_b, Y, d_alpha_out, nvfp4_stat + 0, s)) return;
    }
    // Rare M < 64 BF16 fallback: unpack single matrix into 6 MiB w_tmp_bf16 scratch
    launch_wfmt_ternary_quantize_ptr(w_i16, d_alpha, w_tmp_bf16, N * K, s);
    gemm({M, N, K}, X, w_tmp_bf16, Y, 1.f, 0.f, s);
}

void CublasLtEngine::gemm_nvfp4_cached_dual(int M, int N, int K, const bf16* X,
                                            const int16_t* w_i16, const float* d_alpha, bf16* w_tmp_bf16,
                                            bf16* Y, uint8_t* X_q8_T, float* d_inv_x, cudaStream_t s,
                                            bool fuse_relu2) const {
    uint8_t* w_ptr = nullptr; uint8_t* w_sf = nullptr; float* w_s = nullptr;
    if (nvfp4_ok && X_q8_T && d_inv_x && M >= 64 && N >= 64 && K >= 64 &&
        ((M | N | K) & 31) == 0 && nvfp4_xT_fits_q8(M, K) &&
        (size_t)M * K / 2 <= (16u << 20) && (size_t)N * K / 2 <= (16u << 20) &&
        get_cached_nvfp4_w(w_i16, false, &w_ptr, &w_sf, &w_s)) {
        const int kt_m = ((M >> 4) + 3) >> 2;
        const int kt_k = ((K >> 4) + 3) >> 2;
        uint8_t* xT_sf = X_q8_T + align256((size_t)M * (K >> 1));
        uint8_t* sf_b  = reinterpret_cast<uint8_t*>(lt_ws) + (24u << 20);
        float* d_alpha_out = nvfp4_stat + 2;
        if (fuse_relu2) {
            int nb_x = launch_amax_partials<true>(X, M * K, f8_bmax, s);
            quant_nvfp4_T_lt_kernel<true><<<dim3((K + 63) >> 6, (M + 63) >> 6), 256, 0, s>>>(
                X, X_q8_T, xT_sf, x8, sf_b, f8_bmax, nb_x, d_inv_x, M, K, kt_m, kt_k);
        } else {
            int nb_x = launch_amax_partials<false>(X, M * K, f8_bmax, s);
            quant_nvfp4_T_lt_kernel<false><<<dim3((K + 63) >> 6, (M + 63) >> 6), 256, 0, s>>>(
                X, X_q8_T, xT_sf, x8, sf_b, f8_bmax, nb_x, d_inv_x, M, K, kt_m, kt_k);
        }
        combine_nvfp4_alpha_lt_kernel<<<1, 1, 0, s>>>(w_s, d_inv_x, d_alpha_out);
        if (run_nvfp4_plan(M, N, K, w_ptr, w_sf, x8, sf_b, Y, d_alpha_out, nvfp4_stat + 0, s)) return;
    }
    gemm_nvfp4_cached(M, N, K, X, w_i16, d_alpha, w_tmp_bf16, Y, s, fuse_relu2);
}

void CublasLtEngine::bwd_proj_nvfp4_cached(int M_tok, int D_out, int D_in, const bf16* dY,
                                           const bf16* X_bf16, const uint8_t* X_q8_T, const float* d_inv_x,
                                           const int16_t* w_i16, const float* d_alpha, bf16* w_tmp_bf16,
                                           bf16* dW, bf16* dX, float beta_dw, float beta_dx,
                                           bool skip_dx, bool skip_dw, cudaStream_t s) const {
    uint8_t* wT_ptr = nullptr; uint8_t* wT_sf = nullptr; float* d_swT = nullptr;
    const bool shape_ok = nvfp4_ok && M_tok >= 64 && D_out >= 64 && D_in >= 64 &&
                          ((M_tok | D_out | D_in) & 31) == 0 &&
                          (size_t)M_tok * D_out / 2 <= (16u << 20) &&
                          (size_t)M_tok * D_in / 2 <= (16u << 20) &&
                          (skip_dx || get_cached_nvfp4_w(w_i16, true, &wT_ptr, &wT_sf, &d_swT));
    if (shape_ok) {
        const int kt_m   = ((M_tok >> 4) + 3) >> 2;
        const int kt_out = ((D_out >> 4) + 3) >> 2;
        uint8_t* sf_dy_T = reinterpret_cast<uint8_t*>(lt_ws) + (16u << 20);
        uint8_t* sf_dy   = reinterpret_cast<uint8_t*>(lt_ws) + (20u << 20);
        uint8_t* sf_x_T  = reinterpret_cast<uint8_t*>(lt_ws) + (24u << 20);
        float* d_alpha_out = nvfp4_stat + 2;
        float* d_sdy     = nvfp4_stat + 5;
        float* d_sxT     = nvfp4_stat + 6;
        float* d_beta_dw = (beta_dw == 0.0f) ? (nvfp4_stat + 0) : (nvfp4_stat + 1);
        float* d_beta_dx = (beta_dx == 0.0f) ? (nvfp4_stat + 0) : (nvfp4_stat + 1);

        int nb_dy = launch_amax_partials(dY, M_tok * D_out, f8_bmax, s);
        if (skip_dw && !skip_dx) {
            quant_nvfp4_vec_lt_kernel<false><<<((M_tok * (D_out >> 3)) + 255) >> 8, 256, 0, s>>>(
                dY, x8, sf_dy, f8_bmax, nb_dy, d_sdy, M_tok, D_out, kt_out);
        } else {
            quant_nvfp4_T_lt_kernel<false><<<dim3((D_out + 63) >> 6, (M_tok + 63) >> 6), 256, 0, s>>>(
                dY, x8_T, sf_dy_T, skip_dx ? nullptr : x8, skip_dx ? nullptr : sf_dy,
                f8_bmax, nb_dy, d_sdy, M_tok, D_out, kt_m, kt_out);
        }

        if (!skip_dw) {
            const uint8_t* xT_ptr = w8; const uint8_t* xT_sf = sf_x_T; const float* xT_sc = d_sxT;
            if (X_q8_T && d_inv_x && nvfp4_xT_fits_q8(M_tok, D_in)) {
                xT_ptr = X_q8_T;
                xT_sf  = X_q8_T + align256((size_t)M_tok * (D_in >> 1));
                xT_sc  = d_inv_x;
            } else {
                int nb_x = launch_amax_partials(X_bf16, M_tok * D_in, f8_bmax, s);
                quant_nvfp4_T_lt_kernel<false><<<dim3((D_in + 63) >> 6, (M_tok + 63) >> 6), 256, 0, s>>>(
                    X_bf16, w8, sf_x_T, nullptr, nullptr, f8_bmax, nb_x, d_sxT, M_tok, D_in, kt_m, 0);
            }
            combine_nvfp4_alpha_lt_kernel<<<1, 1, 0, s>>>(xT_sc, d_sdy, d_alpha_out);
            if (!run_nvfp4_plan(D_out, D_in, M_tok, xT_ptr, xT_sf, x8_T, sf_dy_T, dW, d_alpha_out, d_beta_dw, s))
                gemm_tn({D_out, D_in, M_tok}, dY, X_bf16, dW, 1.0f, beta_dw, s);
        }

        if (!skip_dx) {
            combine_nvfp4_alpha_lt_kernel<<<1, 1, 0, s>>>(d_swT, d_sdy, d_alpha_out);
            if (!run_nvfp4_plan(M_tok, D_in, D_out, wT_ptr, wT_sf, x8, sf_dy, dX, d_alpha_out, d_beta_dx, s)) {
                launch_wfmt_ternary_quantize_ptr(w_i16, d_alpha, w_tmp_bf16, D_out * D_in, s);
                gemm_nn({M_tok, D_in, D_out}, dY, w_tmp_bf16, dX, 1.0f, beta_dx, s);
            }
        }
        return;
    }
    if (!skip_dw) gemm_tn({D_out, D_in, M_tok}, dY, X_bf16, dW, 1.0f, beta_dw, s);
    if (!skip_dx) {
        launch_wfmt_ternary_quantize_ptr(w_i16, d_alpha, w_tmp_bf16, D_out * D_in, s);
        gemm_nn({M_tok, D_in, D_out}, dY, w_tmp_bf16, dX, 1.0f, beta_dx, s);
    }
}

static CublasLtEngine g_cublaslt;
CublasLtEngine& get_cublaslt() { return g_cublaslt; }

void CublasLtEngine::init(const JarvisConfig& cfg) {
    fp8_plan_cache.clear();
    nvfp4_plan_cache.clear();
    fp8_plan_cache.reserve(256);
    nvfp4_plan_cache.reserve(512);
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK((cublasStatus_t)cublasLtCreate(&lt));

    cublasOperation_t T = CUBLAS_OP_T, Nn = CUBLAS_OP_N;
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescCreate(&op_fp8, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_fp8, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof(T)));
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_fp8, CUBLASLT_MATMUL_DESC_TRANSB, &Nn, sizeof(Nn)));

    CUDA_CHECK(cudaMalloc(&lt_ws, 32u << 20));
    CUDA_CHECK(cudaMemset(lt_ws, 0, 32u << 20));
    CUDA_CHECK(cudaMalloc(&x8, 16u << 20));
    CUDA_CHECK(cudaMalloc(&x8_T, 16u << 20));
    CUDA_CHECK(cudaMalloc(&w8, 16u << 20));
    CUDA_CHECK(cudaMalloc(&f8_stat, 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&f8_bmax, kMaxAmaxBlocks * sizeof(float)));

    int device = 0;
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    if (props.major != 12)
        throw std::runtime_error("[NVFP4] Committed production engine requires Blackwell SM120a (props.major == 12).");

    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescCreate(&op_nvfp4, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_nvfp4, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof(T)));
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_nvfp4, CUBLASLT_MATMUL_DESC_TRANSB, &Nn, sizeof(Nn)));
    cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_nvfp4, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)));
    int32_t sm = (int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_nvfp4, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_nvfp4, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
    CUDA_CHECK(cudaMalloc(&nvfp4_stat, 16 * sizeof(float)));
    float init_s[2] = {0.0f, 1.0f};
    CUDA_CHECK(cudaMemcpy(nvfp4_stat, init_s, sizeof(init_s), cudaMemcpyHostToDevice));

    auto nvfp4_slot = [](int N, int K) -> size_t {
        int kt = ((K >> 4) + 3) >> 2;
        return align256((size_t)N * (K >> 1))
             + align256((size_t)((N + 127) >> 7) * kt * 512u)
             + 256u;
    };
    size_t per_layer = nvfp4_slot(3 * cfg.d_model, cfg.d_model)
                     + nvfp4_slot(cfg.d_model, cfg.d_model)
                     + nvfp4_slot(cfg.d_model, 3 * cfg.d_model)
                     + nvfp4_slot(cfg.d_model, cfg.d_model)
                     + (size_t)cfg.n_experts * (nvfp4_slot(cfg.expert_hidden, cfg.d_model)
                                              + nvfp4_slot(cfg.d_model, cfg.expert_hidden)
                                              + nvfp4_slot(cfg.d_model, cfg.expert_hidden)
                                              + nvfp4_slot(cfg.expert_hidden, cfg.d_model));
    size_t exact_pool = (size_t)cfg.n_layers * per_layer + (8u << 20);
    nvfp4_w_pool_bytes = (exact_pool + (16u << 20) - 1u) & ~((size_t)(16u << 20) - 1u);
    nvfp4_w_pool_used = 0;
    CUDA_CHECK(cudaMalloc(&nvfp4_w_pool, nvfp4_w_pool_bytes));
    CUDA_CHECK(cudaMemset(nvfp4_w_pool, 0, nvfp4_w_pool_bytes));
    nvfp4_w_cache.reserve(512);
    nvfp4_ok = true;
    printf("[NVFP4] Direct int16->VEC16_UE4M3 pool=%zuMB\n", nvfp4_w_pool_bytes >> 20);

    size_t lm_bytes = (size_t)cfg.vocab_padded * cfg.d_model;
    CUDA_CHECK(cudaMalloc(&lm_w8, lm_bytes));
    CUDA_CHECK(cudaMalloc(&lm_w8_T, lm_bytes));
    CUDA_CHECK(cudaMalloc(&lm_w_inv, 8 * sizeof(float)));
    CUDA_CHECK(cudaMemset(lm_w8, 0, lm_bytes));
    CUDA_CHECK(cudaMemset(lm_w8_T, 0, lm_bytes));
    CUDA_CHECK(cudaMemset(lm_w_inv, 0, 8 * sizeof(float)));
    lm_fp8_ok = true;
    printf("[LM-FP8] Direct int16->E4M3/E5M2 cache=%zuMB\n", (lm_bytes * 2) >> 20);

    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
}

void CublasLtEngine::destroy() {
    for (auto& kv : fp8_plan_cache) {
        if (kv.second.la) cublasLtMatrixLayoutDestroy(kv.second.la);
        if (kv.second.lb) cublasLtMatrixLayoutDestroy(kv.second.lb);
        if (kv.second.lc) cublasLtMatrixLayoutDestroy(kv.second.lc);
    }
    fp8_plan_cache.clear();
    for (auto& kv : nvfp4_plan_cache) {
        if (kv.second.la) cublasLtMatrixLayoutDestroy(kv.second.la);
        if (kv.second.lb) cublasLtMatrixLayoutDestroy(kv.second.lb);
        if (kv.second.lc) cublasLtMatrixLayoutDestroy(kv.second.lc);
    }
    nvfp4_plan_cache.clear();
    nvfp4_w_cache.clear();
    if (lm_w8)        { cudaFree(lm_w8); lm_w8 = nullptr; }
    if (lm_w8_T)      { cudaFree(lm_w8_T); lm_w8_T = nullptr; }
    if (lm_w_inv)     { cudaFree(lm_w_inv); lm_w_inv = nullptr; }
    if (nvfp4_w_pool) { cudaFree(nvfp4_w_pool); nvfp4_w_pool = nullptr; nvfp4_w_pool_bytes = 0; nvfp4_w_pool_used = 0; }
    if (op_nvfp4)     { cublasLtMatmulDescDestroy(op_nvfp4); op_nvfp4 = nullptr; }
    if (nvfp4_stat)   { cudaFree(nvfp4_stat); nvfp4_stat = nullptr; }
    if (op_fp8)       { cublasLtMatmulDescDestroy(op_fp8); op_fp8 = nullptr; }
    if (f8_bmax)      { cudaFree(f8_bmax); f8_bmax = nullptr; }
    if (f8_stat)      { cudaFree(f8_stat); f8_stat = nullptr; }
    if (x8)           { cudaFree(x8); x8 = nullptr; }
    if (x8_T)         { cudaFree(x8_T); x8_T = nullptr; }
    if (w8)           { cudaFree(w8); w8 = nullptr; }
    if (lt_ws)        { cudaFree(lt_ws); lt_ws = nullptr; }
    if (lt)           { cublasLtDestroy(lt); lt = nullptr; }
    if (handle)       { cublasDestroy(handle); handle = nullptr; }
    nvfp4_ok = lm_fp8_ok = false;
    lm_w_epoch = lm_wT_epoch = 0;
}

void CublasLtEngine::autotune_algorithms(const JarvisConfig& /*cfg*/) {}

void CublasLtEngine::gemm(const GemmDesc& d, const void* A, const void* B, void* C,
                          float alpha, float beta, cudaStream_t s) const {
    CUBLAS_CHECK(cublasSetStream(handle, s));
    CUBLAS_CHECK(cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, d.N, d.M, d.K,
        &alpha, B, CUDA_R_16BF, d.K, A, CUDA_R_16BF, d.K,
        &beta, C, CUDA_R_16BF, d.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void CublasLtEngine::gemm_nn(const GemmDesc& d, const void* A, const void* B, void* C,
                             float alpha, float beta, cudaStream_t s) const {
    CUBLAS_CHECK(cublasSetStream(handle, s));
    CUBLAS_CHECK(cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, d.N, d.M, d.K,
        &alpha, B, CUDA_R_16BF, d.N, A, CUDA_R_16BF, d.K,
        &beta, C, CUDA_R_16BF, d.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void CublasLtEngine::gemm_tn(const GemmDesc& d, const void* A, const void* B, void* C,
                             float alpha, float beta, cudaStream_t s) const {
    CUBLAS_CHECK(cublasSetStream(handle, s));
    CUBLAS_CHECK(cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T, d.N, d.M, d.K,
        &alpha, B, CUDA_R_16BF, d.N, A, CUDA_R_16BF, d.M,
        &beta, C, CUDA_R_16BF, d.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void CublasLtEngine::router_fwd(const bf16* X, const bf16* W, bf16* Y,
                                int NT, int C, int E, cudaStream_t s) {
    gemm({NT, E, C}, X, W, Y, 1.0f, 0.0f, s);
}

void CublasLtEngine::generic_bwd_dw(const bf16* dY, const bf16* X, bf16* dW,
                                    int M, int N, int K, float beta, cudaStream_t s) {
    gemm_tn({M, N, K}, dY, X, dW, 1.0f, beta, s);
}

void CublasLtEngine::lm_head(const bf16* X, const int16_t* emb_i16, bf16* Y,
                             int NT, int C, int Vpad, cudaStream_t s) {
    if (lm_fp8_ok && NT >= 64 && (((NT | C | Vpad) & 15) == 0) && (size_t)NT * C <= (16u << 20)) {
        if (lm_w_epoch != nvfp4_epoch) cache_lm_fp8_i16(emb_i16, Vpad, C, s);
        quant_fp8(X, x8, NT, C, false, 0, f8_bmax, f8_stat + 8, s);
        if (run_fp8_plan(NT, Vpad, C, 0, lm_w8, lm_w_inv, x8, f8_stat + 8, Y, 0.0f, s)) return;
    }
    throw std::runtime_error("[LM-FP8] lm_head requires NT>=64 and multiple of 16.");
}

void CublasLtEngine::lm_head_bwd_dx(const bf16* dY, const int16_t* emb_i16, bf16* dX,
                                    int NT, int C, int Vpad, cudaStream_t s) {
    if (lm_fp8_ok && NT >= 64 && (((NT | C | Vpad) & 15) == 0) && (size_t)Vpad * 256u <= (16u << 20)) {
        if (lm_wT_epoch != nvfp4_epoch) cache_lm_fp8_i16(emb_i16, Vpad, C, s);
        constexpr int Mc = 256;
        for (int m0 = 0; m0 < NT; m0 += Mc) {
            const int mc = std::min(Mc, NT - m0);
            const bf16* dY_c = dY + (size_t)m0 * Vpad;
            bf16* dX_c = dX + (size_t)m0 * C;
            quant_fp8(dY_c, x8, mc, Vpad, false, 1, f8_bmax, f8_stat + 8, s);
            if (!run_fp8_plan(mc, C, Vpad, 1, lm_w8_T, lm_w_inv, x8, f8_stat + 8, dX_c, 0.0f, s))
                throw std::runtime_error("[LM-FP8] run_fp8_plan failed in lm_head_bwd_dx.");
        }
        return;
    }
    throw std::runtime_error("[LM-FP8] lm_head_bwd_dx requires NT>=64 and multiple of 16.");
}

void CublasLtEngine::lm_head_bwd_dw(const bf16* dY, const bf16* X, bf16* dW,
                                    int NT, int C, int Vpad, float beta, cudaStream_t s) {
    if (lm_fp8_ok && NT >= 64 && (((NT | C | Vpad) & 63) == 0) && (size_t)NT * C <= (16u << 20)) {
        quant_fp8(X, w8, NT, C, true, 0, f8_bmax, f8_stat + 12, s);
        const int nc_max = std::min(Vpad, (int)(((16u << 20) / (size_t)NT) & ~63u));
        if (nc_max >= 64) {
            for (int n0 = 0; n0 < Vpad; n0 += nc_max) {
                const int nc = std::min(nc_max, Vpad - n0);
                quant_fp8_T_strided(dY + n0, x8_T, NT, nc, Vpad, 1, f8_bmax, f8_stat + 8, s);
                if (!run_fp8_plan(nc, C, NT, 1, w8, f8_stat + 12, x8_T, f8_stat + 8, dW + (size_t)n0 * C, beta, s)) {
                    float alpha = 1.0f;
                    CUBLAS_CHECK(cublasSetStream(handle, s));
                    CUBLAS_CHECK(cublasGemmEx(
                        handle, CUBLAS_OP_N, CUBLAS_OP_T, C, nc, NT,
                        &alpha, X, CUDA_R_16BF, C, dY + n0, CUDA_R_16BF, Vpad,
                        &beta, dW + (size_t)n0 * C, CUDA_R_16BF, C,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                }
            }
            return;
        }
    }
    gemm_tn({Vpad, C, NT}, dY, X, dW, 1.0f, beta, s);
}
