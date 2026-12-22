// =============================================================================
// cublaslt_engine.cu — SM120a NVFP4, FP8 LM Head & BF16 GEMM Backend
// =============================================================================
// Pipeline role: runs all linear projections in fwd+bwd (QKV, Out, MoE W1/W2,
// Router, LM head) via cuBLASLt NVFP4 (VEC16_UE4M3) with unified weight cache,
// FP8 E4M3/E5M2 LM head, optional JARVIS_FP8 fallback, and cuBLAS BF16 fallback.
// =============================================================================
//
// CORRECT ROW-MAJOR GEMM FORMULA (derived and verified):
// For C_row[M,N] = alpha * A_row[M,K] * B_row[N,K]^T + beta * C_row[M,N]:
//
//   cublasGemmEx(T, N, N, M, K, B_ptr, K, A_ptr, K, C_ptr, N)
//
// WHY THIS WORKS:
//   opA=T on B_ptr: B_row[N,K] viewed as col-major[K,N] ld=K, transposed → B[N,K]
//   opB=N on A_ptr: A_row[M,K] viewed as col-major[K,M] ld=K, no trans    → A^T[K,M]
//   result: B[N,K] × A^T[K,M] = C^T[N,M] stored col-major at C_ptr ld=N
//   C^T_col[N,M] at C_ptr ≡ C_row[M,N] at C_ptr (identical byte layout!) ✓
//
// LEADING DIMENSION CONSTRAINTS (always satisfied):
//   lda=K (for opT): lda >= k=K  → K >= K  ✓ always
//   ldb=K (for opN): ldb >= k=K  → K >= K  ✓ always
//   ldc=N:           ldc >= m=N  → N >= N  ✓ always
// =============================================================================

#include "cublaslt_engine.h"
#include <cublas_v2.h>
#include <cuda_fp4.h>
#include <cstdlib>
#include <algorithm>

#include <stdexcept>
#include <cstdio>
#include <vector>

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

// ---------------------------------------------------------------------------
// FP8 E4M3 helpers: dynamic per-tensor amax -> scaled cast; inv scale feeds
// cublasLt A/B scale pointers (dequant on output).
// ---------------------------------------------------------------------------
#include <cuda_fp8.h>
#include <cublasLt.h>

static constexpr int kMaxAmaxBlocks = 256;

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

__global__ void amax_bf16_part_strided_vec8_kernel(const bf16* __restrict__ x, int R, int cc8, int ld_in, float* __restrict__ bmax) {
    __shared__ float sh[8];
    float m = 0.f;
    const int total8 = R * cc8;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total8; i += gridDim.x * blockDim.x) {
        const int r = i / cc8;
        const int c8 = i - r * cc8;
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

// e5: 0 = E4M3 (max 448), 1 = E5M2 (max 57344, for gradients)
__global__ void cast_fp8_kernel(const bf16* __restrict__ x, uint8_t* __restrict__ y, int n4,
                                const float* __restrict__ bmax, int nblks, float* __restrict__ inv, int e5) {
    const float fmax_ = e5 ? 57344.0f : 448.0f;
    float am    = block_reduce_bmax(bmax, nblks);
    float scale = fmax_ / am;
    if (blockIdx.x == 0 && threadIdx.x == 0) *inv = am / fmax_;
    const __nv_fp8_interpretation_t fmt = e5 ? __NV_E5M2 : __NV_E4M3;
    const uint2* x4 = reinterpret_cast<const uint2*>(x);
    uint32_t* y4 = reinterpret_cast<uint32_t*>(y);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        uint2 u = x4[i];
        float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
        uint32_t r = __nv_cvt_float2_to_fp8x2(make_float2(a.x * scale, a.y * scale), __NV_SATFINITE, fmt)
                   | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(b.x * scale, b.y * scale), __NV_SATFINITE, fmt) << 16);
        y4[i] = r;
    }
}

__global__ void cast_fp8_vec8_kernel(const bf16* __restrict__ x, uint8_t* __restrict__ y, int n8,
                                     const float* __restrict__ bmax, int nblks, float* __restrict__ inv, int e5) {
    const float fmax_ = e5 ? 57344.0f : 448.0f;
    float am    = block_reduce_bmax(bmax, nblks);
    float scale = fmax_ / am;
    if (blockIdx.x == 0 && threadIdx.x == 0) *inv = am / fmax_;
    const __nv_fp8_interpretation_t fmt = e5 ? __NV_E5M2 : __NV_E4M3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    uint2* y8 = reinterpret_cast<uint2*>(y);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
        uint4 u = x8[i];
        float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
        float2 c = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.z));
        float2 d = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.w));
        uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a.x * scale, a.y * scale), __NV_SATFINITE, fmt)
                    | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(b.x * scale, b.y * scale), __NV_SATFINITE, fmt) << 16);
        uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c.x * scale, c.y * scale), __NV_SATFINITE, fmt)
                    | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(d.x * scale, d.y * scale), __NV_SATFINITE, fmt) << 16);
        y8[i] = make_uint2(lo, hi);
    }
}

// in [R][Cc] bf16 -> out [Cc][R] fp8 (scaled by amax), 32x32 tiles
__global__ void cast_fp8_T_kernel(const bf16* __restrict__ x, uint8_t* __restrict__ y, int R, int Cc,
                                  const float* __restrict__ bmax, int nblks, float* __restrict__ inv, int e5) {
    __shared__ uint8_t t[32][33];
    const float fmax_ = e5 ? 57344.0f : 448.0f;
    float am = 0.f;
    {
        __shared__ float sh_m;
        float m = 0.f;
        int tid_lin = threadIdx.y * blockDim.x + threadIdx.x;
        for (int i = tid_lin; i < nblks; i += 256) m = fmaxf(m, bmax[i]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        __shared__ float wmax[8];
        if ((tid_lin & 31) == 0) wmax[tid_lin >> 5] = m;
        __syncthreads();
        if (tid_lin == 0) {
            float bm = 0.f;
            for (int w = 0; w < 8; ++w) bm = fmaxf(bm, wmax[w]);
            sh_m = fmaxf(bm, 1e-12f);
        }
        __syncthreads();
        am = sh_m;
    }
    float scale = fmax_ / am;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) *inv = am / fmax_;
    const __nv_fp8_interpretation_t fmt = e5 ? __NV_E5M2 : __NV_E4M3;
    int c = blockIdx.x * 32 + threadIdx.x;
    for (int j = threadIdx.y; j < 32; j += 8) {
        int r = blockIdx.y * 32 + j;
        float v = (r < R && c < Cc) ? __bfloat162float(x[(size_t)r * Cc + c]) * scale : 0.f;
        t[j][threadIdx.x] = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, fmt);
    }
    __syncthreads();
    int r0 = blockIdx.y * 32 + threadIdx.x;
    for (int j = threadIdx.y; j < 32; j += 8) {
        int c2 = blockIdx.x * 32 + j;
        if (r0 < R && c2 < Cc) y[(size_t)c2 * R + r0] = t[threadIdx.x][j];
    }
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

// Vectorized 64x64 FP8 transpose when R%8==0 and Cc%8==0 (uint4 bf16 load -> uint2 fp8 store).
__global__ void cast_fp8_T_vec8_64_kernel(const bf16* __restrict__ x, uint8_t* __restrict__ y_row,
                                          uint8_t* __restrict__ y_col, int R, int Cc, int ld_in,
                                          const float* __restrict__ bmax, int nblks,
                                          float* __restrict__ inv, int e5) {
    __shared__ __align__(8) uint8_t t[64][72];
    const float fmax_ = e5 ? 57344.0f : 448.0f;
    const float am    = block_reduce_bmax(bmax, nblks);
    const float scale = fmax_ / am;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) *inv = am / fmax_;
    const __nv_fp8_interpretation_t fmt = e5 ? __NV_E5M2 : __NV_E4M3;

    const int tid = threadIdx.x, tile_c = blockIdx.x * 64, tile_r = blockIdx.y * 64;
    const int r_in0 = tid >> 3, c_in = (tid & 7) << 3;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = tile_r + r_in0 + p * 32;
        if (r < R && tile_c + c_in < Cc) {
            uint2 pk = cvt_u4_bf16_to_fp8x8(
                *reinterpret_cast<const uint4*>(x + (size_t)r * ld_in + tile_c + c_in), scale, fmt);
            *reinterpret_cast<uint2*>(&t[r_in0 + p * 32][c_in]) = pk;
            if (y_row) *reinterpret_cast<uint2*>(y_row + (size_t)r * Cc + tile_c + c_in) = pk;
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

// Vectorized 32x32 FP8 transpose when R%4==0 and Cc%4==0 (uint2 coalesced load -> uint32_t coalesced store).
// If y_row != nullptr, also stores non-transposed [R][Cc] FP8 in the same pass.
__global__ void cast_fp8_T_vec4_kernel(const bf16* __restrict__ x, uint8_t* __restrict__ y_row,
                                       uint8_t* __restrict__ y_col, int R, int Cc,
                                       const float* __restrict__ bmax, int nblks,
                                       float* __restrict__ inv, int e5) {
    __shared__ uint8_t t[32][36];
    const float fmax_ = e5 ? 57344.0f : 448.0f;
    const float am    = block_reduce_bmax(bmax, nblks);
    const float scale = fmax_ / am;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) *inv = am / fmax_;
    const __nv_fp8_interpretation_t fmt = e5 ? __NV_E5M2 : __NV_E4M3;

    const int tid = threadIdx.x;
    const int tile_c = blockIdx.x * 32;
    const int tile_r = blockIdx.y * 32;
    const int r_in = tid >> 3;
    const int c_in = (tid & 7) << 2;
    if (tile_r + r_in < R && tile_c + c_in < Cc) {
        uint2 u = *reinterpret_cast<const uint2*>(x + (size_t)(tile_r + r_in) * Cc + tile_c + c_in);
        float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
        uint32_t pk = __nv_cvt_float2_to_fp8x2(make_float2(a.x * scale, a.y * scale), __NV_SATFINITE, fmt)
                    | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(b.x * scale, b.y * scale), __NV_SATFINITE, fmt) << 16);
        *reinterpret_cast<uint32_t*>(&t[r_in][c_in]) = pk;
        if (y_row) {
            *reinterpret_cast<uint32_t*>(y_row + (size_t)(tile_r + r_in) * Cc + tile_c + c_in) = pk;
        }
    }
    __syncthreads();

    const int c_out = tid >> 3;
    const int r_out = (tid & 7) << 2;
    if (tile_c + c_out < Cc && tile_r + r_out < R) {
        uint32_t pk = (uint32_t)t[r_out + 0][c_out]
                    | ((uint32_t)t[r_out + 1][c_out] << 8)
                    | ((uint32_t)t[r_out + 2][c_out] << 16)
                    | ((uint32_t)t[r_out + 3][c_out] << 24);
        *reinterpret_cast<uint32_t*>(y_col + (size_t)(tile_c + c_out) * R + tile_r + r_out) = pk;
    }
}

// Pure 1-byte FP8 weight transpose W_q8[R][Cc] -> out[Cc][R] for pre-quantized backward weights.
__global__ void transpose_u8_vec4_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int R, int Cc) {
    __shared__ uint8_t t[32][36];
    const int tid = threadIdx.x;
    const int tile_c = blockIdx.x * 32;
    const int tile_r = blockIdx.y * 32;
    const int r_in = tid >> 3;
    const int c_in = (tid & 7) << 2;
    if (tile_r + r_in < R && tile_c + c_in < Cc) {
        *reinterpret_cast<uint32_t*>(&t[r_in][c_in]) =
            *reinterpret_cast<const uint32_t*>(src + (size_t)(tile_r + r_in) * Cc + tile_c + c_in);
    }
    __syncthreads();
    const int c_out = tid >> 3;
    const int r_out = (tid & 7) << 2;
    if (tile_c + c_out < Cc && tile_r + r_out < R) {
        uint32_t pk = (uint32_t)t[r_out + 0][c_out]
                    | ((uint32_t)t[r_out + 1][c_out] << 8)
                    | ((uint32_t)t[r_out + 2][c_out] << 16)
                    | ((uint32_t)t[r_out + 3][c_out] << 24);
        *reinterpret_cast<uint32_t*>(dst + (size_t)(tile_c + c_out) * R + tile_r + r_out) = pk;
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

static inline void launch_transpose_u8(const uint8_t* src, uint8_t* dst, int R, int Cc, cudaStream_t s) {
    if (((R | Cc) & 7) == 0 && ((((size_t)src | (size_t)dst) & 7) == 0)) {
        dim3 g((Cc + 63) / 64, (R + 63) / 64);
        transpose_u8_vec8_64_kernel<<<g, 256, 0, s>>>(src, dst, R, Cc);
    } else {
        dim3 g((Cc + 31) / 32, (R + 31) / 32);
        transpose_u8_vec4_kernel<<<g, 256, 0, s>>>(src, dst, R, Cc);
    }
}

// Launch zero-memset 2-stage partial amax reduction; returns nblks written in bmax.
template <bool FUSE_RELU2 = false>
static int launch_amax_partials(const bf16* x, int n, float* bmax, cudaStream_t s) {
    int blk = 256;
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

static void quant_fp8_T_strided(const bf16* x, uint8_t* y_col, int rows, int cols, int ld_in,
                                int e5, float* bmax, float* inv, cudaStream_t s) {
    int blk = 256;
    int cc8 = cols >> 3;
    int total8 = rows * cc8;
    int nblks = std::max(1, std::min((total8 + blk - 1) / blk, kMaxAmaxBlocks));
    amax_bf16_part_strided_vec8_kernel<<<nblks, blk, 0, s>>>(x, rows, cc8, ld_in, bmax);
    dim3 g((cols + 63) / 64, (rows + 63) / 64);
    cast_fp8_T_vec8_64_kernel<<<g, 256, 0, s>>>(x, nullptr, y_col, rows, cols, ld_in, bmax, nblks, inv, e5);
}

// src is [rows][cols]; if tr, dst is [cols][rows]. n = rows*cols.
static void quant_fp8(const bf16* x, uint8_t* y, int rows, int cols, bool tr, int e5,
                      float* bmax, float* inv, cudaStream_t s) {
    int n = rows * cols, blk = 256;
    int nblks = launch_amax_partials(x, n, bmax, s);
    bool v8 = ((n & 7) == 0) && ((((size_t)x & 15) == 0)) && ((((size_t)y & 7) == 0));
    if (!tr) {
        if (v8) {
            int n8 = n >> 3;
            cast_fp8_vec8_kernel<<<std::min((n8 + blk - 1) / blk, 512), blk, 0, s>>>(x, y, n8, bmax, nblks, inv, e5);
        } else {
            int n4 = n >> 2;
            cast_fp8_kernel<<<std::min((n4 + blk - 1) / blk, 512), blk, 0, s>>>(x, y, n4, bmax, nblks, inv, e5);
        }
    } else if (((rows | cols) & 7) == 0 && ((((size_t)x & 15) == 0)) && ((((size_t)y & 7) == 0))) {
        dim3 g((cols + 63) / 64, (rows + 63) / 64);
        cast_fp8_T_vec8_64_kernel<<<g, 256, 0, s>>>(x, nullptr, y, rows, cols, cols, bmax, nblks, inv, e5);
    } else if (((rows | cols) & 3) == 0 && ((((size_t)x & 7) == 0)) && ((((size_t)y & 3) == 0))) {
        dim3 g((cols + 31) / 32, (rows + 31) / 32);
        cast_fp8_T_vec4_kernel<<<g, 256, 0, s>>>(x, nullptr, y, rows, cols, bmax, nblks, inv, e5);
    } else {
        dim3 g((cols + 31) / 32, (rows + 31) / 32), b(32, 8);
        cast_fp8_T_kernel<<<g, b, 0, s>>>(x, y, rows, cols, bmax, nblks, inv, e5);
    }
}

static void quant_fp8_dual(const bf16* x, uint8_t* y_row, uint8_t* y_col,
                           int rows, int cols, int e5,
                           float* bmax, float* inv, cudaStream_t s) {
    int n = rows * cols;
    int nblks = launch_amax_partials(x, n, bmax, s);
    if (((rows | cols) & 7) == 0 && ((((size_t)x & 15) == 0)) &&
        ((((size_t)y_row & 7) == 0)) && ((((size_t)y_col & 7) == 0))) {
        dim3 g((cols + 63) / 64, (rows + 63) / 64);
        cast_fp8_T_vec8_64_kernel<<<g, 256, 0, s>>>(x, y_row, y_col, rows, cols, cols, bmax, nblks, inv, e5);
    } else if (((rows | cols) & 3) == 0 && ((((size_t)x & 7) == 0)) &&
               ((((size_t)y_row & 3) == 0)) && ((((size_t)y_col & 3) == 0))) {
        dim3 g((cols + 31) / 32, (rows + 31) / 32);
        cast_fp8_T_vec4_kernel<<<g, 256, 0, s>>>(x, y_row, y_col, rows, cols, bmax, nblks, inv, e5);
    } else {
        int blk = 256, n4 = n >> 2;
        cast_fp8_kernel<<<std::min((n4 + blk - 1) / blk, 512), blk, 0, s>>>(x, y_row, n4, bmax, nblks, inv, e5);
        dim3 g((cols + 31) / 32, (rows + 31) / 32), b(32, 8);
        cast_fp8_T_kernel<<<g, b, 0, s>>>(x, y_col, rows, cols, bmax, nblks, inv, e5);
    }
}

// Non-static wrapper so full_engine.cu can fill the per-layer FP8 weight caches.
void quant_fp8_device(const bf16* x, uint8_t* y, int rows, int cols, bool tr, int e5,
                      float* /*unused_amax*/, float* d_inv, cudaStream_t s) {
    quant_fp8(x, y, rows, cols, tr, e5, get_cublaslt().f8_bmax, d_inv, s);
}

static inline uint64_t fp8_plan_key(int M, int N, int K, int b_e5) {
    return ((uint64_t)(uint32_t)M)
         | ((uint64_t)(uint32_t)N << 16)
         | ((uint64_t)(uint32_t)K << 32)
         | ((uint64_t)(b_e5 & 1) << 48);
}

bool CublasLtEngine::run_fp8_plan(int M, int N, int K, int b_e5,
                                  const void* A_ptr, const float* a_sc,
                                  const void* B_ptr, const float* b_sc,
                                  bf16* C_ptr, float beta_, cudaStream_t s) const {
    const void* pa = a_sc;
    const void* pb = b_sc;
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_fp8, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa, sizeof(pa)));
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_fp8, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb, sizeof(pb)));

    const uint64_t key = fp8_plan_key(M, N, K, b_e5);
    auto it = fp8_plan_cache.find(key);
    size_t wsz = 32u << 20;
    if (it == fp8_plan_cache.end()) {
        Fp8GemmPlan plan;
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
    const Fp8GemmPlan& plan = it->second;
    if (!plan.valid) return false;
    float alpha = 1.f, beta = beta_;
    cublasStatus_t st = (cublasStatus_t)cublasLtMatmul(
        lt, op_fp8, &alpha, A_ptr, plan.la, B_ptr, plan.lb, &beta,
        C_ptr, plan.lc, C_ptr, plan.lc, &plan.algo, lt_ws, wsz, s);
    return st == CUBLAS_STATUS_SUCCESS;
}

void CublasLtEngine::gemm_fp8(int M, int N, int K, const bf16* X, const bf16* W, bf16* Y,
                              cudaStream_t s) const {
    gemm_fp8_ex(M, N, K, X, W, Y, false, false, false, 0.f, s);
}

// Y[M,N] = beta*Y + X[M,K] * W[N,K]^T. xT: X stored [K][M]. wT: W stored [K][N].
// grad: X is a gradient -> E5M2.
void CublasLtEngine::gemm_fp8_ex(int M, int N, int K, const bf16* X, const bf16* W, bf16* Y,
                                 bool xT, bool wT, bool grad, float beta_, cudaStream_t s) const {
    int e5 = grad ? 1 : 0;
    float* inv_x  = f8_stat + 8;
    float* inv_w  = f8_stat + 12;
    if (xT) quant_fp8(X, x8, K, M, true, e5, f8_bmax, inv_x, s);
    else    quant_fp8(X, x8, M, K, false, e5, f8_bmax, inv_x, s);
    if (wT) quant_fp8(W, w8, K, N, true, 0, f8_bmax, inv_w, s);
    else    quant_fp8(W, w8, N, K, false, 0, f8_bmax, inv_w, s);

    if (!run_fp8_plan(M, N, K, e5, w8, inv_w, x8, inv_x, Y, beta_, s)) {
        throw std::runtime_error("[cuBLASLt] no FP8 algo");
    }
}

void CublasLtEngine::quant_fp8_act(int M, int K, const bf16* X, uint8_t* x_q8_dst,
                                   uint8_t* X_q8_T, float* d_inv_x, cudaStream_t s) const {
    if (!fp8_fwd || M < 64 || (M % 16 != 0)) return;
    if (X_q8_T) quant_fp8_dual(X, x_q8_dst, X_q8_T, M, K, 0, f8_bmax, d_inv_x, s);
    else        quant_fp8(X, x_q8_dst, M, K, false, 0, f8_bmax, d_inv_x, s);
}

void CublasLtEngine::gemm_fp8_cached_prequant_x(int M, int N, int K,
                                                 const bf16* X_bf16, const bf16* W_bf16,
                                                 const uint8_t* X_q8, const float* d_inv_x,
                                                 const uint8_t* W_q8, const float* d_inv_w,
                                                 bf16* Y, cudaStream_t s) const {
    if (!fp8_fwd || (M < 64) || (M % 16 != 0)) {
        gemm({M, N, K}, X_bf16, W_bf16, Y, 1.f, 0.f, s);
        return;
    }
    if (!run_fp8_plan(M, N, K, 0, W_q8, d_inv_w, X_q8, d_inv_x, Y, 0.f, s)) {
        gemm({M, N, K}, X_bf16, W_bf16, Y, 1.f, 0.f, s);
    }
}

// ===========================================================================
// SM120 cuBLASLt NVFP4 (E2M1 + VEC16_UE4M3 swizzled 128x4 block-scale)
// ===========================================================================
__host__ __device__ __forceinline__ size_t sf_offset_nvfp4_lt(int r, int kb, int num_k_tiles) {
    int r_tile = r >> 7;
    int r_in   = r & 127;
    int k_tile = kb >> 2;
    int k_in   = kb & 3;
    return (size_t)(r_tile * num_k_tiles + k_tile) * 512u
         + (size_t)(r_in & 31) * 16u
         + (size_t)(r_in >> 5) * 4u
         + (size_t)k_in;
}

// Fast coalesced uint4 (8xBF16) -> uint32_t (8xE2M1) + swizzled UE4M3 block scale (16 elems/block)
template <bool FUSE_RELU2 = false>
__global__ void quant_nvfp4_vec_lt_kernel(
    const bf16* __restrict__ in,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf,
    const float* __restrict__ bmax, int nblks,
    float* __restrict__ out_scale,
    int R, int K, int num_k_tiles
) {
    const float g_amax = block_reduce_bmax(bmax, nblks);
    const float enc_scale = (6.0f * 448.0f) / g_amax;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        *out_scale = g_amax / (6.0f * 448.0f);
    }
    const int k8 = K >> 3; // number of uint4 (8-elem) groups per row
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total8 = R * k8;
    if (tid >= total8) return;
    const int r = tid / k8;
    const int c8 = tid - r * k8;
    const int kb = c8 >> 1; // 16-elem scale block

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
    f0.x *= enc_scale; f0.y *= enc_scale;
    f1.x *= enc_scale; f1.y *= enc_scale;
    f2.x *= enc_scale; f2.y *= enc_scale;
    f3.x *= enc_scale; f3.y *= enc_scale;

    float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    float am_nbr = __shfl_xor_sync(0xffffffff, am, 1);
    am = fmaxf(am, am_nbr);

    float sf_f = fminf(am / 6.0f, 448.0f);
    uint8_t sf_q = (uint8_t)__nv_cvt_float_to_fp8(sf_f, __NV_SATFINITE, __NV_E4M3);
    float sf_deq = __half2float(__nv_cvt_fp8_to_halfraw(sf_q, __NV_E4M3));
    float inv_sf = (sf_deq > 0.f) ? (1.0f / sf_deq) : 0.f;
    if ((c8 & 1) == 0) out_sf[sf_offset_nvfp4_lt(r, kb, num_k_tiles)] = sf_q;

    uint32_t p0 = __nv_cvt_float2_to_fp4x2(make_float2(f0.x * inv_sf, f0.y * inv_sf), __NV_E2M1, cudaRoundNearest);
    uint32_t p1 = __nv_cvt_float2_to_fp4x2(make_float2(f1.x * inv_sf, f1.y * inv_sf), __NV_E2M1, cudaRoundNearest);
    uint32_t p2 = __nv_cvt_float2_to_fp4x2(make_float2(f2.x * inv_sf, f2.y * inv_sf), __NV_E2M1, cudaRoundNearest);
    uint32_t p3 = __nv_cvt_float2_to_fp4x2(make_float2(f3.x * inv_sf, f3.y * inv_sf), __NV_E2M1, cudaRoundNearest);
    uint32_t packed = (p0 & 0xFF) | ((p1 & 0xFF) << 8) | ((p2 & 0xFF) << 16) | ((p3 & 0xFF) << 24);
    reinterpret_cast<uint32_t*>(out_fp4)[tid] = packed;
}

// Fast 32x32 SMEM tiled transpose BF16 [R, Cc] -> NVFP4 [Cc, R/2] + swizzled UE4M3 [Cc, R/16]
// (Optional dual-write: when out_row_fp4 != nullptr, also writes non-transposed [R, Cc/2] + SF in same pass!)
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

// Vectorized 64x64 SMEM-tiled transpose BF16 [R, Cc] -> NVFP4 [Cc, R/2] + swizzled UE4M3
// Uses coalesced 128-bit uint4 loads into padded SMEM ([64][68], __nv_bfloat162 aligned),
// register-local 16-element UE4M3 block scales, and contiguous 128-bit uint4 global stores.
// Optional dual-write: when out_row_fp4 != nullptr, also writes non-transposed [R, Cc/2] + SF.
// Requires R % 32 == 0, Cc % 32 == 0, 16-byte aligned pointers.
template <bool FUSE_RELU2 = false>
__global__ void quant_nvfp4_T_lt_kernel(
    const bf16* __restrict__ in,
    uint8_t* __restrict__ out_col_fp4,
    uint8_t* __restrict__ out_col_sf,
    uint8_t* __restrict__ out_row_fp4,
    uint8_t* __restrict__ out_row_sf,
    const float* __restrict__ bmax, int nblks,
    float* __restrict__ out_scale,
    int R, int Cc, int kt_col, int kt_row
) {
    __shared__ __align__(16) bf16 sm[64][68];
    const float g_amax = block_reduce_bmax(bmax, nblks);
    const float enc_scale = (6.0f * 448.0f) / g_amax;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        *out_scale = g_amax / (6.0f * 448.0f);
    }
    const int c0 = blockIdx.x * 64;
    const int r0 = blockIdx.y * 64;
    const int tid = threadIdx.x; // 256 threads

    // Phase A: 256 threads load 64x64 BF16 via 2x coalesced 128-bit uint4 loads each
    const int r_in0 = tid >> 3;       // 0..31
    const int c_in  = (tid & 7) << 3; // 0,8,..,56
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r_loc = r_in0 + p * 32;
        const int r = r0 + r_loc;
        const int c = c0 + c_in;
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
        // Row stride is 68*2=136 bytes (8-byte aligned): store as two aligned uint2 (__nv_bfloat162 pairs)
        *reinterpret_cast<uint2*>(&sm[r_loc][c_in + 0]) = make_uint2(u.x, u.y);
        *reinterpret_cast<uint2*>(&sm[r_loc][c_in + 4]) = make_uint2(u.z, u.w);
    }
    __syncthreads();

    // Phase B: threads 0..127 -> transposed out_col_fp4 (64 cols x 2 32-elem chunks = 128 uint4 stores)
    if (tid < 128) {
        const int c_off = tid & 63;
        const int seg   = tid >> 6;
        const int c = c0 + c_off;
        const int r_start = r0 + seg * 32;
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
            float inv0 = (d0 > 0.f) ? (1.0f / d0) : 0.f;
            float inv1 = (d1 > 0.f) ? (1.0f / d1) : 0.f;
            const int kb0 = r_start >> 4;
            out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 0, kt_col)] = sf0;
            out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 1, kt_col)] = sf1;
            // Zero trailing UE4M3 scale slots in the partial 64-elem tile so reused
            // cache buffers cannot leave stale 0x7F (NaN) bytes read by cuBLASLt.
            if (seg == 0 && (r_start + 32) == R) {
                out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 2, kt_col)] = 0;
                out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 3, kt_col)] = 0;
            }
            uint2 pk0 = pack_16_nvfp4(v0, inv0);
            uint2 pk1 = pack_16_nvfp4(v1, inv1);
            *reinterpret_cast<uint4*>(out_col_fp4 + (size_t)c * (R >> 1) + (r_start >> 1)) =
                make_uint4(pk0.x, pk0.y, pk1.x, pk1.y);
        }
    } else if (out_row_fp4) {
        // Threads 128..255 -> row-major out_row_fp4 (64 rows x 2 32-elem chunks = 128 uint4 stores)
        const int t2 = tid - 128;
        const int r_off = t2 & 63;
        const int seg   = t2 >> 6;
        const int r = r0 + r_off;
        const int c_start = c0 + seg * 32;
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
            float inv0 = (d0 > 0.f) ? (1.0f / d0) : 0.f;
            float inv1 = (d1 > 0.f) ? (1.0f / d1) : 0.f;
            const int kb0 = c_start >> 4;
            out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 0, kt_row)] = sf0;
            out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 1, kt_row)] = sf1;
            if (seg == 0 && (c_start + 32) == Cc) {
                out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 2, kt_row)] = 0;
                out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 3, kt_row)] = 0;
            }
            uint2 pk0 = pack_16_nvfp4(v0, inv0);
            uint2 pk1 = pack_16_nvfp4(v1, inv1);
            *reinterpret_cast<uint4*>(out_row_fp4 + (size_t)r * (Cc >> 1) + (c_start >> 1)) =
                make_uint4(pk0.x, pk0.y, pk1.x, pk1.y);
        }
    }
}

// ===========================================================================
// BitNet v2 Online 128-point Fast Walsh-Hadamard Transform (H^T = H, H^2 = I)
// ===========================================================================
__device__ __forceinline__ void fwht128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    // Stride 1 & 2 (register-local H_4 butterfly)
    float a = v0 + v1, b = v0 - v1;
    float c = v2 + v3, d = v2 - v3;
    v0 = a + c; v2 = a - c;
    v1 = b + d; v3 = b - d;
    // Strides 4..64 via warp shuffles
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float sgn = (lane & mask) ? -1.0f : 1.0f;
        float p0 = __shfl_xor_sync(0xffffffff, v0, mask);
        float p1 = __shfl_xor_sync(0xffffffff, v1, mask);
        float p2 = __shfl_xor_sync(0xffffffff, v2, mask);
        float p3 = __shfl_xor_sync(0xffffffff, v3, mask);
        v0 = sgn * v0 + p0;
        v1 = sgn * v1 + p1;
        v2 = sgn * v2 + p2;
        v3 = sgn * v3 + p3;
    }
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

template <bool FUSE_RELU2 = false>
__global__ void amax_fwht128_part_kernel(const bf16* __restrict__ x, int n_chunks, float* __restrict__ bmax) {
    __shared__ float sh[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float m = 0.f;
    for (int ch = blockIdx.x * 8 + warp; ch < n_chunks; ch += gridDim.x * 8) {
        uint2 u = reinterpret_cast<const uint2*>(x + (size_t)ch * 128 + (lane << 2))[0];
        float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
        if constexpr (FUSE_RELU2) {
            a.x = fmaxf(0.f, a.x); a.x *= a.x; a.y = fmaxf(0.f, a.y); a.y *= a.y;
            b.x = fmaxf(0.f, b.x); b.x *= b.x; b.y = fmaxf(0.f, b.y); b.y *= b.y;
        }
        fwht128_warp(a.x, a.y, b.x, b.y, lane);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) sh[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? sh[lane] : 0.f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, o));
        if (lane == 0) bmax[blockIdx.x] = bm;
    }
}

template <bool FUSE_RELU2 = false>
__global__ void quant_nvfp4_had128_vec_kernel(
    const bf16* __restrict__ in, uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf,
    const float* __restrict__ bmax, int nblks, float* __restrict__ out_scale,
    int R, int K, int kt
) {
    const float g_amax = block_reduce_bmax(bmax, nblks);
    const float enc_scale = (6.0f * 448.0f) / g_amax;
    if (blockIdx.x == 0 && threadIdx.x == 0) *out_scale = g_amax / (6.0f * 448.0f);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ch = blockIdx.x * 8 + warp;
    const int k_chunks = K >> 7;
    const int total_ch = R * k_chunks;
    if (ch >= total_ch) return;
    const int r = ch / k_chunks;
    const int ck = ch - r * k_chunks;

    uint2 u = reinterpret_cast<const uint2*>(in + (size_t)ch * 128 + (lane << 2))[0];
    float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
    float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
    if constexpr (FUSE_RELU2) {
        a.x = fmaxf(0.f, a.x); a.x *= a.x; a.y = fmaxf(0.f, a.y); a.y *= a.y;
        b.x = fmaxf(0.f, b.x); b.x *= b.x; b.y = fmaxf(0.f, b.y); b.y *= b.y;
    }
    fwht128_warp(a.x, a.y, b.x, b.y, lane);
    a.x *= enc_scale; a.y *= enc_scale;
    b.x *= enc_scale; b.y *= enc_scale;

    float am = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, 2));
    uint8_t sf_q = (uint8_t)__nv_cvt_float_to_fp8(fminf(am / 6.0f, 448.0f), __NV_SATFINITE, __NV_E4M3);
    float sf_deq = __half2float(__nv_cvt_fp8_to_halfraw(sf_q, __NV_E4M3));
    float inv_sf = (sf_deq > 0.f) ? (1.0f / sf_deq) : 0.f;
    if ((lane & 3) == 0) out_sf[sf_offset_nvfp4_lt(r, (ck << 3) + (lane >> 2), kt)] = sf_q;

    uint32_t p0 = __nv_cvt_float2_to_fp4x2(make_float2(a.x * inv_sf, a.y * inv_sf), __NV_E2M1, cudaRoundNearest);
    uint32_t p1 = __nv_cvt_float2_to_fp4x2(make_float2(b.x * inv_sf, b.y * inv_sf), __NV_E2M1, cudaRoundNearest);
    reinterpret_cast<uint16_t*>(out_fp4)[(size_t)ch * 32 + lane] =
        (uint16_t)((p0 & 0xFF) | ((p1 & 0xFF) << 8));
}

// 64x128 SMEM-tiled online FWHT-128 + NVFP4 transpose (+ optional dual-write row-major).
template <bool FUSE_RELU2 = false>
__global__ void quant_nvfp4_had128_T_kernel(
    const bf16* __restrict__ in,
    uint8_t* __restrict__ out_col_fp4, uint8_t* __restrict__ out_col_sf,
    uint8_t* __restrict__ out_row_fp4, uint8_t* __restrict__ out_row_sf,
    const float* __restrict__ bmax, int nblks, float* __restrict__ out_scale,
    int R, int Cc, int kt_col, int kt_row
) {
    __shared__ __align__(16) bf16 sm[64][132];
    const float g_amax = block_reduce_bmax(bmax, nblks);
    const float enc_scale = (6.0f * 448.0f) / g_amax;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        *out_scale = g_amax / (6.0f * 448.0f);
    }
    const int c0 = blockIdx.x * 128;
    const int r0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;

    // Phase A: 8 warps transform 64 rows of length 128 (8 rows/warp)
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int rl = warp + p * 8;
        const int r = r0 + rl;
        uint2 u = (r < R)
            ? *reinterpret_cast<const uint2*>(in + (size_t)r * Cc + c0 + (lane << 2))
            : make_uint2(0, 0);
        float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
        if constexpr (FUSE_RELU2) {
            a.x = fmaxf(0.f, a.x); a.x *= a.x; a.y = fmaxf(0.f, a.y); a.y *= a.y;
            b.x = fmaxf(0.f, b.x); b.x *= b.x; b.y = fmaxf(0.f, b.y); b.y *= b.y;
        }
        fwht128_warp(a.x, a.y, b.x, b.y, lane);
        uint2 out_u;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
        ob[0] = __float22bfloat162_rn(a);
        ob[1] = __float22bfloat162_rn(b);
        *reinterpret_cast<uint2*>(&sm[rl][lane << 2]) = out_u;
    }
    __syncthreads();

    // Phase B: transposed out_col_fp4 (128 cols x 2 32-elem chunks = 256 uint4 stores)
    {
        const int c_off = tid & 127;
        const int seg   = tid >> 7;
        const int c = c0 + c_off;
        const int r_start = r0 + seg * 32;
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
            float inv0 = (d0 > 0.f) ? (1.0f / d0) : 0.f;
            float inv1 = (d1 > 0.f) ? (1.0f / d1) : 0.f;
            const int kb0 = r_start >> 4;
            out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 0, kt_col)] = sf0;
            out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 1, kt_col)] = sf1;
            if (seg == 0 && (r_start + 32) == R) {
                out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 2, kt_col)] = 0;
                out_col_sf[sf_offset_nvfp4_lt(c, kb0 + 3, kt_col)] = 0;
            }
            uint2 pk0 = pack_16_nvfp4(v0, inv0);
            uint2 pk1 = pack_16_nvfp4(v1, inv1);
            *reinterpret_cast<uint4*>(out_col_fp4 + (size_t)c * (R >> 1) + (r_start >> 1)) =
                make_uint4(pk0.x, pk0.y, pk1.x, pk1.y);
        }
    }

    // Phase C: optional row-major out_row_fp4 (64 rows x 4 32-elem chunks = 256 uint4 stores)
    if (out_row_fp4) {
        const int r_off = tid & 63;
        const int seg   = tid >> 6;
        const int r = r0 + r_off;
        const int c_start = c0 + seg * 32;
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
            float inv0 = (d0 > 0.f) ? (1.0f / d0) : 0.f;
            float inv1 = (d1 > 0.f) ? (1.0f / d1) : 0.f;
            const int kb0 = c_start >> 4;
            out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 0, kt_row)] = sf0;
            out_row_sf[sf_offset_nvfp4_lt(r, kb0 + 1, kt_row)] = sf1;
            uint2 pk0 = pack_16_nvfp4(v0, inv0);
            uint2 pk1 = pack_16_nvfp4(v1, inv1);
            *reinterpret_cast<uint4*>(out_row_fp4 + (size_t)r * (Cc >> 1) + (c_start >> 1)) =
                make_uint4(pk0.x, pk0.y, pk1.x, pk1.y);
        }
    }
}

__global__ void fwht128_inplace_kernel(bf16* __restrict__ data, int n_chunks) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int ch = blockIdx.x * 8 + warp; ch < n_chunks; ch += gridDim.x * 8) {
        uint2* p = reinterpret_cast<uint2*>(data + (size_t)ch * 128 + (lane << 2));
        uint2 u = *p;
        float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
        fwht128_warp(a.x, a.y, b.x, b.y, lane);
        uint2 out_u;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
        ob[0] = __float22bfloat162_rn(a);
        ob[1] = __float22bfloat162_rn(b);
        *p = out_u;
    }
}

static inline void launch_fwht128_inplace(bf16* data, int R, int K, cudaStream_t s) {
    if ((K & 127) != 0) return;
    int n_chunks = R * (K >> 7);
    int grd = std::min((n_chunks + 7) >> 3, 4096);
    fwht128_inplace_kernel<<<grd, 256, 0, s>>>(data, n_chunks);
}

static inline int launch_amax_fwht128(const bf16* x, int R, int K, bool fuse_relu2, float* bmax, cudaStream_t s) {
    int n_ch = R * (K >> 7);
    int nblks = std::max(1, std::min((n_ch + 7) >> 3, kMaxAmaxBlocks));
    if (fuse_relu2) amax_fwht128_part_kernel<true><<<nblks, 256, 0, s>>>(x, n_ch, bmax);
    else            amax_fwht128_part_kernel<false><<<nblks, 256, 0, s>>>(x, n_ch, bmax);
    return nblks;
}

__global__ void combine_nvfp4_alpha_lt_kernel(const float* sa, const float* sb, float* out_alpha) {
    *out_alpha = (*sa) * (*sb);
}

static inline uint64_t nvfp4_plan_key(int M, int N, int K) {
    return ((uint64_t)(uint32_t)M)
         | ((uint64_t)(uint32_t)N << 16)
         | ((uint64_t)(uint32_t)K << 32);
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
        Fp8GemmPlan plan;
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
    const Fp8GemmPlan& plan = it->second;
    if (!plan.valid) return false;
    cublasStatus_t st = (cublasStatus_t)cublasLtMatmul(
        lt, op_nvfp4, d_alpha, A_fp4, plan.la, B_fp4, plan.lb, d_beta,
        C_ptr, plan.lc, C_ptr, plan.lc, &plan.algo, lt_ws, wsz, s);
    return st == CUBLAS_STATUS_SUCCESS;
}

static inline size_t align256(size_t x) { return (x + 255u) & ~255u; }

bool CublasLtEngine::get_cached_nvfp4_w(const bf16* W, int N, int K, bool trans,
                                        uint8_t** out_fp4, uint8_t** out_sf, float** out_d_s, cudaStream_t s) const {
    if (!nvfp4_w_pool) return false;
    auto& slot = nvfp4_w_cache[W];
    if (!trans) {
        if (!slot.w) {
            const int kt = ((K >> 4) + 3) >> 2;
            size_t d_sz = align256((size_t)N * (K >> 1));
            size_t s_sz = align256((size_t)((N + 127) >> 7) * kt * 512u);
            size_t need = d_sz + s_sz + 256u;
            if (nvfp4_w_pool_used + need > nvfp4_w_pool_bytes) return false;
            uint8_t* base = nvfp4_w_pool + nvfp4_w_pool_used;
            const_cast<CublasLtEngine*>(this)->nvfp4_w_pool_used += need;
            slot.w = base;
            slot.w_sf = base + d_sz;
            slot.d_sw = reinterpret_cast<float*>(base + d_sz + s_sz);
        }
        if (slot.epoch_w != nvfp4_epoch) {
            const int kt = ((K >> 4) + 3) >> 2;
            int nb = launch_amax_partials(W, N * K, f8_bmax, s);
            int total8 = N * (K >> 3);
            quant_nvfp4_vec_lt_kernel<<<(total8 + 255) >> 8, 256, 0, s>>>(W, slot.w, slot.w_sf, f8_bmax, nb, slot.d_sw, N, K, kt);
            slot.epoch_w = nvfp4_epoch;
        }
        *out_fp4 = slot.w; *out_sf = slot.w_sf; *out_d_s = slot.d_sw;
        return true;
    } else {
        // Transposed W[N, K] -> W^T[K, N] (reduction dim is N, output dim is K)
        if (!slot.wT) {
            const int kt = ((N >> 4) + 3) >> 2;
            size_t d_sz = align256((size_t)K * (N >> 1));
            size_t s_sz = align256((size_t)((K + 127) >> 7) * kt * 512u);
            size_t need = d_sz + s_sz + 256u;
            if (nvfp4_w_pool_used + need > nvfp4_w_pool_bytes) return false;
            uint8_t* base = nvfp4_w_pool + nvfp4_w_pool_used;
            const_cast<CublasLtEngine*>(this)->nvfp4_w_pool_used += need;
            slot.wT = base;
            slot.wT_sf = base + d_sz;
            slot.d_swT = reinterpret_cast<float*>(base + d_sz + s_sz);
        }
        if (slot.epoch_wT != nvfp4_epoch) {
            const int kt = ((N >> 4) + 3) >> 2;
            int nb = launch_amax_partials(W, N * K, f8_bmax, s);
            quant_nvfp4_T_lt_kernel<<<dim3((K + 63) >> 6, (N + 63) >> 6), 256, 0, s>>>(
                W, slot.wT, slot.wT_sf, nullptr, nullptr, f8_bmax, nb, slot.d_swT, N, K, kt, 0);
            slot.epoch_wT = nvfp4_epoch;
        }
        *out_fp4 = slot.wT; *out_sf = slot.wT_sf; *out_d_s = slot.d_swT;
        return true;
    }
}

static inline bool nvfp4_xT_fits_q8(int M_tok, int D_in) {
    if (M_tok < 32 || D_in < 128 || (M_tok & 31) || (D_in & 127)) return false;
    const int kt_m = ((M_tok >> 4) + 3) >> 2;
    size_t d_sz = align256((size_t)M_tok * (D_in >> 1));
    size_t s_sz = (size_t)((D_in + 127) >> 7) * kt_m * 512u;
    return (d_sz + s_sz) <= (size_t)M_tok * D_in;
}

bool CublasLtEngine::can_nvfp4_fuse_relu2(int M, int N, int K) const {
    return (!fp8_fwd) && nvfp4_fwd && op_nvfp4 && nvfp4_stat &&
           M >= 64 && N >= 64 && K >= 64 &&
           ((M | N | K) & 31) == 0 && nvfp4_xT_fits_q8(M, K) &&
           (size_t)M * K / 2 <= (16u << 20) && (size_t)N * K / 2 <= (16u << 20);
}

bool CublasLtEngine::gemm_nvfp4(int M, int N, int K, const bf16* X, const bf16* W,
                                bool xT, bool wT, bf16* Y, float beta_, cudaStream_t s,
                                bool fuse_relu2, bool hadamard) const {
    if (!op_nvfp4 || !nvfp4_stat) return false;
    if (M < 64 || N < 64 || K < 64 || (M & 15) || (N & 15) || (K & 31)) return false;
    if (hadamard && (xT || wT || (K & 127) != 0)) return false;
    if ((size_t)M * K / 2 > (16u << 20) || (size_t)N * K / 2 > (16u << 20)) return false;
    const int kt = ((K >> 4) + 3) >> 2;
    const size_t sf_a_sz = (size_t)((N + 127) >> 7) * kt * 512u;
    const size_t sf_b_sz = (size_t)((M + 127) >> 7) * kt * 512u;
    if (sf_a_sz > (8u << 20) || sf_b_sz > (8u << 20)) return false;

    uint8_t* sf_a = reinterpret_cast<uint8_t*>(lt_ws) + (16u << 20);
    uint8_t* sf_b = reinterpret_cast<uint8_t*>(lt_ws) + (24u << 20);
    float* d_beta  = (beta_ == 0.0f) ? (nvfp4_stat + 0) : (nvfp4_stat + 1);
    float* d_alpha = nvfp4_stat + 2;
    float* d_sa    = nvfp4_stat + 3;
    float* d_sb    = nvfp4_stat + 4;

    uint8_t* w_ptr = w8;
    uint8_t* w_sf_ptr = sf_a;
    float* w_s_ptr = d_sa;
    if (!wT && !xT && get_cached_nvfp4_w(W, N, K, false, &w_ptr, &w_sf_ptr, &w_s_ptr, s)) {
        // Cached hit! Zero W quant launches.
    } else if (wT) {
        int nb = launch_amax_partials(W, K * N, f8_bmax, s);
        quant_nvfp4_T_lt_kernel<false><<<dim3((N + 63) >> 6, (K + 63) >> 6), 256, 0, s>>>(
            W, w8, sf_a, nullptr, nullptr, f8_bmax, nb, d_sa, K, N, kt, 0);
    } else {
        int nb = launch_amax_partials(W, N * K, f8_bmax, s);
        int total8 = N * (K >> 3);
        quant_nvfp4_vec_lt_kernel<false><<<(total8 + 255) >> 8, 256, 0, s>>>(W, w8, sf_a, f8_bmax, nb, d_sa, N, K, kt);
    }
    if (xT) {
        int nb = launch_amax_partials(X, K * M, f8_bmax, s);
        quant_nvfp4_T_lt_kernel<false><<<dim3((M + 63) >> 6, (K + 63) >> 6), 256, 0, s>>>(
            X, x8, sf_b, nullptr, nullptr, f8_bmax, nb, d_sb, K, M, kt, 0);
    } else if (hadamard) {
        int nb = launch_amax_fwht128(X, M, K, fuse_relu2, f8_bmax, s);
        int grd = (M * (K >> 7) + 7) >> 3;
        if (fuse_relu2)
            quant_nvfp4_had128_vec_kernel<true><<<grd, 256, 0, s>>>(X, x8, sf_b, f8_bmax, nb, d_sb, M, K, kt);
        else
            quant_nvfp4_had128_vec_kernel<false><<<grd, 256, 0, s>>>(X, x8, sf_b, f8_bmax, nb, d_sb, M, K, kt);
    } else {
        int total8 = M * (K >> 3);
        if (fuse_relu2) {
            int nb = launch_amax_partials<true>(X, M * K, f8_bmax, s);
            quant_nvfp4_vec_lt_kernel<true><<<(total8 + 255) >> 8, 256, 0, s>>>(X, x8, sf_b, f8_bmax, nb, d_sb, M, K, kt);
        } else {
            int nb = launch_amax_partials<false>(X, M * K, f8_bmax, s);
            quant_nvfp4_vec_lt_kernel<false><<<(total8 + 255) >> 8, 256, 0, s>>>(X, x8, sf_b, f8_bmax, nb, d_sb, M, K, kt);
        }
    }
    combine_nvfp4_alpha_lt_kernel<<<1, 1, 0, s>>>(w_s_ptr, d_sb, d_alpha);
    return run_nvfp4_plan(M, N, K, w_ptr, w_sf_ptr, x8, sf_b, Y, d_alpha, d_beta, s);
}

bool CublasLtEngine::bwd_proj_nvfp4_cached(int M_tok, int D_out, int D_in, const bf16* dY,
                                           const bf16* X_bf16, const uint8_t* X_q8_T, const float* d_inv_x,
                                           const bf16* W_bf16,
                                           bf16* dW, bf16* dX, float beta_dw, float beta_dx,
                                           bool skip_dx, cudaStream_t s, bool hadamard_in) const {
    if (!op_nvfp4 || !nvfp4_stat) return false;
    if (M_tok < 64 || D_out < 64 || D_in < 64 || ((M_tok | D_out | D_in) & 31) != 0) return false;
    if (hadamard_in && ((D_in & 127) != 0 || beta_dx != 0.0f)) return false;
    if ((size_t)M_tok * D_out / 2 > (16u << 20) || (size_t)M_tok * D_in / 2 > (16u << 20)) return false;

    const int kt_m = ((M_tok >> 4) + 3) >> 2;
    const int kt_out = ((D_out >> 4) + 3) >> 2;
    uint8_t* sf_dy_T = reinterpret_cast<uint8_t*>(lt_ws) + (16u << 20);
    uint8_t* sf_dy   = reinterpret_cast<uint8_t*>(lt_ws) + (20u << 20);
    uint8_t* sf_x_T  = reinterpret_cast<uint8_t*>(lt_ws) + (24u << 20);
    float* d_alpha   = nvfp4_stat + 2;
    float* d_sdy     = nvfp4_stat + 5;
    float* d_sxT     = nvfp4_stat + 6;
    float* d_beta_dw = (beta_dw == 0.0f) ? (nvfp4_stat + 0) : (nvfp4_stat + 1);
    float* d_beta_dx = (beta_dx == 0.0f) ? (nvfp4_stat + 0) : (nvfp4_stat + 1);

    // 1. Dual-quantize dY[M_tok, D_out] -> dY_T (x8_T) and dY (x8) in ONE 64x64 pass!
    int nb_dy = launch_amax_partials(dY, M_tok * D_out, f8_bmax, s);
    quant_nvfp4_T_lt_kernel<<<dim3((D_out + 63) >> 6, (M_tok + 63) >> 6), 256, 0, s>>>(
        dY, x8_T, sf_dy_T, skip_dx ? nullptr : x8, skip_dx ? nullptr : sf_dy,
        f8_bmax, nb_dy, d_sdy, M_tok, D_out, kt_m, kt_out);

    // 2. Reuse cached X_nvfp4_T (already Hadamard-rotated when hadamard_in=true!)
    const uint8_t* xT_ptr = w8;
    const uint8_t* xT_sf  = sf_x_T;
    const float*   xT_sc  = d_sxT;
    if (X_q8_T && d_inv_x && nvfp4_xT_fits_q8(M_tok, D_in)) {
        xT_ptr = X_q8_T;
        xT_sf  = X_q8_T + align256((size_t)M_tok * (D_in >> 1));
        xT_sc  = d_inv_x;
    } else if (hadamard_in) {
        int nb_x = launch_amax_fwht128(X_bf16, M_tok, D_in, false, f8_bmax, s);
        quant_nvfp4_had128_T_kernel<false><<<dim3(D_in >> 7, (M_tok + 63) >> 6), 256, 0, s>>>(
            X_bf16, w8, sf_x_T, nullptr, nullptr, f8_bmax, nb_x, d_sxT, M_tok, D_in, kt_m, 0);
    } else {
        int nb_x = launch_amax_partials(X_bf16, M_tok * D_in, f8_bmax, s);
        quant_nvfp4_T_lt_kernel<<<dim3((D_in + 63) >> 6, (M_tok + 63) >> 6), 256, 0, s>>>(
            X_bf16, w8, sf_x_T, nullptr, nullptr, f8_bmax, nb_x, d_sxT, M_tok, D_in, kt_m, 0);
    }
    combine_nvfp4_alpha_lt_kernel<<<1, 1, 0, s>>>(xT_sc, d_sdy, d_alpha);
    if (!run_nvfp4_plan(D_out, D_in, M_tok, xT_ptr, xT_sf, x8_T, sf_dy_T, dW, d_alpha, d_beta_dw, s)) {
        gemm_tn({D_out, D_in, M_tok}, dY, X_bf16, dW, 1.0f, beta_dw, s);
    }

    // 3. dX = beta*dX + dY @ W using cached W^T; if hadamard_in, apply symmetric H to dX!
    if (!skip_dx) {
        uint8_t* wT_ptr = w8; uint8_t* wT_sf = sf_x_T; float* d_swT = d_sxT;
        if (!get_cached_nvfp4_w(W_bf16, D_out, D_in, true, &wT_ptr, &wT_sf, &d_swT, s)) {
            int nb_w = launch_amax_partials(W_bf16, D_out * D_in, f8_bmax, s);
            quant_nvfp4_T_lt_kernel<<<dim3((D_in + 63) >> 6, (D_out + 63) >> 6), 256, 0, s>>>(
                W_bf16, w8, sf_x_T, nullptr, nullptr, f8_bmax, nb_w, d_sxT, D_out, D_in, kt_out, 0);
            wT_ptr = w8; wT_sf = sf_x_T; d_swT = d_sxT;
        }
        combine_nvfp4_alpha_lt_kernel<<<1, 1, 0, s>>>(d_swT, d_sdy, d_alpha);
        if (!run_nvfp4_plan(M_tok, D_in, D_out, wT_ptr, wT_sf, x8, sf_dy, dX, d_alpha, d_beta_dx, s)) {
            gemm_nn({M_tok, D_in, D_out}, dY, W_bf16, dX, 1.0f, beta_dx, s);
        }
        if (hadamard_in) {
            launch_fwht128_inplace(dX, M_tok, D_in, s);
        }
    }
    return true;
}

// gemm_fp8_cached: W already quantized in W_q8 (E4M3, [N,K] row-major), d_inv_w device ptr to inv scale.
// Quantizes X (E4M3) on the fly. C[M,N] = X[M,K] * W[N,K]^T.
void CublasLtEngine::gemm_fp8_cached(int M, int N, int K,
                                      const bf16* X, const bf16* W_bf16,
                                      const uint8_t* W_q8, const float* d_inv_w,
                                      bf16* Y, cudaStream_t s, bool fuse_relu2, bool hadamard) const {
    if (!fp8_fwd && nvfp4_fwd) {
        if (gemm_nvfp4(M, N, K, X, W_bf16, false, false, Y, 0.f, s, fuse_relu2, hadamard)) return;
        if (hadamard && (K & 127) == 0 && (size_t)M * K * sizeof(bf16) <= (16u << 20)) {
            bf16* tmp = reinterpret_cast<bf16*>(x8);
            CUDA_CHECK(cudaMemcpyAsync(tmp, X, (size_t)M * K * sizeof(bf16), cudaMemcpyDeviceToDevice, s));
            launch_fwht128_inplace(tmp, M, K, s);
            gemm({M, N, K}, tmp, W_bf16, Y, 1.f, 0.f, s);
            return;
        }
        gemm({M, N, K}, X, W_bf16, Y, 1.f, 0.f, s);
        return;
    }
    if (!fp8_fwd || (M < 64) || (M % 16 != 0)) {
        gemm({M, N, K}, X, W_bf16, Y, 1.f, 0.f, s);
        return;
    }
    quant_fp8(X, x8, M, K, false, 0, f8_bmax, f8_stat + 8, s);
    if (!run_fp8_plan(M, N, K, 0, W_q8, d_inv_w, x8, f8_stat + 8, Y, 0.f, s)) {
        gemm({M, N, K}, X, W_bf16, Y, 1.f, 0.f, s);
    }
}

void CublasLtEngine::gemm_fp8_cached_dual(int M, int N, int K,
                                           const bf16* X, const bf16* W_bf16,
                                           const uint8_t* W_q8, const float* d_inv_w,
                                           bf16* Y, uint8_t* X_q8_T, float* d_inv_x, cudaStream_t s,
                                           bool fuse_relu2, bool hadamard) const {
    if (!fp8_fwd && nvfp4_fwd) {
        if (op_nvfp4 && nvfp4_stat && X_q8_T && d_inv_x &&
            M >= 64 && N >= 64 && K >= 64 &&
            ((M | N | K) & 31) == 0 && (!hadamard || (K & 127) == 0) && nvfp4_xT_fits_q8(M, K) &&
            (size_t)M * K / 2 <= (16u << 20) && (size_t)N * K / 2 <= (16u << 20)) {
            const int kt_m = ((M >> 4) + 3) >> 2;
            const int kt_k = ((K >> 4) + 3) >> 2;
            uint8_t* xT_sf = X_q8_T + align256((size_t)M * (K >> 1));
            uint8_t* sf_b  = reinterpret_cast<uint8_t*>(lt_ws) + (24u << 20);
            uint8_t* sf_a  = reinterpret_cast<uint8_t*>(lt_ws) + (16u << 20);
            float* d_alpha = nvfp4_stat + 2;
            float* d_sa    = nvfp4_stat + 3;
            float* d_beta0 = nvfp4_stat + 0;
            uint8_t* w_ptr = w8; uint8_t* w_sf_ptr = sf_a; float* w_s_ptr = d_sa;
            if (!get_cached_nvfp4_w(W_bf16, N, K, false, &w_ptr, &w_sf_ptr, &w_s_ptr, s)) {
                int nb_w = launch_amax_partials(W_bf16, N * K, f8_bmax, s);
                int total8 = N * (K >> 3);
                quant_nvfp4_vec_lt_kernel<false><<<(total8 + 255) >> 8, 256, 0, s>>>(W_bf16, w8, sf_a, f8_bmax, nb_w, d_sa, N, K, kt_k);
            }
            if (hadamard) {
                int nb_x = launch_amax_fwht128(X, M, K, fuse_relu2, f8_bmax, s);
                if (fuse_relu2)
                    quant_nvfp4_had128_T_kernel<true><<<dim3(K >> 7, (M + 63) >> 6), 256, 0, s>>>(
                        X, X_q8_T, xT_sf, x8, sf_b, f8_bmax, nb_x, d_inv_x, M, K, kt_m, kt_k);
                else
                    quant_nvfp4_had128_T_kernel<false><<<dim3(K >> 7, (M + 63) >> 6), 256, 0, s>>>(
                        X, X_q8_T, xT_sf, x8, sf_b, f8_bmax, nb_x, d_inv_x, M, K, kt_m, kt_k);
            } else if (fuse_relu2) {
                int nb_x = launch_amax_partials<true>(X, M * K, f8_bmax, s);
                quant_nvfp4_T_lt_kernel<true><<<dim3((K + 63) >> 6, (M + 63) >> 6), 256, 0, s>>>(
                    X, X_q8_T, xT_sf, x8, sf_b, f8_bmax, nb_x, d_inv_x, M, K, kt_m, kt_k);
            } else {
                int nb_x = launch_amax_partials<false>(X, M * K, f8_bmax, s);
                quant_nvfp4_T_lt_kernel<false><<<dim3((K + 63) >> 6, (M + 63) >> 6), 256, 0, s>>>(
                    X, X_q8_T, xT_sf, x8, sf_b, f8_bmax, nb_x, d_inv_x, M, K, kt_m, kt_k);
            }
            combine_nvfp4_alpha_lt_kernel<<<1, 1, 0, s>>>(w_s_ptr, d_inv_x, d_alpha);
            if (run_nvfp4_plan(M, N, K, w_ptr, w_sf_ptr, x8, sf_b, Y, d_alpha, d_beta0, s)) return;
        }
        if (gemm_nvfp4(M, N, K, X, W_bf16, false, false, Y, 0.f, s, fuse_relu2, hadamard)) return;
        if (hadamard && (K & 127) == 0 && (size_t)M * K * sizeof(bf16) <= (16u << 20)) {
            bf16* tmp = reinterpret_cast<bf16*>(x8);
            CUDA_CHECK(cudaMemcpyAsync(tmp, X, (size_t)M * K * sizeof(bf16), cudaMemcpyDeviceToDevice, s));
            launch_fwht128_inplace(tmp, M, K, s);
            gemm({M, N, K}, tmp, W_bf16, Y, 1.f, 0.f, s);
            return;
        }
        gemm({M, N, K}, X, W_bf16, Y, 1.f, 0.f, s);
        return;
    }
    if (!fp8_fwd || (M < 64) || (M % 16 != 0)) {
        gemm({M, N, K}, X, W_bf16, Y, 1.f, 0.f, s);
        return;
    }
    quant_fp8_dual(X, x8, X_q8_T, M, K, 0, f8_bmax, d_inv_x, s);
    if (!run_fp8_plan(M, N, K, 0, W_q8, d_inv_w, x8, d_inv_x, Y, 0.f, s)) {
        gemm({M, N, K}, X, W_bf16, Y, 1.f, 0.f, s);
    }
}

void CublasLtEngine::gemm_fp8_bwd_dx(int M, int N, int K,
                                       const bf16* dY, const bf16* W_bf16,
                                       const uint8_t* W_q8, const float* d_inv_w,
                                       bf16* dX, cudaStream_t s, float beta_) const {
    GemmDesc d = {M, N, K};
    const long long L = 16LL << 20;
    bool ok = fp8_bwd && fp8_fwd && W_q8 && d_inv_w &&
              M >= 64 && N >= 64 && K >= 64 &&
              (M % 16 == 0) && (N % 16 == 0) && (K % 16 == 0) &&
              (long long)N * K <= L && (long long)M * K <= L &&
              ((K | N) & 3) == 0;
    if (!ok) {
        gemm_nn(d, dY, W_bf16, dX, 1.0f, beta_, s);
        return;
    }

    quant_fp8(dY, x8, M, K, false, 1, f8_bmax, f8_stat + 8, s);
    launch_transpose_u8(W_q8, w8, K, N, s);
    if (!run_fp8_plan(M, N, K, 1, w8, d_inv_w, x8, f8_stat + 8, dX, beta_, s)) {
        gemm_nn(d, dY, W_bf16, dX, 1.0f, beta_, s);
    }
}

void CublasLtEngine::bwd_proj_fp8_cached(int M_tok, int D_out, int D_in, const bf16* dY,
                                         const bf16* X_bf16, const uint8_t* X_q8_T, const float* d_inv_x,
                                         const bf16* W_bf16, const uint8_t* W_q8,   const float* d_inv_w,
                                         bf16* dW, bf16* dX, float beta_dw, float beta_dx,
                                         bool skip_dx, cudaStream_t s, bool hadamard_in) const {
    const long long L = 16LL << 20;
    bool fp8_cache_ok = fp8_bwd && fp8_fwd && X_q8_T && d_inv_x && W_q8 && d_inv_w &&
                        M_tok >= 64 && D_out >= 64 && D_in >= 64 &&
                        ((M_tok | D_out | D_in) & 15) == 0 &&
                        (long long)D_out * D_in <= L &&
                        (long long)M_tok * D_out <= L &&
                        (long long)M_tok * D_in <= L;
    if (fp8_cache_ok) {
        float* inv_dy = f8_stat + 8;
        if (skip_dx) {
            quant_fp8(dY, x8_T, M_tok, D_out, true, 1, f8_bmax, inv_dy, s);
        } else {
            quant_fp8_dual(dY, x8, x8_T, M_tok, D_out, 1, f8_bmax, inv_dy, s);
        }
        bool dw_ok = run_fp8_plan(D_out, D_in, M_tok, 1, X_q8_T, d_inv_x, x8_T, inv_dy, dW, beta_dw, s);
        if (!dw_ok) {
            gemm_tn({D_out, D_in, M_tok}, dY, X_bf16, dW, 1.0f, beta_dw, s);
        }
        if (!skip_dx) {
            launch_transpose_u8(W_q8, w8, D_out, D_in, s);
            if (!run_fp8_plan(M_tok, D_in, D_out, 1, w8, d_inv_w, x8, inv_dy, dX, beta_dx, s)) {
                gemm_nn({M_tok, D_in, D_out}, dY, W_bf16, dX, 1.0f, beta_dx, s);
            }
        }
        return;
    }

    if (nvfp4_bwd && !fp8_bwd) {
        if (bwd_proj_nvfp4_cached(M_tok, D_out, D_in, dY, X_bf16, X_q8_T, d_inv_x, W_bf16, dW, dX, beta_dw, beta_dx, skip_dx, s, hadamard_in))
            return;
    }

    if (hadamard_in && (D_in & 127) == 0 && (size_t)M_tok * D_in * sizeof(bf16) <= (16u << 20)) {
        bf16* tmp = reinterpret_cast<bf16*>(x8);
        CUDA_CHECK(cudaMemcpyAsync(tmp, X_bf16, (size_t)M_tok * D_in * sizeof(bf16), cudaMemcpyDeviceToDevice, s));
        launch_fwht128_inplace(tmp, M_tok, D_in, s);
        gemm_tn({D_out, D_in, M_tok}, dY, tmp, dW, 1.0f, beta_dw, s);
        if (!skip_dx) {
            gemm_nn({M_tok, D_in, D_out}, dY, W_bf16, dX, 1.0f, beta_dx, s);
            if (beta_dx == 0.0f) launch_fwht128_inplace(dX, M_tok, D_in, s);
        }
        return;
    }

    gemm_tn({D_out, D_in, M_tok}, dY, X_bf16, dW, 1.0f, beta_dw, s);
    if (!skip_dx) {
        gemm_fp8_bwd_dx(M_tok, D_in, D_out, dY, W_bf16, W_q8, d_inv_w, dX, s, beta_dx);
    }
}

bool CublasLtEngine::grouped_expert_bf16(const bf16* X, const bf16* W, bf16* Y,
                                         const int* counts, const int* offsets,
                                         int E, int N, int K, cudaStream_t s) const {
    if (!grouped_supported) return false;
    if (E <= 0 || E > grouped_capacity) return false;
    std::vector<void*> ptrs((size_t)E * 3);
    std::vector<int> dims((size_t)E * 7);
    int* a_rows = dims.data() + 0 * E, *a_cols = dims.data() + 1 * E, *a_ld = dims.data() + 2 * E;
    int* b_rows = dims.data() + 3 * E, *b_ld = dims.data() + 4 * E;
    int* c_rows = dims.data() + 5 * E, *c_ld = dims.data() + 6 * E;
    for (int e = 0; e < E; ++e) {
        ptrs[e] = (void*)(W + (size_t)e * N * K);
        ptrs[E + e] = (void*)(X + (size_t)offsets[e] * K);
        ptrs[2 * E + e] = (void*)(Y + (size_t)offsets[e] * N);
        a_rows[e] = K; a_cols[e] = N; a_ld[e] = K;
        b_rows[e] = K; b_ld[e] = K;
        c_rows[e] = N; c_ld[e] = N;
    }
    CUDA_CHECK(cudaMemcpyAsync(grouped_ptrs_dev, ptrs.data(), ptrs.size() * sizeof(void*),
                               cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(grouped_dims_dev, dims.data(), dims.size() * sizeof(int),
                               cudaMemcpyHostToDevice, s));

    cublasLtMatrixLayout_t la, lb, lc;
    CUBLAS_CHECK((cublasStatus_t)cublasLtGroupedMatrixLayoutCreate(
        &la, CUDA_R_16BF, E, grouped_dims_dev + 0 * E,
        grouped_dims_dev + 1 * E, grouped_dims_dev + 2 * E));
    CUBLAS_CHECK((cublasStatus_t)cublasLtGroupedMatrixLayoutCreate(
        &lb, CUDA_R_16BF, E, grouped_dims_dev + 3 * E,
        counts, grouped_dims_dev + 4 * E));
    CUBLAS_CHECK((cublasStatus_t)cublasLtGroupedMatrixLayoutCreate(
        &lc, CUDA_R_16BF, E, grouped_dims_dev + 5 * E,
        counts, grouped_dims_dev + 6 * E));

    cublasLtMatmulDesc_t op;
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t T = CUBLAS_OP_T, Nn = CUBLAS_OP_N;
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof(T)));
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &Nn, sizeof(Nn)));

    cublasLtMatmulPreference_t pref;
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulPreferenceCreate(&pref));
    size_t wsz = 32u << 20;
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)));
    cublasLtMatmulHeuristicResult_t r{}; int n = 0;
    cublasStatus_t hs = (cublasStatus_t)cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 1, &r, &n);
    if (hs != CUBLAS_STATUS_SUCCESS || !n) {
        grouped_supported = false;
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
        cublasLtMatmulDescDestroy(op);
        return false;
    }
    float alpha = 1.f, beta = 0.f;
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmul(
        lt, op, &alpha, grouped_ptrs_dev, la,
        (char*)grouped_ptrs_dev + (size_t)E * sizeof(void*), lb,
        &beta, (char*)grouped_ptrs_dev + (size_t)2 * E * sizeof(void*), lc,
        (char*)grouped_ptrs_dev + (size_t)2 * E * sizeof(void*), lc,
        &r.algo, lt_ws, wsz, s));
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(op);
    return true;
}


// ---------------------------------------------------------------------------
static CublasLtEngine g_cublaslt;
CublasLtEngine& get_cublaslt() { return g_cublaslt; }

// ---------------------------------------------------------------------------
// init — create cuBLAS handle, enable tensor ops
// ---------------------------------------------------------------------------
void CublasLtEngine::init(const JarvisConfig& cfg) {
    fp8_plan_cache.clear();
    fp8_plan_cache.reserve(512);
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK((cublasStatus_t)cublasLtCreate(&lt));
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescCreate(&op_fp8, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t T = CUBLAS_OP_T, Nn = CUBLAS_OP_N;
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_fp8, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof(T)));
    CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_fp8, CUBLASLT_MATMUL_DESC_TRANSB, &Nn, sizeof(Nn)));
    cudaMalloc(&lt_ws, 32u << 20);
    cudaMemset(lt_ws, 0, 32u << 20);
    cudaMalloc(&x8, 16u << 20);
    cudaMalloc(&x8_T, 16u << 20);
    cudaMalloc(&w8, 16u << 20);
    cudaMalloc(&f8_stat, 16 * sizeof(float));  // 4x 16-byte aligned scalar slots
    cudaMalloc(&f8_bmax, kMaxAmaxBlocks * sizeof(float));
    grouped_capacity = cfg.n_experts;
    cudaMalloc(&grouped_ptrs_dev, (size_t)grouped_capacity * 3 * sizeof(void*));
    cudaMalloc(&grouped_dims_dev, (size_t)grouped_capacity * 7 * sizeof(int));
    int device = 0;
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    // The experimental cuBLASLt grouped GEMM is unsupported on SM120 in the
    // deployed CUDA stack. Keep its BF16 dispatch off there; sparse MoE uses
    // the validated cached-FP8 per-expert path instead.
    grouped_supported = !(props.major == 12 && props.minor == 0);
    if (!grouped_supported)
        printf("[cuBLAS] Grouped expert GEMM disabled on SM120; using sparse FP8 fallback.\n");
    const char* nvfp4_env = std::getenv("JARVIS_NVFP4");
    const char* nvfp4_bwd_env = std::getenv("JARVIS_NVFP4_BWD");
    nvfp4_fwd = (props.major == 12) && nvfp4_env && (nvfp4_env[0] == '1');
    nvfp4_bwd = (props.major == 12) && nvfp4_bwd_env && (nvfp4_bwd_env[0] == '1');
    if (nvfp4_fwd || nvfp4_bwd) {
        nvfp4_plan_cache.reserve(512);
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescCreate(&op_nvfp4, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_nvfp4, CUBLASLT_MATMUL_DESC_TRANSA, &T, sizeof(T)));
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_nvfp4, CUBLASLT_MATMUL_DESC_TRANSB, &Nn, sizeof(Nn)));
        cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_nvfp4, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)));
        int32_t sm = (int32_t)CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_nvfp4, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
        CUBLAS_CHECK((cublasStatus_t)cublasLtMatmulDescSetAttribute(op_nvfp4, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
        cudaMalloc(&nvfp4_stat, 16 * sizeof(float));
        float init_s[2] = {0.0f, 1.0f};
        cudaMemcpy(nvfp4_stat, init_s, sizeof(init_s), cudaMemcpyHostToDevice);
        auto nvfp4_slot = [](int N, int K) -> size_t {
            int kt = ((K >> 4) + 3) >> 2;
            return align256((size_t)N * (K >> 1))
                 + align256((size_t)((N + 127) >> 7) * kt * 512u)
                 + 256u;
        };
        size_t per_layer = nvfp4_slot(3 * cfg.d_model, cfg.d_model)
                         + nvfp4_slot(cfg.d_model, cfg.d_model)
                         + (size_t)cfg.n_experts * nvfp4_slot(cfg.expert_hidden, cfg.d_model)
                         + (size_t)cfg.n_experts * nvfp4_slot(cfg.d_model, cfg.expert_hidden);
        if (nvfp4_bwd) {
            per_layer += nvfp4_slot(cfg.d_model, 3 * cfg.d_model)
                       + nvfp4_slot(cfg.d_model, cfg.d_model)
                       + (size_t)cfg.n_experts * nvfp4_slot(cfg.d_model, cfg.expert_hidden)
                       + (size_t)cfg.n_experts * nvfp4_slot(cfg.expert_hidden, cfg.d_model);
        }
        size_t exact_pool = (size_t)cfg.n_layers * per_layer + (8u << 20);
        size_t min_pool   = nvfp4_bwd ? (560u << 20) : (288u << 20);
        size_t rounded    = (exact_pool + (16u << 20) - 1u) & ~((size_t)(16u << 20) - 1u);
        nvfp4_w_pool_bytes = std::max(min_pool, rounded);
        nvfp4_w_pool_used = 0;
        if (cudaMalloc(&nvfp4_w_pool, nvfp4_w_pool_bytes) != cudaSuccess) {
            nvfp4_w_pool = nullptr;
            nvfp4_w_pool_bytes = 0;
        } else {
            cudaMemset(nvfp4_w_pool, 0, nvfp4_w_pool_bytes);
        }
        nvfp4_w_cache.reserve(256);
        printf("[NVFP4] cuBLASLt NVFP4 (VEC16_UE4M3) ENABLED: fwd=%d bwd=%d unified_w_cache=%zuMB.\n",
               (int)nvfp4_fwd, (int)nvfp4_bwd, nvfp4_w_pool_bytes >> 20);
    }
    const char* fp8_env = std::getenv("JARVIS_FP8");
    const char* fp8_bwd_env = std::getenv("JARVIS_FP8_BWD");
    const char* lm_fp8_env = std::getenv("JARVIS_LM_FP8");
    const bool want_lm_fwd = (!lm_fp8_env || lm_fp8_env[0] != '0') &&
                             (nvfp4_fwd || (fp8_env && fp8_env[0] == '1'));
    const bool want_lm_bwd = (!lm_fp8_env || lm_fp8_env[0] != '0') &&
                             (nvfp4_bwd || (fp8_bwd_env && fp8_bwd_env[0] == '1'));
    if ((want_lm_fwd || want_lm_bwd) && props.major >= 9) {
        size_t lm_bytes = (size_t)cfg.vocab_padded * cfg.d_model;
        if (cudaMalloc(&lm_w8, lm_bytes) == cudaSuccess &&
            cudaMalloc(&lm_w8_T, lm_bytes) == cudaSuccess &&
            cudaMalloc(&lm_w_inv, 8 * sizeof(float)) == cudaSuccess) {
            cudaMemset(lm_w8, 0, lm_bytes);
            cudaMemset(lm_w8_T, 0, lm_bytes);
            cudaMemset(lm_w_inv, 0, 8 * sizeof(float));
            lm_fp8_fwd = want_lm_fwd;
            lm_fp8_bwd = want_lm_bwd;
            printf("[LM-FP8] Enabled: fwd=%d bwd=%d w_cache=%zuMB.\n",
                   (int)lm_fp8_fwd, (int)lm_fp8_bwd, (lm_bytes * 2) >> 20);
        } else {
            if (lm_w8) { cudaFree(lm_w8); lm_w8 = nullptr; }
            if (lm_w8_T) { cudaFree(lm_w8_T); lm_w8_T = nullptr; }
            if (lm_w_inv) { cudaFree(lm_w_inv); lm_w_inv = nullptr; }
            cudaGetLastError();
            printf("[LM-FP8] Allocation failed; falling back to BF16 LM head.\n");
        }
    }
    // SM120 peak: enable TensorCore for all ops, allow implicit type conversion
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
    printf("[cuBLAS] Init OK. Handle ready for SM120 BF16 TensorCore (TF32_TENSOR_OP_MATH).\n");
    (void)cfg;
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
    if (lm_w8)            { cudaFree(lm_w8); lm_w8 = nullptr; }
    if (lm_w8_T)          { cudaFree(lm_w8_T); lm_w8_T = nullptr; }
    if (lm_w_inv)         { cudaFree(lm_w_inv); lm_w_inv = nullptr; }
    lm_fp8_fwd = lm_fp8_bwd = false;
    lm_w_epoch = lm_wT_epoch = 0;
    if (nvfp4_w_pool)     { cudaFree(nvfp4_w_pool); nvfp4_w_pool = nullptr; nvfp4_w_pool_bytes = 0; nvfp4_w_pool_used = 0; }
    if (op_nvfp4)         { cublasLtMatmulDescDestroy(op_nvfp4); op_nvfp4 = nullptr; }
    if (nvfp4_stat)       { cudaFree(nvfp4_stat); nvfp4_stat = nullptr; }
    if (op_fp8)           { cublasLtMatmulDescDestroy(op_fp8); op_fp8 = nullptr; }
    if (grouped_ptrs_dev) { cudaFree(grouped_ptrs_dev); grouped_ptrs_dev = nullptr; }
    if (grouped_dims_dev) { cudaFree(grouped_dims_dev); grouped_dims_dev = nullptr; }
    if (f8_bmax)          { cudaFree(f8_bmax); f8_bmax = nullptr; }
    if (f8_stat)          { cudaFree(f8_stat); f8_stat = nullptr; }
    if (x8)               { cudaFree(x8); x8 = nullptr; }
    if (x8_T)             { cudaFree(x8_T); x8_T = nullptr; }
    if (w8)               { cudaFree(w8); w8 = nullptr; }
    if (lt_ws)            { cudaFree(lt_ws); lt_ws = nullptr; }
    if (lt)               { cublasLtDestroy(lt); lt = nullptr; }
    if (handle)           { cublasDestroy(handle); handle = nullptr; }
}

void CublasLtEngine::autotune_algorithms(const JarvisConfig& cfg) {
    printf("[cuBLAS] Using cublasGemmEx CUBLAS_GEMM_DEFAULT (SM120 BF16 TensorCore via math mode).\n");
    (void)cfg;
}

// ---------------------------------------------------------------------------
// gemm — core NT BF16 GEMM for row-major data
//   C[M,N] = alpha * A[M,K] * B[N,K]^T + beta * C[M,N]
//
// Verified working form (all constraints always satisfied):
//   cublasGemmEx(T, N, m=N, n=M, k=K, B, lda=K, A, ldb=K, C, ldc=N)
// ---------------------------------------------------------------------------
void CublasLtEngine::gemm(const GemmDesc& d,
                           const void* A, const void* B, void* C,
                           float alpha, float beta, cudaStream_t s) const {
    CUBLAS_CHECK(cublasSetStream(handle, s));
    CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_T,   // opA on B_ptr: B_row[N,K] as col[K,N] → transposed → B[N,K]
        CUBLAS_OP_N,   // opB on A_ptr: A_row[M,K] as col[K,M] → no-op → A^T[K,M]
        d.N, d.M, d.K, // m=N, n=M, k=K
        &alpha,
        B, CUDA_R_16BF, d.K,   // B_ptr: K rows col-major, lda=K >= k=K ✓
        A, CUDA_R_16BF, d.K,   // A_ptr: K rows col-major, ldb=K >= k=K ✓
        &beta,
        C, CUDA_R_16BF, d.N,   // C_ptr: N rows col-major = C[M,N] row-major ✓
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT));  // DEFAULT: TF32 TensorCore via cublasSetMathMode
}

// ---------------------------------------------------------------------------
// gemm_nn — NN GEMM: C[M,N] = A[M,K] * B[K,N] (both non-transposed, row-major)
// Used in backward passes where weight is not transposed.
// Row-major NN: cublasGemmEx(T, T, m=N, n=M, k=K, B, K, A, M, C, N)... wait:
// For C=A@B (std NN): B_row[K,N] at B_ptr, A_row[M,K] at A_ptr.
// Same trick: B^T_col[N,K] = B_ptr ld=N: op(B_ptr) T → B[K,N] NO.
//
// For C[M,N] = A[M,K] @ B[K,N]:
//   C^T[N,M] = B^T[N,K] @ A^T[K,M]
//   B_row[K,N] as col[N,K] ld=N → op with no transpose = B^T[N,K]... 
//   Actually: B_row[K,N] stored as B_ptr: B[i,j]=B_ptr[i*N+j].
//   As col-major [N,K] with ld=N: B_col[i,j]=B_ptr[i+j*N]=B_row[j,i]=B^T[i,j] ✓
//   opT on col[N,K] ld=N → transposed → [K,N] col → original B[K,N] ✓
//   A_row[M,K] as col[K,M] ld=K → A^T[K,M] ✓, opN → A^T
//   Result: op_first × op_second = B^T^T[K,N] × A^T[K,M]... wait that's B×A^T=[K,M] wrong dims.
//
// CORRECT for NN: use (T, T, N, M, K, B_ptr, N, A_ptr, K, C_ptr, N):
//   opA=T on B_ptr col[N,K] ld=N: B^T^T = B[K,N]. m=N, k=K. constraint: lda=N >= k=K? N>=K.
//   opB=T on A_ptr col[K,M] ld=K: A^T^T = A[M,K]. n=M, k=K. constraint: ldb=K >= n=M? K>=M.
//   Both may fail. Use (N, N, N, M, K, B, N, A, K, C, N) instead:
//   opA=N on B col[N,K] ld=N → B^T[N,K], m=N, k=K: lda=N >= m=N ✓. op = B^T[N,K]... 
// 
// Simplest: just use the same (T,N) trick but swap roles for NN:
//   C[M,N] = A[M,K] @ B[K,N] = (B^T @ A^T)^T
//   = cublasGemmEx(T,N, N,M,K, B_ptr, N, A_ptr, K, C_ptr, N) where now B=B^T[K,N]=B_row
//   Wait B_row[K,N] at B_ptr: as col[N,K] ld=N → B^T[N,K]. opT → B^T^T = B[K,N]. m=N, k=K: lda=N >= k=K? N>=K. Not always.
//   Try: cublasGemmEx(N, N, N, M, K, B_ptr, N, A_ptr, K, C_ptr, N):
//   opA=N on B col[N,K] ld=N: B^T[N,K], m=N: lda=N >= m=N ✓
//   opB=N on A col[K,M] ld=K: A^T[K,M], n=M, k=K: ldb=K >= k=K ✓ ALWAYS
//   Result: B^T × A^T = (A @ B)^T stored as col[N,M] = row[M,N] = C_row[M,N] ✓
//
// FORMULA for NN: cublasGemmEx(N, N, N, M, K, B_ptr, N, A_ptr, K, C_ptr, N)
// Constraint: lda=N >= m=N ✓, ldb=K >= k=K ✓, ldc=N >= m=N ✓. ALWAYS VALID!
// ---------------------------------------------------------------------------
static bool fp8_ok(const GemmDesc& d, float alpha) {
    const long long L = 16LL << 20;
    return alpha == 1.0f && d.K >= 64 && d.N >= 64 && d.M >= 64 && d.K % 16 == 0 && d.N % 16 == 0 && d.M % 16 == 0 &&
           (long long)d.N * d.K <= L && (long long)d.M * d.K <= L;
}
void CublasLtEngine::gemm_nn(const GemmDesc& d,
                              const void* A, const void* B, void* C,
                              float alpha, float beta, cudaStream_t s) const {
    // C[M,N]_row = A[M,K]_row @ B[K,N]_row  (no transpose)
    if (fp8_bwd && fp8_ok(d, alpha)) { gemm_fp8_ex(d.M, d.N, d.K, (const bf16*)A, (const bf16*)B, (bf16*)C, false, true, true, beta, s); return; }
    CUBLAS_CHECK(cublasSetStream(handle, s));
    CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_N,   // opA on B_ptr: B_row[K,N] as col[N,K] ld=N → B^T[N,K], no transpose
        CUBLAS_OP_N,   // opB on A_ptr: A_row[M,K] as col[K,M] ld=K → A^T[K,M], no transpose
        d.N, d.M, d.K, // m=N, n=M, k=K
        &alpha,
        B, CUDA_R_16BF, d.N,   // B_ptr col[N,K]: lda=N >= m=N ✓
        A, CUDA_R_16BF, d.K,   // A_ptr col[K,M]: ldb=K >= k=K ✓ always
        &beta,
        C, CUDA_R_16BF, d.N,   // C col[N,M] = C_row[M,N] ✓
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT));  // DEFAULT: TF32 TensorCore via math mode

}

// gemm_tn — C[M,N] = A[K,M]^T * B[K,N] (row-major; weight gradient dW = dY^T X)
// col-major view: C^T[N,M] = B_col[N,K](lda=N) * op_T(A_col[M,K], ldb=M)
void CublasLtEngine::gemm_tn(const GemmDesc& d,
                              const void* A, const void* B, void* C,
                              float alpha, float beta, cudaStream_t s) const {
    if (fp8_bwd && fp8_ok(d, alpha)) { gemm_fp8_ex(d.M, d.N, d.K, (const bf16*)A, (const bf16*)B, (bf16*)C, true, true, true, beta, s); return; }
    CUBLAS_CHECK(cublasSetStream(handle, s));
    CUBLAS_CHECK(cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T,
        d.N, d.M, d.K,
        &alpha,
        B, CUDA_R_16BF, d.N,
        A, CUDA_R_16BF, d.M,
        &beta,
        C, CUDA_R_16BF, d.N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT));  // DEFAULT: TF32 TensorCore via math mode
}

// ---------------------------------------------------------------------------
// gemm_tn — TN GEMM: C[M,N] = A[K,M]^T * B[K,N] (A is transposed, row-major)
// For weight gradient: dW[M,N] += dY[K,M]^T * X[K,N]
// C[M,N] = A^T @ B where A_row[K,M], B_row[K,N].
// = (B^T @ A)^T = same trick:
//   cublasGemmEx(T, N, N, M, K, B_ptr, N, A_ptr, M, C_ptr, N)
//   wait: now K is the "K" dimension and M is the inner dim... let me re-derive.
// A^T[M,K] @ B[K,N] where A_row[K,M], B_row[K,N]:
// Substitute A' = A^T so this is A'[M,K] @ B[K,N] = NN form with A'=A_row[K,M] transposed:
// gemm_nn with A'=A_ptr but A_ptr stores A[K,M]_row → as col[M,K] ld=M → A^T[M,K]. 
// So use gemm_nn formula with: B=B_ptr (K,N)_row, A=A_ptr (K,M)_row, M=M, N=N, K=K:
// cublasGemmEx(N, N, N, M, K, B_ptr, N, A_ptr, M, C_ptr, N)
// lda=N >=m=N ✓, ldb=M >=k=K? M>=K. For dW of QKV: M=3072, K=NT=2048, M>K ✓. But not guaranteed.
//
// Better: use same (T,N) trick but with A's role:
// C[M,N] = A[K,M]^T @ B[K,N]:
// C^T[N,M] = B^T[N,K] @ A[K,M]
// cublasGemmEx(T, N, N, M, K, B_ptr, K, A_ptr, K, C_ptr, N)
// But this is the same as gemm(d, A, B, C) = A^T @ B^T^T = ... hmm no.
// Let me just check: for TN case C[M,N]=A[K,M]^T @ B[K,N]:
// Sub A→A^T in NT formula: C[M,N] = A[K,M]^T @ B[K,N] (B not transposed, A transposed)
// Actually rewrite as: C^T[N,M] = B^T[N,K] @ A[K,M]
// Now B^T[N,K] = B_row[K,N] viewed as col[N,K] ld=N, transposed ← no, opT would give B.
// B_ptr = B_row[K,N]: as col[N,K] ld=N → B^T[N,K]. opN → B^T[N,K] shape N×K.
// A_ptr = A_row[K,M]: as col[M,K] ld=M → A^T[M,K]. Wait: A_row[K,M] means K rows, M cols.
// A_ptr[i*M + j] = A[i,j]. As col[M,K] with ld=M: col[j,i] = A_ptr[j + i*M] = A_ptr[i*M+j]... hmm.
// A_row[K,M] stores element A[i,j]=A_ptr[i*M+j]. As col[M,K] with ld=M: col_el[a,b]=A_ptr[a+b*M].
// col_el[a,b] = A_ptr[a+b*M] = A_row[b,a]? Only if b*M+a = a+b*M → yes iff a≡a ✓.
// So A_col[M,K] ld=M el[a,b] = A_row[b,a] = A^T[a,b]? No: A^T[a,b] = A[b,a] = A_ptr[b*M+a].
// col[a,b] = A_ptr[a+b*M] = A_ptr[b*M+a] = A[b,a] = A^T[a,b] ✓. So A_row[K,M] as col[M,K] ld=M = A^T[M,K].
// opN → A^T[M,K], op second arg: shape k×n = K×M with ldb=M, constraint ldb>=k → M>=K.
// For dW of attn_out bwd: M=1024, K=NT=2048. M<K → fails.
//
// USE THE TN version of the TN trick:
// C[M,N] = A[K,M]^T @ B[K,N] rewrite as C^T[N,M] = B^T @ A.
// cublasGemmEx(T, N, N, M, K, B_ptr, K, A_ptr, M, C_ptr, N) where:
//   opA=T on B_ptr: B_row[K,N] as col[N,K] ld=N... wait I want to use lda=K not N.
// B_row[K,N] as col[K,N]? col[K,N] ld=K means el[i,j]=B_ptr[i+j*K]. B_row[i,j]=B_ptr[i*N+j].
// These match only if i+j*K = i*N+j for all i,j... only if K=N and N=1, not general.
// So B_row[K,N] cannot be naturally interpreted as col[K,N].
//
// OK this is too complex for the TN case. Just use gemm_nn with explicit transposition:
// dW[M,N] = dY^T @ X where dY_row[NT,M], X_row[NT,N], K=NT.
// = gemm_nn form: A_eff[M,NT] = dY^T, B_eff[NT,N] = X.
// For gemm_nn (A[M,K], B[K,N]): A=dY^T (M×NT), B=X (NT×N), K=NT:
// cublasGemmEx(N, N, N, M, K=NT, X_ptr, lda=N, dY_ptr, lda_b=M, C, N)
// dY_ptr stores dY_row[NT,M]: as col[M,NT] ld=M: el[a,b]=dY_ptr[a+b*M]=dY_row[b,a]=dY^T[a,b] ✓.
// X_ptr stores X_row[NT,N]: as col[N,NT] ld=N: el[a,b]=X_ptr[a+b*N]=X_row[b,a]=X^T[a,b].
// opN on X_ptr col[N,NT]: B^T_eff[N,NT]. m=N, lda=N >= m=N ✓.
// opN on dY_ptr col[M,NT]: A^T_eff[M,NT]. k=NT, ldb=M >= k=NT? M>=NT? Not if M<NT.
// Ugh. ldb constraint still fails sometimes.
//
// FINAL: just use gemm(d) for all cases with C = A @ B^T formula.
// For NN case: C[M,N] = A[M,K] @ B[K,N] = A[M,K] @ (B^T[N,K])^T → NT form ✓
// For TN case: C[M,N] = A[K,M]^T @ B[K,N] = AT @ B:
//   A^T_row[M,K] is not contiguous (A is K×M row-major, A^T would be M×K).
//   Use: C[M,N] = A[K,M]^T @ B[K,N] = (B^T[N,K] @ A[K,M])^T... no that's NM matrix.
// ---------------------------------------------------------------------------

// Forward wrappers use gemm() (NT form: C = A @ W^T where W is stored [out,in])
void CublasLtEngine::qkv_proj_fwd(const bf16* X, const bf16* W, bf16* Y,
                                    int NT, int C, cudaStream_t s) {
    GemmDesc d = {NT, 3*C, C};
    if (fp8_fwd) { gemm_fp8(NT, 3*C, C, X, W, Y, s); return; }
    gemm(d, X, W, Y, 1.0f, 0.0f, s);
}

void CublasLtEngine::out_proj_fwd(const bf16* X, const bf16* W, bf16* Y,
                                   int NT, int C, cudaStream_t s) {
    GemmDesc d = {NT, C, C};
    if (fp8_fwd) { gemm_fp8(NT, C, C, X, W, Y, s); return; }
    gemm(d, X, W, Y, 1.0f, 0.0f, s);
}

void CublasLtEngine::router_fwd(const bf16* X, const bf16* W, bf16* Y,
                                 int NT, int C, int E, cudaStream_t s) {
    GemmDesc d = {NT, E, C};
    gemm(d, X, W, Y, 1.0f, 0.0f, s);
}

void CublasLtEngine::expert_w1_fwd(const bf16* X, const bf16* W, bf16* Y,
                                     int M, int hi_, int C, cudaStream_t s) {
    GemmDesc d = {M, hi_, C};
    if (fp8_fwd) { gemm_fp8(M, hi_, C, X, W, Y, s); return; }
    gemm(d, X, W, Y, 1.0f, 0.0f, s);
}

void CublasLtEngine::expert_w2_fwd(const bf16* X, const bf16* W, bf16* Y,
                                     int M, int C, int hi_, cudaStream_t s) {
    GemmDesc d = {M, C, hi_};
    if (fp8_fwd) { gemm_fp8(M, C, hi_, X, W, Y, s); return; }
    gemm(d, X, W, Y, 1.0f, 0.0f, s);
}

void CublasLtEngine::lm_head(const bf16* X, const bf16* W, bf16* Y,
                               int NT, int C, int Vpad, cudaStream_t s) {
    if (lm_fp8_fwd && lm_w8 && NT >= 64 && (((NT | C | Vpad) & 15) == 0) &&
        (size_t)NT * C <= (16u << 20)) {
        if (lm_w_epoch != nvfp4_epoch) {
            quant_fp8(W, lm_w8, Vpad, C, false, 0, f8_bmax, lm_w_inv, s);
            lm_w_epoch = nvfp4_epoch;
        }
        quant_fp8(X, x8, NT, C, false, 0, f8_bmax, f8_stat + 8, s);
        if (run_fp8_plan(NT, Vpad, C, 0, lm_w8, lm_w_inv, x8, f8_stat + 8, Y, 0.0f, s)) return;
    }
    GemmDesc d = {NT, Vpad, C};
    gemm(d, X, W, Y, 1.0f, 0.0f, s);
}

// Backward: dx = dY @ W  (NN, W stored [N,K] i.e. [out,in])
// dX[M,K] = dY[M,N] @ W[N,K]  → NT with W^T substituted: dX = dY @ W where W not transposed.
// Use gemm_nn: dX[M,K] = dY[M,N] @ W[N,K], M=NT, N=C, K=in_features
void CublasLtEngine::lm_head_bwd_dx(const bf16* dY, const bf16* W, bf16* dX,
                                      int NT, int C, int Vpad, cudaStream_t s) {
    if (lm_fp8_bwd && lm_w8_T && NT >= 64 && (((NT | C | Vpad) & 15) == 0) &&
        (size_t)Vpad * 256u <= (16u << 20)) {
        const float* inv_wT = lm_w_inv + 4;
        if (lm_wT_epoch != nvfp4_epoch) {
            if (lm_w8 && lm_w_epoch == nvfp4_epoch && (((Vpad | C) & 7) == 0)) {
                launch_transpose_u8(lm_w8, lm_w8_T, Vpad, C, s);
                inv_wT = lm_w_inv;
            } else {
                quant_fp8(W, lm_w8_T, Vpad, C, true, 0, f8_bmax, lm_w_inv + 4, s);
            }
            lm_wT_epoch = nvfp4_epoch;
        } else if (lm_w8 && lm_w_epoch == nvfp4_epoch && (((Vpad | C) & 7) == 0)) {
            inv_wT = lm_w_inv;
        }
        constexpr int Mc = 256;
        for (int m0 = 0; m0 < NT; m0 += Mc) {
            const int mc = std::min(Mc, NT - m0);
            const bf16* dY_c = dY + (size_t)m0 * Vpad;
            bf16* dX_c = dX + (size_t)m0 * C;
            quant_fp8(dY_c, x8, mc, Vpad, false, 1, f8_bmax, f8_stat + 8, s);
            if (!run_fp8_plan(mc, C, Vpad, 1, lm_w8_T, inv_wT, x8, f8_stat + 8, dX_c, 0.0f, s)) {
                gemm_nn({mc, C, Vpad}, dY_c, W, dX_c, 1.0f, 0.0f, s);
            }
        }
        return;
    }
    // dX[NT,C] = dY[NT,Vp] @ W[Vp,C]  (NN, W not transposed)
    GemmDesc d = {NT, C, Vpad};
    gemm_nn(d, dY, W, dX, 1.0f, 0.0f, s);
}

void CublasLtEngine::lm_head_bwd_dw(const bf16* dY, const bf16* X, bf16* dW,
                                      int NT, int C, int Vpad, float beta, cudaStream_t s) {
    if (lm_fp8_bwd && NT >= 64 && (((NT | C | Vpad) & 63) == 0) &&
        (size_t)NT * C <= (16u << 20)) {
        quant_fp8(X, w8, NT, C, true, 0, f8_bmax, f8_stat + 12, s);
        const int nc_max = std::min(Vpad, (int)(((16u << 20) / (size_t)NT) & ~63u));
        if (nc_max >= 64) {
            for (int n0 = 0; n0 < Vpad; n0 += nc_max) {
                const int nc = std::min(nc_max, Vpad - n0);
                quant_fp8_T_strided(dY + n0, x8_T, NT, nc, Vpad, 1, f8_bmax, f8_stat + 8, s);
                if (!run_fp8_plan(nc, C, NT, 1, w8, f8_stat + 12, x8_T, f8_stat + 8,
                                  dW + (size_t)n0 * C, beta, s)) {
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
    GemmDesc d = {Vpad, C, NT};
    gemm_tn(d, dY, X, dW, 1.0f, beta, s);
}

void CublasLtEngine::qkv_bwd_dx(const bf16* dY, const bf16* W, bf16* dX,
                                  int NT, int C, cudaStream_t s) {
    // dX[NT,C] = dY[NT,3C] @ W[3C,C]  (NN)
    GemmDesc d = {NT, C, 3*C};
    gemm_nn(d, dY, W, dX, 1.0f, 0.0f, s);
}

void CublasLtEngine::out_bwd_dx(const bf16* dY, const bf16* W, bf16* dX,
                                  int NT, int C, cudaStream_t s) {
    // dX[NT,C] = dY[NT,C] @ W[C,C]  (NN)
    GemmDesc d = {NT, C, C};
    gemm_nn(d, dY, W, dX, 1.0f, 0.0f, s);
}

void CublasLtEngine::generic_bwd_dw(const bf16* dY, const bf16* X, bf16* dW,
                                     int M, int N, int K, float beta, cudaStream_t s) {
    // dW[M,N] += dY[K,M]^T @ X[K,N]
    // dW^T[N,M] = X^T[N,K] @ dY[K,M] — use gemm NT: dW^T = X @ dY^T → M_eff=N,N_eff=M,K_eff=K
    // gemm(M=N, N=M, K=K, A=X_ptr[K,N], B=dY_ptr[K,M], dW_ptr)
    GemmDesc d = {M, N, K};
    gemm_tn(d, dY, X, dW, 1.0f, beta, s);
}
