// =============================================================================
// cublaslt_engine.cu — cuBLAS GEMM Manager (SM120 / RTX 5070)
// =============================================================================
// Uses cublasGemmEx from CUDA 13.3 cublas64_13.dll (has SM120 BF16 TensorCore).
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

__global__ void amax_bf16_part_vec4_kernel(const bf16* __restrict__ x, int n4, float* __restrict__ bmax) {
    __shared__ float sh[8];
    float m = 0.f;
    const uint2* x4 = reinterpret_cast<const uint2*>(x);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        uint2 u = x4[i];
        float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u.y));
        m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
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
                                          uint8_t* __restrict__ y_col, int R, int Cc,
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
                *reinterpret_cast<const uint4*>(x + (size_t)r * Cc + tile_c + c_in), scale, fmt);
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
static int launch_amax_partials(const bf16* x, int n, float* bmax, cudaStream_t s) {
    int blk = 256;
    if ((n & 7) == 0 && (((size_t)x & 15) == 0)) {
        int n8 = n >> 3;
        int nblks = std::max(1, std::min((n8 + blk - 1) / blk, kMaxAmaxBlocks));
        amax_bf16_part_vec8_kernel<<<nblks, blk, 0, s>>>(x, n8, bmax);
        return nblks;
    }
    int n4 = n >> 2;
    int nblks = std::max(1, std::min((n4 + blk - 1) / blk, kMaxAmaxBlocks));
    amax_bf16_part_vec4_kernel<<<nblks, blk, 0, s>>>(x, n4, bmax);
    return nblks;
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
        cast_fp8_T_vec8_64_kernel<<<g, 256, 0, s>>>(x, nullptr, y, rows, cols, bmax, nblks, inv, e5);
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
        cast_fp8_T_vec8_64_kernel<<<g, 256, 0, s>>>(x, y_row, y_col, rows, cols, bmax, nblks, inv, e5);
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

// gemm_fp8_cached: W already quantized in W_q8 (E4M3, [N,K] row-major), d_inv_w device ptr to inv scale.
// Quantizes X (E4M3) on the fly. C[M,N] = X[M,K] * W[N,K]^T.
void CublasLtEngine::gemm_fp8_cached(int M, int N, int K,
                                      const bf16* X, const bf16* W_bf16,
                                      const uint8_t* W_q8, const float* d_inv_w,
                                      bf16* Y, cudaStream_t s) const {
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
                                           bf16* Y, uint8_t* X_q8_T, float* d_inv_x, cudaStream_t s) const {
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
                                         bool skip_dx, cudaStream_t s) const {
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
    GemmDesc d = {NT, Vpad, C};
    gemm(d, X, W, Y, 1.0f, 0.0f, s);
}

// Backward: dx = dY @ W  (NN, W stored [N,K] i.e. [out,in])
// dX[M,K] = dY[M,N] @ W[N,K]  → NT with W^T substituted: dX = dY @ W where W not transposed.
// Use gemm_nn: dX[M,K] = dY[M,N] @ W[N,K], M=NT, N=C, K=in_features
void CublasLtEngine::lm_head_bwd_dx(const bf16* dY, const bf16* W, bf16* dX,
                                      int NT, int C, int Vpad, cudaStream_t s) {
    // dX[NT,C] = dY[NT,Vp] @ W[Vp,C]  (NN, W not transposed)
    GemmDesc d = {NT, C, Vpad};
    gemm_nn(d, dY, W, dX, 1.0f, 0.0f, s);
}

void CublasLtEngine::lm_head_bwd_dw(const bf16* dY, const bf16* X, bf16* dW,
                                      int NT, int C, int Vpad, float beta, cudaStream_t s) {
    // dW[Vp,C] += dY^T[Vp,NT] @ X[NT,C]
    // = NT form: dW[Vp,C] = dY^T @ X = (X^T @ dY)^T
    // Treat as: dW = dY_row[NT,Vp]^T @ X_row[NT,C]
    // Rewrite as NT: dW = X_row^T @ dY_row ? No...
    // dW[Vp,C] = dY^T[Vp,NT] @ X[NT,C]
    // Use gemm_nn: A=dY^T[Vp,NT], B=X[NT,C] → but dY^T is not contiguous.
    // Rewrite: dW^T[C,Vp] = X^T[C,NT] @ dY[NT,Vp]
    // Use gemm NT: dW^T[C,Vp] = X[NT,C]^T_stored... no.
    // OK use: dW[Vp,C] = dY[NT,Vp]^T @ X[NT,C]
    //       = (gemm NT form) where M=Vp, N=C, K=NT, A=dY stored[NT,Vp], B=X stored[NT,C]... wait
    // We need A^T @ B. The NT gemm computes A @ B^T. So:
    // dW = dY^T @ X = (X^T @ dY)^T and using NT on X:
    // Let tmp = X @ dY^T : X[NT,C] @ dY^T[Vp,NT]^T = X @ dY (NT×Vp)? No dY^T^T = dY.
    // dW^T[C,Vp] = X^T[C,NT] @ dY[NT,Vp]. This is NT: M=C, N=Vp, K=NT, A=X, B=dY.
    // gemm(M=C, N=Vp, K=NT, A=X_ptr, B=dY_ptr, C=dW^T_ptr)
    // dW^T_ptr = dW_ptr since dW_col[C,Vp] at dW_ptr with ldc=C = dW_row[Vp,C] at dW_ptr with stride C.
    // ✓ same bytes! So compute dW^T via gemm NT and store at dW_ptr:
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
