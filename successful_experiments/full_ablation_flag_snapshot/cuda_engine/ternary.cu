// =============================================================================
// ternary.cu — FP32 Reference BitNet b1.58 Ternary Quantization & STE Mask
// =============================================================================
// Pipeline role: AbsMean scaling, {-1, 0, +1} projection, and |W| <= alpha STE
// gradient masking for the FP32 master-weight path (S2 uses vram_formats.cu).
// =============================================================================
// Architecture (architecture.md §4.2):
//   α = mean(|W|)                            AbsMean scaling
//   W_t = clamp(round(W_fp32 / (α+1e-8)), -1, 1)   ternary projection
//   W_q = W_t × α                            scaled back to BF16
//   STE: ∂L/∂W ≈ ∂L/∂W_q · 1{|W| ≤ 1.0}   straight-through estimator
//
// Memory.md §4: Quantizing without AbsMean causes 100% zero-weight collapse
//               (initial weight σ ≈ 0.025 << 0.5 threshold).
//               AbsMean is ESSENTIAL, not optional.
//
// Implementation:
//   abs_mean kernel: two-phase reduction (no per-block division inside atomic)
//     Phase 1: per-thread local sum of |W|
//     Phase 2: warp reduce → one atomic add per warp
//     Phase 3: separate kernel divides by N (avoids non-associative floats)
//
//   quantize kernel: vec4 (4 FP32 per thread) — compute-bound, fine to vectorize
//     (Unlike transcendentals, rintf + clamp is cheap arithmetic)
//
//   STE backward: scalar (per element) — simple comparison, no ILP concern
// =============================================================================
#include "cuda_engine.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

// Warp reduce sum helper
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

// ---------------------------------------------------------------------------
// 1. ABS MEAN — Phase 1+2: accumulate sum(|W|)
//    Phase 3 (separate kernel): divide by N
//    IMPORTANT: We do NOT divide by N inside the atomic add (non-associative).
// ---------------------------------------------------------------------------
__global__ void abs_sum_kernel(
    const float* __restrict__ W,
    float*       __restrict__ out,  // pre-zeroed
    int N
) {
    float local = 0.0f;
    const int n4 = N >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        float4 v = w4[i];
        local += fabsf(v.x) + fabsf(v.y) + fabsf(v.z) + fabsf(v.w);
    }
    if (blockIdx.x == 0) {
        for (int i = (n4 << 2) + threadIdx.x; i < N; i += blockDim.x)
            local += fabsf(W[i]);
    }
    local = warp_sum(local);
    if ((threadIdx.x & 31) == 0) atomicAdd(out, local);
}

__global__ void div_by_N_kernel(float* val, int N) {
    if (threadIdx.x == 0) *val /= (float)N;
}

void launch_ternary_abs_mean(const float* W, float* alpha, int N, cudaStream_t s) {
    cudaMemsetAsync(alpha, 0, sizeof(float), s);
    int BLOCK = 256;
    int n4 = max(1, (N + 3) / 4);
    int GRID  = min((n4 + BLOCK - 1) / BLOCK, 2048);
    abs_sum_kernel<<<GRID, BLOCK, 0, s>>>(W, alpha, N);
    div_by_N_kernel<<<1, 32, 0, s>>>(alpha, N);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// 2. TERNARY QUANTIZE FORWARD — vec4 FP32 per thread
//    W_q[i] = clamp(round(W[i] / (α+1e-8)), -1, 1) × α  → BF16
// ---------------------------------------------------------------------------
// If W_q8 != nullptr, writes E4M3 FP8 weights & *W_inv = max(|W_bf16|)/448 in the same pass.
__global__ void ternary_quantize_kernel(
    const float* __restrict__ W_fp32,
    const float* __restrict__ alpha,
    __nv_bfloat16* __restrict__ W_bf16,
    uint8_t*       __restrict__ W_q8,
    float*         __restrict__ W_inv,
    int N
) {
    const float a_raw = *alpha;
    const float a_inv = 1.0f / (a_raw + 1e-8f);
    const float am_bf = fmaxf(fabsf(__bfloat162float(__float2bfloat16(a_raw))), 1e-12f);
    const float fp8_sc = 448.0f / am_bf;
    if (W_inv && blockIdx.x == 0 && threadIdx.x == 0) *W_inv = am_bf / 448.0f;

    const int i8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i8 + 7 < N) {
        float4 v0 = *reinterpret_cast<const float4*>(W_fp32 + i8);
        float4 v1 = *reinterpret_cast<const float4*>(W_fp32 + i8 + 4);
        __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(
            fmaxf(-1.0f, fminf(1.0f, rintf(v0.x * a_inv))) * a_raw,
            fmaxf(-1.0f, fminf(1.0f, rintf(v0.y * a_inv))) * a_raw));
        __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(
            fmaxf(-1.0f, fminf(1.0f, rintf(v0.z * a_inv))) * a_raw,
            fmaxf(-1.0f, fminf(1.0f, rintf(v0.w * a_inv))) * a_raw));
        __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(
            fmaxf(-1.0f, fminf(1.0f, rintf(v1.x * a_inv))) * a_raw,
            fmaxf(-1.0f, fminf(1.0f, rintf(v1.y * a_inv))) * a_raw));
        __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(
            fmaxf(-1.0f, fminf(1.0f, rintf(v1.z * a_inv))) * a_raw,
            fmaxf(-1.0f, fminf(1.0f, rintf(v1.w * a_inv))) * a_raw));

        uint4 u;
        __nv_bfloat162* ub = reinterpret_cast<__nv_bfloat162*>(&u);
        ub[0] = b0; ub[1] = b1; ub[2] = b2; ub[3] = b3;
        *reinterpret_cast<uint4*>(W_bf16 + i8) = u;

        if (W_q8) {
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);
            float2 f2 = __bfloat1622float2(b2);
            float2 f3 = __bfloat1622float2(b3);
            uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * fp8_sc, f0.y * fp8_sc), __NV_SATFINITE, __NV_E4M3)
                        | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * fp8_sc, f1.y * fp8_sc), __NV_SATFINITE, __NV_E4M3) << 16);
            uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * fp8_sc, f2.y * fp8_sc), __NV_SATFINITE, __NV_E4M3)
                        | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * fp8_sc, f3.y * fp8_sc), __NV_SATFINITE, __NV_E4M3) << 16);
            *reinterpret_cast<uint2*>(W_q8 + i8) = make_uint2(lo, hi);
        }
    } else {
        for (int i = i8; i < N && i < i8 + 8; ++i) {
            __nv_bfloat16 bq = __float2bfloat16(fmaxf(-1.0f, fminf(1.0f, rintf(W_fp32[i] * a_inv))) * a_raw);
            W_bf16[i] = bq;
            if (W_q8) W_q8[i] = (uint8_t)__nv_cvt_float_to_fp8(__bfloat162float(bq) * fp8_sc, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

void launch_ternary_quantize(const float* W_fp32, const float* alpha,
                              __nv_bfloat16* W_bf16, int N, cudaStream_t s) {
    int n8 = (N + 7) / 8;
    int BLOCK = 256;
    int GRID  = (n8 + BLOCK - 1) / BLOCK;
    ternary_quantize_kernel<<<GRID, BLOCK, 0, s>>>(W_fp32, alpha, W_bf16, nullptr, nullptr, N);
    CUDA_CHECK_LAST();
}

void launch_ternary_quantize_fp8(const float* W_fp32, const float* alpha,
                                  __nv_bfloat16* W_bf16, uint8_t* W_q8, float* W_inv,
                                  int N, cudaStream_t s) {
    int n8 = (N + 7) / 8;
    int BLOCK = 256;
    int GRID  = (n8 + BLOCK - 1) / BLOCK;
    ternary_quantize_kernel<<<GRID, BLOCK, 0, s>>>(W_fp32, alpha, W_bf16, W_q8, W_inv, N);
    CUDA_CHECK_LAST();
}

__global__ void paper_ternary_quantize_kernel(const float* W, __nv_bfloat16* Q, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) Q[i] = __float2bfloat16(roundf(fminf(1.0f, fmaxf(-1.0f, W[i]))));
}

void launch_paper_ternary_quantize(const float* W, __nv_bfloat16* Q, int N, cudaStream_t s) {
    paper_ternary_quantize_kernel<<<(N + 255) / 256, 256, 0, s>>>(W, Q, N);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// 3. STE BACKWARD — SCALAR (simple comparison, not worth vectorizing)
//    grad_W_fp32[i] = grad_W_q[i] × 1{|W_fp32[i]| ≤ 1.0}
// ---------------------------------------------------------------------------
__global__ void ternary_ste_bwd_kernel(
    const float*           __restrict__ W_fp32,
    const float*           __restrict__ alpha,
    const __nv_bfloat16*   __restrict__ grad_W_q,
    float*                 __restrict__ grad_W_fp32,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = __bfloat162float(grad_W_q[i]);
    grad_W_fp32[i] = (fabsf(W_fp32[i]) <= *alpha) ? g : 0.0f;
}

void launch_ternary_ste_bwd(const float* W_fp32, const float* alpha,
                             const __nv_bfloat16* grad_W_q,
                             float* grad_W_fp32, int N, cudaStream_t s) {
    ternary_ste_bwd_kernel<<<(N + 255) / 256, 256, 0, s>>>(W_fp32, alpha, grad_W_q, grad_W_fp32, N);
    CUDA_CHECK_LAST();
}

// In-place straight-through estimator mask on BF16 gradient buffer + optional fused grad_norm_sq.
template <bool ComputeNorm>
__global__ void ternary_ste_mask_kernel(
    const float*         __restrict__ W_fp32,
    const float*         __restrict__ alpha,
    float                             fixed_thresh,
    __nv_bfloat16*       __restrict__ grad_W_q,
    float*               __restrict__ grad_norm_sq,
    int N,
    float ste_clip,
    float ewgs_delta
) {
    __shared__ float sh[8];
    const float a_raw = alpha ? *alpha : fixed_thresh;
    const float a_inv = 1.0f / (a_raw + 1e-8f);
    const float a = alpha ? (a_raw * ste_clip) : fixed_thresh;
    float local_sq = 0.0f;

    const int n8 = N >> 3;
    const float4* w4 = reinterpret_cast<const float4*>(W_fp32);
    uint4*        g8 = reinterpret_cast<uint4*>(grad_W_q);

    for (int i8 = blockIdx.x * blockDim.x + threadIdx.x; i8 < n8; i8 += gridDim.x * blockDim.x) {
        float4 w0 = w4[i8 * 2 + 0];
        float4 w1 = w4[i8 * 2 + 1];
        uint4  gu = g8[i8];
        __nv_bfloat162* gb = reinterpret_cast<__nv_bfloat162*>(&gu);
        float2 f0 = __bfloat1622float2(gb[0]);
        float2 f1 = __bfloat1622float2(gb[1]);
        float2 f2 = __bfloat1622float2(gb[2]);
        float2 f3 = __bfloat1622float2(gb[3]);

        float ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float gg[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
        bool changed = false;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (fabsf(ww[j]) > a) {
                gg[j] = 0.0f;
                changed = true;
            } else if (ewgs_delta != 0.0f && gg[j] != 0.0f) {
                float qw = fmaxf(-1.0f, fminf(1.0f, rintf(ww[j] * a_inv))) * a_raw;
                float sgn = (gg[j] > 0.0f) ? 1.0f : -1.0f;
                gg[j] *= fmaxf(0.0f, 1.0f + ewgs_delta * sgn * (ww[j] - qw));
                changed = true;
            }
        }
        if (changed) {
            gb[0] = __float22bfloat162_rn(make_float2(gg[0], gg[1]));
            gb[1] = __float22bfloat162_rn(make_float2(gg[2], gg[3]));
            gb[2] = __float22bfloat162_rn(make_float2(gg[4], gg[5]));
            gb[3] = __float22bfloat162_rn(make_float2(gg[6], gg[7]));
            g8[i8] = gu;
        }
        if constexpr (ComputeNorm) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) local_sq += gg[j] * gg[j];
        }
    }

    if (blockIdx.x == 0) {
        for (int i = (n8 << 3) + threadIdx.x; i < N; i += blockDim.x) {
            float wi = W_fp32[i];
            float g = __bfloat162float(grad_W_q[i]);
            if (fabsf(wi) > a) {
                g = 0.0f;
                grad_W_q[i] = __float2bfloat16(0.0f);
            } else if (ewgs_delta != 0.0f && g != 0.0f) {
                float qw = fmaxf(-1.0f, fminf(1.0f, rintf(wi * a_inv))) * a_raw;
                float sgn = (g > 0.0f) ? 1.0f : -1.0f;
                g *= fmaxf(0.0f, 1.0f + ewgs_delta * sgn * (wi - qw));
                grad_W_q[i] = __float2bfloat16(g);
            }
            if constexpr (ComputeNorm) local_sq += g * g;
        }
    }

    if constexpr (ComputeNorm) {
        local_sq = warp_sum(local_sq);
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
}

void launch_ternary_ste_mask(const float* W_fp32, const float* alpha,
                             __nv_bfloat16* grad_W_q, int N, cudaStream_t s) {
    int n8 = max(1, (N + 7) / 8);
    int GRID = min((n8 + 255) / 256, 1024);
    ternary_ste_mask_kernel<false><<<GRID, 256, 0, s>>>(W_fp32, alpha, 0.0f, grad_W_q, nullptr, N, 1.0f, 0.0f);
    CUDA_CHECK_LAST();
}

void launch_ternary_ste_mask_norm_sq(const float* W_fp32, const float* alpha,
                                     __nv_bfloat16* grad_W_q, float* grad_norm_sq,
                                     int N, cudaStream_t s,
                                     float ste_clip = 1.0f, float ewgs_delta = 0.0f) {
    int n8 = max(1, (N + 7) / 8);
    int GRID = min((n8 + 255) / 256, 1024);
    ternary_ste_mask_kernel<true><<<GRID, 256, 0, s>>>(W_fp32, alpha, 0.0f, grad_W_q, grad_norm_sq, N, ste_clip, ewgs_delta);
    CUDA_CHECK_LAST();
}

void launch_paper_ternary_ste_mask(const float* W, __nv_bfloat16* grad, int N, cudaStream_t s) {
    int n8 = max(1, (N + 7) / 8);
    int GRID = min((n8 + 255) / 256, 1024);
    ternary_ste_mask_kernel<false><<<GRID, 256, 0, s>>>(W, nullptr, 1.0f, grad, nullptr, N, 1.0f, 0.0f);
    CUDA_CHECK_LAST();
}

void launch_paper_ternary_ste_mask_norm_sq(const float* W, __nv_bfloat16* grad,
                                           float* grad_norm_sq, int N, cudaStream_t s) {
    int n8 = max(1, (N + 7) / 8);
    int GRID = min((n8 + 255) / 256, 1024);
    ternary_ste_mask_kernel<true><<<GRID, 256, 0, s>>>(W, nullptr, 1.0f, grad, grad_norm_sq, N, 1.0f, 0.0f);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// 4. QUANTIZE ALL LAYERS — runs before forward pass each step
//    Quantizes QKV, Out, ExpertW1, ExpertW2 weights for all 24 layers.
//    Called once per optimizer step (not per microstep).
// ---------------------------------------------------------------------------
void quantize_all_layer_weights(
    __nv_bfloat16** qkv_bf16, float** qkv_fp32, float* alpha_buf,
    __nv_bfloat16** out_bf16, float** out_fp32,
    __nv_bfloat16** w1_bf16,  float** w1_fp32,
    __nv_bfloat16** w2_bf16,  float** w2_fp32,
    int L, int C, int hi, int E, cudaStream_t s
) {
    for (int l = 0; l < L; ++l) {
        int N_qkv = 3 * C * C;
        int N_out = C * C;
        int N_w1  = E * hi * C;
        int N_w2  = E * C * hi;

        // Each weight matrix gets its own alpha (per-tensor AbsMean)
        // For simplicity, alpha_buf is a scratch float[1] reused per launch
        // Production: pre-allocate alpha_buf[L × 4] for full parallelism

        launch_ternary_abs_mean(qkv_fp32[l], alpha_buf, N_qkv, s);
        launch_ternary_quantize(qkv_fp32[l], alpha_buf, qkv_bf16[l], N_qkv, s);

        launch_ternary_abs_mean(out_fp32[l], alpha_buf, N_out, s);
        launch_ternary_quantize(out_fp32[l], alpha_buf, out_bf16[l], N_out, s);

        launch_ternary_abs_mean(w1_fp32[l], alpha_buf, N_w1, s);
        launch_ternary_quantize(w1_fp32[l], alpha_buf, w1_bf16[l], N_w1, s);

        launch_ternary_abs_mean(w2_fp32[l], alpha_buf, N_w2, s);
        launch_ternary_quantize(w2_fp32[l], alpha_buf, w2_bf16[l], N_w2, s);
    }
}
