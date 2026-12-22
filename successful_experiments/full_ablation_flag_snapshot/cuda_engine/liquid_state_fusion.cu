// =============================================================================
// liquid_state_fusion.cu — LSF SNN Membrane Dynamics (Forward & Backward)
// =============================================================================
// Pipeline role: computes variance-gated dynamic decay alpha and runs temporal
// EMA membrane recurrence H_t = alpha*H_{t-1} + (1-alpha)*M_t after each MoE.
// =============================================================================
#include "liquid_state_fusion.h"
#include "cuda_engine.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

// ===========================================================================
// 1. COMPUTE DYNAMIC ALPHA FROM M VARIANCE
//    α_dyn = α_min + (α_max - α_min) · σ(−scale · Var(M))
//    Parallel mean + var reduction over all NT×C elements.
//    Grid: (num_blocks,), Block: (256,)
// ===========================================================================
__global__ void compute_lsf_alpha_partials_kernel(
    const __nv_bfloat16* __restrict__ M,
    float* __restrict__ alpha_stats,
    int N  // NT * C
) {
    __shared__ float sums[8], squares[8];
    float local_sum = 0.0f, local_sq = 0.0f;
    const int n8 = N >> 3;
    const uint4* m8 = reinterpret_cast<const uint4*>(M);
    for (int i8 = blockIdx.x * blockDim.x + threadIdx.x; i8 < n8; i8 += gridDim.x * blockDim.x) {
        uint4 u = m8[i8];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b[k]);
            local_sum += f.x + f.y;
            local_sq  += f.x * f.x + f.y * f.y;
        }
    }
    if (blockIdx.x == 0) {
        for (int i = (n8 << 3) + threadIdx.x; i < N; i += blockDim.x) {
            float v = __bfloat162float(M[i]);
            local_sum += v;
            local_sq  += v * v;
        }
    }
    local_sum = warp_sum(local_sum);
    local_sq  = warp_sum(local_sq);

    if ((threadIdx.x & 31) == 0) {
        sums[threadIdx.x >> 5] = local_sum;
        squares[threadIdx.x >> 5] = local_sq;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float sum = 0.0f, sq = 0.0f;
        for (int w = 0; w < 8; ++w) { sum += sums[w]; sq += squares[w]; }
        alpha_stats[kLsfAlphaStatsOffset + blockIdx.x] = sum;
        alpha_stats[kLsfAlphaSqOffset + blockIdx.x] = sq;
    }
}

__global__ void finish_lsf_alpha_kernel(
    const float* __restrict__ alpha_stats, float* __restrict__ alpha_out,
    float var_scale, const float* __restrict__ d_var_scale,
    float alpha_min, float alpha_max, int N, int blocks
) {
    if (threadIdx.x != 0) return;
    float sum = 0.0f, sq = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        sum += alpha_stats[kLsfAlphaStatsOffset + b];
        sq += alpha_stats[kLsfAlphaSqOffset + b];
    }
    float mean = sum / (float)N;
    float var = fmaxf(0.0f, sq / (float)N - mean * mean);
    float vs = d_var_scale ? (*d_var_scale) : var_scale;
    float sig = 1.0f / (1.0f + expf(vs * var));
    alpha_out[0] = alpha_min + (alpha_max - alpha_min) * sig;
    alpha_out[1] = mean;
    alpha_out[kLsfAlphaVarOffset] = var;
}

void launch_finish_lsf_alpha(
    float* alpha_out, float var_scale, float alpha_min, float alpha_max,
    int NT, int C, int grid_blocks, cudaStream_t s,
    const float* d_var_scale
) {
    finish_lsf_alpha_kernel<<<1, 1, 0, s>>>(
        alpha_out, alpha_out, var_scale, d_var_scale, alpha_min, alpha_max, NT * C, grid_blocks);
    CUDA_CHECK_LAST();
}

void launch_compute_lsf_alpha(
    const __nv_bfloat16* M, float var_scale, float alpha_min, float alpha_max,
    float* alpha_out, int NT, int C, cudaStream_t s,
    const float* d_var_scale
) {
    int N     = NT * C;
    int BLOCK = 256;
    int GRID = min((N + BLOCK - 1) / BLOCK, kLsfReduceBlocks);
    compute_lsf_alpha_partials_kernel<<<GRID, BLOCK, 0, s>>>(M, alpha_out, N);
    CUDA_CHECK_LAST();
    finish_lsf_alpha_kernel<<<1, 1, 0, s>>>(
        alpha_out, alpha_out, var_scale, d_var_scale, alpha_min, alpha_max, N, GRID);
    CUDA_CHECK_LAST();
}

// ===========================================================================
// 2. LSF FORWARD — Serial T-step EMA scan
//    H_t = α·H_{t-1} + (1-α)·M_t
//    Grid: (num_blocks_C, B), Block: (BLOCK_C = 64,)
//    Each (b, c_block) pair scans T=512 time steps serially.
//    FP32 accumulation for H to avoid precision drift over T steps.
// ===========================================================================
__global__ void lsf_fwd_kernel(
    const __nv_bfloat16* __restrict__ M,   // [B, T, C]
    const float*         __restrict__ alpha,
    __nv_bfloat16*       __restrict__ H_io, // [B, C] in-out
    __nv_bfloat16*       __restrict__ H_out,// [B, T, C]
    int B, int T, int C
) {
    int pid_b  = blockIdx.y;
    int pid_c  = blockIdx.x;
    int c      = pid_c * blockDim.x + threadIdx.x;
    if (c >= C || pid_b >= B) return;

    float a       = *alpha;
    float one_m_a = 1.0f - a;

    // Load initial membrane state for this (b, c)
    float h = __bfloat162float(H_io[pid_b * C + c]);

    for (int t = 0; t < T; ++t) {
        float m = __bfloat162float(M[(pid_b * T + t) * C + c]);
        h = a * h + one_m_a * m;
        H_out[(pid_b * T + t) * C + c] = __float2bfloat16(h);
    }

    // Write back final membrane state
    H_io[pid_b * C + c] = __float2bfloat16(h);
}

// 2-elem BF162 vectorized LSF fwd: 32 threads/CTA = 1 warp = 64 elems/CTA -> 256 CTAs for B=16,C=1024!
// Saturates all 48 SMs on RTX 5070 with zero warp syncs and coalesced 32-bit transactions.
__global__ void lsf_fwd_b2_kernel(
    const __nv_bfloat16* __restrict__ M,
    const __nv_bfloat16* __restrict__ x_res,
    const float*         __restrict__ alpha,
    __nv_bfloat16*       __restrict__ H_io,
    __nv_bfloat16*       __restrict__ H_out,
    int B, int T, int C
) {
    int b = blockIdx.y;
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (b >= B || col >= C) return;
    float a = *alpha, one_m_a = 1.0f - a;
    float2 hf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(H_io + (size_t)b * C + col));
    const size_t base_b = (size_t)b * T * C + col;
    if (x_res) {
        for (int t = 0; t < T; ++t) {
            size_t off = base_b + (size_t)t * C;
            float2 mf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(M + off));
            float2 rf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_res + off));
            hf.x = a * hf.x + one_m_a * mf.x;
            hf.y = a * hf.y + one_m_a * mf.y;
            *reinterpret_cast<__nv_bfloat162*>(H_out + off) =
                __float22bfloat162_rn(make_float2(hf.x + rf.x, hf.y + rf.y));
        }
    } else {
        for (int t = 0; t < T; ++t) {
            size_t off = base_b + (size_t)t * C;
            float2 mf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(M + off));
            hf.x = a * hf.x + one_m_a * mf.x;
            hf.y = a * hf.y + one_m_a * mf.y;
            *reinterpret_cast<__nv_bfloat162*>(H_out + off) = __float22bfloat162_rn(hf);
        }
    }
    *reinterpret_cast<__nv_bfloat162*>(H_io + (size_t)b * C + col) = __float22bfloat162_rn(hf);
}

void launch_lsf_fwd(
    const __nv_bfloat16* M, const float* alpha,
    __nv_bfloat16* H_io, __nv_bfloat16* H_out,
    int B, int T, int C, cudaStream_t s,
    bool use_vec8, const __nv_bfloat16* x_res
) {
    if ((use_vec8 || x_res != nullptr) && (C & 1) == 0 && (C >= 64) && ((C & 63) == 0) &&
        ((((size_t)M | (size_t)H_io | (size_t)H_out | (size_t)x_res) & 3) == 0)) {
        dim3 grid(C / 64, B);
        lsf_fwd_b2_kernel<<<grid, 32, 0, s>>>(M, x_res, alpha, H_io, H_out, B, T, C);
        CUDA_CHECK_LAST();
        return;
    }
    int BLOCK_C    = (C >= 128 && (C & 31) == 0) ? 32 : 64;
    int num_c_blks = (C + BLOCK_C - 1) / BLOCK_C;
    dim3 grid(num_c_blks, B);
    lsf_fwd_kernel<<<grid, BLOCK_C, 0, s>>>(M, alpha, H_io, H_out, B, T, C);
    CUDA_CHECK_LAST();
}

// ===========================================================================
// 3. LSF BACKWARD — Reversed BPTT through EMA
//    λ_T = grad_H_out[T-1]
//    for t = T-1 down to 0:
//      grad_M[t] = (1-α) · λ_t
//      d_alpha  += λ_t · (H_{t-1} - M_t)
//      λ_{t-1}  = α · λ_t + grad_H_out[t-1]
// ===========================================================================
__global__ void lsf_bwd_kernel(
    const __nv_bfloat16* __restrict__ grad_H_out, // [B, T, C]
    const __nv_bfloat16* __restrict__ M,          // [B, T, C]
    const __nv_bfloat16* __restrict__ H_out,      // [B, T, C]
    const float*         __restrict__ alpha,
    __nv_bfloat16*       __restrict__ grad_M,     // [B, T, C]
    float*               __restrict__ grad_alpha_acc,// [1] atomic acc
    int B, int T, int C
) {
    int pid_b = blockIdx.y;
    int pid_c = blockIdx.x;
    int c     = pid_c * blockDim.x + threadIdx.x;
    if (c >= C || pid_b >= B) return;

    float a       = *alpha;
    float one_m_a = 1.0f - a;
    float lambda  = 0.0f;  // adjoint state
    float d_alpha = 0.0f;

    for (int t = T - 1; t >= 0; --t) {
        int off = (pid_b * T + t) * C + c;

        lambda += __bfloat162float(grad_H_out[off]);

        grad_M[off] = __float2bfloat16(one_m_a * lambda);

        // d_alpha contribution from this step
        float H_prev = (t > 0) ?
            __bfloat162float(H_out[(pid_b * T + t - 1) * C + c]) : 0.0f;
        float Mt = __bfloat162float(M[off]);
        d_alpha += lambda * (H_prev - Mt);

        // Propagate adjoint backward
        lambda = a * lambda;
    }

    // Reduce d_alpha across all (b, c) pairs
    d_alpha = warp_sum(d_alpha);
    if ((threadIdx.x & 31) == 0) atomicAdd(grad_alpha_acc, d_alpha);
}

__global__ void lsf_bwd_b2_kernel(
    const __nv_bfloat16* __restrict__ grad_H_out,
    const __nv_bfloat16* __restrict__ M,
    const __nv_bfloat16* __restrict__ H_out,
    const float*         __restrict__ alpha,
    __nv_bfloat16*       __restrict__ grad_M,
    float*               __restrict__ grad_alpha_acc,
    int B, int T, int C
) {
    int b = blockIdx.y;
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (b >= B || col >= C) return;
    float a = *alpha, one_m_a = 1.0f - a;
    float lx = 0.0f, ly = 0.0f, d_alpha = 0.0f;
    const size_t base_b = (size_t)b * T * C + col;
    for (int t = T - 1; t >= 0; --t) {
        size_t off = base_b + (size_t)t * C;
        float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(grad_H_out + off));
        float2 mf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(M + off));
        float2 hf = (t > 0) ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(H_out + off - C))
                            : make_float2(0.0f, 0.0f);
        lx += gf.x; ly += gf.y;
        *reinterpret_cast<__nv_bfloat162*>(grad_M + off) =
            __float22bfloat162_rn(make_float2(one_m_a * lx, one_m_a * ly));
        d_alpha += lx * (hf.x - mf.x) + ly * (hf.y - mf.y);
        lx *= a; ly *= a;
    }
    d_alpha = warp_sum(d_alpha);
    if ((threadIdx.x & 31) == 0 && d_alpha != 0.0f) atomicAdd(grad_alpha_acc, d_alpha);
}

void launch_lsf_bwd(
    const __nv_bfloat16* grad_H_out,
    const __nv_bfloat16* M, const __nv_bfloat16* H_out,
    const float* alpha,
    __nv_bfloat16* grad_M, float* grad_alpha_acc,
    int B, int T, int C, cudaStream_t s,
    bool use_vec8
) {
    if (use_vec8 && (C & 1) == 0 && (C >= 64) && ((C & 63) == 0) &&
        ((((size_t)grad_H_out | (size_t)M | (size_t)H_out | (size_t)grad_M) & 3) == 0)) {
        dim3 grid(C / 64, B);
        lsf_bwd_b2_kernel<<<grid, 32, 0, s>>>(grad_H_out, M, H_out, alpha, grad_M, grad_alpha_acc, B, T, C);
        CUDA_CHECK_LAST();
        return;
    }
    int BLOCK_C    = (C >= 128 && (C & 31) == 0) ? 32 : 64;
    int num_c_blks = (C + BLOCK_C - 1) / BLOCK_C;
    dim3 grid(num_c_blks, B);
    lsf_bwd_kernel<<<grid, BLOCK_C, 0, s>>>(
        grad_H_out, M, H_out, alpha, grad_M, grad_alpha_acc, B, T, C);
    CUDA_CHECK_LAST();
}

__global__ void lsf_alpha_bwd_kernel(
    const __nv_bfloat16* __restrict__ M,
    const float* __restrict__ alpha_stats,
    const float* __restrict__ grad_alpha,
    __nv_bfloat16* __restrict__ grad_M,
    float var_scale, const float* __restrict__ d_var_scale,
    float* __restrict__ d_vscale_acc,
    float alpha_min, float alpha_max, int N
) {
    float range = alpha_max - alpha_min;
    if (range <= 0.0f) return;
    float alpha = alpha_stats[0];
    float mean = alpha_stats[1];
    float var = alpha_stats[kLsfAlphaVarOffset];
    float vs = d_var_scale ? (*d_var_scale) : var_scale;
    float sigmoid = fminf(1.0f, fmaxf(0.0f, (alpha - alpha_min) / range));
    float d_alpha_d_var = -vs * range * sigmoid * (1.0f - sigmoid);
    float ga = *grad_alpha;
    if (d_vscale_acc && blockIdx.x == 0 && threadIdx.x == 0) {
        float d_vs = -var * range * sigmoid * (1.0f - sigmoid) * ga;
        atomicAdd(d_vscale_acc, d_vs);
    }
    float d_var_coef = 2.0f * ga * d_alpha_d_var / (float)N;
    const int n8 = N >> 3;
    const uint4* m8 = reinterpret_cast<const uint4*>(M);
    uint4* g8 = reinterpret_cast<uint4*>(grad_M);
    for (int i8 = blockIdx.x * blockDim.x + threadIdx.x; i8 < n8; i8 += gridDim.x * blockDim.x) {
        uint4 um = m8[i8];
        uint4 ug = g8[i8];
        const __nv_bfloat162* bm = reinterpret_cast<const __nv_bfloat162*>(&um);
        __nv_bfloat162* bg = reinterpret_cast<__nv_bfloat162*>(&ug);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xm = __bfloat1622float2(bm[k]);
            float2 xg = __bfloat1622float2(bg[k]);
            xg.x += d_var_coef * (xm.x - mean);
            xg.y += d_var_coef * (xm.y - mean);
            bg[k] = __float22bfloat162_rn(xg);
        }
        g8[i8] = ug;
    }
    if (blockIdx.x == 0) {
        for (int i = (n8 << 3) + threadIdx.x; i < N; i += blockDim.x) {
            float x = __bfloat162float(M[i]);
            float g = __bfloat162float(grad_M[i]) + d_var_coef * (x - mean);
            grad_M[i] = __float2bfloat16(g);
        }
    }
}

void launch_lsf_alpha_bwd(
    const __nv_bfloat16* M, const float* alpha_stats, const float* grad_alpha,
    __nv_bfloat16* grad_M, float var_scale, float alpha_min, float alpha_max,
    int NT, int C, cudaStream_t s,
    const float* d_var_scale, float* d_vscale_acc
) {
    int N = NT * C;
    int n8 = N >> 3;
    int blocks = max(1, min((n8 + 255) / 256, 512));
    lsf_alpha_bwd_kernel<<<blocks, 256, 0, s>>>(
        M, alpha_stats, grad_alpha, grad_M, var_scale, d_var_scale, d_vscale_acc,
        alpha_min, alpha_max, N);
    CUDA_CHECK_LAST();
}

// ===========================================================================
// 4. REFLECTIVE REGULARIZATION PENALTY (architecture.md §4.5)
//    L_ref = λ · [(μ_batch - μ_target)² + max(0, σ²_batch - τ_max)]
//    Uses per-workspace scratch buffer [kReflScratchFloats]:
//      [0..127] sum partials | [128..255] sq partials | [256..258] [mean, mean_grad, var_grad]
// ===========================================================================
__global__ void reflective_stats_partials_kernel(
    const __nv_bfloat16* __restrict__ M, float* __restrict__ scratch, int N
) {
    __shared__ float ssum[8], ssq[8];
    float ls = 0.0f, lq = 0.0f;
    const int n8 = N >> 3;
    const uint4* m8 = reinterpret_cast<const uint4*>(M);
    for (int i8 = blockIdx.x * blockDim.x + threadIdx.x; i8 < n8; i8 += gridDim.x * blockDim.x) {
        uint4 u = m8[i8];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(b[k]);
            ls += f.x + f.y;
            lq += f.x * f.x + f.y * f.y;
        }
    }
    if (blockIdx.x == 0) {
        for (int i = (n8 << 3) + threadIdx.x; i < N; i += blockDim.x) {
            float v = __bfloat162float(M[i]);
            ls += v;
            lq += v * v;
        }
    }
    ls = warp_sum(ls);
    lq = warp_sum(lq);
    if ((threadIdx.x & 31) == 0) {
        ssum[threadIdx.x >> 5] = ls;
        ssq[threadIdx.x >> 5]  = lq;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f, sq = 0.0f;
        for (int w = 0; w < 8; ++w) { sum += ssum[w]; sq += ssq[w]; }
        scratch[blockIdx.x] = sum;
        scratch[kReflReduceBlocks + blockIdx.x] = sq;
    }
}

__global__ void reflective_penalty_finish_kernel(
    const float* __restrict__ scratch,
    float* __restrict__ mu_running, float* __restrict__ l_reflect,
    float lambda, float tau_max, int N, int blocks
) {
    if (threadIdx.x != 0) return;
    float sum = 0.0f, sq = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        sum += scratch[b];
        sq  += scratch[kReflReduceBlocks + b];
    }
    float mean = sum / (float)N;
    float var  = fmaxf(0.0f, sq / (float)N - mean * mean);
    float mu_t = *mu_running;
    float p1   = (mean - mu_t) * (mean - mu_t);
    float p2   = fmaxf(0.0f, var - tau_max);
    *l_reflect = lambda * (p1 + p2);
}

void launch_reflective_penalty(
    const __nv_bfloat16* M,
    float* mu_running, float* l_reflect, float* scratch,
    float lambda, float tau_max, float /*ema_decay*/,
    int NT, int C, cudaStream_t s
) {
    int N = NT * C;
    int n8 = N >> 3;
    int blocks = max(1, min((n8 + 255) / 256, kReflReduceBlocks));
    reflective_stats_partials_kernel<<<blocks, 256, 0, s>>>(M, scratch, N);
    CUDA_CHECK_LAST();
    reflective_penalty_finish_kernel<<<1, 1, 0, s>>>(
        scratch, mu_running, l_reflect, lambda, tau_max, N, blocks);
    CUDA_CHECK_LAST();
}

__global__ void reflective_penalty_bwd_finish_kernel(
    float* __restrict__ scratch,
    float* __restrict__ mu_running,
    float lambda, float tau_max, float ema_decay, int N, int blocks
) {
    if (threadIdx.x != 0) return;
    float sum = 0.0f, sq = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        sum += scratch[b];
        sq  += scratch[kReflReduceBlocks + b];
    }
    float mean = sum / (float)N;
    float var  = fmaxf(0.0f, sq / (float)N - mean * mean);
    float mu_target = *mu_running;
    float* params = scratch + kReflReduceBlocks * 2;
    params[0] = mean;
    params[1] = 2.0f * lambda * (mean - mu_target) / (float)N;
    params[2] = (var > tau_max) ? 2.0f * lambda / (float)N : 0.0f;
    *mu_running = ema_decay * mu_target + (1.0f - ema_decay) * mean;
}

__global__ void reflective_penalty_bwd_apply_kernel(
    const __nv_bfloat16* __restrict__ M,
    const float* __restrict__ scratch,
    __nv_bfloat16* __restrict__ grad_M,
    int N
) {
    const float* params = scratch + kReflReduceBlocks * 2;
    float mean      = params[0];
    float mean_grad = params[1];
    float var_grad  = params[2];
    const int n8 = N >> 3;
    const uint4* m8 = reinterpret_cast<const uint4*>(M);
    uint4* g8       = reinterpret_cast<uint4*>(grad_M);
    for (int i8 = blockIdx.x * blockDim.x + threadIdx.x; i8 < n8; i8 += gridDim.x * blockDim.x) {
        uint4 um = m8[i8];
        uint4 ug = g8[i8];
        const __nv_bfloat162* bm = reinterpret_cast<const __nv_bfloat162*>(&um);
        __nv_bfloat162* bg       = reinterpret_cast<__nv_bfloat162*>(&ug);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xm = __bfloat1622float2(bm[k]);
            float2 xg = __bfloat1622float2(bg[k]);
            xg.x += mean_grad + var_grad * (xm.x - mean);
            xg.y += mean_grad + var_grad * (xm.y - mean);
            bg[k] = __float22bfloat162_rn(xg);
        }
        g8[i8] = ug;
    }
    if (blockIdx.x == 0) {
        for (int i = (n8 << 3) + threadIdx.x; i < N; i += blockDim.x) {
            float x = __bfloat162float(M[i]);
            float g = mean_grad + var_grad * (x - mean);
            grad_M[i] = __float2bfloat16(__bfloat162float(grad_M[i]) + g);
        }
    }
}

void launch_reflective_penalty_bwd(
    const __nv_bfloat16* M, float* mu_running, float* scratch, __nv_bfloat16* grad_M,
    float lambda, float tau_max, float ema_decay,
    int NT, int C, cudaStream_t s
) {
    int N = NT * C;
    int n8 = N >> 3;
    int blocks = max(1, min((n8 + 255) / 256, kReflReduceBlocks));
    reflective_stats_partials_kernel<<<blocks, 256, 0, s>>>(M, scratch, N);
    CUDA_CHECK_LAST();
    reflective_penalty_bwd_finish_kernel<<<1, 1, 0, s>>>(
        scratch, mu_running, lambda, tau_max, ema_decay, N, blocks);
    CUDA_CHECK_LAST();
    int apply_blocks = max(1, min((n8 + 255) / 256, 512));
    reflective_penalty_bwd_apply_kernel<<<apply_blocks, 256, 0, s>>>(M, scratch, grad_M, N);
    CUDA_CHECK_LAST();
}
