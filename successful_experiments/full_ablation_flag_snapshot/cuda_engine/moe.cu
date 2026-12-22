// =============================================================================
// moe.cu — Sparse Top-2 MoE Routing, Dispatch, Combine & Aux-Free Bias Update
// =============================================================================
// Pipeline role: Gumbel-STE Top-2 gating (E<=16), compact rows_pad=32 dispatch,
// scatter-combine fwd/bwd, and DeepSeek-V3 auxiliary-loss-free bias updates.
// =============================================================================
#include "moe.h"
#include "cuda_engine.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <cmath>

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

// ===========================================================================
// 1. TOP-2 GATING — Gumbel-STE (from author's friend's implementation)
//    Grid: (NT/BLOCK,), Block: (BLOCK=256,)
//    Each thread handles one token. E=4 fits in 4 registers — no SMEM.
//
//    Key change from prior softmax-first approach:
//      OLD: softmax(logits + Gaussian) → top-2 on probs → normalize
//      NEW: logits + Gumbel → top-2 on NOISED LOGITS (hard select)
//           → masked softmax over selected 2 only → normalize
//
//    Why: Gumbel-max trick makes argmax(logit + Gumbel) ≡ categorical sample.
//    STE: hard selection in forward, gradient flows only through selected
//    experts in backward — no "ghost gradient" to unselected experts.
//    probs[] still written as full-distribution softmax for load-balance loss.
// ===========================================================================
template <int E_MAX>
__global__ void top2_gating_kernel_t(
    const __nv_bfloat16* __restrict__ logits,    // [NT, E]
    float*               __restrict__ probs,     // [NT, E]
    int*                 __restrict__ topk_idx,  // [NT, 2]
    float*               __restrict__ topk_gates,// [NT, 2]
    int*                 __restrict__ expert_counts,
    const float*         __restrict__ expert_biases, // [E] or nullptr
    int NT, int E, float noise_std, const int* step, int noise_seed,
    int anneal_noise, int sched_mode, int decay_steps, int lr_step_offset
) {
    int tok = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= NT) return;

    int base = tok * E;
    float raw[E_MAX];
    float noised[E_MAX];

    unsigned step_seed = step ? (unsigned)(*step) : 0u;
    if (anneal_noise && noise_std > 0.0f && sched_mode == 1 && decay_steps > 0 && step) {
        int sched_t = (*step + 1) - lr_step_offset;
        int stable_end = (int)lrintf(0.80f * (float)decay_steps);
        if (sched_t > stable_end) {
            float denom = (float)((decay_steps > stable_end) ? (decay_steps - stable_end) : 1);
            float frac = fminf(1.0f, fmaxf(0.0f, (float)(sched_t - stable_end) / denom));
            noise_std *= (1.0f - frac);
        }
    }
    float mx = -FLT_MAX;
    for (int e = 0; e < E; ++e) {
        raw[e] = __bfloat162float(logits[base + e]);
        mx = fmaxf(mx, raw[e]);
        float bias_e = expert_biases ? expert_biases[e] : 0.0f;
        if (noise_std > 0.0f) {
            unsigned h = (unsigned)(tok * 0x9e3779b9u) ^
                         (unsigned)(e * 0x85ebca6bu) ^
                         (unsigned)(noise_seed * 0xc2b2ae35u) ^
                         (step_seed * 0x27d4eb2fu);
            h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15;
            float u1 = ((h  & 0x00ffffffu) + 1.0f) * (1.0f / 16777217.0f);
            float g  = -logf(-logf(u1));
            noised[e] = raw[e] + bias_e + noise_std * g;
        } else {
            noised[e] = raw[e] + bias_e;
        }
    }

    float s = 0.0f;
    float p[E_MAX];
    for (int e = 0; e < E; ++e) { p[e] = expf(raw[e] - mx); s += p[e]; }
    float inv_s = 1.0f / (s + 1e-8f);
    for (int e = 0; e < E; ++e) probs[base + e] = p[e] * inv_s;

    int i0 = 0;
    for (int e = 1; e < E; ++e) if (noised[e] > noised[i0]) i0 = e;
    int i1 = (i0 == 0) ? 1 : 0;
    for (int e = 0; e < E; ++e)
        if (e != i0 && noised[e] > noised[i1]) i1 = e;

    float mx2  = fmaxf(raw[i0], raw[i1]);
    float e0   = expf(raw[i0] - mx2);
    float e1   = expf(raw[i1] - mx2);
    float gsum = e0 + e1 + 1e-8f;

    topk_idx  [tok * 2 + 0] = i0;  topk_idx  [tok * 2 + 1] = i1;
    topk_gates[tok * 2 + 0] = e0 / gsum;
    topk_gates[tok * 2 + 1] = e1 / gsum;

    if (expert_counts) {
        __shared__ int s_counts[E_MAX];
        if (threadIdx.x < E) s_counts[threadIdx.x] = 0;
        __syncthreads();
        atomicAdd(&s_counts[i0], 1);
        atomicAdd(&s_counts[i1], 1);
        __syncthreads();
        if (threadIdx.x < E && s_counts[threadIdx.x] > 0) {
            atomicAdd(&expert_counts[threadIdx.x], s_counts[threadIdx.x]);
        }
    }
}

static inline void dispatch_top2_gating(
    const __nv_bfloat16* logits, float* probs,
    int* topk_idx, float* topk_gates, int* expert_counts,
    int NT, int E, float noise_std, const int* step, int noise_seed,
    const float* expert_biases, cudaStream_t s,
    int anneal_noise = 0, int sched_mode = 0, int decay_steps = 0, int lr_step_offset = 0
) {
    int grid = (NT + 255) / 256;
    if (E == 4) {
        top2_gating_kernel_t<4><<<grid, 256, 0, s>>>(
            logits, probs, topk_idx, topk_gates, expert_counts, expert_biases, NT, 4,
            noise_std, step, noise_seed, anneal_noise, sched_mode, decay_steps, lr_step_offset);
    } else if (E == 8) {
        top2_gating_kernel_t<8><<<grid, 256, 0, s>>>(
            logits, probs, topk_idx, topk_gates, expert_counts, expert_biases, NT, 8,
            noise_std, step, noise_seed, anneal_noise, sched_mode, decay_steps, lr_step_offset);
    } else {
        top2_gating_kernel_t<16><<<grid, 256, 0, s>>>(
            logits, probs, topk_idx, topk_gates, expert_counts, expert_biases, NT, E,
            noise_std, step, noise_seed, anneal_noise, sched_mode, decay_steps, lr_step_offset);
    }
    CUDA_CHECK_LAST();
}

void launch_top2_gating(
    const __nv_bfloat16* logits, float* probs,
    int* topk_idx, float* topk_gates,
    int NT, int E, float noise_std, const int* step, int noise_seed,
    const float* expert_biases, cudaStream_t s
) {
    dispatch_top2_gating(logits, probs, topk_idx, topk_gates, nullptr, NT, E, noise_std, step, noise_seed, expert_biases, s);
}

void launch_top2_gating_count(
    const __nv_bfloat16* logits, float* probs,
    int* topk_idx, float* topk_gates, int* expert_counts,
    int NT, int E, float noise_std, const int* step, int noise_seed,
    const float* expert_biases, cudaStream_t s,
    int anneal_noise, int sched_mode, int decay_steps, int lr_step_offset
) {
    dispatch_top2_gating(logits, probs, topk_idx, topk_gates, expert_counts, NT, E,
                         noise_std, step, noise_seed, expert_biases, s,
                         anneal_noise, sched_mode, decay_steps, lr_step_offset);
}

// Dynamic router bias update (DeepSeek-V3 Auxiliary-Loss-Free load balancing)
__global__ void update_expert_biases_kernel(
    float*       __restrict__ expert_biases, // [E]
    const int*   __restrict__ expert_counts, // [E]
    int NT, int K, int E, float gamma
) {
    int e = threadIdx.x;
    if (e >= E) return;
    float total_routes = (float)(NT * K);
    float f_e = (float)expert_counts[e] / (total_routes + 1e-8f);
    float target = 1.0f / (float)E;
    // DeepSeek-V3 controller update: reduce bias if overloaded, increase if underloaded
    expert_biases[e] -= gamma * (f_e - target);
}

__global__ void update_expert_biases_accum_kernel(
    float*     __restrict__ expert_biases,
    const int* __restrict__ counts_cache,
    int layer_idx, int L, int accum_steps,
    int NT, int K, int E, float gamma,
    const int* __restrict__ step, int sched_mode, int decay_steps, int lr_step_offset
) {
    if (sched_mode == 1 && decay_steps > 0 && step) {
        int sched_t = (*step) - lr_step_offset;
        int stable_end = (int)lrintf(0.80f * (float)decay_steps);
        if (sched_t > stable_end) return; // freeze router biases during final 20% WSD cooldown
    }
    int e = threadIdx.x;
    if (e >= E) return;
    long long sum_c = 0;
    for (int u = 0; u < accum_steps; ++u)
        sum_c += counts_cache[((size_t)u * L + layer_idx) * E + e];
    float total_routes = (float)NT * (float)K * (float)accum_steps;
    float f_e = (float)sum_c / (total_routes + 1e-8f);
    float target = 1.0f / (float)E;
    expert_biases[e] -= gamma * (f_e - target);
}

void launch_update_expert_biases(
    float* expert_biases, const int* expert_counts,
    int NT, int K, int E, float gamma, cudaStream_t s
) {
    if (!expert_biases || !expert_counts) return;
    update_expert_biases_kernel<<<1, E, 0, s>>>(
        expert_biases, expert_counts, NT, K, E, gamma);
    CUDA_CHECK_LAST();
}

void launch_update_expert_biases_accum(
    float* expert_biases, const int* expert_counts_cache, int layer_idx, int L,
    int accum_steps, int NT, int K, int E, float gamma,
    const int* step, int sched_mode, int decay_steps, int lr_step_offset,
    cudaStream_t s
) {
    if (!expert_biases || !expert_counts_cache) return;
    update_expert_biases_accum_kernel<<<1, E, 0, s>>>(
        expert_biases, expert_counts_cache, layer_idx, L, accum_steps,
        NT, K, E, gamma, step, sched_mode, decay_steps, lr_step_offset);
    CUDA_CHECK_LAST();
}

__global__ void expert_offsets_kernel(const int* counts, int* offsets, int E) {
    if (blockIdx.x || threadIdx.x) return;
    int total = 0;
    offsets[0] = 0;
    for (int e = 0; e < E; ++e) {
        total += (counts[e] + 31) & ~31;
        offsets[e + 1] = total;
    }
}

__global__ void expert_offsets_fixed_kernel(int* offsets, int E, int cap_pad) {
    int i = threadIdx.x;
    if (i <= E) offsets[i] = i * cap_pad;
}

void launch_expert_offsets(const int* counts, int* offsets, int E, cudaStream_t s) {
    expert_offsets_kernel<<<1, 1, 0, s>>>(counts, offsets, E);
    CUDA_CHECK_LAST();
}

void launch_expert_offsets_fixed(int* offsets, int E, int cap_pad, cudaStream_t s) {
    expert_offsets_fixed_kernel<<<1, E + 1, 0, s>>>(offsets, E, cap_pad);
    CUDA_CHECK_LAST();
}

__global__ void zero_expert_tails_kernel(
    __nv_bfloat16* __restrict__ buf,
    const int*     __restrict__ counts,
    const int*     __restrict__ offsets,
    int dim
) {
    int e = blockIdx.x;
    int cnt = counts[e];
    int padded = (cnt + 31) & ~31;
    int r = cnt + blockIdx.y;
    if (r >= padded) return;
    uint4 zero = make_uint4(0, 0, 0, 0);
    uint4* row = reinterpret_cast<uint4*>(buf + ((size_t)offsets[e] + r) * dim);
    for (int v = threadIdx.x; v < dim / 8; v += blockDim.x) row[v] = zero;
}

__global__ void zero_expert_tails_cap_kernel(
    __nv_bfloat16* __restrict__ buf,
    const int*     __restrict__ counts,
    const int*     __restrict__ offsets,
    int cap_pad, int dim
) {
    int e = blockIdx.x;
    int cnt = counts[e];
    int off = offsets[e];
    uint4 zero = make_uint4(0, 0, 0, 0);
    int dim8 = dim >> 3;
    for (int r = cnt + blockIdx.y; r < cap_pad; r += gridDim.y) {
        uint4* row = reinterpret_cast<uint4*>(buf + ((size_t)off + r) * dim);
        for (int v = threadIdx.x; v < dim8; v += blockDim.x) row[v] = zero;
    }
}

void launch_zero_expert_tails(__nv_bfloat16* buf, const int* counts, const int* offsets,
                              int E, int dim, cudaStream_t s) {
    int blk = (dim >= 8) ? min(dim / 8, 256) : 1;
    zero_expert_tails_kernel<<<dim3(E, 31), blk, 0, s>>>(buf, counts, offsets, dim);
    CUDA_CHECK_LAST();
}

void launch_zero_expert_tails_cap(__nv_bfloat16* buf, const int* counts, const int* offsets,
                                  int E, int cap_pad, int dim, cudaStream_t s) {
    int blk = (dim >= 8) ? min(dim / 8, 128) : 1;
    int gy = min(cap_pad, 64);
    zero_expert_tails_cap_kernel<<<dim3(E, gy), blk, 0, s>>>(buf, counts, offsets, cap_pad, dim);
    CUDA_CHECK_LAST();
}

// ===========================================================================
// 2. DISPATCH GATHER (vec8 uint4 — 128-bit, 8×BF16 per load)
//    Grid: (NTK,), Block: (C/8 = 128,)   for C=1024
//    Each block copies one row of dispatch_x from x[topk_idx[tok,k], :]
// ===========================================================================
__global__ void dispatch_gather_kernel(
    const __nv_bfloat16* __restrict__ x,         // [NT, C]
    const int*           __restrict__ topk_idx,  // [NT, K]
    __nv_bfloat16*       __restrict__ dispatch_x,// [NTK, C]
    int NT, int K, int C
) {
    int flat = blockIdx.x;  // flat ∈ [0, NTK)
    int tok  = flat / K;
    // No expert routing needed here — we just gather token copies
    // Expert routing happens in the scatter-combine after W2
    int src_row = tok;  // all K copies from the same token
    int vec8    = threadIdx.x;  // ∈ [0, C/8)
    if (vec8 >= C / 8) return;

    const uint4* src = reinterpret_cast<const uint4*>(x + src_row * C + vec8 * 8);
    uint4*       dst = reinterpret_cast<uint4*>(dispatch_x + flat * C + vec8 * 8);
    *dst = *src;
}

void launch_dispatch_gather(
    const __nv_bfloat16* x, const int* topk_idx,
    __nv_bfloat16* dispatch_x,
    int NT, int K, int C, cudaStream_t s
) {
    int NTK = NT * K;
    dispatch_gather_kernel<<<NTK, C / 8, 0, s>>>(x, topk_idx, dispatch_x, NT, K, C);
    CUDA_CHECK_LAST();
}

__global__ void sparse_dispatch_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ topk_idx,
    __nv_bfloat16* __restrict__ dispatch_x, int* __restrict__ route_pos,
    int* __restrict__ route_write, const int* __restrict__ offsets, int NT, int K, int C
) {
    int flat = blockIdx.x;
    int tok = flat / K;
    if (tok >= NT) return;
    int e = topk_idx[flat];
    __shared__ int pos;
    if (threadIdx.x == 0) pos = atomicAdd(&route_write[e], 1);
    __syncthreads();
    route_pos[flat] = pos;
    int vec = threadIdx.x;
    if (vec < C / 8) {
        const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)tok * C + vec * 8);
        uint4* dst = reinterpret_cast<uint4*>(dispatch_x + ((size_t)offsets[e] + pos) * C + vec * 8);
        *dst = *src;
    }
}

void launch_sparse_dispatch(
    const __nv_bfloat16* x, const int* topk_idx,
    __nv_bfloat16* dispatch_x, int* route_pos, int* route_write,
    const int* offsets, int NT, int K, int E, int C, cudaStream_t s
) {
    CUDA_CHECK(cudaMemsetAsync(route_write, 0, (size_t)E * sizeof(int), s));
    sparse_dispatch_kernel<<<NT * K, C / 8, 0, s>>>(
        x, topk_idx, dispatch_x, route_pos, route_write, offsets, NT, K, C);
    CUDA_CHECK_LAST();
}

__global__ void sparse_dispatch_cached_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ topk_idx,
    const int* __restrict__ route_pos, __nv_bfloat16* __restrict__ dispatch_x,
    const int* __restrict__ offsets, int NT, int K, int C
) {
    int flat = blockIdx.x;
    int tok = flat / K;
    if (tok >= NT) return;
    int e = topk_idx[flat];
    int pos = route_pos[flat];
    int vec = threadIdx.x;
    if (vec < C / 8) {
        const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)tok * C + vec * 8);
        uint4* dst = reinterpret_cast<uint4*>(dispatch_x + ((size_t)offsets[e] + pos) * C + vec * 8);
        *dst = *src;
    }
}

void launch_sparse_dispatch_cached(
    const __nv_bfloat16* x, const int* topk_idx, const int* route_pos,
    __nv_bfloat16* dispatch_x, const int* offsets, int NT, int K, int C,
    cudaStream_t s
) {
    sparse_dispatch_cached_kernel<<<NT * K, C / 8, 0, s>>>(
        x, topk_idx, route_pos, dispatch_x, offsets, NT, K, C);
    CUDA_CHECK_LAST();
}

__global__ void sparse_combine_fwd_kernel(
    const __nv_bfloat16* __restrict__ expert_out,
    const __nv_bfloat16* __restrict__ x_residual,
    const int* __restrict__ topk_idx, const int* __restrict__ route_pos,
    const int* __restrict__ offsets,
    const float* __restrict__ gates, __nv_bfloat16* __restrict__ out,
    int NT, int K, int C
) {
    int tok = blockIdx.x;
    int col = threadIdx.x * 8;
    if (col >= C) return;
    float v[8] = {};
    if (x_residual) {
        uint4 xr = *reinterpret_cast<const uint4*>(x_residual + (size_t)tok * C + col);
        const __nv_bfloat162* xrb = reinterpret_cast<const __nv_bfloat162*>(&xr);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xrb[j]);
            v[j * 2 + 0] = xf.x;
            v[j * 2 + 1] = xf.y;
        }
    }
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        int e = topk_idx[tok * K + k];
        int pos = route_pos[tok * K + k];
        float g = gates[tok * K + k];
        uint4 ue = *reinterpret_cast<const uint4*>(expert_out + ((size_t)offsets[e] + pos) * C + col);
        const __nv_bfloat162* eb = reinterpret_cast<const __nv_bfloat162*>(&ue);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 ef = __bfloat1622float2(eb[j]);
            v[j * 2 + 0] += g * ef.x;
            v[j * 2 + 1] += g * ef.y;
        }
    }
    uint4 packed;
    __nv_bfloat162* pv = reinterpret_cast<__nv_bfloat162*>(&packed);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        pv[j] = __float22bfloat162_rn(make_float2(v[j * 2 + 0], v[j * 2 + 1]));
    }
    *reinterpret_cast<uint4*>(out + (size_t)tok * C + col) = packed;
}

void launch_sparse_combine_fwd(
    const __nv_bfloat16* expert_out, const __nv_bfloat16* x_residual,
    const int* topk_idx, const int* route_pos, const int* offsets,
    const float* topk_gates, __nv_bfloat16* moe_out, int NT, int K, int C, cudaStream_t s
) {
    sparse_combine_fwd_kernel<<<NT, C / 8, 0, s>>>(
        expert_out, x_residual, topk_idx, route_pos, offsets, topk_gates, moe_out, NT, K, C);
    CUDA_CHECK_LAST();
}

// Persistent kLsfReduceBlocks-CTA fused sparse combine + LSF partial sum/sq
__global__ void sparse_combine_lsf_stats_fwd_kernel(
    const __nv_bfloat16* __restrict__ expert_out,
    const int* __restrict__ topk_idx, const int* __restrict__ route_pos,
    const int* __restrict__ offsets, const float* __restrict__ gates,
    __nv_bfloat16* __restrict__ out, float* __restrict__ lsf_alpha_scratch,
    int NT, int K, int C
) {
    const int c8 = C >> 3;
    float lsum = 0.0f, lsq = 0.0f;
    for (int tok = blockIdx.x; tok < NT; tok += gridDim.x) {
        int e0 = topk_idx[tok * K + 0], p0 = route_pos[tok * K + 0];
        int e1 = topk_idx[tok * K + 1], p1 = route_pos[tok * K + 1];
        float g0 = gates[tok * K + 0], g1 = gates[tok * K + 1];
        size_t o0 = ((size_t)offsets[e0] + p0) * C;
        size_t o1 = ((size_t)offsets[e1] + p1) * C;
        for (int v = threadIdx.x; v < c8; v += blockDim.x) {
            int col = v << 3;
            uint4 u0 = *reinterpret_cast<const uint4*>(expert_out + o0 + col);
            uint4 u1 = *reinterpret_cast<const uint4*>(expert_out + o1 + col);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
            uint4 packed;
            __nv_bfloat162* pv = reinterpret_cast<__nv_bfloat162*>(&packed);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(b0[j]);
                float2 f1 = __bfloat1622float2(b1[j]);
                float vx = g0 * f0.x + g1 * f1.x;
                float vy = g0 * f0.y + g1 * f1.y;
                lsum += vx + vy;
                lsq  += vx * vx + vy * vy;
                pv[j] = __float22bfloat162_rn(make_float2(vx, vy));
            }
            *reinterpret_cast<uint4*>(out + (size_t)tok * C + col) = packed;
        }
    }
    lsum = warp_sum(lsum);
    lsq  = warp_sum(lsq);
    __shared__ float ssum[8], ssq[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { ssum[wid] = lsum; ssq[wid] = lsq; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f, sq = 0.0f;
        int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) { sum += ssum[w]; sq += ssq[w]; }
        lsf_alpha_scratch[kLsfAlphaStatsOffset + blockIdx.x] = sum;
        lsf_alpha_scratch[kLsfAlphaSqOffset + blockIdx.x]    = sq;
    }
}

void launch_sparse_combine_lsf_stats_fwd(
    const __nv_bfloat16* expert_out,
    const int* topk_idx, const int* route_pos, const int* offsets,
    const float* topk_gates, __nv_bfloat16* moe_out, float* lsf_alpha_scratch,
    int NT, int K, int C, cudaStream_t s
) {
    if (K == 2 && (C & 7) == 0) {
        int blk = min(C / 8, 256);
        sparse_combine_lsf_stats_fwd_kernel<<<kLsfReduceBlocks, blk, 0, s>>>(
            expert_out, topk_idx, route_pos, offsets, topk_gates, moe_out,
            lsf_alpha_scratch, NT, K, C);
        CUDA_CHECK_LAST();
        return;
    }
    launch_sparse_combine_fwd(expert_out, nullptr, topk_idx, route_pos, offsets, topk_gates, moe_out, NT, K, C, s);
}

__global__ void sparse_combine_bwd_kernel(
    const __nv_bfloat16* __restrict__ dm,
    const __nv_bfloat16* __restrict__ expert_out,
    const int* __restrict__ topk_idx, const int* __restrict__ route_pos,
    const int* __restrict__ offsets,
    const float* __restrict__ gates, __nv_bfloat16* __restrict__ dy,
    float* __restrict__ dg, int NT, int K, int C
) {
    constexpr int MAX_K = 8;
    if (K > MAX_K) return;
    int tok = blockIdx.x;
    __shared__ float sums[MAX_K][32];
    float local[MAX_K] = {};
    const int n8 = C >> 3;
    for (int v = threadIdx.x; v < n8; v += blockDim.x) {
        int col = v * 8;
        uint4 udm = *reinterpret_cast<const uint4*>(dm + (size_t)tok * C + col);
        const __nv_bfloat162* dmb = reinterpret_cast<const __nv_bfloat162*>(&udm);
        float2 dmf[4] = {
            __bfloat1622float2(dmb[0]), __bfloat1622float2(dmb[1]),
            __bfloat1622float2(dmb[2]), __bfloat1622float2(dmb[3])
        };
        #pragma unroll
    for (int k = 0; k < K; ++k) {
            int e = topk_idx[tok * K + k];
            int pos = route_pos[tok * K + k];
            size_t eo_off = ((size_t)offsets[e] + pos) * C + col;
            float g = gates[tok * K + k];
            uint4 ueo = *reinterpret_cast<const uint4*>(expert_out + eo_off);
            const __nv_bfloat162* eob = reinterpret_cast<const __nv_bfloat162*>(&ueo);
            uint4 udy;
            __nv_bfloat162* dyb = reinterpret_cast<__nv_bfloat162*>(&udy);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 eof = __bfloat1622float2(eob[j]);
                dyb[j] = __float22bfloat162_rn(make_float2(dmf[j].x * g, dmf[j].y * g));
                local[k] += dmf[j].x * eof.x + dmf[j].y * eof.y;
            }
            *reinterpret_cast<uint4*>(dy + eo_off) = udy;
        }
    }
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        float v = warp_sum(local[k]);
        if ((threadIdx.x & 31) == 0) sums[k][threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        #pragma unroll
    for (int k = 0; k < K; ++k) {
            float v = threadIdx.x < (blockDim.x / 32) ? sums[k][threadIdx.x] : 0.f;
            v = warp_sum(v);
            if (threadIdx.x == 0) dg[tok * K + k] = v;
        }
    }
}

void launch_sparse_combine_bwd(
    const __nv_bfloat16* dm, const __nv_bfloat16* expert_out,
    const int* topk_idx, const int* route_pos, const int* offsets, const float* topk_gates,
    __nv_bfloat16* dy, float* dg, int NT, int K, int C, cudaStream_t s
) {
    int blk = (C >= 256 && (C & 7) == 0) ? min(C / 8, 256) : 256;
    sparse_combine_bwd_kernel<<<NT, blk, 0, s>>>(
        dm, expert_out, topk_idx, route_pos, offsets, topk_gates, dy, dg, NT, K, C);
    CUDA_CHECK_LAST();
}

__global__ void sparse_input_grad_combine_kernel(
    const __nv_bfloat16* __restrict__ route_dx,
    const int* __restrict__ topk_idx, const int* __restrict__ route_pos,
    const int* __restrict__ offsets, __nv_bfloat16* __restrict__ dx,
    int NT, int K, int C
) {
    int tok = blockIdx.x;
    const int n8 = C >> 3;
    for (int v = threadIdx.x; v < n8; v += blockDim.x) {
        int col = v * 8;
        float sum[8] = {};
        #pragma unroll
    for (int k = 0; k < K; ++k) {
            int flat = tok * K + k;
            int e = topk_idx[flat];
            int pos = route_pos[flat];
            uint4 ur = *reinterpret_cast<const uint4*>(route_dx + ((size_t)offsets[e] + pos) * C + col);
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&ur);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 rf = __bfloat1622float2(rb[j]);
                sum[j * 2 + 0] += rf.x;
                sum[j * 2 + 1] += rf.y;
            }
        }
        uint4 udx;
        __nv_bfloat162* dxb = reinterpret_cast<__nv_bfloat162*>(&udx);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dxb[j] = __float22bfloat162_rn(make_float2(sum[j * 2 + 0], sum[j * 2 + 1]));
        }
        *reinterpret_cast<uint4*>(dx + (size_t)tok * C + col) = udx;
    }
}

void launch_sparse_input_grad_combine(
    const __nv_bfloat16* route_dx, const int* topk_idx, const int* route_pos,
    const int* offsets, __nv_bfloat16* dx, int NT, int K, int C, cudaStream_t s
) {
    int blk = (C >= 256 && (C & 7) == 0) ? min(C / 8, 256) : 256;
    sparse_input_grad_combine_kernel<<<NT, blk, 0, s>>>(
        route_dx, topk_idx, route_pos, offsets, dx, NT, K, C);
    CUDA_CHECK_LAST();
}

// 3a. IN-PLACE GELU FORWARD (vec8 uint4 — memory-bound)
// ===========================================================================
__global__ void gelu_fwd_vec8_kernel(__nv_bfloat16* x, int N8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N8) return;

    uint4 v = *reinterpret_cast<uint4*>(x + i * 8);
    __nv_bfloat16* e = reinterpret_cast<__nv_bfloat16*>(&v);

    constexpr float kSqrt2Pi = 0.7978845608f;
    constexpr float kCoef    = 0.044715f;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v_ = __bfloat162float(e[j]);
        float t  = tanhf(kSqrt2Pi * (v_ + kCoef * v_ * v_ * v_));
        e[j] = __float2bfloat16(0.5f * v_ * (1.0f + t));
    }
    *reinterpret_cast<uint4*>(x + i * 8) = v;
}

void launch_gelu_fwd_inplace(__nv_bfloat16* x, int N, cudaStream_t s) {
    int N8 = N / 8, BLOCK = 256;
    gelu_fwd_vec8_kernel<<<(N8 + BLOCK - 1) / BLOCK, BLOCK, 0, s>>>(x, N8);
    CUDA_CHECK_LAST();
}

// ===========================================================================
// 3b. FUSED GELU + STASH — eliminates D2D memcpy for pre-GELU checkpoint
//     Reads h1_in once, writes stash (pre-GELU copy) AND gelu output.
//     This removes the 16 MB cudaMemcpyAsync per layer (384 MB/step total).
// ===========================================================================
__global__ void gelu_fwd_stash_vec8_kernel(
    const __nv_bfloat16* __restrict__ h1_in,   // [NTK, hi] pre-GELU input
    __nv_bfloat16*       __restrict__ stash,   // [NTK, hi] pre-GELU checkpoint
    __nv_bfloat16*       __restrict__ h1_out,  // [NTK, hi] post-GELU output
    int N8
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N8) return;

    uint4 v = *reinterpret_cast<const uint4*>(h1_in + i * 8);
    // Write pre-GELU stash (raw copy)
    *reinterpret_cast<uint4*>(stash + i * 8) = v;

    // Apply GELU in-register
    __nv_bfloat16* e = reinterpret_cast<__nv_bfloat16*>(&v);
    constexpr float kSqrt2Pi = 0.7978845608f;
    constexpr float kCoef    = 0.044715f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float vf = __bfloat162float(e[j]);
        float t  = tanhf(kSqrt2Pi * (vf + kCoef * vf * vf * vf));
        e[j] = __float2bfloat16(0.5f * vf * (1.0f + t));
    }
    *reinterpret_cast<uint4*>(h1_out + i * 8) = v;
}

void launch_gelu_fwd_stash(
    const __nv_bfloat16* h1_in,
    __nv_bfloat16*       stash,
    __nv_bfloat16*       h1_out,
    int N, cudaStream_t s
) {
    int N8 = N / 8, BLOCK = 256;
    gelu_fwd_stash_vec8_kernel<<<(N8 + BLOCK - 1) / BLOCK, BLOCK, 0, s>>>(
        h1_in, stash, h1_out, N8);
    CUDA_CHECK_LAST();
}


// ===========================================================================
// 4. GELU BACKWARD — SCALAR (MANDATORY)
//    Compute chain: tanh, sech², multiply. Transcendental units on SM120 are
//    shared per warp. Vectorizing 8 chains per thread serializes them onto
//    the same unit → kills SM ILP. Scalar = one chain per thread = max ILP.
//    This matches the observation in memory.md §4.3.
// ===========================================================================
__device__ __forceinline__ float d_gelu_scalar(float v) {
    constexpr float kSqrt2Pi = 0.7978845608f;
    constexpr float kCoef    = 0.044715f;
    float x3  = v * v * v;
    float arg = kSqrt2Pi * (v + kCoef * x3);
    float th  = tanhf(arg);
    float s2  = 1.0f - th * th;
    return 0.5f * (1.0f + th) +
           0.5f * v * s2 * kSqrt2Pi * (1.0f + 3.0f * kCoef * v * v);
}

__global__ void gelu_bwd_kernel(
    const __nv_bfloat16* __restrict__ x_pre,
    const __nv_bfloat16* __restrict__ grad_out,
    __nv_bfloat16*       __restrict__ grad_x,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float v  = __bfloat162float(x_pre[i]);
    float go = __bfloat162float(grad_out[i]);
    grad_x[i] = __float2bfloat16(d_gelu_scalar(v) * go);
}

__global__ void gelu_bwd_u4_kernel(
    const __nv_bfloat16* __restrict__ x_pre,
    const __nv_bfloat16* __restrict__ grad_out,
    __nv_bfloat16*       __restrict__ grad_x,
    int N, int N8
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N8) {
        uint4 vx = reinterpret_cast<const uint4*>(x_pre)[idx];
        uint4 vg = reinterpret_cast<const uint4*>(grad_out)[idx];
        __nv_bfloat162* bx = reinterpret_cast<__nv_bfloat162*>(&vx);
        const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(bx[j]);
            float2 fg = __bfloat1622float2(bg[j]);
            bx[j] = make_bfloat162(
                __float2bfloat16(d_gelu_scalar(fx.x) * fg.x),
                __float2bfloat16(d_gelu_scalar(fx.y) * fg.y));
        }
        reinterpret_cast<uint4*>(grad_x)[idx] = vx;
    }
    if (blockIdx.x == 0 && threadIdx.x < (N & 7)) {
        int tail = (N8 << 3) + threadIdx.x;
        float v  = __bfloat162float(x_pre[tail]);
        float go = __bfloat162float(grad_out[tail]);
        grad_x[tail] = __float2bfloat16(d_gelu_scalar(v) * go);
    }
}

void launch_gelu_bwd(
    const __nv_bfloat16* x_pre, const __nv_bfloat16* grad_out,
    __nv_bfloat16* grad_x, int N, cudaStream_t s
) {
    // Scalar kernel preserves SM120 SFU ILP per header comment
    gelu_bwd_kernel<<<(N + 255) / 256, 256, 0, s>>>(x_pre, grad_out, grad_x, N);
    CUDA_CHECK_LAST();
}

// ===========================================================================
// 4b. SQUARED RELU (ReLU² = max(0, x)²) — BitNet 2B4T / Primer Architecture
//     Advantages for Ternary 1.58-bit on SM120 (Blackwell RTX 5070):
//       1. Zero transcendental SFU ops: GELU uses tanhf, which serializes
//          threads on the SM SFU. ReLU² uses only fmaxf and multiply.
//       2. Full vec8 (uint4) vectorization in both forward and backward!
//       3. High activation sparsity (~70-90% exact zeros), perfectly
//          complementing {-1, 0, +1} ternary weights.
// ===========================================================================
__global__ void relu2_fwd_vec8_kernel(__nv_bfloat16* x, int N8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N8) return;

    uint4 v = *reinterpret_cast<uint4*>(x + i * 8);
    __nv_bfloat16* e = reinterpret_cast<__nv_bfloat16*>(&v);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float vf = __bfloat162float(e[j]);
        float pos = fmaxf(0.0f, vf);
        e[j] = __float2bfloat16(pos * pos);
    }
    *reinterpret_cast<uint4*>(x + i * 8) = v;
}

void launch_relu2_fwd_inplace(__nv_bfloat16* x, int N, cudaStream_t s) {
    int N8 = N / 8, BLOCK = 256;
    relu2_fwd_vec8_kernel<<<(N8 + BLOCK - 1) / BLOCK, BLOCK, 0, s>>>(x, N8);
    CUDA_CHECK_LAST();
}

__global__ void relu2_fwd_stash_vec8_kernel(
    const __nv_bfloat16* __restrict__ h1_in,
    __nv_bfloat16*       __restrict__ stash,
    __nv_bfloat16*       __restrict__ h1_out,
    int N8
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N8) return;

    uint4 v = *reinterpret_cast<const uint4*>(h1_in + i * 8);
    // Write pre-activation checkpoint stash
    *reinterpret_cast<uint4*>(stash + i * 8) = v;

    __nv_bfloat16* e = reinterpret_cast<__nv_bfloat16*>(&v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float vf = __bfloat162float(e[j]);
        float pos = fmaxf(0.0f, vf);
        e[j] = __float2bfloat16(pos * pos);
    }
    *reinterpret_cast<uint4*>(h1_out + i * 8) = v;
}

void launch_relu2_fwd_stash(
    const __nv_bfloat16* h1_in,
    __nv_bfloat16*       stash,
    __nv_bfloat16*       h1_out,
    int N, cudaStream_t s
) {
    int N8 = N / 8, BLOCK = 256;
    relu2_fwd_stash_vec8_kernel<<<(N8 + BLOCK - 1) / BLOCK, BLOCK, 0, s>>>(
        h1_in, stash, h1_out, N8);
    CUDA_CHECK_LAST();
}

__global__ void relu2_bwd_vec8_kernel(
    const __nv_bfloat16* __restrict__ x_pre,
    const __nv_bfloat16* __restrict__ grad_out,
    __nv_bfloat16*       __restrict__ grad_x,
    int N8
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N8) return;

    uint4 xp_u = *reinterpret_cast<const uint4*>(x_pre + i * 8);
    uint4 go_u = *reinterpret_cast<const uint4*>(grad_out + i * 8);
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&xp_u);
    const __nv_bfloat16* go = reinterpret_cast<const __nv_bfloat16*>(&go_u);

    uint4 gx_u;
    __nv_bfloat16* gx = reinterpret_cast<__nv_bfloat16*>(&gx_u);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x_val = __bfloat162float(xp[j]);
        float g_val = __bfloat162float(go[j]);
        // d/dx [max(0, x)^2] = 2 * x if x > 0 else 0
        float dact = (x_val > 0.0f) ? (2.0f * x_val * g_val) : 0.0f;
        gx[j] = __float2bfloat16(dact);
    }
    *reinterpret_cast<uint4*>(grad_x + i * 8) = gx_u;
}

void launch_relu2_bwd(
    const __nv_bfloat16* x_pre, const __nv_bfloat16* grad_out,
    __nv_bfloat16* grad_x, int N, cudaStream_t s
) {
    int N8 = N / 8, BLOCK = 256;
    relu2_bwd_vec8_kernel<<<(N8 + BLOCK - 1) / BLOCK, BLOCK, 0, s>>>(
        x_pre, grad_out, grad_x, N8);
    CUDA_CHECK_LAST();
}

// ===========================================================================
// 5. SCATTER-COMBINE + RESIDUAL ADD
//    For each token tok, accumulate K=2 gate-weighted expert outputs:
//      moe_out[tok] = Σ_{k=0}^{K-1} topk_gates[tok,k] × expert_out[tok*K+k]
//                   + x_residual[tok]
//
//    Layout: expert_out [NTK, C] — contiguous dispatch, not per-expert batches
//    Each (tok, k) slice corresponds to one expert's output for that token.
//    Grid: (NT,), Block: (C/8=128,)  — vec8 for memory-bound combine
// ===========================================================================
__global__ void scatter_combine_kernel(
    const __nv_bfloat16* __restrict__ expert_out,  // [NTK, C]
    const __nv_bfloat16* __restrict__ x_res,       // [NT, C]
    const float*         __restrict__ topk_gates,  // [NT, K]
    __nv_bfloat16*       __restrict__ moe_out,     // [NT, C]
    int NT, int K, int C
) {
    int tok  = blockIdx.x;
    int c8   = threadIdx.x;  // column group (handles 8 BF16)
    if (tok >= NT || c8 >= C / 8) return;

    int col = c8 * 8;

    // Load residual
    float acc[8];
    const __nv_bfloat16* xr = x_res + tok * C + col;
    uint4 vx = *reinterpret_cast<const uint4*>(xr);
    const __nv_bfloat16* ex = reinterpret_cast<const __nv_bfloat16*>(&vx);
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = __bfloat162float(ex[j]);

    // Accumulate K=2 gate-weighted expert outputs
    #pragma unroll
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        float gate = topk_gates[tok * K + k];
        int   flat = tok * K + k;
        const __nv_bfloat16* eo = expert_out + flat * C + col;
        uint4 ve = *reinterpret_cast<const uint4*>(eo);
        const __nv_bfloat16* ee = reinterpret_cast<const __nv_bfloat16*>(&ve);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += gate * __bfloat162float(ee[j]);
    }

    // Write output (pack 8 BF16 as uint4)
    uint4 vout;
    __nv_bfloat16* eo = reinterpret_cast<__nv_bfloat16*>(&vout);
    #pragma unroll
    for (int j = 0; j < 8; ++j) eo[j] = __float2bfloat16(acc[j]);
    *reinterpret_cast<uint4*>(moe_out + tok * C + col) = vout;
}

void launch_scatter_combine(
    const __nv_bfloat16* expert_out, const __nv_bfloat16* x_residual,
    const int* topk_idx, const float* topk_gates,
    __nv_bfloat16* moe_out,
    int NT, int K, int C, cudaStream_t s
) {
    (void)topk_idx;  // indices used by cuBLASLt expert GEMMs, not needed here
    scatter_combine_kernel<<<NT, C / 8, 0, s>>>(
        expert_out, x_residual, topk_gates, moe_out, NT, K, C);
    CUDA_CHECK_LAST();
}

// ===========================================================================
// 6. LOAD BALANCE LOSS
//    L_bal = α_bal × E × Σ_i f_i × P_i
//    f_i  = normalized fraction of top-2 assignments sent to expert i
//    P_i  = mean gating probability for expert i
//    Single block, 32 threads (one warp), E=4 — tiny kernel
// ===========================================================================
__global__ void load_balance_kernel(
    const float* __restrict__ probs,    // [NT, E]
    const int*   __restrict__ topk_idx, // [NT, K]
    float*       __restrict__ l_balance,
    float alpha_bal, int NT, int E, bool accumulate
) {
    constexpr int MAX_E = 16;
    if (E > MAX_E) return;
    __shared__ float sf[MAX_E], sp[MAX_E];
    float lf[MAX_E] = {};
    float lp[MAX_E] = {};
    const float inv_nt = 1.0f / (float)NT;
    const float half_inv_nt = 0.5f * inv_nt;

    for (int tok = threadIdx.x; tok < NT; tok += blockDim.x) {
        int i0 = topk_idx[tok * 2];
        int i1 = topk_idx[tok * 2 + 1];
        lf[i0] += half_inv_nt;
        lf[i1] += half_inv_nt;
        int base = tok * E;
        for (int e = 0; e < E; ++e) lp[e] += probs[base + e] * inv_nt;
    }

    if (threadIdx.x < E) { sf[threadIdx.x] = 0.0f; sp[threadIdx.x] = 0.0f; }
    __syncthreads();

    for (int e = 0; e < E; ++e) {
        float vf = warp_sum(lf[e]);
        float vp = warp_sum(lp[e]);
        if ((threadIdx.x & 31) == 0) {
            atomicAdd(&sf[e], vf);
            atomicAdd(&sp[e], vp);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float loss = 0.0f;
        for (int e = 0; e < E; ++e) loss += sf[e] * sp[e];
        float value = alpha_bal * (float)E * loss;
        if (accumulate) atomicAdd(l_balance, value);
        else *l_balance = value;
    }
}

void launch_load_balance_loss(
    const float* probs, const int* topk_idx,
    float* l_balance,
    float alpha_bal, int NT, int E, cudaStream_t s
) {
    load_balance_kernel<<<1, 256, 0, s>>>(probs, topk_idx, l_balance, alpha_bal, NT, E, false);
    CUDA_CHECK_LAST();
}

void launch_accumulate_load_balance_loss(
    const float* probs, const int* topk_idx, float* l_balance,
    float alpha_bal, int NT, int E, cudaStream_t s
) {
    load_balance_kernel<<<1, 256, 0, s>>>(probs, topk_idx, l_balance, alpha_bal, NT, E, true);
    CUDA_CHECK_LAST();
}

__global__ void load_balance_grad_kernel(
    const float* __restrict__ probs, const int* __restrict__ topk_idx,
    __nv_bfloat16* __restrict__ dlogits, float alpha_bal, int NT, int E
) {
    constexpr int MAX_E = 16;
    if (E > MAX_E) return;
    __shared__ float fractions[MAX_E];
    float lf[MAX_E] = {};
    const float half_inv_nt = 0.5f / (float)NT;
    if (threadIdx.x < E) fractions[threadIdx.x] = 0.0f;
    __syncthreads();
    for (int tok = threadIdx.x; tok < NT; tok += blockDim.x) {
        lf[topk_idx[tok * 2]] += half_inv_nt;
        lf[topk_idx[tok * 2 + 1]] += half_inv_nt;
    }
    for (int e = 0; e < E; ++e) {
        float vf = warp_sum(lf[e]);
        if ((threadIdx.x & 31) == 0) atomicAdd(&fractions[e], vf);
    }
    __syncthreads();
    const float scale = alpha_bal * (float)E / (float)NT;
    for (int tok = threadIdx.x; tok < NT; tok += blockDim.x) {
        int base = tok * E;
        float dot = 0.0f;
        for (int e = 0; e < E; ++e) dot += fractions[e] * probs[base + e];
        for (int e = 0; e < E; ++e) {
            float p = probs[base + e];
            float g = scale * p * (fractions[e] - dot);
            dlogits[base + e] = __float2bfloat16(__bfloat162float(dlogits[base + e]) + g);
        }
    }
}

void launch_load_balance_grad(
    const float* probs, const int* topk_idx, __nv_bfloat16* dlogits,
    float alpha_bal, int NT, int E, cudaStream_t s
) {
    load_balance_grad_kernel<<<1, 256, 0, s>>>(probs, topk_idx, dlogits, alpha_bal, NT, E);
    CUDA_CHECK_LAST();
}
