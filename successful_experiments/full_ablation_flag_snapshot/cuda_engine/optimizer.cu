// =============================================================================
// optimizer.cu — LR Scheduler (Cosine/WSD), Clipping & FP32 Fused AdamW
// =============================================================================
// Pipeline role: device-side bias correction, global grad clipping, cosine/WSD
// LR schedule, and the FP32 vec8 reference AdamW kernel (S2 uses vram_formats).
// =============================================================================
// vec4 = float4 for FP32 m/v/p (4 elements per transaction).
// BF16 grad/weight use bfloat162 pairs (2 BF16 per instruction).
// This is the runnable baseline. Optimize to vec8 after it trains correctly.
// =============================================================================
#include "optimizer.h"
#include "cuda_engine.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

// ---------------------------------------------------------------------------
// Core AdamW kernel — vec4, one thread handles 4 elements
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Device-side AdamW with all scalars passed via uniform device memory
// bc1, bc2, clip_coef are device pointers to single float scalars.
// This makes the kernel graph-capturable (no CPU readback needed).
// ---------------------------------------------------------------------------
template <bool ComputeAbsMean>
__global__ void adamw_vec8_kernel(
    float*         __restrict__ p_fp32,
    __nv_bfloat16* __restrict__ p_bf16,
    float*         __restrict__ m,
    float*         __restrict__ v,
    const __nv_bfloat16* __restrict__ grad,
    float beta1, float beta2,
    float eps, float wd,
    const float* __restrict__ d_bc1,
    const float* __restrict__ d_bc2,
    const float* __restrict__ d_clip_coef,
    const float* __restrict__ d_lr,
    int N,
    float*       __restrict__ abs_mean_out
) {
    __shared__ float sh[8];
    float bc1       = *d_bc1;
    float bc2       = *d_bc2;
    float clip_coef = *d_clip_coef;
    float lr        = *d_lr;

    if (!isfinite(clip_coef)) return;

    const float eps_sq = eps * eps;
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    float local_abs = 0.0f;

    int i8 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = i8 * 8;
    if (base + 7 < N) {
        float4 mp0 = *reinterpret_cast<const float4*>(m      + base);
        float4 mp1 = *reinterpret_cast<const float4*>(m      + base + 4);
        float4 vp0 = *reinterpret_cast<const float4*>(v      + base);
        float4 vp1 = *reinterpret_cast<const float4*>(v      + base + 4);
        float4 pp0 = *reinterpret_cast<const float4*>(p_fp32 + base);
        float4 pp1 = *reinterpret_cast<const float4*>(p_fp32 + base + 4);
        uint4  gu  = *reinterpret_cast<const uint4*>(grad    + base);

        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gu);
        float2 gf[4] = {
            __bfloat1622float2(gb[0]), __bfloat1622float2(gb[1]),
            __bfloat1622float2(gb[2]), __bfloat1622float2(gb[3])
        };
        float* mf0 = reinterpret_cast<float*>(&mp0);
        float* mf1 = reinterpret_cast<float*>(&mp1);
        float* vf0 = reinterpret_cast<float*>(&vp0);
        float* vf1 = reinterpret_cast<float*>(&vp1);
        float* pf0 = reinterpret_cast<float*>(&pp0);
        float* pf1 = reinterpret_cast<float*>(&pp1);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = ((j & 1) ? gf[j >> 1].y : gf[j >> 1].x) * clip_coef;
            mf0[j] = beta1 * mf0[j] + one_m_b1 * g;
            vf0[j] = beta2 * vf0[j] + one_m_b2 * g * g;
            pf0[j] -= lr * ((mf0[j] * bc1) * rsqrtf(vf0[j] * bc2 + eps_sq) + wd * pf0[j]);
            if constexpr (ComputeAbsMean) local_abs += fabsf(pf0[j]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = ((j & 1) ? gf[2 + (j >> 1)].y : gf[2 + (j >> 1)].x) * clip_coef;
            mf1[j] = beta1 * mf1[j] + one_m_b1 * g;
            vf1[j] = beta2 * vf1[j] + one_m_b2 * g * g;
            pf1[j] -= lr * ((mf1[j] * bc1) * rsqrtf(vf1[j] * bc2 + eps_sq) + wd * pf1[j]);
            if constexpr (ComputeAbsMean) local_abs += fabsf(pf1[j]);
        }

        *reinterpret_cast<float4*>(m      + base)     = mp0;
        *reinterpret_cast<float4*>(m      + base + 4) = mp1;
        *reinterpret_cast<float4*>(v      + base)     = vp0;
        *reinterpret_cast<float4*>(v      + base + 4) = vp1;
        *reinterpret_cast<float4*>(p_fp32 + base)     = pp0;
        *reinterpret_cast<float4*>(p_fp32 + base + 4) = pp1;

        uint4 pu;
        __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&pu);
        pb[0] = __float22bfloat162_rn(make_float2(pf0[0], pf0[1]));
        pb[1] = __float22bfloat162_rn(make_float2(pf0[2], pf0[3]));
        pb[2] = __float22bfloat162_rn(make_float2(pf1[0], pf1[1]));
        pb[3] = __float22bfloat162_rn(make_float2(pf1[2], pf1[3]));
        *reinterpret_cast<uint4*>(p_bf16 + base) = pu;
    } else if (base < N) {
        for (int idx = base; idx < N; ++idx) {
            float g = __bfloat162float(grad[idx]) * clip_coef;
            float mj = beta1 * m[idx] + one_m_b1 * g;
            float vj = beta2 * v[idx] + one_m_b2 * g * g;
            float pj = p_fp32[idx];
            pj -= lr * ((mj * bc1) * rsqrtf(vj * bc2 + eps_sq) + wd * pj);
            m[idx] = mj;
            v[idx] = vj;
            p_fp32[idx] = pj;
            p_bf16[idx] = __float2bfloat16(pj);
            if constexpr (ComputeAbsMean) local_abs += fabsf(pj);
        }
    }

    if constexpr (ComputeAbsMean) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_abs += __shfl_down_sync(0xffffffff, local_abs, off);
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        if (lane == 0) sh[warp] = local_abs;
        __syncthreads();
        if (warp == 0) {
            float bsum = (lane < (int)(blockDim.x >> 5)) ? sh[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) bsum += __shfl_down_sync(0xffffffff, bsum, off);
            if (lane == 0 && bsum != 0.0f) atomicAdd(abs_mean_out, bsum / (float)N);
        }
    }
}

// ---------------------------------------------------------------------------
// Small single-thread kernel: computes bc1, bc2 from step_count on device.
// Avoids any CPU-GPU sync during graph capture.
// ---------------------------------------------------------------------------
__global__ void prepare_optimizer_step_kernel(
    int* d_step_count,
    float* d_bc1, float* d_bc2,
    float* d_clip_coef,
    float* d_lr,
    const float* d_grad_norm_sq,
    float beta1, float beta2, float grad_clip, float base_lr,
    int warmup_steps, int decay_steps, float min_lr_ratio, int lr_step_offset,
    int sched_mode
) {
    if (threadIdx.x != 0) return;
    int t = atomicAdd(d_step_count, 1) + 1;  // pre-increment (t = new step)
    float b1t = 1.0f;
    float b2t = 1.0f;
    // Use fast iterative approach: beta^t computed on device
    // For small t this is fine; use __powf for large t
    *d_bc1 = 1.0f / (1.0f - __powf(beta1, (float)t));
    *d_bc2 = 1.0f / (1.0f - __powf(beta2, (float)t));
    (void)b1t; (void)b2t;

    // Compute clip coef: min(grad_clip / (sqrt(grad_norm_sq) + 1e-6), 1.0)
    float norm_sq = *d_grad_norm_sq;
    if (!isfinite(norm_sq) || norm_sq < 0.0f) {
        *d_clip_coef = __int_as_float(0x7fffffff);
    } else {
        float gnorm = sqrtf(norm_sq);
        *d_clip_coef = fminf(grad_clip / (gnorm + 1e-6f), 1.0f);
    }

    int schedule_t = t - lr_step_offset;
    if (schedule_t < 1) schedule_t = 1;
    float scale;
    if (warmup_steps > 0 && schedule_t <= warmup_steps) {
        scale = (float)schedule_t / (float)warmup_steps;
    } else if (sched_mode == 1) {
        // WSD: Warmup -> flat peak up to 80% of decay_steps -> 20% cosine cooldown
        int stable_end = (int)lrintf(0.80f * (float)decay_steps);
        if (stable_end < warmup_steps) stable_end = warmup_steps;
        if (schedule_t <= stable_end) {
            scale = 1.0f;
        } else if (decay_steps > stable_end && schedule_t < decay_steps) {
            float p = ((float)schedule_t - (float)stable_end) /
                      (float)(decay_steps - stable_end);
            p = fminf(fmaxf(p, 0.0f), 1.0f);
            scale = min_lr_ratio + 0.5f * (1.0f - min_lr_ratio) *
                    (1.0f + cosf(3.14159265358979323846f * p));
        } else {
            scale = min_lr_ratio;
        }
    } else if (decay_steps > warmup_steps && schedule_t < decay_steps) {
        float p = ((float)schedule_t - (float)warmup_steps) /
                  (float)(decay_steps - warmup_steps);
        p = fminf(fmaxf(p, 0.0f), 1.0f);
        scale = min_lr_ratio + 0.5f * (1.0f - min_lr_ratio) *
                (1.0f + cosf(3.14159265358979323846f * p));
    } else {
        scale = min_lr_ratio;
    }
    *d_lr = base_lr * fmaxf(scale, 0.0f);
}

void launch_prepare_optimizer_step(
    int* d_step_count,
    float* d_bc1, float* d_bc2,
    float* d_clip_coef, float* d_lr,
    const float* d_grad_norm_sq,
    float beta1, float beta2, float grad_clip, float base_lr,
    int warmup_steps, int decay_steps, float min_lr_ratio, int lr_step_offset,
    cudaStream_t s,
    int sched_mode
) {
    prepare_optimizer_step_kernel<<<1, 32, 0, s>>>(
        d_step_count, d_bc1, d_bc2, d_clip_coef, d_lr,
        d_grad_norm_sq, beta1, beta2, grad_clip, base_lr,
        warmup_steps, decay_steps, min_lr_ratio, lr_step_offset, sched_mode);
    CUDA_CHECK_LAST();
}

void launch_adamw_fused(
    float* p_fp32, __nv_bfloat16* p_bf16,
    float* m, float* v,
    const __nv_bfloat16* grad,
    float /*lr*/, float beta1, float beta2,
    float eps, float wd,
    const float* d_bc1, const float* d_bc2,
    const float* d_clip_coef, const float* d_lr,
    int N, cudaStream_t s, float* abs_mean_out
) {
    int N8    = (N + 7) / 8;
    int BLOCK = 256;
    int GRID  = (N8 + BLOCK - 1) / BLOCK;
    if (abs_mean_out) {
        adamw_vec8_kernel<true><<<GRID, BLOCK, 0, s>>>(
            p_fp32, p_bf16, m, v, grad,
            beta1, beta2, eps, wd,
            d_bc1, d_bc2, d_clip_coef, d_lr, N, abs_mean_out);
    } else {
        adamw_vec8_kernel<false><<<GRID, BLOCK, 0, s>>>(
            p_fp32, p_bf16, m, v, grad,
            beta1, beta2, eps, wd,
            d_bc1, d_bc2, d_clip_coef, d_lr, N, nullptr);
    }
    CUDA_CHECK_LAST();
}

__global__ void adamw_fp32_small_kernel(
    float* __restrict__ p_fp32, __nv_bfloat16* __restrict__ p_bf16,
    float* __restrict__ m, float* __restrict__ v,
    const float* __restrict__ grad_fp32,
    float beta1, float beta2, float eps_sq, float wd,
    const float* __restrict__ d_bc1, const float* __restrict__ d_bc2,
    const float* __restrict__ d_clip_coef, const float* __restrict__ d_lr,
    int N
) {
    float bc1 = *d_bc1, bc2 = *d_bc2, clip_coef = *d_clip_coef, lr = *d_lr;
    if (!isfinite(clip_coef)) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = grad_fp32[i] * clip_coef;
    if (!isfinite(g)) return;
    float mj = beta1 * m[i] + (1.0f - beta1) * g;
    float vj = beta2 * v[i] + (1.0f - beta2) * g * g;
    float pj = p_fp32[i];
    pj -= lr * ((mj * bc1) * rsqrtf(vj * bc2 + eps_sq) + wd * pj);
    m[i] = mj;
    v[i] = vj;
    p_fp32[i] = pj;
    if (p_bf16) p_bf16[i] = __float2bfloat16(pj);
}

void launch_adamw_fp32_small(
    float* p_fp32, __nv_bfloat16* p_bf16, float* m, float* v,
    const float* grad_fp32, float beta1, float beta2, float eps, float wd,
    const float* d_bc1, const float* d_bc2, const float* d_clip_coef, const float* d_lr,
    int N, cudaStream_t s
) {
    int blk = (N <= 32) ? 32 : 256;
    int grd = (N + blk - 1) / blk;
    adamw_fp32_small_kernel<<<grd, blk, 0, s>>>(
        p_fp32, p_bf16, m, v, grad_fp32, beta1, beta2, eps * eps, wd,
        d_bc1, d_bc2, d_clip_coef, d_lr, N);
    CUDA_CHECK_LAST();
}

__global__ void grad_norm_sq_f32_kernel(const float* __restrict__ g, float* __restrict__ out, int N) {
    float local = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float x = g[i];
        local += x * x;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xffffffff, local, off);
    if ((threadIdx.x & 31) == 0 && local != 0.0f) atomicAdd(out, local);
}

void launch_grad_norm_sq_f32(const float* g, float* out, int N, cudaStream_t s) {
    int blk = (N <= 32) ? 32 : 256;
    int grd = (N + blk - 1) / blk;
    grad_norm_sq_f32_kernel<<<grd, blk, 0, s>>>(g, out, N);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// Grouped AdamW — one 2D kernel for multiple tensors.
// blockIdx.y = tensor index, blockIdx.x = element tile.
// The device descriptor array is copied once per optimizer step.
// ---------------------------------------------------------------------------
__global__ void adamw_grouped_vec4_kernel(
    AdamWDesc* __restrict__ descs, int num_tensors,
    float lr, float beta1, float beta2,
    float eps, float wd, float bc1, float bc2, float clip_coef
) {
    int tid = blockIdx.y;
    if (tid >= num_tensors) return;

    AdamWDesc& d = descs[tid];
    int N4 = d.N / 4;
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= N4) return;
    int base = i4 * 4;

    float4 mp = *reinterpret_cast<const float4*>(d.m      + base);
    float4 vp = *reinterpret_cast<const float4*>(d.v      + base);
    float4 pp = *reinterpret_cast<const float4*>(d.p_fp32 + base);

    __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(d.grad + base);
    __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(d.grad + base + 2);
    float2 gf01 = __bfloat1622float2(g01);
    float2 gf23 = __bfloat1622float2(g23);
    float g[4] = {
        gf01.x * clip_coef, gf01.y * clip_coef,
        gf23.x * clip_coef, gf23.y * clip_coef
    };

    float* mf = reinterpret_cast<float*>(&mp);
    float* vf = reinterpret_cast<float*>(&vp);
    float* pf = reinterpret_cast<float*>(&pp);

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        mf[j] = beta1 * mf[j] + (1.0f - beta1) * g[j];
        vf[j] = beta2 * vf[j] + (1.0f - beta2) * g[j] * g[j];
        float m_hat = mf[j] * bc1;
        float v_hat = vf[j] * bc2;
        pf[j] -= lr * (m_hat * rsqrtf(v_hat + eps * eps) + wd * pf[j]);
    }

    *reinterpret_cast<float4*>(d.m      + base) = mp;
    *reinterpret_cast<float4*>(d.v      + base) = vp;
    *reinterpret_cast<float4*>(d.p_fp32 + base) = pp;

    *reinterpret_cast<__nv_bfloat162*>(d.p_bf16 + base)     =
        __float22bfloat162_rn(make_float2(pf[0], pf[1]));
    *reinterpret_cast<__nv_bfloat162*>(d.p_bf16 + base + 2) =
        __float22bfloat162_rn(make_float2(pf[2], pf[3]));
}

void launch_adamw_group(
    const AdamWDesc* descs, int num_tensors,
    float lr, float beta1, float beta2,
    float eps, float wd, float bc1, float bc2, float clip_coef,
    cudaStream_t s
) {
    if (num_tensors == 0) return;

    // Find largest tensor to size X grid
    int max_N4 = 0;
    for (int i = 0; i < num_tensors; ++i)
        max_N4 = max(max_N4, descs[i].N / 4);

    // Upload descriptor array to device scratch
    AdamWDesc* d_descs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_descs, num_tensors * sizeof(AdamWDesc)));
    CUDA_CHECK(cudaMemcpyAsync(d_descs, descs,
        num_tensors * sizeof(AdamWDesc), cudaMemcpyHostToDevice, s));

    int BLOCK = 256;
    dim3 grid((max_N4 + BLOCK - 1) / BLOCK, num_tensors);
    adamw_grouped_vec4_kernel<<<grid, BLOCK, 0, s>>>(
        d_descs, num_tensors, lr, beta1, beta2, eps, wd, bc1, bc2, clip_coef);
    CUDA_CHECK_LAST();

    // NOTE: d_descs is freed asynchronously after kernel completion.
    // For graph capture: this function is not used in the graph path.
    // CUDA will free the memory when the stream reaches this point.
    // For now, we keep a small leak-free approach: just don't free during capture.
    // (launch_adamw_group is not called from capture_graph)
    cudaFree(d_descs);  // safe: no sync needed, cudaFree is not async
}
