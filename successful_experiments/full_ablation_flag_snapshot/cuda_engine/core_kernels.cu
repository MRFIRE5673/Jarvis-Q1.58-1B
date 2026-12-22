// =============================================================================
// core_kernels.cu - Core Fwd/Bwd Layer Kernels (RMSNorm, Attn, Loss, MoE, Emb)
// =============================================================================
// Pipeline role: primary training kernels for token embedding fwd/bwd, RMSNorm,
// chunked per-head-decay linear attention fwd/bwd (RoPE+ELU+1), dense MoE combine,
// router bwd (E<=16), and 2-pass online cross-entropy loss + dLogits.
// =============================================================================
#include "cuda_engine.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>

__device__ __forceinline__ float bf2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16  f2bf(float v) { return __float2bfloat16(v); }
__device__ __forceinline__ float elu1c(float x)   { return x >= 0.f ? x + 1.f : expf(x); }
__device__ __forceinline__ float d_elu1c(float x) { return x >= 0.f ? 1.f : expf(x); }

// Block-wide sum; every thread gets the result. sh must hold 32 floats.
__device__ __forceinline__ float blk_sum(float v, float* sh) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    if (w == 0) {
        float r = (l < (int)(blockDim.x >> 5)) ? sh[l] : 0.f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) r += __shfl_down_sync(0xffffffff, r, o);
        if (l == 0) sh[31] = r;
    }
    __syncthreads();
    return sh[31];
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------
__global__ void rmsnorm_fwd_u4_k(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                 bf16* __restrict__ y, bf16* __restrict__ stash,
                                 int C, float eps) {
    __shared__ float sh[32];
    const size_t row = (size_t)blockIdx.x * C;
    const int col = threadIdx.x * 8;
    const uint4 vx = *reinterpret_cast<const uint4*>(x + row + col);
    if (stash) *reinterpret_cast<uint4*>(stash + row + col) = vx;
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&vx);
    float2 xf[4];
    float ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        xf[j] = __bfloat1622float2(xb[j]);
        ss += xf[j].x * xf[j].x + xf[j].y * xf[j].y;
    }
    ss = blk_sum(ss, sh);
    const float r = rsqrtf(ss / (float)C + eps);
    const uint4 vw = *reinterpret_cast<const uint4*>(w + col);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&vw);
    uint4 vy;
    __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&vy);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        yb[j] = __float22bfloat162_rn(make_float2(xf[j].x * r * wf.x, xf[j].y * r * wf.y));
    }
    *reinterpret_cast<uint4*>(y + row + col) = vy;
}

__global__ void rmsnorm_fwd_k(const bf16* x, const bf16* w, bf16* y, bf16* stash, int C, float eps) {
    __shared__ float sh[32];
    size_t row = (size_t)blockIdx.x * C;
    float ss = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) { float v = bf2f(x[row + i]); ss += v * v; }
    ss = blk_sum(ss, sh);
    float r = rsqrtf(ss / (float)C + eps);
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        y[row + i] = f2bf(bf2f(x[row + i]) * r * bf2f(w[i]));
        if (stash) stash[row + i] = x[row + i];
    }
}
void launch_rmsnorm_fwd(const bf16* x, const bf16* w, bf16* y, bf16* stash, int NT, int C, cudaStream_t s) {
    if (C >= 256 && C <= 2048 && (C & 7) == 0 && (C & 255) == 0 &&
        ((((size_t)x | (size_t)w | (size_t)y | (size_t)stash) & 15) == 0)) {
        rmsnorm_fwd_u4_k<<<NT, C / 8, 0, s>>>(x, w, y, stash, C, 1e-6f);
    } else {
        rmsnorm_fwd_k<<<NT, 256, 0, s>>>(x, w, y, stash, C, 1e-6f);
    }
    CUDA_CHECK_LAST();
}

// Fused residual add + RMSNorm: x2 = a + b, y = RMSNorm(x2) * w in one uint4 pass.
__global__ void add_residual_rmsnorm_fwd_u4_k(
    const bf16* __restrict__ a, const bf16* __restrict__ b,
    const bf16* __restrict__ w, bf16* __restrict__ x2,
    bf16* __restrict__ y, int C, float eps
) {
    __shared__ float sh[32];
    const size_t row = (size_t)blockIdx.x * C;
    const int col = threadIdx.x * 8;
    const uint4 va = *reinterpret_cast<const uint4*>(a + row + col);
    const uint4 vb = *reinterpret_cast<const uint4*>(b + row + col);
    const __nv_bfloat162* ab = reinterpret_cast<const __nv_bfloat162*>(&va);
    const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&vb);
    float2 xf[4];
    uint4 vx2;
    __nv_bfloat162* x2b = reinterpret_cast<__nv_bfloat162*>(&vx2);
    float ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fa = __bfloat1622float2(ab[j]);
        float2 fb = __bfloat1622float2(bb[j]);
        xf[j] = make_float2(fa.x + fb.x, fa.y + fb.y);
        x2b[j] = __float22bfloat162_rn(xf[j]);
        ss += xf[j].x * xf[j].x + xf[j].y * xf[j].y;
    }
    *reinterpret_cast<uint4*>(x2 + row + col) = vx2;
    ss = blk_sum(ss, sh);
    const float r = rsqrtf(ss / (float)C + eps);
    const uint4 vw = *reinterpret_cast<const uint4*>(w + col);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&vw);
    uint4 vy;
    __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&vy);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __bfloat1622float2(wb[j]);
        yb[j] = __float22bfloat162_rn(make_float2(xf[j].x * r * wf.x, xf[j].y * r * wf.y));
    }
    *reinterpret_cast<uint4*>(y + row + col) = vy;
}

void launch_add_residual_rmsnorm_fwd(const bf16* a, const bf16* b, const bf16* w,
                                     bf16* x2, bf16* y, int NT, int C, cudaStream_t s) {
    if (C >= 256 && C <= 2048 && (C & 255) == 0 &&
        ((((size_t)a | (size_t)b | (size_t)w | (size_t)x2 | (size_t)y) & 15) == 0)) {
        add_residual_rmsnorm_fwd_u4_k<<<NT, C / 8, 0, s>>>(a, b, w, x2, y, C, 1e-6f);
        CUDA_CHECK_LAST();
        return;
    }
    rmsnorm_fwd_k<<<NT, 256, 0, s>>>(x2, w, y, nullptr, C, 1e-6f);
    CUDA_CHECK_LAST();
}

// dx = r*w*dy - r^3/C * x * sum(w*dy*x) + dres      (dx may alias dres)
__global__ void rmsnorm_bwd_u4_k(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                 const bf16* __restrict__ dy, const bf16* __restrict__ dres,
                                 bf16* __restrict__ dx, float* __restrict__ dw_acc,
                                 int NT, int C, float eps) {
    __shared__ float sh[32];
    const int col = threadIdx.x * 8;
    const uint4 vw = *reinterpret_cast<const uint4*>(w + col);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&vw);
    float2 wf[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wb[j]);
    float dw0=0.f, dw1=0.f, dw2=0.f, dw3=0.f, dw4=0.f, dw5=0.f, dw6=0.f, dw7=0.f;

    for (int r_idx = blockIdx.x; r_idx < NT; r_idx += gridDim.x) {
        const size_t row = (size_t)r_idx * C;
        const uint4 vx  = *reinterpret_cast<const uint4*>(x + row + col);
        const uint4 vdy = *reinterpret_cast<const uint4*>(dy + row + col);
        const __nv_bfloat162* xb  = reinterpret_cast<const __nv_bfloat162*>(&vx);
        const __nv_bfloat162* dyb = reinterpret_cast<const __nv_bfloat162*>(&vdy);
        float2 xf[4], dyf[4];
        float ss = 0.f, sd = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xf[j]  = __bfloat1622float2(xb[j]);
            dyf[j] = __bfloat1622float2(dyb[j]);
            ss += xf[j].x * xf[j].x + xf[j].y * xf[j].y;
            sd += wf[j].x * dyf[j].x * xf[j].x + wf[j].y * dyf[j].y * xf[j].y;
        }
        ss = blk_sum(ss, sh);
        sd = blk_sum(sd, sh);
        const float r = rsqrtf(ss / (float)C + eps);
        const float coef = r * r * r / (float)C * sd;
        uint4 vres = make_uint4(0, 0, 0, 0);
        if (dres) vres = *reinterpret_cast<const uint4*>(dres + row + col);
        const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&vres);
        uint4 vdx;
        __nv_bfloat162* dxb = reinterpret_cast<__nv_bfloat162*>(&vdx);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g0 = r * wf[j].x * dyf[j].x - coef * xf[j].x;
            float g1 = r * wf[j].y * dyf[j].y - coef * xf[j].y;
            if (dres) {
                float2 rf = __bfloat1622float2(rb[j]);
                g0 += rf.x;
                g1 += rf.y;
            }
            dxb[j] = __float22bfloat162_rn(make_float2(g0, g1));
        }
        *reinterpret_cast<uint4*>(dx + row + col) = vdx;
        if (dw_acc) {
            dw0 += dyf[0].x * xf[0].x * r; dw1 += dyf[0].y * xf[0].y * r;
            dw2 += dyf[1].x * xf[1].x * r; dw3 += dyf[1].y * xf[1].y * r;
            dw4 += dyf[2].x * xf[2].x * r; dw5 += dyf[2].y * xf[2].y * r;
            dw6 += dyf[3].x * xf[3].x * r; dw7 += dyf[3].y * xf[3].y * r;
        }
    }
    if (dw_acc) {
        atomicAdd(&dw_acc[col + 0], dw0); atomicAdd(&dw_acc[col + 1], dw1);
        atomicAdd(&dw_acc[col + 2], dw2); atomicAdd(&dw_acc[col + 3], dw3);
        atomicAdd(&dw_acc[col + 4], dw4); atomicAdd(&dw_acc[col + 5], dw5);
        atomicAdd(&dw_acc[col + 6], dw6); atomicAdd(&dw_acc[col + 7], dw7);
    }
}

__global__ void rmsnorm_bwd_k(const bf16* x, const bf16* w, const bf16* dy, const bf16* dres,
                              bf16* dx, float* dw_acc, int C, float eps) {
    __shared__ float sh[32];
    size_t row = (size_t)blockIdx.x * C;
    float ss = 0.f, sd = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float xv = bf2f(x[row + i]);
        ss += xv * xv;
        sd += bf2f(w[i]) * bf2f(dy[row + i]) * xv;
    }
    ss = blk_sum(ss, sh);
    sd = blk_sum(sd, sh);
    float r = rsqrtf(ss / (float)C + eps);
    float coef = r * r * r / (float)C * sd;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float xv = bf2f(x[row + i]), dyv = bf2f(dy[row + i]);
        float g = r * bf2f(w[i]) * dyv - coef * xv;
        if (dres) g += bf2f(dres[row + i]);
        dx[row + i] = f2bf(g);
        if (dw_acc) atomicAdd(&dw_acc[i], dyv * xv * r);
    }
}
void launch_rmsnorm_bwd(const bf16* x, const bf16* w, const bf16* dy, const bf16* dres,
                        bf16* dx, float* dw_acc, int NT, int C, cudaStream_t s) {
    if (C >= 256 && C <= 2048 && (C & 7) == 0 && (C & 255) == 0 &&
        ((((size_t)x | (size_t)w | (size_t)dy | (size_t)dres | (size_t)dx) & 15) == 0)) {
        int grd = dw_acc ? ((NT < 192) ? NT : 192) : NT;
        rmsnorm_bwd_u4_k<<<grd, C / 8, 0, s>>>(x, w, dy, dres, dx, dw_acc, NT, C, 1e-6f);
    } else {
        rmsnorm_bwd_k<<<NT, 256, 0, s>>>(x, w, dy, dres, dx, dw_acc, C, 1e-6f);
    }
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// Linear attention, parallel register-scan formulation.
//   Every pass is the same recurrence:  X[u][w] = g*X[u][w] + A[u]*B[w] ;  out[u] = sum_w X[u][w]*C[w]
//   8 'u' rows per 32-thread block; each row is split over 4 threads x 16 'w' values held in registers.
//   No shared memory, no block syncs; time loop is serial but per-step latency is a few FMAs + 2 shuffles.
//   fwd (rows):  A=v  B=kf C=qf  -> o                S_t = g S + v k^T,   o = S q
//   dv  (rows, reverse): A=dO B=qf C=kf -> dv        G_t = g G + dO q^T,  dv = G k
//   dq  (cols):  A=kf B=v  C=dO -> dq_f              u=e, w=d
//   dk  (cols, reverse): A=qf B=dO C=v -> dk_f       u=e, w=d
// ---------------------------------------------------------------------------
__device__ __forceinline__ void unpack16(const bf16* p, float* f) {
    uint4 v0 = reinterpret_cast<const uint4*>(p)[0];
    uint4 v1 = reinterpret_cast<const uint4*>(p)[1];
    const bf16* a = reinterpret_cast<const bf16*>(&v0);
    const bf16* b = reinterpret_cast<const bf16*>(&v1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) { f[j] = bf2f(a[j]); f[8 + j] = bf2f(b[j]); }
}

__global__ void scan16_k(const bf16* A, int sA, const bf16* Bv, int sB, const bf16* Cv, int sC,
                         bf16* out, int sO, const float* log_gamma, int reverse,
                         int T, int H, int D) {
    int per_bh = D / 8;
    int bh = blockIdx.x / per_bh, ub = blockIdx.x % per_bh;
    int b = bh / H, h = bh % H;
    int t32 = threadIdx.x;
    int u = ub * 8 + (t32 >> 2);
    int ws = (t32 & 3) * 16;
    float raw_g = log_gamma[h];
    float g = 1.0f / (1.0f + expf(-raw_g));
    
    // Use registers for X[16] - unrolled loop
    float X0=0, X1=0, X2=0, X3=0, X4=0, X5=0, X6=0, X7=0;
    float X8=0, X9=0, X10=0, X11=0, X12=0, X13=0, X14=0, X15=0;
    
    #pragma unroll 2
    for (int i = 0; i < T; ++i) {
        int t = reverse ? (T - 1 - i) : i;
        size_t tok = (size_t)b * T + t;
        float a = bf2f(A[tok * sA + h * D + u]);
        
        // Load 16 elements using vectorized loads
        float bb0, bb1, bb2, bb3, bb4, bb5, bb6, bb7;
        float bb8, bb9, bb10, bb11, bb12, bb13, bb14, bb15;
        float cc0, cc1, cc2, cc3, cc4, cc5, cc6, cc7;
        float cc8, cc9, cc10, cc11, cc12, cc13, cc14, cc15;
        
        // Use uint4 for coalesced 128-bit loads
        uint4 bv0 = reinterpret_cast<const uint4*>(Bv + tok * sB + h * D + ws)[0];
        uint4 bv1 = reinterpret_cast<const uint4*>(Bv + tok * sB + h * D + ws + 8)[0];
        uint4 cv0 = reinterpret_cast<const uint4*>(Cv + tok * sC + h * D + ws)[0];
        uint4 cv1 = reinterpret_cast<const uint4*>(Cv + tok * sC + h * D + ws + 8)[0];
        
        const bf16* ba = reinterpret_cast<const bf16*>(&bv0);
        const bf16* bb = reinterpret_cast<const bf16*>(&bv1);
        const bf16* ca = reinterpret_cast<const bf16*>(&cv0);
        const bf16* cb = reinterpret_cast<const bf16*>(&cv1);
        
        bb0 = bf2f(ba[0]); bb1 = bf2f(ba[1]); bb2 = bf2f(ba[2]); bb3 = bf2f(ba[3]);
        bb4 = bf2f(ba[4]); bb5 = bf2f(ba[5]); bb6 = bf2f(ba[6]); bb7 = bf2f(ba[7]);
        bb8 = bf2f(bb[0]); bb9 = bf2f(bb[1]); bb10 = bf2f(bb[2]); bb11 = bf2f(bb[3]);
        bb12 = bf2f(bb[4]); bb13 = bf2f(bb[5]); bb14 = bf2f(bb[6]); bb15 = bf2f(bb[7]);
        
        cc0 = bf2f(ca[0]); cc1 = bf2f(ca[1]); cc2 = bf2f(ca[2]); cc3 = bf2f(ca[3]);
        cc4 = bf2f(ca[4]); cc5 = bf2f(ca[5]); cc6 = bf2f(ca[6]); cc7 = bf2f(ca[7]);
        cc8 = bf2f(cb[0]); cc9 = bf2f(cb[1]); cc10 = bf2f(cb[2]); cc11 = bf2f(cb[3]);
        cc12 = bf2f(cb[4]); cc13 = bf2f(cb[5]); cc14 = bf2f(cb[6]); cc15 = bf2f(cb[7]);
        
        // Recurrence with manual unrolling for ILP
        X0 = g * X0 + a * bb0;  X1 = g * X1 + a * bb1;
        X2 = g * X2 + a * bb2;  X3 = g * X3 + a * bb3;
        X4 = g * X4 + a * bb4;  X5 = g * X5 + a * bb5;
        X6 = g * X6 + a * bb6;  X7 = g * X7 + a * bb7;
        X8 = g * X8 + a * bb8;  X9 = g * X9 + a * bb9;
        X10 = g * X10 + a * bb10; X11 = g * X11 + a * bb11;
        X12 = g * X12 + a * bb12; X13 = g * X13 + a * bb13;
        X14 = g * X14 + a * bb14; X15 = g * X15 + a * bb15;
        
        float acc = X0*cc0 + X1*cc1 + X2*cc2 + X3*cc3 +
                    X4*cc4 + X5*cc5 + X6*cc6 + X7*cc7 +
                    X8*cc8 + X9*cc9 + X10*cc10 + X11*cc11 +
                    X12*cc12 + X13*cc13 + X14*cc14 + X15*cc15;
        
        acc += __shfl_xor_sync(0xffffffff, acc, 1);
        acc += __shfl_xor_sync(0xffffffff, acc, 2);
        if ((t32 & 3) == 0) out[tok * sO + h * D + u] = f2bf(acc);
    }
}
// Shared-memory D=64 linear scan: loads A, Bv, Cv once per 32-token chunk across all 8 u-groups,
// removing 8x redundant global reads of Bv/Cv while preserving exact per-step FP32 equivalence.
__global__ void scan16_smem32_k(const bf16* __restrict__ A, int sA,
                                const bf16* __restrict__ Bv, int sB,
                                const bf16* __restrict__ Cv, int sC,
                                bf16* __restrict__ out, int sO,
                                const float* __restrict__ log_gamma, int reverse,
                                int T, int H) {
    __shared__ __align__(16) bf16 sm_A[32 * 72];
    __shared__ __align__(16) bf16 sm_B[32 * 72];
    __shared__ __align__(16) bf16 sm_C[32 * 72];
    __shared__ __align__(16) bf16 sm_O[32 * 72];

    const int bh = blockIdx.x;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x;
    const int w = tid >> 5;
    const int t32 = tid & 31;
    const int u = w * 8 + (t32 >> 2);
    const int ws = (t32 & 3) * 16;
    const float g = 1.0f / (1.0f + expf(-log_gamma[h]));

    const int lt = tid >> 3;
    const int ld8 = (tid & 7) << 3;

    float X0=0, X1=0, X2=0, X3=0, X4=0, X5=0, X6=0, X7=0;
    float X8=0, X9=0, X10=0, X11=0, X12=0, X13=0, X14=0, X15=0;

    for (int c0 = 0; c0 < T; c0 += 32) {
        const int clen = (T - c0 < 32) ? (T - c0) : 32;
        if (lt < clen) {
            const int i = c0 + lt;
            const int t = reverse ? (T - 1 - i) : i;
            const size_t tok = (size_t)b * T + t;
            *reinterpret_cast<uint4*>(sm_A + lt * 72 + ld8) =
                *reinterpret_cast<const uint4*>(A + tok * sA + h * 64 + ld8);
            *reinterpret_cast<uint4*>(sm_B + lt * 72 + ld8) =
                *reinterpret_cast<const uint4*>(Bv + tok * sB + h * 64 + ld8);
            *reinterpret_cast<uint4*>(sm_C + lt * 72 + ld8) =
                *reinterpret_cast<const uint4*>(Cv + tok * sC + h * 64 + ld8);
        }
        __syncthreads();

        #pragma unroll 4
        for (int k = 0; k < clen; ++k) {
            const float a = bf2f(sm_A[k * 72 + u]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(sm_B + k * 72 + ws);
            const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(sm_C + k * 72 + ws);
            const float2 bf0 = __bfloat1622float2(b2[0]), bf1 = __bfloat1622float2(b2[1]);
            const float2 bf2 = __bfloat1622float2(b2[2]), bf3 = __bfloat1622float2(b2[3]);
            const float2 bf4 = __bfloat1622float2(b2[4]), bf5 = __bfloat1622float2(b2[5]);
            const float2 bf6 = __bfloat1622float2(b2[6]), bf7 = __bfloat1622float2(b2[7]);
            const float2 cf0 = __bfloat1622float2(c2[0]), cf1 = __bfloat1622float2(c2[1]);
            const float2 cf2 = __bfloat1622float2(c2[2]), cf3 = __bfloat1622float2(c2[3]);
            const float2 cf4 = __bfloat1622float2(c2[4]), cf5 = __bfloat1622float2(c2[5]);
            const float2 cf6 = __bfloat1622float2(c2[6]), cf7 = __bfloat1622float2(c2[7]);

            X0  = g * X0  + a * bf0.x; X1  = g * X1  + a * bf0.y;
            X2  = g * X2  + a * bf1.x; X3  = g * X3  + a * bf1.y;
            X4  = g * X4  + a * bf2.x; X5  = g * X5  + a * bf2.y;
            X6  = g * X6  + a * bf3.x; X7  = g * X7  + a * bf3.y;
            X8  = g * X8  + a * bf4.x; X9  = g * X9  + a * bf4.y;
            X10 = g * X10 + a * bf5.x; X11 = g * X11 + a * bf5.y;
            X12 = g * X12 + a * bf6.x; X13 = g * X13 + a * bf6.y;
            X14 = g * X14 + a * bf7.x; X15 = g * X15 + a * bf7.y;

            float acc = X0  * cf0.x + X1  * cf0.y + X2  * cf1.x + X3  * cf1.y +
                        X4  * cf2.x + X5  * cf2.y + X6  * cf3.x + X7  * cf3.y +
                        X8  * cf4.x + X9  * cf4.y + X10 * cf5.x + X11 * cf5.y +
                        X12 * cf6.x + X13 * cf6.y + X14 * cf7.x + X15 * cf7.y;

            acc += __shfl_xor_sync(0xffffffff, acc, 1);
            acc += __shfl_xor_sync(0xffffffff, acc, 2);
            if ((t32 & 3) == 0) sm_O[k * 72 + u] = f2bf(acc);
        }
        __syncthreads();

        if (lt < clen) {
            const int i = c0 + lt;
            const int t = reverse ? (T - 1 - i) : i;
            const size_t tok = (size_t)b * T + t;
            *reinterpret_cast<uint4*>(out + tok * sO + h * 64 + ld8) =
                *reinterpret_cast<const uint4*>(sm_O + lt * 72 + ld8);
        }
        __syncthreads();
    }
}

static void scan16(const bf16* A, int sA, const bf16* Bv, int sB, const bf16* Cv, int sC,
                   bf16* out, int sO, const float* lg, int reverse,
                   int B, int H, int T, int D, cudaStream_t s) {
    if (D == 64 && ((sA | sB | sC | sO) & 7) == 0 &&
        ((((size_t)A | (size_t)Bv | (size_t)Cv | (size_t)out) & 15) == 0)) {
        scan16_smem32_k<<<B * H, 256, 0, s>>>(A, sA, Bv, sB, Cv, sC, out, sO, lg, reverse, T, H);
    } else {
        scan16_k<<<B * H * (D / 8), 32, 0, s>>>(A, sA, Bv, sB, Cv, sC, out, sO, lg, reverse, T, H, D);
    }
    CUDA_CHECK_LAST();
}

// ELU+1 and RoPE feature maps for q,k of every token -> qf (scaled by 1/sqrt(D)), kf  (bf16 [NT,C])
// rope_first=0: RoPE(ELU(x)+1)  [R0 baseline]
// rope_first=1: ELU(RoPE(x))+1  [R2+ fix: avoids +1 DC offset breaking rotational inner products]
__global__ void feat_k(const bf16* qkv, const float* cs, const float* sn, bf16* qf, bf16* kf,
                       int T, int D, int C, float inv, int rope_first) {
    int tok = blockIdx.x, h = blockIdx.y, d = threadIdx.x, t = tok % T;
    const bf16* row = qkv + (size_t)tok * 3 * C + h * D;
    float c = cs[t * D + d], s = sn[t * D + d];
    size_t o = (size_t)tok * C + h * D + d;
    if (rope_first) {
        float rq0 = bf2f(row[d]),     rq1 = bf2f(row[d + D / 2]);
        float rk0 = bf2f(row[C + d]), rk1 = bf2f(row[C + d + D / 2]);
        qf[o]         = f2bf(elu1c(rq0 * c - rq1 * s) * inv);
        qf[o + D / 2] = f2bf(elu1c(rq1 * c + rq0 * s) * inv);
        kf[o]         = f2bf(elu1c(rk0 * c - rk1 * s));
        kf[o + D / 2] = f2bf(elu1c(rk1 * c + rk0 * s));
    } else {
        float q0 = elu1c(bf2f(row[d])),     q1 = elu1c(bf2f(row[d + D / 2]));
        float k0 = elu1c(bf2f(row[C + d])), k1 = elu1c(bf2f(row[C + d + D / 2]));
        qf[o]         = f2bf((q0 * c - q1 * s) * inv);
        qf[o + D / 2] = f2bf((q1 * c + q0 * s) * inv);
        kf[o]         = f2bf(k0 * c - k1 * s);
        kf[o + D / 2] = f2bf(k1 * c + k0 * s);
    }
}

// Coalesced 4-token/CTA uint4 feature map for H=16, D=64 with SMEM-cached RoPE trig.
template <bool ROPE_FIRST>
__global__ void feat64_u4_k(const bf16* __restrict__ qkv, const float* __restrict__ cs, const float* __restrict__ sn,
                            bf16* __restrict__ qf, bf16* __restrict__ kf, int NT, int T, int C, float inv) {
    __shared__ float sm_cs[4 * 32], sm_sn[4 * 32];
    const int tid = threadIdx.x, sub = tid >> 6, tok = blockIdx.x * 4 + sub, tid64 = tid & 63;
    if (tok < NT && tid64 < 8) {
        const int t = tok % T, d4 = tid64 << 2;
        *reinterpret_cast<float4*>(sm_cs + sub * 32 + d4) = *reinterpret_cast<const float4*>(cs + t * 64 + d4);
        *reinterpret_cast<float4*>(sm_sn + sub * 32 + d4) = *reinterpret_cast<const float4*>(sn + t * 64 + d4);
    }
    __syncthreads();
    if (tok >= NT) return;
    const int h = tid64 >> 2, p = (tid64 & 3) << 3;
    const float4 c0 = *reinterpret_cast<const float4*>(sm_cs + sub * 32 + p);
    const float4 c1 = *reinterpret_cast<const float4*>(sm_cs + sub * 32 + p + 4);
    const float4 s0 = *reinterpret_cast<const float4*>(sm_sn + sub * 32 + p);
    const float4 s1 = *reinterpret_cast<const float4*>(sm_sn + sub * 32 + p + 4);
    const float ca[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    const float sa[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const bf16* row = qkv + (size_t)tok * 3 * C + h * 64;
    const uint4 vq0 = *reinterpret_cast<const uint4*>(row + p);
    const uint4 vq1 = *reinterpret_cast<const uint4*>(row + 32 + p);
    const uint4 vk0 = *reinterpret_cast<const uint4*>(row + C + p);
    const uint4 vk1 = *reinterpret_cast<const uint4*>(row + C + 32 + p);
    const __nv_bfloat162* bq0 = reinterpret_cast<const __nv_bfloat162*>(&vq0);
    const __nv_bfloat162* bq1 = reinterpret_cast<const __nv_bfloat162*>(&vq1);
    const __nv_bfloat162* bk0 = reinterpret_cast<const __nv_bfloat162*>(&vk0);
    const __nv_bfloat162* bk1 = reinterpret_cast<const __nv_bfloat162*>(&vk1);
    uint4 oq0, oq1, ok0, ok1;
    __nv_bfloat162* pq0 = reinterpret_cast<__nv_bfloat162*>(&oq0);
    __nv_bfloat162* pq1 = reinterpret_cast<__nv_bfloat162*>(&oq1);
    __nv_bfloat162* pk0 = reinterpret_cast<__nv_bfloat162*>(&ok0);
    __nv_bfloat162* pk1 = reinterpret_cast<__nv_bfloat162*>(&ok1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fq0 = __bfloat1622float2(bq0[j]), fq1 = __bfloat1622float2(bq1[j]);
        float2 fk0 = __bfloat1622float2(bk0[j]), fk1 = __bfloat1622float2(bk1[j]);
        float cx = ca[2*j], cy = ca[2*j+1], sx = sa[2*j], sy = sa[2*j+1];
        if constexpr (ROPE_FIRST) {
            pq0[j] = make_bfloat162(f2bf(elu1c(fq0.x * cx - fq1.x * sx) * inv), f2bf(elu1c(fq0.y * cy - fq1.y * sy) * inv));
            pq1[j] = make_bfloat162(f2bf(elu1c(fq1.x * cx + fq0.x * sx) * inv), f2bf(elu1c(fq1.y * cy + fq0.y * sy) * inv));
            pk0[j] = make_bfloat162(f2bf(elu1c(fk0.x * cx - fk1.x * sx)),       f2bf(elu1c(fk0.y * cy - fk1.y * sy)));
            pk1[j] = make_bfloat162(f2bf(elu1c(fk1.x * cx + fk0.x * sx)),       f2bf(elu1c(fk1.y * cy + fk0.y * sy)));
        } else {
            float eq0x = elu1c(fq0.x), eq0y = elu1c(fq0.y), eq1x = elu1c(fq1.x), eq1y = elu1c(fq1.y);
            float ek0x = elu1c(fk0.x), ek0y = elu1c(fk0.y), ek1x = elu1c(fk1.x), ek1y = elu1c(fk1.y);
            pq0[j] = make_bfloat162(f2bf((eq0x * cx - eq1x * sx) * inv), f2bf((eq0y * cy - eq1y * sy) * inv));
            pq1[j] = make_bfloat162(f2bf((eq1x * cx + eq0x * sx) * inv), f2bf((eq1y * cy + eq0y * sy) * inv));
            pk0[j] = make_bfloat162(f2bf(ek0x * cx - ek1x * sx), f2bf(ek0y * cy - ek1y * sy));
            pk1[j] = make_bfloat162(f2bf(ek1x * cx + ek0x * sx), f2bf(ek1y * cy + ek0y * sy));
        }
    }
    const size_t o = (size_t)tok * C + h * 64;
    *reinterpret_cast<uint4*>(qf + o + p)      = oq0;
    *reinterpret_cast<uint4*>(qf + o + 32 + p) = oq1;
    *reinterpret_cast<uint4*>(kf + o + p)      = ok0;
    *reinterpret_cast<uint4*>(kf + o + 32 + p) = ok1;
}

// raw-gradient conversion in place: d_qkv q/k slots hold grads wrt features -> grads wrt raw q,k
__global__ void feat_bwd_k(const bf16* qkv, const float* cs, const float* sn, bf16* dqkv,
                           int T, int D, int C, float inv, int rope_first) {
    int tok = blockIdx.x, h = blockIdx.y, d = threadIdx.x, t = tok % T;
    const bf16* row = qkv + (size_t)tok * 3 * C + h * D;
    bf16* g = dqkv + (size_t)tok * 3 * C + h * D;
    float c = cs[t * D + d], s = sn[t * D + d];
    if (rope_first) {
        float rq0 = bf2f(row[d]), rq1 = bf2f(row[d + D / 2]);
        float ga = (bf2f(g[d]) * inv) * d_elu1c(rq0 * c - rq1 * s);
        float gb = (bf2f(g[d + D / 2]) * inv) * d_elu1c(rq1 * c + rq0 * s);
        g[d]         = f2bf(ga * c + gb * s);
        g[d + D / 2] = f2bf(-ga * s + gb * c);
        float rk0 = bf2f(row[C + d]), rk1 = bf2f(row[C + d + D / 2]);
        float ka = bf2f(g[C + d]) * d_elu1c(rk0 * c - rk1 * s);
        float kb = bf2f(g[C + d + D / 2]) * d_elu1c(rk1 * c + rk0 * s);
        g[C + d]         = f2bf(ka * c + kb * s);
        g[C + d + D / 2] = f2bf(-ka * s + kb * c);
    } else {
        {
            float ga = bf2f(g[d]) * inv, gb = bf2f(g[d + D / 2]) * inv;
            float p0 = ga * c + gb * s, p1 = -ga * s + gb * c;
            g[d]         = f2bf(p0 * d_elu1c(bf2f(row[d])));
            g[d + D / 2] = f2bf(p1 * d_elu1c(bf2f(row[d + D / 2])));
        }
        {
            float ga = bf2f(g[C + d]), gb = bf2f(g[C + d + D / 2]);
            float p0 = ga * c + gb * s, p1 = -ga * s + gb * c;
            g[C + d]         = f2bf(p0 * d_elu1c(bf2f(row[C + d])));
            g[C + d + D / 2] = f2bf(p1 * d_elu1c(bf2f(row[C + d + D / 2])));
        }
    }
}

template <bool ROPE_FIRST>
__global__ void feat64_bwd_k(const bf16* __restrict__ qkv, const float* __restrict__ cs, const float* __restrict__ sn,
                             bf16* __restrict__ dqkv, int T, int C, float inv) {
    __shared__ float sm_cs[32], sm_sn[32];
    const int tok = blockIdx.x, tid = threadIdx.x, t = tok % T;
    if (tid < 16) {
        const int p0 = tid << 1;
        *reinterpret_cast<float2*>(sm_cs + p0) = *reinterpret_cast<const float2*>(cs + t * 64 + p0);
        *reinterpret_cast<float2*>(sm_sn + p0) = *reinterpret_cast<const float2*>(sn + t * 64 + p0);
    }
    __syncthreads();
    const int h = tid >> 4, p = (tid & 15) << 1;
    const bf16* row = qkv + (size_t)tok * 3 * C + h * 64;
    bf16* g = dqkv + (size_t)tok * 3 * C + h * 64;
    const float2 c = *reinterpret_cast<const float2*>(sm_cs + p);
    const float2 s = *reinterpret_cast<const float2*>(sm_sn + p);
    if constexpr (ROPE_FIRST) {
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g + p));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g + 32 + p));
        const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + p));
        const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + 32 + p));
        float gax = g0.x * inv * d_elu1c(q0.x * c.x - q1.x * s.x);
        float gay = g0.y * inv * d_elu1c(q0.y * c.y - q1.y * s.y);
        float gbx = g1.x * inv * d_elu1c(q1.x * c.x + q0.x * s.x);
        float gby = g1.y * inv * d_elu1c(q1.y * c.y + q0.y * s.y);
        *reinterpret_cast<__nv_bfloat162*>(g + p)      = make_bfloat162(f2bf(gax*c.x + gbx*s.x), f2bf(gay*c.y + gby*s.y));
        *reinterpret_cast<__nv_bfloat162*>(g + 32 + p) = make_bfloat162(f2bf(-gax*s.x + gbx*c.x), f2bf(-gay*s.y + gby*c.y));
        const float2 kg0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g + C + p));
        const float2 kg1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g + C + 32 + p));
        const float2 k0  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + C + p));
        const float2 k1  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + C + 32 + p));
        float kax = kg0.x * d_elu1c(k0.x * c.x - k1.x * s.x);
        float kay = kg0.y * d_elu1c(k0.y * c.y - k1.y * s.y);
        float kbx = kg1.x * d_elu1c(k1.x * c.x + k0.x * s.x);
        float kby = kg1.y * d_elu1c(k1.y * c.y + k0.y * s.y);
        *reinterpret_cast<__nv_bfloat162*>(g + C + p)      = make_bfloat162(f2bf(kax*c.x + kbx*s.x), f2bf(kay*c.y + kby*s.y));
        *reinterpret_cast<__nv_bfloat162*>(g + C + 32 + p) = make_bfloat162(f2bf(-kax*s.x + kbx*c.x), f2bf(-kay*s.y + kby*c.y));
    } else {
        {
            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g + p));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g + 32 + p));
            const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + p));
            const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + 32 + p));
            float gax = g0.x * inv, gay = g0.y * inv, gbx = g1.x * inv, gby = g1.y * inv;
            *reinterpret_cast<__nv_bfloat162*>(g + p)      = make_bfloat162(f2bf((gax*c.x + gbx*s.x)*d_elu1c(q0.x)), f2bf((gay*c.y + gby*s.y)*d_elu1c(q0.y)));
            *reinterpret_cast<__nv_bfloat162*>(g + 32 + p) = make_bfloat162(f2bf((-gax*s.x + gbx*c.x)*d_elu1c(q1.x)), f2bf((-gay*s.y + gby*c.y)*d_elu1c(q1.y)));
        }
        {
            const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g + C + p));
            const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g + C + 32 + p));
            const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + C + p));
            const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row + C + 32 + p));
            *reinterpret_cast<__nv_bfloat162*>(g + C + p)      = make_bfloat162(f2bf((g0.x*c.x + g1.x*s.x)*d_elu1c(k0.x)), f2bf((g0.y*c.y + g1.y*s.y)*d_elu1c(k0.y)));
            *reinterpret_cast<__nv_bfloat162*>(g + C + 32 + p) = make_bfloat162(f2bf((-g0.x*s.x + g1.x*c.x)*d_elu1c(k1.x)), f2bf((-g0.y*s.y + g1.y*c.y)*d_elu1c(k1.y)));
        }
    }
}

// Phase 3.3: Vectorized 4-token/CTA uint4 feature-map backward for H=16, D=64
template <bool ROPE_FIRST>
__global__ void feat64_bwd_u4_k(const bf16* __restrict__ qkv, const float* __restrict__ cs, const float* __restrict__ sn,
                                bf16* __restrict__ dqkv, int NT, int T, int C, float inv) {
    __shared__ float sm_cs[4 * 32], sm_sn[4 * 32];
    const int tid = threadIdx.x, sub = tid >> 6, tok = blockIdx.x * 4 + sub, tid64 = tid & 63;
    if (tok < NT && tid64 < 8) {
        const int t = tok % T, d4 = tid64 << 2;
        *reinterpret_cast<float4*>(sm_cs + sub * 32 + d4) = *reinterpret_cast<const float4*>(cs + t * 64 + d4);
        *reinterpret_cast<float4*>(sm_sn + sub * 32 + d4) = *reinterpret_cast<const float4*>(sn + t * 64 + d4);
    }
    __syncthreads();
    if (tok >= NT) return;
    const int h = tid64 >> 2, p = (tid64 & 3) << 3;
    const float4 c0 = *reinterpret_cast<const float4*>(sm_cs + sub * 32 + p);
    const float4 c1 = *reinterpret_cast<const float4*>(sm_cs + sub * 32 + p + 4);
    const float4 s0 = *reinterpret_cast<const float4*>(sm_sn + sub * 32 + p);
    const float4 s1 = *reinterpret_cast<const float4*>(sm_sn + sub * 32 + p + 4);
    const float ca[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    const float sa[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
    const bf16* row = qkv + (size_t)tok * 3 * C + h * 64;
    bf16* g = dqkv + (size_t)tok * 3 * C + h * 64;
    uint4 gq0 = *reinterpret_cast<const uint4*>(g + p);
    uint4 gq1 = *reinterpret_cast<const uint4*>(g + 32 + p);
    uint4 gk0 = *reinterpret_cast<const uint4*>(g + C + p);
    uint4 gk1 = *reinterpret_cast<const uint4*>(g + C + 32 + p);
    const uint4 rq0 = *reinterpret_cast<const uint4*>(row + p);
    const uint4 rq1 = *reinterpret_cast<const uint4*>(row + 32 + p);
    const uint4 rk0 = *reinterpret_cast<const uint4*>(row + C + p);
    const uint4 rk1 = *reinterpret_cast<const uint4*>(row + C + 32 + p);
    __nv_bfloat162* bgq0 = reinterpret_cast<__nv_bfloat162*>(&gq0);
    __nv_bfloat162* bgq1 = reinterpret_cast<__nv_bfloat162*>(&gq1);
    __nv_bfloat162* bgk0 = reinterpret_cast<__nv_bfloat162*>(&gk0);
    __nv_bfloat162* bgk1 = reinterpret_cast<__nv_bfloat162*>(&gk1);
    const __nv_bfloat162* brq0 = reinterpret_cast<const __nv_bfloat162*>(&rq0);
    const __nv_bfloat162* brq1 = reinterpret_cast<const __nv_bfloat162*>(&rq1);
    const __nv_bfloat162* brk0 = reinterpret_cast<const __nv_bfloat162*>(&rk0);
    const __nv_bfloat162* brk1 = reinterpret_cast<const __nv_bfloat162*>(&rk1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fgq0 = __bfloat1622float2(bgq0[j]), fgq1 = __bfloat1622float2(bgq1[j]);
        float2 fgk0 = __bfloat1622float2(bgk0[j]), fgk1 = __bfloat1622float2(bgk1[j]);
        float2 frq0 = __bfloat1622float2(brq0[j]), frq1 = __bfloat1622float2(brq1[j]);
        float2 frk0 = __bfloat1622float2(brk0[j]), frk1 = __bfloat1622float2(brk1[j]);
        float cx = ca[2*j], cy = ca[2*j+1], sx = sa[2*j], sy = sa[2*j+1];
        if constexpr (ROPE_FIRST) {
            float gax = fgq0.x * inv * d_elu1c(frq0.x * cx - frq1.x * sx);
            float gay = fgq0.y * inv * d_elu1c(frq0.y * cy - frq1.y * sy);
            float gbx = fgq1.x * inv * d_elu1c(frq1.x * cx + frq0.x * sx);
            float gby = fgq1.y * inv * d_elu1c(frq1.y * cy + frq0.y * sy);
            bgq0[j] = make_bfloat162(f2bf(gax*cx + gbx*sx), f2bf(gay*cy + gby*sy));
            bgq1[j] = make_bfloat162(f2bf(-gax*sx + gbx*cx), f2bf(-gay*sy + gby*cy));
            float kax = fgk0.x * d_elu1c(frk0.x * cx - frk1.x * sx);
            float kay = fgk0.y * d_elu1c(frk0.y * cy - frk1.y * sy);
            float kbx = fgk1.x * d_elu1c(frk1.x * cx + frk0.x * sx);
            float kby = fgk1.y * d_elu1c(frk1.y * cy + frk0.y * sy);
            bgk0[j] = make_bfloat162(f2bf(kax*cx + kbx*sx), f2bf(kay*cy + kby*sy));
            bgk1[j] = make_bfloat162(f2bf(-kax*sx + kbx*cx), f2bf(-kay*sy + kby*cy));
        } else {
            float gax = fgq0.x * inv, gay = fgq0.y * inv, gbx = fgq1.x * inv, gby = fgq1.y * inv;
            bgq0[j] = make_bfloat162(f2bf((gax*cx + gbx*sx)*d_elu1c(frq0.x)), f2bf((gay*cy + gby*sy)*d_elu1c(frq0.y)));
            bgq1[j] = make_bfloat162(f2bf((-gax*sx + gbx*cx)*d_elu1c(frq1.x)), f2bf((-gay*sy + gby*cy)*d_elu1c(frq1.y)));
            bgk0[j] = make_bfloat162(f2bf((fgk0.x*cx + fgk1.x*sx)*d_elu1c(frk0.x)), f2bf((fgk0.y*cy + fgk1.y*sy)*d_elu1c(frk0.y)));
            bgk1[j] = make_bfloat162(f2bf((-fgk0.x*sx + fgk1.x*cx)*d_elu1c(frk1.x)), f2bf((-fgk0.y*sy + fgk1.y*cy)*d_elu1c(frk1.y)));
        }
    }
    *reinterpret_cast<uint4*>(g + p)          = gq0;
    *reinterpret_cast<uint4*>(g + 32 + p)     = gq1;
    *reinterpret_cast<uint4*>(g + C + p)      = gk0;
    *reinterpret_cast<uint4*>(g + C + 32 + p) = gk1;
}

// Tensor Core Chunkwise Linear Attention (CHUNK=64, D=64)
namespace {
__device__ __forceinline__ void cw64_flush_f_to_global(
    const float* sm_F, bf16* dst, int dst_stride, int row0, int col8)
{
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r = row0 + pass * 32;
        uint4 u; bf16* b = reinterpret_cast<bf16*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) b[j] = f2bf(sm_F[r * 68 + col8 + j]);
        *reinterpret_cast<uint4*>(dst + (size_t)r * dst_stride + col8) = u;
    }
}
} // namespace

__global__ void cw64_chunk_state_bf16_k(const bf16* __restrict__ A, int sA,
                                        const bf16* __restrict__ Bv, int sB,
                                        bf16* __restrict__ S_buf,
                                        const float* __restrict__ log_gamma,
                                        int T, int H, int nC) {
    using namespace nvcuda;
    __shared__ union {
        struct { __align__(16) bf16 A[64 * 72]; __align__(16) bf16 B[64 * 72]; } ab;
        __align__(16) float F[64 * 68];
    } sm;
    __shared__ float sm_pow[64];

    const int nCm1 = nC - 1;
    const int bh = blockIdx.x / nCm1, c = blockIdx.x % nCm1;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x, wid = tid >> 5;
    const float gs = fmaxf(1.0f / (1.0f + expf(-log_gamma[h])), 1e-30f);
    if (tid < 64) { int e = 63 - tid; sm_pow[tid] = (e == 0) ? 1.0f : powf(gs, (float)e); }
    const int row0 = tid >> 3, col8 = (tid & 7) << 3, c0 = c * 64;
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r = row0 + pass * 32;
        const size_t tok = (size_t)b * T + (c0 + r);
        uint4 va = *reinterpret_cast<const uint4*>(A + tok * sA + h * 64 + col8);
        bf16* va_bf = reinterpret_cast<bf16*>(&va);
        float pw = sm_pow[r];
        #pragma unroll
        for (int j = 0; j < 8; ++j) va_bf[j] = f2bf(bf2f(va_bf[j]) * pw);
        *reinterpret_cast<uint4*>(sm.ab.A + r * 72 + col8) = va;
        *reinterpret_cast<uint4*>(sm.ab.B + r * 72 + col8) = *reinterpret_cast<const uint4*>(Bv + tok * sB + h * 64 + col8);
    }
    __syncthreads();

    const int wr = (wid >> 1) * 16, wc = (wid & 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f); wmma::fill_fragment(acc1, 0.0f);
    wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::col_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fb0, fb1;
    #pragma unroll
    for (int k = 0; k < 64; k += 16) {
        wmma::load_matrix_sync(fa, sm.ab.A + k * 72 + wr, 72);
        wmma::load_matrix_sync(fb0, sm.ab.B + k * 72 + wc, 72);
        wmma::load_matrix_sync(fb1, sm.ab.B + k * 72 + wc + 16, 72);
        wmma::mma_sync(acc0, fa, fb0, acc0); wmma::mma_sync(acc1, fa, fb1, acc1);
    }
    __syncthreads();
    wmma::store_matrix_sync(sm.F + wr * 68 + wc, acc0, 68, wmma::mem_row_major);
    wmma::store_matrix_sync(sm.F + wr * 68 + wc + 16, acc1, 68, wmma::mem_row_major);
    __syncthreads();

    cw64_flush_f_to_global(sm.F, S_buf + ((size_t)bh * nC + (c + 1)) * 4096, 64, row0, col8);
}

// Scans S_fwd (is_rev=0) and optionally S_rev (is_rev=1 when S_rev != nullptr). Grid: B * H * dirs * 4, Block: 128
__global__ void cw64_scan_states_k(bf16* __restrict__ S_fwd, bf16* __restrict__ S_rev,
                                   const float* __restrict__ log_gamma, int BH, int H, int nC) {
    const int idx_b = blockIdx.x >> 2, sub = blockIdx.x & 3;
    const int is_rev = (S_rev != nullptr) && (idx_b >= BH);
    const int bh = is_rev ? (idx_b - BH) : idx_b;
    const int h = bh % H;
    const float gs = fmaxf(1.0f / (1.0f + expf(-log_gamma[h])), 1e-30f);
    const float g64 = powf(gs, 64.0f);
    const int off = sub * 1024 + threadIdx.x * 8;
    const size_t base = (size_t)bh * nC * 4096;
    bf16* S = is_rev ? S_rev : S_fwd;

    float acc[8] = {};
    for (int step = 1; step < nC; ++step) {
        const int c = is_rev ? (nC - 1 - step) : step;
        bf16* ptr = S + base + (size_t)c * 4096 + off;
        uint4 u = *reinterpret_cast<const uint4*>(ptr);
        bf16* b = reinterpret_cast<bf16*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] = g64 * acc[j] + bf2f(b[j]);
            b[j] = f2bf(acc[j]);
        }
        *reinterpret_cast<uint4*>(ptr) = u;
    }
}

__global__ void cw64_output_k(const bf16* __restrict__ A, int sA,
                              const bf16* __restrict__ Bv, int sB,
                              const bf16* __restrict__ Cv, int sC,
                              const bf16* __restrict__ S_bf16,
                              bf16* __restrict__ out, int sO,
                              const float* __restrict__ log_gamma,
                              int T, int H, int nC) {
    using namespace nvcuda;
    __shared__ __align__(16) bf16 sm_0[64 * 72];
    __shared__ union {
        struct { __align__(16) bf16 sm_1[64 * 72]; __align__(16) bf16 sm_2[64 * 72]; } s12;
        __align__(16) float F[64 * 68];
    } u;
    __shared__ float sm_pow[64];

    const int bh = blockIdx.x / nC, c = blockIdx.x % nC;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x, wid = tid >> 5;
    const int row0 = tid >> 3, col8 = (tid & 7) << 3, c0 = c * 64;
    const float g = 1.0f / (1.0f + expf(-log_gamma[h]));
    const float gs = fmaxf(g, 1e-30f);
    if (tid < 64) sm_pow[tid] = (tid == 0) ? 1.0f : powf(gs, (float)tid);

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r = row0 + pass * 32;
        const size_t tok = (size_t)b * T + (c0 + r);
        *reinterpret_cast<uint4*>(sm_0 + r * 72 + col8) = *reinterpret_cast<const uint4*>(Cv + tok * sC + h * 64 + col8);
        *reinterpret_cast<uint4*>(u.s12.sm_1 + r * 72 + col8) = *reinterpret_cast<const uint4*>(Bv + tok * sB + h * 64 + col8);
    }
    __syncthreads();

    const int wr = (wid >> 1) * 16, wc = (wid & 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> p0, p1;
    wmma::fill_fragment(p0, 0.0f); wmma::fill_fragment(p1, 0.0f);
    {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fc;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fb0, fb1;
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            wmma::load_matrix_sync(fc, sm_0 + wr * 72 + k, 72);
            wmma::load_matrix_sync(fb0, u.s12.sm_1 + wc * 72 + k, 72);
            wmma::load_matrix_sync(fb1, u.s12.sm_1 + (wc + 16) * 72 + k, 72);
            wmma::mma_sync(p0, fc, fb0, p0); wmma::mma_sync(p1, fc, fb1, p1);
        }
    }
    __syncthreads();
    wmma::store_matrix_sync(u.F + wr * 68 + wc, p0, 68, wmma::mem_row_major);
    wmma::store_matrix_sync(u.F + wr * 68 + wc + 16, p1, 68, wmma::mem_row_major);
    __syncthreads();

    uint4 m_u[2];
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r = row0 + pass * 32;
        bf16* m_bf = reinterpret_cast<bf16*>(&m_u[pass]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int col = col8 + j;
            m_bf[j] = (r >= col) ? f2bf(u.F[r * 68 + col] * sm_pow[r - col]) : f2bf(0.0f);
        }
        if (c > 0) {
            uint4 vc = *reinterpret_cast<const uint4*>(sm_0 + r * 72 + col8);
            bf16* vc_bf = reinterpret_cast<bf16*>(&vc);
            float gp = g * sm_pow[r];
            #pragma unroll
            for (int j = 0; j < 8; ++j) vc_bf[j] = f2bf(bf2f(vc_bf[j]) * gp);
            *reinterpret_cast<uint4*>(sm_0 + r * 72 + col8) = vc;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r = row0 + pass * 32;
        const size_t tok = (size_t)b * T + (c0 + r);
        *reinterpret_cast<uint4*>(u.s12.sm_1 + r * 72 + col8) = m_u[pass];
        *reinterpret_cast<uint4*>(u.s12.sm_2 + r * 72 + col8) = *reinterpret_cast<const uint4*>(A + tok * sA + h * 64 + col8);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o0, o1;
    wmma::fill_fragment(o0, 0.0f); wmma::fill_fragment(o1, 0.0f);
    {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fm;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fa0, fa1;
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            wmma::load_matrix_sync(fm, u.s12.sm_1 + wr * 72 + k, 72);
            wmma::load_matrix_sync(fa0, u.s12.sm_2 + k * 72 + wc, 72);
            wmma::load_matrix_sync(fa1, u.s12.sm_2 + k * 72 + wc + 16, 72);
            wmma::mma_sync(o0, fm, fa0, o0); wmma::mma_sync(o1, fm, fa1, o1);
        }
    }
    if (c > 0) {
        __syncthreads();
        const bf16* S_src = S_bf16 + ((size_t)bh * nC + c) * 4096;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            *reinterpret_cast<uint4*>(u.s12.sm_1 + r * 72 + col8) = *reinterpret_cast<const uint4*>(S_src + r * 64 + col8);
        }
        __syncthreads();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fch;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fs0, fs1;
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            wmma::load_matrix_sync(fch, sm_0 + wr * 72 + k, 72);
            wmma::load_matrix_sync(fs0, u.s12.sm_1 + wc * 72 + k, 72);
            wmma::load_matrix_sync(fs1, u.s12.sm_1 + (wc + 16) * 72 + k, 72);
            wmma::mma_sync(o0, fch, fs0, o0); wmma::mma_sync(o1, fch, fs1, o1);
        }
    }
    __syncthreads();
    wmma::store_matrix_sync(u.F + wr * 68 + wc, o0, 68, wmma::mem_row_major);
    wmma::store_matrix_sync(u.F + wr * 68 + wc + 16, o1, 68, wmma::mem_row_major);
    __syncthreads();
    cw64_flush_f_to_global(u.F, out + ((size_t)b * T + c0) * sO + h * 64, sO, row0, col8);
}

__global__ void cw64_bwd_states_k(const bf16* __restrict__ qf, int sQ,
                                  const bf16* __restrict__ kf, int sK,
                                  const bf16* __restrict__ v,  int sV,
                                  const bf16* __restrict__ dO, int sO,
                                  bf16* __restrict__ S_fwd, bf16* __restrict__ S_rev,
                                  const float* __restrict__ log_gamma, int T, int H, int nC) {
    using namespace nvcuda;
    __shared__ union {
        struct { __align__(16) bf16 A[64 * 72]; __align__(16) bf16 B[64 * 72]; } ab;
        __align__(16) float F[64 * 68];
    } sm;
    __shared__ float sm_pow_fwd[64], sm_pow_rev[64];

    const int bh = blockIdx.x / nC, c = blockIdx.x % nC;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x, wid = tid >> 5;
    const float gs = fmaxf(1.0f / (1.0f + expf(-log_gamma[h])), 1e-30f);
    if (tid < 64) {
        int ef = 63 - tid, er = tid;
        sm_pow_fwd[tid] = (ef == 0) ? 1.0f : powf(gs, (float)ef);
        sm_pow_rev[tid] = (er == 0) ? 1.0f : powf(gs, (float)er);
    }
    const int row0 = tid >> 3, col8 = (tid & 7) << 3, c0 = c * 64;
    const int wr = (wid >> 1) * 16, wc = (wid & 1) * 32;
    __syncthreads();

    if (c < nC - 1) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            const size_t tok = (size_t)b * T + (c0 + r);
            uint4 vk = *reinterpret_cast<const uint4*>(kf + tok * sK + h * 64 + col8);
            bf16* vk_bf = reinterpret_cast<bf16*>(&vk);
            float pf = sm_pow_fwd[r];
            #pragma unroll
            for (int j = 0; j < 8; ++j) vk_bf[j] = f2bf(bf2f(vk_bf[j]) * pf);
            *reinterpret_cast<uint4*>(sm.ab.A + r * 72 + col8) = vk;
            *reinterpret_cast<uint4*>(sm.ab.B + r * 72 + col8) = *reinterpret_cast<const uint4*>(v + tok * sV + h * 64 + col8);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> a0, a1;
        wmma::fill_fragment(a0, 0.0f); wmma::fill_fragment(a1, 0.0f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::col_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fb0, fb1;
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            wmma::load_matrix_sync(fa, sm.ab.A + k * 72 + wr, 72);
            wmma::load_matrix_sync(fb0, sm.ab.B + k * 72 + wc, 72);
            wmma::load_matrix_sync(fb1, sm.ab.B + k * 72 + wc + 16, 72);
            wmma::mma_sync(a0, fa, fb0, a0); wmma::mma_sync(a1, fa, fb1, a1);
        }
        __syncthreads();
        wmma::store_matrix_sync(sm.F + wr * 68 + wc, a0, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(sm.F + wr * 68 + wc + 16, a1, 68, wmma::mem_row_major);
        __syncthreads();
        cw64_flush_f_to_global(sm.F, S_fwd + ((size_t)bh * nC + (c + 1)) * 4096, 64, row0, col8);
        __syncthreads();
    }

    if (c > 0) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            const size_t tok = (size_t)b * T + (c0 + r);
            uint4 vo = *reinterpret_cast<const uint4*>(dO + tok * sO + h * 64 + col8);
            bf16* vo_bf = reinterpret_cast<bf16*>(&vo);
            float pr = sm_pow_rev[r];
            #pragma unroll
            for (int j = 0; j < 8; ++j) vo_bf[j] = f2bf(bf2f(vo_bf[j]) * pr);
            *reinterpret_cast<uint4*>(sm.ab.A + r * 72 + col8) = vo;
            *reinterpret_cast<uint4*>(sm.ab.B + r * 72 + col8) = *reinterpret_cast<const uint4*>(qf + tok * sQ + h * 64 + col8);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> r0, r1;
        wmma::fill_fragment(r0, 0.0f); wmma::fill_fragment(r1, 0.0f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::col_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fc0, fc1;
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            wmma::load_matrix_sync(fa, sm.ab.A + k * 72 + wr, 72);
            wmma::load_matrix_sync(fc0, sm.ab.B + k * 72 + wc, 72);
            wmma::load_matrix_sync(fc1, sm.ab.B + k * 72 + wc + 16, 72);
            wmma::mma_sync(r0, fa, fc0, r0); wmma::mma_sync(r1, fa, fc1, r1);
        }
        __syncthreads();
        wmma::store_matrix_sync(sm.F + wr * 68 + wc, r0, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(sm.F + wr * 68 + wc + 16, r1, 68, wmma::mem_row_major);
        __syncthreads();
        cw64_flush_f_to_global(sm.F, S_rev + ((size_t)bh * nC + (c - 1)) * 4096, 64, row0, col8);
    }
}

__global__ void cw64_bwd_out_k(const bf16* __restrict__ qf, int sQ,
                               const bf16* __restrict__ kf, int sK,
                               const bf16* __restrict__ v,  int sV,
                               const bf16* __restrict__ dO, int sO,
                               const bf16* __restrict__ S_fwd, const bf16* __restrict__ S_rev,
                               bf16* __restrict__ dv, int sDV,
                               bf16* __restrict__ dk, int sDK,
                               bf16* __restrict__ dq, int sDQ,
                               const float* __restrict__ log_gamma, int T, int H, int nC) {
    using namespace nvcuda;
    __shared__ __align__(16) bf16 sm_0[64 * 72];
    __shared__ __align__(16) bf16 sm_1[64 * 72];
    __shared__ union {
        struct { __align__(16) bf16 sm_2[64 * 72]; __align__(16) bf16 sm_3[64 * 72]; } s23;
        __align__(16) float F[64 * 68];
    } u;
    __shared__ float sm_pow[64];

    const int bh = blockIdx.x / nC, c = blockIdx.x % nC;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x, wid = tid >> 5;
    const int row0 = tid >> 3, col8 = (tid & 7) << 3, c0 = c * 64;
    const int wr = (wid >> 1) * 16, wc = (wid & 1) * 32;
    const float g = 1.0f / (1.0f + expf(-log_gamma[h]));
    const float gs = fmaxf(g, 1e-30f);
    if (tid < 64) sm_pow[tid] = (tid == 0) ? 1.0f : powf(gs, (float)tid);
    __syncthreads();

    // Phase 1: dv
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r = row0 + pass * 32;
        const size_t tok = (size_t)b * T + (c0 + r);
        *reinterpret_cast<uint4*>(sm_0 + r * 72 + col8) = *reinterpret_cast<const uint4*>(qf + tok * sQ + h * 64 + col8);
        *reinterpret_cast<uint4*>(sm_1 + r * 72 + col8) = *reinterpret_cast<const uint4*>(kf + tok * sK + h * 64 + col8);
    }
    __syncthreads();
    {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> p0, p1;
        wmma::fill_fragment(p0, 0.0f); wmma::fill_fragment(p1, 0.0f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fq;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fk0, fk1;
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            wmma::load_matrix_sync(fq, sm_0 + wr * 72 + k, 72);
            wmma::load_matrix_sync(fk0, sm_1 + wc * 72 + k, 72);
            wmma::load_matrix_sync(fk1, sm_1 + (wc + 16) * 72 + k, 72);
            wmma::mma_sync(p0, fq, fk0, p0); wmma::mma_sync(p1, fq, fk1, p1);
        }
        __syncthreads();
        wmma::store_matrix_sync(u.F + wr * 68 + wc, p0, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(u.F + wr * 68 + wc + 16, p1, 68, wmma::mem_row_major);
        __syncthreads();
    }
    {
        uint4 m_u[2];
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            bf16* m_bf = reinterpret_cast<bf16*>(&m_u[pass]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int col = col8 + j;
                m_bf[j] = (r >= col) ? f2bf(u.F[r * 68 + col] * sm_pow[r - col]) : f2bf(0.0f);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            const size_t tok = (size_t)b * T + (c0 + r);
            *reinterpret_cast<uint4*>(u.s23.sm_2 + r * 72 + col8) = m_u[pass];
            *reinterpret_cast<uint4*>(u.s23.sm_3 + r * 72 + col8) = *reinterpret_cast<const uint4*>(dO + tok * sO + h * 64 + col8);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> od0, od1;
        wmma::fill_fragment(od0, 0.0f); wmma::fill_fragment(od1, 0.0f);
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::col_major> fm;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fo0, fo1;
            #pragma unroll
            for (int k = 0; k < 64; k += 16) {
                wmma::load_matrix_sync(fm, u.s23.sm_2 + k * 72 + wr, 72);
                wmma::load_matrix_sync(fo0, u.s23.sm_3 + k * 72 + wc, 72);
                wmma::load_matrix_sync(fo1, u.s23.sm_3 + k * 72 + wc + 16, 72);
                wmma::mma_sync(od0, fm, fo0, od0); wmma::mma_sync(od1, fm, fo1, od1);
            }
        }
        if (c < nC - 1) {
            __syncthreads();
            const bf16* Sr_src = S_rev + ((size_t)bh * nC + c) * 4096;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r = row0 + pass * 32;
                uint4 vk = *reinterpret_cast<const uint4*>(sm_1 + r * 72 + col8);
                bf16* vk_bf = reinterpret_cast<bf16*>(&vk);
                float pr = g * sm_pow[63 - r];
                #pragma unroll
                for (int j = 0; j < 8; ++j) vk_bf[j] = f2bf(bf2f(vk_bf[j]) * pr);
                *reinterpret_cast<uint4*>(u.s23.sm_2 + r * 72 + col8) = vk;
                *reinterpret_cast<uint4*>(sm_0 + r * 72 + col8) = *reinterpret_cast<const uint4*>(Sr_src + r * 64 + col8);
            }
            __syncthreads();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fkh;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fs0, fs1;
            #pragma unroll
            for (int k = 0; k < 64; k += 16) {
                wmma::load_matrix_sync(fkh, u.s23.sm_2 + wr * 72 + k, 72);
                wmma::load_matrix_sync(fs0, sm_0 + wc * 72 + k, 72);
                wmma::load_matrix_sync(fs1, sm_0 + (wc + 16) * 72 + k, 72);
                wmma::mma_sync(od0, fkh, fs0, od0); wmma::mma_sync(od1, fkh, fs1, od1);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            *reinterpret_cast<uint4*>(sm_0 + r * 72 + col8) = *reinterpret_cast<const uint4*>(u.s23.sm_3 + r * 72 + col8);
        }
        __syncthreads();
        wmma::store_matrix_sync(u.F + wr * 68 + wc, od0, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(u.F + wr * 68 + wc + 16, od1, 68, wmma::mem_row_major);
        __syncthreads();
        cw64_flush_f_to_global(u.F, dv + ((size_t)b * T + c0) * sDV + h * 64, sDV, row0, col8);
        __syncthreads();
    }

    // Phase 2: dq then dk (sm_0 = dO)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r = row0 + pass * 32;
        const size_t tok = (size_t)b * T + (c0 + r);
        *reinterpret_cast<uint4*>(sm_1 + r * 72 + col8) = *reinterpret_cast<const uint4*>(v + tok * sV + h * 64 + col8);
    }
    __syncthreads();
    {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> p0, p1;
        wmma::fill_fragment(p0, 0.0f); wmma::fill_fragment(p1, 0.0f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fo;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fv0, fv1;
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            wmma::load_matrix_sync(fo, sm_0 + wr * 72 + k, 72);
            wmma::load_matrix_sync(fv0, sm_1 + wc * 72 + k, 72);
            wmma::load_matrix_sync(fv1, sm_1 + (wc + 16) * 72 + k, 72);
            wmma::mma_sync(p0, fo, fv0, p0); wmma::mma_sync(p1, fo, fv1, p1);
        }
        __syncthreads();
        wmma::store_matrix_sync(u.F + wr * 68 + wc, p0, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(u.F + wr * 68 + wc + 16, p1, 68, wmma::mem_row_major);
        __syncthreads();
    }
    {
        uint4 m_u[2];
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            bf16* m_bf = reinterpret_cast<bf16*>(&m_u[pass]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int col = col8 + j;
                m_bf[j] = (r >= col) ? f2bf(u.F[r * 68 + col] * sm_pow[r - col]) : f2bf(0.0f);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            const size_t tok = (size_t)b * T + (c0 + r);
            *reinterpret_cast<uint4*>(u.s23.sm_2 + r * 72 + col8) = m_u[pass];
            *reinterpret_cast<uint4*>(u.s23.sm_3 + r * 72 + col8) = *reinterpret_cast<const uint4*>(kf + tok * sK + h * 64 + col8);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> q0, q1;
        wmma::fill_fragment(q0, 0.0f); wmma::fill_fragment(q1, 0.0f);
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fm;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fk0, fk1;
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::load_matrix_sync(fm, u.s23.sm_2 + wr * 72 + kk, 72);
                wmma::load_matrix_sync(fk0, u.s23.sm_3 + kk * 72 + wc, 72);
                wmma::load_matrix_sync(fk1, u.s23.sm_3 + kk * 72 + wc + 16, 72);
                wmma::mma_sync(q0, fm, fk0, q0); wmma::mma_sync(q1, fm, fk1, q1);
            }
        }
        if (c > 0) {
            __syncthreads();
            const bf16* Sf_src = S_fwd + ((size_t)bh * nC + c) * 4096;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r = row0 + pass * 32;
                uint4 vo = *reinterpret_cast<const uint4*>(sm_0 + r * 72 + col8);
                bf16* vo_bf = reinterpret_cast<bf16*>(&vo);
                float pf = g * sm_pow[r];
                #pragma unroll
                for (int j = 0; j < 8; ++j) vo_bf[j] = f2bf(bf2f(vo_bf[j]) * pf);
                *reinterpret_cast<uint4*>(sm_0 + r * 72 + col8) = vo;
                *reinterpret_cast<uint4*>(u.s23.sm_3 + r * 72 + col8) = *reinterpret_cast<const uint4*>(Sf_src + r * 64 + col8);
            }
            __syncthreads();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> foh;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fs0, fs1;
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::load_matrix_sync(foh, sm_0 + wr * 72 + kk, 72);
                wmma::load_matrix_sync(fs0, u.s23.sm_3 + wc * 72 + kk, 72);
                wmma::load_matrix_sync(fs1, u.s23.sm_3 + (wc + 16) * 72 + kk, 72);
                wmma::mma_sync(q0, foh, fs0, q0); wmma::mma_sync(q1, foh, fs1, q1);
            }
        }

        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            const size_t tok = (size_t)b * T + (c0 + r);
            *reinterpret_cast<uint4*>(u.s23.sm_3 + r * 72 + col8) = *reinterpret_cast<const uint4*>(qf + tok * sQ + h * 64 + col8);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> k0, k1;
        wmma::fill_fragment(k0, 0.0f); wmma::fill_fragment(k1, 0.0f);
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::col_major> fm;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fq0, fq1;
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::load_matrix_sync(fm, u.s23.sm_2 + kk * 72 + wr, 72);
                wmma::load_matrix_sync(fq0, u.s23.sm_3 + kk * 72 + wc, 72);
                wmma::load_matrix_sync(fq1, u.s23.sm_3 + kk * 72 + wc + 16, 72);
                wmma::mma_sync(k0, fm, fq0, k0); wmma::mma_sync(k1, fm, fq1, k1);
            }
        }
        __syncthreads();
        wmma::store_matrix_sync(u.F + wr * 68 + wc, q0, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(u.F + wr * 68 + wc + 16, q1, 68, wmma::mem_row_major);
        __syncthreads();
        cw64_flush_f_to_global(u.F, dq + ((size_t)b * T + c0) * sDQ + h * 64, sDQ, row0, col8);

        if (c < nC - 1) {
            __syncthreads();
            const bf16* Sr_src = S_rev + ((size_t)bh * nC + c) * 4096;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r = row0 + pass * 32;
                uint4 vv = *reinterpret_cast<const uint4*>(sm_1 + r * 72 + col8);
                bf16* vv_bf = reinterpret_cast<bf16*>(&vv);
                float pr = g * sm_pow[63 - r];
                #pragma unroll
                for (int j = 0; j < 8; ++j) vv_bf[j] = f2bf(bf2f(vv_bf[j]) * pr);
                *reinterpret_cast<uint4*>(sm_0 + r * 72 + col8) = vv;
                *reinterpret_cast<uint4*>(sm_1 + r * 72 + col8) = *reinterpret_cast<const uint4*>(Sr_src + r * 64 + col8);
            }
            __syncthreads();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fvh;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fs0, fs1;
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::load_matrix_sync(fvh, sm_0 + wr * 72 + kk, 72);
                wmma::load_matrix_sync(fs0, sm_1 + kk * 72 + wc, 72);
                wmma::load_matrix_sync(fs1, sm_1 + kk * 72 + wc + 16, 72);
                wmma::mma_sync(k0, fvh, fs0, k0); wmma::mma_sync(k1, fvh, fs1, k1);
            }
        }
        __syncthreads();
        wmma::store_matrix_sync(u.F + wr * 68 + wc, k0, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(u.F + wr * 68 + wc + 16, k1, 68, wmma::mem_row_major);
        __syncthreads();
        cw64_flush_f_to_global(u.F, dk + ((size_t)b * T + c0) * sDK + h * 64, sDK, row0, col8);
    }
}

// Exact per-head decay gradient dL/d(gamma_raw[h]) for chunkwise CHUNK=64, D=64 linear attention.
// Decomposes dL/dg = (A) intra-chunk + (B) S_fwd x chunk + (C) chunk x S_rev + (D) S_fwd x S_rev.
__global__ void cw64_d_gamma_k(const bf16* __restrict__ qf, int sQ,
                               const bf16* __restrict__ kf, int sK,
                               const bf16* __restrict__ v,  int sV,
                               const bf16* __restrict__ dO, int sO,
                               const bf16* __restrict__ S_fwd, const bf16* __restrict__ S_rev,
                               const float* __restrict__ log_gamma,
                               float* __restrict__ d_gamma,
                               int T, int H, int nC) {
    using namespace nvcuda;
    __shared__ __align__(16) bf16 sm_0[64 * 72];
    __shared__ __align__(16) bf16 sm_1[64 * 72];
    __shared__ __align__(16) bf16 sm_2[64 * 72];
    __shared__ __align__(16) float sm_F[64 * 68];
    __shared__ float sm_pow[64];
    __shared__ float sh_red[32];

    const int bh = blockIdx.x / nC, c = blockIdx.x % nC;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x, wid = tid >> 5;
    const int row0 = tid >> 3, col8 = (tid & 7) << 3, c0 = c * 64;
    const int wr = (wid >> 1) * 16, wc = (wid & 1) * 32;
    const float g = 1.0f / (1.0f + expf(-log_gamma[h]));
    const float gs = fmaxf(g, 1e-30f);
    if (tid < 64) sm_pow[tid] = (tid == 0) ? 1.0f : powf(gs, (float)tid);
    __syncthreads();

    float local_dg = 0.0f;

    // Term (A): intra-chunk sum_{r > j} (r - j) * g^(r-j-1) * (Q_r . K_j) * (dO_r . V_j)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r = row0 + pass * 32;
        const size_t tok = (size_t)b * T + (c0 + r);
        *reinterpret_cast<uint4*>(sm_0 + r * 72 + col8) = *reinterpret_cast<const uint4*>(qf + tok * sQ + h * 64 + col8);
        *reinterpret_cast<uint4*>(sm_1 + r * 72 + col8) = *reinterpret_cast<const uint4*>(kf + tok * sK + h * 64 + col8);
    }
    __syncthreads();
    {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> p0, p1;
        wmma::fill_fragment(p0, 0.0f); wmma::fill_fragment(p1, 0.0f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fq;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fk0, fk1;
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            wmma::load_matrix_sync(fq, sm_0 + wr * 72 + k, 72);
            wmma::load_matrix_sync(fk0, sm_1 + wc * 72 + k, 72);
            wmma::load_matrix_sync(fk1, sm_1 + (wc + 16) * 72 + k, 72);
            wmma::mma_sync(p0, fq, fk0, p0); wmma::mma_sync(p1, fq, fk1, p1);
        }
        wmma::store_matrix_sync(sm_F + wr * 68 + wc, p0, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(sm_F + wr * 68 + wc + 16, p1, 68, wmma::mem_row_major);
        __syncthreads();
    }
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r = row0 + pass * 32;
        uint4 m_u; bf16* m_bf = reinterpret_cast<bf16*>(&m_u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int col = col8 + j;
            m_bf[j] = (r > col) ? f2bf(sm_F[r * 68 + col] * (float)(r - col) * sm_pow[r - col - 1]) : f2bf(0.0f);
        }
        *reinterpret_cast<uint4*>(sm_2 + r * 72 + col8) = m_u;
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r = row0 + pass * 32;
        const size_t tok = (size_t)b * T + (c0 + r);
        *reinterpret_cast<uint4*>(sm_0 + r * 72 + col8) = *reinterpret_cast<const uint4*>(dO + tok * sO + h * 64 + col8);
        *reinterpret_cast<uint4*>(sm_1 + r * 72 + col8) = *reinterpret_cast<const uint4*>(v + tok * sV + h * 64 + col8);
    }
    __syncthreads();
    {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> p0, p1;
        wmma::fill_fragment(p0, 0.0f); wmma::fill_fragment(p1, 0.0f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fo;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fv0, fv1;
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            wmma::load_matrix_sync(fo, sm_0 + wr * 72 + k, 72);
            wmma::load_matrix_sync(fv0, sm_1 + wc * 72 + k, 72);
            wmma::load_matrix_sync(fv1, sm_1 + (wc + 16) * 72 + k, 72);
            wmma::mma_sync(p0, fo, fv0, p0); wmma::mma_sync(p1, fo, fv1, p1);
        }
        wmma::store_matrix_sync(sm_F + wr * 68 + wc, p0, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(sm_F + wr * 68 + wc + 16, p1, 68, wmma::mem_row_major);
        __syncthreads();
    }
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int r = row0 + pass * 32;
        uint4 m_u = *reinterpret_cast<const uint4*>(sm_2 + r * 72 + col8);
        const bf16* m_bf = reinterpret_cast<const bf16*>(&m_u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (r > col8 + j) local_dg += bf2f(m_bf[j]) * sm_F[r * 68 + col8 + j];
        }
    }
    __syncthreads();

    // Term (B): c > 0 -> sum_r (r+1)*g^r * dot((dO @ S_fwd^T)[r,:], q[r,:])
    if (c > 0) {
        const bf16* Sf_src = S_fwd + ((size_t)bh * nC + c) * 4096;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            const size_t tok = (size_t)b * T + (c0 + r);
            *reinterpret_cast<uint4*>(sm_2 + r * 72 + col8) = *reinterpret_cast<const uint4*>(Sf_src + r * 64 + col8);
            *reinterpret_cast<uint4*>(sm_1 + r * 72 + col8) = *reinterpret_cast<const uint4*>(qf + tok * sQ + h * 64 + col8);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> b0, b1;
        wmma::fill_fragment(b0, 0.0f); wmma::fill_fragment(b1, 0.0f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fo;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> fs0, fs1;
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            wmma::load_matrix_sync(fo, sm_0 + wr * 72 + k, 72);
            wmma::load_matrix_sync(fs0, sm_2 + wc * 72 + k, 72);
            wmma::load_matrix_sync(fs1, sm_2 + (wc + 16) * 72 + k, 72);
            wmma::mma_sync(b0, fo, fs0, b0); wmma::mma_sync(b1, fo, fs1, b1);
        }
        wmma::store_matrix_sync(sm_F + wr * 68 + wc, b0, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(sm_F + wr * 68 + wc + 16, b1, 68, wmma::mem_row_major);
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            const float w_r = (float)(r + 1) * sm_pow[r];
            uint4 q_u = *reinterpret_cast<const uint4*>(sm_1 + r * 72 + col8);
            const bf16* q_bf = reinterpret_cast<const bf16*>(&q_u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) local_dg += w_r * bf2f(q_bf[j]) * sm_F[r * 68 + col8 + j];
        }
        __syncthreads();
    }

    // Term (C): c < nC - 1 -> sum_j (63-j)*g^(63-j) * dot((V @ S_rev)[j,:], k[j,:])
    // Term (D): 0 < c < nC - 1 -> 64*g^64 * sum_{d,e} S_rev[d,e] * S_fwd[e,d]
    if (c < nC - 1) {
        const bf16* Sr_src = S_rev + ((size_t)bh * nC + c) * 4096;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            const size_t tok = (size_t)b * T + (c0 + r);
            *reinterpret_cast<uint4*>(sm_0 + r * 72 + col8) = *reinterpret_cast<const uint4*>(v + tok * sV + h * 64 + col8);
            *reinterpret_cast<uint4*>(sm_1 + r * 72 + col8) = *reinterpret_cast<const uint4*>(Sr_src + r * 64 + col8);
            *reinterpret_cast<uint4*>(sm_2 + r * 72 + col8) = *reinterpret_cast<const uint4*>(kf + tok * sK + h * 64 + col8);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0a, c1a;
        wmma::fill_fragment(c0a, 0.0f); wmma::fill_fragment(c1a, 0.0f);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> fv;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> fs0, fs1;
        #pragma unroll
        for (int k = 0; k < 64; k += 16) {
            wmma::load_matrix_sync(fv, sm_0 + wr * 72 + k, 72);
            wmma::load_matrix_sync(fs0, sm_1 + k * 72 + wc, 72);
            wmma::load_matrix_sync(fs1, sm_1 + k * 72 + wc + 16, 72);
            wmma::mma_sync(c0a, fv, fs0, c0a); wmma::mma_sync(c1a, fv, fs1, c1a);
        }
        wmma::store_matrix_sync(sm_F + wr * 68 + wc, c0a, 68, wmma::mem_row_major);
        wmma::store_matrix_sync(sm_F + wr * 68 + wc + 16, c1a, 68, wmma::mem_row_major);
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = row0 + pass * 32;
            const int rem = 63 - r;
            if (rem > 0) {
                const float w_j = (float)rem * sm_pow[rem];
                uint4 k_u = *reinterpret_cast<const uint4*>(sm_2 + r * 72 + col8);
                const bf16* k_bf = reinterpret_cast<const bf16*>(&k_u);
                #pragma unroll
                for (int j = 0; j < 8; ++j) local_dg += w_j * bf2f(k_bf[j]) * sm_F[r * 68 + col8 + j];
            }
        }
        if (c > 0) {
            __syncthreads();
            const bf16* Sf_src = S_fwd + ((size_t)bh * nC + c) * 4096;
            const float g64_coef = 64.0f * sm_pow[63] * g;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r = row0 + pass * 32;
                *reinterpret_cast<uint4*>(sm_0 + r * 72 + col8) = *reinterpret_cast<const uint4*>(Sf_src + r * 64 + col8);
            }
            __syncthreads();
            float pair_sum = 0.0f;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int d = row0 + pass * 32;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int e = col8 + j;
                    pair_sum += bf2f(sm_1[d * 72 + e]) * bf2f(sm_0[e * 72 + d]);
                }
            }
            local_dg += g64_coef * pair_sum;
        }
    }

    float block_dg = blk_sum(local_dg, sh_red);
    if (tid == 0) {
        float dg_raw = block_dg * g * (1.0f - g);
        if (isfinite(dg_raw) && dg_raw != 0.0f) atomicAdd(&d_gamma[h], dg_raw);
    }
}

static void maybe_set_cw64_attrs(cudaStream_t s) {
    static bool attrs_set = false;
    if (!attrs_set) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone) {
            cudaFuncSetAttribute(cw64_output_k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(cw64_bwd_out_k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(cw64_d_gamma_k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            attrs_set = true;
        }
    }
}

void launch_attn_fwd2(const bf16* qkv, const float* lg, const float* cs, const float* sn, bf16* out,
                      bf16* qf, bf16* kf, int B, int H, int T, int D, int C, cudaStream_t s,
                      bf16* cw_ws, size_t cw_ws_elems, bool rope_first) {
    int NT = B * T;
    float inv = rsqrtf((float)D);
    if (D == 64 && H == 16 && (C & 7) == 0 && ((((size_t)qkv | (size_t)qf | (size_t)kf | (size_t)cs | (size_t)sn) & 15) == 0)) {
        if (rope_first)
            feat64_u4_k<true><<<(NT + 3) / 4, 256, 0, s>>>(qkv, cs, sn, qf, kf, NT, T, C, inv);
        else
            feat64_u4_k<false><<<(NT + 3) / 4, 256, 0, s>>>(qkv, cs, sn, qf, kf, NT, T, C, inv);
    } else {
        feat_k<<<dim3(NT, H), D / 2, 0, s>>>(qkv, cs, sn, qf, kf, T, D, C, inv, rope_first ? 1 : 0);
    }
    CUDA_CHECK_LAST();

    const int nC = T >> 6;
    if (D == 64 && T >= 64 && (T & 63) == 0 && (C & 7) == 0 && cw_ws != nullptr &&
        cw_ws_elems >= (size_t)B * H * nC * 4096 &&
        ((((size_t)qkv | (size_t)qf | (size_t)kf | (size_t)out | (size_t)cw_ws) & 15) == 0)) {
        maybe_set_cw64_attrs(s);
        if (nC > 1) {
            cw64_chunk_state_bf16_k<<<B * H * (nC - 1), 256, 0, s>>>(qkv + 2 * C, 3 * C, kf, C, cw_ws, lg, T, H, nC);
            cw64_scan_states_k<<<B * H * 4, 128, 0, s>>>(cw_ws, nullptr, lg, B * H, H, nC);
        }
        cw64_output_k<<<B * H * nC, 256, 0, s>>>(qkv + 2 * C, 3 * C, kf, C, qf, C, cw_ws, out, C, lg, T, H, nC);
        CUDA_CHECK_LAST();
    } else {
        scan16(qkv + 2 * C, 3 * C, kf, C, qf, C, out, C, lg, 0, B, H, T, D, s);
    }
}

// Fused reverse backward scan (dv + dk simultaneously): loads (dO, qf, kf, v) once per 32-token chunk.
__global__ void attn_bwd_rev2_smem32_k(const bf16* __restrict__ dO, int sO,
                                         const bf16* __restrict__ qf, int sQ,
                                         const bf16* __restrict__ kf, int sK,
                                         const bf16* __restrict__ v,  int sV,
                                         bf16* __restrict__ dv, int sDV,
                                         bf16* __restrict__ dk, int sDK,
                                         const float* __restrict__ log_gamma,
                                         int T, int H) {
    __shared__ __align__(16) bf16 sm_dO[32 * 72];
    __shared__ __align__(16) bf16 sm_qf[32 * 72];
    __shared__ __align__(16) bf16 sm_kf[32 * 72];
    __shared__ __align__(16) bf16 sm_v [32 * 72];
    __shared__ __align__(16) bf16 sm_OV[32 * 72];
    __shared__ __align__(16) bf16 sm_OK[32 * 72];

    const int bh = blockIdx.x;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x;
    const int half = tid >> 8;     // 0 -> dv (warps 0..7), 1 -> dk (warps 8..15)
    const int w = (tid >> 5) & 7;
    const int t32 = tid & 31;
    const int u = w * 8 + (t32 >> 2);
    const int ws = (t32 & 3) * 16;
    const float g = 1.0f / (1.0f + expf(-log_gamma[h]));

    const int tid_h = tid & 255;
    const int lt = tid_h >> 3;
    const int ld8 = (tid_h & 7) << 3;

    const bf16* sm_A = half ? sm_qf : sm_dO;
    const bf16* sm_B = half ? sm_dO : sm_qf;
    const bf16* sm_C = half ? sm_v  : sm_kf;
    bf16*       sm_O = half ? sm_OK : sm_OV;

    float X[16] = {};

    for (int c0 = 0; c0 < T; c0 += 32) {
        const int clen = (T - c0 < 32) ? (T - c0) : 32;
        if (lt < clen) {
            const int t = T - 1 - (c0 + lt);
            const size_t tok = (size_t)b * T + t;
            if (half == 0) {
                *reinterpret_cast<uint4*>(sm_dO + lt * 72 + ld8) =
                    *reinterpret_cast<const uint4*>(dO + tok * sO + h * 64 + ld8);
                *reinterpret_cast<uint4*>(sm_qf + lt * 72 + ld8) =
                    *reinterpret_cast<const uint4*>(qf + tok * sQ + h * 64 + ld8);
            } else {
                *reinterpret_cast<uint4*>(sm_kf + lt * 72 + ld8) =
                    *reinterpret_cast<const uint4*>(kf + tok * sK + h * 64 + ld8);
                *reinterpret_cast<uint4*>(sm_v + lt * 72 + ld8) =
                    *reinterpret_cast<const uint4*>(v + tok * sV + h * 64 + ld8);
            }
        }
        __syncthreads();

        #pragma unroll 4
        for (int k = 0; k < clen; ++k) {
            const float a = bf2f(sm_A[k * 72 + u]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(sm_B + k * 72 + ws);
            const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(sm_C + k * 72 + ws);
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 bf = __bfloat1622float2(b2[j]);
                float2 cf = __bfloat1622float2(c2[j]);
                float x0 = g * X[j * 2 + 0] + a * bf.x;
                float x1 = g * X[j * 2 + 1] + a * bf.y;
                X[j * 2 + 0] = x0;
                X[j * 2 + 1] = x1;
                acc += x0 * cf.x + x1 * cf.y;
            }
            acc += __shfl_xor_sync(0xffffffff, acc, 1);
            acc += __shfl_xor_sync(0xffffffff, acc, 2);
            if ((t32 & 3) == 0) sm_O[k * 72 + u] = f2bf(acc);
        }
        __syncthreads();

        if (lt < clen) {
            const int t = T - 1 - (c0 + lt);
            const size_t tok = (size_t)b * T + t;
            if (half == 0) {
                *reinterpret_cast<uint4*>(dv + tok * sDV + h * 64 + ld8) =
                    *reinterpret_cast<const uint4*>(sm_OV + lt * 72 + ld8);
            } else {
                *reinterpret_cast<uint4*>(dk + tok * sDK + h * 64 + ld8) =
                    *reinterpret_cast<const uint4*>(sm_OK + lt * 72 + ld8);
            }
        }
        __syncthreads();
    }
}

// qf,kf must already hold this layer's features (left by launch_attn_fwd2)
void launch_attn_bwd2(const bf16* qkv, const float* lg, const float* cs, const float* sn,
                      const bf16* dO, bf16* dqkv, const bf16* qf, const bf16* kf,
                      int B, int H, int T, int D, int C, cudaStream_t s,
                      bf16* cw_ws, size_t cw_ws_elems,
                      bool rope_first, float* d_gamma, bool use_vec_bwd) {
    const bf16* v = qkv + 2 * C;
    const int nC = T >> 6;
    const size_t half_elems = (size_t)B * H * nC * 4096;
    if (D == 64 && T >= 64 && (T & 63) == 0 && (C & 7) == 0 && cw_ws != nullptr &&
        cw_ws_elems >= 2 * half_elems &&
        ((((size_t)dO | (size_t)qf | (size_t)kf | (size_t)qkv | (size_t)dqkv | (size_t)cw_ws) & 15) == 0)) {
        maybe_set_cw64_attrs(s);
        bf16* S_fwd = cw_ws;
        bf16* S_rev = cw_ws + half_elems;
        if (nC > 1) {
            cw64_bwd_states_k<<<B * H * nC, 256, 0, s>>>(qf, C, kf, C, v, 3 * C, dO, C, S_fwd, S_rev, lg, T, H, nC);
            cw64_scan_states_k<<<B * H * 2 * 4, 128, 0, s>>>(S_fwd, S_rev, lg, B * H, H, nC);
        }
        if (d_gamma != nullptr) {
            cw64_d_gamma_k<<<B * H * nC, 256, 0, s>>>(qf, C, kf, C, v, 3 * C, dO, C, S_fwd, S_rev, lg, d_gamma, T, H, nC);
        }
        cw64_bwd_out_k<<<B * H * nC, 256, 0, s>>>(qf, C, kf, C, v, 3 * C, dO, C, S_fwd, S_rev,
                                                   dqkv + 2 * C, 3 * C, dqkv + C, 3 * C, dqkv, 3 * C, lg, T, H, nC);
        CUDA_CHECK_LAST();
    } else {
        if (D == 64 && ((C) & 7) == 0 &&
            ((((size_t)dO | (size_t)qf | (size_t)kf | (size_t)qkv | (size_t)dqkv) & 15) == 0)) {
            attn_bwd_rev2_smem32_k<<<B * H, 512, 0, s>>>(
                dO, C, qf, C, kf, C, v, 3 * C, dqkv + 2 * C, 3 * C, dqkv + C, 3 * C, lg, T, H);
            CUDA_CHECK_LAST();
        } else {
            scan16(dO, C, qf, C, kf, C, dqkv + 2 * C, 3 * C, lg, 1, B, H, T, D, s);  // dv
            scan16(qf, C, dO, C, v, 3 * C, dqkv + C,   3 * C, lg, 1, B, H, T, D, s);  // dk (features)
        }
        scan16(kf, C, v, 3 * C, dO, C, dqkv,       3 * C, lg, 0, B, H, T, D, s);  // dq (features)
    }
    float inv = rsqrtf((float)D);
    int NT = B * T;
    if (use_vec_bwd && D == 64 && H == 16 && (C & 7) == 0 &&
        ((((size_t)qkv | (size_t)dqkv | (size_t)cs | (size_t)sn) & 15) == 0)) {
        if (rope_first)
            feat64_bwd_u4_k<true><<<(NT + 3) / 4, 256, 0, s>>>(qkv, cs, sn, dqkv, NT, T, C, inv);
        else
            feat64_bwd_u4_k<false><<<(NT + 3) / 4, 256, 0, s>>>(qkv, cs, sn, dqkv, NT, T, C, inv);
    } else if (D == 64 && H <= 16 && (C & 7) == 0 && ((((size_t)qkv | (size_t)dqkv) & 3) == 0) && ((((size_t)cs | (size_t)sn) & 7) == 0)) {
        if (rope_first)
            feat64_bwd_k<true><<<NT, H * 16, 0, s>>>(qkv, cs, sn, dqkv, T, C, inv);
        else
            feat64_bwd_k<false><<<NT, H * 16, 0, s>>>(qkv, cs, sn, dqkv, T, C, inv);
    } else {
        feat_bwd_k<<<dim3(NT, H), D / 2, 0, s>>>(qkv, cs, sn, dqkv, T, D, C, inv, rope_first ? 1 : 0);
    }
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// MoE (dense experts, top-2 gate mask).  y: [E][NT][C]
// ---------------------------------------------------------------------------
__global__ void moe_combine_fwd_k(const bf16* y, const bf16* x2, const int* idx, const float* gates,
                                  bf16* m, int NT, int C) {
    int t = blockIdx.x;
    int e0 = idx[2 * t], e1 = idx[2 * t + 1];
    float g0 = gates[2 * t], g1 = gates[2 * t + 1];
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float v = (x2 ? bf2f(x2[(size_t)t * C + i]) : 0.0f)
                + g0 * bf2f(y[((size_t)e0 * NT + t) * C + i])
                + g1 * bf2f(y[((size_t)e1 * NT + t) * C + i]);
        m[(size_t)t * C + i] = f2bf(v);
    }
}
void launch_moe_combine_fwd(const bf16* y, const bf16* x2, const int* idx, const float* gates,
                            bf16* m, int NT, int C, cudaStream_t s) {
    moe_combine_fwd_k<<<NT, 256, 0, s>>>(y, x2, idx, gates, m, NT, C);
    CUDA_CHECK_LAST();
}

__global__ void moe_combine_bwd_k(const bf16* dm, const bf16* y, const int* idx, const float* gates,
                                  bf16* dy, float* dg, int NT, int C, int E) {
    __shared__ float sh[32];
    int t = blockIdx.x;
    int e0 = idx[2 * t], e1 = idx[2 * t + 1];
    float g0 = gates[2 * t], g1 = gates[2 * t + 1];
    float d0 = 0.f, d1 = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        float dmv = bf2f(dm[(size_t)t * C + i]);
        for (int e = 0; e < E; ++e) {
            float val = (e == e0) ? g0 * dmv : ((e == e1) ? g1 * dmv : 0.f);
            dy[((size_t)e * NT + t) * C + i] = f2bf(val);
        }
        d0 += dmv * bf2f(y[((size_t)e0 * NT + t) * C + i]);
        d1 += dmv * bf2f(y[((size_t)e1 * NT + t) * C + i]);
    }
    d0 = blk_sum(d0, sh);
    d1 = blk_sum(d1, sh);
    if (threadIdx.x == 0) { dg[2 * t] = d0; dg[2 * t + 1] = d1; }
}
void launch_moe_combine_bwd(const bf16* dm, const bf16* y, const int* idx, const float* gates,
                            bf16* dy, float* dg, int NT, int C, int E, cudaStream_t s) {
    moe_combine_bwd_k<<<NT, 256, 0, s>>>(dm, y, idx, gates, dy, dg, NT, C, E);
    CUDA_CHECK_LAST();
}

// softmax -> top2 -> g_k = p_ik / (p_i0 + p_i1 + 1e-8); dg -> dlogits (E <= 16)
__global__ void router_bwd2_k(const float* probs, const int* idx, const float* dg, bf16* dlogits, int NT, int E) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= NT || E > 16) return;
    float p[16], dp[16] = {};
    int base = t * E;
    for (int e = 0; e < E; ++e) p[e] = probs[base + e];
    int i0 = idx[2 * t], i1 = idx[2 * t + 1];
    float s = p[i0] + p[i1] + 1e-8f, s2 = s * s;
    float d0 = dg[2 * t], d1 = dg[2 * t + 1];
    dp[i0] = (d0 - d1) * p[i1] / s2;
    dp[i1] = (d1 - d0) * p[i0] / s2;
    float dot = 0.f;
    for (int e = 0; e < E; ++e) dot += p[e] * dp[e];
    for (int e = 0; e < E; ++e) dlogits[base + e] = f2bf(p[e] * (dp[e] - dot));
}
void launch_router_bwd2(const float* probs, const int* idx, const float* dg, bf16* dlogits,
                        int NT, int E, cudaStream_t s) {
    router_bwd2_k<<<(NT + 255) / 256, 256, 0, s>>>(probs, idx, dg, dlogits, NT, E);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// Embedding backward (scatter-add) and misc
// ---------------------------------------------------------------------------
__global__ void emb_bwd_k(const int* ids, const bf16* dx, bf16* demb, int C) {
    int t = blockIdx.x;
    size_t dst = (size_t)ids[t] * C;
    for (int i = threadIdx.x; i < C; i += blockDim.x)
        atomicAdd(&demb[dst + i], dx[(size_t)t * C + i]);
}
__global__ void emb_bwd_u4_k(const int* __restrict__ ids, const bf16* __restrict__ dx,
                             bf16* __restrict__ demb, int C) {
    int t = blockIdx.x;
    size_t dst = (size_t)ids[t] * C;
    int col = threadIdx.x * 8;
    if (col >= C) return;
    uint4 u = *reinterpret_cast<const uint4*>(dx + (size_t)t * C + col);
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(&u);
    __nv_bfloat162* out = reinterpret_cast<__nv_bfloat162*>(demb + dst + col);
    #pragma unroll
    for (int j = 0; j < 4; ++j) atomicAdd(out + j, src[j]);
}
void launch_emb_bwd2(const int* ids, const bf16* dx, bf16* demb, int NT, int C, cudaStream_t s,
                     bool use_vec) {
    if (use_vec && (C & 7) == 0 && (C / 8) <= 1024 && ((((size_t)dx | (size_t)demb) & 15) == 0)) {
        emb_bwd_u4_k<<<NT, C / 8, 0, s>>>(ids, dx, demb, C);
    } else {
        emb_bwd_k<<<NT, 256, 0, s>>>(ids, dx, demb, C);
    }
    CUDA_CHECK_LAST();
}

__global__ void f32_to_bf16_k(const float* a, bf16* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = f2bf(a[i]);
}
void launch_f32_to_bf16(const float* a, bf16* b, int n, cudaStream_t s) {
    f32_to_bf16_k<<<(n + 255) / 256, 256, 0, s>>>(a, b, n);
    CUDA_CHECK_LAST();
}
