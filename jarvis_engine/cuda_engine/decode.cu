// =============================================================================
// decode.cu — Lightweight Native CUDA JT2B Inference & Sampling Engine
// =============================================================================
// - Fast JT2B mode: keeps 2-bit ternary weights & FP8 E4M3 emb/LM-head packed
//   on GPU with ZERO training/optimizer/grad/NVFP4/cuBLAS allocations (<400 MiB
//   total VRAM on E=4).
// - Uses learned lsf_vscale[l] and DeepSeek-V3 expert_biases[l, E] (defaults
//   1.0f / 0.0f when loading legacy .jt2b files lacking v2 scalars).
// - Runs ONLY Top-2 active experts per layer (zero host sync, skips inactive).
// - Retains fallback path when called on an initialized training engine.
// =============================================================================
#include "decode.h"
#include "cuda_engine.h"
#include "cublaslt_engine.h"
#include "runtime.h"
#include "full_engine.h"
#include "vram_formats.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <unordered_set>
#include <unordered_map>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <string>

__device__ __forceinline__ float d_bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 d_f2bf(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float d_elu1(float x) { return (x >= 0.0f) ? (x + 1.0f) : expf(x); }
__device__ __forceinline__ float d_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

namespace {

struct Jt2bLayer {
    uint8_t* qkv   = nullptr;
    uint8_t* out   = nullptr;
    uint8_t* w1    = nullptr;
    uint8_t* w2    = nullptr;
    float    a_qkv = 0.0f;
    float    a_out = 0.0f;
    float    a_w1  = 0.0f;
    float    a_w2  = 0.0f;
    __nv_bfloat16* norm1  = nullptr;
    __nv_bfloat16* norm2  = nullptr;
    __nv_bfloat16* router = nullptr;
    float*         gamma  = nullptr;
    float          lsf_vscale = 1.0f;
};

struct Jt2bState {
    int L = 0, C = 0, H = 0, D = 0, E = 0, hi = 0, V = 0, Vp = 0;
    float lsf_alpha_min = 0.1f;
    float lsf_alpha_max = 0.99f;
    int rope_period = 512;

    uint8_t*       emb_fp8       = nullptr;
    float          emb_scale     = 0.0f;
    __nv_bfloat16* final_norm    = nullptr;
    float*         expert_biases = nullptr; // [L, E]
    std::vector<Jt2bLayer> layers;

    bool initialized = false;
};

struct DecodeWorkspace {
    __nv_bfloat16* x          = nullptr; // [C]
    __nv_bfloat16* norm1_out  = nullptr; // [C]
    __nv_bfloat16* qkv_out    = nullptr; // [3C]
    __nv_bfloat16* q_rot      = nullptr; // [C]
    __nv_bfloat16* k_rot      = nullptr; // [C]
    __nv_bfloat16* v_raw      = nullptr; // [C]
    __nv_bfloat16* attn_out   = nullptr; // [C]
    __nv_bfloat16* x2         = nullptr; // [C]
    __nv_bfloat16* norm2_out  = nullptr; // [C]
    int*           topk_idx   = nullptr; // [2]
    float*         topk_gates = nullptr; // [2]
    __nv_bfloat16* h1_top2    = nullptr; // [2, hi]
    __nv_bfloat16* exp_out2   = nullptr; // [2, C]
    __nv_bfloat16* final_norm = nullptr; // [C]
    float*         logits     = nullptr; // [Vp]

    // O(1) recurrent states resident on GPU
    float* S_state = nullptr; // [L, H, D, D] FP32
    float* H_state = nullptr; // [L, C] FP32

    std::vector<float> host_logits;
    std::vector<float> sample_l;
    std::vector<int>   sample_cand;
    std::vector<float> sample_probs;
    std::vector<int>   recent_history;

    // Optional 50,304-bit (6,288-byte) token logit bitmask & CodeAct tag FSM
    std::vector<uint8_t> custom_bitmask;
    std::vector<uint8_t> fsm_bitmask;
    bool codeact_fsm_enabled = false;
    int  fsm_state = 0; // 0=OUTSIDE, 1=IN_THOUGHT, 2=IN_CODE

    int  alloc_L = 0, alloc_C = 0, alloc_H = 0, alloc_D = 0, alloc_hi = 0, alloc_Vp = 0;
    bool initialized = false;
};

static Jt2bState       g_jt2b;
static DecodeWorkspace dws;

static void upload_f32_to_bf16(__nv_bfloat16** dst, const float* src, size_t n) {
    if (*dst) { cudaFree(*dst); *dst = nullptr; }
    std::vector<__nv_bfloat16> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = __float2bfloat16_rn(src[i]);
    CUDA_CHECK(cudaMalloc(dst, n * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(*dst, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
}

static void upload_f32(float** dst, const float* src, size_t n) {
    if (*dst) { cudaFree(*dst); *dst = nullptr; }
    CUDA_CHECK(cudaMalloc(dst, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(*dst, src, n * sizeof(float), cudaMemcpyHostToDevice));
}

static void free_jt2b_state() {
    if (g_jt2b.emb_fp8)       { cudaFree(g_jt2b.emb_fp8); g_jt2b.emb_fp8 = nullptr; }
    if (g_jt2b.final_norm)    { cudaFree(g_jt2b.final_norm); g_jt2b.final_norm = nullptr; }
    if (g_jt2b.expert_biases) { cudaFree(g_jt2b.expert_biases); g_jt2b.expert_biases = nullptr; }
    for (auto& ly : g_jt2b.layers) {
        if (ly.qkv)    cudaFree(ly.qkv);
        if (ly.out)    cudaFree(ly.out);
        if (ly.w1)     cudaFree(ly.w1);
        if (ly.w2)     cudaFree(ly.w2);
        if (ly.norm1)  cudaFree(ly.norm1);
        if (ly.norm2)  cudaFree(ly.norm2);
        if (ly.router) cudaFree(ly.router);
        if (ly.gamma)  cudaFree(ly.gamma);
    }
    g_jt2b.layers.clear();
    g_jt2b = Jt2bState{};
}

// ---------------------------------------------------------------------------
// CUDA Kernels (Zero-cuBLAS fast packed inference path)
// ---------------------------------------------------------------------------

__global__ void emb_lookup_fp8_k(const uint8_t* __restrict__ emb_fp8, float scale,
                                 int tok_id, __nv_bfloat16* __restrict__ x, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < C) {
        uint8_t q = emb_fp8[(size_t)tok_id * C + i];
        float v = __half2float(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3)) * scale;
        x[i] = d_f2bf(v);
    }
}

__global__ void emb_lookup_i16_k(const int16_t* __restrict__ emb_i16,
                                 int tok_id, __nv_bfloat16* __restrict__ x, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < C) {
        x[i] = d_f2bf((float)emb_i16[(size_t)tok_id * C + i] * kInt16Scale);
    }
}

__global__ void rmsnorm_1d_k(const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ w,
                             __nv_bfloat16* __restrict__ y, int C, float eps) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    float sum_sq = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        float val = d_bf2f(x[i]);
        sum_sq += val * val;
    }
    sum_sq = d_warp_sum(sum_sq);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sdata[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < (blockDim.x >> 5)) ? sdata[lane] : 0.0f;
        val = d_warp_sum(val);
        if (lane == 0) sdata[0] = val;
    }
    __syncthreads();
    float rsqrt_val = rsqrtf(sdata[0] / (float)C + eps);
    for (int i = tid; i < C; i += blockDim.x) {
        y[i] = d_f2bf(d_bf2f(x[i]) * rsqrt_val * d_bf2f(w[i]));
    }
}

// Computes RoPE trig inline (zero table VRAM, matches build_rope_tables_kernel)
__global__ void split_qkv_rope_elu_inline_k(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int pos, int H, int D, int C, int T_period
) {
    int h = blockIdx.x;
    int d = threadIdx.x; // [0, D/2)
    if (h >= H || d >= D / 2) return;

    int base_h = h * D;
    float inv_sq_D = rsqrtf((float)D);
    float theta = 1.0f / powf(10000.0f, 2.0f * (float)d / (float)D);
    float angle = (float)(pos % T_period) * theta;
    float s, c;
    __sincosf(angle, &s, &c);

    float q0 = d_elu1(d_bf2f(qkv[base_h + d]));
    float q1 = d_elu1(d_bf2f(qkv[base_h + d + D / 2]));
    float k0 = d_elu1(d_bf2f(qkv[C + base_h + d]));
    float k1 = d_elu1(d_bf2f(qkv[C + base_h + d + D / 2]));
    v_out[base_h + d]         = qkv[2 * C + base_h + d];
    v_out[base_h + d + D / 2] = qkv[2 * C + base_h + d + D / 2];

    q_out[base_h + d]         = d_f2bf((q0 * c - q1 * s) * inv_sq_D);
    q_out[base_h + d + D / 2] = d_f2bf((q1 * c + q0 * s) * inv_sq_D);
    k_out[base_h + d]         = d_f2bf(k0 * c - k1 * s);
    k_out[base_h + d + D / 2] = d_f2bf(k1 * c + k0 * s);
}

__global__ void assoc_attn_step_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    float* __restrict__ S_layer,
    const float* __restrict__ log_gamma,
    __nv_bfloat16* __restrict__ out, int H, int D
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= H || d >= D) return;

    __shared__ float sh_k[64];
    __shared__ float sh_q[64];

    int base_h = h * D;
    sh_k[d] = d_bf2f(k[base_h + d]);
    sh_q[d] = d_bf2f(q[base_h + d]);
    float v_d = d_bf2f(v[base_h + d]);
    float gamma = 1.0f / (1.0f + expf(-log_gamma[h]));
    __syncthreads();

    float* S_row = S_layer + (size_t)h * D * D + d * D;
    float z_acc = 0.0f;
    #pragma unroll 8
    for (int j = 0; j < 64; ++j) {
        float S_val = gamma * S_row[j] + v_d * sh_k[j];
        S_row[j] = S_val;
        z_acc += S_val * sh_q[j];
    }
    out[base_h + d] = d_f2bf(z_acc);
}

__global__ void vec_add_k(__nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < C) a[i] = d_f2bf(d_bf2f(a[i]) + d_bf2f(b[i]));
}

// Fused Router GEMV + DeepSeek-V3 biased Top-2 gating (supports E in [2, 16], zero host sync)
__global__ void router_gemv_top2_k(
    const __nv_bfloat16* __restrict__ x,        // [C]
    const __nv_bfloat16* __restrict__ router_w, // [E, C]
    const float*         __restrict__ biases,   // [E] or nullptr
    int*                 __restrict__ topk_idx, // [2]
    float*               __restrict__ topk_gates,// [2]
    int C, int E
) {
    __shared__ float s_raw[16];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;

    for (int e = warp; e < E; e += n_warps) {
        const __nv_bfloat16* w = router_w + (size_t)e * C;
        float acc = 0.0f;
        for (int i = lane; i < C; i += 32)
            acc = fmaf(d_bf2f(x[i]), d_bf2f(w[i]), acc);
        acc = d_warp_sum(acc);
        if (lane == 0) s_raw[e] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float raw[16], biased[16];
        for (int e = 0; e < E; ++e) {
            raw[e] = s_raw[e];
            biased[e] = raw[e] + (biases ? biases[e] : 0.0f);
        }
        int i0 = 0;
        for (int e = 1; e < E; ++e) if (biased[e] > biased[i0]) i0 = e;
        int i1 = (i0 == 0) ? 1 : 0;
        for (int e = 0; e < E; ++e) if (e != i0 && biased[e] > biased[i1]) i1 = e;

        float mx2 = fmaxf(raw[i0], raw[i1]);
        float e0 = expf(raw[i0] - mx2);
        float e1 = expf(raw[i1] - mx2);
        float gsum = e0 + e1 + 1e-8f;
        topk_idx[0]   = i0;
        topk_idx[1]   = i1;
        topk_gates[0] = e0 / gsum;
        topk_gates[1] = e1 / gsum;
    }
}

__device__ __forceinline__ float dot_2bit_byte(uint8_t b, const float* __restrict__ sx) {
    uint32_t c0 = b & 3u;
    uint32_t c1 = (b >> 2) & 3u;
    uint32_t c2 = (b >> 4) & 3u;
    uint32_t c3 = (b >> 6) & 3u;
    float s0 = (float)((int)(c0 & 1u) - (int)(c0 >> 1));
    float s1 = (float)((int)(c1 & 1u) - (int)(c1 >> 1));
    float s2 = (float)((int)(c2 & 1u) - (int)(c2 >> 1));
    float s3 = (float)((int)(c3 & 1u) - (int)(c3 >> 1));
    return s0 * sx[0] + s1 * sx[1] + s2 * sx[2] + s3 * sx[3];
}

// Fast packed 2-bit ternary GEMV: 1 warp per output row, coalesced uint2/uint4 loads,
// shared-memory cached input vector x. Optionally indexes active expert via topk_idx[blockIdx.y].
// Encoding matches export_2bit.py: 0b00->0, 0b01->+1, 0b10->-1, 0b11->0.
template <bool FUSE_RELU2, bool USE_TOPK_X_SLOT>
__global__ void ternary_2bit_gemv_k(
    const uint8_t*       __restrict__ w_packed, // [E?, N, K/4]
    const __nv_bfloat16* __restrict__ x,        // [K] or [2, K]
    const int*           __restrict__ topk_idx, // [2] or nullptr
    float alpha,
    __nv_bfloat16*       __restrict__ out,      // [N] or [2, N]
    int N, int K
) {
    extern __shared__ float sh_x[];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int slot = topk_idx ? (int)blockIdx.y : 0;
    const int e    = topk_idx ? topk_idx[slot] : 0;

    const __nv_bfloat16* x_src = USE_TOPK_X_SLOT ? (x + (size_t)slot * K) : x;
    for (int i = tid; i < K; i += blockDim.x) sh_x[i] = d_bf2f(x_src[i]);
    __syncthreads();

    const int row = (int)blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;

    const int row_bytes = K >> 2;
    const uint8_t* w_row = w_packed + ((size_t)e * N + (size_t)row) * (size_t)row_bytes;
    float acc = 0.0f;

    if ((K & 511) == 0) {
        // K=2048 -> 1x uint4/lane, K=1024 -> 1x uint2/lane; handle K % 512 == 0 via uint4 loop (16B = 64 weights)
        const int n16 = row_bytes >> 4;
        const uint4* w16 = reinterpret_cast<const uint4*>(w_row);
        for (int i = lane; i < n16; i += 32) {
            uint4 u = w16[i];
            const uint8_t* bp = reinterpret_cast<const uint8_t*>(&u);
            const float* sx = sh_x + (i << 6);
            #pragma unroll
            for (int j = 0; j < 16; ++j) acc += dot_2bit_byte(bp[j], sx + (j << 2));
        }
    } else if ((K & 255) == 0) {
        const int n8 = row_bytes >> 3;
        const uint2* w8 = reinterpret_cast<const uint2*>(w_row);
        for (int i = lane; i < n8; i += 32) {
            uint2 u = w8[i];
            const uint8_t* bp = reinterpret_cast<const uint8_t*>(&u);
            const float* sx = sh_x + (i << 5);
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc += dot_2bit_byte(bp[j], sx + (j << 2));
        }
    } else {
        for (int i = lane; i < row_bytes; i += 32)
            acc += dot_2bit_byte(w_row[i], sh_x + (i << 2));
    }

    acc = d_warp_sum(acc);
    if (lane == 0) {
        float val = acc * alpha;
        if constexpr (FUSE_RELU2) {
            float p = fmaxf(0.0f, val);
            val = p * p;
        }
        out[(size_t)slot * N + (size_t)row] = d_f2bf(val);
    }
}

// Fast packed 2-bit ternary GEMV specialized for K=1024 (256B/row = 1x uint2/lane, zero loop overhead)
template <bool FUSE_RELU2, bool USE_TOPK_X_SLOT>
__global__ void ternary_2bit_gemv_k1024(
    const uint8_t*       __restrict__ w_packed,
    const __nv_bfloat16* __restrict__ x,
    const int*           __restrict__ topk_idx,
    float alpha,
    __nv_bfloat16*       __restrict__ out,
    int N
) {
    __shared__ float sh_x[1024];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int slot = topk_idx ? (int)blockIdx.y : 0;
    const int e    = topk_idx ? topk_idx[slot] : 0;

    const __nv_bfloat16* x_src = USE_TOPK_X_SLOT ? (x + (size_t)slot * 1024) : x;
    #pragma unroll
    for (int i = tid; i < 1024; i += 256) sh_x[i] = d_bf2f(x_src[i]);
    __syncthreads();

    const int row = (int)blockIdx.x * 8 + warp;
    if (row >= N) return;

    const uint2* w8 = reinterpret_cast<const uint2*>(w_packed + ((size_t)e * N + (size_t)row) * 256u);
    uint2 u = w8[lane];
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(&u);
    const float* sx = sh_x + (lane << 5);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc += dot_2bit_byte(bp[j], sx + (j << 2));
    acc = d_warp_sum(acc);
    if (lane == 0) {
        float val = acc * alpha;
        if constexpr (FUSE_RELU2) {
            float p = fmaxf(0.0f, val);
            val = p * p;
        }
        out[(size_t)slot * N + (size_t)row] = d_f2bf(val);
    }
}

// Fast packed 2-bit ternary GEMV specialized for K=2048 (512B/row = 1x uint4/lane, zero loop overhead)
template <bool FUSE_RELU2, bool USE_TOPK_X_SLOT>
__global__ void ternary_2bit_gemv_k2048(
    const uint8_t*       __restrict__ w_packed,
    const __nv_bfloat16* __restrict__ x,
    const int*           __restrict__ topk_idx,
    float alpha,
    __nv_bfloat16*       __restrict__ out,
    int N
) {
    __shared__ float sh_x[2048];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int slot = topk_idx ? (int)blockIdx.y : 0;
    const int e    = topk_idx ? topk_idx[slot] : 0;

    const __nv_bfloat16* x_src = USE_TOPK_X_SLOT ? (x + (size_t)slot * 2048) : x;
    #pragma unroll
    for (int i = tid; i < 2048; i += 256) sh_x[i] = d_bf2f(x_src[i]);
    __syncthreads();

    const int row = (int)blockIdx.x * 8 + warp;
    if (row >= N) return;

    const uint4* w16 = reinterpret_cast<const uint4*>(w_packed + ((size_t)e * N + (size_t)row) * 512u);
    uint4 u = w16[lane];
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(&u);
    const float* sx = sh_x + (lane << 6);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc += dot_2bit_byte(bp[j], sx + (j << 2));
    acc = d_warp_sum(acc);
    if (lane == 0) {
        float val = acc * alpha;
        if constexpr (FUSE_RELU2) {
            float p = fmaxf(0.0f, val);
            val = p * p;
        }
        out[(size_t)slot * N + (size_t)row] = d_f2bf(val);
    }
}

template <bool FUSE_RELU2, bool USE_TOPK_X_SLOT>
static void launch_ternary_2bit_gemv(
    const uint8_t* w_packed, const __nv_bfloat16* x, const int* topk_idx,
    float alpha, __nv_bfloat16* out, int N, int K, int grid_y, cudaStream_t s
) {
    dim3 grid((N + 7) / 8, grid_y);
    if (K == 1024) {
        ternary_2bit_gemv_k1024<FUSE_RELU2, USE_TOPK_X_SLOT><<<grid, 256, 0, s>>>(
            w_packed, x, topk_idx, alpha, out, N);
    } else if (K == 2048) {
        ternary_2bit_gemv_k2048<FUSE_RELU2, USE_TOPK_X_SLOT><<<grid, 256, 0, s>>>(
            w_packed, x, topk_idx, alpha, out, N);
    } else {
        ternary_2bit_gemv_k<FUSE_RELU2, USE_TOPK_X_SLOT><<<grid, 256, (size_t)K * sizeof(float), s>>>(
            w_packed, x, topk_idx, alpha, out, N, K);
    }
}

// Fast FP8 E4M3 LM-head GEMV: 1 warp per vocab row, coalesced uint4 loads (16 FP8/thread)
__global__ void emb_fp8_lm_head_gemv_k(
    const uint8_t*       __restrict__ emb_fp8, // [Vp, C]
    const __nv_bfloat16* __restrict__ x,       // [C]
    float emb_scale,
    float*               __restrict__ logits,  // [V]
    int V, int C
) {
    extern __shared__ float sh_x[];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int i = tid; i < C; i += blockDim.x) sh_x[i] = d_bf2f(x[i]);
    __syncthreads();

    const int row = (int)blockIdx.x * 8 + warp;
    if (row >= V) return;

    const uint8_t* w_row = emb_fp8 + (size_t)row * C;
    float acc = 0.0f;
    if ((C & 15) == 0 && (((size_t)w_row & 15) == 0)) {
        const int c16 = C >> 4;
        const uint4* w16 = reinterpret_cast<const uint4*>(w_row);
        for (int i = lane; i < c16; i += 32) {
            uint4 u = w16[i];
            const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&u);
            const float* sx = sh_x + (i << 4);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pairs[j], __NV_E4M3);
                float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                acc = fmaf(wf.x, sx[j * 2 + 0], acc);
                acc = fmaf(wf.y, sx[j * 2 + 1], acc);
            }
        }
    } else {
        for (int i = lane; i < C; i += 32) {
            float wf = __half2float(__nv_cvt_fp8_to_halfraw(w_row[i], __NV_E4M3));
            acc = fmaf(wf, sh_x[i], acc);
        }
    }
    acc = d_warp_sum(acc);
    if (lane == 0) logits[row] = acc * emb_scale;
}

// Fused Top-2 MoE combine + LSF step using learned lsf_vscale[l]
__global__ void lsf_step_combine_k(
    const __nv_bfloat16* __restrict__ exp_out2, // [2, C]
    const float*         __restrict__ gates2,   // [2]
    float*               __restrict__ H_layer,  // [C]
    __nv_bfloat16*       __restrict__ x,        // [C]
    int C, float a_min, float a_max, float vscale
) {
    __shared__ float s_mean[32];
    __shared__ float s_var[32];
    const int tid = threadIdx.x;
    const float g0 = gates2[0];
    const float g1 = gates2[1];

    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = tid; i < C; i += blockDim.x) {
        float m = d_bf2f(d_f2bf(g0 * d_bf2f(exp_out2[i]) + g1 * d_bf2f(exp_out2[C + i])));
        sum += m;
        sum_sq += m * m;
    }
    sum    = d_warp_sum(sum);
    sum_sq = d_warp_sum(sum_sq);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_mean[wid] = sum; s_var[wid] = sum_sq; }
    __syncthreads();
    if (wid == 0) {
        float m = (lane < (blockDim.x >> 5)) ? s_mean[lane] : 0.0f;
        float v = (lane < (blockDim.x >> 5)) ? s_var[lane]  : 0.0f;
        m = d_warp_sum(m);
        v = d_warp_sum(v);
        if (lane == 0) { s_mean[0] = m; s_var[0] = v; }
    }
    __syncthreads();

    float mean = s_mean[0] / (float)C;
    float variance = fmaxf(0.0f, (s_var[0] / (float)C) - (mean * mean));
    float alpha = a_min + (a_max - a_min) * (1.0f / (1.0f + expf(vscale * variance)));

    for (int i = tid; i < C; i += blockDim.x) {
        float m_val = d_bf2f(d_f2bf(g0 * d_bf2f(exp_out2[i]) + g1 * d_bf2f(exp_out2[C + i])));
        float h_new = alpha * H_layer[i] + (1.0f - alpha) * m_val;
        H_layer[i] = h_new;
        x[i] = d_f2bf(d_bf2f(x[i]) + h_new);
    }
}

__global__ void relu2_1d_k(__nv_bfloat16* x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float p = fmaxf(0.0f, d_bf2f(x[i]));
        x[i] = d_f2bf(p * p);
    }
}

// CodeAct GPT-2 token sequences & 6.28 KB (50,304-bit) FSM logit bitmask
// '<thought>'=[27,28895,29], '</thought>'=[3556,28895,29]
// '<code>'=[27,8189,29],     '</code>'=[3556,8189,29]
// '<observation>'=[27,672,3168,341,29], '</observation>'=[3556,672,3168,341,29]
static constexpr size_t kLogitBitmaskBytes = 6288; // 50,304 / 8

static inline bool ends_with_toks(const std::vector<int>& h, std::initializer_list<int> pat) {
    if (h.size() < pat.size()) return false;
    size_t off = h.size() - pat.size();
    size_t i = 0;
    for (int t : pat) {
        if (h[off + i++] != t) return false;
    }
    return true;
}

static inline bool is_open_lt(int t) {
    return t == 27 || t == 1279 || t == 6927 || t == 22039 || t == 28725 ||
           t == 29847 || t == 33490 || t == 38155 || t == 49778;
}

static inline bool is_close_prefix(int t) {
    return t == 3556 || t == 7359 || t == 12240 || t == 23984 || t == 25970 || t == 36475;
}

static inline void mask_bit_clear(std::vector<uint8_t>& m, int tok) {
    if (tok >= 0 && (size_t)(tok >> 3) < m.size())
        m[(size_t)(tok >> 3)] &= (uint8_t)~(1u << (tok & 7));
}

static void update_codeact_fsm_state(int tok) {
    if (!dws.codeact_fsm_enabled) return;
    const auto& h = dws.recent_history;
    (void)tok;
    if (h.size() < 3) return;
    int a = h[h.size() - 3], b = h[h.size() - 2], c = h[h.size() - 1];
    if (c == 29) {
        if (is_open_lt(a) && b == 28895) dws.fsm_state = 1;       // <thought>
        else if (is_close_prefix(a) && b == 28895) dws.fsm_state = 0; // </thought> (incl. '.</thought>')
        else if (is_open_lt(a) && b == 8189) dws.fsm_state = 2;   // <code>
        else if (is_close_prefix(a) && b == 8189) dws.fsm_state = 0;  // </code> (incl. '.</code')
    }
}

static const uint8_t* build_active_logit_bitmask(int V) {
    if (dws.custom_bitmask.empty() && !dws.codeact_fsm_enabled) return nullptr;
    if (dws.fsm_bitmask.size() != kLogitBitmaskBytes)
        dws.fsm_bitmask.assign(kLogitBitmaskBytes, 0xFF);
    else
        std::fill(dws.fsm_bitmask.begin(), dws.fsm_bitmask.end(), 0xFF);

    if (!dws.custom_bitmask.empty()) {
        size_t n = std::min(dws.custom_bitmask.size(), kLogitBitmaskBytes);
        for (size_t i = 0; i < n; ++i) dws.fsm_bitmask[i] &= dws.custom_bitmask[i];
    }

    if (dws.codeact_fsm_enabled) {
        const auto& h = dws.recent_history;
        size_t n = h.size();
        // Always prevent hallucinating <observation> / </observation>
        if (n >= 2 && h[n - 1] == 672 && (is_open_lt(h[n - 2]) || is_close_prefix(h[n - 2]))) {
            mask_bit_clear(dws.fsm_bitmask, 3168); // block "serv" after "<ob" or "</ob"
        }
        if (n >= 3 && h[n - 1] == 3168 && h[n - 2] == 672 && (is_open_lt(h[n - 3]) || is_close_prefix(h[n - 3]))) {
            mask_bit_clear(dws.fsm_bitmask, 341);  // block "ation"
        }
        if (n >= 1) {
            int last = h.back();
            if (dws.fsm_state == 0) {
                // OUTSIDE: forbid stray closing tags </thought>, </code>
                if (is_close_prefix(last)) {
                    mask_bit_clear(dws.fsm_bitmask, 28895);
                    mask_bit_clear(dws.fsm_bitmask, 8189);
                }
            } else if (dws.fsm_state == 1) {
                // IN_THOUGHT: forbid nested <thought>, premature <code>, stray </code>
                if (is_open_lt(last)) {
                    mask_bit_clear(dws.fsm_bitmask, 28895);
                    mask_bit_clear(dws.fsm_bitmask, 8189);
                } else if (is_close_prefix(last)) {
                    mask_bit_clear(dws.fsm_bitmask, 8189);
                }
            } else if (dws.fsm_state == 2) {
                // IN_CODE: forbid nested <code>, <thought>, stray </thought>
                if (is_open_lt(last)) {
                    mask_bit_clear(dws.fsm_bitmask, 8189);
                    mask_bit_clear(dws.fsm_bitmask, 28895);
                } else if (is_close_prefix(last)) {
                    mask_bit_clear(dws.fsm_bitmask, 28895);
                }
            }
        }
    }
    (void)V;
    return dws.fsm_bitmask.data();
}

static inline void apply_logit_bitmask(float* l, int V, const uint8_t* bitmask) {
    if (!bitmask) return;
    int any_allowed = 0;
    for (int i = 0; i < V; ++i) {
        if ((bitmask[i >> 3] >> (i & 7)) & 1u) { any_allowed = 1; break; }
    }
    if (!any_allowed) return; // fail-safe: never mask out entire vocabulary
    for (int i = 0; i < V; ++i) {
        if (!((bitmask[i >> 3] >> (i & 7)) & 1u)) l[i] = -1e30f;
    }
}

// ---------------------------------------------------------------------------
// Host sampling (temperature, top-k, top-p nucleus, frequency repetition penalty)
// ---------------------------------------------------------------------------
static int sample_token_stochastic(
    const float* raw_logits, int V,
    float temperature, float top_p, int top_k, float rep_penalty,
    const std::vector<int>& history,
    const uint8_t* bitmask = nullptr
) {
    if (temperature <= 0.001f) {
        int best_idx = 0;
        float best_val = -1e30f;
        bool has_hist = (rep_penalty > 1.0f && !history.empty());
        std::unordered_set<int> rec_set;
        if (has_hist) rec_set.insert(history.begin(), history.end());
        for (int i = 0; i < V; ++i) {
            if (bitmask && !((bitmask[i >> 3] >> (i & 7)) & 1u)) continue;
            float v = raw_logits[i];
            if (has_hist && rec_set.count(i)) v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
            if (v > best_val) { best_val = v; best_idx = i; }
        }
        return best_idx;
    }

    auto& l = dws.sample_l;
    l.assign(raw_logits, raw_logits + V);

    if (rep_penalty > 1.0f && !history.empty()) {
        std::unordered_map<int, int> counts;
        for (int t : history) counts[t]++;
        for (const auto& kv : counts) {
            int t = kv.first;
            if (t >= 0 && t < V) {
                float pen = std::pow(rep_penalty, (float)std::min(kv.second, 4));
                float v = l[t];
                l[t] = (v > 0.0f) ? (v / pen) : (v * pen);
            }
        }
        int last_tok = history.back();
        if (last_tok >= 0 && last_tok < V) l[last_tok] -= 2.0f;
    }

    float inv_temp = 1.0f / (temperature > 1e-5f ? temperature : 1e-5f);
    for (int i = 0; i < V; ++i) l[i] *= inv_temp;
    apply_logit_bitmask(l.data(), V, bitmask);

    int k = (top_k > 0 && top_k < V) ? top_k : V;
    auto& cand = dws.sample_cand;
    cand.resize(V);
    std::iota(cand.begin(), cand.end(), 0);
    if (k < V) {
        std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                         [&l](int a, int b) { return l[a] > l[b]; });
    }
    std::sort(cand.begin(), cand.begin() + k,
              [&l](int a, int b) { return l[a] > l[b]; });

    float max_logit = l[cand[0]];
    auto& probs = dws.sample_probs;
    probs.resize(k);
    float sum_p = 0.0f;
    for (int i = 0; i < k; ++i) {
        float p = std::exp(l[cand[i]] - max_logit);
        probs[i] = p;
        sum_p += p;
    }
    float inv_sum = 1.0f / (sum_p > 0.0f ? sum_p : 1.0f);
    for (int i = 0; i < k; ++i) probs[i] *= inv_sum;

    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        int p_cutoff = k;
        for (int i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum > top_p) { p_cutoff = i + 1; break; }
        }
        k = p_cutoff;
        probs.resize(k);
        float re_sum = 0.0f;
        for (int i = 0; i < k; ++i) re_sum += probs[i];
        float inv_re = 1.0f / (re_sum > 0.0f ? re_sum : 1.0f);
        for (int i = 0; i < k; ++i) probs[i] *= inv_re;
    }

    static std::mt19937 rng(1337);
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return cand[dist(rng)];
}

static void free_decode_workspace() {
    #define FD(p) do { if (p) { cudaFree(p); p = nullptr; } } while(0)
    FD(dws.x); FD(dws.norm1_out); FD(dws.qkv_out);
    FD(dws.q_rot); FD(dws.k_rot); FD(dws.v_raw); FD(dws.attn_out);
    FD(dws.x2); FD(dws.norm2_out);
    FD(dws.topk_idx); FD(dws.topk_gates);
    FD(dws.h1_top2); FD(dws.exp_out2);
    FD(dws.final_norm); FD(dws.logits);
    FD(dws.S_state); FD(dws.H_state);
    #undef FD
    dws.host_logits.clear();
    dws.sample_l.clear();
    dws.sample_cand.clear();
    dws.sample_probs.clear();
    dws.recent_history.clear();
    dws.alloc_L = dws.alloc_C = dws.alloc_H = dws.alloc_D = dws.alloc_hi = dws.alloc_Vp = 0;
    dws.initialized = false;
}

static void active_dims(int& L, int& C, int& H, int& D, int& E, int& hi, int& V, int& Vp,
                        float& a_min, float& a_max) {
    if (g_jt2b.initialized) {
        L = g_jt2b.L; C = g_jt2b.C; H = g_jt2b.H; D = g_jt2b.D;
        E = g_jt2b.E; hi = g_jt2b.hi; V = g_jt2b.V; Vp = g_jt2b.Vp;
        a_min = g_jt2b.lsf_alpha_min; a_max = g_jt2b.lsf_alpha_max;
    } else {
        auto& eng = get_engine();
        L = eng.cfg.n_layers ? eng.cfg.n_layers : 24;
        C = eng.cfg.d_model ? eng.cfg.d_model : 1024;
        H = eng.cfg.n_heads ? eng.cfg.n_heads : 16;
        D = eng.cfg.head_dim ? eng.cfg.head_dim : (C / H);
        E = eng.cfg.n_experts ? eng.cfg.n_experts : 4;
        hi = eng.cfg.expert_hidden ? eng.cfg.expert_hidden : 2048;
        V = eng.cfg.vocab_size ? eng.cfg.vocab_size : 50257;
        Vp = eng.cfg.vocab_padded ? eng.cfg.vocab_padded : 50304;
        a_min = eng.cfg.lsf_alpha_min; a_max = eng.cfg.lsf_alpha_max;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// JT2B Lightweight Loader API
// ---------------------------------------------------------------------------

void jt2b_init(int L, int C, int H, int E, int hi, int V, int Vp,
               float lsf_alpha_min, float lsf_alpha_max) {
    if (E < 2 || E > 16) throw std::invalid_argument("jt2b_init: E must be in [2, 16]");
    if (C <= 0 || H <= 0 || (C % H) != 0) throw std::invalid_argument("jt2b_init: invalid C/H");
    if (C / H != 64) throw std::invalid_argument("jt2b_init: head_dim D=64 required");

    free_decode_workspace();
    free_jt2b_state();

    g_jt2b.L = L; g_jt2b.C = C; g_jt2b.H = H; g_jt2b.D = C / H;
    g_jt2b.E = E; g_jt2b.hi = hi; g_jt2b.V = V; g_jt2b.Vp = Vp;
    g_jt2b.lsf_alpha_min = lsf_alpha_min;
    g_jt2b.lsf_alpha_max = lsf_alpha_max;
    g_jt2b.rope_period = 512;
    g_jt2b.layers.resize(L);

    // Default biases to zero (safe when loading legacy .jt2b without expert_biases)
    CUDA_CHECK(cudaMalloc(&g_jt2b.expert_biases, (size_t)L * E * sizeof(float)));
    CUDA_CHECK(cudaMemset(g_jt2b.expert_biases, 0, (size_t)L * E * sizeof(float)));
    g_jt2b.initialized = true;
}

void jt2b_load_emb_fp8(const uint8_t* data, size_t nbytes, float scale) {
    if (!g_jt2b.initialized) throw std::runtime_error("jt2b_load_emb_fp8: call jt2b_init first");
    const size_t need = (size_t)g_jt2b.Vp * g_jt2b.C;
    if (nbytes != need) throw std::invalid_argument("jt2b_load_emb_fp8: byte size mismatch");
    if (g_jt2b.emb_fp8) cudaFree(g_jt2b.emb_fp8);
    CUDA_CHECK(cudaMalloc(&g_jt2b.emb_fp8, nbytes));
    CUDA_CHECK(cudaMemcpy(g_jt2b.emb_fp8, data, nbytes, cudaMemcpyHostToDevice));
    g_jt2b.emb_scale = scale;
}

void jt2b_load_f32(const char* name, int layer, const float* data, size_t count) {
    if (!g_jt2b.initialized) throw std::runtime_error("jt2b_load_f32: call jt2b_init first");
    const int L = g_jt2b.L, C = g_jt2b.C, H = g_jt2b.H, E = g_jt2b.E;
    std::string nm(name);
    if (nm == "final_norm") {
        if (count != (size_t)C) throw std::invalid_argument("jt2b_load_f32 final_norm size mismatch");
        upload_f32_to_bf16(&g_jt2b.final_norm, data, count);
    } else if (nm == "expert_biases") {
        if (layer < 0) {
            if (count != (size_t)L * E) throw std::invalid_argument("jt2b_load_f32 expert_biases size mismatch");
            CUDA_CHECK(cudaMemcpy(g_jt2b.expert_biases, data, count * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            if (layer >= L || count != (size_t)E) throw std::invalid_argument("jt2b_load_f32 expert_biases layer/size mismatch");
            CUDA_CHECK(cudaMemcpy(g_jt2b.expert_biases + (size_t)layer * E, data, count * sizeof(float), cudaMemcpyHostToDevice));
        }
    } else {
        if (layer < 0 || layer >= L) throw std::invalid_argument("jt2b_load_f32: invalid layer");
        auto& ly = g_jt2b.layers[layer];
        if (nm == "norm1") {
            if (count != (size_t)C) throw std::invalid_argument("jt2b_load_f32 norm1 size mismatch");
            upload_f32_to_bf16(&ly.norm1, data, count);
        } else if (nm == "norm2") {
            if (count != (size_t)C) throw std::invalid_argument("jt2b_load_f32 norm2 size mismatch");
            upload_f32_to_bf16(&ly.norm2, data, count);
        } else if (nm == "router") {
            if (count != (size_t)E * C) throw std::invalid_argument("jt2b_load_f32 router size mismatch");
            upload_f32_to_bf16(&ly.router, data, count);
        } else if (nm == "gamma") {
            if (count != (size_t)H) throw std::invalid_argument("jt2b_load_f32 gamma size mismatch");
            upload_f32(&ly.gamma, data, count);
        } else if (nm == "lsf_vscale") {
            if (count != 1) throw std::invalid_argument("jt2b_load_f32 lsf_vscale size mismatch");
            ly.lsf_vscale = data[0];
        } else {
            throw std::invalid_argument("jt2b_load_f32: unknown tensor '" + nm + "'");
        }
    }
}

void jt2b_load_ternary_2bit(const char* kind, int layer, const uint8_t* packed, size_t nbytes, float alpha) {
    if (!g_jt2b.initialized) throw std::runtime_error("jt2b_load_ternary_2bit: call jt2b_init first");
    if (layer < 0 || layer >= g_jt2b.L) throw std::invalid_argument("jt2b_load_ternary_2bit: invalid layer");
    const size_t C = g_jt2b.C, E = g_jt2b.E, hi = g_jt2b.hi;
    auto& ly = g_jt2b.layers[layer];
    std::string k(kind);
    uint8_t** dst = nullptr;
    float* dst_a = nullptr;
    size_t need = 0;
    if (k == "qkv")      { dst = &ly.qkv; dst_a = &ly.a_qkv; need = (3 * C * C) / 4; }
    else if (k == "out") { dst = &ly.out; dst_a = &ly.a_out; need = (C * C) / 4; }
    else if (k == "w1")  { dst = &ly.w1;  dst_a = &ly.a_w1;  need = (E * hi * C) / 4; }
    else if (k == "w2")  { dst = &ly.w2;  dst_a = &ly.a_w2;  need = (E * C * hi) / 4; }
    else throw std::invalid_argument("jt2b_load_ternary_2bit: unknown kind '" + k + "'");
    if (nbytes != need) throw std::invalid_argument("jt2b_load_ternary_2bit: byte size mismatch for " + k);
    if (*dst) cudaFree(*dst);
    CUDA_CHECK(cudaMalloc(dst, nbytes));
    CUDA_CHECK(cudaMemcpy(*dst, packed, nbytes, cudaMemcpyHostToDevice));
    *dst_a = alpha;
}

bool jt2b_is_loaded() {
    if (!g_jt2b.initialized || !g_jt2b.emb_fp8 || !g_jt2b.final_norm) return false;
    for (const auto& ly : g_jt2b.layers) {
        if (!ly.qkv || !ly.out || !ly.w1 || !ly.w2 || !ly.norm1 || !ly.norm2 || !ly.router || !ly.gamma)
            return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Decode Lifecycle
// ---------------------------------------------------------------------------

void init_decode_engine() {
    int L, C, H, D, E, hi, V, Vp;
    float a_min, a_max;
    active_dims(L, C, H, D, E, hi, V, Vp, a_min, a_max);
    if (dws.initialized && dws.alloc_L == L && dws.alloc_C == C &&
        dws.alloc_H == H && dws.alloc_D == D && dws.alloc_hi == hi && dws.alloc_Vp == Vp) {
        return;
    }
    free_decode_workspace();

    CUDA_CHECK(cudaMalloc(&dws.x,          (size_t)C * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dws.norm1_out,  (size_t)C * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dws.qkv_out,    (size_t)3 * C * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dws.q_rot,      (size_t)C * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dws.k_rot,      (size_t)C * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dws.v_raw,      (size_t)C * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dws.attn_out,   (size_t)C * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dws.x2,         (size_t)C * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dws.norm2_out,  (size_t)C * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dws.topk_idx,   2 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&dws.topk_gates, 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dws.h1_top2,    (size_t)2 * hi * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dws.exp_out2,   (size_t)2 * C * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dws.final_norm, (size_t)C * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&dws.logits,     (size_t)Vp * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&dws.S_state, (size_t)L * H * D * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dws.H_state, (size_t)L * C * sizeof(float)));
    dws.host_logits.assign(Vp, 0.0f);
    dws.sample_l.reserve(V);
    dws.sample_cand.reserve(V);
    dws.sample_probs.reserve(256);

    dws.alloc_L = L; dws.alloc_C = C; dws.alloc_H = H; dws.alloc_D = D;
    dws.alloc_hi = hi; dws.alloc_Vp = Vp;
    dws.initialized = true;
    reset_decode_state();
    printf("[decode] Native CUDA inference engine initialized (mode=%s, Top-2 active experts).\n",
           g_jt2b.initialized ? "JT2B-packed" : "training-fallback");
}

void destroy_decode_engine() {
    free_decode_workspace();
    free_jt2b_state();
}

void reset_decode_state() {
    if (dws.S_state) cudaMemset(dws.S_state, 0, (size_t)dws.alloc_L * dws.alloc_H * dws.alloc_D * dws.alloc_D * sizeof(float));
    if (dws.H_state) cudaMemset(dws.H_state, 0, (size_t)dws.alloc_L * dws.alloc_C * sizeof(float));
    dws.recent_history.clear();
    dws.fsm_state = 0;
}

void set_logit_bitmask(const uint8_t* mask, size_t nbytes) {
    if (!mask || nbytes == 0) { dws.custom_bitmask.clear(); return; }
    if (nbytes > kLogitBitmaskBytes)
        throw std::invalid_argument("set_logit_bitmask: max 6288 bytes (50304 bits)");
    dws.custom_bitmask.assign(mask, mask + nbytes);
}

void clear_logit_bitmask() {
    dws.custom_bitmask.clear();
}

void set_codeact_fsm(bool enabled) {
    dws.codeact_fsm_enabled = enabled;
    dws.fsm_state = 0;
}

// ---------------------------------------------------------------------------
// Single Token Decode Step (Top-2 active experts only, learned vscale + biases)
// ---------------------------------------------------------------------------
int decode_step_native(int input_tok, int pos, float temperature, float top_p, int top_k,
                       float rep_penalty, bool update_recent) {
    if (!dws.initialized) init_decode_engine();
    cudaStream_t s = get_runtime().get_stream();

    int L, C, H, D, E, hi, V, Vp;
    float a_min, a_max;
    active_dims(L, C, H, D, E, hi, V, Vp, a_min, a_max);

    if (jt2b_is_loaded()) {
        // Fast zero-cuBLAS packed 2-bit ternary + FP8 E4M3 path
        emb_lookup_fp8_k<<<(C + 255) / 256, 256, 0, s>>>(
            g_jt2b.emb_fp8, g_jt2b.emb_scale, input_tok, dws.x, C);

        for (int l = 0; l < L; ++l) {
            const auto& ly = g_jt2b.layers[l];
            rmsnorm_1d_k<<<1, 256, 0, s>>>(dws.x, ly.norm1, dws.norm1_out, C, 1e-6f);

            launch_ternary_2bit_gemv<false, false>(
                ly.qkv, dws.norm1_out, nullptr, ly.a_qkv, dws.qkv_out, 3 * C, C, 1, s);

            split_qkv_rope_elu_inline_k<<<H, D / 2, 0, s>>>(
                dws.qkv_out, dws.q_rot, dws.k_rot, dws.v_raw, pos, H, D, C, g_jt2b.rope_period);

            float* S_layer = dws.S_state + (size_t)l * H * D * D;
            assoc_attn_step_k<<<H, D, 0, s>>>(
                dws.q_rot, dws.k_rot, dws.v_raw, S_layer, ly.gamma, dws.attn_out, H, D);

            launch_ternary_2bit_gemv<false, false>(
                ly.out, dws.attn_out, nullptr, ly.a_out, dws.x2, C, C, 1, s);

            vec_add_k<<<(C + 255) / 256, 256, 0, s>>>(dws.x, dws.x2, C);
            rmsnorm_1d_k<<<1, 256, 0, s>>>(dws.x, ly.norm2, dws.norm2_out, C, 1e-6f);

            router_gemv_top2_k<<<1, 256, 0, s>>>(
                dws.norm2_out, ly.router,
                g_jt2b.expert_biases ? (g_jt2b.expert_biases + (size_t)l * E) : nullptr,
                dws.topk_idx, dws.topk_gates, C, E);

            // Top-2 active experts only (grid.y = 2 skips inactive E-2 experts completely!)
            launch_ternary_2bit_gemv<true, false>(
                ly.w1, dws.norm2_out, dws.topk_idx, ly.a_w1, dws.h1_top2, hi, C, 2, s);
            launch_ternary_2bit_gemv<false, true>(
                ly.w2, dws.h1_top2, dws.topk_idx, ly.a_w2, dws.exp_out2, C, hi, 2, s);

            float* H_layer = dws.H_state + (size_t)l * C;
            lsf_step_combine_k<<<1, 256, 0, s>>>(
                dws.exp_out2, dws.topk_gates, H_layer, dws.x, C, a_min, a_max, ly.lsf_vscale);
        }

        rmsnorm_1d_k<<<1, 256, 0, s>>>(dws.x, g_jt2b.final_norm, dws.final_norm, C, 1e-6f);
        emb_fp8_lm_head_gemv_k<<<(V + 7) / 8, 256, (size_t)C * sizeof(float), s>>>(
            g_jt2b.emb_fp8, dws.final_norm, g_jt2b.emb_scale, dws.logits, V, C);
    } else {
        // Fallback path when called on an active training engine (no redundant w_bf16!)
        auto& eng = get_engine();
        if (eng.infer_only)
            throw std::runtime_error("[decode] JT2B weights are not loaded.");
        if (!eng.weights_quantized) eng.quantize_all_weights();
        auto& lt = get_cublaslt();
        cublasHandle_t cb = lt.handle;
        cublasSetStream(cb, s);
        float one_f = 1.0f, zero_f = 0.0f;
        const int T = eng.cfg.seq_len ? eng.cfg.seq_len : 512;

        emb_lookup_i16_k<<<(C + 255) / 256, 256, 0, s>>>(eng.params.tok_emb_wm.ptr, input_tok, dws.x, C);

        int h_idx[2] = {0, 1};
        for (int l = 0; l < L; ++l) {
            const float* a_l = eng.quant_alpha + (size_t)l * JarvisEngine::kAlphaStride;
            rmsnorm_1d_k<<<1, 256, 0, s>>>(dws.x, eng.params.norm1_w[l], dws.norm1_out, C, 1e-6f);

            launch_wfmt_ternary_quantize_ptr(eng.params.qkv_wm[l].ptr, a_l + 0, eng.ws.w_tmp_bf16, 3 * C * C, s);
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, 3 * C, 1, C,
                         &one_f, eng.ws.w_tmp_bf16, CUDA_R_16BF, C,
                         dws.norm1_out, CUDA_R_16BF, C,
                         &zero_f, dws.qkv_out, CUDA_R_16BF, 3 * C, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);

            split_qkv_rope_elu_inline_k<<<H, D / 2, 0, s>>>(
                dws.qkv_out, dws.q_rot, dws.k_rot, dws.v_raw, pos, H, D, C, T);
            assoc_attn_step_k<<<H, D, 0, s>>>(
                dws.q_rot, dws.k_rot, dws.v_raw,
                dws.S_state + (size_t)l * H * D * D, eng.params.gamma_raw[l], dws.attn_out, H, D);

            launch_wfmt_ternary_quantize_ptr(eng.params.out_wm[l].ptr, a_l + 1, eng.ws.w_tmp_bf16, C * C, s);
            cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, C, 1, C,
                         &one_f, eng.ws.w_tmp_bf16, CUDA_R_16BF, C,
                         dws.attn_out, CUDA_R_16BF, C,
                         &zero_f, dws.x2, CUDA_R_16BF, C, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);

            vec_add_k<<<(C + 255) / 256, 256, 0, s>>>(dws.x, dws.x2, C);
            rmsnorm_1d_k<<<1, 256, 0, s>>>(dws.x, eng.params.norm2_w[l], dws.norm2_out, C, 1e-6f);

            router_gemv_top2_k<<<1, 256, 0, s>>>(
                dws.norm2_out, eng.params.router_w[l],
                eng.ws.expert_biases ? (eng.ws.expert_biases + (size_t)l * E) : nullptr,
                dws.topk_idx, dws.topk_gates, C, E);

            CUDA_CHECK(cudaMemcpyAsync(h_idx, dws.topk_idx, 2 * sizeof(int), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            for (int k = 0; k < 2; ++k) {
                int e = h_idx[k];
                __nv_bfloat16* h1_k = dws.h1_top2 + (size_t)k * hi;
                launch_wfmt_ternary_quantize_ptr(
                    eng.params.exp_w1_wm[l].ptr + (size_t)e * hi * C, a_l + 2, eng.ws.w_tmp_bf16, hi * C, s);
                cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, hi, 1, C,
                             &one_f, eng.ws.w_tmp_bf16, CUDA_R_16BF, C,
                             dws.norm2_out, CUDA_R_16BF, C,
                             &zero_f, h1_k, CUDA_R_16BF, hi, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
                relu2_1d_k<<<(hi + 255) / 256, 256, 0, s>>>(h1_k, hi);
                launch_wfmt_ternary_quantize_ptr(
                    eng.params.exp_w2_wm[l].ptr + (size_t)e * C * hi, a_l + 3, eng.ws.w_tmp_bf16, C * hi, s);
                cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, C, 1, hi,
                             &one_f, eng.ws.w_tmp_bf16, CUDA_R_16BF, hi,
                             h1_k, CUDA_R_16BF, hi,
                             &zero_f, dws.exp_out2 + (size_t)k * C, CUDA_R_16BF, C, CUDA_R_32F, CUBLAS_GEMM_DEFAULT);
            }

            float vscale = 1.0f;
            CUDA_CHECK(cudaMemcpy(&vscale, eng.params.lsf_vscale[l], sizeof(float), cudaMemcpyDeviceToHost));
            lsf_step_combine_k<<<1, 256, 0, s>>>(
                dws.exp_out2, dws.topk_gates, dws.H_state + (size_t)l * C, dws.x, C, a_min, a_max, vscale);
        }

        rmsnorm_1d_k<<<1, 256, 0, s>>>(dws.x, eng.params.final_norm_w, dws.final_norm, C, 1e-6f);
        float emb_scale = 1.0f;
        CUDA_CHECK(cudaMemcpy(&emb_scale, lt.lm_w_inv, sizeof(float), cudaMemcpyDeviceToHost));
        emb_fp8_lm_head_gemv_k<<<(V + 7) / 8, 256, (size_t)C * sizeof(float), s>>>(
            lt.lm_w8, dws.final_norm, emb_scale, dws.logits, V, C);
    }

    CUDA_CHECK(cudaMemcpyAsync(dws.host_logits.data(), dws.logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));

    const uint8_t* active_mask = build_active_logit_bitmask(V);
    int next_tok = sample_token_stochastic(
        dws.host_logits.data(), V, temperature, top_p, top_k, rep_penalty, dws.recent_history, active_mask);
    if (update_recent) {
        dws.recent_history.push_back(next_tok);
        if (dws.recent_history.size() > 256)
            dws.recent_history.erase(dws.recent_history.begin());
        update_codeact_fsm_state(next_tok);
    }
    return next_tok;
}

std::vector<int> generate_native(
    const std::vector<int>& prompt,
    int max_new_tokens,
    float temperature,
    float top_p,
    int top_k,
    std::function<void(int)> token_callback,
    float rep_penalty,
    const std::vector<std::vector<int>>& stop_token_seqs
) {
    if (!dws.initialized) init_decode_engine();
    reset_decode_state();
    std::vector<int> generated;
    if (prompt.empty()) return generated;

    size_t prompt_start = prompt.size() > 256 ? prompt.size() - 256 : 0;
    dws.recent_history.assign(prompt.begin() + prompt_start, prompt.end());

    // Initialize FSM state from trailing prompt tags (e.g. after injecting </observation>)
    if (dws.codeact_fsm_enabled) {
        dws.fsm_state = 0;
        for (size_t i = 0; i + 3 <= dws.recent_history.size(); ++i) {
            int a = dws.recent_history[i], b = dws.recent_history[i + 1], c = dws.recent_history[i + 2];
            if (c == 29) {
                if (is_open_lt(a) && b == 28895) dws.fsm_state = 1;
                else if (is_close_prefix(a) && b == 28895) dws.fsm_state = 0;
                else if (is_open_lt(a) && b == 8189) dws.fsm_state = 2;
                else if (is_close_prefix(a) && b == 8189) dws.fsm_state = 0;
            }
        }
    }

    int cur_tok = prompt[0];
    for (size_t i = 0; i < prompt.size(); ++i) {
        bool is_last = (i == prompt.size() - 1);
        cur_tok = decode_step_native(prompt[i], (int)i, temperature, top_p, top_k, rep_penalty, is_last);
    }

    int pos = (int)prompt.size();
    for (int step = 0; step < max_new_tokens; ++step) {
        if (cur_tok == 50256) break;
        generated.push_back(cur_tok);
        if (token_callback) token_callback(cur_tok);

        // Stop immediately on exact closing tag sequence (e.g. </code> = [3556, 8189, 29])
        bool hit_stop = false;
        for (const auto& seq : stop_token_seqs) {
            if (!seq.empty() && generated.size() >= seq.size()) {
                if (std::equal(seq.begin(), seq.end(), generated.end() - seq.size())) {
                    hit_stop = true;
                    break;
                }
            }
        }
        if (hit_stop) break;

        cur_tok = decode_step_native(cur_tok, pos++, temperature, top_p, top_k, rep_penalty, true);
    }
    return generated;
}
