// =============================================================================
// vram_formats.cu — Low-Bit / Low-Memory Format Kernels (ab_runs/vram_formats)
// =============================================================================
#include "vram_formats.h"
#include "vram_codebooks.h"
#include "cuda_engine.h"
#include <cuda_fp8.h>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

// ---------------------------------------------------------------------------
// Constant memory codebooks (exact IEEE 754 floats from vram_codebooks.h)
// ---------------------------------------------------------------------------
__constant__ float c_dyn8_signed[256];
__constant__ float c_dyn8_unsigned[256];
__constant__ float c_dyn4_signed[16];
__constant__ float c_lin4_unsigned[16];

static bool g_codebooks_inited = false;

void init_vram_format_codebooks() {
    if (g_codebooks_inited) return;
    CUDA_CHECK(cudaMemcpyToSymbol(c_dyn8_signed,   kDyn8SignedHost,   sizeof(kDyn8SignedHost)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_dyn8_unsigned, kDyn8UnsignedHost, sizeof(kDyn8UnsignedHost)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_dyn4_signed,   kDyn4SignedHost,   sizeof(kDyn4SignedHost)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_lin4_unsigned, kLin4UnsignedHost, sizeof(kLin4UnsignedHost)));
    g_codebooks_inited = true;
}

// ---------------------------------------------------------------------------
// Env parsing
// ---------------------------------------------------------------------------
static std::string getenv_lower(const char* name, const char* def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return std::string(def);
    std::string s(v);
    for (char& ch : s) if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
    return s;
}

const char* opt_fmt_name(OptFmt f) {
    switch (f) {
        case OPT_FP32:        return "fp32";
        case OPT_INT8_BLK256: return "int8_blk256";
        case OPT_INT4_BLK128: return "int4_blk128";
        case OPT_LION8:       return "lion8";
    }
    return "unknown";
}
const char* weight_fmt_name(WeightFmt f) {
    switch (f) {
        case WFMT_FP32:     return "fp32";
        case WFMT_BF16_SR:  return "bf16_sr";
        case WFMT_SPLIT24:  return "split24";
        case WFMT_INT16_SR: return "int16_sr";
    }
    return "unknown";
}
const char* grad_fmt_name(GradFmt f) {
    switch (f) {
        case GFMT_BF16:         return "bf16";
        case GFMT_FP8_E5M2:     return "fp8_e5m2";
        case GFMT_FP8_BLK16:    return "fp8_blk16";
        case GFMT_LAYER_STREAM: return "layer_stream";
    }
    return "unknown";
}

VramFormatConfig parse_vram_format_env() {
    VramFormatConfig c;
    auto so = getenv_lower("JARVIS_OPT_FMT", "fp32");
    if (so == "fp32")             c.opt_fmt = OPT_FP32;
    else if (so == "int8_blk256") c.opt_fmt = OPT_INT8_BLK256;
    else if (so == "int4_blk128") c.opt_fmt = OPT_INT4_BLK128;
    else if (so == "lion8")       c.opt_fmt = OPT_LION8;
    else throw std::invalid_argument("Unknown JARVIS_OPT_FMT: " + so);

    auto sw = getenv_lower("JARVIS_WEIGHT_FMT", "fp32");
    if (sw == "fp32")          c.weight_fmt = WFMT_FP32;
    else if (sw == "bf16_sr")  c.weight_fmt = WFMT_BF16_SR;
    else if (sw == "split24")  c.weight_fmt = WFMT_SPLIT24;
    else if (sw == "int16_sr") c.weight_fmt = WFMT_INT16_SR;
    else throw std::invalid_argument("Unknown JARVIS_WEIGHT_FMT: " + sw);

    auto sg = getenv_lower("JARVIS_GRAD_FMT", "bf16");
    if (sg == "bf16")              c.grad_fmt = GFMT_BF16;
    else if (sg == "fp8_e5m2")     c.grad_fmt = GFMT_FP8_E5M2;
    else if (sg == "fp8_blk16")    c.grad_fmt = GFMT_FP8_BLK16;
    else if (sg == "layer_stream") c.grad_fmt = GFMT_LAYER_STREAM;
    else throw std::invalid_argument("Unknown JARVIS_GRAD_FMT: " + sg);

    return c;
}

// ---------------------------------------------------------------------------
// Philox-4x32-10 stateless PRNG (Salmon et al. SC'11 / Random123)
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

__global__ void philox_test_vec_kernel(uint32_t* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint4 r = philox4x32_10(make_uint4(0, 0, 0, 0), make_uint2(0, 0));
        out[0] = r.x; out[1] = r.y; out[2] = r.z; out[3] = r.w;
    }
}

void launch_philox_test_vec(uint32_t out4[4], cudaStream_t s) {
    uint32_t* d = nullptr;
    CUDA_CHECK(cudaMalloc(&d, 4 * sizeof(uint32_t)));
    philox_test_vec_kernel<<<1, 32, 0, s>>>(d);
    CUDA_CHECK(cudaMemcpyAsync(out4, d, 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaFree(d);
}

// ---------------------------------------------------------------------------
// Weight format encode / decode device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ bf16 f32_to_bf16_sr(float x, uint16_t r16) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return __ushort_as_bfloat16((uint16_t)(u >> 16));
    }
    // Sign-magnitude addition of uniform 16-bit dither followed by TRUNCATION (>> 16)
    // yields unbiased stochastic rounding: E[SR(x)] = x for all finite values.
    uint32_t res = u + (uint32_t)r16;
    if ((res & 0x7F800000u) == 0x7F800000u) {
        res = 0x7F7F0000u | (u & 0x80000000u);
    }
    return __ushort_as_bfloat16((uint16_t)(res >> 16));
}

__device__ __forceinline__ void f32_to_split24(float x, bf16& hi_out, uint8_t& lo_out) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) != 0x7F800000u) {
        uint32_t rb = 0x7Fu + ((u >> 8) & 1u); // round-to-nearest-even at bit 8
        uint32_t r = u + rb;
        if ((r & 0x7F800000u) == 0x7F800000u) {
            r = 0x7F7FFF00u | (u & 0x80000000u);
        }
        u = r;
    }
    hi_out = __ushort_as_bfloat16((uint16_t)(u >> 16));
    lo_out = (uint8_t)((u >> 8) & 0xFFu);
}

__device__ __forceinline__ float split24_to_f32(bf16 hi, uint8_t lo) {
    uint32_t u = ((uint32_t)__bfloat16_as_ushort(hi) << 16) | ((uint32_t)lo << 8);
    return __uint_as_float(u);
}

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

__device__ __forceinline__ float wfmt_load_1(int wfmt, const void* ptr, const uint8_t* lo, int i) {
    if (wfmt == WFMT_FP32)     return reinterpret_cast<const float*>(ptr)[i];
    if (wfmt == WFMT_BF16_SR)  return __bfloat162float(reinterpret_cast<const bf16*>(ptr)[i]);
    if (wfmt == WFMT_SPLIT24)  return split24_to_f32(reinterpret_cast<const bf16*>(ptr)[i], lo[i]);
    return (float)reinterpret_cast<const int16_t*>(ptr)[i] * kInt16Scale;
}

__device__ __forceinline__ void wfmt_store_1_sr(int wfmt, void* ptr, uint8_t* lo, int i, float v, uint16_t r16) {
    if (wfmt == WFMT_FP32) {
        reinterpret_cast<float*>(ptr)[i] = v;
    } else if (wfmt == WFMT_BF16_SR) {
        reinterpret_cast<bf16*>(ptr)[i] = f32_to_bf16_sr(v, r16);
    } else if (wfmt == WFMT_SPLIT24) {
        bf16 h; uint8_t l;
        f32_to_split24(v, h, l);
        reinterpret_cast<bf16*>(ptr)[i] = h;
        lo[i] = l;
    } else {
        reinterpret_cast<int16_t*>(ptr)[i] = f32_to_int16_sr(v, r16);
    }
}

__device__ __forceinline__ void wfmt_load_8(int wfmt, const void* ptr, const uint8_t* lo, int base, float out[8]) {
    if (wfmt == WFMT_FP32) {
        float4 a = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ptr) + base);
        float4 b = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ptr) + base + 4);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else if (wfmt == WFMT_BF16_SR) {
        uint4 u = *reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(ptr) + base);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
        float2 f2 = __bfloat1622float2(b[2]), f3 = __bfloat1622float2(b[3]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    } else if (wfmt == WFMT_SPLIT24) {
        uint4 uh = *reinterpret_cast<const uint4*>(reinterpret_cast<const bf16*>(ptr) + base);
        uint2 ul = *reinterpret_cast<const uint2*>(lo + base);
        const uint16_t* hh = reinterpret_cast<const uint16_t*>(&uh);
        const uint8_t*  ll = reinterpret_cast<const uint8_t*>(&ul);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            out[j] = __uint_as_float(((uint32_t)hh[j] << 16) | ((uint32_t)ll[j] << 8));
    } else {
        uint4 u = *reinterpret_cast<const uint4*>(reinterpret_cast<const int16_t*>(ptr) + base);
        const int16_t* qi = reinterpret_cast<const int16_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = (float)qi[j] * kInt16Scale;
    }
}

__device__ __forceinline__ void wfmt_store_8_sr(int wfmt, void* ptr, uint8_t* lo, int base,
                                                const float in[8], const uint16_t r[8]) {
    if (wfmt == WFMT_FP32) {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(ptr) + base)     = make_float4(in[0], in[1], in[2], in[3]);
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(ptr) + base + 4) = make_float4(in[4], in[5], in[6], in[7]);
    } else if (wfmt == WFMT_BF16_SR) {
        uint4 u;
        uint16_t* dst = reinterpret_cast<uint16_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = __bfloat16_as_ushort(f32_to_bf16_sr(in[j], r[j]));
        *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(ptr) + base) = u;
    } else if (wfmt == WFMT_SPLIT24) {
        uint4 uh; uint2 ul;
        bf16* hh = reinterpret_cast<bf16*>(&uh);
        uint8_t* ll = reinterpret_cast<uint8_t*>(&ul);
        #pragma unroll
        for (int j = 0; j < 8; ++j) f32_to_split24(in[j], hh[j], ll[j]);
        *reinterpret_cast<uint4*>(reinterpret_cast<bf16*>(ptr) + base) = uh;
        *reinterpret_cast<uint2*>(lo + base) = ul;
    } else {
        uint4 u;
        int16_t* dst = reinterpret_cast<int16_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = f32_to_int16_sr(in[j], r[j]);
        *reinterpret_cast<uint4*>(reinterpret_cast<int16_t*>(ptr) + base) = u;
    }
}

__device__ __forceinline__ void wfmt_load_4(int wfmt, const void* ptr, const uint8_t* lo, int base, float out[4]) {
    if (wfmt == WFMT_FP32) {
        float4 a = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ptr) + base);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    } else if (wfmt == WFMT_BF16_SR) {
        uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const bf16*>(ptr) + base);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    } else if (wfmt == WFMT_SPLIT24) {
        uint2 uh = *reinterpret_cast<const uint2*>(reinterpret_cast<const bf16*>(ptr) + base);
        uint32_t ul = *reinterpret_cast<const uint32_t*>(lo + base);
        const uint16_t* hh = reinterpret_cast<const uint16_t*>(&uh);
        const uint8_t*  ll = reinterpret_cast<const uint8_t*>(&ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            out[j] = __uint_as_float(((uint32_t)hh[j] << 16) | ((uint32_t)ll[j] << 8));
    } else {
        uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const int16_t*>(ptr) + base);
        const int16_t* qi = reinterpret_cast<const int16_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = (float)qi[j] * kInt16Scale;
    }
}

__device__ __forceinline__ void wfmt_store_4_sr(int wfmt, void* ptr, uint8_t* lo, int base,
                                                const float in[4], const uint16_t r[4]) {
    if (wfmt == WFMT_FP32) {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(ptr) + base) = make_float4(in[0], in[1], in[2], in[3]);
    } else if (wfmt == WFMT_BF16_SR) {
        uint2 u;
        uint16_t* dst = reinterpret_cast<uint16_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) dst[j] = __bfloat16_as_ushort(f32_to_bf16_sr(in[j], r[j]));
        *reinterpret_cast<uint2*>(reinterpret_cast<bf16*>(ptr) + base) = u;
    } else if (wfmt == WFMT_SPLIT24) {
        uint2 uh; uint32_t ul;
        bf16* hh = reinterpret_cast<bf16*>(&uh);
        uint8_t* ll = reinterpret_cast<uint8_t*>(&ul);
        #pragma unroll
        for (int j = 0; j < 4; ++j) f32_to_split24(in[j], hh[j], ll[j]);
        *reinterpret_cast<uint2*>(reinterpret_cast<bf16*>(ptr) + base) = uh;
        *reinterpret_cast<uint32_t*>(lo + base) = ul;
    } else {
        uint2 u;
        int16_t* dst = reinterpret_cast<int16_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) dst[j] = f32_to_int16_sr(in[j], r[j]);
        *reinterpret_cast<uint2*>(reinterpret_cast<int16_t*>(ptr) + base) = u;
    }
}

// ---------------------------------------------------------------------------
// Low-bit gradient decode helpers (E5M2 / VEC16_UE4M3)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fp8_e5m2_to_f32(uint8_t q) {
    return __half2float(__nv_cvt_fp8_to_halfraw(q, __NV_E5M2));
}
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t q) {
    return __half2float(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3));
}

__device__ __forceinline__ void gfmt_load_8(
    int gfmt, const bf16* grad_bf16,
    const uint8_t* lb_data, const uint8_t* lb_sf, const float* lb_amax,
    int base, float out[8]
) {
    if (gfmt == GFMT_BF16 || gfmt == GFMT_LAYER_STREAM) {
        uint4 u = *reinterpret_cast<const uint4*>(grad_bf16 + base);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
        float2 f2 = __bfloat1622float2(b[2]), f3 = __bfloat1622float2(b[3]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    } else if (gfmt == GFMT_FP8_E5M2) {
        float sc = (*lb_amax) * (1.0f / 57344.0f);
        uint2 u = *reinterpret_cast<const uint2*>(lb_data + base);
        const uint8_t* q = reinterpret_cast<const uint8_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = fp8_e5m2_to_f32(q[j]) * sc;
    } else {
        // GFMT_FP8_BLK16 (VEC16_UE4M3), base is always a multiple of 8 so all 8 elems share one 16-elem block!
        float g_sc = (*lb_amax) * (1.0f / (448.0f * 448.0f));
        float b_sc = fp8_e4m3_to_f32(lb_sf[base >> 4]) * g_sc;
        uint2 u = *reinterpret_cast<const uint2*>(lb_data + base);
        const uint8_t* q = reinterpret_cast<const uint8_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = fp8_e4m3_to_f32(q[j]) * b_sc;
    }
}

__device__ __forceinline__ void gfmt_load_4(
    int gfmt, const bf16* grad_bf16,
    const uint8_t* lb_data, const uint8_t* lb_sf, const float* lb_amax,
    int base, float out[4]
) {
    if (gfmt == GFMT_BF16 || gfmt == GFMT_LAYER_STREAM) {
        uint2 u = *reinterpret_cast<const uint2*>(grad_bf16 + base);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    } else if (gfmt == GFMT_FP8_E5M2) {
        float sc = (*lb_amax) * (1.0f / 57344.0f);
        uint32_t u = *reinterpret_cast<const uint32_t*>(lb_data + base);
        const uint8_t* q = reinterpret_cast<const uint8_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = fp8_e5m2_to_f32(q[j]) * sc;
    } else {
        float g_sc = (*lb_amax) * (1.0f / (448.0f * 448.0f));
        float b_sc = fp8_e4m3_to_f32(lb_sf[base >> 4]) * g_sc;
        uint32_t u = *reinterpret_cast<const uint32_t*>(lb_data + base);
        const uint8_t* q = reinterpret_cast<const uint8_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = fp8_e4m3_to_f32(q[j]) * b_sc;
    }
}

// ---------------------------------------------------------------------------
// Allocations / Free
// ---------------------------------------------------------------------------
size_t alloc_weight_master(WeightMasterBuf& w, WeightFmt fmt, size_t n, bf16* alias_if_possible) {
    w = WeightMasterBuf{};
    w.fmt = fmt;
    w.n = n;
    if (fmt == WFMT_FP32) {
        size_t b = n * sizeof(float);
        CUDA_CHECK(cudaMalloc(&w.ptr, b));
        CUDA_CHECK(cudaMemset(w.ptr, 0, b));
        return b;
    }
    if (fmt == WFMT_BF16_SR) {
        if (alias_if_possible) {
            w.ptr = alias_if_possible;
            w.aliased_bf16 = true;
            return 0;
        }
        size_t b = n * sizeof(bf16);
        CUDA_CHECK(cudaMalloc(&w.ptr, b));
        CUDA_CHECK(cudaMemset(w.ptr, 0, b));
        return b;
    }
    if (fmt == WFMT_SPLIT24) {
        size_t bh = n * sizeof(bf16);
        size_t bl = n * sizeof(uint8_t);
        size_t alloc_b = bl;
        if (alias_if_possible) {
            w.ptr = alias_if_possible;
            w.aliased_bf16 = true;
        } else {
            CUDA_CHECK(cudaMalloc(&w.ptr, bh));
            CUDA_CHECK(cudaMemset(w.ptr, 0, bh));
            alloc_b += bh;
        }
        CUDA_CHECK(cudaMalloc(&w.lo, bl));
        CUDA_CHECK(cudaMemset(w.lo, 0, bl));
        return alloc_b;
    }
    // WFMT_INT16_SR
    size_t b = n * sizeof(int16_t);
    CUDA_CHECK(cudaMalloc(&w.ptr, b));
    CUDA_CHECK(cudaMemset(w.ptr, 0, b));
    return b;
}

void free_weight_master(WeightMasterBuf& w) {
    if (w.ptr && !w.aliased_bf16) cudaFree(w.ptr);
    if (w.lo) cudaFree(w.lo);
    w = WeightMasterBuf{};
}

__global__ void upload_fp32_to_wfmt_kernel(const float* __restrict__ src, int wfmt,
                                           void* __restrict__ ptr, uint8_t* __restrict__ lo, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = src[i];
    if (wfmt == WFMT_FP32) {
        reinterpret_cast<float*>(ptr)[i] = v;
    } else if (wfmt == WFMT_BF16_SR) {
        reinterpret_cast<bf16*>(ptr)[i] = __float2bfloat16_rn(v);
    } else if (wfmt == WFMT_SPLIT24) {
        bf16 h; uint8_t l;
        f32_to_split24(v, h, l);
        reinterpret_cast<bf16*>(ptr)[i] = h;
        lo[i] = l;
    } else {
        float c = fminf(kInt16MaxVal, fmaxf(-kInt16MaxVal, v));
        int qi = __float2int_rn(c * kInt16InvS);
        if (qi > 32767) qi = 32767;
        if (qi < -32767) qi = -32767;
        reinterpret_cast<int16_t*>(ptr)[i] = (int16_t)qi;
    }
}

__global__ void download_wfmt_to_fp32_kernel(int wfmt, const void* __restrict__ ptr,
                                             const uint8_t* __restrict__ lo, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = wfmt_load_1(wfmt, ptr, lo, (int)i);
}

void upload_weight_master_fp32(const WeightMasterBuf& w, const float* host_src, size_t n, cudaStream_t s) {
    if (w.fmt == WFMT_FP32) {
        CUDA_CHECK(cudaMemcpyAsync(w.ptr, host_src, n * sizeof(float), cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        return;
    }
    float* tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(tmp, host_src, n * sizeof(float), cudaMemcpyHostToDevice, s));
    upload_fp32_to_wfmt_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(tmp, (int)w.fmt, w.ptr, w.lo, n);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaFree(tmp);
}

void download_weight_master_fp32(const WeightMasterBuf& w, float* host_dst, size_t n, cudaStream_t s) {
    if (w.fmt == WFMT_FP32) {
        CUDA_CHECK(cudaMemcpyAsync(host_dst, w.ptr, n * sizeof(float), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        return;
    }
    float* tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, n * sizeof(float)));
    download_wfmt_to_fp32_kernel<<<(unsigned)((n + 255) / 256), 256, 0, s>>>((int)w.fmt, w.ptr, w.lo, tmp, n);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaMemcpyAsync(host_dst, tmp, n * sizeof(float), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaFree(tmp);
}

size_t alloc_opt_state(OptStateBuf& o, OptFmt fmt, size_t n) {
    o = OptStateBuf{};
    o.fmt = fmt;
    o.n = n;
    size_t total = 0;
    if (fmt == OPT_FP32) {
        size_t b = n * sizeof(float);
        CUDA_CHECK(cudaMalloc(&o.m_q, b)); CUDA_CHECK(cudaMemset(o.m_q, 0, b));
        CUDA_CHECK(cudaMalloc(&o.v_q, b)); CUDA_CHECK(cudaMemset(o.v_q, 0, b));
        total = 2 * b;
    } else if (fmt == OPT_INT8_BLK256) {
        size_t nb = (n + 255) / 256;
        size_t sb = nb * sizeof(float);
        CUDA_CHECK(cudaMalloc(&o.m_q, n)); CUDA_CHECK(cudaMemset(o.m_q, 127, n)); // index 127 == 0.0f in signed LUT
        CUDA_CHECK(cudaMalloc(&o.v_q, n)); CUDA_CHECK(cudaMemset(o.v_q, 0, n));   // index 0 == 0.0f in unsigned LUT
        CUDA_CHECK(cudaMalloc(&o.m_scale, sb)); CUDA_CHECK(cudaMemset(o.m_scale, 0, sb));
        CUDA_CHECK(cudaMalloc(&o.v_scale, sb)); CUDA_CHECK(cudaMemset(o.v_scale, 0, sb));
        total = 2 * n + 2 * sb;
    } else if (fmt == OPT_INT4_BLK128) {
        size_t nb = (n + 127) / 128;
        size_t qb = (n + 1) / 2;
        size_t sb = nb * sizeof(float);
        CUDA_CHECK(cudaMalloc(&o.m_q, qb)); CUDA_CHECK(cudaMemset(o.m_q, 0x77, qb)); // index 7 == 0.0f in signed 4-bit LUT
        CUDA_CHECK(cudaMalloc(&o.v_q, qb)); CUDA_CHECK(cudaMemset(o.v_q, 0x00, qb)); // scale=0 -> dequant 0.0f
        CUDA_CHECK(cudaMalloc(&o.m_scale, sb)); CUDA_CHECK(cudaMemset(o.m_scale, 0, sb));
        CUDA_CHECK(cudaMalloc(&o.v_scale, sb)); CUDA_CHECK(cudaMemset(o.v_scale, 0, sb));
        total = 2 * qb + 2 * sb;
    } else if (fmt == OPT_LION8) {
        size_t nb = (n + 255) / 256;
        size_t sb = nb * sizeof(float);
        CUDA_CHECK(cudaMalloc(&o.m_q, n)); CUDA_CHECK(cudaMemset(o.m_q, 127, n));
        CUDA_CHECK(cudaMalloc(&o.m_scale, sb)); CUDA_CHECK(cudaMemset(o.m_scale, 0, sb));
        total = n + sb;
    }
    return total;
}

void free_opt_state(OptStateBuf& o) {
    if (o.m_q) cudaFree(o.m_q);
    if (o.v_q) cudaFree(o.v_q);
    if (o.m_scale) cudaFree(o.m_scale);
    if (o.v_scale) cudaFree(o.v_scale);
    o = OptStateBuf{};
}

size_t alloc_grad_buf(GradBuf& g, GradFmt fmt, size_t n, int n_slices, float* g_amax_ptr) {
    g = GradBuf{};
    g.fmt = fmt;
    g.n = n;
    g.n_slices = n_slices;
    g.g_amax = g_amax_ptr;
    size_t total = 0;
    if (fmt == GFMT_FP8_E5M2) {
        CUDA_CHECK(cudaMalloc(&g.data, n));
        CUDA_CHECK(cudaMemset(g.data, 0, n));
        total = n;
    } else if (fmt == GFMT_FP8_BLK16) {
        size_t sfb = (n + 15) / 16;
        CUDA_CHECK(cudaMalloc(&g.data, n)); CUDA_CHECK(cudaMemset(g.data, 0, n));
        CUDA_CHECK(cudaMalloc(&g.sf, sfb)); CUDA_CHECK(cudaMemset(g.sf, 0, sfb));
        total = n + sfb;
    }
    return total;
}

void free_grad_buf(GradBuf& g) {
    if (g.data) cudaFree(g.data);
    if (g.sf) cudaFree(g.sf);
    g = GradBuf{};
}

void zero_grad_buf(const GradBuf& g, cudaStream_t s) {
    if (g.data) cudaMemsetAsync(g.data, 0, g.n, s);
    if (g.sf)   cudaMemsetAsync(g.sf, 0, (g.n + 15) / 16, s);
    if (g.g_amax && g.n_slices > 0) cudaMemsetAsync(g.g_amax, 0, (size_t)g.n_slices * sizeof(float), s);
}

void zero_grad_buf_slice(const GradBuf& g, int slice_idx, size_t slice_n, cudaStream_t s) {
    size_t off = (size_t)slice_idx * slice_n;
    if (g.data) cudaMemsetAsync(g.data + off, 0, slice_n, s);
    if (g.sf)   cudaMemsetAsync(g.sf + (off >> 4), 0, (slice_n + 15) / 16, s);
    if (g.g_amax) cudaMemsetAsync(g.g_amax + slice_idx, 0, sizeof(float), s);
}

// ---------------------------------------------------------------------------
// Ternary quantization & STE mask for arbitrary WeightFmt / GradFmt
// ---------------------------------------------------------------------------
__device__ __forceinline__ float vf_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}
__device__ __forceinline__ float vf_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__global__ void wfmt_abs_sum_kernel(int wfmt, const void* __restrict__ ptr,
                                    const uint8_t* __restrict__ lo, float* __restrict__ out, int N) {
    float local = 0.0f;
    int n8 = N >> 3;
    for (int i8 = blockIdx.x * blockDim.x + threadIdx.x; i8 < n8; i8 += gridDim.x * blockDim.x) {
        float w[8];
        wfmt_load_8(wfmt, ptr, lo, i8 << 3, w);
        #pragma unroll
        for (int j = 0; j < 8; ++j) local += fabsf(w[j]);
    }
    if (blockIdx.x == 0) {
        for (int i = (n8 << 3) + threadIdx.x; i < N; i += blockDim.x)
            local += fabsf(wfmt_load_1(wfmt, ptr, lo, i));
    }
    local = vf_warp_sum(local);
    if ((threadIdx.x & 31) == 0 && local != 0.0f) atomicAdd(out, local);
}

__global__ void vf_div_by_N_kernel(float* val, int N) {
    if (threadIdx.x == 0) *val /= (float)N;
}

void launch_wfmt_abs_mean(const WeightMasterBuf& w, float* alpha, int N, cudaStream_t s) {
    cudaMemsetAsync(alpha, 0, sizeof(float), s);
    int n8 = max(1, (N + 7) / 8);
    int GRID = min((n8 + 255) / 256, 2048);
    wfmt_abs_sum_kernel<<<GRID, 256, 0, s>>>((int)w.fmt, w.ptr, w.lo, alpha, N);
    vf_div_by_N_kernel<<<1, 32, 0, s>>>(alpha, N);
    CUDA_CHECK_LAST();
}

__global__ void wfmt_ternary_quantize_kernel(
    int wfmt, const void* __restrict__ ptr, const uint8_t* __restrict__ lo,
    const float* __restrict__ alpha, bf16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_q8, float* __restrict__ W_inv, int N
) {
    const float a_raw = *alpha;
    const float a_inv = 1.0f / (a_raw + 1e-8f);
    const float am_bf = fmaxf(fabsf(__bfloat162float(__float2bfloat16(a_raw))), 1e-12f);
    const float fp8_sc = 448.0f / am_bf;
    if (W_inv && blockIdx.x == 0 && threadIdx.x == 0) *W_inv = am_bf / 448.0f;

    int i8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i8 + 7 < N) {
        float w[8];
        wfmt_load_8(wfmt, ptr, lo, i8, w);
        __nv_bfloat162 b[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float q0 = fmaxf(-1.0f, fminf(1.0f, rintf(w[j * 2 + 0] * a_inv))) * a_raw;
            float q1 = fmaxf(-1.0f, fminf(1.0f, rintf(w[j * 2 + 1] * a_inv))) * a_raw;
            b[j] = __float22bfloat162_rn(make_float2(q0, q1));
        }
        uint4 u;
        __nv_bfloat162* ub = reinterpret_cast<__nv_bfloat162*>(&u);
        ub[0] = b[0]; ub[1] = b[1]; ub[2] = b[2]; ub[3] = b[3];
        *reinterpret_cast<uint4*>(W_bf16 + i8) = u;

        if (W_q8) {
            float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
            float2 f2 = __bfloat1622float2(b[2]), f3 = __bfloat1622float2(b[3]);
            uint32_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * fp8_sc, f0.y * fp8_sc), __NV_SATFINITE, __NV_E4M3)
                        | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f1.x * fp8_sc, f1.y * fp8_sc), __NV_SATFINITE, __NV_E4M3) << 16);
            uint32_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * fp8_sc, f2.y * fp8_sc), __NV_SATFINITE, __NV_E4M3)
                        | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(f3.x * fp8_sc, f3.y * fp8_sc), __NV_SATFINITE, __NV_E4M3) << 16);
            *reinterpret_cast<uint2*>(W_q8 + i8) = make_uint2(p0, p1);
        }
    } else {
        for (int i = i8; i < N && i < i8 + 8; ++i) {
            float wi = wfmt_load_1(wfmt, ptr, lo, i);
            bf16 bq = __float2bfloat16(fmaxf(-1.0f, fminf(1.0f, rintf(wi * a_inv))) * a_raw);
            W_bf16[i] = bq;
            if (W_q8) W_q8[i] = (uint8_t)__nv_cvt_float_to_fp8(__bfloat162float(bq) * fp8_sc, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

void launch_wfmt_ternary_quantize(const WeightMasterBuf& w, const float* alpha, bf16* W_bf16,
                                  uint8_t* W_q8, float* W_inv, int N, cudaStream_t s) {
    int n8 = (N + 7) / 8;
    wfmt_ternary_quantize_kernel<<<(n8 + 255) / 256, 256, 0, s>>>(
        (int)w.fmt, w.ptr, w.lo, alpha, W_bf16, W_q8, W_inv, N);
    CUDA_CHECK_LAST();
}

__global__ void wfmt_paper_ternary_quantize_kernel(int wfmt, const void* ptr, const uint8_t* lo, bf16* Q, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float wi = wfmt_load_1(wfmt, ptr, lo, i);
        Q[i] = __float2bfloat16(roundf(fminf(1.0f, fmaxf(-1.0f, wi))));
    }
}

void launch_wfmt_paper_ternary_quantize(const WeightMasterBuf& w, bf16* Q, int N, cudaStream_t s) {
    wfmt_paper_ternary_quantize_kernel<<<(N + 255) / 256, 256, 0, s>>>((int)w.fmt, w.ptr, w.lo, Q, N);
    CUDA_CHECK_LAST();
}

__global__ void wfmt_to_bf16_kernel(int wfmt, const void* ptr, const uint8_t* lo, bf16* dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16_rn(wfmt_load_1(wfmt, ptr, lo, i));
}

void launch_wfmt_to_bf16(const WeightMasterBuf& w, bf16* dst, int N, cudaStream_t s) {
    wfmt_to_bf16_kernel<<<(N + 255) / 256, 256, 0, s>>>((int)w.fmt, w.ptr, w.lo, dst, N);
    CUDA_CHECK_LAST();
}

__global__ void wfmt_ternary_ste_mask_norm_sq_kernel(
    int wfmt, int gfmt,
    const void* __restrict__ w_ptr, const uint8_t* __restrict__ w_lo, int w_offset,
    const float* __restrict__ alpha, float fixed_thresh,
    bf16* __restrict__ g_bf16,
    uint8_t* __restrict__ lb_data, const uint8_t* __restrict__ lb_sf, const float* __restrict__ lb_amax,
    int lb_offset,
    float* __restrict__ grad_norm_sq, int N
) {
    __shared__ float sh[8];
    const float a = alpha ? *alpha : fixed_thresh;
    float local_sq = 0.0f;
    const int n8 = N >> 3;

    for (int i8 = blockIdx.x * blockDim.x + threadIdx.x; i8 < n8; i8 += gridDim.x * blockDim.x) {
        const int base = i8 << 3;
        float w[8];
        wfmt_load_8(wfmt, w_ptr, w_lo, w_offset + base, w);
        bool keep[8];
        bool all_keep = true;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            keep[j] = (fabsf(w[j]) <= a);
            all_keep &= keep[j];
        }

        if (gfmt == GFMT_BF16 || gfmt == GFMT_LAYER_STREAM) {
            uint4 gu = *reinterpret_cast<const uint4*>(g_bf16 + w_offset + base);
            __nv_bfloat162* gb = reinterpret_cast<__nv_bfloat162*>(&gu);
            float2 f[4] = {
                __bfloat1622float2(gb[0]), __bfloat1622float2(gb[1]),
                __bfloat1622float2(gb[2]), __bfloat1622float2(gb[3])
            };
            float g[8] = {f[0].x, f[0].y, f[1].x, f[1].y, f[2].x, f[2].y, f[3].x, f[3].y};
            if (!all_keep) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (!keep[j]) g[j] = 0.0f;
                gb[0] = __float22bfloat162_rn(make_float2(g[0], g[1]));
                gb[1] = __float22bfloat162_rn(make_float2(g[2], g[3]));
                gb[2] = __float22bfloat162_rn(make_float2(g[4], g[5]));
                gb[3] = __float22bfloat162_rn(make_float2(g[6], g[7]));
                *reinterpret_cast<uint4*>(g_bf16 + w_offset + base) = gu;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) local_sq += g[j] * g[j];
        } else {
            uint2 qu = *reinterpret_cast<const uint2*>(lb_data + lb_offset + base);
            uint8_t* qb = reinterpret_cast<uint8_t*>(&qu);
            float sc;
            if (gfmt == GFMT_FP8_E5M2) {
                sc = (*lb_amax) * (1.0f / 57344.0f);
            } else {
                sc = fp8_e4m3_to_f32(lb_sf[(lb_offset + base) >> 4]) * (*lb_amax) * (1.0f / (448.0f * 448.0f));
            }
            if (!all_keep) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (!keep[j]) qb[j] = 0;
                *reinterpret_cast<uint2*>(lb_data + lb_offset + base) = qu;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float gv = (gfmt == GFMT_FP8_E5M2 ? fp8_e5m2_to_f32(qb[j]) : fp8_e4m3_to_f32(qb[j])) * sc;
                local_sq += gv * gv;
            }
        }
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
    const WeightMasterBuf& w, const float* alpha, float fixed_thresh,
    const bf16* grad_bf16, const GradBuf* grad_lb, int slice_idx, int slice_offset,
    float* grad_norm_sq, int N, cudaStream_t s
) {
    int gfmt = grad_lb ? (int)grad_lb->fmt : (int)GFMT_BF16;
    int n8 = max(1, (N + 7) / 8);
    int GRID = min((n8 + 255) / 256, 1024);
    wfmt_ternary_ste_mask_norm_sq_kernel<<<GRID, 256, 0, s>>>(
        (int)w.fmt, gfmt, w.ptr, w.lo, slice_offset,
        alpha, fixed_thresh,
        const_cast<bf16*>(grad_bf16),
        grad_lb ? grad_lb->data : nullptr,
        grad_lb ? grad_lb->sf : nullptr,
        grad_lb ? (grad_lb->g_amax + slice_idx) : nullptr,
        slice_offset, grad_norm_sq, N);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// Low-bit gradient accumulation kernels (FP8 E5M2 & VEC16_UE4M3)
// ---------------------------------------------------------------------------
__global__ void vf_amax_bf16_part_vec8(const bf16* __restrict__ x, int n8, float* __restrict__ bmax) {
    __shared__ float sh[8];
    float m = 0.0f;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
        uint4 u = x8[i];
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
        m = fmaxf(m, fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y))));
    }
    m = vf_warp_max(m);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < (int)(blockDim.x >> 5)) ? sh[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffff, bm, o));
        if (lane == 0) bmax[blockIdx.x] = bm;
    }
}

__global__ void vf_finalize_amax_kernel(const float* __restrict__ bmax, int nblks,
                                        const float* __restrict__ old_amax,
                                        float* __restrict__ new_amax, int overwrite) {
    if (threadIdx.x == 0) {
        float m = 0.0f;
        for (int i = 0; i < nblks; ++i) m = fmaxf(m, bmax[i]);
        // For accumulation, old_amax + tmp_amax is a sound upper bound on max|old + tmp|,
        // avoiding a second DRAM read of the persistent low-bit gradient buffer.
        float combined = overwrite ? m : (fmaxf(*old_amax, 0.0f) + m);
        *new_amax = fmaxf(combined, 0.0f);
    }
}

__global__ void vf_commit_amax_kernel(const float* __restrict__ new_amax, float* __restrict__ dst_amax) {
    if (threadIdx.x == 0) *dst_amax = *new_amax;
}

__global__ void vf_accum_e5m2_vec8_kernel(
    const bf16* __restrict__ tmp, uint8_t* __restrict__ dst,
    const float* __restrict__ old_amax_p, const float* __restrict__ new_amax_p,
    int n8, int overwrite
) {
    const float old_am = *old_amax_p;
    const float new_am = *new_amax_p;
    const float old_deq = old_am * (1.0f / 57344.0f);
    const float enc_sc  = (new_am > 0.0f) ? (57344.0f / new_am) : 0.0f;
    const bool use_old  = (!overwrite) && (old_am > 0.0f);

    const uint4* t8 = reinterpret_cast<const uint4*>(tmp);
    uint2* d8 = reinterpret_cast<uint2*>(dst);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
        uint4 u = t8[i];
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        if (use_old) {
            uint2 ou = d8[i];
            const uint8_t* oq = reinterpret_cast<const uint8_t*>(&ou);
            a.x += fp8_e5m2_to_f32(oq[0]) * old_deq;
            a.y += fp8_e5m2_to_f32(oq[1]) * old_deq;
            b.x += fp8_e5m2_to_f32(oq[2]) * old_deq;
            b.y += fp8_e5m2_to_f32(oq[3]) * old_deq;
            c.x += fp8_e5m2_to_f32(oq[4]) * old_deq;
            c.y += fp8_e5m2_to_f32(oq[5]) * old_deq;
            d.x += fp8_e5m2_to_f32(oq[6]) * old_deq;
            d.y += fp8_e5m2_to_f32(oq[7]) * old_deq;
        }
        uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a.x * enc_sc, a.y * enc_sc), __NV_SATFINITE, __NV_E5M2)
                    | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(b.x * enc_sc, b.y * enc_sc), __NV_SATFINITE, __NV_E5M2) << 16);
        uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c.x * enc_sc, c.y * enc_sc), __NV_SATFINITE, __NV_E5M2)
                    | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(d.x * enc_sc, d.y * enc_sc), __NV_SATFINITE, __NV_E5M2) << 16);
        d8[i] = make_uint2(lo, hi);
    }
}

// One thread processes 1 block of 16 elements (coalesced across warp via two uint4/uint2 loads? Even simpler:
// 2 threads per 16-elem block, each handling 8 contiguous elements, exchanging amax via __shfl_xor_sync(mask, 1)!)
__global__ void vf_accum_blk16_vec8_kernel(
    const bf16* __restrict__ tmp, uint8_t* __restrict__ dst, uint8_t* __restrict__ dst_sf,
    const float* __restrict__ old_amax_p, const float* __restrict__ new_amax_p,
    int n8, int overwrite
) {
    const float old_am = *old_amax_p;
    const float new_am = *new_amax_p;
    const float old_g_sc = old_am * (1.0f / (448.0f * 448.0f));
    const float inv_g_sc = (new_am > 0.0f) ? ((448.0f * 448.0f) / new_am) : 0.0f;
    const bool use_old   = (!overwrite) && (old_am > 0.0f);

    const uint4* t8 = reinterpret_cast<const uint4*>(tmp);
    uint2* d8 = reinterpret_cast<uint2*>(dst);
    // Use grid-stride in pairs so paired threads (tid^1) stay in the same block!
    const int n16 = n8 >> 1;
    const int pairs_per_blk = blockDim.x >> 1;
    for (int p = blockIdx.x * pairs_per_blk + (threadIdx.x >> 1); p < n16; p += gridDim.x * pairs_per_blk) {
        int i = (p << 1) | (threadIdx.x & 1);
        uint4 u = t8[i];
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
        float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
        if (use_old) {
            float old_b_sc = fp8_e4m3_to_f32(dst_sf[p]) * old_g_sc;
            uint2 ou = d8[i];
            const uint8_t* oq = reinterpret_cast<const uint8_t*>(&ou);
            a.x += fp8_e4m3_to_f32(oq[0]) * old_b_sc;
            a.y += fp8_e4m3_to_f32(oq[1]) * old_b_sc;
            b.x += fp8_e4m3_to_f32(oq[2]) * old_b_sc;
            b.y += fp8_e4m3_to_f32(oq[3]) * old_b_sc;
            c.x += fp8_e4m3_to_f32(oq[4]) * old_b_sc;
            c.y += fp8_e4m3_to_f32(oq[5]) * old_b_sc;
            d.x += fp8_e4m3_to_f32(oq[6]) * old_b_sc;
            d.y += fp8_e4m3_to_f32(oq[7]) * old_b_sc;
        }
        a.x *= inv_g_sc; a.y *= inv_g_sc;
        b.x *= inv_g_sc; b.y *= inv_g_sc;
        c.x *= inv_g_sc; c.y *= inv_g_sc;
        d.x *= inv_g_sc; d.y *= inv_g_sc;

        float am = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y))));
        am = fmaxf(am, __shfl_xor_sync(__activemask(), am, 1));

        float sf_f = fminf(am * (1.0f / 448.0f), 448.0f);
        uint8_t sf_q = (uint8_t)__nv_cvt_float_to_fp8(sf_f, __NV_SATFINITE, __NV_E4M3);
        float sf_deq = fp8_e4m3_to_f32(sf_q);
        float inv_sf = (sf_deq > 0.0f) ? (1.0f / sf_deq) : 0.0f;
        if ((threadIdx.x & 1) == 0) dst_sf[p] = sf_q;

        uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a.x * inv_sf, a.y * inv_sf), __NV_SATFINITE, __NV_E4M3)
                    | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(b.x * inv_sf, b.y * inv_sf), __NV_SATFINITE, __NV_E4M3) << 16);
        uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c.x * inv_sf, c.y * inv_sf), __NV_SATFINITE, __NV_E4M3)
                    | ((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(d.x * inv_sf, d.y * inv_sf), __NV_SATFINITE, __NV_E4M3) << 16);
        d8[i] = make_uint2(lo, hi);
    }
}

void launch_grad_accum_to_lowbit(
    const bf16* tmp_bf16, const GradBuf& dst, int slice_idx, size_t elem_offset,
    int slice_n, bool overwrite, float* bmax_scratch, float* tmp_amax_scalar, cudaStream_t s
) {
    if (slice_n <= 0) return;
    int n8 = slice_n >> 3;
    int blk = 256;
    int nblks = std::max(1, std::min((n8 + blk - 1) / blk, 256));
    vf_amax_bf16_part_vec8<<<nblks, blk, 0, s>>>(tmp_bf16, n8, bmax_scratch);
    float* dst_am = dst.g_amax + slice_idx;
    vf_finalize_amax_kernel<<<1, 32, 0, s>>>(bmax_scratch, nblks, dst_am, tmp_amax_scalar, overwrite ? 1 : 0);
    int grid = std::max(1, std::min((n8 + blk - 1) / blk, 1024));
    if (dst.fmt == GFMT_FP8_E5M2) {
        vf_accum_e5m2_vec8_kernel<<<grid, blk, 0, s>>>(
            tmp_bf16, dst.data + elem_offset, dst_am, tmp_amax_scalar, n8, overwrite ? 1 : 0);
    } else {
        vf_accum_blk16_vec8_kernel<<<grid, blk, 0, s>>>(
            tmp_bf16, dst.data + elem_offset, dst.sf + (elem_offset >> 4),
            dst_am, tmp_amax_scalar, n8, overwrite ? 1 : 0);
    }
    vf_commit_amax_kernel<<<1, 32, 0, s>>>(tmp_amax_scalar, dst_am);
    CUDA_CHECK_LAST();
}

__global__ void vf_grad_norm_sq_lb_kernel(
    int gfmt, const uint8_t* __restrict__ data, const uint8_t* __restrict__ sf,
    const float* __restrict__ g_amax, int n8, float* __restrict__ out
) {
    float local = 0.0f;
    float am = *g_amax;
    if (am == 0.0f) return;
    float g_sc = (gfmt == GFMT_FP8_E5M2) ? (am * (1.0f / 57344.0f)) : (am * (1.0f / (448.0f * 448.0f)));
    const uint2* d8 = reinterpret_cast<const uint2*>(data);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += gridDim.x * blockDim.x) {
        float sc = (gfmt == GFMT_FP8_E5M2) ? g_sc : (fp8_e4m3_to_f32(sf[i >> 1]) * g_sc);
        uint2 u = d8[i];
        const uint8_t* q = reinterpret_cast<const uint8_t*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = (gfmt == GFMT_FP8_E5M2 ? fp8_e5m2_to_f32(q[j]) : fp8_e4m3_to_f32(q[j])) * sc;
            local += v * v;
        }
    }
    local = vf_warp_sum(local);
    if ((threadIdx.x & 31) == 0 && local != 0.0f) atomicAdd(out, local);
}

void launch_grad_norm_sq_lowbit(
    const GradBuf& g, int slice_idx, size_t elem_offset, int slice_n,
    float* grad_norm_sq, cudaStream_t s
) {
    int n8 = slice_n >> 3;
    int GRID = std::max(1, std::min((n8 + 255) / 256, 1024));
    vf_grad_norm_sq_lb_kernel<<<GRID, 256, 0, s>>>(
        (int)g.fmt, g.data + elem_offset,
        g.sf ? (g.sf + (elem_offset >> 4)) : nullptr,
        g.g_amax + slice_idx, n8, grad_norm_sq);
    CUDA_CHECK_LAST();
}

__global__ void emb_bwd_chunk_bf16_k(
    const int* __restrict__ ids, const bf16* __restrict__ dx,
    bf16* __restrict__ scratch, int C, int row_start, int row_end
) {
    int t = blockIdx.x;
    int id = __ldg(ids + t);
    if (id < row_start || id >= row_end) return;
    size_t dst = (size_t)(id - row_start) * C;
    for (int i = threadIdx.x; i < C; i += blockDim.x)
        atomicAdd(&scratch[dst + i], dx[(size_t)t * C + i]);
}

void launch_emb_bwd_chunk_bf16(
    const int* ids, const bf16* dx, bf16* scratch,
    int NT, int C, int row_start, int row_end, cudaStream_t s
) {
    emb_bwd_chunk_bf16_k<<<NT, 256, 0, s>>>(ids, dx, scratch, C, row_start, row_end);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// Delayed global norm clipping helpers (for layer_stream)
// ---------------------------------------------------------------------------
__global__ void prepare_opt_step_delayed_clip_kernel(
    int* d_step_count, float* d_bc1, float* d_bc2, float* d_lr,
    float beta1, float beta2, float base_lr,
    int warmup_steps, int decay_steps, float min_lr_ratio, int lr_step_offset
) {
    if (threadIdx.x != 0) return;
    int t = atomicAdd(d_step_count, 1) + 1;
    *d_bc1 = 1.0f / (1.0f - __powf(beta1, (float)t));
    *d_bc2 = 1.0f / (1.0f - __powf(beta2, (float)t));
    int schedule_t = t - lr_step_offset;
    if (schedule_t < 1) schedule_t = 1;
    float scale;
    if (warmup_steps > 0 && schedule_t <= warmup_steps) {
        scale = (float)schedule_t / (float)warmup_steps;
    } else if (decay_steps > warmup_steps && schedule_t < decay_steps) {
        float p = ((float)schedule_t - (float)warmup_steps) / (float)(decay_steps - warmup_steps);
        p = fminf(fmaxf(p, 0.0f), 1.0f);
        scale = min_lr_ratio + 0.5f * (1.0f - min_lr_ratio) * (1.0f + cosf(3.14159265358979323846f * p));
    } else {
        scale = min_lr_ratio;
    }
    *d_lr = base_lr * fmaxf(scale, 0.0f);
}

void launch_prepare_opt_step_delayed_clip(
    int* d_step_count, float* d_bc1, float* d_bc2, float* d_lr,
    float beta1, float beta2, float base_lr,
    int warmup_steps, int decay_steps, float min_lr_ratio, int lr_step_offset,
    cudaStream_t s
) {
    prepare_opt_step_delayed_clip_kernel<<<1, 32, 0, s>>>(
        d_step_count, d_bc1, d_bc2, d_lr, beta1, beta2, base_lr,
        warmup_steps, decay_steps, min_lr_ratio, lr_step_offset);
    CUDA_CHECK_LAST();
}

__global__ void finalize_delayed_clip_kernel(const float* d_grad_norm_sq, float* d_clip_coef, float grad_clip) {
    if (threadIdx.x != 0) return;
    float norm_sq = *d_grad_norm_sq;
    if (!isfinite(norm_sq) || norm_sq < 0.0f) {
        *d_clip_coef = __int_as_float(0x7fffffff);
    } else {
        float gnorm = sqrtf(norm_sq);
        *d_clip_coef = fminf(grad_clip / (gnorm + 1e-6f), 1.0f);
    }
}

void launch_finalize_delayed_clip(const float* d_grad_norm_sq, float* d_clip_coef, float grad_clip, cudaStream_t s) {
    finalize_delayed_clip_kernel<<<1, 32, 0, s>>>(d_grad_norm_sq, d_clip_coef, grad_clip);
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// Codebook binary-search helpers (shared memory LUT)
// ---------------------------------------------------------------------------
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

__device__ __forceinline__ uint8_t encode_lut_16(float x, const float* __restrict__ lut) {
    int lo = 0, hi = 15;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int mid = (lo + hi) >> 1;
        if (x > lut[mid]) lo = mid + 1;
        else hi = mid;
    }
    if (lo > 0 && fabsf(x - lut[lo - 1]) <= fabsf(lut[lo] - x)) return (uint8_t)(lo - 1);
    return (uint8_t)lo;
}

__device__ __forceinline__ uint8_t encode_lin4_zpf(float v_norm) {
    // lpmm / torchao zero-point-free 4-bit unsigned linear quantizer: levels {(k+1)/16}_{k=0..15}
    int q = __float2int_rn(v_norm * 16.0f - 1.0f);
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    return (uint8_t)q;
}

__device__ __forceinline__ void philox_8_u16(uint32_t step, uint32_t tensor_id, uint32_t elem_vec8, uint16_t r[8]) {
    uint4 rnd = philox4x32_10(make_uint4(elem_vec8, tensor_id, step, 0x9E3779B9u),
                              make_uint2(0x13579BDFu ^ tensor_id, 0x2468ACE0u ^ step));
    r[0] = (uint16_t)(rnd.x & 0xFFFFu);
    r[1] = (uint16_t)(rnd.x >> 16);
    r[2] = (uint16_t)(rnd.y & 0xFFFFu);
    r[3] = (uint16_t)(rnd.y >> 16);
    r[4] = (uint16_t)(rnd.z & 0xFFFFu);
    r[5] = (uint16_t)(rnd.z >> 16);
    r[6] = (uint16_t)(rnd.w & 0xFFFFu);
    r[7] = (uint16_t)(rnd.w >> 16);
}

// ---------------------------------------------------------------------------
// Kernel 1: OPT_FP32 x any WeightFmt x any GradFmt (vec8)
// ---------------------------------------------------------------------------
template <bool ComputeAbsMean>
__global__ void opt_fp32_vec8_kernel(
    int wfmt, int gfmt,
    void* __restrict__ w_ptr, uint8_t* __restrict__ w_lo, bf16* __restrict__ p_bf16,
    float* __restrict__ m, float* __restrict__ v,
    const bf16* __restrict__ grad_bf16,
    const uint8_t* __restrict__ lb_data, const uint8_t* __restrict__ lb_sf, const float* __restrict__ lb_amax,
    int lb_offset,
    float beta1, float beta2, float eps, float wd,
    const float* __restrict__ d_bc1, const float* __restrict__ d_bc2,
    const float* d_clip_coef, const float* d_lr,
    const int* d_step_count, uint32_t tensor_id,
    int N, float inv_abs_denom, float* __restrict__ abs_mean_out
) {
    __shared__ float sh[8];
    float bc1 = *d_bc1, bc2 = *d_bc2, clip_coef = *d_clip_coef, lr = *d_lr;
    if (!isfinite(clip_coef)) return;
    const float eps_sq = eps * eps;
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const uint32_t step = d_step_count ? (uint32_t)(*d_step_count) : 0u;
    float local_abs = 0.0f;

    int i8 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = i8 << 3;
    if (base + 7 < N) {
        float4 mp0 = *reinterpret_cast<const float4*>(m + base);
        float4 mp1 = *reinterpret_cast<const float4*>(m + base + 4);
        float4 vp0 = *reinterpret_cast<const float4*>(v + base);
        float4 vp1 = *reinterpret_cast<const float4*>(v + base + 4);
        float pf[8], gf[8];
        wfmt_load_8(wfmt, w_ptr, w_lo, base, pf);
        gfmt_load_8(gfmt, grad_bf16, lb_data, lb_sf, lb_amax, lb_offset + base, gf);
        float* mf0 = reinterpret_cast<float*>(&mp0);
        float* mf1 = reinterpret_cast<float*>(&mp1);
        float* vf0 = reinterpret_cast<float*>(&vp0);
        float* vf1 = reinterpret_cast<float*>(&vp1);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = gf[j] * clip_coef;
            mf0[j] = beta1 * mf0[j] + one_m_b1 * g;
            vf0[j] = beta2 * vf0[j] + one_m_b2 * g * g;
            pf[j] -= lr * ((mf0[j] * bc1) * rsqrtf(vf0[j] * bc2 + eps_sq) + wd * pf[j]);
            if constexpr (ComputeAbsMean) local_abs += fabsf(pf[j]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = gf[4 + j] * clip_coef;
            mf1[j] = beta1 * mf1[j] + one_m_b1 * g;
            vf1[j] = beta2 * vf1[j] + one_m_b2 * g * g;
            pf[4 + j] -= lr * ((mf1[j] * bc1) * rsqrtf(vf1[j] * bc2 + eps_sq) + wd * pf[4 + j]);
            if constexpr (ComputeAbsMean) local_abs += fabsf(pf[4 + j]);
        }
        *reinterpret_cast<float4*>(m + base)     = mp0;
        *reinterpret_cast<float4*>(m + base + 4) = mp1;
        *reinterpret_cast<float4*>(v + base)     = vp0;
        *reinterpret_cast<float4*>(v + base + 4) = vp1;

        uint16_t r[8] = {0};
        if (wfmt == WFMT_BF16_SR || wfmt == WFMT_INT16_SR)
            philox_8_u16(step, tensor_id, (uint32_t)((lb_offset >> 3) + i8), r);
        wfmt_store_8_sr(wfmt, w_ptr, w_lo, base, pf, r);

        if (p_bf16 && p_bf16 != w_ptr) {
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
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        if (lane == 0) sh[warp] = local_abs;
        __syncthreads();
        if (warp == 0) {
            float bsum = (lane < (int)(blockDim.x >> 5)) ? sh[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) bsum += __shfl_down_sync(0xffffffff, bsum, off);
            if (lane == 0 && bsum != 0.0f) atomicAdd(abs_mean_out, bsum * inv_abs_denom);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: OPT_INT8_BLK256 x any WeightFmt x any GradFmt
// 1 warp (32 lanes) owns 1 block of 256 elements (8 elems/lane).
// ---------------------------------------------------------------------------
template <bool ComputeAbsMean>
__global__ void opt_int8_blk256_kernel(
    int wfmt, int gfmt,
    void* __restrict__ w_ptr, uint8_t* __restrict__ w_lo, bf16* __restrict__ p_bf16,
    uint8_t* __restrict__ m_q, uint8_t* __restrict__ v_q,
    float* __restrict__ m_scale, float* __restrict__ v_scale,
    const bf16* __restrict__ grad_bf16,
    const uint8_t* __restrict__ lb_data, const uint8_t* __restrict__ lb_sf, const float* __restrict__ lb_amax,
    int lb_offset,
    float beta1, float beta2, float eps, float wd,
    const float* __restrict__ d_bc1, const float* __restrict__ d_bc2,
    const float* __restrict__ d_clip_coef, const float* __restrict__ d_lr,
    const int* __restrict__ d_step_count, uint32_t tensor_id,
    int N, float inv_abs_denom, float* __restrict__ abs_mean_out
) {
    __shared__ float s_lut_s[256];
    __shared__ float s_lut_u[256];
    __shared__ float sh[8];
    // blockDim.x == 256 -> 1 load per thread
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
        wfmt_load_8(wfmt, w_ptr, w_lo, base, pf);
        gfmt_load_8(gfmt, grad_bf16, lb_data, lb_sf, lb_amax, lb_offset + base, gf);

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

        uint16_t r[8] = {0};
        if (wfmt == WFMT_BF16_SR || wfmt == WFMT_INT16_SR)
            philox_8_u16(step, tensor_id, (uint32_t)((lb_offset + base) >> 3), r);
        wfmt_store_8_sr(wfmt, w_ptr, w_lo, base, pf, r);
        if (p_bf16 && p_bf16 != w_ptr) {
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

// ---------------------------------------------------------------------------
// Kernel 3: OPT_INT4_BLK128 (lpmm / thu-ml/low-bit-optimizers)
//   - m: 4-bit signed dynamic codebook (create_dynamic_map(True, 3, 4))
//   - v: 4-bit unsigned ZERO-POINT-FREE linear quantizer ({1/16..16/16})
//   - block size 128, FP32 absmax scale per block for m and v (1.0625 B/param)
// 1 warp (32 lanes) owns 1 block of 128 elements (4 elems/lane = 2 bytes/state).
// ---------------------------------------------------------------------------
template <bool ComputeAbsMean>
__global__ void opt_int4_blk128_kernel(
    int wfmt, int gfmt,
    void* __restrict__ w_ptr, uint8_t* __restrict__ w_lo, bf16* __restrict__ p_bf16,
    uint8_t* __restrict__ m_q, uint8_t* __restrict__ v_q,
    float* __restrict__ m_scale, float* __restrict__ v_scale,
    const bf16* __restrict__ grad_bf16,
    const uint8_t* __restrict__ lb_data, const uint8_t* __restrict__ lb_sf, const float* __restrict__ lb_amax,
    int lb_offset,
    float beta1, float beta2, float eps, float wd,
    const float* __restrict__ d_bc1, const float* __restrict__ d_bc2,
    const float* __restrict__ d_clip_coef, const float* __restrict__ d_lr,
    const int* __restrict__ d_step_count, uint32_t tensor_id,
    int N, float inv_abs_denom, float* __restrict__ abs_mean_out
) {
    __shared__ float s_lut_s4[16];
    __shared__ float s_lut_u4[16];
    __shared__ float sh[8];
    if (threadIdx.x < 16) {
        s_lut_s4[threadIdx.x] = c_dyn4_signed[threadIdx.x];
        s_lut_u4[threadIdx.x] = c_lin4_unsigned[threadIdx.x];
    }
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
    const int n_blks = N >> 7;
    float local_abs = 0.0f;

    if (blk < n_blks) {
        const int base = (blk << 7) + (lane << 2);
        const int byte_off = base >> 1;
        const float ms_old = m_scale[blk];
        const float vs_old = v_scale[blk];
        uint16_t mq_pk = *reinterpret_cast<const uint16_t*>(m_q + byte_off);
        uint16_t vq_pk = *reinterpret_cast<const uint16_t*>(v_q + byte_off);
        uint8_t mb0 = (uint8_t)(mq_pk & 0xFFu), mb1 = (uint8_t)(mq_pk >> 8);
        uint8_t vb0 = (uint8_t)(vq_pk & 0xFFu), vb1 = (uint8_t)(vq_pk >> 8);
        uint8_t mi[4] = {(uint8_t)(mb0 & 0xFu), (uint8_t)(mb0 >> 4), (uint8_t)(mb1 & 0xFu), (uint8_t)(mb1 >> 4)};
        uint8_t vi[4] = {(uint8_t)(vb0 & 0xFu), (uint8_t)(vb0 >> 4), (uint8_t)(vb1 & 0xFu), (uint8_t)(vb1 >> 4)};

        float pf[4], gf[4], mf[4], vf[4];
        wfmt_load_4(wfmt, w_ptr, w_lo, base, pf);
        gfmt_load_4(gfmt, grad_bf16, lb_data, lb_sf, lb_amax, lb_offset + base, gf);

        float m_max = 0.0f, v_max = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = gf[j] * clip_coef;
            float mj = beta1 * (s_lut_s4[mi[j]] * ms_old) + one_m_b1 * g;
            float vj = beta2 * (s_lut_u4[vi[j]] * vs_old) + one_m_b2 * g * g;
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
        for (int j = 0; j < 4; ++j) {
            mi[j] = (m_max > 0.0f) ? encode_lut_16(mf[j] * m_inv, s_lut_s4) : 7u;
            vi[j] = (v_max > 0.0f) ? encode_lin4_zpf(vf[j] * v_inv) : 0u;
        }
        uint16_t m_out = (uint16_t)(mi[0] | (mi[1] << 4)) | ((uint16_t)(mi[2] | (mi[3] << 4)) << 8);
        uint16_t v_out = (uint16_t)(vi[0] | (vi[1] << 4)) | ((uint16_t)(vi[2] | (vi[3] << 4)) << 8);
        *reinterpret_cast<uint16_t*>(m_q + byte_off) = m_out;
        *reinterpret_cast<uint16_t*>(v_q + byte_off) = v_out;

        uint16_t r[4] = {0};
        if (wfmt == WFMT_BF16_SR || wfmt == WFMT_INT16_SR) {
            uint4 rnd = philox4x32_10(make_uint4((uint32_t)((lb_offset + base) >> 2), tensor_id, step, 0xA5A55A5Au),
                                      make_uint2(0x13579BDFu ^ tensor_id, 0x2468ACE0u ^ step));
            r[0] = (uint16_t)(rnd.x & 0xFFFFu);
            r[1] = (uint16_t)(rnd.x >> 16);
            r[2] = (uint16_t)(rnd.y & 0xFFFFu);
            r[3] = (uint16_t)(rnd.y >> 16);
        }
        wfmt_store_4_sr(wfmt, w_ptr, w_lo, base, pf, r);
        if (p_bf16 && p_bf16 != w_ptr) {
            uint2 pu;
            __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&pu);
            pb[0] = __float22bfloat162_rn(make_float2(pf[0], pf[1]));
            pb[1] = __float22bfloat162_rn(make_float2(pf[2], pf[3]));
            *reinterpret_cast<uint2*>(p_bf16 + base) = pu;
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

// ---------------------------------------------------------------------------
// Kernel 4: OPT_LION8 (8-bit blockwise single-moment Lion, block=256)
//   Chen et al. 2023 (beta1=0.9, beta2=0.99; recommended LR=3e-6, WD=0.05)
//   1.015625 B/param (no second moment v!).
// ---------------------------------------------------------------------------
template <bool ComputeAbsMean>
__global__ void opt_lion8_blk256_kernel(
    int wfmt, int gfmt,
    void* __restrict__ w_ptr, uint8_t* __restrict__ w_lo, bf16* __restrict__ p_bf16,
    uint8_t* __restrict__ m_q, float* __restrict__ m_scale,
    const bf16* __restrict__ grad_bf16,
    const uint8_t* __restrict__ lb_data, const uint8_t* __restrict__ lb_sf, const float* __restrict__ lb_amax,
    int lb_offset,
    float beta1, float beta2, float wd,
    const float* __restrict__ d_clip_coef, const float* __restrict__ d_lr,
    const int* __restrict__ d_step_count, uint32_t tensor_id,
    int N, float inv_abs_denom, float* __restrict__ abs_mean_out
) {
    __shared__ float s_lut_s[256];
    __shared__ float sh[8];
    s_lut_s[threadIdx.x] = c_dyn8_signed[threadIdx.x];
    __syncthreads();

    float clip_coef = *d_clip_coef, lr = *d_lr;
    if (!isfinite(clip_coef)) return;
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
        uint2 mq_u = *reinterpret_cast<const uint2*>(m_q + base);
        uint8_t* mq = reinterpret_cast<uint8_t*>(&mq_u);

        float pf[8], gf[8], mf[8];
        wfmt_load_8(wfmt, w_ptr, w_lo, base, pf);
        gfmt_load_8(gfmt, grad_bf16, lb_data, lb_sf, lb_amax, lb_offset + base, gf);

        float m_max = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float g = gf[j] * clip_coef;
            float m_old = s_lut_s[mq[j]] * ms_old;
            // Lion decoupled WD + sign update
            float u = beta1 * m_old + one_m_b1 * g;
            float sgn = (u > 0.0f) ? 1.0f : ((u < 0.0f) ? -1.0f : 0.0f);
            pf[j] = pf[j] * (1.0f - lr * wd) - lr * sgn;
            if constexpr (ComputeAbsMean) local_abs += fabsf(pf[j]);
            float mj = beta2 * m_old + one_m_b2 * g;
            mf[j] = mj;
            m_max = fmaxf(m_max, fabsf(mj));
        }
        m_max = vf_warp_max(m_max);
        const float m_inv = (m_max > 0.0f) ? (1.0f / m_max) : 0.0f;
        if (lane == 0) m_scale[blk] = m_max;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            mq[j] = (m_max > 0.0f) ? encode_lut_256(mf[j] * m_inv, s_lut_s) : 127u;
        }
        *reinterpret_cast<uint2*>(m_q + base) = mq_u;

        uint16_t r[8] = {0};
        if (wfmt == WFMT_BF16_SR || wfmt == WFMT_INT16_SR)
            philox_8_u16(step, tensor_id, (uint32_t)((lb_offset + base) >> 3), r);
        wfmt_store_8_sr(wfmt, w_ptr, w_lo, base, pf, r);
        if (p_bf16 && p_bf16 != w_ptr) {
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

void launch_opt_update(
    const WeightMasterBuf& w, bf16* p_bf16, const OptStateBuf& opt,
    const bf16* grad_bf16, const GradBuf* grad_lb, int slice_idx, size_t elem_offset,
    float beta1, float beta2, float eps, float weight_decay,
    const float* d_bc1, const float* d_bc2, const float* d_clip_coef, const float* d_lr,
    const int* d_step_count, uint32_t tensor_id,
    int N, cudaStream_t s, float* abs_mean_out, int abs_denom_N
) {
    void* w_ptr = w.ptr;
    if (elem_offset > 0) {
        if (w.fmt == WFMT_FP32) w_ptr = reinterpret_cast<float*>(w.ptr) + elem_offset;
        else if (w.fmt == WFMT_BF16_SR || w.fmt == WFMT_SPLIT24) w_ptr = reinterpret_cast<bf16*>(w.ptr) + elem_offset;
        else w_ptr = reinterpret_cast<int16_t*>(w.ptr) + elem_offset;
    }
    uint8_t* w_lo = w.lo ? (w.lo + elem_offset) : nullptr;
    bf16* pb = p_bf16 ? (p_bf16 + elem_offset) : nullptr;
    const bf16* gbf = grad_bf16; // NOT shifted — indexed by lb_offset + base!

    uint8_t* m_q = opt.m_q;
    uint8_t* v_q = opt.v_q;
    float* m_sc  = opt.m_scale;
    float* v_sc  = opt.v_scale;
    if (elem_offset > 0) {
        if (opt.fmt == OPT_FP32) {
            m_q += elem_offset * sizeof(float);
            v_q += elem_offset * sizeof(float);
        } else if (opt.fmt == OPT_INT8_BLK256) {
            m_q += elem_offset;
            v_q += elem_offset;
            m_sc += (elem_offset >> 8);
            v_sc += (elem_offset >> 8);
        } else if (opt.fmt == OPT_INT4_BLK128) {
            m_q += (elem_offset >> 1);
            v_q += (elem_offset >> 1);
            m_sc += (elem_offset >> 7);
            v_sc += (elem_offset >> 7);
        } else {
            m_q += elem_offset;
            m_sc += (elem_offset >> 8);
        }
    }

    int gfmt = grad_lb ? (int)grad_lb->fmt : (int)GFMT_BF16;
    const uint8_t* lb_d = grad_lb ? grad_lb->data : nullptr;
    const uint8_t* lb_s = grad_lb ? grad_lb->sf : nullptr;
    const float* lb_a   = grad_lb ? (grad_lb->g_amax + slice_idx) : nullptr;
    const float inv_abs_denom = 1.0f / (float)((abs_denom_N > 0) ? abs_denom_N : N);

    if (opt.fmt == OPT_FP32) {
        int n8 = (N + 7) / 8;
        int GRID = (n8 + 255) / 256;
        if (abs_mean_out) {
            opt_fp32_vec8_kernel<true><<<GRID, 256, 0, s>>>(
                (int)w.fmt, gfmt, w_ptr, w_lo, pb,
                reinterpret_cast<float*>(m_q), reinterpret_cast<float*>(v_q),
                gbf, lb_d, lb_s, lb_a, (int)elem_offset,
                beta1, beta2, eps, weight_decay, d_bc1, d_bc2, d_clip_coef, d_lr,
                d_step_count, tensor_id, N, inv_abs_denom, abs_mean_out);
        } else {
            opt_fp32_vec8_kernel<false><<<GRID, 256, 0, s>>>(
                (int)w.fmt, gfmt, w_ptr, w_lo, pb,
                reinterpret_cast<float*>(m_q), reinterpret_cast<float*>(v_q),
                gbf, lb_d, lb_s, lb_a, (int)elem_offset,
                beta1, beta2, eps, weight_decay, d_bc1, d_bc2, d_clip_coef, d_lr,
                d_step_count, tensor_id, N, inv_abs_denom, nullptr);
        }
    } else if (opt.fmt == OPT_INT8_BLK256) {
        int n_blks = N >> 8;
        int GRID = (n_blks + 7) / 8;
        if (abs_mean_out) {
            opt_int8_blk256_kernel<true><<<GRID, 256, 0, s>>>(
                (int)w.fmt, gfmt, w_ptr, w_lo, pb, m_q, v_q, m_sc, v_sc,
                gbf, lb_d, lb_s, lb_a, (int)elem_offset,
                beta1, beta2, eps, weight_decay, d_bc1, d_bc2, d_clip_coef, d_lr,
                d_step_count, tensor_id, N, inv_abs_denom, abs_mean_out);
        } else {
            opt_int8_blk256_kernel<false><<<GRID, 256, 0, s>>>(
                (int)w.fmt, gfmt, w_ptr, w_lo, pb, m_q, v_q, m_sc, v_sc,
                gbf, lb_d, lb_s, lb_a, (int)elem_offset,
                beta1, beta2, eps, weight_decay, d_bc1, d_bc2, d_clip_coef, d_lr,
                d_step_count, tensor_id, N, inv_abs_denom, nullptr);
        }
    } else if (opt.fmt == OPT_INT4_BLK128) {
        int n_blks = N >> 7;
        int GRID = (n_blks + 7) / 8;
        if (abs_mean_out) {
            opt_int4_blk128_kernel<true><<<GRID, 256, 0, s>>>(
                (int)w.fmt, gfmt, w_ptr, w_lo, pb, m_q, v_q, m_sc, v_sc,
                gbf, lb_d, lb_s, lb_a, (int)elem_offset,
                beta1, beta2, eps, weight_decay, d_bc1, d_bc2, d_clip_coef, d_lr,
                d_step_count, tensor_id, N, inv_abs_denom, abs_mean_out);
        } else {
            opt_int4_blk128_kernel<false><<<GRID, 256, 0, s>>>(
                (int)w.fmt, gfmt, w_ptr, w_lo, pb, m_q, v_q, m_sc, v_sc,
                gbf, lb_d, lb_s, lb_a, (int)elem_offset,
                beta1, beta2, eps, weight_decay, d_bc1, d_bc2, d_clip_coef, d_lr,
                d_step_count, tensor_id, N, inv_abs_denom, nullptr);
        }
    } else {
        int n_blks = N >> 8;
        int GRID = (n_blks + 7) / 8;
        if (abs_mean_out) {
            opt_lion8_blk256_kernel<true><<<GRID, 256, 0, s>>>(
                (int)w.fmt, gfmt, w_ptr, w_lo, pb, m_q, m_sc,
                gbf, lb_d, lb_s, lb_a, (int)elem_offset,
                beta1, beta2, weight_decay, d_clip_coef, d_lr,
                d_step_count, tensor_id, N, inv_abs_denom, abs_mean_out);
        } else {
            opt_lion8_blk256_kernel<false><<<GRID, 256, 0, s>>>(
                (int)w.fmt, gfmt, w_ptr, w_lo, pb, m_q, m_sc,
                gbf, lb_d, lb_s, lb_a, (int)elem_offset,
                beta1, beta2, weight_decay, d_clip_coef, d_lr,
                d_step_count, tensor_id, N, inv_abs_denom, nullptr);
        }
    }
    CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------------------
// Diagnostics: Ternary {-1, 0, +1} ratio & non-finite check
// ---------------------------------------------------------------------------
__global__ void ternary_dist_stats_kernel(
    int wfmt, const void* __restrict__ ptr, const uint8_t* __restrict__ lo,
    const float* __restrict__ alpha, int N,
    unsigned long long* __restrict__ counts3, int* __restrict__ nonfinite_flag
) {
    __shared__ unsigned long long s_cnt[3];
    if (threadIdx.x < 3) s_cnt[threadIdx.x] = 0;
    __syncthreads();
    const float a_inv = 1.0f / (*alpha + 1e-8f);
    unsigned long long c0 = 0, c1 = 0, c2 = 0;
    int bad = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float wi = wfmt_load_1(wfmt, ptr, lo, i);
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
    ternary_dist_stats_kernel<<<GRID, 256, 0, s>>>((int)w.fmt, w.ptr, w.lo, alpha, N, counts3, nonfinite_flag);
    CUDA_CHECK_LAST();
}
