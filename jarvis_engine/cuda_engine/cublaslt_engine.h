#pragma once
// =============================================================================
// cublaslt_engine.h — SM120a NVFP4 + FP8 LM Head (Direct int16_sr Unpack)
// =============================================================================
#include <cublas_v2.h>
#include <cublasLt.h>
#include <unordered_map>
#include <cstdint>
#include "cuda_engine.h"

struct GemmDesc {
    int M = 0, N = 0, K = 0;
    bool algo_valid = false;
};

struct CublasLtEngine {
    struct GemmPlan {
        cublasLtMatrixLayout_t la = nullptr;
        cublasLtMatrixLayout_t lb = nullptr;
        cublasLtMatrixLayout_t lc = nullptr;
        cublasLtMatmulAlgo_t   algo{};
        bool valid = false;
    };

    cublasHandle_t       handle      = nullptr;
    cublasLtHandle_t     lt          = nullptr;
    cublasLtMatmulDesc_t op_nvfp4    = nullptr;
    cublasLtMatmulDesc_t op_fp8      = nullptr;
    void*                lt_ws       = nullptr;
    uint8_t*             x8          = nullptr;
    uint8_t*             x8_T        = nullptr;
    uint8_t*             w8          = nullptr;
    float*               f8_stat     = nullptr;
    float*               f8_bmax     = nullptr;
    float*               nvfp4_stat  = nullptr;

    uint8_t*         nvfp4_w_pool       = nullptr;
    size_t           nvfp4_w_pool_bytes = 0;
    size_t           nvfp4_w_pool_used  = 0;
    mutable uint64_t nvfp4_epoch        = 1;

    uint8_t*         lm_w8       = nullptr;
    uint8_t*         lm_w8_T     = nullptr;
    float*           lm_w_inv    = nullptr;
    mutable uint64_t lm_w_epoch  = 0;
    mutable uint64_t lm_wT_epoch = 0;

    bool nvfp4_ok  = false;
    bool lm_fp8_ok = false;

    struct Nvfp4WeightSlot {
        uint8_t* w = nullptr;   uint8_t* w_sf = nullptr;   float* d_sw = nullptr;
        uint8_t* wT = nullptr;  uint8_t* wT_sf = nullptr;  float* d_swT = nullptr;
        uint64_t epoch_w = 0;   uint64_t epoch_wT = 0;
    };
    // Keyed directly by int16_sr master pointer (no w_bf16 copy needed!)
    mutable std::unordered_map<const int16_t*, Nvfp4WeightSlot> nvfp4_w_cache;
    mutable std::unordered_map<uint64_t, GemmPlan> nvfp4_plan_cache;
    mutable std::unordered_map<uint64_t, GemmPlan> fp8_plan_cache;

    void invalidate_nvfp4_cache() { ++nvfp4_epoch; }

    void init(const JarvisConfig& cfg);
    void destroy();
    void autotune_algorithms(const JarvisConfig& cfg);

    // Direct single-pass int16_sr ternary -> NVFP4 W and W^T (exact E2M1 ±1 * alpha, zero amax!)
    void cache_ternary_nvfp4_dual(const int16_t* w_i16, const float* d_alpha,
                                  int N, int K, cudaStream_t s);
    // Load exact decoded float ternary matrix directly into NVFP4 W + W^T cache (for 2-bit check)
    void cache_exact_ternary_nvfp4_dual(const int16_t* key_ptr, const bf16* w_bf16_tmp,
                                        int N, int K, cudaStream_t s);
    // Direct int16_sr -> FP8 E4M3 LM head cache
    void cache_lm_fp8_i16(const int16_t* emb_i16, int Vpad, int C, cudaStream_t s);

    bool run_nvfp4_plan(int M, int N, int K,
                        const void* A_fp4, const void* A_sf,
                        const void* B_fp4, const void* B_sf,
                        bf16* C_ptr, const float* d_alpha, const float* d_beta, cudaStream_t s) const;
    bool run_fp8_plan(int M, int N, int K, int b_e5,
                      const void* A_ptr, const float* a_sc,
                      const void* B_ptr, const float* b_sc,
                      bf16* C_ptr, float beta_, cudaStream_t s) const;

    bool can_nvfp4_fuse_relu2(int M, int N, int K) const;
    bool get_cached_nvfp4_w(const int16_t* w_key, bool trans,
                            uint8_t** out_fp4, uint8_t** out_sf, float** out_d_s) const;

    void gemm_nvfp4_cached(int M, int N, int K, const bf16* X,
                           const int16_t* w_i16, const float* d_alpha, bf16* w_tmp_bf16,
                           bf16* Y, cudaStream_t s, bool fuse_relu2 = false) const;
    void gemm_nvfp4_cached_dual(int M, int N, int K, const bf16* X,
                                const int16_t* w_i16, const float* d_alpha, bf16* w_tmp_bf16,
                                bf16* Y, uint8_t* X_q8_T, float* d_inv_x, cudaStream_t s,
                                bool fuse_relu2 = false) const;
    void bwd_proj_nvfp4_cached(int M_tok, int D_out, int D_in, const bf16* dY,
                               const bf16* X_bf16, const uint8_t* X_q8_T, const float* d_inv_x,
                               const int16_t* w_i16, const float* d_alpha, bf16* w_tmp_bf16,
                               bf16* dW, bf16* dX, float beta_dw, float beta_dx,
                               bool skip_dx, bool skip_dw, cudaStream_t s) const;

    void gemm(const GemmDesc& d, const void* A, const void* B, void* C,
              float alpha, float beta, cudaStream_t s) const;
    void gemm_nn(const GemmDesc& d, const void* A, const void* B, void* C,
                 float alpha, float beta, cudaStream_t s) const;
    void gemm_tn(const GemmDesc& d, const void* A, const void* B, void* C,
                 float alpha, float beta, cudaStream_t s) const;

    void router_fwd(const bf16* X, const bf16* W, bf16* Y, int NT, int C, int E, cudaStream_t s);
    void lm_head(const bf16* X, const int16_t* emb_i16, bf16* Y, int NT, int C, int Vpad, cudaStream_t s);
    void lm_head_bwd_dx(const bf16* dY, const int16_t* emb_i16, bf16* dX, int NT, int C, int Vpad, cudaStream_t s);
    void lm_head_bwd_dw(const bf16* dY, const bf16* X, bf16* dW, int NT, int C, int Vpad, float beta, cudaStream_t s);
    void generic_bwd_dw(const bf16* dY, const bf16* X, bf16* dW, int M, int N, int K, float beta, cudaStream_t s);
};

CublasLtEngine& get_cublaslt();
