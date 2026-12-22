#pragma once
// =============================================================================
// cublaslt_engine.h — cuBLAS GEMM Manager (SM120 / RTX 5070)
// =============================================================================
// Uses cublasGemmEx (cublas_v2.h) with verified row-major formulas.
// Links against cublas64_13.dll (CUDA 13.3) — has SM120 BF16 TensorCore.
//
// Core NT formula (C = A @ B^T, all row-major):
//   cublasGemmEx(T, N, N, M, K, B_ptr, K, A_ptr, K, C_ptr, N)
//   Constraints always satisfied: lda=K>=K, ldb=K>=K, ldc=N>=N
//
// Core NN formula (C = A @ B, all row-major):
//   cublasGemmEx(N, N, N, M, K, B_ptr, N, A_ptr, K, C_ptr, N)
//   Constraints: lda=N>=N, ldb=K>=K, ldc=N>=N — always satisfied
// =============================================================================
#include <cublas_v2.h>
#include <cublasLt.h>
#include <unordered_map>
#include <cstdint>
#include "cuda_engine.h"

// GemmDesc: shape for one matrix multiply
struct GemmDesc {
    int M = 0, N = 0, K = 0;
    bool algo_valid = false;  // unused, kept for compat
};

struct CublasLtEngine {
    struct Fp8GemmPlan {
        cublasLtMatrixLayout_t la = nullptr;
        cublasLtMatrixLayout_t lb = nullptr;
        cublasLtMatrixLayout_t lc = nullptr;
        cublasLtMatmulAlgo_t   algo{};
        bool valid = false;
    };
    cublasHandle_t handle    = nullptr;
    void*          workspace = nullptr;  // unused, kept for compat
    size_t         ws_bytes  = 0;

    // FP8 (E4M3) forward path: dynamic per-tensor scaling, BF16 output.
    // fp8_fwd is toggled by the engine: true during forward, false in backward.
    bool             fp8_fwd  = false;
    bool             nvfp4_fwd = false;
    bool             nvfp4_bwd = false;
    cublasLtMatmulDesc_t op_nvfp4 = nullptr;
    float*           nvfp4_stat = nullptr; // [beta0, beta1, alpha, sa, sb, ...]
    uint8_t*         nvfp4_w_pool = nullptr;
    size_t           nvfp4_w_pool_bytes = 0;
    size_t           nvfp4_w_pool_used  = 0;
    mutable uint64_t nvfp4_epoch = 1;
    bool             lm_fp8_fwd = false;
    bool             lm_fp8_bwd = false;
    uint8_t*         lm_w8 = nullptr;
    uint8_t*         lm_w8_T = nullptr;
    float*           lm_w_inv = nullptr;
    mutable uint64_t lm_w_epoch = 0;
    mutable uint64_t lm_wT_epoch = 0;
    struct Nvfp4WeightSlot {
        uint8_t* w = nullptr;   uint8_t* w_sf = nullptr;   float* d_sw = nullptr;
        uint8_t* wT = nullptr;  uint8_t* wT_sf = nullptr;  float* d_swT = nullptr;
        uint64_t epoch_w = 0;   uint64_t epoch_wT = 0;
    };
    mutable std::unordered_map<const bf16*, Nvfp4WeightSlot> nvfp4_w_cache;
    mutable std::unordered_map<uint64_t, Fp8GemmPlan> nvfp4_plan_cache;
    void invalidate_nvfp4_cache() { ++nvfp4_epoch; }
    cublasLtHandle_t lt       = nullptr;
    cublasLtMatmulDesc_t op_fp8 = nullptr;   // persistent op descriptor (TRANSA=T, TRANSB=N)
    void*            lt_ws    = nullptr;       // 32 MB
    uint8_t*         x8       = nullptr;       // activation/grad scratch (16 MB)
    uint8_t*         x8_T     = nullptr;       // dual-write transposed scratch (16 MB)
    uint8_t*         w8       = nullptr;       // weight scratch (16 MB)
    float*           f8_stat  = nullptr;       // [amax_x, amax_w, inv_x, inv_w] (16-byte slots)
    float*           f8_bmax  = nullptr;       // [256] partial block-max scratch (zero-memset amax)
    void*            grouped_ptrs_dev = nullptr; // [3,E] grouped GEMM pointer arrays
    int*             grouped_dims_dev = nullptr; // [7,E] grouped layout dimensions
    int              grouped_capacity = 0;
    mutable bool     grouped_supported = true;
    mutable std::unordered_map<uint64_t, Fp8GemmPlan> fp8_plan_cache;
    // C[M,N] = X[M,K] * W[N,K]^T  via FP8, same layout as gemm()
    void gemm_fp8(int M, int N, int K, const bf16* X, const bf16* W, bf16* Y, cudaStream_t s) const;
    bool run_nvfp4_plan(int M, int N, int K,
                        const void* A_fp4, const void* A_sf,
                        const void* B_fp4, const void* B_sf,
                        bf16* C_ptr, const float* d_alpha, const float* d_beta, cudaStream_t s) const;
    bool gemm_nvfp4(int M, int N, int K, const bf16* X, const bf16* W,
                    bool xT, bool wT, bf16* Y, float beta_, cudaStream_t s,
                    bool fuse_relu2 = false, bool hadamard = false) const;
    bool can_nvfp4_fuse_relu2(int M, int N, int K) const;
    bool get_cached_nvfp4_w(const bf16* W, int N, int K, bool trans,
                            uint8_t** out_fp4, uint8_t** out_sf, float** out_d_s, cudaStream_t s) const;
    bool bwd_proj_nvfp4_cached(int M_tok, int D_out, int D_in, const bf16* dY,
                               const bf16* X_bf16, const uint8_t* X_q8_T, const float* d_inv_x,
                               const bf16* W_bf16,
                               bf16* dW, bf16* dX, float beta_dw, float beta_dx,
                               bool skip_dx, cudaStream_t s, bool hadamard_in = false) const;
    bool fp8_bwd = false;   // route eligible backward GEMMs (gemm_nn/gemm_tn) through FP8 (E5M2 grads)
    void gemm_fp8_ex(int M, int N, int K, const bf16* X, const bf16* W, bf16* Y,
                     bool xT, bool wT, bool grad, float beta, cudaStream_t s) const;
    // Quantize X once into x_q8_dst (e.g. w8) + optionally transposed (X_q8_T) for reuse across experts/bwd.
    void quant_fp8_act(int M, int K, const bf16* X, uint8_t* x_q8_dst,
                       uint8_t* X_q8_T, float* d_inv_x, cudaStream_t s) const;
    bool run_fp8_plan(int M, int N, int K, int b_e5,
                      const void* A_ptr, const float* a_sc,
                      const void* B_ptr, const float* b_sc,
                      bf16* C_ptr, float beta_, cudaStream_t s) const;
    // Use pre-quantized X in x8 + pre-quantized W in W_q8 (zero quant launches).
    void gemm_fp8_cached_prequant_x(int M, int N, int K, const bf16* X_bf16, const bf16* W_bf16,
                                    const uint8_t* X_q8, const float* d_inv_x,
                                    const uint8_t* W_q8, const float* d_inv_w,
                                    bf16* Y, cudaStream_t s) const;
    // Use pre-quantized weight (skip weight amax+cast). d_inv_w is device ptr to inverse scale.
    void gemm_fp8_cached(int M, int N, int K, const bf16* X, const bf16* W_bf16,
                         const uint8_t* W_q8, const float* d_inv_w,
                         bf16* Y, cudaStream_t s, bool fuse_relu2 = false, bool hadamard = false) const;
    // Same as gemm_fp8_cached, also writes transposed X_q8_T[K,M] + d_inv_x for backward dW reuse.
    void gemm_fp8_cached_dual(int M, int N, int K, const bf16* X, const bf16* W_bf16,
                              const uint8_t* W_q8, const float* d_inv_w,
                              bf16* Y, uint8_t* X_q8_T, float* d_inv_x, cudaStream_t s,
                              bool fuse_relu2 = false, bool hadamard = false) const;
    // Backward dX = beta*dX + dY @ W using pre-quantized E4M3 weight [K,N] (skips weight amax+bf16->fp8 cast).
    void gemm_fp8_bwd_dx(int M, int N, int K, const bf16* dY, const bf16* W_bf16,
                         const uint8_t* W_q8, const float* d_inv_w,
                         bf16* dX, cudaStream_t s, float beta = 0.0f) const;
    // Fused backward pair: dW = beta_dw*dW + dY^T @ X and (unless skip_dx) dX = beta_dx*dX + dY @ W.
    // Quantizes dY once via dual-write and reuses pre-cached X_q8_T and W_q8.
    void bwd_proj_fp8_cached(int M_tok, int D_out, int D_in, const bf16* dY,
                             const bf16* X_bf16, const uint8_t* X_q8_T, const float* d_inv_x,
                             const bf16* W_bf16, const uint8_t* W_q8,   const float* d_inv_w,
                             bf16* dW, bf16* dX, float beta_dw, float beta_dx,
                             bool skip_dx, cudaStream_t s, bool hadamard_in = false) const;
    // Grouped BF16 expert GEMM. Counts stay on device; no CPU readback.
    bool grouped_expert_bf16(const bf16* X, const bf16* W, bf16* Y,
                             const int* counts, const int* offsets,
                             int E, int N, int K, cudaStream_t s) const;

    // GemmDesc members (kept for API compatibility)
    GemmDesc d_qkv_fwd;
    GemmDesc d_out_fwd;
    GemmDesc d_router;
    GemmDesc d_exp_w1;
    GemmDesc d_exp_w2;
    GemmDesc d_lm_head_fwd;
    GemmDesc d_lm_head_bwd_dx;
    GemmDesc d_lm_head_bwd_dw;
    GemmDesc d_qkv_bwd_dx;
    GemmDesc d_out_bwd_dx;

    void init(const JarvisConfig& cfg);
    void destroy();
    void autotune_algorithms(const JarvisConfig& cfg);

    // NT GEMM: C[M,N] = alpha*A[M,K]*B[N,K]^T + beta*C[M,N]  (all row-major)
    void gemm(const GemmDesc& d,
              const void* A, const void* B, void* C,
              float alpha, float beta, cudaStream_t s) const;

    // NN GEMM: C[M,N] = alpha*A[M,K]*B[K,N] + beta*C[M,N]  (all row-major)
    void gemm_nn(const GemmDesc& d,
                 const void* A, const void* B, void* C,
                 float alpha, float beta, cudaStream_t s) const;

    // TN GEMM: C[M,N] = alpha*A[K,M]^T*B[K,N] + beta*C  (weight gradients)
    void gemm_tn(const GemmDesc& d,
                 const void* A, const void* B, void* C,
                 float alpha, float beta, cudaStream_t s) const;

    // Forward wrappers
    void qkv_proj_fwd(const bf16* X, const bf16* W, bf16* Y, int NT, int C, cudaStream_t s);
    void out_proj_fwd(const bf16* X, const bf16* W, bf16* Y, int NT, int C, cudaStream_t s);
    void router_fwd(const bf16* X, const bf16* W, bf16* Y, int NT, int C, int E, cudaStream_t s);
    void expert_w1_fwd(const bf16* X, const bf16* W, bf16* Y, int M, int hi, int C, cudaStream_t s);
    void expert_w2_fwd(const bf16* X, const bf16* W, bf16* Y, int M, int C, int hi, cudaStream_t s);
    void lm_head(const bf16* X, const bf16* W, bf16* Y, int NT, int C, int Vpad, cudaStream_t s);

    // Backward wrappers
    void lm_head_bwd_dx(const bf16* dY, const bf16* W, bf16* dX, int NT, int C, int Vpad, cudaStream_t s);
    void lm_head_bwd_dw(const bf16* dY, const bf16* X, bf16* dW, int NT, int C, int Vpad, float beta, cudaStream_t s);
    void qkv_bwd_dx(const bf16* dY, const bf16* W, bf16* dX, int NT, int C, cudaStream_t s);
    void out_bwd_dx(const bf16* dY, const bf16* W, bf16* dX, int NT, int C, cudaStream_t s);
    void generic_bwd_dw(const bf16* dY, const bf16* X, bf16* dW, int M, int N, int K, float beta, cudaStream_t s);
};

CublasLtEngine& get_cublaslt();
