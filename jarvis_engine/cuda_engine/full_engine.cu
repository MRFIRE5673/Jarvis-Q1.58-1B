// =============================================================================
// full_engine.cu — Jarvis-Q1.58-500M Training Engine Orchestration
// =============================================================================
// Priority: COMPILE AND RUN correctly. Optimize after.
//
// Key fixes vs previous version:
//   - Removed illegal #include "ternary.cu" (was causing double definition)
//   - All kernel launchers are extern declared from their own .cu translation units
//   - Workspace field references match cuda_engine.h exactly
//   - Single-stream throughout (no multi-stream — memory.md §4.1 confirmed regression)
//   - MoE dispatch: NTK total rows, NOT per-expert batches
//     (model dispatches x_flat.repeat_interleave(K, dim=0) = NT*K rows total)
// =============================================================================
#include "full_engine.h"
#include "attention.h"
#include "moe.h"
#include "liquid_state_fusion.h"
#include "optimizer.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <stdexcept>
#include <fstream>
#include <vector>
#include <cstring>
#include <string>
#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

// ---------------------------------------------------------------------------
// Extern declarations — each defined in its own .cu translation unit
// ---------------------------------------------------------------------------
// cuda_engine_kernels.cu
extern void launch_tok_emb_fwd(const int*, const bf16*, bf16*, int, int, cudaStream_t);
extern void launch_tok_emb_bwd(const bf16*, const int*, float*, bf16*, int, int, int, cudaStream_t);
extern void launch_fused_add_rmsnorm_fwd(const bf16*, const bf16*, const bf16*,
                                          bf16*, float*, int, int, float, cudaStream_t);
extern void launch_fused_stash_add_rmsnorm_fwd(const bf16*, const bf16*, const bf16*,
                                                bf16*, bf16*, float*, int, int, float, cudaStream_t);
extern void launch_online_xent_bwd(bf16*, const int*, const unsigned char*, float*,
                                   int, int, int, int, int, int, cudaStream_t);
extern void launch_add_residual(const bf16*, const bf16*, bf16*, int, cudaStream_t);
extern void launch_grad_norm_sq(const bf16*, float*, int, cudaStream_t);
extern void launch_compute_clip_coef(const float*, float*, float, cudaStream_t);
extern void launch_combine_aux_loss(float*, const float*, const float*, cudaStream_t);

// attention.cu
extern void launch_build_rope_tables(float*, float*, int, int, float, cudaStream_t);
extern void launch_fused_elu_rope(const bf16*, const bf16*, const float*, const float*,
                                   bf16*, bf16*, int, int, int, int, cudaStream_t);
extern void launch_assoc_attn_fwd(const bf16*, const bf16*, const bf16*, const float*,
                                   bf16*, bf16*, int, int, int, int, int, cudaStream_t);

// moe.cu
extern void launch_dispatch_gather(const bf16*, const int*, bf16*, int, int, int, cudaStream_t);
extern void launch_sparse_dispatch(const bf16*, const int*, bf16*, int*, int*, const int*, int, int, int, int, cudaStream_t);
extern void launch_sparse_combine_fwd(const bf16*, const bf16*, const int*, const int*, const int*, const float*, bf16*, int, int, int, cudaStream_t);
extern void launch_sparse_input_grad_combine(const bf16*, const int*, const int*, const int*, bf16*, int, int, int, cudaStream_t);
extern void launch_sparse_combine_bwd(const bf16*, const bf16*, const int*, const int*, const int*, const float*, bf16*, float*, int, int, int, cudaStream_t);
extern void launch_gelu_fwd_inplace(bf16*, int, cudaStream_t);
extern void launch_gelu_fwd_stash(const bf16*, bf16*, bf16*, int, cudaStream_t);
extern void launch_gelu_bwd(const bf16*, const bf16*, bf16*, int, cudaStream_t);
extern void launch_relu2_fwd_stash(const bf16*, bf16*, bf16*, int, cudaStream_t);
extern void launch_relu2_bwd(const bf16*, const bf16*, bf16*, int, cudaStream_t);
extern void launch_top2_gating(const bf16*, float*, int*, float*, int, int, float, const int*, int, const float*, cudaStream_t);
extern void launch_top2_gating_count(const bf16*, float*, int*, float*, int*, int, int, float, const int*, int, const float*, cudaStream_t);
extern void launch_update_expert_biases(float*, const int*, int, int, int, float, cudaStream_t);

extern void launch_scatter_combine(const bf16*, const bf16*, const int*, const float*,
                                   bf16*, int, int, int, cudaStream_t);
extern void launch_load_balance_loss(const float*, const int*, float*, float, int, int, cudaStream_t);
extern void launch_accumulate_load_balance_loss(const float*, const int*, float*, float, int, int, cudaStream_t);
extern void launch_load_balance_grad(const float*, const int*, bf16*, float, int, int, cudaStream_t);

// liquid_state_fusion.cu
extern void launch_compute_lsf_alpha(const bf16*, float, float, float, float*, int, int, cudaStream_t);
extern void launch_lsf_fwd(const bf16*, const float*, bf16*, bf16*, int, int, int, cudaStream_t);
extern void launch_reflective_penalty(const bf16*, float*, float*, float, float, float, int, int, cudaStream_t);
extern void launch_reflective_penalty_bwd(const bf16*, float*, bf16*, float, float, float, int, int, cudaStream_t);

// ternary.cu (launchers only — NOT #included)
extern void launch_ternary_abs_mean(const float*, float*, int, cudaStream_t);
extern void launch_ternary_quantize(const float*, const float*, bf16*, int, cudaStream_t);
extern void launch_ternary_quantize_fp8(const float*, const float*, bf16*, uint8_t*, float*, int, cudaStream_t);
extern void launch_ternary_ste_mask(const float*, const float*, bf16*, int, cudaStream_t);
extern void launch_ternary_ste_mask_norm_sq(const float*, const float*, bf16*, float*, int, cudaStream_t);
extern void launch_paper_ternary_quantize(const float*, bf16*, int, cudaStream_t);
extern void launch_paper_ternary_ste_mask(const float*, bf16*, int, cudaStream_t);
extern void launch_paper_ternary_ste_mask_norm_sq(const float*, bf16*, float*, int, cudaStream_t);

// backward.cu
extern void launch_grad_accum(const bf16*, bf16*, float, int, cudaStream_t);
extern void launch_router_bwd(const float*, const float*, const int*, bf16*, int, int, int, cudaStream_t);

// core_kernels.cu / liquid_state_fusion.cu (correct fwd/bwd path)
extern void launch_rmsnorm_fwd(const bf16*, const bf16*, bf16*, bf16*, int, int, cudaStream_t);
extern void launch_rmsnorm_bwd(const bf16*, const bf16*, const bf16*, const bf16*, bf16*, float*, int, int, cudaStream_t);
extern void launch_attn_fwd2(const bf16*, const float*, const float*, const float*, bf16*, bf16*, bf16*, int, int, int, int, int, cudaStream_t, bf16* = nullptr, size_t = 0);
extern void launch_attn_bwd2(const bf16*, const float*, const float*, const float*, const bf16*, bf16*, const bf16*, const bf16*, int, int, int, int, int, cudaStream_t, bf16* = nullptr, size_t = 0);
extern void launch_moe_combine_fwd(const bf16*, const bf16*, const int*, const float*, bf16*, int, int, cudaStream_t);
extern void launch_moe_combine_bwd(const bf16*, const bf16*, const int*, const float*, bf16*, float*, int, int, int, cudaStream_t);
extern void launch_router_bwd2(const float*, const int*, const float*, bf16*, int, cudaStream_t);
extern void launch_emb_bwd2(const int*, const bf16*, bf16*, int, int, cudaStream_t);
extern void launch_f32_to_bf16(const float*, bf16*, int, cudaStream_t);
extern void launch_lsf_bwd(const bf16*, const bf16*, const bf16*, const float*, bf16*, float*, int, int, int, cudaStream_t);
extern void launch_lsf_alpha_bwd(const bf16*, const float*, const float*, bf16*, float, float, float, int, int, cudaStream_t);

// ---------------------------------------------------------------------------
// Global engine singleton
// ---------------------------------------------------------------------------
static JarvisEngine g_engine;
JarvisEngine& get_engine() { return g_engine; }

// ---------------------------------------------------------------------------
// quant_fp8_device: same as quant_fp8 but writes inv scale to a device pointer
extern void quant_fp8_device(const bf16* x, uint8_t* y, int rows, int cols, bool tr, int e5,
                             float* d_amax, float* d_inv, cudaStream_t s);

// ---------------------------------------------------------------------------
static void quantize_weight(float* fp32, float* alpha_slot,
                            bf16* bf16_out, uint8_t* fp8_out, float* fp8_inv,
                            int N, bool paper_fidelity, bool skip_abs_mean,
                            float* fp8_amax, cudaStream_t s) {
    if (paper_fidelity) {
        launch_paper_ternary_quantize(fp32, bf16_out, N, s);
        if (fp8_out) quant_fp8_device(bf16_out, fp8_out, 1, N, false, 0, fp8_amax, fp8_inv, s);
        return;
    }
    if (!skip_abs_mean) launch_ternary_abs_mean(fp32, alpha_slot, N, s);
    if (fp8_out) {
        launch_ternary_quantize_fp8(fp32, alpha_slot, bf16_out, fp8_out, fp8_inv, N, s);
    } else {
        launch_ternary_quantize(fp32, alpha_slot, bf16_out, N, s);
    }
}

static void mask_and_norm_ternary_gradient(float* fp32, const float* alpha_slot,
                                           bf16* grad, float* grad_norm_sq,
                                           int N, bool paper_fidelity, cudaStream_t s) {
    if (paper_fidelity) {
        launch_paper_ternary_ste_mask_norm_sq(fp32, grad, grad_norm_sq, N, s);
        return;
    }
    // alpha_slot already holds absmean(|W|) from forward's quantize_all_weights().
    launch_ternary_ste_mask_norm_sq(fp32, alpha_slot, grad, grad_norm_sq, N, s);
}

static bool env_flag(const char* name, bool def_val = false) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    return (v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || std::strcmp(v, "true") == 0);
}

static bool env_relu2() {
    const char* v = std::getenv("JARVIS_ACTIVATION");
    return v && (std::strcmp(v, "relu2") == 0 || std::strcmp(v, "squared_relu") == 0);
}

static bool aux_loss_free_enabled(const JarvisConfig& cfg) {
    const char* v = std::getenv("JARVIS_AUX_FREE");
    if (v && (v[0] == '1' || v[0] == 'y' || v[0] == 'Y')) return true;
    if (v && (v[0] == '0' || v[0] == 'n' || v[0] == 'N')) return false;
    return cfg.balance_alpha <= 0.0f;
}

static float env_router_noise_std() {
    const char* v = std::getenv("JARVIS_ROUTER_NOISE");
    if (!v) return 0.1f;
    float sigma = std::strtof(v, nullptr);
    return sigma > 0.0f ? sigma : 0.0f;
}

void JarvisEngine::refresh_runtime_flags() {
    bool prev_fp8    = opt_fp8_fwd;
    opt_sparse_moe   = env_flag("JARVIS_MOE_SPARSE", false);
    opt_relu2        = env_relu2();
    opt_aux_free     = aux_loss_free_enabled(cfg);
    opt_paper_fid    = env_flag("JARVIS_PAPER_FIDELITY", false);
    opt_fp8_fwd      = env_flag("JARVIS_FP8", false);
    opt_fp8_bwd      = env_flag("JARVIS_FP8_BWD", false);
    opt_router_noise = env_router_noise_std();
    if (opt_fp8_fwd && (!prev_fp8 || !fp8_weights_ready)) {
        weights_quantized = false;
        alpha_ready = false;
    }
}

static void read_expert_counts(const int* dev_counts, int* host_counts, int experts,
                               cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(host_counts, dev_counts,
                               (size_t)experts * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// ===========================================================================
// JarvisEngine::init
// ===========================================================================
void JarvisEngine::init(const JarvisConfig& config, int device) {
    cfg = config;
    weights_quantized = false;
    fp8_weights_ready = false;
    alpha_ready       = false;
    refresh_runtime_flags();

    printf("=== Jarvis-Q1.58-500M Engine Init ===\n");
    printf("  L=%d C=%d H=%d D=%d E=%d K=%d hi=%d\n",
           cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.head_dim,
           cfg.n_experts, cfg.top_k, cfg.expert_hidden);
    printf("  B=%d T=%d Vpad=%d accum=%d\n",
           cfg.batch_size, cfg.seq_len, cfg.vocab_padded, cfg.accum_steps);

    init_runtime(device);
    auto& rt = get_runtime();

    alloc_params(params, cfg);
    alloc_workspace(ws, cfg);
    ws.use_target_mask = false;
    ws.active_target_count = 0;

    // RoPE tables [T, D] FP32
    size_t rope_sz = (size_t)cfg.seq_len * cfg.head_dim * sizeof(float);
    CUDA_CHECK(cudaMalloc(&rope_cos, rope_sz));
    CUDA_CHECK(cudaMalloc(&rope_sin, rope_sz));

    // Per-matrix ternary AbsMean alphas [L, 4] FP32
    CUDA_CHECK(cudaMalloc(&quant_alpha, (size_t)4 * cfg.n_layers * sizeof(float)));

    // Pinned host mirror for sparse expert counts [accum_steps, L, E]
    CUDA_CHECK(cudaHostAlloc(&sparse_counts_pinned,
                             (size_t)cfg.accum_steps * cfg.n_layers * cfg.n_experts * sizeof(int),
                             cudaHostAllocDefault));
    memset(sparse_counts_pinned, 0,
           (size_t)cfg.accum_steps * cfg.n_layers * cfg.n_experts * sizeof(int));

    // Build RoPE tables
    launch_build_rope_tables(rope_cos, rope_sin,
        cfg.seq_len, cfg.head_dim, 10000.0f, rt.get_stream());

    // Init cuBLASLt
    get_cublaslt().init(cfg);

    // Init adam step counter to 0
    int zero = 0;
    CUDA_CHECK(cudaMemcpy(ws.adam_step, &zero, sizeof(int), cudaMemcpyHostToDevice));

    rt.sync();
    printf("=== Init complete. VRAM allocated. ===\n");
}

// ===========================================================================
// Re-quantize all projection weights (called once per optimizer step)
// ===========================================================================
void JarvisEngine::quantize_all_weights() {
    cudaStream_t s = get_runtime().get_stream();
    const int L  = cfg.n_layers;
    const int C  = cfg.d_model;
    const int E  = cfg.n_experts;
    const int hi = cfg.expert_hidden;
    float* fp8_amax = get_cublaslt().f8_stat;
    const bool skip_abs = (!opt_paper_fid) && alpha_ready;
    for (int l = 0; l < L; ++l) {
        float* a_l = quant_alpha + (size_t)l * 4;
        quantize_weight(params.qkv_fp32[l],    a_l + 0, params.qkv_w[l],
                        opt_fp8_fwd ? ws.qkv_q8[l] : nullptr, opt_fp8_fwd ? ws.qkv_inv[l] : nullptr,
                        3*C*C,  opt_paper_fid, skip_abs, fp8_amax, s);
        quantize_weight(params.out_fp32[l],    a_l + 1, params.out_w[l],
                        opt_fp8_fwd ? ws.out_q8[l] : nullptr, opt_fp8_fwd ? ws.out_inv[l] : nullptr,
                        C*C,    opt_paper_fid, skip_abs, fp8_amax, s);
        quantize_weight(params.exp_w1_fp32[l], a_l + 2, params.expert_w1[l],
                        opt_fp8_fwd ? ws.w1_q8[l]  : nullptr, opt_fp8_fwd ? ws.w1_inv[l]  : nullptr,
                        E*hi*C, opt_paper_fid, skip_abs, fp8_amax, s);
        quantize_weight(params.exp_w2_fp32[l], a_l + 3, params.expert_w2[l],
                        opt_fp8_fwd ? ws.w2_q8[l]  : nullptr, opt_fp8_fwd ? ws.w2_inv[l]  : nullptr,
                        E*C*hi, opt_paper_fid, skip_abs, fp8_amax, s);
    }
    weights_quantized = true;
    fp8_weights_ready = opt_fp8_fwd;
}

// ===========================================================================
// JarvisEngine::forward_microstep
// ===========================================================================
#if 0  // ---- legacy approximate fwd/bwd (kept for reference; replaced below) ----
void JarvisEngine::forward_microstep(int ustep) {
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();
    auto& lt = get_cublaslt();

    const int NT   = cfg.NT();
    const int NTK  = cfg.NTK();
    const int L    = cfg.n_layers;
    const int C    = cfg.d_model;
    const int H    = cfg.n_heads;
    const int D    = cfg.head_dim;
    const int T    = cfg.seq_len;
    const int B    = cfg.batch_size;
    const int E    = cfg.n_experts;
    const int K    = cfg.top_k;
    const int hi   = cfg.expert_hidden;
    const int Vp   = cfg.vocab_padded;

    lt.fp8_fwd = false;  // FP8 disabled: cublasLt FP8 corrupts CUDA ctx on SM120 (status=14)
    // === EMBEDDING ===
    const int* tok_ids = ws.token_ids + (size_t)ustep * NT;
    launch_tok_emb_fwd(tok_ids, params.tok_emb, ws.layer_x, NT, C, s);

    // === 24 TRANSFORMER LAYERS ===
    for (int l = 0; l < L; ++l) {
        size_t layer_off = (size_t)l * NT * C;

        // === NORM1: fused stash_x write + add + RMSNorm ===
        // Eliminates a separate D2D memcpy by writing stash_x inside the kernel
        launch_fused_stash_add_rmsnorm_fwd(
            ws.layer_x, ws.layer_x,         // x == residual for identity branch
            params.norm1_w[l], ws.norm1_out,
            ws.stash_x + layer_off,          // stash written here (fused)
            ws.stash_rsqrt1 + (size_t)l * NT,
            NT, C, 1e-6f, s);

        // --- QKV Projection [NT, 3C] ---
        lt.qkv_proj_fwd(ws.norm1_out, params.qkv_w[l], ws.qkv_out, NT, C, s);

        const bf16* q_raw = ws.qkv_out;
        const bf16* k_raw = ws.qkv_out + (size_t)NT * C;
        const bf16* v_raw = ws.qkv_out + (size_t)NT * C * 2;
        // NOTE: v_buf memcpy removed — pass v_raw directly (V is read-only in attn)

        // --- ELU+1 + RoPE on Q and K ---
        launch_fused_elu_rope(q_raw, k_raw, rope_cos, rope_sin,
                               ws.q_buf, ws.k_buf, B, H, T, D, s);

        // --- Associative Linear Attention ---
        launch_assoc_attn_fwd(ws.q_buf, ws.k_buf, v_raw,   // pass v_raw directly
                               params.gamma_raw[l],
                               ws.attn_out, ws.attn_state,
                               B, H, T, D, cfg.chunk_size, s);

        // --- Output Projection [NT, C] ---
        lt.out_proj_fwd(ws.attn_out, params.out_w[l], ws.layer_x2, NT, C, s);

        // --- Residual Add 1: layer_x = stash_x[l] + layer_x2 ---
        launch_add_residual(ws.stash_x + layer_off, ws.layer_x2, ws.layer_x, NT * C, s);

        // === NORM2: fused stash_x2 write + add + RMSNorm ===
        launch_fused_stash_add_rmsnorm_fwd(
            ws.layer_x, ws.layer_x,
            params.norm2_w[l], ws.norm2_out,
            ws.stash_x2 + layer_off,         // stash_x2 written here (fused)
            ws.stash_rsqrt2 + (size_t)l * NT,
            NT, C, 1e-6f, s);


        // --- Router: [NT, E] = norm2_out [NT, C] x router_w [E, C]^T ---
        lt.router_fwd(ws.norm2_out, params.router_w[l],
                      ws.router_logits, NT, C, E, s);

        // --- Top-2 Gating ---
        launch_top2_gating(ws.router_logits, ws.router_probs,
                           ws.topk_idx, ws.topk_gates, NT, E, s);

        // --- Load Balance Aux Loss ---
        launch_load_balance_loss(ws.router_probs, ws.topk_idx,
                                 ws.l_balance, cfg.balance_alpha, NT, E, s);

        // --- Dispatch Gather: dispatch_x [NTK, C] ---
        // Gathers NT*K=NTK copies (same token dispatched to K experts)
        launch_dispatch_gather(ws.norm2_out, ws.topk_idx,
                               ws.dispatch_x, NT, K, C, s);

        // --- Expert W1 GEMM ---
        lt.expert_w1_fwd(ws.dispatch_x, params.expert_w1[l],
                         ws.layer_h1, NTK, hi, C, s);

        // === FUSED GELU + STASH: reads h1 once, writes stash (pre-GELU) + h1 (post-GELU)
        // Eliminates separate D2D memcpy (16 MB per layer = 384 MB total savings)
        bf16* stash_h1_l = ws.stash_h1 + (size_t)l * NTK * hi;
        launch_gelu_fwd_stash(ws.layer_h1, stash_h1_l, ws.layer_h1, NTK * hi, s);

        // --- Expert W2 GEMM: expert_out [NTK, C] = layer_h1 [NTK, hi] x W2 [C, hi]^T ---
        lt.expert_w2_fwd(ws.layer_h1, params.expert_w2[l],
                         ws.expert_out, NTK, C, hi, s);


        // --- Reflective Regularization ---
        launch_reflective_penalty(ws.norm2_out, ws.mu_running, ws.l_reflect,
                                  cfg.reflect_lambda, cfg.reflect_tau_max,
                                  0.99f, NT, C, s);

        // --- Scatter-Combine + Residual Add 2: moe_out [NT, C] ---
        launch_scatter_combine(ws.expert_out, ws.layer_x,
                               ws.topk_idx, ws.topk_gates,
                               ws.moe_out, NT, K, C, s);

        // --- LSF: compute dynamic alpha, update membrane ---
        float var_scale = (params.lsf_vscale && params.lsf_vscale[l]) ?
                          cfg.lsf_var_scale : 1.0f;
        launch_compute_lsf_alpha(ws.moe_out, var_scale,
                                  cfg.lsf_alpha_min, cfg.lsf_alpha_max,
                                  ws.lsf_alpha, NT, C, s);

        bf16* H_layer = ws.lsf_h + (size_t)l * B * C;
        // Write LSF output directly into layer_x — eliminates D2D memcpy
        launch_lsf_fwd(ws.moe_out, ws.lsf_alpha,
                       H_layer, ws.layer_x, B, T, C, s);

    }
    lt.fp8_fwd = false;  // LM head + backward stay BF16

    // === FINAL NORM ===
    launch_fused_add_rmsnorm_fwd(
        ws.layer_x, ws.layer_x,
        params.final_norm_w, ws.layer_x2,
        nullptr,
        NT, C, 1e-6f, s);

    // === LM HEAD: logits [NT, Vpad] (weight-tied with tok_emb) ===
    lt.lm_head(ws.layer_x2, params.tok_emb, ws.logits, NT, C, Vp, s);

    // === LOSS: XEnt + aux ===
    // Autoregressive: token i predicts token i+1
    // Use NT-1 valid pairs (last token has no target)
    launch_online_xent_bwd(ws.logits, tok_ids + 1,
                            ws.d_logits, ws.loss, NT - 1, Vp, s);

    launch_combine_aux_loss(ws.loss, ws.l_balance, ws.l_reflect, s);
}

// ===========================================================================
// JarvisEngine::backward_microstep
// Simplified but correct gradient flow.
// ===========================================================================
void JarvisEngine::backward_microstep(int ustep, float grad_scale) {
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();
    auto& lt = get_cublaslt();

    const int NT   = cfg.NT();
    const int NTK  = cfg.NTK();
    const int L    = cfg.n_layers;
    const int C    = cfg.d_model;
    const int E    = cfg.n_experts;
    const int K    = cfg.top_k;
    const int hi   = cfg.expert_hidden;
    const int Vp   = cfg.vocab_padded;

    // --- LM HEAD BACKWARD ---
    // d_logits already computed by online_xent_bwd in forward
    // dX [NT, C] = d_logits [NT, Vp] x tok_emb [Vp, C]
    lt.lm_head_bwd_dx(ws.d_logits, params.tok_emb, ws.d_x, NT, C, Vp, s);

    // dW_tok_emb += d_logits^T x layer_x2  (weight-tied)
    // beta=0.0 on first microstep to overwrite (eliminates redundant zero-grad pass)
    lt.lm_head_bwd_dw(ws.d_logits, ws.layer_x2, ws.d_tok_emb,
                       NT, C, Vp, (ustep == 0) ? 0.0f : 1.0f, s);

    // --- 24-LAYER BACKWARD (reversed) ---
    for (int l = L - 1; l >= 0; --l) {
        size_t layer_off = (size_t)l * NT * C;
        float beta = (ustep == 0) ? 0.0f : 1.0f;  // overwrite vs accumulate

        // Backward: LSF + Scatter-Combine (gradient identity pass)
        // d_x flows directly into dispatch_gather — no d_moe copy needed
        launch_dispatch_gather(ws.d_x, ws.topk_idx,
                               ws.d_dispatch, NT, K, C, s);
        lt.expert_w2_fwd(ws.d_dispatch, params.expert_w2[l],
                         ws.d_h1, NTK, hi, C, s);
        lt.generic_bwd_dw(ws.d_dispatch, ws.layer_h1, ws.d_exp_w2[l],
                           C, hi, NTK, beta, s);

        // Backward: GELU (scalar, correct per memory.md)
        const bf16* h1_pre = ws.stash_h1 + (size_t)l * NTK * hi;
        launch_gelu_bwd(h1_pre, ws.d_h1, ws.d_h1, NTK * hi, s);

        // Backward: Expert W1
        // ddispatch [NTK, C] = d_h1 [NTK, hi] x W1 [hi, C]
        lt.expert_w1_fwd(ws.d_h1, params.expert_w1[l],
                         ws.d_dispatch, NTK, C, hi, s);
        lt.generic_bwd_dw(ws.d_h1, ws.dispatch_x, ws.d_exp_w1[l],
                           hi, C, NTK, beta, s);

        // Router backward (NT x E) — d_norm2 used directly below
        launch_router_bwd(ws.router_probs, ws.topk_gates,
                          ws.topk_idx, ws.d_norm2,
                          NT, E, K, s);
        lt.generic_bwd_dw(ws.d_norm2, ws.norm2_out, ws.d_norm2_w[l],
                           E, C, NT, beta, s);

        // Backward: Out Projection — d_norm2 passes through RMSNorm2 (identity)
        lt.out_bwd_dx(ws.d_norm2, params.out_w[l], ws.d_attn_out, NT, C, s);
        lt.generic_bwd_dw(ws.d_norm2, ws.attn_out, ws.d_out_w[l],
                           C, C, NT, beta, s);

        // Backward: QKV Projection — d_attn_out passes through RMSNorm1 (identity)
        lt.qkv_bwd_dx(ws.d_attn_out, params.qkv_w[l], ws.d_x, NT, C, s);
        lt.generic_bwd_dw(ws.d_attn_out, ws.norm1_out, ws.d_qkv_w[l],
                           3*C, C, NT, beta, s);

        // Accumulate grad norms per layer
        launch_grad_norm_sq(ws.d_qkv_w[l],  ws.grad_norm_sq, 3*C*C,  s);
        launch_grad_norm_sq(ws.d_out_w[l],  ws.grad_norm_sq, C*C,    s);
        launch_grad_norm_sq(ws.d_exp_w1[l], ws.grad_norm_sq, E*hi*C, s);
        launch_grad_norm_sq(ws.d_exp_w2[l], ws.grad_norm_sq, E*C*hi, s);
    }

    // tok_emb grad norm
    launch_grad_norm_sq(ws.d_tok_emb, ws.grad_norm_sq, Vp * C, s);
}
#endif  // legacy

// ===========================================================================
// Correct transformer layer (shared by forward and the recompute in backward)
//   x -> n1=RMS(x) -> qkv -> linear attn -> out_proj -> x2=x+a -> n2=RMS(x2)
//     -> router/top2 -> dense experts (all E) -> m = x2 + sum_k g_k y_{e_k}
//   Results left in workspace: norm1_out, qkv_out, attn_out, dispatch_x(=x2),
//   norm2_out, router_*, layer_h1 (post-GELU), stash_h1 (pre-GELU),
//   expert_out (y), moe_out (m).
// ===========================================================================
static void layer_core(JarvisEngine& E, int l, const bf16* xin, bool is_fwd, int ustep) {
    auto& ws = E.ws; auto& P = E.params; const auto& cfg = E.cfg;
    auto& lt = get_cublaslt();
    cudaStream_t s = get_runtime().get_stream();
    const int NT = cfg.NT(), C = cfg.d_model, H = cfg.n_heads, D = cfg.head_dim;
    const int Ee = cfg.n_experts, hi = cfg.expert_hidden, B = cfg.batch_size, T = cfg.seq_len;
    bf16* x2 = ws.layer_x2;
    bf16* stash_dst = is_fwd ? (ws.stash_x + (size_t)l * NT * C) : nullptr;

    // FP8 forward when JARVIS_FP8=1 using pre-quantized weight cache
    const bool cache_bwd_x = (!is_fwd) && lt.fp8_fwd && lt.fp8_bwd && (NT >= 64) && ((NT % 16) == 0);
    launch_rmsnorm_fwd(xin, P.norm1_w[l], ws.norm1_out, stash_dst, NT, C, s);
    if (cache_bwd_x) {
        lt.gemm_fp8_cached_dual(NT, 3*C, C, ws.norm1_out, P.qkv_w[l], ws.qkv_q8[l], ws.qkv_inv[l],
                                ws.qkv_out, ws.act_norm1_q8_T, ws.act_inv + 0, s);
    } else {
        lt.gemm_fp8_cached(NT, 3*C, C, ws.norm1_out, P.qkv_w[l], ws.qkv_q8[l], ws.qkv_inv[l], ws.qkv_out, s);
    }
    launch_attn_fwd2(ws.qkv_out, P.gamma_raw[l], E.rope_cos, E.rope_sin, ws.attn_out, ws.q_buf, ws.k_buf, B, H, T, D, C, s, ws.d_h1, ws.d_h1_elems);
    if (cache_bwd_x) {
        lt.gemm_fp8_cached_dual(NT, C, C, ws.attn_out, P.out_w[l], ws.out_q8[l], ws.out_inv[l],
                                ws.layer_x2, ws.act_attn_q8_T, ws.act_inv + 4, s);
    } else {
        lt.gemm_fp8_cached(NT, C, C, ws.attn_out, P.out_w[l], ws.out_q8[l], ws.out_inv[l], ws.layer_x2, s);
    }
    launch_add_residual(xin, ws.layer_x2, x2, NT * C, s);
    launch_rmsnorm_fwd(x2, P.norm2_w[l], ws.norm2_out, nullptr, NT, C, s);

    const float* bias_l = ws.expert_biases ? (ws.expert_biases + (size_t)l * Ee) : nullptr;
    if (E.opt_sparse_moe) {
        const int slot = ustep * cfg.n_layers + l;
        const bool has_cache = (ws.topk_idx_cache != nullptr);
        float* rp    = has_cache ? (ws.route_probs_cache + (size_t)slot * NT * Ee) : ws.router_probs;
        int*   ti    = has_cache ? (ws.topk_idx_cache + (size_t)slot * NT * cfg.top_k) : ws.topk_idx;
        float* tg    = has_cache ? (ws.topk_gates_cache + (size_t)slot * NT * cfg.top_k) : ws.topk_gates;
        int*   rpos  = has_cache ? (ws.route_pos_cache + (size_t)slot * NT * cfg.top_k) : ws.route_pos;
        int*   cnt_d = has_cache ? (ws.expert_counts_cache + (size_t)slot * Ee) : ws.expert_counts;
        int*   off_d = has_cache ? (ws.expert_offsets_cache + (size_t)slot * (Ee + 1)) : ws.expert_offsets;
        int*   hcnt  = E.sparse_counts_pinned + (size_t)slot * Ee;

        if (is_fwd || !has_cache) {
            lt.router_fwd(ws.norm2_out, P.router_w[l], ws.router_logits, NT, C, Ee, s);
            CUDA_CHECK(cudaMemsetAsync(cnt_d, 0, (size_t)Ee * sizeof(int), s));
            launch_top2_gating_count(ws.router_logits, rp, ti, tg, cnt_d, NT, Ee,
                                     E.opt_router_noise, ws.adam_step, l, bias_l, s);
            launch_expert_offsets(cnt_d, off_d, Ee, s);
            if (is_fwd) read_expert_counts(cnt_d, hcnt, Ee, s);
            launch_sparse_dispatch(ws.norm2_out, ti, ws.dispatch_x, rpos,
                                   ws.route_write, off_d, NT, cfg.top_k, Ee, C, s);
        } else {
            launch_sparse_dispatch_cached(ws.norm2_out, ti, rpos, ws.dispatch_x,
                                          off_d, NT, cfg.top_k, C, s);
        }
        launch_zero_expert_tails(ws.dispatch_x, cnt_d, off_d, Ee, C, s);
        int offset = 0;
        for (int e = 0; e < Ee; ++e) {
            const int rows = hcnt[e];
            const int rows_pad = (rows + 15) & ~15;
            if (rows > 0) {
                bf16* h1 = ws.layer_h1 + (size_t)offset * hi;
                bf16* pre = ws.stash_h1 + (size_t)offset * hi;
                bf16* x = ws.dispatch_x + (size_t)offset * C;
                const bool cache_exp = (!is_fwd) && lt.fp8_fwd && lt.fp8_bwd && (rows_pad >= 64);
                if (cache_exp) {
                    lt.gemm_fp8_cached_dual(rows_pad, hi, C, x,
                        P.expert_w1[l] + (size_t)e * hi * C,
                        ws.w1_q8[l] + (size_t)e * hi * C, ws.w1_inv[l], h1,
                        ws.act_exp_q8_T + (size_t)offset * C, ws.act_inv + (2 + e) * 4, s);
                } else {
                    lt.gemm_fp8_cached(rows_pad, hi, C, x,
                        P.expert_w1[l] + (size_t)e * hi * C,
                        ws.w1_q8[l] + (size_t)e * hi * C, ws.w1_inv[l], h1, s);
                }
                if (E.opt_relu2) {
                    launch_relu2_fwd_stash(h1, pre, h1, rows_pad * hi, s);
                } else {
                    launch_gelu_fwd_stash(h1, pre, h1, rows_pad * hi, s);
                }
                if (cache_exp) {
                    lt.gemm_fp8_cached_dual(rows_pad, C, hi, h1,
                        P.expert_w2[l] + (size_t)e * C * hi,
                        ws.w2_q8[l] + (size_t)e * C * hi, ws.w2_inv[l],
                        ws.expert_out + (size_t)offset * C,
                        ws.act_h1_q8_T + (size_t)offset * hi, ws.act_inv + (2 + Ee + e) * 4, s);
                } else {
                    lt.gemm_fp8_cached(rows_pad, C, hi, h1,
                        P.expert_w2[l] + (size_t)e * C * hi,
                        ws.w2_q8[l] + (size_t)e * C * hi, ws.w2_inv[l],
                        ws.expert_out + (size_t)offset * C, s);
                }
            }
            offset += rows_pad;
        }
        launch_sparse_combine_fwd(ws.expert_out, nullptr, ti, rpos,
                                  off_d, tg, ws.moe_out,
                                  NT, cfg.top_k, C, s);
    } else {
        lt.router_fwd(ws.norm2_out, P.router_w[l], ws.router_logits, NT, C, Ee, s);
        launch_top2_gating(ws.router_logits, ws.router_probs, ws.topk_idx,
                           ws.topk_gates, NT, Ee, E.opt_router_noise, ws.adam_step, l, bias_l, s);
        const bool preq_norm2 = lt.fp8_fwd && (NT >= 64) && ((NT % 16) == 0);
        if (preq_norm2) {
            lt.quant_fp8_act(NT, C, ws.norm2_out, lt.w8,
                             (!is_fwd && lt.fp8_bwd) ? ws.act_exp_q8_T : nullptr,
                             ws.act_inv + 2 * 4, s);
        }
        for (int e = 0; e < Ee; ++e) {
            if (preq_norm2) {
                lt.gemm_fp8_cached_prequant_x(NT, hi, C, ws.norm2_out,
                                              P.expert_w1[l] + (size_t)e * hi * C,
                                              lt.w8, ws.act_inv + 2 * 4,
                                              ws.w1_q8[l] + (size_t)e * hi * C, ws.w1_inv[l],
                                              ws.layer_h1 + (size_t)e * NT * hi, s);
            } else {
                lt.gemm_fp8_cached(NT, hi, C, ws.norm2_out,
                                   P.expert_w1[l] + (size_t)e * hi * C,
                                   ws.w1_q8[l] + (size_t)e * hi * C, ws.w1_inv[l],
                                   ws.layer_h1 + (size_t)e * NT * hi, s);
            }
            if (E.opt_relu2) {
                launch_relu2_fwd_stash(ws.layer_h1 + (size_t)e * NT * hi,
                                      ws.stash_h1 + (size_t)e * NT * hi,
                                      ws.layer_h1 + (size_t)e * NT * hi, NT * hi, s);
            } else {
                launch_gelu_fwd_stash(ws.layer_h1 + (size_t)e * NT * hi,
                                      ws.stash_h1 + (size_t)e * NT * hi,
                                      ws.layer_h1 + (size_t)e * NT * hi, NT * hi, s);
            }
            if (cache_bwd_x) {
                lt.gemm_fp8_cached_dual(NT, C, hi,
                                        ws.layer_h1 + (size_t)e * NT * hi,
                                        P.expert_w2[l] + (size_t)e * C * hi,
                                        ws.w2_q8[l] + (size_t)e * C * hi, ws.w2_inv[l],
                                        ws.expert_out + (size_t)e * NT * C,
                                        ws.act_h1_q8_T + (size_t)e * NT * hi,
                                        ws.act_inv + (2 + Ee + e) * 4, s);
            } else {
                lt.gemm_fp8_cached(NT, C, hi,
                                   ws.layer_h1 + (size_t)e * NT * hi,
                                   P.expert_w2[l] + (size_t)e * C * hi,
                                   ws.w2_q8[l] + (size_t)e * C * hi, ws.w2_inv[l],
                                   ws.expert_out + (size_t)e * NT * C, s);
            }
        }
        launch_moe_combine_fwd(ws.expert_out, nullptr, ws.topk_idx, ws.topk_gates,
                               ws.moe_out, NT, C, s);
    }

}

// ===========================================================================
// JarvisEngine::forward_microstep
// ===========================================================================
void JarvisEngine::forward_microstep(int ustep) {
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();
    auto& lt = get_cublaslt();
    lt.fp8_fwd = opt_fp8_fwd && fp8_weights_ready;

    const int NT = cfg.NT(), L = cfg.n_layers, C = cfg.d_model, E = cfg.n_experts;
    const int B = cfg.batch_size, T = cfg.seq_len, Vp = cfg.vocab_padded;
    const int* tok_ids = ws.token_ids + (size_t)ustep * NT;

    launch_tok_emb_fwd(tok_ids, params.tok_emb, ws.layer_x, NT, C, s);
    // Each microbatch is an independent sequence set: reset LSF membrane state
    CUDA_CHECK(cudaMemsetAsync(ws.lsf_h, 0, (size_t)L * B * C * sizeof(bf16), s));
    CUDA_CHECK(cudaMemsetAsync(ws.l_balance, 0, sizeof(float), s));
    CUDA_CHECK(cudaMemsetAsync(ws.l_reflect, 0, sizeof(float), s));

    for (int l = 0; l < L; ++l) {
        layer_core(*this, l, ws.layer_x, true, ustep);

        if (!opt_aux_free && cfg.balance_alpha > 0.0f) {
            const float* rp_l = (opt_sparse_moe && ws.route_probs_cache)
                ? (ws.route_probs_cache + (size_t)(ustep * L + l) * NT * E) : ws.router_probs;
            const int* ti_l = (opt_sparse_moe && ws.topk_idx_cache)
                ? (ws.topk_idx_cache + (size_t)(ustep * L + l) * NT * cfg.top_k) : ws.topk_idx;
            launch_accumulate_load_balance_loss(rp_l, ti_l, ws.l_balance,
                                                cfg.balance_alpha / cfg.accum_steps, NT, E, s);
        }
        if (l == L - 1) {
            launch_reflective_penalty(ws.norm2_out, ws.mu_running, ws.l_reflect,
                                      cfg.reflect_lambda / cfg.accum_steps,
                                      cfg.reflect_tau_max, 0.99f, NT, C, s);
        }

        float var_scale = (params.lsf_vscale && params.lsf_vscale[l]) ? cfg.lsf_var_scale : 1.0f;
        launch_compute_lsf_alpha(ws.moe_out, var_scale, cfg.lsf_alpha_min, cfg.lsf_alpha_max,
                                 ws.lsf_alpha, NT, C, s);
        launch_lsf_fwd(ws.moe_out, ws.lsf_alpha, ws.lsf_h + (size_t)l * B * C, ws.layer_x, B, T, C, s);
        launch_add_residual(ws.layer_x2, ws.layer_x, ws.layer_x, NT * C, s);
    }

    lt.fp8_fwd = false;
    launch_rmsnorm_fwd(ws.layer_x, params.final_norm_w, ws.layer_x2, nullptr, NT, C, s);
    lt.lm_head(ws.layer_x2, params.tok_emb, ws.logits, NT, C, Vp, s);
    const unsigned char* target_mask = ws.use_target_mask
        ? ws.target_mask + (size_t)ustep * NT : nullptr;
    launch_online_xent_bwd(ws.logits, tok_ids, target_mask, ws.loss, B, T, Vp,
                           cfg.accum_steps, ws.active_target_count, ustep, s);
    launch_combine_aux_loss(ws.loss, ws.l_balance, ws.l_reflect, s);
}

// ===========================================================================
// JarvisEngine::backward_microstep — full gradient (layer recompute from stash_x)
// ===========================================================================
void JarvisEngine::backward_microstep(int ustep, float /*grad_scale*/) {
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();
    auto& lt = get_cublaslt();
    lt.fp8_fwd = opt_fp8_fwd && fp8_weights_ready;
    lt.fp8_bwd = opt_fp8_bwd;

    const int NT = cfg.NT(), L = cfg.n_layers, C = cfg.d_model, E = cfg.n_experts;
    const int hi = cfg.expert_hidden, Vp = cfg.vocab_padded;
    const int B = cfg.batch_size, T = cfg.seq_len, H = cfg.n_heads, D = cfg.head_dim;
    const float beta = (ustep == 0) ? 0.0f : 1.0f;
    const int* tok_ids = ws.token_ids + (size_t)ustep * NT;

    // --- LM head + final norm ---
    lt.lm_head_bwd_dx(ws.logits, params.tok_emb, ws.d_x, NT, C, Vp, s);
    lt.lm_head_bwd_dw(ws.logits, ws.layer_x2, ws.d_tok_emb, NT, C, Vp, beta, s);
    if (ustep == 0) CUDA_CHECK(cudaMemsetAsync(ws.d_final_norm_f, 0, (size_t)C * sizeof(float), s));
    launch_rmsnorm_bwd(ws.layer_x, params.final_norm_w, ws.d_x, nullptr, ws.d_x,
                       ws.d_final_norm_f, NT, C, s);
    launch_f32_to_bf16(ws.d_final_norm_f, ws.d_final_norm, C, s);

    // --- layers, reversed ---
    for (int l = L - 1; l >= 0; --l) {
        const bf16* xin = ws.stash_x + (size_t)l * NT * C;
        layer_core(*this, l, xin, false, ustep);          // recompute activations of layer l
        const bf16* x2 = ws.layer_x2;

        // LSF backward (alpha treated as constant)
        float var_scale = (params.lsf_vscale && params.lsf_vscale[l]) ? cfg.lsf_var_scale : 1.0f;
        launch_compute_lsf_alpha(ws.moe_out, var_scale, cfg.lsf_alpha_min, cfg.lsf_alpha_max,
                                 ws.lsf_alpha, NT, C, s);
        bf16* lsf_state = ws.lsf_h + (size_t)l * B * C;
        CUDA_CHECK(cudaMemsetAsync(lsf_state, 0, (size_t)B * C * sizeof(bf16), s));
        launch_lsf_fwd(ws.moe_out, ws.lsf_alpha, lsf_state, ws.layer_x, B, T, C, s);
        float* grad_alpha = ws.lsf_alpha + kLsfAlphaGradOffset;
        CUDA_CHECK(cudaMemsetAsync(grad_alpha, 0, sizeof(float), s));
        launch_lsf_bwd(ws.d_x, ws.moe_out, ws.layer_x, ws.lsf_alpha,
                       ws.d_moe, grad_alpha, B, T, C, s);
        launch_lsf_alpha_bwd(ws.moe_out, ws.lsf_alpha, grad_alpha, ws.d_moe,
                             var_scale, cfg.lsf_alpha_min, cfg.lsf_alpha_max,
                             NT, C, s);
        // ws.d_moe = dm = grad wrt m (and, via the residual, wrt x2)

        // MoE combine backward -> per-expert dy, gate grads -> router logit grads
        if (opt_sparse_moe) {
            const int slot = ustep * L + l;
            const bool has_cache = (ws.topk_idx_cache != nullptr);
            const float* rp    = has_cache ? (ws.route_probs_cache + (size_t)slot * NT * E) : ws.router_probs;
            const int*   ti    = has_cache ? (ws.topk_idx_cache + (size_t)slot * NT * cfg.top_k) : ws.topk_idx;
            const float* tg    = has_cache ? (ws.topk_gates_cache + (size_t)slot * NT * cfg.top_k) : ws.topk_gates;
            const int*   rpos  = has_cache ? (ws.route_pos_cache + (size_t)slot * NT * cfg.top_k) : ws.route_pos;
            const int*   cnt_d = has_cache ? (ws.expert_counts_cache + (size_t)slot * E) : ws.expert_counts;
            const int*   off_d = has_cache ? (ws.expert_offsets_cache + (size_t)slot * (E + 1)) : ws.expert_offsets;
            const int*   counts = sparse_counts_pinned + (size_t)slot * E;

            launch_sparse_combine_bwd(ws.d_moe, ws.expert_out, ti,
                rpos, off_d, tg,
                ws.d_dispatch, ws.dg, NT, cfg.top_k, C, s);
            launch_zero_expert_tails(ws.d_dispatch, cnt_d, off_d, E, C, s);
            launch_router_bwd2(rp, ti, ws.dg, ws.d_rlogits, NT, s);
            if (!opt_aux_free && cfg.balance_alpha > 0.0f) {
                launch_load_balance_grad(rp, ti, ws.d_rlogits,
                                         cfg.balance_alpha / cfg.accum_steps, NT, E, s);
            }
            CUDA_CHECK(cudaMemsetAsync(ws.d_norm2, 0, (size_t)NT * C * sizeof(bf16), s));
            int offset = 0;
            for (int e = 0; e < E; ++e) {
                const int rows = counts[e];
                const int rows_pad = (rows + 15) & ~15;
                if (rows > 0) {
                    const bf16* dy_e = ws.d_dispatch + (size_t)offset * C;
                    bf16* dh_e = ws.d_h1 + (size_t)offset * hi;
                    const bf16* h1 = ws.layer_h1 + (size_t)offset * hi;
                    const bf16* h1_pre = ws.stash_h1 + (size_t)offset * hi;
                    lt.bwd_proj_fp8_cached(
                        rows_pad, C, hi, dy_e,
                        h1, ws.act_h1_q8_T + (size_t)offset * hi, ws.act_inv + (2 + E + e) * 4,
                        params.expert_w2[l] + (size_t)e * C * hi,
                        ws.w2_q8[l] + (size_t)e * C * hi, ws.w2_inv[l],
                        ws.d_exp_w2[l] + (size_t)e * C * hi, dh_e, beta, 0.0f, false, s);
                    if (opt_relu2) {
                        launch_relu2_bwd(h1_pre, dh_e, dh_e, rows_pad * hi, s);
                    } else {
                        launch_gelu_bwd(h1_pre, dh_e, dh_e, rows_pad * hi, s);
                    }
                    const bf16* x_e = ws.dispatch_x + (size_t)offset * C;
                    lt.bwd_proj_fp8_cached(
                        rows_pad, hi, C, dh_e,
                        x_e, ws.act_exp_q8_T + (size_t)offset * C, ws.act_inv + (2 + e) * 4,
                        params.expert_w1[l] + (size_t)e * hi * C,
                        ws.w1_q8[l] + (size_t)e * hi * C, ws.w1_inv[l],
                        ws.d_exp_w1[l] + (size_t)e * hi * C,
                        ws.d_dispatch + (size_t)offset * C, beta, 0.0f, false, s);
                } else if (ustep == 0) {
                    CUDA_CHECK(cudaMemsetAsync(ws.d_exp_w2[l] + (size_t)e * C * hi, 0, (size_t)C * hi * sizeof(bf16), s));
                    CUDA_CHECK(cudaMemsetAsync(ws.d_exp_w1[l] + (size_t)e * hi * C, 0, (size_t)hi * C * sizeof(bf16), s));
                }
                offset += rows_pad;
            }
            launch_sparse_input_grad_combine(ws.d_dispatch, ti, rpos,
                off_d, ws.d_norm2, NT, cfg.top_k, C, s);
        } else {
            launch_moe_combine_bwd(ws.d_moe, ws.expert_out, ws.topk_idx, ws.topk_gates,
                                   ws.d_dispatch, ws.dg, NT, C, E, s);
            launch_router_bwd2(ws.router_probs, ws.topk_idx, ws.dg, ws.d_rlogits, NT, s);
            if (!opt_aux_free && cfg.balance_alpha > 0.0f) {
                launch_load_balance_grad(ws.router_probs, ws.topk_idx, ws.d_rlogits,
                                         cfg.balance_alpha / cfg.accum_steps, NT, E, s);
            }

            for (int e = 0; e < E; ++e) {
                const bf16* dy_e = ws.d_dispatch + (size_t)e * NT * C;
                lt.bwd_proj_fp8_cached(
                    NT, C, hi, dy_e,
                    ws.layer_h1 + (size_t)e * NT * hi,
                    ws.act_h1_q8_T + (size_t)e * NT * hi, ws.act_inv + (2 + E + e) * 4,
                    params.expert_w2[l] + (size_t)e * C * hi,
                    ws.w2_q8[l] + (size_t)e * C * hi, ws.w2_inv[l],
                    ws.d_exp_w2[l] + (size_t)e * C * hi,
                    ws.d_h1 + (size_t)e * NT * hi, beta, 0.0f, false, s);
                if (opt_relu2) {
                    launch_relu2_bwd(ws.stash_h1 + (size_t)e * NT * hi,
                                    ws.d_h1 + (size_t)e * NT * hi,
                                    ws.d_h1 + (size_t)e * NT * hi, NT * hi, s);
                } else {
                    launch_gelu_bwd(ws.stash_h1 + (size_t)e * NT * hi,
                                    ws.d_h1 + (size_t)e * NT * hi,
                                    ws.d_h1 + (size_t)e * NT * hi, NT * hi, s);
                }
                const bf16* dh_e = ws.d_h1 + (size_t)e * NT * hi;
                lt.bwd_proj_fp8_cached(
                    NT, hi, C, dh_e,
                    ws.norm2_out, ws.act_exp_q8_T, ws.act_inv + 2 * 4,
                    params.expert_w1[l] + (size_t)e * hi * C,
                    ws.w1_q8[l] + (size_t)e * hi * C, ws.w1_inv[l],
                    ws.d_exp_w1[l] + (size_t)e * hi * C,
                    ws.d_norm2, beta, (e == 0) ? 0.0f : 1.0f, false, s);
            }
        }
        // Router weight grad and its contribution to dn2
        lt.generic_bwd_dw(ws.d_rlogits, ws.norm2_out, ws.d_router_w[l], E, C, NT, beta, s);
        GemmDesc dr = {NT, C, E};
        lt.gemm_nn(dr, ws.d_rlogits, params.router_w[l], ws.d_norm2, 1.0f, 1.0f, s);

        if (l == L - 1) {
            launch_reflective_penalty_bwd(ws.norm2_out, ws.mu_running, ws.d_norm2,
                cfg.reflect_lambda / cfg.accum_steps, cfg.reflect_tau_max,
                0.99f, NT, C, s);
        }

        // norm2 backward (+ residual dm) -> grad wrt x2 (in d_moe)
        launch_rmsnorm_bwd(x2, params.norm2_w[l], ws.d_norm2, ws.d_x, ws.d_moe, nullptr, NT, C, s);

        // out projection
        lt.bwd_proj_fp8_cached(
            NT, C, C, ws.d_moe,
            ws.attn_out, ws.act_attn_q8_T, ws.act_inv + 4,
            params.out_w[l], ws.out_q8[l], ws.out_inv[l],
            ws.d_out_w[l], ws.d_attn_out, beta, 0.0f, false, s);

        // attention
        launch_attn_bwd2(ws.qkv_out, params.gamma_raw[l], rope_cos, rope_sin,
                         ws.d_attn_out, ws.d_qkv, ws.q_buf, ws.k_buf, B, H, T, D, C, s, ws.d_h1, ws.d_h1_elems);

        // qkv projection
        lt.bwd_proj_fp8_cached(
            NT, 3 * C, C, ws.d_qkv,
            ws.norm1_out, ws.act_norm1_q8_T, ws.act_inv + 0,
            params.qkv_w[l], ws.qkv_q8[l], ws.qkv_inv[l],
            ws.d_qkv_w[l], ws.d_norm1, beta, 0.0f, false, s);

        // norm1 backward (+ residual grad) -> d_x for the previous layer
        launch_rmsnorm_bwd(xin, params.norm1_w[l], ws.d_norm1, ws.d_moe, ws.d_x, nullptr, NT, C, s);

        if (ustep == cfg.accum_steps - 1) {
            const float* a_l = quant_alpha + (size_t)l * 4;
            mask_and_norm_ternary_gradient(params.qkv_fp32[l],    a_l + 0, ws.d_qkv_w[l],  ws.grad_norm_sq, 3 * C * C,  opt_paper_fid, s);
            mask_and_norm_ternary_gradient(params.out_fp32[l],    a_l + 1, ws.d_out_w[l],  ws.grad_norm_sq, C * C,      opt_paper_fid, s);
            mask_and_norm_ternary_gradient(params.exp_w1_fp32[l], a_l + 2, ws.d_exp_w1[l], ws.grad_norm_sq, E * hi * C, opt_paper_fid, s);
            mask_and_norm_ternary_gradient(params.exp_w2_fp32[l], a_l + 3, ws.d_exp_w2[l], ws.grad_norm_sq, E * C * hi, opt_paper_fid, s);

            launch_grad_norm_sq(ws.d_router_w[l], ws.grad_norm_sq, C * E, s);
        }
    }
    lt.fp8_fwd = false;
    lt.fp8_bwd = false;

    // Embedding lookup gradient
    launch_emb_bwd2(tok_ids, ws.d_x, ws.d_tok_emb, NT, C, s);
    if (ustep == cfg.accum_steps - 1)
        launch_grad_norm_sq(ws.d_tok_emb, ws.grad_norm_sq, Vp * C, s);
}

// ===========================================================================
// JarvisEngine::optimizer_step
// ===========================================================================
void JarvisEngine::optimizer_step() {
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();

    // Step 1: Compute bc1, bc2, clip_coef on device — no CPU readback.
    // prepare_optimizer_step atomically increments ws.adam_step on device,
    // then computes bias-correction factors and clip coefficient.
    launch_prepare_optimizer_step(
        ws.adam_step, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
        ws.grad_norm_sq, cfg.beta1, cfg.beta2, cfg.grad_clip, cfg.lr,
        cfg.warmup_steps, cfg.decay_steps, cfg.min_lr_ratio, cfg.lr_step_offset, s);

    float lr = cfg.lr, b1 = cfg.beta1, b2 = cfg.beta2;
    float eps = cfg.eps, wd = cfg.weight_decay;

    // Step 2: Launch AdamW for all parameter groups using device scalars.
    launch_adamw_fused(params.tok_emb_fp32, params.tok_emb,
                       params.tok_emb_m, params.tok_emb_v,
                       ws.d_tok_emb,
                       lr, b1, b2, eps, wd,
                        ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
                       cfg.vocab_padded * cfg.d_model, s);

    const int L = cfg.n_layers, C = cfg.d_model, E = cfg.n_experts, hi = cfg.expert_hidden;
    if (!opt_paper_fid) {
        CUDA_CHECK(cudaMemsetAsync(quant_alpha, 0, (size_t)4 * L * sizeof(float), s));
    }

    for (int l = 0; l < L; ++l) {
        float* a_l = opt_paper_fid ? nullptr : (quant_alpha + (size_t)l * 4);
        launch_adamw_fused(params.qkv_fp32[l], params.qkv_w[l],
                           params.qkv_m[l], params.qkv_v[l],
                           ws.d_qkv_w[l],
                           lr, b1, b2, eps, wd,
                            ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, 3*C*C, s, a_l ? (a_l + 0) : nullptr);

        launch_adamw_fused(params.out_fp32[l], params.out_w[l],
                           params.out_m[l], params.out_v[l],
                           ws.d_out_w[l],
                           lr, b1, b2, eps, wd,
                            ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, C*C, s, a_l ? (a_l + 1) : nullptr);

        launch_adamw_fused(params.exp_w1_fp32[l], params.expert_w1[l],
                           params.exp_w1_m[l], params.exp_w1_v[l],
                           ws.d_exp_w1[l],
                           lr, b1, b2, eps, wd,
                            ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, E*hi*C, s, a_l ? (a_l + 2) : nullptr);

        launch_adamw_fused(params.exp_w2_fp32[l], params.expert_w2[l],
                           params.exp_w2_m[l], params.exp_w2_v[l],
                           ws.d_exp_w2[l],
                           lr, b1, b2, eps, wd,
                            ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, E*C*hi, s, a_l ? (a_l + 3) : nullptr);

        launch_adamw_fused(params.router_fp32[l], params.router_w[l],
                           params.router_m[l], params.router_v[l],
                           ws.d_router_w[l],
                           lr, b1, b2, eps, 0.0f,
                            ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, C*E, s);
    }

    launch_adamw_fused(params.final_norm_w_fp32, params.final_norm_w,
                       params.final_norm_m, params.final_norm_v,
                       ws.d_final_norm,
                       lr, b1, b2, eps, 0.0f,
                        ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, C, s);
    alpha_ready = !opt_paper_fid;

    // DeepSeek-V3 Auxiliary-Loss-Free dynamic router bias update
    if (opt_aux_free && ws.expert_biases) {
        for (int l = 0; l < L; ++l) {
            const int* cnt_l = (opt_sparse_moe && ws.expert_counts_cache)
                ? (ws.expert_counts_cache + ((size_t)(cfg.accum_steps - 1) * L + l) * E)
                : ws.expert_counts;
            launch_update_expert_biases(
                ws.expert_biases + (size_t)l * E,
                cnt_l,
                cfg.NT(), cfg.top_k, E, 0.005f, s);
        }
    }
}

// ===========================================================================
// JarvisEngine::warmup
// ===========================================================================
void JarvisEngine::warmup(int n_steps) {
    printf("[engine] Warmup (%d steps)...\n", n_steps);
    refresh_runtime_flags();
    get_cublaslt().autotune_algorithms(cfg);

    auto& rt = get_runtime();
    float grad_scale = 1.0f / (float)cfg.accum_steps;

    for (int step = 0; step < n_steps; ++step) {
        CUDA_CHECK(cudaMemsetAsync(ws.grad_norm_sq, 0, sizeof(float), rt.get_stream()));

        if (!weights_quantized) quantize_all_weights();

        for (int us = 0; us < cfg.accum_steps; ++us) {
            forward_microstep(us);
            backward_microstep(us, grad_scale);
        }
        optimizer_step();
        quantize_all_weights();

        rt.sync();
        float loss = 0.0f;
        CUDA_CHECK(cudaMemcpy(&loss, ws.loss, sizeof(float), cudaMemcpyDeviceToHost));
        printf("  warmup step %d  loss=%.4f\n", step + 1, loss);
    }
    printf("[engine] Warmup done.\n");
}

// ===========================================================================
// JarvisEngine::capture_graph
// ===========================================================================
void JarvisEngine::capture_graph() {
    refresh_runtime_flags();
    if (opt_sparse_moe) {
        graph_captured = false;
        printf("[engine] Sparse top-2 MoE uses dynamic expert batches; CUDA Graph disabled.\n");
        return;
    }
    if (!weights_quantized) quantize_all_weights();
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();
    float grad_scale = 1.0f / (float)cfg.accum_steps;

    printf("[engine] Capturing CUDA Graph...\n");
    rt.begin_graph_capture();

    CUDA_CHECK(cudaMemsetAsync(ws.grad_norm_sq, 0, sizeof(float), s));

    for (int us = 0; us < cfg.accum_steps; ++us) {
        forward_microstep(us);
        backward_microstep(us, grad_scale);
    }
    optimizer_step();
    quantize_all_weights();

    rt.end_graph_capture();
    graph_captured = true;
    printf("[engine] CUDA Graph captured.\n");
}

// ===========================================================================
// JarvisEngine::replay
// ===========================================================================
void JarvisEngine::replay() {
    if (!graph_captured)
        throw std::runtime_error("[engine] Graph not captured.");
    get_runtime().replay();
}

// ===========================================================================
// JarvisEngine::train_step
// ===========================================================================
float JarvisEngine::train_step(const int* token_ids, const unsigned char* target_mask,
                               int active_targets) {
    refresh_runtime_flags();
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();

    ws.use_target_mask = target_mask != nullptr;
    ws.active_target_count = ws.use_target_mask ? active_targets : 0;
    if (ws.use_target_mask) {
        if (active_targets <= 0)
            throw std::invalid_argument("Masked training requires at least one active target");
        CUDA_CHECK(cudaMemcpyAsync(ws.target_mask, target_mask,
            (size_t)cfg.NT() * cfg.accum_steps * sizeof(unsigned char),
            cudaMemcpyHostToDevice, s));
    }

    CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, token_ids,
        (size_t)cfg.NT() * cfg.accum_steps * sizeof(int), cudaMemcpyHostToDevice, s));

    if (graph_captured && !ws.use_target_mask) {
        if (!weights_quantized) quantize_all_weights();
        rt.replay();
    } else {
        CUDA_CHECK(cudaMemsetAsync(ws.grad_norm_sq, 0, sizeof(float), s));
        if (!weights_quantized) quantize_all_weights();
        float grad_scale = 1.0f / (float)cfg.accum_steps;
        for (int us = 0; us < cfg.accum_steps; ++us) {
            forward_microstep(us);
            backward_microstep(us, grad_scale);
        }
        optimizer_step();
        quantize_all_weights();
    }

    rt.sync();
    CUDA_CHECK(cudaMemcpy(&step_count, ws.adam_step, sizeof(step_count), cudaMemcpyDeviceToHost));

    // The optimizer records an invalid clipping coefficient when its gradient
    // norm is non-finite. Check it before returning a seemingly valid loss.
    float clip_coef = 0.0f;
    CUDA_CHECK(cudaMemcpy(&clip_coef, ws.d_clip_coef, sizeof(float), cudaMemcpyDeviceToHost));
    if (!std::isfinite(clip_coef))
        throw std::runtime_error("[optimizer] Non-finite gradient norm; skipped optimizer update.");

    float loss = 0.0f;
    CUDA_CHECK(cudaMemcpy(&loss, ws.loss, sizeof(float), cudaMemcpyDeviceToHost));
    return loss;
}

// ===========================================================================
// JarvisEngine::benchmark
// ===========================================================================
float JarvisEngine::benchmark(int n_steps) {
    if (!graph_captured)
        throw std::runtime_error("[engine] Must capture graph first.");
    auto& rt = get_runtime();
    int tps = cfg.batch_size * cfg.seq_len * cfg.accum_steps;
    rt.record_start();
    for (int i = 0; i < n_steps; ++i) rt.replay();
    rt.record_stop();
    float ms = rt.elapsed_ms() / (float)n_steps;
    float tok_s = (float)tps / (ms / 1000.0f);
    printf("[bench] %.3f ms/step  |  %.1f tok/s\n", ms, tok_s);
    return tok_s;
}

// ===========================================================================
// JarvisEngine::profile_step — CUDA-event timing breakdown
// ===========================================================================
void JarvisEngine::profile_step(const int* token_ids, int n_reps,
                                 float& out_fwd_ms, float& out_bwd_ms,
                                 float& out_opt_ms)
{
    refresh_runtime_flags();
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();
    ws.use_target_mask = false;
    ws.active_target_count = 0;

    if (!weights_quantized) quantize_all_weights();

    // Copy tokens to device if not already there
    CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, token_ids,
        (size_t)cfg.NT() * cfg.accum_steps * sizeof(int), cudaMemcpyHostToDevice, s));

    // Create 6 events: start_fwd, end_fwd, start_bwd, end_bwd, start_opt, end_opt
    cudaEvent_t e0, e1, e2, e3, e4, e5;
    auto mkev = [](cudaEvent_t& e) {
        cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    };
    auto mktm = [](cudaEvent_t& e) { cudaEventCreate(&e); };
    mktm(e0); mktm(e1); mktm(e2); mktm(e3); mktm(e4); mktm(e5);

    float total_fwd = 0, total_bwd = 0, total_opt = 0;

    for (int rep = 0; rep < n_reps; ++rep) {
        // Zero grad buffers before first accum step
        zero_grad_buffers(ws, cfg, s);
        cudaMemsetAsync(ws.grad_norm_sq, 0, sizeof(float), s);

        // ---- Forward timing ----
        cudaEventRecord(e0, s);
        for (int u = 0; u < cfg.accum_steps; ++u)
            forward_microstep(u);
        cudaEventRecord(e1, s);

        // ---- Backward timing ----
        cudaEventRecord(e2, s);
        float gs = 1.0f / (float)cfg.accum_steps;
        for (int u = 0; u < cfg.accum_steps; ++u)
            backward_microstep(u, gs);
        cudaEventRecord(e3, s);

        // ---- Optimizer timing ----
        cudaEventRecord(e4, s);
        optimizer_step();
        cudaEventRecord(e5, s);

        cudaStreamSynchronize(s);

        float f, b, o;
        cudaEventElapsedTime(&f, e0, e1);
        cudaEventElapsedTime(&b, e2, e3);
        cudaEventElapsedTime(&o, e4, e5);
        total_fwd += f;
        total_bwd += b;
        total_opt += o;
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaEventDestroy(e4); cudaEventDestroy(e5);

    out_fwd_ms = total_fwd / n_reps;
    out_bwd_ms = total_bwd / n_reps;
    out_opt_ms = total_opt / n_reps;

    printf("[profile] fwd=%.1f ms | bwd=%.1f ms | opt=%.1f ms | total=%.1f ms\n",
           out_fwd_ms, out_bwd_ms, out_opt_ms,
           out_fwd_ms + out_bwd_ms + out_opt_ms);
}


// ===========================================================================
// Checkpoint
// ===========================================================================
void JarvisEngine::save_checkpoint(const char* path) {
    get_runtime().sync();
    CUDA_CHECK(cudaMemcpy(&step_count, ws.adam_step, sizeof(step_count), cudaMemcpyDeviceToHost));
    const std::string temp_path = std::string(path) + ".tmp";
    std::ofstream f(temp_path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot open checkpoint for writing");

    f.write(reinterpret_cast<const char*>(&step_count), sizeof(step_count));

    const int L = cfg.n_layers, C = cfg.d_model, E = cfg.n_experts, hi = cfg.expert_hidden;
    const int Vp = cfg.vocab_padded, H = cfg.n_heads;

    // Use a single fixed chunk buffer (8 MB) to prevent heap fragmentation / std::bad_alloc
    // during frequent multi-gigabyte checkpoint serialization.
    constexpr size_t CHUNK_FLOATS = 2 * 1024 * 1024;
    std::vector<float> chunk(CHUNK_FLOATS);

    auto write_fp32 = [&](const float* dev, size_t n) {
        size_t offset = 0;
        while (offset < n) {
            size_t batch = std::min(n - offset, CHUNK_FLOATS);
            CUDA_CHECK(cudaMemcpy(chunk.data(), dev + offset, batch * sizeof(float), cudaMemcpyDeviceToHost));
            f.write(reinterpret_cast<const char*>(chunk.data()), batch * sizeof(float));
            if (!f) throw std::runtime_error("Checkpoint write failed");
            offset += batch;
        }
    };

    write_fp32(params.tok_emb_fp32, (size_t)Vp * C);
    write_fp32(params.final_norm_w_fp32, C);
    for (int l = 0; l < L; ++l) {
        write_fp32(params.qkv_fp32[l],    (size_t)3*C*C);
        write_fp32(params.out_fp32[l],    (size_t)C*C);
        write_fp32(params.exp_w1_fp32[l], (size_t)E*hi*C);
        write_fp32(params.exp_w2_fp32[l], (size_t)E*C*hi);
        write_fp32(params.norm1_fp32[l],  (size_t)C);
        write_fp32(params.norm2_fp32[l],  (size_t)C);
        write_fp32(params.gamma_raw[l],   (size_t)H);
    }
    // router weights appended at the end (older checkpoints lack this section)
    for (int l = 0; l < L; ++l) write_fp32(params.router_fp32[l], (size_t)E*C);
    write_fp32(params.tok_emb_m, (size_t)Vp*C); write_fp32(params.tok_emb_v, (size_t)Vp*C);
    for (int l = 0; l < L; ++l) {
        write_fp32(params.qkv_m[l], (size_t)3*C*C); write_fp32(params.qkv_v[l], (size_t)3*C*C);
        write_fp32(params.out_m[l], (size_t)C*C); write_fp32(params.out_v[l], (size_t)C*C);
        write_fp32(params.exp_w1_m[l], (size_t)E*hi*C); write_fp32(params.exp_w1_v[l], (size_t)E*hi*C);
        write_fp32(params.exp_w2_m[l], (size_t)E*C*hi); write_fp32(params.exp_w2_v[l], (size_t)E*C*hi);
        write_fp32(params.router_m[l], (size_t)E*C); write_fp32(params.router_v[l], (size_t)E*C);
    }
    write_fp32(params.final_norm_m, C); write_fp32(params.final_norm_v, C);
    f.flush();
    if (!f) throw std::runtime_error("Checkpoint flush failed");
    f.close();
    if (!f) throw std::runtime_error("Checkpoint close failed");
#ifdef _WIN32
    if (!MoveFileExA(temp_path.c_str(), path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        throw std::runtime_error("Checkpoint atomic replace failed");
#else
    if (std::rename(temp_path.c_str(), path) != 0)
        throw std::runtime_error("Checkpoint atomic replace failed");
#endif
    printf("[checkpoint] Saved '%s' step=%d\n", path, step_count);
}

void JarvisEngine::load_checkpoint(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open checkpoint for reading");

    f.read(reinterpret_cast<char*>(&step_count), sizeof(step_count));
    if (!f || step_count < 0) throw std::runtime_error("Invalid checkpoint header");

    const int L = cfg.n_layers, C = cfg.d_model, E = cfg.n_experts, hi = cfg.expert_hidden;
    const int Vp = cfg.vocab_padded, H = cfg.n_heads;

    const size_t core_floats = (size_t)Vp*C + C + (size_t)L *
        (3ULL*C*C + (size_t)C*C + (size_t)E*hi*C + (size_t)E*C*hi + 2ULL*C + H);
    const size_t core_bytes = sizeof(int) + core_floats * sizeof(float);
    const size_t router_floats = (size_t)L*E*C;
    const size_t routed_bytes = core_bytes + router_floats*sizeof(float);
    const size_t adam_floats = (size_t)Vp*C + C + (size_t)L *
        (3ULL*C*C + (size_t)C*C + (size_t)E*hi*C + (size_t)E*C*hi + (size_t)E*C);
    const size_t full_bytes = routed_bytes + 2*adam_floats*sizeof(float);
    const size_t full_bytes_legacy = full_bytes + router_floats*sizeof(float);
    f.seekg(0, std::ios::end);
    const std::streamoff file_bytes = f.tellg();
    const bool has_adam = file_bytes == (std::streamoff)full_bytes ||
                          file_bytes == (std::streamoff)full_bytes_legacy ||
                          file_bytes == (std::streamoff)(full_bytes + sizeof(float)) ||
                          file_bytes == (std::streamoff)(full_bytes_legacy + sizeof(float));
    if (file_bytes != (std::streamoff)core_bytes && file_bytes != (std::streamoff)routed_bytes && !has_adam)
        throw std::runtime_error("Checkpoint size does not match this model");
    f.seekg(sizeof(step_count), std::ios::beg);

    constexpr size_t READ_CHUNK_FLOATS = 2 * 1024 * 1024;
    std::vector<float> read_chunk(READ_CHUNK_FLOATS);

    auto read_fp32 = [&](float* dev, size_t n) {
        size_t offset = 0;
        while (offset < n) {
            size_t batch = std::min(n - offset, READ_CHUNK_FLOATS);
            f.read(reinterpret_cast<char*>(read_chunk.data()), batch * sizeof(float));
            if (!f) throw std::runtime_error("Truncated checkpoint");
            CUDA_CHECK(cudaMemcpy(dev + offset, read_chunk.data(), batch * sizeof(float), cudaMemcpyHostToDevice));
            offset += batch;
        }
    };

    read_fp32(params.tok_emb_fp32, (size_t)Vp * C);
    read_fp32(params.final_norm_w_fp32, C);
    for (int l = 0; l < L; ++l) {
        read_fp32(params.qkv_fp32[l],    (size_t)3*C*C);
        read_fp32(params.out_fp32[l],    (size_t)C*C);
        read_fp32(params.exp_w1_fp32[l], (size_t)E*hi*C);
        read_fp32(params.exp_w2_fp32[l], (size_t)E*C*hi);
        read_fp32(params.norm1_fp32[l],  (size_t)C);
        read_fp32(params.norm2_fp32[l],  (size_t)C);
        read_fp32(params.gamma_raw[l],   (size_t)H);
    }
    // optional router section; if absent keep current router weights
    bool has_router = true;
    for (int l = 0; l < L && has_router; ++l) {
        size_t n = (size_t)E * C;
        f.read(reinterpret_cast<char*>(read_chunk.data()), n * sizeof(float));
        if (!f) { has_router = false; break; }
        CUDA_CHECK(cudaMemcpy(params.router_fp32[l], read_chunk.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (has_adam) {
        read_fp32(params.tok_emb_m, (size_t)Vp*C); read_fp32(params.tok_emb_v, (size_t)Vp*C);
        for (int l = 0; l < L; ++l) {
            read_fp32(params.qkv_m[l], (size_t)3*C*C); read_fp32(params.qkv_v[l], (size_t)3*C*C);
            read_fp32(params.out_m[l], (size_t)C*C); read_fp32(params.out_v[l], (size_t)C*C);
            read_fp32(params.exp_w1_m[l], (size_t)E*hi*C); read_fp32(params.exp_w1_v[l], (size_t)E*hi*C);
            read_fp32(params.exp_w2_m[l], (size_t)E*C*hi); read_fp32(params.exp_w2_v[l], (size_t)E*C*hi);
            read_fp32(params.router_m[l], (size_t)E*C); read_fp32(params.router_v[l], (size_t)E*C);
        }
        read_fp32(params.final_norm_m, C); read_fp32(params.final_norm_v, C);
    }
    CUDA_CHECK(cudaMemcpy(ws.adam_step, &step_count, sizeof(step_count), cudaMemcpyHostToDevice));
    get_runtime().sync();
    // Re-quantize after loading, then refresh BF16 copies of non-ternary params
    alpha_ready = false;
    fp8_weights_ready = false;
    quantize_all_weights();
    {
        cudaStream_t s = get_runtime().get_stream();
        launch_f32_to_bf16(params.tok_emb_fp32, params.tok_emb, (size_t)Vp * C, s);
        launch_f32_to_bf16(params.final_norm_w_fp32, params.final_norm_w, C, s);
        for (int l = 0; l < L; ++l) {
            launch_f32_to_bf16(params.norm1_fp32[l], params.norm1_w[l], C, s);
            launch_f32_to_bf16(params.norm2_fp32[l], params.norm2_w[l], C, s);
            if (has_router) launch_f32_to_bf16(params.router_fp32[l], params.router_w[l], E*C, s);
        }
        get_runtime().sync();
    }
    printf("[checkpoint] Loaded '%s' step=%d\n", path, step_count);
}

// ===========================================================================
// JarvisEngine::destroy
// ===========================================================================
void JarvisEngine::destroy() {
    get_cublaslt().destroy();
    free_workspace(ws, cfg);
    free_params(params, cfg);
    if (rope_cos)             { cudaFree(rope_cos);             rope_cos             = nullptr; }
    if (rope_sin)             { cudaFree(rope_sin);             rope_sin             = nullptr; }
    if (quant_alpha)          { cudaFree(quant_alpha);          quant_alpha          = nullptr; }
    if (sparse_counts_pinned) { cudaFreeHost(sparse_counts_pinned); sparse_counts_pinned = nullptr; }
    destroy_runtime();
    graph_captured = false;
    printf("[engine] Destroyed.\n");
}
