// =============================================================================
// full_engine.cu — Training Loop Orchestrator (Fwd -> Bwd -> Opt -> Ckpt)
// =============================================================================
// Pipeline role: coordinates microstep forward, activation-recomputed backward,
// STE gradient masking/clipping, AdamW/S2 update, aux-free bias update, and
// FP32-compatible checkpoint save/load across all 24 layers.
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
extern void launch_sparse_combine_lsf_stats_fwd(const bf16*, const int*, const int*, const int*, const float*, bf16*, float*, int, int, int, cudaStream_t);
extern void launch_sparse_input_grad_combine(const bf16*, const int*, const int*, const int*, bf16*, int, int, int, cudaStream_t);
extern void launch_sparse_combine_bwd(const bf16*, const bf16*, const int*, const int*, const int*, const float*, bf16*, float*, int, int, int, cudaStream_t);
extern void launch_gelu_fwd_inplace(bf16*, int, cudaStream_t);
extern void launch_gelu_fwd_stash(const bf16*, bf16*, bf16*, int, cudaStream_t);
extern void launch_gelu_bwd(const bf16*, const bf16*, bf16*, int, cudaStream_t);
extern void launch_relu2_fwd_stash(const bf16*, bf16*, bf16*, int, cudaStream_t);
extern void launch_relu2_bwd(const bf16*, const bf16*, bf16*, int, cudaStream_t);
extern void launch_top2_gating(const bf16*, float*, int*, float*, int, int, float, const int*, int, const float*, cudaStream_t);
extern void launch_top2_gating_count(const bf16*, float*, int*, float*, int*, int, int, float, const int*, int, const float*, cudaStream_t, int, int, int, int);
extern void launch_update_expert_biases(float*, const int*, int, int, int, float, cudaStream_t);
extern void launch_update_expert_biases_accum(float*, const int*, int, int, int, int, int, int, float, const int*, int, int, int, cudaStream_t);
extern void launch_expert_offsets_fixed(int*, int, int, cudaStream_t);
extern void launch_zero_expert_tails_cap(bf16*, const int*, const int*, int, int, int, cudaStream_t);

extern void launch_scatter_combine(const bf16*, const bf16*, const int*, const float*,
                                   bf16*, int, int, int, cudaStream_t);
extern void launch_load_balance_loss(const float*, const int*, float*, float, int, int, cudaStream_t);
extern void launch_accumulate_load_balance_loss(const float*, const int*, float*, float, int, int, cudaStream_t);
extern void launch_load_balance_grad(const float*, const int*, bf16*, float, int, int, cudaStream_t);

// ternary.cu (launchers only — NOT #included)
extern void launch_ternary_abs_mean(const float*, float*, int, cudaStream_t);
extern void launch_ternary_quantize(const float*, const float*, bf16*, int, cudaStream_t);
extern void launch_ternary_quantize_fp8(const float*, const float*, bf16*, uint8_t*, float*, int, cudaStream_t);
extern void launch_ternary_ste_mask(const float*, const float*, bf16*, int, cudaStream_t);
extern void launch_ternary_ste_mask_norm_sq(const float*, const float*, bf16*, float*, int, cudaStream_t, float = 1.0f, float = 0.0f);
extern void launch_paper_ternary_quantize(const float*, bf16*, int, cudaStream_t);
extern void launch_paper_ternary_ste_mask(const float*, bf16*, int, cudaStream_t);
extern void launch_paper_ternary_ste_mask_norm_sq(const float*, bf16*, float*, int, cudaStream_t);

// backward.cu
extern void launch_grad_accum(const bf16*, bf16*, float, int, cudaStream_t);
extern void launch_router_bwd(const float*, const float*, const int*, bf16*, int, int, int, cudaStream_t);

// core_kernels.cu / liquid_state_fusion.cu (correct fwd/bwd path)
extern void launch_rmsnorm_fwd(const bf16*, const bf16*, bf16*, bf16*, int, int, cudaStream_t);
extern void launch_add_residual_rmsnorm_fwd(const bf16*, const bf16*, const bf16*, bf16*, bf16*, int, int, cudaStream_t);
extern void launch_rmsnorm_bwd(const bf16*, const bf16*, const bf16*, const bf16*, bf16*, float*, int, int, cudaStream_t);
extern void launch_attn_fwd2(const bf16*, const float*, const float*, const float*, bf16*, bf16*, bf16*, int, int, int, int, int, cudaStream_t, bf16* = nullptr, size_t = 0, bool = false);
extern void launch_attn_bwd2(const bf16*, const float*, const float*, const float*, const bf16*, bf16*, const bf16*, const bf16*, int, int, int, int, int, cudaStream_t, bf16* = nullptr, size_t = 0, bool = false, float* = nullptr, bool = false);
extern void launch_moe_combine_fwd(const bf16*, const bf16*, const int*, const float*, bf16*, int, int, cudaStream_t);
extern void launch_moe_combine_bwd(const bf16*, const bf16*, const int*, const float*, bf16*, float*, int, int, int, cudaStream_t);
extern void launch_router_bwd2(const float*, const int*, const float*, bf16*, int, int, cudaStream_t);
extern void launch_emb_bwd2(const int*, const bf16*, bf16*, int, int, cudaStream_t, bool = false);
extern void launch_f32_to_bf16(const float*, bf16*, int, cudaStream_t);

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
                                           int N, bool paper_fidelity, cudaStream_t s,
                                           float ste_clip = 1.0f, float ewgs_delta = 0.0f) {
    if (paper_fidelity) {
        launch_paper_ternary_ste_mask_norm_sq(fp32, grad, grad_norm_sq, N, s);
        return;
    }
    // alpha_slot already holds absmean(|W|) from forward's quantize_all_weights().
    launch_ternary_ste_mask_norm_sq(fp32, alpha_slot, grad, grad_norm_sq, N, s, ste_clip, ewgs_delta);
}

static inline WeightMasterBuf slice_wm(const WeightMasterBuf& wm, size_t elem_off, size_t n_elems) {
    WeightMasterBuf out;
    out.fmt = wm.fmt;
    out.n   = n_elems;
    size_t elem_sz = (wm.fmt == WFMT_FP32) ? sizeof(float) : sizeof(int16_t);
    out.ptr = reinterpret_cast<uint8_t*>(wm.ptr) + elem_off * elem_sz;
    return out;
}

static inline OptStateBuf slice_opt(const OptStateBuf& o, size_t elem_off, size_t n_elems) {
    OptStateBuf out;
    out.fmt = o.fmt;
    out.n   = n_elems;
    if (o.fmt == OPT_FP32) {
        out.m_q = o.m_q + elem_off * sizeof(float);
        out.v_q = o.v_q + elem_off * sizeof(float);
    } else {
        out.m_q = o.m_q + elem_off;
        out.v_q = o.v_q + elem_off;
        out.m_scale = o.m_scale + (elem_off >> 8);
        out.v_scale = o.v_scale + (elem_off >> 8);
    }
    return out;
}

static bool env_flag(const char* name, bool def_val = false) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    return (v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || std::strcmp(v, "true") == 0);
}

static float env_float(const char* name, float def_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    float x = std::strtof(v, nullptr);
    return std::isfinite(x) ? x : def_val;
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
    bool prev_fp8        = opt_fp8_fwd;
    bool prev_per_exp    = opt_per_expert_alpha;
    opt_sparse_moe       = env_flag("JARVIS_MOE_SPARSE", false);
    opt_relu2            = env_relu2();
    opt_aux_free         = aux_loss_free_enabled(cfg);
    opt_paper_fid        = env_flag("JARVIS_PAPER_FIDELITY", false);
    opt_fp8_fwd          = env_flag("JARVIS_FP8", false);
    opt_fp8_bwd          = env_flag("JARVIS_FP8_BWD", false);
    opt_router_noise     = env_router_noise_std();
    opt_unfreeze_scalars = env_flag("JARVIS_UNFREEZE_SCALARS", cfg.unfreeze_scalars != 0);
    opt_rope_first       = env_flag("JARVIS_ROPE_FIRST", cfg.rope_first != 0);
    opt_per_expert_alpha = env_flag("JARVIS_PER_EXPERT_ALPHA", cfg.per_expert_alpha != 0);
    opt_ste_clip         = env_float("JARVIS_STE_CLIP", cfg.ste_clip);
    opt_ewgs_delta       = env_float("JARVIS_EWGS_DELTA", cfg.ewgs_delta);
    opt_moe_v3_fix       = env_flag("JARVIS_MOE_V3_FIX", cfg.moe_v3_fix != 0);
    opt_hadamard_nvfp4   = env_flag("JARVIS_HADAMARD_NVFP4", cfg.hadamard_nvfp4 != 0);
    opt_fused_nosync     = env_flag("JARVIS_FUSED_NOSYNC", cfg.fused_nosync != 0);
    opt_nosync_moe       = opt_fused_nosync && env_flag("JARVIS_NOSYNC_MOE", true) && (ws.route_cap_pad > 0);
    if ((opt_fp8_fwd && (!prev_fp8 || !fp8_weights_ready)) || (opt_per_expert_alpha != prev_per_exp)) {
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

    parse_vram_format_env();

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

    // Per-matrix ternary AbsMean alphas [L, 2 + 2*E] FP32 (slots: qkv, out, w1[E], w2[E])
    quant_alpha_stride = 2 + 2 * cfg.n_experts;
    CUDA_CHECK(cudaMalloc(&quant_alpha, (size_t)quant_alpha_stride * cfg.n_layers * sizeof(float)));
    CUDA_CHECK(cudaMemset(quant_alpha, 0, (size_t)quant_alpha_stride * cfg.n_layers * sizeof(float)));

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
    const bool use_vf_w = (params.vf_cfg.weight_fmt != WFMT_FP32);
    for (int l = 0; l < L; ++l) {
        float* a_l = quant_alpha + (size_t)l * quant_alpha_stride;
        float* a_w1 = a_l + 2;
        float* a_w2 = a_l + 2 + E;
        const bool use_fp8_w = opt_fp8_fwd && (ws.qkv_q8[l] != nullptr);
        if (!use_vf_w) {
            quantize_weight(params.qkv_fp32[l], a_l + 0, params.qkv_w[l],
                            use_fp8_w ? ws.qkv_q8[l] : nullptr, use_fp8_w ? ws.qkv_inv[l] : nullptr,
                            3*C*C, opt_paper_fid, skip_abs, fp8_amax, s);
            quantize_weight(params.out_fp32[l], a_l + 1, params.out_w[l],
                            use_fp8_w ? ws.out_q8[l] : nullptr, use_fp8_w ? ws.out_inv[l] : nullptr,
                            C*C, opt_paper_fid, skip_abs, fp8_amax, s);
            if (opt_per_expert_alpha) {
                for (int e = 0; e < E; ++e) {
                    quantize_weight(params.exp_w1_fp32[l] + (size_t)e * hi * C, a_w1 + e,
                                    params.expert_w1[l] + (size_t)e * hi * C,
                                    use_fp8_w ? (ws.w1_q8[l] + (size_t)e * hi * C) : nullptr,
                                    use_fp8_w ? ws.w1_inv[l] : nullptr,
                                    hi*C, opt_paper_fid, skip_abs, fp8_amax, s);
                    quantize_weight(params.exp_w2_fp32[l] + (size_t)e * C * hi, a_w2 + e,
                                    params.expert_w2[l] + (size_t)e * C * hi,
                                    use_fp8_w ? (ws.w2_q8[l] + (size_t)e * C * hi) : nullptr,
                                    use_fp8_w ? ws.w2_inv[l] : nullptr,
                                    C*hi, opt_paper_fid, skip_abs, fp8_amax, s);
                }
            } else {
                quantize_weight(params.exp_w1_fp32[l], a_w1, params.expert_w1[l],
                                use_fp8_w ? ws.w1_q8[l] : nullptr, use_fp8_w ? ws.w1_inv[l] : nullptr,
                                E*hi*C, opt_paper_fid, skip_abs, fp8_amax, s);
                quantize_weight(params.exp_w2_fp32[l], a_w2, params.expert_w2[l],
                                use_fp8_w ? ws.w2_q8[l] : nullptr, use_fp8_w ? ws.w2_inv[l] : nullptr,
                                E*C*hi, opt_paper_fid, skip_abs, fp8_amax, s);
            }
        } else {
            auto q_vf = [&](const WeightMasterBuf& wm, float* alpha_slot, bf16* b_out,
                            uint8_t* f8_out, float* f8_inv, int N) {
                if (opt_paper_fid) {
                    launch_wfmt_paper_ternary_quantize(wm, b_out, N, s);
                    if (f8_out) quant_fp8_device(b_out, f8_out, 1, N, false, 0, fp8_amax, f8_inv, s);
                    return;
                }
                if (!skip_abs) launch_wfmt_abs_mean(wm, alpha_slot, N, s);
                launch_wfmt_ternary_quantize(wm, alpha_slot, b_out, f8_out, f8_inv, N, s);
            };
            q_vf(params.qkv_wm[l], a_l + 0, params.qkv_w[l],
                 use_fp8_w ? ws.qkv_q8[l] : nullptr, use_fp8_w ? ws.qkv_inv[l] : nullptr, 3*C*C);
            q_vf(params.out_wm[l], a_l + 1, params.out_w[l],
                 use_fp8_w ? ws.out_q8[l] : nullptr, use_fp8_w ? ws.out_inv[l] : nullptr, C*C);
            if (opt_per_expert_alpha) {
                for (int e = 0; e < E; ++e) {
                    q_vf(slice_wm(params.exp_w1_wm[l], (size_t)e * hi * C, (size_t)hi * C), a_w1 + e,
                         params.expert_w1[l] + (size_t)e * hi * C,
                         use_fp8_w ? (ws.w1_q8[l] + (size_t)e * hi * C) : nullptr,
                         use_fp8_w ? ws.w1_inv[l] : nullptr, hi*C);
                    q_vf(slice_wm(params.exp_w2_wm[l], (size_t)e * C * hi, (size_t)C * hi), a_w2 + e,
                         params.expert_w2[l] + (size_t)e * C * hi,
                         use_fp8_w ? (ws.w2_q8[l] + (size_t)e * C * hi) : nullptr,
                         use_fp8_w ? ws.w2_inv[l] : nullptr, C*hi);
                }
            } else {
                q_vf(params.exp_w1_wm[l], a_w1, params.expert_w1[l],
                     use_fp8_w ? ws.w1_q8[l] : nullptr, use_fp8_w ? ws.w1_inv[l] : nullptr, E*hi*C);
                q_vf(params.exp_w2_wm[l], a_w2, params.expert_w2[l],
                     use_fp8_w ? ws.w2_q8[l] : nullptr, use_fp8_w ? ws.w2_inv[l] : nullptr, E*C*hi);
            }
        }
    }
    weights_quantized = true;
    fp8_weights_ready = opt_fp8_fwd;
    get_cublaslt().invalidate_nvfp4_cache();
}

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

    // FP8 forward when JARVIS_FP8=1 using pre-quantized weight cache (or NVFP4 dual-write recompute cache)
    const bool use_fp8_bwd = lt.fp8_fwd && lt.fp8_bwd && (NT >= 64) && ((NT % 16) == 0);
    const bool use_nvfp4_bwd = (!lt.fp8_fwd) && lt.nvfp4_fwd && lt.nvfp4_bwd && (NT >= 64) && ((NT % 32) == 0);
    const bool cache_bwd_x = (!is_fwd) && (use_fp8_bwd || use_nvfp4_bwd);
    launch_rmsnorm_fwd(xin, P.norm1_w[l], ws.norm1_out, stash_dst, NT, C, s);
    if (cache_bwd_x) {
        lt.gemm_fp8_cached_dual(NT, 3*C, C, ws.norm1_out, P.qkv_w[l], ws.qkv_q8[l], ws.qkv_inv[l],
                                ws.qkv_out, ws.act_norm1_q8_T, ws.act_inv + 0, s);
    } else {
        lt.gemm_fp8_cached(NT, 3*C, C, ws.norm1_out, P.qkv_w[l], ws.qkv_q8[l], ws.qkv_inv[l], ws.qkv_out, s);
    }
    launch_attn_fwd2(ws.qkv_out, P.gamma_raw[l], E.rope_cos, E.rope_sin, ws.attn_out, ws.q_buf, ws.k_buf,
                     B, H, T, D, C, s, ws.d_h1, ws.d_h1_elems, E.opt_rope_first);
    if (cache_bwd_x) {
        lt.gemm_fp8_cached_dual(NT, C, C, ws.attn_out, P.out_w[l], ws.out_q8[l], ws.out_inv[l],
                                ws.layer_x2, ws.act_attn_q8_T, ws.act_inv + 4, s, false, E.opt_hadamard_nvfp4);
    } else {
        lt.gemm_fp8_cached(NT, C, C, ws.attn_out, P.out_w[l], ws.out_q8[l], ws.out_inv[l], ws.layer_x2, s,
                           false, E.opt_hadamard_nvfp4);
    }
    if (E.opt_fused_nosync) {
        launch_add_residual_rmsnorm_fwd(xin, ws.layer_x2, P.norm2_w[l], x2, ws.norm2_out, NT, C, s);
    } else {
        launch_add_residual(xin, ws.layer_x2, x2, NT * C, s);
        launch_rmsnorm_fwd(x2, P.norm2_w[l], ws.norm2_out, nullptr, NT, C, s);
    }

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
        const bool nosync = E.opt_nosync_moe && (ws.route_cap_pad > 0);

        if (is_fwd || !has_cache) {
            lt.router_fwd(ws.norm2_out, P.router_w[l], ws.router_logits, NT, C, Ee, s);
            CUDA_CHECK(cudaMemsetAsync(cnt_d, 0, (size_t)Ee * sizeof(int), s));
            launch_top2_gating_count(ws.router_logits, rp, ti, tg, cnt_d, NT, Ee,
                                     E.opt_router_noise, ws.adam_step, l, bias_l, s,
                                     E.opt_moe_v3_fix ? 1 : 0, cfg.sched_mode, cfg.decay_steps, cfg.lr_step_offset);
            if (nosync) {
                launch_expert_offsets_fixed(off_d, Ee, ws.route_cap_pad, s);
            } else {
                launch_expert_offsets(cnt_d, off_d, Ee, s);
                if (is_fwd) read_expert_counts(cnt_d, hcnt, Ee, s);
            }
            launch_sparse_dispatch(ws.norm2_out, ti, ws.dispatch_x, rpos,
                                   ws.route_write, off_d, NT, cfg.top_k, Ee, C, s);
        } else {
            launch_sparse_dispatch_cached(ws.norm2_out, ti, rpos, ws.dispatch_x,
                                          off_d, NT, cfg.top_k, C, s);
        }
        if (nosync) {
            launch_zero_expert_tails_cap(ws.dispatch_x, cnt_d, off_d, Ee, ws.route_cap_pad, C, s);
        } else {
            launch_zero_expert_tails(ws.dispatch_x, cnt_d, off_d, Ee, C, s);
        }
        int offset = 0;
        for (int e = 0; e < Ee; ++e) {
            const int rows = nosync ? ws.route_cap_pad : hcnt[e];
            const int rows_pad = nosync ? ws.route_cap_pad : ((rows + 31) & ~31);
            if (rows > 0) {
                bf16* h1 = ws.layer_h1 + (size_t)offset * hi;
                bf16* pre = ws.stash_h1 + (size_t)offset * hi;
                bf16* x = ws.dispatch_x + (size_t)offset * C;
                const bool cache_exp = (!is_fwd) && (rows_pad >= 64) &&
                    ((lt.fp8_fwd && lt.fp8_bwd) || ((!lt.fp8_fwd) && lt.nvfp4_fwd && lt.nvfp4_bwd && ((rows_pad & 31) == 0)));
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
                const bool fuse_w2_relu2 = E.opt_relu2 && (is_fwd || lt.nvfp4_bwd) &&
                    lt.can_nvfp4_fuse_relu2(rows_pad, C, hi);
                if (E.opt_relu2) {
                    if (!fuse_w2_relu2)
                        launch_relu2_fwd_stash(h1, pre, h1, rows_pad * hi, s);
                } else {
                    launch_gelu_fwd_stash(h1, pre, h1, rows_pad * hi, s);
                }
                if (cache_exp) {
                    lt.gemm_fp8_cached_dual(rows_pad, C, hi, h1,
                        P.expert_w2[l] + (size_t)e * C * hi,
                        ws.w2_q8[l] + (size_t)e * C * hi, ws.w2_inv[l],
                        ws.expert_out + (size_t)offset * C,
                        ws.act_h1_q8_T + (size_t)offset * hi, ws.act_inv + (2 + Ee + e) * 4, s,
                        fuse_w2_relu2, E.opt_hadamard_nvfp4);
                } else {
                    lt.gemm_fp8_cached(rows_pad, C, hi, h1,
                        P.expert_w2[l] + (size_t)e * C * hi,
                        ws.w2_q8[l] + (size_t)e * C * hi, ws.w2_inv[l],
                        ws.expert_out + (size_t)offset * C, s,
                        fuse_w2_relu2, E.opt_hadamard_nvfp4);
                }
            }
            offset += rows_pad;
        }
        if (E.opt_fused_nosync && is_fwd) {
            launch_sparse_combine_lsf_stats_fwd(ws.expert_out, ti, rpos,
                                                off_d, tg, ws.moe_out, ws.lsf_alpha,
                                                NT, cfg.top_k, C, s);
        } else {
            launch_sparse_combine_fwd(ws.expert_out, nullptr, ti, rpos,
                                      off_d, tg, ws.moe_out,
                                      NT, cfg.top_k, C, s);
        }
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
            } else if (cache_bwd_x && use_nvfp4_bwd && e == 0) {
                lt.gemm_fp8_cached_dual(NT, hi, C, ws.norm2_out,
                                        P.expert_w1[l] + (size_t)e * hi * C,
                                        ws.w1_q8[l] + (size_t)e * hi * C, ws.w1_inv[l],
                                        ws.layer_h1 + (size_t)e * NT * hi,
                                        ws.act_exp_q8_T, ws.act_inv + 2 * 4, s);
            } else {
                lt.gemm_fp8_cached(NT, hi, C, ws.norm2_out,
                                   P.expert_w1[l] + (size_t)e * hi * C,
                                   ws.w1_q8[l] + (size_t)e * hi * C, ws.w1_inv[l],
                                   ws.layer_h1 + (size_t)e * NT * hi, s);
            }
            const bool fuse_w2_relu2 = E.opt_relu2 && (is_fwd || lt.nvfp4_bwd) &&
                lt.can_nvfp4_fuse_relu2(NT, C, hi);
            if (E.opt_relu2) {
                if (!fuse_w2_relu2) {
                    launch_relu2_fwd_stash(ws.layer_h1 + (size_t)e * NT * hi,
                                          ws.stash_h1 + (size_t)e * NT * hi,
                                          ws.layer_h1 + (size_t)e * NT * hi, NT * hi, s);
                }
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
                                        ws.act_inv + (2 + Ee + e) * 4, s, fuse_w2_relu2);
            } else {
                lt.gemm_fp8_cached(NT, C, hi,
                                   ws.layer_h1 + (size_t)e * NT * hi,
                                   P.expert_w2[l] + (size_t)e * C * hi,
                                   ws.w2_q8[l] + (size_t)e * C * hi, ws.w2_inv[l],
                                   ws.expert_out + (size_t)e * NT * C, s, fuse_w2_relu2);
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
            launch_reflective_penalty(ws.norm2_out, ws.mu_running, ws.l_reflect, ws.refl_scratch,
                                      cfg.reflect_lambda / cfg.accum_steps,
                                      cfg.reflect_tau_max, 0.99f, NT, C, s);
        }

        const float* d_vs = opt_unfreeze_scalars ? params.lsf_vscale[l] : nullptr;
        if (opt_fused_nosync && opt_sparse_moe) {
            launch_finish_lsf_alpha(ws.lsf_alpha, cfg.lsf_var_scale, cfg.lsf_alpha_min, cfg.lsf_alpha_max,
                                    NT, C, kLsfReduceBlocks, s, d_vs);
        } else {
            launch_compute_lsf_alpha(ws.moe_out, cfg.lsf_var_scale, cfg.lsf_alpha_min, cfg.lsf_alpha_max,
                                     ws.lsf_alpha, NT, C, s, d_vs);
        }
        if (opt_fused_nosync) {
            launch_lsf_fwd(ws.moe_out, ws.lsf_alpha, ws.lsf_h + (size_t)l * B * C, ws.layer_x,
                           B, T, C, s, true, ws.layer_x2);
        } else {
            launch_lsf_fwd(ws.moe_out, ws.lsf_alpha, ws.lsf_h + (size_t)l * B * C, ws.layer_x, B, T, C, s);
            launch_add_residual(ws.layer_x2, ws.layer_x, ws.layer_x, NT * C, s);
        }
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
    const bool default_vf = params.vf_cfg.is_default();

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
        layer_core(*this, l, xin, false, ustep);
        const bf16* x2 = ws.layer_x2;

        const float* d_vs = opt_unfreeze_scalars ? params.lsf_vscale[l] : nullptr;
        float* d_vs_acc   = opt_unfreeze_scalars ? ws.d_lsf_vscale[l] : nullptr;
        if (ustep == 0 && opt_unfreeze_scalars) {
            CUDA_CHECK(cudaMemsetAsync(ws.d_norm1_f[l], 0, (size_t)C * sizeof(float), s));
            CUDA_CHECK(cudaMemsetAsync(ws.d_norm2_f[l], 0, (size_t)C * sizeof(float), s));
            CUDA_CHECK(cudaMemsetAsync(ws.d_gamma[l],   0, (size_t)H * sizeof(float), s));
            CUDA_CHECK(cudaMemsetAsync(ws.d_lsf_vscale[l], 0, sizeof(float), s));
        }
        launch_compute_lsf_alpha(ws.moe_out, cfg.lsf_var_scale, cfg.lsf_alpha_min, cfg.lsf_alpha_max,
                                 ws.lsf_alpha, NT, C, s, d_vs);
        bf16* lsf_state = ws.lsf_h + (size_t)l * B * C;
        CUDA_CHECK(cudaMemsetAsync(lsf_state, 0, (size_t)B * C * sizeof(bf16), s));
        launch_lsf_fwd(ws.moe_out, ws.lsf_alpha, lsf_state, ws.layer_x, B, T, C, s, opt_fused_nosync, nullptr);
        float* grad_alpha = ws.lsf_alpha + kLsfAlphaGradOffset;
        CUDA_CHECK(cudaMemsetAsync(grad_alpha, 0, sizeof(float), s));
        launch_lsf_bwd(ws.d_x, ws.moe_out, ws.layer_x, ws.lsf_alpha,
                       ws.d_moe, grad_alpha, B, T, C, s, opt_fused_nosync);
        launch_lsf_alpha_bwd(ws.moe_out, ws.lsf_alpha, grad_alpha, ws.d_moe,
                             cfg.lsf_var_scale, cfg.lsf_alpha_min, cfg.lsf_alpha_max,
                             NT, C, s, d_vs, d_vs_acc);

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
            const bool nosync = opt_nosync_moe && (ws.route_cap_pad > 0);

            launch_sparse_combine_bwd(ws.d_moe, ws.expert_out, ti,
                rpos, off_d, tg,
                ws.d_dispatch, ws.dg, NT, cfg.top_k, C, s);
            if (nosync) {
                launch_zero_expert_tails_cap(ws.d_dispatch, cnt_d, off_d, E, ws.route_cap_pad, C, s);
            } else {
                launch_zero_expert_tails(ws.d_dispatch, cnt_d, off_d, E, C, s);
            }
            launch_router_bwd2(rp, ti, ws.dg, ws.d_rlogits, NT, E, s);
            if (!opt_aux_free && cfg.balance_alpha > 0.0f) {
                launch_load_balance_grad(rp, ti, ws.d_rlogits,
                                         cfg.balance_alpha / cfg.accum_steps, NT, E, s);
            }
            CUDA_CHECK(cudaMemsetAsync(ws.d_norm2, 0, (size_t)NT * C * sizeof(bf16), s));
            int offset = 0;
            for (int e = 0; e < E; ++e) {
                const int rows = nosync ? ws.route_cap_pad : counts[e];
                const int rows_pad = nosync ? ws.route_cap_pad : ((rows + 31) & ~31);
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
                        ws.d_exp_w2[l] + (size_t)e * C * hi, dh_e, beta, 0.0f, false, s,
                        opt_hadamard_nvfp4);
                    if (opt_relu2) {
                        const bool fused_w2_relu2 = lt.nvfp4_bwd && lt.can_nvfp4_fuse_relu2(rows_pad, C, hi);
                        launch_relu2_bwd(fused_w2_relu2 ? h1 : h1_pre, dh_e, dh_e, rows_pad * hi, s);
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
            launch_router_bwd2(ws.router_probs, ws.topk_idx, ws.dg, ws.d_rlogits, NT, E, s);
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
                    const bool fused_w2_relu2 = lt.nvfp4_bwd && lt.can_nvfp4_fuse_relu2(NT, C, hi);
                    const bf16* pre_ptr = (fused_w2_relu2 ? ws.layer_h1 : ws.stash_h1) + (size_t)e * NT * hi;
                    launch_relu2_bwd(pre_ptr,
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
        lt.generic_bwd_dw(ws.d_rlogits, ws.norm2_out, ws.d_router_w[l], E, C, NT, beta, s);
        GemmDesc dr = {NT, C, E};
        lt.gemm_nn(dr, ws.d_rlogits, params.router_w[l], ws.d_norm2, 1.0f, 1.0f, s);

        if (l == L - 1) {
            launch_reflective_penalty_bwd(ws.norm2_out, ws.mu_running, ws.refl_scratch, ws.d_norm2,
                cfg.reflect_lambda / cfg.accum_steps, cfg.reflect_tau_max,
                0.99f, NT, C, s);
        }

        launch_rmsnorm_bwd(x2, params.norm2_w[l], ws.d_norm2, ws.d_x, ws.d_moe,
                           opt_unfreeze_scalars ? ws.d_norm2_f[l] : nullptr, NT, C, s);

        lt.bwd_proj_fp8_cached(
            NT, C, C, ws.d_moe,
            ws.attn_out, ws.act_attn_q8_T, ws.act_inv + 4,
            params.out_w[l], ws.out_q8[l], ws.out_inv[l],
            ws.d_out_w[l], ws.d_attn_out, beta, 0.0f, false, s, opt_hadamard_nvfp4);

        launch_attn_bwd2(ws.qkv_out, params.gamma_raw[l], rope_cos, rope_sin,
                         ws.d_attn_out, ws.d_qkv, ws.q_buf, ws.k_buf, B, H, T, D, C, s,
                         ws.d_h1, ws.d_h1_elems,
                         opt_rope_first, opt_unfreeze_scalars ? ws.d_gamma[l] : nullptr, opt_fused_nosync);

        lt.bwd_proj_fp8_cached(
            NT, 3 * C, C, ws.d_qkv,
            ws.norm1_out, ws.act_norm1_q8_T, ws.act_inv + 0,
            params.qkv_w[l], ws.qkv_q8[l], ws.qkv_inv[l],
            ws.d_qkv_w[l], ws.d_norm1, beta, 0.0f, false, s);

        launch_rmsnorm_bwd(xin, params.norm1_w[l], ws.d_norm1, ws.d_moe, ws.d_x,
                           opt_unfreeze_scalars ? ws.d_norm1_f[l] : nullptr, NT, C, s);

        if (ustep == cfg.accum_steps - 1) {
            const float* a_l = quant_alpha + (size_t)l * quant_alpha_stride;
            const float* a_w1 = a_l + 2;
            const float* a_w2 = a_l + 2 + E;
            if (default_vf) {
                mask_and_norm_ternary_gradient(params.qkv_fp32[l], a_l + 0, ws.d_qkv_w[l], ws.grad_norm_sq, 3 * C * C, opt_paper_fid, s, opt_ste_clip, opt_ewgs_delta);
                mask_and_norm_ternary_gradient(params.out_fp32[l], a_l + 1, ws.d_out_w[l], ws.grad_norm_sq, C * C, opt_paper_fid, s, opt_ste_clip, opt_ewgs_delta);
                if (opt_per_expert_alpha) {
                    for (int e = 0; e < E; ++e) {
                        mask_and_norm_ternary_gradient(params.exp_w1_fp32[l] + (size_t)e * hi * C, a_w1 + e, ws.d_exp_w1[l] + (size_t)e * hi * C, ws.grad_norm_sq, hi * C, opt_paper_fid, s, opt_ste_clip, opt_ewgs_delta);
                        mask_and_norm_ternary_gradient(params.exp_w2_fp32[l] + (size_t)e * C * hi, a_w2 + e, ws.d_exp_w2[l] + (size_t)e * C * hi, ws.grad_norm_sq, C * hi, opt_paper_fid, s, opt_ste_clip, opt_ewgs_delta);
                    }
                } else {
                    mask_and_norm_ternary_gradient(params.exp_w1_fp32[l], a_w1, ws.d_exp_w1[l], ws.grad_norm_sq, E * hi * C, opt_paper_fid, s, opt_ste_clip, opt_ewgs_delta);
                    mask_and_norm_ternary_gradient(params.exp_w2_fp32[l], a_w2, ws.d_exp_w2[l], ws.grad_norm_sq, E * C * hi, opt_paper_fid, s, opt_ste_clip, opt_ewgs_delta);
                }
                launch_grad_norm_sq(ws.d_router_w[l], ws.grad_norm_sq, C * E, s);
            } else {
                const float fixed_th = opt_paper_fid ? 1.0f : 0.0f;
                const float* a0 = opt_paper_fid ? nullptr : (a_l + 0);
                const float* a1 = opt_paper_fid ? nullptr : (a_l + 1);
                launch_wfmt_ternary_ste_mask_norm_sq(params.qkv_wm[l], a0, fixed_th, ws.d_qkv_w[l], ws.grad_norm_sq, 3 * C * C, s, opt_ste_clip, opt_ewgs_delta);
                launch_wfmt_ternary_ste_mask_norm_sq(params.out_wm[l], a1, fixed_th, ws.d_out_w[l], ws.grad_norm_sq, C * C, s, opt_ste_clip, opt_ewgs_delta);
                if (opt_per_expert_alpha) {
                    for (int e = 0; e < E; ++e) {
                        const float* ae1 = opt_paper_fid ? nullptr : (a_w1 + e);
                        const float* ae2 = opt_paper_fid ? nullptr : (a_w2 + e);
                        launch_wfmt_ternary_ste_mask_norm_sq(slice_wm(params.exp_w1_wm[l], (size_t)e * hi * C, (size_t)hi * C), ae1, fixed_th, ws.d_exp_w1[l] + (size_t)e * hi * C, ws.grad_norm_sq, hi * C, s, opt_ste_clip, opt_ewgs_delta);
                        launch_wfmt_ternary_ste_mask_norm_sq(slice_wm(params.exp_w2_wm[l], (size_t)e * C * hi, (size_t)C * hi), ae2, fixed_th, ws.d_exp_w2[l] + (size_t)e * C * hi, ws.grad_norm_sq, C * hi, s, opt_ste_clip, opt_ewgs_delta);
                    }
                } else {
                    const float* a2 = opt_paper_fid ? nullptr : a_w1;
                    const float* a3 = opt_paper_fid ? nullptr : a_w2;
                    launch_wfmt_ternary_ste_mask_norm_sq(params.exp_w1_wm[l], a2, fixed_th, ws.d_exp_w1[l], ws.grad_norm_sq, E * hi * C, s, opt_ste_clip, opt_ewgs_delta);
                    launch_wfmt_ternary_ste_mask_norm_sq(params.exp_w2_wm[l], a3, fixed_th, ws.d_exp_w2[l], ws.grad_norm_sq, E * C * hi, s, opt_ste_clip, opt_ewgs_delta);
                }
                launch_grad_norm_sq(ws.d_router_w[l], ws.grad_norm_sq, C * E, s);
            }
            if (opt_unfreeze_scalars) {
                launch_grad_norm_sq_f32(ws.d_norm1_f[l], ws.grad_norm_sq, C, s);
                launch_grad_norm_sq_f32(ws.d_norm2_f[l], ws.grad_norm_sq, C, s);
                launch_grad_norm_sq_f32(ws.d_gamma[l],   ws.grad_norm_sq, H, s);
                launch_grad_norm_sq_f32(ws.d_lsf_vscale[l], ws.grad_norm_sq, 1, s);
            }
        }
    }
    lt.fp8_fwd = false;
    lt.fp8_bwd = false;

    launch_emb_bwd2(tok_ids, ws.d_x, ws.d_tok_emb, NT, C, s, opt_fused_nosync);
    if (ustep == cfg.accum_steps - 1)
        launch_grad_norm_sq(ws.d_tok_emb, ws.grad_norm_sq, Vp * C, s);
}

// ===========================================================================
// JarvisEngine::optimizer_step
// ===========================================================================
void JarvisEngine::optimizer_step() {
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();
    const bool default_vf = params.vf_cfg.is_default();
    const int L = cfg.n_layers, C = cfg.d_model, H = cfg.n_heads, E = cfg.n_experts, hi = cfg.expert_hidden, Vp = cfg.vocab_padded;
    float lr = cfg.lr, b1 = cfg.beta1, b2 = cfg.beta2;
    float eps = cfg.eps, wd = cfg.weight_decay;

    if (default_vf) {
        launch_prepare_optimizer_step(
            ws.adam_step, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
            ws.grad_norm_sq, cfg.beta1, cfg.beta2, cfg.grad_clip, cfg.lr,
            cfg.warmup_steps, cfg.decay_steps, cfg.min_lr_ratio, cfg.lr_step_offset, s,
            cfg.sched_mode);

        launch_adamw_fused(params.tok_emb_fp32, params.tok_emb,
                           params.tok_emb_m, params.tok_emb_v,
                           ws.d_tok_emb, lr, b1, b2, eps, wd,
                           ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, Vp * C, s);

        if (!opt_paper_fid) {
            CUDA_CHECK(cudaMemsetAsync(quant_alpha, 0, (size_t)quant_alpha_stride * L * sizeof(float), s));
        }
        for (int l = 0; l < L; ++l) {
            float* a_l = opt_paper_fid ? nullptr : (quant_alpha + (size_t)l * quant_alpha_stride);
            float* a_w1 = a_l ? (a_l + 2) : nullptr;
            float* a_w2 = a_l ? (a_l + 2 + E) : nullptr;
            launch_adamw_fused(params.qkv_fp32[l], params.qkv_w[l], params.qkv_m[l], params.qkv_v[l],
                               ws.d_qkv_w[l], lr, b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, 3*C*C, s, a_l ? (a_l + 0) : nullptr);
            launch_adamw_fused(params.out_fp32[l], params.out_w[l], params.out_m[l], params.out_v[l],
                               ws.d_out_w[l], lr, b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, C*C, s, a_l ? (a_l + 1) : nullptr);
            if (opt_per_expert_alpha) {
                for (int e = 0; e < E; ++e) {
                    launch_adamw_fused(params.exp_w1_fp32[l] + (size_t)e*hi*C, params.expert_w1[l] + (size_t)e*hi*C,
                                       params.exp_w1_m[l] + (size_t)e*hi*C, params.exp_w1_v[l] + (size_t)e*hi*C,
                                       ws.d_exp_w1[l] + (size_t)e*hi*C, lr, b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, hi*C, s, a_w1 ? (a_w1 + e) : nullptr);
                    launch_adamw_fused(params.exp_w2_fp32[l] + (size_t)e*C*hi, params.expert_w2[l] + (size_t)e*C*hi,
                                       params.exp_w2_m[l] + (size_t)e*C*hi, params.exp_w2_v[l] + (size_t)e*C*hi,
                                       ws.d_exp_w2[l] + (size_t)e*C*hi, lr, b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, C*hi, s, a_w2 ? (a_w2 + e) : nullptr);
                }
            } else {
                launch_adamw_fused(params.exp_w1_fp32[l], params.expert_w1[l], params.exp_w1_m[l], params.exp_w1_v[l],
                                   ws.d_exp_w1[l], lr, b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, E*hi*C, s, a_w1);
                launch_adamw_fused(params.exp_w2_fp32[l], params.expert_w2[l], params.exp_w2_m[l], params.exp_w2_v[l],
                                   ws.d_exp_w2[l], lr, b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, E*C*hi, s, a_w2);
            }
            launch_adamw_fused(params.router_fp32[l], params.router_w[l], params.router_m[l], params.router_v[l],
                               ws.d_router_w[l], lr, b1, b2, eps, 0.0f, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, C*E, s);
        }
        launch_adamw_fused(params.final_norm_w_fp32, params.final_norm_w, params.final_norm_m, params.final_norm_v,
                           ws.d_final_norm, lr, b1, b2, eps, 0.0f, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, C, s);
        alpha_ready = !opt_paper_fid;
    } else {
        launch_prepare_optimizer_step(
            ws.adam_step, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
            ws.grad_norm_sq, cfg.beta1, cfg.beta2, cfg.grad_clip, cfg.lr,
            cfg.warmup_steps, cfg.decay_steps, cfg.min_lr_ratio, cfg.lr_step_offset, s,
            cfg.sched_mode);
        if (!opt_paper_fid) {
            CUDA_CHECK(cudaMemsetAsync(quant_alpha, 0, (size_t)quant_alpha_stride * L * sizeof(float), s));
        }
        launch_opt_update(params.tok_emb_wm, params.tok_emb, params.tok_emb_opt,
                          ws.d_tok_emb, b1, b2, eps, wd,
                          ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
                          ws.adam_step, 1000u, Vp * C, s);
        for (int l = 0; l < L; ++l) {
            float* a_l = opt_paper_fid ? nullptr : (quant_alpha + (size_t)l * quant_alpha_stride);
            float* a_w1 = a_l ? (a_l + 2) : nullptr;
            float* a_w2 = a_l ? (a_l + 2 + E) : nullptr;
            launch_opt_update(params.qkv_wm[l], params.qkv_w[l], params.qkv_opt[l], ws.d_qkv_w[l], b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, ws.adam_step, 100u + l*16 + 0, 3*C*C, s, a_l ? (a_l + 0) : nullptr);
            launch_opt_update(params.out_wm[l], params.out_w[l], params.out_opt[l], ws.d_out_w[l], b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, ws.adam_step, 100u + l*16 + 1, C*C, s, a_l ? (a_l + 1) : nullptr);
            if (opt_per_expert_alpha) {
                for (int e = 0; e < E; ++e) {
                    launch_opt_update(slice_wm(params.exp_w1_wm[l], (size_t)e*hi*C, (size_t)hi*C),
                                      params.expert_w1[l] + (size_t)e*hi*C,
                                      slice_opt(params.exp_w1_opt[l], (size_t)e*hi*C, (size_t)hi*C),
                                      ws.d_exp_w1[l] + (size_t)e*hi*C, b1, b2, eps, wd,
                                      ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, ws.adam_step,
                                      100u + l*16 + 2 + (uint32_t)e, hi*C, s, a_w1 ? (a_w1 + e) : nullptr);
                    launch_opt_update(slice_wm(params.exp_w2_wm[l], (size_t)e*C*hi, (size_t)C*hi),
                                      params.expert_w2[l] + (size_t)e*C*hi,
                                      slice_opt(params.exp_w2_opt[l], (size_t)e*C*hi, (size_t)C*hi),
                                      ws.d_exp_w2[l] + (size_t)e*C*hi, b1, b2, eps, wd,
                                      ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, ws.adam_step,
                                      100u + l*16 + 2 + (uint32_t)(E + e), C*hi, s, a_w2 ? (a_w2 + e) : nullptr);
                }
            } else {
                launch_opt_update(params.exp_w1_wm[l], params.expert_w1[l], params.exp_w1_opt[l], ws.d_exp_w1[l], b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, ws.adam_step, 100u + l*16 + 2, E*hi*C, s, a_w1);
                launch_opt_update(params.exp_w2_wm[l], params.expert_w2[l], params.exp_w2_opt[l], ws.d_exp_w2[l], b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, ws.adam_step, 100u + l*16 + 3, E*C*hi, s, a_w2);
            }
            launch_opt_update(params.router_wm[l], params.router_w[l], params.router_opt[l], ws.d_router_w[l], b1, b2, eps, 0.0f, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, ws.adam_step, 100u + l*16 + 15, C*E, s);
        }
        WeightMasterBuf fn_wm;
        fn_wm.ptr = params.final_norm_w_fp32;
        fn_wm.fmt = WFMT_FP32;
        fn_wm.n   = (size_t)C;
        launch_opt_update(fn_wm, params.final_norm_w, params.final_norm_opt,
                          ws.d_final_norm, b1, b2, eps, 0.0f,
                          ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
                          ws.adam_step, 2000u, C, s);
        alpha_ready = !opt_paper_fid;
    }

    if (opt_unfreeze_scalars) {
        for (int l = 0; l < L; ++l) {
            launch_adamw_fp32_small(params.norm1_fp32[l], params.norm1_w[l], params.norm1_m[l], params.norm1_v[l],
                                    ws.d_norm1_f[l], b1, b2, eps, 0.0f, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, C, s);
            launch_adamw_fp32_small(params.norm2_fp32[l], params.norm2_w[l], params.norm2_m[l], params.norm2_v[l],
                                    ws.d_norm2_f[l], b1, b2, eps, 0.0f, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, C, s);
            launch_adamw_fp32_small(params.gamma_raw[l], nullptr, params.gamma_m[l], params.gamma_v[l],
                                    ws.d_gamma[l], b1, b2, eps, 0.0f, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, H, s);
            launch_adamw_fp32_small(params.lsf_vscale[l], nullptr, params.lsf_vm[l], params.lsf_vv[l],
                                    ws.d_lsf_vscale[l], b1, b2, eps, 0.0f, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, 1, s);
        }
    }

    if (opt_aux_free && ws.expert_biases) {
        if (opt_moe_v3_fix && opt_sparse_moe && ws.expert_counts_cache) {
            for (int l = 0; l < L; ++l) {
                launch_update_expert_biases_accum(
                    ws.expert_biases + (size_t)l * E, ws.expert_counts_cache, l, L,
                    cfg.accum_steps, cfg.NT(), cfg.top_k, E, 0.001f,
                    ws.adam_step, cfg.sched_mode, cfg.decay_steps, cfg.lr_step_offset, s);
            }
        } else {
            for (int l = 0; l < L; ++l) {
                const int* cnt_l = (opt_sparse_moe && ws.expert_counts_cache)
                    ? (ws.expert_counts_cache + ((size_t)(cfg.accum_steps - 1) * L + l) * E)
                    : ws.expert_counts;
                launch_update_expert_biases(
                    ws.expert_biases + (size_t)l * E,
                    cnt_l, cfg.NT(), cfg.top_k, E, 0.005f, s);
            }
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
    cudaStream_t s_ckpt = get_runtime().get_stream();
    auto write_wm = [&](const WeightMasterBuf& wm, size_t n) {
        if (wm.fmt == WFMT_FP32) { write_fp32(reinterpret_cast<const float*>(wm.ptr), n); return; }
        std::vector<float> tmp(n);
        download_weight_master_fp32(wm, tmp.data(), n, s_ckpt);
        f.write(reinterpret_cast<const char*>(tmp.data()), n * sizeof(float));
        if (!f) throw std::runtime_error("Checkpoint write failed");
    };
    auto write_opt = [&](const OptStateBuf& o, size_t n) {
        if (o.fmt == OPT_FP32) {
            write_fp32(reinterpret_cast<const float*>(o.m_q), n);
            write_fp32(reinterpret_cast<const float*>(o.v_q), n);
            return;
        }
        std::vector<float> tm(n), tv(n);
        download_opt_state_fp32(o, tm.data(), tv.data(), n, s_ckpt);
        f.write(reinterpret_cast<const char*>(tm.data()), n * sizeof(float));
        f.write(reinterpret_cast<const char*>(tv.data()), n * sizeof(float));
        if (!f) throw std::runtime_error("Checkpoint write failed");
    };

    write_wm(params.tok_emb_wm, (size_t)Vp * C);
    write_fp32(params.final_norm_w_fp32, C);
    for (int l = 0; l < L; ++l) {
        write_wm(params.qkv_wm[l],    (size_t)3*C*C);
        write_wm(params.out_wm[l],    (size_t)C*C);
        write_wm(params.exp_w1_wm[l], (size_t)E*hi*C);
        write_wm(params.exp_w2_wm[l], (size_t)E*C*hi);
        write_fp32(params.norm1_fp32[l],  (size_t)C);
        write_fp32(params.norm2_fp32[l],  (size_t)C);
        write_fp32(params.gamma_raw[l],   (size_t)H);
    }
    for (int l = 0; l < L; ++l) write_wm(params.router_wm[l], (size_t)E*C);
    write_opt(params.tok_emb_opt, (size_t)Vp*C);
    for (int l = 0; l < L; ++l) {
        write_opt(params.qkv_opt[l],    (size_t)3*C*C);
        write_opt(params.out_opt[l],    (size_t)C*C);
        write_opt(params.exp_w1_opt[l], (size_t)E*hi*C);
        write_opt(params.exp_w2_opt[l], (size_t)E*C*hi);
        write_opt(params.router_opt[l], (size_t)E*C);
    }
    write_opt(params.final_norm_opt, C);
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
    cudaStream_t s_load = get_runtime().get_stream();
    auto read_wm = [&](const WeightMasterBuf& wm, size_t n) {
        if (wm.fmt == WFMT_FP32) { read_fp32(reinterpret_cast<float*>(wm.ptr), n); return; }
        std::vector<float> tmp(n);
        f.read(reinterpret_cast<char*>(tmp.data()), n * sizeof(float));
        if (!f) throw std::runtime_error("Truncated checkpoint");
        upload_weight_master_fp32(wm, tmp.data(), n, s_load);
    };
    auto read_opt = [&](const OptStateBuf& o, size_t n) {
        if (o.fmt == OPT_FP32) {
            read_fp32(reinterpret_cast<float*>(o.m_q), n);
            read_fp32(reinterpret_cast<float*>(o.v_q), n);
            return;
        }
        std::vector<float> tm(n), tv(n);
        f.read(reinterpret_cast<char*>(tm.data()), n * sizeof(float));
        f.read(reinterpret_cast<char*>(tv.data()), n * sizeof(float));
        if (!f) throw std::runtime_error("Truncated checkpoint");
        upload_opt_state_fp32(o, tm.data(), tv.data(), n, s_load);
    };

    read_wm(params.tok_emb_wm, (size_t)Vp * C);
    read_fp32(params.final_norm_w_fp32, C);
    for (int l = 0; l < L; ++l) {
        read_wm(params.qkv_wm[l],    (size_t)3*C*C);
        read_wm(params.out_wm[l],    (size_t)C*C);
        read_wm(params.exp_w1_wm[l], (size_t)E*hi*C);
        read_wm(params.exp_w2_wm[l], (size_t)E*C*hi);
        read_fp32(params.norm1_fp32[l],  (size_t)C);
        read_fp32(params.norm2_fp32[l],  (size_t)C);
        read_fp32(params.gamma_raw[l],   (size_t)H);
    }
    bool has_router = true;
    for (int l = 0; l < L && has_router; ++l) {
        size_t n = (size_t)E * C;
        f.read(reinterpret_cast<char*>(read_chunk.data()), n * sizeof(float));
        if (!f) { has_router = false; break; }
        upload_weight_master_fp32(params.router_wm[l], read_chunk.data(), n, s_load);
    }
    if (has_adam) {
        read_opt(params.tok_emb_opt, (size_t)Vp*C);
        for (int l = 0; l < L; ++l) {
            read_opt(params.qkv_opt[l],    (size_t)3*C*C);
            read_opt(params.out_opt[l],    (size_t)C*C);
            read_opt(params.exp_w1_opt[l], (size_t)E*hi*C);
            read_opt(params.exp_w2_opt[l], (size_t)E*C*hi);
            read_opt(params.router_opt[l], (size_t)E*C);
        }
        read_opt(params.final_norm_opt, C);
    }
    CUDA_CHECK(cudaMemcpy(ws.adam_step, &step_count, sizeof(step_count), cudaMemcpyHostToDevice));
    get_runtime().sync();
    alpha_ready = false;
    fp8_weights_ready = false;
    quantize_all_weights();
    {
        cudaStream_t s = get_runtime().get_stream();
        launch_wfmt_to_bf16(params.tok_emb_wm, params.tok_emb, (size_t)Vp * C, s);
        launch_f32_to_bf16(params.final_norm_w_fp32, params.final_norm_w, C, s);
        for (int l = 0; l < L; ++l) {
            launch_f32_to_bf16(params.norm1_fp32[l], params.norm1_w[l], C, s);
            launch_f32_to_bf16(params.norm2_fp32[l], params.norm2_w[l], C, s);
            if (has_router)
                launch_wfmt_to_bf16(params.router_wm[l], params.router_w[l], E*C, s);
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
