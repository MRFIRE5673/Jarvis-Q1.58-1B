// =============================================================================
// full_engine.cu — Zero-Flag Production Training Orchestrator (No w_bf16!)
// =============================================================================
// - Direct int16_sr -> NVFP4 W+W^T & FP8 LM head caching (-1,058 MiB VRAM on E=4)
// - Per-expert NVFP4 cache slots for E=2..16 (zero pointer-slicing overhead)
// - Persists lsf_vscale[L] and expert_biases[L, E] in checkpoints (legacy compat)
// - Supports lightweight inference-only JT2B mode (init_infer)
// =============================================================================
#include "full_engine.h"
#include "moe.h"
#include "liquid_state_fusion.h"
#include "optimizer.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <stdexcept>
#include <fstream>
#include <vector>
#include <cstring>
#include <string>
#include <cstdlib>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

// cuda_engine_kernels.cu
extern void launch_tok_emb_fwd_i16(const int*, const int16_t*, bf16*, int, int, cudaStream_t);
extern void launch_online_xent_bwd(bf16*, const int*, const unsigned char*, float*,
                                   int, int, int, int, int, int, cudaStream_t);
extern void launch_add_residual(const bf16*, const bf16*, bf16*, int, cudaStream_t);
extern void launch_grad_norm_sq(const bf16*, float*, int, cudaStream_t);
extern void launch_combine_aux_loss(float*, const float*, const float*, cudaStream_t);

// core_kernels.cu
extern void launch_build_rope_tables(float*, float*, int, int, float, cudaStream_t);
extern void launch_rmsnorm_fwd(const bf16*, const bf16*, bf16*, bf16*, int, int, cudaStream_t);
extern void launch_rmsnorm_bwd(const bf16*, const bf16*, const bf16*, const bf16*, bf16*, float*, int, int, cudaStream_t);
extern void launch_attn_fwd2(const bf16*, const float*, const float*, const float*, bf16*, bf16*, bf16*, int, int, int, int, int, cudaStream_t, bf16* = nullptr, size_t = 0);
extern void launch_attn_bwd2(const bf16*, const float*, const float*, const float*, const bf16*, bf16*, const bf16*, const bf16*, int, int, int, int, int, cudaStream_t, bf16* = nullptr, size_t = 0, float* = nullptr);
extern void launch_router_bwd2(const float*, const int*, const float*, bf16*, int, int, cudaStream_t);
extern void launch_emb_bwd2(const int*, const bf16*, bf16*, int, int, cudaStream_t);
extern void launch_f32_to_bf16(const float*, bf16*, int, cudaStream_t);

static JarvisEngine g_engine;
JarvisEngine& get_engine() { return g_engine; }

static void read_expert_counts(const int* dev_counts, int* host_counts, int experts, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(host_counts, dev_counts,
                               (size_t)experts * sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void JarvisEngine::init(const JarvisConfig& config, int device) {
    cfg = config;
    infer_only = false;
    weights_quantized = false;
    alpha_ready       = false;

    if (cfg.n_experts < 2 || cfg.n_experts > 16)
        throw std::invalid_argument("n_experts must be in [2, 16]");

    printf("=== Jarvis-Q1.58 Production Engine Init ===\n");
    printf("  L=%d C=%d H=%d D=%d E=%d K=%d hi=%d freeze_backbone=%d\n",
           cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.head_dim,
           cfg.n_experts, cfg.top_k, cfg.expert_hidden, cfg.freeze_backbone);
    printf("  B=%d T=%d Vpad=%d accum=%d lr=%.2e b2=%.2f wd=%.2f sched=wsd\n",
           cfg.batch_size, cfg.seq_len, cfg.vocab_padded, cfg.accum_steps,
           cfg.lr, cfg.beta2, cfg.weight_decay);

    init_runtime(device);
    auto& rt = get_runtime();

    alloc_params(params, cfg);
    alloc_workspace(ws, cfg);
    ws.use_target_mask = false;
    ws.active_target_count = 0;

    size_t rope_sz = (size_t)cfg.seq_len * cfg.head_dim * sizeof(float);
    CUDA_CHECK(cudaMalloc(&rope_cos, rope_sz));
    CUDA_CHECK(cudaMalloc(&rope_sin, rope_sz));

    CUDA_CHECK(cudaMalloc(&quant_alpha, (size_t)kAlphaStride * cfg.n_layers * sizeof(float)));
    CUDA_CHECK(cudaMemset(quant_alpha, 0, (size_t)kAlphaStride * cfg.n_layers * sizeof(float)));

    CUDA_CHECK(cudaHostAlloc(&sparse_counts_pinned,
                             (size_t)cfg.accum_steps * cfg.n_layers * cfg.n_experts * sizeof(int),
                             cudaHostAllocDefault));
    memset(sparse_counts_pinned, 0,
           (size_t)cfg.accum_steps * cfg.n_layers * cfg.n_experts * sizeof(int));

    launch_build_rope_tables(rope_cos, rope_sin, cfg.seq_len, cfg.head_dim, 10000.0f, rt.get_stream());
    get_cublaslt().init(cfg);

    int zero = 0;
    CUDA_CHECK(cudaMemcpy(ws.adam_step, &zero, sizeof(int), cudaMemcpyHostToDevice));
    rt.sync();
    printf("=== Init complete. ===\n");
}

void JarvisEngine::init_infer(const JarvisConfig& config, int device) {
    cfg = config;
    infer_only = true;
    init_runtime(device);
    printf("[engine] Lightweight JT2B inference mode initialized (0 training/opt/grad/NVFP4 allocs).\n");
}

// Directly pack int16_sr master weights into per-matrix/per-expert NVFP4 W+W^T & FP8 LM head
void JarvisEngine::quantize_all_weights() {
    cudaStream_t s = get_runtime().get_stream();
    auto& lt = get_cublaslt();
    const int L  = cfg.n_layers;
    const int C  = cfg.d_model;
    const int E  = cfg.n_experts;
    const int hi = cfg.expert_hidden;
    const bool skip_abs = alpha_ready;
    const bool freeze = (cfg.freeze_backbone != 0);

    lt.invalidate_nvfp4_cache();
    for (int l = 0; l < L; ++l) {
        float* a_l = quant_alpha + (size_t)l * kAlphaStride;
        if (!freeze || !alpha_ready) {
            if (!skip_abs) {
                launch_wfmt_abs_mean(params.qkv_wm[l], a_l + 0, 3 * C * C, s);
                launch_wfmt_abs_mean(params.out_wm[l], a_l + 1, C * C, s);
            }
            lt.cache_ternary_nvfp4_dual(params.qkv_wm[l].ptr, a_l + 0, 3 * C, C, s);
            lt.cache_ternary_nvfp4_dual(params.out_wm[l].ptr, a_l + 1, C, C, s);
        } else {
            auto keep = [&](const int16_t* key) {
                auto it = lt.nvfp4_w_cache.find(key);
                if (it != lt.nvfp4_w_cache.end()) {
                    it->second.epoch_w  = lt.nvfp4_epoch;
                    it->second.epoch_wT = lt.nvfp4_epoch;
                }
            };
            keep(params.qkv_wm[l].ptr);
            keep(params.out_wm[l].ptr);
        }

        // Shared layer alpha across E experts (matches existing AbsMean math),
        // cached under per-expert pointers so GEMM calls need zero pointer slicing.
        if (!skip_abs) {
            launch_wfmt_abs_mean(params.exp_w1_wm[l], a_l + 2, E * hi * C, s);
            launch_wfmt_abs_mean(params.exp_w2_wm[l], a_l + 3, E * C * hi, s);
        }
        for (int e = 0; e < E; ++e) {
            lt.cache_ternary_nvfp4_dual(params.exp_w1_wm[l].ptr + (size_t)e * hi * C, a_l + 2, hi, C, s);
            lt.cache_ternary_nvfp4_dual(params.exp_w2_wm[l].ptr + (size_t)e * C * hi, a_l + 3, C, hi, s);
        }
    }
    if (!freeze || !alpha_ready) {
        lt.cache_lm_fp8_i16(params.tok_emb_wm.ptr, cfg.vocab_padded, C, s);
    } else {
        lt.lm_w_epoch  = lt.nvfp4_epoch;
        lt.lm_wT_epoch = lt.nvfp4_epoch;
    }
    weights_quantized = true;
}

static void layer_core(JarvisEngine& E, int l, const bf16* xin, bool is_fwd, int ustep) {
    auto& ws = E.ws; auto& P = E.params; const auto& cfg = E.cfg;
    auto& lt = get_cublaslt();
    cudaStream_t s = get_runtime().get_stream();
    const int NT = cfg.NT(), C = cfg.d_model, H = cfg.n_heads, D = cfg.head_dim;
    const int Ee = cfg.n_experts, hi = cfg.expert_hidden, B = cfg.batch_size, T = cfg.seq_len;
    const bool freeze = (cfg.freeze_backbone != 0);
    const float* a_l = E.quant_alpha + (size_t)l * JarvisEngine::kAlphaStride;
    bf16* x2 = ws.layer_x2;
    bf16* stash_dst = is_fwd ? (ws.stash_x + (size_t)l * NT * C) : nullptr;
    const bool cache_backbone = (!is_fwd) && (!freeze) && lt.nvfp4_ok && (NT >= 64) && ((NT & 31) == 0);

    launch_rmsnorm_fwd(xin, P.norm1_w[l], ws.norm1_out, stash_dst, NT, C, s);
    if (cache_backbone) {
        lt.gemm_nvfp4_cached_dual(NT, 3*C, C, ws.norm1_out, P.qkv_wm[l].ptr, a_l + 0, ws.w_tmp_bf16,
                                  ws.qkv_out, ws.act_norm1_q8_T, ws.act_inv + 0, s);
    } else {
        lt.gemm_nvfp4_cached(NT, 3*C, C, ws.norm1_out, P.qkv_wm[l].ptr, a_l + 0, ws.w_tmp_bf16, ws.qkv_out, s);
    }
    launch_attn_fwd2(ws.qkv_out, P.gamma_raw[l], E.rope_cos, E.rope_sin,
                     ws.attn_out, ws.q_buf, ws.k_buf,
                     B, H, T, D, C, s, ws.d_h1, ws.d_h1_elems);
    if (cache_backbone) {
        lt.gemm_nvfp4_cached_dual(NT, C, C, ws.attn_out, P.out_wm[l].ptr, a_l + 1, ws.w_tmp_bf16,
                                  ws.layer_x2, ws.act_attn_q8_T, ws.act_inv + 4, s);
    } else {
        lt.gemm_nvfp4_cached(NT, C, C, ws.attn_out, P.out_wm[l].ptr, a_l + 1, ws.w_tmp_bf16, ws.layer_x2, s);
    }
    launch_add_residual(xin, ws.layer_x2, x2, NT * C, s);
    launch_rmsnorm_fwd(x2, P.norm2_w[l], ws.norm2_out, nullptr, NT, C, s);

    const int slot = ustep * cfg.n_layers + l;
    float* rp    = ws.route_probs_cache + (size_t)slot * NT * Ee;
    int*   ti    = ws.topk_idx_cache + (size_t)slot * NT * cfg.top_k;
    float* tg    = ws.topk_gates_cache + (size_t)slot * NT * cfg.top_k;
    int*   rpos  = ws.route_pos_cache + (size_t)slot * NT * cfg.top_k;
    int*   cnt_d = ws.expert_counts_cache + (size_t)slot * Ee;
    int*   off_d = ws.expert_offsets_cache + (size_t)slot * (Ee + 1);
    int*   hcnt  = E.sparse_counts_pinned + (size_t)slot * Ee;

    if (is_fwd) {
        lt.router_fwd(ws.norm2_out, P.router_w[l], ws.router_logits, NT, C, Ee, s);
        CUDA_CHECK(cudaMemsetAsync(cnt_d, 0, (size_t)Ee * sizeof(int), s));
        launch_top2_gating_count(ws.router_logits, rp, ti, tg, cnt_d, NT, Ee,
                                 cfg.router_noise, ws.adam_step, l,
                                 ws.expert_biases + (size_t)l * Ee, s,
                                 cfg.sched_mode, cfg.decay_steps, cfg.lr_step_offset);
        launch_expert_offsets(cnt_d, off_d, Ee, s);
        read_expert_counts(cnt_d, hcnt, Ee, s);
        launch_sparse_dispatch(ws.norm2_out, ti, ws.dispatch_x, rpos,
                               ws.route_write, off_d, NT, cfg.top_k, Ee, C, s);
    } else {
        launch_sparse_dispatch_cached(ws.norm2_out, ti, rpos, ws.dispatch_x, off_d, NT, cfg.top_k, C, s);
    }
    launch_zero_expert_tails(ws.dispatch_x, cnt_d, off_d, Ee, C, s);

    int offset = 0;
    for (int e = 0; e < Ee; ++e) {
        const int rows = hcnt[e];
        const int rows_pad = (rows + 31) & ~31;
        if (rows > 0) {
            bf16* h1  = ws.layer_h1 + (size_t)offset * hi;
            bf16* pre = ws.stash_h1 + (size_t)offset * hi;
            bf16* x   = ws.dispatch_x + (size_t)offset * C;
            const int16_t* w1_i16_e = P.exp_w1_wm[l].ptr + (size_t)e * hi * C;
            const int16_t* w2_i16_e = P.exp_w2_wm[l].ptr + (size_t)e * C * hi;
            const bool cache_exp = (!is_fwd) && lt.nvfp4_ok && (rows_pad >= 64) && ((rows_pad & 31) == 0);

            if (cache_exp) {
                lt.gemm_nvfp4_cached_dual(rows_pad, hi, C, x, w1_i16_e, a_l + 2, ws.w_tmp_bf16,
                                          h1, ws.act_exp_q8_T + (size_t)offset * C,
                                          ws.act_inv + (2 + e) * 4, s);
            } else {
                lt.gemm_nvfp4_cached(rows_pad, hi, C, x, w1_i16_e, a_l + 2, ws.w_tmp_bf16, h1, s);
            }

            const bool fuse_w2_relu2 = lt.can_nvfp4_fuse_relu2(rows_pad, C, hi);
            if (!fuse_w2_relu2) {
                launch_relu2_fwd_stash(h1, pre, h1, rows_pad * hi, s);
            }

            if (cache_exp) {
                lt.gemm_nvfp4_cached_dual(rows_pad, C, hi, h1, w2_i16_e, a_l + 3, ws.w_tmp_bf16,
                                          ws.expert_out + (size_t)offset * C,
                                          ws.act_h1_q8_T + (size_t)offset * hi,
                                          ws.act_inv + (2 + Ee + e) * 4, s, fuse_w2_relu2);
            } else {
                lt.gemm_nvfp4_cached(rows_pad, C, hi, h1, w2_i16_e, a_l + 3, ws.w_tmp_bf16,
                                     ws.expert_out + (size_t)offset * C, s, fuse_w2_relu2);
            }
        }
        offset += rows_pad;
    }
    launch_sparse_combine_fwd(ws.expert_out, nullptr, ti, rpos, off_d, tg, ws.moe_out, NT, cfg.top_k, C, s);
}

void JarvisEngine::forward_microstep(int ustep) {
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();
    auto& lt = get_cublaslt();

    const int NT = cfg.NT(), L = cfg.n_layers, C = cfg.d_model;
    const int B = cfg.batch_size, T = cfg.seq_len, Vp = cfg.vocab_padded;
    const int* tok_ids = ws.token_ids + (size_t)ustep * NT;

    launch_tok_emb_fwd_i16(tok_ids, params.tok_emb_wm.ptr, ws.layer_x, NT, C, s);
    CUDA_CHECK(cudaMemsetAsync(ws.lsf_h, 0, (size_t)L * B * C * sizeof(bf16), s));
    CUDA_CHECK(cudaMemsetAsync(ws.l_reflect, 0, sizeof(float), s));

    for (int l = 0; l < L; ++l) {
        layer_core(*this, l, ws.layer_x, true, ustep);

        if (l == L - 1) {
            launch_reflective_penalty(ws.norm2_out, ws.mu_running, ws.l_reflect, ws.refl_scratch,
                                      cfg.reflect_lambda / cfg.accum_steps,
                                      cfg.reflect_tau_max, 0.99f, NT, C, s);
        }

        launch_compute_lsf_alpha(ws.moe_out, cfg.lsf_var_scale, cfg.lsf_alpha_min, cfg.lsf_alpha_max,
                                 ws.lsf_alpha, NT, C, s, params.lsf_vscale[l]);
        launch_lsf_fwd(ws.moe_out, ws.lsf_alpha, ws.lsf_h + (size_t)l * B * C, ws.layer_x, B, T, C, s);
        launch_add_residual(ws.layer_x2, ws.layer_x, ws.layer_x, NT * C, s);
    }

    launch_rmsnorm_fwd(ws.layer_x, params.final_norm_w, ws.layer_x2, nullptr, NT, C, s);
    lt.lm_head(ws.layer_x2, params.tok_emb_wm.ptr, ws.logits, NT, C, Vp, s);
    const unsigned char* target_mask = ws.use_target_mask
        ? ws.target_mask + (size_t)ustep * NT : nullptr;
    launch_online_xent_bwd(ws.logits, tok_ids, target_mask, ws.loss, B, T, Vp,
                           cfg.accum_steps, ws.active_target_count, ustep, s);
    launch_combine_aux_loss(ws.loss, nullptr, ws.l_reflect, s);
}

void JarvisEngine::backward_microstep(int ustep, float /*grad_scale*/) {
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();
    auto& lt = get_cublaslt();

    const int NT = cfg.NT(), L = cfg.n_layers, C = cfg.d_model, E = cfg.n_experts;
    const int hi = cfg.expert_hidden, Vp = cfg.vocab_padded;
    const int B = cfg.batch_size, T = cfg.seq_len, H = cfg.n_heads, D = cfg.head_dim;
    const float beta = (ustep == 0) ? 0.0f : 1.0f;
    const bool freeze = (cfg.freeze_backbone != 0);
    const int* tok_ids = ws.token_ids + (size_t)ustep * NT;

    // --- LM head + final norm ---
    lt.lm_head_bwd_dx(ws.logits, params.tok_emb_wm.ptr, ws.d_x, NT, C, Vp, s);
    if (!freeze) {
        lt.lm_head_bwd_dw(ws.logits, ws.layer_x2, ws.d_tok_emb, NT, C, Vp, beta, s);
        if (ustep == 0) CUDA_CHECK(cudaMemsetAsync(ws.d_final_norm_f, 0, (size_t)C * sizeof(float), s));
        launch_rmsnorm_bwd(ws.layer_x, params.final_norm_w, ws.d_x, nullptr, ws.d_x,
                           ws.d_final_norm_f, NT, C, s);
        launch_f32_to_bf16(ws.d_final_norm_f, ws.d_final_norm, C, s);
    } else {
        launch_rmsnorm_bwd(ws.layer_x, params.final_norm_w, ws.d_x, nullptr, ws.d_x, nullptr, NT, C, s);
    }

    // --- layers, reversed ---
    for (int l = L - 1; l >= 0; --l) {
        const bf16* xin = ws.stash_x + (size_t)l * NT * C;
        layer_core(*this, l, xin, false, ustep);
        const bf16* x2 = ws.layer_x2;
        const float* a_l = quant_alpha + (size_t)l * kAlphaStride;

        if (!freeze && ustep == 0) {
            CUDA_CHECK(cudaMemsetAsync(ws.d_norm1_f[l],    0, (size_t)C * sizeof(float), s));
            CUDA_CHECK(cudaMemsetAsync(ws.d_norm2_f[l],    0, (size_t)C * sizeof(float), s));
            CUDA_CHECK(cudaMemsetAsync(ws.d_gamma[l],      0, (size_t)H * sizeof(float), s));
            CUDA_CHECK(cudaMemsetAsync(ws.d_lsf_vscale[l], 0, sizeof(float), s));
        }

        launch_compute_lsf_alpha(ws.moe_out, cfg.lsf_var_scale, cfg.lsf_alpha_min, cfg.lsf_alpha_max,
                                 ws.lsf_alpha, NT, C, s, params.lsf_vscale[l]);
        bf16* lsf_state = ws.lsf_h + (size_t)l * B * C;
        CUDA_CHECK(cudaMemsetAsync(lsf_state, 0, (size_t)B * C * sizeof(bf16), s));
        launch_lsf_fwd(ws.moe_out, ws.lsf_alpha, lsf_state, ws.layer_x, B, T, C, s);
        float* grad_alpha = ws.lsf_alpha + kLsfAlphaGradOffset;
        CUDA_CHECK(cudaMemsetAsync(grad_alpha, 0, sizeof(float), s));
        launch_lsf_bwd(ws.d_x, ws.moe_out, ws.layer_x, ws.lsf_alpha,
                       ws.d_moe, grad_alpha, B, T, C, s);
        launch_lsf_alpha_bwd(ws.moe_out, ws.lsf_alpha, grad_alpha, ws.d_moe,
                             cfg.lsf_var_scale, cfg.lsf_alpha_min, cfg.lsf_alpha_max,
                             NT, C, s, params.lsf_vscale[l],
                             freeze ? nullptr : ws.d_lsf_vscale[l]);

        const int slot = ustep * L + l;
        const float* rp     = ws.route_probs_cache + (size_t)slot * NT * E;
        const int*   ti     = ws.topk_idx_cache + (size_t)slot * NT * cfg.top_k;
        const float* tg     = ws.topk_gates_cache + (size_t)slot * NT * cfg.top_k;
        const int*   rpos   = ws.route_pos_cache + (size_t)slot * NT * cfg.top_k;
        const int*   cnt_d  = ws.expert_counts_cache + (size_t)slot * E;
        const int*   off_d  = ws.expert_offsets_cache + (size_t)slot * (E + 1);
        const int*   counts = sparse_counts_pinned + (size_t)slot * E;

        launch_sparse_combine_bwd(ws.d_moe, ws.expert_out, ti, rpos, off_d, tg,
                                  ws.d_dispatch, ws.dg, NT, cfg.top_k, C, s);
        launch_zero_expert_tails(ws.d_dispatch, cnt_d, off_d, E, C, s);
        launch_router_bwd2(rp, ti, ws.dg, ws.d_rlogits, NT, E, s);

        CUDA_CHECK(cudaMemsetAsync(ws.d_norm2, 0, (size_t)NT * C * sizeof(bf16), s));
        int offset = 0;
        for (int e = 0; e < E; ++e) {
            const int rows = counts[e];
            const int rows_pad = (rows + 31) & ~31;
            if (rows > 0) {
                const bf16* dy_e   = ws.d_dispatch + (size_t)offset * C;
                bf16*       dh_e   = ws.d_h1 + (size_t)offset * hi;
                const bf16* h1     = ws.layer_h1 + (size_t)offset * hi;
                const bf16* h1_pre = ws.stash_h1 + (size_t)offset * hi;
                const int16_t* w2_i16_e = params.exp_w2_wm[l].ptr + (size_t)e * C * hi;
                const int16_t* w1_i16_e = params.exp_w1_wm[l].ptr + (size_t)e * hi * C;

                lt.bwd_proj_nvfp4_cached(
                    rows_pad, C, hi, dy_e,
                    h1, ws.act_h1_q8_T + (size_t)offset * hi, ws.act_inv + (2 + E + e) * 4,
                    w2_i16_e, a_l + 3, ws.w_tmp_bf16,
                    ws.d_exp_w2[l] + (size_t)e * C * hi, dh_e,
                    beta, 0.0f, false, false, s);

                const bool fused_w2_relu2 = lt.can_nvfp4_fuse_relu2(rows_pad, C, hi);
                launch_relu2_bwd(fused_w2_relu2 ? h1 : h1_pre, dh_e, dh_e, rows_pad * hi, s);

                const bf16* x_e = ws.dispatch_x + (size_t)offset * C;
                lt.bwd_proj_nvfp4_cached(
                    rows_pad, hi, C, dh_e,
                    x_e, ws.act_exp_q8_T + (size_t)offset * C, ws.act_inv + (2 + e) * 4,
                    w1_i16_e, a_l + 2, ws.w_tmp_bf16,
                    ws.d_exp_w1[l] + (size_t)e * hi * C,
                    ws.d_dispatch + (size_t)offset * C,
                    beta, 0.0f, false, false, s);
            } else if (ustep == 0) {
                CUDA_CHECK(cudaMemsetAsync(ws.d_exp_w2[l] + (size_t)e * C * hi, 0, (size_t)C * hi * sizeof(bf16), s));
                CUDA_CHECK(cudaMemsetAsync(ws.d_exp_w1[l] + (size_t)e * hi * C, 0, (size_t)hi * C * sizeof(bf16), s));
            }
            offset += rows_pad;
        }
        launch_sparse_input_grad_combine(ws.d_dispatch, ti, rpos, off_d, ws.d_norm2, NT, cfg.top_k, C, s);

        lt.generic_bwd_dw(ws.d_rlogits, ws.norm2_out, ws.d_router_w[l], E, C, NT, beta, s);
        lt.gemm_nn({NT, C, E}, ws.d_rlogits, params.router_w[l], ws.d_norm2, 1.0f, 1.0f, s);

        if (l == L - 1) {
            launch_reflective_penalty_bwd(ws.norm2_out, ws.mu_running, ws.refl_scratch, ws.d_norm2,
                                          cfg.reflect_lambda / cfg.accum_steps, cfg.reflect_tau_max,
                                          0.99f, NT, C, s);
        }

        launch_rmsnorm_bwd(x2, params.norm2_w[l], ws.d_norm2, ws.d_x, ws.d_moe,
                           freeze ? nullptr : ws.d_norm2_f[l], NT, C, s);

        lt.bwd_proj_nvfp4_cached(
            NT, C, C, ws.d_moe,
            freeze ? nullptr : ws.attn_out,
            freeze ? nullptr : ws.act_attn_q8_T,
            freeze ? nullptr : (ws.act_inv + 4),
            params.out_wm[l].ptr, a_l + 1, ws.w_tmp_bf16,
            freeze ? nullptr : ws.d_out_w[l], ws.d_attn_out,
            beta, 0.0f, false, freeze, s);

        launch_attn_bwd2(ws.qkv_out, params.gamma_raw[l], rope_cos, rope_sin,
                         ws.d_attn_out, ws.d_qkv, ws.q_buf, ws.k_buf, B, H, T, D, C, s,
                         ws.d_h1, ws.d_h1_elems, freeze ? nullptr : ws.d_gamma[l]);

        lt.bwd_proj_nvfp4_cached(
            NT, 3 * C, C, ws.d_qkv,
            freeze ? nullptr : ws.norm1_out,
            freeze ? nullptr : ws.act_norm1_q8_T,
            freeze ? nullptr : (ws.act_inv + 0),
            params.qkv_wm[l].ptr, a_l + 0, ws.w_tmp_bf16,
            freeze ? nullptr : ws.d_qkv_w[l], ws.d_norm1,
            beta, 0.0f, false, freeze, s);

        launch_rmsnorm_bwd(xin, params.norm1_w[l], ws.d_norm1, ws.d_moe, ws.d_x,
                           freeze ? nullptr : ws.d_norm1_f[l], NT, C, s);

        if (ustep == cfg.accum_steps - 1) {
            if (!freeze) {
                launch_wfmt_ternary_ste_mask_norm_sq(params.qkv_wm[l], a_l + 0, ws.d_qkv_w[l], ws.grad_norm_sq, 3 * C * C, s);
                launch_wfmt_ternary_ste_mask_norm_sq(params.out_wm[l], a_l + 1, ws.d_out_w[l], ws.grad_norm_sq, C * C, s);
            }
            launch_wfmt_ternary_ste_mask_norm_sq(params.exp_w1_wm[l], a_l + 2, ws.d_exp_w1[l], ws.grad_norm_sq, E * hi * C, s);
            launch_wfmt_ternary_ste_mask_norm_sq(params.exp_w2_wm[l], a_l + 3, ws.d_exp_w2[l], ws.grad_norm_sq, E * C * hi, s);
            launch_grad_norm_sq(ws.d_router_w[l], ws.grad_norm_sq, C * E, s);
            if (!freeze) {
                launch_grad_norm_sq_f32(ws.d_norm1_f[l],    ws.grad_norm_sq, C, s);
                launch_grad_norm_sq_f32(ws.d_norm2_f[l],    ws.grad_norm_sq, C, s);
                launch_grad_norm_sq_f32(ws.d_gamma[l],      ws.grad_norm_sq, H, s);
                launch_grad_norm_sq_f32(ws.d_lsf_vscale[l], ws.grad_norm_sq, 1, s);
            }
        }
    }

    if (!freeze) {
        launch_emb_bwd2(tok_ids, ws.d_x, ws.d_tok_emb, NT, C, s);
        if (ustep == cfg.accum_steps - 1)
            launch_grad_norm_sq(ws.d_tok_emb, ws.grad_norm_sq, Vp * C, s);
    }
}

void JarvisEngine::optimizer_step() {
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();
    const int L = cfg.n_layers, C = cfg.d_model, H = cfg.n_heads, E = cfg.n_experts;
    const int hi = cfg.expert_hidden, Vp = cfg.vocab_padded;
    const float b1 = cfg.beta1, b2 = cfg.beta2, eps = cfg.eps, wd = cfg.weight_decay;
    const bool freeze = (cfg.freeze_backbone != 0);

    launch_prepare_optimizer_step(
        ws.adam_step, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
        ws.grad_norm_sq, b1, b2, cfg.grad_clip, cfg.lr,
        cfg.warmup_steps, cfg.decay_steps, cfg.min_lr_ratio, cfg.lr_step_offset, s,
        cfg.sched_mode);

    if (!freeze) {
        CUDA_CHECK(cudaMemsetAsync(quant_alpha, 0, (size_t)kAlphaStride * L * sizeof(float), s));
        launch_opt_update(params.tok_emb_wm, nullptr, params.tok_emb_opt,
                          ws.d_tok_emb, b1, b2, eps, wd,
                          ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
                          ws.adam_step, 1000u, Vp * C, s);
    } else {
        // Preserve frozen qkv/out alphas (slots 0, 1) while zeroing expert alphas (slots 2, 3)
        for (int l = 0; l < L; ++l)
            CUDA_CHECK(cudaMemsetAsync(quant_alpha + (size_t)l * kAlphaStride + 2, 0, 2 * sizeof(float), s));
    }

    for (int l = 0; l < L; ++l) {
        float* a_l = quant_alpha + (size_t)l * kAlphaStride;
        if (!freeze) {
            launch_opt_update(params.qkv_wm[l], nullptr, params.qkv_opt[l], ws.d_qkv_w[l],
                              b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
                              ws.adam_step, 100u + l * 16 + 0, 3 * C * C, s, a_l + 0);
            launch_opt_update(params.out_wm[l], nullptr, params.out_opt[l], ws.d_out_w[l],
                              b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
                              ws.adam_step, 100u + l * 16 + 1, C * C, s, a_l + 1);
        }
        launch_opt_update(params.exp_w1_wm[l], nullptr, params.exp_w1_opt[l], ws.d_exp_w1[l],
                          b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
                          ws.adam_step, 100u + l * 16 + 2, E * hi * C, s, a_l + 2);
        launch_opt_update(params.exp_w2_wm[l], nullptr, params.exp_w2_opt[l], ws.d_exp_w2[l],
                          b1, b2, eps, wd, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
                          ws.adam_step, 100u + l * 16 + 3, E * C * hi, s, a_l + 3);
        launch_opt_update(params.router_wm[l], params.router_w[l], params.router_opt[l], ws.d_router_w[l],
                          b1, b2, eps, 0.0f, ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr,
                          ws.adam_step, 100u + l * 16 + 15, C * E, s);
    }

    if (!freeze) {
        launch_opt_update_fp32_master(params.final_norm_w_fp32, params.final_norm_w, params.final_norm_opt,
                                      ws.d_final_norm, b1, b2, eps, 0.0f,
                                      ws.d_bc1, ws.d_bc2, ws.d_clip_coef, ws.d_lr, C, s);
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
    alpha_ready = true;

    // DeepSeek-V3 aux-free dynamic bias update (accum-summed counts, gamma=0.001, frozen in WSD cooldown)
    for (int l = 0; l < L; ++l) {
        launch_update_expert_biases_accum(
            ws.expert_biases + (size_t)l * E, ws.expert_counts_cache, l, L,
            cfg.accum_steps, cfg.NT(), cfg.top_k, E, 0.001f,
            ws.adam_step, cfg.sched_mode, cfg.decay_steps, cfg.lr_step_offset, s);
    }
}

void JarvisEngine::warmup(int n_steps) {
    printf("[engine] Warmup (%d steps)...\n", n_steps);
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

void JarvisEngine::capture_graph() {
    graph_captured = false;
    printf("[engine] Sparse top-2 MoE uses dynamic expert batches; CUDA Graph disabled.\n");
}

void JarvisEngine::replay() {
    throw std::runtime_error("[engine] CUDA Graph disabled in sparse MoE mode.");
}

float JarvisEngine::train_step(const int* token_ids, const unsigned char* target_mask, int active_targets) {
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();

    ws.use_target_mask = target_mask != nullptr;
    ws.active_target_count = ws.use_target_mask ? active_targets : 0;
    if (ws.use_target_mask) {
        if (active_targets <= 0)
            throw std::invalid_argument("Masked training requires at least one active target");
        CUDA_CHECK(cudaMemcpyAsync(ws.target_mask, target_mask,
            (size_t)cfg.NT() * cfg.accum_steps * sizeof(unsigned char), cudaMemcpyHostToDevice, s));
    }

    CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, token_ids,
        (size_t)cfg.NT() * cfg.accum_steps * sizeof(int), cudaMemcpyHostToDevice, s));

    CUDA_CHECK(cudaMemsetAsync(ws.grad_norm_sq, 0, sizeof(float), s));
    if (!weights_quantized) quantize_all_weights();
    float grad_scale = 1.0f / (float)cfg.accum_steps;
    for (int us = 0; us < cfg.accum_steps; ++us) {
        forward_microstep(us);
        backward_microstep(us, grad_scale);
    }
    optimizer_step();
    quantize_all_weights();

    rt.sync();
    CUDA_CHECK(cudaMemcpy(&step_count, ws.adam_step, sizeof(step_count), cudaMemcpyDeviceToHost));
    float clip_coef = 0.0f;
    CUDA_CHECK(cudaMemcpy(&clip_coef, ws.d_clip_coef, sizeof(float), cudaMemcpyDeviceToHost));
    if (!std::isfinite(clip_coef))
        throw std::runtime_error("[optimizer] Non-finite gradient norm; skipped optimizer update.");

    float loss = 0.0f;
    CUDA_CHECK(cudaMemcpy(&loss, ws.loss, sizeof(float), cudaMemcpyDeviceToHost));
    return loss;
}

float JarvisEngine::benchmark(int /*n_steps*/) {
    throw std::runtime_error("[engine] CUDA Graph disabled in sparse MoE mode.");
}

void JarvisEngine::profile_step(const int* token_ids, int n_reps,
                                float& out_fwd_ms, float& out_bwd_ms, float& out_opt_ms) {
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();
    ws.use_target_mask = false;
    ws.active_target_count = 0;
    if (!weights_quantized) quantize_all_weights();
    CUDA_CHECK(cudaMemcpyAsync(ws.token_ids, token_ids,
        (size_t)cfg.NT() * cfg.accum_steps * sizeof(int), cudaMemcpyHostToDevice, s));

    cudaEvent_t e0, e1, e2, e3, e4, e5;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventCreate(&e3); cudaEventCreate(&e4); cudaEventCreate(&e5);

    float total_fwd = 0, total_bwd = 0, total_opt = 0;
    for (int rep = 0; rep < n_reps; ++rep) {
        zero_grad_buffers(ws, cfg, s);
        cudaEventRecord(e0, s);
        for (int u = 0; u < cfg.accum_steps; ++u) forward_microstep(u);
        cudaEventRecord(e1, s);
        cudaEventRecord(e2, s);
        float gs = 1.0f / (float)cfg.accum_steps;
        for (int u = 0; u < cfg.accum_steps; ++u) backward_microstep(u, gs);
        cudaEventRecord(e3, s);
        cudaEventRecord(e4, s);
        optimizer_step();
        cudaEventRecord(e5, s);
        cudaStreamSynchronize(s);

        float f, b, o;
        cudaEventElapsedTime(&f, e0, e1);
        cudaEventElapsedTime(&b, e2, e3);
        cudaEventElapsedTime(&o, e4, e5);
        total_fwd += f; total_bwd += b; total_opt += o;
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaEventDestroy(e3); cudaEventDestroy(e4); cudaEventDestroy(e5);
    out_fwd_ms = total_fwd / n_reps;
    out_bwd_ms = total_bwd / n_reps;
    out_opt_ms = total_opt / n_reps;
    printf("[profile] fwd=%.1f ms | bwd=%.1f ms | opt=%.1f ms | total=%.1f ms\n",
           out_fwd_ms, out_bwd_ms, out_opt_ms, out_fwd_ms + out_bwd_ms + out_opt_ms);
}

// ===========================================================================
// Checkpoint v2 (persists lsf_vscale[L] and expert_biases[L, E]; legacy compat)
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

    constexpr size_t CHUNK_FLOATS = 2 * 1024 * 1024;
    std::vector<float> chunk(CHUNK_FLOATS);
    std::vector<float> zeros(CHUNK_FLOATS, 0.0f);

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
    auto write_zeros = [&](size_t n) {
        while (n > 0) {
            size_t batch = std::min(n, CHUNK_FLOATS);
            f.write(reinterpret_cast<const char*>(zeros.data()), batch * sizeof(float));
            if (!f) throw std::runtime_error("Checkpoint write failed");
            n -= batch;
        }
    };
    cudaStream_t s_ckpt = get_runtime().get_stream();
    auto write_wm = [&](const WeightMasterBuf& wm, size_t n) {
        std::vector<float> tmp(n);
        download_weight_master_fp32(wm, tmp.data(), n, s_ckpt);
        f.write(reinterpret_cast<const char*>(tmp.data()), n * sizeof(float));
        if (!f) throw std::runtime_error("Checkpoint write failed");
    };
    auto write_opt = [&](const OptStateBuf& o, size_t n) {
        if (!o.m_q) { write_zeros(n * 2); return; }
        std::vector<float> tm(n), tv(n);
        download_opt_state_fp32(o, tm.data(), tv.data(), n, s_ckpt);
        f.write(reinterpret_cast<const char*>(tm.data()), n * sizeof(float));
        f.write(reinterpret_cast<const char*>(tv.data()), n * sizeof(float));
        if (!f) throw std::runtime_error("Checkpoint write failed");
    };

    write_wm(params.tok_emb_wm, (size_t)Vp * C);
    write_fp32(params.final_norm_w_fp32, C);
    for (int l = 0; l < L; ++l) {
        write_wm(params.qkv_wm[l],    (size_t)3 * C * C);
        write_wm(params.out_wm[l],    (size_t)C * C);
        write_wm(params.exp_w1_wm[l], (size_t)E * hi * C);
        write_wm(params.exp_w2_wm[l], (size_t)E * C * hi);
        write_fp32(params.norm1_fp32[l], (size_t)C);
        write_fp32(params.norm2_fp32[l], (size_t)C);
        write_fp32(params.gamma_raw[l],  (size_t)H);
    }
    for (int l = 0; l < L; ++l) write_wm(params.router_wm[l], (size_t)E * C);
    write_opt(params.tok_emb_opt, (size_t)Vp * C);
    for (int l = 0; l < L; ++l) {
        write_opt(params.qkv_opt[l],    (size_t)3 * C * C);
        write_opt(params.out_opt[l],    (size_t)C * C);
        write_opt(params.exp_w1_opt[l], (size_t)E * hi * C);
        write_opt(params.exp_w2_opt[l], (size_t)E * C * hi);
        write_opt(params.router_opt[l], (size_t)E * C);
    }
    write_opt(params.final_norm_opt, C);

    // v2 trailer: learned LSF variance scales [L] + DeepSeek-V3 routing biases [L, E]
    for (int l = 0; l < L; ++l) write_fp32(params.lsf_vscale[l], 1);
    write_fp32(ws.expert_biases, (size_t)L * E);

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
    printf("[checkpoint] Saved '%s' step=%d (v2: +lsf_vscale[%d], +expert_biases[%d,%d])\n",
           path, step_count, L, L, E);
}

void JarvisEngine::load_checkpoint(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open checkpoint for reading");

    f.read(reinterpret_cast<char*>(&step_count), sizeof(step_count));
    if (!f || step_count < 0) throw std::runtime_error("Invalid checkpoint header");

    const int L = cfg.n_layers, C = cfg.d_model, E = cfg.n_experts, hi = cfg.expert_hidden;
    const int Vp = cfg.vocab_padded, H = cfg.n_heads;

    const size_t core_floats = (size_t)Vp * C + C + (size_t)L *
        (3ULL * C * C + (size_t)C * C + (size_t)E * hi * C + (size_t)E * C * hi + 2ULL * C + H);
    const size_t core_bytes = sizeof(int) + core_floats * sizeof(float);
    const size_t router_floats = (size_t)L * E * C;
    const size_t routed_bytes = core_bytes + router_floats * sizeof(float);
    const size_t adam_floats = (size_t)Vp * C + C + (size_t)L *
        (3ULL * C * C + (size_t)C * C + (size_t)E * hi * C + (size_t)E * C * hi + (size_t)E * C);
    const size_t full_bytes = routed_bytes + 2 * adam_floats * sizeof(float);
    const size_t full_bytes_legacy = full_bytes + router_floats * sizeof(float);
    const size_t v2_extra_bytes = ((size_t)L + (size_t)L * E) * sizeof(float);

    f.seekg(0, std::ios::end);
    const std::streamoff file_bytes = f.tellg();
    const bool has_v2 = (file_bytes == (std::streamoff)(full_bytes + v2_extra_bytes)) ||
                        (file_bytes == (std::streamoff)(full_bytes_legacy + v2_extra_bytes));
    const bool has_adam = has_v2 ||
                          file_bytes == (std::streamoff)full_bytes ||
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
        std::vector<float> tmp(n);
        f.read(reinterpret_cast<char*>(tmp.data()), n * sizeof(float));
        if (!f) throw std::runtime_error("Truncated checkpoint");
        upload_weight_master_fp32(wm, tmp.data(), n, s_load);
    };
    auto read_opt = [&](const OptStateBuf& o, size_t n) {
        if (!o.m_q) {
            f.seekg((std::streamoff)(n * 2 * sizeof(float)), std::ios::cur);
            if (!f) throw std::runtime_error("Truncated checkpoint");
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
        read_wm(params.qkv_wm[l],    (size_t)3 * C * C);
        read_wm(params.out_wm[l],    (size_t)C * C);
        read_wm(params.exp_w1_wm[l], (size_t)E * hi * C);
        read_wm(params.exp_w2_wm[l], (size_t)E * C * hi);
        read_fp32(params.norm1_fp32[l], (size_t)C);
        read_fp32(params.norm2_fp32[l], (size_t)C);
        read_fp32(params.gamma_raw[l],  (size_t)H);
    }
    bool has_router = true;
    for (int l = 0; l < L && has_router; ++l) {
        size_t n = (size_t)E * C;
        f.read(reinterpret_cast<char*>(read_chunk.data()), n * sizeof(float));
        if (!f) { has_router = false; break; }
        upload_weight_master_fp32(params.router_wm[l], read_chunk.data(), n, s_load);
    }
    if (has_adam) {
        read_opt(params.tok_emb_opt, (size_t)Vp * C);
        for (int l = 0; l < L; ++l) {
            read_opt(params.qkv_opt[l],    (size_t)3 * C * C);
            read_opt(params.out_opt[l],    (size_t)C * C);
            read_opt(params.exp_w1_opt[l], (size_t)E * hi * C);
            read_opt(params.exp_w2_opt[l], (size_t)E * C * hi);
            read_opt(params.router_opt[l], (size_t)E * C);
        }
        read_opt(params.final_norm_opt, C);
    }

    if (has_v2) {
        f.seekg(file_bytes - (std::streamoff)v2_extra_bytes, std::ios::beg);
        for (int l = 0; l < L; ++l) read_fp32(params.lsf_vscale[l], 1);
        read_fp32(ws.expert_biases, (size_t)L * E);
    } else {
        float one = 1.0f;
        for (int l = 0; l < L; ++l)
            CUDA_CHECK(cudaMemcpy(params.lsf_vscale[l], &one, sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(ws.expert_biases, 0, (size_t)L * E * sizeof(float)));
    }

    CUDA_CHECK(cudaMemcpy(ws.adam_step, &step_count, sizeof(step_count), cudaMemcpyHostToDevice));
    get_runtime().sync();
    alpha_ready = false;
    quantize_all_weights();
    {
        cudaStream_t s = get_runtime().get_stream();
        launch_f32_to_bf16(params.final_norm_w_fp32, params.final_norm_w, C, s);
        for (int l = 0; l < L; ++l) {
            launch_f32_to_bf16(params.norm1_fp32[l], params.norm1_w[l], C, s);
            launch_f32_to_bf16(params.norm2_fp32[l], params.norm2_w[l], C, s);
            if (has_router)
                launch_wfmt_to_bf16(params.router_wm[l], params.router_w[l], E * C, s);
        }
        get_runtime().sync();
    }
    printf("[checkpoint] Loaded '%s' step=%d (v2_scalars=%d)\n", path, step_count, (int)has_v2);
}

void JarvisEngine::destroy() {
    if (!infer_only) {
        get_cublaslt().destroy();
        free_workspace(ws, cfg);
        free_params(params, cfg);
        if (rope_cos)             { cudaFree(rope_cos);             rope_cos             = nullptr; }
        if (rope_sin)             { cudaFree(rope_sin);             rope_sin             = nullptr; }
        if (quant_alpha)          { cudaFree(quant_alpha);          quant_alpha          = nullptr; }
        if (sparse_counts_pinned) { cudaFreeHost(sparse_counts_pinned); sparse_counts_pinned = nullptr; }
    }
    destroy_runtime();
    graph_captured = false;
    weights_quantized = false;
    alpha_ready = false;
    infer_only = false;
    printf("[engine] Destroyed.\n");
}
