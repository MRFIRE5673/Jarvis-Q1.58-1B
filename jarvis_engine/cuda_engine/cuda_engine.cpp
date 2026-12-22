// =============================================================================
// cuda_engine.cpp — S2 Parameter & Sparse Workspace Memory Allocation
// =============================================================================
// Zero redundant w_bf16 buffers for tok_emb, qkv, out, expert_w1, expert_w2.
// Only tiny final_norm_w (2 KB), norm1/2_w (96 KB), and router_w (192 KB E=4)
// keep BF16 copies; a single 6 MiB w_tmp_bf16 scratch handles rare M<64 fallback.
// =============================================================================
#include "cuda_engine.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <cuda_runtime.h>

static void dev_alloc_bf16(bf16** p, size_t n, const char* tag = nullptr) {
    size_t bytes = n * sizeof(bf16);
    if (cudaMalloc(p, bytes) != cudaSuccess)
        throw std::runtime_error(std::string("cudaMalloc BF16 failed: ") + (tag ? tag : ""));
    cudaMemset(*p, 0, bytes);
    if (tag) printf("  [alloc] %-35s  %9zu elems  %7.2f MB\n", tag, n, bytes / 1048576.0);
}

static void dev_alloc_fp32(float** p, size_t n, const char* tag = nullptr) {
    size_t bytes = n * sizeof(float);
    if (cudaMalloc(p, bytes) != cudaSuccess)
        throw std::runtime_error(std::string("cudaMalloc FP32 failed: ") + (tag ? tag : ""));
    cudaMemset(*p, 0, bytes);
    if (tag) printf("  [alloc] %-35s  %9zu elems  %7.2f MB\n", tag, n, bytes / 1048576.0);
}

static void dev_alloc_i32(int** p, size_t n, const char* tag = nullptr) {
    size_t bytes = n * sizeof(int);
    if (cudaMalloc(p, bytes) != cudaSuccess)
        throw std::runtime_error(std::string("cudaMalloc I32 failed: ") + (tag ? tag : ""));
    cudaMemset(*p, 0, bytes);
}

static void alloc_layer_bf16(bf16*** arr, int L, size_t n_each) {
    *arr = new bf16*[L]();
    for (int l = 0; l < L; ++l) dev_alloc_bf16(&(*arr)[l], n_each);
}

static void alloc_layer_fp32(float*** arr, int L, size_t n_each) {
    *arr = new float*[L]();
    for (int l = 0; l < L; ++l) dev_alloc_fp32(&(*arr)[l], n_each);
}

void alloc_params(JarvisParams& p, const JarvisConfig& cfg) {
    const int L  = cfg.n_layers;
    const int C  = cfg.d_model;
    const int H  = cfg.n_heads;
    const int E  = cfg.n_experts;
    const int hi = cfg.expert_hidden;
    const int Vp = cfg.vocab_padded;
    const bool freeze = (cfg.freeze_backbone != 0);

    printf("[alloc_params] Allocating S2 parameters (zero w_bf16, freeze_backbone=%d)...\n", (int)freeze);
    init_vram_format_codebooks();
    p.vf_bytes = VramFormatBytes{};
    auto& vb = p.vf_bytes;

    // Tied embedding / LM head: int16_sr master only (no 98.25 MiB BF16 duplicate!)
    vb.w_master_bytes += alloc_weight_master(p.tok_emb_wm, (size_t)Vp * C);
    if (!freeze) {
        vb.opt_bytes        += alloc_opt_state(p.tok_emb_opt, (size_t)Vp * C);
        vb.trainable_params += (size_t)Vp * C;
    }

    // Final norm (tiny 1K vector)
    dev_alloc_bf16(&p.final_norm_w,      (size_t)C, "final_norm_w BF16");
    dev_alloc_fp32(&p.final_norm_w_fp32, (size_t)C, "final_norm_w FP32");
    vb.w_active_bf16  += (size_t)C * sizeof(bf16);
    vb.w_master_bytes += (size_t)C * sizeof(float);
    if (!freeze) {
        vb.opt_bytes        += alloc_opt_state(p.final_norm_opt, (size_t)C);
        vb.trainable_params += (size_t)C;
    }

    p.qkv_wm    = new WeightMasterBuf[L](); p.qkv_opt    = new OptStateBuf[L]();
    p.out_wm    = new WeightMasterBuf[L](); p.out_opt    = new OptStateBuf[L]();
    p.exp_w1_wm = new WeightMasterBuf[L](); p.exp_w1_opt = new OptStateBuf[L]();
    p.exp_w2_wm = new WeightMasterBuf[L](); p.exp_w2_opt = new OptStateBuf[L]();
    p.router_wm = new WeightMasterBuf[L](); p.router_opt = new OptStateBuf[L]();

    alloc_layer_bf16(&p.router_w, L, (size_t)E * C);
    vb.w_active_bf16 += (size_t)L * (size_t)E * C * sizeof(bf16);

    for (int l = 0; l < L; ++l) {
        const size_t n_qkv = (size_t)3 * C * C;
        const size_t n_out = (size_t)C * C;
        const size_t n_w1  = (size_t)E * hi * C;
        const size_t n_w2  = (size_t)E * C * hi;
        const size_t n_rtr = (size_t)E * C;

        vb.w_master_bytes += alloc_weight_master(p.qkv_wm[l],    n_qkv);
        vb.w_master_bytes += alloc_weight_master(p.out_wm[l],    n_out);
        vb.w_master_bytes += alloc_weight_master(p.exp_w1_wm[l], n_w1);
        vb.w_master_bytes += alloc_weight_master(p.exp_w2_wm[l], n_w2);
        vb.w_master_bytes += alloc_weight_master(p.router_wm[l], n_rtr);

        if (!freeze) {
            vb.opt_bytes += alloc_opt_state(p.qkv_opt[l], n_qkv);
            vb.opt_bytes += alloc_opt_state(p.out_opt[l], n_out);
            vb.trainable_params += n_qkv + n_out;
        }
        vb.opt_bytes += alloc_opt_state(p.exp_w1_opt[l], n_w1);
        vb.opt_bytes += alloc_opt_state(p.exp_w2_opt[l], n_w2);
        vb.opt_bytes += alloc_opt_state(p.router_opt[l], n_rtr);
        vb.trainable_params += n_w1 + n_w2 + n_rtr;
    }
    printf("  [S2] trainable_params=%zu opt=%.2fMiB w_master=%.2fMiB w_bf16=%.2fMiB (saved ~%.1fMiB)\n",
           vb.trainable_params,
           vb.opt_bytes / 1048576.0,
           vb.w_master_bytes / 1048576.0,
           vb.w_active_bf16 / 1048576.0,
           ((size_t)Vp * C + (size_t)L * (4ULL*C*C + 2ULL*E*hi*C)) * sizeof(bf16) / 1048576.0);

    alloc_layer_bf16(&p.norm1_w,    L, (size_t)C);
    alloc_layer_fp32(&p.norm1_fp32, L, (size_t)C);
    alloc_layer_bf16(&p.norm2_w,    L, (size_t)C);
    alloc_layer_fp32(&p.norm2_fp32, L, (size_t)C);
    alloc_layer_fp32(&p.gamma_raw,  L, (size_t)H);
    alloc_layer_fp32(&p.lsf_vscale, L, 1);
    for (int l = 0; l < L; ++l) {
        float one = 1.0f;
        CUDA_CHECK(cudaMemcpy(p.lsf_vscale[l], &one, sizeof(float), cudaMemcpyHostToDevice));
    }
    if (!freeze) {
        alloc_layer_fp32(&p.norm1_m, L, (size_t)C);
        alloc_layer_fp32(&p.norm1_v, L, (size_t)C);
        alloc_layer_fp32(&p.norm2_m, L, (size_t)C);
        alloc_layer_fp32(&p.norm2_v, L, (size_t)C);
        alloc_layer_fp32(&p.gamma_m, L, (size_t)H);
        alloc_layer_fp32(&p.gamma_v, L, (size_t)H);
        alloc_layer_fp32(&p.lsf_vm,  L, 1);
        alloc_layer_fp32(&p.lsf_vv,  L, 1);
    }
    printf("[alloc_params] Done.\n");
}

void free_params(JarvisParams& p, const JarvisConfig& cfg) {
    const int L = cfg.n_layers;
    auto free_bf16 = [](bf16* ptr) { if (ptr) cudaFree(ptr); };
    auto free_fp32 = [](float* ptr) { if (ptr) cudaFree(ptr); };
    auto free_layer_bf16 = [&](bf16** arr) {
        if (!arr) return;
        for (int l = 0; l < L; ++l) if (arr[l]) cudaFree(arr[l]);
        delete[] arr;
    };
    auto free_layer_fp32 = [&](float** arr) {
        if (!arr) return;
        for (int l = 0; l < L; ++l) if (arr[l]) cudaFree(arr[l]);
        delete[] arr;
    };
    auto free_wm_arr = [&](WeightMasterBuf* arr) {
        if (!arr) return;
        for (int l = 0; l < L; ++l) free_weight_master(arr[l]);
        delete[] arr;
    };
    auto free_opt_arr = [&](OptStateBuf* arr) {
        if (!arr) return;
        for (int l = 0; l < L; ++l) free_opt_state(arr[l]);
        delete[] arr;
    };

    free_weight_master(p.tok_emb_wm);
    free_opt_state(p.tok_emb_opt);
    free_bf16(p.final_norm_w); free_fp32(p.final_norm_w_fp32);
    free_opt_state(p.final_norm_opt);

    free_layer_bf16(p.router_w);
    free_wm_arr(p.qkv_wm);    free_opt_arr(p.qkv_opt);
    free_wm_arr(p.out_wm);    free_opt_arr(p.out_opt);
    free_wm_arr(p.exp_w1_wm); free_opt_arr(p.exp_w1_opt);
    free_wm_arr(p.exp_w2_wm); free_opt_arr(p.exp_w2_opt);
    free_wm_arr(p.router_wm); free_opt_arr(p.router_opt);

    free_layer_bf16(p.norm1_w);  free_layer_fp32(p.norm1_fp32);
    free_layer_fp32(p.norm1_m);  free_layer_fp32(p.norm1_v);
    free_layer_bf16(p.norm2_w);  free_layer_fp32(p.norm2_fp32);
    free_layer_fp32(p.norm2_m);  free_layer_fp32(p.norm2_v);
    free_layer_fp32(p.gamma_raw);free_layer_fp32(p.gamma_m); free_layer_fp32(p.gamma_v);
    free_layer_fp32(p.lsf_vscale);free_layer_fp32(p.lsf_vm); free_layer_fp32(p.lsf_vv);

    memset(&p, 0, sizeof(p));
}

void alloc_workspace(JarvisWorkspace& ws, const JarvisConfig& cfg) {
    const int L   = cfg.n_layers;
    const int C   = cfg.d_model;
    const int H   = cfg.n_heads;
    const int D   = cfg.head_dim;
    const int E   = cfg.n_experts;
    const int K   = cfg.top_k;
    const int hi  = cfg.expert_hidden;
    const int Vp  = cfg.vocab_padded;
    const int B   = cfg.batch_size;
    const int T   = cfg.seq_len;
    const int NT  = B * T;
    const int NTK = NT * K;
    const bool freeze = (cfg.freeze_backbone != 0);
    const size_t route_rows = (size_t)NTK + (size_t)E * 32;

    printf("[alloc_workspace] Allocating sparse MoE workspace (route_rows=%zu, freeze_backbone=%d)...\n",
           route_rows, (int)freeze);

    dev_alloc_i32(&ws.token_ids, (size_t)NT * cfg.accum_steps + 1, "token_ids");
    CUDA_CHECK(cudaMalloc(&ws.target_mask, (size_t)NT * cfg.accum_steps * sizeof(unsigned char)));
    CUDA_CHECK(cudaMemset(ws.token_ids, 0, ((size_t)NT * cfg.accum_steps + 1) * sizeof(int)));
    dev_alloc_bf16(&ws.tok_emb_out, (size_t)NT * C, "tok_emb_out");

    dev_alloc_bf16(&ws.layer_x,    (size_t)NT * C,        "layer_x [L2-hot]");
    dev_alloc_bf16(&ws.layer_x2,   (size_t)NT * C,        "layer_x2");
    dev_alloc_bf16(&ws.norm1_out,  (size_t)NT * C,        "norm1_out");
    dev_alloc_bf16(&ws.qkv_out,    (size_t)NT * 3 * C,    "qkv_out");
    dev_alloc_bf16(&ws.q_buf,      (size_t)B * H * T * D, "q_buf");
    dev_alloc_bf16(&ws.k_buf,      (size_t)B * H * T * D, "k_buf");
    dev_alloc_bf16(&ws.v_buf,      (size_t)B * H * T * D, "v_buf");
    dev_alloc_bf16(&ws.attn_state, (size_t)B * H * D * D, "attn_state");
    dev_alloc_bf16(&ws.attn_out,   (size_t)NT * C,        "attn_out");

    dev_alloc_bf16(&ws.norm2_out,            (size_t)NT * C,                          "norm2_out");
    dev_alloc_bf16(&ws.router_logits,        (size_t)NT * E,                          "router_logits");
    dev_alloc_fp32(&ws.router_probs,         (size_t)NT * E,                          "router_probs");
    dev_alloc_i32 (&ws.topk_idx,             (size_t)NT * K,                          "topk_idx");
    dev_alloc_fp32(&ws.topk_gates,           (size_t)NT * K,                          "topk_gates");
    dev_alloc_i32 (&ws.route_pos,            (size_t)NT * K,                          "route_pos");
    dev_alloc_i32 (&ws.expert_counts,        (size_t)E,                               "expert_counts");
    dev_alloc_i32 (&ws.expert_offsets,       (size_t)E + 1,                           "expert_offsets");
    dev_alloc_i32 (&ws.route_write,          (size_t)E,                               "route_write");
    dev_alloc_fp32(&ws.expert_biases,        (size_t)L * E,                           "expert_biases [L,E]");
    dev_alloc_fp32(&ws.route_probs_cache,    (size_t)cfg.accum_steps * L * NT * E,    "route_probs_cache");
    dev_alloc_i32 (&ws.topk_idx_cache,       (size_t)cfg.accum_steps * L * NT * K,    "topk_idx_cache");
    dev_alloc_fp32(&ws.topk_gates_cache,     (size_t)cfg.accum_steps * L * NT * K,    "topk_gates_cache");
    dev_alloc_i32 (&ws.route_pos_cache,      (size_t)cfg.accum_steps * L * NT * K,    "route_pos_cache");
    dev_alloc_i32 (&ws.expert_counts_cache,  (size_t)cfg.accum_steps * L * E,         "expert_counts_cache");
    dev_alloc_i32 (&ws.expert_offsets_cache, (size_t)cfg.accum_steps * L * (E + 1),   "expert_offsets_cache");

    dev_alloc_bf16(&ws.dispatch_x, route_rows * C,  "dispatch_x [compact]");
    dev_alloc_bf16(&ws.layer_h1,   route_rows * hi, "layer_h1 [compact]");
    dev_alloc_bf16(&ws.expert_out, route_rows * C,  "expert_out [compact]");
    dev_alloc_bf16(&ws.moe_out,    (size_t)NT * C,  "moe_out");
    dev_alloc_fp32(&ws.lsf_alpha,  kLsfAlphaWorkspaceFloats, "lsf_alpha scratch");
    dev_alloc_bf16(&ws.lsf_h,      (size_t)L * B * C,        "lsf_h [L,B,C]");
    dev_alloc_bf16(&ws.lsf_out,    (size_t)NT * C,           "lsf_out");

    dev_alloc_bf16(&ws.logits, (size_t)NT * Vp, "logits [NT,Vpad]");
    dev_alloc_fp32(&ws.loss,   1,               "loss scalar");

    dev_alloc_bf16(&ws.stash_x,  (size_t)L * NT * C, "stash_x [L,NT,C]");
    dev_alloc_bf16(&ws.stash_h1, route_rows * hi,    "stash_h1 [fallback]");

    const size_t tmp_w_elems = std::max((size_t)3 * C * C, (size_t)hi * C);
    dev_alloc_bf16(&ws.w_tmp_bf16, tmp_w_elems, "w_tmp_bf16 [fallback]");

    if (!freeze) {
        CUDA_CHECK(cudaMalloc(&ws.act_norm1_q8_T, (size_t)NT * C));
        CUDA_CHECK(cudaMalloc(&ws.act_attn_q8_T,  (size_t)NT * C));
        CUDA_CHECK(cudaMemset(ws.act_norm1_q8_T, 0, (size_t)NT * C));
        CUDA_CHECK(cudaMemset(ws.act_attn_q8_T,  0, (size_t)NT * C));
    }
    CUDA_CHECK(cudaMalloc(&ws.act_exp_q8_T, route_rows * C));
    CUDA_CHECK(cudaMalloc(&ws.act_h1_q8_T,  route_rows * hi));
    CUDA_CHECK(cudaMemset(ws.act_exp_q8_T, 0, route_rows * C));
    CUDA_CHECK(cudaMemset(ws.act_h1_q8_T,  0, route_rows * hi));
    CUDA_CHECK(cudaMalloc(&ws.act_inv, (size_t)(2 + 2 * E) * 4 * sizeof(float)));
    CUDA_CHECK(cudaMemset(ws.act_inv, 0, (size_t)(2 + 2 * E) * 4 * sizeof(float)));

    dev_alloc_bf16(&ws.d_x,        (size_t)NT * C,     "d_x");
    dev_alloc_bf16(&ws.d_norm1,    (size_t)NT * C,     "d_norm1");
    dev_alloc_bf16(&ws.d_qkv,      (size_t)NT * 3 * C, "d_qkv");
    dev_alloc_bf16(&ws.d_attn_out, (size_t)NT * C,     "d_attn_out");
    dev_alloc_bf16(&ws.d_norm2,    (size_t)NT * C,     "d_norm2");
    dev_alloc_bf16(&ws.d_moe,      (size_t)NT * C,     "d_moe");
    dev_alloc_bf16(&ws.d_dispatch, route_rows * C,     "d_dispatch");
    dev_alloc_bf16(&ws.d_h1,       route_rows * hi,    "d_h1");
    ws.d_h1_elems = route_rows * hi;
    dev_alloc_fp32(&ws.dg,        (size_t)NT * 2, "dg");
    dev_alloc_bf16(&ws.d_rlogits, (size_t)NT * E, "d_rlogits");

    ws.vf_grad_bytes = VramFormatBytes{};
    ws.d_qkv_w    = new bf16*[L]();
    ws.d_out_w    = new bf16*[L]();
    ws.d_exp_w1   = new bf16*[L]();
    ws.d_exp_w2   = new bf16*[L]();
    ws.d_router_w = new bf16*[L]();
    if (!freeze) {
        ws.d_norm1_f    = new float*[L]();
        ws.d_norm2_f    = new float*[L]();
        ws.d_gamma      = new float*[L]();
        ws.d_lsf_vscale = new float*[L]();
    }

    for (int l = 0; l < L; ++l) {
        if (!freeze) {
            dev_alloc_bf16(&ws.d_qkv_w[l], (size_t)3 * C * C);
            dev_alloc_bf16(&ws.d_out_w[l], (size_t)C * C);
            dev_alloc_fp32(&ws.d_norm1_f[l], (size_t)C);
            dev_alloc_fp32(&ws.d_norm2_f[l], (size_t)C);
            dev_alloc_fp32(&ws.d_gamma[l],   (size_t)H);
            dev_alloc_fp32(&ws.d_lsf_vscale[l], 1);
            ws.vf_grad_bytes.grad_bytes += ((size_t)3*C*C + (size_t)C*C) * sizeof(bf16);
        }
        dev_alloc_bf16(&ws.d_exp_w1[l],   (size_t)E * hi * C);
        dev_alloc_bf16(&ws.d_exp_w2[l],   (size_t)E * C * hi);
        dev_alloc_bf16(&ws.d_router_w[l], (size_t)E * C);
        ws.vf_grad_bytes.grad_bytes += ((size_t)E*hi*C + (size_t)E*C*hi + (size_t)E*C) * sizeof(bf16);
    }
    if (!freeze) {
        dev_alloc_bf16(&ws.d_tok_emb,      (size_t)Vp * C, "d_tok_emb");
        dev_alloc_bf16(&ws.d_final_norm,   (size_t)C,      "d_final_norm");
        dev_alloc_fp32(&ws.d_final_norm_f, (size_t)C,      "d_final_norm_f");
        ws.vf_grad_bytes.grad_bytes += ((size_t)Vp * C + (size_t)C) * sizeof(bf16);
    }
    printf("  [S2] grad_persistent=%.2fMiB\n", ws.vf_grad_bytes.grad_bytes / 1048576.0);

    dev_alloc_fp32(&ws.grad_norm_sq, 1,                  "grad_norm_sq");
    dev_alloc_fp32(&ws.l_reflect,    1,                  "l_reflect");
    dev_alloc_fp32(&ws.mu_running,   1,                  "mu_running");
    dev_alloc_fp32(&ws.refl_scratch, kReflScratchFloats, "refl_scratch");
    dev_alloc_i32 (&ws.adam_step,    1,                  "adam_step");
    dev_alloc_fp32(&ws.d_bc1,        1,                  "d_bc1");
    dev_alloc_fp32(&ws.d_bc2,        1,                  "d_bc2");
    dev_alloc_fp32(&ws.d_clip_coef,  1,                  "d_clip_coef");
    { float one = 1.0f; CUDA_CHECK(cudaMemcpy(ws.d_clip_coef, &one, sizeof(float), cudaMemcpyHostToDevice)); }
    dev_alloc_fp32(&ws.d_lr,         1,                  "d_lr");
    printf("[alloc_workspace] Done.\n");
}

void free_workspace(JarvisWorkspace& ws, const JarvisConfig& cfg) {
    const int L = cfg.n_layers;
    #define FD(ptr) do { if (ptr) { cudaFree(ptr); ptr = nullptr; } } while(0)

    FD(ws.token_ids); FD(ws.target_mask); FD(ws.tok_emb_out);
    FD(ws.layer_x);   FD(ws.layer_x2);
    FD(ws.norm1_out); FD(ws.qkv_out);
    FD(ws.q_buf);     FD(ws.k_buf);   FD(ws.v_buf);
    FD(ws.attn_state);FD(ws.attn_out);
    FD(ws.norm2_out); FD(ws.router_logits);
    FD(ws.router_probs); FD(ws.topk_idx); FD(ws.topk_gates);
    FD(ws.route_pos); FD(ws.expert_counts); FD(ws.expert_offsets); FD(ws.route_write);
    FD(ws.expert_biases);
    FD(ws.route_probs_cache); FD(ws.topk_idx_cache); FD(ws.topk_gates_cache);
    FD(ws.route_pos_cache); FD(ws.expert_counts_cache); FD(ws.expert_offsets_cache);
    FD(ws.dispatch_x); FD(ws.layer_h1); FD(ws.expert_out); FD(ws.moe_out);
    FD(ws.lsf_alpha);  FD(ws.lsf_h);    FD(ws.lsf_out);
    FD(ws.logits);     FD(ws.loss);
    FD(ws.stash_x);    FD(ws.stash_h1);
    FD(ws.w_tmp_bf16);
    FD(ws.act_norm1_q8_T); FD(ws.act_attn_q8_T); FD(ws.act_exp_q8_T); FD(ws.act_h1_q8_T);
    FD(ws.act_inv);
    FD(ws.d_x); FD(ws.d_norm1); FD(ws.d_qkv); FD(ws.d_attn_out);
    FD(ws.d_norm2); FD(ws.d_moe); FD(ws.d_dispatch); FD(ws.d_h1);
    FD(ws.d_tok_emb); FD(ws.d_final_norm); FD(ws.d_final_norm_f); FD(ws.dg); FD(ws.d_rlogits);
    FD(ws.grad_norm_sq); FD(ws.l_reflect); FD(ws.mu_running); FD(ws.refl_scratch);
    FD(ws.adam_step); FD(ws.d_bc1); FD(ws.d_bc2); FD(ws.d_clip_coef); FD(ws.d_lr);

    #undef FD

    auto fl_bf16 = [&](bf16** arr) {
        if (!arr) return;
        for (int l = 0; l < L; ++l) if (arr[l]) cudaFree(arr[l]);
        delete[] arr;
    };
    auto fl_fp32 = [&](float** arr) {
        if (!arr) return;
        for (int l = 0; l < L; ++l) if (arr[l]) cudaFree(arr[l]);
        delete[] arr;
    };
    fl_bf16(ws.d_qkv_w); fl_bf16(ws.d_out_w);
    fl_bf16(ws.d_exp_w1); fl_bf16(ws.d_exp_w2); fl_bf16(ws.d_router_w);
    fl_fp32(ws.d_norm1_f); fl_fp32(ws.d_norm2_f);
    fl_fp32(ws.d_gamma); fl_fp32(ws.d_lsf_vscale);

    memset(&ws, 0, sizeof(ws));
}

void zero_grad_buffers(JarvisWorkspace& ws, const JarvisConfig& cfg, cudaStream_t s) {
    const int L  = cfg.n_layers;
    const int C  = cfg.d_model;
    const int H  = cfg.n_heads;
    const int E  = cfg.n_experts;
    const int hi = cfg.expert_hidden;
    const int Vp = cfg.vocab_padded;

    for (int l = 0; l < L; ++l) {
        if (ws.d_qkv_w[l]) cudaMemsetAsync(ws.d_qkv_w[l],  0, (size_t)3*C*C*sizeof(bf16), s);
        if (ws.d_out_w[l]) cudaMemsetAsync(ws.d_out_w[l],  0, (size_t)C*C*sizeof(bf16),   s);
        cudaMemsetAsync(ws.d_exp_w1[l],   0, (size_t)E*hi*C*sizeof(bf16), s);
        cudaMemsetAsync(ws.d_exp_w2[l],   0, (size_t)E*C*hi*sizeof(bf16), s);
        cudaMemsetAsync(ws.d_router_w[l], 0, (size_t)E*C*sizeof(bf16),    s);
        if (ws.d_norm1_f && ws.d_norm1_f[l])       cudaMemsetAsync(ws.d_norm1_f[l], 0, (size_t)C*sizeof(float), s);
        if (ws.d_norm2_f && ws.d_norm2_f[l])       cudaMemsetAsync(ws.d_norm2_f[l], 0, (size_t)C*sizeof(float), s);
        if (ws.d_gamma && ws.d_gamma[l])           cudaMemsetAsync(ws.d_gamma[l],   0, (size_t)H*sizeof(float), s);
        if (ws.d_lsf_vscale && ws.d_lsf_vscale[l]) cudaMemsetAsync(ws.d_lsf_vscale[l], 0, sizeof(float), s);
    }
    if (ws.d_tok_emb)      cudaMemsetAsync(ws.d_tok_emb,      0, (size_t)Vp*C*sizeof(bf16),  s);
    if (ws.d_final_norm)   cudaMemsetAsync(ws.d_final_norm,   0, (size_t)C*sizeof(bf16),     s);
    if (ws.d_final_norm_f) cudaMemsetAsync(ws.d_final_norm_f, 0, (size_t)C*sizeof(float),    s);
    cudaMemsetAsync(ws.grad_norm_sq, 0, sizeof(float), s);
    cudaMemsetAsync(ws.l_reflect,    0, sizeof(float), s);
    cudaMemsetAsync(ws.loss,         0, sizeof(float), s);
}
