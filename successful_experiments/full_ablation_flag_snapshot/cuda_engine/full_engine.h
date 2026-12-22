#pragma once
// =============================================================================
// full_engine.h — Jarvis-Q1.58-500M Full Training Engine
// =============================================================================
#include "cuda_engine.h"
#include "cublaslt_engine.h"
#include "runtime.h"

struct JarvisEngine {
    JarvisConfig    cfg;
    JarvisParams    params;
    JarvisWorkspace ws;
    int             step_count        = 0;
    bool            graph_captured    = false;
    bool            fp8_weights_ready = false;
    bool            weights_quantized = false;
    bool            alpha_ready       = false;

    // Cached runtime env toggles (refreshed on init/step)
    bool            opt_sparse_moe      = true;
    bool            opt_relu2           = false;
    bool            opt_aux_free        = false;
    bool            opt_paper_fid       = false;
    bool            opt_fp8_fwd         = false;
    bool            opt_fp8_bwd         = false;
    float           opt_router_noise    = 0.1f;
    bool            opt_unfreeze_scalars= false;
    bool            opt_rope_first      = false;
    bool            opt_per_expert_alpha= false;
    float           opt_ste_clip        = 1.0f;
    float           opt_ewgs_delta      = 0.0f;
    bool            opt_moe_v3_fix      = false;
    bool            opt_hadamard_nvfp4  = false;
    bool            opt_fused_nosync    = false;
    bool            opt_nosync_moe      = false;

    // RoPE sinusoidal tables
    float* rope_cos    = nullptr;
    float* rope_sin    = nullptr;

    // Ternary quantization scratch ((2 + 2 * E) * L alpha scalars)
    float* quant_alpha = nullptr;
    int    quant_alpha_stride = 4;

    // Pinned host copy of per-[ustep, layer] expert counts for zero-sync sparse backward
    int*   sparse_counts_pinned = nullptr;

    // Lifecycle
    void init(const JarvisConfig& config, int device = 0);
    void warmup(int n_steps = 3);
    void capture_graph();
    void replay();
    float train_step(const int* token_ids, const unsigned char* target_mask = nullptr,
                     int active_targets = 0);
    float benchmark(int n_steps = 100);
    // Returns {fwd_ms, bwd_ms, opt_ms} (averaged over n_reps GPU-timed steps)
    void  profile_step(const int* token_ids, int n_reps,
                       float& fwd_ms, float& bwd_ms, float& opt_ms);
    void save_checkpoint(const char* path);
    void load_checkpoint(const char* path);
    void destroy();

    // Internal steps
    void forward_microstep(int ustep);
    void backward_microstep(int ustep, float grad_scale);
    void optimizer_step();
    void quantize_all_weights();
    void refresh_runtime_flags();
};

JarvisEngine& get_engine();
