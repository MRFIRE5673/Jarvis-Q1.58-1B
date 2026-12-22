#pragma once
// =============================================================================
// full_engine.h — Jarvis-Q1.58 Native Training & Inference Engine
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
    bool            weights_quantized = false;
    bool            alpha_ready       = false;
    bool            infer_only        = false;

    float* rope_cos = nullptr;
    float* rope_sin = nullptr;

    float* quant_alpha = nullptr;
    static constexpr int kAlphaStride = 4;

    int* sparse_counts_pinned = nullptr;

    void init(const JarvisConfig& config, int device = 0);
    void init_infer(const JarvisConfig& config, int device = 0);
    void warmup(int n_steps = 3);
    void capture_graph();
    void replay();
    float train_step(const int* token_ids, const unsigned char* target_mask = nullptr,
                     int active_targets = 0);
    float benchmark(int n_steps = 100);
    void  profile_step(const int* token_ids, int n_reps,
                       float& fwd_ms, float& bwd_ms, float& opt_ms);
    void save_checkpoint(const char* path);
    void load_checkpoint(const char* path);
    void destroy();

    void forward_microstep(int ustep);
    void backward_microstep(int ustep, float grad_scale);
    void optimizer_step();
    void quantize_all_weights();
};

JarvisEngine& get_engine();
