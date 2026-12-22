// =============================================================================
// bindings.cpp — PyBind11 Python Interface for native_cuda_engine
// =============================================================================
// Exposes the JarvisEngine to Python with a clean, minimal API.
// The training loop itself runs entirely in C++/CUDA under a static CUDA Graph.
// Python only needs to: init, load_weights, set token_ids, step/replay, get_loss.
// =============================================================================
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <vector>

#include "full_engine.h"
#include "runtime.h"
#include "decode.h"

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static const int* int_ptr(const py::array_t<int>& a) {
    return static_cast<const int*>(a.request().ptr);
}

// ---------------------------------------------------------------------------
// Engine API
// ---------------------------------------------------------------------------

static void py_init(
    int batch_size, int seq_len,
    int d_model, int n_heads, int n_layers,
    int n_experts, int top_k, int expert_hidden,
    int vocab_size, int vocab_padded,
    int chunk_size, int accum_steps,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float grad_clip,
    float balance_alpha, float reflect_lambda,
    float lsf_alpha_min, float lsf_alpha_max,
    int device,
    int warmup_steps, int decay_steps, float min_lr_ratio, int lr_step_offset,
    int sched_mode, int no_decay_1d
) {
    JarvisConfig cfg;
    cfg.batch_size    = batch_size;
    cfg.seq_len       = seq_len;
    cfg.d_model       = d_model;
    cfg.n_heads       = n_heads;
    cfg.head_dim      = d_model / n_heads;
    cfg.n_layers      = n_layers;
    cfg.n_experts     = n_experts;
    cfg.top_k         = top_k;
    cfg.expert_hidden = expert_hidden;
    cfg.vocab_size    = vocab_size;
    cfg.vocab_padded  = vocab_padded;
    cfg.chunk_size    = chunk_size;
    cfg.accum_steps   = accum_steps;
    cfg.lr            = lr;
    cfg.beta1         = beta1;
    cfg.beta2         = beta2;
    cfg.eps           = eps;
    cfg.weight_decay  = weight_decay;
    cfg.grad_clip     = grad_clip;
    cfg.balance_alpha = balance_alpha;
    cfg.reflect_lambda= reflect_lambda;
    cfg.lsf_alpha_min = lsf_alpha_min;
    cfg.lsf_alpha_max = lsf_alpha_max;
    cfg.warmup_steps  = warmup_steps;
    cfg.decay_steps   = decay_steps;
    cfg.lr_step_offset = lr_step_offset;
    cfg.min_lr_ratio  = min_lr_ratio;
    cfg.sched_mode    = sched_mode;
    cfg.no_decay_1d   = no_decay_1d;
    cfg.device        = device;
    get_engine().init(cfg, device);
}

static void py_init_default(int device = 0) {
    JarvisConfig cfg;
    cfg.device = device;
    get_engine().init(cfg, device);
}

static void py_warmup(int n_steps = 3) {
    get_engine().warmup(n_steps);
}

static void py_capture_graph() {
    get_engine().capture_graph();
}

static void py_replay() {
    get_engine().replay();
}

static float py_train_step(const py::array_t<int>& token_ids) {
    return get_engine().train_step(int_ptr(token_ids));
}

static float py_train_step_masked(const py::array_t<int>& token_ids,
                                  const py::array_t<unsigned char>& target_mask,
                                  int active_targets) {
    auto ids = token_ids.request();
    auto mask = target_mask.request();
    if (ids.ndim != 1 || mask.ndim != 1 || ids.size != mask.size)
        throw py::value_error("token_ids and target_mask must be equal-length 1D arrays");
    if (ids.strides[0] != (py::ssize_t)sizeof(int) ||
        mask.strides[0] != (py::ssize_t)sizeof(unsigned char))
        throw py::value_error("token_ids and target_mask must be contiguous");
    return get_engine().train_step(
        static_cast<const int*>(ids.ptr),
        static_cast<const unsigned char*>(mask.ptr), active_targets);
}

static float py_benchmark(int n_steps = 100) {
    return get_engine().benchmark(n_steps);
}

static py::dict py_profile_step(const py::array_t<int>& token_ids, int n_reps = 5) {
    float fwd_ms, bwd_ms, opt_ms;
    get_engine().profile_step(int_ptr(token_ids), n_reps, fwd_ms, bwd_ms, opt_ms);
    py::dict d;
    d["fwd_ms"] = fwd_ms;
    d["bwd_ms"] = bwd_ms;
    d["opt_ms"] = opt_ms;
    d["total_ms"] = fwd_ms + bwd_ms + opt_ms;
    return d;
}

static float py_get_loss() {
    float v = 0.0f;
    cudaMemcpy(&v, get_engine().ws.loss, sizeof(float), cudaMemcpyDeviceToHost);
    return v;
}

static void py_save(const std::string& path) {
    get_engine().save_checkpoint(path.c_str());
}

static void py_load(const std::string& path) {
    get_engine().load_checkpoint(path.c_str());
}

static void py_sync() {
    get_runtime().sync();
}

static void py_destroy() {
    get_engine().destroy();
}

static py::dict py_memory_info() {
    size_t fr, tot;
    cudaMemGetInfo(&fr, &tot);
    py::dict d;
    d["free_mb"]  = (int)(fr  >> 20);
    d["total_mb"] = (int)(tot >> 20);
    d["used_mb"]  = (int)((tot - fr) >> 20);
    return d;
}

static bool py_graph_ready() {
    return get_runtime().is_graph_ready();
}

// Load a single weight tensor from a numpy array (FP32) onto device
// key: "qkv.0", "out.5", "emb", "norm1.3", etc.
// Convert FP32 host data to BF16 on device (BF16 copies are otherwise zero until the first optimizer step)
static void put_bf16(bf16* dst, const float* src, size_t n) {
    std::vector<bf16> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = __float2bfloat16(src[i]);
    cudaMemcpy(dst, h.data(), n * sizeof(bf16), cudaMemcpyHostToDevice);
}

static void py_load_weight_np(const std::string& key, const py::array_t<float>& arr) {
    auto buf = arr.request();
    const float* src = static_cast<const float*>(buf.ptr);
    size_t n = buf.size;

    auto& e = get_engine();
    e.fp8_weights_ready = false;
    e.weights_quantized = false;
    e.alpha_ready = false;
    auto& p = e.params;
    const auto& cfg = e.cfg;
    cudaStream_t s = get_runtime().get_stream();

    // Dispatch by key prefix
    if (key == "emb") {
        upload_weight_master_fp32(p.tok_emb_wm, src, n, s);
        put_bf16(p.tok_emb, src, n);
    } else if (key.rfind("qkv.", 0) == 0) {
        int l = std::stoi(key.substr(4));
        upload_weight_master_fp32(p.qkv_wm[l], src, n, s);
    } else if (key.rfind("out.", 0) == 0) {
        int l = std::stoi(key.substr(4));
        upload_weight_master_fp32(p.out_wm[l], src, n, s);
    } else if (key.rfind("w1.", 0) == 0) {
        int l = std::stoi(key.substr(3));
        upload_weight_master_fp32(p.exp_w1_wm[l], src, n, s);
    } else if (key.rfind("w2.", 0) == 0) {
        int l = std::stoi(key.substr(3));
        upload_weight_master_fp32(p.exp_w2_wm[l], src, n, s);
    } else if (key.rfind("router.", 0) == 0) {
        int l = std::stoi(key.substr(7));
        upload_weight_master_fp32(p.router_wm[l], src, n, s);
        put_bf16(p.router_w[l], src, n);
    } else if (key.rfind("norm1.", 0) == 0) {
        int l = std::stoi(key.substr(6));
        cudaMemcpy(p.norm1_fp32[l], src, n * sizeof(float), cudaMemcpyHostToDevice);
        put_bf16(p.norm1_w[l], src, n);
    } else if (key.rfind("norm2.", 0) == 0) {
        int l = std::stoi(key.substr(6));
        cudaMemcpy(p.norm2_fp32[l], src, n * sizeof(float), cudaMemcpyHostToDevice);
        put_bf16(p.norm2_w[l], src, n);
    } else if (key.rfind("gamma.", 0) == 0) {
        int l = std::stoi(key.substr(6));
        cudaMemcpy(p.gamma_raw[l], src, n * sizeof(float), cudaMemcpyHostToDevice);
    } else if (key.rfind("lsf_vscale.", 0) == 0) {
        int l = std::stoi(key.substr(11));
        cudaMemcpy(p.lsf_vscale[l], src, n * sizeof(float), cudaMemcpyHostToDevice);
    } else if (key == "final_norm") {
        cudaMemcpy(p.final_norm_w_fp32, src, n * sizeof(float), cudaMemcpyHostToDevice);
        put_bf16(p.final_norm_w, src, n);
    } else {
        fprintf(stderr, "[bindings] Unknown weight key: '%s'\n", key.c_str());
    }
}

static float py_eval_loss(const py::array_t<int>& token_ids) {
    auto& e = get_engine();
    auto& rt = get_runtime();
    cudaStream_t s = rt.get_stream();
    e.refresh_runtime_flags();
    float prev_noise = e.opt_router_noise;
    e.opt_router_noise = 0.0f;
    e.ws.use_target_mask = false;
    e.ws.active_target_count = 0;
    if (!e.weights_quantized) e.quantize_all_weights();
    CUDA_CHECK(cudaMemcpyAsync(e.ws.token_ids, int_ptr(token_ids),
        (size_t)e.cfg.NT() * sizeof(int), cudaMemcpyHostToDevice, s));
    e.forward_microstep(0);
    rt.sync();
    e.opt_router_noise = prev_noise;
    float loss = 0.0f;
    CUDA_CHECK(cudaMemcpy(&loss, e.ws.loss, sizeof(float), cudaMemcpyDeviceToHost));
    return loss * (float)e.cfg.accum_steps;
}

// Directly overwrite quantized BF16 ternary projection weights (for exact 2-bit export verification)
static void py_load_ternary_exact_bf16(const std::string& key, const py::array_t<float>& arr) {
    auto buf = arr.request();
    const float* src = static_cast<const float*>(buf.ptr);
    size_t n = buf.size;
    auto& e = get_engine();
    auto& p = e.params;
    if (key == "emb") {
        put_bf16(p.tok_emb, src, n);
    } else if (key.rfind("qkv.", 0) == 0) {
        put_bf16(p.qkv_w[std::stoi(key.substr(4))], src, n);
    } else if (key.rfind("out.", 0) == 0) {
        put_bf16(p.out_w[std::stoi(key.substr(4))], src, n);
    } else if (key.rfind("w1.", 0) == 0) {
        put_bf16(p.expert_w1[std::stoi(key.substr(3))], src, n);
    } else if (key.rfind("w2.", 0) == 0) {
        put_bf16(p.expert_w2[std::stoi(key.substr(3))], src, n);
    } else {
        throw std::invalid_argument("Unsupported key for load_ternary_exact_bf16: " + key);
    }
    e.weights_quantized = true;
    e.fp8_weights_ready = false;
    get_cublaslt().invalidate_nvfp4_cache();
}

static py::dict py_get_vram_format_info() {
    auto& e = get_engine();
    auto& pb = e.params.vf_bytes;
    auto& gb = e.ws.vf_grad_bytes;
    py::dict d;
    d["opt_fmt"]          = opt_fmt_name(e.params.vf_cfg.opt_fmt);
    d["weight_fmt"]       = weight_fmt_name(e.params.vf_cfg.weight_fmt);
    d["grad_fmt"]         = grad_fmt_name(e.ws.vf_cfg.grad_fmt);
    d["trainable_params"] = (uint64_t)pb.trainable_params;
    d["opt_mib"]          = pb.opt_bytes / 1048576.0;
    d["w_master_mib"]     = pb.w_master_bytes / 1048576.0;
    d["w_active_bf16_mib"]= pb.w_active_bf16 / 1048576.0;
    d["grad_mib"]         = gb.grad_bytes / 1048576.0;
    d["grad_scratch_mib"] = 0.0;
    d["total_owg_mib"]    = (pb.opt_bytes + pb.w_master_bytes + gb.grad_bytes) / 1048576.0;
    d["bytes_per_param"]  = pb.trainable_params ? (double)(pb.opt_bytes + pb.w_master_bytes + gb.grad_bytes) / (double)pb.trainable_params : 0.0;
    return d;
}

static py::dict py_get_ternary_stats() {
    auto& e = get_engine();
    auto& p = e.params;
    const auto& cfg = e.cfg;
    const int L = cfg.n_layers, C = cfg.d_model, E = cfg.n_experts, hi = cfg.expert_hidden;
    cudaStream_t s = get_runtime().get_stream();
    unsigned long long* d_cnt = nullptr;
    int* d_bad = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cnt, 3 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_bad, sizeof(int)));
    CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 3 * sizeof(unsigned long long), s));
    CUDA_CHECK(cudaMemsetAsync(d_bad, 0, sizeof(int), s));
    for (int l = 0; l < L; ++l) {
        const float* a_l = e.quant_alpha + (size_t)l * e.quant_alpha_stride;
        launch_ternary_dist_stats(p.qkv_wm[l], a_l + 0, 3*C*C, d_cnt, d_bad, s);
        launch_ternary_dist_stats(p.out_wm[l], a_l + 1, C*C,   d_cnt, d_bad, s);
        if (e.opt_per_expert_alpha) {
            for (int ex = 0; ex < E; ++ex) {
                WeightMasterBuf w1e = p.exp_w1_wm[l];
                w1e.n = (size_t)hi * C;
                w1e.ptr = reinterpret_cast<uint8_t*>(w1e.ptr) + (size_t)ex * hi * C * ((w1e.fmt == WFMT_FP32) ? 4 : 2);
                launch_ternary_dist_stats(w1e, a_l + 2 + ex, hi*C, d_cnt, d_bad, s);
                WeightMasterBuf w2e = p.exp_w2_wm[l];
                w2e.n = (size_t)C * hi;
                w2e.ptr = reinterpret_cast<uint8_t*>(w2e.ptr) + (size_t)ex * C * hi * ((w2e.fmt == WFMT_FP32) ? 4 : 2);
                launch_ternary_dist_stats(w2e, a_l + 2 + E + ex, C*hi, d_cnt, d_bad, s);
            }
        } else {
            launch_ternary_dist_stats(p.exp_w1_wm[l], a_l + 2,     E*hi*C, d_cnt, d_bad, s);
            launch_ternary_dist_stats(p.exp_w2_wm[l], a_l + 2 + E, E*C*hi, d_cnt, d_bad, s);
        }
    }
    unsigned long long h_cnt[3] = {0, 0, 0};
    int h_bad = 0;
    CUDA_CHECK(cudaMemcpyAsync(h_cnt, d_cnt, sizeof(h_cnt), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(&h_bad, d_bad, sizeof(h_bad), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    cudaFree(d_cnt); cudaFree(d_bad);
    double tot = (double)(h_cnt[0] + h_cnt[1] + h_cnt[2]);
    py::dict d;
    d["neg1_pct"]  = tot > 0 ? 100.0 * (double)h_cnt[0] / tot : 0.0;
    d["zero_pct"]  = tot > 0 ? 100.0 * (double)h_cnt[1] / tot : 0.0;
    d["pos1_pct"]  = tot > 0 ? 100.0 * (double)h_cnt[2] / tot : 0.0;
    d["nonfinite"] = (h_bad != 0);
    d["total_w"]   = (uint64_t)(h_cnt[0] + h_cnt[1] + h_cnt[2]);
    return d;
}

static py::dict py_get_scalar_stats() {
    auto& e = get_engine();
    const int L = e.cfg.n_layers, H = e.cfg.n_heads, C = e.cfg.d_model;
    std::vector<float> g_all, dg_all, n1_all, n2_all, vs_all, dvs_all;
    std::vector<float> buf(std::max(C, H));
    for (int l = 0; l < L; ++l) {
        cudaMemcpy(buf.data(), e.params.gamma_raw[l], H * sizeof(float), cudaMemcpyDeviceToHost);
        for (int h = 0; h < H; ++h) g_all.push_back(1.0f / (1.0f + std::exp(-buf[h])));
        cudaMemcpy(buf.data(), e.ws.d_gamma[l], H * sizeof(float), cudaMemcpyDeviceToHost);
        for (int h = 0; h < H; ++h) dg_all.push_back(buf[h]);
        cudaMemcpy(buf.data(), e.params.norm1_fp32[l], C * sizeof(float), cudaMemcpyDeviceToHost);
        for (int c = 0; c < C; ++c) n1_all.push_back(buf[c]);
        cudaMemcpy(buf.data(), e.params.norm2_fp32[l], C * sizeof(float), cudaMemcpyDeviceToHost);
        for (int c = 0; c < C; ++c) n2_all.push_back(buf[c]);
        float vs = 0.0f, dvs = 0.0f;
        cudaMemcpy(&vs, e.params.lsf_vscale[l], sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(&dvs, e.ws.d_lsf_vscale[l], sizeof(float), cudaMemcpyDeviceToHost);
        vs_all.push_back(vs);
        dvs_all.push_back(dvs);
    }
    auto minmaxmean = [](const std::vector<float>& v) {
        float mn = 1e30f, mx = -1e30f, sm = 0.0f;
        for (float x : v) { if (x < mn) mn = x; if (x > mx) mx = x; sm += x; }
        py::dict r;
        r["min"] = mn; r["max"] = mx; r["mean"] = sm / std::max<size_t>(1, v.size());
        return r;
    };
    double dg_norm = 0.0, dvs_norm = 0.0;
    for (float x : dg_all) dg_norm += (double)x * x;
    for (float x : dvs_all) dvs_norm += (double)x * x;
    py::dict d;
    d["gamma"]        = minmaxmean(g_all);
    d["d_gamma_norm"] = std::sqrt(dg_norm);
    d["norm1"]        = minmaxmean(n1_all);
    d["norm2"]        = minmaxmean(n2_all);
    d["lsf_vscale"]   = minmaxmean(vs_all);
    d["d_vscale_norm"]= std::sqrt(dvs_norm);
    return d;
}

static py::dict py_get_grad_norm_sq() {
    float gns = 0.0f, clip = 0.0f, lr = 0.0f;
    cudaMemcpy(&gns,  get_engine().ws.grad_norm_sq, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&clip, get_engine().ws.d_clip_coef,  sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lr,   get_engine().ws.d_lr,         sizeof(float), cudaMemcpyDeviceToHost);
    py::dict d;
    d["grad_norm_sq"] = gns;
    d["clip_coef"]    = clip;
    d["lr"]           = lr;
    return d;
}

// ---------------------------------------------------------------------------
// MODULE DEFINITION
// ---------------------------------------------------------------------------
PYBIND11_MODULE(native_cuda_engine, m) {
    m.doc() = R"(
Jarvis-Q1.58-500M Native CUDA Training Engine
==============================================
Hardware target: NVIDIA GeForce RTX 5070 (GB205, Blackwell SM120)
  48 SMs | 6144 CUDA cores | 12 GB GDDR7 | 672 GB/s | 48 MB L2 | 2.51 GHz

Architecture (LOCKED per architecture.md):
  24 layers | d_model=1024 | 16 heads | D=64
  O(N) Associative Linear Attention with ELU+1+RoPE feature maps
  Q1.58 Spiking Ternary Quantization (BitNet b1.58) with AbsMean + STE
  4-expert Top-2 MoE with load-balance aux loss
  Liquid State Fusion (LSF) SNN membrane dynamics
  Reflective regularization penalty

Usage:
    import native_cuda_engine as ce
    ce.init_default(device=0)
    ce.warmup(3)
    ce.capture_graph()
    for batch in loader:
        loss = ce.train_step(batch)  # or: ce.replay(); loss = ce.get_loss()
)";

    m.def("init", &py_init,
          "Initialize engine with explicit config",
          py::arg("batch_size")=8, py::arg("seq_len")=512,
          py::arg("d_model")=1024, py::arg("n_heads")=16, py::arg("n_layers")=24,
          py::arg("n_experts")=4, py::arg("top_k")=2, py::arg("expert_hidden")=2048,
          py::arg("vocab_size")=50257, py::arg("vocab_padded")=50304,
          py::arg("chunk_size")=64, py::arg("accum_steps")=2,
          py::arg("lr")=1e-4f, py::arg("beta1")=0.9f, py::arg("beta2")=0.999f,
          py::arg("eps")=1e-8f, py::arg("weight_decay")=0.01f, py::arg("grad_clip")=1.0f,
          py::arg("balance_alpha")=0.01f, py::arg("reflect_lambda")=0.01f,
          py::arg("lsf_alpha_min")=0.1f, py::arg("lsf_alpha_max")=0.99f,
          py::arg("device")=0,
          py::arg("warmup_steps")=100, py::arg("decay_steps")=10000,
          py::arg("min_lr_ratio")=0.1f, py::arg("lr_step_offset")=0,
          py::arg("sched_mode")=0, py::arg("no_decay_1d")=0);

    m.def("init_default",   &py_init_default,  "Init with default Jarvis config", py::arg("device")=0);
    m.def("warmup",         &py_warmup,        "Warmup steps before graph capture", py::arg("n_steps")=3);
    m.def("capture_graph",  &py_capture_graph, "Capture CUDA Graph for zero-overhead replay");
    m.def("replay",         &py_replay,        "Replay captured CUDA Graph");
    m.def("train_step",     &py_train_step,    "Run one training step, return loss", py::arg("token_ids"));
    m.def("train_step_masked", &py_train_step_masked,
          "Run one response-masked training step", py::arg("token_ids"),
          py::arg("target_mask"), py::arg("active_targets"));
    m.def("benchmark",      &py_benchmark,     "Benchmark N replays, return tok/s", py::arg("n_steps")=100);
    m.def("profile_step",   &py_profile_step,  "Profile fwd/bwd/opt timing breakdown",
          py::arg("token_ids"), py::arg("n_reps")=5);
    m.def("get_loss",       &py_get_loss,      "Read loss scalar from device");
    m.def("save_checkpoint",&py_save,          "Save checkpoint", py::arg("path"));
    m.def("load_checkpoint",&py_load,          "Load checkpoint", py::arg("path"));
    m.def("load_weight",    &py_load_weight_np,"Load single weight from numpy FP32 array",
          py::arg("key"), py::arg("arr"));
    m.def("synchronize",    &py_sync,          "Synchronize CUDA stream");
    m.def("destroy",        &py_destroy,       "Destroy engine and free GPU memory");
    m.def("memory_info",    &py_memory_info,   "Return {free_mb, total_mb, used_mb}");
    m.def("eval_loss",      &py_eval_loss,     "Deterministic forward-only loss (noise=0, no opt step)", py::arg("token_ids"));
    m.def("load_ternary_exact_bf16", &py_load_ternary_exact_bf16, "Load exact decoded ternary BF16 matrix", py::arg("key"), py::arg("arr"));
    m.def("get_vram_format_info", &py_get_vram_format_info, "Return exact VRAM format byte accounting");
    m.def("get_ternary_stats",    &py_get_ternary_stats,    "Return ternary {-1,0,+1} % distribution & nonfinite flag");
    m.def("get_scalar_stats",     &py_get_scalar_stats,     "Return unfrozen gamma/norm1/norm2/lsf_vscale ranges and grad norms");
    m.def("get_grad_norm_sq",     &py_get_grad_norm_sq,     "Return grad_norm_sq, clip_coef, and lr");
    m.def("is_graph_ready", &py_graph_ready,   "True if CUDA Graph is captured and ready");
    m.def("init_decode",    &init_decode_engine, "Initialize decode buffers and state");
    m.def("reset_decode_state", &reset_decode_state, "Reset decode recurrent states (S and H)");
    m.def("decode_step",    &decode_step_native,
          "Run single token decode step",
          py::arg("input_tok"), py::arg("pos"),
          py::arg("temperature") = 0.7f, py::arg("top_p") = 0.9f, py::arg("top_k") = 50,
          py::arg("rep_penalty") = 1.15f, py::arg("update_recent") = true);
    m.def("generate", [](const std::vector<int>& prompt, int max_new_tokens, float temperature, float top_p, int top_k, py::object callback, float rep_penalty) {
        std::function<void(int)> cb = nullptr;
        if (!callback.is_none()) {
            cb = [callback](int tok) {
                py::gil_scoped_acquire acquire;
                callback(tok);
            };
        }
        py::gil_scoped_release release;
        return generate_native(prompt, max_new_tokens, temperature, top_p, top_k, cb, rep_penalty);
    }, "Native C++ autoregressive generator",
       py::arg("prompt"), py::arg("max_new_tokens") = 128,
       py::arg("temperature") = 0.7f, py::arg("top_p") = 0.9f, py::arg("top_k") = 50,
       py::arg("callback") = py::none(),
       py::arg("rep_penalty") = 1.15f);
}
