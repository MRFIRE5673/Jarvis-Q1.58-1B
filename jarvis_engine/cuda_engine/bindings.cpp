// =============================================================================
// bindings.cpp — PyBind11 Python Interface for native_cuda_engine
// =============================================================================
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <algorithm>

#include "full_engine.h"
#include "runtime.h"
#include "decode.h"

namespace py = pybind11;

static const int* int_ptr(const py::array_t<int>& a) {
    return static_cast<const int*>(a.request().ptr);
}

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
    int sched_mode, int no_decay_1d, int freeze_backbone
) {
    JarvisConfig cfg;
    cfg.batch_size      = batch_size;
    cfg.seq_len         = seq_len;
    cfg.d_model         = d_model;
    cfg.n_heads         = n_heads;
    cfg.head_dim        = d_model / n_heads;
    cfg.n_layers        = n_layers;
    cfg.n_experts       = n_experts;
    cfg.top_k           = top_k;
    cfg.expert_hidden   = expert_hidden;
    cfg.vocab_size      = vocab_size;
    cfg.vocab_padded    = vocab_padded;
    cfg.chunk_size      = chunk_size;
    cfg.accum_steps     = accum_steps;
    cfg.lr              = lr;
    cfg.beta1           = beta1;
    cfg.beta2           = beta2;
    cfg.eps             = eps;
    cfg.weight_decay    = weight_decay;
    cfg.grad_clip       = grad_clip;
    cfg.balance_alpha   = balance_alpha;
    cfg.reflect_lambda  = reflect_lambda;
    cfg.lsf_alpha_min   = lsf_alpha_min;
    cfg.lsf_alpha_max   = lsf_alpha_max;
    cfg.warmup_steps    = warmup_steps;
    cfg.decay_steps     = decay_steps;
    cfg.lr_step_offset  = lr_step_offset;
    cfg.min_lr_ratio    = min_lr_ratio;
    cfg.sched_mode      = sched_mode;
    cfg.no_decay_1d     = no_decay_1d;
    cfg.freeze_backbone = freeze_backbone;
    cfg.device          = device;
    get_engine().init(cfg, device);
}

static void py_init_infer(
    int d_model, int n_heads, int n_layers,
    int n_experts, int top_k, int expert_hidden,
    int vocab_size, int vocab_padded,
    float lsf_alpha_min, float lsf_alpha_max,
    int device
) {
    JarvisConfig cfg;
    cfg.batch_size    = 1;
    cfg.seq_len       = 1;
    cfg.d_model       = d_model;
    cfg.n_heads       = n_heads;
    cfg.head_dim      = d_model / n_heads;
    cfg.n_layers      = n_layers;
    cfg.n_experts     = n_experts;
    cfg.top_k         = top_k;
    cfg.expert_hidden = expert_hidden;
    cfg.vocab_size    = vocab_size;
    cfg.vocab_padded  = vocab_padded;
    cfg.lsf_alpha_min = lsf_alpha_min;
    cfg.lsf_alpha_max = lsf_alpha_max;
    cfg.device        = device;
    get_engine().init_infer(cfg, device);
}

static void py_init_default(int device = 0) {
    JarvisConfig cfg;
    cfg.device = device;
    get_engine().init(cfg, device);
}

static void py_warmup(int n_steps = 3) { get_engine().warmup(n_steps); }
static void py_capture_graph() { get_engine().capture_graph(); }
static void py_replay() { get_engine().replay(); }
static float py_train_step(const py::array_t<int>& token_ids) { return get_engine().train_step(int_ptr(token_ids)); }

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

static float py_benchmark(int n_steps = 100) { return get_engine().benchmark(n_steps); }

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

static void py_save(const std::string& path) { get_engine().save_checkpoint(path.c_str()); }
static void py_load(const std::string& path) { get_engine().load_checkpoint(path.c_str()); }
static void py_sync() { get_runtime().sync(); }
static void py_destroy() {
    destroy_decode_engine();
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

static bool py_graph_ready() { return get_runtime().is_graph_ready(); }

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
    e.weights_quantized = false;
    e.alpha_ready = false;
    auto& p = e.params;
    cudaStream_t s = get_runtime().get_stream();

    if (key == "emb") {
        upload_weight_master_fp32(p.tok_emb_wm, src, n, s);
    } else if (key.rfind("qkv.", 0) == 0) {
        upload_weight_master_fp32(p.qkv_wm[std::stoi(key.substr(4))], src, n, s);
    } else if (key.rfind("out.", 0) == 0) {
        upload_weight_master_fp32(p.out_wm[std::stoi(key.substr(4))], src, n, s);
    } else if (key.rfind("w1.", 0) == 0) {
        upload_weight_master_fp32(p.exp_w1_wm[std::stoi(key.substr(3))], src, n, s);
    } else if (key.rfind("w2.", 0) == 0) {
        upload_weight_master_fp32(p.exp_w2_wm[std::stoi(key.substr(3))], src, n, s);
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
        cudaMemcpy(p.gamma_raw[std::stoi(key.substr(6))], src, n * sizeof(float), cudaMemcpyHostToDevice);
    } else if (key.rfind("lsf_vscale.", 0) == 0) {
        cudaMemcpy(p.lsf_vscale[std::stoi(key.substr(11))], src, n * sizeof(float), cudaMemcpyHostToDevice);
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
    float prev_noise = e.cfg.router_noise;
    e.cfg.router_noise = 0.0f;
    e.ws.use_target_mask = false;
    e.ws.active_target_count = 0;
    if (!e.weights_quantized) e.quantize_all_weights();
    CUDA_CHECK(cudaMemcpyAsync(e.ws.token_ids, int_ptr(token_ids),
        (size_t)e.cfg.NT() * sizeof(int), cudaMemcpyHostToDevice, s));
    e.forward_microstep(0);
    rt.sync();
    e.cfg.router_noise = prev_noise;
    float loss = 0.0f;
    CUDA_CHECK(cudaMemcpy(&loss, e.ws.loss, sizeof(float), cudaMemcpyDeviceToHost));
    return loss * (float)e.cfg.accum_steps;
}

static void py_load_ternary_exact_bf16(const std::string& key, const py::array_t<float>& arr) {
    auto buf = arr.request();
    const float* src = static_cast<const float*>(buf.ptr);
    size_t n = buf.size;
    auto& e = get_engine();
    auto& p = e.params;
    auto& lt = get_cublaslt();
    const int C = e.cfg.d_model, E = e.cfg.n_experts, hi = e.cfg.expert_hidden, Vp = e.cfg.vocab_padded;
    cudaStream_t s = get_runtime().get_stream();

    if (key == "emb") {
        upload_weight_master_fp32(p.tok_emb_wm, src, n, s);
        lt.cache_lm_fp8_i16(p.tok_emb_wm.ptr, Vp, C, s);
    } else if (key.rfind("qkv.", 0) == 0) {
        int l = std::stoi(key.substr(4));
        put_bf16(e.ws.w_tmp_bf16, src, n);
        lt.cache_exact_ternary_nvfp4_dual(p.qkv_wm[l].ptr, e.ws.w_tmp_bf16, 3 * C, C, s);
    } else if (key.rfind("out.", 0) == 0) {
        int l = std::stoi(key.substr(4));
        put_bf16(e.ws.w_tmp_bf16, src, n);
        lt.cache_exact_ternary_nvfp4_dual(p.out_wm[l].ptr, e.ws.w_tmp_bf16, C, C, s);
    } else if (key.rfind("w1.", 0) == 0) {
        int l = std::stoi(key.substr(3));
        const size_t stride = (size_t)hi * C;
        for (int ex = 0; ex < E; ++ex) {
            put_bf16(e.ws.w_tmp_bf16, src + (size_t)ex * stride, stride);
            lt.cache_exact_ternary_nvfp4_dual(p.exp_w1_wm[l].ptr + (size_t)ex * stride, e.ws.w_tmp_bf16, hi, C, s);
        }
    } else if (key.rfind("w2.", 0) == 0) {
        int l = std::stoi(key.substr(3));
        const size_t stride = (size_t)C * hi;
        for (int ex = 0; ex < E; ++ex) {
            put_bf16(e.ws.w_tmp_bf16, src + (size_t)ex * stride, stride);
            lt.cache_exact_ternary_nvfp4_dual(p.exp_w2_wm[l].ptr + (size_t)ex * stride, e.ws.w_tmp_bf16, C, hi, s);
        }
    } else {
        throw std::invalid_argument("Unsupported key for load_ternary_exact_bf16: " + key);
    }
    get_runtime().sync();
    e.weights_quantized = true;
}

static py::array_t<float> py_get_expert_biases() {
    auto& e = get_engine();
    const int L = e.cfg.n_layers, E = e.cfg.n_experts;
    py::array_t<float> out({L, E});
    CUDA_CHECK(cudaMemcpy(out.mutable_data(), e.ws.expert_biases,
                          (size_t)L * E * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}

static void py_set_expert_biases(const py::array_t<float>& arr) {
    auto buf = arr.request();
    auto& e = get_engine();
    const size_t need = (size_t)e.cfg.n_layers * e.cfg.n_experts;
    if ((size_t)buf.size != need)
        throw py::value_error("expert_biases size mismatch");
    CUDA_CHECK(cudaMemcpy(e.ws.expert_biases, buf.ptr,
                          need * sizeof(float), cudaMemcpyHostToDevice));
}

static py::dict py_get_vram_format_info() {
    auto& e = get_engine();
    auto& pb = e.params.vf_bytes;
    auto& gb = e.ws.vf_grad_bytes;
    py::dict d;
    d["opt_fmt"]           = "int8_blk256";
    d["weight_fmt"]        = "int16_sr";
    d["grad_fmt"]          = "bf16";
    d["freeze_backbone"]   = (e.cfg.freeze_backbone != 0);
    d["trainable_params"]  = (uint64_t)pb.trainable_params;
    d["opt_mib"]           = pb.opt_bytes / 1048576.0;
    d["w_master_mib"]      = pb.w_master_bytes / 1048576.0;
    d["w_active_bf16_mib"] = pb.w_active_bf16 / 1048576.0;
    d["grad_mib"]          = gb.grad_bytes / 1048576.0;
    d["nvfp4_pool_mib"]    = get_cublaslt().nvfp4_w_pool_bytes / 1048576.0;
    d["total_owg_mib"]     = (pb.opt_bytes + pb.w_master_bytes + gb.grad_bytes) / 1048576.0;
    d["bytes_per_param"]   = pb.trainable_params ? (double)(pb.opt_bytes + pb.w_master_bytes + gb.grad_bytes) / (double)pb.trainable_params : 0.0;
    return d;
}

static py::dict py_get_ternary_stats() {
    auto& e = get_engine();
    auto& p = e.params;
    const int L = e.cfg.n_layers, C = e.cfg.d_model, E = e.cfg.n_experts, hi = e.cfg.expert_hidden;
    cudaStream_t s = get_runtime().get_stream();
    unsigned long long* d_cnt = nullptr;
    int* d_bad = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cnt, 3 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_bad, sizeof(int)));
    CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 3 * sizeof(unsigned long long), s));
    CUDA_CHECK(cudaMemsetAsync(d_bad, 0, sizeof(int), s));
    for (int l = 0; l < L; ++l) {
        const float* a_l = e.quant_alpha + (size_t)l * JarvisEngine::kAlphaStride;
        launch_ternary_dist_stats(p.qkv_wm[l],    a_l + 0, 3*C*C,  d_cnt, d_bad, s);
        launch_ternary_dist_stats(p.out_wm[l],    a_l + 1, C*C,    d_cnt, d_bad, s);
        launch_ternary_dist_stats(p.exp_w1_wm[l], a_l + 2, E*hi*C, d_cnt, d_bad, s);
        launch_ternary_dist_stats(p.exp_w2_wm[l], a_l + 3, E*C*hi, d_cnt, d_bad, s);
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
        if (e.ws.d_gamma && e.ws.d_gamma[l]) {
            cudaMemcpy(buf.data(), e.ws.d_gamma[l], H * sizeof(float), cudaMemcpyDeviceToHost);
            for (int h = 0; h < H; ++h) dg_all.push_back(buf[h]);
        }
        cudaMemcpy(buf.data(), e.params.norm1_fp32[l], C * sizeof(float), cudaMemcpyDeviceToHost);
        for (int c = 0; c < C; ++c) n1_all.push_back(buf[c]);
        cudaMemcpy(buf.data(), e.params.norm2_fp32[l], C * sizeof(float), cudaMemcpyDeviceToHost);
        for (int c = 0; c < C; ++c) n2_all.push_back(buf[c]);
        float vs = 0.0f, dvs = 0.0f;
        cudaMemcpy(&vs, e.params.lsf_vscale[l], sizeof(float), cudaMemcpyDeviceToHost);
        vs_all.push_back(vs);
        if (e.ws.d_lsf_vscale && e.ws.d_lsf_vscale[l]) {
            cudaMemcpy(&dvs, e.ws.d_lsf_vscale[l], sizeof(float), cudaMemcpyDeviceToHost);
            dvs_all.push_back(dvs);
        }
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
    d["gamma"]         = minmaxmean(g_all);
    d["d_gamma_norm"]  = std::sqrt(dg_norm);
    d["norm1"]         = minmaxmean(n1_all);
    d["norm2"]         = minmaxmean(n2_all);
    d["lsf_vscale"]    = minmaxmean(vs_all);
    d["d_vscale_norm"] = std::sqrt(dvs_norm);
    d["lsf_vscale_vec"] = vs_all;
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

static void py_jt2b_load_emb_fp8(const py::bytes& raw, float scale) {
    char* ptr = nullptr; py::ssize_t sz = 0;
    if (PYBIND11_BYTES_AS_STRING_AND_SIZE(raw.ptr(), &ptr, &sz) != 0)
        throw py::value_error("Invalid bytes for jt2b_load_emb_fp8");
    jt2b_load_emb_fp8(reinterpret_cast<const uint8_t*>(ptr), (size_t)sz, scale);
}

static void py_jt2b_load_f32(const std::string& name, int layer, const py::array_t<float>& arr) {
    auto buf = arr.request();
    jt2b_load_f32(name.c_str(), layer, static_cast<const float*>(buf.ptr), (size_t)buf.size);
}

static void py_jt2b_load_ternary_2bit(const std::string& kind, int layer, const py::bytes& raw, float alpha) {
    char* ptr = nullptr; py::ssize_t sz = 0;
    if (PYBIND11_BYTES_AS_STRING_AND_SIZE(raw.ptr(), &ptr, &sz) != 0)
        throw py::value_error("Invalid bytes for jt2b_load_ternary_2bit");
    jt2b_load_ternary_2bit(kind.c_str(), layer, reinterpret_cast<const uint8_t*>(ptr), (size_t)sz, alpha);
}

PYBIND11_MODULE(native_cuda_engine, m) {
    m.doc() = "Jarvis-Q1.58 Production Native CUDA Engine (SM120a NVFP4 + FP8 LM Head + S2 + JT2B)";

    m.def("init", &py_init,
          "Initialize training engine with explicit config",
          py::arg("batch_size")=16, py::arg("seq_len")=512,
          py::arg("d_model")=1024, py::arg("n_heads")=16, py::arg("n_layers")=24,
          py::arg("n_experts")=4, py::arg("top_k")=2, py::arg("expert_hidden")=2048,
          py::arg("vocab_size")=50257, py::arg("vocab_padded")=50304,
          py::arg("chunk_size")=64, py::arg("accum_steps")=2,
          py::arg("lr")=6e-4f, py::arg("beta1")=0.9f, py::arg("beta2")=0.95f,
          py::arg("eps")=1e-8f, py::arg("weight_decay")=0.1f, py::arg("grad_clip")=1.0f,
          py::arg("balance_alpha")=0.0f, py::arg("reflect_lambda")=0.01f,
          py::arg("lsf_alpha_min")=0.1f, py::arg("lsf_alpha_max")=0.99f,
          py::arg("device")=0,
          py::arg("warmup_steps")=30, py::arg("decay_steps")=10000,
          py::arg("min_lr_ratio")=0.1f, py::arg("lr_step_offset")=0,
          py::arg("sched_mode")=1, py::arg("no_decay_1d")=1,
          py::arg("freeze_backbone")=0);

    m.def("init_infer", &py_init_infer,
          "Initialize lightweight inference-only runtime (zero training allocations)",
          py::arg("d_model")=1024, py::arg("n_heads")=16, py::arg("n_layers")=24,
          py::arg("n_experts")=4, py::arg("top_k")=2, py::arg("expert_hidden")=2048,
          py::arg("vocab_size")=50257, py::arg("vocab_padded")=50304,
          py::arg("lsf_alpha_min")=0.1f, py::arg("lsf_alpha_max")=0.99f,
          py::arg("device")=0);

    m.def("init_default",   &py_init_default,  "Init with default Jarvis config", py::arg("device")=0);
    m.def("warmup",         &py_warmup,        "Warmup steps", py::arg("n_steps")=3);
    m.def("capture_graph",  &py_capture_graph, "No-op in sparse MoE mode");
    m.def("replay",         &py_replay,        "Disabled in sparse MoE mode");
    m.def("train_step",     &py_train_step,    "Run one training step, return loss", py::arg("token_ids"));
    m.def("train_step_masked", &py_train_step_masked,
          "Run one response-masked training step", py::arg("token_ids"),
          py::arg("target_mask"), py::arg("active_targets"));
    m.def("benchmark",      &py_benchmark,     "Unavailable in sparse MoE mode", py::arg("n_steps")=100);
    m.def("profile_step",   &py_profile_step,  "Profile fwd/bwd/opt timing breakdown",
          py::arg("token_ids"), py::arg("n_reps")=5);
    m.def("get_loss",       &py_get_loss,      "Read loss scalar from device");
    m.def("save_checkpoint",&py_save,          "Save FP32-compatible v2 checkpoint", py::arg("path"));
    m.def("load_checkpoint",&py_load,          "Load FP32-compatible v1/v2 checkpoint", py::arg("path"));
    m.def("load_weight",    &py_load_weight_np,"Load single weight from numpy FP32 array",
          py::arg("key"), py::arg("arr"));
    m.def("synchronize",    &py_sync,          "Synchronize CUDA stream");
    m.def("destroy",        &py_destroy,       "Destroy engine and free GPU memory");
    m.def("memory_info",    &py_memory_info,   "Return {free_mb, total_mb, used_mb}");
    m.def("eval_loss",      &py_eval_loss,     "Deterministic forward-only loss (noise=0)", py::arg("token_ids"));
    m.def("load_ternary_exact_bf16", &py_load_ternary_exact_bf16, "Load decoded ternary matrix into NVFP4/FP8 cache",
          py::arg("key"), py::arg("arr"));
    m.def("get_expert_biases",    &py_get_expert_biases,    "Return [L, E] DeepSeek-V3 routing biases");
    m.def("set_expert_biases",    &py_set_expert_biases,    "Set [L, E] DeepSeek-V3 routing biases", py::arg("arr"));
    m.def("get_vram_format_info", &py_get_vram_format_info, "Return S2 VRAM format accounting");
    m.def("get_ternary_stats",    &py_get_ternary_stats,    "Return ternary {-1,0,+1} distribution");
    m.def("get_scalar_stats",     &py_get_scalar_stats,     "Return gamma/norm1/norm2/lsf_vscale ranges");
    m.def("get_grad_norm_sq",     &py_get_grad_norm_sq,     "Return grad_norm_sq, clip_coef, and lr");
    m.def("is_graph_ready", &py_graph_ready,   "True if CUDA Graph is captured");

    // Lightweight JT2B inference-only API (<400 MiB VRAM on E=4)
    m.def("jt2b_init",              &jt2b_init, "Init lightweight JT2B inference engine",
          py::arg("L"), py::arg("C"), py::arg("H"), py::arg("E"),
          py::arg("hi"), py::arg("V"), py::arg("Vp"),
          py::arg("lsf_alpha_min")=0.1f, py::arg("lsf_alpha_max")=0.99f);
    m.def("jt2b_load_emb_fp8",      &py_jt2b_load_emb_fp8,      "Load packed FP8 E4M3 embedding/LM-head");
    m.def("jt2b_load_f32",          &py_jt2b_load_f32,          "Load FP32 vector/router/bias into JT2B engine");
    m.def("jt2b_load_ternary_2bit", &py_jt2b_load_ternary_2bit, "Load packed 2-bit ternary matrix into JT2B engine");
    m.def("jt2b_is_loaded",         &jt2b_is_loaded,            "True if JT2B weights are loaded");
    m.def("destroy_decode",         &destroy_decode_engine,     "Free JT2B/decode buffers");
    m.def("init_decode",            &init_decode_engine,        "Initialize decode buffers and state");
    m.def("reset_decode_state",     &reset_decode_state,        "Reset decode recurrent states");
    m.def("set_logit_bitmask", [](py::bytes b) {
        std::string s = b;
        set_logit_bitmask(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }, "Set optional 50,304-bit (6,288-byte) token logit bitmask", py::arg("mask"));
    m.def("clear_logit_bitmask",    &clear_logit_bitmask,       "Clear custom token logit bitmask");
    m.def("set_codeact_fsm",        &set_codeact_fsm,           "Enable/disable CodeAct tag FSM logit masking", py::arg("enabled"));
    m.def("decode_step",            &decode_step_native,        "Run single token decode step",
          py::arg("input_tok"), py::arg("pos"),
          py::arg("temperature") = 0.7f, py::arg("top_p") = 0.9f, py::arg("top_k") = 50,
          py::arg("rep_penalty") = 1.15f, py::arg("update_recent") = true);
    m.def("generate", [](const std::vector<int>& prompt, int max_new_tokens, float temperature, float top_p, int top_k, py::object callback, float rep_penalty, const std::vector<std::vector<int>>& stop_token_seqs) {
        std::function<void(int)> cb = nullptr;
        if (!callback.is_none()) {
            cb = [callback](int tok) {
                py::gil_scoped_acquire acquire;
                callback(tok);
            };
        }
        py::gil_scoped_release release;
        return generate_native(prompt, max_new_tokens, temperature, top_p, top_k, cb, rep_penalty, stop_token_seqs);
    }, "Native C++ autoregressive generator",
       py::arg("prompt"), py::arg("max_new_tokens") = 128,
       py::arg("temperature") = 0.7f, py::arg("top_p") = 0.9f, py::arg("top_k") = 50,
       py::arg("callback") = py::none(),
       py::arg("rep_penalty") = 1.15f,
       py::arg("stop_token_seqs") = std::vector<std::vector<int>>{});
}
