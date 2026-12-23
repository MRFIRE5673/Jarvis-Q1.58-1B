#pragma once
// =============================================================================
// decode.h — Lightweight Native CUDA JT2B Inference & Sampling Engine
// =============================================================================
#include <vector>
#include <cstdint>
#include <functional>

void init_decode_engine();
void destroy_decode_engine();
void reset_decode_state();

// Optional 50,304-bit (6,288-byte) token logit bitmask + CodeAct FSM guard
void set_logit_bitmask(const uint8_t* mask, size_t nbytes);
void clear_logit_bitmask();
void set_codeact_fsm(bool enabled);

// Lightweight JT2B inference-only loader (zero training/opt/grad/NVFP4 buffers!)
void jt2b_init(int L, int C, int H, int E, int hi, int V, int Vp,
               float lsf_alpha_min = 0.1f, float lsf_alpha_max = 0.99f);
void jt2b_load_emb_fp8(const uint8_t* data, size_t nbytes, float scale);
void jt2b_load_f32(const char* name, int layer, const float* data, size_t count);
void jt2b_load_ternary_2bit(const char* kind, int layer, const uint8_t* packed, size_t nbytes, float alpha);
bool jt2b_is_loaded();

int decode_step_native(int input_tok, int pos, float temperature, float top_p, int top_k,
                       float rep_penalty = 1.15f, bool update_recent = true);
std::vector<int> generate_native(
    const std::vector<int>& prompt,
    int max_new_tokens,
    float temperature,
    float top_p,
    int top_k,
    std::function<void(int)> token_callback = nullptr,
    float rep_penalty = 1.15f,
    const std::vector<std::vector<int>>& stop_token_seqs = {}
);
