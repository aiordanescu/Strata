// src/q4lite/q4_loop.hpp - the owner's Loop adapter (Qwen4-35B-A3B-Loop.safetensors, format strata_dual_coda_loop_v1) for strata-q4-lite.
//
// Math (the owner's trainer 03_train_dual_coda_loop.py, forward_looped):
//   pass 0 runs the stock layers 0..core_end-1; the anchor is the residual entering the core (layer 12), m_prev the residual after the core's last layer.
//   Extra pass p = 1 .. T-1: h = anchor; for every core layer il (12..27):
//       h = h + sigmoid(gate_il) * up_il( silu( down_il( rms(m_prev - h) * (1 + norm_il) ) ) )        (ONE rms over the whole hc*D vector, eps 1e-6)
//       the layer il runs with core_lora.pass_p.il on both sub-layers; m_prev = h after the pass.
//   LoRA: y += 0.25 * B (A x), x = the hyper-connection-mixed input of the sub-layer, y = the sub-layer's output before the inject; "attn" on the
//   token mixer, "mlp" on the MoE block.  The coda layers (28..39) carry coda_lora.<universal|compact>.il (T >= 2 only), their delta times
//   cd_omega[il - 28] on the tokens from the first </think> (248069) on.
// Off (loop_passes < 2) the engine never constructs this class.
//
// A second format, alesha-pro's v3 export (safetensors metadata `format: alesha-v3`, or `workspace_entry.*` tensors) as jasontitus's
// loopedqwen-next writes it (sliderforthewin/Looped-Qwen4-35B-A3B, ckpt_best_alesha_v3.safetensors + .json; ported from our Talus fork,
// aiordanescu/talus-public src/kernels/cuda/loop_adapter.cu):
//   pass 0 as above; extra pass p = 1 .. T-1 starts with the workspace entry
//       ns = gnorm(m_prev) * norm_s, na = gnorm(anchor) * norm_a          (RMSNorm per (token, stream), eps 1e-6)
//       d  = entry_b (entry_a [ns | na])
//       h  = a + gs * (s_hat - a) + gm * d * ds,   a = anchor, s_hat = ns * rms(a) [/ rms(ns) for s_hat_mode rms_match],
//            ds = rms(a) / rms(d) when delta_rms_match (else 1)                                (every rms per (token, stream))
//   and the core layers that have a mixer (all, or the sidecar's mixer_layers) first run
//       d = mix_b (mix_a (gnorm(m_prev) * norm));   h = h + dk * h + g * d * ds,   ds = rms(h) / rms(d) when delta_rms_match
//   m_prev = the previous pass's core exit (mixer_source core_exit).  The per-pass gates gs, gm, g, dk are base + pass[p-1] + rem[T-1-p]
//   (slots clamped to T_max - 2), through tanh (gs always, the others with delta_rms_match).  Only adapters whose LoRA B matrices are all
//   zero (Titus's) are accepted: q4-lite has no projection-level LoRA hooks, and their LoRAs do nothing.  LoopCD must be 0.
//
// A third format, Loop4-HC v3.0 (0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B, Apache-2.0; the sidecar <stem>.json says
// "version": "loop4-hc-v3.0-zero-lora"; ported from our Talus fork, which shares loop4hc_bridge.cuh with this file):
//   the same skeleton (core 12..27, 4 streams, an entry before every extra pass), but both bridges are softmax depth
//   attention over the pass HISTORY, and the mixers run AFTER their layers (15, 19, 23, 27):
//       entry, pass p:   base = anchor,  candidates = [anchor, rms_match(s_0, anchor) .. rms_match(s_{p-1}, anchor)]
//       mixer, layer l:  base = x (layer l's output on pass p), candidates = [x, rms_match(m_0, x) .. ]  (m_k: layer l's
//                        output on pass k)
//       q = unit(base) q_proj + q_hor, k_j = unit(C_j) k_proj (per stream, 2048 -> 64), alpha = softmax(q.k / 8 + slot bias)
//       s = sum alpha_j C_j;  delta = B (A [norm_s(s) | norm_a(anchor)]) (entry) or B (A norm(s)) (mixer)
//       out = base + g1 * (s - base) + g2 * delta * rms(base) / rms(delta)
//   s_k = pass k's core exit (layer 27's output, after its mixer).  No LoRAs, no LoopCD here.
//   Prompt-Split (--loop-prompt-split / a request's loop_prompt_split): a prompt forward runs every pass with the
//   bridges off (an extra pass starts from the anchor, no mixers) and hands the coda pass 0's exit, as vllm_loop4hc.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace strata::q4lite {

class LoopAdapter {
public:
    ~LoopAdapter() { destroy(); }
    // coda: "universal" | "compact";  max_tokens: the engine's widest forward()
    bool load(const std::string& path, const std::string& coda, int passes, int D, int hc, int n_layers, int max_tokens, int device, std::string& err);
    void destroy();

    int passes() const { return passes_; }
    int core_start() const { return core_start_; }
    int core_end() const { return core_end_; }
    bool is_core(int il) const { return il >= core_start_ && il < core_end_; }
    const std::string& summary() const { return summary_; }

    // the after-</think> flags of the N tokens at positions pos0 ..: call once per forward() (before the layers)
    void set_flags(const int* ids, int N, int pos0, cudaStream_t s);
    // h [N, hc*D] += sigmoid(gate) * up(silu(down(rms(m_prev - h) * (1 + norm)))) of core layer il
    void mixer(int il, float* h, const float* mprev, int N, cudaStream_t s);
    // y [N, D] += 0.25 * B(A x) of the (pass, il, kind) LoRA when there is one; kind 0 = attn (token mixer), 1 = mlp (MoE)
    void lora_add(int kind, int pass, int il, const float* x, float* y, int N, cudaStream_t s);

    // ---- Loop4-HC v3.0 (see the top of this file)
    bool l4() const { return l4_; }
    int l4_tap(int il) const;                          // the index of core layer il among the kept layers (the mixer layers and the core exit), -1: none
    bool l4_has_mixer(int il) const { return l4_ && is_core(il) && l4mix_[il - core_start_].a != nullptr; }
    int l4_slots() const { return l4_ ? 1 + n_taps_ * (passes_ - 1) : 0; }   // history rows per token: the anchor, then (tap, pass 0 .. T-2)
    int l4_slot(int tap, int pass) const { return 1 + tap * (passes_ - 1) + pass; }
    int n_taps() const { return n_taps_; }
    // h [N, hc*D] = the workspace entry of extra pass `pass` (1 .. T-1); exits[k] = pass k's core exit (k < pass)
    void entry4(int pass, const float* anchor, const float* const* exits, float* h, int N, cudaStream_t s);
    // h [N, hc*D] = the mixer after core layer il on extra pass `pass` (in place); taps[k] = layer il's output on pass k (k < pass)
    void mixer4(int il, int pass, float* h, const float* const* taps, int N, cudaStream_t s);
    // the bridges' 1..4-row kernels (loop4hc_bridge_fast.cuh) and the transposed low-rank B: on unless STRATA_Q4_L4_FAST=0; the same bits either way.
    // prefer_l4_fast(false) before load(): the kernels as before (tools/loop4hc/parity_test.cu compares the two)
    void prefer_l4_fast(bool on) { l4_fast_pref_ = on; }
    bool l4_fast() const { return l4_fast_; }

    // ---- the v3 format (alesha-v3 / Titus)
    bool v3() const { return v3_; }
    bool has_mixer3(int il) const { return v3_ && is_core(il) && mix3_[il - core_start_].a != nullptr; }
    // h [N, hc*D] = the workspace entry of extra pass `pass` (1 .. T-1) from the anchor and the previous pass's core exit
    void entry3(int pass, const float* anchor, const float* mprev, float* h, int N, cudaStream_t s);
    // h [N, hc*D] = the cross-pass mixer of core layer il on extra pass `pass` (in place)
    void mixer3(int il, int pass, float* h, const float* mprev, int N, cudaStream_t s);

private:
    struct Lora { float *a = nullptr, *b = nullptr; int in = 0, out = 0, rank = 0; };
    struct Mix { float *norm1 = nullptr, *a = nullptr, *b = nullptr, *gate = nullptr; };
    std::vector<void*> allocs_;
    std::vector<Mix> mix_;                 // [core layer]
    std::vector<Lora> core_;               // [(pass - 1) * core_len + core layer][2]
    std::vector<Lora> coda_;               // [coda layer][2]
    std::vector<float> cd_;                // cd_omega per coda layer
    float *d_ns_ = nullptr, *d_tmp_ = nullptr, *d_flag_ = nullptr;
    std::vector<float> h_flag_;
    int passes_ = 0, D_ = 0, hc_ = 0, n_layers_ = 0, max_tokens_ = 0, device_ = 0, rank_mix_ = 0;
    int core_start_ = 12, core_end_ = 28, coda_n_ = 12;
    int64_t close_pos_ = INT64_MAX;        // position of the first </think> token of the sequence (INT64_MAX: none yet)
    std::string summary_;
    float* up(const std::vector<float>& v, std::string& err);

    // v3
    struct Entry3 { float *norm_s = nullptr, *norm_a = nullptr, *a = nullptr, *b = nullptr; std::vector<float*> gs, gm; };
    struct Mix3 { float *norm = nullptr, *a = nullptr, *b = nullptr; std::vector<float*> g, dk; };
    bool v3_ = false, s_hat_rms_ = false, delta_rms_ = false;
    int rank_entry_ = 0;
    Entry3 ent3_;
    std::vector<Mix3> mix3_;                // [core layer]; a == nullptr: no mixer on that layer
    float *d_na_ = nullptr;                 // [max_tokens, hc*D]: the normed anchor, then the delta
    bool load_v3(const std::string& path, std::ifstream& f, const void* tensors, uint64_t data0, int passes, int D, int hc, int n_layers, int max_tokens, int device, std::string& err);

    // Loop4-HC
    struct Bridge4 { float *q_proj = nullptr, *k_proj_t = nullptr, *norm1 = nullptr, *norm2 = nullptr, *a = nullptr, *b = nullptr; int rank = 0;
                     std::vector<float*> q_hor, bias, g1, g2; };   // per extra pass: q_pass_emb + q_rem_emb, [p + 1, hc] slot biases, tanh gates
    bool l4_ = false;
    int n_taps_ = 0;
    uint64_t tap_mask_ = 0;
    Bridge4 l4ent_;
    std::vector<Bridge4> l4mix_;            // [core layer]; a == nullptr: no mixer after that layer
    float* d_st_ = nullptr;                 // [max_tokens, hc*D]: the depth attention's s
    float* d_l4f_ = nullptr;                // loop4hc_fast::scratch_floats(hc): the fast path's scales and queries
    bool l4_fast_ = false, l4_fast_pref_ = true;
    bool load_l4(const std::string& path, std::ifstream& f, const void* tensors, uint64_t data0, int passes, int D, int hc, int n_layers, int max_tokens, int device, std::string& err);
    void bridge4(const Bridge4& b, bool entry, int pass, const float* base, const float* const* prev, float* out, int N, cudaStream_t s);
};

}  // namespace strata::q4lite
