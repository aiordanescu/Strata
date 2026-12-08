// src/q4lite/q4_loop.cu - see q4_loop.hpp.  Self-contained: a safetensors reader (BF16 -> fp32), the weights on the device and five small kernels.
#include "q4_loop.hpp"
#include "loop4hc_bridge.cuh"   // Loop4-HC's depth-attention bridges (shared with our Talus fork)
#include "loop4hc_bridge_fast.cuh"   // their 1..4-row path (Strata only), the same bits

#include "strata/ling32/ling32_json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

namespace strata::q4lite {
namespace {

constexpr int kThinkEnd = 248069;   // </think>
constexpr float kLoraScale = 0.25f;
constexpr int kMaxRank = 128;
constexpr int kTG = 256;

#define LP_CK(x, err) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { (err) = std::string(#x) + ": " + cudaGetErrorString(e_); return false; } } while (0)

// ---- a minimal safetensors header reader: {"name": {"dtype": "BF16", "shape": [..], "data_offsets": [a, b]}, "__metadata__": {...}}
struct TInfo { std::string dtype; std::vector<int64_t> shape; uint64_t a = 0, b = 0; };

struct Js {
    const std::string& s;
    size_t i = 0;
    bool ok = true;
    explicit Js(const std::string& t) : s(t) {}
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i; }
    bool lit(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    std::string str() {
        std::string r;
        ws();
        if (i >= s.size() || s[i] != '"') { ok = false; return r; }
        ++i;
        while (i < s.size() && s[i] != '"') { if (s[i] == '\\' && i + 1 < s.size()) ++i; r += s[i++]; }
        ++i;
        return r;
    }
    double num() { ws(); char* e = nullptr; const double v = std::strtod(s.c_str() + i, &e); if (e == s.c_str() + i) ok = false; i = e - s.c_str(); return v; }
    void skip() {   // any value
        ws();
        if (i >= s.size()) { ok = false; return; }
        if (s[i] == '"') { str(); return; }
        if (s[i] == '{' || s[i] == '[') {
            const char open = s[i], close = open == '{' ? '}' : ']';
            ++i;
            if (lit(close)) return;
            do { if (open == '{') { str(); lit(':'); } skip(); } while (ok && lit(','));
            lit(close);
            return;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    }
};

bool read_header(std::ifstream& f, std::map<std::string, TInfo>& out, std::map<std::string, std::string>& meta, uint64_t& data_start, std::string& err) {
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 8);
    if (!f || n == 0 || n > (64u << 20)) { err = "loop file: bad safetensors header length"; return false; }
    std::string h(n, '\0');
    f.read(&h[0], static_cast<std::streamsize>(n));
    if (!f) { err = "loop file: truncated header"; return false; }
    data_start = 8 + n;
    Js j(h);
    if (!j.lit('{')) { err = "loop file: header is not a JSON object"; return false; }
    if (j.lit('}')) return true;
    do {
        const std::string name = j.str();
        j.lit(':');
        if (name == "__metadata__") {
            j.lit('{');
            if (!j.lit('}')) do { const std::string k = j.str(); j.lit(':'); meta[k] = j.str(); } while (j.ok && j.lit(','));
            j.lit('}');
            continue;
        }
        TInfo t;
        j.lit('{');
        do {
            const std::string k = j.str();
            j.lit(':');
            if (k == "dtype") t.dtype = j.str();
            else if (k == "shape") { j.lit('['); if (!j.lit(']')) do { t.shape.push_back(static_cast<int64_t>(j.num())); } while (j.ok && j.lit(',')); j.lit(']'); }
            else if (k == "data_offsets") { j.lit('['); t.a = static_cast<uint64_t>(j.num()); j.lit(','); t.b = static_cast<uint64_t>(j.num()); j.lit(']'); }
            else j.skip();
        } while (j.ok && j.lit(','));
        j.lit('}');
        out[name] = t;
    } while (j.ok && j.lit(','));
    if (!j.ok) { err = "loop file: header parse error"; return false; }
    return true;
}

// ---- kernels
__device__ __forceinline__ float block_sum(float v, float* sm) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) sm[w] = v;
    __syncthreads();
    float t = lane < (blockDim.x >> 5) ? sm[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_down_sync(0xffffffffu, t, o);
    t = __shfl_sync(0xffffffffu, t, 0);
    __syncthreads();
    return t;
}

// dn[t, k] = (m[t, k] - x[t, k]) * rsqrt(mean_k (m - x)^2 + eps) * w1[k]     grid (N)
__global__ void k_dual_norm(const float* __restrict__ x, const float* __restrict__ m, const float* __restrict__ w1, float* __restrict__ dn, int hd, float eps) {
    __shared__ float sm[8];
    const size_t base = static_cast<size_t>(blockIdx.x) * hd;
    float s = 0.0f;
    for (int k = threadIdx.x; k < hd; k += blockDim.x) { const float d = m[base + k] - x[base + k]; s += d * d; }
    s = block_sum(s, sm);
    const float inv = rsqrtf(s / static_cast<float>(hd) + eps);
    for (int k = threadIdx.x; k < hd; k += blockDim.x) dn[base + k] = (m[base + k] - x[base + k]) * inv * w1[k];
}

// tmp[t, r] = sum_k x[t, k] * A[r, k]     grid (rank, N)
__global__ void k_proj_a(const float* __restrict__ x, const float* __restrict__ a, float* __restrict__ tmp, int in_dim, int rank) {
    __shared__ float sm[8];
    const int r = blockIdx.x, t = blockIdx.y;
    const float* xr = x + static_cast<size_t>(t) * in_dim;
    const float* ar = a + static_cast<size_t>(r) * in_dim;
    float s = 0.0f;
    for (int k = threadIdx.x; k < in_dim; k += blockDim.x) s += xr[k] * ar[k];
    s = block_sum(s, sm);
    if (threadIdx.x == 0) tmp[static_cast<size_t>(t) * rank + r] = s;
}

__global__ void k_silu(float* __restrict__ v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float a = v[i]; v[i] = a / (1.0f + expf(-a)); }
}

// tmp[t, :] *= cd where flag[t] > 0.5     (the coda LoRA after </think>; the LoRA is linear in tmp)
__global__ void k_scale_flag(float* __restrict__ tmp, int rank, int rows, const float* __restrict__ flag, float cd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * rank && flag[i / rank] > 0.5f) tmp[i] *= cd;
}

// y[t, o] += sum_r tmp[t, r] * B[o, r]     grid (ceil(out / 256), N)
__global__ void k_proj_b_add(const float* __restrict__ tmp, const float* __restrict__ b, float* __restrict__ y, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    const float* br = b + static_cast<size_t>(o) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[static_cast<size_t>(t) * out_dim + o] += acc;
}

// h[t, j] += g[j] * sum_r tmp[t, r] * B[j, r]     grid (ceil(hd / 256), N)
__global__ void k_mix_add(const float* __restrict__ tmp, const float* __restrict__ b, const float* __restrict__ g, float* __restrict__ h, int hd, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= hd) return;
    const float* tr = tmp + static_cast<size_t>(t) * rank;
    const float* br = b + static_cast<size_t>(j) * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    h[static_cast<size_t>(t) * hd + j] += g[j] * acc;
}

// ---- v3 (alesha-v3 / Titus) kernels, from Talus's loop_adapter.cu
constexpr int kTok = 8;   // rows per block: every weight row is read once per 8 tokens

// out[t, c, :] = x[t, c, :] * rsqrt(mean(x^2) + eps) * w[c, :]     grid (hc, N)
__global__ void k_gnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int D, int hc, float eps) {
    __shared__ float sm[8];
    const size_t base = (static_cast<size_t>(blockIdx.y) * hc + blockIdx.x) * D;
    const float* wr = w + static_cast<size_t>(blockIdx.x) * D;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float v = x[base + i]; s += v * v; }
    s = block_sum(s, sm);
    const float inv = rsqrtf(s / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) out[base + i] = x[base + i] * inv * wr[i];
}

// tmp[t, r] = sum_k x[t, k] * A[r, k] (+ sum_k x2[t, k] * A[r, in + k] when x2: the entry's [ns | na] input)     grid (rank, ceil(N / kTok))
__global__ void k_proj_a_tile(const float* __restrict__ x, const float* __restrict__ x2, const float* __restrict__ a, int a_ld, float* __restrict__ tmp, int in, int rank, int N) {
    __shared__ float sm[8];
    const int r = blockIdx.x, t0 = blockIdx.y * kTok, nt = min(kTok, N - t0);
    const float* ar = a + static_cast<size_t>(r) * a_ld;
    float acc[kTok];
#pragma unroll
    for (int i = 0; i < kTok; ++i) acc[i] = 0.0f;
    for (int k = threadIdx.x; k < in; k += blockDim.x) {
        const float av = ar[k], av2 = x2 ? ar[in + k] : 0.0f;
#pragma unroll
        for (int i = 0; i < kTok; ++i)
            if (i < nt) {
                const size_t o = static_cast<size_t>(t0 + i) * in + k;
                acc[i] += x[o] * av + (x2 ? x2[o] * av2 : 0.0f);
            }
    }
#pragma unroll
    for (int i = 0; i < kTok; ++i) {
        const float v = block_sum(acc[i], sm);   // uniform control flow: every thread calls it
        if (threadIdx.x == 0 && i < nt) tmp[static_cast<size_t>(t0 + i) * rank + r] = v;
    }
}

// d[t, j] = sum_r tmp[t, r] * B[j, r]     grid (ceil(out / 256), ceil(N / kTok))
__global__ void k_proj_b_tile(const float* __restrict__ tmp, const float* __restrict__ b, float* __restrict__ d, int out, int rank, int N) {
    __shared__ float st[kTok * kMaxRank];
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t0 = blockIdx.y * kTok, nt = min(kTok, N - t0);
    for (int i = threadIdx.x; i < nt * rank; i += blockDim.x) st[i] = tmp[static_cast<size_t>(t0) * rank + i];
    __syncthreads();
    if (j >= out) return;
    const float* br = b + static_cast<size_t>(j) * rank;
    float acc[kTok];
#pragma unroll
    for (int i = 0; i < kTok; ++i) acc[i] = 0.0f;
    for (int r = 0; r < rank; ++r) {
        const float bv = br[r];
#pragma unroll
        for (int i = 0; i < kTok; ++i) acc[i] += st[i * rank + r] * bv;
    }
    for (int i = 0; i < nt; ++i) d[static_cast<size_t>(t0 + i) * out + j] = acc[i];
}

// k_proj_b_tile with B stored transposed, bt [rank, out] (Loop4-HC): thread j reads bt[r * out + j], so a warp's loads are one
// line (B [out, rank] gave every thread its own 512-byte row); the same sums in the same order, so the same bits.
//     grid (ceil(out / kBtThreads), ceil(N / kTok)), block kBtThreads
constexpr int kBtThreads = 64;
__global__ void __launch_bounds__(kBtThreads) k_proj_bt_tile(const float* __restrict__ tmp, const float* __restrict__ bt, float* __restrict__ d, int out, int rank, int N) {
    __shared__ float st[kTok * kMaxRank];
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t0 = blockIdx.y * kTok, nt = min(kTok, N - t0);
    for (int i = threadIdx.x; i < nt * rank; i += blockDim.x) st[i] = tmp[static_cast<size_t>(t0) * rank + i];
    __syncthreads();
    if (j >= out) return;
    float acc[kTok];
#pragma unroll
    for (int i = 0; i < kTok; ++i) acc[i] = 0.0f;
#pragma unroll 8
    for (int r = 0; r < rank; ++r) {
        const float bv = bt[static_cast<size_t>(r) * out + j];
#pragma unroll
        for (int i = 0; i < kTok; ++i) acc[i] += st[i * rank + r] * bv;
    }
    for (int i = 0; i < nt; ++i) d[static_cast<size_t>(t0 + i) * out + j] = acc[i];
}

// one block per (stream, token):  ENTRY: out = b + g1 * (ns * sh - b) + g2 * d * ds;  MIXER: out = b + g1 * b + g2 * d * ds
//   b = the anchor (entry) or h (mixer);  sh = rms(b) [/ rms(ns) when s_hat_rms];  ds = rms(b) / rms(d) when delta_rms, else 1.
// `out` may alias `base` (each thread rewrites only what it read).     grid (hc, N)
template <bool ENTRY>
__global__ void k_stream_combine(const float* base, const float* __restrict__ ns, const float* __restrict__ d, const float* __restrict__ g1, const float* __restrict__ g2,
                                 float* out, int D, int hc, int s_hat_rms, int delta_rms, float eps) {
    __shared__ float sm[8];
    const int c = blockIdx.x;
    const size_t off = (static_cast<size_t>(blockIdx.y) * hc + c) * D;
    float sb = 0.0f, sn = 0.0f, sd = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float bv = base[off + i], dv = d[off + i];
        sb += bv * bv;
        sd += dv * dv;
        if (ENTRY) { const float nv = ns[off + i]; sn += nv * nv; }
    }
    sb = block_sum(sb, sm);
    sd = block_sum(sd, sm);
    if (ENTRY) sn = block_sum(sn, sm);
    const float rb = sqrtf(sb / static_cast<float>(D) + eps);
    const float sh = ENTRY ? (s_hat_rms ? rb / sqrtf(sn / static_cast<float>(D) + eps) : rb) : 0.0f;
    const float ds = delta_rms ? rb / sqrtf(sd / static_cast<float>(D) + eps) : 1.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const size_t idx = off + i;
        const int j = c * D + i;
        const float bv = base[idx];
        if (ENTRY) out[idx] = bv + g1[j] * (ns[idx] * sh - bv) + g2[j] * d[idx] * ds;
        else out[idx] = bv + g1[j] * bv + g2[j] * d[idx] * ds;
    }
}

}  // namespace

float* LoopAdapter::up(const std::vector<float>& v, std::string& err) {
    float* p = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&p), v.size() * sizeof(float)) != cudaSuccess) { err = "loop: cudaMalloc failed"; return nullptr; }
    allocs_.push_back(p);
    if (cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { err = "loop: cudaMemcpy failed"; return nullptr; }
    return p;
}

void LoopAdapter::destroy() {
    for (void* p : allocs_) cudaFree(p);
    allocs_.clear();
    mix_.clear();
    core_.clear();
    coda_.clear();
    cd_.clear();
    d_ns_ = d_tmp_ = d_flag_ = d_na_ = nullptr;
    passes_ = 0;
    v3_ = s_hat_rms_ = delta_rms_ = false;
    ent3_ = Entry3{};
    mix3_.clear();
    l4_ = false;
    n_taps_ = 0;
    tap_mask_ = 0;
    l4ent_ = Bridge4{};
    l4mix_.clear();
    d_st_ = d_l4f_ = nullptr;
    l4_fast_ = false;
}

// ---- Loop4-HC v3.0 (see q4_loop.hpp; the depth attention and the combine are loop4hc_bridge.cuh, shared with Talus)
namespace {
constexpr const char* kLoop4hcVersion = "loop4-hc-v3.0-zero-lora";

std::string sidecar_of(const std::string& path) {
    const size_t dot = path.rfind('.');
    return (dot == std::string::npos ? path : path.substr(0, dot)) + ".json";
}
}  // namespace

int LoopAdapter::l4_tap(int il) const {
    if (!l4_ || !is_core(il)) return -1;
    const int i = il - core_start_;
    if (((tap_mask_ >> i) & 1ull) == 0) return -1;
    return __builtin_popcountll(tap_mask_ & ((1ull << i) - 1ull));
}

bool LoopAdapter::load_l4(const std::string& path, std::ifstream& f, const void* tensors, uint64_t data0, int passes, int D, int hc, int n_layers, int max_tokens, int device,
                          std::string& err) {
    const auto& T = *static_cast<const std::map<std::string, TInfo>*>(tensors);
    if (passes < 2 || passes > loop4hc::kMaxCand) { err = "loop: --loop-passes must be 2 .. 8 for a Loop4-HC adapter (1 = the stock model)"; return false; }
    const std::string side = sidecar_of(path);
    std::ifstream sj(side);
    std::stringstream ss;
    ss << sj.rdbuf();
    using J = ling32::json::JVal;
    int c0 = 0, c1 = 0, er = 0, mr = 0, qd = 0, tp = 0;
    std::vector<int> mixer_layers;
    try {
        const J root = ling32::json::json_parse(ss.str());
        auto num = [&](const char* k, double& out) -> bool {
            const J* v = root.get(k);
            if (!v || v->t != J::Num) { err = "loop: " + side + ": '" + std::string(k) + "' is missing"; return false; }
            out = v->f();
            return true;
        };
        double layers, hidden, hcc, cs, ce, e1, m1, q1, t1, eps, lr, clr, rlr;
        if (!num("num_hidden_layers", layers) || !num("hidden_size", hidden) || !num("hc_count", hcc) || !num("core_start", cs) || !num("core_end", ce) ||
            !num("entry_rank", e1) || !num("mixer_rank", m1) || !num("query_dim", q1) || !num("max_trained_passes", t1) || !num("rms_eps", eps) ||
            !num("lora_rank", lr) || !num("coda_lora_rank", clr) || !num("router_lora_rank", rlr)) return false;
        if (static_cast<int>(layers) != n_layers || static_cast<int>(hidden) != D || static_cast<int>(hcc) != hc) {
            err = "loop: " + side + " is for " + std::to_string(static_cast<int>(layers)) + " layers x " + std::to_string(static_cast<int>(hidden)) + " x " +
                  std::to_string(static_cast<int>(hcc)) + " streams; the model has " + std::to_string(n_layers) + " x " + std::to_string(D) + " x " + std::to_string(hc);
            return false;
        }
        if (lr != 0 || clr != 0 || rlr != 0) { err = "loop: " + side + " has nonzero LoRA ranks; only the zero-LoRA Loop4-HC v3.0 export is implemented"; return false; }
        if (static_cast<int>(q1) != loop4hc::kQ) { err = "loop: Loop4-HC query_dim must be 64"; return false; }
        if (std::fabs(eps - 1e-6) > 1e-12) { err = "loop: Loop4-HC rms_eps must be 1e-6"; return false; }
        c0 = static_cast<int>(cs); c1 = static_cast<int>(ce); er = static_cast<int>(e1); mr = static_cast<int>(m1); qd = static_cast<int>(q1); tp = static_cast<int>(t1);
        if (const J* v = root.get("loop_cd_omega"); v && v->t == J::Num && v->f() != 0.0) { err = "loop: LoopCD is not ported to strata-q4-lite (Talus has it)"; return false; }
        const J* ml = root.get("mixer_layers");
        if (!ml || ml->t != J::Arr || ml->a.empty()) { err = "loop: " + side + ": 'mixer_layers' is missing"; return false; }
        for (const J& e : ml->a) mixer_layers.push_back(static_cast<int>(e.i()));
    } catch (const std::exception& e) { err = "loop: " + side + ": " + e.what(); return false; }
    std::sort(mixer_layers.begin(), mixer_layers.end());
    if (c0 < 1 || c1 <= c0 || c1 > n_layers || c1 - c0 > 64) { err = "loop: core range [" + std::to_string(c0) + ", " + std::to_string(c1) + ") does not fit"; return false; }
    for (int l : mixer_layers) if (l < c0 || l >= c1) { err = "loop: mixer layer " + std::to_string(l) + " is outside the core"; return false; }
    if (er < 1 || er > kMaxRank || mr < 1 || mr > kMaxRank || tp < 2) { err = "loop: Loop4-HC ranks must be 1..128 and max_trained_passes >= 2"; return false; }
    const int64_t HC = hc, N = D, HD = static_cast<int64_t>(hc) * D, Q = qd, E = tp - 1;
    // the format: every tensor by name and shape; a missing, unexpected or wrong-shaped one is named and refused
    std::map<std::string, std::vector<int64_t>> want;
    auto common = [&](const std::string& p, const char* self_bias, const char* g1, const char* g2) {
        want[p + "q_proj"] = {HC, N, Q}; want[p + "k_proj"] = {HC, N, Q};
        want[p + "q_pass_emb"] = {E, HC, Q}; want[p + "q_rem_emb"] = {E, HC, Q};
        want[p + self_bias] = {HC}; want[p + "slot_bias"] = {E, HC};
        for (const char* gn : {g1, g2}) { want[p + gn + "_base"] = {HC, N}; want[p + gn + "_pass"] = {E, HC, N}; want[p + gn + "_rem"] = {E, HC, N}; }
    };
    common("workspace_entry.", "anchor_logit_bias", "g_open", "g_mix");
    want["workspace_entry.norm_s.weight"] = {HC, N}; want["workspace_entry.norm_a.weight"] = {HC, N};
    want["workspace_entry.entry_a"] = {er, 2 * HD}; want["workspace_entry.entry_b"] = {HD, er};
    for (int l : mixer_layers) {
        const std::string p = "cross_pass_mixers." + std::to_string(l) + ".";
        common(p, "self_logit_bias", "g_state", "gamma");
        want[p + "norm.weight"] = {HC, N}; want[p + "mix_a"] = {mr, HD}; want[p + "mix_b"] = {HD, mr};
    }
    auto shp = [](const std::vector<int64_t>& s) { std::string r = "["; for (size_t i = 0; i < s.size(); ++i) r += (i ? ", " : "") + std::to_string(s[i]); return r + "]"; };
    std::string missing, extra, bad;
    int nm = 0, nx = 0, nb = 0;
    for (const auto& kv : want) {
        auto it = T.find(kv.first);
        if (it == T.end()) { if (nm++ < 4) missing += (missing.empty() ? "" : ", ") + kv.first; continue; }
        if (it->second.shape != kv.second && nb++ < 4) bad += (bad.empty() ? "" : ", ") + kv.first + " " + shp(it->second.shape) + " (want " + shp(kv.second) + ")";
    }
    for (const auto& kv : T) if (!want.count(kv.first) && nx++ < 4) extra += (extra.empty() ? "" : ", ") + kv.first;
    if (nm || nx || nb) {
        err = "loop: not a Loop4-HC v3.0 checkpoint for this model:";
        if (nm) err += " " + std::to_string(nm) + " missing (" + missing + (nm > 4 ? ", ..." : "") + ");";
        if (nx) err += " " + std::to_string(nx) + " unexpected (" + extra + (nx > 4 ? ", ..." : "") + ");";
        if (nb) err += " " + std::to_string(nb) + " wrong shape (" + bad + (nb > 4 ? ", ..." : "") + ");";
        return false;
    }
    core_start_ = c0; core_end_ = c1; coda_n_ = 0;
    passes_ = passes; D_ = D; hc_ = hc; n_layers_ = n_layers; max_tokens_ = max_tokens; device_ = device;
    l4_ = true;
    {   // the fast bridge path (loop4hc_bridge_fast.cuh + B transposed); STRATA_Q4_L4_FAST=0: the kernels as before 2026-12-08 (same bits, slower)
        const char* e = std::getenv("STRATA_Q4_L4_FAST");
        l4_fast_ = l4_fast_pref_ && !(e && e[0] == '0') && D % loop4hc::kThreads == 0 && D % (loop4hc::kQParts * loop4hc_fast::kAhead) == 0 && D * loop4hc_fast::kMaxRows <= 8192;
    }
    LP_CK(cudaSetDevice(device), err);
    auto read = [&](const std::string& name, std::vector<float>& out) -> bool {
        const TInfo& t = T.at(name);
        uint64_t n = 1;
        for (int64_t d : t.shape) n *= static_cast<uint64_t>(d);
        const int es = t.dtype == "F32" ? 4 : t.dtype == "BF16" ? 2 : 0;
        if (!es || t.b - t.a != n * es) { err = "loop: tensor " + name + " is not F32 / BF16 of its shape"; return false; }
        f.clear();
        f.seekg(static_cast<std::streamoff>(data0 + t.a));
        out.resize(n);
        if (es == 4) f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * 4));
        else {
            std::vector<uint16_t> raw(n);
            f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n * 2));
            for (uint64_t i = 0; i < n; ++i) { const uint32_t w = static_cast<uint32_t>(raw[i]) << 16; std::memcpy(&out[i], &w, 4); }
        }
        if (!f) { err = "loop: truncated data for " + name; return false; }
        return true;
    };
    auto slot = [&](int i) { return std::max(0, std::min(i, static_cast<int>(E) - 1)); };   // vllm_loop4hc's _clamp_slot
    auto load_bridge = [&](const std::string& p, bool entry, Bridge4& b) -> bool {
        std::vector<float> v, kp, qpe, qre, sb0, sb;
        b.rank = entry ? er : mr;
        if (!read(p + "q_proj", v) || !(b.q_proj = up(v, err))) return false;
        if (!read(p + "k_proj", kp)) return false;
        v.assign(kp.size(), 0.0f);
        for (int64_t c = 0; c < HC; ++c) for (int64_t d = 0; d < N; ++d) for (int64_t q = 0; q < Q; ++q) v[(c * Q + q) * N + d] = kp[(c * N + d) * Q + q];
        if (!(b.k_proj_t = up(v, err))) return false;
        if (!read(p + (entry ? "norm_s.weight" : "norm.weight"), v)) return false;
        for (float& x : v) x += 1.0f;
        if (!(b.norm1 = up(v, err))) return false;
        if (entry) {
            if (!read(p + "norm_a.weight", v)) return false;
            for (float& x : v) x += 1.0f;
            if (!(b.norm2 = up(v, err))) return false;
        }
        if (!read(p + (entry ? "entry_a" : "mix_a"), v) || !(b.a = up(v, err))) return false;
        if (!read(p + (entry ? "entry_b" : "mix_b"), v)) return false;
        if (l4_fast_) {   // B [hd, rank] -> [rank, hd] for k_proj_bt_tile
            std::vector<float> bt(v.size());
            for (int64_t j = 0; j < HD; ++j) for (int r = 0; r < b.rank; ++r) bt[static_cast<size_t>(r) * HD + j] = v[static_cast<size_t>(j) * b.rank + r];
            v.swap(bt);
        }
        if (!(b.b = up(v, err))) return false;
        if (!read(p + "q_pass_emb", qpe) || !read(p + "q_rem_emb", qre) || !read(p + (entry ? "anchor_logit_bias" : "self_logit_bias"), sb0) || !read(p + "slot_bias", sb)) return false;
        const char* gn[2] = {entry ? "g_open" : "g_state", entry ? "g_mix" : "gamma"};
        std::vector<float> gb[2], gp[2], gr[2];
        for (int k = 0; k < 2; ++k)
            if (!read(p + gn[k] + "_base", gb[k]) || !read(p + gn[k] + "_pass", gp[k]) || !read(p + gn[k] + "_rem", gr[k])) return false;
        for (int pass = 1; pass < passes; ++pass) {
            const int pi = slot(pass - 1), ri = slot(passes - 1 - pass);
            std::vector<float> qh(static_cast<size_t>(HC * Q)), bias(static_cast<size_t>((pass + 1) * HC));
            for (int64_t i = 0; i < HC * Q; ++i) qh[i] = qpe[pi * HC * Q + i] + qre[ri * HC * Q + i];
            for (int64_t c = 0; c < HC; ++c) bias[c] = sb0[c];
            for (int j = 1; j <= pass; ++j) for (int64_t c = 0; c < HC; ++c) bias[j * HC + c] = sb[slot(j - 1) * HC + c];
            b.q_hor.push_back(up(qh, err));
            b.bias.push_back(up(bias, err));
            if (!b.q_hor.back() || !b.bias.back()) return false;
            for (int k = 0; k < 2; ++k) {
                std::vector<float> g(static_cast<size_t>(HD));
                for (int64_t j = 0; j < HD; ++j) g[j] = std::tanh(gb[k][j] + gp[k][pi * HD + j] + gr[k][ri * HD + j]);
                float* dg = up(g, err);
                if (!dg) return false;
                (k == 0 ? b.g1 : b.g2).push_back(dg);
            }
        }
        return true;
    };
    if (!load_bridge("workspace_entry.", true, l4ent_)) return false;
    l4mix_.assign(static_cast<size_t>(c1 - c0), Bridge4{});
    tap_mask_ = 0;
    for (int l : mixer_layers) {
        if (!load_bridge("cross_pass_mixers." + std::to_string(l) + ".", false, l4mix_[l - c0])) return false;
        tap_mask_ |= 1ull << (l - c0);
    }
    tap_mask_ |= 1ull << (c1 - c0 - 1);   // the core exit is kept too (the entry's candidates)
    n_taps_ = __builtin_popcountll(tap_mask_);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_ns_), static_cast<size_t>(max_tokens) * HD * sizeof(float)), err);
    allocs_.push_back(d_ns_);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_na_), static_cast<size_t>(max_tokens) * HD * sizeof(float)), err);
    allocs_.push_back(d_na_);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_st_), static_cast<size_t>(max_tokens) * HD * sizeof(float)), err);
    allocs_.push_back(d_st_);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_tmp_), static_cast<size_t>(max_tokens) * kMaxRank * sizeof(float)), err);
    allocs_.push_back(d_tmp_);
    if (l4_fast_) {
        LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_l4f_), loop4hc_fast::scratch_floats(hc) * sizeof(float)), err);
        allocs_.push_back(d_l4f_);
    }
    std::string ml;
    for (int l : mixer_layers) ml += (ml.empty() ? "" : ",") + std::to_string(l);
    char buf[400];
    std::snprintf(buf, sizeof buf, "loop Loop4-HC v3.0 T=%d (trained %d) core=[%d,%d) entry rank %d, mixers after %s (rank %d), query %d, %zu tensors read, 0 unread, sidecar %s%s",
                  passes, tp, c0, c1, er, ml.c_str(), mr, qd, want.size(), side.substr(side.rfind('/') + 1).c_str(), l4_fast_ ? "" : ", bridge kernels as before (STRATA_Q4_L4_FAST=0)");
    summary_ = buf;
    return true;
}

void LoopAdapter::bridge4(const Bridge4& b, bool entry, int pass, const float* base, const float* const* prev, float* out, int N, cudaStream_t s) {
    const int hd = hc_ * D_, pi = pass - 1;
    loop4hc::AttnArgs a;
    a.base = base;
    for (int j = 0; j < pass; ++j) a.prev[j] = prev[j];
    a.K = pass + 1;
    a.q_proj = b.q_proj; a.k_proj_t = b.k_proj_t; a.q_hor = b.q_hor[pi]; a.bias = b.bias[pi]; a.norm_w = b.norm1;
    a.s_out = d_st_; a.ns_out = d_ns_;
    a.n = N; a.D = D_; a.hc = hc_; a.eps = 1e-6f;
    if (l4_fast_ && loop4hc_fast::supports(a)) loop4hc_fast::launch_depth_attn(a, d_l4f_, d_na_, s);   // w in d_na_: the entry's norm_a writes it after
    else loop4hc::launch_depth_attn(a, s);
    if (entry) {
        k_gnorm<<<dim3(hc_, N), kTG, 0, s>>>(base, b.norm2, d_na_, D_, hc_, 1e-6f);
        k_proj_a_tile<<<dim3(b.rank, (N + kTok - 1) / kTok), kTG, 0, s>>>(d_ns_, d_na_, b.a, 2 * hd, d_tmp_, hd, b.rank, N);
    } else {
        k_proj_a_tile<<<dim3(b.rank, (N + kTok - 1) / kTok), kTG, 0, s>>>(d_ns_, nullptr, b.a, hd, d_tmp_, hd, b.rank, N);
    }
    if (l4_fast_) k_proj_bt_tile<<<dim3((hd + kBtThreads - 1) / kBtThreads, (N + kTok - 1) / kTok), kBtThreads, 0, s>>>(d_tmp_, b.b, d_na_, hd, b.rank, N);   // delta into d_na_
    else k_proj_b_tile<<<dim3((hd + 255) / 256, (N + kTok - 1) / kTok), 256, 0, s>>>(d_tmp_, b.b, d_na_, hd, b.rank, N);
    loop4hc::launch_combine(base, d_st_, d_na_, b.g1[pi], b.g2[pi], out, nullptr, N, D_, hc_, 1e-6f, s);
}

void LoopAdapter::entry4(int pass, const float* anchor, const float* const* exits, float* h, int N, cudaStream_t s) {
    bridge4(l4ent_, true, pass, anchor, exits, h, N, s);
}

void LoopAdapter::mixer4(int il, int pass, float* h, const float* const* taps, int N, cudaStream_t s) {
    if (!l4_has_mixer(il)) return;
    bridge4(l4mix_[il - core_start_], false, pass, h, taps, h, N, s);
}

bool LoopAdapter::load(const std::string& path, const std::string& coda, int passes, int D, int hc, int n_layers, int max_tokens, int device, std::string& err) {
    destroy();
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop: cannot open " + path; return false; }
    std::map<std::string, TInfo> T;
    std::map<std::string, std::string> meta;
    uint64_t data0 = 0;
    if (!read_header(f, T, meta, data0, err)) return false;
    {   // Loop4-HC v3.0: its sidecar's "version"
        std::ifstream sj(sidecar_of(path));
        if (sj) {
            std::stringstream ss;
            ss << sj.rdbuf();
            try {
                const ling32::json::JVal root = ling32::json::json_parse(ss.str());
                const ling32::json::JVal* v = root.get("version");
                if (v && v->t == ling32::json::JVal::Str) {
                    if (v->s == kLoop4hcVersion) return load_l4(path, f, &T, data0, passes, D, hc, n_layers, max_tokens, device, err);
                    err = "loop: sidecar version '" + v->s + "' is not a format this engine knows";
                    return false;
                }
            } catch (const std::exception&) {}   // a sidecar this reader cannot parse: load_v3 reads it again and reports
        }
    }
    if ((meta.count("format") && meta["format"] == "alesha-v3") || T.count("workspace_entry.entry_a"))
        return load_v3(path, f, &T, data0, passes, D, hc, n_layers, max_tokens, device, err);
    if (passes < 2 || passes > 3) { err = "loop: --loop must be 2 or 3 (the file holds core_lora.pass_1 and pass_2)"; return false; }
    if (coda != "universal" && coda != "compact") { err = "loop: --loop-coda must be universal or compact"; return false; }
    if (meta.count("format") == 0 || meta["format"] != "strata_dual_coda_loop_v1") { err = "loop: " + path + " is not a strata_dual_coda_loop_v1 file"; return false; }
    int c0 = 0, c1 = 0, d0 = 0, d1 = 0;
    if (std::sscanf(meta["core_layers"].c_str(), "%d..%d", &c0, &c1) != 2 || std::sscanf(meta["coda_layers"].c_str(), "%d..%d", &d0, &d1) != 2 || d0 != c1 + 1) {
        err = "loop: the file's core_layers / coda_layers are missing or not adjacent";
        return false;
    }
    core_start_ = c0; core_end_ = c1 + 1; coda_n_ = d1 - d0 + 1;
    if (core_end_ + coda_n_ != n_layers) { err = "loop: the file's layer ranges do not fit this model's " + std::to_string(n_layers) + " layers"; return false; }
    passes_ = passes; D_ = D; hc_ = hc; n_layers_ = n_layers; max_tokens_ = max_tokens; device_ = device;
    LP_CK(cudaSetDevice(device), err);
    const int hd = hc * D;
    auto get = [&](const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape = nullptr) -> bool {
        auto it = T.find(name);
        if (it == T.end()) { err = "loop: missing tensor " + name; return false; }
        const TInfo& t = it->second;
        uint64_t n = 1;
        for (int64_t d : t.shape) n *= static_cast<uint64_t>(d);
        if (t.dtype != "BF16" || t.b - t.a != n * 2) { err = "loop: tensor " + name + " is not BF16 of the expected size"; return false; }
        std::vector<uint16_t> raw(n);
        f.seekg(static_cast<std::streamoff>(data0 + t.a));
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n * 2));
        if (!f) { err = "loop: truncated data for " + name; return false; }
        out.resize(n);
        for (uint64_t i = 0; i < n; ++i) { const uint32_t w = static_cast<uint32_t>(raw[i]) << 16; std::memcpy(&out[i], &w, 4); }
        if (shape) *shape = t.shape;
        return true;
    };
    const int core_len = core_end_ - core_start_;
    mix_.resize(core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string p = "mixers." + std::to_string(core_start_ + i) + ".";
        std::vector<float> w1, a, b, g;
        std::vector<int64_t> sa;
        if (!get(p + "norm.weight", w1) || !get(p + "mix_a.weight", a, &sa) || !get(p + "mix_b.weight", b) || !get(p + "gate.weight", g)) return false;
        if (static_cast<int>(w1.size()) != hd || sa.size() != 2 || sa[1] != hd || static_cast<int>(g.size()) != hd) { err = "loop: mixer shape mismatch at layer " + std::to_string(core_start_ + i); return false; }
        rank_mix_ = static_cast<int>(sa[0]);
        if (rank_mix_ > kMaxRank) { err = "loop: mixer rank too large"; return false; }
        for (float& v : w1) v += 1.0f;                           // rms_norm_f32(delta, 1 + norm)
        for (float& v : g) v = 1.0f / (1.0f + std::exp(-v));     // g = sigmoid(gate)
        mix_[i].norm1 = up(w1, err); mix_[i].a = up(a, err); mix_[i].b = up(b, err); mix_[i].gate = up(g, err);
        if (!mix_[i].norm1 || !mix_[i].a || !mix_[i].b || !mix_[i].gate) return false;
    }
    auto pair = [&](const std::string& base, Lora& dst) -> bool {
        std::vector<float> a, b;
        std::vector<int64_t> sa, sb;
        if (!get(base + "_a.weight", a, &sa) || !get(base + "_b.weight", b, &sb)) return false;
        if (sa.size() != 2 || sb.size() != 2 || sa[0] != sb[1] || sa[0] > kMaxRank || sa[1] != D || sb[0] != D) { err = "loop: bad LoRA shapes for " + base; return false; }
        for (float& v : b) v *= kLoraScale;
        dst.a = up(a, err); dst.b = up(b, err);
        dst.in = static_cast<int>(sa[1]); dst.out = static_cast<int>(sb[0]); dst.rank = static_cast<int>(sa[0]);
        return dst.a && dst.b;
    };
    const char* kinds[2] = {"attn", "mlp"};
    core_.resize(static_cast<size_t>(passes - 1) * core_len * 2);
    for (int p = 1; p < passes; ++p)
        for (int i = 0; i < core_len; ++i)
            for (int k = 0; k < 2; ++k)
                if (!pair("core_lora.pass_" + std::to_string(p) + "." + std::to_string(core_start_ + i) + "." + kinds[k], core_[(static_cast<size_t>(p - 1) * core_len + i) * 2 + k])) return false;
    coda_.resize(static_cast<size_t>(coda_n_) * 2);
    for (int j = 0; j < coda_n_; ++j)
        for (int k = 0; k < 2; ++k)
            if (!pair("coda_lora." + coda + "." + std::to_string(core_end_ + j) + "." + kinds[k], coda_[static_cast<size_t>(j) * 2 + k])) return false;
    if (!get("meta.cd_omega", cd_)) return false;
    if (static_cast<int>(cd_.size()) < coda_n_) { err = "loop: meta.cd_omega is shorter than the coda"; return false; }
    for (float& v : cd_) v = std::min(1.0f, std::max(0.0f, v));
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_ns_), static_cast<size_t>(max_tokens) * hd * sizeof(float)), err);
    allocs_.push_back(d_ns_);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_tmp_), static_cast<size_t>(max_tokens) * kMaxRank * sizeof(float)), err);
    allocs_.push_back(d_tmp_);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_flag_), static_cast<size_t>(max_tokens) * sizeof(float)), err);
    allocs_.push_back(d_flag_);
    LP_CK(cudaMemset(d_flag_, 0, static_cast<size_t>(max_tokens) * sizeof(float)), err);
    h_flag_.assign(max_tokens, 0.0f);
    char b[200];
    std::snprintf(b, sizeof b, "loop T=%d core=[%d,%d) coda=%d (%s) mixer rank %d, %zu LoRA pairs", passes, core_start_, core_end_, coda_n_, coda.c_str(), rank_mix_, core_.size() / 2 + coda_.size() / 2);
    summary_ = b;
    return true;
}


// ---- the v3 format (alesha-v3 / Titus): see q4_loop.hpp
bool LoopAdapter::load_v3(const std::string& path, std::ifstream& f, const void* tensors, uint64_t data0, int passes, int D, int hc, int n_layers, int max_tokens, int device,
                          std::string& err) {
    const auto& T = *static_cast<const std::map<std::string, TInfo>*>(tensors);
    if (passes < 2 || passes > 8) { err = "loop: --loop-passes must be 2 .. 8 for a v3 adapter"; return false; }
    const int hd = hc * D;
    // the sidecar <stem>.json (loopedqwen-next / alesha v3 exports): loop_config holds the forms; without it alesha's v3 defaults
    int c0 = 12, c1 = 28, t_max = -1, hc_cfg = hc, d_cfg = D;
    bool per_pass = true;
    std::string mode = "gated_workspace", s_hat = "mul_ref_rms", mixer_src = "core_exit";
    double cd_omega = 0.0;
    std::vector<int> mixer_layers;
    std::string side = path;
    {
        const size_t dot = side.rfind('.');
        side = (dot == std::string::npos ? side : side.substr(0, dot)) + ".json";
        std::ifstream sj(side);
        if (sj) {
            std::stringstream ss;
            ss << sj.rdbuf();
            try {
                const ling32::json::JVal root = ling32::json::json_parse(ss.str());
                const ling32::json::JVal* lc = root.get("loop_config");
                auto find = [&](const char* k) -> const ling32::json::JVal* {
                    if (lc) if (const auto* v = lc->get(k)) return v;
                    return root.get(k);
                };
                using J = ling32::json::JVal;
                if (const J* v = root.get("version"); v && v->t == J::Num && v->i() != 3) { err = "loop: " + side + ": version " + std::to_string(v->i()) + ", only 3 is supported"; return false; }
                if (const J* v = find("mode"); v && v->t == J::Str) mode = v->s;
                if (const J* v = find("core_start"); v && v->t == J::Num) c0 = static_cast<int>(v->i());
                if (const J* v = find("core_end"); v && v->t == J::Num) c1 = static_cast<int>(v->i());
                if (const J* v = find("hc_count"); v && v->t == J::Num) hc_cfg = static_cast<int>(v->i());
                if (const J* v = find("hidden_size"); v && v->t == J::Num) d_cfg = static_cast<int>(v->i());
                if (const J* v = find("per_pass_conditioning"); v && v->t == J::Bool) per_pass = v->b;
                if (const J* v = find("s_hat_mode"); v && v->t == J::Str) s_hat = v->s;
                if (const J* v = find("delta_rms_match"); v && v->t == J::Bool) delta_rms_ = v->b;
                if (const J* v = find("mixer_source"); v && v->t == J::Str) mixer_src = v->s;
                if (const J* v = find("loop_cd_omega"); v && v->t == J::Num) cd_omega = v->f();
                if (const J* v = find("mixer_layers"); v && v->t == J::Arr) for (const J& e : v->a) mixer_layers.push_back(static_cast<int>(e.i()));
                const J* tm = root.get("T_max");
                if (!tm) tm = root.get("t_max");
                if (!tm && lc) tm = lc->get("t_max");
                if (tm && tm->t == J::Num) t_max = static_cast<int>(tm->i());
            } catch (const std::exception& e) { err = "loop: " + side + ": " + e.what(); return false; }
        } else side.clear();
    }
    if (mode != "gated_workspace") { err = "loop: v3 mode '" + mode + "' is not supported (gated_workspace only)"; return false; }
    if (s_hat != "rms_match" && s_hat != "mul_ref_rms") { err = "loop: unknown s_hat_mode '" + s_hat + "'"; return false; }
    if (mixer_src != "core_exit") { err = "loop: mixer_source '" + mixer_src + "' is not supported (core_exit only)"; return false; }
    if (cd_omega != 0.0) { err = "loop: LoopCD (loop_cd_omega != 0) is not ported to strata-q4-lite"; return false; }
    if (hc_cfg != hc || d_cfg != D) { err = "loop: the adapter is for hc " + std::to_string(hc_cfg) + " x " + std::to_string(d_cfg) + ", the model has " + std::to_string(hc) + " x " + std::to_string(D); return false; }
    if (c0 < 1 || c1 <= c0 || c1 > n_layers) { err = "loop: core range [" + std::to_string(c0) + ", " + std::to_string(c1) + ") does not fit " + std::to_string(n_layers) + " layers"; return false; }
    s_hat_rms_ = s_hat == "rms_match";
    core_start_ = c0; core_end_ = c1; coda_n_ = 0;
    passes_ = passes; D_ = D; hc_ = hc; n_layers_ = n_layers; max_tokens_ = max_tokens; device_ = device;
    v3_ = true;
    LP_CK(cudaSetDevice(device), err);
    std::set<std::string> seen;
    auto read = [&](const std::string& name, std::vector<float>& out, int64_t want = -1, std::vector<int64_t>* shape = nullptr) -> bool {
        auto it = T.find(name);
        if (it == T.end()) { err = "loop: missing tensor " + name; return false; }
        const TInfo& t = it->second;
        uint64_t n = 1;
        for (int64_t d : t.shape) n *= static_cast<uint64_t>(d);
        const int es = t.dtype == "F32" ? 4 : t.dtype == "BF16" ? 2 : 0;
        if (!es || t.b - t.a != n * es) { err = "loop: tensor " + name + " is not F32 / BF16 of its shape"; return false; }
        if (want >= 0 && static_cast<int64_t>(n) != want) { err = "loop: tensor " + name + " has " + std::to_string(n) + " values, expected " + std::to_string(want); return false; }
        f.clear();
        f.seekg(static_cast<std::streamoff>(data0 + t.a));
        out.resize(n);
        if (es == 4) f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * 4));
        else {
            std::vector<uint16_t> raw(n);
            f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(n * 2));
            for (uint64_t i = 0; i < n; ++i) { const uint32_t w = static_cast<uint32_t>(raw[i]) << 16; std::memcpy(&out[i], &w, 4); }
        }
        if (!f) { err = "loop: truncated data for " + name; return false; }
        if (shape) *shape = t.shape;
        seen.insert(name);
        return true;
    };
    const int max_slot = t_max >= 2 ? t_max - 2 : -1;
    auto slot = [&](int idx, int n) { int cap = n - 1; if (max_slot >= 0) cap = std::min(cap, max_slot); return std::max(0, std::min(idx, cap)); };
    // base + pass[p - 1] + rem[T - 1 - p] for extra pass p (per-pass conditioning), through tanh when asked
    auto fold = [&](const std::vector<float>& base, const std::string& pn, const std::string& rn, int p, bool th, std::vector<float>& out) -> bool {
        out = base;
        if (per_pass && T.count(pn) && T.count(rn)) {
            std::vector<float> vp, vr;
            std::vector<int64_t> sp, sr;
            if (!read(pn, vp, -1, &sp) || !read(rn, vr, -1, &sr)) return false;
            if (sp.size() != 2 || sr.size() != 2 || sp[1] != hd || sr[1] != hd) { err = "loop: bad shapes for " + pn + " / " + rn; return false; }
            const int pi = slot(p - 1, static_cast<int>(sp[0])), ri = slot(passes - 1 - p, static_cast<int>(sr[0]));
            for (int j = 0; j < hd; ++j) out[j] += vp[static_cast<size_t>(pi) * hd + j] + vr[static_cast<size_t>(ri) * hd + j];
        }
        if (th) for (float& v : out) v = std::tanh(v);
        return true;
    };
    // 1. the workspace entry
    {
        std::vector<float> ns, na, a, b, gsb, gmb;
        std::vector<int64_t> sa, sb;
        if (!read("workspace_entry.norm_s.weight", ns, hd) || !read("workspace_entry.norm_a.weight", na, hd) || !read("workspace_entry.entry_a", a, -1, &sa) ||
            !read("workspace_entry.entry_b", b, -1, &sb) || !read("workspace_entry.g_state_base", gsb, hd) || !read("workspace_entry.g_mix_base", gmb, hd)) return false;
        if (sa.size() != 2 || sb.size() != 2 || sa[1] != 2 * hd || sb[0] != hd || sb[1] != sa[0] || sa[0] < 1 || sa[0] > kMaxRank) { err = "loop: workspace_entry shapes do not match hc*D " + std::to_string(hd); return false; }
        rank_entry_ = static_cast<int>(sa[0]);
        if (!(ent3_.norm_s = up(ns, err)) || !(ent3_.norm_a = up(na, err)) || !(ent3_.a = up(a, err)) || !(ent3_.b = up(b, err))) return false;
        for (int p = 1; p < passes; ++p) {
            std::vector<float> gs, gm;
            if (!fold(gsb, "workspace_entry.g_state_pass", "workspace_entry.g_state_rem", p, true, gs) ||
                !fold(gmb, "workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem", p, delta_rms_, gm)) return false;
            ent3_.gs.push_back(up(gs, err));
            ent3_.gm.push_back(up(gm, err));
            if (!ent3_.gs.back() || !ent3_.gm.back()) return false;
        }
    }
    // 2. the cross-pass mixers (core_steps.<i>.mixer.*, i = layer - core_start)
    const int core_len = core_end_ - core_start_;
    mix3_.assign(core_len, Mix3{});
    int n_mix = 0;
    std::vector<int> have_mix;
    for (int i = 0; i < core_len; ++i) {
        const std::string px = "core_steps." + std::to_string(i) + ".mixer.";
        if (!T.count(px + "norm.weight")) continue;
        std::vector<float> nw, a, b, gm, dk;
        std::vector<int64_t> sa, sb;
        if (!read(px + "norm.weight", nw, hd) || !read(px + "mix_a", a, -1, &sa) || !read(px + "mix_b", b, -1, &sb) || !read(px + "gamma", gm, hd) || !read(px + "delta_kappa", dk, hd)) return false;
        if (sa.size() != 2 || sb.size() != 2 || sa[1] != hd || sb[0] != hd || sb[1] != sa[0] || sa[0] < 1 || sa[0] > kMaxRank) { err = "loop: the mixer of core step " + std::to_string(i) + " does not match hc*D"; return false; }
        if (n_mix && sa[0] != rank_mix_) { err = "loop: the mixers' ranks differ"; return false; }
        rank_mix_ = static_cast<int>(sa[0]);
        Mix3& m = mix3_[i];
        if (!(m.norm = up(nw, err)) || !(m.a = up(a, err)) || !(m.b = up(b, err))) return false;
        for (int p = 1; p < passes; ++p) {
            std::vector<float> g, d;
            if (!fold(gm, px + "gamma_pass", px + "gamma_rem", p, delta_rms_, g) || !fold(dk, px + "dkappa_pass", px + "dkappa_rem", p, delta_rms_, d)) return false;
            m.g.push_back(up(g, err));
            m.dk.push_back(up(d, err));
            if (!m.g.back() || !m.dk.back()) return false;
        }
        ++n_mix;
        have_mix.push_back(core_start_ + i);
    }
    if (!mixer_layers.empty()) {
        std::vector<int> want = mixer_layers;
        std::sort(want.begin(), want.end());
        if (want != have_mix) { err = "loop: the sidecar's mixer_layers do not match the checkpoint's core_steps.*.mixer tensors"; return false; }
    }
    // 3. the LoRAs (core per pass, coda): q4-lite has no projection-level LoRA hooks, so every B must be zero (then the LoRA is a no-op)
    int zero_loras = 0;
    auto ends = [](const std::string& n, const char* x) { const size_t k = std::strlen(x); return n.size() > k && n.compare(n.size() - k, k, x) == 0; };
    for (const auto& kv : T) {
        const std::string& n = kv.first;
        if (seen.count(n) || !(ends(n, ".lora_a") || ends(n, ".lora_b") || ends(n, ".pass_delta") || ends(n, ".rem_delta"))) continue;
        std::vector<float> v;
        if (!read(n, v)) return false;
        if (ends(n, ".lora_b")) {
            for (float x : v)
                if (x != 0.0f) { err = "loop: " + n + " is not zero: this adapter has trained LoRAs, which strata-q4-lite cannot run (entry + mixer adapters only)"; return false; }
            ++zero_loras;
        }
    }
    std::vector<std::string> unread;
    for (const auto& kv : T) if (!seen.count(kv.first)) unread.push_back(kv.first);
    if (!unread.empty()) { err = "loop: " + std::to_string(unread.size()) + " adapter tensors not understood, e.g. " + unread[0]; return false; }
    // scratch: ns, na / delta [max_tokens, hc*D], tmp [max_tokens, kMaxRank]
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_ns_), static_cast<size_t>(max_tokens) * hd * sizeof(float)), err);
    allocs_.push_back(d_ns_);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_na_), static_cast<size_t>(max_tokens) * hd * sizeof(float)), err);
    allocs_.push_back(d_na_);
    LP_CK(cudaMalloc(reinterpret_cast<void**>(&d_tmp_), static_cast<size_t>(max_tokens) * kMaxRank * sizeof(float)), err);
    allocs_.push_back(d_tmp_);
    std::string ml;
    for (int l : have_mix) ml += (ml.empty() ? "" : ",") + std::to_string(l);
    char b[400];
    std::snprintf(b, sizeof b, "loop v3 T=%d core=[%d,%d) entry rank %d, mixers at %s (rank %d), t_max=%d s_hat=%s delta_rms=%d, %d all-zero LoRAs skipped, %zu tensors read, 0 unread%s%s",
                  passes, core_start_, core_end_, rank_entry_, ml.empty() ? "none" : ml.c_str(), rank_mix_, t_max, s_hat.c_str(), delta_rms_ ? 1 : 0, zero_loras, seen.size(),
                  side.empty() ? "" : ", sidecar ", side.empty() ? "" : side.substr(side.rfind('/') + 1).c_str());
    summary_ = b;
    return true;
}

void LoopAdapter::entry3(int pass, const float* anchor, const float* mprev, float* h, int N, cudaStream_t s) {
    const int hd = hc_ * D_, pi = pass - 1;
    k_gnorm<<<dim3(hc_, N), kTG, 0, s>>>(mprev, ent3_.norm_s, d_ns_, D_, hc_, 1e-6f);
    k_gnorm<<<dim3(hc_, N), kTG, 0, s>>>(anchor, ent3_.norm_a, d_na_, D_, hc_, 1e-6f);
    k_proj_a_tile<<<dim3(rank_entry_, (N + kTok - 1) / kTok), kTG, 0, s>>>(d_ns_, d_na_, ent3_.a, 2 * hd, d_tmp_, hd, rank_entry_, N);
    k_proj_b_tile<<<dim3((hd + 255) / 256, (N + kTok - 1) / kTok), 256, 0, s>>>(d_tmp_, ent3_.b, d_na_, hd, rank_entry_, N);   // the normed anchor is consumed: d_na_ = delta
    k_stream_combine<true><<<dim3(hc_, N), kTG, 0, s>>>(anchor, d_ns_, d_na_, ent3_.gs[pi], ent3_.gm[pi], h, D_, hc_, s_hat_rms_ ? 1 : 0, delta_rms_ ? 1 : 0, 1e-6f);
}

void LoopAdapter::mixer3(int il, int pass, float* h, const float* mprev, int N, cudaStream_t s) {
    const Mix3& m = mix3_[il - core_start_];
    if (!m.a) return;
    const int hd = hc_ * D_, pi = pass - 1;
    k_gnorm<<<dim3(hc_, N), kTG, 0, s>>>(mprev, m.norm, d_ns_, D_, hc_, 1e-6f);
    k_proj_a_tile<<<dim3(rank_mix_, (N + kTok - 1) / kTok), kTG, 0, s>>>(d_ns_, nullptr, m.a, hd, d_tmp_, hd, rank_mix_, N);
    k_proj_b_tile<<<dim3((hd + 255) / 256, (N + kTok - 1) / kTok), 256, 0, s>>>(d_tmp_, m.b, d_na_, hd, rank_mix_, N);
    k_stream_combine<false><<<dim3(hc_, N), kTG, 0, s>>>(h, nullptr, d_na_, m.dk[pi], m.g[pi], h, D_, hc_, 0, delta_rms_ ? 1 : 0, 1e-6f);
}

void LoopAdapter::set_flags(const int* ids, int N, int pos0, cudaStream_t s) {
    if (v3_) return;
    if (pos0 == 0 || pos0 <= close_pos_) close_pos_ = INT64_MAX;   // a new sequence, or a rewind to / before the first </think>
    for (int t = 0; t < N; ++t) {
        if (close_pos_ == INT64_MAX && ids[t] == kThinkEnd) close_pos_ = static_cast<int64_t>(pos0) + t;
        h_flag_[t] = static_cast<int64_t>(pos0) + t >= close_pos_ ? 1.0f : 0.0f;
    }
    cudaMemcpyAsync(d_flag_, h_flag_.data(), static_cast<size_t>(N) * sizeof(float), cudaMemcpyHostToDevice, s);
    cudaStreamSynchronize(s);   // h_flag_ is reused by the next call
}

void LoopAdapter::mixer(int il, float* h, const float* mprev, int N, cudaStream_t s) {
    const Mix& m = mix_[il - core_start_];
    const int hd = hc_ * D_;
    k_dual_norm<<<N, kTG, 0, s>>>(h, mprev, m.norm1, d_ns_, hd, 1e-6f);
    k_proj_a<<<dim3(rank_mix_, N), kTG, 0, s>>>(d_ns_, m.a, d_tmp_, hd, rank_mix_);
    k_silu<<<(N * rank_mix_ + 255) / 256, 256, 0, s>>>(d_tmp_, N * rank_mix_);
    k_mix_add<<<dim3((hd + 255) / 256, N), 256, 0, s>>>(d_tmp_, m.b, m.gate, h, hd, rank_mix_);
}

void LoopAdapter::lora_add(int kind, int pass, int il, const float* x, float* y, int N, cudaStream_t s) {
    if (v3_) return;   // v3: only all-zero LoRAs are accepted (load_v3)
    const Lora* l = nullptr;
    float cd = 1.0f;
    bool coda = false;
    if (pass >= 1 && is_core(il)) l = &core_[(static_cast<size_t>(pass - 1) * (core_end_ - core_start_) + (il - core_start_)) * 2 + kind];
    else if (pass == 0 && il >= core_end_ && il < core_end_ + coda_n_) { l = &coda_[static_cast<size_t>(il - core_end_) * 2 + kind]; coda = true; cd = cd_[il - core_end_]; }
    if (!l || !l->a) return;
    k_proj_a<<<dim3(l->rank, N), kTG, 0, s>>>(x, l->a, d_tmp_, l->in, l->rank);
    if (coda && cd != 1.0f) k_scale_flag<<<(N * l->rank + 255) / 256, 256, 0, s>>>(d_tmp_, l->rank, N, d_flag_, cd);
    k_proj_b_add<<<dim3((l->out + 255) / 256, N), 256, 0, s>>>(d_tmp_, l->b, y, l->out, l->rank);
}

}  // namespace strata::q4lite
