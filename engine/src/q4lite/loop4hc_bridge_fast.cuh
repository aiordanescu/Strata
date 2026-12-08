// loop4hc_bridge_fast.cuh (Strata only) - the decode / verify-window path (1 to 4 rows) of loop4hc_bridge.cuh's depth
// attention, spread over the GPU, with every output bit of depth_attn_kernel.
//
// depth_attn_kernel runs one block per (stream, 8-row tile), so a decode row is 4 workgroups, and in each of them a thread's
// query sum is a chain of 512 loads (D / 4) that barely overlap, followed by 512 more loads of k_proj per thread.  On gfx1151
// that is 285 us a call, 2.85 ms of a Loop4-HC T=3 decode token (10 calls: the entry on passes 1 and 2, four mixers on each).
// gmoroz's port (Niko1221/Strata#8347, gmoroz/Strata 27f076970) spreads its bridge over several launches the same way; the
// layout here follows our libosmos rewrite (#106: stats / qk / mix kernels).  Four launches, the same sums:
//   stats_kernel  grid (hc, n) x 256         phase 0 as is: the candidates' mean squares, the rms-match and unit scales
//   q_kernel      grid (hc, kQ / kQG) x 64   phase 1: a stream's 256 query chains over 4 blocks, the base row in LDS, the
//                                            q_proj loads 16 ahead of the multiply-adds (which stay in d order)
//   w_kernel      grid (hc, D / 256) x 256   phase 2's w = k_proj[c] q: one d per thread (the thread of depth_attn_kernel that
//                                            owned that d), its 64 k_proj loads issued at once
//   mix_kernel    grid (hc, n) x 256         phase 2's logit sums (each thread its own d's, in order, then the same tree),
//                                            softmax and phase 3, as is
// Each value is summed in the order depth_attn_kernel sums it, with the same expressions (so the compiler fuses the same
// multiply-adds).  tools/loop4hc/parity_test.cu compares the bits with depth_attn_kernel's at 1 to 4 rows (and both with the
// reference).  Scratch: stats [n, hc, 2 * kMaxCand] + q [n, hc, kQ] floats (scratch_floats), and w [n, hc * D].
#pragma once

#include "loop4hc_bridge.cuh"

namespace loop4hc_fast {

using loop4hc::AttnArgs;
using loop4hc::kMaxCand;
using loop4hc::kQ;
using loop4hc::kQParts;
using loop4hc::kThreads;

constexpr int kMaxRows = 4;    ///< rows this path takes (a decode step, the drafter's verify windows under a loop)
constexpr int kQG = 16;        ///< query dims per q_kernel block (x kQParts chains = 64 threads)
constexpr int kAhead = 16;     ///< q_proj loads in flight per q chain

inline size_t scratch_floats(int hc) { return (size_t) kMaxRows * (size_t) hc * (2 * kMaxCand + kQ); }
inline bool supports(const AttnArgs& a) {
    return a.n >= 1 && a.n <= kMaxRows && a.D % kThreads == 0 && a.D % (kQParts * kAhead) == 0 && a.D * kMaxRows <= 8192;
}

// phase 0 of depth_attn_kernel for row t = blockIdx.y: wu/ws [n, hc, kMaxCand] = its wunit / wsum (before alpha)
__global__ void __launch_bounds__(kThreads) stats_kernel(AttnArgs a, float* __restrict__ wu, float* __restrict__ ws) {
    __shared__ float red[kMaxCand * kThreads];
    const int c = blockIdx.x, tid = threadIdx.x, t = blockIdx.y;
    const int K = a.K, D = a.D;
    const size_t HD = (size_t) a.hc * (size_t) D;
    const float invD = 1.0f / (float) D;
    auto vec = [&](int j) -> const float* {
        return (j == 0 ? a.base : a.prev[j - 1]) + (size_t) t * HD + (size_t) c * (size_t) D;
    };
    float s[kMaxCand];
#pragma unroll
    for (int j = 0; j < kMaxCand; ++j) s[j] = 0.0f;
    for (int d = tid; d < D; d += kThreads) {
#pragma unroll
        for (int j = 0; j < kMaxCand; ++j)
            if (j < K) { const float v = vec(j)[d]; s[j] += v * v; }
    }
    loop4hc::block_sum<kMaxCand>(s, red);
    if (tid == 0) {
        float* wur = wu + ((size_t) t * a.hc + c) * kMaxCand;
        float* wsr = ws + ((size_t) t * a.hc + c) * kMaxCand;
        const float ms0 = s[0] * invD;
        const float rb = sqrtf(ms0 + a.eps);
        for (int j = 0; j < K; ++j) {
            const float msj = s[j] * invD;
            const float m = j == 0 ? 1.0f : rb / sqrtf(msj + a.eps);   // rms_match(prev, base)
            wur[j] = m * rsqrtf(m * m * msj + a.eps);                   // unit(C_j) = C_j * rsqrt(mean(C_j^2) + eps)
            wsr[j] = m;
        }
    }
}

// phase 1: q [n, hc, kQ] = unit(base) @ q_proj[c] + q_hor[c].  Thread (qi, part) of depth_attn_kernel: the sum over
// d = part, part + 4, .. in that order; the four parts then added in part order.  grid (hc, kQ / kQG), block kQG * kQParts
template <int NT>
__global__ void __launch_bounds__(kQG * kQParts) q_kernel(AttnArgs a, const float* __restrict__ wu, float* __restrict__ qout) {
    __shared__ float sb[NT * 2048];                // the base rows of this stream (D <= 2048 here: supports())
    __shared__ float red[kQParts * NT * kQG];
    const int c = blockIdx.x, tid = threadIdx.x, D = a.D;
    const int ql = tid % kQG, part = tid / kQG, qi = blockIdx.y * kQG + ql;
    const size_t HD = (size_t) a.hc * (size_t) D;
    for (int i = tid; i < NT * D; i += kQG * kQParts) sb[i] = a.base[(size_t) (i / D) * HD + (size_t) c * (size_t) D + (size_t) (i % D)];
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const float* qp = a.q_proj + (size_t) c * (size_t) D * kQ + qi;
    for (int d0 = part; d0 < D; d0 += kQParts * kAhead) {
        float wv[kAhead];
#pragma unroll
        for (int u = 0; u < kAhead; ++u) wv[u] = qp[(size_t) (d0 + u * kQParts) * kQ];
#pragma unroll
        for (int u = 0; u < kAhead; ++u) {
            const int d = d0 + u * kQParts;
            const float w = wv[u];
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] += sb[t * D + d] * w;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) red[(part * NT + t) * kQG + ql] = acc[t];
    __syncthreads();
    if (part == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float s = 0.0f;
            for (int pp = 0; pp < kQParts; ++pp) s += red[(pp * NT + t) * kQG + ql];
            const size_t r = (size_t) t * a.hc + c;
            qout[r * kQ + qi] = s * wu[r * kMaxCand + 0] + a.q_hor[c * kQ + qi];
        }
    }
}

// phase 2, first half: w [n, hc * D] = k_proj[c] q, the sum over q = 0 .. kQ - 1 in order.  grid (hc, D / 256), block 256
template <int NT>
__global__ void __launch_bounds__(kThreads) w_kernel(AttnArgs a, const float* __restrict__ qin, float* __restrict__ wout) {
    __shared__ float qs[NT * kQ];
    const int c = blockIdx.x, tid = threadIdx.x, D = a.D;
    for (int i = tid; i < NT * kQ; i += kThreads) qs[i] = qin[((size_t) (i / kQ) * a.hc + c) * kQ + (i % kQ)];
    __syncthreads();
    const int d = blockIdx.y * kThreads + tid;
    const float* kpt = a.k_proj_t + (size_t) c * kQ * (size_t) D;
    float kv[kQ];
#pragma unroll
    for (int q = 0; q < kQ; ++q) kv[q] = kpt[(size_t) q * D + d];
    float w[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) w[t] = 0.0f;
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
#pragma unroll
        for (int t = 0; t < NT; ++t) w[t] += kv[q] * qs[t * kQ + q];
    }
    const size_t HD = (size_t) a.hc * (size_t) D;
#pragma unroll
    for (int t = 0; t < NT; ++t) wout[(size_t) t * HD + (size_t) c * (size_t) D + d] = w[t];
}

// phase 2, second half, and phase 3 for row t = blockIdx.y: logit_j = (sum over this thread's d of C_j[d] w[d], in d order,
// then the block tree) * wunit_j / sqrt(Q) + bias, softmax, s = sum_j alpha_j C_j, ns = unit(s) * norm_w.  grid (hc, n)
__global__ void __launch_bounds__(kThreads) mix_kernel(AttnArgs a, const float* __restrict__ wu, const float* __restrict__ ws,
                                                       const float* __restrict__ win) {
    __shared__ float red[kMaxCand * kThreads];
    __shared__ float wsum[kMaxCand];
    const int c = blockIdx.x, tid = threadIdx.x, t = blockIdx.y;
    const int K = a.K, D = a.D;
    const size_t HD = (size_t) a.hc * (size_t) D;
    const float invD = 1.0f / (float) D;
    auto vec = [&](int j) -> const float* {
        return (j == 0 ? a.base : a.prev[j - 1]) + (size_t) t * HD + (size_t) c * (size_t) D;
    };
    const float* wr = win + (size_t) t * HD + (size_t) c * (size_t) D;
    float lg[kMaxCand];
#pragma unroll
    for (int j = 0; j < kMaxCand; ++j) lg[j] = 0.0f;
    for (int d = tid; d < D; d += kThreads) {
        const float w = wr[d];
#pragma unroll
        for (int j = 0; j < kMaxCand; ++j)
            if (j < K) lg[j] += vec(j)[d] * w;
    }
    const float inv_sqrt_q = 0.125f;   // 1 / sqrt(64)
    loop4hc::block_sum<kMaxCand>(lg, red);
    if (tid == 0) {
        const float* wur = wu + ((size_t) t * a.hc + c) * kMaxCand;
        const float* wsr = ws + ((size_t) t * a.hc + c) * kMaxCand;
        float l[kMaxCand], mx = -3.0e38f;
        for (int j = 0; j < K; ++j) {
#ifdef LOOP4HC_BREAK_FOR_TEST
            const float b = a.bias[c];   // deliberately wrong (the parity test must catch it): slot 0's bias everywhere
#else
            const float b = a.bias[j * a.hc + c];
#endif
            l[j] = lg[j] * wur[j] * inv_sqrt_q + b;
            mx = fmaxf(mx, l[j]);
        }
        float z = 0.0f;
        for (int j = 0; j < K; ++j) { l[j] = expf(l[j] - mx); z += l[j]; }
        const float iz = 1.0f / z;
        for (int j = 0; j < K; ++j) { float v = wsr[j]; v *= l[j] * iz; wsum[j] = v; }   // alpha_j * rms-match scale
    }
    __syncthreads();
    float* so = a.s_out + (size_t) t * HD + (size_t) c * (size_t) D;
    float ss[1] = {0.0f};
    for (int d = tid; d < D; d += kThreads) {
        float v = 0.0f;
        for (int j = 0; j < K; ++j) v += wsum[j] * vec(j)[d];
        so[d] = v;
        ss[0] += v * v;
    }
    loop4hc::block_sum<1>(ss, red);
    if (a.ns_out != nullptr) {
        const float inv = rsqrtf(ss[0] * invD + a.eps);
        float* no = a.ns_out + (size_t) t * HD + (size_t) c * (size_t) D;
        const float* nw = a.norm_w + (size_t) c * (size_t) D;
        for (int d = tid; d < D; d += kThreads) no[d] = so[d] * inv * nw[d];   // so[d]: this thread's own write
    }
}

template <int NT>
inline void launch_rows(const AttnArgs& a, float* wu, float* ws, float* q, float* w, cudaStream_t s) {
    q_kernel<NT><<<dim3((unsigned) a.hc, (unsigned) (kQ / kQG)), kQG * kQParts, 0, s>>>(a, wu, q);
    w_kernel<NT><<<dim3((unsigned) a.hc, (unsigned) (a.D / kThreads)), kThreads, 0, s>>>(a, q, w);
}

/// The depth attention of a.n <= kMaxRows rows (supports(a)); scratch: scratch_floats(a.hc) floats, w: a.n * hc * D floats.
inline void launch_depth_attn(const AttnArgs& a, float* scratch, float* w, cudaStream_t s) {
    float* wu = scratch;
    float* ws = wu + (size_t) kMaxRows * a.hc * kMaxCand;
    float* q = ws + (size_t) kMaxRows * a.hc * kMaxCand;
    stats_kernel<<<dim3((unsigned) a.hc, (unsigned) a.n), kThreads, 0, s>>>(a, wu, ws);
    switch (a.n) {
        case 1: launch_rows<1>(a, wu, ws, q, w, s); break;
        case 2: launch_rows<2>(a, wu, ws, q, w, s); break;
        case 3: launch_rows<3>(a, wu, ws, q, w, s); break;
        default: launch_rows<4>(a, wu, ws, q, w, s); break;
    }
    mix_kernel<<<dim3((unsigned) a.hc, (unsigned) a.n), kThreads, 0, s>>>(a, wu, ws, w);
}

}  // namespace loop4hc_fast
