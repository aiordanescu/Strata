# RDNA2 (gfx1030) patches for Qwen4-35B-A3B on `strata-q4-lite`

Branch `qwen4-titus-loop` (merged from `qwen4-titus-loop-rdna2`) includes what of
[unixyo/strata-rdna2-gfx1030-recipe](https://github.com/unixyo/strata-rdna2-gfx1030-recipe) applies to Qwen4-35B-A3B on
Strata v0.2.27's `.strata` engine (`strata-q4-lite`). Thanks to **unixyo** for the recipe, the patches and the
measurements, and to **Vop3p** for the kernel ported here (Strata PR #3381).

## What applies, and what does not

unixyo's speed-ups (prompt ~400 -> 1,200-1,300 tok/s, decode +10-15% on one RX 6900 XT) were made for
Qwen3.8-Flash-Next on the GGUF `strata` engine (Strata 0.1.42 and 0.2.21-0.2.24), plus a separate Inkling-2 engine.
`strata-q4-lite` has its own expert, dense, GDN and hyper-connection kernels and compiles only the shared QSA attention,
fused GDN and GDN-chunk sources, so almost none of the series touches the Qwen4 `.strata` path:

| unixyo patch / switch | Where it lives | Qwen4 on `strata-q4-lite` |
|---|---|---|
| IQ3_XXS packs, `STRATA_EXP_MODE`, `STRATA_MMVQ_RDNA2_*`, `STRATA_SKIP_ZERO_PCIE`, `STRATA_LM_I8`, `STRATA_I8_RDNA2_*`, `STRATA_IQ512_*`, `STRATA_POOL_DEP_Q2`, `STRATA_DF2_*`, `STRATA_PF_*`, Stager hardening (v2 0001-0007) | GGUF engine expert / prompt / I/O paths | Not used: q4-lite runs its own S8/S6 kernels and elastic expert tier |
| `STRATA_ROUTE_SMART`, `STRATA_ROUTE_RESIDENT`, `STRATA_HC_REQ4/8` | GGUF engine; change the output | Not used (and would stay off) |
| `STRATA_GDN_RDNA2` (v3 0005) | `src/prefill/kernels.cu` (GGUF prompt GDN) | Not compiled into q4-lite |
| `STRATA_QSA_RDNA2_LDS` (v3 0005) | `qsa_decode_attn.cu` | Only k8v4 KV and 12 query heads per KV head (Flash-Next); Qwen4 has 8 and runs int8 KV |
| `STRATA_QSA_RDNA2_PROMPT`, `STRATA_GDN_RDNA2_WY` (v4 0007) | research kernels | Slower on unixyo's card; not ported |
| rocBLAS table, `STRATA_SELECT_SIMT` (#1167, #1151) | | Already upstream |
| Inkling-2 patches | `strata-inkling` | Other model |
| **`STRATA_PROMPT_ATTN_RDNA2` (Strata PR #3381 by Vop3p, unixyo's backport `patches/engine/0005`)** | `qsa_decode_attn.cu` | **Ported** (below) |

## `STRATA_PROMPT_ATTN_RDNA2=1` (opt-in, gfx103x, int8 KV)

A prompt's attention in one block per (query, KV head) with an online softmax, instead of the decode kernel's split
over chunks and merge pass. Ported from unixyo's backport and generalized from Flash-Next's 12 query heads per KV head
to any multiple of 4 (Qwen4: 8). `strata-q4-lite` tries it after its tensor-core prompt attention and before the
split path. It runs only on HIP, only where `pre75_attn()` holds (gfx103x, or `STRATA_ATTN_PRE75=1`), only with int8
K/V, and only when the variable is `1`; everywhere else, and on CUDA (a stub), nothing changes.

It is **not bit-identical** (the chunks fold into one running maximum), so it stays **off** by default and the served
build does not set it.

**Why it stays off (decision 2026-12-04):** the gain is only +2–3% on prompts and nothing on decode. With it on,
greedy text changes after 20–610 characters. The answers we checked were still right, but nobody has measured whether
the new order of operations is at least as accurate, especially on long prompts. A 3% gain isn't worth an unverified
numerics change, so the default stays off. To try it anyway, set `STRATA_PROMPT_ATTN_RDNA2=1` in the engine's
environment (with `strata serve`, in the service's `Environment=`) and restart; unset it to go back.

Checks on one RX 6900 XT (Balanced pack, PLE Q8_0, int8 KV, 128K context), 2026-12-04:

- Variable unset: greedy output on four fixed prompts is byte-identical to `qwen4-titus-loop` (and to the v0.2.27
  release).
- Variable `1`: the four answers stay correct but part from stock after 20-610 characters (FP32-level differences that
  flip a greedy token).
- CUDA 12.9 compile-only (sm_86/89/120): builds.

| | Prompt ~2K | Prompt ~32K | Decode |
|---|---:|---:|---:|
| Stock | 427 tok/s | 416 tok/s | 60.1 tok/s |
| Stock + `STRATA_PROMPT_ATTN_RDNA2=1` | 439 (+3%) | 424 (+2%) | 60.0 |
| Titus T=3 | 250 | 240 | 34.1 |
| Titus T=3 + `STRATA_PROMPT_ATTN_RDNA2=1` | 250 | 248 (+3%) | 34.3 |

(The 2K and 32K prompts are fresh `bench.py` texts of 1.7K-2.5K and 33K-51K tokens.) Upstream's PR reports -3.5%
prompt time at 32K and 119K on Flash-Next, in line with this. Qwen4-35B-A3B has 10 attention layers out of 40, so
attention is a small part of prompt time here; the rest of the prompt time is in q4-lite's own GEMMs and GDN, which
none of unixyo's patches cover.

## Build

Same as `qwen4-titus-loop`: `tools/qwen4-titus/build_q4lite_gfx1030.sh` (gfx1030) and
`tools/qwen4-titus/check_q4lite_cuda.sh` (CUDA).
