# Loop4-HC v3.0 on `strata-q4-lite` (Qwen4-35B-A3B, `.strata` packs)

[0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B) (Apache-2.0,
revision `4799cbc439b405d1bed9a0762da4fbe05c8da6c2`) is a looped recurrent-depth adapter for Qwen4-35B-A3B, asked for
in [Niko1221/Strata#8347](https://github.com/Niko1221/Strata/issues/8347) by gmoroz. This branch (`qwen4-titus-loop`)
runs it on the standalone `.strata` engine next to Jason Titus's adapter ([QWEN4_TITUS_LOOP.md](QWEN4_TITUS_LOOP.md))
and Strata's own Loop file. The same port lives in our Talus fork
([aiordanescu/talus-public `strix`](https://github.com/aiordanescu/talus-public/tree/strix), `docs/LOOPED.md`); the two
share their bridge kernels file for file (`engine/src/q4lite/loop4hc_bridge.cuh` here,
`src/kernels/cuda/loop4hc_bridge.cuh` there).

Experimental. Built and run on AMD Strix Halo (gfx1151, 128 GB unified memory) and, since 2026-12-08, on an RX 6900 XT
(gfx1030, 16 GB; [section](#rebased-on-v0229-rx-6900-xt-qwens-new-mtp-head-2026-12-08)). gmoroz built it for CUDA and ran it
on an RTX 5090 Laptop (sm_120, CUDA 13.4): kernel parity 33 of 33, Uniform and Prompt-Split T=3 up to 205K tokens
([report](https://github.com/Niko1221/Strata/issues/8347#issuecomment-7482968331), at `50b4006c2`), then again on the
rebased branch ([report](https://github.com/Niko1221/Strata/issues/8347#issuecomment-7510042321), at `322098453`;
see [CUDA rerun follow-up](#cuda-rerun-follow-up-2026-12-08)).

This branch includes Niko1221/Strata v0.2.35 (`1503ce9f3`). The GPU checks and measurements below predate that merge.
The previous base was `3c18849d1` (v0.2.29 with Control 0.1.78), rebased 2026-12-08; the branch
on `209be8e61` (v0.2.28 + 65, rebased 2026-12-07) is the tag `qwen4-titus-loop-pre-rebase-1208` (`abc6b5428`), the one on
v0.2.27 the tag `qwen4-titus-loop-pre-rebase` (`50b4006c2`). gmoroz's first CUDA numbers and the checks dated 2026-12-06
below were taken on v0.2.27; [After the rebase](#after-the-rebase-2026-12-07) has the re-run on v0.2.28.

## Use it

Files: `loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors` + `loop4hc_v30_qwen4_35b_zero_lora_fp32.json` (the
sidecar is required: the loader knows the format by its `"version": "loop4-hc-v3.0-zero-lora"`). SHA-256 on the card:
FP32 `9f0f2f9bed59464da6517f306fb074369ce13741924af9cb97b3595462e99214`, BF16
`4911eb3d5a60cf3180ec8a47d392547c050e84a1395c139c289a198360e8c151` (either loads; FP32 is what was tested).

```sh
strata-q4-lite --serve --model Qwen4-35B-A3B-Balanced.strata --ple-gguf Qwen4-35B-A3B-PLE-Q8_0.gguf --max-ctx 131072 --kv int8 \
  --loop-adapter loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors --loop-passes 3 [--loop-prompt-split on]
```

- `--loop-passes 3` (2..8; 1 = the stock model). Requests may still send `loop_passes: 1` (the stock single pass).
- **Uniform T=3** (default): prompt and generation both run 3 passes.
- **Prompt-Split** (`T_prompt=1 -> T_gen=3`): `--loop-prompt-split on` makes it the default; a request's own
  `"loop_prompt_split": true | false` (OpenAI / Anthropic body field, next to `loop_passes`) overrides it per request.
  Strata's server passes the field through (`serve/server.py`, `server_parts/http_api.py`; the run config's
  `sampling` block takes it too); an engine without a Loop4-HC adapter answers it with an error, and the server leaves it
  out for such engines.
- Use [this fork's server and a separate profile](QWEN4_TITUS_LOOP.md#4-set-up-the-server-stratas-control-app).
  Set `fork_q4lite` to true and point `exe` at the standalone build. As for Titus's adapter, use the flags in `args`, `qwen4_loop` = the adapter path (the server drops loop
  flags without it), and `STRATA_Q4_LOOP_MTP_FILE=<MTP.strata>` in `env` for the MTP drafter under the loop.
- LoopCD (`loop_cd_omega`) is not ported to this engine (Talus has it); a sidecar with a nonzero omega is refused.
- Outside `--serve`, `--loop-prompt-split on` applies to the `--ids` / `--ids-file` / `--prompts` runs too: the prompt
  at stock depth, the generated tokens at T, with or without `--mtp`. The run prints `loop4hc: prompt split on|off`.
  (Before `dc3f98203` the flag was accepted there and ignored, so the prompt ran Uniform: found by gmoroz, #8347.)
  `tools/loop4hc/check_prompt_split_cli.sh` checks it: greedy CLI runs with the split on and off must give the same
  tokens as `--serve` with `loop_prompt_split=1` and `=0`.
- Prompt chunk on CUDA: upstream sizes it by the card (1024 tokens on 20 GiB and up, 512 on 14 to 20, 256 below; HIP
  1024), and the MTP drafter's plan may lower it. `--chunk N` sets it; a bigger chunk reads long prompts much faster
  when the card has room. The old v0.2.27 base used 256 on every CUDA card, which is why gmoroz ran with `--chunk 1024`.

The engine's start line: `q4lite: loop Loop4-HC v3.0 T=3 (trained 4) core=[12,28) entry rank 128, mixers after
15,19,23,27 (rank 128), query 64, 76 tensors read, 0 unread, sidecar loop4hc_v30_qwen4_35b_zero_lora_fp32.json`, and
INFO carries `loop_format=loop4hc loop_prompt_split=0|1`.

## What runs

Same skeleton as Titus's adapter (core layers 12..27 three times, 4 hyper-connection streams of 2048, own GDN and
attention state per pass, no LoRAs), other bridges. Both are softmax depth attention over the pass history, per token
and per stream:

- **Workspace entry** before extra pass p: candidates `[a, rms_match(s_0, a) .. rms_match(s_{p-1}, a)]` (`a` the
  anchor entering layer 12, `s_k` pass k's core exit).
- **Cross-pass mixers after layers 15, 19, 23, 27**: candidates `[x, rms_match(m_0, x) ..]` (`x` that layer's output
  on pass p, `m_k` its output on pass k; pass k's core exit is layer 27's output after its mixer).
- `q = unit(base) q_proj + q_pass_emb + q_rem_emb`, `k_j = unit(C_j) k_proj` (2048 -> 64 per stream), `alpha =
  softmax(q.k / 8 + slot bias)`, `s = sum alpha_j C_j`, `delta = B (A [norm_s(s) | norm_a(a)])` (entry) or
  `B (A norm(s))` (mixer), `out = base + tanh(g1) * (s - base) + tanh(g2) * delta * rms(base) / rms(delta)`; FP32,
  eps 1e-6, gates / query offsets / slot biases folded per pass at load.

Per token the engine keeps the anchor and, for passes 0..T-2, the outputs of the four kept layers
(`1 + 4 x (T-1)` rows of `hc*D` floats, 9 at T=3) for the widest forward (`--max-tokens`).

**Prompt-Split** follows `vllm_loop4hc` (`LOOP4HC_PROMPT_SPLIT=1`): a prompt forward still runs all three passes (each
pass's KV and GDN state advances) but with the bridges off: an extra pass starts from the anchor and has no mixers, and
the coda reads pass 0's exit, so the prompt's logits (and the first generated token) are the stock model's. Generated
tokens run the full loop. vLLM puts the last prompt token in the prefill, as here; the reference's exl3 and MLX
runners instead run the last prompt token as a decode step with the bridges.

**Prompt cache**: the resident state is tagged with the mode it was built in (Uniform, Prompt-Split, or bypassed
`loop_passes: 1`); a request in another mode reads its whole prompt again, so a prompt cached in one mode is never
reused by another. Within one mode a later turn reuses the earlier turns' state, generated tokens included.

## Build (gfx1151)

`tools/qwen4-titus/build_q4lite_gfx1151.sh` (TheRock ROCm 7.14.1 for gfx1151, `ROCM_SDK` = its root; pins in the
script). On strix it ran in `ubuntu:24.04` with build-essential, cmake and ninja, 24 GiB memory cap. For RX 6000
(gfx1030): `tools/qwen4-titus/build_q4lite_gfx1030.sh` ([QWEN4_TITUS_LOOP.md](QWEN4_TITUS_LOOP.md#build)).

## Checks

On strix (AMD Ryzen AI Max+ 395, Radeon 8060S gfx1151, 128 GB unified memory, Fedora 44), 2026-12-06: the Balanced
pack + PLE Q8_0 (strata-engine/Qwen4-35B-A3B-Strata revision `e41f363`, SHA256SUMS checked), `--max-ctx 131072 --kv
int8`, every expert resident, the MTP drafter on (under the loop: the host verify cycle), Strata's own server
(`terminal/serve/server.py`) from this branch, the FP32 sidecar. Raw results and scripts: aiordanescu/llm_testing
`bench/loop4hc/`.

- **Kernel parity** (`tools/loop4hc/`): `make_parity_case.py` builds a random Loop4-HC sidecar (every gate, embedding
  and bias random) and computes reference outputs with the adapter's own `loop4hc/modules.py` (`fetch_reference.sh` pins
  it); `run_parity.sh` runs them through `LoopAdapter::load` and `entry4` / `mixer4` (entry and the four mixers, K = 2, 3,
  4, at 3 and 80 rows): 30 of 30 within 1e-3 of the bridge's effect, worst 4.8e-6. Built with
  `-DLOOP4HC_BREAK_FOR_TEST` (one wrong slot bias) it fails 30 of 30 (worst 0.40).
- **Loader**: a missing, an unexpected and a wrong-shaped tensor are each refused, by name.
- **Regressions**: stock (no adapter) and Titus's adapter at T=3 give byte-identical greedy output to this branch
  before Loop4-HC (`7bd886558`, built the same way) on four probe prompts.
- **T=1 = stock**: with Loop4-HC loaded, a request's `loop_passes: 1` gives stock's output byte for byte.
- **MTP drafter under the loop**: byte-identical to the drafter off (`STRATA_Q4_LOOP_MTP=0`), Uniform and Prompt-Split.
- **Prompt-Split by request and by flag**: `"loop_prompt_split": true` and `--loop-prompt-split on` give the same
  output; each answer starts as stock's does.
- **Coherence**: code, prose, a short reasoning answer, a 675-token prompt summary, both modes.
- **Prompt cache**: a second turn reads only its new tokens (144 reused, 32 read) in both modes. Across modes: a
  Prompt-Split request after a Uniform one reads its whole prompt again (244 of 244), a Prompt-Split one after it
  reuses the state (265 reused, 22 read), and a Uniform one after that reads everything again (287 of 287). (An exact
  resend reads its prompt again in any mode: the resident state holds the previous answer's tokens too and cannot be
  rewound; the answer is the same.)
- **Long prompts**: ~2.3K and ~37K-token prompts with a fact in the middle: found.
- **GSM8K-20** (one sample, server sampling, thinking on): Uniform 19/20, Prompt-Split 18/20: a sanity check only; the
  card's evaluation (vLLM, 681 problems): stock 80.29 %, Uniform T=3 81.02 %, Prompt-Split T=3 80.86 %.

Speed (tok/s; decode = 512-token greedy answers with the loop forced by `loop_passes: 3`; prompt = a fresh prompt):

| Run | decode code | decode prose | prompt ~2.3K | prompt ~37K |
|---|---:|---:|---:|---:|
| stock | 44.2 | 43.7 | 411 | 396 |
| Titus T=3 | 43.4 | 28.6 | 227 | 218 |
| **Loop4-HC Uniform T=3** | **41.7** | **28.9** | **225** | **217** |
| **Loop4-HC Prompt-Split T=3** | **42.1** | **27.6** | **234** | **225** |

Memory: ~29 GiB used with the adapter (28 stock): the whole Balanced pack resident. Stock decode here runs without
the drafter's speed-up the loop gets (stock's window graphs vs the host cycle; code decode under the loop is helped
by 80+ % draft acceptance), so compare the looped rows with each other. Prompt-Split reads prompts about as fast as
Uniform: the prompt still runs all three passes (only the bridges are skipped).

### After the rebase (2026-12-07)

Same box, pack and adapter; the engine at `dc3f98203` on upstream `main` `209be8e61`, built with
`tools/qwen4-titus/build_q4lite_gfx1151.sh`. Raw results: aiordanescu/llm_testing `bench/loop4hc/results/rebase-20261207/`.

- **Every commit builds** for gfx1151 (the five that touch the engine were built one by one).
- **Kernel parity**: 33 of 33 within 1e-3 (worst 4.8e-6); the deliberately broken build fails, as before.
- **Stock = upstream**: without an adapter, greedy ids on 4 of the `prompts12.ids` prompts (64 tokens) are
  byte-identical between this branch and upstream `main` built the same way.
- **Prompt-Split outside `--serve`**: `check_prompt_split_cli.sh` fails on the old build (the CLI ignored the flag)
  and passes on this one: CLI on = serve `loop_prompt_split=1`, CLI off = serve `=0`, 48 greedy tokens.
- **MTP drafter under the loop** (`--prompts prompts12.ids --gen 128 --mtp`, plain greedy vs drafted): 12 of 12 prompts
  identical for Titus T=3, Loop4-HC Uniform T=3 and Loop4-HC Prompt-Split T=3 (`--loop-prompt-split on`, the CLI
  path the fix changed); plain 24.5 to 26.4 tok/s, drafted 37.2 to 39.6 (x1.50 to x1.53).
- **Upstream's Python checks** (the `py-serve`, `py-tools` and `py-tests` steps of `python tools/check`, Linux,
  Python 3.12, both trees unpacked from `git archive`): this branch fails 1 + 2 + 17 tests, upstream `main` 1 + 2 + 18,
  and every failure here fails on `main` too (git-checkout, packaging and container tests). `tools/test_settings_register.py`
  needed the branch's four engine settings registered (`terminal/data/settings-register.json`); it passes now.

Speed, one stream, the MTP drafter on, through Strata's server (tok/s; decode = 512-token greedy answers with the loop
forced by `loop_passes: 3`; prompt = a fresh prompt of ~4.5K and ~37K tokens with a fact in the middle, found in
every run):

| Run | decode code | decode prose | prompt ~4.5K | prompt ~37K |
|---|---:|---:|---:|---:|
| stock, v0.2.27 base | 43.7 | 43.3 | 409 | 394 |
| **stock, rebased** | **71.3** | **50.0** | **743** | **693** |
| Loop4-HC Uniform T=3, v0.2.27 base | 41.2 | 28.6 | 223 | 216 |
| **Loop4-HC Uniform T=3, rebased** | **41.3** | **27.1** | **402** | **376** |
| Loop4-HC Prompt-Split T=3, v0.2.27 base | 41.7 | 27.3 | 231 | 223 |
| **Loop4-HC Prompt-Split T=3, rebased** | **42.7** | **29.4** | **429** | **401** |

Upstream's newer base reads prompts about 1.8 times as fast here, looped or not. Stock decode gains too because
upstream now runs the MTP drafter in `--serve` on HIP (its verify-window graphs on one stream; before, the drafter was
loaded but stock drafted nothing on this box). Looped decode is unchanged: it runs the host verify cycle, as before.
Memory: ~48 GiB used stock and ~49 GiB with the adapter (27 and 29 before): upstream now locks the 20.3 GiB PLE table in
RAM when the budget allows.

Not checked: the RX 6900 XT (gfx1030) build with this adapter; an end-to-end logit comparison against `vllm_loop4hc`;
T other than 3 on the model; the BF16 sidecar on the model.

### CUDA rerun follow-up (2026-12-08)

gmoroz reran `322098453` on the RTX 5090 Laptop (24 GB; Balanced + PLE Q8_0, `--ple-io direct`, `--max-ctx 220000`,
default fp16 KV, `--ids-file`, 32 tokens): the T=1 prompt gap to upstream is gone, and three questions.

**Prompt-Split prefill costs what Uniform's does (expected).** As in `vllm_loop4hc`, a prompt row still runs all T
passes, so each extra pass's attention KV and GDN state exist for the generated tokens, which run every pass, to read;
only the bridges are skipped. Prefill is therefore about T passes of the core (16 of 40 layers): on this box 8.4 s vs
9.0 s at 3.9K and 589 s vs 597 s at 204.8K (stock 306 s). Prompt-Split changes what the prompt's logits and the
coda see, not the work. A prompt at stock cost needs the "State-Fork" of the reference's `loop4hc/eval_batch.py` (copy
pass 0's caches into the extra passes after the prompt); `vllm_loop4hc` does not do that, the extra passes' state then
differs from a run that computed them, and it is not implemented here. Nothing of the split reaches decode (the flag is
cleared before the first generated token on the `--serve`, plain CLI and drafted CLI paths): plain decode at 3.9K is
24.1 (Uniform) vs 23.9 tok/s (Prompt-Split) over 256 tokens. With the MTP drafter the two modes write different text,
so acceptance and drafted speed differ (42.9 vs 38.4 tok/s here); over 32 tokens that is a handful of rounds.

**Host memory at load (fixed, `4d9a08470`).** Upstream's elastic tier (`--elastic`, the default on a discrete card)
pinned, at load, a host copy of every expert the KV could take from the card: the KV of the whole `--max-ctx`. The
loop's extra passes have their own attention KV (18 slots instead of 10), so at `--max-ctx 220000` with fp16 KV that
is 7.59 GiB of KV instead of 4.22, nearly all of it pinned before the first prompt. Now only the experts that do not
fit the card are pinned at load, and the rest of that home is pinned (in steps of at least 512 MiB) when the KV takes
chunks; the RAM budget and the PLE decision still count all of it. `STRATA_Q4_ELASTIC_PIN_HOME=1` restores pinning it
all at load. Checked on this box with `--elastic on --vram-budget 17` (17 GiB of experts on the card, 1.2 GiB in
pinned RAM, about a 24 GB card), gmoroz's flags otherwise, RSS sampled every 0.5 s:

| Run | RSS before | RSS after |
|---|---:|---:|
| stock, 3.9K prompt | 5.77 GiB | 1.71 GiB |
| Loop4-HC Uniform T=3, 3.9K prompt | 9.02 GiB | 1.71 GiB |
| Loop4-HC Uniform T=3, 19.9K prompt, the KV taking its chunks from the experts | 9.23 GiB | 2.71 GiB peak (2.20 in the first 15 s) |

Greedy ids identical before and after (stock, Uniform, Prompt-Split; with the KV taking chunks from the experts via the
test hook `STRATA_Q4_TEST_KV_FROM_EXPERTS=1`; with `PIN_HOME=1`); MTP plain = drafted on the 19.9K prompt. (Running
these in a container needs `--ulimit nofile=65536`: ROCm's VMM holds a file descriptor per 2 MiB chunk.)

**The drafter under the loop on a card the pack does not fit (fixed, `37d04853e`).** Found while checking the above:
without the packed S8 copies (built only when every expert is on the card) a single-token forward reads each
hyper-connection through a fused file-form kernel that runs at one row only, and the drafter's 3-row verify window
took the unfused path, whose arithmetic differs. With 1.2 GiB of experts in pinned RAM, plain greedy and drafted
differed on 1 of 12 prompts (Uniform) and 2 of 12 (Prompt-Split), on the old build too; with every expert on the card,
or `STRATA_Q4_D_S8F=0`, 12 of 12. The loop's verify window now runs that kernel row by row: 12 of 12 in both modes.
It costs the drafter there (verify 60 -> 66 ms per round, drafted 35.6 -> 32.5 tok/s on those prompts, plain 24.6).
Plain decode, the stock graph windows and packs that fit the card take the same paths as before.

**Decode at 205K, T=3: this branch 12.6 tok/s vs 19.6 for gmoroz's own port on his card (not reproduced here; most
likely card residency).** On this box (unified memory, every expert resident) 204.8K costs looped decode little: stock 40.3, Uniform 22.0, Prompt-Split
20.7 tok/s (32 tokens; at 3.9K: 43.7 / 23.8 / 23.6). On a 24 GB card the KV is carved out of the expert prefix as
the context grows: at 205K with fp16 KV that is ~7.1 GiB at T=3 against ~3.9 GiB at T=1, so about 3 GiB more of the
experts (a sixth of the Balanced pack's 18.2 GiB) are read from pinned RAM over PCIe at T=3, and the core's experts are
read three times per token. That fits a looped run losing much more at 205K than the ~1.8x the extra passes cost
(45.9 -> 12.6 tok/s). Not verified on NVIDIA. What would show it: the `KV grows ... taken from the experts` lines and
the `usage tracking: ... % of the routed experts were on the card` line at exit, from both ports, and a run with
`--kv int8` (half the KV).

gmoroz's answer ruled residency out: this branch keeps more of the routed experts on the card than his port and still
decodes slower. See the next section.

### Decode gap vs gmoroz's port (2026-12-08)

gmoroz's numbers ([comment](https://github.com/Niko1221/Strata/issues/8347#issuecomment-7514704057)), RTX 5090 Laptop,
Uniform T=3, plain decode (no drafter), 32 tokens, `--ple-io direct --max-ctx 220000`:

| Run | Decode 3.9K | Decode 205K | Routed experts on the card (205K) |
|---|---:|---:|---:|
| this branch `178857506`, fp16 KV | 30.4 tok/s | 12.6 tok/s | 95.9 % |
| this branch, `--kv int8` | | 18.3 tok/s | 98.4 % |
| his port ([gmoroz/Strata `27f076970`](https://github.com/gmoroz/Strata/commit/27f0769707117a46f8d2d933d15cdf1e46039df2)), fp16 KV | 39.6 tok/s | 19.6 tok/s | 84.5 % |
| his port, `--kv int8` | | 23.2 tok/s | 93.4 % |

**The two decode paths.** Same skeleton: CUDA graphs off under a loop, the passes driven from the host, each extra
pass's GDN and attention state in upstream's Loop slots (`il + pass * n_layers`), one device copy per kept layer and
pass (9 per token here, 11 there), the bridges on every generated token. They differ in (1) the bridge kernels, (2) the
expert placement (this branch ranks the core layers' experts T times hotter, `--loop-expert-weight`, default T; his
port keeps the file's order), and (3) the elastic tier's pinned home (`4d9a08470` here, `27f076970` there; 12.6 tok/s
was measured both before and after `4d9a08470`).

**Both ports on this box (gfx1151).** His port builds for HIP with two local changes (its `STRATA_USE_HIP` guards off,
a warp-shuffle block sum instead of cub's). 3.9K needle prompt, plain decode, 256 tokens, gmoroz's flags otherwise:

| Build | stock | Titus T=3 | Loop4-HC Uniform T=3 |
|---|---:|---:|---:|
| his port `27f076970` | 44.3 | | 22.9 |
| this branch `178857506` | 44.2 | 25.8 | 24.1 |
| this branch `3bb095118` (below) | 44.2 | 25.7 | **25.6** |

With the elastic tier forced on (`--elastic on --vram-budget 17`, then `12`: 17 or 12 GiB of the 18.2 GiB of experts on
the card) Uniform T=3 is 24.4 / 24.3 here, 24.5 / 24.3 with `--loop-expert-weight 1`, and 23.3 / 23.2 for his port (at
12 GiB: 86 % of the routed experts on the card here, 77 % with weight 1 and in his port). rocprofv3 over 64 decode tokens:
the GPU is busy 38.8 ms per token here and 40.4 ms in his port; every kernel outside the bridges takes the same time
in both, and both leave the same ~5.8 ms of launch gaps. The bridges: 3.70 ms per token here, 5.28 ms in his port.

**Fixed: the bridges at 1..4 rows (`3bb095118`).** `depth_attn_kernel` (the shared `loop4hc_bridge.cuh`) runs one block
per stream and 8-row tile, so a decode row is 4 workgroups, and each thread's query sum is a chain of 512 loads (2048 /
4), then 512 more loads of `k_proj`: 285 us a call here, 2.85 ms of a token (10 calls: the entry on passes 1 and 2, four
mixers on each). Decode and the drafter's verify windows (1..4 rows) now take `loop4hc_bridge_fast.cuh` (Strata only;
the shared header is unchanged), four launches with the same sums: `stats_kernel` (phase 0 as is), `q_kernel` (a
stream's 256 query chains over 4 blocks, the base row in LDS, the `q_proj` loads 16 ahead of the multiply-adds, which
stay in order), `w_kernel` (`k_proj[c] q`, one `d` per thread, 64 loads in flight) and `mix_kernel` (logit sums,
softmax, `s` and `norm(s)` as is). The low-rank B is stored transposed (`k_proj_bt_tile`: a warp's loads are one line;
B `[hd, rank]` gave each thread its own 512-byte row), at every row count. Every value is summed in the old order with
the same expressions, so the output bits are the same: `parity_test.cu` now loads the adapter twice
(`prefer_l4_fast(false)` = the old kernels) and compares every case over all its rows and over its first 1, 2, 3 and 4
rows. The layout follows our libosmos rewrite of the same bridges; gmoroz's port splits its bridge into several
launches too. `STRATA_Q4_L4_FAST=0` runs the old kernels.

| Per decode token (rocprofv3) | before | after |
|---|---:|---:|
| depth attention | 2.85 ms (1 launch) | 0.58 ms (4 launches) |
| low-rank A / B | 0.40 / 0.34 ms | 0.40 / 0.20 ms |
| combine, norm, copies | 0.11 ms | 0.11 ms |
| all bridges | 3.70 ms | 1.29 ms |

Checks (gfx1151): bits 120 of 120 runs identical to the old kernels; parity 33/33 against the reference (worst 4.8e-6,
the broken build still caught); greedy ids old vs new build identical on 4 prompts each for stock, Titus T=3, Uniform
and Prompt-Split (64 tokens), on the 3.9K needle (256 tokens) and on the 204.8K needle (32 tokens, found); MTP under
the loop 12/12 for Titus T=3, Uniform and Prompt-Split (prompts12 x 128; drafted Uniform 39.2 tok/s, 37.1 before);
the CLI Prompt-Split check passes. Plain decode at 204.8K, Uniform T=3: 22.0 -> 23.1 tok/s.

On sm_120 (nvcc 12.9, compile only) `depth_attn_kernel` takes 126 registers and a 320-byte stack frame (its logit sums
in local memory, no spills); the new kernels take 32 to 88 registers and no stack beyond the 64-byte argument copy that
his `attend` has too. Nothing there accounts for a 7.6 ms gap at 3.9K, so on the RTX 5090 Laptop the old bridges likely
cost on the order of 1 ms per token.

**Still unexplained here: the gap on CUDA** (followed up in
[the next section](#experts-off-the-card-what-they-cost-and-which-ones-the-card-keeps-2026-12-09)). On this box his port decodes slower than this branch did before the fix, and
the only kernels that differ are the bridges. What differs on his card and not here: PCIe (here pinned RAM is the same
memory as the card's), the placement weighting acting through it, and the CUDA kernels' own timing. Runs that would
separate them, on his card, Uniform T=3 at 3.9K and 205K: this branch's head as is; with `STRATA_Q4_L4_FAST=0` (the
old bridges, same build: what the bridges cost there); with `--loop-expert-weight 1` (his port's placement); and an
`nsys profile --stats=true` of both ports over 64 decode tokens if possible.

### Experts off the card: what they cost, and which ones the card keeps (2026-12-09)

gmoroz measured both ports again on the RTX 5090 Laptop
([comment](https://github.com/Niko1221/Strata/issues/8347#issuecomment-7542838933); Uniform T=3, plain decode, 256
tokens, this branch `abc6b5428`, his port `27f076970`). His nsys tables put the remaining gap in the expert kernels:
at 205K this branch spent 48.0 ms of a 61.7 ms token in `k_gemv` with 95.7 % of the routed experts on the card, his
port 36.5 of 54.5 ms with 84.5 %; at 3.9K this branch ran 47.2 / 57.5 / 62.9 tok/s over three runs as the share on
the card went 99.0 / 99.6 / 99.7 %, with 8777 to 8798 experts placed on the card depending on the run. His reading:
an expert off the card costs this branch more than his port.

Checked on an RX 6900 XT (16 GB, PCIe 4.0 x16; the Balanced pack leaves 43 % of the experts in pinned RAM, so every
run reads experts across the bus), his port built with the same two-line HIP patch as before. Balanced + PLE Q8_0,
int8 KV, `--max-ctx 131072`, the 3.9K needle prompt, plain decode, 256 tokens, each row a fresh process; "second
run" starts from the usage profile the first one saved. The shares come from a per-round trace added for this
(`STRATA_Q4_TIER_TRACE=1`), which also runs in his tree (the tier code is upstream's in both).

| Loop4-HC Uniform T=3, before the change below | Experts on the card | Prompt rows: routed experts on the card | Generated tokens: on the card | Experts read from RAM per generated token | Decode |
|---|---:|---:|---:|---:|---:|
| this branch, first run | 5,780 | 82.9 % | 90.1 % | 101 MiB | 33.8 tok/s |
| this branch, second run | 5,965 | 99.2 % | 90.9 % | 102 MiB | 34.1 |
| this branch, `--loop-expert-weight 1`, first run | 5,523 | 73.0 % | 86.1 % | 124 MiB | 32.8 |
| this branch, `--loop-expert-weight 1`, second run | 5,965 | 99.2 % | 90.9 % | 102 MiB | 34.0 |
| this branch, `STRATA_Q4_ELASTIC_PIN_HOME=1`, first run | 5,780 | 82.9 % | 90.1 % | 101 MiB | 33.9 |
| gmoroz `27f076970`, first run | 5,504 | 72.9 % | 86.0 % | 125 MiB | 30.1 |
| gmoroz `27f076970`, second run | 5,947 | 99.1 % | 90.8 % | 103 MiB | 31.1 |

What that shows:

- **Both ports read an expert in RAM the same way.** The same kernels read the slab in place from pinned host
  memory, there is no staging copy and no sync per expert in either tree, and the tier code that decides placement is
  upstream's in both. At the same share on the card the two read the same bytes per token; the 3 tok/s between them on
  this card is his old bridge (fixed since in his `4d04ccc45`). Greedy ids are identical between the ports.
- **Pinning the KV's home late (`4d9a08470`) costs decode nothing.** `STRATA_Q4_ELASTIC_PIN_HOME=1` gives the same
  placement and speed at 3.9K (33.9 vs 33.8 tok/s) and on a 59.8K prompt with fp16 KV, where the KV takes 2 GiB of the
  card from the experts and their host copies are pinned on the way (31.7 vs 31.7; his port 28.7 there).
- **The number of experts on the card moves with the usage profile, not with the loop.** The engine saves the
  experts a run used (`~/.strata/q4lite-usage/<pack>.bin`, upstream's) and the next start places by it; slab sizes
  differ, so the count differs (5,780 without a profile, 5,965 with one). `--loop-expert-weight` only orders the
  first run: with a profile the weighted and unweighted starts are the same placement. On the first run the default
  (T) is the faster one (33.8 vs 32.8), so it stays.
- **The exit line's share is the prompt's.** `usage tracking: ... % of the routed experts were on the card` counts
  every row, and a 3.9K prompt has 15 times the rows of 256 generated tokens. With a warm profile the prompt found
  99.2 % of its experts on the card and the generated tokens 90.9 %: the profile and the swaps had fitted the card to
  the prompt. That is the run-to-run spread in gmoroz's 3.9K numbers (the profile drifting back toward the short
  prompt after a 205K run), and why a run reporting 99.2 % can spend more time in `k_gemv` than one reporting 96.3 %.

**The cause, and the fix (`31094bc4c`).** The tier counted picks, one per row and routed expert. A prompt chunk's
rows share their experts (1024 rows x 8 picks over 256 experts) and the grouped kernels read a slab once per group of
rows; a generated token reads a whole slab for every pick. Measured here, an off-card pick of a generated token costs
roughly ten times what one of a prompt row costs (40 to 80 us against 6 us). So prompt rows outvoted generated tokens in the swaps and in the saved
profile, and a chunk aged the scores by 1024 tokens, wiping what generation had used. A profile left by the 3.9K
prompt made a later run of 12 short chat prompts slower than no profile at all (27.3 vs 32.0 tok/s). The loop makes
this worse than stock only in proportion: 576 picks per generated token at T=3 against 320.

The tier now counts slab reads: a pick of a batched call counts `n_exp / (rows x top_k)`, and the scores and the
profile age by the same measure. An expert's value for the card is its recent reads plus the reads its long-term
profile expects over the next 128 tokens (`STRATA_Q4_USAGE_BLEND`), so a round no longer throws out experts the same
text comes back to. A round's 64 swaps are the best of all slab sizes by the bytes they keep off the bus (before:
size class by size class from the smallest, so a full round never reached the large slabs), and the tail of the
card prefix that the KV may still take can be swapped too (at `--max-ctx 220000` under the loop that tail is 7.3
GiB of a 24 GB card). The new profile is `<pack>.reads.bin`; the old `<pack>.bin` is left alone.
`STRATA_Q4_USAGE_READS=0` restores the counts, swaps and profile file as before. The exit report gains the generated
tokens' own line:

```
usage tracking: 11 rounds, 639 swaps, 96.9 % of the routed experts were on the card (first round 96.4 %, now 97.6 %)
usage tracking, decode steps: 224 tokens, 97.2 % of their routed experts were on the card, 29.4 MiB of experts read from RAM per token
```

Before and after in the same build (`STRATA_Q4_USAGE_READS=0` vs default), same card and flags, plain decode,
tok/s, first run (no profile) / second run:

| 3.9K prompt + 256 tokens | Before | After | Generated tokens' experts on the card, second run | Read from RAM per token, second run |
|---|---:|---:|---:|---:|
| Loop4-HC Uniform T=3 | 33.8 / 33.9 | 34.5 / **37.6** | 90.9 -> 97.2 % | 102 -> 29 MiB |
| Titus T=3 | 34.8 / 38.4 | 35.9 / **39.8** | 96.9 -> 99.3 % | 34 -> 8 MiB |
| stock | 59.5 / 64.8 | 60.4 / **69.3** | 95.1 -> 98.8 % | 30 -> 6 MiB |

| Loop4-HC Uniform T=3 | Before | After |
|---|---:|---:|
| 12 chat prompts x 128 tokens, first / second run | 32.0 / 34.9 | 33.6 / 36.0 |
| the 3.9K prompt after a profile from the chat prompts | 31.3 | 32.5 |
| the chat prompts after a profile from the 3.9K prompt | 27.3 | 32.4 |
| 59.8K prompt, fp16 KV, `--max-ctx 65536`: prefill, decode | 212 s, 31.7 | 203 s, 32.7 |

The prompt of a second run is about 3 % slower than before (12.3 -> 12.7 s at 3.9K), because the card is no longer
fitted to the prompt alone; a first run's prompt is 1 to 4 % faster. Greedy ids are identical before and after in
every run (stock, Titus, Loop4-HC; placement never changes the arithmetic). What did not help: more swaps per round
(256 and 1024 per decode round were 5 % and 7 % slower: a swap costs about 0.2 ms here and they chase experts a few
tokens too late), a longer score half-life (128 and 512 tokens: no change).

Re-checked on `31094bc4c`, gfx1030 (Balanced + PLE Q8_0, int8 KV), and compiled for CUDA 12.9 (sm_86, sm_89,
sm_120; no NVIDIA card here to run it):

| Check | Result |
|---|---|
| Loop4-HC kernel parity (`run_parity.sh`, 33 cases) | 33 / 33, worst 4.8e-6; broken build caught |
| CLI Prompt-Split (`check_prompt_split_cli.sh`) | PASS |
| Stock greedy vs upstream `main` built the same way (prompts 1/3/5/8, 64 tokens) | 4 / 4 byte-identical |
| Drafter under the loop, `prompts12.ids` x 128, plain greedy = drafted | 12 / 12: Titus T=3, Loop4-HC Uniform T=3, Prompt-Split T=3 |
| Stock drafter (upstream's verify windows) | 10 / 12, the same two prompts and tokens as upstream `main` |
| Greedy ids old counts vs new, first and second run, 3.9K + 256 tokens | identical: stock, Titus T=3, Loop4-HC Uniform T=3 (also at 59.8K) |

The drafted runs of that check gain too, since a verify window reads a slab per pick like a decode step: Titus T=3
41.1 -> 46.3 tok/s, Loop4-HC Uniform 41.7 -> 46.6 (12 prompts x 128 tokens, K=2, one process; the "before" is the
2026-12-08 build's run of the same check).

Not measured: an NVIDIA card. Reading host memory from a kernel is several times slower there than on this card
(gmoroz's `k_gemv` at 205K is about 0.3 ms per off-card pick; here a pick costs 0.04 to 0.08 ms), so the share of the generated
tokens' experts on the card should matter more on his card than on this one. The decode line above says directly how
many bytes each port reads from RAM per token; with `STRATA_Q4_TIER_TRACE=1` per round.

### Rebased on v0.2.29, RX 6900 XT, Qwen's new MTP head (2026-12-08)

Rebased on `3c18849d1` (v0.2.29 + Control 0.1.78), built with `build_q4lite_gfx1030.sh` and run on one RX 6900 XT
(16 GB; Ryzen 9 5900X, 64 GB RAM): the first Loop4-HC run on a discrete AMD card. Balanced + PLE Q8_0, int8 KV, about
half of the experts in pinned RAM at T=3 (`--loop-expert-weight` default). The drafter file is Qwen's 2026-12-07 MTP
head as strata-engine converted it (`Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata`, pins in
[QWEN4_TITUS_LOOP.md](QWEN4_TITUS_LOOP.md#rebased-on-v0229-and-qwens-new-mtp-head-rx-6900-xt-2026-12-08)).

| Check | Result |
|---|---|
| Kernel parity (`run_parity.sh`, gfx1030) | 33 / 33, worst 4.8e-6; the fast bridges' bits = the old kernels'; broken build caught |
| CLI Prompt-Split (`check_prompt_split_cli.sh`) | PASS |
| Drafter under the loop, new head (`prompts12.ids` x 128) | 12 / 12 identical, Uniform T=3 and Prompt-Split T=3 |
| Stock greedy vs upstream `main` | 4 / 4 byte-identical |

Speed, Uniform T=3, MTP on (K=2), through the server, medians of 3 (method and the stock and Titus rows in
[QWEN4_TITUS_LOOP.md](QWEN4_TITUS_LOOP.md#rebased-on-v0229-and-qwens-new-mtp-head-rx-6900-xt-2026-12-08)):

| Head | Decode code | Accepted / drafted | Decode prose | Accepted / drafted | Prompt ~4.5K |
|---|---:|---|---:|---|---:|
| old (`Qwen4-35B-A3B-MTP.strata`) | 33.2 | 317/375 | 28.0 | 166/359 | 262 |
| new (`...-MTP-ptq-e45bb9529f2e.strata`) | **34.6** | 325/357 | **29.0** | 170/349 | 262 |

At the engine (`prompts12.ids`, 128 tokens) the new head's drafts are accepted 0.757 / 0.803 (first / second), 2.39
tokens per verify window. The pre-rebase build decodes the same (old head, first run: 39.8 code, 28.2 prose; this one
39.8, 28.1).

## Credits

0xBakeer (the adapter, `loop4hc/modules.py`, `vllm_loop4hc`), gmoroz (the request, the CUDA run and the Prompt-Split
bug, #8347), Jason Titus and alesha-pro
(the looped-Qwen line this builds on), Niko1221 (Strata).
