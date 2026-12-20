# Muse Glimmer 30B: host-RAM FFN tiering and the sliding-window KV ring

`strata-muse` (built with `-DSTRATA_BUILD_MUSE_GLIMMER=ON`, CUDA or HIP) runs the dense 52-layer Muse
Glimmer pack (`muse-glimmer`). The whole model at IQ4_XS is 14.16 GiB, which on a 16 GiB card
leaves barely a gibibyte for K / V. Two things buy that headroom back without changing a single
number in the forward:

- **`--tier-hot N`** keeps attention, embeddings and the FFNs of the first `N` layers in VRAM;
  the FFN tensors (`ffn_gate`, `ffn_up`, `ffn_down`) of layers `N` and past live in pinned host
  memory and stream over PCIe.
- **The sliding-window KV ring**: the pack's `attention.sliding_window_pattern` marks 39 of the 52
  layers as windowed (`swa` = 2048 cells). Those layers keep only their window; the 13 full
  layers stay linear. **Only the windowed layers apply RoPE to Q and K.** Full-attention layers
  use normalized Q and K without rotation (NoPE). For this pack those are layers 3, 7, …, 51
  (zero-based). This applies both when processing the prompt and when decoding the reply.

## Running it

```sh
strata-muse --model MODEL.gguf [--max-context 8192] [--kv fp32|fp16|q8|q4] \
            [--tier-hot N] [--tier-slots N] [--chunk 512] \
            (--serve | --tokens IDS | --ids-file FILE) [--n 64]
strata-muse --export-tokenizer MODEL.gguf DIR
```

| flag | meaning |
|---|---|
| `--max-context N` | KV positions the run allocates (at least 256) |
| `--kv TYPE` | `fp32`, `fp16` (default), `q8` (int8 + a scale per 32), `q4` |
| `--tier-hot N` | FFNs of layers `N` and past stream from pinned host memory; negative keeps all resident |
| `--tier-slots N` | VRAM scratch blobs the tiered copies ring through (default 2, max 4) |
| `--chunk N` | rows of a batched prefill; also the extra KV ring cells (see below) |
| `--serve` | the stdio line protocol serve drives |
| `--export-tokenizer GGUF DIR` | write the pack's tokenizer metadata into `DIR` as serve reads it; a `DIR` that already has `vocab.json` is left untouched |

Environment: `MUSE_IQ4_SPLIT=0` reads IQ4_XS in the GGUF row layout instead of the row-split
repack (parity check); `MUSE_DUMP=1` dumps per-layer activations; `MUSE_RAW` and `MUSE_GBENCH`
are the kernel benches.

The serve protocol (serve/muse_kind.py documents the client side):

    READY <ctx> stop
    PP <done> <total> <ms> <tok/s>      the prompt, chunk by chunk
    T <id> ...                          the tokens of a request
    DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel> 0 0 0

## Streaming the cold FFNs

Each cold layer's three tensors are pinned once at load (`cudaHostAlloc`) and laid out back to
back in a per-layer blob; the copy lands in one of the `--tier-slots` VRAM scratch blobs. At the
head of layer `l`'s FFN the engine waits that layer's blob and issues the copy for the next cold
layer on a second, non-blocking stream, so a layer's 213 MiB transfer runs under the previous
layer's GEMVs. Two events per slot order the copy stream against the compute stream. The bytes
copied are the quantized bytes themselves, so a tiered build is bit-identical to a resident one —
greedy output is the same at every split tested.

The cost is bandwidth, and the ceiling is the platform, not the kernel: a raw pinned host-to-device
copy of the same 213 MiB blob measures **7.4 GB/s** on the dell-u2 box (i9-11900, PCIe 4.0 x16),
i.e. ~28 ms per cold layer per token, of which the overlap can only hide the layer's compute
(~3 ms). The split curve follows from that.

## Measured split (ctx 8192, greedy, 16 tokens, RTX 4080 SUPER)

| `--tier-hot` | decode t/s | VRAM free after load | tiered / token |
|---|---|---|---|
| 52 (all resident) | 6.65 | 1.08 GiB | 0 |
| 48 | 4.94 | 1.48 GiB | 808 MiB |
| 44 | 3.26 | 2.27 GiB | 1.6 GiB |
| 40 | 2.44 | 3.07 GiB | 2.4 GiB |

Every row produced the same 16 tokens. The first serialized implementation (copy, then multiply,
no overlap) measured 3.77 / 2.63 / 2.02 t/s at 48 / 44 / 40; moving to the two-blob pipeline was
worth ~30%.

## Windowed layers: the ring and the batched prefill

A windowed layer keeps `swa + chunk - 1` cells (at most `--max-context`), a position lives at
`p % ring`, and the attention kernel masks every row to `[pos + 1 - swa, pos]` itself. The extra
`chunk - 1` cells are what a batched prefill needs: the whole chunk is appended before the rows
attend, so the earliest row's window plus the chunk's own rows must all still be in the ring.
`--chunk 1` shrinks the ring to exactly the window. When a request rewinds to a common prefix at
position `p`, the earliest row needed is `max(0, p + 1 - swa)`. If that row was evicted, the
engine reprocesses the prompt from the start. Shortening the previous turn does not recover
older cache entries. Straight continuations can still reuse their prefix.

## Context is now VRAM bound, not shared-memory bound

The attention kernel reads a row in tiles of 4096 scores and runs an online (flash) softmax over
them, so the shared-memory footprint is one tile (16 KiB) no matter how long the row is. A row
that fits one tile takes the plain softmax in the same arithmetic order as before; longer rows
rescale the running max and denominator per tile. The online path was validated by rebuilding
with a 128-position tile (64 tiles per row at ctx 8192) and getting the same greedy output.

What limits context now is the full-attention KV: 13 layers of fp16 K / V at 1 KiB per position,
plus the 82 MiB of window cells. Verified allocations and decodes: 65536 at `--tier-hot 48`
(0.77 GiB free), 131072 at 44 (0.75 GiB), 262144 at 36 (0.71 GiB). The pack's nominal million
tokens does not fit this card: the full-layer KV alone is ~13.6 GiB even before weights.

## Reproduce

```sh
strata-muse --model MODEL.gguf --max-context 8192 --tier-hot 48 --tokens 200000 --n 16
```

The load line reports what stayed resident and what was tiered; the decode line reports the
generated-token count and t/s. In serve mode the same `--tier-hot` line applies.

## Exactness

`strata-muse-ref` prefills one token at a time using the **same** model implementation. It can
check batching, but agreement between the two Strata programs does not verify the architecture.
`engine/tests/muse_parity.sh` requires strict reference parity at 1000 and 2048 tokens. At 2049
and 2100 it instead requires identical engine output with chunk 1 and chunk 256: the reference's
per-token GEMV and the engine's batched GEMM can flip a top-two near-tie there even on the same
baseline, so exact reference equality is not a valid boundary assertion.

Use the independent tool regression on the Muse-Glimmer-1.5-30B-Uncensored IQ4_XS pack, with
serve's Python environment and an idle GPU:

```sh
MUSE_MODEL=/path/to/model.gguf MUSE_BIN=build-muse-cuda python3 engine/tests/muse_tools.py
```

The test renders a one-tool prompt, checks the expected `list_directory(path="/tmp")` call
without running it, then exercises cache rewind on both sides of the eviction boundary.
On the original 679-token prompt llama.cpp `af0cdb0a1` (greedy, no penalties) emitted 72 tokens
through EOT. The q8 engine and fp32 reference matched all 72 after restricting RoPE to windowed
layers; rotating all layers diverged after 10 tokens and missed the call.

Muse's template emits `bos_token` itself, so serve supplies `<|begin_of_text|>` in the Jinja
environment. For plain functions, it uses plain names in the template's two example calls (639
tokens in the test). The original qualified examples elicited `Bash.Bash` and `Read.Read` even
in unconstrained llama.cpp. The flat examples elicited `Bash` and `Read` for the same inputs.
Namespace tools and dotted names retain the original examples. Neither the model files nor
caller content are rewritten, and the parser still checks calls against the declared names.

The Muse family also needs the function name on each tool result. During message conversion,
serve matches the result ID to the preceding assistant's call **before** dropping the private
IDs. Otherwise Muse rejects the next request with `tool message has no name and no matching
tool_call_id`. Missing or ambiguous IDs are never guessed.

## Speed status

These numbers are the exactness reference's naive path: one CUDA block per output row, no batched
rows, no graph capture. They are not a claim about the engine's final speed and should not be
compared against llama.cpp figures on this model yet.

## Experimental Linux HIP build for gfx1030

This fork preserves TheArchitectit's cumulative Niko1221/Strata drafts
[#10413](https://github.com/Niko1221/Strata/pull/10413),
[#10414](https://github.com/Niko1221/Strata/pull/10414) and
[#10415](https://github.com/Niko1221/Strata/pull/10415) at
`02f82c68ca2bbb248dfa946369bb04baf8c36abc`. The draft server protocol,
GGUF reader, KV ring, tiering and CUDA kernels are the starting point.

With a working ROCm toolchain, add the following flags to the Linux HIP
configure command in [AMD_HIP.md](AMD_HIP.md). Use an empty build directory.

```sh
cmake -S engine -B build-muse -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1030 \
  -DSTRATA_BUILD_MUSE_GLIMMER=ON -DSTRATA_MUSE_CPU_FFN=ON -DSTRATA_BUILD_TESTS=OFF
cmake --build build-muse --target strata-muse strata-muse-ref -j 8
```

The CPU experiment requires an AVX2/FMA/F16C host and OpenMP. Omit
`-DSTRATA_MUSE_CPU_FFN=ON` to remove that dependency. No Muse target is built by default.

* `MUSE_HOST_EMBED=1` maps the input embedding on the host. On the official 1.5 Q4_K
  pack this saves 756,467,712 device bytes and transfers only the selected rows.
* `MUSE_HIP_Q4=1` uses wave32 signed integer dot products with Q8 activations.
  This changes rounding compared with the generic floating-point projection.
  Groups of four rows share weights during speculative decoding. Larger prompts
  use a separate tiled kernel. Neither path requires WMMA.
* `MUSE_CPU_FFN=1` runs cold Q4_K FFNs on the CPU during ordinary single-token
  decode. Set `OMP_NUM_THREADS` to tune it. Batched prompt and speculative
  verification still stream the cold weights to the GPU.
* `MUSE_INTERLEAVE=1` spreads the cold layers across the model. The copy
  stream can move each FFN while resident layers run. Both prompt and
  decode use the same order. The number of hot layers stays unchanged.
* `MUSE_CPU_FFN_Q8=1` with CPU FFNs quantizes temporary activations once
  per projection group for an AVX2 integer dot product. This can change
  outputs. Leave it unset for the original floating-point CPU path.
* `MUSE_PREFIX_CACHE=1` reports reuse and compares projected image bytes
  before sharing a prefix. Resend images each turn. With Q8,
  the server can keep two host snapshots of the sliding layers for long
  prompts, before wrap and at prompt end. It skips snapshots above 128
  MiB each. A miss beyond safe rewind falls back to a fresh prefill.
* `MUSE_HIP_GRAPH=1` captures the six kernels of each resident HIP Q4
  FFN after one ordinary token. Copies, position-dependent attention,
  CPU work and batched prefill stay outside capture. Unsupported weights,
  debug timing and failed capture use ordinary launches. A replay error
  stops the engine to avoid repeating partially executed work.
* `--dflash FILE --draft-tokens 4` loads the official Meta assistant on HIP.
  Use 1 to 15 proposals and a chunk of at least 16. Reserve space for the
  assistant by reducing `--tier-hot`. Keep the same flags for a paired plain run.
  The assistant processes a whole block even when only a few proposals are used.
  The target checks them in one causal batch and commits the matching prefix.
  It rolls back rejected positions without copying KV. By default, serve mode
  rebuilds each prompt with DFlash and speculates only at zero temperature.
* Set `MUSE_DFLASH_SAMPLE=1` with `--serve --dflash FILE` to verify greedy
  proposals at any temperature. The target draws each token with the usual
  seed, filters and reply penalties. The first mismatch becomes the next
  token. Later proposals consume no draws. This preserves sampling for the
  same logits, though batched arithmetic can change logits. Prefix reuse
  requires valid target and assistant windows. With MUSE_PREFIX_CACHE=1,
  a Q8 snapshot includes both rings and the assistant write positions.
  When neither live nor saved windows suffice, prefill starts over.
  Serve mode reports proposal, acceptance and reuse counts in timings with this
  flag. Compare IDs and wall time at matched settings. Low acceptance can
  make speculation slower. The CLI remains greedy.

DFlash algorithm references include LeoStehlik/skeptikal-strata tag
`skeptikal-techie-v0.2.34-glimmer-1.5-gfx1151` and Francesco Moca's
[Gufo extension](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf).
See [Gufo's MIT notice](../engine/src/museglimmer/LICENSE.gufo).
The HIP code uses Strata's own projections and GGUF reader. No model files
or external worker binaries are included.

### RX 6900 XT results (2026-12-19)

One RX 6900 XT, Ryzen 5900X, Linux 7.3.9-1-cachyos, TheRock gfx103X.
Meta's official Muse Glimmer 1.5 30B Q4_K GGUF and its DFlash assistant
at revision `916bf4e6737f6e99751310a7d4c569f21da516aa`.
Single runs with mapped input embeddings, HIP Q4 integer dots, Q8 KV,
8,192 context, 256-row chunks, 20 prompt tokens and 64 greedy output
tokens per case. Times exclude loading. The absolute speed depends on
the prompt and the desktop's VRAM use.

| Decode path | Code tok/s | Prose tok/s |
| --- | ---: | ---: |
| 52 hot FFNs | 22.72 | 22.70 |
| 41 hot, stream 11 | 9.24 | 9.24 |
| 41 hot, 11 CPU, 12 threads | 10.93 | 10.98 |
| 41 hot, four DFlash proposals | 26.47 | 23.39 |

The last row accepted 47/61 code and 45/72 prose proposals. All four
paths matched CPU llama.cpp `cd2112da8` on both samples. On different
128-token chat samples, DFlash matched the target but went from 22.32 to
22.18 tok/s for code and from 22.34 to 24.98 for prose. Test your own
prompts before choosing speculation. For a greedy regression, run
`python3 engine/tests/muse_hip_greedy.py BIN MODEL DRAFT PROMPT_IDS --boundary`.

The Q8 path also matched eight reference tokens after each of 2,047,
2,048, 2,049 and 2,304 prompt tokens plus a 72-token tool reply. Q4 KV
changed the 11th token of the short code sample. A 131,072-position Q8
cache loaded, but the full-length run stopped early to start serving.
No CUDA or wave64 measurements are claimed.

`MUSE_PROGRESS=1` reports CLI progress every 4,096 prompt tokens.
`MUSE_PREFILL_DUTY=70` pauses between prompt chunks to target 70% active
time during extended prefill, in the CLI and server. The default is 100.
Pacing cannot guarantee a temperature limit. Monitor the GPU. The CLI
rate includes the pauses. With 75% pacing, 32,752 prompt tokens and 16
decode tokens, Q8 KV, 52 hot FFNs and 128-row batches, this machine
measured 135.27 prompt and 13.84 decode tok/s.

## Optional still images on HIP

The Muse 1.5 Q4_K target can read a picture with the matching
`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`. Keep the normal HIP engine build.
Build the separate CPU reader with llama.cpp at
`cd2112da81ab533ee19315bb1dc94c128f368a44`. Its mtmd API changes between
revisions. Set LLAMA to the absolute checkout path.

```sh
cmake -S "$LLAMA" -B "$LLAMA/build" -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA/build" --target mtmd
g++ -O2 -std=c++17 engine/src/museglimmer/muse_vision.cpp \
  -I"$LLAMA/tools/mtmd" -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
  -L"$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" -lmtmd -lllama -o muse-vision
```

Install Pillow in the server environment. Add this section to the Muse
server config, substituting the actual paths. Remove it to turn images off.

```json
{
  "vision": {
    "exe": "/path/to/muse-vision",
    "model": "/path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    "mmproj": "/path/to/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
    "threads": 8, "max_tokens": 512, "gpu": false
  }
}
```

Check for `image` in the model's `architecture.input_modalities`. Use an
OpenAI chat `image_url` part with a base64 data URL. Send up to four still
PNG, JPEG or WebP images per request, each at most 8 MiB, 16 million pixels
and 8192 pixels on either side. URLs, paths, animations and video are
unsupported. Resend pictures in conversation history.

The reader loads model metadata without allocating or mapping LLM weights.
It writes mtmd projection rows in SVE1 format. The server expands each
template patch to image start, one patch per row, then image end. Each
position counts toward context. GENI validates the Muse 1.5 marker IDs and
row counts, then copies projected rows before the same input RMS as text.
By default, image requests bypass KV prefix reuse and clear the prefix on exit. The
reader can still reuse an image's projection by its pixel hash.

Tested on RX 6900 XT with Q8 KV, 32768 positions, 128-row chunks, 47 hot
FFNs, no draft. A red circle and a blue square got the correct answers to
the same question, including after a history change. Two pictures in one
turn retained order. No CUDA, other model revisions or draft tests.

### 128K Q8 with still images on RX 6900 XT

On 2026-12-19 the same 16 GB card and Linux HIP build at `2de24c9fc`
served Muse Glimmer 1.5 30B Q4_K with 131,072 positions. Keep the CPU
vision section above. Set `MUSE_HOST_EMBED=1`, `MUSE_HIP_Q4=1` and
`MUSE_PREFILL_DUTY=70` in the server environment. Leave CPU FFN compute
and speculative decoding off. Use these engine arguments in the config.

```json
{
  "args": [
    "--serve", "--model", "/path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    "--max-context", "131072", "--kv", "q8", "--chunk", "128", "--tier-hot", "45"
  ]
}
```

Moving two more FFNs to host memory left room for the larger cache.
All seven cold FFNs stream over PCIe on every decode step, even for
short replies. For comparison, change only the context and hot count
to 32768 and 47.

| Positions | Hot / streamed FFNs | Min free VRAM (MiB) | Prompt (ms) | Decode (ms) | Decode tok/s | Total (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 47 / 5 | 997 | 636.7 | 1,562.1 | 15.4 | 2.20 |
| 131,072 | 45 / 7 | 805 | 653.8 | 1,909.3 | 12.6 | 2.57 |

One streamed chat request per setting, system “You are a helpful assistant.”
and user “Reply with only the word READY.” Temperature 0, low reasoning
effort, 128 output cap. Both returned READY with 155 uncached input and
24 generated tokens including 14 reasoning tokens. Timings came from
`/v1/status` and total time includes streaming through the final event.
VRAM samples include the desktop. These runs do not isolate the cost of
tiering from the change in cache size.

At 128K, `/v1/models` listed text and image input. The model recognized
a red circle and streamed a valid Seattle weather tool call. No tool ran.
Peak junction during these short checks was 93°C. The token counter
reported 40,141 tokens for 40,000 repetitions of ` hello` in one user
message. At 132,141 counted tokens, `/v1/messages` returned HTTP 400
before prefill and identified the 131,072-position window.

These checks cover allocation, request limits and short inference only.
A separate 256-row CLI run reached 61,440 prompt tokens before it was
stopped. Full-window throughput, retrieval and sustained temperatures
remain untested on this profile.

### Interleaved 128K Q8 profiles on RX 6900 XT

See the [fork measurements and replay steps](bench-results/muse-rdna2-128k/README.md)
for plain streaming, CPU variants, paired prefix checkpoints, sampled
DFlash and HIP graphs. The 38-hot DFlash profile requires the matching
assistant. Its split is different from the 46-hot plain profile. Check
free memory and cooling before using either.
