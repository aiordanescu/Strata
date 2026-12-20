# Muse Glimmer 1.5 at 131,072 positions on RX 6900 XT

Fork experiment, December 19–20, 2026. This is a short, local streaming
test on one desktop. It uses a nonstandard workload. Context capacity and
Q8 target KV stay fixed throughout. No full-window inference or retrieval
claim.

With interleaved transfers, four verified DFlash proposals and 38 resident
FFNs, the extended code and prose samples decoded at **24.1–35.0 tok/s**.
The original 45-hot streaming profile gave **12.5 tok/s** for each of
those samples. All four full response hashes matched at corresponding
temperatures. Plain interleaved decode at 46 hot gave **19.8 tok/s** and
is a fallback when the assistant is unavailable. Results depend on the
prompt, sampling and available memory. All new switches are opt-in.

## Reproduction

One RX 6900 XT (gfx1030, 16 GiB), Ryzen 9 5900X, 64 GiB RAM, NVMe,
PCIe 16 GT/s x16, 303 W reported cap. CachyOS 7.3.9-1-cachyos,
amdgpu, TheRock gfx103X rocm-sdk-core 7.13.0a20260515. Desktop active.
No concurrent model. No clock, power or fan changes.

Use [the HIP build and CPU vision instructions](../../MUSE_GLIMMER.md#experimental-linux-hip-build-for-gfx1030)
with Release, Ninja, STRATA_GEOMETRY=q4_lite and STRATA_MUSE_CPU_FFN=ON.
Use the CPU reader from 2de24c9fc with llama.cpp cd2112da8, eight threads
and at most 512 positions per image. Use the official Q4_K target,
matching DFlash assistant and INT4 projector from
`meta-models/Muse-Glimmer-1.5-30B-GGUF` at
`916bf4e6737f6e99751310a7d4c569f21da516aa`.
The model hashes in [SHA256SUMS](SHA256SUMS) identify the inputs.

Use a fresh local authenticated Strata server per run with the same
tokenizer, CPU reader and model name `muse-glimmer-1.5-30b`. Engine arguments
follow. Set HOT to the middle field of each profile and OMP_NUM_THREADS
to the last. Keep the two scratch slots. Set MUSE_HOST_EMBED=1,
MUSE_HIP_Q4=1 and MUSE_PREFILL_DUTY=70. Set each optional flag below to
1 only when its letter occurs in the first field.

```sh
--serve --model MODEL.gguf --max-context 131072 --kv q8 --chunk 128 --tier-hot HOT
```

| Letter | Setting |
| --- | --- |
| b | Original 2de24c9fc binary and server |
| c | MUSE_CPU_FFN |
| i | MUSE_INTERLEAVE |
| p | MUSE_PREFIX_CACHE |
| q | MUSE_CPU_FFN_Q8, temporary FFN activations only |
| g | MUSE_HIP_GRAPH |
| d | MUSE_DFLASH_SAMPLE plus --dflash ASSISTANT.gguf --draft-tokens 4 |

Runs 5–7 used 33d3e7f73. Runs 8–15 without b used 09d29f5cb, which
also reports draft counts via the server. Run 16 used 7b5740dfd, adding
paired target and draft checkpoints. No model loading in request
times. No discarded warm-up. The first request starts with empty KV.
Keep the same process for subsequent requests in that run. The
[request records](requests.jsonl) give the exact order, settings and
observations. Use [the client](../../../engine/tests/muse_rdna2/client.py)
from the repository root with STRATA_API_KEY supplied by your environment.
For example, replay the eight requests of run 5 with

```sh
python3 engine/tests/muse_rdna2/client.py code,prose,turn1,turn2,code,prose,turn1,turn2
python3 docs/bench-results/muse-rdna2-128k/summarize.py
```

Append `+` to sampled cases (temperature 0.7, seed 42, top-p 0.9,
frequency/presence penalties 0.15/0.1). Others are greedy. Low reasoning
effort, default cap 40, long cap 160. The shared turn prompts include a
fixed assistant reply and branch at the last user question. This emulates
a coding client. No external client application was timed.
The image probes generate synthetic PNGs. No tool executes.

## Reading the data

* `first_delta` is seconds from HTTP submission to the first nonempty
  reasoning, content or tool delta. `wall` ends after the stream, including
  server overhead and any image encoding. Runs 1–7 predate separate
  reasoning and answer hashes and first-delta classification.
  `digest` covers both text channels and the assembled tool name and arguments.
* Numeric timing fields come from the last streaming event, including
  `predicted_per_second` (decode, reasoning included), `prompt_ms`,
  `prompt_n` (fresh), `cache_n` (reused) and draft counts. Before the p
  flag the server returned zero for reuse even on warm text prompts.
  Original warm prompt counts and derived prompt rates are unreliable.
* [Engine extracts](engine.txt) retain only allocation, graph and draft
  lines from runs with native logging (starting at run 8). Startup HIP
  memory queries differ from live whole-card sysfs readings.
  A separate guard sampled free VRAM, available system RAM (minima in
  MiB) and edge, junction and memory temperatures (temp1–3, peak m°C)
  about every 100 ms during requests. Stop below 256 MiB free VRAM,
  below 8 GiB available RAM or within 4°C of any critical temperature.
  Allow cooling between requests. The client alone does not guard a GPU.
* `ok` checks streaming completion and expected answers for shape, recall,
  READY and tool probes. It does not score code or prose. Compare hashes
  at equal temperature, seed, history and output cap. A hash match does
  not establish equality of logits or general model quality.

## What changed

The original 45-hot model transferred 1,497 MiB per decode step in seven
consecutive layers. Interleaving spreads the transfers across the model.
At 46 hot, the engine streams 1,283 MiB in six layers. We stopped there
to leave room for the desktop. The placement experiment kept the layer
order, weights, target cache and attention math unchanged.

The first two repeats of each 40-token greedy case gave these engine
decode rates. All eight digests matched across the three profiles. The
short cap covers reasoning and can end before any visible answer.

| Hot layers and placement | Code | Prose | Turn 1 | Turn 2 | Minimum free MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 45 contiguous, original | 12.6 | 12.6 | 12.5 | 12.5 | 805 |
| 45 interleaved, prefix enabled | 17.1 | 17.1 | 17.1 | 17.1 | 805 |
| 46 interleaved, prefix enabled | 19.9 | 19.9 | 19.9 | 19.9 | 589 |

Turn 2 reused 346 of 352 positions in both new profiles. On the first
pair its first streamed delta moved from about 0.35 to 0.23 s and wall
time from 3.32 to 2.10 s at 46 hot. The original engine already reused
text. Its zero cache counter cannot establish a cold prompt.

### CPU and graph results

* CPU execution at 45 hot with 8 or 16 threads produced about 13 tok/s.
  At 12 threads the first four samples gave 13.0–13.7. The second code
  digest differed from the GPU baseline twice in two independent runs of
  code, prose, code, prose. The repeat with separate hashes emitted 106
  reasoning characters and 45 answer characters on that request, versus
  198 and zero on the GPU. These are different generations.
* With the AVX2 Q8 activation dot and interleaved placement at 12 threads,
  rates were 13.8–13.9. Four short digests matched. This small comparison
  also changes placement and cannot isolate kernel speed. The host-only
  test found relative L2 error 0.012764 and cosine 0.999919 vs the original
  CPU FFN on synthetic inputs. Neither CPU variant beat GPU streaming
  with interleaving.
* Capturing the resident FFNs at 45 hot gave 17.1 tok/s, the same rounded
  rate as direct launches. Whole-card headroom fell from 805 to 778 MiB.
  Native logs confirm capture on the repeat. No evidence here to enable
  graphs by default.

### Cache checks

The 46-hot model processed 2,341 positions, then branched twice before
the end of that prefix. It restored the checkpoint at 2,048 each time,
processing 293 fresh positions. First delta was 11.425 s cold and 1.816
and 1.817 s after rewind. The third request repeated the first prompt.
All three eight-token output digests were equal. These short reasoning
fragments only test the mechanism.

Red circle, red follow-up, blue square and a streamed Seattle weather
call passed. No tool ran. The follow-up reused 225 of 247 positions
and named red. Its full digest differed from the original run, with 21
generated tokens instead of 22. Changing the image reused only the
139-position prefix before its projected content. The red and blue
answers and tool digests matched the original.

### Longer replies

The following single observations per cell include visible answer text.
Runs 13 and 14 used the same sequence of four longer requests. All four
full output digests matched between them. The first code request came
after a tool request on run 13 and started cold on run 14. Compare
decode separately from wall time. The other three requests followed the
same user prompts. Code reached the output cap. Prose ended naturally.

| Case | Temperature | Output tokens | Original wall s | 46-hot wall s | Original decode tok/s | 46-hot decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 0 | 160 | 13.432 | 8.433 | 12.5 | 19.8 |
| Prose | 0 | 117 | 9.485 | 6.033 | 12.5 | 19.8 |
| Code | 0.7 | 160 | 12.941 | 8.215 | 12.5 | 19.8 |
| Prose | 0.7 | 119 | 9.655 | 6.141 | 12.5 | 19.8 |

Run 14 used the original server through loopback on its normal port
after restart. All eight requests finished. A shell output filter then
returned 1 because it expected a restart marker from this in-place run.
The guard and the server were checked separately.

### Sampled DFlash-2

At 38 hot, the same placement without the assistant gave 8.7 tok/s on
each of four 40-token probes. The assistant used 1,652.6 MiB according
to the engine. Minimum whole-card free VRAM fell from 2,317 to 586 MiB.
It needs a separate split from the fast plain path. At 45 hot, 805 MiB
of measured headroom is less than the assistant allocation alone.

| Case | Temperature | Plain 38 | DFlash 38 | Plain 46 | Accepted / offered in first draft run |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 0 | 8.7 | 20.0 | 19.9 | 25 / 58 |
| Prose | 0 | 8.7 | 22.9 | 19.9 | 27 / 49 |
| Code | 0.7 | 8.7 | 33.6 | 19.8 | 31 / 32 |
| Prose | 0.7 | 8.7 | 21.4 | 19.8 | 26 / 53 |

Rates are decode tok/s. Runs 8–10, one observation per cell except two
sampled DFlash observations per case. The repeats had the same rounded
rates. The response hashes agreed across the three configurations for each case.
At positive temperature, the host draws from the filtered, penalized
target distribution. A proposal survives only if it equals that draw.
A miss becomes the next emitted token, leaving later RNG draws untouched.
This avoids a draft-probability approximation. Numerical differences in
batched target logits can still change a trajectory. The assistant uses
its own fixed FP16 ring. The target always uses Q8.

### Final paired checkpoints and visible answers

The last build saves the target sliding layers, the draft rings and the
draft write bounds together. There are at most two host snapshots, each
capped at 128 MiB. No change to the full-attention cache. The same 2,341
position test took 11.543 s to the first delta cold, then 1.813 and
1.816 s with 2,048 positions restored. It generated the same eight-token
digest as the plain run each time. Both builds with DFlash passed
red, recall, blue and streamed tool checks. Minimum free VRAM on the last
build was 584 MiB. Across all 109 requests the minimum available RAM was
55,291 MiB and peak junction was 98°C.

Runs 15 and 16 each made the four extended requests in order after the
same tool turn. Both returned the same output lengths and digests as the
original server and 46-hot plain model. Rates rounded to one decimal were
equal between runs 15 and 16. The table gives run 16 timings.

| Case | Temperature | Fresh / cached | Accepted / offered | Decode tok/s | First delta s | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 0 | 123 / 36 | 115 / 178 | 26.6 | 0.504 | 6.395 |
| Prose | 0 | 14 / 144 | 85 / 140 | 25.6 | 0.275 | 4.830 |
| Code | 0.7 | 15 / 144 | 126 / 135 | 35.0 | 0.281 | 4.717 |
| Prose | 0.7 | 14 / 144 | 85 / 152 | 24.1 | 0.276 | 5.238 |

The positive-temperature code sample accepted more proposals than prose.
It provides no estimate of acceptance for other seeds, clients or tasks.
Draft verification can cost more than plain decode on low-acceptance
workloads. The earlier 46-hot plain path reached the first delta slightly
sooner on the second shared turn (0.234 versus 0.257 s). The final draft
build finished that request sooner (1.445 versus 2.097 s).

## Checks and limits

Linux HIP Release builds of strata-muse and strata-muse-ref completed on
gfx1030, with compiler warnings including unused parameters, signed
comparisons and ignored HIP return values. The CPU FFN test ran on the
x86-64 host with one and four OpenMP threads. The other host checks
ran on macOS. The three C++ tests also passed with ASan and UBSan.
The sampled verifier test compared RNG state and output for 1,024 seeds,
five penalty windows and five mismatch positions. With a constant draft
and a target probability of 0.25 it observed 12,496 / 50,000. This
isolates the sampler and does not measure model quality.

```sh
g++ -std=c++17 -O3 -mavx2 -mf16c -mfma -fopenmp engine/tests/muse_cpu_ffn.cpp -o /tmp/muse_cpu_test
OMP_NUM_THREADS=1 /tmp/muse_cpu_test
OMP_NUM_THREADS=4 /tmp/muse_cpu_test
for t in tier prefix sampling; do
  c++ -std=c++17 -O1 -fsanitize=address,undefined -Wall -Wextra -Werror -Iengine/include engine/tests/muse_$t.cpp -o /tmp/muse-san-$t
  /tmp/muse-san-$t
done
python -m unittest discover -s terminal/serve -p 'test_muse*.py'
(cd terminal && python -m unittest serve.test_request_accounting serve.test_answer_speed)
```

The Python suites passed 34 and 21 tests with Jinja2, regex and Pillow.
No full repository check, upstream integration, Windows, CUDA, SYCL,
Metal, second GPU, alternate model, long soak, or 131,072-token inference.
Synthetic host tests include ring boundaries through position 131,072.
The active GPU tests here went to 2,341 prompt positions. Historical
runs at other context sizes are outside this comparison.

## Service verification

After the 109 comparison requests, the [11 startup checks](smoke.jsonl)
used a fresh authenticated service on loopback with 7b5740dfd and profile
`idp-38-12`. Run 17 exercised READY, red, recall, blue, tool, code, prose,
turn1, turn2, code+ and prose+ in that order. All passed. The sampled
requests reported 31/32 and 26/53 accepted. Anonymous model discovery
returned 401. Authenticated discovery showed text and image input with
131,072 positions. Minimum free whole-card memory was 584 MiB and peak
junction was 96°C. These checks are separate from the timing summary.
