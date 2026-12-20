# Looped Qwen4-35B-A3B with Titus's adapter on `strata-q4-lite`

> Loop4-HC v3.0 (0xBakeer), another looped adapter for the same model, runs on this engine too: [LOOP4HC.md](LOOP4HC.md).

This fork's `strata-q4-lite` (the engine of the Qwen4-35B-A3B `.strata` packs: Compact / Balanced / Ultra) runs
Jason Titus's looped adapter, [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
(MIT, from [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)), in place of Strata's own Loop
add-on. Stock behaviour without an adapter is unchanged, and Strata's own `strata_dual_coda_loop_v1` file still loads.

This branch includes Niko1221/Strata v0.2.35 (`1503ce9f3`). The GPU checks and measurements below predate that merge.
The previous base was `3c18849d1` (v0.2.29 with Control 0.1.78), rebased 2026-12-08
([checks and numbers](#rebased-on-v0229-and-qwens-new-mtp-head-rx-6900-xt-2026-12-08)). Earlier bases are tags: `qwen4-titus-loop-pre-rebase-1208`
(`abc6b5428`, on `209be8e61`, v0.2.28 + 65) and `qwen4-titus-loop-pre-rebase` (on v0.2.27 `117c554a8`, where the checks and
numbers below dated before 2026-12-07 were taken). The adapter math is ported from our Talus fork
([aiordanescu/talus-public](https://github.com/aiordanescu/talus-public), branch `strix`, `src/kernels/cuda/loop_adapter.cu`,
`docs/LOOPED.md`), where the same adapter was validated on Strix Halo.

## NVIDIA quickstart (Linux)

**Status:** the engine has run on one NVIDIA card: an RTX 5080 (sm_120) on Windows 11, built with MSVC 19.51 and
CUDA 13.4 by [cobra91](https://github.com/Niko1221/Strata/issues/8066#issuecomment-7444568874) (2026-12-05). Titus's
adapter loaded complete and the MTP drafter under the loop was exact there (see [Platforms](#platforms)). We have no
NVIDIA card: the steps below are how it runs on our RX 6900 XT with only the build step changed, and the Linux build
and the control-app steps (4 and 5) have not been run on NVIDIA by anyone yet. Please report problems as an issue on
this fork.

### 1. What you need

- An NVIDIA RTX card and a driver that supports CUDA 12.9 (driver 575 or newer).
- The CUDA 12.9 toolkit (`nvcc`), `cmake`, `ninja`, `git`, and `pip install -U huggingface_hub` for `hf`.
- About 50 GB of free SSD space and 32 GB of RAM or more.
- VRAM decides the pack: Compact fits 12 GB, Balanced 24 GB, Ultra 32 GB. A smaller card still runs, with the rest of
  the experts read from RAM, just slower.

**If your system gcc is newer than 14**, `nvcc` 12.9 refuses it. Make a self-contained toolchain once and point the
build at it:

```sh
micromamba create -y -p ~/cuda129 -c conda-forge cuda-nvcc=12.9 cuda-cudart-dev=12.9 cuda-cccl=12.9 \
  libcublas-dev=12.9 cuda-version=12.9 gxx_linux-64=13 cmake ninja
export CUDA_ENV=~/cuda129
```

### 2. Build the engine

Pick the arch for your card: RTX 30 = `86`, RTX 40 = `89`, RTX 50 = `120`. For an RTX 20, try `75`; it hasn't been
tried.

```sh
git clone -b qwen4-titus-loop https://github.com/aiordanescu/Strata
cd Strata
CUDA_ARCHS=89 tools/qwen4-titus/check_q4lite_cuda.sh build-q4lite-cuda   # despite the name, this is the real build
ls -l build-q4lite-cuda/strata-q4-lite                                    # your engine
```

### 3. Download the model and the adapters

```sh
mkdir -p ~/strata-models/qwen4 && cd ~/strata-models/qwen4
# the pack for your VRAM (Balanced here), the lookup table, and the tokenizer
hf download strata-engine/Qwen4-35B-A3B-Strata --local-dir . \
  --include "Qwen4-35B-A3B-Balanced.strata" "Qwen4-35B-A3B-PLE-Q8_0.gguf" "tokenizer/*" "SHA256SUMS.txt"
# loop adapter option A, Titus's (the one with the published gains):
hf download sliderforthewin/Looped-Qwen4-35B-A3B --revision 7b08957 --local-dir ./titus \
  --include "ckpt_best_alesha_v3.safetensors" "ckpt_best_alesha_v3.json"
# loop adapter option B, Strata's own:
hf download strata-engine/Qwen4-35B-A3B-Strata --local-dir . --include "Qwen4-35B-A3B-Loop.safetensors"
# optional, the MTP drafter (speculative decoding, also under the loop): Qwen's 2026-12-07 draft layer, pinned
# (SHA-256 33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248; the older Qwen4-35B-A3B-MTP.strata works too)
hf download strata-engine/Qwen4-35B-A3B-Strata --revision be0314cb8e869650794a139c336a62af475ec561 --local-dir . \
  --include "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata"
```

The tokenizer has to sit next to the pack (`tokenizer/`), or the setup in step 4 fails.

### 4. Set up the server (Strata's control app)

Use the older Control package below only to prepare a standalone engine profile and tokenizer.
Skip this setup if you already have such a profile. Since v0.2.34, upstream packages move old profiles to the
main engine. Keep your fork profile outside the managed installation and serve it with this checkout.

```sh
mkdir -p ~/strata-control && cd ~/strata-control
curl -fsSLO https://github.com/Niko1221/Strata/releases/download/v0.2.29/strata-control-0.1.78-linux-x86_64.tar.gz
tar xzf strata-control-0.1.78-linux-x86_64.tar.gz
```

Run the setup once. It checks the card, converts the tokenizer and writes a run config:

```sh
~/strata-control/*/bin/strata launch --model-path ~/strata-models/qwen4/Qwen4-35B-A3B-Balanced.strata \
  --ple q8 --loop off --context 128k --access local --port 8081 --no-tui
~/strata-control/*/bin/strata launch --stop
```

Find the run config it wrote (`install/strata-qwen4-35b-a3b-balanced.json` under Strata's data folder):

```sh
CFG=$(find ~ -path "*install/strata-qwen4-35b-a3b-*.json" 2>/dev/null | head -1); echo "$CFG"
```

Check that this profile names the right pack. Make a separate copy and point it at your engine.
This example uses Titus's adapter at T=3.

```sh
cp -i "$CFG" ~/strata-models/qwen4/fork-q4lite.json
CFG=~/strata-models/qwen4/fork-q4lite.json
python3 - "$CFG" ~/Strata/build-q4lite-cuda/strata-q4-lite ~/strata-models/qwen4/titus/ckpt_best_alesha_v3.safetensors 3 <<'PY'
import json, sys
cfg, exe, adapter, passes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
d = json.load(open(cfg))
d["exe"] = exe
d["fork_q4lite"] = True
a = d["args"]
for flag in ("--loop-adapter", "--loop-passes"):   # drop old loop flags if present
    while flag in a: i = a.index(flag); del a[i:i+2]
a += ["--loop-adapter", adapter, "--loop-passes", passes]
d["qwen4_loop"] = adapter          # the server drops loop flags without this
d["loop_direct_t1"] = False        # loop thinking-off requests too
json.dump(d, open(cfg, "w"), indent=1)
print("ok:", cfg)
PY
```

**Optional: the MTP drafter under the loop.** The control server removes `--mtp` from a looped start, so the drafter
file goes into the config's `env` block (remove the block, or set
`"STRATA_Q4_LOOP_MTP": "0"`, to go back to the loop without a drafter):

```sh
python3 - "$CFG" ~/strata-models/qwen4/Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
d.setdefault("env", {})["STRATA_Q4_LOOP_MTP_FILE"] = sys.argv[2]
json.dump(d, open(sys.argv[1], "w"), indent=1)
PY
```

For **Strata's own adapter** instead, pass `~/strata-models/qwen4/Qwen4-35B-A3B-Loop.safetensors` and `2`. The
engine picks the code path from the file's format. For **stock**, remove `--loop-adapter` / `--loop-passes` and
`qwen4_loop` from the config.

### 5. Serve and test

```sh
cd ~/Strata
python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt
.venv/bin/python terminal/serve/server.py --engine strata --config "$CFG" --host 127.0.0.1 --port 8081
```

From another terminal:

```sh
curl -s http://127.0.0.1:8081/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 17*24?"}],"max_tokens":2000}'
```

- **Per request:** `"loop_passes": 1` runs the exact stock pass; `"loop_passes": 3` runs the loop.
- **Serving to other machines:** use `--host 0.0.0.0` and an API key: `strata launch ... --access lan --new-key`
  writes one into the config, and clients send it as `Authorization: Bearer <key>`. Strata's server can run tools on
  the box for a client, so don't expose it without a key.
- **Any OpenAI-compatible client works** against `http://<host>:8081/v1`.

## Use it

```sh
strata-q4-lite --serve --model Qwen4-35B-A3B-Balanced.strata --ple-gguf Qwen4-35B-A3B-PLE-Q8_0.gguf --max-ctx 131072 --kv int8 \
  --loop-adapter ckpt_best_alesha_v3.safetensors --loop-passes 3
```

With the MTP drafter (speculative decoding) under the loop, add the drafter file. It is on whenever `--mtp` is given
together with a loop adapter:

```sh
strata-q4-lite --serve ... --loop-adapter ckpt_best_alesha_v3.safetensors --loop-passes 3 \
  --mtp Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata   # add --loop-mtp off to drop the drafter while the loop runs
```

The sidecar `ckpt_best_alesha_v3.json` (same stem) is read when it is next to the `.safetensors`; it carries the forms
the adapter was trained with. Through `strata serve`, put the adapter path in the run config as `qwen4_loop` too (the
server drops loop flags without it) and set `"loop_direct_t1": false` if thinking-off requests should loop as well
(the server otherwise sends them to the stock pass; a request can always pick with `"loop_passes": 1 | T`).

The drafter through `strata serve`: the control server takes `--mtp` out of a looped start and drops flags it does not
know (`--loop-mtp`), so both go in the run config's `env` block, which it passes to the engine unchanged:

```json
"env": { "STRATA_Q4_LOOP_MTP_FILE": "/path/to/Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata" }
```

`"env": { "STRATA_Q4_LOOP_MTP": "0" }` is the off switch there.

Files: `ckpt_best_alesha_v3.safetensors` + `ckpt_best_alesha_v3.json`, revision `7b08957` of the HF repo (730 F32
tensors, 104.6 MB).

| Flag / variable | Meaning |
|---|---|
| `--loop-adapter FILE` | The adapter. `format: alesha-v3` in the safetensors metadata (or `workspace_entry.*` tensors) picks this path; `strata_dual_coda_loop_v1` picks Strata's own. |
| `--loop-passes T` | Core passes, 2..8 for a v3 adapter (Titus's is trained for 3). A request's `loop_passes: 1` runs the exact stock pass, which for this adapter is also the reference's T=1 control (all its LoRAs are zero). |
| `--mtp FILE` with a loop adapter | The MTP drafter (`Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata`, Qwen's 2026-12-07 draft layer, or the older `Qwen4-35B-A3B-MTP.strata`) runs under the loop, with either adapter format, for looped and `loop_passes: 1` requests. Greedy output is the same token sequence as without the drafter (see Checks). On a looped start the drafter is allocated before the experts are placed, so the default `--vram-reserve` is enough. It takes about 1.2 GB of VRAM at 128K context, which on a card that does not hold every expert means fewer experts on the card; see Speed and memory for when it pays. |
| `--loop-mtp off`, `STRATA_Q4_LOOP_MTP=0` | The off switch: the drafter is dropped while a loop adapter is loaded, as before this change (`the MTP drafter is off while the Loop runs`). `--loop-mtp on` is accepted and is the default. |
| `STRATA_Q4_LOOP_MTP_FILE=FILE` | The drafter file for a looped start whose `--mtp` did not arrive. Strata's control server (0.1.74.4 to 0.1.78) removes `--mtp` from the engine's arguments when a loop is configured, so through `strata serve` the drafter is turned on with this variable in the run config's `"env"` (below). Read only when a loop adapter is given and there is no `--mtp`. |
| `--loop-expert-weight F`, `STRATA_Q4_LOOP_EXPERT_WEIGHT=F` | Expert placement: the core layers' (12..27) STRP scores are multiplied by F before the hottest experts are put on the card. Default: T while an adapter is loaded (those layers run T times per token). `1` keeps the file's order. It orders the first start only: once a run has saved its usage profile the next start places by that (same placement with F = 1 and F = T). |
| `STRATA_Q4_USAGE_READS=0` | On a card that does not hold every expert the usage tracking (upstream's: which experts are swapped onto the card while it runs, and the profile `~/.strata/q4lite-usage/<pack>` the next start places by) counts slab reads, not picks, since 2026-12-09: a prompt chunk's rows share their experts, a generated token reads a slab per pick. `0` restores the pick counts, the old swap order and the old profile file. With or without a loop; see [what it changes](LOOP4HC.md#experts-off-the-card-what-they-cost-and-which-ones-the-card-keeps-2026-12-09). `STRATA_Q4_USAGE_BLEND=H` (default 128, 0 = off): the horizon in tokens of the long-term profile in an expert's value. `STRATA_Q4_TIER_TRACE=1`: one line per round of the tracking (the share of the routed experts on the card, for the generated tokens apart, the MiB read from RAM per token, the swaps). |

## What runs

Pass 0 is the stock forward over layers 0..27. The anchor is the residual (all 4 hyper-connection streams) entering
layer 12; `m_prev` is the residual leaving layer 27. Each extra pass p = 1..T-1:

- **Workspace entry:** `ns = gnorm(m_prev) * norm_s`, `na = gnorm(anchor) * norm_a` (RMSNorm per token and stream,
  eps 1e-6), `d = entry_b(entry_a [ns | na])`, then per (token, stream)
  `h = a + gs * (s_hat - a) + gm * d * ds` with `s_hat = ns * rms(a) / rms(ns)` (`s_hat_mode: rms_match`) and
  `ds = rms(a) / rms(d)` (`delta_rms_match`).
- **Core layers 12..27** run again with their own GDN / attention state slots (Strata's existing per-pass slots).
  Before layers 15, 19, 23 and 27 (`mixer_layers`) the **cross-pass mixer** runs:
  `d = mix_b(mix_a(gnorm(m_prev) * norm))`, `h = h + dk * h + g * d * rms(h) / rms(d)`.
- The gates are `base + pass[p-1] + rem[T-1-p]` (slots clamped to `T_max - 2`), through tanh.
- `m_prev` becomes this pass's core exit. The coda (28..39) runs once after the last pass.

Titus's checkpoint has LoRA tensors on every core and coda projection, but every LoRA B is zero, so they do nothing;
the loader reads them, checks they are zero and skips them. q4-lite has no projection-level LoRA hooks, so an adapter
with trained LoRAs (e.g. xupremix's) is refused with a message, as is LoopCD (`loop_cd_omega` other than 0; Titus's is
0).

**The MTP drafter under the loop.** Upstream turns the drafter off whenever a loop is loaded. Here it stays on
(`--mtp` with a loop adapter; `--loop-mtp off` restores the upstream rule). CUDA graphs are off under a loop, so the
drafter does not use the graph-based verify windows; it runs the engine's host cycle, which needs no graphs on any
backend:

- the drafter proposes K tokens (default 2, `--spec K`) from the last residual streams;
- the target runs one verify window over the pending token and the drafts, with all T core passes, in the mixers'
  verify mode: every pass's GDN state slot and attention KV slot keeps an undo record (these per-pass slots and
  records already existed in Strata's mixers);
- the host compares each row's token with the draft (greedy), or accepts each draft with its probability under the
  request's sampler and penalties (the same lossless rule as upstream's sampling windows);
- `spec_commit` rolls every pass's slots back to the kept prefix, the PLE history is restored and replayed, and the
  drafter's own rows are rewritten with the true residuals of the kept tokens.

A request with `"loop_passes": 1` on a looped engine runs the same cycle over the stock single pass. The idea of
keeping the drafter on under this adapter comes from a user report on upstream issue
[Niko1221/Strata#8066](https://github.com/Niko1221/Strata/issues/8066) (dvivarelli, 2026-12-05: 42 to 63 tok/s at T=3 on an
RTX 4060 Ti with 79% of drafts accepted, no code shared); this is an independent implementation.

Code: `engine/src/q4lite/q4_loop.{hpp,cu}` (loader + 4 kernels, one source for CUDA and HIP),
`engine/src/q4lite/q4_engine.cu` (the extra passes), `engine/src/q4lite/q4_tier.cpp` + `q4_main.cpp` (placement weight),
`engine/src/q4lite/q4_mtp.cu` (`SpecDecoder::decode_host`, the drafter's cycle under a loop) + `q4_serve.hpp`.

## Build

- **AMD RX 6000 (gfx1030), Linux:** `tools/qwen4-titus/build_q4lite_gfx1030.sh` installs ROCm
  `7.13.0a20260515` from AMD's TheRock `gfx103X-all` wheels into a venv (no sudo; the version Strata's setup pins for
  gfx103x and the official `rx6000` package bundles) and builds `strata-q4-lite` with the release configure.
  `ARCHS="gfx1030;gfx1031;gfx1032"` for the other RX 6000 cards.
- **NVIDIA:** the usual q4-lite CUDA build (`cmake -S engine/src/q4lite -DQ4LITE_CUDA_ARCH=86 ...`), or
  `tools/qwen4-titus/check_q4lite_cuda.sh` (CUDA 12.9, sm_86/89/120; `CUDA_ENV=` a conda env when the system gcc is
  too new for nvcc).
- **Mac (Metal):** `strata-q4-lite` is not built for Metal; Strata's Metal engine has its own loop
  (`engine/metal/src/engine/loop.inc`), which this branch does not change.

## Platforms

| Platform | Status |
|---|---|
| AMD RX 6900 XT (gfx1030), CachyOS, ROCm 7.13.0a20260515 wheels | **Run and measured** (below) |
| NVIDIA RTX 5080 (sm_120), Windows 11, MSVC 19.51, CUDA 13.4.92 | **Run by cobra91** ([report](https://github.com/Niko1221/Strata/issues/8066#issuecomment-7444568874), 2026-12-05): clean build with `-DQ4LITE_CUDA_ARCH="89;120"`; Compact pack + PLE Q4, int8 KV, Titus T=3: `730 tensors read, 0 unread`; the drafter under the loop is exact, `12 / 12` (`prompts12.ids`, plain 50.6 → 84.2 tok/s, x1.66) and `8 / 8` (`pthink8.ids`, 50.6 → 94.6 tok/s, x1.87) with the commands under [Check a build yourself](#check-a-build-yourself-about-five-minutes). Not checked there: stock parity against the release, the server path. |
| Other NVIDIA (sm_86 / sm_89; Linux, CUDA 12.9) | **Compiled only** here (`check_q4lite_cuda.sh`); not run. `--loop-mtp off` turns the drafter under the loop off. |
| AMD Strix Halo (gfx1151), Fedora 44, TheRock ROCm 7.14.1 | **Run** with this adapter and with Loop4-HC ([LOOP4HC.md](LOOP4HC.md)); the drafter under the loop exact after the 2026-12-07 rebase |
| Other AMD (gfx11 / gfx12) | Same source, not built or run here |
| Mac (Metal) | Not affected (separate engine, unchanged) |

## Checks (RX 6900 XT, Balanced pack + PLE Q8_0, int8 KV, 128K context, 2026-12-04 and 12-05)

- **Load:** `loop v3 T=3 core=[12,28) entry rank 128, mixers at 15,19,23,27 (rank 128), t_max=3 s_hat=rms_match
  delta_rms=1, 202 all-zero LoRAs skipped, 730 tensors read, 0 unread`.
- **Stock parity:** greedy output on four fixed prompts (story, code, math, a thinking prompt) is byte-identical
  between the official v0.2.27 `rx6000` engine package, v0.2.27 built from source with the recipe, and this branch
  without an adapter.
- **T=1 control:** with T=3 loaded, `loop_passes: 1` gives byte-identical output to stock on the same four prompts.
- **Loop output:** T=3 answers the thinking prompt correctly (40 divisors) with different text; long story / code /
  needle answers are coherent; the needle is found at 2K and 34K with T=2 and T=3.
- **Drafter off (2026-12-05):** with `--loop-mtp off` / `STRATA_Q4_LOOP_MTP=0`, or without `--mtp`, the build with
  the drafter change gives byte-identical greedy output to the build before it, stock and T=3, on the same four
  prompts through the server.

### Check a build yourself (about five minutes)

Two engine runs tell whether a build computes the same thing as ours. They matter most on cards we have not run:
so far one RX 6900 XT (us) and one RTX 5080 (cobra91, [Platforms](#platforms)). `tools/qwen4-titus/bench/prompts12.ids` holds 12 mixed prompts as token ids (a story, an
essay, code in four languages, JSON, a translation, maths, a proof; 4 with thinking on), `pthink8.ids` 8 short
thinking prompts.

```sh
M="--model Qwen4-35B-A3B-Balanced.strata --ple-gguf Qwen4-35B-A3B-PLE-Q8_0.gguf --max-ctx 131072 --kv int8 --max-tokens 128"
L="--loop-adapter ckpt_best_alesha_v3.safetensors --loop-passes 3"
# 1. the drafter under the loop is exact: every line should end IDENTICAL, and the SUMMARY should say 12 / 12
strata-q4-lite $M $L --mtp Qwen4-35B-A3B-MTP.strata --prompts tools/qwen4-titus/bench/prompts12.ids --gen 320
# 2. same on thinking prompts: 8 / 8
strata-q4-lite $M $L --mtp Qwen4-35B-A3B-MTP.strata --prompts tools/qwen4-titus/bench/pthink8.ids --gen 400
```

Each prompt is decoded with plain greedy and then with the drafter, and the token ids are compared. The start log
should also say `730 tensors read, 0 unread`. If a line says DIFFERENT, or the engine stops, please open an issue on
this fork with the output, the card and the driver version.

### The drafter under the loop (2026-12-05, same card and pack)

The engine's own test, `strata-q4-lite ... --prompts FILE --gen N --mtp Qwen4-35B-A3B-MTP.strata`, decodes each
prompt with plain greedy and then with the drafter and compares the token ids. Prompts: 12 mixed ones (a story, an
essay, a limerick, Python / C++ / Rust / bash code, JSON, a translation, two maths questions, a proof; 4 of them with
thinking on) and 8 short questions with thinking on, where the closing `</think>` is produced inside a drafted
window. All runs: K=2 unless noted.

| Adapter | Passes | Prompts x tokens | Cycle | Identical |
|---|---:|---|---|---:|
| Titus (alesha-v3) | T=3 | 12 x 320 | greedy | 12 / 12 |
| Titus | T=3 | 12 x 320; 6 x 256 | host accept from the window logits (`--spec-host`, the path sampling and penalties use, at temperature 0) | 12 / 12; 6 / 6 |
| Titus | T=3 | 8 thinking x 400 | greedy | 8 / 8 |
| Titus | T=3 | 6 x 256 | K=1, K=3, and the older eager reference (`--spec-eager`) | 6 / 6 each |
| Titus | T=2 | 12 x 320; 6 x 256 with `--spec-host` | greedy; host accept | 12 / 12; 6 / 6 |
| Strata's own Loop | T=2 | 12 x 320; 6 x 256; 8 thinking x 400; 6 x 256 with `--spec-host` | greedy; greedy; greedy; host accept | 12 / 12; 6 / 6; 8 / 8; 6 / 6 |
| Strata's own Loop | T=3 | 6 x 256 | greedy | 6 / 6 |

No run differed, so the drafter is on for both adapter formats. The T=3 greedy, 6-prompt host-accept and thinking
runs, the T=2 greedy run and the 6- and 8-prompt greedy runs of Strata's own Loop at T=2 were made on the final build
with nothing else on the card; the other runs are from the build one step earlier, which differs only in when the
drafter's memory is allocated. Drafts accepted in these runs: 80% of first drafts and 60% of second drafts on the
mixed prompts (2.3 tokens per verify window), 88% and 72% on the thinking prompts (2.5).

Through the server (`strata serve`, temperature 0, the four fixed prompts): T=3 with the drafter gives byte-identical
text to T=3 without it, also with `loop_passes: 3` forced on all four; `loop_passes: 1` on the looped engine with the
drafter gives byte-identical text to stock. Sampled requests (temperature 0.7 and 1.0, with and without thinking) and
a greedy request with presence / frequency penalties return normal text; sampling uses the lossless acceptance rule,
so its text is not comparable token by token. The server's `timings.draft_n` / `draft_n_accepted` report the drafts
of each request.

## Rebased on v0.2.29 and Qwen's new MTP head (RX 6900 XT, 2026-12-08)

**Base:** Niko1221/Strata `main` `3c18849d1` (v0.2.29 + the Control 0.1.78 Intel merge); the branch before is the tag
`qwen4-titus-loop-pre-rebase-1208` (`abc6b5428`). Upstream's new code in the files this branch touches (DFlash2,
`forward_spec_logits`, the drafter's reserve plan, the Strix Halo and RDNA2/3 switches, Blackwell's elastic segments)
is kept; under a loop the drafter's plan still sets the prefill chunk, only its reserve is skipped, as before.

**The new head.** Qwen replaced the MTP weights of Qwen/Qwen4-35B-A3B in place on 2026-12-07 (revision `e45bb9529f2e`;
`c93e56b88723` on 12-08 changed only the README, the weight shards are byte-identical). strata-engine converted it:
`Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata`, repo revision `be0314cb8e869650794a139c336a62af475ec561`, 375,226,368
bytes, SHA-256 `33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248`. Same size and layout as the old
`Qwen4-35B-A3B-MTP.strata` (`a88c15d2...`, still in the repo); either goes to `--mtp` or `STRATA_Q4_LOOP_MTP_FILE`.

**Checks** (`build_q4lite_gfx1030.sh`, Balanced + PLE Q8_0, int8 KV, nothing else on the card):

| Check | Result |
|---|---|
| Every engine commit builds (gfx1030) | 8 / 8 |
| Stock greedy vs upstream `main` built the same way (4 prompts x 64 tokens) | 4 / 4 byte-identical |
| Drafter under the loop, new head (`prompts12.ids` x 128, K=2) | 12 / 12 identical: Titus T=3, Loop4-HC Uniform T=3, Loop4-HC Prompt-Split T=3 |
| Same, old head | 12 / 12 (Titus T=3); both heads give the plain greedy tokens, so they agree with each other |
| Stock drafter, no adapter (upstream's verify windows) | 10 / 12 with either head: the same two prompts part at the same token (91 and 123 of 128); upstream `main`'s build gives the same per-prompt results |
| Loop4-HC kernel parity; CLI Prompt-Split | 33 / 33 (worst 4.8e-6), broken build caught; PASS |
| Upstream Python checks (`tools/check` py-tests, py-serve, py-tools) | the same failing tests as upstream `main` on the same machine, none new |

**Draft acceptance** (the engine's own test, `--prompts prompts12.ids --gen 128`): per draft position, and tokens per
verify window.

| | Old head | New head |
|---|---|---|
| Stock, K=2 | 0.785 / 0.612, 2.24 | 0.760 / 0.754, 2.32 |
| Titus T=3, K=2 | 0.804 / 0.588, 2.30 | 0.746 / 0.767, 2.34 |
| Titus T=3, K=3 | 0.793 / 0.573 / 0.420, 2.47 | 0.754 / 0.758 / 0.713, 2.78 |

The new head mostly helps the second and third drafts. K=3 with it drafts 2.78 tokens per window but runs slower here
than K=2 (37.4 vs 40.2 tok/s, same build): a 4-row verify window costs more while 45 % of the experts are in RAM.
K=2 stays.

**Speed** through the server (this branch's `terminal/serve/server.py`), one request at a time, MTP on, K=2, 128K
context. Decode: 512-token greedy code and prose answers, thinking off, `loop_passes: 3` on looped rows; prompt: a
fresh ~4.5K-token prompt with a needle (found in 17 of 18 runs). One warm-up, then 3 runs; medians in tok/s;
accepted / drafted tokens of one answer.

| Run | Code, old → new head | Accepted / drafted | Prose | Accepted / drafted | Prompt ~4.5K |
|---|---:|---|---:|---|---:|
| Stock | 62.2 → **65.5** | 308/379 → 317/358 | 55.6 → 54.7 | 200/401 → 196/393 | 462 → 463 |
| Titus T=3 | 34.2 → **36.6** | 313/381 → 320/362 | 29.8 → 30.4 | 196/418 → 205/399 | 260 → 260 |
| Loop4-HC Uniform T=3 | 33.2 → **34.6** | 317/375 → 325/357 | 28.0 → 29.0 | 166/359 → 170/349 | 262 → 262 |

- **Code +4 to +7 %**, with fewer drafts for more accepted tokens; prose within 2 %, prompts unchanged.
- **Code decode falls over the three runs in every row** (Titus, new head: 42.1, 36.6, 34.3): the engine's usage
  tracking moves experts toward the ~4.5K prompt read between runs. Every server start began from the same copy of
  the usage profile, so the rows compare with each other.
- **The rebase alone** (old head, first run, the pre-rebase build `abc6b5428` vs this one, each with its own server):
  stock code 64.5 → 69.1, prose 54.5 → 55.6, prompt 454 → 456; Titus T=3 40.3 → 40.4, 29.7 → 29.8, 256 → 257;
  Loop4-HC Uniform 39.8 → 39.8, 28.2 → 28.1, 259 → 258.
- Upstream's stock path now drafts on HIP in `--serve` (on v0.2.27 it did not; see the note under Speed and memory).

## Speed and memory

(2026-12-05, the v0.2.27 branch with the old head; the current base and head are in the section above.)

RX 6900 XT, 16 GB, **nothing else on the card** (no desktop session; 48 MiB in use before the engine starts), Ryzen 9
5900X, 64 GB RAM. Balanced pack + PLE Q8_0, int8 KV, 128K context, default `--vram-reserve` unless noted. One request
at a time through `strata serve`, a fresh server start per column, 2026-12-05. Probe:
`tools/qwen4-titus/bench/speed_probe.py` (two prose and two code prompts of about 550 tokens, each sampled at
temperature 0.7 and greedy, thinking off, `loop_passes` forced so they loop; then a 2.5K and a 36K prompt with a
needle, found in every run). "+ drafter" is the same start with `Qwen4-35B-A3B-MTP.strata` (K=2).

| | Stock | Stock + drafter | Titus T=2 | T=2 + drafter | Titus T=3 | T=3 + drafter |
|---|---:|---:|---:|---:|---:|---:|
| Decode, prose (tok/s) | **54.3** | 53.1 | 39.1 | 37.1 | 31.7 | 30.4 |
| Decode, code (tok/s) | 44.4 | 41.8 | 33.0 | **38.4** | 27.4 | **34.1** |
| Prompt, 2.5K tokens (tok/s) | **415** | 391 | 304 | 281 | 249 | 231 |
| Prompt, 36K tokens (tok/s) | **412** | 388 | 301 | 279 | 244 | 227 |
| Drafts accepted, prose / code | not drafting | not drafting | - | 54% / 87% | - | 52% / 87% |
| Experts on the card (of 10,240) | 5,889 (11.7 GiB) | 5,462 (11.0 GiB) | 5,807 (11.4 GiB) | 5,092 (10.2 GiB) | 5,811 (11.2 GiB) | 5,091 (10.0 GiB) |
| `--vram-reserve` | default (640) | 1400 | default | default | default | default |
| VRAM used / RAM used | 15.5 GiB / 12.0 GiB | 15.9 / 12.8 | 15.5 / 12.8 | 15.5 / 14.0 | 15.5 / 13.5 | 15.5 / 14.6 |

What the numbers say:

- **The loop:** decode follows the layer count (40 layer runs per token stock, 56 at T=2, 72 at T=3, with a bit more
  than half of the experts on the card): T=2 runs at 72-74% of stock, T=3 at 58-62%; prompts at 73% and 60%.
- **The drafter under the loop is exact and helps where its drafts are good.** Code: +16% at T=2, +24% at T=3
  (87% of drafts accepted). Prose: 4-5% slower (52-54% accepted), because a verify window costs more than one token
  and too few drafts survive. Thinking text drafts well: on eight short thinking-on questions the engine's own test
  (`--prompts ... --gen 400`, T=3, same card) went from 29.0 to 39.3 tok/s (+36%; 88% of first and 72% of second
  drafts accepted), and on the twelve mixed prompts of the exactness check from 28.2 to 33.9 (+20%).
- **What the drafter costs:** 1.2 GiB of VRAM at 128K context (weights 203 MiB, its experts 254 MiB, scratch and KV
  641 MiB, 131 MiB of embedding rows), so on this 16 GB card about 720 fewer of the model's experts are on the card.
  That is the reason prompts are 7-8% slower with it. A card with room for every expert next to the drafter does not
  pay this.
- **No reserve change under the loop.** On a looped start the drafter is allocated before the experts are placed, so
  the default reserve works. Without a loop the upstream order is unchanged (the drafter comes out of the reserve),
  and at 128K context the stock start needs `--vram-reserve 1400` on this card; 1300 and less end in
  `MTP init: ... out of memory`.
- **Stock + drafter on AMD does not draft** in `--serve`: the stock path drafts only through CUDA-graph verify
  windows, which are off by default on HIP, so the column above shows only the drafter's memory cost. With
  `STRATA_Q4_GRAPH=1` the stock path does draft on this card (code 52.3 tok/s, prose 52.2, prompts as in that
  column); that is upstream's graph path, and its output was not checked for exactness here. The drafter under a loop
  needs no graphs.

**Experts off the card (2026-12-09, `31094bc4c`).** This card holds 57 % of the Balanced pack's experts; the rest is
read from pinned RAM over PCIe, and the usage tracking decides which ones the card holds. It now counts slab reads
(a generated token's pick weighs what it costs, not 1/32 of a prompt row's share) and values an expert by its recent
reads plus its long-term profile. Plain decode, the 3.9K needle prompt + 256 tokens, int8 KV, 128K context, first run
(no profile) / second run: Titus T=3 34.8 / 38.4 -> 35.9 / 39.8 tok/s, Loop4-HC Uniform T=3 33.8 / 33.9 -> 34.5 / 37.6,
stock 59.5 / 64.8 -> 60.4 / 69.3; in the second run the generated tokens find 99.3 % (Titus), 97.2 % (Loop4-HC) and
98.8 % (stock) of their experts on the card, up from 96.9 / 90.9 / 95.1 %. Greedy ids unchanged.
`STRATA_Q4_USAGE_READS=0` is the old behavior. Tables and what else was tried:
[LOOP4HC.md](LOOP4HC.md#experts-off-the-card-what-they-cost-and-which-ones-the-card-keeps-2026-12-09).

Earlier comparisons on the same card (2026-12-04, with a desktop session on it, not re-measured): weighting the
core layers' experts for the card (`--loop-expert-weight`, default T) was worth about 2% decode and 9% prompt at T=3,
and Titus's T=2 was 14% faster than Strata's own Loop at T=2 (no LoRA or coda work).

## Quality

Titus's own scorecard is the main evidence (vLLM on the FP8 model, 681 problems: stock 75.4 % macro, T=2 76.5 %,
**T=3 81.1 %**, 7 wins and 0 regressions; on the model card). Two of his suites were re-run on this engine to check
the port, stock against T=3 on one server (`"loop_passes": 1` and `3` per request, same seeds). RX 6900 XT, Balanced
pack, 2026-12-05:

| Test | Stock (this engine) | T=3 (this engine) | Titus: stock → T=3 |
|---|---|---|---|
| AIME 2025, 30 problems | 25/30 | 24/30 | 26/30 → 27/30 |
| LiveCodeBench v6, his 60 problems | running | running | 29/60 → 40/60 |

AIME is a tie within noise (one problem won by the loop, two lost; no answer hit the token cap), and both arms sit
one to three problems under his FP8 numbers, as expected from a 4-bit-class pack. It shows the loop does not break
the model here; with 30 problems it cannot show a gain, and his own gain on this paper is one problem.
LiveCodeBench is the test where his adapter gains the most; its numbers go in this table when the run ends. Note
his "one pass" control, which computes the same thing as stock, scored 24/60 against stock's 29/60, so about five
problems is sampling noise on that test.

Protocol: AIME 2025 from MathArena/aime_2025, thinking on, temperature 1.0, top_p 0.95, top_k 20, 16K thinking budget.
LiveCodeBench as in his `scripts/vllm_eval_v4_six_arm.py` (`livecodebench_v6`): the same 60 problems, prompt, reasoning
effort xhigh, temperature 0.6, top_p 0.95, top_k 20, seed 42 + i, max_tokens 28672, his grader, only answers that end
with `stop` can pass. One difference: this server keeps room for the answer, so thinking stops at 21,504 of the
28,672 tokens. Scripts: `tools/qwen4-titus/bench/` (`aime.py`; `lcb_select.py` picks the 60 problems from
livecodebench/code_generation_lite `test6.jsonl`, `lcb_gen.py` collects answers, `lcb_grade.py` runs them against the
tests and should be run in a container without network). GSM8K is at its ceiling on this model (79/80 stock) and was
not used.
