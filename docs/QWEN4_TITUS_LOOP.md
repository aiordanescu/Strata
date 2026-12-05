# Looped Qwen4-35B-A3B with Titus's adapter on `strata-q4-lite`

This fork's `strata-q4-lite` (the engine of the Qwen4-35B-A3B `.strata` packs: Compact / Balanced / Ultra) runs
Jason Titus's looped adapter, [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)
(MIT, from [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)), in place of Strata's own Loop
add-on. Stock behaviour without an adapter is unchanged, and Strata's own `strata_dual_coda_loop_v1` file still loads.

Base: Niko1221/Strata **v0.2.27** (`117c554a8`). The adapter math is ported from our Talus fork
([aiordanescu/talus-public](https://github.com/aiordanescu/talus-public), branch `strix`, `src/kernels/cuda/loop_adapter.cu`,
`docs/LOOPED.md`), where the same adapter was validated on Strix Halo.

## NVIDIA quickstart (Linux)

**Status:** this branch is built for NVIDIA (CUDA 12.9) but hasn't been run on an NVIDIA card yet. Every step below is
how it runs on our RX 6900 XT; only the build step differs. Please report problems as an issue on this fork.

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
```

The tokenizer has to sit next to the pack (`tokenizer/`), or the setup in step 4 fails.

### 4. Set up the server (Strata's control app)

Get the control app from the upstream v0.2.27 release. It brings its own Python and the OpenAI-compatible server:

```sh
mkdir -p ~/strata-control && cd ~/strata-control
curl -fsSLO https://github.com/Niko1221/Strata/releases/download/v0.2.27/strata-control-0.1.74.4-linux-x86_64.tar.gz
tar xzf strata-control-0.1.74.4-linux-x86_64.tar.gz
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

Point that config at your engine and turn the loop on, with Titus's adapter at T=3 here:

```sh
python3 - "$CFG" ~/Strata/build-q4lite-cuda/strata-q4-lite ~/strata-models/qwen4/titus/ckpt_best_alesha_v3.safetensors 3 <<'PY'
import json, sys
cfg, exe, adapter, passes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
d = json.load(open(cfg))
d["exe"] = exe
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

For **Strata's own adapter** instead, pass `~/strata-models/qwen4/Qwen4-35B-A3B-Loop.safetensors` and `2`. The
engine picks the code path from the file's format. For **stock**, remove `--loop-adapter` / `--loop-passes` and
`qwen4_loop` from the config.

### 5. Serve and test

```sh
~/strata-control/*/bin/strata serve --profile "$CFG" --host 127.0.0.1 --port 8081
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

The sidecar `ckpt_best_alesha_v3.json` (same stem) is read when it is next to the `.safetensors`; it carries the forms
the adapter was trained with. Through `strata serve`, put the adapter path in the run config as `qwen4_loop` too (the
server drops loop flags without it) and set `"loop_direct_t1": false` if thinking-off requests should loop as well
(the server otherwise sends them to the stock pass; a request can always pick with `"loop_passes": 1 | T`).

Files: `ckpt_best_alesha_v3.safetensors` + `ckpt_best_alesha_v3.json`, revision `7b08957` of the HF repo (730 F32
tensors, 104.6 MB).

| Flag / variable | Meaning |
|---|---|
| `--loop-adapter FILE` | The adapter. `format: alesha-v3` in the safetensors metadata (or `workspace_entry.*` tensors) picks this path; `strata_dual_coda_loop_v1` picks Strata's own. |
| `--loop-passes T` | Core passes, 2..8 for a v3 adapter (Titus's is trained for 3). A request's `loop_passes: 1` runs the exact stock pass, which for this adapter is also the reference's T=1 control (all its LoRAs are zero). |
| `--loop-expert-weight F`, `STRATA_Q4_LOOP_EXPERT_WEIGHT=F` | Expert placement: the core layers' (12..27) STRP scores are multiplied by F before the hottest experts are put on the card. Default: T while an adapter is loaded (those layers run T times per token). `1` keeps the file's order. |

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
0). The MTP drafter is off while a loop runs (Strata's rule for its own Loop too).

Code: `engine/src/q4lite/q4_loop.{hpp,cu}` (loader + 4 kernels, one source for CUDA and HIP),
`engine/src/q4lite/q4_engine.cu` (the extra passes), `engine/src/q4lite/q4_tier.cpp` + `q4_main.cpp` (placement weight).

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
| NVIDIA (CUDA 12.9, sm_86 / sm_89 / sm_120) | **Compiled only** (no NVIDIA card here) |
| Other AMD (gfx11 / gfx12 / gfx1151) | Same source, not built or run here |
| Mac (Metal) | Not affected (separate engine, unchanged) |

## Checks (RX 6900 XT, Balanced pack + PLE Q8_0, int8 KV, 128K context, 2026-12-04)

- **Load:** `loop v3 T=3 core=[12,28) entry rank 128, mixers at 15,19,23,27 (rank 128), t_max=3 s_hat=rms_match
  delta_rms=1, 202 all-zero LoRAs skipped, 730 tensors read, 0 unread`.
- **Stock parity:** greedy output on four fixed prompts (story, code, math, a thinking prompt) is byte-identical
  between the official v0.2.27 `rx6000` engine package, v0.2.27 built from source with the recipe, and this branch
  without an adapter.
- **T=1 control:** with T=3 loaded, `loop_passes: 1` gives byte-identical output to stock on the same four prompts.
- **Loop output:** T=3 answers the thinking prompt correctly (40 divisors) with different text; long story / code /
  needle answers are coherent; the needle is found at 2K and 34K with T=2 and T=3.
- **Spec / MTP:** not applicable (the engine turns the drafter off while a loop runs).

## Speed and memory

One request at a time, `bench.py` probes (fresh prompts, thinking off unless noted, `loop_passes` forced so
thinking-off requests loop too). VRAM is the whole card including ~1.5 GB of desktop; RAM is the whole box.

| | Stock | Titus T=2 | Titus T=3 | T=3, placement weight 1 | Strata's own Loop T=2 (v0.2.27 release) |
|---|---:|---:|---:|---:|---:|
| Decode, ~600-token story | **60.2** tok/s | 43.5 | 34.1 | 33.4 | 38.3 |
| Chat thinking on / off | 47.0 / 48.7 | 34.7 / 35.7 | 28.5 / 29.5 | 25.2 / 26.2 | 29.8 / 31.0 |
| Prompt ~2K tokens | **427** tok/s | 311 | 250 | 228 | 234 |
| Prompt ~34K tokens | **416** tok/s | 300 | 240 | — | 225 |
| Experts on the card | 5,907 (11.7 GiB) | 5,825 (11.4 GiB) | 5,830 (11.3 GiB) | 5,640 (11.3 GiB) | 5,670 |
| VRAM / RAM / engine RSS | 16.3 GB / 12.9 GiB / 8.6 GiB | 16.3 / 13.5 / 9.4 | 16.3 / 14.2 / 10.0 | 16.3 / 14.2 / 10.0 | 16.3 / 13.7 / 9.5 |

Decode scales with the layer count (40 layers stock, 56 at T=2, 72 at T=3, about half the experts in RAM): T=2 runs at
72% of stock, T=3 at 57%. Titus's T=2 is 14% faster than Strata's own Loop at T=2 (no LoRA or coda work). Weighting the
core layers' experts for the card is worth about 2% decode and 9% prompt at T=3.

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
