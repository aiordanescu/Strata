<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

## This fork

[aiordanescu/Strata](https://github.com/aiordanescu/Strata/tree/main) combines two source builds on
[upstream v0.2.35](https://github.com/Niko1221/Strata/commit/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2).

- **Qwen4-35B-A3B** supports [Titus](docs/QWEN4_TITUS_LOOP.md) and [Loop4-HC](docs/LOOP4HC.md) adapters on the standalone engine.
- **Muse Glimmer 1.5 30B** includes [RDNA2 HIP and still images](docs/MUSE_GLIMMER.md) and
  [128K Q8 settings, DFlash checks and measurements](docs/bench-results/muse-rdna2-128k/README.md).
  The 128K runs used short prompts. Full-window retrieval remains untested.

The fork also carries the [CUDA fix for Qwen3.8 GDN adapter weights](docs/LOOPED_ADAPTER.md#gdn-value-head-order)
([upstream review](https://github.com/Niko1221/Strata/pull/8548)).

Use `main` for both builds. The [Qwen branch](https://github.com/aiordanescu/Strata/tree/qwen4-titus-loop),
[Muse HIP](https://github.com/aiordanescu/Strata/tree/muse-glimmer-rdna2),
[vision](https://github.com/aiordanescu/Strata/tree/muse-glimmer-rdna2-vision) and
[tuning](https://github.com/aiordanescu/Strata/tree/muse-rdna2-128k-tuning) branches remain available for existing links.
GPU results refer to the revisions in each report. The combined tree has CPU and mock-server checks only.

### Qwen4 standalone engine

Build the standalone engine and use this fork's server for the loop adapters
([NVIDIA quickstart](docs/QWEN4_TITUS_LOOP.md#nvidia-quickstart-linux)). Upstream packages now use the main engine.
Keep a separate profile with `"fork_q4lite": true` and the path to your own `strata-q4-lite` executable.

Earlier builds were run on one RX 6900 XT (gfx1030) and, by cobra91, on one RTX 5080 (Windows, CUDA 13.4: adapter complete, drafter under the loop exact,
50.6 → 84–95 tok/s at T=3); since 2026-12-06 also built and run on AMD Strix Halo (gfx1151) with the Loop4-HC v3.0 adapter.
Qwen's 2026-12-07 MTP head (strata-engine `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata`, revision `be0314cb8e86`, SHA-256
`33251c4b…4632248`) works as the drafter under either loop: on the RX 6900 XT, T=3 code decode 34.2 → 36.6 tok/s (Titus),
33.2 → 34.6 (Loop4-HC), second drafts accepted 59 % → 77 % ([numbers](docs/QWEN4_TITUS_LOOP.md#rebased-on-v0229-and-qwens-new-mtp-head-rx-6900-xt-2026-12-08)).

| Feature | What it does | Docs | Platforms |
|---|---|---|---|
| **Loop4-HC v3.0 for Qwen4-35B-A3B** | [0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B) (Apache-2.0), asked for in [#8347](https://github.com/Niko1221/Strata/issues/8347) by gmoroz: `--loop-adapter loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors --loop-passes 3`; depth-attention entry and mixers over every earlier pass (kernels shared file for file with our Talus fork, checked against the adapter's `modules.py` to 5e-6; decode and verify windows take a faster path with the same output bits, 3.7 → 1.3 ms of bridges per token on gfx1151, `STRATA_Q4_L4_FAST=0` for the old kernels); Uniform T=3, or Prompt-Split (prompt at stock depth, as `vllm_loop4hc`) per request (`"loop_prompt_split": true`) or by default (`--loop-prompt-split on`); the MTP drafter under the loop stays exact; prompt cache never reused across modes | [docs/LOOP4HC.md](docs/LOOP4HC.md) | gfx1151 (Strix Halo) run; gfx1030 (RX 6900 XT) run, 2026-12-08: Uniform T=3 with the drafter 34.6 / 29.0 tok/s code / prose; RTX 5090 Laptop (sm_120) run by gmoroz (v0.2.27 base and rebased) |
| **Elastic tier pins RAM as the context grows** | With `--elastic` (the default on a discrete card) the host copy of the experts the KV takes from the card is pinned when the KV takes them, not at load for the whole `--max-ctx`: Loop4-HC T=3 at `--max-ctx 220000`, 17 GiB of experts on the card, RSS at load 9.0 → 1.7 GiB (stock 5.8 → 1.7), then growing with the context; `STRATA_Q4_ELASTIC_PIN_HOME=1` pins it all at load as before. Also: the MTP drafter under a loop stays exact when the pack does not fit the card | [docs/LOOP4HC.md](docs/LOOP4HC.md#cuda-rerun-follow-up-2026-12-08) | gfx1151 run (elastic tier forced on); RTX 5090 Laptop by gmoroz (Uniform T=3 at 3.9K: RSS 10.9 → 3.2 GB) |
| **gfx1151 (Strix Halo) source build** | `tools/qwen4-titus/build_q4lite_gfx1151.sh`: `strata-q4-lite` against a TheRock ROCm 7.14.1 gfx1151 SDK | [docs/LOOP4HC.md](docs/LOOP4HC.md#build-gfx1151) | Linux |
| **Titus's looped Qwen4-35B-A3B on the `.strata` engine** | `strata-q4-lite --loop-adapter ckpt_best_alesha_v3.safetensors --loop-passes 3` runs [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (alesha-v3 format: workspace entry + 4 cross-pass mixers over core layers 12–27, RMS-matched forms) next to Strata's own Loop file. Every tensor read, stock and the T=1 control byte-identical to the release. **The MTP drafter stays on under the loop** (`--mtp` with a loop adapter, both adapter formats; `--loop-mtp off` restores upstream's rule): greedy token ids identical to decoding without it on every prompt tested. RX 6900 XT 16 GB with nothing else on the card, Balanced: T=3 decodes prose at 31.7 and code at 27.4 tok/s, prompts at 244–249; with the drafter code 34.1 (+24%), prose 30.4, prompts 227–231, 87% / 52% of drafts accepted (stock: 54.3 / 44.4 decode, 412–415 prompt; T=2: 39.1 / 33.0, with the drafter 37.1 / 38.4). On v0.2.29 with Qwen's new head (2026-12-08): T=3 code 36.6, prose 30.4, prompt ~4.5K 260; stock 65.5 / 54.7 / 463 | [docs/QWEN4_TITUS_LOOP.md](docs/QWEN4_TITUS_LOOP.md) · [NVIDIA quickstart](docs/QWEN4_TITUS_LOOP.md#nvidia-quickstart-linux) | gfx1030 run; RTX 5080 run by cobra91 (Windows, CUDA 13.4); other CUDA compiled |
| **Expert tier that counts slab reads** | On a card that does not hold every expert (the rest is read from pinned RAM over PCIe), the usage tracking that swaps experts onto the card and saves the placement profile counted picks, so a prompt's rows outvoted the generated tokens about 30 to 1 and the card ended up fitted to the prompt. It now counts slab reads, values an expert by its recent reads plus its long-term profile, and picks a round's swaps across slab sizes by the bytes they keep off the bus. RX 6900 XT (43 % of the experts in RAM), 3.9K prompt + 256 tokens, second run: Loop4-HC T=3 33.9 → 37.6 tok/s, Titus T=3 38.4 → 39.8, stock 64.8 → 69.3; the generated tokens' experts on the card 90.9 → 97.2 % (Loop4-HC). Same greedy output. `STRATA_Q4_USAGE_READS=0` restores the old counts; the exit report says the generated tokens' share and MiB read from RAM per token; `STRATA_Q4_TIER_TRACE=1` per round | [docs/LOOP4HC.md](docs/LOOP4HC.md#experts-off-the-card-what-they-cost-and-which-ones-the-card-keeps-2026-12-09) | gfx1030 run; CUDA compiled |
| **Loop-aware expert placement** | `--loop-expert-weight F` (default T with a loop loaded): the core layers' experts rank T× hotter for the card, since they run T times per token. +2% decode, +9% prompt at T=3 on a 16 GB card | [docs/QWEN4_TITUS_LOOP.md](docs/QWEN4_TITUS_LOOP.md#use-it) | gfx1030 run; CUDA compiled |
| **gfx1030 source build recipe** | `tools/qwen4-titus/build_q4lite_gfx1030.sh`: `strata-q4-lite` for RX 6000 from source against the pinned TheRock ROCm 7.13.0a20260515 wheels (no sudo); `check_q4lite_cuda.sh`: compile-only CUDA 12.9 check | [docs/QWEN4_TITUS_LOOP.md](docs/QWEN4_TITUS_LOOP.md#build) | Linux |
| **RDNA2 prompt attention** (opt-in, off by default) | `STRATA_PROMPT_ATTN_RDNA2=1` (opt-in, gfx103x, int8 KV): Vop3p's Strata PR #3381 via [unixyo's RDNA2 recipe](https://github.com/unixyo/strata-rdna2-gfx1030-recipe), generalized to Qwen4's 8 heads per KV head. +2–3% prompt; not bit-exact, so off by default. The rest of unixyo's patches target the GGUF engine and do not apply to `strata-q4-lite` (table in the doc). Thanks to unixyo and Vop3p | [docs/RDNA2_GFX1030.md](docs/RDNA2_GFX1030.md) | gfx1030 run; CUDA compiled |

The rest of this README is upstream's.

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><b>NemoChonk-Nano-95B-A7B</b> · Mistral 5 Nano</summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Ultra** | 47.22 GiB | Full quality (47 GiB VRAM + RAM) |
| **Strata Compact** | 35.53 GiB | Smaller setups (40 GiB VRAM + RAM) |

Optional sidecars: **DMTP-5 drafter** (1.00 GiB) and **Vision** (1.62 GiB).

Starts on an 8 GiB graphics card with RAM or SSD overflow, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Engine guide](docs/NEMOCHONK.md)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><b>Ling-3.2-Air</b> · inclusionAI</summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **SQ-96** | 80.88 GiB | 96 GiB+ RAM or 128 GiB unified memory |

Optional sidecars: **MTP drafter** (0.92 GiB) and **Vision** (0.81 GiB).

One pack runs on every supported computer, placing experts on the graphics card, in RAM, or on the SSD as needed.

[Ling-3.2-Air packs on Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.36-windows-x64-setup.exe` · `Strata-0.2.36-linux-x86_64.AppImage` · `Strata-0.2.36-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** · Windows & Linux | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows & Linux | [Older NVIDIA GPUs](docs/OLDER_GPUS.md) · [V100](docs/NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 & AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Strix Halo setup](docs/STRIX_HALO.md) |
| **Intel Arc Pro B70 / B-Series** · Windows & Linux | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** · macOS | [Mac setup](docs/MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

