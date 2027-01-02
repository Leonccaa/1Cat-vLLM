<pre align="center">
 ▄    ▄    ▄   ▄▄       ▄  ▄▄▄  ▄▄▄▄▄
█▀█▄▄█▀█  ▀█  █▀ ▀ ▄▄  ▄█▄ █  █   █&#32;&#32;
█  &gt;_  █   █  █    ▄▄█  █  █▀█    █&#32;&#32;
▀▄▄▄▄▄▄▀  ▄█▄ ▀▄▄▀ █▄█  ▀▄ █ ▀▄   █&#32;&#32;
</pre>

<h1 align="center">1CatRT</h1>

<p align="center"><strong>Toward a general-purpose inference runtime</strong></p>

<p align="center"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center">
  <a href="https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0"><img src="https://img.shields.io/badge/release-v2.1.0-1a7f37?style=flat-square" alt="1CatRT · v2.1.0"></a>
  <a href="https://1catai.com/results/2.1.0/"><img src="https://img.shields.io/badge/SM70-Tesla%20V100-3d6b0b?style=flat-square&logo=nvidia&logoColor=white" alt="SM70 · Tesla V100"></a>
  <a href="https://1catai.com/results/SM86/"><img src="https://img.shields.io/badge/SM86-RTX%203090-3d6b0b?style=flat-square&logo=nvidia&logoColor=white" alt="SM86 · RTX 3090"></a>
  <img src="https://img.shields.io/badge/CUDA-12.8-3d6b0b?style=flat-square" alt="CUDA 12.8">
  <a href="https://github.com/1CatAI/1CatRT/blob/v2.1.0/rust-toolchain.toml"><img src="https://img.shields.io/badge/Rust-2024-b7410e?style=flat-square&logo=rust&logoColor=white" alt="Rust 2024"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MITNC--1.0-b42318?style=flat-square" alt="MIT + NO CLAUDE (MITNC-1.0)"></a>
</p>

<p align="center">
  <a href="#join-the-community"><img src="https://img.shields.io/badge/WeChat-YM__isi-087a51?style=flat-square&logo=wechat&logoColor=white" alt="WeChat community"></a>
  <a href="https://discord.gg/JXg75npf3e"><img src="https://img.shields.io/badge/Discord-Join%20Community-4854c5?style=flat-square&logo=discord&logoColor=white" alt="Join the official Discord"></a>
</p>

1CatRT (formerly 1Cat-vLLM) is a native inference engine for local deployments, currently optimized for **NVIDIA Volta (SM70)** and **Ampere (SM86)**. The same API serves chat on one GPU, concurrent coding agents on four GPUs and DeepSeek across a rack.

**[v2.1.0](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0)** adds Mistral 5 Nano 95B, Muse-Glimmer 1.5 30B and a native RTX 3090 backend. On V100, MiniMax H3 also generates images and video with stereo audio. Inference uses Rust 2024 and precompiled CUDA kernels, with no Python, PyTorch, vLLM or Triton JIT dependency.

- **Tesla V100 · SM70** · [Install or upgrade](#install-on-sm70) · [1Cat Studio](#1cat-studio) · [Four-GPU Qwen](#qwen-on-four-gpus) · [GPU scaling](#gpu-scaling) · [DeepSeek rack](#deepseek-rack)
- **RTX 3090 · SM86** · [Build from source](#build-for-sm86) · [256K on two GPUs](#dual-rtx-3090) · [SM86 report](https://1catai.com/results/SM86/)

[Benchmarks](#benchmark-highlights) · [New models](#new-models-on-four-gpus) · [MiniMax H3](#minimax-h3) · [Architecture](#architecture) · [Launch commands](https://1catai.com/results/2.1.0/#sec-cmd) · [Community](#join-the-community)

<a name="no-anthropic"></a>

## 🚫 No Anthropic

At 1CatAI, we believe progress in AI should rest on openness, equality and reciprocity.

Anthropic has repeatedly called for tighter controls on chip exports to China. Its CEO [has even argued](https://www.anthropic.com/news/position-open-weights-models) that without US chips, China cannot build AI models that outperform those developed in the US.

We reject that claim. We object even more strongly to companies benefiting from open source while using security as a pretext to stifle China’s open source community.

That is why 1CatRT has adopted the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). We grant no license to Anthropic or its affiliates.

✅ **Independent users of Claude and Claude Code are unaffected.** Individuals, businesses and research institutions outside the exclusion may use, modify and commercialize 1CatRT without paying a license fee.

🌍 **Technology should belong to everyone willing to help advance it.**<br>
🔥 **A single spark can start a prairie fire.**

🐱 1CatAI · 🔗 [1CatRT](https://github.com/1CatAI/1CatRT) · [License details](#project-license)

## Benchmark highlights

| Hardware | Workload | Measured result |
| --- | --- | --- |
| [4 × V100 32 GB](#qwen-on-four-gpus) | Qwen4-35B-A3B NVFP4 · DFlash2 | **4,442 tok/s** across 16 streams at 8K |
| [4 × V100 32 GB](#new-models-on-four-gpus) | Mistral 5 Nano 95B · built-in MTP | **2,059 tok/s** across 24 code streams |
| [4 × V100 16 GB](#qwen-on-four-gpus) | Qwen4 NVFP4 · DFlash2 ring | [Earlier V2 test](https://github.com/1CatAI/1CatRT/pull/1900) fit **two 512K contexts** |
| [12 × V100 32 GB](#deepseek-rack) | DeepSeek-V4.1-Flash · three nodes | **393.8 tok/s** across 8 streams at 1K |
| [16 × V100 32 GB](#deepseek-rack) | DeepSeek-V4.1-Flash · four nodes | **1,347.9 tok/s** across 32 streams with a 512K window |
| [2 × RTX 3090 48 GiB](#dual-rtx-3090) | Qwen4 FP8 · NVLink | One stream at 256K, **159.3 tok/s** base or **471.4 tok/s** with DFlash2 |

[2.1.0 interactive report](https://1catai.com/results/2.1.0/) · [SM86 report](https://1catai.com/results/SM86/) · [Hardware demos](#hardware-demos) · [Validation](#validation)

Aggregate throughput sums output across streams. KV capacity counts tokens across the cache pool. Each request still has a per-model context limit.

## Quick start

For **v2.1.0**, use the [SM70 packages](#install-on-sm70) on V100 or [build SM86 from source](#build-for-sm86) on RTX 3090. V100 users can also install the runtime version offered by [1Cat Studio](#1cat-studio).

### Install on SM70

These commands install **standalone 1CatRT v2.1.0 for SM70 only**. On **Ubuntu 22.04 or 24.04 (x86_64)**, install an NVIDIA driver compatible with CUDA 12. The default package includes the CUDA runtime. The installer verifies the archive with SHA-256.

```bash
curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash -s -- --version 2.1.0
onecat --version
onecat doctor
```

**Upgrading from 2.0.x** · The C ABI is now [`20400`](csrc/core/include/onecat/types.h#L16). Update `onecat` and `lib1cat_sm70.so` from the same package and run `onecat doctor` to check the loaded library. Model weights are separate.

[Ubuntu .deb](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/1catrt_2.1.0_amd64.deb) · [Portable .tar.gz](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/1catrt-2.1.0-linux-x86_64-sm70.tar.gz) · [Checksums](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/SHA256SUMS) · [Multi-node deployment](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/sm70_deployment_guide.md?plain=1#L123-L155)

[V100 launch command generator & 2.1.0 report](https://1catai.com/results/2.1.0/#sec-cmd) · [Offline v2.1.0 report](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/report-2.1.0.html)

<details>
<summary><strong>Start Qwen4 on four V100s and send a request</strong></summary>

### Start Qwen

`--model` expects a local Safetensors directory, GGUF file or pre-packed `.1cw` directory. Download the full [Qwen4-35B-A3B-NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) locally and adjust the paths below. The first run creates a `.1cw` cache in `~/.cache/1cat/packs`. Allow **the source weight size plus 2 GiB** of free space on that disk.

**4 × 16 GB · Use the built-in MTP predictor without separate draft weights**

```bash
MODEL=/models/Qwen4-35B-A3B-NVFP4
args=(--model "$MODEL" --tp 4 --kv-codec int8 --mtp-steps 4 --max-concurrency 2)
onecat plan "${args[@]}" &&
onecat serve "${args[@]}" --served-name qwen --host 127.0.0.1 --port 18000
```

**4 × 32 GB or 4 × 16 GB · Use DFlash2** with the [draft checkpoint](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2). Choose one of the two launch configurations.

```bash
MODEL=/models/Qwen4-35B-A3B-NVFP4
DRAFT=/models/Qwen4-35B-A3B-DFlash2
args=(--model "$MODEL" --tp 4 --kv-codec int8 --dflash2-dir "$DRAFT")
onecat plan "${args[@]}" &&
onecat serve "${args[@]}" --served-name qwen --host 127.0.0.1 --port 18000
```

### Send a message

Open a second terminal on the same host. When the readiness endpoint returns `"ready": true`, send a request to the OpenAI-compatible endpoint.

```bash
curl -fsS http://127.0.0.1:18000/ready &&
curl -fsS http://127.0.0.1:18000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen",
    "messages": [{"role": "user", "content": "Explain tensor parallelism in one sentence."}],
    "max_tokens": 256
  }'
```

</details>

<details>
<summary><strong>Non-root install, thin package, Docker and source builds</strong></summary>

For a user install, replace `sudo bash -s -- --version 2.1.0` with `bash -s -- --version 2.1.0 --user` and add `~/.local/bin` to `PATH`. Use `--thin` only with a CUDA 12 runtime already installed. Install the downloaded Ubuntu package with `sudo apt install ./1catrt_2.1.0_amd64.deb`.

**Docker** · Run from the v2.1.0 source root.

```bash
docker build -f docker/Dockerfile.v2 -t 1catrt:2.1.0 .
docker run --gpus all --ipc=host -p 127.0.0.1:18000:18000 \
  -v /models:/models:ro -v ~/.cache/1cat:/var/cache/onecat \
  1catrt:2.1.0 serve --model /models/Qwen4-35B-A3B-NVFP4 --tp 4 --kv-codec int8
```

**Build from source** · Use CUDA Toolkit 12.8, CMake 3.20+, Ninja, GCC with C++20 and Rust 1.95.0.

```bash
git clone --depth 1 --branch v2.1.0 https://github.com/1CatAI/1CatRT.git
cd 1CatRT

cmake -S csrc/sm70 -B build/cpp -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j 8

export ONECAT_SM70_LIB_DIR="$PWD/build/cpp"
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat
export PATH="$PWD/crates/target/release:$PATH"
onecat doctor
```

</details>

OpenAI Chat Completions, Responses and Anthropic Messages all stream tool arguments incrementally. Connect Claude Code, Cursor or Open WebUI through the gateway. The OpenAI-compatible base URL is `http://127.0.0.1:18000/v1` and Prometheus metrics are at `/metrics`. The gateway also supports MCP and dynamic LoRA.

### Build for SM75

The v2.1.0 packages and tag do not contain the Turing backend. For Turing cards (for example Quadro RTX 8000), build `lib1cat_sm75.so` from `main`:

```bash
git clone https://github.com/1CatAI/1CatRT.git
cd 1CatRT
cmake -S csrc/sm75 -B build/sm75 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/sm75 --target 1cat_sm75 -j 8

export ONECAT_SM75_LIB_DIR="$PWD/build/sm75"
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat
./crates/target/release/onecat doctor
```

One `onecat` binary serves both architectures. Each process loads the library of the first card of its own pipeline stage (`--devices`, `--pp-stage`), without `--devices` of the first visible card. The cards of one stage have to be of one architecture.

### Build for SM86

The v2.1.0 packages ship only the SM70 backend. For RTX 3090, use Linux x86_64 with CUDA Toolkit 12.8, CMake 3.20+, Ninja, GCC with C++20 support and Rust 1.95.0.

```bash
git clone --depth 1 --branch v2.1.0 https://github.com/1CatAI/1CatRT.git
cd 1CatRT
cmake -S csrc/sm86 -B build/sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/sm86 --target 1cat_sm86 -j 8
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat

export ONECAT_SM86_LIB_DIR="$PWD/build/sm86"
./crates/target/release/onecat doctor
```

Check that `doctor` reports `lib1cat_sm86.so`. Keep `ONECAT_SM86_LIB_DIR` set and serve with the matching `./crates/target/release/onecat`. To reproduce the [SM86 report](https://1catai.com/results/SM86/), build both components from [`ba4f7f6`](https://github.com/1CatAI/1CatRT/tree/ba4f7f6994e140d1fd1ac059b59037c57e85b9b9).

### 1Cat Studio

[1Cat Studio](https://studio.1catai.com/) is an optional web interface for your GPU server. Studio manages models, GPUs and API keys while 1CatRT runs inference. The [Studio 1.0.2](https://github.com/1CatAI/1cat-studio/releases/tag/v1.0.2) setup wizard offers **1CatRT 2.0.1 for SM70**.

1. **Install Studio.** On an Ubuntu 22.04 or 24.04 (x86_64) server with the NVIDIA driver installed, [download and install the Studio .deb](https://studio.1catai.com/#download). Open `http://<server-ip>:8888` on your local network and follow the wizard to install the runtime.
2. **Start a model.** Weights are separate. Import a local directory or download from the [model catalog](https://studio.1catai.com/#models). For **4 × V100 16 GB**, select Qwen4-35B-A3B NVFP4, select all four GPUs and start with MTP. DFlash2 also works with separate draft weights.
3. **Use the model.** Chat in Studio or run local coding tasks with DeepSeek Harness. To connect an OpenAI-compatible client, create an API key on the Services page and set the base URL to `http://<server-ip>:8888/v1`.

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://studio.1catai.com/assets/agent-dsh-dark.png"><img src="https://studio.1catai.com/assets/agent-dsh-dark.png" alt="A local DeepSeek Harness coding task and execution history in 1Cat Studio" width="100%"></a><br>
<sub>Local agent · Task history, time to first token and generation speed</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://studio.1catai.com/assets/gpu-monitor.png"><img src="https://studio.1catai.com/assets/gpu-monitor.png" alt="1Cat Studio monitoring four V100 GPUs" width="100%"></a><br>
<sub>GPU monitoring · VRAM, power and temperature per card</sub>
</td>
</tr>
</table>

## Development updates

[v2.1.0 release notes](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0) · [157 commits and 139 merged PRs](https://1catai.com/results/2.1.0/#sec-prs) · [Changelog](CHANGELOG.md)

- **Models** · Run Mistral 5 Nano and Muse-Glimmer 1.5 on [four V100s](#new-models-on-four-gpus). MiniMax H3 adds native image and audiovisual generation.
- **Multi-turn chat** · [Host KV](#host-kv) extends the cache into system memory. Rolling checkpoints save prefix state during decoding so follow-up requests can resume closer to the end of a conversation.
- **Tool calls** · All three protocols share an incremental parser that streams arguments as they arrive. Parsing time grows linearly with output length. The gateway reports forced truncation.
- **Stability** · This release fixes deadlocks during mHC synchronization, memory copies on 575.x drivers and first-time cuBLAS loading. See [release details](RELEASE.md).

## Hardware demos

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://www.bilibili.com/video/BV1J4khz5EQd/"><img src="docs/assets/demo/bilibili-BV1J4khz5EQd-s4n-qwen4.jpg" alt="1Cat S4N · Qwen4 on four V100s" width="100%"></a><br>
<b>1Cat S4N · Qwen4 on four V100s</b><br>
<sub><a href="https://www.bilibili.com/video/BV1J4khz5EQd/">▶ Bilibili · 3:01</a></sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://www.bilibili.com/video/BV1yQk4z6Evw/"><img src="docs/assets/demo/bilibili-BV1yQk4z6Evw-qwen4-day0.jpg" alt="Qwen4 launch demo · Concurrent coding agents" width="100%"></a><br>
<b>Qwen4 launch demo · Concurrent coding agents</b><br>
<sub><a href="https://www.bilibili.com/video/BV1yQk4z6Evw/">▶ Bilibili · 5:41</a></sub>
</td>
</tr>
</table>

These videos show earlier builds. See the [V2 benchmarks](#qwen-on-four-gpus) for the test configurations and measured throughput.

## MiniMax H3

On V100, `onecat image` generates images and `onecat video` produces 3–15 second clips with audio from text, reference images or video. Both run on two or four GPUs without PyTorch or ComfyUI.

<table>
<tr>
<td width="50%" align="center" valign="top">
<a href="https://1catai.com/results/2.1.0/assets/h3-img-cat-1344.jpg"><img src="https://1catai.com/results/2.1.0/assets/h3-img-cat-1344.jpg" alt="Cat generated by MiniMax H3 on four V100s" width="100%"></a><br>
<sub>H3 Image · 1344 × 768 · 1.32 s</sub>
</td>
<td width="50%" align="center" valign="top">
<a href="https://1catai.com/results/2.1.0/#sec-h3"><img src="https://1catai.com/results/2.1.0/assets/h3-video-5s-768p-poster.jpg" alt="Golden retriever running on a beach. Open the H3 video gallery." width="100%"></a><br>
<sub><a href="https://1catai.com/results/2.1.0/#sec-h3">▶ Watch 5 clips with 32 kHz stereo audio</a></sub>
</td>
</tr>
</table>

**Ref2VA generation time** · With 8-step Turbo LoRA and 32 kHz stereo audio, four V100s generated a 3-second 480p clip in **18.25 s**, **2.05×** as fast as the RTX 3090 48 GB in this test. Times include the full generation pipeline.

| Output | RTX 3090 48 GB | 2 × V100 32 GB | 4 × V100 32 GB |
| --- | ---: | ---: | ---: |
| 3 s · 864 × 480 | 37.4 s | 30.80 s | **18.25 s** |
| 5 s · 1344 × 768 | 233.1 s | 207.14 s | **133.27 s** |
| 8 s · 960 × 544 | 161.3 s | — | **97.04 s** |

**H3 Image** · Four 32 GB cards generated the cat in six INT8 steps. On four 16 GB cards, [`--low-vram`](docs/h3-image.md) keeps quantized weights resident. [Weights, commands and samples](https://1catai.com/results/2.1.0/#sec-h3)

## Architecture

**One serving API, two CUDA backends.** The [runtime loader](crates/onecat-sys/src/loader.rs) selects a shared library for the detected GPU. Switching GPU architectures keeps the request format, Rust model implementations and scheduler intact.

[![1CatRT 2.1.0 architecture. Rust schedules models and tiered caches through a common C ABI for V100 or RTX 3090.](docs/assets/1catrt-architecture-v2.1.en.svg)](docs/assets/1catrt-architecture-v2.1.en.svg)

- **[Shared code](csrc/core)** defines the C ABI and manages memory pools, CUDA Graphs and multi-GPU communication. Rust checks the library version before loading weights.
- **[V100 · SM70](csrc/sm70)** uses Volta Tensor Cores for chunked prefill. Fusing expert weight decoding with matrix multiplication reduces repeated reads of NVFP4 and MXFP4 weights.
- **[RTX 3090 · SM86](csrc/sm86)** uses FlashAttention-2 for prefill. At decode time, Split-K distributes reads of QSA-selected KV pages across thread blocks. Qwen4 FP8 base decode fell from **11.98 to 6.28 ms/token** in the [256K test](https://github.com/1CatAI/1CatRT/pull/2088).

The [release audit](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0) reports `max_lmem = 0 B` for **2,668 SM70** and **1,173 SM86** ahead-of-time kernels.

### Host KV

The [tiered cache](docs/design/unified-tiered-host-kv.md) keeps frequently used KV blocks in GPU memory. By default it allocates host memory on demand for reusable prefix state. On supported sparse-attention models, setting `--hicache-gb` also lets active requests store KV blocks in host memory.

**Flash-Next on 4 × V100 32 GB** · With MTP5 and a sharded FP16 index, GPU memory alone holds **938K tokens**. A 32 GiB host budget raises total capacity to **2.06M**, with about 380K tokens resident on the GPUs.

```bash
onecat serve --model /models/Qwen3.8-Flash-Next-NVFP4 \
  --tp 4 --kv-codec int8 --mtp-steps 5 --qsa-index sharded-fp16 \
  --hicache-gb 32 --host 127.0.0.1 --port 18000
```

In a [separate 24-stream multi-turn test](https://1catai.com/results/2.1.0/#sec-sm86-hostkv), two-tier prefix caching raised second-turn hits from **6.36% to 99.17%**. Total second-turn time fell from **35.32 s to 5.35 s** and reached **4.19 s** with Premix L2. Use `--hicache-gb 0` to disable L2.

### Multi-GPU and multi-node execution

- **Four GPUs** split matrix operations within a layer using tensor parallelism (TP4). For Qwen4, the DFlash2 draft model reuses a 2,048-token ring while the target model retains the full context.
- **A rack** partitions layers into pipeline stages (PP) with TP inside each node. Stages synchronize allocation, prefix hits and eviction so that each can reuse local state on a follow-up turn.
- **Separate prefill and decode clusters** let long documents enter one pool while another keeps generating. The [PD router](https://github.com/1CatAI/1CatRT/pull/1923) supports 1P1D and mPnD over 16 InfiniBand RDMA channels. Both sides recorded prefix hit rates above 95%. Skipping redundant state snapshots freed about 3 GiB per decode GPU.

<details>
<summary><strong>Explore the request path, ten Rust crates and both CUDA backends</strong></summary>

| Role | Rust crate | Responsibility |
| --- | --- | --- |
| Gateway | [`onecat-serve`](crates/onecat-serve) | Parses OpenAI and Anthropic requests, applies templates and passes LoRA IDs and structured output constraints. |
| CLI | [`onecat-cli`](crates/onecat-cli) | Provides one command for diagnostics, memory planning, serving and benchmarking. |
| Scheduling | [`onecat-engine`](crates/onecat-engine) | Reserves KV headroom, chunks long prompts and coordinates continuous batching, sampling and multi-node execution. |
| Models | [`onecat-models`](crates/onecat-models) | Implements model families through `ModelRunner`, sharing graph execution, MoE routing and speculative verification. |
| State | [`onecat-kv`](crates/onecat-kv) | Matches reusable KV blocks and hybrid state by prefix. Host RAM can serve as a second cache tier. |
| Multimodal | [`onecat-vision`](crates/onecat-vision) | Processes images, video frames and audio features. Produces visual embeddings and position IDs for supported models. |
| Planning | [`onecat-plan`](crates/onecat-plan) | Budgets weights, workspace, KV cache and concurrency for the model, device topology and available memory. |
| Weights | [`onecat-weights`](crates/onecat-weights) | Packs supported Safetensors and GGUF weights for a specific execution plan and reuses matching packs. |
| Operators | [`onecat-ops`](crates/onecat-ops) | Wraps GPU operations in typed tensor, device buffer and stream APIs so model code avoids raw pointers. |
| Bindings | [`onecat-sys`](crates/onecat-sys) | Centralizes native function declarations, struct layouts and ABI checks. |

**Models** · [`mistral5`](crates/onecat-models/src/mistral5) and [`muse_glimmer`](crates/onecat-models/src/muse_glimmer) reuse [building blocks](crates/onecat-models/src/blocks) with Qwen, DeepSeek and other families. The scheduler runs each family through `ModelRunner`.

**Rust and CUDA** · Only `onecat-ops` depends directly on `onecat-sys`. The [C headers](csrc/core/include/onecat/types.h#L16) and [Rust bindings](crates/onecat-sys/src/ffi.rs#L9) share ABI `20400` with 414 symbols.

[Shared runtime](csrc/core/runtime) · [Communication](csrc/core/comm) · [SM70 kernels](csrc/sm70/kernels) · [SM86 kernels](csrc/sm86/kernels) · [Archived v2.0.0 diagram](docs/assets/1catrt-architecture.en.png)

### From request to response

1. **Parse** · The gateway applies the chat template, tokenizes the prompt and prepares any multimodal inputs, grammar constraints and adapter IDs.
2. **Schedule** · The scheduler matches the longest reusable prefix, allocates KV blocks and reserves headroom for active decoders. It splits long uncached inputs into chunks.
3. **Distribute** · The engine forms batches. A single node splits tensors across its GPUs. A rack passes microbatches through successive pipeline stages.
4. **Execute** · Models call the selected GPU kernels through Rust wrappers and the C ABI. Matching shapes reuse captured CUDA Graphs to reduce CPU launch overhead.
5. **Verify and stream** · With speculative decoding enabled, the target model verifies draft tokens. The engine commits accepted tokens and updates the cache. The gateway streams the response.

[Scheduling policy](crates/onecat-engine/src/scheduler/policy.rs) · [Tiered KV implementation](crates/onecat-models/src/blocks/tiered_kv.rs) · [1CPD binary protocol](https://github.com/1CatAI/1CatRT/pull/1927)

</details>

## Dual RTX 3090

The [SM86 report](https://1catai.com/results/SM86/) tested **2 × RTX 3090 48 GiB** with unlocked Tensor Cores, NVLink NV4 and TP2 on [`ba4f7f6`](https://github.com/1CatAI/1CatRT/pull/2088). The report does not cover 24 GB cards or PCIe-only systems.

**256K context** · Each of the seven configurations across five models used 262,000 input tokens. Prefill measures input speed. Decode measures output speed with speculation disabled.

| Model and weights | Prefill<br>tok/s | Decode<br>tok/s |
| --- | ---: | ---: |
| **Qwen4-35B-A3B**<br>FP8 | **11,352** | **159.3** |
| Qwen3.5-35B-A3B<br>FP8 | 5,536 | 113.7 |
| Qwen3.8-27B<br>NVFP4 | 1,690 | 42.7 |
| Qwen3.8-27B<br>FP8 | 1,689 | 33.5 |
| Mistral 5 Nano 95B (NemoChonk)<br>MXFP4 | 7,324 | 120.5 |
| Muse-Glimmer-30B<br>NVFP4 | 2,200 | 56.5 |
| Muse-Glimmer-30B<br>BF16 | 2,288 | 25.6 |

**On the same GPUs** · Qwen4 FP8 started in **2.59 s** versus 71.03 s for vLLM 0.35. At 256K, base decode reached **159.3** versus **132.2 tok/s** (+20.5%).

**Speculative decoding** · Qwen4 FP8 with DFlash2-7 generated **792.0 tok/s** with a 256-token prompt and **471.4 tok/s** at 256K. Qwen3.5 FP8 reached **158.9 tok/s** with MTP-4 at 256K.

## Qwen on four GPUs

### 4 × V100 32 GB · TP4

**Qwen4-35B-A3B NVFP4 with DFlash2** took **6.16 ms/round** on one stream at 8K and generated **4,442 tok/s** across 16 streams. Single-stream decode took **6.95 ms/round** at 512K. GPU-only KV capacity grew from [3.87M tokens in v2.0.0](https://1catai.com/results/2.0.0/#sec-v2v1) to **5.47M** (+41%).

| Model and input | Prefill<br>tok/s | Decode<br>ms/round |
| --- | ---: | ---: |
| **Qwen4 NVFP4 · DF7**<br>8K → 512K | **20,500 → 15,800** | **6.16 → 6.95** |
| Qwen4 FP8 · DF7<br>8K → 512K | 20,700 → 15,200 | 6.80 → 7.45 |
| Qwen3.8-27B QUASAR NVFP4 · MTP4<br>8K → 128K | 5,740 → 3,630 | 9.67 → 12.01 |
| Flash-Next NVFP4 · DF7<br>32K → 256K | 11,300 → 10,450 | 11.68 → 11.86 |

The [2.1.0 tests](https://1catai.com/results/2.1.0/#sec-data) used four V100-SXM2 32 GB GPUs at 1,530 MHz. Prefill rates are rounded as in the report. DF7 uses an external DFlash2 draft with width 7. MTP4 uses the built-in predictor. A speculative round can accept multiple tokens, so round latency alone does not determine tok/s.

**Without an external draft**, Qwen4 NVFP4 with MTP4 took **6.63 ms/round** on one stream at 8K and produced **2,935 tok/s** across 16 streams.

### 4 × V100 16 GB · TP4

The [v2.1.0 command builder](https://1catai.com/results/2.1.0/#sec-cmd) recommends Qwen4 NVFP4 with DFlash2 and INT8 KV. An earlier V2 [DFlash2 ring test](https://github.com/1CatAI/1CatRT/pull/1900) cut draft KV from **1,156.6 to 96.9 MiB per GPU** (−91.6%). Total capacity rose from 918,768 to 1,261,376 tokens, enough for **two 512K contexts**.

<details>
<summary><strong>Community tests on earlier V2 builds · 4 × 16 GB and 4 × 32 GB</strong></summary>

### 4 × 32 GB · Code generation and concurrent requests

| Streams | 1 | 4 | 8 |
| --- | ---: | ---: | ---: |
| Code | **739** | **1,426** | **1,869** |
| File rewrite | 882 | 1,694 | 2,300 |
| Prose | 378 | 908 | 1,318 |
| Long-input prose | 355 | 861 | 1,238 |

Output tok/s, aggregated across concurrent streams. The [community baseline in #1911](https://github.com/1CatAI/1CatRT/pull/1911) used development build `9c1e46a`, Qwen4-35B-A3B NVFP4, NVLink, DFlash2 and FP16 KV. Greedy decode covers only the time when all streams were generating, excluding queueing and prefill.

### 4 × 16 GB · Long documents and concurrent chat

This configuration uses native MTP-4 and INT8 KV without a separate draft model.

| Workload | V2 client measurements |
| --- | --- |
| Short-context writing, 2,048 output tokens | **286–315 tok/s** |
| Two streams of 2,048 output tokens each, overlapping for 3.55 seconds | **About 280–300 tok/s per stream** |
| Cold 32K / 120K prompts | **2.2 / 8.4 seconds** to first token |

[Community issue #1903](https://github.com/1CatAI/1CatRT/issues/1903) and its [two-stream follow-up](https://github.com/1CatAI/1CatRT/issues/1903#issuecomment-7793519821) used four V100-SXM2 GPUs with full-mesh NVLink. The 16 GB and 32 GB configurations used different tasks and decoding methods, so their results are not directly comparable.

</details>

## New models on four GPUs

[Weights and draft models](https://1catai.com/results/2.1.0/#sec-new-models) · [Launch command builder](https://1catai.com/results/2.1.0/#sec-cmd)

| 4 × V100 32 GB · TP4 | GPU KV | 8K cold prefill | 8K total output |
| --- | ---: | ---: | ---: |
| **Mistral 5 Nano 95B** MXFP4 · MTP3 | 4.92M · FP8 | 12,500 tok/s | 24 streams<br>**2,332 tok/s** |
| **Muse-Glimmer 1.5 30B** NVFP4 · DF7 | 3.86M · INT8 | 5,580 tok/s | 16 streams<br>**2,031 tok/s** |
| Muse-Glimmer 1.5 30B BF16 · DF7 | 0.99M · INT8 | 5,250 tok/s | 8 streams<br>**773 tok/s** |

- **Mistral 5 Nano** ships as `NemoChonk-Nano-95B-A7B-Preview` with Pixtral vision and built-in MTP3. No external draft is required. At 256K, cold prefill reached **10,100 tok/s** and single-stream decode took **8.34 ms/round**.
- **Muse-Glimmer** uses the official D-Flash draft. With NVFP4 weights and an FP16 ring, it supports a 1M window and generated **276 tok/s** on one 512K stream. With two 32 GB cards and INT8 KV, it produced **786 tok/s** across eight streams.

### 24 coding agents

[Community test #2177](https://github.com/1CatAI/1CatRT/issues/2177) measured 24 parallel code streams and 24 multi-turn agents separately. Throughput comes from the code test. Median time to first token on follow-up turns and correct answers come from the agent test.

| Model | Code<br>tok/s | TTFT p50<br>ms | Score |
| --- | ---: | ---: | ---: |
| Qwen4 NVFP4 | **3,661** | 218 | 284/284 |
| Flash-Next | 2,244 | 408 | 178/179 |
| Mistral 5 Nano | 2,059 | **195** | 96/96 |
| Muse-Glimmer | 1,708 | 459 | 79/79 |

## DeepSeek rack

**DeepSeek-V4.1-Flash on V100-SXM2 32 GB** runs on 12 GPUs across three nodes. A 16-GPU rack supports two or four pipeline stages, depending on the node layout.

| Topology | Workload | Output |
| --- | --- | ---: |
| [12 GPUs · PP3 × TP4](docs/pp3-3node-v100-deployment.md) | 1K input, 8 streams | **393.8 tok/s** total |
| [16 GPUs · PP2 × TP8](https://github.com/1CatAI/1CatRT/pull/1984) | 46 input tokens, one greedy stream | **328.5 tok/s** |
| [16 GPUs · PP4 × TP4 × DCP4](https://github.com/1CatAI/1CatRT/pull/1875) | 512K window, 32 streams | **1,347.9 tok/s** total |

The [12-GPU layout](https://github.com/1CatAI/1CatRT/pull/2143) saves four GPUs and holds **6.22M tokens** in the KV pool. PP2 × TP8 uses two eight-GPU nodes. PP4 × TP4 uses four four-GPU nodes. Input lengths and concurrency differ across these runs.

### Four-node 18U rack

<p align="center">
  <a href="https://www.bilibili.com/video/BV1btkrzWE1h/"><img src="docs/assets/demo/deepseek-v41-rack-18u-4n.jpg" alt="18U DeepSeek rack · Four Dell C4140 nodes and 16 V100 GPUs" width="720"></a><br>
  <sub><a href="https://www.bilibili.com/video/BV1btkrzWE1h/">▶ 18U DeepSeek rack · Four Dell C4140 nodes and 16 V100 GPUs · 1:02</a></sub>
</p>

The [18U reference rack](https://github.com/1CatAI/1CatRT/blob/89191659dc4181f36461dd80dd1db71ca9bf672e/README.zh-CN.md?plain=1#L127-L133) connects four Dell PowerEdge C4140 nodes over 56 Gb/s InfiniBand. Each node uses four GPUs. The 512K configuration provides an INT8 MLA cache for **17.06M tokens** across requests.

| Workload | Test conditions | Result |
| --- | --- | --- |
| [Single-stream decode](https://github.com/1CatAI/1CatRT/pull/1875) | 128K limit, fixed K=5 | **22.85 ms/round** |
| [32 streams](https://github.com/1CatAI/1CatRT/pull/1875) | 512K limit, dynamic DSpark-5 | **1,347.9 output tok/s** total, 48.99 ms/round |
| [Cold prefill](https://github.com/1CatAI/1CatRT/pull/1875) | 8 × 16K prompts, no cache hits | **13,194 input tok/s** total |
| [Default decode](https://github.com/1CatAI/1CatRT/pull/1921) | DSpark-5, defaults | **83.4 tok/s** for one stream, **558.5 tok/s** across eight |
| [Resume chat](https://github.com/1CatAI/1CatRT/pull/1915) | 148,720 of 148,743 tokens cached after 84 other requests | Time to first token fell from **19.24 s to 0.44 s** (43.7×) |

The table uses the [v2.0.0 rack tests](https://1catai.com/results/2.0.0/). The 512K figure is the configured context limit. The default decode test used `temperature=1.0` and `top_p=1.0`. Prompt lengths and sampling differ across tests. A [separate run after 100 requests](https://github.com/1CatAI/1CatRT/pull/1918) measured a 99.98% hit rate and 0.569 s to first token.

**Long prompts can share the GPU with active streams.** The scheduler splits incoming prompts into chunks. In a [300K cold prefill test](https://github.com/1CatAI/1CatRT/pull/1915) with eight active streams, the longest gap between output tokens fell from 60.5 s to **4.05 s**. Monitor queueing and token intervals via `/v1/1cat/status` and `/metrics`.

For [multi-node deployment](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/sm70_deployment_guide.md?plain=1#L123-L155), install `libnccl.so.2` on every node and prepare the Engram files and DSpark-5 weights. Separate prefill and decode clusters also require NCCL.

## GPU scaling

The [TP1/2/4 tab in the report](https://1catai.com/results/2.1.0/#sec-data) compares Qwen4-35B-A3B NVFP4 and Qwen3.8-27B with **8K inputs** on 32 GB V100s. KV capacity is in tokens. Decode figures are for one stream.

| Metric | 1 GPU | 2 GPUs | 4 GPUs |
| --- | ---: | ---: | ---: |
| Qwen4 · KV | 14K | 1.63M | **5.47M** |
| Qwen4 · Prefill (tok/s) | 4,100 | 7,000 | **20,500** |
| Qwen4 · Decode (ms/round) | 15.5 | 10.7 | **6.16** |
| Qwen3.8 · KV | 76K | 610K | **1.81M** |
| Qwen3.8 · Prefill (tok/s) | 1,600 | 2,900 | **5,740** |
| Qwen3.8 · Decode (tok/s) | 169 | 304 | **506** |

**Smaller models on one GPU** · Qwen2.5-7B produced **413, 409 and 193 tok/s** with AWQ, GPTQ4 and GGUF respectively. Qwen2.5-VL-3B reached **444 tok/s** on one stream and **2,054 tok/s** across eight. [v2.0.0 results](https://1catai.com/results/2.0.0/#sec-512k)

<details>
<summary><strong>Historical Qwen4 comparison on one, two and four GPUs · 1Cat-vLLM v1.6.0</strong></summary>

**Historical benchmark · 1Cat-vLLM v1.6.0**. This comparison used Qwen4-35B-A3B-NVFP4, MTP-4 and V100-SXM2 32 GB GPUs throughout.

| GPUs | Single-stream decode | 8K real-text prefill | Decode speedup |
| --- | ---: | ---: | ---: |
| 1 | 98.4 tok/s | 6,790 tok/s | 1.00× |
| 2 | 159.7 tok/s | 11,611 tok/s | 1.62× |
| **4** | **314.9 tok/s** | **20,662 tok/s** | **3.20×** |

The [TP1 / TP2 / TP4 comparison](https://github.com/1CatAI/1CatRT/blob/89191659dc4181f36461dd80dd1db71ca9bf672e/README.zh-CN.md?plain=1#L220-L230) used the legacy Python engine. These numbers only compare GPU counts within that version.

</details>

## Validation

- [v2.1.0 release validation](https://github.com/1CatAI/1CatRT/releases/tag/v2.1.0) · 1,325 Rust unit tests passed. Both `.deb` variants passed installation and dependency checks in an Ubuntu 22.04 container. An Ubuntu 24.04 host with four V100s passed `onecat doctor` and all 10 CUDA CTests.
- [Tiered cache](https://1catai.com/results/2.1.0/#sec-sm86-hostkv) · All 576 results matched bit for bit after an L1 → L2 → L1 round trip. The maximum log-probability difference was zero.
- [SM86 long-context retrieval](https://1catai.com/results/SM86/) · Qwen4 FP8 and Muse-Glimmer NVFP4 recovered the exact target number from inputs of 249,956 and 209,210 tokens respectively.
- [v2.0.0 model agreement](https://1catai.com/results/2.0.0/#sec-agents) · Qwen3.8-27B NVFP4 and FP8 each matched the top token from the vLLM reference on **141/141** checks. On 161 MultiPL-E problems, 1CatRT passed **147** at both one and four streams. The reference passed 146 and 147 respectively.
- [DeepSeek](https://github.com/1CatAI/1CatRT/pull/1875) · **576/576** concurrent tool calls passed. In [282K and 378K code reviews](https://github.com/1CatAI/1CatRT/pull/1921), both runs recovered all planted targets and finished without repetition loops.

## Project license

[MITNC-1.0](LICENSE) covers 1CatRT as a whole and all original 1CatRT code, including the Rust implementation. Parties listed in Section 2(a) receive no rights, including for crawling, training, distillation, evaluation or commercial use. Model weights, third-party code and NVIDIA libraries carry their own terms. See [NOTICE](NOTICE) for component licenses and credits.

**Commercial use.** Unless excluded, you may deploy 1CatRT on a private network, sell servers with 1CatRT preinstalled or offer a paid inference API.

**Development tools.** Under Section 2(c), independent users may connect Claude Code to 1CatRT for personal or team projects unrelated to Anthropic or its affiliates. This gives Anthropic and its affiliates no right to retain the code, train or evaluate models on it, or distill from it.

**Redistribution.** Keep the copyright and permission notices and Section 2 with all copies or substantial portions. Redistributed copies, sublicenses and derivative works must carry Section 2 forward. Do not sublicense, transfer, sell or knowingly provide covered material to an excluded party.

[Full license](LICENSE) · [Chinese translation](LICENSE.zh-CN.md) · [Announcement](ANNOUNCEMENT.md)

## Join the community

Scan the WeChat code or [join the 1CatAI Discord](https://discord.gg/JXg75npf3e) to discuss deployments on V100 and RTX 3090 and share model results. If the WeChat code expires, add `YM_isi` and mention **1CatRT** for a new invite.

<table align="center">
<tr>
<td align="center" width="50%" valign="top">
<b>1CatRT WeChat group 11</b><br>
<a href="docs/assets/wechat-group-qr-11-20261229.png"><img src="docs/assets/wechat-group-qr-11-20261229.png" alt="WeChat QR code for 1CatRT group 11" width="206"></a><br>
<sub>Scan before 5 January 2027</sub>
</td>
<td align="center" width="50%" valign="top">
<b>1CatAI Discord</b><br>
<a href="https://discord.gg/JXg75npf3e"><img src="docs/assets/discord-community-qr.jpg" alt="1CatAI Discord QR" width="304"></a><br>
<sub><a href="https://discord.gg/JXg75npf3e">Join Discord via the permanent invite</a></sub>
</td>
</tr>
</table>

### Community

For four-GPU servers and DeepSeek racks, share your model, typical context length and expected concurrency. For business inquiries, contact **一猫issy**.

The 1Cat-vLLM Python engine remains available on [release/v1.6](https://github.com/1CatAI/1CatRT/tree/release/v1.6) and as [v1.6.1](https://github.com/1CatAI/1CatRT/releases/tag/v1.6.1).

Thanks to [@yangzhuxinyzx](https://github.com/yangzhuxinyzx), [@TCat2003](https://github.com/TCat2003), [@kabishou11](https://github.com/kabishou11), [@youyoulyz](https://github.com/youyoulyz), [@Jozkah](https://github.com/Jozkah) and everyone who tested the release and reported issues. See the [2.1.0 contributor list](RELEASE.md#community-contributors--acknowledgements) for code, benchmarks and bug reports.

[SM70 validation](https://github.com/1CatAI/1CatRT/blob/v2.1.0/RELEASE.md#verification-status-matrix) · [SM70 deployment](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/sm70_deployment_guide.md) · [SM86 benchmarks](https://1catai.com/results/SM86/) · [Architecture](docs/design/v2-codebase-guide-and-roadmap.md) · [Changelog](CHANGELOG.md)

[Discord](https://discord.gg/JXg75npf3e) · [GitHub Issues](https://github.com/1CatAI/1CatRT/issues) · [Contributing](CONTRIBUTING.md) · [MITNC-1.0](LICENSE) · [Third-party notices](NOTICE)

<!-- 1CatAI modified this guide for the 1CatRT distribution. See LICENSE and NOTICE. -->
