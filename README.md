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
  <a href="https://github.com/1CatAI/1CatRT/releases/tag/v2.0.0"><img src="https://img.shields.io/badge/release-v2.0.0%20%28SM70%29-1a7f37?style=flat-square" alt="1CatRT · v2.0.0 · SM70"></a>
  <a href="https://1catai.com/results/2.0.0/"><img src="https://img.shields.io/badge/SM70-Tesla%20V100-3d6b0b?style=flat-square&logo=nvidia&logoColor=white" alt="SM70 · Tesla V100"></a>
  <a href="https://1catai.com/results/SM86/"><img src="https://img.shields.io/badge/SM86-RTX%203090-3d6b0b?style=flat-square&logo=nvidia&logoColor=white" alt="SM86 · RTX 3090"></a>
  <img src="https://img.shields.io/badge/CUDA-12.8-3d6b0b?style=flat-square" alt="CUDA 12.8">
  <a href="https://github.com/1CatAI/1CatRT/blob/v2.0.0/rust-toolchain.toml"><img src="https://img.shields.io/badge/Rust-2024-b7410e?style=flat-square&logo=rust&logoColor=white" alt="Rust 2024"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MITNC--1.0-b42318?style=flat-square" alt="MIT + NO CLAUDE (MITNC-1.0)"></a>
</p>

<p align="center">
  <a href="#join-the-community"><img src="https://img.shields.io/badge/WeChat-YM__isi-087a51?style=flat-square&logo=wechat&logoColor=white" alt="WeChat community"></a>
  <a href="https://discord.gg/JXg75npf3e"><img src="https://img.shields.io/badge/Discord-Join%20Community-4854c5?style=flat-square&logo=discord&logoColor=white" alt="Join the official Discord"></a>
</p>

1CatRT (formerly 1Cat-vLLM) is a native inference engine for large language models. We currently optimize for **NVIDIA Volta (SM70)** and **Ampere (SM86)**.

Both architectures share a serving API, model implementations, scheduler and KV cache manager written in Rust 2024. `onecat` loads precompiled CUDA kernels for the detected GPU architecture. Inference runs without Python, PyTorch, vLLM or Triton JIT.

- **Tesla V100 · SM70** · [1Cat Studio web UI](#1cat-studio) · [v2.0.0 CLI](#install-on-sm70) · [Four-GPU Qwen](#qwen-on-four-gpus) · [DeepSeek rack](#deepseek-rack) · [Benchmarks](https://1catai.com/results/2.0.0/)
- **RTX 3090 · SM86** · [Build from source](#build-for-sm86) · [256K on two GPUs](#dual-rtx-3090) · [Benchmarks](https://1catai.com/results/SM86/)

[Benchmark highlights](#benchmark-highlights) · [Development updates](#development-updates) · [Hardware demos](#hardware-demos) · [Architecture](#architecture) · [V100 scaling](#gpu-scaling) · [Validation](#validation) · [Community](#join-the-community)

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

| Hardware and VRAM | Measured result |
| --- | --- |
| [Qwen on four GPUs](#qwen-on-four-gpus)<br>4 × V100 32 GB | **6.40 → 7.06 ms/round** for one stream<br>Qwen4-35B-A3B NVFP4 with DFlash2 as context grows from 8K to 512K. |
| [Qwen on four GPUs](#qwen-on-four-gpus)<br>4 × V100 16 GB | **37.3% more KV capacity**<br>The Qwen4 ring buffer cuts draft KV memory per GPU by 91.6%. |
| [DeepSeek rack](#deepseek-rack)<br>16 × V100 32 GB | **1,347.9 output tok/s** across 32 streams<br>DeepSeek-V4.1-Flash on four nodes in an 18U rack with a 512K context limit. |
| [Dual RTX 3090](#dual-rtx-3090)<br>2 × 48 GiB | **471.4 output tok/s** with DFlash2-7<br>Qwen4-35B-A3B FP8 at 256K context, up from 159.3 tok/s with base decoding. |

V100 results come from the [v2.1.0 release report](https://1catai.com/results/2.1.0/) and [v2.0.0 archive](https://1catai.com/results/2.0.0/). RTX 3090 results come from the [SM86 development build](https://1catai.com/results/SM86/). A speculative round may produce several tokens, so its duration alone cannot give the output rate.

## Quick start

On **Tesla V100**, use [1Cat Studio](#1cat-studio) in a browser or [install 1CatRT v2.1.0 directly](#install-on-sm70). For **RTX 3090**, [build the SM86 backend from source](#build-for-sm86).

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

### Install on SM70

These commands install **standalone 1CatRT v2.1.0 for SM70 only**. On **Ubuntu 22.04 or 24.04 (x86_64)**, install an NVIDIA driver compatible with CUDA 12. The default package includes the CUDA runtime. The installer verifies the archive with SHA-256.

```bash
curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash -s -- --version 2.1.0
onecat --version
onecat doctor
```

With the weight cache warm, a fresh process was ready in **4.4–4.6 s** for Qwen2.5-7B on one GPU, **7.0 s** for Qwen3.8-27B on four and **9.3 s** for Qwen4-35B on four. Download the weights before first use and allow extra time for the initial pack.

[Ubuntu .deb](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/1catrt_2.1.0_amd64.deb) · [Portable .tar.gz](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/1catrt-2.1.0-linux-x86_64-sm70.tar.gz) · [Checksums](https://github.com/1CatAI/1CatRT/releases/download/v2.1.0/SHA256SUMS) · [Multi-node deployment](https://github.com/1CatAI/1CatRT/blob/v2.1.0/docs/sm70_deployment_guide.md?plain=1#L109-L138)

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

The gateway supports OpenAI Chat Completions and Responses, Anthropic Messages, tool calling, MCP, LoRA adapters and Prometheus metrics at `/metrics`. Clients include Claude Code, Cursor and Open WebUI. Point OpenAI-compatible clients at `http://127.0.0.1:18000/v1` for the example above.

### Build for SM86

To build the revision used in the [SM86 report](https://1catai.com/results/SM86/), extract the [`ba4f7f6` source archive](https://github.com/1CatAI/1CatRT/archive/ba4f7f6994e140d1fd1ac059b59037c57e85b9b9.tar.gz) and run the commands below from its root. Use Linux x86_64 with CUDA Toolkit 12.8, CMake 3.20+, Ninja, GCC with C++20 support and Rust 1.95.0.

```bash
cmake -S csrc/sm86 -B build/sm86 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/sm86 --target 1cat_sm86 -j 8
cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat

export ONECAT_SM86_LIB_DIR="$PWD/build/sm86"
./crates/target/release/onecat doctor
```

Check that `doctor` reports `lib1cat_sm86.so`. Keep using the `onecat` binary from this build with its matching backend. A system installation of v2.0.0 uses a different ABI.

## Development updates

The [2.1.0 release notes](RELEASE.md), [CHANGELOG](CHANGELOG.md), and [2.1.0 interactive report & V100 showcase](https://1catai.com/results/2.1.0/) document the `2.1.0` changes on `main` since `v2.0.0` (156+ commits).

- **SM86** · The [runtime backend loader](https://github.com/1CatAI/1CatRT/pull/2060) is on `main`. [Attention optimizations](https://github.com/1CatAI/1CatRT/pull/2088) cut 256K prefill time for Qwen4-35B-A3B FP8 on two RTX 3090s from **27.39 s to 23.08 s**.
- **Models & Multi-Node.** Adds Mistral 5 Nano (95B-A7B MXFP4 + Pixtral vision), Muse-Glimmer 1.5 (30B NVFP4/BF16 + Vision + DFlash2 + 1M FP16 SWA ring), native MiniMax H3 Image & Ref2VA audio-video on SM70, DeepSeek-V4.1 `PP2 × TP8` / `PP3`, and the orthogonal `csrc/core` + `csrc/sm70` + `csrc/sm86` plugin backend.
- **Throughput & Scheduling.** Compiled-graph DPxEP (ABI `20400`) + lockstep scheduler, TinyLFU HiCache + L1/L2 prefix state tiering, rolling decode-frontier prefix checkpoints, Mini-PD default-off (`--prefill-lane` opt-in), and +11% to +49% 24-stream decode / -37% to -98% 24-agent TTFT speedups on 4× V100.
- **Agent UX & Reliability.** Unified $O(n)$ incremental typewriter tool-call streaming across all parser dialects (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`), 575.x driver TP2 boot & cuBLAS/mHC deadlock fixes (`#2187`, `#2191`, `#2194`, `#2195`), tiered QSA DCP split alignment (`#2193`), 16 GB V100 fixed-point VRAM budgeting, PCIe P2P + CUDA-Graph unlock, and forced-shutdown stream error reporting (`#2202`).

**Keep `onecat` and `lib1cat_sm70.so` together.** The v2.0.0 release uses C ABI `20302`. `2.1.0` uses [`20400`](csrc/core/include/onecat/types.h#L16). The two pairs are incompatible.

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

## Architecture

**One serving API, with a compute backend selected for the GPU.** On `main`, the Rust scheduler batches requests and reuses cached KV blocks. Models call operators through a common C ABI. At startup, the [loader](crates/onecat-sys/src/loader.rs) detects the GPU architecture and selects the matching library.

- The [shared core](csrc/core) provides the C interface, memory pools, CUDA Graphs and multi-GPU communication. New hardware backends can reuse the model code, scheduler and gateway.
- [SM70](csrc/sm70) · `lib1cat_sm70.so` uses Volta Tensor Cores for chunked GDN prefill on V100 and decodes FP8 weights in software.
- [SM86](csrc/sm86) · `lib1cat_sm86.so` uses FlashAttention-2 for prefill. For Qwen4, QSA Split-K processes selected KV pages in parallel, cutting [256K base decode latency](https://github.com/1CatAI/1CatRT/pull/2088) from **11.98 to 6.28 ms/token**.

**The diagram below shows the SM70 backend in v2.0.0.** That release uses C ABI `20302`. All **2,127 SM70 kernels** passed the [strict PTX audit](https://github.com/1CatAI/1CatRT/releases/tag/v2.0.0) with `max_lmem = 0 B`.

[![1CatRT architecture. Ten Rust crates connect through the C ABI to the native SM70 backend. Five stages trace a request from the gateway to a streamed response.](docs/assets/1catrt-architecture.en.png)](docs/assets/1catrt-architecture.en.png)

- **Four GPUs** split each layer across the node. NVLink combines the results. A [2,048-token ring](https://github.com/1CatAI/1CatRT/blob/v2.0.0/crates/onecat-models/src/qwen4_moe/buffers.rs#L530-L557) reuses slots for the DFlash2 draft model while the main model retains its full context.
- **Four nodes** each own a range of DeepSeek layers. The first pipeline stage synchronizes block allocation, prefix hits and evictions. The other stages can reuse local state when a conversation resumes.
- **Separate prefill and decode clusters** let long documents enter one pool while another keeps generating. The [PD router](https://github.com/1CatAI/1CatRT/pull/1923) supports 1P1D and mPnD over 16 InfiniBand RDMA channels. Both sides recorded prefix hit rates above 95%. Skipping redundant state snapshots freed about 3 GiB per decode GPU.

<details>
<summary><strong>Explore v2.0.0 Rust crates, the C ABI and SM70 kernels</strong></summary>

**Rust 2024 · 10 crates · 6 model families · native SM70 backend**

```text
Startup   onecat-cli → onecat-plan / onecat-weights → onecat-engine
Request   onecat-serve → onecat-engine ↔ onecat-kv
Forward   onecat-engine → onecat-models → onecat-ops
GPU call  onecat-ops → onecat-sys → C ABI → lib1cat_sm70.so
```

Startup prepares the execution plan and weights. The arrows show runtime data flow. The table groups the crates by responsibility.

| Role | Rust crate | Responsibility |
| --- | --- | --- |
| Gateway | [`onecat-serve`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-serve) | Parses OpenAI and Anthropic requests, applies templates and passes LoRA IDs and structured output constraints. |
| CLI | [`onecat-cli`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-cli) | Provides one command for diagnostics, memory planning, serving and benchmarking. |
| Scheduling | [`onecat-engine`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-engine) | Reserves KV headroom, chunks long prompts and coordinates continuous batching, sampling and multi-node execution. |
| Models | [`onecat-models`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-models) | Implements model families through `ModelRunner`, sharing graph execution, MoE routing and speculative verification. |
| State | [`onecat-kv`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-kv) | Matches reusable KV blocks and hybrid state by prefix. Host RAM can serve as a second cache tier. |
| Multimodal | [`onecat-vision`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-vision) | Processes images, video frames and audio features. Produces visual embeddings and position IDs for supported models. |
| Planning | [`onecat-plan`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-plan) | Budgets weights, workspace, KV cache and concurrency for the model, device topology and available memory. |
| Weights | [`onecat-weights`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-weights) | Packs supported Safetensors and GGUF weights for a specific execution plan and reuses matching packs. |
| Operators | [`onecat-ops`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-ops) | Wraps GPU operations in typed tensor, device buffer and stream APIs so model code avoids raw pointers. |
| Bindings | [`onecat-sys`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-sys) | Centralizes native function declarations, struct layouts and ABI checks. |

**Shared model components** · `qwen4_moe`, `qwen35_dense`, `deepseek_v41`, `gemma4`, `llama_qwen` and `inkling2` reuse [common blocks](https://github.com/1CatAI/1CatRT/tree/v2.0.0/crates/onecat-models/src/blocks). Qwen4 combines GDN linear attention and QSA sparse attention. DeepSeek implements MLA and expert routing. The scheduler drives each family through `ModelRunner`.

**Rust and CUDA** · The crate dependency graph is acyclic. Only `onecat-ops` depends directly on `onecat-sys`. At startup the executable checks the library ABI version against the version expected by the [C headers](https://github.com/1CatAI/1CatRT/blob/v2.0.0/csrc/sm70/include/onecat/types.h#L15) and [Rust bindings](https://github.com/1CatAI/1CatRT/blob/v2.0.0/crates/onecat-sys/src/ffi.rs#L8). A mismatch stops startup before weight loading.

| `csrc/sm70/` | Responsibility |
| --- | --- |
| [`kernels/`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/csrc/sm70/kernels) | **SM70 kernels** · Matrix multiplication, attention, MoE, quantization and normalization, state space models, speculative decoding, vision and shared utilities. |
| [`comm/`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/csrc/sm70/comm) | **Communication** · NVLink for local reductions and peer transfers, NCCL over InfiniBand for inter-node activations. |
| [`runtime/`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/csrc/sm70/runtime) | **Runtime** · Device sessions, VRAM pools, pinned memory and CUDA Graph caches for repeat execution. |
| [`tests/`](https://github.com/1CatAI/1CatRT/tree/v2.0.0/csrc/sm70/tests) | **Validation** · Nine CTest targets covering ABI layout, communication, quantization, model kernels, vision and prefix numerics. |

SM70 kernels compile ahead of time. V100 handles low-precision weights with software decoding where needed. The [FP8 path](https://github.com/1CatAI/1CatRT/blob/v2.0.0/crates/onecat-plan/src/backend.rs#L134-L142) uses emulation on Volta and does not require native FP8 Tensor Cores.

[Release source 6a24bfa](https://github.com/1CatAI/1CatRT/tree/v2.0.0) · 472 Rust files contain 263,548 lines. SM70 `.cu`, `.cuh` and `.h` files contain 141,794 lines. Including C++ brings the native total to 148,646 lines across 165 files. Physical lines include tests, comments and blank lines.

[SM70 kernel measurements](https://1catai.com/results/2.0.0/#sec-klab) · HMMA884 cut GDN chunked prefill from 12.56 to 0.98 ms, a 12.83× speedup for this operator.

### From request to response

1. **Parse** · The gateway applies the chat template, tokenizes the prompt and prepares any multimodal inputs, grammar constraints and adapter IDs.
2. **Schedule** · The scheduler matches the longest reusable prefix, allocates KV blocks and reserves headroom for active decoders. It splits long uncached inputs into chunks.
3. **Distribute** · The engine forms batches. A single node splits tensors across its GPUs. A rack passes microbatches through successive pipeline stages.
4. **Execute** · Rust wrappers call SM70 kernels through the C ABI. Matching shapes can replay CUDA Graphs to reduce CPU launch overhead.
5. **Verify and stream** · With speculative decoding enabled, the target model verifies draft tokens. The engine commits accepted tokens and updates the cache. The gateway streams the response.

The [scheduler](https://github.com/1CatAI/1CatRT/blob/v2.0.0/crates/onecat-engine/src/scheduler/policy.rs#L242-L269) alternates prefill and decode according to phase budgets. UnifiedRadixCache and 2,048 prefix state slots preserve reusable state across turns. The [1CPD binary format](https://github.com/1CatAI/1CatRT/pull/1927) reduced multimodal request payloads by a factor of more than 3.5 in the reported test.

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
| NemoChonk-95B-A7B<br>MXFP4 | 7,324 | 120.5 |
| Muse-Glimmer-30B<br>NVFP4 | 2,200 | 56.5 |
| Muse-Glimmer-30B<br>BF16 | 2,288 | 25.6 |

**Speculative decoding** · Qwen4 FP8 with DFlash2-7 generated **792.0 tok/s** with a 256-token prompt and **471.4 tok/s** at 256K. Qwen3.5 FP8 reached **158.9 tok/s** with MTP-4 at 256K.

## Qwen on four GPUs

### 4 × V100 32 GB · TP4

With Qwen4-35B-A3B NVFP4 and DFlash2, increasing context from 8K to 512K added **0.66 ms per decode round**. In a separate [Rust code generation task](https://1catai.com/results/2.0.0/#sec-agents), the FP8 model generated 192 tokens in 289 ms end to end (**664 tok/s**).

| Model and context | Decode<br>ms/round ↓ | Cold prefill<br>input tok/s ↑ |
| --- | ---: | ---: |
| **Qwen4-35B-A3B NVFP4**<br>DF7 · 8K → 512K | **6.40 → 7.06** | **18,812 → 15,608** |
| **Qwen4-35B-A3B FP8**<br>DF7 · 8K → 512K | 7.00 → 7.55 | 18,250 → 15,885 |
| **Qwen3.8-27B QUASAR NVFP4**<br>MTP4 · 1K → 256K | 9.37 → 14.70 | 2,870 → 2,672 |
| **Flash-Next NVFP4**<br>DF7 · 128K → 256K | 12.01 → 12.08 | 10,117 → 9,738 |

The [release report](https://1catai.com/results/2.0.0/#sec-v2v1) shows single-stream decode time and cold input throughput at the two context lengths in each row. DF7 uses DFlash2 with seven draft tokens. MTP4 uses the model’s built-in predictor. A speculative round can emit multiple tokens, so its duration alone cannot predict output tok/s.

**v1.6.1 to v2.0.0** · With MTP4, Qwen3.8-27B at 1K went from 12.42 to **9.37 ms/round** (−24.6%). With MTP5, Flash-Next at 256K went from 16.36 to **12.80 ms/round** (−21.8%).

**Capacity and concurrency** · Qwen4 NVFP4 with INT8 KV holds **3.87M tokens** across requests. At 8K, 16 and 32 streams took 31.28 and 47.48 ms/round. The [TQ4-NC test](https://github.com/1CatAI/1CatRT/pull/1908) increased usable KV blocks over INT8 by **30.8%** on NVLink at 32 streams and **65.3%** on simulated PCIe at eight streams with the sliding ring.

### 4 × V100 16 GB · TP4

The [DFlash2 ring test](https://github.com/1CatAI/1CatRT/pull/1900) cut draft KV from **1,156.6 to 96.9 MiB per GPU** (−91.6%). Total capacity rose from 918,768 to 1,261,376 tokens, enough for **two 512K contexts**.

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

## DeepSeek rack

**DeepSeek-V4.1-Flash · 16 × V100-SXM2 32 GB · PP4 × TP4 × DCP4**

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

The 512K figure is the configured context limit. The default decode test used `temperature=1.0` and `top_p=1.0`. Prompt lengths and sampling differ across tests. A [separate run after 100 requests](https://github.com/1CatAI/1CatRT/pull/1918) measured a 99.98% hit rate and 0.569 s to first token.

**Long prompts can share the GPU with active streams.** The scheduler splits incoming prompts into chunks. In a [300K cold prefill test](https://github.com/1CatAI/1CatRT/pull/1915) with eight active streams, the longest gap between output tokens fell from 60.5 s to **4.05 s**. Monitor queueing and token intervals via `/v1/1cat/status` and `/metrics`.

For [multi-node deployment](https://github.com/1CatAI/1CatRT/blob/v2.0.0/docs/sm70_deployment_guide.md?plain=1#L109-L138), install `libnccl.so.2` on every node and prepare the Engram files and DSpark-5 weights. Separate prefill and decode clusters also require NCCL.

## GPU scaling

[Single-GPU results](https://1catai.com/results/2.0.0/#sec-512k) on a **32 GB V100** with the weight cache ready.

| Model and format | Startup | Single-stream output |
| --- | ---: | ---: |
| Qwen2.5-7B AWQ INT4 | 4.6 s | 378.5 tok/s |
| Qwen2.5-7B GPTQ INT4 | 4.4 s | 374.8 tok/s |
| Qwen2.5-7B GGUF Q4_K_M | 4.5 s | 179.1 tok/s |
| Qwen2.5-VL-3B | 4.9 s | 418.9 tok/s |

**Two GPUs** · The release report lists **104.2 tok/s** for Inkling-2 with TP2. A [preliminary Qwen4-35B-A3B FP8 run](https://github.com/1CatAI/1CatRT/issues/1879#issuecomment-7773593557) reached about **262 tok/s** on two 32 GB PCIe V100s. It used modified communication code and a short prompt.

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

- [SM86 long-context retrieval](https://1catai.com/results/SM86/) · Qwen4 FP8 and Muse-Glimmer NVFP4 recovered the exact target number from inputs of 249,956 and 209,210 tokens respectively.
- [Model agreement](https://1catai.com/results/2.0.0/#sec-agents) · Qwen3.8-27B NVFP4 and FP8 each matched the top token from the vLLM reference on **141/141** checks. On 161 MultiPL-E problems, 1CatRT passed **147** at both one and four streams. The reference passed 146 and 147 respectively.
- [DeepSeek](https://github.com/1CatAI/1CatRT/pull/1875) · **576/576** concurrent tool calls passed. In [282K and 378K code reviews](https://github.com/1CatAI/1CatRT/pull/1921), both runs recovered all planted targets and finished without repetition loops.
- [Release checks](https://github.com/1CatAI/1CatRT/releases/tag/v2.0.0) · 54 QA rounds recorded no P0 incidents. All nine SM70 CTest targets passed on Ubuntu 24.04. The 22.04 container checks covered package installation and dynamic dependencies.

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
<a href="docs/assets/wechat-group-qr-11-20261222.png"><img src="docs/assets/wechat-group-qr-11-20261222.png" alt="WeChat QR code for 1CatRT group 11" width="206"></a><br>
<sub>Scan before 29 December 2026</sub>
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

Thanks to [@yangzhuxinyzx](https://github.com/yangzhuxinyzx), [@TCat2003](https://github.com/TCat2003), [@kabishou11](https://github.com/kabishou11), [@youyoulyz](https://github.com/youyoulyz), [@Jozkah](https://github.com/Jozkah) and everyone who tested the release and reported issues.

[SM70 validation](https://github.com/1CatAI/1CatRT/blob/v2.0.0/RELEASE.md#verification-status-matrix) · [SM70 deployment](https://github.com/1CatAI/1CatRT/blob/v2.0.0/docs/sm70_deployment_guide.md) · [SM86 benchmarks](https://1catai.com/results/SM86/) · [Architecture](docs/design/v2-codebase-guide-and-roadmap.md) · [Changelog](CHANGELOG.md)

[Discord](https://discord.gg/JXg75npf3e) · [GitHub Issues](https://github.com/1CatAI/1CatRT/issues) · [Contributing](CONTRIBUTING.md) · [MITNC-1.0](LICENSE) · [Third-party notices](NOTICE)

<!-- 1CatAI modified this guide for the 1CatRT distribution. See LICENSE and NOTICE. -->
