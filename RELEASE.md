# 1CatRT 2.1.0 Release Notes

**1CatRT 2.1.0** builds on the pure-Rust 2024 + zero-PyTorch ahead-of-time (AOT) CUDA 12.8 inference engine for **NVIDIA Tesla V100 (SM70)**. It pairs a single native executable (`onecat`) with a precompiled SM70 kernel library (`lib1cat_sm70.so`, C ABI `20400`) — spanning **156+ commits since `v2.0.0`** that add new model & multimodal pipelines (**Mistral 5 Nano 95B-A7B**, **Muse-Glimmer 1.5 30B**, **MiniMax H3 Image / Ref2VA**), **DeepSeek-V4.1 `PP2×TP8` / `PP3`**, an **orthogonal `csrc/core` + `csrc/sm70` + `csrc/sm86` plugin backend**, **compiled-graph DPxEP scheduling**, **Unified Tiered Host KV & Premix L1/L2 Prefix State Tiering with TinyLFU HiCache**, **rolling decode-frontier prefix checkpoints**, **unified $O(n)$ incremental typewriter tool-call streaming**, and **+11% to +49% 24-stream decode / -37% to -98% 24-agent TTFT** speedups on 4× V100-SXM2-32GB.

- **Interactive Benchmark Report & V100 Media Showcase**: <https://1catai.com/results/2.1.0/>

> Legacy Python/PyTorch V1 (`v1.6.1`, `pip install 1cat_vllm-*.whl`, `vllm serve`) remains archived read-only on branch `release/v1.6` and tag `v1.6.1`.

---

## Community Contributors & Acknowledgements

Over half of the commits in **1CatRT 2.1.0** came directly from community pull requests, SM70/SM86 kernel engineering, 24-agent benchmarks, and production bug reports. Huge thanks to every contributor:

- **Code & Kernel Contributors**: [@Jozkah](https://github.com/Jozkah) (43 PRs + `#1947`/`#2141`/`#2150`/`#2177`), [@Peuqui](https://github.com/Peuqui) (27 PRs + `#1964`/`#2047`/`#2057`/`#2067`/`#2070`), [@Leonccaa](https://github.com/Leonccaa) (13 PRs), [@theslava](https://github.com/theslava) (`#2072` + `#2071`/`#2076`–`#2078`), [@DT-HJ](https://github.com/DT-HJ) (`#2004`, `#2043`, `#2089`, `#2182`), [@ON-works](https://github.com/ON-works) (`#1898`, `#2042`, `#2097`, `#2098`), [@pcie16](https://github.com/pcie16) (`#2103`, `#2104`), [@jkyamog](https://github.com/jkyamog) (`#1978`, `#1986`), [@franky9849](https://github.com/franky9849) (`#2143`), [@sevenfish](https://github.com/sevenfish) (`#2166`), [@Vasco0x4](https://github.com/Vasco0x4) (`#2092`), [@kukukalaz](https://github.com/kukukalaz) (`#2002`), [@oxpsi](https://github.com/oxpsi) (`#2031`), and maintainers [@yangzhuxinyzx](https://github.com/yangzhuxinyzx) & [@TCat2003](https://github.com/TCat2003).
- **Bug Reports, Reproducers & Diagnostics**: [@dralkaar](https://github.com/dralkaar) (`#2122`, `#2181`), [@pipifather](https://github.com/pipifather) (`#2086`), [@rockmagic](https://github.com/rockmagic) (`#2085`), [@WenhuaXia](https://github.com/WenhuaXia) (`#2136`), [@TristanB1994](https://github.com/TristanB1994) (`#1948`), [@gelim](https://github.com/gelim) (`#1961`), [@recklessop](https://github.com/recklessop) (`#2003`), [@johnbluer](https://github.com/johnbluer) (`#2016`), and [@Maxwell-Lyu](https://github.com/Maxwell-Lyu) (`#2190`).

---

## Highlights in 2.1.0

### 1. New Model Families, Multimodal Pipelines & Multi-Node Scaling
- **Mistral 5 Nano (`95B-A7B` MXFP4 + Pixtral Vision, `#1934`, `#1942`, `#1943`, `#1953`, `#1967`, `#1978`, `#1986`, `#1998`, `#2161`, `#2166`, `#2168`, `#2175`)**: Native SM70 engine with MTP-3 speculative decoding, Chunkwise WY HMMA884 GDP prefill, fused wide-residual prefill, lossless Leviathan sampling with exact `min_p` shortlist, default-on Pixtral vision (`ONECAT_VISION=0` opt-out), and Tekken v13+/v15 tool-call / reasoning / system-message hardening.
- **Muse-Glimmer 1.5 (`30B` NVFP4 & BF16 + Vision, `#1954`, `#1965`, `#1966`, `#1990`, `#2001`, `#2004`, `#2150`, `#2182`)**: Full TP2/TP4 support with DFlash-2 `K=7` dynamic speculative decoding, SWA-2048 sliding-window ring for both target and drafter layers (unlocking up to **1M FP16** context on 4× V100-32GB), native vision encoder support, user-channel incremental text streaming, sandwich communication optimization, and ATEM hallucinated dotted tool-name normalization (`#2182`).
- **MiniMax H3 Image & Ref2VA Audio-Video on SM70 (`#2029`, `#2036`, `#2040`, `#2100`)**: Native SM70 packed weights and inference with HMMA884 / Register-P FlashAttention-2, NVLink/PCIe fused segment norm, 2-GPU TP2, and Ref2VA audio-video pipeline.
- **DeepSeek-V4.1 `PP2×TP8` / `PP3` & 1M Pruned Top-512 (`#1984`, `#2096`, `#2143`)**: Dual-island `bridge8` collectives across 8-GPU V100 nodes, TP8 fused kernels, 1M-context pruned Top-512 sparse attention, legal-cut `PP2`/`PP3` defaults with runtime cut validation, and `ONECAT_ENGRAM_DISABLE`.
- **Orthogonal Multi-Architecture Backend (`#2060`, `#2088`, `#2090`, `#2114`)**: Splits shared runtime & C ABI into `csrc/core/` with pluggable `csrc/sm70/` and `csrc/sm86/` (Ampere) shared libraries loaded lazily via `dlopen` (enforced by Hygiene Gate 21).

### 2. SM70 Kernel Performance, Speculative Decoding & Compiled-Graph DPxEP
- **4× V100-SXM2-32GB Throughput Gains (Issue `#2177`)**:
  - **24-stream Code decode**: Mistral 5 Nano `1,488 → 2,059 tok/s` (**+38%**), Qwen4-35B-A3B `2,679 → 3,661 tok/s` (**+37%**), Flash-Next `1,509 → 2,244 tok/s` (**+49%**), Muse-Glimmer 1.5 30B `1,543 → 1,708 tok/s` (**+11%**).
  - **96K–108K Cold Prefill**: Mistral 5 Nano `9,748 → 12,300 tok/s` (**+26%**), Qwen4-35B-A3B `15,733 → 18,865 tok/s` (**+20%**), Flash-Next `8,835 → 10,086 tok/s` (**+14%**), Muse-Glimmer 1.5 30B `3,063 → 4,367 tok/s` (**+43%**).
  - Driven by `head_dim=128` shared-KV/split-KV prefill attention (`#2043`, `#2093`, `#2128`), Volta cuBLASLt prefill tuning (`#2133`), NVFP4/MXFP4 one-launch & single-read expert prefill (`#2140`, `#2144`, `#2149`), 4× faster Mistral5 indexer (`#2146`), evict-first L2 decode loads (`#2176`), FP16/FP8 decode Tensor Core kernels from `M=2` (`#2012`, `#2063`), and Volta Tensor Core vision attention (`#2047`, `#2106`, `#2130`, `#2178`).
- **Speculative Decoding & CUDA Graphs (`#2098`, `#2131`, `#2139`, `#2142`, `#2145`, `#2159`, `#2160`, `#2170`)**: Unified lossless stochastic MTP/DFlash2, Gemma 4 MTP QPN + DynamicK, PCIe CUDA-Graph argmax/BoundedW8A8 unlock + FR-Spec Hot-QPN4/QPN8, Inkling-2 CUDA-Graph DSpark, automatic INT8 draft KV, denser recorded batch sizes (`3, 5, 7, 10, 14, 20`) with 128 MiB capture floor, multimodal CUDA-Graph replay on Qwen4/Flash-Next, and graph poison guard (`#2085`).
- **Compiled-Graph DPxEP & SOTA Lockstep Scheduling (`#2158`, `#2173`)**: C ABI `20400` compiled-graph DPxEP backend, lockstep DPxEP scheduler, anti-HoL 3-lane admission, live skew rebalance, Multi-DP prefix directory, and Aging-SRPT prefill (`#1919`, `#1920`).

### 3. Agent UX, Prefix Caching & Production Reliability
- **Unified Tiered Host KV, Premix L1/L2 State Tiering & TinyLFU HiCache (`#2044`, `#2094`, `#2101`, `#2105`, `#2110`, `#2129`, `#2137`, `#2148`, `#2173`)**: Pre-pinned host chunks off rank threads, prefix RAM budget allocation for states, inline prompt-pass state snapshotting, atomic hybrid L2 spillover, and zero-race state promotion. In 4× V100 24-agent benchmarks (Issue `#2177`), median next-turn TTFT drops **37%–98%** (`96K–108K` single-agent next-turn TTFT drops **75%–82%** to `75–206 ms`), with Flash-Next and Muse-Glimmer cache hit rates jumping from `34%/53%` to **`97%/95%`**.
- **Mini-PD Default-Off & Rolling Decode-Frontier Prefix Checkpoints (`#2186`)**: Disables Mini-PD prefill lanes by default (opt-in via `--prefill-lane`), expanding Mistral 5 Nano KV capacity by **+32.6%** and L1 state slots by **+71.8%**. Architecture-level rolling decode-frontier checkpoints lift long-decode multi-turn cache hits from **50.2% to 97.9%–99.6%** without regressing thinking-stripped multi-turn histories.
- **Unified $O(n)$ Incremental Typewriter Tool-Call Streaming (`#2188`)**: Single-pass RFC 8259 LL(1) JSON object streamer (`stream_json.rs`) and tagged-KV/XML emitter (`stream_kv.rs`) across every `ToolParserKind` (Mistral Tekken v15, DeepSeek DSML, Muse-Glimmer ATEM, Inkling2, Gemma 4, GLM, Qwen XML/Hermes) with a compile-time exhaustive dialect contract across OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and OpenAI `/v1/responses`.
- **Linear-Time Prompt Frontend & Multimodal Caching (`#2107`, `#2126`, `#2136`, `#2162`, `#2163`, `#2164`)**: Linear-time chat templates on long conversations, single-pass control-token scanning, once-per-request block-key hashing, prompt token cache, once-per-picture preprocessing cache, and collision-proof multimodal placeholders.
- **Critical Stability & Interconnect Hardening (`#1975`, `#1983`, `#2032`, `#2119`, `#2132`, `#2151`, `#2152`, `#2153`, `#2155`, `#2156`, `#2157`, `#2161`, `#2187`, `#2191`, `#2193`, `#2194`, `#2195`, `#2201`, `#2202`)**:
  - Eliminates non-cooperative 80-CTA grid barrier in fused LL-AR mHC transitions (`#2195`), routes ordinary-memory D2H copies through per-stream page-locked staging buffers (`#2187`, `#2191`, fixes `#2181`), preloads cuBLAS code on every rank before the first exchange (`#2194`), aligns tiered QSA sparse prefill splits across DCP ranks (`#2193`, fixes `#2190`), reports truncated streams cleanly on forced shutdown (`#2202`), adds copy-path rendezvous abort CTest (`#2201`), and serializes hot-path CUDA alloc/free across TP ranks (`#2032`).
  - Fixes Qwen4 sampled-request N-gram table 1.1 s/round full-process page walk (`#2156`), large-tensor all-reduce arrival race (`#2152`), pending-state block starvation (`#2157`), and KV-full scheduler stalls (`#2119`).
  - Hardens 16 GB V100 fixed-point VRAM budgeting and memory leaks (`#1983`, `#2131`, `#2151`), enables verified PCIe P2P collectives independently of NVLink fusion (`#1975`), adds TP group abort wakeup (`#2132`), enforces `invalid_tool_call` parity + `#1961` Mistral arg recovery (`#2161`), aligns Global Prefix Router hashing & stateful Responses affinity (`#2138`, `#2155`), and adds OpenAI usage observability (`#2071`, `#2072`, `#2076`–`#2078`, `#2104`).

### 4. Native ABI `20400` Lockstep & Zero-Spill SM70 Kernels
- **Strict C ABI `20400`**: Both `onecat` and `lib1cat_sm70.so` enforce `ONECAT_ABI_VERSION == 20400` at startup (`onecat_abi_version()`) with automated C ↔ Rust `sizeof`/`offsetof` verification (`test_abi_layout` + `onecat-sys` `abi_layout_tests`) across **414/414** 1:1 C ABI symbols and **159 ABI structs (2,379 fields)**.
- **Compile-Time Silicon Hygiene**: All **2,712** AOT `sm_70` kernels pass `onecat audit-ptx --strict` (`sms=['70']`, `max_lmem == 0B`, zero local/stack spills).
- **Zero-`LD_LIBRARY_PATH` Distribution**: Embedded `$ORIGIN:$ORIGIN/../lib` RUNPATH allows installed `onecat` and `lib1cat_sm70.so` pairs (and optional bundled CUDA 12 runtime libs) to run out of the box without modifying `LD_LIBRARY_PATH`.

---

## Supported Model Families (`0 unsafe` Rust)

- `qwen35_dense`: Qwen3.5 / Qwen3.8-27B (NVFP4 / FP8 / FP16, GDN hybrid attention, MTP-4 / DFlash2).
- `qwen4_moe`: Qwen4-35B-A3B, Qwen3.8-Flash-Next (Swift 1.5), & Qwen3.5-35B-A3B MoE (FP8 / NVFP4, GDN + QSA sparse attention + PLE + L2 HiCache, TQ4-NC 4-bit KV + DCP=2, bounded 2048-token DFlash2 sliding ring).
- `mistral5`: Mistral 5 Nano (`95B-A7B` MXFP4, MTP-3, Pixtral vision, optional `--prefill-lane`).
- `muse_glimmer`: Muse-Glimmer 1.5 (`30B` NVFP4 / BF16, SWA-2048 sliding ring, DFlash-2 `K=7`, Vision, TP2/TP4, up to 1M FP16 context).
- `deepseek_v41`: DeepSeek-V4.1-Flash (`PP4×TP4×DCP4`, `PP2×TP8`, `PP2`/`PP3`, MXFP4 + MLA + 4-stream mHC + Engram + DSpark-5, 512K–1M context).
- `gemma4`: Gemma 4 (`E2B`, `E4B`, `26B-A4B` MoE, `31B` Dense, FP8/NVFP4/WNA16 native GeGLU MoE, GPU softcap, PLE, YOCO KV sharing, Vision, MTP QPN + DynamicK).
- `llama_qwen`: Generic Llama / Qwen2.5 / Qwen3 / Qwen3.6 / GLM-5 GQA Dense & MoE (Safetensors, WNA16 AWQ/GPTQ, GGUF, multi-image Qwen-VL Vision).
- `inkling2`: Inkling-2 / Inkling-2-Mini (fused SConv + TQ8, bounded SWA modulo-ring KV cache, CUDA-Graph DSpark, ViT-23L Vision, Block AttnRes, mixed NVFP4/MXFP8).
- **MiniMax H3 Image & Ref2VA** (`onecat image` / Ref2VA SM70 pipeline, HMMA884 FA2, TP2).

---

## Verification Status Matrix

| Component / Model Path | Status | Verification Method |
| --- | --- | --- |
| Source, FFI, Multi-Arch & Leak Hygiene (21/21 gates) | **Verified (`2.1.0` / ABI `20400`)** | `bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/cpp` (**414/414** C ABI ↔ Rust FFI parity, Gate 21 clean) |
| C ABI `20400` Layout, AOT SM70 Build & PTX Zero-Spill | **Verified in CI & on V100** | `test_abi_layout` (**159 structs / 2,379 fields**), `--check-elf`, `onecat audit-ptx --strict` (**2,712 kernels**, `sms=['70']`, `max_lmem == 0B`) |
| Pure-Rust Workspace Clippy (`-D warnings`) & Unit Tests | **Verified (`2.1.0`)** | `cargo fmt --check`, `cargo clippy --workspace --locked --all-targets -- -D warnings`, `cargo test --workspace --locked` (**1,326/1,326 passed, 0 failed**) |
| `mistral5` (`Mistral 5 Nano` 95B-A7B MXFP4 + Pixtral Vision) | **Verified on 4× V100-32GB** | Issue `#2177` 4-model bench (`2,059 tok/s` C24), `#2186` 97.9%–99.6% rolling prefix cache, `#2188` live 3-protocol SSE typewriter (187/269/147 arg frames) |
| `muse_glimmer` (`Muse-Glimmer 1.5` 30B NVFP4/BF16 + Vision) | **Verified on 4× V100-32GB** | Issue `#2177` 24-agent bench (`95%` cache hit, `79/79` right), 1M FP16 SWA ring, 16/16 HF greedy parity, `#2182` dotted ATEM normalization |
| `qwen4_moe` (`Qwen4-35B-A3B` & `Flash-Next` Swift 1.5) | **Verified on 4× V100-32GB** | Issue `#2177` (`3,661 tok/s` / `2,244 tok/s` C24, 24-agent TTFT `-50%` / `-98%`, `284/284` & `178/179` right) |
| `deepseek_v41` (`PP4×TP4`, `PP2×TP8`, `PP3`) | **Verified on Multi-Node V100** | 8-GPU CTests (7/7), 2×8×V100 E2E (328.5 tok/s short, 42K 100% needle hit), 3-node V100 PP3 legal-cut deployment (`#2143`) |
| `qwen35_dense`, `gemma4`, `inkling2`, `llama_qwen`, MiniMax H3 | **Verified on V100** | Fixed-point VRAM budgeting, CUDA-Graph PCIe unlock, lossless stochastic MTP/DFlash2, H3 Image/Ref2VA SM70 TP2 |
| Release Installers (`.tar.gz`, `.deb`, `install.sh`, `Dockerfile.v2`) | **Verified (`2.1.0`)** | `package_release.sh --bundle-cuda --deb` & `--thin --deb`, `RUNPATH=[$ORIGIN:$ORIGIN/../lib]`, `onecat --version`, `onecat doctor --json` (`healthy: true`) |

---

## Known Limitations

- **ABI incompatibility with `v2.0.0`**: `v2.1.0` uses C ABI `20400` (`v2.0.0` used `20302`). Always upgrade `onecat` and `lib1cat_sm70.so` as a matched pair.
- **Local checkpoint paths only**: `--model` does not download Hugging Face repo IDs automatically; download checkpoints locally before running `onecat plan` or `onecat serve`.
- **Multi-node PP / PD dependency**: Single-node TP1/TP2/TP4/TP8 requires no NCCL; multi-node `PP > 1` and disaggregated PD require `libnccl.so.2` on the host (loaded lazily via `dlopen`).
- **Audio inference**: `onecat-vision` includes a pure-Rust WAV / Log-Mel frontend; standard LLM runners reject audio input until a model audio encoder is wired (MiniMax H3 Ref2VA provides dedicated audio-video generation).
- **`qwen4_moe` GGUF path (`#1970`)**: Use NVFP4 or FP8 Safetensors checkpoints for `qwen4_moe`; GGUF support for `qwen4_moe` remains tracked separately.
- **Ampere SM86 backend**: `csrc/sm86` establishes the orthogonal multi-arch plugin boundary (`#2060`), while full RTX 3090 / SM86 model verification and packaging remain tracked for upcoming releases.

---

## Installation, Packaging, Upgrade & Rollback

> **Always upgrade `onecat` and `lib1cat_sm70.so` together.** Mismatched pairs fail fast at startup when `onecat_abi_version()` does not match `20400`.

### 1. Install Prebuilt Release (Linux x86_64 + V100)

```bash
# Option A: One-line installer (portable CUDA 12 bundle; pass --user or --thin as needed)
curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash

# Option B: Ubuntu / Debian .deb package
sudo apt install ./1catrt_2.1.0_amd64.deb

# Option C: Manual tarball verification & side-by-side install
sha256sum --check 1catrt-2.1.0-linux-x86_64-sm70.tar.gz.sha256
tar -xzf 1catrt-2.1.0-linux-x86_64-sm70.tar.gz
sudo bash 1catrt-2.1.0-linux-x86_64-sm70/install.sh /opt/1catrt-2.1.0

# Pre-flight validation
onecat --version
onecat doctor --json
```

### 2. Build Release Archives from Source (Recommended: Ubuntu 22.04 + CUDA 12.8)

```bash
cmake -S csrc/sm70 -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp -j"$(nproc)"
ONECAT_SM70_LIB_DIR="$PWD/build/cpp" ONECAT_RELEASE_BUILD=1 \
  cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat

# Portable bundle + .deb (includes CUDA 12 runtime libs; subject to NVIDIA CUDA EULA):
bash tools/v2/package_release.sh --bundle-cuda --deb crates/target/release/onecat build/cpp/lib1cat_sm70.so dist

# Thin archive + .deb (host provides CUDA 12 runtime)
bash tools/v2/package_release.sh --thin --deb crates/target/release/onecat build/cpp/lib1cat_sm70.so dist
```

### 3. Instant Rollback

1. Point your service unit / symlink back to the previous `2.0.0` installation prefix — or check out tag `v1.6.1` if rolling back to legacy V1.
2. Restart the service and confirm `/health` and `/v1/1cat/status`.
3. If a pack format change requires repacking, pass a fresh `--cache-dir` so prior `.1cw` packs remain intact.

---

## License & Third-Party Notices

- [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) applies to 1CatRT as a whole.
- See [NOTICE](NOTICE) for component terms and attributions, including [Apache-2.0](LICENSES/Apache-2.0.txt) upstream portions, MIT-licensed GGML tables and v100-skinny kernels, and NVIDIA CUDA libraries.

<!-- Modified by 1CatAI for the 1CatRT distribution. See LICENSE and NOTICE. -->
