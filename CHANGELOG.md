# Changelog

All notable changes to **1CatRT** (Pure-Rust 2024 + AOT SM70 CUDA 12.8, formerly 1Cat-vLLM V2) are documented in this file.

> Legacy Python/PyTorch V1 (`v1.6.1`) is archived read-only on branch `release/v1.6` and tag `v1.6.1`.

---

## [2.1.0] — 2026-12-25 · 1CatRT Native SM70 Release (C ABI `20400`)

Major model, multimodal, throughput, agent-UX, prefix-caching, and production-stability release on top of `v2.0.0` (`156+` commits, `414` C ABI symbols, `159` checked ABI structs / `2,379` fields, `2,712` zero-spill `sm_70` kernels with `max_lmem == 0B`, `1,326` workspace Rust unit tests). Interactive report & V100 media showcase: <https://1catai.com/results/2.1.0/>.

### Added

#### Models, Multimodal & Multi-Node Scaling
- **Mistral 5 Nano (`95B-A7B` MXFP4 + Pixtral Vision)** (`#1934`, `#1942`, `#1943`, `#1953`, `#1967`, `#1978`, `#1986`, `#1998`, `#2166`, `#2168`, `#2175`): Full SM70 engine with MTP-3 speculative decoding, Chunkwise WY HMMA884 GDP prefill, fused wide-residual prefill, lossless Leviathan sampling with exact `min_p` shortlist, default-on Pixtral vision, and Tekken v13+/v15 tool/reasoning/system-message support.
- **Muse-Glimmer 1.5 (`30B` NVFP4/BF16 + Vision)** (`#1954`, `#1965`, `#1966`, `#1990`, `#2001`, `#2004`, `#2150`, `#2182`): TP2/TP4 engine with DFlash-2 `K=7`, SWA-2048 sliding-window ring (target + drafter, unlocking up to 1M FP16 context on 4× V100-32GB), native vision tower (`ONECAT_VISION=0` opt-out for all vision models), incremental user-channel text streaming, and hallucinated dotted ATEM tool-name normalization.
- **MiniMax H3 Image & Ref2VA Audio-Video** (`#2029`, `#2036`, `#2040`, `#2100`): Native SM70 image and Ref2VA audio-video pipelines with HMMA884 / Register-P FlashAttention-2, NVLink/PCIe fused segment norm, and 2-GPU TP2.
- **DeepSeek-V4.1 `PP2×TP8`, `PP2`/`PP3` & 1M Pruned Top-512** (`#1984`, `#2096`, `#2143`): Dual-island `bridge8` collectives, TP8 fused kernels, unified mHC mix/collapse entry, legal-cut `PP2`/`PP3` defaults with runtime cut validation, and `ONECAT_ENGRAM_DISABLE`.
- **Orthogonal Multi-Arch Plugin Backend (`csrc/core`, `csrc/sm70`, `csrc/sm86`)** (`#2060`, `#2088`, `#2090`, `#2114`): Runtime `dlopen` backend loader separating shared C ABI/runtime from SM70 and Ampere SM86 libraries (verified by Hygiene Gate 21).
- **Compiled-Graph DPxEP & SOTA Lockstep Scheduling** (`#2158`, `#2173`): C ABI `20400` compiled-graph DPxEP backend, lockstep DPxEP scheduler, anti-HoL 3-lane admission, live skew rebalance, and Multi-DP prefix directory.
- **Serving, Evaluation & Weight Integrity** (`#1985`, `#2020`, `#2051`, `#2071`, `#2072`, `#2076`–`#2078`, `#2104`, `#2122`, `#2138`, `#2188`): Unified $O(n)$ incremental typewriter tool-call streaming across all `ToolParserKind` dialects with compile-time exhaustive contract (`#2188`), GLM-5 tool parser & grammar (`#1985`), static YaRN Flash-Next context extension (`#2020`), streamed tensor SHA-256 checksum verification (`#2051`), vLLM eval compatibility (`return_tokens_as_token_ids`, `ignore_eos`, spec metrics), `--force-include-usage`, OpenAI usage/cache-field observability, Agent stall liveness, progress timeouts, and exact Global Prefix Router.

### Performance
- **SM70 Prefill & Decode Kernels** (`#2006`, `#2011`–`#2013`, `#2019`, `#2043`, `#2047`, `#2063`, `#2068`, `#2080`, `#2089`, `#2093`, `#2106`, `#2128`, `#2130`, `#2133`, `#2140`, `#2144`, `#2146`, `#2149`, `#2176`, `#2178`): `head_dim=128` shared-KV/split-KV prefill attention (up to 31% faster per chunk), Volta cuBLASLt prefill tuning, single-read NVFP4/MXFP4 expert prefill (up to 42% faster), 4× faster Mistral5 indexer, FP16/FP8 decode Tensor Cores from `M=2`, Volta Tensor Core vision attention (23%–32% faster), aligned FP16 D256 KV vector stores, parallel skinny NVFP4 MoE routing, evict-first L2 decode reads, and copy-engine host-mapped all-reduce opt-in. Delivers **+11% to +49% 24-stream decode** and **+14% to +43% 96K–108K prefill** gains across Mistral 5 Nano, Qwen4-35B-A3B, Flash-Next, and Muse-Glimmer 1.5 on 4× V100-SXM2-32GB (Issue `#2177`).
- **Unified Tiered Host KV, Premix L1/L2 State Tiering & TinyLFU HiCache** (`#2044`, `#2094`, `#2101`, `#2109`, `#2110`, `#2129`, `#2137`, `#2141`, `#2148`, `#2173`, `#2186`): Pre-pinned host state chunks off rank threads, inline prompt-pass state snapshotting, RAM-locked PLE tables with ahead prefetch, atomic hybrid L2 spillover, TinyLFU eviction, and rolling decode-frontier prefix checkpoints (`#2186`). Cuts 24-agent median next-turn TTFT by **37%–98%** and lifts long-decode multi-turn prefix hit rate from **50.2% to 97.9%–99.6%**.
- **Speculative Decoding, CUDA Graphs & Linear-Time Frontend** (`#1911`, `#1919`, `#1920`, `#1975`, `#2098`, `#2107`, `#2126`, `#2131`, `#2139`, `#2142`, `#2145`, `#2159`, `#2160`, `#2162`–`#2164`, `#2170`): PCIe P2P collectives + CUDA-Graph argmax/BoundedW8A8 unlock + FR-Spec Hot-QPN4/QPN8, unified lossless stochastic MTP/DFlash2 + Gemma 4 MTP QPN/DynamicK, automatic INT8 draft KV, Inkling-2 CUDA-Graph DSpark, denser recorded batch sizes (`3, 5, 7, 10, 14, 20`) with multimodal replay, linear-time chat templates, single-pass prompt control-token scan, once-per-request block hashing, and once-per-picture vision cache.

### Fixed & Hardened
- **Driver, Concurrency & Memory Safety** (`#1950`, `#1974`, `#1980`, `#1983`, `#2018`, `#2032`, `#2050`, `#2055`, `#2085`, `#2119`, `#2120`, `#2131`, `#2132`, `#2151`, `#2152`, `#2156`, `#2157`, `#2186`, `#2187`, `#2191`, `#2193`, `#2194`, `#2195`, `#2201`, `#2202`): Eliminated non-cooperative 80-CTA grid barrier in fused LL-AR mHC transitions (`#2195`); routed ordinary-memory D2H copies through per-stream page-locked staging buffers (`#2187`, `#2191`, fixing Issue `#2181` 575.x driver deadlock); preloaded cuBLAS code on every rank before the first exchange (`#2194`); aligned tiered QSA sparse prefill splits across DCP ranks (`#2193`, fixing `#2190`); reported truncated streams cleanly on forced shutdown (`#2202`); added copy-path rendezvous abort CTest (`#2201`); synchronized TP ranks around hot-path CUDA alloc/free (`#2032`); disabled Mini-PD by default (`--prefill-lane` opt-in, `+32.6%` KV / `+71.8%` state slots on Mistral 5, `#2186`); fixed 1.1 s/round N-gram full-process page walk (`#2156`); fixed large-tensor all-reduce arrival race (`#2152`), pending-state block starvation (`#2157`), KV-full scheduler stalls (`#2119`), fixed-point 16 GB VRAM budgeting & leak paths (`#1983`, `#2131`, `#2151`), and TP group abort wakeup (`#2132`).
- **Output Quality, Tool Calling & Prefix Integrity** (`#1963`, `#1967`, `#1993`, `#1994`, `#1996`, `#2003`, `#2005`, `#2010`, `#2054`, `#2058`, `#2095`, `#2097`, `#2099`, `#2103`, `#2105`, `#2108`, `#2115`, `#2116`, `#2118`, `#2127`, `#2136`, `#2148`, `#2153`, `#2155`, `#2161`, `#2167`, `#2174`, `#2182`): Eliminated FP16 split-K reduction drift on decode/FP8 prefill GEMMs (`#2010`, `#2054`), enforced `invalid_tool_call` parity across `/v1/messages` & `/v1/responses` + `#1961` Mistral arg recovery (`#2161`), normalized hallucinated Muse-Glimmer dotted tool names (`#2182`), preserved prefix states across host eviction & prevented promotion overwrites (`#2058`, `#2095`, `#2099`, `#2105`, `#2148`), aligned Global Prefix Router hashing & stateful Responses affinity (`#2155`), and fixed Qwen image resize/filter parity (`#2108`).

### Licensing & Distribution
- Adopted [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) for the 1CatRT distribution and original 1CatRT code.

---

## [2.0.0] — 2026-12-18 · 1CatRT Native SM70 Release (C ABI `20302`)

First official release of the pure-Rust 2024 + ahead-of-time SM70 CUDA 12.8 engine (`onecat` + `lib1cat_sm70.so`, 335 C ABI symbols, 130 checked struct layouts, zero Python/PyTorch runtime).

### Added

#### SM70 Kernels & Quantization (`csrc/sm70/`)
- **AOT Volta Kernel Suite (`lmem == 0B`)**: Eight capability families (`common`, `gemm`, `attention`, `moe`, `norm_quant`, `ssm`, `spec_decode`, `vision`) compiled strictly AOT for `sm_70` and verified with `onecat audit-ptx --strict`.
- **Qwen4 / Qwen3.5 / Inkling-2 Kernels**: Fused GDN verify & chunk prefill, QSA sparse attention with TQ4-NC 4-bit KV + DCP=2, bounded 2048-token DFlash2 sliding ring, Inkling-2 fused SConv+TQ8, bounded SWA modulo-ring KV cache, TensorCore grouped cuBLAS / Volta HMMA884 prefill, and ViT-23L Vision kernels.
- **DeepSeek-V4.1 `PP4×TP4×DCP4` & Communication**: Wave-6 MXFP4 MoE + MLA + 4-stream mHC + Engram + DSpark-5 kernels, 1-RTT zero-barrier NVLink P2P-LL all-reduce/argmax, host-mapped PCIe LL comm, and dynamic-`dlopen` multi-node IB NCCL transport.
- **Gemma 4 & Dynamic LoRA**: Native GeGLU MoE across FP8/NVFP4/WNA16, zero-spill GPU `logit_softcap_mask_fp16`, and native `onecat_lora_bgmv_add_fp16` multi-tenant LoRA kernel.
- **GPU Sampler & Backend Discovery**: Per-sequence independent seeds, `top_k > 64` with `min_p` and exact `logprobs`/`top_logprobs`, plus `onecat_query_backend_info()` (`v3.0`-ready multi-architecture plugin boundary).

#### Engine, Prefix Caching & Multi-Node Disaggregation (`crates/onecat-{engine,kv,models,plan,weights}/`)
- **6 Modular `0 unsafe` Model Families**: `qwen35_dense`, `qwen4_moe`, `deepseek_v41`, `gemma4`, `llama_qwen`, and `inkling2` backed by shared `blocks/*` primitives.
- **UnifiedRadixCache & SGLang-Aligned Scheduler**: FlashStates Unit Eviction, LPM/FCFS waiting policies, `AdmissionWatermark`, session protection, bounded-quantum PP4 scheduling, Aging-SRPT, small-prefill coalescing, ITL telemetry, and CPU pinned-RAM L2 HiCache offload/restore.
- **Cross-Cluster PP4 IB RDMA PD Disaggregation**: Disaggregated `--pd-role prefill|decode`, binary PD prefill wire framing, pre-flight liveness probing with warm-handshake retry, and dual-pool PD routing.
- **Pure-Rust Streaming `.1cw` Packer & `onecat engram`**: Direct Safetensors / WNA16 / GGUF auto-packing into `~/.cache/1cat/packs` (`onecat pack`, `onecat cache ls|clear`, `onecat rebalance-pp`) and GPU-free DeepSeek-V4.1 Engram sidecar generation with read-back CRC32 verification.
- **Dynamic Multi-Tenant LoRA Lifecycle**: Runtime load/unload/list APIs with per-adapter RadixCache tenant isolation.

#### Serving, CLI & Release Distribution (`crates/onecat-{serve,vision,cli}/`, `docker/`, `tools/v2/`)
- **OpenAI & Anthropic HTTP/SSE Server**: `/v1/chat/completions`, `/v1/completions` (token-ID prompts, `echo`, raw byte `logprobs`), `/v1/responses` (`previous_response_id`, `item_reference`), `/v1/embeddings`, `/v1/messages`, `thinking_token_budget`, Hermes/Qwen/DSML/Gemma4/Inkling2 tool & reasoning parsers, `llguidance` structured output grammar, Prometheus `/metrics` (with speculative decode counters), `/v1/1cat/status`, and `onecat router`.
- **Single-Binary CLI (`onecat`)**: `doctor`, `plan`, `pack`, `engram`, `rebalance-pp`, `audit-ptx`, `verify`, `cache`, `bench`, `serve`, and `router`.
- **Zero-`LD_LIBRARY_PATH` Installers & Docker**: Prebuilt portable (`--bundle-cuda`) and host-CUDA (`--thin`) `.tar.gz` archives, Ubuntu/Debian `.deb` installer support (`package_release.sh --deb`), one-line installer (`tools/v2/install.sh`), and lean multi-stage `docker/Dockerfile.v2`.

### Security & Hardening
- Restricted `X-Onecat-Pd-Prefill` peer routing on Decode nodes strictly to the configured `--pd-prefill` allowlist (preventing SSRF and `--api-key` credential forwarding to untrusted hosts).
- Required `--api-key` (fail-closed HTTP 403 when unset) on mutating `/v1/sleep` and `/v1/wake` control endpoints, matching `/v1/load_lora_adapter`, `/v1/unload_lora_adapter`, and router `/v1/router/workers`.
- Added `ONECAT_RELEASE_BUILD=1` and `package_release.sh` RUNPATH verification so distributed binaries embed only `$ORIGIN` and `$ORIGIN/../lib` (zero build-host paths).
- Enforced 20/20 source, FFI, ELF, and internal path leak hygiene gates in `tools/v2/check_v2_hygiene.sh`.

<!-- Modified by 1CatAI for the 1CatRT distribution. See LICENSE and NOTICE. -->
