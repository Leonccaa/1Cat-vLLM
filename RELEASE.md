# 1CatRT 2.0.1 Release Notes

**1CatRT 2.0.1** builds on the pure-Rust 2024 + zero-PyTorch ahead-of-time (AOT) CUDA 12.8 inference engine for **NVIDIA Tesla V100 (SM70)**. It pairs a single native executable (`onecat`) with a precompiled SM70 kernel library (`lib1cat_sm70.so`, C ABI `20303`) — adding two new model families (**Mistral 5 Nano** and **Muse-Glimmer 1.5**), **DeepSeek-V4.1 `PP2×TP8`** dual-island execution, and major production reliability fixes for 16 GB V100 GPUs, PCIe P2P nodes, long-context prefix residency, and tool calling.

> Legacy Python/PyTorch V1 (`v1.6.1`, `pip install 1cat_vllm-*.whl`, `vllm serve`) remains archived read-only on branch `release/v1.6` and tag `v1.6.1`.

---

## Highlights in 2.0.1

### 1. New Model Families & Multi-Node Scaling
- **Mistral 5 Nano (`95B-A7B` MXFP4, `#1934`, `#1942`, `#1943`, `#1953`, `#1967`, `#1978`, `#1998`)**: Native SM70 engine with MTP-3 speculative decoding, Chunkwise WY HMMA884 GDP prefill, fused wide-residual prefill, lossless Leviathan sampling with exact `min_p` shortlist, Mini-PD v2, default-on Pixtral vision, and Tekken v13+/v15 tool-call / reasoning hardening.
- **Muse-Glimmer 1.5 (`30B` NVFP4 & BF16, `#1954`, `#1965`, `#1966`, `#1990`)**: Full TP2/TP4 support with DFlash-2 `K=7` dynamic speculative decoding, SWA-2048 sliding-window ring for both target and drafter layers (unlocking up to **1M FP16** context on 4× V100-32GB), answer prefix checkpoints, and bit-exact greedy parity against Hugging Face Transformers.
- **DeepSeek-V4.1 `PP2×TP8` & 1M Pruned Top-512 (`#1984`)**: Dual-island `bridge8` collectives across 8-GPU V100 nodes, TP8 fused kernels, and 1M-context pruned Top-512 sparse attention.

### 2. Stability, Memory & Interconnect Hardening
- **16 GB V100 VRAM Headroom & 3000s Default Request Timeout (`#1983`, `#1980`, `#1950`)**: Reserves post-load runtime/decode-pack/vision headroom on `<24 GiB` GPUs (mitigating 4× V100-16GB `ONECAT_ERR_OOM`), bounds vision inputs & reclaims vision scratch after multimodal turns, preserves long-prefix checkpoints under request churn (`RSI-0095` resolved), drains HTTP cleanly on fatal worker exit, and raises `--request-timeout-s` default from `600s` to `3000s`.
- **PCIe P2P Collectives & Mini-PD Guard (`#1974`, `#1975`, `#1976`, `#1984`)**: Enables verified PCIe P2P collectives independently of NVLink fusion, clears sticky CUDA errors before P2P mesh probing, fixes partial-chunk AllGather staging offsets, and guards Mini-PD prefill lane startup after graph capture with a compact prefill lane.
- **SM70 Kernel & Launcher Correctness (`#1992`, `#1993`, `#1996`, `#1971`)**: Wave-occupancy tile selection for batch-invariant FP16 cuBLASLt GEMMs, bit-identical `inf`-row scaling between DFlash2 SwiGLU `vec8` and general kernels, fail-closed shared-memory carveout and SM-count launcher validation, and stricter SM70 comm/GEMM CTest coverage.
- **Serving & Structured Decoding (`#1963`, `#1967`, `#1978`, `#1998`)**: Correctly splits reasoning when the prompt opens the `<think>` block, keeps constrained decoding aligned across MTP and UTF-8 boundaries, renders Mistral 5 Tekken v13+/v15 tool calls/results without legacy `[CALL_ID]`/`[TOOL_CONTENT]` markers (`#1998`), and treats literal `[TOOL_CALLS]` tokens in prose as text rather than malformed tool calls.

### 3. Native ABI `20303` Lockstep & Zero-Spill SM70 Kernels
- **Strict C ABI `20303`**: Both `onecat` and `lib1cat_sm70.so` enforce `ONECAT_ABI_VERSION == 20303` at startup (`onecat_abi_version()`) with automated C ↔ Rust `sizeof`/`offsetof` verification (`test_abi_layout` + `onecat-sys` `abi_layout_tests`) across **369/369** 1:1 C ABI symbols.
- **Compile-Time Silicon Hygiene**: All AOT `sm_70` kernels pass `onecat audit-ptx --strict` (`sms=['70']`, `max_lmem == 0B`, zero local/stack spills).
- **Zero-`LD_LIBRARY_PATH` Distribution**: Embedded `$ORIGIN` and `$ORIGIN/../lib` RUNPATH allows installed `onecat` and `lib1cat_sm70.so` pairs (and optional bundled CUDA 12 runtime libs) to run out of the box without modifying `LD_LIBRARY_PATH`.

---

## Supported Model Families (`0 unsafe` Rust)

- `qwen35_dense`: Qwen3.5 / Qwen3.8-27B (NVFP4 / FP8 / FP16, GDN hybrid attention, MTP-4 / DFlash2).
- `qwen4_moe`: Qwen4-35B-A3B & Qwen3.5-35B-A3B MoE (FP8 / NVFP4, GDN + QSA sparse attention + PLE + L2 HiCache, TQ4-NC 4-bit KV + DCP=2, bounded 2048-token DFlash2 sliding ring).
- `mistral5`: Mistral 5 Nano (`95B-A7B` MXFP4, MTP-3, Mini-PD v2, Pixtral vision).
- `muse_glimmer`: Muse-Glimmer 1.5 (`30B` NVFP4 / BF16, SWA-2048 sliding ring, DFlash-2 `K=7`, TP2/TP4, up to 1M FP16 context).
- `deepseek_v41`: DeepSeek-V4.1-Flash (`PP4×TP4×DCP4` and `PP2×TP8`, MXFP4 + MLA + 4-stream mHC + Engram + DSpark-5, 512K–1M context).
- `gemma4`: Gemma 4 (`E2B`, `E4B`, `26B-A4B` MoE, `31B` Dense, FP8/NVFP4/WNA16 native GeGLU MoE, GPU softcap, PLE, YOCO KV sharing, Vision, MTP).
- `llama_qwen`: Generic Llama / Qwen2.5 / Qwen3 / Qwen3.6 GQA Dense (Safetensors, WNA16 AWQ/GPTQ, GGUF, multi-image Qwen-VL Vision).
- `inkling2`: Inkling-2 / Inkling-2-Mini (fused SConv + TQ8, bounded SWA modulo-ring KV cache, ViT-23L Vision, Block AttnRes, mixed NVFP4/MXFP8).

---

## Verification Status Matrix

| Component / Model Path | Status | Verification Method |
| --- | --- | --- |
| Source, FFI & Leak Hygiene (20/20 gates) | **Verified (`2.0.1` / ABI `20303`)** | `bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/cpp` (369/369 C ABI ↔ Rust FFI parity) |
| C ABI `20303` Layout, AOT SM70 Build & PTX Zero-Spill | **Verified in CI & on V100** | `ctest --test-dir build/cpp`, `onecat-sys` layout tests, `--check-elf`, `onecat audit-ptx --strict` (`sms=['70']`, `max_lmem == 0B`) |
| Pure-Rust Workspace Clippy (`-D warnings`) & Unit Tests | **Verified (`2.0.1`)** | `cargo fmt --check`, `cargo clippy --workspace --locked --all-targets -- -D warnings`, `cargo test --workspace --locked` |
| `mistral5` (`Mistral 5 Nano` 95B-A7B MXFP4 + Pixtral Vision) | **Verified on V100** | 4× V100-32GB MTP-3 / Mini-PD v2 / Pixtral vision / Tekken tool-call regression suites |
| `muse_glimmer` (`Muse-Glimmer 1.5` 30B NVFP4 & BF16 + DFlash-2) | **Verified on V100** | TP4 & TP2 NVFP4/BF16, 128K/256K/1M SWA ring, HumanEval/GSM8K & 16/16 bit-exact HF greedy parity |
| `deepseek_v41` (`PP4×TP4` & `PP2×TP8` 16× V100) | **Verified on 16× V100** | 8-GPU CTests (7/7), 2×8×V100 E2E (328.5 tok/s short, 42K 100% needle hit) |
| `qwen35_dense`, `qwen4_moe`, `gemma4`, `inkling2`, `llama_qwen` | **Verified on V100** | Long-prefix 91.1% hit-rate regression, vision scratch reclaim, 16 GB budget simulation & DFlash2 parity |
| Release Installers (`.tar.gz`, `.deb`, `install.sh`, `Dockerfile.v2`) | **Verified** | `package_release.sh --bundle-cuda --deb` & `--thin --deb`, zero build-host `RUNPATH` check, `onecat doctor` |

---

## Known Limitations

- **Local checkpoint paths only**: `--model` does not download Hugging Face repo IDs automatically; download checkpoints locally before running `onecat plan` or `onecat serve`.
- **Multi-node PP / PD dependency**: Single-node TP1/TP2/TP4/TP8 requires no NCCL; multi-node `PP > 1` and disaggregated PD require `libnccl.so.2` on the host (loaded lazily via `dlopen`).
- **Audio inference**: `onecat-vision` includes a pure-Rust WAV / Log-Mel frontend, while current model runners reject audio inference until an audio encoder is wired.
- **`qwen4_moe` GGUF path (`#1970`)**: Use NVFP4 or FP8 Safetensors checkpoints for `qwen4_moe`; GGUF support for `qwen4_moe` remains tracked separately.
- **Native 4× V100-16GB extreme multimodal bursts (`#1995`)**: `2.0.1` adds substantial `<24 GiB` VRAM headroom (`#1983`), while converting request-time vision workspace and lazy CUDA-graph captures into fixed boot-time allocations is planned for a follow-up patch.

---

## Installation, Packaging, Upgrade & Rollback

> **Always upgrade `onecat` and `lib1cat_sm70.so` together.** Mismatched pairs fail fast at startup when `onecat_abi_version()` does not match `20303`.

### 1. Install Prebuilt Release (Linux x86_64 + V100)

```bash
# Option A: One-line installer (portable CUDA 12 bundle; pass --user or --thin as needed)
curl -fsSL https://raw.githubusercontent.com/1CatAI/1CatRT/main/tools/v2/install.sh | sudo bash

# Option B: Ubuntu / Debian .deb package
sudo apt install ./1catrt_2.0.1_amd64.deb

# Option C: Manual tarball verification & side-by-side install
sha256sum --check 1catrt-2.0.1-linux-x86_64-sm70.tar.gz.sha256
tar -xzf 1catrt-2.0.1-linux-x86_64-sm70.tar.gz
sudo bash 1catrt-2.0.1-linux-x86_64-sm70/install.sh /opt/1catrt-2.0.1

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
