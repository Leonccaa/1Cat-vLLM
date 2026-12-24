# DeepSeek-V4.1-Flash on 3 boards (12×V100-SXM2-32GB) — PP3 × TP4 deployment notes

Date: 2026-12-24 · Engine: 1CatRT `main` @ `2c1fdd7d` (ABI 20303) · Model: DeepSeek-V4.1-Flash-1214 (MXFP4 UE8M0, 40 layers, 384 experts)

This note records a working 3-node / 3-board (8 + 4 V100) PP3 × TP4 deployment of
DeepSeek-V4.1-Flash and the small runtime/packer changes that made the 14/14/12 cut explicit
and validated. It also lists the operational pitfalls we hit, so the next 12-card deployment
is reproducible.

## 1. Topology and launch

| Role | Hardware | Layers | GPU |
|---|---|---|---|
| Stage 0 (API + PP master + Engram L1) | 8×V100 host, 4 of them | 0–13 (14) | 0–3 |
| Stage 1 (Engram L14, L20 KV/candidate export) | same 8×V100 host | 14–27 (14) | 4–7 |
| Stage 2 (lm_head + DSpark-5 drafter, no Engram) | 4×V100 host | 28–39 (12) | 0–3 |
| Inter-node | 40GbE (Mellanox ConnectX-3 Pro, MTU 9000) | — | `NCCL_SOCKET_IFNAME=<40G if>` |

Launch (per stage, shared flags):

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID          # see §3.1 — mandatory on mixed-SKU hosts
export CUDA_DISABLE_PERF_BOOST=1
export NCCL_SOCKET_IFNAME=<40G iface> NCCL_IB_DISABLE=1
export LD_LIBRARY_PATH=<repo>/build/csrc/sm70

# stage 0 (also: --host 0.0.0.0 --port 18200 --served-name deepseek-v41-pp3)
ONECAT_ENGRAM_DIR=/nvme/engram/deepseek-v41-flash \
onecat serve --model <pack>/stage0 --pack-dir <pack>/stage0 \
  --tp 4 --pp 3 --pp-stage 0 --pp-master 0.0.0.0:29500 --devices 0,1,2,3 \
  --max-context 393216 --max-concurrency 8 --kv-codec int8 --gpu-memory-util 0.96 --mtp-steps 5 \
  --default-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"high"}'

# stage 1
ONECAT_ENGRAM_DIR=/nvme/engram/deepseek-v41-flash \
onecat serve --model <pack>/stage1 --pack-dir <pack>/stage1 \
  --tp 4 --pp 3 --pp-stage 1 --pp-master <stage0-ip>:29500 --devices 0,1,2,3 <shared flags>

# stage 2 (no Engram layers here)
ONECAT_ENGRAM_DISABLE=1 \
onecat serve --model <pack>/model --pack-dir <pack>/stage2 \
  --tp 4 --pp 3 --pp-stage 2 --pp-master <stage0-ip>:29500 --devices 0,1,2,3 <shared flags>
```

Packs were built with `onecat pack --pp 3 --pp-stage N --layer-split 14,14,12` (DSpark sidecar
in the sibling `dsv41_dspark/` directory of stage 2; Engram rows built by `onecat engram`).

## 2. Changes in this PR

1. **PP3/PP2 defaults for 40-layer DeepSeek-V4.1** (`onecat-weights/src/pack_dsv41.rs`):
   `resolve_pp_partition(40, 3)` now returns `[14, 14, 12]` (and `(40, 2)` → `[20, 20]`),
   following the legal-cut contract of 1Cat-vLLM PR #1031 (“only legal stage cuts are
   accepted: 20 for PP2; 14 and 28 for PP3”). `dsv41_pp_layout_problem()` checks any explicit
   or default vector against the contract; the packer refuses to fall back to a generic
   `base/rem` split for a 40-layer model when that split would be illegal.
2. **Runtime cut validation** (`onecat-models/src/deepseek_v41/types.rs`, `weights.rs`,
   `init.rs`): `dsv41_cut_is_legal(layer)` implements the contract — a cut must be an index
   source (`2/8/14/20/24/28/32/36`) that either owns a KV source (`2/8/14/20`) or mirrors the
   ratio-1 source 20 (`24/28/32/36`). `StageKvTopology::resolve()` now returns `Result` and
   refuses an illegal start layer (e.g. the generic 13/14/13 or 10/20/10 splits) instead of
   silently emitting a ratio-2 mirror / top-k hand-off the qualified kernels never covered.
3. **`ONECAT_ENGRAM_DISABLE=1` refuse-all switch** (`onecat-models/src/deepseek_v41/engram_io.rs`):
   a stage that must not own an Engram layer (PP3 stage 2, layers 28–39) can be protected from
   accidentally picking up Engram files sitting next to its pack/model directory. If the layer
   really does need a table, it fails loudly instead of reading disk.
4. **Tests**: packer 40-layer PP3 default + legality; model-side legal-cut predicate, topology
   export/mirror for 14/28, illegal-cut refusal, mirror payload width (512×2 + 128×2 =
   1280 B/row); engine micro-batch partition test extended to `pp_size = 3`.

## 3. Operational findings (documentation-level, not code)

### 3.1 `CUDA_DEVICE_ORDER=PCI_BUS_ID` is mandatory on mixed-SKU V100 hosts
A “8×V100” host that ships 7×`V100-SXM2-32GB` + 1×`PG503-216` under CUDA's default
`FASTEST_FIRST` order gets logical device indices that do **not** match `nvidia-smi` indices
(PG503 moves to CUDA index 7). TP groups built from `--devices 0,1,2,3` then are not NVLink
cliques and the planner silently falls back to `pcie_host_mapped_ll`. With
`CUDA_DEVICE_ORDER=PCI_BUS_ID` the planner picks `p2p_ll_1rtt` (NVLink 1-RTT P2P-LL) and
throughput changes by 2–3.5×:

| 1K prompt, gen 512, greedy, thinking off | `pcie_host_mapped_ll` | `p2p_ll_1rtt` |
|---|---:|---:|
| single prefill | 297 tok/s | **1,759 tok/s** |
| single decode | 48.8 tok/s | **98.9 tok/s** |
| 4-concurrent aggregate decode | 56.8 tok/s | **261.9 tok/s** |
| spec round (DSpark-5) | 60.1 ms | **21.7–23.4 ms** |

### 3.2 Don't `nc`-probe the PP master port
`PpCoordinator::start` reads a framed `HELLO` from every accepted TCP connection and treats a
read error as fatal. Any client that opens and closes port 29500 (e.g. `nc -z`) takes down
stage 0 (and with it stage 1/2) with `Error: failed to fill whole buffer`. Use HTTP `/ready`
on the API port instead.

### 3.3 Firewall must allow the whole PP data subnet
With `ufw` default-deny on the 40G interface, the PP NCCL data plane (dynamic TCP ports, e.g.
`DPT=45205`) is blocked: stage 1 spins at 100% CPU in `initializing … PP link communicators`
until `ufw allow in on <40G if> from <peer-subnet>`. Allow the peer subnet, not just 29500.

### 3.4 Startup / memory
* READY: 92 s when all 3 stages connect immediately (boot 4.6 + pread 86.3 + graph 0.6 s);
  waiting for a late stage adds the difference.
* 25.81 GB `.1cw` arena per rank; post-load KV 388,872 blocks = **6,221,952 tokens**
  (max_concurrency 8 → 15 full-384K slots). The pre-load planner estimate (836k tokens) is
  ~7× conservative because it assumes the larger pre-load weight estimate.
* `--max-concurrency 8` vs 4 (1K, gen 512): 4-conc aggregate 261.9 → 8-conc **393.8 tok/s**
  (58–64 tok/s/stream); single-stream 110–121 tok/s.

### 3.5 Vision tower needs a safetensors sidecar in the packed model dir
`DeepseekV41VisionTower::try_load_from_model_dir` loads the 32-layer ViT + `aligner.w1/w2` +
`image_start/end/newline` from safetensors in `--model` dir; the `.1cw` pack path
(`pack_vision.rs`) only recognises `model.visual.*`/`visual.*` (Qwen naming), so a pack of the
1214 checkpoint has no vision tensors and boots with `has_vision=false`.
Workaround: extract the 266 `vision.*` / `aligner.*` tensors (925.6 MiB BF16) from the HF
shards into `vision.safetensors` placed next to `config.json` in stage 0's `--model` dir.
Result: `loaded pure-SM70 DeepSeek-V4.1 Vision Tower (layers=32 dim=1024 heads=16 patch_size=14)`,
stage-0 VRAM +0.93 GiB/rank, KV capacity unchanged, image QA works. (A native
`onecat pack --vision-sidecar` helper would remove this manual step.)

## 4. Measured results (12×V100-SXM2-32GB, PP3×TP4, 40G Ethernet)

Sampling: greedy `temperature=0`, `enable_thinking=false` unless noted, streaming +
`include_usage`, clocks 1380–1530 MHz (decode at 1530), power limit 300 W.

| Test | Result |
|---|---|
| 1K prefill (cold) | 1,759 tok/s (TTFT 0.59 s) |
| 32.7K prefill (cold) | 7,211 tok/s (TTFT 4.47 s) |
| 131K prefill | TTFT 14.1 s (9,273 tok/s with 24.6K prefix hit) |
| 1K single decode | 110–121 tok/s (gen 512) |
| 1K 3-conc / 4-conc / 8-conc aggregate | 205.4 / 261.9 / **393.8 tok/s** |
| spec round | 21.7–23.4 ms, avg accept 2.2–2.4 tokens/round |
| 28K needle-in-haystack | correct in 4.0 s |
| Vision invoice OCR (640×420) | 发票号 2026-1224 / 总金额 1280.50 CNY, 0.5 s |
| Tool calling (`get_weather`) | correct `tool_calls` |
| GSM8K test, 50 random (seed 42), thinking on / medium, max_tokens 2048 | 47/50 = 94.0% (numeric-normalized); 46/50 strict |
| `reasoning_effort=high` vs `max` (GSM8K 50, max_tokens 4096) | 47/50 vs 47/50; max costs +13% tokens / +11% latency |

### 4.1 Repetition / loop guard observations
PR #1921's verbatim loop guard (`scheduler/loop_guard.rs`) is active in this build and fires
on real traffic (see log excerpt: `degenerate verbatim repetition loop detected … period=2
repeats=269`). Forced-repetition request stopped at 512 tokens with `finish_reason=length`.
A paraphrase-style loop on an ambiguous GSM8K item (not an exact token cycle) is not caught by
the guard — as designed — and should be bounded by `thinking_token_budget` / `max_tokens`.

## 5. Files

* `docs/pp3-3node-v100-logs.txt` — log excerpts (plan manifest, vision load, READY, KV,
  loop guard trips).
* Code changes: `crates/onecat-weights/src/pack_dsv41.rs`, `pack_dsv41_tests.rs`,
  `crates/onecat-models/src/deepseek_v41/{types,weights,init,engram_io}.rs`,
  `crates/onecat-engine/src/pp_worker/pipeline_tests.rs`.
