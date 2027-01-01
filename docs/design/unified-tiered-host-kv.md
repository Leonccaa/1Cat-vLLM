# 1CatRT V2 Unified Tiered Host KV & HiCache Architecture

> Canonical design specification for **1CatRT V2 Unified Tiered KV** (`L1 GPU VRAM <-> L2 Pinned Host RAM <-> optional L3 BackingStore`), unifying prefix/session HiCache (all 7 model families) with lossless, zero-overhead-fast-path Active Sparse Host KV (QSA / DSA families).
>
> Synthesizes community contributions from `#2028` (`@Maxwell-Lyu`: 4-codec page layouts, DFlash2 TQ4-NC draft codec fix, budget testing) and `#2021`/`#2022` (`@Leonccaa`: generation-checked direct hot-slot block-table remapping, Main/Lane Mini-PD handoff, write-slot mapping) with 2025–2026 SOTA systems designs (*SGLang HiCache* `page_first` bulk DMA, *LMCache* layerwise async pipelining, *ECHO* OSDI 2026 GPU-graph-native cache manager, *FlashOffloading* O(1) epoch / reverse sparse indexing, and *NVIDIA Dynamo KVBM* tiered abstraction).

---

## 1. Design Goals & Hard Invariants

1. **Zero-Overhead Fast Path (`<= 0.3%` delta when fitting in L1 VRAM)**:
   - Enabling `--hicache-gb <GB>` must incur **zero extra kernel launches, zero directory lookups, and zero copies** while active blocks fit inside GPU L1 (`pb < l1_hot_blocks`).
2. **100% Bit-Exact Lossless Quality**:
   - Never downgrade QSA/DSA indexers to lossy quantized representations. Greedy and seeded outputs must match GPU-resident KV 100% token-for-token across `FP16`, `FP8 E4M3`, `INT8`, and `TQ4-NC`.
3. **SOTA Active Overflow Efficiency (`<= 2%` decode delta at 3×–6× KV capacity)**:
   - Eliminates GPU→GPU hot-hit staging double-copies (`#2028`) via direct `block_table` remapping onto GPU hot slots (`#2021`).
   - Eliminates `O(N_host)` per-layer `cudaMemsetAsync` resets (`#2021`/`#2028`) via **O(1) epoch-stamped deduplication** and **4-way set-associative GPU hot directories**.
   - Eliminates compute-stream PCIe write stalls via **GPU-hot-slot writes + independent `dma_stream` async write-behind D2H** overlapped with subsequent GDN/MoE layers.
   - Eliminates tiny per-layer `cudaMemcpyAsync` storms in L2 HiCache via **SM70 fused `page_first` GPU gather/scatter + batched contiguous DMA** (3×–30× faster L2 transfer across all 7 model families).
4. **Full V2 Architectural Compliance**:
   - Strictly acyclic 6-layer stack (`L5 -> L4 -> L3 -> L2.5 -> L2/L1/L0`).
   - `EngineConfig <= 25` typed fields (zero env-var zoo); unified `--hicache-gb` CPU RAM budget.
   - Zero `ModelFamily::` branching in `onecat-engine`; zero `unsafe` in `onecat-{kv,plan,models,engine,serve}`.
   - Generic capability-family C ABI (`onecat_tiered_kv_*`), 3-way ABI lockstep (`ABI 20305`), `max_lmem == 0B`.

---

## 2. Unified Three-State Block Lifecycle

A single pinned Host RAM budget (`--hicache-gb`) serves both evicted prefixes/sessions and active sparse overflow pages:

```text
                Background async D2H on dma_stream (0 ms compute stall)
  [L1Resident] ──────────────────────────────────────────────────────► [L1HotMirrored]
  (GPU L1 only; actively written)                                       (GPU hot slot + clean Host copy)
       ▲                                                                      │       ▲
       │ Dense/Prefix L2 restore                                    O(1) evict│       │ Sparse cold miss
       │ (page_first batched H2D)                                   (0 copy!) │       │ (1 compact page read)
       └───────────────────────────── [L2HostOnly] ◄──────────────────────────┘       │
                                      (Host RAM only: Prefix Cache                    │
                                       + Active Sparse Cold Pages) ───────────────────┘
```

- **Monotonic Block Generations (`u64`)**: Every physical block reallocation in `onecat-kv::PagedKvPool` increments a monotonic generation counter so stale GPU hot directory entries are rejected deterministically without global invalidation sweeps.
- **Pluggable Backing Trait**: `onecat-kv` exposes a thin `KvBackingStore` trait (`L2PinnedRam` built-in; L3 NVMe / RDMA backends attach cleanly without modifying L2 CUDA or L4 scheduling).

---

## 3. Dual Memory Layout & Hardware Optimization

| Path | Scope | Host Layout | Transfer Mechanism |
|---|---|---|---|
| **L2 Prefix / Session HiCache** | All 7 model families (`qwen4_moe`, `muse_glimmer`, `gemma4`, `mistral5`, `qwen35_dense`, `deepseek_v41`, `inkling2`) | `page_first`: `[l2_slot][layer][K \| V \| ks \| vs]` | SM70 `onecat_tiered_kv_pack_blocks` / `unpack_blocks` gathers/scatters across all layers on GPU (900 GB/s HBM) into a small staging buffer, then issues **1 contiguous multi-MB `cudaMemcpyAsync`** on `dma_stream`. |
| **Active Sparse Host KV** | Sparse-attention families (QSA / DSA: Qwen4-35B, Flash-Next, future DeepSeek-V4.1 / GLM-5.3) | Layer-local compact page: `[layer][phys_page][K \| V \| ks \| vs]` | 100% CUDA-Graph-native GPU 4-way hot directory + O(1) epoch dedup. Hot hits remap `block_table` directly (**0 copies**). Cold misses read 1 contiguous 8–16 KB page burst. Writes go to pinned GPU hot slots + async `dma_stream` write-behind D2H. |

### Single-Process Multi-GPU Advantages (1CatRT V2 Exclusive)
- **NUMA-Local Pinned Allocation**: Each rank's pinned host slab is allocated on the GPU's local PCIe NUMA socket to avoid cross-socket UPI/QPI bandwidth loss on dual-socket 4×/8× V100 servers.
- **Replica-Group Host Deduplication**: Because all TP ranks run in a single process, models with replicated KV heads (`num_kv_heads < tp_size` at `DCP=1`, or MLA) share one host slab per replica group (2×–4× lower host RAM & D2H PCIe traffic).

---

## 4. Six-Layer Module Map

| Layer | Module / File | Role |
|---|---|---|
| **L2** | `csrc/sm70/kernels/attention/tiered_kv.cu` + `include/onecat/ops_attention_tiered_kv.h` | 4-codec `pack_blocks`/`unpack_blocks`, 4-way O(1)-epoch `resolve_hot`, `prepare_write_slots`, and `flush_write_slots` (`max_lmem == 0B`, CUDA-Graph safe, Main/Lane partition aware). |
| **L2.5** | `crates/onecat-sys/src/ffi.rs` + `abi_layout_tests.rs`, `crates/onecat-ops/src/attention.rs` | ABI `20305` 3-way layout-verified descriptors and safe Rust wrappers. |
| **L3 Plan & KV** | `crates/onecat-plan/src/host_kv_budget.rs`, `crates/onecat-kv/src/{block_pool.rs,hicache.rs,backing.rs}` | Generic 4-codec Host KV capacity planner, 3-state block tracking with monotonic `u64` generations, and `KvBackingStore` trait. |
| **L3 Models** | `crates/onecat-models/src/blocks/{kv_arena.rs,tiered_kv.rs}` + thin model glue (`qwen4_moe/tiered_kv.rs`) | Batched `page_first` `PagedKvArena` DMA for all 7 families + `TieredKvBacking` shared block for sparse active Host KV + DFlash2 TQ4-NC INT8 draft codec fix. |
| **L4 Engine** | `crates/onecat-engine/src/engine/host_kv_slab.rs` | NUMA-local, replica-deduplicated `RankHostKvSlab` with batched `page_first` evict/prefetch and zero `ModelFamily::` branching. |
| **L5 CLI / Serve** | `crates/onecat-cli`, `crates/onecat-serve` | Unified `--hicache-gb` budget, status telemetry (`l1_gpu_tokens`, `l2_host_tokens`, `hot_hit_rate`). |

### Shared host segments

Qwen4 MoE shares the RAM left after active KV allocation when both target and native MTP use tiered KV, TP4/DCP2 is active, the prefill lane is disabled and both host prefix and state caches are enabled. This keeps active capacity fixed. Each reusable segment holds one recurrent checkpoint or a set of history rows. A row contains the local indices of both DCP owners and the KV payload of the local owner. The existing transfer path copies that payload.

The scheduler exchanges at most one segment per dispatch, protects readers and pending writes, and reuses invalid or redundant state first. If ranks disagree on geometry, history and state spill are disabled together. The engine keeps the existing separate budgets and copy offsets on other configurations or if the remaining budget cannot hold three page-aligned segments with at least one complete row each.

### Rebinding retained KV pages

With the same geometry, `ONECAT_RAM_POOL=bind` opts into page rebinding. The target and native draft use one mapped body per physical page. The device follows a page table shared by these layers. On restore, a new virtual block can reference a retained page owned by the same DCP rank. The next writable generation takes a spare page. Before a history segment becomes state storage again, surviving readers are moved together to pages outside that segment.

The default remains the per-layer copy path. Rebinding trades host payload copies for device table updates and occasional relocation. Index rows and state transfers still move. Rebuild the runtime and backend together after the descriptor change.
