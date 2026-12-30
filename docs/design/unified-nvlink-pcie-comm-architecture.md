# 1CatRT V2 Unified NVLink + PCIe First-Class Communication Architecture

> Canonical design specification for **1CatRT V2 Unified NVLink + PCIe Collectives**, ensuring full-mesh NVLink, direct PCIe P2P (`PIX`/`PXB`), and host-mapped PCIe coexist as first-class citizens under one transport-agnostic L2/L3 engine — eliminating per-model PCIe forks and PCIe performance cliffs with zero NVLink regression.

---

## 1. Design Goals & Hard Invariants

1. **Zero NVLink Regression**:
   - Full-mesh NVLink (`NVLINK_MESH` / `NVLINK_DUAL_ISLAND`) retains 100% of existing zero-barrier DirectPush, 1-RTT LL AllReduce, 1-kernel PUSH RS+Norm+AG, and 1-hop `P2pLlHandle` fast paths untouched.
2. **Transport Isolation Strictly at L1 (`csrc/core/comm/`)**:
   - Upper model families (`crates/onecat-models/`) and L2 compute kernels (`csrc/{sm70,sm86}/kernels/`) remain 95%+ shared with zero PCIe-specific model forks.
   - L1 resolves an explicit 6-value `OnecatCommTransport` once at communicator creation and dispatches collectives internally by `(transport, bytes, is_capturing)`.
3. **Information-Theoretic Minimum PCIe Prefill Bandwidth + Zero Extra VRAM**:
   - **`PCIE_HOST_MAPPED`**: Pipelined fixed-ring D2H → multi-threaded host AVX2/F16C L3/DDIO reduction (bit-exact to `rs_ag_order.cuh`, including `-0.0` and canonical NaNs) → full-duplex H2D (`1× B` D2H + `1× B` H2D, `0 B` GPU VRAM, `0%` SM occupancy, enabled by default).
   - **`PCIE_DIRECT_P2P`**: Pipelined `cudaMemcpyPeerAsync` Reduce-Scatter + local GPU shard sum + `cudaMemcpyPeerAsync` All-Gather (1-hop PCIe switch DMA, `0 B` extra VRAM via existing double-buffered `stage_in`, `>95%` SMs free, enabled by default).
4. **CUDA-Graph-Safe PCIe Decode & Speculative Verify**:
   - Eliminates the `M > 16` fused AR+RMSNorm cliff by using grid-stride `<= 16`-CTA fused kernels up to `M <= 128` (Green-Context safe).
   - **`PCIE_HOST_MAPPED` Shared-Host-RAM RS+Norm+AG** (TP4/TP8, `M = 16..128`): exploits shared pinned host memory so each rank writes `0.75 B + 0.25 B = 1.0 B` D2H and reads `0.75 B + 0.75 B = 1.5 B` H2D (`2.5 B` total vs `4.0 B` OneShot; `2×` lower H2D reads inside CUDA Graphs) while maintaining replicated `residual_inout` across ranks.
   - Unifies sharded greedy LM-head argmax onto single-RTT `onecat_comm_top1x_argmax_split` across NVLink, PCIe P2P, and Host-Mapped PCIe (eliminating double `all_gather` + `reduce_local_argmax`).
5. **Single Unified Overlap Engine for Both NVLink & PCIe (Phase 2)**:
   - L1 exposes transport-agnostic two-phase async collectives (`onecat_comm_all_reduce_begin` / `onecat_comm_all_reduce_end` returning an opaque `uint64_t` token) implemented by cross-device `cudaEvent`-synchronized `cudaMemcpyPeerAsync` RS+AG on `NVLINK_MESH`/`PCIE_DIRECT_P2P` (zero `libcuda` dlopen, zero SM polling, `0 B` extra VRAM over `stage_in`) and NUMA-pinned persistent `CommWorker` threads with L3/DDIO-hot 4×512 KiB rings on `PCIE_HOST_MAPPED` (`100%` compute/comm overlap).
   - L2 exposes `onecat_gemm_nvfp4_cached` (`KeepDequant` workspace cache mode) so splitting a chunk across two parts dequantizes each NVFP4 weight matrix only once per layer.
   - L3 provides one shared `blocks/two_part_prefill.rs` scheduler (`TwoPartPolicy::{PcieOnly, PcieAndNvlink}`, causal ragged/straddling sequence splitter, workspace-packed `0 B` extra VRAM buffers, 8-step FIFO `run_two_part_layers`) on a **single compute stream / single session** (`0%` KV cache loss). Dense hybrid/GQA families (`qwen35_dense` and `llama_qwen`) use `TwoPartPolicy::PcieOnly` (`M >= 256` on PCIe) so NVLink keeps its 1-kernel PUSH RS+Norm+AG SP-residual path with zero regression while PCIe gets full `~4×` overlap speedup.
6. **Full V2 Architectural Compliance**:
   - Acyclic 6-layer stack, pure-C ABI (`csrc/core/include/onecat/comm.h`), 1:1 FFI parity, zero `unsafe` in upper Rust crates, zero `getenv()` in `csrc/*/kernels/`, `max_lmem == 0B` on SM70, SM75 & SM86, 22/22 hygiene gates green.

---

## 2. Explicit L1 Transport Taxonomy

| `OnecatCommTransport` | Detection Condition | Prefill Large Collective (`>= threshold`, non-Graph) | Decode / Graph Collective |
|---|---|---|---|
| `SINGLE_GPU` | `world_size == 1` | Local D2D noop | Local D2D noop |
| `NVLINK_MESH` | `all_p2p && native_atomic_mesh` | 1-kernel PUSH RS+Norm+AG / `p2p_rs_ag` (+ Phase 2 async Peer-DMA) | 1-stage DirectPush / 1-RTT LL-AR / 1-hop `P2pLlHandle` |
| `NVLINK_DUAL_ISLAND` | 8-GPU 2×4 NVLink cube-mesh | `bridge8` NVLink collectives | `bridge8` LL / `top1x` |
| `PCIE_DIRECT_P2P` | `all_p2p && !native_atomic_mesh` | **Default-ON** Pipelined `cudaMemcpyPeerAsync` RS+AG DMA (0B extra VRAM) | Barrier-fenced fused AR+RMSNorm (`M<=128`) + fenced `top1x` (zero non-atomic 16B sentinel races) |
| `PCIE_HOST_MAPPED` | `!all_p2p && host_mapped` | **Default-ON** Pipelined D2H → Host AVX2/F16C L3/DDIO Reduce → Full-Duplex H2D (0B VRAM) | Fused AR+RMSNorm (`M<=128`) + Shared-Host-RAM RS+Norm+AG (`M=16..128`, `2.5×B`) + fenced `top1x` |
| `NCCL` | Multi-node / non-mappable fallback | `ncclAllReduce` over IB/RoCE | `ncclAllReduce` |

### Resource & Safety Fixes Enforced by Tier
- **Sentinel-Race Guard**: `p2p_ll_allreduce_kernel` and `p2p_ll_allgather_fp_kernel` are strictly gated on `comm->has_nvlink_p2p` (never bare `g.all_p2p`). `p2p_top1x_argmax_kernel` selects system-fenced 32-bit release/acquire (`FENCED_TX = true`) for both `PCIE_DIRECT_P2P` and `PCIE_HOST_MAPPED`.
- **Tier-Scoped Buffer Allocation**: `push_buf`, `ll_ar_buf`, and `sh_ll_buf` are allocated only on NVLink tiers, reclaiming `36–108 MiB/GPU` VRAM on `PCIE_DIRECT_P2P` and `144–288 MiB` pinned host RAM on `PCIE_HOST_MAPPED`.

---

## 3. Bit-Exact Determinism Contract

Host-side AVX2/F16C reduction and PCIe Peer-DMA reduction obey `csrc/core/comm/rs_ag_order.cuh` identically to the GPU RS+AG kernels:
1. Rank summation runs strictly in order `0 .. W-1` in FP32, rounded once to FP16 via IEEE-754 round-to-nearest-even (`_MM_FROUND_TO_NEAREST_INT`).
2. Leading `rs_ag_rank0_seeded(dtype, count, vec16)` elements initialize the accumulator from rank 0; remaining elements initialize from `+0.0f` (matching `-0.0` sign semantics).
3. Any NaN sum is canonicalized to positive quiet NaN (`0x7FFFFFFF` FP32 / `0x7FFF` FP16) via vector `vcmpps UNORD` + `vblendvps`, matching Volta/Ampere PTX `add.f32` + `cvt.rn.f16.f32` bit-for-bit across all finite, subnormal, signed-zero, Inf, and random-payload NaN inputs.
4. Multi-socket NUMA hosts automatically allocate `host_in` and per-socket `host_out` rings on each GPU's own PCIe NUMA node (via Linux sysfs + `sched_setaffinity`, zero external deps) and dual-store the reduced AVX2 output to each socket's ring so every GPU pulls H2D 100% locally with zero cross-UPI H2D DMA traffic.

---

## 4. Phased Delivery & Dual-Track Verification

- **Phase 1 (L1 Transport + Decode + L2/Plan Unification)**: `OnecatCommTransport`, sentinel-race & buffer fixes, default-ON Host AVX2/F16C + Peer-DMA Copy Engine, `M<=128` fused AR+RMSNorm + Shared-Host-RAM RS+Norm+AG, 1-RTT split `top1x_argmax`, unified `nvfp4_qpn2_sota.cu` dispatch, accurate `onecat-plan` telemetry.
- **Phase 2 (Unified Single-Stream Overlap)**: L1 `onecat_comm_all_reduce_begin/end` (Peer-DMA + NUMA-pinned `CommWorker`), L2 `onecat_gemm_nvfp4_cached` (`KeepDequant`), L3 shared `blocks/two_part_prefill.rs` wired into `qwen35_dense` (Main Path + Prefill Lane) and `llama_qwen` (Llama-3 / Qwen2.5 / Qwen3 / Mistral-Dense / DeepSeek-Distill).
- **Phase 3 (MoE & Remaining Families Rollout)**: Extend `blocks/two_part_prefill.rs` across `muse_glimmer`, `mistral5`, and `qwen4_moe`.
- **Dual-Track Gate**: Every phase is verified on the same multi-GPU SXM2 host in both default NVLink mode and physical PCIe mode (`ONECAT_DISABLE_NVLINK=1`) across `test_copy_allreduce` + `test_runtime_comm` (TP2 + TP4), `audit-ptx --strict` (`max_lmem == 0B` across SM70/SM75/SM86), 22/22 hygiene checks, bit-exact greedy parity, and Track A fixed-K throughput.
