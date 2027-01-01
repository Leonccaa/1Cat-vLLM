// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L1 Multi-GPU NVLink P2P & Multi-Node NCCL/IB Collectives C
// ABI.
#ifndef ONECAT_COMM_H
#define ONECAT_COMM_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ONECAT_NCCL_ID_BYTES 128u

// Generates a 128-byte NCCL unique ID on rank 0 for out-of-band broadcast.
OnecatStatus onecat_comm_get_nccl_unique_id(
    uint8_t out_id[ONECAT_NCCL_ID_BYTES]);

// Initializes a communicator supporting both intra-node Full-Mesh NVLink P2P
// and (when world_size > local_size or requested) NCCL over 56G FDR IB.
// `unique_id` may be NULL only when world_size == 1 or intra-node
// single-process P2P.
OnecatStatus onecat_comm_create(OnecatSession sess, int32_t rank,
                                int32_t world_size, int32_t local_rank,
                                int32_t local_world_size,
                                const uint8_t* unique_id_128b,
                                const char* ipc_shm_prefix,
                                OnecatComm* out_comm);

// Single-process collectives use verified full-mesh peer access over
// NVLink or PCIe, falling back to host mapping when available.
OnecatStatus onecat_comm_create_local_p2p(const OnecatSession* sessions,
                                          int32_t world_size,
                                          OnecatComm* out_comms);

void onecat_comm_destroy(OnecatComm comm);
int32_t onecat_comm_rank(OnecatComm comm);
int32_t onecat_comm_world_size(OnecatComm comm);
// NVLink fast-path eligibility. Direct PCIe transport returns false.
bool onecat_comm_has_nvlink_p2p(OnecatComm comm);

// Physical collective transport resolved once at communicator creation.
typedef enum OnecatCommTransport {
  ONECAT_COMM_TRANSPORT_SINGLE_GPU = 0,
  ONECAT_COMM_TRANSPORT_NVLINK_MESH = 1,
  ONECAT_COMM_TRANSPORT_NVLINK_DUAL_ISLAND = 2,
  ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P = 3,
  ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED = 4,
  ONECAT_COMM_TRANSPORT_NCCL = 5
} OnecatCommTransport;

OnecatCommTransport onecat_comm_transport(OnecatComm comm);

// Routes large all-reduces of a PCIe local group (host-mapped or direct PCIe P2P) through the copy
// engines instead of the SM kernels while preserving exact rs_ag_order.cuh bit parity:
// - PCIE_HOST_MAPPED: pipelined D2H -> multi-threaded host AVX2/F16C L3 reduce -> full-duplex H2D
//   (0 B GPU VRAM staging, 1x D2H + 1x H2D traffic, SMs 100% free).
// - PCIE_DIRECT_P2P: pipelined cudaMemcpyPeerAsync RS+AG on the copy engines (0 B extra VRAM).
// Direct PCIe P2P also uses peer copies for AllGather and out-of-place AllToAll with at least
// 1 MiB per slice. In-place AllGather is supported at the local rank's receive offset.
// Enabled by default on PCIe local groups. Smaller and graph-captured operations keep their
// existing dispatch. Every rank toggles this at the same point in its call sequence.
// Requires a non-default stream and at most 4 distinct issuing streams per rank and group; every
// rank calls it from its own thread. ONECAT_ERR_UNSUPPORTED on NVLink, NCCL, or single-GPU comms.
OnecatStatus onecat_comm_set_copy_path(OnecatComm comm, bool enabled);

// High-speed NVLink P2P / NCCL AllReduce (sum) in FP16 or FP32.
OnecatStatus onecat_comm_all_reduce(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t count,
                                    OnecatDtype dtype, OnecatStream stream);

// Transport-agnostic asynchronous copy-engine AllReduce (sum) in FP16 or FP32
// for two-part prefill compute/comm overlap across NVLink full-mesh, direct PCIe
// P2P, and host-mapped PCIe. Returns a non-zero opaque token in `*out_token` to
// pass to `onecat_comm_all_reduce_end` on the same stream (returns `0` when
// `count == 0`, or ONECAT_ERR_UNSUPPORTED on single-GPU, NCCL, dual-island,
// small counts below RS+AG, or during CUDA Graph capture).
// At most 2 tokens may be in flight simultaneously per rank, completed in FIFO
// order across all ranks. In-place `send_buf == recv_buf` is supported.
OnecatStatus onecat_comm_all_reduce_begin(OnecatComm comm, const void* send_buf,
                                          void* recv_buf, size_t count,
                                          OnecatDtype dtype,
                                          OnecatStream stream,
                                          uint64_t* out_token);

OnecatStatus onecat_comm_all_reduce_end(OnecatComm comm, uint64_t token,
                                        OnecatStream stream);

// Broadcast raw bytes from `root_rank` across peers (used by .1cw weight loader
// for 100+ GB/s NVLink shared-weight replication).
OnecatStatus onecat_comm_broadcast(OnecatComm comm, void* buf, size_t nbytes,
                                   int32_t root_rank, OnecatStream stream);

// AllGather along leading dimension (`send_count` elements per rank).
OnecatStatus onecat_comm_all_gather(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t send_count,
                                    OnecatDtype dtype, OnecatStream stream);

// All-to-All personalized exchange: rank `r` sends slice `p` (`slice_count`
// elements of `dtype`) from `send_buf` to rank `p` and receives rank `p`'s
// slice for `r` into slice `p` of `recv_buf`.
OnecatStatus onecat_comm_all_to_all(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t slice_count,
                                    OnecatDtype dtype, OnecatStream stream);

// 1-hop bidirectional NVLink P2P pair exchange (`self <-> peer_rank`).
// When `self_dst != NULL && self_dst != send_buf`, copies `send_buf` into
// `self_dst` in the same register pass as the NVLink push (zero extra reads).
OnecatStatus onecat_comm_pair_exchange(OnecatComm comm, const void* send_buf,
                                       void* recv_buf, void* self_dst,
                                       size_t nbytes, int32_t peer_rank,
                                       OnecatStream stream);

// Point-to-point Send/Recv (for multi-node PP4xTP4 over 56G FDR IB).
OnecatStatus onecat_comm_send(OnecatComm comm, const void* buf, size_t nbytes,
                              int32_t peer_rank, OnecatStream stream);
OnecatStatus onecat_comm_recv(OnecatComm comm, void* buf, size_t nbytes,
                              int32_t peer_rank, OnecatStream stream);

// Fused P2P AllReduce / DirectPush + Residual Add + RMSNorm descriptor.
typedef struct OnecatCommRmsNormDesc {
  void* hidden_inout;
  void* residual_inout;    // Input/output residual (or residual_out for overwrite_res)
  const void* norm_weight;
  void* k16_output;        // Optional K16 output (NULL when unused)
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;
  bool gemma_style;
  bool recv_only;
} OnecatCommRmsNormDesc;

OnecatStatus onecat_comm_all_reduce_rms_norm_fp16(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream);

OnecatStatus onecat_comm_barrier(OnecatComm comm, OnecatStream stream);

// Forgets where the peers keep their buffers. Some collectives ask for that once
// for each buffer of their own rank and never again. Every rank calls this when
// the buffers it used with `comm` are gone, before the first collective with new
// ones. Waits for nothing.
OnecatStatus onecat_comm_forget_buffers(OnecatComm comm);

// Aborts the collectives of the comm's group after a rank failed: every rank
// that waits for data of a peer inside a kernel of the group (graph or not)
// traps well within a second, so its next stream synchronisation reports
// an error instead of hanging. The group is dead afterwards (there is no reset;
// the device contexts of the ranks that waited are unusable too). Only the
// first abort of a group prints who aborted it. Local P2P groups that run their
// collectives on the devices only: ONECAT_ERR_UNSUPPORTED for NCCL and for a
// group that runs them on the host; a single-GPU comm has nothing to abort.
OnecatStatus onecat_comm_abort(OnecatComm comm);

// Direct-push NVLink mailbox + 1-stage fused push-AllReduce-RMSNorm (SM70).
OnecatStatus onecat_comm_get_direct_push_mailbox(
    OnecatComm comm, void** out_slot0_peers, void** out_slot1_peers,
    uint32_t** out_push_gen, int32_t* out_world_size, int32_t* out_rank,
    int64_t* out_max_elems);

OnecatStatus onecat_comm_1stage_push_rms_norm_fp16(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream);

OnecatStatus onecat_comm_prefill_push_rs_rms_norm_ag_fp16(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream);

// Fused AllReduce + gated segment residual add + optional modulated segment
// RMSNorm (FP16). Uses 1-kernel sequence-parallel NVLink PUSH RS+Add+Norm+AG
// when `comm` has verified full-mesh NVLink P2P and `sp_residual` is true, and
// falls back seamlessly on PCIe P2P, host-mapped PCIe, NCCL, and single-GPU
// (`comm == NULL` or `world_size == 1`) with identical numerical semantics.
// When `norm_weight == NULL`, finalizes the residual add (and AllGathers
// `residual_inout` across ranks when NVLink SP is active).
typedef struct OnecatCommSegmentRmsDesc {
  void* hidden_inout;      // [num_tokens, hidden_size] FP16 (in: partial, out: normed if norm_weight != NULL)
  void* residual_inout;    // [num_tokens, hidden_size] FP16 (updated in place)
  const void* gate;        // Optional [hidden_size] (+slot*6*hidden_size) FP16
  const void* norm_weight; // Optional [hidden_size] FP16 (NULL = finalize residual add)
  const void* modulation;  // Optional [2*hidden_size] (+slot*6*hidden_size) FP16
  const int32_t* row_slots; // Optional [num_tokens] INT32 slot indices (NULL = row < prefix ? 1 : 0)
  int32_t num_tokens;
  int32_t hidden_size;
  int32_t prefix;
  float eps;
  bool sp_residual;
} OnecatCommSegmentRmsDesc;

OnecatStatus onecat_comm_all_reduce_segment_rms_fp16(
    OnecatComm comm, const OnecatCommSegmentRmsDesc* desc, OnecatStream stream);

// Wave-3 Low-Latency NVLink P2P Collectives & Mailbox Primitives.
OnecatStatus onecat_comm_1stage_push_rms_norm_fp16_overwrite_res(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream);

// 1-stage zero-barrier sentinel-push AllReduce + fused post-RMSNorm + residual
// add + next pre-RMSNorm (sandwich-norm, FP16, optional K16-packed twin output).
typedef struct OnecatCommSandwichNormDesc {
  void* hidden_inout;            // [num_tokens, hidden_size] FP16 (in: partial, out: next normed)
  void* residual_inout;          // [num_tokens, hidden_size] FP16 (updated in place)
  const void* post_norm_weight;  // [hidden_size] FP16
  const void* next_norm_weight;  // [hidden_size] FP16
  void* k16_output;              // Optional K16 output of `hidden_inout` (NULL when unused)
  int32_t num_tokens;
  int32_t hidden_size;
  float post_eps;
  float next_eps;
  bool post_gemma_style;
  bool next_gemma_style;
  bool recv_only;
} OnecatCommSandwichNormDesc;

OnecatStatus onecat_comm_1stage_push_sandwich_norm_fp16(
    OnecatComm comm, const OnecatCommSandwichNormDesc* desc, OnecatStream stream);

// The same step for prompts of any length (full-mesh NVLink, 2 or 4 ranks):
// every rank reads the peers' partial sums of its own ceil(num_tokens / ranks)
// rows straight out of their `hidden_inout`, finishes them and writes them into
// all ranks' `hidden_inout`. Only its own rows of `residual_inout` are updated;
// `hidden_inout` must be the same buffer of a rank whenever its address is.
// `k16_output` and `recv_only` are not supported.
OnecatStatus onecat_comm_prefill_sandwich_norm_fp16(
    OnecatComm comm, const OnecatCommSandwichNormDesc* desc, OnecatStream stream);

// The same step in the way of onecat_comm_all_reduce_begin: the copy engines
// carry the rows while the stream goes on with other work. `begin` sends the
// partial sums to the ranks that finish the rows, `finish` sums and norms a
// rank's own rows on `stream` and sends them to all, and
// onecat_comm_all_reduce_end waits for the others' (and does what `finish` does
// if it was not called). At most 2 of both kinds in flight. Full-mesh NVLink or
// direct PCIe P2P, 2 or 4 ranks, not in a graph. Each rank finishes
// ceil(num_tokens / ranks) rows, at most 32 MiB / (ranks - 1) of them, and only
// those rows of its `residual_inout` are updated. `residual_out` (optional, on
// all ranks or none) takes the finished residual of all rows, laid out like
// `residual_inout`.
OnecatStatus onecat_comm_sandwich_norm_begin(
    OnecatComm comm, const OnecatCommSandwichNormDesc* desc, void* residual_out,
    OnecatStream stream, uint64_t* out_token);
OnecatStatus onecat_comm_sandwich_norm_finish(OnecatComm comm, uint64_t token,
                                              OnecatStream stream);

// 1-stage zero-barrier sentinel-push AllReduce + multi-stream wide residual
// write + optional dual-read RMSNorm (FP16).
typedef struct OnecatCommWideResDesc {
  const void* streams_in;       // [num_tokens, num_streams, hidden_size] FP16
  void* streams_out;            // [num_tokens, num_streams, hidden_size] FP16 (may alias streams_in)
  const void* update_partial;   // [num_tokens, hidden_size] FP16 rank-local partial update
  const float* write_logit;     // [num_streams] FP32
  const float* retention_logit; // [num_streams] FP32
  const float* read_logit1;     // [num_streams] FP32 (NULL to skip read1)
  const void* norm_weight1;     // [hidden_size] FP16
  void* out1;                   // [num_tokens, hidden_size] FP16
  const float* read_logit2;     // [num_streams] FP32 (NULL to skip read2)
  const void* norm_weight2;     // [hidden_size] FP16
  void* out2;                   // [num_tokens, hidden_size] FP16
  int32_t num_tokens;
  int32_t num_streams;
  int32_t hidden_size;
  float max_forget;
  float eps1;
  float eps2;
} OnecatCommWideResDesc;

OnecatStatus onecat_comm_1stage_push_wide_res_rmsnorm_fp16(
    OnecatComm comm, const OnecatCommWideResDesc* desc, OnecatStream stream);

OnecatStatus onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16(
    OnecatComm comm, const OnecatCommWideResDesc* desc, OnecatStream stream);

// 1-stage zero-barrier sentinel-push AllReduce + deterministic FP32 MoE
// route-sum + RMSNorm (FP16 output, decode M <= 32, top_k <= 32).
typedef struct OnecatCommMoeRouteSumRmsNormDesc {
  const float* down_f32;        // [num_tokens, top_k, hidden_size] FP32
  const int32_t* expert_ids;    // [num_tokens, top_k] INT32
  const float* expert_weights;  // [num_tokens, top_k] FP32
  const void* norm_weight;      // [hidden_size] FP16
  void* output;                 // [num_tokens, hidden_size] FP16
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  float eps;
} OnecatCommMoeRouteSumRmsNormDesc;

OnecatStatus onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16(
    OnecatComm comm, const OnecatCommMoeRouteSumRmsNormDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_comm_top1x_argmax(OnecatComm comm, const void* local_packed,
                                      int32_t* out_ids, int32_t num_rows,
                                      OnecatStream stream);

// 1-RTT greedy Top-1 argmax over separate local_vals (FP32) and local_ids (INT32)
// arrays across TP2/TP4/TP8 (NVLink & direct PCIe P2P) and TP2/TP4 (host-mapped PCIe).
OnecatStatus onecat_comm_top1x_argmax_split(OnecatComm comm,
                                            const float* local_vals,
                                            const int32_t* local_ids,
                                            int32_t* out_ids, int32_t num_rows,
                                            OnecatStream stream);

OnecatStatus onecat_p2p_ll_init(OnecatComm comm, void** out_handle);
void onecat_p2p_ll_release(void* handle);
OnecatStatus onecat_p2p_ll_get_bufs(void* handle, void* out_bufs);

OnecatStatus onecat_p2p_ll_top1x(void* handle,
                                 const void* local_vals_or_packed,
                                 const int32_t* local_ids, int32_t* out_ids,
                                 void* out_gather_packed, int32_t num_rows,
                                 OnecatStream stream);

typedef struct OnecatP2pArConvRmsNormDesc {
  const void* partial;
  const void* delta;
  const void* base;
  const void* residual_f32;
  const void* norm_weight;
  const void* row_scales;
  void* out_norm;
  void* out_res_f32;
  int32_t num_tokens;
  int32_t hidden_size;  // <= 0 defaults to 2048
  int32_t block_size;
  int32_t d_stride0;
  int32_t d_stride1;
  float residual_scale;
  float eps;
} OnecatP2pArConvRmsNormDesc;

// `out_norm` must not lie over `partial`: a row also reads the one before it.
OnecatStatus onecat_p2p_ll_ar_conv_rmsnorm(
    void* handle, const OnecatP2pArConvRmsNormDesc* desc, OnecatStream stream);

OnecatStatus onecat_p2p_ll_all_gather_cols_fp16(
    void* handle, const void* local_in, void* out_full, int32_t num_rows,
    int32_t local_cols, OnecatStream stream);

OnecatStatus onecat_p2p_ll_vocab_embed_rmsnorm(
    void* handle, const int32_t* token_ids, const void* embed_weight,
    const void* norm_weight, void* out_norm, float* out_res_f32,
    int32_t num_tokens, int32_t hidden_size, int32_t vocab_local,
    int32_t vocab_offset, float eps, OnecatStream stream);

OnecatStatus onecat_p2p_ll_topk_merge(
    void* handle, const float* local_vals, const int32_t* local_ids,
    float* out_vals, int32_t* out_ids, int32_t num_rows, int32_t top_k,
    OnecatStream stream);


typedef struct OnecatCommQkvRecvSplitRmsNormDesc {
  const void* local_in_fp16;      // [num_tokens, q_lora_rank + kv_dim] FP16 local escaped partial
  const void* q_norm_weight_fp16; // [q_lora_rank] FP16
  void* out_q_latent_fp16;        // [num_tokens, q_lora_rank] FP16
  void* out_kv_raw_fp16;          // [num_tokens, kv_dim] FP16
  int32_t num_tokens;
  int32_t q_lora_rank;
  int32_t kv_dim;
  float eps;
} OnecatCommQkvRecvSplitRmsNormDesc;

OnecatStatus onecat_comm_1stage_qkv_recv_split_rmsnorm_fp16(
    OnecatComm comm, const OnecatCommQkvRecvSplitRmsNormDesc* desc,
    OnecatStream stream);

typedef struct OnecatCommPushRmsNormF32Desc {
  float* src_f32;                 // [num_tokens, hidden_size] FP32 local partial
  void* hidden_out_fp16;          // [num_tokens, hidden_size] FP16 normed output
  void* residual_inout_fp16;      // [num_tokens, hidden_size] FP16 residual (updated in-place)
  const void* norm_weight_fp16;   // [hidden_size] FP16
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;
  bool zero_src_f32;              // If true, zeroes src_f32[0..num_tokens*hidden_size) after read
} OnecatCommPushRmsNormF32Desc;

OnecatStatus onecat_comm_1stage_push_rms_norm_f32_in(
    OnecatComm comm, const OnecatCommPushRmsNormF32Desc* desc,
    OnecatStream stream);

// Fused MoE route-sum (FP16 down_slots + optional FP16 shared -> FP32) +
// TP4 NVLink Pipelined RS-AG FP32 AllReduce (bit-exact FP32 across arbitrary M,
// automatically chunked to fit stage_in/stage_out).
// Returns ONECAT_ERR_UNSUPPORTED if comm is not TP4 full-mesh NVLink P2P
// (caller falls back cleanly to route_sum + all_reduce).
OnecatStatus onecat_comm_p2p_moe_route_sum_allreduce_fp32(
    OnecatComm comm, const void* down_slots_fp16, const int32_t* inv_perm,
    const void* shared_out_fp16, float* out_fp32, int32_t num_tokens,
    int32_t hidden_size, int32_t top_k, OnecatStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_COMM_H
