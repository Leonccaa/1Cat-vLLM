// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Deterministic SM70 CTest for Unified Tiered Host KV & Page-First Batched HiCache:
//   1. page_first pack/unpack roundtrip across all 4 codecs (FP16/FP8/INT8/TQ4-NC) + DCP skip
//   2. prepare_writes + flush_writes + resolve_read across all 4 codecs, DCP1/DCP2,
//      multi-token same-page writes, mid-page resume, hot eviction & reload, Main/Lane
//      partition isolation, generation invalidation, and u32 epoch wrap-around.

#include "onecat/ops_attention_tiered_kv.h"
#include "onecat/runtime.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(expr)                                                  \
  do {                                                                    \
    cudaError_t _e = (expr);                                              \
    if (_e != cudaSuccess) {                                              \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                   cudaGetErrorString(_e));                               \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

#define CHECK_OC(expr)                                                    \
  do {                                                                    \
    OnecatStatus _s = (expr);                                             \
    if (_s != ONECAT_OK) {                                                \
      std::fprintf(stderr, "Onecat error %s:%d: status=%d msg=%s\n",      \
                   __FILE__, __LINE__, static_cast<int>(_s),              \
                   onecat_last_error());                                  \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

// The test fills and clears device buffers with cudaMemcpy / cudaMemset on the legacy
// default stream; a memset or a small upload can return before the device has executed it.
// The session compute stream is non-blocking and does not wait for the default stream,
// so a kernel launched on it can run before such a write and be overwritten by it.
// Called before every library call that follows default-stream writes.
static void drain_default_stream() {
  CHECK_CUDA(cudaDeviceSynchronize());
}

static void test_pack_unpack_codec(OnecatStream stream, const char* name,
                                   int32_t data_bytes, int32_t scale_bytes) {
  constexpr int32_t kLayers = 6;
  constexpr int32_t kTotalBlocks = 12;
  constexpr int32_t kBatch = 5;
  const int32_t ids_host[kBatch] = {0, 3, -1, 7, 11};

  std::vector<void*> k_ptrs(kLayers), v_ptrs(kLayers);
  std::vector<void*> ks_ptrs(kLayers, nullptr), vs_ptrs(kLayers, nullptr);
  std::vector<std::vector<uint8_t>> ref_k(kLayers), ref_v(kLayers);
  std::vector<std::vector<uint8_t>> ref_ks(kLayers), ref_vs(kLayers);

  for (int32_t l = 0; l < kLayers; ++l) {
    ref_k[l].resize(static_cast<size_t>(kTotalBlocks) * data_bytes);
    ref_v[l].resize(static_cast<size_t>(kTotalBlocks) * data_bytes);
    for (size_t i = 0; i < ref_k[l].size(); ++i) {
      ref_k[l][i] = static_cast<uint8_t>((i * 13 + l * 31 + 7) & 0xFF);
      ref_v[l][i] = static_cast<uint8_t>((i * 17 + l * 29 + 3) & 0xFF);
    }
    CHECK_CUDA(cudaMalloc(&k_ptrs[l], ref_k[l].size()));
    CHECK_CUDA(cudaMalloc(&v_ptrs[l], ref_v[l].size()));
    CHECK_CUDA(cudaMemcpy(k_ptrs[l], ref_k[l].data(), ref_k[l].size(),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(v_ptrs[l], ref_v[l].data(), ref_v[l].size(),
                          cudaMemcpyHostToDevice));
    if (scale_bytes > 0) {
      ref_ks[l].resize(static_cast<size_t>(kTotalBlocks) * scale_bytes);
      ref_vs[l].resize(static_cast<size_t>(kTotalBlocks) * scale_bytes);
      for (size_t i = 0; i < ref_ks[l].size(); ++i) {
        ref_ks[l][i] = static_cast<uint8_t>((i * 7 + l * 19 + 11) & 0xFF);
        ref_vs[l][i] = static_cast<uint8_t>((i * 11 + l * 23 + 5) & 0xFF);
      }
      CHECK_CUDA(cudaMalloc(&ks_ptrs[l], ref_ks[l].size()));
      CHECK_CUDA(cudaMalloc(&vs_ptrs[l], ref_vs[l].size()));
      CHECK_CUDA(cudaMemcpy(ks_ptrs[l], ref_ks[l].data(), ref_ks[l].size(),
                            cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy(vs_ptrs[l], ref_vs[l].data(), ref_vs[l].size(),
                            cudaMemcpyHostToDevice));
    }
  }

  void** d_k_ptrs = nullptr;
  void** d_v_ptrs = nullptr;
  void** d_ks_ptrs = nullptr;
  void** d_vs_ptrs = nullptr;
  int32_t* d_ids = nullptr;
  void* d_stage = nullptr;
  const size_t layer_stride =
      2ULL * (static_cast<size_t>(data_bytes) + static_cast<size_t>(scale_bytes));
  const size_t block_stride = static_cast<size_t>(kLayers) * layer_stride;
  CHECK_CUDA(cudaMalloc(&d_k_ptrs, kLayers * sizeof(void*)));
  CHECK_CUDA(cudaMalloc(&d_v_ptrs, kLayers * sizeof(void*)));
  CHECK_CUDA(cudaMemcpy(d_k_ptrs, k_ptrs.data(), kLayers * sizeof(void*),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_v_ptrs, v_ptrs.data(), kLayers * sizeof(void*),
                        cudaMemcpyHostToDevice));
  if (scale_bytes > 0) {
    CHECK_CUDA(cudaMalloc(&d_ks_ptrs, kLayers * sizeof(void*)));
    CHECK_CUDA(cudaMalloc(&d_vs_ptrs, kLayers * sizeof(void*)));
    CHECK_CUDA(cudaMemcpy(d_ks_ptrs, ks_ptrs.data(), kLayers * sizeof(void*),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vs_ptrs, vs_ptrs.data(), kLayers * sizeof(void*),
                          cudaMemcpyHostToDevice));
  }
  CHECK_CUDA(cudaMalloc(&d_ids, kBatch * sizeof(int32_t)));
  CHECK_CUDA(cudaMemcpy(d_ids, ids_host, kBatch * sizeof(int32_t),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMalloc(&d_stage, kBatch * block_stride));
  CHECK_CUDA(cudaMemset(d_stage, 0, kBatch * block_stride));

  OnecatTieredKvPackDesc desc{};
  desc.layer_k_ptrs = d_k_ptrs;
  desc.layer_v_ptrs = d_v_ptrs;
  desc.layer_ks_ptrs = d_ks_ptrs;
  desc.layer_vs_ptrs = d_vs_ptrs;
  desc.phys_block_ids = d_ids;
  desc.packed_staging = d_stage;
  desc.num_blocks = kBatch;
  desc.num_layers = kLayers;
  desc.data_bytes_per_block = data_bytes;
  desc.scale_bytes_per_block = scale_bytes;
  desc.pack_to_staging = 1;
  drain_default_stream();
  CHECK_OC(onecat_tiered_kv_pack_blocks(&desc, stream));
  CHECK_CUDA(cudaDeviceSynchronize());

  // Zero destination blocks in arena and unpack back.
  for (int32_t l = 0; l < kLayers; ++l) {
    CHECK_CUDA(cudaMemset(k_ptrs[l], 0, ref_k[l].size()));
    CHECK_CUDA(cudaMemset(v_ptrs[l], 0, ref_v[l].size()));
    if (scale_bytes > 0) {
      CHECK_CUDA(cudaMemset(ks_ptrs[l], 0, ref_ks[l].size()));
      CHECK_CUDA(cudaMemset(vs_ptrs[l], 0, ref_vs[l].size()));
    }
  }
  desc.pack_to_staging = 0;
  drain_default_stream();
  CHECK_OC(onecat_tiered_kv_pack_blocks(&desc, stream));
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<uint8_t> got_k(ref_k[0].size()), got_v(ref_v[0].size());
  std::vector<uint8_t> got_ks(scale_bytes > 0 ? ref_ks[0].size() : 0);
  std::vector<uint8_t> got_vs(scale_bytes > 0 ? ref_vs[0].size() : 0);
  for (int32_t l = 0; l < kLayers; ++l) {
    CHECK_CUDA(cudaMemcpy(got_k.data(), k_ptrs[l], got_k.size(),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_v.data(), v_ptrs[l], got_v.size(),
                          cudaMemcpyDeviceToHost));
    if (scale_bytes > 0) {
      CHECK_CUDA(cudaMemcpy(got_ks.data(), ks_ptrs[l], got_ks.size(),
                            cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(got_vs.data(), vs_ptrs[l], got_vs.size(),
                            cudaMemcpyDeviceToHost));
    }
    for (int32_t b = 0; b < kBatch; ++b) {
      const int32_t pb = ids_host[b];
      if (pb < 0) continue;
      const size_t off = static_cast<size_t>(pb) * data_bytes;
      if (std::memcmp(got_k.data() + off, ref_k[l].data() + off, data_bytes) != 0 ||
          std::memcmp(got_v.data() + off, ref_v[l].data() + off, data_bytes) != 0) {
        std::fprintf(stderr, "FAIL pack/unpack %s layer=%d pb=%d data mismatch\n",
                     name, l, pb);
        std::exit(1);
      }
      if (scale_bytes > 0) {
        const size_t soff = static_cast<size_t>(pb) * scale_bytes;
        if (std::memcmp(got_ks.data() + soff, ref_ks[l].data() + soff, scale_bytes) != 0 ||
            std::memcmp(got_vs.data() + soff, ref_vs[l].data() + soff, scale_bytes) != 0) {
          std::fprintf(stderr, "FAIL pack/unpack %s layer=%d pb=%d scale mismatch\n",
                       name, l, pb);
          std::exit(1);
        }
      }
    }
  }

  for (int32_t l = 0; l < kLayers; ++l) {
    cudaFree(k_ptrs[l]);
    cudaFree(v_ptrs[l]);
    if (ks_ptrs[l]) cudaFree(ks_ptrs[l]);
    if (vs_ptrs[l]) cudaFree(vs_ptrs[l]);
  }
  cudaFree(d_k_ptrs);
  cudaFree(d_v_ptrs);
  if (d_ks_ptrs) cudaFree(d_ks_ptrs);
  if (d_vs_ptrs) cudaFree(d_vs_ptrs);
  cudaFree(d_ids);
  cudaFree(d_stage);
  std::printf("PASS pack/unpack [%s]\n", name);
}

static void test_active_tiered_lifecycle(OnecatStream stream, const char* name,
                                         int32_t data_bytes, int32_t scale_bytes,
                                         int32_t dcp_size, int32_t dcp_rank) {
  constexpr int32_t kBlockSize = 16;
  constexpr int32_t kHotCap = 4;      // Tiny hot pool to force real evictions!
  constexpr int32_t kHostPages = 16;  // 4x overflow over GPU hot pool
  const int32_t kVirtDummy = kHostPages * dcp_size;
  const size_t page_stride =
      2ULL * (static_cast<size_t>(data_bytes) + static_cast<size_t>(scale_bytes));

  void* d_hot_k = nullptr;
  void* d_hot_v = nullptr;
  float* d_hot_ks = nullptr;
  float* d_hot_vs = nullptr;
  void* h_host_pages = nullptr;
  uint64_t* d_gens = nullptr;
  uint64_t* d_tags = nullptr;
  int32_t* d_owners = nullptr;
  uint32_t* d_pin_ep = nullptr;
  uint32_t* d_wr_ep = nullptr;
  int32_t* d_pb_slot = nullptr;
  uint32_t* d_seen_ep = nullptr;
  int32_t* d_miss = nullptr;
  uint32_t* d_hdr = nullptr;
  uint64_t* d_cnt = nullptr;

  CHECK_CUDA(cudaMalloc(&d_hot_k, static_cast<size_t>(kHotCap + 1) * data_bytes));
  CHECK_CUDA(cudaMalloc(&d_hot_v, static_cast<size_t>(kHotCap + 1) * data_bytes));
  CHECK_CUDA(cudaMemset(d_hot_k, 0, static_cast<size_t>(kHotCap + 1) * data_bytes));
  CHECK_CUDA(cudaMemset(d_hot_v, 0, static_cast<size_t>(kHotCap + 1) * data_bytes));
  if (scale_bytes > 0) {
    CHECK_CUDA(cudaMalloc(&d_hot_ks, static_cast<size_t>(kHotCap + 1) * scale_bytes));
    CHECK_CUDA(cudaMalloc(&d_hot_vs, static_cast<size_t>(kHotCap + 1) * scale_bytes));
    CHECK_CUDA(cudaMemset(d_hot_ks, 0, static_cast<size_t>(kHotCap + 1) * scale_bytes));
    CHECK_CUDA(cudaMemset(d_hot_vs, 0, static_cast<size_t>(kHotCap + 1) * scale_bytes));
  }
  CHECK_CUDA(cudaHostAlloc(&h_host_pages, static_cast<size_t>(kHostPages) * page_stride,
                           cudaHostAllocMapped));
  std::memset(h_host_pages, 0, static_cast<size_t>(kHostPages) * page_stride);

  std::vector<uint64_t> gens_host(kVirtDummy, 1ULL);
  CHECK_CUDA(cudaMalloc(&d_gens, kVirtDummy * sizeof(uint64_t)));
  CHECK_CUDA(cudaMemcpy(d_gens, gens_host.data(), kVirtDummy * sizeof(uint64_t),
                        cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMalloc(&d_tags, kHotCap * sizeof(uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_owners, kHotCap * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_pin_ep, kHotCap * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_wr_ep, kHotCap * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_pb_slot, kHostPages * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_seen_ep, kHostPages * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_miss, 64 * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_hdr, 8 * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_cnt, 8 * sizeof(uint64_t)));

  OnecatTieredKvLayerDesc layer{};
  layer.hot_k = d_hot_k;
  layer.hot_v = d_hot_v;
  layer.hot_ks = d_hot_ks;
  layer.hot_vs = d_hot_vs;
  layer.host_pages_base = h_host_pages;
  layer.generations = d_gens;
  layer.hot_tags = d_tags;
  layer.hot_owners = d_owners;
  layer.hot_pin_epoch = d_pin_ep;
  layer.hot_write_epoch = d_wr_ep;
  layer.pb_to_slot = d_pb_slot;
  layer.seen_epoch = d_seen_ep;
  layer.miss_list = d_miss;
  layer.state_hdr = d_hdr;
  layer.counters = d_cnt;
  layer.lane_boundary = nullptr;
  layer.lane_id = 0;
  layer.hot_capacity = kHotCap;
  layer.host_pages = kHostPages;
  layer.miss_capacity = 64;
  layer.block_size = kBlockSize;
  layer.data_bytes_per_page = data_bytes;
  layer.scale_bytes_per_page = scale_bytes;
  layer.dcp_size = dcp_size;
  layer.dcp_rank = dcp_rank;
  layer.virtual_host_dummy = kVirtDummy;
  layer.phys_hot_dummy = kHotCap;

  drain_default_stream();
  CHECK_OC(onecat_tiered_kv_init_directory(&layer, 0, stream));

  // Write 8 owned host pages (2x hot_capacity!) in batches of 8 tokens per step
  // (exercises multi-token same-page writes + mid-page resume + hot eviction!).
  const int32_t tok_data = data_bytes / kBlockSize;
  const int32_t tok_scale = scale_bytes / kBlockSize;
  int32_t* d_vslots = nullptr;
  int32_t* d_pslots = nullptr;
  CHECK_CUDA(cudaMalloc(&d_vslots, 257 * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_pslots, 257 * sizeof(int32_t)));

  std::vector<uint8_t> expected_host(static_cast<size_t>(kHostPages) * page_stride, 0);
  for (int32_t half = 0; half < 2; ++half) {
    for (int32_t pb = 0; pb < 8; ++pb) {
      const int32_t vb = pb * dcp_size + dcp_rank;
      int32_t h_vslots[8];
      for (int32_t t = 0; t < 8; ++t) {
        h_vslots[t] = vb * kBlockSize + half * 8 + t;
      }
      CHECK_CUDA(cudaMemcpy(d_vslots, h_vslots, sizeof(h_vslots),
                            cudaMemcpyHostToDevice));
      OnecatTieredKvWriteDesc wd{d_vslots, d_pslots, 8};
      drain_default_stream();
      CHECK_OC(onecat_tiered_kv_prepare_writes(&layer, &wd, stream));
      CHECK_CUDA(cudaDeviceSynchronize());

      int32_t h_pslots[8];
      CHECK_CUDA(cudaMemcpy(h_pslots, d_pslots, sizeof(h_pslots),
                            cudaMemcpyDeviceToHost));
      const int32_t hs = h_pslots[0] / kBlockSize;
      if (hs < 0 || hs >= kHotCap) {
        std::fprintf(stderr, "FAIL %s: invalid hot slot %d for pb=%d\n", name, hs, pb);
        std::exit(1);
      }
      for (int32_t t = 0; t < 8; ++t) {
        const int32_t off = half * 8 + t;
        if (h_pslots[t] != hs * kBlockSize + off) {
          std::fprintf(stderr, "FAIL %s: deduplication broke on pb=%d t=%d\n", name, pb, t);
          std::exit(1);
        }
        std::vector<uint8_t> tk(tok_data), tv(tok_data);
        for (int32_t i = 0; i < tok_data; ++i) {
          tk[i] = static_cast<uint8_t>((pb * 37 + off * 13 + i) & 0xFF);
          tv[i] = static_cast<uint8_t>((pb * 53 + off * 17 + i + 9) & 0xFF);
        }
        CHECK_CUDA(cudaMemcpy(
            static_cast<uint8_t*>(d_hot_k) + static_cast<size_t>(h_pslots[t]) * tok_data,
            tk.data(), tok_data, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(
            static_cast<uint8_t*>(d_hot_v) + static_cast<size_t>(h_pslots[t]) * tok_data,
            tv.data(), tok_data, cudaMemcpyHostToDevice));
        uint8_t* exp_p = expected_host.data() + page_stride * pb;
        std::memcpy(exp_p + static_cast<size_t>(off) * tok_data, tk.data(), tok_data);
        std::memcpy(exp_p + data_bytes + static_cast<size_t>(off) * tok_data,
                    tv.data(), tok_data);
        if (scale_bytes > 0) {
          std::vector<uint8_t> tks(tok_scale), tvs(tok_scale);
          for (int32_t i = 0; i < tok_scale; ++i) {
            tks[i] = static_cast<uint8_t>((pb * 11 + off * 5 + i + 1) & 0xFF);
            tvs[i] = static_cast<uint8_t>((pb * 19 + off * 7 + i + 3) & 0xFF);
          }
          CHECK_CUDA(cudaMemcpy(
              reinterpret_cast<uint8_t*>(d_hot_ks) +
                  static_cast<size_t>(h_pslots[t]) * tok_scale,
              tks.data(), tok_scale, cudaMemcpyHostToDevice));
          CHECK_CUDA(cudaMemcpy(
              reinterpret_cast<uint8_t*>(d_hot_vs) +
                  static_cast<size_t>(h_pslots[t]) * tok_scale,
              tvs.data(), tok_scale, cudaMemcpyHostToDevice));
          std::memcpy(exp_p + 2ULL * data_bytes + static_cast<size_t>(off) * tok_scale,
                      tks.data(), tok_scale);
          std::memcpy(exp_p + 2ULL * data_bytes + scale_bytes +
                          static_cast<size_t>(off) * tok_scale,
                      tvs.data(), tok_scale);
        }
      }
      drain_default_stream();
      CHECK_OC(onecat_tiered_kv_flush_writes(&layer, &wd, stream));
      CHECK_CUDA(cudaDeviceSynchronize());
    }
  }

  // Verify ALL 8 pages in Host RAM are 100% bit-exact (including mid-page resume!).
  if (std::memcmp(h_host_pages, expected_host.data(), 8ULL * page_stride) != 0) {
    std::fprintf(stderr, "FAIL %s: flushed host pages mismatch expected!\n", name);
    std::exit(1);
  }

  // Now force u32 epoch wrap-around right before sparse resolve_read!
  uint32_t wrap_ep = 0xFFFFFFFFU;
  CHECK_CUDA(cudaMemcpy(d_hdr + 0, &wrap_ep, sizeof(uint32_t), cudaMemcpyHostToDevice));

  // Resolve sparse Top-K = {0, 1, 2} (evicted cold pages!) into hot pool and verify bit-exact!
  int32_t h_src_bt[16];
  for (int32_t lp = 0; lp < 16; ++lp) {
    h_src_bt[lp] = (lp < 8) ? (lp * dcp_size + dcp_rank) : kVirtDummy;
  }
  int32_t h_topk[3] = {0, 1, 2};
  int32_t h_seq_lens[1] = {8 * kBlockSize};
  int32_t h_qstart[2] = {0, 1};
  int32_t h_qpos[1] = {8 * kBlockSize - 1};
  int32_t *d_src_bt = nullptr, *d_dst_bt = nullptr, *d_topk = nullptr;
  int32_t *d_sl = nullptr, *d_qs = nullptr, *d_qp = nullptr;
  CHECK_CUDA(cudaMalloc(&d_src_bt, sizeof(h_src_bt)));
  CHECK_CUDA(cudaMalloc(&d_dst_bt, sizeof(h_src_bt)));
  CHECK_CUDA(cudaMalloc(&d_topk, sizeof(h_topk)));
  CHECK_CUDA(cudaMalloc(&d_sl, sizeof(h_seq_lens)));
  CHECK_CUDA(cudaMalloc(&d_qs, sizeof(h_qstart)));
  CHECK_CUDA(cudaMalloc(&d_qp, sizeof(h_qpos)));
  CHECK_CUDA(cudaMemcpy(d_src_bt, h_src_bt, sizeof(h_src_bt), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemset(d_dst_bt, 0xFF, sizeof(h_src_bt)));
  CHECK_CUDA(cudaMemcpy(d_topk, h_topk, sizeof(h_topk), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_sl, h_seq_lens, sizeof(h_seq_lens), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_qs, h_qstart, sizeof(h_qstart), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_qp, h_qpos, sizeof(h_qpos), cudaMemcpyHostToDevice));

  OnecatTieredKvResolveDesc rd{};
  rd.src_block_table = d_src_bt;
  rd.dst_block_table = d_dst_bt;
  rd.topk_pages = d_topk;
  rd.seq_lens = d_sl;
  rd.query_start_loc = d_qs;
  rd.query_positions = d_qp;
  rd.num_seqs = 1;
  rd.num_tokens = 1;
  rd.max_blocks_per_seq = 16;
  rd.topk_num_pages = 3;
  rd.is_causal = 1;

  drain_default_stream();
  CHECK_OC(onecat_tiered_kv_resolve_read(&layer, &rd, stream));
  CHECK_CUDA(cudaDeviceSynchronize());

  int32_t h_dst_bt[16];
  CHECK_CUDA(cudaMemcpy(h_dst_bt, d_dst_bt, sizeof(h_dst_bt), cudaMemcpyDeviceToHost));
  std::vector<uint8_t> got_k(data_bytes), got_v(data_bytes);
  for (int32_t i = 0; i < 3; ++i) {
    const int32_t lp = h_topk[i];
    const int32_t rvb = h_dst_bt[lp];
    if (rvb < 0 || (rvb % dcp_size) != dcp_rank) {
      std::fprintf(stderr, "FAIL %s: bad remapped vb=%d for lp=%d\n", name, rvb, lp);
      std::exit(1);
    }
    const int32_t hs = rvb / dcp_size;
    CHECK_CUDA(cudaMemcpy(got_k.data(),
                          static_cast<uint8_t*>(d_hot_k) + static_cast<size_t>(hs) * data_bytes,
                          data_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_v.data(),
                          static_cast<uint8_t*>(d_hot_v) + static_cast<size_t>(hs) * data_bytes,
                          data_bytes, cudaMemcpyDeviceToHost));
    const uint8_t* exp_p = expected_host.data() + page_stride * lp;
    if (std::memcmp(got_k.data(), exp_p, data_bytes) != 0 ||
        std::memcmp(got_v.data(), exp_p + data_bytes, data_bytes) != 0) {
      std::fprintf(stderr, "FAIL %s: reloaded cold page lp=%d mismatch\n", name, lp);
      std::exit(1);
    }
  }

  // Second resolve of the exact same pages MUST be 100% hot hits (0 new misses)!
  uint64_t cnt_before[8], cnt_after[8];
  CHECK_CUDA(cudaMemcpy(cnt_before, d_cnt, sizeof(cnt_before), cudaMemcpyDeviceToHost));
  CHECK_OC(onecat_tiered_kv_resolve_read(&layer, &rd, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(cnt_after, d_cnt, sizeof(cnt_after), cudaMemcpyDeviceToHost));
  if (cnt_after[0] != cnt_before[0] + 3 || cnt_after[1] != cnt_before[1]) {
    std::fprintf(stderr, "FAIL %s: expected 3 hot hits + 0 misses, got +%llu hits +%llu misses\n",
                 name,
                 static_cast<unsigned long long>(cnt_after[0] - cnt_before[0]),
                 static_cast<unsigned long long>(cnt_after[1] - cnt_before[1]));
    std::exit(1);
  }

  // Generation bump on page 0 MUST invalidate hot hit deterministically (1 miss, 2 hits)!
  uint64_t new_gen = 2ULL;
  CHECK_CUDA(cudaMemcpy(d_gens + dcp_rank, &new_gen, sizeof(uint64_t),
                        cudaMemcpyHostToDevice));
  drain_default_stream();
  CHECK_OC(onecat_tiered_kv_resolve_read(&layer, &rd, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  uint64_t cnt_gen[8];
  CHECK_CUDA(cudaMemcpy(cnt_gen, d_cnt, sizeof(cnt_gen), cudaMemcpyDeviceToHost));
  if (cnt_gen[0] != cnt_after[0] + 2 || cnt_gen[1] != cnt_after[1] + 1) {
    std::fprintf(stderr, "FAIL %s: generation bump did not invalidate stale hot page\n", name);
    std::exit(1);
  }

  // Explicit invalidate_pages on page 1 MUST also force 1 miss!
  int32_t inv_vb = 1 * dcp_size + dcp_rank;
  int32_t* d_inv = nullptr;
  CHECK_CUDA(cudaMalloc(&d_inv, sizeof(int32_t)));
  CHECK_CUDA(cudaMemcpy(d_inv, &inv_vb, sizeof(int32_t), cudaMemcpyHostToDevice));
  drain_default_stream();
  CHECK_OC(onecat_tiered_kv_invalidate_pages(&layer, d_inv, 1, stream));
  CHECK_OC(onecat_tiered_kv_resolve_read(&layer, &rd, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  uint64_t cnt_inv[8];
  CHECK_CUDA(cudaMemcpy(cnt_inv, d_cnt, sizeof(cnt_inv), cudaMemcpyDeviceToHost));
  if (cnt_inv[1] != cnt_gen[1] + 1) {
    std::fprintf(stderr, "FAIL %s: invalidate_pages did not force reload\n", name);
    std::exit(1);
  }

  // Only page zero has generation 2. Force cold misses without evicting its
  // secondary copy, then invalidate it and finally retire its index group.
  if (dcp_size == 2 && data_bytes == 4096) {
    auto tail = layer;
    uint8_t* group = nullptr;
    uint32_t* limit = nullptr;
    tail.loan_stride_bytes = static_cast<int32_t>(page_stride) + 16;
    CHECK_CUDA(cudaMalloc(&group, tail.loan_stride_bytes));
    CHECK_CUDA(cudaMemset(group, 0, tail.loan_stride_bytes));
    CHECK_CUDA(cudaMalloc(&limit, sizeof(uint32_t)));
    uint32_t count = 1;
    CHECK_CUDA(
        cudaMemcpy(limit, &count, sizeof(count), cudaMemcpyHostToDevice));
    tail.loan_index = group + tail.loan_stride_bytes;
    tail.loan_limit = limit;
    auto cold_read = [&](uint64_t hits, uint64_t fills) {
      drain_default_stream();
      CHECK_OC(onecat_tiered_kv_init_directory(&tail, 0, stream));
      CHECK_OC(onecat_tiered_kv_resolve_read(&tail, &rd, stream));
      CHECK_CUDA(cudaDeviceSynchronize());
      uint64_t counts[8];
      CHECK_CUDA(
          cudaMemcpy(counts, d_cnt, sizeof(counts), cudaMemcpyDeviceToHost));
      std::vector<uint8_t> copy(page_stride);
      CHECK_CUDA(
          cudaMemcpy(copy.data(), group, page_stride, cudaMemcpyDeviceToHost));
      if (counts[6] != hits || counts[7] != fills ||
          std::memcmp(copy.data(), expected_host.data(), page_stride) != 0) {
        std::fprintf(stderr, "FAIL %s: wrong index tail contents or counters\n",
                     name);
        std::exit(1);
      }
    };
    cold_read(0, 1);
    cold_read(1, 0);
    CHECK_OC(onecat_tiered_kv_invalidate_pages(&tail, d_src_bt, 1, stream));
    cold_read(0, 1);
    CHECK_CUDA(cudaMemset(limit, 0, sizeof(count)));
    cold_read(0, 0);
    cudaFree(limit);
    cudaFree(group);
  }

  if (scale_bytes > 0) {
    auto invalid = layer;
    invalid.scale_bytes_per_page = 32;  // Only eight floats for 16 tokens.
    if (onecat_tiered_kv_init_directory(&invalid, 0, stream) != ONECAT_ERR_INVALID_ARG) {
      std::fprintf(stderr, "FAIL %s: accepted fractional scales per token\n", name);
      std::exit(1);
    }
  }
  if (dcp_size == 1) {
    // Seed Main [0,3) and Prefill [3,4). Pin page 3 while requesting Main's page 0.
    const int32_t split = 3;
    int32_t* d_split = nullptr;
    CHECK_CUDA(cudaMalloc(&d_split, sizeof(split)));
    CHECK_CUDA(cudaMemcpy(d_split, &split, sizeof(split), cudaMemcpyHostToDevice));
    layer.lane_boundary = d_split;
    layer.lane_id = 1;
    std::vector<int32_t> slots(257, -1);
    slots[0] = 0;
    slots[1] = split * kBlockSize;
    CHECK_CUDA(cudaMemcpy(d_vslots, slots.data(), slots.size() * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
    drain_default_stream();
    CHECK_OC(onecat_tiered_kv_init_directory(&layer, kHotCap, stream));
    bool failed = false;
    for (int count : {9, 256, 257}) {
      OnecatTieredKvWriteDesc wd{d_vslots, d_pslots, count};
      CHECK_OC(onecat_tiered_kv_prepare_writes(&layer, &wd, stream));
      CHECK_CUDA(cudaDeviceSynchronize());
      int32_t got[3];
      CHECK_CUDA(cudaMemcpy(got, d_pslots, sizeof(got), cudaMemcpyDeviceToHost));
      if (got[0] != kHotCap * kBlockSize || got[1] != slots[1] || got[2] != -1) {
        std::fprintf(stderr, "FAIL: %d slots mapped to %d, %d, %d (expected %d, %d, -1)\n",
                     count, got[0], got[1], got[2], kHotCap * kBlockSize, slots[1]);
        failed = true;
      }
    }
    // The last write still pins the only lane page. Both read paths must use dummy.
    for (int topk : {3, 0}) {
      rd.topk_num_pages = topk;
      CHECK_OC(onecat_tiered_kv_resolve_read(&layer, &rd, stream));
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_CUDA(cudaMemcpy(h_dst_bt, d_dst_bt, sizeof(h_dst_bt), cudaMemcpyDeviceToHost));
      if (h_dst_bt[0] != kHotCap) {
        std::fprintf(stderr, "FAIL: topk=%d mapped to page %d (expected %d)\n",
                     topk, h_dst_bt[0], kHotCap);
        failed = true;
      }
    }
    CHECK_CUDA(cudaFree(d_split));
    if (failed) std::exit(1);
  }

  cudaFree(d_inv);
  cudaFree(d_src_bt);
  cudaFree(d_dst_bt);
  cudaFree(d_topk);
  cudaFree(d_sl);
  cudaFree(d_qs);
  cudaFree(d_qp);
  cudaFree(d_vslots);
  cudaFree(d_pslots);
  cudaFree(d_hot_k);
  cudaFree(d_hot_v);
  if (d_hot_ks) cudaFree(d_hot_ks);
  if (d_hot_vs) cudaFree(d_hot_vs);
  cudaFreeHost(h_host_pages);
  cudaFree(d_gens);
  cudaFree(d_tags);
  cudaFree(d_owners);
  cudaFree(d_pin_ep);
  cudaFree(d_wr_ep);
  cudaFree(d_pb_slot);
  cudaFree(d_seen_ep);
  cudaFree(d_miss);
  cudaFree(d_hdr);
  cudaFree(d_cnt);
  std::printf("PASS active tiered lifecycle [%s dcp=%d/%d]\n", name, dcp_rank, dcp_size);
}

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::printf("SKIP test_tiered_kv: no CUDA device available\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  CHECK_OC(onecat_session_create(0, &sess));
  OnecatStream stream = onecat_session_compute_stream(sess);

  // All 4 KV codecs (Page16 H1 D256):
  test_pack_unpack_codec(stream, "FP16", 8192, 0);
  test_pack_unpack_codec(stream, "INT8/FP8", 4096, 64);
  test_pack_unpack_codec(stream, "TQ4-NC", 2048, 64);

  test_active_tiered_lifecycle(stream, "FP16", 8192, 0, 1, 0);
  test_active_tiered_lifecycle(stream, "INT8/FP8", 4096, 64, 2, 0);
  test_active_tiered_lifecycle(stream, "INT8/FP8", 4096, 64, 2, 1);
  test_active_tiered_lifecycle(stream, "TQ4-NC", 2048, 64, 2, 1);

  onecat_session_destroy(sess);
  std::printf("ALL test_tiered_kv CHECKS PASSED\n");
  return 0;
}
