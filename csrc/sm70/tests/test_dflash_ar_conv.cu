// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_p2p_ll_ar_conv_rmsnorm, the exchange of the DFlash2 drafters: the sum
// over four GPUs, a convolution that mixes every row with the one before it,
// the residual and the norm in one launch.
//
// All GPUs must end with the same bits, also when one of them starts late and
// finds the others' parts already there: every GPU chooses the drafts from its
// own copy of these states, and GPUs that differ check different tokens. Many
// rows in one call must give what calls of eight rows give. And a call that
// would write over its own input is refused, because a row could then read the
// finished row before it instead of the input.
//
// Needs four GPUs with NVLink.

#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {

using half = __half;
constexpr int kRows = 128, kBlock = 8;
constexpr int kRounds = 200;

#define OK(x)                                                 \
  do {                                                        \
    if (cudaError_t e = (x); e != cudaSuccess) {              \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(e));                    \
      std::_Exit(2);                                          \
    }                                                         \
  } while (0)
#define ST(x)                                                 \
  do {                                                        \
    if ((x) != ONECAT_OK) {                                   \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, \
                   onecat_last_error());                      \
      std::_Exit(2);                                          \
    }                                                         \
  } while (0)

class Meeting {
 public:
  explicit Meeting(int n) : n_(n) {}
  void wait() {
    std::unique_lock<std::mutex> lk(m_);
    const int turn = turn_;
    if (++here_ == n_) {
      here_ = 0;
      ++turn_;
      cv_.notify_all();
      return;
    }
    cv_.wait(lk, [&] { return turn_ != turn; });
  }

 private:
  std::mutex m_;
  std::condition_variable cv_;
  int n_, here_ = 0, turn_ = 0;
};

__device__ uint32_t mix(uint32_t a) {
  a ^= a >> 16;
  a *= 0x7feb352du;
  a ^= a >> 15;
  a *= 0x846ca68bu;
  return a ^ (a >> 16);
}

// The GPU's own part of the sum: numbers of this round and rank.
__global__ void fill_kernel(half* out, int n, uint32_t seed) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    out[i] =
        __float2half_rn((static_cast<int>(mix(seed + i) & 0xffffu) - 32768) *
                        (1.0f / 65536.0f));
  }
}

// Holds the stream up, so that this GPU comes late.
__global__ void wait_kernel(int cycles) {
  const long long t = clock64();
  while (clock64() - t < cycles) {
  }
}

struct Rank {
  OnecatSession sess;
  OnecatStream stream;
  cudaStream_t cs;
  void* ll;
  half *partial, *work, *delta, *base, *norm, *out;
  float *residual, *res, *out_res;
  std::vector<uint16_t> h_out;
  std::vector<uint32_t> h_res;
};

OnecatStatus call(Rank& r, half* from, half* to, float* res_in, float* res_out,
                  int first, int rows, int hidden) {
  const int groups = hidden / 16;
  OnecatP2pArConvRmsNormDesc d{};
  d.partial = from + first * hidden;
  d.delta = r.delta + first * 2 * groups;
  d.base = r.base;
  d.residual_f32 = res_in + first * hidden;
  d.norm_weight = r.norm;
  d.out_norm = to + first * hidden;
  d.out_res_f32 = res_out + first * hidden;
  d.num_tokens = rows;
  d.hidden_size = hidden;
  d.block_size = kBlock;
  d.d_stride0 = 2 * groups;
  d.d_stride1 = groups;
  d.residual_scale = 256.0f;
  d.eps = 1e-6f;
  return onecat_p2p_ll_ar_conv_rmsnorm(r.ll, &d, r.stream);
}

void read(Rank& r, size_t n_elems) {
  OK(cudaStreamSynchronize(r.cs));
  OK(cudaMemcpy(r.h_out.data(), r.out, n_elems * 2, cudaMemcpyDeviceToHost));
  OK(cudaMemcpy(r.h_res.data(), r.out_res, n_elems * 4,
                cudaMemcpyDeviceToHost));
}

bool run_hidden_test(OnecatSession sess[4], OnecatComm comms[4], int kH) {
  const int kGroups = kH / 16;
  const size_t kN = static_cast<size_t>(kRows) * kH;
  Rank ranks[4];
  Meeting meeting(4);
  std::mutex counting;
  long long wrong = 0, unlike = 0, all_rows = 0;
  std::atomic<int> refused{0};
  std::thread threads[4];
  for (int k = 0; k < 4; ++k) {
    threads[k] = std::thread([&, k] {
      Rank& r = ranks[k];
      OK(cudaSetDevice(k));
      r.sess = sess[k];
      r.stream = onecat_session_compute_stream(r.sess);
      r.cs = onecat::detail::unwrap_stream(r.stream);
      ST(onecat_p2p_ll_init(comms[k], &r.ll));
      for (half** p : {&r.partial, &r.work, &r.out}) OK(cudaMalloc(p, kN * 2));
      for (float** p : {&r.residual, &r.res, &r.out_res})
        OK(cudaMalloc(p, kN * 4));
      OK(cudaMalloc(&r.delta, static_cast<size_t>(kRows) * 2 * kGroups * 2));
      OK(cudaMalloc(&r.base, static_cast<size_t>(2) * kH * 2));
      OK(cudaMalloc(&r.norm, static_cast<size_t>(kH) * 2));
      r.h_out.resize(kN);
      r.h_res.resize(kN);
      std::mt19937 rng(11 + kH);
      std::normal_distribution<float> nd(0.0f, 1.0f);
      std::vector<float> f(kN);
      for (float& v : f) v = 30.0f * nd(rng);
      OK(cudaMemcpy(r.residual, f.data(), kN * 4, cudaMemcpyHostToDevice));
      auto halves = [&](half* to, size_t n, float mean, float s) {
        std::vector<half> h(n);
        for (half& v : h) v = __float2half_rn(mean + s * nd(rng));
        OK(cudaMemcpy(to, h.data(), n * 2, cudaMemcpyHostToDevice));
      };
      halves(r.delta, static_cast<size_t>(kRows) * 2 * kGroups, 0.0f, 0.1f);
      halves(r.base, static_cast<size_t>(2) * kH, 0.5f, 0.1f);
      halves(r.norm, kH, 1.0f, 0.1f);
      OK(cudaDeviceSynchronize());

      std::vector<uint16_t> many(kN);
      std::vector<uint32_t> many_res(kN);
      std::mt19937 late(100 + k + kH);
      for (int round = 0; round < kRounds; ++round) {
        const int rows = round % 4 == 0 ? 8 : round % 4 == 1 ? 64 : kRows;
        const size_t n = static_cast<size_t>(rows) * kH;
        fill_kernel<<<512, 256, 0, r.cs>>>(r.partial, static_cast<int>(kN),
                                           round * 7919u + k * 104729u);
        OK(cudaMemcpyAsync(r.work, r.partial, kN * 2, cudaMemcpyDeviceToDevice,
                           r.cs));
        OK(cudaMemcpyAsync(r.res, r.residual, kN * 4, cudaMemcpyDeviceToDevice,
                           r.cs));
        const bool hold = late() % 4 == 0;
        if (hold) wait_kernel<<<1, 1, 0, r.cs>>>(late() % 60000);
        ST(call(r, r.work, r.out, r.res, r.out_res, 0, rows, kH));
        read(r, n);
        std::memcpy(many.data(), r.h_out.data(), n * 2);
        std::memcpy(many_res.data(), r.h_res.data(), n * 4);
        for (int first = 0; first < rows; first += 8)
          ST(call(r, r.partial, r.out, r.residual, r.out_res, first, 8, kH));
        read(r, n);
        meeting.wait();
        {
          std::lock_guard<std::mutex> lk(counting);
          for (int row = 0; row < rows; ++row) {
            const size_t at = static_cast<size_t>(row) * kH;
            const bool same =
                std::memcmp(&many[at], &r.h_out[at], kH * 2) == 0 &&
                std::memcmp(&many_res[at], &r.h_res[at], kH * 4) == 0;
            const bool alike =
                std::memcmp(&ranks[0].h_out[at], &r.h_out[at], kH * 2) == 0 &&
                std::memcmp(&ranks[0].h_res[at], &r.h_res[at], kH * 4) == 0;
            ++all_rows;
            unlike += !alike;
            if (!same && wrong++ < 6) {
              std::fprintf(stderr,
                           "[FAIL] H=%d GPU %d, round %d, row %d of %d%s\n", kH,
                           k, round, row, rows, hold ? " (it came late)" : "");
            }
          }
        }
        meeting.wait();
      }
      const OnecatStatus over = call(r, r.work, r.work, r.res, r.res, 0, 8, kH);
      const OnecatStatus partly =
          call(r, r.work, r.work + 3 * kH, r.res, r.res, 0, 8, kH);
      if (over == ONECAT_ERR_INVALID_ARG && partly == ONECAT_ERR_INVALID_ARG)
        ++refused;
      OK(cudaStreamSynchronize(r.cs));
      for (half* p : {r.partial, r.work, r.out, r.delta, r.base, r.norm})
        OK(cudaFree(p));
      for (float* p : {r.residual, r.res, r.out_res}) OK(cudaFree(p));
      onecat_p2p_ll_release(r.ll);
    });
  }
  for (std::thread& t : threads) t.join();
  std::printf("%s H=%d: %lld rows, %lld wrong, %lld unlike on the GPUs\n",
              wrong + unlike == 0 ? "ok  " : "[FAIL]", kH, all_rows, wrong,
              unlike);
  std::printf("%s H=%d: %d of 4 GPUs refuse to write over their input\n",
              refused == 4 ? "ok  " : "[FAIL]", kH, refused.load());
  return wrong + unlike == 0 && refused == 4;
}

}  // namespace

int main() {
  int gpus = 0;
  OK(cudaGetDeviceCount(&gpus));
  if (gpus < 4) {
    std::puts("SKIPPED: needs four GPUs");
    return 0;
  }
  OnecatSession sess[4];
  OnecatComm comms[4] = {};
  for (int r = 0; r < 4; ++r) ST(onecat_session_create(r, &sess[r]));
  if (onecat_comm_create_local_p2p(sess, 4, comms) != ONECAT_OK ||
      !onecat_comm_has_nvlink_p2p(comms[0])) {
    std::puts("SKIPPED: needs NVLink");
    return 0;
  }
  const bool good =
      run_hidden_test(sess, comms, 2048) && run_hidden_test(sess, comms, 5120);
  std::printf("dflash exchange: %s\n", good ? "ok" : "FAILED");
  return good ? 0 : 1;
}
