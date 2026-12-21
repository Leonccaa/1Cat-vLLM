// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#include "../common/sm70_common.cuh"

namespace {
using onecat::detail::unwrap_stream;
using onecat::sm70::block_reduce_max;
using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;

// H4 has one minus sign per row, at the antidiagonal. Its fourth Kronecker
// power is symmetric and self-inverse after division by 16. All intermediate
// sums are small integers, so the only rounding is the final scale and store.
__global__ void unpack(const int8_t* codes, const float* scales, half* y,
                       int width) {
  __shared__ int shared[256];
  const int lane = threadIdx.x;
  const int i = blockIdx.x * 256 + lane;
  int v = codes[i];
#pragma unroll
  for (int stride = 1; stride <= 4; stride *= 4) {
    v += __shfl_xor_sync(0xffffffff, v, stride) +
         __shfl_xor_sync(0xffffffff, v, 2 * stride) -
         __shfl_xor_sync(0xffffffff, v, 3 * stride);
  }
#pragma unroll
  for (int stride = 16; stride <= 64; stride *= 4) {
    shared[lane] = v;
    __syncthreads();
    v += shared[lane ^ stride] + shared[lane ^ (2 * stride)] -
         shared[lane ^ (3 * stride)];
    __syncthreads();
  }
  y[i] = __float2half_rn(v * (scales[i / width] * 0.0625f));
}

// A half warp rotates 256 codes in registers. Encode two integer sums as
// low + 65536 * high (mod 2^32). Even the last H4 tensor power has only
// 136 positive and 120 negative terms, so both signed results fit in i16.
// Adding 32768 just before extraction compensates for a negative low sum.
__global__ void unpack_aligned(const int8_t* codes, const float* scales,
                               half* y, int width) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
  uint4 raw = reinterpret_cast<const uint4*>(codes)[i / 16];
  float scale = scales[i / width] * 0.0625f;
  uint32_t v[8];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int w = reinterpret_cast<const int*>(&raw)[g];
    int a = static_cast<int8_t>(w), b = static_cast<int8_t>(w >> 8),
        c = static_cast<int8_t>(w >> 16), d = static_cast<int8_t>(w >> 24);
    int total = a + b + c + d;
    v[g * 2] = uint32_t(total - 2 * d) + (uint32_t(total - 2 * c) << 16);
    v[g * 2 + 1] = uint32_t(total - 2 * b) + (uint32_t(total - 2 * a) << 16);
  }
#pragma unroll
  for (int j = 0; j < 2; j++) {
    unsigned s = v[j] + v[j + 2] + v[j + 4] + v[j + 6];
    unsigned a = v[j], b = v[j + 2];
    v[j] = s - 2 * v[6 + j];
    v[j + 2] = s - 2 * v[4 + j];
    v[j + 4] = s - 2 * b;
    v[j + 6] = s - 2 * a;
  }
#pragma unroll
  for (int stride = 1; stride <= 4; stride *= 4) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      uint32_t x = v[j];
      v[j] = x + __shfl_xor_sync(0xffffffff, x, stride) +
             __shfl_xor_sync(0xffffffff, x, stride * 2) -
             __shfl_xor_sync(0xffffffff, x, stride * 3);
    }
  }
  alignas(16) half2 a[8];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    int lo = static_cast<int16_t>(v[j]),
        hi = static_cast<int16_t>((v[j] + 32768u) >> 16);
    a[j] = __floats2half2_rn(float(lo) * scale, float(hi) * scale);
  }
  reinterpret_cast<uint4*>(y)[i / 8] = *reinterpret_cast<uint4*>(a);
  reinterpret_cast<uint4*>(y)[i / 8 + 1] = *reinterpret_cast<uint4*>(a + 4);
}
__global__ void segment_rms(const half* x, const half* gamma, const half* mod,
                            half* y, int width, int prefix, float eps) {
  __shared__ float sums[8];
  const int base = blockIdx.x * width;
  if (mod && blockIdx.x < prefix) mod += 6 * width;
  float sq = 0;
  for (int i = threadIdx.x; i < width; i += 256) {
    const float v = __half2float(x[base + i]);
    sq += v * v;
  }
  const float inv = rsqrtf(block_reduce_sum<8>(sq, sums) / width + eps);
  for (int i = threadIdx.x; i < width; i += 256) {
    float v = __half2float(x[base + i]) * inv * __half2float(gamma[i]);
    if (mod) v = v * (1 + __half2float(mod[i + width])) + __half2float(mod[i]);
    y[base + i] = __float2half_rn(v);
  }
}

__global__ void segment_add(half* x, const half* dx, const half* gate, int n,
                            int width, int prefix) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) {
    const float g =
        gate ? __half2float(
                   gate[(i < prefix * width ? 6 * width : 0) + i % width])
             : 1.f;
    x[i] = __float2half_rn(__half2float(x[i]) + g * __half2float(dx[i]));
  }
}

// One warp per output head and position. GQA expands K,V here to keep both
// batched GEMMs strided. The decoder stores QKV within each head.
template <int D>
__global__ void prepare(const half* src, const half* qw, const half* kw,
                        const float* rope, half* dst, int seq, int physical,
                        int heads, int kv, int pairs, float eps, int count,
                        bool interleaved, int gap) {
  int id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (id >= count) return;
  const int lane = threadIdx.x & 31;
  const int t = id % physical, h = id / physical % heads,
            b = id / (physical * heads);
  // SM70 cuBLAS consumes the short K tile first. Put zeros immediately
  // after that tile in both V and the softmax output. Appending zeros at
  // the end instead changes every subsequent 32-element reduction group.
  const int split = seq % 32;
  const int vid =
      t >= seq && gap ? id - seq + split : id + (t >= split ? gap : 0);
  if (t >= seq) {
    // Never read the unpadded input or RoPE table.
#pragma unroll
    for (int p = 0; p < 3; ++p) {
#pragma unroll
      for (int i = 0; i < D; i += 32)
        dst[(p * count + (p == 2 ? vid : id)) * D + i + lane] =
            __float2half_rn(0.f);
    }
    return;
  }
  const int row = (b * seq + t) * (heads + 2 * kv);
  const int q = interleaved ? h * 3 : h;
  const int k = interleaved ? q + 1 : heads + h / (heads / kv);
  const int v = interleaved ? q + 2 : k + kv;
  src += row * D;
#pragma unroll
  for (int i = 0; i < D; i += 32)
    dst[(2 * count + vid) * D + i + lane] = src[v * D + i + lane];
  dst += id * D;
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const half* x = src + (p ? k : q) * D;
    const half* w = p ? kw : qw;
    float ss = 0;
#pragma unroll
    for (int i = 0; i < D; i += 32) {
      float a = __half2float(x[lane + i]);
      ss += a * a;
    }
#pragma unroll
    for (int step = 16; step; step >>= 1)
      ss += __shfl_xor_sync(0xffffffff, ss, step);
    float inv = rsqrtf(ss / D + eps);
#pragma unroll
    for (int i = 0; i < D; i += 32) {
      int d = lane + i;
      float a = __half2float(x[d]) * (w ? __half2float(w[d]) : 1.f);
      if (d < pairs * 2) {
        const int other = d < pairs ? d + pairs : d - pairs;
        float bval =
            __half2float(x[other]) * (w ? __half2float(w[other]) : 1.f);
        const float* angle =
            rope + 2 * (t * pairs + (d < pairs ? d : d - pairs));
        a = a * angle[0] + (d < pairs ? -bval : bval) * angle[1];
      }
      dst[p * count * D + d] = __float2half_rn(a * inv);
    }
  }
}

template <int Items>
__global__ void softmax(half* scores, int seq, bool causal, int gap) {
  __shared__ float sums[8];
  half* row = scores + size_t(blockIdx.x) * ((seq + 7) & ~7);
  const int end = causal ? blockIdx.x % seq + 1 : seq;
  if (seq <= Items * 256) {
    // Cache the row in registers and compute each exponential only once.
    float r[Items];
    float peak = -INFINITY;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
      const int i = threadIdx.x + j * 256;
      r[j] = i < end ? __half2float(row[i]) : -INFINITY;
      peak = fmaxf(peak, r[j]);
    }
    peak = block_reduce_max<8>(peak, sums);
    float total = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
      r[j] = __expf(r[j] - peak);
      total += r[j];
    }
    float scale = 1.f / block_reduce_sum<8>(total, sums);
#pragma unroll
    for (int j = 0; j < Items; ++j) {
      const int i = threadIdx.x + j * 256;
      if (i < seq)
        row[i + (i >= seq % 32 ? gap : 0)] = __float2half_rn(r[j] * scale);
    }
    if (threadIdx.x < gap) row[seq % 32 + threadIdx.x] = __float2half_rn(0.f);
    return;
  }
  float best = -INFINITY;
  for (int i = threadIdx.x; i < end; i += 256)
    best = fmaxf(best, __half2float(row[i]));
  best = block_reduce_max<8>(best, sums);
  float z = 0;
  for (int i = threadIdx.x; i < end; i += 256)
    z += __expf(__half2float(row[i]) - best);
  float inv = 1.f / block_reduce_sum<8>(z, sums);
  for (int i = threadIdx.x; i < seq; i += 256)
    row[i] = __float2half_rn(i < end ? __expf(__half2float(row[i]) - best) * inv
                                     : 0.f);
}
}  // namespace

extern "C" OnecatStatus onecat_convrot_i8_unpack(const void* codes,
                                                 const float* scales,
                                                 void* output, int32_t rows,
                                                 int32_t width,
                                                 OnecatStream stream) {
  if (!codes || !scales || !output || rows <= 0 || width <= 0 || width % 256 ||
      rows > INT_MAX / width)
    return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  if (rows * width % 2048 == 0 && ((reinterpret_cast<uintptr_t>(codes) |
                                    reinterpret_cast<uintptr_t>(output)) &
                                   15) == 0) {
    unpack_aligned<<<rows * width / 2048, 128, 0, unwrap_stream(stream)>>>(
        static_cast<const int8_t*>(codes), scales, static_cast<half*>(output),
        width);
  } else {
    unpack<<<rows * width / 256, 256, 0, unwrap_stream(stream)>>>(
        static_cast<const int8_t*>(codes), scales, static_cast<half*>(output),
        width);
  }
  return check_kernel_launch("convrot_i8_unpack");
}

extern "C" OnecatStatus onecat_vision_segment_rms(
    const void* x, const void* gamma, const void* modulation, void* y,
    int32_t rows, int32_t width, int32_t prefix, float eps,
    OnecatStream stream) {
  if (!x || !gamma || !y || rows <= 0 || width <= 0 || rows > INT_MAX / width ||
      prefix < 0 || prefix > rows || !(eps > 0))
    return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  segment_rms<<<rows, 256, 0, unwrap_stream(stream)>>>(
      static_cast<const half*>(x), static_cast<const half*>(gamma),
      static_cast<const half*>(modulation), static_cast<half*>(y), width,
      prefix, eps);
  return check_kernel_launch("vision_segment_rms");
}

extern "C" OnecatStatus onecat_vision_segment_add(void* x, const void* update,
                                                  const void* gate,
                                                  int32_t rows, int32_t width,
                                                  int32_t prefix,
                                                  OnecatStream stream) {
  if (!x || !update || rows <= 0 || width <= 0 ||
      rows > (INT_MAX - 255) / width || prefix < 0 || prefix > rows)
    return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(
      onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(guard.err);
  segment_add<<<(rows * width + 255) / 256, 256, 0, unwrap_stream(stream)>>>(
      static_cast<half*>(x), static_cast<const half*>(update),
      static_cast<const half*>(gate), rows * width, width, prefix);
  return check_kernel_launch("vision_segment_add");
}

static OnecatStatus dense_sdpa(bool pad, OnecatSession sess, const void* input,
                               const void* qw, const void* kw,
                               const float* rope, void* qkv, void* scores,
                               void* output, int32_t batch, int32_t seq,
                               int32_t heads, int32_t kv, int32_t dim,
                               int32_t pairs, float eps, bool interleaved,
                               bool causal, OnecatStream stream) {
  if (!sess || !input || !qkv || !scores || !output ||
      (dim != 128 && dim != 64) || batch <= 0 || seq <= 0 || heads <= 0 ||
      kv <= 0 || heads % kv || pairs < 0 || pairs > dim / 2 ||
      (pairs && !rope) || !(eps > 0) || (interleaved && heads != kv) ||
      batch > INT_MAX / 3 / dim / seq / heads)
    return ONECAT_ERR_INVALID_ARG;
  // A single head can select a non-batched cuBLAS implementation with
  // different accumulation. Preserve the original geometry in that case.
  const int physical = pad && heads > 1 ? (seq + 7) & ~7 : seq;
  if (pad && (batch != 1 || causal || physical > INT_MAX / 3 / dim / heads))
    return ONECAT_ERR_INVALID_ARG;
  onecat::detail::ScopedDevice guard(
      onecat::sm70::resolve_device(sess, stream));
  ONECAT_CUDA_CHECK(guard.err);
  auto cu = unwrap_stream(stream);
  cublasHandle_t handle = onecat::detail::unwrap_cublas(sess);
  ONECAT_CUBLAS_CHECK(cublasSetStream(handle, cu));
  int count = batch * heads * physical;
  auto q = static_cast<half*>(qkv);
  auto k = q + count * dim;
  auto v = k + count * dim;
  // The streaming softmax for very long rows cannot shift its output
  // in place. Keep PV on the original K dimension in that case.
  const int gap = (seq <= 18 * 256 && dim == 128) ? physical - seq : 0;
  auto launch = [&](auto d) {
    prepare<decltype(d)::value><<<(count + 7) / 8, 256, 0, cu>>>(
        static_cast<const half*>(input), static_cast<const half*>(qw),
        static_cast<const half*>(kw), rope, q, seq, physical, heads, kv, pairs,
        eps, count, interleaved, gap);
  };
  if (dim == 64)
    launch(std::integral_constant<int, 64>{});
  else
    launch(std::integral_constant<int, 128>{});
  auto st = check_kernel_launch("vision_prepare_qkv");
  if (st != ONECAT_OK) return st;
  float alpha = 1.f / sqrtf(float(dim)), zero = 0.f, one = 1.f;
  // Only the real scores participate in the softmax reduction.
  const int pitch = (seq + 7) & ~7;
  long long area = int64_t(physical) * pitch;
  ONECAT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, physical, physical, dim, &alpha, k,
      CUDA_R_16F, dim, physical * dim, q, CUDA_R_16F, dim, physical * dim,
      &zero, scores, CUDA_R_16F, pitch, area, batch * heads, CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  auto normalize = [&](auto items) {
    softmax<decltype(items)::value>
        <<<count, 256, 0, cu>>>(static_cast<half*>(scores), seq, causal, gap);
  };
  if (seq <= 1024)
    normalize(std::integral_constant<int, 4>{});
  else if (seq <= 2048)
    normalize(std::integral_constant<int, 8>{});
  else if (seq <= 3072)
    normalize(std::integral_constant<int, 12>{});
  else
    normalize(std::integral_constant<int, 18>{});
  st = check_kernel_launch("vision_softmax");
  if (st != ONECAT_OK) return st;
  // PV writes directly to [batch, seq, heads, dim].
  for (int i = 0; i < batch; ++i) {
    const int off = i * heads * physical * dim;
    ONECAT_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, seq, seq + gap, &one, v + off,
        CUDA_R_16F, dim, physical * dim,
        static_cast<half*>(scores) + i * heads * area, CUDA_R_16F, pitch, area,
        &zero, static_cast<half*>(output) + off, CUDA_R_16F, dim * heads, dim,
        heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_vision_dense_sdpa(
    OnecatSession sess, const void* input, const void* qw, const void* kw,
    const float* rope, void* qkv, void* scores, void* output, int32_t batch,
    int32_t seq, int32_t heads, int32_t kv, int32_t dim, int32_t pairs,
    float eps, bool interleaved, bool causal, OnecatStream stream) {
  return dense_sdpa(false, sess, input, qw, kw, rope, qkv, scores, output,
                    batch, seq, heads, kv, dim, pairs, eps, interleaved, causal,
                    stream);
}

extern "C" OnecatStatus onecat_vision_dense_sdpa_padded(
    OnecatSession sess, const void* input, const void* qw, const void* kw,
    const float* rope, void* qkv, void* scores, void* output, int32_t batch,
    int32_t seq, int32_t heads, int32_t kv, int32_t dim, int32_t pairs,
    float eps, bool interleaved, bool causal, OnecatStream stream) {
  return dense_sdpa(true, sess, input, qw, kw, rope, qkv, scores, output, batch,
                    seq, heads, kv, dim, pairs, eps, interleaved, causal,
                    stream);
}
