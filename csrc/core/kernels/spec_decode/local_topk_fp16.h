// SPDX-License-Identifier: Apache-2.0
// Launch of the FP16 local Top-K kernel (local_topk_fp16.cu); the entry point and the argument
// checks are onecat_local_topk_fp16 in rejection_sampler.cu.
#pragma once

#include "onecat/ops.h"

#include <cuda_runtime.h>

namespace onecat::sm70::topk {

// One block per row of d.logits (FP16, d.num_rows >= 1, d.k in 1..64 already validated).
OnecatStatus launch_local_topk_fp16(const OnecatLocalTopkDesc& d, cudaStream_t stream);

}  // namespace onecat::sm70::topk
