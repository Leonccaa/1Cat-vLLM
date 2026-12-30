// SPDX-License-Identifier: Apache-2.0
// Repack of raw six-bit scale planes (crates/onecat-weights/src/scale_planes.rs)
// into the card layouts of kernels/moe/skinny_moe_nvfp4_s6.cuh.
#pragma once

#include "onecat/ops_moe.h"

#include <cuda_runtime.h>

namespace onecat::sm70::nvfp4_moe_detail {

// Rejects (ONECAT_ERR_INVALID_ARG) a descriptor whose layout or k_cols the planes
// cannot take; called before any kernel of the repack is launched.
OnecatStatus nvfp4_s6_prepack_check(const OnecatMoeNvfp4PrepackDesc* d);

// Scales only: `raw_scales` (raw planes, `n_rows * (1 + 3G/4)` bytes per expert) to
// `dst_qscales` (card planes of the layout / vec4 / is_w13 of the descriptor, same
// size). The codes are repacked by the caller; the descriptor passed
// nvfp4_s6_prepack_check.
OnecatStatus nvfp4_s6_prepack_scales(const OnecatMoeNvfp4PrepackDesc* d,
                                     cudaStream_t stream);

}  // namespace onecat::sm70::nvfp4_moe_detail
