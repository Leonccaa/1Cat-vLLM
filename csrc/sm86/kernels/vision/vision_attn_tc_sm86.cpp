// SPDX-License-Identifier: Apache-2.0
// lib1cat_sm86.so has no tensor-core kernel for `onecat_vision_varlen_sdpa_tc_fp16`. The entry
// runs the FP32 kernel of csrc/core, so the towers that call it work on Ampere.
#include "onecat/ops_vision.h"

extern "C" OnecatStatus onecat_vision_varlen_sdpa_tc_fp16(const OnecatVisionSdpaDesc* desc,
                                                          OnecatStream stream) {
  return onecat_vision_varlen_sdpa_fp16(desc, stream);
}
