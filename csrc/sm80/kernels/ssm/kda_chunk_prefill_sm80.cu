// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 SSM: this library has no KDA chunk kernel. It reports that, and its callers compute every token with
// onecat_kda_recurrent_forward (ops_ssm.h).

#include "onecat/ops_ssm.h"
#include "runtime/internal.hpp"

extern "C" {

int32_t onecat_kda_chunk_prefill_available(void) { return 0; }

OnecatStatus onecat_kda_chunk_prefill_forward(const OnecatKdaChunkDesc*, OnecatStream) {
  onecat::detail::set_last_error("onecat_kda_chunk_prefill_forward: not available in lib1cat_sm80.so");
  return ONECAT_ERR_UNSUPPORTED;
}

}  // extern "C"
