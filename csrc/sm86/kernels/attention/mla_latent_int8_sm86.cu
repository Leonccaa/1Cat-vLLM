// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Entry of the latent MLA attention in the SM86 library: it has no
// tensor-core kernel for it, every call runs on the scalar kernel.

#include "kernels/attention/mla_latent_int8_entry.cuh"

extern "C" OnecatStatus onecat_attn_mla_latent_int8(
    OnecatSession sess, const OnecatMlaLatentInt8Desc* desc,
    OnecatStream stream) {
  return onecat::mla_detail::v41_mla_latent_int8_dispatch(
      sess, desc, stream, onecat::mla_detail::v41_mla_latent_int8_scalar);
}
