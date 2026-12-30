// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Entry of the latent MLA attention in the Volta library.

#include "kernels/attention/mla_latent_int8_switch.cuh"

extern "C" OnecatStatus onecat_attn_mla_latent_int8(
    OnecatSession sess, const OnecatMlaLatentInt8Desc* desc,
    OnecatStream stream) {
  return onecat::mla_detail::v41_mla_latent_int8_dispatch(
      sess, desc, stream, onecat::mla_detail::v41_mla_latent_int8_switched);
}
