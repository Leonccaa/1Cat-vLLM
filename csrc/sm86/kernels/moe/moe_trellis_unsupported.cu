// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — LookAtMyQuant trellis expert prepack is SM70-only; clean stub
// keeps the multi-arch C ABI symbol set complete (Gate 22).
#include "onecat/ops_moe.h"
#include "runtime/internal.hpp"

extern "C" OnecatStatus onecat_moe_trellis_qpn_prepack(
    const OnecatMoeTrellisPrepackDesc* desc, OnecatStream stream) {
  (void)desc;
  (void)stream;
  onecat::detail::set_last_error(
      "onecat_moe_trellis_qpn_prepack: LookAtMyQuant trellis requires SM70");
  return ONECAT_ERR_UNSUPPORTED;
}
