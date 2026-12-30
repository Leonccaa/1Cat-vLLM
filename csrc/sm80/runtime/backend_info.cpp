// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Ampere SM80 (NVIDIA A100) Backend Identity & Capabilities.
#include "runtime/internal.hpp"

#include <cstdio>
#include <cstring>

extern "C" {

OnecatStatus onecat_query_backend_info(OnecatBackendInfo* out) {
  if (!out) {
    onecat::detail::set_last_error("onecat_query_backend_info: out is NULL");
    return ONECAT_ERR_INVALID_ARG;
  }
  std::memset(out, 0, sizeof(OnecatBackendInfo));
  out->abi_version = ONECAT_ABI_VERSION;
  out->min_sm = 80u;
  out->max_sm = 80u;
  out->caps_mask = static_cast<uint32_t>(ONECAT_CAP_WMMA_FP16) |
                   static_cast<uint32_t>(ONECAT_CAP_NVLINK_P2P_LL) |
                   static_cast<uint32_t>(ONECAT_CAP_FP8_EMULATED) |
                   static_cast<uint32_t>(ONECAT_CAP_BF16_NATIVE) |
                   static_cast<uint32_t>(ONECAT_CAP_LORA_BGMV) |
                   static_cast<uint32_t>(ONECAT_CAP_MOE_GEGLU) |
                   static_cast<uint32_t>(ONECAT_CAP_GREEN_CTX_LANE) |
                   static_cast<uint32_t>(ONECAT_CAP_KV_TQ4_QSA_D256);
  std::snprintf(out->arch_name, sizeof(out->arch_name), "%s", "sm80");
  std::snprintf(out->backend_lib, sizeof(out->backend_lib), "%s",
                "lib1cat_sm80.so");
  return ONECAT_OK;
}

}  // extern "C"
