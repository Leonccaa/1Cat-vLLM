// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT 2.0.1 — SM86 Gate 21 stubs for sharded QSA page index selection
// (sharded QSA index mode is SM70-only; planner rejects sharded mode on SM86).

#include "onecat/ops_attention_qsa_index.h"
#include "runtime/internal.hpp"

extern "C" {

OnecatStatus onecat_qsa_shard_select_score(OnecatSession /*sess*/,
                                           const OnecatQsaShardSelectDesc* /*desc*/,
                                           OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_qsa_shard_select_score: sharded QSA index requires SM70 backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_qsa_shard_select_local(const OnecatQsaShardSelectDesc* /*desc*/,
                                           OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_qsa_shard_select_local: sharded QSA index requires SM70 backend");
  return ONECAT_ERR_UNSUPPORTED;
}

OnecatStatus onecat_qsa_shard_select_merge(const OnecatQsaShardSelectDesc* /*desc*/,
                                           OnecatStream /*stream*/) {
  onecat::detail::set_last_error(
      "onecat_qsa_shard_select_merge: sharded QSA index requires SM70 backend");
  return ONECAT_ERR_UNSUPPORTED;
}

}  // extern "C"
