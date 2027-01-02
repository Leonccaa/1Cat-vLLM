// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Safe runtime handles, device probing, ABI checks & backend capability query.

//! Safe runtime handles, device probing, ABI version checks, backend identity queries,
//! and stream synchronization re-exported from `onecat-sys` so upper crates never depend
//! directly on `onecat-sys`.

pub use onecat_sys::{
    AbortCoord, BackendInfo, Comm, CompiledBackendInfo, CompiledCreateParams, CompiledDpBatch,
    CompiledKvTransfer, CompiledRunner, CompiledStepOutcome, CompiledStepRequest, DeviceBuffer,
    DeviceInfo, Event, GraphCache, ONECAT_ABI_VERSION, OnecatBackendCaps, OnecatBackendInfo,
    OnecatCompiledStepKind, OnecatDpSeqDesc, OnecatDpSeqOutput, OnecatError, OnecatKvTransferKind,
    OnecatMacroBlockKind, OnecatSmPartitionInfo, OnecatVramPoolStats, PinnedRing, Session,
    SmPartition, SmPartitionSupport, Stream, Tracer, VramPool, abi_version, device_count,
    device_free_vram, device_query, last_error_message, library_for_capability, probe_all_devices,
    select_backend_card, stream_sync, stream_wait_event, verify_abi_version,
};

/// Query the loaded native backend library's architecture range and capability bitmask.
#[inline]
pub fn query_backend_info() -> onecat_sys::Result<BackendInfo> {
    onecat_sys::query_backend_info()
}
