// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe, typed Rust primitive layer over lib1cat_sm70.so.
//
// All raw CUDA/C ABI `unsafe` blocks live inside `onecat-ops` and `onecat-sys`
// so `onecat-models` and `onecat-engine` execute every SM70 kernel, VRAM op,
// pinned buffer, and NVLink/NCCL collective with zero `unsafe` and zero `extern "C"`.

pub mod attention;
pub mod av_vae;
pub mod comm;
pub mod host;
pub mod linear;
pub mod lm_head;
pub mod mem;
pub mod mhc;
pub mod mla;
pub mod moe;
pub mod norm_hc;
pub mod runtime;
pub mod spec;
pub mod ssm;
pub mod tensor;
pub mod view;
pub mod vision;

pub use comm::{AsyncAllReduceToken, DirectPushMailbox, P2pLlHandle};
pub use host::{HostMutPtr, HostPtr, MmapReadOnly};
pub use linear::Nvfp4CacheMode;
pub use mem::{DeviceMutPtr, DevicePtr, PinnedBuf};
pub use norm_hc::HcPeerPool;
pub use view::DeviceView;

pub use runtime::{
    AbortCoord, BackendInfo, Comm, CompiledBackendInfo, CompiledCreateParams, CompiledDpBatch,
    CompiledKvTransfer, CompiledRunner, CompiledStepOutcome, CompiledStepRequest, DeviceBuffer,
    DeviceInfo, Event, GraphCache, ONECAT_ABI_VERSION, OnecatBackendCaps, OnecatBackendInfo,
    OnecatCompiledStepKind, OnecatDpSeqDesc, OnecatDpSeqOutput, OnecatError, OnecatKvTransferKind,
    OnecatMacroBlockKind, OnecatSmPartitionInfo, OnecatVramPoolStats, PinnedRing, Session,
    SmPartition, SmPartitionSupport, Stream, Tracer, VramPool, abi_version, device_count,
    device_free_vram, device_query, last_error_message, library_for_capability, probe_all_devices,
    query_backend_info, select_backend_card, stream_sync, stream_wait_event, verify_abi_version,
};

/// Configures `CUDA_MODULE_LOADING=EAGER` once before the first CUDA driver/runtime call when
/// the caller did not already specify `CUDA_MODULE_LOADING`.
///
/// ABI verification can call `cuInit` during backend detection. Single-node TP
/// (`pp == 1`) must select the loading mode before that first driver call so
/// CUDA 12 lazy module loading (`cuLibraryGetModule`) never acquires `libcudart`/context locks
/// while concurrent TP or Mini-PD NVLink P2P collectives are spinning on the same GPU.
/// Intentionally skipped for multi-node `pp > 1` (which dynamically loads `libnccl.so.2`).
pub fn ensure_eager_cuda_module_loading() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("CUDA_MODULE_LOADING").is_none() {
            // SAFETY: Invoked once during process startup before CUDA context creation.
            unsafe {
                std::env::set_var("CUDA_MODULE_LOADING", "EAGER");
            }
        }
    });
}

pub use onecat_sys::ffi::ONECAT_QSA_RING_SLOT_BYTES;
pub use onecat_sys::ffi::{
    ONECAT_NCCL_ID_BYTES, ONECAT_NVFP4_SCALES_FP8, ONECAT_NVFP4_SCALES_S6_PLANES,
    OnecatAttnResStackDesc, OnecatAudioConv1dDesc, OnecatAudioConvTranspose1dDesc,
    OnecatBoundedLmHeadDesc, OnecatC2PoolNormDesc, OnecatCommMoeRouteSumRmsNormDesc,
    OnecatCommPushRmsNormF32Desc, OnecatCommQkvRecvSplitRmsNormDesc, OnecatCommRmsNormDesc,
    OnecatCommSandwichNormDesc, OnecatCommSegmentRmsDesc, OnecatCommTransport,
    OnecatCommWideResDesc, OnecatConcat5WayDesc, OnecatDampGateDesc, OnecatDcpLseCombineDesc,
    OnecatDcpMqaKvWriteDesc, OnecatDcpPagedLseDesc, OnecatDcpSlotMapDesc,
    OnecatDcpTokenSparseMqaDesc, OnecatDecodeRingAdvanceDesc, OnecatDenseLinearExDesc,
    OnecatDequantNvfp4Desc, OnecatDequantWna16Desc, OnecatDsaIndexerPrepDesc, OnecatDtype,
    OnecatGdnSplitDesc, OnecatGdnStepDesc, OnecatGdnVerify3In1Desc, OnecatGdpStepDesc,
    OnecatGemmBf16Desc, OnecatGemmFp8Desc, OnecatGemmFp8Qpn8StridedDpDesc, OnecatGemmFp16Desc,
    OnecatGemmFp16HeadBatchedDesc, OnecatGemmFp16HmmaDesc, OnecatGemmFp16M8PackedDesc,
    OnecatGemmFp16MultiDesc, OnecatGemmFp16RowsDesc, OnecatGemmFp16StackDesc,
    OnecatGemmFp16StridedBatchedDesc, OnecatGemmGgufDesc, OnecatGemmInt8Qpn8Desc,
    OnecatGemmNvfp4Desc, OnecatGemmWna16Desc, OnecatGgmlType, OnecatHadamard128Desc,
    OnecatHc1HopDesc, OnecatHcCollapseExpandDesc, OnecatHcCombineDesc, OnecatHcMixesDesc,
    OnecatHcNormDesc, OnecatHcPack1HopDesc, OnecatHcPeerExchangeDesc, OnecatHcPeerReduceDesc,
    OnecatHcPeerUpMixDesc, OnecatHcTransitionDesc, OnecatKdaChunkDesc, OnecatKdaRecurrentDesc,
    OnecatKvBlockTransferDesc, OnecatKvClipNormWriteDesc, OnecatKvCodec, OnecatKvMoveDesc,
    OnecatKvMoveLayer, OnecatLayerNormDesc, OnecatLmHeadQpnDesc, OnecatLocalTopkDesc,
    OnecatLogitSoftcapDesc, OnecatLoopControllerDesc, OnecatLoraBgmvDesc, OnecatMgvNormDesc,
    OnecatMlaAttnDesc, OnecatMlaDcpCombineDesc, OnecatMlaDcpInt8AttnDesc,
    OnecatMlaDcpLatent576AttnDesc, OnecatMlaDcpTopkCoalDesc, OnecatMlaIdxHadamardPrepDesc,
    OnecatMlaIdxWkWprojDesc, OnecatMlaIndexInt8Desc, OnecatMlaIndexPartialDesc,
    OnecatMlaIndexerDesc, OnecatMlaLatent576PrepDesc, OnecatMlaLatentInt8Desc, OnecatMlaPrepDesc,
    OnecatMlaRingCommitDesc, OnecatMlaRingPrepDesc, OnecatMlaTopkCausalDesc,
    OnecatMlaTopkLocalDesc, OnecatMlaTopkMergeDesc, OnecatMoeActivation, OnecatMoeDenseDesc,
    OnecatMoeDenseSoftcapDesc, OnecatMoeFp8Qpn8GuRepackDesc, OnecatMoeFp8Qpn8GuSharedDesc,
    OnecatMoeFusedDesc, OnecatMoeGgufDesc, OnecatMoeMxfp4ForwardDesc, OnecatMoeMxfp4LatentDesc,
    OnecatMoeMxfp4PrepackDesc, OnecatMoeMxfp4QpnGuForwardDesc, OnecatMoeMxfp4QpnGuRepackDesc,
    OnecatMoeNvfp4GroupedDesc, OnecatMoeNvfp4PrepackDesc, OnecatMoeNvfp4SoftcapDesc,
    OnecatMoeRouterCoopPlanDesc, OnecatMoeRouterDesc, OnecatMoeRouterPlanDesc,
    OnecatMoeRouterSqrtSpDesc, OnecatMoeSigmoidTopkDesc, OnecatMoeSkinnyNvfp4W2Desc,
    OnecatMoeSkinnyNvfp4W13Desc, OnecatMoeSkinnyPrefillDesc, OnecatMoeSkinnyW2Desc,
    OnecatMoeSkinnyW13Desc, OnecatMoeWna16Desc, OnecatMtpAdvanceDesc, OnecatMtpCommitSyncDesc,
    OnecatMtpPrepRoundDesc, OnecatNgramDilatedConvDesc, OnecatNgramGateDesc,
    OnecatNvfp4ArgmaxRemapDesc, OnecatNvfp4DirectPushDesc, OnecatNvfp4QkvzBaDesc,
    OnecatNvfp4Qpn2ExDesc, OnecatNvfp4Qpn2Split4Desc, OnecatP2pArConvRmsNormDesc,
    OnecatPad3dIm2colDesc, OnecatPagedAttnDesc, OnecatPagedLatentInt8WriteDesc,
    OnecatPagedLatentWriteDesc, OnecatPenaltyMaskDesc, OnecatPooledKeyDesc,
    OnecatPooledKeyExpandDesc, OnecatQkNormMropeKvDesc, OnecatQkNormRopeKvDesc,
    OnecatQrClipScaleDesc, OnecatQsaDenseDecodeDesc, OnecatQsaFusedPrepDesc, OnecatQsaPreIndexDesc,
    OnecatQsaScorerDesc, OnecatQsaShardSelectDesc, OnecatQsaSparseAttnDesc, OnecatQsaTopkPagesDesc,
    OnecatQuantLayout, OnecatQuantizeNvfp4Desc, OnecatRelPagedAttnDesc, OnecatRmsNormDesc,
    OnecatRopeTailDesc, OnecatSampleDesc, OnecatSconvDynamicDesc, OnecatSconvResidualDesc,
    OnecatSconvStepDesc, OnecatSliceCopyDesc, OnecatSpecConvPrepareDesc, OnecatSpecCtxKvWriteDesc,
    OnecatSpecDraftAttnDesc, OnecatSpecDraftPrepDesc, OnecatSpecGateUpSiluDesc,
    OnecatSpecGemmWmmaDesc, OnecatSpecGroupedConvDesc, OnecatSpecMarkovDesc,
    OnecatSpecMixRmsNormDesc, OnecatSpecPagedGqaDesc, OnecatSpecRejectionTopkDesc,
    OnecatSpecRmsNormResDesc, OnecatSpecRnnMarkovDesc, OnecatSpecSelectorDesc, OnecatSpecTreeDesc,
    OnecatSpecTreeRowsDesc, OnecatSplit4WayDesc, OnecatStatus, OnecatStream,
    OnecatTemporalGnSiluDesc, OnecatTieredKvLayerDesc, OnecatTieredKvPackDesc,
    OnecatTieredKvResolveDesc, OnecatTieredKvWriteDesc, OnecatTpMergeSampleDesc,
    OnecatVisionLayerNormDesc, OnecatVisionPatchifyDesc, OnecatVisionRope2dDesc,
    OnecatVisionSdpaDesc, OnecatVisionSpatialMergeDesc, OnecatWideResDesc,
};

#[cfg(test)]
mod tests {
    use super::ensure_eager_cuda_module_loading;

    #[test]
    fn ensure_eager_cuda_module_loading_sets_value_when_unset() {
        ensure_eager_cuda_module_loading();
        assert!(std::env::var_os("CUDA_MODULE_LOADING").is_some());
    }
}
pub mod dense_vision;
