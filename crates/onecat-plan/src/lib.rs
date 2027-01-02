// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Deterministic SM70 Execution Planner & Configuration crate.

pub mod accel;
pub mod backend;
pub mod capabilities;
mod capacity;
pub mod config;
mod device_probe;
#[cfg(any(test, feature = "test-support"))]
pub mod fixtures;
mod glimmer_budget;
pub mod glm_loop_config;
pub mod host_kv_budget;
pub mod inkling2_layout;
pub mod lane;
mod lane_policy;
pub mod mistral5_config;
pub mod model_config;
mod nvfp4_scales;
pub mod plan;
mod plan_widths;
mod prefix_budget;
#[cfg(any(test, feature = "test-support"))]
pub mod test_env;
pub use prefix_budget::compute_dynamic_prefix_gdn_slots_plan;
pub mod qsa_index;
mod qwen4_budget;
mod qwen4_rope;
pub mod recipe;
pub mod scheduler_config;
mod short_prompt_chunking;
mod stage_layout;
pub mod state_pool_budget;
pub mod topology;
mod vision_buffers;
#[cfg(test)]
mod vision_buffers_tests;
pub mod vision_switch;
mod vram_budget;

pub use accel::{
    AccelDecision, AccelerationProfile, AccelerationRegistry, CommAccelPolicy, GemmAccelPolicy,
    LmHeadAccelPolicy, LmHeadTop1Policy, MoeAccelPolicy, SpecAccelPolicy, pack_has_dflash2,
};
pub use backend::{
    ArchBackend, BackendCapabilities, backend_mismatch, ensure_backend_serves_stage,
    resolve_backend_library, resolve_backend_library_with_env,
};
pub use capabilities::ModelCapabilities;
pub use capacity::VISION_WORKSPACE_HEADROOM_BYTES;
pub use config::{EngineConfig, KvCodecKind};
pub use glm_loop_config::GlmLoopConfig;
pub use host_kv_budget::{
    HostKvPlan, HostKvTierMode, compact_kv_page_bytes, kv_replica_group_size,
    resolve_dflash2_draft_kv_codec, resolve_mtp_draft_kv_codec,
};
pub use inkling2_layout::{Inkling2CacheLayout, LoopBlendSelection};
pub use lane::{PrefillLanePlan, PrefillLaneTier};
pub use model_config::{LayerKind, ModelConfig, ModelFamily, QuantScheme};
pub use nvfp4_scales::{
    GEMMA4_EXPERT_SCALES, GLM_EXPERT_SCALES, INKLING2_EXPERT_SCALES, Nvfp4Scales,
    QWEN4_EXPERT_SCALES,
};
pub use plan::{
    ContextCapacityBounds, DEFAULT_GRAPH_BUCKETS, KernelSelection, SM70ExecutionPlan, VramBudget,
};
pub use qsa_index::{QSA_INDEX_DIM, QsaIndexLayout, QsaIndexMode, QsaIndexer, QsaSelectPlan};
pub use qwen4_budget::dflash2_ring_pages;
pub use qwen4_rope::{Qwen4Rope, Qwen4RopeSource};
pub use recipe::{AttentionKind, MacroBlockDesc, ModelRecipe, ResidualKind, SpecDraftKind};
pub use scheduler_config::{
    DEFAULT_PREFIX_STATE_VRAM_RATIO, DEFAULT_SCHEDULE_CONSERVATIVENESS, HybridCheckpointLevelKind,
    MAX_PREFIX_STATE_VRAM_RATIO, MAX_SCHEDULE_CONSERVATIVENESS, MIN_PREFIX_STATE_VRAM_RATIO,
    PdRole, RadixEvictionPolicyKind, SchedulePolicyKind, SchedulerPolicyConfig,
};
pub use short_prompt_chunking::ShortPromptChunking;
pub use stage_layout::{DEFAULT_TP_WIDTH, StageLayout, VALID_TP_WIDTHS};
pub use state_pool_budget::{
    MAX_L1_LARGE_STATE_SLOTS, MAX_L1_SMALL_STATE_SLOTS, MAX_L2_HOST_STATE_SLOTS, PrefixStateBudget,
    PrefixStateKind, SWA_HOST_META_HEADER_BYTES, compute_safe_host_ram_bytes,
    compute_unified_prefix_state_slots, estimate_prefix_state_slot_bytes,
    probe_safe_host_ram_bytes, resolve_l2_state_pool_budget,
};
pub use topology::TopologyConfig;
pub use vision_buffers::{
    VISION_BATCH_MERGED_TOKENS, VISION_ROWS_PER_CHUNK, VisionBufferBytes, VisionBuffers,
    VisionDequantBytes, VisionWorkspaceDims, dequant_workspace_bytes,
};
pub use vram_budget::{DEFAULT_AUTO_MAX_CONCURRENCY, format_tight_capacity_warning};
