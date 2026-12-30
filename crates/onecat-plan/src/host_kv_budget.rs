// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Unified 4-Codec Host KV & HiCache Capacity Planner (pure Rust, zero FFI).
//
// Synthesizes 4-codec page budgeting (#2028) with unified single-budget HiCache + Active
// Sparse Host KV planning and single-process TP replica-group host deduplication.

use serde::{Deserialize, Serialize};

use crate::accel::{OnecwPackProbe, SpecAccelPolicy};
use crate::config::KvCodecKind;
use crate::model_config::{ModelConfig, ModelFamily};
use crate::plan::SM70ExecutionPlan;
use crate::qsa_index::{QSA_INDEX_DIM, QsaIndexMode};

const GIB: u64 = 1024 * 1024 * 1024;
const MIN_L1_HOT_BLOCKS: usize = 256;
/// Keep at least 40% of available KV VRAM as the GPU L1 hot pool so active sparse decode
/// maintains >95% hot-hit rates and generous zero-overhead Fast Path headroom.
const MAX_IDX_VRAM_FRACTION: f64 = 0.60;

/// Resolved Host KV operating mode derived from `--hicache-gb` and model architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HostKvTierMode {
    /// `--hicache-gb == 0`: GPU-resident KV only.
    #[default]
    Disabled,
    /// L2 Pinned Host RAM serves batched `page_first` prefix & session HiCache (all 7 families).
    PrefixHiCacheOnly,
    /// Unified single-budget L2 Host RAM serves BOTH L2 Prefix HiCache AND Active Sparse
    /// Host KV overflow (QSA / DSA sparse-attention families) with zero-overhead Fast Path.
    UnifiedActiveSparse,
}

/// Deterministic Host KV + L2 HiCache allocation plan attached to [`crate::SM70ExecutionPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HostKvPlan {
    pub mode: HostKvTierMode,
    /// Total pinned host RAM budget across all ranks (bytes).
    pub total_host_ram_bytes: u64,
    /// Per-rank active sparse host KV budget (bytes; 0 unless `UnifiedActiveSparse`).
    pub active_host_bytes_per_rank: u64,
    /// Per-rank L2 Prefix/Session HiCache budget (bytes). In `UnifiedActiveSparse` it holds
    /// prefix states only, see [`HostKvPlan::prefix_kv_bytes_per_rank`].
    pub prefix_hicache_bytes_per_rank: u64,
    /// Total planned virtual KV blocks (L1 + overflow) across all DCP shards.
    pub total_virtual_blocks: usize,
    /// Planned GPU L1 hot virtual KV blocks (Fast Path threshold when `<= l1_hot`).
    pub l1_hot_virtual_blocks: usize,
    /// Total shared KV capacity in tokens (`total_virtual_blocks * block_size`).
    pub total_capacity_tokens: usize,
    /// GPU L1 hot pool capacity in tokens (`l1_hot_virtual_blocks * block_size`).
    pub l1_hot_capacity_tokens: usize,
    /// Number of TP ranks sharing identical KV heads at `dcp_size == 1` (1, 2, or 4).
    /// Enables single-process Host RAM deduplication and reduced PCIe D2H traffic.
    pub kv_replica_group_size: usize,
}

impl HostKvPlan {
    #[inline]
    pub fn active_sparse_enabled(&self) -> bool {
        self.mode == HostKvTierMode::UnifiedActiveSparse
            && self.total_virtual_blocks > self.l1_hot_virtual_blocks
    }

    /// Only KV blocks are shared by replicas. Each rank owns its state slab.
    pub(crate) fn private_state_bytes_per_rank(&self) -> u64 {
        self.prefix_hicache_bytes_per_rank / self.kv_replica_group_size.max(1) as u64
    }

    /// Budget committed to evicted KV before measuring active RAM. When the pool fits
    /// on the GPU, copies get the full active share. A host-backed pool reserves it
    /// first and may return unused bytes after allocation.
    #[inline]
    pub fn prefix_kv_bytes_per_rank(&self, host_backed: bool) -> u64 {
        if !self.active_sparse_enabled() {
            self.prefix_hicache_bytes_per_rank
        } else if host_backed {
            0
        } else {
            self.active_host_bytes_per_rank
        }
    }
}

impl SM70ExecutionPlan {
    /// Host RAM per rank for copies of evicted KV blocks. The state tier is paid from the same
    /// share, except when the plan backs the KV pool with host RAM: then the share is all theirs.
    pub fn host_text_bytes_per_rank(&self, host_backed: bool) -> u64 {
        let share = self.host_kv.prefix_kv_bytes_per_rank(host_backed);
        if self.prefix_state.l2_state_enabled() && !self.host_kv.active_sparse_enabled() {
            share.saturating_sub(self.prefix_state.l2_host_bytes_per_rank)
        } else {
            share
        }
    }
}

/// Computes how many TP ranks store identical KV blocks (enabling single-process host
/// deduplication in L4 `SharedHostKvSlab`).
pub fn kv_replica_group_size(model_cfg: &ModelConfig, tp_size: usize, dcp_size: usize) -> usize {
    let tp = tp_size.max(1);
    let dcp = dcp_size.max(1);
    if dcp > 1 {
        return 1;
    }
    if matches!(
        model_cfg.family,
        ModelFamily::DeepseekV41 | ModelFamily::GlmLoop
    ) {
        return tp;
    }
    let kv_heads = model_cfg.num_key_value_heads;
    if kv_heads > 0 && kv_heads < tp && tp.is_multiple_of(kv_heads) {
        tp / kv_heads
    } else {
        1
    }
}

/// Exact compact host bytes for one physical KV page (`block_size` tokens, one layer, one rank):
/// `[K_data | V_data | K_scales | V_scales]`.
#[inline]
pub fn compact_kv_page_bytes(
    block_size: usize,
    local_kv_heads: usize,
    head_dim: usize,
    kv_codec: KvCodecKind,
) -> usize {
    let data = (block_size * local_kv_heads * head_dim * kv_codec.bytes_per_elem_x2()) / 2;
    let scales = if kv_codec.has_scales() {
        block_size * local_kv_heads * std::mem::size_of::<f32>()
    } else {
        0
    };
    2 * (data + scales)
}

/// Canonical KV codec for autoregressive MTP draft layers (Qwen4 / Flash-Next).
///
/// TQ4-NC targets use INT8 draft KV. A host-backed pool with DCP also uses INT8 for an
/// FP16 target. The same codec applies whether draft pages stay on GPU or join the active
/// host tier. Non-DCP FP16 keeps the fast unscaled fused decode kernel.
#[inline]
pub const fn resolve_mtp_draft_kv_codec(
    target: KvCodecKind,
    dcp_size: usize,
    host_backed: bool,
) -> KvCodecKind {
    match target {
        KvCodecKind::Tq4Nc => KvCodecKind::Int8PerTokenHead,
        KvCodecKind::Fp16 if host_backed && dcp_size > 1 => KvCodecKind::Int8PerTokenHead,
        _ => target,
    }
}

/// Canonical KV codec for DFlash2 parallel block draft layers (Qwen4 / Flash-Next / Qwen3.5).
///
/// - Under `Tq4Nc` target KV, DFlash2 always uses `Int8PerTokenHead` (no TQ4-NC DFlash2 kernels).
/// - When DFlash2 uses its fixed-size sliding KV ring (`uses_sliding_ring == true`), its VRAM cost
///   is constant (`0 B` per virtual KV block), so FP16 stays active to preserve both fused Volta
///   fast paths (`m8_all_ctx_kv` 2-launch and `dflash2_gqa` k1=8/d=128).
/// - When DFlash2 is unringed (`uses_sliding_ring == false`, e.g., Mini-PD ON or PP > 1) behind a
///   host-backed Active Sparse KV pool (`host_backed == true`), its 5 draft layers allocate GPU
///   pages for every virtual block (~40 KiB/block in FP16); auto-selecting `Int8PerTokenHead`
///   halves per-virtual-block draft VRAM with zero output-distribution drift.
#[inline]
pub const fn resolve_dflash2_draft_kv_codec(
    target: KvCodecKind,
    uses_sliding_ring: bool,
    host_backed: bool,
) -> KvCodecKind {
    match target {
        KvCodecKind::Tq4Nc => KvCodecKind::Int8PerTokenHead,
        KvCodecKind::Fp16 if host_backed && !uses_sliding_ring => KvCodecKind::Int8PerTokenHead,
        _ => target,
    }
}

/// Resolves the unified Host KV & HiCache plan from the single `--hicache-gb` budget,
/// GPU VRAM budget, codec, TP/DCP geometry, and model capabilities.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_host_kv_plan(
    model_cfg: &ModelConfig,
    hicache_cpu_gb: f32,
    enable_prefix_cache: bool,
    kv_codec: KvCodecKind,
    block_size: usize,
    tp_size: usize,
    pp_size: usize,
    dcp_size: usize,
    spec_policy: SpecAccelPolicy,
    mtp_steps: usize,
    pack_probe: Option<OnecwPackProbe>,
    avail_kv_vram_bytes: u64,
    native_gpu_blocks: usize,
    qsa_index: QsaIndexMode,
) -> HostKvPlan {
    // Prefix blocks carry index rows. Shards differ between ranks even where the KV is a copy.
    let replica_group = if qsa_index.is_sharded() {
        1
    } else {
        kv_replica_group_size(model_cfg, tp_size, dcp_size)
    };
    if !hicache_cpu_gb.is_finite() || hicache_cpu_gb <= 0.0 || block_size == 0 {
        return HostKvPlan {
            mode: HostKvTierMode::Disabled,
            total_virtual_blocks: native_gpu_blocks,
            l1_hot_virtual_blocks: native_gpu_blocks,
            total_capacity_tokens: native_gpu_blocks.saturating_mul(block_size),
            l1_hot_capacity_tokens: native_gpu_blocks.saturating_mul(block_size),
            kv_replica_group_size: replica_group,
            ..Default::default()
        };
    }

    let tp = tp_size.max(1);
    let dcp = dcp_size.max(1);
    let total_host_ram_bytes = ((f64::from(hicache_cpu_gb)) * (GIB as f64)) as u64;
    let unique_groups = (tp / replica_group).max(1);

    let prefix_only = HostKvPlan {
        mode: HostKvTierMode::PrefixHiCacheOnly,
        total_host_ram_bytes,
        active_host_bytes_per_rank: 0,
        prefix_hicache_bytes_per_rank: if enable_prefix_cache {
            total_host_ram_bytes / (unique_groups as u64)
        } else {
            0
        },
        total_virtual_blocks: native_gpu_blocks,
        l1_hot_virtual_blocks: native_gpu_blocks,
        total_capacity_tokens: native_gpu_blocks.saturating_mul(block_size),
        l1_hot_capacity_tokens: native_gpu_blocks.saturating_mul(block_size),
        kv_replica_group_size: replica_group,
    };

    // Active Sparse Host KV requires colocated PP1 sparse-indexed attention (QSA) with a
    // supported 16B-aligned KV codec and DCP in {1, 2}.
    let has_qsa = model_cfg.has_qsa_indexer(pack_probe);
    let codec_supported = matches!(
        kv_codec,
        KvCodecKind::Fp16
            | KvCodecKind::Fp8E4m3
            | KvCodecKind::Int8PerTokenHead
            | KvCodecKind::Tq4Nc
    );
    if model_cfg.family != ModelFamily::Qwen4Moe
        || !has_qsa
        || pp_size != 1
        || dcp > 2
        || !codec_supported
        || avail_kv_vram_bytes == 0
    {
        return prefix_only;
    }

    // Reserve a slice of the unified host RAM budget for prefix states when prefix cache is
    // enabled (25%, clamped to [2 GiB, 32 GiB], and never more than half when small). Cached KV
    // blocks stay in the host-backed pool itself, so they need no second copy here.
    let prefix_total_bytes = if enable_prefix_cache {
        let quarter = total_host_ram_bytes / 4;
        quarter
            .clamp(2 * GIB, 32 * GIB)
            .min(total_host_ram_bytes / 2)
    } else {
        0
    };
    let active_total_bytes = total_host_ram_bytes.saturating_sub(prefix_total_bytes);
    let active_per_rank_bytes = active_total_bytes / (tp as u64);
    let prefix_per_rank_bytes = prefix_total_bytes / (unique_groups as u64);

    let num_kv_layers = model_cfg.num_kv_layers().max(1);
    let has_dflash2 = spec_policy == SpecAccelPolicy::DFlash2Parallel && mtp_steps > 0;
    let mtp_kv_layers = if mtp_steps == 0 || has_dflash2 {
        0
    } else {
        pack_probe
            .map(|p| p.mtp_kv_layers)
            .filter(|&n| n > 0)
            .unwrap_or_else(|| model_cfg.mtp_num_hidden_layers.max(1))
    };
    let total_qsa_layers = num_kv_layers + mtp_kv_layers;
    let local_kv_heads = (model_cfg.num_key_value_heads / tp).max(1);
    let head_dim = model_cfg.head_dim.max(1);
    let page_bytes = compact_kv_page_bytes(block_size, local_kv_heads, head_dim, kv_codec);
    let host_bytes_per_phys_block = total_qsa_layers.saturating_mul(page_bytes);
    if host_bytes_per_phys_block == 0 {
        return prefix_only;
    }

    // Compute host-bounded virtual blocks (each rank stores 1/dcp of virtual blocks).
    let host_phys_blocks = (active_per_rank_bytes as usize) / host_bytes_per_phys_block;
    let host_virt_blocks = host_phys_blocks.saturating_mul(dcp);

    // Compute GPU-indexer-bounded virtual blocks while guaranteeing >= 40% of KV VRAM remains
    // for the GPU L1 hot pool (plus 24 bytes/page directory overhead per layer).
    let idx_block = qsa_index.block_bytes(tp, block_size, QSA_INDEX_DIM);
    let idx_per_vblock = total_qsa_layers * idx_block + (total_qsa_layers * 8) / dcp + 8; // generations[B] u64
    let max_idx_vram = ((avail_kv_vram_bytes as f64) * MAX_IDX_VRAM_FRACTION) as usize;
    let max_indexable_blocks = (i32::MAX as usize) / block_size - 1;
    let gpu_idx_virt_blocks = (max_idx_vram / idx_per_vblock.max(1)).min(max_indexable_blocks);

    let mut total_virtual_blocks = host_virt_blocks.min(gpu_idx_virt_blocks);
    // Align down to dcp multiple so every DCP shard has exact symmetric physical capacity.
    total_virtual_blocks = (total_virtual_blocks / dcp) * dcp;

    // Only activate UnifiedActiveSparse when Host RAM genuinely expands total KV capacity
    // beyond native GPU-resident capacity! Otherwise keep 100% GPU-resident + deduplicated
    // PrefixHiCache (`prefix_only` already divides by `unique_groups`).
    if total_virtual_blocks <= native_gpu_blocks {
        return prefix_only;
    }

    let idx_vram_used = total_virtual_blocks.saturating_mul(idx_per_vblock);
    let hot_vram_avail = (avail_kv_vram_bytes as usize).saturating_sub(idx_vram_used);
    // Each GPU hot physical block stores K/V data + scales + 20B hot directory metadata per layer.
    let hot_bytes_per_vblock = (total_qsa_layers.saturating_mul(page_bytes + 20) / dcp).max(1);
    let mut l1_hot_virtual_blocks = (hot_vram_avail / hot_bytes_per_vblock)
        .min(total_virtual_blocks)
        .saturating_sub(dcp);
    l1_hot_virtual_blocks = (l1_hot_virtual_blocks / dcp) * dcp;

    let min_hot = MIN_L1_HOT_BLOCKS.min(native_gpu_blocks / 2).max(64);
    if l1_hot_virtual_blocks < min_hot || total_virtual_blocks <= l1_hot_virtual_blocks {
        return prefix_only;
    }

    HostKvPlan {
        mode: HostKvTierMode::UnifiedActiveSparse,
        total_host_ram_bytes,
        active_host_bytes_per_rank: active_per_rank_bytes,
        prefix_hicache_bytes_per_rank: prefix_per_rank_bytes,
        total_virtual_blocks,
        l1_hot_virtual_blocks,
        total_capacity_tokens: total_virtual_blocks.saturating_mul(block_size),
        l1_hot_capacity_tokens: l1_hot_virtual_blocks.saturating_mul(block_size),
        kv_replica_group_size: replica_group,
    }
}

/// Computes the maximum safe pinned Host RAM budget from container/OS available RAM,
/// always preserving at least `max(4 GiB, 25% of available RAM)` for OS, page cache,
/// and runtime overhead so `--hicache-gb` never triggers Linux OOM-Killer.
#[inline]
pub fn safe_pinned_host_ram_cap_bytes(available_host_ram_bytes: u64) -> u64 {
    const MIN_OS_RESERVE_BYTES: u64 = 4 * GIB;
    let after_fixed = available_host_ram_bytes.saturating_sub(MIN_OS_RESERVE_BYTES);
    let pct_75 = (available_host_ram_bytes / 4).saturating_mul(3);
    after_fixed.min(pct_75)
}

impl crate::SM70ExecutionPlan {
    /// Clamps `self.hicache_cpu_gb` and `self.host_kv` once at engine startup against real
    /// container/host available RAM so all TP ranks receive an identical safe pinned budget.
    /// Returns `Some(warning)` when clamping or disabling occurred.
    pub fn clamp_host_kv_to_available_ram(
        &mut self,
        model_cfg: &ModelConfig,
        pack_dir: &std::path::Path,
        available_host_ram_bytes: u64,
    ) -> Option<String> {
        if self.hicache_cpu_gb <= 0.0 || self.host_kv.total_host_ram_bytes == 0 {
            return None;
        }
        let safe_cap = safe_pinned_host_ram_cap_bytes(available_host_ram_bytes);
        if self.host_kv.total_host_ram_bytes <= safe_cap {
            return None;
        }
        let requested_gb = self.hicache_cpu_gb;
        let avail_gb = available_host_ram_bytes as f64 / GIB as f64;
        let clamped_gb = if safe_cap < GIB / 2 {
            0.0
        } else {
            ((safe_cap as f64 / GIB as f64) * 10.0).floor() as f32 / 10.0
        };
        let mtp_steps = if self.accel.spec.active {
            self.accel.spec_draft_steps
        } else {
            0
        };
        let pack_probe = crate::accel::probe_onecw_pack(pack_dir);
        let new_host_kv = resolve_host_kv_plan(
            model_cfg,
            clamped_gb,
            self.enable_prefix_cache,
            self.kv_codec,
            self.block_size,
            self.tp_size,
            self.pp_size,
            self.dcp_size,
            self.accel.spec.policy,
            mtp_steps,
            pack_probe,
            self.vram.kv_cache_bytes,
            self.vram.num_kv_blocks,
            self.scheduler.qsa_index,
        );
        self.hicache_cpu_gb = clamped_gb;
        self.host_kv = new_host_kv;
        // Keep the explicit state reservation in step with the clamped KV share.
        // A zero cap must not enable the automatic state pool.
        let state = &mut self.prefix_state;
        (
            state.l2_host_slots,
            state.l2_host_bytes_per_rank,
            state.l2_auto_enabled,
        ) = crate::resolve_l2_state_pool_budget(
            state.kind,
            model_cfg.family.supports_l2_state_offload(),
            model_cfg.family.supports_l2_hicache() && !self.host_kv.active_sparse_enabled(),
            self.enable_prefix_cache,
            state.host_bytes_per_slot,
            self.tp_size,
            self.host_kv.private_state_bytes_per_rank(),
            false,
            0,
        );
        let eff_cap = if self.host_kv.active_sparse_enabled() {
            self.host_kv
                .total_capacity_tokens
                .max(self.vram.kv_capacity_tokens)
        } else {
            self.vram.kv_capacity_tokens
        };
        if self.max_context > eff_cap && eff_cap >= self.block_size {
            self.max_context = (eff_cap / self.block_size) * self.block_size;
        }
        if clamped_gb <= 0.0 {
            Some(format!(
                "--hicache-gb {requested_gb:.1} disabled: only {avail_gb:.1} GiB host RAM available \
                 (requires >4.5 GiB headroom to avoid Linux OOM-Killer); continuing with GPU-only KV"
            ))
        } else {
            Some(format!(
                "--hicache-gb {requested_gb:.1} clamped to {clamped_gb:.1} GiB based on \
                 {avail_gb:.1} GiB available host RAM (reserving OS/cgroup headroom to prevent OOM)"
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn mock_qwen4_cfg(num_layers: usize, full_interval: usize) -> ModelConfig {
        ModelConfig::from_json_value(&json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "model_type": "qwen4_moe_text",
                "vocab_size": 248320,
                "hidden_size": 2560,
                "num_hidden_layers": num_layers,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "full_attention_interval": full_interval,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "num_experts": 512,
                "num_experts_per_tok": 8,
                "mtp_num_hidden_layers": 1
            }
        }))
        .unwrap()
    }

    #[test]
    fn small_hicache_stays_prefix_only_large_expands_active_sparse_across_4_codecs() {
        let cfg = mock_qwen4_cfg(64, 4); // 16 QSA layers (Flash-Next geometry)
        let avail_vram = 5 * GIB;
        let native_blocks = 39_598; // ~633K tokens INT8 TP4/DCP2

        // Small 2 GiB hicache cannot beat native GPU capacity -> stays PrefixHiCacheOnly.
        let small = resolve_host_kv_plan(
            &cfg,
            2.0,
            true,
            KvCodecKind::Int8PerTokenHead,
            16,
            4,
            1,
            2,
            SpecAccelPolicy::MtpAutoregressive,
            4,
            None,
            avail_vram,
            native_blocks,
            QsaIndexMode::ReplicatedFp16,
        );
        assert_eq!(small.mode, HostKvTierMode::PrefixHiCacheOnly);
        assert_eq!(small.total_virtual_blocks, native_blocks);

        // 64 GiB unified host RAM expands capacity across all 4 codecs while keeping big L1 hot pool!
        for codec in [
            KvCodecKind::Fp16,
            KvCodecKind::Fp8E4m3,
            KvCodecKind::Int8PerTokenHead,
            KvCodecKind::Tq4Nc,
        ] {
            let plan = resolve_host_kv_plan(
                &cfg,
                64.0,
                true,
                codec,
                16,
                4,
                1,
                2,
                SpecAccelPolicy::MtpAutoregressive,
                4,
                None,
                avail_vram,
                native_blocks,
                QsaIndexMode::ReplicatedFp16,
            );
            assert_eq!(
                plan.mode,
                HostKvTierMode::UnifiedActiveSparse,
                "expected UnifiedActiveSparse for {codec:?}"
            );
            assert!(plan.total_virtual_blocks > native_blocks * 2);
            assert!(plan.l1_hot_virtual_blocks >= MIN_L1_HOT_BLOCKS);
            assert!(plan.prefix_hicache_bytes_per_rank > 0);
            assert_eq!(plan.total_virtual_blocks % 2, 0);
            assert_eq!(plan.l1_hot_virtual_blocks % 2, 0);
        }
    }

    #[test]
    fn non_sparse_models_use_prefix_hicache_only_and_dedup_replicas() {
        let mut cfg = mock_qwen4_cfg(40, 4);
        cfg.family = ModelFamily::DeepseekV41;
        cfg.num_key_value_heads = 1;
        assert_eq!(kv_replica_group_size(&cfg, 4, 1), 4);
        assert_eq!(kv_replica_group_size(&cfg, 4, 4), 1);

        cfg.family = ModelFamily::MuseGlimmer;
        cfg.num_key_value_heads = 2;
        assert_eq!(kv_replica_group_size(&cfg, 4, 1), 2);
        let plan = resolve_host_kv_plan(
            &cfg,
            64.0,
            true,
            KvCodecKind::Int8PerTokenHead,
            16,
            4,
            1,
            1,
            SpecAccelPolicy::DFlash2Parallel,
            7,
            None,
            10 * GIB,
            100_000,
            QsaIndexMode::ReplicatedFp16,
        );
        assert_eq!(plan.mode, HostKvTierMode::PrefixHiCacheOnly);
        assert_eq!(plan.kv_replica_group_size, 2);
        // 2 replica groups across 4 ranks -> each unique group gets 32 GiB instead of 16 GiB!
        assert_eq!(plan.prefix_hicache_bytes_per_rank, 32 * GIB);
    }

    #[test]
    fn small_hicache_fallback_preserves_replica_group_dedup_and_safe_ram_cap() {
        let cfg = mock_qwen4_cfg(40, 4);
        // TP=4, DCP=1, 2 KV heads -> replica_group = 2, unique_groups = 2.
        // 4 GiB hicache cannot beat native 32K blocks -> falls back to PrefixHiCacheOnly
        // and MUST keep `4 GiB / 2 = 2 GiB` per rank (not `4 GiB / 4 = 1 GiB`).
        let plan = resolve_host_kv_plan(
            &cfg,
            4.0,
            true,
            KvCodecKind::Fp16,
            16,
            4,
            1,
            1,
            SpecAccelPolicy::None,
            0,
            None,
            8 * GIB,
            32_768,
            QsaIndexMode::ReplicatedFp16,
        );
        assert_eq!(plan.mode, HostKvTierMode::PrefixHiCacheOnly);
        assert_eq!(plan.kv_replica_group_size, 2);
        assert_eq!(plan.prefix_hicache_bytes_per_rank, 2 * GIB);

        // Safe host RAM cap reserves at least max(4 GiB, 25% of available RAM).
        assert_eq!(safe_pinned_host_ram_cap_bytes(3 * GIB), 0);
        assert_eq!(safe_pinned_host_ram_cap_bytes(12 * GIB), 8 * GIB);
        assert_eq!(safe_pinned_host_ram_cap_bytes(64 * GIB), 48 * GIB);
    }

    #[test]
    fn speculative_draft_kv_codec_policy_balances_host_kv_capacity_and_fast_kernels() {
        use KvCodecKind::{Fp8E4m3, Fp16, Int8PerTokenHead, Tq4Nc};

        // MTP: compress FP16 -> INT8 only behind a host-backed pool when DCP is active.
        assert_eq!(resolve_mtp_draft_kv_codec(Fp16, 2, true), Int8PerTokenHead);
        assert_eq!(resolve_mtp_draft_kv_codec(Fp16, 2, false), Fp16);
        assert_eq!(resolve_mtp_draft_kv_codec(Fp16, 1, true), Fp16);
        assert_eq!(resolve_mtp_draft_kv_codec(Fp8E4m3, 2, true), Fp8E4m3);
        assert_eq!(
            resolve_mtp_draft_kv_codec(Tq4Nc, 1, false),
            Int8PerTokenHead
        );

        // DFlash2: keep FP16 on sliding ring (0 B/vblock, preserves fused Volta kernels) or
        // GPU-only pools; auto-compress FP16 -> INT8 when unringed behind a host-backed pool.
        assert_eq!(resolve_dflash2_draft_kv_codec(Fp16, true, true), Fp16);
        assert_eq!(resolve_dflash2_draft_kv_codec(Fp16, true, false), Fp16);
        assert_eq!(resolve_dflash2_draft_kv_codec(Fp16, false, false), Fp16);
        assert_eq!(
            resolve_dflash2_draft_kv_codec(Fp16, false, true),
            Int8PerTokenHead
        );
        assert_eq!(
            resolve_dflash2_draft_kv_codec(Fp8E4m3, false, true),
            Fp8E4m3
        );
        assert_eq!(
            resolve_dflash2_draft_kv_codec(Tq4Nc, true, false),
            Int8PerTokenHead
        );
    }
}
