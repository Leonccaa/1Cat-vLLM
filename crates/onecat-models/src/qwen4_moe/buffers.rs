// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Qwen4-MoE live KV/GDN cache allocation, QSA aux rings, and slot management (safe Rust).

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, ONECAT_QSA_RING_SLOT_BYTES, OnecatStream, Session,
};
use onecat_plan::{KvCodecKind, QsaIndexLayout, SM70ExecutionPlan};
use onecat_weights::WeightArena;
use tracing::info;

use crate::blocks::gdn_pool::prefix_slots_with_ratio;
use crate::blocks::kv_budget::{
    DEFAULT_DEFERRED_RUNTIME_BYTES, PostKvDeferredReserve, default_graph_headroom_bytes,
    query_live_kv_budget,
};
use crate::blocks::{
    GdnPoolConfig, HybridGdnPool, PagedKvArena, TieredKvConfig, TieredKvShared, VisionBridge,
};

use super::Qwen4MoeRank;
pub(super) use super::kv_budget::{
    Qwen4KvBudgetArgs, Qwen4KvBudgetResult, compute_qwen4_gdn_slots, compute_qwen4_kv_budget,
    df_kv_buffer_layout, effective_df_kv_codec,
};
use super::tiered_kv::alloc_qwen4_kv_arena_and_tiered;

pub(super) struct KvAndGdnCaches {
    pub df_ring: Option<super::dflash2_ring::Layout>,
    pub(super) qsa_ring_slot_bytes: usize,
    pub(super) total_virtual_blocks: usize,
    pub(super) kv_arena: PagedKvArena,
    pub(super) tiered_kv: Option<TieredKvShared>,
    pub(super) mtp_tier_config: Option<TieredKvConfig>,
    pub(super) gdn_pool: HybridGdnPool,
    pub(super) k_idx_caches: Vec<DeviceBuffer>,
    pub(super) qsa_raw_k_rings: Vec<DeviceBuffer>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn alloc_kv_and_gdn_caches(
    sess: &Session,
    arena: &WeightArena,
    plan: &SM70ExecutionPlan,
    rank: usize,
    tp_size: usize,
    vocab_size: i32,
    hidden_size: i32,
    top_k: i32,
    block_size: i32,
    local_q_heads: i32,
    local_kv_heads: i32,
    head_dim: i32,
    use_hc: bool,
    num_kv_layers: usize,
    num_gdn_layers: usize,
    has_qsa_indexer: bool,
    qsa_index: &QsaIndexLayout,
    qsa_indexer_dim: i32,
    gdn_k_heads_local: i32,
    gdn_v_heads_local: i32,
    gdn_k_head_dim: i32,
    gdn_v_head_dim: i32,
    gdn_conv_kernel: i32,
    max_step_tokens: usize,
    max_batch: usize,
    usable_gdn_slots: usize,
    phys_gdn_slots: usize,
    spec_steps: usize,
    spec_rbuf_nmax: usize,
    df_meta_early: Option<&[i32]>,
    mtp_kv_layers: usize,
    mtp_min_hot: Option<usize>,
    min_prepack_workspace_bytes: usize,
    stream: OnecatStream,
) -> Result<KvAndGdnCaches> {
    if !matches!(
        plan.kv_codec,
        KvCodecKind::Fp16
            | KvCodecKind::Fp8E4m3
            | KvCodecKind::Int8PerTokenHead
            | KvCodecKind::Tq4Nc
    ) {
        bail!(
            "Qwen4Moe KV cache supports fp16, fp8_e4m3, int8_per_token_head, or tq4_nc (got {})",
            plan.kv_codec.as_str()
        );
    }
    if plan.kv_codec == KvCodecKind::Tq4Nc {
        let info = onecat_ops::runtime::query_backend_info()?;
        let caps = onecat_plan::BackendCapabilities::from_backend_info(&info);
        if !caps.contains(onecat_plan::BackendCapabilities::KV_TQ4_QSA_D256) {
            bail!(
                "loaded backend library ({}, abi={}) does not advertise ONECAT_CAP_KV_TQ4_QSA_D256; \
                 rebuild or update lib1cat_sm70.so before using --kv-codec tq4_nc",
                info.backend_lib,
                info.abi_version
            );
        }
    }

    let dcp_size = plan.dcp_size.max(1);
    let dcp_rank = plan.dcp_rank(rank);
    let df_kv_codec = effective_df_kv_codec(plan.kv_codec);
    let df_kv_per_block = super::types::df_kv_per_block_bytes(
        df_meta_early,
        block_size as usize,
        tp_size,
        df_kv_codec,
    );
    let prefill_lane_reserve_bytes = if plan.prefill_lane.enabled {
        plan.prefill_lane.estimated_vram_reserve_bytes
    } else {
        0
    };
    let budget_args = Qwen4KvBudgetArgs {
        usable_vram_bytes: plan.vram.usable_vram_bytes as usize,
        total_vram_bytes: plan.vram.total_vram_bytes as usize,
        nvlink_full_mesh: plan.nvlink_full_mesh,
        arena_bytes: arena.resident_bytes(),
        tp_size,
        dcp_size,
        vocab_size: vocab_size as usize,
        hidden_size: hidden_size as usize,
        local_q_heads: local_q_heads as usize,
        local_kv_heads: local_kv_heads as usize,
        head_dim: head_dim as usize,
        block_size: block_size as usize,
        kv_codec: plan.kv_codec,
        top_k: top_k as usize,
        use_hc,
        num_kv_layers,
        num_gdn_layers,
        has_qsa_indexer,
        qsa_idx_block_bytes: qsa_index.block_bytes(),
        qsa_indexer_dim: qsa_indexer_dim as usize,
        gdn_k_heads_local: gdn_k_heads_local as usize,
        gdn_v_heads_local: gdn_v_heads_local as usize,
        gdn_k_head_dim: gdn_k_head_dim as usize,
        gdn_v_head_dim: gdn_v_head_dim as usize,
        gdn_conv_kernel: gdn_conv_kernel as usize,
        phys_gdn_slots,
        enable_prefix_cache: plan.enable_prefix_cache,
        max_step_tokens,
        max_batch,
        spec_steps,
        spec_rbuf_nmax,
        df_kv_per_block,
        has_dflash2: df_meta_early.is_some(),
        mtp_kv_layers,
        min_prepack_workspace_bytes,
        prefill_lane_reserve_bytes,
        prefix_ratio: plan.scheduler.prefix_state_vram_ratio,
        min_kv_tokens_for_ctx: plan.max_context,
    };
    let fallback_budget = compute_qwen4_kv_budget(&budget_args);

    // All-Fixed-First, Size-KV-Last: weights, DCP, LM head + QPN, scratch + workspace, MoE
    // prepacks, HC/GDN/Attn M8 packs, VisionBridge, and DFlash2 Phase-1 are ALREADY resident
    // on GPU. Measure live `free_now` and reserve ONLY genuine post-KV allocations!
    let base_gdn_phys_bytes = fallback_budget
        .gdn_phys_vram_bytes
        .saturating_sub(fallback_budget.prefix_gdn_budget_bytes);
    let max_bt_cap = plan.max_context.div_ceil(block_size as usize) + 1;
    let step_io_est = (max_step_tokens * 12 + max_batch * (max_bt_cap + 8) * 4 + 8 * 1024 * 1024)
        .next_multiple_of(1024 * 1024);
    let has_ple = (0..(num_kv_layers + num_gdn_layers).max(2)).any(|li| {
        arena
            .get_opt(&format!("layers.{li}.ple.meta_i64"))
            .is_some()
    });
    let hyper_dim_est = if use_hc {
        (hidden_size as usize) * 4
    } else {
        hidden_size as usize
    };
    let ple_est = if has_ple {
        max_step_tokens * ((hidden_size as usize) + hyper_dim_est) * 2
            + 2 * hyper_dim_est * (hidden_size as usize)
            + (phys_gdn_slots + 256) * hyper_dim_est * 9 * 2
    } else {
        0
    };
    let mtp_non_kv_est = if mtp_kv_layers > 0 && df_meta_early.is_none() {
        256 * 1024 * 1024
    } else {
        0
    };
    let qsa_ring_est = if has_qsa_indexer {
        num_kv_layers * (phys_gdn_slots + 256) * ONECAT_QSA_RING_SLOT_BYTES
    } else {
        0
    };
    let deferred = PostKvDeferredReserve {
        vision_workspace_bytes: VisionBridge::estimated_post_kv_workspace_bytes(arena),
        graph_headroom_bytes: default_graph_headroom_bytes(plan.enable_cudagraph, spec_steps),
        prefill_lane_bytes: prefill_lane_reserve_bytes,
        deferred_runtime_bytes: DEFAULT_DEFERRED_RUNTIME_BYTES,
        post_kv_fixed_bytes: base_gdn_phys_bytes
            .saturating_add(step_io_est)
            .saturating_add(ple_est)
            .saturating_add(mtp_non_kv_est)
            .saturating_add(qsa_ring_est),
    };
    let live = query_live_kv_budget(
        sess,
        plan,
        deferred,
        fallback_budget
            .avail_kv_bytes
            .saturating_add(fallback_budget.prefix_gdn_budget_bytes),
    );
    let mut budget = if live.used_live_query {
        let gdn_qkv_local = 2 * (gdn_k_heads_local as usize) * (gdn_k_head_dim as usize)
            + (gdn_v_heads_local as usize) * (gdn_v_head_dim as usize);
        let gdn_conv_slot = gdn_qkv_local * (gdn_conv_kernel as usize).saturating_sub(1) * 2;
        let gdn_ssm_slot = (gdn_v_heads_local as usize)
            * (gdn_k_head_dim as usize)
            * (gdn_v_head_dim as usize)
            * 4;
        let min_kv_bytes = if plan.max_context > 0 && block_size > 0 {
            plan.max_context
                .div_ceil(block_size as usize)
                .saturating_add(1)
                .saturating_mul(fallback_budget.total_per_block)
        } else {
            0
        };
        let (prefix_gdn_slots, prefix_gdn_budget_bytes) = prefix_slots_with_ratio(
            plan.enable_prefix_cache,
            num_gdn_layers,
            gdn_conv_slot,
            gdn_ssm_slot,
            live.avail_bytes,
            max_batch,
            min_kv_bytes,
            plan.scheduler.prefix_state_vram_ratio,
        );
        let avail_kv_bytes = live.avail_bytes.saturating_sub(prefix_gdn_budget_bytes);
        let max_indexable = (i32::MAX as usize) / (block_size as usize).max(1) - 1;
        Qwen4KvBudgetResult {
            workspace_bytes: fallback_budget.workspace_bytes,
            total_per_block: fallback_budget.total_per_block,
            gdn_phys_vram_bytes: base_gdn_phys_bytes.saturating_add(prefix_gdn_budget_bytes),
            prefix_gdn_slots,
            prefix_gdn_budget_bytes,
            runtime_and_scratch_bytes: live.deferred_bytes,
            avail_kv_bytes,
            total_kv_blocks: (avail_kv_bytes / fallback_budget.total_per_block).min(max_indexable),
        }
    } else {
        fallback_budget
    };

    // Keep prefix snapshot and lane reservations unchanged. Only the main arena scales
    // with context when a rank owns an independent per-sequence draft window.
    let df_ring = df_meta_early
        .and_then(|m| {
            if plan.prefill_lane.enabled
                || plan.pp_size() != 1
                || !has_qsa_indexer
                || num_gdn_layers == 0
            {
                return None;
            }
            super::dflash2_ring::Layout::new(
                *m.get(10)?,
                block_size as usize,
                spec_rbuf_nmax + phys_gdn_slots + 1 + budget.prefix_gdn_slots,
                spec_steps,
            )
        })
        .filter(|r| {
            let cap_blocks = if plan.host_kv.active_sparse_enabled() {
                plan.host_kv
                    .total_virtual_blocks
                    .max(budget.total_kv_blocks)
            } else {
                budget.total_kv_blocks
            };
            let table_bytes =
                spec_rbuf_nmax * (plan.max_context.div_ceil(block_size as usize) + 1) * 4;
            let reserved = r.blocks() * df_kv_per_block + table_bytes + max_step_tokens * 4 + 65536;
            r.blocks() < cap_blocks && reserved * 2 < budget.avail_kv_bytes
        });
    if let Some(r) = df_ring {
        let table_bytes = spec_rbuf_nmax * (plan.max_context.div_ceil(block_size as usize) + 1) * 4;
        let reserved = r.blocks() * df_kv_per_block + table_bytes + max_step_tokens * 4 + 65536;
        budget.avail_kv_bytes = budget.avail_kv_bytes.saturating_sub(reserved);
        budget.total_per_block -= df_kv_per_block;
        budget.total_kv_blocks = (budget.avail_kv_bytes / budget.total_per_block)
            .min(i32::MAX as usize / block_size as usize - 1);
        if rank == 0 {
            info!(
                window = r.window,
                draft_blocks = r.blocks(),
                reserved,
                "DFlash2 sliding KV ring"
            );
        }
    }
    let workspace_bytes = budget.workspace_bytes;
    let native_total_kv_blocks =
        onecat_plan::VramBudget::require_blocks(budget.total_kv_blocks, 64)?;
    let df_kv_per_block_tiered = if df_ring.is_some() {
        0
    } else {
        let host_df_codec = onecat_plan::resolve_dflash2_draft_kv_codec(plan.kv_codec, false, true);
        super::types::df_kv_per_block_bytes(
            df_meta_early,
            block_size as usize,
            tp_size,
            host_df_codec,
        )
    };
    let (kv_arena, mut tiered_kv, total_virtual_blocks, mtp_tier_config) =
        alloc_qwen4_kv_arena_and_tiered(
            sess,
            &plan.host_kv,
            budget.avail_kv_bytes,
            native_total_kv_blocks,
            num_kv_layers,
            block_size as usize,
            local_kv_heads as usize,
            head_dim as usize,
            plan.kv_codec,
            dcp_size,
            dcp_rank,
            has_qsa_indexer,
            qsa_index.block_bytes(),
            mtp_kv_layers,
            df_kv_per_block_tiered,
            mtp_min_hot,
            max_step_tokens,
            max_batch,
            rank,
            stream,
        )?;
    let idx_total_blocks = total_virtual_blocks + 1;
    if rank == 0 {
        info!(
            used_live_query = live.used_live_query,
            free_now_mb = live.free_now_bytes / (1024 * 1024),
            target_free_mb = live.target_free_bytes / (1024 * 1024),
            deferred_mb = budget.runtime_and_scratch_bytes / (1024 * 1024),
            kv_codec = plan.kv_codec.as_str(),
            qsa_index = plan.scheduler.qsa_index.as_str(),
            dcp_size,
            total_kv_blocks = idx_total_blocks,
            l1_hot_kv_blocks = kv_arena.usable_blocks,
            tiered_active_sparse = tiered_kv.is_some(),
            plan_kv_blocks = plan.vram.num_kv_blocks,
            per_block_kb = budget.total_per_block / 1024,
            avail_kv_mb = budget.avail_kv_bytes / (1024 * 1024),
            gdn_phys_mb = budget.gdn_phys_vram_bytes / (1024 * 1024),
            prefix_gdn_slots = budget.prefix_gdn_slots,
            workspace_mb = workspace_bytes / (1024 * 1024),
            prefill_lane_reserve_mb = prefill_lane_reserve_bytes / (1024 * 1024),
            spec_steps,
            mtp_kv_layers,
            "budgeted Qwen4 live KV cache blocks (All-Fixed-First Size-KV-Last + DCP + Host KV)"
        );
    }

    let mut gdn_pool = HybridGdnPool::alloc(
        sess,
        &GdnPoolConfig {
            num_layers: num_gdn_layers,
            k_heads_local: gdn_k_heads_local,
            v_heads_local: gdn_v_heads_local,
            k_head_dim: gdn_k_head_dim,
            v_head_dim: gdn_v_head_dim,
            conv_kernel: gdn_conv_kernel,
            usable_slots: usable_gdn_slots,
            phys_usable_slots: phys_gdn_slots,
            enable_prefix_cache: plan.enable_prefix_cache,
            prefix_budget_bytes: budget.prefix_gdn_budget_bytes,
        },
        stream,
    )?;
    if spec_steps > 0 {
        gdn_pool.init_verify_replay(sess, rank, spec_rbuf_nmax, spec_steps + 1, false, stream)?;
    }

    let idx_cache_bytes = if has_qsa_indexer {
        idx_total_blocks * qsa_index.block_bytes()
    } else {
        0
    };
    let qsa_ring_slot_bytes = ONECAT_QSA_RING_SLOT_BYTES;
    let mut k_idx_caches = Vec::with_capacity(num_kv_layers);
    let mut qsa_raw_k_rings = Vec::with_capacity(num_kv_layers);
    if has_qsa_indexer {
        for _ in 0..num_kv_layers {
            k_idx_caches.push(sess.alloc_zeroed(idx_cache_bytes, stream)?);
            qsa_raw_k_rings
                .push(sess.alloc_zeroed(gdn_pool.total_slots * qsa_ring_slot_bytes, stream)?);
        }
    }

    // Only the target uses the unused tail. The draft keeps its own indices
    // and independent hot pool. A concurrent prefill lane could write ahead.
    if has_qsa_indexer
        && qsa_index.mode() == onecat_plan::QsaIndexMode::ShardedFp16
        && plan.kv_codec == KvCodecKind::Int8PerTokenHead
        && !plan.prefill_lane.enabled
        && tp_size == 4
        && dcp_size == 2
        && mtp_tier_config.is_some()
        && let Some(tier) = &mut tiered_kv
    {
        tier.attach_index_tail(sess, &k_idx_caches, qsa_index.block_bytes(), stream)?;
    }

    Ok(KvAndGdnCaches {
        df_ring,
        qsa_ring_slot_bytes,
        total_virtual_blocks,
        kv_arena,
        tiered_kv,
        mtp_tier_config,
        gdn_pool,
        k_idx_caches,
        qsa_raw_k_rings,
    })
}

impl Qwen4MoeRank {
    pub(super) fn flush_pending_gdn_replays(
        &mut self,
        sess: &Session,
        log_slots: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let pending = self.shared.gdn_pool.take_pending_replays_shared(log_slots);
        if pending.is_empty() {
            return Ok(());
        }
        let n = pending.len();
        let (d_rlen, d_rmap) = if let Some(ref mut df) = self.dflash2 {
            let slot_elems = df.meta_slot_elems;
            for (i, &(phys, rlen, rmap)) in pending.iter().enumerate() {
                self.h_pad_gdn_state_slots[i] = phys;
                df.h_ver_meta_slab[9 * slot_elems + i] = rlen;
                df.h_ver_meta_slab[10 * slot_elems + i] = rmap;
            }
            self.d_gdn_state_slots
                .copy_from_host_slice(&self.h_pad_gdn_state_slots[..n], stream)?;
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf_offset(&df.d_ver_meta_slab, 9 * slot_elems * 4),
                &df.h_ver_meta_slab[9 * slot_elems..11 * slot_elems],
                stream,
            )?;
            (df.ver_slot_ptr(9), df.ver_slot_ptr(10))
        } else if let Some(ref mtp) = self.mtp {
            let mut h_rlen = Vec::with_capacity(n);
            let mut h_rmap = Vec::with_capacity(n);
            for (i, &(phys, rlen, rmap)) in pending.iter().enumerate() {
                self.h_pad_gdn_state_slots[i] = phys;
                h_rlen.push(rlen);
                h_rmap.push(rmap);
            }
            self.d_gdn_state_slots
                .copy_from_host_slice(&self.h_pad_gdn_state_slots[..n], stream)?;
            mtp.d_gdn_replay_lens
                .copy_from_host_slice(&h_rlen, stream)?;
            mtp.d_gdn_rmap.copy_from_host_slice(&h_rmap, stream)?;
            (
                DevicePtr::from_buf(&mtp.d_gdn_replay_lens),
                DevicePtr::from_buf(&mtp.d_gdn_rmap),
            )
        } else {
            return Ok(());
        };
        let gdn_rms_eps = if self.shared.gdn_sigmoid_output_gate {
            -self.shared.rms_eps
        } else {
            self.shared.rms_eps
        };
        self.shared.gdn_pool.launch_replay_flush(
            sess,
            DevicePtr::from_buf(&self.d_gdn_state_slots),
            d_rlen,
            d_rmap,
            n as i32,
            gdn_rms_eps,
            stream,
        )
    }

    pub(super) fn zero_recurrent_slots(
        &mut self,
        slots: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        self.shared.zero_recurrent_slots_shared(slots, true, stream)
    }
}
