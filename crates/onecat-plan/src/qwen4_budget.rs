// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Exact pre-load Qwen4-MoE / Flash-Next VRAM budget mirror of
// `onecat_models::qwen4_moe::buffers::compute_qwen4_kv_budget` (pure Rust, zero FFI).

use onecat_ops::DeviceInfo;

use crate::accel::{OnecwPackProbe, SpecAccelPolicy};
use crate::capacity::VramBudget;
use crate::compute_dynamic_prefix_gdn_slots_plan;
use crate::config::EngineConfig;
use crate::lane::PrefillLanePlan;
use crate::lane_policy::LanePolicy;
use crate::model_config::{ModelConfig, QuantScheme};
use crate::qsa_index::{QSA_INDEX_DIM, QsaIndexMode};

use super::vram_budget::{
    CachePolicy, CandidateEval, GIB, MIB, TIGHT_POST_BASE_BYTES, bytes_per_linear_param,
    estimate_dcp_scratch_bytes, gdn_slot_bytes_per_rank, target_min_kv_bytes,
};

/// Exact pre-load mirror of `onecat_models::qwen4_moe::buffers::compute_qwen4_kv_budget` +
/// `PrefillLanePlan::resolve_for_plan`, using exact `rank0.1cw` `arena_bytes` when available.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_qwen4_single(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    first_gpu: &DeviceInfo,
    lane_policy: LanePolicy,
    spec_budget: (SpecAccelPolicy, usize),
    cache_policy: CachePolicy,
    dcp_size: usize,
    prefill_chunk: usize,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    pack_probe: Option<OnecwPackProbe>,
) -> CandidateEval {
    let has_dflash2 = spec_budget.0 == SpecAccelPolicy::DFlash2Parallel && spec_budget.1 > 0;
    let has_vision = pack_probe.map_or(
        model_cfg.architecture.contains("ConditionalGeneration")
            && crate::vision_switch::vision_switched_on(),
        |p| p.has_vision_weights,
    );
    let df_head_dim = if has_dflash2 {
        Some(pack_probe.and_then(|p| p.df_kv_geom).map_or(128, |g| g.2))
    } else {
        None
    };
    let native_ctx = if model_cfg.max_position_embeddings > 0 {
        model_cfg.max_position_embeddings
    } else {
        32_768
    };
    let ctx_aux_reserve = |ctx_tokens: usize| -> u64 {
        let extra_aux =
            crate::post_kv_aux_headroom_bytes(ctx_tokens, df_head_dim, has_vision) as u64;
        // Target 1D RoPE table (`[ctx, rotary_dim]` FP32, rotary_dim = head_dim / 4 = 64).
        let rotary_dim = (model_cfg.head_dim / 4).max(64) as u64;
        let target_rope = (ctx_tokens.max(4096) as u64)
            .saturating_mul(rotary_dim)
            .saturating_mul(4);
        extra_aux.saturating_add(target_rope)
    };
    let eval_with_ctx = |ctx| {
        let base = estimate_qwen4_base(
            config,
            model_cfg,
            first_gpu,
            lane_policy,
            spec_budget,
            dcp_size,
            prefill_chunk,
            total_vram_bytes,
            free_vram_bytes.saturating_sub(ctx_aux_reserve(ctx)),
            pack_probe,
            true, // Preserve the native no-pack weight estimate.
            true,
        )
        .reserve_lane();
        finish_native_qwen4(
            config,
            model_cfg,
            spec_budget.1,
            cache_policy,
            dcp_size,
            prefill_chunk,
            pack_probe,
            base,
        )
    };
    let max_rope_ctx = native_ctx.max(1_048_576);
    let pass1 = eval_with_ctx(4096);
    let c_hi = pass1
        .vram
        .kv_capacity_tokens
        .min(max_rope_ctx)
        .max(config.block_size);
    if c_hi <= 4096 {
        return pass1;
    }
    // Monotonic fixed-point pass: charge exact RoPE + DFlash2 RoPE headroom for `c_hi` so
    // INT8/TQ4 auto-context converges to a physically feasible KV budget without 0-block OOM
    // while keeping `cap` vs `cap + 1` strictly monotonic.
    let pass_hi = eval_with_ctx(c_hi);
    let c_lo = pass_hi.vram.kv_capacity_tokens;
    let rope_ctx = if config.max_context > 0 {
        if config.max_context <= c_lo {
            config.max_context
        } else {
            return pass_hi;
        }
    } else if native_ctx >= c_hi {
        return pass_hi;
    } else {
        native_ctx
    }
    .max(config.block_size);
    if rope_ctx <= 4096 {
        return pass1;
    }
    eval_with_ctx(rope_ctx)
}

#[derive(Clone)]
pub(crate) struct Qwen4Base {
    pub(crate) usable_vram_bytes: u64,
    pub(crate) estimated_weights_bytes: u64,
    pub(crate) activation_bytes: u64,
    pub(crate) gdn_bytes: u64,
    pub(crate) free_bytes: u64,
    pub(crate) lane: PrefillLanePlan,
    pub(crate) max_batch: usize,
    pub(crate) spec_max_batch: usize,
    pub(crate) phys_gdn_slots: usize,
    total_vram_bytes: u64,
    max_step_tokens: usize,
    num_kv_layers: usize,
    gdn_slot_bytes: u64,
    mtp_kv_layers: usize,
    has_qsa_indexer: bool,
    has_dflash2: bool,
}

impl Qwen4Base {
    /// Charge the selected Lane before fitting capacity. Until then, the base
    /// retains the single-stream budget even if the topology permits Lane.
    pub(crate) fn reserve_lane(mut self) -> Self {
        if self.lane.enabled {
            let slots = self.lane.max_concurrent_jobs;
            let gdn_bytes = (slots as u64).saturating_mul(self.gdn_slot_bytes);
            let reserve = self.lane.estimated_vram_reserve_bytes as u64;
            self.phys_gdn_slots += slots;
            self.gdn_bytes = self.gdn_bytes.saturating_add(gdn_bytes);
            self.activation_bytes = self.activation_bytes.saturating_add(reserve);
            self.free_bytes = self
                .free_bytes
                .saturating_sub(reserve.saturating_add(gdn_bytes));
        }
        self
    }
}

/// Shared native weights, workspace and GDN, plus eligibility (not cost) for Lane.
#[allow(clippy::too_many_arguments)]
pub(crate) fn estimate_qwen4_base(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    first_gpu: &DeviceInfo,
    lane_policy: LanePolicy,
    spec_budget: (SpecAccelPolicy, usize),
    dcp_size: usize,
    prefill_chunk: usize,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    pack_probe: Option<OnecwPackProbe>,
    estimate_vision: bool,
    reserve_post_kv: bool,
) -> Qwen4Base {
    let (spec_policy, mtp_steps) = spec_budget;
    let requested_bytes = ((total_vram_bytes as f64) * f64::from(config.gpu_memory_util)) as u64;
    let tp = config.tp_size.max(1);
    let num_gdn_layers = model_cfg.num_gdn_layers();
    let num_kv_layers = model_cfg.num_kv_layers().div_ceil(config.pp_size.max(1));
    let has_qsa_indexer = model_cfg.has_qsa_indexer(pack_probe);
    // Native estimates deduct the context-dependent buffers at the call site.
    // Host KV budgets its own RoPE separately and caps automatic concurrency here.
    let tight = total_vram_bytes > 0 && total_vram_bytes < 24 * GIB;
    let physical_cap = if tight || reserve_post_kv {
        let gdn_qkv = model_cfg.gdn_qkv_dim() / tp;
        let gdn_v = model_cfg.gdn_v_dim() / tp;
        let h = model_cfg.hidden_size;
        let q_dim = (model_cfg.num_attention_heads / tp).max(1) * model_cfg.head_dim;
        let kv_dim = (model_cfg.num_key_value_heads / tp).max(1) * model_cfg.head_dim;
        let idx_dim = if has_qsa_indexer { 256 } else { 0 };
        let attn_m8 = (num_gdn_layers as u64) * (((gdn_qkv + 2 * gdn_v) * h + 128 * 1024) as u64)
            + (num_kv_layers as u64)
                * (((3 * q_dim + 2 * kv_dim + idx_dim) * h + 128 * 1024) as u64);
        let sw_pack =
            ((num_kv_layers + num_gdn_layers) as u64) * ((4 / tp).clamp(1, 4) as u64) * MIB;
        // CUDA/cuBLAS/Comm init, buffers and the margin in post_kv_physical_headroom_bytes.
        let fixed_reserve = (350 + 280 + if tight { 768 } else { 384 }) * MIB;
        free_vram_bytes.saturating_sub(
            attn_m8
                .saturating_add(sw_pack)
                .saturating_add(fixed_reserve),
        )
    } else {
        free_vram_bytes
    };
    let usable_vram_bytes = requested_bytes.min(physical_cap);

    let has_dflash2 = spec_policy == SpecAccelPolicy::DFlash2Parallel && mtp_steps > 0;
    let use_hc = pack_probe.map_or(
        model_cfg.num_experts >= 512 || model_cfg.has_qsa_layers(),
        |p| p.use_hc,
    );
    let mtp_kv_layers = if mtp_steps == 0 || has_dflash2 {
        0
    } else if let Some(p) = pack_probe
        && p.mtp_kv_layers > 0
    {
        p.mtp_kv_layers
    } else {
        model_cfg.mtp_num_hidden_layers.max(1)
    };

    let estimated_weights_bytes = match pack_probe.filter(|p| p.arena_bytes > 0) {
        Some(p) => p.arena_bytes,
        None => estimate_qwen4_weights_bytes(
            config,
            model_cfg,
            has_dflash2,
            mtp_kv_layers,
            use_hc,
            estimate_vision,
        ),
    };

    let max_batch = config.max_concurrency.max(1);
    let spec_batch_cap = if total_vram_bytes >= 24 * GIB { 64 } else { 32 };
    let spec_max_batch = if mtp_steps > 0 {
        max_batch.clamp(1, spec_batch_cap)
    } else {
        0
    };
    let spec_rbuf_nmax = spec_max_batch.max(1);
    let max_step_tokens = prefill_chunk
        .max(max_batch)
        .max(spec_max_batch * (mtp_steps + 1))
        .max(256);

    let gdn_k_local = model_cfg.linear_num_key_heads / tp;
    let gdn_v_local = model_cfg.linear_num_value_heads / tp;
    let gdn_qkv_local = 2 * gdn_k_local * model_cfg.linear_key_head_dim
        + gdn_v_local * model_cfg.linear_value_head_dim;
    let gdn_slot_bytes = gdn_slot_bytes_per_rank(model_cfg, tp);

    let replay_eligible = mtp_steps > 0
        && num_gdn_layers > 0
        && model_cfg.linear_key_head_dim == 128
        && model_cfg.linear_value_head_dim == 128
        && model_cfg.linear_conv_kernel_dim == 4
        && mtp_steps < 8
        && spec_rbuf_nmax * gdn_v_local <= 4096;
    let replay_bytes: u64 = if replay_eligible {
        let rbuf_layer =
            2 * spec_rbuf_nmax * 8 * (gdn_k_local * 128 + gdn_v_local * 128 + gdn_v_local * 2) * 4;
        let chist_layer = 2 * spec_rbuf_nmax * 8 * gdn_qkv_local * 2;
        (num_gdn_layers as u64).saturating_mul((rbuf_layer + chist_layer) as u64)
    } else {
        0
    };
    let phys_gdn_no_lane = if replay_eligible || mtp_steps == 0 {
        max_batch + 4
    } else {
        max_batch + 4 + spec_max_batch * (mtp_steps + 1)
    };
    let base_gdn_no_lane =
        ((phys_gdn_no_lane + 1) as u64).saturating_mul(gdn_slot_bytes) + replay_bytes;

    let runtime_and_scratch_bytes = estimate_qwen4_scratch_bytes(
        config,
        model_cfg,
        dcp_size,
        lane_policy.nvlink_full_mesh,
        total_vram_bytes,
        max_step_tokens,
        max_batch,
        mtp_steps,
        spec_rbuf_nmax,
        use_hc,
        has_dflash2,
        num_kv_layers,
        num_gdn_layers,
        pack_probe,
    );

    let free_before_lane = usable_vram_bytes
        .saturating_sub(estimated_weights_bytes.saturating_add(base_gdn_no_lane))
        .saturating_sub(runtime_and_scratch_bytes);
    let prefill_lane = lane_policy.resolve(
        config,
        first_gpu,
        model_cfg,
        prefill_chunk,
        free_before_lane,
    );
    Qwen4Base {
        total_vram_bytes,
        usable_vram_bytes,
        estimated_weights_bytes,
        activation_bytes: runtime_and_scratch_bytes,
        gdn_bytes: base_gdn_no_lane,
        free_bytes: free_before_lane,
        lane: prefill_lane,
        max_batch,
        spec_max_batch,
        max_step_tokens,
        phys_gdn_slots: phys_gdn_no_lane,
        num_kv_layers,
        gdn_slot_bytes,
        mtp_kv_layers,
        has_qsa_indexer,
        has_dflash2,
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_native_qwen4(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    mtp_steps: usize,
    (prefix_ratio, qsa_index): CachePolicy,
    dcp_size: usize,
    prefill_chunk: usize,
    pack_probe: Option<OnecwPackProbe>,
    base: Qwen4Base,
) -> CandidateEval {
    let Qwen4Base {
        total_vram_bytes,
        usable_vram_bytes,
        estimated_weights_bytes,
        activation_bytes,
        gdn_bytes: base_gdn_bytes,
        free_bytes: free_after_base,
        lane: prefill_lane,
        max_batch,
        spec_max_batch,
        max_step_tokens,
        phys_gdn_slots,
        num_kv_layers,
        gdn_slot_bytes,
        mtp_kv_layers,
        has_qsa_indexer,
        has_dflash2,
    } = base;
    let num_gdn_layers = model_cfg.num_gdn_layers();
    let spec_rbuf_nmax = spec_max_batch.max(1);
    let (mut kv_block_bytes, df_kv_bytes) = compute_qwen4_kv_block_bytes(
        config,
        model_cfg,
        dcp_size,
        num_kv_layers,
        has_qsa_indexer.then_some(qsa_index),
        has_dflash2,
        pack_probe.and_then(|p| p.df_kv_geom),
        mtp_kv_layers,
    );
    let min_kv_bytes = target_min_kv_bytes(config, model_cfg, kv_block_bytes, free_after_base);
    let (prefix_gdn_slots, prefix_gdn_budget_bytes) = compute_dynamic_prefix_gdn_slots_plan(
        config.enable_prefix_cache,
        num_gdn_layers,
        gdn_slot_bytes,
        free_after_base,
        max_batch,
        min_kv_bytes,
        prefix_ratio,
    );
    // On tight post-base VRAM (< 6 GiB, e.g. Flash-Next 32GB or 35B 16GB), charge the exact
    // dynamic prefix budget so `plan` matches post-load `buffers.rs` within ~1%. On spacious
    // hosts (>= 6 GiB, e.g. 35B 32GB), keep the 16-slot baseline charge in `gdn_state_bytes`.
    let charged_prefix_bytes = if free_after_base < TIGHT_POST_BASE_BYTES {
        prefix_gdn_budget_bytes
    } else {
        (prefix_gdn_slots.min(16) as u64).saturating_mul(gdn_slot_bytes)
    };
    let gdn_state_bytes = base_gdn_bytes.saturating_add(charged_prefix_bytes);
    let mut activation_workspace_bytes = activation_bytes;
    let mut avail_kv_bytes = free_after_base.saturating_sub(charged_prefix_bytes);
    let mut exact_avail_kv = free_after_base.saturating_sub(prefix_gdn_budget_bytes);
    let mut num_kv_blocks = avail_kv_bytes.checked_div(kv_block_bytes).unwrap_or(0) as usize;
    let mut exact_blocks = exact_avail_kv.checked_div(kv_block_bytes).unwrap_or(0) as usize;

    // Mirror `qwen4_moe::buffers::alloc_kv_and_gdn_caches` DFlash2 2048 sliding KV ring decoupling
    // when Mini-PD is inactive, PP==1, QSA+GDN are present, and `meta[10]` carries a positive window.
    if has_dflash2
        && df_kv_bytes > 0
        && !prefill_lane.enabled
        && config.pp_size == 1
        && has_qsa_indexer
        && num_gdn_layers > 0
        && config.block_size > 0
        && mtp_steps < config.block_size
        && let Some(df_win) = pack_probe.and_then(|p| p.df_sliding_window)
        && df_win > 0
    {
        let pages =
            (df_win as usize + mtp_steps + config.block_size - 1).div_ceil(config.block_size);
        let slots = spec_rbuf_nmax + phys_gdn_slots + 1 + prefix_gdn_slots;
        if let Some(ring_blocks) = pages
            .checked_mul(slots)
            .and_then(|b| b.checked_add(1))
            .filter(|&b| b < exact_blocks)
        {
            let ctx_for_tbl = if config.max_context > 0 {
                config.max_context
            } else if model_cfg.max_position_embeddings > 0 {
                model_cfg.max_position_embeddings
            } else {
                32_768
            };
            let table_bytes = (spec_rbuf_nmax
                .saturating_mul(ctx_for_tbl.div_ceil(config.block_size) + 1)
                .saturating_mul(4)) as u64;
            let ring_reserved = (ring_blocks as u64)
                .saturating_mul(df_kv_bytes)
                .saturating_add(table_bytes)
                .saturating_add((max_step_tokens as u64) * 4)
                .saturating_add(65_536);
            kv_block_bytes = kv_block_bytes.saturating_sub(df_kv_bytes).max(1);
            activation_workspace_bytes = activation_workspace_bytes.saturating_add(ring_reserved);
            avail_kv_bytes = avail_kv_bytes.saturating_sub(ring_reserved);
            exact_avail_kv = exact_avail_kv.saturating_sub(ring_reserved);
            let max_blocks_cap = (i32::MAX as usize / config.block_size).saturating_sub(1);
            num_kv_blocks = (avail_kv_bytes.checked_div(kv_block_bytes).unwrap_or(0) as usize)
                .min(max_blocks_cap);
            exact_blocks = (exact_avail_kv.checked_div(kv_block_bytes).unwrap_or(0) as usize)
                .min(max_blocks_cap);
        }
    }
    let kv_capacity_tokens = num_kv_blocks
        .saturating_sub(1)
        .saturating_mul(config.block_size);
    let effective_kv_tokens = exact_blocks
        .saturating_sub(1)
        .saturating_mul(config.block_size);

    let vram = VramBudget {
        total_vram_bytes,
        usable_vram_bytes,
        estimated_weights_bytes,
        activation_workspace_bytes,
        gdn_state_bytes,
        kv_cache_bytes: (num_kv_blocks as u64).saturating_mul(kv_block_bytes),
        kv_block_bytes,
        num_kv_blocks,
        kv_capacity_tokens,
    };
    CandidateEval {
        max_concurrency: config.max_concurrency,
        prefill_chunk,
        vram,
        prefill_lane,
        effective_kv_tokens,
        prefix_gdn_slots,
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_qwen4_kv_block_bytes(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    dcp_size: usize,
    local_full_layers: usize,
    qsa_index: Option<QsaIndexMode>,
    has_dflash2: bool,
    df_kv_geom: Option<(usize, usize, usize)>,
    mtp_kv_layers: usize,
) -> (u64, u64) {
    let qsa_layers = (local_full_layers as u64).max(1);
    let local_kv_heads = (model_cfg.num_key_value_heads / config.tp_size.max(1)).max(1) as u64;
    let head_dim = model_cfg.head_dim as u64;
    let block_size = config.block_size as u64;
    let kv_bpe_x2 = config.kv_codec.bytes_per_elem_x2() as u64;
    let data_per_kv = (block_size * local_kv_heads * head_dim * kv_bpe_x2) / 2;
    let scale_per_kv = if config.kv_codec.has_scales() {
        block_size * local_kv_heads * 4
    } else {
        0
    };
    let dcp_div = dcp_size.max(1) as u64;
    let main_bytes = (qsa_layers * 2 * (data_per_kv + scale_per_kv)) / dcp_div;
    let qsa_idx_bytes = qsa_index.map_or(0, |mode| {
        let block = mode.block_bytes(config.tp_size, config.block_size, QSA_INDEX_DIM);
        (qsa_layers + mtp_kv_layers as u64) * block as u64
    });
    let (spec_kv_bytes, df_kv_bytes) = if has_dflash2 {
        // Use the canonical architecture-level draft KV codec policy (`Tq4Nc -> Int8PerTokenHead`).
        let df_codec =
            crate::host_kv_budget::resolve_dflash2_draft_kv_codec(config.kv_codec, true, false);
        let (df_layers, df_kv_total, df_hd) =
            df_kv_geom.unwrap_or((5, model_cfg.num_key_value_heads, 128));
        let df_local_kv = (df_kv_total / config.tp_size.max(1)).max(1) as u64;
        let df_data =
            (block_size * df_local_kv * (df_hd as u64) * df_codec.bytes_per_elem_x2() as u64) / 2;
        let df_scale = if df_codec.has_scales() {
            block_size * df_local_kv * 4
        } else {
            0
        };
        let df_b = (df_layers as u64) * 2 * (df_data + df_scale);
        (df_b, df_b)
    } else if mtp_kv_layers > 0 {
        (
            ((mtp_kv_layers as u64) * 2 * (data_per_kv + scale_per_kv)) / dcp_div,
            0,
        )
    } else {
        (0, 0)
    };
    (
        (main_bytes + qsa_idx_bytes + spec_kv_bytes).max(1),
        df_kv_bytes,
    )
}

fn estimate_qwen4_weights_bytes(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    has_dflash2: bool,
    mtp_kv_layers: usize,
    use_hc: bool,
    estimate_vision: bool,
) -> u64 {
    let tp = config.tp_size.max(1) as f64;
    let pp = config.pp_size.max(1) as f64;
    let h = model_cfg.hidden_size as f64;
    let vocab_bytes = (model_cfg.vocab_size as f64) * h * 2.0;
    let lm_head_bytes = if model_cfg.tie_word_embeddings {
        0.0
    } else if config.tp_size > 1 && model_cfg.vocab_size.is_multiple_of(config.tp_size) {
        vocab_bytes / tp
    } else {
        vocab_bytes
    };
    let embed_and_lm = if config.pp_size > 1 {
        vocab_bytes.max(lm_head_bytes)
    } else {
        vocab_bytes + lm_head_bytes
    };

    let expert_bpe = bytes_per_linear_param(model_cfg);
    // On Qwen4/Flash-Next NVFP4/MXFP4 packs, only routed MoE experts are 4-bit; dense GDN,
    // QSA attention, shared expert, and HC mixers remain FP16.
    let dense_bpe = match model_cfg.quant_scheme {
        QuantScheme::Nvfp4 | QuantScheme::Mxfp4 => 2.0,
        _ => expert_bpe,
    };

    let n_gdn = model_cfg.num_gdn_layers() as f64;
    let n_full = model_cfg.num_full_attention_layers() as f64;
    let n_mtp = mtp_kv_layers as f64;
    let target_layers = model_cfg.num_hidden_layers as f64;
    let total_layers = target_layers + n_mtp;
    let gdn_params = h
        * ((model_cfg.gdn_qkv_dim()
            + model_cfg.gdn_v_dim()
            + 2 * model_cfg.linear_num_value_heads
            + model_cfg.gdn_v_dim()) as f64);
    let q_mult = if model_cfg.attn_output_gate { 2.0 } else { 1.0 };
    let full_q_dim = (model_cfg.num_attention_heads * model_cfg.head_dim) as f64;
    let full_kv_dim = (model_cfg.num_key_value_heads * model_cfg.head_dim) as f64;
    let full_params = h * (q_mult * full_q_dim + 2.0 * full_kv_dim + full_q_dim);
    let shared_params = 3.0 * h * (model_cfg.shared_expert_intermediate_size as f64);
    let routed_params =
        (model_cfg.num_experts as f64) * 3.0 * h * (model_cfg.moe_intermediate_size as f64);

    let dense_bytes = ((n_gdn * gdn_params + n_full * full_params + target_layers * shared_params)
        / (tp * pp))
        * dense_bpe;
    let routed_bytes = ((target_layers * routed_params) / (tp * pp)) * expert_bpe;
    let mtp_bytes = if n_mtp > 0.0 {
        let mtp_fc_params = 2.0 * h * h;
        ((mtp_fc_params + n_mtp * (full_params + shared_params + routed_params)) / tp) * 2.0
    } else {
        0.0
    };
    let hc_and_idx_bytes = if use_hc {
        let lowrank = if model_cfg.hidden_size >= 2560 {
            320.0
        } else {
            256.0
        };
        let hc_bytes = (2.0 * total_layers + 1.0) * 8.0 * h * lowrank * 2.0;
        let idx_bytes = (n_full + n_mtp) * h * 640.0 * 2.0;
        hc_bytes + idx_bytes
    } else {
        0.0
    };
    let vision_bytes = if estimate_vision
        && (model_cfg.num_experts >= 512 || model_cfg.has_qsa_layers())
        && model_cfg.architecture.contains("ConditionalGeneration")
    {
        856.0 * (MIB as f64)
    } else {
        0.0
    };
    let dflash2_bytes = if has_dflash2 {
        let df_layers = 5.0 * (full_params + 3.0 * h * (model_cfg.intermediate_size as f64));
        (df_layers / tp) * 2.0 + 192.0 * (MIB as f64)
    } else {
        0.0
    };
    ((embed_and_lm
        + dense_bytes
        + routed_bytes
        + mtp_bytes
        + hc_and_idx_bytes
        + vision_bytes
        + dflash2_bytes)
        * 1.03)
        .ceil() as u64
}

#[allow(clippy::too_many_arguments)]
fn estimate_qwen4_scratch_bytes(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    dcp_size: usize,
    nvlink_full_mesh: bool,
    total_vram_bytes: u64,
    max_step_tokens: usize,
    max_batch: usize,
    spec_steps: usize,
    spec_rbuf_nmax: usize,
    use_hc: bool,
    has_dflash2: bool,
    num_kv_layers: usize,
    num_gdn_layers: usize,
    pack_probe: Option<OnecwPackProbe>,
) -> u64 {
    let tp = config.tp_size.max(1);
    let h = model_cfg.hidden_size;
    let top_k = model_cfg.num_experts_per_tok.max(1);
    let moe_inter_local = (model_cfg.moe_intermediate_size / tp).max(1);
    let runtime_ws = ((max_step_tokens * top_k * h * 2) + 32 * (MIB as usize))
        .clamp(160 * (MIB as usize), 320 * (MIB as usize));
    let prepack_ws = estimate_moe_prepack_ws(model_cfg, moe_inter_local, pack_probe);
    let workspace_bytes = runtime_ws.max(prepack_ws) as u64;

    let local_q = (model_cfg.num_attention_heads / tp).max(1);
    let local_kv = (model_cfg.num_key_value_heads / tp).max(1);
    let q_dim_local = local_q * model_cfg.head_dim;
    let kv_dim_local = local_kv * model_cfg.head_dim;
    let gdn_qkv_local = model_cfg.gdn_qkv_dim() / tp;
    let gdn_v_local = model_cfg.gdn_v_dim() / tp;
    let qkv_cols = gdn_qkv_local.max(q_dim_local);
    let z_cols = gdn_v_local.max(q_dim_local);
    let hc_act_mult = if use_hc { 16usize } else { 0usize };
    let act_bytes = (max_step_tokens as u64)
        * ((h * (5 + hc_act_mult) + qkv_cols + 2 * z_cols + 2 * kv_dim_local + 6144) as u64)
        * 2;
    let max_logit_rows = max_batch.max(spec_rbuf_nmax * (spec_steps + 1)).max(1);
    let logits_bytes = (max_logit_rows as u64) * (model_cfg.vocab_size as u64) * 4;
    let hot_lm_bytes = if spec_steps > 0 {
        let local_v = (model_cfg.vocab_size / tp) as u64;
        if h == 2560 {
            (local_v * (h as u64) * 3) / 2
        } else {
            local_v * (h as u64) * 2
        }
    } else {
        0
    };
    let dcp_scratch_bytes =
        estimate_dcp_scratch_bytes(tp, dcp_size, max_step_tokens, local_q, model_cfg.head_dim);
    let total_layers = (num_kv_layers + num_gdn_layers) as u64;
    let moe_router_pack_bytes = total_layers * MIB;
    let use_hc_1hop = tp == 4 && nvlink_full_mesh;
    let skip_optional_hc_m8 = !use_hc_1hop && total_vram_bytes > 0 && total_vram_bytes < 24 * GIB;
    let hc_m8_pack_bytes = if use_hc {
        if use_hc_1hop {
            ((2 * total_layers + 3) * (((h * h) as u64) / 2 + 32 * 1024)).min(512 * MIB)
        } else if skip_optional_hc_m8 {
            0
        } else {
            let lowrank = if h >= 2560 { 320u64 } else { 256u64 };
            ((2 * total_layers + 1) * 8 * (h as u64) * lowrank).clamp(512 * MIB, 768 * MIB)
        }
    } else {
        0
    };
    let df_aux_pack_bytes = if has_dflash2 { 384 * MIB } else { 0 };
    let spec_multitier_graph_headroom = if spec_steps > 1 { 48 * MIB } else { 0 };
    let runtime_graph_headroom = if has_dflash2 {
        if max_batch <= 4 { 288 * MIB } else { 384 * MIB }
    } else {
        256 * MIB
    } + spec_multitier_graph_headroom;

    workspace_bytes
        + act_bytes
        + logits_bytes
        + hot_lm_bytes
        + dcp_scratch_bytes
        + moe_router_pack_bytes
        + hc_m8_pack_bytes
        + df_aux_pack_bytes
        + runtime_graph_headroom
}

fn estimate_moe_prepack_ws(
    model_cfg: &ModelConfig,
    moe_inter_local: usize,
    pack_probe: Option<OnecwPackProbe>,
) -> usize {
    let (has_nvfp4, has_fp8) = match pack_probe {
        Some(p) => (p.has_raw_nvfp4_moe, p.has_fp8_block_moe),
        None => (
            model_cfg.quant_scheme == QuantScheme::Nvfp4,
            model_cfg.quant_scheme == QuantScheme::Fp8Block,
        ),
    };
    let e = model_cfg.num_experts;
    let h = model_cfg.hidden_size;
    if e == 0 || h == 0 || moe_inter_local == 0 {
        return 0;
    }
    let mut need = 0usize;
    if has_nvfp4 && h.is_multiple_of(32) && moe_inter_local.is_multiple_of(32) {
        let w13 = (e * 2 * moe_inter_local * (h / 2))
            .next_multiple_of(256)
            .saturating_add(e * 2 * moe_inter_local * (h / 16));
        let w2 = (e * h * (moe_inter_local / 2))
            .next_multiple_of(256)
            .saturating_add(e * h * (moe_inter_local / 16));
        need = need.max(w13.max(w2));
    }
    if has_fp8 && h.is_multiple_of(128) && moe_inter_local.is_multiple_of(32) {
        let w13 = e * 2 * moe_inter_local * h;
        let w2 = e * h * moe_inter_local;
        need = need.max(w13.max(w2));
    }
    need
}

#[cfg(test)]
#[path = "qwen4_budget_tests.rs"]
mod tests;
