// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat-loc-exempt: Cohesive per-family pre-load VRAM and KV block budget (one branch per cache layout)
// 1Cat-vLLM 2.3.0 — Exact pre-load VRAM budgeting, VRAM-aware default concurrency, and
// tight-capacity startup diagnostics (pure Rust, zero FFI, zero unsafe).

use anyhow::Result;
use onecat_ops::DeviceInfo;
use tracing::info;

use crate::accel::{OnecwPackProbe, SpecAccelPolicy, probe_onecw_pack};
use crate::capacity::{VramBudget, extra_mtp_kv_layers};
use crate::config::{EngineConfig, KvCodecKind};
use crate::lane::PrefillLanePlan;
use crate::lane_policy::LanePolicy;
use crate::mistral5_config::evaluate_mistral5_single;
use crate::model_config::{ModelConfig, ModelFamily, QuantScheme};
use crate::qsa_index::QsaIndexMode;
use crate::qwen4_budget::evaluate_qwen4_single;

pub const DEFAULT_AUTO_MAX_CONCURRENCY: usize = 64;
const AUTO_CONCURRENCY_TIERS: [usize; 7] = [64, 32, 16, 8, 4, 2, 1];
pub(crate) const GIB: u64 = 1024 * 1024 * 1024;
pub(crate) const MIB: u64 = 1024 * 1024;
pub(crate) const TIGHT_POST_BASE_BYTES: u64 = 6 * GIB;
const MIN_128K_CTX: usize = 131_072;

/// Prefix-state VRAM ratio and storage of the QSA index.
pub(crate) type CachePolicy = (f32, QsaIndexMode);

pub(crate) struct BudgetResolution {
    pub(crate) max_concurrency: usize,
    pub(crate) prefill_chunk: usize,
    pub(crate) vram: VramBudget,
    pub(crate) prefill_lane: PrefillLanePlan,
    pub(crate) prefix_gdn_slots_est: usize,
    pub(crate) auto_concurrency: bool,
}

#[derive(Clone)]
pub(crate) struct CandidateEval {
    pub(crate) max_concurrency: usize,
    pub(crate) prefill_chunk: usize,
    pub(crate) vram: VramBudget,
    pub(crate) prefill_lane: PrefillLanePlan,
    pub(crate) effective_kv_tokens: usize,
    pub(crate) prefix_gdn_slots: usize,
}

use crate::prefix_budget::compute_dynamic_prefix_gdn_slots_plan;

/// Resolves exact per-rank VRAM budget, Prefill Lane plan, `prefill_chunk`, and (when
/// `config.max_concurrency == 0`) a VRAM-aware default `max_concurrency`.
///
/// Explicit `config.max_concurrency > 0` is always honored verbatim; KV precision (`kv_codec`),
/// TP size, model context ceiling, and speculative draft mechanism are never silently altered.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_budget_and_concurrency(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    first_gpu: &DeviceInfo,
    lane_policy: LanePolicy,
    spec_budget: (SpecAccelPolicy, usize),
    cache_policy: CachePolicy,
    dcp_size: usize,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
) -> Result<BudgetResolution> {
    let pack_dir = if !config.pack_dir.as_os_str().is_empty() {
        config.pack_dir.as_path()
    } else {
        model_cfg.sources.pack_dir.as_path()
    };
    let pack_probe = probe_onecw_pack(pack_dir);

    if config.max_concurrency > 0 {
        let eval = evaluate_for_concurrency(
            config,
            model_cfg,
            first_gpu,
            lane_policy,
            spec_budget,
            cache_policy,
            dcp_size,
            total_vram_bytes,
            free_vram_bytes,
            pack_probe,
            config.max_concurrency,
        );
        return Ok(BudgetResolution {
            max_concurrency: eval.max_concurrency,
            prefill_chunk: eval.prefill_chunk,
            vram: eval.vram,
            prefill_lane: eval.prefill_lane,
            prefix_gdn_slots_est: eval.prefix_gdn_slots,
            auto_concurrency: false,
        });
    }

    // Auto concurrency (`config.max_concurrency == 0`): probe reference `C=4` first to establish
    // the achievable context, GDN prefix snapshot, and Mini-PD tier on this host + kv_codec.
    let ref4 = evaluate_for_concurrency(
        config,
        model_cfg,
        first_gpu,
        lane_policy,
        spec_budget,
        cache_policy,
        dcp_size,
        total_vram_bytes,
        free_vram_bytes,
        pack_probe,
        4,
    );
    let native_ctx = if config.max_context > 0 {
        config.max_context
    } else if model_cfg.max_position_embeddings > 0 {
        model_cfg.max_position_embeddings
    } else {
        32_768
    };
    let target_ctx = if config.max_context > 0 {
        config.max_context
    } else if ref4.effective_kv_tokens >= native_ctx {
        native_ctx
    } else if ref4.effective_kv_tokens >= MIN_128K_CTX {
        MIN_128K_CTX
    } else {
        (ref4.effective_kv_tokens * 3) / 4
    };
    let is_hybrid_prefix = model_cfg.num_gdn_layers() > 0 && config.enable_prefix_cache;

    let mut chosen: Option<CandidateEval> = None;
    let mut best_fallback = ref4.clone();
    for &cand in &AUTO_CONCURRENCY_TIERS {
        let eval = if cand == 4 {
            ref4.clone()
        } else {
            evaluate_for_concurrency(
                config,
                model_cfg,
                first_gpu,
                lane_policy,
                spec_budget,
                cache_policy,
                dcp_size,
                total_vram_bytes,
                free_vram_bytes,
                pack_probe,
                cand,
            )
        };
        if eval.vram.num_kv_blocks >= 16
            && (best_fallback.vram.num_kv_blocks < 16
                || eval.effective_kv_tokens > best_fallback.effective_kv_tokens
                || (eval.effective_kv_tokens == best_fallback.effective_kv_tokens
                    && eval.prefix_gdn_slots > best_fallback.prefix_gdn_slots))
        {
            best_fallback = eval.clone();
        }
        let ctx_ok = eval.vram.num_kv_blocks >= 16 && eval.effective_kv_tokens >= target_ctx;
        let prefix_ok = if !is_hybrid_prefix || ref4.prefix_gdn_slots == 0 {
            true
        } else {
            let min_prefix = if ref4.prefix_gdn_slots >= 4 {
                cand.clamp(4, 16)
            } else {
                ref4.prefix_gdn_slots
            };
            eval.prefix_gdn_slots >= min_prefix
        };
        let lane_ok = if cand > 16 && ref4.prefill_lane.enabled {
            let need_chunk_parity = model_cfg.num_experts >= 512;
            eval.prefill_lane.enabled
                && (!need_chunk_parity
                    || eval.prefill_lane.chunk_full >= ref4.prefill_lane.chunk_full)
        } else {
            true
        };
        let chunk_ok = cand <= 16 || eval.prefill_chunk >= ref4.prefill_chunk;
        if ctx_ok && prefix_ok && lane_ok && chunk_ok {
            chosen = Some(eval);
            break;
        }
    }
    let picked = chosen.unwrap_or(best_fallback);
    if picked.max_concurrency < DEFAULT_AUTO_MAX_CONCURRENCY {
        info!(
            resolved_max_concurrency = picked.max_concurrency,
            default_ceiling = DEFAULT_AUTO_MAX_CONCURRENCY,
            est_kv_tokens = picked.effective_kv_tokens,
            est_prefix_gdn_slots = picked.prefix_gdn_slots,
            kv_codec = config.kv_codec.as_str(),
            "auto-sized max_concurrency for host VRAM to preserve context and prefix snapshots (pass explicit --max-concurrency N to override)"
        );
    }
    Ok(BudgetResolution {
        max_concurrency: picked.max_concurrency,
        prefill_chunk: picked.prefill_chunk,
        vram: picked.vram,
        prefill_lane: picked.prefill_lane,
        prefix_gdn_slots_est: picked.prefix_gdn_slots,
        auto_concurrency: true,
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_for_concurrency(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    first_gpu: &DeviceInfo,
    lane_policy: LanePolicy,
    spec_budget: (SpecAccelPolicy, usize),
    cache_policy: CachePolicy,
    dcp_size: usize,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    pack_probe: Option<OnecwPackProbe>,
    max_concurrency: usize,
) -> CandidateEval {
    let mut cfg = config.clone();
    cfg.max_concurrency = max_concurrency.max(1);
    let min_kv_blocks = if cfg.max_context > 0 {
        cfg.max_context.div_ceil(cfg.block_size).saturating_add(1)
    } else {
        512
    };
    let mut resolved_chunk = cfg.prefill_chunk.max(1);
    let mut cur = evaluate_single(
        &cfg,
        model_cfg,
        first_gpu,
        lane_policy,
        spec_budget,
        cache_policy,
        dcp_size,
        resolved_chunk,
        total_vram_bytes,
        free_vram_bytes,
        pack_probe,
    );
    while cur.vram.num_kv_blocks < min_kv_blocks && resolved_chunk > 512 {
        let next_chunk = (resolved_chunk / 2).max(512);
        let cand = evaluate_single(
            &cfg,
            model_cfg,
            first_gpu,
            lane_policy,
            spec_budget,
            cache_policy,
            dcp_size,
            next_chunk,
            total_vram_bytes,
            free_vram_bytes,
            pack_probe,
        );
        if cand.vram.num_kv_blocks > cur.vram.num_kv_blocks {
            resolved_chunk = next_chunk;
            cur = cand;
        } else {
            break;
        }
    }
    cur
}

#[allow(clippy::too_many_arguments)]
fn evaluate_single(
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
    if model_cfg.family == ModelFamily::Qwen4Moe {
        return evaluate_qwen4_single(
            config,
            model_cfg,
            first_gpu,
            lane_policy,
            spec_budget,
            cache_policy,
            dcp_size,
            prefill_chunk,
            total_vram_bytes,
            free_vram_bytes,
            pack_probe,
        );
    }
    if model_cfg.family == ModelFamily::Mistral5 {
        let hw = (first_gpu, lane_policy, total_vram_bytes, free_vram_bytes);
        let args = (spec_budget.0, spec_budget.1, dcp_size, prefill_chunk);
        return evaluate_mistral5_single(config, model_cfg, hw, args, pack_probe, cache_policy.0);
    }
    let (prefix_ratio, _) = cache_policy;
    let (vram, non_gdn_prefix_slots) = compute_generic_vram_budget(
        config,
        model_cfg,
        spec_budget,
        dcp_size,
        prefill_chunk,
        total_vram_bytes,
        free_vram_bytes,
        pack_probe,
        prefix_ratio,
    );
    let prefill_lane = lane_policy.resolve(
        config,
        first_gpu,
        model_cfg,
        prefill_chunk,
        vram.kv_cache_bytes,
    );
    // For Qwen35Dense hybrid models, `Qwen35DenseRank` deducts `prefill_lane` and dynamic prefix
    // GDN slots from `plan.vram.kv_cache_bytes` at load time. Mirror that deduction ONLY in the
    // internal feasibility metrics without double-subtracting from `VramBudget.kv_cache_bytes`.
    let (effective_kv_tokens, prefix_gdn_slots) = if model_cfg.num_gdn_layers() > 0 {
        let lane_res = if prefill_lane.enabled {
            prefill_lane.estimated_vram_reserve_bytes as u64
        } else {
            0
        };
        let gdn_slot = gdn_slot_bytes_per_rank(model_cfg, config.tp_size);
        let lane_extra_gdn = if prefill_lane.enabled {
            (prefill_lane.max_concurrent_jobs as u64).saturating_mul(gdn_slot)
        } else {
            0
        };
        let free_after_lane = vram
            .kv_cache_bytes
            .saturating_sub(lane_res.saturating_add(lane_extra_gdn));
        let min_kv = target_min_kv_bytes(config, model_cfg, vram.kv_block_bytes, free_after_lane);
        let (slots, prefix_bytes) = compute_dynamic_prefix_gdn_slots_plan(
            config.enable_prefix_cache,
            model_cfg.num_gdn_layers(),
            gdn_slot,
            free_after_lane,
            config.max_concurrency,
            min_kv,
            prefix_ratio,
        );
        let avail_kv = free_after_lane.saturating_sub(prefix_bytes);
        let blks = avail_kv.checked_div(vram.kv_block_bytes).unwrap_or(0) as usize;
        (
            blks.saturating_sub(1).saturating_mul(config.block_size),
            slots,
        )
    } else {
        (vram.kv_capacity_tokens, non_gdn_prefix_slots)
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

pub(crate) fn target_min_kv_bytes(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    kv_block_bytes: u64,
    free_after_base: u64,
) -> u64 {
    let blk = config.block_size.max(1);
    let native_ctx = if config.max_context > 0 {
        config.max_context
    } else if model_cfg.max_position_embeddings > 0 {
        model_cfg.max_position_embeddings
    } else {
        32_768
    };
    let min_native =
        (native_ctx.div_ceil(blk).saturating_add(1) as u64).saturating_mul(kv_block_bytes);
    if config.max_context > 0 || free_after_base >= min_native {
        return min_native;
    }
    let min_128k =
        (MIN_128K_CTX.div_ceil(blk).saturating_add(1) as u64).saturating_mul(kv_block_bytes);
    if free_after_base >= min_128k {
        min_128k
    } else {
        min_native
    }
}

pub(crate) fn gdn_slot_bytes_per_rank(model_cfg: &ModelConfig, tp_size: usize) -> u64 {
    let tp = tp_size.max(1) as u64;
    let local_qkv = (model_cfg.gdn_qkv_dim() as u64) / tp;
    let local_v_heads = (model_cfg.linear_num_value_heads as u64) / tp;
    let conv_per_slot = local_qkv * (model_cfg.linear_conv_kernel_dim.saturating_sub(1) as u64) * 2;
    let ssm_per_slot = local_v_heads
        * (model_cfg.linear_key_head_dim as u64)
        * (model_cfg.linear_value_head_dim as u64)
        * 4;
    (model_cfg.num_gdn_layers() as u64).saturating_mul(conv_per_slot + ssm_per_slot)
}

pub(crate) fn estimate_dcp_scratch_bytes(
    tp_size: usize,
    dcp_size: usize,
    max_tokens: usize,
    local_q: usize,
    head_dim: usize,
) -> u64 {
    if dcp_size <= 1 {
        return 0;
    }
    let mt = max_tokens as u64;
    let lq = local_q as u64;
    let q_slice = mt * lq * (head_dim as u64) * 2;
    let slot_bytes = (q_slice + mt * lq * 4).next_multiple_of(16);
    let send_bytes = if dcp_size == 2 {
        slot_bytes
    } else {
        (dcp_size as u64) * slot_bytes
    };
    (tp_size as u64) * (q_slice + send_bytes) + (dcp_size as u64) * slot_bytes + mt * 4
}

pub(crate) fn bytes_per_linear_param(model_cfg: &ModelConfig) -> f64 {
    let bits_or = |fallback: f64| {
        if model_cfg.quant_bits_per_weight > 0.0 {
            (model_cfg.quant_bits_per_weight as f64) / 8.0
        } else {
            fallback
        }
    };
    match model_cfg.quant_scheme {
        QuantScheme::Nvfp4 | QuantScheme::Mxfp4 => 0.5625_f64,
        QuantScheme::Awq | QuantScheme::Gptq | QuantScheme::W4A16 | QuantScheme::GgufNative => {
            bits_or(0.5625_f64)
        }
        QuantScheme::W8A16 => bits_or(1.03125_f64),
        QuantScheme::Fp8Block => 1.02_f64,
        QuantScheme::Fp16 => 2.0_f64,
    }
}

/// Preserved deterministic VRAM budget for non-Qwen4 model families (`Qwen35Dense`,
/// `DeepseekV41`, `Inkling2`, `Gemma4`, `Llama/Qwen2/Qwen3`).
#[allow(clippy::too_many_arguments)]
fn compute_generic_vram_budget(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    spec_budget: (SpecAccelPolicy, usize),
    dcp_size: usize,
    prefill_chunk: usize,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    pack_probe: Option<OnecwPackProbe>,
    prefix_ratio: f32,
) -> (VramBudget, usize) {
    let (_spec_policy, mtp_steps) = spec_budget;
    let requested_bytes = ((total_vram_bytes as f64) * f64::from(config.gpu_memory_util)) as u64;
    let usable_vram_bytes = requested_bytes.min(free_vram_bytes);
    let bpe = bytes_per_linear_param(model_cfg);

    let tp = config.tp_size as f64;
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
    let embed_and_lm_bytes = if config.pp_size > 1 {
        vocab_bytes.max(lm_head_bytes)
    } else {
        vocab_bytes + lm_head_bytes
    };

    let n_gdn = model_cfg.num_gdn_layers() as f64;
    let n_full = model_cfg.num_full_attention_layers() as f64;
    let gdn_params_per_layer = h
        * ((model_cfg.gdn_qkv_dim()
            + model_cfg.gdn_v_dim()
            + 2 * model_cfg.linear_num_value_heads
            + model_cfg.gdn_v_dim()) as f64);
    let q_mult = if model_cfg.attn_output_gate { 2.0 } else { 1.0 };
    let full_q_dim = (model_cfg.num_attention_heads * model_cfg.head_dim) as f64;
    let full_kv_dim = (model_cfg.num_key_value_heads * model_cfg.head_dim) as f64;
    let full_params_per_layer = h * (q_mult * full_q_dim + 2.0 * full_kv_dim + full_q_dim);
    let mlp_params_per_layer = if model_cfg.num_experts > 0 {
        (model_cfg.num_experts as f64) * 3.0 * h * (model_cfg.moe_intermediate_size as f64)
            + 3.0 * h * (model_cfg.shared_expert_intermediate_size as f64)
    } else {
        3.0 * h * (model_cfg.intermediate_size as f64)
    };
    let total_linear_params = n_gdn * gdn_params_per_layer
        + n_full * full_params_per_layer
        + (model_cfg.num_hidden_layers as f64) * mlp_params_per_layer;
    let sharded_linear_bytes = (total_linear_params / (tp * pp)) * bpe;

    let mtp_weight_bytes = if mtp_steps > 0 {
        if model_cfg.family == ModelFamily::DeepseekV41 {
            2.0 * (GIB as f64)
        } else if model_cfg.family == ModelFamily::Inkling2 {
            let n_mtp = model_cfg.mtp_num_hidden_layers.max(1) as f64;
            let dense_mlp =
                3.0 * h * (model_cfg.intermediate_size.max(model_cfg.hidden_size * 4) as f64);
            ((n_mtp * (full_params_per_layer + dense_mlp) / tp) * 2.0) + (0.6 * (GIB as f64))
        } else {
            let mtp_fc_params = 2.0 * h * h;
            ((mtp_fc_params + full_params_per_layer + mlp_params_per_layer) / tp) * 2.0
        }
    } else {
        0.0
    };
    let aux_vision_ple_bytes = if model_cfg.family == ModelFamily::Gemma4 {
        let ple_bytes = if model_cfg.num_experts == 0 && model_cfg.hidden_size <= 2560 {
            (model_cfg.vocab_size as f64) * (model_cfg.num_hidden_layers as f64) * 256.0 * 2.0
        } else {
            0.0
        };
        ple_bytes + (1.5 * (GIB as f64))
    } else if model_cfg.family == ModelFamily::Inkling2 && model_cfg.loop_extra_kv_layers > 0 {
        1.5 * (GIB as f64)
    } else {
        0.0
    };
    let formula_weights_bytes =
        ((embed_and_lm_bytes + sharded_linear_bytes + mtp_weight_bytes + aux_vision_ple_bytes)
            * 1.03)
            .ceil() as u64;
    let estimated_weights_bytes = match pack_probe.filter(|p| p.matches_pp_stage(config)) {
        Some(p) => {
            let base = p.arena_bytes.saturating_add(p.vision_sidecar_bytes);
            if p.needs_pp_external_mtp(config, mtp_steps) {
                base.saturating_add(mtp_weight_bytes.ceil() as u64)
            } else {
                base
            }
        }
        None => formula_weights_bytes,
    };

    let max_tokens = prefill_chunk.max(config.max_concurrency).max(256) as u64;
    let inter_local = (model_cfg.intermediate_size / config.tp_size).max(1024) as u64;
    let h_u64 = model_cfg.hidden_size as u64;
    let act_buffers = max_tokens * (8 * h_u64 + 4 * inter_local) * 2;
    let logits_bytes = (config.max_concurrency.max(16) as u64) * (model_cfg.vocab_size as u64) * 4;
    let largest_w_fp16 = (2 * inter_local).max(h_u64) * h_u64 * 2;
    let fused_gu_extra = max_tokens * (2 * inter_local) * 2;
    let prefill_fused_gu_ws = largest_w_fp16.saturating_add(fused_gu_extra).min(256 * MIB);
    let gdn_wy_ws = if model_cfg.num_gdn_layers() > 0 {
        let k_h = (model_cfg.linear_num_key_heads / config.tp_size).max(1) as u64;
        let v_h = (model_cfg.linear_num_value_heads / config.tp_size).max(1) as u64;
        max_tokens.saturating_mul(k_h * 512 + v_h * 1160)
    } else {
        0
    };
    let fp8_prepack_ws = largest_w_fp16 / 2;
    let dequant_workspace: u64 = (256 * MIB).max(
        prefill_fused_gu_ws
            .max(gdn_wy_ws)
            .max(fp8_prepack_ws)
            .saturating_add(4 * MIB),
    );
    let cuda_runtime_overhead: u64 =
        if model_cfg.family == ModelFamily::MuseGlimmer && mtp_steps > 0 && config.enable_cudagraph
        {
            384 * MIB
        } else if model_cfg.family == ModelFamily::MuseGlimmer {
            256 * MIB
        } else {
            512 * MIB
        };
    let local_q = (model_cfg.num_attention_heads / config.tp_size).max(1);
    let dcp_scratch_bytes = estimate_dcp_scratch_bytes(
        config.tp_size,
        dcp_size,
        max_tokens as usize,
        local_q,
        model_cfg.head_dim,
    );
    let native_ctx = if model_cfg.max_position_embeddings > 0 {
        model_cfg.max_position_embeddings
    } else {
        32_768
    };
    let family_aux_bytes = |ctx_tokens: usize| -> u64 {
        crate::glimmer_budget::family_aux_headroom_bytes(
            model_cfg, config, pack_probe, mtp_steps, max_tokens, ctx_tokens,
        )
    };
    let ctx_est0 = 4096usize;
    let base_act_bytes =
        act_buffers + logits_bytes + dequant_workspace + cuda_runtime_overhead + dcp_scratch_bytes;
    let activation_workspace_bytes = base_act_bytes.saturating_add(family_aux_bytes(ctx_est0));

    let gdn_replay = mtp_steps > 0
        && mtp_steps < 8
        && model_cfg.linear_key_head_dim == 128
        && model_cfg.linear_value_head_dim == 128
        && model_cfg.linear_conv_kernel_dim == 4;
    let mtp_gdn_slots = if mtp_steps > 0 && !gdn_replay {
        (config.max_concurrency.clamp(1, 16) * (mtp_steps + 2) + 4) as u64
    } else {
        0
    };
    let gdn_slots = ((config.max_concurrency + 4) as u64).max(mtp_gdn_slots) + 1;
    let local_qkv = (model_cfg.gdn_qkv_dim() / config.tp_size) as u64;
    let local_k_heads = (model_cfg.linear_num_key_heads / config.tp_size) as u64;
    let local_v_heads = (model_cfg.linear_num_value_heads / config.tp_size) as u64;
    let gdn_slot_bytes = gdn_slot_bytes_per_rank(model_cfg, config.tp_size);
    let gdn_prefix_slots = if config.enable_prefix_cache && gdn_slot_bytes > 0 {
        ((384 * MIB) / gdn_slot_bytes).min(16)
    } else {
        0
    };
    let gdn_replay_bytes = if gdn_replay && model_cfg.num_gdn_layers() > 0 {
        let spec_b = config.max_concurrency.clamp(1, 16) as u64;
        let per_layer =
            2 * spec_b * 8 * (local_k_heads * 512 + local_v_heads * 520 + local_qkv * 2);
        (model_cfg.num_gdn_layers() as u64) * per_layer
    } else {
        0
    };
    let gdn_state_bytes = (gdn_slots + gdn_prefix_slots) * gdn_slot_bytes + gdn_replay_bytes;

    let reserved = estimated_weights_bytes
        .saturating_add(activation_workspace_bytes)
        .saturating_add(gdn_state_bytes);
    let kv_cache_bytes = usable_vram_bytes.saturating_sub(reserved);

    let df_kv = pack_probe.and_then(|p| p.df_kv_geom);
    let mtp_kv_layers = extra_mtp_kv_layers(model_cfg, mtp_steps, config.tp_size, df_kv);
    let local_full_layers = model_cfg.num_kv_layers().div_ceil(config.pp_size.max(1));
    let full_layers = (local_full_layers as u64 + mtp_kv_layers).max(1);
    let local_kv_heads = (model_cfg.num_key_value_heads / config.tp_size).max(1) as u64;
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
    let (eff_kv_bytes, swa_fixed_bytes, kv_block_bytes, non_gdn_prefix_slots) = if model_cfg.family
        == ModelFamily::DeepseekV41
    {
        // Per-64-group symmetric INT8 compressed KV (512B + 32B scales = 544B/row) +
        // INT8 indexer K (128B + 8B scales = 136B/row) = 680B/comp_row, sharded across DCP.
        // The 128-token FP16 sliding window lives in a fixed ~185 MiB ring (0 bytes/KV-block).
        // On PP=4 (10,10,10,10), every stage owns 1.0 comp_row/token (2x ratio-2 or 1x ratio-1);
        // single-stage PP=1 owns 2.5 comp_rows/token (3x ratio-2 + 1x ratio-1).
        let comp_rows_per_block = if config.pp_size >= 4 && model_cfg.num_hidden_layers == 40 {
            block_size
        } else if config.pp_size == 2 && model_cfg.num_hidden_layers == 40 {
            (block_size * 3) / 2
        } else {
            (block_size * 5) / 2
        };
        let bpb = (comp_rows_per_block * 680).div_ceil(dcp_div);
        let local_l = model_cfg.num_hidden_layers.div_ceil(config.pp_size.max(1));
        let dsv41_slot = (local_l as u64).saturating_mul(144 * 512 * 2 + 2 * 512 * 4);
        let min_kv = target_min_kv_bytes(config, model_cfg, bpb, kv_cache_bytes);
        let (dsv41_slots, _) = crate::state_pool_budget::compute_unified_prefix_state_slots(
            config.enable_prefix_cache,
            dsv41_slot,
            kv_cache_bytes,
            config.max_concurrency.clamp(1, 64),
            min_kv,
            prefix_ratio,
        );
        (kv_cache_bytes, 0u64, bpb, dsv41_slots)
    } else if model_cfg.family == ModelFamily::Inkling2 && local_full_layers > 8 {
        let global_main = (local_full_layers / 6).max(1);
        let swa_main = local_full_layers.saturating_sub(global_main);
        let global_mtp = usize::from(mtp_steps > 0);
        let swa_mtp = if mtp_steps > 0 {
            (mtp_kv_layers as usize).saturating_sub(1)
        } else {
            0
        };
        let max_swa_window = if mtp_steps > 0 { 1032 } else { 1024 };
        let max_batch = config.max_concurrency.clamp(1, 64);
        let chunk_eff = prefill_chunk.max(mtp_steps + 1);
        let base_layout = crate::Inkling2CacheLayout::resolve(
            global_main,
            swa_main,
            global_mtp,
            swa_mtp,
            config.kv_codec,
            config.block_size,
            local_kv_heads as usize,
            head_dim as usize,
            max_swa_window,
            chunk_eff,
            max_batch,
            0,
        );
        let extra_scratch = (if mtp_steps > 0 { 640 } else { 256 }
            + if model_cfg.loop_extra_kv_layers > 0 {
                192
            } else {
                0
            })
            * MIB;
        let free_after_rings = kv_cache_bytes.saturating_sub(
            (base_layout.total_swa_fixed_bytes as u64).saturating_add(extra_scratch),
        );
        let global_bpb = (base_layout.total_global_bytes_per_block as u64).max(1);
        let min_kv = target_min_kv_bytes(config, model_cfg, global_bpb, free_after_rings);
        let aux_bpb = crate::Inkling2CacheLayout::bytes_per_block_per_visit(
            config.block_size,
            local_kv_heads as usize,
            head_dim as usize,
            config.kv_codec,
        ) as u64;
        let slot_bytes = ((swa_main + swa_mtp) as u64)
            .saturating_mul(base_layout.tail_blocks as u64)
            .saturating_mul(aux_bpb)
            .saturating_add(4 * MIB);
        let (num_prefix_slots, _) = crate::state_pool_budget::compute_unified_prefix_state_slots(
            config.enable_prefix_cache,
            slot_bytes,
            free_after_rings,
            max_batch,
            min_kv,
            prefix_ratio,
        );
        let layout = crate::Inkling2CacheLayout::resolve(
            global_main,
            swa_main,
            global_mtp,
            swa_mtp,
            config.kv_codec,
            config.block_size,
            local_kv_heads as usize,
            head_dim as usize,
            max_swa_window,
            chunk_eff,
            max_batch,
            num_prefix_slots,
        );
        let swa_fixed = layout.total_swa_fixed_bytes as u64;
        let fixed_reserve = swa_fixed.saturating_add(extra_scratch);
        (
            kv_cache_bytes.saturating_sub(fixed_reserve),
            fixed_reserve,
            (layout.total_global_bytes_per_block as u64).max(1),
            num_prefix_slots,
        )
    } else if let Some(split) = crate::glimmer_budget::ring_split(
        model_cfg,
        config,
        mtp_kv_layers,
        prefill_chunk.max(mtp_steps + 1),
        kv_cache_bytes,
        prefix_ratio,
    ) {
        (
            split.eff_kv_bytes,
            split.swa_fixed_bytes,
            split.kv_block_bytes,
            split.prefix_slots,
        )
    } else {
        (
            kv_cache_bytes,
            0u64,
            full_layers * 2 * (data_per_kv + scale_per_kv),
            0usize,
        )
    };
    // Monotonic fixed-point on context-proportional RoPE tables: compute the physically
    // achievable ceiling `c_lo = kv_cap(c_hi)` independent of `config.max_context` (bounded by
    // `max_rope_ctx = native_ctx.max(1_048_576)` so huge `--max-context` requests still reach
    // `validate_requested_max_context`, and `cap` vs `cap + 1` stays strictly monotonic across
    // `strict_plan` and `--no-strict`).
    let kv_blocks_for_ctx = |ctx: usize| -> (usize, u64) {
        let extra = family_aux_bytes(ctx).saturating_sub(family_aux_bytes(ctx_est0));
        let blks = eff_kv_bytes
            .saturating_sub(extra)
            .checked_div(kv_block_bytes)
            .unwrap_or(0) as usize;
        (blks, extra)
    };
    let (base_blocks, _) = kv_blocks_for_ctx(ctx_est0);
    let base_cap = base_blocks
        .saturating_sub(1)
        .saturating_mul(config.block_size);
    let max_rope_ctx = native_ctx.max(1_048_576);
    let c_hi = base_cap.min(max_rope_ctx).max(config.block_size);
    let (lo_blocks, _) = kv_blocks_for_ctx(c_hi);
    let c_lo = lo_blocks
        .saturating_sub(1)
        .saturating_mul(config.block_size);
    let rope_ctx = if config.max_context > 0 {
        if config.max_context <= c_lo {
            config.max_context
        } else {
            c_hi
        }
    } else {
        native_ctx.min(c_hi)
    }
    .max(config.block_size);
    let (num_kv_blocks, extra_rope) = kv_blocks_for_ctx(rope_ctx);
    let kv_capacity_tokens = num_kv_blocks
        .saturating_sub(1)
        .saturating_mul(config.block_size);
    let final_act_bytes = activation_workspace_bytes.saturating_add(extra_rope);

    (
        VramBudget {
            total_vram_bytes,
            usable_vram_bytes,
            estimated_weights_bytes,
            activation_workspace_bytes: final_act_bytes,
            gdn_state_bytes,
            kv_cache_bytes: (num_kv_blocks as u64)
                .saturating_mul(kv_block_bytes)
                .saturating_add(swa_fixed_bytes),
            kv_block_bytes,
            num_kv_blocks,
            kv_capacity_tokens,
        },
        non_gdn_prefix_slots,
    )
}

/// Formats an actionable startup warning when a tight VRAM configuration leaves zero GDN prefix
/// snapshot slots, clamps `effective_max_context` below the model's native limit, or restricts
/// `warm_prefix_streams` below an explicit `--max-concurrency`.
#[allow(clippy::too_many_arguments)]
pub fn format_tight_capacity_warning(
    has_gdn: bool,
    enable_prefix_cache: bool,
    explicit_max_concurrency: bool,
    configured_max_concurrency: usize,
    requested_max_context: usize,
    native_max_context: usize,
    effective_max_context: usize,
    prefix_gdn_slots: usize,
    kv_codec: KvCodecKind,
) -> Option<String> {
    let kv_hint = if kv_codec == KvCodecKind::Fp16 {
        " or `--kv-codec int8`"
    } else {
        ""
    };
    let conc_hint = if configured_max_concurrency > 16 {
        "omit `--max-concurrency` for VRAM-aware auto, pass `--max-concurrency 16` (or `4`)"
    } else if configured_max_concurrency > 4 {
        "pass `--max-concurrency 4`"
    } else {
        "lower `--max-context`"
    };
    if has_gdn && enable_prefix_cache && prefix_gdn_slots == 0 {
        return Some(format!(
            "tight VRAM at max_concurrency={configured_max_concurrency} (kv_codec={}) left 0 GDN prefix snapshot slots (effective_max_ctx={effective_max_context}/{native_max_context}); same-document prefix cache hits will be 0. Fix: {conc_hint}{kv_hint}.",
            kv_codec.as_str(),
        ));
    }
    if requested_max_context == 0
        && native_max_context > 0
        && effective_max_context < native_max_context
    {
        return Some(format!(
            "effective_max_context={effective_max_context} is clamped below model native {native_max_context} at max_concurrency={configured_max_concurrency} (kv_codec={}). Fix: {conc_hint}{kv_hint}.",
            kv_codec.as_str(),
        ));
    }
    if has_gdn
        && enable_prefix_cache
        && explicit_max_concurrency
        && prefix_gdn_slots < configured_max_concurrency
    {
        return Some(format!(
            "warm_prefix_streams={prefix_gdn_slots} is below explicit --max-concurrency {configured_max_concurrency} (limited by GDN prefix snapshot VRAM, kv_codec={}). For full warm-stream coverage: {conc_hint}{kv_hint}.",
            kv_codec.as_str(),
        ));
    }
    None
}

#[cfg(test)]
#[path = "vram_budget_tests.rs"]
mod tests;
