// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Whole-Step Compiled Graph & Lockstep DPxEP Engine Coordinator Loop.
//
// Bridges `OnecatEngine` (`onecat-serve` / `onecat-cli`) cleanly onto any compiled backend
// exporting `compiled_runner.h` (ABI 20400) with zero CUDA assumptions, zero `unsafe`, and
// full CPU-Device async overlap.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use onecat_models::ModelRecipe;
use onecat_ops::{BackendInfo, CompiledCreateParams, CompiledRunner, DeviceInfo};
use onecat_plan::{EngineConfig, ModelConfig, PdRole, SM70ExecutionPlan};
use tracing::{error, info, warn};

use crate::pd_disagg::PdOrchestrator;
use crate::pd_wire::PdControlCmd;
use crate::prompt_token_cache::PromptTokenCache;
use crate::request::{FinishReason, GenerateRequest, TokenOutput};
use crate::scheduler::{DpLockstepScheduler, DpSchedulerConfig, DpSotaPolicyConfig};
use crate::tokenizer::OnecatTokenizer;

use super::OnecatEngine;
use super::compiled_vision::CompiledVisionBridge;
use super::telemetry::{ResidentKvSummary, StartupBreakdown};
use super::types::{ControlCmd, EngineStats, SharedState};

const STATS_PUBLISH_INTERVAL: Duration = Duration::from_millis(50);

/// Validates CUDA compute capability range for SM-gated backends (`min_sm == max_sm == 0` skips).
pub(super) fn validate_backend_sm_range(
    backend_info: &BackendInfo,
    devices: &[i32],
    hw_infos: &[DeviceInfo],
) -> Result<()> {
    if backend_info.min_sm == 0 && backend_info.max_sm == 0 {
        return Ok(());
    }
    for &dev in devices {
        if let Some(hw) = hw_infos.iter().find(|h| h.device_id == dev) {
            let sm = (hw.sm_major.max(0) as u32) * 10 + (hw.sm_minor.max(0) as u32);
            if sm < backend_info.min_sm || sm > backend_info.max_sm {
                bail!(
                    "GPU {} ({}) is SM{}, outside loaded backend {} range SM{}..=SM{}",
                    hw.device_id,
                    hw.name,
                    sm,
                    backend_info.backend_lib,
                    backend_info.min_sm,
                    backend_info.max_sm
                );
            }
        }
    }
    Ok(())
}

/// Boots a compiled-graph backend (`ONECAT_CAP_COMPILED_GRAPH_BACKEND`) and returns a standard
/// [`OnecatEngine`] consumed transparently by `onecat-serve` and `onecat-cli`.
pub(super) fn start_compiled_engine(
    config: EngineConfig,
    model_cfg: ModelConfig,
    mut plan: SM70ExecutionPlan,
    tokenizer: Arc<OnecatTokenizer>,
    eos_token_ids: Vec<i32>,
    t_total: Instant,
) -> Result<OnecatEngine> {
    let t_boot = Instant::now();
    let topo = plan.scheduler.topology;
    topo.validate(plan.tp_size())?;

    let recipe = ModelRecipe::from_model_config(&model_cfg);
    let recipe_json = recipe.to_json()?;

    let model_dir = config.model_path.to_string_lossy().into_owned();
    let pack_dir = if !config.pack_dir.as_os_str().is_empty() {
        config.pack_dir.to_string_lossy().into_owned()
    } else {
        model_cfg.sources.pack_dir.to_string_lossy().into_owned()
    };

    let dp_size = topo.dp_size.max(1) as u32;
    let max_conc_per_dp = (plan.max_concurrency.div_ceil(dp_size as usize)).max(1) as u32;
    let l2_host_kv_gib = config.hicache_cpu_gb.max(plan.hicache_cpu_gb).max(0.0) as u32;
    let l3_nvme_kv_gib = topo.l3_nvme_gb.max(0.0) as u32;
    let l3_nvme_dir = (l3_nvme_kv_gib > 0).then(|| "/tmp/onecat_l3_nvme".to_owned());
    let create_params = CompiledCreateParams {
        dp_size,
        tp_size: plan.tp_size().max(1) as u32,
        ep_size: topo.ep_size.max(1) as u32,
        kv_page_tokens: plan.block_size.max(1) as u32,
        max_concurrency_per_dp: max_conc_per_dp,
        max_context: plan.max_context as u32,
        spec_max_k: plan.mtp_steps as u32,
        l2_host_kv_gib,
        l3_nvme_kv_gib,
        model_dir,
        pack_dir,
        l3_nvme_dir,
        recipe_json,
        flags: (1 << 0)
            | if plan.mtp_steps > 0 || model_cfg.mtp_num_hidden_layers > 0 {
                1 << 1
            } else {
                0
            },
        device_ids: if config.devices.len() == (dp_size as usize * plan.tp_size().max(1)) {
            config.devices.clone()
        } else {
            Vec::new()
        },
    };

    let runner = CompiledRunner::create(&create_params)
        .context("failed to initialize compiled graph backend via onecat_compiled_create")?;
    let info = runner.info().clone();
    let boot_s = t_boot.elapsed().as_secs_f64();
    let total_ready_s = t_total.elapsed().as_secs_f64();

    let eff_dp = (info.dp_size as usize).max(1);
    let eff_block_size = (info.kv_page_tokens as usize).max(plan.block_size.max(1));
    let usable_pages_per_dp = (info.usable_kv_pages_per_dp as usize).max(1);
    let total_kv_blocks = usable_pages_per_dp.saturating_mul(eff_dp);
    let max_slots_per_dp = (info.max_slots_per_dp as usize).max(1);

    plan.block_size = eff_block_size;
    plan.mtp_steps = info.spec_max_k as usize;
    plan.max_concurrency = max_slots_per_dp.saturating_mul(eff_dp);
    if info.l2_host_kv_bytes > 0 {
        plan.hicache_cpu_gb = (info.l2_host_kv_bytes as f32) / (1024.0 * 1024.0 * 1024.0);
    }
    if !info.decode_buckets.is_empty() {
        plan.graph_buckets = info.decode_buckets.iter().map(|&b| b as usize).collect();
    }

    let kv_resident = ResidentKvSummary::from_post_load(
        &plan,
        total_kv_blocks,
        0,
        vec![usable_pages_per_dp; eff_dp],
        plan.max_concurrency,
        (info.l1_prefix_slots_per_dp as usize).saturating_mul(eff_dp),
    );
    let startup = StartupBreakdown {
        boot_s,
        total_ready_s,
        captured_buckets: plan.graph_buckets.clone(),
        mtp_steps: plan.mtp_steps,
        mtp_captured_buckets: plan.graph_buckets.clone(),
        kv_resident,
        ..StartupBreakdown::default()
    };

    info!(
        dp = eff_dp,
        tp = plan.tp_size(),
        ep = topo.ep_size,
        kv_page_tokens = eff_block_size,
        usable_pages_per_dp,
        max_slots_per_dp,
        spec_max_k = plan.mtp_steps,
        ready_s = format_args!("{total_ready_s:.2}"),
        "compiled DPxEP backend ready"
    );

    let shared = Arc::new(SharedState::new(EngineStats {
        ready_secs: total_ready_s,
        kv_blocks_free: total_kv_blocks,
        kv_blocks_total: total_kv_blocks,
        mtp_steps: plan.mtp_steps,
        ..EngineStats::default()
    }));

    let eff_prefill_chunk = if info.max_prefill_tokens_per_dp > 0 {
        info.max_prefill_tokens_per_dp as usize
    } else {
        plan.prefill_chunk.max(eff_block_size)
    };
    plan.prefill_chunk = eff_prefill_chunk;
    let mut sota = DpSotaPolicyConfig {
        l2_host_kv_gib: l2_host_kv_gib as usize,
        l2_host_kv_bytes: info.l2_host_kv_bytes as usize,
        max_prefix_anchors_per_dp: (info.l1_prefix_slots_per_dp as usize).max(64),
        ..DpSotaPolicyConfig::default()
    };
    if !info.decode_buckets.is_empty() {
        sota.decode_buckets = info
            .decode_buckets
            .iter()
            .map(|&b| ((b as usize).div_ceil(eff_dp)).max(1))
            .collect();
        sota.decode_buckets.sort_unstable();
        sota.decode_buckets.dedup();
    }
    let sched_cfg = DpSchedulerConfig {
        topology: onecat_plan::TopologyConfig {
            dp_size: eff_dp,
            ..topo
        },
        block_size: eff_block_size,
        max_slots_per_dp,
        usable_kv_pages_per_dp: usable_pages_per_dp,
        prefill_chunk_per_dp: eff_prefill_chunk,
        max_context: plan.max_context,
        spec_max_k: plan.mtp_steps,
        eos_token_ids: eos_token_ids.clone(),
        enable_prefix_cache: plan.enable_prefix_cache,
        sota,
    };

    let coord_shared = Arc::clone(&shared);
    let coord_tok = Arc::clone(&tokenizer);
    let vision_bridge =
        CompiledVisionBridge::new(info.vision_ready, &config.model_path, &config.pack_dir);
    let coordinator = thread::Builder::new()
        .name("onecat-compiled-dp-coord".to_owned())
        .spawn(move || {
            compiled_coordinator_loop(runner, sched_cfg, vision_bridge, coord_shared, coord_tok);
        })
        .context("failed to spawn compiled DP coordinator thread")?;

    let pd_role = plan.scheduler.pd_role;
    let pd_orchestrator = if pd_role.is_disaggregated() {
        PdOrchestrator::new_compiled_shm(
            pd_role,
            config.effective_served_name(),
            plan.tp_size().saturating_mul(eff_dp),
            eff_block_size,
            plan.max_context,
            total_kv_blocks,
            model_cfg.vocab_size,
            eos_token_ids.clone(),
            Arc::clone(&tokenizer),
            Arc::clone(&shared),
        )
    } else {
        PdOrchestrator::new(
            PdRole::Colocated,
            config.effective_served_name(),
            1,
            plan.tp_size().saturating_mul(eff_dp),
            plan.dcp_size,
            eff_block_size,
            plan.max_context,
            total_kv_blocks,
            model_cfg.vocab_size,
            eos_token_ids.clone(),
            Arc::clone(&tokenizer),
            Arc::clone(&shared),
            None,
        )
    };

    Ok(OnecatEngine {
        loras: Default::default(),
        config,
        model_cfg,
        plan,
        startup,
        prompt_tokens: PromptTokenCache::new(&tokenizer),
        tokenizer,
        eos_token_ids,
        shared,
        pd_orchestrator,
        coordinator: Some(coordinator),
        workers: Vec::new(),
        worker_txs: Vec::new(),
        has_vision_tower: info.vision_ready,
    })
}

fn drain_incoming_dp(
    shared: &SharedState,
    scheduler: &mut DpLockstepScheduler,
    pending_vision: &mut VecDeque<GenerateRequest>,
) {
    if shared.has_incoming.load(Ordering::Acquire) {
        let mut inc = shared.incoming.lock();
        shared.has_incoming.store(false, Ordering::Release);
        shared.incoming_reqs.store(0, Ordering::Release);
        for req in inc.drain(..) {
            if req.vision_images.is_empty() {
                scheduler.enqueue(req);
            } else {
                pending_vision.push_back(req);
            }
        }
    }
}

fn process_pending_vision_reqs(
    runner: &CompiledRunner,
    vision: &mut CompiledVisionBridge,
    scheduler: &mut DpLockstepScheduler,
    pending_vision: &mut VecDeque<GenerateRequest>,
) {
    while let Some(req) = pending_vision.pop_front() {
        if req.cancel.is_cancelled() || req.tx.is_closed() {
            continue;
        }
        if let Err(e) = vision.prepare_and_bind(runner, &req) {
            warn!(seq_id = req.id, error = %e, "compiled backend vision encode/bind failed");
            let _ = req.tx.send(TokenOutput {
                token_id: -1,
                text_delta: String::new(),
                finish_reason: Some(FinishReason::CapacityExceeded),
                prompt_tokens: req.prompt_tokens.len(),
                cached_tokens: 0,
                completion_tokens: 0,
                logprob_info: None,
                matched_stop: None,
                telemetry: None,
            });
            continue;
        }
        scheduler.enqueue(req);
    }
}

fn drain_compiled_control_cmds(
    shared: &SharedState,
    runner: &CompiledRunner,
    scheduler: &mut DpLockstepScheduler,
    pending_vision: &mut VecDeque<GenerateRequest>,
    deferred_activates: &mut VecDeque<(
        Box<crate::pd_wire::CompiledPdActivateSpec>,
        tokio::sync::oneshot::Sender<crate::pd_wire::CompiledPdActivateOutcome>,
    )>,
    tokenizer: &OnecatTokenizer,
) {
    if shared.has_control.load(Ordering::Acquire) {
        let mut q = shared.control_cmd.lock();
        shared.has_control.store(false, Ordering::Release);
        for cmd in q.drain(..) {
            match cmd {
                ControlCmd::Pd(pd) => match *pd {
                    PdControlCmd::PeekPrefix {
                        prompt_tokens,
                        vision_images,
                        lora_hash,
                        reply_tx,
                    } => {
                        let matched = scheduler.pd_peek_prefix_blocks(
                            &prompt_tokens,
                            &vision_images,
                            lora_hash,
                        );
                        let _ = reply_tx.send(matched);
                    }
                    PdControlCmd::EnqueuePrefill {
                        xfer_id,
                        decode_cached_blocks,
                        req,
                        ready_tx,
                    } => {
                        scheduler.pd_register_prefill(
                            req.id,
                            xfer_id,
                            decode_cached_blocks,
                            ready_tx,
                        );
                        if req.vision_images.is_empty() {
                            scheduler.enqueue(req);
                        } else {
                            pending_vision.push_back(req);
                        }
                    }
                    PdControlCmd::ReleasePrefillHold { xfer_id, reply_tx } => {
                        DpLockstepScheduler::pd_release_compiled_shm(runner, xfer_id);
                        let _ = reply_tx.send(true);
                    }
                    PdControlCmd::ReleaseCompiledShm { xfer_id, reply_tx } => {
                        DpLockstepScheduler::pd_release_compiled_shm(runner, xfer_id);
                        let _ = reply_tx.send(());
                    }
                    PdControlCmd::ActivateCompiledDecode { spec, reply_tx } => {
                        deferred_activates.push_back((spec, reply_tx));
                    }
                    other => {
                        other.fail("PD command unsupported on compiled SHM coordinator");
                    }
                },
                other => super::single_node_control::fail_control_cmd(
                    other,
                    "control command unsupported on compiled DPxEP backend",
                ),
            }
        }
    }

    let decoding_active = scheduler.has_work();
    let max_imports = if decoding_active { 4usize } else { 16usize };
    let mut imported_small = 0usize;
    let mut imported_large = false;
    while let Some((spec, reply_tx)) = deferred_activates.pop_front() {
        let delta_blocks = spec.total_blocks.saturating_sub(spec.skip_blocks);
        let is_large = delta_blocks > 32;
        if decoding_active
            && ((is_large && (imported_large || imported_small > 0))
                || imported_small >= max_imports)
        {
            deferred_activates.push_front((spec, reply_tx));
            break;
        }
        let outcome = scheduler.pd_try_activate_compiled_decode(spec, runner, tokenizer);
        let _ = reply_tx.send(outcome);
        if is_large {
            imported_large = true;
            if decoding_active {
                break;
            }
        } else {
            imported_small += 1;
        }
    }
}

fn compiled_coordinator_loop(
    runner: CompiledRunner,
    sched_cfg: DpSchedulerConfig,
    mut vision: CompiledVisionBridge,
    shared: Arc<SharedState>,
    tokenizer: Arc<OnecatTokenizer>,
) {
    let mut scheduler = DpLockstepScheduler::new(sched_cfg);
    let mut pending_vision: VecDeque<GenerateRequest> = VecDeque::new();
    let mut deferred_activates: VecDeque<(
        Box<crate::pd_wire::CompiledPdActivateSpec>,
        tokio::sync::oneshot::Sender<crate::pd_wire::CompiledPdActivateOutcome>,
    )> = VecDeque::new();
    let mut last_publish = Instant::now();
    let mut idle_since: Option<Instant> = None;
    let mut idle_coalesced_seq: Option<u64> = None;
    let mut last_running = usize::MAX;

    loop {
        if shared.shutdown.load(Ordering::Acquire) {
            while let Some(req) = pending_vision.pop_front() {
                req.cancel.cancel();
            }
            while let Some((_, tx)) = deferred_activates.pop_front() {
                let _ = tx.send(crate::pd_wire::CompiledPdActivateOutcome::Fatal(
                    "engine shutting down".to_owned(),
                ));
            }
            scheduler.abort_all();
            break;
        }
        drain_compiled_control_cmds(
            &shared,
            &runner,
            &mut scheduler,
            &mut pending_vision,
            &mut deferred_activates,
            tokenizer.as_ref(),
        );
        drain_incoming_dp(&shared, &mut scheduler, &mut pending_vision);
        if pending_vision.is_empty()
            && let Some((solo_seq, blind_ms, peer_ms)) = scheduler.idle_burst_coalesce_target()
            && idle_coalesced_seq != Some(solo_seq)
        {
            idle_coalesced_seq = Some(solo_seq);
            if shared.pending_http_admissions.load(Ordering::Acquire) > 0 {
                let deadline = Instant::now() + Duration::from_millis(peer_ms);
                let mut guard = shared.incoming.lock();
                while guard.is_empty()
                    && shared.pending_http_admissions.load(Ordering::Acquire) > 0
                    && !shared.shutdown.load(Ordering::Acquire)
                {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    shared.wake.wait_for(&mut guard, rem);
                }
                drop(guard);
                drain_incoming_dp(&shared, &mut scheduler, &mut pending_vision);
            } else if blind_ms > 0 {
                let mut guard = shared.incoming.lock();
                if guard.is_empty() && !shared.shutdown.load(Ordering::Acquire) {
                    shared
                        .wake
                        .wait_for(&mut guard, Duration::from_millis(blind_ms));
                }
                drop(guard);
                drain_incoming_dp(&shared, &mut scheduler, &mut pending_vision);
            }
        }
        if !pending_vision.is_empty() {
            process_pending_vision_reqs(&runner, &mut vision, &mut scheduler, &mut pending_vision);
        }

        let Some(mut planned) = scheduler.build_next_step() else {
            if scheduler.has_work()
                || !pending_vision.is_empty()
                || !deferred_activates.is_empty()
                || shared.has_control.load(Ordering::Acquire)
            {
                continue;
            }
            let since = *idle_since.get_or_insert_with(Instant::now);
            let incoming_empty = shared.incoming.lock().is_empty();
            // When L1 HBM has >=50% free blocks, wait 5s of true idle before synchronous L1->L2
            // PCIe offload so back-to-back long-context requests never incur 350-1200ms kv_ms stalls.
            let offload_dwell = if scheduler.l1_free_block_ratio() >= 0.50 {
                Duration::from_secs(5)
            } else {
                Duration::from_millis(100)
            };
            if incoming_empty && since.elapsed() >= offload_dwell {
                let idle_ops = scheduler.plan_idle_offload();
                if !idle_ops.is_empty()
                    && let Err(e) = runner.kv_transfer(&idle_ops)
                {
                    warn!(error = %e, "compiled backend idle offload kv_transfer failed (non-fatal)");
                }
            }
            if last_running != 0 {
                publish_dp_stats(&shared, &scheduler, 0.0, 0.0);
                last_running = 0;
            }
            shared.update_busy_state(false);
            let mut guard = shared.incoming.lock();
            if guard.is_empty()
                && !shared.has_control.load(Ordering::Acquire)
                && deferred_activates.is_empty()
                && !shared.shutdown.load(Ordering::Acquire)
            {
                shared.wake.wait_for(&mut guard, Duration::from_millis(20));
            }
            continue;
        };
        idle_since = None;

        const MAX_KV_MISS_RETRIES: usize = 4;
        let mut kv_retry = 0usize;
        let mut kv_fatal = false;
        let mut step_ready = true;
        while !planned.kv_transfers.is_empty() {
            match runner.kv_transfer(&planned.kv_transfers) {
                Ok(()) => {
                    scheduler.confirm_kv_transfers_succeeded();
                    break;
                }
                Err(e) => {
                    let err_str = e.to_string();
                    if kv_retry < MAX_KV_MISS_RETRIES
                        && scheduler.recover_kv_cache_misses(&err_str, &planned)
                    {
                        kv_retry += 1;
                        warn!(
                            error = %err_str,
                            retry = kv_retry,
                            "compiled backend kv_transfer cache miss recovered; rebuilding step"
                        );
                        match scheduler.build_next_step() {
                            Some(rebuilt) => {
                                planned = rebuilt;
                            }
                            None => {
                                step_ready = false;
                                break;
                            }
                        }
                    } else {
                        error!(error = %err_str, "compiled backend kv_transfer failed");
                        kv_fatal = true;
                        break;
                    }
                }
            }
        }
        if kv_fatal {
            scheduler.abort_all();
            break;
        }
        if !step_ready {
            continue;
        }

        let t_step = Instant::now();
        if let Err(e) = runner.submit_step(&planned.step_req) {
            error!(error = %e, step_id = planned.step_req.step_id, "compiled backend submit_step failed");
            scheduler.abort_all();
            break;
        }

        // Overlap incoming request intake while device executes the submitted step.
        drain_incoming_dp(&shared, &mut scheduler, &mut pending_vision);

        let outcome = match runner.wait_step(planned.expected_outputs) {
            Ok(out) => out,
            Err(e) => {
                error!(error = %e, step_id = planned.step_req.step_id, "compiled backend wait_step failed");
                scheduler.abort_all();
                break;
            }
        };

        let elapsed_s = t_step.elapsed().as_secs_f64().max(1e-6);
        let step_tokens: usize = outcome
            .outputs
            .iter()
            .map(|o| o.num_accepted as usize)
            .sum();
        let is_prefill =
            planned.step_req.step_kind == onecat_ops::OnecatCompiledStepKind::ONECAT_STEP_PREFILL;
        let prompt_tokens: usize = planned
            .step_req
            .dp_batches
            .iter()
            .map(|b| b.token_ids.len())
            .sum();
        let (prefill_tps, decode_tps) = if is_prefill {
            (prompt_tokens as f64 / elapsed_s, 0.0)
        } else {
            (0.0, step_tokens as f64 / elapsed_s)
        };

        scheduler.commit_step_with_phase(&outcome, tokenizer.as_ref(), is_prefill);
        let post_kv = scheduler.take_pending_kv_transfers();
        let mut post_kv_ok = true;
        if !post_kv.is_empty()
            && let Err(e) = runner.kv_transfer(&post_kv)
        {
            post_kv_ok = false;
            warn!(error = %e, "compiled backend post-step kv_transfer failed (cache write skipped)");
        }
        scheduler.pd_flush_completed_prefills(post_kv_ok);
        shared.record_progress(scheduler.has_work());

        let snap = scheduler.snapshot();
        if snap.running_reqs != last_running || last_publish.elapsed() >= STATS_PUBLISH_INTERVAL {
            publish_dp_stats(&shared, &scheduler, prefill_tps, decode_tps);
            last_running = snap.running_reqs;
            last_publish = Instant::now();
        }
    }

    shared.coordinator_exited.store(true, Ordering::Release);
    shared.update_busy_state(false);
}

fn publish_dp_stats(
    shared: &SharedState,
    scheduler: &DpLockstepScheduler,
    prefill_tps: f64,
    decode_tps: f64,
) {
    let snap = scheduler.snapshot();
    let mut st = shared.stats.write();
    st.running_reqs = snap.running_reqs;
    st.waiting_reqs = snap.waiting_reqs;
    st.kv_blocks_free = snap.kv_blocks_free;
    st.kv_blocks_total = snap.kv_blocks_total;
    st.kv_util = if snap.kv_blocks_total > 0 {
        1.0 - (snap.kv_blocks_free as f64 / snap.kv_blocks_total as f64)
    } else {
        0.0
    };
    st.total_prompt_tokens = snap.total_prompt_tokens;
    st.total_completion_tokens = snap.total_completion_tokens;
    if prefill_tps > 0.0 {
        st.last_prefill_tps = prefill_tps;
    }
    if decode_tps > 0.0 {
        st.last_decode_tps = decode_tps;
    }
    st.prefix_cache_hit_tokens = snap.prefix_cache_hit_tokens;
    st.prefix_cache_total_prompt_tokens = snap.prefix_cache_total_prompt_tokens;
    st.prefix_cache_hits = snap.prefix_cache_hits;
    st.prefix_cache_lookups = snap.prefix_cache_lookups;
    st.hicache_l2_blocks = snap.l2_blocks_stored;
    st.hicache_l2_bytes = snap.l2_bytes_used;
    st.hicache_hits = snap.l2_hits.saturating_add(snap.l3_hits);
    st.hicache_evictions = snap.l2_offloads;
    st.hicache_prefetches = snap.l2_hits.saturating_add(snap.l3_hits);
    st.mtp_rounds = snap.spec_rounds;
    st.mtp_accepted_tokens = snap.spec_accepted_tokens;
    if snap.spec_rounds > 0 {
        st.avg_accept_len = snap.spec_accepted_tokens as f64 / snap.spec_rounds as f64;
    }
    let draft_accepted = snap.spec_accepted_tokens.saturating_sub(snap.spec_rounds);
    st.spec.spec_batch_rounds = snap.decode_batch_steps;
    st.spec.spec_seq_rounds = snap.spec_rounds;
    st.spec.spec_round_wall_us = snap.decode_time_us;
    st.spec.draft_proposed = snap.spec_draft_proposed;
    st.spec.draft_accepted = draft_accepted;
    st.spec.draft_delivered = draft_accepted;
    st.spec.delivered_tokens = snap.spec_accepted_tokens;
    st.spec.verified_tokens = snap.spec_draft_proposed.saturating_add(snap.spec_rounds);
    st.last_queue_wait_ms = snap.last_queue_wait_ms;
    st.avg_queue_wait_ms = snap.avg_queue_wait_ms;
    let total_us = snap.prefill_time_us.saturating_add(snap.decode_time_us);
    st.scheduler.phase = snap.phase.as_str();
    st.scheduler.preemptions_total = snap.preemptions_total;
    st.scheduler.prefill_time_us = snap.prefill_time_us;
    st.scheduler.decode_time_us = snap.decode_time_us;
    if total_us > 0 {
        st.scheduler.prefill_time_share_pct =
            (snap.prefill_time_us as f64) * 100.0 / (total_us as f64);
        st.scheduler.decode_time_share_pct =
            (snap.decode_time_us as f64) * 100.0 / (total_us as f64);
    }
    st.scheduler.queue_wait_p50_ms = snap.queue_wait_p50_ms;
    st.scheduler.queue_wait_p95_ms = snap.queue_wait_p95_ms;
    st.scheduler.itl_p50_ms = snap.itl_p50_ms;
    st.scheduler.itl_p95_ms = snap.itl_p95_ms;
    st.scheduler.itl_p99_ms = snap.itl_p99_ms;
    st.scheduler.itl_max_ms = snap.itl_max_ms;
    st.scheduler.itl_samples = snap.itl_samples;
}
