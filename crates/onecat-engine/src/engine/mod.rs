// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Single-Process Multi-Thread TP1/TP2/TP4 Engine with Fixed-Bucket CUDA Graphs
// and Full MTP k=1..4 Speculative Decoding.

mod compiled_loop;
mod compiled_vision;
mod host_kv_slab;
pub(crate) mod host_state_slab;
mod http_admission;
mod lane_boot;
mod lane_worker;
mod lora;
pub(crate) mod mfu;
mod pd_api;
mod pp_loop;
#[cfg(test)]
mod prefix_state_reuse_tests;
mod rank_worker;
mod rank_worker_init;
pub(crate) mod sampler;
mod submit;
pub use lora::LoraAdapter;
mod single_node;
mod single_node_control;
mod single_node_dispatch;
pub(crate) mod teardown_watchdog;
pub mod telemetry;
pub(crate) mod types;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use onecat_models::PoolingStrategy;
use onecat_ops::{Comm, Session, SmPartition, query_backend_info, verify_abi_version};
use onecat_plan::{
    BackendCapabilities, EngineConfig, ModelConfig, PdRole, SM70ExecutionPlan,
    SchedulerPolicyConfig, SpecAccelPolicy, ensure_backend_serves_stage,
};
use tokio::sync::mpsc as tokio_mpsc;
use tracing::{info, warn};

use crate::pd_disagg::PdOrchestrator;
use crate::prompt_token_cache::PromptTokenCache;
use crate::request::{
    CancellationToken, GenerateRequest, GenerationHandle, SamplingParams, TokenMaskProvider,
    VisionImageInput,
};
use crate::scheduler::ContinuousScheduler;
use crate::tokenizer::OnecatTokenizer;

use self::host_kv_slab::SharedHostKvRegistry;
pub use self::http_admission::HttpAdmissionTicket;
pub use self::mfu::MfuCounters;
use self::pd_api::intersect_captured_spec_ks;
use self::rank_worker::rank_worker_main;
use self::single_node::coordinator_loop;
use self::teardown_watchdog::{StartingRanks, shutdown_engine};
pub use self::telemetry::{
    RadixDigestInfo, ResidentKvSummary, SpecGpuTimingSample, SpecGpuTimingSummary, SpecRoundSample,
    SpecSteadySummary, SpecTelemetryStats, StartupBreakdown,
};
use self::telemetry::{build_single_node_startup, print_ready_and_kv_banner};
use self::types::{
    ControlCmd, RankInitReport, SchedulerRebuildConfig, SharedState, WorkerCmd, WorkerResult,
    update_stats,
};
pub use self::types::{EngineStats, SleepReport, SleepState, WakeReport};

#[cfg(test)]
pub(crate) use self::submit::build_ngram_seed_step;

const DEFAULT_SLEEP_DRAIN_TIMEOUT: Duration = Duration::from_secs(60);
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

pub struct OnecatEngine {
    loras: lora::Registry,
    config: EngineConfig,
    model_cfg: ModelConfig,
    plan: SM70ExecutionPlan,
    startup: StartupBreakdown,
    tokenizer: Arc<OnecatTokenizer>,
    prompt_tokens: PromptTokenCache,
    eos_token_ids: Vec<i32>,
    shared: Arc<SharedState>,
    pd_orchestrator: Arc<PdOrchestrator>,
    coordinator: Option<JoinHandle<()>>,
    workers: Vec<JoinHandle<()>>,
    worker_txs: Vec<std_mpsc::Sender<WorkerCmd>>,
    has_vision_tower: bool,
}

impl OnecatEngine {
    /// Boots the single-process multi-thread TP1/TP2/TP4 engine with default scheduler policies.
    pub fn start(config: EngineConfig) -> Result<Self> {
        Self::start_with_scheduler_config(config, SchedulerPolicyConfig::default())
    }

    /// Boots the engine with an explicit SGLang-aligned [`SchedulerPolicyConfig`].
    pub fn start_with_scheduler_config(
        config: EngineConfig,
        scheduler_policy: SchedulerPolicyConfig,
    ) -> Result<Self> {
        let t_total = Instant::now();
        let t_boot = Instant::now();

        if config.pp_size() <= 1 {
            onecat_ops::ensure_eager_cuda_module_loading();
        }
        let abi = verify_abi_version()?;
        let hw_infos = SM70ExecutionPlan::probe_devices(&config)?;
        let model_cfg = ModelConfig::from_engine_config(&config)?;
        let mut plan = SM70ExecutionPlan::resolve_with_scheduler_config(
            &config,
            &hw_infos,
            &model_cfg,
            model_cfg.dcp_enabled,
            scheduler_policy,
        )?;
        if plan.hicache_cpu_gb > 0.0
            && let Some(avail_ram) = onecat_ops::host::available_host_ram_bytes()
        {
            let pack_dir = if !config.pack_dir.as_os_str().is_empty() {
                config.pack_dir.as_path()
            } else {
                model_cfg.sources.pack_dir.as_path()
            };
            if let Some(msg) = plan.clamp_host_kv_to_available_ram(&model_cfg, pack_dir, avail_ram)
            {
                warn!("{msg}");
            }
        }
        if plan.prefill_lane.enabled {
            let all_supported = plan.devices.iter().all(|&dev| {
                SmPartition::supported(dev)
                    .map(|s| s.supported)
                    .unwrap_or(false)
            });
            plan.prefill_lane.apply_driver_support(all_supported);
        }
        plan.print_manifest();
        let backend_info = query_backend_info()?;
        let backend_caps = BackendCapabilities::from_backend_info(&backend_info);
        ensure_backend_serves_stage(&backend_info, &config, &hw_infos)?;
        info!(
            abi_version = abi,
            backend = %backend_info.backend_lib,
            arch = %backend_info.arch_name,
            "verified native backend ABI"
        );

        if let Some(msg) = onecat_weights::detect_stale_gguf_tokenizer_pack(&config.pack_dir) {
            warn!("{msg}");
        }
        let tokenizer = Arc::new(OnecatTokenizer::from_model_dirs(
            &config.model_path,
            &config.pack_dir,
        )?);

        let mut eos_token_ids = model_cfg.eos_token_ids.clone();
        for &id in model_cfg.family.extra_eos_token_ids() {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        }

        // Whole-step compiled graph & lockstep DPxEP backend path (e.g. Gaudi 2).
        if backend_caps.is_compiled_graph_backend() {
            return compiled_loop::start_compiled_engine(
                config,
                model_cfg,
                plan,
                tokenizer,
                eos_token_ids,
                t_total,
            );
        }

        // Multi-node Pipeline-Parallel path (PP > 1, Stage 0 coordinator).
        if config.pp_size() > 1 {
            return pd_api::start_pp_engine(config, model_cfg, plan, tokenizer, eos_token_ids);
        }

        let devices = plan.devices.clone();
        let world_size = devices.len();
        onecat_weights::WeightArena::validate_pack(&config.pack_dir, world_size, 1, 0)?;
        let mut sessions: Vec<Session> = if world_size > 1 {
            let results: Vec<Result<Session>> = thread::scope(|s| {
                let handles: Vec<_> = devices
                    .iter()
                    .copied()
                    .map(|dev_id| s.spawn(move || Ok(Session::new(dev_id)?)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(anyhow::anyhow!("Session::new thread panicked"))
                        })
                    })
                    .collect()
            });
            results.into_iter().collect::<Result<Vec<_>>>()?
        } else {
            devices
                .iter()
                .map(|&dev_id| Ok(Session::new(dev_id)?))
                .collect::<Result<Vec<_>>>()?
        };

        let mut comms: Vec<Option<Comm>> = if world_size > 1 {
            Comm::create_local_p2p(&sessions)?
                .into_iter()
                .map(Some)
                .collect()
        } else {
            vec![None]
        };
        let boot_s = t_boot.elapsed().as_secs_f64();

        let graph_barrier = Arc::new(Barrier::new(world_size));
        let init_failed = Arc::new(AtomicBool::new(false));
        let spec_batch_limit = Arc::new(AtomicUsize::new(usize::MAX));
        let graph_abort = Arc::new(AtomicBool::new(false));
        let mtp_graph_abort = Arc::new(AtomicBool::new(false));
        let lockstep_failed_gen = Arc::new(AtomicU64::new(0));
        let shared_host_kv = SharedHostKvRegistry::new();
        let (init_tx, init_rx) = std_mpsc::channel::<Result<RankInitReport>>();
        let mut starting = StartingRanks {
            pp_stage: config.pp_stage(),
            txs: Vec::with_capacity(world_size),
            handles: Vec::with_capacity(world_size),
        };
        let mut worker_done_rxs = Vec::with_capacity(world_size);
        // On a spawn error the guard unlocks before StartingRanks drops. No partial
        // group may enter a collective or wait at a full-world barrier.
        let launch = Arc::new(parking_lot::Mutex::new(false));
        let mut ready = launch.lock();

        // Spawn 1 dedicated OS thread per GPU rank
        for rank in 0..world_size {
            let sess = sessions.remove(0);
            let comm = comms.remove(0);
            let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
            let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
            starting.txs.push(cmd_tx);
            let launch_gate = Arc::clone(&launch);
            worker_done_rxs.push(done_rx);

            let cfg_clone = config.clone();
            let model_cfg_clone = model_cfg.clone();
            let plan_clone = plan.clone();
            let barrier_clone = Arc::clone(&graph_barrier);
            let init_failed_clone = Arc::clone(&init_failed);
            let limit_clone = Arc::clone(&spec_batch_limit);
            let abort_clone = Arc::clone(&graph_abort);
            let mtp_abort_clone = Arc::clone(&mtp_graph_abort);
            let lockstep_failed_gen_clone = Arc::clone(&lockstep_failed_gen);
            let shared_host_kv_clone = Arc::clone(&shared_host_kv);
            let init_tx_clone = init_tx.clone();

            let handle = thread::Builder::new()
                .name(format!("onecat-rank-{rank}"))
                .spawn(move || {
                    if !*launch_gate.lock() {
                        return;
                    }
                    rank_worker_main(
                        rank,
                        world_size,
                        sess,
                        comm,
                        cfg_clone,
                        model_cfg_clone,
                        plan_clone,
                        barrier_clone,
                        init_failed_clone,
                        limit_clone,
                        abort_clone,
                        mtp_abort_clone,
                        lockstep_failed_gen_clone,
                        shared_host_kv_clone,
                        init_tx_clone,
                        cmd_rx,
                        done_tx,
                    );
                })
                .with_context(|| format!("failed to spawn rank {rank} OS worker thread"))?;
            starting.handles.push(handle);
        }
        *ready = true;
        drop(ready);
        drop(init_tx);

        // Wait for all ranks to finish .1cw loading + CUDA graph capture
        let mut reports = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            let rep = init_rx
                .recv()
                .context("rank worker channel closed unexpectedly during startup")??;
            reports.push(rep);
        }
        reports.sort_by_key(|r| r.rank);
        let total_ready_s = t_total.elapsed().as_secs_f64();
        let lazy_buckets = reports[0].lazy_buckets.clone();
        let reported_mtp_steps = reports.iter().map(|r| r.mtp_steps).min().unwrap_or(0);
        // Worker-reported mtp_steps is the pack-native draft width (`max_spec_steps`).
        // Clamp to the configured `--mtp-steps` (`plan.mtp_steps`, pre-overwrite) when
        // non-zero so CLI widths below pack-native are honored; default configs
        // (`configured >= reported` or `0`) remain unchanged.
        let configured_mtp_steps = plan.mtp_steps;
        let active_mtp_steps = if configured_mtp_steps > 0 {
            reported_mtp_steps.min(configured_mtp_steps)
        } else {
            reported_mtp_steps
        };
        if let Some(accel) = &reports[0].accel {
            plan.accel = accel.clone();
        }
        plan.accel.spec_draft_steps = active_mtp_steps;
        plan.mtp_steps = active_mtp_steps;
        let active_mtp_max_batch = reports.iter().map(|r| r.mtp_max_batch).min().unwrap_or(0);
        let mtp_lazy_buckets = if active_mtp_steps > 0 {
            reports[0].mtp_lazy_buckets.clone()
        } else {
            Vec::new()
        };
        let captured_spec_ks = intersect_captured_spec_ks(&reports, active_mtp_steps);
        let (limiting_rank, usable_kv_blocks) = reports
            .iter()
            .min_by_key(|r| r.usable_kv_blocks)
            .map(|r| (r.rank, r.usable_kv_blocks))
            .unwrap_or((0, plan.vram.num_kv_blocks));
        let l1_hot_kv_blocks = reports
            .iter()
            .map(|r| r.l1_hot_kv_blocks)
            .min()
            .unwrap_or(usable_kv_blocks)
            .min(usable_kv_blocks);
        plan.reconcile_context(&config, usable_kv_blocks)?;
        let usable_gdn_slots = reports
            .iter()
            .min_by_key(|r| r.usable_gdn_slots)
            .map_or(plan.max_concurrency, |r| r.usable_gdn_slots);
        let min_of = |f: fn(&RankInitReport) -> usize| reports.iter().map(f).min().unwrap_or(0);
        let (prefix_hicache_bytes, l2_state_slots, ram_rows) =
            RankInitReport::prefix_budget(&reports);
        let num_gdn_prefix_slots = min_of(|r| r.num_gdn_prefix_slots);
        let gdn_prefix_slot_start = reports
            .first()
            .map_or((usable_gdn_slots + 1) as i32, |r| r.gdn_prefix_slot_start);
        let graph_max_kv_len = reports
            .iter()
            .min_by_key(|r| r.graph_max_kv_len)
            .map_or(0, |r| r.graph_max_kv_len);
        let kv_host_bytes_per_block = min_of(|r| r.kv_host_bytes_per_block);
        let hicache_snapshot_slots = min_of(|r| r.hicache_snapshot_slots);
        let _supports_embeddings = reports.iter().all(|r| r.supports_embeddings);
        let has_vision_tower = reports.iter().all(|r| r.has_vision_tower);

        // The lane is optional. Do not start allocating a second communicator and
        // private scratch if graph capture consumed the planned reserve on any rank.
        if plan.prefill_lane.enabled
            && let Some(rank) = reports.iter().min_by_key(|r| r.free_after_capture)
        {
            plan.prefill_lane
                .apply_capture_budget(rank.rank, rank.free_after_capture);
            if let Some(reason) = &plan.prefill_lane.disabled_reason {
                warn!(%reason, "Skipping Prefill Lane");
            }
        }
        let startup = build_single_node_startup(
            &reports,
            &plan,
            boot_s,
            total_ready_s,
            active_mtp_steps,
            usable_kv_blocks,
            limiting_rank,
            usable_gdn_slots,
            num_gdn_prefix_slots,
            l2_state_slots,
        );
        print_ready_and_kv_banner(&startup, &config, &model_cfg, &plan);

        let lane_pool = lane_boot::try_boot_prefill_lane(&mut plan, &devices, &starting.txs);
        let shared = Arc::new(SharedState::new(EngineStats {
            ready_secs: total_ready_s,
            kv_blocks_free: usable_kv_blocks,
            kv_blocks_total: usable_kv_blocks,
            mtp_steps: active_mtp_steps,
            prefill_lane_enabled: plan.prefill_lane.enabled,
            ..EngineStats::default()
        }));

        // Enable bit-exact RadixAttention prefix caching for pure-attention models, and for
        // DeepSeek-V4.1 and hybrid GDN/SConv models only when dedicated prefix-snapshot slots exist.
        let has_recurrent_prefix_state = model_cfg.has_recurrent_prefix_state();
        let uses_ngram_drafter =
            plan.accel.spec.policy == SpecAccelPolicy::NgramLookup && plan.accel.spec.active;
        let sched_cfg = SchedulerRebuildConfig {
            block_size: plan.block_size,
            max_concurrency: plan.max_concurrency,
            prefill_chunk: plan.prefill_chunk,
            max_context: plan.max_context,
            vocab_size: model_cfg.vocab_size,
            hidden_size: model_cfg.hidden_size,
            allow_prefix_reuse_base: plan.enable_prefix_cache,
            has_gdn: has_recurrent_prefix_state,
            model_family: model_cfg.family,
            #[cfg(test)]
            hicache_cpu_gb: plan.hicache_cpu_gb,
            spec_dynamic: plan.spec_dynamic,
            // Configured width captured before clamping `plan.mtp_steps`; mirrored
            // on the wake path via `min(worker_reported, configured_mtp_steps)`.
            configured_mtp_steps,
            uses_ngram_drafter,
            #[cfg(test)]
            tp_size: world_size,
            dcp_size: plan.dcp_size,
            eos_token_ids: eos_token_ids.clone(),
            prefill_lane: plan.prefill_lane.enabled.then(|| plan.prefill_lane.clone()),
            scheduler_policy: plan.scheduler,
        };
        let split_saves = reports
            .iter()
            .filter_map(|r| r.max_rows_after_saved_state)
            .min();
        let decode_frontier = !reports.is_empty()
            && reports
                .iter()
                .all(|r| r.supports_decode_frontier_checkpoints);
        let scheduler = sched_cfg
            .build_tiered(
                usable_kv_blocks,
                l1_hot_kv_blocks,
                prefix_hicache_bytes,
                usable_gdn_slots,
                num_gdn_prefix_slots,
                gdn_prefix_slot_start,
                active_mtp_steps,
                active_mtp_max_batch,
                kv_host_bytes_per_block,
                hicache_snapshot_slots,
                l2_state_slots,
            )
            .with_drafter(model_cfg.family, Some(&plan.accel), split_saves)
            .with_ram_stripes(ram_rows, hicache_snapshot_slots + 2)
            .with_decode_frontier_checkpoints(decode_frontier)
            .with_captured_spec_ks(captured_spec_ks);

        let coord_shared = Arc::clone(&shared);
        let coord_tok = Arc::clone(&tokenizer);
        plan.enable_prefix_cache = scheduler.prefix_reuse_enabled();
        plan.spec_dynamic = scheduler.dynamic_spec_enabled();
        let coord_txs = starting.txs.clone();

        // Analytic MFU estimation (Issue #2315): opt-in via `ONECAT_MFU_METRICS=1|true` (same
        // parsing as `ONECAT_PP_PROFILE`; EngineConfig stays under its 25-field cap). The
        // coordinator accumulates per-GPU FLOPs/traffic counters published on `/metrics`.
        if std::env::var("ONECAT_MFU_METRICS")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        {
            let est = self::mfu::MfuEstimator::new(&model_cfg, &config);
            info!(summary = est.summary(), "MFU metrics enabled");
            shared.mfu.set_estimator(est);
        }

        let coordinator = thread::Builder::new()
            .name("onecat-scheduler".to_string())
            .spawn(move || {
                coordinator_loop(
                    scheduler,
                    sched_cfg,
                    coord_shared,
                    coord_tok,
                    coord_txs,
                    worker_done_rxs,
                    lazy_buckets,
                    mtp_lazy_buckets,
                    active_mtp_steps,
                    graph_max_kv_len,
                    lane_pool,
                );
            })
            .context("failed to spawn scheduler coordinator thread")?;

        let pd_orchestrator = PdOrchestrator::new(
            PdRole::Colocated,
            config.effective_served_name(),
            1,
            world_size,
            plan.dcp_size,
            plan.block_size,
            plan.max_context,
            usable_kv_blocks,
            model_cfg.vocab_size,
            eos_token_ids.clone(),
            Arc::clone(&tokenizer),
            Arc::clone(&shared),
            None,
        );

        Ok(Self {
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
            workers: std::mem::take(&mut starting.handles),
            worker_txs: std::mem::take(&mut starting.txs),
            has_vision_tower,
        })
    }

    pub fn encode_raw(&self, text: &str) -> Result<Vec<i32>> {
        let ids = self.prompt_tokens.encode_prompt(&self.tokenizer, text)?;
        Ok(ids.into_iter().map(|id| id as i32).collect())
    }

    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<i32>> {
        let ids = self.tokenizer.encode_ordinary(text)?;
        Ok(ids.into_iter().map(|id| id as i32).collect())
    }

    pub fn eos_token_ids(&self) -> &[i32] {
        &self.eos_token_ids
    }

    pub fn vocab_pieces(&self) -> Vec<String> {
        (0..self.model_cfg.vocab_size)
            .map(|id| {
                self.tokenizer
                    .decode(&[id as u32], false)
                    .unwrap_or_default()
            })
            .collect()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let formatted = self.model_cfg.family.format_prompt(text);
        self.encode_raw(formatted.as_ref())
    }

    fn decode_inner(&self, token_ids: &[i32], skip_special: bool) -> Result<String> {
        let ids: Vec<u32> = token_ids
            .iter()
            .filter_map(|&t| u32::try_from(t).ok())
            .collect();
        self.tokenizer.decode(&ids, skip_special)
    }

    pub fn decode(&self, token_ids: &[i32]) -> Result<String> {
        self.decode_inner(token_ids, true)
    }

    pub fn decode_raw(&self, token_ids: &[i32]) -> Result<String> {
        self.decode_inner(token_ids, false)
    }

    pub fn decode_token_with_raw_bytes(&self, token_id: i32) -> (String, Option<Vec<u8>>) {
        if token_id < 0 {
            return (String::new(), None);
        }
        crate::scheduler::decode_token_with_raw_bytes(&self.tokenizer, token_id as u32)
    }

    pub fn stats(&self) -> EngineStats {
        self.shared.snapshot_stats()
    }

    pub fn set_spec_gpu_timing(&self, enabled: bool) {
        self.shared
            .spec_gpu_timing_enabled
            .store(enabled, Ordering::Release);
        if !enabled {
            self.shared.spec_gpu_samples.lock().clear();
        }
    }

    pub fn drain_spec_gpu_timing_samples(&self) -> Vec<SpecGpuTimingSample> {
        std::mem::take(&mut *self.shared.spec_gpu_samples.lock())
    }

    pub fn drain_spec_round_samples(&self) -> Vec<SpecRoundSample> {
        std::mem::take(&mut *self.shared.spec_round_samples.lock())
    }

    pub fn startup(&self) -> &StartupBreakdown {
        &self.startup
    }

    pub fn plan(&self) -> &SM70ExecutionPlan {
        &self.plan
    }

    pub fn model_config(&self) -> &ModelConfig {
        &self.model_cfg
    }

    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub fn served_name(&self) -> String {
        self.config.effective_served_name()
    }

    pub fn radix_digest_info(&self) -> RadixDigestInfo {
        let st = self.stats();
        let fam = self.model_cfg.family;
        RadixDigestInfo {
            worker_id: self.served_name(),
            block_size: self.plan.block_size,
            hash_kind: "token_chain_v1".to_string(),
            l1_blocks: st.kv_blocks_total.saturating_sub(st.kv_blocks_free),
            l2_blocks: st.hicache_l2_blocks,
            hot_hashes: self.shared.radix_digest_hashes.read().clone(),
            uses_shifted_mtp_prefix: fam.uses_shifted_mtp_prefix(Some(&self.plan.accel)),
            lora_prefix_seeds: self.loras.prefix_seeds(),
        }
    }

    pub fn embed_token_sequences(
        &self,
        token_seqs: &[Vec<i32>],
        dimensions: Option<usize>,
    ) -> Result<Vec<(Vec<f32>, usize)>> {
        if self.config.pp_size() > 1 {
            bail!(
                "embeddings_unsupported: pp_size={} does not support native embeddings",
                self.config.pp_size()
            );
        }
        if !self.is_alive() {
            bail!("engine is unavailable");
        }
        if self.is_sleeping() {
            bail!("engine is currently sleeping (GPU weights released)");
        }
        let hidden_size = self.model_cfg.hidden_size.max(1);
        if let Some(dim) = dimensions
            && (dim == 0 || dim > hidden_size)
        {
            bail!("dimensions must be in 1..={hidden_size} (got {dim})");
        }
        let (reply_tx, reply_rx) = std_mpsc::channel();
        self.shared.push_control_cmd(ControlCmd::Embed {
            token_seqs: token_seqs.to_vec(),
            pooling: PoolingStrategy::Mean,
            dimensions,
            reply_tx,
        })?;
        reply_rx
            .recv()
            .context("scheduler coordinator stopped while computing embeddings")?
    }

    pub fn embed_texts(
        &self,
        inputs: &[String],
        dimensions: Option<usize>,
    ) -> Result<Vec<(Vec<f32>, usize)>> {
        let mut token_seqs = Vec::with_capacity(inputs.len());
        for text in inputs {
            token_seqs.push(self.encode(text)?);
        }
        self.embed_token_sequences(&token_seqs, dimensions)
    }

    pub fn is_sleeping(&self) -> bool {
        self.shared.sleeping.load(Ordering::Acquire)
    }

    pub fn is_alive(&self) -> bool {
        !self.shared.coordinator_exited.load(Ordering::Acquire)
            && !self.shared.shutdown.load(Ordering::Acquire)
    }

    /// Monotonic counter incremented on every completed coordinator step, MTP round, or lane chunk.
    pub fn step_progress_counter(&self) -> u64 {
        self.shared.step_counter.load(Ordering::Acquire)
    }

    /// Returns `true` when work is pending/running yet no GPU step has completed for `max_stall`.
    pub fn is_stalled(&self, max_stall: Duration) -> bool {
        self.shared.is_stalled(max_stall)
    }

    pub fn sleep_state(&self) -> SleepState {
        *self.shared.sleep_state.read()
    }

    /// Rejects new incoming submissions immediately, drains active in-flight requests cleanly,
    /// and releases GPU weights, KV cache, and CUDA Graphs across all TP ranks in lockstep.
    pub fn sleep(&self) -> Result<SleepReport> {
        self.sleep_with_timeout(DEFAULT_SLEEP_DRAIN_TIMEOUT)
    }

    pub fn sleep_with_timeout(&self, drain_timeout: Duration) -> Result<SleepReport> {
        let _guard = self.shared.lifecycle_lock.lock();
        if !self.loras.is_empty() {
            bail!("lora_in_use: unload adapters before sleep");
        }
        if self.config.pp_size() > 1 {
            bail!("sleep/wake is only supported in single-node TP mode (pp_size == 1)");
        }
        if !self.is_alive() {
            bail!("engine is unavailable");
        }
        if let SleepState::Sleeping { freed_vram_bytes } = *self.shared.sleep_state.read() {
            let rem = self
                .shared
                .last_remaining_vram_bytes
                .load(Ordering::Acquire);
            return Ok(SleepReport {
                sleeping: true,
                freed_vram_mb: freed_vram_bytes as f64 / BYTES_PER_MIB,
                remaining_vram_mb: rem as f64 / BYTES_PER_MIB,
            });
        }

        self.shared.sleeping.store(true, Ordering::SeqCst);
        let (reply_tx, reply_rx) = std_mpsc::channel();
        if let Err(e) = self.shared.push_control_cmd(ControlCmd::Sleep {
            drain_timeout,
            reply_tx,
        }) {
            self.shared.sleeping.store(false, Ordering::SeqCst);
            return Err(e);
        }

        match reply_rx.recv() {
            Ok(Ok(report)) => Ok(report),
            Ok(Err(e)) => {
                self.shared.sleeping.store(false, Ordering::SeqCst);
                Err(e)
            }
            Err(_) => {
                self.shared.sleeping.store(false, Ordering::SeqCst);
                bail!("scheduler coordinator stopped while entering sleep")
            }
        }
    }

    /// Reloads `.1cw` weights from NVMe pack dir, rebuilds model runners and priority CUDA Graphs
    /// across all TP ranks in lockstep, and resumes serving.
    pub fn wake(&self) -> Result<WakeReport> {
        let _guard = self.shared.lifecycle_lock.lock();
        if self.config.pp_size() > 1 {
            bail!("sleep/wake is only supported in single-node TP mode (pp_size == 1)");
        }
        if !self.is_alive() {
            bail!("engine is unavailable");
        }
        if matches!(*self.shared.sleep_state.read(), SleepState::Awake)
            && !self.shared.sleeping.load(Ordering::Acquire)
        {
            return Ok(WakeReport {
                sleeping: false,
                wake_s: 0.0,
            });
        }

        let (reply_tx, reply_rx) = std_mpsc::channel();
        self.shared
            .push_control_cmd(ControlCmd::Wake { reply_tx })?;

        reply_rx
            .recv()
            .context("scheduler coordinator stopped while waking from sleep")?
    }

    pub fn shutdown(&mut self) {
        shutdown_engine(
            &self.shared,
            self.config.pp_stage(),
            // Shut down cross-cluster PD IB RDMA workers before dropping stage VRAM!
            || self.pd_orchestrator.shutdown_transport(),
            &mut self.coordinator,
            &self.worker_txs,
            &mut self.workers,
        );
    }
}

impl Drop for OnecatEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}
