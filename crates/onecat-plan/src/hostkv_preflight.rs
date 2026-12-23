// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Adapt native Qwen4 geometry, launch shapes and non-KV allocations to Layout.

use anyhow::{Context, Result, bail, ensure};
use onecat_hostkv::layout::{
    DFlash2, Draft, DraftContext, Geometry, IndexBytes, Layout, Limits, MetaBytes, PageBytes, Shape,
};
use onecat_ops::DeviceInfo;

use crate::accel::OnecwPackProbe;
use crate::high_capacity::{MainLayouts, native_blocks};
use crate::lane_policy::LanePolicy;
use crate::qwen4_budget::{Qwen4Base, estimate_qwen4_base};
use crate::vram_budget::{AUTO_CONCURRENCY_TIERS, BudgetResolution, MIB, gdn_slot_bytes_per_rank};
use crate::{
    EngineConfig, HostKvBudget, KvCodecKind, LayerKind, ModelConfig, ModelFamily,
    SchedulerPolicyConfig, SpecAccelPolicy, VramBudget,
};

const PAGE_TOKENS: u64 = 16;
const QSA_TOPK_PAGES: u64 = 129;
const MAX_CONTEXT: usize = 1 << 20;
const FIRST_GPU_SNAPSHOT_SLOTS: usize = 1;
const QSA_RAW_K_BYTES: u64 = 4 * 128 * 2;

pub(crate) fn context(config: &EngineConfig, model: &ModelConfig) -> usize {
    match (config.max_context, model.max_position_embeddings) {
        (0, 0) => 32_768,
        (0, native) => native,
        (explicit, _) => explicit,
    }
}

fn page_bytes(codec: KvCodecKind, heads: usize, dim: usize) -> Result<PageBytes> {
    let rows = PAGE_TOKENS * heads as u64;
    let samples = rows
        .checked_mul(dim as u64)
        .context("Host KV page geometry overflow")?;
    let data = samples
        .checked_mul(codec.bytes_per_elem_x2() as u64)
        .context("Host KV page geometry overflow")?
        / 2;
    let scale = if codec.has_scales() { rows * 4 } else { 0 };
    Ok(PageBytes::new(PAGE_TOKENS, data, scale)?)
}

#[derive(Clone, Copy)]
struct DraftPlan {
    draft: Draft,
    /// DFlash2 needs an actual sliding window even with per-block draft storage,
    /// so a saved endpoint includes all draft pages needed after a recall.
    df_window: u64,
    df_head_dim: usize,
}

impl DraftPlan {
    fn resolve(
        config: &EngineConfig,
        model: &ModelConfig,
        pack: Option<OnecwPackProbe>,
        spec: (SpecAccelPolicy, usize),
    ) -> Result<Self> {
        let mut out = Self {
            draft: Draft::None,
            df_window: 0,
            df_head_dim: 0,
        };
        if spec.1 == 0 {
            return Ok(out);
        }
        out.draft = match spec.0 {
            SpecAccelPolicy::MtpAutoregressive => {
                let layers = pack.map_or(model.mtp_num_hidden_layers.max(1), |p| p.mtp_kv_layers);
                // Native prompt seeding and post-verify sync only write layer 0.
                // Multiple draft steps reuse that layer, not multiple history pools.
                ensure!(
                    layers == 1 && pack.is_none_or(|p| p.mtp_qsa_layers == 1),
                    "Host KV requires a single indexed native MTP layer"
                );
                Draft::Mtp {
                    layers: layers as u64,
                    steps: spec.1.min(5) as u64,
                }
            }
            SpecAccelPolicy::DFlash2Parallel => {
                let df = pack
                    .map(|p| p.dflash2())
                    .or(model.external_dflash2)
                    .context("Host KV DFlash2 requires draft geometry from a pack or its source")?;
                let (layers, heads, dim) = df
                    .kv
                    .context("Host KV DFlash2 is missing the draft KV geometry")?;
                let steps = spec.1.min(
                    df.max_steps
                        .context("Host KV DFlash2 is missing the draft width")?,
                );
                let window = df.sliding_window.filter(|&w| w > 0).context(
                    "Host KV DFlash2 snapshot restore requires a positive sliding window",
                )?;
                ensure!(
                    (heads >= config.tp_size && heads.is_multiple_of(config.tp_size))
                        || (heads < config.tp_size && config.tp_size.is_multiple_of(heads)),
                    "Host KV DFlash2 KV heads ({heads}) cannot be distributed across TP{}",
                    config.tp_size
                );
                // The Qwen4 DFlash2 backend uses INT8 when the target uses TQ4-NC.
                let codec = if config.kv_codec == KvCodecKind::Tq4Nc {
                    KvCodecKind::Int8PerTokenHead
                } else {
                    config.kv_codec
                };
                out.df_window = window as u64;
                out.df_head_dim = dim;
                Draft::DFlash2(DFlash2 {
                    steps: steps as u64,
                    layers: layers as u64,
                    page: page_bytes(codec, (heads / config.tp_size).max(1), dim)?,
                    context: DraftContext::Blocks,
                    extra_bytes: 0,
                })
            }
            other => bail!("Host KV does not support the selected drafter ({other:?})"),
        };
        Ok(out)
    }

    /// Draft storage of Main alone, and what one of its slots adds to the window in a
    /// checkpoint. Call after `reserve_lane`: the states of a Lane need no draft slot here.
    fn ring(self, base: &Qwen4Base, context_pages: u64, write_rows: u64) -> Option<(Draft, u64)> {
        let Draft::DFlash2(mut df) = self.draft else {
            return None;
        };
        let lane_slots = if base.lane.enabled {
            base.lane.max_concurrent_jobs
        } else {
            0
        };
        let states = base.phys_gdn_slots.saturating_sub(lane_slots);
        let slots = (base.spec_max_batch + states + 1 + FIRST_GPU_SNAPSHOT_SLOTS) as u64;
        df.context = DraftContext::Ring {
            window_tokens: self.df_window,
            slots,
        };
        // Additional native draft ring table and row remap, not KV or graph.
        df.extra_bytes =
            (base.spec_max_batch as u64 * (context_pages + 1) + write_rows) * 4 + 65_536;
        let slot_bytes = (df.pages(0) - 1) / slots * df.layers * df.page.total();
        let wider = slot_bytes.saturating_sub(self.window_bytes());
        Some((Draft::DFlash2(df), wider))
    }

    /// Draft pages of a checkpoint if every block has one.
    fn window_bytes(self) -> u64 {
        let Draft::DFlash2(df) = self.draft else {
            return 0;
        };
        (self.df_window - 1).div_ceil(PAGE_TOKENS) * df.layers * df.page.total()
    }
}

/// Largest batch of the Prefill Lane runner.
const LANE_SEQS: usize = 4;

/// Both paths size their read table for the larger batch of the two.
fn read_seqs(batch: usize, lane: bool) -> u64 {
    batch.max(if lane { LANE_SEQS } else { 1 }) as u64
}

/// Element sizes of the buffers the device pool allocates. Layout multiplies
/// them. Page selection, activations and graphs are native and in Qwen4Base.
pub(crate) fn meta() -> MetaBytes {
    MetaBytes {
        slot_tag: 16,
        table_entry: 4,
        binding: 16,
        layer_state: 8 * 4,
        layer_counters: 12 * 8,
        bind_staging: 4096 * 16,         // one batch of bindings
        device_fixed: 2 * 4,             // slot boundary of main and MTP layers
        host_per_page: 64,               // page counts, free lists, bindings, save candidates
        host_fixed: 2 * MIB + 64 * 1024, // compaction staging + fixed manager objects
        device_align: 256,
        host_align: 4096,
    }
}

pub(crate) struct HighCapacityInputs<'a> {
    pub(crate) config: &'a EngineConfig,
    pub(crate) model: &'a ModelConfig,
    pub(crate) scheduler: &'a SchedulerPolicyConfig,
    pub(crate) devices: &'a [&'a DeviceInfo],
    pub(crate) lane_policy: LanePolicy,
    pub(crate) spec: (SpecAccelPolicy, usize),
    pub(crate) dcp_size: usize,
    pub(crate) total_vram: u64,
    pub(crate) free_vram: u64,
    pub(crate) pack: Option<OnecwPackProbe>,
}

impl HighCapacityInputs<'_> {
    pub(crate) fn resolve(
        &self,
        probe_host: impl FnOnce() -> Result<u64>,
    ) -> Result<(BudgetResolution, HostKvBudget, usize)> {
        self.admit()?;
        let draft = DraftPlan::resolve(self.config, self.model, self.pack, self.spec)?;
        let host = probe_host()?;
        // Without a manifest, don't estimate a vision tower the loader won't load.
        self.with_budget(host, draft, crate::vision_switch::vision_switched_on())
    }

    fn admit(&self) -> Result<()> {
        let (cfg, model) = (self.config, self.model);
        ensure!(
            cfg.hicache_cpu_gb == 0.0,
            "--hostkv-ram-gb conflicts with positive --hicache-gb"
        );
        ensure!(
            cfg.enable_prefix_cache,
            "Host KV needs native prefix checkpoints (enable prefix caching)"
        );
        ensure!(
            cfg.pp_size == 1
                && !self.scheduler.pd_role.is_disaggregated()
                && model.family == ModelFamily::Qwen4Moe,
            "Host KV requires colocated PP1 Qwen4 with all attention layers using QSA"
        );
        ensure!(
            matches!((cfg.tp_size, self.dcp_size), (2, 1) | (4, 2)),
            "Host KV requires TP2/DCP1 or TP4/DCP2 (got TP{}/DCP{})",
            cfg.tp_size,
            self.dcp_size
        );
        ensure!(
            model.num_key_value_heads == 2
                && model.head_dim == 256
                && cfg.block_size == PAGE_TOKENS as usize,
            "Host KV requires two KV heads, head_dim 256 and block size 16"
        );
        ensure!(
            self.devices
                .iter()
                .all(|gpu| (gpu.sm_major, gpu.sm_minor) == (7, 0)),
            "Host KV requires SM70 on all selected devices"
        );
        ensure!(
            matches!(
                cfg.kv_codec,
                KvCodecKind::Fp16
                    | KvCodecKind::Int8PerTokenHead
                    | KvCodecKind::Fp8E4m3
                    | KvCodecKind::Tq4Nc
            ),
            "Host KV does not support {}",
            cfg.kv_codec.as_str()
        );
        let kv_layers = model.num_kv_layers();
        let qsa = self.pack.map_or_else(
            || match model.qsa_indexer {
                // Source packs can use the full_attention spelling for QSA.
                // The loader verifies each layer against the actual tensors.
                crate::QsaIndexer::Present { .. } => kv_layers,
                crate::QsaIndexer::Absent => 0,
                crate::QsaIndexer::Unknown => model
                    .layer_types
                    .iter()
                    .filter(|&&k| k == LayerKind::QsaAttention)
                    .count(),
            },
            |p| p.main_qsa_layers,
        );
        ensure!(
            kv_layers > 0 && qsa == kv_layers && model.num_gdn_layers() > 0,
            "Host KV requires a QSA index on every attention layer and native GDN state (QSA {qsa}, KV {kv_layers})"
        );
        let l = context(cfg, model);
        ensure!(
            (1..=MAX_CONTEXT).contains(&l),
            "Host KV context {l} exceeds the supported range 1..={MAX_CONTEXT}"
        );
        ensure!(
            cfg.max_concurrency <= 4096 && cfg.prefill_chunk <= (1 << 24),
            "Host KV execution dimensions exceed the supported batch or write capacity"
        );
        Ok(())
    }

    fn with_budget(
        &self,
        host: u64,
        draft: DraftPlan,
        estimate_vision: bool,
    ) -> Result<(BudgetResolution, HostKvBudget, usize)> {
        let cfg = self.config;
        let l = context(cfg, self.model);
        let tiers = if cfg.max_concurrency == 0 {
            &AUTO_CONCURRENCY_TIERS[..]
        } else {
            std::slice::from_ref(&cfg.max_concurrency)
        };
        let mut last = None;
        for &c in tiers {
            match self.candidate(c, l, host, draft, estimate_vision) {
                Ok((budget, fit)) => {
                    tracing::info!(concurrency = c, context = l, blocks = fit.blocks, full_context_seqs = fit.full_context_seqs,
                        host_budget_bytes = fit.host_budget_bytes, host_pages_per_rank = fit.host_pages, snapshot_bytes_per_rank = fit.snapshot_bytes,
                        decode_slots = fit.decode_slots, extra_slots = fit.extra_slots, limit = ?fit.limit, "planned high-capacity Host KV");
                    return Ok((budget, fit, l));
                }
                Err(e) => last = Some(anyhow::anyhow!("Host KV C={c}, L={l}: {e:#}")),
            }
        }
        Err(last.context("no Host KV concurrency tier")?)
    }

    fn candidate(
        &self,
        c: usize,
        l: usize,
        host_budget: u64,
        draft: DraftPlan,
        estimate_vision: bool,
    ) -> Result<(BudgetResolution, HostKvBudget)> {
        let cfg = EngineConfig {
            max_concurrency: c,
            max_context: l,
            ..self.config.clone()
        };
        let chunk = cfg.prefill_chunk.max(1);
        let mut base = estimate_qwen4_base(
            &cfg,
            self.model,
            self.devices[0],
            self.lane_policy,
            (self.spec.0, draft.draft.steps() as usize),
            self.dcp_size,
            chunk,
            self.total_vram,
            self.free_vram,
            self.pack,
            estimate_vision,
            self.config.max_concurrency == 0,
        );
        // An explicit compact-Lane request keeps its existing eligibility and
        // fit behavior. Otherwise, try both placements at this C before lowering it.
        if base.lane.enabled && !self.scheduler.compact_prefill_lane {
            match self.fit_candidate(&cfg, host_budget, draft, base.clone().reserve_lane()) {
                Ok(fit) => return Ok(fit),
                Err(e) => base
                    .lane
                    .disable(format!("Host KV capacity with Lane at C={c}: {e:#}")),
            }
        }
        self.fit_candidate(&cfg, host_budget, draft, base.reserve_lane())
    }

    fn fit_candidate(
        &self,
        cfg: &EngineConfig,
        host_budget: u64,
        draft: DraftPlan,
        base: Qwen4Base,
    ) -> Result<(BudgetResolution, HostKvBudget)> {
        let c = cfg.max_concurrency;
        let l = cfg.max_context;
        let chunk = cfg.prefill_chunk.max(1);
        let k1 = draft.draft.steps() + 1;
        // Graph capture is optional and may leave no shared verification buckets.
        // Eager decode can reach C rows; eager verify can reach spec_max_batch x (K+1).
        // Cover both even when the largest planned graph bucket is smaller than C.
        let decode_seqs = (base.spec_max_batch as u64).max((c as u64).div_ceil(k1));
        let step_rows = (chunk as u64).max(decode_seqs * k1);
        let shape = Shape {
            context: l as u64,
            decode_seqs,
            topk_pages: QSA_TOPK_PAGES,
            lane: base.lane.enabled,
            read_seqs: read_seqs(base.max_batch, base.lane.enabled),
            main_write_rows: step_rows,
            lane_write_rows: if base.lane.enabled {
                base.lane.chunk_full.max(base.lane.chunk_restricted) as u64
            } else {
                0
            },
        };
        let w = shape.context.div_ceil(PAGE_TOKENS);
        let geometry = Geometry {
            tp: cfg.tp_size as u64,
            main_layers: self.model.num_kv_layers() as u64,
            draft: draft.draft,
            page: page_bytes(cfg.kv_codec, 1, 256)?,
            index: IndexBytes(self.scheduler.qsa_index.block_bytes(
                cfg.tp_size,
                cfg.block_size,
                crate::QSA_INDEX_DIM,
            ) as u64),
        };
        // Active state pools and the first GPU snapshot are distinct from a RAM
        // snapshot. The raw-K rings cover each native main and MTP QSA layer.
        let raw_k = geometry.layers() * QSA_RAW_K_BYTES;
        let ple_conv = if self
            .pack
            .map_or(self.model.num_experts >= 512, |p| p.has_ple)
        {
            (self.model.hidden_size as u64) * 4 * 9 * 2
        } else {
            0
        };
        let logical_slots = (base.max_batch
            + 4
            + 1
            + FIRST_GPU_SNAPSHOT_SLOTS
            + if base.lane.enabled {
                base.lane.max_concurrent_jobs
            } else {
                0
            }) as u64
            + base.spec_max_batch as u64 * k1;
        let gdn_slot = gdn_slot_bytes_per_rank(self.model, cfg.tp_size);
        let gdn_extra =
            (raw_k + ple_conv) * logical_slots + gdn_slot * FIRST_GPU_SNAPSHOT_SLOTS as u64;
        let rope = (l.max(1024) as u64) * ((self.model.rotary_dim + draft.df_head_dim) as u64) * 4;
        let checkpoint =
            gdn_slot + raw_k + ple_conv + if ple_conv > 0 { 16 } else { 0 } + draft.window_bytes();
        let main_shape = Shape {
            lane: false,
            read_seqs: read_seqs(base.max_batch, false),
            ..shape
        };
        let main = MainLayouts {
            per_block: Layout::new(geometry, main_shape, meta())?,
            ring: draft.ring(&base, w, step_rows).and_then(|(draft, wider)| {
                let geometry = Geometry { draft, ..geometry };
                Some((Layout::new(geometry, main_shape, meta()).ok()?, wider))
            }),
        };
        let limits = |layout: Layout| Limits {
            device_avail: base.free_bytes.saturating_sub(gdn_extra + rope),
            host_budget,
            native_blocks: native_blocks(&layout),
            max_requests: c as u64,
        };
        let fit_layout = |layout: Layout, wider: u64| {
            HostKvBudget::fit(layout, limits(layout), checkpoint + wider, None)
        };
        let mut fit = if base.lane.enabled {
            let mut fit = fit_layout(Layout::new(geometry, shape, meta())?, 0)?;
            fit.main_only = Some(main);
            fit
        } else {
            main.fit(fit_layout, |fit| fit.blocks)?
        };
        let layout = *fit.layout().context("Host KV plan has no layout")?;
        let prefix_gdn_slots_est = fit.reserve_batch(
            &layout,
            limits(layout),
            gdn_slot + raw_k + ple_conv,
            self.scheduler.prefix_state_vram_ratio,
        )?;
        let mut vram = VramBudget {
            total_vram_bytes: self.total_vram,
            usable_vram_bytes: base.usable_vram_bytes,
            estimated_weights_bytes: base.estimated_weights_bytes,
            activation_workspace_bytes: base.activation_bytes + rope,
            gdn_state_bytes: base.gdn_bytes + gdn_extra,
            kv_cache_bytes: 0,
            kv_block_bytes: 0,
            num_kv_blocks: 0,
            kv_capacity_tokens: 0,
        };
        fit.update_vram(&mut vram, &layout);
        Ok((
            BudgetResolution {
                max_concurrency: c,
                prefill_chunk: chunk,
                vram,
                prefill_lane: base.lane,
                prefix_gdn_slots_est,
                auto_concurrency: self.config.max_concurrency == 0,
            },
            fit,
        ))
    }
}

#[cfg(test)]
#[path = "hostkv_preflight_tests.rs"]
mod tests;
