// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::path::{Path, PathBuf};

use onecat_ops::DeviceInfo;
use onecat_plan::{
    BackendCapabilities, EngineConfig, HostKvFit, HostKvResources, KvCodecKind,
    SchedulerPolicyConfig,
};
use serde_json::json;

use super::super::load_shape::LoadedWeights;
use super::*;
use crate::HostKvPath;
use crate::hostkv_view::{
    HostKvBinding, HostKvViews, KvReadRequest, KvReadView, KvWriteRequest, KvWriteView, lend,
    sync_bindings,
};
use anyhow::bail;

const GIB: u64 = 1 << 30;
/// PLE convolution state of one slot: 4 streams of 2560 channels.
const PLE: usize = 10_240 * 9 * 2;

fn qfn() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForCausalLM"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": {
            "model_type": "qwen4_moe_text", "hidden_size": 2560, "vocab_size": 248320,
            "intermediate_size": 4096, "num_hidden_layers": 48, "full_attention_interval": 4,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "num_experts": 512, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "mtp_num_hidden_layers": 1,
            "max_position_embeddings": 524288, "partial_rotary_factor": 0.25
        }
    }))
    .unwrap()
}

/// A TP4 plan small enough for the RAM of any build host.
fn plan_with(pack: Option<&Path>, mesh: bool, util: f32) -> Result<SM70ExecutionPlan> {
    plan_of(pack, mesh, util, |_| {})
}

fn plan_of(
    pack: Option<&Path>,
    mesh: bool,
    util: f32,
    change: impl FnOnce(&mut EngineConfig),
) -> Result<SM70ExecutionPlan> {
    let hw: Vec<_> = (0..4)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            // NVLink tests need 32 lane SMs beside Main. PCIe keeps the V100 shape.
            sm_count: if mesh { 96 } else { 80 },
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 48 * GIB,
            free_vram_bytes: 47 * GIB,
            nvlink_peers_mask: if mesh { 0xf ^ (1 << id) } else { 0 },
            ecc_uncorrected: 0,
            name: "Synthetic SM70".to_string(),
        })
        .collect();
    let mut config = EngineConfig {
        tp_size: 4,
        max_context: 8192,
        max_concurrency: 4,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        gpu_memory_util: util,
        mtp_steps: if pack.is_some() { 6 } else { 0 },
        pack_dir: pack.map(Path::to_path_buf).unwrap_or_default(),
        ..EngineConfig::default()
    };
    change(&mut config);
    let policy = SchedulerPolicyConfig {
        hostkv_ram_gb: Some(2.0),
        ..Default::default()
    };
    let mut model = qfn();
    model.has_dflash2 = pack.is_some();
    SM70ExecutionPlan::resolve_with_scheduler_config(&config, &hw, &model, true, policy)
}

fn plan(mesh: bool) -> SM70ExecutionPlan {
    plan_with(None, mesh, 0.9).unwrap()
}

fn load(plan: &SM70ExecutionPlan) -> LoadShape {
    load_with(plan, None)
}

fn load_with(plan: &SM70ExecutionPlan, df_meta: Option<Vec<i32>>) -> LoadShape {
    load_index(plan, df_meta, 128)
}

fn load_index(plan: &SM70ExecutionPlan, df_meta: Option<Vec<i32>>, dim: i32) -> LoadShape {
    let resolved = ResolvedLayers {
        layers: Vec::new(),
        num_kv_layers: 12,
        num_gdn_layers: 36,
        has_qsa_indexer: true,
        qsa_indexer_heads: 4,
        qsa_indexer_dim: dim,
    };
    LoadShape::new(
        &qfn(),
        plan,
        LoadedWeights {
            resolved: &resolved,
            native_aux: 0,
            arena_bytes: plan.vram.estimated_weights_bytes as usize,
            use_hc: true,
            df_meta,
            mtp_layers: 0,
        },
    )
}

/// Five layers, eight 128-wide KV heads, six draft steps and a window of 2048 tokens.
fn df_meta() -> Vec<i32> {
    let mut meta = vec![0; 22];
    (meta[0], meta[4], meta[5], meta[6], meta[10]) = (5, 8, 128, 7, 2048);
    meta
}

/// A pack directory with just the header the planner probes.
struct DraftPack(PathBuf);

impl DraftPack {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("onecat_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut tensors = vec![
            json!({"name": "dflash2.config_meta", "offset": 0, "nbytes": 88}),
            json!({"name": "dflash2.fc.weight", "offset": 256, "nbytes": 0}),
            json!({"name": "hyper_connection_mixer.hc_norm.weight"}),
        ];
        tensors.extend((0..12).map(
            |i| json!({"name": format!("layers.{i}.self_attn.indexer.index_qk_proj.weight")}),
        ));
        let manifest =
            serde_json::to_vec(&json!({"arena_bytes": 12 * GIB, "tensors": tensors})).unwrap();
        let mut file = b"1CW00001".to_vec();
        file.extend([1u32, 80].iter().flat_map(|n| n.to_le_bytes()));
        let spans = [80, manifest.len() as u64, 80 + manifest.len() as u64];
        file.extend(spans.iter().flat_map(|n| n.to_le_bytes()));
        file.resize(80, 0);
        file.extend(manifest);
        file.extend(df_meta().iter().flat_map(|n| n.to_le_bytes()));
        std::fs::write(dir.join("rank0.1cw"), file).unwrap();
        Self(dir)
    }
}

impl Drop for DraftPack {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn charge(plan: &SM70ExecutionPlan) -> usize {
    plan.high_capacity.as_ref().unwrap().device_bytes_per_rank as usize
}

fn hostkv(plan: &SM70ExecutionPlan, load: &LoadShape, room: usize) -> Result<HostKvLoad> {
    HostKvLoad::new(plan, 3, load, &StateBytes::new(load, PLE), room)
}

#[test]
fn checkpoint_matches_the_reference_state_size() {
    let plan = plan(true);
    let mut load = load(&plan);
    load.budget.mtp_kv_layers = 1;
    let state = StateBytes::new(&load, PLE);
    // The QFN TP4 payload in the plan's own tests: GDN, 13 raw-key rings, PLE and its context.
    assert_eq!(checkpoint_bytes(&load, &state, None).unwrap(), 29_062_160);
}

#[test]
fn a_block_stored_draft_adds_its_window_to_the_checkpoint() {
    let plan = plan(true);
    let mut load = load(&plan);
    let state = StateBytes::new(&load, PLE);
    let plain = checkpoint_bytes(&load, &state, None).unwrap();
    load.budget.df_kv_per_block = 5 * 8448;
    load.df_steps = 6;
    load.df_meta = Some(df_meta());
    let bytes = |ring| checkpoint_bytes(&load, &state, ring).unwrap() - plain;
    assert_eq!(bytes(None), 128 * 5 * 8448);
    // A ring slot also holds the unaligned end and the uncommitted draft.
    let ring = DraftRing::new(2048, 16, 9, 6);
    assert_eq!(bytes(ring), 130 * 5 * 8448);
}

#[test]
fn room_deducts_each_native_allocation_once() {
    let plan = plan(true);
    let load = load(&plan);
    let state = StateBytes::new(&load, PLE);
    let free = 47 * GIB as usize - load.budget.arena_bytes;
    let room = hostkv_room(&load, &state, 0, free);
    let rope = rope_bytes(&qfn(), &plan, &load);
    assert_eq!(rope, 8192 * 64 * 4);
    assert_eq!(room - hostkv_room(&load, &state, rope, free), rope);

    let native = compute_qwen4_kv_budget(&load.budget);
    let native_free = native.avail_kv_bytes + native.prefix_gdn_budget_bytes;
    let slots = load.usable_gdn_slots + 2;
    assert_eq!(
        native_free - room,
        slots * (12 * 1024 + PLE) + gdn_slot_bytes(&load.budget)
    );
    // The utilization ceiling holds however much is free. Below it, measured memory decides.
    assert_eq!(room, hostkv_room(&load, &state, 0, free + GIB as usize));
    let short = hostkv_room(&load, &state, 0, 8 * GIB as usize);
    let shorter = hostkv_room(&load, &state, 0, 7 * GIB as usize);
    assert_eq!(short - shorter, GIB as usize);
    assert_eq!(hostkv_room(&load, &state, 0, 0), 0);
}

#[test]
fn measurement_agrees_with_preflight_at_its_limit() {
    // The least utilization at which one full-length request still fits.
    let (mut low, mut high) = (0.2f32, 0.9f32);
    for _ in 0..24 {
        let mid = (low + high) / 2.0;
        if plan_with(None, true, mid).is_ok() {
            high = mid;
        } else {
            low = mid;
        }
    }
    let plan = plan_with(None, true, high).unwrap();
    let load = load(&plan);
    let state = StateBytes::new(&load, PLE);
    let rope = rope_bytes(&qfn(), &plan, &load);
    let free = 47 * GIB as usize - load.budget.arena_bytes;
    let room = hostkv_room(&load, &state, rope, free);
    assert!(
        room.abs_diff(charge(&plan)) < 1 << 20,
        "measured {room}, planned {}",
        charge(&plan)
    );
}

#[test]
fn pool_follows_the_plan() {
    for mesh in [true, false] {
        let plan = plan(mesh);
        assert_eq!(plan.prefill_lane.enabled, mesh);
        let budget = plan.high_capacity.as_ref().unwrap();
        let load = load(&plan);
        let host = hostkv(&plan, &load, charge(&plan)).unwrap();
        let s = &host.shape;
        assert_eq!(
            (host.blocks, host.host_pages),
            (budget.blocks, budget.host_pages)
        );
        assert_eq!(
            (s.decode_slots, s.extra_slots, s.lane),
            (budget.decode_slots, budget.extra_slots, mesh)
        );
        assert_eq!((s.main_layers, s.mtp_layers, s.context_pages), (12, 0, 512));
        assert_eq!((s.page_data_bytes, s.page_scale_bytes), (4096, 64));
        assert_eq!((s.dcp_size, s.dcp_rank), (2, 1));
        assert_eq!(host.max_seqs, 4);
        assert!(crate::HostKvPoolLayout::new(*s).is_ok());
    }
}

/// Every buffer of `HostKvDevice` and its contexts, and the index, with the live batch.
fn pool_bytes(host: &HostKvLoad) -> usize {
    let s = &host.shape;
    let pool = crate::HostKvPoolLayout::new(*s).unwrap();
    let layers = s.main_layers + s.mtp_layers;
    let local = host.blocks.div_ceil(s.dcp_size);
    let (data, scale) = pool.buffer_bytes();
    let tags = pool.window(HostKvPath::Main).start - layers;
    let mut buffers = vec![data, data, scale, scale, tags * 16, 8];
    let paths = [
        (HostKvPath::Main, s.main_write_rows),
        (HostKvPath::Lane, s.lane_write_rows),
    ];
    for (path, rows) in &paths[..if s.lane { 2 } else { 1 }] {
        buffers.extend([
            local * 16,
            layers * local * 4,
            layers * 32,
            layers * 12 * size_of::<u64>(),
            (2 * local + pool.window(*path).len()) * 4,
            host.max_seqs * (s.context_pages + 1) * 4,
            layers * rows * 4,
            4096 * 16,
        ]);
    }
    let device: usize = buffers.iter().map(|n| n.next_multiple_of(256)).sum();
    layers * (host.blocks + 1) * 1024 + device
}

#[test]
fn the_plan_charges_every_pool_buffer_once() {
    for mesh in [true, false] {
        let plan = plan(mesh);
        let host = hostkv(&plan, &load(&plan), charge(&plan)).unwrap();
        let s = &host.shape;
        let layers = s.main_layers + s.mtp_layers;
        assert_eq!(charge(&plan), pool_bytes(&host), "mesh {mesh}");

        let layout = plan.high_capacity.as_ref().unwrap().layout().unwrap();
        let ram = layout.host(host.blocks as u64, host.host_pages as u64);
        let layer = host.host_pages * 2 * (s.page_data_bytes + s.page_scale_bytes);
        assert_eq!(
            ram.unwrap().kv,
            (layers * layer.next_multiple_of(4096)) as u64
        );
    }
}

#[test]
fn only_snapshots_use_the_spare_memory_of_a_rank() {
    let plan = plan(true);
    let load = load(&plan);
    let state = StateBytes::new(&load, PLE);
    let tight = hostkv(&plan, &load, charge(&plan)).unwrap();
    assert_eq!(tight.snapshot_slots, 1);
    assert_eq!(tight.snapshot_gdn_bytes, state.gdn);

    let room = charge(&plan) + 2 * GIB as usize;
    let spare = hostkv(&plan, &load, room).unwrap();
    assert!(spare.snapshot_slots > 1);
    // The first snapshot is already part of `room`.
    assert!((spare.snapshot_slots - 1) * state.slot() <= room - charge(&plan));
    assert_eq!(
        (spare.blocks, spare.host_pages, spare.shape),
        (tight.blocks, tight.host_pages, tight.shape)
    );
}

#[test]
fn draft_storage_follows_the_charge_of_the_plan() {
    let pack = DraftPack::new("hostkv_draft_plan");
    for mesh in [false, true] {
        let plan = plan_with(Some(&pack.0), mesh, 0.9).unwrap();
        assert_eq!(plan.prefill_lane.enabled, mesh);
        let load = load_with(&plan, Some(df_meta()));
        assert_eq!((load.df_steps, load.budget.df_kv_per_block), (6, 5 * 8448));
        let room = charge(&plan);
        let tight = hostkv(&plan, &load, room).unwrap();
        let roomy = hostkv(&plan, &load, room + GIB as usize).unwrap();
        assert!(roomy.snapshot_slots > tight.snapshot_slots);
        let blocks = |host: &HostKvLoad| host.ring.map(DraftRing::blocks);
        if mesh {
            // The Lane shares one draft page per native block.
            assert_eq!((blocks(&tight), blocks(&roomy)), (None, None));
            continue;
        }
        // Four drafting rows, eight active slots, the dummy and one snapshot.
        assert_eq!(blocks(&tight), Some(130 * 14 + 1));
        assert_eq!(blocks(&roomy), Some(130 * (13 + roomy.snapshot_slots) + 1));
        let state = StateBytes::new(&load, PLE);
        let slot = state.slot() + 130 * load.budget.df_kv_per_block;
        assert!((roomy.snapshot_slots - 1) * slot <= GIB as usize);
    }
}

#[test]
fn a_plan_that_was_not_fitted_to_this_rank_fails_before_allocation() {
    let mut plan = plan(true);
    let load = load(&plan);
    let room = charge(&plan) - LOAD_DRIFT_BYTES;
    assert!(hostkv(&plan, &load, room).is_ok());
    let err = hostkv(&plan, &load, room - 1).err().unwrap();
    assert!(err.to_string().contains("all loaded ranks"), "{err:#}");

    // Fitting the measured rank makes it load. B is the engine's to change, not the runner's.
    let state = StateBytes::new(&load, PLE);
    let budget = plan.high_capacity.as_ref().unwrap();
    let room = budget.device_bytes_per_rank - (LOAD_DRIFT_BYTES as u64 + 1);
    let checkpoint = checkpoint_bytes(&load, &state, None).unwrap() as u64;
    let host_bytes = budget.host_budget_bytes;
    plan.fit_high_capacity(
        HostKvFit::Load,
        HostKvResources {
            device_bytes: &[2 * room, 2 * room, room, 2 * room],
            host_bytes,
            checkpoint_bytes: checkpoint,
            gpu_slot_bytes: state.slot() as u64,
            layout: None,
            backend_caps: BackendCapabilities::default(),
        },
    )
    .unwrap();
    assert!(hostkv(&plan, &load, room as usize).is_ok());
}

/// The room measured without the Lane is what the runner finds once the Lane is gone.
#[test]
fn dropping_the_lane_frees_its_reserve_and_state_slots() {
    let mut plan = plan(true);
    let main = main_only(&plan);
    let free = 47 * GIB as usize - load(&plan).budget.arena_bytes;
    let measure = |plan: &SM70ExecutionPlan| {
        let load = load(plan);
        let state = StateBytes::new(&load, PLE);
        let rope = rope_bytes(&qfn(), plan, &load);
        (hostkv_room(&load, &state, rope, free), state)
    };
    let ((with_lane, state), (alone, _)) = (measure(&plan), measure(&main));
    let lane = &plan.prefill_lane;
    assert_eq!(
        alone - with_lane,
        lane.estimated_vram_reserve_bytes + lane.max_concurrent_jobs * state.slot()
    );

    let budget = plan.high_capacity.as_ref().unwrap();
    let mut layout = *budget.layout().unwrap();
    layout.shape.lane = false;
    let room = layout.device(budget.blocks as u64, 0).unwrap().total();
    assert!(room < budget.device_bytes_per_rank);
    let (blocks, host_bytes) = (budget.blocks, budget.host_budget_bytes);
    let checkpoint = checkpoint_bytes(&load(&main), &state, None).unwrap() as u64;
    plan.fit_high_capacity(
        HostKvFit::Load,
        HostKvResources {
            device_bytes: &[room; 4],
            host_bytes,
            checkpoint_bytes: checkpoint,
            gpu_slot_bytes: state.slot() as u64,
            layout: Some(layout),
            backend_caps: BackendCapabilities::default(),
        },
    )
    .unwrap();
    let host = hostkv(&plan, &load(&plan), room as usize).unwrap();
    assert!(!host.shape.lane);
    assert_eq!((host.blocks, host.shape.lane_write_rows), (blocks, 0));
}

/// A runner that lost its Lane allocates and saves what the common plan then charges.
#[test]
fn the_fallback_plan_matches_the_draft_ring_and_read_table_of_the_runner() {
    let pack = DraftPack::new("hostkv_lane_fallback");
    // B stays within concurrency, so these two contexts give 4096 and 1024 blocks.
    for (codec, context, ring) in [
        (KvCodecKind::Fp16, 32_768, true),
        (KvCodecKind::Int8PerTokenHead, 32_768, true),
        (KvCodecKind::Tq4Nc, 32_768, true),
        (KvCodecKind::Int8PerTokenHead, 8192, false),
    ] {
        let boot = plan_of(Some(&pack.0), true, 0.9, |config| {
            (config.kv_codec, config.max_context) = (codec, context);
            config.max_concurrency = 2;
        })
        .unwrap();
        assert!(boot.prefill_lane.enabled);
        let checkpoint = |plan: &SM70ExecutionPlan| {
            let load = load_with(plan, Some(df_meta()));
            let budget = plan.high_capacity.as_ref().unwrap();
            let ring = planned_ring(budget, &load, FIRST_SNAPSHOT_SLOTS).unwrap();
            checkpoint_bytes(&load, &StateBytes::new(&load, PLE), ring).unwrap()
        };
        for phase in [HostKvFit::Load, HostKvFit::Wake] {
            let mut plan = boot.clone();
            let resources = HostKvResources {
                device_bytes: &[8 * GIB; 4],
                host_bytes: 2 * GIB,
                checkpoint_bytes: checkpoint(&boot) as u64,
                gpu_slot_bytes: 0,
                layout: None,
                backend_caps: BackendCapabilities::from_bits(BackendCapabilities::KV_TQ4_QSA_D256),
            };
            plan.fit_high_capacity_main_only(phase, resources).unwrap();
            let load = load_with(&plan, Some(df_meta()));
            let host = hostkv(&plan, &load, charge(&plan)).unwrap();
            assert_eq!((host.max_seqs, host.snapshot_slots), (2, 1));
            let budget = plan.high_capacity.as_ref().unwrap();
            assert_eq!(
                budget.checkpoint_bytes,
                checkpoint(&plan),
                "{codec:?} {phase:?}"
            );

            // Two drafting rows, six active states, the dummy and one snapshot.
            assert_eq!(
                host.ring.map(DraftRing::blocks),
                ring.then_some(130 * 10 + 1)
            );
            let pages = host.ring.map_or(host.blocks + 1, DraftRing::blocks);
            let codec = super::super::buffers::effective_df_kv_codec(codec);
            let (kv, ..) = super::super::buffers::df_kv_buffer_layout(pages, 16, 2, 128, codec);
            let tables = if ring {
                (2 * (context / 16 + 1) + plan.prefill_chunk) * 4 + 65_536
            } else {
                0
            };
            let draft = 5 * 2 * kv.next_multiple_of(256) + tables;
            assert_eq!(charge(&plan), pool_bytes(&host) + draft, "{phase:?}");
        }
    }
}

#[test]
fn weights_that_differ_from_the_charge_are_rejected() {
    let plan = plan(true);
    let room = charge(&plan);
    let fails = |change: fn(&mut LoadShape), why: &str| {
        let mut load = load(&plan);
        change(&mut load);
        let err = hostkv(&plan, &load, room).err().unwrap();
        assert!(err.to_string().contains(why), "{err:#}");
    };
    fails(|l| l.budget.num_kv_layers = 11, "loaded weights");
    fails(|l| l.budget.mtp_kv_layers = 1, "loaded weights");
    fails(|l| l.budget.kv_codec = KvCodecKind::Fp16, "loaded weights");
    let narrower = load_index(&plan, None, 64);
    assert_eq!(narrower.budget.qsa_idx_block_bytes, 512);
    let err = hostkv(&plan, &narrower, room).err().unwrap();
    assert!(err.to_string().contains("loaded weights"), "{err:#}");
    fails(|l| l.budget.max_batch = 1 << 20, "decode rows");

    let mut native = plan.clone();
    native.high_capacity = None;
    assert!(hostkv(&native, &load(&plan), room).is_err());
    let mut no_lane = plan.clone();
    no_lane.prefill_lane.enabled = false;
    let err = hostkv(&no_lane, &load(&plan), room).err().unwrap();
    assert!(err.to_string().contains("Prefill Lane"), "{err:#}");
}

#[derive(Default)]
struct Recorder {
    synced: Vec<i32>,
    lent: Vec<bool>,
}

impl HostKvViews for Recorder {
    fn prepare_write(&self, _: &KvWriteRequest, _: OnecatStream) -> Result<KvWriteView> {
        bail!("not used")
    }

    fn after_write(&self, _: &KvWriteRequest, _: OnecatStream) -> Result<()> {
        bail!("not used")
    }

    fn resolve_read(&self, _: &KvReadRequest, _: OnecatStream) -> Result<KvReadView> {
        bail!("not used")
    }

    fn end_segment(&self, _: OnecatStream) -> Result<()> {
        bail!("not used")
    }

    fn sync_bindings(&mut self, updates: &[HostKvBinding], _: OnecatStream) -> Result<()> {
        self.synced.extend(updates.iter().map(|u| u.block));
        Ok(())
    }

    fn lend(&mut self, lending: bool, _: OnecatStream) -> Result<()> {
        self.lent.push(lending);
        Ok(())
    }
}

#[test]
fn updates_reach_the_views_and_never_vanish_on_native_kv() {
    let stream = OnecatStream::default();
    let update = [HostKvBinding {
        block: 7,
        page: 3,
        generation: 1,
    }];
    let mut views = Recorder::default();
    sync_bindings(Some(&mut views), &update, stream).unwrap();
    lend(Some(&mut views), true, stream).unwrap();
    lend(Some(&mut views), false, stream).unwrap();
    assert_eq!((views.synced, views.lent), (vec![7], vec![true, false]));

    sync_bindings(None, &[], stream).unwrap();
    assert!(sync_bindings(None, &update, stream).is_err());
    lend(None, false, stream).unwrap();
    assert!(lend(None, true, stream).is_err());
}

#[test]
fn fitted_checkpoint_sources_survive_small_driver_allocations() {
    let mut plan = plan_of(None, true, 0.9, |c| c.max_context = 32_768).unwrap();
    let state = StateBytes::new(&load(&plan), PLE);
    let room = (charge(&plan) + 3 * state.slot()) as u64;
    let host_bytes = plan.high_capacity.as_ref().unwrap().host_budget_bytes;
    // The custom ratio admits four sources at fit time, but only three after a 2 MiB drop.
    let tight = (4 * state.slot()) as f32 / (room as usize + state.slot() - (1 << 20)) as f32;
    assert!((0.05..0.25).contains(&tight));
    for ratio in [0.5, tight] {
        plan.scheduler.prefix_state_vram_ratio = ratio;
        let load = load(&plan);
        for phase in [HostKvFit::Load, HostKvFit::Wake] {
            plan.fit_high_capacity(
                phase,
                HostKvResources {
                    device_bytes: &[room; 4],
                    host_bytes,
                    checkpoint_bytes: checkpoint_bytes(&load, &state, None).unwrap() as u64,
                    gpu_slot_bytes: state.slot() as u64,
                    layout: None,
                    backend_caps: BackendCapabilities::default(),
                },
            )
            .unwrap();
            let reserved = plan
                .high_capacity
                .as_ref()
                .unwrap()
                .extra_snapshot_bytes_per_rank as usize;
            assert_eq!(plan.prefix_state.l1_gpu_slots, 4);
            assert_eq!(reserved, 3 * state.slot());
            let fitted = charge(&plan) + reserved;
            assert_eq!(room as usize, fitted);
            for drift in [0, 2 << 20, LOAD_DRIFT_BYTES] {
                let host = hostkv(&plan, &load, fitted - drift).unwrap();
                let expected = if ratio == tight && drift != 0 { 3 } else { 4 };
                assert_eq!(
                    host.snapshot_slots, expected,
                    "drift {drift}, ratio {ratio}"
                );
                assert_eq!(host.snapshot_gdn_bytes, expected * state.gdn);
                assert_eq!(pool_bytes(&host), charge(&plan));
            }
            let reduced = hostkv(&plan, &load, fitted - LOAD_DRIFT_BYTES - 1).unwrap();
            assert!(reduced.snapshot_slots < 4);
        }
    }
}
