// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

// QFN / V100-32GB planning case with a packed arena size, not a GPU run.
fn qfn_review_shape() -> ModelConfig {
    let mut model = qfn();
    model.architecture = "Qwen4ExpForConditionalGeneration".to_string();
    model.max_position_embeddings = 262_144;
    model.num_attention_heads = 24;
    model.linear_num_value_heads = 48;
    model.num_experts_per_tok = 10;
    model.moe_intermediate_size = 640;
    model.shared_expert_intermediate_size = 640;
    model
}

#[test]
fn retries_optional_lane_at_the_same_tier_on_the_same_mesh() {
    let mut model = qfn_review_shape();
    model.has_dflash2 = true;
    let cfg = EngineConfig {
        max_concurrency: 0,
        max_context: 524_288,
        kv_codec: KvCodecKind::Fp16,
        ..config(4)
    };
    let hw = test_devices(4, true);
    let devices: Vec<_> = hw.iter().collect();
    let pack = OnecwPackProbe {
        arena_bytes: 22_838_847_744,
        main_qsa_layers: 12,
        qsa_indexer: crate::QsaIndexer::Present {
            rows: 640,
            dim: 128,
        },
        use_hc: true,
        has_ple: true,
        has_raw_nvfp4_moe: true,
        df_kv_geom: Some((5, 8, 128)),
        df_sliding_window: Some(2048),
        df_max_steps: Some(7),
        ..Default::default()
    };
    let input = HighCapacityInputs {
        config: &cfg,
        model: &model,
        scheduler: &SchedulerPolicyConfig::default(),
        devices: &devices,
        lane_policy: LanePolicy {
            enabled: true,
            pcie_lane: false,
            nvlink_full_mesh: true,
            compact: false,
        },
        spec: (SpecAccelPolicy::DFlash2Parallel, 7),
        dcp_size: 2,
        total_vram: 34_069_626_880,
        free_vram: 33_600_000_000,
        pack: Some(pack),
    };
    let host = 144 * GIB;
    let (single, fit, l) = input.resolve(|| Ok(host)).unwrap();
    assert_eq!((single.max_concurrency, l), (8, 524_288));
    assert!(!single.prefill_lane.enabled);
    assert_eq!(single.prefill_lane.estimated_vram_reserve_bytes, 0);
    assert!(
        single
            .prefill_lane
            .summary_line()
            .contains("capacity with Lane")
    );
    assert_eq!(
        (fit.lane_window, fit.lane_write_rows, fit.extra_slots),
        (0, 0, 0)
    );
    assert_eq!((fit.blocks, fit.full_context_seqs), (169_634, 5));
    assert_eq!(fit.decode_slots, 8 * 8 * 129);
    let Draft::DFlash2(df) = fit.layout().unwrap().geometry.draft else {
        panic!("missing DFlash2");
    };
    // All four Lane GDN slots must be gone from the draft ring's dimensions too.
    assert_eq!(
        df.context,
        DraftContext::Ring {
            window_tokens: 2048,
            slots: 22
        }
    );
    assert_eq!(df.pages(0), 2861);

    let explicit = EngineConfig {
        max_concurrency: 8,
        ..cfg.clone()
    };
    let explicit_input = HighCapacityInputs {
        config: &explicit,
        ..input
    };
    let (fixed, fixed_fit, _) = explicit_input.resolve(|| Ok(host)).unwrap();
    assert_eq!(fixed.max_concurrency, 8);
    assert_eq!(fixed_fit.device_bytes_per_rank, fit.device_bytes_per_rank);
    let compact_policy = SchedulerPolicyConfig {
        compact_prefill_lane: true,
        ..Default::default()
    };
    let compact = HighCapacityInputs {
        scheduler: &compact_policy,
        lane_policy: LanePolicy {
            enabled: true,
            pcie_lane: false,
            compact: true,
            ..input.lane_policy
        },
        ..explicit_input
    };
    let err = compact.resolve(|| Ok(host)).err().unwrap();
    assert!(err.to_string().starts_with("Host KV C=8, L=524288:"));

    // Find the first byte budget at which the Lane candidate fits. No spare E
    // is needed, and the default policy must not pick the roomier single stream.
    let draft = DraftPlan::resolve(&explicit, &model, input.pack, input.spec).unwrap();
    let base_at = |arena_bytes| {
        estimate_qwen4_base(
            &explicit,
            &model,
            devices[0],
            input.lane_policy,
            input.spec,
            input.dcp_size,
            explicit.prefill_chunk,
            input.total_vram,
            input.free_vram,
            Some(OnecwPackProbe {
                arena_bytes,
                ..pack
            }),
            true,
            false,
        )
    };
    let mut low = 16 * GIB;
    let mut high = pack.arena_bytes;
    while low < high {
        let mid = (low + high).div_ceil(2);
        let base = base_at(mid);
        if base.lane.enabled
            && input
                .fit_candidate(&explicit, host, draft, base.reserve_lane())
                .is_ok()
        {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    let roomy = HighCapacityInputs {
        pack: Some(OnecwPackProbe {
            arena_bytes: low,
            ..pack
        }),
        ..explicit_input
    };
    let (with_lane, fit, _) = roomy.resolve(|| Ok(host)).unwrap();
    assert!(with_lane.prefill_lane.enabled);
    assert_eq!(
        (fit.blocks, fit.extra_slots, fit.lane_window),
        (32_768, 0, 32_768)
    );
    assert_eq!(
        with_lane.vram.activation_workspace_bytes - single.vram.activation_workspace_bytes,
        with_lane.prefill_lane.estimated_vram_reserve_bytes as u64
    );
    let gdn = gdn_slot_bytes_per_rank(&model, cfg.tp_size);
    let raw_k = 12 * QSA_RAW_K_BYTES;
    let ple = model.hidden_size as u64 * 4 * 9 * 2;
    assert_eq!(
        with_lane.vram.gdn_state_bytes - single.vram.gdn_state_bytes,
        4 * (gdn + raw_k + ple)
    );
    assert!(matches!(
        fit.layout().unwrap().geometry.draft,
        Draft::DFlash2(DFlash2 {
            context: DraftContext::Blocks,
            ..
        })
    ));
}

fn qfn_mtp_pack() -> OnecwPackProbe {
    OnecwPackProbe {
        arena_bytes: 23_821_057_280,
        main_qsa_layers: 12,
        qsa_indexer: crate::QsaIndexer::Present {
            rows: 640,
            dim: 128,
        },
        use_hc: true,
        has_ple: true,
        has_raw_nvfp4_moe: true,
        mtp_qsa_layers: 1,
        mtp_kv_layers: 1,
        ..Default::default()
    }
}

#[test]
fn auto_concurrency_reserves_post_load_memory_before_picking_a_tier() {
    let model = qfn_review_shape();
    let cfg = EngineConfig {
        max_concurrency: 0,
        gpu_memory_util: 0.956,
        prefill_chunk: 4096,
        kv_codec: KvCodecKind::Fp16,
        mtp_steps: 4,
        ..config(4)
    };
    let hw = test_devices(4, false);
    let mut input = HighCapacityInputs {
        config: &cfg,
        model: &model,
        scheduler: &SchedulerPolicyConfig::default(),
        devices: &hw.iter().collect::<Vec<_>>(),
        lane_policy: LanePolicy {
            enabled: true,
            pcie_lane: false,
            nvlink_full_mesh: false,
            compact: false,
        },
        spec: (SpecAccelPolicy::MtpAutoregressive, 4),
        dcp_size: 2,
        total_vram: 34_072_559_616,
        free_vram: 33_745_534_976,
        pack: Some(qfn_mtp_pack()),
    };
    let (plan, fit, l) = input.resolve(|| Ok(96 * GIB)).unwrap();
    assert_eq!((plan.max_concurrency, l), (16, 262_144));
    assert!(fit.blocks >= 16_384);
    // Deduct the decode packs and post-load reserve once. A second
    // deduction still fits the same tier, so the tier alone is insufficient.
    assert_eq!(plan.vram.usable_vram_bytes, 31_941_459_968);

    let mut explicit = cfg.clone();
    explicit.max_concurrency = 32;
    input.config = &explicit;
    let (fixed, ..) = input.resolve(|| Ok(96 * GIB)).unwrap();
    assert_eq!(fixed.max_concurrency, 32);
    assert_eq!(fixed.vram.usable_vram_bytes, 32_573_365_985);
}

/// QFN INT8, native MTP and 16 x 512Ki on four V100-32GB without NVLink.
#[test]
fn pcie_lane_shares_the_plan_and_returns_its_blocks_only_before_allocation() {
    let model = qfn_review_shape();
    let cfg = EngineConfig {
        max_context: 524_288,
        ..config(4)
    };
    let hw = test_devices(4, false);
    let devices: Vec<_> = hw.iter().collect();
    let pack = qfn_mtp_pack();
    let policy = SchedulerPolicyConfig {
        pcie_prefill_lane: true,
        ..Default::default()
    };
    let input = HighCapacityInputs {
        config: &cfg,
        model: &model,
        scheduler: &policy,
        devices: &devices,
        lane_policy: LanePolicy {
            enabled: true,
            pcie_lane: true,
            nvlink_full_mesh: false,
            compact: true,
        },
        spec: (SpecAccelPolicy::MtpAutoregressive, 5),
        dcp_size: 2,
        total_vram: 34_069_626_880,
        free_vram: 33_600_000_000,
        pack: Some(pack),
    };
    let host = 144 * GIB;
    let (with_lane, lane_fit, _) = input.resolve(|| Ok(host)).unwrap();
    let lane = &with_lane.prefill_lane;
    assert!(lane.enabled);
    assert_eq!((lane.chunk_full, lane.chunk_restricted), (1024, 512));
    assert_eq!(
        (lane_fit.lane_window, lane_fit.lane_write_rows),
        (32_768, 1024)
    );
    let alone = HighCapacityInputs {
        lane_policy: LanePolicy {
            enabled: true,
            pcie_lane: false,
            compact: false,
            ..input.lane_policy
        },
        ..input
    };
    let (_, main_fit, _) = alone.resolve(|| Ok(host)).unwrap();
    assert_eq!((lane_fit.blocks, lane_fit.full_context_seqs), (91_148, 2));
    assert_eq!((main_fit.blocks, main_fit.full_context_seqs), (154_063, 4));

    // The Lane is lost while loading. Main then gets what it would have been planned with.
    let main_layout = *main_fit.layout().unwrap();
    let fit = |old: &HostKvBudget, layout: Layout, phase| {
        let limits = Limits {
            device_avail: main_fit.device_bytes_per_rank,
            host_budget: host,
            native_blocks: native_blocks(&layout),
            max_requests: 16,
        };
        let checkpoint = old.checkpoint_bytes as u64;
        HostKvBudget::fit(layout, limits, checkpoint, Some((old, phase))).unwrap()
    };
    let loaded = fit(&lane_fit, main_layout, HostKvFit::Load);
    assert_eq!(loaded.blocks, main_fit.blocks);
    assert_eq!((loaded.extra_slots, loaded.limit), (0, main_fit.limit));
    // Once committed, more room changes nothing, with or without the Lane.
    for phase in [HostKvFit::Wake, HostKvFit::Verify] {
        let kept = fit(&lane_fit, main_layout, phase);
        assert_eq!(kept.blocks, lane_fit.blocks, "{phase:?}");
    }
    let lane_layout = *lane_fit.layout().unwrap();
    let kept = fit(&lane_fit, lane_layout, HostKvFit::Load);
    assert_eq!(kept.blocks, lane_fit.blocks);

    // Weights that leave no room for the Lane plan Main alone at the same concurrency.
    let mut tight = input;
    let (mut low, mut high) = (pack.arena_bytes, 28 * GIB);
    while high - low > 1 {
        let mid = (low + high) / 2;
        tight.pack = Some(OnecwPackProbe {
            arena_bytes: mid,
            ..pack
        });
        let plan = tight.resolve(|| Ok(host));
        if plan.is_ok_and(|(plan, ..)| plan.prefill_lane.enabled) {
            low = mid;
        } else {
            high = mid;
        }
    }
    tight.pack = Some(OnecwPackProbe {
        arena_bytes: high,
        ..pack
    });
    let (single, fit, _) = tight.resolve(|| Ok(host)).unwrap();
    assert_eq!(single.max_concurrency, 16);
    assert!(!single.prefill_lane.enabled && fit.blocks >= 32_768);
    assert_eq!(fit.lane_window, 0);
}

#[test]
fn no_pack_weight_estimate_counts_vision_only_when_loaded() {
    let model = qfn_review_shape();
    let cfg = EngineConfig {
        max_context: 524_288,
        kv_codec: KvCodecKind::Fp16,
        ..config(4)
    };
    let hw = test_devices(4, false);
    let devices: Vec<_> = hw.iter().collect();
    let input = HighCapacityInputs {
        config: &cfg,
        model: &model,
        scheduler: &SchedulerPolicyConfig::default(),
        devices: &devices,
        lane_policy: LanePolicy {
            enabled: true,
            pcie_lane: false,
            nvlink_full_mesh: false,
            compact: false,
        },
        spec: (SpecAccelPolicy::MtpAutoregressive, 5),
        dcp_size: 2,
        total_vram: 34_069_626_880,
        free_vram: 33_600_000_000,
        pack: None,
    };
    let host = 144 * GIB;
    let draft = DraftPlan::resolve(&cfg, &model, None, input.spec).unwrap();
    assert!(input.with_budget(host, draft, true).is_err());
    let (text_only, fit, _) = input.with_budget(host, draft, false).unwrap();
    assert_eq!(text_only.max_concurrency, 16);
    assert!(fit.blocks >= 32_768);

    let packed = HighCapacityInputs {
        pack: Some(qfn_mtp_pack()),
        ..input
    };
    for estimate_vision in [true, false] {
        let (exact, fit, _) = packed.with_budget(host, draft, estimate_vision).unwrap();
        assert_eq!(exact.vram.estimated_weights_bytes, 23_821_057_280);
        assert_eq!((exact.max_concurrency, fit.blocks), (16, 36_860));
    }
}

/// DFlash2 with five layers, eight 128-wide heads, K7 and a window of 2048 tokens.
fn draft_model() -> ModelConfig {
    let mut meta = [0; 22];
    (meta[0], meta[4], meta[5], meta[6], meta[10]) = (5, 8, 128, 8, 2048);
    let mut model = qfn();
    model.has_dflash2 = true;
    model.external_dflash2 = Some(crate::DFlash2Geometry::from_meta(&meta));
    model
}

fn draft_config(c: usize, l: usize, kv_codec: KvCodecKind) -> EngineConfig {
    EngineConfig {
        max_concurrency: c,
        max_context: l,
        mtp_steps: 7,
        kv_codec,
        ..config(4)
    }
}

fn fit_of(plan: &SM70ExecutionPlan) -> &HostKvBudget {
    plan.high_capacity.as_ref().unwrap()
}

/// `room` is the tightest of four ranks. The model reports the checkpoint of the old layout.
fn resources(plan: &SM70ExecutionPlan, room: &[u64; 4]) -> HostKvResources<'static> {
    HostKvResources {
        device_bytes: Vec::leak(room.to_vec()),
        host_bytes: 144 * GIB,
        checkpoint_bytes: fit_of(plan).checkpoint_bytes as u64,
        gpu_slot_bytes: plan.prefix_state.gpu_bytes_per_slot,
        layout: None,
        backend_caps: BackendCapabilities::from_bits(BackendCapabilities::KV_TQ4_QSA_D256),
    }
}

fn lose_lane(plan: &SM70ExecutionPlan, phase: HostKvFit, room: u64) -> Result<SM70ExecutionPlan> {
    let mut plan = plan.clone();
    let resources = resources(&plan, &[40 * GIB, 40 * GIB, room, 40 * GIB]);
    plan.fit_high_capacity_main_only(phase, resources)?;
    assert!(!plan.prefill_lane.enabled);
    assert_eq!(
        (fit_of(&plan).lane_window, fit_of(&plan).extra_slots),
        (0, 0)
    );
    Ok(plan)
}

/// A plan with the Lane whose tightest rank holds exactly `blocks`.
fn with_lane(cfg: &EngineConfig, model: &ModelConfig, blocks: u64) -> SM70ExecutionPlan {
    let mut plan = make_plan(cfg, &test_devices(4, true), model);
    assert!(plan.prefill_lane.enabled);
    let room = fit_of(&plan).layout().unwrap().device(blocks, 0).unwrap();
    let resources = resources(&plan, &[room.total(); 4]);
    plan.fit_high_capacity(HostKvFit::Load, resources).unwrap();
    assert!(plan.prefill_lane.enabled);
    assert_eq!(fit_of(&plan).blocks as u64, blocks);
    plan
}

fn draft_context(plan: &SM70ExecutionPlan) -> DraftContext {
    match fit_of(plan).layout().unwrap().geometry.draft {
        Draft::DFlash2(df) => df.context,
        _ => panic!("missing DFlash2"),
    }
}

/// Lane blocks hold a draft page each. Main alone may keep the draft in a ring instead.
#[test]
fn a_lost_lane_moves_the_draft_to_the_ring_main_was_planned_with() {
    let w = 32_768;
    let cfg = draft_config(8, 524_288, KvCodecKind::Fp16);
    let plan = with_lane(&cfg, &draft_model(), w);
    let mut per_block = *fit_of(&plan).layout().unwrap();
    per_block.shape.lane = false;
    let per_block = per_block.device(w, 0).unwrap();
    assert_eq!(
        (per_block.draft, per_block.total()),
        (2_684_436_480, 5_255_784_704)
    );

    let need = 2_806_851_872;
    for phase in [HostKvFit::Load, HostKvFit::Wake] {
        let main = lose_lane(&plan, phase, need).unwrap();
        let ring = fit_of(&main).layout().unwrap().device(w, 0).unwrap();
        assert_eq!((ring.draft, ring.total()), (235_503_648, need));
        assert_eq!(
            ring.total() - ring.draft,
            per_block.total() - per_block.draft
        );
        let slots = DraftContext::Ring {
            window_tokens: 2048,
            slots: 22,
        };
        assert_eq!(
            (fit_of(&main).blocks as u64, draft_context(&main)),
            (w, slots)
        );
        // A ring slot saves 130 pages, the per-block window 128.
        let wider = fit_of(&main).checkpoint_bytes - fit_of(&plan).checkpoint_bytes;
        assert_eq!(wider, 2 * 5 * 16_384);
        assert_eq!((main.max_concurrency, main.max_context), (8, 524_288));
        assert_eq!(fit_of(&main).decode_slots, 8 * 8 * 129);

        let error = lose_lane(&plan, phase, need - 1).unwrap_err();
        assert!(format!("{error:#}").contains("Host KV"), "{error:#}");
        let roomy = lose_lane(&plan, phase, 4 * GIB).unwrap();
        let (blocks, bytes) = (fit_of(&roomy).blocks, fit_of(&roomy).device_bytes_per_rank);
        if phase == HostKvFit::Load {
            assert_eq!((blocks, bytes), (153_517, 4_294_962_976));
            let more = fit_of(&roomy).layout().unwrap().device(153_518, 0).unwrap();
            assert_eq!(more.total(), 4_294_975_264);
        } else {
            assert_eq!((blocks as u64, bytes), (w, need));
        }
    }
}

/// Without a drafter only the read table shrinks: from the four Lane rows to those of Main.
#[test]
fn a_lost_lane_returns_the_read_rows_main_does_not_use() {
    let w = 32_768;
    let need = 705_179_392;
    let cfg = EngineConfig {
        max_concurrency: 2,
        max_context: 524_288,
        ..config(4)
    };
    let plan = with_lane(&cfg, &qfn(), w);
    let mut four_rows = *fit_of(&plan).layout().unwrap();
    four_rows.shape.lane = false;
    assert_eq!(four_rows.device(w, 0).unwrap().total(), need + 262_144);
    for phase in [HostKvFit::Load, HostKvFit::Wake] {
        let main = lose_lane(&plan, phase, need).unwrap();
        assert_eq!(fit_of(&main).blocks as u64, w);
        assert_eq!(fit_of(&main).device_bytes_per_rank, need);
        assert_eq!(fit_of(&main).layout().unwrap().shape.read_seqs, 2);
        assert_eq!(
            fit_of(&main).checkpoint_bytes,
            fit_of(&plan).checkpoint_bytes
        );
        assert!(lose_lane(&plan, phase, need - 1).is_err());
    }
}

/// The fallback is the plan the same launch gets on a topology that has no Lane.
#[test]
fn a_lost_lane_leaves_the_layout_preflight_plans_without_one() {
    let mtp = EngineConfig {
        mtp_steps: 5,
        ..draft_config(2, 65_536, KvCodecKind::Int8PerTokenHead)
    };
    let mut cases = vec![(mtp, qfn())];
    for codec in [
        KvCodecKind::Fp16,
        KvCodecKind::Int8PerTokenHead,
        KvCodecKind::Fp8E4m3,
        KvCodecKind::Tq4Nc,
    ] {
        // 512 blocks need fewer draft pages than the 2861 of a ring.
        for l in [1024, 65_536] {
            cases.push((draft_config(8, l, codec), draft_model()));
        }
    }
    for (cfg, model) in cases {
        let lane = make_plan(&cfg, &test_devices(4, true), &model);
        assert!(lane.prefill_lane.enabled);
        let alone = make_plan(&cfg, &test_devices(4, false), &model);
        assert!(!alone.prefill_lane.enabled);
        for phase in [HostKvFit::Load, HostKvFit::Wake] {
            let main = lose_lane(&lane, phase, 40 * GIB).unwrap();
            let (main, alone) = (fit_of(&main), fit_of(&alone));
            assert_eq!(main.layout(), alone.layout(), "{cfg:?}");
            assert_eq!(main.checkpoint_bytes, alone.checkpoint_bytes);
            assert_eq!(main.blocks, alone.blocks);
        }
    }
}

/// Measured room, not the plan, decides between the ring and one draft page per block.
#[test]
fn a_lost_lane_keeps_draft_pages_per_block_when_a_ring_needs_more() {
    let cfg = draft_config(8, 8192, KvCodecKind::Fp16);
    let plan = with_lane(&cfg, &draft_model(), 600);
    let mut per_block = *fit_of(&plan).layout().unwrap();
    per_block.shape.lane = false;
    let need = per_block.device(600, 0).unwrap().total();
    for phase in [HostKvFit::Load, HostKvFit::Wake] {
        let main = lose_lane(&plan, phase, need).unwrap();
        assert_eq!(draft_context(&main), DraftContext::Blocks);
        assert_eq!(fit_of(&main).blocks, 600);
        assert_eq!(
            fit_of(&main).checkpoint_bytes,
            fit_of(&plan).checkpoint_bytes
        );
        // The choice stays: a later wake must accept what this one committed.
        let mut again = main.clone();
        let resources = resources(&main, &[need; 4]);
        again
            .fit_high_capacity(HostKvFit::Verify, resources)
            .unwrap();
        again
            .fit_high_capacity_main_only(HostKvFit::Wake, resources)
            .unwrap();
        assert_eq!(fit_of(&again).layout(), fit_of(&main).layout());
    }
    let main = lose_lane(&plan, HostKvFit::Load, 40 * GIB).unwrap();
    assert!(matches!(
        draft_context(&main),
        DraftContext::Ring { slots: 22, .. }
    ));
    assert_eq!(fit_of(&main).blocks, 8 * 512);
}

#[test]
fn draft_layout_capacity_does_not_fall_at_the_ring_page_threshold() {
    let cfg = draft_config(8, 22_896, KvCodecKind::Int8PerTokenHead);
    let model = draft_model();
    let lane = with_lane(&cfg, &model, 1_431);
    let committed = with_lane(&cfg, &model, 2_862);
    let hostkv = fit_of(&lane);
    let layouts = hostkv.main_only.unwrap();
    let (ring_layout, _) = layouts.ring.unwrap();
    let ring = DraftContext::Ring {
        window_tokens: 2048,
        slots: 22,
    };
    assert_eq!(draft_context(&lane), DraftContext::Blocks);
    assert_eq!(hostkv.decode_slots, 8_256);

    let ring_2861 = 1_053_384_960;
    let ring_2862 = 1_053_397_248;
    for (layout, blocks, bytes) in [
        (ring_layout, 2_861, ring_2861),
        (ring_layout, 2_862, ring_2862),
        (layouts.per_block, 2_862, 1_053_353_984),
        (layouts.per_block, 2_863, 1_053_407_232),
    ] {
        assert_eq!(layout.device(blocks, 0).unwrap().total(), bytes);
    }

    // Inject the same net room in single-stream preflight, after native costs.
    let mut hw = test_devices(4, false);
    let roomy = make_plan(&cfg, &hw, &model).vram;
    let native =
        roomy.estimated_weights_bytes + roomy.activation_workspace_bytes + roomy.gdn_state_bytes;
    for (room, expected) in [
        (1_053_384_704, DraftContext::Blocks),
        (ring_2861 - 1, DraftContext::Blocks),
        (ring_2861, DraftContext::Blocks),
        (ring_2861 + 1, DraftContext::Blocks),
        (ring_2862 - 1, DraftContext::Blocks),
        (ring_2862, ring), // Equal capacity: keep the old ring preference.
        (ring_2862 + 1, ring),
    ] {
        let load = lose_lane(&lane, HostKvFit::Load, room).unwrap();
        assert_eq!(
            (fit_of(&load).blocks, fit_of(&load).full_context_seqs),
            (2_862, 2),
            "room {room}"
        );
        assert_eq!(draft_context(&load), expected, "room {room}");
        let wake = lose_lane(&committed, HostKvFit::Wake, room).unwrap();
        assert_eq!(fit_of(&wake).blocks, 2_862, "room {room}");
        assert_eq!(fit_of(&wake).layout(), fit_of(&load).layout());

        for gpu in &mut hw {
            gpu.free_vram_bytes = native + room;
        }
        let preflight = make_plan(&cfg, &hw, &model);
        assert_eq!(fit_of(&preflight).blocks, 2_862, "room {room}");
        assert_eq!(fit_of(&preflight).layout(), fit_of(&load).layout());

        // Even when a ring could now fit, Verify keeps the resident layout.
        let mut verify = load.clone();
        let room = room.max(ring_2862);
        verify
            .fit_high_capacity(HostKvFit::Verify, resources(&load, &[room; 4]))
            .unwrap();
        assert_eq!(fit_of(&verify).layout(), fit_of(&load).layout());
    }
    let small = lose_lane(&lane, HostKvFit::Wake, ring_2862).unwrap();
    assert_eq!(fit_of(&small).blocks, 1_431);
    assert_eq!(draft_context(&small), DraftContext::Blocks); // Tie below 2,861 ring pages.
    assert!(lose_lane(&committed, HostKvFit::Wake, 1_053_353_983).is_err());
}

#[test]
fn hostkv_keeps_the_v100_lane_opt_in() {
    let mut model = qfn_review_shape();
    model.qsa_indexer = crate::QsaIndexer::Present {
        rows: 640,
        dim: 128,
    };
    let cfg = EngineConfig {
        mtp_steps: 5,
        max_context: 32768,
        max_concurrency: 8,
        ..config(4)
    };
    for mesh in [false, true] {
        let mut hw = test_devices(4, mesh);
        for device in &mut hw {
            device.sm_count = 80;
        }
        for opt_in in [false, true] {
            let policy = SchedulerPolicyConfig {
                hostkv_ram_gb: Some(48.0),
                qsa_index: crate::QsaIndexMode::ShardedFp16,
                pcie_prefill_lane: opt_in,
                ..Default::default()
            };
            let plan = SM70ExecutionPlan::resolve_with_hostkv_probe(
                &cfg,
                &hw,
                &model,
                true,
                policy,
                |_| Ok(48 * GIB),
            )
            .unwrap();
            assert_eq!(plan.nvlink_full_mesh, mesh);
            assert_eq!(plan.prefill_lane.enabled, opt_in && !mesh);
        }
    }
}
