// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use serde_json::json;

use super::*;
use crate::vram_budget::GIB;
use crate::{BackendCapabilities, HostKvFit, HostKvResources, HostKvTierMode, SM70ExecutionPlan};

fn qfn() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForCausalLM"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": {
            "model_type": "qwen4_moe_text", "hidden_size": 2560, "vocab_size": 248320,
            "intermediate_size": 4096, "num_hidden_layers": 48, "full_attention_interval": 4,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "linear_num_key_heads": 16, "linear_num_value_heads": 24,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "num_experts": 512, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "mtp_num_hidden_layers": 1,
            "max_position_embeddings": 524288, "partial_rotary_factor": 0.25
        }
    })).unwrap()
}

fn test_devices(tp: usize, mesh: bool) -> Vec<DeviceInfo> {
    (0..tp as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            // NVLink tests need 32 lane SMs beside Main. PCIe keeps the V100 shape.
            sm_count: if mesh { 96 } else { 80 },
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 48 * GIB,
            free_vram_bytes: 46 * GIB,
            nvlink_peers_mask: if mesh { ((1 << tp) - 1) ^ (1 << id) } else { 0 },
            ecc_uncorrected: 0,
            name: "Synthetic SM70".to_string(),
        })
        .collect()
}

fn config(tp: usize) -> EngineConfig {
    EngineConfig {
        tp_size: tp,
        max_context: 0,
        max_concurrency: 16,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        mtp_steps: 0,
        ..EngineConfig::default()
    }
}

fn make_plan(cfg: &EngineConfig, hw: &[DeviceInfo], model: &ModelConfig) -> SM70ExecutionPlan {
    let policy = SchedulerPolicyConfig {
        hostkv_ram_gb: Some(144.0),
        ..Default::default()
    };
    SM70ExecutionPlan::resolve_with_hostkv_probe(cfg, hw, model, true, policy, |gib| {
        assert_eq!(gib, 144.0);
        Ok(144 * GIB)
    })
    .unwrap()
}

#[test]
fn dispatch_preserves_native_and_unified_and_does_not_clamp_hostkv_l() {
    let model = qfn();
    let hw = test_devices(4, true);
    let cfg = config(4);
    let native = SM70ExecutionPlan::resolve_with_hostkv_probe(
        &cfg,
        &hw,
        &model,
        true,
        SchedulerPolicyConfig::default(),
        |_| panic!("native must not probe Host KV RAM"),
    )
    .unwrap();
    assert!(native.high_capacity.is_none());
    assert!(!native.manifest_string().contains("backend=hostkv"));
    let native_json = serde_json::to_value(&native).unwrap();
    assert!(native_json.get("high_capacity").is_none());
    let old: SM70ExecutionPlan = serde_json::from_value(native_json).unwrap();
    assert!(old.high_capacity.is_none());
    let hicache = EngineConfig {
        hicache_cpu_gb: 144.0,
        ..cfg.clone()
    };
    let unified = SM70ExecutionPlan::resolve_with_hostkv_probe(
        &hicache,
        &hw,
        &model,
        true,
        SchedulerPolicyConfig::default(),
        |_| panic!("Unified must not probe Host KV RAM"),
    )
    .unwrap();
    assert_eq!(unified.host_kv.mode, HostKvTierMode::UnifiedActiveSparse);
    assert!(unified.high_capacity.is_none());
    assert!(!unified.manifest_string().contains("backend=hostkv"));
    let policy = SchedulerPolicyConfig {
        hostkv_ram_gb: Some(0.0),
        ..Default::default()
    };
    assert!(
        SM70ExecutionPlan::resolve_with_hostkv_probe(
            &hicache,
            &hw,
            &model,
            true,
            policy,
            |_| panic!("conflict must fail before probing")
        )
        .unwrap_err()
        .to_string()
        .contains("conflicts")
    );
    let mut probes = 0;
    let plan =
        SM70ExecutionPlan::resolve_with_hostkv_probe(&cfg, &hw, &model, true, policy, |gib| {
            assert_eq!(gib, 0.0);
            probes += 1;
            Ok(144 * GIB)
        })
        .unwrap();
    assert_eq!(probes, 1);
    assert_eq!(plan.max_context, 524_288);
    assert_eq!(plan.max_concurrency, 16);
    assert!(plan.prefill_lane.enabled);
    assert_eq!(plan.host_kv.mode, HostKvTierMode::Disabled);
    assert!(!plan.scheduler.auto_l2_state_pool);
    assert_eq!(plan.prefix_state.l2_host_slots, 0);
    assert_eq!(plan.prefix_state.l1_gpu_slots, 16);
    let manifest = plan.manifest_string();
    let hostkv = plan.high_capacity.unwrap();
    assert!(manifest.contains(&format!(
        "pre-load est {} blocks = {} tokens",
        hostkv.blocks,
        hostkv.blocks * plan.block_size
    )));
    assert!(manifest.contains("backend=hostkv ram_budget=144.00 GiB"));
    assert!(manifest.contains(&format!("full_context_seqs={}", hostkv.full_context_seqs)));
    assert_eq!(hostkv.decode_slots, 16 * 129);
    assert_eq!(hostkv.blocks + 1, plan.vram.num_kv_blocks);
    assert_eq!(hostkv.blocks * 16, plan.vram.kv_capacity_tokens);
    assert_eq!(hostkv.layout().unwrap().geometry.index.0, 1024);
}

#[test]
fn all_four_codecs_keep_exact_page_geometry_and_topologies() {
    let model = qfn();
    for tp in [2, 4] {
        let hw = test_devices(tp, false);
        for (codec, data, scale) in [
            (KvCodecKind::Fp16, 8192, 0),
            (KvCodecKind::Int8PerTokenHead, 4096, 64),
            (KvCodecKind::Fp8E4m3, 4096, 64),
            (KvCodecKind::Tq4Nc, 2048, 64),
        ] {
            let cfg = EngineConfig {
                kv_codec: codec,
                max_context: 65_537,
                ..config(tp)
            };
            let plan = make_plan(&cfg, &hw, &model);
            let fit = plan.high_capacity.unwrap();
            let layout = fit.layout().unwrap();
            assert_eq!(plan.max_context, 65_537);
            assert_eq!(layout.context_pages(), 4097);
            assert_eq!(plan.dcp_size, tp / 2);
            assert_eq!(
                (layout.geometry.page.data, layout.geometry.page.scale),
                (data, scale)
            );
            assert_eq!(layout.geometry.page.total(), 2 * (data + scale));
            assert_eq!(
                (
                    fit.main_write_rows,
                    fit.lane_window,
                    fit.lane_write_rows,
                    fit.extra_slots
                ),
                (4096, 0, 0, 0)
            );
            assert!(fit.blocks >= 4097);
        }
    }
}

/// The whole path from launch options to the bytes of each buffer.
#[test]
fn qfn_c16_512k_with_lane_itemizes_the_device_pool() {
    let model = qfn();
    let cfg = EngineConfig {
        mtp_steps: 5,
        ..config(4)
    };
    let hw = test_devices(4, true);
    let devices: Vec<_> = hw.iter().collect();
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
        spec: (SpecAccelPolicy::MtpAutoregressive, 5),
        dcp_size: 2,
        total_vram: 48 * GIB,
        free_vram: 46 * GIB,
        pack: Some(OnecwPackProbe {
            arena_bytes: 15 * GIB,
            main_qsa_layers: 12,
            qsa_indexer: crate::QsaIndexer::Present {
                rows: 640,
                dim: 128,
            },
            mtp_qsa_layers: 1,
            mtp_kv_layers: 1,
            ..Default::default()
        }),
    };
    let (at, fit, l) = input.resolve(|| Ok(144 * GIB)).unwrap();
    assert!(at.prefill_lane.enabled);
    assert_eq!((at.max_concurrency, l, fit.blocks), (16, 524_288, 524_288));
    assert_eq!((fit.main_write_rows, fit.lane_write_rows), (4096, 4096));
    let layout = fit.layout().unwrap();
    assert_eq!(layout.shape.read_seqs, 16);

    let d = layout.device(524_288, 0).unwrap();
    let (local, layers, page) = (262_144, 13, 8_320);
    assert_eq!(d.index, 13 * 524_289 * 1_024);
    // 2 x 32,769 window and 2 x 256 staging pages share the K, V and scale buffers.
    assert_eq!(
        (d.main_window, d.lane_window),
        (32_769 * page, 32_769 * page)
    );
    assert_eq!(d.write_staging, 512 * page);
    assert_eq!(d.hot_pool, layers * 12_385 * page + 128); // scale rounding
    let tags = layers * 12_384 * 16;
    let tables = 2 * (local * 16 + layers * local * 4);
    assert_eq!((tags, tables), (2_575_872, 35_651_584));
    assert_eq!(d.mapping, tags + tables);
    let scratch = (2 * local + 32_768) * 4;
    let read_table = 16 * 32_769 * 4 + 192; // to 256 B
    let write_slots = 13 * 4_096 * 4;
    assert_eq!((scratch, read_table), (2_228_224, 2_097_408));
    let workspace = 2 * (scratch + read_table + write_slots + 65_536);
    assert_eq!(d.workspace, workspace);
    // 13 x 32 B state, 13 x 12 counters, each to 256 B, and the boundary.
    assert_eq!(d.fixed, 2 * (512 + 1_280) + 256);
    assert_eq!(d.total(), 8_915_872_512);

    let h = layout.host(524_288, 0).unwrap();
    assert_eq!(h.kv, layers * local * page);
    assert_eq!(h.mapping, 2 * local * 16);
    assert_eq!(h.total(), 28_397_600_768);
}

#[test]
fn the_selected_index_layout_accounts_for_main_and_draft_blocks_on_every_rank() {
    use crate::QsaIndexMode::{ReplicatedFp16, ShardedFp16, ShardedInt8};
    let mut model = qfn();
    model.layer_types.iter_mut().for_each(|kind| {
        if *kind == LayerKind::QsaAttention {
            *kind = LayerKind::FullAttention;
        }
    });
    model.qsa_indexer = crate::QsaIndexer::Present {
        rows: 640,
        dim: 128,
    };
    for (tp, fp, int8) in [(2, 512, 264), (4, 256, 132)] {
        let hw = test_devices(tp, false);
        let cfg = EngineConfig {
            mtp_steps: 5,
            ..config(tp)
        };
        for (qsa_index, bytes) in [
            (ReplicatedFp16, 1024),
            (ShardedFp16, fp),
            (ShardedInt8, int8),
        ] {
            let policy = SchedulerPolicyConfig {
                qsa_index,
                hostkv_ram_gb: Some(144.0),
                ..Default::default()
            };
            let plan = SM70ExecutionPlan::resolve_with_hostkv_probe(
                &cfg,
                &hw,
                &model,
                tp == 4,
                policy,
                |_| Ok(144 * GIB),
            )
            .unwrap();
            let budget = plan.high_capacity.unwrap();
            let layout = budget.layout().unwrap();
            assert_eq!(layout.geometry.index.0, bytes);
            assert_eq!(layout.geometry.index_block_bytes(), 13 * bytes);
            assert_eq!(
                layout.device(524288, 0).unwrap().index,
                13 * (524_289u64 * bytes).next_multiple_of(256)
            );
        }
    }
}

#[test]
fn read_tables_follow_the_larger_batch_of_both_paths() {
    // The Lane runner forms up to four sequences even when Main has two.
    assert_eq!((read_seqs(2, true), read_seqs(2, false)), (4, 2));
    assert_eq!((read_seqs(16, true), read_seqs(128, false)), (16, 128));
}

#[test]
fn finds_the_first_concurrency_tier_using_actual_draft_and_preserves_explicit_c() {
    let model = qfn();
    let cfg = EngineConfig {
        max_concurrency: 0,
        mtp_steps: 5,
        ..config(4)
    };
    let hw = test_devices(4, false);
    let devices: Vec<_> = hw.iter().collect();
    let mut input = HighCapacityInputs {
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
        total_vram: 32 * GIB,
        free_vram: 31 * GIB,
        pack: Some(OnecwPackProbe {
            arena_bytes: 15 * GIB,
            main_qsa_layers: 12,
            qsa_indexer: crate::QsaIndexer::Present {
                rows: 640,
                dim: 128,
            },
            mtp_qsa_layers: 1,
            mtp_kv_layers: 1,
            ..Default::default()
        }),
    };
    let host = 144 * GIB;
    let l = 524_288;
    let draft = DraftPlan::resolve(&cfg, &model, input.pack, input.spec).unwrap();
    let mut low = 0;
    let mut high = input.free_vram;
    assert!(input.candidate(64, l, host, draft, true).is_ok());
    while low < high {
        let mid = (low + high) / 2;
        input.free_vram = mid;
        if input.candidate(64, l, host, draft, true).is_ok() {
            high = mid
        } else {
            low = mid + 1
        }
    }
    input.free_vram = high;
    let (at, fit, _) = input.resolve(|| Ok(host)).unwrap();
    assert_eq!((at.max_concurrency, fit.decode_slots), (64, 49_536));
    input.free_vram -= 1;
    let (below, fit, _) = input.resolve(|| Ok(host)).unwrap();
    assert_eq!((below.max_concurrency, fit.decode_slots), (32, 24_768));
    let explicit = EngineConfig {
        max_concurrency: 64,
        ..cfg.clone()
    };
    // For an explicit tier the measured free memory after loading remains
    // authoritative. Probe the same one-byte boundary without the auto reserve.
    input.config = &explicit;
    input.free_vram = at.vram.usable_vram_bytes;
    assert_eq!(input.resolve(|| Ok(host)).unwrap().0.max_concurrency, 64);
    input.free_vram -= 1;
    assert!(input.resolve(|| Ok(host)).is_err());
    for enable_cudagraph in [true, false] {
        for c in [17, 23, 24, 31, 32] {
            let explicit = EngineConfig {
                max_concurrency: c,
                enable_cudagraph,
                prefill_chunk: 1,
                ..cfg.clone()
            };
            let (result, fit, _) = HighCapacityInputs {
                config: &explicit,
                ..input
            }
            .resolve(|| Ok(host))
            .unwrap();
            // The scheduler may have no verified buckets even with graphs on.
            assert_eq!(result.max_concurrency, c);
            assert_eq!(fit.decode_slots, c * 6 * 129);
            assert_eq!(fit.main_write_rows, c * 6);
        }
    }
}

#[path = "hostkv_lane_tests.rs"]
mod lane;

#[test]
fn dflash2_uses_packed_draft_width_and_context_layout_not_mtp() {
    let model = qfn();
    let cfg = EngineConfig {
        kv_codec: KvCodecKind::Tq4Nc,
        ..config(4)
    };
    let hw = test_devices(4, true);
    let devices: Vec<_> = hw.iter().collect();
    let pack = OnecwPackProbe {
        arena_bytes: 12 * GIB,
        main_qsa_layers: 12,
        qsa_indexer: crate::QsaIndexer::Present {
            rows: 640,
            dim: 128,
        },
        df_kv_geom: Some((5, 8, 128)),
        df_sliding_window: Some(2048),
        df_max_steps: Some(6),
        ..Default::default()
    };
    let mut input = HighCapacityInputs {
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
        spec: (SpecAccelPolicy::DFlash2Parallel, 7),
        dcp_size: 2,
        total_vram: 48 * GIB,
        free_vram: 46 * GIB,
        pack: Some(pack),
    };
    let (_, ring, _) = input.resolve(|| Ok(144 * GIB)).unwrap();
    assert_eq!(ring.decode_slots, 16 * 7 * 129);
    let geometry = ring.layout().unwrap().geometry;
    assert_eq!(geometry.layers(), 12);
    assert_eq!(geometry.page.total(), 4224);
    let Draft::DFlash2(df) = geometry.draft else {
        panic!("missing DFlash2")
    };
    assert_eq!((df.layers, df.steps, df.page.total()), (5, 6, 8448));
    let DraftContext::Ring {
        slots,
        window_tokens,
    } = df.context
    else {
        panic!("missing ring")
    };
    assert_eq!((window_tokens, slots, df.pages(0)), (2048, 38, 4941));
    input.lane_policy.nvlink_full_mesh = true;
    let (_, blocks, _) = input.resolve(|| Ok(144 * GIB)).unwrap();
    assert_eq!(blocks.lane_window, 32_768);
    let Draft::DFlash2(df) = blocks.layout().unwrap().geometry.draft else {
        panic!("missing DFlash2")
    };
    assert_eq!(df.context, DraftContext::Blocks);
    assert_eq!(df.pages(blocks.blocks as u64), blocks.blocks as u64 + 1);
    assert_eq!(
        ring.checkpoint_bytes - blocks.checkpoint_bytes,
        2 * 5 * 8448
    );
    let short = EngineConfig {
        max_context: 1024,
        ..cfg.clone()
    };
    input.config = &short;
    input.lane_policy.nvlink_full_mesh = false;
    let (_, fit, _) = input.resolve(|| Ok(144 * GIB)).unwrap();
    assert_eq!(fit.blocks, 1024);
    assert_eq!(fit.lane_window, 0);
    assert!(matches!(
        fit.layout().unwrap().geometry.draft,
        Draft::DFlash2(DFlash2 {
            context: DraftContext::Blocks,
            ..
        })
    ));
    input.pack = Some(OnecwPackProbe {
        df_sliding_window: None,
        ..pack
    });
    assert!(
        input
            .resolve(|| Ok(144 * GIB))
            .err()
            .unwrap()
            .to_string()
            .contains("sliding window")
    );
}

#[test]
fn native_mtp_needs_one_seeded_layer_regardless_of_step_count() {
    let mut model = qfn();
    let cfg = config(4);
    let mtp = SpecAccelPolicy::MtpAutoregressive;
    for layers in [1, 2] {
        model.mtp_num_hidden_layers = layers;
        let probe = OnecwPackProbe {
            mtp_kv_layers: layers,
            mtp_qsa_layers: layers,
            ..Default::default()
        };
        for pack in [None, Some(probe)] {
            for steps in [0, 1, 5] {
                let fit = DraftPlan::resolve(&cfg, &model, pack, (mtp, steps));
                assert_eq!(fit.is_ok(), layers == 1 || steps == 0);
            }
        }
    }
}

#[test]
fn rejects_unsupported_shapes_before_the_host_probe() {
    let model = qfn();
    let hw = test_devices(4, true);
    let policy = SchedulerPolicyConfig {
        hostkv_ram_gb: Some(0.0),
        ..Default::default()
    };
    for (cfg, dcp, reason) in [
        (config(4), false, "TP4/DCP2"),
        (
            EngineConfig {
                block_size: 32,
                ..config(4)
            },
            true,
            "block size 16",
        ),
        (
            EngineConfig {
                max_context: MAX_CONTEXT + 1,
                ..config(4)
            },
            true,
            // The instance position policy rejects this before any KV backend is chosen.
            "Qwen4 position coverage",
        ),
        (
            EngineConfig {
                enable_prefix_cache: false,
                ..config(4)
            },
            true,
            "prefix checkpoints",
        ),
    ] {
        let error =
            SM70ExecutionPlan::resolve_with_hostkv_probe(&cfg, &hw, &model, dcp, policy, |_| {
                panic!("invalid geometry must fail before probing")
            })
            .unwrap_err();
        assert!(error.to_string().contains(reason), "{error:#}");
    }
}

#[test]
fn measured_rank_limit_and_wake_commitment_are_atomic() {
    let model = qfn();
    let cfg = EngineConfig {
        kv_codec: KvCodecKind::Tq4Nc,
        ..config(4)
    };
    let hw = test_devices(4, true);
    let mut plan = make_plan(&cfg, &hw, &model);
    let old = plan.high_capacity.as_ref().unwrap();
    let layout = *old.layout().unwrap();
    let b = layout.context_pages() * 2;
    assert!(b < old.blocks as u64);
    let rank_bytes = layout.device(b, 0).unwrap().total();
    let room = [16 * GIB, 16 * GIB, rank_bytes, 16 * GIB];
    let mut actual = HostKvResources {
        device_bytes: &room,
        host_bytes: 144 * GIB,
        checkpoint_bytes: old.checkpoint_bytes as u64,
        gpu_slot_bytes: plan.prefix_state.gpu_bytes_per_slot,
        layout: None,
        backend_caps: BackendCapabilities::default(),
    };
    assert!(plan.fit_high_capacity(HostKvFit::Load, actual).is_err());
    actual.backend_caps = BackendCapabilities::from_bits(BackendCapabilities::KV_TQ4_QSA_D256);
    plan.fit_high_capacity(HostKvFit::Load, actual).unwrap();
    assert_eq!(plan.vram.num_kv_blocks, b as usize + 1);
    assert_eq!(plan.high_capacity.as_ref().unwrap().extra_slots, 0);
    assert_eq!(plan.max_concurrency, 16);
    plan.fit_high_capacity(HostKvFit::Verify, actual).unwrap();
    let too_tight = [rank_bytes - 1; 4];
    for phase in [HostKvFit::Verify, HostKvFit::Wake] {
        let result = plan.fit_high_capacity(
            phase,
            HostKvResources {
                device_bytes: &too_tight,
                ..actual
            },
        );
        assert!(result.is_err());
        assert_eq!(plan.high_capacity.as_ref().unwrap().blocks, b as usize);
    }
    let no_lane = Layout::new(
        layout.geometry,
        Shape {
            lane: false,
            ..layout.shape
        },
        layout.meta,
    )
    .unwrap();
    plan.fit_high_capacity(
        HostKvFit::Wake,
        HostKvResources {
            layout: Some(no_lane),
            ..actual
        },
    )
    .unwrap();
    assert!(!plan.prefill_lane.enabled);
    assert_eq!(plan.high_capacity.as_ref().unwrap().blocks, b as usize);
    assert_eq!(plan.high_capacity.as_ref().unwrap().lane_window, 0);
}

#[test]
fn dflash2_source_and_pack_geometry_agree_on_width_text_and_pages() {
    let hw = test_devices(4, false);
    let cfg = EngineConfig {
        mtp_steps: 7,
        max_context: 65_536,
        ..config(4)
    };
    let mut native = qfn();
    native.has_dflash2 = true;
    for (block, k) in [(4, 3), (8, 7)] {
        let mut meta = [0; 22];
        (meta[0], meta[4], meta[5]) = (5, 8, 128);
        (meta[6], meta[10]) = (block, 2048);
        let source = crate::DFlash2Geometry::from_meta(&meta);
        let mut model = native.clone();
        model.external_dflash2 = Some(source);
        let plan = make_plan(&cfg, &hw, &model);
        assert_eq!((plan.mtp_steps, plan.accel.spec_draft_steps), (k, k));
        let text = format!("DFlash2-{k} (dynamic K<={k})");
        assert!(plan.accel.spec.reason.starts_with(&text));
        assert!(
            plan.manifest_string()
                .contains(&format!("dflash2 (k={k}, dynamic)"))
        );
        let json = serde_json::to_value(&plan).unwrap();
        assert_eq!(json["mtp_steps"], k);
        assert_eq!(
            json["accel"]["spec"]["reason"],
            plan.accel.spec.reason.as_str()
        );
        let fit = plan.high_capacity.unwrap();
        assert_eq!(fit.decode_slots, 16 * (k + 1) * 129);
        let packed = OnecwPackProbe {
            df_kv_geom: source.kv,
            df_sliding_window: source.sliding_window,
            df_max_steps: source.max_steps,
            ..Default::default()
        };
        let spec = (SpecAccelPolicy::DFlash2Parallel, 7);
        let before = DraftPlan::resolve(&cfg, &model, None, spec).unwrap();
        let after = DraftPlan::resolve(&cfg, &native, Some(packed), spec).unwrap();
        assert_eq!(before.draft, after.draft);
        assert_eq!(before.df_window, after.df_window);

        // The native planner does not read the source geometry.
        let resolve = |m| SM70ExecutionPlan::resolve(&cfg, &hw, m).unwrap();
        assert_eq!(
            serde_json::to_value(resolve(&model)).unwrap(),
            serde_json::to_value(resolve(&native)).unwrap()
        );
    }
    // K=0 needs no draft geometry; an unbounded window still cannot be restored.
    let off = EngineConfig {
        mtp_steps: 0,
        ..cfg.clone()
    };
    assert_eq!(make_plan(&off, &hw, &native).mtp_steps, 0);
    let mut unbounded = [1; 22];
    unbounded[10] = 0;
    native.external_dflash2 = Some(crate::DFlash2Geometry::from_meta(&unbounded));
    let spec = (SpecAccelPolicy::DFlash2Parallel, 7);
    let error = DraftPlan::resolve(&cfg, &native, None, spec).err().unwrap();
    assert!(error.to_string().contains("sliding window"));
}

#[test]
fn a_full_batch_can_hold_its_checkpoint_sources_before_lending_the_surplus() {
    use crate::QsaIndexMode::{ShardedFp16, ShardedInt8};

    let mut model = qfn();
    model.qsa_indexer = crate::QsaIndexer::Present {
        rows: 640,
        dim: 128,
    };
    let cfg = EngineConfig {
        mtp_steps: 5,
        ..config(4)
    };
    let hw = test_devices(4, true);
    for qsa_index in [ShardedFp16, ShardedInt8] {
        let policy = SchedulerPolicyConfig {
            qsa_index,
            hostkv_ram_gb: Some(144.0),
            ..Default::default()
        };
        let mut plan =
            SM70ExecutionPlan::resolve_with_hostkv_probe(&cfg, &hw, &model, true, policy, |_| {
                Ok(144 * GIB)
            })
            .unwrap();
        let checkpoint = 29_062_160;
        // PLE context is host-only. The first GPU slot is in the native floor.
        let gpu_slot = checkpoint - 16;
        let room = 4_315_428_864;
        let ranks = [8 * GIB, room, 8 * GIB, 8 * GIB];
        let measured = HostKvResources {
            device_bytes: &ranks,
            host_bytes: 144 * GIB,
            checkpoint_bytes: checkpoint,
            gpu_slot_bytes: gpu_slot,
            layout: None,
            backend_caps: BackendCapabilities::default(),
        };
        let old = plan.high_capacity.as_ref().unwrap();
        let floor = plan.vram.gdn_state_bytes - old.extra_snapshot_bytes_per_rank;
        for phase in [HostKvFit::Load, HostKvFit::Verify, HostKvFit::Wake] {
            plan.fit_high_capacity(phase, measured).unwrap();
            assert_eq!(plan.vram.gdn_state_bytes, floor + 15 * gpu_slot);
            let fit = plan.high_capacity.as_ref().unwrap();
            assert_eq!((fit.blocks, fit.full_context_seqs), (524_288, 16));
            assert!(fit.extra_slots > 0);
            let pool_limit = room - 15 * gpu_slot;
            assert!(
                fit.device_bytes_per_rank <= pool_limit,
                "{qsa_index:?}: {} > {pool_limit}",
                fit.device_bytes_per_rank
            );
            let next = fit
                .layout()
                .unwrap()
                .device(524_288, fit.extra_slots as u64 + 1)
                .unwrap();
            assert!(next.total() > pool_limit);
            assert_eq!(plan.prefix_state.l1_gpu_slots, 16);
        }
    }
}
