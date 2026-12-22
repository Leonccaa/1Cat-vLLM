// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! `--pcie-prefill-lane` plans one tested path and leaves every other plan alone.

use super::*;
use crate::{HostKvTierMode, SchedulerPolicyConfig};

struct Setup {
    hw: Vec<DeviceInfo>,
    model: ModelConfig,
    cfg: EngineConfig,
    dcp: bool,
}

impl Setup {
    fn plan(&self, pcie_prefill_lane: bool) -> SM70ExecutionPlan {
        let policy = SchedulerPolicyConfig {
            pcie_prefill_lane,
            ..Default::default()
        };
        SM70ExecutionPlan::resolve_with_scheduler_config(
            &self.cfg,
            &self.hw,
            &self.model,
            self.dcp,
            policy,
        )
        .unwrap()
    }
}

/// Runs `f` on the supported setup: Flash-Next, TP4/DCP2, INT8 KV, native MTP, no NVLink.
fn with_supported(tag: &str, f: impl FnOnce(&dyn Fn() -> Setup)) {
    let tmp = std::env::temp_dir().join(format!("onecat_pcie_{tag}_{}", std::process::id()));
    write_fake_onecw(
        &tmp,
        23_821_057_280,
        &[
            (
                "layers.3.self_attn.indexer.index_qk_proj.weight",
                "fp16",
                "row_major",
            ),
            ("mtp.fc_embedding.weight", "fp16", "row_major"),
            ("mtp.layers.0.self_attn.q_proj.weight", "fp16", "row_major"),
        ],
    );
    f(&|| {
        let mut hw = v100_ecc_on_32gb(4);
        for rank in &mut hw {
            rank.nvlink_peers_mask = 0;
        }
        Setup {
            hw,
            model: flash_next_model_cfg(),
            cfg: EngineConfig {
                pack_dir: tmp.clone(),
                tp_size: 4,
                max_concurrency: 8,
                max_context: 32768,
                mtp_steps: 5,
                gpu_memory_util: 0.956,
                kv_codec: KvCodecKind::Int8PerTokenHead,
                ..EngineConfig::default()
            },
            dcp: true,
        }
    });
    let _ = fs::remove_dir_all(tmp);
}

#[test]
fn the_lane_is_opt_in_and_keeps_the_communication_policy() {
    with_supported("opt_in", |supported| {
        let s = supported();
        let (base, opt) = (s.plan(false), s.plan(true));
        assert!(!base.prefill_lane.enabled);
        assert!(opt.prefill_lane.enabled && opt.prefill_lane.prefer_main_when_idle);
        assert!(!opt.nvlink_full_mesh);
        assert_eq!(opt.dcp_size, 2);
        assert_eq!(opt.kernels.comm, base.kernels.comm);
        assert_eq!(opt.prefill_chunk, base.prefill_chunk);
        assert_eq!(opt.prefill_lane.decode_reserved_sms(), 64);
        assert_eq!(opt.prefill_lane.chunk_restricted, 512);
        assert_eq!(opt.prefill_lane.chunk_full, 1024);
        assert!(opt.vram.kv_capacity_tokens < base.vram.kv_capacity_tokens);
    });
}

/// The host tiers are chosen as without the lane, on the GPU memory it leaves.
#[test]
fn the_lane_keeps_the_host_kv_mode() {
    with_supported("host_kv", |supported| {
        let mut s = supported();
        s.cfg.hicache_cpu_gb = 64.0;
        let (base, opt) = (s.plan(false), s.plan(true));
        assert!(opt.prefill_lane.enabled);
        assert_eq!(base.host_kv.mode, HostKvTierMode::UnifiedActiveSparse);
        assert_eq!(opt.host_kv.mode, base.host_kv.mode);
        assert_eq!(
            opt.host_kv.kv_replica_group_size,
            base.host_kv.kv_replica_group_size
        );
        assert!(opt.host_kv.l1_hot_virtual_blocks < base.host_kv.l1_hot_virtual_blocks);
    });
}

type Change = fn(&mut Setup);

/// Everything but the recorded option is the same plan.
#[test]
fn other_setups_plan_as_without_the_option() {
    let cases: [(&str, Change); 9] = [
        ("full NVLink mesh", |s| s.hw = v100_ecc_on_32gb(4)),
        ("TP2", |s| {
            s.cfg.tp_size = 2;
            s.cfg.max_context = 2048;
        }),
        ("35B", |s| {
            s.model = qwen4_35b_cfg(true);
            s.cfg.pack_dir = Default::default();
        }),
        ("no DCP", |s| s.dcp = false),
        ("FP16 KV", |s| s.cfg.kv_codec = KvCodecKind::Fp16),
        ("DFlash2", |s| s.model.has_dflash2 = true),
        ("no MTP", |s| s.cfg.mtp_steps = 0),
        ("another GPU", |s| s.hw[3].sm_count = 72),
        ("another quantization", |s| {
            s.model.quant_scheme = crate::QuantScheme::Fp8Block;
        }),
    ];
    with_supported("others", |supported| {
        for (what, change) in cases {
            let mut s = supported();
            change(&mut s);
            let plan = |on| {
                let mut plan = s.plan(on);
                assert_eq!(plan.scheduler.pcie_prefill_lane, on);
                plan.scheduler.pcie_prefill_lane = false;
                (plan.manifest_string(), serde_json::to_value(plan).unwrap())
            };
            let (off, on) = (plan(false), plan(true));
            assert_eq!(off, on, "{what}");
        }
    });
}
