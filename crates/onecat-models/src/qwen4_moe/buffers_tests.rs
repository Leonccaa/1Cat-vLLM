// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Unit tests for Qwen4-MoE KV/GDN budgeting and Mini-PD VRAM reservation.

use onecat_plan::KvCodecKind;

use super::{Qwen4KvBudgetArgs, compute_qwen4_kv_budget, required_moe_prepack_workspace_bytes};

#[test]
fn exact_qwen4_budget_credits_dcp_and_decoupled_gdn_directly_into_kv_blocks() {
    let gib = 1024 * 1024 * 1024usize;
    let base = Qwen4KvBudgetArgs {
        usable_vram_bytes: (32 * gib * 9) / 10,
        total_vram_bytes: 32 * gib,
        nvlink_full_mesh: true,
        arena_bytes: 10_500 * 1024 * 1024,
        tp_size: 4,
        dcp_size: 1,
        vocab_size: 248_320,
        hidden_size: 2048,
        local_q_heads: 4,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Fp16,
        top_k: 8,
        use_hc: false,
        num_kv_layers: 10,
        num_gdn_layers: 30,
        has_qsa_indexer: false,
        qsa_idx_block_bytes: 1024,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 8,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 100,
        enable_prefix_cache: true,
        prefix_ratio: onecat_plan::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        max_step_tokens: 4096,
        max_batch: 16,
        spec_steps: 4,
        spec_rbuf_nmax: 16,
        df_kv_per_block: 0,
        has_dflash2: false,
        mtp_kv_layers: 1,
        min_prepack_workspace_bytes: 0,
        prefill_lane_reserve_bytes: 0,
        min_kv_tokens_for_ctx: 0,
    };
    let legacy = compute_qwen4_kv_budget(&base);
    let mut decoupled_dcp = base;
    decoupled_dcp.phys_gdn_slots = 20;
    decoupled_dcp.dcp_size = 2;
    let after = compute_qwen4_kv_budget(&decoupled_dcp);

    // Decoupled GDN reclaims 80 * 15.53 MiB = 1.24 GiB physical VRAM.
    assert!(legacy.gdn_phys_vram_bytes - after.gdn_phys_vram_bytes > 1200 * 1024 * 1024);
    // Dynamic GDN prefix pool gives >= 64 slots on spacious 32GB V100 without starving KV!
    assert!(after.prefix_gdn_slots >= 64);
    // DCP=2 halves per-block KV bytes (176 KiB -> 88 KiB) and >2x total virtual KV blocks!
    assert_eq!(after.total_per_block * 2, legacy.total_per_block);
    assert!(after.total_kv_blocks > legacy.total_kv_blocks * 2);
}

#[test]
fn flash_next_nvfp4_prepack_workspace_and_dynamic_gdn_prefix_decoupled_from_prefill_chunk() {
    let gib = 1024 * 1024 * 1024usize;
    let mib = 1024 * 1024usize;
    // Flash-Next NVFP4 TP4: 512 experts, H=2560, local_inter=160 -> exact 225 MiB in-place workspace.
    let need_ws = required_moe_prepack_workspace_bytes(512, 2560, 160, true, false);
    assert_eq!(need_ws, 225 * mib);

    for prefill_chunk in [512usize, 1024, 4096] {
        let args = Qwen4KvBudgetArgs {
            usable_vram_bytes: (32 * gib * 9) / 10,
            total_vram_bytes: 32 * gib,
            nvlink_full_mesh: true,
            arena_bytes: 13_500 * mib,
            tp_size: 4,
            dcp_size: 2,
            vocab_size: 248_320,
            hidden_size: 2560,
            local_q_heads: 4,
            local_kv_heads: 1,
            head_dim: 256,
            block_size: 16,
            kv_codec: KvCodecKind::Fp16,
            top_k: 10,
            use_hc: true,
            num_kv_layers: 12,
            num_gdn_layers: 36,
            has_qsa_indexer: true,
            qsa_idx_block_bytes: 1024,
            qsa_indexer_dim: 128,
            gdn_k_heads_local: 4,
            gdn_v_heads_local: 8,
            gdn_k_head_dim: 128,
            gdn_v_head_dim: 128,
            gdn_conv_kernel: 4,
            phys_gdn_slots: 36,
            enable_prefix_cache: true,
            prefix_ratio: onecat_plan::DEFAULT_PREFIX_STATE_VRAM_RATIO,
            max_step_tokens: prefill_chunk,
            max_batch: 32,
            spec_steps: 4,
            spec_rbuf_nmax: 32,
            df_kv_per_block: 0,
            has_dflash2: false,
            mtp_kv_layers: 1,
            min_prepack_workspace_bytes: need_ws,
            prefill_lane_reserve_bytes: 0,
            min_kv_tokens_for_ctx: 0,
        };
        let res = compute_qwen4_kv_budget(&args);
        assert!(
            res.workspace_bytes >= 225 * mib,
            "prefill_chunk={prefill_chunk} budgeted only {} MiB workspace",
            res.workspace_bytes / mib
        );
        assert!(
            res.total_kv_blocks >= 16_384,
            "prefill_chunk={prefill_chunk} left too few KV blocks ({})",
            res.total_kv_blocks
        );
        assert!(
            res.prefix_gdn_slots >= 64,
            "prefill_chunk={prefill_chunk} got only {} GDN prefix slots",
            res.prefix_gdn_slots
        );
        let free_before_prefix = res.avail_kv_bytes + res.prefix_gdn_budget_bytes;
        assert!(res.avail_kv_bytes >= (free_before_prefix * 3) / 4);
    }

    // Tight 16GB GPU gracefully scales down GDN prefix slots without starving KV blocks.
    let tight = compute_qwen4_kv_budget(&Qwen4KvBudgetArgs {
        usable_vram_bytes: (16 * gib * 9) / 10,
        total_vram_bytes: 16 * gib,
        nvlink_full_mesh: true,
        arena_bytes: 10_500 * mib,
        tp_size: 4,
        dcp_size: 2,
        vocab_size: 248_320,
        hidden_size: 2048,
        local_q_heads: 4,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Fp16,
        top_k: 8,
        use_hc: false,
        num_kv_layers: 10,
        num_gdn_layers: 30,
        has_qsa_indexer: false,
        qsa_idx_block_bytes: 1024,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 8,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 20,
        enable_prefix_cache: true,
        prefix_ratio: onecat_plan::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        max_step_tokens: 512,
        max_batch: 16,
        spec_steps: 4,
        spec_rbuf_nmax: 16,
        df_kv_per_block: 0,
        has_dflash2: false,
        mtp_kv_layers: 1,
        min_prepack_workspace_bytes: 128 * mib,
        prefill_lane_reserve_bytes: 0,
        min_kv_tokens_for_ctx: 0,
    });
    let tight_free = tight.avail_kv_bytes + tight.prefix_gdn_budget_bytes;
    assert!(tight.avail_kv_bytes >= (tight_free * 3) / 4);
    assert!(tight.total_kv_blocks >= 4096);
}

#[test]
fn qwen4_prefill_lane_vram_reserve_reduces_kv_blocks_without_underflow() {
    let gib = 1024 * 1024 * 1024usize;
    let mib = 1024 * 1024usize;
    let disabled_args = Qwen4KvBudgetArgs {
        usable_vram_bytes: (32 * gib * 9) / 10,
        total_vram_bytes: 32 * gib,
        nvlink_full_mesh: true,
        arena_bytes: 10_500 * mib,
        tp_size: 4,
        dcp_size: 2,
        vocab_size: 248_320,
        hidden_size: 2048,
        local_q_heads: 4,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Fp16,
        top_k: 8,
        use_hc: true,
        num_kv_layers: 10,
        num_gdn_layers: 30,
        has_qsa_indexer: true,
        qsa_idx_block_bytes: 1024,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 8,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 20,
        enable_prefix_cache: false,
        prefix_ratio: onecat_plan::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        max_step_tokens: 2048,
        max_batch: 16,
        spec_steps: 7,
        spec_rbuf_nmax: 16,
        df_kv_per_block: 40 * 1024,
        has_dflash2: true,
        mtp_kv_layers: 0,
        min_prepack_workspace_bytes: 0,
        prefill_lane_reserve_bytes: 0,
        min_kv_tokens_for_ctx: 0,
    };
    let disabled = compute_qwen4_kv_budget(&disabled_args);

    let reserve = 384 * mib;
    let enabled_args = Qwen4KvBudgetArgs {
        phys_gdn_slots: 24,
        prefill_lane_reserve_bytes: reserve,
        ..disabled_args
    };
    let enabled = compute_qwen4_kv_budget(&enabled_args);
    assert!(enabled.avail_kv_bytes < disabled.avail_kv_bytes);
    assert!(enabled.total_kv_blocks < disabled.total_kv_blocks);
    // Exact reservation accounting: disabled - enabled == reserve + 4 extra physical GDN slots.
    let extra_gdn = enabled.gdn_phys_vram_bytes - disabled.gdn_phys_vram_bytes;
    assert_eq!(
        disabled.avail_kv_bytes - enabled.avail_kv_bytes,
        reserve + extra_gdn
    );

    // Oversized reserve saturates cleanly to 0 blocks (zero underflow panic).
    let starved = compute_qwen4_kv_budget(&Qwen4KvBudgetArgs {
        prefill_lane_reserve_bytes: 64 * gib,
        ..disabled_args
    });
    assert_eq!(starved.avail_kv_bytes, 0);
    assert_eq!(starved.total_kv_blocks, 0);
}

#[test]
fn rsi_0057_qwen4_c64_16gb_logical_gdn_slots_never_starve_spec_verify() {
    // 16 GiB C64 with df_max_batch=32, k=7, lane=4:
    // 64 active sequences + 32*(7+1)=256 verify scratch + 8 headroom = 328 logical slots,
    // leaving 328 - 64 = 264 >= 256 free logical slots while keeping phys_slots = 72 (0 extra VRAM).
    let (usable, phys) = super::compute_qwen4_gdn_slots(64, 7, 32, 4, true);
    assert_eq!(usable, 328);
    assert_eq!(phys, 72);
    assert!(usable - 64 >= 32 * 8);

    // 32 GiB C64 with df_max_batch=64, k=7, lane=4: 64 + 64*8 + 8 = 584 logical, 72 physical.
    let (u32, p32) = super::compute_qwen4_gdn_slots(64, 7, 64, 4, true);
    assert_eq!(u32, 584);
    assert_eq!(p32, 72);
    assert!(u32 - 64 >= 64 * 8);

    // Spec disabled: usable == phys == max_batch + 4 + lane.
    let (u0, p0) = super::compute_qwen4_gdn_slots(64, 0, 0, 4, false);
    assert_eq!(u0, 72);
    assert_eq!(p0, 72);
}

#[test]
fn flash_next_df7_32gb_c4_int8_fits_4x128k_and_c1_fp16_fits_262k() {
    let mib = 1024 * 1024usize;
    // Exact Flash-Next NVFP4 + DFlash2 rank0 geometry (31.73 GiB V100, 90% usable = 29,243 MiB).
    let base = Qwen4KvBudgetArgs {
        usable_vram_bytes: 29_243 * mib,
        total_vram_bytes: 32 * 1024 * mib,
        nvlink_full_mesh: true,
        arena_bytes: 21_782 * mib,
        tp_size: 4,
        dcp_size: 2,
        vocab_size: 248_320,
        hidden_size: 2560,
        local_q_heads: 6,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        top_k: 10,
        use_hc: true,
        num_kv_layers: 12,
        num_gdn_layers: 36,
        has_qsa_indexer: true,
        qsa_idx_block_bytes: 1024,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 12,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 12,
        enable_prefix_cache: true,
        prefix_ratio: onecat_plan::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        max_step_tokens: 4096,
        max_batch: 4,
        spec_steps: 7,
        spec_rbuf_nmax: 4,
        df_kv_per_block: 5 * 2 * (16 * 2 * 128 + 16 * 2 * 4),
        has_dflash2: true,
        mtp_kv_layers: 0,
        min_prepack_workspace_bytes: 225 * mib,
        prefill_lane_reserve_bytes: 1270 * mib,
        min_kv_tokens_for_ctx: 139_264,
    };
    let c4_int8 = compute_qwen4_kv_budget(&base);
    let c4_tokens = c4_int8.total_kv_blocks.saturating_sub(1) * 16;
    assert!(
        c4_tokens >= 4 * 131_072,
        "Flash-Next DF7 C4 INT8 must fit 4x128K (>=524288 tokens), got {c4_tokens}"
    );
    assert!(c4_int8.prefix_gdn_slots >= 8);

    // C1/C2 FP16 (max_context = 262,144) must fit full 262K without truncation.
    let c2_fp16 = compute_qwen4_kv_budget(&Qwen4KvBudgetArgs {
        kv_codec: KvCodecKind::Fp16,
        max_batch: 2,
        spec_rbuf_nmax: 2,
        phys_gdn_slots: 10,
        df_kv_per_block: 5 * 2 * (16 * 2 * 128 * 2),
        min_kv_tokens_for_ctx: 262_144,
        ..base
    });
    let c2_tokens = c2_fp16.total_kv_blocks.saturating_sub(1) * 16;
    assert!(
        c2_tokens >= 262_144,
        "Flash-Next DF7 C2 FP16 must fit 262K max_context, got {c2_tokens}"
    );
    assert!(c2_fp16.prefix_gdn_slots >= 8);
}

#[test]
fn issue_1930_tp4_16gb_pcie_skips_hc_m8_and_budgets_kv_cleanly() {
    let gib = 1024 * 1024 * 1024usize;
    let mib = 1024 * 1024usize;
    // 4x V100-16GB PCIe (`nvlink_full_mesh = false`) running Qwen4-35B-A3B NVFP4 (~7.14 GiB arena).
    let pcie16 = compute_qwen4_kv_budget(&Qwen4KvBudgetArgs {
        usable_vram_bytes: (16 * gib * 9) / 10,
        total_vram_bytes: 16 * gib,
        nvlink_full_mesh: false,
        arena_bytes: 7311 * mib,
        tp_size: 4,
        dcp_size: 2,
        vocab_size: 248_320,
        hidden_size: 2048,
        local_q_heads: 4,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Fp8E4m3,
        top_k: 8,
        use_hc: true,
        num_kv_layers: 10,
        num_gdn_layers: 30,
        has_qsa_indexer: true,
        qsa_idx_block_bytes: 1024,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 8,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 12,
        enable_prefix_cache: true,
        prefix_ratio: onecat_plan::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        max_step_tokens: 2048,
        max_batch: 8,
        spec_steps: 4,
        spec_rbuf_nmax: 8,
        df_kv_per_block: 0,
        has_dflash2: false,
        mtp_kv_layers: 1,
        min_prepack_workspace_bytes: 64 * mib,
        prefill_lane_reserve_bytes: 0,
        min_kv_tokens_for_ctx: 32_768,
    });
    assert!(
        pcie16.total_kv_blocks >= 4096,
        "4x16GB PCIe Qwen4-35B NVFP4 must retain ample KV blocks, got {}",
        pcie16.total_kv_blocks
    );
    // Skipping optional 658 MiB HC M8 on <24 GiB PCIe leaves strictly more KV than 32 GiB PCIe's
    // HC M8 charge at the same usable_vram_bytes.
    let pcie32_charge = compute_qwen4_kv_budget(&Qwen4KvBudgetArgs {
        usable_vram_bytes: (16 * gib * 9) / 10,
        total_vram_bytes: 32 * gib,
        nvlink_full_mesh: false,
        arena_bytes: 7311 * mib,
        tp_size: 4,
        dcp_size: 2,
        vocab_size: 248_320,
        hidden_size: 2048,
        local_q_heads: 4,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Fp8E4m3,
        top_k: 8,
        use_hc: true,
        num_kv_layers: 10,
        num_gdn_layers: 30,
        has_qsa_indexer: true,
        qsa_idx_block_bytes: 1024,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 8,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 12,
        enable_prefix_cache: true,
        prefix_ratio: onecat_plan::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        max_step_tokens: 2048,
        max_batch: 8,
        spec_steps: 4,
        spec_rbuf_nmax: 8,
        df_kv_per_block: 0,
        has_dflash2: false,
        mtp_kv_layers: 1,
        min_prepack_workspace_bytes: 64 * mib,
        prefill_lane_reserve_bytes: 0,
        min_kv_tokens_for_ctx: 32_768,
    });
    assert!(
        pcie16.runtime_and_scratch_bytes + 512 * mib <= pcie32_charge.runtime_and_scratch_bytes
    );
}

#[test]
fn issue_1951_16gb_nvlink_reserves_post_kv_m8_and_runtime_safety_margin() {
    let mib = 1024 * 1024usize;
    let total_16gb_ecc = 16_150 * mib;
    let arena = 8_274 * mib;
    let mut args = Qwen4KvBudgetArgs {
        usable_vram_bytes: (total_16gb_ecc * 9) / 10,
        total_vram_bytes: total_16gb_ecc,
        nvlink_full_mesh: true,
        arena_bytes: arena,
        tp_size: 4,
        dcp_size: 2,
        vocab_size: 248_320,
        hidden_size: 2048,
        local_q_heads: 4,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        top_k: 8,
        use_hc: true,
        num_kv_layers: 10,
        num_gdn_layers: 30,
        has_qsa_indexer: true,
        qsa_idx_block_bytes: 1024,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 8,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 12,
        enable_prefix_cache: true,
        prefix_ratio: onecat_plan::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        max_step_tokens: 2048,
        max_batch: 4,
        spec_steps: 4,
        spec_rbuf_nmax: 4,
        df_kv_per_block: 0,
        has_dflash2: false,
        mtp_kv_layers: 1,
        min_prepack_workspace_bytes: 64 * mib,
        prefill_lane_reserve_bytes: 710 * mib,
        min_kv_tokens_for_ctx: 196_608,
    };
    let headroom = super::post_kv_physical_headroom_bytes(&args);
    // Must cover ~325 MiB attn/GDN m8 packs + 40 MiB sw_packed + 280 MiB sampler/comm + 768 MiB margin.
    assert!(
        headroom >= 1380 * mib && headroom <= 1550 * mib,
        "got {} MiB",
        headroom / mib
    );
    // Simulate post-load free VRAM on 16GB ECC-ON card after ~600 MiB CUDA/Comm ctx + arena.
    let free_after_load = total_16gb_ecc - arena - 600 * mib;
    let live_cap = arena + free_after_load.saturating_sub(headroom);
    assert!(live_cap < args.usable_vram_bytes);
    args.usable_vram_bytes = args.usable_vram_bytes.min(live_cap);
    let res = compute_qwen4_kv_budget(&args);
    let kv_tokens = res.total_kv_blocks.saturating_sub(1) * 16;
    assert!(
        kv_tokens >= 3 * 196_608,
        "4x16GB NVLink INT8 must still hold >=3x 196K context after safety headroom, got {kv_tokens}"
    );
    assert!(res.prefix_gdn_slots >= 8);
}

#[test]
fn qwen4_extra_post_kv_headroom_accounts_for_1m_dflash2_rope_and_vision_ws() {
    let mib = 1024 * 1024;
    let extra_1m = onecat_plan::post_kv_aux_headroom_bytes(1_048_576, Some(128), true);
    let extra_256k = onecat_plan::post_kv_aux_headroom_bytes(262_144, Some(128), true);
    let extra_text_only = onecat_plan::post_kv_aux_headroom_bytes(1_048_576, None, false);
    assert_eq!(extra_text_only, 0);
    assert_eq!(
        extra_1m,
        (1_048_576 + 16) * 128 * 4 + onecat_plan::VISION_WORKSPACE_HEADROOM_BYTES
    );
    assert!(extra_1m > extra_256k + 380 * mib);
}

#[test]
fn tiered_mtp_charges_the_effective_draft_codec_and_keeps_dcp_shards_aligned() {
    use super::super::tiered_kv::{TieredDraft, compute_qwen4_tiered_kv_geometry, mtp_kv_codec};
    use KvCodecKind::{Fp8E4m3, Fp16, Int8PerTokenHead, Tq4Nc};
    use onecat_plan::{HostKvPlan, HostKvTierMode, compact_kv_page_bytes};

    for codec in [Fp16, Fp8E4m3, Int8PerTokenHead, Tq4Nc] {
        for dcp in [1, 2] {
            let target = compact_kv_page_bytes(16, 1, 256, codec);
            let draft = compact_kv_page_bytes(16, 1, 256, mtp_kv_codec(codec, dcp, true));
            let stride = 12 * target + draft;
            let geometry = |bytes, resident, native| {
                let plan = HostKvPlan {
                    mode: HostKvTierMode::UnifiedActiveSparse,
                    active_host_bytes_per_rank: bytes as u64,
                    total_virtual_blocks: 100_000,
                    ..Default::default()
                };
                compute_qwen4_tiered_kv_geometry(
                    &plan,
                    3 << 30,
                    native,
                    12,
                    16,
                    target,
                    dcp,
                    1024,
                    1,
                    if resident { draft / dcp } else { 0 },
                    (!resident).then_some(TieredDraft {
                        page_bytes: draft,
                        min_hot: 1024,
                        target_floor: 1024,
                    }),
                )
            };
            let limit = 30_000 * stride;
            let (blocks, hot, draft_hot) = geometry(limit, false, 1024).unwrap();
            assert_eq!(blocks, 30_000 * dcp);
            assert_eq!(hot % dcp, 0);
            assert_eq!(draft_hot, hot);
            assert_eq!(geometry(limit - 1, false, 1024).unwrap().0, blocks - dcp);
            assert!(geometry(limit, false, blocks).is_none());
            // When RAM binds, keeping the draft on GPU wins. When index VRAM
            // binds, tiering it gives strictly more room in the same budget.
            assert!(geometry(limit, true, 1024).unwrap().0 > blocks);
            let large = 32usize << 30;
            assert!(
                geometry(large, false, 1024).unwrap().0 > geometry(large, true, 1024).unwrap().0
            );
        }
    }
}

#[test]
fn draft_layout_requires_one_indexed_layer_and_strict_capacity_growth() {
    use super::super::{mtp_weights::tier_min_hot_pages, tiered_kv::select_draft_layout};

    let required = |layers, indexed| tier_min_hot_pages(layers, indexed, 4096, 16, 4, 4, 129);
    let min_hot = required(1, true);
    assert_eq!(min_hot, Some(4 * 5 * 129));
    assert_eq!(tier_min_hot_pages(1, true, 4097, 16, 1, 1, 129), Some(259));
    assert_eq!(tier_min_hot_pages(1, true, 4096, 0, 32, 4, 129), None);
    assert_eq!(
        tier_min_hot_pages(1, true, 4096, 16, usize::MAX, 4, 129),
        None
    );
    assert_eq!(
        tier_min_hot_pages(1, true, 4096, 16, 32, usize::MAX, 129),
        None
    );
    let resident = Some((10_000, 6_000, 0));
    let larger = Some((12_000, 6_000, 6_000));
    for min in [required(0, false), required(1, false), required(2, true)] {
        assert_eq!(min, None);
    }
    assert_eq!(select_draft_layout(resident, larger), larger);
    let fewer_hot = Some((12_000, 5_999, 20_640));
    assert_eq!(select_draft_layout(resident, fewer_hot), resident);
    let as_large = Some((10_000, 7_000, 7_000));
    assert_eq!(select_draft_layout(resident, as_large), resident);
    assert_eq!(select_draft_layout(larger, resident), larger);
    assert_eq!(select_draft_layout(None, larger), larger);
    assert_eq!(select_draft_layout(resident, None), resident);
    assert_eq!(select_draft_layout(None, None), None);
}

/// Flash-Next on four V100-32GB for 32 requests: the draft's worst round needs far more pages than
/// the target has on the GPU. It gets them, for a small part of what as many of the target's cost.
#[test]
fn a_tiered_draft_gets_its_own_number_of_hot_pages() {
    use super::super::tiered_kv::{TieredDraft, compute_qwen4_tiered_kv_geometry};
    use onecat_plan::{HostKvPlan, HostKvTierMode, compact_kv_page_bytes};

    let page = |codec| compact_kv_page_bytes(16, 1, 256, codec);
    let (target, draft) = (page(KvCodecKind::Fp16), page(KvCodecKind::Int8PerTokenHead));
    let (avail, index, dcp) = (2_238usize << 20, 256, 2);
    let plan = HostKvPlan {
        mode: HostKvTierMode::UnifiedActiveSparse,
        active_host_bytes_per_rank: 45 << 30,
        total_virtual_blocks: 100_000,
        ..Default::default()
    };
    let geometry = |resident, tiered| {
        let args = (&plan, avail, 1_024, 12, 16, target, dcp, index, 1);
        let (p, a, n, l, b, t, d, i, m) = args;
        compute_qwen4_tiered_kv_geometry(p, a, n, l, b, t, d, i, m, resident, tiered)
    };
    let (blocks, hot, none) = geometry(draft / dcp, None).unwrap();
    assert_eq!(none, 0);
    let min_hot = 32 * 5 * 129;
    let tiered = |min_hot| {
        let page_bytes = draft;
        geometry(
            0,
            Some(TieredDraft {
                page_bytes,
                min_hot,
                target_floor: hot / dcp,
            }),
        )
    };
    let (more, target_hot, draft_hot) = tiered(min_hot).unwrap();
    assert!(more * 10 > 19 * blocks, "{blocks} to {more} blocks");
    assert_eq!(draft_hot, min_hot * dcp);
    assert_eq!(target_hot, hot);
    // Everything together still fits.
    let fixed = (more + 1) * (13 * index + 13 * 8 / dcp + 16);
    let hot_bytes = |blocks: usize, bytes: usize| (blocks / dcp + 1) * bytes;
    let used = fixed + hot_bytes(target_hot, 12 * (target + 20)) + hot_bytes(draft_hot, draft + 20);
    assert!(used + (24 << 20) <= avail, "{used} of {avail} bytes");
    assert!(used + (24 << 20) + dcp * (13 * index + 13 * 8 / dcp + 16) > avail);
    assert_eq!(tiered(avail / draft), None);
    assert_eq!(tiered(usize::MAX), None);
    // A draft that needs no more than the target has the same number.
    let (_, target_hot, draft_hot) = tiered(100).unwrap();
    assert!(target_hot >= hot);
    assert_eq!(target_hot, draft_hot);
}
