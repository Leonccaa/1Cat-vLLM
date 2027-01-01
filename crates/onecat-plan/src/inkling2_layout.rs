// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Single Source of Truth for Inkling-2 Hybrid SWA + Global KV Cache Layout.
//
// Shared by `onecat-plan` (VRAM budgeting) and `onecat-models::inkling2` (arena allocation),
// guaranteeing planner and allocator derive identical visit counts, SWA windows, ring/tail block
// geometries, fixed SWA bytes, and per-block global KV bytes.

use serde::{Deserialize, Serialize};

use crate::KvCodecKind;

/// Inkling-2 loop-controller blend execution selection (PR #1898, Sub-step 1B).
///
/// `Auto` is the production default: the replica resolves the mode from the
/// least free-VRAM headroom across the plan's TP devices at rank construction,
/// so all ranks agree. `Legacy` / `Reference` are deterministic injection points
/// for release-gate and test replays (injected planner input — NOT a runtime
/// env-var knob, per the V2 architecture rules); the fail-closed geometry gate
/// still downgrades an injected `Reference` on unsupported geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopBlendSelection {
    #[default]
    Auto,
    Legacy,
    Reference,
}

/// Canonical resolved KV cache geometry for Inkling-2 hybrid SWA + Global attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inkling2CacheLayout {
    pub global_main_visits: usize,
    pub swa_main_visits: usize,
    pub global_mtp_visits: usize,
    pub swa_mtp_visits: usize,
    pub global_codec: KvCodecKind,
    pub aux_codec: KvCodecKind,
    pub block_size: usize,
    pub local_kv_heads: usize,
    pub head_dim: usize,
    pub max_swa_window: usize,
    pub num_active_rings: usize,
    pub ring_blocks: usize,
    pub num_prefix_slots: usize,
    pub tail_blocks: usize,
    pub swa_ring_total_blocks: usize,
    pub swa_prefix_total_blocks: usize,
    pub main_swa_fixed_bytes: usize,
    pub dspark_swa_fixed_bytes: usize,
    pub total_swa_fixed_bytes: usize,
    pub main_global_bytes_per_block: usize,
    pub dspark_global_bytes_per_block: usize,
    pub total_global_bytes_per_block: usize,
}

impl Inkling2CacheLayout {
    /// Bytes per KV block (K + V payload + optional FP32 scales) for one layer visit.
    #[inline]
    pub const fn bytes_per_block_per_visit(
        block_size: usize,
        local_kv_heads: usize,
        head_dim: usize,
        codec: KvCodecKind,
    ) -> usize {
        codec.bytes_per_block(block_size, local_kv_heads, head_dim)
    }

    /// Exact number of blocks required to cover any unaligned live window `[pos-W, pos)`
    /// across all `pos % block_size` offsets: `ceil(W / block_size) + 1`.
    #[inline]
    pub const fn compute_tail_blocks(max_swa_window: usize, block_size: usize) -> usize {
        if max_swa_window == 0 || block_size == 0 {
            return 0;
        }
        max_swa_window.div_ceil(block_size) + 1
    }

    /// Exact modulo-ring size: `ceil((W + max_chunk) / block_size) + 1`.
    #[inline]
    pub const fn compute_ring_blocks(
        max_swa_window: usize,
        max_chunk: usize,
        block_size: usize,
    ) -> usize {
        if max_swa_window == 0 || block_size == 0 {
            return 0;
        }
        (max_swa_window + max_chunk).div_ceil(block_size) + 1
    }

    /// Resolves the complete, authoritative Inkling-2 cache geometry shared by planner & loader.
    #[allow(clippy::too_many_arguments)]
    pub const fn resolve(
        global_main_visits: usize,
        swa_main_visits: usize,
        global_mtp_visits: usize,
        swa_mtp_visits: usize,
        global_codec: KvCodecKind,
        block_size: usize,
        local_kv_heads: usize,
        head_dim: usize,
        max_swa_window: usize,
        max_chunk: usize,
        max_batch: usize,
        num_prefix_slots: usize,
    ) -> Self {
        let aux_codec = global_codec.aux_swa_codec();
        let num_active_rings = max_batch + 2;
        let ring_blocks = Self::compute_ring_blocks(max_swa_window, max_chunk, block_size);
        let tail_blocks = Self::compute_tail_blocks(max_swa_window, block_size);
        let swa_ring_total_blocks = if ring_blocks > 0 {
            (num_active_rings + 1) * ring_blocks + 1
        } else {
            0
        };
        let swa_prefix_total_blocks = if num_prefix_slots > 0 && tail_blocks > 0 {
            num_prefix_slots * tail_blocks + 1
        } else {
            0
        };
        let aux_bpb =
            Self::bytes_per_block_per_visit(block_size, local_kv_heads, head_dim, aux_codec);
        let global_bpb =
            Self::bytes_per_block_per_visit(block_size, local_kv_heads, head_dim, global_codec);

        let main_swa_fixed_bytes =
            swa_main_visits * (swa_ring_total_blocks + swa_prefix_total_blocks) * aux_bpb;
        let dspark_swa_fixed_bytes =
            swa_mtp_visits * (swa_ring_total_blocks + swa_prefix_total_blocks) * aux_bpb;
        let total_swa_fixed_bytes = main_swa_fixed_bytes + dspark_swa_fixed_bytes;

        let main_global_bytes_per_block = global_main_visits * global_bpb;
        let dspark_global_bytes_per_block = global_mtp_visits * aux_bpb;
        let total_global_bytes_per_block =
            main_global_bytes_per_block + dspark_global_bytes_per_block;

        Self {
            global_main_visits,
            swa_main_visits,
            global_mtp_visits,
            swa_mtp_visits,
            global_codec,
            aux_codec,
            block_size,
            local_kv_heads,
            head_dim,
            max_swa_window,
            num_active_rings,
            ring_blocks,
            num_prefix_slots,
            tail_blocks,
            swa_ring_total_blocks,
            swa_prefix_total_blocks,
            main_swa_fixed_bytes,
            dspark_swa_fixed_bytes,
            total_swa_fixed_bytes,
            main_global_bytes_per_block,
            dspark_global_bytes_per_block,
            total_global_bytes_per_block,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling2_layout_reconciles_fp8_tq4_dspark_prefix_and_unaligned_tail() {
        // Verify tail_blocks covers unaligned intervals for both W=1024 (65) and W=1032 (66).
        assert_eq!(Inkling2CacheLayout::compute_tail_blocks(1024, 16), 65);
        assert_eq!(Inkling2CacheLayout::compute_tail_blocks(1032, 16), 66);

        for &codec in &[KvCodecKind::Fp8E4m3] {
            for &mtp in &[false, true] {
                for &pfx in &[0usize, 16usize] {
                    for &(conc, chunk) in &[(4usize, 512usize), (16, 2048)] {
                        let w = if mtp { 1032 } else { 1024 };
                        let l = Inkling2CacheLayout::resolve(
                            8,
                            40,
                            usize::from(mtp),
                            if mtp { 2 } else { 0 },
                            codec,
                            16,
                            4,
                            128,
                            w,
                            chunk,
                            conc,
                            pfx,
                        );
                        assert_eq!(l.aux_codec, KvCodecKind::Fp8E4m3);
                        assert_eq!(
                            l.total_swa_fixed_bytes,
                            l.main_swa_fixed_bytes + l.dspark_swa_fixed_bytes
                        );
                        assert_eq!(
                            l.total_global_bytes_per_block,
                            l.main_global_bytes_per_block + l.dspark_global_bytes_per_block
                        );
                        assert_eq!(l.main_global_bytes_per_block, 8 * 2 * (8192 + 256));
                        if mtp {
                            assert_eq!(l.dspark_global_bytes_per_block, 2 * (8192 + 256));
                        }
                        if pfx == 0 {
                            assert_eq!(l.swa_prefix_total_blocks, 0);
                        } else {
                            assert_eq!(l.swa_prefix_total_blocks, pfx * l.tail_blocks + 1);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn k8v4_aux_is_fp16_and_block_bytes_are_3264() {
        // K8V4 is global-only; SWA / draft visits stay FP16.
        assert_eq!(KvCodecKind::K8V4.aux_swa_codec(), KvCodecKind::Fp16);
        assert_eq!(
            Inkling2CacheLayout::bytes_per_block_per_visit(16, 1, 128, KvCodecKind::K8V4),
            3264
        );
        let l = Inkling2CacheLayout::resolve(
            13,
            39,
            0,
            2,
            KvCodecKind::K8V4,
            16,
            1,
            128,
            2048,
            512,
            4,
            0,
        );
        assert_eq!(l.global_codec, KvCodecKind::K8V4);
        assert_eq!(l.aux_codec, KvCodecKind::Fp16);
        // Global visits use K8V4 geometry; SWA visits use the FP16 aux geometry.
        assert_eq!(l.main_global_bytes_per_block, 13 * 3264);
        assert_eq!(
            l.main_swa_fixed_bytes,
            39 * (l.swa_ring_total_blocks + l.swa_prefix_total_blocks)
                * Inkling2CacheLayout::bytes_per_block_per_visit(16, 1, 128, KvCodecKind::Fp16)
        );
    }
}
