// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 DSpark5 context KV commit & graph-key helpers.

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::moe as ops_moe;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatMoeRouterSqrtSpDesc, OnecatQuantLayout, OnecatRmsNormDesc,
    OnecatSpecDraftPrepDesc, OnecatStream, Session,
};

use onecat_weights::LinearWeight;

use super::DeepseekV41Rank;
use super::types::{DSPARK_AUX_MAX_TOKS, DSPARK_RING_LEN, DSV41_RMS_EPS, linear_forward_fast};

pub(super) const fn dspark_trimmed_graph_key(batch_size: usize, draft_steps: usize) -> usize {
    1024 + draft_steps * 64 + batch_size
}

pub(super) const fn dspark_greedy_tail_graph_key(batch_size: usize, verify_k: usize) -> usize {
    2048 + verify_k * 64 + batch_size
}

impl DeepseekV41Rank {
    /// Preloads Wave-10c TP8-sharded CUDA modules (QKV chain, main_proj, compressor,
    /// ShGU+Router) before any CUDA Graph capture so CUDA 12 lazy module loading never
    /// races across NVLink P2P polling loops.
    pub(super) fn preload_tp8_sharded_modules(
        &self,
        sess: &Session,
        tp_comm: &Comm,
        stream: OnecatStream,
    ) -> Result<()> {
        let null_p = DevicePtr::null();
        let null_m = DeviceMutPtr::null();
        ops_linear::dense_fp8_qpn8_qkv_chain_tp8_m8(
            sess,
            tp_comm,
            &ops_linear::DenseFp8Qpn8QkvChainArgs {
                x_fp16: null_p,
                wqa_codes: null_p,
                wqa_scales: null_p,
                wkv_codes: null_p,
                wkv_scales: null_p,
                q_norm_w_fp16: null_p,
                wqb_codes: null_p,
                wqb_scales: null_p,
                idx_codes: null_p,
                idx_scales: null_p,
                q_lat_fp16: null_m,
                kv_lat_fp16: null_m,
                q_out_fp16: null_m,
                idx_out_fp16: null_m,
                ws_part_fp32: null_m,
                ws_bytes: 0,
                m: 0,
                block_n: 32,
                block_k: 32,
                norm_eps: DSV41_RMS_EPS,
            },
            stream,
        )?;
        let rt_zero = OnecatMoeRouterSqrtSpDesc {
            num_tokens: 0,
            ..Default::default()
        };
        ops_moe::moe_v41_shared_gu_router_tp8_plan_m8(
            sess,
            tp_comm,
            &ops_moe::MoeV41SharedGuRouterArgs {
                router_desc: &rt_zero,
                shared_gu_codes: null_p,
                shared_gu_scales: null_p,
                shared_mid_fp16: null_m,
                ws_sh_part_fp32: null_m,
                ws_sh_bytes: 0,
                shared_inter: 288,
                block_n: 32,
                block_k: 32,
                swiglu_limit: 10.0,
                out_perm: null_m,
                out_gids: null_m,
                out_goff: null_m,
            },
            stream,
        )?;
        Ok(())
    }

    pub(super) fn run_dspark_ctx_commit_raw(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        count: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(dspark) = &self.dspark else {
            return Ok(());
        };
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();

        let used_tp8_mp = if let Some(c) = tp_comm.filter(|c| {
            c.has_nvlink_p2p()
                && ((c.world_size() == 8 && (1..=8).contains(&count))
                    || (c.world_size() == 4 && (1..=16).contains(&count)))
        }) && let LinearWeight::Fp8 {
            codes,
            scales,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            block_n,
            block_k,
            n,
            k,
        } = dspark.main_proj
            && (block_n & 31) == 0
            && (block_k & 15) == 0
            && ((c.world_size() == 8 && (n & 255) == 0 && (n >> 8) <= 20 && (k & 1023) == 0)
                || (c.world_size() == 4 && (n & 127) == 0 && (n >> 7) <= 40 && (k & 511) == 0))
        {
            ops_linear::dense_fp8_qpn8_tp8_sharded_ag_m8(
                sess,
                c,
                &ops_linear::DenseFp8Qpn8Tp8ShardedAgArgs {
                    a_fp16: DevicePtr::from_buf(&dspark.d_aux_cat),
                    w_codes: codes,
                    w_scales: scales,
                    out_fp16: DeviceMutPtr::from_buf(&self.d_block_in),
                    ws_part_fp32: ws_ptr,
                    ws_bytes,
                    m: count,
                    n,
                    k,
                    block_n,
                    block_k,
                },
                stream,
            )
            .is_ok()
        } else {
            false
        };
        if !used_tp8_mp {
            linear_forward_fast(
                &dspark.main_proj,
                sess,
                DevicePtr::from_buf(&dspark.d_aux_cat),
                DeviceMutPtr::from_buf(&self.d_block_in),
                count,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
        }
        let rope_ptr = DevicePtr::from_buf(&self.window_rope_cache);
        let kv_slice_bytes = ((count.max(1) as usize) * 512 * 2 + 255) & !255;
        let out_ptrs = [
            DeviceMutPtr::from_buf_offset(&self.d_workspace, 0),
            DeviceMutPtr::from_buf_offset(&self.d_workspace, kv_slice_bytes),
            DeviceMutPtr::from_buf_offset(&self.d_workspace, 2 * kv_slice_bytes),
        ];
        let fused_norm_3wkv = dspark.layers.len() == 3
            && self.try_run_dspark_fused_3wkv(
                sess,
                [
                    &dspark.layers[0].wkv,
                    &dspark.layers[1].wkv,
                    &dspark.layers[2].wkv,
                ],
                out_ptrs,
                Some(dspark.main_norm),
                count,
                3 * kv_slice_bytes,
                stream,
            )?;
        let fused_3wkv = if fused_norm_3wkv {
            true
        } else {
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: self.d_block_in.as_ptr(),
                    weight: dspark.main_norm.as_ptr(),
                    output: self.d_block_in.as_mut_ptr(),
                    num_tokens: count,
                    hidden_size: self.hidden_size,
                    eps: DSV41_RMS_EPS,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )?;
            dspark.layers.len() == 3
                && self.try_run_dspark_fused_3wkv(
                    sess,
                    [
                        &dspark.layers[0].wkv,
                        &dspark.layers[1].wkv,
                        &dspark.layers[2].wkv,
                    ],
                    out_ptrs,
                    None,
                    count,
                    3 * kv_slice_bytes,
                    stream,
                )?
        };
        if fused_3wkv && self.head_dim == 512 {
            ops_spec::spec_ctx_prep_ring_3l_fp16(
                &ops_spec::SpecCtxPrepRing3lArgs {
                    kv_raw_ptrs: [
                        DevicePtr::from_buf_offset(&self.d_workspace, 0),
                        DevicePtr::from_buf_offset(&self.d_workspace, kv_slice_bytes),
                        DevicePtr::from_buf_offset(&self.d_workspace, 2 * kv_slice_bytes),
                    ],
                    kv_norm_w_ptrs: [
                        dspark.layers[0].kv_norm,
                        dspark.layers[1].kv_norm,
                        dspark.layers[2].kv_norm,
                    ],
                    ring_ptrs: [
                        DeviceMutPtr::from_buf(&dspark.ctx_rings[0]),
                        DeviceMutPtr::from_buf(&dspark.ctx_rings[1]),
                        DeviceMutPtr::from_buf(&dspark.ctx_rings[2]),
                    ],
                    cos_sin_cache: rope_ptr,
                    state_slots: DevicePtr::from_buf(&dspark.d_ctx_slots),
                    positions: DevicePtr::from_buf(&dspark.d_ctx_positions),
                    count,
                    ring_len: DSPARK_RING_LEN,
                    max_position: self.max_rope_pos,
                    norm_eps: DSV41_RMS_EPS,
                },
                stream,
            )?;
            return Ok(());
        }
        for (li, layer) in dspark.layers.iter().enumerate() {
            let kv_raw_ptr = if fused_3wkv {
                DevicePtr::from_buf_offset(&self.d_workspace, li * kv_slice_bytes)
            } else {
                linear_forward_fast(
                    &layer.wkv,
                    sess,
                    DevicePtr::from_buf(&self.d_block_in),
                    DeviceMutPtr::from_buf(&self.d_kv_latent),
                    count,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                DevicePtr::from_buf(&self.d_kv_latent)
            };
            ops_spec::spec_ctx_prep_ring_fp16(
                &OnecatSpecDraftPrepDesc {
                    kv_raw_fp16: kv_raw_ptr.as_ptr(),
                    kv_norm_w_fp16: layer.kv_norm.as_ptr(),
                    out_kv_fp16: dspark.ctx_rings[li].as_mut_ptr(),
                    cos_sin_cache: rope_ptr.as_typed_ptr::<f32>(),
                    state_slots: DevicePtr::from_buf(&dspark.d_ctx_slots).as_typed_ptr::<i32>(),
                    positions: DevicePtr::from_buf(&dspark.d_ctx_positions).as_typed_ptr::<i32>(),
                    count,
                    head_dim: self.head_dim,
                    ring_len: DSPARK_RING_LEN,
                    max_position: self.max_rope_pos,
                    norm_eps: DSV41_RMS_EPS,
                    ..Default::default()
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// Launches the pre-staged `ctx_commit` CUDA Graph immediately after the verify forward graph
    /// on `stream` with ZERO host sync.
    pub fn dspark_launch_staged_ctx_commit(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        count: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if count == 0 || self.dspark.is_none() {
            return Ok(());
        }
        if let Some(bucket) = self.dspark_ref()?.ctx_runner.select_bucket(count) {
            self.dspark_ref()?
                .ctx_runner
                .launch_bucket(bucket, stream)?;
        } else {
            self.run_dspark_ctx_commit_raw(sess, tp_comm, count as i32, stream)?;
        }
        Ok(())
    }

    /// Projects captured `[count, 3 * 5120]` target aux features through `main_proj` -> `main_norm`
    /// -> 3x `(wkv -> kv_norm -> window_rope -> FP8 QDQ -> ctx_ring[slot, pos % 256])`.
    /// Entries with `state_slots[i] < 0` are cleanly skipped on GPU!
    pub fn dspark_commit_context_kv(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        state_slots: &[i32],
        positions: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let count = state_slots
            .len()
            .min(positions.len())
            .min(DSPARK_AUX_MAX_TOKS);
        if count == 0 || self.dspark.is_none() {
            return Ok(());
        }
        let use_bucket = self.dspark_ref()?.ctx_runner.select_bucket(count);
        let run_count = use_bucket.unwrap_or(count);
        {
            let dspark = self.dspark_mut()?;
            dspark.h_ctx_slots[..count].copy_from_slice(&state_slots[..count]);
            dspark.h_ctx_positions[..count].copy_from_slice(&positions[..count]);
            for i in count..run_count {
                dspark.h_ctx_slots[i] = -1;
                dspark.h_ctx_positions[i] = 0;
            }
            dspark
                .d_ctx_slots
                .copy_from_host_slice(&dspark.h_ctx_slots[..run_count], stream)?;
            dspark
                .d_ctx_positions
                .copy_from_host_slice(&dspark.h_ctx_positions[..run_count], stream)?;
        }
        if let Some(bucket) = use_bucket {
            self.dspark_ref()?
                .ctx_runner
                .launch_bucket(bucket, stream)?;
        } else {
            self.run_dspark_ctx_commit_raw(sess, tp_comm, count as i32, stream)?;
        }
        Ok(())
    }
}
