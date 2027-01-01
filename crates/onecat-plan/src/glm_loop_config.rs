// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — GLM-5.4 (`GlmLoop`) text architecture config & PP4 partition helpers.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// GLM-5.4 Loop Transformer + Absorbed MLA + DSA Indexer architectural parameters.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GlmLoopConfig {
    pub first_k_dense_replace: usize,
    pub loop_prelude_layers: usize,
    pub loop_layers: usize,
    pub loop_cycles: usize,
    pub loop_coda_layers: usize,
    pub loop_swa_window: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    /// Per physical layer (`0..num_hidden_layers`): `true` = `"full"` indexer, `false` = `"shared"`.
    pub indexer_full_mask: Vec<bool>,
}

impl Default for GlmLoopConfig {
    fn default() -> Self {
        Self {
            first_k_dense_replace: 0,
            loop_prelude_layers: 0,
            loop_layers: 0,
            loop_cycles: 1,
            loop_coda_layers: 0,
            loop_swa_window: 128,
            q_lora_rank: 2048,
            kv_lora_rank: 512,
            qk_nope_head_dim: 192,
            qk_rope_head_dim: 64,
            v_head_dim: 256,
            index_n_heads: 32,
            index_head_dim: 128,
            index_topk: 2048,
            indexer_full_mask: Vec::new(),
        }
    }
}

impl GlmLoopConfig {
    pub fn from_json(text: &Value, num_layers: usize) -> Self {
        let u = |k: &str, d: usize| {
            text.get(k)
                .and_then(Value::as_u64)
                .map_or(d, |v| v as usize)
        };
        let indexer_full_mask = text
            .get("indexer_types")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .take(num_layers)
                    .map(|v| v.as_str() == Some("full"))
                    .collect::<Vec<_>>()
            })
            .filter(|v| v.len() == num_layers)
            .unwrap_or_else(|| {
                (0..num_layers)
                    .map(|l| l < 3 || (l >= 6 && (l - 2) % 4 == 0))
                    .collect()
            });
        Self {
            first_k_dense_replace: u("first_k_dense_replace", 3),
            loop_prelude_layers: u("loop_prelude_layers", 26),
            loop_layers: u("loop_layers", 28),
            loop_cycles: u("loop_cycles", 2).max(1),
            loop_coda_layers: u("loop_coda_layers", 24),
            loop_swa_window: u("loop_swa_window", 128),
            q_lora_rank: u("q_lora_rank", 2048),
            kv_lora_rank: u("kv_lora_rank", 512),
            qk_nope_head_dim: u("qk_nope_head_dim", 192),
            qk_rope_head_dim: u("qk_rope_head_dim", 64),
            v_head_dim: u("v_head_dim", 256),
            index_n_heads: u("index_n_heads", 32),
            index_head_dim: u("index_head_dim", 128),
            index_topk: u("index_topk", 2048),
            indexer_full_mask,
        }
    }

    #[inline]
    pub fn effective_num_layers(&self, num_physical_layers: usize) -> usize {
        num_physical_layers + self.loop_cycles.saturating_sub(1) * self.loop_layers
    }

    #[inline]
    pub fn is_full_indexer(&self, layer: usize) -> bool {
        self.indexer_full_mask.get(layer).copied().unwrap_or(false)
    }

    #[inline]
    pub fn is_loop_layer(&self, layer: usize) -> bool {
        layer >= self.loop_prelude_layers && layer < self.loop_prelude_layers + self.loop_layers
    }

    /// Optimal PP4 partition for 78-layer GLM-5.4: `[22, 20, 20, 16]` (`0..21 | 22..41 | 42..61 | 62..77`).
    /// Every stage boundary (`0, 22, 42, 62`) lands on a `full` indexer layer -> ZERO cross-stage topk!
    pub fn default_pp_partition(num_layers: usize, pp_size: usize) -> Vec<usize> {
        if num_layers == 78 && pp_size == 4 {
            return vec![22, 20, 20, 16];
        }
        let base = num_layers / pp_size.max(1);
        let rem = num_layers % pp_size.max(1);
        (0..pp_size.max(1))
            .map(|s| base + usize::from(s < rem))
            .collect()
    }

    /// Computes `(bytes_per_block, cycle1_swa_slot_bytes)` for VRAM KV & prefix-state budgeting.
    pub fn kv_budget_terms(
        &self,
        num_layers: usize,
        pp_size: usize,
        block_size: u64,
        dcp_div: u64,
    ) -> (u64, u64) {
        let part = Self::default_pp_partition(num_layers, pp_size.max(1));
        let max_stage_l = part.iter().copied().max().unwrap_or(22) as u64;
        let max_stage_idx = max_stage_l.div_ceil(4).max(1);
        let bpb = (block_size * (max_stage_l * 672 + max_stage_idx * 136)).div_ceil(dcp_div);
        let slot_bytes = (self.loop_layers.clamp(1, 16) as u64).saturating_mul(144 * 576 * 2);
        (bpb, slot_bytes)
    }

    /// Resolves per-GPU weight bytes for GLM-5.4, preferring exact probed `.1cw` arena bytes
    /// when a packed stage directory is available.
    pub(crate) fn resolve_stage_weights_bytes(
        &self,
        m: &crate::ModelConfig,
        cfg: &crate::EngineConfig,
        probe: Option<crate::accel::OnecwPackProbe>,
        has_dflash2: bool,
    ) -> u64 {
        if let Some(p) = probe.filter(|p| p.arena_bytes > 0) {
            return p.arena_bytes.saturating_add(p.vision_sidecar_bytes);
        }
        self.estimate_max_stage_weights_bytes(m, cfg, has_dflash2)
    }

    /// Exact worst-case per-GPU weight bytes across PP stages (MXFP4 0.53125 B/param routed MoE,
    /// Per-Channel FP8 MLA/shared/dense, FP16 absorbed W_UK/W_UV, stage-specific embed/lm_head/DFlash2).
    pub fn estimate_max_stage_weights_bytes(
        &self,
        m: &crate::ModelConfig,
        cfg: &crate::EngineConfig,
        has_dflash2: bool,
    ) -> u64 {
        let (tp_size, pp_size) = (cfg.tp_size(), cfg.pp_size());
        let tp = tp_size.max(1) as u64;
        let pp = pp_size.max(1);
        let h = m.hidden_size as u64;
        let part = Self::default_pp_partition(m.num_hidden_layers, pp);
        let local_h = (m.num_attention_heads / tp_size.max(1)).max(1) as u64;
        // Per-layer MLA (FP8 q_a, q_b, kv_a, o + FP16 absorbed w_uk, w_uv) + avg indexer.
        let mla_bytes = (self.q_lora_rank as u64) * h
            + local_h
                * ((self.qk_nope_head_dim + self.qk_rope_head_dim) as u64)
                * (self.q_lora_rank as u64)
            + ((self.kv_lora_rank + self.qk_rope_head_dim) as u64) * h
            + local_h * (self.v_head_dim as u64) * h
            + local_h
                * (self.kv_lora_rank as u64)
                * ((self.qk_nope_head_dim + self.v_head_dim) as u64)
                * 2
            + 3 * 1024 * 1024;
        let dense_mlp_bytes = 3 * h * ((m.intermediate_size as u64) / tp);
        let shared_mlp_bytes = 3 * h * ((m.moe_intermediate_size as u64) / tp);
        // MXFP4 E2M1 + UE8M0 (32-elem group): 17 bytes per 32 params (0.53125 B/param).
        let routed_params =
            (m.num_experts as u64) * 3 * h * ((m.moe_intermediate_size as u64) / tp);
        let routed_bytes = (routed_params * 17) / 32;
        let embed_bytes = (m.vocab_size as u64) * h * 2;
        let lm_head_bytes = embed_bytes / tp;
        let dflash2_bytes = if has_dflash2 {
            (960u64 * 1024 * 1024) + if pp > 1 { embed_bytes } else { 0 }
        } else {
            0
        };

        let mut start = 0usize;
        let mut max_stage = 0u64;
        for (stage, &cnt) in part.iter().enumerate() {
            let end = start + cnt;
            let dense_cnt = end.min(self.first_k_dense_replace).saturating_sub(start) as u64;
            let moe_cnt = (cnt as u64).saturating_sub(dense_cnt);
            let mut bytes = dense_cnt * (mla_bytes + dense_mlp_bytes)
                + moe_cnt * (mla_bytes + shared_mlp_bytes + routed_bytes);
            if stage == 0 {
                bytes += embed_bytes;
            }
            if stage + 1 == pp {
                bytes += lm_head_bytes + dflash2_bytes;
            }
            max_stage = max_stage.max(bytes);
            start = end;
        }
        // Small 1% alignment/norm padding overhead.
        max_stage + (max_stage / 100)
    }

    /// Estimates per-GPU aliased activation, chunked DCP (`<= 512`), chunked Indexer (`<= 256`),
    /// fixed 160 MiB workspace, PP4 ring, and optional Stage-last DFlash2 scratch bytes for GLM-5.4.
    ///
    /// Mirrors `GlmLoopRank::new_with_pp` on the VRAM-tight non-loop stages (S0/S3):
    /// - Loop-only buffers (`d_x_entry`, `d_beta_f32`, `d_kv_normed`) are 0 B on S0/S3.
    /// - `d_q_full` aliases Dense FFN (`gate_up + mid`) and MoE shared (`gu + mid + out`).
    /// - `d_q_b` aliases `d_o_peer` (DCP prefill) and `d_attn_out`; `d_o_latent` aliases `d_idx_q`.
    pub(crate) fn estimate_scratch_bytes(
        &self,
        m: &crate::ModelConfig,
        cfg: &crate::EngineConfig,
        dcp_size: usize,
        max_tokens: u64,
        mtp_steps: usize,
    ) -> u64 {
        let tp = cfg.tp_size().max(1) as u64;
        let dcp = dcp_size.max(1) as u64;
        let h = m.hidden_size as u64;
        let local_q = (m.num_attention_heads / cfg.tp_size().max(1)).max(1) as u64;
        let kv_dim = (self.kv_lora_rank + self.qk_rope_head_dim) as u64;
        let q_b_dim = (self.qk_nope_head_dim + self.qk_rope_head_dim).max(self.v_head_dim) as u64;
        let dense_inter = (m.intermediate_size / cfg.tp_size().max(1)) as u64;
        let shared_inter = (m.moe_intermediate_size / cfg.tp_size().max(1)) as u64;

        let dcp_chunk = max_tokens.min(512);
        let peer_slice = (dcp_chunk * local_q * (self.kv_lora_rank as u64) * 2)
            .next_multiple_of(256)
            + (dcp_chunk * local_q * 4).next_multiple_of(256);
        let dcp_o_buf = if dcp > 1 { dcp * peer_slice } else { 0 };
        let q_full = (max_tokens * local_q * kv_dim * 2)
            .max(max_tokens * 3 * dense_inter * 2)
            .max(max_tokens * (3 * shared_inter + h) * 2);
        let q_b_arena = (max_tokens * local_q * q_b_dim * 2).max(dcp_o_buf);
        let o_latent_arena = (max_tokens * local_q * (self.kv_lora_rank as u64) * 2)
            .max(max_tokens * (self.index_n_heads as u64) * (self.index_head_dim as u64) * 2);
        let core_act = max_tokens
            * (3 * h * 2
                + (self.q_lora_rank as u64) * 2
                + kv_dim * 2
                + (self.index_head_dim as u64) * 2
                + (self.index_n_heads as u64) * 6
                + (self.index_topk as u64) * 4
                + (m.num_experts_per_tok as u64) * 8
                + (m.num_experts as u64) * 4
                + h * 4)
            + q_full
            + q_b_arena
            + o_latent_arena;

        let dcp_bufs = if dcp > 1 {
            dcp * dcp_chunk * local_q * kv_dim * 2 + dcp_o_buf
        } else {
            0
        };
        let idx_chunk = max_tokens.min(256);
        let idx_ctx = cfg.max_context.max(131_072) as u64;
        let idx_stride = (idx_ctx / dcp + 4096).min(idx_ctx).next_multiple_of(64);
        let idx_bufs = idx_chunk * idx_stride * 2
            + idx_chunk * (self.index_topk as u64) * 8 * (1 + if dcp > 1 { dcp } else { 0 });

        let workspace = 160 * 1024 * 1024;
        let pp_ring = if cfg.pp_size() > 1 {
            max_tokens.min(4096) * h * 2 * 2
        } else {
            0
        };
        let mtp_extra = if mtp_steps > 0 {
            let local_v = (m.vocab_size as u64).div_ceil(tp);
            let lm_logits = (cfg.max_concurrency.max(16) as u64) * local_v * 4;
            let df_taps = max_tokens * h * 2 * 5;
            lm_logits + df_taps
        } else {
            0
        };
        core_act + dcp_bufs + idx_bufs + workspace + pp_ring + mtp_extra
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use onecat_ops::DeviceInfo;
    use serde_json::json;

    use crate::{EngineConfig, KvCodecKind, ModelConfig, SM70ExecutionPlan};

    fn glm54_model_cfg() -> ModelConfig {
        ModelConfig::from_json_value(&json!({
            "architectures": ["GlmLoopForConditionalGeneration"],
            "model_type": "glm_loop",
            "num_hidden_layers": 78,
            "hidden_size": 6144,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "shared_expert_intermediate_size": 2048,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "head_dim": 256,
            "vocab_size": 154_880,
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "max_position_embeddings": 131_072,
            "quantization_config": { "quant_method": "mxfp4" }
        }))
        .unwrap()
    }

    fn v100_32gb_tp4() -> Vec<DeviceInfo> {
        let total = 34_069_626_880u64;
        let free = 33_600_000_000u64;
        let all_bits = (1u32 << 4) - 1;
        (0..4i32)
            .map(|id| DeviceInfo {
                device_id: id,
                sm_major: 7,
                sm_minor: 0,
                sm_count: 80,
                sm_clock_mhz: 1530,
                mem_clock_mhz: 877,
                total_vram_bytes: total,
                free_vram_bytes: Some(free),
                nvlink_peers_mask: all_bits & !(1u32 << id),
                ecc_uncorrected: 0,
                name: "Tesla V100-SXM2-32GB".to_string(),
            })
            .collect()
    }

    fn write_stage_pack(tag: &str, arena_bytes: u64, with_dflash2: bool) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "onecat_glm_loop_plan_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let mut tensors = vec![json!({
            "name": "layers.0.input_layernorm.weight",
            "offset": 0,
            "nbytes": 12288,
            "dtype": "fp16",
            "layout": "row_major",
            "shape": [6144]
        })];
        let mut meta_bytes = Vec::new();
        if with_dflash2 {
            for v in [5i32, 64, 8, 128, 16384, 5, 16, 1] {
                meta_bytes.extend_from_slice(&v.to_le_bytes());
            }
            tensors.push(json!({
                "name": "dflash2.config_meta",
                "offset": 0,
                "nbytes": 32,
                "dtype": "int32",
                "layout": "row_major",
                "shape": [8]
            }));
            tensors.push(json!({
                "name": "dflash2.fc.weight",
                "offset": 0,
                "nbytes": 256,
                "dtype": "fp16",
                "layout": "row_major",
                "shape": [1]
            }));
        }
        let manifest = serde_json::to_vec(&json!({
            "format": "1cw_v1",
            "model_arch": "glm_loop",
            "rank": 0,
            "world_size": 4,
            "tp_size": 4,
            "pp_size": 4,
            "arena_bytes": arena_bytes,
            "data_bytes": meta_bytes.len() as u64,
            "tensors": tensors
        }))
        .unwrap();
        let mut hdr = [0u8; 80];
        hdr[0..8].copy_from_slice(b"1CW00001");
        hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
        hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
        hdr[16..24].copy_from_slice(&80u64.to_le_bytes());
        hdr[24..32].copy_from_slice(&(manifest.len() as u64).to_le_bytes());
        let data_off = (80u64 + manifest.len() as u64).next_multiple_of(4096);
        hdr[32..40].copy_from_slice(&data_off.to_le_bytes());
        hdr[40..48].copy_from_slice(&(meta_bytes.len() as u64).to_le_bytes());
        let mut buf = Vec::with_capacity(data_off as usize + meta_bytes.len());
        buf.extend_from_slice(&hdr);
        buf.extend_from_slice(&manifest);
        buf.resize(data_off as usize, 0);
        buf.extend_from_slice(&meta_bytes);
        fs::write(dir.join("rank0.1cw"), buf).unwrap();
        dir
    }

    #[test]
    fn glm54_pp4_stage0_and_stage3_keep_prefill_chunk_4096_with_128k_kv() {
        let hw = v100_32gb_tp4();
        let model = glm54_model_cfg();
        // Stage 0 on 4239 (`[25, 16, 17, 20]`): 28.56 GiB weights -> must keep prefill_chunk=4096.
        let s0_dir = write_stage_pack("s0", (28.56 * 1024.0 * 1024.0 * 1024.0) as u64, false);
        let cfg_s0 = EngineConfig {
            pack_dir: s0_dir.clone(),
            stage_layout: crate::StageLayout::uniform(4, 4).unwrap(),
            max_context: 131_072,
            max_concurrency: 16,
            prefill_chunk: 4096,
            gpu_memory_util: 0.95,
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..EngineConfig::default()
        };
        let p0 = SM70ExecutionPlan::resolve(&cfg_s0, &hw, &model).unwrap();
        assert_eq!(p0.prefill_chunk, 4096, "S0 must keep prefill_chunk=4096");
        assert!(
            p0.vram.num_kv_blocks >= 8_193,
            "S0 must keep >= 131K KV blocks, got {}",
            p0.vram.num_kv_blocks
        );
        assert!(
            p0.vram.activation_workspace_bytes < 1024 * 1024 * 1024,
            "S0 scratch should reflect aliased buffers (<1 GiB), got {}",
            p0.vram.activation_workspace_bytes
        );

        // Tighter VRAM util (0.92) still steps prefill_chunk down gracefully rather than OOMing.
        let p0_tight = SM70ExecutionPlan::resolve(
            &EngineConfig {
                gpu_memory_util: 0.92,
                ..cfg_s0.clone()
            },
            &hw,
            &model,
        )
        .unwrap();
        assert!(p0_tight.prefill_chunk < 4096);

        // Stage 3 on 4239: 27.03 GiB weights + DFlash2-5 -> keeps prefill_chunk=4096 & >= 131K KV.
        let s3_dir = write_stage_pack("s3", (27.03 * 1024.0 * 1024.0 * 1024.0) as u64, true);
        let mut model_s3 = model;
        model_s3.has_dflash2 = true;
        let cfg_s3 = EngineConfig {
            pack_dir: s3_dir.clone(),
            mtp_steps: 5,
            ..cfg_s0
        };
        let p3 = SM70ExecutionPlan::resolve(&cfg_s3, &hw, &model_s3).unwrap();
        assert_eq!(p3.prefill_chunk, 4096, "S3 must keep prefill_chunk=4096");
        assert!(p3.vram.num_kv_blocks >= 8_193);

        let _ = fs::remove_dir_all(&s0_dir);
        let _ = fs::remove_dir_all(&s3_dir);
    }
}
