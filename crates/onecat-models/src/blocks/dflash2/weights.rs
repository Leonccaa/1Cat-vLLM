// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.2.1 — Shared DFlash2 metadata detection, weight/buffer init, and QPN8 helpers (safe Rust).

use std::ptr;
use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, Event, OnecatGemmFp16Desc, OnecatGemmFp16HmmaDesc,
    OnecatGemmInt8Qpn8Desc, OnecatStream, PinnedBuf, Session,
};
use onecat_plan::KvCodecKind;
use onecat_weights::WeightArena;
use tracing::info;

use crate::LinearWeight;

use super::{
    DFLASH2_CTX_CHUNK_MAX, DFLASH2_MAX_TARGETS, DFlash2HostConfig, DFlash2LayerWeights,
    DFlash2Meta, DFlash2Rope, DFlash2Shared, PackedM8Weight, RopeTableKey, SharedDFlash2Engine,
    SharedDFlash2Rope, df_kv_buffer_layout,
};

pub use super::{detect_dflash2_meta, has_dflash2_weights, parse_dflash2_meta_slice};

impl SharedDFlash2Engine {
    /// Initializes a reusable `SharedDFlash2Engine` from packed `WeightArena` tensors and host config.
    pub fn init(
        sess: &Session,
        arena: &WeightArena,
        meta: &DFlash2Meta,
        host: DFlash2HostConfig,
        stream: OnecatStream,
    ) -> Result<Self> {
        let total_kv_blocks = host.total_kv_blocks;
        let dummy_kv_block = host.dummy_kv_block;
        let dummy_gdn_slot = host.dummy_gdn_slot;
        let phys_dummy_gdn_slot = host.phys_dummy_gdn_slot;
        let max_blocks_per_seq_cap = host.max_blocks_per_seq_cap;
        let mut engine = Self::init_without_kv(sess, arena, meta, host, stream)?;
        engine.attach_kv_caches(
            sess,
            total_kv_blocks,
            dummy_kv_block,
            dummy_gdn_slot,
            phys_dummy_gdn_slot,
            max_blocks_per_seq_cap,
            stream,
        )?;
        Ok(engine)
    }

    /// Phase 1 of two-phase "All-Fixed-First, Size-KV-Last" initialization: allocates ALL fixed
    /// DFlash2 weights, optional FP16->INT8 M8 packs, the RoPE row source, auxiliary tap buffers, draft
    /// scratch, candidate selector, and metadata slabs without allocating context KV caches yet.
    /// Call [`Self::attach_kv_caches`] once the host runner has sized `PagedKvArena` from live VRAM.
    pub fn init_without_kv(
        sess: &Session,
        arena: &WeightArena,
        meta: &DFlash2Meta,
        host: DFlash2HostConfig,
        stream: OnecatStream,
    ) -> Result<Self> {
        Self::init_without_kv_with_rope(sess, arena, meta, host, stream, None)
    }

    pub(crate) fn init_without_kv_with_rope(
        sess: &Session,
        arena: &WeightArena,
        meta: &DFlash2Meta,
        mut host: DFlash2HostConfig,
        stream: OnecatStream,
        shared_rope: Option<SharedDFlash2Rope>,
    ) -> Result<Self> {
        // Apply the canonical architecture-level draft KV codec policy (`Tq4Nc -> Int8PerTokenHead`).
        host.kv_codec = onecat_plan::resolve_dflash2_draft_kv_codec(host.kv_codec, true, false);
        if !matches!(
            host.kv_codec,
            KvCodecKind::Fp16 | KvCodecKind::Fp8E4m3 | KvCodecKind::Int8PerTokenHead
        ) {
            bail!(
                "SharedDFlash2Engine supports fp16, fp8_e4m3, or int8_per_token_head KV codec (got {})",
                host.kv_codec.as_str()
            );
        }
        let tp_size = host.tp_size.max(1);
        let df_num_layers = meta.num_layers;
        let df_hidden = meta.hidden_size;
        if df_hidden != host.hidden_size {
            bail!(
                "DFlash2 hidden_size ({df_hidden}) does not match host hidden_size ({})",
                host.hidden_size
            );
        }
        let df_head_dim = meta.head_dim;
        let df_steps = if host.df_steps == 0 {
            meta.max_steps()
        } else {
            host.df_steps.clamp(1, meta.max_steps())
        };
        let df_max_batch = host.df_max_batch.max(1);
        let mask_token_id = host.mask_token_id.unwrap_or(meta.mask_token_id);
        let target_layer_ids = host
            .target_layer_ids
            .clone()
            .unwrap_or_else(|| meta.target_layer_ids.clone());
        if target_layer_ids.is_empty() || target_layer_ids.len() > DFLASH2_MAX_TARGETS {
            bail!(
                "DFlash2 target_layer_ids count {} out of 1..={DFLASH2_MAX_TARGETS}",
                target_layer_ids.len()
            );
        }

        let max_layer_id = target_layer_ids.iter().copied().max().unwrap_or(0);
        let mut tap_slot_for_layer = vec![-1i8; max_layer_id + 1];
        let mut tap_slot_for_next_layer = vec![-1i8; max_layer_id + 2];
        for (slot, &lid) in target_layer_ids.iter().enumerate() {
            tap_slot_for_layer[lid] = slot as i8;
            tap_slot_for_next_layer[lid + 1] = slot as i8;
        }

        let df_local_q = (meta.num_attention_heads / tp_size).max(1) as i32;
        let df_local_kv = (meta.num_key_value_heads / tp_size).max(1) as i32;
        let df_inter_local = (meta.intermediate_size / tp_size).max(1) as i32;
        if df_hidden % meta.conv_group_size != 0 {
            bail!(
                "DFlash2 hidden_size ({df_hidden}) not divisible by conv_group_size ({})",
                meta.conv_group_size
            );
        }
        let df_conv_num_groups = df_hidden / meta.conv_group_size;

        let fc = LinearWeight::resolve(arena, "dflash2.fc")?;
        let expected_fc_k = (target_layer_ids.len() as i32) * df_hidden;
        let fc_is_k_sharded = tp_size > 1
            && (expected_fc_k % (tp_size as i32)) == 0
            && fc.in_features() == expected_fc_k / (tp_size as i32);
        let m8_fc = pack_m8_single(sess, &fc, stream)?;
        let (_, hidden_norm) = arena.get("dflash2.hidden_norm.weight")?;
        let (_, df_final_norm) = arena.get("dflash2.norm.weight")?;

        let expected_conv_n = 2 * meta.conv_taps * df_conv_num_groups;
        let conv_n_local_expected = if tp_size > 1 && (expected_conv_n % (tp_size as i32)) == 0 {
            Some(expected_conv_n / (tp_size as i32))
        } else {
            None
        };
        let mut conv_proj_sharded_count = 0usize;
        let mut conv_proj_full_count = 0usize;

        let mut df_layers = Vec::with_capacity(df_num_layers);
        for d in 0..df_num_layers {
            let p = format!("dflash2.layers.{d}");
            let q_proj = LinearWeight::resolve(arena, &format!("{p}.self_attn.q_proj"))?;
            let k_proj = LinearWeight::resolve(arena, &format!("{p}.self_attn.k_proj"))?;
            let v_proj = LinearWeight::resolve(arena, &format!("{p}.self_attn.v_proj"))?;
            let o_proj = LinearWeight::resolve(arena, &format!("{p}.self_attn.o_proj"))?;
            let attn_conv_proj =
                LinearWeight::resolve(arena, &format!("{p}.attention_conv.kernel_projection"))?;
            let mlp_conv_proj =
                LinearWeight::resolve(arena, &format!("{p}.mlp_conv.kernel_projection"))?;
            let gate_up_proj = LinearWeight::resolve(arena, &format!("{p}.mlp.gate_up_proj"))?;
            let down_proj = LinearWeight::resolve(arena, &format!("{p}.mlp.down_proj"))?;

            for cp in [&attn_conv_proj, &mlp_conv_proj] {
                let n = cp.out_features();
                if n == expected_conv_n {
                    conv_proj_full_count += 1;
                } else if conv_n_local_expected == Some(n) {
                    conv_proj_sharded_count += 1;
                } else {
                    bail!(
                        "DFlash2 layer {d} conv kernel_projection out_features={n} expected {expected_conv_n} (or {expected_conv_n}/{tp_size})"
                    );
                }
            }

            let (m8_qkv, m8_qkv_ns, m8_kv_ctx, m8_kv_ctx_ns) = if let (
                LinearWeight::Fp16 {
                    weight: qw,
                    n: qn,
                    k: qk,
                },
                LinearWeight::Fp16 {
                    weight: kw,
                    n: kn,
                    k: kk,
                },
                LinearWeight::Fp16 {
                    weight: vw,
                    n: vn,
                    k: vk,
                },
            ) = (&q_proj, &k_proj, &v_proj)
            {
                if *qk == *kk && *qk == *vk {
                    (
                        pack_m8_concat(sess, &[(*qw, *qn), (*kw, *kn), (*vw, *vn)], *qk, stream)?,
                        [*qn, *kn, *vn],
                        pack_m8_concat(sess, &[(*kw, *kn), (*vw, *vn)], *kk, stream)?,
                        [*kn, *vn],
                    )
                } else {
                    (None, [0; 3], None, [0; 2])
                }
            } else {
                (None, [0; 3], None, [0; 2])
            };

            let m8_o = pack_m8_single(sess, &o_proj, stream)?;
            let m8_attn_conv = pack_m8_single(sess, &attn_conv_proj, stream)?;
            let m8_mlp_conv = pack_m8_single(sess, &mlp_conv_proj, stream)?;
            let m8_gate_up = pack_m8_single(sess, &gate_up_proj, stream)?;
            let m8_down = pack_m8_single(sess, &down_proj, stream)?;

            df_layers.push(DFlash2LayerWeights {
                input_layernorm: DevicePtr::from_raw(
                    arena.get(&format!("{p}.input_layernorm.weight"))?.1,
                ),
                post_attention_layernorm: DevicePtr::from_raw(
                    arena
                        .get(&format!("{p}.post_attention_layernorm.weight"))?
                        .1,
                ),
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm_w: DevicePtr::from_raw(
                    arena.get(&format!("{p}.self_attn.q_norm.weight"))?.1,
                ),
                k_norm_w: DevicePtr::from_raw(
                    arena.get(&format!("{p}.self_attn.k_norm.weight"))?.1,
                ),
                attn_conv_base: DevicePtr::from_raw(
                    arena.get(&format!("{p}.attention_conv.base_kernel"))?.1,
                ),
                attn_conv_proj,
                mlp_conv_base: DevicePtr::from_raw(
                    arena.get(&format!("{p}.mlp_conv.base_kernel"))?.1,
                ),
                mlp_conv_proj,
                gate_up_proj,
                down_proj,
                m8_qkv,
                m8_qkv_ns,
                m8_kv_ctx,
                m8_kv_ctx_ns,
                m8_o,
                m8_attn_conv,
                m8_mlp_conv,
                m8_gate_up,
                m8_down,
            });
        }
        if conv_proj_sharded_count > 0 && conv_proj_full_count > 0 {
            bail!(
                "DFlash2 mixed sharded ({conv_proj_sharded_count}) and replicated ({conv_proj_full_count}) conv kernel_projection tensors"
            );
        }
        let conv_proj_is_n_sharded = conv_proj_sharded_count > 0;

        let rope_theta = meta.rope_theta.unwrap_or(host.rope_theta);
        let rope_key =
            RopeTableKey::new(sess.device_id(), host.max_pos, df_head_dim, rope_theta, 1.0);
        let lent_table = shared_rope.and_then(|candidate| candidate.into_matching(rope_key));
        if let Some(table) = &lent_table {
            info!(
                device = sess.device_id(),
                max_pos = host.max_pos,
                head_dim = df_head_dim,
                shared_bytes = table.len(),
                "DFlash2 reuses immutable target RoPE table"
            );
        }

        let mut d_aux_taps = Vec::with_capacity(target_layer_ids.len());
        for _ in 0..target_layer_ids.len() {
            d_aux_taps.push(sess.alloc_buffer(host.max_step_tokens * (df_hidden as usize) * 2)?);
        }
        // R3: sub-chunk `d_aux_cat` / `d_ctx_hidden` to <= 512 tokens (-252 MiB VRAM on H=6144).
        let ctx_chunk_cap = host.max_step_tokens.clamp(1, DFLASH2_CTX_CHUNK_MAX);
        let aux_cat_cols = if fc_is_k_sharded {
            fc.in_features() as usize
        } else {
            target_layer_ids.len() * (df_hidden as usize)
        };
        let d_aux_cat = sess.alloc_buffer(ctx_chunk_cap * aux_cat_cols * 2)?;
        let d_ctx_hidden = sess.alloc_buffer(ctx_chunk_cap * (df_hidden as usize) * 2)?;

        let k1 = df_steps + 1;
        let max_df_toks = df_max_batch * k1;
        let rope = DFlash2Rope::init(
            sess,
            lent_table,
            host.max_pos,
            // A prefill lane's scratch may sub-chunk wider than the main path.
            DFLASH2_CTX_CHUNK_MAX.max(max_df_toks),
            df_head_dim,
            rope_theta,
            stream,
        )?;
        let d_ctx_rope_rows = rope.alloc_step_rows(sess, ctx_chunk_cap)?;
        let d_draft_rope_rows = rope.alloc_step_rows(sess, max_df_toks)?;
        // Split-K counters of the draft attention: one per query head of the largest batch.
        let attn_split_counter_slots = i32::try_from(df_max_batch)? * df_local_q;
        let df_q_dim = (df_local_q * df_head_dim) as usize;
        let df_kv_dim = (df_local_kv * df_head_dim) as usize;
        let df_conv_delta_cols = expected_conv_n as usize;
        let df_conv_local_cols = if conv_proj_is_n_sharded {
            df_conv_delta_cols / tp_size
        } else {
            0
        };
        let gdn_rbuf_nmax = host.max_batch.max(df_max_batch).max(1);

        let meta_slot_elems = max_df_toks
            .max(df_max_batch + 1)
            .max(gdn_rbuf_nmax)
            .max(64)
            .next_multiple_of(64);
        let mut h_df_meta_slab = PinnedBuf::filled(5 * meta_slot_elems, 0i32)?;
        for i in 0..df_max_batch {
            h_df_meta_slab[3 * meta_slot_elems + i] = 1;
        }
        let mut h_ver_meta_slab = PinnedBuf::filled(13 * meta_slot_elems, 0i32)?;
        for i in 0..df_max_batch {
            h_ver_meta_slab[3 * meta_slot_elems + i] = 1;
            h_ver_meta_slab[7 * meta_slot_elems + i] = host.dummy_gdn_slot;
            h_ver_meta_slab[8 * meta_slot_elems + i] = host.phys_dummy_gdn_slot;
            h_ver_meta_slab[10 * meta_slot_elems + i] = -1;
        }
        for i in 0..max_df_toks {
            h_ver_meta_slab[11 * meta_slot_elems + i] = host.dummy_gdn_slot;
        }

        // Generalized fused all-layer context KV QPN8 GEMM for `df_hidden % 128 == 0` across
        // FP16 / INT8_PER_TOKEN_HEAD / FP8_E4M3 and `df_head_dim in {64, 128}` (Qwen4/Qwen3.8/GLM-5.4).
        let total_ctx_kv_n = df_num_layers * 2 * df_kv_dim;
        let m8_all_ctx_kv = if matches!(
            host.kv_codec,
            KvCodecKind::Fp16 | KvCodecKind::Int8PerTokenHead | KvCodecKind::Fp8E4m3
        ) && (df_head_dim == 64 || df_head_dim == 128)
            && (df_hidden % 128) == 0
            && total_ctx_kv_n.is_multiple_of(32)
        {
            pack_all_ctx_kv_qpn8(sess, &df_layers, df_kv_dim, df_hidden, stream)?
        } else {
            None
        };
        let d_ctx_kv_all = sess.alloc_buffer(if m8_all_ctx_kv.is_some() {
            max_df_toks * total_ctx_kv_n * 2
        } else {
            0
        })?;

        let kv_codec = host.kv_codec.to_ffi();
        let kv_scratch_rows = ctx_chunk_cap.max(max_df_toks);
        let is_rank0 = host.rank == 0;
        let shared = Arc::new(DFlash2Shared {
            host,
            kv_codec,
            steps: df_steps,
            max_batch: df_max_batch,
            max_df_toks,
            num_layers: df_num_layers,
            hidden_size: df_hidden,
            inter_local: df_inter_local,
            local_q_heads: df_local_q,
            local_kv_heads: df_local_kv,
            head_dim: df_head_dim,
            mask_token_id,
            conv_taps: meta.conv_taps,
            conv_group_size: meta.conv_group_size,
            conv_num_groups: df_conv_num_groups,
            sliding_window: meta.sliding_window,
            is_causal: meta.is_causal,
            fc_is_k_sharded,
            conv_proj_is_n_sharded,
            target_layer_ids,
            tap_slot_for_layer,
            tap_slot_for_next_layer,
            fc,
            m8_fc,
            hidden_norm: DevicePtr::from_raw(hidden_norm),
            final_norm: DevicePtr::from_raw(df_final_norm),
            layers: df_layers,
            rope,
            k_caches: Vec::new(),
            v_caches: Vec::new(),
            df_kv_bytes: 0,
            df_scale_off: 0,
            m8_all_ctx_kv,
        });
        let draft_mask_stride = df_max_batch * df_steps;
        let mut h_mask_row_ids = vec![0i32; (df_steps + 1) * draft_mask_stride];
        for k_tier in 1..=df_steps {
            let k1_tier = k_tier + 1;
            let base = k_tier * draft_mask_stride;
            for s_idx in 0..df_max_batch {
                for j in 0..k_tier {
                    h_mask_row_ids[base + s_idx * k_tier + j] = (s_idx * k1_tier + 1 + j) as i32;
                }
            }
        }
        let d_draft_mask_row_ids = sess.alloc_buffer(h_mask_row_ids.len() * 4)?;
        d_draft_mask_row_ids.copy_from_host_slice(&h_mask_row_ids, stream)?;
        let candidate_selector = crate::blocks::SpecCandidateSelector::try_load(
            sess,
            arena,
            shared.host.rank,
            tp_size,
            shared.host.vocab_size,
            df_hidden,
            df_max_batch,
            df_steps,
            crate::blocks::DEFAULT_SELECTOR_TOP_K,
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        // One slot per sequence state slot: unread rounds carry different sequences.
        let d2h_slots = shared.host.draft_d2h_slots;
        Ok(Self {
            shared,
            d_aux_taps,
            d_aux_cat,
            d_ctx_hidden,
            d_ctx_kv_all,
            ctx_chunk_cap,
            d_ctx_rope_rows,
            d_draft_rope_rows,
            meta_slot_elems,
            d_df_meta_slab: sess.alloc_zeroed(5 * meta_slot_elems * 4, stream)?,
            h_df_meta_slab,
            d_ver_meta_slab: sess.alloc_zeroed(13 * meta_slot_elems * 4, stream)?,
            h_ver_meta_slab,
            ver_meta_safe_ev: Event::new(sess, false)?,
            ver_meta_h2d_done_ev: Event::new(sess, false)?,
            df_meta_h2d_done_ev: Event::new(sess, false)?,
            draft_ids_ready_ev: Event::new(sess, false)?,
            d_draft_residual: sess.alloc_buffer(max_df_toks * (df_hidden as usize) * 4)?,
            d_draft_embed_fp16: sess.alloc_buffer(max_df_toks * (df_hidden as usize) * 2)?,
            d_draft_row_scales: sess.alloc_zeroed(max_df_toks * 4, stream)?,
            d_draft_silu_scratch: sess.alloc_buffer(onecat_ops::spec::silu_mul_scratch_bytes(
                i32::try_from(max_df_toks)?,
                df_inter_local,
            ))?,
            d_draft_attn_split_counters: sess.alloc_zeroed(
                attn_split_counter_slots as usize * std::mem::size_of::<u32>(),
                stream,
            )?,
            attn_split_counter_slots,
            d_draft_hidden: sess.alloc_buffer(max_df_toks * (df_hidden as usize) * 2)?,
            d_draft_conv_delta: sess.alloc_buffer(max_df_toks * df_conv_delta_cols * 2)?,
            d_draft_conv_local: sess.alloc_buffer(max_df_toks * df_conv_local_cols * 2)?,
            d_draft_conv_gather: sess.alloc_buffer(if conv_proj_is_n_sharded {
                max_df_toks * df_conv_delta_cols * 2
            } else {
                0
            })?,
            d_draft_conv_out: sess.alloc_buffer(max_df_toks * (df_hidden as usize) * 2)?,
            d_draft_q: sess.alloc_buffer(max_df_toks * df_q_dim * 2)?,
            d_draft_k: sess.alloc_buffer(kv_scratch_rows * df_kv_dim * 2)?,
            d_draft_v: sess.alloc_buffer(kv_scratch_rows * df_kv_dim * 2)?,
            d_draft_attn_out: sess.alloc_buffer(max_df_toks * df_q_dim * 2)?,
            d_draft_gate_up: sess.alloc_buffer(max_df_toks * 2 * (df_inter_local as usize) * 2)?,
            d_draft_mlp_mid: sess.alloc_buffer(max_df_toks * (df_inter_local as usize) * 2)?,
            d_draft_mask_hidden: sess
                .alloc_buffer(df_max_batch * df_steps * (df_hidden as usize) * 2)?,
            d_draft_mask_row_ids,
            draft_mask_stride,
            d_draft_out_ids: sess.alloc_zeroed(df_max_batch * df_steps * 4, stream)?,
            d_verify_out_ids: sess.alloc_zeroed(df_max_batch * k1 * 4, stream)?,
            h_ver_block_table: PinnedBuf::filled(1, 0i32)?,
            last_uploaded_bt: Vec::new(),
            last_uploaded_bt_row_lens: vec![0usize; df_max_batch],
            last_uploaded_bt_stride: 0,
            scratch_row_active_lens: vec![1usize; df_max_batch.max(64)],
            h_draft_ids: PinnedBuf::filled(df_max_batch * df_steps, 0i32)?,
            h_verify_ids: PinnedBuf::filled(df_max_batch * k1, 0i32)?,
            verify_ids_done: Event::new(sess, false)?,
            sync_launched_in_round: false,
            prev_round_synced_async: false,
            draft_d2h_pending: false,
            last_verify_eff_b: 0,
            last_verify_k: df_steps,
            spec_timer: crate::blocks::SpecGpuTimer::default(),
            candidate_selector,
            draft_ring: None,
            draft_ring_slots: Vec::new(),
            draft_only_graph: false,
            draft_d2h_ring: crate::deepseek_v41::DraftD2hRing::alloc(
                sess,
                d2h_slots,
                if is_rank0 {
                    (df_max_batch * df_steps).max(1)
                } else {
                    0
                },
                0,
            )?,
            ev_draft_compute: Event::new(sess, false)?,
            ev_prev_draft_d2h: Event::new(sess, false)?,
            has_prev_draft_d2h: false,
        })
    }

    /// Phase 2 of two-phase initialization: allocates DFlash2's context KV caches and finalizes
    /// verify block-table and dummy GDN/KV sentinels once the host runner has sized KV from live VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn attach_kv_caches(
        &mut self,
        sess: &Session,
        total_kv_blocks: usize,
        dummy_kv_block: i32,
        dummy_gdn_slot: i32,
        phys_dummy_gdn_slot: i32,
        max_blocks_per_seq_cap: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = Arc::get_mut(&mut self.shared).ok_or_else(|| {
            anyhow::anyhow!(
                "SharedDFlash2Engine::attach_kv_caches called after sharing DFlash2Shared"
            )
        })?;
        let (df_kv_bytes, df_scale_off, df_scale_bytes) = df_kv_buffer_layout(
            total_kv_blocks,
            sh.host.block_size as usize,
            sh.local_kv_heads as usize,
            sh.head_dim as usize,
            sh.host.kv_codec,
        );
        let mut df_k_caches = Vec::with_capacity(sh.num_layers);
        let mut df_v_caches = Vec::with_capacity(sh.num_layers);
        for _ in 0..sh.num_layers {
            df_k_caches.push(sess.alloc_zeroed(df_kv_bytes, stream)?);
            df_v_caches.push(sess.alloc_zeroed(df_kv_bytes, stream)?);
        }
        sh.host.total_kv_blocks = total_kv_blocks;
        sh.host.dummy_kv_block = dummy_kv_block;
        sh.host.dummy_gdn_slot = dummy_gdn_slot;
        sh.host.phys_dummy_gdn_slot = phys_dummy_gdn_slot;
        sh.host.max_blocks_per_seq_cap = max_blocks_per_seq_cap;
        sh.k_caches = df_k_caches;
        sh.v_caches = df_v_caches;
        sh.df_kv_bytes = df_kv_bytes;
        sh.df_scale_off = df_scale_off;

        let df_max_batch = sh.max_batch;
        let max_df_toks = sh.max_df_toks;
        let slot_elems = self.meta_slot_elems;
        for i in 0..df_max_batch {
            self.h_ver_meta_slab[7 * slot_elems + i] = dummy_gdn_slot;
            self.h_ver_meta_slab[8 * slot_elems + i] = phys_dummy_gdn_slot;
        }
        for i in 0..max_df_toks {
            self.h_ver_meta_slab[11 * slot_elems + i] = dummy_gdn_slot;
        }
        let bt_cap = df_max_batch * max_blocks_per_seq_cap.max(1);
        self.h_ver_block_table = PinnedBuf::filled(bt_cap, dummy_kv_block)?;
        self.last_uploaded_bt = vec![0i32; bt_cap];
        self.last_uploaded_bt_row_lens.fill(0);
        self.last_uploaded_bt_stride = 0;

        if sh.host.rank == 0 {
            info!(
                df_layers = sh.num_layers,
                df_hidden = sh.hidden_size,
                df_steps = sh.steps,
                df_max_batch,
                is_causal = sh.is_causal,
                sliding_window = sh.sliding_window,
                kv_codec = sh.host.kv_codec.as_str(),
                df_kv_bytes,
                df_scale_bytes,
                fused_ctx_kv = sh.m8_all_ctx_kv.is_some(),
                fc_k_sharded = sh.fc_is_k_sharded,
                conv_n_sharded = sh.conv_proj_is_n_sharded,
                ctx_chunk_cap = self.ctx_chunk_cap,
                target_layers = ?sh.target_layer_ids,
                mask_token_id = sh.mask_token_id,
                "initialized shared DFlash2 parallel-block speculative engine"
            );
        }
        Ok(())
    }
}

fn pack_all_ctx_kv_qpn8(
    sess: &Session,
    layers: &[DFlash2LayerWeights],
    df_kv_dim: usize,
    df_hidden: i32,
    stream: OnecatStream,
) -> Result<Option<PackedM8Weight>> {
    let mut kv_ptrs = Vec::with_capacity(layers.len() * 2);
    for l in layers {
        if let (
            LinearWeight::Fp16 {
                weight: kw,
                n: kn,
                k: kk,
            },
            LinearWeight::Fp16 {
                weight: vw,
                n: vn,
                k: vk,
            },
        ) = (&l.k_proj, &l.v_proj)
            && *kn as usize == df_kv_dim
            && *vn as usize == df_kv_dim
            && *kk == df_hidden
            && *vk == df_hidden
        {
            kv_ptrs.push(*kw);
            kv_ptrs.push(*vw);
        } else {
            return Ok(None);
        }
    }
    let total_n = (kv_ptrs.len() * df_kv_dim) as i32;
    let chunk_bytes = df_kv_dim * (df_hidden as usize) * 2;
    let tmp = sess.alloc_buffer(kv_ptrs.len() * chunk_bytes)?;
    for (idx, p) in kv_ptrs.iter().enumerate() {
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&tmp, idx * chunk_bytes),
            *p,
            chunk_bytes,
            stream,
        )?;
    }
    let packed = pack_m8_concat(
        sess,
        &[(DevicePtr::from_buf(&tmp), total_n)],
        df_hidden,
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    Ok(packed)
}

pub fn pack_m8_concat(
    sess: &Session,
    slices: &[(DevicePtr, i32)],
    k: i32,
    stream: OnecatStream,
) -> Result<Option<PackedM8Weight>> {
    if slices.is_empty() || slices.len() > 5 || k <= 0 || (k % 128) != 0 {
        return Ok(None);
    }
    let total_n: i32 = slices.iter().map(|&(_, n)| n).sum();
    if total_n <= 0 || (total_n % 32) != 0 {
        return Ok(None);
    }
    let count = slices.len();
    let mut srcs = [DevicePtr::null(); 5];
    let mut ns = [0i32; 5];
    for (i, &(p, n)) in slices.iter().enumerate() {
        srcs[i] = p;
        ns[i] = n;
    }
    let codes = sess.alloc_buffer((total_n as usize) * (k as usize))?;
    let scales_f16 = sess.alloc_buffer(((k / 128) as usize) * (total_n as usize) * 2)?;
    ops_linear::int8_qpn8_quant_pack_fp16(
        &srcs[..count],
        &ns[..count],
        DeviceMutPtr::from_buf(&codes),
        DeviceMutPtr::from_buf(&scales_f16),
        k,
        stream,
    )?;
    Ok(Some(PackedM8Weight {
        codes,
        scales_f16,
        n: total_n,
        k,
    }))
}

pub fn pack_m8_single(
    sess: &Session,
    w: &LinearWeight,
    stream: OnecatStream,
) -> Result<Option<PackedM8Weight>> {
    if let LinearWeight::Fp16 { weight, n, k } = *w {
        pack_m8_concat(sess, &[(weight, n)], k, stream)
    } else {
        Ok(None)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_forward_m8_or_fast(
    w: &LinearWeight,
    packed: Option<&PackedM8Weight>,
    sess: &Session,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    alpha: f32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    if m > 0
        && let Some(pw) = packed
        && (m <= 40 || (m <= 128 && (pw.n >= 4096 || pw.k >= 4096)))
    {
        let outs = [c];
        let ns = [pw.n];
        ops_linear::gemm_int8_qpn8_sm70(
            &OnecatGemmInt8Qpn8Desc {
                a: a.as_ptr(),
                codes: pw.codes.as_ptr(),
                scales_f16: pw.scales_f16.as_ptr(),
                outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs),
                n_list: ns.as_ptr(),
                num_outs: ns.len() as i32,
                ba_weight: ptr::null(),
                b_out: ptr::null_mut(),
                a_out: ptr::null_mut(),
                ba_n: 0,
                m,
                k: pw.k,
                alpha,
            },
            stream,
        )?;
        return Ok(());
    }
    linear_forward_fast(w, sess, a, c, m, alpha, ws_ptr, ws_bytes, stream)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(in crate::blocks) fn linear_forward_fast(
    w: &LinearWeight,
    sess: &Session,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    alpha: f32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    if let LinearWeight::Fp16 { weight, n, k } = *w {
        if m > 0 && m <= 8 && (n % 8) == 0 && (k % 64) == 0 {
            ops_linear::gemm_fp16_hmma_sm70(
                sess,
                &OnecatGemmFp16HmmaDesc {
                    a: a.as_ptr(),
                    b: weight.as_ptr(),
                    c: c.as_mut_ptr(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    m,
                    n,
                    k,
                    alpha,
                },
                stream,
            )?;
            return Ok(());
        }
        if alpha != 1.0 {
            let desc = OnecatGemmFp16Desc {
                a: a.as_ptr(),
                b: weight.as_ptr(),
                bias: ptr::null(),
                c: c.as_mut_ptr(),
                m,
                n,
                k,
                alpha,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
            };
            ops_linear::gemm_fp16(sess, &desc, stream)?;
            return Ok(());
        }
    }
    w.forward(
        sess,
        a.as_ptr(),
        c.as_mut_ptr(),
        m,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )
}
