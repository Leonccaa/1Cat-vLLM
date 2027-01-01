// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Analytic per-GPU FLOPs / memory-traffic estimation for MFU metrics (Issue #2315).

//! Analytic Model-FLOPs-Utilization (MFU) estimation for the single-node engine.
//!
//! Mirrors the V1 Python `vllm/v1/metrics/perf.py` component model (archived): per committed GPU
//! step, estimate FLOPs and host/device read+write bytes attributable **per GPU**, accumulate them
//! into [`MfuCounters`], and expose them on `/metrics` as the V1-compatible counters
//! `vllm:estimated_flops_per_gpu_total`, `vllm:estimated_read_bytes_per_gpu_total`, and
//! `vllm:estimated_write_bytes_per_gpu_total` (see `onecat-serve::metrics_spec`).
//!
//! # Model
//!
//! Per step, with `T = prefill + decode` GPU tokens, `TC = Σ_i q_len_i × kv_len_i` (token-context
//! product from the step descriptor), `TCD` the decode-only token-context product, and
//! `L = logits tokens`:
//!
//! - **FLOPs** (2 per MAC): attention QKV/out projections (`2·D·(2q+2kv)·d·L_kv·T`), attention
//!   scores (`4·q·d·L_kv·TC`, QK+AV), dense SwiGLU FFN (`6·D·DI·L_dense·T`), MoE routed experts
//!   (`6·D·MI·topk·L_moe·T`), MoE shared expert (`6·D·SI·L_moe·T`), unembed (`2·D·V·L`), and a
//!   first-order GDN projection term (`2·D·(gk+gv+D)·L_gdn·T`).
//! - **Reads**: per-step weight traffic (quantization-aware via `quant_bits_per_weight`, MoE routed
//!   weights scaled by `min(T·topk, num_experts)` activated experts — V1's perfect-load-balancing
//!   assumption), activation traffic (V1-faithful dense/routed/shared terms), decode KV-cache reads
//!   (`2·kv·d·kv_bytes·L_kv·TCD`), unembed weights, and GDN recurrent-state reads.
//! - **Writes**: KV-cache writes for every executed token (`2·kv·d·kv_bytes·L_kv·T`), attention and
//!   FFN activation outputs, unembed logits output, GDN state writes.
//!
//! Per-GPU sharding follows V1: layers `//= pp_size`; attention heads and FFN/unembed widths
//! `//= tp_size` (floored, min 1); no expert parallelism in V2, so activated-expert token counts
//! are not divided. Weight bytes per parameter = `quant_bits_per_weight / 8` (includes scale
//! overhead: fp16 16.0, NVFP4 4.5–5.8, MXFP4 4.5, FP8-block 8.16, W4A16/AWQ/GPTQ 4.25, W8A16 8.25,
//! GGUF = checkpoint `avg_bits_per_weight`), falling back to per-scheme defaults when unset.
//! Activations are FP16 (2 B); KV bytes follow the engine `kv_codec`.
//!
//! # Coverage & known gaps (bounded scope, Issue #2315)
//!
//! - Gating: env var `ONECAT_MFU_METRICS` (`1`/`true`, same parsing as `ONECAT_PP_PROFILE`),
//!   default off. When off no estimator is installed, [`MfuShared::snapshot`] yields `None`, and
//!   the `vllm:estimated_*` families are not exported at all (the #1532 registration lesson).
//! - Instrumented paths: the single-node coordinator (`commit_standard_step` + MTP round commits),
//!   i.e. TP/DCP single-host serving. The PP / PD-disaggregated `pp_coordinator_loop` publishes
//!   `None` and is **not yet instrumented**.
//! - MTP: all K+1 target rows per sequence are charged as decode-phase GPU tokens and
//!   GDN state units; drafter-only work (draft passes, MTP-layer weights) is **excluded**.
//! - GDN/linear-attention layers use first-order projections + per-state-token recurrent-state
//!   traffic; conv-state and delta-rule internals are excluded. KV-cache traffic applies to
//!   KV-attention layers only.
//! - Layer taxonomy: attention kinds are read from `layer_types` when present (hybrid GDN models);
//!   otherwise all non-GDN layers count as KV attention. FFN density uses `layer_types` FFN kinds
//!   when present (Mistral5 `E`/`-`), else all-MoE when `num_experts > 0` (V1 default), else all
//!   dense. Router GEMMs and DFlash2 drafter geometry are excluded.
//! - Standard batches are dispatched separately for prefill, decode and grammar jump-forward.
//!   Graph padding is excluded. GDN state uses the per-rank FP32 recurrent matrix.
//! - Decode Context Parallelism (DCP) is not reflected in per-GPU KV-read sharding (conservative).
//! - Host arithmetic takes O(batch size) time and O(1) extra space without GPU synchronization.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_models::{MtpRoundInput, StepInput};
use onecat_plan::{EngineConfig, KvCodecKind, LayerKind, ModelConfig, QuantScheme};

use crate::scheduler::ScheduledSeqMeta;

/// Cumulative per-GPU analytic counters (Issue #2315), exposed on `/metrics` as
/// `vllm:estimated_{flops,read_bytes,write_bytes}_per_gpu_total`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MfuCounters {
    pub flops: u64,
    pub read_bytes: u64,
    pub write_bytes: u64,
}

/// Per-step analytic inputs gathered at a commit point.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MfuStep {
    /// Live target rows dispatched, including rejected verification candidates.
    tokens: u64,
    /// `Σ q_len_i × kv_len_i` over the step's sequences (attention score FLOPs).
    token_context_product: u64,
    /// Decode-only `Σ tokens × kv_len` (KV-cache read traffic).
    decode_context_product: u64,
    /// Tokens requiring unembed/logits computation.
    logits_tokens: u64,
    /// GDN recurrent-state traffic units (active sequences; verified tokens on MTP rounds).
    state_units: u64,
}

/// Immutable per-engine MFU estimation coefficients, pre-sharded for one GPU (TP×PP topology).
#[derive(Debug, Clone)]
pub(crate) struct MfuEstimator {
    // Per-GPU geometry.
    l_kv: f64,
    l_gdn: f64,
    l_moe: f64,
    l_dense: f64,
    d: f64,
    q: f64,
    kv: f64,
    head_dim: f64,
    dense_inter: f64,
    moe_inter: f64,
    top_k: f64,
    n_experts: f64,
    vocab: f64,
    gdn_key_dim: f64,
    gdn_value_dim: f64,
    // Byte sizes.
    weight_byte: f64,
    kv_byte: f64,
    // FLOPs coefficients.
    f_attn_proj: f64,
    f_attn_scores: f64,
    f_dense_ffn: f64,
    f_routed: f64,
    f_shared: f64,
    f_unembed: f64,
    f_gdn: f64,
    // Read coefficients.
    r_attn_w: f64,
    r_attn_qkv_in: f64,
    r_attn_out_in: f64,
    r_dense_w: f64,
    r_dense_acts: f64,
    r_moe_w_per_expert: f64,
    r_routed_acts_per_tok: f64,
    r_shared_w: f64,
    r_shared_acts: f64,
    r_kv_dec: f64,
    r_unembed_w: f64,
    r_unembed_in: f64,
    r_gdn_w: f64,
    r_gdn_state: f64,
    // Write coefficients.
    w_kv: f64,
    w_attn_outs: f64,
    w_dense_outs: f64,
    w_routed_outs_per_act: f64,
    w_shared_outs: f64,
    w_unembed_out: f64,
    w_gdn_state: f64,
}

impl MfuEstimator {
    /// Builds per-GPU coefficients from the model architecture and engine topology.
    pub(crate) fn new(model: &ModelConfig, config: &EngineConfig) -> Self {
        let tp = config.tp_size().max(1);
        let pp = config.pp_size().max(1);

        // Layer taxonomy (see module docs for fallbacks).
        let types = &model.layer_types;
        let has_attn_kinds = types.iter().any(|k| {
            matches!(
                k,
                LayerKind::LinearAttention
                    | LayerKind::FullAttention
                    | LayerKind::QsaAttention
                    | LayerKind::MlaAttention
            )
        });
        let gdn_raw = if has_attn_kinds {
            types
                .iter()
                .filter(|&&k| k == LayerKind::LinearAttention)
                .count()
        } else {
            model.num_gdn_layers()
        };
        let kv_attn_raw = if has_attn_kinds {
            types
                .iter()
                .filter(|&&k| {
                    matches!(
                        k,
                        LayerKind::FullAttention
                            | LayerKind::QsaAttention
                            | LayerKind::MlaAttention
                    )
                })
                .count()
        } else {
            model.num_hidden_layers.saturating_sub(gdn_raw)
        };
        let has_ffn_kinds = types
            .iter()
            .any(|k| matches!(k, LayerKind::MoeFfn | LayerKind::DenseFfn));
        let (moe_raw, dense_raw) = if has_ffn_kinds {
            (
                types.iter().filter(|&&k| k == LayerKind::MoeFfn).count(),
                types.iter().filter(|&&k| k == LayerKind::DenseFfn).count(),
            )
        } else if model.num_experts > 0 {
            (model.num_hidden_layers, 0)
        } else {
            (0, model.num_hidden_layers)
        };

        let l_kv = (kv_attn_raw / pp) as f64;
        let l_gdn = (gdn_raw / pp) as f64;
        let l_moe = (moe_raw / pp) as f64;
        let l_dense = (dense_raw / pp) as f64;

        let heads = model.num_attention_heads.max(1);
        let kv_heads = if model.num_key_value_heads > 0 {
            model.num_key_value_heads
        } else {
            heads
        };
        let d = model.hidden_size.max(1) as f64;
        let q = ((heads / tp).max(1)) as f64;
        let kv = ((kv_heads / tp).max(1)) as f64;
        let head_dim = if model.head_dim > 0 {
            model.head_dim as f64
        } else {
            (model.hidden_size / heads).max(1) as f64
        };
        let dense_inter = ((model.intermediate_size / tp).max(1)) as f64;
        let moe_inter = ((model.moe_intermediate_size / tp).max(1)) as f64;
        let (shared_inter, shared_experts) = if model.shared_expert_intermediate_size > 0 {
            (
                ((model.shared_expert_intermediate_size / tp).max(1)) as f64,
                1.0,
            )
        } else {
            (0.0, 0.0)
        };
        let top_k = model.num_experts_per_tok.max(1) as f64;
        let n_experts = model.num_experts as f64;
        let vocab = ((model.vocab_size / tp).max(1)) as f64;

        // GDN geometry (0 disables the GDN terms).
        let (gdn_key_dim, gdn_value_dim) =
            if model.linear_num_key_heads > 0 && model.linear_key_head_dim > 0 {
                (
                    ((model.linear_num_key_heads / tp).max(1) * model.linear_key_head_dim) as f64,
                    if model.linear_num_value_heads > 0 && model.linear_value_head_dim > 0 {
                        ((model.linear_num_value_heads / tp).max(1) * model.linear_value_head_dim)
                            as f64
                    } else {
                        0.0
                    },
                )
            } else {
                (0.0, 0.0)
            };

        let weight_byte = weight_byte_size(model);
        let act_byte = 2.0; // FP16 activations.
        let kv_byte = kv_byte_size(config.kv_codec);

        let gdn_proj_dim = gdn_key_dim + gdn_value_dim + d;
        // FP32 recurrent matrix per local value head, matching plan::vram_budget.
        let state_bytes = (model.linear_num_value_heads / tp) as f64
            * model.linear_key_head_dim as f64
            * model.linear_value_head_dim as f64
            * 4.0
            * l_gdn;
        Self {
            l_kv,
            l_gdn,
            l_moe,
            l_dense,
            d,
            q,
            kv,
            head_dim,
            dense_inter,
            moe_inter,
            top_k,
            n_experts,
            vocab,
            gdn_key_dim,
            gdn_value_dim,
            weight_byte,
            kv_byte,
            f_attn_proj: 2.0 * d * (2.0 * q + 2.0 * kv) * head_dim * l_kv,
            f_attn_scores: 4.0 * q * head_dim * l_kv,
            f_dense_ffn: 6.0 * d * dense_inter * l_dense,
            f_routed: 6.0 * d * moe_inter * top_k * l_moe,
            f_shared: 6.0 * d * shared_inter * shared_experts * l_moe,
            f_unembed: 2.0 * d * vocab,
            f_gdn: 2.0 * d * gdn_proj_dim * l_gdn,
            r_attn_w: (d * (q + 2.0 * kv) * head_dim * weight_byte
                + q * head_dim * d * weight_byte)
                * l_kv,
            r_attn_qkv_in: d * act_byte * l_kv,
            r_attn_out_in: q * head_dim * act_byte * l_kv,
            r_dense_w: 3.0 * d * dense_inter * weight_byte * l_dense,
            r_dense_acts: (d + 3.0 * dense_inter) * act_byte * l_dense,
            r_moe_w_per_expert: 3.0 * d * moe_inter * weight_byte * l_moe,
            r_routed_acts_per_tok: (d + 3.0 * moe_inter) * act_byte * l_moe,
            r_shared_w: 3.0 * d * shared_inter * weight_byte * shared_experts * l_moe,
            r_shared_acts: (d + 3.0 * shared_inter) * act_byte * shared_experts * l_moe,
            r_kv_dec: 2.0 * kv * head_dim * kv_byte * l_kv,
            r_unembed_w: d * vocab * weight_byte,
            r_unembed_in: d * act_byte,
            r_gdn_w: d * gdn_proj_dim * weight_byte * l_gdn,
            r_gdn_state: state_bytes,
            w_kv: 2.0 * kv * head_dim * kv_byte * l_kv,
            w_attn_outs: ((q + 2.0 * kv) * head_dim + d) * act_byte * l_kv,
            w_dense_outs: (3.0 * dense_inter + d) * act_byte * l_dense,
            w_routed_outs_per_act: (3.0 * moe_inter + d) * act_byte * l_moe,
            w_shared_outs: (3.0 * shared_inter + d) * act_byte * shared_experts * l_moe,
            w_unembed_out: vocab * act_byte,
            w_gdn_state: state_bytes,
        }
    }

    /// Analytic per-step counter delta for one committed GPU step. O(1), host-side only.
    pub(crate) fn step(&self, s: &MfuStep) -> MfuCounters {
        let t = s.tokens as f64;
        let tc = s.token_context_product as f64;
        let tcd = s.decode_context_product as f64;
        let lg = s.logits_tokens as f64;
        let su = s.state_units as f64;
        if t <= 0.0 && lg <= 0.0 && su <= 0.0 {
            return MfuCounters::default();
        }
        let act_tokens = t * self.top_k;
        let activated_experts = act_tokens.min(self.n_experts);

        let flops = self.f_attn_proj * t
            + self.f_attn_scores * tc
            + self.f_dense_ffn * t
            + self.f_routed * t
            + self.f_shared * t
            + self.f_unembed * lg
            + self.f_gdn * t;
        let read_bytes = self.r_attn_w
            + (self.r_attn_qkv_in + self.r_attn_out_in) * t
            + self.r_dense_w
            + self.r_dense_acts * t
            + self.r_moe_w_per_expert * activated_experts
            + self.r_routed_acts_per_tok * act_tokens
            + self.r_shared_w
            + self.r_shared_acts * t
            + self.r_kv_dec * tcd
            + if lg > 0.0 { self.r_unembed_w } else { 0.0 }
            + self.r_unembed_in * lg
            + self.r_gdn_w
            + self.r_gdn_state * su;
        let write_bytes = (self.w_kv + self.w_attn_outs) * t
            + self.w_dense_outs * t
            + self.w_routed_outs_per_act * act_tokens
            + self.w_shared_outs * t
            + self.w_unembed_out * lg
            + self.w_gdn_state * su;

        MfuCounters {
            flops: flops.max(0.0) as u64,
            read_bytes: read_bytes.max(0.0) as u64,
            write_bytes: write_bytes.max(0.0) as u64,
        }
    }

    /// One-line geometry summary for the startup log (evidence per the runtime acceptance
    /// contract: record what the estimator actually charged for).
    pub(crate) fn summary(&self) -> String {
        format!(
            "mfu_layers(kv_attn={l_kv},gdn={l_gdn},moe={l_moe},dense={l_dense}) \
             d={d} q={q} kv={kv} head_dim={head_dim} dense_inter={dense_inter} \
             moe_inter={moe_inter} top_k={top_k} experts={n_experts} vocab={vocab} \
             weight_B={weight_byte} kv_B={kv_byte} gdn(k={gdn_key_dim},v={gdn_value_dim})",
            l_kv = self.l_kv,
            l_gdn = self.l_gdn,
            l_moe = self.l_moe,
            l_dense = self.l_dense,
            d = self.d,
            q = self.q,
            kv = self.kv,
            head_dim = self.head_dim,
            dense_inter = self.dense_inter,
            moe_inter = self.moe_inter,
            top_k = self.top_k,
            n_experts = self.n_experts,
            vocab = self.vocab,
            weight_byte = self.weight_byte,
            kv_byte = self.kv_byte,
            gdn_key_dim = self.gdn_key_dim,
            gdn_value_dim = self.gdn_value_dim,
        )
    }
}

/// Coordinator-side MFU accumulation state, carried on `SharedState`.
///
/// Holds the (optional) estimator plus the three saturating cumulative counters. The estimator is
/// installed once at engine start when `ONECAT_MFU_METRICS` is set; when absent, every recording
/// call is a no-op and [`MfuShared::snapshot`] returns `None`, so `/metrics` exports no
/// `vllm:estimated_*` family at all (the #1532 registration-gating lesson). The coordinator is the
/// only writer and the metrics scrape the only reader, hence relaxed atomics.
#[derive(Default)]
pub(crate) struct MfuShared {
    est: OnceLock<MfuEstimator>,
    flops: AtomicU64,
    read_bytes: AtomicU64,
    write_bytes: AtomicU64,
}

impl MfuShared {
    /// Installs the estimator exactly once at engine start; later installs are ignored.
    pub(crate) fn set_estimator(&self, est: MfuEstimator) {
        let _ = self.est.set(est);
    }

    /// Cumulative snapshot; `None` while estimation is disabled (family not exported).
    pub(crate) fn snapshot(&self) -> Option<MfuCounters> {
        self.est.get()?;
        Some(MfuCounters {
            flops: self.flops.load(Ordering::Relaxed),
            read_bytes: self.read_bytes.load(Ordering::Relaxed),
            write_bytes: self.write_bytes.load(Ordering::Relaxed),
        })
    }

    fn record(&self, delta: MfuCounters) {
        saturating_add(&self.flops, delta.flops);
        saturating_add(&self.read_bytes, delta.read_bytes);
        saturating_add(&self.write_bytes, delta.write_bytes);
    }
}

fn saturating_add(cell: &AtomicU64, delta: u64) {
    let mut cur = cell.load(Ordering::Relaxed);
    while let Err(actual) = cell.compare_exchange_weak(
        cur,
        cur.saturating_add(delta),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = actual;
    }
}

/// Records one committed standard step (prefill chunk and/or decode) into `mfu`. No-op while
/// estimation is disabled.
pub(crate) fn record_standard_step(mfu: &MfuShared, input: &StepInput, seqs: &[ScheduledSeqMeta]) {
    let Some(est) = mfu.est.get() else {
        return;
    };
    let tokens = input.num_tokens.max(0) as u64;
    if tokens == 0 {
        return;
    }
    let (tc_all, tc_decode) = token_context_products(input, seqs);
    mfu.record(est.step(&MfuStep {
        tokens,
        token_context_product: tc_all,
        decode_context_product: tc_decode,
        logits_tokens: input.logit_token_indices.len() as u64,
        state_units: seqs.len() as u64,
    }));
}

/// Records one committed MTP draft+verify round into `mfu`. Verification tokens are the decode-phase
/// GPU work; drafter-only work is excluded (module docs). No-op while estimation is disabled.
pub(crate) fn record_mtp_round(mfu: &MfuShared, round: &MtpRoundInput) {
    let Some(est) = mfu.est.get() else {
        return;
    };
    let n = (round.num_seqs.max(0)) as usize;
    if n == 0 {
        return;
    }
    let width = (round.mtp_steps.max(0)) as u64 + 1;
    let mut tc = 0u64;
    let tri = width.saturating_mul(width + 1) / 2;
    for &base in round.base_kv_lens.iter().take(n) {
        let base = base.max(0) as u64;
        tc = tc.saturating_add(width.saturating_mul(base).saturating_add(tri));
    }
    // Rejected candidates also ran through the target and LM head.
    let verified = width.saturating_mul(n as u64);
    mfu.record(est.step(&MfuStep {
        tokens: verified,
        token_context_product: tc,
        decode_context_product: tc,
        logits_tokens: verified,
        state_units: verified,
    }));
}

/// `Σ q_len_i × kv_len_i` from the step descriptor's varlen layout, falling back to per-sequence
/// `chunk_tokens` when `query_start_loc` is absent.
fn token_context_products(input: &StepInput, seqs: &[ScheduledSeqMeta]) -> (u64, u64) {
    let seq_lens = &input.seq_lens;
    let qsl = &input.query_start_loc;
    let varlen = qsl.len() == seq_lens.len() + 1;
    let mut tc = 0u64;
    let mut decode = 0u64;
    for i in 0..seq_lens.len().min(seqs.len()) {
        let qlen = if varlen {
            qsl[i + 1].saturating_sub(qsl[i]).max(0) as u64
        } else {
            seqs[i].chunk_tokens as u64
        };
        let kvlen = seq_lens[i].max(0) as u64;
        let product = qlen.saturating_mul(kvlen);
        tc = tc.saturating_add(product);
        if input.is_pure_decode || !seqs[i].jump_forward_tokens.is_empty() {
            decode = decode.saturating_add(product);
        }
    }
    (tc, decode)
}

/// Quantization-aware weight bytes per parameter: `quant_bits_per_weight / 8` (includes scale
/// overhead), with per-scheme fallbacks when the bit count is unset.
fn weight_byte_size(model: &ModelConfig) -> f64 {
    let bits = model.quant_bits_per_weight;
    if bits.is_finite() && bits > 0.0 {
        return bits as f64 / 8.0;
    }
    match model.quant_scheme {
        QuantScheme::Fp16 => 2.0,
        QuantScheme::Fp8Block | QuantScheme::W8A16 => 1.0,
        QuantScheme::Mxfp4
        | QuantScheme::Nvfp4
        | QuantScheme::Awq
        | QuantScheme::Gptq
        | QuantScheme::W4A16
        | QuantScheme::GgufNative => 0.5,
    }
}

/// KV-cache bytes per element by engine codec.
///
/// `K8V4` is asymmetric (K INT8 + V NVFP4 with per-group scales), so its
/// per-element size is derived from the exact `bytes_per_block` geometry
/// (3264 B at block 16 / 1 KV head / dim 128) instead of a payload-only
/// `bytes_per_elem_x2()` value; `kv_byte` is used as `2 * kv * d * kv_byte`
/// (K + V planes), so divide the joint block bytes by `2 * block * heads * dim`.
fn kv_byte_size(codec: KvCodecKind) -> f64 {
    match codec {
        KvCodecKind::Fp16 => 2.0,
        KvCodecKind::Int8PerTokenHead | KvCodecKind::Fp8E4m3 => 1.0,
        KvCodecKind::Nvfp4Planar | KvCodecKind::Tq4Nc => 0.5,
        KvCodecKind::K8V4 => codec.bytes_per_block(16, 1, 128) as f64 / (2.0 * 16.0 * 128.0),
    }
}

#[cfg(test)]
#[path = "mfu_tests.rs"]
mod tests;
