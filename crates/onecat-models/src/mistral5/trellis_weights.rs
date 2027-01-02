// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Mistral 5 LatentMoE weight binding (MXFP4/NVFP4/LookAtMyQuant trellis).

use std::sync::OnceLock;

use anyhow::{Result, bail};
use onecat_ops::{DevicePtr, OnecatDtype, OnecatQuantLayout, OnecatStream, Session};

use super::types::Mistral5LatentMoEWeights;
use super::weights::{
    PrepackScratch, opt_fp32_ptr, prepack_mxfp4_in_place, prepack_nvfp4_in_place, req_first_ptr,
    req_ptr,
};
use onecat_weights::LinearWeight;
use onecat_weights::WeightArena;

pub(super) fn load_latent_moe_weights(
    sess: &Session,
    arena: &WeightArena,
    prefix: &str,
    is_mtp: bool,
    scratch: &mut PrepackScratch,
    stream: OnecatStream,
) -> Result<Mistral5LatentMoEWeights> {
    let shortcut_read_logit = if is_mtp {
        DevicePtr::null()
    } else {
        opt_fp32_ptr(arena, &format!("{prefix}.shortcut_moe_reader.read_logit"))?
    };
    let (_, shortcut_norm) = req_first_ptr(
        arena,
        &[
            &format!("{prefix}.shortcut_moe_pre_norm.weight"),
            &format!("{prefix}.ffn_norm.weight"),
        ],
        &format!("{prefix} shortcut_norm"),
    )?;
    let is_trellis = arena.has(&format!("{prefix}.experts.w1.codes"));
    let (w1_code_key, w2_code_key) = if is_trellis {
        ("codes", "codes")
    } else {
        ("weight", "weight")
    };
    let (w1_m, w1_p) = req_ptr(arena, &format!("{prefix}.experts.w1.{w1_code_key}"))?;
    let (s1_m, s1_p) = req_ptr(arena, &format!("{prefix}.experts.w1.weight_scale"))?;
    let (w2_m, w2_p) = req_ptr(arena, &format!("{prefix}.experts.w2.{w2_code_key}"))?;
    let (s2_m, s2_p) = req_ptr(arena, &format!("{prefix}.experts.w2.weight_scale"))?;
    if w1_m.shape.len() != 3 || w2_m.shape.len() != 3 {
        bail!(
            "Mistral5 '{prefix}' routed experts expected 3D shapes, got w1={:?} w2={:?}",
            w1_m.shape,
            w2_m.shape
        );
    }
    let (e_cnt, inter_loc, latent) = if is_trellis {
        (
            w1_m.shape[0] as i32,
            w1_m.shape[1] as i32,
            w2_m.shape[1] as i32,
        )
    } else {
        (
            w1_m.shape[0] as i32,
            w1_m.shape[1] as i32,
            (w1_m.shape[2] * 2) as i32,
        )
    };
    if e_cnt <= 0
        || inter_loc <= 0
        || latent <= 0
        || w2_m.shape[0] as i32 != e_cnt
        || (!is_trellis
            && (w2_m.shape[1] as i32 != latent || (w2_m.shape[2] * 2) as i32 != inter_loc))
    {
        bail!(
            "Mistral5 '{prefix}' expert shape mismatch: w1={:?} w2={:?}",
            w1_m.shape,
            w2_m.shape
        );
    }
    let (trellis_codebooks, trellis_rate_id, trellis_words_per_sg, trellis_w2_bit_offset) =
        if is_trellis {
            const SG_BITS: [usize; 5] = [64, 72, 80, 88, 96];
            const SG_WORDS: [i32; 5] = [2, 3, 3, 3, 3];
            let sg_bits = (w1_m.shape[2] * 1024 / latent as i64) as usize;
            let id = SG_BITS
                .iter()
                .position(|&b| b == sg_bits)
                .ok_or_else(|| anyhow::anyhow!("unsupported trellis sg_bits={sg_bits}"))?;
            let w2_off = 0i32;
            (
                req_ptr(arena, "trellis.codebooks")?.1,
                id as i32,
                SG_WORDS[id],
                w2_off,
            )
        } else {
            (DevicePtr::null(), 0, 0, 0)
        };

    let gs1_k = format!("{prefix}.experts.w1.weight_scale_2");
    let gs2_k = format!("{prefix}.experts.w2.weight_scale_2");
    let is_nvfp4 = w1_m.dtype == OnecatDtype::ONECAT_DTYPE_NVFP4_E2M1
        || s1_m.dtype == OnecatDtype::ONECAT_DTYPE_FP8_E4M3
        || arena.has(&gs1_k);

    let (w1_gscales, w2_gscales, scale_mode, owned_bufs) = if is_trellis {
        (DevicePtr::null(), DevicePtr::null(), 2i32, Vec::new())
    } else if !is_nvfp4 {
        let (g1_b, g2_b) = (
            prepack_mxfp4_in_place(
                sess,
                w1_p,
                s1_p,
                (e_cnt, inter_loc, latent),
                scratch,
                stream,
            )?,
            prepack_mxfp4_in_place(
                sess,
                w2_p,
                s2_p,
                (e_cnt, latent, inter_loc),
                scratch,
                stream,
            )?,
        );
        let (g1, g2) = (DevicePtr::from_buf(&g1_b), DevicePtr::from_buf(&g2_b));
        (g1, g2, 0i32, vec![g1_b, g2_b])
    } else {
        if w1_m.layout != OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2 {
            let b1 = (w1_m.nbytes as usize, s1_m.nbytes as usize);
            let b2 = (w2_m.nbytes as usize, s2_m.nbytes as usize);
            for (cp, sp, bytes, dims) in [
                (w1_p, s1_p, b1, (e_cnt, inter_loc, latent)),
                (w2_p, s2_p, b2, (e_cnt, latent, inter_loc)),
            ] {
                prepack_nvfp4_in_place(sess, cp, sp, bytes, dims, scratch, stream)?;
            }
        }
        (
            opt_fp32_ptr(arena, &gs1_k)?,
            opt_fp32_ptr(arena, &gs2_k)?,
            1i32,
            Vec::new(),
        )
    };

    Ok(Mistral5LatentMoEWeights {
        shortcut_read_logit,
        shortcut_norm,
        gate_weight: req_ptr(arena, &format!("{prefix}.gate.weight"))?.1,
        router_biases: opt_fp32_ptr(arena, &format!("{prefix}.router_biases"))?,
        down_proj: LinearWeight::resolve(arena, &format!("{prefix}.routed_expert_down_proj"))?,
        down_rep_cache: OnceLock::new(),
        routed_norm: req_ptr(arena, &format!("{prefix}.routed_expert_norm.weight"))?.1,
        up_proj: LinearWeight::resolve(arena, &format!("{prefix}.routed_expert_up_proj"))?,
        shared_w1: LinearWeight::resolve(arena, &format!("{prefix}.shared_experts.w1"))?,
        shared_w2: LinearWeight::resolve(arena, &format!("{prefix}.shared_experts.w2"))?,
        w1_qcodes: w1_p,
        w1_qscales: s1_p,
        w1_gscales,
        w2_qcodes: w2_p,
        w2_qscales: s2_p,
        w2_gscales,
        scale_mode,
        trellis_codebooks,
        trellis_rate_id,
        trellis_words_per_sg,
        trellis_w2_bit_offset,
        _owned_bufs: owned_bufs,
    })
}
