// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Polymorphic MoE layer packing for Qwen4 / Qwen3.8-Flash-Next / Qwen3.5/3.6-MoE:
//   - Per-expert FP8 block (block128 / block32)
//   - Per-expert NVFP4 (Compressed-Tensors `weight_packed` + ModelOpt `weight` + `weight_scale_2`)
//   - Per-expert Dense BF16 / FP16
//   - 3D packed experts (`experts.gate_up_proj` + `experts.down_proj`: BF16 / FP16 / FP8 / NVFP4)
//   - Optional dense MLP fallback layer (when a layer has no routed experts)

use anyhow::{Context, Result, bail};
use onecat_plan::Nvfp4Scales;

use crate::pack_ops::rescale_fp8_e4m3_inplace;
use crate::pack_qwen4::pack_qwen4_moe_3d::{
    prepare_dense_mlp_only, prepare_packed3d_dense, prepare_packed3d_fp8, prepare_packed3d_nvfp4,
    prepare_per_expert_dense, unpack_awq4_raw_store,
};
pub(crate) use crate::pack_qwen4::pack_qwen4_moe_write::write_moe_payload_for_rank;
use crate::pack_qwen4_aux::{append_col_split_tp, row_slice_bytes};
use crate::pack_wna16::{PreparedWna16, concat_wna16};
use crate::scale_planes::encode_scale_planes;
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::bytes_to_f32_raw;

/// Detected MoE expert checkpoint layout on a single decoder/MTP layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Qwen4MoeSourceFmt {
    PerExpertFp8,
    PerExpertNvfp4Ct,
    PerExpertNvfp4Modelopt,
    PerExpertWna16Awq,
    PerExpertDense,
    Packed3dDense,
    Packed3dFp8,
    Packed3dNvfp4,
    DenseMlpOnly,
}

/// Detects the MoE expert storage format under `mlp_prefix` (e.g. `model.layers.0.mlp`).
pub(crate) fn detect_moe_source_fmt(
    store: &RawSafetensorsStore,
    mlp_prefix: &str,
) -> Qwen4MoeSourceFmt {
    let e0 = format!("{mlp_prefix}.experts.0");
    if store.has(&format!("{e0}.gate_proj.qweight")) && store.has(&format!("{e0}.gate_proj.scales"))
    {
        return Qwen4MoeSourceFmt::PerExpertWna16Awq;
    }
    if store.has(&format!("{e0}.gate_proj.weight_packed"))
        && store.has(&format!("{e0}.gate_proj.weight_scale"))
    {
        return Qwen4MoeSourceFmt::PerExpertNvfp4Ct;
    }
    if store.has(&format!("{e0}.gate_proj.weight"))
        && store.has(&format!("{e0}.gate_proj.weight_scale_2"))
        && store.has(&format!("{e0}.gate_proj.weight_scale"))
    {
        return Qwen4MoeSourceFmt::PerExpertNvfp4Modelopt;
    }
    if store.has(&format!("{e0}.gate_proj.weight"))
        && store.has(&format!("{e0}.gate_proj.weight_scale_inv"))
    {
        return Qwen4MoeSourceFmt::PerExpertFp8;
    }
    if store.has(&format!("{e0}.gate_proj.weight")) {
        return Qwen4MoeSourceFmt::PerExpertDense;
    }
    // 3D packed experts (`Qwen3.5/3.6-MoE`: `experts.gate_up_proj` or `experts.gate_up_proj.weight`)
    let gu3 = format!("{mlp_prefix}.experts.gate_up_proj");
    if store.has(&format!("{gu3}_packed")) || store.has(&format!("{gu3}.weight_packed")) {
        return Qwen4MoeSourceFmt::Packed3dNvfp4;
    }
    if store.has(&format!("{gu3}_scale_inv")) || store.has(&format!("{gu3}.weight_scale_inv")) {
        return Qwen4MoeSourceFmt::Packed3dFp8;
    }
    if store.has(&gu3) || store.has(&format!("{gu3}.weight")) {
        return Qwen4MoeSourceFmt::Packed3dDense;
    }
    Qwen4MoeSourceFmt::DenseMlpOnly
}

#[derive(Clone, Copy)]
pub(crate) struct Fp8MoeDims {
    pub(crate) num_experts: usize,
    pub(crate) tp: usize,
    pub(crate) hidden_size: usize,
    pub(crate) moe_inter: usize,
    pub(crate) inter_local: usize,
    pub(crate) nb_local: usize,
    pub(crate) kb_h: usize,
    pub(crate) nb_h: usize,
    pub(crate) kb_local: usize,
    pub(crate) w13_nbytes: u64,
    pub(crate) w2_nbytes: u64,
}

pub(crate) struct Fp8MoeChunk {
    pub(crate) w13_w: Vec<Vec<u8>>,
    pub(crate) w13_s: Vec<Vec<u8>>,
    pub(crate) w2_w: Vec<Vec<u8>>,
    pub(crate) w2_s: Vec<Vec<u8>>,
}

#[derive(Clone, Copy)]
pub(crate) struct Nvfp4MoeDims {
    pub(crate) num_experts: usize,
    pub(crate) tp: usize,
    pub(crate) hidden_size: usize,
    pub(crate) moe_inter: usize,
    pub(crate) inter_local: usize,
    pub(crate) w13_c_nbytes: u64,
    pub(crate) w13_s_nbytes: u64,
    pub(crate) w2_c_nbytes: u64,
    pub(crate) w2_s_nbytes: u64,
}

pub(crate) struct Nvfp4MoeChunk {
    pub(crate) w13_c: Vec<Vec<u8>>,
    pub(crate) w13_s: Vec<Vec<u8>>,
    pub(crate) w13_g: Vec<f32>,
    pub(crate) w2_c: Vec<Vec<u8>>,
    pub(crate) w2_s: Vec<Vec<u8>>,
    pub(crate) w2_g: Vec<f32>,
}

#[derive(Clone, Copy)]
pub(crate) struct Wna16MoeDims {
    pub(crate) num_experts: usize,
    pub(crate) tp: usize,
    pub(crate) hidden_size: usize,
    pub(crate) inter_local: usize,
    pub(crate) ng13: usize,
    pub(crate) ng2: usize,
    pub(crate) has_zp: bool,
    pub(crate) use_qpn: bool,
    pub(crate) layout: &'static str,
    pub(crate) w13_qw_nbytes: u64,
    pub(crate) w13_sc_nbytes: u64,
    pub(crate) w2_qw_nbytes: u64,
    pub(crate) w2_sc_nbytes: u64,
}

pub(crate) struct Wna16MoeChunk {
    pub(crate) w13_qw: Vec<Vec<u8>>,
    pub(crate) w13_sc: Vec<Vec<u8>>,
    pub(crate) w13_qz: Option<Vec<Vec<u8>>>,
    pub(crate) w2_qw: Vec<Vec<u8>>,
    pub(crate) w2_sc: Vec<Vec<u8>>,
    pub(crate) w2_qz: Option<Vec<Vec<u8>>>,
}

pub(crate) struct DenseMoeData {
    pub(crate) num_experts: usize,
    pub(crate) hidden_size: usize,
    pub(crate) inter_local: usize,
    pub(crate) w13_per_rank: Vec<Vec<u8>>,
    pub(crate) w2_per_rank: Vec<Vec<u8>>,
}

/// Prepared polymorphic MoE (or Dense MLP) payload ready for streaming per-rank `.1cw` emission.
pub(crate) enum PreparedMoePayload {
    Fp8Block {
        canon_prefix: String,
        dims: Fp8MoeDims,
        chunks: Vec<Fp8MoeChunk>,
    },
    Nvfp4 {
        canon_prefix: String,
        dims: Nvfp4MoeDims,
        /// Format the chunks' `w13_s` / `w2_s` are in.
        scales: Nvfp4Scales,
        chunks: Vec<Nvfp4MoeChunk>,
    },
    Wna16 {
        canon_prefix: String,
        dims: Wna16MoeDims,
        chunks: Vec<Wna16MoeChunk>,
    },
    DenseExperts {
        canon_prefix: String,
        data: DenseMoeData,
    },
    DenseMlp {
        canon_prefix: String,
        inter_local: usize,
        hidden_size: usize,
        gate_up_per_rank: Vec<Vec<u8>>,
        down_per_rank: Vec<Vec<u8>>,
    },
}

fn read_scalar_f32_raw(store: &RawSafetensorsStore, key: &str) -> Result<f32> {
    let meta = store
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing scalar tensor '{key}'"))?;
    let f32_bytes = bytes_to_f32_raw(meta.dtype, &store.read_tensor(key)?)?;
    if f32_bytes.len() < 4 {
        bail!("scalar tensor '{key}' has {} bytes < 4", f32_bytes.len());
    }
    let mut best = 0.0f32;
    for chunk in f32_bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(*chunk);
        if v.abs() > best.abs() {
            best = v;
        }
    }
    Ok(best)
}

fn read_nvfp4_eff_scale(store: &RawSafetensorsStore, prefix: &str, is_ct: bool) -> Result<f32> {
    if is_ct {
        let k = format!("{prefix}.weight_global_scale");
        if store.has(&k) {
            let raw = read_scalar_f32_raw(store, &k)?;
            Ok(if raw != 0.0 { 1.0 / raw } else { 1.0 })
        } else {
            Ok(1.0)
        }
    } else {
        let k = format!("{prefix}.weight_scale_2");
        if store.has(&k) {
            read_scalar_f32_raw(store, &k)
        } else {
            Ok(1.0)
        }
    }
}

fn prepare_fp8_chunk(
    store: &RawSafetensorsStore,
    base: &str,
    e_start: usize,
    e_end: usize,
    d: Fp8MoeDims,
) -> Result<Fp8MoeChunk> {
    let count = e_end - e_start;
    let mut w13_w: Vec<Vec<u8>> = (0..d.tp)
        .map(|_| Vec::with_capacity(count * 2 * d.inter_local * d.hidden_size))
        .collect();
    let mut w13_s: Vec<Vec<u8>> = (0..d.tp)
        .map(|_| Vec::with_capacity(count * 2 * d.nb_local * d.kb_h * 4))
        .collect();
    let mut w2_w: Vec<Vec<u8>> = (0..d.tp)
        .map(|_| Vec::with_capacity(count * d.hidden_size * d.inter_local))
        .collect();
    let mut w2_s: Vec<Vec<u8>> = (0..d.tp)
        .map(|_| Vec::with_capacity(count * d.nb_h * d.kb_local * 4))
        .collect();

    for e in e_start..e_end {
        let gwk = format!("{base}.{e}.gate_proj.weight");
        let uwk = format!("{base}.{e}.up_proj.weight");
        let gsk = format!("{base}.{e}.gate_proj.weight_scale_inv");
        let usk = format!("{base}.{e}.up_proj.weight_scale_inv");
        let dwk = format!("{base}.{e}.down_proj.weight");
        let dsk = format!("{base}.{e}.down_proj.weight_scale_inv");
        let meta_req = |k: &str| {
            store
                .meta(k)
                .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))
        };
        let (gwm, uwm, gsm, usm, dsm) = (
            meta_req(&gwk)?,
            meta_req(&uwk)?,
            meta_req(&gsk)?,
            meta_req(&usk)?,
            meta_req(&dsk)?,
        );
        let gw_raw = store.read_tensor(&gwk)?;
        let uw_raw = store.read_tensor(&uwk)?;
        let gs_f32 = bytes_to_f32_raw(gsm.dtype, &store.read_tensor(&gsk)?)?;
        let us_f32 = bytes_to_f32_raw(usm.dtype, &store.read_tensor(&usk)?)?;
        let (g_eb, u_eb) = (gwm.dtype.elem_bytes(), uwm.dtype.elem_bytes());
        for r in 0..d.tp {
            let (r_inter, r_nb) = (r * d.inter_local, r * d.nb_local);
            w13_w[r].extend_from_slice(row_slice_bytes(
                &gw_raw,
                &gwm.shape,
                g_eb,
                r_inter,
                d.inter_local,
            )?);
            w13_w[r].extend_from_slice(row_slice_bytes(
                &uw_raw,
                &uwm.shape,
                u_eb,
                r_inter,
                d.inter_local,
            )?);
            w13_s[r].extend_from_slice(row_slice_bytes(&gs_f32, &gsm.shape, 4, r_nb, d.nb_local)?);
            w13_s[r].extend_from_slice(row_slice_bytes(&us_f32, &usm.shape, 4, r_nb, d.nb_local)?);
        }
        let dw_raw = store.read_tensor(&dwk)?;
        append_col_split_tp(&dw_raw, d.hidden_size, d.moe_inter, 1, &mut w2_w)?;
        let ds_f32 = bytes_to_f32_raw(dsm.dtype, &store.read_tensor(&dsk)?)?;
        append_col_split_tp(&ds_f32, d.nb_h, d.kb_local * d.tp, 4, &mut w2_s)?;
    }

    Ok(Fp8MoeChunk {
        w13_w,
        w13_s,
        w2_w,
        w2_s,
    })
}

/// `raw` (`[experts][rows][groups]` e4m3 scale bytes of experts `first_expert..`) in the format
/// `scales`; a row the format cannot hold is an error naming the expert.
fn scales_in_format(
    scales: Nvfp4Scales,
    raw: Vec<u8>,
    first_expert: usize,
    rows: usize,
    groups: usize,
) -> Result<Vec<u8>> {
    match scales {
        Nvfp4Scales::Fp8 => Ok(raw),
        Nvfp4Scales::S6Planes => {
            let experts = raw.len() / (rows * groups);
            let mut planes = Vec::with_capacity(experts * scales.bytes_per_expert(rows, groups)?);
            for (i, expert) in raw.chunks_exact(rows * groups).enumerate() {
                planes.extend(
                    encode_scale_planes(expert, 1, rows, groups)
                        .with_context(|| format!("expert {}", first_expert + i))?,
                );
            }
            Ok(planes)
        }
    }
}

fn prepare_nvfp4_chunk(
    store: &RawSafetensorsStore,
    base: &str,
    e_start: usize,
    e_end: usize,
    d: Nvfp4MoeDims,
    is_ct: bool,
    scales: Nvfp4Scales,
) -> Result<Nvfp4MoeChunk> {
    let count = e_end - e_start;
    let h_half = d.hidden_size / 2;
    let h_grp = d.hidden_size / 16;
    let i_half = d.inter_local / 2;
    let i_grp = d.inter_local / 16;

    let mut w13_c: Vec<Vec<u8>> = (0..d.tp)
        .map(|_| Vec::with_capacity(count * 2 * d.inter_local * h_half))
        .collect();
    let mut w13_s: Vec<Vec<u8>> = (0..d.tp)
        .map(|_| Vec::with_capacity(count * 2 * d.inter_local * h_grp))
        .collect();
    let mut w13_g = Vec::with_capacity(count);
    let mut w2_c: Vec<Vec<u8>> = (0..d.tp)
        .map(|_| Vec::with_capacity(count * d.hidden_size * i_half))
        .collect();
    let mut w2_s: Vec<Vec<u8>> = (0..d.tp)
        .map(|_| Vec::with_capacity(count * d.hidden_size * i_grp))
        .collect();
    let mut w2_g = Vec::with_capacity(count);

    let code_suf = if is_ct { "weight_packed" } else { "weight" };
    for e in e_start..e_end {
        let gp = format!("{base}.{e}.gate_proj");
        let up = format!("{base}.{e}.up_proj");
        let dp = format!("{base}.{e}.down_proj");

        let gck = format!("{gp}.{code_suf}");
        let uck = format!("{up}.{code_suf}");
        let gsk = format!("{gp}.weight_scale");
        let usk = format!("{up}.weight_scale");
        let dck = format!("{dp}.{code_suf}");
        let dsk = format!("{dp}.weight_scale");

        let gcm = store
            .meta(&gck)
            .ok_or_else(|| anyhow::anyhow!("missing '{gck}'"))?;
        let ucm = store
            .meta(&uck)
            .ok_or_else(|| anyhow::anyhow!("missing '{uck}'"))?;
        let gsm = store
            .meta(&gsk)
            .ok_or_else(|| anyhow::anyhow!("missing '{gsk}'"))?;
        let usm = store
            .meta(&usk)
            .ok_or_else(|| anyhow::anyhow!("missing '{usk}'"))?;

        let gc_raw = store.read_tensor(&gck)?;
        let uc_raw = store.read_tensor(&uck)?;
        let mut gs_raw = store.read_tensor(&gsk)?;
        let mut us_raw = store.read_tensor(&usk)?;
        let sg = read_nvfp4_eff_scale(store, &gp, is_ct)?;
        let su = read_nvfp4_eff_scale(store, &up, is_ct)?;
        let common = sg.abs().max(su.abs()).max(1e-30);
        if (sg - common).abs() > 1e-12 {
            rescale_fp8_e4m3_inplace(&mut gs_raw, sg / common);
        }
        if (su - common).abs() > 1e-12 {
            rescale_fp8_e4m3_inplace(&mut us_raw, su / common);
        }
        w13_g.push(common);

        for r in 0..d.tp {
            let r_inter = r * d.inter_local;
            w13_c[r].extend_from_slice(row_slice_bytes(
                &gc_raw,
                &gcm.shape,
                1,
                r_inter,
                d.inter_local,
            )?);
            w13_c[r].extend_from_slice(row_slice_bytes(
                &uc_raw,
                &ucm.shape,
                1,
                r_inter,
                d.inter_local,
            )?);
            w13_s[r].extend_from_slice(row_slice_bytes(
                &gs_raw,
                &gsm.shape,
                1,
                r_inter,
                d.inter_local,
            )?);
            w13_s[r].extend_from_slice(row_slice_bytes(
                &us_raw,
                &usm.shape,
                1,
                r_inter,
                d.inter_local,
            )?);
        }

        let dc_raw = store.read_tensor(&dck)?;
        let ds_raw = store.read_tensor(&dsk)?;
        append_col_split_tp(&dc_raw, d.hidden_size, d.moe_inter / 2, 1, &mut w2_c)?;
        append_col_split_tp(&ds_raw, d.hidden_size, d.moe_inter / 16, 1, &mut w2_s)?;
        w2_g.push(read_nvfp4_eff_scale(store, &dp, is_ct)?);
    }

    let in_format = |raw: Vec<Vec<u8>>, rows: usize, groups: usize| {
        raw.into_iter()
            .map(|rank| scales_in_format(scales, rank, e_start, rows, groups))
            .collect::<Result<Vec<_>>>()
    };
    Ok(Nvfp4MoeChunk {
        w13_c,
        w13_s: in_format(w13_s, 2 * d.inter_local, h_grp).context("w13 scales")?,
        w13_g,
        w2_c,
        w2_s: in_format(w2_s, d.hidden_size, i_grp).context("w2 scales")?,
        w2_g,
    })
}

fn prepare_wna16_chunk(
    store: &RawSafetensorsStore,
    base: &str,
    e_start: usize,
    e_end: usize,
    d: Wna16MoeDims,
) -> Result<Wna16MoeChunk> {
    let count = e_end - e_start;
    let w13_qw_cap = count * 2 * d.inter_local * (d.hidden_size / 2);
    let w13_sc_cap = count * 2 * d.inter_local * d.ng13 * 2;
    let w2_qw_cap = count * d.hidden_size * (d.inter_local / 2);
    let w2_sc_cap = count * d.hidden_size * d.ng2 * 2;
    let mut w13_qw: Vec<Vec<u8>> = (0..d.tp).map(|_| Vec::with_capacity(w13_qw_cap)).collect();
    let mut w13_sc: Vec<Vec<u8>> = (0..d.tp).map(|_| Vec::with_capacity(w13_sc_cap)).collect();
    let mut w13_qz: Option<Vec<Vec<u8>>> = d
        .has_zp
        .then(|| (0..d.tp).map(|_| Vec::with_capacity(w13_sc_cap)).collect());
    let mut w2_qw: Vec<Vec<u8>> = (0..d.tp).map(|_| Vec::with_capacity(w2_qw_cap)).collect();
    let mut w2_sc: Vec<Vec<u8>> = (0..d.tp).map(|_| Vec::with_capacity(w2_sc_cap)).collect();
    let mut w2_qz: Option<Vec<Vec<u8>>> = d
        .has_zp
        .then(|| (0..d.tp).map(|_| Vec::with_capacity(w2_sc_cap)).collect());

    for e in e_start..e_end {
        let g = unpack_awq4_raw_store(store, &format!("{base}.{e}.gate_proj"))?;
        let u = unpack_awq4_raw_store(store, &format!("{base}.{e}.up_proj"))?;
        let dn = unpack_awq4_raw_store(store, &format!("{base}.{e}.down_proj"))?;
        for r in 0..d.tp {
            let row0 = r * d.inter_local;
            let w13_r = concat_wna16(&[
                &g.slice_rows(row0, d.inter_local)?,
                &u.slice_rows(row0, d.inter_local)?,
            ])?;
            let w2_r = dn
                .slice_cols(row0, d.inter_local)?
                .ok_or_else(|| anyhow::anyhow!("unaligned WNA16 MoE W2 col slice"))?;
            let p13 = PreparedWna16::build(&w13_r, d.use_qpn)?;
            let p2 = PreparedWna16::build(&w2_r, d.use_qpn)?;
            w13_qw[r].extend_from_slice(&p13.qw);
            w13_sc[r].extend_from_slice(&p13.sc);
            if let (Some(dst), Some(src)) = (w13_qz.as_mut(), p13.qz.as_ref()) {
                dst[r].extend_from_slice(src);
            }
            w2_qw[r].extend_from_slice(&p2.qw);
            w2_sc[r].extend_from_slice(&p2.sc);
            if let (Some(dst), Some(src)) = (w2_qz.as_mut(), p2.qz.as_ref()) {
                dst[r].extend_from_slice(src);
            }
        }
    }

    Ok(Wna16MoeChunk {
        w13_qw,
        w13_sc,
        w13_qz,
        w2_qw,
        w2_sc,
        w2_qz,
    })
}

/// Prepares one MoE (or Dense MLP) layer under `src_mlp_prefix` into canonical `canon_mlp_prefix`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_moe_or_dense_mlp(
    store: &RawSafetensorsStore,
    src_mlp_prefix: &str,
    canon_mlp_prefix: &str,
    num_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
    tp: usize,
    expert_threads: usize,
    scales: Nvfp4Scales,
) -> Result<PreparedMoePayload> {
    let fmt = detect_moe_source_fmt(store, src_mlp_prefix);
    let base = format!("{src_mlp_prefix}.experts");
    let inter_local = moe_inter / tp;

    match fmt {
        Qwen4MoeSourceFmt::PerExpertFp8 => {
            let gs0 = store
                .meta(&format!("{base}.0.gate_proj.weight_scale_inv"))
                .ok_or_else(|| anyhow::anyhow!("missing '{base}.0.gate_proj.weight_scale_inv'"))?;
            let block_n = moe_inter / gs0.shape[0].max(1);
            let block_k = hidden_size / gs0.shape[1].max(1);
            if !inter_local.is_multiple_of(block_n) || !hidden_size.is_multiple_of(block_k) {
                bail!(
                    "FP8 MoE dims ({inter_local}, {hidden_size}) not divisible by block ({block_n}, {block_k})"
                );
            }
            let dims = Fp8MoeDims {
                num_experts,
                tp,
                hidden_size,
                moe_inter,
                inter_local,
                nb_local: inter_local / block_n,
                kb_h: hidden_size / block_k,
                nb_h: hidden_size / block_n,
                kb_local: inter_local / block_k,
                w13_nbytes: (num_experts * 2 * inter_local * hidden_size) as u64,
                w2_nbytes: (num_experts * hidden_size * inter_local) as u64,
            };
            let n_chunks = expert_threads.min(num_experts.max(1));
            let chunk_size = num_experts.div_ceil(n_chunks);
            let chunks = std::thread::scope(|s| -> Result<Vec<Fp8MoeChunk>> {
                let base_r = base.as_str();
                let mut handles = Vec::with_capacity(n_chunks);
                let mut start = 0usize;
                while start < num_experts {
                    let end = (start + chunk_size).min(num_experts);
                    handles
                        .push(s.spawn(move || prepare_fp8_chunk(store, base_r, start, end, dims)));
                    start = end;
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    out.push(
                        h.join()
                            .map_err(|_| anyhow::anyhow!("FP8 MoE worker panicked"))??,
                    );
                }
                Ok(out)
            })?;
            Ok(PreparedMoePayload::Fp8Block {
                canon_prefix: canon_mlp_prefix.to_string(),
                dims,
                chunks,
            })
        }
        Qwen4MoeSourceFmt::PerExpertNvfp4Ct | Qwen4MoeSourceFmt::PerExpertNvfp4Modelopt => {
            if !hidden_size.is_multiple_of(16) || !inter_local.is_multiple_of(16) {
                bail!(
                    "NVFP4 MoE requires hidden_size ({hidden_size}) and inter_local ({inter_local}) divisible by 16"
                );
            }
            let is_ct = fmt == Qwen4MoeSourceFmt::PerExpertNvfp4Ct;
            let dims = Nvfp4MoeDims {
                num_experts,
                tp,
                hidden_size,
                moe_inter,
                inter_local,
                w13_c_nbytes: (num_experts * 2 * inter_local * (hidden_size / 2)) as u64,
                w13_s_nbytes: (num_experts
                    * scales.bytes_per_expert(2 * inter_local, hidden_size / 16)?)
                    as u64,
                w2_c_nbytes: (num_experts * hidden_size * (inter_local / 2)) as u64,
                w2_s_nbytes: (num_experts
                    * scales.bytes_per_expert(hidden_size, inter_local / 16)?)
                    as u64,
            };
            let n_chunks = expert_threads.min(num_experts.max(1));
            let chunk_size = num_experts.div_ceil(n_chunks);
            let chunks = std::thread::scope(|s| -> Result<Vec<Nvfp4MoeChunk>> {
                let base_r = base.as_str();
                let mut handles = Vec::with_capacity(n_chunks);
                let mut start = 0usize;
                while start < num_experts {
                    let end = (start + chunk_size).min(num_experts);
                    handles.push(s.spawn(move || {
                        prepare_nvfp4_chunk(store, base_r, start, end, dims, is_ct, scales)
                    }));
                    start = end;
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    out.push(
                        h.join()
                            .map_err(|_| anyhow::anyhow!("NVFP4 MoE worker panicked"))??,
                    );
                }
                Ok(out)
            })?;
            Ok(PreparedMoePayload::Nvfp4 {
                canon_prefix: canon_mlp_prefix.to_string(),
                dims,
                scales,
                chunks,
            })
        }
        Qwen4MoeSourceFmt::PerExpertWna16Awq => {
            let g0 = unpack_awq4_raw_store(store, &format!("{base}.0.gate_proj"))?;
            let d0 = unpack_awq4_raw_store(store, &format!("{base}.0.down_proj"))?;
            let gs13 = g0.eff_group_size();
            let gs2 = if d0.group_size <= 0 {
                inter_local
            } else {
                d0.group_size as usize
            };
            if !inter_local.is_multiple_of(2) || !inter_local.is_multiple_of(gs2) {
                bail!(
                    "WNA16 MoE inter_local={inter_local} not aligned to group_size={gs2} at tp={tp}"
                );
            }
            let use_qpn = hidden_size.is_multiple_of(8)
                && gs13.is_multiple_of(8)
                && inter_local.is_multiple_of(8)
                && gs2.is_multiple_of(8);
            let ng13 = hidden_size / gs13;
            let ng2 = inter_local / gs2;
            let dims = Wna16MoeDims {
                num_experts,
                tp,
                hidden_size,
                inter_local,
                ng13,
                ng2,
                has_zp: g0.qzeros.is_some(),
                use_qpn,
                layout: if use_qpn { "awq_qpn" } else { "row_major" },
                w13_qw_nbytes: (num_experts * 2 * inter_local * (hidden_size / 2)) as u64,
                w13_sc_nbytes: (num_experts * 2 * inter_local * ng13 * 2) as u64,
                w2_qw_nbytes: (num_experts * hidden_size * (inter_local / 2)) as u64,
                w2_sc_nbytes: (num_experts * hidden_size * ng2 * 2) as u64,
            };
            let n_chunks = expert_threads.min(num_experts.max(1));
            let chunk_size = num_experts.div_ceil(n_chunks);
            let chunks = std::thread::scope(|s| -> Result<Vec<Wna16MoeChunk>> {
                let base_r = base.as_str();
                let mut handles = Vec::with_capacity(n_chunks);
                let mut start = 0usize;
                while start < num_experts {
                    let end = (start + chunk_size).min(num_experts);
                    handles.push(
                        s.spawn(move || prepare_wna16_chunk(store, base_r, start, end, dims)),
                    );
                    start = end;
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    out.push(
                        h.join()
                            .map_err(|_| anyhow::anyhow!("WNA16 MoE worker panicked"))??,
                    );
                }
                Ok(out)
            })?;
            Ok(PreparedMoePayload::Wna16 {
                canon_prefix: canon_mlp_prefix.to_string(),
                dims,
                chunks,
            })
        }
        Qwen4MoeSourceFmt::PerExpertDense => prepare_per_expert_dense(
            store,
            &base,
            canon_mlp_prefix,
            num_experts,
            hidden_size,
            moe_inter,
            tp,
        ),
        Qwen4MoeSourceFmt::Packed3dDense => prepare_packed3d_dense(
            store,
            &base,
            canon_mlp_prefix,
            num_experts,
            hidden_size,
            moe_inter,
            tp,
        ),
        Qwen4MoeSourceFmt::Packed3dFp8 => prepare_packed3d_fp8(
            store,
            &base,
            canon_mlp_prefix,
            num_experts,
            hidden_size,
            moe_inter,
            tp,
        ),
        Qwen4MoeSourceFmt::Packed3dNvfp4 => {
            if scales != Nvfp4Scales::Fp8 {
                bail!(
                    "3D packed NVFP4 experts are written with FP8 scales only, asked for {scales:?}"
                );
            }
            prepare_packed3d_nvfp4(
                store,
                &base,
                canon_mlp_prefix,
                num_experts,
                hidden_size,
                moe_inter,
                tp,
            )
        }
        Qwen4MoeSourceFmt::DenseMlpOnly => {
            prepare_dense_mlp_only(store, src_mlp_prefix, canon_mlp_prefix, hidden_size, tp)
        }
    }
}
