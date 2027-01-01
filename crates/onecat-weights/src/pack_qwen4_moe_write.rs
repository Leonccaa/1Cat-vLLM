// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Per-rank `.1cw` streaming emission for prepared Qwen4 MoE / Dense MLP payloads.

use anyhow::Result;

use crate::nvfp4_layout::expert_scale_tag;
use crate::pack_qwen4::pack_qwen4_moe::PreparedMoePayload;
use crate::stream_writer::StreamingOnecwWriter;

/// Streams a prepared polymorphic MoE or Dense MLP payload into rank `r`'s `.1cw` writer.
pub(crate) fn write_moe_payload_for_rank(
    w: &mut StreamingOnecwWriter,
    payload: &PreparedMoePayload,
    r: usize,
) -> Result<()> {
    match payload {
        PreparedMoePayload::Fp8Block {
            canon_prefix,
            dims: d,
            chunks,
        } => {
            for is_w13 in [true, false] {
                let (w_name, w_shape, w_nbytes, s_name, s_shape, s_cap) = if is_w13 {
                    (
                        format!("{canon_prefix}.experts.w13.weight"),
                        vec![
                            d.num_experts as i64,
                            (2 * d.inter_local) as i64,
                            d.hidden_size as i64,
                        ],
                        d.w13_nbytes,
                        format!("{canon_prefix}.experts.w13.weight_scale_inv"),
                        vec![d.num_experts as i64, (2 * d.nb_local) as i64, d.kb_h as i64],
                        d.num_experts * 2 * d.nb_local * d.kb_h * 4,
                    )
                } else {
                    (
                        format!("{canon_prefix}.experts.w2.weight"),
                        vec![
                            d.num_experts as i64,
                            d.hidden_size as i64,
                            d.inter_local as i64,
                        ],
                        d.w2_nbytes,
                        format!("{canon_prefix}.experts.w2.weight_scale_inv"),
                        vec![d.num_experts as i64, d.nb_h as i64, d.kb_local as i64],
                        d.num_experts * d.nb_h * d.kb_local * 4,
                    )
                };
                w.begin_streamed_tensor(
                    w_name,
                    "fp8_e4m3",
                    "fp8_block128",
                    w_shape,
                    w_nbytes,
                    false,
                    1.0,
                    false,
                )?;
                let mut scales = Vec::with_capacity(s_cap);
                for chunk in chunks {
                    if is_w13 {
                        w.write_streamed_chunk(&chunk.w13_w[r])?;
                        scales.extend_from_slice(&chunk.w13_s[r]);
                    } else {
                        w.write_streamed_chunk(&chunk.w2_w[r])?;
                        scales.extend_from_slice(&chunk.w2_s[r]);
                    }
                }
                w.end_streamed_tensor()?;
                w.add_tensor(
                    s_name,
                    Some(&scales),
                    "fp32",
                    "row_major",
                    s_shape,
                    scales.len() as u64,
                    false,
                    1.0,
                    false,
                )?;
            }
            Ok(())
        }
        PreparedMoePayload::Nvfp4 {
            canon_prefix,
            dims: d,
            scales,
            chunks,
        } => {
            for is_w13 in [true, false] {
                // Scale rows and groups per row: w13 stacks gate and up over `hidden / 16` groups,
                // w2 has `hidden` rows over `inter / 16` groups.
                let (rows, groups) = if is_w13 {
                    (2 * d.inter_local, d.hidden_size / 16)
                } else {
                    (d.hidden_size, d.inter_local / 16)
                };
                let (s_dtype, s_shape) = expert_scale_tag(*scales, d.num_experts, rows, groups)?;
                let (c_name, c_shape, c_nb, s_name, s_nb, g_name) = if is_w13 {
                    (
                        format!("{canon_prefix}.experts.w13.weight_packed"),
                        vec![
                            d.num_experts as i64,
                            (2 * d.inter_local) as i64,
                            (d.hidden_size / 2) as i64,
                        ],
                        d.w13_c_nbytes,
                        format!("{canon_prefix}.experts.w13.weight_scale"),
                        d.w13_s_nbytes,
                        format!("{canon_prefix}.experts.w13.weight_scale_2"),
                    )
                } else {
                    (
                        format!("{canon_prefix}.experts.w2.weight_packed"),
                        vec![
                            d.num_experts as i64,
                            d.hidden_size as i64,
                            (d.inter_local / 2) as i64,
                        ],
                        d.w2_c_nbytes,
                        format!("{canon_prefix}.experts.w2.weight_scale"),
                        d.w2_s_nbytes,
                        format!("{canon_prefix}.experts.w2.weight_scale_2"),
                    )
                };
                w.begin_streamed_tensor(
                    c_name,
                    "nvfp4_e2m1",
                    "nvfp4_raw",
                    c_shape,
                    c_nb,
                    false,
                    1.0,
                    false,
                )?;
                for chunk in chunks {
                    w.write_streamed_chunk(if is_w13 {
                        &chunk.w13_c[r]
                    } else {
                        &chunk.w2_c[r]
                    })?;
                }
                w.end_streamed_tensor()?;
                w.begin_streamed_tensor(
                    s_name,
                    s_dtype,
                    "nvfp4_raw",
                    s_shape,
                    s_nb,
                    false,
                    1.0,
                    false,
                )?;
                for chunk in chunks {
                    w.write_streamed_chunk(if is_w13 {
                        &chunk.w13_s[r]
                    } else {
                        &chunk.w2_s[r]
                    })?;
                }
                w.end_streamed_tensor()?;
                let mut g_bytes = Vec::with_capacity(d.num_experts * 4);
                for chunk in chunks {
                    let gs = if is_w13 { &chunk.w13_g } else { &chunk.w2_g };
                    for &v in gs {
                        g_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
                w.add_tensor(
                    g_name,
                    Some(&g_bytes),
                    "fp32",
                    "row_major",
                    vec![d.num_experts as i64],
                    g_bytes.len() as u64,
                    false,
                    1.0,
                    false,
                )?;
            }
            Ok(())
        }
        PreparedMoePayload::Wna16 {
            canon_prefix,
            dims: d,
            chunks,
        } => {
            for is_w13 in [true, false] {
                let (qw_name, qw_shape, qw_nb, sc_name, qz_name, sc_shape, sc_nb) = if is_w13 {
                    let sc_sh = if d.use_qpn {
                        vec![
                            d.num_experts as i64,
                            d.ng13 as i64,
                            (2 * d.inter_local) as i64,
                        ]
                    } else {
                        vec![
                            d.num_experts as i64,
                            (2 * d.inter_local) as i64,
                            d.ng13 as i64,
                        ]
                    };
                    (
                        format!("{canon_prefix}.experts.w13.qweight"),
                        vec![
                            d.num_experts as i64,
                            (2 * d.inter_local) as i64,
                            d.hidden_size as i64,
                        ],
                        d.w13_qw_nbytes,
                        format!("{canon_prefix}.experts.w13.scales"),
                        format!("{canon_prefix}.experts.w13.qzeros"),
                        sc_sh,
                        d.w13_sc_nbytes,
                    )
                } else {
                    let sc_sh = if d.use_qpn {
                        vec![d.num_experts as i64, d.ng2 as i64, d.hidden_size as i64]
                    } else {
                        vec![d.num_experts as i64, d.hidden_size as i64, d.ng2 as i64]
                    };
                    (
                        format!("{canon_prefix}.experts.w2.qweight"),
                        vec![
                            d.num_experts as i64,
                            d.hidden_size as i64,
                            d.inter_local as i64,
                        ],
                        d.w2_qw_nbytes,
                        format!("{canon_prefix}.experts.w2.scales"),
                        format!("{canon_prefix}.experts.w2.qzeros"),
                        sc_sh,
                        d.w2_sc_nbytes,
                    )
                };
                w.begin_streamed_tensor(
                    qw_name, "int4_awq", d.layout, qw_shape, qw_nb, false, 1.0, false,
                )?;
                for chunk in chunks {
                    w.write_streamed_chunk(if is_w13 {
                        &chunk.w13_qw[r]
                    } else {
                        &chunk.w2_qw[r]
                    })?;
                }
                w.end_streamed_tensor()?;
                w.begin_streamed_tensor(
                    sc_name,
                    "fp16",
                    d.layout,
                    sc_shape.clone(),
                    sc_nb,
                    false,
                    1.0,
                    false,
                )?;
                for chunk in chunks {
                    w.write_streamed_chunk(if is_w13 {
                        &chunk.w13_sc[r]
                    } else {
                        &chunk.w2_sc[r]
                    })?;
                }
                w.end_streamed_tensor()?;
                if d.has_zp {
                    w.begin_streamed_tensor(
                        qz_name, "fp16", d.layout, sc_shape, sc_nb, false, 1.0, false,
                    )?;
                    for chunk in chunks {
                        let qz_vec = if is_w13 {
                            chunk.w13_qz.as_ref()
                        } else {
                            chunk.w2_qz.as_ref()
                        };
                        if let Some(qz) = qz_vec {
                            w.write_streamed_chunk(&qz[r])?;
                        }
                    }
                    w.end_streamed_tensor()?;
                }
            }
            Ok(())
        }
        PreparedMoePayload::DenseExperts { canon_prefix, data } => {
            let w13 = &data.w13_per_rank[r];
            let w2 = &data.w2_per_rank[r];
            w.add_tensor(
                format!("{canon_prefix}.experts.w13.weight"),
                Some(w13),
                "fp16",
                "row_major",
                vec![
                    data.num_experts as i64,
                    (2 * data.inter_local) as i64,
                    data.hidden_size as i64,
                ],
                w13.len() as u64,
                false,
                1.0,
                false,
            )?;
            w.add_tensor(
                format!("{canon_prefix}.experts.w2.weight"),
                Some(w2),
                "fp16",
                "row_major",
                vec![
                    data.num_experts as i64,
                    data.hidden_size as i64,
                    data.inter_local as i64,
                ],
                w2.len() as u64,
                false,
                1.0,
                false,
            )
        }
        PreparedMoePayload::DenseMlp {
            canon_prefix,
            inter_local,
            hidden_size,
            gate_up_per_rank,
            down_per_rank,
        } => {
            let gu = &gate_up_per_rank[r];
            let dn = &down_per_rank[r];
            w.add_tensor(
                format!("{canon_prefix}.gate_up_proj.weight"),
                Some(gu),
                "fp16",
                "row_major",
                vec![(2 * *inter_local) as i64, *hidden_size as i64],
                gu.len() as u64,
                false,
                1.0,
                false,
            )?;
            w.add_tensor(
                format!("{canon_prefix}.down_proj.weight"),
                Some(dn),
                "fp16",
                "row_major",
                vec![*hidden_size as i64, *inter_local as i64],
                dn.len() as u64,
                false,
                1.0,
                false,
            )
        }
    }
}
