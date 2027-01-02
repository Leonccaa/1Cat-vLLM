// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Mistral 5 decode/verify GEMMs over the row-major FP16 weights that prefill
// reads (`onecat_gemm_fp16_rows`): one copy of every matrix serves both. Pure safe Rust.

use anyhow::{Result, ensure};
use onecat_ops::linear as ops_linear;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatGemmFp16RowsDesc, OnecatStream};
use onecat_weights::LinearWeight;

/// Most tokens of any pass whose FP16 products take the row kernel. A longer prompt chunk takes the
/// library's GEMM, whose bits do not depend on where the prompt was cut.
pub(super) const DECODE_ROWS_MAX_TOKENS: i32 = 32;
/// The same for a pass that checks drafts: none of its rows is prompt.
pub(super) const VERIFY_ROWS_MAX_TOKENS: i32 = 128;
/// Weight rows are computed eight at a time: a cut between two matrices has to fall on this.
const ROW_GROUP: i32 = 8;

/// The shapes the row kernel takes: `num_tokens` rows times a `[n, k]` weight, in a pass that gives
/// it up to `max_rows`.
#[inline]
pub(super) fn decode_rows_shape(num_tokens: i32, k: i32, max_rows: i32) -> bool {
    (1..=max_rows).contains(&num_tokens) && k > 0 && k % 64 == 0
}

/// Whether a step can take the decode kernel. A backend without it runs the GEMMs of longer steps,
/// which read the same weights.
#[inline]
pub(super) fn decode_rows_fit(num_tokens: i32, k: i32, max_rows: i32) -> bool {
    decode_rows_shape(num_tokens, k, max_rows) && ops_linear::has_gemm_fp16_rows()
}

/// Whether `rows` rows can stand above another matrix in one launch.
#[inline]
pub(super) fn decode_rows_stack(rows: i32) -> bool {
    rows > 0 && rows % ROW_GROUP == 0
}

/// The kernel's `clamp_limit`: 0 means no activation there, so "no limit" is a negative number.
#[inline]
fn relu2_limit(clamp_limit: f32) -> f32 {
    if clamp_limit > 0.0 { clamp_limit } else { -1.0 }
}

/// `out[m, n] = a[m, k] @ weight[n, k]^T`.
pub(super) fn forward_decode_rows(
    a: DevicePtr,
    weight: DevicePtr,
    [n, k]: [i32; 2],
    out: DeviceMutPtr,
    m: i32,
    stream: OnecatStream,
) -> Result<()> {
    let mut desc = OnecatGemmFp16RowsDesc {
        a: a.as_ptr(),
        num_outs: 1,
        m,
        k,
        ..Default::default()
    };
    desc.weights[0] = weight.as_ptr();
    desc.weight_rows[0] = n;
    desc.outputs[0] = out.as_mut_ptr();
    desc.n_list[0] = n;
    ops_linear::gemm_fp16_rows(&desc, stream)
}

/// The same for a [`LinearWeight`], with Clamped-ReLU^2 when `relu2` holds its limit. Returns
/// `false`, having done nothing, for a weight or a batch the kernel does not take.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_decode_rows(
    w: &LinearWeight,
    a: DevicePtr,
    out: DeviceMutPtr,
    m: i32,
    max_rows: i32,
    relu2: Option<f32>,
    stream: OnecatStream,
) -> Result<bool> {
    let LinearWeight::Fp16 { weight, n, k } = *w else {
        return Ok(false);
    };
    if !decode_rows_fit(m, k, max_rows) || weight.is_null() {
        return Ok(false);
    }
    let mut desc = OnecatGemmFp16RowsDesc {
        a: a.as_ptr(),
        num_outs: 1,
        m,
        k,
        clamp_limit: relu2.map_or(0.0, relu2_limit),
        ..Default::default()
    };
    desc.weights[0] = weight.as_ptr();
    desc.weight_rows[0] = n;
    desc.outputs[0] = out.as_mut_ptr();
    desc.n_list[0] = n;
    ops_linear::gemm_fp16_rows(&desc, stream)?;
    Ok(true)
}

/// Rows from `first_row` on read `a` and end in Clamped-ReLU^2.
pub(super) struct ActivatedRows {
    pub(super) a: DevicePtr,
    pub(super) first_row: i32,
    pub(super) clamp_limit: f32,
}

/// Up to three `[rows_i, k]` weights, one below the other, cut into up to five outputs in one
/// launch. Bit `i` of `out_fp32` makes output `i` FP32.
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_decode_rows_split(
    a: DevicePtr,
    weights: &[(DevicePtr, i32)],
    k: i32,
    outputs: &[(DeviceMutPtr, i32)],
    out_fp32: i32,
    activated: Option<ActivatedRows>,
    m: i32,
    stream: OnecatStream,
) -> Result<()> {
    let mut desc = OnecatGemmFp16RowsDesc {
        a: a.as_ptr(),
        num_outs: outputs.len() as i32,
        m,
        k,
        out_fp32,
        ..Default::default()
    };
    ensure!(
        weights.len() <= desc.weights.len() && outputs.len() <= desc.outputs.len(),
        "Mistral5 decode GEMM: {} weights, {} outputs",
        weights.len(),
        outputs.len()
    );
    for (i, &(w, rows)) in weights.iter().enumerate() {
        desc.weights[i] = w.as_ptr();
        desc.weight_rows[i] = rows;
    }
    for (i, &(out, n)) in outputs.iter().enumerate() {
        desc.outputs[i] = out.as_mut_ptr();
        desc.n_list[i] = n;
    }
    if let Some(x) = activated {
        desc.a1 = x.a.as_ptr();
        desc.split_a = x.first_row;
        desc.clamp_limit = relu2_limit(x.clamp_limit);
    }
    ops_linear::gemm_fp16_rows(&desc, stream)
}

/// `out = a0 @ w0^T + a1 @ w1^T`, summed in FP32, in one launch; `a1_row_stride` elements lie
/// between the rows of `a1` (0 = contiguous). Returns `false`, having done nothing, when the
/// kernel does not take the pair.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_decode_rows_sum(
    w0: &LinearWeight,
    a0: DevicePtr,
    w1: &LinearWeight,
    a1: DevicePtr,
    a1_row_stride: i32,
    out: DeviceMutPtr,
    m: i32,
    max_rows: i32,
    stream: OnecatStream,
) -> Result<bool> {
    let (
        LinearWeight::Fp16 {
            weight: p0,
            n,
            k: k0,
        },
        LinearWeight::Fp16 {
            weight: p1,
            n: n1,
            k: k1,
        },
    ) = (*w0, *w1)
    else {
        return Ok(false);
    };
    if n != n1 || !decode_rows_fit(m, k0, max_rows) || !decode_rows_fit(m, k1, max_rows) {
        return Ok(false);
    }
    let mut desc = OnecatGemmFp16RowsDesc {
        a: a0.as_ptr(),
        a1: a1.as_ptr(),
        weight1: p1.as_ptr(),
        num_outs: 1,
        m,
        k: k0 + k1,
        k0,
        a1_row_stride,
        ..Default::default()
    };
    desc.weights[0] = p0.as_ptr();
    desc.weight_rows[0] = n;
    desc.outputs[0] = out.as_mut_ptr();
    desc.n_list[0] = n;
    ops_linear::gemm_fp16_rows(&desc, stream)?;
    Ok(true)
}
