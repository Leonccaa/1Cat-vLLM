// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! What a layer multiplies its input with, in one launch, in rounds of many requests.
//!
//! A recurrent layer has three matrices for the same input, a sparse attention layer five. Rounds
//! of up to 8 rows run them together. Above that each took a launch of the library's GEMM, whose
//! tiles do not fit 17 to 256 rows. `onecat_gemm_fp16_stack` runs the whole stack in one.

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatGemmFp16StackDesc, OnecatStream, Session};
use onecat_weights::LinearWeight;

use super::linear::linear_forward_m8_or_fast;
use super::shared::Qwen4ExecView;
use super::types::{PackedM8Weight, Qwen4AttnWeights, Qwen4GdnBa, Qwen4GdnWeights};

/// The most rows a sequence brings in a pass that checks drafts. A prompt has to get the same bits
/// however it is cut into passes, so passes with longer queries keep the library.
const MAX_QUERY: i32 = 8;
/// Rows of a pass for which the stack beats the library matrix by matrix.
const STACK_ROWS: std::ops::RangeInclusive<i32> = 17..=256;
/// The same for one matrix alone.
const SINGLE_ROWS: std::ops::RangeInclusive<i32> = 17..=128;

/// One launch for weights that read the same input, each with an output of its own. `None` unless
/// all are plain FP16 of one width that the kernel takes.
fn stack_desc(
    a: DevicePtr,
    parts: &[(&LinearWeight, DeviceMutPtr)],
    m: i32,
) -> Option<OnecatGemmFp16StackDesc> {
    let &LinearWeight::Fp16 { k, .. } = parts.first()?.0 else {
        return None;
    };
    let rows = if parts.len() == 1 {
        SINGLE_ROWS
    } else {
        STACK_ROWS
    };
    let mut desc = OnecatGemmFp16StackDesc {
        a: a.as_ptr(),
        num_weights: parts.len() as i32,
        m,
        k,
        ..Default::default()
    };
    if parts.len() > desc.weights.len()
        || !rows.contains(&m)
        || k <= 0
        || k % 64 != 0
        || !a.as_u64().is_multiple_of(16)
    {
        return None;
    }
    for (i, &(w, out)) in parts.iter().enumerate() {
        match *w {
            LinearWeight::Fp16 { weight, n, k: k_i }
                if k_i == k && n > 0 && !weight.is_null() && weight.as_u64().is_multiple_of(16) =>
            {
                desc.weights[i] = weight.as_ptr();
                desc.weight_rows[i] = n;
                desc.outputs[i] = out.as_mut_ptr();
            }
            _ => return None,
        }
    }
    Some(desc)
}

/// Runs [`stack_desc`] in a round. Returns `false`, having done nothing, for any other pass, for
/// weights that don't fit and on a backend without the kernel.
fn try_stack(
    a: DevicePtr,
    parts: &[(&LinearWeight, DeviceMutPtr)],
    m: i32,
    max_q_len: i32,
    stream: OnecatStream,
) -> Result<bool> {
    if max_q_len > MAX_QUERY {
        return Ok(false);
    }
    match stack_desc(a, parts, m) {
        Some(desc) => ops_linear::gemm_fp16_stack(&desc, stream),
        None => Ok(false),
    }
}

impl Qwen4ExecView<'_> {
    /// An attention layer's q, its gate, k, v and with `with_index` the index's q and k.
    pub(super) fn try_stack_attn_inputs(
        &self,
        attn: &Qwen4AttnWeights,
        with_index: bool,
        a: DevicePtr,
        m: i32,
        max_q_len: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let sc = self.scratch;
        let mut parts = Vec::with_capacity(5);
        parts.push((&attn.q_proj, DeviceMutPtr::from_buf(&sc.d_qkv)));
        if let Some(ref gate) = attn.q_gate_proj {
            parts.push((gate, DeviceMutPtr::from_buf(&sc.d_z_or_gate)));
        }
        parts.push((&attn.k_proj, DeviceMutPtr::from_buf(&sc.d_k)));
        parts.push((&attn.v_proj, DeviceMutPtr::from_buf(&sc.d_v)));
        if with_index && let Some(ref idx) = attn.indexer {
            parts.push((&idx.qk_proj, DeviceMutPtr::from_buf(&sc.d_idx_qk_raw)));
        }
        try_stack(a, &parts, m, max_q_len, stream)
    }

    /// A recurrent layer's qkv, z, and b beside a in `d_ba_fused`.
    pub(super) fn try_stack_gdn_inputs(
        &self,
        gdn: &Qwen4GdnWeights,
        a: DevicePtr,
        m: i32,
        max_q_len: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let (sh, sc) = (self.shared, self.scratch);
        let ba = match gdn.in_proj_ba {
            Qwen4GdnBa::Fused(ba) => ba,
            // `[W_b; W_a]`, packed when the model was loaded.
            Qwen4GdnBa::Separate { .. } => match gdn.m8_ba_fp16 {
                Some(ref buf) if gdn.m8_ba_n == 2 * sh.gdn_pool.v_heads_local => {
                    LinearWeight::Fp16 {
                        weight: DevicePtr::from_buf(buf),
                        n: gdn.m8_ba_n,
                        k: sh.hidden_size,
                    }
                }
                _ => return Ok(false),
            },
        };
        let parts = [
            (&gdn.in_proj_qkv, DeviceMutPtr::from_buf(&sc.d_qkv)),
            (&gdn.in_proj_z, DeviceMutPtr::from_buf(&sc.d_z_or_gate)),
            (&ba, DeviceMutPtr::from_buf(&sc.d_ba_fused)),
        ];
        try_stack(a, &parts, m, max_q_len, stream)
    }

    /// The output projection of either kind of layer, from `d_attn_out`: the weight, and its packed
    /// copy for a few rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_attn_output(
        &self,
        sess: &Session,
        (w, packed): (&LinearWeight, Option<&PackedM8Weight>),
        out: DeviceMutPtr,
        m: i32,
        max_q_len: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let a = DevicePtr::from_buf(&self.scratch.d_attn_out);
        if try_stack(a, &[(w, out)], m, max_q_len, stream)? {
            return Ok(());
        }
        let packed = packed.filter(|_| self.allow_m8_decode_proj(max_q_len));
        linear_forward_m8_or_fast(w, packed, sess, a, out, m, 1.0, ws_ptr, ws_bytes, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp16(at: u64, n: i32, k: i32) -> LinearWeight {
        LinearWeight::Fp16 {
            weight: DevicePtr::from_raw_u64(at),
            n,
            k,
        }
    }

    fn stack(weights: &[LinearWeight], m: i32) -> Option<OnecatGemmFp16StackDesc> {
        let parts: Vec<_> = weights
            .iter()
            .enumerate()
            .map(|(i, w)| (w, DeviceMutPtr::from_raw_u64(0x9000 + 16 * i as u64)))
            .collect();
        stack_desc(DevicePtr::from_raw_u64(0x100), &parts, m)
    }

    #[test]
    fn a_stack_holds_every_matrix_with_its_own_output() {
        // Flash-Next's recurrent layer on one of four ranks: qkv, z, b and a.
        let gdn = [
            fp16(0x1000, 2560, 2560),
            fp16(0x2000, 1536, 2560),
            fp16(0x3000, 24, 2560),
        ];
        for m in [17, 32, 33, 96, 256] {
            let d = stack(&gdn, m).expect("fits");
            assert_eq!((d.m, d.k, d.num_weights, d.shape), (m, 2560, 3, -1));
            assert_eq!(d.weight_rows, [2560, 1536, 24, 0, 0]);
            for i in 0..3 {
                assert_eq!(d.weights[i] as u64, 0x1000 * (i as u64 + 1));
                assert_eq!(d.outputs[i] as u64, 0x9000 + 16 * i as u64);
            }
            assert!(d.weights[3].is_null() && d.outputs[3].is_null());
        }
        // Its attention: q, the gate, k, v and the index.
        let qsa = [1536, 1536, 256, 256, 640].map(|n| fp16(0x1000, n, 2560));
        assert_eq!(stack(&qsa, 96).expect("fits").num_weights, 5);
    }

    #[test]
    fn a_stack_is_refused_whole_when_one_matrix_does_not_fit() {
        let w = |n, k| fp16(0x1000, n, k);
        let bf16 = LinearWeight::Bf16 {
            weight: DevicePtr::from_raw_u64(0x1000),
            n: 64,
            k: 2048,
        };
        assert!(stack(&[], 32).is_none());
        assert!(stack(&[w(64, 2048), w(64, 2560)], 32).is_none(), "widths");
        assert!(stack(&[w(64, 2048), bf16], 32).is_none(), "not FP16");
        assert!(stack(&[bf16, w(64, 2048)], 32).is_none(), "not FP16");
        assert!(stack(&[fp16(0, 64, 2048)], 32).is_none(), "no weight");
        assert!(stack(&[fp16(0x1008, 64, 2048)], 32).is_none(), "alignment");
        assert!(stack(&[w(64, 2080)], 32).is_none(), "half a window");
        assert!(stack(&[w(8, 64); 6], 32).is_none(), "six");
    }

    #[test]
    fn few_and_many_rows_keep_their_kernels() {
        let w = fp16(0x1000, 2048, 1024);
        assert!(stack(&[w; 2], 16).is_none() && stack(&[w; 2], 257).is_none());
        assert!(stack(&[w; 2], 256).is_some());
        assert!(stack(&[w], 128).is_some() && stack(&[w], 129).is_none());
    }
}
