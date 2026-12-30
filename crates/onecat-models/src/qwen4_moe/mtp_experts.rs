// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! The draft layer's experts in NVFP4.
//!
//! Flash-Next ships the experts of its MTP layer in BF16 beside NVFP4 experts in every layer of
//! the target: 1.26 GB a rank at TP 4, of which a draft step reads two matrices for every
//! (token, expert) pair. A draft only proposes tokens, and the target checks each one before it
//! counts. So those experts are rounded to the format of the target's when the model loads, as
//! `Qwen35DenseRank` does with its MTP layer, and run on the target's expert kernels.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatDtype, OnecatQuantLayout, OnecatQuantizeNvfp4Desc, OnecatStream,
    Session,
};
use onecat_weights::{LoadedTensor, WeightArena};
use tracing::info;

use super::mtp_weights::count_mtp_layers;
use super::types::{MoeExpertFormat, MoeOrDenseMlp, Qwen4Layer};

/// Alignment of a tensor in the arena.
const ALIGN: u64 = 256;

/// The FP16 expert matrices of an MTP layer, `[E, 2I, H]` and `[E, H, I]`.
fn matrices(layer: usize) -> [String; 2] {
    ["w13", "w2"].map(|w| format!("mtp.layers.{layer}.mlp.experts.{w}.weight"))
}

/// Codes and block scales of both matrices in NVFP4, laid where `w2` lies: they take 27/32 of it.
/// `None` when the matrices are not FP16 or no whole number of the kernels' tiles.
fn in_place_of(w13: &LoadedTensor, w2: &LoadedTensor) -> Option<[LoadedTensor; 4]> {
    let (&[e, rows, h], &[e2, h2, inter]) = (w13.shape.as_slice(), w2.shape.as_slice()) else {
        return None;
    };
    let fp16 = [w13, w2].map(|t| t.dtype == OnecatDtype::ONECAT_DTYPE_FP16) == [true; 2];
    let tiles = h > 0 && inter > 0 && h % 32 == 0 && inter % 32 == 0;
    if !fp16 || !tiles || (e2, h2, rows) != (e, h, 2 * inter) {
        return None;
    }
    let mut end = w2.offset;
    let mut lay = |of: &LoadedTensor, what: &str, values_per_byte: i64, dtype: OnecatDtype| {
        let shape = vec![of.shape[0], of.shape[1], of.shape[2] / values_per_byte];
        let offset = end.next_multiple_of(ALIGN);
        let nbytes = shape.iter().product::<i64>() as u64;
        end = offset + nbytes;
        LoadedTensor {
            name: format!("{}_{what}", of.name),
            offset,
            nbytes,
            dtype,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
            shape,
            ..of.clone()
        }
    };
    let (codes, scales) = (
        OnecatDtype::ONECAT_DTYPE_NVFP4_E2M1,
        OnecatDtype::ONECAT_DTYPE_FP8_E4M3,
    );
    let new = [
        lay(w13, "packed", 2, codes),
        lay(w13, "scale", 16, scales),
        lay(w2, "packed", 2, codes),
        lay(w2, "scale", 16, scales),
    ];
    (end <= w2.offset + w2.nbytes).then_some(new)
}

/// Rounds the FP16 matrix `t` into codes and block scales and returns their global scale.
fn round(
    sess: &Session,
    src: DevicePtr,
    t: &LoadedTensor,
    out: [DeviceMutPtr; 2],
    stream: OnecatStream,
) -> Result<f32> {
    let values = (t.nbytes / 2) as i64;
    let k = t.shape[2];
    let d_max = sess.alloc_buffer(4)?;
    ops_tensor::fp16_absmax(src, values, DeviceMutPtr::from_buf(&d_max), stream)?;
    let mut max = [0.0f32; 1];
    d_max.copy_to_host_slice(&mut max, stream)?;
    ops_mem::stream_sync(stream)?;
    // The largest value gets the largest code (6) and the largest block scale (448).
    let global_scale = max[0].max(1e-12) / (6.0 * 448.0);
    ops_tensor::quantize_fp16_to_nvfp4_raw(
        &OnecatQuantizeNvfp4Desc {
            src_fp16: src.as_ptr(),
            row_indices: DevicePtr::null().as_typed_ptr::<i32>(),
            out_codes: out[0].as_mut_ptr(),
            out_scales: out[1].as_mut_ptr(),
            num_rows: (values / k) as i32,
            k: k as i32,
            global_scale,
        },
        stream,
    )?;
    Ok(global_scale)
}

/// Rounds the MTP layers' FP16 experts to NVFP4 when the target's experts are NVFP4, before the
/// KV pool is sized.
pub(super) fn quantize_draft_experts(
    sess: &Session,
    arena: &mut WeightArena,
    target: &[Qwen4Layer],
    stream: OnecatStream,
) -> Result<()> {
    let nvfp4 = target.iter().any(|l| match &l.mlp {
        MoeOrDenseMlp::Moe(m) => matches!(m.format, MoeExpertFormat::Nvfp4 { .. }),
        MoeOrDenseMlp::Dense { .. } => false,
    });
    if !nvfp4 {
        return Ok(());
    }
    for layer in 0..count_mtp_layers(arena) {
        let old = matrices(layer);
        let [Some(w13), Some(w2)] = old.each_ref().map(|n| arena.tensors.get(n).cloned()) else {
            continue;
        };
        let Some(mut new) = in_place_of(&w13, &w2) else {
            continue;
        };
        let base = new[0].offset;
        let bytes = (new[3].offset + new[3].nbytes - base) as usize;
        let rounded = sess.alloc_buffer(bytes)?;
        let at =
            |t: &LoadedTensor| DeviceMutPtr::from_buf_offset(&rounded, (t.offset - base) as usize);
        for (i, t) in [(0, &w13), (2, &w2)] {
            let src = DevicePtr::from_raw(arena.get(&t.name)?.1);
            new[i].global_scale = round(sess, src, t, [at(&new[i]), at(&new[i + 1])], stream)?;
        }
        let home = DevicePtr::from_raw(arena.get(&w2.name)?.1).as_u64() + (base - w2.offset);
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_raw_u64(home),
            DevicePtr::from_buf(&rounded),
            bytes,
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        for t in new {
            arena.tensors.insert(t.name.clone(), t);
        }
        for name in &old {
            arena.tensors.remove(name);
        }
        info!(
            device = sess.device_id(),
            layer,
            fp16_mib = (w13.nbytes + w2.nbytes) >> 20,
            nvfp4_mib = bytes >> 20,
            "rounded the draft layer's experts to NVFP4 like the target's"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp16(name: &str, offset: u64, shape: [i64; 3]) -> LoadedTensor {
        LoadedTensor {
            name: name.to_string(),
            offset,
            nbytes: (shape.iter().product::<i64>() * 2) as u64,
            dtype: OnecatDtype::ONECAT_DTYPE_FP16,
            ggml_type: None,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
            shape: shape.to_vec(),
            replicated: false,
            global_scale: 0.0,
            quant_group_size: 0,
        }
    }

    /// Flash-Next at TP 4: 512 experts, hidden 2560, 160 intermediate columns a rank.
    fn flash_next() -> [LoadedTensor; 2] {
        let [w13, w2] = matrices(0);
        let first = fp16(&w13, 4096, [512, 320, 2560]);
        let second = fp16(&w2, 4096 + first.nbytes, [512, 2560, 160]);
        [first, second]
    }

    #[test]
    fn rounded_experts_fit_where_the_second_matrix_lay() {
        let [w13, w2] = flash_next();
        let new = in_place_of(&w13, &w2).expect("both matrices are FP16 in whole tiles");
        let names: Vec<&str> = new.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "mtp.layers.0.mlp.experts.w13.weight_packed",
                "mtp.layers.0.mlp.experts.w13.weight_scale",
                "mtp.layers.0.mlp.experts.w2.weight_packed",
                "mtp.layers.0.mlp.experts.w2.weight_scale",
            ]
        );
        // Two codes a byte, one scale for 16 of them.
        let values = [512 * 320 * 2560u64, 512 * 2560 * 160];
        let bytes = [values[0] / 2, values[0] / 16, values[1] / 2, values[1] / 16];
        assert_eq!(new.each_ref().map(|t| t.nbytes), bytes);
        let mut at = w2.offset;
        for t in &new {
            assert!(t.offset >= at && t.offset.is_multiple_of(256), "{}", t.name);
            assert_eq!(t.layout, OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW);
            at = t.offset + t.nbytes;
        }
        assert!(at <= w2.offset + w2.nbytes);
    }

    #[test]
    fn other_matrices_stay_as_they_are() {
        let [w13, w2] = flash_next();
        let bf16 = LoadedTensor {
            dtype: OnecatDtype::ONECAT_DTYPE_BF16,
            ..w13.clone()
        };
        assert!(in_place_of(&bf16, &w2).is_none());
        let narrow = fp16(&w2.name, w2.offset, [512, 2560, 168]);
        assert!(in_place_of(&w13, &narrow).is_none());
        let flat = LoadedTensor {
            shape: vec![512 * 320, 2560],
            ..w13.clone()
        };
        assert!(in_place_of(&flat, &w2).is_none());
    }
}
