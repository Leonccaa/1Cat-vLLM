// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Weight layout of prepacked NVFP4 MoE experts.
//!
//! The NVFP4 MoE kernels of every backend library read QPN2. The skinny kernels of
//! `lib1cat_sm70.so` additionally read the VEC4 interleave of it; the other libraries do not look
//! at that flag. Scales are the FP8 raster or six-bit planes (`scale_format`); a library that
//! cannot read a format refuses it.

use anyhow::{Result, bail, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, ONECAT_NVFP4_SCALES_FP8, ONECAT_NVFP4_SCALES_S6_PLANES,
    OnecatDtype, OnecatMoeNvfp4PrepackDesc, OnecatStream, Session,
};
use onecat_plan::Nvfp4Scales;

use crate::loader::LoadedTensor;

/// VEC4 interleave of the Volta skinny kernels: experts whose intermediate size is a multiple of 32.
/// The one place that decides the VEC4 rule.
pub fn nvfp4_vec4_interleave(inter_size: i32) -> bool {
    inter_size % 32 == 0
}

/// `scale_format` of the kernel descriptors for `scales`.
pub fn nvfp4_scale_format(scales: Nvfp4Scales) -> i32 {
    match scales {
        Nvfp4Scales::Fp8 => ONECAT_NVFP4_SCALES_FP8,
        Nvfp4Scales::S6Planes => ONECAT_NVFP4_SCALES_S6_PLANES,
    }
}

/// Manifest dtype and shape of the scale tensor `[experts, rows, groups]` of an NVFP4 expert
/// tensor in the format `scales`; the packer writes them, [`expert_scales_of`] reads the dtype
/// back as the format tag. The planes are raw bytes (`uint8`), one row per expert; the FP8 raster
/// keeps its `[E, rows, groups]` e4m3 shape.
pub fn expert_scale_tag(
    scales: Nvfp4Scales,
    experts: usize,
    rows: usize,
    groups: usize,
) -> Result<(&'static str, Vec<i64>)> {
    let per_expert = scales.bytes_per_expert(rows, groups)?;
    Ok(match scales {
        Nvfp4Scales::Fp8 => ("fp8_e4m3", vec![experts as i64, rows as i64, groups as i64]),
        Nvfp4Scales::S6Planes => ("uint8", vec![experts as i64, per_expert as i64]),
    })
}

fn scales_of_dtype(meta: &LoadedTensor) -> Result<Nvfp4Scales> {
    match meta.dtype {
        OnecatDtype::ONECAT_DTYPE_FP8_E4M3 => Ok(Nvfp4Scales::Fp8),
        OnecatDtype::ONECAT_DTYPE_UINT8 => Ok(Nvfp4Scales::S6Planes),
        other => bail!(
            "'{}' has dtype {other:?}: NVFP4 expert scales are FP8 e4m3 (raster) or uint8 (six-bit planes)",
            meta.name
        ),
    }
}

/// Format of the scale tensor `meta` of `[experts, n_rows, k_cols]` NVFP4 experts, from its dtype
/// tag; the tensor must hold exactly the bytes of that format.
pub fn expert_scales_of(
    meta: &LoadedTensor,
    experts: usize,
    n_rows: i32,
    k_cols: i32,
) -> Result<Nvfp4Scales> {
    let scales = scales_of_dtype(meta)?;
    let expected = experts * expert_scale_bytes(scales, n_rows, k_cols)?;
    ensure!(
        meta.nbytes == expected as u64,
        "'{}' ({scales:?}) has {} bytes, {experts} experts of {n_rows} x {k_cols} need {expected}",
        meta.name,
        meta.nbytes
    );
    Ok(scales)
}

/// For kernels that read only `expected`: a scale tensor in another format is an error, never read
/// as the raster of `expected`.
pub fn require_expert_scales(meta: &LoadedTensor, expected: Nvfp4Scales) -> Result<()> {
    let found = scales_of_dtype(meta)?;
    ensure!(
        found == expected,
        "'{}' holds {found:?} scales, this model reads only {expected:?}: repack the model",
        meta.name
    );
    Ok(())
}

/// Scale bytes of one expert of `n_rows x k_cols`; the same before and after the repack.
fn expert_scale_bytes(scales: Nvfp4Scales, n_rows: i32, k_cols: i32) -> Result<usize> {
    let (rows, groups) = rows_and_groups(n_rows, k_cols)?;
    scales.bytes_per_expert(rows, groups)
}

/// `[experts, n_rows, k_cols]` expert tensor pair: `n_rows * k_cols / 2` code bytes and the bytes
/// of `scales` per expert.
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4ExpertShape {
    pub experts: usize,
    pub n_rows: i32,
    pub k_cols: i32,
    /// The `[gate; up]` tensor of an MoE layer (VEC4 interleaves its halves).
    pub is_w13: bool,
    pub scales: Nvfp4Scales,
}

/// Rows and 16-weight scale groups per row of an `n_rows x k_cols` expert tensor.
fn rows_and_groups(n_rows: i32, k_cols: i32) -> Result<(usize, usize)> {
    ensure!(
        n_rows > 0 && k_cols > 0 && k_cols % 16 == 0,
        "NVFP4 expert tensor {n_rows} x {k_cols}: rows must be positive and k_cols a positive multiple of 16"
    );
    Ok((usize::try_from(n_rows)?, usize::try_from(k_cols / 16)?))
}

impl Nvfp4ExpertShape {
    fn expert_elems(&self) -> Result<usize> {
        let (rows, groups) = rows_and_groups(self.n_rows, self.k_cols)?;
        Ok(rows * groups * 16)
    }
}

/// Prepacks RAW NVFP4 experts into QPN2 / VEC4 in place, one expert at a time through a
/// staging buffer of one expert: the weights need no second copy in the VRAM.
pub struct Nvfp4ExpertStage {
    codes: DeviceBuffer,
    scales: DeviceBuffer,
}

impl Nvfp4ExpertStage {
    /// Stage for experts of at most `max_expert_elems` weights (`n_rows * k_cols`).
    pub fn new(sess: &Session, max_expert_elems: usize) -> Result<Self> {
        Ok(Self {
            codes: sess.alloc_buffer(max_expert_elems / 2)?,
            scales: sess.alloc_buffer(max_expert_elems / 16)?,
        })
    }

    /// Rewrites the RAW experts at `codes` / `scales` (queued on `stream`; the stage must outlive
    /// the stream's work).
    pub fn convert_in_place(
        &self,
        codes: DeviceMutPtr,
        scales: DeviceMutPtr,
        shape: Nvfp4ExpertShape,
        vec4_interleaved: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let code_bytes = shape.expert_elems()? / 2;
        let scale_bytes = expert_scale_bytes(shape.scales, shape.n_rows, shape.k_cols)?;
        for expert in 0..shape.experts {
            let expert_codes = codes.byte_add(expert * code_bytes);
            let expert_scales = scales.byte_add(expert * scale_bytes);
            ops_moe::moe_nvfp4_qpn_prepack(
                &OnecatMoeNvfp4PrepackDesc {
                    raw_codes: expert_codes.as_const().as_ptr(),
                    raw_scales: expert_scales.as_const().as_ptr(),
                    dst_qcodes: DeviceMutPtr::from_buf(&self.codes).as_mut_ptr(),
                    dst_qscales: DeviceMutPtr::from_buf(&self.scales).as_mut_ptr(),
                    num_experts: 1,
                    n_rows: shape.n_rows,
                    k_cols: shape.k_cols,
                    vec4_interleaved,
                    is_w13: shape.is_w13,
                    scale_format: nvfp4_scale_format(shape.scales),
                },
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                expert_codes,
                DevicePtr::from_buf(&self.codes),
                code_bytes,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                expert_scales,
                DevicePtr::from_buf(&self.scales),
                scale_bytes,
                stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onecat_ops::OnecatQuantLayout;

    #[test]
    fn vec4_needs_an_intermediate_size_that_is_a_multiple_of_32() {
        assert!(nvfp4_vec4_interleave(512));
        assert!(!nvfp4_vec4_interleave(48));
    }

    #[test]
    fn scale_bytes_per_expert_reject_shapes_the_kernels_cannot_read() {
        assert_eq!(
            expert_scale_bytes(Nvfp4Scales::Fp8, 64, 256).unwrap(),
            64 * 16
        );
        assert_eq!(
            expert_scale_bytes(Nvfp4Scales::S6Planes, 64, 256).unwrap(),
            64 * (1 + 3 * 16 / 4)
        );
        assert!(expert_scale_bytes(Nvfp4Scales::Fp8, -32, 256).is_err());
        assert!(expert_scale_bytes(Nvfp4Scales::Fp8, 64, 250).is_err());
        assert!(expert_scale_bytes(Nvfp4Scales::S6Planes, 64, 0).is_err());
        // Six-bit planes need a group count divisible by 4: 96 values are 6 groups.
        assert!(expert_scale_bytes(Nvfp4Scales::S6Planes, 64, 96).is_err());
        let shape = Nvfp4ExpertShape {
            experts: 1,
            n_rows: 64,
            k_cols: 250,
            is_w13: false,
            scales: Nvfp4Scales::Fp8,
        };
        assert!(shape.expert_elems().is_err());
    }

    fn scale_tensor(name: &str, dtype: OnecatDtype, nbytes: usize) -> LoadedTensor {
        LoadedTensor {
            name: name.to_string(),
            offset: 0,
            nbytes: nbytes as u64,
            dtype,
            ggml_type: None,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
            shape: Vec::new(),
            replicated: false,
            global_scale: 1.0,
            quant_group_size: 0,
        }
    }

    /// The manifest tag the packer writes is the dtype the loader reads the format from.
    #[test]
    fn the_packed_tag_reads_back_as_the_same_format() {
        for scales in [Nvfp4Scales::Fp8, Nvfp4Scales::S6Planes] {
            let (dtype, shape) = expert_scale_tag(scales, 3, 64, 16).unwrap();
            let meta = crate::format::OnecwTensorMeta {
                name: "t".to_string(),
                offset: 0,
                nbytes: 0,
                dtype: dtype.to_string(),
                layout: "nvfp4_raw".to_string(),
                shape: shape.clone(),
                replicated: false,
                fnv64: 0,
                global_scale: 1.0,
            };
            let nbytes = shape.iter().product::<i64>() as usize;
            let loaded = scale_tensor("t", meta.parse_dtype().unwrap(), nbytes);
            // 16 scale groups per row are `k_cols` 256.
            assert_eq!(expert_scales_of(&loaded, 3, 64, 256).unwrap(), scales);
        }
        assert_eq!(
            expert_scale_tag(Nvfp4Scales::S6Planes, 288, 4096, 256).unwrap(),
            ("uint8", vec![288, 790_528])
        );
        assert_eq!(
            expert_scale_tag(Nvfp4Scales::Fp8, 288, 4096, 256).unwrap(),
            ("fp8_e4m3", vec![288, 4096, 256])
        );
    }

    #[test]
    fn a_scale_tensor_of_the_wrong_size_or_dtype_is_refused() {
        let planes = scale_tensor(
            "w.weight_scale",
            OnecatDtype::ONECAT_DTYPE_UINT8,
            3 * 64 * 13,
        );
        assert_eq!(
            expert_scales_of(&planes, 3, 64, 256).unwrap(),
            Nvfp4Scales::S6Planes
        );
        // The same bytes are no FP8 raster of 3 x 64 x 16.
        let fp8 = scale_tensor(
            "w.weight_scale",
            OnecatDtype::ONECAT_DTYPE_FP8_E4M3,
            3 * 64 * 13,
        );
        assert!(expert_scales_of(&fp8, 3, 64, 256).is_err());
        let fp16 = scale_tensor(
            "w.weight_scale",
            OnecatDtype::ONECAT_DTYPE_FP16,
            3 * 64 * 16,
        );
        assert!(
            expert_scales_of(&fp16, 3, 64, 256)
                .unwrap_err()
                .to_string()
                .contains("dtype")
        );
    }

    /// The descriptor tag the prepack passes on is what the kernels check; a swapped or equal pair
    /// would make the planes kernels read raster bytes (or the raster kernels read planes).
    #[test]
    fn the_prepack_tags_the_descriptor_with_the_format_the_kernels_check() {
        assert_eq!(
            nvfp4_scale_format(Nvfp4Scales::Fp8),
            ONECAT_NVFP4_SCALES_FP8
        );
        assert_eq!(
            nvfp4_scale_format(Nvfp4Scales::S6Planes),
            ONECAT_NVFP4_SCALES_S6_PLANES
        );
        assert_ne!(ONECAT_NVFP4_SCALES_FP8, ONECAT_NVFP4_SCALES_S6_PLANES);
    }

    /// One byte more or less than the planes of the declared experts is a pack of another shape.
    #[test]
    fn a_plane_tensor_one_byte_off_the_declared_shape_is_refused() {
        let exact = 3 * 64 * 13;
        for nbytes in [exact - 1, exact + 1] {
            let planes = scale_tensor("w.weight_scale", OnecatDtype::ONECAT_DTYPE_UINT8, nbytes);
            let err = expert_scales_of(&planes, 3, 64, 256)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("w.weight_scale") && err.contains("need"),
                "{err}"
            );
        }
    }

    #[test]
    fn a_model_that_reads_one_format_refuses_the_other() {
        let planes = scale_tensor("w.weight_scale", OnecatDtype::ONECAT_DTYPE_UINT8, 10);
        let fp8 = scale_tensor("w.weight_scale", OnecatDtype::ONECAT_DTYPE_FP8_E4M3, 10);
        assert!(require_expert_scales(&fp8, Nvfp4Scales::Fp8).is_ok());
        assert!(require_expert_scales(&planes, Nvfp4Scales::S6Planes).is_ok());
        let err = require_expert_scales(&planes, Nvfp4Scales::Fp8)
            .unwrap_err()
            .to_string();
        assert!(err.contains("S6Planes") && err.contains("repack"), "{err}");
        assert!(require_expert_scales(&fp8, Nvfp4Scales::S6Planes).is_err());
    }
}
