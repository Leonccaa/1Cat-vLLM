// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Polymorphic quantized/FP16 linear projection bound into WeightArena.

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::{
    DevicePtr, OnecatDtype, OnecatGemmBf16Desc, OnecatGemmFp8Desc, OnecatGemmFp16Desc,
    OnecatGemmGgufDesc, OnecatGemmNvfp4Desc, OnecatGemmWna16Desc, OnecatGgmlType,
    OnecatQuantLayout, OnecatStream, Session,
};
use onecat_weights::WeightArena;

/// Polymorphic quantized/FP16/BF16 linear projection bound directly into the WeightArena.
#[derive(Debug, Clone, Copy)]
pub enum LinearWeight {
    Fp16 {
        weight: DevicePtr,
        n: i32,
        k: i32,
    },
    Bf16 {
        weight: DevicePtr,
        n: i32,
        k: i32,
    },
    Nvfp4 {
        codes: DevicePtr,
        scales: DevicePtr,
        global_scale: f32,
        layout: OnecatQuantLayout,
        n: i32,
        k: i32,
    },
    Fp8 {
        codes: DevicePtr,
        scales: DevicePtr,
        layout: OnecatQuantLayout,
        block_n: i32,
        block_k: i32,
        n: i32,
        k: i32,
    },
    Wna16 {
        qweight: DevicePtr,
        scales: DevicePtr,
        qzeros: DevicePtr,
        bits: i32,
        group_size: i32,
        has_zero_point: bool,
        zeros_are_fp16: bool,
        layout: OnecatQuantLayout,
        n: i32,
        k: i32,
    },
    GgufNative {
        weight: DevicePtr,
        ggml_type: OnecatGgmlType,
        n: i32,
        k: i32,
    },
}

impl LinearWeight {
    /// `None` where the arena holds no weight under `prefix`; a weight it holds but cannot bind is
    /// an error, never "not there".
    pub fn resolve_opt(arena: &WeightArena, prefix: &str) -> Result<Option<Self>> {
        if arena.has(&format!("{prefix}.qweight"))
            || arena.has(&format!("{prefix}.weight_packed"))
            || arena.has(&format!("{prefix}.weight"))
        {
            Self::resolve(arena, prefix).map(Some)
        } else {
            Ok(None)
        }
    }

    /// The first of `prefixes` the arena holds a weight under; errors as [`Self::resolve_opt`].
    pub fn resolve_first(arena: &WeightArena, prefixes: &[&str]) -> Result<Option<Self>> {
        for prefix in prefixes {
            if let Some(weight) = Self::resolve_opt(arena, prefix)? {
                return Ok(Some(weight));
            }
        }
        Ok(None)
    }

    pub fn resolve(arena: &WeightArena, prefix: &str) -> Result<Self> {
        let qweight_name = format!("{prefix}.qweight");
        if let Some((q_meta, q_ptr)) = arena.get_opt(&qweight_name) {
            if q_meta.shape.len() != 2 {
                bail!(
                    "WNA16 weight '{qweight_name}' expected 2D shape, got {:?}",
                    q_meta.shape
                );
            }
            let bits = match q_meta.dtype {
                OnecatDtype::ONECAT_DTYPE_INT4_AWQ | OnecatDtype::ONECAT_DTYPE_INT4_GPTQ => 4,
                OnecatDtype::ONECAT_DTYPE_W8A16 => 8,
                other => bail!("unsupported WNA16 qweight dtype {other:?} for '{qweight_name}'"),
            };
            let (n, k) = (q_meta.shape[0] as i32, q_meta.shape[1] as i32);
            let scale_name = format!("{prefix}.scales");
            let (s_meta, s_ptr) = arena.get(&scale_name)?;
            let group_size = if q_meta.quant_group_size > 0 {
                q_meta.quant_group_size
            } else if s_meta.shape.len() == 2 {
                let ng = if s_meta.layout == OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN {
                    s_meta.shape[0] as i32
                } else {
                    s_meta.shape[1] as i32
                };
                if ng > 0 && k % ng == 0 { k / ng } else { k }
            } else {
                k
            };
            let qzeros_name = format!("{prefix}.qzeros");
            let (qzeros, has_zero_point, zeros_are_fp16) =
                if let Some((z_meta, z_ptr)) = arena.get_opt(&qzeros_name) {
                    (
                        DevicePtr::from_raw(z_ptr),
                        true,
                        z_meta.dtype == OnecatDtype::ONECAT_DTYPE_FP16,
                    )
                } else {
                    (DevicePtr::null(), false, false)
                };
            return Ok(Self::Wna16 {
                qweight: DevicePtr::from_raw(q_ptr),
                scales: DevicePtr::from_raw(s_ptr),
                qzeros,
                bits,
                group_size,
                has_zero_point,
                zeros_are_fp16,
                layout: q_meta.layout,
                n,
                k,
            });
        }

        let packed_name = format!("{prefix}.weight_packed");
        if let Some((c_meta, c_ptr)) = arena.get_opt(&packed_name) {
            let scale_name = format!("{prefix}.weight_scale");
            let (_, s_ptr) = arena.get(&scale_name)?;
            if c_meta.shape.len() != 2 {
                bail!(
                    "NVFP4 weight '{packed_name}' expected 2D shape, got {:?}",
                    c_meta.shape
                );
            }
            let n = c_meta.shape[0] as i32;
            let k = (c_meta.shape[1] * 2) as i32;
            return Ok(Self::Nvfp4 {
                codes: DevicePtr::from_raw(c_ptr),
                scales: DevicePtr::from_raw(s_ptr),
                global_scale: c_meta.global_scale,
                layout: c_meta.layout,
                n,
                k,
            });
        }

        let weight_name = format!("{prefix}.weight");
        let (w_meta, w_ptr) = arena.get(&weight_name)?;
        if w_meta.shape.len() != 2 {
            bail!(
                "linear weight '{weight_name}' expected 2D shape, got {:?}",
                w_meta.shape
            );
        }
        let n = w_meta.shape[0] as i32;
        let k = w_meta.shape[1] as i32;

        if w_meta.dtype == OnecatDtype::ONECAT_DTYPE_GGUF_RAW {
            let ggml_type = w_meta.ggml_type.ok_or_else(|| {
                anyhow::anyhow!("GGUF native weight '{weight_name}' missing ggml_type metadata")
            })?;
            return Ok(Self::GgufNative {
                weight: DevicePtr::from_raw(w_ptr),
                ggml_type,
                n,
                k,
            });
        }

        let fp8_scale_name = format!("{prefix}.weight_scale_inv");
        if let Some((s_meta, s_ptr)) = arena.get_opt(&fp8_scale_name) {
            let block_n = if s_meta.shape.first().copied().unwrap_or(0) > 0 {
                (n / s_meta.shape[0] as i32).max(1)
            } else {
                128
            };
            let block_k = if s_meta.shape.get(1).copied().unwrap_or(0) > 0 {
                (k / s_meta.shape[1] as i32).max(1)
            } else {
                128
            };
            if !fp8_layout_takes_blocks(w_meta.layout, block_n, block_k) {
                bail!(
                    "FP8 weight '{weight_name}': layout fp8_mx32 holds scales of 1 x 32 blocks, \
                     not of {block_n} x {block_k}"
                );
            }
            return Ok(Self::Fp8 {
                codes: DevicePtr::from_raw(w_ptr),
                scales: DevicePtr::from_raw(s_ptr),
                layout: w_meta.layout,
                block_n,
                block_k,
                n,
                k,
            });
        }

        if w_meta.dtype == OnecatDtype::ONECAT_DTYPE_BF16 {
            return Ok(Self::Bf16 {
                weight: DevicePtr::from_raw(w_ptr),
                n,
                k,
            });
        }

        Ok(Self::Fp16 {
            weight: DevicePtr::from_raw(w_ptr),
            n,
            k,
        })
    }

    #[inline]
    pub fn out_features(&self) -> i32 {
        match *self {
            Self::Fp16 { n, .. }
            | Self::Bf16 { n, .. }
            | Self::Nvfp4 { n, .. }
            | Self::Fp8 { n, .. }
            | Self::Wna16 { n, .. }
            | Self::GgufNative { n, .. } => n,
        }
    }

    #[inline]
    pub fn in_features(&self) -> i32 {
        match *self {
            Self::Fp16 { k, .. }
            | Self::Bf16 { k, .. }
            | Self::Nvfp4 { k, .. }
            | Self::Fp8 { k, .. }
            | Self::Wna16 { k, .. }
            | Self::GgufNative { k, .. } => k,
        }
    }

    /// Returns the 256-byte-aligned FP16 weight size if this linear is NVFP4-backed.
    #[inline]
    pub fn nvfp4_fp16_bytes(&self) -> Option<usize> {
        match *self {
            Self::Nvfp4 { n, k, .. } if n > 0 && k > 0 => {
                let raw = (n as usize).saturating_mul(k as usize).saturating_mul(2);
                Some((raw + 255) & !255)
            }
            _ => None,
        }
    }

    /// Returns the conservative prefill dequant workspace bytes needed for one unchunked pass
    /// (0 for native FP16 weights; 256-byte-aligned `N * K * 2` for quantized/BF16 weights).
    #[inline]
    pub fn prefill_workspace_bytes(&self) -> usize {
        match *self {
            Self::Fp16 { .. } => 0,
            Self::Bf16 { n, k, .. }
            | Self::Nvfp4 { n, k, .. }
            | Self::Fp8 { n, k, .. }
            | Self::Wna16 { n, k, .. }
            | Self::GgufNative { n, k, .. }
                if n > 0 && k > 0 =>
            {
                let raw = (n as usize).saturating_mul(k as usize).saturating_mul(2);
                (raw + 255) & !255
            }
            _ => 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn forward_cached(
        &self,
        sess: &Session,
        input: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        mode: onecat_ops::Nvfp4CacheMode,
        stream: OnecatStream,
    ) -> Result<usize> {
        if let Self::Nvfp4 {
            codes,
            scales,
            global_scale,
            layout,
            n,
            k,
        } = *self
        {
            return ops_linear::gemm_nvfp4_cached(
                sess,
                &OnecatGemmNvfp4Desc {
                    input,
                    weight_codes: codes.as_ptr(),
                    weight_scales: scales.as_ptr(),
                    global_scale: ptr::null(),
                    global_scale_host: global_scale,
                    bias: ptr::null(),
                    output,
                    workspace,
                    workspace_bytes,
                    m,
                    n,
                    k,
                    layout,
                    fuse_silu_mul: false,
                },
                mode,
                stream,
            );
        }
        self.forward(sess, input, output, m, workspace, workspace_bytes, stream)?;
        Ok(0)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn try_forward_fused_silu_mul_cached(
        &self,
        sess: &Session,
        input: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        mode: onecat_ops::Nvfp4CacheMode,
        stream: OnecatStream,
    ) -> Result<(bool, usize)> {
        if let Self::Nvfp4 {
            codes,
            scales,
            global_scale,
            layout,
            n,
            k,
        } = *self
            && n > 0
            && n % 64 == 0
        {
            let kept = ops_linear::gemm_nvfp4_cached(
                sess,
                &OnecatGemmNvfp4Desc {
                    input,
                    weight_codes: codes.as_ptr(),
                    weight_scales: scales.as_ptr(),
                    global_scale: ptr::null(),
                    global_scale_host: global_scale,
                    bias: ptr::null(),
                    output,
                    workspace,
                    workspace_bytes,
                    m,
                    n,
                    k,
                    layout,
                    fuse_silu_mul: true,
                },
                mode,
                stream,
            )?;
            return Ok((true, kept));
        }
        let fused = self.try_forward_fused_silu_mul(
            sess,
            input,
            output,
            m,
            workspace,
            workspace_bytes,
            stream,
        )?;
        Ok((fused, 0))
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn forward(
        &self,
        sess: &Session,
        input: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_impl(
            sess,
            input,
            ptr::null(),
            output,
            m,
            workspace,
            workspace_bytes,
            false,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn forward_bias(
        &self,
        sess: &Session,
        input: *const c_void,
        bias: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_impl(
            sess,
            input,
            bias,
            output,
            m,
            workspace,
            workspace_bytes,
            false,
            stream,
        )
    }

    /// Runs fused `SiLU(gate) * up` when backed by NVFP4 (`n % 64 == 0`), WNA16 (`n % 2 == 0`),
    /// or native GGUF (`n % 2 == 0`). Returns `Ok(true)` if fused epilogue ran (writing `[m, n/2]`
    /// directly into `output`), or `Ok(false)` if caller should run standard `forward` + `silu_and_mul_fp16`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn try_forward_fused_silu_mul(
        &self,
        sess: &Session,
        input: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        let can_fuse = match *self {
            Self::Nvfp4 { n, .. } => n > 0 && n % 64 == 0,
            Self::Wna16 { n, .. } | Self::GgufNative { n, .. } => n > 0 && n % 2 == 0,
            Self::Fp16 { .. } | Self::Bf16 { .. } | Self::Fp8 { .. } => false,
        };
        if can_fuse {
            self.forward_impl(
                sess,
                input,
                ptr::null(),
                output,
                m,
                workspace,
                workspace_bytes,
                true,
                stream,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn forward_impl(
        &self,
        sess: &Session,
        input: *const c_void,
        bias: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        fuse_silu_mul: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        match *self {
            Self::Fp16 { weight, n, k } => ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: input,
                    b: weight.as_ptr(),
                    bias,
                    c: output,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: false,
                    accumulate_fp32: true,
                    row_invariant: false,
                },
                stream,
            )?,
            Self::Bf16 { weight, n, k } => ops_linear::gemm_bf16(
                sess,
                &OnecatGemmBf16Desc {
                    input,
                    weight: weight.as_ptr(),
                    bias,
                    output,
                    workspace,
                    workspace_bytes,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    input_fp32: false,
                    out_fp32: false,
                    bias_fp32: false,
                },
                stream,
            )?,
            Self::Nvfp4 {
                codes,
                scales,
                global_scale,
                layout,
                n,
                k,
            } => ops_linear::gemm_nvfp4(
                sess,
                &OnecatGemmNvfp4Desc {
                    input,
                    weight_codes: codes.as_ptr(),
                    weight_scales: scales.as_ptr(),
                    global_scale: ptr::null(),
                    global_scale_host: global_scale,
                    bias,
                    output,
                    workspace,
                    workspace_bytes,
                    m,
                    n,
                    k,
                    layout,
                    fuse_silu_mul,
                },
                stream,
            )?,
            Self::Fp8 {
                codes,
                scales,
                layout,
                block_n,
                block_k,
                n,
                k,
            } => ops_linear::gemm_fp8(
                sess,
                &OnecatGemmFp8Desc {
                    input,
                    weight_codes: codes.as_ptr(),
                    weight_scales: scales.as_ptr(),
                    bias,
                    output,
                    workspace,
                    workspace_bytes,
                    m,
                    n,
                    k,
                    block_n,
                    block_k,
                    layout,
                },
                stream,
            )?,
            Self::Wna16 {
                qweight,
                scales,
                qzeros,
                bits,
                group_size,
                has_zero_point,
                zeros_are_fp16,
                layout,
                n,
                k,
            } => ops_linear::gemm_wna16(
                sess,
                &OnecatGemmWna16Desc {
                    input,
                    qweight: qweight.as_ptr(),
                    scales: scales.as_ptr(),
                    qzeros: qzeros.as_ptr(),
                    bias,
                    output,
                    workspace,
                    workspace_bytes,
                    m,
                    n,
                    k,
                    bits,
                    group_size,
                    has_zero_point,
                    zeros_are_fp16,
                    fuse_silu_mul,
                    layout,
                },
                stream,
            )?,
            Self::GgufNative {
                weight,
                ggml_type,
                n,
                k,
            } => ops_linear::gemm_gguf(
                sess,
                &OnecatGemmGgufDesc {
                    input,
                    weight: weight.as_ptr(),
                    bias,
                    output,
                    workspace,
                    workspace_bytes,
                    m,
                    n,
                    k,
                    ggml_type,
                    input_is_q8_1: false,
                    fuse_silu_mul,
                },
                stream,
            )?,
        }
        Ok(())
    }
}

/// Layout `fp8_mx32` (MXFP8, E8M0 scale bytes) has 1 x 32 blocks only; the FP32 scales of the other
/// FP8 layouts come in any grid.
fn fp8_layout_takes_blocks(layout: OnecatQuantLayout, block_n: i32, block_k: i32) -> bool {
    layout != OnecatQuantLayout::ONECAT_LAYOUT_FP8_MX32 || (block_n, block_k) == (1, 32)
}

/// Byte offset of the scales of weight row `first_row` in an FP8 weight: one E8M0 byte per block in
/// layout `fp8_mx32`, one FP32 scale per block in the other FP8 layouts.
pub(crate) fn fp8_scale_offset(
    layout: OnecatQuantLayout,
    first_row: usize,
    k: i32,
    block_n: i32,
    block_k: i32,
) -> usize {
    let scale_size = if layout == OnecatQuantLayout::ONECAT_LAYOUT_FP8_MX32 {
        size_of::<u8>()
    } else {
        size_of::<f32>()
    };
    (first_row / block_n as usize) * (k / block_k) as usize * scale_size
}

#[cfg(test)]
mod tests {
    use std::fs;

    use onecat_weights::{LoadOptions, OnecwWriter};

    use super::*;
    use crate::blocks::{LmHeadWeight, resolve_linear_lm_head};

    #[test]
    fn the_mx32_layout_takes_1x32_blocks_only_and_fp32_scales_any_grid() {
        use OnecatQuantLayout::{ONECAT_LAYOUT_FP8_BLOCK32, ONECAT_LAYOUT_FP8_MX32};
        assert!(fp8_layout_takes_blocks(ONECAT_LAYOUT_FP8_MX32, 1, 32));
        assert!(!fp8_layout_takes_blocks(ONECAT_LAYOUT_FP8_MX32, 1, 64));
        assert!(!fp8_layout_takes_blocks(ONECAT_LAYOUT_FP8_MX32, 128, 128));
        for (block_n, block_k) in [(1, 32), (32, 32), (128, 128)] {
            assert!(fp8_layout_takes_blocks(
                ONECAT_LAYOUT_FP8_BLOCK32,
                block_n,
                block_k
            ));
        }
    }

    #[test]
    fn the_scale_offset_of_a_row_counts_bytes_for_mx32_and_fp32_scales_otherwise() {
        use OnecatQuantLayout::{ONECAT_LAYOUT_FP8_BLOCK32, ONECAT_LAYOUT_FP8_MX32};
        // Row 1024 of a weight of K 4096: 1024 rows of 128 scale bytes.
        assert_eq!(
            fp8_scale_offset(ONECAT_LAYOUT_FP8_MX32, 1024, 4096, 1, 32),
            1024 * 128
        );
        // The same row with 128 x 128 blocks: 8 rows of 32 FP32 scales.
        assert_eq!(
            fp8_scale_offset(ONECAT_LAYOUT_FP8_BLOCK32, 1024, 4096, 128, 128),
            8 * 32 * 4
        );
    }

    #[test]
    fn lm_head_from_linear_keeps_fp16_fast_path_and_routes_gguf_via_linear() {
        let fake_ptr = DevicePtr::from_raw(0x1000usize as *const c_void);
        let fp16 = LmHeadWeight::from_linear(LinearWeight::Fp16 {
            weight: fake_ptr,
            n: 1024,
            k: 2048,
        });
        assert!(matches!(fp16, LmHeadWeight::RawFp16(p) if p == fake_ptr));
        assert_eq!(fp16.as_fp16_ptr(), Some(fake_ptr));
        assert!(fp16.is_active());

        let gguf = LmHeadWeight::from_linear(LinearWeight::GgufNative {
            weight: fake_ptr,
            ggml_type: OnecatGgmlType::ONECAT_GGML_Q6_K,
            n: 248_320,
            k: 2048,
        });
        assert!(matches!(
            gguf,
            LmHeadWeight::Linear(LinearWeight::GgufNative { .. })
        ));
        assert_eq!(gguf.as_fp16_ptr(), None);
        assert!(gguf.is_active());
    }

    /// Packed codes without their scales are a weight the arena holds and cannot bind: an error,
    /// never replaced by the tied embedding, while a name with no weight at all still is.
    #[test]
    #[ignore = "needs a GPU; run with --ignored on the card chosen by CUDA_VISIBLE_DEVICES"]
    fn a_weight_that_cannot_be_bound_is_an_error_not_absent_gpu() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("onecat-linear-opt-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let mut writer =
            OnecwWriter::create(dir.join("rank0.1cw"), 0, 1, 1, 1, "test", false, false)?;
        writer.add_tensor(
            "lm_head.weight_packed",
            Some(&[0u8; 512]),
            "nvfp4_e2m1",
            "nvfp4_raw",
            vec![32, 16],
            512,
            false,
            1.0,
            false,
        )?;
        writer.finish()?;
        let sess = Session::new(0)?;
        sess.bind_thread()?;
        let arena = WeightArena::load_rank(&sess, None, &dir, 0, 1, &LoadOptions::default())?;
        fs::remove_dir_all(&dir)?;

        let tied =
            |name| resolve_linear_lm_head(&arena, &[name], DevicePtr::null(), true, 32, 32, 1, 0);
        assert!(tied("absent").is_ok());
        let error = tied("lm_head").expect_err("a broken lm_head was replaced by the embedding");
        assert!(
            format!("{error:#}").contains("lm_head.weight_scale"),
            "{error:#}"
        );
        Ok(())
    }
}
