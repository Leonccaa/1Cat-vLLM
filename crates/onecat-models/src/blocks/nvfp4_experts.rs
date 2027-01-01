// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Load-time prepack of RAW NVFP4 MoE experts into QPN2 / VEC4.
//
// The `.1cw` pack stores NVFP4 experts card-independently (`NVFP4_RAW`); the kernel format
// (QPN2 / VEC4) arises here, in the VRAM, one expert at a time through a staging
// buffer of one expert. Qwen4 calls this block; what depends on the model (router
// and shared-expert packs, shapes) stays with the model.

use std::time::Instant;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::Nvfp4Scales;
use onecat_weights::nvfp4_layout::{Nvfp4ExpertShape, Nvfp4ExpertStage, nvfp4_vec4_interleave};
use tracing::info;

/// The four expert tensors of one MoE layer as the weight arena holds them.
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4ExpertPtrs {
    pub w13_codes: DevicePtr,
    pub w13_scales: DevicePtr,
    pub w2_codes: DevicePtr,
    pub w2_scales: DevicePtr,
}

/// Prepacks the RAW experts of the layers of one stage on the card of `sess`.
pub struct Nvfp4ExpertsPrepack {
    vec4_interleaved: bool,
    stage: Nvfp4ExpertStage,
    started: Instant,
    layers: usize,
    device_id: i32,
}

impl Nvfp4ExpertsPrepack {
    /// For experts of `hidden_size` and `inter_size`; the staging buffer holds one `w13` expert.
    pub fn new(sess: &Session, hidden_size: i32, inter_size: i32) -> Result<Self> {
        Ok(Self {
            vec4_interleaved: nvfp4_vec4_interleave(inter_size),
            stage: Nvfp4ExpertStage::new(sess, 2 * inter_size as usize * hidden_size as usize)?,
            started: Instant::now(),
            layers: 0,
            device_id: sess.device_id(),
        })
    }

    /// VEC4 interleave of the QPN2 experts the layers hold after `prepack_layer`.
    pub fn vec4_interleaved(&self) -> bool {
        self.vec4_interleaved
    }

    /// Rewrites the RAW experts of one layer in place (scales in the format `scale_format`, before and
    /// after); queued on `stream`.
    pub fn prepack_layer(
        &mut self,
        experts: &Nvfp4ExpertPtrs,
        num_experts: i32,
        hidden_size: i32,
        inter_size: i32,
        scale_format: Nvfp4Scales,
        stream: OnecatStream,
    ) -> Result<()> {
        let as_mut = |ptr: DevicePtr| DeviceMutPtr::from_raw_u64(ptr.as_u64());
        let tensors = [
            (
                experts.w13_codes,
                experts.w13_scales,
                2 * inter_size,
                hidden_size,
                true,
            ),
            (
                experts.w2_codes,
                experts.w2_scales,
                hidden_size,
                inter_size,
                false,
            ),
        ];
        for (codes, scales, n_rows, k_cols, is_w13) in tensors {
            self.stage.convert_in_place(
                as_mut(codes),
                as_mut(scales),
                Nvfp4ExpertShape {
                    experts: num_experts as usize,
                    n_rows,
                    k_cols,
                    is_w13,
                    scales: scale_format,
                },
                self.vec4_interleaved,
                stream,
            )?;
        }
        self.layers += 1;
        Ok(())
    }

    /// Waits for the queued work and logs the prepack time of the stage; returns the layers packed.
    pub fn finish(self, stream: OnecatStream) -> Result<usize> {
        if self.layers > 0 {
            ops_mem::stream_sync(stream)?;
            info!(
                device = self.device_id,
                layers = self.layers,
                vec4 = self.vec4_interleaved,
                prepack_s = format_args!("{:.3}", self.started.elapsed().as_secs_f64()),
                "prepacked NVFP4 MoE experts"
            );
        }
        Ok(self.layers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onecat_ops::moe as ops_moe;
    use onecat_ops::{DeviceBuffer, OnecatMoeNvfp4PrepackDesc};

    /// The in-place, expert-by-expert prepack must give the bytes of one whole-tensor prepack of
    /// the same RAW experts.
    #[test]
    #[ignore = "needs a GPU"]
    fn in_place_prepack_equals_the_whole_tensor_prepack_gpu() -> Result<()> {
        let sess = Session::new(0)?;
        sess.bind_thread()?;
        let stream = sess.compute_stream();
        let (experts, hidden, inter) = (3i32, 128i32, 64i32);
        let pseudo = |len: usize, seed: u32| -> Vec<u8> {
            let mut state = seed;
            (0..len)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 24) as u8
                })
                .collect()
        };
        let upload = |bytes: &[u8]| -> Result<DeviceBuffer> {
            let buf = sess.alloc_buffer(bytes.len())?;
            ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), bytes, stream)?;
            Ok(buf)
        };
        let download = |buf: &DeviceBuffer| -> Result<Vec<u8>> {
            let mut host = vec![0u8; buf.len()];
            ops_mem::memcpy_d2h_slice_async(&mut host, DevicePtr::from_buf(buf), stream)?;
            ops_mem::stream_sync(stream)?;
            Ok(host)
        };
        let elems = |n: i32, k: i32| (experts * n * k) as usize;
        let (w13_n, w2_n) = (2 * inter, hidden);
        let raw = [
            upload(&pseudo(elems(w13_n, hidden) / 2, 1))?,
            upload(&pseudo(elems(w13_n, hidden) / 16, 2))?,
            upload(&pseudo(elems(w2_n, inter) / 2, 3))?,
            upload(&pseudo(elems(w2_n, inter) / 16, 4))?,
        ];
        let mut prepack = Nvfp4ExpertsPrepack::new(&sess, hidden, inter)?;
        let vec4_interleaved = prepack.vec4_interleaved();

        // Whole-tensor prepack of copies of the RAW experts.
        let whole = |codes: &DeviceBuffer, scales: &DeviceBuffer, n: i32, k: i32, is_w13: bool| {
            let dst_codes = sess.alloc_buffer(codes.len())?;
            let dst_scales = sess.alloc_buffer(scales.len())?;
            ops_moe::moe_nvfp4_qpn_prepack(
                &OnecatMoeNvfp4PrepackDesc {
                    raw_codes: DevicePtr::from_buf(codes).as_ptr(),
                    raw_scales: DevicePtr::from_buf(scales).as_ptr(),
                    dst_qcodes: DeviceMutPtr::from_buf(&dst_codes).as_mut_ptr(),
                    dst_qscales: DeviceMutPtr::from_buf(&dst_scales).as_mut_ptr(),
                    num_experts: experts,
                    n_rows: n,
                    k_cols: k,
                    vec4_interleaved,
                    is_w13,
                    scale_format: onecat_ops::ONECAT_NVFP4_SCALES_FP8,
                },
                stream,
            )?;
            anyhow::Ok((download(&dst_codes)?, download(&dst_scales)?))
        };
        let want_w13 = whole(&raw[0], &raw[1], w13_n, hidden, true)?;
        let want_w2 = whole(&raw[2], &raw[3], w2_n, inter, false)?;

        prepack.prepack_layer(
            &Nvfp4ExpertPtrs {
                w13_codes: DevicePtr::from_buf(&raw[0]),
                w13_scales: DevicePtr::from_buf(&raw[1]),
                w2_codes: DevicePtr::from_buf(&raw[2]),
                w2_scales: DevicePtr::from_buf(&raw[3]),
            },
            experts,
            hidden,
            inter,
            Nvfp4Scales::Fp8,
            stream,
        )?;
        assert_eq!(prepack.finish(stream)?, 1);
        assert_eq!((download(&raw[0])?, download(&raw[1])?), want_w13);
        assert_eq!((download(&raw[2])?, download(&raw[3])?), want_w2);
        Ok(())
    }
}

#[cfg(test)]
#[path = "nvfp4_experts_s6_tests.rs"]
mod s6_tests;
