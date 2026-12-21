// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Convert Comfy's blocked NVFP4 checkpoint into the shared SM70 raw layout.
//! Only the layout changes here. E2M1 codes and E4M3 scales are never requantized.
use super::*;
use onecat_ops::{OnecatDequantNvfp4Desc, OnecatQuantLayout, linear, vision};

pub(super) struct Storage {
    scales: Buffer,
    // Consecutive projections can have different FP32 tensor scales.
    spans: Vec<(usize, f32)>,
}

impl Storage {
    pub(super) fn expand(&self, s: &Session, codes: &Buffer, out: &Buffer, k: usize) -> Result<()> {
        self.expand_on_stream(s, codes, out, k, s.compute_stream())
    }
    pub(super) fn expand_on_stream(
        &self,
        s: &Session,
        codes: &Buffer,
        out: &Buffer,
        k: usize,
        stream: onecat_ops::OnecatStream,
    ) -> Result<()> {
        let mut off = 0;
        for &(n, global_scale) in &self.spans {
            let end = off + n * k;
            ensure!(
                out.len() >= 2 * end && codes.len() >= end / 2 && self.scales.len() >= end / 16,
                "NVFP4 projection overrun"
            );
            let d = OnecatDequantNvfp4Desc {
                weight_codes: Ptr::from_buf_offset(codes, off / 2).as_ptr(),
                weight_scales: Ptr::from_buf_offset(&self.scales, off / 16).as_ptr(),
                out_fp16: Mut::from_buf_offset(out, off * 2).as_mut_ptr(),
                global_scale,
                n: n as i32,
                k: k as i32,
                layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
            };
            linear::dequant_nvfp4_to_fp16(s, &d, stream)?;
            off = end;
        }
        Ok(())
    }
}

// Comfy stores even columns in the high nibble, the shared RAW op in the low nibble.
fn to_raw_codes(bytes: &mut [u8]) {
    for code in bytes {
        *code = code.rotate_left(4);
    }
}

// A 128 x 4 tile stores rows in groups of 32. Each 4-byte run is contiguous.
fn unblock(src: &[u8], rows: usize, cols: usize, first: usize, count: usize) -> Result<Vec<u8>> {
    ensure!(
        rows.is_multiple_of(128)
            && cols.is_multiple_of(4)
            && first.is_multiple_of(4)
            && count.is_multiple_of(4)
            && first <= cols
            && count <= cols - first
            && src.len() == rows * cols,
        "invalid NVFP4 scale tile"
    );
    let mut dst = vec![0u8; rows * count];
    for r in 0..rows {
        let base = (r / 128) * 128 * cols + (r % 32) * 16 + ((r % 128) / 32) * 4 + first * 128;
        for c in (0..count).step_by(4) {
            let i = base + c * 128;
            dst[r * count + c..r * count + c + 4].copy_from_slice(&src[i..i + 4]);
        }
    }
    Ok(dst)
}

impl Loader<'_> {
    pub(super) fn nvfp4(
        &self,
        base: &str,
        full_k: usize,
        parts: &[(&str, usize)],
        groups: usize,
        world: usize,
    ) -> Result<Linear> {
        let rank = if world == 1 {
            0
        } else {
            self.s.device_id() as usize
        };
        let (row_parts, col_parts) = if groups == 0 { (1, world) } else { (world, 1) };
        let k = full_k / col_parts;
        let n = parts.iter().map(|p| p.1 / row_parts).sum::<usize>();
        let codes = self.s.alloc_buffer(n * k / 2)?;
        let scales = self.s.alloc_buffer(n * k / 16)?;
        let mut spans = Vec::new();
        let mut row = 0;
        let mut smooth = None;
        for &(part, rows) in parts {
            let key = format!("{base}.{part}");
            let meta = format!("{key}.comfy_quant");
            ensure!(
                self.file
                    .meta(&meta)
                    .is_some_and(|m| m.dtype == Dtype::U8 && m.byte_len <= 4096),
                "invalid {meta}"
            );
            let config: serde_json::Value = serde_json::from_slice(&self.file.read_tensor(&meta)?)?;
            ensure!(config["format"] == "nvfp4", "expected NVFP4 for {key}");
            let w = format!("{key}.weight");
            let sc = format!("{key}.weight_scale");
            let global = format!("{key}.weight_scale_2");
            ensure!(
                self.verify(&w, &[rows, full_k / 2])? == Dtype::U8
                    && self.verify(&sc, &[rows, full_k / 16])? == Dtype::Fp8E4m3
                    && self.verify(&global, &[])? == Dtype::F32,
                "invalid NVFP4 tensors for {key}"
            );
            let g = self.floats(&global, &[])?[0];
            ensure!(g.is_finite() && g > 0., "invalid {global}");
            let pre = format!("{key}.pre_quant_scale");
            let awq = matches!(part, "self_attn.o_proj" | "mlp.down_proj");
            ensure!(
                self.file.meta(&pre).is_some() == awq,
                "unexpected or missing AWQ smoothing for {key}"
            );
            if awq {
                ensure!(
                    world == 1 && parts.len() == 1,
                    "unsupported smoothing {pre}"
                );
                smooth = Some(self.halves(&pre, &[k])?);
            }
            let slices = groups.max(1);
            ensure!(
                rows.is_multiple_of(slices * row_parts * 128),
                "unmatched NVFP4 shards"
            );
            let len = rows / (slices * row_parts);
            for group in 0..slices {
                let start = (group * row_parts + rank / col_parts) * len;
                let col = (rank % col_parts) * k;
                let mut raw = self.file.read_row_slice(&w, start, len)?;
                if col_parts > 1 {
                    for r in 0..len {
                        let from = (r * full_k + col) / 2;
                        raw.copy_within(from..from + k / 2, r * k / 2);
                    }
                    raw.truncate(len * k / 2);
                }
                to_raw_codes(&mut raw);
                let linear = unblock(
                    &self.file.read_row_slice(&sc, start, len)?,
                    len,
                    full_k / 16,
                    col / 16,
                    k / 16,
                )?;
                ensure!(
                    linear.iter().all(|&x| x < 127),
                    "invalid FP8 block scale in {key}"
                );
                write(self.s, &codes, row * k / 2, &raw)?;
                write(self.s, &scales, row * k / 16, &linear)?;
                spans.push((
                    len,
                    if groups == 2 && group == 1 {
                        g * VALUE_SCALE
                    } else {
                        g
                    },
                ));
                row += len;
            }
        }
        ensure!(row == n, "incomplete NVFP4 projection");
        let data = Storage { scales, spans };
        let (weight, packed) = if self.compact {
            (codes, Some(Packed::Nvfp4(data)))
        } else {
            let b = self.s.alloc_buffer(2 * n * k)?;
            data.expand(self.s, &codes, &b, k)?;
            self.s.sync()?;
            (b, None)
        };
        Ok(Linear {
            weight,
            bias: None,
            k,
            n,
            alpha: 1.,
            packed,
            smooth,
        })
    }
}
impl Linear {
    // AWQ applies its per-input-channel scale to activations before GEMM.
    // Reuse the consumed QKV / SwiGLU workspace and keep the FP16 rounding.
    pub(in crate::h3_image) fn smooth_input<'a>(
        &self,
        s: &Session,
        x: &'a Buffer,
        tmp: &'a Buffer,
        m: usize,
    ) -> Result<&'a Buffer> {
        let Some(g) = &self.smooth else { return Ok(x) };
        let bytes = m * self.k * 2;
        ensure!(
            x.len() >= bytes && tmp.len() >= bytes && g.len() == 2 * self.k,
            "short AWQ workspace"
        );
        mem::memset_async(Mut::from_buf(tmp), 0, bytes, s.compute_stream())?;
        vision::layerscale_add_fp16(
            Mut::from_buf(tmp),
            Ptr::from_buf(x),
            Ptr::from_buf(g),
            m as i32,
            self.k as i32,
            s.compute_stream(),
        )?;
        Ok(tmp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires SM70"]
    fn nvfp4_codes_scales_and_smoothing() -> Result<()> {
        let s = Session::new(0)?;
        s.bind_thread()?;
        // Two fused projections with independent FP32 scales. Each row
        // contains two E4M3 blocks, each spanning the entire E2M1 table.
        let mut raw = [0x01u8, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef].repeat(4);
        to_raw_codes(&mut raw);
        let codes = upload(&s, &raw)?;
        let storage = Storage {
            scales: upload(&s, &[0x38u8, 0x40, 0x30, 0x38])?,
            spans: vec![(1, 0.5), (1, 4.)],
        };
        let out = s.alloc_buffer(128)?;
        storage.expand(&s, &codes, &out, 32)?;
        let table = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
        for (i, v) in read::<u16>(&s, &out, 64)?.into_iter().enumerate() {
            let sign = if i % 16 < 8 { 1. } else { -1. };
            let scale = [0.5, 1., 2., 4.][i / 16];
            assert_eq!(f16_to_f32(v), sign * table[i % 8] * scale, "code {i}");
        }
        let mut layer = Linear::from_float(&s, &[1., 1.], &[0.])?;
        layer.smooth = Some(upload(&s, &half_vec(&[0.25, 2.]))?);
        let x = upload(&s, &half_vec(&[4., 1., -8., 0.5]))?;
        let tmp = layer.smooth_input(&s, &x, &out, 2)?;
        assert_eq!(read::<u16>(&s, tmp, 4)?, half_vec(&[1., 2., -2., 1.]));
        Ok(())
    }

    #[test]
    fn inverse_tiled_scales_and_column_shard() -> Result<()> {
        let mut packed = vec![0u8; 256 * 12];
        let mut expected = vec![];
        for block in 0..2 {
            for tile in 0..3 {
                for lane in 0..32 {
                    for stripe in 0..4 {
                        let row = block * 128 + stripe * 32 + lane;
                        for col in 0..4 {
                            let off = (((block * 3 + tile) * 32 + lane) * 4 + stripe) * 4 + col;
                            packed[off] = (row + 5 * (tile * 4 + col)) as u8;
                        }
                    }
                }
            }
        }
        for row in 0..256 {
            for col in 4..12 {
                expected.push((row + 5 * col) as u8);
            }
        }
        assert_eq!(unblock(&packed, 256, 12, 4, 8)?, expected);
        assert!(unblock(&packed, 256, 12, 1, 8).is_err());
        Ok(())
    }
}
