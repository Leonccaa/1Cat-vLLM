// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;
mod nvfp4;
enum Packed {
    ConvRot(Buffer),
    Nvfp4(nvfp4::Storage),
}
use anyhow::bail;
use onecat_ops::dense_vision::{unpack, unpack_on_stream};
use onecat_weights::{RawSafetensorsStore as Store, RawStDtype as Dtype, bf16_to_f16, bf16_to_f32};

pub(super) fn upload<T: Copy>(s: &Session, data: &[T]) -> Result<Buffer> {
    let b = s.alloc_buffer(std::mem::size_of_val(data))?;
    write(s, &b, 0, data)?;
    Ok(b)
}
pub(super) fn write<T: Copy>(s: &Session, b: &Buffer, offset: usize, data: &[T]) -> Result<()> {
    ensure!(
        offset <= b.len() && std::mem::size_of_val(data) <= b.len() - offset,
        "upload exceeds allocation"
    );
    mem::memcpy_h2d_slice_async(Mut::from_buf_offset(b, offset), data, s.compute_stream())?;
    s.sync()?;
    Ok(())
}
pub(super) fn read<T: Copy + Default>(s: &Session, b: &Buffer, n: usize) -> Result<Vec<T>> {
    ensure!(
        n <= b.len() / std::mem::size_of::<T>(),
        "read exceeds allocation"
    );
    let mut v = vec![T::default(); n];
    mem::memcpy_d2h_slice_async(&mut v, Ptr::from_buf(b), s.compute_stream())?;
    s.sync()?;
    Ok(v)
}

pub(super) struct Loader<'a> {
    pub s: &'a Session,
    pub file: &'a Store,
    pub compact: bool,
    pub nvfp4: bool,
}
impl Loader<'_> {
    fn verify(&self, key: &str, shape: &[usize]) -> Result<Dtype> {
        let m = self
            .file
            .meta(key)
            .with_context(|| format!("missing {key}"))?;
        ensure!(
            m.shape == shape,
            "{key} expected {shape:?}, got {:?}",
            m.shape
        );
        Ok(m.dtype)
    }
    pub fn floats(&self, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let ty = self.verify(key, shape)?;
        let bytes = self.file.read_tensor(key)?;
        let values = match ty {
            Dtype::F32 => bytes
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
                .collect(),
            Dtype::Bf16 | Dtype::F16 => bytes
                .chunks_exact(2)
                .map(|v| {
                    let bits = u16::from_le_bytes([v[0], v[1]]);
                    if ty == Dtype::Bf16 {
                        bf16_to_f32(bits)
                    } else {
                        f16_to_f32(bits)
                    }
                })
                .collect(),
            _ => bail!("expected floating-point {key}"),
        };
        Ok(values)
    }
    pub fn halves(&self, key: &str, shape: &[usize]) -> Result<Buffer> {
        let ty = self.verify(key, shape)?;
        if ty == Dtype::F16 {
            return upload(self.s, &self.file.read_tensor(key)?);
        }
        if ty == Dtype::Bf16 {
            let mut bytes = self.file.read_tensor(key)?;
            for v in bytes.chunks_exact_mut(2) {
                v.copy_from_slice(&bf16_to_f16(u16::from_le_bytes([v[0], v[1]])).to_le_bytes());
            }
            return upload(self.s, &bytes);
        }
        upload(self.s, &half_vec(&self.floats(key, shape)?))
    }
    pub fn residual_projection(&self, key: &str, k: usize, n: usize) -> Result<Linear> {
        let mut op = self.dense(key, k, n, false)?;
        op.alpha = REF_SCALE;
        let bias = self.floats(&format!("{key}.bias"), &[n])?;
        op.bias = Some(upload(
            self.s,
            &bias
                .iter()
                .map(|x| f32_to_f16(*x * REF_SCALE))
                .collect::<Vec<_>>(),
        )?);
        Ok(op)
    }
    pub fn dense(&self, key: &str, k: usize, n: usize, bias: bool) -> Result<Linear> {
        let weight = self.halves(&format!("{key}.weight"), &[n, k])?;
        let bias = if bias {
            Some(self.halves(&format!("{key}.bias"), &[n])?)
        } else {
            None
        };
        Ok(Linear {
            weight,
            bias,
            k,
            n,
            packed: None,
            smooth: None,
            alpha: 1.,
        })
    }
    // Concatenate Q/K/V and gate/up before dispatch. Quantization is per
    // output row, so concatenating scales preserves the original groups.
    pub fn quant(&self, base: &str, k: usize, parts: &[(&str, usize)]) -> Result<Linear> {
        self.partitioned(base, k, parts, 1, 1)
    }
    // Row shards split each fused Q/K/V or gate/up component separately.
    // Column shards (groups == 0) never split a 256-value rotation group.
    pub fn partitioned(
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
        ensure!(
            rank < world && k * col_parts == full_k && k.is_multiple_of(256),
            "incompatible ConvRot partition"
        );
        let n = parts.iter().map(|p| p.1 / row_parts).sum::<usize>();
        ensure!(!parts.is_empty(), "empty projection");
        if self.nvfp4 {
            return self.nvfp4(base, full_k, parts, groups, world);
        }
        let codes = self.s.alloc_buffer(n * k)?;
        let mut scales = Vec::with_capacity(n);
        for &(part, rows) in parts {
            let key = format!("{base}.{part}");
            let w = format!("{key}.weight");
            ensure!(
                self.verify(&w, &[rows, full_k])? == Dtype::I8,
                "expected I8 {w}"
            );
            let meta = format!("{key}.comfy_quant");
            let m = self
                .file
                .meta(&meta)
                .context("missing quantization metadata")?;
            ensure!(
                m.dtype == Dtype::U8 && m.byte_len <= 4096,
                "invalid quantization metadata for {key}"
            );
            let config: serde_json::Value = serde_json::from_slice(&self.file.read_tensor(&meta)?)?;
            ensure!(
                config["format"] == "int8_tensorwise"
                    && config["convrot"] == true
                    && config["convrot_groupsize"] == 256,
                "unsupported ConvRot format for {key}"
            );

            let scale_name = format!("{key}.weight_scale");
            ensure!(
                self.verify(&scale_name, &[rows, 1])? == Dtype::F32,
                "invalid scales for {key}"
            );
            let all_scales = self.floats(&scale_name, &[rows, 1])?;
            if col_parts > 1 {
                let mut data = self.file.read_tensor(&w)?;
                for r in 0..rows {
                    let from = r * full_k + rank * k;
                    data.copy_within(from..from + k, r * k);
                }
                write(self.s, &codes, k * scales.len(), &data[..rows * k])?;
                scales.extend(all_scales);
            } else {
                let components = groups.max(1);
                ensure!(
                    rows.is_multiple_of(components * row_parts),
                    "incompatible fused rows"
                );
                let slice = rows / components / row_parts;
                for g in 0..components {
                    let start = (g * row_parts + rank) * slice;
                    write(
                        self.s,
                        &codes,
                        k * scales.len(),
                        &self.file.read_row_slice(&w, start, slice)?,
                    )?;
                    scales.extend_from_slice(&all_scales[start..start + slice]);
                }
            }
        }
        ensure!(
            scales.iter().all(|v| v.is_finite() && *v >= 0.),
            "invalid scale in {base}"
        );
        // Only the value half is linear through SwiGLU. Keep the gate
        // unchanged and undo this exact binary scale in the down GEMM.
        if groups == 2 {
            for scale in &mut scales[n / 2..] {
                *scale *= VALUE_SCALE;
            }
        }
        let scale = upload(self.s, &scales)?;
        if self.compact {
            return Ok(Linear {
                weight: codes,
                packed: Some(Packed::ConvRot(scale)),
                smooth: None,
                alpha: 1.,
                bias: None,
                k,
                n,
            });
        }
        let weight = self.s.alloc_buffer(n * k * 2)?;
        unpack(self.s, &codes, &scale, &weight, n, k)?;
        self.s.sync()?;
        Ok(Linear {
            weight,
            packed: None,
            smooth: None,
            alpha: 1.,
            bias: None,
            k,
            n,
        })
    }
}

pub(super) struct Linear {
    pub weight: Buffer,
    pub bias: Option<Buffer>,
    pub k: usize,
    pub n: usize,
    packed: Option<Packed>,
    smooth: Option<Buffer>,
    pub alpha: f32,
}
impl Linear {
    pub fn from_float(s: &Session, w: &[f32], b: &[f32]) -> Result<Self> {
        ensure!(
            !b.is_empty() && w.len().is_multiple_of(b.len()),
            "invalid affine shape"
        );
        Ok(Self {
            weight: upload(s, &half_vec(w))?,
            bias: Some(upload(s, &half_vec(b))?),
            k: w.len() / b.len(),
            n: b.len(),
            packed: None,
            smooth: None,
            alpha: 1.,
        })
    }
    pub fn is_packed(&self) -> bool {
        self.packed.is_some()
    }
    pub fn unpack_into(
        &self,
        s: &Session,
        dst: &Buffer,
        stream: onecat_ops::OnecatStream,
    ) -> Result<()> {
        if let Some(packed) = &self.packed {
            match packed {
                Packed::ConvRot(sc) => {
                    unpack_on_stream(&self.weight, sc, dst, self.n, self.k, stream)?
                }
                Packed::Nvfp4(st) => st.expand_on_stream(s, &self.weight, dst, self.k, stream)?,
            }
        }
        Ok(())
    }
    pub fn gemm(
        &self,
        s: &Session,
        x: &Buffer,
        weight: &Buffer,
        out: &Buffer,
        m: usize,
    ) -> Result<()> {
        ensure!(
            x.len() >= m * self.k * 2 && out.len() >= m * self.n * 2,
            "invalid GEMM capacity"
        );
        onecat_ops::linear::gemm_fp16(
            s,
            &onecat_ops::OnecatGemmFp16Desc {
                a: x.as_ptr(),
                b: weight.as_ptr(),
                bias: self.bias.as_ref().map_or(std::ptr::null(), Buffer::as_ptr),
                c: out.as_mut_ptr(),
                m: m as i32,
                n: self.n as i32,
                k: self.k as i32,
                alpha: self.alpha,
                beta: 0.,
                out_fp32: false,
                accumulate_fp32: true,
                row_invariant: false,
            },
            s.compute_stream(),
        )
    }
    pub fn run(
        &self,
        s: &Session,
        x: &Buffer,
        out: &Buffer,
        m: usize,
        scratch: &Buffer,
    ) -> Result<()> {
        let w = if self.is_packed() {
            self.unpack_into(s, scratch, s.compute_stream())?;
            scratch
        } else {
            &self.weight
        };
        self.gemm(s, x, w, out, m)
    }
}
