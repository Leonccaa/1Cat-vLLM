// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Safetensors loading, ConvRot INT8 / NVFP4 sharding, and Turbo 8-step LoRA fusion
//! for MiniMax-H3 Ref2VA (TP2 / TP4 SM70).

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::dense_vision::{unpack, unpack_on_stream};
use onecat_ops::{
    DeviceBuffer as Buffer, DeviceMutPtr as Mut, DevicePtr as Ptr, OnecatGemmFp16Desc,
    OnecatStream, Session, linear, mem,
};
use onecat_weights::{
    RawSafetensorsStore as Store, RawStDtype as Dtype, bf16_to_f16, bf16_to_f32, f16_to_f32,
    f32_to_f16,
};

pub const VALUE_SCALE: f32 = 1.0 / 128.0;
pub const REF_SCALE: f32 = 1.0 / 4096.0;
pub const REF_EPS: f32 = 1e-5 * REF_SCALE * REF_SCALE;

pub fn half_vec(x: &[f32]) -> Vec<u16> {
    x.iter().copied().map(f32_to_f16).collect()
}

pub fn upload<T: Copy>(s: &Session, data: &[T]) -> Result<Buffer> {
    let b = s.alloc_buffer(std::mem::size_of_val(data))?;
    write(s, &b, 0, data)?;
    Ok(b)
}

pub fn write<T: Copy>(s: &Session, b: &Buffer, offset: usize, data: &[T]) -> Result<()> {
    ensure!(
        offset <= b.len() && std::mem::size_of_val(data) <= b.len() - offset,
        "upload exceeds allocation"
    );
    if !data.is_empty() {
        mem::memcpy_h2d_slice_async(Mut::from_buf_offset(b, offset), data, s.compute_stream())?;
        s.sync()?;
    }
    Ok(())
}

pub fn read<T: Copy + Default>(s: &Session, b: &Buffer, n: usize) -> Result<Vec<T>> {
    ensure!(
        n <= b.len() / std::mem::size_of::<T>(),
        "read exceeds allocation"
    );
    let mut v = vec![T::default(); n];
    if n > 0 {
        mem::memcpy_d2h_slice_async(&mut v, Ptr::from_buf(b), s.compute_stream())?;
        s.sync()?;
    }
    Ok(v)
}

pub fn check_finite_f16(values: &[u16], stage: &str) -> Result<()> {
    ensure!(
        values.iter().all(|v| v & 0x7c00 != 0x7c00),
        "non-finite {stage} output"
    );
    Ok(())
}

pub fn lookup_token_embed(file: &Store, id: u32, dst: &mut Vec<u16>) -> Result<()> {
    let key = "model.embed_tokens.weight";
    let m = file.meta(key).context("missing embed_tokens")?;
    let bytes = file.read_row_slice(key, id as usize, 1)?;
    match m.dtype {
        Dtype::Bf16 => dst.extend(
            bytes
                .chunks_exact(2)
                .map(|v| bf16_to_f16(u16::from_le_bytes([v[0], v[1]]))),
        ),
        Dtype::F16 => dst.extend(
            bytes
                .chunks_exact(2)
                .map(|v| u16::from_le_bytes([v[0], v[1]])),
        ),
        Dtype::I8 => {
            let sc = file.read_row_slice("model.embed_tokens.weight_scale", id as usize, 1)?;
            let v = f32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]);
            dst.extend(bytes.iter().map(|&b| f32_to_f16((b as i8) as f32 * v)));
        }
        _ => bail!("unsupported embed_tokens dtype"),
    }
    Ok(())
}

pub fn apply_cond_noise_aug(rows: &mut [f32], aug: f32, seed: u64) {
    if aug < 1.0 {
        let noise = super::layout::gaussian_noise(seed, rows.len());
        let scale_n = 1.0 - aug;
        for (r, n) in rows.iter_mut().zip(noise) {
            *r = aug * *r + scale_n * n;
        }
    }
}

/// Sharded low-rank adapter (`W_fp16 += scale * lora_b @ lora_a`) for Turbo 8-step LoRA.
pub struct LoraShard {
    /// `[n, rank]` FP16 row-major.
    pub lora_b: Buffer,
    /// `[k, rank]` FP16 row-major (transposed `lora_A` so `onecat_gemm_fp16(lora_b, lora_a_t)` = `B @ A`).
    pub lora_a_t: Buffer,
    pub rank: usize,
    pub scale: f32,
}

impl LoraShard {
    /// Applies `dst_fp16[n, k] += scale * lora_b[n, rank] @ lora_a_t[k, rank]^T` on `stream`.
    pub fn fuse_into(
        &self,
        s: &Session,
        dst_fp16: &Buffer,
        n: usize,
        k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let d = OnecatGemmFp16Desc {
            a: self.lora_b.as_ptr(),
            b: self.lora_a_t.as_ptr(),
            bias: std::ptr::null(),
            c: dst_fp16.as_mut_ptr(),
            m: n as i32,
            n: k as i32,
            k: self.rank as i32,
            alpha: self.scale,
            beta: 1.0,
            out_fp32: false,
            accumulate_fp32: true,
            row_invariant: false,
        };
        linear::gemm_fp16(s, &d, stream)?;
        Ok(())
    }
}

pub struct Loader<'a> {
    pub s: &'a Session,
    pub file: &'a Store,
    pub lora: Option<&'a Store>,
    pub compact: bool,
}

impl Loader<'_> {
    pub fn verify(&self, key: &str, shape: &[usize]) -> Result<Dtype> {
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
        Self::read_floats_from(self.file, key, shape)
    }

    pub fn read_floats_from(file: &Store, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let m = file.meta(key).with_context(|| format!("missing {key}"))?;
        ensure!(
            m.shape == shape,
            "{key} expected {shape:?}, got {:?}",
            m.shape
        );
        let bytes = file.read_tensor(key)?;
        let values = match m.dtype {
            Dtype::F32 => bytes
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
                .collect(),
            Dtype::Bf16 | Dtype::F16 => bytes
                .chunks_exact(2)
                .map(|v| {
                    let bits = u16::from_le_bytes([v[0], v[1]]);
                    if m.dtype == Dtype::Bf16 {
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
        if let Some(lora_shard) = self.load_lora_shard(key, (k, n), (1, 1, 0), false)? {
            lora_shard.fuse_into(self.s, &weight, n, k, self.s.compute_stream())?;
            self.s.sync()?;
        }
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
            packed_scales: None,
            lora: None,
            alpha: 1.0,
        })
    }

    /// Loads an FP16/BF16 dense projection with TP row (`groups > 0`) or column (`groups == 0`)
    /// sharding. For column-sharded row-parallel projections (`groups == 0`), bias is attached
    /// only on `rank == 0` so `AllReduce(sum)` adds bias exactly once.
    pub fn dense_sharded(
        &self,
        key: &str,
        full_k: usize,
        full_n: usize,
        has_bias: bool,
        groups: usize,
        world: usize,
    ) -> Result<Linear> {
        if world <= 1 {
            return self.dense(key, full_k, full_n, has_bias);
        }
        let rank = self.s.device_id() as usize;
        let (row_parts, col_parts) = if groups == 0 { (1, world) } else { (world, 1) };
        let k = full_k / col_parts;
        let n = full_n / row_parts;
        ensure!(
            rank < world && k * col_parts == full_k && n * row_parts == full_n,
            "incompatible dense TP partition for {key}"
        );
        let w_key = format!("{key}.weight");
        let w_ty = self.verify(&w_key, &[full_n, full_k])?;
        let to_f16_vec = |raw: &[u8], ty: Dtype| -> Result<Vec<u16>> {
            match ty {
                Dtype::F16 => Ok(raw
                    .chunks_exact(2)
                    .map(|v| u16::from_le_bytes([v[0], v[1]]))
                    .collect()),
                Dtype::Bf16 => Ok(raw
                    .chunks_exact(2)
                    .map(|v| bf16_to_f16(u16::from_le_bytes([v[0], v[1]])))
                    .collect()),
                Dtype::F32 => Ok(raw
                    .chunks_exact(4)
                    .map(|v| f32_to_f16(f32::from_le_bytes([v[0], v[1], v[2], v[3]])))
                    .collect()),
                _ => bail!("expected floating-point {key}"),
            }
        };
        let mut w_sharded = Vec::with_capacity(n * k);
        if col_parts > 1 {
            let full_w = to_f16_vec(&self.file.read_tensor(&w_key)?, w_ty)?;
            for r in 0..full_n {
                let start = r * full_k + rank * k;
                w_sharded.extend_from_slice(&full_w[start..start + k]);
            }
        } else {
            let components = groups.max(1);
            ensure!(
                full_n.is_multiple_of(components * row_parts),
                "incompatible dense row groups for {key}"
            );
            let slice = full_n / components / row_parts;
            for g in 0..components {
                let start = (g * row_parts + rank) * slice;
                let raw = self.file.read_row_slice(&w_key, start, slice)?;
                w_sharded.extend(to_f16_vec(&raw, w_ty)?);
            }
        }
        let weight = upload(self.s, &w_sharded)?;

        let bias = if has_bias {
            let b_key = format!("{key}.bias");
            if col_parts > 1 {
                if rank == 0 {
                    Some(self.halves(&b_key, &[full_n])?)
                } else {
                    None
                }
            } else {
                let b_ty = self.verify(&b_key, &[full_n])?;
                let full_b = to_f16_vec(&self.file.read_tensor(&b_key)?, b_ty)?;
                let components = groups.max(1);
                let slice = full_n / components / row_parts;
                let mut b_sharded = Vec::with_capacity(n);
                for g in 0..components {
                    let start = (g * row_parts + rank) * slice;
                    b_sharded.extend_from_slice(&full_b[start..start + slice]);
                }
                Some(upload(self.s, &b_sharded)?)
            }
        } else {
            None
        };
        Ok(Linear {
            weight,
            bias,
            k,
            n,
            packed_scales: None,
            lora: None,
            alpha: 1.0,
        })
    }

    /// Loads a ComfyUI LoRA pair (`diffusion_model.<key>.{lora_A.weight, lora_B.weight, alpha}`)
    /// if present in `self.lora`, applying exact TP row/column sharding and optional SwiGLU value scaling.
    fn load_lora_shard(
        &self,
        key: &str,
        dims: (usize, usize),
        shard: (usize, usize, usize),
        scale_value_half: bool,
    ) -> Result<Option<LoraShard>> {
        let (full_k, full_n) = dims;
        let (groups, world, rank_id) = shard;
        let Some(lora_store) = self.lora else {
            return Ok(None);
        };
        let prefix = format!("diffusion_model.{key}");
        let a_key = format!("{prefix}.lora_A.weight");
        let Some(a_meta) = lora_store.meta(&a_key) else {
            return Ok(None);
        };
        ensure!(a_meta.shape.len() == 2, "invalid LoRA A shape for {a_key}");
        let r = a_meta.shape[0];
        ensure!(
            a_meta.shape[1] == full_k,
            "LoRA A {a_key} expected k={full_k}, got {}",
            a_meta.shape[1]
        );
        let b_key = format!("{prefix}.lora_B.weight");
        let b_meta = lora_store
            .meta(&b_key)
            .with_context(|| format!("missing {b_key}"))?;
        ensure!(
            b_meta.shape == [full_n, r],
            "LoRA B {b_key} expected [{full_n}, {r}], got {:?}",
            b_meta.shape
        );
        let alpha_key = format!("{prefix}.alpha");
        let alpha = if lora_store.meta(&alpha_key).is_some() {
            Self::read_floats_from(lora_store, &alpha_key, &[])?[0]
        } else {
            r as f32
        };
        let scale = alpha / r as f32;

        let (row_parts, col_parts) = if groups == 0 { (1, world) } else { (world, 1) };
        let k = full_k / col_parts;
        let n = full_n / row_parts;

        // Read & transpose A [r, full_k] -> shard cols -> A_t [k, r] FP16.
        let a_f32 = Self::read_floats_from(lora_store, &a_key, &[r, full_k])?;
        let col_start = if col_parts > 1 { rank_id * k } else { 0 };
        let mut a_t = vec![0u16; k * r];
        for ri in 0..r {
            let src_row = ri * full_k + col_start;
            for ci in 0..k {
                a_t[ci * r + ri] = f32_to_f16(a_f32[src_row + ci]);
            }
        }

        // Read B [full_n, r] -> shard rows identically to base weight components -> [n, r] FP16.
        let b_f32 = Self::read_floats_from(lora_store, &b_key, &[full_n, r])?;
        let mut b_sharded = Vec::with_capacity(n * r);
        if row_parts == 1 {
            b_sharded.extend(b_f32.iter().copied());
        } else {
            let components = groups.max(1);
            ensure!(
                full_n.is_multiple_of(components * row_parts),
                "incompatible LoRA row sharding for {key}"
            );
            let slice = full_n / components / row_parts;
            for g in 0..components {
                let start = (g * row_parts + rank_id) * slice;
                b_sharded.extend_from_slice(&b_f32[start * r..(start + slice) * r]);
            }
        }
        if scale_value_half {
            for v in &mut b_sharded[(n / 2) * r..] {
                *v *= VALUE_SCALE;
            }
        }
        let b_f16 = half_vec(&b_sharded);
        Ok(Some(LoraShard {
            lora_b: upload(self.s, &b_f16)?,
            lora_a_t: upload(self.s, &a_t)?,
            rank: r,
            scale,
        }))
    }

    pub fn quant(&self, base: &str, k: usize, parts: &[(&str, usize)]) -> Result<Linear> {
        self.partitioned(base, k, parts, 1, 1)
    }

    /// Loads `int8_tensorwise + convrot_groupsize=256` projection with TP row/col sharding
    /// and optional Turbo LoRA fusion (merged offline into FP16 when `!compact`, or fused on
    /// the async prefetch stream when `compact`).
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
            scales.iter().all(|v| v.is_finite() && *v >= 0.0),
            "invalid scale in {base}"
        );
        if groups == 2 {
            for scale in &mut scales[n / 2..] {
                *scale *= VALUE_SCALE;
            }
        }

        let lora_shard = if parts.len() == 1 {
            let full_n = parts[0].1;
            self.load_lora_shard(
                &format!("{base}.{}", parts[0].0),
                (full_k, full_n),
                (groups, world, rank),
                groups == 2,
            )?
        } else {
            None
        };

        let scale_buf = upload(self.s, &scales)?;
        if self.compact {
            return Ok(Linear {
                weight: codes,
                packed_scales: Some(scale_buf),
                lora: lora_shard,
                alpha: 1.0,
                bias: None,
                k,
                n,
            });
        }
        let weight = self.s.alloc_buffer(n * k * 2)?;
        unpack(self.s, &codes, &scale_buf, &weight, n, k)?;
        if let Some(lora) = lora_shard {
            lora.fuse_into(self.s, &weight, n, k, self.s.compute_stream())?;
        }
        self.s.sync()?;
        Ok(Linear {
            weight,
            packed_scales: None,
            lora: None,
            alpha: 1.0,
            bias: None,
            k,
            n,
        })
    }
}

pub struct Linear {
    pub weight: Buffer,
    pub bias: Option<Buffer>,
    pub k: usize,
    pub n: usize,
    packed_scales: Option<Buffer>,
    lora: Option<LoraShard>,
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
            packed_scales: None,
            lora: None,
            alpha: 1.0,
        })
    }

    pub fn is_packed(&self) -> bool {
        self.packed_scales.is_some()
    }

    pub fn unpack_into(&self, s: &Session, dst: &Buffer, stream: OnecatStream) -> Result<()> {
        if let Some(sc) = &self.packed_scales {
            unpack_on_stream(&self.weight, sc, dst, self.n, self.k, stream)?;
            if let Some(lora) = &self.lora {
                lora.fuse_into(s, dst, self.n, self.k, stream)?;
            }
        }
        Ok(())
    }

    pub fn gemm_offset(
        &self,
        s: &Session,
        x_slice: (&Buffer, usize),
        weight: &Buffer,
        out_slice: (&Buffer, usize),
        m: usize,
        beta: f32,
    ) -> Result<()> {
        let (x, x_off_bytes) = x_slice;
        let (out, out_off_bytes) = out_slice;
        ensure!(
            x_off_bytes + m * self.k * 2 <= x.len() && out_off_bytes + m * self.n * 2 <= out.len(),
            "short GEMM buffer"
        );
        let d = OnecatGemmFp16Desc {
            a: Ptr::from_buf_offset(x, x_off_bytes).as_ptr(),
            b: weight.as_ptr(),
            bias: self.bias.as_ref().map_or(std::ptr::null(), Buffer::as_ptr),
            c: Mut::from_buf_offset(out, out_off_bytes).as_mut_ptr(),
            m: m as i32,
            n: self.n as i32,
            k: self.k as i32,
            alpha: self.alpha,
            beta,
            out_fp32: false,
            accumulate_fp32: true,
            row_invariant: false,
        };
        linear::gemm_fp16(s, &d, s.compute_stream())?;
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
        self.gemm_offset(s, (x, 0), weight, (out, 0), m, 0.0)
    }

    pub fn run(
        &self,
        s: &Session,
        x: &Buffer,
        out: &Buffer,
        m: usize,
        scratch: &Buffer,
    ) -> Result<()> {
        if self.is_packed() {
            self.unpack_into(s, scratch, s.compute_stream())?;
            self.gemm(s, x, scratch, out, m)
        } else {
            self.gemm(s, x, &self.weight, out, m)
        }
    }
}
