// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.1 — Pure-Rust Safe Safetensors Loader for SM70 Whisper-v3-turbo + Ultravox AudioTower (0 unsafe).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, OnecatStream, Session};
use serde_json::Value;

/// Static architectural hyperparameters for Whisper Encoder + Ultravox SwiGLU Projector.
#[derive(Debug, Clone, Copy)]
pub struct AudioTowerConfig {
    pub num_mel_bins: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub max_source_positions: usize,
    pub stack_factor: usize,
    pub projector_hidden: usize,
    pub text_hidden: usize,
    pub ple_media_token_id: i32,
    pub has_whisper_decoder: bool,
}

pub(crate) struct WhisperLayerWeights {
    pub self_attn_ln_w: DeviceBuffer,
    pub self_attn_ln_b: DeviceBuffer,
    pub q_w: DeviceBuffer,
    pub q_b: DeviceBuffer,
    pub k_w: DeviceBuffer,
    pub v_w: DeviceBuffer,
    pub v_b: DeviceBuffer,
    pub out_w: DeviceBuffer,
    pub out_b: DeviceBuffer,
    pub final_ln_w: DeviceBuffer,
    pub final_ln_b: DeviceBuffer,
    pub fc1_w: DeviceBuffer,
    pub fc1_b: DeviceBuffer,
    pub fc2_w: DeviceBuffer,
    pub fc2_b: DeviceBuffer,
}

pub(crate) struct UltravoxProjectorWeights {
    pub ln_pre_w: DeviceBuffer,
    pub linear_1_w: DeviceBuffer,
    pub ln_mid_w: DeviceBuffer,
    pub linear_2_w: DeviceBuffer,
}

pub(crate) struct AudioTowerWeights {
    pub config: AudioTowerConfig,
    pub conv1_w: DeviceBuffer,
    pub conv1_b: DeviceBuffer,
    pub conv2_w: DeviceBuffer,
    pub conv2_b: DeviceBuffer,
    pub embed_pos: DeviceBuffer,
    pub layers: Vec<WhisperLayerWeights>,
    pub final_ln_w: DeviceBuffer,
    pub final_ln_b: DeviceBuffer,
    pub projector: UltravoxProjectorWeights,
}

struct TensorEntry {
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

pub(crate) struct SafetensorsReader {
    file: File,
    data_offset: u64,
    entries: HashMap<String, TensorEntry>,
}

impl SafetensorsReader {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let mut file =
            File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .with_context(|| format!("truncated safetensors header in {}", path.display()))?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > 64 * 1024 * 1024 {
            bail!(
                "invalid safetensors header_len {header_len} in {}",
                path.display()
            );
        }
        let mut hdr_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut hdr_bytes)
            .with_context(|| format!("failed to read safetensors header in {}", path.display()))?;
        let root: Value = serde_json::from_slice(&hdr_bytes)
            .with_context(|| format!("invalid safetensors JSON in {}", path.display()))?;
        let obj = root
            .as_object()
            .context("safetensors header is not a JSON object")?;

        let mut entries = HashMap::with_capacity(obj.len());
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val
                .get("dtype")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let shape: Vec<usize> = val
                .get("shape")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_u64)
                        .map(|n| n as usize)
                        .collect()
                })
                .unwrap_or_default();
            let offs = val
                .get("data_offsets")
                .and_then(Value::as_array)
                .context("missing data_offsets")?;
            let start = offs.first().and_then(Value::as_u64).unwrap_or(0);
            let end = offs.get(1).and_then(Value::as_u64).unwrap_or(0);
            entries.insert(
                name.clone(),
                TensorEntry {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            file,
            data_offset: 8 + header_len,
            entries,
        })
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub(crate) fn read_fp16(&mut self, name: &str) -> Result<(Vec<usize>, Vec<u16>)> {
        let entry = self
            .entries
            .get(name)
            .with_context(|| format!("missing safetensors tensor '{name}'"))?;
        let dtype = entry.dtype.clone();
        let shape = entry.shape.clone();
        let n_bytes = entry
            .end
            .checked_sub(entry.start)
            .context("invalid tensor data_offsets")? as usize;
        let mut raw = vec![0u8; n_bytes];
        self.file
            .seek(SeekFrom::Start(self.data_offset + entry.start))
            .with_context(|| format!("failed to seek to tensor '{name}'"))?;
        self.file
            .read_exact(&mut raw)
            .with_context(|| format!("failed to read tensor '{name}'"))?;
        let fp16 = match dtype.as_str() {
            "F16" => raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| bf16_to_f16_bits(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32_to_f16_bits(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect(),
            other => bail!("unsupported safetensors dtype '{other}' for tensor '{name}'"),
        };
        Ok((shape, fp16))
    }
}

/// Converts IEEE-754 f32 to IEEE-754 FP16 bit pattern (round-to-nearest-even, finite clamp).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let clamped = if val.is_nan() {
        0.0f32
    } else {
        val.clamp(-65_504.0, 65_504.0)
    };
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7bff;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (14 - new_exp);
        let round = (mant + 1) >> 1;
        return sign | (round as u16);
    }
    let round_bit = (frac >> 12) & 1;
    let sticky = (frac & 0x0fff) != 0;
    let lsb = (frac >> 13) & 1;
    let mut f16_frac = (frac >> 13) as u16;
    if round_bit != 0 && (sticky || lsb != 0) {
        f16_frac += 1;
        if f16_frac == 0x0400 {
            let e = (new_exp + 1) as u16;
            return if e >= 31 {
                sign | 0x7bff
            } else {
                sign | (e << 10)
            };
        }
    }
    sign | ((new_exp as u16) << 10) | f16_frac
}

#[inline]
pub fn bf16_to_f16_bits(bf: u16) -> u16 {
    f32_to_f16_bits(f32::from_bits(u32::from(bf) << 16))
}

/// Converts IEEE-754 FP16 bit pattern to f32 (pure safe Rust).
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * (1.0f32 / 16_777_216.0);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        let f_bits = sign | 0x7F80_0000 | (mant << 13);
        return f32::from_bits(f_bits);
    }
    let f_exp = (u32::from(exp) + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Transposes PyTorch Conv1d weight `[out_c, in_c, k]` into GEMM row-major `[out_c, k * in_c]`.
pub(crate) fn transpose_conv1d_weight_for_gemm(
    src: &[u16],
    out_c: usize,
    in_c: usize,
    k: usize,
) -> Result<Vec<u16>> {
    if src.len() != out_c * in_c * k {
        bail!("conv1d weight len {} != {out_c}*{in_c}*{k}", src.len());
    }
    let mut dst = vec![0u16; src.len()];
    let row_stride = k * in_c;
    for o in 0..out_c {
        for c in 0..in_c {
            for dt in 0..k {
                dst[o * row_stride + dt * in_c + c] = src[(o * in_c + c) * k + dt];
            }
        }
    }
    Ok(dst)
}

/// Swaps `[0..half_rows]` and `[half_rows..2*half_rows]` so Ultravox's `x, gate = chunk(2);
/// silu(gate) * x` matches `onecat_silu_and_mul_fp16` (`silu(first_half) * second_half`).
pub(crate) fn swap_swiglu_halves(w: &mut [u16], half_rows: usize, cols: usize) -> Result<()> {
    let half_elems = half_rows * cols;
    if w.len() != half_elems * 2 {
        bail!("swiglu weight len {} != 2*{half_rows}*{cols}", w.len());
    }
    let (top, bot) = w.split_at_mut(half_elems);
    top.swap_with_slice(bot);
    Ok(())
}

pub(crate) fn upload_fp16(
    sess: &Session,
    data: &[u16],
    stream: OnecatStream,
) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(data.len() * 2)?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), data, stream)?;
    Ok(buf)
}

pub(crate) fn load_audio_tower_weights(
    sess: &Session,
    whisper_dir: &Path,
    projector_dir: &Path,
    stream: OnecatStream,
) -> Result<AudioTowerWeights> {
    let w_cfg_str = std::fs::read_to_string(whisper_dir.join("config.json"))
        .with_context(|| format!("failed to read {}/config.json", whisper_dir.display()))?;
    let w_cfg: Value = serde_json::from_str(&w_cfg_str)?;
    let p_cfg_str = std::fs::read_to_string(projector_dir.join("config.json"))
        .with_context(|| format!("failed to read {}/config.json", projector_dir.display()))?;
    let p_cfg: Value = serde_json::from_str(&p_cfg_str)?;

    let d_model = w_cfg["d_model"].as_u64().unwrap_or(1280) as usize;
    let num_layers = w_cfg["encoder_layers"].as_u64().unwrap_or(32) as usize;
    let num_heads = w_cfg["encoder_attention_heads"].as_u64().unwrap_or(20) as usize;
    let ffn_dim = w_cfg["encoder_ffn_dim"].as_u64().unwrap_or(5120) as usize;
    let num_mel_bins = w_cfg["num_mel_bins"].as_u64().unwrap_or(128) as usize;
    let max_source_positions = w_cfg["max_source_positions"].as_u64().unwrap_or(1500) as usize;
    let stack_factor = p_cfg["stack_factor"].as_u64().unwrap_or(8) as usize;
    let projector_hidden = p_cfg["hidden_size"].as_u64().unwrap_or(4096) as usize;
    let ple_media_token_id = p_cfg["ple_media_token_id"].as_i64().unwrap_or(248_056) as i32;

    let mut wr = SafetensorsReader::open(&whisper_dir.join("model.safetensors"))?;
    let mut pr = SafetensorsReader::open(&projector_dir.join("projector.safetensors"))?;

    let (_, c1_raw) = wr.read_fp16("model.encoder.conv1.weight")?;
    let c1_gemm = transpose_conv1d_weight_for_gemm(&c1_raw, d_model, num_mel_bins, 3)?;
    let (_, c1_b) = wr.read_fp16("model.encoder.conv1.bias")?;
    let (_, c2_raw) = wr.read_fp16("model.encoder.conv2.weight")?;
    let c2_gemm = transpose_conv1d_weight_for_gemm(&c2_raw, d_model, d_model, 3)?;
    let (_, c2_b) = wr.read_fp16("model.encoder.conv2.bias")?;
    let (_, pos_w) = wr.read_fp16("model.encoder.embed_positions.weight")?;

    let mut layers = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let p = format!("model.encoder.layers.{i}");
        layers.push(WhisperLayerWeights {
            self_attn_ln_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn_layer_norm.weight"))?.1,
                stream,
            )?,
            self_attn_ln_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn_layer_norm.bias"))?.1,
                stream,
            )?,
            q_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.q_proj.weight"))?.1,
                stream,
            )?,
            q_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.q_proj.bias"))?.1,
                stream,
            )?,
            k_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.k_proj.weight"))?.1,
                stream,
            )?,
            v_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.v_proj.weight"))?.1,
                stream,
            )?,
            v_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.v_proj.bias"))?.1,
                stream,
            )?,
            out_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.out_proj.weight"))?.1,
                stream,
            )?,
            out_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.self_attn.out_proj.bias"))?.1,
                stream,
            )?,
            final_ln_w: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.final_layer_norm.weight"))?.1,
                stream,
            )?,
            final_ln_b: upload_fp16(
                sess,
                &wr.read_fp16(&format!("{p}.final_layer_norm.bias"))?.1,
                stream,
            )?,
            fc1_w: upload_fp16(sess, &wr.read_fp16(&format!("{p}.fc1.weight"))?.1, stream)?,
            fc1_b: upload_fp16(sess, &wr.read_fp16(&format!("{p}.fc1.bias"))?.1, stream)?,
            fc2_w: upload_fp16(sess, &wr.read_fp16(&format!("{p}.fc2.weight"))?.1, stream)?,
            fc2_b: upload_fp16(sess, &wr.read_fp16(&format!("{p}.fc2.bias"))?.1, stream)?,
        });
    }
    let final_ln_w = upload_fp16(
        sess,
        &wr.read_fp16("model.encoder.layer_norm.weight")?.1,
        stream,
    )?;
    let final_ln_b = upload_fp16(
        sess,
        &wr.read_fp16("model.encoder.layer_norm.bias")?.1,
        stream,
    )?;

    let (_, ln_pre_w) = pr.read_fp16("multi_modal_projector.ln_pre.weight")?;
    let (_, mut l1_w) = pr.read_fp16("multi_modal_projector.linear_1.weight")?;
    let (_, ln_mid_w) = pr.read_fp16("multi_modal_projector.ln_mid.weight")?;
    let (l2_shape, l2_w) = pr.read_fp16("multi_modal_projector.linear_2.weight")?;
    let text_hidden = *l2_shape.first().context("empty linear_2 shape")?;
    let stacked_dim = d_model * stack_factor;
    swap_swiglu_halves(&mut l1_w, projector_hidden / 2, stacked_dim)?;

    let weights = AudioTowerWeights {
        config: AudioTowerConfig {
            num_mel_bins,
            d_model,
            num_layers,
            num_heads,
            head_dim: d_model / num_heads.max(1),
            ffn_dim,
            max_source_positions,
            stack_factor,
            projector_hidden,
            text_hidden,
            ple_media_token_id,
            has_whisper_decoder: false,
        },
        conv1_w: upload_fp16(sess, &c1_gemm, stream)?,
        conv1_b: upload_fp16(sess, &c1_b, stream)?,
        conv2_w: upload_fp16(sess, &c2_gemm, stream)?,
        conv2_b: upload_fp16(sess, &c2_b, stream)?,
        embed_pos: upload_fp16(sess, &pos_w, stream)?,
        layers,
        final_ln_w,
        final_ln_b,
        projector: UltravoxProjectorWeights {
            ln_pre_w: upload_fp16(sess, &ln_pre_w, stream)?,
            linear_1_w: upload_fp16(sess, &l1_w, stream)?,
            ln_mid_w: upload_fp16(sess, &ln_mid_w, stream)?,
            linear_2_w: upload_fp16(sess, &l2_w, stream)?,
        },
    };
    ops_mem::stream_sync(stream)?;
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::{
        bf16_to_f16_bits, f32_to_f16_bits, swap_swiglu_halves, transpose_conv1d_weight_for_gemm,
    };

    #[test]
    fn f32_and_bf16_conversion_matches_ieee754() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(bf16_to_f16_bits(0x3F80), 0x3C00); // 1.0
        assert_eq!(bf16_to_f16_bits(0xBF00), 0xB800); // -0.5
    }

    #[test]
    fn conv1d_transpose_matches_im2col_layout() {
        // out_c=2, in_c=2, k=3: src[(o*in_c + c)*k + dt]
        let src: Vec<u16> = (0u16..12).collect();
        let dst = transpose_conv1d_weight_for_gemm(&src, 2, 2, 3).expect("valid shape");
        // For o=0: dt=0 -> (c=0:0, c=1:3), dt=1 -> (c=0:1, c=1:4), dt=2 -> (c=0:2, c=1:5)
        assert_eq!(&dst[0..6], &[0, 3, 1, 4, 2, 5]);
        // For o=1: dt=0 -> (6, 9), dt=1 -> (7, 10), dt=2 -> (8, 11)
        assert_eq!(&dst[6..12], &[6, 9, 7, 10, 8, 11]);
    }

    #[test]
    fn swiglu_swap_exchanges_x_and_gate_halves() {
        let mut w: Vec<u16> = vec![1, 2, 3, 4, 10, 20, 30, 40];
        swap_swiglu_halves(&mut w, 2, 2).expect("valid shape");
        assert_eq!(w, vec![10, 20, 30, 40, 1, 2, 3, 4]);
    }
}
