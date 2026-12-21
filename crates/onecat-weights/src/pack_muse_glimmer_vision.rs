// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer 1.5 vision sidecar packer: the 50-layer vision tower, the adapter, the projection
// into the text model and the metadata the SM70 tower needs, written as its own `.1cw` per rank
// beside the text pack (`<pack_dir>/vision_tp{N}/rank{r}.1cw`). The text pack is untouched, so a
// text-only start never pays for it and an existing pack stays a cache hit.
//
// Every vision linear is dequantized to FP16 here (MXFP8 q/k/v/proj/fc2, NVFP4 fc1, BF16 rest):
// the tower runs FP16 GEMMs with FP32 accumulation and an FP32 residual stream on SM70. Attention
// (q/k/v by head, proj by input column) and the MLP (fc1 by row, fc2 by column) are TP-sharded;
// norms, patch embedding, position table, adapter and projection are replicated.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::info;

use crate::gguf_dequant::f32_to_f16;
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{NVFP4_E2M1_LUT, bytes_to_f32, fp8_e4m3_to_f32};
use crate::safetensors::SafetensorsSource;
use crate::source::WeightSource;

/// Architecture string written into every vision sidecar shard.
pub const MUSE_GLIMMER_VISION_ARCH: &str = "muse_glimmer_vision";

/// Metadata stored as `mgv.meta_json` in every vision sidecar shard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerVisionMeta {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    /// Side of the learned position-embedding grid (`pos_emb_height == pos_emb_width`).
    pub pos_side: usize,
    /// `true` for a layer that attends inside 32x32-patch windows, `false` for whole-image.
    pub layer_is_window: Vec<bool>,
    pub layer_norm_eps: f32,
    pub rope_theta: f64,
    pub out_hidden_size: usize,
    pub projector_hidden_size: usize,
    pub text_hidden_size: usize,
    pub text_rms_eps: f32,
    pub image_token_id: i32,
    pub tp_size: usize,
}

/// Parses `mgv.meta_json` bytes.
pub fn parse_muse_glimmer_vision_meta(bytes: &[u8]) -> Result<MuseGlimmerVisionMeta> {
    serde_json::from_slice(bytes).context("failed to parse mgv.meta_json")
}

/// `ONECAT_VISION=0|off|false|no` keeps vision towers unloaded (and their sidecars unpacked).
pub fn vision_switched_on() -> bool {
    crate::loader_vision::vision_switched_on()
}

/// Directory of the vision sidecar inside a text pack directory.
pub fn muse_glimmer_vision_dir(pack_dir: &Path, tp: usize) -> PathBuf {
    pack_dir.join(format!("vision_tp{tp}"))
}

/// `true` when `model_dir` is a Muse-Glimmer checkpoint that carries a vision tower.
pub fn muse_glimmer_has_vision(model_dir: &Path) -> bool {
    let Ok(text) = fs::read_to_string(model_dir.join("config.json")) else {
        return false;
    };
    let Ok(root) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    let is_mg = root
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|m| m == "muse_glimmer");
    is_mg && root.get("vision_config").is_some_and(Value::is_object)
}

/// Makes sure the vision sidecar for `tp` exists beside `pack_dir`; packs it from `model_dir` when
/// it is missing. Written to a temporary directory and renamed, so a stopped start leaves nothing
/// half-written behind. Returns the sidecar directory.
pub fn ensure_muse_glimmer_vision_pack(
    model_dir: &Path,
    pack_dir: &Path,
    tp: usize,
) -> Result<PathBuf> {
    let dir = muse_glimmer_vision_dir(pack_dir, tp);
    if (0..tp).all(|r| dir.join(format!("rank{r}.1cw")).is_file()) {
        info!(dir = %dir.display(), "Muse-Glimmer vision sidecar present");
        return Ok(dir);
    }
    let tmp = pack_dir.join(format!(".vision_tp{tp}.tmp.{}", std::process::id()));
    if tmp.exists() {
        fs::remove_dir_all(&tmp).ok();
    }
    fs::create_dir_all(&tmp).with_context(|| format!("creating '{}'", tmp.display()))?;
    let res = pack_muse_glimmer_vision(model_dir, &tmp, tp);
    if let Err(e) = res {
        fs::remove_dir_all(&tmp).ok();
        return Err(e);
    }
    if dir.exists() {
        fs::remove_dir_all(&dir).ok();
    }
    fs::rename(&tmp, &dir)
        .with_context(|| format!("renaming '{}' to '{}'", tmp.display(), dir.display()))?;
    Ok(dir)
}

fn cfg_usize(v: &Value, key: &str) -> Result<usize> {
    v.get(key)
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| anyhow::anyhow!("vision_config.{key} missing"))
}

fn meta_from_config(root: &Value, tp: usize) -> Result<MuseGlimmerVisionMeta> {
    let vc = root
        .get("vision_config")
        .ok_or_else(|| anyhow::anyhow!("config.json has no vision_config"))?;
    let tc = root
        .get("text_config")
        .ok_or_else(|| anyhow::anyhow!("config.json has no text_config"))?;
    let hidden_size = cfg_usize(vc, "hidden_size")?;
    let num_heads = cfg_usize(vc, "num_attention_heads")?;
    let num_layers = cfg_usize(vc, "num_hidden_layers")?;
    let types = vc
        .get("layer_types")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("vision_config.layer_types missing"))?;
    if types.len() != num_layers {
        bail!(
            "vision_config.layer_types has {} entries for {num_layers} layers",
            types.len()
        );
    }
    let layer_is_window = types
        .iter()
        .map(|t| match t.as_str() {
            Some("window_attention") => Ok(true),
            Some("full_attention") => Ok(false),
            other => bail!("unknown vision layer type {other:?}"),
        })
        .collect::<Result<Vec<_>>>()?;
    let pos_h = cfg_usize(vc, "pos_emb_height")?;
    let pos_w = cfg_usize(vc, "pos_emb_width")?;
    if pos_h != pos_w {
        bail!("Muse-Glimmer vision: non-square position grid {pos_h}x{pos_w} is not supported");
    }
    let rope_theta = vc
        .get("rope_parameters")
        .and_then(|r| r.get("rope_theta"))
        .and_then(Value::as_f64)
        .unwrap_or(10000.0);
    let m = MuseGlimmerVisionMeta {
        hidden_size,
        intermediate_size: cfg_usize(vc, "intermediate_size")?,
        num_layers,
        num_heads,
        head_dim: hidden_size / num_heads,
        patch_size: cfg_usize(vc, "patch_size")?,
        merge_size: cfg_usize(vc, "merge_size")?,
        pos_side: pos_h,
        layer_is_window,
        layer_norm_eps: vc
            .get("layer_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-5) as f32,
        rope_theta,
        out_hidden_size: root
            .get("out_hidden_size")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize,
        projector_hidden_size: root
            .get("projector_hidden_size")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize,
        text_hidden_size: cfg_usize(tc, "hidden_size")?,
        text_rms_eps: tc
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-5) as f32,
        image_token_id: root
            .get("image_token_id")
            .and_then(Value::as_i64)
            .unwrap_or(200_092) as i32,
        tp_size: tp,
    };
    if hidden_size % num_heads != 0
        || num_heads % tp != 0
        || !m.intermediate_size.is_multiple_of(tp)
    {
        bail!(
            "Muse-Glimmer vision: hidden {hidden_size}, heads {num_heads}, intermediate {} do not split over tp {tp}",
            m.intermediate_size
        );
    }
    if m.out_hidden_size != hidden_size * m.merge_size * m.merge_size {
        bail!(
            "Muse-Glimmer vision: out_hidden_size {} != hidden {hidden_size} x merge {}^2",
            m.out_hidden_size,
            m.merge_size
        );
    }
    Ok(m)
}

/// Row-major f32 matrix read back from the checkpoint.
struct Mat {
    rows: usize,
    cols: usize,
    v: Vec<f32>,
}

impl Mat {
    fn rows(&self, start: usize, count: usize) -> Vec<f32> {
        self.v[start * self.cols..(start + count) * self.cols].to_vec()
    }

    fn cols(&self, start: usize, count: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rows * count);
        for r in 0..self.rows {
            out.extend_from_slice(&self.v[r * self.cols + start..r * self.cols + start + count]);
        }
        out
    }
}

fn shape2(src: &SafetensorsSource, key: &str) -> Result<(usize, usize)> {
    let m = src
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
    if m.shape.len() != 2 {
        bail!("'{key}' expected 2D, got {:?}", m.shape);
    }
    Ok((m.shape[0], m.shape[1]))
}

fn read_f32(src: &SafetensorsSource, key: &str) -> Result<Vec<f32>> {
    let m = src
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
    let raw = bytes_to_f32(m.dtype, &src.read_tensor_vec(key)?)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Dequantizes one vision linear (`MXFP8` with `weight_scale_inv` E8M0 group-32 scales, `NVFP4`
/// ModelOpt with `weight_scale` + `weight_scale_2`, or a plain BF16/FP16/FP32 weight).
fn read_linear(src: &SafetensorsSource, prefix: &str) -> Result<Mat> {
    let wkey = format!("{prefix}.weight");
    let (rows, stored_cols) = shape2(src, &wkey)?;
    let inv_key = format!("{prefix}.weight_scale_inv");
    let s2_key = format!("{prefix}.weight_scale_2");
    let wmeta = src
        .meta(&wkey)
        .ok_or_else(|| anyhow::anyhow!("missing '{wkey}'"))?;
    if src.meta(&s2_key).is_some() {
        // NVFP4: packed E2M1 pairs (low nibble first), FP8 E4M3 scale per 16, FP32 global.
        let cols = stored_cols * 2;
        let codes = src.read_tensor_vec(&wkey)?;
        let scales = src.read_tensor_vec(&format!("{prefix}.weight_scale"))?;
        let g = read_f32(src, &s2_key)?;
        let global = *g
            .first()
            .ok_or_else(|| anyhow::anyhow!("empty '{s2_key}'"))?;
        if !cols.is_multiple_of(16) || scales.len() != rows * cols / 16 {
            bail!("'{prefix}' NVFP4 scale shape does not match [{rows}, {cols}]");
        }
        let mut v = vec![0f32; rows * cols];
        for r in 0..rows {
            for gi in 0..cols / 16 {
                let sc = fp8_e4m3_to_f32(scales[r * cols / 16 + gi]) * global;
                for j in 0..8 {
                    let b = codes[r * stored_cols + gi * 8 + j];
                    v[r * cols + gi * 16 + 2 * j] = NVFP4_E2M1_LUT[(b & 0x0F) as usize] * sc;
                    v[r * cols + gi * 16 + 2 * j + 1] = NVFP4_E2M1_LUT[(b >> 4) as usize] * sc;
                }
            }
        }
        return Ok(Mat { rows, cols, v });
    }
    if src.meta(&inv_key).is_some() {
        // MXFP8: E4M3 values, one E8M0 power-of-two scale per 32 inputs.
        let cols = stored_cols;
        let codes = src.read_tensor_vec(&wkey)?;
        let scales = src.read_tensor_vec(&inv_key)?;
        if !cols.is_multiple_of(32) || scales.len() != rows * cols / 32 {
            bail!("'{prefix}' MXFP8 scale shape does not match [{rows}, {cols}]");
        }
        let mut v = vec![0f32; rows * cols];
        for r in 0..rows {
            for gi in 0..cols / 32 {
                let e = scales[r * cols / 32 + gi] as i32 - 127;
                let sc = 2f32.powi(e);
                for j in 0..32 {
                    let i = r * cols + gi * 32 + j;
                    v[i] = fp8_e4m3_to_f32(codes[i]) * sc;
                }
            }
        }
        return Ok(Mat { rows, cols, v });
    }
    let _ = wmeta;
    Ok(Mat {
        rows,
        cols: stored_cols,
        v: read_f32(src, &wkey)?,
    })
}

fn to_fp16(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f32_to_f16(x).to_le_bytes());
    }
    out
}

fn check_finite_fp16(name: &str, v: &[f32]) -> Result<()> {
    if let Some(x) = v.iter().find(|x| !x.is_finite() || x.abs() > 65504.0) {
        bail!("Muse-Glimmer vision tensor '{name}' holds {x}, outside FP16");
    }
    Ok(())
}

fn add_rep(ws: &mut [OnecwWriter], name: &str, v: &[f32], shape: Vec<i64>) -> Result<()> {
    check_finite_fp16(name, v)?;
    let bytes = to_fp16(v);
    for w in ws.iter_mut() {
        let payload = (!w.omits_replicated_bytes()).then_some(bytes.as_slice());
        w.add_tensor(
            name,
            payload,
            "fp16",
            "row_major",
            shape.clone(),
            bytes.len() as u64,
            true,
            1.0,
            false,
        )?;
    }
    Ok(())
}

fn add_shard(w: &mut OnecwWriter, name: &str, v: &[f32], shape: Vec<i64>) -> Result<()> {
    check_finite_fp16(name, v)?;
    let bytes = to_fp16(v);
    w.add_tensor(
        name,
        Some(&bytes),
        "fp16",
        "row_major",
        shape,
        bytes.len() as u64,
        false,
        1.0,
        false,
    )
}

/// Packs the vision sidecar of a Muse-Glimmer checkpoint into `out_dir/rank{r}.1cw`.
pub fn pack_muse_glimmer_vision(model_dir: &Path, out_dir: &Path, tp: usize) -> Result<()> {
    let t0 = Instant::now();
    if !matches!(tp, 1 | 2 | 4 | 8) {
        bail!("Muse-Glimmer vision packer supports tp in {{1, 2, 4, 8}} (got {tp})");
    }
    let root: Value = serde_json::from_str(&fs::read_to_string(model_dir.join("config.json"))?)?;
    let m = meta_from_config(&root, tp)?;
    let src = SafetensorsSource::open(model_dir)?;
    let vt = "model.vision_tower";
    let h = m.hidden_size;
    let lh = h / tp;
    let li = m.intermediate_size / tp;

    let mut ws: Vec<OnecwWriter> = (0..tp)
        .map(|r| {
            OnecwWriter::create(
                out_dir.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                1,
                MUSE_GLIMMER_VISION_ARCH,
                false,
                false,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let meta_bytes = serde_json::to_vec(&m)?;
    for w in ws.iter_mut() {
        w.add_tensor(
            "mgv.meta_json",
            Some(&meta_bytes),
            "uint8",
            "row_major",
            vec![meta_bytes.len() as i64],
            meta_bytes.len() as u64,
            true,
            1.0,
            false,
        )?;
    }

    // Patch embedding: both temporal copies of a still picture are the same pixels, so the two
    // temporal halves of the weight are summed once here (input 3*P*P instead of 2*3*P*P).
    let pe = read_linear(&src, &format!("{vt}.patch_embedder.patch_embedding"))?;
    let per_t = 3 * m.patch_size * m.patch_size;
    if pe.cols % per_t != 0 {
        bail!(
            "patch_embedding has {} inputs, not a multiple of {per_t}",
            pe.cols
        );
    }
    let temporal = pe.cols / per_t;
    let mut folded = vec![0f32; pe.rows * per_t];
    for r in 0..pe.rows {
        for t in 0..temporal {
            for j in 0..per_t {
                folded[r * per_t + j] += pe.v[r * pe.cols + t * per_t + j];
            }
        }
    }
    add_rep(
        &mut ws,
        "mgv.patch_embed.weight",
        &folded,
        vec![pe.rows as i64, per_t as i64],
    )?;
    let pos = read_f32(
        &src,
        &format!("{vt}.patch_embedder.position_embedding_table.weight"),
    )?;
    add_rep(
        &mut ws,
        "mgv.pos_table",
        &pos,
        vec![(m.pos_side * m.pos_side) as i64, h as i64],
    )?;
    for n in ["ln_pre", "ln_post"] {
        for p in ["weight", "bias"] {
            let v = read_f32(&src, &format!("{vt}.{n}.{p}"))?;
            add_rep(&mut ws, &format!("mgv.{n}.{p}"), &v, vec![h as i64])?;
        }
    }
    for i in 0..m.num_layers {
        let lp = format!("{vt}.layers.{i}");
        for n in ["norm1", "norm2"] {
            for p in ["weight", "bias"] {
                let v = read_f32(&src, &format!("{lp}.{n}.{p}"))?;
                add_rep(
                    &mut ws,
                    &format!("mgv.layers.{i}.{n}.{p}"),
                    &v,
                    vec![h as i64],
                )?;
            }
        }
        let pb = read_f32(&src, &format!("{lp}.attn.proj.bias"))?;
        add_rep(
            &mut ws,
            &format!("mgv.layers.{i}.proj.bias"),
            &pb,
            vec![h as i64],
        )?;
        let fb = read_f32(&src, &format!("{lp}.mlp.fc2.bias"))?;
        add_rep(
            &mut ws,
            &format!("mgv.layers.{i}.fc2.bias"),
            &fb,
            vec![h as i64],
        )?;
    }
    let a1 = read_linear(&src, "model.vision_adapter.fc1")?;
    add_rep(
        &mut ws,
        "mgv.adapter.fc1.weight",
        &a1.v,
        vec![a1.rows as i64, a1.cols as i64],
    )?;
    let a2 = read_linear(&src, "model.vision_adapter.fc2")?;
    add_rep(
        &mut ws,
        "mgv.adapter.fc2.weight",
        &a2.v,
        vec![a2.rows as i64, a2.cols as i64],
    )?;
    let pj = read_linear(&src, "model.vision_projection")?;
    add_rep(
        &mut ws,
        "mgv.projection.weight",
        &pj.v,
        vec![pj.rows as i64, pj.cols as i64],
    )?;
    if a1.cols != m.out_hidden_size || pj.rows != m.text_hidden_size {
        bail!(
            "adapter in {} / projection out {} do not match out_hidden {} / text hidden {}",
            a1.cols,
            pj.rows,
            m.out_hidden_size,
            m.text_hidden_size
        );
    }
    for w in ws.iter_mut() {
        w.finish_replicated_phase()?;
    }

    for i in 0..m.num_layers {
        let lp = format!("{vt}.layers.{i}");
        let q = read_linear(&src, &format!("{lp}.attn.q_proj"))?;
        let k = read_linear(&src, &format!("{lp}.attn.k_proj"))?;
        let v = read_linear(&src, &format!("{lp}.attn.v_proj"))?;
        let qb = read_f32(&src, &format!("{lp}.attn.q_proj.bias"))?;
        let kb = read_f32(&src, &format!("{lp}.attn.k_proj.bias"))?;
        let vb = read_f32(&src, &format!("{lp}.attn.v_proj.bias"))?;
        let o = read_linear(&src, &format!("{lp}.attn.proj"))?;
        let f1 = read_linear(&src, &format!("{lp}.mlp.fc1"))?;
        let f1b = read_f32(&src, &format!("{lp}.mlp.fc1.bias"))?;
        let f2 = read_linear(&src, &format!("{lp}.mlp.fc2"))?;
        if q.rows != h
            || q.cols != h
            || o.cols != h
            || f1.rows != m.intermediate_size
            || f2.cols != m.intermediate_size
        {
            bail!("vision layer {i} has unexpected shapes");
        }
        for (r, w) in ws.iter_mut().enumerate() {
            let mut qkv = q.rows(r * lh, lh);
            qkv.extend(k.rows(r * lh, lh));
            qkv.extend(v.rows(r * lh, lh));
            add_shard(
                w,
                &format!("mgv.layers.{i}.qkv.weight"),
                &qkv,
                vec![(3 * lh) as i64, h as i64],
            )?;
            let mut qkvb = qb[r * lh..(r + 1) * lh].to_vec();
            qkvb.extend_from_slice(&kb[r * lh..(r + 1) * lh]);
            qkvb.extend_from_slice(&vb[r * lh..(r + 1) * lh]);
            add_shard(
                w,
                &format!("mgv.layers.{i}.qkv.bias"),
                &qkvb,
                vec![(3 * lh) as i64],
            )?;
            add_shard(
                w,
                &format!("mgv.layers.{i}.proj.weight"),
                &o.cols(r * lh, lh),
                vec![h as i64, lh as i64],
            )?;
            add_shard(
                w,
                &format!("mgv.layers.{i}.fc1.weight"),
                &f1.rows(r * li, li),
                vec![li as i64, h as i64],
            )?;
            add_shard(
                w,
                &format!("mgv.layers.{i}.fc1.bias"),
                &f1b[r * li..(r + 1) * li],
                vec![li as i64],
            )?;
            add_shard(
                w,
                &format!("mgv.layers.{i}.fc2.weight"),
                &f2.cols(r * li, li),
                vec![h as i64, li as i64],
            )?;
        }
    }
    let mut bytes = 0u64;
    for w in ws {
        bytes += w.finish()?.file_bytes;
    }
    info!(
        out = %out_dir.display(),
        tp,
        layers = m.num_layers,
        disk_gb = bytes as f64 / 1e9,
        elapsed_s = t0.elapsed().as_secs_f64(),
        "packed Muse-Glimmer vision sidecar"
    );
    Ok(())
}
