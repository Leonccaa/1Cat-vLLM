// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.2.1 — llama.cpp `mmproj-*.gguf` vision projector viewed as HuggingFace `visual.*`.
//
// llama.cpp ships the Qwen3.5 / Qwen3.8 / Qwen4 vision tower beside the text GGUF as a separate
// `mmproj` file (`general.architecture = clip`, `clip.projector_type = qwen3vl_merger`). The
// backbone GGUF holds no `visual.*` tensors, so a GGUF pack had no image input. `MmprojSource`
// exposes the projector under the checkpoint's own tensor names, which lets the existing
// `pack_vision` path emit it unchanged (FP16, replicated, Phase 1) into the GGUF `.1cw` pack:
//
//   v.blk.N.{attn_qkv,attn_out}       -> visual.blocks.N.attn.{qkv,proj}
//   v.blk.N.{ffn_up,ffn_down}         -> visual.blocks.N.mlp.{linear_fc1,linear_fc2}
//   v.blk.N.{ln1,ln2}                 -> visual.blocks.N.{norm1,norm2}
//   v.patch_embd.weight{,.1} (t=0,1)  -> visual.patch_embed.proj.weight [H, C, 2, P, P]
//   v.patch_embd.bias                 -> visual.patch_embed.proj.bias
//   v.position_embd.weight            -> visual.pos_embed.weight
//   v.post_ln                         -> visual.merger.norm
//   mm.0 / mm.2                       -> visual.merger.linear_fc1 / linear_fc2
//
// This is the inverse of llama.cpp's `Qwen3VLVisionModel.modify_tensors` (which splits the
// Conv3D patch embedding along its temporal axis) plus its standard vision tensor map. No other
// tensor is renamed, permuted or transposed. F16 / BF16 / F32 tensors are passed through; GGML
// block-quantized tensors (`--outtype q8_0` projectors) are dequantized to F16 on read.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::gguf::{GgufMetadata, GgufSource, GgufValue};
use crate::gguf_dequant::dequant_to_f16;
use crate::source::{SourceDtype, SourceFormat, SourceTensorMeta, WeightSource};

mod config;
#[cfg(test)]
mod tests;

pub use config::add_mmproj_vision_config;

/// `clip.projector_type` values whose tower `onecat-vision` runs (`VisionArch::QwenVl`).
pub const SUPPORTED_MMPROJ_PROJECTORS: &[&str] = &["qwen3vl_merger"];

/// Text GGUF architectures whose model families load the Qwen-VL `VisionBridge`.
pub const MMPROJ_TEXT_ARCHS: &[&str] = &[
    "qwen35",
    "qwen3_5",
    "qwen35moe",
    "qwen3_5_moe",
    "qwen4",
    "qwen4moe",
    "qwen4exp",
];

/// LayerNorm epsilon the SM70 Qwen-VL tower is built with (`VisionTowerConfig::layer_norm_eps`).
const TOWER_LAYER_NORM_EPS: f64 = 1e-6;
/// Pixel mean / std the Qwen-VL adapter normalizes with (`VisionAdapterConfig::for_arch`).
const TOWER_PIXEL_MEAN_STD: f64 = 0.5;
/// Head widths `onecat-vision` tries, in order, when it infers the tower's head count.
const TOWER_HEAD_DIMS: [usize; 4] = [72, 80, 64, 128];

/// Vision hyper-parameters read from the `clip.vision.*` keys of an mmproj GGUF.
#[derive(Debug, Clone, PartialEq)]
pub struct MmprojVisionSpec {
    pub projector_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub image_size: usize,
    pub num_position_embeddings: usize,
    pub projection_dim: usize,
    pub layer_norm_eps: f64,
}

impl MmprojVisionSpec {
    /// Parses and validates the projector metadata against what the SM70 Qwen-VL tower runs.
    pub fn from_metadata(md: &GgufMetadata) -> Result<Self> {
        let arch = md.arch().unwrap_or("");
        ensure!(
            arch == "clip",
            "mmproj general.architecture is '{arch}', expected 'clip' (a llama.cpp mmproj file)"
        );
        ensure!(
            md.get("clip.has_vision_encoder")
                .and_then(GgufValue::as_bool)
                .unwrap_or(false),
            "mmproj has no vision encoder (clip.has_vision_encoder is not true)"
        );
        let projector_type = md
            .get("clip.vision.projector_type")
            .or_else(|| md.get("clip.projector_type"))
            .and_then(GgufValue::as_str)
            .unwrap_or("")
            .to_string();
        ensure!(
            SUPPORTED_MMPROJ_PROJECTORS.contains(&projector_type.as_str()),
            "mmproj projector type '{projector_type}' is not supported (supported: {})",
            SUPPORTED_MMPROJ_PROJECTORS.join(", ")
        );
        let num_u = |key: &str| -> Result<usize> {
            md.get(key)
                .and_then(GgufValue::as_usize)
                .filter(|&v| v > 0)
                .ok_or_else(|| anyhow::anyhow!("mmproj metadata '{key}' is missing or zero"))
        };
        let spec = Self {
            hidden_size: num_u("clip.vision.embedding_length")?,
            intermediate_size: num_u("clip.vision.feed_forward_length")?,
            num_layers: num_u("clip.vision.block_count")?,
            num_heads: num_u("clip.vision.attention.head_count")?,
            patch_size: num_u("clip.vision.patch_size")?,
            spatial_merge_size: num_u("clip.vision.spatial_merge_size")?,
            image_size: num_u("clip.vision.image_size")?,
            num_position_embeddings: 0,
            projection_dim: num_u("clip.vision.projection_dim")?,
            layer_norm_eps: md
                .get("clip.vision.attention.layer_norm_epsilon")
                .and_then(GgufValue::as_f64)
                .unwrap_or(TOWER_LAYER_NORM_EPS),
            projector_type,
        };
        spec.validate_tower_contract(md)
    }

    fn validate_tower_contract(mut self, md: &GgufMetadata) -> Result<Self> {
        let flag = |key: &str| md.get(key).and_then(GgufValue::as_bool);
        if let Some(arr) = md
            .get("clip.vision.is_deepstack_layers")
            .and_then(GgufValue::as_array)
        {
            ensure!(
                !arr.iter().any(|v| v.as_bool().unwrap_or(false)),
                "mmproj uses DeepStack mergers (Qwen3-VL), which the SM70 Qwen-VL tower does not run"
            );
        }
        ensure!(
            flag("clip.use_gelu") != Some(false) && flag("clip.use_silu") != Some(true),
            "mmproj activation is not GELU; the SM70 Qwen-VL tower runs GELU MLPs"
        );
        ensure!(
            (self.layer_norm_eps - TOWER_LAYER_NORM_EPS).abs() <= 1e-9,
            "mmproj LayerNorm epsilon {} != {TOWER_LAYER_NORM_EPS} used by the SM70 Qwen-VL tower",
            self.layer_norm_eps
        );
        for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
            if let Some(arr) = md.get(key).and_then(GgufValue::as_array) {
                ensure!(
                    arr.iter().all(|v| v
                        .as_f64()
                        .is_some_and(|x| (x - TOWER_PIXEL_MEAN_STD).abs() <= 1e-3)),
                    "mmproj {key} differs from the 0.5 normalization of the Qwen-VL adapter"
                );
            }
        }
        let head_dim = self.hidden_size / self.num_heads;
        let inferred = TOWER_HEAD_DIMS
            .into_iter()
            .find(|hd| self.hidden_size.is_multiple_of(*hd));
        ensure!(
            self.hidden_size.is_multiple_of(self.num_heads) && inferred == Some(head_dim),
            "mmproj hidden={} heads={} (head_dim {head_dim}) does not match the head layout the \
             SM70 tower infers from the hidden size ({inferred:?})",
            self.hidden_size,
            self.num_heads
        );
        ensure!(
            self.image_size.is_multiple_of(self.patch_size),
            "mmproj image_size {} is not a multiple of patch_size {}",
            self.image_size,
            self.patch_size
        );
        let side = self.image_size / self.patch_size;
        self.num_position_embeddings = side * side;
        Ok(self)
    }

    /// Merged patch width feeding the projector (`hidden * merge^2`).
    pub fn merged_dim(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    /// Checks that the projector feeds the text backbone it is packed with.
    pub fn ensure_text_compatible(&self, gguf_arch: &str, text_hidden: usize) -> Result<()> {
        ensure!(
            MMPROJ_TEXT_ARCHS.contains(&gguf_arch),
            "--mmproj is supported for Qwen3.5/Qwen3.8/Qwen4 GGUF backbones ({}), got '{gguf_arch}'",
            MMPROJ_TEXT_ARCHS.join(", ")
        );
        ensure!(
            self.projection_dim == text_hidden,
            "mmproj projection_dim {} != text hidden_size {text_hidden}: this projector belongs to \
             a different model",
            self.projection_dim
        );
        Ok(())
    }
}

/// How one exposed `visual.*` tensor is produced from the mmproj file.
#[derive(Debug, Clone)]
enum Origin {
    /// Bytes read as stored (F16 / BF16 / F32).
    Plain(String),
    /// GGML block-quantized tensor dequantized to F16.
    Dequant(String),
    /// `[H, C, P, P]` halves for t=0 and t=1 restacked into `[H, C, 2, P, P]`.
    PatchEmbed { t0: String, t1: String },
}

#[derive(Debug, Clone)]
struct Entry {
    meta: SourceTensorMeta,
    origin: Origin,
}

/// Read-only `WeightSource` exposing a llama.cpp Qwen-VL mmproj as HuggingFace `visual.*` tensors.
pub struct MmprojSource {
    gguf: GgufSource,
    spec: MmprojVisionSpec,
    entries: HashMap<String, Entry>,
    order: Vec<String>,
}

impl MmprojSource {
    /// Opens `path`, validates its metadata and the complete tensor set (names, shapes, dtypes).
    pub fn open(path: &Path) -> Result<Self> {
        let gguf = GgufSource::open(path)
            .with_context(|| format!("failed to open mmproj '{}'", path.display()))?;
        let spec = MmprojVisionSpec::from_metadata(gguf.metadata())
            .with_context(|| format!("invalid mmproj '{}'", path.display()))?;
        let entries = map_tensors(&gguf, &spec)
            .with_context(|| format!("unexpected tensors in mmproj '{}'", path.display()))?;
        let mut order: Vec<String> = entries.keys().cloned().collect();
        order.sort_unstable();
        Ok(Self {
            gguf,
            spec,
            entries,
            order,
        })
    }

    /// Opens `path` and checks it against the text backbone it will be packed with.
    pub fn open_for_text(path: &Path, gguf_arch: &str, text_hidden: usize) -> Result<Self> {
        let src = Self::open(path)?;
        src.spec
            .ensure_text_compatible(gguf_arch, text_hidden)
            .with_context(|| format!("mmproj '{}' cannot be packed here", path.display()))?;
        Ok(src)
    }

    pub fn spec(&self) -> &MmprojVisionSpec {
        &self.spec
    }

    pub fn path(&self) -> &Path {
        self.gguf.path()
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("tensor '{name}' not found in mmproj view"))
    }

    /// Reads one stored tensor in the exposed dtype (dequantized to F16 when block-quantized).
    fn read_stored(&self, gguf_name: &str) -> Result<Vec<u8>> {
        let meta = self
            .gguf
            .meta(gguf_name)
            .ok_or_else(|| anyhow::anyhow!("mmproj tensor '{gguf_name}' not found"))?;
        let raw = self.gguf.read_tensor_vec(gguf_name)?;
        if is_plain_float(meta.dtype) {
            return Ok(raw);
        }
        dequant_bytes(meta.dtype, &raw, meta.num_elements())
            .with_context(|| format!("failed to dequantize mmproj tensor '{gguf_name}'"))
    }
}

impl WeightSource for MmprojSource {
    fn format(&self) -> SourceFormat {
        SourceFormat::Gguf
    }

    fn tensor_names(&self) -> Vec<&str> {
        self.order.iter().map(String::as_str).collect()
    }

    fn meta(&self, name: &str) -> Option<&SourceTensorMeta> {
        self.entries.get(name).map(|e| &e.meta)
    }

    fn read_tensor_bytes(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let entry = self.entry(name)?;
        ensure!(
            dst.len() == entry.meta.byte_len,
            "mmproj tensor '{name}' buffer len {} != expected {}",
            dst.len(),
            entry.meta.byte_len
        );
        match &entry.origin {
            Origin::Plain(g) => self.gguf.read_tensor_bytes(g, dst),
            Origin::Dequant(g) => {
                dst.copy_from_slice(&self.read_stored(g)?);
                Ok(())
            }
            Origin::PatchEmbed { t0, t1 } => {
                let (a, b) = (self.read_stored(t0)?, self.read_stored(t1)?);
                let plane = patch_plane_bytes(&entry.meta)?;
                restack_temporal(&a, &b, plane, dst)
            }
        }
    }

    fn read_row_slice(&self, name: &str, row_start: usize, row_count: usize) -> Result<Vec<u8>> {
        match &self.entry(name)?.origin {
            Origin::Plain(g) => self.gguf.read_row_slice(g, row_start, row_count),
            _ => {
                bail!("mmproj tensor '{name}' is converted on read; slice reads are not supported")
            }
        }
    }

    fn read_col_slice(&self, name: &str, col_start: usize, col_count: usize) -> Result<Vec<u8>> {
        match &self.entry(name)?.origin {
            Origin::Plain(g) => self.gguf.read_col_slice(g, col_start, col_count),
            _ => {
                bail!("mmproj tensor '{name}' is converted on read; slice reads are not supported")
            }
        }
    }
}

#[inline]
fn is_plain_float(dtype: SourceDtype) -> bool {
    matches!(
        dtype,
        SourceDtype::F16 | SourceDtype::Bf16 | SourceDtype::F32
    )
}

fn dequant_bytes(dtype: SourceDtype, raw: &[u8], numel: usize) -> Result<Vec<u8>> {
    let mut f16 = vec![0u16; numel];
    dequant_to_f16(dtype, raw, &mut f16)?;
    Ok(f16.iter().flat_map(|v| v.to_le_bytes()).collect())
}

/// Bytes of one `[P, P]` patch plane of the restacked `[H, C, 2, P, P]` patch embedding.
fn patch_plane_bytes(meta: &SourceTensorMeta) -> Result<usize> {
    let elem = meta.dtype.tensor_bytes(&[1])?;
    match meta.shape.as_slice() {
        [_, _, 2, p, q] => Ok(p * q * elem),
        other => bail!("patch_embed view has shape {other:?}, expected [H, C, 2, P, P]"),
    }
}

/// Interleaves two `[H, C, P, P]` halves into `[H, C, 2, P, P]` (temporal index 0 then 1).
pub(crate) fn restack_temporal(a: &[u8], b: &[u8], plane: usize, dst: &mut [u8]) -> Result<()> {
    ensure!(
        plane > 0
            && a.len() == b.len()
            && a.len().is_multiple_of(plane)
            && dst.len() == a.len() + b.len(),
        "patch_embed halves of {} / {} bytes cannot fill {} bytes in {plane}-byte planes",
        a.len(),
        b.len(),
        dst.len()
    );
    for ((out, pa), pb) in dst
        .chunks_exact_mut(2 * plane)
        .zip(a.chunks_exact(plane))
        .zip(b.chunks_exact(plane))
    {
        let (lo, hi) = out.split_at_mut(plane);
        lo.copy_from_slice(pa);
        hi.copy_from_slice(pb);
    }
    Ok(())
}

/// Maps a stored mmproj tensor name to its HuggingFace `visual.*` name.
fn hf_vision_name(gguf_name: &str) -> Option<String> {
    let (base, suffix) = gguf_name.rsplit_once('.')?;
    if !matches!(suffix, "weight" | "bias") {
        return None;
    }
    if let Some(rest) = base.strip_prefix("v.blk.") {
        let (idx, part) = rest.split_once('.')?;
        let idx: usize = idx.parse().ok()?;
        let hf = match part {
            "attn_qkv" => "attn.qkv",
            "attn_out" => "attn.proj",
            "ffn_up" => "mlp.linear_fc1",
            "ffn_down" => "mlp.linear_fc2",
            "ln1" => "norm1",
            "ln2" => "norm2",
            _ => return None,
        };
        return Some(format!("visual.blocks.{idx}.{hf}.{suffix}"));
    }
    let hf = match (base, suffix) {
        ("v.patch_embd", _) => "patch_embed.proj",
        ("v.position_embd", "weight") => "pos_embed",
        ("v.post_ln", _) => "merger.norm",
        ("mm.0", _) => "merger.linear_fc1",
        ("mm.2", _) => "merger.linear_fc2",
        _ => return None,
    };
    Some(format!("visual.{hf}.{suffix}"))
}

/// Every `visual.*` tensor the SM70 Qwen-VL tower binds, with its row-major shape.
fn expected_shapes(spec: &MmprojVisionSpec) -> Vec<(String, Vec<usize>)> {
    let (h, f, p) = (spec.hidden_size, spec.intermediate_size, spec.patch_size);
    let (m, d) = (spec.merged_dim(), spec.projection_dim);
    let mut out = vec![
        ("visual.patch_embed.proj.weight".into(), vec![h, 3, 2, p, p]),
        ("visual.patch_embed.proj.bias".into(), vec![h]),
        (
            "visual.pos_embed.weight".into(),
            vec![spec.num_position_embeddings, h],
        ),
        ("visual.merger.norm.weight".into(), vec![h]),
        ("visual.merger.norm.bias".into(), vec![h]),
        ("visual.merger.linear_fc1.weight".into(), vec![m, m]),
        ("visual.merger.linear_fc1.bias".into(), vec![m]),
        ("visual.merger.linear_fc2.weight".into(), vec![d, m]),
        ("visual.merger.linear_fc2.bias".into(), vec![d]),
    ];
    for i in 0..spec.num_layers {
        let b = format!("visual.blocks.{i}");
        for (rel, shape) in [
            ("attn.qkv.weight", vec![3 * h, h]),
            ("attn.qkv.bias", vec![3 * h]),
            ("attn.proj.weight", vec![h, h]),
            ("attn.proj.bias", vec![h]),
            ("mlp.linear_fc1.weight", vec![f, h]),
            ("mlp.linear_fc1.bias", vec![f]),
            ("mlp.linear_fc2.weight", vec![h, f]),
            ("mlp.linear_fc2.bias", vec![h]),
            ("norm1.weight", vec![h]),
            ("norm1.bias", vec![h]),
            ("norm2.weight", vec![h]),
            ("norm2.bias", vec![h]),
        ] {
            out.push((format!("{b}.{rel}"), shape));
        }
    }
    out
}

/// Builds the `visual.*` view of every mmproj tensor and checks it is exactly the tower's set.
fn map_tensors(gguf: &GgufSource, spec: &MmprojVisionSpec) -> Result<HashMap<String, Entry>> {
    const PATCH_T1: &str = "v.patch_embd.weight.1";
    let mut by_hf: HashMap<String, String> = HashMap::new();
    let mut unknown: Vec<&str> = Vec::new();
    for name in gguf.tensor_names() {
        if name == PATCH_T1 {
            continue;
        }
        match hf_vision_name(name) {
            Some(hf) => {
                by_hf.insert(hf, name.to_string());
            }
            None => unknown.push(name),
        }
    }
    if !unknown.is_empty() {
        unknown.sort_unstable();
        bail!(
            "{} tensor(s) have no Qwen-VL tower counterpart (first: {})",
            unknown.len(),
            unknown
                .iter()
                .take(4)
                .copied()
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let expected = expected_shapes(spec);
    ensure!(
        by_hf.len() == expected.len() && gguf.meta(PATCH_T1).is_some(),
        "mmproj holds {} mapped tensors (+ '{PATCH_T1}': {}), the {}-layer tower needs {}",
        by_hf.len(),
        gguf.meta(PATCH_T1).is_some(),
        spec.num_layers,
        expected.len()
    );
    let mut entries = HashMap::with_capacity(expected.len());
    for (hf, shape) in expected {
        let g = by_hf
            .remove(&hf)
            .ok_or_else(|| anyhow::anyhow!("mmproj lacks the tensor mapped to '{hf}'"))?;
        let entry = if hf == "visual.patch_embed.proj.weight" {
            patch_embed_entry(gguf, &hf, g, PATCH_T1, &shape)?
        } else {
            stored_entry(gguf, &hf, g, &shape)?
        };
        entries.insert(hf, entry);
    }
    Ok(entries)
}

fn stored_meta<'a>(gguf: &'a GgufSource, name: &str) -> Result<&'a SourceTensorMeta> {
    let meta = gguf
        .meta(name)
        .ok_or_else(|| anyhow::anyhow!("mmproj tensor '{name}' not found"))?;
    ensure!(
        is_plain_float(meta.dtype) || meta.dtype.block_elements() > 1,
        "mmproj tensor '{name}' has dtype {:?}; expected F16/BF16/F32 or a GGML block format",
        meta.dtype
    );
    Ok(meta)
}

/// Dtype the view exposes for a stored dtype (block formats are dequantized to F16).
fn exposed_dtype(stored: SourceDtype) -> SourceDtype {
    if is_plain_float(stored) {
        stored
    } else {
        SourceDtype::F16
    }
}

fn stored_entry(gguf: &GgufSource, hf: &str, g: String, shape: &[usize]) -> Result<Entry> {
    let meta = stored_meta(gguf, &g)?;
    ensure!(
        meta.shape == shape,
        "mmproj '{g}' ({hf}) has shape {:?}, expected {shape:?}",
        meta.shape
    );
    let dtype = exposed_dtype(meta.dtype);
    let origin = if is_plain_float(meta.dtype) {
        Origin::Plain(g)
    } else {
        Origin::Dequant(g)
    };
    Ok(Entry {
        meta: SourceTensorMeta {
            name: hf.to_string(),
            dtype,
            shape: shape.to_vec(),
            byte_len: dtype.tensor_bytes(shape)?,
        },
        origin,
    })
}

fn patch_embed_entry(
    gguf: &GgufSource,
    hf: &str,
    t0: String,
    t1: &str,
    shape: &[usize],
) -> Result<Entry> {
    let (m0, m1) = (stored_meta(gguf, &t0)?, stored_meta(gguf, t1)?);
    let half: Vec<usize> = match shape {
        [h, c, 2, p, q] => vec![*h, *c, *p, *q],
        other => bail!("patch_embed view shape {other:?} is not [H, C, 2, P, P]"),
    };
    for m in [m0, m1] {
        ensure!(
            m.shape == half,
            "mmproj '{}' has shape {:?}, expected one temporal half {half:?}",
            m.name,
            m.shape
        );
    }
    let dtype = exposed_dtype(m0.dtype);
    ensure!(
        dtype == exposed_dtype(m1.dtype),
        "mmproj patch_embd halves differ in dtype ({:?} vs {:?})",
        m0.dtype,
        m1.dtype
    );
    Ok(Entry {
        meta: SourceTensorMeta {
            name: hf.to_string(),
            dtype,
            shape: shape.to_vec(),
            byte_len: dtype.tensor_bytes(shape)?,
        },
        origin: Origin::PatchEmbed {
            t0,
            t1: t1.to_string(),
        },
    })
}

/// Read-only check of `--mmproj` against the model it will be packed with (no packing).
pub fn validate_mmproj_for_model(
    model: &Path,
    pack_dir: Option<&Path>,
    mmproj: &Path,
) -> Result<MmprojVisionSpec> {
    ensure!(
        mmproj.is_file(),
        "--mmproj '{}' is not a file. Point it at the llama.cpp mmproj-*.gguf shipped with the \
         model, or omit --mmproj",
        mmproj.display()
    );
    let fmt = SourceFormat::detect(model)?;
    if pack_dir.is_some() || fmt == SourceFormat::Onecw {
        bail!(
            "--mmproj cannot be added to a pre-packed .1cw; pass the GGUF as --model so the \
             projector is packed with it, or omit --mmproj"
        );
    }
    ensure!(
        fmt == SourceFormat::Gguf,
        "--mmproj only applies to GGUF models (got {}); Safetensors checkpoints carry their own \
         visual.* tensors",
        fmt.as_str()
    );
    let text = GgufSource::open(model)?;
    let md = text.metadata();
    let arch = md.arch().unwrap_or("");
    let hidden = md
        .hidden_size()
        .ok_or_else(|| anyhow::anyhow!("GGUF '{}' has no embedding_length", model.display()))?;
    let src = MmprojSource::open_for_text(mmproj, arch, hidden)?;
    config::image_token_ids(md)?;
    Ok(src.spec)
}
