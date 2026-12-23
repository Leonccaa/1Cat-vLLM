// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.2.1 — `config.json` keys for a GGUF pack that embeds an mmproj vision tower.
//
// `onecat-vision` reads the Qwen-VL adapter from `vision_config`, the image span token ids and
// the text model's M-RoPE sections. A GGUF-synthesized config has none of them, so they are
// written here in the HuggingFace layout: `vision_config` from `clip.vision.*`, the token ids
// from the text GGUF vocabulary, and `rope_parameters.mrope_section` from
// `{arch}.rope.dimension_sections` (values equal to the top-level `rope_theta` /
// `partial_rotary_factor`, so the text path keeps its exact RoPE).

use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value, json};

use super::MmprojVisionSpec;
use crate::gguf::{GgufMetadata, GgufValue};

/// Token ids of the image span markers in the text GGUF vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImageTokenIds {
    pub(crate) vision_start: usize,
    pub(crate) vision_end: usize,
    pub(crate) image: usize,
    pub(crate) video: Option<usize>,
}

/// Looks up `<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>` (and `<|video_pad|>`).
pub(crate) fn image_token_ids(md: &GgufMetadata) -> Result<ImageTokenIds> {
    let toks = md
        .tokenizer_tokens()
        .context("text GGUF has no tokenizer.ggml.tokens; image span tokens cannot be resolved")?;
    let find = |t: &str| toks.iter().position(|x| *x == t);
    let need = |t: &str| {
        find(t).ok_or_else(|| {
            anyhow::anyhow!("text GGUF vocabulary lacks '{t}', so it cannot take image input")
        })
    };
    Ok(ImageTokenIds {
        vision_start: need("<|vision_start|>")?,
        vision_end: need("<|vision_end|>")?,
        image: need("<|image_pad|>")?,
        video: find("<|video_pad|>"),
    })
}

/// `[t, h, w]` M-RoPE sections from `{arch}.rope.dimension_sections` when they cover the
/// rotary half-width (`{arch}.rope.dimension_count / 2`).
fn mrope_section(md: &GgufMetadata, gguf_arch: &str) -> Option<[i64; 3]> {
    let arr = md
        .get(&format!("{gguf_arch}.rope.dimension_sections"))
        .and_then(GgufValue::as_array)?;
    let sec: Vec<i64> = arr
        .iter()
        .take(3)
        .map(GgufValue::as_i64)
        .collect::<Option<_>>()?;
    let rotary = md
        .get(&format!("{gguf_arch}.rope.dimension_count"))
        .and_then(GgufValue::as_i64)?;
    match sec.as_slice() {
        [t, h, w] if *t >= 0 && *h >= 0 && *w >= 0 && 2 * (t + h + w) == rotary => {
            Some([*t, *h, *w])
        }
        _ => None,
    }
}

/// Adds `vision_config`, the image token ids and explicit M-RoPE parameters to the
/// GGUF-synthesized `config.json` object `cfg` (built from `text_md`).
pub fn add_mmproj_vision_config(
    cfg: &mut Value,
    spec: &MmprojVisionSpec,
    text_md: &GgufMetadata,
) -> Result<()> {
    let ids = image_token_ids(text_md)?;
    let obj = cfg
        .as_object_mut()
        .context("synthesized config.json is not a JSON object")?;
    let model_type = obj
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or("qwen3_5_text");
    let vision_type = model_type
        .strip_suffix("_text")
        .unwrap_or(model_type)
        .to_string();
    ensure!(
        vision_type.contains("qwen"),
        "mmproj vision is only wired for Qwen-VL text models (model_type '{model_type}')"
    );
    let gguf_arch = obj
        .get("gguf_architecture")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if let Some(section) = mrope_section(text_md, &gguf_arch) {
        let mut rp = Map::new();
        rp.insert("rope_type".into(), json!("default"));
        for key in ["rope_theta", "partial_rotary_factor"] {
            if let Some(v) = obj.get(key) {
                rp.insert(key.into(), v.clone());
            }
        }
        rp.insert("mrope_section".into(), json!(section));
        // Qwen3.5 / Qwen3.8 / Qwen4 use interleaved M-RoPE (llama.cpp `LLAMA_ROPE_TYPE_IMROPE`).
        rp.insert("mrope_interleaved".into(), json!(true));
        obj.insert("rope_parameters".into(), Value::Object(rp));
    }
    obj.insert(
        "vision_config".into(),
        json!({
            "model_type": vision_type,
            "depth": spec.num_layers,
            "hidden_size": spec.hidden_size,
            "intermediate_size": spec.intermediate_size,
            "num_heads": spec.num_heads,
            "in_channels": 3,
            "patch_size": spec.patch_size,
            "temporal_patch_size": 2,
            "spatial_merge_size": spec.spatial_merge_size,
            "out_hidden_size": spec.projection_dim,
            "num_position_embeddings": spec.num_position_embeddings,
            "deepstack_visual_indexes": [],
            "hidden_act": "gelu_pytorch_tanh",
            "gguf_projector_type": spec.projector_type,
        }),
    );
    obj.insert("vision_start_token_id".into(), json!(ids.vision_start));
    obj.insert("vision_end_token_id".into(), json!(ids.vision_end));
    obj.insert("image_token_id".into(), json!(ids.image));
    if let Some(v) = ids.video {
        obj.insert("video_token_id".into(), json!(v));
    }
    Ok(())
}
