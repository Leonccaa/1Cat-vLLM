// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Finds the QSA indexer of an unpacked Qwen4 checkpoint from tensor headers.
//!
//! `config.json` cannot tell: GGUF and many HF checkpoints name every attention
//! layer `full_attention`. The names here are the ones the packers copy, so the
//! answer matches the manifest of the pack made from the same source.

use std::path::Path;

use anyhow::Result;
use onecat_plan::{LayerKind, ModelConfig, ModelFamily, QsaIndexer};

use crate::gguf::GgufSource;
use crate::pack_qwen4::detect_prefix;
use crate::source::{SourceFormat, WeightSource};
use crate::st_reader::RawSafetensorsStore;

/// Reads the headers of `model`, whose `format` the caller already knows: a
/// directory may hold a pack next to the safetensors files. Packs answer through their own manifest and other model
/// families have no such indexer, so both stay [`QsaIndexer::Unknown`].
pub fn probe_source_qsa_indexer(
    model: &Path,
    format: SourceFormat,
    model_cfg: &ModelConfig,
) -> Result<QsaIndexer> {
    if model_cfg.family != ModelFamily::Qwen4Moe {
        return Ok(QsaIndexer::Unknown);
    }
    let rows = |shape: &[usize]| shape.first().copied().unwrap_or(0);
    let last = |of_layer: &dyn Fn(usize) -> Option<(usize, usize)>| {
        // Neither packer nor loader looks for an indexer in a linear layer.
        let kinds = model_cfg.layer_types.iter().enumerate().rev();
        QsaIndexer::from_last_layer(
            kinds
                .filter(|&(_, &kind)| kind != LayerKind::LinearAttention)
                .find_map(|(i, _)| of_layer(i)),
        )
    };
    match format {
        SourceFormat::Onecw => Ok(QsaIndexer::Unknown),
        SourceFormat::Safetensors => {
            let store = RawSafetensorsStore::open(model)?;
            let prefix = detect_prefix(&store);
            let shape = |i: usize, part: &str| {
                store
                    .meta(&format!("{prefix}.layers.{i}.self_attn.indexer.{part}"))
                    .map(|m| rows(&m.shape))
            };
            Ok(last(&|i| {
                let proj = shape(i, "index_qk_proj.weight")?;
                Some((proj, shape(i, "q_layernorm.weight").unwrap_or(0)))
            }))
        }
        SourceFormat::Gguf => {
            let src = GgufSource::open(model)?;
            let shape = |i: usize, part: &str| {
                src.meta(&format!("blk.{i}.indexer.{part}"))
                    .map(|m| rows(&m.shape))
            };
            Ok(last(&|i| {
                let proj = shape(i, "q_proj.weight")? + shape(i, "k_proj.weight")?;
                Some((proj, shape(i, "q_norm.weight").unwrap_or(0)))
            }))
        }
    }
}

#[cfg(test)]
#[path = "qsa_probe_tests.rs"]
mod tests;
