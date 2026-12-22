// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Static position policy for Qwen3.8-Flash-Next and Qwen4-35B.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model_config::{ModelConfig, ModelFamily};

/// Native length of an unscaled Flash-Next checkpoint.
const FLASH_NEXT_NATIVE: usize = 262_144;
/// Longest context the Qwen4 runner supports.
const MAX_POSITIONS: usize = 1_048_576;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Qwen4RopeSource {
    /// Unscaled RoPE at the checkpoint's own length.
    CheckpointNative,
    /// YaRN parameters given by the checkpoint config.
    CheckpointYarn,
    /// Default YaRN added because `--max-context` exceeds the Flash-Next native length.
    FlashNextDefaultYarn,
}

impl Qwen4RopeSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CheckpointNative => "checkpoint_native",
            Self::CheckpointYarn => "checkpoint_yarn",
            Self::FlashNextDefaultYarn => "flash_next_default_yarn",
        }
    }
}

/// Position parameters fixed for one engine instance. They follow the requested context and the
/// checkpoint, never KV capacity, so clamping `plan.max_context` later cannot change them.
/// Theta, rotary dimension and MRoPE sections still come from [`ModelConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Qwen4Rope {
    /// Positions covered after scaling.
    pub max_position_embeddings: usize,
    pub original_max_position_embeddings: usize,
    pub yarn_factor: f64,
    pub source: Qwen4RopeSource,
}

/// Returns the first Qwen4 RoPE block that asks for scaling. A geometry-only
/// `rope_parameters` block must not hide an explicit legacy `rope_scaling` block.
pub(crate) fn explicit_scaling(root: &Value, text: &Value, family: ModelFamily) -> Option<Value> {
    if family != ModelFamily::Qwen4Moe {
        return None;
    }
    [text, root]
        .into_iter()
        .flat_map(|cfg| [cfg.get("rope_parameters"), cfg.get("rope_scaling")])
        .flatten()
        .find(|block| {
            // The legacy "mrope" type only names the section layout.
            !matches!(rope_type(block), None | Some("default" | "mrope"))
                || present(block, "factor").is_some_and(|f| f.as_f64() != Some(1.0))
        })
        .cloned()
}

fn rope_type(block: &Value) -> Option<&str> {
    present(block, "rope_type")
        .or_else(|| present(block, "type"))
        .and_then(Value::as_str)
}

fn present<'a>(block: &'a Value, key: &str) -> Option<&'a Value> {
    block.get(key).filter(|v| !v.is_null())
}

/// Reads the factor and rejects settings that the shared cos/sin initializer cannot express.
fn static_yarn_factor(block: &Value) -> Result<f64> {
    let kind = rope_type(block).unwrap_or("yarn");
    ensure!(
        matches!(kind, "yarn" | "default" | "mrope"),
        "unsupported Qwen4 rope_type={kind}; expected default or static yarn"
    );
    let factor = present(block, "factor")
        .and_then(Value::as_f64)
        .filter(|f| f.is_finite() && *f >= 1.0)
        .ok_or_else(|| anyhow::anyhow!("Qwen4 YaRN requires a numeric factor >= 1"))?;
    for (key, expected) in [
        ("beta_fast", 32.0),
        ("beta_slow", 1.0),
        ("attention_factor", 1.0 + 0.1 * factor.ln()),
    ] {
        ensure!(
            present(block, key)
                .is_none_or(|v| v.as_f64().is_some_and(|n| (n - expected).abs() < 1e-6)),
            "Qwen4 static YaRN does not support a non-default {key}"
        );
    }
    for key in ["mscale", "mscale_all_dim"] {
        ensure!(
            present(block, key).is_none(),
            "Qwen4 static YaRN does not support {key}"
        );
    }
    ensure!(
        present(block, "truncate").is_none_or(|v| v.as_bool() == Some(true)),
        "Qwen4 static YaRN requires truncate=true"
    );
    Ok(factor)
}

impl ModelConfig {
    // Flash-Next and 35B share the family and sometimes the model type, so match the shape.
    fn is_flash_next(&self) -> bool {
        self.family == ModelFamily::Qwen4Moe && self.hidden_size == 2560 && self.num_experts == 512
    }

    // Qwen3.5/3.6 MoE share the family and this shape, so the name must say Qwen4. The declared
    // length is a limit to enforce and never decides the identity.
    fn is_qwen4_35b(&self) -> bool {
        self.family == ModelFamily::Qwen4Moe
            && self.hidden_size == 2048
            && self.num_experts == 256
            && [&self.architecture, &self.model_type]
                .iter()
                .any(|name| name.to_ascii_lowercase().contains("qwen4"))
    }

    /// Resolves the instance position policy from `--max-context` (`0` = omitted). Returns
    /// `None` for every other model, which keeps using its parsed config unchanged.
    pub(crate) fn resolve_qwen4_rope(&self, requested: usize) -> Result<Option<Qwen4Rope>> {
        let flash_next = self.is_flash_next();
        if !flash_next && !self.is_qwen4_35b() {
            return Ok(None);
        }
        let declared = self.max_position_embeddings;
        let length = if requested == 0 { declared } else { requested };
        let configured_original = self.yarn_original_max_position_embeddings;

        let rope = if let Some(block) = &self.rope_scaling {
            let factor = static_yarn_factor(block)?;
            let scaled = |original: usize| (original, (original as f64 * factor) as usize);
            // Some scaled configs keep the native max_position_embeddings.
            let (original, covered) = match present(block, "original_max_position_embeddings") {
                Some(v) => scaled(v.as_u64().map_or(0, |n| n as usize)),
                None if configured_original > 0 => scaled(configured_original),
                // Never derive this from the table rows, which follow `--max-context`.
                None if flash_next => scaled(declared.min(FLASH_NEXT_NATIVE)),
                // Without an original length, 35B scaling never reaches past the declared one.
                None => ((declared as f64 / factor) as usize, declared),
            };
            ensure!(
                original > 0 && i32::try_from(original).is_ok(),
                "invalid Qwen4 original_max_position_embeddings"
            );
            Qwen4Rope {
                max_position_embeddings: covered,
                original_max_position_embeddings: original,
                yarn_factor: factor,
                source: Qwen4RopeSource::CheckpointYarn,
            }
        } else if flash_next
            && declared == FLASH_NEXT_NATIVE
            && matches!(configured_original, 0 | FLASH_NEXT_NATIVE)
            && length > FLASH_NEXT_NATIVE
        {
            let factor = if length <= 2 * FLASH_NEXT_NATIVE {
                2
            } else {
                4
            };
            Qwen4Rope {
                max_position_embeddings: FLASH_NEXT_NATIVE * factor,
                original_max_position_embeddings: FLASH_NEXT_NATIVE,
                yarn_factor: factor as f64,
                source: Qwen4RopeSource::FlashNextDefaultYarn,
            }
        } else {
            Qwen4Rope {
                max_position_embeddings: declared,
                original_max_position_embeddings: declared,
                yarn_factor: 1.0,
                source: Qwen4RopeSource::CheckpointNative,
            }
        };
        let coverage = rope.max_position_embeddings.min(MAX_POSITIONS);
        ensure!(
            length <= coverage,
            "context length {length} exceeds Qwen4 position coverage {coverage} \
             (source={}, original={}, factor={}). Set --max-context to <= {coverage}",
            rope.source.as_str(),
            rope.original_max_position_embeddings,
            rope.yarn_factor,
        );
        Ok(Some(rope))
    }
}

#[cfg(test)]
#[path = "qwen4_rope_tests.rs"]
mod tests;
