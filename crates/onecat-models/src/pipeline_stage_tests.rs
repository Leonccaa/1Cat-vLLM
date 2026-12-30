// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The family-to-runner dispatch of the pipeline engine: which stage runner type a model config
// selects. No GPU; only the selection, `build` is never called.

use anyhow::Result;
use onecat_plan::fixtures::deepseek_config;
use onecat_plan::{ModelConfig, ModelFamily};

use crate::{PipelineStage, PipelineStageVisitor, StageBuilder, visit_pipeline_stage};

/// Names the runner type the dispatch picked.
struct TypeName;

impl PipelineStageVisitor for TypeName {
    type Output = &'static str;

    fn visit<R: PipelineStage + 'static>(self, _build: StageBuilder<R>) -> &'static str {
        std::any::type_name::<R>()
    }
}

#[test]
fn deepseek_selects_the_deepseek_runner() -> Result<()> {
    let name = visit_pipeline_stage(&deepseek_config()?, TypeName)?;
    assert!(name.ends_with("DeepseekV41Rank"), "{name}");
    Ok(())
}

#[test]
fn a_family_without_stage_runner_is_refused_by_name() -> Result<()> {
    let cfg = ModelConfig {
        family: ModelFamily::Qwen35Dense,
        ..deepseek_config()?
    };
    let err = visit_pipeline_stage(&cfg, TypeName).unwrap_err();
    assert!(err.to_string().contains("Qwen35Dense"), "{err}");
    Ok(())
}
