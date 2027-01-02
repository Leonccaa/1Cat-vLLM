// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Flags that share a pipeline between a long prompt and running answers.

use clap::Args;

/// How long each side runs before it yields to the other (`SchedulerPolicyConfig`).
#[derive(Args, Debug, Clone)]
pub(crate) struct MixedLoadArgs {
    /// Decode rounds between two prefill bursts while answers are being generated (default: 4 to 8,
    /// by the number of running answers). More rounds keep running answers faster while a long prompt
    /// is read and make that prompt slower. Needs --pp > 1.
    #[arg(long)]
    pub(crate) decode_yield_rounds: Option<usize>,
    /// Most prefill chunks per burst while answers are being generated (default: up to 8 chunks or
    /// 2.5 s; 2 chunks or 0.7 s with --pp 2, 2 chunks or 0.18 s with --interactive-pp); a burst in
    /// which a prompt is finished can end sooner. Fewer chunks shorten the pauses of running answers.
    /// Needs --pp > 1.
    #[arg(long)]
    pub(crate) prefill_burst_chunks: Option<usize>,
    /// Compute every prompt at once. Otherwise short prompts wait up to 150 ms for each other while
    /// many answers are written, if prompts come so often that fewer passes make up for it. Without
    /// --pp only, where the quanta above do that.
    #[arg(long)]
    pub(crate) no_gather_prompts: bool,
}
