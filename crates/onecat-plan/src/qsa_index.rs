// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Storage layout of the QSA page index and scratch sizing of its selection.
//!
//! A KV page holds `page_groups` compressed groups of 4 tokens, one index row
//! each. Replicated ranks keep every row. Sharded ranks keep the rows of the
//! groups `g % tp == rank`, row `g / tp` of the block. Block `v` starts at byte
//! `v * block_bytes()` for the global virtual block number `v`: the owner of a
//! block's K/V under decode context parallelism plays no part.

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::accel::OnecwPackProbe;
use crate::model_config::{LayerKind, ModelConfig, ModelFamily};

/// Dimensions of one index row in every supported checkpoint.
pub const QSA_INDEX_DIM: usize = 128;
/// Query heads the sharded kernels score with.
const QSA_INDEX_HEADS: usize = 4;
/// Groups per page of the sharded kernels.
const SHARD_PAGE_GROUPS: usize = 4;
/// Upper bound of one selection chunk's scratch, before alignment.
const SELECT_CHUNK_BYTES: usize = 32 << 20;
const SELECT_ALIGN: usize = 256;
/// One candidate: ordered score and page number.
const PAIR_BYTES: usize = 8;

/// How the QSA page index is stored across tensor-parallel ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum QsaIndexMode {
    /// Every rank keeps all FP16 rows.
    #[default]
    ReplicatedFp16,
    /// Each rank keeps its share of the same FP16 rows.
    ShardedFp16,
    /// Each rank keeps its share as INT8 codes with one FP32 scale per row.
    ShardedInt8,
}

impl QsaIndexMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReplicatedFp16 => "replicated-fp16",
            Self::ShardedFp16 => "sharded-fp16",
            Self::ShardedInt8 => "sharded-int8",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "replicated-fp16" => Ok(Self::ReplicatedFp16),
            "sharded-fp16" => Ok(Self::ShardedFp16),
            "sharded-int8" => Ok(Self::ShardedInt8),
            other => bail!(
                "invalid --qsa-index '{other}' (expected 'replicated-fp16', 'sharded-fp16', or \
                 'sharded-int8')"
            ),
        }
    }

    pub fn is_sharded(self) -> bool {
        !matches!(self, Self::ReplicatedFp16)
    }

    pub fn is_int8(self) -> bool {
        matches!(self, Self::ShardedInt8)
    }

    /// Bytes one rank stores per global KV block and layer.
    pub fn block_bytes(self, tp: usize, block_size: usize, dim: usize) -> usize {
        let groups = (block_size / 4).max(1);
        let rows = if self.is_sharded() {
            groups / tp.max(1)
        } else {
            groups
        };
        rows * if self.is_int8() { dim + 4 } else { dim * 2 }
    }
}

/// QSA indexer of the main layers, as the names and shapes of tensors tell it.
/// A draft's own indexer does not count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QsaIndexer {
    /// No tensor metadata was read. The configured layer types are the only hint.
    #[default]
    Unknown,
    Absent,
    /// Rows of the joined Q and K projection, and the width of its norms.
    Present {
        rows: usize,
        dim: usize,
    },
}

impl QsaIndexer {
    /// `(rows, dim)` of the last layer that has an indexer, the one loading goes by.
    pub fn from_last_layer(shape: Option<(usize, usize)>) -> Self {
        shape.map_or(Self::Absent, |(rows, dim)| Self::Present { rows, dim })
    }
}

impl ModelConfig {
    pub fn has_qsa_layers(&self) -> bool {
        self.layer_types.contains(&LayerKind::QsaAttention)
    }

    /// Prefers the pack's manifest over what the source checkpoint showed.
    fn qsa_indexer_with(&self, pack: Option<OnecwPackProbe>) -> QsaIndexer {
        pack.map_or(self.qsa_indexer, |p| p.qsa_indexer)
    }

    /// Whether the main layers store a QSA index, before the weights are loaded.
    pub(crate) fn has_qsa_indexer(&self, pack: Option<OnecwPackProbe>) -> bool {
        match self.qsa_indexer_with(pack) {
            QsaIndexer::Unknown => self.has_qsa_layers(),
            QsaIndexer::Absent => false,
            QsaIndexer::Present { .. } => true,
        }
    }

    /// Rejects a sharded index this model cannot use. A checkpoint whose tensors
    /// were not inspected passes; loading checks it again.
    pub(crate) fn check_qsa_index(
        &self,
        pack: Option<OnecwPackProbe>,
        mode: QsaIndexMode,
        tp: usize,
        block_size: usize,
    ) -> Result<()> {
        if !mode.is_sharded() {
            return Ok(());
        }
        let indexer = self.qsa_indexer_with(pack);
        ensure!(
            self.family == ModelFamily::Qwen4Moe && indexer != QsaIndexer::Absent,
            "--qsa-index {} needs a Qwen4 model with a QSA indexer",
            mode.as_str()
        );
        let dim = match indexer {
            QsaIndexer::Present { rows, dim } => {
                let heads = (rows / dim.max(1)).saturating_sub(1).max(1);
                ensure!(
                    heads == QSA_INDEX_HEADS,
                    "--qsa-index {} needs a {QSA_INDEX_HEADS}-head QSA indexer, got {heads} heads \
                     ({rows} projection rows of {dim} dims)",
                    mode.as_str()
                );
                dim
            }
            _ => QSA_INDEX_DIM,
        };
        QsaIndexLayout::new(mode, tp, 0, block_size, dim).map(|_| ())
    }
}

/// Index rows one rank stores per global KV block and layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaIndexLayout {
    mode: QsaIndexMode,
    tp: usize,
    rank: usize,
    block_size: usize,
    dim: usize,
}

/// Scratch of one selection call. The sections follow each other in this
/// order; every chunk of query rows reuses them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaSelectPlan {
    pub chunk_rows: usize,
    pub score_bytes: usize,
    pub local_bytes: usize,
    pub gathered_bytes: usize,
}

impl QsaSelectPlan {
    pub fn workspace_bytes(&self) -> usize {
        self.score_bytes + self.local_bytes + self.gathered_bytes
    }
}

impl QsaIndexLayout {
    pub fn new(
        mode: QsaIndexMode,
        tp: usize,
        rank: usize,
        block_size: usize,
        dim: usize,
    ) -> Result<Self> {
        let tp = tp.max(1);
        ensure!(rank < tp, "QSA index: rank {rank} outside TP{tp}");
        if mode.is_sharded() {
            ensure!(
                matches!(tp, 2 | 4),
                "--qsa-index {} needs TP2 or TP4, got TP{tp}",
                mode.as_str()
            );
            ensure!(
                block_size == 4 * SHARD_PAGE_GROUPS && dim == QSA_INDEX_DIM,
                "--qsa-index {} needs 16-token KV blocks and a {QSA_INDEX_DIM}-dim indexer, got \
                 {block_size} tokens and {dim} dims",
                mode.as_str()
            );
        }
        Ok(Self {
            mode,
            tp,
            rank,
            block_size,
            dim,
        })
    }

    pub fn mode(&self) -> QsaIndexMode {
        self.mode
    }

    /// Ranks the rows are spread over (1 when replicated) and this one.
    pub fn shards(&self) -> (usize, usize) {
        if self.mode.is_sharded() {
            (self.tp, self.rank)
        } else {
            (1, 0)
        }
    }

    pub fn rows_per_block(&self) -> usize {
        (self.block_size / 4).max(1) / self.shards().0
    }

    /// Bytes of one global block in one layer on this rank.
    pub fn block_bytes(&self) -> usize {
        self.mode.block_bytes(self.tp, self.block_size, self.dim)
    }

    /// Splits `rows` queries so that a chunk's scratch stays near 32 MiB. Only
    /// the step's shape decides, so all ranks issue the same collectives.
    pub fn select_plan(&self, rows: usize, max_pages: usize, topk: usize) -> QsaSelectPlan {
        // The score kernel writes whole tiles of 32 columns.
        let cols = (max_pages * self.rows_per_block()).next_multiple_of(32);
        let (score_row, pair_row) = (cols * size_of::<f32>(), topk * PAIR_BYTES);
        let shards = self.shards().0;
        let per_row = score_row + pair_row * (1 + shards);
        let chunk_rows = (SELECT_CHUNK_BYTES / per_row.max(1)).clamp(1, rows.max(1));
        QsaSelectPlan {
            chunk_rows,
            score_bytes: (chunk_rows * score_row).next_multiple_of(SELECT_ALIGN),
            local_bytes: (chunk_rows * pair_row).next_multiple_of(SELECT_ALIGN),
            gathered_bytes: (shards * chunk_rows * pair_row).next_multiple_of(SELECT_ALIGN),
        }
    }
}

#[cfg(test)]
#[path = "qsa_index_tests.rs"]
mod tests;
