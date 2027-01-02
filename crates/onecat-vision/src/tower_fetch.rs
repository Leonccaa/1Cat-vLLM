// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The blocks of a picture encoder of which the ranks keep one copy together
//! (`onecat_weights::LoadOptions::shareable`), each a part of every block.
//!
//! Between pictures the encoder lies idle, so a copy on every GPU is memory that KV could use. But a
//! product reads its matrix once for every 128 rows, and NVLink carries a fraction of what a GPU's
//! own memory does. So a block is copied into this GPU's scratch, all SMs reading, before it runs.

use anyhow::{Context, Result};
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{DeviceMutPtr, DevicePtr, DeviceView, OnecatStream};
use onecat_weights::WeightArena;

use crate::tower_types::{
    VisionBlockWeights, VisionLayerNormWeights, VisionLinear, VisionMlpWeights, VisionQkNormWeights,
};

/// What one block of the copy kernel takes.
const ROW: usize = 16 << 10;

/// Alignment of the arena's tensors, and what a block of the kernel takes of the rest.
const TAIL: usize = 256;

/// Tensors of `VisionTower`'s blocks, all of which it can fetch.
pub fn is_tower_block_tensor(name: &str) -> bool {
    name.starts_with("visual.blocks.") || name.starts_with("model.visual.blocks.")
}

/// Where the weights of each block lie, for blocks that are partly on other GPUs.
pub(crate) struct BlockFetch {
    blocks: Vec<(DevicePtr, usize)>,
    /// Bytes in front of the weights in the scratch: the zeros that the copy kernel takes as row ids.
    ids: usize,
    bytes: usize,
}

impl BlockFetch {
    /// `None` when every block lies on this GPU.
    pub(crate) fn of(arena: &WeightArena, prefix: &str, num_layers: usize) -> Result<Option<Self>> {
        let mut blocks = Vec::with_capacity(num_layers);
        let mut shared = false;
        for i in 0..num_layers {
            let of_block = format!("{prefix}.blocks.{i}.");
            let (mut first, mut from, mut to) = (None, u64::MAX, 0u64);
            for (name, t) in &arena.tensors {
                if !name.starts_with(&of_block) {
                    continue;
                }
                shared |= arena.is_shared(name);
                if t.offset < from {
                    (first, from) = (Some(name), t.offset);
                }
                to = to.max(t.offset + t.nbytes);
            }
            let first = first.with_context(|| format!("no tensors of '{of_block}*'"))?;
            let bytes = ((to - from) as usize).next_multiple_of(TAIL);
            blocks.push((DevicePtr::from_raw(arena.get(first)?.1), bytes));
        }
        Ok(shared.then(|| Self::new(blocks)))
    }

    fn new(blocks: Vec<(DevicePtr, usize)>) -> Self {
        let most = blocks.iter().map(|b| b.1).max().unwrap_or(0);
        let rows = (most / ROW).max(ROW / TAIL);
        let ids = (rows * 4).next_multiple_of(TAIL);
        Self {
            blocks,
            ids,
            bytes: ids + most,
        }
    }

    /// Bytes of scratch.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Once, before the first `fetch` into `scratch`.
    pub(crate) fn prepare(&self, scratch: &DeviceView, stream: OnecatStream) -> Result<()> {
        let zeros = vec![0i32; self.ids / 4];
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from(scratch), &zeros, stream)
    }

    /// Copies block `i` over the one before it. Returns `kept` as it lies there.
    pub(crate) fn fetch(
        &self,
        i: usize,
        kept: &VisionBlockWeights,
        scratch: &DeviceView,
        stream: OnecatStream,
    ) -> Result<VisionBlockWeights> {
        let (from, bytes) = self.blocks[i];
        let zeros = DevicePtr::from(scratch);
        let mut at = 0;
        for row in [ROW, TAIL] {
            let rows = (bytes - at) / row;
            // Row 0 of every group of one row: rows in their order.
            ops_tensor::gather_rows_fp16(
                from.byte_add(at),
                zeros,
                DeviceMutPtr::from(scratch).byte_add(self.ids + at),
                rows as i32,
                1,
                (row / 2) as i32,
                stream,
            )?;
            at += rows * row;
        }
        Ok(moved(
            kept,
            from,
            DevicePtr::from(scratch).byte_add(self.ids),
        ))
    }
}

/// `block` with every pointer as far behind `to` as it was behind `from`.
fn moved(block: &VisionBlockWeights, from: DevicePtr, to: DevicePtr) -> VisionBlockWeights {
    let at = |p: DevicePtr| to.byte_add(p.as_ptr() as usize - from.as_ptr() as usize);
    let norm = |n: &VisionLayerNormWeights| VisionLayerNormWeights {
        gamma: at(n.gamma),
        beta: n.beta.map(at),
    };
    let linear = |l: &VisionLinear| VisionLinear {
        weight: l.weight.rebased(at),
        bias: l.bias.map(at),
    };
    VisionBlockWeights {
        norm1: norm(&block.norm1),
        qkv: linear(&block.qkv),
        qk_norm: block.qk_norm.map(|n| VisionQkNormWeights {
            q: at(n.q),
            k: at(n.k),
            ..n
        }),
        out_proj: linear(&block.out_proj),
        norm2: norm(&block.norm2),
        mlp: match &block.mlp {
            VisionMlpWeights::Gelu { fc1, fc2 } => VisionMlpWeights::Gelu {
                fc1: linear(fc1),
                fc2: linear(fc2),
            },
            VisionMlpWeights::SwiGlu {
                gate_proj,
                up_proj,
                down_proj,
                limit,
            } => VisionMlpWeights::SwiGlu {
                gate_proj: linear(gate_proj),
                up_proj: linear(up_proj),
                down_proj: linear(down_proj),
                limit: *limit,
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use onecat_weights::LinearWeight;

    use super::*;

    fn at(address: usize) -> DevicePtr {
        DevicePtr::from_raw(address as *const std::ffi::c_void)
    }

    #[test]
    fn only_the_blocks_of_the_tower_can_be_fetched() {
        assert!(is_tower_block_tensor("visual.blocks.3.attn.qkv.weight"));
        assert!(is_tower_block_tensor(
            "model.visual.blocks.0.mlp.linear_fc1.bias"
        ));
        for name in [
            "visual.patch_embed.proj.weight",
            "visual.merger.linear_fc1.weight",
            "visual.pos_embed.weight",
            "model.layers.0.self_attn.q_proj.weight",
        ] {
            assert!(!is_tower_block_tensor(name), "{name}");
        }
    }

    #[test]
    fn the_scratch_holds_the_largest_block_behind_enough_zeros() {
        let mib = 1 << 20;
        let f = BlockFetch::new(vec![(at(0x1000), 30 * mib), (at(0x9000), 31 * mib + 256)]);
        assert_eq!(f.bytes(), f.ids + 31 * mib + 256);
        assert!(f.ids / 4 >= 31 * mib / ROW);
        // A tail takes up to 63 rows of its own, however small the block is.
        let f = BlockFetch::new(vec![(at(0x1000), ROW - TAIL)]);
        assert!(f.ids / 4 >= (ROW - TAIL) / TAIL);
    }

    #[test]
    fn a_fetched_block_keeps_its_layout() {
        let linear = |w: usize, b: Option<usize>| VisionLinear::fp16(at(w), b.map(at), 7, 5);
        let norm = |g: usize| VisionLayerNormWeights {
            gamma: at(g),
            beta: Some(at(g + 0x10)),
        };
        let block = VisionBlockWeights {
            norm1: norm(0x5000),
            qkv: linear(0x5100, Some(0x5200)),
            qk_norm: Some(VisionQkNormWeights {
                q: at(0x5900),
                k: at(0x5a00),
                eps: 1e-6,
            }),
            out_proj: linear(0x5300, None),
            norm2: norm(0x5400),
            mlp: VisionMlpWeights::Gelu {
                fc1: linear(0x5500, Some(0x5600)),
                fc2: linear(0x5700, Some(0x5800)),
            },
        };
        let m = moved(&block, at(0x5000), at(0x2_0000));
        assert_eq!(m.norm1.gamma.as_ptr() as usize, 0x2_0000);
        assert_eq!(m.qkv.bias.unwrap().as_ptr() as usize, 0x2_0200);
        assert_eq!(
            (m.qkv.weight.out_features(), m.qkv.weight.in_features()),
            (7, 5)
        );
        let qk = m.qk_norm.unwrap();
        assert_eq!(qk.q.as_ptr() as usize, 0x2_0900);
        assert_eq!(qk.k.as_ptr() as usize, 0x2_0a00);
        assert!(m.out_proj.bias.is_none());
        let VisionMlpWeights::Gelu { fc2, .. } = m.mlp else {
            panic!("another MLP");
        };
        let LinearWeight::Fp16 { weight, .. } = fc2.weight else {
            panic!("another format");
        };
        assert_eq!(weight.as_ptr() as usize, 0x2_0700);
    }
}
