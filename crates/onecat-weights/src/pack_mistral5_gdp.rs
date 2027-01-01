// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Mistral 5 GDP Householder TP sharding and fused wqkv_gate packing.

use anyhow::{Result, bail};

use crate::pack_dsv41_layers::PreparedShardedEntry;

/// Shards a GDP Householder row-major buffer (`num_heads * householder * head_dim` rows) across
/// tensor-parallel ranks (`heads_major = true`: contiguous `[H/tp, R, D]`; `false`: interleaved
/// `[R, H, D]` gathering `[h_idx * num_heads + head_slice]`).
#[allow(clippy::too_many_arguments)]
pub fn shard_gdp_householder_rows(
    bytes: &[u8],
    num_heads: usize,
    householder: usize,
    head_dim: usize,
    row_bytes_per_elem: usize,
    tp_rank: usize,
    tp_size: usize,
    heads_major: bool,
) -> Result<Vec<u8>> {
    if tp_size == 0 || tp_rank >= tp_size {
        bail!("invalid GDP TP rank {tp_rank} for tp_size={tp_size}");
    }
    if num_heads == 0 || !num_heads.is_multiple_of(tp_size) {
        bail!("GDP num_heads={num_heads} is not divisible by tp_size={tp_size}");
    }
    if householder == 0 || head_dim == 0 || row_bytes_per_elem == 0 {
        bail!(
            "invalid GDP Householder dims: r={householder}, hd={head_dim}, rb={row_bytes_per_elem}"
        );
    }
    let expected = num_heads
        .checked_mul(householder)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(row_bytes_per_elem))
        .ok_or_else(|| anyhow::anyhow!("GDP Householder byte length overflow"))?;
    if bytes.len() != expected {
        bail!(
            "GDP Householder byte len {} != expected {expected}",
            bytes.len()
        );
    }
    let (local_heads, hd_bytes) = (num_heads / tp_size, head_dim * row_bytes_per_elem);
    let head_start = tp_rank * local_heads;
    if heads_major {
        let start = head_start * householder * hd_bytes;
        return Ok(bytes[start..start + local_heads * householder * hd_bytes].to_vec());
    }
    let chunk = local_heads * hd_bytes;
    let mut out = Vec::with_capacity(householder * chunk);
    for hh in 0..householder {
        let start = (hh * num_heads + head_start) * hd_bytes;
        out.extend_from_slice(&bytes[start..start + chunk]);
    }
    Ok(out)
}

pub(super) fn fuse_gdp_wqkv_entries(
    entries: &mut Vec<PreparedShardedEntry>,
    da: &str,
    tp: usize,
) -> Result<()> {
    let keys = [
        format!("{da}.wq.weight"),
        format!("{da}.wk.weight"),
        format!("{da}.wv.weight"),
        format!("{da}.wo_gate.weight"),
        format!("{da}.w_decay.weight"),
        format!("{da}.w_beta.weight"),
    ];
    if !keys.iter().all(|k| entries.iter().any(|e| e.name == *k)) {
        return Ok(());
    }
    let mut parts = Vec::with_capacity(keys.len());
    for k in &keys {
        let Some(idx) = entries.iter().position(|e| e.name == *k) else {
            return Ok(());
        };
        parts.push(entries.remove(idx));
    }
    let cols = parts[0].shape.get(1).copied().unwrap_or(0) as usize;
    let mut total_rows = 0usize;
    for p in &parts {
        if p.dtype != "fp16"
            || p.shape.len() != 2
            || p.shape[1] as usize != cols
            || p.per_rank.len() != tp
        {
            bail!(
                "fuse_gdp_wqkv_entries: incompatible entry '{}' ({:?}, {})",
                p.name,
                p.shape,
                p.dtype
            );
        }
        total_rows += p.shape[0] as usize;
    }
    let padded_rows = total_rows.next_multiple_of(32);
    let pad_bytes = (padded_rows - total_rows) * cols * 2;
    let total_bytes = padded_rows * cols * 2;
    let mut per_rank = Vec::with_capacity(tp);
    for r in 0..tp {
        let mut buf = Vec::with_capacity(total_bytes);
        for p in &parts {
            buf.extend_from_slice(&p.per_rank[r]);
        }
        buf.resize(buf.len() + pad_bytes, 0);
        per_rank.push(buf);
    }
    entries.push(PreparedShardedEntry {
        name: format!("{da}.wqkv_gate.weight"),
        dtype: "fp16",
        layout: "row_major",
        shape: vec![padded_rows as i64, cols as i64],
        per_rank,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::shard_gdp_householder_rows;

    #[test]
    fn shard_gdp_householder_rows_heads_major_and_interleaved() {
        // 4 heads, householder=3, head_dim=2, 1 byte/row -> 24 sequential row ids 0..24.
        let buf: Vec<u8> = (0u8..24).collect();
        // heads_major=true: [H=4, R=3, D=2] -> rank 0 gets 0..12, rank 1 gets 12..24.
        assert_eq!(
            shard_gdp_householder_rows(&buf, 4, 3, 2, 1, 0, 2, true).unwrap(),
            (0u8..12).collect::<Vec<_>>()
        );
        assert_eq!(
            shard_gdp_householder_rows(&buf, 4, 3, 2, 1, 1, 2, true).unwrap(),
            (12u8..24).collect::<Vec<_>>()
        );
        // heads_major=false: [R=3, H=4, D=2] -> rank 1 gathers offsets [4..8) in each of 3 blocks.
        assert_eq!(
            shard_gdp_householder_rows(&buf, 4, 3, 2, 1, 1, 2, false).unwrap(),
            vec![4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23]
        );
        assert_eq!(
            shard_gdp_householder_rows(&buf, 4, 3, 2, 1, 3, 4, false).unwrap(),
            vec![6, 7, 14, 15, 22, 23]
        );
        assert!(shard_gdp_householder_rows(&buf, 4, 3, 2, 1, 0, 3, true).is_err());
        assert!(shard_gdp_householder_rows(&buf[..20], 4, 3, 2, 1, 0, 2, true).is_err());
        assert!(shard_gdp_householder_rows(&buf, 4, 3, 2, 1, 2, 2, true).is_err());
    }
}
