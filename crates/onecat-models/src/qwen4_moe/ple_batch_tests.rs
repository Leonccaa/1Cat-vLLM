// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Rows looked up before their step must be the rows the step would have looked up itself.

use std::sync::Arc;

use super::*;

const EOS: i64 = 151_645;

fn table() -> PleTable {
    let bytes: Vec<u8> = (0..512 * 128).map(|i| (i % 251) as u8).collect();
    let name = format!("onecat_ple_ahead_{:?}.bin", std::thread::current().id());
    let path = std::env::temp_dir().join(format!("{}_{name}", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let mmap = Arc::new(ops_mem::MmapReadOnly::open_random(&path).unwrap());
    let _ = std::fs::remove_file(&path);
    PleTable {
        mmap,
        num_rows: 512,
        row_dim: 128,
        eos_token_id: EOS,
        multipliers: [1_000_003, 1_000_033, 1_000_037],
        head_offsets: std::array::from_fn(|h| (h as i64) * 32),
        head_vocab_sizes: [32i64; 16],
        decoder: super::super::ple_prefetch::PleRowDecoder {
            row_bytes: 128,
            ggml: None,
            fp8_lut: std::array::from_fn(|i| (i as u16).wrapping_mul(257) ^ 0x3C00),
        },
    }
}

/// The rows of `ids`, split into sequences at `starts`, with the first `ready` taken from `held`.
fn rows(t: &PleTable, ids: &[i32], starts: &[usize], held: &[u16], ready: usize) -> Vec<u16> {
    let mut out = vec![0u16; ids.len() * 16 * t.row_dim];
    let n = ready * 16 * t.row_dim;
    out[..n].copy_from_slice(&held[..n]);
    let seqs = starts.windows(2).map(|w| w[0]..w[1]);
    let (ctx, mut offs) = (|s: usize| [EOS, 40 + s as i64], Vec::new());
    t.lookup_rows(
        ids,
        seqs,
        ctx,
        |_, _, _| {},
        ready,
        &mut offs,
        &mut out,
        false,
    )
    .unwrap();
    out
}

#[test]
fn iq4_rows_use_byte_stride_and_decode_in_head_order() {
    let mut t = table();
    let dtype = onecat_weights::SourceDtype::IQ4_NL;
    let row_bytes = dtype.row_bytes(t.row_dim).unwrap();
    let mut bytes = vec![0x88; t.num_rows * row_bytes];
    for (r, row) in bytes.chunks_exact_mut(row_bytes).enumerate() {
        for block in row.chunks_exact_mut(18) {
            block[..2].copy_from_slice(&onecat_weights::f32_to_f16(r as f32).to_le_bytes());
        }
    }
    let path = std::env::temp_dir().join(format!("onecat_iq4_{}.bin", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    t.mmap = Arc::new(ops_mem::MmapReadOnly::open_random(&path).unwrap());
    std::fs::remove_file(&path).unwrap();
    t.decoder.ggml = Some(dtype);
    t.decoder.row_bytes = row_bytes;
    t.multipliers = [1, 0, 0];
    for n in [1, 256] {
        let out = rows(&t, &vec![31; n], &[0, n], &[], 0);
        for (h, head) in out.chunks_exact(t.row_dim).enumerate() {
            let expected = onecat_weights::f32_to_f16(((h % 16) * 32 + 31) as f32);
            assert!(head.iter().all(|v| *v == expected));
        }
    }
    t.multipliers[0] = i64::MAX;
    t.head_vocab_sizes[0] = 31;
    let mut offsets = [0; 16];
    t.compute_token_row_offs(2, EOS, EOS, &mut offsets);
    assert_eq!(offsets[0], ((u64::MAX - 1) % 31) as usize * row_bytes);
}

#[test]
fn rows_looked_up_ahead_equal_the_rows_of_the_step() {
    let t = table();
    let ids: Vec<i32> = (0..900).map(|i| (i * 7919) % 100_000).collect();
    let ahead = AheadRows {
        ctx: [EOS, 40],
        tokens: ids[..600].to_vec(),
    };
    let held = rows(&t, &ids[..600], &[0, 600], &[], 0);
    let mut other = ids.clone();
    other[300] += 1;
    // The step takes what was expected, less, more, another token on the way, or a second prompt.
    for (step, starts, want) in [
        (&ids[..600], vec![0, 600], 600),
        (&ids[..400], vec![0, 400], 400),
        (&ids[..], vec![0, 900], 600),
        (&other[..600], vec![0, 600], 300),
        (&ids[..], vec![0, 500, 900], 500),
    ] {
        let ready = ahead.covers([EOS, 40], &step[..starts[1]]);
        assert_eq!(ready, want);
        let direct = rows(&t, step, &starts, &[], 0);
        assert!(direct.iter().any(|&v| v != 0));
        assert_eq!(rows(&t, step, &starts, &held, ready), direct);
    }
}

#[test]
fn rows_looked_up_ahead_are_left_alone_after_other_tokens() {
    let ahead = AheadRows {
        ctx: [EOS, 40],
        tokens: vec![1, 2, 3],
    };
    assert_eq!(ahead.covers([EOS, 41], &[1, 2, 3]), 0);
    assert_eq!(ahead.covers([40, 40], &[1, 2, 3]), 0);
    assert_eq!(ahead.covers([EOS, 40], &[2, 2, 3]), 0);
}
