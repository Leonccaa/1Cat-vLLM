// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::sync::Arc;

use onecat_kv::PagedKvPool;
use tokio::sync::mpsc;

use crate::request::{
    CancellationToken, GenerateRequest, SamplingParams, TokenMaskProvider, TokenOutput,
};

use super::{ContinuousScheduler, window::main_window_pages};

const PAGE: usize = 16;
const ROWS: usize = 8;
const CHUNK: usize = 1024;
const CTX_64K: usize = 65_536;
const D16_MTP5: usize = 12_384; // 16 x (5 + 1) x 129
const FORCED: [i32; 8] = [10, 11, 12, 13, 14, 15, 16, 17];

fn scheduler(
    blocks: usize,
    max_context: usize,
    mtp_steps: usize,
    window: Option<usize>,
    l1_hot: usize,
) -> ContinuousScheduler {
    let kv = PagedKvPool::new(blocks, PAGE, false)
        .with_dcp_size(2)
        .with_l1_hot_blocks(l1_hot);
    ContinuousScheduler::new(
        kv,
        16,
        16,
        ROWS * CHUNK,
        max_context,
        false,
        mtp_steps,
        16,
        vec![63],
    )
    .with_vocab_size(64)
    .with_hostkv_main_window(window)
}

struct ForcedMask;

impl TokenMaskProvider for ForcedMask {
    fn allowed_token_mask(&self, _prefix: &str, _vocab_size: usize) -> Option<Vec<u8>> {
        None
    }

    fn forced_tokens(&self, _prefix: &str, _vocab_size: usize) -> Vec<i32> {
        FORCED.to_vec()
    }
}

fn enqueue(
    s: &mut ContinuousScheduler,
    id: u64,
    prompt_len: usize,
    jump: bool,
) -> mpsc::UnboundedReceiver<TokenOutput> {
    let (tx, rx) = mpsc::unbounded_channel();
    s.enqueue(GenerateRequest {
        id,
        prompt_tokens: vec![id as i32; prompt_len],
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: if jump { 1 + FORCED.len() } else { 1 },
            ..SamplingParams::default()
        },
        token_mask: jump.then(|| Arc::new(ForcedMask) as Arc<dyn TokenMaskProvider>),
        lora_adapter: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    });
    rx
}

fn resume_prefills(s: &mut ContinuousScheduler, rows: usize, start: usize) {
    s.admit_waiting();
    assert_eq!(s.running.len(), rows);
    for seq in &mut s.running {
        s.kv_pool.append_slots(seq.req.id, start).unwrap();
        seq.prompt_processed = start;
        seq.kv_len = start;
    }
}

#[test]
fn visible_page_edges_include_the_tail_and_bound_sparse_reads() {
    assert_eq!(main_window_pages(2048, 1, PAGE), 128);
    assert_eq!(main_window_pages(2049, 1, PAGE), 129);
    assert_eq!(main_window_pages(2064, 1, PAGE), 129);
    assert_eq!(main_window_pages(2065, 1, PAGE), 129);
    assert_eq!(main_window_pages(2065, 2, PAGE), 130);
    assert_eq!(main_window_pages(1_048_576, 8, PAGE), 1032);
}

#[test]
fn window_is_charged_only_after_native_kv_reservation() {
    let mut s = scheduler(4, 64, 0, Some(4), 4);
    s.kv_pool.register_sequence(1, &[], false).unwrap();
    s.kv_pool.register_sequence(2, &[], false).unwrap();
    s.kv_pool.append_slots(1, 48).unwrap();
    let mut window = s.hostkv_main_window();

    // Native admission fails: row 2 needs two blocks but only one is free.
    assert!(s.try_ensure_main_kv(&mut window, 2, 0, 17).is_none());
    assert_eq!(window, Some(4));
    // Even a positive capacity check is not itself a reservation.
    assert!(s.can_ensure_kv(3, 0, 1));
    assert!(s.try_ensure_main_kv(&mut window, 3, 0, 1).is_none());
    assert_eq!(window, Some(4));

    assert!(s.try_ensure_main_kv(&mut window, 1, 48, 1).is_some());
    assert_eq!(window, Some(0));
    // A non-empty row cannot use a fully consumed window even with preallocated KV.
    assert!(s.can_ensure_kv(1, 48, 1));
    assert!(s.try_ensure_main_kv(&mut window, 1, 48, 1).is_none());
}

#[test]
fn full_length_prefill_preserves_the_native_chunk_at_512k_and_1m() {
    for (max_ctx, w) in [(524_288, 32_768), (1_048_576, 65_536)] {
        let prompt = max_ctx - 1; // Leave room for the first output, but still use the last page.
        let start = prompt - CHUNK;
        let window = w.max(D16_MTP5);
        assert_eq!(window, w);
        assert_eq!(main_window_pages(prompt, CHUNK, PAGE), w);
        for limit in [None, Some(window)] {
            let mut s = scheduler(w + 16, max_ctx, 5, limit, w + 16);
            let _rx = enqueue(&mut s, 1, prompt, false);
            resume_prefills(&mut s, 1, start);
            let step = s.build_prefill_step(CHUNK).expect("full-length prefill");
            assert_eq!(step.input.seq_lens, [prompt as i32]);
            assert_eq!(
                step.input.positions,
                (start as i32..prompt as i32).collect::<Vec<_>>()
            );
            assert_eq!(step.seqs[0].chunk_tokens, CHUNK);
            assert!(step.seqs[0].produces_output);
        }
    }
}

#[test]
fn prefill_64k_uses_decode_sized_window_and_defers_whole_rows() {
    let w = CTX_64K / PAGE;
    let window = w.max(D16_MTP5);
    assert_eq!(window, 12_384);
    let blocks = ROWS * w + 16;
    let end = CTX_64K - 1;
    let start = end - CHUNK;
    for (limit, l1, batches) in [
        (Some(window), blocks, &[3, 3, 2][..]),
        (None, blocks, &[8][..]),
        (None, w, &[8][..]), // Unified with live overflow must still batch all rows.
    ] {
        let mut s = scheduler(blocks, CTX_64K, 5, limit, l1);
        let _rxs: Vec<_> = (1..=ROWS as u64)
            .map(|id| enqueue(&mut s, id, end, false))
            .collect();
        resume_prefills(&mut s, ROWS, start);
        assert_eq!(s.kv_pool.has_active_overflow(), l1 < blocks);
        let mut id = 1;
        for &n in batches {
            let step = s.build_prefill_step(ROWS * CHUNK).expect("prefill step");
            assert_eq!(step.input.seq_lens, vec![end as i32; n]);
            assert_eq!(step.seqs.len(), n);
            for meta in &step.seqs {
                assert_eq!(meta.seq_id, id);
                assert_eq!(meta.chunk_tokens, CHUNK);
                assert!(meta.produces_output);
                id += 1;
            }
            for deferred in s.running.iter().filter(|seq| seq.req.id >= id) {
                assert_eq!(deferred.prompt_processed, start);
                assert_eq!(deferred.kv_len, start);
                assert_eq!(s.kv_pool.seq_len(deferred.req.id), start);
            }
            s.commit_step_fast(&step, &vec![7; n]);
        }
        assert_eq!(id, ROWS as u64 + 1);
        assert!(s.running.is_empty());
    }
}

#[test]
fn jump_forward_64k_uses_129_pages_per_query_and_defers_whole_spans() {
    let w = CTX_64K / PAGE;
    let window = w.max(16 * 129); // No speculation; W wins.
    assert_eq!(window, 4096);
    let start = CTX_64K / 2;
    let blocks = ROWS * (start.div_ceil(PAGE) + 1) + 16;
    for (limit, l1, mtp_steps, batches) in [
        (Some(window), blocks, 0, &[3, 3, 2][..]), // Four rows would fit if top-k were 128.
        (Some(D16_MTP5), blocks, 5, &[8][..]),
        (None, blocks, 0, &[8][..]),
        (None, w, 0, &[8][..]),
    ] {
        let mut s = scheduler(blocks, CTX_64K, mtp_steps, limit, l1);
        let _rxs: Vec<_> = (1..=ROWS as u64)
            .map(|id| enqueue(&mut s, id, start, true))
            .collect();
        resume_prefills(&mut s, ROWS, start - 1);
        let prefill = s.build_prefill_step(ROWS).expect("last prompt token");
        assert_eq!(prefill.seqs.len(), ROWS);
        s.commit_step_fast(&prefill, &[7; ROWS]);

        let end = start + FORCED.len();
        let positions: Vec<_> = (start as i32..end as i32).collect();
        let mut id = 1;
        for &n in batches {
            let step = s.build_jump_forward_step().expect("jump step");
            assert!(!step.input.is_pure_decode);
            assert_eq!(step.input.seq_lens, vec![end as i32; n]);
            assert_eq!(step.input.positions, positions.repeat(n));
            assert_eq!(step.seqs.len(), n);
            for meta in &step.seqs {
                assert_eq!(meta.seq_id, id);
                assert_eq!(meta.chunk_tokens, FORCED.len());
                assert_eq!(meta.jump_forward_tokens, FORCED);
                id += 1;
            }
            for deferred in s.running.iter().filter(|seq| seq.req.id >= id) {
                assert_eq!(deferred.generated_tokens, [7]);
                assert_eq!(deferred.kv_len, start);
                assert_eq!(s.kv_pool.seq_len(deferred.req.id), start);
            }
            s.commit_step_fast(&step, &[17; ROWS]);
        }
        assert_eq!(id, ROWS as u64 + 1);
        assert!(s.running.is_empty());
    }
}

#[test]
fn short_jump_forward_does_not_charge_full_512k_or_1m_histories() {
    for max_ctx in [524_288_usize, 1_048_576] {
        let w = max_ctx / PAGE;
        let blocks = 2 * w + 16; // Leave slack for native admission of the second row.
        let mut s = scheduler(blocks, max_ctx, 0, Some(w), blocks);
        let prompt = max_ctx - FORCED.len() - 1;
        let _rxs = [
            enqueue(&mut s, 1, prompt, true),
            enqueue(&mut s, 2, prompt, true),
        ];
        resume_prefills(&mut s, 2, prompt - 1);
        let prefill = s.build_prefill_step(2).expect("last prompt token");
        s.commit_step_fast(&prefill, &[7; 2]);

        let step = s.build_jump_forward_step().expect("long-context jump");
        assert_eq!(step.input.seq_lens, [max_ctx as i32 - 1; 2]);
        assert_eq!(step.input.query_start_loc, [0, 8, 16]);
        assert_eq!(step.seqs.len(), 2);
        assert!(
            step.seqs
                .iter()
                .all(|meta| meta.jump_forward_tokens == FORCED)
        );
    }
}
