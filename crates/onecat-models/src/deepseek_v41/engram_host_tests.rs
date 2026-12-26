// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests of the node-shared CPU Engram host (`engram_host.rs`).

use super::*;

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn make_single_token_step(token_id: i32, pos: i32, slot: i32) -> StepInput {
    StepInput {
        token_ids: vec![token_id],
        positions: vec![pos],
        slot_mapping: vec![0],
        block_table: vec![0],
        max_blocks_per_seq: 1,
        seq_lens: vec![pos + 1],
        query_start_loc: vec![0, 1],
        state_slots: vec![slot],
        reset_state_slots: Vec::new(),
        logit_token_indices: vec![0],
        num_seqs: 1,
        num_tokens: 1,
        max_q_len: 1,
        max_kv_len: pos + 1,
        is_pure_decode: pos > 0,
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    }
}

fn make_synthetic_host(tag: &str) -> (SharedEngramHost, TempFileGuard) {
    let num_rows = 64usize;
    let mut raw = vec![0u8; num_rows * DSV41_ENGRAM_ROW_BYTES];
    for r in 0..num_rows {
        let off = r * DSV41_ENGRAM_ROW_BYTES;
        raw[off..off + 8].copy_from_slice(&(r as u64).to_le_bytes());
        raw[off + 8] = (r as u8) ^ 0xA5;
    }
    let path = std::env::temp_dir().join(format!(
        "onecat_engram_fifo_test_{}_{tag}.rows",
        std::process::id()
    ));
    std::fs::write(&path, &raw).unwrap();
    let file = File::open(&path).unwrap();
    let host = SharedEngramHost {
        token_map: (0..16).collect(),
        primes: [31; DSV41_ENGRAM_HEADS],
        offsets: [0; DSV41_ENGRAM_HEADS],
        multipliers: [1, 3, 5, 7],
        pad_compressed: 2,
        sources: Arc::new(ModelSources {
            model_dir: PathBuf::new(),
            pack_dir: PathBuf::new(),
        }),
        channel: 0,
        row_file: Some(Arc::new(file)),
        row_bias: 0,
        small_path: PathBuf::new(),
        pread_pool: Arc::new(EngramPreadPool::new(2).unwrap()),
        ram_cache: Arc::new(Mutex::new(EngramRowRamCache::new())),
        ram_pool: Arc::new(EngramRamPool {
            local_slab: None,
            peer: None,
            total_rows: 0,
        }),
        cache: Mutex::new(EngramChannelCache {
            base_seq: 0,
            rank_seq: [0u64; 8],
            commit_seq: 0,
            rank_commit_seq: [0u64; 8],
            pending: VecDeque::new(),
            histories: vec![[-1i64; 3]; 16],
            verify_prev_hist: vec![[-1i64; 3]; 16],
            verify_comp: vec![[-1i64; 8]; 16],
            verify_len: vec![0usize; 16],
            next_pinned_slot: 0,
            pinned_slots: Vec::new(),
        }),
    };
    (host, TempFileGuard(path))
}

fn read_ticket_bytes(ticket: &EngramTicket) -> Vec<u8> {
    ticket.wait().unwrap().as_slice().to_vec()
}

fn make_chunk_step(token_ids: &[i32], start: i32, slot: i32) -> StepInput {
    let n = token_ids.len() as i32;
    StepInput {
        token_ids: token_ids.to_vec(),
        positions: (start..start + n).collect(),
        query_start_loc: vec![0, n],
        num_tokens: n,
        ..make_single_token_step(token_ids[0], start, slot)
    }
}

/// Runs one step on a single-rank host and returns the Engram rows it fetched.
fn step_rows(host: &SharedEngramHost, step: &StepInput) -> Vec<u8> {
    let ticket = host
        .start_fetch_for_step(0, 1, step, step.num_tokens as usize, false)
        .unwrap();
    read_ticket_bytes(&ticket)
}

#[test]
fn pd_decode_seed_replaces_history_left_in_a_reused_slot() {
    let (fresh, _fresh_guard) = make_synthetic_host("seed_fresh");
    let (reused, _reused_guard) = make_synthetic_host("seed_reused");
    step_rows(&fresh, &make_chunk_step(&[3, 4, 5, 6], 0, 0));
    step_rows(&reused, &make_chunk_step(&[9, 10, 11, 12], 0, 0));

    // PD Decode: the slot's new owner was prefilled remotely, so its first step here
    // carries a seed and no reset.
    let mut first = make_single_token_step(7, 4, 0);
    first.engram_prefix_seeds = vec![[4, 5, 6]];
    assert_eq!(
        step_rows(&reused, &first),
        step_rows(&fresh, &make_single_token_step(7, 4, 0))
    );
    let next = make_single_token_step(8, 5, 0);
    assert_eq!(step_rows(&reused, &next), step_rows(&fresh, &next));
}

/// A prefill chunk on a restored prefix state starts past position 0: seed, no reset.
#[test]
fn prefill_seed_replaces_history_after_a_prefix_restore() {
    let (restored, _restored_guard) = make_synthetic_host("seed_restored");
    step_rows(&restored, &make_chunk_step(&[9, 10, 11, 12], 0, 0));
    let (cold, _cold_guard) = make_synthetic_host("seed_cold");
    step_rows(&cold, &make_chunk_step(&[3, 4], 0, 0));
    let mut chunk = make_chunk_step(&[5, 6], 2, 0);
    chunk.engram_prefix_seeds = vec![[-1, 3, 4]];
    assert_eq!(
        step_rows(&restored, &chunk),
        step_rows(&cold, &make_chunk_step(&[5, 6], 2, 0))
    );
}

#[test]
fn empty_seed_in_a_mixed_batch_keeps_the_stored_history() {
    let (seeded, _seeded_guard) = make_synthetic_host("pad_seeded");
    let (plain, _plain_guard) = make_synthetic_host("pad_plain");
    for host in [&seeded, &plain] {
        step_rows(host, &make_chunk_step(&[3, 4, 5, 6], 0, 0));
    }
    // Another sequence of the batch needs a seed, this one is padded with `-1`.
    let mut step = make_single_token_step(7, 4, 0);
    step.engram_prefix_seeds = vec![[-1; 3]];
    assert_eq!(
        step_rows(&seeded, &step),
        step_rows(&plain, &make_single_token_step(7, 4, 0))
    );
}

#[test]
fn fifo_queue_prevents_tp_desync_when_rank0_runs_next_microbatch_before_rank3() {
    let (host, _guard) = make_synthetic_host("ooo_tp4");
    let tp = 4usize;

    let step0 = make_single_token_step(4, 0, 0);
    let step1 = make_single_token_step(9, 1, 0);
    let step2 = make_single_token_step(13, 2, 0);

    // Micro-batch N (seq 0): ranks 0, 1, 2 arrive first.
    let t0_r0 = host.start_fetch_for_step(0, tp, &step0, 1, false).unwrap();
    let t0_r1 = host.start_fetch_for_step(1, tp, &step0, 1, false).unwrap();
    let t0_r2 = host.start_fetch_for_step(2, tp, &step0, 1, false).unwrap();
    assert!(Arc::ptr_eq(&t0_r0, &t0_r1));
    assert!(Arc::ptr_eq(&t0_r0, &t0_r2));

    // Out-of-order skew: Rank 0 already starts micro-batch N+1 (and N+2!) BEFORE Rank 3
    // arrives for micro-batch N. Previously, single-slot `seen_ranks_mask` returned stale t0!
    let t1_r0 = host.start_fetch_for_step(0, tp, &step1, 1, false).unwrap();
    let t2_r0 = host.start_fetch_for_step(0, tp, &step2, 1, false).unwrap();
    assert!(!Arc::ptr_eq(&t1_r0, &t0_r0));
    assert!(!Arc::ptr_eq(&t2_r0, &t1_r0));
    {
        let st = host.cache.lock().unwrap();
        assert_eq!(st.base_seq, 0);
        assert_eq!(st.pending.len(), 3);
        assert_eq!(st.rank_seq[0], 3);
        assert_eq!(st.rank_seq[3], 0);
    }

    // Rank 3 finally arrives for micro-batch N: MUST receive exact t0 and pop front.
    let t0_r3 = host.start_fetch_for_step(3, tp, &step0, 1, false).unwrap();
    assert!(Arc::ptr_eq(&t0_r3, &t0_r0));
    {
        let st = host.cache.lock().unwrap();
        assert_eq!(st.base_seq, 1);
        assert_eq!(st.pending.len(), 2);
    }

    // Ranks 1, 2, 3 complete micro-batch N+1 and N+2; all ranks share exact tickets & payloads.
    let t1_r1 = host.start_fetch_for_step(1, tp, &step1, 1, false).unwrap();
    let t1_r2 = host.start_fetch_for_step(2, tp, &step1, 1, false).unwrap();
    let t1_r3 = host.start_fetch_for_step(3, tp, &step1, 1, false).unwrap();
    assert!(Arc::ptr_eq(&t1_r0, &t1_r1));
    assert!(Arc::ptr_eq(&t1_r0, &t1_r2));
    assert!(Arc::ptr_eq(&t1_r0, &t1_r3));

    let t2_r1 = host.start_fetch_for_step(1, tp, &step2, 1, false).unwrap();
    let t2_r2 = host.start_fetch_for_step(2, tp, &step2, 1, false).unwrap();
    let t2_r3 = host.start_fetch_for_step(3, tp, &step2, 1, false).unwrap();
    assert!(Arc::ptr_eq(&t2_r0, &t2_r1));
    assert!(Arc::ptr_eq(&t2_r0, &t2_r2));
    assert!(Arc::ptr_eq(&t2_r0, &t2_r3));

    let b0 = read_ticket_bytes(&t0_r0);
    let b1 = read_ticket_bytes(&t1_r0);
    let b2 = read_ticket_bytes(&t2_r0);
    assert_ne!(b0, b1);
    assert_ne!(b1, b2);

    let st = host.cache.lock().unwrap();
    assert_eq!(st.base_seq, 3);
    assert!(st.pending.is_empty());
    assert_eq!(&st.rank_seq[..tp], [3, 3, 3, 3].as_slice());
}
