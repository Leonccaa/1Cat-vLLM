// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use onecat_ops::OnecatDtype;

use super::*;

#[test]
fn layouts_with_work_that_spans_the_pass_run_as_one_pass() {
    assert!(layout_allows_two_part(true, 2, false, false));
    assert!(layout_allows_two_part(false, 4, false, false));
    assert!(!layout_allows_two_part(true, 4, false, false));
    assert!(!layout_allows_two_part(true, 2, true, false));
    assert!(!layout_allows_two_part(false, 2, false, true));
}

#[test]
fn a_tap_behind_the_last_layer_does_not_hold_back_the_final_mix() {
    assert!(mix_follows_mlp(39, 40, false, false));
    assert!(!mix_follows_mlp(20, 40, false, true));
    assert!(!mix_follows_mlp(1, 40, true, false));
    assert!(mix_follows_mlp(40, 40, false, true));
}

#[test]
fn a_state_saved_in_the_first_part_keeps_the_pass_whole() {
    assert!(save_allows_cut(None, 1024));
    assert!(save_allows_cut(Some(1025), 1024));
    assert!(!save_allows_cut(Some(1024), 1024));
    assert!(!save_allows_cut(Some(16), 1024));
}

#[test]
fn the_later_part_numbers_its_tokens_from_its_own_first_sequence() {
    let mut out = [-1; 7];
    part_token_to_seq(&[0, 3, 7], &mut out);
    assert_eq!(out, [0, 0, 0, 1, 1, 1, 1]);
}

#[test]
fn a_part_reads_its_tokens_and_sequences_behind_the_earlier_part() {
    let at = |address: u64| DevicePtr::from_raw_u64(address);
    let whole = TargetStepPtrs {
        token_ids: at(0x1000),
        positions: at(0x2000),
        rope_positions: at(0x3000),
        slot_mapping: at(0x4000),
        seq_lens: at(0x5000),
        seq_lens_cb: at(0x6000),
        tok_to_seq: at(0x7000),
        q_start: at(0x8000),
        state_slots: at(0x9000),
        gdn_state_slots: at(0xa000),
        gdn_replay_lens: at(0xb000),
        gdn_rmap: at(0xc000),
        out_state_slots: at(0xd000),
    };
    let part = part_ptrs(&whole, 1536, 2, [at(1), at(2), at(3), at(4)]);
    assert_eq!(part.token_ids.as_u64(), 0x1000 + 1536 * 4);
    assert_eq!(part.positions.as_u64(), 0x2000 + 1536 * 4);
    assert_eq!(part.rope_positions.as_u64(), 0x3000 + 1536 * 4);
    assert_eq!(part.slot_mapping.as_u64(), 0x4000 + 1536 * 4);
    assert_eq!(part.state_slots.as_u64(), 0x9000 + 2 * 4);
    assert_eq!(part.gdn_state_slots.as_u64(), 0xa000 + 2 * 4);
    assert_eq!(
        [
            part.seq_lens,
            part.seq_lens_cb,
            part.tok_to_seq,
            part.q_start
        ]
        .map(DevicePtr::as_u64),
        [1, 2, 3, 4]
    );
    assert!(part.out_state_slots.is_null());
}

#[test]
fn a_part_states_its_own_query_length_and_stays_off_the_decode_kernels() {
    assert_eq!(part_max_q_len(1024, 512), 512);
    assert_eq!(part_max_q_len(1100, 588), 588);
    // Sequences of up to 20 tokens, the part holds only short ones.
    assert_eq!(part_max_q_len(20, 6), 9);
    assert_eq!(part_max_q_len(8, 8), 8);
    assert_eq!(part_max_q_len(8, 5), 8);
}

/// Every row buffer of a view has to be reached through the view's row window: a direct access
/// would make the later part of a two-part pass work on the first part's rows.
#[test]
fn layer_code_reaches_row_buffers_only_through_the_window() {
    let sources = [
        include_str!("hc.rs"),
        include_str!("moe.rs"),
        include_str!("moe_fp8.rs"),
        include_str!("ple.rs"),
        include_str!("ple_conv.rs"),
        include_str!("gdn.rs"),
        include_str!("qsa.rs"),
        include_str!("qsa_prefill.rs"),
        include_str!("row_stack.rs"),
        include_str!("tiered_kv.rs"),
        include_str!("dflash2_ctx_kv.rs"),
    ];
    let buffers = [
        "d_hidden",
        "d_residual",
        "d_hyper",
        "d_hc_normed",
        "d_hc_inj",
        "d_emb",
    ];
    for source in sources {
        let code = source
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"));
        for line in code {
            // The block table belongs to the view; `block_table()` applies the window to it.
            assert!(
                !line.contains("self.d_block_table"),
                "direct block table access: {line}"
            );
            for buffer in buffers {
                for holder in ["sc.", "scratch."] {
                    let access = format!("{holder}{buffer}");
                    let direct = line.match_indices(&access).any(|(i, _)| {
                        let next = line[i + access.len()..].chars().next();
                        !next.is_some_and(|c| c.is_alphanumeric() || c == '_')
                    });
                    assert!(!direct, "direct row buffer access: {line}");
                }
            }
        }
    }
}

/// The QSA indexer of one part gathers its top-K pages across the ranks while the all-reduce of the
/// other part is still open. Both have to come out exact.
#[test]
#[ignore = "requires two SM70 or SM75 cards"]
fn an_all_gather_in_the_attention_step_leaves_both_parts_exact() {
    const TOKENS: i32 = 1024;
    const CUT: i32 = 512;
    const HIDDEN: i32 = 2048;
    const LAYERS: usize = 8;
    const PAGES: usize = 4096;

    let sessions: Vec<Session> = (0..2).map(|dev| Session::new(dev).unwrap()).collect();
    let comms = Comm::create_local_p2p(&sessions).unwrap();
    std::thread::scope(|scope| {
        for (rank, (sess, comm)) in sessions.into_iter().zip(comms).enumerate() {
            scope.spawn(move || {
                sess.bind_thread().unwrap();
                let stream = sess.compute_stream();
                let elems = (TOKENS * HIDDEN) as usize;
                // 2^-k in rank 0 and twice that in rank 1: every sum of the pass stays exact.
                let start = if rank == 0 { 0x1400u16 } else { 0x1800 };
                let d_hidden = sess.alloc_buffer(elems * 2).unwrap();
                d_hidden
                    .copy_from_host_slice(&vec![start; elems], stream)
                    .unwrap();
                let own: Vec<i32> = (0..PAGES as i32).map(|i| i * 2 + rank as i32).collect();
                let d_own = sess.alloc_buffer(PAGES * 4).unwrap();
                d_own.copy_from_host_slice(&own, stream).unwrap();
                let d_all = sess.alloc_zeroed(2 * PAGES * 4, stream).unwrap();
                let mut all = vec![0i32; 2 * PAGES];
                let expected: Vec<i32> = (0..2)
                    .flat_map(|r| (0..PAGES as i32).map(move |i| i * 2 + r))
                    .collect();
                let mut pacer = LayerCancelPacer::new(None, TOKENS);
                let completed = run_two_part_layers(
                    &comm,
                    LAYERS,
                    &d_hidden,
                    HIDDEN,
                    CUT,
                    TOKENS,
                    &mut pacer,
                    stream,
                    None,
                    |_, _| {
                        onecat_ops::comm::all_gather(
                            &comm,
                            DevicePtr::from_buf(&d_own),
                            DeviceMutPtr::from_buf(&d_all),
                            PAGES,
                            OnecatDtype::ONECAT_DTYPE_INT32,
                            stream,
                        )?;
                        d_all.copy_to_host_slice(&mut all, stream)?;
                        onecat_ops::mem::stream_sync(stream)?;
                        assert_eq!(all, expected);
                        d_all.copy_from_host_slice(&vec![0i32; 2 * PAGES], stream)?;
                        Ok(())
                    },
                    |_, _| Ok(()),
                    |_, _, _| Ok(()),
                    |_, _| Ok(()),
                )
                .unwrap();
                assert!(completed);
                let mut out = vec![0u16; elems];
                d_hidden.copy_to_host_slice(&mut out, stream).unwrap();
                onecat_ops::mem::stream_sync(stream).unwrap();
                // (1 + 2) * 2^-10, doubled by each of the 2 * LAYERS - 1 all-reduces after the
                // first one: 96.
                let wrong = out.iter().filter(|&&bits| bits != 0x5600).count();
                assert_eq!(wrong, 0, "rank {rank}");
            });
        }
    });
}
