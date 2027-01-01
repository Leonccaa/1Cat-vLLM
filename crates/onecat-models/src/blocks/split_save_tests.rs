// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// How the recurrent steps of a pass are divided where it saves states.

use super::*;

fn saves(rows: &[i32]) -> Vec<StateSave> {
    let slot = |n: usize| SavedSlots {
        logical: (n, 100 + n),
        physical: (n, 100 + n),
    };
    let save = |(n, &rows)| StateSave {
        rows,
        slots: slot(n),
    };
    rows.iter().enumerate().map(save).collect()
}

/// Per part its tokens, its sequences and the number of the save behind it, then all query starts.
type Parts = (Vec<(Range<i32>, Range<usize>, Option<usize>)>, Vec<i32>);

fn parts(query_starts: &[i32], rows: &[i32], window: Range<i32>) -> Parts {
    let mut starts = Vec::new();
    let parts = parts_of(query_starts, &saves(rows), window, &mut starts);
    let number = |save: Option<SavedSlots>| save.map(|s| s.logical.0);
    let parts = parts.into_iter().map(|(t, s, save)| (t, s, number(save)));
    (parts.collect(), starts)
}

#[test]
fn a_part_holds_the_rest_of_a_sequence_and_the_beginning_of_another() {
    // Three sequences of 100, 200 and 50 tokens, the first one saved twice.
    let (parts, starts) = parts(&[0, 100, 300, 350], &[64, 96, 280], 0..350);
    assert_eq!(
        parts,
        [
            (0..64, 0..1, Some(0)),
            (64..96, 0..1, Some(1)),
            (96..280, 0..2, Some(2)),
            (280..350, 1..3, None)
        ]
    );
    assert_eq!(starts, [0, 64, 0, 32, 0, 4, 184, 0, 20, 70]);
}

#[test]
fn a_state_at_the_end_of_a_sequence_leaves_nothing_of_it_to_the_next_part() {
    let (parts, starts) = parts(&[0, 96, 200], &[96], 0..200);
    assert_eq!(parts, [(0..96, 0..1, Some(0)), (96..200, 1..2, None)]);
    assert_eq!(starts, [0, 96, 0, 104]);
}

#[test]
fn each_part_of_a_split_pass_makes_the_saves_inside_it_and_at_its_end() {
    let (queries, rows) = ([0, 300, 1024], [256, 512, 1008]);
    let (first, starts) = parts(&queries, &rows, 0..512);
    assert_eq!(first, [(0..256, 0..1, Some(0)), (256..512, 0..2, Some(1))]);
    assert_eq!(starts, [0, 256, 0, 44, 256]);
    // The sequence that goes on in the second half is the first one there.
    let (second, starts) = parts(&queries, &rows, 512..1024);
    assert_eq!(second, [(0..496, 0..1, Some(2)), (496..512, 0..1, None)]);
    assert_eq!(starts, [0, 496, 0, 16]);
}

#[test]
fn the_second_half_counts_its_sequences_from_the_first_one_in_it() {
    // It begins inside the second of four sequences and saves the third.
    let (parts, starts) = parts(&[0, 200, 600, 900, 1024], &[128, 896], 512..1024);
    assert_eq!(parts, [(0..384, 0..2, Some(1)), (384..512, 1..3, None)]);
    assert_eq!(starts, [0, 88, 384, 0, 4, 128]);
    // Here it begins with a sequence of its own.
    let (parts, starts) = self::parts(&[0, 200, 512, 1024], &[1008], 512..1024);
    assert_eq!(parts, [(0..496, 0..1, Some(0)), (496..512, 0..1, None)]);
    assert_eq!(starts, [0, 496, 0, 16]);
}

#[test]
fn a_window_without_a_state_to_save_runs_at_once() {
    assert_eq!(parts(&[0, 1024], &[256], 512..1024), (vec![], vec![]));
    assert_eq!(parts(&[0, 1024], &[], 0..1024), (vec![], vec![]));
}
