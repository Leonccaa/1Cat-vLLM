// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turn starts of chats with pictures.

use super::tests::{BLOCK, run_with, scheduler, text};
use crate::request::VisionImageInput;
use onecat_vision::RgbImage;

/// Tokens of one picture: the same for every picture, as in a real prompt.
const PICTURE: usize = 700;

/// The picture `hash` at `at` of a prompt.
fn picture(hash: u64, at: usize) -> VisionImageInput {
    VisionImageInput::new(RgbImage::solid(16, 16, [0; 3]).unwrap(), hash, at, PICTURE)
}

#[test]
fn pictures_leave_three_chats_their_turn_starts() {
    let (mut sched, mut id) = (scheduler(3), 0);
    let mut histories: Vec<Vec<i32>> = (1..=3).map(|c| text(c, 20_000 + 1000 * c)).collect();
    for turn in 0..6 {
        for (chat, history) in histories.iter_mut().enumerate() {
            let part = |n: usize, len| text(1000 * (chat + 1) + 10 * turn + n, len);
            let start = history.len();
            let open = [vec![9; PICTURE], part(1, 60)].concat();
            let shown = picture((100 * chat + turn) as u64, start);
            let prompt = [history.clone(), open].concat();
            let cached = run_with(&mut sched, &mut id, &prompt, &[shown], Some(start));
            // The client keeps the question and the answer, but not the picture.
            history.extend([part(1, 60), part(2, 500)].concat());
            assert!(
                turn < 2 || start - cached <= 560 + BLOCK,
                "turn {turn}: {cached} of {start}"
            );
        }
    }
    assert_eq!(sched.hybrid_cache.as_ref().unwrap().fork_count(), 0);
}

#[test]
fn another_question_about_a_picture_resumes_behind_it() {
    let (mut sched, mut id) = (scheduler(32), 0);
    let shown = picture(5, 3000);
    let ask = |seed| [text(1, 3000), vec![9; PICTURE], text(seed, 700)].concat();
    let behind = (3000 + PICTURE) / BLOCK * BLOCK;
    let pictures = std::slice::from_ref(&shown);
    assert_eq!(run_with(&mut sched, &mut id, &ask(2), pictures, None), 0);
    assert_eq!(
        run_with(&mut sched, &mut id, &ask(3), pictures, None),
        behind
    );
    // The two cuts at the picture, stored once, and the end of each prompt.
    assert_eq!(sched.hybrid_cache.as_ref().unwrap().len(), 4);
}

/// A picture at token 3000, the `text(50, 40)` every question about it starts with, and a question.
/// Its end lies within a block: the cuts are the boundaries before and behind it.
fn about_picture(question: usize) -> Vec<i32> {
    let shared = [text(1, 3000), vec![9; PICTURE], text(50, 40)];
    [shared.concat(), text(question, 700)].concat()
}

const BEFORE_PICTURE_END: usize = (3000 + PICTURE) / BLOCK * BLOCK;
const BEHIND_PICTURE_END: usize = BEFORE_PICTURE_END + BLOCK;

/// Asks twice about the picture and returns the states kept after the first question and the cached
/// tokens of the second.
fn ask_twice_about_picture(slots: usize, turn_start: Option<usize>) -> (usize, usize) {
    let (mut sched, mut id) = (scheduler(slots), 0);
    let pictures = [picture(5, 3000)];
    run_with(
        &mut sched,
        &mut id,
        &about_picture(2),
        &pictures,
        turn_start,
    );
    let kept = sched.hybrid_cache.as_ref().unwrap().len();
    let cached = run_with(
        &mut sched,
        &mut id,
        &about_picture(3),
        &pictures,
        turn_start,
    );
    (kept, cached)
}

#[test]
fn a_prompt_is_cut_before_and_behind_the_end_of_a_picture() {
    // Both cuts and the end of the prompt, and in a large pool the turn start. A small pool without
    // a turn start cuts in the same places.
    for (slots, turn_start, states) in [(32, None, 3), (32, Some(3000), 4), (3, None, 3)] {
        assert_eq!(
            ask_twice_about_picture(slots, turn_start),
            (states, BEHIND_PICTURE_END),
            "{slots} slots, turn start {turn_start:?}"
        );
    }
}

#[test]
fn a_small_pool_with_a_turn_start_keeps_no_state_at_a_picture() {
    // The turn start before the picture and the end of the prompt.
    assert_eq!(
        ask_twice_about_picture(3, Some(3000)),
        (2, 3000 / BLOCK * BLOCK)
    );
    // Behind a short turn start the picture saves far more: the cut before its end stays, alone.
    // The state at the turn start stays beside it only if it saves a checkpoint distance itself.
    for (turn_start, states) in [(300, 3), (100, 2)] {
        assert_eq!(
            ask_twice_about_picture(3, Some(turn_start)),
            (states, BEFORE_PICTURE_END)
        );
    }
}

/// Runs `chats` chats of clients that wrap the open question. Each question of the first
/// `with_picture` turns holds a picture, or as many tokens of text if it is not `shown`. Returns the
/// finished tokens computed again per request, round by round, after the first round.
fn picture_rounds(chats: usize, with_picture: usize, shown: bool, host: usize) -> Vec<usize> {
    let (mut sched, mut id) = (scheduler(3).with_l2_state_cache(host), 0);
    let mut open: Vec<_> = (1..=chats)
        .map(|c| (c, text(c, 20_000 + 1000 * c), Vec::new()))
        .collect();
    let mut again = Vec::new();
    for round in 0..6 {
        for (chat, history, pictures) in &mut open {
            let part = |n: usize, len| text(*chat * 1000 + round * 10 + n, len);
            let start = history.len();
            let hash = (*chat * 100 + round) as u64;
            let tokens = match round < with_picture {
                true if shown => vec![9; PICTURE],
                true => part(4, PICTURE),
                false => Vec::new(),
            };
            let prompt = [history.clone(), part(1, 40), tokens.clone(), part(2, 60)].concat();
            let mut sent = pictures.clone();
            if shown && round < with_picture {
                sent.push(picture(hash, start + 40));
                pictures.push(picture(hash, start));
            }
            let cached = run_with(&mut sched, &mut id, &prompt, &sent, Some(start));
            history.extend([tokens, part(2, 60), part(3, 500)].concat());
            if round > 0 {
                again.push(start.saturating_sub(cached));
            }
        }
    }
    again
}

#[test]
fn pictures_cost_a_chat_none_of_its_finished_turns() {
    for host in [0, 13] {
        for chats in 1..=3 {
            for with_picture in [1, 6] {
                // Text of the same length: what a longer question costs is not the picture's doing.
                let text = picture_rounds(chats, with_picture, false, host);
                let again = picture_rounds(chats, with_picture, true, host);
                assert_eq!(again, text, "{chats} chats, host {host}");
            }
        }
    }
}

#[test]
fn another_question_about_the_picture_of_a_new_chat_resumes_behind_it() {
    let (mut sched, mut id) = (scheduler(3), 0);
    let ask = |question| [text(1, 100), vec![9; PICTURE], text(question, 300)].concat();
    let pictures = [picture(1, 100)];
    for (question, cached) in [(2, 0), (3, 800), (4, 800)] {
        let got = run_with(&mut sched, &mut id, &ask(question), &pictures, Some(100));
        assert_eq!(got, cached);
    }
}

#[test]
fn another_picture_at_the_same_place_is_no_hit() {
    // Slots for every checkpoint: this is about which ones match, not about which ones stay.
    let (mut sched, mut id) = (scheduler(32), 0);
    // Text, two pictures with text between them, an answer: the same tokens in every prompt.
    let (first, second) = (5000, 5000 + PICTURE + 900);
    let gap = |seed, len| text(seed, len);
    let history = [
        gap(1, 5000),
        vec![9; PICTURE],
        gap(2, 900),
        vec![9; PICTURE],
        gap(3, 800),
    ];
    let history = history.concat();
    let start = history.len();
    let mut ask = |a, b, question| {
        let prompt = [history.clone(), text(question, 100)].concat();
        let pictures = [picture(a, first), picture(b, second)];
        run_with(&mut sched, &mut id, &prompt, &pictures, Some(start))
    };
    assert_eq!(ask(1, 2, 11), 0);
    assert_eq!(ask(1, 2, 12), start / BLOCK * BLOCK);
    // Another second picture: nothing from its first token on is reused.
    let cached = ask(1, 3, 12);
    assert!(cached <= second, "{cached}");
    assert!(ask(4, 2, 12) <= first);
    // The pictures swapped.
    assert!(ask(2, 1, 12) <= first);
    assert_eq!(ask(1, 2, 13), start / BLOCK * BLOCK);
}
