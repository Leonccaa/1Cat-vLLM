// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turn starts of chats behind one system prompt, and the passes a turn start costs a prompt.

use onecat_kv::{CheckpointTier, PagedKvPool};

use super::tests::{
    BLOCK, Chat, Client, EOS, first_turn, request, run_turn, scheduler, text, tokenizer,
};
use crate::request::{TurnStart, VisionImageInput};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};
use onecat_vision::RgbImage;

const SYSTEM: usize = 5000;

/// Runs a turn that starts after `start` tokens, the first one of a chat right behind `SYSTEM`, and
/// returns its cached tokens.
fn ask(sched: &mut ContinuousScheduler, id: &mut u64, prompt: &[i32], start: usize) -> usize {
    let turn = TurnStart {
        tokens: start,
        after_answer: start > SYSTEM,
    };
    run_turn(sched, id, prompt, Some(turn))
}

/// The rank of the state at the last block boundary of `prompt`, if it is kept.
fn rank_of_end(sched: &ContinuousScheduler, prompt: &[i32]) -> Option<CheckpointTier> {
    let (request, _rx) = request(0, prompt, &[], None);
    let end = (prompt.len() - 1) / BLOCK * BLOCK;
    let hash = sched.checkpoint_hash(&request, end).unwrap();
    let kept = sched.hybrid_cache.as_ref().unwrap().get(hash);
    kept.map(|entry| entry.tier)
}

/// The client of a chat rewrites its open turns (`true`) or repeats them.
type Rewrites = bool;

/// Chats of `clients` on one server with room for every state, their turns taken by turns. Each chat
/// has a history of its own. Returns per client, for every turn of its chats, the tokens taken from
/// the cache and what is kept at the end of the prompt.
fn served(clients: &[Rewrites]) -> Vec<Vec<(usize, Option<CheckpointTier>)>> {
    let (mut sched, mut id) = (scheduler(112), 0);
    let mut kept = vec![Vec::new(); clients.len()];
    for chat in 1..=3 {
        let seed = |rewrites: Rewrites| 1000 * chat + 100 * usize::from(rewrites);
        let mut histories: Vec<_> = clients.iter().map(|&c| text(seed(c), 4000)).collect();
        for turn in 0..3 {
            for (n, &rewrites) in clients.iter().enumerate() {
                let part = |p: usize, len| text(seed(rewrites) + 10 * turn + p, len);
                let history = &mut histories[n];
                let start = TurnStart {
                    tokens: history.len(),
                    after_answer: turn > 0,
                };
                let mut prompt = history.clone();
                if rewrites {
                    prompt.extend(part(1, 40));
                }
                prompt.extend(part(2, 100));
                let cached = run_turn(&mut sched, &mut id, &prompt, Some(start));
                kept[n].push((cached, rank_of_end(&sched, &prompt)));
                if rewrites {
                    history.extend(part(2, 100));
                } else {
                    *history = prompt;
                }
                history.extend(part(3, 500));
            }
        }
    }
    kept
}

#[test]
fn a_client_that_rewrites_and_one_that_repeats_do_not_change_each_other() {
    let alone = [served(&[true]).remove(0), served(&[false]).remove(0)];
    assert_eq!(served(&[true, false]), alone);
    let [rewriting, repeating] = alone;
    assert_eq!(served(&[false, true]), [repeating, rewriting]);
}

/// A turn of the chat `history` that it does not send back: the next prompt of the chat that starts
/// its turn behind it shows a client that rewrites.
fn leave_out_a_turn(sched: &mut ContinuousScheduler, history: &[i32]) {
    let prompt = [history, &text(50, 100)[..]].concat();
    passes(sched, &prompt, &[], Some(history.len()));
}

#[test]
fn a_chat_behind_a_shared_system_prompt_says_nothing_about_another_one() {
    let (mut sched, mut id) = (scheduler(32), 0);
    let system = text(99, SYSTEM);
    let first = [system.clone(), text(1, 3000)].concat();
    ask(&mut sched, &mut id, &first, SYSTEM);
    // Too short to be remembered: it ends in the block its open turn starts in.
    let short = [system, text(2, 5)].concat();
    ask(&mut sched, &mut id, &short, SYSTEM);
    let again = [short, text(3, 100)].concat();
    let start = again.len();
    ask(&mut sched, &mut id, &[again, text(4, 700)].concat(), start);
    assert_eq!(rank_of_end(&sched, &first), Some(CheckpointTier::Endpoint));
}

#[test]
fn clients_of_both_kinds_behind_one_system_prompt_are_told_apart() {
    let (mut sched, mut id) = (scheduler(32), 0);
    let mut rewritten = text(99, SYSTEM);
    let mut repeated = rewritten.clone();
    for turn in 0..5 {
        let part = |n: usize, len| text(100 * (turn + 1) + n, len);
        let start = rewritten.len();
        let prompt = [rewritten.clone(), part(1, 40), part(2, 700)].concat();
        let cached = ask(&mut sched, &mut id, &prompt, start);
        assert!(turn == 0 || start - cached <= 1200 + BLOCK, "turn {turn}");
        rewritten.extend([part(2, 700), part(3, 500)].concat());
        if turn > 0 {
            // `repeated` holds the prompt the other client sent last, and the answer to it.
            let last = &repeated[..repeated.len() - 500];
            assert_eq!(rank_of_end(&sched, last), Some(CheckpointTier::Endpoint));
        }

        let start = repeated.len();
        repeated.extend(part(4, 700));
        let cached = ask(&mut sched, &mut id, &repeated, start);
        assert!(turn == 0 || start - cached <= 500 + BLOCK, "turn {turn}");
        repeated.extend(part(5, 500));
    }
}

#[test]
fn single_questions_behind_the_same_system_prompt_resume_behind_it() {
    let (mut sched, mut id) = (scheduler(3), 0);
    let system = text(99, 20_000);
    let cached: Vec<usize> = (1..=10)
        .map(|n| {
            let prompt = [system.clone(), text(n, 5000)].concat();
            run_turn(&mut sched, &mut id, &prompt, Some(first_turn(system.len())))
        })
        .collect();
    // One of them may still have to compute it again, to show that the chats branch there.
    assert!(cached[4..].iter().all(|&n| n == 20_000), "{cached:?}");
}

/// A pool with room for every state, on a runner that saves them inside a pass.
fn roomy() -> ContinuousScheduler {
    scheduler(112).with_split_saves(usize::MAX)
}

/// The tokens of each pass that `prompt` takes.
fn passes(
    sched: &mut ContinuousScheduler,
    prompt: &[i32],
    pictures: &[VisionImageInput],
    turn_start: Option<usize>,
) -> Vec<i32> {
    let (request, _rx) = request(1, prompt, pictures, turn_start);
    sched.enqueue(request);
    let mut passes = Vec::new();
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        passes.push(step.input.num_tokens);
        sched.commit_step(&step, &vec![7; step.seqs.len()], &tokenizer());
    }
    passes
}

/// Prompts of the lengths `lens` that start together, their open turns 57 and 27 tokens long by
/// turns: the tokens that each pass takes of every one, in the order of `lens`, and the states saved.
fn passes_together(lens: &[usize], told: bool, max_rows: usize) -> (Vec<Vec<usize>>, usize) {
    let kv = PagedKvPool::new(65_536, BLOCK, true);
    let mut sched = ContinuousScheduler::new(kv, 64, 64, 4096, 262_144, true, 0, 0, vec![EOS])
        .with_hybrid_prefix_cache(64, 112)
        .with_split_saves(max_rows);
    let _receivers: Vec<_> = (0..lens.len())
        .map(|n| {
            let start = told.then_some(lens[n] - if n % 2 == 0 { 57 } else { 27 });
            let (request, rx) = request(n as u64, &text(n + 1, lens[n]), &[], start);
            sched.enqueue(request);
            rx
        })
        .collect();
    let (mut passes, mut saved) = (Vec::new(), 0);
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        let mut pass = vec![0; lens.len()];
        for seq in &step.seqs {
            pass[seq.seq_id as usize] = seq.chunk_tokens;
        }
        passes.push(pass);
        saved += step.pending_gdn_saves.len();
        sched.commit_step(&step, &vec![7; step.seqs.len()], &tokenizer());
    }
    (passes, saved)
}

/// Chats that start together: how many passes they take is up to their tokens alone, the states at the
/// turn starts and the ends of the prompts included, and none waits for a pass that is not its own.
#[test]
fn prompts_that_start_together_save_their_states_without_a_pass_of_their_own() {
    let eight = [1815, 2722, 3916, 5437, 5677, 5875, 6497, 7259];
    for lens in [
        &[17_000][..],
        &[17_000, 18_000],
        &[17_000, 18_000, 19_000],
        &eight,
    ] {
        let tokens: usize = lens.iter().sum();
        let (passes, saved) = passes_together(lens, true, usize::MAX);
        assert_eq!(passes.len(), tokens.div_ceil(4096), "{passes:?}");
        for (n, len) in lens.iter().enumerate() {
            // The shorter ones go first: a prompt is done in the pass that reaches its last token.
            let last = passes.iter().rposition(|pass| pass[n] > 0).unwrap();
            let before: usize = lens[..n].iter().sum();
            assert_eq!(last, (before + len - 1) / 4096, "prompt {n}: {passes:?}");
        }
        let (_, ends) = passes_together(lens, false, usize::MAX);
        assert_eq!(saved, ends + lens.len());
    }
}

/// Where a pass can only save close to its end, or not at all, prompts are cut as before.
#[test]
fn a_turn_start_costs_prompts_that_start_together_at_most_one_pass() {
    for max_rows in [0, 32] {
        for lens in [&[17_000, 18_000][..], &[17_000, 18_000, 19_000]] {
            let passes = |told| passes_together(lens, told, max_rows).0.len();
            assert!(passes(true) <= passes(false) + 1, "{max_rows} {lens:?}");
        }
    }
}

/// A question as the client wraps it, the delimiter behind it and the header of the answer.
fn open_turn(seed: usize) -> Vec<i32> {
    [text(seed, 40), vec![EOS], text(98, 5)].concat()
}

#[test]
fn another_answer_than_the_last_time_costs_the_next_turn_no_pass() {
    let mut sched = roomy();
    let first = text(1, 24_535);
    let mut follow_up = |answer: usize| {
        let prompt = [first.clone(), open_turn(2)].concat();
        passes(&mut sched, &prompt, &[], Some(first.len()));
        // Both answers begin alike: the prompts branch between the two turn starts.
        let shared = [first.clone(), text(3, 60)].concat();
        let history = [shared, text(answer, 126)].concat();
        let prompt = [history.clone(), open_turn(5)].concat();
        passes(&mut sched, &prompt, &[], Some(history.len()))
    };
    let (once, twice) = (follow_up(10), follow_up(11));
    assert_eq!((once.len(), twice.len()), (1, 1), "{once:?} {twice:?}");
}

#[test]
fn a_new_picture_is_read_in_the_same_passes_with_and_without_a_turn_start() {
    let picture = VisionImageInput::new(RgbImage::solid(16, 16, [0; 3]).unwrap(), 5, 36, 196);
    let prompt = [text(1, 36), vec![9; 196], text(2, 18)].concat();
    let read = |start| passes(&mut roomy(), &prompt, std::slice::from_ref(&picture), start);
    assert_eq!(read(Some(34)), read(None));
}

#[test]
fn a_system_prompt_close_to_the_turn_start_keeps_its_state() {
    // The shorter one also lies close to the start of the prompt.
    for system in [200, 5000] {
        let (mut sched, mut id) = (roomy(), 0);
        // Chats that this server sees for the first time in their second turn.
        let cached: Vec<usize> = (1..=3)
            .map(|chat| {
                let history = [text(99, system), text(chat, 150)].concat();
                let prompt = [history.clone(), open_turn(10 + chat)].concat();
                let turn = TurnStart {
                    tokens: history.len(),
                    after_answer: true,
                };
                run_turn(&mut sched, &mut id, &prompt, Some(turn))
            })
            .collect();
        assert_eq!(cached, [0, 0, system / BLOCK * BLOCK]);
    }
}

#[test]
fn no_follow_up_behind_a_shared_system_prompt_resumes_earlier_than_without_a_turn_start() {
    let pools = [(2, 3), (3, 3), (4, 3), (6, 3), (6, 8), (12, 8), (40, 32)];
    for (chats, slots) in pools {
        for client in [Client::Wraps, Client::Verbatim] {
            let [told, untold] = [true, false]
                .map(|told| behind_one_system_prompt(client, chats, slots, told, 6).concat());
            // Every later turn resumes at the system prompt or behind it: a finished turn has 600 tokens.
            for (n, &again) in told.iter().enumerate().skip(chats) {
                assert!(again <= n / chats * 600 + BLOCK, "{n} of {told:?}");
            }
            let worse: Vec<_> = (0..told.len()).filter(|&n| told[n] > untold[n]).collect();
            assert!(
                worse.is_empty(),
                "{chats} chats, {slots} slots: {worse:?} of {told:?}"
            );
        }
    }
}

#[test]
fn chats_with_the_same_system_prompt_keep_their_turn_starts() {
    // The state behind the system prompt has a slot beside those of the chats.
    for (chats, slots) in [(2, 3), (3, 4), (6, 8)] {
        for system in [600, 5000] {
            let (mut sched, mut id) = (scheduler(slots), 0);
            let mut open: Vec<Chat> = (1..=chats)
                .map(|c| Chat::behind_system_prompt(c, system))
                .collect();
            let mut again = Vec::new();
            for _ in 0..12 {
                for chat in &mut open {
                    again.push(chat.ask(&mut sched, &mut id, Client::Wraps, 3000, 100, true));
                }
            }
            assert!(
                again[3 * chats..].iter().all(|&n| n <= 600 + 2 * BLOCK),
                "{chats} chats, {slots} slots, system prompt {system}: {again:?}"
            );
        }
    }
}

#[test]
fn a_lost_state_behind_the_system_prompt_is_saved_again() {
    let (mut sched, mut id) = (scheduler(3), 0);
    let mut open: Vec<Chat> = (1..=6)
        .map(|c| Chat::behind_system_prompt(c, SYSTEM))
        .collect();
    let mut round = |sched: &mut ContinuousScheduler| -> Vec<usize> {
        open.iter_mut()
            .map(|chat| chat.ask(sched, &mut id, Client::Wraps, 700, 100, true))
            .collect()
    };
    round(&mut sched);
    round(&mut sched);
    // Longer chats of others take every slot.
    for other in 50..56 {
        passes(&mut sched, &text(other, 60_000), &[], None);
    }
    round(&mut sched);
    let again = round(&mut sched);
    assert!(again.iter().all(|&n| n < SYSTEM), "{again:?}");
}

/// Runs `turns` turns of `chats` chats behind one system prompt. Returns per turn and chat the
/// tokens of finished turns that were computed again, `told` where the open turn starts or not.
fn behind_one_system_prompt(
    client: Client,
    chats: usize,
    slots: usize,
    told: bool,
    turns: usize,
) -> Vec<Vec<usize>> {
    let (mut sched, mut id) = (scheduler(slots), 0);
    let mut open: Vec<Chat> = (1..=chats)
        .map(|c| Chat::behind_system_prompt(c, SYSTEM))
        .collect();
    (0..turns)
        .map(|_| {
            open.iter_mut()
                .map(|chat| chat.ask(&mut sched, &mut id, client, 700, 100, told))
                .collect()
        })
        .collect()
}

/// The passes of a turn that starts `gap` tokens behind the state its prompt resumes from and is
/// `question` tokens long, and the passes of the same prompt without a turn start.
fn passes_of_turn(
    pool: fn() -> ContinuousScheduler,
    rewrites: bool,
    gap: usize,
    question: usize,
) -> [Vec<i32>; 2] {
    let history = text(1, 4000);
    let prompt = [history.clone(), text(2, gap + question)].concat();
    [Some(4000 + gap), None].map(|start| {
        let mut sched = pool();
        // The last 16 tokens lie behind the state that is saved at the end.
        passes(&mut sched, &prompt[..4000 + BLOCK], &[], None);
        if rewrites {
            leave_out_a_turn(&mut sched, &prompt[..2000]);
        }
        passes(&mut sched, &prompt, &[], start)
    })
}

#[test]
fn a_turn_start_close_to_the_resumed_state_costs_no_pass() {
    let two_stages = || roomy().with_pp_stages(2);
    // The state at the end of a pass, on several stages, and inside a pass with the end behind it.
    for pool in [|| scheduler(112), two_stages, roomy] {
        for (rewrites, question) in [(false, 40), (false, 1000), (true, 1000)] {
            let [told, untold] = passes_of_turn(pool, rewrites, 240, question);
            assert_eq!(told, untold, "rewrites {rewrites}, question {question}");
        }
    }
    // A client that rewrites needs no state at the end of a short turn: a pass that can save one on
    // its way saves the start. Where that takes a pass, the end stays.
    assert_eq!(passes_of_turn(roomy, true, 240, 100)[0], [340]);
    let few_rows = || scheduler(112).with_split_saves(32);
    for pool in [|| scheduler(112), few_rows, two_stages] {
        let [told, untold] = passes_of_turn(pool, true, 240, 100);
        assert_eq!(told, untold);
    }
}

#[test]
fn a_runner_that_saves_states_behind_the_pass_keeps_a_close_turn_start() {
    let (mut sched, mut id) = (scheduler(112).with_tail_snapshots(true), 0);
    let history = [text(1, 4000), text(2, 240)].concat();
    let mut edit = |seed, len: usize| {
        let prompt = [&history[..len], &text(seed, 100)[..]].concat();
        ask(&mut sched, &mut id, &prompt, len)
    };
    assert_eq!(
        [edit(3, 4000), edit(4, 4240), edit(5, 4240)],
        [0, 4000, 4240]
    );
}

#[test]
fn a_turn_start_is_worth_a_pass_from_the_smallest_checkpoint_distance_on() {
    let saved = |gap: usize| {
        let mut sched = scheduler(112);
        let prompt = [text(1, 4000), text(2, gap + 1000)].concat();
        passes(&mut sched, &prompt[..4000 + BLOCK], &[], None);
        passes(&mut sched, &prompt, &[], Some(4000 + gap)).len()
    };
    assert_eq!((saved(255), saved(256)), (2, 3));
}

#[test]
fn a_turn_start_close_to_the_resumed_state_costs_no_pass_beside_another_prompt() {
    let steps = |start| {
        let mut sched = roomy();
        passes(&mut sched, &text(1, 4000 + BLOCK), &[], None);
        let prompt = [text(1, 4000), text(2, 340)].concat();
        leave_out_a_turn(&mut sched, &prompt[..2000]);
        let (first, _first) = request(1, &prompt, &[], start);
        let (other, _other) = request(2, &text(3, 340), &[], None);
        sched.enqueue(first);
        sched.enqueue(other);
        let mut rows = Vec::new();
        while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
            rows.push(step.input.num_tokens);
            sched.commit_step(&step, &vec![7; step.seqs.len()], &tokenizer());
        }
        rows
    };
    assert_eq!(steps(Some(4240)), steps(None));
}

#[test]
fn one_pass_saves_the_start_and_the_end_of_the_open_turn() {
    let prompt = text(1, 4009);
    assert_eq!(passes(&mut roomy(), &prompt, &[], Some(3008)), [4009]);
    // A runner that can only go back 1000 tokens cuts at the end and saves the start on its way there.
    let mut few_rows = scheduler(112).with_split_saves(1000);
    assert_eq!(passes(&mut few_rows, &prompt, &[], Some(3008)), [4000, 9]);
    let mut fewer_rows = scheduler(112).with_split_saves(991);
    assert_eq!(
        passes(&mut fewer_rows, &prompt, &[], Some(3008)),
        [3008, 1001]
    );
}
