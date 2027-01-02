// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Chats against the scheduler of a three-slot state pool: how much of each prompt is computed again.

use onecat_kv::{CheckpointTier, PagedKvPool, SparseCheckpointPolicy};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::request::{
    CancellationToken, GenerateRequest, SamplingParams, TokenOutput, TurnStart, VisionImageInput,
};
use crate::scheduler::prefix::{
    AdmittedPrefixPlan, DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS, SharedCheckpoints,
};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

pub(in crate::scheduler) const BLOCK: usize = 16;

/// The token that ends a turn. It closes every history, as `<|user|>` of a GLM prompt does.
pub(in crate::scheduler) const EOS: i32 = 1;

pub(super) fn tokenizer() -> Tokenizer {
    let json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"t0":0,"t7":7},"unk_token":"t0"}}"#;
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

pub(super) fn scheduler(slots: usize) -> ContinuousScheduler {
    let kv = PagedKvPool::new(65_536, BLOCK, true);
    ContinuousScheduler::new(kv, 3, 4, 4096, 262_144, true, 0, 0, vec![EOS])
        .with_hybrid_prefix_cache(4, slots)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        )
}

pub(in crate::scheduler) fn text(seed: usize, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| (seed * 100_003 + i * 31 + 2) as i32)
        .collect()
}

/// Runs one request and returns its cached tokens.
fn run(
    sched: &mut ContinuousScheduler,
    id: &mut u64,
    prompt: &[i32],
    turn_start: Option<usize>,
) -> usize {
    run_with(sched, id, prompt, &[], turn_start)
}

pub(super) fn request(
    id: u64,
    prompt: &[i32],
    pictures: &[VisionImageInput],
    turn_start: Option<usize>,
) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let request = GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt.to_vec(),
        vision_images: pictures.to_vec(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: 1,
            turn_start: turn_start.map(|tokens| TurnStart {
                tokens,
                after_answer: true,
            }),
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    };
    (request, rx)
}

pub(super) fn run_with(
    sched: &mut ContinuousScheduler,
    id: &mut u64,
    prompt: &[i32],
    pictures: &[VisionImageInput],
    turn_start: Option<usize>,
) -> usize {
    *id += 1;
    let (request, mut rx) = request(*id, prompt, pictures, turn_start);
    sched.enqueue(request);
    drain(sched);
    cached_tokens(&mut rx)
}

/// The first turn of a chat behind a system prompt.
pub(in crate::scheduler) fn first_turn(system: usize) -> TurnStart {
    TurnStart {
        tokens: system,
        after_answer: false,
    }
}

pub(in crate::scheduler) fn run_turn(
    sched: &mut ContinuousScheduler,
    id: &mut u64,
    prompt: &[i32],
    turn: Option<TurnStart>,
) -> usize {
    *id += 1;
    let (mut request, mut rx) = request(*id, prompt, &[], None);
    request.sampling.turn_start = turn;
    sched.enqueue(request);
    drain(sched);
    cached_tokens(&mut rx)
}

/// Runs everything queued and returns the number of steps.
fn drain(sched: &mut ContinuousScheduler) -> usize {
    let tok = tokenizer();
    let mut steps = 0;
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        let sampled = vec![7i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, &tok);
        steps += 1;
    }
    steps
}

fn cached_tokens(rx: &mut mpsc::UnboundedReceiver<TokenOutput>) -> usize {
    let mut cached = 0;
    while let Ok(out) = rx.try_recv() {
        cached = out.cached_tokens;
    }
    cached
}

#[derive(Clone, Copy)]
pub(super) enum Client {
    /// The question is wrapped while it is open and plain in the history.
    Wraps,
    /// The history is this prompt, unchanged, and the answer.
    Verbatim,
}

pub(super) struct Chat {
    seed: usize,
    history: Vec<i32>,
    turn: usize,
    /// Whether the history ends with an answer, and not with the system prompt.
    after_answer: bool,
}

impl Chat {
    fn new(seed: usize, history: usize) -> Self {
        let mut history = text(seed, history);
        history.push(EOS);
        Self {
            seed,
            history,
            turn: 0,
            after_answer: true,
        }
    }

    pub(super) fn behind_system_prompt(seed: usize, system: usize) -> Self {
        Self {
            seed,
            history: text(99, system),
            turn: 0,
            after_answer: false,
        }
    }

    /// Sends the next turn and returns the tokens of finished turns that were computed again.
    fn next(
        &mut self,
        sched: &mut ContinuousScheduler,
        id: &mut u64,
        client: Client,
        question: usize,
        told: bool,
    ) -> usize {
        self.ask(sched, id, client, 40, question, told)
    }

    /// [`Self::next`] with `wrap` tokens around the question of a client that wraps it.
    pub(super) fn ask(
        &mut self,
        sched: &mut ContinuousScheduler,
        id: &mut u64,
        client: Client,
        wrap: usize,
        question: usize,
        told: bool,
    ) -> usize {
        self.turn += 1;
        let part = |n: usize, len| text(self.seed * 1000 + self.turn * 10 + n, len);
        let start = self.history.len();
        let mut prompt = self.history.clone();
        if matches!(client, Client::Wraps) {
            prompt.extend(part(1, wrap));
        }
        prompt.extend(part(2, question));
        let turn = TurnStart {
            tokens: start,
            after_answer: self.after_answer,
        };
        self.after_answer = true;
        let cached = run_turn(sched, id, &prompt, told.then_some(turn));
        if matches!(client, Client::Verbatim) {
            self.history = prompt;
        } else {
            self.history.extend(part(2, question));
        }
        self.history.extend(part(3, 499));
        self.history.push(EOS);
        start.saturating_sub(cached)
    }
}

/// Tokens computed again per request, round by round, after the first round. `host` is the number of
/// states the host tier holds.
fn rounds(client: Client, chats: usize, question: usize, told: bool, host: usize) -> Vec<usize> {
    let (mut sched, mut id) = (scheduler(3).with_l2_state_cache(host), 0);
    let mut open: Vec<Chat> = (1..=chats)
        .map(|c| Chat::new(c, 20_000 + 1000 * c))
        .collect();
    let mut again = Vec::new();
    for round in 0..5 {
        for chat in &mut open {
            let n = chat.next(&mut sched, &mut id, client, question, told);
            if round > 0 {
                again.push(n);
            }
        }
    }
    again
}

/// Requests that computed more finished turns again than the last one.
fn misses(again: &[usize], question: usize) -> usize {
    let last_turn = question + 500 + BLOCK;
    again.iter().filter(|&&n| n > last_turn).count()
}

#[test]
fn a_client_that_repeats_its_prompts_computes_only_the_answer_it_got() {
    for question in [60, 2000] {
        // Three chats fit three slots only if each takes the slot of its own checkpoint before.
        for chats in 1..=3 {
            let again = rounds(Client::Verbatim, chats, question, true, 0);
            // Its question was part of the prompt before: only the answer of 500 tokens is new.
            assert!(
                again.iter().all(|&n| n <= 500 + BLOCK),
                "{chats} chats: {again:?}"
            );
        }
    }
}

#[test]
fn a_client_that_rewrites_its_question_is_served_once_the_chat_is_known() {
    for question in [60, 2000] {
        // One chat from the second turn on; two after their second, three after their third, as
        // long as two turn starts and two ends do not fit three slots.
        for (chats, learning_rounds) in [(1, 0), (2, 1), (3, 2)] {
            let again = rounds(Client::Wraps, chats, question, true, 0);
            let later = &again[learning_rounds * chats..];
            assert_eq!(misses(later, question), 0, "{chats} chats: {again:?}");
        }
        // Without the turn start the end of a wrapped prompt is all there is.
        let again = rounds(Client::Wraps, 2, question, false, 0);
        assert_eq!(misses(&again, question), again.len(), "{again:?}");
    }
}

#[test]
fn with_a_host_tier_no_chat_computes_older_turns_again() {
    for client in [Client::Wraps, Client::Verbatim] {
        for question in [60, 2000] {
            for chats in 1..=3 {
                let again = rounds(client, chats, question, true, 13);
                assert_eq!(misses(&again, question), 0, "{chats} chats: {again:?}");
            }
        }
    }
}

#[test]
fn the_same_prompt_again_still_uses_its_end() {
    let (mut sched, mut id) = (scheduler(3), 0);
    let prompt = text(1, 23_009);
    assert_eq!(run(&mut sched, &mut id, &prompt, Some(20_000)), 0);
    assert_eq!(run(&mut sched, &mut id, &prompt, Some(20_000)), 23_008);
}

#[test]
fn an_edited_last_message_resumes_at_the_turn_start() {
    let (mut sched, mut id) = (scheduler(3), 0);
    let history = text(1, 20_005);
    let ask = |seed| [history.clone(), text(seed, 700)].concat();
    assert_eq!(run(&mut sched, &mut id, &ask(2), Some(20_005)), 0);
    assert_eq!(run(&mut sched, &mut id, &ask(3), Some(20_005)), 20_000);
    assert_eq!(run(&mut sched, &mut id, &ask(4), Some(20_005)), 20_000);
}

#[test]
fn a_tool_round_resumes_at_the_end_of_the_prompt_before_it() {
    let (mut sched, mut id) = (scheduler(3), 0);
    let mut prompt = text(1, 23_009);
    assert_eq!(run(&mut sched, &mut id, &prompt, Some(20_000)), 0);
    prompt.extend(text(2, 900));
    assert_eq!(run(&mut sched, &mut id, &prompt, Some(20_000)), 23_008);
    let next = [text(1, 20_000), text(3, 600)].concat();
    assert_eq!(run(&mut sched, &mut id, &next, Some(20_500)), 20_000);
}

/// Runs `chats` chats whose histories start with `history` tokens for `turns` turns. Returns the
/// tokens of finished turns that each request computed again, one list per turn.
fn turns(
    client: Client,
    chats: usize,
    history: usize,
    wrap: usize,
    question: usize,
    turns: usize,
) -> Vec<Vec<usize>> {
    let (mut sched, mut id) = (scheduler(3), 0);
    let mut open: Vec<Chat> = (1..=chats)
        .map(|c| Chat::new(c, history + 1000 * c))
        .collect();
    (0..turns)
        .map(|_| {
            open.iter_mut()
                .map(|chat| chat.ask(&mut sched, &mut id, client, wrap, question, true))
                .collect()
        })
        .collect()
}

#[test]
fn a_short_question_leaves_the_other_chats_their_checkpoints() {
    for (client, wrap, question) in [
        (Client::Verbatim, 0, 30),
        (Client::Verbatim, 0, 5),
        (Client::Wraps, 20, 10),
    ] {
        for chats in 1..=3 {
            let again = turns(client, chats, 20_000, wrap, question, 6);
            // The question and answer of the turn before, and what the block boundaries cost.
            let last_turn = question + 500 + 2 * BLOCK;
            assert!(
                again[1..].iter().flatten().all(|&n| n <= last_turn),
                "{chats} chats, question {question}: {again:?}"
            );
        }
    }
}

#[test]
fn a_document_longer_than_the_history_does_not_push_the_turn_start_out() {
    for (history, document) in [(500, 20_000), (7000, 40_000)] {
        // Where the first requests of several chats leave more checkpoints than there are slots,
        // the second ones still show how the client repeats its history.
        for (chats, learning_turns) in [(1, 1), (2, 2), (3, 2)] {
            let again = turns(Client::Wraps, chats, history, document, 100, 8);
            assert!(
                again[learning_turns..]
                    .iter()
                    .flatten()
                    .all(|&n| n <= 600 + 2 * BLOCK),
                "{chats} chats, document {document}: {again:?}"
            );
        }
    }
}

/// Tokens that each round of a tool loop computed again of the prompt before it, in the last of
/// `chats` chats that wrap their question in a document of 20 000 tokens.
fn tool_rounds(chats: usize) -> Vec<usize> {
    let (mut sched, mut id) = (scheduler(3), 0);
    let mut open: Vec<Chat> = (1..=chats).map(|c| Chat::new(c, 1000 * c)).collect();
    for _ in 0..3 {
        for chat in &mut open {
            chat.ask(&mut sched, &mut id, Client::Wraps, 20_000, 100, true);
        }
    }
    let history = &open[chats - 1].history;
    let mut prompt = [history.clone(), text(77_000, 20_000)].concat();
    run(&mut sched, &mut id, &prompt, Some(history.len()));
    (0..5)
        .map(|round| {
            let before = prompt.len();
            prompt.extend(text(77_001 + round, 700));
            let cached = run(&mut sched, &mut id, &prompt, Some(history.len()));
            before - cached.min(before)
        })
        .collect()
}

#[test]
fn a_tool_loop_does_not_compute_its_document_again() {
    for chats in 1..=2 {
        let again = tool_rounds(chats);
        assert!(
            again.iter().all(|&n| n <= BLOCK),
            "{chats} chats: {again:?}"
        );
    }
    // Three turn starts fill the pool: the first tool result shows that this turn is a loop.
    let again = tool_rounds(3);
    assert!(again[1..].iter().all(|&n| n <= BLOCK), "{again:?}");
}

#[test]
fn chats_that_ask_at_the_same_time_keep_their_turn_starts() {
    for (history, document) in [(20_000, 60), (20_000, 2000), (500, 20_000)] {
        for chats in 2..=3 {
            let mut sched = scheduler(3).with_pp_stages(3);
            let tok = tokenizer();
            let mut histories: Vec<Vec<i32>> =
                (1..=chats).map(|c| text(c, history + 1000 * c)).collect();
            let mut again = Vec::new();
            for turn in 0..8 {
                let mut receivers = Vec::new();
                for (i, history) in histories.iter_mut().enumerate() {
                    let part = |n: usize, len| text(1000 * (i + 1) + 10 * turn + n, len);
                    let prompt = [history.clone(), part(1, document), part(2, 100)].concat();
                    let (request, rx) =
                        request((10 * turn + i) as u64, &prompt, &[], Some(history.len()));
                    receivers.push((rx, history.len()));
                    sched.enqueue(request);
                    history.extend([part(2, 100), part(3, 500)].concat());
                }
                while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
                    sched.commit_step(&step, &vec![7i32; step.seqs.len()], &tok);
                }
                for (mut rx, start) in receivers {
                    let cached = rx.try_recv().unwrap().cached_tokens;
                    again.push(start.saturating_sub(cached));
                }
            }
            assert!(
                again[2 * chats..].iter().all(|&n| n <= 600 + 2 * BLOCK),
                "{chats} chats, history {history}, document {document}: {again:?}"
            );
        }
    }
}

#[test]
fn a_turn_start_and_the_end_beside_it_do_not_make_their_predecessor_a_fork() {
    for slots in [4, 32] {
        for document in [3000, 20_000] {
            let (mut sched, mut id) = (scheduler(slots), 0);
            let mut chat = Chat::new(1, 1500);
            for turn in 0..5 {
                chat.ask(&mut sched, &mut id, Client::Wraps, document, 100, true);
                let forks = sched.hybrid_cache.as_ref().unwrap().fork_count();
                assert_eq!(forks, 0, "{slots} slots, document {document}, turn {turn}");
            }
        }
    }
}

/// The system prompt the chats of the tests below share.
const SYSTEM: usize = 200;
const QUESTION: usize = 60;
/// Token budget of the acceptance run for what is computed a second time.
const MOST_AGAIN: usize = 9_000;

/// One long message: the system prompt, the document of the chat, then a question.
fn document_then_question(chat: usize, document: usize, question: usize) -> Vec<i32> {
    [
        text(9, SYSTEM),
        text(chat, document),
        text(chat * 100 + question, QUESTION),
    ]
    .concat()
}

/// Two chats ask about their document, then twice something else about it. Returns what each later
/// request computed again. With `together` both chats are queued at once.
fn inside(sched: &mut ContinuousScheduler, document: usize, together: bool) -> Vec<usize> {
    let mut id = 100;
    let mut again = Vec::new();
    for question in 1..=3 {
        let mut queued = Vec::new();
        for chat in 1..=2 {
            let prompt = document_then_question(chat, document, question);
            id += 1;
            let (mut request, rx) = request(id, &prompt, &[], None);
            request.sampling.turn_start = Some(first_turn(SYSTEM));
            sched.enqueue(request);
            queued.push(rx);
            if !together {
                drain(sched);
            }
        }
        drain(sched);
        for mut rx in queued {
            let cached = cached_tokens(&mut rx);
            if question > 1 {
                again.push((SYSTEM + document).saturating_sub(cached));
            }
        }
    }
    again
}

#[test]
fn another_question_at_the_end_of_a_long_message_resumes_near_it() {
    for document in [62_000, 200_000] {
        for together in [false, true] {
            let mut sched = scheduler(3).with_l2_state_cache(11);
            let again = inside(&mut sched, document, together);
            assert!(
                again.iter().all(|&n| n <= MOST_AGAIN),
                "{document} tokens, together {together}: {again:?}"
            );
        }
    }
}

#[test]
fn the_tail_checkpoint_gets_a_slot_when_the_pool_holds_only_prompt_ends() {
    let mut sched = scheduler(3).with_l2_state_cache(11);
    let mut id = 0;
    for chat in 3..=5 {
        run(&mut sched, &mut id, &text(chat, 3_000), None);
    }
    let again = inside(&mut sched, 62_000, false);
    assert!(again.iter().all(|&n| n <= MOST_AGAIN), "{again:?}");
}

#[test]
fn the_tail_checkpoint_lies_on_a_chunk_boundary() {
    for document in [30_000, 62_000, 200_000] {
        let steps = |host| {
            let mut sched = scheduler(3).with_l2_state_cache(host);
            let prompt = document_then_question(1, document, 1);
            let (request, _rx) = request(1, &prompt, &[], Some(SYSTEM));
            sched.enqueue(request);
            drain(&mut sched)
        };
        assert_eq!(steps(11), steps(0), "{document} tokens");
    }
}

#[test]
fn a_tail_checkpoint_is_planned_only_for_a_small_pool_with_a_host_tier() {
    let prompt = document_then_question(1, 62_000, 1);
    let targets = |slots, host| {
        let sched = scheduler(slots).with_l2_state_cache(host);
        let (targets, periodic, splits) =
            sched.plan_hybrid_checkpoints(prompt.len(), BLOCK, 0, &[]);
        let mut plan = AdmittedPrefixPlan {
            cached_tokens: 0,
            needs_gdn_reset: true,
            pending_gdn_restore: None,
            checkpoint_targets: targets,
            periodic_checkpoints: periodic,
            split_checkpoints: SharedCheckpoints::new(splits, None, &[]),
        };
        let before = plan.periodic_checkpoints.len();
        sched.plan_tail_checkpoint(&request(1, &prompt, &[], None).0, &mut plan);
        plan.periodic_checkpoints.len() - before
    };
    assert_eq!(targets(3, 11), 1);
    assert_eq!(targets(3, 0), 0);
    assert_eq!(targets(16, 11), 0);
}

#[test]
fn only_a_longer_prompt_of_the_same_turn_makes_it_a_tool_loop() {
    let (mut sched, mut id) = (scheduler(3), 0);
    let mut prompt = text(1, 23_009);
    // The same prompt twice before either is done, as the choices of `n > 1`, or a request that
    // waits for memory and is planned at every step.
    let mut twice = |sched: &mut ContinuousScheduler, prompt: &[i32]| {
        // A dropped receiver would abort its request.
        let _receivers: Vec<_> = (0..2)
            .map(|_| {
                id += 1;
                let (request, rx) = request(id, prompt, &[], Some(20_000));
                sched.enqueue(request);
                rx
            })
            .collect();
        drain(sched);
        assert_eq!(sched.seen_turns.turns.len(), 1);
        sched.seen_turns.turns[0].continued
    };
    assert!(!twice(&mut sched, &prompt));
    prompt.extend(text(2, 900));
    assert!(twice(&mut sched, &prompt));
}

/// A turn that crosses 8,192 tokens in one pass gives its end the rank of a periodic checkpoint.
/// Close behind the turn start of a client not known yet, it is still saved.
#[test]
fn an_end_of_periodic_rank_close_to_the_turn_start_is_saved() {
    let (mut sched, mut id) = (scheduler(3), 0);
    let mut prompt = text(1, 6000);
    run(&mut sched, &mut id, &prompt, None);
    prompt.extend(text(2, 3100));
    run(&mut sched, &mut id, &prompt, Some(9000));
    assert_eq!(run(&mut sched, &mut id, &prompt, Some(9000)), 9088);
}

/// Without a state at the turn start, the end of such a turn saves the whole prompt.
#[test]
fn an_end_of_periodic_rank_counts_the_history_that_is_not_kept_beside_it() {
    let (mut sched, mut id) = (scheduler(3), 0);
    let mut prompt = text(1, 6000);
    run(&mut sched, &mut id, &prompt, Some(5000));
    prompt.extend(text(2, 3000));
    run(&mut sched, &mut id, &prompt, Some(6500));
    let (request, _rx) = request(0, &prompt, &[], Some(6500));
    let end = sched.checkpoint_hash(&request, 8992).unwrap();
    let hc = sched.hybrid_cache.as_ref().unwrap();
    let entry = hc.get(end).unwrap();
    assert_eq!(entry.tier, CheckpointTier::Periodic);
    assert_eq!(entry.rebuild_tokens, 8992);
}

/// Every state slot is free or holds a checkpoint that nothing pins, and no sequence holds one.
fn assert_states_released(sched: &mut ContinuousScheduler, sequence_slots: usize) {
    assert_eq!(sched.free_gdn_slots.len(), sequence_slots);
    let hc = sched.hybrid_cache.as_mut().unwrap();
    let capacity = hc.gdn_slot_capacity();
    assert_eq!(hc.free_gdn_slots() + hc.len(), capacity);
    // A pinned checkpoint could not give its slot to another one.
    let allocated = std::iter::from_fn(|| hc.alloc_checkpoint_slot())
        .take(capacity + 1)
        .count();
    assert_eq!(allocated, capacity);
}

/// Aborts a long prefill after `steps` steps while another chat prefills beside it, with a state
/// pool that is already full of the turns of three chats.
#[test]
fn an_aborted_prefill_releases_its_states_and_leaves_the_others_running() {
    let tok = tokenizer();
    for steps in 1..=8 {
        let (mut sched, mut id) = (scheduler(3), 0);
        let sequence_slots = sched.free_gdn_slots.len();
        let mut open: Vec<Chat> = (1..=3).map(|c| Chat::new(c, 1000 * c)).collect();
        for _ in 0..2 {
            for chat in &mut open {
                chat.next(&mut sched, &mut id, Client::Wraps, 100, true);
            }
        }
        let history = open[0].history.clone();
        let prompt = [history.clone(), text(88_000, 30_000)].concat();
        let (aborted, mut aborted_rx) = request(100, &prompt, &[], Some(history.len()));
        let cancel = aborted.cancel.clone();
        let other = [open[1].history.clone(), text(88_001, 30_000)].concat();
        let (kept, mut kept_rx) = request(101, &other, &[], Some(open[1].history.len()));
        sched.enqueue(aborted);
        sched.enqueue(kept);
        for _ in 0..steps {
            if let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
                sched.commit_step(&step, &vec![7i32; step.seqs.len()], &tok);
            }
        }
        cancel.cancel();
        drain(&mut sched);
        assert!(kept_rx.try_recv().is_ok(), "after {steps} steps");
        while aborted_rx.try_recv().is_ok() {}
        // The aborted prompt again: it runs, from the turn start of its chat or behind it.
        let again = run(&mut sched, &mut id, &prompt, Some(history.len()));
        assert!(again < prompt.len(), "after {steps} steps: {again}");
        assert_states_released(&mut sched, sequence_slots);
    }
}

#[test]
fn a_resumed_request_does_not_make_its_turn_a_tool_loop() {
    let mut sched = scheduler(3);
    let tok = tokenizer();
    let prompt = text(1, 23_009);
    let (mut long, _rx) = request(1, &prompt, &[], Some(20_000));
    long.sampling.max_tokens = 64;
    sched.enqueue(long);
    while sched
        .running
        .first()
        .is_none_or(|s| s.generated_tokens.len() < 32)
    {
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            panic!("the request ended before it was preempted");
        };
        sched.commit_step(&step, &vec![7i32; step.seqs.len()], &tok);
    }
    sched.preempt_running_at(0);
    // Resumed, its prompt ends with the tokens of the answer it had got.
    drain(&mut sched);
    assert_eq!(sched.seen_turns.turns.len(), 1);
    assert!(!sched.seen_turns.turns[0].continued);
    assert_eq!(sched.seen_turns.turns[0].end.tokens, 23_008);
}

#[test]
fn the_end_of_a_tool_round_does_not_inherit_that_its_predecessor_is_superseded() {
    let (mut sched, mut id) = (scheduler(32), 0);
    let tok = tokenizer();
    let hash_at = |sched: &mut ContinuousScheduler, prompt: &[i32], tokens| {
        let (request, _rx) = request(0, prompt, &[], None);
        sched.checkpoint_hash(&request, tokens).unwrap()
    };
    let tier = |sched: &ContinuousScheduler, hash| {
        sched
            .hybrid_cache
            .as_ref()
            .unwrap()
            .get(hash)
            .map(|e| e.tier)
    };
    let first = [text(1, 20_000), text(2, 3009)].concat();
    run(&mut sched, &mut id, &first, Some(20_000));
    let first_end = hash_at(&mut sched, &first, 23_008);
    // A turn of this chat that it does not send back shows that its client rewrites; then the tool
    // round after the first one.
    let left_out = [text(1, 15_000), text(9, 100)].concat();
    run(&mut sched, &mut id, &left_out, Some(15_000));
    let prompt = [first.clone(), text(3, 10_000)].concat();
    let (round, _rx) = request(100, &prompt, &[], Some(20_000));
    sched.enqueue(round);
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("the round was not admitted");
    };
    sched.commit_step(&step, &vec![7i32; step.seqs.len()], &tok);
    // While it prefills, another continuation of the first round commits.
    sched
        .hybrid_cache
        .as_mut()
        .unwrap()
        .mark_parent_extended(first_end, 12_345);
    assert_eq!(tier(&sched, first_end), Some(CheckpointTier::Superseded));
    drain(&mut sched);
    let end = hash_at(&mut sched, &prompt, 33_008);
    assert_eq!(tier(&sched, end), Some(CheckpointTier::Periodic));
}

/// The spare checkpoint before an edited suffix goes with the turn start: each serves its own edit.
#[test]
fn the_spare_checkpoint_of_a_long_window_and_the_turn_start_are_both_kept() {
    let mut first = text(1, 131_078);
    first[131_075] = EOS;
    for (shared, cached) in [(100_000, 100_000), (131_062, 131_056)] {
        let mut sched = scheduler(8).with_tail_snapshots(true);
        let mut id = 0;
        assert_eq!(run(&mut sched, &mut id, &first, Some(100_000)), 0);
        let next = [&first[..shared], &text(2, 65_546)[..]].concat();
        assert_eq!(run(&mut sched, &mut id, &next, Some(100_000)), cached);
    }
}
