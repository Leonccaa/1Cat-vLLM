// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Token ids of prompt text the engine has tokenized before.
//!
//! A chat client sends its whole conversation with every turn, so a 500K-token agent session costs one to
//! two seconds of tokenizing per turn for a few hundred new tokens. Special tokens cut a prompt into pieces
//! that every supported tokenizer encodes independently of each other, so the ids of a piece can be kept and
//! reused exactly. A piece is found by its full text, never by a hash alone. Pieces not seen before are
//! encoded on several threads when there is enough of them, long ones cut at starts of lines where the
//! tokenizer allows it: 100K tokens in one message take a thread a third of a second.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;
use parking_lot::Mutex;

use crate::tokenizer::OnecatTokenizer;

/// Text and ids kept per generation; two generations are alive at once.
const GENERATION_BYTES: usize = 256 << 20;
/// A thread is worth starting for this much unseen text, some 1 ms of work.
const THREAD_MIN_BYTES: usize = 1 << 10;
const MAX_THREADS: usize = 8;

type Pieces = HashMap<Arc<str>, Arc<[u32]>>;

#[derive(Default)]
struct Generations {
    young: Pieces,
    old: Pieces,
    young_bytes: usize,
}

impl Generations {
    fn get(&mut self, text: &str, limit: usize) -> Option<Arc<[u32]>> {
        if let Some(ids) = self.young.get(text) {
            return Some(Arc::clone(ids));
        }
        let (key, ids) = self.old.remove_entry(text)?;
        self.insert(key, Arc::clone(&ids), limit);
        Some(ids)
    }

    fn insert(&mut self, text: Arc<str>, ids: Arc<[u32]>, limit: usize) {
        let bytes = text.len() + ids.len() * 4 + 96;
        if bytes > limit {
            return;
        }
        if self.young_bytes + bytes > limit {
            self.old = std::mem::take(&mut self.young);
            self.young_bytes = 0;
        }
        if self.young.insert(text, ids).is_none() {
            self.young_bytes += bytes;
        }
    }
}

enum Piece<'a> {
    Special(u32),
    Text(&'a str),
}

pub struct PromptTokenCache {
    /// `None` when the tokenizer's pieces are not independent.
    specials: Option<Specials>,
    /// Whether a piece may be cut at the start of a line.
    lines: bool,
    kept: Mutex<Generations>,
    generation_bytes: usize,
}

impl PromptTokenCache {
    pub fn new(tokenizer: &OnecatTokenizer) -> Self {
        Self::with_limit(tokenizer, GENERATION_BYTES)
    }

    fn with_limit(tokenizer: &OnecatTokenizer, generation_bytes: usize) -> Self {
        let specials = tokenizer.independent_specials().map(Specials::new);
        Self {
            specials,
            lines: tokenizer.splits_at_lines(),
            kept: Mutex::new(Generations::default()),
            generation_bytes,
        }
    }

    /// The ids `tokenizer.encode_prompt(text)` gives, reusing those of pieces seen before.
    pub fn encode_prompt(&self, tokenizer: &OnecatTokenizer, text: &str) -> Result<Vec<u32>> {
        let Some(specials) = &self.specials else {
            return tokenizer.encode_prompt(text);
        };
        let pieces = split_at_specials(specials, text);
        let mut found: Vec<Option<Arc<[u32]>>> = vec![None; pieces.len()];
        {
            let mut kept = self.kept.lock();
            for (slot, piece) in found.iter_mut().zip(&pieces) {
                if let Piece::Text(t) = piece {
                    *slot = kept.get(t, self.generation_bytes);
                }
            }
        }
        let (at, missing): (Vec<usize>, Vec<&str>) = pieces
            .iter()
            .enumerate()
            .filter_map(|(i, p)| match p {
                Piece::Text(t) if found[i].is_none() => Some((i, *t)),
                _ => None,
            })
            .unzip();
        let fresh = encode_pieces(tokenizer, &missing, self.lines)?;
        let mut kept = self.kept.lock();
        for ((i, t), ids) in at.into_iter().zip(missing).zip(fresh) {
            kept.insert(Arc::from(t), Arc::clone(&ids), self.generation_bytes);
            found[i] = Some(ids);
        }
        drop(kept);

        let total = found.iter().map(|f| f.as_ref().map_or(1, |ids| ids.len()));
        let mut out = Vec::with_capacity(total.sum());
        for (piece, ids) in pieces.iter().zip(&found) {
            match (piece, ids) {
                (Piece::Special(id), _) => out.push(*id),
                (Piece::Text(_), Some(ids)) => out.extend_from_slice(ids),
                (Piece::Text(_), None) => unreachable!("every text piece was found or encoded"),
            }
        }
        Ok(out)
    }
}

/// Finds special tokens in text. Some vocabularies reserve thousands that all start with `<|`, so a place
/// is checked against what the candidates share, then looked up once per length they come in.
struct Specials {
    ids: HashMap<Box<[u8]>, u32>,
    by_first: Vec<Candidates>,
    /// The bytes they start with.
    firsts: Vec<u8>,
}

#[derive(Clone, Default)]
struct Candidates {
    shared: Vec<u8>,
    /// One bit per byte that can come second. Text is full of `<` and `[`, and few of them go on.
    seconds: [u64; 4],
    /// Longest first.
    lengths: Vec<usize>,
}

impl Specials {
    fn new(list: Vec<(String, u32)>) -> Self {
        let mut by_first = vec![Candidates::default(); 256];
        let mut ids = HashMap::with_capacity(list.len());
        for (text, id) in list {
            let bytes = text.into_bytes();
            let Some(&first) = bytes.first() else {
                continue;
            };
            let c = &mut by_first[first as usize];
            if c.lengths.is_empty() {
                c.shared.clone_from(&bytes);
            }
            let same = c.shared.iter().zip(&bytes).take_while(|(a, b)| a == b);
            let same = same.count();
            c.shared.truncate(same);
            if !c.lengths.contains(&bytes.len()) {
                c.lengths.push(bytes.len());
            }
            match bytes.get(1) {
                Some(&b) => c.seconds[usize::from(b >> 6)] |= 1 << (b & 63),
                None => c.seconds = [u64::MAX; 4],
            }
            ids.insert(bytes.into_boxed_slice(), id);
        }
        for c in &mut by_first {
            c.lengths.sort_unstable_by(|a, b| b.cmp(a));
        }
        let starts = |b: &u8| !by_first[usize::from(*b)].lengths.is_empty();
        let firsts = (0..=u8::MAX).filter(starts).collect();
        Self {
            ids,
            by_first,
            firsts,
        }
    }

    /// The next place at or after `from` where a special token may start.
    fn next_start(&self, bytes: &[u8], from: usize) -> Option<usize> {
        let rest = &bytes[from..];
        let ahead = match self.firsts[..] {
            [] => None,
            [a] => memchr::memchr(a, rest),
            [a, b] => memchr::memchr2(a, b, rest),
            [a, b, c] => memchr::memchr3(a, b, c, rest),
            _ => rest.iter().position(|b| self.firsts.contains(b)),
        };
        Some(from + ahead?)
    }

    /// The longest special token `rest` starts with: its length and id.
    fn at(&self, rest: &[u8]) -> Option<(usize, u32)> {
        let c = &self.by_first[*rest.first()? as usize];
        if let Some(&b) = rest.get(1)
            && c.seconds[usize::from(b >> 6)] >> (b & 63) & 1 == 0
        {
            return None;
        }
        if c.lengths.is_empty() || !rest.starts_with(&c.shared) {
            return None;
        }
        let hit = |&n: &usize| Some((n, *self.ids.get(rest.get(..n)?)?));
        c.lengths.iter().find_map(hit)
    }
}

fn split_at_specials<'a>(specials: &Specials, text: &'a str) -> Vec<Piece<'a>> {
    let bytes = text.as_bytes();
    let mut pieces = Vec::new();
    let (mut pos, mut start) = (0usize, 0usize);
    while let Some(at) = specials.next_start(bytes, pos) {
        pos = at;
        let Some((len, id)) = specials.at(&bytes[pos..]) else {
            pos += 1;
            continue;
        };
        if pos > start {
            pieces.push(Piece::Text(&text[start..pos]));
        }
        pieces.push(Piece::Special(id));
        pos += len;
        start = pos;
    }
    if start < text.len() {
        pieces.push(Piece::Text(&text[start..]));
    }
    pieces
}

/// Whether a line with something on it starts at `rest`, which stands behind a line break. A slash
/// right there may belong to what comes before the break, and blanks up to another break do.
fn starts_a_line(rest: &[u8]) -> bool {
    let blanks = rest
        .iter()
        .take_while(|b| matches!(b, b' ' | b'\t'))
        .count();
    let first = rest.get(blanks);
    first.is_some_and(|c| c.is_ascii_graphic() && (blanks > 0 || *c != b'/'))
}

/// The parts of `text` of at least `size` bytes, each but the first starting with a line.
fn parts_at_lines(text: &str, size: usize) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let bytes = rest.as_bytes();
        let end = (size.max(1)..bytes.len())
            .find(|&i| bytes[i - 1] == b'\n' && starts_a_line(&bytes[i..]));
        let (part, left) = rest.split_at(end.unwrap_or(rest.len()));
        rest = left;
        Some(part)
    })
}

fn encode_pieces(
    tokenizer: &OnecatTokenizer,
    missing: &[&str],
    lines: bool,
) -> Result<Vec<Arc<[u32]>>> {
    let bytes: usize = missing.iter().map(|t| t.len()).sum();
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(MAX_THREADS)
        .min(bytes / THREAD_MIN_BYTES);
    // Several parts a thread, because some take longer than others.
    let size = match (threads, lines) {
        (0 | 1, _) | (_, false) => usize::MAX,
        _ => (bytes / (threads * 3)).max(THREAD_MIN_BYTES / 2),
    };
    let parts: Vec<(usize, &str)> = missing
        .iter()
        .enumerate()
        .flat_map(|(i, t)| parts_at_lines(t, size).map(move |p| (i, p)))
        .collect();
    let threads = threads.min(parts.len());
    if threads < 2 {
        let one = |t: &&str| tokenizer.encode_prompt(t).map(Arc::<[u32]>::from);
        return missing.iter().map(one).collect();
    }
    let next = AtomicUsize::new(0);
    let done = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some((i, t)) = parts.get(k) else {
                            return Ok(done);
                        };
                        done.push((k, *i, tokenizer.encode_prompt(t)?));
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
            .collect::<Result<Vec<_>>>()
    })?;
    let mut done: Vec<_> = done.into_iter().flatten().collect();
    done.sort_unstable_by_key(|&(k, ..)| k);
    let mut all = vec![Vec::new(); missing.len()];
    for (_, i, ids) in done {
        if all[i].is_empty() {
            all[i] = ids;
        } else {
            all[i].extend(ids);
        }
    }
    Ok(all.into_iter().map(Arc::from).collect())
}

#[cfg(test)]
#[path = "prompt_token_cache_tests.rs"]
mod tests;
