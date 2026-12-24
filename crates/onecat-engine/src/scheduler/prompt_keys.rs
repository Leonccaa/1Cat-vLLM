// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The block keys of a prompt, hashed once.
//!
//! A block's key is a hash over every byte of the prompt up to its end: 2.6 ms for 400,000 tokens.
//! The scheduler asks for the keys of one request about a dozen times between its arrival and the
//! end of its answer, and for those of every waiting request each time it looks at the queue, in
//! the thread that drives the GPUs. So the last prompts stay here with their keys. One that was
//! seen before costs a comparison of its tokens, and an agent's next turn, which starts with
//! everything the last one had, the hash of what is new.

use std::cell::RefCell;

use onecat_kv::PrefixKey;

use super::vision_prefix::image_spans;
use crate::request::VisionImageInput;

/// Prompts kept, and their tokens together (64 MB).
const KEPT_PROMPTS: usize = 128;
const KEPT_TOKENS: usize = 16 << 20;

type Span = (usize, usize, u64);

struct Kept {
    tokens: Vec<i32>,
    spans: Vec<Span>,
    tenant: u64,
    with_next: bool,
    key: PrefixKey,
}

impl Kept {
    /// How many tokens from the start this prompt has in common with another.
    fn shared(&self, tokens: &[i32], spans: &[Span]) -> usize {
        let same = self.spans.iter().zip(spans).take_while(|(a, b)| a == b);
        let n = same.count();
        let others = self.spans[n..].iter().chain(&spans[n..]);
        let until = others.map(|s| s.0).min().unwrap_or(usize::MAX);
        common_len(&self.tokens, tokens).min(until)
    }
}

fn common_len(a: &[i32], b: &[i32]) -> usize {
    const STEP: usize = 1024;
    let same = a.chunks(STEP).zip(b.chunks(STEP));
    let at = same.take_while(|(x, y)| x == y).count() * STEP;
    let n = a.len().min(b.len());
    if at >= n {
        return n;
    }
    at + a[at..]
        .iter()
        .zip(&b[at..])
        .take_while(|(x, y)| x == y)
        .count()
}

/// Drops the prompts used longest ago until the rest is within `prompts` and `tokens`.
fn trim(kept: &mut Vec<Kept>, prompts: usize, tokens: usize) {
    let mut total = 0;
    let fits = kept.iter().take(prompts).take_while(|k| {
        total += k.tokens.len();
        total <= tokens
    });
    let n = fits.count().max(1);
    kept.truncate(n);
}

#[derive(Default)]
pub(super) struct PromptKeys {
    /// Last used first.
    kept: RefCell<Vec<Kept>>,
    #[cfg(test)]
    pub(super) hashed: std::cell::Cell<usize>,
}

impl PromptKeys {
    /// Calls `read` with the keys of all full blocks of `tokens`. `with_next`: a key also covers
    /// the token after its block, and the last block has one only if that token is there.
    pub(super) fn with<R>(
        &self,
        tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
        block_size: usize,
        with_next: bool,
        read: impl FnOnce(&[u64]) -> R,
    ) -> R {
        let blocks_of = |n: usize| {
            let n = n.saturating_sub(usize::from(with_next));
            n.checked_div(block_size).unwrap_or(0)
        };
        if blocks_of(tokens.len()) == 0 {
            return read(&[]);
        }
        let spans = image_spans(images);
        let kept = &mut *self.kept.borrow_mut();
        let mut best = (0, 0);
        for (i, k) in kept.iter().enumerate() {
            if (k.tenant, k.with_next) == (tenant, with_next) {
                let shared = k.shared(tokens, &spans);
                if shared > best.0 {
                    best = (shared, i);
                }
                if shared >= tokens.len() {
                    break;
                }
            }
        }
        let (shared, i) = best;
        let known = blocks_of(shared);
        // An earlier turn of the same conversation becomes the later one. A conversation that
        // only begins like another gets a copy of that beginning.
        let earlier = |k: &Kept| shared >= tokens.len() || shared * 2 > k.tokens.len();
        let mut k = if shared > 0 && earlier(&kept[i]) {
            kept.remove(i)
        } else {
            Kept {
                tokens: tokens[..shared].to_vec(),
                spans: Vec::new(),
                tenant,
                with_next,
                key: PrefixKey {
                    block_hashes: match kept.get(i) {
                        Some(k) => k.key.as_slice()[..known].to_vec(),
                        None => Vec::new(),
                    },
                },
            }
        };
        if shared < tokens.len() {
            k.tokens.truncate(shared);
            k.tokens.extend_from_slice(&tokens[shared..]);
            k.key.block_hashes.truncate(known);
            k.key.extend(tokens, &spans, block_size, tenant, with_next);
            k.spans = spans;
            #[cfg(test)]
            self.hashed.set(self.hashed.get() + k.key.len() - known);
        }
        kept.insert(0, k);
        trim(kept, KEPT_PROMPTS, KEPT_TOKENS);
        read(&kept[0].key.as_slice()[..blocks_of(tokens.len())])
    }
}

#[cfg(test)]
mod tests {
    use onecat_vision::RgbImage;

    use super::*;

    const BLOCK: usize = 4;

    fn fresh(tokens: &[i32], images: &[VisionImageInput], tenant: u64, next: bool) -> PrefixKey {
        let spans = image_spans(images);
        if next {
            PrefixKey::from_tokens_with_next(tokens, &spans, BLOCK, tenant)
        } else {
            PrefixKey::from_tokens_with_images_for_lora(tokens, &spans, BLOCK, tenant)
        }
    }

    #[test]
    fn gives_the_keys_a_hash_from_the_start_gives() {
        let keys = PromptKeys::default();
        let mut seed = 1u64;
        let mut below = |n: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as usize % n
        };
        // A few conversations that go on, are cut, forked and changed. Their few different tokens
        // and pictures make them share a lot.
        let mut talks: Vec<(Vec<i32>, Vec<VisionImageInput>)> = vec![Default::default(); 4];
        for _ in 0..4000 {
            let i = below(talks.len());
            match below(8) {
                0 => talks[i] = talks[below(4)].clone(),
                1 => {
                    let (tokens, images) = &mut talks[i];
                    tokens.truncate(below(tokens.len() + 1));
                    let n = tokens.len();
                    images.retain(|p| p.token_offset + p.num_vision_tokens <= n);
                }
                2 if !talks[i].0.is_empty() => {
                    let at = below(talks[i].0.len());
                    talks[i].0[at] = below(3) as i32;
                }
                3 => {
                    let picture = RgbImage::solid(32, 32, [0, 0, 0]).unwrap();
                    let (tokens, images) = &mut talks[i];
                    let (hash, n) = (below(2) as u64, 1 + below(6));
                    images.push(VisionImageInput::new(picture, hash, tokens.len(), n));
                    tokens.extend(vec![9; n]);
                }
                4 if !talks[i].1.is_empty() => {
                    let at = below(talks[i].1.len());
                    talks[i].1[at].content_hash = below(2) as u64;
                }
                _ => {
                    let n = below(12);
                    talks[i].0.extend((0..n).map(|_| below(3) as i32));
                }
            }
            let (tokens, images) = &talks[i];
            let end = if below(2) == 0 {
                tokens.len()
            } else {
                below(tokens.len() + 1)
            };
            let (tenant, next) = (below(2) as u64, below(2) == 0);
            let want = fresh(&tokens[..end], images, tenant, next);
            keys.with(&tokens[..end], images, tenant, BLOCK, next, |got| {
                assert_eq!(got, want.as_slice());
            });
        }
    }

    #[test]
    fn hashes_a_prompt_once_and_only_the_new_part_of_a_longer_one() {
        let keys = PromptKeys::default();
        let mut prompt: Vec<i32> = (0..100).collect();
        let hashed = |prompt: &[i32]| {
            let before = keys.hashed.get();
            keys.with(prompt, &[], 0, BLOCK, true, |_| ());
            keys.hashed.get() - before
        };
        assert_eq!(hashed(&prompt), 24);
        assert_eq!(hashed(&prompt), 0);
        assert_eq!(hashed(&prompt[..50]), 0);
        prompt.extend(0..8);
        assert_eq!(hashed(&prompt), 2);
        // Another conversation with the same beginning leaves the first one as it is.
        let other: Vec<i32> = (0..40).chain(200..300).collect();
        assert_eq!(hashed(&other), 34 - 9);
        assert_eq!(hashed(&prompt), 0);
    }

    #[test]
    fn keeps_the_last_prompts_up_to_its_limit() {
        let prompt = |n: usize| Kept {
            tokens: vec![0; n],
            spans: Vec::new(),
            tenant: 0,
            with_next: false,
            key: PrefixKey::default(),
        };
        let left = |sizes: &[usize]| {
            let mut kept: Vec<Kept> = sizes.iter().map(|&n| prompt(n)).collect();
            trim(&mut kept, 3, 100);
            kept.iter().map(|k| k.tokens.len()).collect::<Vec<_>>()
        };
        assert_eq!(left(&[60, 40, 1]), [60, 40]);
        assert_eq!(left(&[5, 6, 7, 8]), [5, 6, 7]);
        // The one in use stays whatever its size.
        assert_eq!(left(&[101, 1]), [101]);
    }
}
