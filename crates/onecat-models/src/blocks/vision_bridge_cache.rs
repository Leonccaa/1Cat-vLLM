// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Bounded LRU `VisionEmbedCache` for projected multimodal FP16 embeddings (0 unsafe).

use std::collections::HashMap;

/// Default maximum cached media entries in `VisionEmbedCache`.
pub const DEFAULT_VISION_CACHE_MAX_ENTRIES: usize = 64;

/// Default maximum host FP16 embedding memory budget in `VisionEmbedCache` (128 MiB).
pub const DEFAULT_VISION_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Canonical lookup key for a projected image or video embedding slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VisionCacheKey {
    pub content_hash: u64,
    pub grid_thw: [i32; 3],
}

#[derive(Debug, Clone)]
struct CachedVisionEmbed {
    embeds_fp16: Vec<u16>,
    last_used_tick: u64,
}

impl CachedVisionEmbed {
    #[inline]
    fn byte_len(&self) -> usize {
        self.embeds_fp16.len() * std::mem::size_of::<u16>()
    }
}

/// Bounded cross-prompt LRU cache for projected ViT FP16 embeddings keyed by `(content_hash, grid_thw)`.
///
/// Even when the system prompt changes (causing a KV RadixCache miss), matching images/videos hit
/// this cache and skip all ViT layers in `0 ms`, scattering cached FP16 embeddings directly into the
/// LLM hidden states.
#[derive(Debug, Clone)]
pub struct VisionEmbedCache {
    entries: HashMap<VisionCacheKey, CachedVisionEmbed>,
    max_entries: usize,
    max_bytes: usize,
    used_bytes: usize,
    tick: u64,
    hits: u64,
    misses: u64,
}

impl Default for VisionEmbedCache {
    fn default() -> Self {
        Self::new(
            DEFAULT_VISION_CACHE_MAX_ENTRIES,
            DEFAULT_VISION_CACHE_MAX_BYTES,
        )
    }
}

impl VisionEmbedCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            max_entries,
            max_bytes,
            used_bytes: 0,
            tick: 0,
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    pub fn cache_hits(&self) -> u64 {
        self.hits
    }

    #[inline]
    pub fn cache_misses(&self) -> u64 {
        self.misses
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[inline]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }

    /// Looks up a cached FP16 embedding slice, updating LRU recency and hit/miss counters.
    pub fn get(&mut self, key: VisionCacheKey) -> Option<&[u16]> {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used_tick = now;
            self.hits += 1;
            Some(entry.embeds_fp16.as_slice())
        } else {
            self.misses += 1;
            None
        }
    }

    /// Non-mutating lookup used after `get()` has already recorded recency and hit counts.
    #[inline]
    pub fn peek(&self, key: VisionCacheKey) -> Option<&[u16]> {
        self.entries.get(&key).map(|e| e.embeds_fp16.as_slice())
    }

    /// Inserts projected FP16 embeddings `[merged_tokens * hidden_size]` under `key`, evicting
    /// least-recently-used entries as needed to stay within `(max_entries, max_bytes)`.
    /// Returns `false` if the entry is invalid or larger than the total cache byte cap.
    pub fn insert(
        &mut self,
        key: VisionCacheKey,
        merged_tokens: usize,
        hidden_size: usize,
        embeds_fp16: Vec<u16>,
    ) -> bool {
        if key.content_hash == 0
            || merged_tokens == 0
            || hidden_size == 0
            || self.max_entries == 0
            || embeds_fp16.len() != merged_tokens.saturating_mul(hidden_size)
        {
            return false;
        }
        let bytes = embeds_fp16.len() * std::mem::size_of::<u16>();
        if bytes > self.max_bytes {
            return false;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(prev.byte_len());
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || self.used_bytes.saturating_add(bytes) > self.max_bytes)
        {
            let lru_key = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used_tick)
                .map(|(k, _)| *k);
            let Some(evict_k) = lru_key else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&evict_k) {
                self.used_bytes = self.used_bytes.saturating_sub(evicted.byte_len());
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.insert(
            key,
            CachedVisionEmbed {
                embeds_fp16,
                last_used_tick: self.tick,
            },
        );
        true
    }
}
