// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Per-worker slot state, authoritative radix digest, LoRA prefix match & RAII guard.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::router::{
    HASH_KIND_TOKEN_CHAIN, RadixDigestResponse, WorkerAdminInfo, WorkerTelemetry, lock_write,
};
use crate::router_hash::{PrefixTrie, RoutingRequestPlan, hash_token_blocks_aligned};

const DEFAULT_TRIE_MAX_NODES: usize = 8192;

#[derive(Default)]
struct AuthoritativeDigest {
    active: bool,
    worker_id: String,
    block_size: usize,
    hash_kind: String,
    l1_blocks: usize,
    l2_blocks: usize,
    hot_hashes: HashSet<u64>,
    uses_shifted_mtp_prefix: bool,
    lora_prefix_seeds: HashMap<String, u64>,
}

/// Per-worker runtime state: prefix trie, authoritative radix digest, KV telemetry, load & health.
pub struct WorkerSlot {
    pub url: String,
    expected_hash_kind: &'static str,
    pub(super) in_flight: AtomicUsize,
    pub(super) healthy: AtomicBool,
    pub(super) draining: AtomicBool,
    pub(super) consecutive_failures: AtomicU32,
    pub(super) total_routed: AtomicU64,
    pub(super) prefix_hits: AtomicU64,
    digest_updates: AtomicU64,
    kv_usage_bits: AtomicU64,
    waiting_requests: AtomicUsize,
    running_requests: AtomicUsize,
    trie: Mutex<PrefixTrie>,
    digest: Mutex<AuthoritativeDigest>,
}

impl WorkerSlot {
    pub(super) fn new(url: String, expected_hash_kind: &'static str) -> Self {
        Self {
            url: url.trim_end_matches('/').to_string(),
            expected_hash_kind,
            in_flight: AtomicUsize::new(0),
            healthy: AtomicBool::new(true),
            draining: AtomicBool::new(false),
            consecutive_failures: AtomicU32::new(0),
            total_routed: AtomicU64::new(0),
            prefix_hits: AtomicU64::new(0),
            digest_updates: AtomicU64::new(0),
            kv_usage_bits: AtomicU64::new(0.0_f64.to_bits()),
            waiting_requests: AtomicUsize::new(0),
            running_requests: AtomicUsize::new(0),
            trie: Mutex::new(PrefixTrie::new(DEFAULT_TRIE_MAX_NODES)),
            digest: Mutex::new(AuthoritativeDigest::default()),
        }
    }

    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::SeqCst)
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::SeqCst)
    }

    pub fn kv_usage_ratio(&self) -> f64 {
        f64::from_bits(self.kv_usage_bits.load(Ordering::Acquire))
    }

    pub fn waiting_requests(&self) -> usize {
        self.waiting_requests.load(Ordering::Acquire)
    }

    pub fn running_requests(&self) -> usize {
        self.running_requests.load(Ordering::Acquire)
    }

    pub fn effective_load(&self) -> usize {
        self.in_flight()
            .max(self.running_requests())
            .saturating_add(self.waiting_requests())
    }

    pub fn update_telemetry(&self, telemetry: WorkerTelemetry) {
        let kv = if telemetry.kv_usage_ratio.is_finite() {
            telemetry.kv_usage_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.kv_usage_bits.store(kv.to_bits(), Ordering::Release);
        self.waiting_requests
            .store(telemetry.waiting_requests, Ordering::Release);
        self.running_requests
            .store(telemetry.running_requests, Ordering::Release);
    }

    pub fn total_routed(&self) -> u64 {
        self.total_routed.load(Ordering::Relaxed)
    }

    pub fn prefix_hits(&self) -> u64 {
        self.prefix_hits.load(Ordering::Relaxed)
    }

    pub fn digest_updates(&self) -> u64 {
        self.digest_updates.load(Ordering::Acquire)
    }

    pub fn has_authoritative_digest(&self) -> bool {
        self.digest.lock().map(|d| d.active).unwrap_or(false)
    }

    pub fn l1_blocks(&self) -> usize {
        self.digest.lock().map(|d| d.l1_blocks).unwrap_or(0)
    }

    pub fn l2_blocks(&self) -> usize {
        self.digest.lock().map(|d| d.l2_blocks).unwrap_or(0)
    }

    pub fn radix_blocks(&self) -> usize {
        self.l1_blocks().saturating_add(self.l2_blocks())
    }

    pub fn admin_info(&self) -> WorkerAdminInfo {
        WorkerAdminInfo {
            url: self.url.clone(),
            healthy: self.is_healthy(),
            inflight: self.in_flight(),
            kv_usage_ratio: self.kv_usage_ratio(),
            waiting_requests: self.waiting_requests(),
            running_requests: self.running_requests(),
            radix_blocks: self.radix_blocks(),
            total_requests: self.total_routed(),
            prefix_hits: self.prefix_hits(),
            draining: self.is_draining(),
        }
    }

    pub fn digest_snapshot(&self) -> RadixDigestResponse {
        let Ok(d) = self.digest.lock() else {
            return RadixDigestResponse {
                worker_id: self.url.clone(),
                hash_kind: self.expected_hash_kind.to_string(),
                ..RadixDigestResponse::default()
            };
        };
        let mut hashes: Vec<u64> = d.hot_hashes.iter().copied().collect();
        hashes.sort_unstable();
        RadixDigestResponse {
            worker_id: if d.worker_id.is_empty() {
                self.url.clone()
            } else {
                d.worker_id.clone()
            },
            block_size: d.block_size,
            hash_kind: if d.hash_kind.is_empty() {
                self.expected_hash_kind.to_string()
            } else {
                d.hash_kind.clone()
            },
            l1_blocks: d.l1_blocks,
            l2_blocks: d.l2_blocks,
            hot_hashes: hashes,
            uses_shifted_mtp_prefix: d.uses_shifted_mtp_prefix,
            lora_prefix_seeds: d.lora_prefix_seeds.clone(),
        }
    }

    pub fn apply_radix_digest(&self, resp: RadixDigestResponse) {
        let domain_matches = resp.hash_kind == self.expected_hash_kind;
        if let Ok(mut d) = self.digest.lock() {
            d.worker_id = resp.worker_id;
            d.block_size = resp.block_size;
            d.hash_kind = resp.hash_kind;
            d.l1_blocks = resp.l1_blocks;
            d.l2_blocks = resp.l2_blocks;
            d.uses_shifted_mtp_prefix = resp.uses_shifted_mtp_prefix;
            d.lora_prefix_seeds = resp.lora_prefix_seeds;
            if domain_matches {
                d.hot_hashes = resp.hot_hashes.into_iter().collect();
                d.active = true;
            }
        }
        if domain_matches && let Ok(mut t) = self.trie.lock() {
            t.clear();
        }
        self.digest_updates.fetch_add(1, Ordering::Release);
    }

    pub(super) fn lora_seed_for(&self, model: Option<&str>) -> u64 {
        let Some(name) = model else {
            return 0;
        };
        self.digest
            .lock()
            .ok()
            .and_then(|d| d.lora_prefix_seeds.get(name).copied())
            .unwrap_or(0)
    }

    pub(super) fn prefix_match_plan(
        &self,
        chunks: &[u64],
        tokens: Option<&[i32]>,
        model: Option<&str>,
        block_size: usize,
        uses_shifted_mtp: bool,
    ) -> (usize, usize) {
        let lora_seed = self.lora_seed_for(model);
        let owned_lora_chunks;
        let active_chunks = if lora_seed != 0
            && let Some(toks) = tokens
        {
            owned_lora_chunks =
                hash_token_blocks_aligned(toks, block_size, uses_shifted_mtp, lora_seed);
            owned_lora_chunks.as_slice()
        } else {
            chunks
        };
        (self.prefix_match(active_chunks), active_chunks.len())
    }

    fn prefix_match(&self, chunks: &[u64]) -> usize {
        if chunks.is_empty() {
            return 0;
        }
        if let Ok(d) = self.digest.lock()
            && d.active
        {
            if self.expected_hash_kind == HASH_KIND_TOKEN_CHAIN {
                return chunks
                    .iter()
                    .rposition(|h| d.hot_hashes.contains(h))
                    .map_or(0, |idx| idx + 1);
            }
            return chunks.iter().filter(|h| d.hot_hashes.contains(h)).count();
        }
        self.trie
            .lock()
            .map(|t| t.longest_prefix_match(chunks))
            .unwrap_or(0)
    }

    pub(super) fn record_prefix(&self, chunks: &[u64]) {
        const MAX_AUTHORITATIVE_HOT_HASHES: usize = 16_384;
        if chunks.is_empty() {
            return;
        }
        if let Ok(mut d) = self.digest.lock()
            && d.active
        {
            for &h in chunks {
                if d.hot_hashes.len() >= MAX_AUTHORITATIVE_HOT_HASHES {
                    break;
                }
                d.hot_hashes.insert(h);
            }
            return;
        }
        if let Ok(mut t) = self.trie.lock() {
            t.insert(chunks);
        }
    }
}

/// RAII guard holding a worker's `in_flight` count until the proxied stream completes or drops.
pub struct WorkerInflightGuard {
    pub(super) worker: Arc<WorkerSlot>,
    pub(super) pool: Arc<RwLock<Vec<Arc<WorkerSlot>>>>,
}

impl WorkerInflightGuard {
    pub fn worker_url(&self) -> &str {
        &self.worker.url
    }

    pub fn worker_slot(&self) -> &Arc<WorkerSlot> {
        &self.worker
    }
}

impl Drop for WorkerInflightGuard {
    fn drop(&mut self) {
        let prev = self.worker.in_flight.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 && self.worker.draining.load(Ordering::SeqCst) {
            let mut pool = lock_write(&self.pool);
            pool.retain(|w| {
                !Arc::ptr_eq(w, &self.worker)
                    || !w.draining.load(Ordering::SeqCst)
                    || w.in_flight.load(Ordering::SeqCst) > 0
            });
        }
    }
}

/// Result of prefix-aware worker selection.
pub struct SelectedWorker {
    pub index: usize,
    pub matched_chunks: usize,
    pub match_ratio: f64,
    pub guard: WorkerInflightGuard,
}

impl SelectedWorker {
    pub fn commit_prefix(&self, chunks: &[u64]) {
        self.guard.worker.record_prefix(chunks);
    }

    pub(crate) fn commit_prefix_for_plan(
        &self,
        plan: &RoutingRequestPlan,
        block_size: usize,
        uses_shifted_mtp: bool,
    ) {
        let lora_seed = self.guard.worker.lora_seed_for(plan.model.as_deref());
        if lora_seed != 0
            && let Some(ref toks) = plan.tokens
        {
            let h = hash_token_blocks_aligned(toks, block_size, uses_shifted_mtp, lora_seed);
            self.guard.worker.record_prefix(&h);
        } else {
            self.guard.worker.record_prefix(&plan.chunks);
        }
    }
}
