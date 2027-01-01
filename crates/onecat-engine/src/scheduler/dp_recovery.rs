// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Deferred L2->L1 Radix Commitment & Atomic Backend `CACHE_MISS:` Recovery.

use std::collections::HashSet;

use onecat_ops::{CompiledKvTransfer, OnecatCompiledStepKind, OnecatKvTransferKind};
use tracing::warn;

use super::dp_coordinator::{DpLockstepScheduler, PlannedLockstepStep};
use super::dp_policy::vision_salted_prefix_tokens;

/// Deferred L1 radix/anchor promotion committed only after backend `L2_TO_L1` succeeds,
/// guaranteeing a failed L2/L3 recall never pollutes `PagedKvPool` with uninitialized pages.
#[derive(Debug, Clone)]
pub(super) struct PendingL2Commit {
    pub(super) dp: usize,
    pub(super) seq_id: u64,
    pub(super) tier_tokens: usize,
    pub(super) tip_hash: u64,
    pub(super) block_hashes: Vec<u64>,
    pub(super) dst_pages: Vec<i32>,
}

/// Structured backend cache-miss kind parsed from `CACHE_MISS:` errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheMissKind {
    L2ToL1,
    L1Attach,
    CrossDpMigrate,
}

/// One recoverable backend cache miss reported by atomic pre-flight validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheMiss {
    pub kind: KvCacheMissKind,
    pub src_dp: usize,
    pub dst_dp: usize,
    pub dst_slot: i32,
    pub prefix_hash: u64,
}

/// Parses structured `CACHE_MISS:<KIND>:<src_dp>:<dst_dp>:<dst_slot>:<hex_hash>;...` errors
/// (plus legacy unformatted `L1_ATTACH` / `L2_TO_L1` miss messages) for graceful recovery.
pub fn parse_kv_cache_misses(err_msg: &str, failed_ops: &[CompiledKvTransfer]) -> Vec<KvCacheMiss> {
    if let Some(pos) = err_msg.find("CACHE_MISS:") {
        let mut out = Vec::new();
        for part in err_msg[pos + "CACHE_MISS:".len()..].split(';') {
            let mut fields = part.trim().split(':');
            let (Some(tag), Some(sdp), Some(ddp), Some(slot), Some(hhex)) = (
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
            ) else {
                continue;
            };
            let kind = match tag {
                "L2" => KvCacheMissKind::L2ToL1,
                "L1A" => KvCacheMissKind::L1Attach,
                "MIG" => KvCacheMissKind::CrossDpMigrate,
                _ => continue,
            };
            let (Ok(src_dp), Ok(dst_dp), Ok(dst_slot), Ok(prefix_hash)) = (
                sdp.parse::<usize>(),
                ddp.parse::<usize>(),
                slot.parse::<i32>(),
                u64::from_str_radix(hhex, 16),
            ) else {
                continue;
            };
            out.push(KvCacheMiss {
                kind,
                src_dp,
                dst_dp,
                dst_slot,
                prefix_hash,
            });
        }
        if !out.is_empty() {
            return out;
        }
    }
    if err_msg.contains("L1_ATTACH SWA anchor missing")
        || err_msg.contains("L2_TO_L1 prefix snapshot missing")
    {
        return failed_ops
            .iter()
            .filter_map(|op| match op.kind {
                OnecatKvTransferKind::ONECAT_KV_XFER_L2_TO_L1 => Some(KvCacheMiss {
                    kind: KvCacheMissKind::L2ToL1,
                    src_dp: op.src_dp as usize,
                    dst_dp: op.dst_dp as usize,
                    dst_slot: op.dst_slot,
                    prefix_hash: op.prefix_hash,
                }),
                OnecatKvTransferKind::ONECAT_KV_XFER_L1_ATTACH => Some(KvCacheMiss {
                    kind: KvCacheMissKind::L1Attach,
                    src_dp: op.src_dp as usize,
                    dst_dp: op.dst_dp as usize,
                    dst_slot: op.dst_slot,
                    prefix_hash: op.prefix_hash,
                }),
                OnecatKvTransferKind::ONECAT_KV_XFER_CROSS_DP_MIGRATE if op.src_slot < 0 => {
                    Some(KvCacheMiss {
                        kind: KvCacheMissKind::CrossDpMigrate,
                        src_dp: op.src_dp as usize,
                        dst_dp: op.dst_dp as usize,
                        dst_slot: op.dst_slot,
                        prefix_hash: op.prefix_hash,
                    })
                }
                _ => None,
            })
            .collect();
    }
    Vec::new()
}

impl DpLockstepScheduler {
    /// Commits deferred L2/L3->L1 promotions into L1 Radix/Anchor directories once backend
    /// `kv_transfer` has confirmed the KV pages are loaded into HBM.
    pub fn confirm_kv_transfers_succeeded(&mut self) {
        if self.pending_l2_commits.is_empty() {
            return;
        }
        let commits = std::mem::take(&mut self.pending_l2_commits);
        let bs = self.cfg.block_size.max(1);
        for c in commits {
            if c.dp >= self.partitions.len() {
                continue;
            }
            let Some(salted_prefix) = self.active.get(&c.seq_id).and_then(|s| {
                (s.dp_rank == c.dp && s.req.prompt_tokens.len() >= c.tier_tokens).then(|| {
                    vision_salted_prefix_tokens(
                        &s.req.prompt_tokens[..c.tier_tokens],
                        &s.req.vision_images,
                        bs,
                    )
                    .into_owned()
                })
            }) else {
                continue;
            };
            self.partitions[c.dp]
                .kv_pool
                .commit_prefix_blocks(c.seq_id, &salted_prefix);
            let _ = self.partitions[c.dp]
                .kv_pool
                .attach_state_anchor(c.tip_hash);
            self.dp_anchors[c.dp].insert(c.tip_hash, c.dst_pages);
            self.prefix_dir.record_resident(c.dp, &c.block_hashes);
            self.prefix_dir.pin_prefix(c.dp, c.tip_hash);
        }
    }

    /// Recovers atomically from backend `CACHE_MISS:` pre-flight errors without aborting the
    /// engine or disrupting other active requests:
    /// 1. Rolls back unexecuted prefill wave positions/blocks in `planned.step_req`.
    /// 2. Purges stale hashes from `dp_anchors`, `l2_dir`, `l3_nvme`, and `prefix_dir`.
    /// 3. Rewinds ONLY the affected `(dp, req_slot)` sequence(s) to cold prefill (`start_pos = 0`).
    /// 4. Re-queues surviving healthy HPU-mutating transfer ops for the rebuilt step.
    pub fn recover_kv_cache_misses(
        &mut self,
        err_msg: &str,
        planned: &PlannedLockstepStep,
    ) -> bool {
        let misses = parse_kv_cache_misses(err_msg, &planned.kv_transfers);
        if misses.is_empty() {
            return false;
        }

        // 1. Roll back unexecuted step state from `planned.step_req` (submit_step never ran).
        if planned.step_req.step_kind == OnecatCompiledStepKind::ONECAT_STEP_PREFILL {
            self.consec_prefill_steps = self.consec_prefill_steps.saturating_sub(1);
            for b in &planned.step_req.dp_batches {
                let dp = b.dp_rank as usize;
                for d in &b.seqs {
                    let orig_start = d.start_pos.max(0) as usize;
                    if let Some(seq) = self.active.get_mut(&d.seq_id) {
                        seq.prompt_processed = orig_start;
                        seq.kv_len = orig_start;
                    }
                    if dp < self.partitions.len() {
                        let _ = self.partitions[dp]
                            .kv_pool
                            .rollback_seq_len(d.seq_id, orig_start);
                    }
                }
            }
        } else {
            self.decode_quantum_steps = self.decode_quantum_steps.saturating_sub(1);
            self.steps_since_rebalance = self.steps_since_rebalance.saturating_sub(1);
        }

        // 2. Purge stale tier metadata and collect all affected (dst_dp, dst_slot) pairs
        // (including any same-batch sibling ops referencing the exact same missing hash).
        let mut missed_global_hashes: HashSet<u64> = HashSet::new();
        let mut missed_dp_hashes: HashSet<(usize, u64)> = HashSet::new();
        let mut affected_slots: Vec<(usize, i32)> = Vec::new();
        for m in &misses {
            match m.kind {
                KvCacheMissKind::L2ToL1 | KvCacheMissKind::L1Attach => {
                    missed_global_hashes.insert(m.prefix_hash);
                    missed_dp_hashes.insert((m.dst_dp, m.prefix_hash));
                    if m.dst_dp < self.dp_anchors.len() {
                        self.dp_anchors[m.dst_dp].remove(m.prefix_hash);
                    }
                    self.l2_dir.remove(m.prefix_hash);
                    let _ = self.l3_nvme.invalidate(m.prefix_hash);
                    if m.dst_dp < self.partitions.len() {
                        self.prefix_dir.record_evicted(m.dst_dp, &[m.prefix_hash]);
                    }
                }
                KvCacheMissKind::CrossDpMigrate => {
                    missed_dp_hashes.insert((m.src_dp, m.prefix_hash));
                    missed_dp_hashes.insert((m.dst_dp, m.prefix_hash));
                    if m.src_dp < self.dp_anchors.len() {
                        self.dp_anchors[m.src_dp].remove(m.prefix_hash);
                        self.prefix_dir.record_evicted(m.src_dp, &[m.prefix_hash]);
                    }
                    if m.dst_dp < self.dp_anchors.len() {
                        self.dp_anchors[m.dst_dp].remove(m.prefix_hash);
                        self.prefix_dir.record_evicted(m.dst_dp, &[m.prefix_hash]);
                    }
                }
            }
            affected_slots.push((m.dst_dp, m.dst_slot));
        }
        for op in &planned.kv_transfers {
            let matches_missed = match op.kind {
                OnecatKvTransferKind::ONECAT_KV_XFER_L2_TO_L1 => {
                    missed_global_hashes.contains(&op.prefix_hash)
                }
                OnecatKvTransferKind::ONECAT_KV_XFER_L1_ATTACH => {
                    missed_global_hashes.contains(&op.prefix_hash)
                        || missed_dp_hashes.contains(&(op.dst_dp as usize, op.prefix_hash))
                }
                OnecatKvTransferKind::ONECAT_KV_XFER_CROSS_DP_MIGRATE if op.src_slot < 0 => {
                    missed_dp_hashes.contains(&(op.src_dp as usize, op.prefix_hash))
                }
                _ => false,
            };
            if matches_missed && op.dst_slot >= 0 {
                affected_slots.push((op.dst_dp as usize, op.dst_slot));
            }
        }

        // 3. Rewind ONLY the affected sequence(s) to cold prefill (`prompt_processed = 0`).
        let bs = self.cfg.block_size.max(1);
        let mut rewound_slots: HashSet<(usize, i32)> = HashSet::new();
        let mut rewound_seq_ids: HashSet<u64> = HashSet::new();
        for (dp, slot) in affected_slots {
            if dp >= self.partitions.len() || slot < 0 || !rewound_slots.insert((dp, slot)) {
                continue;
            }
            let Some(seq_id) = self
                .active
                .iter()
                .find_map(|(&id, s)| (s.dp_rank == dp && s.req_slot == slot).then_some(id))
            else {
                continue;
            };
            rewound_seq_ids.insert(seq_id);
            let Some((parent_hash, salted_prompt)) = self.active.get_mut(&seq_id).map(|seq| {
                let ph = seq.parent_prefix_hash.take();
                let salted =
                    vision_salted_prefix_tokens(&seq.req.prompt_tokens, &seq.req.vision_images, bs)
                        .into_owned();
                (ph, salted)
            }) else {
                continue;
            };
            if let Some(ph) = parent_hash {
                self.prefix_dir.unpin_prefix(dp, ph);
            }
            self.partitions[dp].kv_pool.free_sequence(seq_id);
            self.drain_evicted_dp(dp);
            let _ = self.partitions[dp]
                .kv_pool
                .register_sequence(seq_id, &salted_prompt, false);
            if let Some(seq) = self.active.get_mut(&seq_id) {
                seq.prompt_processed = 0;
                seq.kv_len = 0;
                seq.detok.cached_tokens = 0;
            }
            warn!(
                seq_id,
                dp,
                req_slot = slot,
                "recovered from backend KV cache miss by rewinding sequence to cold prefill"
            );
        }
        self.pending_l2_commits
            .retain(|c| !rewound_seq_ids.contains(&c.seq_id));

        // 4. Re-queue surviving healthy HPU-mutating transfer ops (Pass 1/2a already ran).
        for op in &planned.kv_transfers {
            let keep = match op.kind {
                OnecatKvTransferKind::ONECAT_KV_XFER_L1_SAVE
                | OnecatKvTransferKind::ONECAT_KV_XFER_L1_TO_L2
                | OnecatKvTransferKind::ONECAT_KV_XFER_L2_TO_L3
                | OnecatKvTransferKind::ONECAT_KV_XFER_L3_TO_L2 => false,
                OnecatKvTransferKind::ONECAT_KV_XFER_L2_TO_L1
                | OnecatKvTransferKind::ONECAT_KV_XFER_L1_ATTACH => {
                    !rewound_slots.contains(&(op.dst_dp as usize, op.dst_slot))
                }
                OnecatKvTransferKind::ONECAT_KV_XFER_CROSS_DP_MIGRATE => {
                    op.src_slot >= 0 || !rewound_slots.contains(&(op.dst_dp as usize, op.dst_slot))
                }
                OnecatKvTransferKind::ONECAT_KV_XFER_PD_EXPORT
                | OnecatKvTransferKind::ONECAT_KV_XFER_PD_IMPORT => true,
            };
            if keep {
                self.pending_kv_transfers.push(op.clone());
            }
        }
        true
    }
}
