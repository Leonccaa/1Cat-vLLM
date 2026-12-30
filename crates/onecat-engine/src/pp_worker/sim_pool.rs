// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — A stage-0 rank pool without cards, for the coordinator tests.

use std::sync::{Arc, mpsc as std_mpsc};
use std::thread;

use super::{
    LocalPpStagePool, StageRankCmd, StageRankReply, StageReadyReport, StageReplyCollector,
};
use crate::pp_worker::stage_cmd_bus::StageCmdBus;
use crate::pp_worker::wire::StageStepReply;

impl LocalPpStagePool {
    /// One rank that answers every step with an empty reply, as a stage 0 that is not the last one.
    pub(crate) fn simulated() -> Self {
        let cmd_bus = Arc::new(StageCmdBus::new(1));
        let (done_tx, done_rx) = std_mpsc::channel();
        let ranks = Arc::clone(&cmd_bus);
        let rank = thread::spawn(move || {
            let mut next_seq = 0;
            while let Some(StageRankCmd::Step { .. }) = ranks.recv(&mut next_seq) {
                if done_tx
                    .send((0, Ok(StageRankReply::Ready(StageStepReply::Empty))))
                    .is_err()
                {
                    break;
                }
            }
        });
        Self {
            cmd_bus,
            collector: Some(StageReplyCollector::new(done_rx, 1)),
            ib_recv_worker: None,
            ib_recv_shared: None,
            ib_send_gate_worker: None,
            ib_send_gate_shared: None,
            looped_recv_planner: None,
            looped_recv_bus: None,
            pd_xfer_pool: None,
            recv_bytes_per_tok: 0,
            recv_async_slot_bytes: 0,
            next_step_seq: 0,
            next_async_recv_gen: 0,
            threads: vec![rank],
            has_vision_tower: false,
            report: StageReadyReport {
                usable_kv_blocks: 0,
                usable_gdn_slots: 0,
                num_prefix_slots: 0,
                l2_state_slots: 0,
                graph_max_kv_len: 0,
                captured_buckets: Vec::new(),
                captured_verify_buckets: Vec::new(),
                captured_verify_shapes: Vec::new(),
                has_dspark: true,
                boot_s: 0.0,
                pread_h2d_s: 0.0,
                broadcast_s: 0.0,
                repack_s: 0.0,
                graph_s: 0.0,
                total_file_bytes: 0,
            },
        }
    }
}
