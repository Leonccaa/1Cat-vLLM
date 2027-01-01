// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::engine::lane_worker::{LaneAck, LaneCmd};
use onecat_models::blocks::gdn_pool::GdnSlotMapper;
use onecat_plan::PrefillLanePlan;

fn setup() -> (ContinuousScheduler, PrefillLanePlan) {
    let mut plan = PrefillLanePlan::resolve(80, 7, 0, 8 << 30, 4, true, 8, true);
    plan.chunk_full = 512;
    plan.chunk_restricted = 512;
    let mut cfg = large_prefill_cfg(4);
    cfg.model_family = ModelFamily::Qwen4Moe;
    cfg.has_gdn = true;
    cfg.dcp_size = 2;
    cfg.max_concurrency = 8;
    cfg.max_context = 4096;
    cfg.prefill_chunk = 512;
    cfg.prefill_lane = Some(plan.clone());
    (
        cfg.build(2048, 64, 16, 65, 5, 8, 0, 0)
            .with_mtp_prefix_next(true),
        plan,
    )
}

fn opts(can_drain_primary: bool) -> LanePumpOpts {
    LanePumpOpts {
        allow_admit: true,
        allow_demote: false,
        primary_reserved: false,
        main_has_in_flight: !can_drain_primary,
        can_drain_primary,
    }
}

#[test]
fn lane_cancellations_cannot_unmap_the_next_owner() {
    for cancelled in [63, 64] {
        let (mut sched, plan) = setup();
        let shared = SharedState::new(EngineStats::default());
        let mut map = GdnSlotMapper::new(64, 16, 16);
        let (cmd, cmds) = std_mpsc::channel();
        let (done, replies) = std_mpsc::channel();
        let (tx, tasks) = std_mpsc::channel();
        let (ack, rx) = std_mpsc::channel();
        let mut ctx = LanePumpCtx {
            lane_pool: &mut Some(LaneWorkerPool::from_test_channels(
                plan,
                vec![tx],
                vec![rx],
                vec![],
            )),
            scheduler: &mut sched,
            metrics: &mut LoopMetrics::new(),
            shared: &shared,
            worker_txs: &[cmd],
            worker_done_rxs: &[replies],
            pending_acks: &mut VecDeque::new(),
            deferred_mtp_sync: &mut None,
            main_dirty: &mut MainStreamDirty::default(),
        };
        for id in 0..=cancelled {
            let (cancel, _rx) = push_cancelable_req(&shared, id, vec![id as i32; 2049], 1);
            drain_incoming_fast(&shared, ctx.scheduler);
            // A previous graph may still need its CPU slot transfer before reclamation.
            let deferred = cancelled == 64 && id == 0;
            if deferred {
                ctx.main_dirty.mark(true);
                *ctx.deferred_mtp_sync = Some((
                    Arc::new(MtpSyncInput {
                        num_seqs: 1,
                        mtp_steps: 5,
                        sync_tokens: vec![1; 6],
                        accept_indices: vec![1],
                        mtp_seq_slots: vec![0],
                        bucket_size: Some(1),
                        kept_rows: Vec::new(),
                    }),
                    true,
                ));
                done.send(Ok(WorkerResult::Synced)).unwrap();
            }
            if id > 0 || deferred {
                done.send(Ok(WorkerResult::Synced)).unwrap();
            }
            assert!(pump_prefill_lane(&mut ctx, opts(true)));
            if deferred {
                assert!(matches!(
                    cmds.try_recv(),
                    Ok(WorkerCmd::MtpSync {
                        use_restricted_stream: true,
                        ..
                    })
                ));
                assert!(ctx.deferred_mtp_sync.is_none());
            }
            for command in cmds.try_iter() {
                let WorkerCmd::DrainPrimary(slots) = command else {
                    panic!()
                };
                for s in slots {
                    map.release_logical(s);
                }
            }
            let LaneCmd::ExecuteChunk { chunk, .. } = tasks.try_recv().unwrap() else {
                panic!()
            };
            let logical = chunk.step.reset_state_slots[0];
            let phys = map.acquire_or_reset(logical);
            if id != cancelled {
                cancel.cancel();
            }
            ack.send(LaneAck::Ok).unwrap();
            assert!(pump_prefill_lane(&mut ctx, opts(true)));
            if id == cancelled {
                while let Ok(LaneCmd::ExecuteChunk { .. }) = tasks.try_recv() {
                    ack.send(LaneAck::Ok).unwrap();
                    assert!(pump_prefill_lane(&mut ctx, opts(true)));
                }
                let ScheduledWork::Standard(step) = ctx.scheduler.schedule_next().unwrap() else {
                    panic!()
                };
                assert_eq!(step.input.state_slots, [logical]);
                assert!(
                    step.input.reset_state_slots.is_empty() && step.restore_gdn_copies.is_empty()
                );
                for s in step.released_gdn_slots {
                    map.release_logical(s);
                }
                assert_eq!(
                    map.translate(logical),
                    phys,
                    "after {cancelled} cancellations"
                );
            }
        }
    }
}

#[test]
fn late_cancel_without_a_checkpoint_holds_lane_until_rank_tail() {
    let (mut sched, plan) = setup();
    let shared = SharedState::new(EngineStats::default());
    let (cancel, _rx) = push_cancelable_req(&shared, 1, vec![1; 1025], 1);
    drain_incoming_fast(&shared, &mut sched);
    let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
        panic!()
    };
    assert!(step.pending_gdn_saves.is_empty());
    cancel.cancel();
    sched.commit_step_fast(&step, &[]);
    let (_, _rx2) = push_cancelable_req(&shared, 2, vec![2; 2049], 1);
    drain_incoming_fast(&shared, &mut sched);
    let (tx0, rx0) = std_mpsc::channel();
    let (tx1, rx1) = std_mpsc::channel();
    let mut dirty = MainStreamDirty::default();
    dirty.mark(false);
    let mut ctx = LanePumpCtx {
        lane_pool: &mut Some(LaneWorkerPool::from_test_channels(
            plan,
            vec![],
            vec![],
            vec![],
        )),
        scheduler: &mut sched,
        metrics: &mut LoopMetrics::new(),
        shared: &shared,
        worker_txs: &[],
        worker_done_rxs: &[rx0, rx1],
        pending_acks: &mut VecDeque::from([PendingAck::StandardTail]),
        deferred_mtp_sync: &mut None,
        main_dirty: &mut dirty,
    };
    assert!(pump_prefill_lane(&mut ctx, opts(false)));
    assert!(ctx.scheduler.has_pending_lane_work());
    assert!(!ctx.lane_pool.as_ref().unwrap().is_busy());
    tx1.send(Ok(WorkerResult::Tokens {
        tokens: Vec::new(),
        logprobs: None,
        lookahead_launched: false,
    }))
    .unwrap();
    tx0.send(Ok(WorkerResult::Synced)).unwrap();
    tx1.send(Ok(WorkerResult::Synced)).unwrap();
    assert!(pump_prefill_lane(&mut ctx, opts(true)));
    assert!(ctx.pending_acks.is_empty());
    assert!(ctx.lane_pool.as_ref().unwrap().is_busy());
}
