// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The optional Prefill Lane gives way at load and wake, on all ranks or on none.

use super::super::super::lane_worker::{LaneAck, LaneCmd, LaneWorkerPool};
use super::*;
use onecat_hostkv::layout::{DFlash2, Draft, DraftContext};

/// A rank with `lane` bytes beside the Lane and `main` bytes without it.
fn with_rooms(plan: &SM70ExecutionPlan, lane: u64, main: u64) -> Loaded {
    let (mem, mut measured) = with_room(plan, lane);
    measured.device_bytes_without_lane = main;
    (mem, measured)
}

/// Device bytes for exactly `blocks` on the Main path alone.
fn main_bytes(plan: &SM70ExecutionPlan, blocks: u64) -> u64 {
    let layout = without_lane(budget(plan).layout().unwrap());
    layout.device(blocks, 0).unwrap().total()
}

fn assert_main_only(plan: &SM70ExecutionPlan, blocks: usize) {
    let fit = budget(plan);
    assert_eq!((fit.blocks, plan.vram.num_kv_blocks), (blocks, blocks + 1));
    assert_eq!(
        (fit.lane_window, fit.lane_write_rows, fit.extra_slots),
        (0, 0, 0)
    );
    assert!(!plan.prefill_lane.enabled);
    assert_eq!(plan.prefill_lane.estimated_vram_reserve_bytes, 0);
    assert_eq!(lane_deferred(fit).unwrap(), 0);
}

#[test]
fn load_drops_the_lane_on_all_ranks_when_only_main_fits() {
    let boot = boot_plan();
    let table = HostKvFitTable::for_plan(&boot).unwrap();
    let wide = with_rooms(&boot, 8 * GIB, 9 * GIB);
    let mut loads = [(); RANKS].map(|()| Ok(wide));
    // Different ranks are the tightest with and without the Lane.
    let no_lane = device_bytes(&boot, CONTEXT_PAGES, 0) - 1;
    loads[1] = Ok(with_rooms(&boot, no_lane, 9 * GIB));
    loads[3] = Ok(with_rooms(&boot, 8 * GIB, main_bytes(&boot, 300)));
    let (joined, probes) = join_all(&table, loads, Ok(HOST));
    assert_eq!(probes, 1);
    let plans: Vec<_> = joined.into_iter().map(|j| j.unwrap().1).collect();
    for plan in &plans {
        assert_main_only(plan, 300);
        assert_eq!(budget(plan).host_pages, budget(&plans[0]).host_pages);
    }
    assert_eq!(
        boot.vram.activation_workspace_bytes - plans[0].vram.activation_workspace_bytes,
        boot.prefill_lane.estimated_vram_reserve_bytes as u64
    );
    capture_all(&table, captured(&plans[0]));
    assert_main_only(&table.verify().unwrap(), 300);
    // The engine still holds the boot plan and asks here before it creates a Lane.
    let error = table.admit_lane().unwrap_err().to_string();
    assert!(error.contains("no room for the Prefill Lane"), "{error}");
}

#[test]
fn an_explicit_compact_lane_is_never_dropped() {
    let mut boot = boot_plan();
    boot.scheduler.compact_prefill_lane = true;
    let table = HostKvFitTable::for_plan(&boot).unwrap();
    let lane_room = device_bytes(&boot, CONTEXT_PAGES, 0);
    let tight = with_rooms(&boot, lane_room - 1, 9 * GIB);
    for joined in load_all(&table, tight, HOST) {
        let error = joined.unwrap_err().to_string();
        assert!(error.contains("after loading weights"), "{error}");
    }
    assert!(table.rank_plan().prefill_lane.enabled);

    let table = HostKvFitTable::for_plan(&boot).unwrap();
    let fits = with_rooms(&boot, lane_room, 9 * GIB);
    let plan = load_all(&table, fits, HOST).remove(0).unwrap().1;
    capture_all(&table, captured(&plan));
    table.verify().unwrap();
    table.begin_wake(Some(0));
    for joined in load_all(&table, tight, HOST) {
        let error = joined.unwrap_err().to_string();
        assert!(error.contains("Wake"), "{error}");
    }
    assert!(table.rank_plan().prefill_lane.enabled);
}

/// Before the first allocation, B may use what a Lane lost since planning gives back.
#[test]
fn only_a_load_without_the_planned_lane_raises_the_planned_blocks() {
    let (_, planned) = booted();
    let wide = with_rooms(&planned, 8 * GIB, 9 * GIB);
    let load = |plan: &SM70ExecutionPlan, mem| {
        let table = HostKvFitTable::for_plan(plan).unwrap();
        let plan = load_all(&table, mem, HOST).remove(0).unwrap().1;
        capture_all(&table, captured(&plan));
        (table.verify().unwrap(), table)
    };
    let (kept, _) = load(&planned, wide);
    assert_eq!(budget(&kept).blocks, 300);
    assert!(kept.prefill_lane.enabled);

    let mut lost = planned.clone();
    lost.prefill_lane.disable("main communicator lacks P2P");
    let dropped = device_bytes(&planned, CONTEXT_PAGES, 0) - 1;
    for (plan, mem) in [
        (&lost, wide),
        (&planned, with_rooms(&planned, dropped, 9 * GIB)),
    ] {
        let (plan, table) = load(plan, mem);
        assert_main_only(&plan, 2 * CONTEXT_PAGES);
        // The larger count is now the commitment.
        table.begin_wake(None);
        let short = with_room(&plan, main_bytes(&plan, 2 * CONTEXT_PAGES as u64) - 1);
        for joined in load_all(&table, short, HOST) {
            let error = joined.unwrap_err().to_string();
            assert!(error.contains("cannot retain 512"), "{error}");
        }
    }
}

#[test]
fn wake_drops_the_lane_before_it_gives_up_and_keeps_the_blocks() {
    let (table, plan) = booted();
    let boot = table.rank_plan();
    let kept = boot.prefill_lane.estimated_vram_reserve_bytes as u64 / 4;
    let short = device_bytes(&plan, 300, 0) - 1;
    let need = main_bytes(&plan, 300);
    assert!(need < short);

    table.begin_wake(Some(kept));
    for joined in load_all(&table, with_rooms(&plan, short, need - 1), HOST) {
        let error = joined.unwrap_err().to_string();
        assert!(error.contains("no room for the Prefill Lane"), "{error}");
        assert_eq!(error.matches("cannot retain 300").count(), 2, "{error}");
    }

    // One rank fails after the Lane was dropped. Its pool is still there, so the next wake
    // accounts for it again and may keep it.
    table.begin_wake(Some(kept));
    let woken = load_all(&table, with_rooms(&plan, short, need), HOST).remove(0);
    let woken = woken.unwrap().1;
    assert_main_only(&woken, 300);
    // The sleeping sessions still occupy memory while Main is built.
    assert!(woken.vram.usable_vram_bytes <= boot.vram.usable_vram_bytes - kept);
    let mut bad = captured(&woken);
    bad.blocks -= 1;
    capture_all(&table, bad);
    assert!(table.verify().is_err());
    table.begin_wake(Some(kept));
    let retry = table.rank_plan();
    assert!(retry.prefill_lane.enabled);
    assert_eq!(
        boot.vram.usable_vram_bytes - retry.vram.usable_vram_bytes,
        kept
    );
    let woken = load_all(&table, with_rooms(&plan, short + 1, 9 * GIB), HOST).remove(0);
    assert!(woken.unwrap().1.prefill_lane.enabled);

    // Any amount of memory leaves B alone, and a wake that succeeds drops the Lane for good.
    table.begin_wake(Some(kept));
    let woken = load_all(&table, with_rooms(&plan, short, 9 * GIB), HOST).remove(0);
    let woken = woken.unwrap().1;
    assert_main_only(&woken, 300);
    capture_all(&table, captured(&woken));
    assert_main_only(&table.verify().unwrap(), 300);
    assert!(table.admit_lane().is_err());
    table.begin_wake(None);
    assert!(!table.rank_plan().prefill_lane.enabled);
}

/// The boot plan with a DFlash2 drafter and requests of 2,048 pages.
fn draft_boot_plan() -> SM70ExecutionPlan {
    boot_plan_with(|config, model| {
        let mut meta = [0; 22];
        (meta[0], meta[4], meta[5], meta[6], meta[10]) = (5, 8, 128, 8, 2048);
        (config.max_context, config.mtp_steps) = (32_768, 7);
        model.has_dflash2 = true;
        model.external_dflash2 = Some(onecat_plan::DFlash2Geometry::from_meta(&meta));
    })
}

/// Main with its own ring: two drafting rows, six states, the dummy and one snapshot.
fn ring_layout(plan: &SM70ExecutionPlan) -> Layout {
    let mut layout = without_lane(budget(plan).layout().unwrap());
    let Draft::DFlash2(df) = layout.geometry.draft else {
        panic!("missing DFlash2");
    };
    assert_eq!(df.context, DraftContext::Blocks);
    layout.geometry.draft = Draft::DFlash2(DFlash2 {
        context: DraftContext::Ring {
            window_tokens: 2048,
            slots: 2 + 6 + 1 + 1,
        },
        extra_bytes: (2 * (2_048 + 1) + 4_096) * 4 + 65_536,
        ..df
    });
    layout
}

/// The ring frees more than the Lane's own share, at load and at wake.
#[test]
fn dropping_the_lane_gives_the_draft_its_ring_on_all_ranks() {
    let boot = draft_boot_plan();
    let ring = ring_layout(&boot);
    let ring_bytes = |blocks| ring.device(blocks, 0).unwrap().total();
    let checkpoint = budget(&boot).checkpoint_bytes;
    let assert_ring = |plan: &SM70ExecutionPlan, blocks| {
        assert_main_only(plan, blocks);
        assert_eq!(*budget(plan).layout().unwrap(), ring);
        // 130 pages of a ring slot instead of the window's 128.
        let wider = budget(plan).checkpoint_bytes - checkpoint;
        assert_eq!(wider, 2 * 5 * 8_448);
    };

    // Load: the Lane does not fit rank 1, and one draft page per block would not fit rank 3.
    let short = device_bytes(&boot, 2_048, 0) - 1;
    let load = |main| {
        let table = HostKvFitTable::for_plan(&boot).unwrap();
        let mut loads = [(); RANKS].map(|()| Ok(with_rooms(&boot, 8 * GIB, 9 * GIB)));
        loads[1] = Ok(with_rooms(&boot, short, 9 * GIB));
        loads[3] = Ok(with_rooms(&boot, 8 * GIB, main));
        (join_all(&table, loads, Ok(HOST)).0, table)
    };
    let (joined, table) = load(ring_bytes(2_048));
    let mut plans: Vec<_> = joined.into_iter().map(|j| j.unwrap().1).collect();
    plans.iter().for_each(|plan| assert_ring(plan, 2_048));
    let plan = plans.remove(0);
    capture_all(&table, captured(&plan));
    assert_ring(&table.verify().unwrap(), 2_048);
    assert!(table.admit_lane().is_err());
    // Main keeps this layout through later wakes.
    table.begin_wake(None);
    let same = with_rooms(&plan, ring_bytes(2_048), 0);
    let woken = load_all(&table, same, HOST).remove(0).unwrap().1;
    assert_ring(&woken, 2_048);
    for joined in load(ring_bytes(2_048) - 1).0 {
        let error = joined.unwrap_err().to_string();
        assert!(error.contains("no room for the Prefill Lane"), "{error}");
    }

    // Wake: the blocks of a boot that had the Lane, whether its pool still sleeps or is gone.
    let table = HostKvFitTable::for_plan(&boot).unwrap();
    let mem = with_room(&boot, device_bytes(&boot, 3_000, 0));
    let plan = load_all(&table, mem, HOST).remove(0).unwrap().1;
    capture_all(&table, captured(&plan));
    let plan = table.verify().unwrap();
    assert!(plan.prefill_lane.enabled);
    let need = ring_bytes(3_000);
    for kept in [Some(0), None] {
        let rooms = |main| match kept {
            Some(_) => with_rooms(&plan, short, main),
            None => with_rooms(&plan, main, main),
        };
        table.begin_wake(kept);
        for joined in load_all(&table, rooms(need - 1), HOST) {
            let error = joined.unwrap_err().to_string();
            assert!(error.contains("cannot retain 3000"), "{error}");
        }
        for room in [need, 9 * GIB] {
            // A wake that fails later starts over from the layout of the boot.
            table.begin_wake(kept);
            assert_eq!(budget(&table.rank_plan()).layout(), budget(&boot).layout());
            let woken = load_all(&table, rooms(room), HOST).remove(0).unwrap().1;
            assert_ring(&woken, 3_000);
        }
    }
    table.begin_wake(Some(0));
    let fits = with_rooms(&plan, device_bytes(&plan, 3_000, 0), 9 * GIB);
    let woken = load_all(&table, fits, HOST).remove(0).unwrap().1;
    assert!(woken.prefill_lane.enabled);
    assert_eq!(budget(&woken).layout(), budget(&boot).layout());

    // The operator asked for the Lane, so the ring is no way out.
    let mut compact = boot.clone();
    compact.scheduler.compact_prefill_lane = true;
    let table = HostKvFitTable::for_plan(&compact).unwrap();
    for joined in load_all(&table, with_rooms(&compact, short, 9 * GIB), HOST) {
        assert!(joined.is_err());
    }
}

/// The coordinator owns a sleeping Lane when the ranks drop it. It must shut the pool down
/// and must neither take its sessions nor ask the new Main runner for a Lane.
#[test]
fn a_sleeping_lane_pool_ends_when_the_wake_drops_the_lane() {
    let (table, plan) = booted();
    let mut shared = SharedState::new(EngineStats::default());
    shared.hostkv_fit = Some(table.clone());
    let shared = Arc::new(shared);
    shared.sleeping.store(true, Ordering::SeqCst);

    let ended = Arc::new(AtomicUsize::new(0));
    let (mut lane_txs, mut lane_rxs, mut lanes) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..RANKS {
        let (tx, commands) = mpsc::channel();
        let (ack, rx) = mpsc::channel();
        lane_txs.push(tx);
        lane_rxs.push(rx);
        let ended = ended.clone();
        lanes.push(thread::spawn(move || {
            // Any other command first means that something still used the Lane.
            if matches!(commands.recv(), Ok(LaneCmd::Shutdown)) {
                ended.fetch_add(1, Ordering::SeqCst);
            }
            let _ = ack.send(LaneAck::Ok);
        }));
    }
    let lane_plan = plan.prefill_lane.clone();
    let mut pool = LaneWorkerPool::from_test_channels(lane_plan.clone(), lane_txs, lane_rxs, lanes);
    pool.kept_bytes = 1;
    let short = device_bytes(&plan, 300, 0) - 1;
    let mem = with_rooms(&plan, short, main_bytes(&plan, 300));

    let barrier = Arc::new(Barrier::new(RANKS));
    let (mut txs, mut rxs, mut workers) = (Vec::new(), Vec::new(), Vec::new());
    for rank in 0..RANKS {
        let (tx, commands) = mpsc::channel();
        let (done, rx) = mpsc::channel();
        txs.push(tx);
        rxs.push(rx);
        let (table, barrier) = (table.clone(), barrier.clone());
        workers.push(thread::spawn(move || {
            for command in commands {
                if let WorkerCmd::StartHostKv(_, reply) = command {
                    reply.send(Ok(())).unwrap();
                    continue;
                }
                assert!(matches!(command, WorkerCmd::Wake), "rank {rank}");
                let probe = |_| Ok((HOST, BackendCapabilities::default()));
                let joined = table.join(rank, &barrier, Ok(((), mem.0, mem.1)), probe);
                table.record(rank, captured(&joined.unwrap().1));
                let report = RankInitReport {
                    rank,
                    usable_kv_blocks: 300,
                    l1_hot_kv_blocks: 300,
                    usable_gdn_slots: 8,
                    ..Default::default()
                };
                done.send(Ok(WorkerResult::Woken(Box::new(report))))
                    .unwrap();
            }
        }));
    }

    let sched_cfg = SchedulerRebuildConfig {
        prefill_lane: Some(lane_plan),
        ..scheduler_config(&plan)
    };
    let mut scheduler = sched_cfg.build(300, 8, 0, 9, 0, 0, 0, 0);
    let (mut pool, mut is_sleeping) = (Some(pool), true);
    let (reply_tx, reply) = mpsc::channel();
    shared
        .push_control_cmd(ControlCmd::Wake { reply_tx })
        .unwrap();
    assert!(run_sleeping_iteration(
        &shared,
        &sched_cfg,
        &mut scheduler,
        &mut pool,
        &txs,
        &rxs,
        &mut Vec::new(),
        &mut Vec::new(),
        &mut 0,
        &mut 0,
        &mut Default::default(),
        &mut LoopMetrics::new(),
        &mut is_sleeping,
    ));
    assert!(!reply.recv().unwrap().unwrap().sleeping && !is_sleeping);
    assert_eq!(ended.load(Ordering::SeqCst), RANKS);
    assert!(pool.is_none() && !scheduler.prefill_lane_enabled());
    assert_eq!(scheduler.kv_blocks_total(), 300);
    drop(txs);
    for worker in workers {
        worker.join().unwrap();
    }
}
