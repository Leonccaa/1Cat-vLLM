// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;

use anyhow::anyhow;
use onecat_hostkv::layout::{Layout, Shape};
use onecat_ops::DeviceInfo;
use onecat_plan::{EngineConfig, KvCodecKind, ModelConfig, SchedulerPolicyConfig};

use super::super::hostkv_progress::HistoryConfig;
use super::super::single_node_control::run_sleeping_iteration;
use super::super::single_node_wake::apply_wake_reports;
use super::super::types::{
    ControlCmd, EngineStats, LoopMetrics, RankInitReport, SchedulerRebuildConfig, SharedState,
    SleepState, WorkerCmd, WorkerResult,
};
use super::*;

const GIB: u64 = 1 << 30;
const HOST: u64 = 2 * GIB;
const RANKS: usize = 4;
const CONTEXT: usize = 4096;
const CONTEXT_PAGES: usize = CONTEXT / 16;

/// TP4 with a Lane and two full-length requests. The boot plan is bounded by concurrency, so
/// it does not depend on the machine that runs the test.
fn boot_plan() -> SM70ExecutionPlan {
    let plan = boot_plan_with(|_, _| {});
    assert_eq!(budget(&plan).blocks, 2 * CONTEXT_PAGES);
    plan
}

fn boot_plan_with(change: impl FnOnce(&mut EngineConfig, &mut ModelConfig)) -> SM70ExecutionPlan {
    let mut model = ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["Qwen4MoeForCausalLM"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": {
            "model_type": "qwen4_moe_text", "hidden_size": 2560, "vocab_size": 248320,
            "intermediate_size": 4096, "num_hidden_layers": 48, "full_attention_interval": 4,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "linear_num_key_heads": 16, "linear_num_value_heads": 24,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
            "num_experts": 512, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "mtp_num_hidden_layers": 1,
            "max_position_embeddings": 524288, "partial_rotary_factor": 0.25
        }
    }))
    .unwrap();
    let hw: Vec<_> = (0..RANKS as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 96, // Main needs 64 SMs and the NVLink lane needs 32.
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 48 * GIB,
            free_vram_bytes: 46 * GIB,
            nvlink_peers_mask: 0b1111 ^ (1 << id),
            ecc_uncorrected: 0,
            name: "Synthetic SM70".to_string(),
        })
        .collect();
    let mut config = EngineConfig {
        tp_size: RANKS,
        max_context: CONTEXT,
        max_concurrency: 2,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        mtp_steps: 0,
        ..EngineConfig::default()
    };
    change(&mut config, &mut model);
    let policy = SchedulerPolicyConfig {
        hostkv_ram_gb: Some(2.0),
        ..Default::default()
    };
    let plan = SM70ExecutionPlan::resolve_with_scheduler_config(&config, &hw, &model, true, policy)
        .unwrap();
    assert!(plan.prefill_lane.enabled);
    plan
}

/// Main alone reads for its own two sequences, not for the four of the Lane.
fn without_lane(layout: &Layout) -> Layout {
    let shape = Shape {
        lane: false,
        read_seqs: 2,
        ..layout.shape
    };
    Layout::new(layout.geometry, shape, layout.meta).unwrap()
}

fn budget(plan: &SM70ExecutionPlan) -> &HostKvBudget {
    plan.high_capacity.as_ref().unwrap()
}

/// Device bytes for exactly `blocks` with the Lane and `extra` borrowed slots.
fn device_bytes(plan: &SM70ExecutionPlan, blocks: usize, extra: u64) -> u64 {
    let layout = budget(plan).layout().unwrap();
    layout.device(blocks as u64, extra).unwrap().total()
}

type Loaded = (LoadedMemory, HostKvRankMemory);

/// A rank whose model leaves `room` for `Layout`, and nothing more if the Lane is dropped.
fn with_room(plan: &SM70ExecutionPlan, room: u64) -> Loaded {
    let mem = LoadedMemory {
        arena_bytes: plan.vram.estimated_weights_bytes,
        free_bytes: plan.vram.activation_workspace_bytes + plan.vram.gdn_state_bytes + room,
        total_bytes: 48 * GIB,
    };
    let measured = HostKvRankMemory {
        device_bytes: room,
        device_bytes_without_lane: 0,
        checkpoint_bytes: budget(plan).checkpoint_bytes as u64,
        gpu_slot_bytes: budget(plan).checkpoint_bytes as u64,
    };
    (mem, measured)
}

type Joined = Result<((), SM70ExecutionPlan)>;

/// Run all ranks like `rank_worker_init`: `join`, then the native barrier after allocation.
fn join_all(
    table: &HostKvFitTable,
    loads: [Result<Loaded>; RANKS],
    host: Result<u64>,
) -> (Vec<Joined>, usize) {
    let (barrier, probes) = (Barrier::new(RANKS), AtomicUsize::new(0));
    let (barrier, probes, host) = (&barrier, &probes, &host);
    let joined = thread::scope(|s| {
        let ranks: Vec<_> = loads
            .into_iter()
            .enumerate()
            .map(|(rank, load)| {
                s.spawn(move || {
                    let load = load.map(|(mem, measured)| ((), mem, measured));
                    let joined = table.join(rank, barrier, load, |gib| {
                        assert_eq!(gib, 2.0);
                        probes.fetch_add(1, Ordering::Relaxed);
                        match host {
                            Ok(bytes) => Ok((*bytes, BackendCapabilities::default())),
                            Err(error) => Err(anyhow!("{error}")),
                        }
                    });
                    barrier.wait();
                    joined
                })
            })
            .collect();
        ranks.into_iter().map(|r| r.join().unwrap()).collect()
    });
    (joined, probes.load(Ordering::Relaxed))
}

fn load_all(table: &HostKvFitTable, mem: Loaded, host: u64) -> Vec<Joined> {
    join_all(table, [(); RANKS].map(|()| Ok(mem)), Ok(host)).0
}

fn capture_all(table: &HostKvFitTable, captured: Captured) {
    for rank in 0..RANKS {
        table.record(rank, captured);
    }
}

fn captured(plan: &SM70ExecutionPlan) -> Captured {
    Captured {
        free_bytes: GIB,
        blocks: budget(plan).blocks,
        checkpoint_bytes: budget(plan).checkpoint_bytes as u64,
    }
}

/// A table whose boot committed 300 blocks, and the plan it committed.
fn booted() -> (Arc<HostKvFitTable>, SM70ExecutionPlan) {
    let boot = boot_plan();
    let table = HostKvFitTable::for_plan(&boot).unwrap();
    let mem = with_room(&boot, device_bytes(&boot, 300, 0));
    let plan = load_all(&table, mem, HOST).remove(0).unwrap().1;
    capture_all(&table, captured(&plan));
    let plan = table.verify().unwrap();
    assert_eq!(budget(&plan).blocks, 300);
    (table, plan)
}

#[path = "hostkv_fit_lane_tests.rs"]
mod lane;

/// The boot, then a wake after sleep: one turn for the ranks of an engine, a new one each time.
#[test]
fn serial_saves_share_one_turn_per_engine_and_survive_sleep() {
    let mut turns = Vec::new();
    for serial in [true, true, false] {
        let mut boot = boot_plan();
        boot.scheduler.hostkv_serial_save = serial;
        let table = HostKvFitTable::for_plan(&boot).unwrap();
        let mem = with_room(&boot, device_bytes(&boot, 300, 0));
        for _ in 0..2 {
            let plan = load_all(&table, mem, HOST).remove(0).unwrap().1;
            capture_all(&table, captured(&plan));
            let (txs, workers): (Vec<_>, Vec<_>) = (0..RANKS)
                .map(|_| {
                    let (tx, commands) = mpsc::channel();
                    let worker = thread::spawn(move || match commands.recv().unwrap() {
                        WorkerCmd::StartHostKv(config, reply) => {
                            reply.send(Ok(())).unwrap();
                            config.save_turn
                        }
                        _ => panic!("unexpected command"),
                    });
                    (tx, worker)
                })
                .unzip();
            let plan = table.activate(&mut [], &txs).unwrap();
            assert_eq!(plan.scheduler.hostkv_serial_save, serial);
            let got: Vec<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
            if serial {
                let first = got[0].clone().unwrap();
                let shared = |turn: &Option<_>| Arc::ptr_eq(turn.as_ref().unwrap(), &first);
                assert!(got.iter().all(shared));
                turns.push(first);
            } else {
                assert!(got.iter().all(Option::is_none));
            }
        }
    }
    for (i, turn) in turns.iter().enumerate() {
        assert!(turns[..i].iter().all(|other| !Arc::ptr_eq(other, turn)));
    }
}

#[test]
fn other_backends_have_no_table() {
    let mut plan = boot_plan();
    plan.high_capacity = None;
    assert!(HostKvFitTable::for_plan(&plan).is_none());
}

#[test]
fn tightest_rank_sets_one_plan_with_one_host_probe() {
    let boot = boot_plan();
    let table = HostKvFitTable::for_plan(&boot).unwrap();
    let (wide, tight) = (8 * GIB, device_bytes(&boot, 300, 0));
    let mut loads = [wide, wide, tight, wide].map(|room| Ok(with_room(&boot, room)));
    // Rank 1 has larger weights than planned. Only its own figures show that.
    let weights = boot.vram.estimated_weights_bytes + GIB;
    if let Ok((mem, _)) = &mut loads[1] {
        mem.arena_bytes = weights;
    }
    let (joined, probes) = join_all(&table, loads, Ok(HOST));
    assert_eq!(probes, 1);
    let plans: Vec<_> = joined.into_iter().map(|j| j.unwrap().1).collect();
    for (rank, plan) in plans.iter().enumerate() {
        let common = budget(plan);
        assert_eq!((common.blocks, common.extra_slots), (300, 0));
        assert_eq!(plan.vram.num_kv_blocks, 301);
        assert_eq!(common.host_pages, budget(&plans[0]).host_pages);
        assert_eq!(common.snapshot_bytes, budget(&plans[0]).snapshot_bytes);
        let own = if rank == 1 {
            weights
        } else {
            boot.vram.estimated_weights_bytes
        };
        assert_eq!(plan.vram.estimated_weights_bytes, own);
    }
    capture_all(&table, captured(&plans[0]));
    let committed = table.verify().unwrap();
    assert_eq!(budget(&committed).blocks, 300);
    assert_eq!(
        budget(&committed).snapshot_bytes,
        budget(&plans[0]).snapshot_bytes
    );
}

#[test]
fn a_failed_weight_load_releases_every_rank_and_names_the_cause() {
    let boot = boot_plan();
    for failed in 0..RANKS {
        let table = HostKvFitTable::for_plan(&boot).unwrap();
        let mut loads = [(); RANKS].map(|()| Ok(with_room(&boot, 8 * GIB)));
        loads[failed] = Err(anyhow!("short read"));
        let (joined, probes) = join_all(&table, loads, Ok(HOST));
        assert_eq!(probes, 0);
        for (rank, joined) in joined.into_iter().enumerate() {
            let error = joined.unwrap_err().to_string();
            if rank == failed {
                assert_eq!(error, "short read");
            } else {
                let cause = format!("rank {failed} failed to load weights: short read");
                assert_eq!(error, cause);
            }
        }
    }
}

#[test]
fn load_errors_name_the_stage_and_keep_the_plan() {
    let boot = boot_plan();
    let one = device_bytes(&boot, CONTEXT_PAGES, 0);
    let few_host = Ok(64 << 20);
    for (room, host, reason) in [
        (one - 1, Ok(HOST), "after loading weights"),
        (one, few_host, "RAM budget"),
        (one, Err(anyhow!("no meminfo")), "no meminfo"),
    ] {
        let table = HostKvFitTable::for_plan(&boot).unwrap();
        let loads = [(); RANKS].map(|()| Ok(with_room(&boot, room)));
        let (joined, probes) = join_all(&table, loads, host);
        assert_eq!(probes, 1);
        for error in joined.into_iter().map(Result::unwrap_err) {
            assert!(error.to_string().contains(reason), "{error:#}");
        }
        assert_eq!(budget(&table.0.lock().plan).blocks, budget(&boot).blocks);
    }
    let table = HostKvFitTable::for_plan(&boot).unwrap();
    let plan = load_all(&table, with_room(&boot, one), HOST).remove(0);
    assert_eq!(budget(&plan.unwrap().1).blocks, CONTEXT_PAGES);
}

#[test]
fn a_lane_without_driver_support_is_not_reserved() {
    let mut boot = boot_plan();
    let layout = without_lane(budget(&boot).layout().unwrap());
    let main = layout.device(300, 0).unwrap().total();
    boot.prefill_lane.disable("no partitions");
    let table = HostKvFitTable::for_plan(&boot).unwrap();
    let plan = load_all(&table, with_room(&boot, main), HOST).remove(0);
    let plan = plan.unwrap().1;
    assert_eq!((budget(&plan).blocks, budget(&plan).lane_window), (300, 0));
    assert_eq!(lane_deferred(budget(&plan)).unwrap(), 0);
}

#[test]
fn the_model_measurement_decides_whatever_the_native_estimate_leaves() {
    let boot = boot_plan();
    let want = device_bytes(&boot, 300, 0);
    let checkpoint = budget(&boot).checkpoint_bytes as u64;
    // The preflight figures would leave 8 GiB here, and nothing at all in the second case.
    let (wide, _) = with_room(&boot, 8 * GIB);
    let full = LoadedMemory {
        free_bytes: 0,
        ..wide
    };
    for mem in [wide, full] {
        let table = HostKvFitTable::for_plan(&boot).unwrap();
        let mut loads = [(); RANKS].map(|()| (mem, with_room(&boot, 8 * GIB).1));
        loads[2].1.device_bytes = want;
        loads[1].1.checkpoint_bytes = checkpoint + 4096;
        let (joined, _) = join_all(&table, loads.map(Ok), Ok(HOST));
        for plan in joined.into_iter().map(|j| j.unwrap().1) {
            let common = budget(&plan);
            assert_eq!(common.blocks, 300);
            assert!(common.device_bytes_per_rank <= want);
            assert_eq!(common.checkpoint_bytes as u64, checkpoint + 4096);
        }
    }
}

#[test]
fn capture_room_counts_resident_bytes_once_and_leaves_the_rest_to_the_lane() {
    // Main and the Lane's share of the pool are resident, plus 30 bytes of native buffers.
    assert_eq!(room_after_capture(200, 70, 100, 8), 70 + 100 + 8);
    // Less was allocated than charged. Do not invent the difference.
    assert_eq!(room_after_capture(200, 150, 100, 8), 200 + 8);
    // Another process released memory meanwhile.
    assert_eq!(room_after_capture(200, 220, 100, 8), 220 + 8);
}

#[test]
fn verify_rejects_a_rank_that_differs_from_the_common_plan() {
    let boot = boot_plan();
    let table = HostKvFitTable::for_plan(&boot).unwrap();
    let mem = with_room(&boot, 8 * GIB);
    let plan = load_all(&table, mem, HOST).remove(0).unwrap().1;
    let good = captured(&plan);
    for rank in 0..RANKS - 1 {
        table.record(rank, good);
    }
    let error = table.verify().unwrap_err().to_string();
    assert!(error.contains("rank 3 did not finish"), "{error}");
    table.record(
        3,
        Captured {
            blocks: good.blocks - 1,
            ..good
        },
    );
    let error = table.verify().unwrap_err().to_string();
    assert!(
        error.contains("rank 3 allocated 511 KV blocks, not the 512"),
        "{error}"
    );

    // Neither an unavailable Lane nor an oversized optional snapshot fails Main.
    table.record(
        3,
        Captured {
            free_bytes: 0,
            checkpoint_bytes: HOST,
            ..good
        },
    );
    let committed = table.verify().unwrap();
    assert!(budget(&plan).snapshot_bytes > 0);
    assert_eq!(budget(&committed).snapshot_bytes, 0);
    assert_eq!(budget(&committed).checkpoint_bytes as u64, HOST);
}

#[test]
fn wake_keeps_the_committed_blocks_or_fails_without_changing_the_plan() {
    let (table, plan) = booted();
    let need = device_bytes(&plan, 300, 0);
    for (room, host, reason) in [
        (device_bytes(&plan, 299, 0), HOST, "Device permits 299"),
        (need, 64 << 20, "RAM budget 67108864 B is below"),
        (need - 1, HOST, "Device permits 299"),
    ] {
        table.begin_wake(Some(0));
        for error in load_all(&table, with_room(&plan, room), host)
            .into_iter()
            .map(Result::unwrap_err)
        {
            assert!(error.to_string().contains("Wake"), "{error:#}");
            assert!(error.to_string().contains(reason), "{error:#}");
        }
        let kept = table.0.lock().plan.clone();
        assert_eq!(budget(&kept).blocks, 300);
        assert_eq!(budget(&kept).host_pages, budget(&plan).host_pages);
    }

    // A retry with less host RAM and more device memory: same blocks, other optional sizes.
    table.begin_wake(Some(0));
    let mem = with_room(&plan, device_bytes(&plan, 300, 7));
    let woken = load_all(&table, mem, HOST - (HOST >> 2)).remove(0);
    let woken = woken.unwrap().1;
    assert_eq!(
        (budget(&woken).blocks, budget(&woken).extra_slots),
        (300, 7)
    );
    assert!(budget(&woken).host_pages < budget(&plan).host_pages);
    assert!(budget(&woken).snapshot_bytes < budget(&plan).snapshot_bytes);
    capture_all(&table, captured(&woken));
    table.verify().unwrap();

    // More memory never raises the commitment. A lost Lane gives its window back for good.
    for lane in [None, Some(0)] {
        table.begin_wake(lane);
        let rank_plan = table.rank_plan();
        assert!(!rank_plan.prefill_lane.enabled);
        assert_eq!(rank_plan.prefill_lane.estimated_vram_reserve_bytes, 0);
        let woken = load_all(&table, with_room(&plan, 8 * GIB), HOST).remove(0);
        let woken = woken.unwrap().1;
        assert_eq!(
            (budget(&woken).blocks, budget(&woken).lane_window),
            (300, 0)
        );
        assert!(!woken.prefill_lane.enabled);
        capture_all(&table, captured(&woken));
        table.verify().unwrap();
    }
}

#[test]
fn wake_lends_only_the_extra_slots_of_the_new_pool() {
    use super::super::hostkv_lend::HostKvLend;
    let (table, plan) = booted();
    for extra in [0, 7, 7, 0] {
        table.begin_wake(Some(0));
        let room = with_room(&plan, device_bytes(&plan, 300, extra));
        let woken = load_all(&table, room, HOST).remove(0).unwrap().1;
        capture_all(&table, captured(&woken));
        let current = table.verify().unwrap();
        assert_eq!(
            HostKvLend::for_plan(&current),
            HostKvLend::new(extra as usize)
        );
    }
}

/// The pool of the Main runner includes the Lane's window. It must not be asked for again.
#[test]
fn the_lane_needs_only_its_reserve_and_what_is_not_allocated_yet() {
    let (table, plan) = booted();
    let layout = *budget(&plan).layout().unwrap();
    let share =
        budget(&plan).device_bytes_per_rank - without_lane(&layout).device(300, 0).unwrap().total();
    let deferred = lane_deferred(budget(&plan)).unwrap();
    assert!(0 < deferred && deferred < share);

    let need = plan.prefill_lane.estimated_vram_reserve_bytes as u64 + deferred;
    let tightest = |free_bytes| {
        let on_rank = |free_bytes| Captured {
            free_bytes,
            ..captured(&plan)
        };
        capture_all(&table, on_rank(8 * GIB));
        table.record(2, on_rank(free_bytes));
        table.verify().unwrap();
        table.admit_lane()
    };
    tightest(need).unwrap();
    let error = tightest(need - 1).unwrap_err().to_string();
    assert!(error.contains("rank 2"), "{error}");
}

/// Sessions and communicators of a sleeping Lane are missing from the free memory of a wake.
#[test]
fn wake_takes_the_kept_part_of_the_lane_off_its_reserve_and_the_ceiling() {
    let (table, plan) = booted();
    let boot = table.rank_plan();
    let reserve = boot.prefill_lane.estimated_vram_reserve_bytes as u64;
    let kept = reserve / 4;
    table.begin_wake(Some(kept));
    let wake = table.rank_plan();
    assert!(wake.prefill_lane.enabled);
    assert_eq!(
        wake.prefill_lane.estimated_vram_reserve_bytes as u64,
        reserve - kept
    );
    assert_eq!(
        boot.vram.usable_vram_bytes - wake.vram.usable_vram_bytes,
        kept
    );
    // Both are for this wake only, and the runner gets what the measurement used.
    let mem = with_room(&plan, device_bytes(&plan, 300, 0));
    let woken = load_all(&table, mem, HOST).remove(0).unwrap().1;
    assert_eq!(woken.prefill_lane, wake.prefill_lane);
    assert!(woken.vram.usable_vram_bytes <= wake.vram.usable_vram_bytes);
    let need = reserve - kept + lane_deferred(budget(&woken)).unwrap();
    for (free_bytes, fits) in [(need, true), (need - 1, false)] {
        let now = Captured {
            free_bytes,
            ..captured(&woken)
        };
        capture_all(&table, now);
        table.verify().unwrap();
        assert_eq!(table.admit_lane().is_ok(), fits);
    }
    // A figure above the reserve, such as memory another process took, is capped.
    table.begin_wake(Some(2 * reserve));
    let wake = table.rank_plan();
    assert_eq!(wake.prefill_lane.estimated_vram_reserve_bytes, 0);
    assert_eq!(
        wake.vram.usable_vram_bytes,
        boot.vram.usable_vram_bytes - reserve
    );
    table.begin_wake(Some(0));
    assert_eq!(table.rank_plan().prefill_lane, boot.prefill_lane);
    assert_eq!(least_taken(&[9, 9], &[4, 6]), 3);
    assert_eq!(least_taken(&[9, 9], &[4, 12]), 0);
}

fn scheduler_config(plan: &SM70ExecutionPlan) -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: 2,
        prefill_chunk: 64,
        max_context: CONTEXT,
        vocab_size: 64,
        hidden_size: 4,
        allow_prefix_reuse_base: true,
        has_gdn: false,
        model_family: plan.model_family,
        hicache_cpu_gb: 0.0,
        configured_mtp_steps: 0,
        spec_dynamic: false,
        uses_ngram_drafter: false,
        tp_size: RANKS,
        dcp_size: 2,
        eos_token_ids: vec![63],
        prefill_lane: None,
        scheduler_policy: plan.scheduler,
    }
}

/// One rank fails the check after capture: all ranks sleep again, and the next wake works.
#[test]
fn a_failed_check_returns_to_sleep_and_can_be_retried() {
    let (table, plan) = booted();
    let mut shared = SharedState::new(EngineStats::default());
    shared.hostkv_fit = Some(table.clone());
    let shared = Arc::new(shared);
    let asleep = SleepState::Sleeping {
        freed_vram_bytes: 1,
    };
    *shared.sleep_state.write() = asleep;
    shared.sleeping.store(true, Ordering::SeqCst);

    let sched_cfg = scheduler_config(&plan);
    let mut scheduler = sched_cfg.build(300, 8, 0, 9, 0, 0, 0, 0);
    let barrier = Arc::new(Barrier::new(RANKS));
    let slept = Arc::new(AtomicUsize::new(0));
    let (mut txs, mut rxs, mut workers) = (Vec::new(), Vec::new(), Vec::new());
    for rank in 0..RANKS {
        let (tx, commands) = mpsc::channel();
        let (done, rx) = mpsc::channel();
        txs.push(tx);
        rxs.push(rx);
        let (table, barrier, slept) = (table.clone(), barrier.clone(), slept.clone());
        let mem = with_room(&plan, 8 * GIB);
        workers.push(thread::spawn(move || {
            let mut wakes = 0;
            for command in commands {
                let result = match command {
                    WorkerCmd::Wake => {
                        wakes += 1;
                        let probe = |_| Ok((HOST, BackendCapabilities::default()));
                        let joined = table.join(rank, &barrier, Ok(((), mem.0, mem.1)), probe);
                        let mut now = captured(&joined.unwrap().1);
                        now.blocks -= usize::from(wakes == 1 && rank == 2);
                        table.record(rank, now);
                        WorkerResult::Woken(Box::new(RankInitReport {
                            rank,
                            usable_kv_blocks: 300,
                            l1_hot_kv_blocks: 300,
                            usable_gdn_slots: 8,
                            ..Default::default()
                        }))
                    }
                    WorkerCmd::StartHostKv(_, reply) => {
                        assert_eq!(wakes, 2);
                        reply.send(Ok(())).unwrap();
                        continue;
                    }
                    WorkerCmd::Sleep => {
                        slept.fetch_add(1, Ordering::SeqCst);
                        WorkerResult::Slept {
                            freed_vram_bytes: 1,
                            remaining_vram_bytes: 0,
                        }
                    }
                    _ => break,
                };
                done.send(Ok(result)).unwrap();
            }
        }));
    }

    let (mut is_sleeping, mut metrics) = (true, LoopMetrics::new());
    let mut wake = || {
        let (reply_tx, reply) = mpsc::channel();
        shared
            .push_control_cmd(ControlCmd::Wake { reply_tx })
            .unwrap();
        assert!(run_sleeping_iteration(
            &shared,
            &sched_cfg,
            &mut scheduler,
            &mut None,
            &txs,
            &rxs,
            &mut Vec::new(),
            &mut Vec::new(),
            &mut 0,
            &mut 0,
            &mut Default::default(),
            &mut metrics,
            &mut is_sleeping,
        ));
        (reply.recv().unwrap(), is_sleeping)
    };
    let (reply, sleeping) = wake();
    let error = reply.unwrap_err().to_string();
    assert!(error.contains("rank 2 allocated 299"), "{error}");
    assert!(sleeping && shared.sleeping.load(Ordering::SeqCst));
    assert_eq!(*shared.sleep_state.read(), asleep);
    assert_eq!(slept.load(Ordering::SeqCst), RANKS);

    let (reply, sleeping) = wake();
    assert!(!reply.unwrap().sleeping && !sleeping);
    assert_eq!(*shared.sleep_state.read(), SleepState::Awake);
    assert_eq!(slept.load(Ordering::SeqCst), RANKS);
    assert_eq!(scheduler.kv_blocks_total(), 300);
    drop(txs);
    for worker in workers {
        worker.join().unwrap();
    }
}

#[test]
fn each_wake_starts_the_published_counters_at_zero() {
    let (_, plan) = booted();
    let layout = onecat_models::HostKvSnapshotLayout {
        state_bytes: budget(&plan).checkpoint_bytes,
        draft_window_pages: 0,
        index_layers: 12,
        index_block_bytes_per_layer: 8,
        index_page_bytes: 96,
    };
    let history = HistoryConfig::new(layout, budget(&plan)).unwrap();
    let reports: Vec<_> = (0..RANKS)
        .map(|rank| RankInitReport {
            rank,
            history: Some(history),
            usable_kv_blocks: 300,
            l1_hot_kv_blocks: 300,
            usable_gdn_slots: 8,
            num_gdn_prefix_slots: 2,
            gdn_prefix_slot_start: 9,
            ..Default::default()
        })
        .collect();
    let sched_cfg = SchedulerRebuildConfig {
        has_gdn: true,
        ..scheduler_config(&plan)
    };
    let mut scheduler = sched_cfg.build(300, 8, 2, 9, 0, 0, 0, 0);
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let mut metrics = LoopMetrics::new();
    let mut published = |scheduler: &_| {
        metrics.publish(&shared, scheduler, 0);
        shared.snapshot_stats().hostkv
    };
    let wake = |scheduler: &mut _| {
        let (mut buckets, mut mtp) = (Vec::new(), Vec::new());
        apply_wake_reports(
            &reports,
            &sched_cfg,
            scheduler,
            &mut buckets,
            &mut mtp,
            &mut 0,
            &mut 0,
        )
        .unwrap();
    };

    wake(&mut scheduler);
    let fresh = published(&scheduler).unwrap();
    assert_eq!(fresh.ram_budget_bytes, budget(&plan).host_budget_bytes);
    // Two of the four ranks store each block: K and V rows of 256 one-byte values plus scales.
    let page = 2 * 16 * (256 + 4);
    assert_eq!(fresh.kv_page_bytes, 2 * 12 * page);
    assert_eq!(
        fresh.ram_kv_bytes,
        2 * budget(&plan).host_pages as u64 * fresh.kv_page_bytes
    );
    scheduler.hostkv_bytes_copied(0, true, 9);
    scheduler.hostkv_note_error();
    let used = published(&scheduler).unwrap();
    assert_eq!((used.save.copy.copied_bytes, used.prefix.errors), (9, 1));

    // Asleep there is no history to describe. Zeros would look like an idle, empty one.
    scheduler.release_hostkv();
    assert_eq!(published(&scheduler), None);
    wake(&mut scheduler);
    assert_eq!(published(&scheduler), Some(fresh));
}

#[test]
fn capture_only_credits_mapped_pages_and_starts_with_the_tighter_cap() {
    let boot = boot_plan();
    let table = HostKvFitTable::for_plan(&boot).unwrap();
    let mem = with_room(&boot, device_bytes(&boot, 300, 0));
    let loaded = load_all(&table, mem, HOST).remove(0).unwrap().1;
    capture_all(&table, captured(&loaded));
    let old = budget(&loaded);
    let layout = old.layout().unwrap();
    let (blocks, pages) = (old.blocks as u64, old.host_pages as u64);
    let host = layout.host(blocks, pages).unwrap();
    let fixed = host.total() * RANKS as u64;
    let mapped = host.kv * RANKS as u64;
    // Even after giving up all optional storage, one missing byte is fatal.
    let err = table.finish(
        |_, live| Ok(fixed - live - 1),
        |_| panic!("premature start"),
    );
    assert!(err.unwrap_err().to_string().contains("after graph capture"));

    let headroom = 64 << 20;
    let state = old.checkpoint_bytes as u64;
    let (payload, segments) = layout.snapshot_capacity(blocks, pages, headroom, state);
    let n = segments.unwrap().count(old.host_pages) as u64;
    let slabs = payload - n * state;
    assert!(payload > headroom);
    assert!(slabs + layout.snapshot_metadata(slabs, state) + layout.mapped_metadata(n) <= headroom);
    let new_limit = fixed + headroom * RANKS as u64;
    assert!(new_limit < old.host_budget_bytes);
    let fit = table
        .finish(
            |gib, live| {
                assert_eq!(gib, 2.0);
                assert_eq!(live, mapped);
                Ok(new_limit - live)
            },
            |adjusted| {
                assert_eq!(adjusted.pageable_bytes() as u64, slabs);
                assert_eq!(adjusted.host_budget_bytes, new_limit);
                assert_eq!(adjusted.host_pages, old.host_pages);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(budget(&fit).blocks, old.blocks);
    assert_eq!(budget(&fit).snapshot_bytes as u64, payload);
    assert_eq!(budget(&table.rank_plan()).host_budget_bytes, new_limit);
}
