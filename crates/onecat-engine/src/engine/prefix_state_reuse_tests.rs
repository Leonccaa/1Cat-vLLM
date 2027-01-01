// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Prefix reuse for families whose per-sequence state lives outside the KV blocks: the same prompt
// must reach the same state with and without a prefix-cache hit, also with 0 snapshot slots.

use std::collections::HashMap;

use onecat_ops::DeviceInfo;
use onecat_plan::{EngineConfig, ModelConfig, ModelFamily, PdRole, SM70ExecutionPlan};
use serde_json::json;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::host_kv_slab::SchedulerRebuildConfig;
use super::pd_api::build_pp_scheduler;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};
use crate::scheduler::{ContinuousScheduler, ScheduledStep, ScheduledWork};

const EOS: i32 = 63;
const ACTIVE_STATE_SLOTS: usize = 4;
const KV_BLOCKS: usize = 64;

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn deepseek_v41_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280,
        "hidden_size": 5120,
        "intermediate_size": 12288,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "head_dim": 192,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 1536
    }))
    .unwrap()
}

/// Hybrid GDN layout: three linear-attention layers per full-attention layer.
fn qwen4_gdn_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "eos_token_id": 248044
        }
    }))
    .unwrap()
}

fn qwen2_dense_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 152064,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": false
    }))
    .unwrap()
}

/// A resolved plan only supplies the scheduler sizes `build_pp_scheduler` reads.
fn pp_plan(pd_role: PdRole) -> SM70ExecutionPlan {
    let gib = 1024u64 * 1024 * 1024;
    let device = DeviceInfo {
        device_id: 0,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * gib,
        free_vram_bytes: Some(31 * gib),
        nvlink_peers_mask: 0,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".to_string(),
    };
    let one_gpu = EngineConfig {
        stage_layout: onecat_plan::StageLayout::uniform(1, 1).unwrap(),
        ..EngineConfig::default()
    };
    let mut plan = SM70ExecutionPlan::resolve_for_arch(
        onecat_plan::ArchBackend::Sm70,
        &one_gpu,
        &[device],
        &qwen2_dense_cfg(),
    )
    .unwrap();
    plan.enable_prefix_cache = true;
    plan.stage_layout = onecat_plan::StageLayout::uniform(plan.tp_size(), 2).unwrap();
    plan.max_concurrency = ACTIVE_STATE_SLOTS;
    plan.scheduler.pd_role = pd_role;
    plan
}

fn scheduler_config(model_cfg: &ModelConfig) -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: ACTIVE_STATE_SLOTS,
        prefill_chunk: 64,
        max_context: 4096,
        vocab_size: 64,
        hidden_size: 4,
        allow_prefix_reuse_base: true,
        // Same derivation as `OnecatEngine::start_with_scheduler_config`.
        has_gdn: model_cfg.has_recurrent_prefix_state(),
        model_family: model_cfg.family,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        configured_mtp_steps: 0,
        uses_ngram_drafter: false,
        tp_size: 1,
        dcp_size: 1,
        eos_token_ids: vec![EOS],
        prefill_lane: None,
        scheduler_policy: Default::default(),
    }
}

fn single_node_scheduler(model_cfg: &ModelConfig, num_prefix_slots: usize) -> ContinuousScheduler {
    scheduler_config(model_cfg).build(
        KV_BLOCKS,
        ACTIVE_STATE_SLOTS,
        num_prefix_slots,
        (ACTIVE_STATE_SLOTS + 1) as i32,
        0,
        0,
        0,
        0,
    )
}

/// Stand-in for a model whose state is not stored in KV blocks (DeepSeek-V4.1 window ring and
/// compressor state, GDN, SConv): every state slot folds the tokens it has consumed, and the
/// sampled token is read from that state.
#[derive(Default)]
struct StatefulModel {
    slots: HashMap<i32, u64>,
    host_states: HashMap<usize, u64>,
    spill: HashMap<usize, u64>,
    host_blocks: HashMap<usize, (usize, u64)>,
    written: Vec<usize>,
    restored: Vec<(usize, usize)>,
    output_states: Vec<u64>,
}

impl StatefulModel {
    fn copy(&mut self, copies: &[(i32, i32)]) {
        for &(src, dst) in copies {
            let state = self.slots.get(&src).copied().unwrap_or_default();
            self.slots.insert(dst, state);
        }
    }

    fn forward(&mut self, step: &ScheduledStep) -> Vec<i32> {
        for op in &step.hicache_evict_ops {
            if op.l1_block_id == onecat_kv::HICACHE_DROP_GDN_ONLY_L1_BLOCK {
                self.spill.remove(&op.l2_slot_id);
                continue;
            }
            if let Some(state) = op
                .src_state_slab_slot
                .map(|s| self.host_states[&s])
                .or_else(|| op.gdn_snapshot_slot.map(|s| self.slots[&(s as i32)]))
            {
                self.spill.insert(op.l2_slot_id, state);
            }
        }
        for op in &step.hicache_evict_ops {
            if !op.is_drop() && op.l1_block_id != onecat_kv::HICACHE_SKIP_KV_EVICT_L1_BLOCK {
                self.host_blocks
                    .insert(op.l2_slot_id, (op.l1_block_id, op.block_hash));
            }
        }
        for op in &step.hicache_prefetch_ops {
            if let Some(dst) = op.dst_gdn_snapshot_slot {
                self.slots.insert(dst as i32, self.spill[&op.l2_slot_id]);
            }
            let (old, hash) = self.host_blocks[&op.l2_slot_id];
            assert_eq!(hash, op.block_hash);
            self.restored.push((old, op.dst_l1_block_id));
        }
        self.written
            .extend(step.input.slot_mapping.iter().map(|&s| s as usize / 16));
        for op in &step.state_l2_demote_ops {
            self.host_states
                .insert(op.l2_state_slot, self.slots[&(op.src_l1_slot as i32)]);
        }
        for op in &step.state_l2_promote_ops {
            self.slots
                .insert(op.dst_l1_slot as i32, self.host_states[&op.l2_state_slot]);
        }
        let input = &step.input;
        let num_seqs = input.num_seqs as usize;
        assert_eq!(step.seqs.len(), num_seqs);
        assert_eq!(input.state_slots.len(), num_seqs);
        assert_eq!(input.query_start_loc.len(), num_seqs + 1);
        for &slot in &input.reset_state_slots {
            self.slots.insert(slot, 0);
        }
        self.copy(&step.restore_gdn_copies);
        let mut sampled = Vec::with_capacity(num_seqs);
        for (i, seq) in step.seqs.iter().enumerate() {
            let start = input.query_start_loc[i] as usize;
            let end = input.query_start_loc[i + 1] as usize;
            let state = self.slots.entry(input.state_slots[i]).or_default();
            for &tok in &input.token_ids[start..end] {
                *state = state.wrapping_mul(1_000_003).wrapping_add(tok as u64 + 1);
            }
            if seq.produces_output {
                self.output_states.push(*state);
            }
            sampled.push((*state % 50) as i32 + 1);
        }
        self.copy(&step.save_gdn_copies);
        sampled
    }
}

struct RunResult {
    token: i32,
    cached_tokens: usize,
    state: u64,
}

fn run_request(
    sched: &mut ContinuousScheduler,
    model: &mut StatefulModel,
    id: u64,
    prompt: &[i32],
    tok: &Tokenizer,
) -> RunResult {
    let (tx, mut rx) = mpsc::unbounded_channel();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt.to_vec(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: 1,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    });
    let states_before = model.output_states.len();
    while let Some(work) = sched.schedule_next() {
        let ScheduledWork::Standard(step) = work else {
            panic!("only standard steps are expected without speculative decoding");
        };
        let sampled = model.forward(&step);
        sched.commit_step(&step, &sampled, tok);
    }
    let out = rx.try_recv().expect("request must emit its first token");
    assert_eq!(model.output_states.len(), states_before + 1);
    RunResult {
        token: out.token_id,
        cached_tokens: out.cached_tokens,
        state: model.output_states[states_before],
    }
}

fn prompt() -> Vec<i32> {
    (0..70).map(|i| ((i * 7) % 59) + 1).collect()
}

/// Runs the same prompt twice; the second run is where a prefix hit can happen.
fn assert_repeat_matches_cold(mut sched: ContinuousScheduler, label: &str) -> usize {
    let tok = dummy_tokenizer();
    let mut model = StatefulModel::default();
    let cold = run_request(&mut sched, &mut model, 1, &prompt(), &tok);
    assert_eq!(cold.cached_tokens, 0, "{label}: first run is cold");
    let repeat = run_request(&mut sched, &mut model, 2, &prompt(), &tok);
    assert_eq!(
        repeat.state, cold.state,
        "{label}: a prefix hit with {} cached tokens skipped state the KV blocks do not carry",
        repeat.cached_tokens
    );
    assert_eq!(
        repeat.token, cold.token,
        "{label}: same prompt, same greedy token"
    );
    repeat.cached_tokens
}

#[test]
fn single_node_zero_state_slots_disables_prefix_reuse() {
    let dsv41 = deepseek_v41_cfg();
    assert_eq!(dsv41.family, ModelFamily::DeepseekV41);
    let sched = single_node_scheduler(&dsv41, 0);
    let prefix_reuse = sched.prefix_reuse_enabled();
    let cached = assert_repeat_matches_cold(sched, "single node, 0 slots");
    assert_eq!(cached, 0);
    assert!(!prefix_reuse);
}

#[test]
fn single_node_state_slots_keep_prefix_reuse_with_restore() {
    let sched = single_node_scheduler(&deepseek_v41_cfg(), 4);
    assert!(sched.prefix_reuse_enabled());
    let cached = assert_repeat_matches_cold(sched, "single node, 4 slots");
    assert!(cached > 0, "the repeat must hit the prefix cache");
}

#[test]
fn pipeline_zero_state_slots_disables_prefix_reuse() {
    let mut plan = pp_plan(PdRole::Colocated);
    let sched = build_pp_scheduler(
        &deepseek_v41_cfg(),
        &mut plan,
        KV_BLOCKS,
        ACTIVE_STATE_SLOTS,
        0,
        0,
        &[EOS],
    );
    let cached = assert_repeat_matches_cold(sched, "pipeline, 0 slots");
    assert_eq!(cached, 0);
    assert!(!plan.enable_prefix_cache);
}

#[test]
fn pd_decode_local_prefill_does_not_reuse_prefix_without_state() {
    let mut plan = pp_plan(PdRole::Decode);
    let sched = build_pp_scheduler(
        &deepseek_v41_cfg(),
        &mut plan,
        KV_BLOCKS,
        ACTIVE_STATE_SLOTS,
        0,
        0,
        &[EOS],
    );
    let cached = assert_repeat_matches_cold(sched, "PD decode, local prefill");
    assert_eq!(cached, 0);
    // Decode keeps the radix cache for imported KV; only a local prefill must start at 0.
    assert!(plan.enable_prefix_cache);
}

/// What a node reports and pins at startup when prefix reuse depends on state snapshot slots.
mod startup_gates {
    use onecat_plan::{PrefixStateBudget, PrefixStateKind};

    use super::super::host_kv_slab::{prefix_state_restore_note, rank_hicache_slab_enabled};
    use super::super::host_state_slab::rank_state_slab_enabled;
    use super::*;

    const STATE_BYTES: usize = 1024;

    #[test]
    fn zero_state_slots_are_reported_in_a_startup_note() {
        let dsv41 = deepseek_v41_cfg();
        let colocated = pp_plan(PdRole::Colocated);
        let note = prefix_state_restore_note(&dsv41, &colocated, 0)
            .expect("0 snapshot slots with the prefix cache requested must be reported");
        assert!(note.starts_with("Prefix cache is off for "), "{note}");
        assert!(prefix_state_restore_note(&dsv41, &colocated, 4).is_none());
        // A PD decode node resolves 0 slots by design and keeps its radix cache.
        assert!(prefix_state_restore_note(&dsv41, &pp_plan(PdRole::Decode), 0).is_none());
        // GDN models already report 0 slots in the tight-capacity warning.
        assert!(prefix_state_restore_note(&qwen4_gdn_cfg(), &colocated, 0).is_none());
        // Pure attention has no state to restore.
        assert!(prefix_state_restore_note(&qwen2_dense_cfg(), &colocated, 0).is_none());
        let mut cache_off = pp_plan(PdRole::Colocated);
        cache_off.enable_prefix_cache = false;
        assert!(prefix_state_restore_note(&dsv41, &cache_off, 0).is_none());
    }

    fn l2_plan() -> SM70ExecutionPlan {
        let mut plan = pp_plan(PdRole::Colocated);
        plan.hicache_cpu_gb = 1.0;
        plan.prefix_state = PrefixStateBudget {
            kind: PrefixStateKind::Recurrent,
            host_bytes_per_slot: STATE_BYTES as u64,
            l2_host_slots: 8,
            l2_host_bytes_per_rank: 8 * STATE_BYTES as u64,
            ..PrefixStateBudget::default()
        };
        plan
    }

    #[test]
    fn zero_state_slots_pin_no_l2_host_slabs() {
        let plan = l2_plan();
        let dsv41 = deepseek_v41_cfg();
        assert!(!rank_hicache_slab_enabled(&plan, &dsv41, 0, STATE_BYTES));
        assert!(!rank_state_slab_enabled(&plan, &dsv41, 0, STATE_BYTES));
        assert!(rank_hicache_slab_enabled(&plan, &dsv41, 4, STATE_BYTES));
        assert!(rank_state_slab_enabled(&plan, &dsv41, 4, STATE_BYTES));
        // A HiCache block could not carry state the runner cannot offload.
        assert!(!rank_hicache_slab_enabled(&plan, &dsv41, 4, 0));
        assert!(!rank_state_slab_enabled(&plan, &dsv41, 4, 0));
        // Pure attention needs no state slots for the HiCache and has no state slab.
        let dense = qwen2_dense_cfg();
        assert!(rank_hicache_slab_enabled(&plan, &dense, 0, 0));
        assert!(!rank_state_slab_enabled(&plan, &dense, 0, 0));
    }
}

#[test]
fn spare_active_ram_preserves_a_prefix_after_virtual_block_reuse() {
    let tok = dummy_tokenizer();
    let mut plan = pp_plan(PdRole::Colocated);
    plan.stage_layout = onecat_plan::StageLayout::uniform(plan.tp_size(), 1).unwrap();
    plan.host_kv = onecat_plan::HostKvPlan {
        mode: onecat_plan::HostKvTierMode::UnifiedActiveSparse,
        total_host_ram_bytes: 512 * 1024,
        active_host_bytes_per_rank: 384 * 1024,
        prefix_hicache_bytes_per_rank: 128 * 1024,
        total_virtual_blocks: 12,
        l1_hot_virtual_blocks: 4,
        kv_replica_group_size: 1,
        ..Default::default()
    };
    plan.prefix_state.l2_host_bytes_per_rank = 128 * 1024;
    plan.prefix_state.l2_host_slots = 8;
    for dcp in [1, 2] {
        // Ample room, evicted history, less than one checkpoint, and no spare RAM.
        for (used_kib, hits) in [(128, 3), (256, 0), (264, 0), (384, 0)] {
            let mut cfg = scheduler_config(&qwen4_gdn_cfg());
            cfg.dcp_size = dcp;
            cfg.prefill_chunk = 48;
            cfg.tp_size = dcp;
            plan.host_kv.total_host_ram_bytes = dcp as u64 * 512 * 1024;
            let bytes = super::host_kv_slab::effective_prefix_hicache_bytes(
                &plan,
                dcp,
                Some(used_kib * 1024),
            );
            assert_eq!(bytes, (384 - used_kib) * 1024);
            let (kv, slots) = super::host_kv_slab::hicache_limits(bytes, 16384, 1, true);
            let mut sched = cfg.build_tiered(12, 4, kv, 4, 2, 5, 0, 0, 4096, slots, 8);
            let mut model = StatefulModel::default();
            let a = &prompt()[..49];
            let cold = run_request(&mut sched, &mut model, 1, a, &tok);
            let old: Vec<_> = model.written.drain(..).step_by(16).take(3).collect();
            let end = if used_kib == 256 { 17 } else { 5 };
            for id in 2..=end {
                run_request(&mut sched, &mut model, id, &[id as i32; 49], &tok);
            }
            assert_eq!(old.len(), 3);
            assert!(old.iter().all(|b| model.written.contains(b)));
            let warm = run_request(&mut sched, &mut model, end + 1, a, &tok);
            assert_eq!(warm.state, cold.state);
            assert_eq!(warm.cached_tokens, hits * 16, "used={used_kib} dcp={dcp}");
            assert_eq!(sched.hicache_metrics().l2_prefetch_hits, hits as u64);
            assert_eq!(model.restored.len(), hits);
            for (&expected, &(src, dst)) in old.iter().zip(&model.restored) {
                assert_eq!(src, expected);
                assert_ne!(src, dst);
                assert_eq!(src % dcp, dst % dcp);
            }
        }
    }
}

#[test]
fn the_state_tier_takes_evictions_before_the_single_spill_slot() {
    let tok = dummy_tokenizer();
    // The same long prompt fits both evicted states in the larger state tier.
    // With one host slot the older checkpoint must survive in HiCache instead.
    for (gpu, host, lengths, spills) in [
        (2, 8, &[177][..], 0),
        (2, 1, &[177][..], 1),
        (1, 1, &[17, 17][..], 1),
    ] {
        let mut cfg = scheduler_config(&qwen4_gdn_cfg());
        cfg.prefill_chunk = 16;
        let mut sched = cfg.build_tiered(12, 4, 16384, 4, gpu, 5, 0, 0, 4096, 1, host);
        let mut model = StatefulModel::default();
        let cold = run_request(&mut sched, &mut model, 1, &[1; 17], &tok);
        for (i, &len) in lengths.iter().enumerate() {
            run_request(
                &mut sched,
                &mut model,
                2 + i as u64,
                &vec![2 + i as i32; len],
                &tok,
            );
        }
        let warm = run_request(&mut sched, &mut model, 9, &[1; 17], &tok);
        assert_eq!(model.spill.len(), spills);
        assert_eq!(warm.cached_tokens, 16);
        assert_eq!(warm.state, cold.state);
    }
}

#[test]
fn only_kv_bytes_are_shared_by_replicas() {
    use super::host_kv_slab::{effective_prefix_hicache_bytes, hicache_limits};
    let mut plan = pp_plan(PdRole::Colocated);
    plan.host_kv.total_host_ram_bytes = 2 << 30;
    // Four private state pools and two shared KV slabs.
    let slot = 16 << 20;
    plan.prefix_state.l2_host_slots = 15;
    plan.prefix_state.l2_host_bytes_per_rank = (15 * slot) as u64;
    let spare = effective_prefix_hicache_bytes(&plan, 4, None);
    let (kv, count) = hicache_limits(spare, slot, 2, true);
    assert!(kv > 0 && count > 0);
    assert_eq!(2 * kv + 4 * (15 + count) * slot, 2 << 30);
    assert_eq!(hicache_limits(spare, 0, 2, true), (2 * spare, 0));
}
