// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Safe RAII wrapper over `compiled_runner.h` (ABI 20400).

use std::ffi::CString;
use std::ptr;

use crate::ffi::{
    OnecatCompiledCreateDesc, OnecatCompiledInfo, OnecatCompiledRunner, OnecatCompiledStepDesc,
    OnecatCompiledStepKind, OnecatCompiledStepResult, OnecatDpBatchDesc, OnecatDpSeqDesc,
    OnecatDpSeqOutput, OnecatKvTransferKind, OnecatKvTransferOp, onecat_compiled_create,
    onecat_compiled_destroy, onecat_compiled_kv_transfer, onecat_compiled_step_submit,
    onecat_compiled_step_wait,
};
use crate::{OnecatError, Result, check};

/// Typed startup parameters for a whole-step compiled graph backend.
#[derive(Debug, Clone)]
pub struct CompiledCreateParams {
    pub dp_size: u32,
    pub tp_size: u32,
    pub ep_size: u32,
    pub kv_page_tokens: u32,
    pub max_concurrency_per_dp: u32,
    pub max_context: u32,
    pub spec_max_k: u32,
    pub l2_host_kv_gib: u32,
    pub l3_nvme_kv_gib: u32,
    pub model_dir: String,
    pub pack_dir: String,
    pub l3_nvme_dir: Option<String>,
    pub recipe_json: String,
    pub flags: u32,
    pub device_ids: Vec<i32>,
}

/// Safe metadata returned by `onecat_compiled_create`.
#[derive(Debug, Clone)]
pub struct CompiledBackendInfo {
    pub dp_size: u32,
    pub usable_kv_pages_per_dp: u32,
    pub l1_prefix_slots_per_dp: u32,
    pub max_slots_per_dp: u32,
    pub spec_max_k: u32,
    pub vision_ready: bool,
    pub kv_page_tokens: u32,
    pub max_prefill_tokens_per_dp: u32,
    pub l2_host_kv_bytes: u64,
    pub decode_buckets: Vec<u32>,
}

/// Safe owned per-DP batch payload submitted in lockstep.
#[derive(Debug, Clone, Default)]
pub struct CompiledDpBatch {
    pub dp_rank: u32,
    pub seqs: Vec<OnecatDpSeqDesc>,
    pub token_ids: Vec<i32>,
    pub kv_page_ids: Vec<i32>,
}

/// Safe owned lockstep step submission across `dp_size` replicas.
#[derive(Debug, Clone)]
pub struct CompiledStepRequest {
    pub step_kind: OnecatCompiledStepKind,
    pub step_id: u64,
    pub active_dp_mask: u32,
    pub spec_k: u32,
    pub flags: u32,
    pub dp_batches: Vec<CompiledDpBatch>,
}

/// Safe owned KV tiering / cross-DP migration op.
#[derive(Debug, Clone)]
pub struct CompiledKvTransfer {
    pub kind: OnecatKvTransferKind,
    pub src_dp: u32,
    pub dst_dp: u32,
    pub src_slot: i32,
    pub dst_slot: i32,
    pub prefix_hash: u64,
    pub src_pages: Vec<i32>,
    pub dst_pages: Vec<i32>,
    pub pd_params: [u32; 3],
}

/// Safe output returned by `CompiledRunner::wait_step`.
#[derive(Debug, Clone, Default)]
pub struct CompiledStepOutcome {
    pub step_id: u64,
    pub outputs: Vec<OnecatDpSeqOutput>,
    pub device_step_ms: f64,
    pub comm_ms: f64,
    pub bucket_used: u32,
}

/// RAII handle wrapping an opaque `OnecatCompiledRunner` loaded from `lib1cat_<arch>.so`.
pub struct CompiledRunner {
    raw: OnecatCompiledRunner,
    info: CompiledBackendInfo,
}

// SAFETY: `OnecatCompiledRunner` implementations synchronize internal device/IPC queues.
unsafe impl Send for CompiledRunner {}
unsafe impl Sync for CompiledRunner {}

impl CompiledRunner {
    pub fn create(params: &CompiledCreateParams) -> Result<Self> {
        let c_model = CString::new(params.model_dir.as_str())
            .map_err(|_| OnecatError::InvalidArg("model_dir contains NUL byte".to_owned()))?;
        let c_pack = CString::new(params.pack_dir.as_str())
            .map_err(|_| OnecatError::InvalidArg("pack_dir contains NUL byte".to_owned()))?;
        let c_nvme = match params.l3_nvme_dir.as_deref() {
            Some(s) if !s.is_empty() => Some(CString::new(s).map_err(|_| {
                OnecatError::InvalidArg("l3_nvme_dir contains NUL byte".to_owned())
            })?),
            _ => None,
        };
        let c_recipe = CString::new(params.recipe_json.as_str())
            .map_err(|_| OnecatError::InvalidArg("recipe_json contains NUL byte".to_owned()))?;

        let world = (params.dp_size.max(1) * params.tp_size.max(1)) as usize;
        let mut packed_mods: u64 = 0;
        if params.device_ids.len() == world {
            packed_mods = (1u64 << 63) | 0x7FFF_FFFF_FFFF_FFFFu64;
            for (i, &dev) in params.device_ids.iter().take(7).enumerate() {
                let shift = i * 8;
                packed_mods =
                    (packed_mods & !(0xFFu64 << shift)) | (((dev.max(0) as u8) as u64) << shift);
            }
            if params.device_ids.len() >= 8 {
                packed_mods = (packed_mods & !(0x7Fu64 << 56))
                    | ((((params.device_ids[7].max(0) as u8) & 0x7F) as u64) << 56);
            }
        }
        let desc = OnecatCompiledCreateDesc {
            struct_size: std::mem::size_of::<OnecatCompiledCreateDesc>() as u32,
            dp_size: params.dp_size,
            tp_size: params.tp_size,
            ep_size: params.ep_size,
            kv_page_tokens: params.kv_page_tokens,
            max_concurrency_per_dp: params.max_concurrency_per_dp,
            max_context: params.max_context,
            spec_max_k: params.spec_max_k,
            l2_host_kv_gib: params.l2_host_kv_gib,
            l3_nvme_kv_gib: params.l3_nvme_kv_gib,
            recipe_json_len: params.recipe_json.len() as u32,
            flags: params.flags,
            model_dir: c_model.as_ptr(),
            pack_dir: c_pack.as_ptr(),
            l3_nvme_dir: c_nvme.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
            recipe_json: c_recipe.as_ptr(),
            reserved: [packed_mods, 0, 0, 0, 0, 0, 0, 0],
        };

        let mut raw = OnecatCompiledRunner(ptr::null_mut());
        let mut raw_info = OnecatCompiledInfo::default();
        check(unsafe { onecat_compiled_create(&desc, &mut raw, &mut raw_info) })?;
        if raw.0.is_null() {
            return Err(OnecatError::InvalidArg(
                "onecat_compiled_create returned NULL runner".to_owned(),
            ));
        }

        let nb = (raw_info.num_decode_buckets as usize).min(raw_info.decode_buckets.len());
        let info = CompiledBackendInfo {
            dp_size: raw_info.dp_size,
            usable_kv_pages_per_dp: raw_info.usable_kv_pages_per_dp,
            l1_prefix_slots_per_dp: raw_info.l1_prefix_slots_per_dp,
            max_slots_per_dp: raw_info.max_slots_per_dp,
            spec_max_k: raw_info.spec_max_k,
            vision_ready: raw_info.vision_ready != 0,
            kv_page_tokens: raw_info.kv_page_tokens,
            max_prefill_tokens_per_dp: raw_info.reserved[0] as u32,
            l2_host_kv_bytes: raw_info.reserved[2],
            decode_buckets: raw_info.decode_buckets[..nb].to_vec(),
        };
        Ok(Self { raw, info })
    }

    #[inline]
    pub fn info(&self) -> &CompiledBackendInfo {
        &self.info
    }

    pub fn kv_transfer(&self, ops: &[CompiledKvTransfer]) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let mut raw_ops = Vec::with_capacity(ops.len());
        for op in ops {
            let num_pages = op.src_pages.len().max(op.dst_pages.len()) as u32;
            raw_ops.push(OnecatKvTransferOp {
                kind: op.kind as u32,
                src_dp: op.src_dp,
                dst_dp: op.dst_dp,
                src_slot: op.src_slot,
                dst_slot: op.dst_slot,
                num_pages,
                prefix_hash: op.prefix_hash,
                src_pages: if op.src_pages.is_empty() {
                    ptr::null()
                } else {
                    op.src_pages.as_ptr()
                },
                dst_pages: if op.dst_pages.is_empty() {
                    ptr::null()
                } else {
                    op.dst_pages.as_ptr()
                },
                reserved: [op.pd_params[0], op.pd_params[1], op.pd_params[2], 0u32],
            });
        }
        check(unsafe {
            onecat_compiled_kv_transfer(self.raw, raw_ops.as_ptr(), raw_ops.len() as u32)
        })
    }

    pub fn submit_step(&self, req: &CompiledStepRequest) -> Result<()> {
        let mut raw_batches = Vec::with_capacity(req.dp_batches.len());
        for b in &req.dp_batches {
            raw_batches.push(OnecatDpBatchDesc {
                dp_rank: b.dp_rank,
                num_seqs: b.seqs.len() as u32,
                total_tokens: b.token_ids.len() as u32,
                kv_pages_len: b.kv_page_ids.len() as u32,
                seqs: if b.seqs.is_empty() {
                    ptr::null()
                } else {
                    b.seqs.as_ptr()
                },
                token_ids: if b.token_ids.is_empty() {
                    ptr::null()
                } else {
                    b.token_ids.as_ptr()
                },
                kv_page_ids: if b.kv_page_ids.is_empty() {
                    ptr::null()
                } else {
                    b.kv_page_ids.as_ptr()
                },
                reserved: [0u32; 4],
            });
        }
        let desc = OnecatCompiledStepDesc {
            struct_size: std::mem::size_of::<OnecatCompiledStepDesc>() as u32,
            step_kind: req.step_kind as u32,
            step_id: req.step_id,
            dp_size: raw_batches.len() as u32,
            active_dp_mask: req.active_dp_mask,
            spec_k: req.spec_k,
            flags: req.flags,
            dp_batches: if raw_batches.is_empty() {
                ptr::null()
            } else {
                raw_batches.as_ptr()
            },
            reserved: [0u64; 8],
        };
        check(unsafe { onecat_compiled_step_submit(self.raw, &desc) })
    }

    pub fn wait_step(&self, max_outputs: usize) -> Result<CompiledStepOutcome> {
        let cap = max_outputs.max(1);
        let mut buf = vec![OnecatDpSeqOutput::default(); cap];
        let mut raw_res = OnecatCompiledStepResult {
            step_id: 0,
            num_outputs: 0,
            capacity_outputs: cap as u32,
            outputs: buf.as_mut_ptr(),
            device_step_ms: 0.0,
            comm_ms: 0.0,
            bucket_used: 0,
            reserved: [0u32; 5],
        };
        check(unsafe { onecat_compiled_step_wait(self.raw, &mut raw_res) })?;
        let n = (raw_res.num_outputs as usize).min(cap);
        buf.truncate(n);
        Ok(CompiledStepOutcome {
            step_id: raw_res.step_id,
            outputs: buf,
            device_step_ms: raw_res.device_step_ms,
            comm_ms: raw_res.comm_ms,
            bucket_used: raw_res.bucket_used,
        })
    }
}

impl Drop for CompiledRunner {
    fn drop(&mut self) {
        if !self.raw.0.is_null() {
            unsafe {
                onecat_compiled_destroy(self.raw);
            }
            self.raw.0 = ptr::null_mut();
        }
    }
}
