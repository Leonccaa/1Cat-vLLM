// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe wrappers for NVLink P2P, DirectPush, P2P-LL, and NCCL collectives.

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_sys::ffi::{
    ONECAT_NCCL_ID_BYTES, OnecatCommRmsNormDesc, OnecatDtype, OnecatP2pArConvRmsNormDesc,
    OnecatStatus, OnecatStream,
};
use onecat_sys::{Comm, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

pub use onecat_sys::ffi::{
    OnecatCommMoeRouteSumRmsNormDesc, OnecatCommPushRmsNormF32Desc,
    OnecatCommQkvRecvSplitRmsNormDesc, OnecatCommSandwichNormDesc, OnecatCommSegmentRmsDesc,
    OnecatCommWideResDesc,
};

// ============================================================================
// DirectPushMailbox (NVLink 1-stage DirectPush mailbox metadata)
// ============================================================================

/// Safe `Send + Sync` descriptor for NVLink DirectPush peer mailbox pointers.
#[derive(Copy, Clone, Debug)]
pub struct DirectPushMailbox {
    pub slot0: [DeviceMutPtr; 3],
    pub slot1: [DeviceMutPtr; 3],
    pub push_gen: DevicePtr,
    pub world_size: i32,
    pub rank: i32,
    pub max_elems: i64,
}

impl DirectPushMailbox {
    /// Queries NVLink DirectPush mailbox pointers; returns `None` if unavailable on this `Comm`.
    pub fn query(comm: &Comm) -> Option<Self> {
        let mut slot0 = [ptr::null_mut(); 3];
        let mut slot1 = [ptr::null_mut(); 3];
        let mut push_gen: *mut u32 = ptr::null_mut();
        let mut world_size: i32 = 0;
        let mut rank: i32 = 0;
        let mut max_elems: i64 = 0;
        let st = unsafe {
            ffi::onecat_comm_get_direct_push_mailbox(
                comm.raw(),
                slot0.as_mut_ptr(),
                slot1.as_mut_ptr(),
                &mut push_gen,
                &mut world_size,
                &mut rank,
                &mut max_elems,
            )
        };
        if st == OnecatStatus::ONECAT_OK && !push_gen.is_null() {
            Some(Self {
                slot0: [
                    DeviceMutPtr::from_raw(slot0[0]),
                    DeviceMutPtr::from_raw(slot0[1]),
                    DeviceMutPtr::from_raw(slot0[2]),
                ],
                slot1: [
                    DeviceMutPtr::from_raw(slot1[0]),
                    DeviceMutPtr::from_raw(slot1[1]),
                    DeviceMutPtr::from_raw(slot1[2]),
                ],
                push_gen: DevicePtr::from_typed(push_gen as *const u32),
                world_size,
                rank,
                max_elems,
            })
        } else {
            None
        }
    }
}

/// Queries NVLink DirectPush mailbox pointers, returning a `Result` error if unsupported.
pub fn get_direct_push_mailbox(comm: &Comm) -> Result<DirectPushMailbox> {
    let mut slot0 = [ptr::null_mut(); 3];
    let mut slot1 = [ptr::null_mut(); 3];
    let mut push_gen: *mut u32 = ptr::null_mut();
    let mut world_size: i32 = 0;
    let mut rank: i32 = 0;
    let mut max_elems: i64 = 0;
    check(unsafe {
        ffi::onecat_comm_get_direct_push_mailbox(
            comm.raw(),
            slot0.as_mut_ptr(),
            slot1.as_mut_ptr(),
            &mut push_gen,
            &mut world_size,
            &mut rank,
            &mut max_elems,
        )
    })?;
    Ok(DirectPushMailbox {
        slot0: [
            DeviceMutPtr::from_raw(slot0[0]),
            DeviceMutPtr::from_raw(slot0[1]),
            DeviceMutPtr::from_raw(slot0[2]),
        ],
        slot1: [
            DeviceMutPtr::from_raw(slot1[0]),
            DeviceMutPtr::from_raw(slot1[1]),
            DeviceMutPtr::from_raw(slot1[2]),
        ],
        push_gen: DevicePtr::from_typed(push_gen as *const u32),
        world_size,
        rank,
        max_elems,
    })
}

// ============================================================================
// P2pLlHandle (RAII Low-Latency NVLink P2P Handle)
// ============================================================================

/// RAII handle for SM70 low-latency NVLink P2P fused collectives (`onecat_p2p_ll_*`).
pub struct P2pLlHandle {
    raw: *mut c_void,
}

unsafe impl Send for P2pLlHandle {}
unsafe impl Sync for P2pLlHandle {}

impl P2pLlHandle {
    pub fn init(comm: &Comm) -> Result<Self> {
        let mut raw: *mut c_void = ptr::null_mut();
        check(unsafe { ffi::onecat_p2p_ll_init(comm.raw(), &mut raw) })?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        !self.raw.is_null()
    }

    #[inline]
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    #[inline]
    pub(crate) fn as_raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn get_bufs(&self, out_bufs: DeviceMutPtr) -> Result<()> {
        check(unsafe { ffi::onecat_p2p_ll_get_bufs(self.raw, out_bufs.as_mut_ptr()) })?;
        Ok(())
    }
}

impl Drop for P2pLlHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_p2p_ll_release(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

// ============================================================================
// Standard Collectives & P2P Send/Recv
// ============================================================================

pub fn get_nccl_unique_id() -> Result<[u8; ONECAT_NCCL_ID_BYTES]> {
    let mut id = [0u8; ONECAT_NCCL_ID_BYTES];
    check(unsafe { ffi::onecat_comm_get_nccl_unique_id(id.as_mut_ptr()) })?;
    Ok(id)
}

#[inline]
pub fn all_reduce(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    count: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_all_reduce(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            count,
            dtype,
            stream,
        )
    })?;
    Ok(())
}

/// Opaque handle returned by [`all_reduce_begin`] and consumed by [`all_reduce_end`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsyncAllReduceToken(u64);

#[inline]
pub fn all_reduce_begin(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    count: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<AsyncAllReduceToken> {
    let mut token = 0u64;
    check(unsafe {
        ffi::onecat_comm_all_reduce_begin(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            count,
            dtype,
            stream,
            &mut token,
        )
    })?;
    Ok(AsyncAllReduceToken(token))
}

/// The exchange of `desc`'s rows with the norms behind it: their partial sums go to the ranks that
/// finish them. [`sandwich_norm_finish`] is next, then [`all_reduce_end`]. `residual_out`, if it is not
/// null, takes the residual of all rows.
#[inline]
pub fn sandwich_norm_begin(
    comm: &Comm,
    desc: &OnecatCommSandwichNormDesc,
    residual_out: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<AsyncAllReduceToken> {
    let mut token = 0u64;
    check(unsafe {
        ffi::onecat_comm_sandwich_norm_begin(
            comm.raw(),
            desc,
            residual_out.as_mut_ptr(),
            stream,
            &mut token,
        )
    })?;
    Ok(AsyncAllReduceToken(token))
}

/// Sums and norms this rank's own rows on `stream` and sends them to all.
#[inline]
pub fn sandwich_norm_finish(
    comm: &Comm,
    token: AsyncAllReduceToken,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_sandwich_norm_finish(comm.raw(), token.0, stream) })?;
    Ok(())
}

#[inline]
pub fn all_reduce_end(comm: &Comm, token: AsyncAllReduceToken, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_comm_all_reduce_end(comm.raw(), token.0, stream) })?;
    Ok(())
}

#[inline]
pub fn broadcast(
    comm: &Comm,
    buf: DeviceMutPtr,
    nbytes: usize,
    root_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_broadcast(comm.raw(), buf.as_mut_ptr(), nbytes, root_rank, stream)
    })?;
    Ok(())
}

#[inline]
pub fn all_gather(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    send_count: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_all_gather(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            send_count,
            dtype,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn all_to_all(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    slice_count: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_all_to_all(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            slice_count,
            dtype,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn pair_exchange(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    self_dst: DeviceMutPtr,
    nbytes: usize,
    peer_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_pair_exchange(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            self_dst.as_mut_ptr(),
            nbytes,
            peer_rank,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn send(
    comm: &Comm,
    buf: DevicePtr,
    nbytes: usize,
    peer_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_send(comm.raw(), buf.as_ptr(), nbytes, peer_rank, stream) })?;
    Ok(())
}

#[inline]
pub fn recv(
    comm: &Comm,
    buf: DeviceMutPtr,
    nbytes: usize,
    peer_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_recv(comm.raw(), buf.as_mut_ptr(), nbytes, peer_rank, stream)
    })?;
    Ok(())
}

#[inline]
pub fn all_reduce_rms_norm_fp16(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_all_reduce_rms_norm_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn barrier(comm: &Comm, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_comm_barrier(comm.raw(), stream) })?;
    Ok(())
}

/// Forgets where the peers of this rank keep their buffers, which some collectives ask for only once.
/// Every rank has to call it when the buffers it used with `comm` are gone, before the first
/// collective with new ones: an address can come back on one rank and move on another.
pub fn forget_buffers(comm: &Comm) -> Result<()> {
    check(unsafe { ffi::onecat_comm_forget_buffers(comm.raw()) })?;
    Ok(())
}

/// Aborts the collectives of `comm`'s group after a rank failed: every rank that waits inside a
/// kernel of the group for data of a peer traps well within a second, so its next stream
/// synchronisation reports an error instead of hanging. The group is dead afterwards, and so are
/// the device contexts of the ranks that were waiting. Only the first abort of a group prints who
/// aborted it. Unsupported for NCCL and for a group that runs its collectives on the host.
#[inline]
pub fn abort(comm: &Comm) -> Result<()> {
    check(unsafe { ffi::onecat_comm_abort(comm.raw()) })?;
    Ok(())
}

// ============================================================================
// NVLink DirectPush & P2P-LL Fused Collectives
// ============================================================================

#[inline]
pub fn push_1stage_rms_norm_fp16(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_1stage_push_rms_norm_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn prefill_push_rs_rms_norm_ag_fp16(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_prefill_push_rs_rms_norm_ag_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

/// Fused AllReduce + gated segment residual add + optional modulated segment RMSNorm (FP16).
/// Automatically selects the 1-kernel NVLink P2P SP path when full-mesh NVLink P2P is available
/// and falls back cleanly on PCIe P2P, host-mapped PCIe, NCCL, and single-GPU (`comm == None`).
#[inline]
pub fn all_reduce_segment_rms_fp16(
    comm: Option<&Comm>,
    desc: &OnecatCommSegmentRmsDesc,
    stream: OnecatStream,
) -> Result<()> {
    let raw = comm.map_or(ptr::null_mut(), Comm::raw);
    check(unsafe { ffi::onecat_comm_all_reduce_segment_rms_fp16(raw, desc, stream) })?;
    Ok(())
}

#[inline]
pub fn push_1stage_rms_norm_fp16_overwrite_res(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_1stage_push_rms_norm_fp16_overwrite_res(comm.raw(), desc, stream)
    })?;
    Ok(())
}

#[inline]
pub fn all_reduce_1stage_push_rms_norm_fp16_overwrite_res(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    push_1stage_rms_norm_fp16_overwrite_res(comm, desc, stream)
}

#[inline]
pub fn push_1stage_sandwich_norm_fp16(
    comm: &Comm,
    desc: &OnecatCommSandwichNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_1stage_push_sandwich_norm_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

/// The sandwich norm for prompts of any length over full-mesh NVLink: a rank finishes its own
/// `ceil(num_tokens / ranks)` rows for all ranks and updates `residual_inout` in these rows only.
#[inline]
pub fn prefill_sandwich_norm_fp16(
    comm: &Comm,
    desc: &OnecatCommSandwichNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_prefill_sandwich_norm_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn push_1stage_wide_res_rmsnorm_fp16(
    comm: &Comm,
    desc: &OnecatCommWideResDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

pub fn prefill_push_rs_wide_res_rmsnorm_ag_fp16(
    comm: &Comm,
    desc: &OnecatCommWideResDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_prefill_push_rs_wide_res_rmsnorm_ag_fp16(comm.raw(), desc, stream)
    })?;
    Ok(())
}

#[inline]
pub fn all_reduce_1stage_push_wide_res_rmsnorm_fp16(
    comm: &Comm,
    desc: &OnecatCommWideResDesc,
    stream: OnecatStream,
) -> Result<()> {
    push_1stage_wide_res_rmsnorm_fp16(comm, desc, stream)
}

#[inline]
pub fn push_1stage_moe_route_sum_rms_norm_fp16(
    comm: &Comm,
    desc: &OnecatCommMoeRouteSumRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16(comm.raw(), desc, stream)
    })?;
    Ok(())
}

#[inline]
pub fn top1x_argmax(
    comm: &Comm,
    local_packed: DevicePtr,
    out_ids: DeviceMutPtr,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_top1x_argmax(
            comm.raw(),
            local_packed.as_ptr(),
            out_ids.as_typed_mut_ptr::<i32>(),
            num_rows,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn top1x_argmax_split(
    comm: &Comm,
    local_vals: DevicePtr,
    local_ids: DevicePtr,
    out_ids: DeviceMutPtr,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_top1x_argmax_split(
            comm.raw(),
            local_vals.as_typed_ptr::<f32>(),
            local_ids.as_typed_ptr::<i32>(),
            out_ids.as_typed_mut_ptr::<i32>(),
            num_rows,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn p2p_ll_top1x(
    handle: &P2pLlHandle,
    local_vals_or_packed: DevicePtr,
    local_ids: DevicePtr,
    out_ids: DeviceMutPtr,
    out_gather_packed: DeviceMutPtr,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_p2p_ll_top1x(
            handle.as_raw(),
            local_vals_or_packed.as_ptr(),
            local_ids.as_typed_ptr::<i32>(),
            out_ids.as_typed_mut_ptr::<i32>(),
            out_gather_packed.as_mut_ptr(),
            num_rows,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn p2p_ll_ar_conv_rmsnorm(
    handle: &P2pLlHandle,
    desc: &OnecatP2pArConvRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_p2p_ll_ar_conv_rmsnorm(handle.as_raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn p2p_ll_all_gather_cols_fp16(
    handle: &P2pLlHandle,
    local_in: DevicePtr,
    out_full: DeviceMutPtr,
    num_rows: i32,
    local_cols: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_p2p_ll_all_gather_cols_fp16(
            handle.as_raw(),
            local_in.as_ptr(),
            out_full.as_mut_ptr(),
            num_rows,
            local_cols,
            stream,
        )
    })?;
    Ok(())
}

#[derive(Clone, Copy)]
pub struct P2pLlVocabEmbedNormArgs {
    pub token_ids: DevicePtr,
    pub embed_weight: DevicePtr,
    pub norm_weight: DevicePtr,
    pub out_norm: DeviceMutPtr,
    pub out_res_f32: DeviceMutPtr,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub vocab_local: i32,
    pub vocab_offset: i32,
    pub eps: f32,
}

#[inline]
pub fn p2p_ll_vocab_embed_rmsnorm(
    handle: &P2pLlHandle,
    args: &P2pLlVocabEmbedNormArgs,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_p2p_ll_vocab_embed_rmsnorm(
            handle.as_raw(),
            args.token_ids.as_typed_ptr::<i32>(),
            args.embed_weight.as_ptr(),
            args.norm_weight.as_ptr(),
            args.out_norm.as_mut_ptr(),
            args.out_res_f32.as_typed_mut_ptr::<f32>(),
            args.num_tokens,
            args.hidden_size,
            args.vocab_local,
            args.vocab_offset,
            args.eps,
            stream,
        )
    })?;
    Ok(())
}

#[derive(Clone, Copy)]
pub struct P2pLlTopkMergeArgs {
    pub local_vals: DevicePtr,
    pub local_ids: DevicePtr,
    pub out_vals: DeviceMutPtr,
    pub out_ids: DeviceMutPtr,
    pub num_rows: i32,
    pub top_k: i32,
}

#[inline]
pub fn p2p_ll_topk_merge(
    handle: &P2pLlHandle,
    args: &P2pLlTopkMergeArgs,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_p2p_ll_topk_merge(
            handle.as_raw(),
            args.local_vals.as_typed_ptr::<f32>(),
            args.local_ids.as_typed_ptr::<i32>(),
            args.out_vals.as_typed_mut_ptr::<f32>(),
            args.out_ids.as_typed_mut_ptr::<i32>(),
            args.num_rows,
            args.top_k,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn comm_1stage_qkv_recv_split_rmsnorm_fp16(
    comm: &Comm,
    desc: &OnecatCommQkvRecvSplitRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_1stage_qkv_recv_split_rmsnorm_fp16(comm.raw(), desc, stream)
    })?;
    Ok(())
}

#[inline]
pub fn comm_1stage_push_rms_norm_f32_in(
    comm: &Comm,
    desc: &OnecatCommPushRmsNormF32Desc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_1stage_push_rms_norm_f32_in(comm.raw(), desc, stream) })?;
    Ok(())
}

#[derive(Clone, Copy)]
pub struct P2pMoeRouteSumAllReduceArgs {
    pub down_slots_fp16: DevicePtr,
    pub inv_perm: DevicePtr,
    pub shared_out_fp16: DevicePtr,
    pub out_fp32: DeviceMutPtr,
    pub num_tokens: i32,
    pub hidden_size: i32,
    pub top_k: i32,
}

#[inline]
pub fn p2p_moe_route_sum_allreduce_fp32(
    comm: &Comm,
    args: &P2pMoeRouteSumAllReduceArgs,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_p2p_moe_route_sum_allreduce_fp32(
            comm.raw(),
            args.down_slots_fp16.as_ptr(),
            args.inv_perm.as_typed_ptr::<i32>(),
            args.shared_out_fp16.as_ptr(),
            args.out_fp32.as_typed_mut_ptr::<f32>(),
            args.num_tokens,
            args.hidden_size,
            args.top_k,
            stream,
        )
    })?;
    Ok(())
}

/// Attempts the fused TP4 NVLink MoE route-sum + FP32 AllReduce; returns `Ok(true)` if executed,
/// `Ok(false)` on `ONECAT_ERR_UNSUPPORTED` (caller falls back to route-sum + `all_reduce`), or
/// `Err` on failure.
#[inline]
pub fn try_p2p_moe_route_sum_allreduce_fp32(
    comm: &Comm,
    args: &P2pMoeRouteSumAllReduceArgs,
    stream: OnecatStream,
) -> Result<bool> {
    let st = unsafe {
        ffi::onecat_comm_p2p_moe_route_sum_allreduce_fp32(
            comm.raw(),
            args.down_slots_fp16.as_ptr(),
            args.inv_perm.as_typed_ptr::<i32>(),
            args.shared_out_fp16.as_ptr(),
            args.out_fp32.as_typed_mut_ptr::<f32>(),
            args.num_tokens,
            args.hidden_size,
            args.top_k,
            stream,
        )
    };
    if st == OnecatStatus::ONECAT_ERR_UNSUPPORTED {
        return Ok(false);
    }
    check(st)?;
    Ok(true)
}
