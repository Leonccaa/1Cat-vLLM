// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The dilated causal convolution at the end of the Qwen4 PLE layer.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatNgramDilatedConvDesc, OnecatStream};

use crate::blocks::SplitSave;

use super::shared::Qwen4ExecView;
use super::types::PleShared;

impl Qwen4ExecView<'_> {
    /// Conv1D (d=3, k=4, state=9) + SiLU + hyper += gated + conv_out, over the whole pass or, when
    /// the pass saves a state on its way, over its two parts.
    pub(super) fn ple_dilated_conv(
        &self,
        ple: &PleShared,
        gated: &DeviceBuffer,
        num_seqs: i32,
        num_tokens: i32,
        [state_slots, out_state_slots, query_starts]: [DevicePtr; 3],
        stream: OnecatStream,
    ) -> Result<()> {
        let c = self.shared.hyper_dim;
        let at = |buf: &DeviceBuffer, first: i32| {
            DeviceMutPtr::from_buf_offset(buf, (first * c) as usize * 2).as_mut_ptr()
        };
        SplitSave::run(
            self.split.as_ref(),
            num_tokens,
            query_starts,
            |first, rows, starts| {
                ops_hc::ngram_embed_dilated_conv_add_fp16(
                    &OnecatNgramDilatedConvDesc {
                        conv_in: at(&self.scratch.d_hc_normed, first),
                        gated_value: at(gated, first),
                        conv_weight: ple.conv_weight.as_ptr(),
                        conv_state: ple.conv_state.as_mut_ptr(),
                        state_slots: state_slots.as_typed_ptr::<i32>(),
                        out_state_slots: out_state_slots.as_typed_ptr::<i32>(),
                        query_start_loc: starts.as_typed_ptr::<i32>(),
                        hyper_inout: at(&self.scratch.d_hyper, first),
                        num_seqs,
                        num_tokens: rows,
                        channels: c,
                    },
                    stream,
                )
            },
            |s| {
                let (src, dst) = s.logical;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&ple.conv_state, dst * ple.conv_slot_bytes),
                    DevicePtr::from_buf_offset(&ple.conv_state, src * ple.conv_slot_bytes),
                    ple.conv_slot_bytes,
                    stream,
                )
            },
        )
    }
}
