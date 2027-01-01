// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The dilated causal convolution at the end of the Qwen4 PLE layer.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatNgramDilatedConvDesc, OnecatStream};

use crate::blocks::RecurrentPart;

use super::shared::Qwen4ExecView;
use super::types::PleShared;

impl Qwen4ExecView<'_> {
    /// Conv1D (d=3, k=4, state=9) + SiLU + hyper += gated + conv_out, over the whole pass or, when
    /// the pass saves states on its way, over its parts.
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
        let at =
            |rows: DeviceMutPtr, first: i32| rows.byte_add((first * c) as usize * 2).as_mut_ptr();
        RecurrentPart::run(
            self.split,
            [num_seqs, num_tokens],
            query_starts,
            |part| {
                let first = part.first_token;
                ops_hc::ngram_embed_dilated_conv_add_fp16(
                    &OnecatNgramDilatedConvDesc {
                        conv_in: at(self.hc_normed(), first),
                        gated_value: at(DeviceMutPtr::from_buf(gated), first),
                        conv_weight: ple.conv_weight.as_ptr(),
                        conv_state: ple.conv_state.as_mut_ptr(),
                        state_slots: part.of_sequences(state_slots).as_typed_ptr(),
                        out_state_slots: out_state_slots.as_typed_ptr::<i32>(),
                        query_start_loc: part.starts.as_typed_ptr::<i32>(),
                        hyper_inout: at(self.hyper(), first),
                        num_seqs: part.num_seqs,
                        num_tokens: part.num_tokens,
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
