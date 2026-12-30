// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Compiled-graph zero-copy POSIX SHM decode-side PD disaggregation orchestration.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use tokio::sync::oneshot;
use tracing::warn;

use crate::engine::types::ControlCmd;
use crate::pd_decode::{
    decode_single_token, pd_first_token_finish_reason, send_terminal, wait_until_cancelled,
};
use crate::pd_disagg::{PdClientConfig, PdOrchestrator};
use crate::pd_wire::{
    CompiledPdActivateOutcome, CompiledPdActivateSpec, PdControlCmd, PdPrefillRequest,
    PdSamplingWire, PdVisionImageWire,
};
use crate::request::{FinishReason, GenerateRequest, TokenLogprobInfo, TokenOutput};

impl PdOrchestrator {
    pub(crate) async fn orchestrate_compiled_shm_decode(
        self: Arc<Self>,
        mut req: GenerateRequest,
        cfg: Arc<PdClientConfig>,
        peer_url: String,
    ) {
        let prompt_len = req.prompt_tokens.len();
        let mut try_cached = true;
        for attempt in 0..2usize {
            let decode_cached_blocks = if try_cached {
                self.cmd_peek_prefix(
                    req.prompt_tokens.clone(),
                    req.vision_images.clone(),
                    req.lora_hash(),
                )
                .await
                .unwrap_or(0)
            } else {
                0
            };

            let first_token_bitmask = req
                .token_mask
                .as_ref()
                .and_then(|m| m.allowed_token_bitmask("", self.vocab_size));
            let prefill_req = PdPrefillRequest {
                decode_instance_id: self.instance_id,
                prompt_tokens: req.prompt_tokens.clone(),
                vision_images: req
                    .vision_images
                    .iter()
                    .map(PdVisionImageWire::from_input)
                    .collect(),
                mrope_positions: req.mrope_positions.clone(),
                mrope_position_delta: req.mrope_position_delta,
                sampling: PdSamplingWire::from_params(&req.sampling),
                first_token_bitmask,
                decode_cached_blocks,
            };

            let prefill_resp = tokio::select! {
                res = cfg.transport.prefill(&peer_url, prefill_req) => match res {
                    Ok(r) => r,
                    Err(e) => {
                        warn!(seq_id = req.id, %peer_url, error = %e, "PD compiled remote prefill failed");
                        self.metrics.transfer_errors.fetch_add(1, Ordering::Relaxed);
                        send_terminal(&req.tx, prompt_len, 0, FinishReason::InternalError);
                        return;
                    }
                },
                _ = wait_until_cancelled(&req.cancel, &req.tx) => return,
            };

            if req.cancel.is_cancelled() || req.tx.is_closed() {
                self.cmd_release_compiled_shm(prefill_resp.xfer_id).await;
                return;
            }

            self.metrics
                .last_prefill_ms_bits
                .store(prefill_resp.prefill_ms.to_bits(), Ordering::Relaxed);

            if let Some(finish_reason) = pd_first_token_finish_reason(
                prefill_resp.first_token,
                &self.eos_token_ids,
                &req.sampling,
            ) {
                self.cmd_release_compiled_shm(prefill_resp.xfer_id).await;
                let text_delta = if finish_reason == FinishReason::Stop {
                    String::new()
                } else {
                    decode_single_token(&self.tokenizer, prefill_resp.first_token)
                };
                let _ = req.tx.send(TokenOutput {
                    token_id: prefill_resp.first_token,
                    text_delta,
                    finish_reason: Some(finish_reason),
                    prompt_tokens: prompt_len,
                    cached_tokens: prefill_resp.prefill_cached_tokens,
                    completion_tokens: 1,
                    logprob_info: prefill_resp.first_logprob.map(TokenLogprobInfo::from),
                    matched_stop: None,
                    telemetry: None,
                });
                self.metrics
                    .zero_xfer_completions
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }

            let mut spec = Box::new(CompiledPdActivateSpec {
                xfer_id: prefill_resp.xfer_id,
                skip_blocks: decode_cached_blocks,
                total_blocks: prefill_resp.total_blocks,
                req,
                first_token: prefill_resp.first_token,
                first_logprob: prefill_resp.first_logprob.map(TokenLogprobInfo::from),
                prefill_cached_tokens: prefill_resp.prefill_cached_tokens,
            });
            let t0 = Instant::now();
            loop {
                if spec.req.cancel.is_cancelled() || spec.req.tx.is_closed() {
                    self.cmd_release_compiled_shm(spec.xfer_id).await;
                    return;
                }
                match self.cmd_activate_compiled_decode(spec).await {
                    CompiledPdActivateOutcome::Activated {
                        xfer_ms,
                        delta_blocks,
                        cached_blocks,
                        xfer_bytes,
                    } => {
                        self.metrics
                            .transfers_completed
                            .fetch_add(1, Ordering::Relaxed);
                        self.metrics
                            .transfer_bytes_total
                            .fetch_add(xfer_bytes, Ordering::Relaxed);
                        self.metrics
                            .decode_prefix_cached_blocks
                            .fetch_add(cached_blocks as u64, Ordering::Relaxed);
                        self.metrics
                            .decode_delta_blocks
                            .fetch_add(delta_blocks as u64, Ordering::Relaxed);
                        self.metrics
                            .last_xfer_ms_bits
                            .store(xfer_ms.to_bits(), Ordering::Relaxed);
                        return;
                    }
                    CompiledPdActivateOutcome::Busy(returned) => {
                        spec = returned;
                        if t0.elapsed() >= Duration::from_secs(45) {
                            self.cmd_release_compiled_shm(spec.xfer_id).await;
                            self.metrics.transfer_errors.fetch_add(1, Ordering::Relaxed);
                            send_terminal(
                                &spec.req.tx,
                                prompt_len,
                                0,
                                FinishReason::CapacityExceeded,
                            );
                            return;
                        }
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    CompiledPdActivateOutcome::NeedFullExport(returned) => {
                        self.cmd_release_compiled_shm(returned.xfer_id).await;
                        req = returned.req;
                        if attempt == 0 {
                            try_cached = false;
                            break;
                        }
                        self.metrics.transfer_errors.fetch_add(1, Ordering::Relaxed);
                        send_terminal(&req.tx, prompt_len, 0, FinishReason::InternalError);
                        return;
                    }
                    CompiledPdActivateOutcome::Fatal(err) => {
                        warn!(%peer_url, error = %err, "PD compiled SHM decode activation failed");
                        self.cmd_release_compiled_shm(prefill_resp.xfer_id).await;
                        self.metrics.transfer_errors.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                }
            }
        }
    }

    async fn cmd_activate_compiled_decode(
        &self,
        spec: Box<CompiledPdActivateSpec>,
    ) -> CompiledPdActivateOutcome {
        let (reply_tx, reply_rx) = oneshot::channel();
        if let Err(e) = self.shared.push_control_cmd(ControlCmd::Pd(Box::new(
            PdControlCmd::ActivateCompiledDecode { spec, reply_tx },
        ))) {
            return CompiledPdActivateOutcome::Fatal(e.to_string());
        }
        reply_rx.await.unwrap_or_else(|_| {
            CompiledPdActivateOutcome::Fatal(
                "Decode coordinator dropped during ActivateCompiledDecode".into(),
            )
        })
    }

    async fn cmd_release_compiled_shm(&self, xfer_id: u64) {
        let (reply_tx, reply_rx) = oneshot::channel();
        if self
            .shared
            .push_control_cmd(ControlCmd::Pd(Box::new(PdControlCmd::ReleaseCompiledShm {
                xfer_id,
                reply_tx,
            })))
            .is_ok()
        {
            let _ = reply_rx.await;
        }
    }
}
