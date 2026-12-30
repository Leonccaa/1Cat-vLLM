// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Dedicated OS-thread SM70 GPU AudioTower worker (Encoder/Decoder/Projector) (0 unsafe).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use onecat_vision::{
    AudioFeatures, AudioTower, AudioTowerConfig, MIN_WHISPER_MEL_FRAMES, WhisperTranscription,
};
use tokio::sync::oneshot;

pub type AudioEncodeOutput = (Arc<Vec<u16>>, usize, f64);
pub type AudioTranscribeOutput = (WhisperTranscription, f64);

enum AudioWorkerJob {
    Encode {
        features: AudioFeatures,
        reply: oneshot::Sender<Result<AudioEncodeOutput>>,
    },
    Transcribe {
        features: AudioFeatures,
        reply: oneshot::Sender<Result<AudioTranscribeOutput>>,
    },
}

/// Cloneable, `Send + Sync` handle to a dedicated OS thread holding the GPU `AudioTower`.
/// Keeping `AudioTower` pinned to one thread avoids CUDA thread-local context switches and
/// keeps Tokio async worker threads completely non-blocking.
#[derive(Clone)]
pub struct AudioTowerHandle {
    tx: mpsc::SyncSender<AudioWorkerJob>,
    config: AudioTowerConfig,
    device_id: i32,
    busy: Arc<AtomicBool>,
}

impl AudioTowerHandle {
    /// Spawns the dedicated GPU AudioTower thread and blocks until weights finish loading.
    pub fn spawn(device_id: i32, whisper_dir: PathBuf, projector_dir: PathBuf) -> Result<Self> {
        let (job_tx, job_rx) = mpsc::sync_channel::<AudioWorkerJob>(32);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<AudioTowerConfig>>(1);
        let busy = Arc::new(AtomicBool::new(false));
        let busy_worker = Arc::clone(&busy);

        std::thread::Builder::new()
            .name(format!("onecat-audio-gpu{device_id}"))
            .spawn(move || {
                let loaded = AudioTower::load(device_id, &whisper_dir, &projector_dir);
                match loaded {
                    Ok(mut tower) => {
                        let cfg = tower.config();
                        let _ = ready_tx.send(Ok(cfg));
                        while let Ok(job) = job_rx.recv() {
                            busy_worker.store(true, Ordering::Release);
                            let t0 = Instant::now();
                            match job {
                                AudioWorkerJob::Encode { features, reply } => {
                                    let res = tower.encode_audio_features(&features).map(
                                        |(embeds, n_tok)| {
                                            (
                                                Arc::new(embeds),
                                                n_tok,
                                                t0.elapsed().as_secs_f64() * 1000.0,
                                            )
                                        },
                                    );
                                    busy_worker.store(false, Ordering::Release);
                                    let _ = reply.send(res);
                                }
                                AudioWorkerJob::Transcribe { features, reply } => {
                                    let res = tower
                                        .transcribe_audio_features(&features)
                                        .map(|tr| (tr, t0.elapsed().as_secs_f64() * 1000.0));
                                    busy_worker.store(false, Ordering::Release);
                                    let _ = reply.send(res);
                                }
                            }
                        }
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                    }
                }
            })
            .context("failed to spawn AudioTower worker thread")?;

        let config = ready_rx
            .recv()
            .map_err(|_| anyhow!("AudioTower worker thread exited during startup"))??;
        Ok(Self {
            tx: job_tx,
            config,
            device_id,
            busy,
        })
    }

    pub fn config(&self) -> &AudioTowerConfig {
        &self.config
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn has_transcriber(&self) -> bool {
        self.config.has_whisper_decoder
    }

    /// Returns true while the dedicated GPU AudioTower thread is actively executing.
    pub fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
    }

    /// Computes exact output audio token count for `mel_frames` (Whisper stride-2 + Ultravox stack).
    pub fn audio_token_count(&self, mel_frames: usize) -> usize {
        let clamped = mel_frames
            .max(MIN_WHISPER_MEL_FRAMES)
            .min(self.config.max_source_positions.saturating_mul(2));
        let t_enc = clamped.div_ceil(2);
        t_enc.div_ceil(self.config.stack_factor.max(1))
    }

    /// Encodes Whisper-128 log-mel features into FP16 LLM embeddings on GPU.
    pub async fn encode_features(&self, features: AudioFeatures) -> Result<AudioEncodeOutput> {
        let (reply_tx, reply_rx) = oneshot::channel();
        let tx = self.tx.clone();
        tokio::task::spawn_blocking(move || {
            tx.send(AudioWorkerJob::Encode {
                features,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("AudioTower worker channel closed"))
        })
        .await
        .map_err(|e| anyhow!("AudioTower dispatch task failed: {e}"))??;
        reply_rx
            .await
            .map_err(|_| anyhow!("AudioTower worker dropped response"))?
    }

    /// Transcribes Whisper-128 log-mel features on GPU using the 4-layer Whisper-v3-turbo decoder.
    pub async fn transcribe_features(
        &self,
        features: AudioFeatures,
    ) -> Result<AudioTranscribeOutput> {
        let (reply_tx, reply_rx) = oneshot::channel();
        let tx = self.tx.clone();
        tokio::task::spawn_blocking(move || {
            tx.send(AudioWorkerJob::Transcribe {
                features,
                reply: reply_tx,
            })
            .map_err(|_| anyhow!("AudioTower worker channel closed"))
        })
        .await
        .map_err(|e| anyhow!("AudioTower transcribe dispatch failed: {e}"))??;
        reply_rx
            .await
            .map_err(|_| anyhow!("AudioTower worker dropped transcribe response"))?
    }
}
