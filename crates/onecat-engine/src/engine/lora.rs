// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! An adapter is visible to requests only after every TP worker has installed it.
use super::{ControlCmd, OnecatEngine, WorkerCmd};
use anyhow::{Result, bail, ensure};
use onecat_models::{LoraAdapterSummary, ModelRunner};
use onecat_ops::{OnecatStream, Session, stream_sync};
use parking_lot::RwLock;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

#[derive(Clone, Debug, Serialize)]
pub struct AdapterInfo {
    pub name: String,
    pub slot_id: i32,
    pub rank: usize,
    pub alpha: f32,
}

struct Resident {
    info: AdapterInfo,
    cache_id: u64,
}

/// A lease covers HTTP preprocessing, admission, preemption and generation.
#[derive(Clone)]
pub struct LoraAdapter(Arc<Resident>);
impl LoraAdapter {
    #[cfg(test)]
    pub(crate) fn for_test(slot_id: i32, cache_id: u64) -> Self {
        Self(Arc::new(Resident {
            info: AdapterInfo {
                name: "test".into(),
                slot_id,
                rank: 4,
                alpha: 4.0,
            },
            cache_id,
        }))
    }
    pub(crate) fn slot_id(&self) -> i32 {
        self.0.info.slot_id
    }
    pub(crate) fn cache_id(&self) -> u64 {
        self.0.cache_id
    }
}

#[derive(Default)]
struct State {
    entries: BTreeMap<String, Arc<Resident>>,
    generation: u64,
}

#[derive(Default)]
pub(super) struct Registry(RwLock<State>);
impl Registry {
    pub(super) fn is_empty(&self) -> bool {
        self.0.read().entries.is_empty()
    }

    pub(super) fn prefix_seeds(&self) -> std::collections::HashMap<String, u64> {
        self.0
            .read()
            .entries
            .iter()
            .map(|(name, res)| (name.clone(), res.cache_id))
            .collect()
    }
    pub(super) fn owns(&self, a: &LoraAdapter) -> bool {
        self.0
            .read()
            .entries
            .get(&a.0.info.name)
            .is_some_and(|v| Arc::ptr_eq(v, &a.0))
    }
}

/// Coordinator-serialized LoRA adapter load/unload request (`[R-P0-4]`).
pub(crate) struct ControlAdapterReq {
    name: String,
    path: Option<PathBuf>,
    reply_tx: mpsc::Sender<Result<Option<LoraAdapterSummary>>>,
}

impl ControlAdapterReq {
    pub(super) fn fail(self, msg: &str) {
        let _ = self.reply_tx.send(Err(anyhow::anyhow!("{msg}")));
    }

    /// Fans out `WorkerCmd::Adapter` in strict coordinator lockstep (after draining in-flight
    /// steps and Mini-PD lane chunks) so `cudaMalloc` never races peer P2P collectives.
    pub(super) fn execute_lockstep(self, worker_txs: &[mpsc::Sender<WorkerCmd>]) {
        let res = (|| -> Result<Option<LoraAdapterSummary>> {
            let (reply, rx) = mpsc::channel();
            for tx in worker_txs {
                tx.send(WorkerCmd::Adapter(Update {
                    name: self.name.clone(),
                    path: self.path.clone(),
                    reply: reply.clone(),
                }))
                .map_err(|_| anyhow::anyhow!("adapter worker stopped"))?;
            }
            drop(reply);
            let results: Vec<_> = rx.into_iter().collect();
            ensure!(
                results.len() == worker_txs.len(),
                "missing adapter worker reply"
            );
            let mut agreed = None;
            for result in results {
                let value = result?;
                ensure!(
                    value.is_some() == self.path.is_some(),
                    "unexpected adapter acknowledgement"
                );
                if let Some(existing) = &agreed {
                    ensure!(
                        Some(existing) == value.as_ref(),
                        "adapter metadata differs between TP ranks"
                    );
                }
                agreed = value;
            }
            Ok(agreed)
        })();
        let _ = self.reply_tx.send(res);
    }
}

pub(super) struct Update {
    name: String,
    path: Option<PathBuf>,
    reply: mpsc::Sender<Result<Option<LoraAdapterSummary>>>,
}
impl Update {
    pub(super) fn apply(
        self,
        sess: &Session,
        runner: Option<&mut dyn ModelRunner>,
        stream: OnecatStream,
    ) {
        let result = (|| {
            let Some(runner) = runner else {
                bail!("cannot update adapters on a sleeping worker")
            };
            ensure!(
                runner.supports_lora(),
                "lora_unsupported: this runner does not support PEFT adapters"
            );
            stream_sync(stream)?;
            if let Some(path) = &self.path {
                let info = runner.load_lora_adapter(sess, &self.name, path, stream)?;
                stream_sync(stream)?;
                Ok(Some(info))
            } else {
                runner.unload_lora_adapter(&self.name)?;
                Ok(None)
            }
        })();
        let _ = self.reply.send(result);
    }
}

impl OnecatEngine {
    /// Routes LoRA load/unload through `ControlCmd::Adapter` on `coordinator_loop` so GPU
    /// allocations never race in-flight TP P2P collectives or Prefill Lane chunks (`[R-P0-4]`).
    fn update_workers(
        &self,
        name: &str,
        path: Option<&Path>,
    ) -> Result<Option<LoraAdapterSummary>> {
        let (reply_tx, rx) = mpsc::channel();
        self.shared
            .push_control_cmd(ControlCmd::Adapter(ControlAdapterReq {
                name: name.to_owned(),
                path: path.map(Path::to_owned),
                reply_tx,
            }))?;
        rx.recv()
            .map_err(|_| anyhow::anyhow!("engine coordinator stopped during adapter update"))?
    }

    pub fn load_lora_adapter(&self, name: &str, path: &Path) -> Result<AdapterInfo> {
        let _guard = self.shared.lifecycle_lock.lock();
        ensure!(
            self.config.pp_size() == 1 && !self.worker_txs.is_empty(),
            "lora_unsupported: requires single-node TP"
        );
        ensure!(!self.is_sleeping(), "engine is sleeping");
        ensure!(
            !name.is_empty() && name.trim() == name && name != self.served_name(),
            "invalid or reserved adapter name"
        );
        ensure!(
            !self.loras.0.read().entries.contains_key(name),
            "adapter already loaded"
        );
        let summary = match self.update_workers(name, Some(path)) {
            Ok(Some(v)) => v,
            result => {
                // An allocation or validation failure on a single rank must not strand a slot.
                let _ = self.update_workers(name, None);
                return Err(result
                    .err()
                    .unwrap_or_else(|| anyhow::anyhow!("missing adapter metadata")));
            }
        };
        let info = AdapterInfo {
            name: name.to_owned(),
            slot_id: summary.slot_id,
            rank: summary.rank,
            alpha: summary.alpha,
        };
        let mut state = self.loras.0.write();
        // Reusing a name or a GPU slot must never resurrect a previous checkpoint's KV.
        state.generation += 1;
        let cache_id = state.generation;
        state.entries.insert(
            name.to_owned(),
            Arc::new(Resident {
                info: info.clone(),
                cache_id,
            }),
        );
        Ok(info)
    }

    pub fn unload_lora_adapter(&self, name: &str) -> Result<bool> {
        let _guard = self.shared.lifecycle_lock.lock();
        {
            let mut state = self.loras.0.write();
            let Some(entry) = state.entries.get(name) else {
                return Ok(false);
            };
            ensure!(
                Arc::strong_count(entry) == 1,
                "lora_in_use: adapter has active requests"
            );
            state.entries.remove(name);
        }
        self.update_workers(name, None)?;
        Ok(true)
    }

    pub fn list_lora_adapters(&self) -> Vec<AdapterInfo> {
        self.loras
            .0
            .read()
            .entries
            .values()
            .map(|v| v.info.clone())
            .collect()
    }

    pub fn resolve_adapter(&self, name: &str) -> Result<Option<LoraAdapter>> {
        let state = self.loras.0.read();
        if let Some(adapter) = state.entries.get(name) {
            return Ok(Some(LoraAdapter(adapter.clone())));
        }
        // Preserve model aliases on deployments that have never enabled LoRA.
        ensure!(
            state.generation == 0,
            "unknown or unloaded adapter '{name}'"
        );
        Ok(None)
    }
}
