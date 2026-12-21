// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;
use onecat_ops::Comm;
use std::thread;

pub(super) struct Group {
    pub start: usize,
    stage: Stage,
    compact: bool,
    ranks: Vec<Vec<Block>>,
    comm: Vec<Comm>,
}

impl Group {
    pub fn load(
        sessions: &mut [Session],
        file: &Store,
        text: bool,
        times: &[[f32; 8]],
        compact: bool,
        nvfp4: bool,
    ) -> Result<Self> {
        let two_devices = sessions.len() == 2;
        let start = usize::from(!text && two_devices);
        let world = if two_devices { 1 } else { 4 };
        let stage = if text {
            Stage::Text
        } else {
            Stage::Image(world)
        };
        let devices = &mut sessions[start..start + world];
        let comm = if !text && world > 1 {
            Comm::create_local_p2p(devices)?
        } else {
            Vec::new()
        };
        let ranks = thread::scope(|scope| {
            let jobs: Vec<_> = devices
                .iter_mut()
                .enumerate()
                .map(|(rank, s)| {
                    scope.spawn(move || -> Result<Vec<Block>> {
                        s.bind_thread()?;
                        let l = Loader {
                            s,
                            file,
                            compact,
                            nvfp4,
                        };
                        // Short text sequences use pipeline partitions. All DiT
                        // layers use head and intermediate-channel parallelism.
                        let range = if text {
                            rank * 50 / world..(rank + 1) * 50 / world
                        } else {
                            0..50
                        };
                        range
                            .map(|i| {
                                Block::load(&l, stage, i, times)
                                    .with_context(|| format!("layer {i} on rank {rank}"))
                            })
                            .collect()
                    })
                })
                .collect();
            jobs.into_iter()
                .map(|job| {
                    job.join()
                        .map_err(|_| anyhow::anyhow!("weight loader failed"))?
                })
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(Self {
            start,
            stage,
            compact,
            ranks,
            comm,
        })
    }
    pub fn work(
        &self,
        sessions: &[Session],
        n: usize,
        prefix: usize,
        angles: &[f32],
    ) -> Result<Vec<Work>> {
        sessions[self.start..self.start + self.ranks.len()]
            .iter()
            .map(|s| {
                s.bind_thread()?;
                Work::new(s, self.stage, 1, n, prefix, self.compact, angles)
            })
            .collect()
    }
    pub fn text(&self, sessions: &[Session], work: &[Work]) -> Result<Vec<u16>> {
        for (idx, (w, layers)) in work.iter().zip(&self.ranks).enumerate() {
            let s = &sessions[idx];
            s.bind_thread()?;
            if idx > 0 {
                copy_input(s, w, &work[idx - 1])?;
            }
            for layer in layers {
                layer.run(s, w, 0)?;
            }
            s.sync()?;
        }
        let last = work.last().context("no text stage")?;
        read(&sessions[work.len() - 1], &last.x, last.seq * TEXT)
    }
    pub fn image(&mut self, sessions: &mut [Session], work: &[Work], step: usize) -> Result<()> {
        if self.comm.is_empty() {
            let s = &sessions[self.start];
            for layer in &self.ranks[0] {
                layer.run(s, &work[0], step)?;
            }
            return Ok(());
        }
        sessions[0].sync()?;
        for (s, w) in sessions.iter().zip(work).skip(1) {
            s.bind_thread()?;
            copy_input(s, w, &work[0])?;
        }
        // One producer thread per CUDA stream, with identical collective
        // order. Every allocation precedes the first collective.
        thread::scope(|scope| {
            let mut jobs = Vec::with_capacity(work.len());
            for (((s, w), comm), layers) in sessions
                .iter_mut()
                .zip(work)
                .zip(&mut self.comm)
                .zip(&self.ranks)
            {
                jobs.push(scope.spawn(move || -> Result<()> {
                    s.bind_thread()?;
                    for layer in layers {
                        layer.run_rank(s, w, step, Some(comm))?;
                    }
                    s.sync()?;
                    Ok(())
                }));
            }
            for job in jobs {
                job.join()
                    .map_err(|_| anyhow::anyhow!("diffusion worker failed"))??;
            }
            Ok(())
        })
    }
}
fn copy_input(s: &Session, dst: &Work, src: &Work) -> Result<()> {
    mem::memcpy_d2d_async(
        Mut::from_buf(&dst.x),
        Ptr::from_buf(&src.x),
        src.active_bytes(),
        s.compute_stream(),
    )
}
