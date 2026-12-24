// SPDX-License-Identifier: Apache-2.0
//! `ONECAT_VISION=0|off|false|no`: load a model without its vision tower, for every model family.
//!
//! The switch is read here, once, by the `.1cw` loader. With vision off the loader drops every
//! vision tensor from the lookup table, so each model's tower finds no weights and stays unloaded
//! (`has_vision_tower()` is false, pictures are refused with `vision_unsupported`). Each run of
//! the arena that holds only vision tensors (the packers write the replicated ones and the sharded
//! ones as runs) is also left out of the GPU arena and not read from disk, so its memory goes to
//! the KV pool.

use crate::format::{ONECW_TENSOR_ALIGN, OnecwManifest};

pub use onecat_plan::vision_switch::{is_vision_tensor, vision_switched_on};

/// What leaving the vision tensors out did to one rank's manifest.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct VisionDrop {
    /// Vision tensors removed from the manifest.
    pub tensors: usize,
    /// Bytes of vision tensors.
    pub tensor_bytes: u64,
    /// Arena bytes not allocated.
    pub freed: u64,
    /// File-relative byte ranges of this rank's data that are not read, ascending.
    pub skips: Vec<(u64, u64)>,
}

/// Removes the vision tensors from `m`, and closes every aligned run of the arena that holds
/// only vision tensors and lies wholly inside the replicated prefix or wholly after it: later
/// tensors move down, and the arena, the replicated prefix and this rank's data offset shrink.
pub(crate) fn drop_vision(m: &mut OnecwManifest, data_bytes: u64) -> VisionDrop {
    let mut vis: Vec<(u64, u64)> = m
        .tensors
        .iter()
        .filter(|t| is_vision_tensor(&t.name))
        .map(|t| (t.offset, t.offset + t.nbytes))
        .collect();
    if vis.is_empty() {
        return VisionDrop::default();
    }
    vis.sort_unstable();
    let mut out = VisionDrop {
        tensors: vis.len(),
        tensor_bytes: vis.iter().map(|v| v.1 - v.0).sum(),
        ..VisionDrop::default()
    };
    m.tensors.retain(|t| !is_vision_tensor(&t.name));
    let align = |x: u64| x.div_ceil(ONECW_TENSOR_ALIGN) * ONECW_TENSOR_ALIGN;
    let clear = |lo: u64, hi: u64| {
        !m.tensors
            .iter()
            .any(|t| t.offset < hi && t.offset + t.nbytes > lo)
    };
    // Merge into runs that no other tensor interrupts.
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in vis {
        match runs.last_mut() {
            Some(r) if clear(r.0, align(hi.max(r.1))) => r.1 = align(hi.max(r.1)),
            _ => runs.push((lo, align(hi))),
        }
    }
    let (repl, base) = (m.replicated_bytes, m.file_data_offset_in_arena);
    runs.retain(|&(lo, hi)| {
        lo % ONECW_TENSOR_ALIGN == 0
            && hi <= m.arena_bytes
            && clear(lo, hi)
            && (hi <= repl || lo >= repl)
            && (hi <= base || (lo >= base && hi - base <= data_bytes))
    });
    if runs.is_empty() {
        return out;
    }
    let below = |x: u64| -> u64 { runs.iter().filter(|r| r.1 <= x).map(|r| r.1 - r.0).sum() };
    for t in &mut m.tensors {
        t.offset -= below(t.offset);
    }
    out.freed = runs.iter().map(|r| r.1 - r.0).sum();
    out.skips = runs
        .iter()
        .filter(|r| r.0 >= base)
        .map(|r| (r.0 - base, r.1 - base))
        .collect();
    m.arena_bytes -= out.freed;
    m.replicated_bytes -= below(repl);
    m.file_data_offset_in_arena -= below(base);
    out
}

/// `drop_vision` when `ONECAT_VISION` switches vision off (logged), else nothing.
pub(crate) fn drop_for_load(m: &mut OnecwManifest, data_bytes: u64, rank: usize) -> VisionDrop {
    if vision_switched_on() {
        return VisionDrop::default();
    }
    let d = drop_vision(m, data_bytes);
    if d.tensors > 0 {
        tracing::info!(
            rank,
            tensors = d.tensors,
            tensor_gb = format_args!("{:.3}", d.tensor_bytes as f64 / 1e9),
            freed_gb = format_args!("{:.3}", d.freed as f64 / 1e9),
            runs_skipped = d.skips.len(),
            "vision off (ONECAT_VISION): vision tensors left out of the weight arena"
        );
    }
    d
}

/// What the loader does at file offset `done`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Span {
    /// Read up to `limit` (file-relative), landing `shift` bytes below the file layout.
    Read { limit: u64, shift: u64 },
    /// `done` starts a skipped run: continue at this file offset.
    Skip(u64),
}

/// The next read at `*done` as `(length, shift)`, at most `chunk` bytes (see [`span`]); `None`
/// when `*done` started a skipped run and was moved past it.
pub(crate) fn next_read(
    done: &mut usize,
    skips: &[(u64, u64)],
    data_bytes: usize,
    chunk: usize,
) -> Option<(usize, u64)> {
    match span(*done as u64, skips, data_bytes as u64) {
        Span::Skip(to) => {
            *done = to as usize;
            None
        }
        Span::Read { limit, shift } => Some(((limit as usize - *done).min(chunk), shift)),
    }
}

pub(crate) fn span(done: u64, skips: &[(u64, u64)], data_bytes: u64) -> Span {
    let mut shift = 0;
    for &(s0, s1) in skips {
        if done == s0 {
            return Span::Skip(s1);
        }
        if done < s0 {
            return Span::Read { limit: s0, shift };
        }
        shift += s1 - s0;
    }
    Span::Read {
        limit: data_bytes,
        shift,
    }
}

/// True for a Mistral 5 pack made before its packer packed the vision tower (upstream #1953, 19 Dec
/// 2026): its `pack_meta.json` counts `skipped_vision_tensors` and has no `has_vision`, which every
/// later Mistral 5 pack writes. The cache key carries no vision bit, so such a pack stays a cache hit
/// and the model would serve text only. With vision switched on, auto-pack takes it for a miss and
/// packs the model again under the same key (the commit swaps the directory, so a running engine
/// keeps its files); with vision off the text-only pack is still used.
pub(crate) fn pack_left_vision_out(pack_meta: &str) -> bool {
    let Ok(meta) = serde_json::from_str::<serde_json::Value>(pack_meta) else {
        return false;
    };
    meta.get("model_arch").and_then(serde_json::Value::as_str)
        == Some("Mistral5ForConditionalGeneration")
        && meta.get("has_vision").is_none()
        && meta
            .get("skipped_vision_tensors")
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|n| n > 0)
}

/// [`pack_left_vision_out`] for the pack in `pack_dir`, when vision is switched on.
pub(crate) fn pack_needs_vision_repack(pack_dir: &std::path::Path) -> bool {
    vision_switched_on()
        && std::fs::read_to_string(pack_dir.join("pack_meta.json"))
            .is_ok_and(|meta| pack_left_vision_out(&meta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::OnecwTensorMeta;

    fn t(name: &str, offset: u64, nbytes: u64, replicated: bool) -> OnecwTensorMeta {
        OnecwTensorMeta {
            name: name.to_string(),
            offset,
            nbytes,
            dtype: "fp16".to_string(),
            layout: "row_major".to_string(),
            shape: vec![nbytes as i64 / 2],
            replicated,
            fnv64: 0,
            global_scale: 1.0,
        }
    }

    /// Replicated [embed | visual.a visual.b], then sharded [layer.0 | vision_encoder.x].
    fn manifest(base: u64) -> OnecwManifest {
        OnecwManifest {
            format: "1cw".to_string(),
            model_arch: "test".to_string(),
            rank: u32::from(base > 0),
            world_size: 2,
            tp_size: 2,
            pp_size: 1,
            arena_bytes: 4608,
            replicated_bytes: 2048,
            file_data_offset_in_arena: base,
            data_bytes: 4608 - base,
            tensors: vec![
                t("embed", 0, 1024, true),
                t("visual.a", 1024, 512, true),
                t("visual.b", 1536, 500, true),
                t("layer.0", 2048, 2048, false),
                t("vision_encoder.x", 4096, 512, false),
            ],
        }
    }

    #[test]
    fn rank0_skips_both_vision_runs_and_shrinks_the_arena() {
        let mut m = manifest(0);
        let d = drop_vision(&mut m, 4608);
        assert_eq!(d.tensors, 3);
        assert_eq!(d.freed, 1536);
        assert_eq!(d.skips, vec![(1024, 2048), (4096, 4608)]);
        assert_eq!(m.arena_bytes, 3072);
        assert_eq!(m.replicated_bytes, 1024);
        let offs: Vec<u64> = m.tensors.iter().map(|t| t.offset).collect();
        assert_eq!(offs, vec![0, 1024]);
        assert_eq!(
            span(0, &d.skips, 4608),
            Span::Read {
                limit: 1024,
                shift: 0
            }
        );
        assert_eq!(span(1024, &d.skips, 4608), Span::Skip(2048));
        assert_eq!(
            span(2048, &d.skips, 4608),
            Span::Read {
                limit: 4096,
                shift: 1024
            }
        );
        assert_eq!(span(4096, &d.skips, 4608), Span::Skip(4608));
    }

    #[test]
    fn other_ranks_move_their_data_down_and_skip_their_own_run() {
        let mut m = manifest(2048);
        let d = drop_vision(&mut m, 2560);
        assert_eq!(d.freed, 1536);
        assert_eq!(m.file_data_offset_in_arena, 1024);
        assert_eq!(d.skips, vec![(2048, 2560)]);
        assert_eq!(
            span(0, &d.skips, 2560),
            Span::Read {
                limit: 2048,
                shift: 0
            }
        );
    }

    #[test]
    fn a_run_another_tensor_interrupts_stays_in_the_arena() {
        let mut m = manifest(0);
        m.tensors.push(t("norm", 1536, 256, true));
        m.tensors[2].offset = 1792;
        m.tensors[2].nbytes = 256;
        let d = drop_vision(&mut m, 4608);
        assert_eq!(d.tensors, 3);
        assert!(m.tensors.iter().all(|t| !is_vision_tensor(&t.name)));
        // visual.a [1024,1536) and visual.b [1792,2048) are split by `norm`: two runs, both freed.
        assert_eq!(d.freed, 512 + 256 + 512);
        assert_eq!(
            m.tensors
                .iter()
                .find(|t| t.name == "norm")
                .map(|t| t.offset),
            Some(1024)
        );
    }

    #[test]
    fn text_only_mistral5_pack_of_before_its_vision_packer_is_packed_again() {
        let old = r#"{"model_arch": "Mistral5ForConditionalGeneration", "has_mtp": true, "skipped_vision_tensors": 276}"#;
        let new_vis = r#"{"model_arch": "Mistral5ForConditionalGeneration", "has_vision": true, "skipped_vision_tensors": 0}"#;
        let new_incomplete = r#"{"model_arch": "Mistral5ForConditionalGeneration", "has_vision": false, "skipped_vision_tensors": 12}"#;
        let text_model =
            r#"{"model_arch": "Mistral5ForConditionalGeneration", "skipped_vision_tensors": 0}"#;
        let glimmer = r#"{"model_arch": "MuseGlimmerForConditionalGeneration", "skipped_vision_tensors": 400}"#;
        assert!(pack_left_vision_out(old));
        assert!(!pack_left_vision_out(new_vis));
        assert!(!pack_left_vision_out(new_incomplete));
        assert!(!pack_left_vision_out(text_model));
        assert!(!pack_left_vision_out(glimmer));
        assert!(!pack_left_vision_out("not json"));
    }
}
