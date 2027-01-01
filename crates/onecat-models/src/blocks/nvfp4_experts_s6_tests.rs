// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Repack of raw six-bit scale planes into the card layouts, in place and expert by expert.
//
// The planes of the Rust codec (`onecat_weights::scale_planes`) go through the prepack; a host
// decoder of the card layouts (the documented layouts of `skinny_moe_nvfp4_s6.cuh`, written a
// second time here) turns the result back into the FP8 scales the raster prepack writes, which
// must match byte for byte, and the codes of both scale formats too. The real-pack test needs
// `GLM_PACKS_DIR` (finished GLM-5.3 packs); both tests need a GPU and run with `--ignored`; `GLM5_TEST_GPU` picks the card.
// The host decoder reads the Volta layouts. On a Turing card, whose library has to read planes for
// these tests to run, the planes are only compared between the whole-tensor and the in-place
// prepack.

use super::*;
use anyhow::ensure;
use onecat_ops::device_query;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, ONECAT_NVFP4_SCALES_FP8, ONECAT_NVFP4_SCALES_S6_PLANES, OnecatMoeNvfp4PrepackDesc,
};
use onecat_plan::{ArchBackend, Nvfp4Scales};
use onecat_weights::nvfp4_layout::{
    Nvfp4ExpertShape, Nvfp4ExpertStage, expert_scale_tag, nvfp4_vec4_interleave,
};
use onecat_weights::onecw_writer::OnecwFile;
use onecat_weights::scale_planes::{
    decode_scale_planes, encode_scale_planes, plane_bytes_per_expert,
};

/// Scale tensor of one expert tensor: `experts` x `n_rows` x `groups` FP8 bytes.
#[derive(Clone, Copy)]
struct Dims {
    experts: usize,
    n_rows: usize,
    groups: usize,
    is_w13: bool,
}

fn u32_at(bytes: &[u8], word: usize) -> u32 {
    u32::from_le_bytes(bytes[4 * word..4 * word + 4].try_into().unwrap())
}

/// Card planes back to the scale bytes the raster prepack writes for the same layout.
fn planes_to_prepacked_fp8(planes: &[u8], d: Dims) -> Vec<u8> {
    let g = d.groups;
    let mut out = vec![0u8; d.experts * d.n_rows * g];
    if d.is_w13 {
        // VEC4 W13: u32 [expert][tile][G/2][lane] = gate g, up g, gate g+1, up g+1.
        let tile_bytes = 64 + 48 * g;
        for (et, tile) in planes.chunks_exact(tile_bytes).enumerate() {
            for lane in 0..32 {
                let (gate_base, up_base) =
                    (u32::from(tile[2 * lane]), u32::from(tile[2 * lane + 1]));
                for group in 0..g {
                    let (chunk, j) = (group / 8, group % 8);
                    let word = |w: usize| u32_at(&tile[64..], (chunk * 3 + w) * 32 + lane);
                    let low = if j < 4 { word(0) } else { word(1) };
                    let high = word(2);
                    let pick = |shift_low: usize, shift_high: usize, base: u32| {
                        base + ((low >> shift_low) & 15) + (((high >> shift_high) & 3) << 4)
                    };
                    let gate = pick(4 * (j & 3), 2 * j, gate_base);
                    let up = pick(4 * (j & 3) + 16, 2 * j + 16, up_base);
                    let at = ((et * (g / 2) + group / 2) * 32 + lane) * 4 + 2 * (group & 1);
                    out[at] = gate as u8;
                    out[at + 1] = up as u8;
                }
            }
        }
    } else {
        // VEC4 W2: u16 [expert][tile][G/2][lane] = group 2gp, group 2gp+1.
        let tile_bytes = 32 + 24 * g;
        for (et, tile) in planes.chunks_exact(tile_bytes).enumerate() {
            for lane in 0..32 {
                let base = u32::from(tile[lane]);
                for group in 0..g {
                    let (chunk, k) = (group / 16, (group % 16) / 2);
                    let word = |w: usize| u32_at(&tile[32..], (chunk * 3 + w) * 32 + lane);
                    let low = if k < 4 { word(0) } else { word(1) };
                    let high = word(2);
                    let second = group & 1;
                    let nib = (low >> (4 * (k & 3) + 16 * second)) & 15;
                    let hi = (high >> (2 * k + 16 * second)) & 3;
                    out[((et * (g / 2) + group / 2) * 32 + lane) * 2 + second] =
                        (base + nib + (hi << 4)) as u8;
                }
            }
        }
    }
    out
}

struct Harness<'a> {
    sess: &'a Session,
    stream: OnecatStream,
    /// Whether the planes of this card have the layout the host decoder reads.
    volta_layout: bool,
}

impl Harness<'_> {
    fn upload(&self, bytes: &[u8]) -> Result<DeviceBuffer> {
        let buf = self.sess.alloc_buffer(bytes.len())?;
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), bytes, self.stream)?;
        Ok(buf)
    }

    fn download(&self, buf: &DeviceBuffer) -> Result<Vec<u8>> {
        let mut host = vec![0u8; buf.len()];
        ops_mem::memcpy_d2h_slice_async(&mut host, DevicePtr::from_buf(buf), self.stream)?;
        ops_mem::stream_sync(self.stream)?;
        Ok(host)
    }

    /// Whole-tensor prepack of one expert tensor (`scale_format` per `planes`); returns the
    /// prepacked codes and scales.
    fn whole_prepack(
        &self,
        vec4_interleaved: bool,
        d: Dims,
        codes: &DeviceBuffer,
        scales: &DeviceBuffer,
        planes: bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let k = (d.groups * 16) as i32;
        let dst_codes = self.sess.alloc_buffer(codes.len())?;
        let dst_scales = self.sess.alloc_buffer(scales.len())?;
        ops_moe::moe_nvfp4_qpn_prepack(
            &OnecatMoeNvfp4PrepackDesc {
                raw_codes: DevicePtr::from_buf(codes).as_ptr(),
                raw_scales: DevicePtr::from_buf(scales).as_ptr(),
                dst_qcodes: DeviceMutPtr::from_buf(&dst_codes).as_mut_ptr(),
                dst_qscales: DeviceMutPtr::from_buf(&dst_scales).as_mut_ptr(),
                num_experts: d.experts as i32,
                n_rows: d.n_rows as i32,
                k_cols: k,
                vec4_interleaved,
                is_w13: d.is_w13,
                scale_format: if planes {
                    ONECAT_NVFP4_SCALES_S6_PLANES
                } else {
                    ONECAT_NVFP4_SCALES_FP8
                },
            },
            self.stream,
        )?;
        Ok((self.download(&dst_codes)?, self.download(&dst_scales)?))
    }

    /// The scale tensor `fp8` through the raster prepack, the whole-tensor plane prepack and the
    /// in-place plane prepack; all three agree with the codec and the host layout decoder.
    fn check_tensor(&self, d: Dims, fp8: &[u8]) -> Result<()> {
        // The VEC4 interleave depends on the intermediate size: W13 holds `[gate; up]` rows.
        let inter_size = if d.is_w13 {
            d.n_rows / 2
        } else {
            d.groups * 16
        };
        ensure!(
            nvfp4_vec4_interleave(i32::try_from(inter_size)?),
            "six-bit planes need the VEC4 layout, intermediate size {inter_size}"
        );
        let codes = self.upload(&pseudo_bytes(d.experts * d.n_rows * d.groups * 8, 99))?;
        let (want_codes, want) = {
            let raster = self.upload(fp8)?;
            self.whole_prepack(true, d, &codes, &raster, false)?
        };
        let raw_planes = encode_scale_planes(fp8, d.experts, d.n_rows, d.groups)?;
        let raw = self.upload(&raw_planes)?;
        let (whole_codes, whole) = self.whole_prepack(true, d, &codes, &raw, true)?;
        if self.volta_layout {
            assert_eq!(
                planes_to_prepacked_fp8(&whole, d),
                want,
                "planes decode to the raster prepack"
            );
        }
        assert_eq!(
            whole_codes, want_codes,
            "the codes are arranged the same in both scale formats"
        );

        // In place, expert by expert, through the stage the loader uses.
        let stage = Nvfp4ExpertStage::new(self.sess, d.n_rows * d.groups * 16)?;
        stage.convert_in_place(
            DeviceMutPtr::from_buf(&codes),
            DeviceMutPtr::from_buf(&raw),
            Nvfp4ExpertShape {
                experts: d.experts,
                n_rows: d.n_rows as i32,
                k_cols: (d.groups * 16) as i32,
                is_w13: d.is_w13,
                scales: Nvfp4Scales::S6Planes,
            },
            true,
            self.stream,
        )?;
        ops_mem::stream_sync(self.stream)?;
        assert_eq!(
            self.download(&raw)?,
            whole,
            "in place equals the whole tensor"
        );
        assert_eq!(
            self.download(&codes)?,
            whole_codes,
            "in place codes equal the whole tensor"
        );
        assert_eq!(
            whole.len(),
            d.experts * plane_bytes_per_expert(d.n_rows, d.groups)?
        );
        Ok(())
    }
}

/// Deterministic pseudo-random bytes (the codes: any arrangement error must show).
fn pseudo_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect()
}

/// Scales whose rows span 0..=63 (a quarter exactly 63), bytes 49..=126.
fn pseudo_scales(len_rows: usize, groups: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut out = Vec::with_capacity(len_rows * groups);
    for _ in 0..len_rows {
        let base = 49 + (next() % 15) as u8;
        let span = if next() % 4 == 0 {
            63
        } else {
            1 + (next() % 62) as u8
        };
        let mut row: Vec<u8> = (0..groups)
            .map(|_| base + (next() % (u64::from(span) + 1)) as u8)
            .collect();
        let pick = |n: u64| (n % groups as u64) as usize;
        row[pick(next())] = base;
        row[pick(next())] = base + span;
        out.extend(row);
    }
    out
}

fn with_card(f: impl FnOnce(&Harness) -> Result<()>) -> Result<()> {
    let device = onecat_plan::test_env::gpu_device()?;
    let sess = Session::new(device)?;
    sess.bind_thread()?;
    let info = device_query(device)?;
    f(&Harness {
        sess: &sess,
        stream: sess.compute_stream(),
        volta_layout: ArchBackend::from_compute_capability(info.sm_major, info.sm_minor)
            == Some(ArchBackend::Sm70),
    })
}

/// Pseudo scales of the GLM shapes (H 4096, I 2048) and a small one, W13 and W2.
#[test]
#[ignore = "needs a GPU"]
fn plane_prepack_decodes_to_the_raster_prepack() -> Result<()> {
    with_card(|h| {
        for (experts, n_rows, groups, is_w13) in [
            (3usize, 4096usize, 256usize, true),
            (3, 4096, 128, false),
            (5, 512, 64, true),
            (5, 1024, 16, false),
        ] {
            let d = Dims {
                experts,
                n_rows,
                groups,
                is_w13,
            };
            h.check_tensor(
                d,
                &pseudo_scales(experts * n_rows, groups, 7 + n_rows as u64),
            )?;
        }
        Ok(())
    })
}

/// Real scales of the finished stage-4 GLM pack (`GLM_PACKS_DIR`, read-only): layer 43 holds the
/// widest spans (56 in `w2`), layer 3 the narrow ones. The pack may hold the scales as FP8 raster
/// or as six-bit planes (the manifest tag says which); planes are decoded to the raster first.
/// Ignored without the packs, so that a green run never means "nothing was checked":
/// `cargo test -- --ignored` with `GLM_PACKS_DIR` set.
#[test]
#[ignore = "needs GLM_PACKS_DIR: finished GLM-5.3 PP5 packs (FP8 raster or six-bit planes)"]
fn real_pack_scales_survive_the_plane_prepack() -> Result<()> {
    let packs = onecat_plan::test_env::require_path("GLM_PACKS_DIR")?;
    with_card(|h| {
        for (stage, layer, proj) in [(4, 43, "w2"), (4, 43, "w13"), (0, 3, "w2"), (0, 3, "w13")] {
            let file = OnecwFile::open(&packs.join(format!("stage{stage}/rank0.1cw")))?;
            let meta_of = |name: &str| {
                file.tensor(name)
                    .ok_or_else(|| anyhow::anyhow!("missing '{name}'"))
            };
            // The codes `[E, N, K / 2]` give the shape in both scale formats.
            let prefix = format!("layers.{layer}.mlp.experts.{proj}");
            let codes = &meta_of(&format!("{prefix}.weight_packed"))?.shape;
            let [experts, n_rows, half_k] = codes[..] else {
                anyhow::bail!("the codes of {prefix} have shape {codes:?}");
            };
            let (experts, n_rows, groups) =
                (experts as usize, n_rows as usize, half_k as usize / 8);
            let name = format!("{prefix}.weight_scale");
            let meta = meta_of(&name)?;
            let stored = file.read_tensor_bytes(&name)?.expect("scale tensor bytes");
            let tagged = |format| -> Result<bool> {
                let (dtype, shape) = expert_scale_tag(format, experts, n_rows, groups)?;
                Ok(meta.dtype == dtype && meta.shape == shape)
            };
            let fp8 = if tagged(Nvfp4Scales::Fp8)? {
                stored
            } else if tagged(Nvfp4Scales::S6Planes)? {
                decode_scale_planes(&stored, experts, n_rows, groups)?
            } else {
                anyhow::bail!("{name}: {} {:?} is no scale format", meta.dtype, meta.shape);
            };
            eprintln!(
                "{name}: {experts} x {n_rows} x {groups}, stored as {}",
                meta.dtype
            );
            h.check_tensor(
                Dims {
                    experts,
                    n_rows,
                    groups,
                    is_w13: proj == "w13",
                },
                &fp8,
            )?;
        }
        Ok(())
    })
}
