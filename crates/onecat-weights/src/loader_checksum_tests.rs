// SPDX-License-Identifier: Apache-2.0
//! Tests of the hashes the loader checks while it reads the payload of a rank file, and of the
//! hash the streaming writer records for a tensor it writes in chunks. They need no GPU: the
//! payload goes to host memory in the order `WeightArena::load_rank` sends it to its pinned ring.
//! One ignored test repeats the check through `load_rank` on a card.

use std::fs;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::Result;
use onecat_ops::Session;

use super::PayloadChecks;
use crate::format::{OnecwManifest, OnecwTensorMeta, fnv1a_64};
use crate::loader::{LoadOptions, WeightArena};
use crate::loader_vision::{drop_vision, next_read};
use crate::onecw_writer::OnecwFile;
use crate::stream_writer::StreamingOnecwWriter;

const RANK_FILE: &str = "rank0.1cw";

fn pattern(len: usize, step: usize) -> Vec<u8> {
    (0..len).map(|i| (i * step % 251) as u8).collect()
}

/// A manifest over `image`, the payload of one rank file whose first byte is arena byte `base`:
/// every `(name, file position, length, hashed)` becomes a tensor.
fn manifest(image: &[u8], base: u64, tensors: &[(&str, usize, usize, bool)]) -> OnecwManifest {
    let tensors = tensors
        .iter()
        .map(|&(name, at, len, hashed)| OnecwTensorMeta {
            name: name.to_string(),
            offset: base + at as u64,
            nbytes: len as u64,
            dtype: "uint8".to_string(),
            layout: "row_major".to_string(),
            shape: vec![len as i64],
            replicated: false,
            fnv64: if hashed {
                fnv1a_64(&image[at..at + len])
            } else {
                0
            },
            global_scale: 1.0,
        })
        .collect();
    OnecwManifest {
        format: "1cw_v1".to_string(),
        model_arch: "test".to_string(),
        rank: 0,
        world_size: 1,
        tp_size: 1,
        pp_size: 1,
        arena_bytes: base + image.len() as u64,
        replicated_bytes: 0,
        file_data_offset_in_arena: base,
        data_bytes: image.len() as u64,
        tensors,
    }
}

/// Two hashed tensors with an unhashed one and padding between them.
fn two_hashed() -> (Vec<u8>, OnecwManifest) {
    let image = pattern(2304, 7);
    let tensors = [
        ("first", 0, 1000, true),
        ("plain", 1024, 500, false),
        ("second", 1536, 700, true),
    ];
    let manifest = manifest(&image, 0, &tensors);
    (image, manifest)
}

/// The checks of `manifest` for a rank file with `data_bytes` of payload.
fn checks_of(manifest: &OnecwManifest, skips: &[(u64, u64)], data_bytes: usize) -> PayloadChecks {
    PayloadChecks::new(manifest, skips, data_bytes as u64, Path::new(RANK_FILE)).unwrap()
}

/// Passes `image` through the checks in the loader's order: chunks of at most `chunk` bytes, the
/// `skips` left out, then the end of the payload.
fn read(
    image: &[u8],
    manifest: &OnecwManifest,
    skips: &[(u64, u64)],
    chunk: usize,
) -> Result<PayloadChecks> {
    let mut checks = checks_of(manifest, skips, image.len());
    let mut done = 0;
    while done < image.len() {
        let Some((len, _)) = next_read(&mut done, skips, image.len(), chunk) else {
            continue;
        };
        checks.feed(done as u64, &image[done..done + len])?;
        done += len;
    }
    checks.finish()?;
    Ok(checks)
}

fn refusal(result: Result<PayloadChecks>) -> String {
    format!("{:#}", result.err().expect("the payload must be refused"))
}

#[test]
fn chunks_of_any_size_verify_every_hashed_tensor() {
    let (image, manifest) = two_hashed();
    for chunk in [1, 7, 256, 1000, 1024, 1025, 5000] {
        let checks = read(&image, &manifest, &[], chunk).unwrap();
        assert_eq!(checks.first_open, 2, "chunk {chunk}");
    }
}

#[test]
fn a_flipped_byte_fails_naming_its_tensor() {
    for (flip, name) in [
        (0, "first"),
        (999, "first"),
        (1536, "second"),
        (2235, "second"),
    ] {
        let (mut image, manifest) = two_hashed();
        image[flip] ^= 0x10;
        let message = refusal(read(&image, &manifest, &[], 300));
        assert!(
            message.contains(&format!("tensor '{name}' FNV-1a mismatch")),
            "{flip}: {message}"
        );
    }
}

#[test]
fn bytes_without_a_recorded_hash_are_not_checked() {
    // Padding and a tensor with `fnv64 == 0`.
    for flip in [1010, 1024, 1523, 2300] {
        let (mut image, manifest) = two_hashed();
        image[flip] ^= 0x10;
        assert_eq!(read(&image, &manifest, &[], 300).unwrap().first_open, 2);
    }
    // A pack that recorded no hash at all.
    let (mut image, mut manifest) = two_hashed();
    for tensor in &mut manifest.tensors {
        tensor.fnv64 = 0;
    }
    image[5] ^= 0x10;
    assert!(read(&image, &manifest, &[], 300).unwrap().hashed.is_empty());
}

#[test]
fn a_hashed_tensor_that_ends_past_the_payload_is_refused() {
    let (_, manifest) = two_hashed();
    let message = refusal(PayloadChecks::new(
        &manifest,
        &[],
        2000,
        Path::new(RANK_FILE),
    ));
    assert!(
        message.contains(
            "hashed tensor 'second' ends at byte 2236 of the 2000-byte payload of rank0.1cw"
        ),
        "{message}"
    );
}

#[test]
fn a_hashed_tensor_the_reads_pass_over_is_refused() {
    let (image, manifest) = two_hashed();
    let mut checks = checks_of(&manifest, &[], image.len());
    checks.feed(0, &image[..400]).unwrap();
    let message = format!("{:#}", checks.feed(600, &image[600..]).unwrap_err());
    assert!(
        message.contains("tensor 'first' was not read completely: bytes 400..600"),
        "{message}"
    );
}

#[test]
fn a_payload_that_ends_inside_a_hashed_tensor_is_refused() {
    let (image, manifest) = two_hashed();
    for (fed, name, stopped) in [(0, "first", 0), (500, "first", 500), (2000, "second", 2000)] {
        let mut checks = checks_of(&manifest, &[], image.len());
        checks.feed(0, &image[..fed]).unwrap();
        let message = format!("{:#}", checks.finish().unwrap_err());
        assert!(
            message.contains(&format!(
                "tensor '{name}' of rank0.1cw was not read completely: its FNV-1a check stopped \
                 at byte {stopped}"
            )),
            "{fed}: {message}"
        );
    }
}

#[test]
fn a_hashed_tensor_without_bytes_is_not_waited_for() {
    let image = pattern(2304, 7);
    let tensors = [
        ("first", 0, 1000, true),
        ("empty", 1000, 0, true),
        ("second", 1536, 700, true),
    ];
    let manifest = manifest(&image, 0, &tensors);
    assert_ne!(manifest.tensors[1].fnv64, 0);
    for chunk in [300, 5000] {
        let checks = read(&image, &manifest, &[], chunk).unwrap();
        assert_eq!((checks.hashed.len(), checks.first_open), (2, 2), "{chunk}");
    }
}

#[test]
fn tensors_after_a_run_the_loader_skips_are_hashed_at_their_file_position() {
    let image = pattern(3584, 5);
    let tensors = [
        ("embed", 0, 1000, true),
        ("visual.a", 1024, 512, true),
        ("layers.0", 1536, 1024, true),
        ("visual.b", 2560, 512, true),
        ("layers.1", 3072, 512, true),
    ];
    let mut manifest = manifest(&image, 0, &tensors);
    let skips = drop_vision(&mut manifest, image.len() as u64).skips;
    assert_eq!(skips, vec![(1024, 1536), (2560, 3072)]);

    for chunk in [100, 4096] {
        let checks = read(&image, &manifest, &skips, chunk).unwrap();
        assert_eq!(checks.first_open, 3, "chunk {chunk}");
    }
    for (flip, name) in [(1536, "layers.0"), (3100, "layers.1")] {
        let mut image = image.clone();
        image[flip] ^= 0x10;
        let message = refusal(read(&image, &manifest, &skips, 100));
        assert!(
            message.contains(&format!("tensor '{name}' FNV-1a mismatch")),
            "{flip}: {message}"
        );
    }
    // A skipped run is not read, so it is not hashed either.
    let mut image = image.clone();
    image[1100] ^= 0x10;
    assert_eq!(read(&image, &manifest, &skips, 100).unwrap().first_open, 3);
}

#[test]
fn a_replicated_tensor_that_another_rank_holds_is_not_expected_in_this_file() {
    let image = pattern(768, 3);
    let mut manifest = manifest(&image, 1024, &[("layers.0", 0, 700, true)]);
    manifest.tensors.push(OnecwTensorMeta {
        name: "embed".to_string(),
        offset: 0,
        nbytes: 1000,
        fnv64: 0x1234,
        ..manifest.tensors[0].clone()
    });
    let checks = read(&image, &manifest, &[], 256).unwrap();
    assert_eq!((checks.hashed.len(), checks.first_open), (1, 1));
}

/// A directory under the system's temporary one, removed when the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "onecat-payload-checks-{tag}-{}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn rank_file(&self) -> PathBuf {
        self.0.join(RANK_FILE)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The streamed tensor spans several of the loader's smallest chunks (1 MiB).
const STREAMED_BYTES: usize = 3 * 1024 * 1024 + 5;

/// Writes a rank file with a tensor added whole, one streamed in chunks (returned) and one that
/// never gets a hash; `checksum` is the packers' option.
fn write_rank_file(path: &Path, checksum: bool) -> Vec<u8> {
    let mut writer =
        StreamingOnecwWriter::create(path, 0, 1, 1, 1, 0, None, None, "test", false).unwrap();
    let add = |writer: &mut StreamingOnecwWriter, name: &str, bytes: &[u8], hashed: bool| {
        let (shape, nbytes) = (vec![bytes.len() as i64], bytes.len() as u64);
        writer
            .add_tensor(
                name,
                Some(bytes),
                "uint8",
                "row_major",
                shape,
                nbytes,
                false,
                1.0,
                hashed,
            )
            .unwrap();
    };
    add(&mut writer, "head", &pattern(300, 7), checksum);
    let streamed = pattern(STREAMED_BYTES, 3);
    writer
        .begin_streamed_tensor(
            "experts",
            "uint8",
            "row_major",
            vec![STREAMED_BYTES as i64],
            STREAMED_BYTES as u64,
            false,
            1.0,
            checksum,
        )
        .unwrap();
    for chunk in streamed.chunks(177_777) {
        writer.write_streamed_chunk(chunk).unwrap();
    }
    writer.end_streamed_tensor().unwrap();
    add(&mut writer, "plain", &pattern(400, 11), false);
    writer.finish().unwrap();
    streamed
}

/// Reads the payload of a rank file the way the loader does, into host memory.
fn read_rank_file(path: &Path, chunk: usize) -> Result<()> {
    let (file, header, manifest) = OnecwFile::read_metadata(path)?;
    let data_bytes = header.data_bytes as usize;
    let mut checks = PayloadChecks::new(&manifest, &[], header.data_bytes, path)?;
    let mut slot = vec![0u8; chunk];
    let mut done = 0;
    while done < data_bytes {
        let len = (data_bytes - done).min(chunk);
        let file_offset = header.data_offset + done as u64;
        checks.pread(&file, slot.as_mut_ptr(), file_offset, done, len, 2)?;
        done += len;
    }
    checks.finish()
}

fn flip_byte(path: &Path, tensor: &str, at: u64) {
    let position = {
        let file = OnecwFile::open(path).unwrap();
        let meta = file.tensor(tensor).unwrap();
        file.header().data_offset + meta.offset - file.manifest().file_data_offset_in_arena + at
    };
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let mut byte = [0u8; 1];
    file.read_exact_at(&mut byte, position).unwrap();
    file.write_all_at(&[byte[0] ^ 0x01], position).unwrap();
}

#[test]
fn a_tensor_written_in_chunks_records_the_hash_of_its_bytes() {
    let scratch = Scratch::new("writer");
    let path = scratch.rank_file();

    let streamed = write_rank_file(&path, true);
    let file = OnecwFile::open(&path).unwrap();
    assert_eq!(file.tensor("experts").unwrap().fnv64, fnv1a_64(&streamed));
    // `read_tensor_bytes` compares the bytes with the recorded hash.
    assert_eq!(file.read_tensor_bytes("experts").unwrap(), Some(streamed));

    write_rank_file(&path, false);
    let file = OnecwFile::open(&path).unwrap();
    assert!(file.manifest().tensors.iter().all(|t| t.fnv64 == 0));
}

#[test]
fn reading_a_rank_file_checks_the_hashes_it_recorded() {
    let scratch = Scratch::new("read");
    let path = scratch.rank_file();
    write_rank_file(&path, true);
    for chunk in [4096, 1 << 20, 16 << 20] {
        read_rank_file(&path, chunk).unwrap();
    }
    let last = STREAMED_BYTES as u64 - 1;
    for (tensor, at) in [("head", 0), ("experts", 2500), ("experts", last)] {
        write_rank_file(&path, true);
        flip_byte(&path, tensor, at);
        let message = format!("{:#}", read_rank_file(&path, 4096).unwrap_err());
        // The refusal names the rank file and the tensor.
        assert!(
            message.contains(&format!(
                "{}: tensor '{tensor}' FNV-1a mismatch",
                path.display()
            )),
            "{tensor} {at}: {message}"
        );
    }
}

#[test]
fn a_flipped_byte_without_a_recorded_hash_passes() {
    let scratch = Scratch::new("unhashed");
    let path = scratch.rank_file();
    // A tensor the packer did not hash, in a pack with hashes.
    write_rank_file(&path, true);
    flip_byte(&path, "plain", 200);
    read_rank_file(&path, 4096).unwrap();
    // A pack written without the checksum option.
    write_rank_file(&path, false);
    flip_byte(&path, "experts", 2500);
    read_rank_file(&path, 4096).unwrap();
}

#[test]
fn a_truncated_rank_file_is_refused_before_its_payload_is_read() {
    let scratch = Scratch::new("truncated");
    let path = scratch.rank_file();
    write_rank_file(&path, true);
    let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
    let len = file.metadata().unwrap().len();
    file.set_len(len - 100).unwrap();
    let message = format!("{:#}", read_rank_file(&path, 4096).unwrap_err());
    assert!(message.contains("truncated .1cw shard"), "{message}");
}

/// The same through `WeightArena::load_rank` on device 0 (pick the card with
/// `CUDA_VISIBLE_DEVICES`), with the loader's smallest chunk so that the tensor spans several.
#[test]
#[ignore = "requires SM70"]
fn load_rank_checks_the_hashes_the_rank_file_recorded() -> Result<()> {
    let scratch = Scratch::new("load-rank");
    let path = scratch.rank_file();
    let session = Session::new(0)?;
    session.bind_thread()?;
    let opts = LoadOptions {
        chunk_bytes: 1024 * 1024,
        repack_qpn2: false,
        ..LoadOptions::default()
    };
    let load = || WeightArena::load_rank(&session, None, &scratch.0, 0, 1, &opts);

    write_rank_file(&path, true);
    assert!(load()?.has("experts"));
    for at in [2500, STREAMED_BYTES as u64 - 1] {
        write_rank_file(&path, true);
        flip_byte(&path, "experts", at);
        let message = format!("{:#}", load().err().expect("the load must be refused"));
        assert!(
            message.contains(&format!(
                "{}: tensor 'experts' FNV-1a mismatch",
                path.display()
            )),
            "{at}: {message}"
        );
    }
    write_rank_file(&path, false);
    flip_byte(&path, "experts", 2500);
    assert!(load()?.has("experts"));
    Ok(())
}
