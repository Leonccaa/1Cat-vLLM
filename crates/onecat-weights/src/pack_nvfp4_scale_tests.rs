// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Scale format of packed NVFP4 experts: GLM writes six-bit planes, Qwen4 keeps the FP8 raster.
//
// A synthetic per-expert checkpoint (compressed-tensors names, two experts, 64 x 64) goes through
// `prepare_moe_or_dense_mlp` and the pack writer; the raw source scale bytes are the gold.

use onecat_plan::{GLM_EXPERT_SCALES, Nvfp4Scales, QWEN4_EXPERT_SCALES};

use super::pack_qwen4_moe::{
    PreparedMoePayload, prepare_moe_or_dense_mlp, write_moe_payload_for_rank,
};
use super::tests::{TmpGuard, write_st};
use crate::onecw_writer::OnecwFile;
use crate::scale_planes::{decode_scale_planes, encode_scale_planes};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::StreamingOnecwWriter;

const EXPERTS: usize = 2;
const HIDDEN: usize = 64;
const INTER: usize = 64;
const GROUPS: usize = HIDDEN / 16;
const MLP: &str = "model.layers.0.mlp";

/// Scale bytes of one projection: positive finite e4m3 values within a span of 40 per row.
fn scale_rows(seed: usize, rows: usize) -> Vec<u8> {
    (0..rows * GROUPS)
        .map(|i| 0x20 + ((i * 7 + seed * 13) % 41) as u8)
        .collect()
}

struct Source {
    store: RawSafetensorsStore,
    /// `[expert][gate | up | down]` scale bytes as written to the checkpoint.
    scales: Vec<[Vec<u8>; 3]>,
    _tmp: TmpGuard,
}

/// Checkpoint with `EXPERTS` experts; `wide_row` sets one down-projection scale of expert 1 to a
/// byte 119 above the rest of its row.
fn source(tag: &str, wide_row: bool) -> Source {
    let tmp = TmpGuard::new(tag);
    let mut items: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut scales = Vec::new();
    for e in 0..EXPERTS {
        let mut per_expert = [
            scale_rows(3 * e, INTER),
            scale_rows(3 * e + 1, INTER),
            scale_rows(3 * e + 2, HIDDEN),
        ];
        if wide_row && e == 1 {
            per_expert[2][0] = 0x01;
            per_expert[2][1] = 0x78;
        }
        for (proj, (rows, scale)) in ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .zip([INTER, INTER, HIDDEN].into_iter().zip(&per_expert))
        {
            let prefix = format!("{MLP}.experts.{e}.{proj}");
            items.push((
                format!("{prefix}.weight_packed"),
                "U8",
                vec![rows, HIDDEN / 2],
                vec![0x21; rows * HIDDEN / 2],
            ));
            items.push((
                format!("{prefix}.weight_scale"),
                "F8_E4M3",
                vec![rows, GROUPS],
                scale.clone(),
            ));
        }
        scales.push(per_expert);
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = items
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
        .collect();
    let path = tmp.0.join("model.safetensors");
    write_st(&path, &refs);
    Source {
        store: RawSafetensorsStore::open(&path).unwrap(),
        scales,
        _tmp: tmp,
    }
}

fn prepare(src: &Source, scales: Nvfp4Scales) -> anyhow::Result<PreparedMoePayload> {
    prepare_moe_or_dense_mlp(
        &src.store,
        MLP,
        "layers.0.mlp",
        EXPERTS,
        HIDDEN,
        INTER,
        1,
        1,
        scales,
    )
}

/// Writes the payload as a one-rank pack and reopens it.
fn write_pack(payload: &PreparedMoePayload, tmp: &TmpGuard) -> OnecwFile {
    let path = tmp.0.join("out.1cw");
    let mut writer =
        StreamingOnecwWriter::create(&path, 0, 1, 1, 1, 0, None, None, "test", false).unwrap();
    write_moe_payload_for_rank(&mut writer, payload, 0).unwrap();
    writer.finish().unwrap();
    OnecwFile::open(&path).unwrap()
}

fn gate_up_down(src: &Source, scales: Nvfp4Scales) -> (Vec<u8>, Vec<u8>) {
    let (mut w13, mut w2) = (Vec::new(), Vec::new());
    for [gate, up, down] in &src.scales {
        let w13_rows = [gate.as_slice(), up.as_slice()].concat();
        match scales {
            Nvfp4Scales::Fp8 => {
                w13.extend(w13_rows);
                w2.extend_from_slice(down);
            }
            Nvfp4Scales::S6Planes => {
                w13.extend(encode_scale_planes(&w13_rows, 1, 2 * INTER, GROUPS).unwrap());
                w2.extend(encode_scale_planes(down, 1, HIDDEN, GROUPS).unwrap());
            }
        }
    }
    (w13, w2)
}

/// Qwen4 stays on the FP8 raster: the pack holds the checkpoint bytes, tagged `fp8_e4m3`.
#[test]
fn qwen4_experts_keep_the_fp8_raster_byte_for_byte() {
    let src = source("fp8", false);
    let payload = prepare(&src, QWEN4_EXPERT_SCALES).unwrap();
    let tmp = TmpGuard::new("fp8-out");
    let file = write_pack(&payload, &tmp);
    let (want_w13, want_w2) = gate_up_down(&src, Nvfp4Scales::Fp8);
    for (name, want, shape) in [
        (
            "w13",
            want_w13,
            vec![EXPERTS as i64, (2 * INTER) as i64, GROUPS as i64],
        ),
        (
            "w2",
            want_w2,
            vec![EXPERTS as i64, HIDDEN as i64, GROUPS as i64],
        ),
    ] {
        let tensor = format!("layers.0.mlp.experts.{name}.weight_scale");
        let meta = file.tensor(&tensor).unwrap();
        assert_eq!((meta.dtype.as_str(), &meta.shape), ("fp8_e4m3", &shape));
        assert_eq!(
            file.read_tensor_bytes(&tensor).unwrap(),
            Some(want),
            "{name}"
        );
    }
}

/// GLM gets card-independent planes, tagged `uint8`, that decode to the checkpoint's bytes.
#[test]
fn glm_experts_are_written_as_six_bit_planes() {
    let src = source("s6", false);
    let payload = prepare(&src, GLM_EXPERT_SCALES).unwrap();
    let tmp = TmpGuard::new("s6-out");
    let file = write_pack(&payload, &tmp);
    let (want_w13, want_w2) = gate_up_down(&src, Nvfp4Scales::S6Planes);
    for (name, want, rows, per_expert) in [
        ("w13", want_w13, 2 * INTER, 2 * INTER * (1 + 3 * GROUPS / 4)),
        ("w2", want_w2, HIDDEN, HIDDEN * (1 + 3 * GROUPS / 4)),
    ] {
        let tensor = format!("layers.0.mlp.experts.{name}.weight_scale");
        let meta = file.tensor(&tensor).unwrap();
        assert_eq!(
            (meta.dtype.as_str(), &meta.shape),
            ("uint8", &vec![EXPERTS as i64, per_expert as i64])
        );
        let got = file
            .read_tensor_bytes(&tensor)
            .unwrap()
            .expect("tensor bytes");
        assert_eq!(got, want, "{name}");
        // The planes carry exactly the checkpoint's scales.
        let decoded = decode_scale_planes(&got, EXPERTS, rows, GROUPS).unwrap();
        let raw: Vec<u8> = src
            .scales
            .iter()
            .flat_map(|[gate, up, down]| {
                if name == "w13" {
                    [gate.as_slice(), up.as_slice()].concat()
                } else {
                    down.clone()
                }
            })
            .collect();
        assert_eq!(decoded, raw, "{name} decoded");
    }
}

/// The planner sizes what the writer writes: the dims of the payload are the per-expert plane size.
#[test]
fn the_payload_dims_are_the_planes_the_planner_counts() {
    let src = source("dims", false);
    let PreparedMoePayload::Nvfp4 { dims, .. } = prepare(&src, GLM_EXPERT_SCALES).unwrap() else {
        panic!("expected an NVFP4 payload");
    };
    let planned =
        |rows, groups| GLM_EXPERT_SCALES.bytes_per_expert(rows, groups).unwrap() * EXPERTS;
    assert_eq!(dims.w13_s_nbytes, planned(2 * INTER, GROUPS) as u64);
    assert_eq!(dims.w2_s_nbytes, planned(HIDDEN, GROUPS) as u64);
}

/// A row whose scales span more than six bits cannot be packed: the packer fails and names the
/// layer part and the expert, it does not clamp. The FP8 raster of the same checkpoint packs.
#[test]
fn a_row_wider_than_six_bits_fails_the_glm_pack_loudly() {
    let src = source("wide", true);
    let err = prepare(&src, GLM_EXPERT_SCALES)
        .err()
        .expect("a 119-wide row must not pack");
    let text = format!("{err:#}");
    assert!(
        text.contains("w2 scales") && text.contains("expert 1") && text.contains("63"),
        "{text}"
    );
    prepare(&src, QWEN4_EXPERT_SCALES).expect("the FP8 raster holds any row");
}
