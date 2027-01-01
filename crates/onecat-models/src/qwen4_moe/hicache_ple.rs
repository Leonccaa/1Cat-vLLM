// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::*;
#[inline]
pub(super) fn encode_ngram_ctx(ctx: [i64; 2]) -> [u8; PLE_NGRAM_SLOT_BYTES] {
    let mut out = [0u8; PLE_NGRAM_SLOT_BYTES];
    out[..8].copy_from_slice(&ctx[0].to_le_bytes());
    out[8..16].copy_from_slice(&ctx[1].to_le_bytes());
    out
}

#[inline]
pub(super) fn decode_ngram_ctx(bytes: &[u8]) -> Result<[i64; 2]> {
    if bytes.len() < PLE_NGRAM_SLOT_BYTES {
        bail!(
            "Qwen4 PLE ngram_ctx host buffer too short: {} < {}",
            bytes.len(),
            PLE_NGRAM_SLOT_BYTES
        );
    }
    let c0 = i64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let c1 = i64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    Ok([c0, c1])
}

#[inline]
pub(super) fn write_ngram_ctx_to_host(dst_host_buf: HostMutPtr, byte_offset: usize, ctx: [i64; 2]) {
    let encoded = encode_ngram_ctx(ctx);
    dst_host_buf.byte_add(byte_offset).copy_from_slice(&encoded);
}

#[inline]
pub(super) fn read_ngram_ctx_from_host(
    src_host_buf: HostPtr,
    byte_offset: usize,
) -> Result<[i64; 2]> {
    let raw = src_host_buf
        .byte_add(byte_offset)
        .read_slice::<u8>(PLE_NGRAM_SLOT_BYTES);
    decode_ngram_ctx(raw)
}
