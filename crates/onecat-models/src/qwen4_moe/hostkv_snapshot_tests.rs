// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

#[test]
fn state_parts_follow_their_own_slot_numbering_and_stay_in_bounds() {
    let part = |numbering| StatePart {
        base: DeviceMutPtr::from_raw_u64(0x1000),
        slot_bytes: 32,
        slots: 66,
        numbering,
    };
    let at = |numbering, logical, physical| {
        part(numbering)
            .at(logical, physical)
            .map(|p| (p.gpu.unwrap().as_u64() - 0x1000, p.bytes))
            .ok()
    };
    assert_eq!(at(Numbering::Physical, 33, 65), Some((65 * 32, 32)));
    assert_eq!(at(Numbering::Logical, 33, 65), Some((33 * 32, 32)));
    assert_eq!(at(Numbering::Physical, 33, 66), None);
    assert_eq!(at(Numbering::Logical, 66, 0), None);
}

#[test]
fn ple_context_keeps_signed_tokens_in_payload_order() {
    let ctx = [-4, 0x1234_5678_0000_0010];
    let bytes = encode_ngram_ctx(ctx);
    assert_eq!(bytes[..8], ctx[0].to_le_bytes());
    assert_eq!(decode_ngram_ctx(&bytes).unwrap(), ctx);
    assert!(decode_ngram_ctx(&bytes[1..]).is_err());
}
