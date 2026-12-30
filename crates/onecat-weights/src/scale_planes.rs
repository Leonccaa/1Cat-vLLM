// SPDX-License-Identifier: Apache-2.0
// Six-bit scale planes for NVFP4 expert block scales (FP8 e4m3, one byte per 16 weights).
//
// A scale matrix `[E][N][G]` (expert, output row, K group) is stored per expert and row as
//   base  = min over the row's G bytes          (one byte)
//   delta = byte - base, 0..=63                 (six bits)
// and `byte = base + delta` is reconstructed exactly, so a kernel sees the same FP8 bytes as today.
// Positive e4m3 bytes (0..=0x7E) order like integers, which is why a plain integer difference works.
//
// Card-independent raw layout, per expert, three planes one after the other (`base`, `lo`, `hi`):
//   base[N]        : base of row n at byte n.
//   lo[N * G / 2]  : row n owns bytes n*G/2 ..; group g is the low nibble (bits 0..3) of byte g/2
//                    when g is even and the high nibble (bits 4..7) when g is odd. Nibble = delta & 15.
//   hi[N * G / 4]  : row n owns bytes n*G/4 ..; group g sits in byte g/4 at bit 2*(g % 4) (two bits,
//                    little end first). Value = delta >> 4.
// Size per expert is N * (1 + 3G/4) bytes, G must be divisible by 4, so lo and hi keep every row
// byte-aligned and the whole expert occupies the same bytes as its later card-ordered planes.
//
// Why row-major with the low group in the low bits: a repack kernel reaches the bits of (n, g) with
// two shifts and no cross-row index math, and the planes of one row stay contiguous whatever
// permutation (V100 lanes, RTX columns 8n+g) the card order applies afterwards.
//
// Encoding is fail-closed: a row span above 63 or a byte at or above 0x7F (e4m3 NaN, or a sign bit)
// is an error naming expert and row. There is no wider fallback, because the tensor size must not
// depend on the data.

use anyhow::{Context, Result, bail, ensure};

/// Largest span `max - min` of one row that six bits carry.
pub const MAX_ROW_SPAN: u8 = 63;
/// Scale bytes from this value on are not finite positive e4m3 values.
pub const FIRST_INVALID_BYTE: u8 = 0x7F;

fn check_shape(rows: usize, groups: usize) -> Result<()> {
    ensure!(
        groups > 0 && groups.is_multiple_of(4),
        "scale planes need a group count divisible by 4, got {groups}"
    );
    ensure!(rows > 0, "scale planes need at least one row");
    Ok(())
}

/// `experts * per_expert` bytes; a shape whose product overflows is an error, not a wrapped size.
fn checked_bytes(experts: usize, per_expert: usize) -> Result<usize> {
    experts
        .checked_mul(per_expert)
        .with_context(|| format!("{experts} experts of {per_expert} bytes overflow"))
}

/// Scale bytes of one expert in the raster layout: `rows * groups`; an overflowing shape is an error.
fn matrix_bytes(rows: usize, groups: usize) -> Result<usize> {
    rows.checked_mul(groups)
        .with_context(|| format!("{rows} rows of {groups} groups overflow"))
}

/// Bytes of one expert in the raw layout: `rows * (1 + 3 * groups / 4)`.
pub fn plane_bytes_per_expert(rows: usize, groups: usize) -> Result<usize> {
    check_shape(rows, groups)?;
    // `groups` is divisible by 4, so 3 * groups / 4 is exact; each product is checked.
    let per_row = groups
        .checked_mul(3)
        .and_then(|three_groups| three_groups.checked_add(4))
        .with_context(|| format!("{groups} groups per row overflow"))?
        / 4;
    rows.checked_mul(per_row)
        .with_context(|| format!("{rows} rows of {per_row} bytes overflow"))
}

/// Encodes `scales` (`[experts][rows][groups]` e4m3 bytes) into the raw layout, expert after expert.
pub fn encode_scale_planes(
    scales: &[u8],
    experts: usize,
    rows: usize,
    groups: usize,
) -> Result<Vec<u8>> {
    let per_expert = plane_bytes_per_expert(rows, groups)?;
    let matrix = matrix_bytes(rows, groups)?;
    ensure!(
        scales.len() == checked_bytes(experts, matrix)?,
        "scale matrix has {} bytes, expected {experts} x {rows} x {groups}",
        scales.len()
    );
    let mut out = vec![0u8; checked_bytes(experts, per_expert)?];
    for (expert, (src, dst)) in scales
        .chunks_exact(matrix)
        .zip(out.chunks_exact_mut(per_expert))
        .enumerate()
    {
        let (base, rest) = dst.split_at_mut(rows);
        let (lo, hi) = rest.split_at_mut(matrix / 2);
        for (row, bytes) in src.chunks_exact(groups).enumerate() {
            let (min, max) = bytes
                .iter()
                .fold((u8::MAX, u8::MIN), |(lo, hi), &b| (lo.min(b), hi.max(b)));
            if max >= FIRST_INVALID_BYTE {
                bail!("expert {expert} row {row}: scale byte {max:#04x} is not below 0x7f");
            }
            if max - min > MAX_ROW_SPAN {
                bail!(
                    "expert {expert} row {row}: span {} ({min:#04x}..{max:#04x}) exceeds {MAX_ROW_SPAN}",
                    max - min
                );
            }
            base[row] = min;
            let lo_row = &mut lo[row * groups / 2..(row + 1) * groups / 2];
            let hi_row = &mut hi[row * groups / 4..(row + 1) * groups / 4];
            for (group, &byte) in bytes.iter().enumerate() {
                let delta = byte - min;
                lo_row[group / 2] |= (delta & 15) << (4 * (group % 2));
                hi_row[group / 4] |= (delta >> 4) << (2 * (group % 4));
            }
        }
    }
    Ok(out)
}

/// Inverse of [`encode_scale_planes`]: returns `[experts][rows][groups]` e4m3 bytes.
pub fn decode_scale_planes(
    planes: &[u8],
    experts: usize,
    rows: usize,
    groups: usize,
) -> Result<Vec<u8>> {
    let per_expert = plane_bytes_per_expert(rows, groups)?;
    let matrix = matrix_bytes(rows, groups)?;
    ensure!(
        planes.len() == checked_bytes(experts, per_expert)?,
        "scale planes have {} bytes, expected {experts} x {per_expert}",
        planes.len()
    );
    let mut out = vec![0u8; checked_bytes(experts, matrix)?];
    for (expert, (src, dst)) in planes
        .chunks_exact(per_expert)
        .zip(out.chunks_exact_mut(matrix))
        .enumerate()
    {
        let (base, rest) = src.split_at(rows);
        let (lo, hi) = rest.split_at(matrix / 2);
        for (row, bytes) in dst.chunks_exact_mut(groups).enumerate() {
            let lo_row = &lo[row * groups / 2..(row + 1) * groups / 2];
            let hi_row = &hi[row * groups / 4..(row + 1) * groups / 4];
            for (group, byte) in bytes.iter_mut().enumerate() {
                let nibble = (lo_row[group / 2] >> (4 * (group % 2))) & 15;
                let high = (hi_row[group / 4] >> (2 * (group % 4))) & 3;
                // Planes the encoder wrote never overflow; a damaged base byte must not wrap.
                *byte = base[row]
                    .checked_add(nibble + (high << 4))
                    .filter(|value| *value < FIRST_INVALID_BYTE)
                    .with_context(|| {
                        format!("expert {expert} row {row} group {group}: base plus delta leaves the e4m3 range")
                    })?;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "scale_planes_tests.rs"]
mod tests;
