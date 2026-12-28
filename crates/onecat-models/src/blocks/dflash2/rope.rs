// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 1CatAI and contributors
//! Sharing an immutable FP32 cos/sin table made by rope_init_fp64_cache.

use std::sync::Arc;

use onecat_ops::DeviceBuffer;

/// Exact identity for the plain FP64-initialized, FP32 stored rotary table.
/// A different RoPE representation or initializer must not use this key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RopeTableKey {
    device: i32,
    max_pos: usize,
    head_dim: i32,
    theta_bits: u64,
    scale_bits: u64,
}

impl RopeTableKey {
    pub(crate) fn new(device: i32, max_pos: usize, head_dim: i32, theta: f64, scale: f64) -> Self {
        Self {
            device,
            max_pos,
            head_dim,
            theta_bits: theta.to_bits(),
            scale_bits: scale.to_bits(),
        }
    }

    fn bytes(self) -> Option<usize> {
        self.max_pos
            .checked_mul(usize::try_from(self.head_dim).ok()?)?
            .checked_mul(4)
    }
}

/// Owns a reference to an already initialized same-device rotary table.
/// The caller and drafter use the same stream during initialization and retain the table
/// through all captured graphs via Arc ownership. Neither path writes it after creation.
pub(crate) struct SharedDFlash2Rope {
    pub(crate) buffer: Arc<DeviceBuffer>,
    pub(crate) key: RopeTableKey,
}

impl SharedDFlash2Rope {
    pub(crate) fn into_matching(self, key: RopeTableKey) -> Option<Arc<DeviceBuffer>> {
        (self.key == key && key.bytes() == Some(self.buffer.len())).then_some(self.buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::RopeTableKey;

    #[test]
    fn shared_dflash2_rope_identity_requires_exact_geometry_and_bits() {
        let k = RopeTableKey::new(0, 768_000, 128, 10_000.0, 1.0);
        assert_eq!(k, RopeTableKey::new(0, 768_000, 128, 10_000.0, 1.0));
        assert_ne!(k, RopeTableKey::new(1, 768_000, 128, 10_000.0, 1.0));
        assert_ne!(k, RopeTableKey::new(0, 767_999, 128, 10_000.0, 1.0));
        assert_ne!(k, RopeTableKey::new(0, 768_000, 64, 10_000.0, 1.0));
        assert_ne!(
            k,
            RopeTableKey::new(
                0,
                768_000,
                128,
                f64::from_bits(10_000.0f64.to_bits() + 1),
                1.0
            )
        );
        assert_ne!(k, RopeTableKey::new(0, 768_000, 128, 10_000.0, 0.5));
        assert_eq!(k.bytes(), Some(375 * 1024 * 1024));
        assert_eq!(
            RopeTableKey::new(0, 655_360, 128, 10_000.0, 1.0).bytes(),
            Some(320 * 1024 * 1024)
        );
        assert_eq!(
            RopeTableKey::new(0, usize::MAX, 128, 10_000.0, 1.0).bytes(),
            None
        );
    }
}
