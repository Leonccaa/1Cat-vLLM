// SPDX-License-Identifier: Apache-2.0
//! `ONECAT_VISION=0|off|false|no`: the switch that loads any model without its vision tower, and
//! which tensors it leaves out. Read by the planner (the weight arena it budgets) and by the
//! `.1cw` loader (`onecat_weights::loader_vision`, the arena it allocates), so both agree.

/// `false` when `ONECAT_VISION` is `0`, `off`, `false` or `no` (any case).
pub fn vision_switched_on() -> bool {
    std::env::var("ONECAT_VISION").map_or(true, |v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

const VISION_PREFIXES: &[&str] = &[
    "visual.",
    "model.visual.",
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_tower.",
    "model.vision_tower.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "embed_vision.",
    "model.embed_vision.",
];

/// `true` for tensors that belong to a vision tower or its projector.
pub fn is_vision_tensor(name: &str) -> bool {
    VISION_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// Arena bytes `ONECAT_VISION` off leaves out of a pack whose manifest lists these tensors as
/// `(name, nbytes)`: every vision tensor, each padded to the 256-byte tensor alignment. Zero when
/// vision is on.
pub fn vision_bytes_left_out<'a>(tensors: impl Iterator<Item = (&'a str, u64)>) -> u64 {
    if vision_switched_on() {
        return 0;
    }
    tensors
        .filter(|(name, _)| is_vision_tensor(name))
        .map(|(_, nbytes)| nbytes.div_ceil(256) * 256)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::is_vision_tensor;

    #[test]
    fn vision_tensors_by_prefix() {
        assert!(is_vision_tensor("visual.blocks.0.attn.qkv.weight"));
        assert!(is_vision_tensor("vision_encoder.patch_conv.weight"));
        assert!(is_vision_tensor("patch_merger.merging_layer.weight"));
        assert!(!is_vision_tensor("model.layers.0.self_attn.q_proj.weight"));
        assert!(!is_vision_tensor("lm_head.weight"));
    }
}
