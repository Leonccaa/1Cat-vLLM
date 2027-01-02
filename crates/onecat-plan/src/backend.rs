// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Multi-Architecture Native Backend Plugin Boundary.

//! Architecture-aware native backend selection, dynamic library resolution, and
//! capability discovery for `lib1cat_<arch>.so` plugins (`sm70`, `sm75`, `sm80`, `sm86`, `sm89`, `sm90`).

use std::fmt;
use std::path::{Path, PathBuf};

use anyhow::Result;
use onecat_ops::{BackendInfo, DeviceInfo, OnecatBackendCaps};
use serde::{Deserialize, Serialize};

use crate::config::EngineConfig;
use crate::model_config::ModelConfig;
use crate::plan::SM70ExecutionPlan;
use crate::scheduler_config::SchedulerPolicyConfig;

/// Supported NVIDIA GPU architecture backend plugins.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArchBackend {
    /// NVIDIA Volta (`sm_70`, e.g., V100).
    Sm70,
    /// NVIDIA Turing (`sm_75`, e.g., RTX 2080 Ti / Quadro RTX 8000 / T4).
    Sm75,
    /// NVIDIA Ampere datacenter (`sm_80`, e.g., A100).
    Sm80,
    /// NVIDIA Ampere workstation/GeForce (`sm_86`, e.g., RTX 3090 / A40 / A10).
    Sm86,
    /// NVIDIA Ada Lovelace (`sm_89`, e.g., L40S / RTX 4090).
    Sm89,
    /// NVIDIA Hopper (`sm_90`, e.g., H100 / H200).
    Sm90,
    /// Intel Habana Gaudi 2 (`hl225`, whole-step compiled graph backend).
    Gaudi2,
}

impl ArchBackend {
    /// Map a CUDA compute capability `(major, minor)` to its native backend plugin.
    #[inline]
    pub const fn from_compute_capability(major: i32, minor: i32) -> Option<Self> {
        match (major, minor) {
            (7, 0) => Some(Self::Sm70),
            (7, 5) => Some(Self::Sm75),
            (8, 0) => Some(Self::Sm80),
            (8, 6) => Some(Self::Sm86),
            (8, 9) => Some(Self::Sm89),
            (9, 0) => Some(Self::Sm90),
            _ => None,
        }
    }

    /// The `onecat_query_backend_info` a library built for this architecture reports. Lets tests,
    /// also those of other crates, name the backend instead of reading the loaded library.
    pub fn backend_info(self) -> BackendInfo {
        BackendInfo {
            abi_version: onecat_ops::ONECAT_ABI_VERSION,
            min_sm: self.min_sm(),
            max_sm: self.max_sm(),
            caps_mask: BackendCapabilities::baseline_for_arch(self).bits(),
            arch_name: self.arch_name().to_string(),
            backend_lib: self.backend_lib_name().to_string(),
        }
    }

    /// Canonical lowercase architecture identifier (e.g., `"sm70"`).
    #[inline]
    pub const fn arch_name(self) -> &'static str {
        match self {
            Self::Sm70 => "sm70",
            Self::Sm75 => "sm75",
            Self::Sm80 => "sm80",
            Self::Sm86 => "sm86",
            Self::Sm89 => "sm89",
            Self::Sm90 => "sm90",
            Self::Gaudi2 => "gaudi2",
        }
    }

    /// Shared library filename for this backend plugin (e.g., `"lib1cat_sm70.so"`).
    #[inline]
    pub const fn backend_lib_name(self) -> &'static str {
        match self {
            Self::Sm70 => "lib1cat_sm70.so",
            Self::Sm75 => "lib1cat_sm75.so",
            Self::Sm80 => "lib1cat_sm80.so",
            Self::Sm86 => "lib1cat_sm86.so",
            Self::Sm89 => "lib1cat_sm89.so",
            Self::Sm90 => "lib1cat_sm90.so",
            Self::Gaudi2 => "lib1cat_gaudi2.so",
        }
    }

    /// Minimum SM version supported by this backend (`major * 10 + minor`, `0` for non-CUDA).
    #[inline]
    pub const fn min_sm(self) -> u32 {
        match self {
            Self::Sm70 => 70,
            Self::Sm75 => 75,
            Self::Sm80 => 80,
            Self::Sm86 => 86,
            Self::Sm89 => 89,
            Self::Sm90 => 90,
            Self::Gaudi2 => 0,
        }
    }

    /// Canonical uppercase architecture label (e.g., `"SM80"`).
    #[inline]
    pub const fn upper_arch_name(self) -> &'static str {
        match self {
            Self::Sm70 => "SM70",
            Self::Sm75 => "SM75",
            Self::Sm80 => "SM80",
            Self::Sm86 => "SM86",
            Self::Sm89 => "SM89",
            Self::Sm90 => "SM90",
            Self::Gaudi2 => "GAUDI2",
        }
    }

    /// Whether this CUDA backend has a first-class native AOT plugin in this build.
    #[inline]
    pub const fn is_native_cuda(self) -> bool {
        matches!(self, Self::Sm70 | Self::Sm75 | Self::Sm80 | Self::Sm86)
    }

    /// Per-architecture library directory override environment variable, if any.
    #[inline]
    pub const fn lib_dir_env_var(self) -> Option<&'static str> {
        match self {
            Self::Sm70 => Some("ONECAT_SM70_LIB_DIR"),
            Self::Sm75 => Some("ONECAT_SM75_LIB_DIR"),
            Self::Sm80 => Some("ONECAT_SM80_LIB_DIR"),
            Self::Sm86 => Some("ONECAT_SM86_LIB_DIR"),
            Self::Gaudi2 => Some("ONECAT_GAUDI2_LIB_DIR"),
            Self::Sm89 | Self::Sm90 => None,
        }
    }

    /// Hardware opt-in per-CTA shared memory ceiling in bytes (`0` if unchecked).
    #[inline]
    pub const fn max_shared_bytes(self) -> u64 {
        match self {
            Self::Sm70 => 96 * 1024,
            Self::Sm75 => 64 * 1024,
            Self::Sm80 => 164 * 1024,
            Self::Sm86 => 99 * 1024,
            Self::Sm89 => 99 * 1024,
            Self::Sm90 => 227 * 1024,
            Self::Gaudi2 => 0,
        }
    }

    /// Maximum SM version supported by this backend (`major * 10 + minor`, `0` for non-CUDA).
    #[inline]
    pub const fn max_sm(self) -> u32 {
        match self {
            Self::Sm70 => 70,
            Self::Sm75 => 75,
            Self::Sm80 => 80,
            Self::Sm86 => 86,
            Self::Sm89 => 89,
            Self::Sm90 => 90,
            Self::Gaudi2 => 0,
        }
    }
}

impl fmt::Display for ArchBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.arch_name())
    }
}

/// Typed wrapper over the `OnecatBackendCaps` capability bitmask reported by a backend plugin.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct BackendCapabilities {
    bits: u32,
}

impl BackendCapabilities {
    pub const WMMA_FP16: u32 = OnecatBackendCaps::ONECAT_CAP_WMMA_FP16 as u32;
    pub const NVLINK_P2P_LL: u32 = OnecatBackendCaps::ONECAT_CAP_NVLINK_P2P_LL as u32;
    pub const FP8_EMULATED: u32 = OnecatBackendCaps::ONECAT_CAP_FP8_EMULATED as u32;
    pub const FP8_NATIVE_TC: u32 = OnecatBackendCaps::ONECAT_CAP_FP8_NATIVE_TC as u32;
    pub const BF16_NATIVE: u32 = OnecatBackendCaps::ONECAT_CAP_BF16_NATIVE as u32;
    pub const TMA_WGMMA: u32 = OnecatBackendCaps::ONECAT_CAP_TMA_WGMMA as u32;
    pub const LORA_BGMV: u32 = OnecatBackendCaps::ONECAT_CAP_LORA_BGMV as u32;
    pub const MOE_GEGLU: u32 = OnecatBackendCaps::ONECAT_CAP_MOE_GEGLU as u32;
    pub const GREEN_CTX_LANE: u32 = OnecatBackendCaps::ONECAT_CAP_GREEN_CTX_LANE as u32;
    pub const KV_TQ4_QSA_D256: u32 = OnecatBackendCaps::ONECAT_CAP_KV_TQ4_QSA_D256 as u32;
    pub const COMPILED_GRAPH_BACKEND: u32 =
        OnecatBackendCaps::ONECAT_CAP_COMPILED_GRAPH_BACKEND as u32;
    pub const LOCKSTEP_DP_EP: u32 = OnecatBackendCaps::ONECAT_CAP_LOCKSTEP_DP_EP as u32;
    pub const PHASE_SEPARATED_ONLY: u32 = OnecatBackendCaps::ONECAT_CAP_PHASE_SEPARATED_ONLY as u32;
    pub const L3_NVME_KV: u32 = OnecatBackendCaps::ONECAT_CAP_L3_NVME_KV as u32;
    pub const CROSS_DP_KV_MIGRATE: u32 = OnecatBackendCaps::ONECAT_CAP_CROSS_DP_KV_MIGRATE as u32;

    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self { bits }
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.bits
    }

    #[inline]
    pub const fn contains(self, mask: u32) -> bool {
        (self.bits & mask) == mask
    }

    #[inline]
    pub fn from_backend_info(info: &BackendInfo) -> Self {
        Self {
            bits: info.caps_mask,
        }
    }

    /// Static baseline of the capabilities a given GPU architecture plugin reports. For the
    /// architectures that have a library (`Sm70`, `Sm75`, `Sm80`, `Sm86`) the test
    /// `baseline_matches_the_linked_library` checks it against `onecat_query_backend_info`.
    #[inline]
    pub const fn baseline_for_arch(arch: ArchBackend) -> Self {
        let bits = match arch {
            ArchBackend::Sm70 | ArchBackend::Sm75 => {
                Self::WMMA_FP16
                    | Self::NVLINK_P2P_LL
                    | Self::FP8_EMULATED
                    | Self::LORA_BGMV
                    | Self::MOE_GEGLU
                    | Self::GREEN_CTX_LANE
                    | Self::KV_TQ4_QSA_D256
            }
            ArchBackend::Sm80 | ArchBackend::Sm86 => {
                Self::WMMA_FP16
                    | Self::NVLINK_P2P_LL
                    | Self::FP8_EMULATED
                    | Self::BF16_NATIVE
                    | Self::LORA_BGMV
                    | Self::MOE_GEGLU
                    | Self::GREEN_CTX_LANE
                    | Self::KV_TQ4_QSA_D256
            }
            ArchBackend::Sm89 => {
                Self::WMMA_FP16
                    | Self::FP8_NATIVE_TC
                    | Self::BF16_NATIVE
                    | Self::LORA_BGMV
                    | Self::MOE_GEGLU
            }
            ArchBackend::Sm90 => {
                Self::WMMA_FP16
                    | Self::NVLINK_P2P_LL
                    | Self::FP8_NATIVE_TC
                    | Self::BF16_NATIVE
                    | Self::TMA_WGMMA
                    | Self::LORA_BGMV
                    | Self::MOE_GEGLU
            }
            ArchBackend::Gaudi2 => {
                Self::FP8_NATIVE_TC
                    | Self::BF16_NATIVE
                    | Self::COMPILED_GRAPH_BACKEND
                    | Self::LOCKSTEP_DP_EP
                    | Self::PHASE_SEPARATED_ONLY
                    | Self::L3_NVME_KV
                    | Self::CROSS_DP_KV_MIGRATE
            }
        };
        Self { bits }
    }

    #[inline]
    pub const fn has_wmma_fp16(self) -> bool {
        self.contains(Self::WMMA_FP16)
    }

    #[inline]
    pub const fn has_nvlink_p2p_ll(self) -> bool {
        self.contains(Self::NVLINK_P2P_LL)
    }

    #[inline]
    pub const fn has_fp8_emulated(self) -> bool {
        self.contains(Self::FP8_EMULATED)
    }

    #[inline]
    pub const fn has_fp8_native_tc(self) -> bool {
        self.contains(Self::FP8_NATIVE_TC)
    }

    #[inline]
    pub const fn has_bf16_native(self) -> bool {
        self.contains(Self::BF16_NATIVE)
    }

    #[inline]
    pub const fn has_tma_wgmma(self) -> bool {
        self.contains(Self::TMA_WGMMA)
    }

    #[inline]
    pub const fn has_lora_bgmv(self) -> bool {
        self.contains(Self::LORA_BGMV)
    }

    #[inline]
    pub const fn has_moe_geglu(self) -> bool {
        self.contains(Self::MOE_GEGLU)
    }

    #[inline]
    pub const fn is_compiled_graph_backend(self) -> bool {
        self.contains(Self::COMPILED_GRAPH_BACKEND)
    }

    #[inline]
    pub const fn has_lockstep_dp_ep(self) -> bool {
        self.contains(Self::LOCKSTEP_DP_EP)
    }

    #[inline]
    pub const fn requires_phase_separation(self) -> bool {
        self.contains(Self::PHASE_SEPARATED_ONLY)
    }

    #[inline]
    pub const fn has_l3_nvme_kv(self) -> bool {
        self.contains(Self::L3_NVME_KV)
    }

    #[inline]
    pub const fn has_cross_dp_kv_migrate(self) -> bool {
        self.contains(Self::CROSS_DP_KV_MIGRATE)
    }
}

/// Why `card` cannot run on the native library described by `backend`, or `None` when it can.
///
/// One library serves one architecture (`min_sm..=max_sm` of `onecat_query_backend_info`), so the
/// card's compute capability must lie in that range. The reason names the library the card needs.
/// A backend without a compute capability (`min_sm == max_sm == 0`, non-CUDA) serves every device
/// it reports.
pub fn backend_mismatch(backend: &BackendInfo, card: &DeviceInfo) -> Option<String> {
    if backend.min_sm == 0 && backend.max_sm == 0 {
        return None;
    }
    let sm = card.sm_major.max(0) as u32 * 10 + card.sm_minor.max(0) as u32;
    if (backend.min_sm..=backend.max_sm).contains(&sm) {
        return None;
    }
    let needed = match ArchBackend::from_compute_capability(card.sm_major, card.sm_minor) {
        Some(arch) => format!(
            "it needs {}; the loader takes the library of the first card of the process's own stage (without --devices: of the first visible card), so the cards of one stage must be of one architecture",
            arch.backend_lib_name()
        ),
        None => "no backend library exists for this architecture".to_string(),
    };
    Some(format!(
        "GPU {} ({}) is SM{}{} but the loaded backend {} serves SM{}..SM{}; {}",
        card.device_id,
        card.name,
        card.sm_major,
        card.sm_minor,
        backend.backend_lib,
        backend.min_sm,
        backend.max_sm,
        needed
    ))
}

/// Fails when the loaded library does not serve a card of the process's own pipeline stage
/// (`EngineConfig::stage_devices`). The cards of the other stages belong to other processes, each
/// with the library of its own cards, so they are not held against this one.
pub fn ensure_backend_serves_stage(
    backend: &BackendInfo,
    config: &EngineConfig,
    hw_infos: &[DeviceInfo],
) -> anyhow::Result<()> {
    for card in config.stage_devices() {
        if let Some(info) = hw_infos.iter().find(|info| info.device_id == card)
            && let Some(reason) = backend_mismatch(backend, info)
        {
            anyhow::bail!("{reason}");
        }
    }
    Ok(())
}

/// Resolve the on-disk shared library path for `arch` using deterministic search priority:
///
/// 1. Caller-provided `search_dirs` (in order)
/// 2. `ONECAT_BACKEND_LIB_DIR` environment variable
/// 3. The architecture's own directory variable, `ArchBackend::lib_dir_env_var` (`ONECAT_SM70_LIB_DIR`
///    for `Sm70`, `ONECAT_SM75_LIB_DIR` for `Sm75`, `ONECAT_SM80_LIB_DIR` for `Sm80`,
///    `ONECAT_SM86_LIB_DIR` for `Sm86`,
///    `ONECAT_GAUDI2_LIB_DIR` for `Gaudi2`; the others have none)
/// 4. Directory containing the running executable
pub fn resolve_backend_library(arch: ArchBackend, search_dirs: &[PathBuf]) -> Option<PathBuf> {
    let backend_dir = std::env::var_os("ONECAT_BACKEND_LIB_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let arch_dir = arch
        .lib_dir_env_var()
        .and_then(std::env::var_os)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    resolve_backend_library_with_env(
        arch,
        search_dirs,
        backend_dir.as_deref(),
        arch_dir.as_deref(),
        exe_dir.as_deref(),
    )
}

/// Pure, env-free library resolver used by [`resolve_backend_library`] and unit tests.
pub fn resolve_backend_library_with_env(
    arch: ArchBackend,
    search_dirs: &[PathBuf],
    backend_dir_env: Option<&Path>,
    arch_dir_env: Option<&Path>,
    exe_dir: Option<&Path>,
) -> Option<PathBuf> {
    let lib_name = arch.backend_lib_name();
    let arch_dir = arch_dir_env.filter(|_| arch.lib_dir_env_var().is_some());
    for dir in search_dirs.iter().map(PathBuf::as_path) {
        let candidate = dir.join(lib_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    for dir in [backend_dir_env, arch_dir, exe_dir].into_iter().flatten() {
        let candidate = dir.join(lib_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

impl SM70ExecutionPlan {
    /// [`Self::resolve`] for the backend library of `arch`, instead of the loaded one.
    pub fn resolve_for_arch(
        arch: ArchBackend,
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
    ) -> Result<Self> {
        Self::resolve_for_arch_with_dcp(arch, config, hw_infos, model_cfg, model_cfg.dcp_enabled)
    }

    /// [`Self::resolve_with_dcp`] for the backend library of `arch`.
    pub fn resolve_for_arch_with_dcp(
        arch: ArchBackend,
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
        enable_dcp: bool,
    ) -> Result<Self> {
        Self::resolve_for_backend(
            config,
            hw_infos,
            model_cfg,
            enable_dcp,
            SchedulerPolicyConfig::default(),
            &arch.backend_info(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let name = format!("onecat_backend_test_{tag}_{}_{nanos}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn compute_capability_mapping() {
        assert_eq!(
            ArchBackend::from_compute_capability(7, 0),
            Some(ArchBackend::Sm70)
        );
        assert_eq!(
            ArchBackend::from_compute_capability(8, 0),
            Some(ArchBackend::Sm80)
        );
        assert_eq!(
            ArchBackend::from_compute_capability(8, 6),
            Some(ArchBackend::Sm86)
        );
        assert_eq!(
            ArchBackend::from_compute_capability(8, 9),
            Some(ArchBackend::Sm89)
        );
        assert_eq!(
            ArchBackend::from_compute_capability(9, 0),
            Some(ArchBackend::Sm90)
        );
        assert_eq!(ArchBackend::from_compute_capability(6, 1), None);
        assert_eq!(
            ArchBackend::from_compute_capability(7, 5),
            Some(ArchBackend::Sm75)
        );
        assert_eq!(ArchBackend::from_compute_capability(7, 2), None);
    }

    #[test]
    fn backend_lib_names_and_ranges() {
        assert_eq!(ArchBackend::Sm70.arch_name(), "sm70");
        assert_eq!(ArchBackend::Sm70.backend_lib_name(), "lib1cat_sm70.so");
        assert_eq!(ArchBackend::Sm70.min_sm(), 70);
        assert_eq!(ArchBackend::Sm70.max_sm(), 70);

        assert_eq!(ArchBackend::Sm75.arch_name(), "sm75");
        assert_eq!(ArchBackend::Sm75.backend_lib_name(), "lib1cat_sm75.so");
        assert_eq!(ArchBackend::Sm75.min_sm(), 75);
        assert_eq!(ArchBackend::Sm75.max_sm(), 75);
        assert_eq!(
            ArchBackend::Sm75.lib_dir_env_var(),
            Some("ONECAT_SM75_LIB_DIR")
        );
        assert_eq!(ArchBackend::Sm90.lib_dir_env_var(), None);
        assert_eq!(
            ArchBackend::Gaudi2.lib_dir_env_var(),
            Some("ONECAT_GAUDI2_LIB_DIR")
        );

        assert_eq!(ArchBackend::Sm80.backend_lib_name(), "lib1cat_sm80.so");
        assert_eq!(ArchBackend::Sm86.backend_lib_name(), "lib1cat_sm86.so");
        assert_eq!(ArchBackend::Sm86.min_sm(), 86);
        assert_eq!(ArchBackend::Sm86.max_sm(), 86);
        assert_eq!(ArchBackend::Sm89.backend_lib_name(), "lib1cat_sm89.so");
        assert_eq!(ArchBackend::Sm90.backend_lib_name(), "lib1cat_sm90.so");
    }

    #[test]
    fn loader_table_and_arch_backend_agree_on_every_capability() {
        for major in 0..=12 {
            for minor in 0..=9 {
                assert_eq!(
                    onecat_ops::library_for_capability(major, minor),
                    ArchBackend::from_compute_capability(major, minor)
                        .map(ArchBackend::backend_lib_name),
                    "capability {major}.{minor}"
                );
            }
        }
    }

    #[test]
    fn baseline_matches_the_linked_library() {
        let linked = onecat_ops::query_backend_info().expect("query_backend_info");
        let arch = [
            ArchBackend::Sm70,
            ArchBackend::Sm75,
            ArchBackend::Sm80,
            ArchBackend::Sm86,
        ]
        .into_iter()
        .find(|arch| arch.arch_name() == linked.arch_name)
        .unwrap_or_else(|| panic!("unknown linked architecture {}", linked.arch_name));
        assert_eq!(arch.backend_info(), linked);
    }

    #[test]
    fn backend_capabilities_flags_and_baselines() {
        let sm70 = BackendCapabilities::baseline_for_arch(ArchBackend::Sm70);
        assert!(sm70.has_wmma_fp16());
        assert!(sm70.has_nvlink_p2p_ll());
        assert!(sm70.has_fp8_emulated());
        assert!(sm70.has_lora_bgmv());
        assert!(sm70.has_moe_geglu());
        assert!(!sm70.has_bf16_native());
        assert!(!sm70.has_fp8_native_tc());
        assert!(!sm70.has_tma_wgmma());

        let sm90 = BackendCapabilities::baseline_for_arch(ArchBackend::Sm90);
        assert!(sm90.has_tma_wgmma());
        assert!(sm90.has_fp8_native_tc());
        assert!(sm90.has_bf16_native());
        assert!(!sm90.has_fp8_emulated());

        let info = BackendInfo {
            abi_version: onecat_ops::ONECAT_ABI_VERSION,
            min_sm: 70,
            max_sm: 70,
            caps_mask: sm70.bits(),
            arch_name: "sm70".to_string(),
            backend_lib: "lib1cat_sm70.so".to_string(),
        };
        assert_eq!(BackendCapabilities::from_backend_info(&info), sm70);
    }

    #[test]
    fn resolve_backend_library_search_priority() {
        let dir_search = make_temp_dir("search");
        let dir_backend = make_temp_dir("backend");
        let dir_sm70 = make_temp_dir("sm70");
        let dir_exe = make_temp_dir("exe");
        let search = std::slice::from_ref(&dir_search);

        let lib_exe = dir_exe.join("lib1cat_sm70.so");
        fs::write(&lib_exe, b"exe").expect("write exe lib");

        // Fallback to exe sibling dir when earlier dirs have no library.
        let got = resolve_backend_library_with_env(
            ArchBackend::Sm70,
            search,
            Some(&dir_backend),
            Some(&dir_sm70),
            Some(&dir_exe),
        );
        assert_eq!(got, Some(lib_exe));

        // ONECAT_SM70_LIB_DIR beats exe dir for Sm70, but is ignored for Sm90.
        let lib_sm70 = dir_sm70.join("lib1cat_sm70.so");
        fs::write(&lib_sm70, b"sm70").expect("write sm70 lib");
        let got = resolve_backend_library_with_env(
            ArchBackend::Sm70,
            search,
            Some(&dir_backend),
            Some(&dir_sm70),
            Some(&dir_exe),
        );
        assert_eq!(got, Some(lib_sm70));
        let got_sm90 = resolve_backend_library_with_env(
            ArchBackend::Sm90,
            search,
            Some(&dir_backend),
            Some(&dir_sm70),
            Some(&dir_exe),
        );
        assert_eq!(got_sm90, None);

        // ONECAT_BACKEND_LIB_DIR beats ONECAT_SM70_LIB_DIR.
        let lib_backend = dir_backend.join("lib1cat_sm70.so");
        fs::write(&lib_backend, b"backend").expect("write backend lib");
        let got = resolve_backend_library_with_env(
            ArchBackend::Sm70,
            search,
            Some(&dir_backend),
            Some(&dir_sm70),
            Some(&dir_exe),
        );
        assert_eq!(got, Some(lib_backend));

        // Explicit search_dirs beats everything.
        let lib_search = dir_search.join("lib1cat_sm70.so");
        fs::write(&lib_search, b"search").expect("write search lib");
        let got = resolve_backend_library_with_env(
            ArchBackend::Sm70,
            search,
            Some(&dir_backend),
            Some(&dir_sm70),
            Some(&dir_exe),
        );
        assert_eq!(got, Some(lib_search));

        let _ = fs::remove_dir_all(&dir_search);
        let _ = fs::remove_dir_all(&dir_backend);
        let _ = fs::remove_dir_all(&dir_sm70);
        let _ = fs::remove_dir_all(&dir_exe);
    }

    #[test]
    fn resolve_backend_library_uses_the_turing_library_name_and_directory() {
        let dir_sm75 = make_temp_dir("sm75");
        let lib_sm75 = dir_sm75.join("lib1cat_sm75.so");
        fs::write(&lib_sm75, b"sm75").expect("write sm75 lib");
        let got =
            resolve_backend_library_with_env(ArchBackend::Sm75, &[], None, Some(&dir_sm75), None);
        assert_eq!(got, Some(lib_sm75));
        // The Volta library name is not found in the Turing directory.
        let got_sm70 =
            resolve_backend_library_with_env(ArchBackend::Sm70, &[], None, Some(&dir_sm75), None);
        assert_eq!(got_sm70, None);
        let _ = fs::remove_dir_all(&dir_sm75);
    }
}
