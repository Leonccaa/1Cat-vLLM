// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Architecture-agnostic runtime plugin link configuration.
use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=ONECAT_BACKEND_LIB");
    println!("cargo:rerun-if-env-changed=ONECAT_BACKEND_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_SM70_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_SM75_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_SM80_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_SM86_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_RELEASE_BUILD");

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));

    let header_dir = manifest_dir.join("../../csrc/core/include/onecat");
    if header_dir.exists() {
        println!("cargo:rerun-if-changed={}", header_dir.display());
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!("cargo:rustc-link-lib=dl");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib");
    }
}
