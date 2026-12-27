// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Embed $ORIGIN and $ORIGIN/../lib RUNPATH into the `onecat` executable so
// co-located `lib1cat_<arch>.so` (and bundled CUDA runtime libs) resolve with zero LD_LIBRARY_PATH.
// When `ONECAT_RELEASE_BUILD=1` is set, omit absolute build-directory RPATHs so release
// binaries contain no build-host filesystem paths.

fn main() {
    println!("cargo:rerun-if-env-changed=ONECAT_BACKEND_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_SM70_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_SM75_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_SM80_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_SM86_LIB_DIR");
    println!("cargo:rerun-if-env-changed=ONECAT_RELEASE_BUILD");
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/../lib");
        let release_build = std::env::var("ONECAT_RELEASE_BUILD")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
        if !release_build {
            for var in [
                "ONECAT_BACKEND_LIB_DIR",
                "ONECAT_SM75_LIB_DIR",
                "ONECAT_SM80_LIB_DIR",
                "ONECAT_SM86_LIB_DIR",
                "ONECAT_SM70_LIB_DIR",
            ] {
                if let Ok(dir) = std::env::var(var)
                    && !dir.is_empty()
                {
                    println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{dir}");
                }
            }
        }
    }
}
