// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Environment of the tests that need data or hardware this repository does not ship (a checkpoint,
// packs, a drafter, several cards), shared by the tests of every crate (feature `test-support`).
//
// Such a test carries `#[ignore = "needs <VARIABLE>: <what>"]` and asks for each variable here. A
// run with `--include-ignored` and a missing variable fails and names it; a test never returns
// early as a pass. `GLM5_TEST_GPU` means one thing only: the device a single-card test runs on
// (device 0 when unset). Whether a test runs at all is decided by `#[ignore]`, not by this file.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};

/// The device a single-card test runs on.
pub const GPU_VARIABLE: &str = "GLM5_TEST_GPU";

/// The value of `variable`; an unset or empty variable is an error that names it.
pub fn require(variable: &str) -> Result<String> {
    match std::env::var(variable) {
        Ok(value) if !value.is_empty() => Ok(value),
        _ => bail!(
            "{variable} is not set: this test needs external data and is #[ignore]d for that \
             reason (see its ignore message); run it only with the variable pointing at the data"
        ),
    }
}

/// The path in `variable`, see [`require`].
pub fn require_path(variable: &str) -> Result<PathBuf> {
    require(variable).map(PathBuf::from)
}

/// The device of a single-card test: `GLM5_TEST_GPU`, device 0 when it is unset.
pub fn gpu_device() -> Result<i32> {
    device_from(std::env::var(GPU_VARIABLE))
}

fn device_from(value: Result<String, std::env::VarError>) -> Result<i32> {
    match value {
        Ok(value) => value
            .parse()
            .with_context(|| format!("{GPU_VARIABLE}={value:?} is not a device index")),
        Err(std::env::VarError::NotPresent) => Ok(0),
        Err(err) => Err(err).context(GPU_VARIABLE),
    }
}

#[cfg(test)]
mod tests {
    use std::env::VarError;

    use super::*;

    const UNSET: &str = "ONECAT_TEST_ENV_NEVER_SET_PROBE";

    /// A missing variable is an error that names it, for the string and the path form.
    #[test]
    fn a_missing_variable_fails_and_names_itself() {
        for err in [
            require(UNSET).unwrap_err(),
            require_path(UNSET).unwrap_err(),
        ] {
            assert!(err.to_string().contains(UNSET), "{err}");
        }
    }

    /// An unset device variable is device 0 (never "skip"), a set one is parsed, garbage fails.
    #[test]
    fn the_gpu_variable_means_the_device() -> Result<()> {
        assert_eq!(device_from(Err(VarError::NotPresent))?, 0);
        assert_eq!(device_from(Ok("2".into()))?, 2);
        let err = device_from(Ok("two".into())).unwrap_err();
        assert!(err.to_string().contains(GPU_VARIABLE), "{err}");
        Ok(())
    }
}
