// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// `LinearWeight` as the LM head of onecat-models uses it.

use std::ffi::c_void;
use std::fs;

use anyhow::Result;
use onecat_ops::{DevicePtr, OnecatGgmlType, Session};
use onecat_weights::{LinearWeight, LoadOptions, OnecwWriter, WeightArena};

use crate::blocks::{LmHeadWeight, resolve_linear_lm_head};

#[test]
fn lm_head_from_linear_keeps_fp16_fast_path_and_routes_gguf_via_linear() {
    let fake_ptr = DevicePtr::from_raw(0x1000usize as *const c_void);
    let fp16 = LmHeadWeight::from_linear(LinearWeight::Fp16 {
        weight: fake_ptr,
        n: 1024,
        k: 2048,
    });
    assert!(matches!(fp16, LmHeadWeight::RawFp16(p) if p == fake_ptr));
    assert_eq!(fp16.as_fp16_ptr(), Some(fake_ptr));
    assert!(fp16.is_active());

    let gguf = LmHeadWeight::from_linear(LinearWeight::GgufNative {
        weight: fake_ptr,
        ggml_type: OnecatGgmlType::ONECAT_GGML_Q6_K,
        n: 248_320,
        k: 2048,
    });
    assert!(matches!(
        gguf,
        LmHeadWeight::Linear(LinearWeight::GgufNative { .. })
    ));
    assert_eq!(gguf.as_fp16_ptr(), None);
    assert!(gguf.is_active());
}

/// Packed codes without their scales are a weight the arena holds and cannot bind: an error,
/// never replaced by the tied embedding, while a name with no weight at all still is.
#[test]
#[ignore = "needs a GPU; run with --ignored on the card chosen by CUDA_VISIBLE_DEVICES"]
fn a_weight_that_cannot_be_bound_is_an_error_not_absent_gpu() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("onecat-linear-opt-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let mut writer = OnecwWriter::create(dir.join("rank0.1cw"), 0, 1, 1, 1, "test", false, false)?;
    writer.add_tensor(
        "lm_head.weight_packed",
        Some(&[0u8; 512]),
        "nvfp4_e2m1",
        "nvfp4_raw",
        vec![32, 16],
        512,
        false,
        1.0,
        false,
    )?;
    writer.finish()?;
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let arena = WeightArena::load_rank(&sess, None, &dir, 0, 1, &LoadOptions::default())?;
    fs::remove_dir_all(&dir)?;

    let tied =
        |name| resolve_linear_lm_head(&arena, &[name], DevicePtr::null(), true, 32, 32, 1, 0);
    assert!(tied("absent").is_ok());
    let error = tied("lm_head").expect_err("a broken lm_head was replaced by the embedding");
    assert!(
        format!("{error:#}").contains("lm_head.weight_scale"),
        "{error:#}"
    );
    Ok(())
}
