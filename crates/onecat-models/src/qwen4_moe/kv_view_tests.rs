// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::check_dense_budget;

#[test]
fn dense_budget_must_fit_in_the_topk() {
    // Qwen4: 2048 tokens are 128 pages of 16, selection keeps 129.
    assert!(check_dense_budget(2048, 129, 16).is_ok());
    assert!(check_dense_budget(2064, 129, 16).is_ok());
    assert!(check_dense_budget(2065, 129, 16).is_err());
    assert!(check_dense_budget(2048, 129, 0).is_err());
}
