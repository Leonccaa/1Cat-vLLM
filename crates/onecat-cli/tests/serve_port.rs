// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::net::TcpListener;
use std::process::Command;

#[test]
fn serve_on_a_port_in_use_ends_before_it_looks_for_the_model() {
    let other = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = other.local_addr().unwrap().port().to_string();
    let output = Command::new(env!("CARGO_BIN_EXE_onecat"))
        .args(["serve", "--model", "/nonexistent/model", "--port", &port])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("cannot bind the HTTP port"), "{stderr}");
}
