// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! High-capacity KV storage and per-rank copy pipelines. The caller supplies
//! native scheduling, snapshot layouts and device I/O.
pub mod directory;
pub mod draft;
pub mod layout;
pub mod prefix;
pub mod queue;
pub mod snapshot;
pub mod store;
