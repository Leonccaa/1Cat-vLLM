// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! High-capacity KV storage. Native scheduling and physical device I/O
//! live in their respective adapters.
pub mod directory;
pub mod draft;
pub mod layout;
pub mod prefix;
pub mod store;
