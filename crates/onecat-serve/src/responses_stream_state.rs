// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — State held by the /v1/responses SSE state machine.

pub(super) enum ActiveResponseItem {
    None,
    Reasoning {
        item_id: String,
        output_index: usize,
        text: String,
    },
    Message {
        item_id: String,
        output_index: usize,
        text: String,
    },
    FunctionCall {
        item_id: String,
        call_id: String,
        name: String,
        output_index: usize,
        arguments: String,
    },
}

pub(crate) enum PendingResponseTerminal {
    Completed,
    Incomplete(&'static str),
    InvalidToolCall,
}
