// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Tool calls of earlier turns, as the client sends them back.

use serde_json::{Map, Value};
use tracing::warn;

/// Arguments of a tool call in the history, as the object the chat template reads. As in vLLM,
/// everything but a JSON object becomes an empty one: a call the model cut off cannot be repaired
/// by the client, and refusing it would end the conversation for good.
pub(crate) fn history_arguments(tool: &str, raw: Option<Value>) -> Value {
    let empty = Value::Object(Map::new());
    let value = match raw {
        None | Some(Value::Null) => return empty,
        Some(Value::String(text)) if text.is_empty() => return empty,
        Some(Value::String(text)) => match serde_json::from_str(&text) {
            Ok(value) => value,
            Err(_) => {
                warn!(
                    tool,
                    chars = text.chars().count(),
                    "tool call arguments in the history are not valid JSON, rendered as {{}}"
                );
                return empty;
            }
        },
        Some(value) => value,
    };
    let kind = match value {
        Value::Object(_) => return value,
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
    };
    warn!(
        tool,
        kind, "tool call arguments in the history are not a JSON object, rendered as {{}}"
    );
    empty
}
