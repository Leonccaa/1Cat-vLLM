// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The order of the arguments in a forced tool call. A model writes them in the order that suits it,
// and the rules only go forwards: an argument that they want earlier than the model writes it can't
// come any more. The required ones all have to come, so they keep the order of the definition. An
// optional one may come anywhere between them.

use std::fmt::Write as _;

use serde_json::Value;

use super::tool_grammar::{lark_literal, normalize_schema_object};
use super::tool_grammar_dsml::{attach_root_defs, resolve_local_ref};

/// The right side of a rule for `required` in this order with any of `optional` around them. Writes
/// the rule `any_rule` for the optional ones to `g`.
pub(super) fn optional_anywhere(
    g: &mut String,
    any_rule: &str,
    required: &[String],
    optional: &[String],
) -> String {
    if optional.is_empty() {
        return required.join(" ");
    }
    let _ = writeln!(g, "{any_rule}: {}", optional.join(" | "));
    let mut all = format!("{any_rule}*");
    for rule in required {
        let _ = write!(all, " {rule} {any_rule}*");
    }
    all
}

/// The properties of a plain object with optional ones among them, in the order of the definition and
/// with whether they are required. None for a schema that says more about its object than that.
fn plain_properties(schema: &Value) -> Option<Vec<(&String, &Value, bool)>> {
    let known = |key: &str| {
        let prose = ["title", "description", "$schema", "$defs", "definitions"];
        let shape = ["type", "properties", "required", "additionalProperties"];
        prose.contains(&key) || shape.contains(&key) || matches!(key, "examples" | "strict")
    };
    let object = schema.as_object()?;
    let typed = object.get("type").is_none_or(|t| t == "object");
    let closed = object
        .get("additionalProperties")
        .is_none_or(|more| *more == Value::Bool(false));
    if !typed || !closed || !object.keys().all(|key| known(key)) {
        return None;
    }
    let properties = object.get("properties")?.as_object()?;
    let required: Vec<&str> = match object.get("required") {
        Some(names) => names.as_array()?.iter().filter_map(Value::as_str).collect(),
        None => Vec::new(),
    };
    if !required.iter().all(|name| properties.contains_key(*name)) {
        return None;
    }
    let all: Vec<_> = properties
        .iter()
        .map(|(key, value)| (key, value, required.contains(&key.as_str())))
        .collect();
    all.iter().any(|(_, _, required)| !required).then_some(all)
}

/// Writes the rule `args_<tag>`: the arguments of a tool as one JSON object.
pub(super) fn write_json_args(g: &mut String, tag: &str, schema: &Value) {
    let Some(properties) = plain_properties(schema) else {
        let schema = serde_json::to_string(schema).unwrap_or_else(|_| "{}".to_string());
        let _ = writeln!(g, "args_{tag}: %json {schema}");
        return;
    };
    let (space, comma) = (format!("ARGS_WS_{tag}"), format!("args_{tag}_comma"));
    let _ = writeln!(g, "{space}: /[ \\t\\r\\n]{{1,64}}/");
    let _ = writeln!(g, "{comma}: {space}? \",\" {space}?");
    let (mut required, mut optional) = (Vec::new(), Vec::new());
    for (i, (key, value, is_required)) in properties.into_iter().enumerate() {
        let rule = format!("args_{tag}_{i}");
        let key = serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_string());
        let value = attach_root_defs(
            normalize_schema_object(resolve_local_ref(value, schema, 0)),
            schema.get("$defs"),
            schema.get("definitions"),
        );
        let value = serde_json::to_string(&value).unwrap_or_else(|_| "{}".to_string());
        let key = lark_literal(&key);
        let _ = writeln!(g, "{rule}: {key} {space}? \":\" {space}? {rule}_value");
        let _ = writeln!(g, "{rule}_value: %json {value}");
        let rules = if is_required {
            &mut required
        } else {
            &mut optional
        };
        rules.push(rule);
    }
    let any = format!("args_{tag}_any");
    let _ = writeln!(g, "{any}: {}", optional.join(" | "));
    // An optional one has its comma behind it until a required one has come, and before it from there on.
    let inside = match required.split_first() {
        None => format!("({any} ({comma} {any})*)?"),
        Some((first, others)) => {
            let mut all = format!("({any} {comma})* {first} ({comma} {any})*");
            for rule in others {
                let _ = write!(all, " {comma} {rule} ({comma} {any})*");
            }
            all
        }
    };
    let _ = writeln!(g, "args_{tag}: \"{{\" {space}? {inside} {space}? \"}}\"");
}
