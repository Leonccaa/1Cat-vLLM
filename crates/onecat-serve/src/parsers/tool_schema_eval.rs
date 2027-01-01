// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Object-union branch matching and JSON Schema value validation for XML/DSML tool args.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

use super::{
    AdditionalPropsPolicy, BranchPropSchema, JSON_TYPE_ANY_NON_STR, JSON_TYPE_ARR, JSON_TYPE_BOOL,
    JSON_TYPE_INT, JSON_TYPE_NULL, JSON_TYPE_NUM, JSON_TYPE_OBJ, ObjectBranchSchema,
    ObjectUnionSpec, ParamTypeHint, UnionKind, format_xml_param_value,
};

pub(super) fn collect_named_tools<'a>(tools: &'a [Value]) -> Vec<(String, &'a Value, &'a Value)> {
    let mut out = Vec::new();
    let trimmed = |v: &'a Value| {
        v.get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    };
    for tool in tools {
        if tool.get("type").and_then(Value::as_str) == Some("namespace")
            && let Some(ns) = trimmed(tool)
            && let Some(sub_tools) = tool.get("tools").and_then(Value::as_array)
        {
            for sub in sub_tools {
                let sub_fn = sub.get("function").unwrap_or(sub);
                if let Some(sub_name) = trimmed(sub_fn) {
                    out.push((format!("{ns}.{sub_name}"), sub, sub_fn));
                }
            }
            continue;
        }
        let fn_obj = tool.get("function").unwrap_or(tool);
        if let Some(name) = trimmed(fn_obj) {
            out.push((name.to_string(), tool, fn_obj));
        }
    }
    out
}

fn value_matches_json_mask(val: &Value, mask: u8) -> bool {
    match val {
        Value::Bool(_) => (mask & JSON_TYPE_BOOL) != 0,
        Value::Null => (mask & JSON_TYPE_NULL) != 0,
        Value::Array(_) => (mask & JSON_TYPE_ARR) != 0,
        Value::Object(_) => (mask & JSON_TYPE_OBJ) != 0,
        Value::Number(n) => {
            if (mask & JSON_TYPE_NUM) != 0 {
                true
            } else if (mask & JSON_TYPE_INT) != 0 {
                n.is_i64()
                    || n.is_u64()
                    || n.as_f64()
                        .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
            } else {
                false
            }
        }
        Value::String(_) => false,
    }
}

fn normalize_python_or_scalar_for_mask(candidate: &str, mask: u8) -> Option<String> {
    if (mask & JSON_TYPE_BOOL) != 0 {
        if candidate.eq_ignore_ascii_case("true") {
            return Some("true".to_string());
        }
        if candidate.eq_ignore_ascii_case("false") {
            return Some("false".to_string());
        }
    }
    if (mask & JSON_TYPE_NULL) != 0
        && (candidate.eq_ignore_ascii_case("null") || candidate.eq_ignore_ascii_case("none"))
    {
        return Some("null".to_string());
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(candidate)
        && value_matches_json_mask(&parsed, mask)
    {
        return Some(whole_number(&parsed, mask).unwrap_or_else(|| candidate.to_string()));
    }
    None
}

/// `120000.0` as `120000`: clients such as Codex read `number` arguments into integers.
fn whole_number(value: &Value, mask: u8) -> Option<String> {
    // `ANY_NON_STR` stands for no declared type: keep what the model wrote.
    if mask == JSON_TYPE_ANY_NON_STR || mask & (JSON_TYPE_INT | JSON_TYPE_NUM) == 0 {
        return None;
    }
    let Value::Number(number) = value else {
        return None;
    };
    let float = number.as_f64().filter(|_| number.is_f64())?;
    // Beyond 2^53 a float no longer holds the integer that was written.
    (float.fract() == 0.0 && float.abs() < 9_007_199_254_740_992.0)
        .then(|| (float as i64).to_string())
}

fn normalize_exact_python_literal(trimmed: &str) -> Option<&'static str> {
    match trimmed {
        "True" => Some("true"),
        "False" => Some("false"),
        "None" => Some("null"),
        _ => None,
    }
}

pub(super) fn format_xml_param_value_typed(raw_val: &str, hint: ParamTypeHint) -> String {
    match hint {
        ParamTypeHint::String => {
            serde_json::to_string(raw_val).unwrap_or_else(|_| "\"\"".to_string())
        }
        ParamTypeHint::FlexibleString { allow_null } => {
            let trimmed = raw_val.trim();
            if allow_null && (trimmed == "null" || trimmed == "None") {
                return "null".to_string();
            }
            if trimmed.starts_with('"')
                && trimmed.ends_with('"')
                && matches!(serde_json::from_str::<Value>(trimmed), Ok(Value::String(_)))
            {
                return trimmed.to_string();
            }
            serde_json::to_string(raw_val).unwrap_or_else(|_| "\"\"".to_string())
        }
        ParamTypeHint::Json(mask) => {
            let trimmed = raw_val.trim();
            match serde_json::from_str::<Value>(trimmed) {
                Ok(Value::String(inner)) => {
                    if let Some(norm) = normalize_python_or_scalar_for_mask(inner.trim(), mask) {
                        norm
                    } else {
                        trimmed.to_string()
                    }
                }
                Ok(parsed) => whole_number(&parsed, mask).unwrap_or_else(|| trimmed.to_string()),
                Err(_) => normalize_python_or_scalar_for_mask(trimmed, mask).unwrap_or_else(|| {
                    serde_json::to_string(raw_val).unwrap_or_else(|_| "\"\"".to_string())
                }),
            }
        }
        ParamTypeHint::Any => {
            let trimmed = raw_val.trim();
            if serde_json::from_str::<Value>(trimmed).is_ok() {
                return trimmed.to_string();
            }
            if let Some(lit) = normalize_exact_python_literal(trimmed) {
                return lit.to_string();
            }
            serde_json::to_string(raw_val).unwrap_or_else(|_| "\"\"".to_string())
        }
    }
}

pub(super) fn normalize_and_validate_json_object(
    tool_name: &str,
    args_json: &str,
    flat_hints: &HashMap<String, ParamTypeHint>,
    root_schema: &Value,
    strict: bool,
) -> Result<String, String> {
    let mut parsed = serde_json::from_str::<Value>(args_json)
        .map_err(|e| format!("tool `{tool_name}` arguments are not valid JSON: {e}"))?;
    let mut modified = false;
    if let Value::Object(ref mut map) = parsed {
        for (k, v) in map.iter_mut() {
            if let Some(&ParamTypeHint::Json(mask)) = flat_hints.get(k)
                && let Value::String(ref inner) = *v
                && let Some(norm) = normalize_python_or_scalar_for_mask(inner.trim(), mask)
                && let Ok(nv) = serde_json::from_str::<Value>(&norm)
            {
                *v = nv;
                modified = true;
            }
        }
    }
    if strict && !validate_value_against_schema(&parsed, root_schema, root_schema, 0) {
        return Err(format!(
            "tool `{tool_name}` arguments violate declared strict JSON schema"
        ));
    }
    if modified {
        serde_json::to_string(&parsed)
            .map_err(|e| format!("failed to serialize normalized tool `{tool_name}` args: {e}"))
    } else {
        Ok(args_json.to_string())
    }
}

fn lookup_json_pointer<'a>(root: &'a Value, pointer: &str) -> Option<&'a Value> {
    let rel = pointer.strip_prefix("#/")?;
    let mut cur = root;
    for raw_seg in rel.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = cur.get(seg.as_str())?;
    }
    Some(cur)
}

pub(super) fn resolve_local_ref(schema: &Value, root: &Value, depth: usize) -> Value {
    if depth >= 8 {
        return schema.clone();
    }
    let Some(ref_str) = schema.get("$ref").and_then(Value::as_str) else {
        return schema.clone();
    };
    let Some(target) = lookup_json_pointer(root, ref_str) else {
        return schema.clone();
    };
    let resolved_target = resolve_local_ref(target, root, depth + 1);
    if let (Value::Object(orig), Value::Object(mut base)) = (schema, resolved_target.clone()) {
        for (k, v) in orig {
            if k != "$ref" && k != "$defs" && k != "definitions" {
                base.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
        return Value::Object(base);
    }
    resolved_target
}

pub(super) fn resolve_union_call_args(
    tool_name: &str,
    union: &ObjectUnionSpec,
    root_schema: &Value,
    params: &[(&str, &str, Option<bool>)],
) -> Result<String, String> {
    let mut matched: Vec<(String, Value)> = Vec::new();
    for branch in &union.branches {
        if let Some(candidate) = evaluate_object_branch(branch, root_schema, params) {
            matched.push(candidate);
        }
    }
    if matched.is_empty() {
        return Err(format!(
            "tool `{tool_name}` arguments do not satisfy any object union branch"
        ));
    }
    match union.kind {
        UnionKind::OneOf => {
            if matched.len() == 1 {
                Ok(matched.remove(0).0)
            } else {
                Err(format!(
                    "tool `{tool_name}` arguments ambiguously match {} oneOf branches",
                    matched.len()
                ))
            }
        }
        UnionKind::AnyOf => {
            let first_val = &matched[0].1;
            if matched[1..]
                .iter()
                .all(|(_, val)| json_values_equal(first_val, val))
            {
                Ok(matched.remove(0).0)
            } else {
                Err(format!(
                    "tool `{tool_name}` arguments ambiguously match conflicting anyOf branches"
                ))
            }
        }
    }
}

fn evaluate_object_branch(
    branch: &ObjectBranchSchema,
    root_schema: &Value,
    params: &[(&str, &str, Option<bool>)],
) -> Option<(String, Value)> {
    let present_keys: HashSet<&str> = params.iter().map(|(k, _, _)| *k).collect();
    if branch
        .required
        .iter()
        .any(|req| !present_keys.contains(req.as_str()))
    {
        return None;
    }
    if let Some(min_p) = branch.min_properties
        && present_keys.len() < min_p
    {
        return None;
    }
    if let Some(max_p) = branch.max_properties
        && present_keys.len() > max_p
    {
        return None;
    }

    let mut out = String::from("{");
    let mut map = Map::with_capacity(params.len());
    for (idx, &(param_name, raw_val, dsml_is_str)) in params.iter().enumerate() {
        let (val_json, parsed_val) = if let Some(prop) = branch.properties.get(param_name) {
            format_and_validate_branch_prop(raw_val, prop, root_schema, dsml_is_str)?
        } else {
            match &branch.additional_properties {
                AdditionalPropsPolicy::Disallow => return None,
                AdditionalPropsPolicy::Schema(prop) => {
                    format_and_validate_branch_prop(raw_val, prop, root_schema, dsml_is_str)?
                }
                AdditionalPropsPolicy::AllowAny => {
                    let hint = match dsml_is_str {
                        Some(true) => ParamTypeHint::String,
                        Some(false) => ParamTypeHint::Json(JSON_TYPE_ANY_NON_STR),
                        None => ParamTypeHint::Any,
                    };
                    let val_json = format_xml_param_value(raw_val, hint);
                    let parsed = serde_json::from_str::<Value>(&val_json).ok()?;
                    (val_json, parsed)
                }
            }
        };
        if idx > 0 {
            out.push(',');
        }
        let key_json = serde_json::to_string(param_name).ok()?;
        out.push_str(&key_json);
        out.push(':');
        out.push_str(&val_json);
        map.insert(param_name.to_string(), parsed_val);
    }
    out.push('}');
    Some((out, Value::Object(map)))
}

fn format_and_validate_branch_prop(
    raw_val: &str,
    prop: &BranchPropSchema,
    root_schema: &Value,
    dsml_is_str: Option<bool>,
) -> Option<(String, Value)> {
    match prop.hint {
        ParamTypeHint::String => {
            let val = Value::String(raw_val.to_string());
            if !validate_value_against_schema(&val, &prop.schema, root_schema, 0) {
                return None;
            }
            let val_json = serde_json::to_string(raw_val).ok()?;
            Some((val_json, val))
        }
        ParamTypeHint::FlexibleString { allow_null } => {
            let effective_hint = if dsml_is_str == Some(true) {
                ParamTypeHint::String
            } else {
                ParamTypeHint::FlexibleString { allow_null }
            };
            let val_json = format_xml_param_value(raw_val, effective_hint);
            let val = serde_json::from_str::<Value>(&val_json).ok()?;
            if !validate_value_against_schema(&val, &prop.schema, root_schema, 0) {
                return None;
            }
            Some((val_json, val))
        }
        ParamTypeHint::Json(mask) => {
            let val_json = format_xml_param_value(raw_val, ParamTypeHint::Json(mask));
            let val = serde_json::from_str::<Value>(&val_json).ok()?;
            if !validate_value_against_schema(&val, &prop.schema, root_schema, 0) {
                return None;
            }
            Some((val_json, val))
        }
        ParamTypeHint::Any => {
            let trimmed = raw_val.trim();
            let norm_tok = normalize_exact_python_literal(trimmed).unwrap_or(trimmed);
            let json_cand = serde_json::from_str::<Value>(norm_tok)
                .ok()
                .filter(|v| validate_value_against_schema(v, &prop.schema, root_schema, 0))
                .map(|v| (norm_tok.to_string(), v));
            let str_val = Value::String(raw_val.to_string());
            let str_cand = if validate_value_against_schema(&str_val, &prop.schema, root_schema, 0)
            {
                serde_json::to_string(raw_val).ok().map(|s| (s, str_val))
            } else {
                None
            };
            match (json_cand, str_cand) {
                (Some(j), None) => Some(j),
                (None, Some(s)) => Some(s),
                (None, None) => None,
                (Some(j), Some(s)) => {
                    if dsml_is_str == Some(true) {
                        Some(s)
                    } else {
                        Some(j)
                    }
                }
            }
        }
    }
}

fn json_values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => {
            if x == y {
                return true;
            }
            if let (Some(xi), Some(yi)) = (x.as_i64(), y.as_i64()) {
                return xi == yi;
            }
            if let (Some(xu), Some(yu)) = (x.as_u64(), y.as_u64()) {
                return xu == yu;
            }
            match (x.as_f64(), y.as_f64()) {
                (Some(xf), Some(yf)) => xf == yf,
                _ => false,
            }
        }
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys.iter())
                    .all(|(x, y)| json_values_equal(x, y))
        }
        (Value::Object(xm), Value::Object(ym)) => {
            xm.len() == ym.len()
                && xm
                    .iter()
                    .all(|(k, xv)| ym.get(k).is_some_and(|yv| json_values_equal(xv, yv)))
        }
        _ => false,
    }
}

fn value_matches_json_type(val: &Value, ty: &str) -> bool {
    match ty {
        "null" => val.is_null(),
        "boolean" => val.is_boolean(),
        "string" => val.is_string(),
        "array" => val.is_array(),
        "object" => val.is_object(),
        "number" => val.is_number(),
        "integer" => match val {
            Value::Number(n) => {
                n.is_i64()
                    || n.is_u64()
                    || n.as_f64()
                        .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
            }
            _ => false,
        },
        _ => true,
    }
}

pub(super) fn validate_value_against_schema(
    val: &Value,
    schema: &Value,
    root: &Value,
    depth: usize,
) -> bool {
    if depth >= 8 {
        return true;
    }
    let resolved = resolve_local_ref(schema, root, 0);
    if let Value::Bool(b) = resolved {
        return b;
    }
    let Some(obj) = resolved.as_object() else {
        return true;
    };

    if let Some(c) = obj.get("const")
        && !json_values_equal(val, c)
    {
        return false;
    }
    if let Some(arr) = obj.get("enum").and_then(Value::as_array)
        && !arr.iter().any(|e| json_values_equal(val, e))
    {
        return false;
    }
    if let Some(ty) = obj.get("type") {
        let ok = match ty {
            Value::String(s) => value_matches_json_type(val, s),
            Value::Array(arr) => arr
                .iter()
                .filter_map(Value::as_str)
                .any(|s| value_matches_json_type(val, s)),
            _ => true,
        };
        if !ok {
            return false;
        }
    }

    if !validate_typed_keywords(val, obj, root, depth) {
        return false;
    }
    if let Some(items) = obj.get("allOf").and_then(Value::as_array)
        && !items
            .iter()
            .all(|sub| validate_value_against_schema(val, sub, root, depth + 1))
    {
        return false;
    }
    if let Some(items) = obj.get("anyOf").and_then(Value::as_array)
        && !items
            .iter()
            .any(|sub| validate_value_against_schema(val, sub, root, depth + 1))
    {
        return false;
    }
    if let Some(items) = obj.get("oneOf").and_then(Value::as_array) {
        let count = items
            .iter()
            .filter(|sub| validate_value_against_schema(val, sub, root, depth + 1))
            .count();
        if count != 1 {
            return false;
        }
    }
    if let Some(not_sub) = obj.get("not")
        && validate_value_against_schema(val, not_sub, root, depth + 1)
    {
        return false;
    }
    true
}

fn validate_typed_keywords(
    val: &Value,
    obj: &Map<String, Value>,
    root: &Value,
    depth: usize,
) -> bool {
    match val {
        Value::String(s) => {
            let char_len = s.chars().count() as u64;
            if let Some(min) = obj.get("minLength").and_then(Value::as_u64)
                && char_len < min
            {
                return false;
            }
            if let Some(max) = obj.get("maxLength").and_then(Value::as_u64)
                && char_len > max
            {
                return false;
            }
        }
        Value::Number(n) => {
            if let Some(x) = n.as_f64() {
                if let Some(m) = obj.get("minimum").and_then(Value::as_f64)
                    && x < m
                {
                    return false;
                }
                if let Some(m) = obj.get("maximum").and_then(Value::as_f64)
                    && x > m
                {
                    return false;
                }
                if let Some(m) = obj.get("exclusiveMinimum").and_then(Value::as_f64)
                    && x <= m
                {
                    return false;
                }
                if let Some(m) = obj.get("exclusiveMaximum").and_then(Value::as_f64)
                    && x >= m
                {
                    return false;
                }
            }
        }
        Value::Array(arr) => {
            let len = arr.len() as u64;
            if let Some(min) = obj.get("minItems").and_then(Value::as_u64)
                && len < min
            {
                return false;
            }
            if let Some(max) = obj.get("maxItems").and_then(Value::as_u64)
                && len > max
            {
                return false;
            }
            if let Some(prefix) = obj.get("prefixItems").and_then(Value::as_array) {
                for (item, sub) in arr.iter().zip(prefix.iter()) {
                    if !validate_value_against_schema(item, sub, root, depth + 1) {
                        return false;
                    }
                }
            }
            if let Some(items_schema) = obj.get("items") {
                let start = obj
                    .get("prefixItems")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                for item in arr.iter().skip(start) {
                    if !validate_value_against_schema(item, items_schema, root, depth + 1) {
                        return false;
                    }
                }
            }
        }
        Value::Object(map) => {
            let len = map.len() as u64;
            if let Some(min) = obj.get("minProperties").and_then(Value::as_u64)
                && len < min
            {
                return false;
            }
            if let Some(max) = obj.get("maxProperties").and_then(Value::as_u64)
                && len > max
            {
                return false;
            }
            if let Some(reqs) = obj.get("required").and_then(Value::as_array)
                && reqs
                    .iter()
                    .filter_map(Value::as_str)
                    .any(|r| !map.contains_key(r))
            {
                return false;
            }
            let props = obj.get("properties").and_then(Value::as_object);
            for (k, v) in map {
                if let Some(sub) = props.and_then(|p| p.get(k)) {
                    if !validate_value_against_schema(v, sub, root, depth + 1) {
                        return false;
                    }
                } else if let Some(addl) = obj.get("additionalProperties") {
                    if *addl == Value::Bool(false) {
                        return false;
                    }
                    if !addl.is_boolean()
                        && !validate_value_against_schema(v, addl, root, depth + 1)
                    {
                        return false;
                    }
                }
            }
        }
        Value::Null | Value::Bool(_) => {}
    }
    true
}
