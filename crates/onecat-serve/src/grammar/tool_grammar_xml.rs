// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Shared Lark rule builder for the tag-delimited tool-call grammars (DeepSeek DSML, Qwen4 XML,
// GLM XML): one call rule per tool (and per top-level schema variant) with one rule per
// parameter. Only the tags differ between the families, and they come in as `XmlCallStyle`.

use std::collections::HashSet;
use std::fmt::Write as _;

use serde_json::{Value, json};

use super::tool_grammar::{
    ToolDefinition, escape_lark_regex_literal, lark_literal, normalize_schema_object,
};
use super::tool_grammar_dsml::{
    DsmlStrSpec, StringValContext, attach_root_defs, build_dsml_string_val_spec,
    collect_top_level_variants, resolve_local_ref, schema_is_string,
};

/// The family-specific tags and rule names of a tag-delimited tool-call grammar.
pub(super) struct XmlCallStyle<'a> {
    /// Literal that opens a call of the tool with this name.
    pub call_open: &'a dyn Fn(&str) -> String,
    /// Literal that closes a call.
    pub call_close: &'a str,
    /// Literal that opens a parameter, from its key and whether its schema is a string.
    pub param_open: &'a dyn Fn(&str, bool) -> String,
    /// Literal that closes a parameter value.
    pub param_close: &'a str,
    /// Text a free-form string value must not contain (the bare closing tag).
    pub forbidden_close: &'a str,
    /// Also keep string values from containing the tags that open or close a call frame.
    pub forbid_frame_tags: bool,
    /// Rule that reads a free-form string up to its close, shared by all parameters.
    pub str_close_rule: &'a str,
    /// Rule for parameters of tools that declare no properties.
    pub any_param_rule: &'a str,
}

/// What the emitted rules need the caller to define once for the whole grammar.
#[derive(Default)]
pub(super) struct XmlCallNeeds {
    pub str_close: bool,
    pub any_param: bool,
}

type ParamRules = (Vec<String>, String, bool, bool);

/// Writes `call_<i>` (with `call_<i>_v<v>` variants for top-level `oneOf`/`anyOf`) and all
/// parameter rules for `tools`. The caller writes the alternation of `call_<i>` itself.
pub(super) fn emit_tool_call_rules(
    g: &mut String,
    tools: &[ToolDefinition],
    style: &XmlCallStyle,
) -> Result<XmlCallNeeds, String> {
    let pclose_esc = escape_lark_regex_literal(style.forbidden_close);
    let mut needs = XmlCallNeeds::default();
    for (i, tool) in tools.iter().enumerate() {
        let variants = collect_top_level_variants(&tool.parameters, &tool.parameters, 0);
        if variants.len() <= 1 {
            let schema = variants.first().unwrap_or(&tool.parameters);
            let rules =
                build_param_rules(&i.to_string(), schema, &tool.parameters, style, &pclose_esc)?;
            emit_call_rule(
                g,
                &format!("call_{i}"),
                &tool.name,
                style,
                rules,
                &mut needs,
            );
            continue;
        }
        let names: Vec<String> = (0..variants.len())
            .map(|v| format!("call_{i}_v{v}"))
            .collect();
        let _ = writeln!(g, "call_{i}: {}", names.join(" | "));
        for (v, schema) in variants.iter().enumerate() {
            let rules = build_param_rules(
                &format!("{i}_v{v}"),
                schema,
                &tool.parameters,
                style,
                &pclose_esc,
            )?;
            emit_call_rule(
                g,
                &format!("call_{i}_v{v}"),
                &tool.name,
                style,
                rules,
                &mut needs,
            );
        }
    }
    Ok(needs)
}

fn emit_call_rule(
    g: &mut String,
    rule_name: &str,
    tool_name: &str,
    style: &XmlCallStyle,
    (param_refs, param_rules, used_str, used_any): ParamRules,
    needs: &mut XmlCallNeeds,
) {
    needs.str_close |= used_str;
    needs.any_param |= used_any;
    let open = lark_literal(&(style.call_open)(tool_name));
    let close = lark_literal(style.call_close);
    if param_refs.is_empty() {
        let _ = writeln!(g, "{rule_name}: {open} {close}");
    } else {
        let _ = writeln!(g, "{rule_name}: {open} {} {close}", param_refs.join(" "));
    }
    g.push_str(&param_rules);
}

fn build_param_rules(
    rule_tag: &str,
    schema: &Value,
    root_schema: &Value,
    style: &XmlCallStyle,
    pclose_esc: &str,
) -> Result<ParamRules, String> {
    let props = schema.get("properties").and_then(Value::as_object);
    let required: HashSet<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let Some(prop_map) = props.filter(|props| !props.is_empty()) else {
        return Ok(empty_props_fallback(schema, style));
    };

    let mut keys: Vec<&String> = prop_map.keys().collect();
    keys.sort_by(|a, b| {
        let ar = required.contains(a.as_str());
        let br = required.contains(b.as_str());
        br.cmp(&ar).then_with(|| a.cmp(b))
    });

    let defs_val = root_schema
        .get("$defs")
        .or_else(|| schema.get("$defs"))
        .cloned();
    let legacy_defs_val = root_schema
        .get("definitions")
        .or_else(|| schema.get("definitions"))
        .cloned();

    let mut refs = Vec::with_capacity(keys.len());
    let mut rules = String::new();
    let mut used_str_close = false;
    let close_lit = lark_literal(style.param_close);

    for (j, key) in keys.iter().enumerate() {
        let raw_prop = prop_map.get(*key).cloned().unwrap_or_else(|| json!({}));
        let prop_schema = resolve_local_ref(&raw_prop, root_schema, 0);
        let is_req = required.contains(key.as_str());
        let is_str = schema_is_string(&prop_schema);

        let p_rule = format!("p_{rule_tag}_{j}");
        let open_lit = lark_literal(&(style.param_open)(key, is_str));
        let v_rule = format!("pv_{rule_tag}_{j}");

        if is_str {
            let str_ctx = StringValContext {
                rule_tag,
                param_idx: j,
                root_schema,
                pclose_esc,
                forbidden_close: style.forbidden_close,
                close_literal: style.param_close,
                forbid_qwen4_frame_tags: style.forbid_frame_tags,
            };
            match build_dsml_string_val_spec(&str_ctx, &prop_schema)? {
                DsmlStrSpec::GenericClose => {
                    used_str_close = true;
                    let _ = writeln!(rules, "{p_rule}: {open_lit} {}", style.str_close_rule);
                }
                DsmlStrSpec::EmptyOnly => {
                    let _ = writeln!(rules, "{p_rule}: {open_lit} {close_lit}");
                }
                DsmlStrSpec::RuleRhs { rhs, extra_term } => {
                    let _ = writeln!(
                        rules,
                        "{p_rule}: {open_lit} {v_rule} {close_lit}\n{v_rule}: {rhs}"
                    );
                    if let Some(term_line) = extra_term {
                        rules.push_str(&term_line);
                    }
                }
                DsmlStrSpec::ClosedRule { rhs, extra_term } => {
                    let _ = writeln!(rules, "{p_rule}: {open_lit} {v_rule}\n{v_rule}: {rhs}");
                    rules.push_str(&extra_term);
                }
            }
        } else {
            let eff = attach_root_defs(
                normalize_schema_object(prop_schema),
                defs_val.as_ref(),
                legacy_defs_val.as_ref(),
            );
            let eff_str = serde_json::to_string(&eff).unwrap_or_else(|_| "{}".to_string());
            let _ = writeln!(
                rules,
                "{p_rule}: {open_lit} {v_rule} {close_lit}\n{v_rule}: %json {eff_str}"
            );
        }

        refs.push(if is_req { p_rule } else { format!("{p_rule}?") });
    }

    Ok((refs, rules, used_str_close, false))
}

fn empty_props_fallback(schema: &Value, style: &XmlCallStyle) -> ParamRules {
    if schema.get("additionalProperties") == Some(&Value::Bool(false)) {
        return (Vec::new(), String::new(), false, false);
    }
    (
        vec![format!("({})*", style.any_param_rule)],
        String::new(),
        false,
        true,
    )
}
