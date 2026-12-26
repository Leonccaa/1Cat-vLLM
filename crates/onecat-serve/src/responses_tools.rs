// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Responses API `namespace` tools: the names the model writes and their wire form.

use std::collections::HashMap;

use serde_json::Value;

use crate::grammar::ToolChoice;
use crate::parsers::ParserFamily;
use crate::responses::{ResponseInput, normalize_responses_tools};

/// The one name the model writes for a namespace member. Muse Glimmer's template renders
/// `ns.member`; the Gemma 4 and Mistral parsers do not take `.`, so other families get `ns__member`.
fn flat_name(namespace: &str, name: &str, family: ParserFamily) -> String {
    let separator = if family == ParserFamily::MuseGlimmer {
        "."
    } else {
        "__"
    };
    format!("{namespace}{separator}{name}")
}

fn str_field<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

/// A request's tools as the chat template and the tool-call parser need them.
#[derive(Debug, Default)]
pub(crate) struct ResponsesTools {
    /// For the chat template: Muse Glimmer keeps namespace groups, other families see them flat.
    pub(crate) template: Vec<Value>,
    /// Flat function tools for the call grammar and the tool-call parser.
    pub(crate) callable: Vec<Value>,
    pub(crate) namespaces: ToolNamespaces,
}

/// Flat name to (namespace, member), to report calls the way the request declared the tools.
#[derive(Debug, Clone, Default)]
pub(crate) struct ToolNamespaces(HashMap<String, (String, String)>);

impl ResponsesTools {
    pub(crate) fn new(tools: &[Value], family: ParserFamily) -> Result<Self, String> {
        let grouped_template = family == ParserFamily::MuseGlimmer;
        let mut out = Self::default();
        let mut plain_names = Vec::new();
        for tool in tools {
            if str_field(tool, "type") != Some("namespace") {
                let plain = normalize_responses_tools(std::slice::from_ref(tool));
                let names = plain
                    .iter()
                    .filter_map(|t| str_field(&t["function"], "name"));
                plain_names.extend(names.map(str::to_string));
                out.template.extend_from_slice(&plain);
                out.callable.extend(plain);
                continue;
            }
            let Some(namespace) = str_field(tool, "name") else {
                return Err("a namespace tool requires a `name`".to_string());
            };
            let mut shown = Vec::new();
            for member in tool
                .get("tools")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let declared = member.get("function").unwrap_or(member);
                let kind = str_field(member, "type").unwrap_or("function");
                let Some(name) = str_field(declared, "name").filter(|_| kind == "function") else {
                    continue;
                };
                let flat = flat_name(namespace, name, family);
                let mut function = normalize_responses_tools(std::slice::from_ref(member));
                function[0]["function"]["name"] = flat.clone().into();
                let identity = (namespace.to_string(), name.to_string());
                if out.namespaces.0.insert(flat.clone(), identity).is_some() {
                    return Err(format!("duplicate tool name '{flat}'"));
                }
                if !grouped_template {
                    out.template.extend_from_slice(&function);
                }
                out.callable.extend(function);
                shown.push(member.clone());
            }
            if grouped_template && !shown.is_empty() {
                let mut group = tool.clone();
                group["tools"] = Value::Array(shown);
                out.template.push(group);
            }
        }
        if let Some(name) = plain_names
            .iter()
            .find(|name| out.namespaces.0.contains_key(*name))
        {
            return Err(format!("duplicate tool name '{name}'"));
        }
        Ok(out)
    }

    /// Maps a named `tool_choice` onto the flat name: a declared name, a member name that only one
    /// namespace defines, or `name` with `namespace`.
    pub(crate) fn resolve_choice(
        &self,
        choice: ToolChoice,
        raw: Option<&Value>,
    ) -> Result<ToolChoice, String> {
        let ToolChoice::Named(name) = &choice else {
            return Ok(choice);
        };
        let namespace = raw.and_then(|v| str_field(v, "namespace"));
        if namespace.is_none()
            && self
                .callable
                .iter()
                .any(|t| t["function"]["name"] == **name)
        {
            return Ok(choice);
        }
        let mut found = self.namespaces.0.iter().filter(|(_, (group, member))| {
            member == name && namespace.is_none_or(|wanted| group == wanted)
        });
        match (found.next(), found.next()) {
            (Some((flat, _)), None) => Ok(ToolChoice::Named(flat.clone())),
            (Some(_), Some(_)) => Err(format!(
                "tool_choice '{name}' is defined in more than one namespace; set `namespace`"
            )),
            (None, _) => match namespace {
                Some(group) => Err(format!(
                    "tool_choice references unknown tool '{name}' in namespace '{group}'"
                )),
                // Unknown plain names are reported when the call grammar is built.
                None => Ok(choice),
            },
        }
    }
}

impl ToolNamespaces {
    /// Reports `function_call` items (alone, in a stream event or in a response) as the member
    /// `name` plus `namespace`.
    pub(crate) fn restore(&self, value: &mut Value) {
        if self.0.is_empty() {
            return;
        }
        if let Some(item) = value.get_mut("item") {
            self.restore(item);
        }
        if let Some(items) = value
            .pointer_mut("/response/output")
            .and_then(Value::as_array_mut)
        {
            items.iter_mut().for_each(|item| self.restore(item));
        }
        if str_field(value, "type") == Some("function_call")
            && let Some((namespace, name)) =
                str_field(value, "name").and_then(|flat| self.0.get(flat))
        {
            value["name"] = name.clone().into();
            value["namespace"] = namespace.clone().into();
        }
    }
}

/// Replayed `function_call` items name the member and its `namespace`; the prompt needs the name
/// the model wrote.
pub(crate) fn flatten_call_history(input: &mut ResponseInput, family: ParserFamily) {
    let ResponseInput::Items(items) = input else {
        return;
    };
    for item in items {
        if str_field(item, "type") == Some("function_call")
            && let Some(namespace) = str_field(item, "namespace")
            && let Some(name) = str_field(item, "name")
        {
            let flat = flat_name(namespace, name, family);
            item["name"] = flat.into();
            if let Some(map) = item.as_object_mut() {
                map.remove("namespace");
            }
        }
    }
}

#[cfg(test)]
#[path = "responses_tools_tests.rs"]
mod tests;
