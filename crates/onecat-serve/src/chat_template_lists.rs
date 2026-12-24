// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Chat templates on long conversations.
//!
//! Three things in the templates that come with the models took time with the square of the number
//! of messages, because of how minijinja runs them or how they are written:
//!
//! - `{% set x = x + [item] %}`, the only way a template has to add to a list. minijinja chains the
//!   two lists, 32 deep, and then copies every item through all 32 (Qwen4).
//! - `messages[1:]`, which stays an iterator: `rest[loop.index0 + 1]` walks there from the start
//!   (Muse Glimmer).
//! - For every tool result without a `name`, a loop over all messages for the call it answers
//!   (Muse Glimmer).
//!
//! The rendered text is the same.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use minijinja::value::{Enumerator, Object, ObjectRepr, Rest, Value, ValueKind};
use minijinja::{Error, ErrorKind};

/// The filter that [`with_fast_lists`] puts in for `x + [item]`.
pub(crate) const APPEND: &str = "onecat_append";

/// `source` with `{% set x = x + [a, b] %}` as `{% set x = x | onecat_append(a, b) %}` and
/// `messages[1:]` as a list.
pub(crate) fn with_fast_lists(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = rest.find("{%") {
        let (text, tag) = rest.split_at(at);
        out.push_str(text);
        let (name, items, after) = match grown_list(tag) {
            Some(found) => found,
            None => {
                out.push_str("{%");
                rest = &tag[2..];
                continue;
            }
        };
        let head = &tag[..tag.find(name).unwrap_or_default()];
        out.push_str(&format!("{head}{name} = {name} | {APPEND}({items})"));
        rest = after;
    }
    out.push_str(rest);
    slices_as_lists(&out)
}

/// Takes `{%- set x = x + [items]` apart, if the tag ends there: x, the items, and what follows.
fn grown_list(tag: &str) -> Option<(&str, &str, &str)> {
    let set = tag.strip_prefix("{%")?.trim_start_matches(['-', '+']);
    let target = set.trim_start().strip_prefix("set ")?.trim_start();
    let len = target
        .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.'))
        .filter(|&n| n > 0)?;
    let (name, value) = target.split_at(len);
    let value = value.trim_start().strip_prefix('=')?.trim_start();
    let list = value.strip_prefix(name)?.trim_start().strip_prefix('+')?;
    let list = list.trim_start().strip_prefix('[')?;
    let (items, after) = list.split_at(closing_bracket(list)?);
    let after = &after[1..];
    let ends = ["%}", "-%}", "+%}"];
    let whole = ends.iter().any(|e| after.trim_start().starts_with(e));
    (whole && !items.trim().is_empty()).then_some((name, items, after))
}

/// Where the bracket closes that is open at the start of `s`.
fn closing_bracket(s: &str) -> Option<usize> {
    let (mut depth, mut quote) = (0usize, None);
    let mut chars = s.char_indices();
    while let Some((at, c)) = chars.next() {
        match (quote, c) {
            (Some(_), '\\') => _ = chars.next(),
            (Some(q), _) if c == q => quote = None,
            (Some(_), _) => {}
            (None, '"' | '\'') => quote = Some(c),
            (None, '[' | '(' | '{') => depth += 1,
            (None, ']') if depth == 0 => return Some(at),
            (None, ']' | ')' | '}') => depth = depth.checked_sub(1)?,
            _ => {}
        }
    }
    None
}

fn slices_as_lists(source: &str) -> String {
    const SLICE: &str = "messages[1:]";
    let mut out = String::with_capacity(source.len());
    let mut end = 0;
    for (at, _) in source.match_indices(SLICE) {
        out.push_str(&source[end..at]);
        // `loop_messages` and `ns.messages` are other variables.
        let other = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
        if source[..at].ends_with(other) {
            out.push_str(SLICE);
        } else {
            out.push_str("(messages[1:] | list)");
        }
        end = at + SLICE.len();
    }
    out.push_str(&source[end..]);
    out
}

/// A list that shares its items with the shorter ones it was made from.
#[derive(Debug)]
struct GrownList {
    items: Arc<Mutex<Vec<Value>>>,
    len: usize,
}

impl Object for GrownList {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        let at = key.as_usize().filter(|&at| at < self.len)?;
        let items = self.items.lock().unwrap_or_else(PoisonError::into_inner);
        items.get(at).cloned()
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(self.len)
    }
}

/// `list + [new]`: adds to the items of `list` if nothing was added after its own, else to a copy.
pub(crate) fn append(list: Value, new: Rest<Value>) -> Result<Value, Error> {
    if !matches!(list.kind(), ValueKind::Seq | ValueKind::Iterable) {
        let what = format!("cannot add a list to a value of type {}", list.kind());
        return Err(Error::new(ErrorKind::InvalidOperation, what));
    }
    if let Some(grown) = list.downcast_object_ref::<GrownList>() {
        let mut items = grown.items.lock().unwrap_or_else(PoisonError::into_inner);
        if items.len() == grown.len {
            items.extend(new.0);
            let len = items.len();
            let items = Arc::clone(&grown.items);
            return Ok(Value::from_object(GrownList { items, len }));
        }
    }
    let mut items: Vec<Value> = list.try_iter()?.collect();
    items.extend(new.0);
    let len = items.len();
    let items = Arc::new(Mutex::new(items));
    Ok(Value::from_object(GrownList { items, len }))
}

/// Gives a tool result without a `name` the one Muse Glimmer's template looks for: the name of the
/// last call that has its id.
pub(crate) fn name_tool_results(messages: &mut serde_json::Value) {
    let Some(messages) = messages.as_array_mut() else {
        return;
    };
    let mut names = HashMap::new();
    for message in messages.iter() {
        for call in message["tool_calls"].as_array().into_iter().flatten() {
            if let Some(id) = call["id"].as_str() {
                names.insert(id.to_string(), call["function"]["name"].clone());
            }
        }
    }
    for message in messages.iter_mut().filter(|m| m["role"] == "tool") {
        if message["name"]
            .as_str()
            .is_some_and(|name| !name.is_empty())
        {
            continue;
        }
        let id = message["tool_call_id"].as_str().unwrap_or_default();
        if let Some(name) = names.get(id) {
            message["name"] = name.clone();
        }
    }
}

#[cfg(test)]
#[path = "chat_template_lists_tests.rs"]
mod tests;
