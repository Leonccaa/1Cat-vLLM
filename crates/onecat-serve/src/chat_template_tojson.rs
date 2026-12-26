// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! The `tojson` filter of HuggingFace chat templates.
//!
//! `transformers` replaces Jinja's filter with Python's `json.dumps`, and checkpoint templates are
//! written against it: `, ` and `: ` separators, no HTML escaping, keys in their own order, and the
//! keyword arguments `ensure_ascii`, `indent`, `separators` and `sort_keys`.

use std::fmt::Write as _;

use minijinja::value::{Kwargs, Rest, Value, ValueKind, from_args};
use minijinja::{Error, ErrorKind, Output, State, escape_formatter};

struct Layout {
    ensure_ascii: bool,
    sort_keys: bool,
    indent: Option<String>,
    item_separator: String,
    key_separator: String,
}

/// `tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`.
pub(crate) fn tojson(value: &Value, args: Rest<Value>) -> Result<Value, Error> {
    let (positional, kwargs): (&[Value], Kwargs) = from_args(&args)?;
    if positional.len() > 4 {
        return Err(Error::new(
            ErrorKind::TooManyArguments,
            "tojson: too many arguments",
        ));
    }
    let mut positional = positional.iter().cloned();
    let [ensure_ascii, indent, separators, sort_keys] = std::array::from_fn(|_| positional.next());
    let argument = |positional: Option<Value>, name: &str| -> Result<Option<Value>, Error> {
        let value = match positional {
            Some(value) => Some(value),
            None => kwargs.get::<Option<Value>>(name)?,
        };
        Ok(value.filter(|v| !v.is_none() && !v.is_undefined()))
    };
    let ensure_ascii = argument(ensure_ascii, "ensure_ascii")?.is_some_and(|v| v.is_true());
    let indent = argument(indent, "indent")?.map(indent_unit).transpose()?;
    let separators = argument(separators, "separators")?;
    let sort_keys = argument(sort_keys, "sort_keys")?.is_some_and(|v| v.is_true());
    kwargs.assert_all_used()?;

    let (item_separator, key_separator) = match separators {
        Some(pair) => separator_pair(&pair)?,
        None => {
            let item = if indent.is_some() { "," } else { ", " };
            (item.to_string(), ": ".to_string())
        }
    };
    let layout = Layout {
        ensure_ascii,
        sort_keys,
        indent,
        item_separator,
        key_separator,
    };
    let mut out = String::new();
    write_value(&mut out, value, &layout, 0)?;
    Ok(Value::from_safe_string(out))
}

/// `{{ value }}` of a float, boolean or none as Jinja2 prints it (Python's `str`), everything
/// else as minijinja does.
pub(crate) fn python_formatter(
    out: &mut Output<'_>,
    state: &State<'_, '_>,
    value: &Value,
) -> Result<(), Error> {
    let text = match value.kind() {
        ValueKind::None => "None".to_string(),
        ValueKind::Bool if value.is_true() => "True".to_string(),
        ValueKind::Bool => "False".to_string(),
        ValueKind::Number if !value.is_integer() => {
            let mut text = String::new();
            write_number(&mut text, value)?;
            // `str(float)` spells these unlike `json.dumps`.
            match text.as_str() {
                "NaN" => "nan".to_string(),
                "Infinity" => "inf".to_string(),
                "-Infinity" => "-inf".to_string(),
                _ => text,
            }
        }
        _ => return escape_formatter(out, state, value),
    };
    out.write_str(&text)
        .map_err(|_| invalid("cannot write the template output"))
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidOperation, message.into())
}

/// A number of spaces (negative counts as zero) or the string repeated per level.
fn indent_unit(indent: Value) -> Result<String, Error> {
    if let Some(text) = indent.as_str() {
        return Ok(text.to_string());
    }
    let width = i64::try_from(indent).map_err(|_| invalid("tojson: indent must be an integer"))?;
    let width = usize::try_from(width.max(0)).map_err(|_| invalid("tojson: indent too large"))?;
    Ok(" ".repeat(width))
}

fn separator_pair(pair: &Value) -> Result<(String, String), Error> {
    let parts: Vec<Value> = pair.try_iter()?.collect();
    match parts.as_slice() {
        [item, key] => match (item.as_str(), key.as_str()) {
            (Some(item), Some(key)) => Ok((item.to_string(), key.to_string())),
            _ => Err(invalid("tojson: separators must be two strings")),
        },
        _ => Err(invalid("tojson: separators must be two strings")),
    }
}

fn write_value(
    out: &mut String,
    value: &Value,
    layout: &Layout,
    depth: usize,
) -> Result<(), Error> {
    match value.kind() {
        ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if value.is_true() { "true" } else { "false" }),
        ValueKind::Number => write_number(out, value)?,
        ValueKind::String => write_string(out, &value.to_string(), layout.ensure_ascii),
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Value> = value.try_iter()?.collect();
            write_container(out, ('[', ']'), items.len(), layout, depth, |out, idx| {
                write_value(out, &items[idx], layout, depth + 1)
            })?;
        }
        ValueKind::Map => {
            let mut entries = Vec::new();
            for key in value.try_iter()? {
                let item = value.get_item(&key)?;
                entries.push((key_text(&key)?, item));
            }
            if layout.sort_keys {
                entries.sort_by(|a, b| a.0.cmp(&b.0));
            }
            write_container(out, ('{', '}'), entries.len(), layout, depth, |out, idx| {
                let (key, item) = &entries[idx];
                write_string(out, key, layout.ensure_ascii);
                out.push_str(&layout.key_separator);
                write_value(out, item, layout, depth + 1)
            })?;
        }
        kind => {
            return Err(invalid(format!(
                "tojson: a value of kind {kind} is not JSON serializable"
            )));
        }
    }
    Ok(())
}

fn write_container(
    out: &mut String,
    (open, close): (char, char),
    len: usize,
    layout: &Layout,
    depth: usize,
    mut write_entry: impl FnMut(&mut String, usize) -> Result<(), Error>,
) -> Result<(), Error> {
    let line_break = |out: &mut String, level: usize| {
        if let Some(unit) = &layout.indent {
            out.push('\n');
            out.push_str(&unit.repeat(level));
        }
    };
    out.push(open);
    for idx in 0..len {
        if idx > 0 {
            out.push_str(&layout.item_separator);
        }
        line_break(out, depth + 1);
        write_entry(out, idx)?;
    }
    if len > 0 {
        line_break(out, depth);
    }
    out.push(close);
    Ok(())
}

/// Object keys as `json.dumps` writes them: scalars become their JSON spelling.
fn key_text(key: &Value) -> Result<String, Error> {
    let mut text = String::new();
    match key.kind() {
        ValueKind::String => text = key.to_string(),
        ValueKind::None => text.push_str("null"),
        ValueKind::Bool => text.push_str(if key.is_true() { "true" } else { "false" }),
        ValueKind::Number => write_number(&mut text, key)?,
        kind => return Err(invalid(format!("tojson: {kind} is not a valid object key"))),
    }
    Ok(text)
}

fn write_number(out: &mut String, value: &Value) -> Result<(), Error> {
    if value.is_integer() {
        out.push_str(&value.to_string());
    } else {
        let number =
            f64::try_from(value.clone()).map_err(|_| invalid("tojson: unsupported number"))?;
        write_float(out, number);
    }
    Ok(())
}

/// Python's `repr(float)`: shortest round-trip digits, exponent form below 1e-4 and from 1e16.
fn write_float(out: &mut String, number: f64) {
    if number.is_nan() {
        out.push_str("NaN");
        return;
    }
    if number.is_infinite() {
        out.push_str(if number > 0.0 {
            "Infinity"
        } else {
            "-Infinity"
        });
        return;
    }
    // Rust's shortest form rounds a tie between two such digit strings up, Python to even. Rounding
    // to the same number of digits does the latter; it is taken where it reads back as `number`.
    let shortest = format!("{number:e}");
    let digits = shortest
        .bytes()
        .take_while(|&byte| byte != b'e')
        .filter(u8::is_ascii_digit)
        .count();
    let rounded = format!("{number:.*e}", digits.saturating_sub(1));
    let ties_to_even = rounded.parse() == Ok(number);
    let scientific = if ties_to_even { rounded } else { shortest };
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if number != 0.0 && !(-4..16).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        let _ = write!(out, "{mantissa}e{sign}{:02}", exponent.abs());
    } else {
        let decimals = usize::try_from(digits as i32 - 1 - exponent).unwrap_or(0);
        let fixed = if ties_to_even {
            format!("{number:.decimals$}")
        } else {
            number.to_string()
        };
        out.push_str(&fixed);
        if !fixed.contains('.') {
            out.push_str(".0");
        }
    }
}

fn write_string(out: &mut String, text: &str, ensure_ascii: bool) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if c < ' ' || (ensure_ascii && c > '\u{7e}') => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
#[path = "chat_template_tojson_tests.rs"]
mod tests;
