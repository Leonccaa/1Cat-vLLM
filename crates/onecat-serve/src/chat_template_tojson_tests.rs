// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! The expected strings are what Python's `json.dumps` returns for the same input.

use minijinja::Environment;
use serde_json::json;

use super::{python_formatter, tojson};

fn render(expression: &str) -> Result<String, minijinja::Error> {
    let mut env = Environment::new();
    env.add_filter("tojson", tojson);
    let value = json!({
        "z": "Köln <a href='x'>&</a> 😀\u{2028}\u{7f}",
        "a": [1, -2.5, 1e-7, 1e22, 0.0001, -0.0, 3.0, 1e16, true, null],
        "m": {"c": "q\"\\\n\t\u{1}", "b": {}, "e": []},
    });
    env.render_str(
        &format!("{{{{ {expression} }}}}"),
        minijinja::context! { v => value },
    )
}

#[test]
fn default_form_matches_json_dumps() {
    assert_eq!(
        render("v | tojson").unwrap(),
        "{\"z\": \"Köln <a href='x'>&</a> 😀\u{2028}\u{7f}\", \"a\": [1, -2.5, 1e-07, 1e+22, 0.0001, -0.0, 3.0, 1e+16, true, null], \"m\": {\"c\": \"q\\\"\\\\\\n\\t\\u0001\", \"b\": {}, \"e\": []}}"
    );
}

#[test]
fn keyword_arguments_of_transformers_are_accepted() {
    assert_eq!(
        render("v.z | tojson(ensure_ascii=true)").unwrap(),
        "\"K\\u00f6ln <a href='x'>&</a> \\ud83d\\ude00\\u2028\\u007f\""
    );
    assert_eq!(
        render("v.m | tojson(sort_keys=true, separators=(',', ':'))").unwrap(),
        "{\"b\":{},\"c\":\"q\\\"\\\\\\n\\t\\u0001\",\"e\":[]}"
    );
    assert_eq!(
        render("v.a[:2] | tojson(indent=2)").unwrap(),
        "[\n  1,\n  -2.5\n]"
    );
    assert_eq!(
        render("v.m.b | tojson(indent=4, ensure_ascii=false)").unwrap(),
        "{}"
    );
}

#[test]
fn unknown_arguments_and_undefined_values_are_errors() {
    assert!(render("v | tojson(allow_nan=false)").is_err());
    assert!(render("missing | tojson").is_err());
}

#[test]
fn printed_scalars_read_as_jinja2_prints_them() {
    let mut env = Environment::new();
    env.set_formatter(python_formatter);
    assert_eq!(
        env.render_str(
            "{{ 1e-7 }} {{ 2.5 }} {{ true }} {{ false }} {{ none }} {{ 3 }} {{ 'x' }}",
            ()
        )
        .unwrap(),
        "1e-07 2.5 True False None 3 x"
    );
}

#[test]
fn floats_read_from_json_are_written_back_unchanged() {
    // Without serde_json's `float_roundtrip` the last digit of these changes on reading.
    let text = "[31.245270191439438, -0.042212808239794564, -9.562200599412285e-11]";
    assert_written_back(text);
}

#[test]
fn a_tie_between_two_shortest_forms_is_written_as_python_writes_it() {
    // Each value lies halfway between two shortest forms; Python takes the even digit.
    assert_written_back("[-791092367662602.2, -1118194507672.6562, -13982375753669.562]");
}

fn assert_written_back(text: &str) {
    let value: serde_json::Value = serde_json::from_str(text).unwrap();
    let mut env = Environment::new();
    env.add_filter("tojson", tojson);
    let out = env
        .render_str("{{ v | tojson }}", minijinja::context! { v => value })
        .unwrap();
    assert_eq!(out, text);
}
