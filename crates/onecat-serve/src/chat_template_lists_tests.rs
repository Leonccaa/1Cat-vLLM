// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use minijinja::{Environment, UndefinedBehavior, context};

use super::*;

fn render(source: &str, n: usize) -> Result<String, Error> {
    let mut env = Environment::new();
    env.set_undefined_behavior(UndefinedBehavior::Chainable);
    env.add_filter(APPEND, append);
    let messages: Vec<_> = (0..n)
        .map(|i| context! { at => n - i, role => "user" })
        .collect();
    env.template_from_str(source)?.render(context! { messages })
}

/// Templates that grow a list, take a slice, or only look as if they did.
const TEMPLATES: &[&str] = &[
    "{% set ns = namespace(x=[]) %}{% for m in messages %}{%- set ns.x = ns.x + [m.at] -%}{% endfor %}\
     {{ ns.x | join(',') }} {{ ns.x | length }} {{ ns.x | sort | first }} {{ ns.x | tojson }}",
    "{% set ns = namespace(x=[0]) %}{% for m in messages %}{% set ns.x = ns.x + [m.at, ']' ~ m.role] %}{% endfor %}\
     {% for v in ns.x %}{{ v }}{{ ',' if not loop.last }}{% endfor %}",
    "{% set ns = namespace(x=[]) %}{% for m in messages %}{% set ns.x = ns.x + [{'at': m.at, 'all': [m]}] %}{% endfor %}\
     {% for v in ns.x | sort(attribute='at') %}{{ v.at }}{{ v.all[0].role }}{% endfor %}",
    // Two lists that go on from the same one.
    "{% set a = messages | map(attribute='at') | list %}{% set b = a %}{% set a = a + ['a'] %}{% set c = a %}\
     {% set a = a + [1] %}{% set c = c + [2] %}{{ a | join(' ') }}/{{ b | join(' ') }}/{{ c | join(' ') }}",
    "{% set rest = messages[1:] %}{% for m in rest %}{{ m.at }}{{ rest[loop.index0 + 1].at }};{% endfor %}",
    "{% set loop_messages = messages %}{% for m in loop_messages[1:] %}{{ m.at }}{% endfor %}",
    "{% set x = [1] %}{% set x = x + [2] + [3] %}{% set x = x + [4] if messages else x %}{% set x = x + [] %}{{ x | join }}",
];

#[test]
fn templates_give_the_same_text() {
    let changed = |s: &&&str| with_fast_lists(s) != **s;
    assert_eq!(TEMPLATES.iter().filter(changed).count(), 5);
    for source in TEMPLATES {
        for n in [0, 1, 2, 5, 100] {
            let want = render(source, n).unwrap();
            assert_eq!(
                render(&with_fast_lists(source), n).unwrap(),
                want,
                "{source}"
            );
        }
    }
}

#[test]
fn only_whole_additions_are_rewritten() {
    for (source, want) in [
        (
            "{%- set a.b = a.b + [x[0], ']'] -%}",
            "{%- set a.b = a.b | onecat_append(x[0], ']') -%}",
        ),
        (
            "{% set a=a+[c | trim]%}",
            "{% set a = a | onecat_append(c | trim)%}",
        ),
        (
            r#"{% set a = a + ["\"]"] %}"#,
            r#"{% set a = a | onecat_append("\"]") %}"#,
        ),
        ("{% set a = b + [c] %}", "{% set a = b + [c] %}"),
        ("{% set a = ab + [c] %}", "{% set a = ab + [c] %}"),
        ("{% set a = a + [c] + d %}", "{% set a = a + [c] + d %}"),
        ("{% set a = a + [c", "{% set a = a + [c"),
        ("set a = a + [c] %}", "set a = a + [c] %}"),
        ("{% if messages[1:] %}", "{% if (messages[1:] | list) %}"),
        ("{{ ns.messages[1:] }}", "{{ ns.messages[1:] }}"),
    ] {
        assert_eq!(with_fast_lists(source), want);
    }
}

#[test]
fn a_list_that_grows_keeps_its_items_where_they_are() {
    let at = |v: &Value| v.downcast_object_ref::<GrownList>().unwrap().items.clone();
    let one = append(Value::from(vec![1]), Rest(vec![Value::from(2)])).unwrap();
    let two = append(one.clone(), Rest(vec![Value::from(3)])).unwrap();
    assert!(Arc::ptr_eq(&at(&one), &at(&two)));
    assert_eq!((one.len(), two.len()), (Some(2), Some(3)));
    // The shorter list goes on differently: the longer one must not notice.
    let other = append(one.clone(), Rest(vec![Value::from(4)])).unwrap();
    assert_eq!(two, Value::from(vec![1, 2, 3]));
    assert_eq!(other, Value::from(vec![1, 2, 4]));
    assert_eq!(one, Value::from(vec![1, 2]));
    assert!(one.get_item_by_index(2).unwrap().is_undefined());
    assert!(append(Value::UNDEFINED, Rest(vec![Value::from(1)])).is_err());
}

#[test]
fn a_tool_result_gets_the_name_of_the_last_call_with_its_id() {
    use serde_json::json;
    let call = |id: &str, name: &str| json!({"id": id, "function": {"name": name}});
    let result = |id: &str| json!({"role": "tool", "tool_call_id": id});
    let mut messages = json!([
        {"role": "assistant", "tool_calls": [call("1", "read"), call("2", "write")]},
        result("2"), result("1"), result("3"),
        {"role": "tool", "tool_call_id": "1", "name": "given"},
        {"role": "tool", "tool_call_id": "2", "name": ""},
        {"role": "tool"},
        {"role": "user", "tool_call_id": "1"},
        {"role": "assistant", "tool_calls": [call("1", "list")]},
    ]);
    name_tool_results(&mut messages);
    let names: Vec<_> = messages
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["name"].as_str())
        .collect();
    let (list, write) = (Some("list"), Some("write"));
    let want = [
        None,
        write,
        list,
        None,
        Some("given"),
        write,
        None,
        None,
        None,
    ];
    assert_eq!(names, want);
}
