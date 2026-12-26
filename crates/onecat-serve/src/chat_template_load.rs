// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

//! Reads the chat template and special tokens of a checkpoint. A checkpoint without a template
//! yields `None`; a template that is there but cannot be read is an error.

use std::fs;
use std::path::Path;

use serde_json::Value;

pub(super) struct HfTemplateConfig {
    pub template: Option<String>,
    pub bos_token: String,
    pub eos_token: String,
}

pub(super) fn load_hf_template_config(dir: &Path) -> Result<Option<HfTemplateConfig>, String> {
    if dir.as_os_str().is_empty() {
        return Ok(None);
    }
    let cfg_path = dir.join("tokenizer_config.json");
    let jinja_path = dir.join("chat_template.jinja");
    if !cfg_path.is_file() && !jinja_path.is_file() {
        return Ok(None);
    }
    let read = |path: &Path| {
        fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))
    };

    let mut template: Option<String> = None;
    let mut bos_token = String::new();
    let mut eos_token = String::new();

    if cfg_path.is_file() {
        let root: Value = serde_json::from_str(&read(&cfg_path)?)
            .map_err(|e| format!("{} is not valid JSON: {e}", cfg_path.display()))?;
        bos_token = extract_special_token(root.get("bos_token"));
        eos_token = extract_special_token(root.get("eos_token"));
        template = extract_chat_template_value(root.get("chat_template"))
            .map_err(|e| format!("{}: {e}", cfg_path.display()))?;
    }
    if template.is_none() && jinja_path.is_file() {
        template = Some(read(&jinja_path)?).filter(|s| !s.trim().is_empty());
    }
    Ok(Some(HfTemplateConfig {
        template,
        bos_token,
        eos_token,
    }))
}

fn extract_special_token(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(map)) => map
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    }
}

/// `chat_template` is a string or a list of named templates, of which `default` wins.
fn extract_chat_template_value(val: Option<&Value>) -> Result<Option<String>, String> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone()).filter(|s| !s.trim().is_empty())),
        Some(Value::Array(arr)) => arr
            .iter()
            .find(|item| item.get("name").and_then(Value::as_str) == Some("default"))
            .or_else(|| arr.first())
            .and_then(|item| item.get("template").and_then(Value::as_str))
            .map(|t| Some(t.to_owned()))
            .ok_or_else(|| "`chat_template` list holds no template".to_string()),
        Some(_) => Err("`chat_template` is neither a string nor a list".to_string()),
    }
}
