// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Canonical worker-aligned prompt extraction & OnecatTokenizer loading for Router.

use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use onecat_engine::{ModelConfig, ModelFamily, OnecatTokenizer};
use serde_json::{Map, Value};

use crate::anthropic::{
    AnthropicMessage, AnthropicOutputConfig, AnthropicSystem, AnthropicThinkingConfig,
    AnthropicTool, AnthropicToolChoice, resolve_anthropic_thinking,
};
use crate::anthropic_types::{anthropic_tools_to_openai, try_anthropic_to_template_messages};
use crate::chat_template::{ChatTemplateRenderer, RenderOptions};
use crate::grammar::{
    JsonSchemaCompiler, ResponseFormat, ToolChoice, parse_anthropic_tool_choice,
    parse_openai_tool_choice,
};
use crate::openai_types::{ChatMessage, inject_constraint_instruction};
use crate::parsers::ParserFamily;
use crate::responses::{ResponseInput, ResponseTextConfig, try_responses_input_to_messages};
use crate::responses_tools::{ResponsesTools, flatten_call_history};
use crate::router_hash::extract_canonical_prompt_text;
use crate::vision_input::vision_expand::encode_rendered_text_safe_with;

/// 512 KiB covers 128K+ token multi-turn Agent prompts + tool schemas for exact prefix routing.
pub(crate) const MAX_TOKEN_PREFIX_BYTES: usize = 512 * 1024;
const MAX_TOKEN_IDS: usize = 131_072;

/// Loads `OnecatTokenizer` (supporting both HF `tokenizer.json` and Mistral 5 `tekken.json`)
/// together with `ModelFamily` (from `config.json` / `params.json` when available) so the
/// router applies identical BOS / `format_prompt` normalization to workers.
pub fn load_router_onecat_tokenizer(
    path: &Path,
) -> Result<(Arc<OnecatTokenizer>, Option<ModelFamily>)> {
    let (tok, dir) = if path.is_dir() {
        (OnecatTokenizer::from_model_dirs(path, path)?, Some(path))
    } else {
        (OnecatTokenizer::from_file(path)?, path.parent())
    };
    let family = dir.and_then(|d| ModelConfig::from_model_dir(d).ok().map(|c| c.family));
    Ok((Arc::new(tok), family))
}

/// Extracts the requested `model` string (trimmed) for per-worker LoRA prefix-seed lookup.
pub(crate) fn extract_requested_model(body: &[u8]) -> Option<String> {
    let val = serde_json::from_slice::<Value>(body).ok()?;
    val.get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && s.len() <= 256)
        .map(ToOwned::to_owned)
}

/// Extracts exact worker-aligned token IDs for OpenAI Chat, Anthropic Messages, OpenAI Responses,
/// and `/v1/completions` (including raw token-ID prompt arrays).
pub(crate) fn extract_router_prompt_tokens(
    tokenizer: &OnecatTokenizer,
    renderer: Option<&ChatTemplateRenderer>,
    family: Option<ModelFamily>,
    body: &[u8],
) -> Option<Vec<i32>> {
    let parsed_json = serde_json::from_slice::<Value>(body).ok();
    if let Some(ref val) = parsed_json
        && let Some(raw_ids) = extract_completion_token_ids(val)
    {
        return Some(raw_ids);
    }
    let rendered_text = parsed_json
        .as_ref()
        .and_then(|val| renderer.and_then(|r| render_canonical_prompt(val, r, family)));
    let text = rendered_text.unwrap_or_else(|| extract_canonical_prompt_text(body));
    if text.is_empty() {
        return None;
    }
    let formatted = match family {
        Some(f) => f.format_prompt(&text),
        None => Cow::Borrowed(text.as_str()),
    };
    let bounded = truncate_utf8_bytes(formatted.as_ref(), MAX_TOKEN_PREFIX_BYTES);
    encode_rendered_text_safe_with(
        bounded,
        |s| {
            let ids = tokenizer.encode_prompt(s)?;
            Ok(ids.into_iter().map(|id| id as i32).collect())
        },
        |s| {
            let ids = tokenizer.encode_ordinary(s)?;
            Ok(ids.into_iter().map(|id| id as i32).collect())
        },
    )
    .ok()
    .filter(|t| !t.is_empty())
}

fn extract_completion_token_ids(val: &Value) -> Option<Vec<i32>> {
    let prompt = val.get("prompt")?;
    let arr = prompt.as_array()?;
    let slice = match arr.first()? {
        Value::Number(_) => arr.as_slice(),
        Value::Array(inner) => inner.as_slice(),
        _ => return None,
    };
    let mut ids = Vec::with_capacity(slice.len().min(MAX_TOKEN_IDS));
    for item in slice.iter().take(MAX_TOKEN_IDS) {
        let n = item.as_i64()?;
        let id = i32::try_from(n).ok()?;
        if id < 0 {
            return None;
        }
        ids.push(id);
    }
    (!ids.is_empty()).then_some(ids)
}

fn is_anthropic_payload(val: &Value) -> bool {
    if val.get("system").is_some()
        || val.get("thinking").is_some()
        || val.get("output_config").is_some()
    {
        return true;
    }
    if let Some(msgs) = val.get("messages").and_then(Value::as_array) {
        for m in msgs {
            if let Some(parts) = m.get("content").and_then(Value::as_array)
                && parts.iter().any(|p| {
                    matches!(
                        p.get("type").and_then(Value::as_str),
                        Some("tool_use" | "tool_result" | "thinking")
                    )
                })
            {
                return true;
            }
        }
    }
    false
}

fn render_canonical_prompt(
    val: &Value,
    renderer: &ChatTemplateRenderer,
    family: Option<ModelFamily>,
) -> Option<String> {
    if val.get("input").is_some() {
        return render_responses_canonical(val, renderer, family);
    }
    if val.get("messages").is_some() {
        if is_anthropic_payload(val)
            && let Some(s) = render_anthropic_canonical(val, renderer)
        {
            return Some(s);
        }
        return render_openai_chat_canonical(val, renderer);
    }
    None
}

fn render_openai_chat_canonical(val: &Value, renderer: &ChatTemplateRenderer) -> Option<String> {
    let raw_msgs: Vec<ChatMessage> = serde_json::from_value(val.get("messages")?.clone()).ok()?;
    if raw_msgs.is_empty() {
        return None;
    }
    let mut tmpl_msgs = ChatMessage::try_into_template_messages(raw_msgs).ok()?;
    let tools: Option<Vec<Value>> = val
        .get("tools")
        .and_then(|t| serde_json::from_value(t.clone()).ok());
    let tools_slice = tools.as_deref();
    let has_tools = tools_slice.is_some_and(|t| !t.is_empty());
    let tool_choice = parse_openai_tool_choice(val.get("tool_choice")).unwrap_or(ToolChoice::Auto);
    let parallel = val
        .get("parallel_tool_calls")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if let Some(fmt_val) = val.get("response_format")
        && let Ok(fmt) = serde_json::from_value::<ResponseFormat>(fmt_val.clone())
        && let Ok(Some(c)) = JsonSchemaCompiler::compile(&fmt)
    {
        inject_constraint_instruction(&mut tmpl_msgs, &c.system_instruction());
    }
    if tool_choice == ToolChoice::None
        && let Some(inst) = tool_choice.system_instruction(has_tools, parallel)
    {
        inject_constraint_instruction(&mut tmpl_msgs, &inst);
    }
    let extra_kwargs = val.get("chat_template_kwargs").and_then(Value::as_object);
    let reasoning_effort = val.get("reasoning_effort").and_then(Value::as_str);
    let enable_thinking = resolve_router_enable_thinking(
        val.get("enable_thinking").and_then(Value::as_bool),
        reasoning_effort,
        extra_kwargs,
    );
    let rendered = renderer
        .render(
            &tmpl_msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking,
                reasoning_effort,
                tools: tool_choice.template_tools(tools_slice),
                extra_kwargs,
            },
        )
        .ok()?;
    Some(rendered.text)
}

fn render_anthropic_canonical(val: &Value, renderer: &ChatTemplateRenderer) -> Option<String> {
    let raw_msgs: Vec<AnthropicMessage> =
        serde_json::from_value(val.get("messages")?.clone()).ok()?;
    if raw_msgs.is_empty() {
        return None;
    }
    let system: Option<AnthropicSystem> = val
        .get("system")
        .and_then(|s| serde_json::from_value(s.clone()).ok());
    let mut tmpl_msgs = try_anthropic_to_template_messages(system, raw_msgs).ok()?;
    let anth_tools: Option<Vec<AnthropicTool>> = val
        .get("tools")
        .and_then(|t| serde_json::from_value(t.clone()).ok());
    let openai_tools = anth_tools.as_deref().map(anthropic_tools_to_openai);
    let tools_slice = openai_tools.as_deref();
    let has_tools = tools_slice.is_some_and(|t| !t.is_empty());
    let raw_tc: Option<AnthropicToolChoice> = val
        .get("tool_choice")
        .and_then(|tc| serde_json::from_value(tc.clone()).ok());
    let tool_choice = raw_tc
        .as_ref()
        .and_then(|tc| parse_anthropic_tool_choice(&tc.kind, tc.name.as_deref()).ok())
        .unwrap_or(ToolChoice::Auto);
    let parallel = !raw_tc
        .as_ref()
        .and_then(|tc| tc.disable_parallel_tool_use)
        .unwrap_or(false)
        && val
            .get("parallel_tool_calls")
            .and_then(Value::as_bool)
            .unwrap_or(true);
    let output_cfg: Option<AnthropicOutputConfig> = val
        .get("output_config")
        .and_then(|c| serde_json::from_value(c.clone()).ok());
    if let Some(fmt) = output_cfg.as_ref().and_then(|c| c.format.as_ref())
        && let Ok(Some(c)) = JsonSchemaCompiler::compile(fmt)
    {
        inject_constraint_instruction(&mut tmpl_msgs, &c.system_instruction());
    }
    if tool_choice == ToolChoice::None
        && let Some(inst) = tool_choice.system_instruction(has_tools, parallel)
    {
        inject_constraint_instruction(&mut tmpl_msgs, &inst);
    }
    let thinking: Option<AnthropicThinkingConfig> = val
        .get("thinking")
        .and_then(|t| serde_json::from_value(t.clone()).ok());
    let (mut enable_thinking, reasoning_effort) = resolve_anthropic_thinking(
        thinking.as_ref(),
        output_cfg.as_ref().and_then(|c| c.effort.as_deref()),
    );
    let extra_kwargs = val.get("chat_template_kwargs").and_then(Value::as_object);
    if enable_thinking.is_none() {
        enable_thinking = extra_kwargs
            .and_then(|m| m.get("enable_thinking"))
            .and_then(Value::as_bool);
    }
    let rendered = renderer
        .render(
            &tmpl_msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking,
                reasoning_effort: reasoning_effort.as_deref(),
                tools: tool_choice.template_tools(tools_slice),
                extra_kwargs,
            },
        )
        .ok()?;
    Some(rendered.text)
}

fn render_responses_canonical(
    val: &Value,
    renderer: &ChatTemplateRenderer,
    family: Option<ModelFamily>,
) -> Option<String> {
    // Namespace tools get the same names here as on the worker.
    let parser_family = if family == Some(ModelFamily::MuseGlimmer) {
        ParserFamily::MuseGlimmer
    } else {
        ParserFamily::Generic
    };
    let mut input: ResponseInput = serde_json::from_value(val.get("input")?.clone()).ok()?;
    flatten_call_history(&mut input, parser_family);
    let instructions = val.get("instructions").and_then(Value::as_str);
    let mut tmpl_msgs = try_responses_input_to_messages(instructions, input).ok()?;
    if tmpl_msgs.is_empty() {
        return None;
    }
    let raw_tools: Option<Vec<Value>> = val
        .get("tools")
        .and_then(|t| serde_json::from_value(t.clone()).ok());
    let tools = raw_tools
        .map(|t| ResponsesTools::new(&t, parser_family))
        .transpose()
        .ok()?;
    let has_tools = tools.as_ref().is_some_and(|t| !t.callable.is_empty());
    let tools_slice = tools.as_ref().map(|t| t.template.as_slice());
    let tool_choice = parse_openai_tool_choice(val.get("tool_choice")).unwrap_or(ToolChoice::Auto);
    let parallel = val
        .get("parallel_tool_calls")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if let Some(txt) = val.get("text")
        && let Ok(cfg) = serde_json::from_value::<ResponseTextConfig>(txt.clone())
        && let Some(fmt) = cfg.format.as_ref()
        && let Ok(Some(c)) = JsonSchemaCompiler::compile(fmt)
    {
        inject_constraint_instruction(&mut tmpl_msgs, &c.system_instruction());
    }
    if tool_choice == ToolChoice::None
        && let Some(inst) = tool_choice.system_instruction(has_tools, parallel)
    {
        inject_constraint_instruction(&mut tmpl_msgs, &inst);
    }
    let reasoning_effort = val
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str);
    let enable_thinking = resolve_router_enable_thinking(None, reasoning_effort, None);
    let rendered = renderer
        .render(
            &tmpl_msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking,
                reasoning_effort,
                tools: tool_choice.template_tools(tools_slice),
                extra_kwargs: None,
            },
        )
        .ok()?;
    Some(rendered.text)
}

fn resolve_router_enable_thinking(
    explicit: Option<bool>,
    reasoning_effort: Option<&str>,
    kwargs: Option<&Map<String, Value>>,
) -> Option<bool> {
    if let Some(b) = explicit {
        return Some(b);
    }
    if let Some(eff) = reasoning_effort {
        return Some(!crate::chat_template::turns_thinking_off(eff));
    }
    kwargs
        .and_then(|m| m.get("enable_thinking"))
        .and_then(Value::as_bool)
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}
