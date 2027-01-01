// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Jinja2 chat template renderer (minijinja) with HF auto-load, tools & multimodal extraction.

#[path = "chat_template_effort.rs"]
mod effort;
#[path = "chat_template_load.rs"]
mod load;
#[path = "chat_template_tojson.rs"]
mod tojson;

#[path = "mistral_chat.rs"]
pub(crate) mod mistral_chat;
#[path = "muse_glimmer_chat.rs"]
mod muse_glimmer_chat;

use std::collections::HashSet;
use std::path::Path;

use minijinja::{Environment, Error as MiniJinjaError, ErrorKind, UndefinedBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub(crate) use self::effort::turns_thinking_off;
use self::effort::{known_off_efforts, knows_low_and_high_only};
use self::load::load_hf_template_config;
use self::mistral_chat::{is_mistral_ident, render_mistral5_chat};
use self::muse_glimmer_chat::render_muse_glimmer_chat;
use crate::control_tokens::ControlTokens;
use crate::media_order::{carries_media, tag_media_placeholders, take_media_order};
use crate::parsers::muse_glimmer::is_muse_glimmer_ident;
use crate::text_scan::find_last;

use crate::chat_template_lists::{APPEND, append, name_tool_results, with_fast_lists};
use crate::chat_template_pycompat::pycompat_unknown_method;
use crate::chat_templates_builtin::{
    GEMMA4_TEMPLATE, INKLING2_TEMPLATE, LLAMA3_TEMPLATE, PositionalToolPlan, QWEN_CHATML_TEMPLATE,
    format_utc_now, plan_positional_tool_alignment, render_qwen4_chat,
};
pub use crate::chat_templates_builtin::{
    ImagePart, MediaPart, VIDEO_PLACEHOLDER, VISION_PLACEHOLDER, VisionPixelBounds,
    extract_content_and_images, extract_content_and_media, media_to_images,
    parse_anthropic_image_source, parse_image_url, parse_video_part, try_extract_content_and_media,
    try_parse_anthropic_image_source, try_parse_image_url, try_parse_video_part,
};
pub(crate) use crate::chat_templates_builtin::{
    validate_tool_result_references, validate_tool_result_references_with_mode,
};
use crate::chat_templates_deepseek::{
    is_deepseek_v41_ident, render_deepseek_v32_chat, render_deepseek_v41_chat,
};

/// Built-in template families, used only when the checkpoint ships no chat template.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateFamily {
    QwenChatMl,
    Qwen4,
    DeepSeekV41,
    DeepSeekV32,
    Inkling2,
    Llama3,
    Gemma4,
    Mistral5,
    MuseGlimmer,
}

impl TemplateFamily {
    fn from_identifier(ident: &str) -> Option<Self> {
        let s = ident.trim().to_ascii_lowercase();
        if s.is_empty() {
            return None;
        }
        if is_deepseek_v41_ident(&s) {
            Some(Self::DeepSeekV41)
        } else if s.contains("deepseek") {
            Some(Self::DeepSeekV32)
        } else if s.contains("gemma") {
            Some(Self::Gemma4)
        } else if s.contains("inkling") {
            Some(Self::Inkling2)
        } else if is_mistral_ident(&s) {
            Some(Self::Mistral5)
        } else if is_muse_glimmer_ident(&s) {
            Some(Self::MuseGlimmer)
        } else if s.contains("llama") {
            Some(Self::Llama3)
        } else if s.contains("qwen4") {
            Some(Self::Qwen4)
        } else if s.contains("qwen") {
            Some(Self::QwenChatMl)
        } else {
            None
        }
    }

    /// Detects the fallback chat template family. Known model architecture/family strings
    /// always take strict precedence; `served_name` is only inspected when `model_family` is
    /// unknown or empty.
    pub fn detect(model_family: &str, served_name: &str) -> Self {
        Self::from_identifier(model_family)
            .or_else(|| Self::from_identifier(served_name))
            .unwrap_or(Self::QwenChatMl)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::QwenChatMl => "qwen_chatml",
            Self::Qwen4 => "qwen4",
            Self::DeepSeekV41 => "deepseek_v41",
            Self::DeepSeekV32 => "deepseek_v32",
            Self::Inkling2 => "inkling2",
            Self::Llama3 => "llama3",
            Self::Gemma4 => "gemma4",
            Self::Mistral5 => "mistral5",
            Self::MuseGlimmer => "muse_glimmer",
        }
    }

    /// Whether the built-in template is code that reads the messages themselves. The others are
    /// Jinja templates, which read them as JSON.
    fn renders_messages(self) -> bool {
        matches!(
            self,
            Self::Qwen4
                | Self::DeepSeekV41
                | Self::DeepSeekV32
                | Self::Mistral5
                | Self::MuseGlimmer
        )
    }

    fn builtin_name(self) -> &'static str {
        match self {
            Self::QwenChatMl => "builtin_qwen_chatml",
            Self::Qwen4 => "builtin_qwen4",
            Self::DeepSeekV41 => "builtin_deepseek_v41",
            Self::DeepSeekV32 => "builtin_deepseek_v32",
            Self::Inkling2 => "builtin_inkling2",
            Self::Llama3 => "builtin_llama3",
            Self::Gemma4 => "builtin_gemma4",
            Self::Mistral5 => "builtin_mistral5",
            Self::MuseGlimmer => "builtin_muse_glimmer",
        }
    }
}

/// Tool call representation passed to Jinja2 chat templates in assistant history turns.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateFunctionCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: TemplateFunctionCall,
}

/// Normalized chat message supplied to `ChatTemplateRenderer`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<TemplateToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip)]
    pub images: Vec<ImagePart>,
    #[serde(skip)]
    pub media: Vec<MediaPart>,
    #[serde(skip)]
    pub(crate) response_items: Vec<(String, Value)>,
}

impl TemplateMessage {
    pub fn simple(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            name: None,
            tool_call_id: None,
            tool_calls: None,
            reasoning_content: None,
            images: Vec::new(),
            media: Vec::new(),
            response_items: Vec::new(),
        }
    }
}

/// Rendering flags for chat template evaluation.
#[derive(Debug, Clone, Default)]
pub struct RenderOptions<'a> {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub tools: Option<&'a [Value]>,
    pub extra_kwargs: Option<&'a Map<String, Value>>,
}

/// Rendered prompt string plus metadata derived from the prompt tail.
#[derive(Debug, Clone)]
pub struct RenderedPrompt {
    pub text: String,
    pub implicit_thinking: bool,
    pub image_count: usize,
    /// Input `messages` indices in the order the prompt prints them, when that order can differ
    /// from the input (a template that reorders turns, such as tool results sorted by call id), so
    /// multimodal extraction follows the placeholders.
    pub message_order: Option<Vec<usize>>,
}

/// Production Jinja2 chat template engine backed by `minijinja::Environment<'static>`.
pub struct ChatTemplateRenderer {
    env: Environment<'static>,
    hf_template: Option<Environment<'static>>,
    hf_uses_tool_call_id: bool,
    /// The thinking-off efforts a checkpoint's template knows; `None` for the built-in ones,
    /// which take them all.
    known_off_efforts: Option<HashSet<String>>,
    /// See [`knows_low_and_high_only`].
    knows_low_and_high_only: bool,
    control_tokens: ControlTokens,
    fallback_family: TemplateFamily,
    bos_token: String,
    eos_token: String,
}

impl ChatTemplateRenderer {
    /// Loads `chat_template`, `bos_token`, and `eos_token` from `<model_path>/tokenizer_config.json`
    /// or `chat_template.jinja` (then the same files in `pack_dir`). The built-in family template
    /// serves checkpoints that ship none.
    ///
    /// Fails when a checkpoint's template is there but cannot be read or compiled.
    pub fn from_model_paths(
        model_path: &Path,
        pack_dir: &Path,
        model_family: &str,
        served_name: &str,
        added_tokens: &[(String, bool)],
    ) -> Result<Self, String> {
        let fallback_family = TemplateFamily::detect(model_family, served_name);
        let loaded = match load_hf_template_config(model_path)? {
            Some(cfg) => Some(cfg),
            None => load_hf_template_config(pack_dir)?,
        };

        let renderer = match loaded {
            Some(cfg) => Self::build(cfg.template, cfg.bos_token, cfg.eos_token, fallback_family),
            None => Self::build(None, String::new(), String::new(), fallback_family),
        }?;
        Ok(renderer.with_added_tokens(added_tokens))
    }

    /// Keeps the control tokens among a tokenizer's added tokens (`OnecatTokenizer::added_tokens`)
    /// in user and tool text ordinary text.
    pub fn with_added_tokens(mut self, added_tokens: &[(String, bool)]) -> Self {
        self.control_tokens = ControlTokens::new(added_tokens);
        self
    }

    /// Creates a renderer from an explicit Jinja2 template string (useful for tests & overrides).
    pub fn from_template_str(
        template: Option<&str>,
        bos_token: &str,
        eos_token: &str,
        fallback_family: TemplateFamily,
    ) -> Result<Self, String> {
        Self::build(
            template.map(ToOwned::to_owned),
            bos_token.to_string(),
            eos_token.to_string(),
            fallback_family,
        )
    }

    fn build(
        hf_template: Option<String>,
        bos_token: String,
        eos_token: String,
        fallback_family: TemplateFamily,
    ) -> Result<Self, String> {
        let mut env = make_env();
        let _ = env.add_template("builtin_qwen_chatml", QWEN_CHATML_TEMPLATE);
        let _ = env.add_template("builtin_inkling2", INKLING2_TEMPLATE);
        let _ = env.add_template("builtin_llama3", LLAMA3_TEMPLATE);
        let _ = env.add_template("builtin_gemma4", GEMMA4_TEMPLATE);

        let hf_uses_tool_call_id = hf_template
            .as_deref()
            .is_some_and(|t| t.contains("tool_call_id"));
        let hf_template = hf_template.filter(|s| !s.trim().is_empty());
        let known_off_efforts = hf_template.as_deref().map(known_off_efforts);
        let knows_low_and_high_only = hf_template.as_deref().is_some_and(knows_low_and_high_only);
        let hf_template = hf_template
            .map(|tpl| {
                compile_hf(with_fast_lists(&tpl))
                    .or_else(|_| compile_hf(tpl))
                    .map_err(|e| format!("the checkpoint's chat template does not compile: {e}"))
            })
            .transpose()?;

        Ok(Self {
            env,
            hf_template,
            hf_uses_tool_call_id,
            known_off_efforts,
            knows_low_and_high_only,
            control_tokens: ControlTokens::default(),
            fallback_family,
            bos_token,
            eos_token,
        })
    }

    pub fn has_hf_template(&self) -> bool {
        self.hf_template.is_some()
    }

    pub fn fallback_family(&self) -> TemplateFamily {
        self.fallback_family
    }

    /// Renders `messages` into a model-ready prompt string.
    ///
    /// Fails when the template refuses the conversation or cannot evaluate it; there is no
    /// second template to fall back to.
    pub fn render(
        &self,
        raw_messages: &[TemplateMessage],
        raw_opts: &RenderOptions<'_>,
    ) -> Result<RenderedPrompt, String> {
        let image_count: usize = raw_messages
            .iter()
            .map(|m| {
                if m.media.is_empty() {
                    m.images.len()
                } else {
                    m.media.len()
                }
            })
            .sum();
        self.render_with_image_count(raw_messages, raw_opts, image_count)
    }

    /// [`Self::render`] for messages of a prompt with `image_count` pictures, whichever of its
    /// messages hold them: their text is escaped as in that prompt.
    pub(crate) fn render_with_image_count(
        &self,
        raw_messages: &[TemplateMessage],
        raw_opts: &RenderOptions<'_>,
        image_count: usize,
    ) -> Result<RenderedPrompt, String> {
        let has_msg_ctrl = self.control_tokens.found_in(raw_messages);
        let has_opt_ctrl = crate::control_tokens::opts_contain_ctrl_esc(raw_opts);
        // With media in one message only, there is no order a template could change.
        let tag_media = self.hf_template.is_some()
            && raw_messages.iter().filter(|m| carries_media(m)).count() > 1;
        let escaped_msgs_buf;
        let escaped_tools_buf;
        let escaped_extra_buf;
        let opts_owned;
        let messages = if image_count > 0 || has_msg_ctrl {
            let mut msgs = if image_count > 0 {
                crate::vision_input::vision_expand::escape_template_messages_for_media(raw_messages)
            } else {
                raw_messages.to_vec()
            };
            if has_msg_ctrl {
                self.control_tokens.escape_in_place(&mut msgs);
            }
            if tag_media {
                tag_media_placeholders(&mut msgs);
            }
            escaped_msgs_buf = msgs;
            escaped_msgs_buf.as_slice()
        } else {
            raw_messages
        };
        let opts = if image_count > 0 || has_opt_ctrl {
            escaped_tools_buf = raw_opts.tools.map(|t| {
                let mut v = t.to_vec();
                for item in &mut v {
                    if image_count > 0 {
                        crate::vision_input::vision_expand::escape_json_strings_in_place(item);
                    }
                    if has_opt_ctrl {
                        crate::control_tokens::escape_ctrl_prefix_in_json(item);
                    }
                }
                v
            });
            escaped_extra_buf = raw_opts.extra_kwargs.map(|m| {
                let mut cloned = m.clone();
                for v in cloned.values_mut() {
                    if image_count > 0 {
                        crate::vision_input::vision_expand::escape_json_strings_in_place(v);
                    }
                    if has_opt_ctrl {
                        crate::control_tokens::escape_ctrl_prefix_in_json(v);
                    }
                }
                cloned
            });
            opts_owned = RenderOptions {
                tools: escaped_tools_buf.as_deref(),
                extra_kwargs: escaped_extra_buf.as_ref(),
                ..*raw_opts
            };
            &opts_owned
        } else {
            raw_opts
        };
        let plan = plan_positional_tool_alignment(messages);
        let is_reordered = plan.is_reordered();
        let needs_adjust = is_reordered || !plan.content_overrides.is_empty();

        let (text, message_order) = if let Some(ref hf) = self.hf_template {
            let hf_ctx = if !self.hf_uses_tool_call_id && needs_adjust {
                self.build_context_planned(messages, &plan, opts)
            } else {
                self.build_context(messages, opts)
            };
            let rendered = hf
                .get_template("hf_chat")
                .and_then(|t| t.render(&hf_ctx))
                .map_err(render_error)?;
            let mo = (!self.hf_uses_tool_call_id && is_reordered).then_some(plan.order);
            (rendered, mo)
        } else {
            let fb_ctx = if self.fallback_family.renders_messages() {
                Value::Null
            } else if needs_adjust {
                self.build_context_planned(messages, &plan, opts)
            } else {
                self.build_context(messages, opts)
            };
            self.render_builtin(&fb_ctx, messages, &plan, is_reordered, opts)?
        };

        // Muse-Glimmer's template escapes every `<|` in message text (`< |`), the media
        // placeholders included; put them back so the pictures are found and expanded.
        let text = if self.fallback_family == TemplateFamily::MuseGlimmer && image_count > 0 {
            text.replace(&VISION_PLACEHOLDER.replace("<|", "< |"), VISION_PLACEHOLDER)
                .replace(&VIDEO_PLACEHOLDER.replace("<|", "< |"), VIDEO_PLACEHOLDER)
                .replace(
                    &crate::vision_input::AUDIO_PLACEHOLDER.replace("<|", "< |"),
                    crate::vision_input::AUDIO_PLACEHOLDER,
                )
        } else {
            text
        };
        let (text, message_order) = if tag_media {
            let (text, order) = take_media_order(text, raw_messages)?;
            (text, Some(order))
        } else {
            (text, message_order)
        };
        let implicit_thinking = detect_implicit_thinking(&text);
        Ok(RenderedPrompt {
            text,
            implicit_thinking,
            image_count,
            message_order,
        })
    }

    fn build_context(&self, messages: &[TemplateMessage], opts: &RenderOptions<'_>) -> Value {
        let msgs_val = serde_json::to_value(messages).unwrap_or_else(|_| Value::Array(Vec::new()));
        self.build_context_value(msgs_val, opts)
    }

    fn build_context_planned(
        &self,
        messages: &[TemplateMessage],
        plan: &PositionalToolPlan,
        opts: &RenderOptions<'_>,
    ) -> Value {
        let ordered_msgs: Vec<TemplateMessage> = plan
            .order
            .iter()
            .map(|&idx| {
                let mut cloned = messages[idx].clone();
                if let Some(ov) = plan.content_overrides.get(&idx) {
                    cloned.content.clone_from(ov);
                }
                cloned
            })
            .collect();
        let msgs_val =
            serde_json::to_value(&ordered_msgs).unwrap_or_else(|_| Value::Array(Vec::new()));
        self.build_context_value(msgs_val, opts)
    }

    fn build_context_value(&self, mut msgs_val: Value, opts: &RenderOptions<'_>) -> Value {
        if self.fallback_family == TemplateFamily::MuseGlimmer {
            name_tool_results(&mut msgs_val);
        }
        let mut map = Map::new();
        map.insert("messages".to_string(), msgs_val);
        map.insert(
            "add_generation_prompt".to_string(),
            Value::Bool(opts.add_generation_prompt),
        );
        map.insert(
            "bos_token".to_string(),
            Value::String(self.bos_token.clone()),
        );
        map.insert(
            "eos_token".to_string(),
            Value::String(self.eos_token.clone()),
        );
        if let Some(tools) = opts.tools
            && !tools.is_empty()
        {
            map.insert("tools".to_string(), Value::Array(tools.to_vec()));
        }
        if let Some(et) = opts.enable_thinking {
            map.insert("enable_thinking".to_string(), Value::Bool(et));
        }
        if let Some(eff) = opts.reasoning_effort {
            map.insert(
                "reasoning_effort".to_string(),
                Value::String(eff.to_string()),
            );
        }
        if let Some(extra) = opts.extra_kwargs {
            for (k, v) in extra {
                map.insert(k.clone(), v.clone());
            }
        }
        self.apply_thinking_off(&mut map);
        Value::Object(map)
    }

    /// Brings "thinking off" into the words the template understands. An effort it does not
    /// know would only make it refuse the request, so it gets `enable_thinking: false` instead.
    /// A template that knows `low` and `high` only gets `low` for every request for less
    /// thinking, `medium` included, since `high` would be more than was asked for.
    fn apply_thinking_off(&self, map: &mut Map<String, Value>) {
        let off_effort = map
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .filter(|effort| turns_thinking_off(effort));
        let disabled = map.get("enable_thinking") == Some(&Value::Bool(false));
        if self.fallback_family == TemplateFamily::MuseGlimmer && (disabled || off_effort.is_some())
        {
            map.insert("reasoning_effort".to_string(), Value::String("low".into()));
            return;
        }
        if self.knows_low_and_high_only {
            let lower = map
                .get("reasoning_effort")
                .and_then(Value::as_str)
                .is_some_and(|effort| matches!(effort, "minimal" | "medium"));
            if disabled || off_effort.is_some() || lower {
                map.insert("reasoning_effort".to_string(), Value::String("low".into()));
            }
            return;
        }
        if off_effort.is_some_and(|effort| !self.knows_off_effort(effort)) {
            map.remove("reasoning_effort");
            if !map.get("enable_thinking").is_some_and(Value::is_boolean) {
                map.insert("enable_thinking".to_string(), Value::Bool(false));
            }
        }
        if matches!(
            self.fallback_family,
            TemplateFamily::Inkling2 | TemplateFamily::Mistral5
        ) && self.knows_off_effort("none")
            && map.get("enable_thinking") == Some(&Value::Bool(false))
        {
            map.insert("reasoning_effort".to_string(), Value::String("none".into()));
        }
    }

    fn knows_off_effort(&self, effort: &str) -> bool {
        self.known_off_efforts
            .as_ref()
            .is_none_or(|known| known.contains(effort))
    }

    fn render_builtin(
        &self,
        ctx: &Value,
        messages: &[TemplateMessage],
        plan: &PositionalToolPlan,
        is_reordered: bool,
        opts: &RenderOptions<'_>,
    ) -> Result<(String, Option<Vec<usize>>), String> {
        match self.fallback_family {
            TemplateFamily::Qwen4 => {
                let (text, order) = render_qwen4_chat(messages, opts);
                return Ok((text, Some(order)));
            }
            TemplateFamily::DeepSeekV41 => {
                let (text, order) = render_deepseek_v41_chat(messages, opts);
                return Ok((text, Some(order)));
            }
            TemplateFamily::DeepSeekV32 => {
                let (text, order) = render_deepseek_v32_chat(messages, opts);
                return Ok((text, Some(order)));
            }
            TemplateFamily::Mistral5 => {
                let (text, order) = render_mistral5_chat(messages, opts);
                return Ok((text, Some(order)));
            }
            TemplateFamily::MuseGlimmer => {
                return Ok((render_muse_glimmer_chat(messages, opts), None));
            }
            _ => {}
        }
        let text = self
            .env
            .get_template(self.fallback_family.builtin_name())
            .and_then(|t| t.render(ctx))
            .map_err(render_error)?;
        Ok((text, is_reordered.then(|| plan.order.clone())))
    }
}

fn render_error(error: MiniJinjaError) -> String {
    format!("chat template failed to render this conversation: {error}")
}

/// Keep the model template in its own environment. HF's generation blocks mark
/// training spans and render their body unchanged for inference. Rewrite only
/// the rejected statement token so whitespace controls and literal text survive.
fn compile_hf(mut source: String) -> Result<Environment<'static>, MiniJinjaError> {
    let mut env = make_hf_env();
    loop {
        let Err(err) = env.add_template_owned("hf_chat", source.clone()) else {
            return Ok(env);
        };
        let Some(range) = err.range() else {
            return Err(err);
        };
        let replacement = match (err.detail(), source.get(range.clone())) {
            (Some("unknown statement generation"), Some("generation")) => "if true",
            (Some("unknown statement endgeneration"), Some("endgeneration")) => "endif",
            _ => return Err(err),
        };
        source.replace_range(range, replacement);
    }
}

fn make_env<'s>() -> Environment<'s> {
    let mut env = Environment::new();
    env.set_undefined_behavior(UndefinedBehavior::Chainable);
    env.set_unknown_method_callback(pycompat_unknown_method);
    env.add_filter(APPEND, append);
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, MiniJinjaError> {
            Err(MiniJinjaError::new(ErrorKind::InvalidOperation, msg))
        },
    );
    env.add_function("strftime_now", |fmt: String| -> String {
        format_utc_now(&fmt)
    });
    env
}

/// The environment `transformers` renders checkpoint templates in: block lines vanish
/// (`trim_blocks`, `lstrip_blocks`) and `tojson` is `json.dumps`.
fn make_hf_env<'s>() -> Environment<'s> {
    let mut env = make_env();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.add_filter("tojson", tojson::tojson);
    env.set_formatter(tojson::python_formatter);
    env
}

/// Detects whether a rendered prompt leaves an unclosed `<think>` tag at the end of the
/// assistant generation prompt, putting the model into implicit thinking mode (Qwen3.5/Qwen4/DeepSeek).
pub fn detect_implicit_thinking(prompt: &str) -> bool {
    let tail = prompt.trim_end();
    if tail.ends_with("<think>")
        || tail.ends_with("[THINK]")
        || tail.ends_with("<|content_thinking|>")
        || tail.ends_with("<|channel>thought")
    {
        return true;
    }
    const GEN_ANCHORS: &[&str] = &[
        "<|im_start|>assistant",
        "<｜Assistant｜>",
        "<|message_model|>",
        "<|turn>model",
        "<|start_header_id|>assistant<|end_header_id|>",
        "[/INST]",
    ];
    let Some(gen_anchor) = find_last(prompt, GEN_ANCHORS) else {
        return false;
    };
    // Each way a family opens its thinking, and what closes it. The first one found decides.
    const THINKING: &[(&str, &[&str])] = &[
        ("<|channel>thought", &["<channel|>"]),
        (
            "<|content_thinking|>",
            &["<|end_message|>", "<|content_text|>"],
        ),
        ("[THINK]", &["[/THINK]"]),
        ("<think>", &["</think>"]),
    ];
    let after_gen = &prompt[gen_anchor..];
    THINKING
        .iter()
        .find_map(|&(open, close)| Some((find_last(after_gen, &[open])?, close)))
        .is_some_and(|(o, close)| find_last(after_gen, close).is_none_or(|c| o > c))
}

#[cfg(test)]
#[path = "chat_template_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "chat_template_fidelity_tests.rs"]
mod fidelity_tests;

#[cfg(test)]
#[path = "chat_template_effort_tests.rs"]
mod effort_tests;
