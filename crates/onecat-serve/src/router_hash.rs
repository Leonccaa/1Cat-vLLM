// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Prefix-Aware Router canonical prompt extraction, ChatTemplate-aligned
// `token_chain_v1` hashing, and bounded sticky session affinity.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use axum::http::HeaderMap;
use onecat_kv::PrefixKey;
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::chat_template::{
    ChatTemplateRenderer, RenderOptions, TemplateFunctionCall, TemplateMessage, TemplateToolCall,
};

/// Hash domain identifier when the router hashes 16-byte canonical prompt chunks (no tokenizer).
pub const HASH_KIND_BYTE_CHUNK: &str = "byte_chunk_v1";
/// Hash domain identifier matching `onecat_kv::RadixCache` chained FNV-1a token block hashes.
pub const HASH_KIND_TOKEN_CHAIN: &str = "token_chain_v1";
/// Default KV block size (in tokens) used when tokenizing prompts before receiving worker digests.
pub const DEFAULT_TOKEN_BLOCK_SIZE: usize = 16;

const PREFIX_CHUNK_BYTES: usize = 16;
const MAX_PREFIX_CHUNKS: usize = 256;
/// 512 KiB covers 128K+ token multi-turn Agent prompts + tool schemas for exact prefix routing.
const MAX_TOKEN_PREFIX_BYTES: usize = 512 * 1024;
const MAX_TOKEN_BLOCKS: usize = 8192;
const MAX_SESSION_AFFINITY_ENTRIES: usize = 4096;

/// Bounded FIFO table mapping sticky Agent session keys (`prompt_cache_key`, `session_id`,
/// `previous_response_id`, `x-session-id`) to their last warm worker URL.
#[derive(Default)]
pub(crate) struct SessionAffinityTable {
    map: HashMap<u64, String>,
    order: VecDeque<u64>,
}

#[derive(Default)]
struct TrieNode {
    children: HashMap<u64, usize>,
}

/// Bounded per-worker chunk-hash prefix trie for O(prefix_chunks) KV affinity matching.
pub(crate) struct PrefixTrie {
    nodes: Vec<TrieNode>,
    max_nodes: usize,
}

impl PrefixTrie {
    pub(crate) fn new(max_nodes: usize) -> Self {
        Self {
            nodes: vec![TrieNode::default()],
            max_nodes: max_nodes.max(64),
        }
    }

    pub(crate) fn longest_prefix_match(&self, chunks: &[u64]) -> usize {
        let mut cur = 0usize;
        let mut matched = 0usize;
        for &fp in chunks {
            let Some(&next) = self.nodes[cur].children.get(&fp) else {
                break;
            };
            cur = next;
            matched += 1;
        }
        matched
    }

    pub(crate) fn insert(&mut self, chunks: &[u64]) {
        if chunks.is_empty() {
            return;
        }
        if self.nodes.len() + chunks.len() >= self.max_nodes {
            self.nodes.clear();
            self.nodes.push(TrieNode::default());
        }
        let mut cur = 0usize;
        for &fp in chunks {
            if let Some(&next) = self.nodes[cur].children.get(&fp) {
                cur = next;
            } else {
                let next_idx = self.nodes.len();
                self.nodes.push(TrieNode::default());
                self.nodes[cur].children.insert(fp, next_idx);
                cur = next_idx;
            }
        }
    }

    pub(crate) fn clear(&mut self) {
        self.nodes.clear();
        self.nodes.push(TrieNode::default());
    }
}

impl SessionAffinityTable {
    pub(crate) fn get(&self, key: u64) -> Option<&str> {
        self.map.get(&key).map(String::as_str)
    }

    pub(crate) fn record(&mut self, key: u64, worker_url: &str) {
        if let Some(existing) = self.map.get_mut(&key) {
            if existing != worker_url {
                existing.clear();
                existing.push_str(worker_url);
            }
            return;
        }
        while self.map.len() >= MAX_SESSION_AFFINITY_ENTRIES {
            let Some(oldest) = self.order.pop_front() else {
                self.map.clear();
                break;
            };
            self.map.remove(&oldest);
        }
        self.map.insert(key, worker_url.to_string());
        self.order.push_back(key);
    }
}

/// Loads a HuggingFace `tokenizer.json` from either a direct file path or a model directory.
pub fn load_router_tokenizer(path: &Path) -> Result<Arc<Tokenizer>> {
    let resolved = if path.is_dir() {
        path.join("tokenizer.json")
    } else {
        path.to_path_buf()
    };
    let tok = onecat_engine::OnecatTokenizer::load_hf_for_inference(&resolved)?;
    Ok(Arc::new(tok))
}

/// Loads the model's [`ChatTemplateRenderer`] when `path` is (or resides inside) a model
/// directory containing `tokenizer_config.json`, `chat_template.jinja`, or `config.json`.
/// Enables exact `token_chain_v1` hash alignment between router and workers on Chat/Anthropic/Responses.
pub fn load_router_chat_renderer(path: &Path) -> Option<Arc<ChatTemplateRenderer>> {
    let dir = if path.is_dir() { path } else { path.parent()? };
    let has_meta = dir.join("tokenizer_config.json").is_file()
        || dir.join("chat_template.jinja").is_file()
        || dir.join("config.json").is_file();
    if !has_meta {
        return None;
    }
    let arch_hint = read_model_arch_hint(dir);
    let served_hint = dir.file_name().and_then(|s| s.to_str()).unwrap_or_default();
    Some(Arc::new(ChatTemplateRenderer::from_model_paths(
        dir,
        dir,
        &arch_hint,
        served_hint,
    )))
}

fn read_model_arch_hint(dir: &Path) -> String {
    let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) else {
        return String::new();
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return String::new();
    };
    if let Some(arch) = val
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
    {
        return arch.to_string();
    }
    val.get("model_type")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// Computes chained 64-bit FNV-1a token block hashes identical to `onecat_kv::RadixCache`.
pub fn hash_token_blocks_chain(tokens: &[i32], block_size: usize) -> Vec<u64> {
    let mut hashes = PrefixKey::from_tokens(tokens, block_size).block_hashes;
    hashes.truncate(MAX_TOKEN_BLOCKS);
    hashes
}

/// Extracts canonical prompt text from OpenAI / Anthropic / Responses JSON request payloads.
pub fn extract_canonical_prompt_text(body: &[u8]) -> String {
    let bytes = extract_canonical_bytes(body, MAX_TOKEN_PREFIX_BYTES);
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Encodes canonical prompt text with `tokenizer` and hashes full `block_size`-token blocks using
/// the exact chained FNV-1a domain (`token_chain_v1`) reported by workers on `/v1/radix_digest`.
pub fn extract_token_prefix_hashes(
    tokenizer: &Tokenizer,
    body: &[u8],
    block_size: usize,
) -> Vec<u64> {
    extract_token_prefix_hashes_with_renderer(tokenizer, None, body, block_size)
}

/// Encodes prompts using `renderer` when present (so Chat/Anthropic/Responses requests including
/// `tools` and `enable_thinking` produce identical tokens and `token_chain_v1` hashes to workers),
/// falling back to canonical text extraction for raw `/v1/completions` or tokenizer-only configs.
pub fn extract_token_prefix_hashes_with_renderer(
    tokenizer: &Tokenizer,
    renderer: Option<&ChatTemplateRenderer>,
    body: &[u8],
    block_size: usize,
) -> Vec<u64> {
    if block_size == 0 {
        return Vec::new();
    }
    let rendered = renderer.and_then(|r| {
        let val = serde_json::from_slice::<Value>(body).ok()?;
        render_structured_prompt(&val, r)
    });
    let text = rendered.unwrap_or_else(|| extract_canonical_prompt_text(body));
    if text.is_empty() {
        return Vec::new();
    }
    let bounded = truncate_utf8_bytes(&text, MAX_TOKEN_PREFIX_BYTES);
    let Ok(enc) = tokenizer.encode(bounded, false) else {
        return Vec::new();
    };
    let tokens: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
    hash_token_blocks_chain(&tokens, block_size)
}

/// Extracts a sticky Agent session affinity key from HTTP headers (`x-prompt-cache-key`,
/// `x-session-id`) or JSON fields (`prompt_cache_key`, `session_id`, `conversation_id`,
/// `previous_response_id`).
pub fn extract_session_affinity_key(headers: &HeaderMap, body: &[u8]) -> Option<u64> {
    for hdr in ["x-prompt-cache-key", "x-session-id"] {
        if let Some(s) = headers
            .get(hdr)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 256)
        {
            return Some(fnv1a_64_str(s));
        }
    }
    let val = serde_json::from_slice::<Value>(body).ok()?;
    for field in [
        "prompt_cache_key",
        "session_id",
        "conversation_id",
        "previous_response_id",
    ] {
        if let Some(s) = val
            .get(field)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 256)
        {
            return Some(fnv1a_64_str(s));
        }
    }
    None
}

fn fnv1a_64_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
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

fn render_structured_prompt(val: &Value, renderer: &ChatTemplateRenderer) -> Option<String> {
    let mut msgs = Vec::new();
    if let Some(sys) = val.get("system") {
        let mut s = Vec::new();
        append_text_value(sys, &mut s, MAX_TOKEN_PREFIX_BYTES);
        if !s.is_empty() {
            msgs.push(TemplateMessage::simple(
                "system",
                String::from_utf8_lossy(&s).into_owned(),
            ));
        }
    }
    if let Some(inst) = val.get("instructions").and_then(Value::as_str)
        && !inst.is_empty()
    {
        msgs.push(TemplateMessage::simple("system", inst));
    }
    if let Some(raw_msgs) = val.get("messages").and_then(Value::as_array) {
        for m in raw_msgs {
            if let Some(tm) = parse_router_template_message(m) {
                msgs.push(tm);
            }
        }
    } else if let Some(input) = val.get("input") {
        match input {
            Value::String(s) => msgs.push(TemplateMessage::simple("user", s)),
            Value::Array(items) => {
                for item in items {
                    if let Some(tm) = parse_router_template_message(item) {
                        msgs.push(tm);
                    }
                }
            }
            _ => return None,
        }
    } else {
        return None;
    }
    if msgs.is_empty() {
        return None;
    }
    let tools = val
        .get("tools")
        .and_then(Value::as_array)
        .map(Vec::as_slice);
    let enable_thinking = val.get("enable_thinking").and_then(Value::as_bool);
    let reasoning_effort = val
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .or_else(|| {
            val.get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(Value::as_str)
        });
    let extra_kwargs = val.get("chat_template_kwargs").and_then(Value::as_object);
    let rendered = renderer.render(
        &msgs,
        &RenderOptions {
            add_generation_prompt: true,
            enable_thinking,
            reasoning_effort,
            tools,
            extra_kwargs,
        },
    );
    Some(rendered.text)
}

fn parse_router_template_message(m: &Value) -> Option<TemplateMessage> {
    if let Some(s) = m.as_str() {
        return Some(TemplateMessage::simple("user", s));
    }
    let obj = m.as_object()?;
    let role = obj.get("role").and_then(Value::as_str).unwrap_or("user");
    let mut text = Vec::new();
    if let Some(content) = obj.get("content") {
        append_text_value(content, &mut text, MAX_TOKEN_PREFIX_BYTES);
    } else if let Some(t) = obj.get("text").and_then(Value::as_str) {
        text.extend_from_slice(t.as_bytes());
    }
    let mut tm = TemplateMessage::simple(role, String::from_utf8_lossy(&text).into_owned());
    tm.name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    tm.tool_call_id = obj
        .get("tool_call_id")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    tm.reasoning_content = obj
        .get("reasoning_content")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    if let Some(tcs) = obj.get("tool_calls").and_then(Value::as_array) {
        let mut parsed = Vec::with_capacity(tcs.len());
        for tc in tcs {
            let Some(func) = tc.get("function") else {
                continue;
            };
            let Some(name) = func.get("name").and_then(Value::as_str) else {
                continue;
            };
            parsed.push(TemplateToolCall {
                id: tc
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                kind: tc
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("function")
                    .to_string(),
                function: TemplateFunctionCall {
                    name: name.to_string(),
                    arguments: func.get("arguments").cloned().unwrap_or(Value::Null),
                },
            });
        }
        if !parsed.is_empty() {
            tm.tool_calls = Some(parsed);
        }
    }
    Some(tm)
}

/// Extracts canonical 16-byte chunk hashes (`byte_chunk_v1`) from JSON inference payloads.
pub fn extract_prefix_chunks(body: &[u8]) -> Vec<u64> {
    let bytes = extract_canonical_bytes(body, PREFIX_CHUNK_BYTES * MAX_PREFIX_CHUNKS);
    chunk_hash_bytes(&bytes)
}

fn extract_canonical_bytes(body: &[u8], max_bytes: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(body.len().min(max_bytes.min(4096)));
    if let Ok(val) = serde_json::from_slice::<Value>(body) {
        if let Some(sys) = val.get("system") {
            append_text_value(sys, &mut buf, max_bytes);
            buf.push(b'\n');
        }
        if let Some(inst) = val.get("instructions").and_then(Value::as_str) {
            buf.extend_from_slice(inst.as_bytes());
            buf.push(b'\n');
        }
        if let Some(msgs) = val.get("messages").and_then(Value::as_array) {
            for m in msgs {
                if let Some(role) = m.get("role").and_then(Value::as_str) {
                    buf.extend_from_slice(role.as_bytes());
                    buf.push(b':');
                }
                if let Some(content) = m.get("content") {
                    append_text_value(content, &mut buf, max_bytes);
                }
                buf.push(b'\n');
                if buf.len() >= max_bytes {
                    break;
                }
            }
        } else if let Some(prompt) = val.get("prompt") {
            append_text_value(prompt, &mut buf, max_bytes);
        } else if let Some(input) = val.get("input") {
            append_text_value(input, &mut buf, max_bytes);
        }
    }
    if buf.is_empty() {
        let cap = body.len().min(max_bytes);
        buf.extend_from_slice(&body[..cap]);
    } else if buf.len() > max_bytes {
        buf.truncate(max_bytes);
    }
    buf
}

fn append_text_value(val: &Value, out: &mut Vec<u8>, max_bytes: usize) {
    match val {
        Value::String(s) => out.extend_from_slice(s.as_bytes()),
        Value::Array(items) => {
            for item in items {
                if out.len() >= max_bytes {
                    break;
                }
                if let Some(s) = item.as_str() {
                    out.extend_from_slice(s.as_bytes());
                } else if let Some(obj) = item.as_object() {
                    if let Some(role) = obj.get("role").and_then(Value::as_str) {
                        out.extend_from_slice(role.as_bytes());
                        out.push(b':');
                    }
                    if let Some(t) = obj.get("text").and_then(Value::as_str) {
                        out.extend_from_slice(t.as_bytes());
                    } else if let Some(c) = obj.get("content") {
                        append_text_value(c, out, max_bytes);
                    }
                }
                out.push(b'\n');
            }
        }
        _ => {}
    }
}

/// Computes deterministic 64-bit FNV-1a fingerprints for fixed-size 16-byte prefix chunks.
pub fn chunk_hash_bytes(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks(PREFIX_CHUNK_BYTES)
        .take(MAX_PREFIX_CHUNKS)
        .map(|chunk| {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in chunk {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        })
        .collect()
}
