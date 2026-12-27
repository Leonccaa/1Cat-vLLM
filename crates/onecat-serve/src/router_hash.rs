// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Prefix-Aware Router canonical hashing, shifted-MTP/LoRA alignment,
// prefix trie, and bounded LRU+TTL sticky session affinity.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use axum::http::HeaderMap;
use onecat_engine::{ModelFamily, OnecatTokenizer};
use onecat_kv::PrefixKey;
use serde_json::Value;
use tokenizers::Tokenizer;

use crate::chat_template::ChatTemplateRenderer;
use crate::router_prompt::{MAX_TOKEN_PREFIX_BYTES, extract_router_prompt_tokens};

/// Hash domain identifier when the router hashes 16-byte canonical prompt chunks (no tokenizer).
pub const HASH_KIND_BYTE_CHUNK: &str = "byte_chunk_v1";
/// Hash domain identifier matching `onecat_kv::RadixCache` chained FNV-1a token block hashes.
pub const HASH_KIND_TOKEN_CHAIN: &str = "token_chain_v1";
/// Default KV block size (in tokens) used when tokenizing prompts before receiving worker digests.
pub const DEFAULT_TOKEN_BLOCK_SIZE: usize = 16;

const PREFIX_CHUNK_BYTES: usize = 16;
const MAX_PREFIX_CHUNKS: usize = 256;
const MAX_TOKEN_BLOCKS: usize = 8192;
const MAX_SESSION_AFFINITY_ENTRIES: usize = 4096;
const DEFAULT_SESSION_AFFINITY_TTL: Duration = Duration::from_secs(1800);

/// Extracted session affinity key distinguishing stateful conversation IDs (`previous_response_id`)
/// from soft cache-warmth session keys (`prompt_cache_key`, `session_id`, `x-session-id`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SessionAffinityKey {
    pub key: u64,
    pub stateful: bool,
}

/// Precomputed per-request routing metadata shared across failover attempts.
#[derive(Debug, Clone, Default)]
pub(crate) struct RoutingRequestPlan {
    pub chunks: Vec<u64>,
    pub tokens: Option<Vec<i32>>,
    pub model: Option<String>,
    pub session: Option<SessionAffinityKey>,
}

struct AffinityEntry {
    worker_url: String,
    last_used: Instant,
    seq: u64,
}

/// Bounded LRU + TTL table mapping sticky Agent session keys and `/v1/responses` response IDs
/// to their owning warm worker URL.
pub(crate) struct SessionAffinityTable {
    map: HashMap<u64, AffinityEntry>,
    next_seq: u64,
    ttl: Duration,
    max_entries: usize,
}

impl Default for SessionAffinityTable {
    fn default() -> Self {
        Self::with_limits(MAX_SESSION_AFFINITY_ENTRIES, DEFAULT_SESSION_AFFINITY_TTL)
    }
}

impl SessionAffinityTable {
    pub(crate) fn with_limits(max_entries: usize, ttl: Duration) -> Self {
        Self {
            map: HashMap::new(),
            next_seq: 0,
            ttl,
            max_entries: max_entries.max(1),
        }
    }

    /// Looks up `key`, refreshing its LRU recency when present and unexpired.
    pub(crate) fn get(&mut self, key: u64) -> Option<String> {
        let now = Instant::now();
        let expired = self
            .map
            .get(&key)
            .is_some_and(|e| now.duration_since(e.last_used) >= self.ttl);
        if expired {
            self.map.remove(&key);
            return None;
        }
        let entry = self.map.get_mut(&key)?;
        self.next_seq = self.next_seq.wrapping_add(1);
        entry.last_used = now;
        entry.seq = self.next_seq;
        Some(entry.worker_url.clone())
    }

    pub(crate) fn record(&mut self, key: u64, worker_url: &str) {
        let now = Instant::now();
        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;
        if let Some(existing) = self.map.get_mut(&key) {
            if existing.worker_url != worker_url {
                existing.worker_url.clear();
                existing.worker_url.push_str(worker_url);
            }
            existing.last_used = now;
            existing.seq = seq;
            return;
        }
        if self.map.len() >= self.max_entries {
            self.map
                .retain(|_, v| now.duration_since(v.last_used) < self.ttl);
        }
        while self.map.len() >= self.max_entries {
            let Some((&lru_key, _)) = self.map.iter().min_by_key(|(_, v)| v.seq) else {
                break;
            };
            self.map.remove(&lru_key);
        }
        self.map.insert(
            key,
            AffinityEntry {
                worker_url: worker_url.to_string(),
                last_used: now,
                seq,
            },
        );
    }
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

/// Loads a HuggingFace `tokenizer.json` from either a direct file path or a model directory.
pub fn load_router_tokenizer(path: &Path) -> Result<Arc<Tokenizer>> {
    let resolved = if path.is_dir() {
        path.join("tokenizer.json")
    } else {
        path.to_path_buf()
    };
    let tok = OnecatTokenizer::load_hf_for_inference(&resolved)?;
    Ok(Arc::new(tok))
}

/// Loads the model's [`ChatTemplateRenderer`] when `path` is (or resides inside) a model
/// directory containing `tokenizer_config.json`, `chat_template.jinja`, or `config.json`.
pub fn load_router_chat_renderer(
    path: &Path,
    added_tokens: &[(String, bool)],
) -> Result<Option<Arc<ChatTemplateRenderer>>, String> {
    let Some(dir) = (if path.is_dir() {
        Some(path)
    } else {
        path.parent()
    }) else {
        return Ok(None);
    };
    let has_meta = dir.join("tokenizer_config.json").is_file()
        || dir.join("chat_template.jinja").is_file()
        || dir.join("config.json").is_file();
    if !has_meta {
        return Ok(None);
    }
    let arch_hint = read_model_arch_hint(dir);
    let served_hint = dir.file_name().and_then(|s| s.to_str()).unwrap_or_default();
    let renderer =
        ChatTemplateRenderer::from_model_paths(dir, dir, &arch_hint, served_hint, added_tokens)?;
    Ok(Some(Arc::new(renderer)))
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
    hash_token_blocks_aligned(tokens, block_size, false, 0)
}

/// Computes chained token block hashes supporting shifted-MTP next-token hashing and LoRA seeds.
pub fn hash_token_blocks_aligned(
    tokens: &[i32],
    block_size: usize,
    uses_shifted_mtp_prefix: bool,
    lora_adapter_hash: u64,
) -> Vec<u64> {
    let mut hashes = if uses_shifted_mtp_prefix {
        PrefixKey::from_tokens_with_next(tokens, &[], block_size, lora_adapter_hash).block_hashes
    } else {
        PrefixKey::from_tokens_for_lora(tokens, block_size, lora_adapter_hash).block_hashes
    };
    hashes.truncate(MAX_TOKEN_BLOCKS);
    hashes
}

/// Extracts canonical prompt text from OpenAI / Anthropic / Responses JSON request payloads.
pub fn extract_canonical_prompt_text(body: &[u8]) -> String {
    let bytes = extract_canonical_bytes(body, MAX_TOKEN_PREFIX_BYTES);
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Encodes canonical prompt text with `tokenizer` and hashes full `block_size`-token blocks.
pub fn extract_token_prefix_hashes(
    tokenizer: &Tokenizer,
    body: &[u8],
    block_size: usize,
) -> Vec<u64> {
    extract_token_prefix_hashes_with_renderer(tokenizer, None, body, block_size)
}

/// Encodes prompts using `renderer` when present so Chat/Anthropic/Responses requests match
/// workers bit-for-bit, falling back to canonical text extraction for raw `/v1/completions`.
pub fn extract_token_prefix_hashes_with_renderer(
    tokenizer: &Tokenizer,
    renderer: Option<&ChatTemplateRenderer>,
    body: &[u8],
    block_size: usize,
) -> Vec<u64> {
    if block_size == 0 {
        return Vec::new();
    }
    let ot = OnecatTokenizer::from_hf(tokenizer.clone());
    extract_token_prefix_hashes_aligned(&ot, renderer, None, body, block_size, false)
}

pub(crate) fn extract_token_prefix_hashes_aligned(
    tokenizer: &OnecatTokenizer,
    renderer: Option<&ChatTemplateRenderer>,
    family: Option<ModelFamily>,
    body: &[u8],
    block_size: usize,
    uses_shifted_mtp_prefix: bool,
) -> Vec<u64> {
    if block_size == 0 {
        return Vec::new();
    }
    let Some(tokens) = extract_router_prompt_tokens(tokenizer, renderer, family, body) else {
        return Vec::new();
    };
    hash_token_blocks_aligned(&tokens, block_size, uses_shifted_mtp_prefix, 0)
}

/// Extracts a sticky Agent session affinity key (marking `previous_response_id` as stateful).
pub(crate) fn extract_session_affinity(
    headers: &HeaderMap,
    body: &[u8],
) -> Option<SessionAffinityKey> {
    let val = serde_json::from_slice::<Value>(body).ok();
    if let Some(ref v) = val
        && let Some(prev_id) = v
            .get("previous_response_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 256)
    {
        return Some(SessionAffinityKey {
            key: fnv1a_64_str(prev_id),
            stateful: true,
        });
    }
    for hdr in ["x-prompt-cache-key", "x-session-id"] {
        if let Some(s) = headers
            .get(hdr)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 256)
        {
            return Some(SessionAffinityKey {
                key: fnv1a_64_str(s),
                stateful: false,
            });
        }
    }
    let v = val?;
    for field in ["prompt_cache_key", "session_id", "conversation_id"] {
        if let Some(s) = v
            .get(field)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 256)
        {
            return Some(SessionAffinityKey {
                key: fnv1a_64_str(s),
                stateful: false,
            });
        }
    }
    None
}

/// Extracts a sticky Agent session affinity key from HTTP headers or JSON fields.
pub fn extract_session_affinity_key(headers: &HeaderMap, body: &[u8]) -> Option<u64> {
    extract_session_affinity(headers, body).map(|k| k.key)
}

pub(crate) fn fnv1a_64_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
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
