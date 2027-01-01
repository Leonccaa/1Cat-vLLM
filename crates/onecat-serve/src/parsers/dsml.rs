// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Streaming DeepSeek-V4.1 / V3.2 / V4 DSML tool-call parser
// backed by the unified O(n) `StreamingKvCallEmitter`.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

use std::sync::Arc;

use super::reasoning::max_partial_tag_overlap;
use super::stream_kv::{StreamingKvCallEmitter, coalesce_tool_deltas};
use super::tool_schema::ToolParamSchemaIndex;
use super::tools::ToolDelta;

#[derive(Debug, Clone, Copy)]
struct DsmlDialect {
    block_opens: &'static [&'static str],
    block_closes: &'static [&'static str],
    invoke_open_prefix: &'static str,
    invoke_close: &'static str,
    param_open_prefix: &'static str,
    param_close: &'static str,
}

pub(crate) const DSML_V41_BLOCK_OPENS: &[&str] = &["<｜DSML｜ calls>"];
pub(crate) const DSML_V32_BLOCK_OPENS: &[&str] = &[
    "<｜DSML｜function_calls>",
    "<｜DSML｜tool_calls>",
    "<｜DSML｜toolcalls>",
    "<｜DSML｜tool>",
];
/// Protocol-unique DSML tool-call opening markers (block wrapper or bare invoke) that
/// implicitly close an active reasoning block when DeepSeek omits `</think>`.
pub(crate) const DSML_V41_IMPLICIT_TOOL_OPENS: &[&str] = &["<｜DSML｜ calls>", "<｜DSML｜ invoke "];
pub(crate) const DSML_V32_IMPLICIT_TOOL_OPENS: &[&str] = &[
    "<｜DSML｜function_calls>",
    "<｜DSML｜tool_calls>",
    "<｜DSML｜toolcalls>",
    "<｜DSML｜tool>",
    "<｜DSML｜invoke ",
];

const DSML_V41: DsmlDialect = DsmlDialect {
    block_opens: DSML_V41_BLOCK_OPENS,
    block_closes: &["</｜DSML｜ calls>"],
    invoke_open_prefix: "<｜DSML｜ invoke ",
    invoke_close: "</｜DSML｜ invoke>",
    param_open_prefix: "<｜DSML｜ parameter ",
    param_close: "</｜DSML｜ parameter>",
};

const DSML_V32_V4: DsmlDialect = DsmlDialect {
    block_opens: DSML_V32_BLOCK_OPENS,
    block_closes: &[
        "</｜DSML｜function_calls>",
        "</｜DSML｜tool_calls>",
        "</｜DSML｜toolcalls>",
        "</｜DSML｜tool>",
    ],
    invoke_open_prefix: "<｜DSML｜invoke ",
    invoke_close: "</｜DSML｜invoke>",
    param_open_prefix: "<｜DSML｜parameter ",
    param_close: "</｜DSML｜parameter>",
};

enum DsmlState {
    Outside,
    InBlock {
        opened_with_block_tag: bool,
        completed_any_invoke: bool,
    },
    InInvoke {
        emitter: StreamingKvCallEmitter,
        opened_with_block_tag: bool,
    },
    InParam {
        emitter: StreamingKvCallEmitter,
        opened_with_block_tag: bool,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DsmlParamEnd {
    Found(usize),
    NeedMore(usize),
    NotFound,
}

/// Stateful streaming parser for DeepSeek-V4.1 (`<｜DSML｜ calls>`) and
/// DeepSeek-V3.2/V4 (`<｜DSML｜function_calls>` / `<｜DSML｜tool_calls>`) tool calls.
pub(crate) struct DsmlStreamParser {
    dialect: DsmlDialect,
    state: DsmlState,
    buf: String,
    next_index: usize,
    tool_schemas: Option<Arc<ToolParamSchemaIndex>>,
}

impl DsmlStreamParser {
    pub(crate) fn new_v41(tool_schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self::with_dialect(DSML_V41, tool_schemas)
    }

    pub(crate) fn new_v32_v4(tool_schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self::with_dialect(DSML_V32_V4, tool_schemas)
    }

    fn with_dialect(dialect: DsmlDialect, tool_schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self {
            dialect,
            state: DsmlState::Outside,
            buf: String::new(),
            next_index: 0,
            tool_schemas,
        }
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        match &self.state {
            DsmlState::Outside => false,
            DsmlState::InBlock {
                completed_any_invoke,
                ..
            } => !*completed_any_invoke || self.has_started_next_invoke(),
            DsmlState::InInvoke { .. } | DsmlState::InParam { .. } => true,
        }
    }

    fn has_started_next_invoke(&self) -> bool {
        let trimmed = self.buf.trim_start();
        if trimmed.is_empty() {
            return false;
        }
        if trimmed.starts_with(self.dialect.invoke_open_prefix)
            || self.buf.contains(self.dialect.invoke_open_prefix)
        {
            return true;
        }
        self.dialect.invoke_open_prefix.starts_with(trimmed)
            && !self
                .dialect
                .block_closes
                .iter()
                .any(|close| close.starts_with(trimmed))
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();

        loop {
            let progressed = match &self.state {
                DsmlState::Outside => self.step_outside(&mut out),
                DsmlState::InBlock { .. } => self.step_in_block(&mut out),
                DsmlState::InInvoke { .. } => self.step_in_invoke(&mut out),
                DsmlState::InParam { .. } => self.step_in_param(&mut out),
            };
            if !progressed {
                break;
            }
        }
        coalesce_tool_deltas(out)
    }

    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, DsmlState::Outside);
        match prev {
            DsmlState::Outside if !rem.is_empty() => vec![ToolDelta::Text(rem)],
            // EOF-only recovery when a block closes (`</｜DSML｜ calls>`) without an explicit
            // closing `</｜DSML｜ parameter>` / `</｜DSML｜ invoke>` tag.
            DsmlState::InParam { mut emitter, .. } => {
                if let Some((bc_pos, bc_tag)) = earliest_block_close(&rem, &self.dialect) {
                    let mut out = Vec::new();
                    emitter.push_param_chunk(&rem[..bc_pos], &mut out);
                    emitter.end_param(&mut out);
                    emitter.finish_call(
                        self.tool_schemas.as_deref(),
                        &mut self.next_index,
                        &mut out,
                    );
                    let after = &rem[bc_pos + bc_tag.len()..];
                    if !after.is_empty() {
                        self.buf.push_str(after);
                        while matches!(self.state, DsmlState::Outside)
                            && self.step_outside(&mut out)
                        {}
                        let tail = std::mem::take(&mut self.buf);
                        if matches!(self.state, DsmlState::Outside) && !tail.is_empty() {
                            out.push(ToolDelta::Text(tail));
                        }
                        self.state = DsmlState::Outside;
                    }
                    coalesce_tool_deltas(out)
                } else {
                    Vec::new()
                }
            }
            // Unclosed DSML blocks/invokes/parameters are truncated: never fabricate `}` + Complete.
            _ => Vec::new(),
        }
    }

    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let rem = std::mem::take(&mut self.buf);
        let prev = std::mem::replace(&mut self.state, DsmlState::Outside);
        match prev {
            DsmlState::Outside if !rem.is_empty() => vec![ToolDelta::Text(rem)],
            _ => Vec::new(),
        }
    }

    fn step_outside(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let mut markers: Vec<&str> = Vec::with_capacity(self.dialect.block_opens.len() + 1);
        markers.extend_from_slice(self.dialect.block_opens);
        markers.push(self.dialect.invoke_open_prefix);

        let earliest = markers
            .iter()
            .filter_map(|&m| self.buf.find(m).map(|pos| (pos, m)))
            .min_by_key(|(pos, _)| *pos);

        if let Some((pos, marker)) = earliest {
            if pos > 0 {
                out.push(ToolDelta::Text(self.buf[..pos].to_string()));
            }
            let opened_with_block_tag = marker != self.dialect.invoke_open_prefix;
            if opened_with_block_tag {
                self.buf.drain(..pos + marker.len());
            } else {
                self.buf.drain(..pos);
            }
            self.state = DsmlState::InBlock {
                opened_with_block_tag,
                completed_any_invoke: false,
            };
            return !self.buf.is_empty();
        }

        let keep = max_partial_tag_overlap(&self.buf, &markers);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            out.push(ToolDelta::Text(self.buf[..emit_len].to_string()));
            self.buf.drain(..emit_len);
        }
        false
    }

    fn step_in_block(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let opened_with_block_tag = match self.state {
            DsmlState::InBlock {
                opened_with_block_tag,
                ..
            } => opened_with_block_tag,
            _ => return false,
        };
        let close_match = earliest_block_close(&self.buf, &self.dialect);
        let inv_pos = self.buf.find(self.dialect.invoke_open_prefix);

        match (close_match, inv_pos) {
            (Some((cpos, ctag)), Some(ipos)) if cpos < ipos => {
                self.buf.drain(..cpos + ctag.len());
                self.state = DsmlState::Outside;
                !self.buf.is_empty()
            }
            (Some((cpos, ctag)), None) => {
                self.buf.drain(..cpos + ctag.len());
                self.state = DsmlState::Outside;
                !self.buf.is_empty()
            }
            (_, Some(ipos)) => {
                let attr_start = ipos + self.dialect.invoke_open_prefix.len();
                let Some(rel_gt) = self.buf[attr_start..].find('>') else {
                    if ipos > 0 {
                        self.buf.drain(..ipos);
                    }
                    return false;
                };
                let gt_pos = attr_start + rel_gt;
                let attrs = &self.buf[attr_start..gt_pos];
                let name = extract_xml_attr(attrs, "name").unwrap_or_default();
                self.buf.drain(..gt_pos + 1);

                let emitter = StreamingKvCallEmitter::begin_dsml(
                    name,
                    self.tool_schemas.as_deref(),
                    &mut self.next_index,
                    out,
                );
                self.state = DsmlState::InInvoke {
                    emitter,
                    opened_with_block_tag,
                };
                !self.buf.is_empty()
            }
            (None, None) => {
                let mut markers: Vec<&str> =
                    Vec::with_capacity(self.dialect.block_closes.len() + 1);
                markers.extend_from_slice(self.dialect.block_closes);
                markers.push(self.dialect.invoke_open_prefix);
                let keep = max_partial_tag_overlap(&self.buf, &markers);
                let drop_len = self.buf.len() - keep;
                if drop_len > 0 {
                    self.buf.drain(..drop_len);
                }
                false
            }
        }
    }

    fn step_in_invoke(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        if !matches!(self.state, DsmlState::InInvoke { .. }) {
            return false;
        }

        let param_pos = self.buf.find(self.dialect.param_open_prefix);
        let inv_close_pos = self.buf.find(self.dialect.invoke_close);
        let block_close = earliest_block_close(&self.buf, &self.dialect);

        enum Hit {
            Param(usize),
            InvokeClose(usize),
            BlockClose(usize, &'static str),
        }

        let mut best: Option<(usize, Hit)> = None;
        if let Some(p) = param_pos {
            best = Some((p, Hit::Param(p)));
        }
        if let Some(p) = inv_close_pos
            && best.as_ref().is_none_or(|(bp, _)| p < *bp)
        {
            best = Some((p, Hit::InvokeClose(p)));
        }
        if let Some((p, c)) = block_close
            && best.as_ref().is_none_or(|(bp, _)| p < *bp)
        {
            best = Some((p, Hit::BlockClose(p, c)));
        }

        match best.map(|(_, h)| h) {
            Some(Hit::Param(ppos)) => {
                let attr_start = ppos + self.dialect.param_open_prefix.len();
                let Some(rel_gt) = self.buf[attr_start..].find('>') else {
                    if ppos > 0 {
                        self.buf.drain(..ppos);
                    }
                    return false;
                };
                let gt_pos = attr_start + rel_gt;
                let attrs = &self.buf[attr_start..gt_pos];
                let param_name = extract_xml_attr(attrs, "name").unwrap_or_default();
                let is_string = extract_xml_attr(attrs, "string").as_deref() == Some("true");
                self.buf.drain(..gt_pos + 1);
                if let DsmlState::InInvoke {
                    mut emitter,
                    opened_with_block_tag,
                } = std::mem::replace(&mut self.state, DsmlState::Outside)
                {
                    emitter.begin_param(
                        param_name,
                        Some(is_string),
                        self.tool_schemas.as_deref(),
                        out,
                    );
                    self.state = DsmlState::InParam {
                        emitter,
                        opened_with_block_tag,
                    };
                }
                !self.buf.is_empty()
            }
            Some(Hit::InvokeClose(pos)) => {
                self.buf.drain(..pos + self.dialect.invoke_close.len());
                if let DsmlState::InInvoke {
                    emitter,
                    opened_with_block_tag,
                } = std::mem::replace(&mut self.state, DsmlState::Outside)
                {
                    emitter.finish_call(self.tool_schemas.as_deref(), &mut self.next_index, out);
                    self.state = if opened_with_block_tag {
                        DsmlState::InBlock {
                            opened_with_block_tag: true,
                            completed_any_invoke: true,
                        }
                    } else {
                        DsmlState::Outside
                    };
                }
                !self.buf.is_empty()
            }
            Some(Hit::BlockClose(pos, ctag)) => {
                self.buf.drain(..pos + ctag.len());
                if let DsmlState::InInvoke { emitter, .. } =
                    std::mem::replace(&mut self.state, DsmlState::Outside)
                {
                    emitter.finish_call(self.tool_schemas.as_deref(), &mut self.next_index, out);
                }
                !self.buf.is_empty()
            }
            None => {
                let mut markers: Vec<&str> =
                    Vec::with_capacity(self.dialect.block_closes.len() + 2);
                markers.push(self.dialect.param_open_prefix);
                markers.push(self.dialect.invoke_close);
                markers.extend_from_slice(self.dialect.block_closes);
                let keep = max_partial_tag_overlap(&self.buf, &markers);
                let drop_len = self.buf.len() - keep;
                if drop_len > 0 {
                    self.buf.drain(..drop_len);
                }
                false
            }
        }
    }

    fn step_in_param(&mut self, out: &mut Vec<ToolDelta>) -> bool {
        let tool_name = match &self.state {
            DsmlState::InParam { emitter, .. } => Some(emitter.tool_name()),
            _ => return false,
        };
        match find_dsml_param_end(
            &self.buf,
            &self.dialect,
            tool_name,
            self.tool_schemas.as_deref(),
            false,
        ) {
            DsmlParamEnd::Found(pos) => {
                let tail_piece = self.buf[..pos].to_string();
                self.buf.drain(..pos + self.dialect.param_close.len());
                if let DsmlState::InParam {
                    mut emitter,
                    opened_with_block_tag,
                } = std::mem::replace(&mut self.state, DsmlState::Outside)
                {
                    emitter.push_param_chunk(&tail_piece, out);
                    emitter.end_param(out);
                    self.state = DsmlState::InInvoke {
                        emitter,
                        opened_with_block_tag,
                    };
                }
                return !self.buf.is_empty();
            }
            DsmlParamEnd::NeedMore(ambig_pos) => {
                let safe_emit = earliest_block_close(&self.buf, &self.dialect)
                    .map_or(ambig_pos, |(bc_pos, _)| ambig_pos.min(bc_pos));
                if safe_emit > 0 {
                    let chunk: String = self.buf.drain(..safe_emit).collect();
                    if let DsmlState::InParam { emitter, .. } = &mut self.state {
                        emitter.push_param_chunk(&chunk, out);
                    }
                }
                return false;
            }
            DsmlParamEnd::NotFound => {}
        }

        if let Some((bc_pos, _)) = earliest_block_close(&self.buf, &self.dialect) {
            if bc_pos > 0 {
                let chunk: String = self.buf.drain(..bc_pos).collect();
                if let DsmlState::InParam { emitter, .. } = &mut self.state {
                    emitter.push_param_chunk(&chunk, out);
                }
            }
            return false;
        }

        let mut markers: Vec<&str> = Vec::with_capacity(self.dialect.block_closes.len() + 1);
        markers.push(self.dialect.param_close);
        markers.extend_from_slice(self.dialect.block_closes);
        let keep = max_partial_tag_overlap(&self.buf, &markers);
        let take_len = self.buf.len() - keep;
        if take_len > 0 {
            let chunk: String = self.buf.drain(..take_len).collect();
            if let DsmlState::InParam { emitter, .. } = &mut self.state {
                emitter.push_param_chunk(&chunk, out);
            }
        }
        false
    }
}

fn is_proper_prefix(s: &str, tag: &str) -> bool {
    s.len() < tag.len() && tag.starts_with(s)
}

fn earliest_block_close(s: &str, dialect: &DsmlDialect) -> Option<(usize, &'static str)> {
    dialect
        .block_closes
        .iter()
        .filter_map(|&bc| s.find(bc).map(|pos| (pos, bc)))
        .min_by_key(|(pos, _)| *pos)
}

/// Scans `val_slice` for a structural closing `</｜DSML｜ parameter>` (or V3.2 equivalent),
/// skipping literal occurrences embedded inside parameter values unless followed (after ASCII
/// whitespace) by another `<｜DSML｜ parameter`, `</｜DSML｜ invoke>`, a DSML block close, or
/// EOF when `at_eof == true`.
fn find_dsml_param_end(
    val_slice: &str,
    dialect: &DsmlDialect,
    tool_name: Option<&str>,
    tool_schemas: Option<&ToolParamSchemaIndex>,
    at_eof: bool,
) -> DsmlParamEnd {
    let mut scan = 0usize;
    while let Some(rel) = val_slice[scan..].find(dialect.param_close) {
        let close_pos = scan + rel;
        let trimmed = val_slice[close_pos + dialect.param_close.len()..].trim_start();
        if trimmed.is_empty() {
            return if at_eof {
                DsmlParamEnd::Found(close_pos)
            } else {
                DsmlParamEnd::NeedMore(close_pos)
            };
        }
        if let Some(rest_p) = trimmed.strip_prefix(dialect.param_open_prefix) {
            if let Some(gt) = rest_p.find('>') {
                let attrs = &rest_p[..gt];
                if let Some(next_name) = extract_xml_attr(attrs, "name")
                    && !next_name.is_empty()
                    && match (tool_name, tool_schemas) {
                        (Some(tn), Some(idx)) => idx.allows_param_name(tn, &next_name),
                        _ => true,
                    }
                {
                    return DsmlParamEnd::Found(close_pos);
                }
            } else if !at_eof && !rest_p.contains('<') && !rest_p.contains('\n') {
                return DsmlParamEnd::NeedMore(close_pos);
            }
        } else if trimmed.starts_with(dialect.invoke_close)
            || dialect
                .block_closes
                .iter()
                .any(|&bc| trimmed.starts_with(bc))
        {
            return DsmlParamEnd::Found(close_pos);
        } else if !at_eof
            && (is_proper_prefix(trimmed, dialect.param_open_prefix)
                || is_proper_prefix(trimmed, dialect.invoke_close)
                || dialect
                    .block_closes
                    .iter()
                    .any(|&bc| is_proper_prefix(trimmed, bc)))
        {
            return DsmlParamEnd::NeedMore(close_pos);
        }
        scan = close_pos + dialect.param_close.len();
    }
    DsmlParamEnd::NotFound
}

/// Returns `true` once `text` contains at least one structurally closed DSML invoke frame
/// (V4.1 or V3.2/V4) whose closing tag sits outside parameter values.
pub(crate) fn has_dsml_closed_call(text: &str) -> bool {
    let mut i = 0usize;
    let mut active_dialect: Option<&DsmlDialect> = None;
    let mut in_param = false;
    while i < text.len() {
        let rest = &text[i..];
        if let Some(dialect) = active_dialect {
            if in_param {
                match find_dsml_param_end(rest, dialect, None, None, false) {
                    DsmlParamEnd::Found(rel) => {
                        i += rel + dialect.param_close.len();
                        in_param = false;
                    }
                    DsmlParamEnd::NeedMore(_) | DsmlParamEnd::NotFound => return false,
                }
            } else {
                let param_rel = rest.find(dialect.param_open_prefix);
                let inv_close_rel = rest.find(dialect.invoke_close);
                let block_close_rel = earliest_block_close(rest, dialect).map(|(p, _)| p);
                let close_rel = match (inv_close_rel, block_close_rel) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                match (close_rel, param_rel) {
                    (Some(cr), Some(pr)) if cr < pr => return true,
                    (Some(_), None) => return true,
                    (_, Some(pr)) => {
                        let attr_start = pr + dialect.param_open_prefix.len();
                        let Some(gt) = rest[attr_start..].find('>') else {
                            return false;
                        };
                        i += attr_start + gt + 1;
                        in_param = true;
                    }
                    (None, None) => return false,
                }
            }
        } else {
            let v41_pos = rest
                .find(DSML_V41.invoke_open_prefix)
                .map(|p| (p, &DSML_V41));
            let v32_pos = rest
                .find(DSML_V32_V4.invoke_open_prefix)
                .map(|p| (p, &DSML_V32_V4));
            let next = match (v41_pos, v32_pos) {
                (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
                (a, b) => a.or(b),
            };
            let Some((inv_rel, dialect)) = next else {
                return false;
            };
            let attr_start = inv_rel + dialect.invoke_open_prefix.len();
            let Some(gt) = rest[attr_start..].find('>') else {
                return false;
            };
            i += attr_start + gt + 1;
            active_dialect = Some(dialect);
        }
    }
    false
}

fn extract_xml_attr(attrs: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let start = attrs.find(&needle)? + needle.len();
    let rest = &attrs[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dsml_param_closes_cleanly_on_block_close() {
        let mut p = DsmlStreamParser::new_v41(None);
        let input = "<｜DSML｜ calls><｜DSML｜ invoke name=\"fs::read\"><｜DSML｜ parameter name=\"path\" string=\"true\">/tmp/a.txt</｜DSML｜ calls>done";
        let mut deltas = p.push(input);
        deltas.extend(p.finish());
        let deltas = coalesce_tool_deltas(deltas);
        let has_call = deltas
            .iter()
            .any(|d| matches!(d, ToolDelta::Start { name, .. } if name == "fs::read"));
        let has_args = deltas.iter().any(|d| {
            matches!(d, ToolDelta::ArgsDelta { delta, .. } if delta == "{\"path\":\"/tmp/a.txt\"}")
        });
        let has_tail = deltas
            .iter()
            .any(|d| matches!(d, ToolDelta::Text(t) if t == "done"));
        assert!(has_call && has_args && has_tail, "deltas={deltas:?}");
    }

    #[test]
    fn dsml_strict_schema_rejects_invalid_arguments() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "calc",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": { "n": { "type": "integer" } },
                    "required": ["n"],
                    "additionalProperties": false
                }
            }
        })];
        let idx = ToolParamSchemaIndex::from_raw_tools(Some(&tools));
        let mut p = DsmlStreamParser::new_v41(idx);
        let bad = "<｜DSML｜ calls><｜DSML｜ invoke name=\"calc\"><｜DSML｜ parameter name=\"n\" string=\"true\">not_an_int</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        let deltas = p.push(bad);
        assert!(
            !deltas.iter().any(|d| matches!(d, ToolDelta::Start { .. })),
            "expected strict validation rejection, got {deltas:?}"
        );
    }
}
