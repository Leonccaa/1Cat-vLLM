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
    InBlock,
    InInvoke(StreamingKvCallEmitter),
    InParam(StreamingKvCallEmitter),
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
        !matches!(self.state, DsmlState::Outside)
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
                DsmlState::InBlock => self.step_in_block(&mut out),
                DsmlState::InInvoke(_) => self.step_in_invoke(&mut out),
                DsmlState::InParam(_) => self.step_in_param(&mut out),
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
            if marker == self.dialect.invoke_open_prefix {
                self.buf.drain(..pos);
            } else {
                self.buf.drain(..pos + marker.len());
            }
            self.state = DsmlState::InBlock;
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
        let mut close_match: Option<(usize, &str)> = None;
        for &c in self.dialect.block_closes {
            if let Some(pos) = self.buf.find(c)
                && close_match.is_none_or(|(best, _)| pos < best)
            {
                close_match = Some((pos, c));
            }
        }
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
                self.state = DsmlState::InInvoke(emitter);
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
        if !matches!(self.state, DsmlState::InInvoke(_)) {
            return false;
        }

        let param_pos = self.buf.find(self.dialect.param_open_prefix);
        let inv_close_pos = self.buf.find(self.dialect.invoke_close);
        let block_close = self
            .dialect
            .block_closes
            .iter()
            .filter_map(|&c| self.buf.find(c).map(|p| (p, c)))
            .min_by_key(|(p, _)| *p);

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
                if let DsmlState::InInvoke(mut emitter) =
                    std::mem::replace(&mut self.state, DsmlState::InBlock)
                {
                    emitter.begin_param(
                        param_name,
                        Some(is_string),
                        self.tool_schemas.as_deref(),
                        out,
                    );
                    self.state = DsmlState::InParam(emitter);
                }
                !self.buf.is_empty()
            }
            Some(Hit::InvokeClose(pos)) => {
                self.buf.drain(..pos + self.dialect.invoke_close.len());
                if let DsmlState::InInvoke(emitter) =
                    std::mem::replace(&mut self.state, DsmlState::InBlock)
                {
                    emitter.finish_call(self.tool_schemas.as_deref(), &mut self.next_index, out);
                }
                !self.buf.is_empty()
            }
            Some(Hit::BlockClose(pos, ctag)) => {
                self.buf.drain(..pos + ctag.len());
                if let DsmlState::InInvoke(emitter) =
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
        let mut candidates: Vec<(&str, bool)> =
            Vec::with_capacity(self.dialect.block_closes.len() + 3);
        candidates.push((self.dialect.param_close, true));
        candidates.push((self.dialect.param_open_prefix, false));
        candidates.push((self.dialect.invoke_close, false));
        for &bc in self.dialect.block_closes {
            candidates.push((bc, false));
        }

        let earliest = candidates
            .iter()
            .filter_map(|&(tag, consume)| self.buf.find(tag).map(|p| (p, tag, consume)))
            .min_by_key(|(p, _, _)| *p);

        if let Some((pos, tag, consume)) = earliest {
            let tail_piece = self.buf[..pos].to_string();
            if consume {
                self.buf.drain(..pos + tag.len());
            } else {
                self.buf.drain(..pos);
            }
            if let DsmlState::InParam(mut emitter) =
                std::mem::replace(&mut self.state, DsmlState::InBlock)
            {
                emitter.push_param_chunk(&tail_piece, out);
                emitter.end_param(out);
                self.state = DsmlState::InInvoke(emitter);
            }
            return !self.buf.is_empty();
        }

        let mut markers: Vec<&str> = Vec::with_capacity(self.dialect.block_closes.len() + 3);
        markers.push(self.dialect.param_close);
        markers.push(self.dialect.param_open_prefix);
        markers.push(self.dialect.invoke_close);
        markers.extend_from_slice(self.dialect.block_closes);
        let keep = max_partial_tag_overlap(&self.buf, &markers);
        let take_len = self.buf.len() - keep;
        if take_len > 0 {
            let chunk: String = self.buf.drain(..take_len).collect();
            if let DsmlState::InParam(emitter) = &mut self.state {
                emitter.push_param_chunk(&chunk, out);
            }
        }
        false
    }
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
