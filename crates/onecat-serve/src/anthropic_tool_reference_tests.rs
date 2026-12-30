// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for Anthropic Tool Search `tool_reference` content-block support.

use super::*;

#[test]
fn test_anthropic_tool_reference_blocks_are_preserved_in_tool_results_and_content() {
    let req: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "deepseek-v41",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    { "type": "tool_use", "id": "ts1", "name": "ToolSearch", "input": { "query": "skill" } }
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "ts1",
                        "content": [
                            { "type": "text", "text": "Found deferred tools:" },
                            { "type": "tool_reference", "tool_name": "Skill" },
                            { "type": "tool_reference", "name": "Read" },
                            { "type": "tool_reference", "id": "tool-id-3" },
                            { "type": "tool_reference" }
                        ]
                    }
                ]
            },
            {
                "role": "user",
                "content": [
                    { "type": "tool_reference", "tool_name": "WebFetch" },
                    { "type": "text", "text": "Use the referenced tools." }
                ]
            }
        ]
    }))
    .unwrap();
    let msgs = try_anthropic_to_template_messages(None, req.messages).unwrap();
    let tool = msgs
        .iter()
        .find(|m| m.role == "tool")
        .expect("tool result message");
    assert!(tool.content.contains("Found deferred tools:"));
    assert!(tool.content.contains("[tool_reference: Skill]"));
    assert!(tool.content.contains("[tool_reference: Read]"));
    assert!(tool.content.contains("[tool_reference: tool-id-3]"));
    assert!(tool.content.contains("[tool_reference]"));
    assert!(msgs.iter().any(|m| m.role == "user"
        && m.content.contains("[tool_reference: WebFetch]")
        && m.content.contains("Use the referenced tools.")));

    // A system block that uses the same reference form must also not abort the request.
    let sys_req: AnthropicMessagesRequest = serde_json::from_value(json!({
        "model": "deepseek-v41",
        "system": [{ "type": "tool_reference", "tool_name": "Skill" }],
        "messages": [{ "role": "user", "content": "hi" }]
    }))
    .unwrap();
    let sys_msgs = try_anthropic_to_template_messages(sys_req.system, sys_req.messages).unwrap();
    assert_eq!(sys_msgs[0].role, "system");
    assert!(sys_msgs[0].content.contains("[tool_reference: Skill]"));
}
