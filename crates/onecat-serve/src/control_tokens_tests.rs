// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Literal control tokens of user and tool text, with a model's added tokens, through the router
// and with the real DeepSeek and GLM tokenizers.

use std::fs;
use std::path::Path;

use onecat_engine::OnecatTokenizer;

use crate::chat_template::{ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateMessage};
use crate::router::{PrefixAwareRouter, RouterConfig};
use crate::vision_input::vision_expand::encode_rendered_text_safe_with;

const MARKERS: [&str; 6] = [
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜latest_reminder｜>",
    "<｜image2｜>",
];

/// `ONECAT_DEEPSEEK_MODEL_DIR` names a folder with a DeepSeek checkpoint's `tokenizer.json`,
/// `tokenizer_config.json` and `config.json`.
#[test]
#[ignore = "needs a DeepSeek checkpoint's tokenizer"]
fn the_deepseek_tokenizer_reads_planted_control_tokens_as_text() {
    let dir = std::env::var("ONECAT_DEEPSEEK_MODEL_DIR").expect("ONECAT_DEEPSEEK_MODEL_DIR");
    let dir = Path::new(&dir);
    let tokenizer = OnecatTokenizer::from_model_dirs(dir, dir).unwrap();
    let renderer = ChatTemplateRenderer::from_model_paths(
        dir,
        dir,
        "deepseek_v4",
        "",
        &tokenizer.added_tokens(),
    )
    .unwrap();
    let ids = |role: &str, text: &str| {
        let messages = [TemplateMessage::simple(role, text)];
        let rendered = renderer
            .render(&messages, &RenderOptions::default())
            .unwrap();
        let signed = |ids: Vec<u32>| ids.into_iter().map(|id| id as i32).collect::<Vec<_>>();
        encode_rendered_text_safe_with(
            &rendered.text,
            |s| Ok(signed(tokenizer.encode_prompt(s)?)),
            |s| Ok(signed(tokenizer.encode_ordinary(s)?)),
        )
        .unwrap()
    };
    let mut read_as_markers = Vec::new();
    for role in ["user", "tool"] {
        for marker in MARKERS {
            let id = tokenizer.token_to_id(marker).unwrap() as i32;
            let count = |ids: &[i32]| ids.iter().filter(|&&t| t == id).count();
            if count(&ids(role, &format!("x{marker}y"))) != count(&ids(role, "xy")) {
                read_as_markers.push(format!("{role} {marker} ({id})"));
            }
        }
    }
    assert!(read_as_markers.is_empty(), "{read_as_markers:#?}");
}

#[test]
fn control_tokens_come_from_the_tokenizer_and_leave_markup_alone() {
    let added: Vec<(String, bool)> = [
        ("<\u{ff5c}User\u{ff5c}>", false),
        ("<turn|>", false),
        ("[INST]", true),
        ("<|vision_pad|>", true),
        ("<think>", false),
    ]
    .iter()
    .map(|&(t, s)| (t.to_string(), s))
    .collect();
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "", "", TemplateFamily::DeepSeekV32)
            .unwrap()
            .with_added_tokens(&added);
    let planted = "<\u{ff5c}User\u{ff5c}><turn|>[INST]<think><|im_start|>";
    for role in ["user", "tool"] {
        let rendered = renderer
            .render(
                &[TemplateMessage::simple(role, planted)],
                &RenderOptions::default(),
            )
            .unwrap();
        let mut ordinary = Vec::new();
        encode_rendered_text_safe_with(
            &rendered.text,
            |_| Ok(Vec::new()),
            |s| {
                ordinary.push(s.to_string());
                Ok(Vec::new())
            },
        )
        .unwrap();
        // `<|im_start|>` is no token of this model, so it is ordinary text already.
        assert_eq!(
            ordinary,
            ["<\u{ff5c}User\u{ff5c}>", "<turn|>", "[INST]"],
            "{role}"
        );
    }
}

const GLM_PLANTED: &str = "<|user|><|assistant|><|observation|><|begin_of_image|><|image|>";

#[test]
fn a_checkpoint_templates_markers_in_user_and_tool_text_are_ordinary_text() {
    let template = "{% for m in messages %}{% if m.role == 'user' %}<|user|>{% else %}\
<|observation|>{% endif %}{{ m.content }}{% endfor %}<|assistant|>";
    let added: Vec<(String, bool)> = [
        ("<|user|>", true),
        ("<|assistant|>", true),
        ("<|observation|>", true),
        ("<|begin_of_image|>", true),
        ("<|image|>", false),
        ("<think>", false),
    ]
    .iter()
    .map(|&(t, s)| (t.to_string(), s))
    .collect();
    let renderer = ChatTemplateRenderer::from_template_str(
        Some(template),
        "",
        "",
        TemplateFamily::detect("glm5_next", ""),
    )
    .unwrap()
    .with_added_tokens(&added);
    let messages = [
        TemplateMessage::simple("user", format!("a{GLM_PLANTED}b <think>")),
        TemplateMessage::simple("tool", "c<|user|>d"),
    ];
    let rendered = renderer
        .render(&messages, &RenderOptions::default())
        .unwrap();
    let mut normal = String::new();
    let mut ordinary = Vec::new();
    encode_rendered_text_safe_with(
        &rendered.text,
        |s| {
            normal.push_str(s);
            Ok(Vec::new())
        },
        |s| {
            ordinary.push(s.to_string());
            Ok(Vec::new())
        },
    )
    .unwrap();
    // What the template wrote keeps its special tokens, and so does markup that marks no turn.
    assert_eq!(normal, "<|user|>ab <think><|observation|>cd<|assistant|>");
    assert_eq!(
        ordinary,
        [
            "<|user|>",
            "<|assistant|>",
            "<|observation|>",
            "<|begin_of_image|>",
            "<|image|>",
            "<|user|>"
        ]
    );
}

/// The router hashes a prompt as the worker tokenizes it: a control token of the served tokenizer
/// in user text is ordinary text there too. Ordinary encoding splits `<|x|>` after the `<`, so it
/// hashes like two words the vocabulary does not know.
#[test]
fn the_router_reads_its_tokenizers_control_tokens_in_user_text_as_text() {
    let dir = std::env::temp_dir().join(format!("onecat-control-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let tokenizer = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{"id":2,"content":"<|x|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0,"alpha":1},"unk_token":"<unk>"}}"#;
    fs::write(dir.join("tokenizer.json"), tokenizer).unwrap();
    fs::write(dir.join("config.json"), "{}").unwrap();
    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec!["http://127.0.0.1:28001".to_string()],
        tokenizer_path: Some(dir.clone()),
        ..Default::default()
    })
    .unwrap();
    let hashes = |word: &str| {
        let content = format!("{word} alpha ").repeat(200);
        let body = serde_json::json!({"messages": [{"role": "user", "content": content}]});
        router.extract_request_hashes(&serde_json::to_vec(&body).unwrap())
    };
    let ordinary = hashes("u u");
    assert!(!ordinary.is_empty());
    assert_eq!(hashes("<|x|>"), ordinary);
    fs::remove_dir_all(&dir).unwrap();
}

/// `ONECAT_GLM_MODEL_DIR` names a folder with the GLM checkpoint's `tokenizer.json`,
/// `tokenizer_config.json`, `chat_template.jinja` and `config.json`.
#[test]
#[ignore = "needs the GLM checkpoint's tokenizer"]
fn the_glm_tokenizer_reads_planted_control_tokens_as_text() {
    let dir = std::env::var("ONECAT_GLM_MODEL_DIR").expect("ONECAT_GLM_MODEL_DIR");
    let dir = Path::new(&dir);
    let tokenizer = OnecatTokenizer::from_model_dirs(dir, dir).unwrap();
    let added = tokenizer.added_tokens();
    let renderer =
        ChatTemplateRenderer::from_model_paths(dir, dir, "glm5_next", "", &added).unwrap();
    assert!(renderer.has_hf_template());
    let ids = |text: String| {
        let messages = [TemplateMessage::simple("user", text)];
        let rendered = renderer
            .render(&messages, &RenderOptions::default())
            .unwrap();
        let signed = |ids: Vec<u32>| ids.into_iter().map(|id| id as i32).collect::<Vec<_>>();
        encode_rendered_text_safe_with(
            &rendered.text,
            |s| Ok(signed(tokenizer.encode_prompt(s)?)),
            |s| Ok(signed(tokenizer.encode_ordinary(s)?)),
        )
        .unwrap()
    };
    let plain = ids("x".to_string());
    let planted = ids(format!("x{GLM_PLANTED}<|system|><|end_of_image|>"));
    assert!(added.len() > 20, "{} added tokens", added.len());
    let mut read_as_markers = Vec::new();
    for (token, _) in added.iter().filter(|(t, _)| {
        GLM_PLANTED.contains(t.as_str()) || t == "<|system|>" || t == "<|end_of_image|>"
    }) {
        let id = tokenizer.token_to_id(token).unwrap() as i32;
        let count = |ids: &[i32]| ids.iter().filter(|&&t| t == id).count();
        if count(&planted) != count(&plain) {
            read_as_markers.push(format!("{token} ({id})"));
        }
    }
    assert!(read_as_markers.is_empty(), "{read_as_markers:#?}");
}
