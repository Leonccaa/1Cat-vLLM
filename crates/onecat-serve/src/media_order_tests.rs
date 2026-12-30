// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Media lie on the placeholders in the order a chat template prints them.

use super::*;

/// A template may sort tool results itself: the pictures follow its placeholders, not the order
/// the results arrived in.
#[test]
fn media_follow_the_order_a_template_prints_them_in() {
    let sorting = concat!(
        "{% for m in messages | selectattr('role', 'equalto', 'tool') ",
        "| sort(attribute='tool_call_id') %}[{{ m.tool_call_id }}:{{ m.content }}]{% endfor %}",
    );
    let arrival = concat!(
        "{% for m in messages %}{% if m.role == 'tool' %}",
        "[{{ m.tool_call_id }}:{{ m.content }}]{% endif %}{% endfor %}",
    );
    let first_only = concat!(
        "{% for m in messages %}{% if m.role == 'tool' and m.tool_call_id == 'c2' %}",
        "[{{ m.tool_call_id }}:{{ m.content }}]{% endif %}{% endfor %}",
    );
    // Prints the result of c1 twice and that of c2 never: the number of placeholders is right.
    let one_twice = concat!(
        "{% for m in messages %}{% if m.role == 'tool' and m.tool_call_id == 'c1' %}",
        "[{{ m.content }}][{{ m.content }}]{% endif %}{% endfor %}",
    );
    // Writes everything outside ASCII as escapes.
    let as_json = concat!(
        "{% for m in messages | selectattr('role', 'equalto', 'tool') ",
        "| sort(attribute='tool_call_id') %}{{ m.content | tojson(ensure_ascii=true) }}{% endfor %}",
    );
    let picture = |id: &str, name: &str| {
        let mut msg = tool_msg(Some(id), &format!("{name}:{VISION_PLACEHOLDER}"));
        msg.media.push(MediaPart::Image {
            part: parse_image_url(&format!("https://example.com/{name}.png")),
            bounds: VisionPixelBounds::default(),
        });
        msg
    };
    let msgs = vec![
        TemplateMessage::simple("user", "compare"),
        lookup_calls("c1", "c2"),
        picture("c2", "b"),
        picture("c1", "a"),
    ];
    let order_of = |template: &str| {
        let renderer = ChatTemplateRenderer::from_template_str(
            Some(template),
            "",
            "",
            TemplateFamily::QwenChatMl,
        )
        .unwrap();
        let out = renderer.render(&msgs, &RenderOptions::default())?;
        let urls: Vec<String> = collect_message_media_ordered(&msgs, out.message_order.as_deref())
            .iter()
            .map(|media| match media {
                MediaPart::Image { part, .. } => part.url.clone().unwrap(),
                other => panic!("expected a picture, got {other:?}"),
            })
            .collect();
        Ok::<_, String>((out.text, urls))
    };
    let a = "https://example.com/a.png".to_string();
    let b = "https://example.com/b.png".to_string();
    let ph = VISION_PLACEHOLDER;

    let (text, urls) = order_of(sorting).unwrap();
    assert_eq!(text, format!("[c1:a:{ph}][c2:b:{ph}]"));
    assert_eq!(urls, [a.clone(), b.clone()]);

    let (text, urls) = order_of(arrival).unwrap();
    assert_eq!(text, format!("[c2:b:{ph}][c1:a:{ph}]"));
    assert_eq!(urls, [b.clone(), a.clone()]);

    let (text, urls) = order_of(as_json).unwrap();
    assert_eq!(text, format!("\"a:{ph}\"\"b:{ph}\""));
    assert_eq!(urls, [a, b]);

    // Left out, or printed twice in place of another: refused, not laid out by guesswork.
    for (template, message) in [
        (
            first_only,
            "printed 0 media placeholders for message 3, which holds 1",
        ),
        (
            one_twice,
            "printed 0 media placeholders for message 2, which holds 1",
        ),
    ] {
        let refused = order_of(template).unwrap_err();
        assert!(refused.contains(message), "{refused}");
    }
}

/// Text of the user's own right behind a placeholder can read like the tag of a later message. It
/// stays, whatever the order of the messages.
#[test]
fn a_users_text_behind_a_placeholder_is_not_taken_for_a_tag() {
    let template = "{% for m in messages %}[{{ m.content }}]{% endfor %}";
    let ph = VISION_PLACEHOLDER;
    let picture = |text: String| {
        let mut msg = TemplateMessage::simple("user", text);
        msg.media.push(MediaPart::Image {
            part: parse_image_url("https://example.com/a.png"),
            bounds: VisionPixelBounds::default(),
        });
        msg
    };
    // The second message has index 1.
    let msgs = vec![picture(format!("{ph}#1#")), picture(ph.to_string())];
    let renderer =
        ChatTemplateRenderer::from_template_str(Some(template), "", "", TemplateFamily::QwenChatMl)
            .unwrap();
    let out = renderer.render(&msgs, &RenderOptions::default()).unwrap();
    assert_eq!(out.text, format!("[{ph}#1#][{ph}]"));
    assert_eq!(out.message_order.as_deref(), Some(&[0, 1][..]));
}

/// The templates of three checkpoints with media in several messages: every placeholder is printed
/// once and each picture gets its own. GLM and Qwen4 put the two results in the order of the calls
/// themselves, Qwen3.8 leaves that to the server.
#[test]
fn checkpoint_templates_keep_each_picture_on_its_placeholder() {
    let picture = |mut msg: TemplateMessage, name: &str| {
        msg.content = format!("{name}:{VISION_PLACEHOLDER}");
        msg.media.push(MediaPart::Image {
            part: parse_image_url(&format!("https://example.com/{name}.png")),
            bounds: VisionPixelBounds::default(),
        });
        msg
    };
    let msgs = vec![
        picture(TemplateMessage::simple("user", ""), "first"),
        lookup_calls("c1", "c2"),
        picture(tool_msg(Some("c2"), ""), "b"),
        picture(tool_msg(Some("c1"), ""), "a"),
        TemplateMessage::simple("assistant", "Done."),
        picture(TemplateMessage::simple("user", ""), "last"),
    ];
    for template in [
        include_str!("../testdata/chat_templates/glm-5.3-flash.jinja"),
        include_str!("../testdata/chat_templates/qwen3.8-27b.jinja"),
        include_str!("../testdata/chat_templates/qwen4-35b-a3b.jinja"),
    ] {
        let renderer = ChatTemplateRenderer::from_template_str(
            Some(template),
            "",
            "",
            TemplateFamily::QwenChatMl,
        )
        .unwrap();
        let out = renderer.render(&msgs, &RenderOptions::default()).unwrap();
        let printed: Vec<&str> = out
            .text
            .match_indices(VISION_PLACEHOLDER)
            .map(|(at, _)| {
                let before = &out.text[..at - 1];
                &before[before.rfind(|c: char| !c.is_ascii_lowercase()).unwrap() + 1..]
            })
            .collect();
        assert_eq!(printed, ["first", "a", "b", "last"], "{}", out.text);
        let urls: Vec<String> = collect_message_media_ordered(&msgs, out.message_order.as_deref())
            .iter()
            .map(|media| match media {
                MediaPart::Image { part, .. } => part.url.clone().unwrap(),
                other => panic!("expected a picture, got {other:?}"),
            })
            .collect();
        let expected = ["first", "a", "b", "last"].map(|n| format!("https://example.com/{n}.png"));
        assert_eq!(urls, expected);
        for tag in ["#0#", "#2#", "#3#", "#5#"] {
            assert!(!out.text.contains(tag), "{}", out.text);
        }
    }
}
