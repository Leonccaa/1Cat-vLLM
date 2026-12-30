# Chat template fixtures

Used by `src/chat_template_fidelity_tests.rs`; `src/media_order_tests.rs` uses all three templates.

| File | Origin | Licence |
| --- | --- | --- |
| `glm-5.3-flash.jinja` | `chat_template.jinja` of `zai-org/GLM-5.3-Flash`, revision `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` | MIT, `glm-5.3-flash.LICENSE` |
| `qwen3.8-27b.jinja` | `chat_template.jinja` of `Qwen/Qwen3.8-27B`, revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | Apache-2.0, `LICENSES/Apache-2.0.txt` at the repository root |
| `qwen4-35b-a3b.jinja` | `tokenizer-compat/chat_template.jinja` of `Qwen/Qwen4-35B-A3B-FP8`, revision `96ea0a8503cae69ab63ba4710bce595e50d2998e`, line endings changed from CRLF to LF; the GGUF files of lmstudio-community and ggml-org embed this text | Apache-2.0, `LICENSES/Apache-2.0.txt` at the repository root |

`cases.json` holds conversations as an OpenAI client sends them. The `*.expected.json` files hold what
`transformers` 5.16.1 (`render_jinja_template`, Jinja2 3.1.6, `add_generation_prompt=True`) renders for
them with the template beside it, after parsing the tool-call arguments into objects. They were generated
once and are compared byte for byte.

One expectation differs from the case as sent: Qwen's template does not read `tool_call_id`, so the server
puts tool results in the order of their calls before rendering. Its `04_two_calls_results_swapped` text is
what `transformers` renders for the conversation in that order.
