//! The calls of an answer: x0ne-sdk's reader, the one the caller's own proxy uses. The TD signs
//! the text the model wrote; whoever checked the receipt reads the calls in it.
//! No log macro in this file: it holds the text of answers.

pub use x0ne_sdk::tool_calls::{
    check_arguments, read_answer, Answer, CallError, CallReader, Piece, MAX_CALLS, MAX_CALL_BYTES,
    MAX_JSON_DEPTH,
};

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::tools::{qwen3, read_messages, ToolCall, Tools};

    /// The next request sends the calls back: they are accepted, and the
    /// prompt holds the text the model wrote, so a kept prefix still matches.
    #[test]
    fn calls_read_are_written_back_as_the_model_wrote_them() {
        let deep = format!("{{\"a\":{}{}}}", "[".repeat(63), "]".repeat(63));
        let args = [
            "{}",
            "{\"city\":  \"Z\\u00fcrich\", \"n\": 1E2, \"n\": 2}",
            "{\"q\": \"\\ud800\"}",
            &deep,
        ];
        for lead in ["", "Checking.\n", "\n\n\n", "<tool_call>\n"] {
            let calls = args.map(|a| {
                format!("<tool_call>\n{{\"name\": \"f\", \"arguments\": {a}}}\n</tool_call>")
            });
            let text = format!("{lead}{}", calls.join("\n"));
            let a = read_answer(&text, vec!["f".into()], "chatcmpl-0123456789abcdef01234567");
            assert_eq!(a.calls.len(), args.len());
            let mut messages = vec![
                json!({"role": "user", "content": "q"}),
                json!({"role": "assistant", "content": a.content.as_ref().map(|t| t.as_str()),
                    "tool_calls": a.calls.iter().map(ToolCall::to_openai).collect::<Vec<_>>()}),
            ];
            for c in &a.calls {
                messages.push(json!({"role": "tool", "tool_call_id": c.id, "content": "ok"}));
            }
            let messages = read_messages(&json!(messages)).unwrap();
            let p = qwen3::chat_prompt(&messages, &Tools::default());
            let turn = format!("<|im_start|>assistant\n{text}<|im_end|>\n");
            assert!(p.as_str().contains(&turn), "{p}");
        }
    }
}
