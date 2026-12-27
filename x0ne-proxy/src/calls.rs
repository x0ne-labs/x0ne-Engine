//! Tool calls, for a client of OpenAI's API. The TD signs the text the model wrote, calls
//! included; they are read here, in an answer every check of which passed.

use serde_json::Value;
use x0ne_sdk::tool_calls::{finish_reason, read_answer};

/// The names a call of the answer to `asked` may have: those of its tools, none when it offers
/// none or says `tool_choice: "none"`.
pub fn offered(asked: &Value) -> Vec<String> {
    if asked["tool_choice"] == "none" {
        return Vec::new();
    }
    let tools = asked["tools"].as_array().into_iter().flatten();
    tools
        .filter_map(|t| t["function"]["name"].as_str().map(str::to_string))
        .collect()
}

/// Puts the calls of tools `offered` that the verified `answer` holds in its `tool_calls`, and
/// leaves the rest of its text in `content`. The text as the receipt signs it goes in
/// `x0ne_proxy.signed_text`. An answer without a call is left as it is.
pub fn put(answer: &mut Value, offered: Vec<String>) {
    if offered.is_empty() {
        return;
    }
    let choice = &answer["choices"][0];
    let Some(signed) = choice["message"]["content"].as_str() else {
        return;
    };
    let read = read_answer(signed, offered, answer["id"].as_str().unwrap_or(""));
    if read.calls.is_empty() {
        return;
    }
    let signed = signed.to_string();
    let ended = choice["finish_reason"].as_str().unwrap_or("stop");
    let ended = finish_reason(ended, &read.calls).to_string();
    let choice = &mut answer["choices"][0];
    choice["message"] = read.message();
    choice["finish_reason"] = ended.into();
    answer["x0ne_proxy"]["signed_text"] = signed.into();
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const CALL: &str =
        "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

    fn tool(name: &str) -> Value {
        json!({"type": "function", "function": {"name": name}})
    }

    fn answered(text: &str, finish_reason: &str) -> Value {
        json!({"id": "chatcmpl-0a1b", "choices": [{"index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": finish_reason}], "x0ne_proxy": {"sealed": true}})
    }

    fn weather(place: usize) -> Value {
        json!({"id": format!("call_0a1b{place:02}"), "type": "function",
            "function": {"name": "weather", "arguments": "{\"city\": \"Paris\"}"}})
    }

    #[test]
    fn the_names_offered_are_those_of_the_tools_unless_no_call_is_asked_for() {
        let tools = json!([tool("a"), tool("b")]);
        for choice in [Value::Null, json!("auto")] {
            let asked = json!({"tools": tools, "tool_choice": choice});
            assert_eq!(offered(&asked), ["a", "b"]);
        }
        for asked in [
            json!({"tools": tools, "tool_choice": "none"}),
            json!({"tools": []}),
            json!({"tools": null}),
            json!({"tools": "a"}),
            json!({"messages": []}),
            json!([tool("a")]),
        ] {
            assert!(offered(&asked).is_empty(), "{asked}");
        }
    }

    #[test]
    fn calls_are_openais_and_the_text_signed_is_kept() {
        let names = || vec!["weather".to_string()];
        let both = format!("I look.\n{CALL}\n{CALL}");
        let mut answer = answered(&both, "stop");
        put(&mut answer, names());
        assert_eq!(
            answer["choices"][0],
            json!({"index": 0, "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": "I look.",
                    "tool_calls": [weather(0), weather(1)]}})
        );
        assert_eq!(
            answer["x0ne_proxy"],
            json!({"sealed": true, "signed_text": both})
        );

        let mut alone = answered(CALL, "stop");
        put(&mut alone, names());
        assert_eq!(alone["choices"][0]["message"]["content"], Value::Null);
        assert_eq!(
            alone["choices"][0]["message"]["tool_calls"],
            json!([weather(0)])
        );
    }

    /// An answer cut at its length says so, whatever calls came whole before the cut.
    #[test]
    fn an_answer_cut_short_says_so() {
        let mut answer = answered(&format!("{CALL}\n<tool_call>\n{{\"na"), "length");
        put(&mut answer, vec!["weather".into()]);
        let choice = &answer["choices"][0];
        assert_eq!(choice["finish_reason"], "length");
        assert_eq!(choice["message"]["tool_calls"], json!([weather(0)]));
        assert_eq!(choice["message"]["content"], "\n<tool_call>\n{\"na");
    }

    #[test]
    fn an_answer_without_a_call_is_left_as_it_is() {
        for (text, names) in [
            ("Sunny.", vec!["weather".to_string()]),
            (CALL, vec![]),
            (CALL, vec!["other".into()]),
        ] {
            let before = answered(text, "stop");
            let mut answer = before.clone();
            put(&mut answer, names);
            assert_eq!(answer, before);
        }
        // No text to read: nothing is made up.
        let mut none = json!({"choices": []});
        put(&mut none, vec!["weather".into()]);
        assert_eq!(none, json!({"choices": []}));
    }
}
