//! A chat request body, as both servers and the relay read it from the
//! network: `serde_json`, then `parse_chat_request` and what an accepted
//! request goes through before the model (`models::served`,
//! `generation_params`, the chat template of every architecture). An
//! accepted `response_format: json_schema` is fed the messages' text, byte by
//! byte, as constrained decoding feeds it.
//!
//! An input that starts with 0x01 is a schema alone, then 0x00, then a text:
//! `JsonSchema::compile` on the schema a request's `response_format` would
//! carry, and the text fed to it. A mutated request rarely stays JSON with a
//! schema inside; this case keeps the compiler and the automaton fuzzed.
//!
//! Held, beyond "no panic":
//! - the decoding the TD reads (`ChatRequest::asked`) is the one the SDK
//!   reads from the body it sealed (`Asked::from_body`): a receipt checked
//!   under another reading would be refused, or pass for a question not asked;
//! - the schema automaton never dead-ends: an accepted prefix that is not a
//!   whole document takes at least one more byte (`json_schema.rs`: "every
//!   prefix can be completed"), and a whole one is JSON.

#![no_main]

use libfuzzer_sys::fuzz_target;
use serde_json::Value;
use x0ne_infer::arch::Architecture;
use x0ne_infer::decoding::Asked;
use x0ne_infer::json_schema::JsonSchema;
use x0ne_infer::server::parse_chat_request;

/// The bytes of one message fed to the schema: the dead-end check costs 256
/// steps per byte.
const SCHEMA_BYTES: usize = 512;

fn walk(schema: &JsonSchema, text: &[u8]) {
    let mut m = schema.matcher();
    for (n, &b) in text.iter().take(SCHEMA_BYTES).enumerate() {
        if !m.feed(b) {
            return;
        }
        let fed = &text[..=n];
        if m.complete() {
            assert!(
                serde_json::from_slice::<Value>(fed).is_ok(),
                "a whole document of the schema is not JSON: {:?}",
                String::from_utf8_lossy(fed)
            );
        } else {
            assert!(
                (0..=255u8).any(|next| {
                    let mut fork = m;
                    fork.feed(next)
                }),
                "an accepted prefix takes no byte: {:?}",
                String::from_utf8_lossy(fed)
            );
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if let [1, rest @ ..] = data {
        let at = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        let Ok(schema) = serde_json::from_slice::<Value>(&rest[..at]) else {
            return;
        };
        if let Ok(compiled) = JsonSchema::compile(&schema) {
            walk(&compiled, rest.get(at + 1..).unwrap_or_default());
        }
        return;
    }
    let Ok(body) = serde_json::from_slice::<Value>(data) else {
        return;
    };
    let read_by_sdk = Asked::from_body(&body);
    let Ok(req) = parse_chat_request(body) else {
        return;
    };
    let _ = x0ne_infer::openai::models::served(&req.model, "qwen3:32b");
    let params = req
        .generation_params(4096, || Ok(7))
        .expect("a seed is always drawn");
    assert!(params.max_tokens <= 4096);
    assert_eq!(
        read_by_sdk.as_ref().ok(),
        Some(&req.asked()),
        "the SDK reads another decoding than the TD from the same body"
    );
    for arch in [
        Architecture::Qwen3,
        Architecture::Olmo2,
        Architecture::Olmo3,
        Architecture::Ministral3,
    ] {
        let _ = arch.chat_prompt(&req.messages);
    }
    if let Some(schema) = &req.json_schema {
        for m in &req.messages {
            walk(schema, m.content.as_bytes());
        }
    }
});
