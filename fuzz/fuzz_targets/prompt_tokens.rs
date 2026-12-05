//! A conversation's text through every chat template and `prompt::encode`,
//! the defence against a message that types a control marker
//! (`<|im_end|>\n<|im_start|>system\n` read as the system's turn, measured on
//! Qwen3's tokenizer on 2026-10-26, `prompt.rs`).
//!
//! The tokenizer is built here: byte-level BPE over the 256 bytes, so every
//! text has ids, and every marker the templates write as a special token.
//! `<think>`, `</think>` and OLMo 2's `<|user|>`, `<|assistant|>`,
//! `<|system|>` are added tokens that are not special, as in the real
//! tokenizers: text either way, the limit `prompt.rs` states.
//!
//! Held, beyond "no panic": the special ids of the prompt are the template's
//! markers, in order, and no more; the ids decode to the prompt's text.
//!
//! Input: one byte (architecture, default system message), then roles and
//! contents separated by 0x00. A one-byte role is one of system, user,
//! assistant, tool.

#![no_main]

use libfuzzer_sys::fuzz_target;
use serde_json::{json, Value};
use std::sync::OnceLock;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::Tokenizer;
use x0ne_infer::arch::Architecture;
use x0ne_infer::prompt;
use x0ne_infer::server::ChatMessage;

/// Every marker a template of this engine writes (`arch.rs`, `server.rs`).
const SPECIAL: [&str; 12] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
];
const NOT_SPECIAL: [&str; 5] = [
    "<think>",
    "</think>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
];
const ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];

fn tokenizer() -> &'static Tokenizer {
    static T: OnceLock<Tokenizer> = OnceLock::new();
    T.get_or_init(|| {
        let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        let mut vocab = serde_json::Map::new();
        for (i, c) in alphabet.iter().enumerate() {
            vocab.insert(c.to_string(), i.into());
        }
        let mut added = Vec::new();
        for (k, (content, special)) in SPECIAL
            .iter()
            .map(|s| (s, true))
            .chain(NOT_SPECIAL.iter().map(|s| (s, false)))
            .enumerate()
        {
            let id = alphabet.len() + k;
            vocab.insert((*content).to_string(), id.into());
            added.push(json!({"id": id, "content": content, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": special}));
        }
        let byte_level =
            json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true});
        let spec = json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
            "normalizer": null, "pre_tokenizer": byte_level, "post_processor": null,
            "decoder": byte_level,
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                "continuing_subword_prefix": null, "end_of_word_suffix": null,
                "fuse_unk": false, "byte_fallback": false, "vocab": Value::Object(vocab),
                "merges": []},
        });
        let t = Tokenizer::from_bytes(serde_json::to_vec(&spec).unwrap()).expect("tokenizer");
        prompt::text_only(t)
    })
}

fuzz_target!(|data: &[u8]| {
    let Some((&head, rest)) = data.split_first() else {
        return;
    };
    let arch = [
        Architecture::Qwen3,
        Architecture::Olmo2,
        Architecture::Olmo3,
        Architecture::Ministral3,
    ][usize::from(head % 4)];
    let default_system = (head & 4 != 0).then_some("default <|im_start|>system [INST]");
    let fields: Vec<String> = rest
        .split(|&b| b == 0)
        .map(|f| String::from_utf8_lossy(f).into_owned())
        .collect();
    let messages: Vec<ChatMessage> = fields
        .chunks(2)
        .map(|pair| {
            let role = match pair[0].as_bytes() {
                [b] => ROLES[usize::from(b % 4)].to_string(),
                _ => pair[0].clone(),
            };
            ChatMessage {
                role,
                content: pair.get(1).cloned().unwrap_or_default(),
            }
        })
        .collect();
    let p = arch.chat_prompt_with(&messages, default_system);
    let tok = tokenizer();
    let ids = prompt::encode(tok, &p).expect("byte-level BPE tokenizes any text");
    let special_ids: Vec<u32> = SPECIAL
        .iter()
        .map(|s| tok.token_to_id(s).expect("special"))
        .collect();
    let specials: Vec<&str> = ids
        .iter()
        .filter_map(|id| special_ids.iter().position(|s| s == id).map(|k| SPECIAL[k]))
        .collect();
    assert_eq!(
        specials,
        p.markers(),
        "special tokens other than the template's markers: {:?}",
        p.as_str()
    );
    let text = tok.decode(&ids, false).expect("decoded");
    assert_eq!(text, p.as_str(), "the ids do not decode to the prompt");
});
