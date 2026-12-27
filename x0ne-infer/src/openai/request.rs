//! The request side of the OpenAI contract: the one validator every chat
//! surface runs (the TD and the relay), and the request it reads.
//! No log macro in this file: it holds the text of a prompt.

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};

use crate::backend::{GenerationParams, Sampling};

#[derive(Debug)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    /// `max_completion_tokens`, else its deprecated alias `max_tokens`, else 256.
    pub max_tokens: usize,
    /// 0 decodes greedily, and so does an absent `temperature` (OpenAI's default is 1).
    pub temperature: f64,
    pub top_p: f64,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    /// OpenAI `response_format: json_schema`, compiled.
    pub json_schema: Option<crate::json_schema::JsonSchema>,
    /// OpenAI `stream`: SSE chunks as the text is final, the receipt on the last.
    pub stream: bool,
    /// `stream_options.include_usage`: a usage chunk before `[DONE]`.
    pub include_usage: bool,
    /// `chat_template_kwargs.enable_thinking`: Qwen3's thinking mode, off when
    /// absent ([`crate::reasoning`]).
    pub thinking: bool,
    /// `chat_template_kwargs.enable_thinking` as given, `None` when absent or
    /// `null`: gpt-oss reads `false` apart from absent
    /// ([`crate::harmony::asked_effort`]).
    pub enable_thinking: Option<bool>,
    /// OpenAI's `reasoning_effort`, `low`, `medium` or `high`, `None` when
    /// absent or `null`: gpt-oss's effort ([`crate::harmony::asked_effort`]);
    /// every other model refuses it.
    pub reasoning_effort: Option<crate::harmony::Effort>,
    /// The tools offered and the calls held, with every message: `messages` is
    /// then empty. None for a request that has neither.
    pub tools: Option<crate::tools::Conversation>,
    /// The non-OpenAI part of the request: the conversation, and an adapter
    /// every server refuses by name (`server::admit_chat`).
    pub x0ne: ChatRequestOptions,
}
fn default_max_tokens() -> usize {
    256
}

impl ChatRequest {
    /// The decoding asked for, `max_tokens` cut to the server's `ceiling`.
    /// `fresh_seed` is drawn only when sampling without a `seed`.
    pub fn generation_params(
        &self,
        ceiling: usize,
        fresh_seed: impl FnOnce() -> Result<u64, String>,
    ) -> Result<GenerationParams, String> {
        let sampling = if self.temperature > 0.0 {
            Some(Sampling {
                temperature: self.temperature,
                top_p: self.top_p,
                seed: match self.seed {
                    Some(seed) => seed,
                    None => fresh_seed()?,
                },
            })
        } else {
            None
        };
        Ok(GenerationParams {
            max_tokens: self.max_tokens.min(ceiling),
            sampling,
            stop: self.stop.clone(),
            json_schema: self.json_schema.clone(),
        })
    }

    /// What a receipt for this request must sign about the decoding
    /// ([`crate::decoding::Asked::check_signed`]).
    pub fn asked(&self) -> crate::decoding::Asked {
        crate::decoding::Asked {
            sampling: (self.temperature > 0.0).then_some(crate::decoding::AskedSampling {
                temperature: self.temperature,
                top_p: self.top_p,
                seed: self.seed,
            }),
            json_schema: self.json_schema.clone(),
            conversation: self.x0ne.conversation.clone(),
        }
    }
}

/// What serde reads once the fields are judged; the rest is read by hand.
#[derive(Deserialize)]
struct WireRequest {
    #[serde(default)]
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    x0ne: ChatRequestOptions,
}

#[derive(Debug, Default, Deserialize)]
pub struct ChatRequestOptions {
    /// A per-request adapter, by name: read only to be refused, one attested
    /// model is served.
    #[serde(default)]
    pub adapter: Option<String>,
    /// The caller's reference, 64 lowercase hex digits: signed in the
    /// receipt as `reference_hex`, read by nothing else.
    #[serde(default)]
    pub reference: Option<String>,
    /// `conversation` and `end_conversation`, read by hand
    /// ([`crate::context::AskedConversation::from_x0ne`]). The TD server only.
    #[serde(skip)]
    pub conversation: crate::context::AskedConversation,
}

/// The OpenAI request fields both servers parse. Anything else is
/// refused with a 400 that names it: an ignored `logprobs` answers a
/// question the caller did not ask. Both stream; only this server pads.
pub const HONOURED_FIELDS: &[&str] = &[
    "model",
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "seed",
    "stop",
    "response_format",
    "stream",
    "stream_options",
    "chat_template_kwargs",
    "x0ne",
];

/// The fields a model that speaks harmony reads beside [`HONOURED_FIELDS`]
/// ([`Reads::Harmony`]): every other model refuses them by name, whatever
/// their value ([`crate::harmony::NO_REASONING_EFFORT`]).
pub const HARMONY_FIELDS: &[&str] = &["reasoning_effort"];

/// The fields a refusal of an unknown one names, for a model that does not
/// speak harmony: the sentence it was before gpt-oss was served.
const SUPPORTED: &str = "not supported by this server (supported: model, messages, \
    max_completion_tokens or max_tokens, temperature, top_p, seed, stop, response_format, \
    stream, stream_options, chat_template_kwargs, and n 1)";

/// [`SUPPORTED`] for a model that speaks harmony: without `stream`,
/// `stream_options` and `stop`, which it refuses (`server::admit_chat`).
const SUPPORTED_HARMONY: &str = "not supported by this server (supported: model, messages, \
    max_completion_tokens or max_tokens, temperature, top_p, seed, response_format, \
    chat_template_kwargs, reasoning_effort, and n 1)";

/// Known fields this server does not take, by object, OpenAI's first: a
/// refusal names one by these lists' word. Any other name is the caller's own, never
/// repeated: it may hold an identifier ([`not_taken`]).
const OPENAI_FIELDS: &[&str] = &[
    "audio",
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "max_output_tokens",
    "metadata",
    "modalities",
    "moderation",
    "prediction",
    "presence_penalty",
    "prompt_cache_key",
    "prompt_cache_options",
    "prompt_cache_retention",
    "reasoning",
    "safety_identifier",
    "service_tier",
    "store",
    "top_k",
    "top_logprobs",
    "user",
    "verbosity",
    "web_search_options",
];
const OPENAI_MESSAGE_FIELDS: &[&str] = &["audio", "name", "refusal"];
const OPENAI_STREAM_OPTIONS: &[&str] = &["include_obfuscation"];
/// Qwen3's other switch, in vLLM and SGLang.
const TEMPLATE_KWARGS: &[&str] = &["thinking_budget"];
/// This server's own field, read before the validator where a batch takes it.
const X0NE_FIELDS: &[&str] = &[crate::batch_secret::FIELD];

/// Refuses the field `name` of `object` (empty for the request itself): it
/// is named when `known` lists it, else only its object is.
fn not_taken(object: &str, name: &str, known: &[&str], why: &str) -> (StatusCode, String) {
    match (known.iter().find(|k| **k == name), object) {
        (Some(known), "") => refusal(known, why),
        (Some(known), _) => refusal(&format!("{object}.{known}"), why),
        (None, "") => refusal("the request", &format!("a field of it is {why}")),
        (None, _) => refusal(object, &format!("a field of it is {why}")),
    }
}

/// Fields accepted only at the value this engine has anyway: one choice.
pub const PINNED_FIELDS: &[(&str, &str)] = &[("n", "1")];

/// Tool calling, in the request and in its messages: read for a model prompted
/// with tools ([`Reads::Tools`]), else refused with [`TOOLS_NOT_YET`] rather
/// than answered without the tools.
pub const TOOL_FIELDS: &[&str] = &[
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "functions",
    "function_call",
];
const TOOL_MESSAGE_FIELDS: &[&str] = &["tool_calls", "tool_call_id", "function_call"];
const TOOL_ROLES: &[&str] = &["tool", "function"];
pub const TOOLS_NOT_YET: &str =
    "tool calling is not supported yet by this server (describe the tools in the prompt text)";

/// OpenAI's bound on `stop`.
pub const MAX_STOP_SEQUENCES: usize = 4;
/// Bytes per stop sequence: the stream holds back up to this many minus one,
/// and searches that many again at every step, under the model lock.
pub const MAX_STOP_BYTES: usize = 256;
/// `model` once JSON-escaped, with `stream: true`, and the id a TD serves
/// under (`models::servable`): every frame names the id served, so it sets
/// the frame size, which must stay within 768 bytes.
pub const MAX_STREAM_MODEL_BYTES: usize = 256;

/// The bytes `model` takes in every frame of a stream: its length once
/// JSON-escaped, the quotes left out.
#[must_use]
pub fn stream_model_bytes(model: &str) -> usize {
    serde_json::to_string(model).map_or(usize::MAX, |m| m.len() - 2)
}

/// `stream` and `stream_options.include_usage`: a boolean, `null` is absent.
fn flag(
    fields: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    name: &str,
) -> Result<bool, (StatusCode, String)> {
    match fields.get(key) {
        None | Some(serde_json::Value::Null) => Ok(false),
        Some(serde_json::Value::Bool(b)) => Ok(*b),
        Some(_) => Err(refusal(name, "must be true, false or null")),
    }
}

/// `chat_template_kwargs`: absent, `null`, or an object of `enable_thinking`
/// alone, a boolean or `null` (vLLM's and SGLang's field for Qwen3's
/// thinking mode). Its value as given, `None` when absent or `null`: on is
/// `Some(true)` ([`crate::reasoning`]); gpt-oss reads `Some(false)` apart
/// ([`crate::harmony::asked_effort`]).
fn enable_thinking(
    value: Option<&serde_json::Value>,
) -> Result<Option<bool>, (StatusCode, String)> {
    use serde_json::Value;
    let kwargs = match value {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(kwargs)) => kwargs,
        Some(_) => return Err(refusal("chat_template_kwargs", "must be an object or null")),
    };
    if let Some(name) = kwargs.keys().find(|k| *k != "enable_thinking") {
        return Err(not_taken(
            "chat_template_kwargs",
            name,
            TEMPLATE_KWARGS,
            "not supported (chat_template_kwargs takes enable_thinking)",
        ));
    }
    match kwargs.get("enable_thinking") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(refusal(
            "chat_template_kwargs.enable_thinking",
            "must be true, false or null",
        )),
    }
}

/// Why `top_p` below 1, or `seed`, is refused with an absent or 0 `temperature`.
const GREEDY_DRAWS_NOTHING: &str = "a temperature absent or 0 decodes greedily here \
                                    (OpenAI's default is 1), and greedy decoding draws nothing";

fn refusal(field: &str, why: &str) -> (StatusCode, String) {
    (
        StatusCode::BAD_REQUEST,
        format!("{field}: {why}; refused rather than ignored"),
    )
}

/// An optional number within `lo..=hi`; `null` is absent.
fn number_in(
    fields: &serde_json::Map<String, serde_json::Value>,
    name: &str,
    lo: f64,
    hi: f64,
) -> Result<Option<f64>, (StatusCode, String)> {
    match fields.get(name) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(x) if (lo..=hi).contains(&x) => Ok(Some(x)),
            _ => Err(refusal(
                name,
                &format!("must be a number from {lo} to {hi}"),
            )),
        },
    }
}

/// `stop`: absent, `null`, a string, or up to [`MAX_STOP_SEQUENCES`] strings,
/// none empty nor over [`MAX_STOP_BYTES`]. The values are never quoted back.
fn stop_sequences(value: Option<&serde_json::Value>) -> Result<Vec<String>, (StatusCode, String)> {
    use serde_json::Value;
    let bad = || {
        refusal(
            "stop",
            &format!(
                "must be a non-empty string of at most {MAX_STOP_BYTES} bytes, \
                 or up to {MAX_STOP_SEQUENCES} of them"
            ),
        )
    };
    let list = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| v.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(bad)?,
        Some(_) => return Err(bad()),
    };
    if list.len() > MAX_STOP_SEQUENCES
        || list
            .iter()
            .any(|s| s.is_empty() || s.len() > MAX_STOP_BYTES)
    {
        return Err(bad());
    }
    Ok(list)
}

/// The 422 when serde's sentence is not one [`unquoted`] knows.
const WRONG_SHAPE: &str = "a field of the request has the wrong type";

/// serde's sentence for a field of the wrong shape, without the value it
/// quotes: `invalid type: string "…", expected a sequence` becomes
/// `invalid type: string, expected a sequence`. Its words come from fixed
/// lists, so its length follows no byte of the request; else [`WRONG_SHAPE`].
pub(super) fn unquoted(said: &str) -> String {
    const FOUND: &[&str] = &[
        "string",
        "integer",
        "floating point",
        "boolean",
        "null",
        "map",
        "sequence",
    ];
    const MISSING: &[&str] = &[
        "missing field `messages`",
        "missing field `role`",
        "missing field `content`",
    ];
    if MISSING.contains(&said) {
        return said.into();
    }
    // The last one is serde's: what it expects follows what it found.
    let Some((found, expected)) = said.rsplit_once(", expected ") else {
        return WRONG_SHAPE.into();
    };
    if expected.is_empty()
        || !expected
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b' ')
    {
        return WRONG_SHAPE.into();
    }
    if found.starts_with("invalid length ") {
        return format!("invalid length, expected {expected}");
    }
    for kind in ["invalid type", "invalid value"] {
        let Some(found) = found.strip_prefix(kind).and_then(|f| f.strip_prefix(": ")) else {
            continue;
        };
        return match FOUND
            .iter()
            .find(|f| found == **f || found.strip_prefix(**f).is_some_and(|v| v.starts_with(' ')))
        {
            Some(f) => format!("{kind}: {f}, expected {expected}"),
            None => format!("{kind}, expected {expected}"),
        };
    }
    WRONG_SHAPE.into()
}

/// The fields a served model reads beyond those every model reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reads {
    /// Every model but one that speaks harmony: [`HARMONY_FIELDS`] refused.
    Text,
    /// A model that speaks harmony ([`crate::backend::LoadedModel::speaks_harmony`]):
    /// [`HARMONY_FIELDS`] read.
    Harmony,
    /// A model prompted with tools ([`crate::tools::prompted`]):
    /// [`TOOL_FIELDS`] read, but the two OpenAI replaced.
    Tools,
}

impl Reads {
    /// What `model` reads: the one way a consumer says it
    /// (`openai::request::tests::every_consumer_parses_under_what_its_model_reads`).
    pub fn of(model: &dyn crate::backend::LoadedModel) -> Self {
        if model.speaks_harmony() {
            Self::Harmony
        } else {
            Self::of_session(&model.model_digest_hex())
        }
    }

    /// What the relay passes on to a TD whose attested model has this digest, never harmony:
    /// its sessions of gpt-oss take no request of `/v1`.
    pub fn of_session(model_digest_hex: &str) -> Self {
        if crate::tools::prompted(model_digest_hex) {
            Self::Tools
        } else {
            Self::Text
        }
    }
}

/// Whether `fields` has a word of tool calling, in the request or a message.
fn names_tools(fields: &serde_json::Map<String, serde_json::Value>) -> bool {
    use serde_json::Value;
    let in_message = |m: &serde_json::Map<String, Value>| {
        let role = m.get("role").and_then(Value::as_str);
        role.is_some_and(|r| TOOL_ROLES.contains(&r))
            || TOOL_MESSAGE_FIELDS.iter().any(|f| m.contains_key(*f))
    };
    let messages = fields.get("messages").and_then(Value::as_array);
    TOOL_FIELDS.iter().any(|f| fields.contains_key(*f))
        || messages.is_some_and(|m| m.iter().filter_map(Value::as_object).any(in_message))
}

/// The tools and calls of `body` read and taken out of it, its messages with
/// them. None when it offers no tool and holds no call: `body` is then the
/// request without tools it amounts to, read as every other one.
fn take_tools(
    body: &mut serde_json::Value,
) -> Result<Option<crate::tools::Conversation>, (StatusCode, String)> {
    use serde_json::{json, Value};
    let Some(fields) = body.as_object_mut().filter(|f| names_tools(f)) else {
        return Ok(None);
    };
    for (name, by) in [("functions", "tools"), ("function_call", "tool_choice")] {
        if fields.contains_key(name) {
            return Err(refusal(name, &format!("replaced by {by}")));
        }
    }
    // OpenAI's switch for several calls in one answer: nothing here holds the
    // model to one.
    match fields.remove("parallel_tool_calls") {
        None | Some(Value::Null | Value::Bool(true)) => {}
        Some(_) => {
            return Err(refusal(
                "parallel_tool_calls",
                "only true is supported: the model may write several calls",
            ))
        }
    }
    let mut tools = fields.remove("tools");
    let mut choice = fields.remove("tool_choice");
    let mut messages = fields.remove("messages").unwrap_or_default();
    let read = crate::tools::Conversation::read(&messages, tools.as_ref(), choice.as_ref());
    // SECURITY: what was read is in wiped memory, and what it was read from is
    // wiped here: a tool's result is as private as a question.
    for value in [&mut tools, &mut choice].into_iter().flatten() {
        crate::batch_secret::wipe(value);
    }
    crate::batch_secret::wipe(&mut messages);
    let read = read.map_err(|e| refusal(&e.field, e.why))?;
    let plain = read.plain();
    let held = plain.is_none().then_some(read);
    let left = plain.iter().flatten();
    let left = left.map(|m| json!({"role": m.role, "content": m.content}));
    fields.insert("messages".into(), left.collect());
    Ok(held)
}

/// A chat request for a model that does not speak harmony
/// ([`parse_chat_request_for`] under [`Reads::Text`]): `reasoning_effort`
/// refused by name, whatever its value, `null` included. The parse a
/// consumer gets without saying what its model reads.
pub fn parse_chat_request(body: serde_json::Value) -> Result<ChatRequest, (StatusCode, String)> {
    parse_chat_request_for(body, Reads::Text)
}

/// A chat request, judged against [`HONOURED_FIELDS`], [`PINNED_FIELDS`],
/// [`TOOL_FIELDS`] and, under `reads`, [`HARMONY_FIELDS`] before it is read:
/// 400 for the first unhonoured field, named when it is OpenAI's or this
/// server's and never by a word of the caller's own (`not_taken`), or
/// out-of-range value, 422 for a field of the wrong shape.
pub fn parse_chat_request_for(
    mut body: serde_json::Value,
    reads: Reads,
) -> Result<ChatRequest, (StatusCode, String)> {
    use serde_json::Value;
    let refuse = |field: String, why: &str| Err(refusal(&field, why));
    let tools = match reads {
        Reads::Tools => take_tools(&mut body)?,
        Reads::Text | Reads::Harmony => None,
    };
    let Some(fields) = body.as_object() else {
        return Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            "the body must be a JSON object".into(),
        ));
    };
    for (name, value) in fields {
        if HONOURED_FIELDS.contains(&name.as_str()) {
            continue;
        }
        if HARMONY_FIELDS.contains(&name.as_str()) {
            if reads == Reads::Harmony {
                continue;
            }
            // gpt-oss's field, whatever its value: never taken and not applied.
            return Err((
                StatusCode::BAD_REQUEST,
                crate::harmony::NO_REASONING_EFFORT.into(),
            ));
        }
        if TOOL_FIELDS.contains(&name.as_str()) {
            return refuse(name.clone(), TOOLS_NOT_YET);
        }
        let Some((_, only)) = PINNED_FIELDS.iter().find(|(n, _)| n == name) else {
            let why = match reads {
                Reads::Text | Reads::Tools => SUPPORTED,
                Reads::Harmony => SUPPORTED_HARMONY,
            };
            return Err(not_taken("", name, OPENAI_FIELDS, why));
        };
        let honoured = match value {
            Value::Number(n) => n.as_f64().map(|v| v.to_string()).as_deref() == Some(*only),
            Value::Bool(b) => b.to_string() == *only,
            _ => false,
        };
        if !honoured {
            return refuse(
                name.clone(),
                &format!("only {only} is supported (one choice)"),
            );
        }
    }
    if let Some(messages) = fields.get("messages").and_then(Value::as_array) {
        for message in messages.iter().filter_map(Value::as_object) {
            if let Some(name) = message
                .keys()
                .find(|k| TOOL_MESSAGE_FIELDS.contains(&k.as_str()))
            {
                return refuse(format!("messages[].{name}"), TOOLS_NOT_YET);
            }
            if let Some(role) = message
                .get("role")
                .and_then(Value::as_str)
                .filter(|r| TOOL_ROLES.contains(r))
            {
                return refuse(format!("messages[].role {role}"), TOOLS_NOT_YET);
            }
            if let Some(name) = message.keys().find(|k| *k != "role" && *k != "content") {
                return Err(not_taken(
                    "messages[]",
                    name,
                    OPENAI_MESSAGE_FIELDS,
                    "not supported (a message is role and content)",
                ));
            }
        }
    }
    if let Some(options) = fields.get("x0ne").and_then(Value::as_object) {
        if let Some(name) = options.keys().find(|k| {
            !["adapter", "conversation", "end_conversation", "reference"].contains(&k.as_str())
        }) {
            return Err(not_taken(
                "x0ne",
                name,
                X0NE_FIELDS,
                "not supported (x0ne takes adapter, conversation, end_conversation and reference)",
            ));
        }
        match options.get("reference") {
            None => {}
            Some(Value::String(r)) if x0ne_sdk::usage::parse_reference(r).is_ok() => {}
            Some(_) => return refuse("x0ne.reference".into(), "must be 64 lowercase hex digits"),
        }
    }
    let conversation = crate::context::AskedConversation::from_x0ne(fields.get("x0ne"))
        .map_err(|(field, why)| refusal(&format!("x0ne.{field}"), &why))?;
    let temperature = number_in(fields, "temperature", 0.0, 2.0)?.unwrap_or(0.0);
    let top_p = number_in(fields, "top_p", 0.0, 1.0)?.unwrap_or(1.0);
    // OpenAI types it int: a negative seed is accepted, its bits kept.
    let seed = match fields.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .or_else(|| v.as_i64().map(|s| s as u64))
                .ok_or_else(|| refusal("seed", "must be an integer"))?,
        ),
    };
    // Accepted here, both would be ignored. top_p 1 is no nucleus, the value
    // greedy decoding accepted before sampling existed.
    if temperature <= 0.0 {
        if top_p < 1.0 {
            return refuse(
                "top_p".into(),
                &format!("only 1 without a temperature above 0; {GREEDY_DRAWS_NOTHING}"),
            );
        }
        if seed.is_some() {
            return refuse(
                "seed".into(),
                &format!("needs a temperature above 0; {GREEDY_DRAWS_NOTHING}"),
            );
        }
    }
    let stop = stop_sequences(fields.get("stop"))?;
    // gpt-oss takes no schema: refused unread, so that no name in it is judged.
    let schema_asked = fields
        .get("response_format")
        .and_then(|f| f.get("type"))
        .and_then(Value::as_str)
        == Some("json_schema");
    if reads == Reads::Harmony && schema_asked {
        return Err((StatusCode::BAD_REQUEST, crate::harmony::NO_SCHEMA.into()));
    }
    // Compiled here, before any lock or device: a schema past a bound costs
    // its parse and nothing else (crate::json_schema).
    let json_schema = crate::decoding::response_format(fields.get("response_format"))
        .map_err(|e| refusal("response_format", &e))?;
    if json_schema.is_some() && !stop.is_empty() {
        return refuse(
            "stop".into(),
            "not with response_format json_schema (a stop sequence would cut the document)",
        );
    }
    let enable_thinking = enable_thinking(fields.get("chat_template_kwargs"))?;
    let thinking = enable_thinking == Some(true);
    if thinking && json_schema.is_some() {
        return refuse(
            "chat_template_kwargs.enable_thinking".into(),
            "not with response_format json_schema (the schema would mask the reasoning too)",
        );
    }
    if thinking && tools.is_some() {
        return refuse(
            "chat_template_kwargs.enable_thinking".into(),
            "not with tools or tool calls (their prompt is written with thinking off)",
        );
    }
    if json_schema.is_some() && tools.as_ref().is_some_and(|t| t.offers_tools()) {
        return refuse(
            "response_format".into(),
            "json_schema not with tools (the schema would mask a call)",
        );
    }
    // OpenAI's three names, gpt-oss's effort; every other model refuses it
    // by name before it runs (`server::admit_chat`). The value is never quoted.
    let reasoning_effort = match fields.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_str()
                .and_then(crate::harmony::Effort::parse)
                .ok_or_else(|| refusal("reasoning_effort", "must be low, medium or high"))?,
        ),
    };
    let stream = flag(fields, "stream", "stream")?;
    let include_usage = match fields.get("stream_options") {
        None | Some(Value::Null) => false,
        Some(Value::Object(options)) => {
            if !stream {
                return refuse("stream_options".into(), "only with stream: true");
            }
            if let Some(name) = options.keys().find(|k| *k != "include_usage") {
                return Err(not_taken(
                    "stream_options",
                    name,
                    OPENAI_STREAM_OPTIONS,
                    "not supported (stream_options takes include_usage; \
                     the padding of a stream cannot be turned off)",
                ));
            }
            flag(options, "include_usage", "stream_options.include_usage")?
        }
        Some(_) => return refuse("stream_options".into(), "must be an object or null"),
    };
    let mut wire: WireRequest = serde_json::from_value(body)
        .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, unquoted(&e.to_string())))?;
    wire.x0ne.conversation = conversation;
    let max_tokens = match (wire.max_completion_tokens, wire.max_tokens) {
        (Some(a), Some(b)) if a != b => {
            return refuse(
                "max_completion_tokens".into(),
                "differs from max_tokens, its deprecated alias; send one",
            )
        }
        (Some(n), _) | (None, Some(n)) => n,
        (None, None) => default_max_tokens(),
    };
    if stream && stream_model_bytes(&wire.model) > MAX_STREAM_MODEL_BYTES {
        return refuse(
            "model".into(),
            &format!(
                "at most {MAX_STREAM_MODEL_BYTES} bytes once JSON-escaped with stream: true \
                 (every frame of the stream repeats it)"
            ),
        );
    }
    Ok(ChatRequest {
        model: wire.model,
        messages: wire.messages,
        max_tokens,
        temperature,
        top_p,
        seed,
        stop,
        json_schema,
        stream,
        include_usage,
        thinking,
        enable_thinking,
        reasoning_effort,
        tools,
        x0ne: wire.x0ne,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// SECURITY: a message's text is zeroed when the message is dropped
/// ([`crate::wiped`]): the request's messages, and a whole answer's once its
/// body is written. serde's and the HTTP stack's copies are theirs.
impl Drop for ChatMessage {
    fn drop(&mut self) {
        zeroize::Zeroize::zeroize(&mut self.content);
    }
}

#[cfg(test)]
mod tests {
    use super::{unquoted, WRONG_SHAPE};
    use serde_json::json;

    fn body(extra: serde_json::Value) -> serde_json::Value {
        let mut body = json!({"messages": [{"role": "user", "content": "hi"}]});
        for (k, v) in extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        body
    }

    /// `extra` beside one message, parsed for a model that speaks harmony.
    fn parse(
        extra: serde_json::Value,
    ) -> Result<super::ChatRequest, (axum::http::StatusCode, String)> {
        super::parse_chat_request_for(body(extra), super::Reads::Harmony)
    }

    /// Every model but one that speaks harmony refuses `reasoning_effort`
    /// by name, whatever its value, `null` included, as before gpt-oss was
    /// served: through [`super::parse_chat_request`], the one parse a
    /// consumer gets without saying what its model reads. A failure: an
    /// effort taken and not applied, by the relay, local mode or a TD.
    #[test]
    fn a_model_that_does_not_speak_harmony_refuses_reasoning_effort_whatever_its_value() {
        for value in [
            json!("low"),
            json!("medium"),
            json!("high"),
            json!(null),
            json!("minimal"),
            json!(1),
            json!({}),
        ] {
            let extra = json!({ "reasoning_effort": value });
            for refused in [
                super::parse_chat_request(body(extra.clone())),
                super::parse_chat_request_for(body(extra.clone()), super::Reads::Text),
            ] {
                let (status, said) = refused.expect_err("an effort taken");
                assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{value}");
                assert_eq!(said, crate::harmony::NO_REASONING_EFFORT, "{value}");
            }
        }
    }

    /// A field no model reads is refused with the sentence it had before
    /// gpt-oss was served, byte for byte; a model that speaks harmony names
    /// `reasoning_effort` among the fields it reads, and neither a stream nor
    /// `stop`, which it refuses.
    #[test]
    fn an_unknown_field_is_refused_with_the_sentence_its_model_reads() {
        let before = "logprobs: not supported by this server (supported: model, messages, \
                      max_completion_tokens or max_tokens, temperature, top_p, seed, stop, \
                      response_format, stream, stream_options, chat_template_kwargs, and n 1); \
                      refused rather than ignored";
        let extra = json!({"logprobs": true});
        let (_, text) = super::parse_chat_request(body(extra.clone())).unwrap_err();
        assert_eq!(text, before);
        let (_, harmony) = parse(extra).unwrap_err();
        assert_eq!(
            harmony,
            "logprobs: not supported by this server (supported: model, messages, \
             max_completion_tokens or max_tokens, temperature, top_p, seed, response_format, \
             chat_template_kwargs, reasoning_effort, and n 1); refused rather than ignored"
        );
    }

    /// SECURITY: a refusal repeats no name the caller made up, on any model:
    /// it names the object the field was in and what that object takes. A
    /// field of OpenAI's own list is still named, by this server's word for
    /// it. A failure: an identifier put in a field's name comes back in an
    /// error, which a carrier or a log may keep.
    #[test]
    fn a_name_the_caller_made_up_is_never_repeated() {
        const OWN: &str = "client-2741";
        let schema = |s: serde_json::Value| {
            json!({"response_format": {"type": "json_schema",
                "json_schema": {"name": "x", "schema": s}}})
        };
        for (extra, object) in [
            (json!({OWN: 1}), "the request: "),
            (json!({"x0ne": {OWN: 1}}), "x0ne: "),
            (
                json!({"chat_template_kwargs": {OWN: 1}}),
                "chat_template_kwargs: ",
            ),
            (
                json!({"stream": true, "stream_options": {OWN: 1}}),
                "stream_options: ",
            ),
            (
                json!({"messages": [{"role": "user", "content": "hi", OWN: 1}]}),
                "messages[]: ",
            ),
            (
                json!({"response_format": {"type": OWN}}),
                "response_format: ",
            ),
            (
                json!({"response_format": {"type": "text", OWN: 1}}),
                "response_format: ",
            ),
            (
                json!({"response_format": {"type": "json_schema", "json_schema": {OWN: 1}}}),
                "response_format: json_schema: ",
            ),
            (
                schema(json!({"type": "string", OWN: 1})),
                "response_format: json_schema.schema: ",
            ),
            (
                schema(json!({"type": OWN})),
                "response_format: json_schema.schema: ",
            ),
            (
                schema(json!({"type": "object", "properties": {}, "required": [OWN]})),
                "response_format: json_schema.schema: ",
            ),
        ] {
            for (reads, parsed) in [
                ("text", super::parse_chat_request(body(extra.clone()))),
                ("harmony", parse(extra.clone())),
            ] {
                let (status, said) = parsed.expect_err("taken");
                assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{said}");
                assert!(!said.contains(OWN), "{reads}: {said}");
                if reads == "text" {
                    assert!(said.starts_with(object), "{object}: {said}");
                }
            }
        }
        for (extra, named) in [
            (json!({"logit_bias": 1}), "logit_bias: "),
            (
                json!({"prompt_cache_retention": "24h"}),
                "prompt_cache_retention: ",
            ),
            // A word of `response_format`, where its type does not take it.
            (
                json!({"response_format": {"type": "text", "json_schema": {}}}),
                "response_format: `json_schema` is not supported",
            ),
            (
                json!({"response_format": {"type": "json_schema", "strict": true,
                    "json_schema": {"name": "x", "schema": {"type": "string"}}}}),
                "response_format: `strict` is not supported",
            ),
            (
                json!({"response_format": {"type": "json_schema",
                    "json_schema": {"type": "x", "schema": {"type": "string"}}}}),
                "response_format: json_schema.type is not supported",
            ),
            (
                json!({"stream": true, "stream_options": {"include_obfuscation": false}}),
                "stream_options.include_obfuscation: ",
            ),
            (
                json!({"messages": [{"role": "user", "content": "hi", "name": "b"}]}),
                "messages[].name: ",
            ),
            (
                schema(json!({"type": "string", "pattern": "^a"})),
                "response_format: json_schema.schema: `pattern` ",
            ),
        ] {
            let (_, said) = super::parse_chat_request(body(extra)).unwrap_err();
            assert!(said.starts_with(named), "{named}: {said}");
        }
    }

    /// Every field of OpenAI's own client is served or refused by its name:
    /// the parameters of `chat.completions.create` in openai-python 3.74.1
    /// (types/chat/completion_create_params.py). A failure: a caller of that
    /// client told that "a field" is not supported, and not which.
    #[test]
    fn every_field_of_openais_client_is_served_or_named() {
        for field in [
            "audio",
            "frequency_penalty",
            "function_call",
            "functions",
            "logit_bias",
            "logprobs",
            "max_completion_tokens",
            "max_tokens",
            "messages",
            "metadata",
            "modalities",
            "model",
            "moderation",
            "n",
            "parallel_tool_calls",
            "prediction",
            "presence_penalty",
            "prompt_cache_key",
            "prompt_cache_options",
            "prompt_cache_retention",
            "reasoning_effort",
            "response_format",
            "safety_identifier",
            "seed",
            "service_tier",
            "stop",
            "store",
            "stream",
            "stream_options",
            "temperature",
            "tool_choice",
            "tools",
            "top_logprobs",
            "top_p",
            "user",
            "verbosity",
            "web_search_options",
        ] {
            if super::HONOURED_FIELDS.contains(&field) {
                continue;
            }
            let mut extra = json!({});
            extra[field] = json!({"client-2741": 2});
            let (_, said) = super::parse_chat_request(body(extra)).expect_err(field);
            assert!(said.contains(field), "{field}: {said}");
            assert!(!said.contains("2741"), "{field}: {said}");
        }
    }

    /// A schema asked of gpt-oss is refused before it is read: its refusal
    /// is one sentence, whatever the schema holds. A failure: the names of a
    /// schema's properties in an error of gpt-oss.
    #[test]
    fn a_schema_asked_of_harmony_is_refused_unread() {
        for schema in [
            json!({"type": "string"}),
            json!({"client-2741": 1}),
            json!(3),
        ] {
            let (status, said) = parse(json!({"response_format": {"type": "json_schema",
                "json_schema": {"name": "x", "schema": schema}}}))
            .expect_err("a schema taken");
            assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
            assert_eq!(said, crate::harmony::NO_SCHEMA);
        }
    }

    /// SECURITY: every consumer of a chat request outside this file parses
    /// it with [`super::parse_chat_request`], which refuses
    /// `reasoning_effort`, or with [`super::parse_chat_request_for`] under
    /// what its model reads ([`super::Reads::of`], and for the relay
    /// [`super::Reads::of_session`]): never a `Reads` written by hand. The
    /// TD's two routes are the consumers that read harmony. A failure: a
    /// consumer that takes an effort its model does not apply.
    #[test]
    fn every_consumer_parses_under_what_its_model_reads() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        {
            let mut todo = vec![root.join("src")];
            while let Some(d) = todo.pop() {
                for e in std::fs::read_dir(&d).unwrap() {
                    let p = e.unwrap().path();
                    if p.is_dir() {
                        todo.push(p);
                    } else if p.extension().is_some_and(|x| x == "rs") {
                        files.push(p);
                    }
                }
            }
        }
        assert!(files.len() > 50, "{}", files.len());
        let (mut harmony_calls, mut session_calls) = (Vec::new(), Vec::new());
        for f in &files {
            if f.ends_with("openai/request.rs") {
                continue;
            }
            let src = std::fs::read_to_string(f).unwrap();
            for (at, _) in src.match_indices("parse_chat_request_for(") {
                let line = src[..at].lines().last().unwrap_or("");
                if line.trim_start().starts_with("//") {
                    continue;
                }
                let call: String = src[at..].chars().take(160).collect();
                let reads = call.contains("Reads::of(");
                let session = call.contains("Reads::of_session(");
                assert!(
                    reads || session || call.contains("Reads::Text"),
                    "{}: a Reads written by hand: {call}",
                    f.display()
                );
                let file = f.file_name().unwrap().to_string_lossy().to_string();
                if reads {
                    harmony_calls.push(file);
                } else if session {
                    session_calls.push(file);
                }
            }
        }
        assert_eq!(
            harmony_calls,
            ["server.rs", "server.rs"],
            "{harmony_calls:?}"
        );
        assert_eq!(session_calls, ["local_api.rs"], "{session_calls:?}");
    }

    /// OpenAI's `reasoning_effort` is read as one of its three names, `null`
    /// as absent; any other value is a 400 that names the field and quotes
    /// nothing of the value. A failure: an effort the request did not ask,
    /// or a value echoed back.
    #[test]
    fn reasoning_effort_is_one_of_openais_three_names() {
        use crate::harmony::Effort;
        for (value, want) in [
            (json!("low"), Some(Effort::Low)),
            (json!("medium"), Some(Effort::Medium)),
            (json!("high"), Some(Effort::High)),
            (json!(null), None),
        ] {
            let req = parse(json!({ "reasoning_effort": value })).unwrap();
            assert_eq!(req.reasoning_effort, want, "{value}");
        }
        assert_eq!(parse(json!({})).unwrap().reasoning_effort, None);
        for value in [
            json!("minimal"),
            json!("Low"),
            json!(""),
            json!("xhigh"),
            json!("nOne"),
            json!(1),
            json!(true),
            json!(["low"]),
            json!({"effort": "low"}),
        ] {
            let (status, said) = parse(json!({ "reasoning_effort": value })).unwrap_err();
            assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{value}");
            assert!(said.starts_with("reasoning_effort: "), "{said}");
            for quoted in ["minimal", "Low", "xhigh", "nOne"] {
                assert!(!said.contains(quoted), "{value}: {said}");
            }
        }
    }

    /// `enable_thinking` is kept as it was given beside `thinking`: `false`
    /// apart from absent and `null`, which gpt-oss reads as two efforts.
    /// Qwen3's `thinking` is what it was.
    #[test]
    fn enable_thinking_is_kept_as_given() {
        for (kwargs, thinking, given) in [
            (None, false, None),
            (Some(json!(null)), false, None),
            (Some(json!({})), false, None),
            (Some(json!({"enable_thinking": null})), false, None),
            (Some(json!({"enable_thinking": false})), false, Some(false)),
            (Some(json!({"enable_thinking": true})), true, Some(true)),
        ] {
            let extra = kwargs
                .clone()
                .map_or_else(|| json!({}), |k| json!({ "chat_template_kwargs": k }));
            let req = parse(extra).unwrap();
            assert_eq!(
                (req.thinking, req.enable_thinking),
                (thinking, given),
                "{kwargs:?}"
            );
        }
    }

    /// A sentence [`unquoted`] does not know, or whose expectation carries
    /// a quote, is the fixed one: a failure is a value that reaches a 422.
    #[test]
    fn a_sentence_unquoted_does_not_know_is_the_fixed_one() {
        for said in [
            "s3cr3t",
            "invalid type: string \"s3cr3t\", expected \"s3cr3t\"",
            "invalid type: string \"s3cr3t\", expected `s3cr3t`",
            "invalid type: string \"s3cr3t\", expected ",
            "invalid sorts: string \"s3cr3t\", expected a string",
            "missing field `s3cr3t`",
        ] {
            assert_eq!(unquoted(said), WRONG_SHAPE, "{said}");
        }
        let said = "invalid type: text \"s3cr3t\", expected a string";
        assert_eq!(unquoted(said), "invalid type, expected a string");
    }
}
