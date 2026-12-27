//! The tool calls of an answer, read in the text the model wrote once its receipt is checked: the
//! TD signs that text, not the calls. A whole call of a tool offered is a call; all the rest is
//! text, passed on in its place as it was written ([`CallReader`]).

use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{json, Value};
use zeroize::Zeroizing;

/// Calls per message, OpenAI's bound.
pub const MAX_CALLS: usize = 128;
/// Bytes of one call, between its tags.
pub const MAX_CALL_BYTES: usize = 256 * 1024;
/// Depth of a call's arguments, and of a tool's schema. serde_json's is 128.
pub const MAX_JSON_DEPTH: usize = 64;

/// One call of a tool: of the history, or read in an answer.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// The text of a JSON object, as the model wrote it.
    pub arguments: Zeroizing<String>,
}

impl ToolCall {
    /// An item of OpenAI's `tool_calls`.
    pub fn to_openai(&self) -> Value {
        json!({"id": self.id, "type": "function",
            "function": {"name": self.name, "arguments": self.arguments.as_str()}})
    }
}

/// Why an answer that ended on `ended` and holds `calls` ended, in OpenAI's words: one cut at
/// its length says so, since a call may be missing.
pub fn finish_reason<'a>(ended: &'a str, calls: &[ToolCall]) -> &'a str {
    if ended == "stop" && !calls.is_empty() {
        "tool_calls"
    } else {
        ended
    }
}

/// What a [`CallReader`] passes on, in the order of the answer.
#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    Text(Zeroizing<String>),
    Call(ToolCall),
}

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
/// An opening tag and the line feed Qwen3's template writes before it, when a text or a call
/// comes first: right before a call, that one byte is left out of the text.
const FEED_OPEN: &str = "\n<tool_call>";
/// What JSON is made of outside its strings.
const OUTSIDE_STRINGS: &[u8] = b" \t\r\n{}[]:,+-.0123456789eEtrufalsn";

/// Reads the calls of one answer as its text comes; how the text is cut changes nothing. An
/// opening tag that begins no call is text, and reading goes on right after it.
pub struct CallReader {
    names: Vec<String>,
    /// `call_` and the answer's own digits: a call's place completes its id.
    id: String,
    calls: usize,
    /// What came and is not passed on: one call at most, and the line feed before it.
    held: Zeroizing<String>,
    /// Where reading goes on in `held`.
    at: usize,
    opened: Option<Opened>,
    /// Something was passed on.
    begun: bool,
}

/// The call being read.
#[derive(Clone, Copy)]
struct Opened {
    /// Where its tag begins in [`CallReader::held`].
    tag: usize,
    in_string: bool,
    escaped: bool,
}

/// How far a call reads in the text that came.
enum Read {
    Unfinished,
    /// Its closing tag begins there.
    Closed(usize),
    NoCall,
}

impl CallReader {
    /// `names`: the tools offered. `answer_id`: the answer's `chatcmpl-` id.
    pub fn new(names: Vec<String>, answer_id: &str) -> Self {
        let digits = answer_id.strip_prefix("chatcmpl-").unwrap_or(answer_id);
        Self {
            names,
            id: format!("call_{digits}"),
            calls: 0,
            held: Zeroizing::default(),
            at: 0,
            opened: None,
            begun: false,
        }
    }

    /// The next text of the answer. A text passes on unless it may still be a call, a call once
    /// it is whole; neither is taken back.
    #[must_use]
    pub fn push(&mut self, text: &str) -> Vec<Piece> {
        append(&mut self.held, text);
        let mut out = Vec::new();
        // `held` is passed on up to `passed`; when the loop ends, up to `keep`.
        let mut passed = 0;
        let keep = loop {
            let Some(opened) = self.opened else {
                if self.names.is_empty() || self.calls == MAX_CALLS {
                    break self.held.len();
                }
                let Some(i) = self.held[self.at..].find(OPEN) else {
                    break self.held.len() - may_open(&self.held);
                };
                let tag = self.at + i;
                self.at = tag + OPEN.len();
                self.opened = Some(Opened {
                    tag,
                    in_string: false,
                    escaped: false,
                });
                continue;
            };
            let feed = self.held[passed..opened.tag].ends_with('\n');
            let before = opened.tag - usize::from(feed);
            let body = opened.tag + OPEN.len();
            let call = match self.read_on(opened) {
                Read::Unfinished => break before,
                Read::Closed(end) => self.call(&self.held[body..end]).map(|call| (call, end)),
                Read::NoCall => None,
            };
            self.opened = None;
            self.at = body;
            if let Some((call, end)) = call {
                // The line feed that begins the answer is the model's.
                let first = before == 0 && !self.begun;
                self.pass(passed..if first { opened.tag } else { before }, &mut out);
                out.push(Piece::Call(call));
                self.calls += 1;
                self.begun = true;
                self.at = end + CLOSE.len();
                passed = self.at;
            }
        };
        self.pass(passed..keep, &mut out);
        self.held.drain(..keep);
        self.at = self.at.saturating_sub(keep);
        if let Some(opened) = &mut self.opened {
            opened.tag -= keep;
        }
        out
    }

    /// The end of the answer: the text still held, of a call not closed. No whole call is in it:
    /// its first quote would end the string it is in, and its `name` fail the call around.
    #[must_use]
    pub fn finish(self) -> Zeroizing<String> {
        self.held
    }

    fn pass(&mut self, range: std::ops::Range<usize>, out: &mut Vec<Piece>) {
        if !range.is_empty() {
            out.push(Piece::Text(Zeroizing::new(self.held[range].to_string())));
            self.begun = true;
        }
    }

    /// Reads the call `opened` on from `at`. SECURITY: a failed call is read again from after its
    /// tag, yet no byte by three calls: a quote ends the string of one where it begins the
    /// other's, and the escape that would keep both open fails the second.
    fn read_on(&mut self, mut opened: Opened) -> Read {
        let body = opened.tag + OPEN.len();
        while let Some(&b) = self.held.as_bytes().get(self.at) {
            // JSON holds no `<` outside a string; a tag inside one is the string's.
            if b == b'<' && !opened.in_string {
                let rest = &self.held[self.at..];
                if rest.starts_with(CLOSE) {
                    return Read::Closed(self.at);
                }
                if !CLOSE.starts_with(rest) {
                    return Read::NoCall;
                }
                break;
            }
            if self.at - body == MAX_CALL_BYTES {
                return Read::NoCall;
            }
            match b {
                // JSON escapes these: a string left open ends here.
                0..=0x1f if opened.in_string => return Read::NoCall,
                _ if opened.escaped => opened.escaped = false,
                b'"' => opened.in_string = !opened.in_string,
                b'\\' if opened.in_string => opened.escaped = true,
                _ if opened.in_string || OUTSIDE_STRINGS.contains(&b) => {}
                _ => return Read::NoCall,
            }
            self.at += 1;
        }
        self.opened = Some(opened);
        Read::Unfinished
    }

    /// The call written in `body`, of a tool offered.
    fn call(&self, body: &str) -> Option<ToolCall> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Written<'a> {
            name: String,
            #[serde(borrow)]
            arguments: &'a RawValue,
        }
        // serde reads a struct from an array as well.
        if !body.trim_start().starts_with('{') {
            return None;
        }
        let call: Written<'_> = serde_json::from_str(body).ok()?;
        let arguments = call.arguments.get();
        check_arguments(arguments).ok()?;
        self.names.contains(&call.name).then(|| ToolCall {
            id: format!("{}{:02}", self.id, self.calls),
            name: call.name,
            arguments: Zeroizing::new(arguments.to_string()),
        })
    }
}

/// How many bytes at the end of `text` may begin a call, the line feed before it included.
fn may_open(text: &str) -> usize {
    let begun = |tag: &str| (1..tag.len()).rev().find(|&n| text.ends_with(&tag[..n]));
    begun(FEED_OPEN).or_else(|| begun(OPEN)).unwrap_or(0)
}

/// Appends `text` to `to`. The allocation it outgrows is wiped before it is freed.
fn append(to: &mut Zeroizing<String>, text: &str) {
    let len = to.len() + text.len();
    if len > to.capacity() {
        let mut larger = Zeroizing::new(String::with_capacity(len.max(2 * to.capacity())));
        larger.push_str(to);
        *to = larger;
    }
    to.push_str(text);
}

/// A whole answer: OpenAI's `content` and `tool_calls`.
#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    /// The texts around the calls, joined. `None` when calls are all there is.
    pub content: Option<Zeroizing<String>>,
    pub calls: Vec<ToolCall>,
}

impl Answer {
    /// OpenAI's message of the assistant: `tool_calls` only when there are.
    pub fn message(&self) -> Value {
        let mut message = json!({"role": "assistant",
            "content": self.content.as_ref().map(|c| c.as_str())});
        if !self.calls.is_empty() {
            message["tool_calls"] = self.calls.iter().map(ToolCall::to_openai).collect();
        }
        message
    }
}

/// Reads the whole answer `text` as a [`CallReader`] reads its parts.
pub fn read_answer(text: &str, names: Vec<String>, answer_id: &str) -> Answer {
    let mut reader = CallReader::new(names, answer_id);
    let (mut content, mut calls) = (Zeroizing::default(), Vec::new());
    for piece in reader.push(text) {
        match piece {
            Piece::Text(t) => append(&mut content, &t),
            Piece::Call(c) => calls.push(c),
        }
    }
    append(&mut content, &reader.finish());
    let content = (calls.is_empty() || !content.is_empty()).then_some(content);
    Answer { content, calls }
}

/// Why the arguments of a call are refused. A fixed sentence: an error may reach a log.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CallError {
    #[error("the arguments of a tool call are not a JSON object")]
    NotAnObject,
    #[error("the arguments of a tool call are nested too deep")]
    TooDeep,
    #[error("the arguments of a tool call are too long")]
    TooLong,
}

/// Holds the arguments of a call, read in an answer or in the history, to one rule: a JSON
/// object within the bounds, kept as written.
pub fn check_arguments(text: &str) -> Result<(), CallError> {
    if text.len() > MAX_CALL_BYTES {
        return Err(CallError::TooLong);
    }
    // Raw, serde_json checks the syntax and does not recurse.
    let raw: &RawValue = serde_json::from_str(text).map_err(|_| CallError::NotAnObject)?;
    if !raw.get().starts_with('{') {
        return Err(CallError::NotAnObject);
    }
    if depth(raw.get()) > MAX_JSON_DEPTH {
        return Err(CallError::TooDeep);
    }
    Ok(())
}

/// How deep the arrays and objects of `json`, which is valid, nest.
fn depth(json: &str) -> usize {
    let (mut now, mut deepest) = (0_usize, 0);
    let (mut in_string, mut escaped) = (false, false);
    for b in json.bytes() {
        match b {
            _ if escaped => escaped = false,
            b'\\' => escaped = true,
            b'"' => in_string = !in_string,
            b'{' | b'[' if !in_string => {
                now += 1;
                deepest = deepest.max(now);
            }
            b'}' | b']' if !in_string => now = now.saturating_sub(1),
            _ => {}
        }
    }
    deepest
}
