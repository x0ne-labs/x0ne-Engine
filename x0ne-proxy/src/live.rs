//! An answer handed to the client as it comes (`stream: true`, on a key whose TD meters its
//! streams, [`crate::proxy::TdKey::streams`]).
//!
//! SECURITY: the receipt signs the whole text, so it is checked at the end: until then what is
//! handed out is decrypted and authenticated chunk by chunk, and not yet verified. The stream
//! says so in its header ([`AT_THE_END`]), and says how it ended: `finish_reason`, the receipt,
//! the counts and `[DONE]` leave only once every check passed. A check that fails ends it in an
//! `error` event, then the connection is cut, so a client that reads no `error` does not take the
//! answer for whole. A tool call leaves only once checked, as a client may act on it.

use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio::time::Instant;
use x0ne_sdk::receipt::Checked;
use x0ne_sdk::sealed_stream::{PendingStream, StreamAnswer};
use x0ne_sdk::tool_calls::{CallReader, Piece};

/// The `x0ne-proxy` header of an answer given before its receipt was checked.
pub const AT_THE_END: &str = "sealed; receipt checked at the end";

/// The gateway's head of a stream, from the request sent. Its own wait for the node's is 15 s
/// shorter, so its word on why there is none comes first.
pub const HEAD_TIMEOUT: Duration = Duration::from_mins(5);
/// A stream, from its head to its last byte: the gateway ends it 30 s sooner.
pub const STREAM_TIMEOUT: Duration = Duration::from_mins(16);
/// The longest silence within a stream, whose chunks leave the node at a fixed pace, words or
/// none: the gateway bears 45 s.
pub const SILENCE_TIMEOUT: Duration = Duration::from_mins(1);

/// Between the `error` event and the cut that follows it: a cut drops what is not sent yet.
const CUT_AFTER: Duration = Duration::from_millis(200);

/// Why an answer in progress is refused: the error's code, and its cause.
pub struct Refused {
    pub code: &'static str,
    pub cause: String,
}

impl Refused {
    fn unread(cause: impl Into<String>) -> Self {
        Self {
            code: "gateway_read",
            cause: cause.into(),
        }
    }

    pub fn unverified(why: &str) -> Self {
        Self {
            code: "answer_refused",
            cause: format!("the answer did not verify: {why}"),
        }
    }
}

/// An answer in progress: the gateway's bytes, their reader, and the text handed out.
pub struct Reading {
    from: reqwest::Response,
    /// [`STREAM_TIMEOUT`] after its head.
    ends: Instant,
    pending: PendingStream,
    /// Holds back what may be a call of a tool the client offered.
    calls: CallReader,
    given: String,
}

impl Reading {
    /// Reads `from`, whose head just came. `offered`: the names of the client's tools.
    pub fn new(from: reqwest::Response, pending: PendingStream, offered: Vec<String>) -> Self {
        Self {
            from,
            ends: Instant::now() + STREAM_TIMEOUT,
            pending,
            // The ids of the calls are given at the end, with the calls.
            calls: CallReader::new(offered, ""),
            given: String::new(),
        }
    }

    /// The next words to hand out, not verified; `None` at the end of the gateway's bytes.
    pub async fn next(&mut self) -> Result<Option<String>, Refused> {
        loop {
            let Some(bytes) = self.bytes().await? else {
                return Ok(None);
            };
            let deltas = self
                .pending
                .push(&bytes)
                .map_err(|e| Refused::unverified(&e.to_string()))?;
            let mut words = String::new();
            for delta in deltas {
                for piece in self.calls.push(delta.unverified_text()) {
                    if let Piece::Text(text) = piece {
                        words.push_str(&text);
                    }
                }
            }
            if !words.is_empty() {
                self.given.push_str(&words);
                return Ok(Some(words));
            }
        }
    }

    async fn bytes(&mut self) -> Result<Option<Bytes>, Refused> {
        let silent = Instant::now() + SILENCE_TIMEOUT;
        match tokio::time::timeout_at(silent.min(self.ends), self.from.chunk()).await {
            Ok(Ok(bytes)) => Ok(bytes),
            Ok(Err(_)) => Err(Refused::unread("the sealed answer did not arrive whole")),
            Err(_) if silent < self.ends => Err(Refused::unread(format!(
                "the gateway sent nothing of the answer for {} s",
                SILENCE_TIMEOUT.as_secs()
            ))),
            Err(_) => Err(Refused::unread(format!(
                "the answer did not end within {} s",
                STREAM_TIMEOUT.as_secs()
            ))),
        }
    }

    /// What the stream came to once every check of it passed, and the text handed out before.
    pub fn finish(
        self,
        model_digest_hex: &str,
        now: u64,
    ) -> Result<(StreamAnswer, Option<Checked>, String), Refused> {
        let (answer, checked) = self
            .pending
            .finish(model_digest_hex, now)
            .map_err(|e| Refused::unverified(&e.to_string()))?;
        Ok((answer, checked, self.given))
    }
}

/// OpenAI's stream of chunks: what every chunk of one answer repeats.
pub struct Chunks {
    pub id: Value,
    pub created: u64,
    pub model: Value,
}

fn data(chunk: &Value) -> String {
    format!("data: {chunk}\n\n")
}

impl Chunks {
    fn chunk(&self, choices: &Value) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": choices,
        })
    }

    fn delta(&self, delta: &Value) -> String {
        data(&self.chunk(&json!([{ "index": 0, "delta": delta, "finish_reason": null }])))
    }

    pub fn begin(&self) -> String {
        self.delta(&json!({ "role": "assistant", "content": "" }))
    }

    pub fn text(&self, text: &str) -> String {
        self.delta(&json!({ "content": text }))
    }

    /// The end of the verified `answer`: its tool calls, its reason, what was checked, its counts
    /// if the client asked for them.
    pub fn end(&self, answer: &Value, include_usage: bool) -> String {
        let choice = &answer["choices"][0];
        let calls = choice["message"]["tool_calls"].as_array();
        let mut out = String::new();
        for (place, call) in calls.into_iter().flatten().enumerate() {
            let mut call = call.clone();
            call["index"] = place.into();
            out.push_str(&self.delta(&json!({ "tool_calls": [call] })));
        }
        let mut last = self.chunk(&json!([{
            "index": 0,
            "delta": {},
            "finish_reason": choice["finish_reason"].as_str().unwrap_or("stop"),
        }]));
        last["x0ne"] = answer["x0ne"].clone();
        last["x0ne_proxy"] = answer["x0ne_proxy"].clone();
        out.push_str(&data(&last));
        if include_usage {
            let mut counts = self.chunk(&json!([]));
            counts["usage"] = answer["usage"].clone();
            out.push_str(&data(&counts));
        }
        out.push_str("data: [DONE]\n\n");
        out
    }
}

/// The body of an answer given as it comes: what its [`Teller`] says.
pub struct Events(mpsc::UnboundedReceiver<Result<Bytes, std::io::Error>>);

impl futures_core::Stream for Events {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

/// The other end of [`Events`]. What a slow client has not read waits here, and does not hold the
/// gateway back: at most one answer, which [`PendingStream`] bounds.
pub struct Teller(mpsc::UnboundedSender<Result<Bytes, std::io::Error>>);

pub fn events() -> (Teller, Events) {
    let (tx, rx) = mpsc::unbounded_channel();
    (Teller(tx), Events(rx))
}

impl Teller {
    /// A client that left hears nothing: [`Self::left`] says it.
    pub fn say(&self, events: String) {
        let _ = self.0.send(Ok(events.into()));
    }

    /// Resolves once the client is gone.
    pub async fn left(&self) {
        self.0.closed().await;
    }

    /// Ends the answer as one that is not whole: `error`, then the connection cut.
    pub async fn cut(self, error: &Value) {
        self.say(data(error));
        tokio::time::sleep(CUT_AFTER).await;
        let _ = self
            .0
            .send(Err(std::io::Error::other("the answer is refused")));
    }
}
