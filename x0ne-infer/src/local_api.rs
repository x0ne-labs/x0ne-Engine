//! I6 — the local OpenAI endpoint the relay opens once the TD is verified.
//!
//! Loopback only, bearer from a 0600 file, `Host` pinned, every request of
//! the `/v1` route validated here with the server's own rules before anything
//! leaves the machine. A whole answer is returned once its receipt verifies. A stream
//! passes its text on as it comes; its final chunk, usage and `[DONE]` go out
//! once the receipt, the usage and the clean end of the TD's body all check,
//! and an error event takes their place otherwise. Either ends the body clean.
//!
//! The SDK's sealed path rides on the same endpoint (`/v2/e2e/key`,
//! `/v2/e2e/chat`, `/v2/e2e/collateral`, behind the same guard): the relay
//! carries a key document it does not verify and a question and an answer
//! sealed to the TD's key, which it cannot open. What it sees of them: the
//! sizes, which the SDK pads to buckets; the timing; the caller's requests
//! and the TD's statuses. The model is the session's, named by the caller.
//!
//! With `--owner-key-from-client` the model owner's own release rides on it
//! too (`GET /v2/model-key/recipient`, `POST /v2/model-key`, behind the same
//! guard): the owner's wrapped key, at most `model_key::MAX_BODY_BYTES`, and
//! the TD's recipient document, at most
//! `remote_verify::MAX_CARRIED_ANSWER_BYTES`, carried as they came on a
//! checked connection. No byte of either body goes to a log, an event or an
//! error text. Without that mode both routes answer 404. In that mode the
//! endpoint opens before the TD has the key, so that the SDK can send it,
//! and the TD's limits are known once it is ready
//! ([`Session::limits`](crate::local_api::Session::limits)).
//!
//! No log macro in this file: it handles the text of the answer.

use crate::attest_v2::Document;
use crate::json_schema::MAX_SCHEMA_BYTES;
use crate::openai::error::ApiError;
use crate::receipt::{self, CommitmentKind, CommitmentOpening, InferenceReceipt};
use crate::remote_verify::{
    ChatStream, FrameSource, Halt, HandOver, Report, SealedStream, Stopped, TdAnswer, TdClient,
    TdError, CHAT_TIMEOUT,
};
use crate::sse::{Chunks, Data, SseReader};
use axum::body::Body;
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use hyper::body::{Bytes, Frame};
use serde_json::{json, Value};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::sync::{mpsc, watch};
use tokio::time::Instant;
use x0ne_sdk::attest::E2eStream;
use x0ne_sdk::tool_calls::{finish_reason, read_answer, CallReader, Piece, ToolCall};

pub const DEFAULT_LISTEN: &str = "127.0.0.1:8478";
pub const KEY_FILE_NAME: &str = "local.key";
pub const SUBDIR: &str = "x0ne-engine";
/// New requests are refused this long before `expires_at_unix`.
pub const EXPIRY_GUARD_SECS: u64 = 60;
/// A request that waits for one of the TD's turns reads the session's clock
/// again this often (`in_turn`, `LocalState::expiry_near`): its wait ends
/// within this of the instant that clock comes within
/// [`EXPIRY_GUARD_SECS`] of the session's expiry, wherever a correction of
/// the clock puts that instant. Twice a second: a correction is followed
/// within the second, a look that comes late included.
pub const EXPIRY_LOOK_EVERY: Duration = Duration::from_millis(500);
/// No byte from the TD for this long cuts a stream: the TD writes every 100 ms.
pub const FRAME_SILENCE: Duration = Duration::from_secs(30);
/// No event for this long cuts it too: padding alone keeps nothing open.
pub const CONTENT_SILENCE: Duration = Duration::from_secs(120);
/// The local client took nothing for this long: its stream is abandoned
/// (`forward`, `deliver`), and its connection, which has taken no byte of
/// an answer for as long, is dropped with that answer, whose lane of the
/// TD is then free (`server::StalledWrites`, `Turn::holds`).
pub const WRITE_STALL: Duration = Duration::from_secs(30);
/// [`LocalServer::stop`] waits this long for open connections, then drops them.
pub const STOP_WAIT: Duration = Duration::from_secs(5);
/// A client that leaves after this long without a byte from the TD, ten
/// frames missed at 100 ms, leaves a frozen stream: a cut, not a departure.
pub const FROZEN: Duration = Duration::from_secs(1);
/// A TD's body ends at once after its error event; past this, its
/// connection is closed rather than kept for the next request.
pub const ERROR_END: Duration = Duration::from_secs(1);
/// Items queued for the local client before the relay waits on it.
const CLIENT_QUEUE: usize = 4;
/// A request the TD answered busy (503, `code: "busy"`) is sent again this
/// long after, in its turn (`in_turn`); one whose body is larger than
/// [`TD_BUSY_LARGE_BODY`] waits longer after each busy answer (`BusyPace`).
pub const TD_BUSY_RETRY_EVERY: Duration = Duration::from_millis(100);
/// A request whose body is larger than this, answered busy, is sent again
/// after waits that double from [`TD_BUSY_RETRY_EVERY`] up to
/// [`TD_BUSY_RETRY_AT_MOST`] (`BusyPace`): each send takes the whole body
/// over the user's uplink again.
pub const TD_BUSY_LARGE_BODY: usize = 64 * 1024;
/// The longest wait between two sends of a large request the TD answers busy.
pub const TD_BUSY_RETRY_AT_MOST: Duration = Duration::from_secs(1);
/// The wait after the TD's quote limits refused a new connection for a
/// request, when the refusal names no `Retry-After`
/// (`remote_verify::quote_wait`).
pub const TD_QUOTE_WAIT: Duration = Duration::from_secs(1);
/// How long a request waits at the relay, from its arrival, for its turn
/// and through a busy TD's answers, before its caller gets the busy 503
/// ([`LocalState::busy_wait_at_most`]). A sealed request waits
/// [`SEALED_BUSY_WAIT_AT_MOST`].
pub const TD_BUSY_WAIT_AT_MOST: Duration = Duration::from_secs(120);
/// The same wait for a sealed request (`/v2/e2e/chat`): half the TD's replay
/// window ([`x0ne_sdk::e2e::DEFAULT_WINDOW_SECS`]), counted from the
/// request's arrival at the relay, which is after the caller sealed it. The
/// TD refuses a request sealed more than the window before its clock, with
/// the opaque 400 of a request that does not open; the other half of the
/// window is left for the caller's clock behind the TD's and the way to it
/// ([`LocalState::sealed_busy_wait_at_most`]).
pub const SEALED_BUSY_WAIT_AT_MOST: Duration =
    Duration::from_secs(x0ne_sdk::e2e::DEFAULT_WINDOW_SECS / 2);
const _: () = assert!(
    x0ne_sdk::e2e::DEFAULT_WINDOW_SECS >= SEALED_BUSY_WAIT_AT_MOST.as_secs() + 30,
    "a sealed request's wait leaves at least 30 s of the TD's replay window"
);

/// The verified session the endpoint fronts.
pub struct Session {
    pub client: TdClient,
    pub document: Arc<Document>,
    pub report: Report,
    pub provider: String,
    pub machine_type: String,
    pub expires_at_unix: u64,
    pub started_at_unix: u64,
    /// What the TD's `/v2/ready` said once ready. Set when the session is
    /// built after the TD is ready; with `--owner-key-from-client` the
    /// endpoint opens before, and the relay sets it once the TD is ready.
    pub limits: std::sync::OnceLock<Limits>,
    /// `--owner-key-from-client`: the model owner's SDK sends the key, and the
    /// model-key routes are carried to the TD; false: they answer 404.
    pub owner_key_from_client: bool,
    /// The SDK's sealed path, carried; None: its routes answer 404.
    pub e2e: Option<E2eCarrier>,
}

impl Session {
    /// The TD's limits; none known before it said ready.
    pub fn limits(&self) -> &Limits {
        self.limits.get().unwrap_or(&NO_LIMITS)
    }

    /// [`crate::harmony::is_gpt_oss_model`], of the verified report.
    fn is_gpt_oss(&self) -> bool {
        crate::harmony::is_gpt_oss_model(&self.report.model_name, &self.report.model_digest_hex)
    }
}

/// What the TD's `/v2/ready` said of the model it loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// The TD's context bound; None from a TD before 0.2.0-beta.6.
    pub context_tokens: Option<u64>,
    /// The TD's ceiling on one answer; None from a TD built before 2026-12-09.
    pub max_completion_tokens: Option<u64>,
    /// /v2/ready says the TD streams; false, a stream is answered whole and emulated here.
    pub streaming: bool,
    /// The TD's prefill chunk at the full context, and by prompt length.
    pub prefill_chunk: Option<u64>,
    pub prefill_chunks: Option<Vec<(u64, u64)>>,
    /// The answers the TD computes at once, as its `/v2/ready` says: the
    /// slots of its batch; `None` from an older TD, which computes one.
    pub lanes: Option<u32>,
}

/// [`Session::limits`] before the TD said ready.
static NO_LIMITS: Limits = Limits {
    context_tokens: None,
    max_completion_tokens: None,
    streaming: false,
    prefill_chunk: None,
    prefill_chunks: None,
    lanes: None,
};

/// The most turns the relay gives a TD at once, whatever its lanes say:
/// 32. The relay's places follow its lanes ([`line_places`], 160 for 32)
/// and what it holds follows its places, `P × (L + 33 KiB)` and one decode
/// (docs/limitations.md): 326 MiB of chat bodies and 646 MiB of sealed
/// ones at 32 lanes, whatever a TD's `/v2/ready` names. A TD that names
/// more gets 32, and the relay says so once, as it starts serving
/// ([`lanes_beyond`]). The batches served on 2026-12-13 name 16 at most.
pub const MAX_TD_LANES: usize = 32;

/// The requests that may wait at the relay for each lane of the TD
/// ([`waiters_at_most`]).
pub const WAITERS_PER_LANE: usize = 4;
/// The fewest requests that may wait at the relay, whatever the lanes
/// ([`waiters_at_most`]).
pub const WAITERS_AT_LEAST: usize = 64;

/// How many requests may wait at the relay for one of the TD's `lanes`
/// (`in_turn`): [`WAITERS_PER_LANE`] a lane, [`WAITERS_AT_LEAST`] at
/// least. One more is told busy at once (`busy_in_line`). The line had
/// no end until 2026-12-11: each waiter holds its whole body for up to
/// [`TD_BUSY_WAIT_AT_MOST`], and a caller who kept sending filled the
/// relay's memory.
///
/// Four a lane, from the batch measured on an RTX 5090 on 2026-12-11 (16
/// lanes, 16 callers, prompts of 3604 tokens and answers of 256, ten
/// minutes): 488 answers, so one answer a lane every 19.7 s. The fourth
/// row of waiters is then served about 79 s after it came, inside the
/// 120 s a request waits; a sixth row, at about 118 s, would be told busy
/// at the end of its wait, having held its body all that time for nothing.
///
/// 64 at least, which is four a lane from 16 lanes up: a TD of one lane,
/// every TD served on that day, answers short requests about every 3 s,
/// and the relay served 41 and 37 of 48 callers at once within their wait
/// (the same GPU, one lane, 47 waiters). Four waiters would have told 43
/// of them busy at once.
///
/// The line also bounds what the relay holds: a request takes its place at
/// its head, before a byte of its body is read, and holds at most its
/// route's body and the bytes of [`ChatBody`] and [`ChatAsks`] through all
/// its waits (docs/limitations.md, "What a local caller can still hold at
/// the relay").
pub fn waiters_at_most(lanes: usize) -> usize {
    lanes.saturating_mul(WAITERS_PER_LANE).max(WAITERS_AT_LEAST)
}

/// The requests the relay holds at once at a relay whose TD names `lanes`,
/// from their head to their end: the places of `LocalState::td_line`.
pub fn line_places(lanes: usize) -> usize {
    lanes.saturating_add(waiters_at_most(lanes))
}

/// How long a chat request has, from its head, to send its whole body to
/// the relay (`receiving`): the TD's own bound (`server::BODY_TIMEOUT`,
/// 30 s), so the relay waits no longer for a body than the TD would. The
/// largest body of these routes, a chunked sealed request of about 4 MiB,
/// comes whole in 30 s at 1.1 Mbit/s, and the endpoint is the loopback.
/// What counts is when the relay reads the body's end: a body whose last
/// bytes have come, but which the relay finds not whole at that instant or
/// later, is cut.
pub const BODY_WITHIN: Duration = crate::server::BODY_TIMEOUT;

/// The largest body of `/v1/chat/completions`, 2 MiB: the limit axum gives
/// a route, which the relay applies itself as it reads a body ([`whole`]);
/// what the relay holds is stated from it.
pub const MAX_CHAT_REQUEST: usize = 2 * 1024 * 1024;

/// The chat bodies the relay decodes at once, at most: one ([`Decoding`]).
/// A chat body is decoded once, as its request is checked, under the
/// relay's one turn to decode, in a step that waits for nothing; the
/// request waits for that turn in its place in the line, within its own
/// wait (`chat`). What the step holds, the decoded form of one body, is
/// [`DECODED_AT_MOST`] at most.
///
/// One, not one for each lane of the TD: a TD may name [`MAX_TD_LANES`]
/// lanes. One at a time costs a request the time the bodies before it take
/// to decode: about 30 microseconds for the 22 kB body of a 3 604-token
/// prompt, about 150 ms for the densest 2 MiB (`tests/relay_body_memory.rs`,
/// its debug build, on the machine it ran on on 2026-12-12), against the
/// seconds an answer takes.
pub const DECODED_AT_ONCE: usize = 1;

/// The most the decoded form of one chat body may take, 64 MiB: what the
/// relay's JSON decoding (`serde_json::Value`) allocates for it, counted
/// before it is built ([`charge`]), the body refused (413) past it. The
/// densest body the server's rules accept, 2 MiB of messages
/// `{"role":"","content":""}`, is counted 29.6 times its bytes, 59.1 MiB.
/// Until 2026-12-13 a body was decoded whole before it was judged, whatever
/// its shape: a first `messages` of 300 000 objects `{"":0}`, replaced by
/// a second, took 194.6 MiB, and the relay then took the request.
pub const DECODED_AT_MOST: usize = 64 * 1024 * 1024;

/// The turns the relay gives the TD of `limits` at once: its lanes, 1
/// for a TD that names none (one built before its batch) or before it is
/// ready, [`MAX_TD_LANES`] at most.
pub fn td_lanes(limits: &Limits) -> usize {
    limits
        .lanes
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(1)
        .clamp(1, MAX_TD_LANES)
}

/// What the relay says, once, of a TD that names more lanes than it gives
/// ([`MAX_TD_LANES`]); nothing of one that names as many or fewer.
pub fn lanes_beyond(limits: &Limits) -> Option<String> {
    let named = limits.lanes?;
    let beyond = usize::try_from(named).ok().is_none_or(|n| n > MAX_TD_LANES);
    beyond.then(|| {
        format!("the TD names {named} lanes; the relay gives it {MAX_TD_LANES} at once, its most")
    })
}

/// What the relay needs to carry an SDK's sealed path: where Intel's and
/// Google's signed collateral comes from, the last one fetched, and the
/// cadence of the session's sealed streams, which bounds their bytes.
pub struct E2eCarrier {
    pub http: reqwest::Client,
    pub sources: crate::remote_verify::CollateralSources,
    /// The session config's `e2e_stream`, as the TD and the SDK read it.
    pub cadence: E2eStream,
    /// The collateral fetched last, and when: what a fetch kept
    /// ([`Self::keep`]) and what every request reads first
    /// ([`Self::kept`]), under a lock held for that one step and never
    /// across a wait. Reading it waits for no fetch, and for nothing a
    /// stop ends.
    collateral: std::sync::Mutex<Option<(u64, Arc<Value>)>>,
    /// One fetch at a time ([`Self::fetched_by`]): held by the request
    /// that fetches, from before its second look at what is kept until it
    /// has kept what it fetched. It guards no value. Until 2026-12-15 one
    /// lock did both: a request that found it taken could not read a
    /// collateral that was there.
    fetching: tokio::sync::Mutex<()>,
}

impl E2eCarrier {
    pub fn new(
        http: reqwest::Client,
        sources: crate::remote_verify::CollateralSources,
        cadence: E2eStream,
    ) -> Self {
        Self {
            http,
            sources,
            cadence,
            collateral: std::sync::Mutex::new(None),
            fetching: tokio::sync::Mutex::new(()),
        }
    }

    /// The collateral kept, while it is still good at `now`: fetched less
    /// than [`E2E_COLLATERAL_REUSE_SECS`] before. It waits for nothing.
    fn kept(&self, now: u64) -> Option<Arc<Value>> {
        let kept = self.collateral.lock().unwrap_or_else(|e| e.into_inner());
        kept.as_ref()
            .filter(|(at, _)| now.saturating_sub(*at) < E2E_COLLATERAL_REUSE_SECS)
            .map(|(_, collateral)| collateral.clone())
    }

    /// Keeps `collateral` as fetched at `at`: what [`Self::kept`] gives
    /// from here on.
    fn keep(&self, at: u64, collateral: Value) -> Arc<Value> {
        let collateral = Arc::new(collateral);
        *self.collateral.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, collateral.clone()));
        collateral
    }

    /// The collateral for a request that found none still good at `now`:
    /// it waits for the request that fetches before it, looks again at
    /// what is kept, and only then `fetch`es, and keeps what it got for
    /// the requests behind it. One fetch at a time. A fetch that fails, or
    /// that is dropped before its end, keeps nothing.
    async fn fetched_by<E>(
        &self,
        now: u64,
        fetch: impl Future<Output = Result<Value, E>>,
    ) -> Result<Arc<Value>, E> {
        let _one_at_a_time = self.fetching.lock().await;
        if let Some(kept) = self.kept(now) {
            return Ok(kept);
        }
        Ok(self.keep(now, fetch.await?))
    }
}

// ── The sealed stream, carried frame by frame ────────────────────────────────

/// The `code` of a sealed stream the relay cut, in `/x0ne/v1/status`
/// (`sealed_streams.cut`): the TD wrote more bytes than the session's
/// cadence allows (the session stops, 65).
pub const SEALED_STREAM_TOO_LARGE: &str = "sealed_stream_too_large";
/// No frame for [`FRAME_SILENCE`] from a TD that writes every tick: lost.
pub const SEALED_STREAM_SILENT: &str = "sealed_stream_silent";
/// Still open [`CHAT_TIMEOUT`] after its request: lost.
pub const SEALED_STREAM_TOO_LONG: &str = "sealed_stream_too_long";
/// The local client left, or took nothing for [`WRITE_STALL`].
pub const SEALED_STREAM_CLIENT_GONE: &str = "sealed_stream_client_gone";
/// The TD's body broke short of its clean end: lost.
pub const SEALED_STREAM_TD_BROKE: &str = "sealed_stream_td_broke";
/// A sealed request over the SDK's largest, refused before the TD (413).
pub const SEALED_REQUEST_TOO_LARGE: &str = "sealed_request_too_large";

/// How a sealed stream ended short of its clean end.
enum SealedExit {
    /// Bytes read when the cadence's bound was passed.
    TooLarge(usize),
    Silent,
    TooLong,
    ClientGone,
    TdBroke,
    Stopped,
}

impl SealedExit {
    fn code(&self) -> &'static str {
        match self {
            SealedExit::TooLarge(_) => SEALED_STREAM_TOO_LARGE,
            SealedExit::Silent => SEALED_STREAM_SILENT,
            SealedExit::TooLong => SEALED_STREAM_TOO_LONG,
            SealedExit::ClientGone => SEALED_STREAM_CLIENT_GONE,
            SealedExit::TdBroke => SEALED_STREAM_TD_BROKE,
            SealedExit::Stopped => "session_stopped",
        }
    }
}

/// The session's sealed streams: carried to their clean end, or cut and why.
#[derive(Default)]
pub struct SealedCounts {
    carried: std::sync::atomic::AtomicU64,
    cuts: std::sync::Mutex<std::collections::BTreeMap<&'static str, u64>>,
    last_cut: std::sync::Mutex<Option<(&'static str, u64)>>,
}

impl SealedCounts {
    fn carried(&self) {
        self.carried.fetch_add(1, Ordering::SeqCst);
    }

    fn cut(&self, code: &'static str, at_unix: u64) {
        *self
            .cuts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(code)
            .or_insert(0) += 1;
        *self.last_cut.lock().unwrap_or_else(|e| e.into_inner()) = Some((code, at_unix));
    }

    /// `sealed_streams` in `/x0ne/v1/status`.
    fn json(&self) -> Value {
        let cuts: serde_json::Map<String, Value> = self
            .cuts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(code, n)| ((*code).to_string(), json!(n)))
            .collect();
        let last = *self.last_cut.lock().unwrap_or_else(|e| e.into_inner());
        json!({
            "carried": self.carried.load(Ordering::SeqCst),
            "cut": cuts,
            "last_cut": last.map(|(code, at_unix)| json!({ "code": code, "at_unix": at_unix })),
        })
    }
}

/// A collateral fetched for an SDK is served again for this long. Intel
/// issues it about hourly; the SDK refuses one older than a day.
pub const E2E_COLLATERAL_REUSE_SECS: u64 = 600;

pub struct LocalState {
    pub session: Session,
    bearer_hex: zeroize::Zeroizing<String>,
    /// Set by [`start`] once bound: `--listen 127.0.0.1:0` is legal.
    port: AtomicU16,
    /// The session's end, and its loss, are the TD client's
    /// (`TdClient::halt`): one value that every hand-out to the TD reads.
    fatal: watch::Sender<Option<(i32, String)>>,
    clock: Arc<dyn Fn() -> u64 + Send + Sync>,
    /// The TCB disclosure of the last receipt that verified: what the TD's
    /// standing said about the platform's patch level at its last answer.
    last_receipt_tcb: std::sync::Mutex<Option<crate::tcb_disclosure::TcbDisclosure>>,
    /// The sealed streams carried and cut, for `/x0ne/v1/status`.
    pub sealed: SealedCounts,
    /// `--owner-key-from-client`: the owner's key on its way to the TD, and
    /// whether the TD took it ([`Self::owner_release`]).
    owner_release: watch::Sender<OwnerRelease>,
    /// The TD's turns, its lanes: a fair semaphore, so the chat requests go
    /// to the TD in the order they asked for one, each holding it from
    /// before it is sent until its local body ends ([`in_turn`]). One until
    /// the TD names its lanes, then widened once ([`td_lanes`],
    /// [`widen_turns`]).
    td_turn: Arc<tokio::sync::Semaphore>,
    /// The places of the relay: one for each chat request it holds, from
    /// its head, before a byte of its body is read, to the end of its local
    /// body, as many as the lanes and the waiters they allow
    /// ([`line_places`], [`waiters_at_most`]). A request takes its place
    /// without waiting; with none left it is told busy at once, its body
    /// unread ([`LocalState::admit`], [`receiving`]). Every wait of a
    /// request is in its place.
    td_line: Arc<tokio::sync::Semaphore>,
    /// The one turn to decode a chat body ([`Decoding`], [`ChatBody::read`]).
    decoding: Decoding,
    /// The TD's lanes were given to `td_turn` and `td_line`.
    turns_widened: AtomicBool,
    /// How long a request waits at the relay, from its arrival, for its
    /// turn and through a busy TD's answers, before its caller gets the
    /// busy 503: [`TD_BUSY_WAIT_AT_MOST`], shorter in tests.
    pub busy_wait_at_most: Duration,
    /// The same for a sealed request: [`SEALED_BUSY_WAIT_AT_MOST`], shorter
    /// in tests.
    pub sealed_busy_wait_at_most: Duration,
}

/// The posts of the model owner's key this endpoint carried
/// (`--owner-key-from-client`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OwnerRelease {
    /// Posts admitted and not ended: each one is counted from its
    /// admission, before any other check, until its handler returns,
    /// whatever its answer, or is dropped.
    pub in_flight: usize,
    /// The TD answered one 202: it took the key.
    pub taken: bool,
    /// The relay closed admissions at the session's expiry
    /// ([`LocalState::close_owner_release`]): no post is admitted any more,
    /// and the relay waits for the ones counted only.
    pub closed: bool,
}

/// One post of the owner's key, counted in flight until it ends, answered
/// or dropped.
struct ReleaseInFlight<'a>(&'a watch::Sender<OwnerRelease>);

impl Drop for ReleaseInFlight<'_> {
    fn drop(&mut self) {
        self.0
            .send_modify(|r| r.in_flight = r.in_flight.saturating_sub(1));
    }
}

impl LocalState {
    /// `busy_wait_at_most`: [`Self::busy_wait_at_most`];
    /// `sealed_busy_wait_at_most`: [`Self::sealed_busy_wait_at_most`].
    pub fn new(
        session: Session,
        bearer: &[u8; 32],
        clock: Arc<dyn Fn() -> u64 + Send + Sync>,
        busy_wait_at_most: Duration,
        sealed_busy_wait_at_most: Duration,
    ) -> (Arc<Self>, watch::Receiver<Option<(i32, String)>>) {
        let (fatal, rx) = watch::channel(None);
        let state = Arc::new(Self {
            session,
            bearer_hex: zeroize::Zeroizing::new(crate::cloud_config::hex(bearer)),
            port: AtomicU16::new(0),
            fatal,
            clock,
            last_receipt_tcb: std::sync::Mutex::new(None),
            sealed: SealedCounts::default(),
            owner_release: watch::channel(OwnerRelease::default()).0,
            td_turn: Arc::new(tokio::sync::Semaphore::new(1)),
            td_line: Arc::new(tokio::sync::Semaphore::new(line_places(1))),
            decoding: Decoding::new(),
            turns_widened: AtomicBool::new(false),
            busy_wait_at_most,
            sealed_busy_wait_at_most,
        });
        // A session built once its TD was ready has its lanes from here.
        widen_turns(&state);
        (state, rx)
    }

    /// The TD said ready, and what its `/v2/ready` said: its limits are the
    /// session's from here, and its lanes widen the relay's turns and its
    /// line in this step (`widen_turns`), which wakes the requests that
    /// wait for a turn. Until 2026-12-13 only the next request to take a
    /// place widened them: with `--owner-key-from-client`, requests that
    /// had their places before the TD was ready went one at a time through
    /// a TD that had named several lanes, and those behind were told busy.
    pub fn td_ready(&self, limits: Limits) {
        let _ = self.session.limits.set(limits);
        widen_turns(self);
    }

    /// The requests in their turn or waiting for one: the places of the
    /// line taken ([`Self::td_line`]).
    #[cfg(test)]
    fn in_line(&self) -> usize {
        let lanes = if self.turns_widened.load(Ordering::SeqCst) {
            td_lanes(self.session.limits())
        } else {
            1
        };
        line_places(lanes) - self.td_line.available_permits()
    }

    /// A place for one more request ([`Self::td_line`]), taken without
    /// waiting: none when the line is full. The TD's lanes widened the
    /// line when it named them ([`Self::td_ready`], [`Self::new`]).
    fn admit(&self) -> Option<Place> {
        let place = self.td_line.clone().try_acquire_owned().ok()?;
        Some(Place(Arc::new(place)))
    }

    /// The owner's key posts as they go and come back: the relay follows
    /// the TD's load once one was taken.
    pub fn owner_release(&self) -> watch::Receiver<OwnerRelease> {
        self.owner_release.subscribe()
    }

    /// The relay's close of the owner's key posts, the session's expiry
    /// reached: admissions close, whatever is in flight or taken, in
    /// one step under the lock each admission takes (`admit_owner_post`),
    /// whatever the clocks say. Returns the posts as that step left them:
    /// the ones admitted before it, still counted until each one ends, and
    /// whether the key was taken. Receivers see the first close only.
    pub fn close_owner_release(&self) -> OwnerRelease {
        let mut at = OwnerRelease::default();
        self.owner_release.send_if_modified(|r| {
            let first = !std::mem::replace(&mut r.closed, true);
            at = *r;
            first
        });
        at
    }

    /// One post of the owner's key, counted in flight under the lock that
    /// [`Self::close_owner_release`] takes, before any other check; counted
    /// back when the guard drops. None once the relay closed admissions.
    fn admit_owner_post(&self) -> Option<ReleaseInFlight<'_>> {
        self.owner_release
            .send_if_modified(|r| {
                if r.closed {
                    return false;
                }
                r.in_flight += 1;
                true
            })
            .then(|| ReleaseInFlight(&self.owner_release))
    }

    /// The TD is lost: nothing more is handed to it; streams in flight go
    /// on ([`TdClient::lose`]).
    pub fn mark_lost(&self) {
        self.session.client.lose();
    }

    /// SECURITY (invariant 9): the TD said its model left
    /// service: lost, as [`Self::mark_lost`], and every request the relay
    /// has not handed to it is from then on answered as one its caller may
    /// send to another node (`td_left_service`,
    /// [`TdClient::lose_out_of_service`]).
    pub fn mark_out_of_service(&self) {
        self.session.client.lose_out_of_service();
    }

    /// Whether the session takes no new request for its expiry
    /// ([`not_serving`]: within [`EXPIRY_GUARD_SECS`] of it), as its clock
    /// reads now. That clock is the host's and can be set forward or back:
    /// it is read at each call, and a reading is never kept as an instant
    /// of the clock the waits run on. Until 2026-12-15 the wait for one of
    /// the TD's turns turned one reading into such an instant as it began
    /// ([`in_turn`]), and followed no correction made after.
    fn expiry_near(&self) -> bool {
        (self.clock)() + EXPIRY_GUARD_SECS >= self.session.expires_at_unix
    }

    fn lost(&self) -> bool {
        self.session.client.halt().lost
    }

    pub fn is_stopping(&self) -> bool {
        self.session.client.halt().stopped.is_some()
    }

    /// Every stream in flight ends with `session_stopped`; nothing more is
    /// handed to the TD and every connection to it is closed
    /// ([`TdClient::stop_with`]); new requests are refused.
    pub fn stop_streams(&self) {
        self.session.client.stop_with(Stopped::Operator);
    }

    fn fail(&self, code: i32, reason: String) {
        self.session.client.stop_with(Stopped::Failed {
            code,
            why: reason.clone(),
        });
        let _ = self.fatal.send(Some((code, reason)));
    }
}

/// Loopback only: anything else is refused before a socket exists.
pub fn parse_listen(spec: &str) -> Result<std::net::SocketAddr, String> {
    let addr: std::net::SocketAddr = spec
        .parse()
        .map_err(|e| format!("--listen {spec:?}: {e}"))?;
    if !addr.ip().is_loopback() {
        return Err(format!(
            "--listen {spec:?}: the local endpoint binds the loopback only"
        ));
    }
    Ok(addr)
}

/// `<runtime_dir>/x0ne-engine/local.key`, 0600 in a 0700 directory, the
/// 32-byte key as 64 hex characters and a newline. Both directories are
/// created 0700 when absent; one that exists must be the caller's own (a
/// directory, not a link, owned by the caller's uid, closed to other
/// accounts), or nothing is written: a directory another account made ahead
/// (`<temp>/x0ne-engine-<uid>`, `bin/proxy.rs`) gets no key.
pub fn write_key_file(runtime_dir: &Path, key: &[u8; 32]) -> Result<PathBuf, String> {
    write_key_file_as(runtime_dir, KEY_FILE_NAME, key)
}

/// [`write_key_file`] under another file name in the same directory: another
/// server's key beside the relay's, so that neither replaces the other.
pub fn write_key_file_as(
    runtime_dir: &Path,
    file_name: &str,
    key: &[u8; 32],
) -> Result<PathBuf, String> {
    let dir = runtime_dir.join(SUBDIR);
    #[cfg(unix)]
    {
        private_dir(runtime_dir, false)?;
        private_dir(&dir, true)?;
    }
    #[cfg(not(unix))]
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(file_name);
    let _ = std::fs::remove_file(&path);
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    use std::io::Write as _;
    let mut f = opts
        .open(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(format!("{}\n", crate::cloud_config::hex(key)).as_bytes())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// `dir` created 0700 when absent (its parents too), then held to
/// [`foreign_dir`], read without following a link.
#[cfg(unix)]
fn private_dir(dir: &Path, leaf: bool) -> Result<(), String> {
    use std::os::unix::fs::DirBuilderExt;
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?;
    let meta = std::fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // SAFETY: getuid has no preconditions.
    let uid = unsafe { libc::getuid() };
    foreign_dir(dir, &meta, uid, leaf).map_or(Ok(()), Err)
}

/// Why `meta` (from `lstat`) is not a directory of `uid`'s own to hold the
/// key: a symbolic link, not a directory, another uid's, or a mode that lets
/// others write in it (`leaf`, the key's own directory: in at all). None
/// when it is one.
#[cfg(unix)]
fn foreign_dir(dir: &Path, meta: &std::fs::Metadata, uid: u32, leaf: bool) -> Option<String> {
    use std::os::unix::fs::MetadataExt;
    let d = dir.display();
    if meta.file_type().is_symlink() {
        return Some(format!(
            "{d}: a symbolic link, refused: the key's directories must be your own"
        ));
    }
    if !meta.is_dir() {
        return Some(format!("{d}: not a directory"));
    }
    if meta.uid() != uid {
        return Some(format!(
            "{d}: owned by uid {}, not by you (uid {uid}): another account's directory, refused",
            meta.uid()
        ));
    }
    let others = if leaf { 0o077 } else { 0o022 };
    if meta.mode() & others != 0 {
        return Some(format!(
            "{d}: mode {:o} lets other accounts in, refused: chmod 700 it, or remove it",
            meta.mode() & 0o7777
        ));
    }
    None
}

/// `subtle`, through p256's re-export: no crate added. Unequal lengths answer at
/// once: the bearer's length is public, 64 hex digits.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    use p256::elliptic_curve::subtle::ConstantTimeEq as _;
    a.ct_eq(b).into()
}

/// OpenAI's shape (`crate::openai::error`), `param` and `code` null.
fn error(status: StatusCode, message: impl Into<String>) -> Response {
    ApiError::new(status, message).into_response()
}

/// [`error`] with the `code` a stream's error event would carry: the session is over.
fn error_coded(status: StatusCode, message: impl Into<String>, code: &'static str) -> Response {
    ApiError::new(status, message).code(code).into_response()
}

/// The 403 of a `Host` that is not the endpoint's. It quotes nothing of the request.
pub const NOT_THIS_HOST: &str = "this endpoint does not answer to that Host";

/// `Host` pinned to the loopback names, then the bearer. Everything else
/// is refused before a handler runs.
async fn guard(
    State(st): State<Arc<LocalState>>,
    headers: HeaderMap,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let host = headers
        .get("host")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let port = st.port.load(Ordering::SeqCst);
    let allowed = [
        format!("127.0.0.1:{port}"),
        format!("localhost:{port}"),
        format!("[::1]:{port}"),
    ];
    if !allowed.iter().any(|a| a == host) {
        // SECURITY: the header is the caller's: refused before the bearer, it is not repeated.
        return error(StatusCode::FORBIDDEN, NOT_THIS_HOST);
    }
    // A web page: a browser sends Origin on every cross-origin request, a CORS
    // preflight included, and on a POST; the programs this endpoint serves (the
    // CLI, x0ne-sdk in Node, curl, reqwest) send none. Refused before the bearer
    // is read, whatever its value: no page drives the session with a bearer it
    // was given, or probes one. No origin is allowed (an explicit allow-list
    // would go here).
    if headers.contains_key(axum::http::header::ORIGIN) {
        return error(
            StatusCode::FORBIDDEN,
            "a request with an Origin header, as a web page sends, is refused: this endpoint \
             serves programs on this machine, not pages",
        );
    }
    let token = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or("");
    if !constant_time_eq(token.as_bytes(), st.bearer_hex.as_bytes()) {
        let mut refused = error(
            StatusCode::UNAUTHORIZED,
            "missing or wrong bearer: read the key file",
        );
        refused.headers_mut().insert(
            axum::http::header::WWW_AUTHENTICATE,
            axum::http::HeaderValue::from_static("Bearer"),
        );
        return refused;
    }
    next.run(req).await
}

/// `GET /v1/models`: the session's model, `created` when the session began,
/// with the limits the TD's `/v2/ready` said (none before it said ready, or
/// from a TD too old to say them).
async fn models(State(st): State<Arc<LocalState>>) -> Json<Value> {
    use crate::openai::models::{list, Limits, ModelCard};
    let report = &st.session.report;
    let limits = st.session.limits();
    Json(list(&[ModelCard {
        id: report.model_name.clone(),
        created: st.session.started_at_unix,
        limits: Limits {
            context_length: limits.context_tokens,
            max_completion_tokens: limits.max_completion_tokens,
        },
        x0ne: json!({ "digest_hex": report.model_digest_hex, "attested": true }),
    }]))
}

/// `GET /x0ne/v1/status`. `state`: `lost`, `expiring` (no new request from
/// [`EXPIRY_GUARD_SECS`] before `expires_at_unix`), `releasing` (the TD has
/// not said ready yet: with `--owner-key-from-client`, it awaits the model
/// owner's key or loads the model it released; the relay's `serving` event
/// has not come), else `serving`.
async fn status(State(st): State<Arc<LocalState>>) -> Json<Value> {
    let now = (st.clock)();
    let s = &st.session;
    let state = if st.lost() {
        "lost"
    } else if now + EXPIRY_GUARD_SECS >= s.expires_at_unix {
        "expiring"
    } else if s.limits.get().is_none() {
        "releasing"
    } else {
        "serving"
    };
    Json(json!({
        "state": state,
        "verified": true,
        "provider": s.provider,
        "machine_type": s.machine_type,
        "model": {
            "name": s.report.model_name,
            "digest_hex": s.report.model_digest_hex,
            "context_tokens": s.limits().context_tokens,
            "prefill_chunk": s.limits().prefill_chunk,
            "prefill_chunks": s.limits().prefill_chunks,
        },
        "session_public_key_hex": s.report.session_pubkey_hex,
        "started_at_unix": s.started_at_unix,
        "expires_at_unix": s.expires_at_unix,
        "seconds_left": s.expires_at_unix.saturating_sub(now),
        "summary": s.report.summary,
        "limitations": s.report.limitations,
        "verdict": s.report.verdict,
        // The verdict's TCB disclosure, then the last receipt's (None before
        // the first answer): the patch level the platform was named at.
        "tcb": s.report.tcb,
        "tcb_last_receipt": *st.last_receipt_tcb.lock().unwrap_or_else(|e| e.into_inner()),
        // The sealed streams carried to their end, and every cut by its code.
        "sealed_streams": st.sealed.json(),
        "estimated_cost_usd": Value::Null,
    }))
}

/// Why the session takes no new request now, if it does not.
fn not_serving(st: &LocalState) -> Option<Response> {
    let halt = st.session.client.halt();
    // SECURITY (invariant 9): a TD lost because its model
    // left service, not because it could not be reached.
    if halt.lost && halt.out_of_service {
        return Some(td_left_service());
    }
    if halt.lost {
        return Some(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "the attested VM is lost; the session is over",
        ));
    }
    if st.is_stopping() {
        return Some(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "the session is stopping: no new requests",
        ));
    }
    if st.expiry_near() {
        return Some(expiring(st));
    }
    None
}

/// SECURITY (invariant 9): the relay's answer, on a session
/// whose TD said its model left service, to every request it has not
/// handed to that TD: one that waited for a turn or for a connection, one
/// that comes after. The TD's own 503 of a model out of service
/// (`server::busy_refusal`: [`crate::server::OUT_OF_SERVICE_CODE`], its
/// sentence, the cloud TD's `Retry-After`). Nothing of such a request was
/// sent, so nothing of it was computed: its caller may send it to another
/// node, and [`no_blind_retry`] leaves an answer with `Retry-After` as it
/// is. In clear on the sealed route too, as the TD's own answer to a sealed
/// request it has not opened: the relay holds no key to seal with. Until
/// this was written the relay held such a TD lost as one it could not
/// reach, and these requests were told the session was over, or the TD
/// unreachable, with `x-should-retry: false`.
fn td_left_service() -> Response {
    let retry_after = crate::server::Admission::cloud().retry_after_seconds;
    crate::server::busy_refusal(crate::server::OUT_OF_SERVICE_MESSAGE, retry_after).into_response()
}

/// The session's expiry is near: no new request.
fn expiring(st: &LocalState) -> Response {
    error(
        StatusCode::SERVICE_UNAVAILABLE,
        format!(
            "the session expires at {}: no new requests",
            st.session.expires_at_unix
        ),
    )
}

fn no_sealed_path() -> Response {
    error(
        StatusCode::NOT_FOUND,
        "this relay carries no sealed path for this session",
    )
}

/// `GET /v2/e2e/key?nonce=<64 hex>`: the TD's key document for the SDK's
/// nonce, as the TD sent it, on a new connection (one quote each). Not
/// verified here: the SDK verifies it, for its own nonce. The opening of
/// that connection is waited for as a request waits for anything
/// ([`hand_over_by`], `TdClient::e2e_key`): it ends at the session's stop
/// or loss, when the caller leaves, and [`LocalState::busy_wait_at_most`]
/// after the request came.
async fn e2e_key(
    State(st): State<Arc<LocalState>>,
    caller: Option<axum::Extension<crate::server::Caller>>,
    arrived: Option<axum::Extension<Arrived>>,
    axum::extract::RawQuery(query): axum::extract::RawQuery,
) -> Response {
    if st.session.e2e.is_none() {
        return no_sealed_path();
    }
    if let Some(refused) = not_serving(&st) {
        return refused;
    }
    let nonce = match query
        .as_deref()
        .and_then(|q| q.strip_prefix("nonce="))
        .map(crate::cloud_config::unhex32)
    {
        Some(Ok(n)) => n,
        _ => return error(StatusCode::BAD_REQUEST, "expected ?nonce=<64 hex>"),
    };
    let caller = caller.map(|axum::Extension(caller)| caller);
    let by = hand_over_by(&st, arrived, caller.as_ref());
    match st.session.client.e2e_key(&nonce, by).await {
        Ok((status, bytes)) => (
            status,
            [(axum::http::header::CONTENT_TYPE, "application/json")],
            bytes,
        )
            .into_response(),
        Err(e) => unreachable_td(&st, e),
    }
}

fn no_owner_release() -> Response {
    error(
        StatusCode::NOT_FOUND,
        "this session takes no model key from its client",
    )
}

/// The TD's answer to a request carried for the model owner's SDK: its
/// status and its bytes, unread.
fn carried(status: StatusCode, bytes: Bytes) -> Response {
    (
        status,
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        bytes,
    )
        .into_response()
}

/// `GET /v2/model-key/recipient?nonce=<64 hex>` (`--owner-key-from-client`):
/// the TD's recipient document for the owner's release nonce, on a checked
/// connection, as the TD sent it. Not verified here: the owner's SDK
/// verifies it, for its own nonce (`x0ne_sdk::model_key::verify_recipient`).
async fn owner_recipient(
    State(st): State<Arc<LocalState>>,
    place: Option<axum::Extension<Place>>,
    caller: Option<axum::Extension<crate::server::Caller>>,
    arrived: Option<axum::Extension<Arrived>>,
    axum::extract::RawQuery(query): axum::extract::RawQuery,
) -> Response {
    if !st.session.owner_key_from_client {
        return no_owner_release();
    }
    let Some(_place) = Place::of(&st, place) else {
        return busy_or_not_serving(&st);
    };
    if let Some(refused) = not_serving(&st) {
        return refused;
    }
    let nonce = match query
        .as_deref()
        .and_then(|q| q.strip_prefix("nonce="))
        .map(crate::cloud_config::unhex32)
    {
        Some(Ok(n)) => n,
        _ => return error(StatusCode::BAD_REQUEST, "expected ?nonce=<64 hex>"),
    };
    let caller = caller.map(|axum::Extension(caller)| caller);
    let by = hand_over_by(&st, arrived, caller.as_ref());
    let client = &st.session.client;
    match client.carry_model_key_recipient(&nonce, by).await {
        Ok((status, bytes)) => carried(status, bytes),
        Err(e) => unreachable_td(&st, e),
    }
}

/// Until when, and for whom, a request that is not a chat waits and is
/// handed to the TD: the model owner's two routes, for their connection,
/// and the SDK's key document and collateral, for theirs and for the
/// fetch. As a chat request: [`LocalState::busy_wait_at_most`] from its
/// arrival, and while its caller waits.
fn hand_over_by<'c>(
    st: &LocalState,
    arrived: Option<axum::Extension<Arrived>>,
    caller: Option<&'c crate::server::Caller>,
) -> HandOver<'c> {
    HandOver::before(Arrived::at(arrived) + st.busy_wait_at_most).asked_by(caller)
}

/// `/v2/model-key` on a session that takes no key from its client: 404 at
/// the request's head, before a byte of its body is read and before it
/// takes a place ([`receiving`], which comes after). Until 2026-12-13 the
/// 404 waited for the body's end.
async fn owner_release_only(
    State(st): State<Arc<LocalState>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if !st.session.owner_key_from_client {
        return no_owner_release();
    }
    next.run(req).await
}

/// `POST /v2/model-key` (`--owner-key-from-client`): the owner's wrapped key,
/// at most `model_key::MAX_BODY_BYTES`, carried to the TD as it came on a
/// checked connection; the TD's answer as it came. Over the bound: 413,
/// before the TD. The relay holds no key that opens it. Its body is
/// received as a chat body is: in a place of the relay, taken at its head,
/// within [`BODY_WITHIN`], and no longer than the session serves
/// ([`receiving`]; until 2026-12-13 nothing timed it and it was counted
/// nowhere). Its connection to the TD is waited for as a chat request's
/// is, and so is the recipient document's ([`hand_over_by`],
/// `TdClient::carry`).
async fn owner_model_key(
    State(st): State<Arc<LocalState>>,
    place: Option<axum::Extension<Place>>,
    caller: Option<axum::Extension<crate::server::Caller>>,
    arrived: Option<axum::Extension<Arrived>>,
    body: Result<KeyBytes, NotWhole>,
) -> Response {
    if !st.session.owner_key_from_client {
        return no_owner_release();
    }
    let Some(_place) = Place::of(&st, place) else {
        return busy_or_not_serving(&st);
    };
    // Counted before the guard, under the lock the relay's close takes: a
    // post admitted here is followed to its answer, and none is admitted
    // once the relay closed admissions. A refusal below counts it back.
    let Some(in_flight) = st.admit_owner_post() else {
        return expiring(&st);
    };
    if let Some(refused) = not_serving(&st) {
        return refused;
    }
    let body = match body {
        Ok(KeyBytes(b)) if b.len() <= crate::model_key::MAX_BODY_BYTES => b,
        _ => {
            return error(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "a wrapped model key is at most {} bytes",
                    crate::model_key::MAX_BODY_BYTES
                ),
            )
        }
    };
    let caller = caller.map(|axum::Extension(caller)| caller);
    let by = hand_over_by(&st, arrived, caller.as_ref());
    let answer = st.session.client.carry_model_key(body, by).await;
    if matches!(&answer, Ok((status, _)) if *status == StatusCode::ACCEPTED) {
        st.owner_release.send_modify(|r| r.taken = true);
    }
    // The answer, and a lost session's end, before the post is counted
    // back: the relay never sees it answered with neither.
    let response = match answer {
        Ok((status, bytes)) => carried(status, bytes),
        Err(e) => unreachable_td(&st, e),
    };
    drop(in_flight);
    response
}

/// `POST /v2/e2e/chat`: the SDK's sealed request, carried to the TD as it
/// came, and the TD's sealed answer as it came; the relay holds no key that
/// opens either. A whole request (`message/ohttp-req`, at most the SDK's
/// largest) gets the whole answer; a chunked one
/// (`message/ohttp-chunked-req`, at most the SDK's largest of that kind)
/// gets the TD's chunked answer frame by frame ([`relay_sealed_stream`]).
/// Over its largest: 413, [`SEALED_REQUEST_TOO_LARGE`], before the TD.
/// Either is sent in its turn, and again, the same bytes, while the TD
/// answers it busy before opening it ([`in_turn`]), in the place it took
/// at its head ([`receiving`]).
async fn e2e_chat(
    State(st): State<Arc<LocalState>>,
    place: Option<axum::Extension<Place>>,
    caller: Option<axum::Extension<crate::server::Caller>>,
    arrived: Option<axum::Extension<Arrived>>,
    headers: HeaderMap,
    body: Result<SealedBytes, NotWhole>,
) -> Response {
    if st.session.e2e.is_none() {
        return no_sealed_path();
    }
    let Some(place) = Place::of(&st, place) else {
        return busy_or_not_serving(&st);
    };
    let media = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok());
    let chunked = match media {
        Some(x0ne_sdk::ohttp::MEDIA_TYPE_REQUEST) => false,
        Some(x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_REQUEST) => true,
        _ => {
            return error(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                format!(
                    "a sealed request is {} or {}",
                    x0ne_sdk::ohttp::MEDIA_TYPE_REQUEST,
                    x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_REQUEST
                ),
            )
        }
    };
    let largest = if chunked {
        x0ne_sdk::e2e::MAX_SEALED_STREAM_REQUEST
    } else {
        x0ne_sdk::e2e::MAX_SEALED_REQUEST
    };
    let too_large = || {
        error_coded(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("a sealed request of this kind is at most {largest} bytes"),
            SEALED_REQUEST_TOO_LARGE,
        )
    };
    let body = match body {
        Ok(SealedBytes(b)) if b.len() <= largest => b,
        Ok(_) => return too_large(),
        Err(rejected) if rejected.status() == StatusCode::PAYLOAD_TOO_LARGE => return too_large(),
        Err(rejected) => return error(rejected.status(), rejected.body_text()),
    };
    if let Some(refused) = not_serving(&st) {
        return refused;
    }
    // gpt-oss is served whole only: the TD can but refuse its sealed stream,
    // so the request never leaves.
    if chunked && st.session.is_gpt_oss() {
        return error(StatusCode::BAD_REQUEST, crate::harmony::WHOLE_ONLY);
    }
    // The carrier's reference, for a signed usage record next to a whole
    // sealed answer (`x0ne_sdk::usage`) or in a stream (`x0ne_sdk::metered`).
    let reference = match headers.get(x0ne_sdk::usage::REFERENCE_HEADER) {
        None => None,
        Some(v) => match v.to_str() {
            Ok(r) if x0ne_sdk::usage::parse_reference(r).is_ok() => Some(r.to_string()),
            _ => {
                return error(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "{} is 64 lowercase hex digits",
                        x0ne_sdk::usage::REFERENCE_HEADER
                    ),
                )
            }
        },
    };
    let caller = caller.map(|axum::Extension(caller)| caller);
    let by = HandOver::before(Arrived::at(arrived) + st.sealed_busy_wait_at_most)
        .asked_by(caller.as_ref());
    let reference = reference.as_deref();
    if chunked {
        return e2e_chat_streamed(st, &place, body, reference, by).await;
    }
    let client = &st.session.client;
    let (turn, answered) = match in_turn(
        &st,
        &place,
        by,
        || body.len(),
        |by| e2e_whole(client, &body, reference, by),
        |answered| td_again(answered, |(status, _, bytes, _)| busy_bytes(*status, bytes)),
    )
    .await
    {
        Ok(in_turn) => in_turn,
        Err(refused) => return refused,
    };
    let answer = match answered {
        Ok((status, retry_after, bytes, record)) => {
            lost_if_out_of_service_bytes(&st, status, &bytes);
            let media = if status.is_success() {
                x0ne_sdk::ohttp::MEDIA_TYPE_RESPONSE
            } else {
                "application/json"
            };
            let mut r =
                (status, [(axum::http::header::CONTENT_TYPE, media)], bytes).into_response();
            if let Some(secs) = retry_after {
                r.headers_mut()
                    .insert(axum::http::header::RETRY_AFTER, secs.into());
            }
            if let Some(record) = record.filter(|_| status.is_success()) {
                r.headers_mut().insert(
                    axum::http::HeaderName::from_static(x0ne_sdk::usage::RECORD_HEADER),
                    record,
                );
            }
            r
        }
        Err(e) => unreachable_td(&st, e),
    };
    turn.holds(answer)
}

/// A whole sealed request sent to the TD, with the carrier's `reference`
/// when it gave one: the TD's status, `Retry-After`, bytes and usage record.
/// The body goes as the bytes that came, never copied.
async fn e2e_whole(
    client: &TdClient,
    sealed: &Bytes,
    reference: Option<&str>,
    by: HandOver<'_>,
) -> Result<
    (
        StatusCode,
        Option<u32>,
        Bytes,
        Option<axum::http::HeaderValue>,
    ),
    TdError,
> {
    match reference {
        None => client
            .e2e_chat(sealed.clone(), Some(by))
            .await
            .map(|(status, retry_after, bytes)| (status, retry_after, bytes, None)),
        Some(reference) => {
            client
                .e2e_chat_referenced(sealed.clone(), reference, Some(by))
                .await
        }
    }
}

/// A chunked sealed request to the TD, with the carrier's `reference` when
/// it gave one, in its turn ([`in_turn`]): the 200 once the TD's is in, with
/// its content type, then its frames as they come, by
/// [`relay_sealed_stream`]. The TD's refusal is carried whole, as it came.
/// The body goes as the bytes that came, never copied.
async fn e2e_chat_streamed(
    st: Arc<LocalState>,
    place: &Place,
    sealed: Bytes,
    reference: Option<&str>,
    by: HandOver<'_>,
) -> Response {
    let (client, sent) = (&st.session.client, &sealed);
    let (turn, answered) = match in_turn(
        &st,
        place,
        by,
        || sealed.len(),
        move |by| client.e2e_chat_stream(sent.clone(), reference, CHAT_TIMEOUT, Some(by)),
        |answered| {
            td_again(answered, |s| {
                matches!(s, SealedStream::Refused { status, body, .. } if busy_bytes(*status, body))
            })
        },
    )
    .await
    {
        Ok(in_turn) => in_turn,
        Err(refused) => return refused,
    };
    turn.holds(sealed_stream_reply(st, answered, reference.is_some()))
}

/// The local answer to a chunked sealed request once the TD answered it,
/// `metered` when the request carried a usage reference.
///
/// SECURITY: a TD's stream of the type that was not asked for, metered or
/// not, reaches no caller, and the session stops (65). The type alone is
/// read here: the frames and their record are the carrier's to check.
///
/// Its time, [`CHAT_TIMEOUT`] in all, counts from the instant its request
/// had its connection (`TdStream::since`), not from the wait for one.
fn sealed_stream_reply(
    st: Arc<LocalState>,
    answered: Result<SealedStream, TdError>,
    metered: bool,
) -> Response {
    let media = crate::remote_verify::sealed_stream_type(metered);
    let source = match answered {
        Ok(SealedStream::Open {
            as_asked: true,
            body,
        }) => body,
        Ok(SealedStream::Open { .. }) => {
            st.fail(
                65,
                format!("sealed stream protocol: a 200 that is not {media}"),
            );
            return error_coded(
                StatusCode::BAD_GATEWAY,
                "the attested VM answered a sealed stream with something else; the session is being stopped",
                "stream_protocol",
            );
        }
        Ok(SealedStream::Refused {
            status,
            retry_after,
            body,
        }) => {
            lost_if_out_of_service_bytes(&st, status, &body);
            let mut r = (
                status,
                [(axum::http::header::CONTENT_TYPE, "application/json")],
                body,
            )
                .into_response();
            if let Some(secs) = retry_after {
                r.headers_mut()
                    .insert(axum::http::header::RETRY_AFTER, secs.into());
            }
            return r;
        }
        Err(e) => return unreachable_td(&st, e),
    };
    let started = source.since();
    let (tx, rx) = mpsc::channel(CLIENT_QUEUE);
    tokio::spawn(relay_sealed_stream(
        st,
        source,
        tx,
        Arc::new(TokioClock),
        started,
        metered,
    ));
    (
        StatusCode::OK,
        [
            (axum::http::header::CONTENT_TYPE, media),
            (axum::http::header::CACHE_CONTROL, "no-cache"),
        ],
        Body::new(RelayBody {
            rx,
            first: None,
            flow: Flow::Open,
        }),
    )
        .into_response()
}

/// `GET /v2/e2e/collateral`: Intel's and Google's signed collateral for
/// this session's platform and firmware, as the SDK reads it
/// (`x0ne_sdk::attest::Collateral`), fetched by the relay as it fetches its
/// own and reused for [`E2E_COLLATERAL_REUSE_SECS`]. The SDK checks every
/// signature and age; nothing here is trusted by it. Collateral kept and
/// still good is answered at once, whatever the session's state and
/// whatever another request is doing ([`E2eCarrier::kept`]): reading it
/// waits neither for a request that fetches nor for anything a stop ends.
/// With none, the request waits, for the request that fetches before it
/// and then for its own fetch ([`E2eCarrier::fetched_by`]), and that is
/// its one wait ([`hand_over_by`], `TdClient::awaits`): it ends at the
/// session's stop or loss, when the caller leaves, and
/// [`LocalState::busy_wait_at_most`] after the request came; a fetch cut
/// there keeps nothing, and a request whose wait ends there looks once
/// more at what is kept, outside the wait, before it is answered for the
/// session: a collateral that another request's fetch kept meanwhile is
/// its answer. Until 2026-12-14 both were awaited as they were:
/// a request waited behind a slow fetch, then made its own, on a session
/// that had stopped. From 2026-12-14 to 2026-12-15 the kept collateral
/// was read under the lock that serialises the fetches, without waiting
/// for it: with that lock taken by another request, a session that had
/// stopped or lost its TD refused a collateral it held, and one that
/// served made the request wait behind the fetch.
async fn e2e_collateral(
    State(st): State<Arc<LocalState>>,
    caller: Option<axum::Extension<crate::server::Caller>>,
    arrived: Option<axum::Extension<Arrived>>,
) -> Response {
    let Some(carrier) = &st.session.e2e else {
        return no_sealed_path();
    };
    let now = (st.clock)();
    if let Some(kept) = carrier.kept(now) {
        return Json(&*kept).into_response();
    }
    let caller = caller.map(|axum::Extension(caller)| caller);
    let by = hand_over_by(&st, arrived, caller.as_ref());
    let fetched = carrier.fetched_by(now, async {
        let quote = crate::attest_v2::unb64(&st.session.document.tdx.quote_b64)
            .map_err(|e| error(StatusCode::BAD_GATEWAY, format!("session quote: {e}")))?;
        let c = crate::remote_verify::sdk_collateral(&carrier.http, &carrier.sources, &quote)
            .await
            .map_err(|e| error(StatusCode::BAD_GATEWAY, format!("collateral: {e}")))?;
        Ok::<Value, Response>(serde_json::to_value(c).unwrap_or(Value::Null))
    });
    match st.session.client.awaits(Some(by), fetched).await {
        Ok(Ok(fetched)) => Json(&*fetched).into_response(),
        Ok(Err(refused)) => refused,
        // What ended the wait may have come as another request's fetch
        // kept its collateral: that is read here, outside the wait, before
        // the session answers for itself.
        Err(ended) => match carrier.kept(now) {
            Some(kept) => Json(&*kept).into_response(),
            None => waited_out(&st, ended),
        },
    }
}

async fn attestation(State(st): State<Arc<LocalState>>) -> Json<Value> {
    Json(json!({
        "document": *st.session.document,
        "report": st.session.report,
    }))
}

/// The exit code a receipt refusal ends the session with: 76 for the strict
/// TCB policy's (a live TCB refusal, as at start-up), 65 otherwise.
fn receipt_exit(why: &str) -> i32 {
    if why.starts_with(crate::tcb_disclosure::STRICT_REFUSAL) {
        76
    } else {
        65
    }
}

/// A receipt that does not verify ends the session: the TD answered with
/// something the attested key did not sign, or about another model.
/// `asked`: the decoding the request asked for, its schema compiled here;
/// `cut`: `finish_reason` is `"length"`.
fn verify_answer(
    st: &LocalState,
    answer: &Value,
    text: &str,
    asked: &HeldAsk,
    cut: bool,
) -> Result<(), String> {
    let asked = asked.asked()?;
    let x = &answer["x0ne"];
    let receipt: InferenceReceipt =
        serde_json::from_value(x["receipt"].clone()).map_err(|e| format!("receipt: {e}"))?;
    let payload = crate::attest_v2::unb64(x["signed_payload_b64"].as_str().unwrap_or(""))
        .map_err(|e| format!("signed_payload_b64: {e}"))?;
    if !receipt::verify_signed_payload(&payload, &receipt) {
        return Err("the receipt's signature does not verify over the signed payload".into());
    }
    if !receipt
        .session_public_key_hex
        .eq_ignore_ascii_case(&st.session.report.session_pubkey_hex)
    {
        return Err("the receipt is signed by a key the hardware did not attest".into());
    }
    if !receipt
        .model_digest_hex
        .eq_ignore_ascii_case(&st.session.report.model_digest_hex)
    {
        return Err(format!(
            "the receipt names model {} and the verified session {}",
            receipt.model_digest_hex, st.session.report.model_digest_hex
        ));
    }
    let opening: CommitmentOpening =
        serde_json::from_value(x["opening"].clone()).map_err(|e| format!("opening: {e}"))?;
    if !receipt::verify_commitment(
        CommitmentKind::Output,
        &receipt.output_commitment_hex,
        &opening,
        text,
    ) {
        return Err("the output commitment does not open to the answer text".into());
    }
    // The relay refuses thinking and shows no reasoning: a receipt that
    // commits to one would sign what the caller is never shown.
    if receipt.reasoning_commitment_hex.is_some() {
        return Err("the receipt commits to a reasoning this relay does not show".into());
    }
    // SECURITY: the decoding asked, as the signed bytes say it was done: the
    // sampling and its seed, the schema's digest, the text a document of it.
    // A TD that decoded otherwise is caught here, not marked verified.
    let signed: Value =
        serde_json::from_slice(&payload).map_err(|e| format!("signed payload: {e}"))?;
    asked.check_signed(&signed, text, cut)?;
    asked.check_context(&signed, x)?;
    // Strict TCB policy: the TD serves under `transparent` and names Intel's
    // latest view in each receipt; this relay stops on one it would refuse.
    if let Some(verdict_tcb) = st.session.report.tcb.as_ref() {
        if verdict_tcb.policy == crate::tcb::TcbMode::Strict.as_str() {
            crate::tcb_disclosure::strict_receipt_check(
                verdict_tcb,
                receipt.tcb.as_ref(),
                (st.clock)(),
            )?;
        }
    }
    st.last_receipt_tcb
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone_from(&receipt.tcb);
    Ok(())
}

/// The TD's whole answer as the local client reads it, rebuilt from what was verified as
/// [`Reading`] rebuilds a stream. Until 2026-11-02 the TD's JSON went out as written, marked
/// verified: a field added in the receipt, a second choice, a usage of its own. The calls of the
/// tools offered are read in the text that verified, given whole as `x0ne.signed_text`.
fn whole_answer(st: &LocalState, answer: &Value, asked: &HeldAsk) -> Result<Value, String> {
    let [choice] = answer["choices"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
    else {
        return Err("the answer does not hold exactly one choice".into());
    };
    if choice["index"] != 0 || choice["message"]["role"] != "assistant" {
        return Err("the answer's choice is not the assistant's, at index 0".into());
    }
    let Some(text) = choice["message"]["content"].as_str() else {
        return Err("the answer's content is not a string".into());
    };
    let finish = match choice["finish_reason"].as_str() {
        Some(reason @ ("stop" | "length")) => reason,
        _ => return Err("a finish_reason that is not stop or length".into()),
    };
    verify_answer(st, answer, text, asked, finish == "length")?;
    let id = answer["id"].as_str().filter(|id| is_chunk_id(id));
    let created = answer["created"].as_u64();
    let model = answer["model"].as_str();
    let (Some(id), Some(created), Some(model)) = (id, created, model) else {
        return Err("an answer without a valid id, created or model".into());
    };
    if answer["object"] != "chat.completion" {
        return Err("an answer whose object is not chat.completion".into());
    }
    // Passed on from the types: a field the TD added inside them does not reach the client.
    let x = &answer["x0ne"];
    let (Ok(receipt), Ok(opening), Some(payload)) = (
        serde_json::from_value::<InferenceReceipt>(x["receipt"].clone()),
        serde_json::from_value::<CommitmentOpening>(x["opening"].clone()),
        x["signed_payload_b64"].as_str(),
    ) else {
        return Err("a receipt that verified and did not parse".into());
    };
    let (p, c) = (
        u64::from(receipt.prompt_tokens),
        u64::from(receipt.completion_tokens),
    );
    let n = |k: &str| answer["usage"][k].as_u64();
    if (
        n("prompt_tokens"),
        n("completion_tokens"),
        n("total_tokens"),
    ) != (Some(p), Some(c), Some(p + c))
    {
        return Err("the answer's usage differs from the receipt's token counts".into());
    }
    let mut x0ne = json!({
        "receipt": receipt,
        "opening": opening,
        "signed_payload_b64": payload,
    });
    // The next turn's handle, which the receipt verified above commits to.
    if let Ok(issued) = serde_json::from_value::<crate::context::Issued>(x["conversation"].clone())
    {
        x0ne["conversation"] = json!(issued);
    }
    let read = read_answer(text, asked.tools.clone(), id);
    if !read.calls.is_empty() {
        x0ne["signed_text"] = json!(text);
    }
    Ok(json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": read.message(),
            "finish_reason": finish_reason(finish, &read.calls),
        }],
        "usage": { "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c },
        "x0ne": x0ne,
    }))
}

/// A whole verified answer as SSE, for a TD that does not stream.
fn sse(answer: &Value, include_usage: bool, created: u64) -> Response {
    let id = format!(
        "chatcmpl-{}",
        answer["x0ne"]["receipt"]["output_commitment_hex"]
            .as_str()
            .map(|s| &s[..s.len().min(24)])
            .unwrap_or("0")
    );
    let model = answer["model"].clone();
    let message = &answer["choices"][0]["message"];
    let text = message["content"].as_str().unwrap_or("");
    let calls = message["tool_calls"].as_array();
    let finish = answer["choices"][0]["finish_reason"].clone();
    let chunk = |choices: Value, usage: Option<Value>| {
        let mut c = json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": choices, "x0ne": answer["x0ne"].clone(),
        });
        if let Some(u) = usage {
            c["usage"] = u;
        }
        format!("data: {c}\n\n")
    };
    let mut body = String::new();
    body.push_str(&chunk(
        json!([{ "index": 0, "delta": { "role": "assistant", "content": text }, "finish_reason": null }]),
        None,
    ));
    for (place, call) in calls.into_iter().flatten().enumerate() {
        let mut call = call.clone();
        call["index"] = place.into();
        body.push_str(&chunk(
            json!([{ "index": 0, "delta": { "tool_calls": [call] }, "finish_reason": null }]),
            None,
        ));
    }
    body.push_str(&chunk(
        json!([{ "index": 0, "delta": {}, "finish_reason": finish }]),
        None,
    ));
    if include_usage {
        body.push_str(&chunk(json!([]), Some(answer["usage"].clone())));
    }
    body.push_str("data: [DONE]\n\n");
    (
        StatusCode::OK,
        [
            (axum::http::header::CONTENT_TYPE, "text/event-stream"),
            (axum::http::header::CACHE_CONTROL, "no-cache"),
        ],
        Body::from(body),
    )
        .into_response()
}

/// An exchange that failed short of an answer: a refused connection stops
/// the session; the TD's quote limits on a new connection are a 503, as its
/// chat queue is, for an exchange that does not wait them out (a chat
/// request and the model owner's routes do, within their wait:
/// `remote_verify::quote_wait`), unless the session stopped or lost its TD
/// meanwhile, which is then its answer; anything else loses it.
fn unreachable_td(st: &LocalState, e: TdError) -> Response {
    if let Some(r) = st.session.client.refusal() {
        st.fail(r.code, r.reason.clone());
        return error(
            StatusCode::BAD_GATEWAY,
            format!("{r}; the session is being stopped"),
        );
    }
    // Not handed to a connection: the session stopped or lost its TD first.
    if e == TdError::Stopped {
        return halted(st);
    }
    // Handed over, and cut with its connection as the session stopped.
    if st.is_stopping() {
        return error_coded(
            StatusCode::SERVICE_UNAVAILABLE,
            "the session is stopping: this answer is not returned",
            "session_stopped",
        );
    }
    // Not handed to a connection: the wait ran out first ([`in_turn`] says so itself).
    if e == TdError::Late {
        return busy_or_not_serving(st);
    }
    // Not handed to a connection either: nobody reads this ([`in_turn`] says so itself).
    if e == TdError::Left {
        return caller_left();
    }
    // Eight local requests at once against a TD at --max-queue 2 lost the
    // session on a 429 of its quote limits (2026-10-22): busy, not lost.
    if let TdError::Busy { why, .. } = &e {
        // Never on a session that is over: come back in a second is no
        // answer there (until 2026-12-13 a loss was not looked at here).
        if st.session.client.halt().halted() {
            return halted(st);
        }
        let mut r = error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("the attested VM is busy, retry: {why}"),
        );
        r.headers_mut().insert(
            axum::http::header::RETRY_AFTER,
            axum::http::HeaderValue::from_static("1"),
        );
        return r;
    }
    st.mark_lost();
    // With `--owner-key-from-client`, before the TD is ready, the relay
    // has not said `serving`: the session ends as a load that did not
    // complete would, 72, and the relay says it.
    if st.session.owner_key_from_client && st.session.limits.get().is_none() {
        st.fail(
            LOST_BEFORE_READY,
            format!("the attested VM was lost before it was ready: {e}"),
        );
        return error(
            StatusCode::BAD_GATEWAY,
            format!("attested VM unreachable: {e}; the session is being stopped"),
        );
    }
    error(
        StatusCode::BAD_GATEWAY,
        format!("attested VM unreachable: {e}"),
    )
}

/// The relay's exit when the TD is lost before it was ready, as when it
/// does not become ready in time.
pub const LOST_BEFORE_READY: i32 = 72;

/// The answer to a request the session's stop or the loss of its TD ended
/// before it was handed over: the attestation refusal that stopped it, else
/// why the session takes no request.
fn halted(st: &LocalState) -> Response {
    if let Some(r) = st.session.client.refusal() {
        st.fail(r.code, r.reason.clone());
        return error(
            StatusCode::BAD_GATEWAY,
            format!("{r}; the session is being stopped"),
        );
    }
    not_serving(st).unwrap_or_else(|| {
        error(
            StatusCode::SERVICE_UNAVAILABLE,
            "the session is stopping: no new requests",
        )
    })
}

/// The answer to a request whose wait ended before it was handed over
/// ([`TdClient::awaits`]): its time ([`busy_in_line`]), its caller gone
/// ([`caller_left`]), or the session's stop ([`halted`]).
fn waited_out(st: &LocalState, ended: TdError) -> Response {
    match ended {
        TdError::Late => busy_or_not_serving(st),
        TdError::Left => caller_left(),
        TdError::Stopped => halted(st),
        other => unreachable_td(st, other),
    }
}

/// The TD's own refusal, with its status, its `code` and `param`, and its
/// `Retry-After`: a full queue says when to come back. Read in OpenAI's shape
/// or in the bare `{"error": "<message>"}` of a TD before it.
fn refused_by_td(answer: &TdAnswer) -> Response {
    let refused = ApiError::read(answer.status, &answer.body)
        .unwrap_or_else(|| ApiError::new(answer.status, answer.body.to_string()));
    let mut r = refused.into_response();
    if let Some(secs) = answer.retry_after {
        r.headers_mut()
            .insert(axum::http::header::RETRY_AFTER, secs.into());
    }
    r
}

/// SECURITY (invariant 9): a TD whose model left service
/// says so in clear to every new request (503, code
/// [`crate::server::OUT_OF_SERVICE_CODE`]): the relay holds it lost
/// ([`LocalState::mark_out_of_service`]), so that `/x0ne/v1/status` says
/// `lost` and nothing more is sent to it. The answer, the TD's, goes to its
/// caller, who may send the request to another node; so may the caller of
/// every request the relay still holds and has not handed over, and of
/// every request that comes after ([`td_left_service`]). A request under
/// way gets the TD's own answer: its error if a launch held it.
fn lost_if_out_of_service(st: &LocalState, status: StatusCode, body: &Value) {
    if status == StatusCode::SERVICE_UNAVAILABLE
        && body["error"]["code"] == crate::server::OUT_OF_SERVICE_CODE
    {
        st.mark_out_of_service();
    }
}

/// [`lost_if_out_of_service`] on a body as it came: a sealed request's
/// refusal, in clear.
fn lost_if_out_of_service_bytes(st: &LocalState, status: StatusCode, bytes: &[u8]) {
    if status == StatusCode::SERVICE_UNAVAILABLE {
        if let Ok(body) = serde_json::from_slice::<Value>(bytes) {
            lost_if_out_of_service(st, status, &body);
        }
    }
}

/// A 5xx without `Retry-After` (a failed generation, a lost or stopped
/// session) says `x-should-retry: false`: the OpenAI SDKs would otherwise
/// send it twice more, and run a failed generation again.
async fn no_blind_retry(mut resp: Response) -> Response {
    if resp.status().is_server_error()
        && !resp.headers().contains_key(axum::http::header::RETRY_AFTER)
    {
        resp.headers_mut().insert(
            axum::http::HeaderName::from_static("x-should-retry"),
            axum::http::HeaderValue::from_static("false"),
        );
    }
    resp
}

// ── The TD's turn ────────────────────────────────────────────────────────────

/// A 503 with `code: "busy"` (`server::BUSY_CODE`): the TD's model or its
/// stream places taken, said before it read the request. The only answer
/// [`in_turn`] sends the same request again for.
fn busy(status: StatusCode, body: &Value) -> bool {
    status == StatusCode::SERVICE_UNAVAILABLE && body["error"]["code"] == crate::server::BUSY_CODE
}

/// [`busy`] on a body as it came: a sealed request's refusal.
fn busy_bytes(status: StatusCode, bytes: &[u8]) -> bool {
    status == StatusCode::SERVICE_UNAVAILABLE
        && serde_json::from_slice::<Value>(bytes).is_ok_and(|body| busy(status, &body))
}

/// What [`in_turn`] does after one answer of the TD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Again {
    /// Nothing more: this is the request's answer.
    No,
    /// The TD's busy 503 ([`busy`]): the request is sent again at its pace
    /// ([`BusyPace`]).
    Busy,
    /// The wait ran out before the request was handed to a connection
    /// ([`TdError::Late`]).
    Late,
    /// The caller left before the request was handed to a connection
    /// ([`TdError::Left`]).
    Left,
}

/// [`Again`] after a send that `answered`, `is_busy` telling the TD's busy
/// 503 among its answers.
fn td_again<A>(answered: &Result<A, TdError>, is_busy: impl Fn(&A) -> bool) -> Again {
    match answered {
        Ok(a) if is_busy(a) => Again::Busy,
        Err(TdError::Late) => Again::Late,
        Err(TdError::Left) => Again::Left,
        _ => Again::No,
    }
}

/// The waits between the sends of one request the TD answers busy
/// ([`in_turn`]): [`TD_BUSY_RETRY_EVERY`] each for a body of at most
/// [`TD_BUSY_LARGE_BODY`] bytes; for a larger one, the same after the first
/// busy answer, then twice the wait before after each further one, up to
/// [`TD_BUSY_RETRY_AT_MOST`].
#[derive(Debug)]
struct BusyPace {
    large: bool,
    next: Duration,
}

impl BusyPace {
    /// For a request whose body is `body_len` bytes.
    fn of(body_len: usize) -> Self {
        Self {
            large: body_len > TD_BUSY_LARGE_BODY,
            next: TD_BUSY_RETRY_EVERY,
        }
    }

    /// The wait after one more busy answer.
    fn after_busy(&mut self) -> Duration {
        let wait = self.next;
        if self.large {
            self.next = (wait * 2).min(TD_BUSY_RETRY_AT_MOST);
        }
        wait
    }
}

/// When a request's head reached the relay, before its body: its wait for
/// the TD counts from here ([`in_turn`]), so a body that comes slowly takes
/// from that wait. Put in by [`arrived`] on every local route.
#[derive(Clone, Copy, Debug)]
struct Arrived(Instant);

impl Arrived {
    /// The instant in `arrived`, or now for a request that came another way.
    fn at(arrived: Option<axum::Extension<Self>>) -> Instant {
        arrived.map_or_else(Instant::now, |axum::Extension(Self(at))| at)
    }
}

/// [`Arrived`] in the request's extensions, before any of its body is read.
async fn arrived(mut req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    req.extensions_mut().insert(Arrived(Instant::now()));
    next.run(req).await
}

/// A request's place at the relay ([`LocalState::td_line`]), taken at its
/// head before a byte of its body is read ([`LocalState::admit`]), and held
/// until its local body ends ([`receiving`], [`Holding`]). Every function
/// that waits for something takes one: no request waits without a place.
#[derive(Clone)]
struct Place(#[allow(dead_code)] Arc<tokio::sync::OwnedSemaphorePermit>);

impl Place {
    /// The place `receiving` took for the request, or, for a request that
    /// came another way, one taken now: none when the line is full.
    fn of(st: &LocalState, taken: Option<axum::Extension<Place>>) -> Option<Self> {
        match taken {
            Some(axum::Extension(place)) => Some(place),
            None => st.admit(),
        }
    }
}

/// A local body that holds its request's place until it ends or is
/// dropped ([`receiving`]): the request's lane is given back first, as its
/// own body ends inside this one ([`Turn::holds`]), then the place.
struct Holding {
    body: Body,
    _place: Place,
}

impl hyper::body::Body for Holding {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        Pin::new(&mut self.get_mut().body).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.body.size_hint()
    }
}

/// One of the TD's turns, a lane ([`LocalState::td_turn`]), held by one
/// request until dropped.
struct Turn {
    _permit: tokio::sync::OwnedSemaphorePermit,
}

impl Turn {
    /// `answer`, its body holding the turn until it ends or is dropped: the
    /// next request goes once the local caller has this one's last byte, or
    /// has left.
    fn holds(self, answer: Response) -> Response {
        answer.map(|body| Body::new(InTurn { body, _turn: self }))
    }
}

/// A local body that holds the TD's turn ([`Turn::holds`]).
struct InTurn {
    body: Body,
    _turn: Turn,
}

impl hyper::body::Body for InTurn {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        Pin::new(&mut self.get_mut().body).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.body.size_hint()
    }
}

/// The TD's busy 503, said by the relay to a request still waiting when
/// its wait ran out, and at once to one that finds the line full
/// ([`waiters_at_most`]): the cloud TD's `Retry-After`, `code: "busy"`.
fn busy_in_line() -> Response {
    let retry_after = crate::server::Admission::cloud().retry_after_seconds;
    ApiError::new(StatusCode::SERVICE_UNAVAILABLE, crate::server::BUSY_MESSAGE)
        .code(crate::server::BUSY_CODE)
        .retry_after(u64::from(retry_after))
        .into_response()
}

/// The relay's own busy answer ([`busy_in_line`]) unless the session no
/// longer serves ([`no_longer_serving`]): a request whose wait ran out, or
/// that found the line full, on a session that stopped, lost its TD or
/// comes near its expiry is told so, never to come back in five seconds.
/// Until 2026-12-13 a request whose own time ran out while its connection
/// was being opened, on a session that had lost its TD meanwhile, was told
/// busy; from 2026-12-13 to 2026-12-14 so was one on a session whose
/// expiry was near.
fn busy_or_not_serving(st: &LocalState) -> Response {
    no_longer_serving(st).unwrap_or_else(busy_in_line)
}

/// The answer of a session that no longer serves, when it does not: it
/// stopped or lost its TD ([`halted`]), or its expiry is near
/// ([`expiring`]).
fn no_longer_serving(st: &LocalState) -> Option<Response> {
    if st.session.client.halt().halted() {
        return Some(halted(st));
    }
    not_serving(st)
}

/// The relay's answer to a request whose caller left before it was handed
/// to a connection to the TD: read by nobody.
fn caller_left() -> Response {
    error(
        StatusCode::SERVICE_UNAVAILABLE,
        "the caller left: nothing more is sent",
    )
}

/// Gives the TD's turns the lanes its `/v2/ready` named ([`td_lanes`]),
/// once, where the session takes the TD's limits ([`LocalState::new`],
/// [`LocalState::td_ready`]): a TD that batches gets that many requests at
/// once, an older one one. The permits added wake the requests that wait
/// for a turn.
fn widen_turns(st: &LocalState) {
    let lanes = td_lanes(st.session.limits());
    if lanes > 1 && !st.turns_widened.swap(true, Ordering::SeqCst) {
        st.td_turn.add_permits(lanes - 1);
        // The line with them: the places of `lanes` lanes, less one lane's.
        st.td_line.add_permits(line_places(lanes) - line_places(1));
    }
}

/// One request to the TD, in its turn, in its `place`: waits for one of the
/// TD's turns ([`LocalState::td_turn`]), in the order the requests ask for
/// one; then `send`s, and while the TD's answer is busy (`again` says
/// [`Again::Busy`]) sends again, the same request, at the pace of its
/// `body_len`, asked once it was sent ([`BusyPace`]: every
/// [`TD_BUSY_RETRY_EVERY`] up to [`TD_BUSY_LARGE_BODY`] bytes, slower above).
/// A new connection the TD's quote limits refuse is not an answer, whenever
/// it comes: the send waits the refusal out where it opens the connection
/// ([`TdClient::chat`], `remote_verify::quote_wait`), within its time.
///
/// Every wait here, for the turn and between two sends, is the request's
/// one wait ([`TdClient::awaits`]): it ends at `by`'s `not_after` (the
/// request's arrival, [`Arrived`], plus [`LocalState::busy_wait_at_most`],
/// or [`LocalState::sealed_busy_wait_at_most`] for a sealed request), the
/// instant `by`'s caller leaves, or the instant the session stops or loses
/// its TD. The wait for the turn ends too when the session comes near its
/// expiry, as its clock reads then ([`LocalState::expiry_near`]): that
/// clock is read again every [`EXPIRY_LOOK_EVERY`] of the wait, so one set
/// forward or back meanwhile is followed within that time, and the turn is
/// asked for once, so the request keeps its rank among those that wait
/// through every look; the request's own time, `by`'s, is an instant of
/// the clock the waits run on and does not move with the session's. (From
/// 2026-12-13 to 2026-12-14 the expiry did not end this wait, and the
/// request waited on to its own time, to be told busy by a session that
/// took no request any more; from 2026-12-14 to 2026-12-15 the instant of
/// the guard was read once, as the wait began: after a clock set back the
/// wait ended early, on the busy 503 of a session that still served, and
/// after one set forward it went on past the guard.) A request
/// still waiting for its turn then gets the busy 503 ([`busy_in_line`]),
/// the relay's caller-left answer, or the session's ([`halted`],
/// [`expiring`]); one in its turn gets the TD's last answer, busy or not,
/// with the turn, which the handler keeps until its local body ends
/// ([`Turn::holds`]). No send starts once its time has passed, and `send`
/// gets `by`, past which the request is not handed to a connection
/// ([`TdClient::chat`]: [`Again::Late`] and [`Again::Left`] are answered as
/// if the wait had ended before that send). A request handed over is not cut
/// by its caller leaving; only the call timeout ([`CHAT_TIMEOUT`]) and the
/// session's stop end it.
async fn in_turn<'c, T, Fut>(
    st: &LocalState,
    _place: &Place,
    by: HandOver<'c>,
    body_len: impl Fn() -> usize,
    mut send: impl FnMut(HandOver<'c>) -> Fut,
    again: impl Fn(&T) -> Again,
) -> Result<(Turn, T), Response>
where
    Fut: Future<Output = T>,
{
    let client = &st.session.client;
    // The turn is asked for once, and that one acquisition is polled to
    // the wait's end: its rank among the requests that wait is kept
    // through every look at the session's clock. None: the session's
    // expiry is near, as its clock reads at that look.
    let for_turn = async {
        let mut turn = std::pin::pin!(st.td_turn.clone().acquire_owned());
        loop {
            if st.expiry_near() {
                return None;
            }
            if let Ok(permit) = tokio::time::timeout(EXPIRY_LOOK_EVERY, turn.as_mut()).await {
                return Some(permit);
            }
        }
    };
    let permit = match client.awaits(Some(by), for_turn).await {
        Ok(Some(Ok(permit))) => permit,
        // Never closed.
        Ok(Some(Err(_))) => return Err(halted(st)),
        Ok(None) => return Err(expiring(st)),
        Err(ended) => return Err(waited_out(st, ended)),
    };
    let turn = Turn { _permit: permit };
    // The session's expiry is near: no send (its stop and its loss ended
    // the wait above, and are looked at again where the request is handed
    // over).
    if let Some(refused) = not_serving(st) {
        return Err(refused);
    }
    let first = send(by).await;
    match again(&first) {
        Again::Busy => {}
        // Not handed over, and nobody to answer: the turn goes to the next.
        Again::Left => return Err(caller_left()),
        // Not handed over: as for a request whose turn came once its wait ran out.
        Again::Late => return Err(busy_or_not_serving(st)),
        Again::No => return Ok((turn, first)),
    }
    // The TD's last busy answer: the caller's when the wait runs out.
    let mut busy = first;
    let mut pace = BusyPace::of(body_len());
    loop {
        let wait = pace.after_busy();
        match client.awaits(Some(by), tokio::time::sleep(wait)).await {
            Ok(()) => {}
            // Never sent again once the wait has run out: the TD's last busy
            // answer, unless the session no longer serves by then.
            Err(TdError::Late) => {
                return match no_longer_serving(st) {
                    Some(refused) => Err(refused),
                    None => Ok((turn, busy)),
                }
            }
            Err(ended) => return Err(waited_out(st, ended)),
        }
        if let Some(refused) = not_serving(st) {
            return Err(refused);
        }
        let answer = send(by).await;
        match again(&answer) {
            Again::No => return Ok((turn, answer)),
            // Not handed over, and nobody to answer: the turn goes to the next.
            Again::Left => return Err(caller_left()),
            // Not handed over: the TD's last busy answer, as at the end of the
            // wait, unless the session no longer serves by then.
            Again::Late => {
                return match no_longer_serving(st) {
                    Some(refused) => Err(refused),
                    None => Ok((turn, busy)),
                }
            }
            Again::Busy => busy = answer,
        }
    }
}

/// The one turn to decode a chat body ([`ChatBody::read`]):
/// [`DECODED_AT_ONCE`] at a time, for all the requests of the relay, given
/// in the order they ask for it. A request waits for it in its place, as
/// its one wait (`chat`).
pub struct Decoding(tokio::sync::Semaphore);

/// A turn to decode, held until dropped.
pub struct DecodeTurn<'a>(#[allow(dead_code)] tokio::sync::SemaphorePermit<'a>);

impl Default for Decoding {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoding {
    pub fn new() -> Self {
        Self(tokio::sync::Semaphore::new(DECODED_AT_ONCE))
    }

    /// The next turn to decode. The gate is never closed.
    pub async fn turn(&self) -> DecodeTurn<'_> {
        match self.0.acquire().await {
            Ok(permit) => DecodeTurn(permit),
            Err(_) => std::future::pending().await,
        }
    }
}

/// What a request asks of the decoding, as the relay keeps it while the
/// request waits: the sampling and the conversation as they were read, and
/// a JSON schema as its canonical bytes, at most
/// [`crate::json_schema::MAX_SCHEMA_BYTES`], compiled again when the answer
/// is verified (`HeldAsk::asked`). Until 2026-12-13 the relay kept the
/// compiled schema, larger than its bytes and bounded by nothing it stated,
/// through every wait.
#[derive(Clone, Debug, Default)]
pub struct HeldAsk {
    sampling: Option<crate::decoding::AskedSampling>,
    schema: Option<Box<[u8]>>,
    conversation: crate::context::AskedConversation,
    /// The names a call of the answer may have: those of the tools it offers,
    /// at most [`crate::tools::MAX_TOOLS`] of [`crate::tools::MAX_TOOL_NAME`]
    /// bytes.
    tools: Vec<String>,
}

impl HeldAsk {
    /// What the request asked, its schema compiled.
    fn asked(&self) -> Result<crate::decoding::Asked, String> {
        let json_schema = match &self.schema {
            None => None,
            Some(canonical) => {
                let schema: Value =
                    serde_json::from_slice(canonical).map_err(|e| format!("schema: {e}"))?;
                Some(crate::json_schema::JsonSchema::compile(&schema)?)
            }
        };
        Ok(crate::decoding::Asked {
            sampling: self.sampling,
            json_schema,
            conversation: self.conversation.clone(),
        })
    }
}

/// What the relay keeps of a chat request once it is checked
/// ([`ChatBody::read`]): what it asks of the answer and of its decoding,
/// and nothing of its messages.
pub struct ChatAsks {
    /// The model it names; empty: none.
    model: String,
    stream: bool,
    include_usage: bool,
    asked: HeldAsk,
}

/// A chat request's body as the relay holds it, from its check to its end:
/// the bytes that go to the TD, made once, as it is checked, from its one
/// decoding ([`Self::read`]), one allocation of about the body's own size.
/// Until 2026-12-13 a body was decoded twice, when it was checked and again
/// in its turn, the second time with no look at the session's stop after.
pub struct ChatBody {
    for_td: Bytes,
    streamed: bool,
}

/// Why a chat body was not read ([`ChatBody::read`]).
#[derive(Debug)]
pub enum NotRead {
    /// It is no JSON: the rejection of the route's JSON extractor.
    Json(JsonRejection),
    /// Its decoded form would take more than [`DECODED_AT_MOST`].
    Dense,
    /// It holds a key that the JSON decoding takes for a value of its own
    /// (serde_json's raw value), not for a key.
    Reserved,
    /// The rules take it, and written for the TD it would pass the room
    /// it is written in ([`for_td_room`]): the most the TD takes, as a
    /// body at the route's largest does once the relay's stream fields
    /// are added to it; or its own bytes and a schema's
    /// ([`FOR_TD_BEYOND`]), which no request the rules take is known to.
    Long,
}

impl IntoResponse for NotRead {
    fn into_response(self) -> Response {
        match self {
            Self::Json(rejected) => ApiError::from(rejected).into_response(),
            Self::Dense => error(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "the request decodes to more than the {} MiB the relay holds for one \
                     request: too many values for its bytes",
                    DECODED_AT_MOST >> 20
                ),
            ),
            Self::Reserved => error(
                StatusCode::BAD_REQUEST,
                "a key of the request is one the JSON decoding reserves",
            ),
            Self::Long => error(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "the request, as the relay writes it for the attested VM, takes more than \
                     the {MAX_CHAT_REQUEST} bytes the attested VM takes, or more than its own \
                     bytes and {FOR_TD_BEYOND}"
                ),
            ),
        }
    }
}

impl ChatBody {
    /// The body `bytes` of a chat request, checked once, in one step that
    /// waits for nothing, under a turn to decode: (1) what its decoded form
    /// will take is counted, before it exists, and a body over
    /// [`DECODED_AT_MOST`] is refused ([`charge`]); (2) it is decoded as the
    /// route's JSON extractor decodes a body, else that extractor's
    /// rejection; (3) the bytes for the TD are made from it, `stream` and
    /// `stream_options` taken out or, when `streaming` (the TD streams) and
    /// it asks a stream, set as the relay asks them of the TD; (4) the
    /// server's own rules judge it for the session's model
    /// (`openai::request::parse_chat_request_for`), which takes the decoded
    /// form and drops it. What is kept: the bytes for the TD, and what it
    /// asks ([`ChatAsks`]), or the rules' refusal.
    pub fn read(
        _turn: &DecodeTurn<'_>,
        bytes: Bytes,
        streaming: bool,
        model_digest_hex: &str,
    ) -> Result<(Self, Result<ChatAsks, (StatusCode, String)>), NotRead> {
        charge(&bytes)?;
        let decoded = decoded(&bytes).map_err(NotRead::Json)?;
        let came = bytes.len();
        drop(bytes);
        let streamed = streaming && decoded.get("stream") == Some(&Value::Bool(true));
        let written = for_td(&decoded, streamed, came);
        // The schema it asks, kept as its canonical bytes for the receipt:
        // one that would take more than the rules allow a schema is not
        // written here, and the rules refuse it.
        let schema = decoded
            .pointer("/response_format/json_schema/schema")
            .filter(|schema| crate::json_schema::compact_len(schema) <= MAX_SCHEMA_BYTES)
            .map(crate::json_schema::canonical);
        let asks = asks(decoded, schema, model_digest_hex);
        match (written, asks) {
            (Some(for_td), asks) => Ok((Self { for_td, streamed }, asks)),
            // Not written whole: the rules' refusal is its answer, and
            // nothing of it is kept.
            (None, Err(refused)) => Ok((
                Self {
                    for_td: Bytes::new(),
                    streamed,
                },
                Err(refused),
            )),
            (None, Ok(_)) => Err(NotRead::Long),
        }
    }

    /// The bytes that go to the TD, the same at each send.
    pub fn bytes(&self) -> Bytes {
        self.for_td.clone()
    }

    /// How many they are.
    pub fn len(&self) -> usize {
        self.for_td.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.for_td.is_empty()
    }

    /// Whether they ask the TD for a stream.
    pub fn streamed(&self) -> bool {
        self.streamed
    }
}

/// `bytes` decoded as the JSON extractor of a route decodes a body: its
/// value, or the extractor's rejection.
fn decoded(bytes: &[u8]) -> Result<Value, JsonRejection> {
    Json::<Value>::from_bytes(bytes).map(|Json(decoded)| decoded)
}

/// What the bytes for the TD may take beyond the bytes that came
/// (`for_td`): a schema's numbers as the serialiser writes them, within
/// the [`MAX_SCHEMA_BYTES`] its canonical form may take, and 64 bytes for a
/// stream's fields and the request's own few numbers.
pub const FOR_TD_BEYOND: usize = MAX_SCHEMA_BYTES + 64;

/// The bytes that go to the TD for the request `decoded`: as `serde_json`
/// writes it, `stream` and `stream_options` taken out, or, `streamed`, set
/// as the relay asks them of the TD, each in its place in the order of the
/// keys; written from `decoded`, nothing copied, into room for the `came`
/// bytes of the body and [`FOR_TD_BEYOND`], which is never passed: none
/// when they would take more. The serialiser writes a number its own way
/// (`9e15`, four bytes, in eighteen), and this is written before the
/// rules judge the request: until 2026-12-13 a body of such numbers that
/// the rules then refused was written whole first, in several times its
/// bytes.
fn for_td(decoded: &Value, streamed: bool, came: usize) -> Option<Bytes> {
    let mut out = Bounded(Vec::with_capacity(for_td_room(came)));
    serde_json::to_writer(&mut out, &ForTd { decoded, streamed }).ok()?;
    let mut out = out.0;
    out.shrink_to_fit();
    Some(Bytes::from(out))
}

/// The room the bytes for the TD are written in, for a body of `came`
/// bytes: its own bytes and [`FOR_TD_BEYOND`], and never more than the TD
/// takes ([`MAX_CHAT_REQUEST`], its limit as the relay's): until
/// 2026-12-13 a body at the route's largest that asked a stream went to
/// the TD 40 bytes longer, the relay's `stream_options` added, to be
/// refused there.
pub fn for_td_room(came: usize) -> usize {
    (came + FOR_TD_BEYOND).min(MAX_CHAT_REQUEST)
}

/// A buffer written up to the room it was given, and no further.
struct Bounded(Vec<u8>);

impl std::io::Write for Bounded {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.0.capacity() - self.0.len() {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// [`for_td`]'s writer.
struct ForTd<'a> {
    decoded: &'a Value,
    streamed: bool,
}

impl serde::Serialize for ForTd<'_> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap as _;
        let Value::Object(fields) = self.decoded else {
            return self.decoded.serialize(s);
        };
        // Always asked of a TD that streams: its usage is checked against
        // the receipt, then dropped when the client did not ask for it.
        let asked = [
            ("stream", json!(true)),
            ("stream_options", json!({ "include_usage": true })),
        ];
        let mut ours = asked.iter().filter(|_| self.streamed).peekable();
        let mut map = s.serialize_map(None)?;
        for (key, value) in fields {
            if key == "stream" || key == "stream_options" {
                continue;
            }
            while let Some((k, v)) = ours.next_if(|(k, _)| *k < key.as_str()) {
                map.serialize_entry(k, v)?;
            }
            map.serialize_entry(key, value)?;
        }
        for (k, v) in ours {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

/// What the JSON decoding's `Value` allocates, as [`charge`] counts it, by
/// what it decodes: a string, a key, its bytes (exactly what `String`
/// asks); an array, at its first element, room for four values (`Vec`'s
/// first), then three values more for each element (a `Vec` that doubles
/// holds its old and its new room while it grows); an object, at its first
/// entry, one node of std's B-tree (11 entries), at its 12th the split into
/// two nodes and their parent, then 146 bytes an entry: past the root, each
/// node holds 5 entries at least (std's `MIN_LEN_AFTER_SPLIT`), 728 bytes at
/// most, 145.6 an entry. Upper bounds on 64 bits, held by
/// `tests/relay_decode_bound.rs` against the allocator.
mod cost {
    pub const ARRAY: usize = 4 * 32;
    pub const ELEMENT: usize = 3 * 32;
    pub const LEAF: usize = 632;
    pub const SPLIT: usize = 728 + 11 * 146 - LEAF;
    pub const ENTRY: usize = 146;
}

/// The key that serde_json, built with its raw values, takes for a value of
/// its own when it is an object's first: the string beside it is decoded
/// again as JSON, so that the body decodes to something else than its text.
const RAW_VALUE_KEY: &str = "$serde_json::private::RawValue";

/// What the decoded form of `bytes` will take (`cost`), counted over the
/// JSON decoding's own tokenizer, allocating nothing but its scratch for
/// strings: past [`DECODED_AT_MOST`], [`NotRead::Dense`], as soon as it is
/// past; a key `RAW_VALUE_KEY`, [`NotRead::Reserved`]. A body that is no
/// JSON within the bound is passed on, for the decoding to refuse it with
/// its own words.
pub fn charge(bytes: &[u8]) -> Result<usize, NotRead> {
    use serde::de::DeserializeSeed as _;
    let budget = Budget {
        left: std::cell::Cell::new(DECODED_AT_MOST),
        over: std::cell::Cell::new(false),
        reserved: std::cell::Cell::new(false),
    };
    let mut tokens = serde_json::Deserializer::from_slice(bytes);
    // A body that is no JSON is the decoding's to refuse: its error here
    // is not looked at, only what was counted before it.
    let _ = Charge(&budget)
        .deserialize(&mut tokens)
        .and_then(|()| tokens.end());
    if budget.reserved.get() {
        Err(NotRead::Reserved)
    } else if budget.over.get() {
        Err(NotRead::Dense)
    } else {
        Ok(DECODED_AT_MOST - budget.left.get())
    }
}

/// What is left of [`DECODED_AT_MOST`] as [`charge`] counts.
struct Budget {
    left: std::cell::Cell<usize>,
    over: std::cell::Cell<bool>,
    reserved: std::cell::Cell<bool>,
}

impl Budget {
    fn take<E: serde::de::Error>(&self, bytes: usize) -> Result<(), E> {
        match self.left.get().checked_sub(bytes) {
            Some(left) => {
                self.left.set(left);
                Ok(())
            }
            None => {
                self.over.set(true);
                Err(E::custom("over the decoding's bound"))
            }
        }
    }
}

/// [`charge`]'s visitor of one value.
#[derive(Clone, Copy)]
struct Charge<'a>(&'a Budget);

impl<'de> serde::de::DeserializeSeed<'de> for Charge<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> serde::de::Visitor<'de> for Charge<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("any JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<(), E> {
        Ok(())
    }

    fn visit_i64<E>(self, _: i64) -> Result<(), E> {
        Ok(())
    }

    fn visit_u64<E>(self, _: u64) -> Result<(), E> {
        Ok(())
    }

    fn visit_f64<E>(self, _: f64) -> Result<(), E> {
        Ok(())
    }

    fn visit_unit<E>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E: serde::de::Error>(self, s: &str) -> Result<(), E> {
        self.0.take(s.len())
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let mut first = true;
        loop {
            self.0.take::<A::Error>(if first {
                cost::ARRAY + cost::ELEMENT
            } else {
                cost::ELEMENT
            })?;
            first = false;
            if seq.next_element_seed(self)?.is_none() {
                return Ok(());
            }
        }
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut entries = 0usize;
        while map.next_key_seed(Key(self.0))?.is_some() {
            entries += 1;
            self.0.take::<A::Error>(match entries {
                1 => cost::LEAF,
                2..=11 => 0,
                12 => cost::SPLIT,
                _ => cost::ENTRY,
            })?;
            map.next_value_seed(self)?;
        }
        Ok(())
    }
}

/// [`charge`]'s visitor of a key.
struct Key<'a>(&'a Budget);

impl<'de> serde::de::DeserializeSeed<'de> for Key<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        d.deserialize_any(self)
    }
}

impl serde::de::Visitor<'_> for Key<'_> {
    type Value = ();

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a key")
    }

    fn visit_str<E: serde::de::Error>(self, key: &str) -> Result<(), E> {
        if key == RAW_VALUE_KEY {
            self.0.reserved.set(true);
            return Err(E::custom("a reserved key"));
        }
        self.0.take(key.len())
    }
}

/// Why the relay refuses `enable_thinking: true` (2026-12-18).
pub const RELAY_NO_THINKING: &str = "chat_template_kwargs.enable_thinking: not yet through \
    the relay, which checks each answer's text as one content; refused rather than ignored";

/// Why the relay refuses a session of gpt-oss on its `/v1` route (2026-12-19).
pub const RELAY_NO_GPT_OSS: &str = "gpt-oss: not yet through the relay's /v1 route, which \
    checks each answer's text as one content while a gpt-oss answer commits to its reasoning \
    apart; seal the request whole (x0ne-sdk, POST /v2/e2e/chat); refused rather than ignored";

/// What the chat request `decoded` asks, by the server's own rules, which
/// take it whole: an invalid request never leaves. Tools are read for a
/// session whose model is prompted with them, refused for any other. The
/// request they read, its messages in it, is dropped here; the schema it
/// asks is kept as `schema`, its canonical bytes, when the rules compiled it.
fn asks(
    decoded: Value,
    schema: Option<Vec<u8>>,
    model_digest_hex: &str,
) -> Result<ChatAsks, (StatusCode, String)> {
    let request = crate::openai::request::parse_chat_request_for(
        decoded,
        crate::openai::request::Reads::of_session(model_digest_hex),
    )?;
    // The relay checks each answer's text against its receipt as one
    // `content`: thinking is refused here until it checks the split too.
    if request.thinking {
        return Err((StatusCode::BAD_REQUEST, RELAY_NO_THINKING.into()));
    }
    let asked = request.asked();
    let tools = request.tools.as_ref();
    let tools = tools
        .map(crate::tools::Conversation::names)
        .unwrap_or_default();
    let crate::openai::request::ChatRequest {
        model,
        stream,
        include_usage,
        ..
    } = request;
    Ok(ChatAsks {
        model,
        stream,
        include_usage,
        asked: HeldAsk {
            sampling: asked.sampling,
            schema: asked.json_schema.and(schema).map(Vec::into_boxed_slice),
            conversation: asked.conversation,
            tools,
        },
    })
}

/// The smallest room a body's buffer is given ([`whole`]).
const FIRST_ROOM: usize = 8 * 1024;

/// Why a request's body did not come whole ([`whole`]).
#[derive(Debug)]
pub enum NotWhole {
    /// It is longer than its route takes.
    TooLarge,
    /// It broke before its end, or was cut at its time (`Received`).
    Broken(axum::Error),
}

impl NotWhole {
    /// 413 for a body too large, 400 for one that broke: the statuses of
    /// axum's own extractors of a body, which read these bodies until
    /// 2026-12-13.
    pub fn status(&self) -> StatusCode {
        match self {
            Self::TooLarge => StatusCode::PAYLOAD_TOO_LARGE,
            Self::Broken(_) => StatusCode::BAD_REQUEST,
        }
    }

    /// The sentences of those extractors.
    pub fn body_text(&self) -> String {
        match self {
            Self::TooLarge => "Failed to buffer the request body: length limit exceeded".into(),
            Self::Broken(broke) => format!("Failed to buffer the request body: {broke}"),
        }
    }
}

impl From<NotWhole> for ApiError {
    fn from(not_whole: NotWhole) -> Self {
        Self::new(not_whole.status(), not_whole.body_text())
    }
}

impl IntoResponse for NotWhole {
    fn into_response(self) -> Response {
        error(self.status(), self.body_text())
    }
}

/// The room of a body's buffer once it must hold `needed` bytes, for a
/// body of `most` bytes at most: `most` halved as often as that still
/// holds them and is [`FIRST_ROOM`] at least. A buffer that grows so at
/// least doubles each time, and its last room is `most` itself: it never
/// takes more than the body may be, and while it is copied to its next
/// room the two take at most one and a half times that.
fn room(needed: usize, most: usize) -> usize {
    let mut room = most.max(needed);
    loop {
        let half = room.div_ceil(2);
        if half < needed || half < FIRST_ROOM {
            return room;
        }
        room = half;
    }
}

/// A request's `body`, whole, in one buffer of its own, `at_most` bytes:
/// read part by part, each part copied to the end of the buffer and let go
/// before the next is read. The relay holds a body as its bytes, never as
/// the list of the parts it came in, whose descriptors (32 bytes each) and
/// read buffers no bound of the relay counted: until 2026-12-13 a body in
/// HTTP chunks of one byte cost its place 38 times its bytes and more
/// (`tests/relay_body_intake.rs`). The buffer grows as the bytes come
/// (`room`), within what the body announces when it does
/// (`Content-Length`) and never past `at_most`: a place holds at most its
/// route's largest body, the bound of the relay's places
/// ([`line_places`]), and half as much again for the instant a buffer is
/// copied to a larger one. The part that takes the body past `at_most`
/// ends the read ([`NotWhole::TooLarge`], 413); a body that breaks, or is
/// cut at its time (`Received`), [`NotWhole::Broken`]. Trailers are not
/// kept.
pub async fn whole<B>(body: B, at_most: usize) -> Result<Bytes, NotWhole>
where
    B: hyper::body::Body<Data = Bytes>,
    B::Error: Into<axum::BoxError>,
{
    let mut body = std::pin::pin!(body);
    let announced = body.size_hint().upper();
    let most = announced
        .and_then(|bytes| usize::try_from(bytes).ok())
        .map_or(at_most, |bytes| bytes.min(at_most));
    let mut held = Vec::new();
    while let Some(part) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let part = part.map_err(|broke| NotWhole::Broken(axum::Error::new(broke)))?;
        let Ok(part) = part.into_data() else {
            continue;
        };
        let needed = held.len().saturating_add(part.len());
        if needed > at_most {
            return Err(NotWhole::TooLarge);
        }
        if needed > held.capacity() {
            held.reserve_exact(room(needed, most) - held.len());
        }
        held.extend_from_slice(&part);
    }
    Ok(Bytes::from(held))
}

/// The bytes of a JSON body, not decoded: without a JSON content type,
/// the 415 of axum's `Json` before a byte of the body is read; then the
/// body whole ([`whole`]), at most [`MAX_CHAT_REQUEST`]; past it, cut at
/// its time or broken, why not ([`NotWhole`]).
struct JsonBytes(Bytes);

impl<S: Send + Sync> axum::extract::FromRequest<S> for JsonBytes {
    type Rejection = ApiError;

    async fn from_request(req: axum::extract::Request, state: &S) -> Result<Self, ApiError> {
        // The content type is judged by axum's own extractor, asked of a
        // request that has this one's content type and no body: its
        // rejection when the type is not JSON's, and else that of an empty
        // body, which is not this request's.
        let mut head = axum::extract::Request::new(Body::empty());
        if let Some(content_type) = req.headers().get(axum::http::header::CONTENT_TYPE) {
            head.headers_mut()
                .insert(axum::http::header::CONTENT_TYPE, content_type.clone());
        }
        let judged = <Json<serde::de::IgnoredAny> as axum::extract::FromRequest<S>>::from_request(
            head, state,
        )
        .await;
        if let Err(not_json @ JsonRejection::MissingJsonContentType(_)) = judged {
            return Err(not_json.into());
        }
        let bytes = whole(req.into_body(), MAX_CHAT_REQUEST).await?;
        Ok(Self(bytes))
    }
}

/// The bytes of the model owner's wrapped key, whole ([`whole`]), at most
/// [`crate::model_key::MAX_BODY_BYTES`]: read as a chat body is, in a place
/// of the relay and within the same time ([`receiving`]).
struct KeyBytes(Bytes);

impl<S: Send + Sync> axum::extract::FromRequest<S> for KeyBytes {
    type Rejection = NotWhole;

    async fn from_request(req: axum::extract::Request, _: &S) -> Result<Self, NotWhole> {
        let largest = crate::model_key::MAX_BODY_BYTES;
        Ok(Self(whole(req.into_body(), largest).await?))
    }
}

/// The bytes of a sealed request, whole ([`whole`]), at most the SDK's
/// largest of the kind its media type names
/// ([`x0ne_sdk::e2e::MAX_SEALED_REQUEST`] for a whole request,
/// [`x0ne_sdk::e2e::MAX_SEALED_STREAM_REQUEST`] otherwise): a request past
/// its kind's largest is refused at the part that passes it. Until
/// 2026-12-13 both kinds were read up to the larger: a whole request past
/// its own largest that did not end was held to its 30 s and answered 408.
struct SealedBytes(Bytes);

impl<S: Send + Sync> axum::extract::FromRequest<S> for SealedBytes {
    type Rejection = NotWhole;

    async fn from_request(req: axum::extract::Request, _: &S) -> Result<Self, NotWhole> {
        let media = req.headers().get(axum::http::header::CONTENT_TYPE);
        let whole_kind =
            media.and_then(|v| v.to_str().ok()) == Some(x0ne_sdk::ohttp::MEDIA_TYPE_REQUEST);
        let largest = if whole_kind {
            x0ne_sdk::e2e::MAX_SEALED_REQUEST
        } else {
            x0ne_sdk::e2e::MAX_SEALED_STREAM_REQUEST
        };
        Ok(Self(whole(req.into_body(), largest).await?))
    }
}

/// `POST /v1/chat/completions`, in the place the request took at its head
/// ([`receiving`]): its body decoded once, under the relay's one turn to
/// decode, waited for as the request's one wait, and checked
/// ([`ChatBody::read`]); then sent to the TD in its turn ([`in_turn`]); a
/// whole answer is returned once its receipt verifies, a stream as
/// [`chat_streamed`] relays it.
async fn chat(
    State(st): State<Arc<LocalState>>,
    place: Option<axum::Extension<Place>>,
    caller: Option<axum::Extension<crate::server::Caller>>,
    arrived: Option<axum::Extension<Arrived>>,
    body: Result<JsonBytes, ApiError>,
) -> Response {
    let Some(place) = Place::of(&st, place) else {
        return busy_or_not_serving(&st);
    };
    let bytes = match body {
        Ok(JsonBytes(bytes)) => bytes,
        Err(rejected) => return rejected.into_response(),
    };
    let caller = caller.map(|axum::Extension(caller)| caller);
    let by =
        HandOver::before(Arrived::at(arrived) + st.busy_wait_at_most).asked_by(caller.as_ref());
    let read = match st.session.client.awaits(Some(by), st.decoding.turn()).await {
        Ok(turn) => ChatBody::read(
            &turn,
            bytes,
            st.session.limits().streaming,
            &st.session.report.model_digest_hex,
        ),
        Err(ended) => return waited_out(&st, ended),
    };
    let (body, asks) = match read {
        Ok(read) => read,
        Err(refused) => return refused.into_response(),
    };
    if let Some(refused) = not_serving(&st) {
        return refused;
    }
    // A gpt-oss answer commits to its reasoning apart, which this relay
    // neither shows nor checks: refused by name before anything leaves,
    // whatever the request's fields hold (parsed by then, a schema compiled:
    // their own refusal is not the answer), rather than an answer whose
    // check would stop the session.
    if st.session.is_gpt_oss() {
        return error(StatusCode::BAD_REQUEST, RELAY_NO_GPT_OSS);
    }
    // The server's own rules, applied by the check: an invalid request
    // never leaves.
    let ChatAsks {
        model,
        stream,
        include_usage,
        asked,
    } = match asks {
        Ok(asks) => asks,
        Err((status, message)) => return error(status, message),
    };
    // A request names the session's model or none; the TD answers under its name.
    let served = &st.session.report.model_name;
    if let Err(refused) = crate::openai::models::served(&model, served) {
        return refused.into_response();
    }
    drop(model);
    let now = (st.clock)();
    if body.streamed() {
        return chat_streamed(st, &place, body, include_usage, asked, by).await;
    }
    let (client, sent) = (&st.session.client, &body);
    let (turn, answered) = match in_turn(
        &st,
        &place,
        by,
        || sent.len(),
        |by| client.chat_bytes(sent.bytes(), Some(by)),
        |answered| td_again(answered, |a| busy(a.status, &a.body)),
    )
    .await
    {
        Ok(in_turn) => in_turn,
        Err(refused) => return refused,
    };
    turn.holds(whole_reply(
        &st,
        answered,
        &asked,
        stream,
        include_usage,
        now,
    ))
}

/// The local answer to a whole question once the TD answered it: verified,
/// or why not.
fn whole_reply(
    st: &LocalState,
    answered: Result<TdAnswer, TdError>,
    asked: &HeldAsk,
    stream: bool,
    include_usage: bool,
    now: u64,
) -> Response {
    let td_answer = match answered {
        Ok(a) if a.status.is_success() => a.body,
        Ok(a) => {
            lost_if_out_of_service(st, a.status, &a.body);
            return refused_by_td(&a);
        }
        Err(e) => return unreachable_td(st, e),
    };
    let mut answer = match whole_answer(st, &td_answer, asked) {
        Ok(answer) => answer,
        Err(why) => {
            st.fail(
                receipt_exit(&why),
                format!("receipt verification failed: {why}"),
            );
            return error_coded(
                StatusCode::BAD_GATEWAY,
                format!("receipt verification failed: {why}; the session is being stopped"),
                "receipt_verification_failed",
            );
        }
    };
    // Stopped while the TD answered: nothing is marked verified after the stop.
    if st.is_stopping() {
        return error_coded(
            StatusCode::SERVICE_UNAVAILABLE,
            "the session is stopping: this answer is not returned",
            "session_stopped",
        );
    }
    answer["x0ne"]["receipt_verified"] = json!(true);
    answer["x0ne"]["session"] = json!(st.session.report.session_pubkey_hex);
    if stream {
        answer["x0ne"]["stream_emulated"] = json!(true);
        sse(&answer, include_usage, now)
    } else {
        Json(answer).into_response()
    }
}

/// `stream: true` to a TD that streams: the 200 once the TD's first chunk is
/// checked, then the TD's chunks as they are, by [`relay_stream`]. Sent in
/// its turn ([`in_turn`]), each attempt with its own deadline.
async fn chat_streamed(
    st: Arc<LocalState>,
    place: &Place,
    body: ChatBody,
    include_usage: bool,
    asked: HeldAsk,
    by: HandOver<'_>,
) -> Response {
    let (client, sent) = (&st.session.client, &body);
    let (turn, answered) = match in_turn(
        &st,
        place,
        by,
        || sent.len(),
        move |by| client.chat_stream_bytes(sent.bytes(), CHAT_TIMEOUT, Some(by)),
        |answered| {
            td_again(
                answered,
                |s| matches!(s, ChatStream::Status(a) if busy(a.status, &a.body)),
            )
        },
    )
    .await
    {
        Ok(in_turn) => in_turn,
        Err(refused) => return refused,
    };
    turn.holds(stream_reply(st, answered, include_usage, asked, by.caller()).await)
}

/// The local answer to a stream once the TD answered it: its body relayed
/// as it comes, or the TD's refusal. A refusal the TD found in its turn
/// after its 200 (`server::StreamHead::AtFirstTick`) is its stream's one
/// event: answered here with its status and error, as a refusal the TD
/// sent as a status, so the 200 waits for the first item. The request's
/// task outlives a `caller` who hangs up ([`crate::server::Caller`]), and
/// its channel with it: a caller gone while the first item is awaited
/// closes the channel at once, which stops [`relay_stream`] and drops the
/// TD's stream, and the turn goes with the answer nobody reads. The
/// stream's time, [`CHAT_TIMEOUT`] in all, counts from the instant its
/// request had its connection (`TdStream::since`): until 2026-12-13 it
/// counted from before the wait for one.
async fn stream_reply(
    st: Arc<LocalState>,
    answered: Result<ChatStream, TdError>,
    include_usage: bool,
    asked: HeldAsk,
    caller: Option<&crate::server::Caller>,
) -> Response {
    let source = match answered {
        Ok(ChatStream::Open {
            event_stream: true,
            body: source,
        }) => source,
        Ok(ChatStream::Open { .. }) => {
            st.fail(
                65,
                "stream protocol: a 200 that is not text/event-stream".into(),
            );
            return error_coded(
                StatusCode::BAD_GATEWAY,
                "the attested VM answered a stream with something else; the session is being stopped",
                "stream_protocol",
            );
        }
        Ok(ChatStream::Status(answer)) => {
            lost_if_out_of_service(&st, answer.status, &answer.body);
            return refused_by_td(&answer);
        }
        Err(e) => return unreachable_td(&st, e),
    };
    let started = source.since();
    relayed(st, source, started, include_usage, asked, caller).await
}

/// The local answer to a stream the TD opened: its body `source` relayed
/// as it comes ([`relay_stream`]), the 200 once its first item is in, or
/// the TD's refusal when that is its one event ([`stream_reply`]).
async fn relayed<S: FrameSource>(
    st: Arc<LocalState>,
    source: S,
    started: Instant,
    include_usage: bool,
    asked: HeldAsk,
    caller: Option<&crate::server::Caller>,
) -> Response {
    let (tx, mut rx) = mpsc::channel(CLIENT_QUEUE);
    tokio::spawn(relay_stream(
        st.clone(),
        source,
        tx,
        include_usage,
        asked,
        Arc::new(TokioClock),
        started,
    ));
    let left = async {
        match caller {
            Some(caller) => caller.left().await,
            None => std::future::pending().await,
        }
    };
    let first = tokio::select! {
        biased;
        first = rx.recv() => first,
        () = left => {
            drop(rx);
            return error(
                StatusCode::SERVICE_UNAVAILABLE,
                "the caller left: nothing more is sent",
            );
        }
    };
    let first = match first {
        Some(Out::Refused(answer)) => {
            lost_if_out_of_service(&st, answer.status, &answer.body);
            return refused_by_td(&answer);
        }
        first => first,
    };
    (
        StatusCode::OK,
        [
            (axum::http::header::CONTENT_TYPE, "text/event-stream"),
            (axum::http::header::CACHE_CONTROL, "no-cache"),
        ],
        Body::new(RelayBody {
            rx,
            first,
            flow: Flow::Open,
        }),
    )
        .into_response()
}

// ── Streamed answers ─────────────────────────────────────────────────────────

/// Time for the deadlines of a stream. Injected: tests move it by hand.
trait StreamClock: Send + Sync + 'static {
    fn now(&self) -> Instant;
    fn sleep_until(&self, at: Instant) -> Pin<Box<dyn Future<Output = ()> + Send>>;
}

struct TokioClock;

impl StreamClock for TokioClock {
    fn now(&self) -> Instant {
        Instant::now()
    }
    fn sleep_until(&self, at: Instant) -> Pin<Box<dyn Future<Output = ()> + Send>> {
        Box::pin(tokio::time::sleep_until(at))
    }
}

/// What the local client's body is handed. Closed before `Last`, `Failed`
/// or `End`, it breaks.
enum Out {
    Bytes(Bytes),
    /// The final chunk, the usage chunk if asked and `[DONE]`, then the end.
    Last(Bytes),
    /// The error event that ends the stream, then the end: the event says it failed.
    Failed(Bytes),
    /// The clean end of a sealed stream, whose every byte was a `Bytes`.
    End,
    /// The TD's refusal in its turn, before any chunk, its stream's one
    /// event: the only item, answered as its status ([`stream_reply`]).
    Refused(TdAnswer),
}

#[derive(Debug, thiserror::Error)]
#[error("the stream ended in error")]
struct StreamBroken;

enum Flow {
    Open,
    Ending,
    Breaking,
    Done,
}

/// The body of a stream to the local client: no clean end without `Last` or `Failed`.
struct RelayBody {
    rx: mpsc::Receiver<Out>,
    /// The item read before the 200 ([`stream_reply`]), handed first.
    first: Option<Out>,
    flow: Flow,
}

impl hyper::body::Body for RelayBody {
    type Data = Bytes;
    type Error = StreamBroken;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, StreamBroken>>> {
        let this = self.get_mut();
        match this.flow {
            Flow::Done => return Poll::Ready(None),
            Flow::Ending => {
                this.flow = Flow::Done;
                return Poll::Ready(None);
            }
            Flow::Breaking => {
                this.flow = Flow::Done;
                return Poll::Ready(Some(Err(StreamBroken)));
            }
            Flow::Open => {}
        }
        let next = match this.first.take() {
            Some(first) => Some(first),
            None => std::task::ready!(this.rx.poll_recv(cx)),
        };
        match next {
            Some(Out::Bytes(bytes)) => Poll::Ready(Some(Ok(Frame::data(bytes)))),
            Some(Out::Last(bytes) | Out::Failed(bytes)) => {
                this.flow = Flow::Ending;
                Poll::Ready(Some(Ok(Frame::data(bytes))))
            }
            Some(Out::End) => {
                this.flow = Flow::Done;
                Poll::Ready(None)
            }
            // Never after a first item: `relay_stream` sends it alone.
            Some(Out::Refused(_)) | None => {
                // Pending once: hyper 1.11.1 flushes a frame when the body is
                // Pending, and drops it unsent when the body errs in the same poll.
                this.flow = Flow::Breaking;
                cx.waker().wake_by_ref();
                Poll::Pending
            }
        }
    }
}

/// How a stream ended short of its verified final.
enum Exit {
    /// The local client left, or took nothing for [`WRITE_STALL`].
    Gone,
    /// `verify_answer`'s reason: fixed sentences, digests, a serde error on the receipt.
    Receipt(String),
    Protocol(&'static str),
    Cut,
    Generation,
    /// The TD's refusal in its turn, its stream's one event.
    Refused(TdAnswer),
    Stopped,
}

const CUT: &str =
    "the stream from the attested VM ended before its receipt: the text above is not verified";
const GENERATION: &str =
    "the attested VM reported a failed generation: the text above is not verified";
const STOPPED: &str = "the session is stopping: the text above is not verified";

impl Exit {
    /// The error event the client reads: a fixed message, nothing from the TD.
    fn event(&self) -> Option<Bytes> {
        let (code, message) = match self {
            Exit::Gone | Exit::Refused(_) => return None,
            Exit::Receipt(why) => (
                "receipt_verification_failed",
                format!(
                    "receipt verification failed: {why}; the text streamed above is NOT \
                     verified and must be discarded; the session is being stopped"
                ),
            ),
            Exit::Protocol(why) => (
                "stream_protocol",
                format!(
                    "the attested VM broke the stream protocol ({why}): the text above is \
                     not verified; the session is being stopped"
                ),
            ),
            Exit::Cut => ("stream_cut", CUT.to_string()),
            Exit::Generation => ("generation_failed", GENERATION.to_string()),
            Exit::Stopped => ("session_stopped", STOPPED.to_string()),
        };
        Some(Bytes::from(crate::sse::error_event(code, &message)))
    }
}

fn protocol<T>(why: &'static str) -> Result<T, Exit> {
    Err(Exit::Protocol(why))
}

/// The TD's refusal in its turn, the one event of a stream that carried no
/// chunk (`server::StreamHead::AtFirstTick`): its error, with a message,
/// and the 4xx or 5xx `x0ne_status` names.
fn refused_in_turn(error: Option<&Value>, status: &Value) -> Result<Option<Bytes>, Exit> {
    let status = status
        .as_u64()
        .and_then(|s| u16::try_from(s).ok())
        .and_then(|s| StatusCode::from_u16(s).ok())
        .filter(|s| s.is_client_error() || s.is_server_error());
    let (Some(error), Some(status)) = (error, status) else {
        return protocol("a refusal without an error or a 4xx or 5xx x0ne_status");
    };
    if !error["message"].is_string() {
        return protocol("a refusal without a message");
    }
    Err(Exit::Refused(TdAnswer {
        status,
        body: json!({ "error": error }),
        retry_after: None,
    }))
}

type Map = serde_json::Map<String, Value>;

fn only(map: &Map, allowed: &[&str]) -> Result<(), Exit> {
    if map.keys().all(|k| allowed.contains(&k.as_str())) {
        Ok(())
    } else {
        protocol("a field outside the whitelist")
    }
}

fn is_chunk_id(id: &str) -> bool {
    id.strip_prefix("chatcmpl-").is_some_and(|h| {
        h.len() == 24
            && h.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

const NON_FINAL: &[&str] = &["id", "object", "created", "model", "choices", "obfuscation"];
const FINAL: &[&str] = &[
    "id",
    "object",
    "created",
    "model",
    "choices",
    "obfuscation",
    "x0ne",
];
const USAGE: &[&str] = &[
    "id",
    "object",
    "created",
    "model",
    "choices",
    "obfuscation",
    "usage",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Role,
    Content,
    Usage,
    Done,
    Over,
}

/// What every chunk of one stream repeats, as its first chunk gave it.
#[derive(PartialEq, Eq)]
struct Shape {
    id: String,
    created: u64,
    model: String,
}

/// The check of one TD stream, chunk by chunk: the whitelist, the order, the
/// receipt. Every chunk the client reads is built here, never copied.
struct Reading {
    include_usage: bool,
    phase: Phase,
    shape: Option<Shape>,
    /// The client's chunks, of the shape the first chunk gave.
    chunks: Option<Chunks>,
    text: String,
    /// Reads the calls of the tools the request offers, set with the first chunk.
    reader: Option<CallReader>,
    /// Held until the receipt verified: nothing of a call leaves before.
    calls: Vec<ToolCall>,
    receipt: Option<InferenceReceipt>,
    /// Final, usage and `[DONE]` for the client, written once all is checked.
    last: String,
    /// The TD's error event was the last byte read: its body may end there.
    error_last: bool,
    /// The decoding the request asked for, checked against the receipt.
    asked: HeldAsk,
}

impl Reading {
    fn new(include_usage: bool, asked: HeldAsk) -> Self {
        Self {
            asked,
            include_usage,
            phase: Phase::Role,
            shape: None,
            chunks: None,
            text: String::new(),
            reader: None,
            calls: Vec::new(),
            receipt: None,
            last: String::new(),
            error_last: false,
        }
    }

    /// One event of the TD: the chunk to pass on now, if any.
    fn take(&mut self, st: &LocalState, data: Data) -> Result<Option<Bytes>, Exit> {
        let chunk = match data {
            Data::Done => return self.done(),
            Data::Json(chunk) => chunk,
        };
        let Some(map) = chunk.as_object() else {
            return protocol("an event that is not an object");
        };
        if map.contains_key("error") {
            let error = map.get("error").filter(|e| e.is_object());
            return match (self.phase, map.len(), map.get("x0ne_status")) {
                (Phase::Role | Phase::Content, 1, None) if error.is_some() => Err(Exit::Generation),
                (Phase::Role, 2, Some(status)) => refused_in_turn(error, status),
                _ => protocol("an error event out of place"),
            };
        }
        match self.phase {
            Phase::Role | Phase::Content | Phase::Usage => {}
            Phase::Done => return protocol("an event between the usage chunk and [DONE]"),
            Phase::Over => return protocol("an event after [DONE]"),
        }
        self.head(map)?;
        if self.phase == Phase::Usage {
            return self.usage(map).map(|()| None);
        }
        self.choice(st, &chunk)
    }

    fn head(&mut self, map: &Map) -> Result<(), Exit> {
        if map.get("object").and_then(Value::as_str) != Some("chat.completion.chunk") {
            return protocol("a chunk whose object is not chat.completion.chunk");
        }
        let id = map
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| is_chunk_id(id));
        let created = map.get("created").and_then(Value::as_u64);
        let model = map.get("model").and_then(Value::as_str);
        let (Some(id), Some(created), Some(model)) = (id, created, model) else {
            return protocol("a chunk without a valid id, created or model");
        };
        let shape = Shape {
            id: id.to_string(),
            created,
            model: model.to_string(),
        };
        match &self.shape {
            None => {
                self.chunks = Some(Chunks::new(
                    &shape.id,
                    shape.created,
                    &shape.model,
                    self.include_usage,
                ));
                let tools = std::mem::take(&mut self.asked.tools);
                self.reader = (!tools.is_empty()).then(|| CallReader::new(tools, &shape.id));
                self.shape = Some(shape);
            }
            Some(first) if *first == shape => {}
            Some(_) => return protocol("chunks of one stream that differ in id, created or model"),
        }
        if map.get("obfuscation").is_some_and(|o| !o.is_string()) {
            return protocol("an obfuscation field that is not a string");
        }
        Ok(())
    }

    fn choice(&mut self, st: &LocalState, chunk: &Value) -> Result<Option<Bytes>, Exit> {
        let Some(map) = chunk.as_object() else {
            return protocol("an event that is not an object");
        };
        let Some(Value::Array(choices)) = map.get("choices") else {
            return protocol("choices that is not an array");
        };
        let [Value::Object(choice)] = choices.as_slice() else {
            return protocol("choices that is not exactly one choice");
        };
        only(choice, &["index", "delta", "finish_reason"])?;
        if choice.get("index").and_then(Value::as_u64) != Some(0) {
            return protocol("a choice whose index is not 0");
        }
        let Some(Value::Object(delta)) = choice.get("delta") else {
            return protocol("a delta that is not an object");
        };
        let finish = match choice.get("finish_reason") {
            Some(Value::Null) => None,
            Some(Value::String(s)) if s == "stop" => Some("stop"),
            Some(Value::String(s)) if s == "length" => Some("length"),
            _ => return protocol("a finish_reason that is not null, stop or length"),
        };
        match (self.phase, finish) {
            (Phase::Role, None) => {
                only(map, NON_FINAL)?;
                self.role(delta).map(Some)
            }
            (Phase::Content, None) => {
                only(map, NON_FINAL)?;
                self.delta(delta)
            }
            (Phase::Content, Some(reason)) => {
                only(map, FINAL)?;
                self.fin(st, chunk, delta, reason).map(|()| None)
            }
            _ => protocol("a finish_reason before the role"),
        }
    }

    fn role(&mut self, delta: &Map) -> Result<Bytes, Exit> {
        only(delta, &["role", "content"])?;
        if delta.get("role").and_then(Value::as_str) != Some("assistant") {
            return protocol("a first chunk without the assistant role");
        }
        let content = match delta.get("content") {
            None => "",
            Some(Value::String(s)) => s.as_str(),
            Some(_) => return protocol("content that is not a string"),
        };
        let now = self.passed_on(content);
        self.phase = Phase::Content;
        Ok(Bytes::from(self.chunks()?.role(&now, None)))
    }

    /// What of `text`, the next of the answer, passes on now: all of it, but what may be a call.
    fn passed_on(&mut self, text: &str) -> String {
        self.text.push_str(text);
        let Some(reader) = &mut self.reader else {
            return text.to_string();
        };
        let mut now = String::new();
        for piece in reader.push(text) {
            match piece {
                Piece::Text(text) => now.push_str(&text),
                Piece::Call(call) => self.calls.push(call),
            }
        }
        now
    }

    fn delta(&mut self, delta: &Map) -> Result<Option<Bytes>, Exit> {
        only(delta, &["content"])?;
        let Some(Value::String(text)) = delta.get("content") else {
            return protocol("a delta without its text");
        };
        let now = self.passed_on(text);
        if now.is_empty() && self.reader.is_some() {
            return Ok(None);
        }
        Ok(Some(Bytes::from(self.chunks()?.content(&now))))
    }

    /// The final chunk: its receipt verified over the text read so far, held
    /// after the calls of that text.
    fn fin(
        &mut self,
        st: &LocalState,
        chunk: &Value,
        delta: &Map,
        reason: &'static str,
    ) -> Result<(), Exit> {
        if !delta.is_empty() {
            return protocol("a final chunk with a delta");
        }
        let Some(Value::Object(x0ne)) = chunk.get("x0ne") else {
            return protocol("a final chunk without its x0ne block");
        };
        only(
            x0ne,
            &["receipt", "opening", "signed_payload_b64", "conversation"],
        )?;
        verify_answer(st, chunk, &self.text, &self.asked, reason == "length")
            .map_err(Exit::Receipt)?;
        // Passed on from the types: a field the TD added inside them does not reach the client.
        let field = |k: &str| x0ne.get(k).cloned().unwrap_or(Value::Null);
        let (Ok(receipt), Ok(opening)) = (
            serde_json::from_value::<InferenceReceipt>(field("receipt")),
            serde_json::from_value::<CommitmentOpening>(field("opening")),
        ) else {
            return protocol("a receipt that verified and did not parse");
        };
        let mut x0ne = json!({
            "receipt": receipt,
            "opening": opening,
            "signed_payload_b64": field("signed_payload_b64"),
            "receipt_verified": true,
            "session": st.session.report.session_pubkey_hex,
        });
        // The next turn's handle, which the receipt verified above commits to.
        if let Ok(issued) = serde_json::from_value::<crate::context::Issued>(field("conversation"))
        {
            x0ne["conversation"] = json!(issued);
        }
        let rest = self.reader.take().map(CallReader::finish);
        let chunks = self.chunks()?;
        let mut last = String::new();
        if let Some(rest) = rest.filter(|rest| !rest.is_empty()) {
            last.push_str(&chunks.content(&rest));
        }
        for (place, call) in self.calls.iter().enumerate() {
            last.push_str(&chunks.tool_call(place, call));
        }
        if !self.calls.is_empty() {
            x0ne["signed_text"] = json!(self.text);
        }
        last.push_str(&chunks.finish(finish_reason(reason, &self.calls), x0ne));
        self.last.push_str(&last);
        self.receipt = Some(receipt);
        self.phase = Phase::Usage;
        Ok(())
    }

    fn usage(&mut self, map: &Map) -> Result<(), Exit> {
        only(map, USAGE)?;
        if map
            .get("choices")
            .and_then(Value::as_array)
            .is_none_or(|c| !c.is_empty())
        {
            return protocol("a chunk after the final that is not the usage chunk");
        }
        let Some(Value::Object(usage)) = map.get("usage") else {
            return protocol("a usage chunk without its usage");
        };
        only(
            usage,
            &["prompt_tokens", "completion_tokens", "total_tokens"],
        )?;
        let Some(receipt) = &self.receipt else {
            return protocol("a usage chunk before the receipt");
        };
        let (p, c) = (
            u64::from(receipt.prompt_tokens),
            u64::from(receipt.completion_tokens),
        );
        let n = |k: &str| usage.get(k).and_then(Value::as_u64);
        if (
            n("prompt_tokens"),
            n("completion_tokens"),
            n("total_tokens"),
        ) != (Some(p), Some(c), Some(p + c))
        {
            return protocol("a usage that differs from the receipt");
        }
        if self.include_usage {
            let usage_chunk = self.chunks()?.usage(p, c);
            self.last.push_str(&usage_chunk);
        }
        self.phase = Phase::Done;
        Ok(())
    }

    fn done(&mut self) -> Result<Option<Bytes>, Exit> {
        match self.phase {
            Phase::Done => {
                self.phase = Phase::Over;
                self.last.push_str(crate::sse::DONE);
                Ok(None)
            }
            // No receipt before [DONE]: a stream cut short, the session is lost.
            Phase::Role | Phase::Content => Err(Exit::Cut),
            Phase::Usage => protocol("[DONE] before the usage chunk"),
            Phase::Over => protocol("an event after [DONE]"),
        }
    }

    /// The TD's body ended clean: the held end, if the stream is whole.
    fn end(&mut self, sse: &SseReader) -> Result<Bytes, Exit> {
        if self.phase != Phase::Over || !sse.at_boundary() {
            return Err(Exit::Cut);
        }
        Ok(Bytes::from(std::mem::take(&mut self.last)))
    }

    /// The writer of this stream's chunks: set by [`Reading::head`], which
    /// every chunk passes before it is written.
    fn chunks(&self) -> Result<&Chunks, Exit> {
        match &self.chunks {
            Some(chunks) => Ok(chunks),
            None => protocol("a chunk before its head"),
        }
    }
}

/// Resolves once the session stops (not at a loss of its TD, which lets
/// what is under way end). The watch guard is dropped here, not held.
async fn stopped(stop: &mut watch::Receiver<Halt>) {
    let _ = stop.wait_for(|h| h.stopped.is_some()).await;
}

/// One chunk to the client, unless the session stops, the client stalls or
/// the stream's `deadline` passes: past it, a cut like the TD's silence.
async fn forward(
    out: &mpsc::Sender<Out>,
    chunk: Bytes,
    clock: &dyn StreamClock,
    stop: &mut watch::Receiver<Halt>,
    deadline: Instant,
) -> Result<(), Exit> {
    let stall = clock.now() + WRITE_STALL;
    let wait = clock.sleep_until(stall.min(deadline));
    tokio::select! {
        biased;
        () = stopped(stop) => Err(Exit::Stopped),
        sent = out.send(Out::Bytes(chunk)) => sent.map_err(|_| Exit::Gone),
        () = wait => Err(if stall < deadline { Exit::Gone } else { Exit::Cut }),
    }
}

/// The last item of a stream, given up after [`WRITE_STALL`] or at `deadline`.
async fn deliver(out: &mpsc::Sender<Out>, item: Out, clock: &dyn StreamClock, deadline: Instant) {
    let wait = clock.sleep_until((clock.now() + WRITE_STALL).min(deadline));
    tokio::select! {
        biased;
        _ = out.send(item) => {}
        () = wait => {}
    }
}

/// The client left: after [`FROZEN`] without a byte from the TD, the stream
/// it left was frozen by the host, and the session is lost with it.
fn left(now: Instant, heard: Instant) -> Exit {
    if now.saturating_duration_since(heard) > FROZEN {
        Exit::Cut
    } else {
        Exit::Gone
    }
}

/// Reads the TD's body, passing each chunk on once checked. `Ok`: final,
/// usage and `[DONE]` for the client, after the TD's body ended clean.
async fn read_stream<S: FrameSource>(
    st: &LocalState,
    source: &mut S,
    out: &mpsc::Sender<Out>,
    reading: &mut Reading,
    clock: &dyn StreamClock,
    deadline: Instant,
) -> Result<Bytes, Exit> {
    let mut stop = st.session.client.halts();
    let mut sse = SseReader::new();
    let mut events = Vec::new();
    let mut heard = clock.now();
    let mut content = heard;
    loop {
        let silence = (heard + FRAME_SILENCE)
            .min(content + CONTENT_SILENCE)
            .min(deadline);
        let read = tokio::select! {
            biased;
            () = stopped(&mut stop) => return Err(Exit::Stopped),
            () = out.closed() => return Err(left(clock.now(), heard)),
            () = clock.sleep_until(silence) => return Err(Exit::Cut),
            read = source.next_bytes() => read,
        };
        let Some(bytes) = read.map_err(|_| Exit::Cut)? else {
            return reading.end(&sse);
        };
        sse.push(&bytes, &mut events)
            .map_err(|e| Exit::Protocol(e.0))?;
        let any = !events.is_empty();
        let mut batch = events.drain(..);
        while let Some(data) = batch.next() {
            match reading.take(st, data) {
                Ok(Some(chunk)) => forward(out, chunk, clock, &mut stop, deadline).await?,
                Ok(None) => {}
                Err(exit @ (Exit::Generation | Exit::Refused(_))) => {
                    reading.error_last = batch.next().is_none() && !sse.read_past_event();
                    return Err(exit);
                }
                Err(exit) => return Err(exit),
            }
        }
        // Time spent waiting on the local client is not the TD's silence.
        heard = clock.now();
        if any {
            content = heard;
        }
        if reading.phase == Phase::Over && sse.read_past_event() {
            return protocol("bytes after [DONE]");
        }
    }
}

/// One streamed answer, from the TD's body to the local client's. A failed
/// receipt or protocol stops the session after its error event is queued; a
/// cut loses it. The TD's connection is kept after a whole stream, and after
/// its error event when its body ends there, before the client's last item
/// is queued; it is closed on every other end. Nothing is waited for past
/// `started` + [`CHAT_TIMEOUT`].
async fn relay_stream<S: FrameSource>(
    st: Arc<LocalState>,
    mut source: S,
    out: mpsc::Sender<Out>,
    include_usage: bool,
    asked: HeldAsk,
    clock: Arc<dyn StreamClock>,
    started: Instant,
) {
    let deadline = started + CHAT_TIMEOUT;
    let mut reading = Reading::new(include_usage, asked);
    let read = read_stream(&st, &mut source, &out, &mut reading, &*clock, deadline).await;
    let exit = match read {
        Ok(last) if !st.is_stopping() => {
            source.keep();
            // A final still waiting for its client when the session stops is not sent.
            let mut stop = st.session.client.halts();
            tokio::select! {
                biased;
                () = stopped(&mut stop) => {}
                () = deliver(&out, Out::Last(last), &*clock, deadline) => return,
            }
            Exit::Stopped
        }
        Ok(_) => {
            drop(source);
            Exit::Stopped
        }
        Err(Exit::Generation) if reading.error_last => {
            // As on success: the connection is back in the pool before the
            // client reads the end, so its next request can take it.
            keep_if_ended(&st, source, &*clock, deadline).await;
            Exit::Generation
        }
        Err(Exit::Refused(answer)) => {
            // As a generation's error: the session goes on, and the
            // connection is kept when the TD's body ends there.
            if reading.error_last {
                keep_if_ended(&st, source, &*clock, deadline).await;
            } else {
                drop(source);
            }
            deliver(&out, Out::Refused(answer), &*clock, deadline).await;
            return;
        }
        Err(exit) => {
            drop(source);
            exit
        }
    };
    match &exit {
        Exit::Receipt(_) | Exit::Protocol(_) => st.stop_streams(),
        Exit::Cut => st.mark_lost(),
        Exit::Gone | Exit::Generation | Exit::Refused(_) | Exit::Stopped => {}
    }
    if let Some(event) = exit.event() {
        deliver(&out, Out::Failed(event), &*clock, deadline).await;
    }
    match exit {
        Exit::Receipt(why) => st.fail(
            receipt_exit(&why),
            format!("receipt verification failed: {why}"),
        ),
        Exit::Protocol(why) => st.fail(65, format!("stream protocol: {why}")),
        _ => {}
    }
}

/// One sealed stream, from the TD's body to the local client's, frame by
/// frame and opened by neither. The relay holds it to the bytes the
/// session's cadence allows (`sealed_stream::max_wire_bytes`, or
/// `metered::max_metered_wire_bytes` when `metered`), to
/// [`FRAME_SILENCE`] between frames and to [`CHAT_TIMEOUT`] in all. A body
/// ended clean is passed on whole and its connection kept; every other end
/// breaks the client's body, so the SDK refuses the stream, and is counted
/// by its code in `/x0ne/v1/status`. Over the bound the session stops
/// (65); a TD silent, broken or still writing at the deadline loses it.
async fn relay_sealed_stream<S: FrameSource>(
    st: Arc<LocalState>,
    mut source: S,
    out: mpsc::Sender<Out>,
    clock: Arc<dyn StreamClock>,
    started: Instant,
    metered: bool,
) {
    let deadline = started + CHAT_TIMEOUT;
    let cadence = st
        .session
        .e2e
        .as_ref()
        .map_or(E2eStream::DEFAULT, |c| c.cadence);
    let bound = if metered {
        x0ne_sdk::metered::max_metered_wire_bytes(&cadence)
    } else {
        x0ne_sdk::sealed_stream::max_wire_bytes(&cadence)
    };
    match read_sealed(&st, &mut source, &out, &*clock, deadline, bound).await {
        Ok(()) => {
            source.keep();
            st.sealed.carried();
            deliver(&out, Out::End, &*clock, deadline).await;
        }
        Err(exit) => {
            drop(source);
            st.sealed.cut(exit.code(), (st.clock)());
            match exit {
                SealedExit::TooLarge(read) => st.fail(
                    65,
                    format!(
                        "sealed stream: {read} bytes from the attested VM, over the {bound} \
                         its cadence allows ({SEALED_STREAM_TOO_LARGE})"
                    ),
                ),
                SealedExit::Silent | SealedExit::TooLong | SealedExit::TdBroke => st.mark_lost(),
                SealedExit::ClientGone | SealedExit::Stopped => {}
            }
        }
    }
}

/// Reads the TD's sealed body, passing each frame on as it came, up to
/// `bound` bytes. `Ok`: the body ended clean.
async fn read_sealed<S: FrameSource>(
    st: &LocalState,
    source: &mut S,
    out: &mpsc::Sender<Out>,
    clock: &dyn StreamClock,
    deadline: Instant,
    bound: usize,
) -> Result<(), SealedExit> {
    let mut stop = st.session.client.halts();
    let mut heard = clock.now();
    let mut read = 0usize;
    loop {
        let silence = (heard + FRAME_SILENCE).min(deadline);
        let next = tokio::select! {
            biased;
            () = stopped(&mut stop) => return Err(SealedExit::Stopped),
            () = out.closed() => {
                // Frozen by the host when the client left: lost, as a plain stream.
                return Err(if clock.now().saturating_duration_since(heard) > FROZEN {
                    SealedExit::Silent
                } else {
                    SealedExit::ClientGone
                });
            }
            () = clock.sleep_until(silence) => {
                return Err(if silence >= deadline {
                    SealedExit::TooLong
                } else {
                    SealedExit::Silent
                });
            }
            next = source.next_bytes() => next,
        };
        let Some(bytes) = next.map_err(|_| SealedExit::TdBroke)? else {
            return Ok(());
        };
        read = read.saturating_add(bytes.len());
        if read > bound {
            return Err(SealedExit::TooLarge(read));
        }
        forward(out, bytes, clock, &mut stop, deadline)
            .await
            .map_err(|e| match e {
                Exit::Stopped => SealedExit::Stopped,
                Exit::Cut => SealedExit::TooLong,
                _ => SealedExit::ClientGone,
            })?;
        heard = clock.now();
    }
}

/// The TD's body after its error event: kept for the next request if it
/// ends within [`ERROR_END`] and by `deadline`, closed if anything else
/// comes first.
async fn keep_if_ended<S: FrameSource>(
    st: &LocalState,
    mut source: S,
    clock: &dyn StreamClock,
    deadline: Instant,
) {
    let mut stop = st.session.client.halts();
    let ended = tokio::select! {
        biased;
        () = stopped(&mut stop) => false,
        () = clock.sleep_until((clock.now() + ERROR_END).min(deadline)) => false,
        read = source.next_bytes() => matches!(read, Ok(None)),
    };
    if ended {
        source.keep();
    }
}

/// A chat request, and the post of a model owner's key, takes its place at
/// the relay ([`LocalState::admit`]) at its head, before a byte of its body
/// is read, and holds it until its local body ends ([`Holding`]), whatever
/// that answer is: with no place left it is told busy at once
/// ([`busy_or_not_serving`]), its body unread. Every wait of the request, its
/// body included, is in that place, and ends when the session stops or
/// loses its TD ([`Received`]), with the session's own answer. Until
/// 2026-12-13 a request took its place once its body was checked, and the
/// bytes it announced were counted apart (256 MiB in all): a body waited
/// for its check outside the line.
///
/// A body not whole [`BODY_WITHIN`] after the request's head is cut: the
/// request is answered 408, and hyper closes the connection of a body left
/// unread.
async fn receiving(
    State(st): State<Arc<LocalState>>,
    mut req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    use hyper::body::Body as _;
    let Some(place) = st.admit() else {
        return busy_or_not_serving(&st);
    };
    req.extensions_mut().insert(place.clone());
    let cut = Arc::new(AtomicBool::new(false));
    let halted_at = Arc::new(AtomicBool::new(false));
    let by = Instant::now() + BODY_WITHIN;
    let mut halt = st.session.client.halts();
    let halts = async move {
        // The session gone with its stop's value: nothing to wait for.
        if halt.wait_for(Halt::halted).await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    let req = req.map(|inner| {
        Body::new(Received {
            ended: inner.is_end_stream(),
            inner,
            by,
            late: Box::pin(tokio::time::sleep_until(by)),
            cut: cut.clone(),
            halts: Box::pin(halts),
            halted: halted_at.clone(),
        })
    });
    let answer = next.run(req).await;
    // What ended the body's wait is the request's answer, the session's
    // halt before the body's time; and whatever the answer, it holds the
    // request's place until it is out.
    let answer = if halted_at.load(Ordering::SeqCst) {
        halted(&st)
    } else if cut.load(Ordering::SeqCst) {
        let late = crate::openai::error::BodyLate(BODY_WITHIN);
        error(StatusCode::REQUEST_TIMEOUT, late.to_string())
    } else {
        answer
    };
    answer.map(|body| {
        Body::new(Holding {
            body,
            _place: place,
        })
    })
}

/// What a body's reader gets when the session stopped or lost its TD as the
/// body came ([`Received`]): [`receiving`] then answers for the session.
#[derive(Debug)]
struct BodyHalted;

impl std::fmt::Display for BodyHalted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the session stopped or lost its attested VM as the request body came")
    }
}

impl std::error::Error for BodyHalted {}

/// A request's body as [`receiving`] passes it on: `inner` while the
/// session has not halted and its time `by` has not come; then one
/// [`BodyHalted`], `halted` set, or one
/// [`BodyLate`](crate::openai::error::BodyLate), `cut` set. The halt and
/// the time are looked at before each frame is given, the halt first: a
/// frame that is there once the session halted or the time has passed is
/// not given, so a body completed late is cut and not taken whole. A body
/// that `ended`, whole or in error, is no longer timed nor watched. Until
/// 2026-12-13 the wait for a body was the one wait of a request that a
/// stop or a loss did not end: it kept its buffer and its place until the
/// body ended or its 30 s.
struct Received {
    inner: Body,
    by: Instant,
    /// Wakes the reader at `by`.
    late: Pin<Box<tokio::time::Sleep>>,
    ended: bool,
    cut: Arc<AtomicBool>,
    /// Wakes the reader when the session stops or loses its TD.
    halts: Pin<Box<dyn Future<Output = ()> + Send>>,
    halted: Arc<AtomicBool>,
}

impl Received {
    /// The body's time came before its end: cut.
    fn cut(&mut self) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        self.ended = true;
        self.cut.store(true, Ordering::SeqCst);
        let late = crate::openai::error::BodyLate(BODY_WITHIN);
        Poll::Ready(Some(Err(axum::Error::new(late))))
    }

    /// The session halted before the body's end: nothing more of it is read.
    fn halt(&mut self) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        self.ended = true;
        self.halted.store(true, Ordering::SeqCst);
        Poll::Ready(Some(Err(axum::Error::new(BodyHalted))))
    }
}

impl hyper::body::Body for Received {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        if !self.ended {
            if self.halts.as_mut().poll(cx).is_ready() {
                return self.halt();
            }
            if Instant::now() >= self.by {
                return self.cut();
            }
        }
        match Pin::new(&mut self.inner).poll_frame(cx) {
            Poll::Ready(frame) => {
                if !matches!(frame, Some(Ok(_))) || self.inner.is_end_stream() {
                    self.ended = true;
                }
                Poll::Ready(frame)
            }
            // Woken at its time.
            Poll::Pending if !self.ended && self.late.as_mut().poll(cx).is_ready() => self.cut(),
            Poll::Pending => Poll::Pending,
        }
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.inner.size_hint()
    }
}

pub fn router(state: Arc<LocalState>) -> Router {
    crate::server::withhold_at_entry();
    Router::new()
        .route("/v1/models", get(models))
        .route(
            "/v1/chat/completions",
            post(chat).layer(axum::middleware::from_fn_with_state(
                state.clone(),
                receiving,
            )),
        )
        .route("/x0ne/v1/status", get(status))
        .route("/x0ne/v1/attestation", get(attestation))
        .route("/v2/e2e/key", get(e2e_key))
        .route(
            "/v2/e2e/chat",
            post(e2e_chat).layer(axum::middleware::from_fn_with_state(
                state.clone(),
                receiving,
            )),
        )
        .route("/v2/e2e/collateral", get(e2e_collateral))
        .route(
            "/v2/model-key/recipient",
            get(owner_recipient)
                .layer(axum::middleware::from_fn_with_state(
                    state.clone(),
                    receiving,
                ))
                .layer(axum::middleware::from_fn_with_state(
                    state.clone(),
                    owner_release_only,
                )),
        )
        .route(
            "/v2/model-key",
            post(owner_model_key)
                .layer(axum::middleware::from_fn_with_state(
                    state.clone(),
                    receiving,
                ))
                .layer(axum::middleware::from_fn_with_state(
                    state.clone(),
                    owner_release_only,
                )),
        )
        .layer(axum::middleware::from_fn_with_state(state.clone(), guard))
        .with_state(state)
        .layer(axum::middleware::from_fn(arrived))
        .layer(axum::middleware::from_fn(crate::server::isolate_panics))
        .layer(axum::middleware::map_response(no_blind_retry))
}

pub struct LocalServer {
    pub listen: std::net::SocketAddr,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<()>,
    state: Option<Arc<LocalState>>,
}

impl LocalServer {
    /// Streams told to stop, then the server; connections still open after
    /// [`STOP_WAIT`] (a client that does not read) are no longer waited for.
    pub async fn stop(mut self) {
        if let Some(st) = &self.state {
            st.stop_streams();
        }
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        if tokio::time::timeout(STOP_WAIT, &mut self.task)
            .await
            .is_err()
        {
            self.task.abort();
        }
    }
}

/// Bind `listen` (loopback only) and serve until stopped.
pub async fn start(state: Arc<LocalState>, listen: &str) -> Result<LocalServer, String> {
    crate::server::withhold_at_entry();
    let addr = parse_listen(listen)?;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| format!("bind {addr}: {e}"))?;
    let listen = listener.local_addr().map_err(|e| e.to_string())?;
    state.port.store(listen.port(), Ordering::SeqCst);
    let app = router(state.clone());
    Ok(serve(listener, listen, app, Some(state)))
}

fn serve(
    listener: tokio::net::TcpListener,
    listen: std::net::SocketAddr,
    app: Router,
    state: Option<Arc<LocalState>>,
) -> LocalServer {
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    // A connection has `server::HEAD_TIMEOUT` to send each request head, and
    // [`WRITE_STALL`] to take one more byte of an answer that waits on it:
    // one that stops reading is dropped with its answer, which gives back
    // the TD's lane the answer holds ([`Turn::holds`]).
    let task = tokio::spawn(crate::server::serve_http_dropping_stalled(
        listener,
        app,
        crate::server::HEAD_TIMEOUT,
        WRITE_STALL,
        async move {
            let _ = rx.await;
        },
    ));
    LocalServer {
        listen,
        shutdown: Some(tx),
        task,
        state,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_loopback_binds() {
        assert!(parse_listen("127.0.0.1:8478").is_ok());
        assert!(parse_listen("[::1]:8478").is_ok());
        assert!(parse_listen("0.0.0.0:8478")
            .unwrap_err()
            .contains("loopback"));
        assert!(parse_listen("203.0.113.2:8478")
            .unwrap_err()
            .contains("loopback"));
        assert!(
            parse_listen("localhost:8478").is_err(),
            "a name is not an address"
        );
    }

    #[cfg(unix)]
    #[test]
    fn the_key_file_is_0600_in_a_0700_directory() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let p = write_key_file(dir.path(), &[0xab; 32]).unwrap();
        assert_eq!(
            std::fs::metadata(&p).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            std::fs::metadata(p.parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::read_to_string(&p).unwrap(),
            format!("{}\n", "ab".repeat(32))
        );
        // Written again: replaced, same mode.
        let p2 = write_key_file(dir.path(), &[0xcd; 32]).unwrap();
        assert_eq!(p, p2);
        assert_eq!(
            std::fs::read_to_string(&p2).unwrap(),
            format!("{}\n", "cd".repeat(32))
        );
    }

    /// SECURITY: the key's directories are the caller's own, or nothing is
    /// written: a directory that lets others in, a symbolic link (to a
    /// directory the caller owns, even), a runtime directory that is a link,
    /// and one owned by another account are refused before the key exists. A
    /// failure: the bearer written where another account can read or swap it
    /// (`/tmp/x0ne-engine-<uid>` made ahead of the relay).
    #[cfg(unix)]
    #[test]
    fn a_key_directory_that_is_not_the_callers_own_is_refused() {
        use std::os::unix::fs::PermissionsExt;
        let refused = |runtime: &Path, says: &str| {
            let e = write_key_file(runtime, &[0xab; 32]).expect_err("a key written");
            assert!(e.contains(says), "{e}");
            assert!(!runtime.join(SUBDIR).join(KEY_FILE_NAME).exists(), "{e}");
        };
        // A symbolic link to a 0700 directory of the caller's.
        let base = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), base.path().join(SUBDIR)).unwrap();
        refused(base.path(), "symbolic link");
        assert!(!elsewhere.path().join(KEY_FILE_NAME).exists());
        // Made ahead with a mode that lets others in.
        let base = tempfile::tempdir().unwrap();
        std::fs::create_dir(base.path().join(SUBDIR)).unwrap();
        std::fs::set_permissions(
            base.path().join(SUBDIR),
            std::fs::Permissions::from_mode(0o777),
        )
        .unwrap();
        refused(base.path(), "mode 777");
        // The runtime directory itself a link (the fallback under /tmp).
        let base = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), base.path().join("run")).unwrap();
        refused(&base.path().join("run"), "symbolic link");
        // Writable by others: another account could swap what is inside.
        let base = tempfile::tempdir().unwrap();
        std::fs::set_permissions(base.path(), std::fs::Permissions::from_mode(0o777)).unwrap();
        refused(base.path(), "mode 777");
        // Another account's: the same checks under a uid that is not the owner's.
        let base = tempfile::tempdir().unwrap();
        std::fs::set_permissions(base.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let meta = std::fs::symlink_metadata(base.path()).unwrap();
        let mine = std::os::unix::fs::MetadataExt::uid(&meta);
        let e = foreign_dir(base.path(), &meta, mine.wrapping_add(1), true)
            .expect("another account's directory accepted");
        assert!(e.contains("owned by uid"), "{e}");
        assert!(foreign_dir(base.path(), &meta, mine, true).is_none());
    }

    #[test]
    fn constant_time_eq_compares_lengths_and_bytes() {
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"ab"));
        assert!(!constant_time_eq(b"", b"abc"));
    }

    mod streams {
        use super::super::*;
        use crate::binding::SessionIdentity;
        use crate::remote_verify::BodyBroke;
        use crate::stream::tests::ByHand;
        use crate::stream::{Event, Finale, SseBody};
        use std::collections::VecDeque;
        use std::sync::atomic::AtomicUsize;
        use std::sync::atomic::Ordering::SeqCst;
        use tokio::sync::mpsc::{unbounded_channel, UnboundedSender};
        use tokio::sync::Notify;

        // -- the busy wait ------------------------------------------------

        /// One answer of the TD to [`in_turn`]: `Ok("busy")` its busy 503,
        /// another `Ok` the answer, an `Err` a send that got none.
        type Said = Result<&'static str, TdError>;

        /// A new connection the TD's quote limits refused, with this
        /// `Retry-After`.
        fn quote_refused(retry_after: Option<u32>) -> Said {
            Err(TdError::Busy {
                why: "/v2/attestation/session answered 429 Too Many Requests".into(),
                retry_after,
            })
        }

        /// [`in_turn`] for a request that came another way than the
        /// router: a place taken now, or the busy 503 at once; its `caller`
        /// and its wait's end `give_up`. The place comes back with the turn:
        /// it is held until the request ends.
        async fn in_turn_at<'c, T, Fut>(
            st: &LocalState,
            caller: Option<&'c crate::server::Caller>,
            give_up: Instant,
            body_len: impl Fn() -> usize,
            send: impl FnMut(HandOver<'c>) -> Fut,
            again: impl Fn(&T) -> Again,
        ) -> Result<(Turn, T, Place), Response>
        where
            Fut: Future<Output = T>,
        {
            let Some(place) = st.admit() else {
                return Err(busy_in_line());
            };
            let by = HandOver::before(give_up).asked_by(caller);
            let (turn, said) = in_turn(st, &place, by, body_len, send, again).await?;
            Ok((turn, said, place))
        }

        /// [`in_turn`] for a request of `body_len` bytes that waits
        /// `wait_at_most`, the TD answering `script` in order and its last
        /// answer from then on: when each send left, in ms from the call,
        /// and what the caller got (`Err`: the status of the relay's own
        /// refusal).
        async fn sent_at(
            body_len: usize,
            wait_at_most: Duration,
            script: &[Said],
        ) -> (Vec<u128>, Result<Said, u16>) {
            let (st, _fatal) = state(&identity());
            let t0 = Instant::now();
            let sends = std::sync::Mutex::new(Vec::new());
            let got = in_turn_at(
                &st,
                None,
                t0 + wait_at_most,
                || body_len,
                |by: HandOver<'_>| {
                    assert_eq!(
                        by.not_after(),
                        t0 + wait_at_most,
                        "each send gets the wait's end"
                    );
                    let mut sends = sends.lock().unwrap();
                    sends.push(t0.elapsed().as_millis());
                    std::future::ready(script[(sends.len() - 1).min(script.len() - 1)].clone())
                },
                |said: &Said| td_again(said, |s| *s == "busy"),
            )
            .await;
            let got = got
                .map(|(_, said, _)| said)
                .map_err(|r| r.status().as_u16());
            (sends.into_inner().unwrap(), got)
        }

        /// The waits between the sends of a request the TD answers busy
        /// follow its body: 100 ms each up to 64 KiB; for a larger one
        /// 100 ms, then twice the wait before, up to 1 s.
        #[test]
        fn a_busy_request_waits_more_between_sends_the_larger_its_body() {
            let waits = |body_len| {
                let mut pace = BusyPace::of(body_len);
                (0..6)
                    .map(|_| pace.after_busy().as_millis())
                    .collect::<Vec<_>>()
            };
            assert_eq!(waits(TD_BUSY_LARGE_BODY), [100; 6]);
            assert_eq!(
                waits(TD_BUSY_LARGE_BODY + 1),
                [100, 200, 400, 800, 1000, 1000]
            );
            assert_eq!(waits(1 << 20), [100, 200, 400, 800, 1000, 1000]);
        }

        /// A request the TD keeps answering busy is sent again at its pace
        /// and never once its wait has run out: a 64 KiB body every 100 ms
        /// over a wait of 1 s, a 1 MiB body at 0, 100, 300, 700 and 1500 ms
        /// over a wait of 2.5 s, nothing at the end of either; the caller
        /// gets the TD's last busy answer. Paused clock.
        #[tokio::test(start_paused = true)]
        async fn a_busy_request_is_sent_again_at_its_pace_until_its_wait() {
            let busy: &[Said] = &[Ok("busy")];
            let (sends, got) = sent_at(64 * 1024, Duration::from_secs(1), busy).await;
            assert_eq!(sends, (0..10).map(|i| i * 100).collect::<Vec<u128>>());
            assert_eq!(got, Ok(Ok("busy")));
            let (sends, got) = sent_at(1 << 20, Duration::from_millis(2500), busy).await;
            assert_eq!(sends, [0, 100, 300, 700, 1500]);
            assert_eq!(got, Ok(Ok("busy")));
        }

        /// A new connection the TD's quote limits refuse is waited out
        /// where it is opened (`TdClient::checked`), within the request's
        /// wait, and reaches [`in_turn`] from no chat. One that does reach
        /// it, from a send that waits out nothing, is that send's answer,
        /// as any other failed send: passed on and not sent again, first
        /// or after a busy answer. Paused clock.
        #[tokio::test(start_paused = true)]
        async fn a_quote_refusal_that_reaches_the_turn_is_an_answer_not_sent_again() {
            let minute = Duration::from_secs(60);
            let script = [quote_refused(Some(1)), Ok("answer")];
            let (sends, got) = sent_at(1024, minute, &script).await;
            assert_eq!(sends, [0]);
            assert_eq!(got, Ok(quote_refused(Some(1))));
            let script = [Ok("busy"), quote_refused(Some(2)), Ok("answer")];
            let (sends, got) = sent_at(1024, minute, &script).await;
            assert_eq!(sends, [0, 100]);
            assert_eq!(got, Ok(quote_refused(Some(2))));
        }

        /// A send not handed to a connection before the wait's end
        /// ([`TdError::Late`]) is answered as if the wait had run out before
        /// it: the relay's busy 503 when it was the first send, the TD's last
        /// busy answer after one. No send follows it. Paused clock.
        #[tokio::test(start_paused = true)]
        async fn a_send_too_late_to_be_handed_over_ends_the_wait() {
            let minute = Duration::from_secs(60);
            let (sends, got) = sent_at(1024, minute, &[Err(TdError::Late)]).await;
            assert_eq!(sends, [0]);
            assert_eq!(got, Err(503));
            let script = [Ok("busy"), Err(TdError::Late), Ok("answer")];
            let (sends, got) = sent_at(1024, minute, &script).await;
            assert_eq!(sends, [0, 100]);
            assert_eq!(got, Ok(Ok("busy")));
        }

        std::thread_local! {
            /// The lanes the next [`build`] on this thread says its TD named.
            static LANES: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
            /// The next [`build_on`] on this thread is of a TD that has not
            /// said ready yet: its limits are not known.
            static UNREADY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            /// The model the next [`build_on`] on this thread names: `m` when none.
            static MODEL_NAME: std::cell::Cell<Option<&'static str>> =
                const { std::cell::Cell::new(None) };
            /// The catalog's model whose digest the next [`build_on`] on this thread reports:
            /// [`digest`] when none.
            static MODEL_FILES: std::cell::Cell<Option<&'static str>> =
                const { std::cell::Cell::new(None) };
        }

        /// [`state`], its TD having named `lanes` in its `/v2/ready`.
        fn state_of_lanes(lanes: Option<u32>) -> (Arc<LocalState>, Fatal) {
            LANES.with(|l| l.set(lanes));
            let built = state(&identity());
            LANES.with(|l| l.set(None));
            built
        }

        /// SECURITY, the relay's lanes: a TD that names 4
        /// lanes gets 4 requests at once, the 5th waiting for a turn; a TD that
        /// names none, one built before its batch, gets one at a time, as
        /// before; the lanes are given once, however many requests ask. A
        /// failure is a batching TD served one at a time, or an older TD sent
        /// requests it would answer busy.
        #[tokio::test]
        async fn the_relay_gives_the_td_as_many_turns_as_its_lanes() {
            for (lanes, at_once) in [(Some(4), 4usize), (None, 1), (Some(1), 1), (Some(0), 1)] {
                let (st, _fatal) = state_of_lanes(lanes);
                let entered = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let open = Arc::new(tokio::sync::Notify::new());
                let mut tasks = Vec::new();
                for _ in 0..at_once + 1 {
                    let (st, entered, open) = (st.clone(), entered.clone(), open.clone());
                    tasks.push(tokio::spawn(async move {
                        let got = in_turn_at(
                            &st,
                            None,
                            Instant::now() + Duration::from_secs(60),
                            || 1024,
                            |_| {
                                let (entered, open) = (entered.clone(), open.clone());
                                async move {
                                    entered.fetch_add(1, Ordering::SeqCst);
                                    open.notified().await;
                                    "answer"
                                }
                            },
                            |_: &&str| Again::No,
                        )
                        .await;
                        got.map(|(_, said, _)| said).ok()
                    }));
                }
                let deadline = Instant::now() + Duration::from_secs(10);
                while entered.load(Ordering::SeqCst) < at_once && Instant::now() < deadline {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
                assert_eq!(entered.load(Ordering::SeqCst), at_once, "{lanes:?}");
                loop {
                    open.notify_waiters();
                    if tasks.iter().all(tokio::task::JoinHandle::is_finished) {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                for t in tasks {
                    assert_eq!(t.await.unwrap(), Some("answer"), "{lanes:?}");
                }
                assert_eq!(entered.load(Ordering::SeqCst), at_once + 1, "{lanes:?}");
                assert_eq!(st.td_turn.available_permits(), at_once, "{lanes:?}");
            }
        }

        /// SECURITY (I3, the bound on what the relay holds): a
        /// TD that names more lanes than 32 gets 32 turns, and the places of
        /// 32 lanes, 160, whatever it names: the places bound what the relay
        /// holds (`P × (L + 33 KiB)`, docs/limitations.md), so a TD's
        /// `/v2/ready` must not widen that bound past 326 MiB of chat bodies
        /// and 646 MiB of sealed ones. 32 and fewer are given as named. A
        /// failure is a relay whose memory a TD's announcement sets.
        #[tokio::test]
        async fn a_td_that_names_more_lanes_than_32_gets_32() {
            for (named, given) in [
                (Some(256), 32usize),
                (Some(u32::MAX), 32),
                (Some(33), 32),
                (Some(32), 32),
                (Some(31), 31),
                (Some(16), 16),
            ] {
                let (st, _fatal) = state_of_lanes(named);
                assert_eq!(td_lanes(st.session.limits()), given, "{named:?}");
                let place = st.admit().expect("a place");
                assert_eq!(st.td_turn.available_permits(), given, "{named:?}");
                let places = given + (4 * given).max(64);
                assert_eq!(line_places(given), places, "{named:?}");
                assert_eq!(
                    st.td_line.available_permits(),
                    places - 1,
                    "{named:?}: the places of {given} lanes, one taken"
                );
                drop(place);
            }
            assert_eq!(line_places(32), 160);
        }

        /// A send not handed to a connection because its caller had left
        /// ([`TdError::Left`]) ends the request: no send follows it, on a
        /// first send as after a busy answer, the relay's own 503 is its
        /// answer, which nobody reads, and the turn is free. Paused clock.
        #[tokio::test(start_paused = true)]
        async fn a_send_whose_caller_left_before_the_hand_over_frees_the_turn() {
            for (script, sent) in [
                (&[Err(TdError::Left), Ok("answer")][..], &[0][..]),
                (&[Ok("busy"), Err(TdError::Left), Ok("answer")], &[0, 100]),
            ] {
                let (st, _fatal) = state(&identity());
                let t0 = Instant::now();
                let sends = std::sync::Mutex::new(Vec::new());
                let got = in_turn_at(
                    &st,
                    None,
                    t0 + Duration::from_secs(60),
                    || 1024,
                    |_| {
                        let mut sends = sends.lock().unwrap();
                        sends.push(t0.elapsed().as_millis());
                        std::future::ready(script[sends.len() - 1].clone())
                    },
                    |said: &Said| td_again(said, |s| *s == "busy"),
                )
                .await;
                let refused = got
                    .map(|(_, said, _)| said)
                    .expect_err("no answer of the TD");
                assert_eq!(refused.status(), 503);
                assert_eq!(sends.into_inner().unwrap(), sent);
                assert_eq!(st.td_turn.available_permits(), 1, "the turn is free");
            }
        }

        // -- the line for a lane -------------------------------------------

        /// What a request asked through [`in_turn`] on `st` got: the TD's
        /// answer once `open` let its send end, or the relay's refusal.
        /// `entered` counts the sends begun.
        fn asks(
            st: &Arc<LocalState>,
            entered: &Arc<AtomicUsize>,
            open: &Arc<Notify>,
        ) -> tokio::task::JoinHandle<Result<&'static str, Response>> {
            let (st, entered, open) = (st.clone(), entered.clone(), open.clone());
            tokio::spawn(async move {
                let got = in_turn_at(
                    &st,
                    None,
                    Instant::now() + Duration::from_secs(60),
                    || 1024,
                    |_| {
                        let (entered, open) = (entered.clone(), open.clone());
                        async move {
                            entered.fetch_add(1, SeqCst);
                            open.notified().await;
                            "answer"
                        }
                    },
                    |_: &&str| Again::No,
                )
                .await;
                got.map(|(_, said, _)| said)
            })
        }

        /// The relay's busy 503 as a caller reads it: `Retry-After` and the
        /// error's `code` and `message`.
        async fn busy_said(refused: Response) -> (u16, Option<String>, String, String) {
            let status = refused.status().as_u16();
            let retry_after = refused
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .map(|v| v.to_str().unwrap().to_string());
            let body = axum::body::to_bytes(refused.into_body(), 1 << 20)
                .await
                .unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            let said = |field: &str| {
                body["error"][field]
                    .as_str()
                    .unwrap_or_default()
                    .to_string()
            };
            (status, retry_after, said("code"), said("message"))
        }

        /// SECURITY (availability of the relay, its memory): the requests
        /// that wait for a lane are counted, and one more is told busy at
        /// once instead of waiting with its body. With one lane, 64 requests
        /// wait behind the one in its turn and the 65th gets the relay's
        /// busy 503 (`Retry-After: 5`, `code: "busy"`, the TD's text) with
        /// no time passed; with 16 lanes the same at 64 and 65; with 32
        /// lanes at 128 and 129: four waiters a lane, 64 at least. Then the
        /// turns end, every request that waited is answered, the lanes are
        /// all free, and the line takes requests again. Paused clock. A
        /// failure is a line without an end: each waiter holds its whole
        /// body, up to 2 MiB on `/v1/chat/completions`, for up to 120 s,
        /// and a caller who keeps sending fills the relay's memory. Until
        /// 2026-12-11 the lanes bounded what went to the TD, and nothing
        /// bounded what waited for them.
        #[tokio::test(start_paused = true)]
        async fn the_line_for_a_lane_takes_its_waiters_and_tells_the_next_busy_at_once() {
            for (lanes, turns, waiters) in [
                (None, 1usize, 64usize),
                (Some(16), 16, 64),
                (Some(32), 32, 128),
            ] {
                let (st, _fatal) = state_of_lanes(lanes);
                let entered = Arc::new(AtomicUsize::new(0));
                let open = Arc::new(Notify::new());
                let mut asked = Vec::new();
                for _ in 0..turns + waiters {
                    asked.push(asks(&st, &entered, &open));
                    // One at a time: the first `turns` take the lanes.
                    settle().await;
                }
                assert_eq!(entered.load(SeqCst), turns, "{lanes:?}: one send a lane");
                let waiting = asked.iter().filter(|t| !t.is_finished()).count();
                assert_eq!(
                    waiting,
                    turns + waiters,
                    "{lanes:?}: a request within the line was answered or refused"
                );
                assert_eq!(
                    st.in_line(),
                    turns + waiters,
                    "{lanes:?}: the relay's count"
                );
                // One more than the line takes.
                let began = Instant::now();
                let refused = asks(&st, &entered, &open)
                    .await
                    .unwrap()
                    .expect_err("one more waiter than the line takes was let in");
                assert_eq!(
                    began.elapsed(),
                    Duration::ZERO,
                    "{lanes:?}: the refusal took time"
                );
                assert_eq!(
                    busy_said(refused).await,
                    (
                        503,
                        Some("5".to_string()),
                        crate::server::BUSY_CODE.to_string(),
                        crate::server::BUSY_MESSAGE.to_string()
                    ),
                    "{lanes:?}"
                );
                assert_eq!(entered.load(SeqCst), turns, "{lanes:?}");
                assert!(
                    asked.iter().all(|t| !t.is_finished()),
                    "{lanes:?}: the refusal ended a request of the line"
                );
                assert_eq!(
                    st.in_line(),
                    turns + waiters,
                    "{lanes:?}: the refused request kept a place"
                );
                // The turns end: everyone who waited is answered.
                loop {
                    open.notify_waiters();
                    if asked.iter().all(tokio::task::JoinHandle::is_finished) {
                        break;
                    }
                    settle().await;
                }
                for t in asked {
                    assert_eq!(t.await.unwrap().ok(), Some("answer"), "{lanes:?}");
                }
                assert_eq!(entered.load(SeqCst), turns + waiters, "{lanes:?}");
                assert_eq!(st.td_turn.available_permits(), turns, "{lanes:?}");
                assert_eq!(st.in_line(), 0, "{lanes:?}: a place of the line kept");
                // The line is open again.
                let again = asks(&st, &entered, &open);
                settle().await;
                open.notify_waiters();
                assert_eq!(again.await.unwrap().ok(), Some("answer"), "{lanes:?}");
            }
        }

        /// How a drawn caller of the relay ends.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Ends {
            /// It reads its answer, which takes this long in its turn.
            Reads(Duration),
            /// It hangs up this long after it asked, in the line or in its
            /// turn.
            Leaves(Duration),
            /// It stops reading in its turn: the relay cuts it, and takes
            /// its lane back, [`WRITE_STALL`] after.
            Stops,
        }

        /// What became of a drawn caller.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Became {
            /// In its turn, then gone as it [`Ends`].
            Served,
            /// Told busy at once: the line was full.
            NoPlace,
            /// Told busy at the end of its wait, still in the line.
            WaitedOut,
            /// Gone from the line: it had hung up.
            LeftTheLine,
        }

        /// SECURITY (availability of the relay): the lanes and the line
        /// over drawn schedules. 1, 2 or 4 lanes; 2 to 4 bursts of callers,
        /// each of up to 20 more than the lanes and their line take, sent
        /// at one instant, up to 20 s apart; one caller in ten hangs up
        /// within 3 s, in the line or in its turn, and up to two stop
        /// reading in their turn and are cut at [`WRITE_STALL`]. Whatever
        /// the draw: (1) never more requests in their turn than lanes; (2)
        /// never more in their turn or in the line than the lanes and
        /// [`waiters_at_most`] them, counted by the relay at each arrival;
        /// (3) a caller is told busy at once exactly when the line is full
        /// as it arrives, with no time passed, and otherwise only at the
        /// end of its own wait, to the millisecond; (4) the turns go in the
        /// order the callers came; (5) once all have ended, every lane and
        /// every place of the line is back. Paused clock; a failure prints
        /// its seed. A failure is a lane or a place that a caller who left,
        /// stopped or was refused still holds, a line longer than its
        /// bound, or a caller who waits behind one who came later.
        #[tokio::test(start_paused = true)]
        async fn the_lanes_and_the_line_hold_over_drawn_schedules() {
            let cases = 16
                * std::env::var("X0NE_PROP_DEEP")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(1);
            let wait = TD_BUSY_WAIT_AT_MOST;
            let millis = |n: usize| Duration::from_millis(u64::try_from(n).unwrap());
            for seed in 0..cases as u64 {
                let mut rng = crate::prop_kit_tests::Rng::new(0xB2_1588_1000 + seed);
                let lanes = *rng.pick(&[1usize, 2, 4]);
                let places = lanes + waiters_at_most(lanes);
                let (st, _fatal) = state_of_lanes(Some(u32::try_from(lanes).unwrap()));
                let mut drawn = Vec::new();
                let (mut at, mut stops) = (Duration::ZERO, 0);
                for _ in 0..rng.between(2, 4) {
                    for _ in 0..rng.between(1, places + 20) {
                        let ends = if rng.chance(1, 10) {
                            Ends::Leaves(millis(rng.below(3000)))
                        } else if stops < 2 && rng.chance(1, 40) {
                            stops += 1;
                            Ends::Stops
                        } else {
                            Ends::Reads(millis(rng.between(20, 500)))
                        };
                        drawn.push((at, ends));
                    }
                    at += millis(rng.below(20_000));
                }
                let came = Arc::new(AtomicUsize::new(0));
                let in_turn_now = Arc::new(AtomicUsize::new(0));
                let most_in_turn = Arc::new(AtomicUsize::new(0));
                let turns = Arc::new(std::sync::Mutex::new(Vec::new()));
                let t0 = Instant::now();
                let mut callers = Vec::new();
                for &(at, ends) in &drawn {
                    let st = st.clone();
                    let (came, turns) = (came.clone(), turns.clone());
                    let (in_turn_now, most_in_turn) = (in_turn_now.clone(), most_in_turn.clone());
                    callers.push(tokio::spawn(async move {
                        tokio::time::sleep_until(t0 + at).await;
                        // No await from here to the call: the order of the calls.
                        let nth = came.fetch_add(1, SeqCst);
                        let ahead = st.in_line();
                        let arrived = Instant::now();
                        let caller = crate::server::Caller::default();
                        if let Ends::Leaves(after) = ends {
                            let caller = caller.clone();
                            tokio::spawn(async move {
                                tokio::time::sleep_until(arrived + after).await;
                                caller.leaves();
                            });
                        }
                        let got = in_turn_at(
                            &st,
                            Some(&caller),
                            arrived + wait,
                            || 1024,
                            |_| {
                                turns.lock().unwrap().push(nth);
                                let now = in_turn_now.fetch_add(1, SeqCst) + 1;
                                most_in_turn.fetch_max(now, SeqCst);
                                std::future::ready(())
                            },
                            |_: &()| Again::No,
                        )
                        .await;
                        let waited = arrived.elapsed();
                        let became = match got {
                            Ok((turn, (), place)) => {
                                let until = match ends {
                                    Ends::Reads(takes) => Instant::now() + takes,
                                    Ends::Leaves(after) => arrived + after,
                                    Ends::Stops => Instant::now() + WRITE_STALL,
                                };
                                tokio::time::sleep_until(until).await;
                                in_turn_now.fetch_sub(1, SeqCst);
                                drop(turn);
                                drop(place);
                                Became::Served
                            }
                            Err(refused) => {
                                assert_eq!(refused.status(), 503, "seed {seed}: caller {nth}");
                                if waited.is_zero() && ahead >= places {
                                    Became::NoPlace
                                } else if waited == wait {
                                    Became::WaitedOut
                                } else {
                                    Became::LeftTheLine
                                }
                            }
                        };
                        (nth, ends, ahead, waited, became)
                    }));
                }
                let mut became = Vec::new();
                for caller in callers {
                    became.push(caller.await.unwrap());
                }
                let said = |what: &str| format!("seed {seed}, {lanes} lanes: {what}");
                assert!(
                    most_in_turn.load(SeqCst) <= lanes,
                    "{}",
                    said("more requests in their turn than lanes")
                );
                for &(nth, ends, ahead, waited, end) in &became {
                    let caller =
                        format!("caller {nth} ({ends:?}), {ahead} ahead, after {waited:?}");
                    assert!(
                        ahead <= places,
                        "{}: {caller}",
                        said("a line past its bound")
                    );
                    assert_eq!(
                        end == Became::NoPlace,
                        ahead == places,
                        "{}: {caller}",
                        said("told busy at once with a place left, or let into a full line")
                    );
                    if end == Became::LeftTheLine {
                        let Ends::Leaves(after) = ends else {
                            panic!("{}: {caller}", said("gone from the line, who had not left"));
                        };
                        assert!(
                            waited >= after && waited <= after + TD_BUSY_RETRY_EVERY,
                            "{}: {caller}",
                            said("gone from the line at another time than it left")
                        );
                    }
                }
                let turns = turns.lock().unwrap();
                assert!(
                    turns.windows(2).all(|pair| pair[0] < pair[1]),
                    "{}: {turns:?}",
                    said("a turn went to a caller who came later")
                );
                let served = became.iter().filter(|b| b.4 == Became::Served).count();
                assert_eq!(turns.len(), served, "{}", said("a turn with no caller"));
                assert_eq!(
                    st.td_turn.available_permits(),
                    lanes,
                    "{}",
                    said("a lane kept")
                );
                assert_eq!(st.in_line(), 0, "{}", said("a place of the line kept"));
                assert_eq!(in_turn_now.load(SeqCst), 0);
            }
        }

        // ── doubles ──────────────────────────────────────────────────────

        /// Moves only when told.
        struct FakeClock {
            base: Instant,
            offset: watch::Sender<Duration>,
        }

        impl FakeClock {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    base: Instant::now(),
                    offset: watch::channel(Duration::ZERO).0,
                })
            }
            fn advance(&self, by: Duration) {
                self.offset.send_modify(|o| *o += by);
            }
        }

        impl StreamClock for FakeClock {
            fn now(&self) -> Instant {
                self.base + *self.offset.borrow()
            }
            fn sleep_until(&self, at: Instant) -> Pin<Box<dyn Future<Output = ()> + Send>> {
                let mut offset = self.offset.subscribe();
                let base = self.base;
                Box::pin(async move {
                    loop {
                        let now = base + *offset.borrow_and_update();
                        if now >= at {
                            return;
                        }
                        if offset.changed().await.is_err() {
                            std::future::pending::<()>().await;
                        }
                    }
                })
            }
        }

        enum Step {
            Bytes(Vec<u8>),
            Advance(Duration),
            Gate(Arc<Notify>),
            Hang,
            Break,
            End,
        }

        #[derive(Default)]
        struct Seen {
            kept: AtomicBool,
            dropped: AtomicBool,
            reads: AtomicUsize,
        }

        impl Seen {
            /// Dropped without keep: the TD's connection was closed.
            fn closed(&self) -> bool {
                self.dropped.load(SeqCst) && !self.kept.load(SeqCst)
            }
        }

        /// A TD body played from a script.
        struct Scripted {
            steps: VecDeque<Step>,
            clock: Arc<FakeClock>,
            seen: Arc<Seen>,
        }

        impl FrameSource for Scripted {
            async fn next_bytes(&mut self) -> Result<Option<Bytes>, BodyBroke> {
                loop {
                    match self.steps.pop_front() {
                        Some(Step::Bytes(b)) => {
                            self.seen.reads.fetch_add(1, SeqCst);
                            return Ok(Some(Bytes::from(b)));
                        }
                        Some(Step::Advance(by)) => self.clock.advance(by),
                        Some(Step::Gate(gate)) => gate.notified().await,
                        Some(Step::Break) => return Err(BodyBroke),
                        Some(Step::End) => return Ok(None),
                        Some(Step::Hang) | None => std::future::pending::<()>().await,
                    }
                }
            }
            fn keep(self) {
                self.seen.kept.store(true, SeqCst);
            }
        }

        impl Drop for Scripted {
            fn drop(&mut self) {
                self.seen.dropped.store(true, SeqCst);
            }
        }

        fn digest() -> String {
            "ab".repeat(32)
        }

        /// What the relay keeps of `asked` as its request waits: its
        /// schema, when it has one, given as `schema`, as canonical bytes.
        fn held(asked: crate::decoding::Asked, schema: Option<&Value>) -> HeldAsk {
            HeldAsk {
                sampling: asked.sampling,
                schema: schema.map(|s| crate::json_schema::canonical(s).into_boxed_slice()),
                conversation: asked.conversation,
                tools: Vec::new(),
            }
        }

        fn identity() -> SessionIdentity {
            SessionIdentity::generate([21u8; 32], [22u8; 32])
        }

        type Fatal = watch::Receiver<Option<(i32, String)>>;

        /// A verified session over a TD at an address nothing listens on.
        fn state(id: &SessionIdentity) -> (Arc<LocalState>, Fatal) {
            state_with(id, None)
        }

        /// [`state`], the session carrying the sealed path as `e2e` says.
        fn state_with(id: &SessionIdentity, e2e: Option<E2eCarrier>) -> (Arc<LocalState>, Fatal) {
            build(
                id,
                e2e,
                "127.0.0.1:9",
                u64::MAX / 2,
                false,
                Arc::new(|| 1_000u64),
            )
        }

        /// A verified session over the TD at `td`, expiring at
        /// `expires_at_unix`, taking the owner's key from its client or not,
        /// on `clock`.
        fn build(
            id: &SessionIdentity,
            e2e: Option<E2eCarrier>,
            td: &str,
            expires_at_unix: u64,
            owner_key_from_client: bool,
            clock: Arc<dyn Fn() -> u64 + Send + Sync>,
        ) -> (Arc<LocalState>, Fatal) {
            let tls = crate::tls::TlsIdentity::generate("td.test").unwrap();
            let client = TdClient::new(&tls, td, [0u8; 32]).unwrap();
            build_on(
                id,
                e2e,
                client,
                expires_at_unix,
                owner_key_from_client,
                clock,
            )
        }

        /// [`build`] over `client`: a scripted TD's
        /// (`remote_verify::tests::Far`), whose connections the session
        /// opens.
        fn build_on(
            id: &SessionIdentity,
            e2e: Option<E2eCarrier>,
            client: TdClient,
            expires_at_unix: u64,
            owner_key_from_client: bool,
            clock: Arc<dyn Fn() -> u64 + Send + Sync>,
        ) -> (Arc<LocalState>, Fatal) {
            let report: Report = serde_json::from_value(json!({
                "verdict": {}, "environment": "test",
                "session_pubkey_hex": crate::cloud_config::hex(id.public_key().as_bytes()),
                "model_name": MODEL_NAME.with(std::cell::Cell::get).unwrap_or("m"),
                "model_digest_hex": MODEL_FILES
                    .with(std::cell::Cell::get)
                    .map_or_else(digest, crate::harmony::scripted::pinned),
                "tcb_platform": "", "tcb_qe": "", "endorsement_signer": "",
                "endorsement_timestamp_unix": 0, "firmware_svn": 0, "mrtd_hex": "",
                "image_name": "", "image_version": "", "rtmr0_hex": "", "rtmr0_known": null,
                "sections": [], "gpu_count": 0, "reference_path": "",
                "reference_sha256_hex": "", "reference_explicit": false,
                "summary": [], "limitations": [],
            }))
            .unwrap();
            let document: Document = serde_json::from_value(json!({
                "schema": "",
                "binding": { "context": "", "session_nonce_hex": "", "session_pubkey_hex": "",
                             "tls_spki_sha256_hex": "", "config_sha256_hex": "" },
                "config_b64": "",
                "tdx": { "quote_b64": "", "ccel_b64": "" },
                "gpu": [],
                "nras": { "overall_token": "", "jwks": {} },
                "model": { "name": "", "digest_hex": "", "files": [] },
                "server": { "version": "", "attested_at_unix": 0, "verdict": {}, "live_tcb": ["", ""] },
            }))
            .unwrap();
            let session = Session {
                client,
                document: Arc::new(document),
                report,
                provider: "test".into(),
                machine_type: "test".into(),
                expires_at_unix,
                started_at_unix: 0,
                limits: if UNREADY.with(std::cell::Cell::get) {
                    std::sync::OnceLock::new()
                } else {
                    std::sync::OnceLock::from(Limits {
                        context_tokens: None,
                        max_completion_tokens: None,
                        streaming: true,
                        prefill_chunk: None,
                        prefill_chunks: None,
                        lanes: LANES.with(std::cell::Cell::get),
                    })
                },
                owner_key_from_client,
                e2e,
            };
            LocalState::new(
                session,
                &[1u8; 32],
                clock,
                TD_BUSY_WAIT_AT_MOST,
                SEALED_BUSY_WAIT_AT_MOST,
            )
        }

        fn proof() -> crate::gate::Attested {
            use x0ne_confidential::model::{
                AttestationEvidence, EvidenceFormat, ExecutionEnvironment, GpuCcMode,
                TeeTechnology, Verdict, VerifierStrength, WorkloadIdentity,
            };
            let env = ExecutionEnvironment::ConfidentialVmWithGpu {
                cpu: TeeTechnology::IntelTdx,
                gpu_mode: GpuCcMode::On,
            };
            crate::gate::Gate::attest(
                env.clone(),
                &AttestationEvidence {
                    format: EvidenceFormat::StructuredClaims,
                    payload: vec![],
                    collected_at_unix: 1_000,
                },
                Verdict::Verified {
                    identity: WorkloadIdentity {
                        name: "x0ne-infer".into(),
                        environment: env,
                        measurements: vec![],
                    },
                    verifier: "test".into(),
                    strength: VerifierStrength::Cryptographic,
                },
                1_000,
            )
            .unwrap()
        }

        /// The x0ne block a TD signs over `text`, as the server serializes it.
        fn x0ne_block(id: &SessionIdentity, text: &str, tokens: (u32, u32)) -> String {
            let receipt::Signed {
                receipt,
                opening,
                payload,
            } = receipt::build_signed(
                &proof(),
                id,
                [5u8; 32],
                &digest(),
                "a prompt",
                text,
                tokens,
                "cpu",
                crate::backend::Isolation::NONE_OF_IT,
                1_000,
                1_001,
            )
            .unwrap();
            json!({
                "receipt": receipt,
                "opening": opening,
                "signed_payload_b64": crate::attest_v2::b64(&payload),
            })
            .to_string()
        }

        /// [`x0ne_block`], the receipt signing `claims` about the decoding.
        fn x0ne_block_claiming(
            id: &SessionIdentity,
            text: &str,
            tokens: (u32, u32),
            claims: receipt::DecodingClaims,
        ) -> String {
            let receipt::Signed {
                receipt,
                opening,
                payload,
            } = receipt::build_signed_decoding(
                &proof(),
                id,
                [5u8; 32],
                &digest(),
                "a prompt",
                text,
                tokens,
                "cpu",
                crate::backend::Isolation::NONE_OF_IT,
                1_000,
                1_001,
                None,
                claims,
            )
            .unwrap();
            json!({
                "receipt": receipt,
                "opening": opening,
                "signed_payload_b64": crate::attest_v2::b64(&payload),
            })
            .to_string()
        }

        /// The TD's own stream body, ticked by hand: its frames, byte for byte.
        struct Td {
            body: SseBody<ByHand>,
            events: UnboundedSender<Event>,
            ticks: UnboundedSender<Instant>,
        }

        impl Td {
            fn new() -> Self {
                let (events, rx) = unbounded_channel();
                let (ticks, by_hand) = unbounded_channel();
                let shape = crate::stream::tests::shape("m", true);
                Self {
                    body: SseBody::new(rx, shape, ByHand(by_hand), Instant::now()),
                    events,
                    ticks,
                }
            }
            fn frame(&mut self) -> Step {
                self.ticks.send(Instant::now()).unwrap();
                let mut cx = Context::from_waker(std::task::Waker::noop());
                use hyper::body::Body as _;
                match Pin::new(&mut self.body).poll_frame(&mut cx) {
                    Poll::Ready(Some(Ok(frame))) => {
                        Step::Bytes(frame.into_data().unwrap().to_vec())
                    }
                    _ => panic!("the TD body gave no frame"),
                }
            }
            /// The first frame: the role chunk.
            fn role(&mut self) -> Step {
                self.frame()
            }
            fn delta(&mut self, text: &str) -> Step {
                self.events
                    .send(Event::Delta(crate::wiped::text(text)))
                    .unwrap();
                self.frame()
            }
            fn padding(&mut self) -> Step {
                self.frame()
            }
            /// Frames until the body ends: the padding comments the frame
            /// count asks for (`crate::padding`), then the last frame, as
            /// the TD writes them, in one step.
            fn through_the_last(&mut self) -> Step {
                let mut bytes = Vec::new();
                let mut cx = Context::from_waker(std::task::Waker::noop());
                use hyper::body::Body as _;
                loop {
                    bytes.extend(bytes_of(self.frame()));
                    // After its last frame the body ends without a tick.
                    if let Poll::Ready(None) = Pin::new(&mut self.body).poll_frame(&mut cx) {
                        return Step::Bytes(bytes);
                    }
                    assert!(bytes.len() < 1 << 24, "the TD body has no last frame");
                }
            }
            fn last(&mut self, x0ne_json: String, tokens: (u32, u32)) -> Step {
                self.events
                    .send(Event::Final(Box::new(Finale {
                        finish_reason: "stop",
                        prompt_tokens: tokens.0,
                        completion_tokens: tokens.1,
                        x0ne_json,
                    })))
                    .unwrap();
                self.through_the_last()
            }
            fn error(&mut self) -> Step {
                self.events
                    .send(Event::Error(crate::stream::GENERATION_FAILED))
                    .unwrap();
                self.through_the_last()
            }
        }

        fn bytes_of(step: Step) -> Vec<u8> {
            match step {
                Step::Bytes(b) => b,
                _ => panic!("not bytes"),
            }
        }

        const ID: &str = "chatcmpl-abababababababababababab";

        /// A chunk as the TD writes it, unpadded.
        fn td_chunk(delta: Value, finish: Value) -> Value {
            json!({
                "id": ID, "object": "chat.completion.chunk", "created": 1_760_000_000u64,
                "model": "m",
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }],
            })
        }

        fn data(v: &Value) -> Step {
            Step::Bytes(format!("data: {v}\n\n").into_bytes())
        }

        /// One relayed stream on `st`, driven by `steps`.
        struct Run {
            rx: mpsc::Receiver<Out>,
            task: tokio::task::JoinHandle<()>,
            seen: Arc<Seen>,
        }

        fn launch(
            st: &Arc<LocalState>,
            clock: &Arc<FakeClock>,
            steps: Vec<Step>,
            include_usage: bool,
        ) -> Run {
            launch_asking(st, clock, steps, include_usage, HeldAsk::default())
        }

        /// [`launch`] for a request that asked `asked` of the decoding.
        fn launch_asking(
            st: &Arc<LocalState>,
            clock: &Arc<FakeClock>,
            steps: Vec<Step>,
            include_usage: bool,
            asked: HeldAsk,
        ) -> Run {
            let seen = Arc::new(Seen::default());
            let source = Scripted {
                steps: steps.into(),
                clock: clock.clone(),
                seen: seen.clone(),
            };
            let (tx, rx) = mpsc::channel(CLIENT_QUEUE);
            let task = tokio::spawn(relay_stream(
                st.clone(),
                source,
                tx,
                include_usage,
                asked,
                clock.clone(),
                clock.now(),
            ));
            Run { rx, task, seen }
        }

        /// What the client read: each item's text, whether `Last` came, and
        /// whether the last item was `Failed`.
        struct Read {
            items: Vec<String>,
            last: bool,
            failed: bool,
        }

        impl Read {
            fn text(&self) -> String {
                self.items.concat()
            }
            /// The JSON of every `data:` event, `[DONE]` as a string.
            fn events(&self) -> Vec<Value> {
                self.text()
                    .split("\n\n")
                    .filter_map(|e| e.strip_prefix("data: "))
                    .map(|d| {
                        if d == "[DONE]" {
                            Value::String(d.into())
                        } else {
                            serde_json::from_str(d).unwrap()
                        }
                    })
                    .collect()
            }
            /// The error event that ended the stream: code and message.
            fn error(&self) -> (String, String) {
                assert!(self.failed, "the error event is the last item, `Failed`");
                let events = self.events();
                let e = &events.last().expect("an event")["error"];
                (
                    e["code"].as_str().unwrap_or_default().into(),
                    e["message"].as_str().unwrap_or_default().into(),
                )
            }
        }

        fn item(out: Out) -> (String, bool) {
            match out {
                Out::Bytes(b) | Out::Failed(b) => (String::from_utf8(b.to_vec()).unwrap(), false),
                Out::Last(b) => (String::from_utf8(b.to_vec()).unwrap(), true),
                Out::End => panic!("a plain stream ends with its last item, not bare"),
                Out::Refused(_) => panic!("a refusal in the turn is answered as a status"),
            }
        }

        async fn read_all(run: &mut Run) -> Read {
            let mut read = Read {
                items: Vec::new(),
                last: false,
                failed: false,
            };
            while let Some(out) = run.rx.recv().await {
                read.failed = matches!(out, Out::Failed(_));
                let (text, last) = item(out);
                read.items.push(text);
                read.last |= last;
            }
            read
        }

        async fn settle() {
            for _ in 0..50 {
                tokio::task::yield_now().await;
            }
        }

        fn chat_body() -> Value {
            json!({ "model": "m", "messages": [{ "role": "user", "content": "hi" }] })
        }

        async fn status_of(st: &Arc<LocalState>) -> (StatusCode, String) {
            let body = JsonBytes(Bytes::from(serde_json::to_vec(&chat_body()).unwrap()));
            let resp = chat(State(st.clone()), None, None, None, Ok(body)).await;
            let status = resp.status();
            let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .unwrap();
            (status, String::from_utf8_lossy(&body).into_owned())
        }

        /// SECURITY: a `Host` the relay does not answer to is refused by a
        /// fixed text on every route, before the bearer is read: nothing of
        /// the header comes back, whatever its length. A failure: a 403 that
        /// repeats a name the caller put in `Host`.
        #[tokio::test]
        async fn a_host_the_relay_refuses_is_not_repeated() {
            use hyper::service::Service as _;
            let (st, _fatal) = state(&identity());
            let long = format!("client-2741.{}.example", "k".repeat(4_000));
            for host in [
                "client-2741.example",
                "client-2741.example:80",
                long.as_str(),
            ] {
                for (method, path) in [
                    ("POST", "/v1/chat/completions"),
                    ("POST", "/v2/e2e/chat"),
                    ("GET", "/v1/models"),
                    ("GET", "/x0ne/v1/status"),
                ] {
                    let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
                    let req = axum::http::Request::builder()
                        .method(method)
                        .uri(path)
                        .header("host", host)
                        .body(Body::empty())
                        .unwrap();
                    let resp = svc.call(req).await.unwrap();
                    assert_eq!(resp.status(), StatusCode::FORBIDDEN, "{method} {path}");
                    let said = axum::body::to_bytes(resp.into_body(), 1 << 20)
                        .await
                        .unwrap();
                    let said = String::from_utf8_lossy(&said).into_owned();
                    assert!(
                        !said.contains("2741")
                            && !said.contains("kkkk")
                            && !said.contains("example"),
                        "{method} {path}: {said:.200}"
                    );
                    let said: Value = serde_json::from_str(&said).unwrap();
                    assert_eq!(said["error"]["message"], NOT_THIS_HOST, "{method} {path}");
                }
            }
            assert!(!st.lost() && !st.is_stopping(), "the session goes on");
        }

        /// gpt-oss through the relay's `/v1` route is refused by name before
        /// anything leaves, whole or streamed, and the session goes on: the
        /// relay checks each answer's text as one content, and a gpt-oss
        /// receipt commits to a reasoning apart. Any other model's question
        /// still leaves for its TD. A failure: a gpt-oss answer whose check
        /// stops the session, or a question sent for nothing.
        #[tokio::test]
        async fn the_relay_refuses_gpt_oss_by_name_before_anything_leaves() {
            // By the family's name, and by the files' digest whatever name
            // the report gives them.
            for (name, files) in [
                ("gpt-oss:20b", None),
                ("gpt-oss:20b", Some("gpt-oss:20b")),
                ("acme:chat", Some("gpt-oss:20b")),
                ("acme:chat", Some("gpt-oss:120b")),
            ] {
                refuses_gpt_oss_named(name, files).await;
            }
            assert!(RELAY_NO_GPT_OSS.starts_with("gpt-oss: "));
            for files in [None, Some("qwen3:0.6b")] {
                MODEL_FILES.with(|m| m.set(files));
                let (other, _fatal) = state(&identity());
                MODEL_FILES.with(|m| m.set(None));
                let (status, said) = status_of(&other).await;
                assert_ne!(status, StatusCode::BAD_REQUEST, "{said}");
            }
        }

        /// A session whose report says `name` and the digest of `files`
        /// answers every `/v1` question with [`RELAY_NO_GPT_OSS`], and goes on.
        async fn refuses_gpt_oss_named(name: &'static str, files: Option<&'static str>) {
            MODEL_NAME.with(|m| m.set(Some(name)));
            MODEL_FILES.with(|m| m.set(files));
            let (st, _fatal) = state(&identity());
            MODEL_NAME.with(|m| m.set(None));
            MODEL_FILES.with(|m| m.set(None));
            for (model, stream, effort) in [
                (None, false, false),
                (None, true, false),
                (Some(name), false, false),
                (None, false, true),
            ] {
                let mut body = json!({"messages": [{"role": "user", "content": "hi"}],
                    "stream": stream});
                if let Some(m) = model {
                    body["model"] = json!(m);
                }
                // gpt-oss is named whatever a field of the request holds.
                if effort {
                    body["reasoning_effort"] = json!("low");
                }
                let body = JsonBytes(Bytes::from(serde_json::to_vec(&body).unwrap()));
                let resp = chat(State(st.clone()), None, None, None, Ok(body)).await;
                assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{name} {stream}");
                let said = axum::body::to_bytes(resp.into_body(), 1 << 20)
                    .await
                    .unwrap();
                let said: Value = serde_json::from_slice(&said).unwrap();
                assert_eq!(said["error"]["message"], RELAY_NO_GPT_OSS, "{name}");
            }
            assert!(!st.lost() && !st.is_stopping(), "the session goes on");
        }

        /// SECURITY: a sealed stream asked of a gpt-oss session is refused by
        /// the relay, by name, before anything leaves: the TD here is a port
        /// nobody listens on, so what is sent answers 502. A whole sealed
        /// request still leaves, as does another model's sealed stream. A
        /// failure: a question sent to a TD that can only refuse it.
        #[tokio::test]
        async fn the_relay_refuses_a_sealed_stream_of_gpt_oss_before_anything_leaves() {
            use x0ne_sdk::ohttp::{MEDIA_TYPE_CHUNKED_REQUEST, MEDIA_TYPE_REQUEST};
            for (model, files, media, status) in [
                ("gpt-oss:20b", None, MEDIA_TYPE_CHUNKED_REQUEST, 400),
                ("gpt-oss:20b", None, MEDIA_TYPE_REQUEST, 502),
                // Its files under another name.
                ("m", Some("gpt-oss:20b"), MEDIA_TYPE_CHUNKED_REQUEST, 400),
                ("m", Some("gpt-oss:120b"), MEDIA_TYPE_CHUNKED_REQUEST, 400),
                ("m", Some("gpt-oss:120b"), MEDIA_TYPE_REQUEST, 502),
                ("qwen3:0.6b", None, MEDIA_TYPE_CHUNKED_REQUEST, 502),
                ("m", Some("qwen3:0.6b"), MEDIA_TYPE_CHUNKED_REQUEST, 502),
            ] {
                MODEL_NAME.with(|m| m.set(Some(model)));
                MODEL_FILES.with(|m| m.set(files));
                let (st, _fatal) = state_with(&identity(), Some(no_collateral()));
                MODEL_NAME.with(|m| m.set(None));
                MODEL_FILES.with(|m| m.set(None));
                let mut headers = HeaderMap::new();
                headers.insert("content-type", media.parse().unwrap());
                let sealed = SealedBytes(Bytes::from_static(&[7; 64]));
                let r = e2e_chat(State(st), None, None, None, headers, Ok(sealed)).await;
                assert_eq!(r.status(), status, "{model}, {media}");
                if status == 400 {
                    let said = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
                    let said: Value = serde_json::from_slice(&said).unwrap();
                    assert_eq!(said["error"]["message"], crate::harmony::WHOLE_ONLY);
                }
            }
        }

        /// SECURITY: a referenced stream asked of a gpt-oss session is refused
        /// as one without a reference, by name and before anything leaves
        /// (the TD here is a port nobody listens on: what is sent answers
        /// 502); of another model's it leaves. A failure: a reference that
        /// opens a stream gpt-oss does not have, or one refused to all.
        #[tokio::test]
        async fn a_referenced_stream_of_gpt_oss_never_leaves_the_relay() {
            use x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_REQUEST;
            for (model, files, status) in [
                ("gpt-oss:20b", None, 400),
                ("m", Some("gpt-oss:20b"), 400),
                ("m", Some("gpt-oss:120b"), 400),
                ("qwen3:0.6b", None, 502),
                ("m", Some("qwen3:0.6b"), 502),
            ] {
                MODEL_NAME.with(|m| m.set(Some(model)));
                MODEL_FILES.with(|m| m.set(files));
                let (st, _fatal) = state_with(&identity(), Some(no_collateral()));
                MODEL_NAME.with(|m| m.set(None));
                MODEL_FILES.with(|m| m.set(None));
                let mut headers = HeaderMap::new();
                headers.insert("content-type", MEDIA_TYPE_CHUNKED_REQUEST.parse().unwrap());
                let reference = "3c".repeat(32).parse().unwrap();
                headers.insert(x0ne_sdk::usage::REFERENCE_HEADER, reference);
                let sealed = SealedBytes(Bytes::from_static(&[7; 64]));
                let r = e2e_chat(State(st), None, None, None, headers, Ok(sealed)).await;
                assert_eq!(r.status(), status, "{model}, {files:?}");
                if status == 400 {
                    let said = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
                    let said: Value = serde_json::from_slice(&said).unwrap();
                    assert_eq!(said["error"]["message"], crate::harmony::WHOLE_ONLY);
                }
            }
        }

        /// A whole stream ending in `x0ne_json`, deltas `pieces`, from the TD's body.
        fn td_stream(pieces: &[&str], x0ne_json: String, tokens: (u32, u32)) -> Vec<Step> {
            let mut td = Td::new();
            let mut steps = vec![td.role()];
            for p in pieces {
                steps.push(td.padding());
                steps.push(td.delta(p));
            }
            steps.push(td.last(x0ne_json, tokens));
            steps.push(Step::End);
            steps
        }

        // ── V1 to V10 ────────────────────────────────────────────────────

        /// V1. The TD's own frames: each delta reaches the client before the
        /// next frame is read; final, usage and `[DONE]` come as one item, and
        /// only once the TD's body has ended; every chunk is rebuilt from the
        /// whitelist. A failure is text held back, or a chunk copied as sent.
        #[tokio::test]
        async fn a_valid_stream_forwards_deltas_then_writes_final_usage_done_at_once() {
            let id = identity();
            for include_usage in [true, false] {
                let (st, fatal) = state(&id);
                let clock = FakeClock::new();
                let mut td = Td::new();
                let (g1, g2, g3) = (
                    Arc::new(Notify::new()),
                    Arc::new(Notify::new()),
                    Arc::new(Notify::new()),
                );
                let steps = vec![
                    td.role(),
                    Step::Gate(g1.clone()),
                    td.padding(),
                    td.delta("Bon"),
                    Step::Gate(g2.clone()),
                    td.delta("jour"),
                    td.padding(),
                    td.last(x0ne_block(&id, "Bonjour", (3, 2)), (3, 2)),
                    Step::Gate(g3.clone()),
                    Step::End,
                ];
                let mut run = launch(&st, &clock, steps, include_usage);
                let mut items = Vec::new();
                let (role, last) = item(run.rx.recv().await.unwrap());
                assert!(!last && role.contains("\"role\":\"assistant\""), "{role}");
                settle().await;
                assert!(run.rx.try_recv().is_err(), "nothing before the next frame");
                items.push(role);
                g1.notify_one();
                let (bon, _) = item(run.rx.recv().await.unwrap());
                assert!(bon.contains("\"content\":\"Bon\""), "{bon}");
                items.push(bon);
                g2.notify_one();
                let (jour, _) = item(run.rx.recv().await.unwrap());
                assert!(jour.contains("\"content\":\"jour\""), "{jour}");
                items.push(jour);
                settle().await;
                assert!(
                    run.rx.try_recv().is_err(),
                    "the final is held until the TD's body ends"
                );
                assert!(!run.seen.kept.load(SeqCst));
                g3.notify_one();
                let (end, last) = item(run.rx.recv().await.unwrap());
                assert!(last, "final, usage and [DONE] in one item: {end}");
                assert!(end.ends_with("data: [DONE]\n\n"), "{end}");
                items.push(end);
                assert!(run.rx.recv().await.is_none());
                run.task.await.unwrap();
                assert!(run.seen.kept.load(SeqCst), "the connection is kept");
                assert!(fatal.borrow().is_none() && !st.lost());

                let read = Read {
                    items,
                    last: true,
                    failed: false,
                };
                let events = read.events();
                let n = events.len();
                assert_eq!(events[n - 1], "[DONE]");
                let chunks = &events[..n - 1];
                assert_eq!(chunks.len(), 4 + usize::from(include_usage), "{events:?}");
                for c in chunks {
                    let keys: Vec<&str> =
                        c.as_object().unwrap().keys().map(String::as_str).collect();
                    for k in &keys {
                        assert!(
                            ["id", "object", "created", "model", "choices", "usage", "x0ne"]
                                .contains(k),
                            "{c}"
                        );
                    }
                    assert_eq!(c["id"], ID);
                    assert_eq!(c["created"], 1_760_000_000u64);
                    assert_eq!(c["model"], "m");
                    assert_eq!(c["object"], "chat.completion.chunk");
                    assert_eq!(c.get("usage").is_some(), include_usage, "{c}");
                }
                assert_eq!(
                    chunks[0]["choices"][0]["delta"],
                    json!({"role": "assistant", "content": ""})
                );
                let text: String = chunks[1..3]
                    .iter()
                    .map(|c| c["choices"][0]["delta"]["content"].as_str().unwrap())
                    .collect();
                assert_eq!(text, "Bonjour");
                for c in &chunks[..3] {
                    assert!(c.get("x0ne").is_none(), "x0ne on the final only: {c}");
                    assert_eq!(c["choices"][0]["finish_reason"], Value::Null);
                    if include_usage {
                        assert_eq!(c["usage"], Value::Null);
                    }
                }
                let fin = &chunks[3];
                assert_eq!(fin["choices"][0]["finish_reason"], "stop");
                assert_eq!(fin["choices"][0]["delta"], json!({}));
                let x = fin["x0ne"].as_object().unwrap();
                let mut x_keys: Vec<&str> = x.keys().map(String::as_str).collect();
                x_keys.sort_unstable();
                assert_eq!(
                    x_keys,
                    [
                        "opening",
                        "receipt",
                        "receipt_verified",
                        "session",
                        "signed_payload_b64"
                    ]
                );
                assert_eq!(fin["x0ne"]["receipt_verified"], json!(true));
                assert_eq!(fin["x0ne"]["session"], st.session.report.session_pubkey_hex);
                assert!(receipt::verify_commitment(
                    CommitmentKind::Output,
                    fin["x0ne"]["receipt"]["output_commitment_hex"]
                        .as_str()
                        .unwrap(),
                    &serde_json::from_value(fin["x0ne"]["opening"].clone()).unwrap(),
                    "Bonjour",
                ));
                if include_usage {
                    assert_eq!(chunks[4]["choices"], json!([]));
                    assert_eq!(
                        chunks[4]["usage"],
                        json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})
                    );
                }
                assert!(!read.text().contains("obfuscation"));
            }
        }

        /// V2. A delta that is not what the TD signed: the error event takes
        /// the final's place, and fail(65) comes only once that event is
        /// queued. The client reads one item at a time behind a full queue:
        /// fatal seen while the event is not yet queued fails this test.
        #[tokio::test]
        async fn a_bad_receipt_replaces_the_final_chunk_and_stops_the_session_after_the_event() {
            let id = identity();
            let (st, mut fatal) = state(&id);
            let clock = FakeClock::new();
            let pieces = ["a", "b", "c", "d", "e", "f", "g"];
            let steps = td_stream(&pieces, x0ne_block(&id, "abcdefX", (3, 7)), (3, 7));
            let mut run = launch(&st, &clock, steps, true);
            let mut items: Vec<(String, bool)> = Vec::new();
            let mut failed = false;
            loop {
                settle().await;
                if fatal.borrow_and_update().is_some() {
                    while let Ok(out) = run.rx.try_recv() {
                        failed = matches!(out, Out::Failed(_));
                        items.push(item(out));
                    }
                    break;
                }
                match run.rx.recv().await {
                    Some(out) => {
                        failed = matches!(out, Out::Failed(_));
                        items.push(item(out));
                    }
                    None => break,
                }
                assert!(items.len() < 50, "no end");
            }
            let event = items
                .iter()
                .position(|(t, _)| t.contains("receipt_verification_failed"));
            assert!(
                event.is_some(),
                "fail(65) before the event was queued: {items:?}"
            );
            while let Some(out) = run.rx.recv().await {
                failed = matches!(out, Out::Failed(_));
                items.push(item(out));
            }
            run.task.await.unwrap();
            let read = Read {
                items: items.iter().map(|(t, _)| t.clone()).collect(),
                last: items.iter().any(|(_, l)| *l),
                failed,
            };
            assert!(!read.last, "the final never goes out");
            assert!(!read.text().contains("receipt_verified"));
            assert!(!read.text().contains("finish_reason\":\"stop"));
            let (code, message) = read.error();
            assert_eq!(code, "receipt_verification_failed");
            assert!(
                message.contains("the output commitment does not open to the answer text")
                    && message.contains("NOT verified and must be discarded"),
                "{message}"
            );
            let (code, reason) = fatal.borrow().clone().unwrap();
            assert_eq!(code, 65);
            assert!(
                reason.starts_with("receipt verification failed: "),
                "{reason}"
            );
            assert!(st.is_stopping());
            assert!(run.seen.closed(), "the TD's connection is closed");
        }

        /// SECURITY: a receipt that signs another decoding than the request's
        /// (digest, draws, text outside the schema) stops the session, 65,
        /// whole or streamed. A failure: such an answer marked verified.
        #[tokio::test]
        async fn a_receipt_that_says_another_decoding_stops_the_session() {
            use crate::decoding::{Asked, SignedSampling};
            use receipt::DecodingClaims;
            let id = identity();
            let schema =
                crate::json_schema::JsonSchema::compile(&json!({"type": "boolean"})).unwrap();
            let digest = schema.sha256_hex().to_string();
            let asked = held(
                Asked {
                    sampling: None,
                    json_schema: Some(schema),
                    ..Asked::default()
                },
                Some(&json!({"type": "boolean"})),
            );
            let honest = DecodingClaims {
                sampling: None,
                json_schema_sha256_hex: Some(digest.clone()),
                context: None,
                reference_hex: None,
                thinking: false,
                reasoning_effort: None,
                model_reservation: None,
            };
            let answer = |text: &str, claims: DecodingClaims| -> Value {
                let block: Value =
                    serde_json::from_str(&x0ne_block_claiming(&id, text, (1, 1), claims)).unwrap();
                json!({"choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
                    "x0ne": block})
            };
            let (st, _) = state(&id);
            verify_answer(&st, &answer("true", honest.clone()), "true", &asked, false).unwrap();
            verify_answer(&st, &answer("tr", honest.clone()), "tr", &asked, true).unwrap();
            let draws = SignedSampling {
                temperature: 1.0,
                top_p: 1.0,
                seed: 1,
            };
            for (text, claims, word) in [
                ("true", DecodingClaims::default(), "signs none"),
                (
                    "true",
                    DecodingClaims {
                        sampling: None,
                        json_schema_sha256_hex: Some("00".repeat(32)),
                        context: None,
                        reference_hex: None,
                        thinking: false,
                        reasoning_effort: None,
                        model_reservation: None,
                    },
                    "another schema",
                ),
                (
                    "true",
                    DecodingClaims {
                        sampling: Some(draws),
                        json_schema_sha256_hex: Some(digest.clone()),
                        context: None,
                        reference_hex: None,
                        thinking: false,
                        reasoning_effort: None,
                        model_reservation: None,
                    },
                    "greedy",
                ),
                ("tr", honest.clone(), "stops before"),
                ("1", honest.clone(), "not a document"),
                (
                    "true",
                    DecodingClaims {
                        thinking: true,
                        ..honest.clone()
                    },
                    "reasoning",
                ),
            ] {
                let e = verify_answer(&st, &answer(text, claims), text, &asked, false).unwrap_err();
                assert!(e.contains(word), "{word}: {e}");
            }

            // Streamed, honest: released.
            let clock = FakeClock::new();
            let steps = td_stream(
                &["tr", "ue"],
                x0ne_block_claiming(&id, "true", (3, 2), honest),
                (3, 2),
            );
            let mut run = launch_asking(&st, &clock, steps, true, asked.clone());
            let read = read_all(&mut run).await;
            run.task.await.unwrap();
            assert!(read.last, "{}", read.text());

            // Streamed, without the schema's digest: refused, the session stopped.
            let (st, fatal) = state(&id);
            let steps = td_stream(
                &["tr", "ue"],
                x0ne_block_claiming(&id, "true", (3, 2), DecodingClaims::default()),
                (3, 2),
            );
            let mut run = launch_asking(&st, &clock, steps, true, asked);
            let read = read_all(&mut run).await;
            run.task.await.unwrap();
            assert!(!read.last);
            let (code, message) = read.error();
            assert_eq!(code, "receipt_verification_failed");
            assert!(message.contains("json_schema"), "{message}");
            assert_eq!(fatal.borrow().clone().map(|f| f.0), Some(65));
        }

        /// SECURITY: an answer to a turn of a conversation counts only if its
        /// receipt signs the context it reused, the cache flag, and a
        /// commitment that opens to the handles; a receipt that hides it, or
        /// signs one the request did not ask for, is refused. A failure: a
        /// reuse the caller's verifier never sees.
        #[test]
        fn a_receipt_that_hides_a_conversations_context_is_refused() {
            use crate::context::{AskedConversation, Handle, Issued, SignedContext};
            use crate::decoding::Asked;
            let id = identity();
            let (st, _) = state(&id);
            let sent = Handle::from_bytes([6; 32]);
            let issued = Handle::from_bytes([4; 32]);
            let answer = |context: Option<SignedContext>, kv: bool, handle: Option<&Handle>| {
                let isolation = crate::backend::Isolation {
                    kv_cache_shared_between_requests: kv,
                    ..crate::backend::Isolation::NONE_OF_IT
                };
                let claims = receipt::DecodingClaims {
                    context,
                    ..receipt::DecodingClaims::default()
                };
                let receipt::Signed {
                    receipt,
                    opening,
                    payload,
                } = receipt::build_signed_decoding(
                    &proof(),
                    &id,
                    [5u8; 32],
                    &digest(),
                    "a prompt",
                    "ok",
                    (3, 1),
                    "cpu",
                    isolation,
                    1_000,
                    1_001,
                    None,
                    claims,
                )
                .unwrap();
                let mut x0ne = json!({"receipt": receipt, "opening": opening,
                    "signed_payload_b64": crate::attest_v2::b64(&payload)});
                if let Some(h) = handle {
                    x0ne["conversation"] = json!(Issued { handle: h.clone() });
                }
                json!({"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                    "x0ne": x0ne})
            };
            let asking = |conversation| Asked {
                conversation,
                ..Asked::default()
            };
            let new = asking(AskedConversation::New { end: false });
            let next = asking(AskedConversation::Continue {
                handle: sent.clone(),
                end: false,
            });
            let salt = [5u8; 32];
            let opened = SignedContext::commit(&salt, 1, &[], None, &issued);
            let continued = SignedContext::commit(&salt, 2, &[7, 8], Some(&sent), &issued);
            let ok =
                |a: &Asked, v: Value| verify_answer(&st, &v, "ok", &held(a.clone(), None), false);
            ok(&new, answer(Some(opened.clone()), true, Some(&issued))).unwrap();
            ok(&next, answer(Some(continued.clone()), true, Some(&issued))).unwrap();
            // A handle the TD no longer held: turn 1, from token 0.
            let restarted = SignedContext::commit(&salt, 1, &[], Some(&sent), &issued);
            ok(&next, answer(Some(restarted), true, Some(&issued))).unwrap();
            let none = Asked::default();
            ok(&none, answer(None, false, None)).unwrap();

            let mut whole = continued.clone();
            whole.reused_tokens = 3;
            let mut later = opened.clone();
            later.turn = 2;
            let mut reused_first = opened.clone();
            reused_first.reused_tokens = 1;
            for (a, v, word) in [
                (&new, answer(None, true, Some(&issued)), "signs no context"),
                (
                    &new,
                    answer(Some(opened.clone()), false, Some(&issued)),
                    "false",
                ),
                (&new, answer(Some(opened.clone()), true, None), "no handle"),
                (
                    &new,
                    answer(Some(opened.clone()), true, Some(&sent)),
                    "does not open",
                ),
                (
                    &next,
                    answer(Some(opened.clone()), true, Some(&issued)),
                    "does not open",
                ),
                (&new, answer(Some(later), true, Some(&issued)), "later turn"),
                (&next, answer(Some(whole), true, Some(&issued)), "prompt"),
                (
                    &new,
                    answer(Some(reused_first), true, Some(&issued)),
                    "opens",
                ),
                (
                    &none,
                    answer(Some(opened.clone()), true, Some(&issued)),
                    "no conversation",
                ),
                (&none, answer(None, true, None), "no conversation"),
                (&none, answer(None, false, Some(&issued)), "did not ask"),
            ] {
                let e = ok(a, v).unwrap_err();
                assert!(e.contains(word), "{word}: {e}");
            }
        }

        /// A whole answer over `text` as `server::chat_whole` writes it.
        fn td_whole(id: &SessionIdentity, text: &str, tokens: (u32, u32)) -> Value {
            let x0ne: Value = serde_json::from_str(&x0ne_block(id, text, tokens)).unwrap();
            json!({
                "id": "chatcmpl-00112233445566778899aabb",
                "object": "chat.completion",
                "created": 1_000,
                "model": "m",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop"}],
                "usage": {"prompt_tokens": tokens.0, "completion_tokens": tokens.1,
                    "total_tokens": tokens.0 + tokens.1},
                "x0ne": x0ne,
            })
        }

        /// An honest whole answer, cut at its budget or not, goes out as the TD wrote it.
        #[test]
        fn a_whole_answer_that_verifies_is_passed_on_as_written() {
            let id = identity();
            let (st, _) = state(&id);
            let asked = HeldAsk::default();
            let td = td_whole(&id, "hello", (3, 1));
            assert_eq!(whole_answer(&st, &td, &asked).unwrap(), td);
            let mut cut = td.clone();
            cut["choices"][0]["finish_reason"] = json!("length");
            assert_eq!(whole_answer(&st, &cut, &asked).unwrap(), cut);
        }

        /// SECURITY (found on 2026-11-02): a field added in the receipt is outside the signed
        /// bytes, one added elsewhere outside the receipt. Neither goes out; the receipt that
        /// does still verifies. A failure: the TD's own word in an answer marked verified.
        #[test]
        fn fields_the_receipt_does_not_sign_are_not_passed_on() {
            let id = identity();
            let (st, _) = state(&id);
            let asked = HeldAsk::default();
            let honest = td_whole(&id, "hello", (3, 1));
            for at in [
                "/x0ne/receipt",
                "/x0ne/receipt/execution",
                "/x0ne/opening",
                "/x0ne",
                "",
                "/choices/0",
                "/choices/0/message",
                "/usage",
            ] {
                let mut td = honest.clone();
                td.pointer_mut(at).unwrap()["note"] = json!("SECRET");
                let out = whole_answer(&st, &td, &asked).unwrap_or_else(|e| panic!("{at}: {e}"));
                assert!(!out.to_string().contains("SECRET"), "{at}: {out}");
                assert_eq!(out, honest, "{at}");
            }
            let mut td = honest.clone();
            td["x0ne"]["receipt"]["note"] = json!("SECRET");
            let out = whole_answer(&st, &td, &asked).unwrap();
            let receipt: InferenceReceipt =
                serde_json::from_value(out["x0ne"]["receipt"].clone()).unwrap();
            let payload =
                crate::attest_v2::unb64(out["x0ne"]["signed_payload_b64"].as_str().unwrap())
                    .unwrap();
            assert!(receipt::verify_signed_payload(&payload, &receipt));
        }

        /// SECURITY (found on 2026-11-02): the receipt signs one text. Two choices, or none,
        /// are refused as a receipt that does not verify, quoting nothing. A failure: an
        /// unchecked text beside the verified one.
        #[test]
        fn a_whole_answer_without_exactly_one_choice_is_refused() {
            let id = identity();
            let (st, _) = state(&id);
            let asked = HeldAsk::default();
            let honest = td_whole(&id, "hello", (3, 1));
            let mut two = honest.clone();
            two["choices"]
                .as_array_mut()
                .unwrap()
                .push(json!({"index": 1,
                "message": {"role": "assistant", "content": "SECRET"}, "finish_reason": "stop"}));
            let mut none = honest.clone();
            none["choices"] = json!([]);
            let mut missing = honest.clone();
            missing.as_object_mut().unwrap().remove("choices");
            for (what, td) in [("two", two), ("none", none), ("missing", missing)] {
                let e = whole_answer(&st, &td, &asked).unwrap_err();
                assert!(e.contains("exactly one choice"), "{what}: {e}");
                assert!(!e.contains("SECRET"), "{what}: {e}");
            }
        }

        /// SECURITY (found on 2026-11-02): the usage is the receipt's token counts. A whole
        /// answer whose usage says otherwise, or nothing, is refused, as a stream's usage chunk is.
        #[test]
        fn a_whole_answer_whose_usage_is_not_the_receipts_is_refused() {
            let id = identity();
            let (st, _) = state(&id);
            let asked = HeldAsk::default();
            let honest = td_whole(&id, "hello", (3, 1));
            for (key, value) in [
                ("prompt_tokens", json!(4)),
                ("completion_tokens", json!(2)),
                ("total_tokens", json!(5)),
                ("completion_tokens", json!("1")),
                ("prompt_tokens", Value::Null),
            ] {
                let mut td = honest.clone();
                td["usage"][key] = value;
                let e = whole_answer(&st, &td, &asked).unwrap_err();
                assert!(e.contains("usage"), "{key}: {e}");
            }
            let mut td = honest.clone();
            td.as_object_mut().unwrap().remove("usage");
            let e = whole_answer(&st, &td, &asked).unwrap_err();
            assert!(e.contains("usage"), "{e}");
        }

        /// The rest of a whole answer's shape, held as a stream's chunk is: refused otherwise,
        /// quoting nothing of it.
        #[test]
        fn a_whole_answer_out_of_shape_is_refused() {
            let id = identity();
            let (st, _) = state(&id);
            let asked = HeldAsk::default();
            let honest = td_whole(&id, "hello", (3, 1));
            for (at, value) in [
                ("/id", json!("chatcmpl-SECRET")),
                ("/created", json!(-1)),
                ("/model", json!(["SECRET"])),
                ("/object", json!("chat.completion.chunk")),
                ("/choices/0/index", json!(1)),
                ("/choices/0/message/role", json!("user")),
                ("/choices/0/message/content", Value::Null),
                ("/choices/0/finish_reason", json!("tool_calls")),
                ("/choices/0/finish_reason", Value::Null),
                ("/x0ne/signed_payload_b64", json!(["SECRET"])),
            ] {
                let mut td = honest.clone();
                *td.pointer_mut(at).unwrap() = value;
                let e = whole_answer(&st, &td, &asked).unwrap_err();
                assert!(!e.contains("SECRET"), "{at}: {e}");
            }
        }

        /// A call as Qwen3 writes it after a text.
        const CALL: &str = "\n<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

        /// A request that offers the tool `weather`.
        fn offering_weather() -> HeldAsk {
            HeldAsk {
                tools: vec!["weather".into()],
                ..HeldAsk::default()
            }
        }

        /// [`CALL`] as OpenAI's API gives it, the first of the answer `id`.
        fn paris(id: &str) -> Value {
            let digits = id.strip_prefix("chatcmpl-").unwrap();
            json!({"id": format!("call_{digits}00"), "type": "function",
                "function": {"name": "weather", "arguments": "{\"city\": \"Paris\"}"}})
        }

        /// The calls of a whole answer that verified come as OpenAI's, the text the receipt
        /// signs beside them; without a tool offered, or without a call, the text is the answer.
        #[test]
        fn the_calls_of_a_whole_answer_are_openais() {
            let id = identity();
            let (st, _) = state(&id);
            let text = format!("I look.{CALL}");
            let td = td_whole(&id, &text, (3, 1));
            let out = whole_answer(&st, &td, &offering_weather()).unwrap();
            assert_eq!(
                out["choices"],
                json!([{"index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": "I look.",
                    "tool_calls": [paris(td["id"].as_str().unwrap())]}}])
            );
            assert_eq!(out["x0ne"]["signed_text"], text);
            assert_eq!(out["x0ne"]["receipt"], td["x0ne"]["receipt"]);

            let mut cut = td.clone();
            cut["choices"][0]["finish_reason"] = json!("length");
            let out = whole_answer(&st, &cut, &offering_weather()).unwrap();
            assert_eq!(out["choices"][0]["finish_reason"], "length");

            assert_eq!(whole_answer(&st, &td, &HeldAsk::default()).unwrap(), td);
            let plain = td_whole(&id, "Sunny.", (3, 1));
            let out = whole_answer(&st, &plain, &offering_weather()).unwrap();
            assert_eq!(out, plain);
        }

        /// SECURITY: no call is read in an answer that does not verify, nor quoted in why.
        #[test]
        fn no_call_is_read_in_a_whole_answer_that_does_not_verify() {
            let id = identity();
            let (st, _) = state(&id);
            let mut td = td_whole(&id, "I look.", (3, 1));
            td["choices"][0]["message"]["content"] = json!(format!("I look.{CALL}"));
            let e = whole_answer(&st, &td, &offering_weather()).unwrap_err();
            assert!(e.contains("commitment") && !e.contains("Paris"), "{e}");
        }

        /// A whole answer given as a stream has its calls too.
        #[tokio::test]
        async fn a_whole_answer_given_as_a_stream_has_its_calls() {
            let id = identity();
            let (st, _fatal) = state(&id);
            let text = CALL.trim_start();
            let td = td_whole(&id, text, (3, 1));
            let answered = Ok(TdAnswer {
                status: StatusCode::OK,
                body: td.clone(),
                retry_after: None,
            });
            let r = whole_reply(&st, answered, &offering_weather(), true, false, 1_000);
            assert_eq!(r.status(), StatusCode::OK);
            let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
            let read = Read {
                items: vec![String::from_utf8(body.to_vec()).unwrap()],
                last: true,
                failed: false,
            };
            let events = read.events();
            let mut call = paris(td["id"].as_str().unwrap());
            call["index"] = json!(0);
            assert_eq!(events[0]["choices"][0]["delta"]["content"], "");
            assert_eq!(
                events[1]["choices"],
                json!([{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": null}])
            );
            assert_eq!(events[2]["choices"][0]["finish_reason"], "tool_calls");
            assert_eq!(events[2]["x0ne"]["signed_text"], text);
        }

        /// SECURITY: a stream's text passes on as it comes, a call only with the end of the
        /// stream, once its receipt verified. A failure: a client that runs a tool on words
        /// nothing signs.
        #[tokio::test]
        async fn a_streams_call_is_held_until_its_receipt_verified() {
            let id = identity();
            let text = format!("I look.{CALL}");
            let pieces: Vec<&str> = text
                .as_bytes()
                .chunks(5)
                .map(|c| std::str::from_utf8(c).unwrap())
                .collect();
            for honest in [true, false] {
                let (st, _fatal) = state(&id);
                let signed = if honest { text.as_str() } else { "I look." };
                let steps = td_stream(&pieces, x0ne_block(&id, signed, (3, 7)), (3, 7));
                let clock = FakeClock::new();
                let mut run = launch_asking(&st, &clock, steps, true, offering_weather());
                let read = read_all(&mut run).await;
                run.task.await.unwrap();
                let (last, before) = read.items.split_last().unwrap();
                assert!(before.concat().contains("I loo"), "{before:?}");
                for held in ["tool_call", "weather", "Paris"] {
                    assert!(!before.concat().contains(held), "{held}: {before:?}");
                }
                if !honest {
                    assert_eq!(read.error().0, "receipt_verification_failed");
                    assert!(!last.contains("Paris"), "{last}");
                    continue;
                }
                assert!(read.last);
                let events = read.events();
                let choice = |e: &Value| e["choices"][0].clone();
                let content: String = events
                    .iter()
                    .filter_map(|e| choice(e)["delta"]["content"].as_str().map(str::to_string))
                    .collect();
                assert_eq!(content, "I look.");
                let at = events
                    .iter()
                    .position(|e| choice(e)["delta"].get("tool_calls").is_some())
                    .expect("the call");
                let mut call = paris(ID);
                call["index"] = json!(0);
                assert_eq!(
                    choice(&events[at]),
                    json!({"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": null})
                );
                let fin = &events[at + 1];
                assert_eq!(choice(fin)["finish_reason"], "tool_calls");
                assert_eq!(fin["x0ne"]["receipt_verified"], true);
                assert_eq!(fin["x0ne"]["signed_text"], text);
                assert_eq!(events[at + 2]["usage"]["total_tokens"], 10);
                assert_eq!(events[at + 3], "[DONE]");
            }
        }

        /// What is held as a call and is none is text, given before the stream's end.
        #[tokio::test]
        async fn a_call_begun_and_never_ended_is_given_as_text() {
            let id = identity();
            let (st, _fatal) = state(&id);
            let pieces = ["I look.", "\n<tool_call>\n{\"na", "me\": \"wea"];
            let text = pieces.concat();
            let steps = td_stream(&pieces, x0ne_block(&id, &text, (3, 7)), (3, 7));
            let clock = FakeClock::new();
            let mut run = launch_asking(&st, &clock, steps, false, offering_weather());
            let read = read_all(&mut run).await;
            run.task.await.unwrap();
            assert!(read.last);
            let events = read.events();
            let content: String = events
                .iter()
                .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
                .collect();
            assert_eq!(content, text);
            let fin = &events[events.len() - 2];
            assert_eq!(fin["choices"][0]["finish_reason"], "stop");
            assert!(fin["x0ne"].get("signed_text").is_none());
            assert!(!read.text().contains("tool_calls"));
        }

        /// Tools leave for a TD whose model is prompted with them. For any other the relay
        /// refuses them before anything leaves: nobody listens at the TD's address here, so
        /// what is sent answers 502.
        #[tokio::test]
        async fn tools_leave_only_for_a_model_prompted_with_them() {
            for (files, status) in [
                (Some("qwen3:0.6b"), StatusCode::BAD_GATEWAY),
                (Some("qwen3:14b"), StatusCode::BAD_GATEWAY),
                (Some("ministral3:14b"), StatusCode::BAD_REQUEST),
                (None, StatusCode::BAD_REQUEST),
            ] {
                MODEL_FILES.with(|m| m.set(files));
                let (st, _fatal) = state(&identity());
                MODEL_FILES.with(|m| m.set(None));
                let mut body = chat_body();
                body["tools"] = json!([{"type": "function", "function": {"name": "weather"}}]);
                let body = JsonBytes(Bytes::from(serde_json::to_vec(&body).unwrap()));
                let r = chat(State(st), None, None, None, Ok(body)).await;
                assert_eq!(r.status(), status, "{files:?}");
            }
        }

        /// Runs `bad` after a role and one delta; the session must stop on a
        /// fixed reason that quotes nothing of `bad`.
        async fn refused_as_protocol(bad: Vec<Step>, secret: &str) {
            let id = identity();
            let (st, fatal) = state(&id);
            let clock = FakeClock::new();
            let mut td = Td::new();
            let mut steps = vec![td.role(), td.delta("a")];
            steps.extend(bad);
            steps.push(Step::Hang);
            let mut run = launch(&st, &clock, steps, true);
            let read = read_all(&mut run).await;
            run.task.await.unwrap();
            assert!(!read.last);
            let (code, message) = read.error();
            assert_eq!(code, "stream_protocol", "{}", read.text());
            assert!(!read.text().contains(secret), "{}", read.text());
            assert!(!read.text().contains("receipt_verified"));
            let (code, reason) = fatal.borrow().clone().expect("the session stops");
            assert_eq!(code, 65);
            assert!(reason.starts_with("stream protocol: "), "{reason}");
            assert!(!reason.contains(secret) && !message.contains(secret));
            assert!(st.is_stopping() && run.seen.closed());
        }

        /// V3. Anything the whitelist does not name is a protocol error, the
        /// session stopped, the value never quoted.
        #[tokio::test]
        async fn fields_outside_the_whitelist_are_a_protocol_error() {
            let mut cases: Vec<(Value, &str)> = vec![
                (
                    td_chunk(
                        json!({"content": "x", "reasoning_content": "SECRET1"}),
                        Value::Null,
                    ),
                    "SECRET1",
                ),
                (
                    td_chunk(json!({"content": "x", "reasoning": "SECRET6"}), Value::Null),
                    "SECRET6",
                ),
                (
                    td_chunk(json!({"content": {"t": "SECRET4"}}), Value::Null),
                    "SECRET4",
                ),
                (
                    td_chunk(
                        json!({"role": "assistant", "content": "SECRET5"}),
                        Value::Null,
                    ),
                    "SECRET5",
                ),
            ];
            let mut x0ne_mid = td_chunk(json!({"content": "x"}), Value::Null);
            x0ne_mid["x0ne"] = json!({"receipt_verified": true, "note": "SECRET2"});
            cases.push((x0ne_mid, "SECRET2"));
            let mut two = td_chunk(json!({"content": "SECRET3"}), Value::Null);
            let one = two["choices"][0].clone();
            two["choices"].as_array_mut().unwrap().push(one);
            cases.push((two, "SECRET3"));
            for key in [
                "event",
                "type",
                "error",
                "timings",
                "selected_model_id",
                "usage",
            ] {
                let mut c = td_chunk(json!({"content": "x"}), Value::Null);
                c[key] = json!(format!("SECRET-{key}"));
                cases.push((c, "SECRET-"));
            }
            for (chunk, secret) in cases {
                refused_as_protocol(vec![data(&chunk)], secret).await;
            }
        }

        /// V4. What follows the final is checked before it is released: a
        /// usage other than the receipt's, bytes after `[DONE]`, no `[DONE]`.
        #[tokio::test]
        async fn what_follows_the_final_chunk_is_checked_before_it_is_released() {
            let id = identity();
            let block = || x0ne_block(&id, "ab", (3, 2));

            // Usage other than the receipt: the session stops.
            let (st, fatal) = state(&id);
            let clock = FakeClock::new();
            let mut run = launch(&st, &clock, td_stream(&["a", "b"], block(), (3, 9)), true);
            let read = read_all(&mut run).await;
            assert!(!read.last && !read.text().contains("receipt_verified"));
            assert_eq!(read.error().0, "stream_protocol");
            assert_eq!(fatal.borrow().as_ref().unwrap().0, 65);

            // Bytes after [DONE], in the last frame or after it.
            let mut td = Td::new();
            let (role, a) = (td.role(), td.delta("ab"));
            let mut last = bytes_of(td.last(block(), (3, 2)));
            for split in [false, true] {
                let (st, fatal) = state(&id);
                let clock = FakeClock::new();
                let mut steps = vec![
                    Step::Bytes(bytes_of_ref(&role)),
                    Step::Bytes(bytes_of_ref(&a)),
                ];
                if split {
                    steps.push(Step::Bytes(last.clone()));
                    steps.push(Step::Bytes(b": late\n\n".to_vec()));
                } else {
                    let mut joined = last.clone();
                    joined.extend_from_slice(b": late\n\n");
                    steps.push(Step::Bytes(joined));
                }
                steps.push(Step::End);
                let mut run = launch(&st, &clock, steps, true);
                let read = read_all(&mut run).await;
                assert!(!read.last && !read.text().contains("receipt_verified"));
                assert_eq!(read.error().0, "stream_protocol", "split {split}");
                assert_eq!(fatal.borrow().as_ref().unwrap().0, 65);
            }

            // No [DONE], then a clean end: a stream cut short, the session lost.
            let (st, fatal) = state(&id);
            let clock = FakeClock::new();
            let cut = last.len() - b"data: [DONE]\n\n".len();
            assert!(last.ends_with(b"data: [DONE]\n\n"));
            last.truncate(cut);
            let steps = vec![
                Step::Bytes(bytes_of_ref(&role)),
                Step::Bytes(bytes_of_ref(&a)),
                Step::Bytes(last),
                Step::End,
            ];
            let mut run = launch(&st, &clock, steps, true);
            let read = read_all(&mut run).await;
            assert!(!read.last && !read.text().contains("receipt_verified"));
            assert_eq!(read.error().0, "stream_cut");
            assert!(st.lost() && fatal.borrow().is_none());
            assert!(run.seen.closed());
        }

        fn bytes_of_ref(step: &Step) -> Vec<u8> {
            match step {
                Step::Bytes(b) => b.clone(),
                _ => panic!("not bytes"),
            }
        }

        /// V5. The parser refuses a comment over 64 KiB, two `data:` lines,
        /// a carriage return and a lone surrogate: each one stops the session.
        #[tokio::test]
        async fn the_parser_refuses_long_lines_multiline_data_cr_and_lone_surrogates() {
            let chunk = td_chunk(json!({"content": "x"}), Value::Null).to_string();
            let long = format!(":{}\n\n", " ".repeat(64 * 1024));
            let two = format!("data: {chunk}\ndata: {chunk}\n\n");
            let cr = format!("data: {chunk}\r\n\r\n");
            let surrogate = chunk.replace("\"x\"", "\"\\ud800\"");
            assert!(surrogate.contains("\\ud800"));
            let surrogate = format!("data: {surrogate}\n\n");
            for bad in [long, two, cr, surrogate] {
                refused_as_protocol(vec![Step::Bytes(bad.into_bytes())], "SECRET").await;
            }
        }

        /// V6. A body that breaks, or ends in the middle of an event or before
        /// its receipt: `stream_cut`, the session lost, `chat` a 503 after.
        #[tokio::test]
        async fn a_cut_stream_is_stream_cut_and_the_session_is_lost() {
            let id = identity();
            let mut td = Td::new();
            let role = bytes_of(td.role());
            let a = bytes_of(td.delta("a"));
            let last = bytes_of(td.last(x0ne_block(&id, "a", (3, 1)), (3, 1)));
            let ends: [Vec<Step>; 4] = [
                vec![Step::Break],
                vec![Step::Bytes(a[..a.len() / 2].to_vec()), Step::End],
                vec![Step::Bytes(last.clone()), Step::Break],
                vec![Step::Bytes(b"data: [DONE]\n\n".to_vec()), Step::End],
            ];
            for end in ends {
                let (st, fatal) = state(&id);
                let clock = FakeClock::new();
                let mut steps = vec![Step::Bytes(role.clone()), Step::Bytes(a.clone())];
                steps.extend(end);
                let mut run = launch(&st, &clock, steps, true);
                let read = read_all(&mut run).await;
                run.task.await.unwrap();
                assert!(!read.last && !read.text().contains("receipt_verified"));
                let (code, message) = read.error();
                assert_eq!(code, "stream_cut", "{}", read.text());
                assert_eq!(message, CUT);
                assert!(st.lost(), "lost");
                assert!(fatal.borrow().is_none(), "lost, not refused");
                assert!(run.seen.closed());
                let (status, body) = status_of(&st).await;
                assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
                assert!(body.contains("lost"), "{body}");
            }
        }

        /// V7. On the injected clock: 30 s without a byte, 120 s of padding
        /// without an event, 15 min in all. Each one cuts, the session lost;
        /// padding alone still holds the stream at 119 s.
        #[tokio::test]
        async fn three_deadlines_end_a_stuck_stream() {
            let id = identity();
            let secs = Duration::from_secs;

            // Padding every 29 s keeps a stream open; 30 s of nothing cuts it.
            let mut td = Td::new();
            let mut frames = vec![td.role()];
            for _ in 0..2 {
                frames.push(Step::Advance(secs(29)));
                frames.push(td.padding());
            }
            frames.push(td.delta("a"));
            frames.push(Step::Advance(FRAME_SILENCE));
            frames.push(Step::Hang);

            // Padding every 10 s, no event after "a": open at 119 s, cut at 120 s.
            let at_119 = Arc::new(Notify::new());
            let mut td = Td::new();
            let mut padding = vec![td.role(), td.delta("a")];
            for _ in 0..11 {
                padding.push(Step::Advance(secs(10)));
                padding.push(td.padding());
            }
            padding.push(Step::Advance(secs(9)));
            padding.push(td.padding());
            padding.push(Step::Gate(at_119.clone()));
            padding.push(Step::Advance(secs(1)));
            padding.push(td.padding());
            padding.push(Step::Hang);

            // A delta every 20 s: cut at 15 min whatever comes.
            let mut td = Td::new();
            let mut total = vec![td.role()];
            for _ in 0..60 {
                total.push(Step::Advance(secs(20)));
                total.push(td.delta("x"));
            }
            total.push(Step::Hang);

            for (name, steps, min_deltas, max_deltas) in [
                ("frame", frames, 1, 1),
                ("content", padding, 1, 1),
                ("total", total, 44, 45),
            ] {
                let (st, fatal) = state(&id);
                let clock = FakeClock::new();
                let mut run = launch(&st, &clock, steps, false);
                if name == "content" {
                    settle().await;
                    assert_eq!(clock.now(), clock.base + secs(119));
                    assert!(!run.task.is_finished(), "content: cut before 120 s");
                    assert!(!st.lost(), "content: lost before 120 s");
                    at_119.notify_one();
                }
                let read = read_all(&mut run).await;
                run.task.await.unwrap();
                assert_eq!(read.error().0, "stream_cut", "{name}: {}", read.text());
                let deltas = read
                    .events()
                    .iter()
                    .filter(|e| {
                        e["choices"][0]["delta"]["content"]
                            .as_str()
                            .is_some_and(|c| !c.is_empty())
                    })
                    .count();
                assert!(
                    (min_deltas..=max_deltas).contains(&deltas),
                    "{name}: {deltas} deltas"
                );
                assert!(st.lost() && fatal.borrow().is_none(), "{name}");
                assert!(run.seen.closed(), "{name}");
            }
        }

        /// V8. Two streams on one session; the first has a bad receipt. The
        /// second ends with `session_stopped` and never a verified final,
        /// though the TD sends one; `chat` answers 503.
        #[tokio::test]
        async fn a_failed_session_stops_every_concurrent_stream() {
            let id = identity();
            let (st, fatal) = state(&id);
            let clock = FakeClock::new();
            let gate = Arc::new(Notify::new());
            let mut td = Td::new();
            let second = vec![
                td.role(),
                td.delta("bb"),
                Step::Gate(gate.clone()),
                td.last(x0ne_block(&id, "bb", (3, 1)), (3, 1)),
                Step::End,
            ];
            let mut b = launch(&st, &clock, second, true);
            let (role, _) = item(b.rx.recv().await.unwrap());
            let (bb, _) = item(b.rx.recv().await.unwrap());
            assert!(role.contains("assistant") && bb.contains("\"bb\""));

            let first = td_stream(&["a"], x0ne_block(&id, "not a", (3, 1)), (3, 1));
            let mut a = launch(&st, &clock, first, true);
            let read_a = read_all(&mut a).await;
            assert_eq!(read_a.error().0, "receipt_verification_failed");
            gate.notify_one();

            let read_b = read_all(&mut b).await;
            b.task.await.unwrap();
            assert!(!read_b.last && !read_b.text().contains("receipt_verified"));
            let (code, message) = read_b.error();
            assert_eq!(code, "session_stopped");
            assert_eq!(message, STOPPED);
            assert!(b.seen.closed());
            assert_eq!(fatal.borrow().as_ref().unwrap().0, 65);
            let (status, body) = status_of(&st).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert!(body.contains("stopping"), "{body}");
        }

        /// Frames read in one piece, a client that takes 25 s per item: the
        /// stream still ends whole. Waiting on the client is not the TD's
        /// silence, nor a reason to lose the session.
        #[tokio::test]
        async fn a_slow_local_client_does_not_cut_the_stream() {
            let id = identity();
            let (st, fatal) = state(&id);
            let clock = FakeClock::new();
            let mut td = Td::new();
            let role = td.role();
            let mut burst = Vec::new();
            let mut text = String::new();
            for i in 0..(CLIENT_QUEUE + 2) {
                let piece = format!("p{i}");
                burst.extend(bytes_of(td.delta(&piece)));
                text.push_str(&piece);
            }
            let last = td.last(x0ne_block(&id, &text, (3, 6)), (3, 6));
            let steps = vec![role, Step::Bytes(burst), last, Step::End];
            let mut run = launch(&st, &clock, steps, false);
            let mut items = Vec::new();
            for _ in 0..4 {
                settle().await;
                clock.advance(Duration::from_secs(25));
                settle().await;
                items.push(item(run.rx.recv().await.unwrap()).0);
            }
            let rest = read_all(&mut run).await;
            run.task.await.unwrap();
            items.extend(rest.items);
            let read = Read {
                items,
                last: rest.last,
                failed: rest.failed,
            };
            assert!(read.last, "{}", read.text());
            assert!(!read.text().contains("\"error\""), "{}", read.text());
            let streamed: String = read
                .events()
                .iter()
                .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
                .collect();
            assert_eq!(streamed, text);
            assert!(!st.lost() && fatal.borrow().is_none());
            assert!(run.seen.kept.load(SeqCst));
        }

        /// A body that never ends: what a stream to a client that stopped
        /// reading leaves hyper writing into a full socket.
        struct Endless;

        impl hyper::body::Body for Endless {
            type Data = Bytes;
            type Error = std::convert::Infallible;
            fn poll_frame(
                self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
            ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
                static CHUNK: [u8; 64 * 1024] = [b'x'; 64 * 1024];
                Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(&CHUNK)))))
            }
        }

        // -- a reader that stops -----------------------------------------

        /// The text of each delta of [`Gush`], in bytes.
        const GUSH_TEXT: usize = 60_000;

        /// A TD body with no end: the role chunk, then the same delta of
        /// [`GUSH_TEXT`] bytes of text, again for as long as it is read.
        struct Gush {
            role: Option<Bytes>,
            delta: Bytes,
            seen: Arc<Seen>,
        }

        impl Gush {
            fn new(seen: Arc<Seen>) -> Self {
                let role = td_chunk(json!({ "role": "assistant", "content": "" }), Value::Null);
                let delta = td_chunk(json!({ "content": "x".repeat(GUSH_TEXT) }), Value::Null);
                Self {
                    role: Some(Bytes::from(format!("data: {role}\n\n"))),
                    delta: Bytes::from(format!("data: {delta}\n\n")),
                    seen,
                }
            }
        }

        impl FrameSource for Gush {
            // Async as the TD body it stands for: what it counts and takes
            // happens when the relay reads it, not when it asks.
            #[allow(clippy::unused_async_trait_impl)]
            async fn next_bytes(&mut self) -> Result<Option<Bytes>, BodyBroke> {
                self.seen.reads.fetch_add(1, SeqCst);
                Ok(Some(self.role.take().unwrap_or_else(|| self.delta.clone())))
            }
            fn keep(self) {
                self.seen.kept.store(true, SeqCst);
            }
        }

        impl Drop for Gush {
            fn drop(&mut self) {
                self.seen.dropped.store(true, SeqCst);
            }
        }

        /// A TD body whose steps come `every` apart on the runtime's clock.
        struct Paced {
            steps: VecDeque<Bytes>,
            every: Duration,
        }

        impl FrameSource for Paced {
            async fn next_bytes(&mut self) -> Result<Option<Bytes>, BodyBroke> {
                tokio::time::sleep(self.every).await;
                Ok(self.steps.pop_front())
            }
            fn keep(self) {}
        }

        /// One request in its turn on `st` ([`in_turn`]), sent at once and
        /// answered at once: the turn a handler then holds.
        async fn a_turn(st: &LocalState) -> Result<(Turn, Place), Response> {
            let give_up = Instant::now() + st.busy_wait_at_most;
            let sent = in_turn_at(
                st,
                None,
                give_up,
                || 1024,
                |_| std::future::ready(()),
                |_: &()| Again::No,
            );
            sent.await.map(|(turn, (), place)| (turn, place))
        }

        /// `answer`, its body holding `place` until it ends, as
        /// [`receiving`] gives it.
        fn holding(place: Place, answer: Response) -> Response {
            answer.map(|body| {
                Body::new(Holding {
                    body,
                    _place: place,
                })
            })
        }

        /// A stream's answer as [`chat_streamed`] builds it, the TD's body
        /// being `source`: sent in its turn ([`in_turn`]), relayed on the
        /// runtime's clock ([`relayed`]), the turn held by the local body
        /// ([`Turn::holds`]).
        async fn streamed_in_turn<S: FrameSource>(st: Arc<LocalState>, source: S) -> Response {
            let (turn, place) = match a_turn(&st).await {
                Ok(turn) => turn,
                Err(refused) => return refused,
            };
            let asked = HeldAsk::default();
            let answer = relayed(st, source, Instant::now(), false, asked, None).await;
            holding(place, turn.holds(answer))
        }

        /// The pieces of [`queued_in_turn`]'s answer, and the bytes of each:
        /// 16 MiB in all, more than a loopback socket takes for a reader
        /// that stopped.
        const QUEUED: usize = 64;
        const QUEUED_PIECE: usize = 256 * 1024;

        /// An answer in its turn whose every item is already queued for the
        /// local body, its `Last` included, and whose producer is gone: what
        /// [`relay_stream`] leaves behind once the TD's body ended and its
        /// last item was taken by the queue.
        async fn queued_in_turn(st: Arc<LocalState>) -> Response {
            let (turn, place) = match a_turn(&st).await {
                Ok(turn) => turn,
                Err(refused) => return refused,
            };
            let (tx, rx) = mpsc::channel(QUEUED + 1);
            let piece = Bytes::from(vec![b'x'; QUEUED_PIECE]);
            for _ in 0..QUEUED {
                assert!(tx.try_send(Out::Bytes(piece.clone())).is_ok());
            }
            let done = Bytes::from_static(b"data: [DONE]\n\n");
            assert!(tx.try_send(Out::Last(done)).is_ok());
            let answer = turn.holds(
                Body::new(RelayBody {
                    rx,
                    first: None,
                    flow: Flow::Open,
                })
                .into_response(),
            );
            holding(place, answer)
        }

        /// The relay's server on a loopback port, serving `app` as the local
        /// endpoint is served ([`serve`]), each request in a task of its own.
        async fn served(app: Router, st: &Arc<LocalState>) -> (LocalServer, std::net::SocketAddr) {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let app = app.layer(axum::middleware::from_fn(crate::server::isolate_panics));
            (serve(listener, addr, app, Some(st.clone())), addr)
        }

        /// A local client on a raw socket that asked for `path`. With
        /// `window`, its receive buffer is that small: the relay's writes
        /// meet a full socket early.
        async fn asked_for(
            addr: std::net::SocketAddr,
            path: &str,
            window: Option<u32>,
        ) -> tokio::net::TcpStream {
            use tokio::io::AsyncWriteExt as _;
            let sock = tokio::net::TcpSocket::new_v4().unwrap();
            if let Some(bytes) = window {
                sock.set_recv_buffer_size(bytes).unwrap();
            }
            let mut sock = sock.connect(addr).await.unwrap();
            sock.write_all(format!("GET {path} HTTP/1.1\r\nHost: t\r\n\r\n").as_bytes())
                .await
                .unwrap();
            sock
        }

        /// The head of the response on `sock`, read byte by byte: nothing
        /// of its body is taken.
        async fn head_of(sock: &mut tokio::net::TcpStream) -> String {
            use tokio::io::AsyncReadExt as _;
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                sock.read_exact(&mut byte).await.expect("a response head");
                head.push(byte[0]);
            }
            String::from_utf8(head).unwrap()
        }

        /// What is left to read on `sock`, up to the chunked end or to the
        /// connection's close, whichever comes; no clock is read.
        async fn rest_of(sock: &mut tokio::net::TcpStream) -> Vec<u8> {
            use tokio::io::AsyncReadExt as _;
            let mut got = Vec::new();
            let mut buf = vec![0u8; 64 * 1024];
            while !got.ends_with(b"\r\n0\r\n\r\n") {
                match sock.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => got.extend_from_slice(&buf[..n]),
                }
            }
            got
        }

        /// Reads `sock` to its close, on the real clock: whether the relay
        /// closed it within 10 s, and whether the bytes before the close
        /// ended a chunked body whole.
        async fn closed_by_the_relay(sock: &mut tokio::net::TcpStream) -> (bool, bool) {
            use tokio::io::AsyncReadExt as _;
            let mut tail = Vec::new();
            let mut buf = vec![0u8; 64 * 1024];
            let read = async {
                loop {
                    match sock.read(&mut buf).await {
                        Ok(0) | Err(_) => return,
                        Ok(n) => {
                            tail.extend_from_slice(&buf[..n]);
                            let keep = tail.len().saturating_sub(8);
                            tail.drain(..keep);
                        }
                    }
                }
            };
            let closed = tokio::time::timeout(Duration::from_secs(10), read)
                .await
                .is_ok();
            (closed, tail.ends_with(b"\r\n0\r\n\r\n"))
        }

        /// Waits, on the real clock, until the relay reads no more of the
        /// TD bodies `seen`: each read past what the relay queues, and no
        /// read for 300 ms.
        async fn until_no_more_is_read(seen: &[Arc<Seen>]) {
            let total = || seen.iter().map(|s| s.reads.load(SeqCst)).sum::<usize>();
            let began = std::time::Instant::now();
            let mut last = (total(), std::time::Instant::now());
            loop {
                tokio::time::sleep(Duration::from_millis(20)).await;
                let now = total();
                if now != last.0 {
                    last = (now, std::time::Instant::now());
                } else if last.1.elapsed() >= Duration::from_millis(300)
                    && seen.iter().all(|s| s.reads.load(SeqCst) > CLIENT_QUEUE)
                {
                    return;
                }
                assert!(
                    began.elapsed() < Duration::from_secs(20),
                    "the relay still reads the TD bodies after 20 s: {now} reads"
                );
            }
        }

        /// SECURITY (availability of the relay's lanes): callers who open as
        /// many streams as the TD has lanes and then stop reading, their
        /// connections left open, do not keep the lanes. Four lanes, four
        /// endless streams over real sockets whose readers take the head and
        /// nothing more, and a fifth caller who waits for a lane. Once
        /// [`WRITE_STALL`] has passed with the sockets full, and not before,
        /// the fifth caller is answered whole, with its receipt verified;
        /// within a second of that stall every lane is free again, counted;
        /// the relay has closed the four connections and the four TD
        /// bodies, and the session still serves. The clock is paused once
        /// the sockets are full. A failure is a reader that stops and holds
        /// a lane for as long as it keeps its socket: as many of them as
        /// lanes, and every other caller of the relay waits, then is told
        /// busy. Until 2026-12-11 the stall ended the relay's reading of
        /// the TD and nothing else: hyper, waiting on the full socket, no
        /// longer looked at the answer's body, which holds the lane.
        #[tokio::test]
        async fn readers_that_stop_give_their_lanes_back_after_the_write_stall() {
            const LANES: usize = 4;
            let (st, fatal) = state_of_lanes(Some(4));
            let seen: Vec<Arc<Seen>> = (0..LANES).map(|_| Arc::default()).collect();
            let app = {
                let (gushing, next) = (st.clone(), st.clone());
                let (seen, nth) = (seen.clone(), Arc::new(AtomicUsize::new(0)));
                Router::new()
                    .route(
                        "/gush",
                        get(move || {
                            let st = gushing.clone();
                            let seen = seen[nth.fetch_add(1, SeqCst)].clone();
                            async move { streamed_in_turn(st, Gush::new(seen)).await }
                        }),
                    )
                    .route(
                        "/next",
                        get(move || {
                            let st = next.clone();
                            async move {
                                let x0ne = x0ne_block(&identity(), "ok", (1, 1));
                                let source = Scripted {
                                    steps: td_stream(&["ok"], x0ne, (1, 1)).into(),
                                    clock: FakeClock::new(),
                                    seen: Arc::default(),
                                };
                                streamed_in_turn(st, source).await
                            }
                        }),
                    )
            };
            let (server, addr) = served(app, &st).await;
            let asked = Instant::now();
            let mut stopped = Vec::new();
            for _ in 0..LANES {
                let mut sock = asked_for(addr, "/gush", Some(4096)).await;
                let head = head_of(&mut sock).await;
                assert!(head.starts_with("HTTP/1.1 200"), "{head}");
                stopped.push(sock);
            }
            until_no_more_is_read(&seen).await;
            assert_eq!(st.td_turn.available_permits(), 0, "every lane is held");
            let mut next = asked_for(addr, "/next", None).await;
            tokio::time::sleep(Duration::from_millis(100)).await;

            // On the paused clock nothing below waits for a socket: the cut, the
            // fifth caller's turn and its answer written out are the relay's own.
            tokio::time::pause();
            let paused = Instant::now();
            let all_back = async {
                while st.td_turn.available_permits() < LANES {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            };
            tokio::time::timeout(WRITE_STALL + Duration::from_secs(5), all_back)
                .await
                .expect("a lane is still held 35 s after its reader stopped");
            let (waited, since_full) = (asked.elapsed(), paused.elapsed());
            tokio::time::resume();
            assert_eq!(st.td_turn.available_permits(), LANES, "each lane once");
            assert_eq!(st.in_line(), 0, "a place of the line kept");
            assert!(
                waited >= WRITE_STALL,
                "the lanes came back {waited:?} after the readers asked: before the write stall"
            );
            assert!(
                since_full <= WRITE_STALL + Duration::from_secs(1),
                "the last lane came back {since_full:?} after the sockets were full"
            );
            assert!(
                seen.iter().all(|s| s.closed()),
                "the TD body of a reader that stopped is still open"
            );
            // The fifth caller had its lane, and its answer whole.
            let answer = tokio::time::timeout(Duration::from_secs(10), rest_of(&mut next))
                .await
                .expect("the next caller's answer within 10 s of the lanes' return");
            let answer = String::from_utf8_lossy(&answer);
            assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
            assert!(answer.contains("\"receipt_verified\":true"), "{answer}");
            assert!(answer.contains("data: [DONE]"), "{answer}");
            for sock in &mut stopped {
                let (closed, whole) = closed_by_the_relay(sock).await;
                assert!(closed, "a reader that stopped still has its connection");
                assert!(!whole, "a stream cut short ended as a whole one");
            }
            assert!(!st.lost() && fatal.borrow().is_none() && !st.is_stopping());
            server.stop().await;
        }

        /// The same for an answer that no producer watches any more: every
        /// item of a 16 MiB answer already queued for the local body, its
        /// last one included, as after a TD body that ended while the socket
        /// still took bytes. Its reader takes the head and stops. The relay's
        /// own wait on a slow client ([`forward`], [`deliver`]) is over, so
        /// only the connection can tell: [`WRITE_STALL`] after the socket
        /// filled, not before, the lane is free and the connection closed,
        /// the answer cut short of its end. A failure is that lane held for
        /// as long as the reader keeps its socket, with no timer left to
        /// run. The clock is paused once the request is in.
        #[tokio::test]
        async fn an_answer_queued_for_a_reader_that_stops_gives_its_lane_back() {
            let (st, fatal) = state(&identity());
            let queued = st.clone();
            let app = Router::new().route(
                "/queued",
                get(move || {
                    let st = queued.clone();
                    async move { queued_in_turn(st).await }
                }),
            );
            let (server, addr) = served(app, &st).await;
            let asked = Instant::now();
            let mut sock = asked_for(addr, "/queued", Some(4096)).await;
            let head = head_of(&mut sock).await;
            assert!(head.starts_with("HTTP/1.1 200"), "{head}");
            tokio::time::sleep(Duration::from_millis(300)).await;
            assert_eq!(st.td_turn.available_permits(), 0, "the lane is held");

            tokio::time::pause();
            let paused = Instant::now();
            let back = async {
                while st.td_turn.available_permits() == 0 {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            };
            tokio::time::timeout(WRITE_STALL + Duration::from_secs(5), back)
                .await
                .expect("the lane is still held 35 s after the reader of a queued answer stopped");
            let (waited, since_full) = (asked.elapsed(), paused.elapsed());
            assert!(
                waited >= WRITE_STALL,
                "the lane came back {waited:?} after the reader asked: before the write stall"
            );
            assert!(
                since_full <= WRITE_STALL + Duration::from_secs(1),
                "the lane came back {since_full:?} after the socket was full"
            );
            assert_eq!(st.td_turn.available_permits(), 1);
            assert_eq!(st.in_line(), 0, "a place of the line kept");
            tokio::time::resume();
            let (closed, whole) = closed_by_the_relay(&mut sock).await;
            assert!(closed, "the reader that stopped still has its connection");
            assert!(!whole, "an answer cut short ended as a whole one");
            assert!(!st.lost() && fatal.borrow().is_none() && !st.is_stopping());
            server.stop().await;
        }

        /// A reader that reads is never cut, however long its stream: a
        /// whole stream of 31 deltas whose frames come 2 s apart, two
        /// minutes in all and four times [`WRITE_STALL`], read as it comes
        /// over a real socket, ends whole with its receipt verified, and
        /// the lane is free after it. A failure is a stall counted from the
        /// answer's first byte, or between two frames of a slow TD, which
        /// would cut every long answer. The clock is paused once the request
        /// is in, and moved by hand.
        #[tokio::test]
        async fn a_reader_that_reads_is_not_cut_however_long_its_stream() {
            let (st, fatal) = state(&identity());
            let paced = st.clone();
            let app = Router::new().route(
                "/paced",
                get(move || {
                    let st = paced.clone();
                    async move {
                        let pieces = ["a"; 31];
                        let text = pieces.concat();
                        let x0ne = x0ne_block(&identity(), &text, (3, 31));
                        let steps = td_stream(&pieces, x0ne, (3, 31))
                            .into_iter()
                            .filter(|step| !matches!(step, Step::End))
                            .map(|step| Bytes::from(bytes_of(step)))
                            .collect();
                        let source = Paced {
                            steps,
                            every: Duration::from_secs(2),
                        };
                        streamed_in_turn(st, source).await
                    }
                }),
            );
            let (server, addr) = served(app, &st).await;
            let mut sock = asked_for(addr, "/paced", None).await;
            // The clock is moved by hand, 100 ms at a time, and the runtime kept
            // from moving it itself: on a paused clock an idle runtime jumps to
            // its next timer, past bytes the kernel has not handed over yet.
            tokio::time::pause();
            let busy = tokio::spawn(async {
                loop {
                    tokio::task::yield_now().await;
                }
            });
            let asked = Instant::now();
            let reading = tokio::spawn(async move { rest_of(&mut sock).await });
            while !reading.is_finished() {
                assert!(
                    asked.elapsed() < Duration::from_mins(60),
                    "the stream has no end after an hour of its clock"
                );
                tokio::time::advance(Duration::from_millis(100)).await;
                settle().await;
            }
            busy.abort();
            let took = asked.elapsed();
            let answer = reading.await.unwrap();
            let answer = String::from_utf8_lossy(&answer);
            assert!(answer.starts_with("HTTP/1.1 200"), "{answer}");
            assert!(answer.contains("\"receipt_verified\":true"), "{answer}");
            assert!(
                answer.ends_with("data: [DONE]\n\n\r\n0\r\n\r\n"),
                "{answer}"
            );
            assert_eq!(answer.matches("\"content\":\"a\"").count(), 31, "{answer}");
            assert!(took >= WRITE_STALL * 4, "the stream took {took:?}");
            tokio::time::resume();
            for _ in 0..200 {
                if st.td_turn.available_permits() == 1 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(st.td_turn.available_permits(), 1, "the lane is free");
            assert!(!st.lost() && fatal.borrow().is_none() && !st.is_stopping());
            server.stop().await;
        }

        /// V10. An error event from the TD: `generation_failed` with the
        /// relay's own message, the TD's not copied; the session goes on.
        #[tokio::test]
        async fn a_td_error_event_is_relayed_with_a_fixed_message() {
            let id = identity();
            let mut td = Td::new();
            let role = td.role();
            let a = td.delta("a");
            let own = td.error();
            let forged = data(&json!({"error": {
                "message": "SECRET from the TD", "type": "x0ne_engine", "code": "generation_failed"}}));
            for error in [own, forged] {
                let (st, fatal) = state(&id);
                let clock = FakeClock::new();
                let steps = vec![
                    Step::Bytes(bytes_of_ref(&role)),
                    Step::Bytes(bytes_of_ref(&a)),
                    error,
                    Step::Break,
                ];
                let mut run = launch(&st, &clock, steps, true);
                let read = read_all(&mut run).await;
                run.task.await.unwrap();
                assert!(!read.last);
                let (code, message) = read.error();
                assert_eq!(code, "generation_failed");
                assert_eq!(message, GENERATION);
                assert!(!read.text().contains("SECRET"), "{}", read.text());
                assert!(!st.lost() && fatal.borrow().is_none() && !st.is_stopping());
                assert!(run.seen.closed());
            }
        }

        /// A TD body that ends right after its error event keeps its
        /// connection for the next request, as a whole stream does; one that
        /// breaks, sends more or stays silent is closed. The client reads the
        /// same event and the session goes on, whichever it is.
        #[tokio::test]
        async fn a_td_body_that_ends_after_its_error_event_keeps_its_connection() {
            let id = identity();
            let mut td = Td::new();
            let role = bytes_of(td.role());
            let a = bytes_of(td.delta("a"));
            let error = bytes_of(td.error());
            let mut joined = error.clone();
            joined.extend_from_slice(b": \n\n");
            let ends: [(&str, Vec<Step>, bool); 5] = [
                ("end", vec![Step::Bytes(error.clone()), Step::End], true),
                (
                    "break",
                    vec![Step::Bytes(error.clone()), Step::Break],
                    false,
                ),
                ("more", vec![Step::Bytes(joined), Step::End], false),
                (
                    "more after",
                    vec![Step::Bytes(error.clone()), Step::Bytes(b": \n\n".to_vec())],
                    false,
                ),
                (
                    "silent",
                    vec![
                        Step::Bytes(error.clone()),
                        Step::Advance(ERROR_END),
                        Step::Hang,
                    ],
                    false,
                ),
            ];
            for (name, end, kept) in ends {
                let (st, fatal) = state(&id);
                let clock = FakeClock::new();
                let mut steps = vec![Step::Bytes(role.clone()), Step::Bytes(a.clone())];
                steps.extend(end);
                let mut run = launch(&st, &clock, steps, false);
                let read = read_all(&mut run).await;
                run.task.await.unwrap();
                assert_eq!(
                    read.error(),
                    ("generation_failed".into(), GENERATION.into()),
                    "{name}"
                );
                assert!(!st.lost() && fatal.borrow().is_none() && !st.is_stopping());
                assert_eq!(run.seen.kept.load(SeqCst), kept, "{name}");
                assert!(run.seen.dropped.load(SeqCst), "{name}");
            }
        }

        /// The TD's refusal in its turn, its stream's one event after
        /// padding comments, is the client's only item: the TD's status and
        /// error, answered as a status (`stream_reply`).
        /// The session goes on, and the TD's connection is kept when its
        /// body ends there. The same event after a chunk, or with a status
        /// that is not a 4xx or 5xx, or without a message, breaks the
        /// protocol: the session stops.
        #[tokio::test]
        async fn a_td_refusal_in_its_turn_is_the_only_item_and_out_of_place_breaks_the_protocol() {
            let id = identity();
            let mut td = Td::new();
            let role = bytes_of(td.role());
            let message = "the prompt is 24 tokens and this model's context is 16";
            let refusal = |status: Value, message: Value| {
                data(&json!({
                    "error": {"message": message, "type": "x0ne_engine", "param": null, "code": null},
                    "x0ne_status": status,
                }))
            };
            let (st, fatal) = state(&id);
            let clock = FakeClock::new();
            let steps = vec![
                Step::Bytes(b": \n\n".to_vec()),
                refusal(json!(413), json!(message)),
                Step::End,
            ];
            let mut run = launch(&st, &clock, steps, false);
            let Some(Out::Refused(answer)) = run.rx.recv().await else {
                panic!("the refusal first");
            };
            assert!(run.rx.recv().await.is_none(), "and alone");
            run.task.await.unwrap();
            assert_eq!(answer.status, StatusCode::PAYLOAD_TOO_LARGE);
            let refused = refused_by_td(&answer);
            assert_eq!(refused.status(), StatusCode::PAYLOAD_TOO_LARGE);
            let body = axum::body::to_bytes(refused.into_body(), 1 << 16)
                .await
                .unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["error"]["message"], message, "{body}");
            assert!(body.get("x0ne_status").is_none(), "{body}");
            assert!(!st.lost() && fatal.borrow().is_none() && !st.is_stopping());
            assert!(run.seen.kept.load(SeqCst));

            let out_of_place: [(&str, Vec<Step>); 4] = [
                (
                    "after the role",
                    vec![
                        Step::Bytes(role),
                        refusal(json!(413), json!(message)),
                        Step::End,
                    ],
                ),
                (
                    "a 200",
                    vec![refusal(json!(200), json!(message)), Step::End],
                ),
                (
                    "a string",
                    vec![refusal(json!("413"), json!(message)), Step::End],
                ),
                (
                    "no message",
                    vec![refusal(json!(413), Value::Null), Step::End],
                ),
            ];
            for (name, steps) in out_of_place {
                let (st, _fatal) = state(&id);
                let clock = FakeClock::new();
                let mut run = launch(&st, &clock, steps, false);
                let read = read_all(&mut run).await;
                run.task.await.unwrap();
                assert_eq!(read.error().0, "stream_protocol", "{name}");
                assert!(st.is_stopping(), "{name}");
            }
        }

        /// Whether each item queued for the client so far is `Failed`.
        fn queued(run: &mut Run) -> Vec<bool> {
            let mut items = Vec::new();
            while let Ok(out) = run.rx.try_recv() {
                items.push(matches!(out, Out::Failed(_)));
            }
            items
        }

        /// The TD's body end after its error event is read before the event
        /// is queued for the client, as a whole stream's end is before its
        /// final: the connection is back in the pool when the client's body
        /// ends. A TD body still open holds the event until the stream's
        /// deadline at most, even when that comes before [`ERROR_END`].
        #[tokio::test]
        async fn a_failed_streams_td_connection_is_kept_before_its_event_is_queued() {
            let id = identity();
            let mut td = Td::new();
            let role = bytes_of(td.role());
            let a = bytes_of(td.delta("a"));
            let error = bytes_of(td.error());

            let (st, _fatal) = state(&id);
            let clock = FakeClock::new();
            let gate = Arc::new(Notify::new());
            let steps = vec![
                Step::Bytes(role.clone()),
                Step::Bytes(a.clone()),
                Step::Bytes(error.clone()),
                Step::Gate(gate.clone()),
                Step::End,
            ];
            let mut run = launch(&st, &clock, steps, false);
            settle().await;
            let early = queued(&mut run);
            assert!(
                !early.is_empty() && !early.contains(&true),
                "the event waits for the TD's body end: {early:?}"
            );
            gate.notify_one();
            let mut kept_at_event = None;
            while let Some(out) = run.rx.recv().await {
                if matches!(out, Out::Failed(_)) {
                    kept_at_event = Some(run.seen.kept.load(SeqCst));
                }
            }
            run.task.await.unwrap();
            assert_eq!(kept_at_event, Some(true), "kept before the event");

            let (st, _fatal) = state(&id);
            let clock = FakeClock::new();
            let steps = vec![
                Step::Bytes(role),
                Step::Bytes(a),
                Step::Advance(CHAT_TIMEOUT.checked_sub(ERROR_END / 2).unwrap()),
                Step::Bytes(error),
                Step::Hang,
            ];
            let mut run = launch(&st, &clock, steps, false);
            settle().await;
            assert!(!queued(&mut run).contains(&true), "the TD's end awaited");
            clock.advance(ERROR_END / 2);
            settle().await;
            assert_eq!(queued(&mut run), [true], "the event at the deadline");
            run.task.await.unwrap();
            assert!(run.seen.closed(), "a TD body still open is closed");
        }

        /// A client that leaves a stream the TD froze, over 1 s without a
        /// byte, loses the session; one that leaves a live stream does not.
        /// A failure is a frozen stream that ends with no trace.
        #[tokio::test]
        async fn a_client_that_leaves_a_frozen_stream_loses_the_session() {
            let id = identity();
            let ms = Duration::from_millis;
            for (silence, lost) in [(ms(900), false), (FROZEN + ms(100), true)] {
                let (st, fatal) = state(&id);
                let clock = FakeClock::new();
                let mut td = Td::new();
                let steps = vec![td.role(), td.delta("a"), Step::Advance(silence), Step::Hang];
                let mut run = launch(&st, &clock, steps, false);
                let (role, _) = item(run.rx.recv().await.unwrap());
                let (a, _) = item(run.rx.recv().await.unwrap());
                assert!(role.contains("assistant") && a.contains("\"a\""));
                settle().await;
                assert_eq!(clock.now(), clock.base + silence);
                drop(run.rx);
                run.task.await.unwrap();
                assert_eq!(st.lost(), lost, "{silence:?}");
                assert!(fatal.borrow().is_none() && !st.is_stopping(), "{silence:?}");
                assert!(run.seen.closed(), "{silence:?}");
            }
        }

        /// The session stops while a whole stream's final waits for its
        /// client: `session_stopped` goes out instead. A failure is a final
        /// marked verified after the session was declared failed.
        #[tokio::test]
        async fn a_final_still_waiting_for_its_client_is_not_sent_once_the_session_stops() {
            let id = identity();
            let (st, fatal) = state(&id);
            let clock = FakeClock::new();
            // With the role chunk, these deltas fill the client's queue.
            let pieces: Vec<String> = (1..CLIENT_QUEUE).map(|i| format!("p{i}")).collect();
            let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
            let steps = td_stream(&refs, x0ne_block(&id, &pieces.concat(), (3, 3)), (3, 3));
            let mut run = launch(&st, &clock, steps, false);
            settle().await;
            assert!(!run.task.is_finished(), "the final waits for the client");
            st.stop_streams();
            settle().await;
            let read = read_all(&mut run).await;
            run.task.await.unwrap();
            assert!(
                !read.last && !read.text().contains("receipt_verified"),
                "{}",
                read.text()
            );
            assert_eq!(
                read.error(),
                ("session_stopped".to_string(), STOPPED.to_string())
            );
            assert!(!st.lost() && fatal.borrow().is_none());
        }

        /// A client that stops reading near the end of the 15 min: the
        /// stream is cut at 15 min, not 30 s after its last item. A failure
        /// is a stream that outlives its bound by the write stall.
        #[tokio::test]
        async fn the_15_min_bound_holds_while_the_client_is_waited_on() {
            let id = identity();
            let (st, fatal) = state(&id);
            let clock = FakeClock::new();
            let secs = Duration::from_secs;
            let mut td = Td::new();
            let mut steps = vec![td.role()];
            for _ in 0..44 {
                steps.push(Step::Advance(secs(20)));
                steps.push(td.delta("x"));
            }
            steps.push(Step::Advance(secs(15)));
            let mut burst = Vec::new();
            for _ in 0..=CLIENT_QUEUE {
                burst.extend(bytes_of(td.delta("y")));
            }
            steps.push(Step::Bytes(burst));
            steps.push(Step::Hang);
            let mut run = launch(&st, &clock, steps, false);
            for _ in 0..45 {
                run.rx.recv().await.unwrap();
            }
            settle().await;
            assert_eq!(clock.now(), clock.base + secs(895));
            assert!(!run.task.is_finished(), "the client is waited on");
            clock.advance(secs(4));
            settle().await;
            assert!(!run.task.is_finished(), "not before 15 min");
            clock.advance(secs(1));
            settle().await;
            assert!(run.task.is_finished(), "cut at 15 min, not at 925 s");
            assert!(st.lost() && fatal.borrow().is_none());
            assert!(run.seen.closed());
            assert!(!read_all(&mut run).await.last);
        }

        // ── the body to the local client ─────────────────────────────────

        /// Over real HTTP: `Last` and `Failed` end the body clean; a body
        /// closed without either still delivers its bytes, then a body error.
        /// hyper 1.11.1 drops a frame unsent when the body errs in the same poll.
        #[tokio::test]
        async fn the_client_body_ends_clean_only_after_its_last_item_or_its_error_event() {
            for (end, clean) in [("bytes", false), ("failed", true), ("last", true)] {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();
                let app = Router::new().route(
                    "/",
                    get(move || async move {
                        let (tx, rx) = mpsc::channel(CLIENT_QUEUE);
                        tokio::spawn(async move {
                            let _ = tx
                                .send(Out::Bytes(Bytes::from_static(b"data: 1\n\n")))
                                .await;
                            let bytes = Bytes::from_static(b"data: {\"error\":{}}\n\n");
                            let _ = tx
                                .send(match end {
                                    "last" => Out::Last(bytes),
                                    "failed" => Out::Failed(bytes),
                                    _ => Out::Bytes(bytes),
                                })
                                .await;
                        });
                        Body::new(RelayBody {
                            rx,
                            first: None,
                            flow: Flow::Open,
                        })
                    }),
                );
                let server = serve(listener, addr, app, None);
                let mut resp = reqwest::Client::new()
                    .get(format!("http://{addr}/"))
                    .send()
                    .await
                    .unwrap();
                let mut bytes = Vec::new();
                let ended_clean = loop {
                    match resp.chunk().await {
                        Ok(Some(chunk)) => bytes.extend_from_slice(&chunk),
                        Ok(None) => break true,
                        Err(_) => break false,
                    }
                };
                assert_eq!(
                    String::from_utf8_lossy(&bytes),
                    "data: 1\n\ndata: {\"error\":{}}\n\n",
                    "{end}"
                );
                assert_eq!(ended_clean, clean, "{end}");
                server.stop().await;
            }
        }

        /// One HTTP/1.1 response read off `sock`: up to the chunked end, or
        /// to the connection's close when it never comes.
        async fn chunked_response(sock: &mut tokio::net::TcpStream) -> Vec<u8> {
            use tokio::io::AsyncReadExt;
            let mut got = Vec::new();
            let mut buf = [0u8; 4096];
            let read = async {
                while !got.ends_with(b"\r\n0\r\n\r\n") {
                    match sock.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => got.extend_from_slice(&buf[..n]),
                    }
                }
            };
            tokio::time::timeout(Duration::from_secs(10), read)
                .await
                .expect("an end or a close within 10 s");
            got
        }

        /// Over a raw socket: a relayed stream that the TD ends in a failed
        /// generation writes its error event, then the chunked end, and the
        /// connection carries the next request. A failure is a cut after the
        /// event, which HTTP clients report in place of the event.
        #[tokio::test]
        async fn an_error_event_ends_the_client_body_clean_and_keeps_its_connection() {
            use tokio::io::AsyncWriteExt;
            let id = identity();
            let (st, _fatal) = state(&id);
            let clock = FakeClock::new();
            let app = Router::new().route(
                "/",
                get(move || {
                    let (st, clock) = (st.clone(), clock.clone());
                    async move {
                        let mut td = Td::new();
                        let steps = vec![td.role(), td.delta("a"), td.error(), Step::Break];
                        let source = Scripted {
                            steps: steps.into(),
                            clock: clock.clone(),
                            seen: Arc::default(),
                        };
                        let (tx, rx) = mpsc::channel(CLIENT_QUEUE);
                        let started = clock.now();
                        tokio::spawn(relay_stream(
                            st,
                            source,
                            tx,
                            false,
                            HeldAsk::default(),
                            clock,
                            started,
                        ));
                        Body::new(RelayBody {
                            rx,
                            first: None,
                            flow: Flow::Open,
                        })
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server = serve(listener, addr, app, None);
            let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
            let event = format!(
                "data: {}\n\n\r\n0\r\n\r\n",
                json!({ "error": { "message": GENERATION, "type": "x0ne_engine",
                                   "code": "generation_failed" } })
            );
            for n in 0..2 {
                sock.write_all(b"GET / HTTP/1.1\r\nHost: t\r\n\r\n")
                    .await
                    .unwrap();
                let got = chunked_response(&mut sock).await;
                let text = String::from_utf8_lossy(&got);
                assert!(text.starts_with("HTTP/1.1 200"), "request {n}: {text}");
                assert!(text.contains("\"a\""), "request {n}: {text}");
                assert!(text.ends_with(&event), "request {n}: {text}");
            }
            server.stop().await;
        }

        // ── retry headers ────────────────────────────────────────────────

        /// Over the real router: the relay's own 5xx, a TD it cannot reach
        /// (502) then the lost session (503), say `x-should-retry: false`
        /// and no `Retry-After`; a 400 and a 200 carry neither.
        #[tokio::test]
        async fn the_relays_own_5xx_say_not_to_retry() {
            let (st, _fatal) = state(&identity());
            let server = start(st.clone(), "127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", server.listen);
            let bearer = crate::cloud_config::hex(&[1u8; 32]);
            let http = reqwest::Client::builder().no_proxy().build().unwrap();
            let mut tools = chat_body();
            tools["tools"] = json!([]);
            for (body, want) in [(tools, 400), (chat_body(), 502), (chat_body(), 503)] {
                let resp = http
                    .post(format!("{base}/v1/chat/completions"))
                    .bearer_auth(&bearer)
                    .json(&body)
                    .send()
                    .await
                    .unwrap();
                let (status, headers) = (resp.status().as_u16(), resp.headers().clone());
                let text = resp.text().await.unwrap();
                assert_eq!(status, want, "{text}");
                assert_eq!(headers.get("retry-after"), None, "{text}");
                if want == 400 {
                    assert!(!headers.contains_key("x-should-retry"), "{text}");
                } else {
                    assert_eq!(headers["x-should-retry"], "false", "{text}");
                }
            }
            assert!(st.lost());
            let resp = http
                .get(format!("{base}/x0ne/v1/status"))
                .bearer_auth(&bearer)
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            assert!(!resp.headers().contains_key("x-should-retry"));
            server.stop().await;
        }

        /// A raw request on a new connection to `addr`: the head of a POST
        /// to `path` with the endpoint's `Host` and bearer, announcing `announced`
        /// bytes of body, then `sent` of them.
        async fn sending(
            addr: std::net::SocketAddr,
            path: &str,
            announced: usize,
            sent: usize,
        ) -> tokio::net::TcpStream {
            use tokio::io::AsyncWriteExt as _;
            let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
            let bearer = crate::cloud_config::hex(&[1u8; 32]);
            let head = format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {bearer}\r\n\
                 Content-Type: application/json\r\nContent-Length: {announced}\r\n\r\n",
                addr.port()
            );
            sock.write_all(head.as_bytes()).await.unwrap();
            let body = vec![b' '; 64 * 1024];
            let mut left = sent;
            while left > 0 {
                let n = left.min(body.len());
                sock.write_all(&body[..n]).await.unwrap();
                left -= n;
            }
            sock
        }

        /// What the relay wrote on `sock` until it closed it, within 10 s
        /// of the real clock, and whether it did close it then.
        async fn answer_and_close(sock: &mut tokio::net::TcpStream) -> (String, bool) {
            use tokio::io::AsyncReadExt as _;
            let mut got = Vec::new();
            let mut buf = vec![0u8; 16 * 1024];
            let read = async {
                loop {
                    match sock.read(&mut buf).await {
                        Ok(0) | Err(_) => return,
                        Ok(n) => got.extend_from_slice(&buf[..n]),
                    }
                }
            };
            let closed = tokio::time::timeout(Duration::from_secs(10), read)
                .await
                .is_ok();
            (String::from_utf8_lossy(&got).into_owned(), closed)
        }

        /// A request body whose one frame is there only at `at`: nothing
        /// before, then the frame and the body's end. Its length is known
        /// from the start, as with a `Content-Length`.
        struct ComesAt {
            at: Pin<Box<tokio::time::Sleep>>,
            frame: Option<Bytes>,
            len: u64,
        }

        impl hyper::body::Body for ComesAt {
            type Data = Bytes;
            type Error = axum::Error;

            fn poll_frame(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
                if self.frame.is_none() {
                    return Poll::Ready(None);
                }
                if self.at.as_mut().poll(cx).is_pending() {
                    return Poll::Pending;
                }
                Poll::Ready(self.frame.take().map(|frame| Ok(Frame::data(frame))))
            }

            fn is_end_stream(&self) -> bool {
                self.frame.is_none()
            }

            fn size_hint(&self) -> hyper::body::SizeHint {
                hyper::body::SizeHint::with_exact(self.len)
            }
        }

        /// A body is cut at its time even when its last bytes are there by
        /// the time the relay looks. Through the endpoint's router, a chat
        /// request whose whole body comes in one frame. Come 100 ms before
        /// its 30 s ([`BODY_WITHIN`]) and read 50 ms before them, it is
        /// sent on (502: no TD here). Come 100 ms after them, or at them,
        /// with the relay's task not run in between, as a loaded relay's
        /// would not be, it is answered 408 and nothing is sent to a TD;
        /// and so is one come 100 ms before them that the relay reads only
        /// 50 ms after them: what counts is when the relay finds the body
        /// whole. The clock is paused and moved in one step to the relay's
        /// next look, so that the frame and the body's time are both there
        /// at it. Until 2026-12-12 a frame that was ready was given before
        /// the time was looked at: a body completed late was taken whole.
        #[tokio::test(start_paused = true)]
        async fn a_body_whose_last_bytes_come_after_its_time_is_cut() {
            use hyper::service::Service as _;
            let within = crate::server::BODY_TIMEOUT;
            let ms = Duration::from_millis;
            // When the body's one frame comes, and when the relay next runs.
            let before = within.saturating_sub(ms(100));
            for (comes, looks) in [
                (before, within.saturating_sub(ms(50))),
                (within + ms(100), within + ms(101)),
                (within, within + ms(1)),
                (before, within + ms(50)),
            ] {
                let cut = looks >= within;
                let (st, _fatal) = state(&identity());
                let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
                let body = Bytes::from(chat_body().to_string());
                let req = axum::http::Request::post("/v1/chat/completions")
                    .header("host", "127.0.0.1:0")
                    .header(
                        "authorization",
                        format!("Bearer {}", crate::cloud_config::hex(&[1u8; 32])),
                    )
                    .header("content-type", "application/json")
                    .body(Body::new(ComesAt {
                        at: Box::pin(tokio::time::sleep(comes)),
                        len: body.len() as u64,
                        frame: Some(body),
                    }))
                    .unwrap();
                let answering = tokio::spawn(svc.call(req));
                // The relay waits for the body, its time counted from here.
                for _ in 0..10 {
                    tokio::task::yield_now().await;
                }
                assert!(
                    !answering.is_finished(),
                    "{comes:?}: answered without a body"
                );
                // One step of the clock to the relay's next look: the frame
                // is there by then, and the body's time has passed or not.
                tokio::time::advance(looks).await;
                let resp = tokio::time::timeout(Duration::from_secs(60), answering)
                    .await
                    .expect("answered")
                    .unwrap()
                    .unwrap();
                let status = resp.status();
                if cut {
                    assert_eq!(
                        status,
                        StatusCode::REQUEST_TIMEOUT,
                        "a body whose last bytes came {comes:?} after its head, read {looks:?} \
                         after it, was taken"
                    );
                    assert!(!st.lost(), "{comes:?}: a body cut reached the TD");
                } else {
                    assert_eq!(
                        status,
                        StatusCode::BAD_GATEWAY,
                        "a body whole {comes:?} after its head is sent on to the TD"
                    );
                }
            }
        }

        /// A raw chunked request on a new connection to `addr`: the head of
        /// a POST to `path` with the endpoint's `Host` and bearer and no
        /// `Content-Length`, then one chunk of one byte: its body has no
        /// end yet, and no announced size.
        async fn sending_chunked(addr: std::net::SocketAddr, path: &str) -> tokio::net::TcpStream {
            use tokio::io::AsyncWriteExt as _;
            let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
            let bearer = crate::cloud_config::hex(&[1u8; 32]);
            let head = format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {bearer}\r\n\
                 Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n1\r\n \r\n",
                addr.port()
            );
            sock.write_all(head.as_bytes()).await.unwrap();
            sock
        }

        /// Whether the relay has written nothing on `sock` so far.
        fn unanswered(sock: &tokio::net::TcpStream) -> bool {
            let mut byte = [0u8; 1];
            matches!(sock.try_read(&mut byte), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock)
        }

        /// What the relay answers a request it tells busy at once, read
        /// from `sock` until it closes; panics with `who` if it is not the
        /// relay's busy 503 within 2 s.
        async fn told_busy_at_once(mut sock: tokio::net::TcpStream, who: &str) {
            let began = std::time::Instant::now();
            let (text, _) = answer_and_close(&mut sock).await;
            assert!(
                text.starts_with("HTTP/1.1 503"),
                "{who}: not told busy at once ({:?}): {text}",
                began.elapsed()
            );
            assert!(
                text.to_ascii_lowercase().contains("retry-after: 5"),
                "{who}: {text}"
            );
            assert!(text.contains(r#""code":"busy""#), "{who}: {text}");
            assert!(
                began.elapsed() < Duration::from_secs(2),
                "{who}: told busy after {:?}",
                began.elapsed()
            );
        }

        /// Waits, 5 s at most, for the relay to hold `places` places.
        async fn in_line_becomes(st: &LocalState, places: usize, when: &str) {
            for _ in 0..500 {
                if st.in_line() == places {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(st.in_line(), places, "the places held, {when}");
        }

        /// Every chat request takes one place, whatever it announces: a
        /// `Content-Length` of one byte or of a tebibyte, the most of its
        /// route or past it, a chunked body, on either route. A request
        /// without a body takes one and gives it back with its answer; each
        /// sender that hangs up gives its place back. A failure is a request
        /// that takes no place, and waits outside the line, or one that
        /// keeps its place once it is gone.
        #[tokio::test]
        async fn a_request_takes_one_place_whatever_it_announces() {
            let sealed = x0ne_sdk::e2e::MAX_SEALED_STREAM_REQUEST;
            let (st, _fatal) = state(&identity());
            let server = start(st.clone(), "127.0.0.1:0").await.unwrap();
            let addr = server.listen;
            let (chat, e2e) = ("/v1/chat/completions", "/v2/e2e/chat");
            let mut open = Vec::new();
            for (path, announced) in [
                (chat, Some(1)),
                (chat, Some(70_000)),
                (e2e, Some(300_001)),
                (chat, Some(MAX_CHAT_REQUEST)),
                (chat, Some(MAX_CHAT_REQUEST + 1)),
                (chat, Some(1 << 40)),
                (e2e, Some(sealed)),
                (e2e, Some(sealed + 1)),
                (chat, None),
                (e2e, None),
            ] {
                let sock = match announced {
                    Some(bytes) => sending(addr, path, bytes, 0).await,
                    None => sending_chunked(addr, path).await,
                };
                in_line_becomes(
                    &st,
                    open.len() + 1,
                    &format!("{path}, announcing {announced:?}"),
                )
                .await;
                assert!(unanswered(&sock), "{path}, {announced:?}: answered");
                open.push(sock);
            }
            // No body at all: a place while it is answered, then none.
            let mut none = sending(addr, chat, 0, 0).await;
            let (text, _) = tokio::time::timeout(Duration::from_secs(10), async {
                use tokio::io::AsyncReadExt as _;
                let mut got = vec![0u8; 4096];
                let n = none.read(&mut got).await.unwrap();
                (String::from_utf8_lossy(&got[..n]).into_owned(), n)
            })
            .await
            .expect("a request without a body is answered");
            assert!(text.starts_with("HTTP/1.1 4"), "{text}");
            assert!(!text.starts_with("HTTP/1.1 408"), "{text}");
            in_line_becomes(&st, open.len(), "a request without a body, answered").await;
            // Each sender that hangs up gives its place back.
            while let Some(sock) = open.pop() {
                drop(sock);
                in_line_becomes(&st, open.len(), "after a sender hung up").await;
            }
            server.stop().await;
        }

        /// A request holds its place until it ends, not only while its body
        /// comes in: three requests of 300 kB whose bodies came whole wait in
        /// their handler, as a request waits for its turn, and hold three
        /// places; an answer whose body is still being written holds its
        /// place until that body ends; once all are answered, and once a
        /// request whose handler panics is, no place is held. A failure is a
        /// place given back while its request still waits or still writes
        /// its answer: the line would then bound nothing.
        #[tokio::test]
        async fn a_request_holds_its_place_until_its_answer_ends() {
            const BODY: usize = 300_000;
            let (st, _fatal) = state(&identity());
            let entered = Arc::new(AtomicUsize::new(0));
            let open = Arc::new(Notify::new());
            let (tx, rx) = tokio::sync::mpsc::channel::<Bytes>(1);
            let rx = Arc::new(std::sync::Mutex::new(Some(rx)));
            let app = {
                let (entered, open) = (entered.clone(), open.clone());
                Router::new()
                    .route(
                        "/x",
                        post(move |body: Bytes| {
                            let (entered, open) = (entered.clone(), open.clone());
                            async move {
                                entered.fetch_add(1, SeqCst);
                                open.notified().await;
                                body.len().to_string()
                            }
                        }),
                    )
                    .route(
                        "/stream",
                        post(move || {
                            let rx = rx.lock().unwrap().take().expect("one stream");
                            async move { Body::new(Parts(rx)) }
                        }),
                    )
                    .route(
                        "/panics",
                        post(|body: Bytes| async move {
                            assert!(body.is_empty(), "a handler that panics with its body");
                        }),
                    )
                    .layer(axum::middleware::from_fn_with_state(st.clone(), receiving))
            };
            let (server, addr) = served(app, &st).await;
            let http = reqwest::Client::builder().no_proxy().build().unwrap();
            let asked: Vec<_> = (0..3)
                .map(|_| {
                    let req = http.post(format!("http://{addr}/x")).body(vec![b'x'; BODY]);
                    tokio::spawn(async move { req.send().await.unwrap().text().await.unwrap() })
                })
                .collect();
            for _ in 0..500 {
                if entered.load(SeqCst) == 3 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(entered.load(SeqCst), 3, "the three bodies read");
            assert_eq!(
                st.in_line(),
                3,
                "requests that wait with their bodies hold their places"
            );
            while !asked.iter().all(tokio::task::JoinHandle::is_finished) {
                open.notify_waiters();
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            for a in asked {
                assert_eq!(a.await.unwrap(), BODY.to_string());
            }
            in_line_becomes(&st, 0, "after the three answers").await;
            // An answer still being written holds its place.
            let mut streamed = http
                .post(format!("http://{addr}/stream"))
                .send()
                .await
                .unwrap();
            tx.send(Bytes::from_static(b"part")).await.unwrap();
            assert_eq!(
                streamed.chunk().await.unwrap().as_deref(),
                Some(&b"part"[..])
            );
            assert_eq!(
                st.in_line(),
                1,
                "an answer being written gave its place back"
            );
            drop(tx);
            assert_eq!(streamed.chunk().await.unwrap(), None);
            in_line_becomes(&st, 0, "after the streamed answer ended").await;
            let panicked = http
                .post(format!("http://{addr}/panics"))
                .body(vec![b'x'; BODY])
                .send()
                .await
                .unwrap();
            assert_eq!(panicked.status(), StatusCode::INTERNAL_SERVER_ERROR);
            in_line_becomes(&st, 0, "after a request whose handler panicked").await;
            server.stop().await;
        }

        // ── a chat body held as its bytes ────────────────────────────────

        /// `chat`'s answer to `body` on `st`, asked in a task of its own:
        /// its status and its text.
        fn asks_chat(
            st: &Arc<LocalState>,
            body: &str,
        ) -> tokio::task::JoinHandle<(StatusCode, String)> {
            let st = st.clone();
            let body = JsonBytes(Bytes::copy_from_slice(body.as_bytes()));
            tokio::spawn(async move {
                let resp = chat(State(st), None, None, None, Ok(body)).await;
                let status = resp.status();
                let said = axum::body::to_bytes(resp.into_body(), 1 << 20)
                    .await
                    .unwrap();
                (status, String::from_utf8_lossy(&said).into_owned())
            })
        }

        /// The answer of a request asked by [`asks_chat`], which nothing
        /// holds back any more: one that never comes ends the test, on
        /// its paused clock, in place of hanging it.
        async fn answered(
            asked: tokio::task::JoinHandle<(StatusCode, String)>,
            when: &str,
        ) -> (StatusCode, String) {
            tokio::time::timeout(Duration::from_secs(600), asked)
                .await
                .unwrap_or_else(|_| panic!("{when}: not answered 600 s later"))
                .unwrap()
        }

        /// A chat body is decoded once, one at a time, under the relay's
        /// one turn to decode, in its request's place. While another body
        /// is being decoded, a malformed one is not refused yet and a valid
        /// one not checked, each in its place; both are once that turn is
        /// let go. A request whose turn for the TD comes while another body
        /// is being decoded is sent at once: its body was made ready for
        /// the TD as it was checked, and nothing is decoded in its turn. One
        /// whose wait runs out while it waits to be decoded is told busy,
        /// nothing sent, its place back. A failure is a body decoded beside
        /// another, or decoded again in its turn: the decoded forms the
        /// relay holds at once are then as many as its threads, or as the
        /// requests it has.
        #[tokio::test(start_paused = true)]
        async fn a_chat_body_is_decoded_once_one_at_a_time_in_its_place() {
            let whole = chat_body().to_string();
            let stream = json!({
                "model": "m", "stream": true,
                "messages": [{ "role": "user", "content": "hi" }],
            })
            .to_string();

            // As it comes.
            let (st, _fatal) = state(&identity());
            let decoding = st.decoding.turn().await;
            let malformed = asks_chat(&st, "{\"messages\": [");
            let valid = asks_chat(&st, &whole);
            settle().await;
            assert!(
                !malformed.is_finished() && !valid.is_finished(),
                "a body was checked while another was being decoded"
            );
            assert_eq!(
                st.in_line(),
                2,
                "a body waits to be decoded outside its place"
            );
            drop(decoding);
            let (status, said) = answered(malformed, "a malformed body, the gate free").await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{said}");
            assert!(
                said.contains("Failed to parse the request body as JSON"),
                "{said}"
            );
            // Checked, then sent to a TD that is not there.
            let (status, said) = answered(valid, "a valid body, the gate free").await;
            assert_eq!(status, StatusCode::BAD_GATEWAY, "{said}");

            // In its turn.
            for body in [&whole, &stream] {
                let (st, _fatal) = state(&identity());
                let turn = st.td_turn.clone().acquire_owned().await.unwrap();
                let waits = asks_chat(&st, body);
                settle().await;
                assert_eq!(st.in_line(), 1, "checked, and in the line: {body}");
                let decoding = st.decoding.turn().await;
                drop(turn);
                let (status, said) = answered(waits, "in its turn, the gate taken").await;
                assert_eq!(status, StatusCode::BAD_GATEWAY, "{body}: {said}");
                assert!(st.lost(), "sent to a TD that is not there");
                drop(decoding);
            }

            // Its wait runs out before it could be decoded.
            for body in [&whole, &stream] {
                let (st, _fatal) = state(&identity());
                let decoding = st.decoding.turn().await;
                let waits = asks_chat(&st, body);
                tokio::time::sleep(TD_BUSY_WAIT_AT_MOST + Duration::from_secs(1)).await;
                let (status, said) =
                    answered(waits, "its wait ran out, the gate still taken").await;
                assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}: {said}");
                assert!(said.contains(crate::server::BUSY_CODE), "{body}: {said}");
                assert!(!st.lost(), "{body}: sent after its wait");
                drop(decoding);
                assert_eq!(st.in_line(), 0, "{body}: its place in the line");
            }
        }

        /// A chat body with its tokens spelled and spaced at random: 1 to
        /// 4 messages of drawn texts, some of their characters as `\u`
        /// escapes, the fields in a drawn order with the optional ones in
        /// or out, numbers in several spellings, a field given twice.
        fn drawn_chat_body(rng: &mut crate::prop_kit_tests::Rng) -> String {
            let space = |rng: &mut crate::prop_kit_tests::Rng| {
                *rng.pick(&["", "", " ", "\n", "\t ", "  \r\n"])
            };
            // A JSON string of `text`, some characters escaped as \uXXXX.
            let string = |rng: &mut crate::prop_kit_tests::Rng, text: &str| {
                let mut out = String::from("\"");
                for c in text.chars() {
                    let mut units = [0u16; 2];
                    if rng.chance(1, 5) {
                        for unit in c.encode_utf16(&mut units) {
                            out.push_str(&format!("\\u{unit:04x}"));
                        }
                    } else {
                        let plain = serde_json::to_string(&c.to_string()).unwrap();
                        out.push_str(&plain[1..plain.len() - 1]);
                    }
                }
                out.push('"');
                out
            };
            let mut messages = Vec::new();
            for _ in 0..rng.between(1, 4) {
                let role = *rng.pick(&["user", "system", "assistant"]);
                let role = string(rng, role);
                let content = crate::prop_kit_tests::gen_string(rng);
                let content = string(rng, &content);
                let (a, b, c) = (space(rng), space(rng), space(rng));
                messages.push(if rng.chance(1, 2) {
                    format!("{{{a}\"role\"{b}:{c}{role},\"content\":{content}{a}}}")
                } else {
                    format!("{{\"content\"{a}:{content}{b},{c}\"role\":{role}}}")
                });
            }
            let between = format!("{},{}", space(rng), space(rng));
            let mut fields = vec![format!("\"messages\":[{}]", messages.join(&between))];
            if rng.chance(1, 2) {
                fields.push(format!("\"model\":{}", string(rng, "m")));
            }
            if rng.chance(1, 2) {
                fields.push(format!("\"max_tokens\":{}", rng.between(1, 64)));
            }
            if rng.chance(1, 2) {
                let t = *rng.pick(&["0.5", "5e-1", "1", "1.0", "0.25E0", "2", "1e-7"]);
                fields.push(format!("\"temperature\":{t}"));
                if rng.chance(1, 2) {
                    let seed = *rng.pick(&["7", "-1", "18446744073709551615"]);
                    fields.push(format!("\"seed\":{seed}"));
                }
                if rng.chance(1, 2) {
                    fields.push(format!("\"top_p\":{}", rng.pick(&["0.9", "9e-1", "1"])));
                }
            }
            if rng.chance(1, 3) {
                fields.push(format!("\"stop\":[{}]", string(rng, "\n\n")));
            }
            if rng.chance(1, 3) {
                fields.push(format!("\"n\":{}", rng.pick(&["1", "1.0"])));
            }
            match rng.below(4) {
                0 => {}
                1 => fields.push(format!("\"stream\":{}", rng.pick(&["false", "null"]))),
                2 => fields.push("\"stream\":true".into()),
                _ => {
                    fields.push("\"stream\":true".into());
                    let usage = *rng.pick(&["true", "false", "null"]);
                    fields.push(format!("\"stream_options\":{{\"include_usage\":{usage}}}"));
                }
            }
            if rng.chance(1, 4) {
                // Given twice: the last one stands.
                fields.push(format!("\"model\":{}", string(rng, "m")));
            }
            // In a drawn order.
            for at in (1..fields.len()).rev() {
                fields.swap(at, rng.below(at + 1));
            }
            let (a, b) = (space(rng), space(rng));
            let between = format!("{a},{b}");
            format!("{b}{{{a}{}{b}}}{a}", fields.join(&between))
        }

        /// The TD gets of a chat body the bytes the relay made of it when
        /// it held it decoded: the body decoded, `stream` and
        /// `stream_options` taken out, or for a stream to a TD that streams
        /// set to `true` and to the usage asked, and serialised. Over bodies
        /// written by hand, whose spelling the serialisation changes
        /// (spaces, the order of the fields, escapes, numbers, a field given
        /// twice), and 300 drawn ones: the bytes for the TD, written from
        /// the one decoded form as it is checked, are those, whole and
        /// streamed; a second send gives the same; the length the pace of a
        /// busy TD goes by is theirs. A failure is a request that reaches
        /// the TD changed by the way the relay holds it.
        #[tokio::test]
        async fn the_td_gets_of_a_chat_body_the_bytes_a_decoded_body_made() {
            let gate = Decoding::new();
            let mut rng = crate::prop_kit_tests::Rng::new(0xB6_1605_B0D1);
            let mut bodies: Vec<String> = [
                r#"{"messages":[{"role":"user","content":"hi"}]}"#,
                r#"  { "model" : "m" , "messages" : [ { "content" : "hi" , "role" : "user" } ] }  "#,
                r#"{"stream":true,"messages":[{"role":"user","content":"é😀\/\n"}]}"#,
                r#"{"stream":false,"messages":[{"role":"user","content":"a"}],"max_tokens":100}"#,
                r#"{"stream":null,"stream_options":null,"messages":[{"role":"user","content":""}]}"#,
                r#"{"stream":true,"stream_options":{"include_usage":false},"messages":[{"role":"user","content":"a"}],"temperature":5E-1,"seed":-1,"top_p":1.0}"#,
                r#"{"messages":[{"role":"user","content":"first"}],"messages":[{"role":"user","content":"second"}]}"#,
                r#"{"n":1.0,"stop":"\t","messages":[{"role":"system","content":"s"},{"role":"user","content":"u"}],"temperature":0.30000000000000004}"#,
            ]
            .into_iter()
            .map(str::to_string)
            .collect();
            bodies.push(format!(
                r#"{{"x0ne":{{"reference":"{}"}},"messages":[{{"role":"user","content":"a"}}]}}"#,
                "ab".repeat(32)
            ));
            for _ in 0..300 * crate::prop_kit_tests::deep() {
                bodies.push(drawn_chat_body(&mut rng));
            }
            let mut streams = 0;
            for raw in &bodies {
                // What the relay sent until 2026-12-12.
                let before = |streamed: bool| {
                    let mut decoded: Value = serde_json::from_str(raw).expect("JSON");
                    let fields = decoded.as_object_mut().expect("an object");
                    fields.remove("stream");
                    fields.remove("stream_options");
                    if streamed {
                        decoded["stream"] = json!(true);
                        decoded["stream_options"] = json!({ "include_usage": true });
                    }
                    serde_json::to_vec(&decoded).unwrap()
                };
                for streaming in [false, true] {
                    let came = Bytes::copy_from_slice(raw.as_bytes());
                    let turn = gate.turn().await;
                    let (body, asks) = ChatBody::read(&turn, came, streaming, "").expect("JSON");
                    drop(turn);
                    let asks = match asks {
                        Ok(asks) => asks,
                        Err(refused) => panic!("{raw}: refused, {refused:?}"),
                    };
                    let streamed = asks.stream && streaming;
                    assert_eq!(body.streamed(), streamed, "{raw}");
                    streams += usize::from(streamed);
                    let sent = body.bytes();
                    assert_eq!(
                        String::from_utf8_lossy(&sent),
                        String::from_utf8_lossy(&before(streamed)),
                        "streamed {streamed}: {raw}"
                    );
                    assert_eq!(body.len(), sent.len(), "{raw}");
                    let again = body.bytes();
                    assert_eq!(sent, again, "sent again: {raw}");
                }
            }
            assert!(streams > 50, "{streams} drawn bodies ask a stream");
        }

        // ── the fifth audit (2026-12-12), its findings 2, 3, 4 and 9 ─────

        /// `chat`'s answer to `body` on `st` for `caller`, asked in a task
        /// of its own: its status and its text.
        fn asks_chat_as(
            st: &Arc<LocalState>,
            body: &str,
            caller: crate::server::Caller,
        ) -> tokio::task::JoinHandle<(StatusCode, String)> {
            let st = st.clone();
            let body = JsonBytes(Bytes::copy_from_slice(body.as_bytes()));
            tokio::spawn(async move {
                let resp = chat(
                    State(st),
                    None,
                    Some(axum::Extension(caller)),
                    None,
                    Ok(body),
                )
                .await;
                let status = resp.status();
                let said = axum::body::to_bytes(resp.into_body(), 1 << 20)
                    .await
                    .unwrap();
                (status, String::from_utf8_lossy(&said).into_owned())
            })
        }

        /// Every task run until none can go on: on the paused clock a
        /// sleep ends only once the runtime has nothing else to do.
        async fn idle() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }

        /// SECURITY (the session's stop, fifth audit, finding 2): a request
        /// that waits is not sent once a receipt failed. A scripted TD of two
        /// lanes: B is at the TD; A waits for the connection it opens, whose
        /// session quote the TD holds. B's answer carries no receipt that
        /// verifies: the relay answers it 502 and stops the session. A's
        /// connection is then attested. Nothing of A reaches the TD, and A
        /// is answered 503. Until 2026-12-13 a local stop (a receipt, a
        /// protocol, the operator) was not looked at where a request is
        /// handed to its connection, only an attestation refusal was: A went
        /// out on its new connection after the stop.
        #[tokio::test(start_paused = true)]
        async fn a_request_that_waits_is_not_sent_once_a_receipt_failed() {
            use crate::remote_verify::tests::{Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let far = Far::new();
            let client = far.client(&relay);
            let b_line = far.dial(&client, Quote::Honest).await;
            let a_line = far.dial(&client, Quote::Honest).await;
            far.quote(b_line);
            LANES.with(|l| l.set(Some(2)));
            let (st, _fatal) = build_on(
                &identity(),
                None,
                client,
                u64::MAX / 2,
                false,
                Arc::new(|| 1_000u64),
            );
            LANES.with(|l| l.set(None));
            let body = |what: &str| {
                json!({ "model": "m", "messages": [{ "role": "user", "content": what }] })
                    .to_string()
            };
            let b = asks_chat(&st, &body("b"));
            idle().await;
            assert_eq!(far.asked(), ["b"], "B is at the TD");
            let a = asks_chat(&st, &body("a"));
            idle().await;
            assert!(
                far.seen().contains(&(a_line, "quote".to_string())),
                "A's connection is being attested: {:?}",
                far.seen()
            );
            far.answer(b_line);
            let (status, said) = answered(b, "B, its answer unverified").await;
            assert_eq!(status, StatusCode::BAD_GATEWAY, "{said}");
            assert!(said.contains("receipt_verification_failed"), "{said}");
            assert!(st.is_stopping(), "a receipt that failed stops the session");
            far.quote(a_line);
            idle().await;
            assert_eq!(
                far.asked(),
                ["b"],
                "A's request went out after the session stopped"
            );
            let (status, said) = answered(a, "A, after the stop").await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{said}");
        }

        /// The TD's own 503 of a model out of service, as its server
        /// writes it (`server::busy_refusal`).
        fn td_out_of_service() -> String {
            crate::server::busy_refusal(crate::server::OUT_OF_SERVICE_MESSAGE, 5)
                .body()
                .to_string()
        }

        /// The relay's own answer on a session whose TD left service, read
        /// off `resp`: the 503 a caller may send to another node, with its
        /// code, its sentence and `Retry-After`, and no word against a new
        /// send. `who` names the request in a failure.
        async fn retryable_out_of_service(resp: Response, who: &str) {
            let status = resp.status();
            let headers = resp.headers().clone();
            let text = said(resp).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{who}: {text}");
            assert!(
                headers.contains_key(axum::http::header::RETRY_AFTER),
                "{who}: no Retry-After: {text}"
            );
            assert!(
                !headers.contains_key("x-should-retry"),
                "{who}: told not to send again: {text}"
            );
            let body: Value =
                serde_json::from_str(&text).unwrap_or_else(|e| panic!("{who}: {e}: {text}"));
            assert_eq!(
                body["error"]["code"],
                crate::server::OUT_OF_SERVICE_CODE,
                "{who}: {text}"
            );
            assert_eq!(
                body["error"]["message"],
                crate::server::OUT_OF_SERVICE_MESSAGE,
                "{who}: {text}"
            );
        }

        /// SECURITY (invariant 9 at the relay; audit of stage
        /// 4a, pass 1): a TD whose batch stopped costs every request the
        /// relay has not handed to it a refusal its caller may send to
        /// another node, and only the request a launch held an error. A
        /// scripted TD of two lanes, on the chat route then on the sealed
        /// one: A is at the TD, in the step that fails; X is at the TD, in
        /// its model's line; B waits at the relay for one of the TD's two
        /// turns. The TD answers X its 503 `out_of_service`: the relay holds
        /// its TD lost, and B, of which nothing was sent, is answered the
        /// same 503 by the relay, with `Retry-After` and no
        /// `x-should-retry: false`. A, which a launch held, then gets the
        /// TD's error, and is told not to send it again. A request that
        /// comes after is answered as B was; the status says `lost`; the TD
        /// was sent A and X and nothing else. Until this fix the relay held
        /// such a TD lost as one it could not reach: B and every later
        /// request were told the session was over, never to come back, for
        /// a fault none of their work was in. A failure is a caller told
        /// not to retry a request nothing computed.
        #[tokio::test(start_paused = true)]
        async fn a_td_out_of_service_costs_the_requests_its_relay_holds_a_retryable_503() {
            use crate::remote_verify::tests::{Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let chat = |what: &str| {
                json!({ "model": "m", "messages": [{ "role": "user", "content": what }] })
                    .to_string()
            };
            let sealed = |what: &str| what.to_string();
            let routes: [(&str, &str, &dyn Fn(&str) -> String); 2] = [
                ("/v1/chat/completions", "application/json", &chat),
                ("/v2/e2e/chat", x0ne_sdk::ohttp::MEDIA_TYPE_REQUEST, &sealed),
            ];
            for (path, media, body) in routes {
                let far = Far::new();
                let client = far.client(&relay);
                for _ in 0..2 {
                    let dialed = far.dial(&client, Quote::Honest).await;
                    far.quote(dialed);
                }
                LANES.with(|l| l.set(Some(2)));
                let (st, _fatal) = build_on(
                    &identity(),
                    Some(no_collateral()),
                    client,
                    u64::MAX / 2,
                    false,
                    Arc::new(|| 1_000u64),
                );
                LANES.with(|l| l.set(None));
                let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
                let ask = |what: &str| posts(&svc, path, media, Body::from(body(what)));
                // The connection the TD read `what` on.
                let line_of = |what: &str| {
                    let seen = far.seen();
                    seen.iter()
                        .find(|(_, asked)| asked == what)
                        .map(|(line, _)| *line)
                        .unwrap_or_else(|| panic!("{path}: {what} is not at the TD: {seen:?}"))
                };
                let a = ask("a-in-the-step");
                idle().await;
                let x = ask("x-in-the-tds-line");
                idle().await;
                assert_eq!(
                    far.asked(),
                    ["a-in-the-step", "x-in-the-tds-line"],
                    "{path}: A and X are at the TD, a lane each"
                );
                let b = ask("b-at-the-relay");
                idle().await;
                assert_eq!(st.in_line(), 3, "{path}: B has its place at the relay");
                assert_eq!(far.asked().len(), 2, "{path}: B was sent past the lanes");
                assert!(!b.is_finished(), "{path}: B does not wait for a turn");
                // The step fails: the TD tells X, in its line, first.
                far.says(503, &td_out_of_service());
                far.answer(line_of("x-in-the-tds-line"));
                let resp = tokio::time::timeout(Duration::from_secs(1), x)
                    .await
                    .unwrap_or_else(|_| panic!("{path}: X not answered"))
                    .unwrap();
                let status = resp.status();
                let text = said(resp).await;
                assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{path}: X: {text}");
                assert!(
                    text.contains(crate::server::OUT_OF_SERVICE_CODE),
                    "{path}: X: {text}"
                );
                assert!(
                    st.lost(),
                    "{path}: the relay still hands requests to that TD"
                );
                // B, at the relay: nothing of it was sent, and it may be.
                let resp = tokio::time::timeout(Duration::from_secs(1), b)
                    .await
                    .unwrap_or_else(|_| panic!("{path}: B still waits for a TD out of service"))
                    .unwrap();
                retryable_out_of_service(resp, &format!("{path}: B, waiting at the relay")).await;
                // A, in the failed step: the TD's error, not to be sent again.
                assert!(!a.is_finished(), "{path}: A was cut, under way");
                far.says(
                    500,
                    &ApiError::new(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "generate: the batch engine stopped",
                    )
                    .body()
                    .to_string(),
                );
                far.answer(line_of("a-in-the-step"));
                let resp = tokio::time::timeout(Duration::from_secs(1), a)
                    .await
                    .unwrap_or_else(|_| panic!("{path}: A not answered"))
                    .unwrap();
                let status = resp.status();
                let headers = resp.headers().clone();
                let text = said(resp).await;
                assert_eq!(
                    status,
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "{path}: A: {text}"
                );
                assert_eq!(headers["x-should-retry"], "false", "{path}: A: {text}");
                assert!(
                    !headers.contains_key(axum::http::header::RETRY_AFTER)
                        && !text.contains(crate::server::OUT_OF_SERVICE_CODE),
                    "{path}: A, which a launch held, is told to send again: {text}"
                );
                // A request that comes after.
                let c = ask("c-after");
                let resp = tokio::time::timeout(Duration::from_secs(1), c)
                    .await
                    .unwrap_or_else(|_| panic!("{path}: C not answered"))
                    .unwrap();
                retryable_out_of_service(resp, &format!("{path}: C, sent after")).await;
                assert_eq!(
                    far.asked(),
                    ["a-in-the-step", "x-in-the-tds-line"],
                    "{path}: the relay sent on to a TD out of service"
                );
                let resp = gets(&svc, "/x0ne/v1/status").await.unwrap();
                let status: Value = serde_json::from_str(&said(resp).await).unwrap();
                assert_eq!(status["state"], "lost", "{path}");
                idle().await;
                assert_eq!(st.in_line(), 0, "{path}: a place kept");
            }
        }

        /// SECURITY (invariant 9 at the relay): the same for
        /// the requests that have their turn and wait for a connection. A
        /// scripted TD of three lanes: A is at the TD; B opens a connection,
        /// whose session quote the TD holds; C waits in the line for a
        /// connection, behind B's opening. The TD answers A its 503
        /// `out_of_service`: C, of which nothing was sent, is answered the
        /// retryable 503 by the relay at once; B is once its connection is
        /// attested, and nothing of B or C goes out. Before this fix C was
        /// told the TD was unreachable (502) and B that the session was
        /// over, each never to come back. A failure is a request that
        /// waited for a connection told not to send again, or sent to a TD
        /// out of service.
        #[tokio::test(start_paused = true)]
        async fn requests_that_wait_for_a_connection_when_the_td_leaves_service_may_be_sent_elsewhere(
        ) {
            use crate::remote_verify::tests::{Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let far = Far::new();
            let client = far.client(&relay);
            let a_line = far.dial(&client, Quote::Honest).await;
            let b_line = far.dial(&client, Quote::Honest).await;
            far.quote(a_line);
            LANES.with(|l| l.set(Some(3)));
            let (st, _fatal) = build_on(
                &identity(),
                None,
                client,
                u64::MAX / 2,
                false,
                Arc::new(|| 1_000u64),
            );
            LANES.with(|l| l.set(None));
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let ask = |what: &str| {
                let body =
                    json!({ "model": "m", "messages": [{ "role": "user", "content": what }] });
                posts(
                    &svc,
                    "/v1/chat/completions",
                    "application/json",
                    Body::from(body.to_string()),
                )
            };
            let a = ask("a");
            idle().await;
            assert_eq!(far.asked(), ["a"], "A is at the TD");
            let b = ask("b");
            idle().await;
            assert!(
                far.seen().contains(&(b_line, "quote".to_string())),
                "B's connection is being attested: {:?}",
                far.seen()
            );
            let c = ask("c");
            idle().await;
            assert_eq!(st.in_line(), 3, "C has its place");
            assert_eq!(far.seen().len(), 3, "C waits behind B's opening");
            far.says(503, &td_out_of_service());
            far.answer(a_line);
            let resp = tokio::time::timeout(Duration::from_secs(1), a)
                .await
                .expect("A answered")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert!(st.lost(), "the relay still hands requests to that TD");
            let resp = tokio::time::timeout(Duration::from_secs(1), c)
                .await
                .expect("C still waits for a connection to a TD out of service")
                .unwrap();
            retryable_out_of_service(resp, "C, in the line for a connection").await;
            far.quote(b_line);
            let resp = tokio::time::timeout(Duration::from_secs(1), b)
                .await
                .expect("B not answered once its connection is attested")
                .unwrap();
            retryable_out_of_service(resp, "B, opening its connection").await;
            idle().await;
            assert_eq!(far.asked(), ["a"], "B or C went out to a TD out of service");
        }

        /// SECURITY (invariant 9 at the relay; audit of stage
        /// 4a, pass 2): the retryable 503 of a request the relay has not
        /// handed over does not depend on the order of two threads. The
        /// relay reads a 503 `out_of_service` on one thread while the
        /// connection of another request breaks on another: the TD is said
        /// out of service, and lost, each in two steps (the halt written,
        /// the pool closed), in any of their six orders
        /// (`remote_verify::tests::loss_orders`). In each: A is at the TD;
        /// B opens a connection, whose session quote the TD holds; C waits
        /// in the line for a connection; the four steps run. C is answered
        /// the 503 a caller may send to another node, and so is B once its
        /// connection is attested; nothing of them goes out. Until this was
        /// fixed C was answered 502, "attested VM unreachable", with
        /// `x-should-retry: false`, in the three orders where the pool is
        /// closed for the loss before it is for the TD's word. A failure is
        /// a caller told not to retry a request nothing computed, by a race.
        #[tokio::test(start_paused = true)]
        async fn a_td_out_of_service_and_lost_at_once_still_costs_the_line_a_retryable_503() {
            use crate::remote_verify::tests::{loss_half, loss_orders, Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let orders = loss_orders();
            assert_eq!(orders.len(), 6, "{orders:?}");
            for order in orders {
                let far = Far::new();
                let client = far.client(&relay);
                let a_line = far.dial(&client, Quote::Honest).await;
                let b_line = far.dial(&client, Quote::Honest).await;
                far.quote(a_line);
                LANES.with(|l| l.set(Some(3)));
                let (st, _fatal) = build_on(
                    &identity(),
                    None,
                    client,
                    u64::MAX / 2,
                    false,
                    Arc::new(|| 1_000u64),
                );
                LANES.with(|l| l.set(None));
                let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
                let ask = |what: &str| {
                    let body = json!({
                        "model": "m",
                        "messages": [{ "role": "user", "content": what }],
                    });
                    posts(
                        &svc,
                        "/v1/chat/completions",
                        "application/json",
                        Body::from(body.to_string()),
                    )
                };
                let a = ask("a");
                idle().await;
                assert_eq!(far.asked(), ["a"], "{order:?}: A is at the TD");
                let b = ask("b");
                idle().await;
                assert!(
                    far.seen().contains(&(b_line, "quote".to_string())),
                    "{order:?}: B's connection is being attested: {:?}",
                    far.seen()
                );
                let c = ask("c");
                idle().await;
                assert_eq!(st.in_line(), 3, "{order:?}: C has its place");
                assert_eq!(far.seen().len(), 3, "{order:?}: C waits behind B's opening");
                for half in order {
                    loss_half(&st.session.client, half);
                }
                assert!(st.lost(), "{order:?}");
                let resp = tokio::time::timeout(Duration::from_secs(1), c)
                    .await
                    .unwrap_or_else(|_| panic!("{order:?}: C still waits for a connection"))
                    .unwrap();
                retryable_out_of_service(resp, &format!("{order:?}: C, in the line")).await;
                far.quote(b_line);
                let resp = tokio::time::timeout(Duration::from_secs(1), b)
                    .await
                    .unwrap_or_else(|_| panic!("{order:?}: B not answered"))
                    .unwrap();
                retryable_out_of_service(resp, &format!("{order:?}: B, opening")).await;
                idle().await;
                assert_eq!(far.asked(), ["a"], "{order:?}: B or C went out");
                assert!(!a.is_finished(), "{order:?}: A, under way, was cut");
                a.abort();
            }
        }

        /// SECURITY (availability, fifth audit, finding 3): a request past
        /// the line is told busy at once, its body unchecked, whatever body
        /// is being decoded. One lane, taken; the line full of requests that
        /// wait for it; the relay's turn to decode taken. A valid body, a
        /// malformed one and an empty one are each answered the busy 503
        /// with no time passed, and the line is as it was. Until 2026-12-13
        /// a request took its place in the line once its body was checked,
        /// and waited for its turn to decode before, outside the line and
        /// with no time limit: one more request per caller waited.
        #[tokio::test(start_paused = true)]
        async fn a_request_past_the_line_is_busy_at_once_while_a_body_is_decoded() {
            let whole = chat_body().to_string();
            let (st, _fatal) = state(&identity());
            let lane = st.td_turn.clone().acquire_owned().await.unwrap();
            let mut line = Vec::new();
            for _ in 0..line_places(1) {
                line.push(asks_chat(&st, &whole));
                settle().await;
            }
            assert_eq!(st.in_line(), line_places(1), "the line is full");
            let decoding = st.decoding.turn().await;
            for body in [whole.as_str(), "{\"messages\": [", ""] {
                let began = Instant::now();
                let refused = asks_chat(&st, body);
                settle().await;
                assert!(
                    refused.is_finished(),
                    "a request past the full line waits to be decoded: {body:?}"
                );
                let (status, said) = refused.await.unwrap();
                assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body:?}: {said}");
                assert!(said.contains(crate::server::BUSY_CODE), "{body:?}: {said}");
                assert_eq!(began.elapsed(), Duration::ZERO, "{body:?}");
            }
            assert_eq!(st.in_line(), line_places(1), "the line as it was");
            drop(decoding);
            drop(lane);
            for asked in line {
                answered(asked, "a request of the line").await;
            }
            assert_eq!(st.in_line(), 0);
        }

        /// SECURITY (availability, fifth audit, finding 3): a request that
        /// waits for the relay's turn to decode is answered the busy 503 at
        /// the end of its own wait, with its place back, whatever holds that
        /// turn. Until 2026-12-13 that wait had no time limit.
        #[tokio::test(start_paused = true)]
        async fn a_request_waiting_to_be_decoded_is_busy_at_the_end_of_its_wait() {
            let (st, _fatal) = state(&identity());
            let decoding = st.decoding.turn().await;
            let waits = asks_chat(&st, &chat_body().to_string());
            tokio::time::sleep(TD_BUSY_WAIT_AT_MOST + Duration::from_millis(1)).await;
            settle().await;
            assert!(
                waits.is_finished(),
                "a request still waits to be decoded past its own wait"
            );
            let (status, said) = waits.await.unwrap();
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{said}");
            assert!(said.contains(crate::server::BUSY_CODE), "{said}");
            assert_eq!(st.in_line(), 0, "its place in the line");
            drop(decoding);
        }

        /// A caller who leaves while its request waits gives the lane and
        /// the place back at once (fifth audit, finding 4). In its turn,
        /// with its body still to be made ready for the TD while another
        /// body was being decoded (the relay until 2026-12-13): its lane is
        /// free the instant its caller leaves. Waiting for its turn to
        /// decode: it is answered, and its place back, at that instant.
        /// Until 2026-12-13 neither wait looked at the caller: the first
        /// held its lane until that other decoding ended or its own wait
        /// ran out.
        #[tokio::test(start_paused = true)]
        async fn a_caller_who_leaves_gives_its_lane_and_place_back_at_once() {
            let whole = chat_body().to_string();
            // In its turn.
            let (st, _fatal) = state(&identity());
            let lane = st.td_turn.clone().acquire_owned().await.unwrap();
            let caller = crate::server::Caller::default();
            let waits = asks_chat_as(&st, &whole, caller.clone());
            settle().await;
            let decoding = st.decoding.turn().await;
            drop(lane);
            settle().await;
            caller.leaves();
            settle().await;
            assert_eq!(
                st.td_turn.available_permits(),
                1,
                "a caller who left holds the lane"
            );
            drop(decoding);
            answered(waits, "in its turn, its caller gone").await;
            // Waiting to be decoded.
            let (st, _fatal) = state(&identity());
            let decoding = st.decoding.turn().await;
            let caller = crate::server::Caller::default();
            let waits = asks_chat_as(&st, &whole, caller.clone());
            settle().await;
            caller.leaves();
            settle().await;
            assert!(
                waits.is_finished(),
                "a request whose caller left still waits to be decoded"
            );
            assert_eq!(st.in_line(), 0, "its place in the line");
            drop(decoding);
        }

        /// A sealed request goes to the TD client as the bytes that came,
        /// with no copy made before its wait for a connection (fifth audit,
        /// finding 9): the sealed path calls no `to_vec`. Until 2026-12-13
        /// each send copied the body first, so a request that waited for a
        /// connection held it twice.
        #[test]
        fn a_sealed_body_goes_to_the_td_without_a_copy() {
            let source = include_str!("local_api.rs");
            let product = &source[..source.find("#[cfg(test)]\nmod tests").unwrap()];
            for f in ["async fn e2e_whole(", "async fn e2e_chat_streamed"] {
                let at = product.find(f).unwrap_or_else(|| panic!("{f}"));
                let end = at + product[at..].find("\n}\n").unwrap();
                assert!(
                    !product[at..end].contains(".to_vec()"),
                    "{f} copies the sealed body before its wait for a connection"
                );
            }
        }

        /// A key equal to serde_json's raw-value marker is refused, 400, the
        /// body not decoded: the decoder of this build takes such a key,
        /// first in its object, for a value of its own, and the string
        /// beside it for JSON to decode, so that the body would decode to
        /// something else than its text. A failure is that body taken.
        #[tokio::test]
        async fn a_key_the_decoder_reserves_is_refused() {
            let reserved = r#"{"$serde_json::private::RawValue":"[1]"}"#;
            let decoded: Value = serde_json::from_str(reserved).unwrap();
            assert_eq!(decoded, json!([1]), "the decoder reads the key as its text");
            for body in [
                format!(r#"{{"messages":{reserved}}}"#),
                format!(r#"{{"model":"m","stop":{reserved},"messages":[]}}"#),
                r#"{"messages":[{"role":"user","content":"hi"}],"$serde_json::private::RawValue":1}"#
                    .to_string(),
            ] {
                let (st, _fatal) = state(&identity());
                let (status, said) = answered(asks_chat(&st, &body), "a reserved key").await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {said}");
                assert!(said.contains("reserves"), "{body}: {said}");
                assert!(!st.lost(), "{body}: sent");
                assert_eq!(st.in_line(), 0);
            }
        }

        /// A body whose decoded form would take more than
        /// [`DECODED_AT_MOST`] is refused, 413, before it is built, and its
        /// place is back: a first `messages` of objects of one empty key, as
        /// many as fit in the route's largest body, then a valid one. Until
        /// 2026-12-13 it was decoded whole, 194.6 MiB, and taken.
        #[tokio::test]
        async fn a_body_past_the_decoding_bound_is_refused_before_it_is_built() {
            let item = r#"{"":0}"#;
            let tail = r#"],"messages":[{"role":"user","content":"hi"}]}"#;
            let head = r#"{"messages":["#;
            let n = (MAX_CHAT_REQUEST - head.len() - tail.len() + 1) / (item.len() + 1);
            let body = format!("{head}{}{tail}", vec![item; n].join(","));
            assert!(matches!(charge(body.as_bytes()), Err(NotRead::Dense)));
            let (st, _fatal) = state(&identity());
            let (status, said) = answered(asks_chat(&st, &body), "a body past the bound").await;
            assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{said}");
            assert!(said.contains("64 MiB"), "{said}");
            assert!(!st.lost(), "sent");
            assert_eq!(st.in_line(), 0, "its place");
        }

        /// The schema a request asks is kept, while it waits, as its
        /// canonical bytes, and compiled again for the receipt's check to
        /// the same schema: the same digest, the same documents taken. Over
        /// schemas written by hand (nested objects, enums, numbers in
        /// several spellings, keys out of order).
        #[tokio::test]
        async fn a_schema_kept_as_its_canonical_bytes_compiles_to_the_same() {
            let gate = Decoding::new();
            for schema in [
                json!({"type": "boolean"}),
                json!({"type": "object", "properties": {"b": {"type": "integer"},
                    "a": {"enum": ["x", 1.5e2, null, true]}}, "required": ["a"]}),
                json!({"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 3}),
                json!({"type": ["string", "null"], "description": "é \u{1F600}"}),
            ] {
                let body = json!({"messages": [{"role": "user", "content": "hi"}],
                    "response_format": {"type": "json_schema",
                        "json_schema": {"name": "a", "schema": schema}}})
                .to_string();
                let turn = gate.turn().await;
                let (_, asks) = ChatBody::read(&turn, Bytes::from(body), false, "").expect("JSON");
                drop(turn);
                let held = asks.expect("a valid request").asked;
                let canonical = held.schema.clone().expect("its schema kept");
                assert!(canonical.len() <= crate::json_schema::MAX_SCHEMA_BYTES);
                let again = held.asked().expect("compiled again");
                let first = crate::json_schema::JsonSchema::compile(&schema).unwrap();
                let again = again.json_schema.expect("a schema");
                assert_eq!(again.sha256_hex(), first.sha256_hex(), "{schema}");
                assert_eq!(again, first, "{schema}");
            }
        }

        /// The names a call may have are those of the tools the request offers, and the TD gets
        /// the tools as they came. A failure: a call that no client gets, or one it did not
        /// offer the tool of.
        #[tokio::test]
        async fn a_request_keeps_the_names_of_the_tools_it_offers() {
            let digest = crate::harmony::scripted::pinned("qwen3:8b");
            let gate = Decoding::new();
            let tool = |name: &str| json!({"type": "function", "function": {"name": name}});
            let tools = json!([tool("weather"), tool("clock")]);
            for (tools, choice, want) in [
                (tools.clone(), json!("auto"), &["weather", "clock"][..]),
                (tools, json!("none"), &[]),
                (json!([]), json!(null), &[]),
            ] {
                let body = json!({"messages": [{"role": "user", "content": "hi"}],
                    "tools": tools, "tool_choice": choice});
                let turn = gate.turn().await;
                let came = Bytes::from(body.to_string());
                let (sent, asks) = ChatBody::read(&turn, came, false, &digest).expect("JSON");
                drop(turn);
                let sent: Value = serde_json::from_slice(&sent.bytes()).unwrap();
                assert_eq!(sent, body);
                assert_eq!(asks.expect("a valid request").asked.tools, want);
            }
        }

        /// SECURITY (I1): requests that wait for a lane, or for their turn
        /// to be decoded, end the instant the session stops, whatever holds
        /// the lane or the turn: answered 503, nothing sent, their places
        /// back. A failure is a request that waits on past a stop until
        /// something else frees it.
        #[tokio::test(start_paused = true)]
        async fn requests_waiting_for_a_lane_or_to_be_decoded_end_at_the_stop() {
            let whole = chat_body().to_string();
            let (st, _fatal) = state(&identity());
            let lane = st.td_turn.clone().acquire_owned().await.unwrap();
            let for_a_lane = asks_chat(&st, &whole);
            settle().await;
            let decoding = st.decoding.turn().await;
            let to_be_decoded = asks_chat(&st, &whole);
            settle().await;
            assert_eq!(st.in_line(), 2, "both wait in their places");
            assert!(!for_a_lane.is_finished() && !to_be_decoded.is_finished());
            st.stop_streams();
            settle().await;
            for (who, asked) in [("for a lane", for_a_lane), ("to be decoded", to_be_decoded)] {
                assert!(
                    asked.is_finished(),
                    "a request waiting {who} outlived the stop"
                );
                let (status, said) = asked.await.unwrap();
                assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{who}: {said}");
                assert!(said.contains("stopping"), "{who}: {said}");
            }
            assert!(!st.lost(), "sent");
            assert_eq!(st.in_line(), 0, "a place kept after the stop");
            drop((lane, decoding));
        }

        // ── the four invariants, over drawn interleavings ────────────────

        /// A request body whose parts come from a channel: ended when the
        /// channel closes.
        struct Parts(tokio::sync::mpsc::Receiver<Bytes>);

        impl hyper::body::Body for Parts {
            type Data = Bytes;
            type Error = std::convert::Infallible;

            fn poll_frame(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
                self.0
                    .poll_recv(cx)
                    .map(|part| part.map(|b| Ok(Frame::data(b))))
            }
        }

        /// The parts of request bodies the relay was given: each is counted
        /// from the instant it is given until the relay lets go of it, its
        /// bytes copied or not.
        #[derive(Default)]
        struct Given {
            /// The parts the relay holds now.
            live: AtomicUsize,
            /// The most it held at once.
            most: AtomicUsize,
            /// The parts it was given in all.
            all: AtomicUsize,
        }

        /// One part given to the relay, counted back when it is dropped.
        struct Part {
            bytes: Bytes,
            given: Arc<Given>,
        }

        impl AsRef<[u8]> for Part {
            fn as_ref(&self) -> &[u8] {
                &self.bytes
            }
        }

        impl Drop for Part {
            fn drop(&mut self) {
                self.given.live.fetch_sub(1, SeqCst);
            }
        }

        impl Given {
            /// `bytes` as a part given now.
            fn part(self: &Arc<Self>, bytes: Bytes) -> Bytes {
                let live = self.live.fetch_add(1, SeqCst) + 1;
                self.most.fetch_max(live, SeqCst);
                self.all.fetch_add(1, SeqCst);
                Bytes::from_owner(Part {
                    bytes,
                    given: self.clone(),
                })
            }
        }

        /// A request body that comes in parts: those that are `ready`, one
        /// at each read, then those of a channel; ended when the channel
        /// closes, broken by an error part, as when its connection closes
        /// before it ends. Each part is counted in `given` while the relay
        /// holds it.
        struct Trickle {
            ready: VecDeque<Bytes>,
            rest: tokio::sync::mpsc::Receiver<Result<Bytes, std::io::Error>>,
            given: Arc<Given>,
        }

        impl hyper::body::Body for Trickle {
            type Data = Bytes;
            type Error = std::io::Error;

            fn poll_frame(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
                let this = &mut *self;
                if let Some(part) = this.ready.pop_front() {
                    return Poll::Ready(Some(Ok(Frame::data(this.given.part(part)))));
                }
                let given = &this.given;
                this.rest
                    .poll_recv(cx)
                    .map(|part| part.map(|b| b.map(|b| Frame::data(given.part(b)))))
            }
        }

        /// The sealed path's carrier, with no collateral source.
        fn no_collateral() -> E2eCarrier {
            E2eCarrier::new(
                reqwest::Client::new(),
                crate::remote_verify::CollateralSources {
                    pcs_base_url: String::new(),
                    root_crl_url: String::new(),
                    gce_bucket_base_url: String::new(),
                },
                E2eStream::DEFAULT,
            )
        }

        /// SECURITY (availability of the relay, its memory; sixth audit,
        /// finding 1): a body that comes in parts of one byte is held as its
        /// bytes, in one buffer, and never as the list of its parts. On
        /// both chat routes, through the relay's router: 65 536 parts of one
        /// byte, all there, and no end yet. The relay has read every part,
        /// holds its place, and holds none of the parts: each was let go as
        /// the next was read, one at most at any instant. The body then
        /// ends and is judged (400: spaces are no chat; a sealed one is sent
        /// on, 502: no TD here). Until 2026-12-13 the route's extractor
        /// kept every part until the body ended: 32 bytes of descriptor
        /// for each, and the read buffer each came in, 38 bytes at least
        /// for each byte of a body in chunks of one byte, outside the
        /// bound the relay states for its places.
        #[tokio::test(start_paused = true)]
        async fn a_body_in_parts_of_one_byte_is_held_as_its_bytes() {
            use hyper::service::Service as _;
            const BODY: usize = 64 * 1024;
            for (path, media, judged) in [
                (
                    "/v1/chat/completions",
                    "application/json",
                    StatusCode::BAD_REQUEST,
                ),
                (
                    "/v2/e2e/chat",
                    x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_REQUEST,
                    StatusCode::BAD_GATEWAY,
                ),
            ] {
                let (st, _fatal) = state_with(&identity(), Some(no_collateral()));
                let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
                let given = Arc::new(Given::default());
                let (tx, rx) = tokio::sync::mpsc::channel(1);
                let body = Trickle {
                    ready: (0..BODY).map(|_| Bytes::from_static(b" ")).collect(),
                    rest: rx,
                    given: given.clone(),
                };
                let bearer = format!("Bearer {}", crate::cloud_config::hex(&[1u8; 32]));
                let req = axum::http::Request::post(path)
                    .header("host", "127.0.0.1:0")
                    .header("authorization", &bearer)
                    .header("content-type", media)
                    .body(Body::new(body))
                    .unwrap();
                let call = svc.clone().call(req);
                let asked = tokio::spawn(async move { call.await.unwrap().status() });
                idle().await;
                assert!(!asked.is_finished(), "{path}: answered, its body not ended");
                assert_eq!(st.in_line(), 1, "{path}: its place");
                assert_eq!(given.all.load(SeqCst), BODY, "{path}: the parts read");
                assert_eq!(
                    given.live.load(SeqCst),
                    0,
                    "{path}: parts of a body of {BODY} bytes, not ended, that the relay holds"
                );
                assert!(
                    given.most.load(SeqCst) <= 1,
                    "{path}: {} parts held at once",
                    given.most.load(SeqCst)
                );
                drop(tx);
                let status = tokio::time::timeout(Duration::from_secs(600), asked)
                    .await
                    .unwrap_or_else(|_| panic!("{path}: not answered once its body ended"))
                    .unwrap();
                assert_eq!(status, judged, "{path}: its body read whole and judged");
                idle().await;
                assert_eq!(st.in_line(), 0, "{path}: its place kept");
            }
        }

        /// The post of the model owner's wrapped key (`/v2/model-key`) is
        /// read as a chat body is, into one buffer, on a session that takes
        /// that key from its client: the route's largest body, 16 384 parts
        /// of one byte, all there and no end yet; the relay has read every
        /// part and holds none of them. The body then ends, and the post is
        /// carried on (502: no TD here). Until 2026-12-13 this route's
        /// extractor too kept every part until the body ended.
        #[tokio::test(start_paused = true)]
        async fn the_owners_key_post_in_parts_of_one_byte_is_held_as_its_bytes() {
            use hyper::service::Service as _;
            const BODY: usize = crate::model_key::MAX_BODY_BYTES;
            let (st, _fatal) = owner_state("127.0.0.1:9", u64::MAX / 2, Arc::new(|| 1_000u64));
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let given = Arc::new(Given::default());
            let (tx, rx) = tokio::sync::mpsc::channel(1);
            let body = Trickle {
                ready: (0..BODY).map(|_| Bytes::from_static(b" ")).collect(),
                rest: rx,
                given: given.clone(),
            };
            let bearer = format!("Bearer {}", crate::cloud_config::hex(&[1u8; 32]));
            let req = axum::http::Request::post("/v2/model-key")
                .header("host", "127.0.0.1:0")
                .header("authorization", &bearer)
                .body(Body::new(body))
                .unwrap();
            let call = svc.call(req);
            let asked = tokio::spawn(async move { call.await.unwrap().status() });
            idle().await;
            assert!(!asked.is_finished(), "answered, its body not ended");
            assert_eq!(given.all.load(SeqCst), BODY, "the parts read");
            assert_eq!(
                given.live.load(SeqCst),
                0,
                "parts of a key post of {BODY} bytes, not ended, that the relay holds"
            );
            assert!(given.most.load(SeqCst) <= 1, "parts held at once");
            drop(tx);
            let status = tokio::time::timeout(Duration::from_secs(600), asked)
                .await
                .expect("answered once its body ended")
                .unwrap();
            assert_eq!(status, StatusCode::BAD_GATEWAY, "its body read whole");
        }

        // ── the seventh audit (2026-12-13), its findings 2, 3, 4, 6 and 8 ──

        /// A request of the model owner's routes with no body, as
        /// [`posts`] sends one with a body.
        fn gets(
            svc: &hyper_util::service::TowerToHyperService<Router>,
            path: &str,
        ) -> tokio::task::JoinHandle<Response> {
            use hyper::service::Service as _;
            let bearer = format!("Bearer {}", crate::cloud_config::hex(&[1u8; 32]));
            let req = axum::http::Request::get(path)
                .header("host", "127.0.0.1:0")
                .header("authorization", &bearer)
                .body(Body::empty())
                .unwrap();
            let call = svc.call(req);
            tokio::spawn(async move { call.await.unwrap() })
        }

        /// The path of the owner's recipient document, for a nonce.
        fn recipient() -> String {
            format!("/v2/model-key/recipient?nonce={}", "ab".repeat(32))
        }

        /// A session that takes its model key from its client, over a
        /// scripted TD's `client`, its limits known.
        fn owner_state_on(client: TdClient) -> (Arc<LocalState>, Fatal) {
            let clock = Arc::new(|| 1_000u64);
            build_on(&identity(), None, client, u64::MAX / 2, true, clock)
        }

        /// The TD's lanes are the relay's from the instant the TD is ready,
        /// for the requests that already wait too. With
        /// `--owner-key-from-client` the endpoint opens before the TD is
        /// ready: two chat requests take their places, their bodies still
        /// coming. The TD says ready and names two lanes; the two bodies
        /// end. Both requests are at the TD at once, each in a lane. Until
        /// 2026-12-13 the lanes widened the relay's turns only when the
        /// next request took a place: with none coming, the second request
        /// waited for the first's one turn and, past its wait, was told
        /// busy by a relay whose TD had a lane free.
        #[tokio::test(start_paused = true)]
        async fn the_tds_lanes_are_the_relays_from_the_instant_it_is_ready() {
            use crate::remote_verify::tests::{Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let far = Far::new();
            let client = far.client(&relay);
            for _ in 0..2 {
                let dialed = far.dial(&client, Quote::Honest).await;
                far.quote(dialed);
            }
            UNREADY.with(|u| u.set(true));
            let (st, _fatal) = owner_state_on(client);
            UNREADY.with(|u| u.set(false));
            assert!(st.session.limits.get().is_none(), "a TD not ready yet");
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let given = Arc::new(Given::default());
            let chat = "/v1/chat/completions";
            let (body, first_end) = unended(
                br#"{"messages":[{"role":"user","content":"first"}]"#,
                &given,
            );
            let first = posts(&svc, chat, "application/json", body);
            let (body, second_end) = unended(
                br#"{"messages":[{"role":"user","content":"second"}]"#,
                &given,
            );
            let second = posts(&svc, chat, "application/json", body);
            idle().await;
            assert_eq!(st.in_line(), 2, "both have their places");
            st.td_ready(Limits {
                context_tokens: None,
                max_completion_tokens: None,
                streaming: true,
                prefill_chunk: None,
                prefill_chunks: None,
                lanes: Some(2),
            });
            for end in [first_end, second_end] {
                end.send(Ok(Bytes::from_static(b"}"))).await.unwrap();
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
            let mut asked = far.asked();
            asked.sort();
            assert_eq!(
                asked,
                ["first", "second"],
                "the second request waits for the first's turn, on a TD that named two lanes"
            );
            first.abort();
            second.abort();
        }

        /// A stream's time counts from the instant its request has its
        /// connection, not from its wait for one, on the chat route and on
        /// the sealed one. The TD's quote limits refuse the request's first
        /// connection, for 60 s (5 s for a sealed request, whose wait is
        /// shorter): it waits them out, within its own wait. The TD answers
        /// 845 s (897 s) after the request reached it: within the 15 minutes
        /// a stream has, and 905 s (902 s) after the request came. The
        /// caller gets the TD's answer, and the session goes on. Until
        /// 2026-12-13 the 15 minutes counted from before the wait for a
        /// connection: the relay gave up 900 s after the request came, and
        /// marked the session lost, on a TD that answered as it should.
        #[tokio::test(start_paused = true)]
        async fn a_streams_time_counts_from_its_connection_not_from_its_wait_for_one() {
            use crate::remote_verify::tests::{Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let chat = r#"{"messages":[{"role":"user","content":"long"}],"stream":true}"#;
            let chunked = x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_REQUEST;
            for (path, media, body, what, refused, answers_after) in [
                (
                    "/v1/chat/completions",
                    "application/json",
                    chat,
                    "long",
                    60,
                    845,
                ),
                ("/v2/e2e/chat", chunked, "sealed", "sealed", 5, 897),
            ] {
                let far = Far::new();
                let client = far.client(&relay);
                let limited = far.dial(&client, Quote::Limited(refused)).await;
                far.quote(limited);
                let opened = far.dial(&client, Quote::Honest).await;
                far.quote(opened);
                let clock = Arc::new(|| 1_000u64);
                let e2e = Some(no_collateral());
                let (st, _fatal) = build_on(&identity(), e2e, client, u64::MAX / 2, false, clock);
                let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
                let asked = posts(&svc, path, media, Body::from(body));
                tokio::time::sleep(Duration::from_secs(u64::from(refused) + 2)).await;
                assert_eq!(
                    far.asked(),
                    [what],
                    "{path}: at the TD once the refusal is waited out"
                );
                far.says(
                    400,
                    r#"{"error":{"message":"not this one","type":"invalid_request_error","param":null,"code":null}}"#,
                );
                tokio::time::sleep(Duration::from_secs(answers_after - 2)).await;
                assert!(
                    !asked.is_finished(),
                    "{path}: the relay gave up {answers_after} s after the request reached the TD"
                );
                far.answer(opened);
                let resp = tokio::time::timeout(Duration::from_secs(5), asked)
                    .await
                    .expect("answered once the TD answers")
                    .unwrap();
                let status = resp.status();
                let text = said(resp).await;
                assert_eq!(
                    status,
                    StatusCode::BAD_REQUEST,
                    "{path}: the TD's own answer: {text}"
                );
                assert!(text.contains("not this one"), "{path}: {text}");
                assert!(
                    !st.lost(),
                    "{path}: the session is lost on a TD that answered in its time"
                );
            }
        }

        /// A session that is over never answers busy for the TD's quote
        /// limits: an exchange that met them, on a session that then lost
        /// its TD or stopped, is told that. Until 2026-12-13 a loss was not
        /// looked at there: 503, `Retry-After: 1`, by a session that had
        /// lost its TD.
        #[tokio::test]
        async fn a_session_that_is_over_never_answers_busy_for_the_quote_limits() {
            for lost in [true, false] {
                let (st, _fatal) = state(&identity());
                if lost {
                    st.mark_lost();
                } else {
                    st.stop_streams();
                }
                let busy = TdError::Busy {
                    why: "/v2/attestation/session answered 429 Too Many Requests".into(),
                    retry_after: Some(1),
                };
                let resp = unreachable_td(&st, busy);
                let retry_after = resp.headers().get(axum::http::header::RETRY_AFTER).cloned();
                let text = said(resp).await;
                assert!(
                    retry_after.is_none() && !text.contains("busy"),
                    "lost {lost}: told to come back by a session that is over: {text}"
                );
            }
        }

        /// A stop ends the wait of a request of the model owner's routes
        /// for its connection, as it ends a chat request's. A key post, its
        /// body whole, opens a connection whose handshake does not end: the
        /// opening itself is held, before any session quote is asked. The
        /// session stops: the post is answered at once, for the session,
        /// and its place is free. Until 2026-12-13 the owner's routes took
        /// their connection outside the request's one wait: the post kept
        /// its place and its opening until the handshake ended or the
        /// network gave up. (Until 2026-12-14 this test held a session
        /// quote on a connection already open, whose driver a stop ends:
        /// it passed on the code of before too.)
        #[tokio::test(start_paused = true)]
        async fn a_stop_ends_the_owners_wait_for_a_connection_at_once() {
            use crate::remote_verify::tests::{holds_openings, Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let far = Far::new();
            let client = far.client(&relay);
            let gate = holds_openings(&client);
            far.dial(&client, Quote::Honest).await;
            let (st, _fatal) = owner_state_on(client);
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let asked = posts(&svc, "/v2/model-key", "application/json", Body::from("{}"));
            idle().await;
            assert!(
                far.seen().is_empty() && gate.available_permits() == 0,
                "its opening is held, before any quote"
            );
            assert_eq!(st.in_line(), 1, "in its place");
            st.stop_streams();
            let resp = tokio::time::timeout(Duration::from_secs(1), asked)
                .await
                .expect("a key post still opens its connection 1 s after the stop")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            let text = said(resp).await;
            assert!(text.contains("the session is stopping"), "{text}");
            idle().await;
            assert_eq!(st.in_line(), 0, "its place kept after the stop");
        }

        /// A session that lost its TD never tells the model owner's SDK to
        /// come back. A request for the recipient document opens a
        /// connection whose session quote the TD holds; the session loses
        /// its TD; the quote then comes back refused by the TD's quote
        /// limits. The request is told of the loss. Until 2026-12-13 it was
        /// answered 503 with `Retry-After: 1`, busy, by a session that was
        /// over.
        #[tokio::test(start_paused = true)]
        async fn a_lost_session_never_tells_the_owner_to_come_back() {
            use crate::remote_verify::tests::{Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let far = Far::new();
            let client = far.client(&relay);
            let limited = far.dial(&client, Quote::Limited(1)).await;
            let (st, _fatal) = owner_state_on(client);
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let asked = gets(&svc, &recipient());
            idle().await;
            assert_eq!(
                far.seen(),
                [(limited, "quote".to_string())],
                "it opens a connection"
            );
            st.mark_lost();
            idle().await;
            far.quote(limited);
            let resp = tokio::time::timeout(TD_BUSY_WAIT_AT_MOST, asked)
                .await
                .expect("answered once its quote is refused")
                .unwrap();
            let retry_after = resp.headers().get(axum::http::header::RETRY_AFTER).cloned();
            let text = said(resp).await;
            assert!(
                retry_after.is_none() && text.contains("lost") && !text.contains("busy"),
                "told to come back by a session that lost its TD: {retry_after:?}, {text}"
            );
        }

        /// A request for the model owner's recipient document takes a place
        /// of the relay and waits for its connection as a chat request
        /// does. The TD's quote limits refuse its connection for 300 s: it
        /// waits in the line, in its place, and at the end of its own wait
        /// ([`TD_BUSY_WAIT_AT_MOST`] from its arrival) it is told busy, and
        /// its place is free. Until 2026-12-13 these requests joined the
        /// line for a connection with no place taken, whatever the places
        /// left, the quote limits' refusal was their answer at once, and
        /// nothing of their own ended their wait there.
        #[tokio::test(start_paused = true)]
        async fn the_owners_document_request_takes_a_place_and_waits_within_its_time() {
            use crate::remote_verify::tests::{Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let far = Far::new();
            let client = far.client(&relay);
            let limited = far.dial(&client, Quote::Limited(300)).await;
            far.quote(limited);
            let (st, _fatal) = owner_state_on(client);
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let asked = gets(&svc, &recipient());
            tokio::time::sleep(Duration::from_secs(100)).await;
            assert_eq!(
                far.seen(),
                [(limited, "quote".to_string())],
                "it opened a connection, which the TD's quote limits refused"
            );
            assert!(
                !asked.is_finished(),
                "the refusal of the quote limits is its answer, at once"
            );
            assert_eq!(
                st.in_line(),
                1,
                "the place of a document request that waits"
            );
            let resp = tokio::time::timeout(Duration::from_secs(21), asked)
                .await
                .expect("a document request waits for its connection past its own time")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            let text = said(resp).await;
            assert!(text.contains(crate::server::BUSY_CODE), "{text}");
            idle().await;
            assert_eq!(st.in_line(), 0, "its place kept");
        }

        /// A chat body at the route's largest that the relay's stream
        /// fields would make longer than the TD takes is refused by the
        /// relay, 413, and is not sent. A compact body of exactly
        /// [`MAX_CHAT_REQUEST`] bytes asks a stream and names no
        /// `stream_options`: written for a TD that streams it is 40 bytes
        /// longer. Until 2026-12-13 the relay sent it, to be refused by the
        /// TD's own limit.
        #[tokio::test(start_paused = true)]
        async fn a_body_that_grows_past_what_the_td_takes_is_refused_by_the_relay() {
            use crate::remote_verify::tests::{Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let far = Far::new();
            let client = far.client(&relay);
            let dialed = far.dial(&client, Quote::Honest).await;
            far.quote(dialed);
            let clock = Arc::new(|| 1_000u64);
            let (st, _fatal) = build_on(&identity(), None, client, u64::MAX / 2, false, clock);
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let frame = r#"{"messages":[{"role":"user","content":""}],"stream":true}"#;
            let content = "a".repeat(MAX_CHAT_REQUEST - frame.len());
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":"{content}"}}],"stream":true}}"#
            );
            assert_eq!(body.len(), MAX_CHAT_REQUEST);
            let asked = posts(
                &svc,
                "/v1/chat/completions",
                "application/json",
                Body::from(body),
            );
            tokio::time::sleep(Duration::from_secs(5)).await;
            assert!(
                far.asked().is_empty(),
                "sent to the TD, longer than the {MAX_CHAT_REQUEST} bytes it takes"
            );
            let resp = tokio::time::timeout(Duration::from_secs(1), asked)
                .await
                .expect("answered by the relay")
                .unwrap();
            let status = resp.status();
            let text = said(resp).await;
            assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{text}");
            assert!(text.contains(&MAX_CHAT_REQUEST.to_string()), "{text}");
        }

        /// A whole sealed request past the largest of its kind is refused
        /// at the part that passes it, not once it ended. One byte more
        /// than [`x0ne_sdk::e2e::MAX_SEALED_REQUEST`], its body not ended:
        /// 413 at once. The same bytes as a chunked request, whose largest
        /// is larger, are waited for. Until 2026-12-13 both kinds were read
        /// up to the larger: the whole request was held to its 30 s and
        /// answered 408.
        #[tokio::test(start_paused = true)]
        async fn a_whole_sealed_request_past_its_largest_is_refused_before_its_end() {
            let (st, _fatal) = state_with(&identity(), Some(no_collateral()));
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let given = Arc::new(Given::default());
            let over: &'static [u8] =
                Box::leak(vec![0u8; x0ne_sdk::e2e::MAX_SEALED_REQUEST + 1].into_boxed_slice());
            let (body, end) = unended(over, &given);
            let whole_kind = x0ne_sdk::ohttp::MEDIA_TYPE_REQUEST;
            let asked = posts(&svc, "/v2/e2e/chat", whole_kind, body);
            let resp = tokio::time::timeout(Duration::from_secs(1), asked)
                .await
                .expect("a whole sealed request past its largest waits for its end")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
            let text = said(resp).await;
            assert!(text.contains(SEALED_REQUEST_TOO_LARGE), "{text}");
            drop(end);
            let (body, end) = unended(over, &given);
            let chunked = x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_REQUEST;
            let asked = posts(&svc, "/v2/e2e/chat", chunked, body);
            tokio::time::sleep(Duration::from_secs(1)).await;
            assert!(
                !asked.is_finished(),
                "a chunked request within its largest is waited for"
            );
            asked.abort();
            drop(end);
        }

        /// A request for the model owner's recipient document holds its
        /// place until its answer is out, as a chat request does: the
        /// route's own layer takes the place at the request's head
        /// ([`receiving`]), and the answer holds it ([`Holding`]). A request
        /// whose nonce is not one is answered 400: the answer in hand and
        /// not read, the place is held; the answer dropped, it is back. A
        /// failure is the route without that layer: the handler then takes
        /// a place for itself, and lets it go as it returns, before its
        /// answer is out.
        #[tokio::test(start_paused = true)]
        async fn the_owners_document_answer_holds_its_place_until_it_is_out() {
            use crate::remote_verify::tests::Far;
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let far = Far::new();
            let (st, _fatal) = owner_state_on(far.client(&relay));
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let asked = gets(&svc, "/v2/model-key/recipient?nonce=short");
            let resp = tokio::time::timeout(Duration::from_secs(1), asked)
                .await
                .expect("answered at once")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            assert_eq!(
                st.in_line(),
                1,
                "the place of a document request whose answer is not out yet"
            );
            drop(resp);
            idle().await;
            assert_eq!(st.in_line(), 0, "its place kept");
        }

        /// The path of the SDK's key document, for a nonce.
        fn key_document() -> String {
            format!("/v2/e2e/key?nonce={}", "ab".repeat(32))
        }

        /// A session of the sealed path over a scripted TD whose openings
        /// do not end until the gate returned lets them, one connection
        /// behind it.
        async fn sealed_state_with_openings_held(
            relay: &crate::tls::TlsIdentity,
        ) -> (
            Arc<LocalState>,
            Fatal,
            crate::remote_verify::tests::Far,
            Arc<tokio::sync::Semaphore>,
        ) {
            use crate::remote_verify::tests::{holds_openings, Far, Quote};
            let far = Far::new();
            let client = far.client(relay);
            let gate = holds_openings(&client);
            far.dial(&client, Quote::Honest).await;
            let clock = Arc::new(|| 1_000u64);
            let e2e = Some(no_collateral());
            let (st, fatal) = build_on(&identity(), e2e, client, u64::MAX / 2, false, clock);
            (st, fatal, far, gate)
        }

        /// SECURITY (the session's stop; pass 1 against the relay's sheet,
        /// finding 1): the SDK's request for the TD's key document
        /// (`/v2/e2e/key`) ends the opening of its connection as a request
        /// ends any wait. Its opening is held, as a handshake that does not
        /// end. The session stops: the request is answered at once, for the
        /// session. Its caller hangs up: the opening is let go, and takes
        /// no connection when one could be had. Neither happens: 120 s
        /// after it came it is told busy. Until 2026-12-14 the opening was
        /// awaited as it was: nothing ended it but its own outcome and the
        /// network's time.
        #[tokio::test(start_paused = true)]
        async fn the_sdks_key_request_ends_its_opening_at_the_stop_its_callers_leaving_and_its_time(
        ) {
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            // The stop.
            let (st, _fatal, far, _gate) = sealed_state_with_openings_held(&relay).await;
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let asked = gets(&svc, &key_document());
            idle().await;
            assert!(
                !asked.is_finished() && far.seen().is_empty(),
                "its opening is held"
            );
            st.stop_streams();
            let resp = tokio::time::timeout(Duration::from_secs(1), asked)
                .await
                .expect("a key request still opens its connection 1 s after the stop")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            let text = said(resp).await;
            assert!(text.contains("the session is stopping"), "{text}");
            // Its caller hangs up.
            let (st, _fatal, far, gate) = sealed_state_with_openings_held(&relay).await;
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let asked = gets(&svc, &key_document());
            idle().await;
            asked.abort();
            idle().await;
            gate.add_permits(1);
            idle().await;
            assert!(
                gate.available_permits() == 1 && far.seen().is_empty(),
                "a key request whose caller left still opens its connection: {:?}",
                far.seen()
            );
            // Its own time.
            let (st, _fatal, far, _gate) = sealed_state_with_openings_held(&relay).await;
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let asked = gets(&svc, &key_document());
            tokio::time::sleep(
                TD_BUSY_WAIT_AT_MOST
                    .checked_sub(Duration::from_secs(1))
                    .expect("the wait is longer than a second"),
            )
            .await;
            assert!(!asked.is_finished(), "ended before its time");
            let resp = tokio::time::timeout(Duration::from_secs(2), asked)
                .await
                .expect("a key request waits for its connection past its own time")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            let text = said(resp).await;
            assert!(text.contains(crate::server::BUSY_CODE), "{text}");
            assert!(far.seen().is_empty(), "{:?}", far.seen());
        }

        /// SECURITY (the session's stop; pass 1, finding 1): the SDK's
        /// request for the session's collateral (`/v2/e2e/collateral`) ends
        /// its wait as a request ends any wait. Another request fetches the
        /// collateral, and this one waits behind it. The session stops: it
        /// is answered at once, for the session. Or nothing happens: 120 s
        /// after it came it is told busy. Until 2026-12-14 it waited for
        /// the fetch before it, then for its own, whatever became of the
        /// session.
        #[tokio::test(start_paused = true)]
        async fn the_sdks_collateral_request_ends_its_wait_at_the_stop_and_at_its_time() {
            // The stop.
            let (st, _fatal) = state_with(&identity(), Some(no_collateral()));
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let carrier = st.session.e2e.as_ref().expect("a sealed path");
            let fetching = fetches(carrier).await;
            let asked = gets(&svc, "/v2/e2e/collateral");
            idle().await;
            assert!(!asked.is_finished(), "it waits behind the fetch");
            st.stop_streams();
            let resp = tokio::time::timeout(Duration::from_secs(1), asked)
                .await
                .expect("a collateral request still waits 1 s after the stop")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            let text = said(resp).await;
            assert!(text.contains("the session is stopping"), "{text}");
            drop(fetching);
            // Its own time.
            let (st, _fatal) = state_with(&identity(), Some(no_collateral()));
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let carrier = st.session.e2e.as_ref().expect("a sealed path");
            let fetching = fetches(carrier).await;
            let asked = gets(&svc, "/v2/e2e/collateral");
            tokio::time::sleep(
                TD_BUSY_WAIT_AT_MOST
                    .checked_sub(Duration::from_secs(1))
                    .expect("the wait is longer than a second"),
            )
            .await;
            assert!(!asked.is_finished(), "ended before its time");
            let resp = tokio::time::timeout(Duration::from_secs(2), asked)
                .await
                .expect("a collateral request waits behind a fetch past its own time")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            let text = said(resp).await;
            assert!(text.contains(crate::server::BUSY_CODE), "{text}");
            drop(fetching);
        }

        /// A session that comes near its expiry ends the wait for one of
        /// the TD's lanes, and says so (pass 1, finding 2). One lane, held
        /// by a request the TD has not answered; a second request waits for
        /// it. The session comes within [`EXPIRY_GUARD_SECS`] of its expiry
        /// 29 s later: the second request is answered then, that the
        /// session expires, and is not told to come back. From 2026-12-13
        /// to 2026-12-14 it waited to its own 120 s and was told busy, by a
        /// session that took no request any more; before, the wait looked
        /// at the session every 100 ms.
        #[tokio::test(start_paused = true)]
        async fn a_session_near_its_expiry_ends_the_wait_for_a_lane_with_its_expiry() {
            use crate::remote_verify::tests::{Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let far = Far::new();
            let client = far.client(&relay);
            let dialed = far.dial(&client, Quote::Honest).await;
            far.quote(dialed);
            // The session's clock follows the test's; its expiry is near
            // 30 s from now.
            let began = Instant::now();
            let clock = Arc::new(move || 1_000 + began.elapsed().as_secs());
            let expires = 1_000 + EXPIRY_GUARD_SECS + 30;
            let (st, _fatal) = build_on(&identity(), None, client, expires, false, clock);
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let chat = "/v1/chat/completions";
            let body = |what: &str| {
                Body::from(format!(
                    r#"{{"messages":[{{"role":"user","content":"{what}"}}]}}"#
                ))
            };
            let first = posts(&svc, chat, "application/json", body("first"));
            tokio::time::sleep(Duration::from_secs(1)).await;
            assert_eq!(
                far.asked(),
                ["first"],
                "the first is at the TD, in its lane"
            );
            let second = posts(&svc, chat, "application/json", body("second"));
            tokio::time::sleep(Duration::from_secs(28)).await;
            assert!(!second.is_finished(), "ended before the expiry was near");
            let resp = tokio::time::timeout(Duration::from_secs(3), second)
                .await
                .expect("a request still waits for a lane on a session whose expiry is near")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            let retry_after = resp.headers().get(axum::http::header::RETRY_AFTER).cloned();
            let text = said(resp).await;
            assert!(
                retry_after.is_none() && text.contains("the session expires at"),
                "not told of the expiry: {retry_after:?}, {text}"
            );
            assert_eq!(far.asked(), ["first"], "the second was sent");
            first.abort();
        }

        /// A session whose expiry is near never answers busy: what the
        /// relay says where a wait ran out, or the line is full, is that
        /// the session expires (pass 1, finding 2). Until 2026-12-14 it
        /// said to come back in five seconds.
        #[tokio::test]
        async fn a_session_whose_expiry_is_near_never_answers_busy() {
            use crate::remote_verify::tests::Far;
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let clock = Arc::new(|| 1_000u64);
            let expires = 1_000 + EXPIRY_GUARD_SECS;
            let client = Far::new().client(&relay);
            let (st, _fatal) = build_on(&identity(), None, client, expires, false, clock);
            let resp = busy_or_not_serving(&st);
            let retry_after = resp.headers().get(axum::http::header::RETRY_AFTER).cloned();
            let text = said(resp).await;
            assert!(
                retry_after.is_none() && text.contains("the session expires at"),
                "told to come back by a session whose expiry is near: {retry_after:?}, {text}"
            );
        }

        /// A session of one lane over a scripted TD, on a clock the test
        /// moves: it reads 1 000 as the session is built and follows the
        /// test's own from there, plus the seconds given to what is
        /// returned last, less when they are negative: a clock set forward,
        /// or back. One connection of the TD's is there to be opened, its
        /// session quote let go. The session expires at `expires_at_unix`.
        async fn state_on_a_clock_the_test_moves(
            expires_at_unix: u64,
        ) -> (
            Arc<LocalState>,
            Fatal,
            crate::remote_verify::tests::Far,
            Arc<std::sync::atomic::AtomicI64>,
        ) {
            use crate::remote_verify::tests::{Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let far = Far::new();
            let client = far.client(&relay);
            let dialed = far.dial(&client, Quote::Honest).await;
            far.quote(dialed);
            let began = Instant::now();
            let moved = Arc::new(std::sync::atomic::AtomicI64::new(0));
            let by = moved.clone();
            let clock = Arc::new(move || {
                let passed = i64::try_from(began.elapsed().as_secs()).unwrap();
                u64::try_from(1_000 + passed + by.load(SeqCst)).unwrap()
            });
            let (st, fatal) = build_on(&identity(), None, client, expires_at_unix, false, clock);
            (st, fatal, far, moved)
        }

        /// A chat request whose text is `what`, as [`posts`] sends one.
        fn posts_chat(
            svc: &hyper_util::service::TowerToHyperService<Router>,
            what: &str,
        ) -> tokio::task::JoinHandle<Response> {
            let body = format!(r#"{{"messages":[{{"role":"user","content":"{what}"}}]}}"#);
            posts(
                svc,
                "/v1/chat/completions",
                "application/json",
                Body::from(body),
            )
        }

        /// The wait for a lane follows the session's clock when it is set
        /// back (pass 2 against the relay's sheet, the finding on I4). A
        /// request comes as the clock reads 1 000, on a session that
        /// expires at 1 100: its guard then begins 40 s later. The one
        /// lane is taken. 10 s later the clock is set back 60 s: the guard
        /// is now 100 s after the request came. The lane is free 50 s
        /// after it came: the request is sent. From 2026-12-14 to
        /// 2026-12-15 the guard's instant was read once, as the wait
        /// began: the wait ended 40 s after the request came, on the busy
        /// 503 of a session that still served.
        #[tokio::test(start_paused = true)]
        async fn a_wait_for_a_lane_follows_the_sessions_clock_set_back() {
            let expires = 1_000 + EXPIRY_GUARD_SECS + 40;
            let (st, _fatal, far, moved) = state_on_a_clock_the_test_moves(expires).await;
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let lane = st.td_turn.clone().acquire_owned().await.unwrap();
            let waits = posts_chat(&svc, "waits");
            tokio::time::sleep(Duration::from_secs(10)).await;
            moved.fetch_sub(60, SeqCst);
            tokio::time::sleep(Duration::from_secs(35)).await;
            if waits.is_finished() {
                let resp = waits.await.unwrap();
                let status = resp.status();
                let text = said(resp).await;
                panic!(
                    "the wait ended at the guard its session's clock no longer reads: {status}, {text}"
                );
            }
            tokio::time::sleep(Duration::from_secs(5)).await;
            drop(lane);
            idle().await;
            assert_eq!(
                far.asked(),
                ["waits"],
                "not sent once the lane was free, 50 s after it came"
            );
            waits.abort();
        }

        /// A request's own time does not follow the session's clock (pass
        /// 2, the finding on I4): 120 s after it came it is told busy, by a
        /// session that still serves, whatever that clock was set to
        /// meanwhile. The same request and session as above, the clock set
        /// back ten minutes and the lane never free: the request waits
        /// 120 s, not less (from 2026-12-14 to 2026-12-15 it was told busy
        /// 40 s after it came, at the guard read once) and not more.
        #[tokio::test(start_paused = true)]
        async fn a_requests_own_time_does_not_follow_the_sessions_clock() {
            let expires = 1_000 + EXPIRY_GUARD_SECS + 40;
            let (st, _fatal, far, moved) = state_on_a_clock_the_test_moves(expires).await;
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let lane = st.td_turn.clone().acquire_owned().await.unwrap();
            let waits = posts_chat(&svc, "waits");
            tokio::time::sleep(Duration::from_secs(10)).await;
            moved.fetch_sub(600, SeqCst);
            tokio::time::sleep(
                TD_BUSY_WAIT_AT_MOST
                    .checked_sub(Duration::from_secs(11))
                    .expect("the wait is longer than eleven seconds"),
            )
            .await;
            if waits.is_finished() {
                let resp = waits.await.unwrap();
                let status = resp.status();
                let text = said(resp).await;
                panic!("the wait ended before the request's own time: {status}, {text}");
            }
            let resp = tokio::time::timeout(Duration::from_secs(2), waits)
                .await
                .expect("a request waits for a lane past its own time on a clock set back")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            let retry_after = resp.headers().get(axum::http::header::RETRY_AFTER).cloned();
            let text = said(resp).await;
            assert!(
                retry_after.is_some() && text.contains(crate::server::BUSY_CODE),
                "not told busy by a session that serves: {retry_after:?}, {text}"
            );
            assert!(far.asked().is_empty(), "{:?}", far.asked());
            drop(lane);
        }

        /// The wait for a lane follows the session's clock when it is set
        /// forward (pass 2, the finding on I4). The same request and
        /// session: the guard begins 40 s after the request came. 10.3 s
        /// after it came the clock is set forward 60 s, past the guard:
        /// the wait ends within the second, with the session's answer,
        /// that it expires, and nothing is sent. From 2026-12-14 to
        /// 2026-12-15 the wait went on to the instant read once, 40 s
        /// after the request came.
        #[tokio::test(start_paused = true)]
        async fn a_wait_for_a_lane_ends_within_a_second_of_a_clock_set_past_the_guard() {
            let expires = 1_000 + EXPIRY_GUARD_SECS + 40;
            let (st, _fatal, far, moved) = state_on_a_clock_the_test_moves(expires).await;
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let lane = st.td_turn.clone().acquire_owned().await.unwrap();
            let waits = posts_chat(&svc, "waits");
            tokio::time::sleep(Duration::from_millis(10_300)).await;
            assert!(!waits.is_finished(), "ended before the guard");
            moved.fetch_add(60, SeqCst);
            let resp = tokio::time::timeout(Duration::from_secs(1), waits)
                .await
                .expect(
                    "a request still waits for a lane 1 s after its session's clock passed the guard",
                )
                .unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            let retry_after = resp.headers().get(axum::http::header::RETRY_AFTER).cloned();
            let text = said(resp).await;
            assert!(
                retry_after.is_none() && text.contains("the session expires at"),
                "not told of the expiry: {retry_after:?}, {text}"
            );
            drop(lane);
            idle().await;
            assert!(far.asked().is_empty(), "{:?}", far.asked());
            assert_eq!(
                (st.td_turn.available_permits(), st.in_line()),
                (1, 0),
                "the lane free and the places taken, once the expiry ended the wait"
            );
        }

        /// A request keeps its rank among those that wait for a lane
        /// through every look at the session's clock (pass 2, the finding
        /// on I4: the turn is asked for once). One lane, taken. A first
        /// request waits for it, and a second from half a look later, so
        /// that their looks alternate. Both look at the clock four times
        /// or more; the lane is then free, a quarter of a look after a
        /// look of the first and before the next look of the second: the
        /// first is sent, and the second once a second lane is there. A
        /// wait that asked for the turn again at each look would be
        /// behind every request that looked before it: the second would
        /// go first here.
        #[tokio::test(start_paused = true)]
        async fn a_request_keeps_its_rank_for_a_lane_through_its_looks_at_the_clock() {
            use crate::remote_verify::tests::Quote;
            let (st, _fatal, far, _moved) = state_on_a_clock_the_test_moves(u64::MAX / 2).await;
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let lane = st.td_turn.clone().acquire_owned().await.unwrap();
            let first = posts_chat(&svc, "first");
            tokio::time::sleep(EXPIRY_LOOK_EVERY / 2).await;
            let second = posts_chat(&svc, "second");
            tokio::time::sleep(EXPIRY_LOOK_EVERY * 4 + EXPIRY_LOOK_EVERY * 3 / 4).await;
            assert!(
                !first.is_finished() && !second.is_finished(),
                "both wait for the lane"
            );
            drop(lane);
            idle().await;
            assert_eq!(
                far.asked(),
                ["first"],
                "the request that waited longest did not go first"
            );
            assert!(!second.is_finished(), "the second ended behind the first");
            // A second lane: the second goes in it, on a connection of its
            // own.
            let dialed = far.dial(&st.session.client, Quote::Honest).await;
            far.quote(dialed);
            st.td_turn.add_permits(1);
            idle().await;
            assert_eq!(far.asked(), ["first", "second"]);
            first.abort();
            second.abort();
        }

        /// Keeps `collateral` in `carrier` as fetched at `at`, as a fetch
        /// does.
        fn keeps(carrier: &E2eCarrier, at: u64, collateral: &Value) {
            carrier.keep(at, collateral.clone());
        }

        /// What a request that fetches the session's collateral holds
        /// while it does: the requests that fetch wait behind it until it
        /// is dropped.
        async fn fetches(carrier: &E2eCarrier) -> tokio::sync::MutexGuard<'_, ()> {
            carrier.fetching.lock().await
        }

        /// How a session ends, for the tests of the collateral it kept.
        #[derive(Clone, Copy, Debug)]
        enum Over {
            /// Its TD is lost.
            Lost,
            /// The operator stopped it.
            Stopped,
            /// A connection's attestation was refused.
            Refused,
        }

        impl Over {
            fn ends(self, st: &LocalState) {
                match self {
                    Self::Lost => st.mark_lost(),
                    Self::Stopped => st.stop_streams(),
                    Self::Refused => {
                        st.session.client.stop_with(Stopped::Refused(
                            crate::remote_verify::Refusal {
                                code: 65,
                                reason: "a measurement the reference does not hold".into(),
                            },
                        ));
                    }
                }
            }
        }

        /// The answer to a request for the session's collateral that
        /// comes while another request holds what a fetch holds, on a
        /// session that kept `kept` (a collateral and when it was
        /// fetched; the session's clock reads 1 000) and ended as `over`
        /// says, when it did: whether it was answered with no time
        /// passed, its status and its text.
        async fn collateral_asked_behind_a_fetch(
            kept: Option<(u64, &Value)>,
            over: Option<Over>,
        ) -> (bool, StatusCode, String) {
            let (st, _fatal) = state_with(&identity(), Some(no_collateral()));
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let carrier = st.session.e2e.as_ref().expect("a sealed path");
            if let Some((at, collateral)) = kept {
                keeps(carrier, at, collateral);
            }
            let fetching = fetches(carrier).await;
            if let Some(over) = over {
                over.ends(&st);
            }
            let began = Instant::now();
            let asked = gets(&svc, "/v2/e2e/collateral");
            idle().await;
            let at_once = asked.is_finished();
            let resp = tokio::time::timeout(Duration::from_secs(600), asked)
                .await
                .expect("a collateral request with no answer 600 s later")
                .unwrap();
            let at_once = at_once && began.elapsed() <= Duration::from_millis(1);
            let status = resp.status();
            let text = said(resp).await;
            drop(fetching);
            (at_once, status, text)
        }

        /// A collateral as the relay keeps one for the SDK.
        fn some_collateral() -> Value {
            json!({ "tcb_info": "as fetched", "pck_crl": [1, 2, 3] })
        }

        /// SECURITY (availability of the sealed path; pass 2, the
        /// regression on `/v2/e2e/collateral`): a session that lost its TD
        /// serves the collateral it kept, while it is still good, to a
        /// request that comes while another holds what a fetch holds: 200,
        /// at once, with that collateral. From 2026-12-14 to 2026-12-15
        /// the kept collateral was read under the lock that also
        /// serialises the fetches, without waiting for it: with that lock
        /// taken the request went to the wait a loss ends, and was refused
        /// (503) a collateral that was there.
        #[tokio::test(start_paused = true)]
        async fn a_lost_session_serves_the_collateral_it_kept_whatever_another_request_does() {
            let kept = some_collateral();
            let (at_once, status, text) =
                collateral_asked_behind_a_fetch(Some((940, &kept)), Some(Over::Lost)).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), kept);
            assert!(at_once, "served, but not at once");
        }

        /// SECURITY (availability of the sealed path; pass 2, the same
        /// regression): so does a session that stopped, for the operator
        /// or for an attestation it refused: its kept collateral, still
        /// good, is served at once to a request that comes while another
        /// holds what a fetch holds. From 2026-12-14 to 2026-12-15 that
        /// request was answered for the session (503, or 502 after a
        /// refusal).
        #[tokio::test(start_paused = true)]
        async fn a_stopped_session_serves_the_collateral_it_kept_whatever_another_request_does() {
            let kept = some_collateral();
            for over in [Over::Stopped, Over::Refused] {
                let (at_once, status, text) =
                    collateral_asked_behind_a_fetch(Some((940, &kept)), Some(over)).await;
                assert_eq!(status, StatusCode::OK, "{over:?}: {text}");
                assert_eq!(
                    serde_json::from_str::<Value>(&text).unwrap(),
                    kept,
                    "{over:?}"
                );
                assert!(at_once, "{over:?}: served, but not at once");
            }
        }

        /// A session that serves does the same (pass 2, the same
        /// regression): collateral kept and still good is served at once
        /// to a request that comes while another holds what a fetch
        /// holds, and does not wait for that fetch. From 2026-12-14 to
        /// 2026-12-15 it waited behind it, to the fetch's end or to its
        /// own 120 s.
        #[tokio::test(start_paused = true)]
        async fn collateral_kept_and_still_good_is_served_at_once_behind_a_fetch() {
            let kept = some_collateral();
            let (at_once, status, text) =
                collateral_asked_behind_a_fetch(Some((940, &kept)), None).await;
            assert!(
                at_once,
                "it waited behind the request that fetches: {status}, {text}"
            );
            assert_eq!(status, StatusCode::OK, "{text}");
            assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), kept);
        }

        /// The other side of the same rule, which the sheet keeps as it
        /// was decided on 2026-12-15: with no collateral still good, a
        /// session that is over answers for itself and fetches nothing.
        /// Nothing kept, or a collateral kept ten minutes before, which is
        /// no longer good: a session that lost its TD says so (503), one
        /// the operator stopped says it is stopping (503), one that
        /// refused an attestation answers with that refusal (502); each at
        /// once, behind a request that fetches.
        #[tokio::test(start_paused = true)]
        async fn a_session_that_is_over_with_no_collateral_still_good_answers_for_itself() {
            let old = some_collateral();
            let no_longer_good = 1_000 - E2E_COLLATERAL_REUSE_SECS;
            for kept in [None, Some((no_longer_good, &old))] {
                for (over, status, says) in [
                    (
                        Over::Lost,
                        StatusCode::SERVICE_UNAVAILABLE,
                        "the attested VM is lost",
                    ),
                    (
                        Over::Stopped,
                        StatusCode::SERVICE_UNAVAILABLE,
                        "the session is stopping",
                    ),
                    (
                        Over::Refused,
                        StatusCode::BAD_GATEWAY,
                        "a measurement the reference does not hold",
                    ),
                ] {
                    let (at_once, got, text) =
                        collateral_asked_behind_a_fetch(kept, Some(over)).await;
                    let case = format!("{over:?}, kept: {}", kept.is_some());
                    assert_eq!(got, status, "{case}: {text}");
                    assert!(text.contains(says), "{case}: {text}");
                    assert!(!text.contains("as fetched"), "{case}: {text}");
                    assert!(at_once, "{case}: answered, but not at once");
                }
            }
        }

        /// SECURITY (availability of the sealed path; pass 2, the same
        /// regression): a request that waits behind a fetch is served the
        /// collateral that fetch kept, also when the session is over before
        /// the request has looked again. Another request fetches, and this
        /// one waits behind it. In one step the fetch keeps its collateral
        /// and ends, and the session loses its TD, or stops: the request is
        /// answered 200 with that collateral, at once. What ends its wait
        /// reads what is kept, outside the wait, before the session
        /// answers for itself. Until 2026-12-15 the second look was inside
        /// the wait alone, which the stop ended first: the request was
        /// answered for the session (503, or 502 after a refusal), with a
        /// collateral kept an instant before.
        #[tokio::test(start_paused = true)]
        async fn a_collateral_kept_while_a_request_waited_is_served_as_the_session_ends() {
            let kept = some_collateral();
            for over in [Over::Lost, Over::Stopped, Over::Refused] {
                let (st, _fatal) = state_with(&identity(), Some(no_collateral()));
                let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
                let carrier = st.session.e2e.as_ref().expect("a sealed path");
                let fetching = fetches(carrier).await;
                let asked = gets(&svc, "/v2/e2e/collateral");
                idle().await;
                assert!(!asked.is_finished(), "{over:?}: it waits behind the fetch");
                keeps(carrier, 1_000, &kept);
                over.ends(&st);
                drop(fetching);
                let resp = tokio::time::timeout(Duration::from_secs(1), asked)
                    .await
                    .unwrap_or_else(|_| panic!("{over:?}: no answer 1 s after the session ended"))
                    .unwrap();
                let status = resp.status();
                let text = said(resp).await;
                assert_eq!(status, StatusCode::OK, "{over:?}: {text}");
                assert_eq!(
                    serde_json::from_str::<Value>(&text).unwrap(),
                    kept,
                    "{over:?}"
                );
            }
        }

        /// A fetch keeps what it got, for the requests behind it and for
        /// those that come after, and one fetch is made at a time (pass 2,
        /// the regression on `/v2/e2e/collateral`: the kept collateral is
        /// apart from the lock that serialises the fetches, and a fetch is
        /// what writes it). Two requests find no collateral still good:
        /// one fetch is made, and the second request is served what the
        /// first fetched. That collateral is kept as fetched when the
        /// first request came: good for ten minutes from then, and not
        /// after. A fetch that fails keeps nothing; neither does one cut
        /// before its end, and the request that comes next fetches.
        #[tokio::test(start_paused = true)]
        async fn a_fetch_keeps_what_it_got_and_one_fetch_is_made_at_a_time() {
            let fetched = some_collateral();
            let made = AtomicUsize::new(0);
            let fetch = || async {
                made.fetch_add(1, SeqCst);
                tokio::time::sleep(Duration::from_secs(1)).await;
                Ok::<Value, &str>(fetched.clone())
            };
            let carrier = no_collateral();
            let (first, second) = tokio::join!(
                carrier.fetched_by(1_000, fetch()),
                carrier.fetched_by(1_000, fetch())
            );
            assert_eq!(made.load(SeqCst), 1, "the fetches made for two requests");
            assert_eq!(first.as_deref(), Ok(&fetched));
            assert_eq!(second.as_deref(), Ok(&fetched));
            let last = 1_000 + E2E_COLLATERAL_REUSE_SECS - 1;
            assert_eq!(carrier.kept(last).as_deref(), Some(&fetched));
            assert_eq!(carrier.kept(last + 1), None, "kept past its ten minutes");
            // A fetch that fails, then one cut before its end.
            let carrier = no_collateral();
            let failed = carrier
                .fetched_by(1_000, async { Err::<Value, &str>("no source") })
                .await;
            assert_eq!(failed, Err("no source"));
            assert_eq!(
                carrier.kept(1_000),
                None,
                "a fetch that failed kept something"
            );
            let cut = tokio::time::timeout(
                Duration::from_millis(500),
                carrier.fetched_by(1_000, fetch()),
            )
            .await;
            assert!(cut.is_err(), "a fetch of 1 s ended in 500 ms");
            assert_eq!(carrier.kept(1_000), None, "a fetch cut kept something");
            let next = carrier.fetched_by(1_000, fetch()).await;
            assert_eq!(next.as_deref(), Ok(&fetched));
            assert_eq!(
                made.load(SeqCst),
                3,
                "the request after a fetch cut fetches"
            );
        }

        /// A request to `path` on `svc`, its body `body`, with the relay's
        /// bearer: answered in a task of its own, its answer whole.
        fn posts(
            svc: &hyper_util::service::TowerToHyperService<Router>,
            path: &str,
            media: &str,
            body: Body,
        ) -> tokio::task::JoinHandle<Response> {
            use hyper::service::Service as _;
            let bearer = format!("Bearer {}", crate::cloud_config::hex(&[1u8; 32]));
            let req = axum::http::Request::post(path)
                .header("host", "127.0.0.1:0")
                .header("authorization", &bearer)
                .header("content-type", media)
                .body(body)
                .unwrap();
            let call = svc.call(req);
            tokio::spawn(async move { call.await.unwrap() })
        }

        /// A body of one part, `first`, and no end until what is returned
        /// with it is dropped: its parts counted in `given`.
        fn unended(
            first: &'static [u8],
            given: &Arc<Given>,
        ) -> (
            Body,
            tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
        ) {
            let (tx, rx) = tokio::sync::mpsc::channel(1);
            let body = Trickle {
                ready: VecDeque::from([Bytes::from_static(first)]),
                rest: rx,
                given: given.clone(),
            };
            (Body::new(body), tx)
        }

        /// The text of an answer.
        async fn said(resp: Response) -> String {
            let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .unwrap();
            String::from_utf8_lossy(&bytes).into_owned()
        }

        /// SECURITY (the session's stop and the loss of its TD; seventh
        /// audit, finding 2): a request whose body is still coming ends at
        /// the stop, and at the loss, as every other wait of a request
        /// does. On both chat routes: a body of one part and no end, in its
        /// place; the session stops, or loses its TD; the request is
        /// answered at once with the session's own answer (503, the
        /// stop's or the loss's sentence), the part it held is let go and
        /// its place is back. Until 2026-12-13 the wait for a body looked
        /// at the body and at its 30 s only: the request kept its buffer
        /// and its place until then, and was answered 408 by a session
        /// that was over.
        #[tokio::test(start_paused = true)]
        async fn a_body_still_coming_ends_at_the_stop_and_at_the_loss() {
            let chunked = x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_REQUEST;
            for (path, media) in [
                ("/v1/chat/completions", "application/json"),
                ("/v2/e2e/chat", chunked),
            ] {
                for lost in [true, false] {
                    let (st, _fatal) = state_with(&identity(), Some(no_collateral()));
                    let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
                    let given = Arc::new(Given::default());
                    let (body, end) = unended(b"{", &given);
                    let asked = posts(&svc, path, media, body);
                    idle().await;
                    assert!(!asked.is_finished(), "{path}: answered, its body not ended");
                    assert_eq!(st.in_line(), 1, "{path}: its place");
                    let (halt, says) = if lost {
                        st.mark_lost();
                        ("the loss", "the attested VM is lost")
                    } else {
                        st.stop_streams();
                        ("the stop", "the session is stopping")
                    };
                    let resp = tokio::time::timeout(Duration::from_secs(1), asked)
                        .await
                        .unwrap_or_else(|_| {
                            panic!("{path}: still waits for its body 1 s after {halt}")
                        })
                        .unwrap();
                    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "{path}");
                    let text = said(resp).await;
                    assert!(text.contains(says), "{path}, {halt}: {text}");
                    idle().await;
                    assert_eq!(st.in_line(), 0, "{path}: its place kept after {halt}");
                    assert_eq!(given.live.load(SeqCst), 0, "{path}: a part kept");
                    drop(end);
                }
            }
        }

        /// The owner's key post (`/v2/model-key`) on a session that takes
        /// no key from its client is answered 404 before a byte of its body
        /// is read (seventh audit, finding 3): a body of one part and no
        /// end, and the answer is there at once, the part not read. Until
        /// 2026-12-13 the 404 waited for the body's end, and nothing timed
        /// that body.
        #[tokio::test(start_paused = true)]
        async fn the_owners_key_post_is_answered_404_unread_when_no_key_is_taken() {
            let (st, _fatal) = state(&identity());
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let given = Arc::new(Given::default());
            let (body, end) = unended(b"{", &given);
            let asked = posts(&svc, "/v2/model-key", "application/json", body);
            let resp = tokio::time::timeout(Duration::from_secs(1), asked)
                .await
                .expect("the 404 waits for the body's end")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::NOT_FOUND);
            assert_eq!(given.all.load(SeqCst), 0, "parts of its body read");
            assert_eq!(st.in_line(), 0);
            drop(end);
        }

        /// The owner's key post is received as a chat body is (seventh
        /// audit, finding 3): in a place of the relay, taken at its head,
        /// and within 30 s of it. On a session that takes the owner's key
        /// from its client: a body of one part and no end holds a place and
        /// is not answered; 30 s after its head it is cut, 408, and the
        /// place is back. Until 2026-12-13 nothing timed that body, and it
        /// was counted nowhere: a post that stopped half way waited for as
        /// long as its connection stayed open.
        #[tokio::test(start_paused = true)]
        async fn the_owners_key_post_has_30_s_for_its_body_in_a_place() {
            let (st, _fatal) = owner_state("127.0.0.1:9", u64::MAX / 2, Arc::new(|| 1_000u64));
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let given = Arc::new(Given::default());
            let (body, end) = unended(b"{", &given);
            let asked = posts(&svc, "/v2/model-key", "application/json", body);
            idle().await;
            assert!(!asked.is_finished(), "answered, its body not ended");
            assert_eq!(st.in_line(), 1, "the place of a key post whose body comes");
            let resp = tokio::time::timeout(BODY_WITHIN + Duration::from_secs(1), asked)
                .await
                .expect("a key post whose body stops is not cut at 30 s")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::REQUEST_TIMEOUT);
            drop(resp);
            idle().await;
            assert_eq!(st.in_line(), 0, "its place kept");
            drop(end);
        }

        /// SECURITY (the loss of the TD; seventh audit, finding 4): a
        /// request whose wait runs out on a session that lost its TD is told
        /// of the loss, never busy. Behind a scripted TD: a sealed request
        /// whose body takes 5 s to come opens a connection, whose session
        /// quote the TD holds; the TD is lost a second later, and the
        /// opening goes on to its own outcome; the request's 60 s end
        /// first. Its answer is the loss's 503, with no `code: "busy"` and
        /// no `Retry-After`. Until 2026-12-13 it was the busy 503 of the
        /// end of a wait, `Retry-After: 5`: come back in five seconds, to a
        /// session that is over.
        #[tokio::test(start_paused = true)]
        async fn a_request_out_of_time_after_the_loss_is_told_of_the_loss_not_busy() {
            use crate::remote_verify::tests::{Far, Quote};
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            let far = Far::new();
            let client = far.client(&relay);
            let held = far.dial(&client, Quote::Honest).await;
            let (st, _fatal) = build_on(
                &identity(),
                Some(no_collateral()),
                client,
                u64::MAX / 2,
                false,
                Arc::new(|| 1_000u64),
            );
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let given = Arc::new(Given::default());
            let (body, end) = unended(b"sealed", &given);
            let asked = posts(
                &svc,
                "/v2/e2e/chat",
                x0ne_sdk::ohttp::MEDIA_TYPE_REQUEST,
                body,
            );
            tokio::time::sleep(Duration::from_secs(5)).await;
            drop(end);
            idle().await;
            assert_eq!(
                far.seen(),
                [(held, "quote".to_string())],
                "it opens a connection"
            );
            tokio::time::sleep(Duration::from_secs(1)).await;
            st.mark_lost();
            idle().await;
            assert!(!asked.is_finished(), "the loss cut an opening under way");
            let resp = tokio::time::timeout(SEALED_BUSY_WAIT_AT_MOST, asked)
                .await
                .expect("answered at the end of its own wait")
                .unwrap();
            let retry_after = resp.headers().get(axum::http::header::RETRY_AFTER).cloned();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            let text = said(resp).await;
            assert!(
                text.contains("the attested VM is lost")
                    && !text.contains(crate::server::BUSY_CODE),
                "told busy on a session that lost its TD: {text}"
            );
            assert_eq!(retry_after, None, "{text}");
        }

        /// SECURITY (the loss of the TD; seventh audit, finding 4, at the
        /// relay): a send that comes back as one that ran out of time, on a
        /// session that lost its TD while it was under way, is answered
        /// with the loss, whatever the TD client made of it: the relay
        /// reads the session's halt again where it would say busy. A first
        /// send, and a send after a busy answer of the TD, whose last busy
        /// answer is otherwise the request's.
        #[tokio::test(start_paused = true)]
        async fn a_send_out_of_time_on_a_lost_session_is_answered_with_the_loss() {
            for script in [
                vec![Err(TdError::Late)],
                vec![Ok("busy"), Err(TdError::Late)],
            ] {
                let (st, _fatal) = state(&identity());
                let sends = AtomicUsize::new(0);
                let got = in_turn_at(
                    &st,
                    None,
                    Instant::now() + Duration::from_secs(60),
                    || 1024,
                    |_by: HandOver<'_>| {
                        let n = sends.fetch_add(1, SeqCst);
                        // The TD is lost as the last send is under way.
                        if n + 1 == script.len() {
                            st.mark_lost();
                        }
                        std::future::ready(script[n.min(script.len() - 1)].clone())
                    },
                    |said: &Said| td_again(said, |s| *s == "busy"),
                )
                .await;
                let Err(resp) = got else {
                    panic!("{script:?}: answered as if it had been sent");
                };
                assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
                let text = said(resp).await;
                assert!(
                    text.contains("the attested VM is lost")
                        && !text.contains(crate::server::BUSY_CODE),
                    "{script:?}: told busy on a session that lost its TD: {text}"
                );
            }
        }

        /// What the relay writes for the TD from a body is within the body
        /// and 16 KiB, whatever the body (seventh audit, finding 6): the
        /// serialiser writes a number its own way, and `9e15`, four bytes
        /// as it comes, is written in eighteen. A body of the route's
        /// largest size that is an array of them under a field the rules do
        /// not take: the rules refuse it, as before, and what was written
        /// for the TD is no more than the body and a schema's 16 KiB. Until
        /// 2026-12-13 it was written whole before the rules judged it:
        /// 7.9 MiB for a body of 2 MiB, where the relay states `L` and
        /// 16 KiB for that step.
        #[tokio::test]
        async fn what_is_written_for_the_td_is_within_the_body_and_a_schemas_bytes() {
            let numbers = vec!["9e15"; (MAX_CHAT_REQUEST - 8) / 5].join(",");
            let body = format!(r#"{{"x":[{numbers}]}}"#);
            assert!(body.len() <= MAX_CHAT_REQUEST && body.len() + 8 > MAX_CHAT_REQUEST);
            let gate = Decoding::new();
            let turn = gate.turn().await;
            let (written, asks) = ChatBody::read(&turn, Bytes::from(body.clone()), true, "")
                .unwrap_or_else(|not_read| panic!("not read: {not_read:?}"));
            let Err((status, why)) = asks else {
                panic!("a field the rules do not take was taken");
            };
            assert_eq!(status, StatusCode::BAD_REQUEST, "{why}");
            assert!(why.contains("not supported by this server"), "{why}");
            let most = body.len() + crate::json_schema::MAX_SCHEMA_BYTES + 64;
            assert!(
                written.len() <= most,
                "{} bytes written for the TD from a body of {}",
                written.len(),
                body.len()
            );
        }

        /// A body cut at its 30 s keeps its place until its 408 is out
        /// (seventh audit, finding 8), as every local answer does: the
        /// answer in hand and not read, the place is held; the answer
        /// dropped, it is back. Until 2026-12-13 the 408 was returned
        /// outside the answer that holds the place: the place was free
        /// while the 408 was still being written.
        #[tokio::test(start_paused = true)]
        async fn a_body_cut_at_its_time_keeps_its_place_until_its_408_is_out() {
            let (st, _fatal) = state(&identity());
            let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
            let given = Arc::new(Given::default());
            let (body, end) = unended(b"{", &given);
            let asked = posts(&svc, "/v1/chat/completions", "application/json", body);
            let resp = tokio::time::timeout(BODY_WITHIN + Duration::from_secs(1), asked)
                .await
                .expect("cut at 30 s")
                .unwrap();
            assert_eq!(resp.status(), StatusCode::REQUEST_TIMEOUT);
            assert_eq!(
                st.in_line(),
                1,
                "the place of a request whose 408 is not out yet"
            );
            drop(resp);
            idle().await;
            assert_eq!(st.in_line(), 0, "its place kept");
            drop(end);
        }

        /// A body past its route's largest is answered 413 at the part that
        /// takes it past, on both chat routes: of parts of 64 KiB that make
        /// twice the largest, all there, the relay reads those the largest
        /// holds and one more, and no other; none is held after, and the
        /// place is back. A failure is a body read past what its place may
        /// hold before it is refused.
        #[tokio::test(start_paused = true)]
        async fn a_body_past_its_routes_largest_is_refused_at_the_part_that_passes_it() {
            use hyper::service::Service as _;
            const PART: usize = 64 * 1024;
            for (path, media, largest) in [
                ("/v1/chat/completions", "application/json", MAX_CHAT_REQUEST),
                (
                    "/v2/e2e/chat",
                    x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_REQUEST,
                    x0ne_sdk::e2e::MAX_SEALED_STREAM_REQUEST,
                ),
            ] {
                let (st, _fatal) = state_with(&identity(), Some(no_collateral()));
                let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
                let given = Arc::new(Given::default());
                let (tx, rx) = tokio::sync::mpsc::channel(1);
                drop(tx);
                let part = Bytes::from(vec![b' '; PART]);
                let body = Trickle {
                    ready: (0..2 * largest / PART).map(|_| part.clone()).collect(),
                    rest: rx,
                    given: given.clone(),
                };
                let bearer = format!("Bearer {}", crate::cloud_config::hex(&[1u8; 32]));
                let req = axum::http::Request::post(path)
                    .header("host", "127.0.0.1:0")
                    .header("authorization", &bearer)
                    .header("content-type", media)
                    .body(Body::new(body))
                    .unwrap();
                let status = svc.call(req).await.unwrap().status();
                assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{path}");
                assert_eq!(
                    given.all.load(SeqCst),
                    largest / PART + 1,
                    "{path}: the parts read of a body past {largest} bytes"
                );
                assert_eq!(given.live.load(SeqCst), 0, "{path}: parts held");
                idle().await;
                assert_eq!(st.in_line(), 0, "{path}: its place kept");
                assert!(!st.lost(), "{path}: sent on");
            }
        }

        /// The room of a body's buffer as it grows ([`room`]), for the
        /// largest body of each chat route, a body that announces a few
        /// bytes, and sizes around the smallest room, one byte more needed
        /// at each step: it always holds what is needed and never more
        /// than the body may be; it starts at 8 KiB or at the whole body
        /// when that is smaller; each growth at least doubles it, less a
        /// byte, so that what is copied in all stays under twice the body;
        /// the old and the new room together never pass one and a half
        /// times the largest, and the last room is the largest itself.
        #[test]
        fn a_bodys_buffer_doubles_up_to_its_largest_and_never_past_it() {
            let sealed = x0ne_sdk::e2e::MAX_SEALED_STREAM_REQUEST;
            for most in [
                MAX_CHAT_REQUEST,
                sealed,
                1,
                100,
                FIRST_ROOM - 1,
                FIRST_ROOM,
                FIRST_ROOM + 1,
                2 * FIRST_ROOM + 1,
                (1 << 20) + 1,
            ] {
                let (mut has, mut copied, mut grown) = (0usize, 0usize, 0usize);
                for needed in 1..=most {
                    if needed <= has {
                        continue;
                    }
                    let next = room(needed, most);
                    assert!(next >= needed && next <= most, "{most}: {needed} in {next}");
                    if has == 0 {
                        assert_eq!(next, room(1, most), "{most}: the first room");
                        assert!(next >= FIRST_ROOM.min(most), "{most}: {next} first");
                    } else {
                        assert!(next + 1 >= 2 * has, "{most}: {has} then {next}");
                        assert!(
                            has + next <= most + most.div_ceil(2) + 1,
                            "{most}: {has} and {next} at once"
                        );
                    }
                    copied += has;
                    has = next;
                    grown += 1;
                }
                assert_eq!(has, most, "{most}: the last room");
                assert!(copied < 2 * most, "{most}: {copied} bytes copied");
                assert!(grown <= 12, "{most}: grown {grown} times");
            }
            // A part past what the body announced is given room all the same.
            assert_eq!(room(101, 100), 101);
        }

        /// A body is read whole into one buffer ([`whole`]), whatever the
        /// parts it comes in: drawn bodies of 0 to 40 000 bytes in drawn
        /// parts (of one byte, of a few, empty ones, the whole) come out as
        /// their bytes; no part is held once read. At its route's limit a
        /// body is taken; one byte past it, it is refused at the part that
        /// passes the limit, and no part after that one is read. A body
        /// that breaks is refused with its error.
        #[tokio::test]
        async fn a_body_is_read_whole_into_one_buffer_up_to_its_limit() {
            const LIMIT: usize = 20_000;
            let parts_of = |bytes: &[u8], rng: &mut crate::prop_kit_tests::Rng| {
                let mut parts = VecDeque::new();
                let mut at = 0;
                while at < bytes.len() {
                    let n = match rng.below(4) {
                        0 => 0,
                        1 => 1,
                        2 => rng.between(1, 300),
                        _ => rng.between(1, 9_000),
                    };
                    let end = (at + n).min(bytes.len());
                    parts.push_back(Bytes::copy_from_slice(&bytes[at..end]));
                    at = end;
                }
                parts
            };
            for seed in 0..200u64 {
                let mut rng = crate::prop_kit_tests::Rng::new(0xB8_1669_0100 + seed);
                let len = match rng.below(4) {
                    0 => rng.between(0, 64),
                    1 => LIMIT,
                    2 => LIMIT + rng.between(1, 3),
                    _ => rng.between(0, 2 * LIMIT),
                };
                let bytes: Vec<u8> = (0..len).map(|i| b"0123456789"[i % 10]).collect();
                let ready = parts_of(&bytes, &mut rng);
                let parts = ready.len();
                let given = Arc::new(Given::default());
                let (tx, rx) = tokio::sync::mpsc::channel(1);
                drop(tx);
                let body = Trickle {
                    ready,
                    rest: rx,
                    given: given.clone(),
                };
                let read = whole(body, LIMIT).await;
                assert_eq!(given.live.load(SeqCst), 0, "seed {seed}: parts held");
                assert!(given.most.load(SeqCst) <= 1, "seed {seed}: parts held");
                if len <= LIMIT {
                    let read = read.unwrap_or_else(|e| panic!("seed {seed}: {len} bytes: {e:?}"));
                    assert_eq!(read, bytes, "seed {seed}: {len} bytes in {parts} parts");
                    assert_eq!(given.all.load(SeqCst), parts, "seed {seed}: parts read");
                } else {
                    assert!(
                        matches!(read, Err(NotWhole::TooLarge)),
                        "seed {seed}: {len} bytes taken past {LIMIT}"
                    );
                    assert!(
                        given.all.load(SeqCst) <= parts,
                        "seed {seed}: read past the limit"
                    );
                }
            }
            // The part that passes the limit ends the read: none after it.
            let given = Arc::new(Given::default());
            let (tx, rx) = tokio::sync::mpsc::channel(1);
            drop(tx);
            let body = Trickle {
                ready: (0..LIMIT + 50).map(|_| Bytes::from_static(b"x")).collect(),
                rest: rx,
                given: given.clone(),
            };
            assert!(matches!(whole(body, LIMIT).await, Err(NotWhole::TooLarge)));
            assert_eq!(
                given.all.load(SeqCst),
                LIMIT + 1,
                "parts read past the limit"
            );
            // A body that breaks.
            let (tx, rx) = tokio::sync::mpsc::channel(1);
            tx.try_send(Err(std::io::ErrorKind::ConnectionReset.into()))
                .unwrap();
            let body = Trickle {
                ready: VecDeque::from([Bytes::from_static(b"half")]),
                rest: rx,
                given: Arc::new(Given::default()),
            };
            let broke = whole(body, LIMIT).await.expect_err("a broken body taken");
            assert!(matches!(broke, NotWhole::Broken(_)), "{broke:?}");
            assert_eq!(broke.status(), StatusCode::BAD_REQUEST);
        }

        /// What the relay answers a body it does not take whole is what
        /// axum's own extractor of a body answered until 2026-12-13, the
        /// same status and the same sentence: a body past the limit (413),
        /// and one that breaks (400), each read by [`whole`] and by a route
        /// of axum's with the same limit.
        #[tokio::test]
        async fn a_body_not_taken_whole_is_refused_as_axums_extractor_refused_it() {
            use axum::extract::rejection::BytesRejection;
            use hyper::service::Service as _;
            const LIMIT: usize = 1_000;
            let axums = hyper_util::service::TowerToHyperService::new(
                Router::new()
                    .route(
                        "/",
                        post(|body: Result<Bytes, BytesRejection>| async move {
                            match body {
                                Ok(_) => (StatusCode::OK, String::new()),
                                Err(refused) => (refused.status(), refused.body_text()),
                            }
                        }),
                    )
                    .layer(axum::extract::DefaultBodyLimit::max(LIMIT)),
            );
            let bodies = || {
                let large = || {
                    let (tx, rx) = tokio::sync::mpsc::channel(1);
                    drop(tx);
                    Trickle {
                        ready: VecDeque::from([
                            Bytes::from(vec![b'x'; LIMIT]),
                            Bytes::from_static(b"y"),
                        ]),
                        rest: rx,
                        given: Arc::new(Given::default()),
                    }
                };
                let broken = || {
                    let (tx, rx) = tokio::sync::mpsc::channel(1);
                    tx.try_send(Err(std::io::ErrorKind::ConnectionReset.into()))
                        .unwrap();
                    Trickle {
                        ready: VecDeque::from([Bytes::from_static(b"half")]),
                        rest: rx,
                        given: Arc::new(Given::default()),
                    }
                };
                [
                    (large(), StatusCode::PAYLOAD_TOO_LARGE),
                    (broken(), StatusCode::BAD_REQUEST),
                ]
            };
            for ((ours, status), (theirs, _)) in bodies().into_iter().zip(bodies()) {
                let refused = whole(ours, LIMIT).await.expect_err("taken whole");
                let req = axum::http::Request::post("/")
                    .body(Body::new(theirs))
                    .unwrap();
                let resp = axums.call(req).await.unwrap();
                let theirs = resp.status();
                let said = axum::body::to_bytes(resp.into_body(), 1 << 16)
                    .await
                    .unwrap();
                assert_eq!(refused.status(), status);
                assert_eq!(
                    (refused.status(), refused.body_text()),
                    (theirs, String::from_utf8_lossy(&said).into_owned()),
                );
            }
        }

        /// What a drawn request asks.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Drawn {
            Whole,
            Stream,
            Malformed,
            Sealed,
        }

        /// How a drawn request's body comes.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Comes {
            /// In one part.
            Whole,
            /// In two parts, the second later.
            InTwo,
            /// In parts of one byte, all at once or half of them later.
            Crumbs,
        }

        /// What a drawn schedule opens on, so that the draws do reach the
        /// interleavings an audit found on 2026-12-13.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Aim {
            /// Nothing: drawn from its first step.
            Drawn,
            /// Two requests come, the first opens a connection and the
            /// second waits behind it; that connection's session quote is
            /// then refused by the TD's limits, and at that instant a
            /// connection is given back.
            Refusal,
            /// A request comes and takes a connection that is not ready;
            /// the TD is then lost.
            Loss,
        }

        /// A drawn request, as the property follows it.
        struct Flight {
            kind: Drawn,
            /// What the TD notes of it: its text, or its sealed bytes.
            mark: String,
            task: tokio::task::JoinHandle<(u16, String)>,
            /// The rest of its body, while it has not come.
            rest: Option<(
                tokio::sync::mpsc::Sender<Result<Bytes, std::io::Error>>,
                Bytes,
            )>,
            /// It took a place at its head.
            placed: bool,
            /// Its caller left.
            left: bool,
            /// At the step it was seen ended: whether the TD held it then,
            /// and how often the TD had read it.
            ended: Option<(bool, usize)>,
        }

        /// How a connection of the drawn TD answers its session quote.
        fn drawn_quote(rng: &mut crate::prop_kit_tests::Rng) -> crate::remote_verify::tests::Quote {
            use crate::remote_verify::tests::Quote;
            match rng.below(50) {
                0..=34 => Quote::Honest,
                35..=40 => Quote::Broken,
                41..=46 => Quote::Limited(u32::try_from(rng.between(1, 5)).unwrap()),
                _ => Quote::Replayed,
            }
        }

        /// SECURITY, the relay's four invariants, over drawn
        /// interleavings of: requests that arrive (whole and streamed chat,
        /// a body that is no JSON, sealed), bodies that come in one part, in
        /// two, in parts of one byte, or never end, callers who leave, the
        /// TD's session quotes (honest, failed, refused by its limits,
        /// replayed: an attestation refusal), connections given back at the
        /// instant a quote is refused, a connection that is not ready until
        /// a drawn instant, its answers (busy, a refusal, and a 200 that
        /// carries no receipt: for a chat, a receipt that fails, which stops
        /// the session), connections that open, the loss of the TD, and the
        /// clock. A scripted TD behind the relay's real router, its real TD
        /// client, on a paused clock; 1 to 3 lanes. One schedule in four
        /// opens on a quote refused with a request behind its opener, one
        /// in four on a loss of the TD while a request holds a connection
        /// that is not ready (`Aim`), then goes on as drawn. After every
        /// step, as a model of the places, the lanes and the stop says:
        ///
        /// - I1: nothing is handed out (a connection to a request, a
        ///   request to a connection) once the session stopped or lost its
        ///   TD (the trace of the stop); once it stopped, every request has
        ///   ended, its body whole or still coming; once it lost its TD,
        ///   every request that the TD has not read has ended, but the one
        ///   whose connection is being opened, its session quote asked;
        /// - I2: the places held are exactly the model's, never more than
        ///   the line's; a request past them is told busy in the step it
        ///   came, and nothing of it reaches the TD;
        /// - I3: no turn to decode is held between two steps (a decoded form
        ///   outlives no wait), and no part of a body is: the relay holds
        ///   a body as its bytes, one part at most while it copies it;
        /// - I4: the lanes in use are as many as the requests that ask for
        ///   one, up to the lanes (none idle while one waits, none held by a
        ///   request that ended); a request failed with an opening never
        ///   reaches the TD; a connection given back at the instant a quote
        ///   is refused goes to the request that waited longest, the one
        ///   whose quote was refused when it is that one.
        ///
        /// At the end, every request ends, and every place, lane and turn
        /// to decode is back; and the schedules did reach each of the three
        /// interleavings. Seeds printed on failure; `X0NE_PROP_DEEP`
        /// multiplies the cases.
        #[tokio::test(start_paused = true)]
        async fn the_four_invariants_hold_over_drawn_interleavings() {
            use crate::remote_verify::tests::{trace, Far, Quote};
            use crate::remote_verify::Mark;
            use hyper::service::Service as _;
            let cases = 24 * crate::prop_kit_tests::deep();
            let relay = crate::tls::TlsIdentity::generate("relay").unwrap();
            // How often the schedules reached each interleaving of the audit
            // of 2026-12-13: a body in parts of one byte read by the relay, a
            // connection given back at a quote refusal with a request behind
            // the opener, a loss of the TD with a connection not ready.
            let (mut crumbled, mut refused_with_one_behind, mut lost_unready) = (0, 0, 0);
            for seed in 0..cases as u64 {
                let mut rng = crate::prop_kit_tests::Rng::new(0xB7_1621_0000 + seed);
                let aim = match seed % 4 {
                    2 => Aim::Refusal,
                    3 => Aim::Loss,
                    _ => Aim::Drawn,
                };
                // The first steps of the schedule, by the events' numbers.
                let opens_on: &[usize] = match aim {
                    Aim::Refusal => &[0, 0, 50],
                    Aim::Loss => &[0, 100],
                    Aim::Drawn => &[],
                };
                let lanes = match aim {
                    Aim::Refusal => rng.between(2, 3),
                    _ => rng.between(1, 3),
                };
                let places = line_places(lanes);
                let far = Far::new();
                let client = far.client(&relay);
                // At each quote refusal, a connection given back.
                let at_refusals = far.gives_back_at_refusals(&client, rng.between(1, 2)).await;
                // A checked connection, free, that is not ready until what
                // holds its driver is let go.
                let mut held = match aim {
                    Aim::Loss => Some(far.gives_held(&client).await.1),
                    Aim::Drawn if rng.chance(1, 3) => Some(far.gives_held(&client).await.1),
                    _ => None,
                };
                let mut dialed = Vec::new();
                for n in 0..rng.between(1, 3) {
                    let quote = match aim {
                        Aim::Refusal if n == 0 => {
                            Quote::Limited(u32::try_from(rng.between(1, 5)).unwrap())
                        }
                        _ => drawn_quote(&mut rng),
                    };
                    dialed.push(far.dial(&client, quote).await);
                }
                let given = Arc::new(Given::default());
                LANES.with(|l| l.set(Some(u32::try_from(lanes).unwrap())));
                let carrier = E2eCarrier::new(
                    reqwest::Client::new(),
                    crate::remote_verify::CollateralSources {
                        pcs_base_url: String::new(),
                        root_crl_url: String::new(),
                        gce_bucket_base_url: String::new(),
                    },
                    E2eStream::DEFAULT,
                );
                let (st, _fatal) = build_on(
                    &identity(),
                    Some(carrier),
                    client,
                    u64::MAX / 2,
                    false,
                    Arc::new(|| 1_000u64),
                );
                LANES.with(|l| l.set(None));
                let svc = hyper_util::service::TowerToHyperService::new(router(st.clone()));
                let bearer = format!("Bearer {}", crate::cloud_config::hex(&[1u8; 32]));
                let mut flights: Vec<Flight> = Vec::new();
                // The chats each connection's TD has read and answered.
                let mut answered: std::collections::HashMap<usize, usize> =
                    std::collections::HashMap::new();
                let mut quoted: std::collections::HashSet<usize> = std::collections::HashSet::new();
                let mut log: Vec<String> = Vec::new();
                // Every answer let go, at the end.
                let mut all_answered = false;
                let steps = rng.between(30, 70);
                for step in 0..=steps {
                    let ending = step == steps;
                    let said = |what: &str, log: &[String]| {
                        format!("seed {seed}, {lanes} lanes, step {step}: {what}; log {log:#?}")
                    };
                    // A request whose caller left holds its place and its
                    // lane while it is at the TD (handed over, not cut by its
                    // caller), until it is answered or the session stops,
                    // which closes its connection.
                    let at_td = |mark: &str,
                                 answered: &std::collections::HashMap<usize, usize>,
                                 all_answered: bool| {
                        if all_answered || st.session.client.halt().stopped.is_some() {
                            return false;
                        }
                        let seen = far.seen();
                        let read = seen.iter().filter(|(_, what)| what == mark).count();
                        let lines: Vec<usize> = seen
                            .iter()
                            .filter(|(_, what)| what == mark)
                            .map(|(id, _)| *id)
                            .collect();
                        // Each connection answers in order: what it read
                        // past its answers is held there.
                        let mut held = 0;
                        for id in lines.iter().collect::<std::collections::HashSet<_>>() {
                            let chats: Vec<&String> = seen
                                .iter()
                                .filter(|(i, what)| i == id && what != "quote")
                                .map(|(_, what)| what)
                                .collect();
                            let done = answered.get(id).copied().unwrap_or(0);
                            held += chats.iter().skip(done).filter(|w| **w == mark).count();
                        }
                        read > 0 && held > 0
                    };
                    let scripted = step < opens_on.len();
                    let event = match opens_on.get(step) {
                        _ if ending => 99,
                        Some(event) => *event,
                        None => rng.below(100),
                    };
                    match event {
                        // A request arrives.
                        0..=34 => {
                            let n = flights.len();
                            let kind = if scripted {
                                Drawn::Whole
                            } else {
                                *rng.pick(&[
                                    Drawn::Whole,
                                    Drawn::Whole,
                                    Drawn::Stream,
                                    Drawn::Malformed,
                                    Drawn::Sealed,
                                ])
                            };
                            let mark = format!("r{n}");
                            let (path, media, body) = match kind {
                                Drawn::Whole => (
                                    "/v1/chat/completions",
                                    "application/json",
                                    json!({"model": "m", "messages": [{"role": "user", "content": mark}]})
                                        .to_string(),
                                ),
                                Drawn::Stream => (
                                    "/v1/chat/completions",
                                    "application/json",
                                    json!({"model": "m", "stream": true,
                                        "messages": [{"role": "user", "content": mark}]})
                                    .to_string(),
                                ),
                                Drawn::Malformed => (
                                    "/v1/chat/completions",
                                    "application/json",
                                    format!("{{\"messages\": [{mark}"),
                                ),
                                Drawn::Sealed => (
                                    "/v2/e2e/chat",
                                    x0ne_sdk::ohttp::MEDIA_TYPE_REQUEST,
                                    mark.clone(),
                                ),
                            };
                            let body = Bytes::from(body);
                            let (tx, rx) = tokio::sync::mpsc::channel(2);
                            // What is there at once, and how.
                            let (comes, cut) = match rng.below(8) {
                                _ if scripted => (Comes::Whole, body.len()),
                                0 | 1 => (Comes::InTwo, body.len() / 2),
                                2 => (Comes::Crumbs, body.len()),
                                3 => (Comes::Crumbs, body.len() / 2),
                                _ => (Comes::Whole, body.len()),
                            };
                            let first = body.slice(..cut);
                            let ready: VecDeque<Bytes> = match comes {
                                Comes::Crumbs => (0..cut).map(|at| first.slice(at..=at)).collect(),
                                _ => VecDeque::from([first]),
                            };
                            let rest = if cut < body.len() {
                                Some((tx, body.slice(cut..)))
                            } else {
                                drop(tx);
                                None
                            };
                            let parts = Trickle {
                                ready,
                                rest: rx,
                                given: given.clone(),
                            };
                            let req = axum::http::Request::post(path)
                                .header("host", "127.0.0.1:0")
                                .header("authorization", &bearer)
                                .header("content-type", media)
                                .body(Body::new(parts))
                                .unwrap();
                            let live = flights
                                .iter()
                                .filter(|f| {
                                    (f.placed && !f.left && !f.task.is_finished())
                                        || (f.left && at_td(&f.mark, &answered, all_answered))
                                })
                                .count();
                            let placed = live < places;
                            let call = svc.clone().call(req);
                            let task = tokio::spawn(async move {
                                let resp = call.await.unwrap();
                                let status = resp.status().as_u16();
                                let text =
                                    match axum::body::to_bytes(resp.into_body(), 1 << 22).await {
                                        Ok(b) => String::from_utf8_lossy(&b).into_owned(),
                                        Err(e) => format!("its body broke: {e}"),
                                    };
                                (status, text)
                            });
                            crumbled += usize::from(comes == Comes::Crumbs && placed);
                            log.push(format!(
                                "{mark} {kind:?} arrives ({comes:?}, {cut} of {} bytes), {}",
                                body.len(),
                                if placed { "placed" } else { "past the line" }
                            ));
                            flights.push(Flight {
                                kind,
                                mark,
                                task,
                                rest,
                                placed,
                                left: false,
                                ended: None,
                            });
                        }
                        // The rest of a body comes.
                        35..=42 => {
                            let waiting: Vec<usize> = (0..flights.len())
                                .filter(|i| flights[*i].rest.is_some())
                                .collect();
                            if !waiting.is_empty() {
                                let i = *rng.pick(&waiting);
                                let (tx, rest) = flights[i].rest.take().unwrap();
                                let _ = tx.try_send(Ok(rest));
                                log.push(format!("{}'s body ends", flights[i].mark));
                            }
                        }
                        // A caller leaves.
                        43..=49 => {
                            let live: Vec<usize> = (0..flights.len())
                                .filter(|i| !flights[*i].left && !flights[*i].task.is_finished())
                                .collect();
                            if !live.is_empty() {
                                let i = *rng.pick(&live);
                                flights[i].task.abort();
                                flights[i].left = true;
                                // Its connection closes: its body, if not
                                // whole, breaks.
                                if let Some((tx, _)) = flights[i].rest.take() {
                                    let gone = std::io::ErrorKind::ConnectionReset;
                                    let _ = tx.try_send(Err(gone.into()));
                                }
                                log.push(format!("{}'s caller leaves", flights[i].mark));
                            }
                        }
                        // A connection's session quote is answered.
                        50..=61 => {
                            let asked: Vec<usize> = far
                                .seen()
                                .iter()
                                .filter(|(id, what)| what == "quote" && !quoted.contains(id))
                                .map(|(id, _)| *id)
                                .collect();
                            if !asked.is_empty() {
                                let id = *rng.pick(&asked);
                                quoted.insert(id);
                                far.quote(id);
                                log.push(format!("connection {id}'s quote answered"));
                            }
                        }
                        // A chat held at the TD is answered.
                        62..=77 => {
                            let seen = far.seen();
                            let lines: Vec<usize> = seen
                                .iter()
                                .map(|(id, _)| *id)
                                .collect::<std::collections::BTreeSet<_>>()
                                .into_iter()
                                .filter(|id| {
                                    let chats = seen
                                        .iter()
                                        .filter(|(i, w)| i == id && w != "quote")
                                        .count();
                                    chats > answered.get(id).copied().unwrap_or(0)
                                })
                                .collect();
                            if !lines.is_empty() {
                                let id = *rng.pick(&lines);
                                let (status, body) = match rng.below(10) {
                                    0..=3 => (
                                        503,
                                        json!({"error": {"message": crate::server::BUSY_MESSAGE,
                                            "code": crate::server::BUSY_CODE}})
                                        .to_string(),
                                    ),
                                    4..=6 => (
                                        400,
                                        json!({"error": {"message": "refused", "code": null}})
                                            .to_string(),
                                    ),
                                    _ => (200, r#"{"ok":true}"#.to_string()),
                                };
                                far.says(status, &body);
                                far.answer(id);
                                *answered.entry(id).or_insert(0) += 1;
                                log.push(format!("connection {id} answers {status}"));
                            }
                        }
                        // A connection more to open.
                        78..=85 => {
                            let quote = drawn_quote(&mut rng);
                            let id = far.dial(&st.session.client, quote).await;
                            dialed.push(id);
                            log.push(format!("connection {id} ({quote:?}) can be opened"));
                        }
                        // The connection that was not ready is.
                        95..=98 => {
                            if held.take().is_some() {
                                log.push("the held connection is ready".into());
                            }
                        }
                        // The TD is lost.
                        100 => {
                            // A request has the connection that is not
                            // ready, and nothing of it reached the TD.
                            let waits = flights.iter().any(|f| !f.task.is_finished());
                            let unready = held.is_some() && waits && far.seen().is_empty();
                            lost_unready += usize::from(unready);
                            st.mark_lost();
                            log.push(format!(
                                "the TD is lost{}",
                                if unready {
                                    ", a request holding a connection that is not ready"
                                } else {
                                    ""
                                }
                            ));
                        }
                        // The clock.
                        86..=94 => {
                            let by = *rng.pick(&[
                                Duration::from_millis(50),
                                Duration::from_millis(150),
                                Duration::from_secs(1),
                                Duration::from_secs(10),
                                Duration::from_secs(31),
                                Duration::from_secs(121),
                            ]);
                            tokio::time::sleep(by).await;
                            log.push(format!("{by:?} pass"));
                        }
                        // The end: every body ends, every answer goes, the
                        // clock passes every wait.
                        _ => {
                            for f in &mut flights {
                                if let Some((tx, rest)) = f.rest.take() {
                                    let _ = tx.try_send(Ok(rest));
                                }
                            }
                            held = None;
                            far.answers_all();
                            all_answered = true;
                            for _ in 0..20 {
                                tokio::time::sleep(Duration::from_secs(60)).await;
                            }
                            log.push("the end".into());
                        }
                    }
                    idle().await;
                    let client = &st.session.client;
                    let halt = client.halt();
                    // Each request as it ends.
                    let read = far.seen();
                    for f in flights.iter_mut().filter(|f| f.ended.is_none()) {
                        if f.task.is_finished() {
                            let times = read.iter().filter(|(_, what)| *what == f.mark).count();
                            f.ended = Some((at_td(&f.mark, &answered, all_answered), times));
                        }
                    }
                    // I1.
                    let marks = trace(client);
                    if let Some(at) = marks
                        .iter()
                        .position(|m| matches!(m, Mark::Refused | Mark::Lost))
                    {
                        assert!(
                            marks[at..]
                                .iter()
                                .all(|m| matches!(m, Mark::Refused | Mark::Lost)),
                            "{}",
                            said(&format!("handed out after the stop: {marks:?}"), &log)
                        );
                    }
                    if halt.stopped.is_some() {
                        // Its body whole or still coming.
                        for f in &flights {
                            assert!(
                                f.left || f.task.is_finished(),
                                "{}",
                                said(&format!("{} goes on after the stop", f.mark), &log)
                            );
                        }
                    } else if halt.lost {
                        // One connection is opened at a time: one request at
                        // most goes on with its opening, its quote asked.
                        let asked = far.seen();
                        let opening = asked
                            .iter()
                            .any(|(id, what)| what == "quote" && !quoted.contains(id));
                        let unsent: Vec<&str> = flights
                            .iter()
                            .filter(|f| {
                                f.placed
                                    && !f.left
                                    && !f.task.is_finished()
                                    && !at_td(&f.mark, &answered, all_answered)
                            })
                            .map(|f| f.mark.as_str())
                            .collect();
                        assert!(
                            unsent.len() <= usize::from(opening),
                            "{}",
                            said(
                                &format!(
                                    "{unsent:?} go on, unsent, after the loss of the TD (a session \
                                     quote asked and not answered: {opening})"
                                ),
                                &log
                            )
                        );
                    }
                    // I2.
                    let holding = flights
                        .iter()
                        .filter(|f| {
                            (f.placed && !f.left && !f.task.is_finished())
                                || (f.left && at_td(&f.mark, &answered, all_answered))
                        })
                        .count();
                    assert!(st.in_line() <= places, "{}", said("past the line", &log));
                    assert_eq!(
                        st.in_line(),
                        holding,
                        "{}",
                        said("the places held, against the model's", &log)
                    );
                    for f in flights.iter().filter(|f| !f.placed && !f.left) {
                        assert!(
                            f.task.is_finished(),
                            "{}",
                            said(&format!("{}, past the line, waits", f.mark), &log)
                        );
                        assert!(
                            !far.seen().iter().any(|(_, w)| *w == f.mark),
                            "{}",
                            said(&format!("{}, past the line, reached the TD", f.mark), &log)
                        );
                    }
                    // I3.
                    assert_eq!(
                        st.decoding.0.available_permits(),
                        DECODED_AT_ONCE,
                        "{}",
                        said("a turn to decode held between two steps", &log)
                    );
                    assert_eq!(
                        given.live.load(SeqCst),
                        0,
                        "{}",
                        said("parts of a body held between two steps", &log)
                    );
                    // I4.
                    let asking = flights
                        .iter()
                        .filter(|f| {
                            (f.kind != Drawn::Malformed
                                && f.placed
                                && f.rest.is_none()
                                && !f.left
                                && !f.task.is_finished())
                                || (f.left && at_td(&f.mark, &answered, all_answered))
                        })
                        .count();
                    let in_turn = lanes - st.td_turn.available_permits();
                    assert_eq!(
                        in_turn,
                        asking.min(lanes),
                        "{}",
                        said("the lanes in use, against the requests that ask", &log)
                    );
                    let noted = at_refusals.lock().unwrap().clone();
                    for at in &noted {
                        assert!(
                            at.oldest <= at.opener && at.handed.is_none_or(|to| to == at.oldest),
                            "{}",
                            said(
                                &format!(
                                    "a connection given back as a quote was refused went past \
                                     the request that waited longest: {at:?}"
                                ),
                                &log
                            )
                        );
                    }
                }
                assert!(
                    given.most.load(SeqCst) <= 1,
                    "seed {seed}: {} parts of bodies held at once; log {log:#?}",
                    given.most.load(SeqCst)
                );
                let noted = at_refusals.lock().unwrap().clone();
                refused_with_one_behind += noted.iter().filter(|at| at.behind > 0).count();
                // The end: every request ended, everything is back.
                for f in &mut flights {
                    if f.left {
                        continue;
                    }
                    let (status, text) = tokio::time::timeout(Duration::from_secs(1), &mut f.task)
                        .await
                        .unwrap_or_else(|_| panic!("seed {seed}: {} never ends", f.mark))
                        .unwrap();
                    // Failed with an opening: it waited for a connection then,
                    // so the TD did not hold it, and read nothing of it after;
                    // it may have read it before, and answered it busy.
                    if text.contains("failed while this request waited") {
                        let times = far.seen().iter().filter(|(_, w)| *w == f.mark).count();
                        let (held, then) = f.ended.unwrap_or((false, times));
                        assert!(
                            !held && times == then,
                            "seed {seed}: {}, failed with an opening, was held by the TD then \
                             ({held}) or reached it after (read {then} times then, {times} at \
                             the end); log {log:#?}",
                            f.mark
                        );
                    }
                    if !f.placed {
                        assert_eq!(status, 503, "seed {seed}: {}: {text}", f.mark);
                        assert!(
                            text.contains(crate::server::BUSY_CODE),
                            "seed {seed}: {text}"
                        );
                    }
                }
                assert_eq!(st.in_line(), 0, "seed {seed}: a place kept; log {log:#?}");
                assert_eq!(
                    st.td_turn.available_permits(),
                    lanes,
                    "seed {seed}: a lane kept; log {log:#?}"
                );
            }
            // The schedules did reach the three interleavings.
            let reached = [crumbled, refused_with_one_behind, lost_unready];
            assert!(
                reached.iter().all(|times| times * 8 >= cases),
                "in {cases} schedules: {crumbled} bodies in parts of one byte, \
                 {refused_with_one_behind} connections given back at a quote refusal with a \
                 request behind the opener, {lost_unready} losses of the TD with a connection \
                 not ready"
            );
        }

        // ── connections that send no request ─────────────────────────────

        /// Over the real listener: a connection that sends nothing, half a
        /// request line, or a head without its end is closed 61 minutes
        /// after it was accepted, not before, and the endpoint still answers.
        /// Until 2026-11-10 nothing closed it: each stayed open for as long as
        /// its peer did. The clock is paused once the connections are open.
        #[tokio::test]
        async fn a_connection_that_sends_no_whole_head_is_closed_after_61_minutes() {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (st, _fatal) = state(&identity());
            let server = start(st.clone(), "127.0.0.1:0").await.unwrap();
            let opened = Instant::now();
            let mut silent = Vec::new();
            for sent in ["", "GET /v1/mod", "GET /v1/models HTTP/1.1\r\nHost: "] {
                let mut sock = tokio::net::TcpStream::connect(server.listen).await.unwrap();
                sock.write_all(sent.as_bytes()).await.unwrap();
                silent.push((sent, sock));
            }
            // The server has read what was sent before the clock stops.
            let bearer = crate::cloud_config::hex(&[1u8; 32]);
            let http = reqwest::Client::builder().no_proxy().build().unwrap();
            let status = format!("http://{}/x0ne/v1/status", server.listen);
            let resp = http.get(&status).bearer_auth(&bearer).send().await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            drop(http);

            tokio::time::pause();
            for (sent, sock) in &mut silent {
                let mut buf = [0u8; 256];
                let closed = tokio::time::timeout(Duration::from_mins(62), async {
                    // Whatever the server says first, its end is what counts.
                    while matches!(sock.read(&mut buf).await, Ok(n) if n > 0) {}
                })
                .await;
                assert!(closed.is_ok(), "{sent:?}: still open after 62 minutes");
                let after = opened.elapsed();
                assert!(after >= Duration::from_mins(61), "{sent:?}: {after:?}");
            }
            tokio::time::resume();
            let http = reqwest::Client::builder().no_proxy().build().unwrap();
            let resp = http.get(&status).bearer_auth(&bearer).send().await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            server.stop().await;
        }

        // ── the owner's key posts and the relay's end ────────────────────

        /// A session that takes the owner's key from its client
        /// (`--owner-key-from-client`), over the TD at `td`.
        fn owner_state(
            td: &str,
            expires_at_unix: u64,
            clock: Arc<dyn Fn() -> u64 + Send + Sync>,
        ) -> (Arc<LocalState>, Fatal) {
            build(&identity(), None, td, expires_at_unix, true, clock)
        }

        async fn post_key(st: &Arc<LocalState>) -> (StatusCode, String) {
            let key = KeyBytes(Bytes::from_static(b"{}"));
            let resp = owner_model_key(State(st.clone()), None, None, None, Ok(key)).await;
            let status = resp.status();
            let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .unwrap();
            (status, String::from_utf8_lossy(&body).into_owned())
        }

        /// SECURITY (the owner's release, no key taken behind the relay's
        /// back, and an end at expiry): the relay's close at the session's
        /// expiry and the admission of a key post take one lock. The close
        /// is unconditional: a post admitted before it is still counted (the
        /// relay drains it), none is admitted after it, though posts were in
        /// flight; a key taken is reported. Receivers see the first close
        /// only.
        #[test]
        fn a_key_post_and_the_relays_end_never_cross() {
            let (st, _fatal) = owner_state("127.0.0.1:9", u64::MAX / 2, Arc::new(|| 1_000));
            let mut seen = st.owner_release();
            let post = st.admit_owner_post().expect("admissions are open");
            assert!(seen.has_changed().unwrap(), "an admission is seen");
            seen.mark_unchanged();
            let draining = OwnerRelease {
                in_flight: 1,
                taken: false,
                closed: true,
            };
            assert_eq!(
                st.close_owner_release(),
                draining,
                "a post admitted before the close: counted, and drained"
            );
            assert!(seen.has_changed().unwrap(), "the first close is seen");
            seen.mark_unchanged();
            assert!(
                st.admit_owner_post().is_none(),
                "no post after the close, though one is in flight"
            );
            assert_eq!(st.close_owner_release(), draining, "the same, again");
            assert!(!seen.has_changed().unwrap(), "a second close is not seen");
            drop(post);
            let closed = OwnerRelease {
                in_flight: 0,
                taken: false,
                closed: true,
            };
            assert_eq!(*st.owner_release().borrow(), closed);
            assert_eq!(st.close_owner_release(), closed, "drained: the relay ends");

            let (st, _fatal) = owner_state("127.0.0.1:9", u64::MAX / 2, Arc::new(|| 1_000));
            st.owner_release.send_modify(|r| r.taken = true);
            assert_eq!(
                st.close_owner_release(),
                OwnerRelease {
                    in_flight: 0,
                    taken: true,
                    closed: true,
                },
                "a key taken: the load is followed"
            );
            assert!(st.admit_owner_post().is_none());
        }

        /// The same at the handler, at the race's own moment: the relay
        /// closes while a post is between its admission and the expiry's
        /// guard (the guard's clock read is the hook), the clock past the
        /// guard. The close counts that post, so the relay waits for it; the
        /// guard refuses it with the expiry's 503 and counts it back; then
        /// the relay ends. After the close, a post is refused before the
        /// guard and the TD, though the clock steps back. Every wait is
        /// bounded.
        #[tokio::test]
        async fn a_relays_end_inside_a_posts_admission_waits_for_it() {
            type Seen = Vec<(OwnerRelease, OwnerRelease)>;
            let expires = 1_000 + EXPIRY_GUARD_SECS + 100;
            let target: Arc<std::sync::OnceLock<std::sync::Weak<LocalState>>> = Arc::default();
            let now = Arc::new(std::sync::atomic::AtomicU64::new(expires));
            let seen: Arc<std::sync::Mutex<Seen>> = Arc::default();
            let clock: Arc<dyn Fn() -> u64 + Send + Sync> = {
                let (target, now, seen) = (target.clone(), now.clone(), seen.clone());
                Arc::new(move || {
                    if let Some(st) = target.get().and_then(std::sync::Weak::upgrade) {
                        let at = *st.owner_release.borrow();
                        let closed = st.close_owner_release();
                        seen.lock().unwrap().push((at, closed));
                    }
                    now.load(SeqCst)
                })
            };
            let (st, _fatal) = owner_state("127.0.0.1:9", expires, clock);
            target.set(Arc::downgrade(&st)).unwrap();
            let bound = Duration::from_secs(5);

            let (status, body) = tokio::time::timeout(bound, post_key(&st))
                .await
                .expect("answered at once");
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
            assert!(body.contains("no new requests"), "{body}");
            let admitted = OwnerRelease {
                in_flight: 1,
                taken: false,
                closed: false,
            };
            let draining = OwnerRelease {
                closed: true,
                ..admitted
            };
            assert_eq!(
                *seen.lock().unwrap(),
                [(admitted, draining)],
                "the post was counted before the guard, and the close counts it"
            );
            let drained = OwnerRelease {
                in_flight: 0,
                ..draining
            };
            assert_eq!(*st.owner_release().borrow(), drained, "counted back");
            assert_eq!(st.close_owner_release(), drained, "then the relay ends");

            seen.lock().unwrap().clear();
            now.store(1_000, SeqCst);
            let (status, body) = tokio::time::timeout(bound, post_key(&st))
                .await
                .expect("refused at once");
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
            assert!(body.contains("no new requests"), "{body}");
            assert!(seen.lock().unwrap().is_empty(), "refused before the guard");
            assert_eq!(st.owner_release().borrow().in_flight, 0);
            assert!(!st.lost(), "the TD was not asked");
        }

        // ── The sealed stream, carried frame by frame ─────────────────────

        mod sealed {
            use super::*;
            use x0ne_sdk::attest::E2eStream;

            fn carrier(cadence: E2eStream) -> E2eCarrier {
                E2eCarrier::new(
                    reqwest::Client::new(),
                    crate::remote_verify::CollateralSources {
                        pcs_base_url: String::new(),
                        root_crl_url: String::new(),
                        gce_bucket_base_url: String::new(),
                    },
                    cadence,
                )
            }

            /// A session carrying the sealed path at `cadence`.
            fn sealed_state_at(cadence: E2eStream) -> (Arc<LocalState>, Fatal) {
                state_with(&identity(), Some(carrier(cadence)))
            }

            fn sealed_state() -> (Arc<LocalState>, Fatal) {
                sealed_state_at(E2eStream::DEFAULT)
            }

            /// One sealed stream relayed on `st`, the TD's body played from `steps`.
            struct Sealed {
                rx: mpsc::Receiver<Out>,
                task: tokio::task::JoinHandle<()>,
                seen: Arc<Seen>,
            }

            fn launch(st: &Arc<LocalState>, clock: &Arc<FakeClock>, steps: Vec<Step>) -> Sealed {
                let seen = Arc::new(Seen::default());
                let source = Scripted {
                    steps: steps.into(),
                    clock: clock.clone(),
                    seen: seen.clone(),
                };
                let (tx, rx) = mpsc::channel(CLIENT_QUEUE);
                let task = tokio::spawn(relay_sealed_stream(
                    st.clone(),
                    source,
                    tx,
                    clock.clone(),
                    clock.now(),
                    false,
                ));
                Sealed { rx, task, seen }
            }

            /// What the client read: each frame as it came, and whether the
            /// body ended clean (`End`) or broke.
            async fn read(run: &mut Sealed) -> (Vec<Vec<u8>>, bool) {
                let mut frames = Vec::new();
                while let Some(out) = run.rx.recv().await {
                    match out {
                        Out::Bytes(b) => frames.push(b.to_vec()),
                        Out::End => return (frames, true),
                        Out::Last(_) | Out::Failed(_) | Out::Refused(_) => {
                            panic!("a sealed stream carries no item of the relay's")
                        }
                    }
                }
                (frames, false)
            }

            /// `/x0ne/v1/status`'s account of the sealed streams.
            async fn sealed_streams(st: &Arc<LocalState>) -> Value {
                status(State(st.clone())).await.0["sealed_streams"].clone()
            }

            /// Three frames in, three out as they came, then the clean end:
            /// no byte opened or held back, the TD's connection kept, the
            /// stream counted.
            #[tokio::test]
            async fn a_sealed_stream_passes_frame_by_frame_and_ends_clean() {
                let (st, _fatal) = sealed_state();
                let clock = FakeClock::new();
                let frames = vec![vec![1u8; 290], vec![2u8; 274], vec![3u8; 16_401]];
                let steps = frames
                    .iter()
                    .cloned()
                    .map(Step::Bytes)
                    .chain([Step::End])
                    .collect();
                let mut run = launch(&st, &clock, steps);
                let (read, clean) = read(&mut run).await;
                assert_eq!(read, frames);
                assert!(clean);
                run.task.await.unwrap();
                assert!(run.seen.kept.load(SeqCst), "the TD's connection is kept");
                assert!(!st.lost());
                let s = sealed_streams(&st).await;
                assert_eq!(s["carried"], 1, "{s}");
                assert_eq!(s["cut"], json!({}), "{s}");
                assert_eq!(s["last_cut"], Value::Null, "{s}");
            }

            /// Past the bytes any stream of the session's cadence can put on
            /// the wire (`sealed_stream::max_wire_bytes`), the body is cut,
            /// the cut named, and the session stopped (65): a TD, or a host
            /// between, writing what the cadence does not allow.
            #[tokio::test]
            async fn a_sealed_stream_past_its_byte_bound_is_cut_and_the_session_stopped() {
                let cadence = E2eStream {
                    chunk_bytes: 128,
                    tick_ms: 1000,
                };
                let bound = x0ne_sdk::sealed_stream::max_wire_bytes(&cadence);
                let (st, fatal) = sealed_state_at(cadence);
                let clock = FakeClock::new();
                let frame = vec![7u8; bound / 2 + 1];
                let mut run = launch(
                    &st,
                    &clock,
                    vec![
                        Step::Bytes(frame.clone()),
                        Step::Bytes(frame.clone()),
                        Step::Hang,
                    ],
                );
                let (read, clean) = read(&mut run).await;
                assert_eq!(read, vec![frame]);
                assert!(!clean);
                run.task.await.unwrap();
                assert!(run.seen.closed(), "the TD's connection is closed");
                let s = sealed_streams(&st).await;
                assert_eq!(s["carried"], 0, "{s}");
                assert_eq!(s["cut"][SEALED_STREAM_TOO_LARGE], 1, "{s}");
                assert_eq!(s["last_cut"]["code"], SEALED_STREAM_TOO_LARGE, "{s}");
                let (code, reason) = fatal.borrow().clone().expect("the session stops");
                assert_eq!(code, 65);
                assert!(reason.contains(SEALED_STREAM_TOO_LARGE), "{reason}");
            }

            /// [`FRAME_SILENCE`] without a byte from a TD that writes every
            /// tick: cut, named, and the session lost, as a plain stream's.
            #[tokio::test]
            async fn a_sealed_stream_silent_for_30_s_is_cut_and_the_session_lost() {
                let (st, _fatal) = sealed_state();
                let clock = FakeClock::new();
                let mut run = launch(
                    &st,
                    &clock,
                    vec![
                        Step::Bytes(vec![1; 290]),
                        Step::Advance(FRAME_SILENCE + Duration::from_secs(1)),
                        Step::Hang,
                    ],
                );
                let (read, clean) = read(&mut run).await;
                assert_eq!(read.len(), 1);
                assert!(!clean);
                run.task.await.unwrap();
                assert!(st.lost(), "the TD went silent: lost");
                assert!(run.seen.closed());
                let s = sealed_streams(&st).await;
                assert_eq!(s["cut"][SEALED_STREAM_SILENT], 1, "{s}");
            }

            /// A stream still open [`CHAT_TIMEOUT`] after its request, frames
            /// coming every 20 s: cut there, named, the session lost. The
            /// SDK's own cap ends every stream before it.
            #[tokio::test]
            async fn a_sealed_stream_open_past_the_relays_15_minutes_is_cut() {
                let (st, _fatal) = sealed_state();
                let clock = FakeClock::new();
                let mut steps = Vec::new();
                for _ in 0..=(CHAT_TIMEOUT.as_secs() / 20) {
                    steps.push(Step::Advance(Duration::from_secs(20)));
                    steps.push(Step::Bytes(vec![1; 274]));
                }
                steps.push(Step::Hang);
                let mut run = launch(&st, &clock, steps);
                let (read, clean) = read(&mut run).await;
                assert!(!clean);
                assert!(
                    read.len() <= 45,
                    "{} frames: carried past the relay's 15 minutes",
                    read.len()
                );
                run.task.await.unwrap();
                assert!(st.lost());
                let s = sealed_streams(&st).await;
                assert_eq!(s["cut"][SEALED_STREAM_TOO_LONG], 1, "{s}");
            }

            /// The client leaves: the TD's connection is closed, so the TD
            /// sees its reader gone and stops generating; nothing is lost;
            /// the cut is named.
            #[tokio::test]
            async fn a_client_that_leaves_a_sealed_stream_closes_the_tds_connection() {
                let (st, _fatal) = sealed_state();
                let clock = FakeClock::new();
                let gate = Arc::new(Notify::new());
                let mut run = launch(
                    &st,
                    &clock,
                    vec![
                        Step::Bytes(vec![1; 290]),
                        Step::Gate(gate.clone()),
                        Step::Bytes(vec![2; 274]),
                        Step::Hang,
                    ],
                );
                let first = run.rx.recv().await;
                assert!(matches!(first, Some(Out::Bytes(_))));
                drop(run.rx);
                run.task.await.unwrap();
                assert!(run.seen.closed(), "the TD's connection is closed");
                assert!(!st.lost());
                let s = sealed_streams(&st).await;
                assert_eq!(s["cut"][SEALED_STREAM_CLIENT_GONE], 1, "{s}");
                drop(gate);
            }
        }

        /// The tests of this module held on the host's clock: `make ci` runs them
        /// alone, one at a time, in steps of their own (`test-timing*`,
        /// ci/inside.sh); the steps that run tests at once skip them: a host whose
        /// CPUs are all taken can fail them with nothing wrong in the code.
        mod host_clock {
            use super::*;

            /// A body past the route's limit never waits for a lane. Over the
            /// real router: a chat request of 2 MiB and one byte is refused 413
            /// once that much is read, holds no place in the line and reaches
            /// no TD; one of 2 MiB exactly is read, checked and sent on, here
            /// to a TD that is not there (502). So a request that waits for a
            /// lane holds 2 MiB of body at most on this route, and the line's
            /// bound ([`waiters_at_most`]) bounds what the waiters hold. A
            /// failure is a limit applied after the wait, or to no route.
            #[tokio::test]
            async fn a_body_past_the_limit_is_refused_before_it_can_wait() {
                const LIMIT: usize = 2 * 1024 * 1024;
                let (st, _fatal) = state(&identity());
                let server = start(st.clone(), "127.0.0.1:0").await.unwrap();
                let url = format!("http://{}/v1/chat/completions", server.listen);
                let bearer = crate::cloud_config::hex(&[1u8; 32]);
                let http = reqwest::Client::builder().no_proxy().build().unwrap();
                let asked = |bytes: usize| {
                    let frame = r#"{"model":"m","messages":[{"role":"user","content":""}]}"#;
                    let text = "x".repeat(bytes - frame.len());
                    let body = frame.replace(r#""content":"""#, &format!(r#""content":"{text}""#));
                    assert_eq!(body.len(), bytes);
                    http.post(&url)
                        .bearer_auth(&bearer)
                        .header("content-type", "application/json")
                        .body(body)
                        .send()
                };
                let over = asked(LIMIT + 1).await.unwrap();
                assert_eq!(over.status(), StatusCode::PAYLOAD_TOO_LARGE);
                assert_eq!(st.in_line(), 0, "a body past the limit took a place");
                assert!(!st.lost(), "a body past the limit reached the TD");
                let at = asked(LIMIT).await.unwrap();
                assert_eq!(at.status(), StatusCode::BAD_GATEWAY, "sent on to the TD");
                let _ = at.text().await;
                assert!(st.lost());
                for _ in 0..100 {
                    if st.in_line() == 0 {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                assert_eq!(st.in_line(), 0, "the place of an answered request kept");
                server.stop().await;
            }

            /// V9. A client that no longer reads: the 30 s write stall abandons
            /// its stream and closes the TD's connection; `LocalServer::stop`
            /// returns after 5 s instead of waiting for that connection forever.
            #[tokio::test]
            async fn stopping_never_waits_more_than_5_s_for_a_client_that_does_not_read() {
                let id = identity();
                let (st, fatal) = state(&id);
                let clock = FakeClock::new();
                let mut td = Td::new();
                let mut steps = vec![td.role()];
                for _ in 0..(CLIENT_QUEUE + 4) {
                    steps.push(td.delta("z"));
                }
                steps.push(Step::Hang);
                let run = launch(&st, &clock, steps, false);
                settle().await;
                let reads = run.seen.reads.load(SeqCst);
                assert!(
                    reads <= CLIENT_QUEUE + 2,
                    "the relay waits on the client: {reads}"
                );
                assert!(!run.task.is_finished());
                clock.advance(WRITE_STALL.checked_sub(Duration::from_secs(1)).unwrap());
                settle().await;
                assert!(!run.task.is_finished(), "not before 30 s");
                clock.advance(Duration::from_secs(1));
                settle().await;
                assert!(run.task.is_finished(), "abandoned at 30 s");
                assert!(run.seen.closed(), "the TD's connection is closed");
                assert!(!st.lost() && fatal.borrow().is_none());

                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let addr = listener.local_addr().unwrap();
                let app = Router::new().route("/", get(|| async { Body::new(Endless) }));
                let server = serve(listener, addr, app, Some(st.clone()));
                let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
                use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
                client
                    .write_all(format!("GET / HTTP/1.1\r\nHost: {addr}\r\n\r\n").as_bytes())
                    .await
                    .unwrap();
                // The answer has begun, so its connection is open at the stop: the
                // client reads one byte of it and no more.
                tokio::time::timeout(Duration::from_secs(30), client.read_u8())
                    .await
                    .expect("the answer begins within 30 s")
                    .unwrap();
                let t0 = std::time::Instant::now();
                server.stop().await;
                let waited = t0.elapsed();
                assert!(
                    waited >= STOP_WAIT.checked_sub(Duration::from_millis(100)).unwrap(),
                    "the connection was still open: {waited:?}"
                );
                assert!(waited < STOP_WAIT + Duration::from_secs(2), "{waited:?}");
                assert!(st.is_stopping(), "stop tells the streams first");
                assert_eq!(STOP_WAIT, Duration::from_secs(5));
                drop(client);
            }

            /// SECURITY (availability of the relay, its memory): a request takes
            /// its place at its head, before a byte of its body is read, and the
            /// next one past the line is told busy at once, its body unread.
            /// Over the real endpoint, one lane: 65 senders (the lane and its 64
            /// waiters) announce 2 MiB each, the most of `/v1/chat/completions`,
            /// and send no byte of it: none is answered, and the 65 places are
            /// taken. A chunked sealed request and a request of one byte are
            /// each told busy at once (the relay's busy 503, `Retry-After: 5`,
            /// `code: "busy"`), and take no place. 30 s after their heads, not
            /// before, the 65 are answered 408 and their connections closed, and
            /// every place is back; then a whole body of 2 MiB is read and sent
            /// on (502: no TD here). The clock is paused once the heads are in.
            /// Until 2026-12-13 a request took its place once its body was
            /// checked, and the bytes it announced were counted apart, in a
            /// budget of 256 MiB: a request waited for its body and its check
            /// outside the line, one more per caller.
            #[tokio::test]
            async fn a_request_takes_its_place_at_its_head_and_one_past_the_line_is_busy_at_once() {
                const LIMIT: usize = 2 * 1024 * 1024;
                let within = crate::server::BODY_TIMEOUT;
                let places = line_places(1);
                assert_eq!(places, 65);
                let (st, _fatal) = state(&identity());
                let server = start(st.clone(), "127.0.0.1:0").await.unwrap();
                let addr = server.listen;
                let asked = Instant::now();
                let mut held = Vec::new();
                for _ in 0..places {
                    held.push(sending(addr, "/v1/chat/completions", LIMIT, 0).await);
                }
                in_line_becomes(&st, places, "the heads of 2 MiB").await;
                for (n, sock) in held.iter().enumerate() {
                    assert!(
                        unanswered(sock),
                        "sender {n} of {places}, in the line, was answered"
                    );
                }
                let sealed = sending_chunked(addr, "/v2/e2e/chat").await;
                told_busy_at_once(sealed, "a chunked sealed request past the line").await;
                let past = sending(addr, "/v1/chat/completions", 1, 0).await;
                told_busy_at_once(past, "a request of one byte past the line").await;
                assert_eq!(st.in_line(), places, "a request told busy took a place");

                // The clock paused and moved by the relay's timers alone: just
                // before the first head's 30 s nothing is answered, a second
                // after the last head's every sender is.
                tokio::time::pause();
                let paused = Instant::now();
                tokio::time::sleep_until(asked + within - Duration::from_millis(100)).await;
                for (n, sock) in held.iter().enumerate() {
                    assert!(unanswered(sock), "sender {n} answered before its 30 s");
                }
                tokio::time::sleep_until(paused + within + Duration::from_secs(1)).await;
                tokio::time::resume();
                for (n, sock) in held.iter_mut().enumerate() {
                    let (text, closed) = answer_and_close(sock).await;
                    assert!(
                        text.starts_with("HTTP/1.1 408"),
                        "sender {n}, its body held back, not cut 31 s after its head: {text}"
                    );
                    assert!(closed, "sender {n}: its connection still open");
                }
                in_line_becomes(&st, 0, "after the bodies were cut").await;
                assert!(!st.lost(), "a body not whole reached the TD");

                // The places are back: a whole large body is read and sent on.
                let frame = r#"{"model":"m","messages":[{"role":"user","content":""}]}"#;
                let text = "x".repeat(LIMIT - frame.len());
                let body = frame.replace(r#""content":"""#, &format!(r#""content":"{text}""#));
                let resp = reqwest::Client::builder()
                    .no_proxy()
                    .build()
                    .unwrap()
                    .post(format!("http://{addr}/v1/chat/completions"))
                    .bearer_auth(crate::cloud_config::hex(&[1u8; 32]))
                    .header("content-type", "application/json")
                    .body(body)
                    .send()
                    .await
                    .unwrap();
                assert_eq!(resp.status(), StatusCode::BAD_GATEWAY, "sent on to the TD");
                let _ = resp.text().await;
                in_line_becomes(&st, 0, "after the last answer").await;
                server.stop().await;
            }
        }
    }
}

#[cfg(test)]
mod thinking_tests {
    use serde_json::json;

    /// The relay refuses thinking on, by name, before anything leaves; off
    /// is what it serves anyway.
    #[test]
    fn the_relay_refuses_thinking_on_and_serves_it_off() {
        let ask = |on: bool| {
            super::asks(
                json!({"messages": [{"role": "user", "content": "hi"}],
                    "chat_template_kwargs": {"enable_thinking": on}}),
                None,
                "",
            )
        };
        match ask(true) {
            Err((status, said)) => {
                assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
                assert_eq!(said, super::RELAY_NO_THINKING);
            }
            Ok(_) => panic!("thinking went through the relay"),
        }
        assert!(ask(false).is_ok());
    }

    /// The relay refuses `reasoning_effort` by name, whatever its value,
    /// `null` included, before anything leaves, as before gpt-oss was served:
    /// an invalid request never leaves the relay, and no model but gpt-oss
    /// applies an effort (the relay refuses a gpt-oss session apart).
    #[test]
    fn the_relay_refuses_a_reasoning_effort_before_anything_leaves() {
        for effort in [json!("low"), json!("high"), json!(null), json!("x")] {
            let asked = super::asks(
                json!({"messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": effort}),
                None,
                "",
            );
            match asked {
                Err((status, said)) => {
                    assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{effort}");
                    assert_eq!(said, crate::harmony::NO_REASONING_EFFORT, "{effort}");
                }
                Ok(_) => panic!("{effort}: an effort went through the relay"),
            }
        }
    }
}
