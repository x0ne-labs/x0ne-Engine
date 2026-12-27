//! The TD's side of a caller-sealed stream (docs/sdk-e2e.md, step 6): the
//! chunked OHTTP response (draft-ietf-ohai-chunked-ohttp-08) a carrier sees
//! as chunks of one size, one per tick of the session's cadence
//! (`x0ne_sdk::attest::E2eStream`, L bytes every T), the first T after the
//! request, whatever the text, the model's speed or the outcome:
//!
//! - every chunk carries L bytes of plaintext (`x0ne_sdk::sealed_stream::Framer`):
//!   SSE events queued whole, at most one new event of text per tick and
//!   only while the queue is under a chunk's room, then line feeds; a
//!   generation faster than a chunk per tick waits in the queue, unseen;
//! - the last chunk, of 16384 bytes, goes at the first count of chunks that
//!   is a power of two, 16 at least, once the answer is out: the receipt
//!   and `[DONE]`, an error event, or a refusal's JSON error. Refused before
//!   the model (a bad request, a full queue, a session about to end), the
//!   answer is a status and its JSON error at 16 chunks; failed after it
//!   was admitted, an error event in a 200, at the next size. Over a model
//!   that keeps a line of its own (a session batch) the stream begins only
//!   once the model has decided of the request (`server::sealed_stream_start`):
//!   in its lane, the 200; refused in the line, its status (503 with
//!   `retry-after` when the line is full or the wait in it ended, 413 past
//!   the class), never an error event in a 200. Its first chunk then leaves
//!   on the first tick, counted from the one after the request, at or after
//!   that decision: its time tells how long the request waited;
//! - a stream is [`cap`](crate::e2e_stream::cap) chunks at most: past the 15 minutes the relay
//!   waits, or past the session's end less the relay's 60 s, it ends at its
//!   cap with an error event, its generation cancelled: no receipt is ever
//!   signed for a stream past the session's end.
//!
//! A stream its carrier meters ([`SealedStream::metered`](crate::e2e_stream::SealedStream::metered))
//! is the same chunks at the same ticks, each in a frame of
//! `x0ne_sdk::metered`, its usage record in the write of the last: 5 bytes
//! more a chunk and 273 at the end, whatever the outcome, by which the host
//! sees that it is metered.
//!
//! What stays visible to the host: the time the request came, the size
//! bucket of the question, the count of chunks (a power of two, so the
//! answer's duration to within a factor of two, its length too when the
//! text sets the count), the model's turn, which ends on the stream's own
//! clock at that same count of chunks ([`TurnEnd`](crate::e2e_stream::TurnEnd),
//! which says where it tells more), and a reader that leaves.
//!
//! No log macro in this file: it handles the text of the answer.

use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use hyper::body::{Body, Bytes, Frame};
use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::Instant;
use x0ne_sdk::attest::E2eStream;
use x0ne_sdk::metered;
use x0ne_sdk::ohttp::ChunkedResponseWriter;
use x0ne_sdk::sealed_stream::{self, Framer, MIN_CHUNKS};

use crate::openai::error::ApiError;
use crate::stream::{
    Broken, Cadence, Event, Finale, Shape, INTERNAL, PREPARE_AHEAD, STALL, STALLED, TOO_LONG,
};

/// How a caller-sealed stream starts.
pub enum Start {
    /// Refused before the model: a status and its JSON error.
    Refused(ApiError),
    /// Admitted: the generation's events and the stream's shape. `started`:
    /// the start has read the generation's [`Event::Started`] from `rx`
    /// already: it waited for it, over a model that keeps a line of its
    /// own, and chose the 200 with the request in its lane.
    Running {
        rx: UnboundedReceiver<Event>,
        shape: Shape,
        started: bool,
    },
}

/// The session's cadence in the SDK's type: the config's, or the default.
pub fn cadence_of(config: &crate::cloud_config::CloudConfig) -> E2eStream {
    config.e2e_stream.map_or(E2eStream::DEFAULT, |c| E2eStream {
        chunk_bytes: c.chunk_bytes,
        tick_ms: c.tick_ms,
    })
}

/// The most chunks a stream may take before its session's end: the SDK's
/// bound, which the caller reads it under.
pub use x0ne_sdk::sealed_stream::cap;

/// A sealed stream's turn (the model, and the queue place: a request that
/// finds it taken is a busy 503), ended on the stream's own clock, which
/// starts when the stream builds its first chunk, not when its request
/// came, and which a chunk built late moves (`stream::Clock`):
///
/// - kept as the generation's last event goes, the turn ends when the
///   clock sends chunk N, the later of two powers of two: the stream's own
///   count of chunks, projected as the turn is kept from what the stream
///   holds (the chunks built, the text still queued at the stream's chunk
///   size, the end), and the first, [`MIN_CHUNKS`] at least, past the
///   chunks built and at or after the chunk the clock builds once the turn
///   is kept. For a reader that reads, N is its last chunk, and the turn
///   ends as that chunk leaves. A turn that ends before the stream has
///   built chunk N (a reader that stops reading, chunks built late) holds
///   the stream to N chunks at least: the stream counts the chunks its turn
///   does, its body polled or not;
/// - a stream that ends before its generation (cut at its cap, its
///   generation silent for [`STALL`]) holds the turn until the generation
///   is over, then to the second of those chunks, or, past the cap, to the
///   generation's end, which its chunks do not show;
/// - a refusal's queue place is kept at once, and ends as a 16-chunk
///   answer's turn.
///
/// `supervise` keeps the turn ([`TurnEnd::keeping`]) and tells it what the
/// generation sent ([`Keeping::ends`]); the body builds each chunk under it,
/// and tells it when its last leaves ([`SealedStream::ending`]).
///
/// A stream that waits for its place in a model's own line does not know
/// when its clock starts ([`TurnEnd::unanchored`]): a turn kept meanwhile (a
/// refusal the line decided) is held, and ends on the stream's clock once
/// that clock is set ([`TurnEnd::begins`]).
///
/// SECURITY: to project the stream's count the turn keeps private copies:
/// of the stream's plan (its queue, its text not yet queued) and of what
/// the generation sent. It keeps them only while a chunk built later could
/// change the count, and never past the body: once the last chunk is built
/// or the count is final they are let go, and the drop of the stream's body
/// (`TurnEnd::left`) ends them at once, the turn kept or not. What holds
/// the turn's time from then on is counts alone: the chunk it ends at, the
/// same as with the copies kept.
#[derive(Clone)]
pub struct TurnEnd(std::sync::Arc<std::sync::Mutex<Ending>>);

/// What a [`TurnEnd`] knows of its stream.
struct Ending {
    tick: Duration,
    cap: u64,
    /// Chunks built, the last aside.
    built: u64,
    /// When the stream's clock builds the next chunk.
    next: Instant,
    /// The last chunk, once built: its number, and whether the turn was
    /// kept by then.
    last: Option<(u64, bool)>,
    turn: Option<crate::padding::Turn>,
    /// When the turn was kept.
    kept: Option<Instant>,
    /// What the stream held after the latest chunk it built, and whether it
    /// still heard its generation: a copy of its queued text, kept until
    /// the count is final.
    plan: Option<(Plan, bool)>,
    /// What the generation sent, as the turn was kept.
    rest: Option<Rest>,
    /// The stream's count of chunks, projected from `plan` and `rest`, and
    /// whether `plan` had heard the generation's end: then it is final.
    count: Option<(u64, bool)>,
    /// The chunk the turn ended at, on the clock, before the stream built
    /// its last: the stream ends there at the earliest.
    floor: u64,
    /// Whether the stream's clock is set (`next`, `cap`): until then no
    /// turn ends on it ([`TurnEnd::unanchored`]).
    begun: bool,
    /// The stream's body is dropped ([`TurnEnd::left`]): it builds no other
    /// chunk, and no copy of its text is kept from then on.
    left: bool,
}

impl Ending {
    /// When the stream's clock sends chunk `n`, past those built, if it
    /// keeps its time from here: built at its tick, sent [`PREPARE_AHEAD`]
    /// after (`stream::Clock`).
    fn sends(&self, n: u64) -> Instant {
        let ahead = n.saturating_sub(self.built.saturating_add(1));
        self.next
            + self
                .tick
                .saturating_mul(u32::try_from(ahead).unwrap_or(u32::MAX))
            + PREPARE_AHEAD
    }

    /// The first chunk the stream's clock builds at or after `at`.
    fn chunk_at(&self, at: Instant) -> u64 {
        let late = at.saturating_duration_since(self.next).as_nanos();
        let ticks = late.div_ceil(self.tick.as_nanos().max(1));
        self.built
            .saturating_add(1)
            .saturating_add(u64::try_from(ticks).unwrap_or(u64::MAX))
    }

    /// When the kept turn ends, unless the last chunk ends it first, and the
    /// chunk the clock sends then (0: none, past the cap).
    fn end(&self) -> Option<(Instant, u64)> {
        if !self.begun {
            return None;
        }
        self.turn.as_ref()?;
        let kept = self.kept?;
        let (past, count) = match self.last {
            Some((n, true)) => return Some((self.sends(n), n)),
            Some((n, false)) => (n.saturating_add(1), 0),
            None => (
                self.built.saturating_add(1),
                self.count.map_or(0, |(n, _)| n),
            ),
        };
        let n = self.chunk_at(kept).max(past).max(MIN_CHUNKS).max(count);
        match n.checked_next_power_of_two() {
            Some(n) if n <= self.cap => Some((self.sends(n), n)),
            _ => Some((kept, 0)),
        }
    }

    /// Projects the stream's count once the turn is kept, again at each
    /// chunk built until the plan has heard the generation's end; then lets
    /// the copies go.
    ///
    /// SECURITY: no copy of the stream's text outlives what it counts for.
    /// The last chunk built, or the count final: there is nothing left to
    /// project, and what the generation sent, told after that, is not kept.
    /// The body dropped ([`TurnEnd::left`]): no chunk is built after it, so
    /// the count projected then is final and the copies go with it; before
    /// the turn is kept, the plan is cut to what it counts
    /// ([`Plan::counts_only`]) until the turn is, and what the generation
    /// sent is counted as it is told and not kept. The count is the one the
    /// copies gave, kept as they were.
    fn project(&mut self) {
        if self.last.is_some() || matches!(self.count, Some((_, true))) {
            self.plan = None;
            self.rest = None;
            return;
        }
        let Some((plan, listening)) = &mut self.plan else {
            if self.kept.is_some() {
                self.count = None;
            }
            // No plan comes after the body: nothing to count this on.
            if self.left {
                self.rest = None;
            }
            return;
        };
        let heard = !*listening || plan.finale.is_some() || plan.failure.is_some();
        if self.kept.is_none() {
            // Not kept yet: the plan waits for what the generation sent. A
            // plan that heard the end counts by itself, now; another keeps
            // its counts and none of its text.
            if self.left && heard {
                self.count = plan.clone().last_chunk(None).map(|n| (n, true));
                self.plan = None;
            } else if self.left {
                plan.counts_only();
            }
            return;
        }
        self.count = None;
        let rest = match &self.rest {
            _ if heard => None,
            Some(rest) => Some(rest),
            None => {
                if self.left {
                    self.plan = None;
                }
                return;
            }
        };
        let last = heard || self.left;
        self.count = plan.clone().last_chunk(rest).map(|n| (n, last));
        if last {
            self.plan = None;
            self.rest = None;
        }
    }
}

impl TurnEnd {
    /// The turn of a stream whose clock builds its first chunk at `first`,
    /// then one every `tick`, `cap` chunks at most.
    pub fn new(first: Instant, tick: Duration, cap: u64) -> Self {
        Self(std::sync::Arc::new(std::sync::Mutex::new(Ending {
            tick,
            cap: cap.max(MIN_CHUNKS),
            built: 0,
            next: first,
            last: None,
            turn: None,
            kept: None,
            plan: None,
            rest: None,
            count: None,
            floor: 0,
            begun: true,
            left: false,
        })))
    }

    /// The turn of a stream whose clock is not set yet: one that waits for
    /// its place in a model's own line before it begins. A turn kept
    /// meanwhile is held, not ended; [`TurnEnd::begins`] sets the clock.
    pub fn unanchored(tick: Duration, cap: u64) -> Self {
        let end = Self::new(Instant::now(), tick, cap);
        end.lock().begun = false;
        end
    }

    /// The stream's clock builds its first chunk at `first`, `cap` chunks
    /// at most: a turn kept before, or after, ends on that clock.
    pub fn begins(&self, first: Instant, cap: u64) {
        self.update(|e| {
            e.next = first;
            e.cap = cap.max(MIN_CHUNKS);
            e.begun = true;
        });
    }

    /// Keeps `turn` now: a refusal's place at once, an answer's turn as its
    /// generation's last event goes. Once per stream: a second turn kept
    /// drops the first, which gives its places back at its own end, as any
    /// `padding::Turn` dropped does.
    pub fn keep(&self, turn: crate::padding::Turn) {
        self.keep_with(turn, None);
    }

    fn keep_with(&self, turn: crate::padding::Turn, rest: Option<Rest>) {
        self.update(|e| {
            e.turn = Some(turn);
            e.kept = Some(Instant::now());
            e.rest = rest;
        });
    }

    /// Keeps `turn` when the guard is dropped: as the generation's last
    /// event goes, or as a panic unwinds.
    pub fn keeping(&self, turn: crate::padding::Turn) -> Keeping {
        Keeping {
            turn: Some((turn, self.clone())),
            rest: None,
        }
    }

    /// The body holds `plan`, `listening` still to its generation, before
    /// its first chunk.
    fn holds(&self, plan: &Plan, listening: bool) {
        self.update(|e| e.plan = Some((plan.clone(), listening)));
    }

    /// Builds the body's next chunk from `plan`, `listening` still to its
    /// generation, its clock to build the one after at `next`. Under the
    /// lock: a turn that ended on the clock first holds the stream to its
    /// chunk, and one not ended yet hears of the chunk before it can end.
    fn build(
        &self,
        plan: &mut Plan,
        listening: bool,
        next: Instant,
    ) -> Result<(Vec<u8>, bool), Broken> {
        self.update(|e| {
            plan.floor = e.floor;
            let chunk = plan.step();
            match &chunk {
                Ok((_, true)) => {
                    e.last = Some((plan.built, e.kept.is_some()));
                    e.plan = None;
                    e.rest = None;
                }
                Ok((_, false)) => {
                    e.built = plan.built;
                    e.next = next;
                    if !matches!(e.count, Some((_, true))) {
                        let listening = listening && plan.failure.is_none();
                        e.plan = Some((plan.clone(), listening));
                    }
                }
                Err(_) => {}
            }
            chunk
        })
    }

    /// SECURITY: the stream's body is dropped, read to its end or not (a
    /// reader gone, its connection closed): it builds no other chunk. The
    /// turn lets go, now, of its copies of the stream's text and of what
    /// the generation sent, and keeps none told after ([`Ending::project`]);
    /// it ends at the chunk it would have ended at.
    fn left(&self) {
        self.update(|e| e.left = true);
    }

    /// The last chunk leaves: a turn kept before it was built ends now.
    fn sent_last(&self) {
        let turn = {
            let mut e = self.lock();
            if matches!(e.last, Some((_, true))) {
                e.turn.take()
            } else {
                None
            }
        };
        if let Some(turn) = turn {
            turn.end_at(Instant::now());
        }
    }

    /// Applies `change` and projects the count again, then watches the
    /// turn's end again if it came earlier: kept, or its clock found later
    /// than it was told.
    fn update<R>(&self, change: impl FnOnce(&mut Ending) -> R) -> R {
        let (changed, earlier) = {
            let mut e = self.lock();
            let before = e.end().map(|(at, _)| at);
            let changed = change(&mut e);
            e.project();
            let earlier = match (before, e.end().map(|(at, _)| at)) {
                (None, Some(_)) => true,
                (Some(before), Some(after)) => after < before,
                _ => false,
            };
            (changed, earlier)
        };
        if earlier {
            self.watch();
        }
        changed
    }

    /// Gives the kept turn back at its end: a task that sleeps to it, and
    /// again while it moves later. Without a runtime, the last clone
    /// dropped gives it back, as a `Turn` dropped does.
    fn watch(&self) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let end = self.clone();
        runtime.spawn(async move {
            loop {
                let at = {
                    let mut e = end.lock();
                    match e.end() {
                        None => return,
                        Some((at, _)) if at > Instant::now() => at,
                        Some((at, n)) => {
                            let turn = e.turn.take();
                            e.floor = n;
                            drop(e);
                            if let Some(turn) = turn {
                                turn.end_at(at);
                            }
                            return;
                        }
                    }
                };
                tokio::time::sleep_until(at).await;
            }
        });
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Ending> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(test)]
impl TurnEnd {
    /// Whether the turn keeps `needle` in a copy of its stream's text: what
    /// the generation sent, the text the stream's plan had not queued, or
    /// that plan's queue, read as its chunks would carry it.
    fn keeps_text(&self, needle: &[u8]) -> bool {
        let has = |hay: &[u8]| hay.windows(needle.len()).any(|w| w == needle);
        let e = self.lock();
        if e.rest
            .as_ref()
            .is_some_and(|rest| has(rest.text.as_bytes()))
        {
            return true;
        }
        let Some((plan, _)) = &e.plan else {
            return false;
        };
        if has(plan.pending.as_bytes()) {
            return true;
        }
        let Some(mut framer) = plan.framer.clone() else {
            return false;
        };
        while framer.queued() > 0 {
            match framer.chunk() {
                Ok(chunk) if has(&chunk) => return true,
                Ok(_) => {}
                Err(_) => return false,
            }
        }
        false
    }
}

/// What a generation sent its stream, as `supervise` knows it once the
/// generation is over.
struct Rest {
    started: bool,
    /// All its text, zeroed when dropped.
    text: crate::wiped::Text,
    /// The event it ends with; none when cancelled, its channel closed.
    last: Option<Event>,
}

/// A turn its [`TurnEnd`] keeps when this is dropped
/// ([`TurnEnd::keeping`]).
pub struct Keeping {
    turn: Option<(crate::padding::Turn, TurnEnd)>,
    rest: Option<Rest>,
}

impl Keeping {
    /// The generation is over: it `started` or not, sent `text`, and ends
    /// with `last` (none: cancelled). The turn, once kept, counts what the
    /// stream has not heard of it yet.
    pub fn ends(&mut self, started: bool, text: crate::wiped::Text, last: Option<&Event>) {
        self.rest = Some(Rest {
            started,
            text,
            last: last.cloned(),
        });
    }
}

impl Drop for Keeping {
    fn drop(&mut self) {
        if let Some((turn, end)) = self.turn.take() {
            end.keep_with(turn, self.rest.take());
        }
    }
}

fn json(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())
}

/// OpenAI's SSE chunks of one stream, unpadded: the chunk pads.
#[derive(Clone)]
struct Events {
    /// `data: {"id":…,"model":…,"choices":[{"index":0,"delta":`
    head: String,
    /// `data: {"id":…,"model":…,"choices":[],"usage":` when asked.
    usage_head: Option<String>,
}

impl Events {
    fn new(shape: &Shape) -> Self {
        let common = format!(
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":",
            json(&shape.id),
            shape.created,
            json(&shape.model)
        );
        Self {
            head: format!("{common}[{{\"index\":0,\"delta\":"),
            usage_head: shape
                .include_usage
                .then(|| format!("{common}[],\"usage\":")),
        }
    }

    fn role(&self) -> String {
        format!(
            "{}{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n",
            self.head
        )
    }

    /// SECURITY: written in one buffer of its size, zeroed when dropped
    /// ([`crate::wiped`]). The framer's and the sealing's copies are theirs.
    fn content(&self, text: &str) -> crate::wiped::Buf<u8> {
        const CLOSE: &[u8] = b"},\"finish_reason\":null}]}\n\n";
        let open = b"{\"content\":";
        // Each character escaped as JSON writes it, at most 6 bytes.
        let room = self.head.len() + open.len() + 2 + 6 * text.len() + CLOSE.len();
        let mut event = crate::wiped::Buf::new(Vec::with_capacity(room));
        crate::wiped::extend(&mut event, self.head.as_bytes());
        crate::wiped::extend(&mut event, open);
        if serde_json::to_writer(crate::wiped::Writer(&mut event), text).is_err() {
            crate::wiped::extend(&mut event, b"\"\"");
        }
        crate::wiped::extend(&mut event, CLOSE);
        event
    }

    /// The final chunk with its receipt, the usage chunk if asked, `[DONE]`.
    fn last(&self, finale: &Finale) -> String {
        let mut out = format!(
            "{}{{}},\"finish_reason\":{}}}],\"x0ne\":{}}}\n\n",
            self.head,
            json(finale.finish_reason),
            finale.x0ne_json
        );
        if let Some(usage_head) = &self.usage_head {
            let (p, c) = (finale.prompt_tokens, finale.completion_tokens);
            out.push_str(&format!(
                "{usage_head}{{\"prompt_tokens\":{p},\"completion_tokens\":{c},\"total_tokens\":{}}}}}\n\n",
                u64::from(p) + u64::from(c)
            ));
        }
        out.push_str("data: [DONE]\n\n");
        out
    }
}

/// The error event that ends a 200: `message`, and `status` for a refusal
/// the model made once admitted (a prompt past its context).
fn error_event(message: &str, status: Option<u16>) -> Vec<u8> {
    let status = status.map_or(String::new(), |s| format!(",\"status\":{s}"));
    format!(
        "data: {{\"error\":{{\"message\":{},\"type\":\"x0ne_engine\",\"code\":\"generation_failed\"{status}}}}}\n\n",
        json(message)
    )
    .into_bytes()
}

/// What a stream builds from here, its clock aside: its queue, the text
/// still to queue, how it ends. The body builds from it; its turn projects
/// the stream's count from a copy ([`TurnEnd`]).
#[derive(Clone)]
struct Plan {
    tick: E2eStream,
    framer: Option<Framer>,
    events: Option<Events>,
    /// Text not yet queued: zeroed when dropped and when it grows.
    pending: crate::wiped::Text,
    finale: Option<Box<Finale>>,
    /// What ends the stream instead of its receipt: an error event, or
    /// nothing after a refusal's body.
    failure: Option<Vec<u8>>,
    started: bool,
    /// Bytes of text heard from the generation.
    heard_text: usize,
    /// Chunks built so far, the one being built included.
    built: u64,
    cap: u64,
    /// The chunk the stream ends at the earliest: its turn's ([`TurnEnd`]).
    floor: u64,
}

/// The framer of a stream that runs: a 200 of server-sent events.
fn stream_framer(tick: E2eStream) -> Framer {
    Framer::new(tick, 200, "text/event-stream", &[])
}

impl Plan {
    /// SECURITY: lets go of every byte of the answer's text this plan
    /// holds, and keeps what counts, for the turn of a stream whose body is
    /// dropped before its generation is over ([`Ending::project`]): a plan
    /// that runs and has heard neither its generation's end nor a failure.
    /// The text not yet queued is dropped, zeroed, and where it began in
    /// the generation's text is kept instead (`heard_text` moves back to
    /// it): [`Plan::last_chunk`] hears it again from what the generation
    /// sent. The queue, which holds whole events of text, becomes as many
    /// line feeds once its head is written; before any chunk is built it
    /// holds no text. The count projected from what is left is the count
    /// the plan gave: a chunk is built from how many bytes are queued, and
    /// from the text not yet queued, which is the same text.
    fn counts_only(&mut self) {
        self.heard_text = self.heard_text.saturating_sub(self.pending.len());
        self.pending = crate::wiped::Text::default();
        let queued = match &self.framer {
            Some(framer) if self.built > 0 => framer.queued(),
            _ => return,
        };
        // Its head written, as the first chunk built wrote this one's. (A
        // cadence too small for the head built no chunk at all: no queue
        // is kept then, and no count comes of it.)
        let mut blank = stream_framer(self.tick);
        self.framer = blank.chunk().ok().map(|_| {
            blank.push(&vec![sealed_stream::FILL; queued]);
            blank
        });
    }

    /// Ends the stream with `event`: the text not queued is dropped. The
    /// queue stays: it holds whole events, some maybe half sent.
    fn fail(&mut self, event: Vec<u8>) {
        if self.failure.is_none() {
            self.failure = Some(event);
        }
        self.pending.clear();
        self.finale = None;
    }

    /// One event of the generation, heard.
    fn hear(&mut self, event: Event) {
        match event {
            Event::Started => {
                self.started = true;
                if let (Some(f), Some(e)) = (self.framer.as_mut(), &self.events) {
                    f.push(e.role().as_bytes());
                }
            }
            Event::Delta(text) => {
                self.heard_text = self.heard_text.saturating_add(text.len());
                crate::wiped::push_str(&mut self.pending, &text);
            }
            // Never sent here: the sealed stream refuses thinking
            // (`server::sealed_stream_start`).
            Event::Reasoning(_) => self.fail(error_event(INTERNAL, None)),
            Event::Final(finale) => self.finale = Some(finale),
            Event::Failed(status, message) => {
                self.fail(error_event(&message, Some(status.as_u16())));
            }
            // A model's busy refusal: the 503 it is, in the stream's error.
            Event::Busy(message) => self.fail(error_event(message, Some(503))),
            Event::Error(message) => self.fail(error_event(message, None)),
        }
    }

    /// The generation's channel closed: without its end, an error.
    fn closed(&mut self) {
        if self.finale.is_none() {
            self.fail(error_event(INTERNAL, None));
        }
    }

    /// What the last chunk would carry now: the error event, a refusal's
    /// nothing, or the receipt once the text is all queued.
    fn tail(&self) -> Option<Vec<u8>> {
        if let Some(event) = &self.failure {
            return Some(event.clone());
        }
        let (finale, events) = (self.finale.as_ref()?, self.events.as_ref()?);
        self.pending
            .is_empty()
            .then(|| events.last(finale).into_bytes())
    }

    /// The next chunk's plaintext, and whether it is the last.
    fn step(&mut self) -> Result<(Vec<u8>, bool), Broken> {
        self.built = self.built.saturating_add(1);
        // One event of text per tick, and only while the queue is short:
        // the rest waits here, where the carrier does not see it.
        let framer = self.framer.as_ref().ok_or(Broken)?;
        if self.events.is_some()
            && self.failure.is_none()
            && !self.pending.is_empty()
            && framer.queued() < framer.room()
        {
            let room = self.tick.chunk_bytes as usize;
            let text = crate::stream::take_fitting(&mut self.pending, room);
            match (&self.events, self.framer.as_mut()) {
                (Some(events), Some(framer)) if !text.is_empty() => {
                    framer.push(&events.content(&text));
                }
                // A character wider than a chunk's room: never from a model.
                _ => self.fail(error_event(crate::stream::FRAME_SIZE, None)),
            }
        }
        let may_end = sealed_stream::may_end_at(self.built, self.cap) && self.built >= self.floor;
        let framer = self.framer.as_ref().ok_or(Broken)?;
        let ready = self.tail().filter(|t| framer.fits_last(t.len()));
        let tail = match ready {
            Some(tail) if may_end => Some(tail),
            _ if self.built >= self.cap => {
                self.fail(error_event(TOO_LONG, None));
                self.tail()
            }
            _ => None,
        };
        let framer = self.framer.take().ok_or(Broken)?;
        match tail {
            Some(tail) => Ok((framer.last(&tail).map_err(|_| Broken)?, true)),
            None => {
                let mut framer = framer;
                let pt = framer.chunk().map_err(|_| Broken)?;
                self.framer = Some(framer);
                Ok((pt, false))
            }
        }
    }

    /// The number of the stream's last chunk, once it has heard `rest` (all
    /// of it before its next chunk, as a generation over has sent it) and
    /// its generation's channel has closed. `None` if a chunk would not
    /// build.
    fn last_chunk(mut self, rest: Option<&Rest>) -> Option<u64> {
        if let Some(rest) = rest.filter(|_| self.failure.is_none()) {
            if rest.started && !self.started {
                self.hear(Event::Started);
            }
            let text = rest.text.get(self.heard_text..)?;
            if !text.is_empty() {
                self.hear(Event::Delta(crate::wiped::text(text)));
            }
            if let Some(last) = &rest.last {
                self.hear(last.clone());
            }
        }
        if self.failure.is_none() {
            self.closed();
        }
        loop {
            if self.step().ok()?.1 {
                return Some(self.built);
            }
        }
    }
}

/// Signs a metered stream's usage record, once: given the final `x0ne` block
/// of a stream that ends on its receipt, `None` for one that ends without,
/// the value of its record; `None` when it cannot sign one.
pub type Meter = Box<dyn FnOnce(Option<&str>) -> Option<String> + Send>;

/// The body of one caller-sealed stream, read by hyper one chunk at a time.
pub struct SealedStream<C: Cadence> {
    cadence: C,
    writer: Option<ChunkedResponseWriter>,
    plan: Plan,
    rx: Option<UnboundedReceiver<Event>>,
    heard: Option<Instant>,
    prepared: Option<(Bytes, bool)>,
    ended: bool,
    _place: Option<tokio::sync::OwnedSemaphorePermit>,
    /// The stream's turn, told what the stream holds at each chunk built,
    /// and when the last leaves.
    turn: Option<TurnEnd>,
    /// Signs the stream's usage record, when its carrier meters it: the
    /// body is framed then. Taken as the last chunk is built.
    meter: Option<Meter>,
}

impl<C: Cadence> SealedStream<C> {
    /// `start` answered at cadence `tick`, `cap` chunks at most (a power of
    /// two, [`MIN_CHUNKS`] at least), sealed by `writer`, its chunks timed
    /// by `cadence`.
    pub fn new(
        start: Start,
        tick: E2eStream,
        cap: u64,
        writer: ChunkedResponseWriter,
        cadence: C,
    ) -> Self {
        let mut body = Self {
            cadence,
            writer: Some(writer),
            plan: Plan {
                tick,
                framer: None,
                events: None,
                pending: crate::wiped::Text::default(),
                finale: None,
                failure: None,
                started: false,
                heard_text: 0,
                built: 0,
                cap: cap.max(MIN_CHUNKS),
                floor: 0,
            },
            rx: None,
            heard: None,
            prepared: None,
            ended: false,
            _place: None,
            turn: None,
            meter: None,
        };
        match start {
            Start::Refused(e) => {
                let retry = e.retry_after.map(|s| s.to_string());
                let headers: Vec<(&str, &str)> =
                    retry.iter().map(|s| ("retry-after", s.as_str())).collect();
                let mut framer = Framer::new(tick, e.status.as_u16(), "application/json", &headers);
                framer.push(e.body().to_string().as_bytes());
                body.plan.framer = Some(framer);
                body.plan.failure = Some(Vec::new());
            }
            Start::Running { rx, shape, started } => {
                body.plan.framer = Some(stream_framer(tick));
                body.plan.events = Some(Events::new(&shape));
                // Heard by the start, which waited for it: heard here now.
                if started {
                    body.heard = Some(Instant::now());
                    body.plan.hear(Event::Started);
                }
                body.rx = Some(rx);
            }
        }
        body
    }

    /// The body holds `place`, a place among the open streams, to its end.
    // `_place` is held until the drop, never read.
    #[must_use]
    #[allow(clippy::used_underscore_binding)]
    pub fn holding(mut self, place: Option<tokio::sync::OwnedSemaphorePermit>) -> Self {
        self._place = place;
        self
    }

    /// The body builds each chunk under `turn`, on its clock, which tells
    /// the turn what it holds, and holds the stream to the chunk the turn
    /// ended at, if the turn ended first; it ends the turn as its last
    /// chunk leaves, if the turn was kept before that chunk was built: the
    /// queue place is back before the caller reads the end.
    #[must_use]
    pub fn ending(mut self, turn: TurnEnd) -> Self {
        turn.holds(&self.plan, self.rx.is_some());
        self.turn = Some(turn);
        self
    }

    /// The body leaves in the frames of `x0ne_sdk::metered`, one a chunk,
    /// and its usage record, signed by `meter` as the last chunk is built,
    /// in the write of that chunk, before it: at the same tick and in the
    /// same size whatever the outcome.
    ///
    /// SECURITY: `meter` is given the `x0ne` block the last chunk carries, or
    /// `None` when that chunk carries no receipt, whatever the generation
    /// sent. With no record to send the body breaks before its last chunk:
    /// no whole stream leaves without its record.
    #[must_use]
    pub fn metered(mut self, meter: Meter) -> Self {
        self.meter = Some(meter);
        self
    }

    /// Ends the stream with `event`, its generation cancelled (its channel
    /// closed).
    fn fail(&mut self, event: Vec<u8>) {
        self.plan.fail(event);
        self.rx = None;
    }

    fn drain(&mut self, now: Instant) {
        while let Some(rx) = self.rx.as_mut() {
            match rx.try_recv() {
                Ok(event) => {
                    self.heard = Some(now);
                    self.plan.hear(event);
                    if self.plan.failure.is_some() {
                        self.rx = None;
                    }
                }
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => {
                    self.plan.closed();
                    self.rx = None;
                }
            }
        }
    }

    /// The next chunk's plaintext, and whether it is the last; the clock
    /// builds the one after at `next`.
    fn prepare(&mut self, now: Instant, next: Instant) -> Result<(Vec<u8>, bool), Broken> {
        self.drain(now);
        let plan = &self.plan;
        if plan.failure.is_none()
            && plan.finale.is_none()
            && plan.started
            && self
                .heard
                .is_some_and(|h| now.saturating_duration_since(h) >= STALL)
        {
            self.fail(error_event(STALLED, None));
        }
        let chunk = match &self.turn {
            Some(turn) => turn.build(&mut self.plan, self.rx.is_some(), next),
            None => self.plan.step(),
        };
        if self.plan.failure.is_some() {
            self.rx = None;
        }
        chunk
    }

    /// The chunk built and sealed: its bytes on the wire, and whether it is
    /// the last.
    fn sealed(&mut self, now: Instant, next: Instant) -> Result<(Bytes, bool), Broken> {
        let (pt, last) = self.prepare(now, next)?;
        let bytes = if last {
            self.rx = None;
            self.writer.take().ok_or(Broken)?.last(&pt)
        } else {
            self.writer.as_mut().ok_or(Broken)?.chunk(&pt)
        };
        let bytes = bytes.map_err(|_| Broken)?;
        if self.meter.is_none() {
            return Ok((Bytes::from(bytes), last));
        }
        let mut write = if last { self.record()? } else { Vec::new() };
        write.extend(metered::ohttp_frame(&bytes).map_err(|_| Broken)?);
        Ok((Bytes::from(write), last))
    }

    /// The usage record's frame, once the last chunk is built.
    fn record(&mut self) -> Result<Vec<u8>, Broken> {
        // A failure ends the stream in its receipt's place (`Plan::tail`).
        let ended = self.plan.finale.as_ref();
        let ended = ended.filter(|_| self.plan.failure.is_none());
        let meter = self.meter.take().ok_or(Broken)?;
        let record = meter(ended.map(|f| f.x0ne_json.as_str())).ok_or(Broken)?;
        metered::record_frame(&record).map_err(|_| Broken)
    }
}

/// SECURITY: the body dropped, its turn keeps no copy of the stream's text
/// (`TurnEnd::left`): the turn may outlive it by the whole projected
/// stream.
impl<C: Cadence> Drop for SealedStream<C> {
    fn drop(&mut self) {
        if let Some(turn) = &self.turn {
            turn.left();
        }
    }
}

impl<C: Cadence> Body for SealedStream<C> {
    type Data = Bytes;
    type Error = Broken;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Broken>>> {
        let this = self.get_mut();
        if this.ended {
            return Poll::Ready(None);
        }
        if this.prepared.is_none() {
            let now = std::task::ready!(this.cadence.poll_prepare(cx));
            let tick = Duration::from_millis(u64::from(this.plan.tick.tick_ms));
            let next = this.cadence.next_build().unwrap_or(now + tick);
            match this.sealed(now, next) {
                Ok(chunk) => this.prepared = Some(chunk),
                Err(broken) => {
                    this.ended = true;
                    return Poll::Ready(Some(Err(broken)));
                }
            }
        }
        std::task::ready!(this.cadence.poll_release(cx));
        let Some((chunk, last)) = this.prepared.take() else {
            return Poll::Ready(Some(Err(Broken)));
        };
        this.ended = last;
        if last {
            if let Some(turn) = &this.turn {
                turn.sent_last();
            }
        }
        Poll::Ready(Some(Ok(Frame::data(chunk))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::{Clock, PREPARE_AHEAD};
    use axum::http::StatusCode;
    use sha2::{Digest as _, Sha256};
    use std::time::Duration;
    use tokio::sync::mpsc::{unbounded_channel, UnboundedSender};
    use x0ne_sdk::bhttp::{Part, ResponseReader};
    use x0ne_sdk::e2e::{self, Gateway};
    use x0ne_sdk::ohttp::{self, KeyConfig};

    const T: Duration = Duration::from_millis(100);
    const NOW: u64 = 1_800_000_000;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// The TD's writer and the caller's reader of one chunked exchange.
    fn exchange() -> (ChunkedResponseWriter, ohttp::ChunkedClientResponse) {
        let g = Gateway::from_seed(&[7; 32]);
        let config = KeyConfig::parse(&g.key_config()).unwrap();
        let inner = e2e::chat_request(br#"{"stream":true,"messages":[]}"#, NOW).unwrap();
        let (req, client) =
            ohttp::encapsulate_chunked_request(&config, &[&inner[..]], &[1; 32]).unwrap();
        let (_, responder) = g.open_stream(&req).unwrap();
        (responder.writer(&[3; 16]).unwrap(), client)
    }

    fn shape() -> Shape {
        Shape {
            id: "chatcmpl-0123456789abcdef01234567".into(),
            created: NOW,
            model: "qwen3:0.6b".into(),
            include_usage: true,
        }
    }

    /// A finale whose x0ne block is the size of a real H100 one (7322 bytes,
    /// 2026-10-17).
    fn finale(tokens: u32) -> Event {
        Event::Final(Box::new(Finale {
            finish_reason: "stop",
            prompt_tokens: 12,
            completion_tokens: tokens,
            x0ne_json: format!("{{\"receipt\":\"{}\"}}", "r".repeat(7322 - 14)),
        }))
    }

    /// Each chunk as the carrier records it: when it left after the
    /// request, and its size.
    type Trace = Vec<(Duration, usize)>;

    struct Ran {
        trace: Trace,
        status: u16,
        content: String,
        /// The generation's channel closed before its script ended.
        cancelled: bool,
        /// The body as it left, a write each.
        wire: Vec<Bytes>,
    }

    /// `script` played at its times after the request, `start` given its
    /// channel, the body read to its end as hyper reads it.
    async fn run(
        start: impl FnOnce(UnboundedReceiver<Event>) -> Start,
        script: Vec<(Duration, Event)>,
        hold: Duration,
        cap: u64,
    ) -> Ran {
        run_at(E2eStream::DEFAULT, start, script, hold, cap).await
    }

    /// [`run`] at the cadence `c`.
    async fn run_at(
        c: E2eStream,
        start: impl FnOnce(UnboundedReceiver<Event>) -> Start,
        script: Vec<(Duration, Event)>,
        hold: Duration,
        cap: u64,
    ) -> Ran {
        let (sent, client) = drive(c, start, script, hold, cap, |body| body).await;
        assert!(!sent.broken);
        let (status, content) = open(client, &sent.wire);
        Ran {
            trace: sent.trace,
            status,
            content,
            cancelled: sent.cancelled,
            wire: sent.wire,
        }
    }

    /// A body read to its end, as it left.
    struct Sent {
        trace: Trace,
        wire: Vec<Bytes>,
        cancelled: bool,
        /// The body ended in an error, not at its end.
        broken: bool,
    }

    /// [`run_at`], the body `dressed` before it is read, its wire not opened.
    async fn drive(
        c: E2eStream,
        start: impl FnOnce(UnboundedReceiver<Event>) -> Start,
        script: Vec<(Duration, Event)>,
        hold: Duration,
        cap: u64,
        dressed: impl FnOnce(SealedStream<Clock>) -> SealedStream<Clock>,
    ) -> (Sent, ohttp::ChunkedClientResponse) {
        let asked = Instant::now();
        let (tx, rx) = unbounded_channel();
        let (writer, client) = exchange();
        let body = SealedStream::new(start(rx), c, cap, writer, Clock::every(asked + T, T));
        let player = tokio::spawn(play(tx, script, asked, hold));
        let mut body = Box::pin(dressed(body));
        let (mut trace, mut wire, mut broken) = (Trace::new(), Vec::new(), false);
        while let Some(frame) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
            let Ok(frame) = frame else {
                broken = true;
                break;
            };
            let data = frame.into_data().unwrap();
            trace.push((asked.elapsed(), data.len()));
            wire.push(data);
        }
        drop(body);
        let cancelled = player.await.unwrap();
        let sent = Sent {
            trace,
            wire,
            cancelled,
            broken,
        };
        (sent, client)
    }

    /// Sends `script`, then holds the channel open until `hold`; true if
    /// the body closed it first.
    async fn play(
        tx: UnboundedSender<Event>,
        script: Vec<(Duration, Event)>,
        asked: Instant,
        hold: Duration,
    ) -> bool {
        for (at, event) in script {
            tokio::time::sleep_until(asked + at).await;
            if tx.send(event).is_err() {
                return true;
            }
        }
        tokio::time::sleep_until(asked + hold).await;
        tx.is_closed()
    }

    /// The caller's side: chunks opened, Binary HTTP read, content as text.
    fn open(client: ohttp::ChunkedClientResponse, wire: &[Bytes]) -> (u16, String) {
        let mut reader = client.reader();
        let mut pts = Vec::new();
        for piece in wire {
            pts.extend(reader.push(piece).unwrap().into_iter().map(|p| p.to_vec()));
        }
        pts.push(reader.finish().unwrap().to_vec());
        let mut r = ResponseReader::new(1 << 24);
        let (mut status, mut content) = (0, Vec::new());
        for pt in &pts {
            for part in r.push(pt).unwrap() {
                match part {
                    Part::Head { status: s, .. } => status = s,
                    Part::Content(c) => content.extend(c),
                }
            }
        }
        r.finish().unwrap();
        (status, String::from_utf8(content).unwrap())
    }

    fn running(rx: UnboundedReceiver<Event>) -> Start {
        Start::Running {
            rx,
            shape: shape(),
            started: false,
        }
    }

    /// As a start that waited for the generation's `Started` hands it over
    /// (`server::sealed_stream_start` over a model that keeps a line).
    fn running_started(rx: UnboundedReceiver<Event>) -> Start {
        Start::Running {
            rx,
            shape: shape(),
            started: true,
        }
    }

    /// A stream whose start has read the generation's `Started` already is
    /// the stream of one that reads it itself: the same events (the role,
    /// the text, the receipt) in chunks of the same sizes at the same
    /// times; its role chunk is in its first chunk, the start having heard
    /// it before the stream began. A failure is a role chunk lost with the
    /// event the start took.
    #[tokio::test(start_paused = true)]
    async fn a_start_that_read_the_started_event_gives_the_same_stream() {
        fn events(content: &str) -> Vec<&str> {
            content.lines().filter(|l| !l.is_empty()).collect()
        }
        let script = tokens("4 and 4", ms(150), ms(50));
        let itself = run(running, script.clone(), ms(0), 8192).await;
        let after: Vec<_> = script.into_iter().skip(1).collect();
        let told = run(running_started, after, ms(0), 8192).await;
        assert_eq!(told.trace, itself.trace);
        assert_eq!((told.status, itself.status), (200, 200));
        assert_eq!(events(&told.content), events(&itself.content));
        assert!(told.content.starts_with("data: {"), "{}", told.content);
        assert!(told.content.contains(r#""role":"assistant""#));
        assert_eq!(deltas(&told.content), "4 and 4");
    }

    /// A stream that waits for its place in a model's own line: a refusal
    /// the line decided keeps its turn while the stream's clock is not set,
    /// and the turn ends as a 16-chunk answer's on the clock once it is.
    /// The turn is kept 300 ms after the request; nothing gives its place
    /// back for the 40 s the request is said to wait; the stream then
    /// begins, and the place is back when its clock sends chunk 16. A
    /// failure is a place given back on a clock that has not started, or
    /// kept past the refusal's 16 chunks.
    #[tokio::test(start_paused = true)]
    async fn a_turn_kept_before_its_stream_begins_ends_on_the_stream_s_clock() {
        let asked = Instant::now();
        let place = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
        let end = TurnEnd::unanchored(T, 8192);
        tokio::time::sleep(ms(300)).await;
        keep(&end, place.clone().try_acquire_owned().unwrap());
        tokio::time::sleep_until(asked + Duration::from_secs(40)).await;
        assert_eq!(place.available_permits(), 0, "back before its stream began");
        let first = Instant::now() + T;
        end.begins(first, 8192);
        let _back = place.acquire().await.unwrap();
        assert_eq!(
            Instant::now(),
            first + T * 15 + PREPARE_AHEAD,
            "chunk 16's time"
        );
    }

    /// Tokens of `text`, `every` apart from `from`, then the finale.
    fn tokens(text: &str, from: Duration, every: Duration) -> Vec<(Duration, Event)> {
        let mut script = vec![(from, Event::Started)];
        let mut at = from;
        let words: Vec<String> = text.split_inclusive(' ').map(str::to_string).collect();
        let n = words.len() as u32;
        for w in words {
            at += every;
            script.push((at, Event::Delta(w.into())));
        }
        script.push((at + every, finale(n)));
        script
    }

    /// The trace of every stream of `chunks` chunks: chunk k leaves (k+1)
    /// ticks after the request, written PREPARE_AHEAD after it is built.
    fn expected(chunks: u64) -> Trace {
        let l = E2eStream::DEFAULT.chunk_bytes as usize;
        (0..chunks)
            .map(|k| {
                let at = T * (k as u32 + 1) + PREPARE_AHEAD;
                let size = match k {
                    0 => 16 + 2 + l + 16,
                    k if k + 1 == chunks => 1 + sealed_stream::FINAL_CHUNK_BYTES + 16,
                    _ => 2 + l + 16,
                };
                (at, size)
            })
            .collect()
    }

    /// The text of the content's deltas, in order.
    fn deltas(content: &str) -> String {
        content
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
            .filter_map(|v| {
                v.pointer("/choices/0/delta/content")
                    .and_then(|c| c.as_str())
                    .map(str::to_string)
            })
            .collect()
    }

    /// SECURITY: two answers of different lengths, subjects and speeds
    /// leave in chunks of the same sizes at the same instants: what the
    /// carrier records does not follow the text. A failure is a size or a
    /// time that depends on the answer.
    #[tokio::test(start_paused = true)]
    async fn two_answers_leave_at_the_same_times_in_the_same_sizes() {
        let short = run(running, tokens("4", ms(150), ms(50)), ms(0), 8192).await;
        let long_text = "The Treaty of Westphalia ended the Thirty Years War in 1648 and \
                         set out the rule of sovereign states over their own lands. "
            .repeat(2);
        let long = run(running, tokens(&long_text, ms(120), ms(20)), ms(0), 8192).await;
        assert_eq!(short.trace, expected(MIN_CHUNKS));
        assert_eq!(long.trace, short.trace);
        assert_eq!((short.status, long.status), (200, 200));
        assert_eq!(deltas(&short.content), "4");
        assert_eq!(deltas(&long.content), long_text);
        assert!(long.content.trim_end().ends_with("data: [DONE]"));
    }

    /// SECURITY: a stream no carrier meters is, byte for byte, the one a
    /// reader of today opens: under fixed keys and a fixed nonce, an answer,
    /// a longer one, a refusal, an error and a stream cut at its cap leave
    /// the bytes pinned here, read on 2026-12-23 before a stream could carry
    /// a usage record. A failure is a frame, a size or a word that reached a
    /// carrier that asked for no record: its caller refuses the answer.
    #[tokio::test(start_paused = true)]
    async fn a_stream_without_a_reference_is_byte_for_byte_the_one_of_2026_12_23() {
        let digest = |ran: &Ran| {
            let wire = ran.wire.concat();
            let digest: [u8; 32] = Sha256::digest(&wire).into();
            (wire.len(), crate::cloud_config::hex(&digest))
        };
        let answer = run(running, tokens("4 and 4", ms(150), ms(50)), ms(0), 8192).await;
        let long = tokens(&"word ".repeat(1200), ms(100), ms(5));
        let long = run(running, long, ms(0), 8192).await;
        let busy = ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "busy").retry_after(5);
        let refused = run(|_| Start::Refused(busy), vec![], ms(0), 8192).await;
        let failed = vec![
            (ms(100), Event::Started),
            (ms(200), Event::Delta(crate::wiped::text("par"))),
            (ms(400), Event::Error(crate::stream::GENERATION_FAILED)),
        ];
        let failed = run(running, failed, ms(0), 8192).await;
        let capped = vec![(ms(100), Event::Started)];
        let capped = run(running, capped, ms(20_000), 32).await;
        let got = [&answer, &long, &refused, &failed, &capped].map(digest);
        let want = [
            (
                20_527,
                "a542d66239035144f22004d36bfa1990693d155f979358e1b43ba9292ea04e2b",
            ),
            (
                33_679,
                "29a5c2ebe9cfcbb19b53e5ad1d6a3bdc3f844f41703e8ab8681c0394b7b2c7db",
            ),
            (
                20_527,
                "5271aa5e5e3fa326f6d777ee285e0cd3938d4882695d4102a37122677361a1b0",
            ),
            (
                20_527,
                "079885e99f027cf865b3194b2f749f56c0b24e3126012c0f25d50b797e86e041",
            ),
            (
                24_911,
                "da9868c67304a2bbc5aaf0f67a57c193a40811b3d44a279d57c1712f12fe55e2",
            ),
        ]
        .map(|(len, hex)| (len, hex.to_string()));
        assert_eq!(got, want);
    }

    /// An answer longer than 16 chunks can carry ends at the next power of
    /// two, the same sizes throughout.
    #[tokio::test(start_paused = true)]
    async fn a_longer_answer_ends_at_the_next_power_of_two() {
        let text = "word ".repeat(1200);
        let ran = run(running, tokens(&text, ms(100), ms(5)), ms(0), 8192).await;
        let n = ran.trace.len() as u64;
        assert!(n > MIN_CHUNKS && n.is_power_of_two(), "{n} chunks");
        assert_eq!(ran.trace, expected(n));
        assert_eq!(deltas(&ran.content), text);
    }

    /// SECURITY: a refusal before the model, a failure of the model once
    /// admitted, an error after the first tokens, a generation that dies
    /// without its end: each leaves at the rhythm of a short success, 16
    /// chunks of the same sizes at the same times. A failure is an outcome
    /// the carrier tells apart.
    #[tokio::test(start_paused = true)]
    async fn refusals_errors_and_panics_keep_the_rhythm_of_a_success() {
        let want = expected(MIN_CHUNKS);
        let refused = run(
            |_| Start::Refused(ApiError::new(StatusCode::BAD_REQUEST, "messages is empty")),
            vec![],
            ms(0),
            8192,
        )
        .await;
        assert_eq!(refused.trace, want);
        assert_eq!(refused.status, 400);
        let body: serde_json::Value = serde_json::from_str(refused.content.trim()).unwrap();
        assert_eq!(body["error"]["message"], "messages is empty");

        let busy = run(
            |_| {
                Start::Refused(
                    ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "busy").retry_after(5),
                )
            },
            vec![],
            ms(0),
            8192,
        )
        .await;
        assert_eq!((busy.trace.clone(), busy.status), (want.clone(), 503));

        // A model of one request at a time finds its prompt too long in
        // its turn, once the 200 has left with the first chunk: the error
        // event names the status. A model that keeps a line of its own
        // refuses before the stream begins, and the status is the stream's
        // (`server::sealed_stream_start`,
        // `session_batch::tests::a_sealed_stream_past_the_class_is_a_413_before_any_header`).
        let too_long = run(
            running,
            vec![(
                ms(300),
                Event::Failed(StatusCode::PAYLOAD_TOO_LARGE, "prompt too long".into()),
            )],
            ms(0),
            8192,
        )
        .await;
        assert_eq!(
            (too_long.trace.clone(), too_long.status),
            (want.clone(), 200)
        );
        assert!(
            too_long.content.contains(r#""status":413"#),
            "{}",
            too_long.content
        );

        let failed = run(
            running,
            vec![
                (ms(100), Event::Started),
                (ms(200), Event::Delta(crate::wiped::text("par"))),
                (ms(400), Event::Error(crate::stream::GENERATION_FAILED)),
            ],
            ms(0),
            8192,
        )
        .await;
        assert_eq!(failed.trace, want);
        assert_eq!(deltas(&failed.content), "par");
        assert!(failed.content.contains("generation failed"));
        assert!(!failed.content.contains("[DONE]"));

        // A panic drops the sender without a final event.
        let panicked = run(
            running,
            vec![
                (ms(100), Event::Started),
                (ms(150), Event::Delta(crate::wiped::text("a"))),
            ],
            ms(0),
            8192,
        )
        .await;
        assert_eq!(panicked.trace, want);
        assert!(panicked.content.contains(INTERNAL));
    }

    /// A generation silent for 90 s after it started ends in error, at the
    /// size after; its channel is closed, which cancels it.
    #[tokio::test(start_paused = true)]
    async fn a_stalled_generation_ends_in_error_at_a_size() {
        let ran = run(
            running,
            vec![(ms(100), Event::Started)],
            Duration::from_secs(200),
            8192,
        )
        .await;
        assert_eq!(ran.trace, expected(1024), "90.1 s: 902 ticks, then 1024");
        assert!(ran.content.contains(STALLED));
        assert!(ran.cancelled);
    }

    /// A stream that would run past its cap ends there with an error event,
    /// and its generation is cancelled: nothing is signed for it later.
    #[tokio::test(start_paused = true)]
    async fn a_stream_ends_at_its_cap_and_cancels_its_generation() {
        let mut script = vec![(ms(100), Event::Started)];
        script
            .extend((1..200).map(|i| (ms(100 + 50 * i), Event::Delta(crate::wiped::text("go ")))));
        let ran = run(running, script, ms(20_000), 64).await;
        assert_eq!(ran.trace, expected(64));
        assert!(ran.content.contains(TOO_LONG));
        assert!(ran.cancelled, "the generation was not cancelled");
    }

    /// A request waiting for its turn still gets its first chunk one tick
    /// after it came: the queue in front of the model is not on the wire.
    #[tokio::test(start_paused = true)]
    async fn the_first_chunk_leaves_one_tick_after_the_request_whatever_the_queue() {
        let ran = run(running, tokens("late", ms(5_000), ms(50)), ms(0), 8192).await;
        assert_eq!(ran.trace, expected(64));
        assert_eq!(deltas(&ran.content), "late");
    }

    // ── The metered stream ───────────────────────────────────────────────

    /// What a meter was given, call by call: the stream's final `x0ne`
    /// block, or `None`.
    type Asked = std::sync::Arc<std::sync::Mutex<Vec<Option<String>>>>;

    /// A meter that notes what it is given and answers a value of a
    /// record's size, of `1`s for a stream that ended on its receipt, of
    /// `0`s for another.
    fn meter(asked: &Asked) -> Meter {
        let asked = asked.clone();
        Box::new(move |x0ne: Option<&str>| {
            asked.lock().unwrap().push(x0ne.map(str::to_string));
            Some(if x0ne.is_some() { "1" } else { "0" }.repeat(268))
        })
    }

    /// A metered stream, read: its writes as they left, the record, the
    /// chunks' bytes without their frames, what the meter was given.
    struct Metered {
        ran: Ran,
        record: String,
        asked: Vec<Option<String>>,
    }

    /// [`run`], the stream metered: one frame a write, but the last, which
    /// is the record's frame then the final chunk's.
    async fn run_metered(
        start: impl FnOnce(UnboundedReceiver<Event>) -> Start,
        script: Vec<(Duration, Event)>,
        hold: Duration,
        cap: u64,
    ) -> Metered {
        use x0ne_sdk::metered::{Demux, Frame};
        let asked = Asked::default();
        let signs = meter(&asked);
        let c = E2eStream::DEFAULT;
        let (sent, client) =
            drive(c, start, script, hold, cap, move |body| body.metered(signs)).await;
        assert!(!sent.broken, "broken after {} writes", sent.wire.len());
        let (mut demux, mut chunks, mut record) = (Demux::new(), Vec::new(), None);
        for (k, write) in sent.wire.iter().enumerate() {
            let frames = demux.push(write).unwrap();
            let last = k + 1 == sent.wire.len();
            match (last, &frames[..]) {
                (false, [Frame::Ohttp(chunk)]) => chunks.push(Bytes::from(chunk.clone())),
                (true, [Frame::Record(value), Frame::Ohttp(chunk)]) => {
                    record = Some(value.clone());
                    chunks.push(Bytes::from(chunk.clone()));
                }
                _ => panic!("write {k}: {} frames, the last: {last}", frames.len()),
            }
        }
        demux.end().unwrap();
        let (status, content) = open(client, &chunks);
        let asked = asked.lock().unwrap().clone();
        Metered {
            ran: Ran {
                trace: sent.trace,
                status,
                content,
                cancelled: sent.cancelled,
                wire: chunks,
            },
            record: record.unwrap(),
            asked,
        }
    }

    /// One way a stream goes: its name, whether it is refused before the
    /// model, its script, how long its generation holds its channel, its
    /// cap, and whether it ends on its receipt.
    type Way = (
        &'static str,
        Option<ApiError>,
        Vec<(Duration, Event)>,
        Duration,
        u64,
        bool,
    );

    /// Every way a stream ends: on its receipt, of one token or many;
    /// refused before the model; failed after its start, by an error, a
    /// panic, a silence, its cap, and its cap with its receipt heard but its
    /// text not all sent.
    fn ways() -> Vec<Way> {
        let long = "word ".repeat(1200);
        let role = (ms(100), Event::Started);
        let busy = ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "busy").retry_after(5);
        let failed = vec![
            role.clone(),
            (ms(200), Event::Delta(crate::wiped::text("par"))),
            (ms(400), Event::Error(crate::stream::GENERATION_FAILED)),
        ];
        let day = Duration::from_secs(200);
        vec![
            (
                "one token",
                None,
                tokens("4", ms(150), ms(50)),
                ms(0),
                8192,
                true,
            ),
            (
                "many tokens",
                None,
                tokens(&long, ms(100), ms(5)),
                ms(0),
                8192,
                true,
            ),
            ("refused", Some(busy), vec![], ms(0), 8192, false),
            ("failed", None, failed, ms(0), 8192, false),
            ("panicked", None, vec![role.clone()], ms(0), 8192, false),
            ("stalled", None, vec![role.clone()], day, 8192, false),
            ("capped", None, vec![role], ms(20_000), 64, false),
            (
                "cut",
                None,
                tokens(&long, ms(100), ms(0)),
                ms(20_000),
                16,
                false,
            ),
        ]
    }

    fn starts(refused: Option<ApiError>) -> impl FnOnce(UnboundedReceiver<Event>) -> Start {
        move |rx| match refused {
            Some(e) => Start::Refused(e),
            None => running(rx),
        }
    }

    /// SECURITY: a carrier that meters a stream learns no time and no count
    /// it did not have. Whatever way the stream goes, its metered body
    /// leaves in as many writes, at the same instants, each 5 bytes longer
    /// and the last 278; and, its frames taken off, it is the unmetered body
    /// byte for byte. A failure is a time, a size or a chunk that says
    /// something of the answer to the carrier that bills it.
    #[tokio::test(start_paused = true)]
    async fn chunks_and_ticks_are_the_same_with_and_without_a_reference() {
        for (name, refused, script, hold, cap, _) in ways() {
            let plain = run(starts(refused.clone()), script.clone(), hold, cap).await;
            let metered = run_metered(starts(refused), script, hold, cap).await;
            let n = plain.trace.len();
            let framed: Trace = plain
                .trace
                .iter()
                .enumerate()
                .map(|(k, (at, size))| (*at, size + if k + 1 == n { 278 } else { 5 }))
                .collect();
            assert_eq!(metered.ran.trace, framed, "{name}");
            assert_eq!(metered.ran.wire, plain.wire, "{name}");
            assert_eq!(metered.ran.cancelled, plain.cancelled, "{name}");
        }
    }

    /// [`expected`], as a metered stream leaves it: a frame's head more a
    /// chunk, the record's frame more in the last write.
    fn expected_metered(chunks: u64) -> Trace {
        let mut trace = expected(chunks);
        for write in &mut trace {
            write.1 += 5;
        }
        trace.last_mut().unwrap().1 += 273;
        trace
    }

    /// A carrier that waits 30 s at most for a frame never cuts a sound
    /// stream: a metered one writes one frame at each tick from its request
    /// on, while the request waits 5 s for its turn, and while its prompt is
    /// read, 80 s here from the generation's start to its first word. A
    /// failure is a stream cut, and unbilled, for a long prompt.
    #[tokio::test(start_paused = true)]
    async fn a_metered_stream_writes_at_every_tick_while_its_prompt_is_read() {
        let mut long_prompt = tokens("late", ms(80_000), ms(50));
        long_prompt[0].0 = ms(100);
        for (name, script, chunks) in [
            ("waits", tokens("late", ms(5_000), ms(50)), 64),
            ("reads", long_prompt, 1024),
        ] {
            let metered = run_metered(running, script, ms(0), 8192).await;
            assert_eq!(metered.ran.trace, expected_metered(chunks), "{name}");
            assert_eq!(deltas(&metered.ran.content), "late", "{name}");
            assert_eq!(metered.record, "1".repeat(268), "{name}");
        }
    }

    /// SECURITY: a metered generation that says nothing for [`STALL`], its
    /// prompt's reading counted, before its first word or after, is told so
    /// inside the stream and billed nothing: an error event, no receipt, the
    /// zero record. Its frames go on at each tick to the next size, 1024
    /// chunks here (102.4 s), and it is cancelled. A failure is a caller
    /// billed for a model that hung.
    #[tokio::test(start_paused = true)]
    async fn a_metered_generation_mute_for_90_s_ends_in_error_and_the_zero_record() {
        let started = (ms(100), Event::Started);
        let word = (ms(300), Event::Delta(crate::wiped::text("par")));
        for (said, script) in [("", vec![started.clone()]), ("par", vec![started, word])] {
            let day = Duration::from_secs(200);
            let metered = run_metered(running, script, day, 8192).await;
            assert_eq!(metered.ran.trace, expected_metered(1024), "{said:?}");
            assert_eq!(deltas(&metered.ran.content), said);
            assert!(metered.ran.content.contains(STALLED), "{said:?}");
            assert!(!metered.ran.content.contains("\"x0ne\":{"), "{said:?}");
            assert_eq!(metered.record, "0".repeat(268), "{said:?}");
            assert_eq!(metered.asked, [None], "{said:?}");
            assert!(metered.ran.cancelled, "{said:?}");
        }
    }

    /// The floor holds: a metered answer of one token, and a refusal, are 16
    /// chunks, the last at the 16th tick, 20880 bytes in all. A failure is a
    /// short answer told by its length to the carrier that bills it.
    #[tokio::test(start_paused = true)]
    async fn the_floor_of_a_referenced_stream_is_still_16_chunks() {
        for (name, refused, script, hold, cap, _) in ways() {
            if !["one token", "refused"].contains(&name) {
                continue;
            }
            let trace = run_metered(starts(refused), script, hold, cap)
                .await
                .ran
                .trace;
            assert_eq!(trace.len(), 16, "{name}");
            assert_eq!(trace[15].0, T * 16 + PREPARE_AHEAD, "{name}");
            assert_eq!(trace.iter().map(|w| w.1).sum::<usize>(), 20_880, "{name}");
        }
    }

    /// SECURITY: the record, zero or not, leaves in the write of the final
    /// chunk, at its tick, in one size: only what the record says tells a
    /// failed stream from a served one, never when or how long it is. A
    /// failure is an outcome read off the wire by the host, which holds no
    /// key and no record.
    #[tokio::test(start_paused = true)]
    async fn the_last_frame_leaves_at_the_same_tick_zero_record_or_not() {
        let mut lasts = Vec::new();
        for (name, refused, script, hold, cap, receipt) in ways() {
            let metered = run_metered(starts(refused), script, hold, cap).await;
            let (at, size) = metered.ran.trace[metered.ran.trace.len() - 1];
            assert_eq!(size, 273 + 5 + 1 + 16_384 + 16, "{name}");
            assert_eq!(metered.record == "1".repeat(268), receipt, "{name}");
            if metered.ran.trace.len() == 16 {
                lasts.push((receipt, at));
            }
        }
        let at = T * 16 + PREPARE_AHEAD;
        assert_eq!(lasts.iter().filter(|l| **l == (true, at)).count(), 1);
        assert_eq!(lasts.iter().filter(|l| **l == (false, at)).count(), 4);
        assert_eq!(lasts.len(), 5);
    }

    /// SECURITY: a stream is billed by the receipt its caller reads in its
    /// final chunk, and by nothing else. The meter is asked once a stream:
    /// for the very `x0ne` block of the final event when that chunk carries
    /// it, for the zero record when the stream is refused, fails, falls
    /// silent or meets its cap, even with its receipt heard already. A
    /// failure is a caller billed for an answer it was told failed.
    #[tokio::test(start_paused = true)]
    async fn a_stream_is_metered_by_the_receipt_it_ends_on_or_as_zero() {
        let Event::Final(sent) = finale(1) else {
            unreachable!()
        };
        for (name, refused, script, hold, cap, receipt) in ways() {
            let metered = run_metered(starts(refused), script, hold, cap).await;
            let (asked, content) = (metered.asked, metered.ran.content);
            assert_eq!(content.contains("\"x0ne\":{"), receipt, "{name}");
            assert_eq!(content.contains("[DONE]"), receipt, "{name}");
            let want = receipt.then(|| sent.x0ne_json.clone());
            assert_eq!(asked, [want], "{name}");
        }
    }

    /// SECURITY: a stream whose record cannot be signed, or is not of a
    /// record's size, breaks before its final chunk: its body ends in an
    /// error, 15 frames in, and no reader takes it for a whole one. A failure
    /// is an answer handed out whole that no carrier can bill.
    #[tokio::test(start_paused = true)]
    async fn a_metered_stream_with_no_record_breaks_before_its_final_chunk() {
        for bad in [None, Some("1".repeat(267)), Some(String::new())] {
            let signs: Meter = Box::new(move |_: Option<&str>| bad);
            let script = tokens("4", ms(150), ms(50));
            let c = E2eStream::DEFAULT;
            let (sent, _) = drive(c, running, script, ms(0), 8192, move |b| b.metered(signs)).await;
            assert!(sent.broken);
            assert_eq!(sent.wire.len(), 15);
            let mut demux = x0ne_sdk::metered::Demux::new();
            for write in &sent.wire {
                demux.push(write).unwrap();
            }
            let cut = demux.end().unwrap_err();
            assert_eq!(cut, "frame: the body ended without its usage record");
        }
    }

    /// A reader that leaves a metered stream cancels its generation, and
    /// nothing is signed for it: the meter is never asked. A failure is a
    /// record of an answer no one was given.
    #[tokio::test(start_paused = true)]
    async fn a_reader_that_leaves_cancels_the_generation_and_nothing_is_signed() {
        let asked = Asked::default();
        let now = Instant::now();
        let (tx, rx) = unbounded_channel();
        let (writer, _) = exchange();
        let clock = Clock::every(now + T, T);
        let body = SealedStream::new(running(rx), E2eStream::DEFAULT, 8192, writer, clock);
        let mut body = Box::pin(body.metered(meter(&asked)));
        for (_, event) in tokens("4 and 4", ms(0), ms(0)) {
            tx.send(event).unwrap();
        }
        for k in 0..15 {
            let write = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await;
            let write = write.unwrap().unwrap().into_data().unwrap();
            assert_eq!(write[0], 0, "write {k} is a chunk's frame");
        }
        assert!(!tx.is_closed());
        drop(body);
        assert!(tx.is_closed(), "the generation was not cancelled");
        assert_eq!(asked.lock().unwrap().len(), 0);
    }

    /// The final chunk at the largest cadence (L = 4096) behind the fullest
    /// queue the TD builds (a chunk's room less one byte, then one event of
    /// L bytes of text), the widest stream (`model` of 256 bytes, counters
    /// at their widest), and the largest real `x0ne` block
    /// (`server::tests::largest_x0ne_block_bytes`: GPU, a strict TCB view,
    /// the decoding's claims): they do not fit. What the stream does then is
    /// the next test's. A failure is a margin that changed sign: the docs
    /// say it does not fit (docs/sdk-e2e.md). No print: no log in this file.
    #[test]
    fn at_l_4096_the_largest_real_receipt_does_not_fit_behind_a_full_queue() {
        let c = E2eStream {
            chunk_bytes: 4096,
            tick_ms: 100,
        };
        let block = crate::server::tests::largest_x0ne_block_bytes();
        let filler = block - r#"{"receipt":{"pad":""}}"#.len();
        let finale = Finale {
            finish_reason: "length",
            prompt_tokens: u32::MAX,
            completion_tokens: u32::MAX,
            x0ne_json: format!(r#"{{"receipt":{{"pad":"{}"}}}}"#, "r".repeat(filler)),
        };
        let margin = |model: &str| {
            let events = Events::new(&Shape {
                id: format!("chatcmpl-{}", "f".repeat(24)),
                created: u64::MAX,
                model: model.into(),
                include_usage: true,
            });
            let mut f = Framer::new(c, 200, "text/event-stream", &[]);
            f.chunk().unwrap();
            let room = f.room();
            let overhead = events.content("").len();
            f.push(&events.content(&"a".repeat(room - 1 - overhead)));
            assert_eq!(f.queued(), room - 1);
            f.push(&events.content(&"a".repeat(4096)));
            let tail = events.last(&finale).len();
            let used = chunk_len(f.queued() + tail) + END.len();
            let margin = FINAL as i64 - used as i64;
            assert_eq!(f.fits_last(tail), margin >= 0);
            margin
        };
        use x0ne_sdk::bhttp::indeterminate::{chunk_len, END};
        const FINAL: usize = sealed_stream::FINAL_CHUNK_BYTES;
        let (widest, real) = (margin(&"m".repeat(256)), margin("qwen3:0.6b"));
        // Measured 2026-10-30: 10025 B, margins -3236 and -2498 B; on
        // 2026-10-31, a conversation's context and handle counted: 10747 B;
        // on 2026-11-18, the caller's reference too: 10938 B; on 2026-12-18,
        // a thinking answer's reasoning commitment (refused on this stream,
        // counted all the same): 11160 B; gpt-oss's reasoning effort too:
        // 11224 B; on 2026-12-22, a model's reservation, gpt-oss:120b's (it
        // is not streamed, counted all the same): 12093 B.
        assert_eq!((block, widest, real), (12_093, -5304, -4566));
    }

    /// A finale whose `x0ne` block is `bytes` long.
    fn finale_of(bytes: usize) -> Event {
        let filler = "r".repeat(bytes - r#"{"receipt":{"pad":""}}"#.len());
        Event::Final(Box::new(Finale {
            finish_reason: "stop",
            prompt_tokens: 12,
            completion_tokens: 4096,
            x0ne_json: format!(r#"{{"receipt":{{"pad":"{filler}"}}}}"#),
        }))
    }

    /// At L = 4096, texts of 16, 31 and 62 events of L bytes, the model
    /// faster than a tick: the largest real receipt (12093 bytes) does not
    /// fit behind the queue left at 16, 32 and 64 chunks, and the stream
    /// ends a size later, its text, receipt and `[DONE]` whole; the H100's
    /// block (7322 bytes) and a small one fit. A failure is a receipt lost,
    /// a stream ended in error, or a size that changed.
    #[tokio::test(start_paused = true)]
    async fn at_l_4096_the_largest_real_receipt_behind_a_full_queue_costs_a_size() {
        let c = E2eStream {
            chunk_bytes: 4096,
            tick_ms: 100,
        };
        let largest = crate::server::tests::largest_x0ne_block_bytes();
        for (k, sizes) in [(16, [32, 16, 16]), (31, [64, 32, 32]), (62, [128, 64, 64])] {
            let text: String = (0..k).map(|_| "a".repeat(4095) + " ").collect();
            for (block, chunks) in [largest, 7322, 64].into_iter().zip(sizes) {
                let script = vec![
                    (ms(50), Event::Started),
                    (ms(60), Event::Delta(text.clone().into())),
                    (ms(70), finale_of(block)),
                ];
                let ran = run_at(c, running, script, ms(0), 8192).await;
                let at = format!("{k} events, a block of {block} bytes");
                assert_eq!((ran.trace.len(), ran.status), (chunks, 200), "{at}");
                assert_eq!(deltas(&ran.content), text, "{at}");
                assert!(ran.content.trim_end().ends_with("data: [DONE]"), "{at}");
                assert!(ran.content.contains("\"x0ne\":{\"receipt\""), "{at}");
                assert!(!ran.content.contains("\"error\""), "{at}");
            }
        }
    }

    /// The turn of a stream as the TD makes it (`e2e_gateway::answer_stream`):
    /// its clock builds its first chunk a tick after `asked`, `cap` chunks at
    /// most.
    fn turn_end(asked: Instant, cap: u64) -> TurnEnd {
        TurnEnd::new(asked + T, T, cap)
    }

    /// How long the TD takes, the generation over, to sign its receipt and
    /// send the stream its last event.
    const SIGNING: Duration = Duration::from_millis(4);

    /// A refusal's `place`, kept as the TD keeps it, at once
    /// (`e2e_gateway::answer_stream`).
    fn keep(end: &TurnEnd, place: tokio::sync::OwnedSemaphorePermit) {
        end.keep(crate::padding::Turn::of_place(Some(place)));
    }

    /// An answer's `place`, its generation over now, kept as the TD keeps
    /// it (`server::supervise`), told the generation started, sent `text`
    /// and ends with `last`, until the stream may be sent that event,
    /// [`SIGNING`] later.
    async fn over(
        end: &TurnEnd,
        place: tokio::sync::OwnedSemaphorePermit,
        text: &str,
        last: &Event,
    ) {
        let mut kept = end.keeping(crate::padding::Turn::of_place(Some(place)));
        tokio::time::sleep(SIGNING).await;
        kept.ends(true, crate::wiped::text(text), Some(last));
        drop(kept);
    }

    /// A stream as its carrier records it, and when its queue place came back.
    struct Placed {
        /// When each chunk the reader took left, after the request.
        sent: Vec<Duration>,
        /// When the queue place came back, after the request.
        back: Duration,
    }

    impl Placed {
        /// The stream's start on its own clock, as the wire shows it: from
        /// its second chunk on, chunk k leaves k ticks after it.
        fn start(&self) -> Duration {
            self.sent[1].saturating_sub(T * 2)
        }
    }

    /// One stream whose first chunk is built `late` after its tick (its
    /// request took that long to start: a long template, a large body, a
    /// loaded host), whose generation ends `done` after the request (`None`:
    /// refused before the model), and whose reader takes every chunk, or
    /// leaves after `leaves`. Its queue place is kept as the TD keeps it
    /// ([`keep`], [`over`]).
    async fn placed(late: Duration, done: Option<Duration>, leaves: Option<usize>) -> Placed {
        const CAP: u64 = 8192;
        let asked = Instant::now();
        let place = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
        let held = place.clone().try_acquire_owned().unwrap();
        let back = tokio::spawn(async move {
            let _back = place.acquire().await.unwrap();
            asked.elapsed()
        });
        let (writer, _client) = exchange();
        let (tx, rx) = unbounded_channel();
        let end = turn_end(asked, CAP);
        let start = match done {
            None => {
                keep(&end, held);
                Start::Refused(ApiError::new(StatusCode::BAD_REQUEST, "messages is empty"))
            }
            Some(done) => {
                let end = end.clone();
                tokio::spawn(async move {
                    tokio::time::sleep_until(asked + ms(1)).await;
                    let _ = tx.send(Event::Started);
                    let _ = tx.send(Event::Delta(crate::wiped::text("?")));
                    tokio::time::sleep_until(asked + done).await;
                    let last = finale(1);
                    over(&end, held, "?", &last).await;
                    let _ = tx.send(last);
                });
                running(rx)
            }
        };
        let clock = Clock::every(asked + T, T);
        let body = SealedStream::new(start, E2eStream::DEFAULT, CAP, writer, clock).ending(end);
        tokio::time::sleep_until(asked + T + late).await;
        let mut body = Box::pin(body);
        let mut sent = Vec::new();
        while let Some(frame) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
            frame.unwrap();
            sent.push(asked.elapsed());
            if Some(sent.len()) == leaves {
                break;
            }
        }
        drop(body);
        Placed {
            sent,
            back: back.await.unwrap(),
        }
    }

    /// SECURITY: a stream's queue place, which another caller (the host
    /// among them) probes with requests of its own (a place taken is a busy
    /// 503), comes back on the stream's own clock, at a time the wire shows
    /// already: as its last chunk leaves for a reader that reads, when that
    /// chunk would have left for one that leaves, and a refusal's as a
    /// 16-chunk answer's. Swept over a first chunk built late (not, under
    /// PREPARE_AHEAD on either side of the 5 ms past which a late tick
    /// moves the clock, a tick, several) and over generation ends around
    /// the 16th and 32nd ticks after the request and the 16th and 32nd
    /// chunks: within the two windows where the request's clock and the
    /// stream's disagree, a generation over after the 16th tick but in time
    /// for the 16th chunk, and one over by the 16th tick whose last event
    /// comes after the 16th chunk is built. A failure is a place that comes
    /// back on another clock, the request's: it tells a prober when the
    /// generation ended within a window the chunks do not show.
    #[tokio::test(start_paused = true)]
    async fn a_streams_queue_place_comes_back_on_its_own_clock() {
        let (mut wrong, mut windows) = (Vec::new(), [0; 2]);
        for late in [ms(0), ms(3), ms(7), T, T * 3 + T / 2] {
            // A first chunk built more than 5 ms late moves the clock by as
            // much (`Clock`, as tokio's `MissedTickBehavior::Delay`).
            let shift = if late > ms(5) { late } else { ms(0) };
            let built = |k: u32| T * k + shift;
            let before = |at: Duration, by: u64| at.saturating_sub(ms(by));
            let mut ends = vec![ms(50), before(T * 16, 1), T * 16 + ms(1)];
            ends.extend([before(T * 32, 1), T * 32 + ms(1)]);
            for k in [16, 32] {
                ends.extend([7, 3, 1].map(|by| before(built(k), by)));
                ends.extend([1, 5, 11].map(|by| built(k) + ms(by)));
            }
            ends.sort();
            ends.dedup();
            for done in ends {
                let read = placed(late, Some(done), None).await;
                let (start, n) = (read.start(), read.sent.len() as u32);
                let last = *read.sent.last().unwrap();
                let case = format!("first chunk {late:?} late, generation over at {done:?}");
                assert_eq!(last, start + T * n, "{case}: the stream keeps its clock");
                // The windows, reached: 16 chunks where the request's clock
                // counts 32 ticks; 32 where it counts 16.
                if done > T * 16 && done + SIGNING < built(16) {
                    assert_eq!(n, 16, "{case}");
                    windows[0] += 1;
                }
                if done <= T * 16 && done + SIGNING > built(16) {
                    assert_eq!(n, 32, "{case}");
                    windows[1] += 1;
                }
                if read.back != last {
                    wrong.push(format!(
                        "{case}: {n} chunks, the last at {last:?}, the place back at {:?}",
                        read.back
                    ));
                }
                let left = placed(late, Some(done), Some(3)).await;
                if left.back != start + T * n {
                    wrong.push(format!(
                        "{case}, reader gone after 3 chunks: the place back at {:?}, \
                         chunk {n} due at {:?}",
                        left.back,
                        start + T * n
                    ));
                }
            }
            let refused = placed(late, None, None).await;
            let answer = placed(late, Some(ms(50)), None).await;
            assert_eq!(refused.sent.len(), 16);
            assert_eq!(answer.sent.len(), 16);
            let offset = |p: &Placed| p.back.checked_sub(p.start());
            if offset(&refused) != Some(T * 16) || offset(&answer) != Some(T * 16) {
                wrong.push(format!(
                    "first chunk {late:?} late: the place back {:?} after the stream's \
                     start for a refusal, {:?} for a 16-chunk answer, not 16 ticks",
                    offset(&refused),
                    offset(&answer)
                ));
            }
            let refused_left = placed(late, None, Some(3)).await;
            if offset(&refused_left) != Some(T * 16) {
                wrong.push(format!(
                    "first chunk {late:?} late, refused, reader gone after 3 chunks: \
                     the place back {:?} after the stream's start, not 16 ticks",
                    offset(&refused_left)
                ));
            }
        }
        assert!(
            windows[0] > 0 && windows[1] > 0,
            "windows reached: {windows:?}"
        );
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// How a reader takes a stream's chunks.
    #[derive(Clone, Copy, Debug)]
    enum Reader {
        /// Every chunk as it leaves.
        OnTime,
        /// Every chunk, chunk `k` asked for `by` past its tick: built late,
        /// as a loaded host, or one that holds the TD back, builds it.
        LateAt(usize, Duration),
        /// `k` chunks, then none until `until` after the request (a reader
        /// that stops reading, its connection kept), then the rest.
        Stalls(usize, Duration),
    }

    /// One stream whose generation sends `text` at once, 1 ms after the
    /// request, and ends `done` after it with that text still queued (text
    /// that outruns the chunks), `cap` chunks at most, read by `reader`. Its
    /// queue place is kept as the TD keeps it ([`over`]).
    async fn queued(text: &str, done: Duration, reader: Reader, cap: u64) -> Placed {
        let asked = Instant::now();
        let place = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
        let held = place.clone().try_acquire_owned().unwrap();
        let back = tokio::spawn(async move {
            let _back = place.acquire().await.unwrap();
            asked.elapsed()
        });
        let (writer, _client) = exchange();
        let (tx, rx) = unbounded_channel();
        let end = turn_end(asked, cap);
        let player = {
            let (end, text) = (end.clone(), text.to_string());
            tokio::spawn(async move {
                tokio::time::sleep_until(asked + ms(1)).await;
                let _ = tx.send(Event::Started);
                if !text.is_empty() {
                    let _ = tx.send(Event::Delta(text.clone().into()));
                }
                tokio::time::sleep_until(asked + done).await;
                let last = finale(1);
                over(&end, held, &text, &last).await;
                let _ = tx.send(last);
            })
        };
        let clock = Clock::every(asked + T, T);
        let body = SealedStream::new(running(rx), E2eStream::DEFAULT, cap, writer, clock);
        let mut body = Box::pin(body.ending(end));
        let mut sent = Vec::new();
        loop {
            let next = sent.len() + 1;
            match reader {
                Reader::LateAt(k, by) if next == k => {
                    let tick = T * u32::try_from(k).unwrap();
                    tokio::time::sleep_until(asked + tick + by).await;
                }
                Reader::Stalls(k, until) if next == k + 1 => {
                    tokio::time::sleep_until(asked + until).await;
                }
                _ => {}
            }
            match std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
                Some(frame) => {
                    frame.unwrap();
                    sent.push(asked.elapsed());
                }
                None => break,
            }
        }
        player.await.unwrap();
        drop(body);
        Placed {
            sent,
            back: back.await.unwrap(),
        }
    }

    /// SECURITY: a stream whose generation ends with its text still queued
    /// (text that outruns the chunks) counts that text in its turn: its
    /// queue place, which another caller (the host among them) probes with
    /// requests of its own, comes back when the stream's own count of
    /// chunks says, however its chunks are read. On time, as its last chunk
    /// leaves; built 30 ms late at the 16th chunk, as its last chunk leaves
    /// on the clock moved by as much; read to the 5th chunk, then not until
    /// 30 s, at the stream's start plus its count of ticks. Swept over text
    /// that takes 16 to 128 chunks, a cap of 64 it outruns, and generations
    /// over before the first chunk and at 1 s, both before the 16th. A
    /// failure is a place back at the count the generation's end gives, 16,
    /// while the queued text takes the stream past it: it tells a prober
    /// when the generation ended, which the chunks do not show.
    #[tokio::test(start_paused = true)]
    async fn a_streams_queued_text_counts_in_its_turn_however_it_is_read() {
        let (mut wrong, mut counts) = (Vec::new(), std::collections::BTreeSet::new());
        let mut cases: Vec<(usize, u64)> = (0..=12).map(|i| (i * 900, 8192)).collect();
        cases.push((10_800, 64));
        for (bytes, cap) in cases {
            let text = "word ".repeat(bytes / 5);
            for done in [ms(50), ms(1_000)] {
                let case = format!("{bytes} bytes queued, cap {cap}, generation over at {done:?}");
                let read = queued(&text, done, Reader::OnTime, cap).await;
                let (start, n) = (read.start(), read.sent.len());
                let last = *read.sent.last().unwrap();
                let ticks = T * u32::try_from(n).unwrap();
                assert_eq!(last, start + ticks, "{case}: the stream keeps its clock");
                counts.insert(n);
                if read.back != last {
                    wrong.push(format!(
                        "{case}, read: {n} chunks, the last at {last:?}, the place back at {:?}",
                        read.back
                    ));
                }
                let late = queued(&text, done, Reader::LateAt(16, ms(30)), cap).await;
                let late_last = *late.sent.last().unwrap();
                assert_eq!(late.sent.len(), n, "{case}, built late: the same count");
                // Late at its last chunk, the stream leaves it past its time:
                // the place is back at that time, as for a reader gone.
                let due = if n > 16 { late_last } else { start + ticks };
                if late.back != due {
                    wrong.push(format!(
                        "{case}, built 30 ms late at chunk 16: {n} chunks, the last at \
                         {late_last:?}, the place back at {:?}, not {due:?}",
                        late.back
                    ));
                }
                let stalled = queued(&text, done, Reader::Stalls(5, ms(30_000)), cap).await;
                assert_eq!(stalled.sent.len(), n, "{case}, stalled: the same count");
                if stalled.back != start + ticks {
                    wrong.push(format!(
                        "{case}, read to chunk 5 then stalled: {n} chunks, the place back at \
                         {:?}, not {:?}",
                        stalled.back,
                        start + ticks
                    ));
                }
            }
        }
        assert!(
            [16, 32, 64, 128].iter().all(|n| counts.contains(n)),
            "counts reached: {counts:?}"
        );
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// SECURITY: a stream not read from before its generation is over to
    /// past the time of its last chunk (a reader that stops reading, its
    /// connection kept, or a stream built that late) counts as many chunks
    /// as a reader that reads, and its queue place comes back at its start
    /// plus that count of ticks. Generations over at 5 s, past the 50th
    /// tick, with 0 to 10.8 KB still queued, under a cap of 8192 and of 64;
    /// read to the 5th chunk then not until 30 s, or the 6th chunk built
    /// 13 s late. A failure is a stream that counts the chunks of its text
    /// alone, or a place back at another time: together they tell the
    /// text's class and the generation's, which the chunks of a reader that
    /// reads do not.
    #[tokio::test(start_paused = true)]
    async fn a_stream_read_past_its_end_counts_as_many_chunks_as_its_turn() {
        let (mut wrong, done) = (Vec::new(), ms(5_000));
        for (bytes, cap) in [(0, 8192), (2_700, 8192), (10_800, 8192), (10_800, 64)] {
            let text = "word ".repeat(bytes / 5);
            let read = queued(&text, done, Reader::OnTime, cap).await;
            let (start, n) = (read.start(), read.sent.len());
            let due = start + T * u32::try_from(n).unwrap();
            for reader in [Reader::Stalls(5, ms(30_000)), Reader::LateAt(6, ms(13_000))] {
                let late = queued(&text, done, reader, cap).await;
                if late.sent.len() != n || late.back != due {
                    wrong.push(format!(
                        "{bytes} bytes queued, cap {cap}, {reader:?}: {} chunks, the place \
                         back at {:?}; read, {n} chunks, the place back at {due:?}",
                        late.sent.len(),
                        late.back
                    ));
                }
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A sealed stream's turn, kept on a clock that keeps time and not
    /// read (a reader that left), ends when the clock sends the first chunk
    /// that is a power of two, 16 at least, at or after the one it was kept
    /// at: the time the last chunk leaves for a reader that reads. Past the
    /// cap, when it was kept. The cost, against the Padme turn of a whole
    /// answer begun at the request, is the table (docs/sdk-e2e.md).
    #[tokio::test(start_paused = true)]
    async fn a_kept_turn_ends_at_a_power_of_two_of_its_streams_chunks() {
        let table = [
            (0, 8192, 1_610, None),
            (50, 8192, 1_610, Some(1_000)),
            (1_000, 8192, 1_610, Some(1_000)),
            (1_600, 8192, 1_610, None),
            (1_601, 8192, 3_210, None),
            (1_700, 8192, 3_210, Some(1_800)),
            (3_300, 8192, 6_410, Some(3_600)),
            (6_500, 8192, 12_810, Some(7_200)),
            (6_500, 64, 6_500, None),
            (13_000, 8192, 25_610, Some(14_400)),
            (100_000, 8192, 102_410, Some(102_400)),
        ];
        for (done, cap, back, padme) in table {
            let asked = Instant::now();
            let place = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
            let end = TurnEnd::new(asked + T, T, cap);
            tokio::time::sleep(ms(done)).await;
            let held = place.clone().try_acquire_owned().ok();
            end.keep(crate::padding::Turn::of_place(held));
            let _back = place.acquire().await.unwrap();
            assert_eq!(asked.elapsed(), ms(back), "{done} ms, cap {cap}");
            if let Some(padme) = padme {
                let padded = crate::padding::release_after(ms(done), T);
                assert_eq!(padded, ms(padme), "{done} ms: a whole answer's");
            }
        }
    }

    /// A reader that stops reading, its connection kept open (the host can
    /// stall it), has the place back when the stream's clock would send
    /// the last chunk, as a reader that leaves. A failure is a place held
    /// while the reader stalls, or back at another time.
    #[tokio::test(start_paused = true)]
    async fn a_reader_that_stops_reading_has_the_place_back_on_the_clock() {
        let asked = Instant::now();
        let place = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
        let held = place.clone().try_acquire_owned().unwrap();
        let (writer, _client) = exchange();
        let (tx, rx) = unbounded_channel();
        let end = TurnEnd::new(asked + T, T, 8192);
        let clock = Clock::every(asked + T, T);
        let body = SealedStream::new(running(rx), E2eStream::DEFAULT, 8192, writer, clock)
            .ending(end.clone());
        tx.send(Event::Started).unwrap();
        tx.send(Event::Delta(crate::wiped::text("?"))).unwrap();
        let mut body = Box::pin(body);
        for _ in 0..3 {
            let frame = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await;
            assert!(matches!(frame, Some(Ok(_))));
        }
        tokio::time::sleep_until(asked + ms(900)).await;
        end.keep(crate::padding::Turn::of_place(Some(held)));
        tx.send(finale(1)).unwrap();
        let _back = place.acquire().await.unwrap();
        assert_eq!(asked.elapsed(), ms(1_610), "chunk 16's time");
        drop(body);
    }

    /// A stream that ends before its generation (cut at its cap, or 90 s
    /// without a token) holds the turn until the generation is over, then
    /// to the next power of two of its clock's chunks; past the cap, to the
    /// generation's end. A failure is a place back while the model runs.
    #[tokio::test(start_paused = true)]
    async fn a_stream_that_ends_before_its_generation_holds_the_turn_past_it() {
        let mut talks = vec![(ms(100), Event::Started)];
        talks.extend((1..150).map(|i| (ms(100 + 50 * i), Event::Delta(crate::wiped::text("go ")))));
        let cases = [
            (64, talks, ms(8_000), ms(6_410), ms(8_000)),
            (
                8192,
                vec![(ms(100), Event::Started)],
                ms(150_000),
                ms(102_410),
                ms(204_810),
            ),
        ];
        for (cap, script, over, last, back) in cases {
            let asked = Instant::now();
            let place = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
            let held = place.clone().try_acquire_owned().unwrap();
            let (writer, _client) = exchange();
            let (tx, rx) = unbounded_channel();
            let end = TurnEnd::new(asked + T, T, cap);
            let kept = end.clone();
            tokio::spawn(async move {
                for (at, event) in script {
                    tokio::time::sleep_until(asked + at).await;
                    let _ = tx.send(event);
                }
                tokio::time::sleep_until(asked + over).await;
                kept.keep(crate::padding::Turn::of_place(Some(held)));
            });
            let clock = Clock::every(asked + T, T);
            let body =
                SealedStream::new(running(rx), E2eStream::DEFAULT, cap, writer, clock).ending(end);
            let mut body = Box::pin(body);
            let mut sent = Duration::ZERO;
            while let Some(frame) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
                frame.unwrap();
                sent = asked.elapsed();
            }
            assert_eq!(sent, last, "cap {cap}: the last chunk");
            let _back = place.acquire().await.unwrap();
            assert_eq!(asked.elapsed(), back, "cap {cap}: the place");
        }
    }

    /// A word of the text of [`unread`]'s streams: what a copy of it holds.
    const WORD: &[u8] = b"word";

    /// One stream whose generation sends the first half of `text` 1 ms
    /// after the request and the rest at 900 ms, and is over at 1 s with its
    /// receipt, its turn kept as the TD keeps it ([`over`]); its reader
    /// takes five chunks and no more: the stream has not heard the second
    /// half, nor the generation's end. Its body is dropped `dropped` after
    /// the request, or kept to the turn's end and never read again (`None`:
    /// a reader that stops reading, its connection kept). Gives when the
    /// queue place came back, after the request, and whether the turn kept
    /// a copy of the text at each of `looks` after the request
    /// ([`TurnEnd::keeps_text`]).
    async fn unread(
        text: &str,
        dropped: Option<Duration>,
        looks: &[Duration],
    ) -> (Duration, Vec<bool>) {
        let asked = Instant::now();
        let place = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
        let held = place.clone().try_acquire_owned().unwrap();
        let back = tokio::spawn(async move {
            let _back = place.acquire().await.unwrap();
            asked.elapsed()
        });
        let (writer, _client) = exchange();
        let (tx, rx) = unbounded_channel();
        let end = turn_end(asked, 8192);
        {
            let (end, text) = (end.clone(), text.to_string());
            tokio::spawn(async move {
                let (first, second) = text.split_at(text.len() / 2);
                tokio::time::sleep_until(asked + ms(1)).await;
                let _ = tx.send(Event::Started);
                let _ = tx.send(Event::Delta(crate::wiped::text(first)));
                tokio::time::sleep_until(asked + ms(900)).await;
                let _ = tx.send(Event::Delta(crate::wiped::text(second)));
                tokio::time::sleep_until(asked + ms(1_000)).await;
                let last = finale(1);
                over(&end, held, &text, &last).await;
                let _ = tx.send(last);
            });
        }
        let clock = Clock::every(asked + T, T);
        let body = SealedStream::new(running(rx), E2eStream::DEFAULT, 8192, writer, clock);
        let mut body = Some(Box::pin(body.ending(end.clone())));
        for _ in 0..5 {
            let read = body.as_mut().unwrap();
            let frame = std::future::poll_fn(|cx| read.as_mut().poll_frame(cx)).await;
            assert!(matches!(frame, Some(Ok(_))));
        }
        // The drop and the looks, in the order of their times.
        let mut acts: Vec<(Duration, bool)> = looks.iter().map(|at| (*at, false)).collect();
        acts.extend(dropped.map(|at| (at, true)));
        acts.sort();
        let mut kept = Vec::new();
        for (at, drops) in acts {
            tokio::time::sleep_until(asked + at).await;
            if drops {
                body = None;
            } else {
                kept.push(end.keeps_text(WORD));
            }
        }
        let back = back.await.unwrap();
        drop(body);
        (back, kept)
    }

    /// SECURITY: a stream's body dropped before it heard its generation's
    /// end leaves its turn no copy of the answer's text, and the turn ends
    /// at the chunk it would have ended at with its body kept. The
    /// generation is over at 1 s with 130 kB the stream has not sent, half
    /// of them not heard: its turn projects 1024 chunks, 102.4 s. Kept and
    /// never read again, the body's turn keeps its copies (the count is
    /// projected again at each chunk built) and the place is back when the
    /// clock sends chunk 1024. Dropped at 30 s, as a connection closed for a
    /// reader that stopped reading: from the drop on the turn keeps no copy
    /// of the text, the plan's or the generation's, and the place is back
    /// at that same chunk. A failure is the answer's text kept by a turn
    /// for up to 102 s after its stream's body is gone, or a drop that
    /// moves the turn's end.
    #[tokio::test(start_paused = true)]
    async fn a_body_dropped_unread_leaves_its_turn_no_copy_of_the_text() {
        let text = "word ".repeat(26_000);
        let looks = [ms(1_500), ms(31_000)];
        let (kept_back, kept) = unread(&text, None, &looks).await;
        assert_eq!(
            kept_back,
            T * 1024 + PREPARE_AHEAD,
            "the turn of a body kept unread does not end at chunk 1024"
        );
        assert_eq!(kept, [true, true], "a body kept unread: its turn's copies");
        let (back, kept) = unread(&text, Some(ms(30_000)), &looks).await;
        assert!(
            kept[0],
            "no copy to project from before the body is dropped"
        );
        assert!(
            !kept[1],
            "the turn keeps a copy of the answer's text after its stream's body is dropped"
        );
        assert_eq!(
            back, kept_back,
            "the turn of a body dropped does not end at the chunk of a body kept"
        );
    }

    /// SECURITY: the same when the body is dropped before its turn is kept
    /// (a reader gone while its generation ends). Dropped at 600 ms, the
    /// turn kept at 1 s with the generation's whole text: no copy of the
    /// text is kept from the drop on, neither the plan's before the turn is
    /// kept (700 ms) nor the generation's after it (1.5 s), and the place is
    /// back at chunk 1024, as with the body kept: the count is projected
    /// from what the plan counted, once, as the turn is kept. A failure is
    /// the text kept by the turn of a body gone, or a turn that ends on the
    /// generation's clock for it.
    #[tokio::test(start_paused = true)]
    async fn a_body_dropped_before_its_turn_is_kept_leaves_it_no_copy_either() {
        let text = "word ".repeat(26_000);
        let (kept_back, _) = unread(&text, None, &[]).await;
        assert_eq!(kept_back, T * 1024 + PREPARE_AHEAD);
        let (back, kept) = unread(&text, Some(ms(600)), &[ms(700), ms(1_500)]).await;
        assert_eq!(
            kept,
            [false, false],
            "the turn keeps a copy of the answer's text after its stream's body is dropped \
             (before the turn is kept, after it)"
        );
        assert_eq!(
            back, kept_back,
            "the turn of a body dropped does not end at the chunk of a body kept"
        );
    }

    /// SECURITY: a stream that ended before its generation (90 s without a
    /// token: its last chunk is the 1024th) keeps no copy of what the
    /// generation sent once its turn is kept, its body dropped or not: its
    /// count of chunks is known, nothing is left to project. The generation
    /// is over at 150 s; the turn ends when the clock sends chunk 2048, as
    /// before. A failure is the generation's text kept from 150 s to 204 s
    /// by a turn that counts nothing from it.
    #[tokio::test(start_paused = true)]
    async fn a_stream_ended_before_its_generation_keeps_no_copy_of_its_text() {
        let asked = Instant::now();
        let place = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
        let held = place.clone().try_acquire_owned().unwrap();
        let (writer, _client) = exchange();
        let (tx, rx) = unbounded_channel();
        let end = turn_end(asked, 8192);
        let clock = Clock::every(asked + T, T);
        let body = SealedStream::new(running(rx), E2eStream::DEFAULT, 8192, writer, clock);
        let mut body = Box::pin(body.ending(end.clone()));
        tx.send(Event::Started).unwrap();
        let mut sent = Duration::ZERO;
        while let Some(frame) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
            frame.unwrap();
            sent = asked.elapsed();
        }
        assert_eq!(sent, T * 1024 + PREPARE_AHEAD, "the last chunk");
        tokio::time::sleep_until(asked + ms(150_000)).await;
        over(&end, held, "word word", &finale(2)).await;
        tokio::time::sleep_until(asked + ms(151_000)).await;
        assert!(
            !end.keeps_text(WORD),
            "the turn of a stream that ended keeps a copy of what its generation sent"
        );
        let _back = place.acquire().await.unwrap();
        assert_eq!(asked.elapsed(), T * 2048 + PREPARE_AHEAD, "the place");
        drop(body);
    }

    /// SECURITY: a plan cut to what it counts ([`Plan::counts_only`]) holds
    /// no byte of the answer's text and projects the count of chunks it
    /// gave. Swept over answers of 0 to 12 kB (quotes, line feeds and
    /// two-byte letters among them, which a chunk's room cuts at whole
    /// characters), heard to a third, two thirds or whole by a plan that has
    /// built 0 to 9 chunks, and over the three ways a generation ends: its
    /// receipt, an error, cancelled. A failure is a count that moves when
    /// the text is let go (the turn of a body dropped would end at another
    /// chunk), or text left in the plan.
    #[test]
    fn a_plan_cut_to_its_counts_projects_the_count_it_gave() {
        let unit = "w\u{f6}rd \"q\"\n ";
        let (mut cases, mut counts) = (0, std::collections::BTreeSet::new());
        let plans = [
            (1, 0),
            (1, 1),
            (1, 4),
            (2, 2),
            (2, 9),
            (3, 0),
            (3, 3),
            (3, 7),
        ];
        for units in (0..=1200).step_by(7) {
            let text = unit.repeat(units);
            for (thirds, built) in plans {
                // Heard to a whole number of units: a whole number of characters.
                let heard = units * thirds / 3 * unit.len();
                let mut plan = Plan {
                    tick: E2eStream::DEFAULT,
                    framer: Some(stream_framer(E2eStream::DEFAULT)),
                    events: Some(Events::new(&shape())),
                    pending: crate::wiped::Text::default(),
                    finale: None,
                    failure: None,
                    started: false,
                    heard_text: 0,
                    built: 0,
                    cap: 8192,
                    floor: 0,
                };
                plan.hear(Event::Started);
                if heard > 0 {
                    plan.hear(Event::Delta(crate::wiped::text(&text[..heard])));
                }
                for _ in 0..built {
                    assert!(matches!(plan.step(), Ok((_, false))));
                }
                let mut cut = plan.clone();
                cut.counts_only();
                assert!(cut.pending.is_empty(), "text not yet queued is kept");
                let mut queue = cut.framer.clone().unwrap();
                assert_eq!(queue.queued(), plan.framer.as_ref().unwrap().queued());
                while queue.queued() > 0 {
                    let chunk = queue.chunk().unwrap();
                    assert!(
                        !chunk.windows(2).any(|w| w == b"rd"),
                        "text is kept in the queue"
                    );
                }
                let lasts = [
                    Some(finale(3)),
                    Some(Event::Error(crate::stream::GENERATION_FAILED)),
                    None,
                ];
                for last in lasts {
                    let rest = Rest {
                        started: true,
                        text: crate::wiped::text(&text),
                        last,
                    };
                    let gave = plan.clone().last_chunk(Some(&rest));
                    assert!(gave.is_some());
                    assert_eq!(
                        cut.clone().last_chunk(Some(&rest)),
                        gave,
                        "{} bytes, {heard} heard, {built} chunks built",
                        text.len()
                    );
                    counts.extend(gave);
                    cases += 1;
                }
            }
        }
        assert!(cases > 4000, "{cases} cases");
        assert!(
            [16, 32, 64, 128].iter().all(|n| counts.contains(n)),
            "counts reached: {counts:?}"
        );
    }

    /// The cap: the largest power of two whose last chunk leaves before the
    /// session's end less 60 s, and within the relay's 15 minutes.
    #[test]
    fn the_cap_follows_the_session_end_and_the_relays_wait() {
        let c = E2eStream::DEFAULT;
        assert_eq!(cap(&c, NOW, NOW + 3600), Some(8192));
        assert_eq!(cap(&c, NOW, NOW + 60 + 100), Some(512), "999 ticks fit");
        assert_eq!(cap(&c, NOW, NOW + 60 + 2), Some(16), "19 ticks fit");
        assert_eq!(cap(&c, NOW, NOW + 60 + 1), None, "9 ticks fit");
        assert_eq!(cap(&c, NOW, NOW), None);
        let slow = E2eStream {
            chunk_bytes: 256,
            tick_ms: 1000,
        };
        assert_eq!(cap(&slow, NOW, NOW + 3600), Some(512));
    }
}
