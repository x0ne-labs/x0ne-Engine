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
//!   was admitted, an error event in a 200, at the next size;
//! - a stream is [`cap`](crate::e2e_stream::cap) chunks at most: past the 15 minutes the relay
//!   waits, or past the session's end less the relay's 60 s, it ends at its
//!   cap with an error event, its generation cancelled: no receipt is ever
//!   signed for a stream past the session's end.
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
    /// Admitted: the generation's events and the stream's shape.
    Running {
        rx: UnboundedReceiver<Event>,
        shape: Shape,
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
    fn project(&mut self) {
        if self.kept.is_none() || self.last.is_some() || matches!(self.count, Some((_, true))) {
            return;
        }
        self.count = None;
        let Some((plan, listening)) = &self.plan else {
            return;
        };
        let heard = !listening || plan.finale.is_some() || plan.failure.is_some();
        let rest = match &self.rest {
            _ if heard => None,
            Some(rest) => Some(rest),
            None => return,
        };
        self.count = plan.clone().last_chunk(rest).map(|n| (n, heard));
        if heard {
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
        })))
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

impl Plan {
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
            Event::Final(finale) => self.finale = Some(finale),
            Event::Failed(status, message) => {
                self.fail(error_event(&message, Some(status.as_u16())));
            }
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
            Start::Running { rx, shape } => {
                body.plan.framer = Some(Framer::new(tick, 200, "text/event-stream", &[]));
                body.plan.events = Some(Events::new(&shape));
                body.rx = Some(rx);
            }
        }
        body
    }

    /// The body holds `place`, a place among the open streams, to its end.
    #[must_use]
    pub fn holding(self, place: Option<tokio::sync::OwnedSemaphorePermit>) -> Self {
        Self {
            _place: place,
            ..self
        }
    }

    /// The body builds each chunk under `turn`, on its clock, which tells
    /// the turn what it holds, and holds the stream to the chunk the turn
    /// ended at, if the turn ended first; it ends the turn as its last
    /// chunk leaves, if the turn was kept before that chunk was built: the
    /// queue place is back before the caller reads the end.
    #[must_use]
    pub fn ending(self, turn: TurnEnd) -> Self {
        turn.holds(&self.plan, self.rx.is_some());
        Self {
            turn: Some(turn),
            ..self
        }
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
        Ok((Bytes::from(bytes.map_err(|_| Broken)?), last))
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
        let asked = Instant::now();
        let (tx, rx) = unbounded_channel();
        let (writer, client) = exchange();
        let body = SealedStream::new(start(rx), c, cap, writer, Clock::every(asked + T, T));
        let player = tokio::spawn(play(tx, script, asked, hold));
        let mut body = Box::pin(body);
        let (mut trace, mut wire) = (Trace::new(), Vec::new());
        while let Some(frame) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
            let data = frame.unwrap().into_data().unwrap();
            trace.push((asked.elapsed(), data.len()));
            wire.push(data);
        }
        drop(body);
        let cancelled = player.await.unwrap();
        let (status, content) = open(client, &wire);
        Ran {
            trace,
            status,
            content,
            cancelled,
        }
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
        Start::Running { rx, shape: shape() }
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
        // on 2026-11-18, the caller's reference too: 10938 B.
        assert_eq!((block, widest, real), (10_938, -4149, -3411));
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
    /// faster than a tick: the largest real receipt (10938 bytes) does not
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
