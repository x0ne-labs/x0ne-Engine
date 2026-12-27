//! The session batch: requests served together by an engine that is not blind
//! (x0ne Core's `SessionEngine`). A step holds the rows of the
//! requests that have one and at most one chunk of one prompt; its time
//! follows how many of them run, which the host may learn
//! (docs/limitations.md, "A batch tells the host how many of the client's
//! requests run").
//!
//! Under the session scope `sealed_caller` the step thread admits the
//! requests of one batch key at a time, nothing of one client is ever in a
//! step of another, and the steps run back to back.
//!
//! Under the scope `across_callers`
//! ([`SessionBatchModel`](crate::session_batch::SessionBatchModel::across_callers))
//! it admits sealed requests of different keys together: each keeps its lane,
//! its pages and its session, one key holds a quarter of the lanes at most,
//! and a request of no secret is refused. The thread goes by turns, and a
//! turn's times are computed from lengths and counts alone
//! ([`TurnTime`](crate::session_batch::TurnTime)).
//!
//! An engine that steps the session batch is a
//! [`SessionStep`](crate::session_batch::SessionStep): x0ne Core's
//! (`crate::core_backend::CoreSessionStep`, linked with `cuda`), or a stand-in
//! in the tests. This file is the Engine's side of it: the step thread, and
//! the session ([`crate::stepped::LogitsSession`]) each request decides its
//! tokens through, as it does on one request at a time.
//!
//! A request's life, on the step thread:
//!
//! - it takes a place in the line, in one atomic step, or is refused busy
//!   when the line is full ([`LineFull`](crate::session_batch::LineFull)),
//!   then joins, its place with it: the place stays taken for as long as
//!   the thread holds the request in its line, its message in the channel
//!   included, whatever its caller does meanwhile; the request at the head
//!   of the line is opened when it is of the batch's key (or no lane holds a
//!   request, or across callers) and the engine can open it
//!   ([`SessionStep::can_open`](crate::session_batch::SessionStep::can_open):
//!   a free lane, and free pages for every position it may write,
//!   `prompt + max_tokens - 1`). Until then it waits, and every request
//!   behind it waits with it: first come, first served; except across callers,
//!   the batch drains before it changes hands. Its wait is bounded on its own
//!   clock, from the instant its place was taken
//!   ([`Line::wait`](crate::session_batch::Line::wait)): past it, it is
//!   refused busy too
//!   ([`LineWaitExpired`](crate::session_batch::LineWaitExpired));
//! - a request that no engine of this shape could ever open is refused
//!   before it joins (413, [`crate::backend::OverClass`]), and refused again
//!   by the thread if one ever reaches the head of the line with every lane
//!   free: no request waits for pages that cannot come;
//! - only once it is opened, its lane and pages held, is its caller told it
//!   started ([`crate::backend::TokenSink::started`], the 200 of a stream):
//!   every refusal above comes before, and is an HTTP status;
//! - its prompt goes through the engine one chunk a step. Of the prompts
//!   being read, the one with the fewest chunks left is read first, and the
//!   oldest has one chunk in every `OLDEST_EVERY`: a short question does
//!   not wait for a document to be read, and a document is read in twice
//!   the chunks at most that it took in the order they came. A prompt is
//!   cut the same way in any order. Its last chunk gives its
//!   first token, and each step after it one more: picked on the device
//!   (greedy), or on the host from its row (sampling, a schema), the token
//!   handed back for the next step;
//! - its answer is decided on a thread of its own, which owns everything
//!   the model holds of the request, its prepared prompt first (`Ready`),
//!   and hands each piece of text to its caller's thread, where the
//!   caller's sink is called, and
//!   waits for that call [`Line::reader`](crate::session_batch::Line::reader)
//!   at most (`Handed`): a reader that takes nothing for that long has its
//!   delivery closed, before its lane's release and after it, and what the
//!   request still held is dropped then, zeroed: the outputs its session
//!   had not taken, the prompt's ids, the text and the ids so far. The
//!   piece handed to a call of the caller's sink is the caller's from the
//!   hand-over ([`crate::backend::TokenSink`]): a call is not interrupted,
//!   and one that does not return keeps that piece, on its caller's
//!   thread, and nothing else of the request; the request ends with
//!   [`ReaderStalled`](crate::session_batch::ReaderStalled). A request
//!   that asks for no token is answered the same way, with no lane;
//! - it ends with a
//!   [`LaneOp::Release`](crate::session_batch::LaneOp::Release) in the next
//!   step on every way out: its last token computed (whatever its reader has
//!   taken of the text, which waits in host memory, its reader's bound at
//!   most), its caller gone (its departure published before its release is
//!   sent: the thread looks at it before it opens the request and before
//!   it engages a step, and that look and the launch of what it engages,
//!   the open or the step submitted by the engine, are one under the request's
//!   lock, which its caller takes to publish (`Gone`): no chunk and no row
//!   of the request is launched once the publication is over, and a
//!   publication waits for one launch at most, never for a step's run), an
//!   error or a panic of its session (`LaneSession`'s `finish` and `Drop`),
//!   a row with no finite maximum
//!   ([`FAILED_WORD`](crate::core_batch::FAILED_WORD)), or a session that
//!   took nothing of what it was owed for
//!   [`Line::reader`](crate::session_batch::Line::reader), whichever way
//!   its lane picks
//!   ([`ReaderStalled`](crate::session_batch::ReaderStalled): a lane is
//!   never held for a reader that does not read); the engine zeroes its
//!   pages in that step and frees its lane, which the thread checks before
//!   it tells the session.
//!
//! A step's error, a panic of the thread or a lane the engine did not free
//! stops the batch: every request in a lane is told that the batch engine
//! stopped (`STOPPED`) and nothing else, and every lane is cleared
//! ([`SessionStep::scrub_all`](crate::session_batch::SessionStep::scrub_all)).
//! A request in the line, which no launch held, and any request sent after,
//! is told the model is out of service
//! ([`OutOfService`](crate::session_batch::OutOfService),
//! invariant 9): the TD's 503 its caller may send to another node, of
//! whatever key, and the model serves nothing more
//! ([`crate::backend::LoadedModel::out_of_service`]).
//!
//! Client data on the way travels in [`crate::wiped`] buffers (a prompt's
//! ids, a row, a token, a word), and the ops a step is handed are zeroed
//! after it.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::time::{Duration, Instant};

use tokenizers::Tokenizer;
use zeroize::{Zeroize, Zeroizing};

use crate::backend::{
    BatchKey, Completion, GenerationParams, Isolation, LoadedModel, NoSink, OverClass, TokenSink,
};
use crate::core_batch::{Mode, DUMMY_WORD, FAILED_WORD};
use crate::prompt::Prompt;
use crate::stepped::{self, DevicePick, LogitsSession, Prepared, TableCache};
use crate::wiped;

/// The most lanes a session engine serves (x0ne Core's `session::MAX_LANES`),
/// as many as the relay gives a TD (`local_api::MAX_TD_LANES`).
pub const LANES_AT_MOST: usize = 32;

/// Positions in one page of K/V (x0ne Core's `session::PAGE`): a lane's
/// context is a whole number of them.
pub const PAGE: usize = 128;

/// A chunk is this many rows times a power of two (x0ne Core's
/// `session::CHUNK_ALIGN`), at most [`CHUNK_AT_MOST`].
pub const CHUNK_ALIGN: usize = 64;

/// The largest chunk x0ne Core's session engine takes.
pub const CHUNK_AT_MOST: usize = 4096;

/// The oldest prompt being read has a chunk at least once in this many. So a
/// prompt with n chunks left, its own and those of the prompts opened before
/// it, is read within `OLDEST_EVERY * n` chunks, however many shorter ones
/// join: in the order they came it took n.
const OLDEST_EVERY: usize = 2;

/// How long a turn of the step thread lasts across callers, for one model on
/// the card it is served on: whole microseconds, the longest such turns take
/// and a margin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnTime {
    /// A whole chunk read at position 0; a short one counts as whole.
    pub read: u64,
    /// More, per 1,000 positions before the chunk.
    pub read_per_1000: u64,
    /// More, when a lane answers (it is past its prompt and not at its end),
    /// and in every turn that reads nothing.
    pub write: u64,
    /// More, per 1,000 positions the lanes that answer hold together.
    pub write_per_1000: u64,
    /// More, per page given back.
    pub page: u64,
}

impl TurnTime {
    /// SECURITY: the time of a turn that reads a chunk at position `chunk`, or
    /// none, from lengths and counts alone. A lane that answers counts the
    /// turns since its prompt was read, not its tokens: the time does not say
    /// whose token was there.
    fn of(&self, chunk: Option<usize>, lanes: &[Option<Lane>]) -> Duration {
        let and_per_1000 = |base: u64, each: u64, positions: usize| {
            let more = each.saturating_mul(positions as u64).div_ceil(1000);
            base.saturating_add(more)
        };
        let read = chunk.map(|at| and_per_1000(self.read, self.read_per_1000, at));
        let mut answering = chunk.is_none().then_some(0_usize);
        let mut pages = 0_u64;
        for l in lanes.iter().flatten() {
            if l.release {
                let positions = l.prompt.len().saturating_add(l.budget).saturating_sub(1);
                pages = pages.saturating_add(positions.div_ceil(PAGE) as u64);
            } else if l.live {
                let held = l.prompt.len().saturating_add(l.turns.min(l.budget));
                answering = Some(answering.unwrap_or(0).saturating_add(held));
            }
        }
        let written = answering.map(|held| and_per_1000(self.write, self.write_per_1000, held));
        let parts = [read, written, Some(self.page.saturating_mul(pages))];
        let time = parts.into_iter().flatten().fold(0, u64::saturating_add);
        Duration::from_micros(time)
    }
}

/// What the step thread is told of the scope `across_callers`.
#[derive(Clone)]
struct Across {
    turn: TurnTime,
    late: std::sync::Arc<LateCounts>,
}

/// What came past its time across callers, counted and nothing more.
#[derive(Default)]
struct LateCounts {
    /// [`SessionBatchModel::late_steps`].
    steps: AtomicU64,
    /// [`SessionBatchModel::tokens_not_in_time`].
    tokens: AtomicU64,
    /// Of each turn that had a step so far, when its results were to go out
    /// and how long it was: for the tests.
    #[cfg(test)]
    turns: std::sync::Mutex<Vec<(Instant, Duration)>>,
}

impl LateCounts {
    /// One more of `count`. The log has the count alone, at 1, 2, 4, 8...
    fn one_more(count: &AtomicU64, what: &'static str) {
        let late = count.fetch_add(1, Ordering::SeqCst).saturating_add(1);
        if late.is_power_of_two() {
            eprintln!("x0ne-infer: session batch across callers: {late} {what}");
        }
    }
}

impl Across {
    /// SECURITY: waits until the results of a turn go out, and gives that
    /// time: `at`, whatever its step held. A step that ended later is counted,
    /// and its results go out whole turns of `time` later, so that how late it
    /// was does not show.
    fn hold_until(&self, at: Instant, time: Duration) -> Instant {
        let past = Instant::now().saturating_duration_since(at);
        let mut out = at;
        if !past.is_zero() {
            LateCounts::one_more(&self.late.steps, "late steps");
            let turn = time.saturating_add(BETWEEN_TURNS);
            let turns = past.as_nanos().div_ceil(turn.as_nanos());
            out += turn.saturating_mul(u32::try_from(turns).unwrap_or(u32::MAX));
        }
        std::thread::sleep(out.saturating_duration_since(Instant::now()));
        out
    }
}

/// What a request whose row had no finite maximum is told: one fixed text,
/// which names no value of it.
const FAILED: &str = "the batch engine could not compute this answer";

/// What every request in or waiting for a batch that stopped is told.
const STOPPED: &str = "the batch engine stopped";

/// How long the thread waits, after a step that handed rows to sessions
/// that pick their tokens on the host, for those tokens before it runs the
/// next step without them: a host pick that comes later goes into the step
/// after. Steps are otherwise back to back, except across callers.
const HOST_PICK_WAIT: Duration = Duration::from_millis(5);

/// Across callers, the time from the results of a turn to the next one: for
/// the lanes that pick on the host, and the same when none does.
const BETWEEN_TURNS: Duration = Duration::from_millis(3);

/// Requests a session batch keeps in its line, per lane: past `lanes` times
/// this, a request is refused busy ([`LineFull`]) before it joins, whatever
/// the caller's own admission lets through.
pub const LINE_PER_LANE: usize = 4;

/// The longest a request waits in the line for a lane and its pages,
/// counted on its own clock from the instant its place in the line was
/// taken: past it, it is refused busy with the wait's own error
/// ([`LineWaitExpired`]: 503, `Retry-After`), its place given back. Never
/// [`crate::backend::Cancelled`], which says its caller left.
pub const LINE_WAIT_AT_MOST: Duration = Duration::from_secs(120);

/// The longest a lane is held for a session that makes no progress: past
/// it, the lane and its pages are released at the next step, mid-answer,
/// and the request ends with [`ReaderStalled`] (a stream's error event).
/// One bound for every lane, whichever way it picks. A lane that picks on
/// the host owes a token after each row, and its session hands it over once
/// its reader has taken the text before it: the clock runs from the row to
/// the token. A lane that picks on the device is fed by the device whatever
/// its reader does: its session owes the taking of each word it is sent,
/// and the clock runs while a word waits, starting again each time the
/// session has taken one. Either lane is released at its last token
/// whatever its reader does: that bound is for the generation still to come.
///
/// The same bound holds the request's delivery, before the lane's release
/// and after it: each piece of text handed to the caller's sink is waited
/// for this long (`Handed`), and a reader that takes nothing for it has its
/// delivery closed and its request's outputs dropped, zeroed, whether or
/// not the call of its sink ever returns. A server of this model closes a
/// connection that takes no byte of an answer for as long
/// (`crate::server::write_stall`).
pub const READER_WAIT_AT_MOST: Duration = Duration::from_secs(30);

/// How often a request that waits for its first token (in the line, or in
/// its prompt's chunks) looks whether its caller is still there: the
/// period of its looks, each one this long after the one before, and what
/// the host's scheduler adds to a wait and to the hand-over of the look. A
/// caller who leaves is seen at the next look: its request leaves the line
/// then, or, opened meanwhile, has its lane released at the step after the
/// one under way. The departure is published at that look, and nothing of
/// the request is launched once the publication is over (`Gone`).
const CALLER_LOOK_EVERY: Duration = Duration::from_millis(20);

/// The line of a session batch: how many requests may wait in it, for how
/// long, and how long a lane is held for a session that makes no progress.
/// A served model's line is within the bounds of [`Line::of`]
/// ([`SessionBatchModel::over_with`] refuses any other); the tests alone
/// build a line past them, where a duration no clock holds
/// (`Duration::MAX`) is a bound never reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Line {
    pub at_most: usize,
    pub wait: Duration,
    /// How long a lane is held for a session that makes no progress
    /// ([`READER_WAIT_AT_MOST`]).
    pub reader: Duration,
}

impl Line {
    /// The line of an engine of `lanes` lanes: [`LINE_PER_LANE`] a lane,
    /// [`LINE_WAIT_AT_MOST`] each, [`READER_WAIT_AT_MOST`] for a reader.
    pub fn of(lanes: usize) -> Self {
        Self {
            at_most: lanes.saturating_mul(LINE_PER_LANE),
            wait: LINE_WAIT_AT_MOST,
            reader: READER_WAIT_AT_MOST,
        }
    }

    /// Whether this line is one a served model of `lanes` lanes may have: a
    /// place at least and [`LINE_PER_LANE`] a lane at most, a wait of
    /// [`LINE_WAIT_AT_MOST`] at most, a reader's bound of
    /// [`READER_WAIT_AT_MOST`] at most. No constructor of a served model
    /// lifts a bound.
    pub fn check(&self, lanes: usize) -> anyhow::Result<()> {
        let places = lanes.saturating_mul(LINE_PER_LANE);
        anyhow::ensure!(self.at_most >= 1, "session batch: a line of no place");
        anyhow::ensure!(
            self.at_most <= places,
            "session batch: a line of {} places, at most {LINE_PER_LANE} a lane ({places})",
            self.at_most
        );
        anyhow::ensure!(
            self.wait <= LINE_WAIT_AT_MOST,
            "session batch: a wait in the line of {:?}, at most {LINE_WAIT_AT_MOST:?}",
            self.wait
        );
        anyhow::ensure!(
            self.reader <= READER_WAIT_AT_MOST,
            "session batch: a reader's bound of {:?}, at most {READER_WAIT_AT_MOST:?}",
            self.reader
        );
        Ok(())
    }
}

/// A request refused because the line of the session batch is full: the
/// TD's busy answer (503, `Retry-After`), which a caller may send again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{}", crate::server::BUSY_MESSAGE)]
pub struct LineFull;

/// A request that waited in the line for [`Line::wait`] and was given no
/// lane: the TD's busy answer too (503, `Retry-After`), with a sentence of
/// its own; a caller may send it again. Decided before its caller is told
/// anything started, and never a cancel: its caller was still there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{}", crate::server::LINE_WAIT_MESSAGE)]
pub struct LineWaitExpired;

/// A request whose reader took nothing for [`Line::reader`]: its lane was
/// released because its session handed over no token or took no word for
/// that long, or its delivery was closed because a piece of text handed to
/// its caller's sink was not taken for that long, the lane released before
/// or not. What was computed for it is dropped, zeroed, and the request
/// fails (a stream's error event). It names no value of the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the answer's reader took no token in time: its lane was released")]
pub struct ReaderStalled;

/// SECURITY (invariant 9): a request the batch had not opened
/// when it stopped (it waited in the line, behind requests of its key or of
/// another), or sent after: nothing of it was launched, and the model
/// serves nothing more ([`crate::backend::LoadedModel::out_of_service`]).
/// The TD's answer is a 503 with `Retry-After` and
/// [`crate::server::OUT_OF_SERVICE_CODE`]: its caller may send it again, to
/// another node. A request a launch held is told the batch stopped instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{}", crate::server::OUT_OF_SERVICE_MESSAGE)]
pub struct OutOfService;

/// A request that names no caller, on a node whose steps hold different
/// callers' ([`SessionBatchModel::across_callers`]): a `/v1` request, or a
/// sealed one with no valid batch secret. Refused before it takes a place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "this node computes different callers' requests in the same steps: it takes sealed requests \
     that carry a batch secret (x0ne.batch_secret, 64 lowercase hex digits), and no other"
)]
pub struct SecretRequired;

/// A place in the line of a session batch: taken by the request before it
/// joins, and carried by its join, then by the thread's entry for it, for
/// as long as the step thread holds the request in its line, the message
/// in its channel included. Given back when this is dropped: as the thread
/// opens the request (out of the line, into its lane), refuses it, or takes
/// it out of the line at its release (its caller gone, its wait expired),
/// and as the thread's line and its channel are dropped when it stops or
/// unwinds, whatever it had read. A caller that leaves returns at once; its
/// place follows its request, which the thread holds until it has read the
/// release: the requests held, the channel's among them, never pass
/// [`Line::at_most`].
struct Place(std::sync::Arc<std::sync::atomic::AtomicUsize>);

impl Place {
    /// One more place of `line`, unless `at_most` are taken: one atomic
    /// step, so two requests never take the last place both.
    fn take(line: &std::sync::Arc<std::sync::atomic::AtomicUsize>, at_most: usize) -> Option<Self> {
        line.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |taken| {
            (taken < at_most).then_some(taken + 1)
        })
        .ok()
        .map(|_| Self(line.clone()))
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The shape of a session engine: `lanes` requests at once, each of at most
/// `max_ctx` positions, `pages` pages of K/V shared by the lanes (0: as many
/// as the device holds), prompt chunks of `chunk` rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionShape {
    pub lanes: usize,
    pub max_ctx: usize,
    pub pages: usize,
    pub chunk: usize,
}

impl SessionShape {
    /// The bounds of x0ne Core's session engine, checked before it is built.
    pub fn check(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            (1..=LANES_AT_MOST).contains(&self.lanes),
            "session batch: {} lanes, 1 to {LANES_AT_MOST}",
            self.lanes
        );
        anyhow::ensure!(
            self.max_ctx >= PAGE && self.max_ctx.is_multiple_of(PAGE),
            "session batch: a context of {} positions, a whole number of pages of {PAGE}",
            self.max_ctx
        );
        anyhow::ensure!(
            self.chunk >= CHUNK_ALIGN
                && self.chunk <= CHUNK_AT_MOST
                && self.chunk.is_multiple_of(CHUNK_ALIGN)
                && (self.chunk / CHUNK_ALIGN).is_power_of_two(),
            "session batch: a chunk of {} rows, {CHUNK_ALIGN} times a power of two, at most \
             {CHUNK_AT_MOST}",
            self.chunk
        );
        Ok(())
    }

    /// The most tokens one request holds, prompt and completion together:
    /// its context, and no more than the pages hold. A request past it is
    /// refused before it joins ([`OverClass`]), so every request that joins
    /// can be opened once the batch is empty.
    pub fn class(&self) -> usize {
        self.max_ctx.min(self.pages.saturating_mul(PAGE))
    }
}

/// What a step does with one lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneOp {
    /// No row: a free lane, a prompt between its chunks, a request whose
    /// next token is not there.
    Idle,
    /// The request's next position: the argmax of its last row
    /// (`host_token: None`), or the token the host picked.
    Next { host_token: Option<u32> },
    /// The request is over: its pages are zeroed and its lane freed in this
    /// step.
    Release,
}

/// A host token zeroed in place before the op is idle again.
impl Zeroize for LaneOp {
    fn zeroize(&mut self) {
        if let Self::Next {
            host_token: Some(t),
        } = self
        {
            t.zeroize();
        }
        *self = Self::Idle;
    }
}

/// One chunk of one prompt: `tokens` at positions `offset..`, `offset` a
/// multiple of the shape's chunk, every chunk but the `last` one full.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkIn<'a> {
    pub lane: usize,
    pub offset: usize,
    pub tokens: &'a [u32],
    pub last: bool,
}

/// An engine that steps a session batch.
pub trait SessionStep: Send {
    /// Its shape, `pages` the pages it holds; the same for its whole life.
    fn shape(&self) -> SessionShape;
    /// The lane a request of `prompt` tokens that asks for `max_tokens`
    /// tokens is opened on now: a free lane and free pages for every
    /// position it may write (x0ne Core's `session::positions_for`), or none.
    /// No work on the device.
    fn can_open(&self, prompt: usize, max_tokens: usize) -> Option<usize>;
    /// Opens that request on `lane`, its pages reserved, its tokens picked
    /// as `mode` says. Refused, nothing changed, when [`Self::can_open`]
    /// would not give `lane`: the refusal's text goes to the TD's log as a
    /// step's error does, and names no value of a request either.
    fn open(
        &mut self,
        lane: usize,
        prompt: usize,
        max_tokens: usize,
        mode: Mode,
    ) -> anyhow::Result<()>;
    /// Runs one step: an op per lane, and at most one chunk, whose lane's op
    /// is `Idle`. Gives a word per lane: [`DUMMY_WORD`] for a lane with no
    /// row, [`FAILED_WORD`] for a row with no finite maximum, else the
    /// lane's token (the argmax of its row). An error's text goes to the TD's
    /// log, which the host reads, and to no session: it names no value of a
    /// request.
    ///
    /// SECURITY: the engine calls `launched` once, when it has checked,
    /// staged and submitted the step (its work queued on its device), or
    /// once its submission has failed part way, and before it waits for the
    /// device to run it or scrubs a failed step: the step is launched then.
    /// Its caller holds, from its look at them to that call, the locks of
    /// the requests in the step (`Gone`): the submission is under them, the
    /// run of the step and the scrub of a failed one are not. An engine
    /// that returns without the call (it refused the step before it
    /// submitted anything) leaves the locks to its caller. x0ne Core makes
    /// the call itself (`SessionEngine::step_launched`).
    fn step(
        &mut self,
        ops: &[LaneOp],
        chunk: Option<ChunkIn<'_>>,
        launched: &mut dyn FnMut(),
    ) -> anyhow::Result<&[u32]>;
    /// The row of logits of `lane` from the last step, if the lane picks on
    /// the host and had a row in it.
    fn row(&self, lane: usize) -> Option<&[f32]>;
    /// Whether `lane` holds no request.
    fn lane_free(&self, lane: usize) -> bool;
    /// Pages of the engine, and pages no lane holds.
    fn pages(&self) -> (usize, usize);
    /// Ends every request: every lane and page freed, the client data
    /// zeroed. Its error names no value of a request either.
    fn scrub_all(&mut self) -> anyhow::Result<()>;
    /// Whether the engine holds no byte of a client: for the tests that
    /// every way out of a request leaves nothing behind.
    #[cfg(test)]
    fn holds_no_client_data(&self) -> anyhow::Result<bool> {
        Ok(true)
    }
    /// Releases checked once done (the lane free, no page outside the open
    /// lanes holding a client's byte), and requests opened: for the tests
    /// that every release is checked.
    #[cfg(test)]
    fn release_checks(&self) -> (u64, u64) {
        (0, 0)
    }
    /// Releases that left no lane open, each checked then against the whole
    /// engine (no byte of a client anywhere in it): for the tests.
    #[cfg(test)]
    fn whole_checks(&self) -> u64 {
        0
    }
}

/// A session's messages to the step thread.
enum In {
    /// The model's first message, before any join: its steps may hold sealed
    /// requests of different keys ([`SessionBatchModel::across_callers`]).
    AcrossCallers(Across),
    Join {
        id: u64,
        /// Its place in the line. Declared before `out`: a join dropped
        /// unread, with the thread's channel, gives its place back before
        /// its session can hear the channel closed.
        place: Place,
        /// Whose request it is: which others share its steps ([`may_share`]).
        key: BatchKey,
        prompt: wiped::Buf<u32>,
        mode: Mode,
        budget: usize,
        /// Words its session has taken so far: a device lane's reader's
        /// clock reads it ([`Line::reader`]).
        taken: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        /// Its caller's departure ([`Gone`]): published by its session
        /// before it sends its release, looked at by the thread, under the
        /// request's lock, before it opens the request or engages a chunk
        /// or a row of it.
        gone: Gone,
        out: Sender<Out>,
    },
    /// A host lane's next token, in a buffer of one.
    Token {
        id: u64,
        token: wiped::Buf<u32>,
    },
    Release {
        id: u64,
    },
    /// What the thread holds, for the tests.
    #[cfg(test)]
    Inspect(Sender<Inspected>),
}

/// SECURITY: a caller's departure, shared by its request's session and the
/// step thread, and the request's lock, which orders its publication with
/// what the thread engages of the request.
///
/// The session publishes the departure ([`Gone::publish`]) on every way
/// out, before it sends its release: it says so, then takes the lock. The
/// thread looks at it with the lock held ([`Gone::look`]), as the last
/// thing before it engages anything of the request, and keeps the lock
/// until what it engages is launched: the request's open done
/// ([`SessionStep::open`]), or the step that holds a chunk or a row of it
/// submitted by the engine ([`SessionStep::step`]'s `launched`), which is
/// before the device runs it. The look and the launch are one under that
/// lock, and no publication comes between them:
///
/// - a publication said before the look is found by it: nothing of the
///   request is engaged, at that look or at any after it;
/// - a publication said after the look waits for the lock, so for the
///   launch: what the thread engaged at that look was launched before the
///   publication was over, and ends. It waits for that one launch at most:
///   said before it waits, it is found by every look that follows.
///
/// Nothing of a request is launched once the publication of its caller's
/// departure is over. The release that follows still tells a thread that
/// waits, with no step to run.
#[derive(Clone, Default)]
struct Gone(std::sync::Arc<Departure>);

/// What a [`Gone`] shares.
#[derive(Default)]
struct Departure {
    /// The caller has said it left: set as the publication begins.
    said: std::sync::atomic::AtomicBool,
    /// The request's lock: the thread's from a look to its launch, taken by
    /// the caller to publish.
    lock: std::sync::Mutex<()>,
}

impl Gone {
    /// Publishes the departure: said, then the request's lock taken, which
    /// waits for the launch of what the thread engaged at a look that came
    /// before. Over when this returns.
    fn publish(&self) {
        self.0.said.store(true, Ordering::SeqCst);
        drop(self.lock());
    }

    /// The thread's look, the request's lock held: the lock, for the thread
    /// to keep until what it engages of the request is launched; `None`
    /// when its caller has said it left, the lock let go at once.
    fn look(&self) -> Option<std::sync::MutexGuard<'_, ()>> {
        let held = self.lock();
        (!self.0.said.load(Ordering::SeqCst)).then_some(held)
    }

    /// The request's lock. It guards no data: a holder that panicked leaves
    /// nothing half written.
    fn lock(&self) -> std::sync::MutexGuard<'_, ()> {
        self.0
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Whether the request's lock is held now: for the tests.
    #[cfg(test)]
    pub(crate) fn held(&self) -> bool {
        self.0.lock.try_lock().is_err()
    }

    /// Whether the caller has said it left, read with no lock: for the
    /// tests.
    #[cfg(test)]
    pub(crate) fn said(&self) -> bool {
        self.0.said.load(Ordering::SeqCst)
    }
}

/// SECURITY: the step thread's look at `requests` (each a lane and the
/// departure of the request in it), the last thing before it engages a
/// step: the locks of the requests whose caller has not said it left, which
/// the thread keeps until that step is launched, and the lanes of the
/// others, which get their release in it and nothing else ([`Gone`]).
fn look(requests: &[(usize, Gone)]) -> (Vec<std::sync::MutexGuard<'_, ()>>, Vec<usize>) {
    let mut held = Vec::with_capacity(requests.len());
    let mut left = Vec::new();
    for (k, gone) in requests {
        match gone.look() {
            Some(lock) => held.push(lock),
            None => left.push(*k),
        }
    }
    (held, left)
}

/// The step thread's messages to a session.
enum Out {
    /// The request holds a lane and its pages: no refusal follows, and its
    /// caller may be told it started. Always a session's first message.
    Opened,
    /// Its lane is released at the next step: its session owed a token for
    /// [`Line::reader`] ([`ReaderStalled`]).
    Stalled,
    Row(wiped::Buf<f32>),
    /// A device lane's next word, in a buffer of one.
    Word(wiped::Buf<u32>),
    Released(Result<(), String>),
    /// The row had no finite maximum: [`FAILED`], to this request alone.
    Failed,
    /// The request reached the head of the line with every lane free and
    /// the engine could not open it.
    Refused,
    /// Its caller holds its share of the lanes already, across callers:
    /// refused busy ([`LineFull`]) as it joined, nothing of it launched.
    Busy,
    /// The batch stopped: [`STOPPED`], the one text every session a launch
    /// held is told.
    Stopped,
    /// The batch stopped while the request waited in the line: nothing of
    /// it was launched ([`OutOfService`], whose name it keeps).
    #[allow(clippy::enum_variant_names)]
    OutOfService,
}

/// What the step thread holds, between two steps.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Inspected {
    pub(crate) waiting: usize,
    pub(crate) lanes_held: usize,
    pub(crate) lanes_free: usize,
    pub(crate) pages: (usize, usize),
    pub(crate) steps: u64,
    /// Requests that joined the line so far.
    pub(crate) joins: u64,
    /// Steps by how many requests each held (a row or a chunk each).
    pub(crate) widths: [u64; LANES_AT_MOST + 1],
    /// The engine's releases checked, and requests opened.
    pub(crate) release_checks: (u64, u64),
    /// Releases that left no lane open, checked against the whole engine.
    pub(crate) whole_checks: u64,
    pub(crate) no_client_data: bool,
}

/// A request, waiting or in a lane.
struct Lane {
    id: u64,
    /// Its place in the line while it waits there: `None` once it holds a
    /// lane. Before `out`: an entry dropped with the thread's line gives its
    /// place back before its session can hear of it.
    place: Option<Place>,
    key: BatchKey,
    out: Sender<Out>,
    mode: Mode,
    prompt: wiped::Buf<u32>,
    /// Tokens it asks for.
    budget: usize,
    /// Prompt tokens prefilled so far.
    done: usize,
    /// Its prompt is in, its tokens come.
    live: bool,
    /// Tokens still owed: a row or a word each.
    left: usize,
    /// A host lane's token, handed over and not yet fed, in its buffer.
    token: Option<wiped::Buf<u32>>,
    /// Its release goes in the next step.
    release: bool,
    /// Since when its session owes something: the token of the row it was
    /// handed (a host lane), the taking of a word it was sent (a device
    /// lane). The reader's clock ([`Line::reader`]). `None`: it owes nothing.
    owed_since: Option<Instant>,
    /// A device lane's words: sent to its session, taken by it (its own
    /// count), and how many of those the thread had seen taken at its last
    /// look.
    sent: usize,
    taken: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    seen_taken: usize,
    /// Across callers, the turns since its prompt was read ([`TurnTime`]).
    turns: usize,
    /// Its caller's departure, as its session publishes it.
    gone: Gone,
}

/// The op a step hands the lane of `lane`.
fn op_for(lane: Option<&mut Lane>) -> LaneOp {
    let Some(l) = lane else {
        return LaneOp::Idle;
    };
    if l.release {
        LaneOp::Release
    } else if !l.live || l.left == 0 {
        // A prompt between chunks, or every token given: no row.
        LaneOp::Idle
    } else if l.mode == Mode::Device {
        LaneOp::Next { host_token: None }
    } else {
        // Its buffer zeroed as it drops here: the value lives on in the op,
        // zeroed after the step.
        l.token
            .take()
            .and_then(|t| t.first().copied())
            .map_or(LaneOp::Idle, |t| LaneOp::Next {
                host_token: Some(t),
            })
    }
}

/// The key of the requests in the lanes: `None` when no lane holds one.
fn batch_key(lanes: &[Option<Lane>]) -> Option<BatchKey> {
    lanes.iter().flatten().map(|l| l.key).next()
}

/// SECURITY: whether requests of the keys `a` and `b` may share a step: one
/// key's do; two keys' only `across` callers, both from a valid sealed batch
/// secret. Any other key shares with none.
fn may_share(a: BatchKey, b: BatchKey, across: bool) -> bool {
    a == b || (across && matches!((a, b), (BatchKey::Sealed(_), BatchKey::Sealed(_))))
}

/// Across callers, the most requests one key holds, in the lanes and the line
/// together: a quarter of the lanes. Four callers at least fill an engine.
fn share_of(lanes: usize) -> usize {
    lanes / 4
}

/// Across callers, the fewest pages an engine serves with: one caller's share
/// of the lanes, full, and a whole context for each of three other callers.
pub(crate) fn pages_across(lanes: usize, max_ctx: usize) -> usize {
    (share_of(lanes) + 3).saturating_mul(max_ctx / PAGE)
}

/// Whether every request in a lane may share its steps with the others:
/// [`may_share`] is an equivalence, so each against the first is all of them.
fn one_batch(lanes: &[Option<Lane>], across: bool) -> bool {
    let mut keys = lanes.iter().flatten().map(|l| l.key);
    let first = keys.next();
    keys.all(|other| first.is_some_and(|first| may_share(first, other, across)))
}

/// What the step thread keeps between two steps.
struct Book {
    /// Its steps may hold different callers' sealed requests ([`may_share`]).
    across: Option<Across>,
    lanes: Vec<Option<Lane>>,
    waiting: VecDeque<Lane>,
    /// Lanes whose prompt is being prefilled, in the order they were opened.
    prefill: VecDeque<usize>,
    /// Chunks given in a row to prompts that were not the oldest.
    passed: usize,
    /// Host lanes handed a row by the last step, whose token is owed.
    owed: Vec<usize>,
    steps: u64,
    joins: u64,
    /// How long a lane is held for a session that owes it a token.
    reader: Duration,
    /// Set as the batch stops, before any session hears of it, whichever
    /// way the thread ends ([`Book::stop`], and the book's drop on a return
    /// or an unwind): the model's [`SessionBatchModel::out_of_service`].
    stopped: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Steps by how many requests each held, a row or a chunk each.
    #[cfg(test)]
    widths: [u64; LANES_AT_MOST + 1],
    /// Inspections asked and not yet answered: each is, once no release is
    /// still to run.
    #[cfg(test)]
    inspections: Vec<Sender<Inspected>>,
}

/// The model leaves service as the thread ends, on a return or an unwind,
/// before the requests the book holds are dropped and their sessions hear
/// of it.
impl Drop for Book {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::SeqCst);
    }
}

impl Book {
    /// Ends the batch: every request in a lane is told [`STOPPED`], and
    /// nothing else; every request waiting in the line, which no launch
    /// held, is told [`Out::OutOfService`] (invariant 9: its
    /// caller may send it to another node). The model is out of service
    /// before any of them hears of it. `why` goes to the TD's log alone: a
    /// fixed text, a lane's index, or the engine's error as far as
    /// [`crate::backend::disclosed`] says it.
    fn stop(&mut self, why: Option<&str>) {
        self.stopped.store(true, Ordering::SeqCst);
        if let Some(why) = why {
            eprintln!("x0ne-infer: {STOPPED}: {why}");
        }
        for mut lane in self.lanes.iter_mut().filter_map(Option::take) {
            // Its place first: back before its session hears of the stop.
            drop(lane.place.take());
            let _ = lane.out.send(Out::Stopped);
        }
        for mut lane in self.waiting.drain(..) {
            drop(lane.place.take());
            let _ = lane.out.send(Out::OutOfService);
        }
    }

    /// The lanes whose session has made no progress for [`Line::reader`],
    /// as of `now`: each is released at the next step, its session told
    /// [`Out::Stalled`]. A host lane's session owes the token of its row; a
    /// device lane's owes the taking of the words it was sent, and its
    /// clock starts again each time it is seen to have taken one.
    fn stall(&mut self, now: Instant) {
        let reader = self.reader;
        for lane in self.lanes.iter_mut().flatten() {
            if lane.mode == Mode::Device && lane.owed_since.is_some() {
                let taken = lane.taken.load(Ordering::Acquire);
                if taken > lane.seen_taken {
                    lane.seen_taken = taken;
                    // A word still waits: owed from this look on.
                    lane.owed_since = (taken < lane.sent).then_some(now);
                }
            }
            let late = lane
                .owed_since
                .is_some_and(|since| now.saturating_duration_since(since) >= reader);
            if late && !lane.release {
                lane.release = true;
                lane.token = None;
                lane.owed_since = None;
                let _ = lane.out.send(Out::Stalled);
            }
        }
    }

    /// When the first of them reaches its bound. `None`: no lane owes
    /// anything, or the bound is one no clock holds (never reached).
    fn next_stall(&self) -> Option<Instant> {
        self.lanes
            .iter()
            .flatten()
            .filter(|l| !l.release)
            .filter_map(|l| l.owed_since?.checked_add(self.reader))
            .min()
    }

    /// Answers the inspections asked so far, once no release is still to
    /// run: what is read then is what every release asked before left.
    #[cfg(test)]
    fn inspected(&mut self, engine: &dyn SessionStep) {
        if self.inspections.is_empty() || self.lanes.iter().flatten().any(|l| l.release) {
            return;
        }
        let held = self.lanes.iter().flatten().count();
        let free = (0..self.lanes.len())
            .filter(|&k| engine.lane_free(k))
            .count();
        let seen = Inspected {
            waiting: self.waiting.len(),
            lanes_held: held,
            lanes_free: free,
            pages: engine.pages(),
            steps: self.steps,
            joins: self.joins,
            widths: self.widths,
            release_checks: engine.release_checks(),
            whole_checks: engine.whole_checks(),
            no_client_data: engine.holds_no_client_data().unwrap_or(false),
        };
        for to in self.inspections.drain(..) {
            let _ = to.send(seen);
        }
    }

    /// Takes one message of a session.
    fn take(&mut self, m: In) {
        match m {
            In::AcrossCallers(across) => self.across = Some(across),
            // Its prompt zeroed as it drops here, its place given back.
            In::Join {
                key, out, place, ..
            } if self.across.is_some() && self.has_its_share(key) => {
                drop(place);
                let _ = out.send(Out::Busy);
            }
            In::Join {
                id,
                place,
                key,
                prompt,
                mode,
                budget,
                taken,
                gone,
                out,
            } => {
                self.joins += 1;
                self.waiting.push_back(Lane {
                    id,
                    place: Some(place),
                    key,
                    out,
                    mode,
                    prompt,
                    budget,
                    done: 0,
                    live: false,
                    left: budget,
                    token: None,
                    release: false,
                    owed_since: None,
                    sent: 0,
                    taken,
                    seen_taken: 0,
                    turns: 0,
                    gone,
                });
            }
            In::Token { id, token } => {
                let lane = self.lanes.iter_mut().flatten().find(|l| l.id == id);
                // A token for a lane that owes none is dropped, zeroed.
                if let Some(lane) =
                    lane.filter(|l| l.live && l.mode == Mode::Host && l.left > 0 && !l.release)
                {
                    lane.token = Some(token);
                    // Handed over: the reader's clock stops until its next row.
                    lane.owed_since = None;
                }
            }
            In::Release { id } => {
                if let Some(at) = self.waiting.iter().position(|l| l.id == id) {
                    if let Some(mut lane) = self.waiting.remove(at) {
                        // Out of the line: its place is given back here, by
                        // the thread, now that it holds the request no more.
                        drop(lane.place.take());
                        let _ = lane.out.send(Out::Released(Ok(())));
                    }
                } else if let Some(k) = self
                    .lanes
                    .iter()
                    .position(|l| l.as_ref().is_some_and(|l| l.id == id))
                {
                    self.release(k);
                }
            }
            #[cfg(test)]
            In::Inspect(to) => self.inspections.push(to),
        }
    }

    /// Across callers: whether the caller of `key` holds, in a lane or in the
    /// line, all it may: [`share_of`] the lanes. A fixed number: a refusal
    /// tells nothing of the others.
    fn has_its_share(&self, key: BatchKey) -> bool {
        let all = self.lanes.iter().flatten().chain(&self.waiting);
        all.filter(|l| l.key == key).count() >= share_of(self.lanes.len())
    }

    /// The request in lane `k` ends: its release goes in the next step, and
    /// no chunk of its prompt, no row and no token of it after that.
    fn release(&mut self, k: usize) {
        self.prefill.retain(|&p| p != k);
        if let Some(lane) = self.lanes[k].as_mut() {
            lane.release = true;
            lane.token = None;
            lane.owed_since = None;
        }
    }

    /// The lane whose prompt has the next chunk, of `rows` rows: the prompt
    /// with the fewest chunks left, the oldest of them if several, or the
    /// oldest of all when [`OLDEST_EVERY`] says so. All are of one client
    /// ([`one_batch`]), and the count is nought again once none is read, which
    /// comes before another client's: the order tells no client of another.
    /// Across callers it does: a prompt waits for its neighbours' chunks.
    fn next_read(&mut self, rows: usize) -> Option<usize> {
        let left = |&k: &usize| {
            let l = self.lanes[k].as_ref().filter(|l| !l.release && !l.live)?;
            Some((k, (l.prompt.len() - l.done).div_ceil(rows)))
        };
        let mut reading = self.prefill.iter().filter_map(left);
        let Some(oldest) = reading.next() else {
            self.passed = 0;
            return None;
        };
        let k = if self.passed + 1 >= OLDEST_EVERY {
            oldest.0
        } else {
            // The first of equals: `min_by_key` keeps the order they came in.
            let all = std::iter::once(oldest).chain(reading);
            all.min_by_key(|&(_, chunks)| chunks)?.0
        };
        self.passed = if k == oldest.0 { 0 } else { self.passed + 1 };
        Some(k)
    }

    /// The requests in a lane whose release is not asked yet, each with its
    /// lane and its caller's departure: those the thread looks at before it
    /// engages a step ([`look`]).
    fn in_lanes(&self) -> Vec<(usize, Gone)> {
        self.lanes
            .iter()
            .enumerate()
            .filter_map(|(k, lane)| {
                let lane = lane.as_ref().filter(|l| !l.release)?;
                Some((k, lane.gone.clone()))
            })
            .collect()
    }

    /// Whether a host lane handed a row by the last step still owes its
    /// token.
    fn owes(&self) -> bool {
        self.owing() > 0
    }

    /// How many do.
    fn owing(&self) -> usize {
        let owes = |&&k: &&usize| {
            self.lanes[k]
                .as_ref()
                .is_some_and(|l| !l.release && l.token.is_none())
        };
        self.owed.iter().filter(owes).count()
    }

    /// SECURITY: requests into free lanes, first come first served, of one
    /// batch key at a time, or of any sealed keys across callers
    /// ([`may_share`]). The batch's key is that of every request in a
    /// lane, live, prefilling or releasing; a request of another key at the
    /// head of the line waits until no lane holds one, and every request
    /// behind it waits with it, those of the batch's key too: the batch
    /// drains, then changes hands. A request the engine cannot open yet (no
    /// free lane, or not enough free pages) waits the same way, at the head.
    /// `Err`: the engine and this book disagree; the batch stops.
    fn admit(&mut self, engine: &mut dyn SessionStep) -> Result<(), String> {
        let mut key = batch_key(&self.lanes);
        while let Some(head) = self.waiting.front() {
            if key.is_some_and(|held| !may_share(held, head.key, self.across.is_some())) {
                break;
            }
            // SECURITY: the look at its caller's departure and its open are
            // one, under the request's lock, held from here to the end of
            // this turn of the loop ([`Gone`]). Its caller has said it left:
            // out of the line with no lane and no page, whether or not its
            // release was read. A departure published from here on waits
            // until the request is opened; its lane is released at the next
            // step.
            let gone = head.gone.clone();
            let Some(_held) = gone.look() else {
                if let Some(mut lane) = self.waiting.pop_front() {
                    drop(lane.place.take());
                    let _ = lane.out.send(Out::Released(Ok(())));
                }
                continue;
            };
            let Some(k) = engine.can_open(head.prompt.len(), head.budget) else {
                // Every lane free and still no room: it never fits this
                // engine. Refused, never kept waiting for pages that cannot
                // come.
                if self.lanes.iter().all(Option::is_none) {
                    if let Some(mut lane) = self.waiting.pop_front() {
                        drop(lane.place.take());
                        let _ = lane.out.send(Out::Refused);
                    }
                    continue;
                }
                break;
            };
            if self.lanes.get(k).is_none_or(Option::is_some) {
                return Err(format!("the engine opens lane {k}, which the batch holds"));
            }
            let Some(mut lane) = self.waiting.pop_front() else {
                break;
            };
            #[cfg(test)]
            gate_at(GATE_BEFORE_THE_OPEN);
            // The launch of the open, in the history of a recording thread.
            #[cfg(any(test, feature = "step-keys"))]
            crate::step_keys::launch(self.steps, || open_lines(&self.lanes, k, &lane));
            if let Err(e) = engine.open(k, lane.prompt.len(), lane.budget, lane.mode) {
                // Its open was launched: told the batch stopped, as a
                // request of a failed step is; the line behind it, that
                // the model is out of service.
                drop(lane.place.take());
                let _ = lane.out.send(Out::Stopped);
                let why = crate::backend::disclosed(&e);
                return Err(format!("an open the engine allowed failed: {why}"));
            }
            // Out of the line, into its lane: its place is another's now.
            drop(lane.place.take());
            // Its lane and pages are held: its session is told so first, and
            // may tell its caller the request started.
            let _ = lane.out.send(Out::Opened);
            key = Some(lane.key);
            self.lanes[k] = Some(lane);
            self.prefill.push_back(k);
        }
        Ok(())
    }
}

/// For the tests: a gate of the step thread, at one of three places: between
/// its channel found empty and the step it then engages, before any look
/// ([`GATE_BEFORE_THE_LOOK`]); between its look at the requests of a step and
/// the launch of that step ([`GATE_BEFORE_THE_LAUNCH`]); between its look at
/// the head of the line and that request's open ([`GATE_BEFORE_THE_OPEN`]).
/// Armed at a place, the thread says it is there (`at`) and waits to be let
/// go (`go`): a test acts in that instant.
#[cfg(test)]
pub(crate) struct BeforeEngaging {
    /// The place the thread stops at; 0: nowhere.
    pub(crate) armed: std::sync::Arc<std::sync::atomic::AtomicU8>,
    pub(crate) at: Sender<()>,
    pub(crate) go: Receiver<()>,
}

/// The gate's place before the thread's looks: its channel found empty,
/// nothing looked at or engaged yet.
#[cfg(test)]
pub(crate) const GATE_BEFORE_THE_LOOK: u8 = 1;

/// The gate's place after the thread's look at the requests of a step,
/// before it launches that step.
#[cfg(test)]
pub(crate) const GATE_BEFORE_THE_LAUNCH: u8 = 2;

/// The gate's place after the thread's look at the head of the line, before
/// it opens that request.
#[cfg(test)]
pub(crate) const GATE_BEFORE_THE_OPEN: u8 = 3;

#[cfg(test)]
thread_local! {
    /// The gate of this step thread, when a test gave it one.
    pub(crate) static BEFORE_ENGAGING: std::cell::RefCell<Option<BeforeEngaging>> =
        const { std::cell::RefCell::new(None) };
}

/// The step thread, as it starts, takes the gate a test gave it.
#[cfg(test)]
pub(crate) fn watched(watch: Option<BeforeEngaging>) {
    BEFORE_ENGAGING.with(|gate| *gate.borrow_mut() = watch);
}

/// Holds the step thread at its gate, when it has one and it is armed at
/// `place`.
#[cfg(test)]
fn gate_at(place: u8) {
    BEFORE_ENGAGING.with(|gate| {
        if let Some(gate) = gate.borrow().as_ref() {
            if gate.armed.load(Ordering::SeqCst) == place {
                let _ = gate.at.send(());
                let _ = gate.go.recv();
            }
        }
    });
}

/// The step thread's body: [`run_lanes`], then every lane of `engine`
/// cleared, on every way out: a stop, the last session gone, or a panic. A
/// panic's unwind drops the requests it held, so each of their sessions
/// gets [`STOPPED`], or [`OutOfService`] for one still in the line; the
/// model is out of service before ([`Book`]'s drop); the thread then ends,
/// its channel closed, and every later request gets [`OutOfService`].
fn lanes_then_scrub(
    engine: &mut dyn SessionStep,
    from: &Receiver<In>,
    line: Line,
    stopped: std::sync::Arc<std::sync::atomic::AtomicBool>,
) {
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_lanes(engine, from, line, stopped);
    }));
    if ran.is_err() {
        eprintln!("x0ne-infer: {STOPPED}: its step thread panicked");
    }
    let scrubbed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.scrub_all()));
    match scrubbed {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            let why = crate::backend::disclosed(&e);
            eprintln!("x0ne-infer: the session engine's lanes were not cleared: {why}");
        }
        Err(_) => eprintln!("x0ne-infer: the session engine panicked clearing its lanes"),
    }
    // The count of its launches closes the history of a recording thread,
    // whichever way the thread stopped.
    #[cfg(any(test, feature = "step-keys"))]
    crate::step_keys::stop();
}

/// The line of the request in lane `k`, for the history of launches.
#[cfg(any(test, feature = "step-keys"))]
fn line_of(k: usize, lane: &Lane, op: crate::step_keys::Op) -> crate::step_keys::LaneLine {
    crate::step_keys::LaneLine {
        lane: k,
        request: lane.id,
        key: crate::step_keys::key_text(&lane.key),
        op,
    }
}

/// The lines of the open of `opening` on lane `k`: it, and every lane that
/// holds a request, in lane order.
#[cfg(any(test, feature = "step-keys"))]
fn open_lines(lanes: &[Option<Lane>], k: usize, opening: &Lane) -> Vec<crate::step_keys::LaneLine> {
    use crate::step_keys::Op;
    let mut lines: Vec<_> = lanes
        .iter()
        .enumerate()
        .filter_map(|(j, l)| Some(line_of(j, l.as_ref()?, Op::Held)))
        .collect();
    lines.push(line_of(k, opening, Op::Open));
    lines.sort_by_key(|l| l.lane);
    lines
}

/// The lines of a step of `ops` and of the chunk of the lane `prefilled`
/// names: every lane that holds a request, in lane order, with what the
/// step does on it.
#[cfg(any(test, feature = "step-keys"))]
fn step_lines(
    lanes: &[Option<Lane>],
    ops: &[LaneOp],
    prefilled: Option<(usize, usize, bool)>,
) -> Vec<crate::step_keys::LaneLine> {
    use crate::step_keys::Op;
    lanes
        .iter()
        .enumerate()
        .filter_map(|(k, l)| {
            let op = match ops[k] {
                LaneOp::Next { .. } => Op::Decode,
                LaneOp::Release => Op::Release,
                LaneOp::Idle if prefilled.is_some_and(|(p, _, _)| p == k) => Op::Prefill,
                LaneOp::Idle => Op::Held,
            };
            Some(line_of(k, l.as_ref()?, op))
        })
        .collect()
}

/// The step thread: steps `engine` back to back while a step has work (a
/// row or a chunk), and waits for the sessions when none has, at most until
/// the first lane whose session owes a token reaches the reader's bound;
/// until every sender is gone or the engine fails. The line's own wait is
/// not kept here: each request counts it on its own clock
/// ([`LaneSession::open`]), whatever a step takes.
///
/// SECURITY: across callers, while a lane is held, the thread goes by turns at
/// times computed from lengths and counts alone. A turn hands out its results
/// at its start and its [`TurnTime`], and the next one starts
/// [`BETWEEN_TURNS`] later, whoever was ready, even when no lane was. A step
/// that fails is told at once.
fn run_lanes(
    engine: &mut dyn SessionStep,
    from: &Receiver<In>,
    line: Line,
    stopped: std::sync::Arc<std::sync::atomic::AtomicBool>,
) {
    let SessionShape {
        lanes: n,
        chunk: rows,
        ..
    } = engine.shape();
    let mut book = Book {
        across: None,
        lanes: (0..n).map(|_| None).collect(),
        waiting: VecDeque::new(),
        prefill: VecDeque::new(),
        passed: 0,
        owed: Vec::new(),
        steps: 0,
        joins: 0,
        reader: line.reader,
        stopped,
        #[cfg(test)]
        widths: [0; LANES_AT_MOST + 1],
        #[cfg(test)]
        inspections: Vec::new(),
    };
    let mut ops: Zeroizing<Vec<LaneOp>> = Zeroizing::new(vec![LaneOp::Idle; n]);
    let mut words: wiped::Buf<u32> = wiped::Buf::default();
    // No step has work: wait for a session before looking again.
    let mut idle = false;
    // Across callers, when the next turn starts.
    let mut next: Option<Instant> = None;
    loop {
        if idle {
            let got = match book.next_stall() {
                None => from.recv().map_err(|_| RecvTimeoutError::Disconnected),
                Some(at) => from.recv_timeout(at.saturating_duration_since(Instant::now())),
            };
            match got {
                Ok(m) => book.take(m),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    book.stop(None);
                    return;
                }
            }
        }
        // The host picks the last step owes, a short while; across callers,
        // until the turn's own time, whoever has picked.
        let turn = next.take();
        let until = turn.unwrap_or_else(|| Instant::now() + HOST_PICK_WAIT);
        while turn.is_some() || book.owes() {
            let left = until.saturating_duration_since(Instant::now());
            match from.recv_timeout(left) {
                Ok(m) => book.take(m),
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => {
                    book.stop(None);
                    return;
                }
            }
        }
        if let Some(across) = book.across.as_ref().filter(|_| turn.is_some()) {
            // A token not there yet goes into a later step, as under any scope.
            let tokens = &across.late.tokens;
            (0..book.owing()).for_each(|_| LateCounts::one_more(tokens, "tokens not in time"));
        }
        book.owed.clear();
        loop {
            match from.try_recv() {
                Ok(m) => book.take(m),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    book.stop(None);
                    return;
                }
            }
        }
        #[cfg(test)]
        gate_at(GATE_BEFORE_THE_LOOK);
        #[cfg(test)]
        book.inspected(engine);
        // A lane whose session owed its token too long: released next step.
        book.stall(Instant::now());
        if let Err(why) = book.admit(engine) {
            book.stop(Some(&why));
            return;
        }
        // Checked again on every step, whatever admitted them: a step never
        // holds requests of two keys that may not share it; the batch stops
        // rather than run one.
        if !one_batch(&book.lanes, book.across.is_some()) {
            book.stop(Some("two batch keys in a step"));
            return;
        }
        // SECURITY: the last look before the step is engaged, each request's
        // lock held from its look to the launch of the step: nothing of a
        // request whose caller has published its departure goes into the
        // step but its release, whether or not the thread has read the
        // release its session sent after publishing; and no departure is
        // published between this look and the launch ([`Gone`]).
        let requests = book.in_lanes();
        let (held, left) = look(&requests);
        for k in left {
            book.release(k);
        }
        for (op, lane) in ops.iter_mut().zip(book.lanes.iter_mut()) {
            *op = op_for(lane.as_mut());
        }
        if book.across.is_some() {
            let live = book.lanes.iter_mut().flatten().filter(|l| l.live);
            live.for_each(|l| l.turns = l.turns.saturating_add(1));
        }
        // One chunk of one prompt.
        let chunk = book.next_read(rows).and_then(|k| {
            let l = book.lanes[k].as_ref()?;
            let start = l.done;
            let end = start.saturating_add(rows).min(l.prompt.len());
            Some(ChunkIn {
                lane: k,
                offset: start,
                tokens: &l.prompt[start..end],
                last: end == l.prompt.len(),
            })
        });
        // Across callers, when this turn hands out its results and how long it
        // lasts: known before its step runs.
        let out = book.across.clone().map(|across| {
            let time = across.turn.of(chunk.map(|c| c.offset), &book.lanes);
            (across, turn.unwrap_or_else(Instant::now) + time, time)
        });
        if chunk.is_none() && ops.iter().all(|op| *op == LaneOp::Idle) {
            // No lane is ready. Across callers the turn lasts as the others do
            // while one is held; the locks of the look go before the wait.
            let some = book.lanes.iter().any(Option::is_some);
            next = out.filter(|_| some).map(|(_, at, _)| at + BETWEEN_TURNS);
            idle = next.is_none();
            continue;
        }
        idle = false;
        let prefilled = chunk.map(|c| (c.lane, c.tokens.len(), c.last));
        #[cfg(test)]
        gate_at(GATE_BEFORE_THE_LAUNCH);
        // The launch of the step, in the history of a recording thread.
        #[cfg(any(test, feature = "step-keys"))]
        crate::step_keys::launch(book.steps, || step_lines(&book.lanes, &ops, prefilled));
        // The launch: the engine lets the locks of the look go once it has
        // submitted the step, before it waits for its run. They are not held
        // for the run.
        let mut held = Some(held);
        let stepped = engine
            .step(&ops, chunk, &mut || drop(held.take()))
            .map(|w| wiped::refill(&mut words, w));
        // An engine that refused the step before it submitted anything.
        drop(held);
        book.steps += 1;
        #[cfg(test)]
        {
            let rows = ops
                .iter()
                .filter(|op| matches!(op, LaneOp::Next { .. }))
                .count();
            let held = rows + usize::from(prefilled.is_some());
            book.widths[held.min(LANES_AT_MOST)] += 1;
        }
        let failed = match stepped {
            Err(e) => Some(format!("a step failed: {}", crate::backend::disclosed(&e))),
            Ok(()) if words.len() != n => {
                Some("a step returned a word count not of its lanes".into())
            }
            Ok(()) => {
                next = out.map(|(across, at, time)| {
                    #[cfg(test)]
                    across.late.turns.lock().unwrap().push((at, time));
                    across.hold_until(at, time) + BETWEEN_TURNS
                });
                dispatch(&mut book, &ops, prefilled, &words, engine)
            }
        };
        ops.iter_mut().for_each(Zeroize::zeroize);
        words.zeroize();
        if let Some(why) = failed {
            book.stop(Some(&why));
            return;
        }
        if let Some((k, _, true)) = prefilled {
            book.prefill.retain(|&p| p != k);
        }
    }
}

/// Hands each lane what its step computed for it (the first token of a
/// prompt just prefilled, a device word, a host lane's row), then tells the
/// requests released in it, once the engine freed their lanes. `Some` names
/// an output the batch cannot go on from.
fn dispatch(
    book: &mut Book,
    ops: &[LaneOp],
    prefilled: Option<(usize, usize, bool)>,
    words: &[u32],
    engine: &dyn SessionStep,
) -> Option<String> {
    let now = Instant::now();
    for (k, slot) in book.lanes.iter_mut().enumerate() {
        let word = words[k];
        let Some(lane) = slot.as_mut() else {
            if word != DUMMY_WORD {
                return Some(format!("lane {k} holds no request and has a word"));
            }
            continue;
        };
        let row = match (prefilled, ops[k]) {
            (Some((p, tokens, last)), _) if p == k => {
                lane.done += tokens;
                if last {
                    lane.live = true;
                }
                last
            }
            (_, LaneOp::Next { .. }) => true,
            _ => false,
        };
        if !row {
            continue;
        }
        // Its row had no finite maximum: the engine takes no further token
        // for the lane. Its request alone fails, and the lane is released.
        if word == FAILED_WORD {
            lane.release = true;
            lane.token = None;
            lane.owed_since = None;
            let _ = lane.out.send(Out::Failed);
            continue;
        }
        if word == DUMMY_WORD {
            return Some(format!("lane {k} had a row and its word is the dummy"));
        }
        lane.left = lane.left.saturating_sub(1);
        // Its last token computed: the lane gives its pages back at the next
        // step, whatever its session does with the text, which waits for it
        // in host memory. Its session is told `Released` after its last
        // output.
        if lane.left == 0 {
            lane.release = true;
        }
        // A session gone has sent its release: what is sent to it is dropped.
        match lane.mode {
            Mode::Device => {
                let _ = lane.out.send(Out::Word(wiped::buf(&[word])));
                lane.sent += 1;
                // The reader's clock: its session owes the taking of this
                // word from now, unless an earlier one still waits for it.
                if lane.left > 0 && lane.owed_since.is_none() {
                    lane.owed_since = Some(now);
                }
            }
            Mode::Host => {
                let Some(row) = engine.row(k) else {
                    return Some(format!("lane {k} picks on the host and has no row"));
                };
                let _ = lane.out.send(Out::Row(wiped::buf(row)));
                if lane.left > 0 {
                    book.owed.push(k);
                    // The reader's clock: its session owes the token of
                    // this row from now.
                    lane.owed_since = Some(now);
                }
            }
        }
    }
    for (k, slot) in book.lanes.iter_mut().enumerate() {
        if ops[k] != LaneOp::Release {
            continue;
        }
        if !engine.lane_free(k) {
            return Some(format!("lane {k} was not freed by its release"));
        }
        // The lane's own tracking ends here. What the request has not taken
        // yet waits in its session's channel, and its delivery is timed by
        // the request itself, on its own thread, for the reader's bound as
        // before the release ([`Handed`]).
        if let Some(released) = slot.take() {
            let _ = released.out.send(Out::Released(Ok(())));
        }
    }
    None
}

/// One request's lane in the batch, as [`stepped::run_watched`] drives it.
struct LaneSession {
    id: u64,
    mode: Mode,
    to: ToThread,
    from: Receiver<Out>,
    row: wiped::Buf<f32>,
    /// A device lane's first word, from the step of its last chunk.
    first: Option<wiped::Buf<u32>>,
    /// Words taken so far, a device lane's: read by the step thread for the
    /// reader's clock ([`Line::reader`]).
    taken: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Its caller's departure, published before each release it sends.
    gone: Gone,
    /// Not yet released.
    open: bool,
    /// The model's count of its sessions alive, one less when this drops.
    #[cfg(test)]
    alive: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

/// A session's sender to the step thread: the channel's own. In a test
/// build, [`CountedSender`].
#[cfg(not(test))]
type ToThread = Sender<In>;
#[cfg(test)]
type ToThread = CountedSender;

impl LaneSession {
    /// Takes a place in the line (refused busy at once, [`LineFull`], when
    /// it is full), joins the batch with `ids` as a request of `key`, and
    /// waits for its first token's output.
    ///
    /// While it is in the line: its wait is counted here, on its own clock,
    /// from the instant its place was taken, whatever the step thread is
    /// doing; past [`Line::wait`] it leaves the line and is refused busy
    /// ([`LineWaitExpired`]). Its place goes with its join: the thread
    /// gives it back when it lets the request out of its line, not this
    /// caller's return. Once the thread says it is opened (its lane
    /// and pages held), and only then, its caller is told the request
    /// started ([`stepped::Watched::started`]): every refusal comes before.
    ///
    /// All along it looks at its caller every [`CALLER_LOOK_EVERY`]: gone,
    /// the request publishes its departure ([`Gone`]) and leaves the line,
    /// or, opened already, its lane is released at the step after the one
    /// under way (a prompt's chunk launched before the publication is over
    /// ends, none is launched after it), and the request ends as cancelled.
    fn open(
        model: &SessionBatchModel,
        key: BatchKey,
        ids: &[u32],
        mode: Mode,
        budget: usize,
        caller: &mut stepped::Watched<'_>,
    ) -> anyhow::Result<Self> {
        // Its place in the line, or busy at once: one atomic step, before
        // it joins and before its caller is told anything. Its wait runs
        // from here.
        let Some(place) = Place::take(&model.queued, model.line.at_most) else {
            return Err(LineFull.into());
        };
        // `None`: a wait no clock holds, never reached.
        let deadline = Instant::now().checked_add(model.line.wait);
        let (out, from) = std::sync::mpsc::channel();
        let id = model.ids.fetch_add(1, Ordering::Relaxed);
        let taken = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let gone = Gone::default();
        // For the tests: who is told each wait of this request.
        #[cfg(test)]
        let noted = model
            .look_waits
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        // The place goes with the join: the thread's from here on, in its
        // channel then in its line. A join the thread never takes (it has
        // stopped) comes back in the error and is dropped, its place with it.
        let joined = model.to.send(In::Join {
            id,
            place,
            key,
            prompt: wiped::buf(ids),
            mode,
            budget,
            taken: taken.clone(),
            gone: gone.clone(),
            out,
        });
        // A thread that stopped takes no join: nothing of it was launched.
        if joined.is_err() {
            return Err(OutOfService.into());
        }
        let mut session = Self {
            id,
            mode,
            #[cfg(not(test))]
            to: model.to.clone(),
            #[cfg(test)]
            to: CountedSender {
                to: model.to.clone(),
                releases: model.releases.clone(),
            },
            from,
            row: wiped::Buf::default(),
            first: None,
            taken,
            gone,
            open: true,
            #[cfg(test)]
            alive: {
                model.sessions.fetch_add(1, Ordering::SeqCst);
                model.sessions.clone()
            },
        };
        // In the thread's line until it says the request is opened.
        let mut in_line = true;
        loop {
            // In the line, no later than its deadline; opened, none.
            let look = match (in_line, deadline) {
                (true, Some(at)) => {
                    CALLER_LOOK_EVERY.min(at.saturating_duration_since(Instant::now()))
                }
                _ => CALLER_LOOK_EVERY,
            };
            #[cfg(test)]
            if let Some(note) = &noted {
                note(look);
            }
            let got = match session.from.recv_timeout(look) {
                Ok(got) => got,
                // The thread ended holding it: in the line, nothing of it
                // was launched.
                Err(RecvTimeoutError::Disconnected) if in_line => {
                    session.open = false;
                    return Err(OutOfService.into());
                }
                Err(RecvTimeoutError::Disconnected) => anyhow::bail!(STOPPED),
                Err(RecvTimeoutError::Timeout) => {
                    if !caller.alive() {
                        session.leave(in_line);
                        return Err(crate::backend::Cancelled.into());
                    }
                    if in_line && deadline.is_some_and(|at| Instant::now() >= at) {
                        session.leave(in_line);
                        return Err(LineWaitExpired.into());
                    }
                    continue;
                }
            };
            match got {
                // Its lane and pages are held: out of the line, and its
                // caller told it started. A caller gone then: released.
                Out::Opened if in_line => {
                    in_line = false;
                    if caller.started().is_break() {
                        session.leave(false);
                        return Err(crate::backend::Cancelled.into());
                    }
                }
                Out::Word(w) if mode == Mode::Device && !in_line => {
                    session.first = Some(w);
                    return Ok(session);
                }
                Out::Row(r) if mode == Mode::Host && !in_line => {
                    session.row = r;
                    return Ok(session);
                }
                // Refused at the head of the line: nothing of it was opened.
                Out::Refused => {
                    session.open = false;
                    return Err(OverClass {
                        prompt_tokens: ids.len(),
                        max_tokens: budget,
                        class: model.shape.class(),
                    }
                    .into());
                }
                Out::Busy => {
                    session.open = false;
                    return Err(LineFull.into());
                }
                Out::Stopped => {
                    session.open = false;
                    anyhow::bail!(STOPPED)
                }
                Out::OutOfService => {
                    session.open = false;
                    return Err(OutOfService.into());
                }
                Out::Failed => anyhow::bail!(FAILED),
                _ => anyhow::bail!("the batch engine answered a join out of turn"),
            }
        }
    }

    /// Leaves the batch before its first token. A request still `in_line`
    /// sends its release and does not wait: its caller hears at once, on the
    /// request's own clock; the thread takes it out of the line, and gives
    /// its place back, when it reads the release (or releases the lane, had
    /// it opened the request meanwhile). A request that holds a lane waits for its release
    /// as [`LogitsSession::finish`] does: its lane and pages are free when
    /// its caller hears of it.
    fn leave(&mut self, in_line: bool) {
        if in_line {
            self.open = false;
            self.departs();
        } else {
            let _ = self.released();
        }
    }

    /// Tells the step thread the request is over, on every way out: its
    /// departure published first, then its release sent. Published, then
    /// told: the thread opens nothing of it and launches no chunk and no
    /// row of it once the publication is over, whenever it reads the
    /// release; the publication waits for what the thread was launching of
    /// the request, one open or one step taken, never a step's run
    /// ([`Gone`]). A release the thread no longer takes (it has stopped) is
    /// dropped.
    fn departs(&self) {
        self.gone.publish();
        let _ = self.to.send(In::Release { id: self.id });
    }

    /// Sends the release and waits until the thread tells it: `Ok` once the
    /// engine freed the lane, now or before (at the request's last token).
    fn released(&mut self) -> anyhow::Result<()> {
        self.open = false;
        // Sent or not: a thread that stopped after it told this request's
        // release left that word in the channel, which is read below. An
        // answer computed and released stays one, whatever stopped the
        // batch after.
        self.departs();
        loop {
            match self.from.recv() {
                Ok(Out::Released(r)) => return r.map_err(|e| anyhow::anyhow!(e)),
                // Out of the line with nothing held.
                Ok(Out::Refused | Out::Busy) => return Ok(()),
                Ok(Out::Stopped) | Err(_) => anyhow::bail!(STOPPED),
                Ok(Out::OutOfService) => return Err(OutOfService.into()),
                // Outputs computed before the release, for nobody now.
                Ok(Out::Opened | Out::Stalled | Out::Word(_) | Out::Row(_) | Out::Failed) => {}
            }
        }
    }

    fn recv(&self) -> anyhow::Result<Out> {
        match self.from.recv() {
            // Stopped, or the thread gone: the one text either way.
            Ok(Out::Stopped) | Err(_) => Err(anyhow::anyhow!(STOPPED)),
            Ok(Out::OutOfService) => Err(OutOfService.into()),
            Ok(Out::Failed) => Err(anyhow::anyhow!(FAILED)),
            // Its lane was released for a reader that took no token.
            Ok(Out::Stalled) => Err(ReaderStalled.into()),
            Ok(out) => Ok(out),
        }
    }
}

impl LogitsSession for LaneSession {
    fn logits(&self) -> &[f32] {
        &self.row
    }

    fn step(&mut self, token: u32) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.mode == Mode::Host,
            "a device lane is fed by its device"
        );
        self.to
            .send(In::Token {
                id: self.id,
                token: wiped::buf(&[token]),
            })
            .map_err(|_| anyhow::anyhow!(STOPPED))?;
        match self.recv()? {
            Out::Row(r) => {
                self.row = r;
                Ok(())
            }
            _ => anyhow::bail!("the batch engine answered a token out of turn"),
        }
    }

    fn finish(mut self) -> anyhow::Result<()> {
        self.released()
    }

    fn picks_on_device(&self, rule: DevicePick) -> bool {
        let DevicePick::Greedy = rule;
        self.mode == Mode::Device
    }

    /// The budget went with the join: the step thread feeds a device lane
    /// that many tokens, then holds it.
    fn next_on_device(&mut self, rule: DevicePick, _budget: usize) -> anyhow::Result<u32> {
        let DevicePick::Greedy = rule;
        anyhow::ensure!(
            self.mode == Mode::Device,
            "a host lane's tokens are picked on the host"
        );
        // Read, then its buffer zeroed as it drops.
        let word = match self.first.take() {
            Some(w) => w,
            None => match self.recv()? {
                Out::Word(w) => w,
                _ => anyhow::bail!("the batch engine answered a device lane out of turn"),
            },
        };
        // One more word taken: the reader's clock of its lane starts again.
        self.taken.fetch_add(1, Ordering::Release);
        word.first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("the batch engine sent an empty word"))
    }
}

impl Drop for LaneSession {
    fn drop(&mut self) {
        // An answer that ended on an error or a panic gives its lane back too.
        if self.open {
            self.departs();
        }
        #[cfg(test)]
        self.alive.fetch_sub(1, Ordering::SeqCst);
    }
}

/// For the tests: a session's sender to the step thread. It sends each
/// message as the channel's own sender does; right after it has sent a
/// release (taken or not), it counts it, and holds the session there when a
/// test asked ([`Releases`]), whatever the session does before or after.
#[cfg(test)]
struct CountedSender {
    to: Sender<In>,
    releases: std::sync::Arc<Releases>,
}

#[cfg(test)]
impl CountedSender {
    fn send(&self, m: In) -> Result<(), std::sync::mpsc::SendError<In>> {
        let release = matches!(m, In::Release { .. });
        let sent = self.to.send(m);
        if release {
            self.releases.sent();
        }
        sent
    }
}

/// For the tests: the releases a model's sessions have sent, each counted
/// as it is sent, and a test's hold of the next one.
#[cfg(test)]
#[derive(Default)]
struct Releases {
    sent: std::sync::atomic::AtomicUsize,
    /// Set by a test: the next session to send its release says so (`.0`)
    /// and waits to be let go (`.1`), before anything else it does.
    hold: std::sync::Mutex<Option<(Sender<()>, Receiver<()>)>>,
}

#[cfg(test)]
impl Releases {
    /// A session's sender has just sent its release ([`CountedSender`]):
    /// counted, and the session held there when a test asked for it.
    fn sent(&self) {
        self.sent.fetch_add(1, Ordering::SeqCst);
        let hold = self
            .hold
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some((at, go)) = hold {
            let _ = at.send(());
            let _ = go.recv();
        }
    }
}

/// What a request's generation asks of its caller's thread, which holds the
/// caller's sink: one call of [`TokenSink`] each.
enum Ask {
    Started,
    /// A piece of text, in a wiped buffer of its own.
    Delta(wiped::Text),
    Alive,
}

/// The caller's thread's answer to an [`Ask`].
enum Told {
    Flow(std::ops::ControlFlow<()>),
    Alive(bool),
}

/// SECURITY: the sink a request's generation writes to, on the generation's
/// own thread: the request's delivery. Each call is handed to the caller's
/// thread, which makes it on the caller's sink ([`serve_sink`]), and is
/// waited for [`Line::reader`] at most, before the lane's release and after
/// it. A call not answered in time is a reader that took nothing for its
/// bound: the delivery is closed, nothing more is handed over, the
/// generation ends ([`ReaderStalled`]) and drops what it holds of the
/// request: its session and the outputs the session had not taken (the
/// channel's words and rows), its prepared prompt ([`Ready`]), the text and
/// the ids so far, each zeroed as it drops ([`crate::wiped`]); a lane still
/// held is released at the next step. None of it waits for the call to
/// return: a caller's thread still blocked in its sink holds the one piece
/// of text it was handed, which is its own from the hand-over
/// ([`TokenSink`]), in a wiped buffer, and nothing else of the request.
struct Handed<'a> {
    asks: Sender<Ask>,
    told: Receiver<Told>,
    /// The reader's bound: how long a call is waited for.
    within: Duration,
    /// Set when a call was not answered in time.
    stalled: &'a std::sync::atomic::AtomicBool,
    /// Closed: a call not answered in time, or the caller's thread gone.
    closed: std::cell::Cell<bool>,
    /// The generation panics as it hands over this piece (1-based; 0:
    /// never), and the pieces so far: for the tests.
    #[cfg(test)]
    panics_at: (usize, usize),
}

impl Handed<'_> {
    /// Hands `ask` to the caller's thread and waits for its answer, the
    /// reader's bound at most. `None`: the delivery is closed, now or
    /// before.
    fn ask(&self, ask: Ask) -> Option<Told> {
        if self.closed.get() {
            return None;
        }
        // The caller's thread gone (its sink panicked): the piece comes
        // back in the error and is dropped here, zeroed.
        if self.asks.send(ask).is_err() {
            self.closed.set(true);
            return None;
        }
        // No instant that far: a bound no clock holds, never reached.
        let told = match Instant::now().checked_add(self.within) {
            Some(_) => self.told.recv_timeout(self.within),
            None => self.told.recv().map_err(|_| RecvTimeoutError::Disconnected),
        };
        match told {
            Ok(told) => Some(told),
            Err(RecvTimeoutError::Timeout) => {
                self.stalled.store(true, Ordering::SeqCst);
                self.closed.set(true);
                None
            }
            Err(RecvTimeoutError::Disconnected) => {
                self.closed.set(true);
                None
            }
        }
    }
}

/// A closed delivery reads as a reader gone: the generation stops at this
/// call. [`SessionBatchModel::generate_watched`] says which it was.
impl TokenSink for Handed<'_> {
    fn started(&mut self) -> std::ops::ControlFlow<()> {
        match self.ask(Ask::Started) {
            Some(Told::Flow(flow)) => flow,
            _ => std::ops::ControlFlow::Break(()),
        }
    }

    fn delta(&mut self, text: &str) -> std::ops::ControlFlow<()> {
        #[cfg(test)]
        {
            self.panics_at.1 += 1;
            assert!(
                self.panics_at.0 != self.panics_at.1,
                "the generation panics at a piece, as the test asked"
            );
        }
        match self.ask(Ask::Delta(wiped::text(text))) {
            Some(Told::Flow(flow)) => flow,
            _ => std::ops::ControlFlow::Break(()),
        }
    }

    fn alive(&self) -> bool {
        matches!(self.ask(Ask::Alive), Some(Told::Alive(true)))
    }
}

/// What a test is told of a request's waits between its looks
/// ([`SessionBatchModel::notes_the_look_waits_of_the_next_request`]).
#[cfg(test)]
type LookWaits = Box<dyn Fn(Duration) + Send>;

/// The caller's side of [`Handed`]: each call the generation asks, made on
/// `sink` here, on the caller's own thread, until the generation's thread
/// has ended or waits for no answer any more.
fn serve_sink(sink: &mut dyn TokenSink, asks: &Receiver<Ask>, told: &Sender<Told>) {
    while let Ok(ask) = asks.recv() {
        let answer = match ask {
            Ask::Started => Told::Flow(sink.started()),
            // Its buffer is zeroed as it drops, once the call has returned.
            Ask::Delta(text) => Told::Flow(sink.delta(&text)),
            Ask::Alive => Told::Alive(sink.alive()),
        };
        // Nobody waits for it: the delivery was closed, the generation over.
        if told.send(answer).is_err() {
            break;
        }
    }
}

/// SECURITY: a request's prompt, prepared: its ids and its budget
/// ([`SessionBatchModel::prepare`]). It is moved to the thread that
/// generates the request's answer, and is that thread's alone: dropped, its
/// ids zeroed, as the generation ends, at the reader's bound at the latest
/// ([`Handed`]), whatever the caller's thread is doing then.
struct Ready {
    prepared: Prepared,
    /// The model's count of its prepared prompts alive, one less when this
    /// drops: for the tests.
    #[cfg(test)]
    alive: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

#[cfg(test)]
impl Drop for Ready {
    fn drop(&mut self) {
        self.alive.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The session of a request that asks for no token: no lane, no page, no
/// step; its answer is empty.
struct NoLane;

impl LogitsSession for NoLane {
    fn logits(&self) -> &[f32] {
        &[]
    }
    fn step(&mut self, _token: u32) -> anyhow::Result<()> {
        anyhow::bail!("a request of no token is fed no token")
    }
    fn finish(self) -> anyhow::Result<()> {
        Ok(())
    }
}

/// A model served by a session engine: every request decides its tokens as
/// on one request at a time ([`stepped::run_with_table`]), over a lane of
/// the batch.
pub struct SessionBatchModel {
    to: Sender<In>,
    steps: Option<std::thread::JoinHandle<()>>,
    shape: SessionShape,
    /// Its steps may hold different callers' requests ([`Self::across_callers`]).
    across: bool,
    /// What came past its time ([`Self::late_steps`], [`Self::tokens_not_in_time`]).
    late: std::sync::Arc<LateCounts>,
    line: Line,
    /// Places of the line taken: each by a request before it joins, and
    /// given back by the step thread as it lets the request out of its
    /// line, or with the thread's line and channel when it stops ([`Place`]).
    queued: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Set by the step thread as it stops, before any request hears of it
    /// ([`LoadedModel::out_of_service`], invariant 9).
    stopped: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Every request picks its tokens on the host: for the tests of the
    /// host route.
    #[cfg(test)]
    host_only: std::sync::atomic::AtomicBool,
    /// Sessions alive: each holds what its request has not taken yet of
    /// what the thread sent it. For the tests.
    #[cfg(test)]
    sessions: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Releases its sessions have sent so far, and a test's hold of the
    /// next one: for the tests.
    #[cfg(test)]
    releases: std::sync::Arc<Releases>,
    /// Prepared prompts alive ([`Ready`]): for the tests.
    #[cfg(test)]
    prompts: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// The piece at which an answer's own thread panics (0: never): for
    /// the tests.
    #[cfg(test)]
    answer_panics_at: std::sync::atomic::AtomicUsize,
    /// Who is told the waits of the next request that joins, between its
    /// looks ([`Self::notes_the_look_waits_of_the_next_request`]): for the
    /// tests.
    #[cfg(test)]
    look_waits: std::sync::Mutex<Option<LookWaits>>,
    ids: AtomicU64,
    /// Its step thread records each launch ([`Self::over_recording`]): each
    /// answer names its request to its caller's thread
    /// ([`crate::step_keys::answered_as`]).
    #[cfg(any(test, feature = "step-keys"))]
    records: bool,
    tokenizer: Tokenizer,
    eos_ids: Vec<u32>,
    token_table: TableCache,
    digest_hex: String,
    device: String,
}

impl SessionBatchModel {
    /// The model over `engine`, its step thread started, its line
    /// [`Line::of`] its lanes.
    pub fn over(
        engine: Box<dyn SessionStep>,
        tokenizer: Tokenizer,
        eos_ids: Vec<u32>,
        digest_hex: String,
        device: String,
    ) -> anyhow::Result<Self> {
        let line = Line::of(engine.shape().lanes);
        Self::over_with(engine, tokenizer, eos_ids, digest_hex, device, line)
    }

    /// [`Self::over`] with the line `line`, refused when it lifts one of the
    /// line's bounds ([`Line::check`]: four places a lane, 120 s of wait,
    /// 30 s for a reader): a served model has no line past them.
    pub fn over_with(
        engine: Box<dyn SessionStep>,
        tokenizer: Tokenizer,
        eos_ids: Vec<u32>,
        digest_hex: String,
        device: String,
        line: Line,
    ) -> anyhow::Result<Self> {
        line.check(engine.shape().lanes)?;
        Self::start(engine, tokenizer, eos_ids, digest_hex, device, line, || ())
    }

    /// [`Self::over_with`] for the tests, with a line it does not hold to
    /// the bounds: a wait no test reaches, a reader's bound of 300 ms, or
    /// none; and, with `watch`, the gate of its step thread
    /// ([`BeforeEngaging`]). No build that serves has it.
    #[cfg(test)]
    pub(crate) fn over_unbounded(
        engine: Box<dyn SessionStep>,
        tokenizer: Tokenizer,
        eos_ids: Vec<u32>,
        digest_hex: String,
        device: String,
        line: Line,
        watch: Option<BeforeEngaging>,
    ) -> anyhow::Result<Self> {
        let first = move || watched(watch);
        Self::start(engine, tokenizer, eos_ids, digest_hex, device, line, first)
    }

    /// [`Self::over`], its step thread recording each launch to `keys`
    /// ([`crate::step_keys`]): the history the tests of the TD read. Only in
    /// a build for the tests or with the `step-keys` feature, which a build
    /// without debug assertions refuses: no build that serves has it.
    #[cfg(any(test, feature = "step-keys"))]
    pub fn over_recording(
        engine: Box<dyn SessionStep>,
        tokenizer: Tokenizer,
        eos_ids: Vec<u32>,
        digest_hex: String,
        device: String,
        keys: crate::step_keys::StepKeys,
    ) -> anyhow::Result<Self> {
        let line = Line::of(engine.shape().lanes);
        line.check(engine.shape().lanes)?;
        let first = move || crate::step_keys::install(keys);
        let mut model = Self::start(engine, tokenizer, eos_ids, digest_hex, device, line, first)?;
        model.records = true;
        Ok(model)
    }

    /// [`Self::over_unbounded`] with no gate, its step thread recording each
    /// launch to `keys`.
    #[cfg(test)]
    pub(crate) fn over_unbounded_recording(
        engine: Box<dyn SessionStep>,
        tokenizer: Tokenizer,
        eos_ids: Vec<u32>,
        digest_hex: String,
        device: String,
        line: Line,
        keys: crate::step_keys::StepKeys,
    ) -> anyhow::Result<Self> {
        let first = move || crate::step_keys::install(keys);
        let mut model = Self::start(engine, tokenizer, eos_ids, digest_hex, device, line, first)?;
        model.records = true;
        Ok(model)
    }

    /// The model over `engine`, its step thread started, its line `line`.
    /// The thread runs `first` before anything else: nothing, for a model
    /// that serves.
    fn start(
        engine: Box<dyn SessionStep>,
        tokenizer: Tokenizer,
        eos_ids: Vec<u32>,
        digest_hex: String,
        device: String,
        line: Line,
        first: impl FnOnce() + Send + 'static,
    ) -> anyhow::Result<Self> {
        let shape = engine.shape();
        shape.check()?;
        anyhow::ensure!(line.at_most >= 1, "session batch: a line of no place");
        anyhow::ensure!(shape.pages >= 1, "session batch: an engine of no page");
        let (to, from) = std::sync::mpsc::channel();
        let stopped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let thread_stops = stopped.clone();
        let steps = std::thread::Builder::new()
            .name("x0ne-session-steps".into())
            .spawn(move || {
                let mut engine = engine;
                first();
                lanes_then_scrub(&mut *engine, &from, line, thread_stops);
            })?;
        Ok(Self {
            to,
            steps: Some(steps),
            shape,
            across: false,
            late: std::sync::Arc::default(),
            line,
            queued: std::sync::Arc::default(),
            stopped,
            #[cfg(test)]
            host_only: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            sessions: std::sync::Arc::default(),
            #[cfg(test)]
            releases: std::sync::Arc::default(),
            #[cfg(test)]
            prompts: std::sync::Arc::default(),
            #[cfg(test)]
            answer_panics_at: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            look_waits: std::sync::Mutex::new(None),
            ids: AtomicU64::new(0),
            #[cfg(any(test, feature = "step-keys"))]
            records: false,
            tokenizer: crate::prompt::text_only(tokenizer),
            eos_ids,
            token_table: TableCache::default(),
            digest_hex,
            device,
        })
    }

    /// SECURITY: this model, its steps allowed to hold sealed requests of
    /// different callers (the session scope `across_callers`, and nothing
    /// else, calls it: `core_backend`). Told to the step thread before any
    /// request can join. Refused under 4 lanes and under `pages_across`.
    /// Its turns last what `turn` computes from lengths and counts alone.
    pub fn across_callers(mut self, turn: TurnTime) -> anyhow::Result<Self> {
        let SessionShape {
            lanes,
            max_ctx,
            pages,
            ..
        } = self.shape;
        let least = pages_across(lanes, max_ctx);
        anyhow::ensure!(
            share_of(lanes) >= 1 && pages >= least,
            "session batch across callers: {lanes} lanes of {max_ctx} positions on {pages} pages, \
             at least 4 lanes and {least} pages"
        );
        let late = self.late.clone();
        self.to
            .send(In::AcrossCallers(Across { turn, late }))
            .map_err(|_| anyhow::anyhow!(STOPPED))?;
        self.across = true;
        Ok(self)
    }

    /// Across callers, the steps that ended past their turn's time so far: the
    /// results of each went out a whole turn later or more. 0 is the rule.
    pub fn late_steps(&self) -> u64 {
        self.late.steps.load(Ordering::SeqCst)
    }

    /// Across callers, the tokens of lanes that pick on the host that were not
    /// there when the next turn started, so far, whatever they waited for: a
    /// pick or a reader. Each went into a later step.
    pub fn tokens_not_in_time(&self) -> u64 {
        self.late.tokens.load(Ordering::SeqCst)
    }

    /// Its shape, `pages` the engine's.
    pub fn shape(&self) -> SessionShape {
        self.shape
    }

    /// What the step thread holds once it has read every message sent
    /// before this one and run every release asked by then; `None` once it
    /// has stopped.
    #[cfg(test)]
    pub(crate) fn inspect(&self) -> Option<Inspected> {
        let (to, from) = std::sync::mpsc::channel();
        self.to.send(In::Inspect(to)).ok()?;
        from.recv().ok()
    }

    /// [`Self::inspect`], `then` run once the inspection is asked and
    /// before its answer is waited for: for a test that holds the step
    /// thread in a step, which reads the inspection once `then` has let
    /// that step go, and not after the one that follows.
    #[cfg(test)]
    pub(crate) fn inspect_after(&self, then: impl FnOnce()) -> Option<Inspected> {
        let (to, from) = std::sync::mpsc::channel();
        self.to.send(In::Inspect(to)).ok()?;
        then();
        from.recv().ok()
    }

    /// How many of its requests' sessions are alive: a session holds the
    /// outputs its request has not taken yet, and drops them with itself.
    #[cfg(test)]
    pub(crate) fn sessions(&self) -> usize {
        self.sessions.load(Ordering::SeqCst)
    }

    /// How many releases its requests' sessions have sent to the step
    /// thread so far, each after its departure was published.
    #[cfg(test)]
    pub(crate) fn releases_sent(&self) -> usize {
        self.releases.sent.load(Ordering::SeqCst)
    }

    /// How many of its requests' prepared prompts are alive: the ids of a
    /// prompt, zeroed as their [`Ready`] drops.
    #[cfg(test)]
    pub(crate) fn prompts(&self) -> usize {
        self.prompts.load(Ordering::SeqCst)
    }

    /// From now on, the thread of each answer panics as it hands over its
    /// `piece`-th piece of text (0: never).
    #[cfg(test)]
    pub(crate) fn answer_panics_at(&self, piece: usize) {
        self.answer_panics_at.store(piece, Ordering::SeqCst);
    }

    /// From now on, every request picks its tokens on the host.
    #[cfg(test)]
    pub(crate) fn host_only(&self) {
        self.host_only.store(true, Ordering::SeqCst);
    }

    /// The next request that joins tells `note`, before each wait it makes
    /// for its first token, how long it asks its channel to wait
    /// (`LaneSession::open`): what the request asks of its host between two
    /// looks at its caller, apart from how late its host then makes the
    /// look.
    #[cfg(test)]
    pub(crate) fn notes_the_look_waits_of_the_next_request(
        &self,
        note: impl Fn(Duration) + Send + 'static,
    ) {
        *self.look_waits.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(note));
    }

    /// One request, as [`LoadedModel::generate_turn_as`] serves it, and the
    /// ids of its tokens: for the tests that compare token sequences.
    #[cfg(test)]
    pub(crate) fn generate_ids(
        &self,
        key: BatchKey,
        prompt: &Prompt,
        params: &GenerationParams,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<(Completion, Vec<u32>)> {
        self.generate_watched(key, prompt, params, sink)
            .map(|(c, ids)| (c, ids.to_vec()))
    }

    /// The prompt's ids, refused whole when it and the completion asked for
    /// do not fit one request's class ([`SessionShape::class`]): before the
    /// step thread hears of the request.
    fn prepare(&self, prompt: &Prompt, max_tokens: usize) -> anyhow::Result<Ready> {
        let prompt_ids = wiped::Buf::new(crate::prompt::encode(&self.tokenizer, prompt)?);
        let class = self.shape.class();
        if prompt_ids.len().saturating_add(max_tokens) > class {
            return Err(OverClass {
                prompt_tokens: prompt_ids.len(),
                max_tokens,
                class,
            }
            .into());
        }
        let max_tokens = crate::backend::generation_budget(prompt_ids.len(), max_tokens, class)?;
        Ok(Ready {
            prepared: Prepared {
                prompt_ids,
                max_tokens,
            },
            #[cfg(test)]
            alive: {
                self.prompts.fetch_add(1, Ordering::SeqCst);
                self.prompts.clone()
            },
        })
    }

    /// One request of `key`, decided as on one request at a time, over a
    /// lane of the batch.
    fn generate_keyed(
        &self,
        key: BatchKey,
        prompt: &Prompt,
        params: &GenerationParams,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        self.generate_watched(key, prompt, params, sink)
            .map(|(completion, _ids)| completion)
    }

    /// [`Self::generate_keyed`], the answer's token ids with it.
    fn generate_watched(
        &self,
        key: BatchKey,
        prompt: &Prompt,
        params: &GenerationParams,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<(Completion, wiped::Buf<u32>)> {
        let req = self.prepare(prompt, params.max_tokens)?;
        anyhow::ensure!(!req.prepared.prompt_ids.is_empty(), "empty prompt");
        let table = self
            .token_table
            .get(&self.tokenizer, &self.eos_ids, params)?;
        // Greedy without a schema: the device picks; otherwise the host does.
        let greedy = params
            .sampling
            .is_none_or(|s| crate::sampler::Sampler::new(s).is_greedy());
        #[cfg(test)]
        let greedy = greedy && !self.host_only.load(Ordering::SeqCst);
        let mode = if params.json_schema.is_none() && greedy {
            Mode::Device
        } else {
            Mode::Host
        };
        let budget = req.prepared.max_tokens;
        // The generation on a thread of its own, its caller's sink served
        // here: what the generation holds of the request, its prepared
        // prompt among it, is dropped at the reader's bound, whatever a
        // call of the sink does ([`Handed`]).
        let stalled = std::sync::atomic::AtomicBool::new(false);
        let within = self.line.reader;
        #[cfg(test)]
        let panics_at = self.answer_panics_at.load(Ordering::SeqCst);
        // The request it was served as, on a recording batch.
        #[cfg(any(test, feature = "step-keys"))]
        let named = std::sync::OnceLock::<u64>::new();
        #[cfg(any(test, feature = "step-keys"))]
        let named = &named;
        let ran = std::thread::scope(|scope| {
            let (asks, asked) = std::sync::mpsc::channel();
            let (tell, told) = std::sync::mpsc::channel();
            let stalled = &stalled;
            let answer = std::thread::Builder::new()
                .name("x0ne-session-answer".into())
                .spawn_scoped(scope, move || {
                    // SECURITY: the prepared prompt is this thread's from
                    // here on, the whole of it: its caller's thread keeps
                    // nothing of it, and it is dropped as this thread ends.
                    let req = req;
                    let mut handed = Handed {
                        asks,
                        told,
                        within,
                        stalled,
                        closed: std::cell::Cell::new(false),
                        #[cfg(test)]
                        panics_at: (panics_at, 0),
                    };
                    // No token asked: an empty answer, the engine never
                    // told (Core opens no request of no position).
                    if budget == 0 {
                        return stepped::run_watched(
                            &self.tokenizer,
                            &self.eos_ids,
                            table,
                            &req.prepared,
                            params,
                            &mut handed,
                            |_, _| Ok(NoLane),
                        );
                    }
                    stepped::run_watched(
                        &self.tokenizer,
                        &self.eos_ids,
                        table,
                        &req.prepared,
                        params,
                        &mut handed,
                        |ids, caller| {
                            let session = LaneSession::open(self, key, ids, mode, budget, caller)?;
                            #[cfg(any(test, feature = "step-keys"))]
                            if self.records {
                                let _ = named.set(session.id);
                            }
                            Ok(session)
                        },
                    )
                });
            let answer = match answer {
                Ok(answer) => answer,
                // Nothing of the request was told to the step thread.
                Err(e) => anyhow::bail!("session batch: no thread for the answer: {e}"),
            };
            serve_sink(sink, &asked, &tell);
            // A panic of the generation is its caller's, as when the
            // generation ran on the caller's thread.
            answer
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        });
        // Stage 4a: the caller's thread hears the request this
        // answer was served as, on a recording batch; none otherwise.
        #[cfg(any(test, feature = "step-keys"))]
        crate::step_keys::answered_as(named.get().copied());
        // SECURITY: a delivery closed for its reader is told so, whatever
        // the generation made of the call it gave up: never a cancel, which
        // says the caller left ([`crate::backend::Cancelled`]).
        if stalled.load(Ordering::SeqCst) {
            return Err(ReaderStalled.into());
        }
        ran.map(|(completion, written)| (completion, written.ids))
    }
}

impl Drop for SessionBatchModel {
    fn drop(&mut self) {
        // The last sender gone, the thread clears every lane and ends.
        let (gone, _) = std::sync::mpsc::channel();
        drop(std::mem::replace(&mut self.to, gone));
        if let Some(steps) = self.steps.take() {
            let _ = steps.join();
        }
    }
}

impl LoadedModel for SessionBatchModel {
    /// Qwen3 dense only (`core_backend::CoreEngine::admits`), whose chat
    /// prompt is the default one: its thinking prompt too.
    fn try_thinking_prompt(
        &self,
        messages: &[crate::server::ChatMessage],
    ) -> anyhow::Result<Prompt> {
        Ok(crate::server::thinking_prompt(messages))
    }
    fn generate(&self, prompt: &Prompt, max_tokens: usize) -> anyhow::Result<(String, (u32, u32))> {
        let mut c = self.generate_with(prompt, &GenerationParams::greedy(max_tokens))?;
        Ok((
            std::mem::take(&mut c.text),
            (c.prompt_tokens, c.completion_tokens),
        ))
    }

    fn generate_with(
        &self,
        prompt: &Prompt,
        params: &GenerationParams,
    ) -> anyhow::Result<Completion> {
        self.generate_streaming(prompt, params, &mut NoSink)
    }

    fn generate_whole(
        &self,
        prompt: &Prompt,
        params: &GenerationParams,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        self.generate_streaming(prompt, params, sink)
    }

    /// A request that names no key shares a step with none
    /// ([`BatchKey::alone`]).
    fn generate_streaming(
        &self,
        prompt: &Prompt,
        params: &GenerationParams,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        self.generate_keyed(BatchKey::alone(), prompt, params, sink)
    }

    fn generate_turn_as(
        &self,
        key: BatchKey,
        prompt: &Prompt,
        params: &GenerationParams,
        conversation: Option<&crate::conversation::Turn>,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        if conversation.is_some() {
            return Err(crate::backend::ConversationUnsupported.into());
        }
        // SECURITY: across callers, a request of no valid sealed secret is
        // refused before it is read or takes a place: served alone, it would
        // empty the batch, and anyone could stop everyone with it.
        if self.across && !matches!(key, BatchKey::Sealed(_)) {
            return Err(SecretRequired.into());
        }
        self.generate_keyed(key, prompt, params, sink)
    }

    fn model_digest_hex(&self) -> String {
        self.digest_hex.clone()
    }

    fn compute_device(&self) -> String {
        self.device.clone()
    }

    /// The requests of one client in a step, never two clients': the step
    /// thread admits one batch key at a time (`Book::admit`). Signed in every
    /// receipt ("batched within your session"). Across callers, two clients'
    /// may be, and every receipt signs that.
    fn isolation(&self) -> Isolation {
        if self.across {
            Isolation::ACROSS_CLIENTS
        } else {
            Isolation::WITHIN_ONE_CLIENT
        }
    }

    fn serving_limits(&self) -> Option<(usize, usize)> {
        Some((self.shape.class(), self.shape.chunk))
    }

    fn prefill_chunk_for(&self, _prompt_tokens: usize) -> Option<usize> {
        Some(self.shape.chunk)
    }

    /// Whether the step thread holds as many requests in its line as the
    /// line has places ([`Line::at_most`]), those in its channel among
    /// them: the next one would be refused busy. A look, for a server that
    /// answers busy before it reads a request; the place itself is taken,
    /// or refused, by the request (`Place::take`).
    fn line_full(&self) -> bool {
        self.queued.load(Ordering::SeqCst) >= self.line.at_most
    }

    /// A request waits here for its lane, and is told it started only once
    /// it holds it (`LaneSession::open`).
    fn keeps_a_line(&self) -> bool {
        true
    }

    /// The reader's bound of its line ([`Line::reader`]): how long each
    /// call of a caller's sink is waited for (`Handed`).
    fn reader_bound(&self) -> Option<Duration> {
        Some(self.line.reader)
    }

    /// SECURITY (invariant 9): the step thread stopped (a
    /// step's error, a panic, a lane the engine did not free): the model
    /// serves nothing more, and every request is told [`OutOfService`].
    fn out_of_service(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
pub(crate) mod tests;
