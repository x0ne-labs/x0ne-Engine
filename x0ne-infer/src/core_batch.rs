//! The blind batch: answers to several clients computed together, in steps
//! of one public shape, behind a flag that is off by default (the cloud
//! config's `batch`). No build serves it yet: a cloud config that names a
//! batch exits 80, this build linking no engine that steps one
//! ([`crate::core_backend::CoreEngine::linked`]). Only a stand-in engine in
//! the tests steps it, and whether a real step keeps the rule below is not
//! measured.
//!
//! An engine that steps a batch ([`BatchStep`](crate::core_batch::BatchStep))
//! runs one step at a time, each over every slot of its
//! [`BatchShape`](crate::core_batch::BatchShape): an op per slot, at most one
//! chunk of one prompt, a word per slot and a row of logits per host slot
//! out. This file is the Engine's side of it: the step thread that feeds that
//! engine, and the session ([`crate::stepped::LogitsSession`]) each request
//! decides its tokens through, as it does on one request at a time.
//!
//! SECURITY, the rule of every step: nothing about a step (its timing, the
//! size of any transfer, any loop bound, any count of launches) may depend on
//! client data, on how many slots are live, on positions or on how tokens are
//! picked; only on the public shape. The thread here keeps its half of it:
//!
//! - every step is handed an op for every slot, idle ones included, and steps
//!   go on while no slot is live;
//! - the steps keep to one grid, whose boundaries are a decode window apart,
//!   counted from when the thread started: each step takes the window of its
//!   kind ([`Windows`](crate::core_batch::Windows)), a decode step one
//!   boundary, a prefill step the whole number of them its window holds. A
//!   step's kind is the engine's, by the step's index alone
//!   ([`BatchStep::next_kind`](crate::core_batch::BatchStep::next_kind)),
//!   whatever the modes of the slots or how many are live. The thread's own
//!   work for a step (handing out the output of the step before, draining
//!   what the sessions handed over, filling free slots, building the ops,
//!   and the engine's preparation of the step, its ops and chunk copied into
//!   its input with no call to the device,
//!   [`BatchStep::prepare`](crate::core_batch::BatchStep::prepare)) ends
//!   before the step's boundary, where the step is launched
//!   ([`BatchStep::launch`](crate::core_batch::BatchStep::launch)): what the
//!   sessions hand over is drained a quarter of a decode window before it.
//!   Work that overruns the boundary puts the step on the first boundary
//!   after the work, never between two, and every boundary passed is counted
//!   ([`CoreBatchModel::overruns`](crate::core_batch::CoreBatchModel::overruns)).
//!   The code keeps that grid for the thread's own work. How late the
//!   operating system wakes the thread is not bounded by the code, and is
//!   yet to be measured.
//!   A step and the thread's work around it must fit in its kind's window:
//!   whoever sets the windows measures that with the engine that steps the
//!   batch;
//! - a host slot whose token is not drained before a step is held
//!   ([`SlotOp::Hold`](crate::core_batch::SlotOp::Hold)), its state
//!   unchanged, and fed at the first step after its token is drained. That
//!   the engine runs decode rows in a pass of their own on every step,
//!   prefill or decode, so that this step is the very next one, is part of
//!   the contract of [`BatchStep`](crate::core_batch::BatchStep), not
//!   something this file checks;
//! - a request whose prompt and completion do not fit a slot's class is
//!   refused before the thread hears of it ([`crate::backend::OverClass`]),
//!   under the turn the server took for it, so its refusal leaves when the
//!   turn's padded time ends.
//!
//! Client data on the way: a prompt's ids, each row of logits, a host
//! token on its way to the step thread and a word on its way back travel in
//! [`crate::wiped`] buffers, so the channels between the thread and the
//! sessions hold a pointer, and each value is zeroed when its buffer drops.
//! A token waits for its step in its buffer, and the ops a step is handed
//! are zeroed after it.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

use tokenizers::Tokenizer;
use zeroize::{Zeroize, Zeroizing};

use crate::backend::{
    BatchKey, Completion, GenerationParams, Isolation, LoadedModel, NoSink, OverClass, TokenSink,
};
use crate::prompt::Prompt;
use crate::stepped::{self, DevicePick, LogitsSession, Prepared, TableCache};
use crate::wiped;

/// The word a step returns for a slot that holds no request.
pub const DUMMY_WORD: u32 = 0xFFFF_FFFE;

/// The word of a slot whose row has no finite maximum: its request has
/// failed, and the engine refuses a further `Next` on the slot until its
/// release (x0ne Core's `FAILED_WORD`).
pub const FAILED_WORD: u32 = 0xFFFF_FFFF;

/// What a request whose slot failed is told: one fixed text, which names no
/// value of it.
const FAILED: &str = "the batch engine could not compute this answer";

/// The public shape of every step of a batch: the same for the whole life
/// of the engine, and the only thing a step's time and transfers follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchShape {
    /// Requests served together: slots per step.
    pub slots: usize,
    /// The most tokens one slot holds, prompt and completion together.
    pub class: usize,
    /// Prompt rows of the one chunk a prefill step runs, padded to it.
    pub chunk: usize,
    /// One prefill step every `cadence` steps; the others decode.
    pub cadence: usize,
    /// Rows of logits a step returns, one per slot.
    pub host_rows: usize,
}

impl BatchShape {
    /// The shape a cloud config's `batch` names.
    pub fn of(batch: &crate::cloud_config::Batch) -> Self {
        let n = |v: u32| usize::try_from(v).unwrap_or(usize::MAX);
        Self {
            slots: n(batch.slots),
            class: n(batch.class),
            chunk: n(batch.chunk),
            cadence: n(batch.cadence),
            host_rows: n(batch.host_rows),
        }
    }

    /// The bounds the config's reader holds it to, again for an engine
    /// built by other means.
    pub fn check(&self) -> anyhow::Result<()> {
        anyhow::ensure!(self.slots >= 1, "batch: no slot");
        anyhow::ensure!(
            self.host_rows == self.slots,
            "batch: {} host rows for {} slots",
            self.host_rows,
            self.slots
        );
        anyhow::ensure!(self.cadence >= 2, "batch: a cadence of {}", self.cadence);
        anyhow::ensure!(self.chunk >= 1, "batch: a chunk of no row");
        anyhow::ensure!(
            self.class >= self.chunk.saturating_add(self.slots),
            "batch: a class of {} under a chunk of {} and {} slots",
            self.class,
            self.chunk,
            self.slots
        );
        Ok(())
    }
}

/// The host windows of a batch's steps, by kind, public as the shape is: the
/// grid's boundaries are a decode window apart, and a prefill step takes a
/// whole number of them, one or more. A cloud config names one window, the
/// same for both kinds ([`Windows::same`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Windows {
    /// A decode step's window: the grid's period.
    decode: Duration,
    /// A prefill step's window, in decode windows: one or more.
    prefill_spans: u64,
}

impl Windows {
    /// One window for both kinds of step.
    pub fn same(window: Duration) -> Self {
        Self {
            decode: window,
            prefill_spans: 1,
        }
    }

    /// `decode` for a decode step and `prefill` for a prefill step: refused
    /// unless `decode` is some time and `prefill` a whole number of
    /// `decode`s, one or more. Whole, so that the grid stays one of decode
    /// windows: a step that overruns goes on a boundary of it, as with one
    /// window, never between two. At most `u32::MAX` of them, so that
    /// [`Windows::prefill`] gives back the window the grid keeps.
    pub fn by_kind(decode: Duration, prefill: Duration) -> anyhow::Result<Self> {
        anyhow::ensure!(!decode.is_zero(), "batch: a decode window of no time");
        let (d, p) = (decode.as_nanos(), prefill.as_nanos());
        anyhow::ensure!(
            p >= d && p % d == 0,
            "batch: a prefill window of {prefill:?}: a whole number of decode \
             windows of {decode:?}, one or more"
        );
        let spans = u32::try_from(p / d).map_err(|_| {
            anyhow::anyhow!(
                "batch: a prefill window of {prefill:?}: more than {} decode \
                 windows of {decode:?}",
                u32::MAX
            )
        })?;
        Ok(Self {
            decode,
            prefill_spans: u64::from(spans),
        })
    }

    /// A decode step's window: the grid's period.
    pub fn decode(&self) -> Duration {
        self.decode
    }

    /// A prefill step's window.
    pub fn prefill(&self) -> Duration {
        self.decode
            .saturating_mul(u32::try_from(self.prefill_spans).unwrap_or(u32::MAX))
    }

    /// The boundaries of the grid a prefill step takes: its window in
    /// decode windows.
    pub fn prefill_spans(&self) -> u64 {
        self.prefill_spans
    }
}

/// How a slot's tokens are picked: by the engine on its device (greedy), or
/// by the Engine on the host from the slot's row (sampling, a schema).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Device,
    Host,
}

/// What a step does with one slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotOp {
    /// No request in the slot, or one whose prompt is being prefilled.
    Idle,
    /// A live request whose next token is not there: its state unchanged.
    Hold,
    /// A live request's next position: a device slot's own word
    /// (`host_token: None`), or the token the host picked for a host slot.
    Next { host_token: Option<u32> },
    /// The request is over: its slot is cleared.
    Release,
}

/// A host token zeroed in place before the op is idle again.
impl Zeroize for SlotOp {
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

/// One chunk of one prompt: `tokens` at positions `offset..`, padded by the
/// engine to the shape's chunk; `last` makes the slot live in `mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkIn<'a> {
    pub slot: usize,
    pub offset: usize,
    pub tokens: &'a [u32],
    pub last: bool,
    pub mode: Mode,
}

/// What one step is handed: an op per slot, and on a prefill step at most
/// one chunk.
#[derive(Debug, Clone, Copy)]
pub struct StepIn<'a> {
    pub ops: &'a [SlotOp],
    pub chunk: Option<ChunkIn<'a>>,
    /// The host tokens the drain before the step took: for the tests to
    /// check each is fed at the step that took it.
    #[cfg(test)]
    pub(crate) tokens: usize,
    /// How many times the drain before the step found its channel empty:
    /// for the tests to check it looked once and went on.
    #[cfg(test)]
    pub(crate) empties: usize,
    /// The slots whose release the drain before the step took, a bit each: for
    /// the tests to check each is released at the step that took it. One whose
    /// request failed is released at the next step, its message come or not.
    #[cfg(test)]
    pub(crate) releases: u64,
}

/// What the launch of a prepared step is handed: nothing outside the tests.
#[derive(Debug, Clone, Copy)]
pub struct LaunchIn {
    /// The boundary of the grid the step thread put the step on, counted
    /// from its origin: for the tests to check the thread's own choice.
    #[cfg(test)]
    pub(crate) on: u64,
}

/// Which kind a step is: fixed by its index alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepKind {
    Decode,
    Prefill,
}

/// What one step gives back: a word per slot ([`DUMMY_WORD`] for one that
/// holds no live request), and `host_rows` rows of logits, a live host
/// slot's own and zeros for the others.
#[derive(Debug, Clone, Copy)]
pub struct StepOut<'a> {
    pub kind: StepKind,
    pub index: u64,
    pub words: &'a [u32],
    pub rows: &'a [f32],
}

/// An engine that steps a batch of one shape.
pub trait BatchStep: Send {
    /// Its shape, the same for its whole life.
    fn shape(&self) -> BatchShape;
    /// The kind of the next step: a prefill one every `cadence` steps.
    fn next_kind(&self) -> StepKind;
    /// Prepares the next step over every slot, with no call to the device:
    /// its ops and its chunk copied into the engine's input, so that what
    /// this takes, which may follow the chunk, is the step thread's own work,
    /// done before the step's boundary. A step prepared before and not
    /// launched is dropped. An error stops the batch, as one of
    /// [`BatchStep::launch`].
    fn prepare(&mut self, input: &StepIn<'_>) -> anyhow::Result<()>;
    /// Runs the step [`BatchStep::prepare`] made, over every slot: called on
    /// the step's boundary, its first work a call to the device. An error
    /// stops the batch, and its text goes to the TD's log, which the host
    /// reads, and to no session: it names no value of a request (no token,
    /// nor a length or an offset of one). A formatted text is withheld there
    /// ([`crate::backend::disclosed`]).
    fn launch(&mut self, at: LaunchIn) -> anyhow::Result<StepOut<'_>>;
    /// Whether `slot` holds nothing: never used, or cleared by its release.
    fn slot_free(&self, slot: usize) -> bool;
    /// Clears every slot: when the batch stops, whatever it held. An
    /// error's text goes to the TD's log, as [`BatchStep::launch`]'s, and
    /// names no value of a request either.
    fn scrub_all(&mut self) -> anyhow::Result<()>;
}

/// A session's messages to the step thread.
enum In {
    Join {
        id: u64,
        /// Whose request it is: a step holds requests of one key only.
        key: BatchKey,
        prompt: wiped::Buf<u32>,
        mode: Mode,
        budget: usize,
        out: Sender<Out>,
    },
    /// A host slot's next token, in a buffer of one.
    Token {
        id: u64,
        token: wiped::Buf<u32>,
    },
    Release {
        id: u64,
    },
}

/// The step thread's messages to a session.
enum Out {
    Row(wiped::Buf<f32>),
    /// A device slot's next word, in a buffer of one.
    Word(wiped::Buf<u32>),
    Released(Result<(), String>),
    /// The slot's row had no finite maximum: [`FAILED`], to this request
    /// alone.
    Failed,
    /// The batch stopped: [`STOPPED`], the one text every session is told.
    Stopped,
}

const STOPPED: &str = "the batch engine stopped";

/// A request in a slot.
struct Lane {
    id: u64,
    key: BatchKey,
    out: Sender<Out>,
    mode: Mode,
    prompt: wiped::Buf<u32>,
    /// Prompt tokens prefilled so far.
    done: usize,
    live: bool,
    /// Device words still owed.
    left: usize,
    /// A host slot's token, handed over and not yet fed, in its buffer.
    token: Option<wiped::Buf<u32>>,
    release: bool,
    /// Its row had no finite maximum: released at the next step.
    failed: bool,
    /// Steps since the one that released its slot, while the engine has not
    /// filled it yet.
    draining: Option<usize>,
}

/// The one value a buffer of one carries.
fn one(carried: &wiped::Buf<u32>) -> Option<u32> {
    carried.first().copied()
}

/// The op a step hands the slot of `lane`.
fn op_for(lane: Option<&mut Lane>) -> SlotOp {
    let Some(l) = lane else {
        return SlotOp::Idle;
    };
    // A failed slot takes no further token: it is released.
    l.release |= l.failed;
    if l.release {
        // Released once; then idle until the engine has filled the slot.
        if l.draining.is_some() {
            SlotOp::Idle
        } else {
            l.draining = Some(0);
            SlotOp::Release
        }
    } else if !l.live {
        SlotOp::Idle
    } else if l.mode == Mode::Device {
        if l.left > 0 {
            SlotOp::Next { host_token: None }
        } else {
            SlotOp::Hold
        }
    } else {
        // Its buffer zeroed as it drops here: the value lives on in the op,
        // zeroed after the step.
        l.token
            .take()
            .and_then(|t| one(&t))
            .map_or(SlotOp::Hold, |t| SlotOp::Next {
                host_token: Some(t),
            })
    }
}

/// Ends the batch: every request in it or waiting for it is told
/// [`STOPPED`], and nothing else. A failure's `why` goes to the TD's log
/// alone: a fixed text, a slot's index, or the engine's error as far as
/// [`crate::backend::disclosed`] says it. The slots are cleared when
/// the thread ends ([`steps_then_scrub`]).
fn stop(lanes: &mut [Option<Lane>], waiting: &mut VecDeque<Lane>, why: Option<&str>) {
    if let Some(why) = why {
        eprintln!("x0ne-infer: {STOPPED}: {why}");
    }
    for lane in lanes
        .iter_mut()
        .filter_map(Option::take)
        .chain(waiting.drain(..))
    {
        let _ = lane.out.send(Out::Stopped);
    }
}

/// The step thread's body: [`run_steps`], then every slot of `engine`
/// cleared, on every way out: a stop, the last session gone, or a panic. A
/// panic's unwind drops the requests it held, so each of their sessions
/// gets [`STOPPED`]; the thread then ends, its channel closed, and every
/// later request gets it too: the batch never serves again, whether the
/// slots could be cleared or not.
fn steps_then_scrub(
    engine: &mut dyn BatchStep,
    windows: Windows,
    origin: Instant,
    from: &Receiver<In>,
    overruns: &AtomicU64,
) {
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_steps(engine, windows, origin, from, overruns);
    }));
    if ran.is_err() {
        eprintln!("x0ne-infer: {STOPPED}: its step thread panicked");
    }
    let scrubbed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.scrub_all()));
    match scrubbed {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            let why = crate::backend::disclosed(&e);
            eprintln!("x0ne-infer: the batch engine's slots were not cleared: {why}");
        }
        Err(_) => eprintln!("x0ne-infer: the batch engine panicked clearing its slots"),
    }
}

/// The share of a decode window, before each boundary, in which the
/// thread does its own work for the step on it: a quarter. What the
/// sessions hand over before then goes into that step; later, into the
/// next.
const WORK_SHARE: u32 = 4;

/// How many boundaries of the grid a step of `kind` takes, from the one it
/// is launched on to the one the next step goes on: one for a decode step;
/// for a prefill step, the decode windows its window holds. The kind is the
/// engine's, by the step's index alone: nothing the slots hold moves it.
fn spans(windows: Windows, kind: StepKind) -> u64 {
    match kind {
        StepKind::Decode => 1,
        StepKind::Prefill => windows.prefill_spans,
    }
}

/// Where the grid of `window` from `origin` has its boundary `k`.
fn boundary(origin: Instant, window: Duration, k: u64) -> Instant {
    let ns = window.as_nanos().saturating_mul(u128::from(k));
    origin + Duration::from_nanos(u64::try_from(ns).unwrap_or(u64::MAX))
}

/// The first boundary at or after `at`.
fn boundary_after(origin: Instant, window: Duration, at: Instant) -> u64 {
    let w = window.as_nanos().max(1);
    let after = at.saturating_duration_since(origin).as_nanos();
    u64::try_from(after.div_ceil(w)).unwrap_or(u64::MAX)
}

/// The boundary the step meant for boundary `k` goes on, when the step
/// thread's own work for it ended at `ready`, and how many boundaries that
/// passes with no step: `k` itself when `ready` is not past it; else the
/// first boundary at or after `ready`. The thread then sleeps until it: how
/// late the OS wakes it is not the thread's work, and moves neither this
/// boundary nor the next.
fn step_boundary(origin: Instant, window: Duration, k: u64, ready: Instant) -> (u64, u64) {
    if ready <= boundary(origin, window, k) {
        return (k, 0);
    }
    let on = boundary_after(origin, window, ready);
    (on, on.saturating_sub(k))
}

/// Sleeps until `at`, if it is not past.
fn sleep_until(at: Instant) {
    let now = Instant::now();
    if at > now {
        std::thread::sleep(at - now);
    }
}

/// The step thread: steps `engine` at its shape until every sender is gone
/// or the engine fails, on the grid of decode windows of `windows` from
/// `origin`: each step takes the boundaries of its kind's window (`spans`),
/// and the next goes on the boundary after them. Its own work for a step
/// ends before the step's boundary; work that overruns it puts the step on
/// the first boundary after the work, never between two, and adds the
/// boundaries it passed to `overruns` (`step_boundary`). How late the OS
/// wakes the thread is not its work, and the code does not bound it.
fn run_steps(
    engine: &mut dyn BatchStep,
    windows: Windows,
    origin: Instant,
    from: &Receiver<In>,
    overruns: &AtomicU64,
) {
    let shape = engine.shape();
    let n = shape.slots;
    let mut lanes: Vec<Option<Lane>> = (0..n).map(|_| None).collect();
    let mut waiting: VecDeque<Lane> = VecDeque::new();
    // Slots being prefilled, in the order they were admitted.
    let mut prefill: VecDeque<usize> = VecDeque::new();
    let mut ops: Zeroizing<Vec<SlotOp>> = Zeroizing::new(vec![SlotOp::Idle; n]);
    let mut row_len: Option<usize> = None;
    let window = windows.decode;
    let work = window / WORK_SHARE;
    // The next step's boundary: the first is a decode window after the
    // origin.
    let mut k: u64 = 1;
    loop {
        let at = boundary(origin, window, k);
        sleep_until(at.checked_sub(work).unwrap_or(at));
        // The host tokens this drain takes, how often it finds its channel
        // empty, and the slots whose release it takes, for the tests.
        #[cfg(test)]
        let (mut tokens, mut empties, mut releases) = (0, 0, 0u64);
        // What the sessions handed over since the last drain.
        loop {
            let next = from.try_recv();
            #[cfg(test)]
            {
                empties += usize::from(matches!(next, Err(TryRecvError::Empty)));
            }
            match next {
                Ok(In::Join {
                    id,
                    key,
                    prompt,
                    mode,
                    budget,
                    out,
                }) => waiting.push_back(Lane {
                    id,
                    key,
                    out,
                    mode,
                    prompt,
                    done: 0,
                    live: false,
                    left: budget,
                    token: None,
                    release: false,
                    failed: false,
                    draining: None,
                }),
                Ok(In::Token { id, token }) => {
                    #[cfg(test)]
                    {
                        tokens += 1;
                    }
                    let lane = lanes.iter_mut().flatten().find(|l| l.id == id);
                    if let Some(lane) = lane.filter(|l| l.live && l.mode == Mode::Host) {
                        lane.token = Some(token);
                    }
                }
                Ok(In::Release { id }) => {
                    if let Some(at) = waiting.iter().position(|l| l.id == id) {
                        if let Some(lane) = waiting.remove(at) {
                            let _ = lane.out.send(Out::Released(Ok(())));
                        }
                    } else if let Some(slot) = lanes
                        .iter()
                        .position(|l| l.as_ref().is_some_and(|l| l.id == id))
                    {
                        prefill.retain(|&s| s != slot);
                        if let Some(lane) = lanes[slot].as_mut() {
                            lane.release = true;
                        }
                        #[cfg(test)]
                        {
                            releases |= 1 << slot;
                        }
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    stop(&mut lanes, &mut waiting, None);
                    return;
                }
            }
        }
        // SECURITY: requests into free slots, first come first, of one batch
        // key at a time. The batch's key is that of every request in a slot,
        // live, prefilling or released and not yet filled again; a request of
        // another key at the head of the line waits until no slot holds one,
        // and every request behind it waits with it, those of the batch's key
        // too: the batch drains, then changes hands, and a waiting client's
        // wait is bounded by the answers already in the batch.
        let mut key = batch_key(&lanes);
        for (slot, lane) in lanes.iter_mut().enumerate() {
            let Some(next) = waiting.front() else {
                break;
            };
            if key.is_some_and(|held| held != next.key) {
                break;
            }
            if lane.is_none() && engine.slot_free(slot) {
                key = Some(next.key);
                *lane = waiting.pop_front();
                prefill.push_back(slot);
            }
        }
        // Checked again on every step, whatever admitted them: a step never
        // holds requests of two keys; the batch stops rather than run one.
        if !one_key(&lanes) {
            stop(&mut lanes, &mut waiting, Some("two batch keys in a step"));
            return;
        }
        for (op, lane) in ops.iter_mut().zip(lanes.iter_mut()) {
            *op = op_for(lane.as_mut());
        }
        let kind = engine.next_kind();
        // The boundaries this step takes: its kind's window.
        let span = spans(windows, kind);
        let chunk = match (kind, prefill.front()) {
            (StepKind::Prefill, Some(&slot)) => lanes[slot].as_ref().map(|l| {
                let start = l.done;
                let end = start.saturating_add(shape.chunk).min(l.prompt.len());
                ChunkIn {
                    slot,
                    offset: start,
                    tokens: &l.prompt[start..end],
                    last: end == l.prompt.len(),
                    mode: l.mode,
                }
            }),
            _ => None,
        };
        let prefilled = chunk.map(|c| (c.slot, c.tokens.len(), c.last));
        let input = StepIn {
            ops: &ops,
            chunk,
            #[cfg(test)]
            tokens,
            #[cfg(test)]
            empties,
            #[cfg(test)]
            releases,
        };
        // The engine's preparation of the step is the thread's own work too:
        // it ends before the clock read that puts the step on its boundary.
        let prepared = engine.prepare(&input);
        // The step on its boundary; past it, on the first one after the
        // work, each boundary passed counted.
        let (on, passed) = step_boundary(origin, window, k, Instant::now());
        if passed > 0 {
            overruns.fetch_add(passed, Ordering::Relaxed);
        }
        sleep_until(boundary(origin, window, on));
        k = on.saturating_add(span);
        let launched = prepared.and_then(|()| {
            engine.launch(LaunchIn {
                #[cfg(test)]
                on,
            })
        });
        let failed = match launched {
            Err(e) => Some(format!("a step failed: {}", crate::backend::disclosed(&e))),
            Ok(out) => {
                let vocab = out.rows.len() / shape.host_rows;
                if out.words.len() != n
                    || vocab == 0
                    || vocab * shape.host_rows != out.rows.len()
                    || row_len.is_some_and(|r| r != out.rows.len())
                {
                    Some("a step returned an output not of its shape".to_string())
                } else {
                    row_len = Some(out.rows.len());
                    dispatch(&mut lanes, &ops, prefilled, &out, vocab)
                }
            }
        };
        ops.iter_mut().for_each(Zeroize::zeroize);
        if let Some(why) = failed {
            stop(&mut lanes, &mut waiting, Some(&why));
            return;
        }
        if let Some((slot, _, true)) = prefilled {
            prefill.retain(|&s| s != slot);
        }
        // Released slots, judged once each step is over. The engine fills one
        // released slot a step, in the order of the releases, so a slot is
        // free at most `n` steps after the one that released it; one still
        // not free then fails its answer and stops the batch.
        let mut uncleared = false;
        for (slot, lane) in lanes.iter_mut().enumerate() {
            let Some(waited) = lane.as_ref().and_then(|l| l.draining) else {
                continue;
            };
            let cleared = engine.slot_free(slot);
            if !cleared && waited < n {
                if let Some(l) = lane.as_mut() {
                    l.draining = Some(waited + 1);
                }
                continue;
            }
            let Some(released) = lane.take() else {
                continue;
            };
            let answer = if cleared {
                Ok(())
            } else {
                Err(format!(
                    "slot {slot} was not cleared after its answer: the batch stops"
                ))
            };
            let _ = released.out.send(Out::Released(answer));
            uncleared |= !cleared;
        }
        if uncleared {
            stop(&mut lanes, &mut waiting, Some("a slot was not cleared"));
            return;
        }
    }
}

/// The key of the requests in the slots, live or draining: `None` when no
/// slot holds one.
fn batch_key(lanes: &[Option<Lane>]) -> Option<BatchKey> {
    lanes.iter().flatten().map(|l| l.key).next()
}

/// Whether every request in a slot has the same key.
fn one_key(lanes: &[Option<Lane>]) -> bool {
    let mut keys = lanes.iter().flatten().map(|l| l.key);
    let first = keys.next();
    keys.all(|other| Some(other) == first)
}

/// Hands each slot what its step computed for it: the first token of a
/// prompt just prefilled, a device word, or a host slot's row. `Some` names
/// an output the batch cannot go on from.
fn dispatch(
    lanes: &mut [Option<Lane>],
    ops: &[SlotOp],
    prefilled: Option<(usize, usize, bool)>,
    out: &StepOut<'_>,
    vocab: usize,
) -> Option<String> {
    for (slot, lane) in lanes.iter_mut().enumerate() {
        let Some(lane) = lane.as_mut() else {
            continue;
        };
        let first = match prefilled {
            Some((s, tokens, last)) if s == slot => {
                lane.done += tokens;
                if !last {
                    continue;
                }
                lane.live = true;
                true
            }
            _ => false,
        };
        let device = match (first, ops[slot]) {
            (true, _) => lane.mode == Mode::Device,
            (false, SlotOp::Next { host_token }) => host_token.is_none(),
            _ => continue,
        };
        // Its row had no finite maximum: the engine takes no further token
        // for the slot. Its request alone fails, and the slot is released.
        if out.words[slot] == FAILED_WORD {
            lane.failed = true;
            let _ = lane.out.send(Out::Failed);
            continue;
        }
        // A session gone has sent its release: what is sent to it is dropped.
        if device {
            let word = out.words[slot];
            if word == DUMMY_WORD {
                return Some(format!("slot {slot} is live and its word is the dummy"));
            }
            lane.left = lane.left.saturating_sub(1);
            let _ = lane.out.send(Out::Word(wiped::buf(&[word])));
        } else {
            let row = &out.rows[slot * vocab..(slot + 1) * vocab];
            let _ = lane.out.send(Out::Row(wiped::buf(row)));
        }
    }
    None
}

/// One request's slot in the batch, as [`stepped::run_with_table`] drives it.
struct SlotSession {
    id: u64,
    mode: Mode,
    to: Sender<In>,
    from: Receiver<Out>,
    row: wiped::Buf<f32>,
    /// A device slot's first word, from the step that prefilled it.
    first: Option<wiped::Buf<u32>>,
    /// Not yet released.
    open: bool,
}

impl SlotSession {
    /// Joins the batch with `ids` as a request of `key` and waits for the
    /// first token's output.
    fn open(
        model: &CoreBatchModel,
        key: BatchKey,
        ids: &[u32],
        mode: Mode,
        budget: usize,
    ) -> anyhow::Result<Self> {
        let (out, from) = std::sync::mpsc::channel();
        let id = model.ids.fetch_add(1, Ordering::Relaxed);
        model
            .to
            .send(In::Join {
                id,
                key,
                prompt: wiped::buf(ids),
                mode,
                budget,
                out,
            })
            .map_err(|_| anyhow::anyhow!(STOPPED))?;
        let mut session = Self {
            id,
            mode,
            to: model.to.clone(),
            from,
            row: wiped::Buf::default(),
            first: None,
            open: true,
        };
        match session.recv()? {
            Out::Word(w) if mode == Mode::Device => session.first = Some(w),
            Out::Row(r) if mode == Mode::Host => session.row = r,
            _ => anyhow::bail!("the batch engine answered a join out of turn"),
        }
        Ok(session)
    }

    fn recv(&self) -> anyhow::Result<Out> {
        match self.from.recv() {
            // Stopped, or the thread gone: the one text either way.
            Ok(Out::Stopped) | Err(_) => Err(anyhow::anyhow!(STOPPED)),
            Ok(Out::Failed) => Err(anyhow::anyhow!(FAILED)),
            Ok(out) => Ok(out),
        }
    }
}

impl LogitsSession for SlotSession {
    fn logits(&self) -> &[f32] {
        &self.row
    }

    fn step(&mut self, token: u32) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.mode == Mode::Host,
            "a device slot is fed by its device"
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
        self.open = false;
        self.to
            .send(In::Release { id: self.id })
            .map_err(|_| anyhow::anyhow!(STOPPED))?;
        loop {
            match self.from.recv() {
                Ok(Out::Released(r)) => return r.map_err(|e| anyhow::anyhow!(e)),
                // Outputs computed before the release, for nobody now.
                Ok(Out::Word(_) | Out::Row(_) | Out::Failed) => {}
                Ok(Out::Stopped) | Err(_) => anyhow::bail!(STOPPED),
            }
        }
    }

    fn picks_on_device(&self, rule: DevicePick) -> bool {
        let DevicePick::Greedy = rule;
        self.mode == Mode::Device
    }

    /// The budget went with the join: the step thread feeds a device slot
    /// that many words, then holds it.
    fn next_on_device(&mut self, rule: DevicePick, _budget: usize) -> anyhow::Result<u32> {
        let DevicePick::Greedy = rule;
        anyhow::ensure!(
            self.mode == Mode::Device,
            "a host slot's tokens are picked on the host"
        );
        // Read, then its buffer zeroed as it drops.
        let word = match self.first.take() {
            Some(w) => w,
            None => match self.recv()? {
                Out::Word(w) => w,
                _ => anyhow::bail!("the batch engine answered a device slot out of turn"),
            },
        };
        one(&word).ok_or_else(|| anyhow::anyhow!("the batch engine sent an empty word"))
    }
}

impl Drop for SlotSession {
    fn drop(&mut self) {
        // An answer that ended on an error or a panic gives its slot back too.
        if self.open {
            let _ = self.to.send(In::Release { id: self.id });
        }
    }
}

/// A model served by an engine that steps a batch: every request decides
/// its tokens as on one request at a time ([`stepped::run_with_table`]),
/// over a slot of the batch.
pub struct CoreBatchModel {
    to: Sender<In>,
    steps: Option<std::thread::JoinHandle<()>>,
    shape: BatchShape,
    /// Steps put on a later boundary than theirs: the thread's own work
    /// overran the one before.
    overruns: std::sync::Arc<AtomicU64>,
    /// Where the grid of the steps starts.
    #[cfg(test)]
    origin: Instant,
    ids: AtomicU64,
    tokenizer: Tokenizer,
    eos_ids: Vec<u32>,
    token_table: TableCache,
    digest_hex: String,
    device: String,
}

impl CoreBatchModel {
    /// The model over `engine`, its step thread started: steps run from
    /// now on, each its kind's window of `windows` after the one before, on
    /// a grid that starts now.
    pub fn over(
        engine: Box<dyn BatchStep>,
        windows: Windows,
        tokenizer: Tokenizer,
        eos_ids: Vec<u32>,
        digest_hex: String,
        device: String,
    ) -> anyhow::Result<Self> {
        let shape = engine.shape();
        shape.check()?;
        anyhow::ensure!(
            !windows.decode.is_zero() && windows.prefill_spans >= 1,
            "batch: a host window of no time"
        );
        let (to, from) = std::sync::mpsc::channel();
        let origin = Instant::now();
        let overruns = std::sync::Arc::new(AtomicU64::new(0));
        let counted = overruns.clone();
        let steps = std::thread::Builder::new()
            .name("x0ne-batch-steps".into())
            .spawn(move || {
                let mut engine = engine;
                steps_then_scrub(&mut *engine, windows, origin, &from, &counted);
            })?;
        Ok(Self {
            to,
            steps: Some(steps),
            shape,
            overruns,
            #[cfg(test)]
            origin,
            ids: AtomicU64::new(0),
            tokenizer: crate::prompt::text_only(tokenizer),
            eos_ids,
            token_table: TableCache::default(),
            digest_hex,
            device,
        })
    }

    /// Boundaries passed so far with no step on them, because the step
    /// thread's own work before a step overran the step's boundary. How late
    /// the OS wakes the thread is not counted here.
    pub fn overruns(&self) -> u64 {
        self.overruns.load(Ordering::Relaxed)
    }

    /// The prompt's ids, refused whole when it and the completion asked
    /// for do not fit a slot ([`OverClass`]): before the step thread hears
    /// of the request.
    fn prepare(&self, prompt: &Prompt, max_tokens: usize) -> anyhow::Result<Prepared> {
        let prompt_ids = wiped::Buf::new(crate::prompt::encode(&self.tokenizer, prompt)?);
        let class = self.shape.class;
        if prompt_ids.len().saturating_add(max_tokens) > class {
            return Err(OverClass {
                prompt_tokens: prompt_ids.len(),
                max_tokens,
                class,
            }
            .into());
        }
        let max_tokens = crate::backend::generation_budget(prompt_ids.len(), max_tokens, class)?;
        Ok(Prepared {
            prompt_ids,
            max_tokens,
        })
    }
}

impl Drop for CoreBatchModel {
    fn drop(&mut self) {
        // The last sender gone, the thread clears every slot and ends.
        let (gone, _) = std::sync::mpsc::channel();
        drop(std::mem::replace(&mut self.to, gone));
        if let Some(steps) = self.steps.take() {
            let _ = steps.join();
        }
    }
}

impl LoadedModel for CoreBatchModel {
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
        self.generate_keyed(key, prompt, params, sink)
    }

    fn model_digest_hex(&self) -> String {
        self.digest_hex.clone()
    }

    fn compute_device(&self) -> String {
        self.device.clone()
    }

    /// The requests of one client in a step, never two clients': the step
    /// thread admits one batch key at a time (`run_steps`). Signed in every
    /// receipt ("batched within your session").
    fn isolation(&self) -> Isolation {
        Isolation::WITHIN_ONE_CLIENT
    }

    fn serving_limits(&self) -> Option<(usize, usize)> {
        Some((self.shape.class, self.shape.chunk))
    }

    fn prefill_chunk_for(&self, _prompt_tokens: usize) -> Option<usize> {
        Some(self.shape.chunk)
    }
}

impl CoreBatchModel {
    /// One request of `key`, decided as on one request at a time, over a
    /// slot of the batch.
    fn generate_keyed(
        &self,
        key: BatchKey,
        prompt: &Prompt,
        params: &GenerationParams,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        let req = self.prepare(prompt, params.max_tokens)?;
        let table = self
            .token_table
            .get(&self.tokenizer, &self.eos_ids, params)?;
        // Greedy without a schema: the device picks; otherwise the host does.
        let greedy = params
            .sampling
            .is_none_or(|s| crate::sampler::Sampler::new(s).is_greedy());
        let mode = if params.json_schema.is_none() && greedy {
            Mode::Device
        } else {
            Mode::Host
        };
        let budget = req.max_tokens;
        stepped::run_with_table(
            &self.tokenizer,
            &self.eos_ids,
            table,
            &req,
            params,
            sink,
            |ids| SlotSession::open(self, key, ids, mode, budget),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{
        BatchKey, Cancelled, GenerationParams, Isolation, LoadedModel, NoSink, Sampling, TokenSink,
    };
    use sha2::{Digest, Sha256};
    use std::cell::{Cell, RefCell};
    use std::ops::ControlFlow;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    /// What one step was handed, and what it moved.
    #[derive(Debug, Clone)]
    struct Seen {
        /// When the step was launched.
        at: Instant,
        /// The slots holding a request's data at the step's start: from its
        /// first chunk until the engine filled the slot again.
        holding: Vec<bool>,
        /// When its preparation ended.
        prepared: Instant,
        /// The boundary the step thread put the step on.
        on: u64,
        /// The host tokens the drain before it took.
        tokens: usize,
        /// How many times that drain found its channel empty.
        empties: usize,
        /// The slots whose release that drain took, a bit each.
        releases: u64,
        /// Whether the caller the fake follows ([`Fake::follows`]) had left
        /// when the step ran.
        left: bool,
        kind: StepKind,
        ops: Vec<SlotOp>,
        /// Slot, offset, tokens, last, mode.
        chunk: Option<(usize, usize, Vec<u32>, bool, Mode)>,
        bytes_in: usize,
        bytes_out: usize,
    }

    /// Bytes of a chunk's descriptor: slot, offset, length, flags.
    const DESCRIPTOR: usize = 16;

    /// What every step of `shape` moves over a vocabulary of `vocab`, as a
    /// batched engine copies it: in, a word per slot's op, the chunk's
    /// descriptor and its `chunk` tokens (padded) and the slot to clear;
    /// out, a word per slot and `host_rows` rows of logits.
    fn moved(shape: BatchShape, vocab: usize) -> (usize, usize) {
        (
            4 * shape.slots + DESCRIPTOR + 4 * shape.chunk + 4,
            4 * shape.slots + 4 * shape.host_rows * vocab,
        )
    }

    #[derive(Clone, Copy, Debug)]
    struct FakeSlot {
        live: bool,
        mode: Option<Mode>,
        /// The last token fed, and how many were.
        last: u32,
        pos: u32,
        /// The prompt's tokens so far, folded, and how many.
        acc: u32,
        prefilled: usize,
        cleared: bool,
        /// Released, its filling step still to come.
        queued: bool,
    }

    impl Default for FakeSlot {
        fn default() -> Self {
            Self {
                live: false,
                mode: None,
                last: 0,
                pos: 0,
                acc: 0,
                prefilled: 0,
                cleared: true,
                queued: false,
            }
        }
    }

    /// The word a slot picks next: a function of everything it was fed.
    fn next(last: u32, pos: u32, vocab: usize) -> u32 {
        last.wrapping_mul(7)
            .wrapping_add(pos.wrapping_mul(3))
            .wrapping_add(1)
            % vocab as u32
    }

    /// x0ne Core's batched engine on the host: one step of one shape, a word
    /// per slot and a row per slot out of every step, the bytes it moves
    /// counted, and a refusal for any input that is not of the shape.
    struct Fake {
        shape: BatchShape,
        vocab: usize,
        index: u64,
        slots: Vec<FakeSlot>,
        words: Vec<u32>,
        rows: Vec<f32>,
        seen: Arc<Mutex<Vec<Seen>>>,
        /// A slot a release does not clear.
        stuck: Option<usize>,
        /// A slot whose words are [`FAILED_WORD`] while its request lives,
        /// until its release: a `Next` on it is refused, as Core does.
        failed: Option<usize>,
        /// Released slots, in the order of their releases, each with the
        /// first step that may fill it: one is filled per step, as Core does.
        queue: std::collections::VecDeque<(usize, u64)>,
        /// Steps a released slot waits before it may be filled, beyond
        /// Core's queue: below the slot count, as Core's wait is.
        fill_lag: u64,
        /// The thread's own work before step `.0` made `.1` longer, once:
        /// it asks the kind of that step then.
        nap: Option<(u64, Duration)>,
        napped: Cell<bool>,
        /// The preparation of step `.0` takes `.1` longer, once.
        prepare_nap: Option<(u64, Duration)>,
        prepare_napped: bool,
        /// A caller whose thread the steps wait for, while a slot holds a
        /// request: each runs once that thread sleeps, or is over.
        follows: Option<Arc<Followed>>,
        /// A caller that joins the batch second: with one request in, no step
        /// runs until this one's is sent too: until the relay holds it, or,
        /// with no relay, until its thread sleeps, on its answer.
        second: Option<Arc<Followed>>,
        /// What the sessions send, on its way to the step thread: a step
        /// passes it on as it runs, for the drain of the next one.
        relay: Option<Relay>,
        /// How many requests the relay is to hold before it passes on what it
        /// has: one drain then takes them all.
        joins: usize,
        /// The step prepared and not yet launched.
        pending: Option<Pending>,
        /// What step `.0` does instead of running.
        fault: Option<(u64, Fault)>,
        /// How many times `scrub_all` ran.
        scrubs: Arc<std::sync::atomic::AtomicUsize>,
    }

    /// How a step goes wrong.
    #[derive(Clone, Copy)]
    enum Fault {
        Panic,
        /// An error whose text is this.
        Fail(&'static str),
        /// The step's preparation panics.
        PreparePanic,
        /// The step's preparation fails, its error's text this.
        PrepareFail(&'static str),
    }

    /// Where the sessions' messages come from, and the step thread's channel.
    type Relay = (Receiver<In>, Sender<In>);

    /// A caller whose thread the fake's steps follow ([`Fake::follows`]).
    #[derive(Default)]
    struct Followed {
        /// The relay, until the fake's next step takes it.
        relay: Mutex<Option<Relay>>,
        /// The kernel's account of its thread, `/proc/<pid>/task/<tid>/stat`,
        /// once that thread runs.
        stat: std::sync::OnceLock<std::path::PathBuf>,
        /// Its sink has said that it is gone.
        left: std::sync::atomic::AtomicBool,
        /// Its request has returned.
        over: std::sync::atomic::AtomicBool,
        /// The most requests the relay passed on at once: one drain took them.
        together: std::sync::atomic::AtomicUsize,
    }

    impl Followed {
        /// Puts the fake between the sessions of `model` and its step thread.
        fn relays(&self, model: &mut CoreBatchModel) {
            let (to, from) = std::sync::mpsc::channel();
            let steps = std::mem::replace(&mut model.to, to);
            *self.relay.lock().unwrap() = Some((from, steps));
        }

        /// The thread that calls this is the one to follow.
        fn begins(&self) {
            // `/proc/thread-self` names the thread as `<pid>/task/<tid>`.
            let task = std::fs::read_link("/proc/thread-self").unwrap();
            let stat = std::path::Path::new("/proc").join(task).join("stat");
            self.stat.set(stat).unwrap();
        }

        /// Whether its thread sleeps, all it can do with the steps so far
        /// done. One that waits for a CPU does not (its state is `R`), nor
        /// one a message woke, from before the send returns: load is no sleep.
        fn sleeps(&self) -> bool {
            let stat = self.stat.get().map(std::fs::read_to_string);
            // `<tid> (<name>) <state> ...`: a name may hold a parenthesis.
            stat.and_then(Result::ok).is_some_and(|s| {
                s.rsplit_once(") ")
                    .is_some_and(|(_, after)| after.starts_with('S'))
            })
        }
    }

    /// A step as its preparation copied it, for its launch.
    struct Pending {
        ops: Vec<SlotOp>,
        chunk: Option<(usize, usize, Vec<u32>, bool, Mode)>,
        tokens: usize,
        empties: usize,
        releases: u64,
        prepared: Instant,
    }

    impl Fake {
        fn new(shape: BatchShape, vocab: usize, seen: Arc<Mutex<Vec<Seen>>>) -> Self {
            Self {
                shape,
                vocab,
                index: 0,
                slots: vec![FakeSlot::default(); shape.slots],
                words: vec![DUMMY_WORD; shape.slots],
                rows: vec![0.0; shape.host_rows * vocab],
                seen,
                stuck: None,
                failed: None,
                queue: std::collections::VecDeque::new(),
                fill_lag: 0,
                nap: None,
                napped: Cell::new(false),
                prepare_nap: None,
                prepare_napped: false,
                follows: None,
                second: None,
                relay: None,
                joins: 0,
                pending: None,
                fault: None,
                scrubs: Arc::default(),
            }
        }

        /// The kind of step `index`.
        fn kind_of(&self, index: u64) -> StepKind {
            if index.is_multiple_of(self.shape.cadence as u64) {
                StepKind::Prefill
            } else {
                StepKind::Decode
            }
        }
    }

    impl BatchStep for Fake {
        fn shape(&self) -> BatchShape {
            self.shape
        }
        fn next_kind(&self) -> StepKind {
            if let Some((at, nap)) = self.nap {
                if at == self.index && !self.napped.replace(true) {
                    std::thread::sleep(nap);
                }
            }
            self.kind_of(self.index)
        }
        fn prepare(&mut self, input: &StepIn<'_>) -> anyhow::Result<()> {
            self.pending = None;
            match self.fault {
                Some((at, Fault::PreparePanic)) if at == self.index => {
                    panic!("the preparation of step {at} panicked")
                }
                Some((at, Fault::PrepareFail(text))) if at == self.index => anyhow::bail!("{text}"),
                _ => {}
            }
            if let Some((at, nap)) = self.prepare_nap {
                if at == self.index && !self.prepare_napped {
                    self.prepare_napped = true;
                    std::thread::sleep(nap);
                }
            }
            self.pending = Some(Pending {
                ops: input.ops.to_vec(),
                chunk: input
                    .chunk
                    .as_ref()
                    .map(|c| (c.slot, c.offset, c.tokens.to_vec(), c.last, c.mode)),
                tokens: input.tokens,
                empties: input.empties,
                releases: input.releases,
                prepared: Instant::now(),
            });
            Ok(())
        }
        fn launch(&mut self, at: LaunchIn) -> anyhow::Result<StepOut<'_>> {
            let Some(p) = self.pending.take() else {
                anyhow::bail!("no prepared step");
            };
            self.follow();
            let chunk = p
                .chunk
                .as_ref()
                .map(|(slot, offset, tokens, last, mode)| ChunkIn {
                    slot: *slot,
                    offset: *offset,
                    tokens,
                    last: *last,
                    mode: *mode,
                });
            let input = StepIn {
                ops: &p.ops,
                chunk,
                tokens: p.tokens,
                empties: p.empties,
                releases: p.releases,
            };
            self.run(&input, at.on, p.prepared)
        }
        fn slot_free(&self, slot: usize) -> bool {
            let s = self.slots[slot];
            !s.live && s.cleared
        }
        fn scrub_all(&mut self) -> anyhow::Result<()> {
            self.scrubs
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.slots.fill(FakeSlot::default());
            self.queue.clear();
            self.pending = None;
            if let Some((_, Fault::Fail(text) | Fault::PrepareFail(text))) = self.fault {
                anyhow::bail!("{text}");
            }
            Ok(())
        }
    }

    impl Fake {
        /// Waits for the second caller, if one is to join, once a slot holds
        /// the first; for the caller it follows, if any; for the requests one
        /// drain is to take, if any; then passes on all that the sessions have
        /// sent by then: the next drain takes that, and nothing sent later.
        fn follow(&mut self) {
            if self.slots.iter().any(|s| !s.cleared) {
                match self.second.take() {
                    Some(_) if self.follows.is_some() => self.joins = 1,
                    Some(second) => wait_for(
                        "the second caller, asleep or over",
                        || second.sleeps(),
                        || second.over.load(Ordering::SeqCst),
                    ),
                    None => {}
                }
            }
            let Some(caller) = self.follows.as_ref() else {
                return;
            };
            if self.slots.iter().any(|s| !s.cleared) {
                wait_for(
                    "the caller the steps follow, asleep or over",
                    || caller.sleeps(),
                    || caller.over.load(Ordering::SeqCst),
                );
            }
            if let Some(relay) = caller.relay.lock().unwrap().take() {
                self.relay = Some(relay);
            }
            let Some((from, to)) = &self.relay else {
                return;
            };
            let due = std::mem::take(&mut self.joins);
            let (held, closed) = (RefCell::new(Vec::new()), Cell::new(false));
            wait_for(
                "the requests one drain is to take, sent",
                || {
                    let mut held = held.borrow_mut();
                    loop {
                        match from.try_recv() {
                            Ok(message) => held.push(message),
                            Err(end) => {
                                closed.set(end == TryRecvError::Disconnected);
                                break;
                            }
                        }
                    }
                    let joins = held.iter().filter(|m| matches!(m, In::Join { .. }));
                    joins.count() >= due
                },
                || closed.get(),
            );
            let held = held.into_inner();
            let joins = held.iter().filter(|m| matches!(m, In::Join { .. }));
            caller.together.fetch_max(joins.count(), Ordering::SeqCst);
            for message in held {
                let _ = to.send(message);
            }
            // The model is gone: the step thread's channel closes with it.
            if closed.get() {
                self.relay = None;
            }
        }

        /// The step `launch` runs, as its preparation copied it, on the
        /// boundary `on`, its preparation ended at `prepared`.
        fn run(
            &mut self,
            input: &StepIn<'_>,
            on: u64,
            prepared: Instant,
        ) -> anyhow::Result<StepOut<'_>> {
            let at = Instant::now();
            let holding: Vec<bool> = self.slots.iter().map(|s| !s.cleared).collect();
            let follows = self.follows.as_ref();
            let left = follows.is_some_and(|c| c.left.load(Ordering::SeqCst));
            match self.fault {
                Some((at, Fault::Panic)) if at == self.index => panic!("step {at} panicked"),
                Some((at, Fault::Fail(text))) if at == self.index => anyhow::bail!("{text}"),
                _ => {}
            }
            let kind = self.kind_of(self.index);
            let (s_n, v) = (self.shape.slots, self.vocab);
            anyhow::ensure!(
                input.ops.len() == s_n,
                "{} ops for {s_n} slots",
                input.ops.len()
            );
            if let Some(c) = &input.chunk {
                anyhow::ensure!(kind == StepKind::Prefill, "a chunk on a decode step");
                anyhow::ensure!(
                    !c.tokens.is_empty() && c.tokens.len() <= self.shape.chunk,
                    "a chunk of {} tokens",
                    c.tokens.len()
                );
                let slot = &self.slots[c.slot];
                anyhow::ensure!(!slot.live, "a chunk for a live slot");
                anyhow::ensure!(c.offset == slot.prefilled, "chunk at {}", c.offset);
                anyhow::ensure!(input.ops[c.slot] == SlotOp::Idle, "a prefilling slot's op");
            }
            let stuck = self.stuck;
            let failed = self.failed;
            for (s, op) in input.ops.iter().enumerate() {
                let slot = &mut self.slots[s];
                match *op {
                    SlotOp::Idle => anyhow::ensure!(!slot.live, "slot {s}: live and idle"),
                    SlotOp::Hold => anyhow::ensure!(slot.live, "slot {s}: held, not live"),
                    SlotOp::Next { host_token } => {
                        anyhow::ensure!(slot.live, "slot {s}: fed, not live");
                        anyhow::ensure!(
                            !(slot.live && failed == Some(s)),
                            "slot {s} failed (its last row had no finite maximum): release it"
                        );
                        slot.last = match (slot.mode, host_token) {
                            (Some(Mode::Device), None) => next(slot.last, slot.pos, v),
                            (Some(Mode::Host), Some(t)) => t,
                            _ => anyhow::bail!("slot {s}: a token not of its mode"),
                        };
                        slot.pos += 1;
                    }
                    SlotOp::Release => {
                        anyhow::ensure!(!slot.queued, "slot {s} is already released");
                        anyhow::ensure!(
                            slot.live || slot.prefilled > 0,
                            "Release of free slot {s}"
                        );
                        if slot.live && failed == Some(s) {
                            self.failed = None;
                        }
                        *slot = FakeSlot {
                            cleared: false,
                            queued: true,
                            ..FakeSlot::default()
                        };
                        self.queue.push_back((s, self.index + self.fill_lag));
                    }
                }
            }
            // The filling step of the first slot released, once it may be.
            if self.queue.front().is_some_and(|&(_, at)| at <= self.index) {
                if let Some((t, _)) = self.queue.pop_front() {
                    self.slots[t] = FakeSlot {
                        cleared: stuck != Some(t),
                        ..FakeSlot::default()
                    };
                }
            }
            if let Some(c) = &input.chunk {
                let slot = &mut self.slots[c.slot];
                slot.cleared = false;
                for &t in c.tokens {
                    slot.acc = slot.acc.wrapping_mul(31).wrapping_add(t + 1);
                }
                slot.prefilled += c.tokens.len();
                if c.last {
                    slot.live = true;
                    slot.mode = Some(c.mode);
                    slot.last = slot.acc % v as u32;
                    slot.pos = slot.prefilled as u32;
                }
            }
            for s in 0..s_n {
                let slot = self.slots[s];
                let row = &mut self.rows[s * v..(s + 1) * v];
                row.fill(0.0);
                self.words[s] = DUMMY_WORD;
                if slot.live && self.failed == Some(s) {
                    self.words[s] = FAILED_WORD;
                } else if slot.live {
                    let w = next(slot.last, slot.pos, v);
                    self.words[s] = w;
                    if slot.mode == Some(Mode::Host) {
                        row[w as usize] = 10.0;
                    }
                }
            }
            self.seen.lock().unwrap().push(Seen {
                at,
                holding,
                prepared,
                on,
                tokens: input.tokens,
                empties: input.empties,
                releases: input.releases,
                left,
                kind,
                ops: input.ops.to_vec(),
                chunk: input
                    .chunk
                    .as_ref()
                    .map(|c| (c.slot, c.offset, c.tokens.to_vec(), c.last, c.mode)),
                bytes_in: 4 * input.ops.len() + DESCRIPTOR + 4 * self.shape.chunk + 4,
                bytes_out: 4 * self.words.len() + 4 * self.rows.len(),
            });
            self.index += 1;
            Ok(StepOut {
                kind,
                index: self.index - 1,
                words: &self.words,
                rows: &self.rows,
            })
        }
    }

    const VOCAB: usize = 16;

    /// Four rows a chunk, a prefill step every other step, a class of 64.
    fn shape(slots: usize) -> BatchShape {
        BatchShape {
            slots,
            class: 64,
            chunk: 4,
            cadence: 2,
            host_rows: slots,
        }
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// How long one of the tests' own waits ([`wait_for`]) goes on for an
    /// event that does not come. Past it, the wait writes what it waited
    /// for straight to the process's stderr, which the test harness does
    /// not hold back, and ends the test binary, its other tests with it. A
    /// panic would not do: `std::thread::scope` keeps it until every thread
    /// of the scope has ended, and a request waiting in the model
    /// (`SlotSession::recv`) for a step thread that stopped never does. Such
    /// a wait has no end of its own: it ends here only when one of the
    /// tests' waits stalls with it. A test here takes a few seconds at most.
    const STALLED: Duration = Duration::from_secs(30);

    /// Waits until `event`, or until `over`: the thread or the request it
    /// waits on has finished. Never on a guess of how late the OS wakes a
    /// thread. Past [`STALLED`] it ends the test binary, naming `what` it
    /// waited for: it never returns without `event` or `over`.
    fn wait_for(what: &str, event: impl Fn() -> bool, over: impl Fn() -> bool) {
        let since = Instant::now();
        while !event() && !over() {
            if since.elapsed() >= STALLED {
                stalled(what);
            }
            std::thread::yield_now();
        }
    }

    /// Ends the test binary on a stalled wait: the message written to the
    /// process's stderr itself (the harness captures what `eprintln!`
    /// writes, until the test ends), then an exit with a test's failure
    /// status. An exit, not an abort: an abort would leave a core dump
    /// behind on every stall.
    fn stalled(what: &str) -> ! {
        use std::io::Write;
        let me = std::thread::current();
        let test = me.name().unwrap_or("a thread of the tests");
        let _ = writeln!(
            std::io::stderr(),
            "{test}: {what}: still not there after {STALLED:?}; the test binary ends here"
        );
        std::process::exit(101)
    }

    /// Raises its flag when dropped: the end of the thread that holds it,
    /// by a return or a panic.
    struct Raise<'a>(&'a std::sync::atomic::AtomicBool);

    impl Drop for Raise<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    /// A model over a fake engine, and what the engine saw.
    struct Rig {
        model: CoreBatchModel,
        seen: Arc<Mutex<Vec<Seen>>>,
        windows: Windows,
    }

    /// Where the steps' grid starts, its period (the decode window), and
    /// the boundaries a step of each kind takes.
    #[derive(Clone, Copy)]
    struct Grid {
        origin: Instant,
        windows: Windows,
    }

    impl Grid {
        /// The window step `s` started in, counted from the origin, and how
        /// long after that window's start: the clock's reading, not the
        /// boundary the thread put the step on (`Seen::on`).
        fn of(&self, s: &Seen) -> (u128, Duration) {
            let since = s.at - self.origin;
            let w = self.windows.decode.as_nanos();
            let late = since.as_nanos() % w;
            (
                since.as_nanos() / w,
                Duration::from_nanos(u64::try_from(late).unwrap()),
            )
        }

        /// Where boundary `k` is.
        fn boundary(&self, k: u64) -> Instant {
            self.origin + self.windows.decode * u32::try_from(k).unwrap()
        }

        /// The boundaries a step of `kind` takes.
        fn spans(&self, kind: StepKind) -> u64 {
            spans(self.windows, kind)
        }
    }

    impl Rig {
        fn new(shape: BatchShape, window: Duration) -> Self {
            Self::with(
                shape,
                window,
                VOCAB,
                crate::stepped::tests::tokenizer(VOCAB),
                None,
            )
        }

        fn with(
            shape: BatchShape,
            window: Duration,
            vocab: usize,
            tokenizer: tokenizers::Tokenizer,
            stuck: Option<usize>,
        ) -> Self {
            Self::faking(shape, window, vocab, tokenizer, |fake| fake.stuck = stuck)
        }

        /// A rig whose fake `set` changes before it starts.
        fn faking(
            shape: BatchShape,
            window: Duration,
            vocab: usize,
            tokenizer: tokenizers::Tokenizer,
            set: impl FnOnce(&mut Fake),
        ) -> Self {
            Self::windowed(shape, Windows::same(window), vocab, tokenizer, set)
        }

        /// A rig of `windows`, whose fake `set` changes before it starts.
        fn windowed(
            shape: BatchShape,
            windows: Windows,
            vocab: usize,
            tokenizer: tokenizers::Tokenizer,
            set: impl FnOnce(&mut Fake),
        ) -> Self {
            let seen = Arc::new(Mutex::new(Vec::new()));
            let mut fake = Fake::new(shape, vocab, seen.clone());
            set(&mut fake);
            let model = CoreBatchModel::over(
                Box::new(fake),
                windows,
                tokenizer,
                vec![],
                "d".repeat(64),
                "cuda:0".into(),
            )
            .unwrap();
            Self {
                model,
                seen,
                windows,
            }
        }

        /// The grid the steps keep to.
        fn grid(&self) -> Grid {
            Grid {
                origin: self.model.origin,
                windows: self.windows,
            }
        }

        /// Whether the step thread has ended.
        fn ended(&self) -> bool {
            self.model.steps.as_ref().is_none_or(|t| t.is_finished())
        }

        /// The steps, once the step thread has ended.
        fn steps(self) -> Vec<Seen> {
            drop(self.model);
            Arc::try_unwrap(self.seen).unwrap().into_inner().unwrap()
        }

        /// The steps, and the boundaries the thread counted as passed with
        /// no step, both read once it has ended: a step it had begun is
        /// counted too.
        fn finish(self) -> (Vec<Seen>, u64) {
            let counted = self.model.overruns.clone();
            let steps = self.steps();
            (steps, counted.load(Ordering::Relaxed))
        }
    }

    /// Six, three and five words.
    fn prompt(i: usize) -> crate::prompt::Prompt {
        ["t1 t2 t3 t4 t5 t6", "t7 t8 t9", "t10 t11 t12 t13 t14"][i].into()
    }

    fn sampled(seed: u64, max_tokens: usize) -> GenerationParams {
        GenerationParams {
            sampling: Some(Sampling {
                temperature: 1.0,
                top_p: 1.0,
                seed,
            }),
            ..GenerationParams::greedy(max_tokens)
        }
    }

    /// The mode of each request, in the order their prompts were prefilled.
    fn modes(steps: &[Seen]) -> Vec<Mode> {
        steps
            .iter()
            .filter_map(|s| s.chunk.as_ref().filter(|c| c.3).map(|c| c.4))
            .collect()
    }

    /// The step the prompt of the first request in `mode` ended in.
    fn prefilled(steps: &[Seen], mode: Mode) -> Option<usize> {
        steps
            .iter()
            .position(|s| s.chunk.as_ref().is_some_and(|c| c.3 && c.4 == mode))
    }

    /// The slot a request in `mode` was prefilled into, first of them.
    fn slot_of(steps: &[Seen], mode: Mode) -> usize {
        steps
            .iter()
            .find_map(|s| s.chunk.as_ref().filter(|c| c.3 && c.4 == mode).map(|c| c.0))
            .unwrap()
    }

    /// Every step of `steps` moves what its shape says, an op per slot,
    /// follows a drain that found its channel empty once, starts no earlier
    /// than the boundary of `grid` the thread put it on, a boundary no
    /// earlier than the step before's and those its kind takes
    /// (`Grid::spans`), and starts in a later window than the step before,
    /// the first in window 1 or later: two steps never share a window. That
    /// holds however late the OS wakes the thread: a late wake only delays a
    /// step, and the next one goes on a boundary after the instant the step
    /// before began. Every boundary with no step, past those the step before
    /// took, is one the thread counted as passed: `overruns`, read once it
    /// ended, is the sum of those gaps, a count with no clock.
    /// How long after its boundary a step starts is not bounded here; the
    /// thread's own choice of boundary is checked with no clock
    /// (`a_step_goes_on_its_boundary_or_after_the_work_that_overran_it`).
    fn fixed(
        name: &str,
        steps: &[Seen],
        shape: BatchShape,
        vocab: usize,
        grid: Grid,
        overruns: u64,
    ) {
        let (bytes_in, bytes_out) = moved(shape, vocab);
        for (i, s) in steps.iter().enumerate() {
            assert_eq!(s.ops.len(), shape.slots, "{name}: step {i}");
            assert_eq!(
                (s.bytes_in, s.bytes_out),
                (bytes_in, bytes_out),
                "{name}: step {i}"
            );
            let prefill = i % shape.cadence == 0;
            assert_eq!(s.kind == StepKind::Prefill, prefill, "{name}: step {i}");
            assert_eq!(s.empties, 1, "{name}: step {i}: its drain looked again");
        }
        // The boundary each step goes on unless the work before it overran.
        let (mut last, mut due, mut passed) = (0, 1, 0);
        for (i, s) in steps.iter().enumerate() {
            assert!(
                s.on >= due,
                "{name}: step {i} put on boundary {}, before {due}",
                s.on
            );
            assert!(
                s.at >= grid.boundary(s.on),
                "{name}: step {i} began before its boundary {}",
                s.on
            );
            let (k, _) = grid.of(s);
            assert!(k > last, "{name}: step {i} in window {k}, after {last}");
            passed += s.on - due;
            (last, due) = (k, s.on + grid.spans(s.kind));
        }
        assert_eq!(
            overruns, passed,
            "{name}: a boundary with no step that the thread did not count"
        );
    }

    /// Once every request is answered, three more steps, the step thread
    /// still running, and none of them holds a slot: with no slot live, the
    /// steps go on. A failure, here or in its wait, is a thread whose steps
    /// stop, or that ends, once it served its requests: whether a step comes
    /// would tell whether a slot is live.
    fn steps_go_on(name: &str, rig: &Rig) {
        let count = || rig.seen.lock().unwrap().len();
        let n = count();
        wait_for(
            &format!("{name}: three steps after the last answer"),
            || count() >= n + 3,
            || rig.ended(),
        );
        assert!(
            !rig.ended(),
            "{name}: the step thread ended while its model lives"
        );
        for (i, s) in rig.seen.lock().unwrap().iter().enumerate().skip(n) {
            assert!(
                s.chunk.is_none() && s.ops.iter().all(|op| *op == SlotOp::Idle),
                "{name}: step {i}, after the last answer, held a slot"
            );
        }
    }

    impl CoreBatchModel {
        /// A request of the tests' one client (`client(0)`): the requests of a
        /// test share the batch, as one client's do. A request with no key
        /// shares a step with none (`generate_streaming`).
        fn client_generate_with(
            &self,
            prompt: &Prompt,
            params: &GenerationParams,
        ) -> anyhow::Result<Completion> {
            self.client_generate_streaming(prompt, params, &mut NoSink)
        }

        /// [`Self::client_generate_with`] into `sink`.
        fn client_generate_streaming(
            &self,
            prompt: &Prompt,
            params: &GenerationParams,
            sink: &mut dyn TokenSink,
        ) -> anyhow::Result<Completion> {
            self.generate_turn_as(client(0), prompt, params, None, sink)
        }
    }

    /// The key of client `k` in the tests.
    fn client(k: usize) -> BatchKey {
        BatchKey::Client([u8::try_from(k).unwrap() + 1; 32])
    }

    /// Leaves after `after` reads of `alive`: a caller gone mid-answer;
    /// `None` stays to the end.
    struct Leaves {
        after: Option<usize>,
        reads: Cell<usize>,
    }

    impl TokenSink for Leaves {
        fn started(&mut self) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
        fn delta(&mut self, _: &str) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
        fn alive(&self) -> bool {
            let n = self.reads.get();
            self.reads.set(n + 1);
            self.after.is_none_or(|a| n < a)
        }
    }

    /// [`Leaves`], and says in the flag when it has left.
    struct Tells<'a>(Leaves, &'a std::sync::atomic::AtomicBool);

    impl TokenSink for Tells<'_> {
        fn started(&mut self) -> ControlFlow<()> {
            self.0.started()
        }
        fn delta(&mut self, piece: &str) -> ControlFlow<()> {
            self.0.delta(piece)
        }
        fn alive(&self) -> bool {
            let alive = self.0.alive();
            if !alive {
                self.1.store(true, Ordering::SeqCst);
            }
            alive
        }
    }

    /// Who each step served, as the engine saw the steps: a slot holds the
    /// request whose first chunk (offset 0) it took, from that step until the
    /// engine filled it again (`Seen::holding`). For each step, the requests
    /// of the slots holding at its start and of its chunk; and each request's
    /// first step. `first` maps a prompt's first chunk to its request.
    fn served(
        steps: &[Seen],
        first: &std::collections::HashMap<Vec<u32>, usize>,
    ) -> (Vec<Vec<usize>>, Vec<Option<usize>>) {
        let slots = steps.first().map_or(0, |s| s.holding.len());
        let mut occupant: Vec<Option<usize>> = vec![None; slots];
        let mut began = vec![None; first.len()];
        let mut per_step = Vec::new();
        for (i, s) in steps.iter().enumerate() {
            let mut here = Vec::new();
            for (slot, holds) in s.holding.iter().enumerate() {
                if !holds {
                    occupant[slot] = None;
                } else if let Some(r) = occupant[slot] {
                    here.push(r);
                }
            }
            if let Some((slot, 0, tokens, _, _)) = &s.chunk {
                let r = *first
                    .get(tokens)
                    .unwrap_or_else(|| panic!("step {i}: a first chunk of no request: {tokens:?}"));
                occupant[*slot] = Some(r);
                began[r].get_or_insert(i);
                here.push(r);
            }
            per_step.push(here);
        }
        (per_step, began)
    }

    /// One request of a drawn schedule.
    #[derive(Clone, Debug)]
    struct Drawn {
        key: usize,
        words: Vec<usize>,
        max_tokens: usize,
        /// When it is sent, in host windows from the start.
        at: u32,
        /// After how many reads of `alive` its caller leaves.
        leaves: Option<usize>,
    }

    /// A schedule of 4 to 10 requests over `keys` keys: distinct prompts of 2
    /// to 7 words whose first chunks differ, budgets of 1 to 6 tokens, sends
    /// within 40 windows, one in four callers leaving mid-answer.
    fn draw(rng: &mut crate::prop_kit_tests::Rng, keys: usize, chunk: usize) -> Vec<Drawn> {
        let n = rng.between(4, 10);
        let mut seen_first: Vec<Vec<usize>> = Vec::new();
        let mut out = Vec::new();
        while out.len() < n {
            let len = rng.between(2, 7);
            let words: Vec<usize> = (0..len).map(|_| rng.between(1, VOCAB - 1)).collect();
            let head = words[..len.min(chunk)].to_vec();
            if seen_first.contains(&head) {
                continue;
            }
            seen_first.push(head);
            let max_tokens = rng.between(1, 6);
            out.push(Drawn {
                key: rng.below(keys),
                words,
                max_tokens,
                at: u32::try_from(rng.below(41)).unwrap(),
                leaves: rng.chance(1, 4).then(|| rng.below(max_tokens + 1)),
            });
        }
        out
    }

    /// How the caller of a request of a flood ends.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Ends {
        /// It reads its answer to the end.
        Stays,
        /// It leaves after so many reads of `alive`: a caller who cancels.
        Leaves(usize),
        /// It is gone so many windows after its send, whatever it read by
        /// then, in the line or mid-answer: a reader that stopped, cut by
        /// the relay at the end of its write stall, whose connection to
        /// the TD the relay then closes.
        Cut(u32),
    }

    /// Gone at an instant of the clock ([`Ends::Cut`]): from then on it
    /// takes no text and is not alive.
    struct CutAt(Instant);

    impl CutAt {
        fn takes(&self) -> ControlFlow<()> {
            if self.alive() {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        }
    }

    impl TokenSink for CutAt {
        fn started(&mut self) -> ControlFlow<()> {
            self.takes()
        }
        fn delta(&mut self, _: &str) -> ControlFlow<()> {
            self.takes()
        }
        fn alive(&self) -> bool {
            Instant::now() < self.0
        }
    }

    /// Floods: 2 or 3 bursts, 15 to 30 windows apart, each of two to four
    /// times as many requests as `slots`, all sent in one window; prompts
    /// and budgets as [`draw`]'s; a quarter of the callers leave after some
    /// reads, a quarter are cut within 60 windows of their send.
    fn draw_floods(
        rng: &mut crate::prop_kit_tests::Rng,
        keys: usize,
        slots: usize,
        chunk: usize,
    ) -> Vec<(Drawn, Ends)> {
        let mut seen_first: Vec<Vec<usize>> = Vec::new();
        let mut out = Vec::new();
        let mut at = 0u32;
        for _ in 0..rng.between(2, 3) {
            let burst = out.len() + rng.between(slots * 2, slots * 4);
            while out.len() < burst {
                let len = rng.between(2, 7);
                let words: Vec<usize> = (0..len).map(|_| rng.between(1, VOCAB - 1)).collect();
                let head = words[..len.min(chunk)].to_vec();
                if seen_first.contains(&head) {
                    continue;
                }
                seen_first.push(head);
                let max_tokens = rng.between(1, 6);
                let ends = if rng.chance(1, 4) {
                    Ends::Leaves(rng.below(max_tokens + 1))
                } else if rng.chance(1, 3) {
                    Ends::Cut(u32::try_from(rng.below(61)).unwrap())
                } else {
                    Ends::Stays
                };
                let drawn = Drawn {
                    key: rng.below(keys),
                    words,
                    max_tokens,
                    at,
                    leaves: None,
                };
                out.push((drawn, ends));
            }
            at += u32::try_from(rng.between(15, 30)).unwrap();
        }
        out
    }

    /// The answer to `prompt(1)` of `budget` tokens by itself, through the
    /// tests' stall guard too: a release never answered fails the test rather
    /// than hangs it.
    fn neighbour_alone(window: Duration, budget: usize) -> (String, u32) {
        let rig = Rig::new(shape(2), window);
        let done = std::sync::atomic::AtomicBool::new(false);
        let c = std::thread::scope(|scope| {
            let run = scope.spawn(|| {
                let _raise = Raise(&done);
                rig.model
                    .generate_turn_as(
                        client(0),
                        &prompt(1),
                        &GenerationParams::greedy(budget),
                        None,
                        &mut NoSink,
                    )
                    .unwrap()
            });
            wait_for(
                "the neighbour's answer alone, its release included",
                || done.load(Ordering::SeqCst),
                || rig.ended(),
            );
            run.join().unwrap()
        });
        (c.text.clone(), c.completion_tokens)
    }

    /// Who of a caller who leaves and its neighbour is in the batch first, and
    /// so in slot 0, the other in slot 1.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum First {
        Neighbour,
        Leaver,
        /// Neither: one drain takes both requests, in the order they came.
        Both,
    }

    /// Run `run` of the two tests of a caller who leaves, and all they assert
    /// of the slot and of the neighbour's answer, `alone` the one it gets by
    /// itself. The steps follow the leaving caller's thread if `follow`; else
    /// they go on as the served engine's do, whatever that thread does, but
    /// for one wait, for the second caller's thread to sleep, on its answer. A
    /// thread asleep before it sent its request is seen by what is asserted of
    /// its prompt, read right after the first one's: where the first is read
    /// in one chunk, the leaving caller second; in two, a step or two late is
    /// in time. [`First::Both`] needs `follow`: the relay holds what the
    /// callers send.
    fn left_beside_a_neighbour(
        run: usize,
        window: Duration,
        budget: usize,
        alone: &(String, u32),
        first: First,
        follow: bool,
    ) {
        let caller = Arc::new(Followed::default());
        let neighbour = Arc::new(Followed::default());
        let tokenizer = crate::stepped::tests::tokenizer(VOCAB);
        let follows = follow.then(|| caller.clone());
        let second = match first {
            First::Neighbour => Some(caller.clone()),
            First::Leaver => Some(neighbour.clone()),
            First::Both => None,
        };
        assert!(follow || second.is_some(), "no relay to hold two joins in");
        let mut rig = Rig::faking(shape(2), window, VOCAB, tokenizer.clone(), |fake| {
            fake.follows = follows;
            fake.joins = if second.is_none() { 2 } else { 0 };
            fake.second = second;
        });
        if follow {
            caller.relays(&mut rig.model);
        }
        let first_of = |i: usize| {
            let ids = crate::prompt::encode(&tokenizer, &prompt(i)).unwrap();
            ids[..ids.len().min(shape(2).chunk)].to_vec()
        };
        let chunks = [first_of(0), first_of(1)];
        let ((left, reads), stayed) = std::thread::scope(|scope| {
            let (r, caller, neighbour) = (&rig, &*caller, &*neighbour);
            let staying = move || {
                let _raise = Raise(&neighbour.over);
                neighbour.begins();
                r.model
                    .generate_turn_as(
                        client(0),
                        &prompt(1),
                        &GenerationParams::greedy(budget),
                        None,
                        &mut NoSink,
                    )
                    .unwrap()
            };
            let leaving = move || {
                let _raise = Raise(&caller.over);
                let leaves = Leaves {
                    after: Some(3),
                    reads: Cell::new(0),
                };
                let mut sink = Tells(leaves, &caller.left);
                caller.begins();
                let answer = r.model.generate_turn_as(
                    client(0),
                    &prompt(0),
                    &GenerationParams::greedy(40),
                    None,
                    &mut sink,
                );
                (answer, sink.0.reads.get())
            };
            let is_in = |who: &Followed, first: &[u32]| {
                wait_for(
                    "the first caller's first chunk",
                    || {
                        let seen = r.seen.lock().unwrap();
                        seen.iter()
                            .filter_map(|st| st.chunk.as_ref())
                            .any(|c| c.1 == 0 && c.2 == first)
                    },
                    || who.over.load(Ordering::SeqCst) || r.ended(),
                );
            };
            let (leaving, staying) = match first {
                First::Neighbour => {
                    let staying = scope.spawn(staying);
                    is_in(neighbour, &chunks[1]);
                    (scope.spawn(leaving), staying)
                }
                First::Leaver => {
                    let leaving = scope.spawn(leaving);
                    is_in(caller, &chunks[0]);
                    (leaving, scope.spawn(staying))
                }
                First::Both => (scope.spawn(leaving), scope.spawn(staying)),
            };
            wait_for(
                "both answers, the leaving one's release included",
                || caller.over.load(Ordering::SeqCst) && neighbour.over.load(Ordering::SeqCst),
                || r.ended(),
            );
            (leaving.join().unwrap(), staying.join().unwrap())
        });
        assert!(
            left.unwrap_err().downcast_ref::<Cancelled>().is_some(),
            "the leaving request ends cancelled"
        );
        assert_eq!(
            &(stayed.text.clone(), stayed.completion_tokens),
            alone,
            "run {run}, {first:?} first: the neighbour's answer"
        );
        steps_go_on("leave", &rig);
        let steps = rig.steps();
        let (began, slot) = steps
            .iter()
            .enumerate()
            .find_map(|(i, st)| {
                st.chunk
                    .as_ref()
                    .filter(|c| c.1 == 0 && c.2 == chunks[0])
                    .map(|c| (i, c.0))
            })
            .expect("the leaving request's first chunk");
        let requests = [(chunks[0].clone(), 0), (chunks[1].clone(), 1)];
        let requests = requests.into_iter().collect();
        let (per_step, firsts) = served(&steps, &requests);
        let stayer = firsts[1].expect("the neighbour's first chunk");
        let leaver_first = began < stayer;
        if first == First::Both {
            let together = caller.together.load(Ordering::SeqCst);
            assert_eq!(together, 2, "run {run}: one drain is to take both requests");
        } else {
            assert_eq!(leaver_first, first == First::Leaver, "run {run}: the order");
        }
        assert_eq!(
            slot,
            usize::from(!leaver_first),
            "run {run}, {first:?} first: the leaving request's slot"
        );
        // One prompt after the other, a chunk every `cadence` steps, none lost
        // between the two: the second request was in the line by then.
        let read = |i: usize| crate::prompt::encode(&tokenizer, &prompt(i)).unwrap().len();
        let of_first = read(usize::from(!leaver_first)).div_ceil(shape(2).chunk);
        assert_eq!(
            began.abs_diff(stayer),
            of_first * shape(2).cadence,
            "run {run}, {first:?} first: the second prompt is not read right after the first"
        );
        // From its first chunk on.
        let released = steps[began..]
            .iter()
            .position(|st| st.ops[slot] == SlotOp::Release)
            .map(|i| began + i)
            .expect("the leaving request's slot is released");
        // The caller stopped at the read that said so, and each release is
        // acted on by the very step that took it.
        assert_eq!(reads, 3 + 1, "the caller read on after it had left");
        for (i, st) in steps.iter().enumerate() {
            for (s, op) in st.ops.iter().enumerate() {
                assert_eq!(
                    *op == SlotOp::Release,
                    st.releases >> s & 1 == 1,
                    "step {i}, slot {s}: released at another step than the one that took it"
                );
            }
        }
        assert!(
            steps[released + 1..]
                .iter()
                .all(|st| !matches!(st.ops[slot], SlotOp::Next { .. })),
            "a released slot fed again"
        );
        assert!(steps.last().unwrap().holding.iter().all(|h| !h));
        let fed = steps[began..released]
            .iter()
            .filter(|st| matches!(st.ops[slot], SlotOp::Next { .. }))
            .count();
        assert!(
            fed <= 3 + 3,
            "run {run}: {fed} tokens fed to a caller who left after 3 reads"
        );
        // The first step to run with the caller gone had its ops before it left:
        // it feeds the slot once more. The release, sent before that step ran,
        // is in the next one's drain: one token after the departure, never two.
        if follow {
            let parted = steps
                .iter()
                .position(|st| st.left)
                .expect("a step after the caller left");
            assert!(
                released <= parted + 1,
                "run {run}: gone by step {parted}, its slot released at step {released}"
            );
        }
        assert!(
            per_step[released].contains(&1),
            "run {run}: the neighbour was over before the release"
        );
    }

    /// Panics on its second piece of text: a caller's thread that dies
    /// mid-answer.
    struct PanicsOnSecond(usize);

    impl TokenSink for PanicsOnSecond {
        fn started(&mut self) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
        fn delta(&mut self, _: &str) -> ControlFlow<()> {
            self.0 += 1;
            assert!(self.0 < 2, "the caller's thread dies on its second piece");
            ControlFlow::Continue(())
        }
    }

    /// A request whose thread panics mid-answer gives its slot back as it
    /// unwinds (`SlotSession`'s drop sends its release), so the next client
    /// is served: client 0's request panics in a batch of one slot, then
    /// client 1's request is answered. A failure is a slot held for ever by
    /// a request that died, and every other client waiting behind it.
    #[test]
    fn a_request_that_panics_gives_its_slot_back() {
        let rig = Rig::new(shape(1), ms(2));
        let died = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            rig.model.generate_turn_as(
                client(0),
                &prompt(0),
                &GenerationParams::greedy(20),
                None,
                &mut PanicsOnSecond(0),
            )
        }));
        assert!(died.is_err(), "the caller's thread panicked");
        let done = std::sync::atomic::AtomicBool::new(false);
        let answer = std::thread::scope(|scope| {
            let run = scope.spawn(|| {
                let _raise = Raise(&done);
                rig.model
                    .generate_turn_as(
                        client(1),
                        &prompt(1),
                        &GenerationParams::greedy(4),
                        None,
                        &mut NoSink,
                    )
                    .unwrap()
            });
            wait_for(
                "client 1's answer after client 0's request died",
                || done.load(Ordering::SeqCst),
                || rig.ended(),
            );
            run.join().unwrap()
        });
        assert_eq!(answer.completion_tokens, 4);
    }

    /// SECURITY: every step moves the same bytes, an op per slot, and runs
    /// a host window after the one before, whatever the requests' modes:
    /// three on the device, three by the host, or both; and with no slot
    /// live, before the first request and after the last answer, the steps
    /// go on and hold no slot. Each request reaches the engine in its mode.
    /// A failure is a step whose transfer or time tells the host how many
    /// slots are live or how their tokens are picked, steps that stop once
    /// no slot is live among them.
    #[test]
    fn exchange_fixed_whatever_modes() {
        let window = ms(10);
        let s = shape(4);
        let host = |seed| Some(sampled(seed, 8));
        let workloads: [(&str, [Option<GenerationParams>; 3], [Mode; 3]); 3] = [
            ("device", [None, None, None], [Mode::Device; 3]),
            ("host", [host(1), host(2), host(3)], [Mode::Host; 3]),
            (
                "both",
                [None, host(2), None],
                [Mode::Device, Mode::Host, Mode::Device],
            ),
        ];
        for (name, asks, wanted) in workloads {
            let rig = Rig::new(s, window);
            let grid = rig.grid();
            // Three steps with no slot live, before any request.
            wait_for(
                &format!("{name}: three steps before any request"),
                || rig.seen.lock().unwrap().len() >= 3,
                || rig.ended(),
            );
            let idle = rig.seen.lock().unwrap().len();
            assert!(idle >= 3, "{name}: {idle} steps while no slot was live");
            std::thread::scope(|scope| {
                for (i, ask) in asks.iter().enumerate() {
                    let model = &rig.model;
                    scope.spawn(move || {
                        let params = ask.clone().unwrap_or_else(|| GenerationParams::greedy(8));
                        let c = model.client_generate_with(&prompt(i), &params).unwrap();
                        assert_eq!(c.completion_tokens, 8, "{name}: {i}");
                    });
                }
            });
            steps_go_on(name, &rig);
            let (steps, overruns) = rig.finish();
            fixed(name, &steps, s, VOCAB, grid, overruns);
            for (i, s) in steps[..idle].iter().enumerate() {
                assert!(
                    s.chunk.is_none() && s.ops.iter().all(|op| *op == SlotOp::Idle),
                    "{name}: step {i}, before any request, held a slot"
                );
            }
            let mut got = modes(&steps);
            let mut wanted = wanted.to_vec();
            got.sort_by_key(|m| *m == Mode::Host);
            wanted.sort_by_key(|m| *m == Mode::Host);
            assert_eq!(got, wanted, "{name}");
        }
    }

    /// The steps the host holds its token back for, once its neighbour on
    /// the device is live.
    const HELD: usize = 8;

    /// A sink that holds the host's token back on its call `at` (0-based) to
    /// `alive`, `holding` raised, until [`HELD`] steps after the one a device
    /// prompt ended in, the step thread's end, or the neighbour's (`gone`):
    /// the host's sampler late for one token. `held`: how many steps there
    /// were when it began holding, and when it let go.
    struct Holder<'a> {
        at: usize,
        calls: Cell<usize>,
        rig: &'a Rig,
        holding: &'a std::sync::atomic::AtomicBool,
        gone: &'a std::sync::atomic::AtomicBool,
        held: Cell<Option<(usize, usize)>>,
    }

    impl TokenSink for Holder<'_> {
        fn started(&mut self) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
        fn delta(&mut self, _: &str) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
        fn alive(&self) -> bool {
            let n = self.calls.get();
            self.calls.set(n + 1);
            if n == self.at {
                let count = || self.rig.seen.lock().unwrap().len();
                let from = count();
                self.holding.store(true, Ordering::SeqCst);
                let after = || {
                    let seen = self.rig.seen.lock().unwrap();
                    prefilled(&seen, Mode::Device).is_some_and(|j| seen.len() > j + HELD)
                };
                wait_for("the neighbour's steps while held", after, || {
                    self.rig.ended() || self.gone.load(Ordering::SeqCst)
                });
                self.held.set(Some((from, count())));
            }
            true
        }
    }

    /// The model's code as written: this file before its tests, comments and
    /// strings in, with its last newline.
    fn model_source() -> String {
        let source = ::core::include_str!("core_batch.rs");
        source[..source.find("\n#[cfg(test)]\nmod tests").unwrap()].to_string() + "\n"
    }

    /// The model's code: this file before its tests, its comments left out.
    /// It cuts each line at its first `//`, which only a comment that begins
    /// its line may hold in the step thread's code (checked below).
    fn model_code() -> String {
        let source = model_source();
        let lines: Vec<&str> = source
            .lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect();
        lines.join("\n") + "\n"
    }

    /// Whether `c` can be part of a name.
    fn word(c: char) -> bool {
        c.is_ascii_alphanumeric() || c == '_'
    }

    /// The top-level function `name` of `code`, declared `fn name(` at the
    /// start of a line.
    fn code_of(code: &str, name: &str) -> Option<String> {
        let body = &code[code.find(&format!("\nfn {name}("))? + 1..];
        Some(body[..body.find("\n}\n")?].to_string())
    }

    /// Every name `code` declares with `fn` or `macro_rules!`, whatever
    /// comes before it (visibility, qualifiers, indentation) or after it.
    fn declared(code: &str) -> Vec<String> {
        let name =
            |rest: &str| -> String { rest.trim_start().chars().take_while(|&c| word(c)).collect() };
        let fns = code
            .match_indices("fn ")
            .filter(|&(at, _)| code[..at].ends_with(char::is_whitespace))
            .map(|(at, _)| name(&code[at + 3..]));
        let macros = code.split("macro_rules!").skip(1).map(&name);
        fns.chain(macros).collect()
    }

    /// The names `code` calls: each word right before a `(`, a `!` (a
    /// macro) or a `::<` (a call that names its types).
    fn calls(code: &str) -> Vec<String> {
        let marks = code.match_indices(['(', '!']).map(|(at, _)| at);
        marks
            .chain(code.match_indices("::<").map(|(at, _)| at))
            .filter_map(|at| {
                let start = code[..at]
                    .char_indices()
                    .rev()
                    .find(|&(_, c)| !word(c))
                    .map_or(0, |(i, c)| i + c.len_utf8());
                (start < at).then(|| code[start..at].to_string())
            })
            .collect()
    }

    /// What follows each place `code` names `w` on its own, not as the last
    /// part of a path (`usize::from`).
    fn naming(code: &str, w: &str) -> Vec<Option<char>> {
        code.match_indices(w)
            .filter_map(|(at, _)| {
                let before = code[..at].chars().next_back();
                let after = code[at + w.len()..].chars().next();
                let own = !before.is_some_and(|c| word(c) || c == ':') && !after.is_some_and(word);
                own.then_some(after)
            })
            .collect()
    }

    /// How many times `code` names `w` on its own (`naming`).
    fn named(code: &str, w: &str) -> usize {
        naming(code, w).len()
    }

    /// What the step thread's boundaries are made of, in `run_steps`: the
    /// grid (`origin`, `window`, the decode window of `windows`), the share
    /// of a window for the thread's own work (`work`), the boundary it steps
    /// on next (`k`), when it drains (`at`), the boundary its step goes on
    /// (`on`), the step's kind as the engine tells it (`kind`) and the
    /// boundaries that kind takes (`span`).
    const GRID: [&str; 9] = [
        "k", "at", "on", "origin", "window", "work", "windows", "kind", "span",
    ];

    /// The grid's own functions: what they compute is the boundary itself,
    /// so the test lists them whole, line for line, whatever names they use.
    const GRID_FNS: [&str; 5] = [
        "boundary",
        "boundary_after",
        "step_boundary",
        "sleep_until",
        "spans",
    ];

    /// What declares a name: an item or an import. Inside the step thread's
    /// code, one could take the name of the grid or of a function the test
    /// reads, and the lines that call it would run other code.
    const ITEMS: [&str; 13] = [
        "fn",
        "use",
        "const",
        "static",
        "struct",
        "enum",
        "union",
        "trait",
        "impl",
        "type",
        "mod",
        "macro_rules",
        "extern",
    ];

    /// What a failure of `the_step_thread_waits_for_its_grid_alone` asks.
    const REVIEW: &str =
        "a change to the step thread's waits or grid: review it, then update this test";

    /// The engine's own calls, through its trait: code of no function here.
    const ENGINE: [&str; 5] = ["shape", "slot_free", "next_kind", "prepare", "launch"];

    /// SECURITY: the step thread waits for nothing but its grid, and puts
    /// each step on the boundary that grid gives. Its code in this file
    /// (`run_steps` and every function here it calls, but `sleep_until`, the
    /// grid's own wait) polls its channel in one place, under its one name;
    /// reads the clock once, in the line that puts a step on its boundary;
    /// sleeps only until its two points of the grid; and holds none of the
    /// waits named here. What its boundaries are made of (`GRID`) and the
    /// grid's own functions (`GRID_FNS`) are named in the lines listed here
    /// and in no other line: nothing else binds, sets, shadows, calls or
    /// reads them, in whatever form. The grid's own functions are listed
    /// whole. No function the test reads holds an item or an import
    /// (`ITEMS`: a nested `fn`, a `use`, a `const`, a `static`, a
    /// `macro_rules!` and the like), and each is named only where it is
    /// called: a name these lines call is the function read here, not a
    /// local one that takes its name. A function or macro of this file that
    /// it calls and the test cannot read (a method, a generic, one declared
    /// `pub`) fails it; the engine's calls through its trait alone are let
    /// through. Its checks read that code with comments left out, each line
    /// cut at its `//`, so a `//` after code (a string's too) or a `/*`
    /// there fails it. A failure is a step whose time a session sets by a
    /// wait that polls nothing, which the count of empty looks before each
    /// step (`fixed`) does not see, or a boundary moved by what the slots
    /// hold. These checks state what the code must do, and do not see: code
    /// in another file (the engine's, a library's, one this file imports at
    /// its top, what another file's macro declares), a second definition of
    /// a function read here, a function of this file handed on by its name
    /// rather than called, a wait spelled in a way not named here, or work
    /// that takes longer when a host token is late. Any change to this file,
    /// what they read or not, in whatever spelling, fails
    /// `the_step_thread_runs_the_code_reviewed`. A conforming change to the
    /// code they read fails them too: review what the change does to the step
    /// thread's waits and grid, then update this test.
    #[test]
    fn the_step_thread_waits_for_its_grid_alone() {
        let source = model_source();
        let code = model_code();
        let declared = declared(&code);
        let (mut todo, mut read) = (vec!["run_steps".to_string()], Vec::new());
        let (mut walked, mut grid, mut sleeps) = (String::new(), Vec::new(), Vec::new());
        while let Some(name) = todo.pop() {
            if read.contains(&name) {
                continue;
            }
            let Some(body) = code_of(&code, &name) else {
                assert!(
                    !declared.contains(&name) || ENGINE.contains(&name.as_str()),
                    "{name}: code of this file the test cannot read; {REVIEW}"
                );
                continue;
            };
            // The comments left out above are whole lines: a `//` after code
            // (in a string too) or a `/*` could hide code from these checks.
            for l in code_of(&source, &name).unwrap_or_default().lines() {
                let after_code = l.contains("//") && !l.trim_start().starts_with("//");
                assert!(
                    !after_code && !l.contains("/*"),
                    "{name}: a comment after code, or /*: {l}; {REVIEW}"
                );
            }
            // The grid's own wait: its sleep and its clock read are its own,
            // and the list of the grid's lines holds it whole.
            let own_wait = name == "sleep_until";
            for wait in [
                "sleep(",
                "yield_now",
                "spin_loop",
                "park",
                "recv_",
                "try_iter(",
                "elapsed(",
                "SystemTime",
                "Condvar",
                "Barrier",
                ".wait(",
                ".wait_",
                ".lock(",
                ".join(",
            ] {
                assert!(own_wait || !body.contains(wait), "{name}: {wait}; {REVIEW}");
            }
            // Its one item is itself: it declares and imports nothing that
            // could take a name its lines call or read.
            for item in ITEMS {
                assert_eq!(
                    named(&body, item),
                    usize::from(item == "fn"),
                    "{name}: {item}; {REVIEW}"
                );
            }
            let whole = GRID_FNS.contains(&name.as_str());
            for l in body.lines().map(str::trim) {
                if (whole && !l.is_empty()) || GRID.iter().chain(&GRID_FNS).any(|g| named(l, g) > 0)
                {
                    grid.push(format!("{name}: {l}"));
                }
                if !own_wait && l.contains("sleep_until(") {
                    sleeps.push(l.to_string());
                }
            }
            if !own_wait {
                todo.extend(calls(&body));
                walked.push_str(&body);
                walked.push('\n');
            }
            read.push(name);
        }
        assert!(read.contains(&"dispatch".to_string()), "{read:?}");
        for name in ENGINE {
            assert_eq!(
                walked.matches(&format!("{name}(")).count(),
                walked.matches(&format!("engine.{name}(")).count(),
                "{name}: called on another than the engine; {REVIEW}"
            );
        }
        // The channel: polled once, and named nowhere else.
        assert_eq!(
            walked.matches("recv(").count(),
            1,
            "a second poll; {REVIEW}"
        );
        assert!(walked.contains("let next = from.try_recv();"), "{REVIEW}");
        assert_eq!(
            named(&walked, "from"),
            2,
            "the channel used again; {REVIEW}"
        );
        assert_eq!(
            walked.matches("Receiver").count(),
            1,
            "a channel handed on; {REVIEW}"
        );
        // The clock: read once, in the boundary's line below.
        assert_eq!(
            walked.matches("now(").count(),
            1,
            "a second clock read; {REVIEW}"
        );
        assert_eq!(
            walked.matches("Instant::").count(),
            1,
            "the clock; {REVIEW}"
        );
        assert_eq!(
            grid,
            [
                "run_steps: windows: Windows,",
                "run_steps: origin: Instant,",
                "run_steps: let window = windows.decode;",
                "run_steps: let work = window / WORK_SHARE;",
                "run_steps: let mut k: u64 = 1;",
                "run_steps: let at = boundary(origin, window, k);",
                "run_steps: sleep_until(at.checked_sub(work).unwrap_or(at));",
                "run_steps: if let Some(at) = waiting.iter().position(|l| l.id == id) {",
                "run_steps: if let Some(lane) = waiting.remove(at) {",
                "run_steps: let kind = engine.next_kind();",
                "run_steps: let span = spans(windows, kind);",
                "run_steps: let chunk = match (kind, prefill.front()) {",
                "run_steps: let (on, passed) = step_boundary(origin, window, k, Instant::now());",
                "run_steps: sleep_until(boundary(origin, window, on));",
                "run_steps: k = on.saturating_add(span);",
                "run_steps: on,",
                "boundary: fn boundary(origin: Instant, window: Duration, k: u64) -> Instant {",
                "boundary: let ns = window.as_nanos().saturating_mul(u128::from(k));",
                "boundary: origin + Duration::from_nanos(u64::try_from(ns).unwrap_or(u64::MAX))",
                "sleep_until: fn sleep_until(at: Instant) {",
                "sleep_until: let now = Instant::now();",
                "sleep_until: if at > now {",
                "sleep_until: std::thread::sleep(at - now);",
                "sleep_until: }",
                "step_boundary: fn step_boundary(origin: Instant, window: Duration, k: u64, ready: Instant) -> (u64, u64) {",
                "step_boundary: if ready <= boundary(origin, window, k) {",
                "step_boundary: return (k, 0);",
                "step_boundary: }",
                "step_boundary: let on = boundary_after(origin, window, ready);",
                "step_boundary: (on, on.saturating_sub(k))",
                "boundary_after: fn boundary_after(origin: Instant, window: Duration, at: Instant) -> u64 {",
                "boundary_after: let w = window.as_nanos().max(1);",
                "boundary_after: let after = at.saturating_duration_since(origin).as_nanos();",
                "boundary_after: u64::try_from(after.div_ceil(w)).unwrap_or(u64::MAX)",
                "spans: fn spans(windows: Windows, kind: StepKind) -> u64 {",
                "spans: match kind {",
                "spans: StepKind::Decode => 1,",
                "spans: StepKind::Prefill => windows.prefill_spans,",
                "spans: }",
            ],
            "the boundaries: {REVIEW}"
        );
        assert_eq!(
            sleeps,
            [
                "sleep_until(at.checked_sub(work).unwrap_or(at));",
                "sleep_until(boundary(origin, window, on));"
            ],
            "the sleeps: {REVIEW}"
        );
        // Each function read here is named only to be called: no binding,
        // closure or pattern takes its name, so each call runs the code read.
        for name in &read {
            assert!(
                naming(&walked, name)
                    .iter()
                    .all(|&after| after == Some('(')),
                "{name}: named but not called; {REVIEW}"
            );
        }
    }

    /// The sha256 of this whole file as written, when the step thread's waits
    /// and grid were last reviewed: the model's code (its functions, impls,
    /// attributes, imports and items) and these tests, comments and strings
    /// in, this hash itself written as 64 zeros.
    const REVIEWED: &str = "3dcee3ca18e42085c4157366d021d01e629694e39b55ec6a8d030b1f4b70c14c";

    /// What a failure of `the_step_thread_runs_the_code_reviewed` asks.
    const RE_REVIEW: &str = "core_batch.rs changed: re-review the step thread's waits and \
        grid with a second reviewer, then update REVIEWED to the hash on the left";

    /// SECURITY: the step thread runs the code whose waits and grid were
    /// reviewed. This whole file, read as written, has the sha256 in
    /// `REVIEWED`: not only the functions the step thread calls, but what it
    /// reaches another way (a trait's method handed on by name, a `Drop`, an
    /// attribute, an import, a constant, code after this module), and these
    /// tests. Any change to it fails this, in whatever spelling, whether or
    /// not `the_step_thread_waits_for_its_grid_alone` sees it. The file read
    /// is the one built: this test is built from a file named
    /// `core_batch.rs` (not another one a `#[path]` names), and reads the
    /// file of that name next to it, itself. Each macro it calls is named by
    /// its path, so no macro of this file stands in for one. It reads no
    /// clock.
    #[test]
    fn the_step_thread_runs_the_code_reviewed() {
        let built = ::core::file!();
        ::core::assert!(
            ::std::path::Path::new(built).ends_with("core_batch.rs"),
            "{RE_REVIEW}; this test is built from {built}"
        );
        let source = ::core::include_str!("core_batch.rs");
        ::core::assert_eq!(source.matches(REVIEWED).count(), 1, "{RE_REVIEW}");
        let written = source.replacen(REVIEWED, &"0".repeat(64), 1);
        let sha = crate::ccel::hex(&Sha256::digest(written.as_bytes()));
        ::core::assert_eq!(sha, REVIEWED, "{RE_REVIEW}");
    }

    /// SECURITY: the host's sampler late on its third token, held back
    /// until its neighbour on the device has joined and had eight steps
    /// since: the host's slot holds in every step while it waits, the
    /// neighbour gets a word in each of those eight, and every host token is
    /// fed at the step whose drain took it, the late one too. The answer is
    /// the one it gets on time, bit for bit. The drain before each step
    /// finds its channel empty once, and goes on: it never looks again for
    /// the late token. A failure is a step that waits for the host, a hold
    /// that changes what the slot computes, or a token fed at another step
    /// than the one that took it.
    #[test]
    fn host_overrun_is_a_hold() {
        let window = ms(20);
        let s = shape(2);
        let calm = Rig::new(s, window);
        let want = calm
            .model
            .client_generate_streaming(&prompt(0), &sampled(9, 8), &mut NoSink)
            .unwrap();
        drop(calm);
        let rig = Rig::new(s, window);
        let holding = std::sync::atomic::AtomicBool::new(false);
        let done = std::sync::atomic::AtomicBool::new(false);
        let gone = std::sync::atomic::AtomicBool::new(false);
        let mut late = Holder {
            at: 2,
            calls: Cell::new(0),
            rig: &rig,
            holding: &holding,
            gone: &gone,
            held: Cell::new(None),
        };
        let got = std::thread::scope(|scope| {
            let (model, holding, done, gone) = (&rig.model, &holding, &done, &gone);
            // The neighbour joins once the host holds its token back.
            let neighbour = scope.spawn(move || {
                let _gone = Raise(gone);
                wait_for(
                    "the host holding its token back",
                    || holding.load(Ordering::SeqCst),
                    || done.load(Ordering::SeqCst),
                );
                model
                    .client_generate_with(&prompt(1), &GenerationParams::greedy(48))
                    .unwrap()
            });
            let got = {
                let _done = Raise(done);
                model.client_generate_streaming(&prompt(0), &sampled(9, 8), &mut late)
            };
            neighbour.join().unwrap();
            got.unwrap()
        });
        assert_eq!(got, want, "a hold changed the answer");
        let (from, to) = late.held.get().expect("the host's token was never held");
        steps_go_on("overrun", &rig);
        let grid = rig.grid();
        let (steps, overruns) = rig.finish();
        fixed("overrun", &steps, s, VOCAB, grid, overruns);
        let (host, device) = (slot_of(&steps, Mode::Host), slot_of(&steps, Mode::Device));
        let joined = prefilled(&steps, Mode::Device).unwrap();
        assert!(
            to > joined + HELD,
            "{} steps after the neighbour joined, while the host held its token",
            to.saturating_sub(joined + 1)
        );
        for (i, s) in steps.iter().enumerate().take(to).skip(from) {
            assert_eq!(s.ops[host], SlotOp::Hold, "step {i}: the host fed");
            // Its first eight steps: live by their count, however late the
            // test reads `to`, its budget being 48.
            if i > joined && i <= joined + HELD {
                assert_eq!(
                    s.ops[device],
                    SlotOp::Next { host_token: None },
                    "step {i}: the neighbour waited"
                );
            }
        }
        // Each host token fed at the step whose drain took it: the late one
        // too, however late it came.
        for (i, s) in steps.iter().enumerate() {
            let fed = matches!(
                s.ops[host],
                SlotOp::Next {
                    host_token: Some(_)
                }
            );
            assert_eq!(fed, s.tokens == 1, "step {i}: {} tokens taken", s.tokens);
        }
        assert!(
            steps[to..].iter().any(|s| s.tokens == 1),
            "the late token was never taken"
        );
    }

    /// SECURITY: where a step goes follows the thread's own work alone,
    /// with no clock. Work that ends before the step's boundary, or on it,
    /// keeps the step there. Work that overruns it puts the step on the
    /// first boundary after the work, and every boundary passed with no
    /// step is counted. A step the OS woke late is not an overrun: the work
    /// for the next one, ended before its boundary, keeps it there, nothing
    /// counted. A failure is a step between two boundaries, a boundary
    /// passed and not counted, or a late wake that moves the grid.
    #[test]
    fn a_step_goes_on_its_boundary_or_after_the_work_that_overran_it() {
        let origin = Instant::now();
        let w = ms(100);
        let at = |k| boundary(origin, w, k);
        let ns = Duration::from_nanos;
        assert_eq!(step_boundary(origin, w, 3, at(2) + w * 3 / 4), (3, 0));
        assert_eq!(step_boundary(origin, w, 3, at(3)), (3, 0));
        assert_eq!(step_boundary(origin, w, 3, at(3) + ns(1)), (4, 1));
        assert_eq!(step_boundary(origin, w, 3, at(3) + w / 4), (4, 1));
        assert_eq!(step_boundary(origin, w, 3, at(4)), (4, 1));
        assert_eq!(step_boundary(origin, w, 3, at(4) + ns(1)), (5, 2));
        assert_eq!(step_boundary(origin, w, 3, at(6) + w / 2), (7, 4));
        // Step 3 began three quarters of a window late; the work for step 4
        // after it ends before boundary 4.
        let woke = at(3) + w * 3 / 4;
        assert_eq!(step_boundary(origin, w, 4, woke + w / 8), (4, 0));
    }

    /// SECURITY: each step takes its kind's window, with no clock. With a
    /// decode window of 16 ms and a prefill window of 32 ms, a prefill step
    /// takes two boundaries of the grid and a decode step one: a prefill,
    /// three decodes and the next prefill, their work ended before their
    /// boundaries, go on boundaries 1, 3, 4, 5 and 6, that is 16, 48, 64, 80
    /// and 96 ms after the origin, a cycle of four steps in 80 ms. One window
    /// for both kinds takes one boundary a step. Refused: a decode window of
    /// no time, a prefill window shorter than a decode window or not a whole
    /// number of them. A failure is a step on a boundary its kinds' windows
    /// do not give, or windows accepted that put a step between two
    /// boundaries of the grid.
    #[test]
    fn each_step_takes_its_kinds_window() {
        let origin = Instant::now();
        let windows = Windows::by_kind(ms(16), ms(32)).unwrap();
        let w = windows.decode;
        let (d, p) = (StepKind::Decode, StepKind::Prefill);
        let (mut k, mut on) = (1, Vec::new());
        for kind in [p, d, d, d, p] {
            // The thread's work, ended before the step's boundary.
            let ready = boundary(origin, w, k).checked_sub(w / WORK_SHARE).unwrap();
            let (at, passed) = step_boundary(origin, w, k, ready);
            assert_eq!(passed, 0, "{kind:?} on {at}");
            on.push(at);
            k = at + spans(windows, kind);
        }
        assert_eq!(on, [1, 3, 4, 5, 6]);
        let times: Vec<Duration> = on
            .iter()
            .map(|&k| boundary(origin, w, k) - origin)
            .collect();
        assert_eq!(times, [ms(16), ms(48), ms(64), ms(80), ms(96)]);
        assert_eq!(
            (windows.decode(), windows.prefill(), windows.prefill_spans()),
            (ms(16), ms(32), 2)
        );
        let same = Windows::same(ms(18));
        assert_eq!((spans(same, p), spans(same, d)), (1, 1));
        assert_eq!(Windows::by_kind(ms(18), ms(18)).unwrap(), same);
        for (decode, prefill) in [
            (ms(0), ms(32)),
            (ms(16), ms(0)),
            (ms(16), ms(8)),
            (ms(16), ms(24)),
            // More decode windows than prefill() can give back: the window
            // it reports would not be the one the grid keeps.
            (Duration::from_nanos(1), Duration::from_secs(5)),
        ] {
            assert!(
                Windows::by_kind(decode, prefill).is_err(),
                "{decode:?} {prefill:?}"
            );
        }
        let most = Duration::from_nanos(u64::from(u32::MAX));
        let widest = Windows::by_kind(Duration::from_nanos(1), most).unwrap();
        assert_eq!(widest.prefill(), most);
    }

    /// SECURITY: an overrun in either kind of step puts the step on the
    /// first boundary of the same grid at or after the work, never between
    /// two, and counts the boundaries passed; the step after it takes its
    /// own kind's window from there. Decode window 16 ms, prefill window
    /// 32 ms, with no clock: a prefill on boundary 1 takes 1 and 2, so the
    /// decode after it is due on 3; its work ends 1 ns past 3: on 4, one
    /// passed. A prefill due on 7 whose work ends half a decode window past
    /// 8: on 9, two passed, and the decode after it due on 11. A failure is
    /// a step between two boundaries, a boundary passed and not counted, or
    /// a prefill whose overrun shortens its window.
    #[test]
    fn an_overrun_in_either_kind_goes_on_the_grid() {
        let origin = Instant::now();
        let windows = Windows::by_kind(ms(16), ms(32)).unwrap();
        let w = windows.decode;
        let at = |k| boundary(origin, w, k);
        let (d, p) = (StepKind::Decode, StepKind::Prefill);
        // A decode after a prefill on 1, its work late.
        let due = 1 + spans(windows, p);
        assert_eq!(due, 3);
        let (on, passed) = step_boundary(origin, w, due, at(3) + Duration::from_nanos(1));
        assert_eq!((on, passed), (4, 1));
        assert_eq!(on + spans(windows, d), 5);
        // A prefill due on 7, its work late.
        let (on, passed) = step_boundary(origin, w, 7, at(8) + w / 2);
        assert_eq!((on, passed), (9, 2));
        assert_eq!(on + spans(windows, p), 11);
        // On time, either kind stays on its boundary.
        assert_eq!(step_boundary(origin, w, 7, at(7)), (7, 0));
    }

    /// SECURITY: on a fake engine, a decode window of 20 ms, a prefill
    /// window of 40 ms and a prefill step every four, the steps keep to the
    /// grid of their kinds while a request is served, and work that overruns
    /// in either kind moves its step, counted: the thread's work before step
    /// 8 (a prefill) and the preparation of step 13 (a decode) are each made
    /// a window and a half longer, once. Checked through the boundary the
    /// thread put each step on (`fixed`), and so however late the OS wakes
    /// it: no step before its boundary nor before the boundaries the step
    /// before took, every other boundary counted; steps 8 and 13 after
    /// theirs. A failure is a step that does not wait out the window of the
    /// one before, an overrun that did not move its step, or a boundary
    /// passed and not counted.
    #[test]
    fn steps_keep_to_the_grid_of_their_kinds() {
        let windows = Windows::by_kind(ms(20), ms(40)).unwrap();
        let s = BatchShape {
            cadence: 4,
            ..shape(2)
        };
        let rig = Rig::windowed(
            s,
            windows,
            VOCAB,
            crate::stepped::tests::tokenizer(VOCAB),
            |fake| {
                fake.nap = Some((8, ms(30)));
                fake.prepare_nap = Some((13, ms(30)));
            },
        );
        rig.model
            .client_generate_with(&prompt(0), &GenerationParams::greedy(4))
            .unwrap();
        wait_for(
            "step 16",
            || rig.seen.lock().unwrap().len() > 16,
            || rig.ended(),
        );
        let grid = rig.grid();
        let (steps, overruns) = rig.finish();
        assert!(steps.len() > 16, "{} steps", steps.len());
        assert!(
            steps.iter().any(|s| s.chunk.is_some()),
            "no prompt in a step"
        );
        fixed("kinds", &steps, s, VOCAB, grid, overruns);
        let due = |i: usize| steps[i - 1].on + grid.spans(steps[i - 1].kind);
        for (i, kind) in [(8, StepKind::Prefill), (13, StepKind::Decode)] {
            assert_eq!(steps[i].kind, kind, "step {i}");
            assert!(
                steps[i].on > due(i),
                "step {i} on boundary {}, due on {}",
                steps[i].on,
                due(i)
            );
        }
        assert!(overruns >= 2, "{overruns} boundaries counted");
    }

    /// SECURITY: the steps keep to one grid, a step every window, whatever
    /// the modes of the slots and the requests that join: the thread's own
    /// work between two steps (handing out a step's output, draining the
    /// sessions' messages, filling free slots, building the ops) runs before
    /// the boundary the next step starts on. Work that overruns it puts the
    /// step on the first boundary after the work, never between two, and
    /// every boundary passed is counted. Here the work before step 12 is
    /// made half a window longer, once; the device request is sent once
    /// three steps went with no slot live, and the host one once the device
    /// one's prompt is in a step. Checked through the boundary
    /// the thread put each step on, and so however late the OS wakes it:
    /// no step starts before its boundary, and each in a later window than
    /// the one before; step 12 two boundaries or more after step 11, the
    /// overrun being longer than the work's share of a window; and the
    /// count, read once the thread has ended, equal to the boundaries
    /// passed between the steps. Each drain finds its channel empty once,
    /// and once both answers are in the steps go on. The choice itself is
    /// checked with no clock
    /// (`a_step_goes_on_its_boundary_or_after_the_work_that_overran_it`).
    /// A failure is a step before its boundary, two steps in one window, a
    /// step 12 that the overrun did not move, a boundary passed and not
    /// counted, a drain that looked again, or steps that stop once no slot
    /// is live.
    #[test]
    fn steps_keep_to_the_window_grid() {
        let window = ms(100);
        let rig = Rig::faking(
            shape(2),
            window,
            VOCAB,
            crate::stepped::tests::tokenizer(VOCAB),
            |fake| fake.nap = Some((12, window / 2)),
        );
        // A grid already going: three steps with no slot live first.
        wait_for(
            "three steps before any request",
            || rig.seen.lock().unwrap().len() >= 3,
            || rig.ended(),
        );
        std::thread::scope(|scope| {
            let model = &rig.model;
            let device = scope.spawn(move || {
                model
                    .client_generate_with(&prompt(1), &GenerationParams::greedy(8))
                    .unwrap()
            });
            // The device request first: its prompt in a step, or its answer
            // back if the batch stopped before.
            wait_for(
                "the device prompt in a step",
                || prefilled(&rig.seen.lock().unwrap(), Mode::Device).is_some(),
                || device.is_finished(),
            );
            model
                .client_generate_with(&prompt(0), &sampled(3, 8))
                .unwrap();
            device.join().unwrap();
        });
        // Step 12 is the one whose work overran: the thread past it, or
        // ended before.
        wait_for(
            "step 12",
            || rig.seen.lock().unwrap().len() > 12,
            || rig.ended(),
        );
        steps_go_on("grid", &rig);
        let grid = rig.grid();
        let (steps, overruns) = rig.finish();
        assert!(steps.len() > 12, "{} steps", steps.len());
        assert_eq!(modes(&steps), [Mode::Device, Mode::Host]);
        let mut passed = 0;
        let (mut last, mut last_on) = (0, 0);
        for (i, s) in steps.iter().enumerate() {
            assert_eq!(s.empties, 1, "step {i}: its drain looked again");
            assert!(
                s.at >= grid.boundary(s.on),
                "step {i} began before its boundary {}",
                s.on
            );
            let (k, _) = grid.of(s);
            assert!(k > last, "step {i} in window {k}, after {last}");
            assert!(
                s.on > last_on,
                "step {i} on boundary {}, after {last_on}",
                s.on
            );
            if i == 12 {
                assert!(
                    s.on - last_on >= 2,
                    "step 12 on boundary {}, after {last_on}",
                    s.on
                );
            }
            passed += s.on - last_on - 1;
            (last, last_on) = (k, s.on);
        }
        assert!(overruns >= 1, "the overrun was not counted");
        assert_eq!(overruns, passed, "every boundary passed, counted");
    }

    /// SECURITY: the engine prepares each step (its ops and its chunk copied
    /// into its input, with no call to the device) as part of the thread's
    /// own work, before the step's boundary, and launches it on that
    /// boundary: how long the preparation takes, which may follow the chunk,
    /// is never the time between the boundary and the step's first call to
    /// the device. A preparation that overruns the boundary puts the step on
    /// the first boundary after it, counted, as any overrun of the thread's
    /// work. Here the preparation of step 6 is made half a window longer,
    /// once, and a request's prompt is prefilled. A failure is a step
    /// launched before its boundary, one prepared after it, or step 6 left
    /// on the boundary its preparation overran.
    #[test]
    fn each_step_is_prepared_before_its_boundary_and_launched_on_it() {
        let window = ms(100);
        let rig = Rig::faking(
            shape(2),
            window,
            VOCAB,
            crate::stepped::tests::tokenizer(VOCAB),
            |fake| fake.prepare_nap = Some((6, window / 2)),
        );
        rig.model
            .client_generate_with(&prompt(0), &GenerationParams::greedy(4))
            .unwrap();
        wait_for(
            "step 8",
            || rig.seen.lock().unwrap().len() > 8,
            || rig.ended(),
        );
        let grid = rig.grid();
        let (steps, overruns) = rig.finish();
        assert!(steps.len() > 8, "{} steps", steps.len());
        assert!(
            steps.iter().any(|s| s.chunk.is_some()),
            "no prompt in a step"
        );
        let mut last_on = 0;
        for (i, s) in steps.iter().enumerate() {
            assert!(
                s.prepared <= grid.boundary(s.on),
                "step {i} prepared after its boundary {}",
                s.on
            );
            assert!(
                s.at >= grid.boundary(s.on),
                "step {i} launched before its boundary {}",
                s.on
            );
            if i == 6 {
                assert!(
                    s.on - last_on >= 2,
                    "step 6 on boundary {}, after {last_on}",
                    s.on
                );
            }
            last_on = s.on;
        }
        assert!(overruns >= 1, "the overrun was not counted");
    }

    /// A `json_schema` request takes a slot in host mode: its tokens are
    /// masked and picked by the host, never by the device. A greedy request
    /// without one is picked on the device. A failure is a schema whose
    /// tokens the device would pick unmasked.
    #[test]
    fn json_schema_slot_is_host_mode() {
        let tokenizer = crate::constrain::tests::byte_level_bpe();
        let vocab = tokenizer.get_vocab_size(true);
        let rig = Rig::with(shape(2), ms(2), vocab, tokenizer, None);
        let mut schema = GenerationParams::greedy(6);
        schema.json_schema = Some(
            crate::json_schema::JsonSchema::compile(&serde_json::json!({"type": "string"}))
                .unwrap(),
        );
        rig.model
            .client_generate_with(&"say it".into(), &schema)
            .unwrap();
        rig.model
            .client_generate_with(&"say it".into(), &GenerationParams::greedy(6))
            .unwrap();
        let steps = rig.steps();
        assert_eq!(modes(&steps), [Mode::Host, Mode::Device]);
        let host = slot_of(&steps, Mode::Host);
        let fed_by_device = steps
            .iter()
            .take_while(|s| s.chunk.as_ref().is_none_or(|c| c.4 == Mode::Host));
        for s in fed_by_device {
            assert_ne!(s.ops[host], SlotOp::Next { host_token: None });
        }
    }

    /// The request whose prompt (six tokens) and `max_completion_tokens`
    /// (eleven) need more than the class (sixteen) takes its lane, is
    /// refused there, before the step thread hears of it, with a message
    /// that names the class, as a 413; one that fits exactly is served.
    /// Its neighbour's answer and every step's bytes are those of the
    /// neighbour alone, each step on a later boundary than the one before.
    /// A failure is an over-class request that takes a slot, or one whose
    /// refusal shows in the steps.
    #[test]
    fn over_class_refused_in_lane_before_any_step() {
        let window = ms(10);
        let s = BatchShape {
            class: 16,
            ..shape(2)
        };
        let alone = Rig::new(s, window);
        let want = alone
            .model
            .client_generate_with(&prompt(1), &GenerationParams::greedy(8))
            .unwrap();
        drop(alone);
        let rig = Rig::new(s, window);
        let refused = std::thread::scope(|scope| {
            let model = &rig.model;
            let neighbour = scope.spawn(move || {
                model
                    .client_generate_with(&prompt(1), &GenerationParams::greedy(8))
                    .unwrap()
            });
            let refused = model
                .client_generate_with(&prompt(0), &GenerationParams::greedy(11))
                .unwrap_err();
            assert_eq!(neighbour.join().unwrap(), want);
            refused
        });
        let over = refused.downcast_ref::<crate::backend::OverClass>().unwrap();
        assert_eq!(
            (over.prompt_tokens, over.max_tokens, over.class),
            (6, 11, 16)
        );
        let (status, message) = crate::server::generate_error(refused);
        assert_eq!(status, axum::http::StatusCode::PAYLOAD_TOO_LARGE);
        assert!(message.contains("class of 16 tokens"), "{message}");
        let before = rig.seen.lock().unwrap().len();
        rig.model
            .client_generate_with(&prompt(0), &GenerationParams::greedy(10))
            .unwrap();
        let grid = rig.grid();
        let (steps, overruns) = rig.finish();
        fixed("over class", &steps, s, VOCAB, grid, overruns);
        let neighbour = [7, 8, 9];
        let chunks: Vec<&Vec<u32>> = steps[..before]
            .iter()
            .filter_map(|s| s.chunk.as_ref().map(|c| &c.2))
            .collect();
        assert_eq!(chunks, [&neighbour.to_vec()], "the step thread heard of it");
    }

    /// SECURITY: a host token on its way to the step thread, and a word on
    /// its way back, travel in a wiped buffer: the channel holds a pointer,
    /// and the value is zeroed when its buffer drops. A failure, this test
    /// no longer compiling, is a token or a word carried by value again.
    #[test]
    fn tokens_and_words_travel_in_wiped_buffers() {
        fn value(carried: &wiped::Buf<u32>) -> Option<u32> {
            carried.first().copied()
        }
        let (to, from) = std::sync::mpsc::channel();
        to.send(In::Token {
            id: 1,
            token: wiped::buf(&[7]),
        })
        .unwrap();
        let Ok(In::Token { id, token }) = from.recv() else {
            panic!("not the token sent");
        };
        assert_eq!((id, value(&token)), (1, Some(7)));
        let (to, from) = std::sync::mpsc::channel();
        to.send(Out::Word(wiped::buf(&[9]))).unwrap();
        let Ok(Out::Word(word)) = from.recv() else {
            panic!("not the word sent");
        };
        assert_eq!(value(&word), Some(9));
    }

    /// The batched model declares what its receipts sign: the requests of one
    /// client in a step ("batched within your session"), never two clients',
    /// and the conformance suite takes it, two requests at once included. A
    /// failure is a batched model that passes as unbatched (a receipt that
    /// would sign "not batched" during a batch), or one that declares a batch
    /// across clients.
    #[test]
    fn conformance_takes_a_batch_of_one_client() {
        let rig = Rig::new(shape(2), ms(2));
        assert_eq!(rig.model.isolation(), Isolation::WITHIN_ONE_CLIENT);
        assert!(!rig.model.isolation().requests_batched_across_clients);
        let probe = crate::conformance::Probe {
            prompts: [prompt(0), prompt(1)],
            max_tokens: 4,
        };
        let digest = rig.model.model_digest_hex();
        assert_eq!(
            crate::conformance::check_model(&rig.model, &digest, &probe),
            Ok(())
        );
    }

    /// A batch of one slot whose step `fault`s at step 16, a request live
    /// in the slot and another waiting for it, sent once the live one's
    /// prompt is in a step: both answers and a later request's, and how many
    /// times the engine's slots were scrubbed.
    fn faulted(fault: Fault) -> ([anyhow::Error; 3], usize) {
        let scrubs = Arc::<std::sync::atomic::AtomicUsize>::default();
        let counted = scrubs.clone();
        let rig = Rig::faking(
            shape(1),
            ms(2),
            VOCAB,
            crate::stepped::tests::tokenizer(VOCAB),
            |fake| {
                fake.fault = Some((16, fault));
                fake.scrubs = counted;
            },
        );
        let [live, waiting] = std::thread::scope(|scope| {
            let model = &rig.model;
            let live = scope.spawn(move || {
                model
                    .client_generate_with(&prompt(1), &GenerationParams::greedy(48))
                    .unwrap_err()
            });
            // The live one holds the slot once its prompt is in a step; if
            // the batch stopped before, it has its answer.
            wait_for(
                "the live prompt in a step",
                || rig.seen.lock().unwrap().iter().any(|s| s.chunk.is_some()),
                || live.is_finished(),
            );
            let waiting = model
                .client_generate_with(&prompt(2), &GenerationParams::greedy(4))
                .unwrap_err();
            [live.join().unwrap(), waiting]
        });
        let later = rig
            .model
            .client_generate_with(&prompt(1), &GenerationParams::greedy(4))
            .unwrap_err();
        drop(rig);
        (
            [live, waiting, later],
            scrubs.load(std::sync::atomic::Ordering::SeqCst),
        )
    }

    /// SECURITY: a step that panics, in its preparation or in its launch,
    /// leaves no client's state on the engine: its slots are scrubbed on that
    /// way out of the step thread too, the request in the slot and the one
    /// waiting for it get an error, and so does every later request, the
    /// batch closed for good. A failure is a panic that leaves a slot as it
    /// was, or a session left waiting.
    #[test]
    fn a_step_that_panics_scrubs_the_slots_and_fails_every_session() {
        for fault in [Fault::Panic, Fault::PreparePanic] {
            let (failed, scrubs) = faulted(fault);
            assert!(scrubs >= 1, "the slots were not scrubbed");
            for (who, e) in ["live", "waiting", "later"].iter().zip(&failed) {
                assert_eq!(e.to_string(), STOPPED, "{who}: {e:#}");
            }
        }
    }

    /// SECURITY: a batch stopped by a step's error, in its preparation or in
    /// its launch, tells each request in it or waiting for it the one fixed
    /// text, never the error, which names another request's chunk. The TD's
    /// log, which the host reads, says that the step and the clear failed and
    /// withholds that text too. A failure is one client's answer that says
    /// why another's step failed, or the host told a request's chunk.
    #[test]
    fn a_stop_tells_every_session_the_fixed_text_only() {
        const MARKER: &str = "MARKER-of-another-request-0x5eed";
        let of = "core_batch::tests::a_stop_tells_every_session_the_fixed_text_only";
        if crate::server::tests::child_case().is_none() {
            let journal = crate::server::tests::journal_of(of, "1");
            for said in ["a step failed: ", "slots were not cleared: "] {
                let said = format!("{said}{}", crate::backend::WITHHELD);
                assert_eq!(journal.matches(&said).count(), 2, "{said}: {journal}");
            }
            assert!(!journal.contains(MARKER), "the log quotes a request");
        }
        for fault in [Fault::Fail(MARKER), Fault::PrepareFail(MARKER)] {
            let (failed, scrubs) = faulted(fault);
            assert!(scrubs >= 1, "the slots were not scrubbed");
            for (who, e) in ["live", "waiting", "later"].iter().zip(&failed) {
                let said = format!("{e:#}");
                assert!(!said.contains(MARKER), "{who}: {said}");
                assert_eq!(said, STOPPED, "{who}");
            }
        }
    }

    /// A slot the engine could not clear: the answer that released it is an
    /// error, never returned, and the batch stops, every later request
    /// refused. A failure is an answer over a slot left uncleared.
    #[test]
    fn a_slot_not_cleared_fails_its_answer_and_stops_the_batch() {
        let tokenizer = crate::stepped::tests::tokenizer(VOCAB);
        let rig = Rig::with(shape(1), ms(2), VOCAB, tokenizer, Some(0));
        let failed = rig
            .model
            .client_generate_with(&prompt(1), &GenerationParams::greedy(4))
            .unwrap_err();
        assert!(failed.to_string().contains("not cleared"), "{failed:#}");
        let later = rig
            .model
            .client_generate_with(&prompt(1), &GenerationParams::greedy(4))
            .unwrap_err();
        assert!(later.to_string().contains("stopped"), "{later:#}");
    }

    /// A released slot is free once the engine's filling step has run, which
    /// may come steps after its release: x0ne Core fills one released slot
    /// per step, in the order of the releases. The answer that released it
    /// waits for it and is given whole, the batch goes on, and the slot
    /// takes no request before then. A failure is a slot judged not cleared
    /// on the step of its release, which stops the batch, or a request let
    /// into a slot before its filling step.
    #[test]
    fn a_release_waits_for_its_filling_step() {
        let rig = Rig::faking(
            shape(2),
            ms(2),
            VOCAB,
            crate::stepped::tests::tokenizer(VOCAB),
            |fake| fake.fill_lag = 1,
        );
        for i in 0..3 {
            if let Err(e) = rig
                .model
                .client_generate_with(&prompt(i), &GenerationParams::greedy(4))
            {
                panic!("request {i}: {e:#}");
            }
        }
        assert!(!rig.ended(), "the batch stopped");
    }

    /// A slot whose row has no finite maximum ([`FAILED_WORD`]) fails its own
    /// answer, with the one fixed text [`FAILED`], and is released: the
    /// batch goes on serving the request beside it and every later one. A
    /// failure is a `Next` fed on that slot, which the engine refuses and
    /// which stops the batch for every client, or the failed word handed to
    /// the request as a token.
    #[test]
    fn a_failed_word_fails_its_answer_alone() {
        let rig = Rig::faking(
            shape(2),
            ms(2),
            VOCAB,
            crate::stepped::tests::tokenizer(VOCAB),
            |fake| fake.failed = Some(0),
        );
        let (first, beside) = std::thread::scope(|scope| {
            let model = &rig.model;
            // The first request takes slot 0, the one whose row fails.
            let first = scope.spawn(move || {
                model.client_generate_with(&prompt(1), &GenerationParams::greedy(48))
            });
            wait_for(
                "the first prompt in a step",
                || rig.seen.lock().unwrap().iter().any(|s| s.chunk.is_some()),
                || first.is_finished(),
            );
            let beside = model.client_generate_with(&prompt(2), &GenerationParams::greedy(4));
            (first.join().unwrap(), beside)
        });
        let e = first.expect_err("the failed slot's answer");
        assert_eq!(format!("{e:#}"), FAILED);
        if let Err(e) = beside {
            panic!("the request beside it: {e:#}");
        }
        let later = rig
            .model
            .client_generate_with(&prompt(1), &GenerationParams::greedy(4));
        if let Err(e) = later {
            panic!("a later request: {e:#}");
        }
        assert!(!rig.ended(), "the batch stopped");
    }

    /// The tests of this module held on the host's clock: `make ci` runs them
    /// alone, one at a time, in steps of their own (`test-timing*`,
    /// ci/inside.sh); the steps that run tests at once skip them: a host whose
    /// CPUs are all taken can fail them with nothing wrong in the code.
    mod host_clock {
        use super::*;

        /// A caller who leaves frees its slot: client 0's two requests share the
        /// batch, the first one's caller leaving after three reads of `alive`.
        /// Its slot is released (`SlotOp::Release`) by the step that takes its
        /// release, never fed again, and filled; the neighbour's answer is the one
        /// it gets alone, bit for bit, and it is computed to its end. A failure is
        /// a slot kept by a request nobody reads (the batch's slots leak, the next
        /// client never served), or a neighbour whose answer follows a
        /// cancellation.
        ///
        /// Both are in their slots before the caller leaves, the neighbour first
        /// or second: one that came after the release would be given that very
        /// slot, and its own tokens be read as the gone caller's. A step runs only once
        /// the leaving caller's thread sleeps ([`Fake::follow`]), its release sent
        /// if it has left: the bounds count steps, not time, and hold in every run
        /// whatever the load. Twenty runs, for a fault that is not in each, of
        /// each order: the slot released is the one after the neighbour's, then
        /// the one before, then either, one drain having taken both requests,
        /// the neighbour's budget not the leaving caller's.
        #[test]
        fn a_caller_who_leaves_frees_its_slot_and_changes_no_neighbour() {
            const RUNS: usize = 20;
            let window = ms(2);
            let orders = [
                (First::Neighbour, 40),
                (First::Leaver, 40),
                (First::Both, 12),
            ];
            let alone = orders.map(|(_, budget)| neighbour_alone(window, budget));
            for run in 0..RUNS {
                for ((first, budget), alone) in orders.iter().zip(&alone) {
                    left_beside_a_neighbour(run, window, *budget, alone, *first, true);
                }
            }
        }

        /// The same caller beside the same neighbour, the steps going on every
        /// 2 ms as the served engine's do, not waiting for its thread: the
        /// time that thread takes to send its release shows, whether it sleeps
        /// or computes. Six tokens fed at most. A failure is a release sent
        /// late, or a host that gives the thread no CPU meanwhile.
        #[test]
        fn a_caller_who_leaves_is_soon_released_while_the_steps_go_on() {
            const NEIGHBOUR: usize = 40;
            let window = ms(2);
            let alone = neighbour_alone(window, NEIGHBOUR);
            for first in [First::Neighbour, First::Leaver] {
                left_beside_a_neighbour(0, window, NEIGHBOUR, &alone, first, false);
            }
        }

        /// SECURITY, the rule of a batch of one client under the relay's worst
        /// days: floods of two to four times as many requests
        /// as slots sent in one window, by 1 to 3 clients, with callers who
        /// leave mid-answer and callers cut at an instant of the clock, in the
        /// line or mid-answer, as the relay cuts a reader that stopped. Over
        /// the drawn schedules, the four properties of
        /// [`admission_keeps_one_key_per_step_over_drawn_schedules`] hold: no
        /// step holds two keys; every request ends as its caller made it end,
        /// answered, or cancelled when its caller left or was cut; of two
        /// requests sent ten windows apart or more, the earlier takes its first
        /// step first; once all have ended, every slot is filled again and the
        /// steps go on. A failure prints its seed. A failure is a cut or a
        /// flood that leaves a slot taken, lets a later burst pass an earlier
        /// one, or puts two clients' requests in one step.
        #[test]
        fn admission_holds_under_floods_cuts_and_callers_who_leave() {
            let cases = 12
                * std::env::var("X0NE_PROP_DEEP")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(1);
            let window = ms(2);
            for seed in 0..cases as u64 {
                let mut rng = crate::prop_kit_tests::Rng::new(0xB2_1588_0000 + seed);
                let slots = rng.between(2, 4);
                let keys = rng.between(1, 3);
                let s = shape(slots);
                let flood = draw_floods(&mut rng, keys, slots, s.chunk);
                let tokenizer = crate::stepped::tests::tokenizer(VOCAB);
                let text = |d: &Drawn| -> String {
                    d.words
                        .iter()
                        .map(|w| format!("t{w}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                let mut first = std::collections::HashMap::new();
                for (i, (d, _)) in flood.iter().enumerate() {
                    let ids = crate::prompt::encode(&tokenizer, &text(d).as_str().into()).unwrap();
                    first.insert(ids[..ids.len().min(s.chunk)].to_vec(), i);
                }
                let rig = Rig::new(s, window);
                let t0 = Instant::now();
                let all_ended = std::sync::atomic::AtomicBool::new(false);
                let outcomes: Vec<(Instant, anyhow::Result<Completion>)> =
                    std::thread::scope(|scope| {
                        // A request that never ends would keep the scope open: named, then the
                        // test binary ends (`wait_for`). Raised on a panic too, which is then read.
                        let _ended = Raise(&all_ended);
                        scope.spawn(|| {
                            wait_for(
                                &format!("seed {seed}: every request of the flood ended"),
                                || all_ended.load(Ordering::SeqCst),
                                || false,
                            );
                        });
                        let runs: Vec<_> = flood
                            .iter()
                            .map(|(d, ends)| {
                                let (rig, prompt, ends) = (&rig, text(d), *ends);
                                scope.spawn(move || {
                                    std::thread::sleep(
                                        (t0 + window * d.at)
                                            .saturating_duration_since(Instant::now()),
                                    );
                                    let sent = Instant::now();
                                    let mut leaves = Leaves {
                                        after: match ends {
                                            Ends::Leaves(after) => Some(after),
                                            _ => None,
                                        },
                                        reads: Cell::new(0),
                                    };
                                    let mut cut = CutAt(match ends {
                                        Ends::Cut(windows) => sent + window * windows,
                                        _ => sent,
                                    });
                                    let sink: &mut dyn TokenSink = match ends {
                                        Ends::Cut(_) => &mut cut,
                                        _ => &mut leaves,
                                    };
                                    let got = rig.model.generate_turn_as(
                                        client(d.key),
                                        &prompt.as_str().into(),
                                        &GenerationParams::greedy(d.max_tokens),
                                        None,
                                        sink,
                                    );
                                    (sent, got)
                                })
                            })
                            .collect();
                        runs.into_iter().map(|r| r.join().unwrap()).collect()
                    });
                steps_go_on(&format!("seed {seed}"), &rig);
                let steps = rig.steps();
                let (per_step, began) = served(&steps, &first);
                for (i, here) in per_step.iter().enumerate() {
                    let mut ks: Vec<usize> = here.iter().map(|&r| flood[r].0.key).collect();
                    ks.sort_unstable();
                    ks.dedup();
                    assert!(
                        ks.len() <= 1,
                        "seed {seed}: step {i} holds keys {ks:?}: {flood:?}"
                    );
                }
                for (i, ((sent, got), (d, ends))) in outcomes.iter().zip(&flood).enumerate() {
                    match got {
                        Ok(c) => assert!(
                            c.completion_tokens as usize <= d.max_tokens,
                            "seed {seed}: request {i}"
                        ),
                        Err(e) => assert!(
                            *ends != Ends::Stays && e.downcast_ref::<Cancelled>().is_some(),
                            "seed {seed}: request {i}, whose caller {ends:?}, failed: {e:#}"
                        ),
                    }
                    for (j, (later, _)) in outcomes.iter().enumerate() {
                        if *later >= *sent + window * 10 {
                            assert!(
                                began[i] <= began[j] || began[j].is_none(),
                                "seed {seed}: request {j}, sent 10 windows after {i}, began first: {began:?}"
                            );
                        }
                    }
                }
                let last = steps.last().expect("steps");
                assert!(
                    last.holding.iter().all(|h| !h),
                    "seed {seed}: a slot still holds data after every answer"
                );
            }
        }

        /// SECURITY, the rule of a batch of one client: over drawn
        /// schedules of 2 to 4 keys, 2 to 4 slots, sends at drawn times and
        /// callers who leave mid-answer, (1) no step holds requests of two keys,
        /// counting a slot until the engine filled it again after its release;
        /// (2) every request ends as its caller made it end, none told the batch
        /// stopped; (3) first come, first served: of two requests sent ten
        /// windows apart or more, the earlier takes its first step first, whatever
        /// their keys; (4) once all have ended, every slot is filled again. A
        /// failure prints its seed. A failure is a step that computes two clients'
        /// requests together, a client starved behind another, a slot that keeps
        /// a request's data, or a request lost.
        #[test]
        fn admission_keeps_one_key_per_step_over_drawn_schedules() {
            let cases = 24
                * std::env::var("X0NE_PROP_DEEP")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(1);
            let window = ms(2);
            for seed in 0..cases as u64 {
                let mut rng = crate::prop_kit_tests::Rng::new(0xB1_0578_0000 + seed);
                let slots = rng.between(2, 4);
                let keys = rng.between(2, 4);
                let s = shape(slots);
                let drawn = draw(&mut rng, keys, s.chunk);
                let tokenizer = crate::stepped::tests::tokenizer(VOCAB);
                let text = |d: &Drawn| -> String {
                    d.words
                        .iter()
                        .map(|w| format!("t{w}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                let mut first = std::collections::HashMap::new();
                for (i, d) in drawn.iter().enumerate() {
                    let ids = crate::prompt::encode(&tokenizer, &text(d).as_str().into()).unwrap();
                    first.insert(ids[..ids.len().min(s.chunk)].to_vec(), i);
                }
                let rig = Rig::new(s, window);
                let t0 = Instant::now();
                let outcomes: Vec<(Instant, anyhow::Result<Completion>)> =
                    std::thread::scope(|scope| {
                        let runs: Vec<_> = drawn
                            .iter()
                            .map(|d| {
                                let (rig, prompt) = (&rig, text(d));
                                scope.spawn(move || {
                                    std::thread::sleep(
                                        (t0 + window * d.at)
                                            .saturating_duration_since(Instant::now()),
                                    );
                                    let sent = Instant::now();
                                    let mut sink = Leaves {
                                        after: d.leaves,
                                        reads: Cell::new(0),
                                    };
                                    let got = rig.model.generate_turn_as(
                                        client(d.key),
                                        &prompt.as_str().into(),
                                        &GenerationParams::greedy(d.max_tokens),
                                        None,
                                        &mut sink,
                                    );
                                    (sent, got)
                                })
                            })
                            .collect();
                        runs.into_iter().map(|r| r.join().unwrap()).collect()
                    });
                steps_go_on(&format!("seed {seed}"), &rig);
                let steps = rig.steps();
                let (per_step, began) = served(&steps, &first);
                for (i, here) in per_step.iter().enumerate() {
                    let mut ks: Vec<usize> = here.iter().map(|&r| drawn[r].key).collect();
                    ks.sort_unstable();
                    ks.dedup();
                    assert!(
                        ks.len() <= 1,
                        "seed {seed}: step {i} holds keys {ks:?}: {drawn:?}"
                    );
                }
                for (i, ((sent, got), d)) in outcomes.iter().zip(&drawn).enumerate() {
                    match got {
                        Ok(c) => assert!(
                            c.completion_tokens as usize <= d.max_tokens,
                            "seed {seed}: request {i}"
                        ),
                        Err(e) => assert!(
                            d.leaves.is_some() && e.downcast_ref::<Cancelled>().is_some(),
                            "seed {seed}: request {i} failed: {e:#}"
                        ),
                    }
                    for (j, ((later, _), _)) in outcomes.iter().zip(&drawn).enumerate() {
                        if *later >= *sent + window * 10 {
                            assert!(
                                began[i] <= began[j] || began[j].is_none(),
                                "seed {seed}: request {j}, sent 10 windows after {i}, began first: {began:?}"
                            );
                        }
                    }
                }
                let last = steps.last().expect("steps");
                assert!(
                    last.holding.iter().all(|h| !h),
                    "seed {seed}: a slot still holds data after every answer"
                );
            }
        }

        /// SECURITY: the grid is the same however many slots are live. A fake
        /// engine of 16 slots, a decode window of 5 ms, a prefill window of
        /// 10 ms, a prefill step every four: served once with one request, once
        /// with sixteen at once, all live together. Each run keeps to the grid
        /// of its kinds (`fixed`), and the boundary each step went on, less the
        /// boundaries counted as passed before it, is the same in both, step for
        /// step: 1, 3, 4, 5, then 6, 8, 9, 10, and so on, five boundaries a
        /// cycle; with no overrun, the boundaries themselves. A failure is a
        /// boundary that how many slots are live moved, or a run in which they
        /// were not one and sixteen.
        #[test]
        fn the_grid_is_the_same_whatever_the_slots_live() {
            let windows = Windows::by_kind(ms(5), ms(10)).unwrap();
            let s = BatchShape {
                class: 128,
                cadence: 4,
                ..shape(16)
            };
            let run = |requests: usize| {
                let rig = Rig::windowed(
                    s,
                    windows,
                    VOCAB,
                    crate::stepped::tests::tokenizer(VOCAB),
                    |_| {},
                );
                std::thread::scope(|scope| {
                    // One client's requests: a batch serves one key at a time.
                    for _ in 0..requests {
                        let model = &rig.model;
                        scope.spawn(move || {
                            let c = model
                                .generate_turn_as(
                                    client(0),
                                    &prompt(1),
                                    &GenerationParams::greedy(72),
                                    None,
                                    &mut NoSink,
                                )
                                .unwrap();
                            assert_eq!(c.completion_tokens, 72);
                        });
                    }
                });
                let grid = rig.grid();
                let (steps, overruns) = rig.finish();
                fixed(
                    &format!("{requests} live"),
                    &steps,
                    s,
                    VOCAB,
                    grid,
                    overruns,
                );
                let live = steps
                    .iter()
                    .map(|st| {
                        st.ops
                            .iter()
                            .filter(|op| matches!(op, SlotOp::Next { .. } | SlotOp::Hold))
                            .count()
                    })
                    .max();
                // Each step's boundary, less the boundaries counted before it.
                let (mut counted, mut due) = (0, 1);
                let net: Vec<(StepKind, u64)> = steps
                    .iter()
                    .map(|st| {
                        counted += st.on - due;
                        due = st.on + grid.spans(st.kind);
                        (st.kind, st.on - counted)
                    })
                    .collect();
                (live, net)
            };
            let (one_live, one) = run(1);
            let (all_live, all) = run(16);
            assert_eq!((one_live, all_live), (Some(1), Some(16)));
            let n = one.len().min(all.len());
            assert!(n >= 60, "{} and {} steps", one.len(), all.len());
            let want: Vec<(StepKind, u64)> = (0..n as u64)
                .map(|i| {
                    let kind = if i % 4 == 0 {
                        StepKind::Prefill
                    } else {
                        StepKind::Decode
                    };
                    (kind, 1 + 5 * (i / 4) + [0, 2, 3, 4][(i % 4) as usize])
                })
                .collect();
            assert_eq!(one[..n], want[..]);
            assert_eq!(all[..n], want[..]);
        }

        /// SECURITY: a client that waits is not starved by the one in the
        /// batch, and the batch drains before it changes hands. Client 0's long
        /// answer holds one slot of two; client 1's request comes, then client 0
        /// sends two more. Client 1's request takes its first step only once
        /// client 0's slot is filled again, and before either later request of
        /// client 0, though a slot stood free all along; those two come after
        /// client 1's slot is filled again. A failure is a client whose wait
        /// grows with the other's traffic, or a slot of one client still holding
        /// its data in the step another client's request begins.
        #[test]
        fn the_batch_drains_then_serves_the_waiting_client_first() {
            // Steps of 4 ms and sends 10 windows apart: client 0's long answer (30
            // tokens, more than 120 ms) still runs when its two later requests come.
            let window = ms(4);
            let s = shape(2);
            let rig = Rig::new(s, window);
            let tokenizer = crate::stepped::tests::tokenizer(VOCAB);
            let prompts = ["t1 t2 t3", "t4 t5 t6", "t7 t8 t9", "t10 t11 t12"];
            let mut first = std::collections::HashMap::new();
            for (i, p) in prompts.iter().enumerate() {
                first.insert(crate::prompt::encode(&tokenizer, &(*p).into()).unwrap(), i);
            }
            let plan = [(0, 30), (1, 3), (0, 3), (0, 3)];
            let began_first = || {
                let seen = rig.seen.lock().unwrap();
                seen.iter()
                    .any(|st| st.chunk.as_ref().is_some_and(|c| c.1 == 0))
            };
            std::thread::scope(|scope| {
                let mut runs = Vec::new();
                for (i, &(k, max)) in plan.iter().enumerate() {
                    if i == 1 {
                        wait_for("client 0's first step", began_first, || rig.ended());
                    }
                    if i >= 1 {
                        std::thread::sleep(window * 10);
                    }
                    let rig = &rig;
                    let prompt = prompts[i];
                    runs.push(scope.spawn(move || {
                        rig.model
                            .generate_turn_as(
                                client(k),
                                &prompt.into(),
                                &GenerationParams::greedy(max),
                                None,
                                &mut NoSink,
                            )
                            .unwrap()
                    }));
                }
                for r in runs {
                    r.join().unwrap();
                }
            });
            steps_go_on("drain", &rig);
            let steps = rig.steps();
            let (per_step, began) = served(&steps, &first);
            let began: Vec<usize> = began.into_iter().map(Option::unwrap).collect();
            assert!(
                began[0] < began[1] && began[1] < began[2] && began[1] < began[3],
                "first steps {began:?}"
            );
            for (i, here) in per_step.iter().enumerate() {
                let mut ks: Vec<usize> = here.iter().map(|&r| plan[r].0).collect();
                ks.sort_unstable();
                ks.dedup();
                assert!(ks.len() <= 1, "step {i} holds clients {ks:?}");
            }
            // Client 0's slot holds no data in client 1's first step, and client
            // 1's none in the first steps of client 0's later requests.
            assert!(!per_step[began[1]].contains(&0), "{:?}", per_step[began[1]]);
            assert!(!per_step[began[2]].contains(&1), "{:?}", per_step[began[2]]);
        }
    }
}
