//! The session batch's step thread over a stand-in for x0ne Core's session
//! engine: a host model of its book of lanes and pages (every check Core
//! makes of a step, refused the same way), whose tokens follow each
//! request's own history alone, as Core's batch invariance makes them.

use super::*;
use crate::backend::{Cancelled, Sampling};
use crate::cpu_waits::{CpuWaits, Reading};
use std::cell::Cell;
use std::ops::ControlFlow;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

/// Words of the test tokenizer (`t0` to `t{WORDS - 1}`); its markers follow.
const WORDS: usize = 64;

/// Rows of the stand-in: the words and room for the tokenizer's markers.
const VOCAB: usize = WORDS + 32;

/// x0ne Core's `session::positions_for`, restated: what a request writes.
fn positions_for(prompt: usize, max_tokens: usize) -> Option<usize> {
    if prompt == 0 || max_tokens == 0 {
        return None;
    }
    prompt.checked_add(max_tokens - 1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum St {
    Free,
    Prefill,
    Decode,
    Failed,
}

#[derive(Debug, Clone)]
struct FakeLane {
    st: St,
    mode: Mode,
    next: usize,
    reserved: usize,
    pages: Vec<u32>,
    /// Everything fed to it, folded.
    hist: u64,
    /// Its last word, fed back on a device `Next`.
    last: u32,
    /// The first chunk it took: who it is, for the tests.
    who: Option<Vec<u32>>,
    /// Rows it had.
    rows: usize,
}

impl FakeLane {
    fn free() -> Self {
        Self {
            st: St::Free,
            mode: Mode::Device,
            next: 0,
            reserved: 0,
            pages: Vec::new(),
            hist: 0,
            last: 0,
            who: None,
            rows: 0,
        }
    }
}

/// One step as the stand-in saw it.
#[derive(Debug, Clone, Default)]
struct FakeStep {
    /// Who each lane held during the step: its first chunk, from the step
    /// that took it to the step that released it.
    holding: Vec<Option<Vec<u32>>>,
    rows: Vec<usize>,
    chunk: Option<(usize, usize, usize, bool)>,
    released: Vec<usize>,
}

/// Folds `x` into `h`.
fn fold(h: u64, x: u64) -> u64 {
    (h ^ x)
        .wrapping_mul(0x0100_0000_01B3)
        .wrapping_add(0x9E37_79B9)
}

/// The word a history picks.
fn word_of(hist: u64) -> u32 {
    ((hist >> 17) % WORDS as u64) as u32
}

/// The row a history gives: its word on top, every other word below by
/// its distance to it, the markers far below; finite everywhere.
fn row_of(hist: u64) -> Vec<f32> {
    let w = word_of(hist) as i64;
    (0..VOCAB)
        .map(|i| {
            if i < WORDS {
                -0.4 * ((i as i64 - w).rem_euclid(WORDS as i64) as f32)
            } else {
                -60.0
            }
        })
        .collect()
}

/// x0ne Core's session engine, on the host.
struct Fake {
    shape: SessionShape,
    lanes: Vec<FakeLane>,
    /// Free pages, the next handed out last.
    free: Vec<u32>,
    /// Pages written with a client's data, not yet zeroed.
    dirty: Vec<bool>,
    words: Vec<u32>,
    rows: Vec<Option<Vec<f32>>>,
    seen: Arc<Mutex<Vec<FakeStep>>>,
    steps: u64,
    /// Step `.0` fails with this text instead of running.
    fail_at: Option<(u64, &'static str)>,
    /// The open after this many taken fails with this text, though
    /// `can_open` allowed it.
    open_fails: Option<(usize, &'static str)>,
    /// Its clear of every lane, done, then fails with this text.
    scrub_fails: Option<&'static str>,
    /// A lane whose prompt holds this token has no finite maximum at its
    /// third row.
    nan_on: Option<u32>,
    /// Each step takes this long.
    delay: Duration,
    /// Each step waits for one of these before it runs.
    gate: Option<Receiver<()>>,
    /// The thread is told this lane can be opened whatever it holds, and an
    /// open of it is taken: an engine that disagrees with the book and does
    /// not refuse, so that only the thread's own check stands.
    lie_lane: Option<usize>,
    /// Requests of more positions than this are never opened.
    holds_at_most: Option<usize>,
    /// A lane its release does not free.
    stuck: Option<usize>,
    scrubs: Arc<AtomicUsize>,
    /// Every open, in order: lane, positions, mode.
    opens: Arc<Mutex<Vec<(usize, usize, Mode)>>>,
    /// Releases checked once done: the lane free, its pages back in the
    /// free list, none of them holding a client's byte.
    checked: Arc<AtomicUsize>,
    /// Step `.0` panics instead of running.
    panic_at: Option<u64>,
    /// Calls of `step` so far, counted as each begins, before its gate.
    entered: Arc<AtomicUsize>,
    /// When each step was submitted, by its index: once checked and staged,
    /// before its gate and its delay (its run on the device).
    began: Arc<Mutex<Vec<Instant>>>,
    /// The call of `step` (counted as `entered` counts) held once checked
    /// and staged, before it is submitted ([`Fake::hold_staged`]).
    staged: Option<(usize, Sender<()>, Receiver<()>)>,
    /// The call of `step` whose submission fails part way, held in the
    /// failed step's scrub ([`Fake::fail_submission`]).
    failed_submission: Option<(usize, Sender<()>, Receiver<()>)>,
    /// When each open was taken, in order.
    opened_at: Arc<Mutex<Vec<Instant>>>,
    /// The departures of the requests a test watches ([`Hand::join`]).
    watched: Arc<Mutex<Vec<Gone>>>,
    /// Whether every watched request's lock was held as each step was
    /// taken, by its index, and as each open was taken, in order.
    launched_locked: Arc<Mutex<Vec<bool>>>,
    opened_locked: Arc<Mutex<Vec<bool>>>,
    /// Whether a watched request's lock was still held once each step had
    /// said it was launched, by its index: held for its run.
    ran_locked: Arc<Mutex<Vec<bool>>>,
}

impl Fake {
    fn new(lanes: usize, pages: usize, max_ctx: usize, chunk: usize) -> Self {
        Self {
            shape: SessionShape {
                lanes,
                max_ctx,
                pages,
                chunk,
            },
            lanes: vec![FakeLane::free(); lanes],
            free: (0..pages as u32).rev().collect(),
            dirty: vec![false; pages],
            words: vec![DUMMY_WORD; lanes],
            rows: vec![None; lanes],
            seen: Arc::default(),
            steps: 0,
            fail_at: None,
            open_fails: None,
            scrub_fails: None,
            nan_on: None,
            delay: Duration::ZERO,
            gate: None,
            lie_lane: None,
            holds_at_most: None,
            stuck: None,
            scrubs: Arc::default(),
            opens: Arc::default(),
            checked: Arc::default(),
            panic_at: None,
            entered: Arc::default(),
            began: Arc::default(),
            staged: None,
            failed_submission: None,
            opened_at: Arc::default(),
            watched: Arc::default(),
            launched_locked: Arc::default(),
            opened_locked: Arc::default(),
            ran_locked: Arc::default(),
        }
    }

    /// Its `call`-th call of `step` (1 for the first) stops once the step is
    /// checked and staged, before it is submitted, says so and waits to be
    /// let go: the test's side ([`Staged`]).
    fn hold_staged(&mut self, call: usize) -> Staged {
        let (at, held) = std::sync::mpsc::channel();
        let (go, gone) = std::sync::mpsc::channel();
        self.staged = Some((call, at, gone));
        Staged { held, go }
    }

    /// Its `call`-th call of `step` (1 for the first) fails part way
    /// through its submission, as x0ne Core's does when one graph of the
    /// step is queued and the next is refused: one part submitted (dated in
    /// `began`), then `launched`, then the failed step's scrub, which waits
    /// for the device, held there until the test lets it go
    /// ([`Scrubbing`]), then its error.
    fn fail_submission(&mut self, call: usize) -> Scrubbing {
        let (at, held) = std::sync::mpsc::channel();
        let (go, gone) = std::sync::mpsc::channel();
        self.failed_submission = Some((call, at, gone));
        Scrubbing { held, go }
    }

    /// The pages it holds are the pages it has: every page free or held by
    /// one lane, never both, never two.
    fn pages_hold(&self) -> Result<(), String> {
        let mut owner = vec![0u32; self.shape.pages];
        for &p in self
            .free
            .iter()
            .chain(self.lanes.iter().flat_map(|l| l.pages.iter()))
        {
            owner[p as usize] += 1;
        }
        if let Some(p) = owner.iter().position(|&n| n != 1) {
            return Err(format!("page {p} is held {} times", owner[p]));
        }
        for &p in &self.free {
            if self.dirty[p as usize] {
                return Err(format!("free page {p} holds a client's data"));
            }
        }
        Ok(())
    }

    fn feed(&mut self, k: usize, token: u32) -> u32 {
        let pos = self.lanes[k].next;
        let page = self.lanes[k].pages[pos / PAGE] as usize;
        self.dirty[page] = true;
        let l = &mut self.lanes[k];
        l.hist = fold(l.hist, u64::from(token) + 1);
        l.next += 1;
        self.row_out(k)
    }

    /// The word of lane `k`'s new row, and its row for a host lane.
    fn row_out(&mut self, k: usize) -> u32 {
        let nan = self.nan_on;
        let l = &mut self.lanes[k];
        l.rows += 1;
        let failed =
            l.rows == 3 && nan.is_some_and(|t| l.who.as_ref().is_some_and(|w| w.contains(&t)));
        if failed {
            l.st = St::Failed;
            return FAILED_WORD;
        }
        let w = word_of(l.hist);
        l.last = w;
        if l.mode == Mode::Host {
            self.rows[k] = Some(row_of(self.lanes[k].hist));
        }
        w
    }
}

impl SessionStep for Fake {
    fn shape(&self) -> SessionShape {
        self.shape
    }

    fn can_open(&self, prompt: usize, max_tokens: usize) -> Option<usize> {
        if let Some(k) = self.lie_lane {
            return Some(k);
        }
        let p = positions_for(prompt, max_tokens)?;
        if p > self.shape.max_ctx
            || p.div_ceil(PAGE) > self.free.len()
            || self.holds_at_most.is_some_and(|m| p > m)
        {
            return None;
        }
        self.lanes.iter().position(|l| l.st == St::Free)
    }

    fn open(
        &mut self,
        lane: usize,
        prompt: usize,
        max_tokens: usize,
        mode: Mode,
    ) -> anyhow::Result<()> {
        let p = positions_for(prompt, max_tokens).ok_or_else(|| anyhow::anyhow!("no position"))?;
        anyhow::ensure!(
            lane < self.lanes.len(),
            "lane {lane} of {}",
            self.lanes.len()
        );
        anyhow::ensure!(
            self.lanes[lane].st == St::Free || self.lie_lane == Some(lane),
            "lane {lane} is not free"
        );
        anyhow::ensure!(p <= self.shape.max_ctx, "past max_ctx");
        if let Some((taken, text)) = self.open_fails {
            anyhow::ensure!(self.opens.lock().unwrap().len() != taken, "{text}");
        }
        let need = p.div_ceil(PAGE);
        anyhow::ensure!(
            need <= self.free.len(),
            "{need} pages, {} free",
            self.free.len()
        );
        let at = self.free.len() - need;
        let mut pages = self.free.split_off(at);
        pages.reverse();
        self.opens.lock().unwrap().push((lane, p, mode));
        self.opened_at.lock().unwrap().push(Instant::now());
        let locked = self.watched.lock().unwrap().iter().all(Gone::held);
        self.opened_locked.lock().unwrap().push(locked);
        self.lanes[lane] = FakeLane {
            st: St::Prefill,
            mode,
            reserved: p,
            pages,
            ..FakeLane::free()
        };
        Ok(())
    }

    fn step(
        &mut self,
        ops: &[LaneOp],
        chunk: Option<ChunkIn<'_>>,
        launched: &mut dyn FnMut(),
    ) -> anyhow::Result<&[u32]> {
        let call = self.entered.fetch_add(1, Ordering::SeqCst) + 1;
        // x0ne Core's step, as the adapter calls it (core_backend.rs,
        // `SessionEngine::step_launched`): its checks of a caller's step,
        // refused before anything changes, its staging, its submission,
        // `launched`, then its run on the device; or, when the submission
        // fails part way, `launched`, then its scrub.
        let n = self.lanes.len();
        anyhow::ensure!(ops.len() == n, "{} ops for {n} lanes", ops.len());
        for (k, op) in ops.iter().enumerate() {
            let l = &self.lanes[k];
            match *op {
                LaneOp::Idle => {}
                LaneOp::Next { host_token } => {
                    anyhow::ensure!(l.st == St::Decode, "Next on lane {k} in {:?}", l.st);
                    anyhow::ensure!(
                        host_token.is_none_or(|t| (t as usize) < VOCAB),
                        "lane {k}: a token past the vocabulary"
                    );
                    anyhow::ensure!(
                        (l.mode == Mode::Host) == host_token.is_some(),
                        "lane {k}: a {:?} lane fed {host_token:?}",
                        l.mode
                    );
                    anyhow::ensure!(l.next < l.reserved, "lane {k}: a row past its positions");
                }
                LaneOp::Release => anyhow::ensure!(l.st != St::Free, "Release of free lane {k}"),
            }
        }
        if let Some(c) = &chunk {
            let p = self.shape.chunk;
            anyhow::ensure!(c.lane < n, "a chunk for lane {}", c.lane);
            anyhow::ensure!(ops[c.lane] == LaneOp::Idle, "a chunk and an op in one step");
            let len = c.tokens.len();
            anyhow::ensure!(
                len >= 1 && len <= p && (c.last || len == p),
                "a chunk of {len}"
            );
            anyhow::ensure!(c.offset.is_multiple_of(p), "a chunk at offset {}", c.offset);
            let l = &self.lanes[c.lane];
            anyhow::ensure!(
                l.st == St::Prefill && l.next == c.offset,
                "a chunk that does not continue its prompt"
            );
            let end = c.offset + len;
            anyhow::ensure!(
                end <= l.reserved && (c.last || end < l.reserved),
                "a chunk past its positions"
            );
            anyhow::ensure!(
                c.tokens.iter().all(|&t| (t as usize) < VOCAB),
                "a chunk token past the vocabulary"
            );
        }
        // Checked and staged: the call a test holds waits here, before the
        // submission.
        if let Some((at, held, go)) = &self.staged {
            if *at == call {
                let _ = held.send(());
                let _ = go.recv();
            }
        }
        // A submission that fails part way: one part queued, the next
        // refused; then `launched`, as Core calls it once its submission
        // returns, whether it queued every part or not; then Core's scrub
        // of the failed step (`fail`), which waits for the device, held by
        // the test; then the step's error.
        if let Some((at, held, go)) = &self.failed_submission {
            if *at == call {
                self.began.lock().unwrap().push(Instant::now());
                launched();
                let _ = held.send(());
                let _ = go.recv();
                anyhow::bail!("a graph of the step refused once another was queued");
            }
        }
        // Submitted: the step's graphs queued on the device.
        self.began.lock().unwrap().push(Instant::now());
        // Launched, as Core says it once the step is submitted and before it
        // waits. What the watched requests' locks were then is noted first.
        let locked = self.watched.lock().unwrap().iter().all(Gone::held);
        self.launched_locked.lock().unwrap().push(locked);
        launched();
        // A caller that waited for the lock may hold it for an instant, to
        // publish: the lock kept for the run is the one never seen free here.
        let bound = Instant::now() + LOCK_SEEN_FREE_WITHIN;
        let watched = self.watched.lock().unwrap().clone();
        let still = watched.iter().any(|gone| {
            while gone.held() {
                if Instant::now() >= bound {
                    return true;
                }
                std::thread::yield_now();
            }
            false
        });
        self.ran_locked.lock().unwrap().push(still);
        // Its run on the device: the gate, the delay.
        if let Some(gate) = &self.gate {
            gate.recv()
                .map_err(|_| anyhow::anyhow!("the gate closed"))?;
        }
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let index = self.steps;
        self.steps += 1;
        assert!(
            self.panic_at != Some(index),
            "the stand-in panics at step {index}"
        );
        if let Some((at, text)) = self.fail_at {
            anyhow::ensure!(at != index, "{text}");
        }
        // The step.
        let mut seen = FakeStep {
            holding: Vec::new(),
            ..FakeStep::default()
        };
        self.words.fill(DUMMY_WORD);
        self.rows.iter_mut().for_each(|r| *r = None);
        for (k, op) in ops.iter().enumerate() {
            if let LaneOp::Next { host_token } = *op {
                let fed = host_token.unwrap_or(self.lanes[k].last);
                self.words[k] = self.feed(k, fed);
                seen.rows.push(k);
            }
        }
        if let Some(c) = chunk {
            let k = c.lane;
            if c.offset == 0 {
                self.lanes[k].who = Some(c.tokens.to_vec());
            }
            for (i, &t) in c.tokens.iter().enumerate() {
                let page = self.lanes[k].pages[(c.offset + i) / PAGE] as usize;
                self.dirty[page] = true;
                let l = &mut self.lanes[k];
                l.hist = fold(l.hist, u64::from(t) + 1);
            }
            self.lanes[k].next += c.tokens.len();
            if c.last {
                self.lanes[k].st = St::Decode;
                self.words[k] = self.row_out(k);
            }
            seen.chunk = Some((k, c.offset, c.tokens.len(), c.last));
        }
        seen.holding = self.lanes.iter().map(|l| l.who.clone()).collect();
        let mut gone = Vec::new();
        for (k, op) in ops.iter().enumerate() {
            if *op == LaneOp::Release && self.stuck != Some(k) {
                let l = std::mem::replace(&mut self.lanes[k], FakeLane::free());
                for &p in &l.pages {
                    self.dirty[p as usize] = false;
                }
                self.free.extend(l.pages.iter().rev());
                self.rows[k] = None;
                seen.released.push(k);
                gone.push(l.pages);
            }
        }
        self.pages_hold().map_err(|e| anyhow::anyhow!("{e}"))?;
        // After each release: the lane free, its pages free and clean.
        for pages in gone {
            let back = pages
                .iter()
                .all(|p| self.free.contains(p) && !self.dirty[*p as usize]);
            anyhow::ensure!(back, "a released page is not free and clean");
            self.checked.fetch_add(1, Ordering::SeqCst);
        }
        self.seen.lock().unwrap().push(seen);
        Ok(&self.words)
    }

    fn row(&self, lane: usize) -> Option<&[f32]> {
        self.rows.get(lane)?.as_deref()
    }

    fn lane_free(&self, lane: usize) -> bool {
        self.lanes.get(lane).is_some_and(|l| l.st == St::Free)
    }

    fn pages(&self) -> (usize, usize) {
        (self.shape.pages, self.free.len())
    }

    fn scrub_all(&mut self) -> anyhow::Result<()> {
        self.scrubs.fetch_add(1, Ordering::SeqCst);
        self.lanes.iter_mut().for_each(|l| *l = FakeLane::free());
        self.free = (0..self.shape.pages as u32).rev().collect();
        self.dirty.fill(false);
        self.rows.iter_mut().for_each(|r| *r = None);
        if let Some(text) = self.scrub_fails {
            anyhow::bail!("{text}");
        }
        Ok(())
    }

    fn holds_no_client_data(&self) -> anyhow::Result<bool> {
        Ok(self.dirty.iter().all(|d| !d) && self.rows.iter().all(Option::is_none))
    }
}

/// The stand-in as a TD loads it (stage 4b): `lanes` lanes over
/// `pages` pages, each step `step` long, its line a served model's
/// ([`Line::of`]), its digest `digest_hex`, its step thread recording each
/// launch to `keys`. For the lab's TD behind its relay
/// (`cloud_e2e_tests::session_callers`).
pub(crate) fn recording_stand_in(
    lanes: usize,
    pages: usize,
    step: Duration,
    digest_hex: String,
    keys: crate::step_keys::StepKeys,
) -> anyhow::Result<SessionBatchModel> {
    let mut fake = Fake::new(lanes, pages, 512, 64);
    fake.delay = step;
    SessionBatchModel::over_recording(
        Box::new(fake),
        crate::stepped::tests::tokenizer(WORDS),
        Vec::new(),
        digest_hex,
        "cuda:0".into(),
        keys,
    )
}

/// The model over `fake`, and what it saw, opened, checked and scrubbed.
struct Rig {
    model: SessionBatchModel,
    seen: Arc<Mutex<Vec<FakeStep>>>,
    scrubs: Arc<AtomicUsize>,
    opens: Arc<Mutex<Vec<(usize, usize, Mode)>>>,
    checked: Arc<AtomicUsize>,
    /// Calls of the stand-in's `step` so far, each counted as it begins.
    entered: Arc<AtomicUsize>,
    /// When each step of the stand-in began, by its index.
    began: Arc<Mutex<Vec<Instant>>>,
}

impl Rig {
    fn new(fake: Fake) -> Self {
        let line = Line::of(fake.shape.lanes);
        Self::with_line(fake, line)
    }

    /// A line no drawn schedule fills, and no wait it reaches.
    fn wide(fake: Fake) -> Self {
        let line = Line {
            at_most: 1000,
            wait: Duration::from_secs(600),
            reader: Duration::from_secs(600),
        };
        Self::with_line(fake, line)
    }

    fn with_line(fake: Fake, line: Line) -> Self {
        Self::over(fake, line, None)
    }

    /// [`Rig::with_line`], and the gate of the model's step thread between
    /// its channel found empty and the step it then engages ([`Engaging`]).
    fn watched(fake: Fake, line: Line) -> (Self, Engaging) {
        let (gate, engaging) = Engaging::gate();
        (Self::over(fake, line, Some(gate)), engaging)
    }

    fn over(fake: Fake, line: Line, watch: Option<BeforeEngaging>) -> Self {
        let (seen, scrubs) = (fake.seen.clone(), fake.scrubs.clone());
        let (opens, checked) = (fake.opens.clone(), fake.checked.clone());
        let (entered, began) = (fake.entered.clone(), fake.began.clone());
        // The tests' constructor: a line past the bounds of a served model
        // (a wait no test reaches, a reader's bound of 300 ms or none).
        let model = SessionBatchModel::over_unbounded(
            Box::new(fake),
            crate::stepped::tests::tokenizer(WORDS),
            Vec::new(),
            "00".repeat(32),
            "cuda:0".into(),
            line,
            watch,
        )
        .unwrap();
        Self {
            model,
            seen,
            scrubs,
            opens,
            checked,
            entered,
            began,
        }
    }

    /// The positions of every request opened so far, in order.
    fn opened(&self) -> Vec<usize> {
        self.opens.lock().unwrap().iter().map(|o| o.1).collect()
    }

    fn steps(&self) -> Vec<FakeStep> {
        self.seen.lock().unwrap().clone()
    }

    /// Every lane and page free, nothing waiting, no client byte held.
    fn empty(&self, what: &str) {
        let i = self.model.inspect().expect("the thread runs");
        let lanes = self.model.shape().lanes;
        assert_eq!(
            (i.waiting, i.lanes_held, i.lanes_free, i.pages.1),
            (0, 0, lanes, i.pages.0),
            "{what}: {i:?}"
        );
        assert!(i.no_client_data, "{what}: a client's data is left: {i:?}");
    }
}

/// A caller who leaves after so many reads of `alive`, or stays.
struct Leaves {
    after: Option<usize>,
    reads: Cell<usize>,
}

impl Leaves {
    fn stays() -> Self {
        Self {
            after: None,
            reads: Cell::new(0),
        }
    }
    fn after(n: usize) -> Self {
        Self {
            after: Some(n),
            reads: Cell::new(0),
        }
    }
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

fn client(k: usize) -> BatchKey {
    BatchKey::Client([k as u8 + 1; 32])
}

/// A prompt of `len` words drawn from `seed`.
fn prompt_of(seed: u64, len: usize) -> String {
    let mut rng = crate::prop_kit_tests::Rng::new(seed);
    (0..len)
        .map(|_| format!("t{}", rng.below(WORDS)))
        .collect::<Vec<_>>()
        .join(" ")
}

fn params(max_tokens: usize, seed: Option<u64>) -> GenerationParams {
    let mut p = GenerationParams::greedy(max_tokens);
    p.sampling = seed.map(|seed| Sampling {
        temperature: 0.9,
        top_p: 0.95,
        seed,
    });
    p
}

/// Runs `f` on a thread of its own and fails the test past `secs`: a hang
/// is a failure, not a test that never ends.
fn within<T: Send + 'static>(secs: u64, what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (to, from) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = to.send(f());
    });
    from.recv_timeout(Duration::from_secs(secs))
        .unwrap_or_else(|_| panic!("{what}: still not done after {secs} s"))
}

fn deep() -> usize {
    std::env::var("X0NE_PROP_DEEP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1)
}

/// The shape's bounds are x0ne Core's, and a request's class is its
/// context, no more than the pages hold. A failure is a shape Core would
/// refuse at build taken here, or a class past the pages.
#[test]
fn the_shape_is_held_to_the_session_engine_s_bounds() {
    let ok = SessionShape {
        lanes: 32,
        max_ctx: 16384,
        pages: 0,
        chunk: 512,
    };
    ok.check().unwrap();
    for bad in [
        SessionShape { lanes: 0, ..ok },
        SessionShape { lanes: 33, ..ok },
        SessionShape { max_ctx: 0, ..ok },
        SessionShape {
            max_ctx: 1000,
            ..ok
        },
        SessionShape { chunk: 32, ..ok },
        SessionShape { chunk: 192, ..ok },
        SessionShape { chunk: 8192, ..ok },
    ] {
        assert!(bad.check().is_err(), "{bad:?} taken");
    }
    assert_eq!(SessionShape { pages: 10, ..ok }.class(), 1280);
    assert_eq!(SessionShape { pages: 1000, ..ok }.class(), 16384);
}

/// One request alone, greedy: its tokens are its history's, the same on the
/// device route and on the host route (greedy over its rows), and every lane
/// and page is free after it. A failure is a token fed twice, skipped or fed
/// to another position, or a lane kept.
#[test]
fn a_lone_request_is_answered_the_same_on_the_device_and_the_host_route() {
    within(
        30 * deep() as u64,
        "a_lone_request_is_answered_the_same_on_the_device_and_the_host_route",
        || {
            let rig = Rig::new(Fake::new(4, 16, 512, 64));
            let p: Prompt = prompt_of(1, 150).as_str().into();
            let device = rig
                .model
                .generate_turn_as(client(0), &p, &params(20, None), None, &mut NoSink)
                .unwrap();
            let (_, device_ids) = rig
                .model
                .generate_ids(client(0), &p, &params(20, None), &mut NoSink)
                .unwrap();
            // The same greedy request, its tokens picked on the host from
            // its rows: the model told so, and the engine seen opening it so.
            rig.model.host_only();
            let (host_route, host_ids) = rig
                .model
                .generate_ids(client(0), &p, &params(20, None), &mut NoSink)
                .unwrap();
            let modes: Vec<Mode> = rig.opens.lock().unwrap().iter().map(|o| o.2).collect();
            assert_eq!(modes, [Mode::Device, Mode::Device, Mode::Host]);
            assert_eq!(device.completion_tokens, 20);
            assert_eq!(device.text, host_route.text);
            assert_eq!(device_ids, host_ids);
            let steps = rig.steps();
            // 150 tokens in chunks of 64: three chunk steps, then 19 rows.
            let chunks: Vec<_> = steps.iter().filter_map(|s| s.chunk).take(3).collect();
            assert_eq!(
                chunks,
                [(0, 0, 64, false), (0, 64, 64, false), (0, 128, 22, true)]
            );
            rig.empty("after two lone requests");
        },
    );
}

/// G1 on the host: every request's answer beside others (greedy on the
/// device, sampled with its seed on the host) is its answer alone, over
/// drawn arrivals, lengths, budgets and callers who leave. A failure is a
/// row of one request computed from another's tokens, a token fed to the
/// wrong lane or at the wrong step, or an answer that follows its neighbours.
#[test]
fn answers_beside_others_are_their_answers_alone_over_drawn_schedules() {
    within(
        120 * deep() as u64,
        "answers_beside_others_are_their_answers_alone_over_drawn_schedules",
        || {
            for seed in 0..(16 * deep()) as u64 {
                let mut rng = crate::prop_kit_tests::Rng::new(0xA1_1660_0000 + seed);
                let lanes = rng.between(1, 6);
                let pages = rng.between(4, 24);
                let rig = Rig::wide(Fake::new(lanes, pages, 512, 64));
                let n = rng.between(2, 12);
                let drawn: Vec<(String, usize, Option<u64>, Option<usize>, u64)> = (0..n)
                    .map(|i| {
                        let len = rng.between(1, 200);
                        let max = rng.between(1, 40);
                        let sampled = rng.chance(1, 2).then(|| rng.next());
                        let leaves = rng.chance(1, 4).then(|| rng.below(max + 1));
                        let at = rng.below(8) as u64;
                        (
                            prompt_of(seed * 100 + i as u64, len),
                            max,
                            sampled,
                            leaves,
                            at,
                        )
                    })
                    .collect();
                let alone: Vec<(Completion, Vec<u32>)> = drawn
                    .iter()
                    .map(|(p, max, s, _, _)| {
                        rig.model
                            .generate_ids(
                                client(0),
                                &p.as_str().into(),
                                &params(*max, *s),
                                &mut NoSink,
                            )
                            .unwrap()
                    })
                    .collect();
                let together: Vec<anyhow::Result<(Completion, Vec<u32>)>> =
                    std::thread::scope(|scope| {
                        let runs: Vec<_> = drawn
                            .iter()
                            .map(|(p, max, s, leaves, at)| {
                                let model = &rig.model;
                                scope.spawn(move || {
                                    std::thread::sleep(Duration::from_millis(*at));
                                    let mut sink = match leaves {
                                        Some(a) => Leaves::after(*a),
                                        None => Leaves::stays(),
                                    };
                                    model.generate_ids(
                                        client(0),
                                        &p.as_str().into(),
                                        &params(*max, *s),
                                        &mut sink,
                                    )
                                })
                            })
                            .collect();
                        runs.into_iter().map(|r| r.join().unwrap()).collect()
                    });
                for (i, (got, want)) in together.iter().zip(&alone).enumerate() {
                    match got {
                        // The token ids, not only the text they decode to.
                        Ok((c, ids)) => assert_eq!(
                            (ids, &c.text),
                            (&want.1, &want.0.text),
                            "seed {seed}: request {i} beside others"
                        ),
                        Err(e) => assert!(
                            drawn[i].3.is_some() && e.downcast_ref::<Cancelled>().is_some(),
                            "seed {seed}: request {i}: {e:#}"
                        ),
                    }
                }
                rig.empty(&format!("seed {seed}"));
            }
        },
    );
}

/// The rule of 2026-12-11: a step never holds two clients' data.
/// Drawn: 2 to 4 clients, 1 to 6 lanes, few or many pages, requests sent
/// at drawn instants, a quarter of their callers leaving. For each step, as
/// the engine saw it: the requests of every lane holding a prompt's data
/// (from its first chunk to its release) belong to one client. A failure
/// is a request of another client admitted beside a held lane, one let in
/// while the batch drains, or the line overtaken.
#[test]
fn a_step_never_holds_two_clients_over_drawn_schedules() {
    within(
        120 * deep() as u64,
        "a_step_never_holds_two_clients_over_drawn_schedules",
        || {
            for seed in 0..(24 * deep()) as u64 {
                let mut rng = crate::prop_kit_tests::Rng::new(0xA1_1660_1000 + seed);
                let lanes = rng.between(1, 6);
                let pages = rng.between(2, 20);
                let keys = rng.between(2, 4);
                let rig = Rig::wide(Fake::new(lanes, pages, 512, 64));
                let n = rng.between(4, 14);
                let drawn: Vec<(String, usize, usize, Option<usize>, u64)> = (0..n)
                    .map(|i| {
                        let len = rng.between(1, 160);
                        (
                            prompt_of(seed * 1000 + i as u64, len),
                            rng.between(1, 24),
                            rng.below(keys),
                            rng.chance(1, 4).then(|| rng.below(10)),
                            rng.below(12) as u64,
                        )
                    })
                    .collect();
                let tokenizer = crate::stepped::tests::tokenizer(WORDS);
                let mut whose = std::collections::HashMap::new();
                for (p, _, key, _, _) in &drawn {
                    let ids = crate::prompt::encode(&tokenizer, &p.as_str().into()).unwrap();
                    whose.insert(ids[..ids.len().min(64)].to_vec(), *key);
                }
                let outcomes: Vec<anyhow::Result<Completion>> = std::thread::scope(|scope| {
                    let runs: Vec<_> = drawn
                        .iter()
                        .map(|(p, max, key, leaves, at)| {
                            let model = &rig.model;
                            scope.spawn(move || {
                                std::thread::sleep(Duration::from_millis(*at));
                                let mut sink = match leaves {
                                    Some(a) => Leaves::after(*a),
                                    None => Leaves::stays(),
                                };
                                model.generate_turn_as(
                                    client(*key),
                                    &p.as_str().into(),
                                    &params(*max, None),
                                    None,
                                    &mut sink,
                                )
                            })
                        })
                        .collect();
                    runs.into_iter().map(|r| r.join().unwrap()).collect()
                });
                for (i, s) in rig.steps().iter().enumerate() {
                    let mut ks: Vec<usize> =
                        s.holding.iter().flatten().map(|who| whose[who]).collect();
                    ks.sort_unstable();
                    ks.dedup();
                    assert!(ks.len() <= 1, "seed {seed}: step {i} holds clients {ks:?}");
                }
                for (i, got) in outcomes.iter().enumerate() {
                    if let Err(e) = got {
                        assert!(
                            drawn[i].3.is_some() && e.downcast_ref::<Cancelled>().is_some(),
                            "seed {seed}: request {i}: {e:#}"
                        );
                    }
                }
                rig.empty(&format!("seed {seed}"));
            }
        },
    );
}

/// Ten thousand requests, each of a drawn length, budget and route, every
/// caller leaving at a drawn read of `alive` before its last token (in the
/// line, in its prompt, or mid-answer), sixteen at a time over 8 lanes and
/// pages for about eight requests: **every one of them ends cancelled**,
/// counted; the stand-in checks after each release that the lane is free and
/// its pages back and clean, and every page held once at every step; after
/// the last one every lane and page is free and no page holds a client's
/// byte; every request opened was released, and every release checked. A
/// failure is a cancel that keeps its lane or pages, a page handed to two
/// lanes, or a page freed with a client's data in it.
#[test]
fn ten_thousand_cancels_leave_every_lane_and_page_free() {
    within(
        300 * deep() as u64,
        "ten_thousand_cancels_leave_every_lane_and_page_free",
        || {
            let total = 10_000 * deep();
            let rig = Rig::wide(Fake::new(8, 24, 512, 64));
            let next = AtomicUsize::new(0);
            let left = AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for w in 0..16u64 {
                    let (model, next, left) = (&rig.model, &next, &left);
                    scope.spawn(move || {
                        let mut rng = crate::prop_kit_tests::Rng::new(0xA1_1660_2000 + w);
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= total {
                                break;
                            }
                            let len = rng.between(1, 300);
                            let max = rng.between(1, 30);
                            let sampled = rng.chance(1, 3).then(|| rng.next());
                            // Before its last token: `alive` is read once
                            // before each token, and more while it waits.
                            let mut sink = Leaves::after(rng.below(max));
                            let got = model.generate_turn_as(
                                client(0),
                                &prompt_of(i as u64, len).as_str().into(),
                                &params(max, sampled),
                                None,
                                &mut sink,
                            );
                            match got {
                                Ok(c) => {
                                    panic!("request {i} answered ({} tokens)", c.completion_tokens)
                                }
                                Err(e) => {
                                    assert!(
                                        e.downcast_ref::<Cancelled>().is_some(),
                                        "request {i}: {e:#}"
                                    );
                                    left.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    });
                }
            });
            let cancelled = left.load(Ordering::Relaxed);
            assert_eq!(cancelled, total, "requests cancelled");
            rig.empty(&format!("after {total} requests, {cancelled} cancelled"));
            let released: usize = rig.steps().iter().map(|s| s.released.len()).sum();
            let opened = rig.opened().len();
            let checked = rig.checked.load(Ordering::SeqCst);
            assert_eq!(
                (released, checked),
                (opened, opened),
                "every request opened released, every release checked"
            );
        },
    );
}

/// What the step thread over `fake` does with requests sent to it by hand,
/// each step let through by the test.
struct Hand {
    to: Sender<In>,
    gate: Sender<()>,
    seen: Arc<Mutex<Vec<FakeStep>>>,
    /// Each request's departure, as its session would publish it.
    gone: Mutex<Vec<(u64, Gone)>>,
    /// The departures the stand-in watches the locks of ([`Hand::watch`]).
    watched: Arc<Mutex<Vec<Gone>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Hand {
    fn new(fake: Fake) -> Self {
        let line = Line::of(fake.shape.lanes);
        Self::over(fake, None, line)
    }

    /// [`Hand::new`] with the line `line`.
    fn lined(fake: Fake, line: Line) -> Self {
        Self::over(fake, None, line)
    }

    /// [`Hand::new`], and the thread's gate between its channel found empty
    /// and the step it then engages ([`Engaging`]).
    fn watched(fake: Fake) -> (Self, Engaging) {
        let (gate, engaging) = Engaging::gate();
        let line = Line::of(fake.shape.lanes);
        (Self::over(fake, Some(gate), line), engaging)
    }

    fn over(mut fake: Fake, before: Option<BeforeEngaging>, line: Line) -> Self {
        let (gate, gated) = std::sync::mpsc::channel();
        fake.gate = Some(gated);
        let (seen, watched_locks) = (fake.seen.clone(), fake.watched.clone());
        let (to, from) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            let mut fake = fake;
            watched(before);
            lanes_then_scrub(&mut fake, &from, line, Arc::default());
        });
        Self {
            to,
            gate,
            seen,
            gone: Mutex::default(),
            watched: watched_locks,
            thread: Some(thread),
        }
    }

    fn join(&self, id: u64, len: usize, budget: usize, mode: Mode) -> Receiver<Out> {
        self.join_as(client(0), id, len, budget, mode)
    }

    /// A request of one token of client `of`.
    fn ask(&self, of: usize, id: u64, len: usize) -> Receiver<Out> {
        self.join_as(client(of), id, len, 1, Mode::Device)
    }

    fn join_as(
        &self,
        key: BatchKey,
        id: u64,
        len: usize,
        budget: usize,
        mode: Mode,
    ) -> Receiver<Out> {
        let (out, from) = std::sync::mpsc::channel();
        let ids: Vec<u32> = (0..len as u32)
            .map(|i| (i * 7 + id as u32) % WORDS as u32)
            .collect();
        // A place of a line of its own, and a session that takes no word.
        let place = Place::take(&Arc::default(), 1).expect("a place");
        let gone = Gone::default();
        self.gone.lock().unwrap().push((id, gone.clone()));
        self.to
            .send(In::Join {
                id,
                place,
                key,
                prompt: wiped::buf(&ids),
                mode,
                budget,
                taken: Arc::default(),
                gone,
                out,
            })
            .unwrap();
        from
    }

    /// Lets one step run, and waits until the stand-in has seen it.
    fn step(&self) -> FakeStep {
        let before = self.seen.lock().unwrap().len();
        self.gate.send(()).unwrap();
        for _ in 0..2000 {
            if let Some(s) = self.seen.lock().unwrap().get(before) {
                return s.clone();
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("step {before} not seen");
    }

    fn release(&self, id: u64) {
        self.to.send(In::Release { id }).unwrap();
    }

    /// The caller of request `id` leaves, as its session tells the thread:
    /// its departure published, then its release sent.
    fn depart(&self, id: u64) {
        for (_, gone) in self.gone.lock().unwrap().iter().filter(|(of, _)| *of == id) {
            gone.publish();
        }
        self.release(id);
    }

    /// From now on the stand-in notes, as it takes each step and each open,
    /// whether the lock of request `id` is held ([`Gone::held`]).
    fn watch(&self, id: u64) {
        let gone = self.gone.lock().unwrap();
        let mut watched = self.watched.lock().unwrap();
        watched.extend(
            gone.iter()
                .filter(|(of, _)| *of == id)
                .map(|(_, g)| g.clone()),
        );
    }

    /// The caller of request `id` publishes its departure, on a thread of
    /// its own: the publication may wait. The thread's result is the instant
    /// the publication was over.
    fn publishing(&self, id: u64) -> std::thread::JoinHandle<Instant> {
        let gone: Vec<Gone> = self
            .gone
            .lock()
            .unwrap()
            .iter()
            .filter(|(of, _)| *of == id)
            .map(|(_, gone)| gone.clone())
            .collect();
        std::thread::spawn(move || {
            for gone in gone {
                gone.publish();
            }
            Instant::now()
        })
    }

    fn inspect(&self) -> Inspected {
        let (to, from) = std::sync::mpsc::channel();
        self.to.send(In::Inspect(to)).unwrap();
        from.recv_timeout(Duration::from_secs(10)).unwrap()
    }
}

impl Drop for Hand {
    fn drop(&mut self) {
        let (gone, _) = std::sync::mpsc::channel();
        drop(std::mem::replace(&mut self.to, gone));
        // A step waiting at the gate is let through, and those a failed
        // test left to run before the thread reads that its channel closed.
        for _ in 0..64 {
            let _ = self.gate.send(());
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The test's side of the step thread's gate ([`BeforeEngaging`]): once
/// armed, the thread stops at the gate's place, says so, and waits to be
/// let go. Armed by [`Engaging::arm`], the place is between its channel
/// found empty and the step it then engages, before any look.
struct Engaging {
    armed: Arc<std::sync::atomic::AtomicU8>,
    held: Receiver<()>,
    go: Sender<()>,
}

impl Engaging {
    /// A gate for a step thread, and the test's side of it.
    fn gate() -> (BeforeEngaging, Self) {
        let armed = Arc::new(std::sync::atomic::AtomicU8::new(0));
        let (at, held) = std::sync::mpsc::channel();
        let (go, gone) = std::sync::mpsc::channel();
        let gate = BeforeEngaging {
            armed: armed.clone(),
            at,
            go: gone,
        };
        (gate, Self { armed, held, go })
    }

    /// From its next pass on, the thread stops at the gate, before its
    /// looks.
    fn arm(&self) {
        self.armed.store(GATE_BEFORE_THE_LOOK, Ordering::SeqCst);
    }

    /// From now on, the thread stops once it has looked at the requests of
    /// a step, before it launches that step.
    fn arm_before_the_launch(&self) {
        self.armed.store(GATE_BEFORE_THE_LAUNCH, Ordering::SeqCst);
    }

    /// From now on, the thread stops once it has looked at the head of the
    /// line, before it opens that request.
    fn arm_before_the_open(&self) {
        self.armed.store(GATE_BEFORE_THE_OPEN, Ordering::SeqCst);
    }

    /// Waits until the thread is held at the gate: its channel found empty,
    /// nothing engaged yet.
    fn held(&self) {
        self.held
            .recv_timeout(Duration::from_secs(5))
            .expect("the thread never reached its gate");
    }

    /// Lets the thread go on to its next pass, where it stops again.
    fn go(&self) {
        self.go.send(()).unwrap();
    }

    /// Lets the thread go on, and through the gate from now on.
    fn pass(&self) {
        self.armed.store(0, Ordering::SeqCst);
        self.go.send(()).unwrap();
    }
}

/// The test's side of the stand-in's hold of a step once it is checked and
/// staged, before it is submitted ([`Fake::hold_staged`]).
struct Staged {
    held: Receiver<()>,
    go: Sender<()>,
}

impl Staged {
    /// Waits until the stand-in holds the step, checked and staged.
    fn held(&self) {
        self.held
            .recv_timeout(Duration::from_secs(5))
            .expect("the stand-in never held a staged step");
    }

    /// Lets the stand-in submit the step.
    fn pass(&self) {
        self.go.send(()).unwrap();
    }
}

/// The test's side of the stand-in's hold of a failed step in its scrub
/// ([`Fake::fail_submission`]).
struct Scrubbing {
    held: Receiver<()>,
    go: Sender<()>,
}

impl Scrubbing {
    /// Waits until the stand-in holds the failed step in its scrub.
    fn held(&self) {
        self.held
            .recv_timeout(Duration::from_secs(5))
            .expect("the stand-in never held a failed step in its scrub");
    }

    /// Lets the scrub end, and the step return its error.
    fn pass(&self) {
        self.go.send(()).unwrap();
    }
}

/// The next message of a session within five seconds.
fn got(from: &Receiver<Out>) -> Out {
    from.recv_timeout(Duration::from_secs(5))
        .expect("no message for the session")
}

/// The session is told it holds its lane and pages, before any output.
fn opened(from: &Receiver<Out>) {
    assert!(
        matches!(got(from), Out::Opened),
        "a session's first message is not that it was opened"
    );
}

/// Waits until `done` holds, ten seconds at most.
fn until(what: &str, done: impl Fn() -> bool) {
    let bound = Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(Instant::now() < bound, "{what}: not after 10 s");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// [`until`] on a runtime: the requests the test sent go on meanwhile.
async fn in_time(what: &str, done: impl Fn() -> bool) {
    let bound = Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(Instant::now() < bound, "{what}: not after 10 s");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

/// A release in each state of a request: waiting for its lane, between two
/// chunks of its prompt, decoding, and its budget spent (by the thread
/// itself, at the step after its last token). Each
/// is told `Released` once the engine freed its lane, gets no step after
/// (no chunk, no row), and its pages go back; with nothing to step, the
/// thread runs no step. A failure is a release kept waiting for a step that
/// never comes, a chunk or a row after it, or pages kept.
#[test]
fn a_release_in_every_state_frees_its_lane_and_pages() {
    // One lane, four pages: B waits behind A.
    let h = Hand::new(Fake::new(1, 4, 512, 64));
    let a = h.join(1, 150, 10, Mode::Device);
    let b = h.join(2, 10, 4, Mode::Device);
    // A holds the lane and is told so before any step; B is told nothing.
    opened(&a);
    let first = h.step();
    assert_eq!(first.chunk, Some((0, 0, 64, false)));
    // B released while it waits; A between its first and second chunks.
    h.release(2);
    h.release(1);
    // The step built before the releases were read may still run A's
    // second chunk; the one after releases A, with no chunk.
    let mut s = h.step();
    if s.released.is_empty() {
        assert_eq!(s.chunk, Some((0, 64, 64, false)), "{s:?}");
        s = h.step();
    }
    assert_eq!(s.released, [0], "{s:?}");
    assert!(
        s.chunk.is_none(),
        "a chunk in the step of the release: {s:?}"
    );
    assert!(matches!(got(&b), Out::Released(Ok(()))));
    assert!(matches!(got(&a), Out::Released(Ok(()))));
    let i = h.inspect();
    assert_eq!((i.waiting, i.lanes_held, i.pages.1), (0, 0, 4), "{i:?}");
    // Decoding: C gets its first word, then one more, then is released.
    let c = h.join(3, 10, 30, Mode::Device);
    opened(&c);
    let s = h.step();
    assert_eq!(s.chunk, Some((0, 0, 10, true)));
    assert!(matches!(got(&c), Out::Word(_)));
    assert_eq!(h.step().rows, [0]);
    assert!(matches!(got(&c), Out::Word(_)));
    h.release(3);
    let mut s = h.step();
    if s.released.is_empty() {
        assert!(matches!(got(&c), Out::Word(_)));
        s = h.step();
    }
    assert_eq!(s.released, [0], "{s:?}");
    assert!(s.rows.is_empty(), "a row in the step of the release: {s:?}");
    assert!(matches!(got(&c), Out::Released(Ok(()))));
    // Its budget spent: D's budget of 2 given, its lane released at the
    // next step with no word from its session (finding 1), then nothing to
    // step: the thread waits and answers (a step would hold it at the gate).
    let d = h.join(4, 10, 2, Mode::Device);
    opened(&d);
    h.step();
    assert!(matches!(got(&d), Out::Word(_)));
    h.step();
    assert!(matches!(got(&d), Out::Word(_)));
    let s = h.step();
    assert_eq!((s.released.as_slice(), s.rows.len()), (&[0][..], 0));
    assert!(matches!(got(&d), Out::Released(Ok(()))));
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(h.inspect().steps, h.seen.lock().unwrap().len() as u64);
    // Its session's own release, after: nothing more happens.
    h.release(4);
    let i = h.inspect();
    assert_eq!((i.waiting, i.lanes_held, i.pages.1), (0, 0, 4), "{i:?}");
    assert!(i.no_client_data, "{i:?}");
}

/// A row with no finite maximum fails its request alone: it is told the
/// fixed text, its lane is released at the next step whatever its session
/// does, and the request beside it keeps its answer. A failure is a failed
/// lane fed again (the engine refuses it, the batch stops), a neighbour
/// failed with it, or the lane kept.
#[test]
fn a_failed_row_fails_its_request_alone_and_frees_its_lane() {
    within(
        30 * deep() as u64,
        "a_failed_row_fails_its_request_alone_and_frees_its_lane",
        || {
            let mut fake = Fake::new(4, 16, 512, 64);
            // Token 63 (`t63`) in a prompt: no finite maximum at its third row.
            fake.nan_on = Some(63);
            let rig = Rig::new(fake);
            // A prompt without `t63`.
            let healthy = prompt_of(3, 40).replace("t63", "t62");
            let alone = rig
                .model
                .generate_turn_as(
                    client(0),
                    &healthy.as_str().into(),
                    &params(12, None),
                    None,
                    &mut NoSink,
                )
                .unwrap();
            let (sick, fine) = std::thread::scope(|scope| {
                let sick = scope.spawn(|| {
                    rig.model.generate_turn_as(
                        client(0),
                        &"t63 t1 t2".into(),
                        &params(12, None),
                        None,
                        &mut NoSink,
                    )
                });
                let fine = scope.spawn(|| {
                    rig.model.generate_turn_as(
                        client(0),
                        &healthy.as_str().into(),
                        &params(12, None),
                        None,
                        &mut NoSink,
                    )
                });
                (sick.join().unwrap(), fine.join().unwrap())
            });
            let e = sick.unwrap_err();
            assert_eq!(format!("{e:#}"), FAILED);
            assert_eq!(fine.unwrap().text, alone.text);
            rig.empty("after a failed request");
        },
    );
}

/// A step that fails stops the batch: every request in it is told the one
/// fixed text, every request waiting is told the model is out of service
/// (invariant 9: nothing of it was computed, its caller may
/// send it to another node), the lanes are cleared, and a request sent
/// after is told it is out of service too. A failure is a request left
/// waiting for a batch that stopped, or the engine's text reaching a
/// request.
#[test]
fn a_step_that_fails_stops_every_request_and_clears_the_lanes() {
    within(
        30 * deep() as u64,
        "a_step_that_fails_stops_every_request_and_clears_the_lanes",
        || {
            let mut fake = Fake::new(2, 16, 512, 64);
            fake.fail_at = Some((3, "the device is gone (token 1234)"));
            let rig = Rig::new(fake);
            let outcomes: Vec<anyhow::Result<Completion>> = std::thread::scope(|scope| {
                let runs: Vec<_> = (0..4)
                    .map(|i| {
                        let model = &rig.model;
                        scope.spawn(move || {
                            model.generate_turn_as(
                                client(0),
                                &prompt_of(i, 30).as_str().into(),
                                &params(40, None),
                                None,
                                &mut NoSink,
                            )
                        })
                    })
                    .collect();
                runs.into_iter().map(|r| r.join().unwrap()).collect()
            });
            // Two lanes: the requests opened by then were in the failed
            // step, the others waited (or their join was still unread).
            let (mut stopped, mut out) = (0, 0);
            for o in &outcomes {
                let e = o.as_ref().unwrap_err();
                if e.downcast_ref::<OutOfService>().is_some() {
                    out += 1;
                } else {
                    assert_eq!(format!("{e:#}"), STOPPED);
                    stopped += 1;
                }
            }
            assert_eq!(stopped + out, 4);
            assert!((1..=2).contains(&stopped), "{stopped} told the stop");
            assert_eq!(
                stopped,
                rig.opens.lock().unwrap().len(),
                "a request told the stop that no launch held"
            );
            let late = rig
                .model
                .generate_turn_as(client(0), &"t1".into(), &params(2, None), None, &mut NoSink)
                .unwrap_err();
            assert!(late.downcast_ref::<OutOfService>().is_some(), "{late:#}");
            assert!(rig.model.out_of_service());
            assert!(rig.model.inspect().is_none(), "the thread still runs");
            assert_eq!(rig.scrubs.load(Ordering::SeqCst), 1);
        },
    );
}

/// SECURITY: the TD's log, which the host reads, says that an open, a step or
/// the clear after it failed, and withholds the engine's text, which may name
/// a value of a request. A failure is that text in the log of whoever plugs
/// an engine of its own into the batch.
#[test]
fn a_stop_quotes_no_text_of_the_engine_in_the_log() {
    const MARKER: &str = "the device is gone (token 0x5eed)";
    let of = "session_batch::tests::a_stop_quotes_no_text_of_the_engine_in_the_log";
    if let Some(case) = crate::server::tests::child_case() {
        let mut fake = Fake::new(2, 16, 512, 64);
        fake.scrub_fails = Some(MARKER);
        match case.as_str() {
            "open" => fake.open_fails = Some((0, MARKER)),
            _ => fake.fail_at = Some((3, MARKER)),
        }
        let rig = Rig::new(fake);
        let e = rig
            .model
            .generate_turn_as(
                client(0),
                &"t1".into(),
                &params(40, None),
                None,
                &mut NoSink,
            )
            .unwrap_err();
        assert_eq!(format!("{e:#}"), STOPPED);
        return;
    }
    for (case, said) in [
        ("open", "an open the engine allowed failed: "),
        ("step", "a step failed: "),
    ] {
        let journal = crate::server::tests::journal_of(of, case);
        for said in [said, "lanes were not cleared: "] {
            let said = format!("{said}{}", crate::backend::WITHHELD);
            assert_eq!(journal.matches(&said).count(), 1, "{said}: {journal}");
        }
        assert!(
            !journal.contains(MARKER),
            "{case}: the log quotes the engine"
        );
    }
}

/// Requests whose pages are not free wait at the head of the line, in the
/// order they came, and are all served as the answers before them end: with
/// pages for one of them at a time, six sent together get their first
/// chunks one after another, each after the release of the one before, and
/// none hangs. A failure is a request that overtakes the line, one opened
/// past the pages, or one never served.
#[test]
fn requests_past_the_free_pages_wait_their_turn_and_are_all_served() {
    // Four lanes, three pages; each request writes 200 to 384 positions: two
    // or three pages, so one runs at a time.
    let rig = Arc::new(Rig::new(Fake::new(4, 3, 512, 64)));
    let r = rig.clone();
    let outcomes = within(60, "six requests past the pages", move || {
        std::thread::scope(|scope| {
            let runs: Vec<_> = (0..6u64)
                .map(|i| {
                    let model = &r.model;
                    // Each is sent once the thread has read the join of the
                    // one before: the order they joined in is their index,
                    // whatever the scheduler does with their threads.
                    until("the join of the request before", || {
                        model.inspect().is_some_and(|seen| seen.joins == i)
                    });
                    scope.spawn(move || {
                        model.generate_turn_as(
                            client(0),
                            &prompt_of(50 + i, 190).as_str().into(),
                            &params(20 + 40 * (i as usize % 2), None),
                            None,
                            &mut NoSink,
                        )
                    })
                })
                .collect();
            runs.into_iter()
                .map(|r| r.join().unwrap().map(|c| c.completion_tokens))
                .collect::<Vec<_>>()
        })
    });
    for (i, o) in outcomes.iter().enumerate() {
        assert_eq!(
            o.as_ref().ok(),
            Some(&(20 + 40 * (i as u32 % 2))),
            "request {i}"
        );
    }
    // Who each step held: never two at once, and in the order they came.
    let tokenizer = crate::stepped::tests::tokenizer(WORDS);
    let first: Vec<Vec<u32>> = (0..6u64)
        .map(|i| {
            let ids =
                crate::prompt::encode(&tokenizer, &prompt_of(50 + i, 190).as_str().into()).unwrap();
            ids[..64].to_vec()
        })
        .collect();
    let mut order = Vec::new();
    for s in rig.steps() {
        let held: Vec<&Vec<u32>> = s.holding.iter().flatten().collect();
        assert!(held.len() <= 1, "two requests on three pages");
        if let Some(w) = held.first() {
            let i = first.iter().position(|f| f == *w).unwrap();
            if order.last() != Some(&i) {
                order.push(i);
            }
        }
    }
    assert_eq!(order, [0, 1, 2, 3, 4, 5]);
    rig.empty("after six requests one at a time");
}

/// A request no engine of this shape holds (prompt and budget past the
/// class) is refused, 413, before the thread hears of it; one the engine
/// still cannot open with every lane free (its book disagreeing with the
/// class) is refused by the thread at the head of the line, never kept
/// waiting; the requests behind it are served. A failure is a request
/// waiting for pages that cannot come.
#[test]
fn a_request_past_what_the_engine_holds_is_refused_never_kept_waiting() {
    let rig = Rig::new(Fake::new(2, 4, 512, 64));
    let over = rig
        .model
        .generate_turn_as(
            client(0),
            &prompt_of(9, 500).as_str().into(),
            &params(13, None),
            None,
            &mut NoSink,
        )
        .unwrap_err();
    assert!(over.downcast_ref::<OverClass>().is_some(), "{over:#}");
    assert_eq!(
        crate::server::generate_error(over).0,
        axum::http::StatusCode::PAYLOAD_TOO_LARGE
    );
    let i = rig.model.inspect().unwrap();
    assert_eq!((i.joins, i.steps), (0, 0), "the thread heard of it: {i:?}");
    // An engine that opens at most 100 positions, under a class of 512.
    let mut fake = Fake::new(2, 4, 512, 64);
    fake.holds_at_most = Some(100);
    let rig = Arc::new(Rig::new(fake));
    let r = rig.clone();
    let (big, small) = within(20, "a request the engine cannot open", move || {
        std::thread::scope(|scope| {
            let big = scope.spawn(|| {
                r.model.generate_turn_as(
                    client(0),
                    &prompt_of(10, 200).as_str().into(),
                    &params(8, None),
                    None,
                    &mut NoSink,
                )
            });
            std::thread::sleep(Duration::from_millis(20));
            let small = scope.spawn(|| {
                r.model.generate_turn_as(
                    client(0),
                    &prompt_of(11, 20).as_str().into(),
                    &params(8, None),
                    None,
                    &mut NoSink,
                )
            });
            (big.join().unwrap(), small.join().unwrap())
        })
    });
    let e = big.unwrap_err();
    let refused = e.downcast_ref::<OverClass>().expect("an OverClass");
    assert_eq!((refused.max_tokens, refused.class), (8, 512));
    assert_eq!(small.unwrap().completion_tokens, 8);
    rig.empty("after a refusal at the head of the line");
}

/// An engine whose book and the thread's disagree (it says a lane is free
/// that the thread holds a request on, and takes an open of it) stops the
/// batch, every request told the fixed text: never two requests on one
/// lane, whatever the engine allows.
#[test]
fn an_engine_that_names_a_held_lane_stops_the_batch() {
    let mut fake = Fake::new(2, 8, 512, 64);
    // From the start, the engine says lane 0 is free.
    fake.lie_lane = Some(0);
    let h = Hand::new(fake);
    let a = h.join(1, 10, 30, Mode::Device);
    opened(&a);
    h.step();
    assert!(matches!(got(&a), Out::Word(_)));
    let b = h.join(2, 10, 30, Mode::Device);
    // A step built before B was read may run (one more word for A); then B
    // is told lane 0.
    h.gate.send(()).unwrap();
    loop {
        match got(&a) {
            Out::Word(_) => {}
            Out::Stopped => break,
            _ => panic!("A told something else than a word or the stop"),
        }
    }
    // B waited at the head of the line: nothing of it was launched.
    assert!(matches!(got(&b), Out::OutOfService));
}

/// A lane its release does not free stops the batch: the request it held
/// and every other is told the fixed text, never told it was released, and
/// no request is opened on that lane again. A failure is a release told
/// before the engine freed the lane, or a lane handed out twice.
#[test]
fn a_lane_its_release_does_not_free_stops_the_batch() {
    within(30, "a lane not freed", || {
        let mut fake = Fake::new(2, 16, 512, 64);
        fake.stuck = Some(0);
        let rig = Rig::new(fake);
        let first = rig
            .model
            .generate_turn_as(
                client(0),
                &"t1 t2".into(),
                &params(3, None),
                None,
                &mut NoSink,
            )
            .unwrap_err();
        assert_eq!(format!("{first:#}"), STOPPED);
        let late = rig
            .model
            .generate_turn_as(client(0), &"t3".into(), &params(3, None), None, &mut NoSink)
            .unwrap_err();
        assert!(late.downcast_ref::<OutOfService>().is_some(), "{late:#}");
        assert_eq!(rig.scrubs.load(Ordering::SeqCst), 1);
    });
}

/// An answer whose own thread panics mid-way gives its lane and pages back
/// as it unwinds (its session's `Drop`), the panic is its caller's, and the
/// next request is served. The answer samples: its lane picks on the host
/// and waits for a token its session will never hand over, under a reader's
/// bound no clock reaches, so that nothing but that `Drop` releases it (a
/// lane that picks on the device runs to its last token and is released by
/// itself). A failure is a lane kept by an answer that never finished: the
/// next request waits its two seconds in the line and is refused.
#[test]
fn an_answer_whose_thread_panics_gives_its_lane_back() {
    within(30, "an answer whose thread panics", || {
        let line = Line {
            wait: Duration::from_secs(2),
            reader: Duration::MAX,
            ..Line::of(1)
        };
        let rig = Rig::with_line(Fake::new(1, 8, 512, 64), line);
        rig.model.answer_panics_at(3);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            rig.model.generate_turn_as(
                client(0),
                &prompt_of(7, 30).as_str().into(),
                &params(20, Some(11)),
                None,
                &mut NoSink,
            )
        }));
        assert_eq!(rig.opens.lock().unwrap()[0].2, Mode::Host);
        assert!(panicked.is_err(), "the answer's thread did not panic");
        rig.model.answer_panics_at(0);
        let next = rig
            .model
            .generate_turn_as(
                client(0),
                &prompt_of(8, 30).as_str().into(),
                &params(5, None),
                None,
                &mut NoSink,
            )
            .unwrap();
        assert_eq!(next.completion_tokens, 5);
        rig.empty("after an answer whose thread panicked");
    });
}

/// A caller whose sink panics mid-way, on the caller's own thread: the
/// answer's thread hears that nobody takes its text any more and ends the
/// request, its lane and pages given back; the panic is the caller's, and
/// the next request is served. The answer samples, under a reader's bound
/// no clock reaches: its lane waits for a token, and nothing but the
/// request's own end releases it. A failure is a lane kept by an answer
/// whose caller is gone: the next request waits its two seconds in the
/// line and is refused.
#[test]
fn a_request_that_panics_gives_its_lane_back() {
    within(30, "a request that panics", || {
        struct Panics(usize);
        impl TokenSink for Panics {
            fn started(&mut self) -> ControlFlow<()> {
                ControlFlow::Continue(())
            }
            fn delta(&mut self, _: &str) -> ControlFlow<()> {
                self.0 += 1;
                assert!(self.0 < 3, "the caller's sink panics at its third piece");
                ControlFlow::Continue(())
            }
            fn alive(&self) -> bool {
                true
            }
        }
        // One lane: the next request is served only once the lane is back.
        let line = Line {
            wait: Duration::from_secs(2),
            reader: Duration::MAX,
            ..Line::of(1)
        };
        let rig = Rig::with_line(Fake::new(1, 8, 512, 64), line);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            rig.model.generate_turn_as(
                client(0),
                &prompt_of(7, 30).as_str().into(),
                &params(20, Some(11)),
                None,
                &mut Panics(0),
            )
        }));
        assert_eq!(rig.opens.lock().unwrap()[0].2, Mode::Host);
        assert!(panicked.is_err(), "the sink did not panic");
        let next = rig
            .model
            .generate_turn_as(
                client(0),
                &prompt_of(8, 30).as_str().into(),
                &params(5, None),
                None,
                &mut NoSink,
            )
            .unwrap();
        assert_eq!(next.completion_tokens, 5);
        rig.empty("after a request that panicked");
    });
}

/// Runs `test` on a runtime of its own, bounded to `secs` (the timer built
/// inside the runtime), then shuts the runtime down within a second whether
/// the test returned or panicked, and passes the panic on.
fn on_a_runtime(secs: u64, test: impl std::future::Future<Output = ()>) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rt.block_on(async { tokio::time::timeout(Duration::from_secs(secs), test).await })
    }));
    rt.shutdown_timeout(Duration::from_secs(1));
    match ran {
        Ok(done) => done.unwrap_or_else(|_| panic!("the test's requests not done in {secs} s")),
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

async fn busy_past_the_lanes() {
    use crate::server::{Admission, Serving};
    let mut fake = Fake::new(2, 16, 512, 64);
    fake.delay = Duration::from_millis(20);
    let rig = Rig::new(fake);
    let opens = rig.opens.clone();
    let serving = Serving {
        admission: Admission::cloud_lanes(Some(2)),
        batch_client: Some([5u8; 32]),
        ..crate::server::tests::short_tick()
    };
    let addr = crate::server::tests::spawn_serving_lanes(Box::new(rig.model), serving, 2).await;
    let client = reqwest::Client::new();
    let ask = |max: u32| {
        let client = client.clone();
        async move {
            let asked = std::time::Instant::now();
            let r = client
                .post(format!("http://{addr}/v1/chat/completions"))
                .json(&serde_json::json!({
                    "messages": [{"role": "user", "content": "t1 t2 t3"}],
                    "max_tokens": max,
                }))
                .send()
                .await
                .unwrap();
            let status = r.status().as_u16();
            let retry = r.headers().get("retry-after").cloned();
            let body: serde_json::Value = r.json().await.unwrap();
            (status, retry, body, asked.elapsed())
        }
    };
    let bound = Duration::from_secs(30);
    // Both hold their lanes, for 60 steps of 20 ms, when the third is asked:
    // read from the stand-in's opens, whatever the host's load.
    let (a, b) = (tokio::spawn(ask(60)), tokio::spawn(ask(60)));
    in_time("both requests in their lanes", || {
        opens.lock().unwrap().len() == 2
    })
    .await;
    let (status, retry, body, took) = ask(1).await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(retry.as_ref().map(|v| v.as_bytes()), Some(&b"5"[..]));
    assert_eq!(body["error"]["code"], crate::server::BUSY_CODE, "{body}");
    assert!(took < Duration::from_millis(150), "busy after {took:?}");
    for t in [a, b] {
        let (status, _, body, _) = tokio::time::timeout(bound, t)
            .await
            .expect("an answer")
            .unwrap();
        assert_eq!(status, 200, "{body}");
    }
    let (status, _, body, _) = tokio::time::timeout(bound, ask(2))
        .await
        .expect("the next answer");
    assert_eq!(status, 200, "{body}");
}

/// A caller whose reader stalls: its first piece of text is taken, the next
/// one waits until `go` is sent (30 s at most).
struct Stalls {
    pieces: usize,
    go: Receiver<()>,
}

impl TokenSink for Stalls {
    fn started(&mut self) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
    fn delta(&mut self, _: &str) -> ControlFlow<()> {
        self.pieces += 1;
        if self.pieces == 2 {
            let _ = self.go.recv_timeout(Duration::from_secs(30));
        }
        ControlFlow::Continue(())
    }
    fn alive(&self) -> bool {
        true
    }
}

/// A caller gone from an instant on.
struct GoneAt(std::time::Instant);

impl TokenSink for GoneAt {
    fn started(&mut self) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
    fn delta(&mut self, _: &str) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
    fn alive(&self) -> bool {
        std::time::Instant::now() < self.0
    }
}

/// Finding 1 of an audit, the controller's decision: a lane gives
/// its pages back as soon as its last token is computed, whatever its
/// caller does with the text. Pages for one request at a time; the first
/// request's reader stalls after its first piece; the second request is
/// served whole while the first one's reader still stalls. A failure is a
/// lane kept until its session reads its last word.
#[test]
fn a_lane_gives_its_pages_back_at_its_last_token_whatever_its_reader_does() {
    within(30, "a stalled reader and a request behind it", || {
        // Two lanes, two pages; each request writes 199 positions: two pages.
        let rig = Arc::new(Rig::new(Fake::new(2, 2, 512, 64)));
        let (go, stalled) = std::sync::mpsc::channel();
        let r = rig.clone();
        let first = std::thread::spawn(move || {
            let mut sink = Stalls {
                pieces: 0,
                go: stalled,
            };
            r.model.generate_turn_as(
                client(0),
                &prompt_of(70, 100).as_str().into(),
                &params(100, None),
                None,
                &mut sink,
            )
        });
        std::thread::sleep(Duration::from_millis(50));
        let (to, done) = std::sync::mpsc::channel();
        let r = rig.clone();
        std::thread::spawn(move || {
            let got = r.model.generate_turn_as(
                client(0),
                &prompt_of(71, 100).as_str().into(),
                &params(100, None),
                None,
                &mut NoSink,
            );
            let _ = to.send(got.map(|c| c.completion_tokens));
        });
        let second = done.recv_timeout(Duration::from_secs(5));
        go.send(()).unwrap();
        assert_eq!(
            second.ok().and_then(Result::ok),
            Some(100),
            "the second request is not served while the first one's reader stalls"
        );
        assert_eq!(first.join().unwrap().unwrap().completion_tokens, 100);
        rig.empty("after a stalled reader");
    });
}

/// What a request that waits for its first token did, as a test saw it, in
/// order.
#[derive(Debug, Clone, Copy)]
enum Looked {
    /// It asked its channel to wait this long for its next look
    /// (`SessionBatchModel::notes_the_look_waits_of_the_next_request`).
    Waits(Duration),
    /// It looked at its caller ([`TokenSink::alive`]), at this instant, and
    /// found it there or gone; `theirs`: its threads' waits for a CPU up to
    /// that instant, as the look read them ([`look_at`]).
    Looks {
        at: Instant,
        there: bool,
        theirs: Theirs,
    },
}

/// The waits for a CPU of the caller's thread and of the request's, up to
/// a look, read before its instant and after it ([`look_at`]): what a
/// failure of the looks' bound names, for whoever reads it, to tell a host
/// whose CPUs were taken from a request late of its own. They decide
/// nothing ([`held_to_its_period`]).
#[derive(Debug, Clone, Copy)]
struct Theirs {
    caller: Reading<Duration>,
    request: Reading<Duration>,
}

/// A look's instant on `clock`, and its threads' waits for a CPU up to it,
/// read by `theirs` (the caller's thread's, the request's) before that
/// instant and after it ([`Reading`]).
fn look_at(
    clock: impl Fn() -> Instant,
    theirs: impl Fn() -> (Duration, Duration),
) -> (Instant, Theirs) {
    let read = Reading::of(clock, theirs);
    let part = |pick: fn((Duration, Duration)) -> Duration| Reading {
        before: pick(read.before),
        at: read.at,
        after: pick(read.after),
    };
    let caller = part(|(caller, _)| caller);
    let request = part(|(_, request)| request);
    (read.at, Theirs { caller, request })
}

/// The instants of the looks among `seen`, in order.
fn looks_of(seen: &[Looked]) -> Vec<Instant> {
    let at = |looked: &Looked| match looked {
        Looked::Looks { at, .. } => Some(*at),
        Looked::Waits(_) => None,
    };
    seen.iter().filter_map(at).collect()
}

/// The time between each of these instants and the next.
fn gaps_of(looks: &[Instant]) -> Vec<Duration> {
    looks
        .windows(2)
        .map(|w| w[1].saturating_duration_since(w[0]))
        .collect()
}

/// What the threads waited for a CPU in each gap among `seen` of two
/// periods or more, said for whoever reads a failure: a host whose CPUs
/// were taken shows there, a request late of its own does not. It decides
/// nothing.
fn cpu_waits_of_the_late_looks(seen: &[Looked]) -> String {
    let looks: Vec<(Instant, Theirs)> = seen
        .iter()
        .filter_map(|looked| match looked {
            Looked::Looks { at, theirs, .. } => Some((*at, *theirs)),
            Looked::Waits(_) => None,
        })
        .collect();
    let late: Vec<String> = looks
        .windows(2)
        .enumerate()
        .filter_map(|(k, w)| {
            let gap = w[1].0.saturating_duration_since(w[0].0);
            let caller = w[1].1.caller.before.saturating_sub(w[0].1.caller.after);
            let request = w[1].1.request.before.saturating_sub(w[0].1.request.after);
            (gap >= CALLER_LOOK_EVERY * 2).then(|| {
                format!(
                    "look {}, {gap:?} after the one before: the caller's thread waited {caller:?} \
                     and the request's {request:?} for a CPU meanwhile",
                    k + 2
                )
            })
        })
        .collect();
    late.join("; ")
}

/// The threads of a request that waits, whose waits for a CPU a failure
/// names ([`Theirs`]).
#[derive(Default)]
struct Threads {
    /// The request's thread, named at its first wait.
    request: std::sync::OnceLock<CpuWaits>,
}

impl Threads {
    /// The instant of a look, made on the caller's thread `me`, and both
    /// threads' waits for a CPU up to it.
    fn now(&self, me: &CpuWaits) -> (Instant, Theirs) {
        let request = || self.request.get().map_or(Duration::ZERO, CpuWaits::so_far);
        look_at(Instant::now, || (me.so_far(), request()))
    }
}

/// The fewest looks the caller of the tests below is there for.
const STAYS: usize = 10;

/// The most looks it is there for, on a host so late that none of them
/// came within two periods of the one before: the test fails then, on that.
const STAYS_AT_MOST: usize = 250;

/// What the host's scheduler may add to the time between two looks of a
/// request that waits (the sheet's tolerance, named here): its thread is
/// woken from its wait of [`CALLER_LOOK_EVERY`], hands the look to its
/// caller's thread, which is woken to make it (`Handed`); each wake may come
/// late on a loaded host. As long as the period itself: a look never comes
/// two periods after the one before.
const LOOK_LATE_AT_MOST: Duration = CALLER_LOOK_EVERY;

/// A host that is late, twice: the caller's thread makes its `look`-th look
/// (the first is 1) `by` after the look was handed to it, and the request's
/// thread begins its `wait`-th wait `by` after it could have.
#[derive(Clone, Copy)]
struct Late {
    look: usize,
    wait: usize,
    by: Duration,
}

/// A request that adds to its period at one look, of its own: its thread
/// waits `by` more before its `wait`-th wait (the first is 1), and nothing
/// tells the test, as when the request's own code waits there; then it
/// waits and looks in its period again. The scenario of the second audit
/// of the tests made to hold on a loaded host (2026-12-20, finding 1).
#[derive(Clone, Copy)]
struct LateOfItsOwn {
    wait: usize,
    by: Duration,
}

/// A caller who leaves at one of its looks ([`TokenSink::alive`]): there at
/// its first [`STAYS`] looks, and after them until one of its looks has come
/// less than two periods after the one before (on a host that makes none
/// late, the first already has); gone at the look after. It notes each look
/// in `seen`, where its request's waits are noted too, with its threads'
/// waits for a CPU up to it (`threads`); at its first look it does what the
/// test gives it to do (`first`).
struct LeavesAtALook {
    seen: Arc<Mutex<Vec<Looked>>>,
    threads: Arc<Threads>,
    first: Box<dyn Fn() + Send>,
    late: Option<Late>,
}

impl TokenSink for LeavesAtALook {
    fn started(&mut self) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
    fn delta(&mut self, _: &str) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
    fn alive(&self) -> bool {
        let me = CpuWaits::of_this_thread();
        let mut looks = looks_of(&self.seen.lock().unwrap());
        if looks.is_empty() {
            (self.first)();
        }
        if let Some(late) = self.late.filter(|late| late.look == looks.len() + 1) {
            std::thread::sleep(late.by);
        }
        let (at, theirs) = self.threads.now(&me);
        looks.push(at);
        let in_its_period = gaps_of(&looks)
            .iter()
            .any(|gap| *gap < CALLER_LOOK_EVERY * 2);
        let there = looks.len() <= STAYS || (!in_its_period && looks.len() < STAYS_AT_MOST);
        let look = Looked::Looks { at, there, theirs };
        self.seen.lock().unwrap().push(look);
        there
    }
}

/// What a request did while it waited in the line behind another's lane,
/// its caller there at its first looks and gone at one of them
/// ([`LeavesAtALook`]): each wait it asked of its channel and each look it
/// made, in order. Given once every other property of the departure is
/// checked. The other request's lane is held by the test, a step at a time
/// (the stand-in's gate): the lane is not free before the test frees it, on
/// whatever host. At the caller's first look the step thread has read the
/// request's join, and holds it in its line behind that lane; the request
/// ends cancelled; one step later the thread has read its release, and it
/// is out of the line while the lane is still the other's; the other
/// request is then answered whole, and the one that left was never opened.
/// With `late`, the host makes one look and one wait late ([`Late`]); with
/// `slow`, the request is late of its own at one wait ([`LateOfItsOwn`]).
/// Not `gated`, the other request's steps go on by themselves, 400 of 2 ms,
/// from before the first look to long after the last, as main's test had
/// them: what a step does to a request in the line shows in its looks.
fn the_looks_of_a_caller_who_leaves(
    gated: bool,
    late: Option<Late>,
    slow: Option<LateOfItsOwn>,
) -> Vec<Looked> {
    let (steps, gate) = std::sync::mpsc::channel();
    let mut fake = Fake::new(1, 16, 512, 64);
    if gated {
        fake.gate = Some(gate);
    } else {
        fake.delay = Duration::from_millis(2);
    }
    let of_the_other = if gated { 8 } else { 400 };
    let rig = Arc::new(Rig::new(fake));
    let r = rig.clone();
    let first = std::thread::spawn(move || {
        r.model.generate_turn_as(
            client(0),
            &prompt_of(74, 10).as_str().into(),
            &params(of_the_other, None),
            None,
            &mut NoSink,
        )
    });
    until("the first request in its lane", || rig.opened().len() == 1);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let threads = Arc::new(Threads::default());
    let (noted, named) = (seen.clone(), threads.clone());
    rig.model
        .notes_the_look_waits_of_the_next_request(move |wait| {
            named.request.get_or_init(CpuWaits::of_this_thread);
            let waits = noted.lock().unwrap().len() / 2 + 1;
            // The request's own, not the test's: nothing tells it.
            if let Some(slow) = slow.filter(|slow| slow.wait == waits) {
                std::thread::sleep(slow.by);
            }
            if let Some(late) = late.filter(|late| late.wait == waits) {
                std::thread::sleep(late.by);
            }
            noted.lock().unwrap().push(Looked::Waits(wait));
        });
    let (go, r) = (steps.clone(), rig.clone());
    let mut caller = LeavesAtALook {
        seen: seen.clone(),
        threads,
        // One step of the other request, and the thread has read the join.
        first: Box::new(move || {
            let step = || {
                if gated {
                    go.send(()).unwrap();
                }
            };
            let i = r.model.inspect_after(step).expect("the thread runs");
            assert_eq!(
                (i.waiting, i.lanes_held),
                (1, 1),
                "the request is not in the line behind the other's lane: {i:?}"
            );
        }),
        late,
    };
    // 33 tokens and 7 asked: 39 positions, which no other request has.
    let left = rig.model.generate_turn_as(
        client(0),
        &prompt_of(75, 33).as_str().into(),
        &params(7, None),
        None,
        &mut caller,
    );
    let e = left.expect_err("answered for a caller gone");
    assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
    // One step more of the other request, and the thread has read the
    // release: out of the line, the lane still the other's.
    let step = || {
        if gated {
            steps.send(()).unwrap();
        }
    };
    let i = rig.model.inspect_after(step).expect("the thread runs");
    assert_eq!(
        (i.waiting, i.lanes_held),
        (0, 1),
        "the request is not out of the line of a lane still held: {i:?}"
    );
    // The lane's other steps, and more: its 8 tokens and its release.
    for _ in 0..if gated { 64 } else { 0 } {
        steps.send(()).unwrap();
    }
    let answered = first.join().unwrap().unwrap().completion_tokens;
    assert_eq!(answered as usize, of_the_other);
    assert!(!rig.opened().contains(&39), "opened: {:?}", rig.opened());
    rig.empty("after a caller who left the line");
    let seen = seen.lock().unwrap();
    seen.clone()
}

/// Holds what a request that waited did (`seen`) to its period, each look
/// one period after the one before.
///
/// What the request asks of its host, every time: it waits once, for
/// [`CALLER_LOOK_EVERY`] exactly, then looks once, in turn, from its first
/// wait to the look that finds its caller gone, which is its last act: no
/// look without its wait, no wait without its look, none of another length,
/// nothing after. Every look comes no sooner than [`CALLER_LOOK_EVERY`]
/// after the one before, and sooner than it and the scheduler's
/// [`LOOK_LATE_AT_MOST`]: the base's own bounds, on the host's clock, word
/// for word; and one of them less than two periods after the one before,
/// the witness the caller waits for ([`LeavesAtALook`]). A failure of the
/// upper bound says what each thread waited for a CPU in each late gap
/// ([`cpu_waits_of_the_late_looks`]), for whoever reads it: it changes
/// nothing of the verdict. These tests run alone, on the host's clock, in
/// their own step of `make ci` ([`host_clock`]).
fn held_to_its_period(seen: &[Looked]) {
    let looks = looks_of(seen);
    let in_turn = seen.chunks(2).enumerate().all(|(k, pair)| match pair {
        [Looked::Waits(wait), Looked::Looks { there, .. }] => {
            *wait == CALLER_LOOK_EVERY && *there == (k + 1 < looks.len())
        }
        _ => false,
    });
    assert!(
        in_turn && looks.len() > STAYS,
        "not one wait of {CALLER_LOOK_EVERY:?} then one look, in turn, to the look that \
         found the caller gone: {seen:?}"
    );
    let gaps = gaps_of(&looks);
    assert!(
        gaps.iter().all(|gap| *gap >= CALLER_LOOK_EVERY),
        "a look sooner than {CALLER_LOOK_EVERY:?} after the one before: {gaps:?}"
    );
    assert!(
        gaps.iter()
            .all(|gap| *gap < CALLER_LOOK_EVERY + LOOK_LATE_AT_MOST),
        "a look later than {CALLER_LOOK_EVERY:?} and the scheduler's \
         {LOOK_LATE_AT_MOST:?} after the one before: {gaps:?} ({})",
        cpu_waits_of_the_late_looks(seen)
    );
    assert!(
        gaps.iter().any(|gap| *gap < CALLER_LOOK_EVERY * 2),
        "not one look of {} came less than two periods of {CALLER_LOOK_EVERY:?} after the \
         one before: {gaps:?}",
        looks.len()
    );
}

/// Finding 5: first come, first served by order of joining, and no request
/// overtakes the head of the line, even one that would fit the pages the
/// head waits for. Step by step: A holds three of four pages; B (two pages)
/// joins, then C (one page, which is free); while A runs, nothing else is
/// opened; once A is released, B is opened, then C. A failure is C opened
/// before B, or before A's pages are back.
#[test]
fn the_line_is_first_come_first_served_and_never_overtaken() {
    let fake = Fake::new(3, 4, 512, 64);
    let opens = fake.opens.clone();
    let h = Hand::new(fake);
    // A: 10 tokens and 300 asked, 309 positions, three pages.
    let a = h.join(1, 10, 300, Mode::Device);
    opened(&a);
    h.step();
    assert!(matches!(got(&a), Out::Word(_)));
    // B: 150 and 100, 249 positions, two pages; C: 10 and 10, one page.
    let b = h.join(2, 150, 100, Mode::Device);
    let c = h.join(3, 10, 10, Mode::Device);
    for _ in 0..4 {
        let s = h.step();
        assert!(
            s.chunk.is_none(),
            "a prompt prefilled while A holds its pages: {s:?}"
        );
    }
    let positions = |o: &Arc<Mutex<Vec<(usize, usize, Mode)>>>| -> Vec<usize> {
        o.lock().unwrap().iter().map(|x| x.1).collect()
    };
    assert_eq!(positions(&opens), [309], "opened while A holds its pages");
    // Neither is told anything while it waits: no `Opened` before its lane.
    assert!(b.try_recv().is_err() && c.try_recv().is_err());
    h.release(1);
    // The step that releases A, then B's and C's opens with the next one.
    let mut steps = 0;
    while positions(&opens).len() < 3 && steps < 6 {
        h.step();
        steps += 1;
    }
    assert_eq!(positions(&opens), [309, 249, 19]);
    opened(&b);
    opened(&c);
}

/// The lane and the offset of the chunk of each of the next `steps` steps.
fn chunks_of(h: &Hand, steps: usize) -> Vec<(usize, usize)> {
    let chunk = |s: FakeStep| s.chunk.expect("a step with no chunk");
    (0..steps)
        .map(|_| chunk(h.step()))
        .map(|(lane, offset, ..)| (lane, offset))
        .collect()
}

/// A prompt of one chunk opened behind one of eight is read at the next
/// step, not after the eight; the long one then goes on where it was. A
/// failure is a short question that waits for a whole document to be read.
#[test]
fn a_short_prompt_is_read_before_the_rest_of_a_long_one() {
    let h = Hand::new(Fake::new(4, 32, 1024, 64));
    let long = h.join(1, 8 * 64, 1, Mode::Device);
    opened(&long);
    // The long prompt's first chunk is under way: the short one joins now.
    let short = h.join(2, 10, 1, Mode::Device);
    assert_eq!(chunks_of(&h, 3), [(0, 0), (1, 0), (0, 64)]);
    opened(&short);
    assert!(matches!(got(&short), Out::Word(_)));
    assert!(long.try_recv().is_err(), "the long prompt is not read yet");
    assert_eq!(
        chunks_of(&h, 6),
        [128, 192, 256, 320, 384, 448].map(|o| (0, o))
    );
    assert!(matches!(got(&long), Out::Word(_)));
}

/// However many short prompts are there, the oldest one has a chunk in
/// every [`OLDEST_EVERY`]. A failure is a long prompt that short ones keep
/// waiting for longer than twice its own chunks.
#[test]
fn the_oldest_prompt_has_its_chunk_whatever_joins() {
    assert_eq!(OLDEST_EVERY, 2);
    let h = Hand::new(Fake::new(16, 64, 1024, 64));
    let long = h.join(1, 8 * 64, 1, Mode::Device);
    opened(&long);
    let short: Vec<_> = (2..14).map(|id| h.join(id, 10, 1, Mode::Device)).collect();
    let lanes: Vec<usize> = chunks_of(&h, 20).iter().map(|c| c.0).collect();
    // One chunk left, as the short ones: the oldest of equals goes first.
    let beside = [0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 0];
    assert_eq!(lanes[..14], beside);
    assert_eq!(lanes[14..], [7, 8, 9, 10, 11, 12]);
    for from in std::iter::once(&long).chain(&short[..12]) {
        while !matches!(got(from), Out::Word(_)) {}
    }
}

/// Whatever comes and when, lanes used again included, [`OLDEST_EVERY`]
/// chunks in a row never all pass the oldest prompt being read. The stand-in
/// refuses a chunk that does not continue its prompt. A failure is a prompt
/// whose wait has no bound.
#[test]
fn no_arrival_makes_the_oldest_prompt_wait_past_its_turn() {
    const PROMPTS: u64 = 40;
    for seed in 0..12 {
        let mut rng = crate::prop_kit_tests::Rng::new(0x1793_0000 + seed);
        let h = Hand::new(Fake::new(6, 64, 1024, 64));
        // The chunks left of each prompt sent and not read whole: they open
        // in the order they are sent, so the first is open if any is.
        let mut left = std::collections::BTreeMap::new();
        let (mut callers, mut sent, mut passed) = (Vec::new(), 0, 0);
        while sent < PROMPTS || !left.is_empty() {
            while sent < PROMPTS && (left.is_empty() || rng.below(3) == 0) {
                sent += 1;
                let chunks = rng.between(1, 6);
                callers.push(h.join(sent, chunks * 64 - rng.below(60), 1, Mode::Device));
                left.insert(sent as u32, chunks);
            }
            let step = h.step();
            let Some((lane, ..)) = step.chunk else {
                continue;
            };
            // A prompt's first token is its request's number ([`Hand::join`]).
            let id = step.holding[lane].as_ref().expect("a lane read, not held")[0];
            let oldest = left.keys().next().copied();
            passed = if Some(id) == oldest { 0 } else { passed + 1 };
            assert!(passed < OLDEST_EVERY, "seed {seed}: {id} before {oldest:?}");
            let chunks = left.get_mut(&id).expect("a chunk of a prompt read whole");
            *chunks -= 1;
            if *chunks == 0 {
                left.remove(&id);
            }
        }
    }
}

/// Prompts of as many chunks are read whole, one after the other, in the
/// order they came, one a few tokens shorter than the one before included.
#[test]
fn prompts_of_as_many_chunks_are_read_in_the_order_they_came() {
    let h = Hand::new(Fake::new(4, 32, 1024, 64));
    let first = h.join(1, 3 * 64, 1, Mode::Device);
    opened(&first);
    let _others = [(2, 3 * 64), (3, 3 * 64 - 10)].map(|(id, n)| h.join(id, n, 1, Mode::Device));
    let read = chunks_of(&h, 9);
    let whole = |lane: usize| [0, 64, 128].map(|o| (lane, o));
    assert_eq!(read, [whole(0), whole(1), whole(2)].concat());
}

/// What counts is what is left to read: a prompt of eight chunks with three
/// left is not passed by a new one of three.
#[test]
fn a_prompt_nearly_read_is_not_passed_by_a_new_one_as_long_as_its_rest() {
    let h = Hand::new(Fake::new(4, 32, 1024, 64));
    let _long = h.join(1, 8 * 64, 1, Mode::Device);
    assert_eq!(chunks_of(&h, 5), [0, 64, 128, 192, 256].map(|o| (0, o)));
    let _new = h.join(2, 3 * 64, 1, Mode::Device);
    let rest = [(0, 320), (0, 384), (0, 448), (1, 0), (1, 64), (1, 128)];
    assert_eq!(chunks_of(&h, 6), rest);
}

/// The oldest prompt's caller leaves when its turn is due: it takes no
/// chunk, and the turn is the next oldest's, before a shorter one.
#[test]
fn a_prompt_released_in_its_turn_leaves_it_to_the_next_oldest() {
    let h = Hand::new(Fake::new(8, 64, 1024, 64));
    let long = h.join(1, 8 * 64, 1, Mode::Device);
    opened(&long);
    let short = h.join(2, 10, 1, Mode::Device);
    let _others = [(3, 4 * 64), (4, 10)].map(|(id, n)| h.join(id, n, 1, Mode::Device));
    assert_eq!(chunks_of(&h, 1), [(0, 0)]);
    // The short one's chunk is under way: the next was to be the long one's.
    opened(&short);
    h.release(1);
    let read = [(1, 0), (2, 0), (3, 0), (2, 64), (2, 128), (2, 192)];
    assert_eq!(chunks_of(&h, 6), read);
}

/// A client's prompts are read in the order they have on a new thread,
/// whatever the client before left: here a long prompt whose caller went
/// when its turn was due. A failure is one client's departures read in the
/// order of another's answers.
#[test]
fn the_reading_order_starts_anew_with_another_client() {
    let lengths = |h: &Hand, chunks: usize| {
        let mut read = Vec::new();
        while read.len() < chunks {
            read.extend(h.step().chunk.map(|c| c.2));
        }
        read
    };
    let of_second = |h: &Hand| [(11, 4 * 64), (12, 10), (13, 10)].map(|(id, n)| h.ask(1, id, n));
    let alone = Hand::new(Fake::new(8, 64, 1024, 64));
    let before = alone.join(1, 10, 1, Mode::Device);
    opened(&before);
    let _second = of_second(&alone);
    let expected = lengths(&alone, 7);
    assert_eq!(expected, [10, 10, 64, 10, 64, 64, 64]);

    let h = Hand::new(Fake::new(8, 64, 1024, 64));
    let long = h.join(1, 8 * 64, 1, Mode::Device);
    opened(&long);
    let short = h.join(2, 10, 1, Mode::Device);
    let _second = of_second(&h);
    assert_eq!(lengths(&h, 1), [64]);
    opened(&short);
    h.release(1);
    assert_eq!(lengths(&h, 7), expected);
}

/// Finding 8: a request that asks for no token gets an empty answer at once,
/// with no lane, no page and no step: never a refusal that names a class it
/// fits. A failure is a request of no token refused as past the class.
#[test]
fn a_request_for_no_token_is_answered_empty_without_the_engine() {
    within(10, "a request for no token", || {
        let rig = Rig::new(Fake::new(1, 4, 512, 64));
        let c = rig
            .model
            .generate_turn_as(
                client(0),
                &prompt_of(80, 10).as_str().into(),
                &params(0, None),
                None,
                &mut NoSink,
            )
            .unwrap();
        assert_eq!((c.completion_tokens, c.text.as_str()), (0, ""));
        let i = rig.model.inspect().unwrap();
        assert_eq!((i.joins, i.steps), (0, 0), "{i:?}");
    });
}

// ---- Round 3: the second audit.

/// A caller whose reader takes each piece of text after a pause.
struct Slow(Duration);

impl TokenSink for Slow {
    fn started(&mut self) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
    fn delta(&mut self, _: &str) -> ControlFlow<()> {
        std::thread::sleep(self.0);
        ControlFlow::Continue(())
    }
    fn alive(&self) -> bool {
        true
    }
}

/// A caller that notes each time it is told its request started.
#[derive(Default)]
struct Told {
    started: Vec<Instant>,
}

impl TokenSink for Told {
    fn started(&mut self) -> ControlFlow<()> {
        self.started.push(Instant::now());
        ControlFlow::Continue(())
    }
    fn delta(&mut self, _: &str) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
}

/// One request of client 0 on its own thread: a prompt of `len` words drawn
/// from `seed`, `max` tokens asked, greedy.
fn ask_on_a_thread(
    rig: &Arc<Rig>,
    seed: u64,
    len: usize,
    max: usize,
) -> std::thread::JoinHandle<anyhow::Result<Completion>> {
    let r = rig.clone();
    std::thread::spawn(move || {
        r.model.generate_turn_as(
            client(0),
            &prompt_of(seed, len).as_str().into(),
            &params(max, None),
            None,
            &mut NoSink,
        )
    })
}

/// The first decision on the second audit, at the model: a caller is told
/// its request started ([`TokenSink::started`], the server's 200) only once
/// the request holds its lane and pages, and a request refused before that
/// (the line full, its wait expired, past the class) is never told it
/// started, so that each of these refusals can be an HTTP status. A failure
/// is a start told while the request still waits in the line, or before a
/// refusal.
#[test]
fn a_caller_is_told_it_started_only_once_its_request_holds_its_lane() {
    within(30, "a start told at the open", || {
        // One lane, a line of one place, a wait no request here reaches.
        let mut fake = Fake::new(1, 16, 512, 64);
        fake.delay = Duration::from_millis(3);
        let line = Line {
            at_most: 1,
            ..Line::of(1)
        };
        let rig = Arc::new(Rig::with_line(fake, line));
        // A holds the lane for 100 steps of 3 ms.
        let a = ask_on_a_thread(&rig, 110, 10, 100);
        until("A in its lane, out of the line", || {
            rig.opened().len() == 1 && !rig.model.line_full()
        });
        // B waits behind it: told it started only once A's lane is its own.
        let r = rig.clone();
        let asked = Instant::now();
        let b = std::thread::spawn(move || {
            let mut told = Told::default();
            let got = r.model.generate_turn_as(
                client(0),
                &prompt_of(111, 10).as_str().into(),
                &params(3, None),
                None,
                &mut told,
            );
            (got, told.started)
        });
        until("B in the line", || rig.model.line_full());
        // C finds the line full: refused busy, never told it started.
        let mut told = Told::default();
        let full = rig
            .model
            .generate_turn_as(
                client(0),
                &prompt_of(112, 10).as_str().into(),
                &params(3, None),
                None,
                &mut told,
            )
            .expect_err("a request past the line served");
        assert!(full.downcast_ref::<LineFull>().is_some(), "{full:#}");
        assert_eq!(told.started.len(), 0, "told it started, then refused busy");
        // D is past the class: refused, never told it started.
        let mut told = Told::default();
        let over = rig
            .model
            .generate_turn_as(
                client(0),
                &prompt_of(113, 500).as_str().into(),
                &params(13, None),
                None,
                &mut told,
            )
            .expect_err("a request past the class served");
        assert!(over.downcast_ref::<OverClass>().is_some(), "{over:#}");
        assert_eq!(told.started.len(), 0, "told it started, then refused 413");
        let (got, started) = b.join().unwrap();
        assert_eq!(got.unwrap().completion_tokens, 3);
        assert_eq!(a.join().unwrap().unwrap().completion_tokens, 100);
        assert_eq!(started.len(), 1, "told it started {} times", started.len());
        let waited = started[0].saturating_duration_since(asked);
        assert!(
            waited >= Duration::from_millis(150),
            "told it started after {waited:?}, while the lane was another's for 300 ms"
        );
        rig.empty("after a start told at the open");

        // A wait in the line past its bound: never told it started either.
        let mut fake = Fake::new(1, 16, 512, 64);
        fake.delay = Duration::from_millis(3);
        let line = Line {
            wait: Duration::from_millis(100),
            ..Line::of(1)
        };
        let rig = Arc::new(Rig::with_line(fake, line));
        let a = ask_on_a_thread(&rig, 114, 10, 150);
        until("A in its lane", || rig.opened().len() == 1);
        let mut told = Told::default();
        let late = rig
            .model
            .generate_turn_as(
                client(0),
                &prompt_of(115, 10).as_str().into(),
                &params(3, None),
                None,
                &mut told,
            )
            .expect_err("served past its wait");
        assert!(late.downcast_ref::<LineWaitExpired>().is_some(), "{late:#}");
        assert_eq!(
            told.started.len(),
            0,
            "told it started, then its wait expired"
        );
        assert_eq!(a.join().unwrap().unwrap().completion_tokens, 150);
        rig.empty("after a wait never told as a start");
    });
}

/// Finding 1 of the second audit, its scenario: a reader that stops taking
/// its text does not hold a lane that picks on the host. Two lanes, two
/// pages; the first request samples (its tokens are picked on the host, one
/// a step, each after its text is handed over), writes 199 positions (both
/// pages), and its reader blocks at its second piece. Past [`Line::reader`]
/// its lane and pages are released: the second request, which waited for
/// them, is served whole while the first one's reader still blocks; the
/// first request then ends with [`ReaderStalled`], never an answer. A
/// failure is a lane held for a reader that does not read.
#[test]
fn a_reader_that_stops_holds_its_host_lane_only_for_its_bound() {
    within(30, "a blocked reader on a host lane", || {
        let line = Line {
            reader: Duration::from_millis(300),
            ..Line::of(2)
        };
        let rig = Arc::new(Rig::with_line(Fake::new(2, 2, 512, 64), line));
        let (go, stalled) = std::sync::mpsc::channel();
        let began = Instant::now();
        let r = rig.clone();
        let first = std::thread::spawn(move || {
            let mut sink = Stalls {
                pieces: 0,
                go: stalled,
            };
            r.model.generate_turn_as(
                client(0),
                &prompt_of(81, 100).as_str().into(),
                &params(100, Some(7)),
                None,
                &mut sink,
            )
        });
        until("the first request in its lane", || rig.opened().len() == 1);
        assert_eq!(rig.opens.lock().unwrap()[0].2, Mode::Host);
        let (to, done) = std::sync::mpsc::channel();
        let r = rig.clone();
        std::thread::spawn(move || {
            let got = r.model.generate_turn_as(
                client(0),
                &prompt_of(82, 100).as_str().into(),
                &params(100, None),
                None,
                &mut NoSink,
            );
            let _ = to.send(got.map(|c| c.completion_tokens));
        });
        let second = done.recv_timeout(Duration::from_secs(5));
        let took = began.elapsed();
        // Both pages back and no lane held, the first reader still blocked.
        let held = rig.model.inspect().map(|i| (i.lanes_held, i.pages));
        go.send(()).unwrap();
        assert_eq!(
            second.ok().and_then(Result::ok),
            Some(100),
            "the second request is not served while the first one's reader blocks"
        );
        assert!(
            took >= Duration::from_millis(300),
            "served {took:?} after the first began: before its reader's bound"
        );
        assert_eq!(held, Some((0, (2, 2))));
        let e = first
            .join()
            .unwrap()
            .expect_err("answered over a lane released");
        assert!(e.downcast_ref::<ReaderStalled>().is_some(), "{e:#}");
        rig.empty("after a blocked reader");
    });
}

/// Finding 2: a place in the line is taken in one atomic step, before the
/// request joins. Eight requests that ask at the same instant for the one
/// place left get it once, and the seven others are refused busy, in each
/// of twenty rounds. A failure is two requests in a line of one place.
#[test]
fn the_last_place_in_the_line_is_given_once_to_requests_that_race_for_it() {
    races_for_the_last_place(true);
}

/// Twenty rounds of eight requests for the one place left. `gated`: the
/// holder's first step ends once seven were refused; else the steps go on
/// during the race, 2 ms each.
fn races_for_the_last_place(gated: bool) {
    within(120, "races for the last place", move || {
        let mut fake = Fake::new(1, 16, 512, 64);
        fake.delay = Duration::from_millis(2);
        let (step, gate) = std::sync::mpsc::channel();
        fake.gate = gated.then_some(gate);
        let line = Line {
            at_most: 1,
            ..Line::of(1)
        };
        let rig = Arc::new(Rig::with_line(fake, line));
        let mut run = 0;
        for round in 0..20u64 {
            // The holder is in the lane, the line empty, for 60 steps. Gated,
            // the first of them ends once seven were refused: a racer the
            // host runs late still finds the lane held.
            let holder = ask_on_a_thread(&rig, 1000 + round, 10, 60);
            until("the holder in its lane, out of the line", || {
                rig.opened().len() == 2 * round as usize + 1 && !rig.model.line_full()
            });
            let start = Arc::new(std::sync::Barrier::new(8));
            let racers: Vec<_> = (0..8u64)
                .map(|i| {
                    let (r, start) = (rig.clone(), start.clone());
                    std::thread::spawn(move || {
                        start.wait();
                        r.model.generate_turn_as(
                            client(0),
                            &prompt_of(2000 + round * 8 + i, 10).as_str().into(),
                            &params(3, None),
                            None,
                            &mut NoSink,
                        )
                    })
                })
                .collect();
            if gated {
                until("seven racers refused, the holder in its lane", || {
                    racers.iter().filter(|t| t.is_finished()).count() >= 7
                });
            }
            while gated && (!holder.is_finished() || racers.iter().any(|t| !t.is_finished())) {
                // One step let through for each that waits: none is left over
                // for the next round's holder.
                if rig.entered.load(Ordering::SeqCst) > run {
                    step.send(()).unwrap();
                    run += 1;
                } else {
                    std::thread::sleep(Duration::from_micros(100));
                }
            }
            let outcomes: Vec<_> = racers.into_iter().map(|t| t.join().unwrap()).collect();
            let served = outcomes.iter().filter(|o| o.is_ok()).count();
            let busy = outcomes
                .iter()
                .filter(|o| {
                    o.as_ref()
                        .is_err_and(|e| e.downcast_ref::<LineFull>().is_some())
                })
                .count();
            assert_eq!((served, busy), (1, 7), "round {round}");
            assert_eq!(holder.join().unwrap().unwrap().completion_tokens, 60);
        }
        assert!(!rig.model.line_full());
        rig.empty("after races for the last place");
    });
}

/// Finding 5: an answer computed and released stays an answer whatever the
/// batch does after. A's five tokens are computed and its lane released
/// while its reader is slow (steps 0 to 5); the first step of the next
/// request (step 6) fails and the batch stops; A, read to its end after
/// that, is answered whole: its release was told before the stop. A failure
/// is an answer already released turned into the stop's error.
#[test]
fn an_answer_released_before_the_batch_stops_is_still_an_answer() {
    within(30, "an answer released before a stop", || {
        let mut fake = Fake::new(1, 4, 512, 64);
        fake.fail_at = Some((6, "the device is gone"));
        let rig = Arc::new(Rig::new(fake));
        let (go, stalled) = std::sync::mpsc::channel();
        let r = rig.clone();
        let a = std::thread::spawn(move || {
            let mut sink = Stalls {
                pieces: 0,
                go: stalled,
            };
            r.model.generate_turn_as(
                client(0),
                &prompt_of(84, 10).as_str().into(),
                &params(5, None),
                None,
                &mut sink,
            )
        });
        until("the release of A's lane", || {
            rig.steps().iter().any(|s| !s.released.is_empty())
        });
        assert_eq!(rig.steps().len(), 6, "A's steps: {:?}", rig.steps());
        let b = rig
            .model
            .generate_turn_as(
                client(0),
                &prompt_of(85, 10).as_str().into(),
                &params(5, None),
                None,
                &mut NoSink,
            )
            .unwrap_err();
        // B was opened: its first step is the one that failed.
        assert_eq!(format!("{b:#}"), STOPPED);
        assert!(rig.model.inspect().is_none(), "the thread still runs");
        go.send(()).unwrap();
        let a = a
            .join()
            .unwrap()
            .expect("A's answer, released before the stop");
        assert_eq!(a.completion_tokens, 5);
    });
}

/// The same when the thread unwinds: B is read and waits in the line when a
/// step panics. A is told the stop, B that the model is out of service,
/// and the line counts nobody. A
/// failure is a place kept by a request the unwinding dropped.
#[test]
fn a_thread_that_panics_leaves_no_place_taken_in_the_line() {
    within(30, "a panic with a request in the line", || {
        let mut fake = Fake::new(1, 4, 512, 64);
        let (gate, gated) = std::sync::mpsc::channel();
        fake.gate = Some(gated);
        fake.panic_at = Some(2);
        let line = Line {
            at_most: 1,
            ..Line::of(1)
        };
        let rig = Arc::new(Rig::with_line(fake, line));
        let entered = rig.entered.clone();
        let a = ask_on_a_thread(&rig, 88, 10, 5);
        gate.send(()).unwrap();
        until("the thread inside its second step", || {
            entered.load(Ordering::SeqCst) == 2
        });
        until("A out of the line", || !rig.model.line_full());
        let b = ask_on_a_thread(&rig, 89, 10, 5);
        until("B's place in the line", || rig.model.line_full());
        // Step 1 runs; before step 2 the thread reads B's join: B waits.
        gate.send(()).unwrap();
        until("the thread inside its third step", || {
            entered.load(Ordering::SeqCst) == 3
        });
        gate.send(()).unwrap();
        let a = a.join().unwrap().expect_err("answered by a batch stopped");
        assert_eq!(format!("{a:#}"), STOPPED, "A");
        // B never left the line: out of service, nothing of it launched.
        let b = b.join().unwrap().expect_err("answered by a batch stopped");
        assert!(b.downcast_ref::<OutOfService>().is_some(), "B: {b:#}");
        assert!(
            !rig.model.line_full(),
            "a place of the line is kept after the thread panicked"
        );
        // Invariant 9: the unwinding took the model out of
        // service before B heard of it, as a stop does.
        assert!(
            rig.model.out_of_service(),
            "a model whose step thread panicked says it serves"
        );
    });
}

/// Finding 9: requests said to be answered beside others did share their
/// steps. Four requests sent together on four lanes, two of them sampled:
/// steps hold the four at once, none held two while each ran alone, every
/// step is counted once, and each answer is its answer alone, token for
/// token. A failure is a batch that serves its requests one after another
/// and still passes a comparison of answers.
#[test]
fn requests_sent_together_share_their_steps() {
    fn ask(model: &SessionBatchModel, i: u64) -> Vec<u32> {
        model
            .generate_ids(
                client(0),
                &prompt_of(300 + i, 20).as_str().into(),
                &params(200, (i % 2 == 1).then_some(i)),
                &mut NoSink,
            )
            .unwrap()
            .1
    }
    within(60, "four requests together", || {
        let mut fake = Fake::new(4, 16, 512, 64);
        fake.delay = Duration::from_millis(1);
        let rig = Rig::new(fake);
        let alone: Vec<Vec<u32>> = (0..4).map(|i| ask(&rig.model, i)).collect();
        let before = rig.model.inspect().unwrap();
        assert_eq!(
            before.widths[2..].iter().sum::<u64>(),
            0,
            "a step of two requests while each ran alone: {:?}",
            before.widths
        );
        let start = std::sync::Barrier::new(4);
        let together: Vec<Vec<u32>> = std::thread::scope(|scope| {
            let runs: Vec<_> = (0..4u64)
                .map(|i| {
                    let (model, start) = (&rig.model, &start);
                    scope.spawn(move || {
                        start.wait();
                        ask(model, i)
                    })
                })
                .collect();
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        assert_eq!(together, alone);
        let after = rig.model.inspect().unwrap();
        assert!(
            after.widths[4] > 0,
            "no step held the four requests: {:?}",
            after.widths
        );
        assert_eq!(after.widths.iter().sum::<u64>(), after.steps);
        rig.empty("after four requests together");
    });
}

/// Finding 10, the window between two looks: a caller gone when its request
/// is opened is told nothing more: the open is said to its sink first, which
/// answers that nobody reads, and its lane is released at the step after the
/// one under way. Of its prompt of eight chunks, at most two are prefilled;
/// its place in the line was taken before its caller was asked anything. A
/// failure is a prompt prefilled whole for a caller gone at the open.
#[test]
fn a_caller_gone_when_its_request_is_opened_has_it_released_at_the_next_step() {
    gone_at_the_open(true);
}

/// Has a caller of eight chunks leave at the open, and asserts that at most
/// two are prefilled. `gated`: the step after the first waits for its release;
/// else the steps go on, 10 ms each, whatever its thread does.
fn gone_at_the_open(gated: bool) {
    /// Still there at every look, gone when told its request started.
    struct GoneAtTheOpen;
    impl TokenSink for GoneAtTheOpen {
        fn started(&mut self) -> ControlFlow<()> {
            ControlFlow::Break(())
        }
        fn delta(&mut self, _: &str) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
    }
    within(30, "a caller gone at the open", move || {
        let mut fake = Fake::new(1, 16, 1024, 64);
        fake.delay = Duration::from_millis(10);
        let (step, gate) = std::sync::mpsc::channel();
        fake.gate = gated.then_some(gate);
        let rig = Rig::new(fake);
        // One step under way; the next ends once the caller's release is
        // sent, however late the host runs the caller's thread (22/12: up
        // to 8 chunks of 8 with 48 processes on 4 CPUs).
        if gated {
            step.send(()).unwrap();
        }
        let left = std::thread::scope(|scope| {
            let left = scope.spawn(|| {
                rig.model.generate_turn_as(
                    client(0),
                    &prompt_of(94, 512).as_str().into(),
                    &params(4, None),
                    None,
                    &mut GoneAtTheOpen,
                )
            });
            if gated {
                until("its release sent", || rig.model.releases_sent() == 1);
                for _ in 0..64 {
                    step.send(()).unwrap();
                }
            }
            left.join().unwrap()
        });
        let e = left.expect_err("answered for a caller gone");
        assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
        let i = rig.model.inspect().unwrap();
        assert_eq!(i.joins, 1, "its caller was asked before its place: {i:?}");
        let chunks = rig.steps().iter().filter(|s| s.chunk.is_some()).count();
        assert!(
            chunks <= 2,
            "{chunks} chunks of 8 prefilled for a caller gone at the open"
        );
        rig.empty("after a caller gone at the open");
    });
}

/// Finding 12: a wait no clock holds (`Duration::MAX`) is a line that never
/// expires and a reader never bounded, not a thread that panics adding it
/// to an instant. A sampled request whose reader is slow leaves the thread
/// waiting between its tokens, a second request in its line: both are
/// answered. A failure is the batch stopped by an addition that overflows.
#[test]
fn a_wait_no_clock_holds_never_expires_and_never_panics() {
    within(30, "a line that never expires", || {
        let line = Line {
            at_most: 4,
            wait: Duration::MAX,
            reader: Duration::MAX,
        };
        let rig = Arc::new(Rig::with_line(Fake::new(1, 4, 512, 64), line));
        let r = rig.clone();
        let first = std::thread::spawn(move || {
            r.model.generate_turn_as(
                client(0),
                &prompt_of(90, 10).as_str().into(),
                &params(6, Some(3)),
                None,
                &mut Slow(Duration::from_millis(40)),
            )
        });
        until("the first request in its lane", || rig.opened().len() == 1);
        std::thread::sleep(Duration::from_millis(30));
        let second = rig
            .model
            .generate_turn_as(
                client(0),
                &prompt_of(91, 10).as_str().into(),
                &params(4, None),
                None,
                &mut NoSink,
            )
            .unwrap();
        assert_eq!(second.completion_tokens, 4);
        assert_eq!(first.join().unwrap().unwrap().completion_tokens, 6);
        rig.empty("after a line that never expires");
    });
}

/// The model with no look at its own line: the server's look
/// ([`LoadedModel::line_full`]) always finds room, so every request reaches
/// the model's own admission, as one that races past the look does.
struct NoLook(SessionBatchModel);

impl LoadedModel for NoLook {
    fn generate(&self, prompt: &Prompt, max_tokens: usize) -> anyhow::Result<(String, (u32, u32))> {
        self.0.generate(prompt, max_tokens)
    }
    fn generate_with(
        &self,
        prompt: &Prompt,
        params: &GenerationParams,
    ) -> anyhow::Result<Completion> {
        self.0.generate_with(prompt, params)
    }
    fn generate_whole(
        &self,
        prompt: &Prompt,
        params: &GenerationParams,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        self.0.generate_whole(prompt, params, sink)
    }
    fn generate_streaming(
        &self,
        prompt: &Prompt,
        params: &GenerationParams,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        self.0.generate_streaming(prompt, params, sink)
    }
    fn generate_turn_as(
        &self,
        key: BatchKey,
        prompt: &Prompt,
        params: &GenerationParams,
        conversation: Option<&crate::conversation::Turn>,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        self.0
            .generate_turn_as(key, prompt, params, conversation, sink)
    }
    fn model_digest_hex(&self) -> String {
        self.0.model_digest_hex()
    }
    fn compute_device(&self) -> String {
        self.0.compute_device()
    }
    fn isolation(&self) -> Isolation {
        self.0.isolation()
    }
    fn serving_limits(&self) -> Option<(usize, usize)> {
        self.0.serving_limits()
    }
    fn prefill_chunk_for(&self, prompt_tokens: usize) -> Option<usize> {
        self.0.prefill_chunk_for(prompt_tokens)
    }
    fn line_full(&self) -> bool {
        false
    }
    fn keeps_a_line(&self) -> bool {
        self.0.keeps_a_line()
    }
    fn reader_bound(&self) -> Option<Duration> {
        self.0.reader_bound()
    }
}

/// One answer of the server at `addr`, as a client reads it.
struct Answer {
    status: u16,
    retry_after: Option<String>,
    /// When its status and headers came, from the request.
    head: Duration,
    body: String,
}

impl Answer {
    /// Its body as JSON: an error's.
    fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("{e}: {}", self.body))
    }

    /// The TD's busy answer, with `message`: 503, `Retry-After: 5`, `busy`.
    fn is_busy(&self, message: &str, what: &str) {
        assert_eq!(self.status, 503, "{what}: {}", self.body);
        assert_eq!(self.retry_after.as_deref(), Some("5"), "{what}");
        let v = self.json();
        assert_eq!(v["error"]["code"], crate::server::BUSY_CODE, "{what}: {v}");
        assert_eq!(v["error"]["message"], message, "{what}: {v}");
    }

    /// A stream answered whole: 200, its events to `[DONE]`, no error.
    fn is_a_stream(&self, what: &str) {
        assert_eq!(self.status, 200, "{what}: {}", self.body);
        assert!(self.body.contains("[DONE]"), "{what}: {}", self.body);
        assert!(!self.body.contains("\"error\""), "{what}: {}", self.body);
    }
}

/// One chat request of `max` tokens to the server at `addr`.
async fn ask_http(addr: std::net::SocketAddr, max: u32, stream: bool) -> Answer {
    let asked = Instant::now();
    let r = reqwest::Client::new()
        .post(format!("http://{addr}/v1/chat/completions"))
        .json(&serde_json::json!({
            "messages": [{"role": "user", "content": "t1 t2 t3"}],
            "max_tokens": max,
            "stream": stream,
        }))
        .send()
        .await
        .unwrap();
    let head = asked.elapsed();
    let status = r.status().as_u16();
    let retry_after = r
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let body = r.text().await.unwrap_or_default();
    Answer {
        status,
        retry_after,
        head,
        body,
    }
}

/// A server of four turns at once over `model`, its streams' 200 as `head`
/// says, its own admission of eight requests: the model's line is the one
/// that binds.
async fn serve_lanes(
    model: Box<dyn LoadedModel>,
    head: crate::server::StreamHead,
) -> std::net::SocketAddr {
    let serving = crate::server::Serving {
        admission: crate::server::Admission::new(8),
        stream_head: head,
        ..crate::server::tests::short_tick()
    };
    crate::server::tests::spawn_serving_lanes(model, serving, 4).await
}

/// Finding 2 through the server: a request that passes the server's look at
/// the line and finds it full at the model is answered the TD's busy answer
/// all the same: 503, `Retry-After`, `code: busy`, as a whole answer and as
/// a stream, at either head, and never a 200. The look is taken away here
/// ([`NoLook`]): every request is the one that raced past it. A failure is
/// a 503 without `Retry-After`, or a stream's 200 followed by a refusal.
#[test]
fn a_request_that_races_past_the_look_is_still_busy_with_retry_after() {
    use crate::server::StreamHead;
    for head in [StreamHead::AtFirstToken, StreamHead::AtFirstTick] {
        on_a_runtime(60, async move {
            let mut fake = Fake::new(1, 16, 512, 64);
            fake.delay = Duration::from_millis(3);
            let line = Line {
                at_most: 1,
                ..Line::of(1)
            };
            let rig = Rig::with_line(fake, line);
            let (opens, queued) = (rig.opens.clone(), rig.model.queued.clone());
            let addr = serve_lanes(Box::new(NoLook(rig.model)), head).await;
            // A holds the lane for 400 steps of 3 ms, B the line's one place.
            let a = tokio::spawn(ask_http(addr, 400, true));
            in_time("A in its lane, out of the line", || {
                opens.lock().unwrap().len() == 1 && queued.load(Ordering::SeqCst) == 0
            })
            .await;
            let b = tokio::spawn(ask_http(addr, 5, true));
            in_time("B in the line", || queued.load(Ordering::SeqCst) == 1).await;
            for stream in [false, true] {
                let what = format!("{head:?}, stream {stream}");
                let busy = ask_http(addr, 1, stream).await;
                busy.is_busy(crate::server::BUSY_MESSAGE, &what);
            }
            a.await.unwrap().is_a_stream(&format!("{head:?}, A"));
            b.await.unwrap().is_a_stream(&format!("{head:?}, B"));
        });
    }
}

/// A stream past the class is a 413 at the cloud TD's head too: an HTTP
/// status before any header of an answer, not the last event of a 200. A
/// failure is a 200 for a request no lane can hold.
#[test]
fn a_stream_past_the_class_is_a_413_before_any_header() {
    on_a_runtime(60, async {
        // A class of 512 tokens, prompt and completion together.
        let model = Rig::new(Fake::new(1, 4, 512, 64)).model;
        let addr = serve_lanes(Box::new(model), crate::server::StreamHead::AtFirstTick).await;
        let over = ask_http(addr, 600, true).await;
        assert_eq!(over.status, 413, "{}", over.body);
        assert!(over.retry_after.is_none());
        let message = over.json()["error"]["message"].to_string();
        assert!(message.contains("class of 512"), "{message}");
    });
}

// ---- Round 4: the first pass against the adapter's sheet.

/// F3: the constructor of a served model refuses a line past the sheet's
/// bounds (four places a lane, a wait of 120 s, a reader's bound of 30 s); a
/// line that lifts one exists for the tests alone
/// ([`SessionBatchModel::over_unbounded`]). A failure is a model built with
/// a bound lifted.
#[test]
fn the_constructor_refuses_a_line_past_its_bounds() {
    let build = |line: Line| {
        SessionBatchModel::over_with(
            Box::new(Fake::new(2, 16, 512, 64)),
            crate::stepped::tests::tokenizer(WORDS),
            Vec::new(),
            "00".repeat(32),
            "cuda:0".into(),
            line,
        )
    };
    let bounds = Line::of(2);
    assert_eq!(
        (bounds.at_most, bounds.wait, bounds.reader),
        (2 * LINE_PER_LANE, LINE_WAIT_AT_MOST, READER_WAIT_AT_MOST)
    );
    assert!(build(bounds).is_ok(), "the bounds themselves are refused");
    let under = Line {
        at_most: 1,
        wait: Duration::from_secs(1),
        reader: Duration::from_secs(1),
    };
    assert!(build(under).is_ok(), "a line under its bounds is refused");
    let instant = Duration::from_nanos(1);
    let past = [
        (
            "a place more than four a lane",
            Line {
                at_most: 2 * LINE_PER_LANE + 1,
                ..bounds
            },
        ),
        (
            "a wait past 120 s",
            Line {
                wait: LINE_WAIT_AT_MOST + instant,
                ..bounds
            },
        ),
        (
            "a reader's bound past 30 s",
            Line {
                reader: READER_WAIT_AT_MOST + instant,
                ..bounds
            },
        ),
        (
            "a wait no clock holds",
            Line {
                wait: Duration::MAX,
                ..bounds
            },
        ),
        (
            "a reader's bound no clock holds",
            Line {
                reader: Duration::MAX,
                ..bounds
            },
        ),
        (
            "no place",
            Line {
                at_most: 0,
                ..bounds
            },
        ),
    ];
    for (what, line) in past {
        let refused = build(line)
            .err()
            .unwrap_or_else(|| panic!("{what}: a model was built"));
        let said = format!("{refused:#}");
        assert!(said.starts_with("session batch: "), "{what}: {said}");
    }
}

/// F5, exactly: a release read while a chunk of the request's prompt is in
/// progress lets that chunk end and starts no other: the next step is the
/// release, alone. Eight chunks; the release is sent while the thread is
/// inside the third. A failure is a chunk begun once the departure is seen,
/// or a release that waits for the prompt's end.
#[test]
fn a_release_seen_during_a_chunk_ends_that_chunk_and_starts_no_other() {
    let fake = Fake::new(1, 16, 1024, 64);
    let entered = fake.entered.clone();
    let h = Hand::new(fake);
    // 512 tokens: eight chunks of 64.
    let a = h.join(1, 512, 4, Mode::Device);
    opened(&a);
    assert_eq!(h.step().chunk, Some((0, 0, 64, false)));
    assert_eq!(h.step().chunk, Some((0, 64, 64, false)));
    // The thread is inside its third chunk's step, held at the gate.
    until("the thread inside the third chunk", || {
        entered.load(Ordering::SeqCst) == 3
    });
    h.release(1);
    let third = h.step();
    assert_eq!(third.chunk, Some((0, 128, 64, false)));
    assert!(third.released.is_empty(), "{third:?}");
    let last = h.step();
    assert_eq!(
        last.chunk, None,
        "a chunk begun once the departure was seen: {last:?}"
    );
    assert_eq!(last.released, [0]);
    assert!(matches!(got(&a), Out::Released(Ok(()))));
    let i = h.inspect();
    assert_eq!((i.lanes_held, i.steps), (0, 4), "{i:?}");
}

// ---- Round 5: the second pass against the adapter's sheet.

/// What may pass between a call handed to a reader, when the clock of its
/// bound starts on the generation's thread, and the instant that reader
/// says it blocks in it, on its own thread, once woken: the tests of a
/// reader's bound count from that later instant, and hold "not before the
/// bound" to within this. A tenth of the bound of 300 ms they give.
const HAND_OVER_AT_MOST: Duration = Duration::from_millis(30);

/// How long the stand-in looks for a request's lock let go at a launch.
const LOCK_SEEN_FREE_WITHIN: Duration = Duration::from_secs(2);

/// A caller whose reader blocks at its second piece of text until `go` is
/// sent (30 s at most), and says when it began to block.
struct BlocksAtItsSecond {
    pieces: usize,
    blocked: Sender<Instant>,
    go: Receiver<()>,
}

impl TokenSink for BlocksAtItsSecond {
    fn started(&mut self) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
    fn delta(&mut self, _: &str) -> ControlFlow<()> {
        self.pieces += 1;
        if self.pieces == 2 {
            let _ = self.blocked.send(Instant::now());
            let _ = self.go.recv_timeout(Duration::from_secs(30));
        }
        ControlFlow::Continue(())
    }
    fn alive(&self) -> bool {
        true
    }
}

/// Finding A of the second pass: a reader that takes nothing for
/// [`Line::reader`] has its delivery closed, whatever became of its lane,
/// and a call blocked in its sink keeps nothing of the request past that.
/// One lane, steps of no length, a reader's bound of 300 ms; the reader
/// blocks at its second piece of an answer of 40 tokens. On a lane that
/// picks on the device (`seed: None`) the 40 tokens are computed at once and
/// the lane is released while the reader blocks: 38 words wait for it. On a
/// lane that picks on the host the lane waits for a token its session does
/// not hand over. Either way, past the bound and while the reader still
/// blocks, the request's session is gone, and with it the outputs it had
/// not taken (each zeroed as it drops, by its type); the request then ends
/// with [`ReaderStalled`], never an answer. A failure is outputs kept for
/// as long as a reader blocks.
fn a_reader_blocked_past_its_bound_loses_its_delivery(seed: Option<u64>) {
    within(30, "a reader blocked past its bound", move || {
        let bound = Duration::from_millis(300);
        let line = Line {
            reader: bound,
            ..Line::of(1)
        };
        let rig = Arc::new(Rig::with_line(Fake::new(1, 4, 512, 64), line));
        let (blocked, began) = std::sync::mpsc::channel();
        let (go, gone) = std::sync::mpsc::channel();
        let r = rig.clone();
        let first = std::thread::spawn(move || {
            let mut sink = BlocksAtItsSecond {
                pieces: 0,
                blocked,
                go: gone,
            };
            r.model.generate_turn_as(
                client(0),
                &prompt_of(150, 20).as_str().into(),
                &params(40, seed),
                None,
                &mut sink,
            )
        });
        let began = began
            .recv_timeout(Duration::from_secs(10))
            .expect("the reader never blocked");
        if seed.is_none() {
            // The whole answer is computed and its lane released, long
            // before the bound; its delivery is still open then.
            until("the lane released", || {
                rig.model.inspect().is_some_and(|i| i.lanes_held == 0)
            });
            assert!(
                began.elapsed() < bound,
                "the lane was released {:?} after the reader blocked",
                began.elapsed()
            );
            assert_eq!(rig.model.sessions(), 1, "closed before its bound");
        }
        // Looked at until the bound is five times past, the reader blocked.
        let closed = loop {
            if rig.model.sessions() == 0 {
                break Some(began.elapsed());
            }
            if began.elapsed() >= bound * 5 {
                break None;
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        let blocked_still = !first.is_finished();
        go.send(()).unwrap();
        let ended = first.join().unwrap();
        let after = closed.unwrap_or_else(|| {
            panic!(
                "the request's session, and the outputs it has not taken, are kept while its \
                 reader blocks: still there {:?} after the reader blocked, its bound {bound:?}; \
                 it then ended {:?}",
                bound * 5,
                ended.as_ref().map(|c| c.completion_tokens)
            )
        });
        assert!(blocked_still, "the reader was let go before the bound");
        assert!(
            after + HAND_OVER_AT_MOST >= bound,
            "closed {after:?} after the reader blocked: before its bound of {bound:?}"
        );
        assert!(
            after < bound * 3,
            "closed {after:?} after the reader blocked: its bound is {bound:?}"
        );
        let e = ended.expect_err("an answer for a reader that took nothing for its bound");
        assert!(e.downcast_ref::<ReaderStalled>().is_some(), "{e:#}");
        rig.empty("after a reader blocked past its bound");
    });
}

/// A caller whose reader takes each piece of text after a pause and keeps
/// it, and looks, at its third piece, at how many lanes the batch holds.
struct SlowKeeps {
    every: Duration,
    text: String,
    pieces: usize,
    rig: Arc<Rig>,
    lanes_held_at_its_third: Option<usize>,
}

impl TokenSink for SlowKeeps {
    fn started(&mut self) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
    fn delta(&mut self, text: &str) -> ControlFlow<()> {
        self.pieces += 1;
        if self.pieces == 3 {
            self.lanes_held_at_its_third = self.rig.model.inspect().map(|i| i.lanes_held);
        }
        std::thread::sleep(self.every);
        self.text.push_str(text);
        ControlFlow::Continue(())
    }
    fn alive(&self) -> bool {
        true
    }
}

/// The reader's bound is for a reader that takes nothing, not for one that
/// is slow, after its lane's release as before it. A greedy answer of 30
/// tokens is computed at once and its lane released; its reader takes 40 ms
/// a piece, 1.2 s in all, four times the bound of 300 ms: it gets every
/// word, and the answer whole. A failure is a delivery closed for a reader
/// that reads, or a bound counted from the lane's release.
#[test]
fn a_slow_reader_within_its_bound_gets_every_word_after_its_lane_s_release() {
    within(30, "a slow reader after its lane's release", || {
        let line = Line {
            reader: Duration::from_millis(300),
            ..Line::of(1)
        };
        let rig = Arc::new(Rig::with_line(Fake::new(1, 4, 512, 64), line));
        let mut sink = SlowKeeps {
            every: Duration::from_millis(40),
            text: String::new(),
            pieces: 0,
            rig: rig.clone(),
            lanes_held_at_its_third: None,
        };
        let got = rig
            .model
            .generate_turn_as(
                client(0),
                &prompt_of(151, 20).as_str().into(),
                &params(30, None),
                None,
                &mut sink,
            )
            .unwrap();
        assert_eq!(got.completion_tokens, 30);
        assert_eq!(
            sink.text, got.text,
            "a word of the answer was not handed over"
        );
        assert_eq!(
            sink.lanes_held_at_its_third,
            Some(0),
            "its lane was not released while it read"
        );
        assert_eq!(rig.model.sessions(), 0);
        rig.empty("after a slow reader after its lane's release");
    });
}

/// Finding C of the second pass: no chunk is engaged for a request once its
/// caller has published its departure. Eight chunks; the first has run. The
/// thread has found its channel empty and is about to engage the second
/// when the caller publishes its departure and sends its release: held at
/// its gate, the thread has read neither. Let go, it looks at the
/// publication before it engages anything of the request: its next step is
/// the release, alone. A failure is a chunk begun after the publication,
/// the release read one step late.
#[test]
fn no_chunk_is_engaged_once_its_caller_has_published_its_departure() {
    let (h, gate) = Hand::watched(Fake::new(1, 16, 1024, 64));
    // 512 tokens: eight chunks of 64.
    let a = h.join(1, 512, 4, Mode::Device);
    opened(&a);
    // The thread is inside its first chunk's step: from its next pass on,
    // it stops between its channel found empty and what it then engages.
    gate.arm();
    assert_eq!(h.step().chunk, Some((0, 0, 64, false)));
    gate.held();
    h.depart(1);
    gate.pass();
    let next = h.step();
    assert_eq!(
        next.chunk, None,
        "a chunk begun after its caller published its departure: {next:?}"
    );
    assert_eq!(next.released, [0], "{next:?}");
    assert!(matches!(got(&a), Out::Released(Ok(()))));
    let i = h.inspect();
    assert_eq!((i.lanes_held, i.steps), (0, 2), "{i:?}");
}

/// Unix seconds, now.
fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// What a caller of the sealed chunked route gets for one request.
struct SealedAnswer {
    /// The status of the HTTP response that carried it: 200 for a sealed
    /// stream, else an answer the TD gave in clear, the request unopened.
    carried: u16,
    /// `Retry-After` of an answer given in clear.
    carried_retry_after: Option<String>,
    /// The sealed response's status and `retry-after`, once opened.
    status: u16,
    retry_after: Option<String>,
    /// Its content: SSE events, or a refusal's JSON error.
    content: String,
    /// When the response that carried it came, its head with its first
    /// chunk, from the request.
    head: Duration,
    /// The same, as an instant: [`Self::head`] starts once the request is
    /// sealed, later than its caller's own clock.
    came: tokio::time::Instant,
    /// The usage record of a stream asked with a reference.
    record: Option<String>,
}

/// Its statuses, and its content without the line feeds that pad it.
impl std::fmt::Debug for SealedAnswer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let lines: Vec<&str> = self.content.lines().filter(|l| !l.is_empty()).collect();
        let content: String = lines.join(" | ").chars().take(400).collect();
        write!(
            f,
            "carried {} (Retry-After {:?}) after {:?}, sealed {} (retry-after {:?}): {content}",
            self.carried, self.carried_retry_after, self.head, self.status, self.retry_after
        )
    }
}

impl SealedAnswer {
    /// The busy refusal inside the seal: 503, `retry-after: 5`, `busy`, the
    /// whole content its JSON error.
    fn is_busy(&self, message: &str, what: &str) {
        assert_eq!((self.carried, self.status), (200, 503), "{what}: {self:?}");
        assert_eq!(self.retry_after.as_deref(), Some("5"), "{what}");
        let v: serde_json::Value = serde_json::from_str(self.content.trim())
            .unwrap_or_else(|e| panic!("{what}: {e}: {}", self.content));
        assert_eq!(v["error"]["code"], crate::server::BUSY_CODE, "{what}: {v}");
        assert_eq!(v["error"]["message"], message, "{what}: {v}");
    }
}

/// The catalog name the sealed route's TD serves its model under.
const SEALED_MODEL: &str = "qwen3:0.6b";

/// The TD's side of the caller-sealed chunked route over a model: the
/// handler of `POST /v2/e2e/chat` for a chunked request
/// (`e2e_gateway::answer_stream`), its gateway and its server state, of
/// four turns at once: the model's own line is the one that binds.
struct SealedTd {
    e2e: crate::e2e_gateway::E2e,
    server: Arc<crate::server::ServerState>,
    key: x0ne_sdk::ohttp::KeyConfig,
    sent: AtomicUsize,
}

impl SealedTd {
    fn over(model: Box<dyn LoadedModel>) -> Self {
        let identity = crate::binding::SessionIdentity::generate([7u8; 32], [9u8; 32]);
        let config = crate::cloud_config::CloudConfig::new(
            SEALED_MODEL,
            [0x52; 32],
            [0x43; 32],
            unix_now() + 3600,
            "cpu",
            443,
            64,
        )
        .to_loaded()
        .unwrap();
        let seed = [0x5e; 32];
        let boot = crate::binding::BindingV2::of(&identity, [0x54; 32], config.sha256);
        let e2e = crate::e2e_gateway::E2e::from_seed(&seed, boot, &config.bytes).unwrap();
        let key = x0ne_sdk::ohttp::KeyConfig::parse(
            &x0ne_sdk::e2e::Gateway::from_seed(&seed).key_config(),
        )
        .unwrap();
        let server = crate::server::ServerState {
            raw_evidence: crate::server::RawEvidence::default(),
            proof: crate::server::tests::proof(),
            identity,
            model,
            max_completion_tokens: 1024,
            lease: crate::server::tests::live_lease().with_lanes(4),
            salt_source: Box::new(|| [3u8; 32]),
            challenge_source: crate::server::tests::challenge_fixture(),
        };
        Self {
            e2e,
            server: Arc::new(server),
            key,
            sent: AtomicUsize::new(0),
        }
    }

    /// A request of client 0 straight to the model, on a blocking thread:
    /// what holds a lane or a place of the line while a sealed one asks.
    fn holder(&self, seed: u64, max: usize) -> tokio::task::JoinHandle<anyhow::Result<Completion>> {
        let server = self.server.clone();
        tokio::task::spawn_blocking(move || {
            server.model.generate_turn_as(
                client(0),
                &prompt_of(seed, 10).as_str().into(),
                &params(max, None),
                None,
                &mut NoSink,
            )
        })
    }

    /// One sealed stream of `max` tokens at a cadence of `tick_ms`, asked
    /// as a caller's SDK asks it and read to its end as it reads it.
    async fn ask(&self, max: u32, tick_ms: u32) -> SealedAnswer {
        self.ask_in(None, max, tick_ms).await
    }

    /// [`Self::ask`] for a request the TD's admission let in with the
    /// queue place of `slot`.
    async fn ask_in(
        &self,
        slot: Option<crate::server::AdmissionSlot>,
        max: u32,
        tick_ms: u32,
    ) -> SealedAnswer {
        self.ask_ending(slot, max, tick_ms, 3600).await
    }

    /// [`Self::ask_in`] in a session that ends `ends_in` seconds after the
    /// request's second.
    async fn ask_ending(
        &self,
        slot: Option<crate::server::AdmissionSlot>,
        max: u32,
        tick_ms: u32,
        ends_in: u64,
    ) -> SealedAnswer {
        self.ask_for(slot, max, tick_ms, ends_in, None).await
    }

    /// [`Self::ask_ending`] as a carrier that sends the usage reference
    /// `reference` asks it: the frames of the answer taken off.
    async fn ask_for(
        &self,
        slot: Option<crate::server::AdmissionSlot>,
        max: u32,
        tick_ms: u32,
        ends_in: u64,
        reference: Option<[u8; 32]>,
    ) -> SealedAnswer {
        use x0ne_sdk::bhttp::{Part, ResponseReader};
        use x0ne_sdk::metered::{Demux, Frame};
        let now = unix_now();
        let body = serde_json::to_vec(&serde_json::json!({
            "stream": true,
            "messages": [{"role": "user", "content": "t1 t2 t3"}],
            "max_tokens": max,
        }))
        .unwrap();
        let inner = x0ne_sdk::e2e::chat_request(&body, now).unwrap();
        // A fresh encapsulation each time: the gateway opens each key once.
        let n = self.sent.fetch_add(1, Ordering::SeqCst) as u8 + 1;
        let (request, client) =
            x0ne_sdk::ohttp::encapsulate_chunked_request(&self.key, &[&inner[..]], &[n; 32])
                .unwrap();
        let terms = crate::e2e_gateway::StreamTerms {
            cadence: x0ne_sdk::attest::E2eStream {
                chunk_bytes: 256,
                tick_ms,
            },
            ends: now + ends_in,
        };
        let asked = tokio::time::Instant::now();
        let response = crate::e2e_gateway::answer_stream(
            &self.e2e,
            self.server.clone(),
            slot.map(axum::Extension),
            &request,
            SEALED_MODEL,
            [n; x0ne_sdk::ohttp::RESPONSE_NONCE_LEN],
            now,
            asked,
            terms,
            reference,
        )
        .await;
        let came = tokio::time::Instant::now();
        let head = came - asked;
        let carried = response.status().as_u16();
        let carried_retry_after = response
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let wire = axum::body::to_bytes(response.into_body(), 1 << 24)
            .await
            .unwrap();
        let mut answer = SealedAnswer {
            carried,
            carried_retry_after,
            status: 0,
            retry_after: None,
            content: String::new(),
            head,
            came,
            record: None,
        };
        if carried != 200 {
            answer.content = String::from_utf8_lossy(&wire).into_owned();
            return answer;
        }
        let mut wire = wire.to_vec();
        if reference.is_some() {
            let mut demux = Demux::new();
            let frames = demux.push(&wire).unwrap();
            demux.end().unwrap();
            wire.clear();
            for frame in frames {
                match frame {
                    Frame::Ohttp(chunk) => wire.extend(chunk),
                    Frame::Record(record) => answer.record = Some(record),
                }
            }
        }
        let mut reader = client.reader();
        let mut pts: Vec<Vec<u8>> = reader
            .push(&wire)
            .unwrap()
            .into_iter()
            .map(|p| p.to_vec())
            .collect();
        pts.push(reader.finish().unwrap().to_vec());
        let mut r = ResponseReader::new(1 << 24);
        let mut content = Vec::new();
        for pt in &pts {
            for part in r.push(pt).unwrap() {
                match part {
                    Part::Head { status, headers } => {
                        answer.status = status;
                        answer.retry_after = headers
                            .into_iter()
                            .find(|(name, _)| name == "retry-after")
                            .map(|(_, value)| value);
                    }
                    Part::Content(c) => content.extend(c),
                }
            }
        }
        r.finish().unwrap();
        answer.content = String::from_utf8(content).unwrap();
        answer
    }
}

/// A session batch of one lane and a line of one place where a request
/// waits `wait` at most, its steps of 5 ms each, and, with `gated`, each let
/// through by the test (the sender given back): the TD of the sealed route
/// over it (the model as `wrap` hands it over), what the stand-in opened and
/// what the line counts.
#[allow(clippy::type_complexity)]
fn sealed_td(
    gated: bool,
    wait: Duration,
    wrap: impl FnOnce(SessionBatchModel) -> Box<dyn LoadedModel>,
) -> (
    SealedTd,
    Arc<Mutex<Vec<(usize, usize, Mode)>>>,
    Arc<AtomicUsize>,
    Option<Sender<()>>,
) {
    let mut fake = Fake::new(1, 16, 512, 64);
    fake.delay = Duration::from_millis(5);
    let gate = gated.then(|| {
        let (gate, steps) = std::sync::mpsc::channel();
        fake.gate = Some(steps);
        gate
    });
    let line = Line {
        at_most: 1,
        wait,
        ..Line::of(1)
    };
    let rig = Rig::with_line(fake, line);
    let (opens, queued) = (rig.opens.clone(), rig.model.queued.clone());
    (SealedTd::over(wrap(rig.model)), opens, queued, gate)
}

/// A in the lane of `td` for `steps` steps, out of the line; then, with
/// `in_line`, B in the line's one place.
async fn hold_the_lane(
    td: &SealedTd,
    opens: &Mutex<Vec<(usize, usize, Mode)>>,
    queued: &AtomicUsize,
    steps: usize,
    in_line: bool,
) -> Vec<tokio::task::JoinHandle<anyhow::Result<Completion>>> {
    let mut held = vec![td.holder(160, steps)];
    in_time("A in its lane, out of the line", || {
        opens.lock().unwrap().len() == 1 && queued.load(Ordering::SeqCst) == 0
    })
    .await;
    if in_line {
        held.push(td.holder(161, 2));
        in_time("B in the line", || queued.load(Ordering::SeqCst) == 1).await;
    }
    held
}

/// Finding B, past the class: a sealed chunked request no lane of the
/// session batch can hold is the sealed stream of a refusal, its status
/// 413, no `retry-after`: never a 200 around an error event. A failure is a
/// sealed 200 for a request past the class.
#[test]
fn a_sealed_stream_past_the_class_is_a_413_before_any_header() {
    on_a_runtime(60, async {
        // A class of 512 tokens, prompt and completion together.
        let model = Rig::new(Fake::new(1, 4, 512, 64)).model;
        let td = SealedTd::over(Box::new(model));
        let over = td.ask(600, 20).await;
        assert_eq!((over.carried, over.status), (200, 413), "{over:?}");
        assert!(over.retry_after.is_none(), "{over:?}");
        let v: serde_json::Value = serde_json::from_str(over.content.trim()).unwrap();
        let message = v["error"]["message"].to_string();
        assert!(message.contains("class of 512"), "{message}");
    });
}

/// SECURITY: a referenced stream the model's own line refuses is billed
/// nothing: past the class of its batch, the sealed 413 carries the zero
/// record, signed for the reference; the same stream within the class, in
/// its lane, carries the record of its receipt. A failure is a caller billed
/// for a request that never held a lane.
#[test]
fn a_referenced_stream_the_line_refuses_carries_the_zero_record() {
    on_a_runtime(60, async {
        let model = Rig::new(Fake::new(1, 4, 512, 64)).model;
        let td = SealedTd::over(Box::new(model));
        let key = td.server.identity.public_key().to_bytes();
        let reference = [0x3c; 32];
        for (max, status) in [(600, 413), (5, 200)] {
            let asked = td.ask_for(None, max, 20, 3600, Some(reference)).await;
            assert_eq!((asked.carried, asked.status), (200, status), "{asked:?}");
            let record = asked.record.as_deref().expect("a record");
            let billed = x0ne_sdk::usage::check(record, &key, &reference, None).unwrap();
            assert_eq!(billed.is_zero(), status == 413, "{asked:?}");
            assert_eq!(asked.content.contains("[DONE]"), status == 200, "{asked:?}");
        }
    });
}

/// Finding B, the wait: a sealed stream's head, and its status in its first
/// chunk, leave only once the model has decided of its request. One lane,
/// held by A, each of its steps let through by the test; B, a sealed stream
/// at a tick of 20 ms, is seen in the line, and A is let go 200 ms after B
/// asked: B's response comes only after that, a sealed 200 and its answer
/// whole, the request opened. A failure is a head sent, a 200 chosen, for a
/// request that still waits in the line.
#[test]
fn a_sealed_stream_s_200_leaves_only_once_its_request_holds_its_lane() {
    on_a_runtime(60, a_200_that_waits_for_its_lane(None));
}

/// The same of a stream its carrier meters: its head waits for the lane, and
/// its frames and its record come behind it. A failure is a carrier that
/// starts a stream's clock on a request still in the line.
#[test]
fn a_referenced_stream_s_200_leaves_only_once_its_request_holds_its_lane() {
    on_a_runtime(60, a_200_that_waits_for_its_lane(Some([0x3c; 32])));
}

async fn a_200_that_waits_for_its_lane(reference: Option<[u8; 32]>) {
    let (td, opens, queued, gate) = sealed_td(true, LINE_WAIT_AT_MOST, |model| Box::new(model));
    let gate = gate.expect("a gate");
    // A holds the lane: the thread waits at the gate inside its step.
    let held = hold_the_lane(&td, &opens, &queued, 2, false).await;
    let td = Arc::new(td);
    let asking = td.clone();
    let asked = Instant::now();
    let waited = tokio::spawn(async move { asking.ask_for(None, 5, 20, 3600, reference).await });
    in_time("the sealed request in the line", || {
        queued.load(Ordering::SeqCst) == 1
    })
    .await;
    assert_eq!(opens.lock().unwrap().len(), 1, "opened beside A");
    tokio::time::sleep_until((asked + Duration::from_millis(200)).into()).await;
    // Every step from here on is let through: A ends, the line's head
    // is opened.
    let freed = tokio::time::Instant::now();
    for _ in 0..64 {
        gate.send(()).unwrap();
    }
    let waited = waited.await.unwrap();
    assert_eq!((waited.carried, waited.status), (200, 200), "{waited:?}");
    assert!(
        waited.content.contains("[DONE]") && !waited.content.contains("\"error\""),
        "{waited:?}"
    );
    assert_eq!(opens.lock().unwrap().len(), 2, "never opened");
    assert!(
        waited.came >= freed,
        "its 200 left {:?} before the lane was let go",
        freed - waited.came
    );
    assert_eq!(waited.record.is_some(), reference.is_some(), "{waited:?}");
    for h in held {
        h.await.unwrap().unwrap();
    }
}

/// Finding B, the wait's end: a sealed stream that waits in the line past
/// its bound (150 ms; the lane is another's for 500 ms) is the sealed stream
/// of a refusal: its status 503, `retry-after`, the wait's own sentence,
/// sent once the wait has ended and never before; it left the line and was
/// never opened. A failure is a sealed 200 for a request that never held a
/// lane.
#[test]
fn a_sealed_stream_that_waits_past_its_bound_is_a_503_with_retry_after() {
    on_a_runtime(60, async {
        let (td, opens, queued, _) =
            sealed_td(false, Duration::from_millis(150), |model| Box::new(model));
        let held = hold_the_lane(&td, &opens, &queued, 100, false).await;
        let late = td.ask(5, 20).await;
        late.is_busy(
            crate::server::LINE_WAIT_MESSAGE,
            "past its wait in the line",
        );
        assert!(
            late.head >= Duration::from_millis(150),
            "answered {:?} after its request, its wait 150 ms",
            late.head
        );
        in_time("its place in the line given back", || {
            queued.load(Ordering::SeqCst) == 0
        })
        .await;
        for h in held {
            h.await.unwrap().unwrap();
        }
        assert_eq!(opens.lock().unwrap().len(), 1, "opened once refused");
    });
}

/// The same on a lane that picks on the host, the thread with nothing to
/// step: the lane owes the token of its first row, no token comes, and the
/// thread waits. At the bound (200 ms) it wakes by itself, tells the
/// session [`Out::Stalled`] and runs one step, the release, with no message
/// from anyone. A failure is a thread that waits without an end for a
/// token no session will hand over.
#[test]
fn the_thread_releases_a_host_lane_whose_session_hands_over_no_token() {
    let line = Line {
        reader: Duration::from_millis(200),
        ..Line::of(1)
    };
    let h = Hand::lined(Fake::new(1, 4, 512, 64), line);
    let a = h.join(1, 10, 50, Mode::Host);
    opened(&a);
    let began = Instant::now();
    assert_eq!(h.step().chunk, Some((0, 0, 10, true)));
    assert!(matches!(got(&a), Out::Row(_)));
    // Let through whenever the thread engages it: only the release can be.
    let released = h.step();
    assert!(
        released.rows.is_empty() && released.released == [0],
        "the thread's next step is not the release alone: {released:?}"
    );
    assert!(
        began.elapsed() >= Duration::from_millis(200),
        "released {:?} after its row: before the bound",
        began.elapsed()
    );
    assert!(matches!(got(&a), Out::Stalled));
    assert!(matches!(got(&a), Out::Released(Ok(()))));
}

/// A model that keeps no line of its own, for the server's write delay.
struct OneAtATime;

impl LoadedModel for OneAtATime {
    fn generate(&self, _: &Prompt, _: usize) -> anyhow::Result<(String, (u32, u32))> {
        Ok((String::new(), (0, 0)))
    }
    fn model_digest_hex(&self) -> String {
        "00".repeat(32)
    }
    fn compute_device(&self) -> String {
        "cpu".into()
    }
    fn isolation(&self) -> Isolation {
        Isolation::NONE_OF_IT
    }
}

/// Finding A, the connection: the TD's server gives the connections of a
/// model that keeps a line of its own a write delay, the reader's bound of
/// that line: a connection that takes no byte of an answer for
/// [`READER_WAIT_AT_MOST`] is closed and the answer's body, with the text
/// that waits in it, dropped (`server::StalledWrites`). A model that keeps
/// no line has none, as before. A failure is a session batch served on
/// connections that wait on their reader without an end.
#[test]
fn the_server_gives_a_session_batch_s_connections_the_reader_s_bound() {
    let model = Rig::new(Fake::new(1, 4, 512, 64)).model;
    assert_eq!(
        crate::server::write_stall(&model),
        Some(READER_WAIT_AT_MOST)
    );
    assert_eq!(
        crate::server::write_stall(&NoLook(model)),
        Some(READER_WAIT_AT_MOST)
    );
    assert_eq!(crate::server::write_stall(&OneAtATime), None);
}

/// Finding C at the open: a request whose caller has published its
/// departure is not opened. One lane, A in it for two tokens, B behind it
/// in the line. A's lane is released; the thread has found its channel
/// empty and is about to open B when B's caller publishes its departure and
/// sends its release: held at its gate, the thread has read neither. Let
/// go, it looks at the publication before it opens the head of the line: B
/// is out of the line, told so, never opened, and nothing of it is stepped.
/// A failure is a lane and pages given, and a chunk prefilled, for a caller
/// who had left.
#[test]
fn no_request_is_opened_once_its_caller_has_published_its_departure() {
    let fake = Fake::new(1, 4, 512, 64);
    let opens = fake.opens.clone();
    let (h, gate) = Hand::watched(fake);
    let a = h.join(1, 10, 2, Mode::Device);
    opened(&a);
    let b = h.join(2, 10, 4, Mode::Device);
    h.step();
    assert!(matches!(got(&a), Out::Word(_)));
    h.step();
    assert!(matches!(got(&a), Out::Word(_)));
    // The thread is inside A's release step: from its next pass on, it
    // stops between its channel found empty and what it then engages.
    gate.arm();
    assert_eq!(h.step().released, [0]);
    assert!(matches!(got(&a), Out::Released(Ok(()))));
    gate.held();
    h.depart(2);
    gate.pass();
    assert!(
        matches!(got(&b), Out::Released(Ok(()))),
        "a request whose caller had published its departure was opened"
    );
    let i = h.inspect();
    assert_eq!((i.waiting, i.lanes_held, i.steps), (0, 0, 3), "{i:?}");
    assert_eq!(opens.lock().unwrap().len(), 1, "B was opened");
}

/// A caller that is there until the test says it left, and says when it
/// was told the request started.
struct LeftWhenTold {
    left: Arc<std::sync::atomic::AtomicBool>,
    started: Arc<std::sync::atomic::AtomicBool>,
}

impl TokenSink for LeftWhenTold {
    fn started(&mut self) -> ControlFlow<()> {
        self.started.store(true, Ordering::SeqCst);
        ControlFlow::Continue(())
    }
    fn delta(&mut self, _: &str) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
    fn alive(&self) -> bool {
        !self.left.load(Ordering::SeqCst)
    }
}

/// The test's side of the hold of a session right after it has sent its
/// release ([`Rig::hold_the_next_release`]).
struct ReleaseHeld {
    held: Receiver<()>,
    go: Sender<()>,
}

impl ReleaseHeld {
    /// Waits until a session holds there, its release just sent.
    fn held(&self) {
        self.held
            .recv_timeout(Duration::from_secs(5))
            .expect("no session sent its release");
    }

    /// Lets the session go on.
    fn pass(&self) {
        self.go.send(()).unwrap();
    }
}

impl Rig {
    /// The next session of the model to send its release stops right after
    /// the send, before anything else it does, until the test lets it go.
    fn hold_the_next_release(&self) -> ReleaseHeld {
        let (at, held) = std::sync::mpsc::channel();
        let (go, gone) = std::sync::mpsc::channel();
        *self.model.releases.hold.lock().unwrap() = Some((at, gone));
        ReleaseHeld { held, go }
    }
}

/// Finding C, the session's side: a request publishes its caller's
/// departure before it sends its release. A prompt of eight chunks through
/// the model; its first chunk has run and the thread is held at its gate,
/// its channel empty, before it engages the second. The session has read
/// its open (its caller was told it started). The caller leaves: at its
/// next look the session tells the thread, and is held right as its release
/// is sent ([`Rig::hold_the_next_release`]), whatever it does before or
/// after the send: the release is unread. The thread looks then, and is
/// held before it launches what it engaged; the session is let go, then the
/// thread. Its next step is the release, alone, and the request ends
/// cancelled. A session that read its open returns once its release has
/// run: the steps are read at its return, with no other wait. A failure is
/// a release sent with no departure published before it: the thread, which
/// has not read it, engages one more chunk.
#[test]
fn a_session_publishes_its_departure_before_it_sends_its_release() {
    within(30, "a departure published before its release", || {
        let (rig, gate) = Rig::watched(Fake::new(1, 16, 1024, 64), Line::of(1));
        let rig = Arc::new(rig);
        gate.arm();
        let left = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (r, l, s) = (rig.clone(), left.clone(), started.clone());
        let request = std::thread::spawn(move || {
            r.model.generate_turn_as(
                client(0),
                &prompt_of(170, 512).as_str().into(),
                &params(4, None),
                None,
                &mut LeftWhenTold {
                    left: l,
                    started: s,
                },
            )
        });
        // Each pass of the thread is let through until its first chunk has
        // run: it is then held, its channel empty, before the second.
        loop {
            gate.held();
            if !rig.steps().is_empty() {
                break;
            }
            gate.go();
        }
        // Told it started: the session has read its open, and leaves from
        // its lane.
        until("the session read its open", || {
            started.load(Ordering::SeqCst)
        });
        assert_eq!(rig.model.releases_sent(), 0);
        let release = rig.hold_the_next_release();
        left.store(true, Ordering::SeqCst);
        release.held();
        assert_eq!(rig.model.releases_sent(), 1);
        gate.arm_before_the_launch();
        gate.go();
        gate.held();
        release.pass();
        gate.pass();
        let e = request
            .join()
            .unwrap()
            .expect_err("answered for a caller gone");
        assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
        let steps = rig.steps();
        assert_eq!(steps[0].chunk, Some((0, 0, 64, false)));
        assert!(
            steps.len() == 2 && steps[1].chunk.is_none() && steps[1].released == [0],
            "a chunk engaged after the session sent its release, or its return \
             before its release ran: {:?}",
            &steps[1..]
        );
        rig.empty("after a departure published before its release");
    });
}

/// A caller found gone at its first look, which waits until the test says
/// it left; gone at every look after.
struct GoneAtItsFirstLook {
    /// Told as the first look begins.
    looked: Sender<()>,
    /// The test's word that the caller left.
    left: Receiver<()>,
    first: Cell<bool>,
}

impl TokenSink for GoneAtItsFirstLook {
    fn started(&mut self) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
    fn delta(&mut self, _: &str) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
    fn alive(&self) -> bool {
        if self.first.replace(false) {
            let _ = self.looked.send(());
            let _ = self.left.recv();
        }
        false
    }
}

/// Finding C, a session that leaves before it reads that it was opened.
/// Its first look at its caller comes while it waits in the line, and is
/// answered only once the thread has opened the request and run the first
/// of its eight chunks: the caller has left, and the session, which has not
/// read its open, leaves as a request of the line does. It publishes its
/// departure, sends its release and returns at once, cancelled, without
/// waiting for its release: the thread, held at its gate, has read nothing
/// yet, and has stepped nothing since the first chunk. That is all its
/// return promises: its lane may still be held. Let go, the thread engages
/// no chunk: its next step is the release, alone, read once the thread has
/// run it ([`Rig::empty`]). A failure is a chunk engaged for a caller gone,
/// or a session that waited for the thread before it returned.
#[test]
fn no_chunk_is_engaged_for_a_session_that_left_before_it_read_its_open() {
    within(30, "a departure from the line after the open", || {
        let (rig, gate) = Rig::watched(Fake::new(1, 16, 1024, 64), Line::of(1));
        let rig = Arc::new(rig);
        gate.arm();
        let (looked, first_look) = std::sync::mpsc::channel();
        let (left, gone) = std::sync::mpsc::channel();
        let r = rig.clone();
        let request = std::thread::spawn(move || {
            r.model.generate_turn_as(
                client(0),
                &prompt_of(170, 512).as_str().into(),
                &params(4, None),
                None,
                &mut GoneAtItsFirstLook {
                    looked,
                    left: gone,
                    first: Cell::new(true),
                },
            )
        });
        // Its first look, in the line: the thread, at its gate, has opened
        // nothing yet.
        first_look
            .recv_timeout(Duration::from_secs(5))
            .expect("the session never looked at its caller");
        loop {
            gate.held();
            if !rig.steps().is_empty() {
                break;
            }
            gate.go();
        }
        assert_eq!(rig.model.releases_sent(), 0);
        left.send(()).unwrap();
        let e = request
            .join()
            .unwrap()
            .expect_err("answered for a caller gone");
        assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
        // At its return: its release sent, and nothing stepped since the
        // first chunk, the thread still held at its gate.
        assert_eq!(rig.model.releases_sent(), 1);
        assert_eq!(rig.steps().len(), 1, "a step ran before the return");
        gate.pass();
        // What the thread stepped, read once it has run every release asked:
        // the session's return did not wait for its release.
        rig.empty("after a departure from the line after the open");
        let steps = rig.steps();
        assert_eq!(steps[0].chunk, Some((0, 0, 64, false)));
        assert!(
            steps.len() == 2 && steps[1].chunk.is_none() && steps[1].released == [0],
            "a chunk engaged after the session sent its release: {:?}",
            &steps[1..]
        );
    });
}

/// Finding A, the connection, over real sockets through the TD's server:
/// a reader that stops taking its stream has its connection closed at the
/// reader's bound of the model's line (300 ms here), and its request ends
/// there. An answer of 1000 tokens at 5 ms a step, five seconds of it; the
/// server's sockets and the reader's take 4 KiB each; the reader takes the
/// first bytes of its answer and then nothing. The frames fill the two
/// buffers; once the connection has taken nothing for the bound the server
/// closes it, the stream's body and its channel are dropped, and the
/// generation, told that nobody reads, ends: its session is gone and its
/// lane free long before its last token. A failure is a connection kept
/// for a reader that stopped, and an answer computed to its end into a
/// queue nobody drains.
#[test]
fn a_reader_that_stops_reading_has_its_connection_closed_at_the_reader_s_bound() {
    on_a_runtime(60, async {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let mut fake = Fake::new(1, 16, 2048, 64);
        fake.delay = Duration::from_millis(5);
        let bound = Duration::from_millis(300);
        let line = Line {
            reader: bound,
            ..Line::of(1)
        };
        let rig = Rig::with_line(fake, line);
        let (seen, sessions) = (rig.seen.clone(), rig.model.sessions.clone());
        // The server's sockets take little: each connection has the send
        // buffer of its listener.
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.set_send_buffer_size(4096).unwrap();
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let listener = socket.listen(16).unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = crate::server::Serving {
            admission: crate::server::Admission::new(8),
            ..crate::server::tests::short_tick()
        };
        crate::server::tests::serve_lanes_on(listener, Box::new(rig.model), serving, 4);
        let reader = tokio::net::TcpSocket::new_v4().unwrap();
        reader.set_recv_buffer_size(4096).unwrap();
        let mut conn = reader.connect(addr).await.unwrap();
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": "t1 t2 t3"}],
            "max_tokens": 1000,
            "stream": true,
        })
        .to_string();
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        conn.write_all(request.as_bytes()).await.unwrap();
        let mut head = [0u8; 64];
        conn.read_exact(&mut head).await.unwrap();
        assert!(
            head.starts_with(b"HTTP/1.1 200"),
            "{}",
            String::from_utf8_lossy(&head)
        );
        assert_eq!(sessions.load(Ordering::SeqCst), 1);
        // It reads nothing more.
        let stopped = Instant::now();
        in_time("the request ended", || sessions.load(Ordering::SeqCst) == 0).await;
        let (ended, steps) = (stopped.elapsed(), seen.lock().unwrap().len());
        assert!(
            steps < 800,
            "{steps} steps in {ended:?}: an answer of 1000 tokens computed to its end for a \
             reader that had stopped"
        );
        assert!(
            ended >= bound,
            "ended {ended:?} after its reader stopped: before the bound of {bound:?}"
        );
        // What its socket held, then the end: the server closed it.
        let mut rest = Vec::new();
        let closed =
            tokio::time::timeout(Duration::from_secs(5), conn.read_to_end(&mut rest)).await;
        assert!(closed.is_ok(), "the connection is still open");
        assert!(!String::from_utf8_lossy(&rest).contains("[DONE]"));
    });
}

/// The sealed route's TD over a lane held by A, each step let through by
/// the test, and a sealed stream of `max` tokens asked in a session that
/// ends `ends_in` seconds after its request's second: the stream is seen in
/// the line, and A is let go 1.3 s after it asked: it waited for its lane
/// more than one second and less than two. What it is answered, what the
/// stand-in opened, and the model's sessions.
async fn a_sealed_stream_that_waited_more_than_a_second(
    max: u32,
    ends_in: u64,
) -> (SealedAnswer, usize, Arc<AtomicUsize>) {
    let (td, opens, queued, gate) = sealed_td(true, LINE_WAIT_AT_MOST, |model| Box::new(model));
    let gate = gate.expect("a gate");
    let held = hold_the_lane(&td, &opens, &queued, 2, false).await;
    let td = Arc::new(td);
    let asking = td.clone();
    let asked = Instant::now();
    let waited = tokio::spawn(async move { asking.ask_ending(None, max, 20, ends_in).await });
    in_time("the sealed request in the line", || {
        queued.load(Ordering::SeqCst) == 1
    })
    .await;
    tokio::time::sleep_until((asked + Duration::from_millis(1300)).into()).await;
    // Every step from here on is let through, 5 ms each.
    for _ in 0..2000 {
        gate.send(()).unwrap();
    }
    let waited = waited.await.unwrap();
    for h in held {
        h.await.unwrap().unwrap();
    }
    let opened = opens.lock().unwrap().len();
    (waited, opened, queued)
}

/// Finding B, a stream begun late: its count of chunks is capped from when
/// it begins, not from its request. A session that ends 64 s after the
/// request (four seconds before its guard's minute) gives a stream asked
/// then 128 chunks of 20 ms; one that begins more than a second later has
/// two seconds left, 64 chunks, 1.28 s. An answer of 380 tokens at 5 ms a
/// step takes 1.9 s: the stream ends at its cap with the error of a stream
/// too long, and no receipt, where 128 chunks (2.56 s) would have carried
/// it whole. A failure is a stream that waited for its place and may end
/// past the session's end.
#[test]
fn a_sealed_stream_begun_late_is_capped_from_when_it_begins() {
    on_a_runtime(60, async {
        let (late, opened, _) = a_sealed_stream_that_waited_more_than_a_second(380, 64).await;
        assert_eq!((late.carried, late.status), (200, 200), "{late:?}");
        assert_eq!(opened, 2, "never opened");
        assert!(
            late.content.contains(crate::stream::TOO_LONG) && !late.content.contains("[DONE]"),
            "an answer of 1.9 s carried whole by a stream capped at 1.28 s: {late:?}"
        );
    });
}

/// Finding B, a stream begun too late: a session that ends 62 s after the
/// request gives a stream asked then 64 chunks; one that begins more than a
/// second later has none it could end in. The request held its lane when
/// that was known: it is answered as one asked too late (the sealed 503 of
/// a session about to end, no `retry-after`), its generation is cancelled
/// and its lane given back. A failure is a 200 for a stream that cannot end
/// before its session, or a lane kept by a request refused.
#[test]
fn a_sealed_stream_begun_too_late_for_its_session_is_refused_and_its_lane_given_back() {
    on_a_runtime(60, async {
        let (late, opened, queued) = a_sealed_stream_that_waited_more_than_a_second(300, 62).await;
        assert_eq!((late.carried, late.status), (200, 503), "{late:?}");
        assert!(late.retry_after.is_none(), "{late:?}");
        assert!(
            late.content.contains(crate::e2e_gateway::SESSION_ENDS),
            "{late:?}"
        );
        assert_eq!(opened, 2, "refused before it held its lane");
        assert_eq!(queued.load(Ordering::SeqCst), 0);
    });
}

/// Finding A, the cloud TD: on connections with no write delay (any TD but
/// one of the scope `sealed_caller`) it refuses, as it loads
/// it, a model that bounds its reader: a session batch is not served where
/// nothing closes the connection of a reader that stops. On connections
/// whose write delay is the batch's bound, the TD of `sealed_caller`'s, it
/// is served. A model of one request at a time is served as before. A
/// failure is a session batch served on connections that wait on their
/// reader without an end.
#[test]
fn the_cloud_td_refuses_a_model_whose_reader_s_bound_it_cannot_hold() {
    let model = Rig::new(Fake::new(1, 4, 512, 64)).model;
    let refused = crate::cloud_serve::serves_within_the_write_delay(&model, None)
        .expect_err("a session batch served with no write delay");
    assert!(refused.contains("write delay"), "{refused}");
    assert_eq!(
        crate::cloud_serve::serves_within_the_write_delay(&model, Some(READER_WAIT_AT_MOST)),
        Ok(())
    );
    assert!(crate::cloud_serve::serves_within_the_write_delay(&NoLook(model), None).is_err());
    assert_eq!(
        crate::cloud_serve::serves_within_the_write_delay(&OneAtATime, None),
        Ok(())
    );
}

// ---- Round 6: the third pass against the adapter's sheet.

/// A caller that does not return from being told its request started until
/// `go` is sent (30 s at most), and says when it began to block.
struct BlocksAtItsStart {
    blocked: Sender<Instant>,
    go: Receiver<()>,
}

impl TokenSink for BlocksAtItsStart {
    fn started(&mut self) -> ControlFlow<()> {
        let _ = self.blocked.send(Instant::now());
        let _ = self.go.recv_timeout(Duration::from_secs(30));
        ControlFlow::Continue(())
    }
    fn delta(&mut self, _: &str) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }
    fn alive(&self) -> bool {
        true
    }
}

/// Whether `thread` has ended within `wait`, looked at every millisecond.
fn ends_within<T>(thread: &std::thread::JoinHandle<T>, wait: Duration) -> bool {
    let bound = Instant::now() + wait;
    while !thread.is_finished() {
        if Instant::now() >= bound {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// Finding C, the wait of a publication: a caller says it leaves before it
/// waits for its request's lock, so that the launch it waits for is the last
/// of its request: one at most. The thread holds the lock, as from a look
/// that found no departure to its launch; the caller publishes meanwhile.
/// While the publication waits, the departure is said already; the launch
/// done, the publication is over, and the thread's next look finds the
/// departure: it gets no lock to launch anything under. A failure is a
/// departure the thread cannot see while its caller waits for the lock: on
/// an engine whose steps are shorter than a thread's wake-up, the thread
/// would look again before the caller had the lock and launch one more
/// chunk, and another.
#[test]
fn a_departure_is_said_before_its_publication_waits_for_the_lock() {
    let gone = Gone::default();
    let looked = gone.look().expect("no departure is said yet");
    let (publisher, over) = (gone.clone(), Arc::new(AtomicUsize::new(0)));
    let done = over.clone();
    let published = std::thread::spawn(move || {
        publisher.publish();
        done.store(1, Ordering::SeqCst);
    });
    until("the departure said", || gone.said());
    assert!(
        !ends_within(&published, Duration::from_millis(100)),
        "the publication did not wait for the lock of the look"
    );
    assert_eq!(over.load(Ordering::SeqCst), 0);
    // The launch: the thread lets the lock go.
    drop(looked);
    published.join().unwrap();
    assert!(gone.look().is_none(), "a look after the publication");
    assert!(!gone.held(), "a look that finds a departure keeps the lock");
}

/// The history of launches and the batch keys of sealed secrets.
mod keys;

/// The scope `across_callers`.
mod across;

/// The session batch across callers over a stand-in of `lanes` lanes, for a
/// test of the whole path, and the most requests one step of it held so far.
pub(crate) fn across_stand_in(
    lanes: usize,
    digest_hex: String,
) -> (SessionBatchModel, impl Fn() -> usize) {
    let mut fake = Fake::new(lanes, 64, 512, 64);
    fake.delay = Duration::from_millis(5);
    let seen = fake.seen.clone();
    let model = SessionBatchModel::over_unbounded(
        Box::new(fake),
        crate::stepped::tests::tokenizer(WORDS),
        Vec::new(),
        digest_hex,
        "cpu".into(),
        Line::of(lanes),
        None,
    )
    .and_then(|m| m.across_callers(across::QUICK))
    .expect("a shape that has room");
    let widest = move || {
        let held = |s: &FakeStep| s.holding.iter().flatten().count();
        seen.lock().unwrap().iter().map(held).max().unwrap_or(0)
    };
    (model, widest)
}

/// The tests of this module held on the host's clock: `make ci` runs them
/// alone, one at a time, in steps of their own (`test-timing*`,
/// ci/inside.sh); the steps that run tests at once skip them. A host whose
/// CPUs are all taken can fail them with nothing wrong in the code; on
/// that step's quiet host, a failure is the code's (that of a late look says
/// what the threads waited for a CPU meanwhile: [`held_to_its_period`]).
mod host_clock {
    use super::*;

    /// A caller gone from an instant on, which notes when a look first found it
    /// gone.
    struct SeenGone {
        at: Instant,
        seen: Cell<Option<Instant>>,
    }

    impl TokenSink for SeenGone {
        fn started(&mut self) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
        fn delta(&mut self, _: &str) -> ControlFlow<()> {
            ControlFlow::Continue(())
        }
        fn alive(&self) -> bool {
            let now = Instant::now();
            if now < self.at {
                return true;
            }
            if self.seen.get().is_none() {
                self.seen.set(Some(now));
            }
            false
        }
    }

    /// The caller of [`a_caller_gone_when_its_request_is_opened_has_it_released_at_the_next_step`],
    /// the steps going on 10 ms each as the served engine's do, not waiting
    /// for its release: the time its thread takes to send it shows, whether
    /// it sleeps or computes. Two chunks prefilled at most. A failure is a
    /// release sent late, or a host that gives the thread no CPU meanwhile.
    #[test]
    fn a_caller_gone_when_its_request_is_opened_is_released_while_the_steps_go_on() {
        gone_at_the_open(false);
    }

    /// The race of [`the_last_place_in_the_line_is_given_once_to_requests_that_race_for_it`],
    /// the step thread at work meanwhile: it looks at the line between its
    /// steps while the eight ask. A failure is a place given twice by that
    /// thread and a request at once, or a host that runs a request after the
    /// holder's 120 ms.
    #[test]
    fn the_last_place_in_the_line_is_given_once_while_the_steps_go_on() {
        races_for_the_last_place(false);
    }

    /// Finding 3 of the first audit: a caller who leaves while its request
    /// waits in the line is seen at the next look, not at its first token,
    /// and its request leaves the line then. Held to the looks themselves:
    /// the caller is there at ten looks and gone at the eleventh (at a later
    /// one, on a host that made every look before it late:
    /// [`LeavesAtALook`]); the request ends at that look, cancelled, with no
    /// look after it; and each look comes one period after the one before,
    /// every one of them, on the host's clock ([`held_to_its_period`]). Here
    /// the lane is another's until after that look, held by the test, so the
    /// request is never opened; a lane that frees between the departure and
    /// the look is the next test's. A failure is a request opened and
    /// prefilled for a caller already gone, a request still in the line
    /// after the look that found its caller gone, a look that does not
    /// follow one wait of the period, or one look later than its period and
    /// the scheduler's tolerance allow.
    #[test]
    fn a_caller_who_leaves_the_line_is_out_of_it_within_a_look() {
        within(30, "a caller who leaves the line", || {
            // The sheet's bound: a caller who leaves is seen within 20 ms.
            assert_eq!(CALLER_LOOK_EVERY, Duration::from_millis(20));
            held_to_its_period(&the_looks_of_a_caller_who_leaves(true, None, None));
        });
    }

    /// The same looks while the other request's steps go on by themselves,
    /// one every 2 ms ([`the_looks_of_a_caller_who_leaves`], not gated), as
    /// main's test had them. A failure is a request in the line whose look
    /// each step of the batch puts off: its caller gone, it is found so only
    /// once the other's answer ends.
    #[test]
    fn a_caller_who_leaves_the_line_is_out_of_it_while_the_steps_go_on() {
        within(
            30,
            "a caller who leaves the line of a running batch",
            || {
                held_to_its_period(&the_looks_of_a_caller_who_leaves(false, None, None));
            },
        );
    }

    /// A look the host makes late fails the test above, and the failure
    /// says what each thread waited for a CPU in the late gaps: the caller's
    /// thread makes its fourth look 50 ms after it was handed, and the
    /// request's thread begins its seventh wait 50 ms late, in the test's
    /// hooks, as a host whose CPUs are all taken can. A failure is a late
    /// look held, or a failure that does not name the threads' waits, which
    /// whoever reads a red needs to tell a loaded host from the code.
    #[test]
    fn a_look_the_host_makes_late_fails_and_says_what_its_threads_waited() {
        within(30, "a caller who leaves the line of a late host", || {
            let by = Duration::from_millis(50);
            let late = Late {
                look: 4,
                wait: 7,
                by,
            };
            let seen = the_looks_of_a_caller_who_leaves(true, Some(late), None);
            let gaps = gaps_of(&looks_of(&seen));
            assert!(
                gaps[2] >= CALLER_LOOK_EVERY + by && gaps[5] >= CALLER_LOOK_EVERY + by,
                "{gaps:?}"
            );
            let held = std::panic::catch_unwind(|| held_to_its_period(&seen));
            let said = held.expect_err("looks 50 ms late, held to their period");
            let said = said.downcast_ref::<String>().cloned().unwrap_or_default();
            assert!(
                said.contains("the scheduler's") && said.contains("for a CPU meanwhile"),
                "{said}"
            );
        });
    }

    /// What the test above holds of each look, one at a time: a request
    /// whose own code waits 50 ms more before its fourth look, once, and
    /// then looks in its period again ([`LateOfItsOwn`]). Its fourth look
    /// comes 70 ms after the third, every other one in its period, and its
    /// looks are not held to their period. A failure is a request that adds
    /// to its period at one look of many, let through: from 2026-12-18 to
    /// 2026-12-20 one look in its period was enough (the second audit of
    /// the tests made to hold on a loaded host, finding 1).
    #[test]
    fn a_request_that_adds_to_its_period_at_one_look_is_not_held_to_it() {
        within(30, "a request late of its own at one look", || {
            let slow = LateOfItsOwn {
                wait: 4,
                by: Duration::from_millis(50),
            };
            let seen = the_looks_of_a_caller_who_leaves(true, None, Some(slow));
            let gaps = gaps_of(&looks_of(&seen));
            assert!(gaps[2] >= CALLER_LOOK_EVERY + slow.by, "{gaps:?}");
            let held = std::panic::catch_unwind(|| held_to_its_period(&seen));
            let said = held.expect_err("a look 50 ms late of the request's own, held");
            let said = said.downcast_ref::<String>().cloned().unwrap_or_default();
            assert!(said.contains("the scheduler's"), "{said}");
        });
    }

    /// The cloud TD over a session batch of two lanes (two turns at once, one
    /// client pinned: its requests share the batch's steps): two requests are
    /// taken, each in a lane, and a third request while they run is answered
    /// 503 `busy` at once with `Retry-After`, the one refusal a caller may send
    /// again; once they end, the next is served. A failure is a request past
    /// the lanes kept waiting at the TD, or refused without `Retry-After`.
    ///
    /// Its runtime is built here and shut down with a bound: a request a broken
    /// batch never answers would make the runtime's drop wait for it forever.
    #[test]
    fn past_its_lanes_the_session_batch_is_busy_at_once_with_retry_after() {
        on_a_runtime(60, busy_past_the_lanes());
    }

    /// The line's deadline (finding 3 of the second audit): a request that
    /// waits in the line past [`Line::wait`] is refused busy with the wait's own
    /// error ([`LineWaitExpired`]: 503, `Retry-After`, its own sentence), never
    /// as a cancel, which says its caller left; its place is given back, and the
    /// request that held the lane is answered whole. A failure is a request kept
    /// in the line past its deadline, or a wait told as a caller's departure.
    #[test]
    fn a_request_past_its_wait_in_the_line_is_refused_busy_never_cancelled() {
        within(30, "a request past its wait", || {
            let mut fake = Fake::new(1, 16, 512, 64);
            fake.delay = Duration::from_millis(2);
            let line = Line {
                at_most: 4,
                wait: Duration::from_millis(200),
                ..Line::of(1)
            };
            let rig = Arc::new(Rig::with_line(fake, line));
            let r = rig.clone();
            let first = std::thread::spawn(move || {
                r.model.generate_turn_as(
                    client(0),
                    &prompt_of(72, 10).as_str().into(),
                    &params(400, None),
                    None,
                    &mut NoSink,
                )
            });
            std::thread::sleep(Duration::from_millis(50));
            let asked = std::time::Instant::now();
            let waited = rig.model.generate_turn_as(
                client(0),
                &prompt_of(73, 10).as_str().into(),
                &params(5, None),
                None,
                &mut NoSink,
            );
            let took = asked.elapsed();
            let e = waited.expect_err("served past its wait");
            assert!(e.downcast_ref::<Cancelled>().is_none(), "{e:#}");
            assert!(e.downcast_ref::<LineWaitExpired>().is_some(), "{e:#}");
            let (status, message) = crate::server::generate_error(e);
            assert_eq!(status, axum::http::StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(message, crate::server::LINE_WAIT_MESSAGE);
            assert_ne!(message, crate::server::BUSY_MESSAGE);
            assert!(
                took >= Duration::from_millis(200) && took < Duration::from_millis(700),
                "ended after {took:?}"
            );
            assert!(!rig.model.line_full(), "its place is not given back");
            assert_eq!(rig.model.inspect().unwrap().waiting, 0);
            assert_eq!(first.join().unwrap().unwrap().completion_tokens, 400);
            rig.empty("after a request past its wait");
        });
    }

    /// Finding 4: the session batch bounds its own line, whatever the caller's
    /// admission lets through. A line of one place: a request in the lane, one
    /// in the line, the next one is refused at once, busy, as the TD's busy
    /// answer (503); once the line has room, a request is served again. A
    /// failure is a line that grows past its bound.
    #[test]
    fn past_its_line_a_session_batch_refuses_busy_at_once() {
        within(30, "a full line", || {
            let mut fake = Fake::new(1, 16, 512, 64);
            fake.delay = Duration::from_millis(2);
            let line = Line {
                at_most: 1,
                wait: Duration::from_secs(60),
                ..Line::of(1)
            };
            let rig = Arc::new(Rig::with_line(fake, line));
            let ask = |seed: u64, max: usize| {
                let r = rig.clone();
                std::thread::spawn(move || {
                    r.model.generate_turn_as(
                        client(0),
                        &prompt_of(seed, 10).as_str().into(),
                        &params(max, None),
                        None,
                        &mut NoSink,
                    )
                })
            };
            let first = ask(77, 300);
            until("the first in its lane, out of the line", || {
                rig.opened().len() == 1 && !rig.model.line_full()
            });
            let second = ask(78, 5);
            until("the second in the line", || rig.model.line_full());
            assert!(rig.model.line_full(), "the line of one place is not full");
            let asked = std::time::Instant::now();
            let refused = rig
                .model
                .generate_turn_as(
                    client(0),
                    &"t1 t2".into(),
                    &params(5, None),
                    None,
                    &mut NoSink,
                )
                .expect_err("a request past the line served");
            assert!(
                asked.elapsed() < Duration::from_millis(100),
                "refused after {:?}",
                asked.elapsed()
            );
            assert!(refused.downcast_ref::<LineFull>().is_some(), "{refused:#}");
            let (status, message) = crate::server::generate_error(refused);
            assert_eq!(status, axum::http::StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(message, crate::server::BUSY_MESSAGE);
            assert_eq!(first.join().unwrap().unwrap().completion_tokens, 300);
            assert_eq!(second.join().unwrap().unwrap().completion_tokens, 5);
            assert!(!rig.model.line_full());
            let again = ask(79, 3).join().unwrap().unwrap();
            assert_eq!(again.completion_tokens, 3);
            rig.empty("after a full line");
        });
    }

    /// Finding 4 through the server: a TD whose own admission takes eight
    /// requests (local mode's queue), over a session batch whose line holds one:
    /// the third request is answered 503 `busy` with `Retry-After`, at once,
    /// before any header of an answer, as the TD's own busy answer. A failure
    /// is a request past the model's line taken in, or refused without
    /// `Retry-After`.
    #[test]
    fn past_its_line_the_server_answers_busy_with_retry_after() {
        on_a_runtime(60, async {
            use crate::server::{Admission, Serving};
            let mut fake = Fake::new(1, 16, 512, 64);
            fake.delay = Duration::from_millis(3);
            let line = Line {
                at_most: 1,
                wait: Duration::from_secs(60),
                ..Line::of(1)
            };
            let rig = Rig::with_line(fake, line);
            let (opens, queued) = (rig.opens.clone(), rig.model.queued.clone());
            let serving = Serving {
                admission: Admission::new(8),
                ..crate::server::tests::short_tick()
            };
            let addr =
                crate::server::tests::spawn_serving_lanes(Box::new(rig.model), serving, 4).await;
            let client = reqwest::Client::new();
            let ask = |max: u32| {
                let client = client.clone();
                async move {
                    let asked = std::time::Instant::now();
                    let r = client
                        .post(format!("http://{addr}/v1/chat/completions"))
                        .json(&serde_json::json!({
                            "messages": [{"role": "user", "content": "t1 t2 t3"}],
                            "max_tokens": max,
                        }))
                        .send()
                        .await
                        .unwrap();
                    let status = r.status().as_u16();
                    let retry = r.headers().get("retry-after").cloned();
                    let body: serde_json::Value = r.json().await.unwrap();
                    (status, retry, body, asked.elapsed())
                }
            };
            // A in the lane, its place in the line given back; then B in the
            // line's one place: read from the model, whatever the host's load.
            let a = tokio::spawn(ask(200));
            in_time("A in its lane, out of the line", || {
                opens.lock().unwrap().len() == 1 && queued.load(Ordering::SeqCst) == 0
            })
            .await;
            let b = tokio::spawn(ask(5));
            in_time("B in the line", || queued.load(Ordering::SeqCst) == 1).await;
            let (status, retry, body, took) = ask(1).await;
            assert_eq!(status, 503, "{body}");
            assert_eq!(retry.as_ref().map(|v| v.as_bytes()), Some(&b"5"[..]));
            assert_eq!(body["error"]["code"], crate::server::BUSY_CODE, "{body}");
            assert!(took < Duration::from_millis(150), "busy after {took:?}");
            for t in [a, b] {
                let (status, _, body, _) = t.await.unwrap();
                assert_eq!(status, 200, "{body}");
            }
        });
    }

    /// Finding 4: the wait runs from the instant the place in the line is
    /// taken, on the request's own clock, whatever the step thread is doing.
    /// Steps of 500 ms; a request joins 50 ms into one, under a wait of 200 ms:
    /// it is refused 200 ms after it asked, not at the end of the step under
    /// way, and not counted from when the thread read its join (the end of that
    /// step). A failure is a wait that begins when the thread reads the join,
    /// or an expiry that waits for a step to return.
    #[test]
    fn the_wait_in_the_line_runs_from_the_reservation_whatever_the_thread_does() {
        within(30, "a wait across a long step", || {
            let mut fake = Fake::new(1, 16, 512, 64);
            fake.delay = Duration::from_millis(500);
            let line = Line {
                wait: Duration::from_millis(200),
                ..Line::of(1)
            };
            let rig = Arc::new(Rig::with_line(fake, line));
            let entered = rig.entered.clone();
            let first = ask_on_a_thread(&rig, 92, 10, 3);
            // The thread is inside its first step, for 500 ms.
            until("the first step", || entered.load(Ordering::SeqCst) == 1);
            std::thread::sleep(Duration::from_millis(50));
            let asked = Instant::now();
            let waited = rig.model.generate_turn_as(
                client(0),
                &prompt_of(93, 10).as_str().into(),
                &params(2, None),
                None,
                &mut NoSink,
            );
            let took = asked.elapsed();
            let e = waited.expect_err("served past its wait");
            assert!(e.downcast_ref::<LineWaitExpired>().is_some(), "{e:#}");
            assert!(
                took >= Duration::from_millis(200) && took < Duration::from_millis(400),
                "refused after {took:?}: its wait is 200 ms, the step under way ends 450 ms after it asked"
            );
            assert!(!rig.model.line_full());
            assert_eq!(first.join().unwrap().unwrap().completion_tokens, 3);
            rig.empty("after a wait across a long step");
        });
    }

    /// The first decision through the cloud TD's head (a stream's 200 a tick
    /// after its request, until now whatever the model did): over a session
    /// batch, a stream's 200 leaves only once its request holds its lane. One
    /// lane, held by A for 150 steps of 4 ms; B, asked once A holds it, gets its
    /// status only once A's lane is its own, then its whole stream. A request
    /// alone still gets its 200 at once. A failure is a 200 sent for a request
    /// that still waits in the line.
    #[test]
    fn a_stream_s_200_leaves_only_once_its_request_holds_its_lane() {
        on_a_runtime(60, async {
            let mut fake = Fake::new(1, 16, 512, 64);
            fake.delay = Duration::from_millis(4);
            let rig = Rig::new(fake);
            let opens = rig.opens.clone();
            let addr =
                serve_lanes(Box::new(rig.model), crate::server::StreamHead::AtFirstTick).await;
            let a = tokio::spawn(ask_http(addr, 150, true));
            in_time("A in its lane", || opens.lock().unwrap().len() == 1).await;
            let b = ask_http(addr, 5, true).await;
            a.await.unwrap().is_a_stream("A");
            b.is_a_stream("B");
            assert!(
                b.head >= Duration::from_millis(300),
                "B's 200 left after {:?}, while the lane was A's for 600 ms",
                b.head
            );
            let lone = ask_http(addr, 5, true).await;
            lone.is_a_stream("a request alone");
            assert!(
                lone.head < Duration::from_millis(250),
                "a lone request's 200 left after {:?}",
                lone.head
            );
        });
    }

    /// Findings 3 and 4 through the server: a request that waits in the line
    /// past its bound is answered 503 with `Retry-After`, `code: busy` and the
    /// wait's own sentence, as a stream (at the cloud TD's head) and as a whole
    /// answer: an HTTP status a caller may act on, never a stream cut with no
    /// last event, never a cancel's answer. A failure is a 200 for a request
    /// that was never opened.
    #[test]
    fn a_wait_in_the_line_past_its_bound_is_a_503_with_retry_after() {
        on_a_runtime(60, async {
            let mut fake = Fake::new(1, 16, 512, 64);
            fake.delay = Duration::from_millis(4);
            let line = Line {
                wait: Duration::from_millis(150),
                ..Line::of(1)
            };
            let rig = Rig::with_line(fake, line);
            let opens = rig.opens.clone();
            let addr =
                serve_lanes(Box::new(rig.model), crate::server::StreamHead::AtFirstTick).await;
            // A holds the lane for 250 steps of 4 ms.
            let a = tokio::spawn(ask_http(addr, 250, true));
            in_time("A in its lane", || opens.lock().unwrap().len() == 1).await;
            let (stream, whole) = tokio::join!(ask_http(addr, 5, true), ask_http(addr, 5, false));
            for (what, got) in [("a stream", stream), ("a whole answer", whole)] {
                got.is_busy(crate::server::LINE_WAIT_MESSAGE, what);
                assert!(
                    got.head >= Duration::from_millis(150) && got.head < Duration::from_millis(700),
                    "{what}: answered after {:?}, its wait 150 ms",
                    got.head
                );
            }
            a.await.unwrap().is_a_stream("A");
        });
    }

    /// F1: a place in the line stays with its request for as long as the step
    /// thread holds it, its message in the channel included. One lane, held; a
    /// line of two places. During one long step two requests take the two
    /// places and their callers leave: each returns at once, and the thread,
    /// inside its step, has read neither their joins nor their releases: it
    /// still holds both prompts. The line is still full and a third request is
    /// refused busy; once the step has ended and the thread has let the two go,
    /// their places are back and the next request is served. A failure is a
    /// place given back at its caller's departure: requests held past the
    /// line's bound, the channel's among them.
    #[test]
    fn a_place_stays_with_its_request_until_the_thread_lets_it_go() {
        within(30, "departures during a long step", || {
            let mut fake = Fake::new(1, 16, 512, 64);
            let (gate, gated) = std::sync::mpsc::channel();
            fake.gate = Some(gated);
            let line = Line {
                at_most: 2,
                ..Line::of(1)
            };
            let rig = Arc::new(Rig::with_line(fake, line));
            let entered = rig.entered.clone();
            let taken = || rig.model.queued.load(Ordering::SeqCst);
            // A holds the lane; the thread waits at the gate inside its first
            // step, and reads nothing until it is let through.
            let a = ask_on_a_thread(&rig, 130, 10, 3);
            until(
                "the thread inside A's first step, A out of the line",
                || entered.load(Ordering::SeqCst) == 1 && taken() == 0,
            );
            for seed in [131, 132] {
                let asked = Instant::now();
                let left = rig.model.generate_turn_as(
                    client(0),
                    &prompt_of(seed, 10).as_str().into(),
                    &params(3, None),
                    None,
                    &mut GoneAt(asked + Duration::from_millis(30)),
                );
                let e = left.expect_err("answered for a caller gone");
                assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
                assert!(
                    asked.elapsed() < Duration::from_millis(500),
                    "its caller waited {:?} for the thread",
                    asked.elapsed()
                );
            }
            // Both are still held, unread, in the thread's channel.
            assert_eq!(entered.load(Ordering::SeqCst), 1, "the step has ended");
            assert_eq!(
                taken(),
                2,
                "a place was given back while the thread held its request"
            );
            assert!(rig.model.line_full());
            let refused = rig
                .model
                .generate_turn_as(
                    client(0),
                    &prompt_of(133, 10).as_str().into(),
                    &params(3, None),
                    None,
                    &mut NoSink,
                )
                .expect_err("a request taken past the requests held");
            assert!(refused.downcast_ref::<LineFull>().is_some(), "{refused:#}");
            assert_eq!(taken(), 2);
            // The step ends: the thread reads the joins and the releases, and
            // lets the two go, their places with them.
            for _ in 0..64 {
                gate.send(()).unwrap();
            }
            until("the two places given back", || taken() == 0);
            assert_eq!(a.join().unwrap().unwrap().completion_tokens, 3);
            let next = rig
                .model
                .generate_turn_as(
                    client(0),
                    &prompt_of(134, 10).as_str().into(),
                    &params(3, None),
                    None,
                    &mut NoSink,
                )
                .unwrap();
            assert_eq!(next.completion_tokens, 3);
            // A, the two that left and the last: the refused one never joined.
            let i = rig.model.inspect().unwrap();
            assert_eq!(i.joins, 4, "{i:?}");
            rig.empty("after departures during a long step");
        });
    }

    #[test]
    fn a_reader_blocked_past_its_bound_loses_its_delivery_on_a_device_lane() {
        a_reader_blocked_past_its_bound_loses_its_delivery(None);
    }

    #[test]
    fn a_reader_blocked_past_its_bound_loses_its_delivery_on_a_host_lane() {
        a_reader_blocked_past_its_bound_loses_its_delivery(Some(7));
    }

    /// Finding B of the second pass, the line full: a sealed chunked request to
    /// a session batch whose line is full is answered busy before any header of
    /// an answer. The server's look at the line answers it in clear, at once and
    /// unopened (503, `Retry-After`, `code: busy`: its caller may send the same
    /// bytes again); one that races past the look ([`NoLook`]) and finds the
    /// line full at the model is the sealed stream of a refusal: its status is
    /// 503, with `retry-after`, never a 200 around an error event. A failure is
    /// a sealed 200 for a request the model refused, or a 503 without
    /// `Retry-After`.
    #[test]
    fn a_sealed_stream_past_a_full_line_is_a_503_with_retry_after_before_any_header() {
        on_a_runtime(60, async {
            let (td, opens, queued, _) =
                sealed_td(false, LINE_WAIT_AT_MOST, |model| Box::new(model));
            let held = hold_the_lane(&td, &opens, &queued, 120, true).await;
            let looked = td.ask(1, 20).await;
            assert_eq!(looked.carried, 503, "{looked:?}");
            assert_eq!(looked.carried_retry_after.as_deref(), Some("5"));
            let v: serde_json::Value = serde_json::from_str(&looked.content).unwrap();
            assert_eq!(v["error"]["code"], crate::server::BUSY_CODE, "{v}");
            assert!(
                looked.head < Duration::from_millis(150),
                "busy after {:?}",
                looked.head
            );
            // Unopened: the gateway let nothing through to decryption.
            assert_eq!(td.e2e.decrypted(), 0);
            for h in held {
                h.await.unwrap().unwrap();
            }
        });
        on_a_runtime(60, async {
            let (td, opens, queued, _) =
                sealed_td(false, LINE_WAIT_AT_MOST, |model| Box::new(NoLook(model)));
            let held = hold_the_lane(&td, &opens, &queued, 120, true).await;
            let raced = td.ask(1, 20).await;
            raced.is_busy(crate::server::BUSY_MESSAGE, "past the look");
            for h in held {
                h.await.unwrap().unwrap();
            }
        });
    }

    /// Finding B, the refusal's turn: a refusal the model's line decides is made
    /// in the request's turn, which holds its queue place, and the place comes
    /// back as a 16-chunk answer's does: when the stream's clock sends chunk 16
    /// (16 ticks of 20 ms after the request, and 10 ms), not at the end of a
    /// turn of its own, a second after it began. A failure is a queue place
    /// given back at another time than an answer of 16 chunks gives it: a host
    /// that probes the queue tells the refusal.
    #[test]
    fn a_sealed_refusal_of_the_line_holds_its_queue_place_as_sixteen_chunks_do() {
        on_a_runtime(60, async {
            let model = Rig::new(Fake::new(1, 4, 512, 64)).model;
            let td = SealedTd::over(Box::new(model));
            let places = Arc::new(tokio::sync::Semaphore::new(1));
            let slot = crate::server::AdmissionSlot::new(
                places.clone().try_acquire_owned().unwrap(),
                &crate::server::Admission::new(8),
            );
            let asked = Instant::now();
            let over = td.ask_in(Some(slot), 600, 20).await;
            assert_eq!((over.carried, over.status), (200, 413), "{over:?}");
            let read = asked.elapsed();
            let back = tokio::time::timeout(Duration::from_secs(5), places.acquire()).await;
            assert!(back.is_ok(), "the queue place never came back");
            let back = asked.elapsed();
            assert!(
                back >= Duration::from_millis(320) && back < Duration::from_millis(800),
                "the place came back {back:?} after the request (its stream read after {read:?}): \
                 chunk 16 leaves after 330 ms, a turn of its own ends after a second"
            );
        });
    }

    /// Finding A1 of the third pass: the prompt prepared for a request is its
    /// generation's, not its caller's thread's: past the reader's bound nothing
    /// of the request is kept but the piece handed to the caller's own sink.
    /// One lane, steps of no length, a reader's bound of 300 ms; a greedy answer
    /// of 40 tokens whose reader does not return from its second piece: the 40
    /// tokens are computed at once and the lane released while the reader
    /// blocks. Before the bound the prepared prompt is there, its delivery
    /// open; past the bound, and while the reader still blocks, it is dropped
    /// (its ids zeroed, by their type), as the request's session is; the test
    /// then lets the reader go, and the request ends with [`ReaderStalled`]. A
    /// failure is a prompt's ids kept on the caller's thread for as long as a
    /// call of its sink does not return.
    #[test]
    fn a_reader_blocked_past_its_bound_keeps_no_prepared_prompt() {
        within(30, "a prepared prompt past its reader's bound", || {
            let bound = Duration::from_millis(300);
            let line = Line {
                reader: bound,
                ..Line::of(1)
            };
            let rig = Arc::new(Rig::with_line(Fake::new(1, 4, 512, 64), line));
            let (blocked, began) = std::sync::mpsc::channel();
            let (go, gone) = std::sync::mpsc::channel();
            let r = rig.clone();
            let first = std::thread::spawn(move || {
                let mut sink = BlocksAtItsSecond {
                    pieces: 0,
                    blocked,
                    go: gone,
                };
                r.model.generate_turn_as(
                    client(0),
                    &prompt_of(180, 20).as_str().into(),
                    &params(40, None),
                    None,
                    &mut sink,
                )
            });
            let began = began
                .recv_timeout(Duration::from_secs(10))
                .expect("the reader never blocked");
            // The whole answer is computed and its lane released, long before
            // the bound; its delivery is open then, its prompt still prepared.
            until("the lane released", || {
                rig.model.inspect().is_some_and(|i| i.lanes_held == 0)
            });
            let open = (rig.model.prompts(), rig.model.sessions());
            assert!(
                began.elapsed() < bound,
                "the lane was released {:?} after the reader blocked",
                began.elapsed()
            );
            assert_eq!(open, (1, 1), "dropped before its reader's bound");
            // Looked at until the bound is five times past, the reader blocked.
            let dropped = loop {
                if rig.model.prompts() == 0 {
                    break Some(began.elapsed());
                }
                if began.elapsed() >= bound * 5 {
                    break None;
                }
                std::thread::sleep(Duration::from_millis(1));
            };
            let sessions = rig.model.sessions();
            let blocked_still = !first.is_finished();
            go.send(()).unwrap();
            let ended = first.join().unwrap();
            let after = dropped.unwrap_or_else(|| {
                panic!(
                    "the request's prepared prompt is kept while its reader blocks: still there \
                     {:?} after the reader blocked, its bound {bound:?}; {sessions} session then; \
                     it then ended {:?}",
                    bound * 5,
                    ended.as_ref().map(|c| c.completion_tokens)
                )
            });
            assert!(blocked_still, "the reader was let go before the bound");
            assert_eq!(sessions, 0, "its prompt dropped, its session kept");
            assert!(
                after + HAND_OVER_AT_MOST >= bound,
                "dropped {after:?} after the reader blocked: before its bound of {bound:?}"
            );
            assert!(
                after < bound * 3,
                "dropped {after:?} after the reader blocked: its bound is {bound:?}"
            );
            let e = ended.expect_err("an answer for a reader that took nothing for its bound");
            assert!(e.downcast_ref::<ReaderStalled>().is_some(), "{e:#}");
            assert_eq!(rig.model.prompts(), 0);
            rig.empty("after a prepared prompt past its reader's bound");
        });
    }

    /// Finding A1, a request that asks for no token: it has no lane and no
    /// step, and its prepared prompt is no more its caller's thread's than
    /// another's. Its one call of its caller's sink, that it started, does not
    /// return; the reader's bound is 300 ms. Past the bound, and while the call
    /// still blocks, the prepared prompt is dropped; let go, the request ends
    /// with [`ReaderStalled`], and the engine was never told of it. A failure is
    /// a prompt's ids kept for as long as a caller blocks, on the one way
    /// through the model that had no bound.
    #[test]
    fn a_request_for_no_token_keeps_no_prepared_prompt_past_its_reader_s_bound() {
        within(30, "a request for no token whose caller blocks", || {
            let bound = Duration::from_millis(300);
            let line = Line {
                reader: bound,
                ..Line::of(1)
            };
            let rig = Arc::new(Rig::with_line(Fake::new(1, 4, 512, 64), line));
            let (blocked, began) = std::sync::mpsc::channel();
            let (go, gone) = std::sync::mpsc::channel();
            let r = rig.clone();
            let first = std::thread::spawn(move || {
                let mut sink = BlocksAtItsStart { blocked, go: gone };
                r.model.generate_turn_as(
                    client(0),
                    &prompt_of(181, 20).as_str().into(),
                    &params(0, None),
                    None,
                    &mut sink,
                )
            });
            let began = began
                .recv_timeout(Duration::from_secs(10))
                .expect("the caller was never told its request started");
            let open = rig.model.prompts();
            assert!(began.elapsed() < bound, "looked at {:?}", began.elapsed());
            assert_eq!(open, 1, "dropped before its reader's bound");
            let dropped = loop {
                if rig.model.prompts() == 0 {
                    break Some(began.elapsed());
                }
                if began.elapsed() >= bound * 5 {
                    break None;
                }
                std::thread::sleep(Duration::from_millis(1));
            };
            let blocked_still = !first.is_finished();
            go.send(()).unwrap();
            let ended = first.join().unwrap();
            let after = dropped.unwrap_or_else(|| {
                panic!(
                    "the prepared prompt of a request for no token is kept while its caller \
                     blocks: still there {:?} after the caller blocked, the reader's bound \
                     {bound:?}; it then ended {:?}",
                    bound * 5,
                    ended.as_ref().map(|c| c.completion_tokens)
                )
            });
            assert!(blocked_still, "the caller was let go before the bound");
            assert!(
                after + HAND_OVER_AT_MOST >= bound && after < bound * 3,
                "dropped {after:?} after the caller blocked: the reader's bound is {bound:?}"
            );
            let e = ended.expect_err("an answer for a caller that took nothing for the bound");
            assert!(e.downcast_ref::<ReaderStalled>().is_some(), "{e:#}");
            let i = rig.model.inspect().unwrap();
            assert_eq!((i.joins, i.steps), (0, 0), "{i:?}");
            rig.empty("after a request for no token whose caller blocked");
        });
    }

    /// What the locks of finding C cost a step (the third pass's measure): the
    /// thread's look at 32 requests, each one's lock taken, and those locks let
    /// go at the launch, as `run_lanes` does once a step; no caller leaves.
    /// Printed (`make t ... SHOW=1`), and held under 100 microseconds a step, a
    /// thousandth of a step of 100 ms: the measure is of the order of a
    /// microsecond. A failure is a look that costs a step something a request
    /// would see.
    #[test]
    fn the_locks_of_a_look_cost_a_step_microseconds() {
        const STEPS: u32 = 200_000;
        let lanes: Vec<Gone> = (0..LANES_AT_MOST).map(|_| Gone::default()).collect();
        let one_step = || {
            // As `Book::in_lanes`, then the look, then the launch.
            let requests: Vec<(usize, Gone)> = lanes.iter().cloned().enumerate().collect();
            let (held, left) = look(&requests);
            assert!(left.is_empty() && held.len() == LANES_AT_MOST);
            let mut held = Some(held);
            let mut launched = || drop(held.take());
            launched();
        };
        for _ in 0..1000 {
            one_step();
        }
        let began = Instant::now();
        for _ in 0..STEPS {
            one_step();
        }
        let a_step = began.elapsed() / STEPS;
        println!(
            "MEASURE the look of {LANES_AT_MOST} requests under their locks, let go at the \
             launch: {a_step:?} a step ({:?} a request)",
            a_step / LANES_AT_MOST as u32
        );
        assert!(
            a_step < Duration::from_micros(100),
            "the locks of a look cost {a_step:?} a step"
        );
    }

    /// SECURITY (invariant 9, a fault injected, two keys in the
    /// line): a step's error costs the requests of another key, which no step
    /// of the batch held, a refusal they may send again, and nothing else: two
    /// lanes hold A's two requests, B's two and C's one wait in the line for
    /// A's batch to drain, and A's third step fails. A's two, in the failed
    /// step, are told the batch stopped; B's two and C's one are told the model
    /// is out of service ([`OutOfService`]: the TD's 503 with `Retry-After` and
    /// its own code), nothing of them launched, their places in the line given
    /// back; the model
    /// says it left service, and a request sent after is told so at once. The
    /// server answers that refusal as a 503 its caller may send to another
    /// node, whole or streamed. A failure is another key's request told the
    /// stop of a step it was never in, a node that keeps taking requests, or a
    /// refusal the gateway cannot tell from a failed answer.
    #[test]
    fn a_step_that_fails_costs_another_keys_requests_a_retryable_refusal_and_the_model_its_service()
    {
        use axum::response::IntoResponse as _;
        within(60, "a step that fails, two keys", || {
            let mut fake = Fake::new(2, 16, 512, 64);
            let (gate, gated) = std::sync::mpsc::channel();
            fake.gate = Some(gated);
            fake.fail_at = Some((2, "the device is gone (token 4321)"));
            let rig = Arc::new(Rig::new(fake));
            let ask = |key: BatchKey, seed: u64| {
                let r = rig.clone();
                std::thread::spawn(move || {
                    r.model.generate_turn_as(
                        key,
                        &prompt_of(seed, 10).as_str().into(),
                        &params(30, None),
                        None,
                        &mut NoSink,
                    )
                })
            };
            let a1 = ask(client(0), 501);
            until("A1 in step 0", || rig.entered.load(Ordering::SeqCst) == 1);
            let a2 = ask(client(0), 502);
            until("A2's place in the line", || {
                rig.model.queued.load(Ordering::SeqCst) == 1
            });
            std::thread::sleep(Duration::from_millis(50));
            gate.send(()).unwrap();
            until("A2 opened, step 1 engaged", || {
                rig.entered.load(Ordering::SeqCst) == 2 && rig.opens.lock().unwrap().len() == 2
            });
            assert!(!rig.model.out_of_service(), "out of service before a fault");
            let b1 = ask(client(1), 503);
            let b2 = ask(client(1), 504);
            let c1 = ask(client(2), 505);
            until("B's and C's places in the line", || {
                rig.model.queued.load(Ordering::SeqCst) == 3
            });
            std::thread::sleep(Duration::from_millis(50));
            // Step 1 ends; the thread reads the joins of B and C, which wait
            // (two other keys in the line); step 2 fails.
            gate.send(()).unwrap();
            until("step 2 engaged", || rig.entered.load(Ordering::SeqCst) == 3);
            gate.send(()).unwrap();
            for (who, t) in [("A1", a1), ("A2", a2)] {
                let e = t.join().unwrap().expect_err("in the failed step");
                assert_eq!(format!("{e:#}"), STOPPED, "{who}");
            }
            for (who, t) in [("B1", b1), ("B2", b2), ("C1", c1)] {
                let e = t.join().unwrap().expect_err("out of service");
                assert!(e.downcast_ref::<OutOfService>().is_some(), "{who}: {e:#}");
                assert_eq!(
                    format!("{e:#}"),
                    crate::server::OUT_OF_SERVICE_MESSAGE,
                    "{who}"
                );
            }
            assert_eq!(rig.opens.lock().unwrap().len(), 2, "B or C was opened");
            assert_eq!(
                rig.model.queued.load(Ordering::SeqCst),
                0,
                "a place of the line is kept"
            );
            assert!(rig.model.out_of_service());
            let late = rig
                .model
                .generate_turn_as(client(1), &"t1".into(), &params(2, None), None, &mut NoSink)
                .unwrap_err();
            assert!(late.downcast_ref::<OutOfService>().is_some(), "{late:#}");
            assert_eq!(rig.scrubs.load(Ordering::SeqCst), 1);
            // The server's answer: a 503 its caller may send again, by its code.
            let refused = |e: anyhow::Error| {
                let message = crate::server::line_busy(&e).expect("a retryable refusal");
                crate::server::busy_refusal(message, 7).into_response()
            };
            let r = refused(OutOfService.into());
            assert_eq!(r.status(), 503);
            assert_eq!(r.headers()["retry-after"], "7");
            let body = r.into_body();
            let body = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap()
                .block_on(axum::body::to_bytes(body, 1 << 16))
                .unwrap();
            let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(
                body["error"]["code"],
                crate::server::OUT_OF_SERVICE_CODE,
                "{body}"
            );
            assert_eq!(
                crate::server::generate_error(OutOfService.into()).0,
                axum::http::StatusCode::SERVICE_UNAVAILABLE
            );
            match crate::stream::outcome(Err(OutOfService.into()), false, "") {
                Some(Err(crate::stream::Event::Busy(said))) => {
                    assert_eq!(said, crate::server::OUT_OF_SERVICE_MESSAGE);
                }
                _ => panic!("a stream refused out of service is not a retryable refusal"),
            }
        });
    }

    /// Finding 6: the count of the line gives every place back when the thread
    /// stops, whatever the thread had read. A line of one place; B takes it,
    /// and its join is still on its way (the thread is inside A's second step)
    /// when that step fails: the thread ends without ever reading it. A is
    /// told the stop, B that the model is out of service (it never left the
    /// line), and the line counts nobody. A failure is a place kept by
    /// a request the thread never read, the line said full for good.
    #[test]
    fn a_thread_that_stops_leaves_no_place_taken_in_the_line() {
        within(30, "a stop with a join on its way", || {
            let mut fake = Fake::new(1, 4, 512, 64);
            let (gate, gated) = std::sync::mpsc::channel();
            fake.gate = Some(gated);
            fake.fail_at = Some((1, "the device is gone"));
            let line = Line {
                at_most: 1,
                ..Line::of(1)
            };
            let rig = Arc::new(Rig::with_line(fake, line));
            let entered = rig.entered.clone();
            let a = ask_on_a_thread(&rig, 86, 10, 5);
            // Step 0 runs; the thread then waits at the gate inside step 1.
            gate.send(()).unwrap();
            until("the thread inside its second step", || {
                entered.load(Ordering::SeqCst) == 2
            });
            until("A out of the line", || !rig.model.line_full());
            let b = ask_on_a_thread(&rig, 87, 10, 5);
            until("B's place in the line", || rig.model.line_full());
            // Its join follows its place at once: sent, and unread.
            std::thread::sleep(Duration::from_millis(50));
            gate.send(()).unwrap();
            let a = a.join().unwrap().expect_err("answered by a batch stopped");
            assert_eq!(format!("{a:#}"), STOPPED, "A");
            // B never left the line: out of service, nothing of it launched.
            let b = b.join().unwrap().expect_err("answered by a batch stopped");
            assert!(b.downcast_ref::<OutOfService>().is_some(), "B: {b:#}");
            assert!(rig.model.inspect().is_none(), "the thread still runs");
            assert!(
                !rig.model.line_full(),
                "a place of the line is kept after the thread stopped"
            );
        });
    }

    /// The step thread's own reader's bound on a lane that picks on the device,
    /// with no session to end the request for it: a lane whose session takes no
    /// word of those it is sent for [`Line::reader`] (200 ms) is told
    /// [`Out::Stalled`] at the thread's next look and released at the step
    /// after, mid-answer. Step by step: two words sent and not taken, the third
    /// step engaged; past the bound that step runs, and the next one is the
    /// release, alone. A failure is a lane that computes on for a session that
    /// takes nothing, a stall told to nobody, or one told and not released.
    #[test]
    fn the_thread_releases_a_device_lane_whose_session_takes_no_word() {
        let line = Line {
            reader: Duration::from_millis(200),
            ..Line::of(1)
        };
        let h = Hand::lined(Fake::new(1, 4, 512, 64), line);
        let a = h.join(1, 10, 50, Mode::Device);
        opened(&a);
        assert_eq!(h.step().chunk, Some((0, 0, 10, true)));
        assert!(matches!(got(&a), Out::Word(_)));
        assert_eq!(h.step().rows, [0]);
        assert!(matches!(got(&a), Out::Word(_)));
        // The thread is inside its third step, held at the stand-in's gate.
        std::thread::sleep(Duration::from_millis(250));
        assert_eq!(h.step().rows, [0]);
        assert!(matches!(got(&a), Out::Word(_)));
        let released = h.step();
        assert!(
            released.rows.is_empty() && released.released == [0],
            "the step after the bound is not the release alone: {released:?}"
        );
        assert!(
            matches!(got(&a), Out::Stalled),
            "the session is not told its lane was released for its reader"
        );
        assert!(matches!(got(&a), Out::Released(Ok(()))));
        let i = h.inspect();
        assert_eq!((i.lanes_held, i.steps), (0, 4), "{i:?}");
    }

    /// Finding 3, in its prompt, as the sheet words it: a caller who leaves
    /// while its prompt of 8 chunks is being prefilled is seen at a look; the
    /// chunk in progress when the departure is seen ends, its lane is released
    /// at the step after, and no other chunk is prefilled: none begins once a
    /// look has found the caller gone (the look falls in the middle of a step
    /// of 100 ms here; the instant between a look and the publication that
    /// follows it is
    /// `no_chunk_is_engaged_once_its_caller_has_published_its_departure`'s). A
    /// failure is a chunk begun for a caller seen gone.
    #[test]
    fn a_caller_who_leaves_during_its_prompt_stops_its_prefill() {
        within(30, "a caller who leaves during its prompt", || {
            let mut fake = Fake::new(1, 16, 1024, 64);
            fake.delay = Duration::from_millis(100);
            let rig = Rig::new(fake);
            // Gone during its second chunk (100 to 200 ms).
            let mut caller = SeenGone {
                at: Instant::now() + Duration::from_millis(150),
                seen: Cell::new(None),
            };
            let left = rig.model.generate_turn_as(
                client(0),
                &prompt_of(76, 512).as_str().into(),
                &params(4, None),
                None,
                &mut caller,
            );
            let e = left.expect_err("answered for a caller gone");
            assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
            let seen = caller.seen.get().expect("no look found its caller gone");
            // No wait here (finding 8): a request that held a lane returns once
            // its lane is released; the stand-in has seen that step already.
            let steps = rig.steps();
            let began = rig.began.lock().unwrap().clone();
            let chunks = steps.iter().filter(|s| s.chunk.is_some()).count();
            assert!(
                chunks < 8,
                "{chunks} chunks of 8 prefilled for a caller gone"
            );
            let after = steps
                .iter()
                .zip(&began)
                .filter(|(s, at)| s.chunk.is_some() && **at > seen)
                .count();
            assert_eq!(
                after, 0,
                "{after} chunks begun after its caller was seen gone"
            );
            assert_eq!(steps.iter().map(|s| s.released.len()).sum::<usize>(), 1);
            let last = steps.last().expect("a step");
            assert!(
                last.chunk.is_none() && last.released == [0],
                "the last step is not the release alone: {last:?}"
            );
            rig.empty("after a caller who left during its prompt");
        });
    }

    /// The reader's bound is for a reader that stops, not one that is slow: its
    /// clock starts again with each token handed over. A sampled request whose
    /// reader takes 40 ms a piece, 30 pieces, under a bound of 300 ms, is
    /// answered whole. A failure is a bound counted from the lane's first row.
    #[test]
    fn a_slow_reader_within_its_bound_keeps_its_host_lane() {
        within(30, "a slow reader", || {
            let line = Line {
                reader: Duration::from_millis(300),
                ..Line::of(1)
            };
            let rig = Rig::with_line(Fake::new(1, 4, 512, 64), line);
            let got = rig
                .model
                .generate_turn_as(
                    client(0),
                    &prompt_of(83, 20).as_str().into(),
                    &params(30, Some(9)),
                    None,
                    &mut Slow(Duration::from_millis(40)),
                )
                .unwrap();
            assert_eq!(got.completion_tokens, 30);
            rig.empty("after a slow reader");
        });
    }

    /// The reader's bound on a device lane is for a reader that stops, not one
    /// that is slow: its clock starts again with each word taken. A greedy
    /// answer of 60 tokens at 20 ms a step, its reader taking 40 ms a piece (the
    /// words wait for it, more of them at each step), under a bound of 300 ms:
    /// answered whole. A failure is a bound counted from the first word that
    /// waited.
    #[test]
    fn a_slow_reader_within_its_bound_keeps_its_device_lane() {
        within(30, "a slow reader on a device lane", || {
            let mut fake = Fake::new(1, 4, 512, 64);
            fake.delay = Duration::from_millis(20);
            let line = Line {
                reader: Duration::from_millis(300),
                ..Line::of(1)
            };
            let rig = Rig::with_line(fake, line);
            let got = rig
                .model
                .generate_turn_as(
                    client(0),
                    &prompt_of(142, 20).as_str().into(),
                    &params(60, None),
                    None,
                    &mut Slow(Duration::from_millis(40)),
                )
                .unwrap();
            assert_eq!(got.completion_tokens, 60);
            rig.empty("after a slow reader on a device lane");
        });
    }

    /// F4: the reader's bound holds for a lane that picks on the device too.
    /// Two lanes, two pages; the first request is greedy, asks for 150 tokens at
    /// 20 ms a step (three seconds of generation, on both pages), and its
    /// reader blocks at its second piece. Past [`Line::reader`] (300 ms) with no
    /// word taken its lane and pages are released, mid-generation: the second
    /// request, which waited for a page, is served long before the first could
    /// have ended; the first then ends with [`ReaderStalled`], and its 150
    /// tokens were never computed. A failure is a device lane that computes to
    /// its last token for a reader that does not read.
    #[test]
    fn a_reader_that_stops_holds_its_device_lane_only_for_its_bound() {
        within(30, "a blocked reader on a device lane", || {
            let mut fake = Fake::new(2, 2, 512, 64);
            fake.delay = Duration::from_millis(20);
            let line = Line {
                reader: Duration::from_millis(300),
                ..Line::of(2)
            };
            let rig = Arc::new(Rig::with_line(fake, line));
            let (go, stalled) = std::sync::mpsc::channel();
            let began = Instant::now();
            let r = rig.clone();
            let first = std::thread::spawn(move || {
                let mut sink = Stalls {
                    pieces: 0,
                    go: stalled,
                };
                r.model.generate_turn_as(
                    client(0),
                    &prompt_of(140, 100).as_str().into(),
                    &params(150, None),
                    None,
                    &mut sink,
                )
            });
            until("the first request in its lane", || rig.opened().len() == 1);
            assert_eq!(rig.opens.lock().unwrap()[0].2, Mode::Device);
            let (to, done) = std::sync::mpsc::channel();
            let r = rig.clone();
            std::thread::spawn(move || {
                let got = r.model.generate_turn_as(
                    client(0),
                    &prompt_of(141, 10).as_str().into(),
                    &params(3, None),
                    None,
                    &mut NoSink,
                );
                let _ = to.send(got.map(|c| c.completion_tokens));
            });
            let second = done.recv_timeout(Duration::from_millis(1500));
            let took = began.elapsed();
            // Both pages back and no lane held, the first reader still blocked.
            let held = rig.model.inspect().map(|i| (i.lanes_held, i.pages));
            go.send(()).unwrap();
            assert_eq!(
                second.ok().and_then(Result::ok),
                Some(3),
                "the second request is not served while the first one's reader blocks"
            );
            assert!(
                took >= Duration::from_millis(300),
                "served {took:?} after the first began: before its reader's bound"
            );
            assert_eq!(held, Some((0, (2, 2))));
            let e = first
                .join()
                .unwrap()
                .expect_err("answered over a lane released");
            assert!(e.downcast_ref::<ReaderStalled>().is_some(), "{e:#}");
            let steps = rig.steps().len();
            assert!(
                steps < 100,
                "{steps} steps: 150 tokens computed for a reader that did not read"
            );
            rig.empty("after a blocked reader on a device lane");
        });
    }

    /// Finding C of the fourth pass, the other side of the launch: once the
    /// engine has submitted a step, the request's lock is let go before the step
    /// runs on the device (the stand-in's gate is that run). Eight chunks; the
    /// second chunk's step is submitted and held in its run when the caller
    /// publishes its departure: the publication is over at once, the run still
    /// held, and the chunk, submitted before it, ends; the step after is the
    /// release, alone. A failure is a publication that waits for a step's run
    /// on the device: the request's lock kept past the submission.
    #[test]
    fn a_departure_published_after_the_submission_waits_for_no_run() {
        let fake = Fake::new(1, 16, 1024, 64);
        let (entered, began) = (fake.entered.clone(), fake.began.clone());
        let ran_locked = fake.ran_locked.clone();
        let h = Hand::new(fake);
        let a = h.join(1, 512, 4, Mode::Device);
        h.watch(1);
        opened(&a);
        until("the thread inside the first chunk", || {
            entered.load(Ordering::SeqCst) == 1
        });
        assert_eq!(h.step().chunk, Some((0, 0, 64, false)));
        // The second chunk's step submitted; its run waits for the test.
        until("the second chunk's step submitted", || {
            began.lock().unwrap().len() == 2
        });
        let published = h.publishing(1);
        let over = ends_within(&published, Duration::from_secs(2));
        let second = h.step();
        let published_at = published.join().unwrap();
        assert!(
            over,
            "the publication waited for the step's run on the device: {second:?}"
        );
        let submitted_at = began.lock().unwrap()[1];
        assert!(
            submitted_at <= published_at,
            "the step's submission is dated {:?} after the publication",
            submitted_at.saturating_duration_since(published_at)
        );
        assert_eq!(
            second.chunk,
            Some((0, 64, 64, false)),
            "the chunk submitted before the publication does not end"
        );
        assert!(
            !ran_locked.lock().unwrap()[1],
            "the request's lock was held for the run of the step"
        );
        h.release(1);
        let last = h.step();
        assert_eq!(
            last.chunk, None,
            "a chunk engaged after the publication: {last:?}"
        );
        assert_eq!(last.released, [0], "{last:?}");
        assert!(matches!(got(&a), Out::Released(Ok(()))));
        let i = h.inspect();
        assert_eq!((i.lanes_held, i.steps), (0, 3), "{i:?}");
    }

    /// The finding of the fifth pass: x0ne Core's submission of a step can fail
    /// part way (one graph queued, the next refused), and Core then scrubs the
    /// failed step, which waits for the device, before its step returns. Eight
    /// chunks; the first has run. The second chunk's step fails once one part of
    /// it is submitted, and the engine holds it in its scrub when the caller
    /// publishes its departure: the publication is over at once, the scrub still
    /// held; once the scrub ends, the batch stops and the session is told. A
    /// failure is a publication that waits for the scrub of a failed step: the
    /// request's lock kept past a submission that failed.
    #[test]
    fn a_departure_published_while_a_failed_step_is_scrubbed_waits_for_no_scrub() {
        let mut fake = Fake::new(1, 16, 1024, 64);
        let scrub = fake.fail_submission(2);
        let (entered, began) = (fake.entered.clone(), fake.began.clone());
        let h = Hand::new(fake);
        let a = h.join(1, 512, 4, Mode::Device);
        opened(&a);
        until("the thread inside the first chunk", || {
            entered.load(Ordering::SeqCst) == 1
        });
        assert_eq!(h.step().chunk, Some((0, 0, 64, false)));
        // The second chunk's step: a part of it submitted, the next refused, the
        // failed step held in its scrub.
        scrub.held();
        assert_eq!(
            began.lock().unwrap().len(),
            2,
            "no part of the step submitted"
        );
        let published = h.publishing(1);
        let over = ends_within(&published, Duration::from_secs(2));
        scrub.pass();
        let published_at = published.join().unwrap();
        assert!(
            over,
            "the publication of a departure waited for the scrub of a failed step: over {:?} \
             after its part was submitted",
            published_at.saturating_duration_since(began.lock().unwrap()[1])
        );
        assert!(
            matches!(got(&a), Out::Stopped),
            "the session of a failed step is not told the batch stopped"
        );
    }

    /// Finding C of the third pass, the step: the thread's look at a request's
    /// departure and the launch of the step it then engages are one, under the
    /// request's lock, which its caller takes to publish its departure. Eight
    /// chunks; the first has run. The thread has looked (no departure is
    /// published) and is held before it launches the second chunk, when the
    /// caller publishes its departure: the publication waits, the chunk engaged
    /// at that look is launched and ends, and the publication is over only once
    /// it was launched; the step after is the release, alone. (Published before
    /// the look, the departure stops the chunk:
    /// `no_chunk_is_engaged_once_its_caller_has_published_its_departure`.) A
    /// failure is a chunk launched once the publication of its caller's
    /// departure is over: a look and a launch that a publication can part.
    #[test]
    fn a_departure_published_after_the_look_waits_for_the_chunk_s_launch() {
        let fake = Fake::new(1, 16, 1024, 64);
        let (entered, began) = (fake.entered.clone(), fake.began.clone());
        let (launched_locked, ran_locked) = (fake.launched_locked.clone(), fake.ran_locked.clone());
        let (h, gate) = Hand::watched(fake);
        // 512 tokens: eight chunks of 64.
        let a = h.join(1, 512, 4, Mode::Device);
        h.watch(1);
        opened(&a);
        // The thread is inside its first chunk's step: from then on it stops
        // once it has looked, before it launches.
        until("the thread inside the first chunk", || {
            entered.load(Ordering::SeqCst) == 1
        });
        gate.arm_before_the_launch();
        assert_eq!(h.step().chunk, Some((0, 0, 64, false)));
        gate.held();
        let published = h.publishing(1);
        // A publication that waits for nothing is over well within this.
        let waited = !ends_within(&published, Duration::from_millis(200));
        gate.pass();
        let second = h.step();
        let published_at = published.join().unwrap();
        let launched_at = began.lock().unwrap()[1];
        assert!(
            launched_at <= published_at,
            "a chunk launched {:?} after the publication of its caller's departure was over \
             (the publication waited for the launch: {waited}): {second:?}",
            launched_at.saturating_duration_since(published_at)
        );
        assert!(waited, "the publication did not wait for the launch");
        assert_eq!(
            second.chunk,
            Some((0, 64, 64, false)),
            "the chunk engaged before the publication does not end"
        );
        // The lock as the stand-in found it: held as it took the step, and let
        // go before it ran it.
        assert!(
            launched_locked.lock().unwrap()[1],
            "the chunk was launched without its request's lock held"
        );
        assert!(
            !ran_locked.lock().unwrap()[1],
            "the request's lock was held for the run of the step"
        );
        // The release its session sends once the departure is published.
        h.release(1);
        let last = h.step();
        assert_eq!(
            last.chunk, None,
            "a chunk engaged after the publication: {last:?}"
        );
        assert_eq!(last.released, [0], "{last:?}");
        assert!(matches!(got(&a), Out::Released(Ok(()))));
        let i = h.inspect();
        assert_eq!((i.lanes_held, i.steps), (0, 3), "{i:?}");
    }

    /// Finding C of the fourth pass: x0ne Core checks and stages a step, then
    /// submits it, then waits for the device; the step is launched once it is
    /// submitted. Eight chunks; the first has run. The thread has looked (no
    /// departure is published) and the engine holds the second chunk's step
    /// once checked and staged, before its submission, when the caller
    /// publishes its departure: the publication waits for the submission, the
    /// chunk counts as engaged and ends, and the publication is over only once
    /// it was submitted; the step after is the release, alone. A failure is a
    /// chunk submitted once the publication of its caller's departure is over:
    /// the request's lock let go before the engine submitted the step.
    #[test]
    fn a_departure_published_after_the_staging_waits_for_the_submission() {
        let mut fake = Fake::new(1, 16, 1024, 64);
        let staged = fake.hold_staged(2);
        let (entered, began) = (fake.entered.clone(), fake.began.clone());
        let launched_locked = fake.launched_locked.clone();
        let h = Hand::new(fake);
        // 512 tokens: eight chunks of 64.
        let a = h.join(1, 512, 4, Mode::Device);
        h.watch(1);
        opened(&a);
        until("the thread inside the first chunk", || {
            entered.load(Ordering::SeqCst) == 1
        });
        assert_eq!(h.step().chunk, Some((0, 0, 64, false)));
        // The second chunk's step, looked at, checked and staged, not submitted.
        staged.held();
        let published = h.publishing(1);
        // A publication that waits for nothing is over well within this.
        let waited = !ends_within(&published, Duration::from_millis(200));
        staged.pass();
        let second = h.step();
        let published_at = published.join().unwrap();
        let submitted_at = began.lock().unwrap()[1];
        assert!(
            submitted_at <= published_at,
            "a chunk submitted {:?} after the publication of its caller's departure was over \
             (the publication waited for the submission: {waited}): {second:?}",
            submitted_at.saturating_duration_since(published_at)
        );
        assert!(waited, "the publication did not wait for the submission");
        assert_eq!(
            second.chunk,
            Some((0, 64, 64, false)),
            "the chunk engaged before the publication does not end"
        );
        assert!(
            launched_locked.lock().unwrap()[1],
            "the chunk was submitted without its request's lock held"
        );
        h.release(1);
        let last = h.step();
        assert_eq!(
            last.chunk, None,
            "a chunk engaged after the publication: {last:?}"
        );
        assert_eq!(last.released, [0], "{last:?}");
        assert!(matches!(got(&a), Out::Released(Ok(()))));
        let i = h.inspect();
        assert_eq!((i.lanes_held, i.steps), (0, 3), "{i:?}");
    }

    /// Finding C of the third pass, the open: the thread's look at the head of
    /// the line and that request's open are one, under the request's lock. One
    /// lane, A in it for two tokens, B behind it in the line. A's lane is
    /// released; the thread has looked at B (no departure is published) and is
    /// held before it opens it, when B's caller publishes its departure: the
    /// publication waits, B is opened, and the publication is over only once it
    /// was; B's lane and pages go back at the next step, which holds nothing
    /// else of it. (Published before the look, the departure keeps B out of any
    /// lane: `no_request_is_opened_once_its_caller_has_published_its_departure`.)
    /// A failure is a lane and pages given once the publication of the caller's
    /// departure is over.
    #[test]
    fn a_departure_published_after_the_look_waits_for_the_request_s_open() {
        let fake = Fake::new(1, 4, 512, 64);
        let (opens, opened_at) = (fake.opens.clone(), fake.opened_at.clone());
        let opened_locked = fake.opened_locked.clone();
        let (h, gate) = Hand::watched(fake);
        let a = h.join(1, 10, 2, Mode::Device);
        opened(&a);
        let b = h.join(2, 10, 4, Mode::Device);
        h.watch(2);
        h.step();
        assert!(matches!(got(&a), Out::Word(_)));
        h.step();
        assert!(matches!(got(&a), Out::Word(_)));
        // No open before A's lane is free: the thread stops at the gate once
        // A's release has run, B looked at and about to be opened.
        gate.arm_before_the_open();
        assert_eq!(h.step().released, [0]);
        assert!(matches!(got(&a), Out::Released(Ok(()))));
        gate.held();
        let published = h.publishing(2);
        let waited = !ends_within(&published, Duration::from_millis(200));
        gate.pass();
        opened(&b);
        let published_at = published.join().unwrap();
        let opened_at = opened_at.lock().unwrap()[1];
        assert!(
            opened_at <= published_at,
            "a request opened {:?} after the publication of its caller's departure was over \
             (the publication waited for the open: {waited})",
            opened_at.saturating_duration_since(published_at)
        );
        assert!(waited, "the publication did not wait for the open");
        assert!(
            opened_locked.lock().unwrap()[1],
            "the request was opened without its lock held"
        );
        // The release its session sends once the departure is published.
        h.release(2);
        let next = h.step();
        assert_eq!(
            next.chunk, None,
            "a chunk engaged after the publication: {next:?}"
        );
        assert_eq!(next.released, [0], "{next:?}");
        assert!(matches!(got(&b), Out::Released(Ok(()))));
        let i = h.inspect();
        assert_eq!((i.waiting, i.lanes_held, i.steps), (0, 0, 4), "{i:?}");
        assert_eq!(opens.lock().unwrap().len(), 2);
    }
}
