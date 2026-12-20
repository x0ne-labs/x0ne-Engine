//! The session batch's history of launches (invariant 0), for
//! the tests of the TD alone: compiled for this crate's tests and with the
//! `step-keys` feature, which the release profile refuses whatever its debug
//! assertions (`build.rs`), any build without debug assertions refuses (the
//! assertion below; `tests/served_build.rs`, make ci's step
//! release-refusal), and a binary that carries it serves nothing
//! (`main.rs`, exit 88). No build that serves has it.
//!
//! The step thread of a model built with a recorder
//! (`crate::session_batch::SessionBatchModel::over_recording`) records each
//! launch, before it is made: each `SessionStep::open` and each
//! `SessionStep::step`. A record is its sequence number (from 0, one more
//! per record), the number of the step under way, and one line per lane
//! that holds a request, duplicates kept: the lane, the request's number on
//! its model, its batch key ([`key_text`]: the key derived from a secret,
//! never the secret) and what the launch does on the lane ([`Op`]). When the
//! thread stops, on every way out, it writes the count of its launches: a
//! history cut anywhere ([`whole`]) says so.
//!
//! In a file ([`StepKeys::to_file`], [`ENV`] names it to
//! [`StepKeys::from_env`]), each record and the stop are one JSON line,
//! written as it comes: a process that reads the file while the thread runs
//! reads every launch so far ([`so_far`]). A whole answer of a recording
//! batch names its request (`x0ne.step_request`, `answered_as`): a test in
//! another process joins it to that history.

use std::io::Write as _;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use crate::backend::BatchKey;

// SECURITY: the history names every request and key of the batch: no build
// that serves may carry it. A build without debug assertions (the release
// profile, every build that ships) that turns the feature on does not
// compile; the tests' own builds have it through `cfg(test)`, not the feature.
#[cfg(feature = "step-keys")]
const _: () = assert!(
    cfg!(debug_assertions),
    "the step-keys hook is for test builds of x0ne-infer: a build without debug assertions refuses it"
);

/// The variable that names the file of [`StepKeys::from_env`].
pub const ENV: &str = "X0NE_STEP_KEYS";

/// What a launch does on a lane that holds a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Op {
    /// The request is opened on the lane.
    Open,
    /// A chunk of its prompt.
    Prefill,
    /// A row: its next token.
    Decode,
    /// Its pages are zeroed and its lane freed.
    Release,
    /// Nothing of it: it holds its lane.
    Held,
}

/// A lane that holds a request, at one launch.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LaneLine {
    pub lane: usize,
    /// The request's number on its model (`Lane.id`).
    pub request: u64,
    /// Its batch key ([`key_text`]).
    pub key: String,
    pub op: Op,
}

/// One launch: its number, the step under way, the lanes that hold a
/// request, in lane order.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Record {
    pub seq: u64,
    pub step: u64,
    pub lanes: Vec<LaneLine>,
}

/// A line of the history: a launch, or the thread's stop and the count of
/// its launches.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Entry {
    Launch(Record),
    Stop { launches: u64 },
}

/// A batch key as the history writes it: `client:`, `sealed:` and 64 hex
/// digits, or `alone:` and the key's number.
#[must_use]
pub fn key_text(key: &BatchKey) -> String {
    match key {
        BatchKey::Client(k) => format!("client:{}", crate::cloud_config::hex(k)),
        BatchKey::Sealed(k) => format!("sealed:{}", crate::cloud_config::hex(k)),
        BatchKey::Alone(n) => format!("alone:{n}"),
    }
}

enum Sink {
    Memory(Arc<Mutex<Vec<Entry>>>),
    File(std::fs::File),
}

/// Where a step thread writes its history, and its counts.
pub struct StepKeys {
    sink: Sink,
    /// Records written.
    seq: u64,
    /// Launches made, counted apart from what was written.
    launches: u64,
}

/// What a test reads of a history kept in memory.
#[derive(Clone)]
pub struct History(Arc<Mutex<Vec<Entry>>>);

impl History {
    /// Every line so far.
    #[must_use]
    pub fn entries(&self) -> Vec<Entry> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl StepKeys {
    /// A history kept in memory, and what reads it.
    #[must_use]
    pub fn memory() -> (Self, History) {
        let lines = Arc::new(Mutex::new(Vec::new()));
        (Self::over(Sink::Memory(lines.clone())), History(lines))
    }

    /// A history written to `path`, created or emptied.
    ///
    /// # Errors
    /// The file cannot be opened for writing.
    pub fn to_file(path: &Path) -> std::io::Result<Self> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)?;
        Ok(Self::over(Sink::File(file)))
    }

    /// [`Self::to_file`] of the file [`ENV`] names; `None` when it names none.
    ///
    /// # Errors
    /// The file cannot be opened for writing.
    pub fn from_env() -> std::io::Result<Option<Self>> {
        match std::env::var_os(ENV) {
            Some(path) if !path.is_empty() => Self::to_file(Path::new(&path)).map(Some),
            _ => Ok(None),
        }
    }

    fn over(sink: Sink) -> Self {
        Self {
            sink,
            seq: 0,
            launches: 0,
        }
    }

    /// One more launch, recorded as `lanes` at step `step`. A line that
    /// cannot be written is not counted as written: the history says it is
    /// cut.
    fn launch(&mut self, step: u64, lanes: Vec<LaneLine>) {
        self.launches += 1;
        let entry = Entry::Launch(Record {
            seq: self.seq,
            step,
            lanes,
        });
        if self.write(entry) {
            self.seq += 1;
        }
    }

    /// The thread stops: the count of its launches.
    fn stop(&mut self) {
        let launches = self.launches;
        self.write(Entry::Stop { launches });
    }

    fn write(&mut self, entry: Entry) -> bool {
        match &mut self.sink {
            Sink::Memory(lines) => {
                lines
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(entry);
                true
            }
            Sink::File(file) => {
                let Ok(mut line) = serde_json::to_vec(&entry) else {
                    return false;
                };
                line.push(b'\n');
                // One write per line, flushed: a reader sees whole lines. A
                // line not written is said by the history itself (`whole`),
                // never on the TD's journal.
                file.write_all(&line).and_then(|()| file.flush()).is_ok()
            }
        }
    }
}

thread_local! {
    /// The recorder of this step thread, when its model was built with one.
    static RECORDER: std::cell::RefCell<Option<StepKeys>> = const { std::cell::RefCell::new(None) };
}

thread_local! {
    /// The request the last answer of a recording batch on this thread was
    /// served as ([`answered_as`]).
    static ANSWERED: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// The caller's thread of an answer of a recording batch, once the answer
/// is decided: the request it was served as (its number on its model, the
/// `request` of the history's lines), or none. Stage 4a: a
/// server names it in the answer (`x0ne.step_request`), so that a test in
/// another process joins each answer to the history file.
pub(crate) fn answered_as(request: Option<u64>) {
    ANSWERED.with(|a| a.set(request));
}

/// What [`answered_as`] said last on this thread, taken: none after.
pub(crate) fn take_answered() -> Option<u64> {
    ANSWERED.with(std::cell::Cell::take)
}

/// The step thread, as it starts, takes its recorder.
pub(crate) fn install(keys: StepKeys) {
    RECORDER.with(|r| *r.borrow_mut() = Some(keys));
}

/// A launch of this step thread at step `step`, its lanes as `lanes` gives
/// them: called only when the thread records.
pub(crate) fn launch(step: u64, lanes: impl FnOnce() -> Vec<LaneLine>) {
    RECORDER.with(|r| {
        if let Some(keys) = r.borrow_mut().as_mut() {
            keys.launch(step, lanes());
        }
    });
}

/// This step thread stops: its count of launches, then no more records.
pub(crate) fn stop() {
    RECORDER.with(|r| {
        if let Some(mut keys) = r.borrow_mut().take() {
            keys.stop();
        }
    });
}

/// The lines of a history file, as they are now.
///
/// # Errors
/// The file cannot be read, or a line is not an [`Entry`].
pub fn read(path: &Path) -> Result<Vec<Entry>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.lines()
        .map(|l| serde_json::from_str(l).map_err(|e| format!("{l}: {e}")))
        .collect()
}

/// The records of a history whose thread runs: numbered from 0 with no gap,
/// and no stop line.
///
/// # Errors
/// What is missing or out of place.
pub fn so_far(entries: &[Entry]) -> Result<Vec<Record>, String> {
    let mut records = Vec::with_capacity(entries.len());
    for (i, entry) in entries.iter().enumerate() {
        match entry {
            Entry::Launch(r) if r.seq == i as u64 => records.push(r.clone()),
            Entry::Launch(r) => {
                return Err(format!("line {i} is record {}, not {i}", r.seq));
            }
            Entry::Stop { .. } => return Err(format!("line {i} is a stop line")),
        }
    }
    Ok(records)
}

/// The records of a history whose thread has stopped: numbered from 0 with
/// no gap, then one stop line, last, whose count of launches is one more
/// than the last record's number (0 with no record).
///
/// # Errors
/// What is missing or out of place: the history is cut.
pub fn whole(entries: &[Entry]) -> Result<Vec<Record>, String> {
    let Some((Entry::Stop { launches }, launched)) = entries.split_last() else {
        return Err("no stop line at the end".into());
    };
    let records = so_far(launched)?;
    let recorded = records.last().map_or(0, |r| r.seq + 1);
    if recorded != *launches {
        return Err(format!(
            "{recorded} launches recorded, {launches} counted by the thread"
        ));
    }
    Ok(records)
}

#[cfg(test)]
mod tests;
