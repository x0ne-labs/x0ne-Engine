//! The images and the models a service may answer with, followed from one signed document to the
//! next (`x0ne_sdk::pins`): what is asked of the gateway, in what order, what is kept, and until
//! when a document is relied on. Every check is x0ne-sdk's; nothing the gateway gives is
//! trusted before it.
//!
//! A look reads the log on from what was kept, keeps that, then takes the document the log names
//! last. From the moment the log names a later one, the one before is relied on no more, whether
//! or not the later one comes. A log that cannot be read says nothing new: the document held
//! stays until the end its own reading gave it.
//!
//! A build with `dev-node` follows the TEST log, under the TEST archive key, and no other.

use crate::proxy::Fut;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError};
use std::time::Duration;
use x0ne_sdk::pins::{self, Document, Image, Latest, Reading, State};
#[cfg(not(feature = "dev-node"))]
use x0ne_sdk::pins::{advance, read, signed, to_ask};
#[cfg(feature = "dev-node")]
use x0ne_sdk::pins::{
    advance_under_test_keys as advance, read_under_test_keys as read,
    signed_under_test_keys as signed, to_ask_under_test_keys as to_ask,
};

/// What serves the log, its documents and their signatures: the gateway, or a test's double.
pub trait Served: Send + Sync {
    /// What is at `path` below the log's own, whole and of `max` bytes at most.
    fn get<'a>(&'a self, path: &'a str, max: usize) -> Fut<'a, Result<Vec<u8>, NotHad>>;
}

/// Why something of the log is not had, and whether what serves it said to come back later: that
/// says nothing of what it serves, so it is asked again soon and stops no start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotHad {
    pub why: String,
    pub later: bool,
}

impl<T: Into<String>> From<T> for NotHad {
    fn from(why: T) -> Self {
        let (why, later) = (why.into(), false);
        NotHad { why, later }
    }
}

/// A moment, by the clock the log's dates are in and by one that nobody sets back.
#[derive(Debug, Clone, Copy)]
pub struct Now {
    pub unix: u64,
    pub mono: Duration,
}

/// The longest reference read.
const MAX_REFERENCE_BYTES: usize = 1 << 20;

/// An image's reference and its signature: the bytes are those the document names, signed by the
/// archive key. The reference is judged whole, its signature again, where it is admitted
/// ([`crate::release::policy_under`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reference {
    pub json: Vec<u8>,
    pub signature: Vec<u8>,
}

/// The document held, and until when.
#[derive(Debug, Clone)]
pub struct Accepted {
    pub document: Document,
    /// By the SHA-256 the document names each by.
    references: BTreeMap<String, Arc<Reference>>,
    latest: Latest,
    /// When the log was read, and the last second at which that reading may be relied on.
    read: Now,
    until: u64,
}

impl Accepted {
    /// Whether the document may be relied on at `now`. By both clocks: one set back after the
    /// reading does not make it last longer.
    pub fn holds_at(&self, now: Now) -> bool {
        let lasts = self.until.saturating_sub(self.read.unix);
        now.unix <= self.until && now.mono.saturating_sub(self.read.mono).as_secs() <= lasts
    }

    /// The document in a line, then a line for each model with the start of its digest: one that
    /// changes under the same name is a line not said before.
    fn followed_lines(&self) -> Vec<String> {
        let images = self.document.images().iter().map(|i| i.version.as_str());
        let models = self.document.models();
        let first = format!(
            "document {} is followed: image {}; models: {}",
            self.document.serial(),
            images.collect::<Vec<_>>().join(", "),
            models.len()
        );
        let each = models
            .iter()
            .map(|m| format!("model {}: sha256 {:.16}", m.name, m.digest_hex));
        std::iter::once(first).chain(each).collect()
    }

    /// `now` in Unix seconds, never before what has passed since the reading makes it: a clock
    /// set back brings back no image past its last second.
    fn unix_at(&self, now: Now) -> u64 {
        self.read
            .unix
            .saturating_add(now.since(self.read).as_secs())
    }

    /// Whether the image of this reference (its SHA-256) is accepted on `machine` at `now`.
    pub fn accepts(&self, reference_sha256: &str, machine: &str, now: Now) -> bool {
        self.images(now).any(|(image, _)| {
            image.reference_sha256 == reference_sha256
                && image.machine_types.iter().any(|m| m == machine)
        })
    }

    /// Whether `other` accepts the same document with the same references had.
    fn same_as(&self, other: &Accepted) -> bool {
        self.latest == other.latest && self.references.keys().eq(other.references.keys())
    }

    /// The images accepted at `now` whose reference is had, in the document's order.
    pub fn images(&self, now: Now) -> impl Iterator<Item = (&Image, &Reference)> {
        let now = self.unix_at(now);
        let images = self.document.images().iter();
        let accepted = move |i: &&Image| i.accepted_until_unix.is_none_or(|until| now <= until);
        images.filter(accepted).filter_map(|image| {
            let reference = self.references.get(&image.reference_sha256)?;
            Some((image, &**reference))
        })
    }
}

/// Why no image and no model is accepted now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stopped {
    /// The log was not read, and no document is held that may still be relied on.
    Unread(String),
    /// What was read of the log could not be kept, or what was kept does not read.
    Unkept(String),
    /// The log was read whole: it names no document for this service.
    Unnamed,
    /// The document the log names last accepts no image.
    NoImage,
    /// The document the log names last did not come, or is refused.
    Withheld(String),
    /// The document the log names last, or its references: the gateway said to come back later.
    Later(String),
}

impl Stopped {
    fn not_had(e: NotHad) -> Self {
        if e.later {
            Stopped::Later(e.why)
        } else {
            Stopped::Withheld(e.why)
        }
    }
}

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Stopped::Unread(why) => write!(f, "the transparency log was not read: {why}"),
            Stopped::Unkept(why) => write!(f, "what was read of the log is not kept: {why}"),
            Stopped::Unnamed => {
                write!(f, "the transparency log names no document for this service")
            }
            Stopped::NoImage => {
                write!(
                    f,
                    "x0ne's last signed document accepts no image for this service"
                )
            }
            Stopped::Withheld(why) => {
                write!(
                    f,
                    "the last document the transparency log names is not had: {why}"
                )
            }
            Stopped::Later(why) => {
                write!(
                    f,
                    "the last document the transparency log names is not had yet: {why}"
                )
            }
        }
    }
}

/// What a look came to: what is accepted after it, whether the log was read, whether the gateway
/// said to come back later for a part of it, and the lines to say of it, which may quote what was
/// served.
#[derive(Debug)]
pub struct Look {
    pub accepted: Result<Arc<Accepted>, Stopped>,
    pub read: bool,
    pub later: bool,
    pub said: Vec<String>,
}

struct Held {
    state: State,
    accepted: Option<Arc<Accepted>>,
}

/// One service, followed.
pub struct Follow {
    served: Box<dyn Served>,
    service: String,
    /// Where the state is kept between runs; other proxies may keep theirs there too.
    file: Option<PathBuf>,
    held: tokio::sync::Mutex<Held>,
    /// The document the log names last, as far as it was read: known before a look ends.
    last: std::sync::Mutex<Option<Latest>>,
}

impl Follow {
    /// Follows `service` on from what `file` keeps, from the log's first entry when nothing is
    /// there. A file that is there and does not read is an error: read as nothing, it would let
    /// the log go back.
    pub fn open(
        served: impl Served + 'static,
        service: &str,
        file: Option<PathBuf>,
    ) -> Result<Self, String> {
        let kept = file.as_deref().map(|f| kept_in(f, service)).transpose()?;
        let state = kept.flatten().unwrap_or_else(|| State::first(service));
        Ok(Follow {
            served: Box::new(served),
            service: service.into(),
            file,
            held: tokio::sync::Mutex::new(Held {
                state,
                accepted: None,
            }),
            last: std::sync::Mutex::default(),
        })
    }

    /// Whether the log, as far as it was read, still names the document of `accepted` last.
    fn still_names(&self, accepted: &Accepted) -> bool {
        self.last().as_ref() == Some(&accepted.latest)
    }

    fn last(&self) -> std::sync::MutexGuard<'_, Option<Latest>> {
        self.last.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Goes on from `state`, the log as read further: a document it no longer names last is
    /// relied on no more, here and by whoever took it from a look before ([`Watch::accepted`]).
    fn goes_on_from(&self, held: &mut Held, state: State) {
        held.accepted.take_if(|a| Some(&a.latest) != state.latest());
        *self.last() = state.latest().cloned();
        held.state = state;
    }

    /// Reads the log on, and takes the document it names last. One look at a time.
    pub async fn look(&self, now: Now) -> Look {
        let mut held = self.held.lock().await;
        let (mut read, mut later, mut said) = (false, false, Vec::new());
        let accepted = self
            .look_on(&mut held, now, &mut read, &mut later, &mut said)
            .await;
        Look {
            accepted,
            read,
            later,
            said,
        }
    }

    async fn look_on(
        &self,
        held: &mut Held,
        now: Now,
        read: &mut bool,
        later: &mut bool,
        said: &mut Vec<String>,
    ) -> Result<Arc<Accepted>, Stopped> {
        self.catch_up(held).map_err(Stopped::Unkept)?;
        let reading = match self.read_log(&held.state, now.unix).await {
            Ok(reading) => reading,
            Err(NotHad { why, later: wait }) => {
                *later = wait;
                let still = held.accepted.clone().filter(|a| a.holds_at(now));
                if still.is_some() {
                    said.push(format!("the transparency log was not read ({why})"));
                }
                return still.ok_or(Stopped::Unread(why));
            }
        };
        *read = true;
        said.extend(reading.passed_over);
        self.goes_on_from(held, reading.state);
        self.keep(&held.state).map_err(Stopped::Unkept)?;
        let latest = held.state.latest().ok_or(Stopped::Unnamed)?;
        let document = match &held.accepted {
            Some(a) => a.document.clone(),
            None => match self.document(latest, now.unix).await {
                Ok(document) => document,
                Err(e) => {
                    *later = e.later;
                    return Err(Stopped::not_had(e));
                }
            },
        };
        if document.images().is_empty() {
            return Err(Stopped::NoImage);
        }
        let had = held.accepted.as_deref().map(|a| &a.references);
        let (references, lacking) = self.references(&document, had, now.unix).await;
        *later = lacking.iter().any(|e| e.later);
        let lacking: Vec<_> = lacking.into_iter().map(|e| e.why).collect();
        if references.is_empty() {
            let (why, later) = (lacking.join("; "), *later);
            return Err(Stopped::not_had(NotHad { why, later }));
        }
        said.extend(lacking);
        let accepted = Arc::new(Accepted {
            document,
            references,
            latest: latest.clone(),
            read: now,
            until: reading.expires_at,
        });
        held.accepted = Some(accepted.clone());
        Ok(accepted)
    }

    /// The log read on from `state` to the checkpoint served.
    async fn read_log(&self, state: &State, now: u64) -> Result<Reading, NotHad> {
        let note = self.served.get("checkpoint", pins::MAX_NOTE_BYTES).await?;
        let note = String::from_utf8(note).map_err(|_| "a checkpoint that is not text")?;
        let mut bundles = Vec::new();
        for path in to_ask(state, &note, now).map_err(|r| r.to_string())? {
            bundles.push(self.served.get(&path, pins::MAX_BUNDLE_BYTES).await?);
        }
        Ok(advance(state, &note, &bundles, now).map_err(|r| r.to_string())?)
    }

    /// The document `latest` names, and its signature, verified.
    async fn document(&self, latest: &Latest, now: u64) -> Result<Document, NotHad> {
        let path = format!("service-pins/{}.json", crate::hex(&latest.sha256));
        let document = self.served.get(&path, pins::MAX_DOCUMENT_BYTES).await?;
        let path = path + ".sig";
        let signature = self.served.get(&path, pins::MAX_SIGNATURE_BYTES).await?;
        Ok(read(&document, &signature, latest, now).map_err(|r| r.to_string())?)
    }

    /// The references of `document`'s images, those of `had` not asked for again, and a line for
    /// each that is not had.
    async fn references(
        &self,
        document: &Document,
        had: Option<&BTreeMap<String, Arc<Reference>>>,
        now: u64,
    ) -> (BTreeMap<String, Arc<Reference>>, Vec<NotHad>) {
        let (mut references, mut lacking) = (BTreeMap::new(), Vec::new());
        for image in document.images() {
            let sha256 = &image.reference_sha256;
            let reference = match had.and_then(|had| had.get(sha256)) {
                Some(reference) => Ok(reference.clone()),
                None => self.reference(sha256, now).await.map(Arc::new),
            };
            match reference {
                Ok(reference) => drop(references.insert(sha256.clone(), reference)),
                Err(NotHad { why, later }) => lacking.push(NotHad {
                    why: format!(
                        "image {} is left out, its reference is not had: {why}",
                        image.version
                    ),
                    later,
                }),
            }
        }
        (references, lacking)
    }

    async fn reference(&self, sha256: &str, now: u64) -> Result<Reference, NotHad> {
        use sha2::{Digest, Sha256};
        let path = format!("references/{sha256}.json");
        let json = self.served.get(&path, MAX_REFERENCE_BYTES).await?;
        if crate::hex(&Sha256::digest(&json)) != sha256 {
            return Err("not the bytes the document names".into());
        }
        let path = path + ".sig";
        let signature = self.served.get(&path, pins::MAX_SIGNATURE_BYTES).await?;
        // One served wrong is not kept: it is asked for again at the next look.
        signed(&json, &signature, now).map_err(|r| r.to_string())?;
        Ok(Reference { json, signature })
    }

    /// Goes on from the file when another proxy read further there.
    fn catch_up(&self, held: &mut Held) -> Result<(), String> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        let there = crate::off_worker(|| kept_in(file, &self.service))?;
        if let Some(there) = there.filter(|there| there.size() > held.state.size()) {
            self.goes_on_from(held, there);
        }
        Ok(())
    }

    /// Keeps `state` in the file, unless what is there was read as far or further. Read as far
    /// and not the same, it is of another log.
    fn keep(&self, state: &State) -> Result<(), String> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        crate::off_worker(|| {
            let _turn = turn_of(file)?;
            match kept_in(file, &self.service)? {
                Some(there) if there.size() == state.size() && there != *state => Err(format!(
                    "{}: another log of the same length was read there",
                    file.display()
                )),
                Some(there) if there.size() >= state.size() => Ok(()),
                _ => crate::wire::write_private(file, state.to_text().as_bytes())?.durable(),
            }
        })
    }
}

/// How often the log is read again, and how soon at the earliest after a look.
const LOOK_EVERY: Duration = Duration::from_hours(24);
pub const LOOK_AGAIN: Duration = Duration::from_secs(60);
/// Up to how much later than [`LOOK_AGAIN`], drawn each time, a gateway that said to come back
/// later is asked: proxies that it told so together do not come back together.
const LOOK_APART_MS: u16 = 30_000;

/// A service followed while the proxy runs: what is accepted at each moment, and when the log
/// is due to be read again.
pub struct Watch {
    follow: Follow,
    clock: Box<dyn Fn() -> Now + Send + Sync>,
    /// One look at a time: those that come meanwhile take what it came to.
    turn: tokio::sync::Mutex<()>,
    seen: std::sync::Mutex<Seen>,
}

/// What the last look came to, when it ended, how long after it the next is due, and what was
/// said of it.
struct Seen {
    accepted: Result<Arc<Accepted>, Stopped>,
    looked: Option<Now>,
    wait: Duration,
    said: Vec<String>,
}

impl Now {
    /// How long ago `then` was, by the clock that says the most: the monotonic one does not count
    /// the time a machine slept, the wall clock may be set back.
    fn since(self, then: Now) -> Duration {
        let wall = Duration::from_secs(self.unix.saturating_sub(then.unix));
        self.mono.saturating_sub(then.mono).max(wall)
    }
}

impl Watch {
    pub fn new(follow: Follow, clock: impl Fn() -> Now + Send + Sync + 'static) -> Self {
        Watch {
            follow,
            clock: Box::new(clock),
            turn: tokio::sync::Mutex::default(),
            seen: std::sync::Mutex::new(Seen {
                accepted: Err(Stopped::Unread("not yet".into())),
                looked: None,
                wait: Duration::ZERO,
                said: Vec::new(),
            }),
        }
    }

    fn seen(&self) -> std::sync::MutexGuard<'_, Seen> {
        self.seen.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The time, by the clocks this watch reads.
    pub fn now(&self) -> Now {
        (self.clock)()
    }

    /// What is accepted now: the document of the last look, while it may be relied on. Not from
    /// the moment the log is read to name a later one, though the look that read it goes on.
    pub fn accepted(&self) -> Result<Arc<Accepted>, Stopped> {
        let accepted = self.seen().accepted.clone()?;
        if !self.follow.still_names(&accepted) {
            Err(Stopped::Later("the log was just read to name it".into()))
        } else if accepted.holds_at(self.now()) {
            Ok(accepted)
        } else {
            Err(Stopped::Unread("the last reading is too old".into()))
        }
    }

    /// Where nothing is accepted, waits for the look under way, if any, to end.
    pub async fn settle(&self) {
        if self.accepted().is_err() {
            drop(self.turn.lock().await);
        }
    }

    /// Reads the log on now, and says what is to be said of it.
    pub async fn look(self: &Arc<Self>) {
        let watch = self.clone();
        whole(async move {
            let _turn = watch.turn.lock().await;
            watch.look_and_say().await;
        })
        .await;
    }

    /// Reads the log on for a node whose image is not accepted, or for a question that nothing
    /// is accepted for, unless it was read less than a minute ago. True when something else is
    /// accepted than before the call: then the node is worth asking again.
    pub async fn look_again(self: &Arc<Self>) -> bool {
        let before = self.accepted().ok();
        let watch = self.clone();
        whole(async move {
            let _turn = watch.turn.lock().await;
            let looked = watch.seen().looked;
            if looked.is_none_or(|then| watch.now().since(then) >= LOOK_AGAIN) {
                watch.look_and_say().await;
            }
        })
        .await;
        let same = |now: &Accepted| before.as_deref().is_some_and(|before| before.same_as(now));
        self.accepted().is_ok_and(|now| !same(&now))
    }

    async fn look_and_say(&self) {
        for line in self.look_in_turn().await {
            let at = crate::time::rfc3339(crate::time::now_unix());
            let line = crate::say::line(&line, crate::say::QUOTED_MAX);
            crate::say::err(&format!("{at} proxy pins {line}"));
        }
    }

    /// One look, and its lines when they are not those of the look before.
    async fn look_in_turn(&self) -> Vec<String> {
        let look = self.follow.look(self.now()).await;
        let mut said = look.said;
        match &look.accepted {
            Ok(accepted) => said.extend(accepted.followed_lines()),
            Err(why) => said.push(format!("nothing is accepted, no question is sent: {why}")),
        }
        // Half of what is left to rely on, where that comes before a day; the least wait where
        // the look read nothing, accepted nothing or was told to come back later.
        let wait = match &look.accepted {
            Ok(a) if look.read && !look.later => {
                LOOK_EVERY.min(Duration::from_secs(a.until.saturating_sub(a.read.unix)) / 2)
            }
            _ => LOOK_AGAIN,
        };
        let drawn = u16::from_le_bytes(crate::random_bytes()) % LOOK_APART_MS;
        let apart = Duration::from_millis(if look.later { drawn.into() } else { 0 });
        let mut seen = self.seen();
        let news = said.iter().filter(|line| !seen.said.contains(line));
        let news = news.cloned().collect();
        *seen = Seen {
            accepted: look.accepted,
            looked: Some(self.now()),
            wait: wait.max(LOOK_AGAIN) + apart,
            said,
        };
        news
    }

    /// How long until the log is due to be read again.
    pub fn next_look(&self) -> Duration {
        let seen = self.seen();
        let since = seen.looked.map(|then| self.now().since(then));
        since.map_or(Duration::ZERO, |since| seen.wait.saturating_sub(since))
    }

    /// Has the log read as it comes due, by one task that ends with this watch. `step`: how
    /// often at least it looks at the clocks, since a sleep does not count the time a machine
    /// slept.
    pub fn keep_reading(self: &Arc<Self>, step: Duration) {
        let watch = Arc::downgrade(self);
        tokio::spawn(async move {
            while let Some(watch) = watch.upgrade() {
                if watch.next_look().is_zero() {
                    watch.look().await;
                }
                let due = watch.next_look();
                drop(watch);
                tokio::time::sleep(step.min(due)).await;
            }
        });
    }
}

/// Runs a look to its end, in a task of its own: a client that leaves drops the question that
/// asked for it, and would drop with it what was read of the log.
async fn whole(look: impl std::future::Future<Output = ()> + Send + 'static) {
    if let Err(e) = tokio::spawn(look).await {
        // Anything but a panic: the runtime ends, and this task with it.
        if let Ok(panic) = e.try_into_panic() {
            std::panic::resume_unwind(panic);
        }
    }
}

/// How often the turn of a file is asked for, and how long apart: 5 s in all, for a keep that
/// takes the time of a small file's sync.
const TURN_ASKS: u32 = if cfg!(test) { 2 } else { 50 };
const TURN_APART: Duration = Duration::from_millis(100);

/// The turn of those who keep a state in `file`, in this process and in others, until it is
/// dropped: a lock on `<file>.lock`, which stays there, since each keep replaces `file` itself.
fn turn_of(file: &Path) -> Result<std::fs::File, String> {
    use std::os::unix::fs::OpenOptionsExt as _;
    let mut name = file.as_os_str().to_owned();
    name.push(".lock");
    let lock = PathBuf::from(name);
    let at = |e: std::io::Error| format!("{}: {e}", lock.display());
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(false).mode(0o600);
    let turn = crate::wire::open_regular_with(&mut options, &lock).map_err(at)?;
    for ask in 0..TURN_ASKS {
        if ask > 0 {
            std::thread::sleep(TURN_APART);
        }
        match turn.try_lock() {
            Ok(()) => return Ok(turn),
            Err(std::fs::TryLockError::WouldBlock) => {}
            Err(std::fs::TryLockError::Error(e)) => return Err(at(e)),
        }
    }
    Err(format!("{}: held by another proxy", lock.display()))
}

/// The state kept in `file` for `service`, `None` when nothing is there.
fn kept_in(file: &Path, service: &str) -> Result<Option<State>, String> {
    let at = |e: String| format!("{}: {e}", file.display());
    let text = crate::release::kept_text(file).map_err(at)?;
    text.map(|text| State::from_text(service, &text).map_err(at))
        .transpose()
}

#[cfg(all(test, feature = "dev-node"))]
#[path = "follow_tests.rs"]
mod tests;
