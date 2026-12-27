// SPDX-License-Identifier: Apache-2.0
//! The images and the models a service may answer with, as one signed document its clients
//! follow. Each document is named in the transparency log by an entry of its own type, numbered
//! from 1 without a gap for each service. A client reads every entry added since its last visit
//! (`log_range`) up to a checkpoint cosigned lately, so it knows that the document it takes is in
//! the log, that nothing it read before was rewritten, and that no later document is there.
//!
//! What a log entry names is not what is applied: the document's signature by the pinned
//! archive key and its content are checked here too (`read`). A reading that verified is kept
//! whether or not the document it names then comes: from there on that document alone will do,
//! and who holds it back stops the client, it does not leave it on the one before.
//!
//! No file and no network here: the caller brings the bytes and keeps the state.

use crate::archive_key;
use crate::cloud_config::hex_array;
use crate::log_range::{self, Range};
use crate::tlog::{self, Hash};
use crate::transparency::Policy;
use serde::Deserialize;
use sha2::{Digest as _, Sha256};

/// The document's schema, and the first line of the log entry that names one.
pub const SCHEMA: &str = "x0ne-engine/service-pins/v1";
/// The longest document read.
pub const MAX_DOCUMENT_BYTES: usize = 64 * 1024;
/// How old the cosignatures of the checkpoint read may be: two daily renewals missed, not three.
/// A log whose own bound is shorter keeps it.
pub const MAX_AGE_S: u64 = 3 * 24 * 3600;

/// The last document a log names for a service: its number and the SHA-256 of its bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Latest {
    /// Its name, which the client has from its program or its user, never from the service. Not
    /// its address, which can change when the log cannot: `x0ne.co/service/inference`.
    pub service: String,
    pub serial: u64,
    pub sha256: Hash,
}

impl Latest {
    pub fn of(service: &str, serial: u64, document: &[u8]) -> Self {
        Latest {
            service: service.into(),
            serial,
            sha256: Sha256::digest(document).into(),
        }
    }

    /// The log entry that names it.
    pub fn entry(&self) -> Vec<u8> {
        let (service, serial) = (&self.service, self.serial);
        let sha256 = tlog::hex(&self.sha256);
        format!("{SCHEMA}\nservice {service}\nserial {serial}\nsha256 {sha256}\n").into_bytes()
    }

    /// The document an entry names, when it is written as [`Self::entry`] writes one, to the
    /// byte.
    fn named(entry: &[u8]) -> Option<Self> {
        let text = std::str::from_utf8(entry).ok()?;
        let text = text.strip_prefix(SCHEMA)?.strip_prefix("\nservice ")?;
        let (service, text) = text.split_once("\nserial ")?;
        let (serial, sha256) = text.strip_suffix('\n')?.split_once("\nsha256 ")?;
        let latest = Latest {
            service: Some(service).filter(|s| is_word(s))?.into(),
            serial: tlog::decimal(serial).ok()?,
            sha256: hex_array(sha256).ok()?,
        };
        (latest.entry() == entry).then_some(latest)
    }
}

/// The last document of `service` named once `entry` is read after `last`: the one it names when
/// its number is the next one, `last` otherwise. A log forgets nothing, so an entry that should
/// not be there stops no one: it is passed over, and why is returned, to say. A number too large
/// would otherwise have every later document passed over. Another service's entries are not this
/// one's to say anything of: two may share a log.
fn after(service: &str, last: Option<Latest>, entry: &[u8]) -> (Option<Latest>, Option<String>) {
    if !of_this_type(entry) {
        return (last, None);
    }
    let before = last.as_ref().map_or(0, |l| l.serial);
    match Latest::named(entry) {
        Some(named) if named.service != service => (last, None),
        Some(named) if before.checked_add(1) == Some(named.serial) => (Some(named), None),
        Some(Latest { serial, .. }) => {
            let why = format!("names document {serial} after document {before}");
            (last, Some(why))
        }
        None => (last, Some("names no document as it should".into())),
    }
}

/// The last document of `service` that a log's entries name, all of them read from the first.
pub fn last_of<'a>(service: &str, entries: impl Iterator<Item = &'a Vec<u8>>) -> Option<Latest> {
    entries.fold(None, |last, entry| after(service, last, entry).0)
}

/// Whether an entry says, by its first line, that it names a document of this type.
fn of_this_type(entry: &[u8]) -> bool {
    entry
        .strip_prefix(SCHEMA.as_bytes())
        .is_some_and(|rest| rest.starts_with(b"\n"))
}

/// What a client keeps between two readings: the service it follows, the log as far as it read
/// it, and the last document named there. The caller keeps it as text, and only once it is a
/// reading's result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct State {
    service: String,
    range: Range,
    latest: Option<Latest>,
}

impl State {
    /// Nothing read yet for `service`: the next reading takes the whole log.
    pub fn first(service: &str) -> Self {
        State {
            service: service.into(),
            range: Range::empty(),
            latest: None,
        }
    }

    /// The entries read.
    pub fn size(&self) -> u64 {
        self.range.size()
    }

    pub fn latest(&self) -> Option<&Latest> {
        self.latest.as_ref()
    }

    /// The entry of the last document named, if one is, or the service alone; then the range
    /// (`Range::to_text`).
    pub fn to_text(&self) -> String {
        let latest = self.latest.as_ref().map(Latest::entry);
        let first = latest.map_or_else(
            || format!("{SCHEMA}\nservice {}\n", self.service),
            |entry| String::from_utf8_lossy(&entry).into_owned(),
        );
        first + &self.range.to_text()
    }

    /// What [`Self::to_text`] wrote for `service`, to the byte. Anything else is refused,
    /// another service's state too.
    pub fn from_text(service: &str, text: &str) -> Result<Self, String> {
        let none = State::first(service).to_text();
        let none = none
            .strip_suffix(&Range::empty().to_text())
            .unwrap_or(&none);
        let rest = text
            .strip_prefix(none)
            .ok_or_else(|| format!("not a state for {service}"))?;
        let (latest, range) = if rest.starts_with("serial ") {
            let ends = rest
                .match_indices('\n')
                .nth(1)
                .ok_or("cut in its first entry")?
                .0
                + 1;
            let (entry, range) = text.split_at(none.len() + ends);
            let latest =
                Latest::named(entry.as_bytes()).ok_or("its first entry names no document")?;
            (Some(latest), range)
        } else {
            (None, rest)
        };
        Ok(State {
            service: service.into(),
            range: Range::from_text(range)?,
            latest,
        })
    }
}

/// One reading that verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reading {
    /// What to keep in place of the state given.
    pub state: State,
    /// The entries of this document type that do not count, each with its index and why: x0ne's
    /// fault, to say to the user.
    pub passed_over: Vec<String>,
    /// The last second at which this reading may be relied on.
    pub expires_at: u64,
}

/// Why a reading is refused. The state given stays the one to keep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refused {
    /// Not a checkpoint of the pinned log, or not cosigned lately by enough witnesses.
    Checkpoint(String),
    /// The checkpoint is of a smaller log than the one read before.
    Rollback { read: u64, shown: u64 },
    /// Not the entry bundles that lead from the state to the checkpoint's size.
    Entries(String),
    /// The entries read do not give the root signed: they are not the log's, or the log is no
    /// longer the one read before.
    Root { size: u64 },
}

impl Refused {
    /// The step that refused, as `transparency::Inconsistent::step` names those of a proof.
    pub fn step(&self) -> &'static str {
        match self {
            Refused::Checkpoint(_) => "log-checkpoint",
            Refused::Rollback { .. } => "log-rollback",
            Refused::Entries(_) => "log-entries",
            Refused::Root { .. } => "log-root",
        }
    }
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refused::Checkpoint(e) => write!(f, "the log's checkpoint: {e}"),
            Refused::Rollback { read, shown } => write!(
                f,
                "the log shown has {shown} entries, {read} were read before: it went back"
            ),
            Refused::Entries(e) => write!(f, "the log's entries: {e}"),
            Refused::Root { size } => write!(
                f,
                "the entries read do not give the root signed at size {size}: they are not the \
                 log's, or it is no longer the log read before"
            ),
        }
    }
}

/// The checkpoint, once the pinned log signed it, enough witnesses cosigned it lately and it is
/// no smaller than what was read, with the last second at which it is relied on.
fn open(
    state: &State,
    checkpoint: &str,
    policy: &Policy,
    now: u64,
) -> Result<(tlog::Checkpoint, u64), Refused> {
    let policy = Policy {
        max_age_s: policy.max_age_s.min(MAX_AGE_S),
        ..policy.clone()
    };
    let (shown, expires_at) = policy
        .open_at(checkpoint, now)
        .map_err(Refused::Checkpoint)?;
    let (read, size) = (state.size(), shown.size);
    if size < read {
        return Err(Refused::Rollback { read, shown: size });
    }
    Ok((shown, expires_at))
}

/// The most entries read on at once: a log's size is its word, and the list of what to ask for
/// is as long as it says.
const MAX_ENTRIES: u64 = 1 << 18;

/// The entry bundles that [`advance`] is to be given, by their paths below the log's own, in its
/// order. Asked for only once the checkpoint verifies: its size says how many there are.
pub fn to_ask(
    state: &State,
    checkpoint: &str,
    policy: &Policy,
    now: u64,
) -> Result<Vec<String>, Refused> {
    let (shown, _) = open(state, checkpoint, policy, now)?;
    if shown.size - state.size() > MAX_ENTRIES {
        return Err(Refused::Entries(format!(
            "{} are shown and {} were read: more than {MAX_ENTRIES} to read at once",
            shown.size,
            state.size()
        )));
    }
    let bundles = log_range::bundles(state.size(), shown.size);
    Ok(bundles
        .map(|(i, width)| log_range::bundle_path(i, width))
        .collect())
}

/// Reads on from `state` to the log that `checkpoint` signs, given the bundles that hold the
/// entries between ([`to_ask`]), each as served.
pub fn advance(
    state: &State,
    checkpoint: &str,
    bundles: &[Vec<u8>],
    policy: &Policy,
    now: u64,
) -> Result<Reading, Refused> {
    let (shown, expires_at) = open(state, checkpoint, policy, now)?;
    let read = state.size();
    let mut next = state.clone();
    let mut passed_over = Vec::new();
    let mut given = bundles.iter();
    for (index, width) in log_range::bundles(read, shown.size) {
        let refused = |e: String| {
            let path = log_range::bundle_path(index, width);
            Refused::Entries(format!("{path}: {e}"))
        };
        let bundle = given.next().ok_or_else(|| refused("not given".into()))?;
        let entries = log_range::entries_of(bundle, width).map_err(refused)?;
        // The first bundle is read whole: what it holds from before is known already.
        for (at, entry) in (index * tlog::TILE_WIDTH..).zip(entries) {
            if at < read {
                continue;
            }
            next.range.append(entry).map_err(refused)?;
            let (latest, why) = after(&next.service, next.latest, entry);
            next.latest = latest;
            passed_over.extend(why.map(|why| format!("entry {at}: {why}")));
        }
    }
    if given.next().is_some() {
        return Err(Refused::Entries("more bundles than asked".into()));
    }
    // Nothing read above counts before this: the root signed is that of these entries alone.
    if next.range.root() != shown.root {
        return Err(Refused::Root { size: shown.size });
    }
    Ok(Reading {
        state: next,
        passed_over,
        expires_at,
    })
}

/// The document as x0ne writes it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Document {
    schema: String,
    service: String,
    serial: u64,
    images: Vec<Image>,
    models: Vec<Model>,
}

/// An image the service may run, by the SHA-256 of its signed reference.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Image {
    pub version: String,
    pub reference_sha256: String,
    pub machine_types: Vec<String>,
    /// The last second at which it is accepted, for an image on its way out.
    #[serde(default)]
    pub accepted_until_unix: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub name: String,
    pub digest_hex: String,
}

impl Document {
    /// `document` read as number `serial` of `service`. Whose bytes they are is not looked at
    /// here: a client asks `read`, and x0ne asks this of what it is about to sign.
    pub fn parse(document: &[u8], serial: u64, service: &str) -> Result<Self, String> {
        let read: Document = serde_json::from_slice(document).map_err(|e| e.to_string())?;
        read.check(serial, service)?;
        Ok(read)
    }

    pub fn serial(&self) -> u64 {
        self.serial
    }

    pub fn images(&self) -> &[Image] {
        &self.images
    }

    pub fn models(&self) -> &[Model] {
        &self.models
    }

    /// The image whose reference has these bytes, on that machine type, at `now`. One that the
    /// document does not list is refused: a document without an image withdraws it.
    pub fn image(&self, reference: &[u8], machine: &str, now: u64) -> Result<&Image, String> {
        let sha256 = tlog::hex(&Sha256::digest(reference));
        let image = self.images.iter().find(|i| i.reference_sha256 == sha256);
        let image = image.ok_or_else(|| {
            let serial = self.serial;
            format!("the image of reference {sha256} is not among those document {serial} accepts")
        })?;
        let version = &image.version;
        if let Some(until) = image.accepted_until_unix.filter(|until| now > *until) {
            return Err(format!(
                "image {version} is no longer accepted, since {until} (Unix time)"
            ));
        }
        if !image.machine_types.iter().any(|m| m == machine) {
            let on = image.machine_types.join(", ");
            return Err(format!(
                "image {version} is accepted on {on}, not on {machine:?}"
            ));
        }
        Ok(image)
    }

    /// The digest of a model's weights.
    pub fn model(&self, name: &str) -> Option<&str> {
        let model = self.models.iter().find(|m| m.name == name)?;
        Some(&model.digest_hex)
    }

    /// The rules its types do not hold: whose it is, and that each name, digest and reference
    /// is written one way, once.
    fn check(&self, serial: u64, service: &str) -> Result<(), String> {
        if self.schema != SCHEMA {
            return Err(format!("its schema is not {SCHEMA}"));
        }
        if self.service != service {
            return Err(format!("it is not for {service}"));
        }
        if self.serial != serial {
            return Err(format!("its number is {}, not {serial}", self.serial));
        }
        let images = self.images.iter();
        let references = images.clone().map(|i| i.reference_sha256.as_str());
        let models = self.models.iter();
        let digests = models.clone().map(|m| m.digest_hex.as_str());
        if !references.clone().chain(digests).all(is_sha256) {
            return Err("a digest is not 64 lower-case hex digits".into());
        }
        let machines = images.clone().flat_map(|i| i.machine_types.iter());
        let names = models.clone().map(|m| m.name.as_str());
        let words = images.clone().map(|i| i.version.as_str());
        let words = words
            .chain(machines.map(String::as_str))
            .chain(names.clone());
        if !words.clone().all(is_word) {
            return Err("a version, a machine type or a model's name is not a plain word".into());
        }
        if images.clone().any(|i| i.machine_types.is_empty()) {
            return Err("an image names no machine type".into());
        }
        if twice(references) || twice(names) {
            return Err("an image or a model is there twice".into());
        }
        Ok(())
    }
}

fn is_sha256(s: &str) -> bool {
    hex_array::<32>(s).is_ok_and(|bytes| tlog::hex(&bytes) == s)
}

fn is_word(s: &str) -> bool {
    (1..=128).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_graphic())
}

fn twice<'a>(mut names: impl Iterator<Item = &'a str>) -> bool {
    let mut seen = std::collections::HashSet::new();
    !names.all(|name| seen.insert(name))
}

/// The document `latest` names: its bytes have that digest, the pinned archive key signs them,
/// and they read as a document of that service with that number.
pub fn read(
    document: &[u8],
    signature: &[u8],
    latest: &Latest,
    key: &archive_key::Anchor,
    now: u64,
) -> Result<Document, String> {
    let (service, serial) = (&latest.service, latest.serial);
    let refused = |e: String| format!("service pins, document {serial}: {e}");
    if document.len() > MAX_DOCUMENT_BYTES {
        let len = document.len();
        return Err(refused(format!(
            "{len} bytes, more than {MAX_DOCUMENT_BYTES}"
        )));
    }
    if Latest::of(service, serial, document) != *latest {
        return Err(refused("not the bytes the log names".into()));
    }
    if signature.len() as u64 > crate::openpgp::MAX_SIGNATURE_BYTES {
        return Err(refused("its signature is too long".into()));
    }
    key.verify(document, signature, now)
        .map_err(|e| refused(format!("its signature: {e}")))?;
    Document::parse(document, serial, service).map_err(refused)
}

#[cfg(all(test, not(x0ne_sdk)))]
mod tests {
    use super::*;
    use crate::transparency::{self, test_log};

    const NOW: u64 = 1_800_000_000;
    const SERVICE: &str = "x0ne.co/service/inference";

    fn test_anchor() -> archive_key::Anchor {
        let keyring = archive_key::test_key::keyring();
        archive_key::Anchor::of(crate::openpgp::Cert::parse(&keyring))
    }

    fn named(serial: u64, document: &[u8]) -> Latest {
        Latest::of(SERVICE, serial, document)
    }

    fn entry(serial: u64, document: &[u8]) -> Vec<u8> {
        named(serial, document).entry()
    }

    /// The TEST log, by its entries.
    #[derive(Clone, Default)]
    struct Log(Vec<Vec<u8>>);

    impl Log {
        /// A log of `n` image references.
        fn of_references(n: u8) -> Self {
            Log((0..n).map(|i| transparency::entry(&[i])).collect())
        }

        /// The entries of documents 1 to `last`, each of the bytes "document N".
        fn documents(self, last: u64) -> Self {
            (1..=last).fold(self, |log, n| {
                log.and(entry(n, format!("document {n}").as_bytes()))
            })
        }

        fn and(mut self, entry: Vec<u8>) -> Self {
            self.0.push(entry);
            self
        }

        fn served(&self) -> test_log::MemoryLog {
            let mut log = test_log::MemoryLog::new();
            for entry in &self.0 {
                log.append_entry(entry.clone());
            }
            log
        }

        fn checkpoint(&self, cosigned: u64) -> String {
            self.served().checkpoint_note(cosigned)
        }

        fn bundles(&self, from: u64) -> Vec<Vec<u8>> {
            self.served().bundles(from)
        }

        fn read_from(&self, state: &State) -> Result<Reading, Refused> {
            let (checkpoint, bundles) = (self.checkpoint(NOW), self.bundles(state.size()));
            advance(state, &checkpoint, &bundles, &test_log::policy(), NOW)
        }

        fn read(&self) -> Reading {
            self.read_from(&State::first(SERVICE)).unwrap()
        }
    }

    /// A checkpoint that verifies and names more entries than one reading takes is refused, by the
    /// number it names: they are neither listed nor asked for.
    #[test]
    fn a_log_too_long_to_be_read_at_once_is_refused() {
        let log = Log::of_references(2);
        let read = log.read().state;
        let ask = |state: &State, size: u64| {
            let note = log.served().checkpoint_note_of(size, NOW);
            to_ask(state, &note, &test_log::policy(), NOW)
        };
        let first = State::first(SERVICE);
        let most = 1 << 18;
        assert_eq!(ask(&first, most).unwrap().len(), 1 << 10);
        assert_eq!(ask(&read, most + 2).unwrap().len(), (1 << 10) + 1);
        for (state, size) in [(&first, most + 1), (&read, most + 3), (&first, 1 << 62)] {
            let e = ask(state, size).unwrap_err();
            assert_eq!(e.step(), "log-entries");
            assert!(e.to_string().contains(&size.to_string()), "{e}");
        }
    }

    /// SECURITY: how much there is to ask for is read from a checkpoint that verifies, never from
    /// one that anybody could write with a size of their choice.
    #[test]
    fn what_to_ask_for_is_read_from_a_checkpoint_that_verifies() {
        let log = Log::of_references(200).and(entry(1, b"one"));
        let log = (0..99u8).fold(log, |log, i| log.and(transparency::entry(&[i, i])));
        let ask = |state: &State, note: &str| to_ask(state, note, &test_log::policy(), NOW);
        let first = State::first(SERVICE);
        let note = log.checkpoint(NOW);
        let whole = ["tile/entries/000", "tile/entries/001.p/44"];
        assert_eq!(ask(&first, &note).unwrap(), whole);
        let read = log.read().state;
        assert_eq!(ask(&read, &note).unwrap(), [""; 0]);
        let grown = log.and(entry(2, b"two"));
        assert_eq!(
            ask(&read, &grown.checkpoint(NOW)).unwrap(),
            ["tile/entries/001.p/45"]
        );
        let larger = note.replacen("\n300\n", "\n9000000000000\n", 1);
        assert_ne!(larger, note);
        let old = grown.checkpoint(NOW - MAX_AGE_S - 1);
        for note in [larger, old, String::new()] {
            assert!(matches!(ask(&first, &note), Err(Refused::Checkpoint(_))));
        }
        let short = Log::of_references(2).checkpoint(NOW);
        let back = Err(Refused::Rollback {
            read: 300,
            shown: 2,
        });
        assert_eq!(ask(&read, &short), back);
    }

    #[test]
    fn an_entry_names_a_document_by_its_number_and_its_digest() {
        assert_eq!(
            String::from_utf8(entry(7, b"abc")).unwrap(),
            "x0ne-engine/service-pins/v1\nservice x0ne.co/service/inference\nserial 7\nsha256 \
             ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n"
        );
    }

    /// The last document named is the one with the last number, wherever the reading stops and
    /// starts again, among entries of other types.
    #[test]
    fn the_last_document_named_is_found_from_any_state() {
        let log = Log::of_references(3)
            .and(entry(1, b"one"))
            .and(transparency::entry(b"r"))
            .and(entry(2, b"two"))
            .and(entry(3, b"three"))
            .and(transparency::entry(b"s"));
        let at = |n: usize| match n {
            0..4 => None,
            4..6 => Some(named(1, b"one")),
            6 => Some(named(2, b"two")),
            _ => Some(named(3, b"three")),
        };
        for k in 0..=log.0.len() {
            let before = Log(log.0[..k].to_vec()).read().state;
            assert_eq!((before.size(), before.latest()), (k as u64, at(k).as_ref()));
            let kept = State::from_text(SERVICE, &before.to_text()).unwrap();
            assert_eq!(kept, before);
            let whole = log.read_from(&kept).unwrap();
            assert_eq!(whole.state, log.read().state, "from {k}");
            assert_eq!(whole.state.latest(), at(8).as_ref());
            assert_eq!(whole.passed_over, [""; 0]);
        }
    }

    /// SECURITY: two services in one log, their entries mixed: a client sees its own service's
    /// alone. Counted together, the other's number 2 would follow this one's number 1, and stop
    /// its clients on a document that is not for them.
    #[test]
    fn two_services_in_one_log_each_see_their_own_documents() {
        const OTHER: &str = "x0ne.co/service/other";
        let other = |n, document: &[u8]| Latest::of(OTHER, n, document).entry();
        let log = Log::of_references(1)
            .and(other(1, b"other one"))
            .and(entry(1, b"one"))
            .and(other(2, b"other two"))
            .and(other(3, b"other three"))
            .and(entry(2, b"two"));
        for k in 0..=log.0.len() {
            let part = Log(log.0[..k].to_vec());
            for (service, last) in [
                (SERVICE, named(2, b"two")),
                (OTHER, Latest::of(OTHER, 3, b"other three")),
            ] {
                let before = part.read_from(&State::first(service)).unwrap();
                let whole = log.read_from(&before.state).unwrap();
                assert_eq!(whole.state.latest(), Some(&last), "from {k}");
                assert_eq!((before.passed_over, whole.passed_over), (vec![], vec![]));
                // What one keeps is not the other's to go on from.
                let kept = whole.state.to_text();
                assert_eq!(State::from_text(service, &kept), Ok(whole.state));
                let not = if service == OTHER { SERVICE } else { OTHER };
                assert!(State::from_text(not, &kept).is_err());
                assert!(State::from_text(not, &before.state.to_text()).is_err());
            }
        }
        // Nor where the other's name is as long, so that all that follows it is in its place.
        let twin = SERVICE.replace("inference", "inferencf");
        assert_eq!(twin.len(), SERVICE.len());
        for log in [&log, &Log::of_references(1)] {
            let kept = log.read_from(&State::first(SERVICE)).unwrap().state;
            let refused = State::from_text(&twin, &kept.to_text()).unwrap_err();
            assert_eq!(refused, format!("not a state for {twin}"));
        }
    }

    /// The same across bundles: from any side of the 256th entry.
    #[test]
    fn a_reading_crosses_the_bundles_of_a_long_log() {
        let mut log = Log((0..600u32).map(|i| i.to_be_bytes().to_vec()).collect());
        log.0[255] = entry(1, b"one");
        log.0[256] = entry(2, b"two");
        log.0[599] = entry(3, b"three");
        for k in [0, 1, 254, 255, 256, 257, 511, 512, 513, 599, 600] {
            let before = Log(log.0[..k].to_vec()).read().state;
            let whole = log.read_from(&before).unwrap().state;
            assert_eq!(
                (whole.size(), whole.latest()),
                (600, Some(&named(3, b"three"))),
                "{k}"
            );
        }
    }

    /// SECURITY: a service that holds back the last document cannot show a fresh checkpoint
    /// over it: the entries it gives, short by any number, changed, moved or doubled, are
    /// refused, and so are other bundles than those asked.
    #[test]
    fn entries_held_back_or_changed_are_refused() {
        let log = Log::of_references(4)
            .and(entry(1, b"one"))
            .and(entry(2, b"two"));
        let (note, policy) = (log.checkpoint(NOW), test_log::policy());
        for k in 0..6 {
            let before = Log(log.0[..k].to_vec()).read().state;
            let given = |b: &[Vec<u8>]| advance(&before, &note, b, &policy, NOW);
            assert_eq!(
                given(&log.bundles(0)).unwrap().state.latest(),
                Some(&named(2, b"two"))
            );
            for n in 0..6 {
                let short = Log(log.0[..n].to_vec()).bundles(0);
                assert!(
                    matches!(given(&short), Err(Refused::Entries(_))),
                    "{k}, {n} given"
                );
            }
            let refused = |l: &Log| {
                assert!(matches!(
                    given(&l.bundles(0)),
                    Err(Refused::Root { size: 6 })
                ))
            };
            for i in k..6 {
                let mut other = log.clone();
                other.0[i][0] ^= 1;
                refused(&other);
                other = log.clone();
                other.0[i] = log.0[(i + 1) % 6].clone();
                refused(&other);
            }
            let mut other = log.clone();
            other.0[5] = entry(1, b"one more");
            refused(&other);
            let twice = [log.bundles(0), log.bundles(0)].concat();
            for wrong in [vec![], vec![vec![]], twice] {
                assert!(matches!(given(&wrong), Err(Refused::Entries(_))));
            }
            let more = log.clone().and(entry(3, b"three")).bundles(0);
            assert!(matches!(given(&more), Err(Refused::Entries(_))));
        }
    }

    /// SECURITY: a log that is not the one read before, though its log and its witness sign it:
    /// smaller, or with another past, of the same size or larger.
    #[test]
    fn a_log_gone_back_or_rewritten_is_refused() {
        let log = Log::of_references(5).and(entry(2, b"two"));
        let read = log.read().state;
        for shown in 0..6 {
            let back = Log(log.0[..shown].to_vec());
            let shown = shown as u64;
            assert_eq!(
                back.read_from(&read),
                Err(Refused::Rollback { read: 6, shown })
            );
        }
        for i in 0..6 {
            let mut other = log.clone();
            other.0[i] = entry(3, b"other");
            assert_eq!(
                other.read_from(&read),
                Err(Refused::Root { size: 6 }),
                "{i}"
            );
            let grown = other.and(entry(4, b"four"));
            assert_eq!(
                grown.read_from(&read),
                Err(Refused::Root { size: 7 }),
                "{i}"
            );
            assert!(grown.read_from(&State::first(SERVICE)).is_ok());
        }
    }

    /// SECURITY: a number other than the next one never brings an older document back, and an
    /// entry of this type written another way is not one. Neither stops the clients for good,
    /// which a log that forgets nothing would: it is said, and the next good entry counts.
    #[test]
    fn an_entry_that_does_not_count_is_said_and_passed_over() {
        let good = String::from_utf8(entry(8, b"eight")).unwrap();
        let bad = [
            entry(7, b"seven again"),
            entry(6, b"six"),
            entry(0, b"none"),
            entry(9, b"nine"),
            entry(u64::MAX, b"the last there can be"),
            good.trim_end().into(),
            format!("{good}\n").into(),
            format!("{good}x").into(),
            good.replace("serial 8", "serial 08").into(),
            good.replace("serial 8", "serial 18446744073709551616")
                .into(),
            good.replace("serial ", "serial  ").into(),
            good.replace("service x0ne.co/service/inference\n", "")
                .into(),
            good.replace("x0ne.co/service/inference", "").into(),
            good.replace("service/inference", "service inference")
                .into(),
            good.replace("sha256 ", "sha256 A").into(),
            good.to_uppercase()
                .replacen("X0NE-ENGINE/SERVICE-PINS/V1", SCHEMA, 1)
                .into(),
            good.replace('\n', "\r\n").replacen("\r\n", "\n", 1).into(),
            format!("{SCHEMA}\n").into(),
            [good.as_bytes(), &[0xff]].concat(),
        ];
        for entry_given in bad {
            let what = String::from_utf8_lossy(&entry_given).into_owned();
            let log = Log::of_references(1).documents(7).and(entry_given);
            let r = log.read();
            assert_eq!(r.state.latest(), Some(&named(7, b"document 7")), "{what:?}");
            assert_eq!(r.passed_over.len(), 1, "{what:?}");
            assert!(
                r.passed_over[0].starts_with("entry 8: "),
                "{:?}",
                r.passed_over
            );
            assert!(r.passed_over[0].bytes().all(|b| (b' '..0x7f).contains(&b)));
            let then = log.and(entry(8, b"eight")).read_from(&r.state).unwrap();
            assert_eq!(then.state.latest(), Some(&named(8, b"eight")));
            assert_eq!(then.passed_over, [""; 0], "said once");
        }
        // Another type, whatever its name starts with: nothing is said of it.
        for other in [
            "x0ne-engine/service-pins/v10\nserial 9\n",
            "x0ne-engine/service-pins\n",
            "",
        ] {
            let r = Log::of_references(1).documents(7).and(other.into()).read();
            let read = (r.state.latest(), r.passed_over.len());
            assert_eq!(read, (Some(&named(7, b"document 7")), 0));
        }
    }

    /// SECURITY: a checkpoint is read when the pinned log signs it and enough witnesses
    /// cosigned it in the last three days, though the log's own bound be longer; and the reading
    /// is not relied on past that. A shorter bound of the log is kept.
    #[test]
    fn a_checkpoint_unsigned_or_cosigned_too_long_ago_is_refused() {
        let log = Log::of_references(2).and(entry(1, b"one"));
        let day = 24 * 3600;
        let at = |note: &str, max_age_s: u64| {
            let policy = Policy {
                max_age_s,
                ..test_log::policy()
            };
            advance(&State::first(SERVICE), note, &log.bundles(0), &policy, NOW)
                .map(|r| r.expires_at)
        };
        for (own, bound) in [(7 * day, 3 * day), (3 * day, 3 * day), (day, day)] {
            for age in [0, 1, bound - 1, bound] {
                assert_eq!(at(&log.checkpoint(NOW - age), own), Ok(NOW - age + bound));
            }
            for age in [bound + 1, 7 * day] {
                let r = at(&log.checkpoint(NOW - age), own);
                assert!(matches!(r, Err(Refused::Checkpoint(_))), "{age}");
            }
        }
        let note = log.checkpoint(NOW);
        let lines: Vec<&str> = note.lines().collect();
        let without = |skip: usize| {
            let kept = lines.iter().enumerate().filter(|(i, _)| *i != skip);
            kept.map(|(_, l)| format!("{l}\n")).collect::<String>()
        };
        let ahead = log.checkpoint(NOW + day);
        let others = [
            without(lines.len() - 1),
            without(lines.len() - 2),
            note.replacen("\n3\n", "\n4\n", 1),
            note.replacen("test.invalid", "test.invalie", 1),
            String::new(),
            ahead,
        ];
        for other in others {
            let r = at(&other, 7 * day);
            assert!(matches!(r, Err(Refused::Checkpoint(_))), "{other}: {r:?}");
        }
    }

    /// The kept text reads back only as written.
    #[test]
    fn a_state_changed_by_a_byte_is_not_the_same_state() {
        let state = Log::of_references(5).documents(12).read().state;
        let text = state.to_text();
        assert_eq!(State::from_text(SERVICE, &text), Ok(state.clone()));
        for i in 0..text.len() {
            for &byte in b"01A \n=" {
                let mut other = text.clone().into_bytes();
                other[i] = byte;
                let other = String::from_utf8(other).unwrap();
                let read = State::from_text(SERVICE, &other);
                assert!(other == text || read != Ok(state.clone()), "{other:?}");
                assert!(
                    read.is_err() || read.unwrap().to_text() == other,
                    "{other:?}"
                );
            }
            assert!(State::from_text(SERVICE, &text[..i]).is_err(), "cut at {i}");
        }
        for other in [
            format!("{text}\n"),
            format!("\n{text}"),
            format!("{text}{text}"),
        ] {
            assert!(State::from_text(SERVICE, &other).is_err());
        }
        let first = State::first(SERVICE);
        assert_eq!(State::from_text(SERVICE, &first.to_text()), Ok(first));
    }

    const REFERENCE: &[u8] = b"the bytes of a reference";

    fn document() -> serde_json::Value {
        serde_json::json!({
            "schema": "x0ne-engine/service-pins/v1",
            "service": SERVICE,
            "serial": 7,
            "images": [
                { "version": "0.2.18", "reference_sha256": sha(REFERENCE),
                  "machine_types": ["a3-highgpu-1g", "a3-highgpu-8g"] },
                { "version": "0.2.17", "reference_sha256": sha(b"the one before"),
                  "machine_types": ["a3-highgpu-1g"], "accepted_until_unix": NOW + 60 },
            ],
            "models": [
                { "name": "gpt-oss:120b", "digest_hex": sha(b"weights") },
                { "name": "qwen3:8b", "digest_hex": sha(b"other weights") },
            ],
        })
    }

    fn sha(bytes: &[u8]) -> String {
        tlog::hex(&Sha256::digest(bytes))
    }

    /// `bytes`, signed and logged as number 7, read for `SERVICE`.
    fn read_signed(bytes: &[u8]) -> Result<Document, String> {
        let signature = archive_key::test_key::sign(bytes, NOW as u32);
        let named = named(7, bytes);
        read(bytes, &signature, &named, &test_anchor(), NOW)
    }

    /// The images listed are accepted, on the machine types listed, to the second said; any
    /// other is refused.
    #[test]
    fn a_document_accepts_what_it_lists_and_nothing_else() {
        let d = read_signed(document().to_string().as_bytes()).unwrap();
        let version =
            |r: &[u8], machine: &str, now| d.image(r, machine, now).map(|i| i.version.clone());
        assert_eq!(
            version(REFERENCE, "a3-highgpu-1g", NOW),
            Ok("0.2.18".into())
        );
        assert_eq!(
            version(REFERENCE, "a3-highgpu-8g", u64::MAX),
            Ok("0.2.18".into())
        );
        let old = b"the one before";
        for now in [0, NOW, NOW + 60] {
            assert_eq!(version(old, "a3-highgpu-1g", now), Ok("0.2.17".into()));
        }
        assert!(version(old, "a3-highgpu-1g", NOW + 61)
            .unwrap_err()
            .contains("no longer accepted"));
        assert!(version(old, "a3-highgpu-8g", NOW)
            .unwrap_err()
            .contains("a3-highgpu-8g"));
        assert!(version(REFERENCE, "", NOW).is_err());
        assert!(version(b"another", "a3-highgpu-1g", NOW)
            .unwrap_err()
            .contains("not among"));
        assert_eq!(d.model("gpt-oss:120b"), Some(&sha(b"weights")[..]));
        assert_eq!(d.model("gpt-oss"), None);
        // Every image withdrawn: a document that accepts none.
        let mut none = document();
        none["images"] = serde_json::json!([]);
        let d = read_signed(none.to_string().as_bytes()).unwrap();
        assert!(d.image(REFERENCE, "a3-highgpu-1g", NOW).is_err());
    }

    /// SECURITY: only the bytes the log names, signed by the archive key, are read.
    #[test]
    fn a_document_not_signed_or_not_the_one_named_is_refused() {
        let bytes = document().to_string().into_bytes();
        let signature = archive_key::test_key::sign(&bytes, NOW as u32);
        let named = named(7, &bytes);
        let key = test_anchor();
        assert!(read(&bytes, &signature, &named, &key, NOW).is_ok());
        let other = [&bytes[..], b"\n"].concat();
        let of_other = archive_key::test_key::sign(&other, NOW as u32);
        // Signed, and not the one named.
        let e = read(&other, &of_other, &named, &key, NOW).unwrap_err();
        assert!(e.contains("log"), "{e}");
        // Named, and not signed: another document's signature, none, a byte changed.
        let mut changed = signature.clone();
        *changed.last_mut().unwrap() ^= 1;
        for bad in [&of_other[..], &[], &changed] {
            let e = read(&bytes, bad, &named, &key, NOW).unwrap_err();
            assert!(e.contains("signature"), "{e}");
        }
        // Signed for later than now, and by a build that pins no key.
        let later = archive_key::test_key::sign(&bytes, NOW as u32 + 24 * 3600);
        assert!(read(&bytes, &later, &named, &key, NOW).is_err());
        let none = archive_key::Anchor::none();
        assert!(read(&bytes, &signature, &named, &none, NOW).is_err());
    }

    /// SECURITY: what the archive key signs for another purpose is not a document, and a
    /// document is not an image reference: the schema is within the bytes signed.
    #[test]
    fn a_signed_reference_is_no_document_and_a_document_no_reference() {
        let reference =
            include_bytes!("../../x0ne-proxy/pins/x0ne-cvm-0.2.17/qwen3_8b/reference.json");
        assert!(read_signed(reference).is_err());
        assert!(crate::reference::parse(reference).is_ok());
        let document = document().to_string();
        assert!(crate::reference::parse(document.as_bytes()).is_err());
    }

    /// A signed document that says something else than its schema, or twice the same thing, or
    /// that is another service's or another number's, is refused whole.
    #[test]
    fn a_document_that_does_not_read_as_one_is_refused() {
        let image = |v: &str| {
            serde_json::json!([{ "version": v, "reference_sha256": sha(b"i"),
            "machine_types": ["m"] }])
        };
        let with = |at: &str, v: serde_json::Value| {
            let mut d = document();
            *d.pointer_mut(at).unwrap() = v;
            d.to_string()
        };
        let mut unknown = document();
        unknown["images"][0]["note"] = "x".into();
        let mut top = document();
        top["issued_by"] = "x".into();
        let first = document()["images"][0].clone();
        let model = document()["models"][0].clone();
        let bad = [
            String::new(),
            "{}".into(),
            "[]".into(),
            unknown.to_string(),
            top.to_string(),
            format!("{} {{}}", document()),
            document()
                .to_string()
                .replacen("\"serial\":7", "\"serial\":7,\"serial\":7", 1),
            with("/schema", "x0ne-engine/service-pins/v2".into()),
            with("/service", "x0ne.co/service/other".into()),
            with("/service", "".into()),
            with("/serial", 6.into()),
            with("/serial", 8.into()),
            with("/serial", "7".into()),
            with("/images", image("")),
            with("/images", image("0.2.18\n")),
            with("/images", serde_json::json!([first, first])),
            with(
                "/images/0/reference_sha256",
                sha(REFERENCE).to_uppercase().into(),
            ),
            with("/images/0/reference_sha256", sha(REFERENCE)[1..].into()),
            with("/images/0/machine_types", serde_json::json!([])),
            with("/images/0/machine_types", serde_json::json!([""])),
            with("/images/1/accepted_until_unix", (-1).into()),
            with("/images/1/accepted_until_unix", "2026-12-30".into()),
            with("/models", serde_json::json!([model, model])),
            with("/models/0/name", "".into()),
            with("/models/0/name", "a\u{1b}[2J".into()),
            with("/models/0/digest_hex", "00".into()),
        ];
        for text in bad {
            let r = read_signed(text.as_bytes());
            assert!(r.is_err(), "{text}");
            let e = r.unwrap_err();
            assert!(e.len() < 600 && !e.chars().any(char::is_control), "{e:?}");
        }
        let long = format!("{}{}", document(), " ".repeat(MAX_DOCUMENT_BYTES));
        assert!(read_signed(long.as_bytes()).unwrap_err().contains("bytes"));
    }
}
