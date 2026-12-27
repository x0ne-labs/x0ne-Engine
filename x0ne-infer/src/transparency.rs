// SPDX-License-Identifier: Apache-2.0
//! The transparency log of image references: the relay accepts an image
//! reference only if it is in the log this build pins, shown by a
//! `c2sp.org/tlog-proof@v1` file next to it (`<reference>.tlog-proof`):
//!
//! - the proof's checkpoint is signed by the pinned log key and names the
//!   pinned origin;
//! - it is cosigned by at least `quorum` of the pinned witnesses within
//!   `max_age_s` of this machine's clock; an older one is replaced by the
//!   log's current checkpoint, read from its tiles, shown consistent with it,
//!   and the reference shown included in it; a log that cannot be read then
//!   refuses the reference;
//! - the inclusion proof leads from the leaf of THIS reference's bytes
//!   (`entry`) to that checkpoint's root: a valid proof of another entry
//!   is refused (Cosign accepted one, CVE-2026-22703);
//! - the checkpoint is consistent with the last one this machine verified
//!   (kept under the relay's state directory): two signed heads that are not
//!   a prefix of each other are a fork, refused, and both are kept as evidence.
//!   The state directory and its `tlog/` are this user's alone, or refused;
//!   the state is read, compared and written under a lock waited for 30 s at
//!   most, and the log is never read under it.
//!
//! Everything refused here exits 100, the state of the log aside: 108 when
//! another check held it for 30 s, or it moved under the check at each of its
//! reads of the log ("tlog state busy"); 109 when its directory, or a file of
//! it, is a link, another user's, or writable by others, or a directory on
//! the way to it, a link's included, is writable by others (root's and
//! sticky aside) or neither root's nor the user's, or a link on the way is
//! neither root's nor the user's, and when the state cannot be read or
//! written there, or is not a checkpoint the pinned log signed. Writable by
//! others is by another user: by others, or by its group unless that
//! group's one member is its owner, as Debian's OpenSSH counts a group's
//! members, and no access ACL names another user or group, whose mask the
//! group bits then are (the private group and umask 002 of Debian's and
//! Ubuntu's defaults pass); the lock is refused open to its group at all. A build pins its
//! log the way it pins the archive key (`archive_key.rs`): `RELEASE` names
//! the log pinned on
//! 2026-12-06 (`scripts/pin-transparency-log.sh`); a release relay of this tree
//! that checks the reference's signature, built before that without debug
//! assertions and without `test-archive-key`, pins none and refuses every
//! reference; a debug build with `test-archive-key` pins the TEST log
//! (`test_log`), whose keys anyone can derive. No flag and no variable adds
//! a log or a witness or skips a check.
//!
//! x0ne-sdk compiles this file too (`#[path]`): what reads a file or the
//! network is left out there, and its check is `check_offline`, the steps
//! of `check` up to the refresh, on the proof alone; then `remember`, the
//! caller's memory of the log in place of this machine's state directory:
//! the last checkpoint it verified, handed back to it to keep, and a
//! newer one admitted only with a consistency proof it supplies
//! (tlog-witness `add-checkpoint` body), as a witness admits one.
//!
//! What a log proves: the reference's SHA-256 (the log holds the hash, not
//! the reference) is in a history the log signed and a quorum of its
//! witnesses cosigned, so an image made for one client is in the same list
//! as every other, by its hash. That the log serves this entry to anyone
//! else is not checked: the witnesses cosign the history's head, not the
//! availability of its entries. It
//! does not prove the image is good, and when a quorum of its witnesses
//! would cosign a second history, a log can still show a client its own
//! view.

use crate::tlog::{self, Checkpoint, KeyKind, NoteKey, TileSource};
#[cfg(not(x0ne_sdk))]
use std::os::fd::AsRawFd as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The relay's exit when a reference is not shown to be in the pinned log.
pub const EXIT_NOT_LOGGED: i32 = 100;
/// The first line of a logged entry: one image reference, by its SHA-256.
pub const ENTRY_HEADER: &str = "x0ne-engine/image-reference/v1";
pub const PROOF_SUFFIX: &str = ".tlog-proof";
pub const MAX_PROOF_BYTES: u64 = (tlog::MAX_NOTE_BYTES + 4096) as u64;
/// A cosignature dated more than this ahead of the local clock is not
/// counted: the crate's one clock skew ([`crate::nras::CLOCK_SKEW_SECS`]).
pub const FUTURE_SKEW_S: u64 = crate::nras::CLOCK_SKEW_SECS;
const MAX_TILE_BYTES: u64 = tlog::TILE_WIDTH * 32;

/// The logged entry of a reference: what the inclusion proof must lead from.
pub fn entry(reference: &[u8]) -> Vec<u8> {
    use sha2::Digest as _;
    entry_of(&tlog::hex(&sha2::Sha256::digest(reference)))
}

/// [`entry`] of the reference whose SHA-256 is `digest`, in lower-case hex.
pub(crate) fn entry_of(digest: &str) -> Vec<u8> {
    format!("{ENTRY_HEADER}\nsha256 {digest}\n").into_bytes()
}

/// `<reference>.tlog-proof`, next to the file.
pub fn proof_path(reference: &Path) -> PathBuf {
    let mut p = reference.as_os_str().to_owned();
    p.push(PROOF_SUFFIX);
    PathBuf::from(p)
}

/// A log as a build pins it.
pub struct Pin {
    pub origin: &'static str,
    /// The log's Ed25519 verifier key (signed-note vkey), named by the origin.
    pub log_key: &'static str,
    /// Witness `cosignature/v1` verifier keys.
    pub witnesses: &'static [&'static str],
    pub quorum: usize,
    pub max_age_s: u64,
    /// `https://` prefix of the log's tiles and checkpoint.
    pub tiles: &'static str,
}

/// The release pin of the transparency log, written on 2026-12-06 by
/// scripts/pin-transparency-log.sh. A tree made before it had None.
pub const RELEASE: Option<Pin> = Some(Pin {
    origin: "x0ne.co/tlog/engine",
    log_key: "x0ne.co/tlog/engine+02f110bb+AS/mUBDWuXnZru9d/LoxoQUQ7cmgIo4SCihAZHCMmz2I",
    witnesses: &[
        "x0ne.co/witness/a+137bef53+BBxtrQpaAMHTl1rXsyp1uHWC6Ll7xzdUT+lYTNyEKyAY",
        "x0ne.co/witness/b+f8ccbed5+BDGkJp+nkS2WkeX00nvG0dfis75uCRu65BJ2EiHiv7Zi",
    ],
    quorum: 2,
    max_age_s: 604800,
    tiles: "https://inference.x0ne.co/tlog/engine/",
});

#[cfg_attr(all(feature = "test-archive-key", debug_assertions), allow(dead_code))]
const NO_LOG: &str = "this build pins no transparency log: no public log of x0ne image \
     references exists yet, so it accepts no image reference; a build made once the log runs \
     pins it, and no flag replaces it";

/// Where the log's files are read when a checkpoint must be refreshed or
/// two checkpoints compared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tiles {
    Https(String),
    /// The `tlog/` directory next to the reference (the TEST log).
    BesideReference,
}

#[derive(Debug, Clone)]
pub struct Policy {
    pub origin: String,
    pub log: NoteKey,
    pub witnesses: Vec<NoteKey>,
    pub quorum: usize,
    pub max_age_s: u64,
    pub tiles: Tiles,
}

/// The log every reference must be in, or why this build has none.
pub struct Anchor(Result<Policy, String>);

impl Anchor {
    pub fn production() -> Self {
        // Only a debug build may pin the TEST log, as the TEST archive key.
        #[cfg(all(feature = "test-archive-key", debug_assertions))]
        {
            Anchor(Ok(test_log::policy()))
        }
        #[cfg(not(all(feature = "test-archive-key", debug_assertions)))]
        {
            Anchor(match &RELEASE {
                Some(pin) => pinned(pin),
                None => Err(NO_LOG.into()),
            })
        }
    }

    pub fn policy(&self) -> Result<&Policy, String> {
        self.0.as_ref().map_err(Clone::clone)
    }
}

/// The syntax of a log's HTTPS location, with nothing asked of the network.
///
/// In a build that carries the client that reads the log (`HttpTiles`), the
/// location is parsed by the parser that client's requests go through
/// (`reqwest::Url::parse`), and what it read must be an https URL with a
/// host and no credentials, query or fragment. Then x0ne's rules, on the
/// text: `https://` in lower case, a host of letters, digits, dots and
/// hyphens with no empty label, read by the parser as it is written (a
/// host ending in a number is an IPv4 address of four decimal parts or is
/// refused), an optional port from 1 to 65535, an optional path.
/// `HttpTiles` takes an https location by this function alone: there, what
/// is pinned is what the client takes.
///
/// The SDK carries neither that client nor that parser (it checks proofs
/// its caller brings and asks no log): its build applies the rules on the
/// text alone. `x0ne-engine-tlog check-log-pin`, which a pin passes before
/// it is written, is a build with the parser.
pub fn https_location(url: &str) -> Result<(), String> {
    let refused = |why: &str| Err(format!("tile location {url:?}: {why}"));
    let Some(rest) = url.strip_prefix("https://") else {
        return refused("an https:// location is required");
    };
    #[cfg(not(x0ne_sdk))]
    let parsed = match reqwest::Url::parse(url) {
        Ok(parsed) => parsed,
        Err(e) => {
            return refused(&format!(
                "the host or the port is not one the client takes ({e})"
            ));
        }
    };
    #[cfg(not(x0ne_sdk))]
    {
        if parsed.scheme() != "https" || parsed.host_str().is_none() {
            return refused("the client reads no https host in it");
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return refused("credentials in the location");
        }
        if parsed.query().is_some() || parsed.fragment().is_some() {
            return refused("a query or a fragment");
        }
    }
    if rest.contains(['?', '#']) {
        return refused("a query or a fragment");
    }
    if rest.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return refused("a space or a control character");
    }
    let authority = rest.split('/').next().unwrap_or("");
    if authority.contains('@') {
        return refused("credentials in the location");
    }
    let (host, port) = match authority.split_once(':') {
        Some((host, port)) => (host, Some(port)),
        None => (authority, None),
    };
    let label_ok = |label: &str| {
        !label.is_empty()
            && label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    };
    if !host.split('.').all(label_ok) {
        return refused(
            "a host of letters, digits, dots and hyphens, with no empty label, is required",
        );
    }
    // A host whose last label is a number is an IPv4 address to a URL
    // parser, in whatever base and number of parts: only the plain form,
    // four decimal parts of 0 to 255, is the host it is written as.
    let labels: Vec<&str> = host.split('.').collect();
    let number = |label: &str| {
        label.bytes().all(|b| b.is_ascii_digit())
            || label
                .strip_prefix("0x")
                .or_else(|| label.strip_prefix("0X"))
                .is_some_and(|hex| hex.bytes().all(|b| b.is_ascii_hexdigit()))
    };
    let octet = |label: &&str| {
        label.bytes().all(|b| b.is_ascii_digit())
            && (label.len() == 1 || !label.starts_with('0'))
            && label.parse::<u16>().is_ok_and(|n| n <= 255)
    };
    if labels.last().is_some_and(|last| number(last))
        && !(labels.len() == 4 && labels.iter().all(octet))
    {
        return refused(
            "the host ends in a number and is not an IPv4 address of four decimal parts",
        );
    }
    #[cfg(not(x0ne_sdk))]
    if !parsed
        .host_str()
        .is_some_and(|read| read.eq_ignore_ascii_case(host))
    {
        return refused("the client reads another host than the one written");
    }
    if let Some(port) = port {
        let in_range = !port.is_empty()
            && port.len() <= 5
            && port.bytes().all(|b| b.is_ascii_digit())
            && port.parse::<u32>().is_ok_and(|p| (1..=65535).contains(&p));
        if !in_range {
            return refused("the port is not a number from 1 to 65535");
        }
    }
    Ok(())
}

/// The pin a build trusts: a pin as `pinned_shape` reads it, and not the
/// log of a rehearsal. An origin or a witness name that says REHEARSAL, in
/// any case, is refused, as `archive_key::pinned` refuses a REHEARSAL key:
/// such a log is thrown away after the rehearsal, and its keys may sit on
/// the rehearsal's media.
pub fn pinned(pin: &Pin) -> Result<Policy, String> {
    let policy = pinned_shape(pin)?;
    let names = std::iter::once(&policy.log).chain(&policy.witnesses);
    if let Some(key) = names
        .into_iter()
        .find(|key| key.name.to_ascii_uppercase().contains("REHEARSAL"))
    {
        return Err(format!(
            "pinned log: REHEARSAL name {:?}: the throwaway log of a rehearsal, never trusted by a build",
            key.name
        ));
    }
    Ok(policy)
}

/// A pin is a log key named by its origin, witnesses of distinct names and
/// keys, none of them the log's key, a quorum of at least one of them that
/// leaves a checkpoint room for the log's own signature, a maximum age, and
/// an HTTPS location the client takes (`https_location`). This is the check
/// a pin passes before it is written (`x0ne-engine-tlog check-log-pin`) and
/// the reader of a pin file given to that tool; a REHEARSAL name is not
/// refused here, so that a rehearsal pins and verifies its own log. A build
/// reads its pin through `pinned`.
pub fn pinned_shape(pin: &Pin) -> Result<Policy, String> {
    let log = NoteKey::parse(pin.log_key).map_err(|e| format!("pinned log: {e}"))?;
    if log.kind != KeyKind::Ed25519 || log.name != pin.origin {
        return Err(format!(
            "pinned log: the key must be an Ed25519 note key named {:?}",
            pin.origin
        ));
    }
    let witnesses = pin
        .witnesses
        .iter()
        .map(|w| NoteKey::parse(w).map_err(|e| format!("pinned witness: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    for (i, w) in witnesses.iter().enumerate() {
        if w.kind != KeyKind::CosignatureV1 {
            return Err(format!(
                "pinned witness {}: not a cosignature/v1 key",
                w.name
            ));
        }
        // A signature line under the origin's name is the log's: the tool
        // that builds proofs tells it from a cosignature by that name
        // (`tlog_ops::witness_named_apart`).
        if w.name == pin.origin {
            return Err(format!(
                "pinned witness {}: it carries the log's name; a witness is named by its own \
                 key, and a signature under the log's name is the log's",
                w.name
            ));
        }
        if witnesses[..i].iter().any(|o| o.name == w.name) {
            return Err(format!("pinned witness {} twice", w.name));
        }
        // A cosignature/v1 does not sign its cosigner's name (C2SP tlog-cosignature):
        // one key under two names would count twice toward the quorum (tlog-policy).
        if let Some(o) = witnesses[..i]
            .iter()
            .find(|o| o.public_key() == w.public_key())
        {
            return Err(format!(
                "pinned witness {}: the key of pinned witness {}",
                w.name, o.name
            ));
        }
        if w.public_key() == log.public_key() {
            return Err(format!("pinned witness {}: the log's own key", w.name));
        }
    }
    if pin.quorum == 0 || pin.quorum > witnesses.len() {
        return Err(format!(
            "pinned log: quorum {} of {} witnesses; at least one is required",
            pin.quorum,
            witnesses.len()
        ));
    }
    // A checkpoint that meets the quorum carries the log's signature and one
    // cosignature per witness counted, and a note holds at most
    // `tlog::MAX_SIGNATURES` signature lines: a larger quorum is never met.
    if pin.quorum + 1 > tlog::MAX_SIGNATURES {
        return Err(format!(
            "pinned log: quorum {}; at most {}, as a checkpoint carries at most {} signatures, \
             the log's among them",
            pin.quorum,
            tlog::MAX_SIGNATURES - 1,
            tlog::MAX_SIGNATURES
        ));
    }
    if pin.max_age_s == 0 {
        return Err("pinned log: a maximum age is required, and this pin gives 0".into());
    }
    https_location(pin.tiles).map_err(|e| format!("pinned log: {e}"))?;
    Ok(Policy {
        origin: pin.origin.into(),
        log,
        witnesses,
        quorum: pin.quorum,
        max_age_s: pin.max_age_s,
        tiles: Tiles::Https(pin.tiles.into()),
    })
}

/// What the log check established, for the verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Logged {
    pub origin: String,
    pub index: u64,
    pub size: u64,
    pub root_hex: String,
    /// The witnesses whose fresh cosignature counted, with its time.
    pub cosigned_by: Vec<(String, u64)>,
    /// The proof's checkpoint was too old: the log's current one was used.
    pub refreshed: bool,
    /// The last second at which the checkpoint admitted is accepted without
    /// a read of the log: its `quorum`-th newest cosignature plus
    /// `max_age_s` (`Policy::expires_at`), at least `now`. The proof's own
    /// checkpoint, or the log's current one when `refreshed`: then the
    /// proof file alone was already past its date, and from this date on
    /// the log's checkpoint must be read again, or the proof renewed.
    pub expires_at: u64,
}

impl Logged {
    /// Ok while `now` is at most [`Logged::expires_at`], that second
    /// included; past it, why. The same proof admitted anew is then refused
    /// as stale ([`check_offline`]), so whoever keeps an admitted reference
    /// asks this at each use and refuses past it: an SDK policy kept between
    /// verifications (`x0ne-sdk` `attest::verify_key`, `verify_quote`), a
    /// relay whose TD's document comes after the proof expired
    /// (`remote_verify::verify_document`, `verify_snp_document`). The remedy
    /// is a new admission, on a fresh checkpoint.
    pub fn fresh_at(&self, now: u64) -> Result<(), String> {
        if now <= self.expires_at {
            return Ok(());
        }
        let t = self.expires_at;
        Err(format!(
            "the reference's log proof expired at {t} ({}T{:02}:{:02}:{:02}Z), {} s before now: \
             the checkpoint it was admitted on has no fresh quorum of cosignatures any more; \
             admit the reference again, with a fresh checkpoint",
            crate::openpgp::utc_date(t),
            t % 86_400 / 3_600,
            t % 3_600 / 60,
            t % 60,
            now - t
        ))
    }

    /// The first second at which this admission no longer holds: the
    /// `quorum`-th newest of the cosignatures it counted plus `max_age_s`,
    /// plus one ([`Logged::expires_at`] is the last second accepted). A
    /// cosignature dated within the skew ahead of the clock only lasts
    /// longer as the clock moves, so the count never drops before then. A
    /// verdict built on this admission holds no longer
    /// (`x0ne-sdk`'s `VerifiedKey::evidence_until_unix`).
    pub fn admitted_until_unix(&self) -> u64 {
        self.expires_at.saturating_add(1)
    }
}

/// The log's files in a directory. Paths are the log's own, nothing else.
#[cfg(not(x0ne_sdk))]
pub struct DirTiles(pub PathBuf);

#[cfg(not(x0ne_sdk))]
fn safe_tile_path(path: &str) -> bool {
    path.starts_with("tile/")
        && !path.contains("..")
        && path
            .bytes()
            .all(|b| b.is_ascii_digit() || b.is_ascii_lowercase() || b == b'/' || b == b'.')
}

#[cfg(not(x0ne_sdk))]
impl TileSource for DirTiles {
    fn checkpoint(&self) -> Result<String, String> {
        let p = self.0.join("checkpoint");
        let b = crate::fsread::read_capped(&p, tlog::MAX_NOTE_BYTES as u64)
            .map_err(|e| format!("{}: {e}", p.display()))?;
        String::from_utf8(b).map_err(|_| format!("{}: not UTF-8", p.display()))
    }

    fn read(&self, path: &str) -> Result<Vec<u8>, String> {
        if !safe_tile_path(path) {
            return Err(format!("{path:?} is not a tile path"));
        }
        let p = self.0.join(path);
        crate::fsread::read_capped(&p, MAX_TILE_BYTES).map_err(|e| format!("{}: {e}", p.display()))
    }
}

/// A log that cannot be read: every refresh or comparison fails closed.
pub struct Unreadable(pub String);

impl TileSource for Unreadable {
    fn checkpoint(&self) -> Result<String, String> {
        Err(self.0.clone())
    }
    fn read(&self, _: &str) -> Result<Vec<u8>, String> {
        Err(self.0.clone())
    }
}

/// The time one request to the log may take, connection included.
pub const HTTP_TIMEOUT: Duration = Duration::from_secs(20);

/// `http://` to 127.0.0.1, `[::1]` or localhost, with no credentials: a
/// local instance of the log, for tests and rehearsals.
#[cfg(not(x0ne_sdk))]
fn is_loopback_http(url: &str) -> bool {
    reqwest::Url::parse(url).is_ok_and(|u| {
        u.scheme() == "http"
            && u.username().is_empty()
            && u.password().is_none()
            && matches!(u.host_str(), Some("127.0.0.1" | "[::1]" | "localhost"))
    })
}

/// The log's files over HTTPS (plain HTTP on the loopback alone). One GET
/// per file, no redirect followed, one time limit for the whole request,
/// the body capped at the file's own cap; any other status, a longer body
/// or a failure of the transport is an error, and the check fails closed.
/// Each request runs on a thread of its own with its own runtime, so the
/// synchronous check works inside or outside an async runtime.
#[cfg(not(x0ne_sdk))]
#[derive(Debug)]
pub struct HttpTiles {
    base: String,
    loopback: bool,
    timeout: Duration,
}

#[cfg(not(x0ne_sdk))]
impl HttpTiles {
    pub fn new(base: &str) -> Result<Self, String> {
        Self::with_timeout(base, HTTP_TIMEOUT)
    }

    pub fn with_timeout(base: &str, timeout: Duration) -> Result<Self, String> {
        let loopback = is_loopback_http(base);
        // The rule of a pinned location, which parses it as the requests
        // made here are parsed (`https_location`).
        if let Err(why) = https_location(base) {
            if !loopback {
                return Err(format!(
                    "log location refused: {why} (plain http is allowed to the loopback alone)"
                ));
            }
        }
        Ok(HttpTiles {
            base: base.trim_end_matches('/').to_string(),
            loopback,
            timeout,
        })
    }

    fn get(&self, path: &str, cap: u64) -> Result<Vec<u8>, String> {
        let url = format!("{}/{path}", self.base);
        let (loopback, timeout) = (self.loopback, self.timeout);
        std::thread::scope(|s| {
            s.spawn(|| {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| format!("{url}: runtime: {e}"))?;
                rt.block_on(fetch(&url, loopback, timeout, cap))
            })
            .join()
            .unwrap_or_else(|_| Err(format!("{url}: the request thread panicked")))
        })
    }
}

/// A reqwest error with its causes, and the time limit named on a timeout.
#[cfg(not(x0ne_sdk))]
fn describe(e: &reqwest::Error, timeout: Duration) -> String {
    if e.is_timeout() {
        return format!("timed out after {} s", timeout.as_secs_f64());
    }
    let mut out = e.to_string();
    let mut cause = std::error::Error::source(e);
    while let Some(c) = cause {
        out.push_str(": ");
        out.push_str(&c.to_string());
        cause = std::error::Error::source(c);
    }
    out
}

#[cfg(not(x0ne_sdk))]
async fn fetch(url: &str, loopback: bool, timeout: Duration, cap: u64) -> Result<Vec<u8>, String> {
    let client = reqwest::Client::builder()
        .user_agent(concat!("x0ne-engine/", env!("CARGO_PKG_VERSION")))
        .redirect(reqwest::redirect::Policy::none())
        .https_only(!loopback)
        .connect_timeout(timeout)
        .timeout(timeout)
        .build()
        .map_err(|e| format!("{url}: http client: {e}"))?;
    let mut resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("{url}: {}", describe(&e, timeout)))?;
    if resp.status() != reqwest::StatusCode::OK {
        return Err(format!("{url}: HTTP {}", resp.status().as_u16()));
    }
    if resp.content_length().is_some_and(|l| l > cap) {
        return Err(format!("{url}: larger than the {cap}-byte cap"));
    }
    let mut body = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("{url}: {}", describe(&e, timeout)))?
    {
        if (body.len() + chunk.len()) as u64 > cap {
            return Err(format!("{url}: larger than the {cap}-byte cap"));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

#[cfg(not(x0ne_sdk))]
impl TileSource for HttpTiles {
    fn checkpoint(&self) -> Result<String, String> {
        let b = self.get("checkpoint", tlog::MAX_NOTE_BYTES as u64)?;
        String::from_utf8(b).map_err(|_| format!("{}/checkpoint: not UTF-8", self.base))
    }

    fn read(&self, path: &str) -> Result<Vec<u8>, String> {
        if !safe_tile_path(path) {
            return Err(format!("{path:?} is not a tile path"));
        }
        self.get(path, MAX_TILE_BYTES)
    }
}

#[cfg(not(x0ne_sdk))]
impl Policy {
    /// The log's files for a reference at `reference`: the `tlog/`
    /// directory next to it for the TEST log, the pinned location over
    /// HTTPS otherwise.
    pub fn source(&self, reference: &Path) -> Box<dyn TileSource> {
        match &self.tiles {
            Tiles::BesideReference => Box::new(DirTiles(
                reference.parent().unwrap_or(Path::new(".")).join("tlog"),
            )),
            Tiles::Https(url) => match HttpTiles::new(url) {
                Ok(h) => Box::new(h),
                Err(e) => Box::new(Unreadable(e)),
            },
        }
    }
}

impl Policy {
    fn keys(&self) -> Vec<NoteKey> {
        std::iter::once(self.log.clone())
            .chain(self.witnesses.iter().cloned())
            .collect()
    }

    /// A signed checkpoint of this log: its log signature verified, its
    /// origin pinned. Returns the checkpoint, its note and the cosignatures.
    fn open(&self, note: &str) -> Result<(Checkpoint, Vec<(String, u64)>), String> {
        let n = tlog::parse_note(note).map_err(|e| format!("checkpoint: {e}"))?;
        let verified = tlog::open_note(&n, &self.keys())
            .map_err(|e| format!("checkpoint not signed by the pinned log: {e}"))?;
        if !verified.iter().any(|v| v.key == self.log) {
            return Err(format!(
                "checkpoint not signed by the pinned log {}",
                self.log.name
            ));
        }
        let cp = tlog::parse_checkpoint(&n.text)?;
        if cp.origin != self.origin {
            return Err(format!(
                "checkpoint of {:?}, the pinned log is {:?}",
                cp.origin, self.origin
            ));
        }
        let cosigned = verified
            .into_iter()
            .filter_map(|v| v.time.map(|t| (v.key.name, t)))
            .collect();
        Ok((cp, cosigned))
    }

    /// The cosignatures that count at `now`: not older than `max_age_s`,
    /// not ahead of the clock by more than `FUTURE_SKEW_S`.
    fn fresh(&self, cosigned: &[(String, u64)], now: u64) -> Vec<(String, u64)> {
        cosigned
            .iter()
            .filter(|(_, t)| {
                t.saturating_add(self.max_age_s) >= now && *t <= now.saturating_add(FUTURE_SKEW_S)
            })
            .cloned()
            .collect()
    }

    /// The last second at which `cosigned` still holds a quorum by the
    /// rule of `Policy::fresh`: the `quorum`-th newest cosignature not dated
    /// ahead of `now` by more than `FUTURE_SKEW_S`, plus `max_age_s`. A
    /// cosignature dated further ahead is left out, as `fresh` leaves it out
    /// now: it can only make the quorum last longer, so the date is never
    /// later than the last second the check accepts. None when fewer than
    /// `quorum` witnesses cosigned within that skew; never None, and never
    /// before `now`, for cosignatures that hold a fresh quorum at `now`.
    pub fn expires_at(&self, cosigned: &[(String, u64)], now: u64) -> Option<u64> {
        let mut times: Vec<u64> = cosigned
            .iter()
            .map(|(_, t)| *t)
            .filter(|t| *t <= now.saturating_add(FUTURE_SKEW_S))
            .collect();
        times.sort_unstable_by(|a, b| b.cmp(a));
        let oldest_of_quorum = times.get(self.quorum.checked_sub(1)?)?;
        Some(oldest_of_quorum.saturating_add(self.max_age_s))
    }

    /// The cosignatures that count at `now` when they are a quorum, and the
    /// last second at which they are one; otherwise why they are not.
    fn quorum_at(
        &self,
        cosigned: &[(String, u64)],
        now: u64,
    ) -> Result<(Vec<(String, u64)>, u64), String> {
        let fresh = self.fresh(cosigned, now);
        match self.expires_at(cosigned, now) {
            Some(expires_at) if fresh.len() >= self.quorum => Ok((fresh, expires_at)),
            _ => Err(stale(self, cosigned, fresh.len())),
        }
    }

    /// A signed checkpoint of this log that a quorum cosigned lately, and the
    /// last second at which it is accepted.
    pub(crate) fn open_at(&self, note: &str, now: u64) -> Result<(Checkpoint, u64), String> {
        let (cp, cosigned) = self.open(note)?;
        let (_, expires_at) = self.quorum_at(&cosigned, now)?;
        Ok((cp, expires_at))
    }
}

fn root_line(cp: &Checkpoint) -> String {
    format!("size {} root {}", cp.size, tlog::hex(&cp.root))
}

/// What a proof shows before its freshness is judged: its checkpoint signed
/// by the pinned log under the pinned origin, and the leaf of THIS
/// reference's bytes included in it.
struct Proven {
    proof: tlog::TlogProof,
    cp: Checkpoint,
    cosigned: Vec<(String, u64)>,
    leaf: tlog::Hash,
}

fn proven(reference: &[u8], proof_text: &str, policy: &Policy) -> Result<Proven, String> {
    let proof = tlog::parse_tlog_proof(proof_text)?;
    let (cp, cosigned) = policy.open(&proof.checkpoint)?;
    let leaf = tlog::leaf_hash(&entry(reference));
    tlog::verify_inclusion(&leaf, proof.index, cp.size, &proof.hashes, &cp.root)
        .map_err(|e| format!("this reference is not shown in the log: {e}"))?;
    Ok(Proven {
        proof,
        cp,
        cosigned,
        leaf,
    })
}

/// Why `cosigned`, of which `fresh` count now, is not a fresh quorum.
fn stale(policy: &Policy, cosigned: &[(String, u64)], fresh: usize) -> String {
    if cosigned.len() < policy.quorum {
        format!(
            "checkpoint cosigned by {} of the pinned witnesses, {} required",
            cosigned.len(),
            policy.quorum
        )
    } else {
        format!(
            "checkpoint stale: {fresh} of its cosignatures are within {} s of now, {} required",
            policy.max_age_s, policy.quorum
        )
    }
}

/// The log check of a reference's bytes and its proof alone, for a verifier
/// that reads no file and opens no socket (x0ne-sdk): [`check`]'s steps up
/// to its refresh, the same functions. A checkpoint without a fresh quorum
/// of cosignatures is refused here, where [`check`] reads the log's current
/// one; nothing is kept here: [`remember`] then holds the checkpoint to the
/// caller's memory of the log.
pub fn check_offline(
    reference: &[u8],
    proof_text: &str,
    policy: &Policy,
    now: u64,
) -> Result<Logged, String> {
    let Proven {
        proof,
        cp,
        cosigned,
        ..
    } = proven(reference, proof_text, policy)?;
    let (cosigned_by, expires_at) = policy
        .quorum_at(&cosigned, now)
        .map_err(|e| format!("{e}; this verifier reads no log to refresh it"))?;
    Ok(Logged {
        origin: cp.origin.clone(),
        index: proof.index,
        size: cp.size,
        root_hex: tlog::hex(&cp.root),
        cosigned_by,
        refreshed: false,
        expires_at,
    })
}

/// Why a proof's checkpoint is refused against the caller's memory of the
/// log (`remember`). Each names its step, and the relay's exit for a log
/// refusal is theirs ([`EXIT_NOT_LOGGED`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Inconsistent {
    /// The remembered note is not a checkpoint of the pinned log: not
    /// signed by it, another origin, unreadable. Nothing is admitted on it.
    Memory(String),
    /// The checkpoint is smaller than the one remembered: the log went
    /// back, or the proof is older than what this caller verified.
    Rollback { seen: u64, presented: u64 },
    /// Two checkpoints of one size, signed by the log, with two roots.
    Fork {
        size: u64,
        seen_root_hex: String,
        presented_root_hex: String,
    },
    /// The log grew: the consistency proof is missing, malformed, from
    /// another size, to another checkpoint, or false (a fork, or a proof
    /// made up).
    Proof(String),
}

impl Inconsistent {
    pub fn step(&self) -> &'static str {
        match self {
            Inconsistent::Memory(_) => "log-memory",
            Inconsistent::Rollback { .. } => "log-rollback",
            Inconsistent::Fork { .. } => "log-fork",
            Inconsistent::Proof(_) => "log-consistency",
        }
    }
}

impl std::fmt::Display for Inconsistent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Inconsistent::Memory(e) => write!(f, "the remembered checkpoint: {e}"),
            Inconsistent::Rollback { seen, presented } => write!(
                f,
                "the log went back: the proof's checkpoint has size {presented}, the last one \
                 verified here has size {seen}; a proof against the log's current checkpoint \
                 is needed"
            ),
            Inconsistent::Fork {
                size,
                seen_root_hex,
                presented_root_hex,
            } => write!(
                f,
                "the log forked: two signed checkpoints of size {size}, root {seen_root_hex} \
                 seen before, root {presented_root_hex} now"
            ),
            Inconsistent::Proof(e) => {
                write!(f, "consistency with the last checkpoint verified here: {e}")
            }
        }
    }
}

/// What `remember` settled: the checkpoint to keep, as its signed note, and
/// the size remembered before (None the first time).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Remembered {
    pub note: String,
    pub size: u64,
    pub root_hex: String,
    pub before: Option<u64>,
}

/// The caller's memory of the log, for a verifier that reads no log
/// (x0ne-sdk): `memory` is the signed checkpoint note it kept from its last
/// admission (None the first time), `proof_text` the reference's proof,
/// already accepted by [`check_offline`], `consistency` a tlog-witness
/// `add-checkpoint` body from the remembered size to the proof's
/// checkpoint, needed once the log has grown. As a witness (tlog-witness):
/// the same size must show the same root (a fork otherwise), a smaller
/// one is refused (the log went back, or the proof is stale), a larger one
/// is admitted on a consistency proof whose `old` is the remembered size and
/// whose checkpoint is the proof's; from no memory, any checkpoint of the
/// pinned log is kept, and a proof given then must be empty. The caller
/// keeps the note returned and hands it back next time; this function
/// reads and writes nothing.
pub fn remember(
    policy: &Policy,
    memory: Option<&str>,
    proof_text: &str,
    consistency: Option<&str>,
) -> Result<Remembered, Inconsistent> {
    let proof = tlog::parse_tlog_proof(proof_text).map_err(Inconsistent::Proof)?;
    let (cp, _) = policy
        .open(&proof.checkpoint)
        .map_err(|e| Inconsistent::Proof(format!("the proof's checkpoint: {e}")))?;
    let seen = match memory {
        None => None,
        Some(note) => {
            if note.len() > tlog::MAX_NOTE_BYTES {
                return Err(Inconsistent::Memory(format!(
                    "{} bytes, cap {}",
                    note.len(),
                    tlog::MAX_NOTE_BYTES
                )));
            }
            Some(policy.open(note).map_err(Inconsistent::Memory)?.0)
        }
    };
    let kept = |before: Option<u64>| Remembered {
        note: proof.checkpoint.clone(),
        size: cp.size,
        root_hex: tlog::hex(&cp.root),
        before,
    };
    // The consistency body, when given: from the remembered size (0 with no
    // memory), to the proof's checkpoint, verified with RFC 9162 §2.1.4.2.
    let (old_size, old_root) = match &seen {
        None => (0, tlog::empty_root()),
        Some(s) => (s.size, s.root),
    };
    let check_body = |body: &str| -> Result<(), Inconsistent> {
        let b = tlog::parse_add_checkpoint(body).map_err(Inconsistent::Proof)?;
        if b.old != old_size {
            return Err(Inconsistent::Proof(format!(
                "a proof from size {}, the last checkpoint verified here has size {old_size}",
                b.old
            )));
        }
        let (to, _) = policy
            .open(&b.checkpoint)
            .map_err(|e| Inconsistent::Proof(format!("the proof's own checkpoint: {e}")))?;
        if to.size != cp.size || to.root != cp.root {
            return Err(Inconsistent::Proof(format!(
                "a proof to size {} root {}, the reference's checkpoint is size {} root {}",
                to.size,
                tlog::hex(&to.root),
                cp.size,
                tlog::hex(&cp.root)
            )));
        }
        tlog::verify_consistency(old_size, cp.size, &b.hashes, &old_root, &cp.root)
            .map_err(Inconsistent::Proof)
    };
    let Some(seen) = seen else {
        if let Some(body) = consistency {
            check_body(body)?;
        }
        return Ok(kept(None));
    };
    if cp.size < seen.size {
        return Err(Inconsistent::Rollback {
            seen: seen.size,
            presented: cp.size,
        });
    }
    if cp.size == seen.size {
        if cp.root != seen.root {
            return Err(Inconsistent::Fork {
                size: cp.size,
                seen_root_hex: tlog::hex(&seen.root),
                presented_root_hex: tlog::hex(&cp.root),
            });
        }
        if let Some(body) = consistency {
            check_body(body)?;
        }
        return Ok(kept(Some(seen.size)));
    }
    let Some(body) = consistency else {
        return Err(Inconsistent::Proof(format!(
            "the log grew from {} to {}: a consistency proof from {} is required, none was given",
            seen.size, cp.size, seen.size
        )));
    };
    check_body(body)?;
    Ok(kept(Some(seen.size)))
}

/// The relay's exit when another check of the log on this machine held its
/// state past [`STATE_WAIT`], or the state moved under the check at each of
/// its reads of the log ("tlog state busy").
#[cfg(not(x0ne_sdk))]
pub const EXIT_STATE_BUSY: i32 = 108;
/// The relay's exit when the state directory, its `tlog/`, or the state or
/// its lock there, is a link, not this user's own, or writable by others
/// (the lock: open to its group or to others at all), or a directory on the
/// way to the state directory (as given, or once its links are followed) is
/// neither root's nor this user's, or writable by others without being
/// root's and sticky, or a link on the way is neither root's nor this
/// user's; nothing is written. Writable by its group counts as by others
/// unless that group's one member is its owner, as Debian's OpenSSH counts
/// a group's members, and no access ACL names another user or group. The
/// relay also exits so when it
/// has no state directory of its own (no `XDG_STATE_HOME`, no `HOME`), and
/// when the state cannot be used there: an error of the file system on the
/// way to it or in it (a directory or a file it cannot open, read or write),
/// or a state that is not a checkpoint the pinned log signed. These are
/// faults of this machine, not of the log ([`EXIT_NOT_LOGGED`]).
#[cfg(not(x0ne_sdk))]
pub const EXIT_STATE_UNSAFE: i32 = 109;
/// How long a check waits for another holding the state of the log, at
/// most: then it refuses, [`EXIT_STATE_BUSY`].
#[cfg(not(x0ne_sdk))]
pub const STATE_WAIT: Duration = Duration::from_secs(30);
/// How many times a check compares again because the state moved while it
/// read the log, at most: then it refuses, [`EXIT_STATE_BUSY`].
#[cfg(not(x0ne_sdk))]
const STATE_RETRIES: usize = 3;
/// How often a check tries the lock of a state another check holds.
#[cfg(not(x0ne_sdk))]
const LOCK_POLL: Duration = Duration::from_millis(50);

/// Why the log check of a reference refused, with the relay's exit code:
/// the reference and its log, or the state of the log on this machine.
/// Every error of the log itself is [`Refused::NotLogged`] (`From<String>`);
/// every error of the state on this machine, [`Refused::Unsafe`].
#[cfg(not(x0ne_sdk))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refused {
    /// Not shown in the log this build pins, or the log forked
    /// ([`EXIT_NOT_LOGGED`]).
    NotLogged(String),
    /// "tlog state busy" ([`EXIT_STATE_BUSY`]).
    Busy(String),
    /// The state directory or a file of it is not this user's alone, or the
    /// state cannot be used on this machine ([`EXIT_STATE_UNSAFE`]).
    Unsafe(String),
}

#[cfg(not(x0ne_sdk))]
impl Refused {
    pub fn exit_code(&self) -> i32 {
        match self {
            Refused::NotLogged(_) => EXIT_NOT_LOGGED,
            Refused::Busy(_) => EXIT_STATE_BUSY,
            Refused::Unsafe(_) => EXIT_STATE_UNSAFE,
        }
    }
}

#[cfg(not(x0ne_sdk))]
impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refused::NotLogged(e) => f.write_str(e),
            Refused::Busy(e) => write!(f, "tlog state busy: {e}"),
            Refused::Unsafe(e) => write!(f, "tlog state refused: {e}"),
        }
    }
}

#[cfg(not(x0ne_sdk))]
impl From<String> for Refused {
    fn from(e: String) -> Self {
        Refused::NotLogged(e)
    }
}

/// The log check of one reference's bytes, its proof, the log's files and
/// this machine's last verified checkpoint under `state_dir`, the state
/// waited for [`STATE_WAIT`] at most. Its refusals as text; [`check_file`]
/// keeps their kinds ([`Refused`]).
#[cfg(not(x0ne_sdk))]
pub fn check(
    reference: &[u8],
    proof_text: &str,
    policy: &Policy,
    log: &dyn TileSource,
    state_dir: &Path,
    now: u64,
) -> Result<Logged, String> {
    let began = Began {
        unix: now,
        at: std::time::Instant::now(),
    };
    check_waiting(
        reference, proof_text, policy, log, state_dir, began, STATE_WAIT,
    )
    .map_err(|e| e.to_string())
}

/// When an admission began: the unix time its proof is checked at, and the
/// monotonic instant that time was read at.
#[cfg(not(x0ne_sdk))]
#[derive(Debug, Clone, Copy)]
struct Began {
    unix: u64,
    at: std::time::Instant,
}

#[cfg(not(x0ne_sdk))]
impl Began {
    /// The unix time now, as this admission counts it: `unix` plus the
    /// seconds since `at` on the monotonic clock.
    fn now(self) -> u64 {
        self.unix.saturating_add(self.at.elapsed().as_secs())
    }
}

/// [`check`], the state of the log waited for `wait` at most. The
/// checkpoint admitted holds a fresh quorum at `began`, and again last, once
/// the state is compared, written and synced: at the time the admission has
/// taken since it began, on the monotonic clock, the reads of the reference,
/// of its proof and of the log, the wait for the state and its syncs
/// included. A proof that expired meanwhile is refused, as an admission
/// begun then refuses it; the state written stays, a consistent checkpoint.
#[cfg(not(x0ne_sdk))]
fn check_waiting(
    reference: &[u8],
    proof_text: &str,
    policy: &Policy,
    log: &dyn TileSource,
    state_dir: &Path,
    began: Began,
    wait: Duration,
) -> Result<Logged, Refused> {
    let now = began.unix;
    let Proven {
        proof,
        mut cp,
        mut cosigned,
        leaf,
    } = proven(reference, proof_text, policy)?;
    let mut note = proof.checkpoint.clone();
    let mut refreshed = false;
    let fresh = policy.fresh(&cosigned, now);
    if fresh.len() < policy.quorum {
        let why = stale(policy, &cosigned, fresh.len());
        let current = log
            .checkpoint()
            .map_err(|e| format!("{why}, and the log's current checkpoint is unreadable: {e}"))?;
        let (newer, newer_cosigned) = policy
            .open(&current)
            .map_err(|e| format!("{why}; the log's current checkpoint: {e}"))?;
        let fresh = policy.fresh(&newer_cosigned, now);
        if fresh.len() < policy.quorum {
            return Err(Refused::NotLogged(format!(
                "{why}; the log's current checkpoint has {} fresh cosignatures",
                fresh.len()
            )));
        }
        if newer.size < cp.size {
            return Err(Refused::NotLogged(format!(
                "the log's current checkpoint ({}) is smaller than the proof's ({})",
                root_line(&newer),
                root_line(&cp)
            )));
        }
        let mut t = tlog::TileHashes::new(log, newer.size);
        let consistency = tlog::consistency_proof(&mut t, cp.size, newer.size)?;
        tlog::verify_consistency(cp.size, newer.size, &consistency, &cp.root, &newer.root)?;
        let path = tlog::inclusion_proof(&mut t, proof.index, newer.size)?;
        tlog::verify_inclusion(&leaf, proof.index, newer.size, &path, &newer.root)
            .map_err(|e| format!("this reference is not shown in the log: {e}"))?;
        cp = newer;
        note = current;
        cosigned = newer_cosigned;
        refreshed = true;
    }
    admitted(policy, &cosigned, now)?;
    let state = StateDir::open(state_dir, wait)?;
    consistent_with_last_seen(policy, &cp, &note, log, &state, now)?;
    let at = began.now();
    let (cosigned_by, expires_at) = admitted(policy, &cosigned, at).map_err(|e| {
        format!(
            "{e}, {} s after the admission began, once the state of the log was kept",
            at - now
        )
    })?;
    Ok(Logged {
        origin: cp.origin.clone(),
        index: proof.index,
        size: cp.size,
        root_hex: tlog::hex(&cp.root),
        cosigned_by,
        refreshed,
        expires_at,
    })
}

/// The cosignatures of the checkpoint admitted that count at `at`, and the
/// last second it is accepted (`Policy::expires_at`): a fresh quorum, or why
/// it is stale.
#[cfg(not(x0ne_sdk))]
fn admitted(
    policy: &Policy,
    cosigned: &[(String, u64)],
    at: u64,
) -> Result<(Vec<(String, u64)>, u64), String> {
    let fresh = policy.fresh(cosigned, at);
    if fresh.len() < policy.quorum {
        return Err(stale(policy, cosigned, fresh.len()));
    }
    let expires_at = policy
        .expires_at(cosigned, at)
        .ok_or_else(|| stale(policy, cosigned, fresh.len()))?;
    Ok((fresh, expires_at))
}

/// The file of the last checkpoint this machine verified for a log.
#[cfg(not(x0ne_sdk))]
pub fn state_file(state_dir: &Path, origin: &str) -> PathBuf {
    state_dir.join("tlog").join(state_names(origin).0)
}

/// The names of a log's state and of its lock in `tlog/`.
#[cfg(not(x0ne_sdk))]
fn state_names(origin: &str) -> (String, String) {
    let id = crate::cloud_config::hex(&crate::cloud_config::sha256(origin.as_bytes()));
    let id = &id[..16];
    (format!("{id}.checkpoint"), format!("{id}.lock"))
}

/// `<state_dir>/tlog`, where the last checkpoint verified of each log is
/// kept, held by a descriptor. The state directory is reached from `/` one
/// directory at a time, each opened through no link relative to the one
/// before ([`walk`]). Each directory the path given goes through is checked
/// before anything in it is read or made, as OpenSSH's StrictModes checks
/// the path to a key: root's or this user's, writable by no one else unless
/// root's and sticky ([`safe_dir`]). A link on the way is so followed only
/// from a directory that root or this user alone can change, and only if
/// it is root's or this user's itself, and a missing
/// directory is made there (0700, synced in it). Each directory above the
/// state directory, reached from it by `..` to `/` (its path with no link),
/// is then checked the same way ([`above`]). The state directory and `tlog/`
/// (made 0700 if missing) are checked on their descriptors: a directory of
/// this user, writable by no one else ([`own_dir`]). Otherwise refused
/// ([`Refused::Unsafe`]), naming the directory, before anything is written
/// in it. Each file of the state is then opened, renamed, linked and
/// removed relative to the descriptor of `tlog/` (openat(2) and its kin): a
/// path swapped after the check names nothing read or written here, and no
/// one else can rename a directory, or change a link, on the way to it
/// between two admissions. A witness keeps its state the same way, in the
/// directory that holds it ([`StateDir::open_dir`], `tlog_ops::cosign`).
#[cfg(not(x0ne_sdk))]
pub(crate) struct StateDir {
    dir: std::fs::File,
    /// The state directory, then each directory above it to `/`: synced
    /// with `dir` before each decision ([`StateDir::sync_tree`]).
    up: Vec<std::fs::File>,
    path: PathBuf,
    /// How long [`StateDir::lock`] waits for another holder.
    wait: Duration,
}

/// What a refusal of a state another user can write says to do: keep
/// it, replaced by a copy no one else can have opened.
#[cfg(not(x0ne_sdk))]
const KEEP_STATE: &str = "a descriptor opened then stays \
             writable after a chmod. Keep it: it holds the last checkpoint verified, \
             what a fork is caught against. It was checked first that every directory on \
             the way to it is yours or root's and no one else can write it, but a sticky \
             directory of root's above it, such as /tmp, where no one can rename another's \
             entry; so nothing beside it can be swapped while you copy it. Replace it with \
             a copy made \
             0600 and new, \
             which no one else can have opened: never a copy chmod-ed after it was made, \
             nor one a shell redirection made, which a default ACL of the directory \
             widens. In a shell, with <state> its path: \
             new=$(mktemp -- <state>.XXXXXX) && cp -- <state> \"$new\"; then check the \
             copy, \"$new\", not the state, which others can still write; then \
             mv -- \"$new\" <state>, and run again. To set it aside, move it, never \
             delete it: \
             deleted, the state begins anew and a fork against what was verified before \
             goes unseen; moved back, it is compared again";

#[cfg(not(x0ne_sdk))]
impl StateDir {
    fn open(state_dir: &Path, wait: Duration) -> Result<Self, Refused> {
        let (top, mut up) = Self::reach(state_dir)?;
        let path = state_dir.join("tlog");
        let tlog = std::ffi::OsStr::new("tlog");
        let made = c_name(tlog).and_then(|name| {
            // SAFETY: `top` is an open directory and `name` a NUL-terminated
            // string, both alive for the call.
            os(unsafe { libc::mkdirat(top.as_raw_fd(), name.as_ptr(), 0o700) })
        });
        match made {
            Ok(()) => top.sync_all().map_err(|e| state_fault(state_dir, e))?,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(state_fault(&path, e)),
        }
        let dir = open_at(
            &top,
            tlog,
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW,
            0,
        )
        .map_err(|e| not_a_dir_at(&top, tlog, &path, &e))?;
        own_dir(&dir, &path)?;
        up.insert(0, top);
        Ok(StateDir {
            dir,
            up,
            path,
            wait,
        })
    }

    /// `dir`, the directory that holds a state itself, with no `tlog/`:
    /// reached and checked as a relay's state directory is, [`StateDir::lock`]
    /// waiting `wait` at most.
    pub(crate) fn open_dir(dir: &Path, wait: Duration) -> Result<Self, Refused> {
        let (top, up) = Self::reach(dir)?;
        Ok(StateDir {
            dir: top,
            up,
            path: dir.to_path_buf(),
            wait,
        })
    }

    /// `state_dir` walked to from `/` ([`walk`]), a directory of this user
    /// writable by no one else ([`own_dir`]), and each directory above it to
    /// `/` ([`above`]), all checked.
    fn reach(state_dir: &Path) -> Result<(std::fs::File, Vec<std::fs::File>), Refused> {
        let given = std::path::absolute(state_dir).map_err(|e| state_fault(state_dir, e))?;
        let (top, real) = walk(&given, state_dir)?;
        if real.parent().is_none() {
            return Err(Refused::Unsafe(format!(
                "{}: the state directory is one below the root",
                state_dir.display()
            )));
        }
        own_dir(&top, state_dir)?;
        let up = above(&top, &real, state_dir)?;
        Ok((top, up))
    }

    /// The path of `name` here, for messages.
    pub(crate) fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn open_file(
        &self,
        name: &str,
        flags: libc::c_int,
        mode: libc::c_uint,
    ) -> std::io::Result<std::fs::File> {
        open_at(&self.dir, std::ffi::OsStr::new(name), flags, mode)
    }

    /// An error opening `name`: a link there, or any other error, refused as
    /// the state's ([`state_fault`]).
    fn refused(&self, name: &str, e: &std::io::Error) -> Refused {
        let path = self.file(name);
        if e.raw_os_error() == Some(libc::ELOOP) {
            return Refused::Unsafe(format!(
                "{} is a symbolic link; the state of the log is never read or written \
                 through one",
                path.display()
            ));
        }
        state_fault(&path, e)
    }

    /// `f`, opened as `name`, is a regular file of this user with none of
    /// the bits `closed` of its mode set; otherwise refused, saying `fix`.
    /// It is never made so here: a chmod does not take back a descriptor
    /// another user opened while it was open to them. Its metadata.
    fn own(
        &self,
        f: &std::fs::File,
        name: &str,
        closed: u32,
        fix: &str,
    ) -> Result<std::fs::Metadata, Refused> {
        use std::os::unix::fs::MetadataExt as _;
        let path = self.file(name);
        let m = f.metadata().map_err(|e| state_fault(&path, e))?;
        if !m.is_file() {
            return Err(Refused::Unsafe(format!(
                "{}: not a regular file",
                path.display()
            )));
        }
        let uid = euid();
        if m.uid() != uid {
            return Err(Refused::Unsafe(format!(
                "{}: owned by uid {}, not by this user ({uid})",
                path.display(),
                m.uid()
            )));
        }
        if m.mode() & closed != 0 {
            return Err(Refused::Unsafe(format!(
                "{}: mode {:o}: {fix}",
                path.display(),
                m.mode() & 0o7777
            )));
        }
        Ok(m)
    }

    /// The state `name`, None if there is none: a regular file of this user
    /// that others cannot write, nor its group unless that group is this
    /// user's alone and no access ACL names anyone else ([`group_alone`];
    /// readable is accepted: it holds nothing secret), at most a signed
    /// note's size. `synced`: the
    /// file and the directories of the state are synced first
    /// ([`StateDir::sync_tree`]), so that what is decided on is on disk,
    /// whoever left it there and however that process ended.
    pub(crate) fn read(&self, name: &str, synced: bool) -> Result<Option<String>, Refused> {
        use std::os::unix::fs::MetadataExt as _;
        let path = self.file(name);
        let flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK;
        let f = match self.open_file(name, flags, 0) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if synced {
                    self.sync_tree()?;
                }
                return Ok(None);
            }
            Err(e) => return Err(self.refused(name, &e)),
        };
        let shared =
            |how: &str| Refused::Unsafe(format!("{}: {how}; {KEEP_STATE}", path.display()));
        let m = self.own(&f, name, 0, "")?;
        let mode = m.mode() & 0o7777;
        if mode & 0o002 != 0 {
            return Err(shared(&format!("mode {mode:o}: writable by others")));
        }
        if mode & 0o020 != 0 {
            group_alone(&f, &m).map_err(|why| {
                shared(&format!("mode {mode:o}: writable by its group, and {why}"))
            })?;
        }
        let len = m.len();
        if synced {
            f.sync_all().map_err(|e| state_fault(&path, e))?;
            self.sync_tree()?;
        }
        let bytes = crate::fsread::read_opened(f, len, tlog::MAX_NOTE_BYTES as u64, &path)
            .map_err(|e| state_fault(&path, e))?;
        String::from_utf8(bytes)
            .map(Some)
            .map_err(|_| state_fault(&path, "not UTF-8"))
    }

    /// The lock `name`, made (0600, never through a link) or reused if it is
    /// a regular file of this user that no one else can open (mode 0600 or
    /// less, as this code makes it: another user who opened it could hold
    /// it), held with flock(2) until the file is dropped.
    /// Tried every [`LOCK_POLL`] while another check holds it, for `wait` at
    /// most, then refused as busy. Each check opens it anew, so two checks of
    /// one process exclude each other as two processes do.
    pub(crate) fn lock(&self, name: &str) -> Result<std::fs::File, Refused> {
        let flags = libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_NONBLOCK;
        let f = self
            .open_file(name, flags, 0o600)
            .map_err(|e| self.refused(name, &e))?;
        self.own(
            &f,
            name,
            0o077,
            "open to its group or to others, where this code makes it 0600, and a \
             descriptor another user opened then could hold it: remove it, then run again",
        )?;
        let until = std::time::Instant::now() + self.wait;
        loop {
            match f.try_lock() {
                Ok(()) => return Ok(f),
                Err(std::fs::TryLockError::WouldBlock) => {}
                Err(std::fs::TryLockError::Error(e)) => {
                    return Err(state_fault(&self.file(name), e));
                }
            }
            let left = until.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Err(Refused::Busy(format!(
                    "{}: held by another check of the log for {} s",
                    self.file(name).display(),
                    self.wait.as_secs()
                )));
            }
            std::thread::sleep(left.min(LOCK_POLL));
        }
    }

    /// `bytes` as `name`, whole or not at all: a temporary file of this
    /// write's own ([`StateDir::temporary`]), renamed over `name`, this
    /// directory synced. Two writers, of this process or another, never share
    /// a temporary; one that fails is removed.
    pub(crate) fn write_atomic(&self, name: &str, bytes: &[u8]) -> Result<(), Refused> {
        let tmp = self.temporary(name, bytes)?;
        if let Err(e) = self.rename(&tmp, name) {
            let _ = self.unlink(&tmp);
            return Err(state_fault(&self.file(name), e));
        }
        self.sync()
    }

    /// `bytes` as `name`, or as `<stem>-<n>.<ext>` for the first `n` free,
    /// never over a file there: evidence is kept, not replaced. Through a
    /// temporary as [`StateDir::write_atomic`], published by a hard link,
    /// which fails where a file is. Returns the file written.
    fn write_new(&self, name: &str, bytes: &[u8]) -> Result<PathBuf, Refused> {
        let tmp = self.temporary(name, bytes)?;
        let (stem, ext) = name.rsplit_once('.').unwrap_or((name, ""));
        let mut kept = Err(format!(
            "{}: every name is taken",
            self.file(name).display()
        ));
        for n in 0..1000u32 {
            let to = if n == 0 {
                name.to_string()
            } else {
                format!("{stem}-{n}.{ext}")
            };
            match self.link(&tmp, &to) {
                Ok(()) => {
                    kept = Ok(self.file(&to));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => {
                    kept = Err(format!("{}: {e}", self.file(&to).display()));
                    break;
                }
            }
        }
        let _ = self.unlink(&tmp);
        let kept = kept.map_err(Refused::Unsafe)?;
        self.sync()?;
        Ok(kept)
    }

    /// A new temporary file here, `.<name>.<pid>.<n>.tmp`, holding `bytes`
    /// synced to disk: created by this call alone (`O_CREAT|O_EXCL`, never
    /// through a link, mode 0600), removed if a step fails. The name of a dead
    /// process's leftover is passed over. Its name.
    fn temporary(&self, name: &str, bytes: &[u8]) -> Result<String, Refused> {
        use std::io::Write as _;
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let flags = libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW;
        for _ in 0..64 {
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let tmp = format!(".{name}.{}.{n}.tmp", std::process::id());
            let mut f = match self.open_file(&tmp, flags, 0o600) {
                Ok(f) => f,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(state_fault(&self.file(&tmp), e)),
            };
            return match f.write_all(bytes).and_then(|()| f.sync_all()) {
                Ok(()) => Ok(tmp),
                Err(e) => {
                    let _ = self.unlink(&tmp);
                    Err(state_fault(&self.file(&tmp), e))
                }
            };
        }
        Err(state_fault(&self.file(name), "no free temporary name"))
    }

    fn rename(&self, from: &str, to: &str) -> std::io::Result<()> {
        let (from, to) = (std::ffi::OsStr::new(from), std::ffi::OsStr::new(to));
        let (from, to, d) = (c_name(from)?, c_name(to)?, self.dir.as_raw_fd());
        // SAFETY: `d` is an open directory, both names NUL-terminated strings
        // alive for the call.
        os(unsafe { libc::renameat(d, from.as_ptr(), d, to.as_ptr()) })
    }

    fn link(&self, from: &str, to: &str) -> std::io::Result<()> {
        let (from, to) = (std::ffi::OsStr::new(from), std::ffi::OsStr::new(to));
        let (from, to, d) = (c_name(from)?, c_name(to)?, self.dir.as_raw_fd());
        // SAFETY: as in `rename`; no flag, a link is not followed.
        os(unsafe { libc::linkat(d, from.as_ptr(), d, to.as_ptr(), 0) })
    }

    fn unlink(&self, name: &str) -> std::io::Result<()> {
        let name = c_name(std::ffi::OsStr::new(name))?;
        // SAFETY: as in `rename`.
        os(unsafe { libc::unlinkat(self.dir.as_raw_fd(), name.as_ptr(), 0) })
    }

    /// This directory's entries on disk: a rename, a link or a removal in it.
    fn sync(&self) -> Result<(), Refused> {
        self.dir.sync_all().map_err(|e| state_fault(&self.path, e))
    }

    /// `tlog/`, then the state directory and each directory above it to
    /// `/`, synced: at each admission, not only when one is made, since a
    /// process that made one, or a directory above it, may have died before
    /// it synced it, whoever it ran as.
    fn sync_tree(&self) -> Result<(), Refused> {
        self.sync()?;
        for d in &self.up {
            d.sync_all().map_err(|e| {
                Refused::Unsafe(format!(
                    "{} (the state's directories): {e}",
                    self.path.display()
                ))
            })?;
        }
        Ok(())
    }
}

/// The most links [`walk`] follows, as Linux's own path walk (MAXSYMLINKS).
#[cfg(not(x0ne_sdk))]
const MAX_LINKS: usize = 40;

/// The directory `path` (absolute) names, reached from `/` one component
/// at a time, each opened relative to the one before through no link
/// (openat, O_NOFOLLOW), and its path with no link. Each directory gone
/// through is checked ([`safe_dir`]) before anything in it is read or made,
/// the last aside (its caller checks it, [`own_dir`]): a link is so
/// followed only from a directory that root or this user alone can change,
/// and only if it is root's or this user's (as Linux's protected_symlinks:
/// its owner can point it elsewhere, in a sticky directory too),
/// [`MAX_LINKS`] at most, and a missing directory is made there (mkdirat,
/// 0700) and synced in it, so that a state synced in it later is not lost
/// with its entry. The last component is a directory, never a link.
/// `state_dir` names the state directory in messages.
#[cfg(not(x0ne_sdk))]
fn walk(path: &Path, state_dir: &Path) -> Result<(std::fs::File, PathBuf), Refused> {
    use std::os::unix::fs::OpenOptionsExt as _;
    use std::path::Component;
    let parts = |p: &Path| -> Vec<std::ffi::OsString> {
        p.components()
            .filter_map(|c| match c {
                Component::Normal(n) => Some(n.to_os_string()),
                Component::ParentDir => Some("..".into()),
                Component::RootDir | Component::CurDir | Component::Prefix(_) => None,
            })
            .collect()
    };
    let root = || -> Result<std::fs::File, Refused> {
        let d = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
            .open("/")
            .map_err(|e| state_fault(Path::new("/"), e))?;
        safe_dir(&d, Path::new("/"), state_dir)?;
        Ok(d)
    };
    let failed = |p: &Path, e: std::io::Error| state_fault(p, e);
    let mut cur = root()?;
    let mut real = PathBuf::from("/");
    let mut todo: std::collections::VecDeque<std::ffi::OsString> = parts(path).into();
    let mut links = 0;
    while let Some(name) = todo.pop_front() {
        let last = todo.is_empty();
        let next_path = if name.as_os_str() == ".." {
            real.parent().unwrap_or(Path::new("/")).to_path_buf()
        } else {
            real.join(&name)
        };
        if name.as_os_str() != ".." {
            match lstat_at(&cur, &name) {
                Ok((kind, _)) if kind == libc::S_IFDIR => {}
                Ok((kind, uid)) if kind == libc::S_IFLNK && !last => {
                    if uid != 0 && uid != euid() {
                        return Err(Refused::Unsafe(format!(
                            "{}: a symbolic link of uid {uid}, neither root's nor this \
                             user's ({}); a link on the way to the state directory {} is \
                             followed only if one of them owns it, since its owner can \
                             point it elsewhere, in a sticky directory too \
                             (protected_symlinks)",
                            next_path.display(),
                            euid(),
                            state_dir.display()
                        )));
                    }
                    links += 1;
                    if links > MAX_LINKS {
                        return Err(Refused::Unsafe(format!(
                            "{}: more than {MAX_LINKS} symbolic links on the way to the state \
                             directory {}",
                            next_path.display(),
                            state_dir.display()
                        )));
                    }
                    let target = read_link_at(&cur, &name).map_err(|e| failed(&next_path, e))?;
                    for p in parts(&target).into_iter().rev() {
                        todo.push_front(p);
                    }
                    if target.has_root() {
                        cur = root()?;
                        real = PathBuf::from("/");
                    }
                    continue;
                }
                Ok((kind, _)) if kind == libc::S_IFLNK => {
                    return Err(Refused::Unsafe(format!(
                        "{} is a symbolic link; the state of the log is kept in a directory \
                         named itself",
                        next_path.display()
                    )));
                }
                Ok(_) => {
                    return Err(Refused::Unsafe(format!(
                        "{}: not a directory",
                        next_path.display()
                    )));
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    let made = c_name(&name).and_then(|n| {
                        // SAFETY: `cur` is an open directory and `n` a
                        // NUL-terminated string, both alive for the call.
                        os(unsafe { libc::mkdirat(cur.as_raw_fd(), n.as_ptr(), 0o700) })
                    });
                    match made {
                        Ok(()) => cur.sync_all().map_err(|e| failed(&real, e))?,
                        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                        Err(e) => return Err(failed(&next_path, e)),
                    }
                }
                Err(e) => return Err(failed(&next_path, e)),
            }
        }
        let next = open_at(
            &cur,
            &name,
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW,
            0,
        )
        .map_err(|e| not_a_dir_at(&cur, &name, &next_path, &e))?;
        if !last {
            safe_dir(&next, &next_path, state_dir)?;
        }
        cur = next;
        real = next_path;
    }
    Ok((cur, real))
}

/// Each directory above `top`, the state directory, whose path with no link
/// is `real`, to `/`: each opened by `..` from the one below it, so the
/// directories it is in whatever path reached it, and checked
/// ([`safe_dir`]), all synced with the state.
#[cfg(not(x0ne_sdk))]
fn above(
    top: &std::fs::File,
    real: &Path,
    state_dir: &Path,
) -> Result<Vec<std::fs::File>, Refused> {
    use std::os::unix::fs::MetadataExt as _;
    let mut names = real.ancestors().skip(1);
    let mut all: Vec<std::fs::File> = Vec::new();
    loop {
        let from = all.last().unwrap_or(top);
        let p = names.next().unwrap_or(Path::new("/"));
        let failed = |e: std::io::Error| state_fault(p, e);
        let up = open_at(
            from,
            std::ffi::OsStr::new(".."),
            libc::O_RDONLY | libc::O_DIRECTORY,
            0,
        )
        .map_err(failed)?;
        let (m, below) = (
            up.metadata().map_err(failed)?,
            from.metadata().map_err(failed)?,
        );
        if (m.dev(), m.ino()) == (below.dev(), below.ino()) {
            break;
        }
        safe_dir(&up, p, state_dir)?;
        all.push(up);
    }
    Ok(all)
}

/// `d`, opened as `path` on the way to the state directory `state_dir`, as
/// OpenSSH's StrictModes checks the path to a key (`safe_path`): owned by
/// root or by this user, and writable by no one else: not by others, nor by
/// its group unless that group's one member is its owner and no access ACL
/// names anyone else ([`group_alone`]; the group's count is Debian's
/// OpenSSH's), unless it is root's and sticky (as /tmp),
/// where no one else can rename or replace what another user made.
/// Otherwise another user could rename the state directory away, or point
/// a link on the way to it elsewhere, between two admissions, and the next
/// one would begin a new state: refused ([`Refused::Unsafe`]), named.
#[cfg(not(x0ne_sdk))]
fn safe_dir(d: &std::fs::File, path: &Path, state_dir: &Path) -> Result<(), Refused> {
    use std::os::unix::fs::MetadataExt as _;
    let m = d.metadata().map_err(|e| state_fault(path, e))?;
    let uid = euid();
    if m.uid() != 0 && m.uid() != uid {
        return Err(Refused::Unsafe(format!(
            "{}: owned by uid {}, neither root nor this user ({uid}); every directory on \
             the way to the state directory {} is root's or this user's",
            path.display(),
            m.uid(),
            state_dir.display()
        )));
    }
    let mode = m.mode() & 0o7777;
    if m.uid() == 0 && mode & 0o1000 != 0 {
        return Ok(());
    }
    let shared = |how: String, fix: &str| {
        Refused::Unsafe(format!(
            "{}: {how}: another user could rename the state directory {} away, or a link \
             on the way to it ({fix} it, or set XDG_STATE_HOME to a directory of this \
             user's)",
            path.display(),
            state_dir.display()
        ))
    };
    if mode & 0o002 != 0 {
        return Err(shared(
            format!("writable by others (mode {mode:o}), and not a sticky directory of root's"),
            "chmod go-w",
        ));
    }
    if mode & 0o020 != 0 {
        group_alone(d, &m).map_err(|why| {
            shared(
                format!("writable by its group (mode {mode:o}), and {why}"),
                "chmod g-w",
            )
        })?;
    }
    Ok(())
}

/// `m`, the metadata of `f`, a directory or a file of the state its group
/// can write: Ok when that group's one member is its owner, as Debian's
/// OpenSSH counts a group's members before it accepts a group-writable
/// `~/.ssh/config` (`secure_permissions`,
/// `debian/patches/user-group-modes.patch`): the private group each user
/// has under Debian's and Ubuntu's defaults, whose umask of 002 leaves what
/// the user makes writable by it; and when `f` has no access ACL beyond its
/// owner, group and others. With one, the group bits of the mode are the
/// ACL's mask, which also lets the users and groups it names write
/// (acl(5)). Its owner is then the only user its group bits let write.
/// Otherwise why not, the member or the ACL's entries named
/// ([`crate::private_group::alone`], [`crate::private_group::base_acl_only`]);
/// a database or an ACL that cannot be read refuses too. Read through NSS,
/// and the ACL on the descriptor, each time it is asked, never cached.
#[cfg(not(x0ne_sdk))]
fn group_alone(f: &std::fs::File, m: &std::fs::Metadata) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt as _;
    let (gid, owner) = (m.gid(), m.uid());
    let alone = || {
        #[cfg(test)]
        {
            let faked = tests::ACCOUNTS.with(|a| {
                a.borrow()
                    .as_ref()
                    .map(|db| crate::private_group::alone(db.as_ref(), gid, owner))
            });
            if let Some(said) = faked {
                return said;
            }
        }
        crate::private_group::alone(&crate::private_group::System, gid, owner)
    };
    let acl = || {
        #[cfg(test)]
        {
            let faked = tests::ACLS.with(|a| a.borrow().as_ref().map(|read| read(f)));
            if let Some(read) = faked {
                return read;
            }
        }
        crate::private_group::access_acl(f)
    };
    alone()?;
    match acl() {
        Ok(None) => Ok(()),
        Ok(Some(x)) => crate::private_group::base_acl_only(&x),
        Err(e) => Err(format!(
            "its access ACL could not be read (system.posix_acl_access): {e}"
        )),
    }
}

/// An error opening `name` in `dir`, at `path`, as a directory through no
/// link: a link or another file there, or any other error, refused as the
/// state's ([`state_fault`]).
#[cfg(not(x0ne_sdk))]
fn not_a_dir_at(
    dir: &std::fs::File,
    name: &std::ffi::OsStr,
    path: &Path,
    e: &std::io::Error,
) -> Refused {
    match lstat_at(dir, name) {
        Ok((kind, _)) if kind == libc::S_IFLNK => Refused::Unsafe(format!(
            "{} is a symbolic link; the state of the log is kept in a directory named \
             itself",
            path.display()
        )),
        Ok((kind, _)) if kind != libc::S_IFDIR => {
            Refused::Unsafe(format!("{}: not a directory", path.display()))
        }
        _ => state_fault(path, e),
    }
}

/// The type of `name` in `dir` (`S_IFMT` of its mode) and its owner, a
/// link not followed (fstatat, AT_SYMLINK_NOFOLLOW).
#[cfg(not(x0ne_sdk))]
fn lstat_at(
    dir: &std::fs::File,
    name: &std::ffi::OsStr,
) -> std::io::Result<(libc::mode_t, libc::uid_t)> {
    let name = c_name(name)?;
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `dir` is an open directory, `name` a NUL-terminated string and
    // `st` a buffer of the size fstatat writes, all alive for the call.
    os(unsafe {
        libc::fstatat(
            dir.as_raw_fd(),
            name.as_ptr(),
            st.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    })?;
    // SAFETY: fstatat succeeded, so it filled `st`.
    let st = unsafe { st.assume_init() };
    Ok((st.st_mode & libc::S_IFMT, st.st_uid))
}

/// The target of the link `name` in `dir` (readlinkat), at most
/// `LINK_MAX_BYTES - 1` bytes.
#[cfg(not(x0ne_sdk))]
fn read_link_at(dir: &std::fs::File, name: &std::ffi::OsStr) -> std::io::Result<PathBuf> {
    use std::os::unix::ffi::OsStringExt as _;
    const LINK_MAX_BYTES: usize = 4096;
    let name = c_name(name)?;
    let mut buf = vec![0_u8; LINK_MAX_BYTES];
    // SAFETY: `dir` is an open directory, `name` a NUL-terminated string and
    // `buf` writable for its length, all alive for the call.
    let n = unsafe {
        libc::readlinkat(
            dir.as_raw_fd(),
            name.as_ptr(),
            buf.as_mut_ptr().cast(),
            buf.len(),
        )
    };
    let n = usize::try_from(n).map_err(|_| std::io::Error::last_os_error())?;
    if n >= buf.len() {
        return Err(std::io::Error::from_raw_os_error(libc::ENAMETOOLONG));
    }
    buf.truncate(n);
    Ok(PathBuf::from(std::ffi::OsString::from_vec(buf)))
}

/// `dir`, opened as `path`, is a directory of this user that no one else
/// can write in: not others, nor its group unless that group's one member
/// is this user and no access ACL names anyone else ([`group_alone`]).
#[cfg(not(x0ne_sdk))]
fn own_dir(dir: &std::fs::File, path: &Path) -> Result<(), Refused> {
    use std::os::unix::fs::MetadataExt as _;
    let m = dir.metadata().map_err(|e| state_fault(path, e))?;
    let uid = euid();
    if !m.is_dir() {
        return Err(Refused::Unsafe(format!(
            "{}: not a directory",
            path.display()
        )));
    }
    if m.uid() != uid {
        return Err(Refused::Unsafe(format!(
            "{}: owned by uid {}, not by this user ({uid}); the state of the log is kept \
             in a directory of this user alone",
            path.display(),
            m.uid()
        )));
    }
    let mode = m.mode() & 0o7777;
    if mode & 0o002 != 0 {
        return Err(Refused::Unsafe(format!(
            "{}: writable by others (mode {mode:o}); the state of the log is kept in a \
             directory of this user alone (chmod go-w)",
            path.display()
        )));
    }
    if mode & 0o020 != 0 {
        group_alone(dir, &m).map_err(|why| {
            Refused::Unsafe(format!(
                "{}: writable by its group (mode {mode:o}), and {why}; the state of the log \
                 is kept in a directory of this user alone, or of a group whose one member \
                 is this user (chmod g-w)",
                path.display()
            ))
        })?;
    }
    Ok(())
}

/// An error of the state of the log on this machine at `path`: of its
/// directories, of its files, of their reads and writes, or a state that is
/// not a checkpoint the pinned log signed. Refused as the state's
/// ([`Refused::Unsafe`], 109), never as the log's (100): the reference and
/// its log are not what failed.
#[cfg(not(x0ne_sdk))]
fn state_fault(path: &Path, e: impl std::fmt::Display) -> Refused {
    Refused::Unsafe(format!("{}: {e}", path.display()))
}

#[cfg(not(x0ne_sdk))]
fn euid() -> u32 {
    // SAFETY: geteuid has no preconditions.
    unsafe { libc::geteuid() }
}

/// `name`, one component, as C takes it.
#[cfg(not(x0ne_sdk))]
fn c_name(name: &std::ffi::OsStr) -> std::io::Result<std::ffi::CString> {
    use std::os::unix::ffi::OsStrExt as _;
    std::ffi::CString::new(name.as_bytes())
        .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))
}

/// A libc call's -1 as the error it set.
#[cfg(not(x0ne_sdk))]
fn os(r: libc::c_int) -> std::io::Result<()> {
    if r < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// openat(2) of `name` in `dir`, close-on-exec.
#[cfg(not(x0ne_sdk))]
fn open_at(
    dir: &std::fs::File,
    name: &std::ffi::OsStr,
    flags: libc::c_int,
    mode: libc::c_uint,
) -> std::io::Result<std::fs::File> {
    use std::os::fd::FromRawFd as _;
    let name = c_name(name)?;
    // SAFETY: `dir` is an open directory and `name` a NUL-terminated string,
    // both alive for the call; a descriptor returned is owned by nothing else.
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            name.as_ptr(),
            flags | libc::O_CLOEXEC,
            mode,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` was just opened and is owned by nothing else.
    Ok(unsafe { std::fs::File::from_raw_fd(fd) })
}

/// The checkpoint against the last one verified on this machine, kept in
/// `state`: the same size, the same root; another size, a consistency proof
/// from the log's tiles. A fork keeps both signed notes as evidence and
/// refuses; the larger checkpoint is kept, and the state never goes back.
///
/// The log is read with the state unlocked. Then, under the state's lock
/// ([`StateDir::lock`], waited for the state's `wait` at most): the state
/// read again, it and its directories synced; compared; written and synced;
/// nothing else. A state
/// that moved meanwhile, whose comparison needs other tiles, is compared
/// again from the start, at most [`STATE_RETRIES`] times, then refused as
/// busy. Every check of this log on this machine, a relay per session and a
/// probe beside them, decides on the state as the one before it left it,
/// and none waits on another's reads of the log.
#[cfg(not(x0ne_sdk))]
fn consistent_with_last_seen(
    policy: &Policy,
    cp: &Checkpoint,
    note: &str,
    log: &dyn TileSource,
    state: &StateDir,
    now: u64,
) -> Result<(), Refused> {
    let (name, lock) = state_names(&policy.origin);
    let file = state.file(&name);
    let opened = |last: &str| {
        let kept = "keep it: move it aside, then run again, and the state begins anew \
                    from the next checkpoint verified";
        policy
            .open(last)
            .map(|(seen, _)| seen)
            .map_err(|e| state_fault(&file, format!("{e}; {kept}")))
    };
    // Two signed heads of one size and two roots prove a fork; a consistency
    // proof from the log's tiles that fails shows a fork or tiles that do not
    // match the log's own signed heads. Refused either way, both heads kept.
    let fork = |lead: &str, why: String, last: &str| -> Refused {
        let body = format!("{lead}: {why}\n\n# last verified\n{last}\n# presented\n{note}");
        let kept = state
            .write_new(&format!("fork-{now}.txt"), body.as_bytes())
            .map(|kept| format!("; both signed checkpoints kept in {}", kept.display()))
            .unwrap_or_default();
        Refused::NotLogged(format!("{lead}: {why}{kept}"))
    };
    let two_roots = |seen: &Checkpoint, last: &str| {
        fork(
            "the log forked",
            format!(
                "two signed checkpoints of size {}: root {} seen before, root {} now",
                cp.size,
                tlog::hex(&seen.root),
                tlog::hex(&cp.root)
            ),
            last,
        )
    };
    let mut last = state.read(&name, false)?;
    for _ in 0..=STATE_RETRIES {
        // Unlocked: what this checkpoint needs against the state read, the
        // log's tiles read and verified here; none for the same size.
        let mut proved = None;
        if let Some(last) = &last {
            let seen = opened(last)?;
            if seen.size == cp.size {
                if seen.root != cp.root {
                    return Err(two_roots(&seen, last.as_str()));
                }
            } else {
                let (small, large) = if seen.size < cp.size {
                    (&seen, cp)
                } else {
                    (cp, &seen)
                };
                let mut t = tlog::TileHashes::new(log, large.size);
                let proof =
                    tlog::consistency_proof(&mut t, small.size, large.size).map_err(|e| {
                        format!(
                            "this checkpoint ({}) cannot be compared with the last one \
                             verified here ({}): {e}",
                            root_line(cp),
                            root_line(&seen)
                        )
                    })?;
                tlog::verify_consistency(small.size, large.size, &proof, &small.root, &large.root)
                    .map_err(|e| {
                        fork(
                            "the log forked, or its tiles do not match its signed checkpoints",
                            format!("{} then {}: {e}", root_line(&seen), root_line(cp)),
                            last.as_str(),
                        )
                    })?;
                proved = Some(seen);
            }
        }
        // Locked: read, compare, write, sync.
        let locked = state.lock(&lock)?;
        let now_last = state.read(&name, true)?;
        let write = match &now_last {
            None => true,
            Some(l) => {
                let seen = opened(l)?;
                if seen.size == cp.size {
                    if seen.root != cp.root {
                        drop(locked);
                        return Err(two_roots(&seen, l.as_str()));
                    }
                    false
                } else if proved
                    .as_ref()
                    .is_some_and(|p| p.size == seen.size && p.root == seen.root)
                {
                    cp.size > seen.size
                } else {
                    drop(locked);
                    last = now_last;
                    continue;
                }
            }
        };
        if write {
            state.write_atomic(&name, note.as_bytes())?;
        }
        return Ok(());
    }
    Err(Refused::Busy(format!(
        "{}: moved by other checks of the log at each of {} reads of it",
        file.display(),
        STATE_RETRIES + 1
    )))
}

/// What the log check of a reference file reads besides the reference: its
/// proof, and the log itself when the proof alone does not settle it. The
/// default is the relay's own: `<reference>.tlog-proof` next to the file,
/// and the log read when the proof's quorum is stale or its checkpoint
/// must be compared with the last one verified here.
#[cfg(not(x0ne_sdk))]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LogCheck {
    /// `--tlog-proof <file>`: the proof is read there instead, as the one
    /// next to the reference is (`fsread::read_capped`: a regular file,
    /// never through a link as its last component, at most
    /// `MAX_PROOF_BYTES`). It is checked against the same pins: where it
    /// lies changes nothing of what it must prove.
    pub proof: Option<PathBuf>,
    /// Nothing of the log is read, over the network or from a directory: a
    /// proof whose quorum is stale, or whose checkpoint has another size
    /// than the last one verified here, is refused rather than refreshed or
    /// compared from the log's tiles. For a check before a session
    /// (`x0ne-engine-proxy check-reference --offline`), never for a session.
    pub offline: bool,
    /// When the admission began on the monotonic clock, read with the `now`
    /// it is checked at, before the reference was read: the quorum is
    /// checked again last, at `now` plus the time since. None: from the
    /// beginning of [`check_file`].
    pub since: Option<std::time::Instant>,
}

#[cfg(not(x0ne_sdk))]
impl LogCheck {
    /// The proof of the reference at `reference`: `proof`, else
    /// `<reference>.tlog-proof`.
    pub fn proof_path(&self, reference: &Path) -> PathBuf {
        self.proof.clone().unwrap_or_else(|| proof_path(reference))
    }
}

/// Why the log is not read under [`LogCheck::offline`].
#[cfg(not(x0ne_sdk))]
pub const OFFLINE: &str = "the log is not read (offline): the proof alone must settle it";

/// The log check of a reference file: its proof, read where `how` says
/// (next to it by default), every error of the log naming the file read;
/// a refusal of the state names the state's file.
#[cfg(not(x0ne_sdk))]
pub fn check_file(
    reference_path: &Path,
    reference: &[u8],
    anchor: &Anchor,
    state_dir: &Path,
    now: u64,
    how: &LogCheck,
) -> Result<Logged, Refused> {
    let began = Began {
        unix: now,
        at: how.since.unwrap_or_else(std::time::Instant::now),
    };
    let policy = anchor.policy()?;
    let proof_path = how.proof_path(reference_path);
    let proof = crate::fsread::read_capped(&proof_path, MAX_PROOF_BYTES)
        .map_err(|e| format!("no proof of inclusion, {}: {e}", proof_path.display()))?;
    #[cfg(all(test, not(x0ne_sdk)))]
    std::thread::sleep(tests::PROOF_READ_TAKES.with(std::cell::Cell::get));
    let proof =
        String::from_utf8(proof).map_err(|_| format!("{}: not UTF-8", proof_path.display()))?;
    let source: Box<dyn TileSource> = if how.offline {
        Box::new(Unreadable(OFFLINE.into()))
    } else {
        policy.source(reference_path)
    };
    check_waiting(
        reference,
        &proof,
        policy,
        source.as_ref(),
        state_dir,
        began,
        STATE_WAIT,
    )
    .map_err(|e| match e {
        Refused::NotLogged(e) => Refused::NotLogged(format!("{}: {e}", proof_path.display())),
        other => other,
    })
}

#[cfg(test)]
impl Anchor {
    pub(crate) fn of(policy: Policy) -> Self {
        Anchor(Ok(policy))
    }
    pub(crate) fn none() -> Self {
        Anchor(Err(NO_LOG.into()))
    }
}

/// The TEST log, pinned on a bench: x0ne-sdk's `test-anchor` builds only.
#[cfg(x0ne_sdk_test_anchor)]
impl Anchor {
    pub(crate) fn test() -> Self {
        Anchor(Ok(test_log::policy()))
    }
}

/// The TEST log and its TEST witness: keys derived from public strings, so
/// anyone can sign with them. Compiled in every `test-archive-key` build,
/// pinned only by a debug one (`Anchor::production`). `LocalLog` is a log on
/// disk in the tlog-tiles layout, for tests and local rehearsals.
#[cfg(any(test, feature = "test-archive-key"))]
pub mod test_log {
    #[cfg(not(x0ne_sdk))]
    pub use super::test_log_files::{cosign, log_reference, LocalLog};
    use super::*;
    use ed25519_dalek::SigningKey;
    use sha2::{Digest, Sha256};

    pub const ORIGIN: &str = "test.invalid/x0ne-engine/tlog";
    pub const WITNESS: &str = "test.invalid/x0ne-engine/witness";
    /// Ten years: the TEST proofs committed as fixtures stay fresh. The
    /// freshness check is tested on a one-day policy (`tests`).
    pub const MAX_AGE_S: u64 = 3650 * 24 * 3600;

    pub fn secret(label: &str) -> SigningKey {
        SigningKey::from_bytes(
            &Sha256::digest(format!(
                "x0ne-engine TEST transparency log, not for release: {label}"
            ))
            .into(),
        )
    }

    pub fn log_key() -> NoteKey {
        NoteKey::new(
            ORIGIN,
            KeyKind::Ed25519,
            secret("log").verifying_key().to_bytes(),
        )
        .expect("TEST log key")
    }

    pub fn witness_key() -> NoteKey {
        NoteKey::new(
            WITNESS,
            KeyKind::CosignatureV1,
            secret("witness").verifying_key().to_bytes(),
        )
        .expect("TEST witness key")
    }

    pub fn policy() -> Policy {
        Policy {
            origin: ORIGIN.into(),
            log: log_key(),
            witnesses: vec![witness_key()],
            quorum: 1,
            max_age_s: MAX_AGE_S,
            tiles: Tiles::BesideReference,
        }
    }

    /// A proof of `reference` in a TEST log that holds it alone: the
    /// checkpoint signed by the TEST log and cosigned by the TEST witness at
    /// `time`, the empty inclusion path. What `log_reference` writes for a
    /// log's first entry, in memory: x0ne-sdk's benches read no file.
    pub fn proof_of_one(reference: &[u8], time: u64) -> String {
        let mut log = MemoryLog::new();
        log.append(reference);
        log.proof(0, time)
    }

    /// The TEST log in memory: its entries, and what it signs at any size.
    /// x0ne-sdk's tests grow it, fork it (a second one with other entries,
    /// under the same TEST key) and take its consistency proofs.
    #[derive(Debug, Clone, Default)]
    pub struct MemoryLog {
        entries: Vec<Vec<u8>>,
    }

    impl MemoryLog {
        pub fn new() -> Self {
            Self::default()
        }

        /// Logs a reference's bytes; its index.
        pub fn append(&mut self, reference: &[u8]) -> u64 {
            self.append_entry(entry(reference))
        }

        /// Logs an entry of any type as it is; its index.
        pub fn append_entry(&mut self, entry: Vec<u8>) -> u64 {
            self.entries.push(entry);
            self.size() - 1
        }

        pub fn size(&self) -> u64 {
            self.entries.len() as u64
        }

        fn leaves(&self) -> Vec<tlog::Hash> {
            self.entries.iter().map(|e| tlog::leaf_hash(e)).collect()
        }

        /// The entry bundles that a client which read `from` entries asks for, as a log serves
        /// them.
        pub fn bundles(&self, from: u64) -> Vec<Vec<u8>> {
            let bundle = |(index, width)| {
                let at = (index * tlog::TILE_WIDTH) as usize;
                let held = &self.entries[at..at + width as usize];
                let one = |e: &Vec<u8>| [&(e.len() as u16).to_be_bytes()[..], e].concat();
                held.iter().flat_map(one).collect()
            };
            crate::log_range::bundles(from, self.size())
                .map(bundle)
                .collect()
        }

        /// The checkpoint of the current size, signed by the TEST log and
        /// cosigned by the TEST witness at `time`.
        pub fn checkpoint_note(&self, time: u64) -> String {
            self.checkpoint_note_of(self.size(), time)
        }

        /// The same, of a log that would have `size` entries.
        pub fn checkpoint_note_of(&self, size: u64, time: u64) -> String {
            let text = Checkpoint {
                origin: ORIGIN.into(),
                size,
                root: tlog::mth_of(&self.leaves()),
                extensions: vec![],
            }
            .text();
            format!(
                "{text}\n{}{}",
                tlog::sign_line(&text, &log_key(), &secret("log"), 0),
                tlog::sign_line(&text, &witness_key(), &secret("witness"), time)
            )
        }

        /// `<reference>.tlog-proof` of the entry at `index`, against the
        /// current checkpoint.
        pub fn proof(&self, index: u64, time: u64) -> String {
            let hashes =
                tlog::inclusion_proof(&mut tlog::Leaves(&self.leaves()), index, self.size())
                    .expect("an index of this log");
            tlog::format_tlog_proof(index, &hashes, &self.checkpoint_note(time))
        }

        /// The tlog-witness `add-checkpoint` body from size `old` to the
        /// current checkpoint, cosigned at `time`.
        pub fn consistency(&self, old: u64, time: u64) -> String {
            let hashes =
                tlog::consistency_proof(&mut tlog::Leaves(&self.leaves()), old, self.size())
                    .expect("a size this log passed");
            tlog::format_add_checkpoint(old, &hashes, &self.checkpoint_note(time))
        }
    }
}

/// The TEST log on disk: what `test_log` re-exports outside x0ne-sdk,
/// which reads and writes no file.
#[cfg(all(any(test, feature = "test-archive-key"), not(x0ne_sdk)))]
pub mod test_log_files {
    use super::test_log::{secret, witness_key, ORIGIN};
    use super::*;
    use ed25519_dalek::SigningKey;

    /// `bytes` at `path`, whole or not at all: a temporary of this write's
    /// own beside it (created exclusively), renamed over it.
    fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
        use std::io::Write as _;
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let err = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = path.with_file_name(format!(".{name}.{}.{n}.tmp", std::process::id()));
        let written = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
            .and_then(|()| std::fs::rename(&tmp, path));
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(err(path, e));
        }
        Ok(())
    }

    /// A log in `dir`: `leaves` (32-byte leaf hashes, appended), `tile/`,
    /// `checkpoint`. Signed by `log_secret` under `origin`.
    pub struct LocalLog {
        pub dir: PathBuf,
        pub origin: String,
        pub log: NoteKey,
        log_secret: SigningKey,
        pub leaves: Vec<tlog::Hash>,
    }

    impl LocalLog {
        /// The TEST log in `dir`, with what it already holds.
        pub fn open(dir: &Path) -> Result<Self, String> {
            Self::open_as(dir, ORIGIN, secret("log"))
        }

        pub fn open_as(dir: &Path, origin: &str, log_secret: SigningKey) -> Result<Self, String> {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            let leaves = match std::fs::read(dir.join("leaves")) {
                Ok(b) if b.len().is_multiple_of(32) => b.as_chunks::<32>().0.to_vec(),
                Ok(_) => return Err("leaves: not a list of 32-byte hashes".into()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
                Err(e) => return Err(format!("leaves: {e}")),
            };
            let log = NoteKey::new(
                origin,
                KeyKind::Ed25519,
                log_secret.verifying_key().to_bytes(),
            )?;
            Ok(LocalLog {
                dir: dir.to_path_buf(),
                origin: origin.into(),
                log,
                log_secret,
                leaves,
            })
        }

        pub fn append(&mut self, entry: &[u8]) -> Result<u64, String> {
            self.leaves.push(tlog::leaf_hash(entry));
            let bytes: Vec<u8> = self.leaves.iter().flatten().copied().collect();
            std::fs::write(self.dir.join("leaves"), bytes).map_err(|e| format!("leaves: {e}"))?;
            Ok(self.leaves.len() as u64 - 1)
        }

        pub fn size(&self) -> u64 {
            self.leaves.len() as u64
        }

        /// The tiles of the current size (partial ones included), and the
        /// checkpoint text, signed by the log alone.
        pub fn publish(&self) -> Result<String, String> {
            let mut level: Vec<tlog::Hash> = self.leaves.clone();
            let mut lvl = 0u32;
            while !level.is_empty() {
                for (n, chunk) in level.chunks(tlog::TILE_WIDTH as usize).enumerate() {
                    let p = self
                        .dir
                        .join(tlog::tile_path(lvl, n as u64, chunk.len() as u64));
                    std::fs::create_dir_all(p.parent().expect("tile dir"))
                        .map_err(|e| format!("{}: {e}", p.display()))?;
                    let bytes: Vec<u8> = chunk.iter().flatten().copied().collect();
                    std::fs::write(&p, bytes).map_err(|e| format!("{}: {e}", p.display()))?;
                }
                level = level
                    .as_chunks::<{ tlog::TILE_WIDTH as usize }>()
                    .0
                    .iter()
                    .map(|c| tlog::mth_of(c.as_slice()))
                    .collect();
                lvl += 1;
            }
            let cp = Checkpoint {
                origin: self.origin.clone(),
                size: self.size(),
                root: tlog::mth_of(&self.leaves),
                extensions: vec![],
            };
            let text = cp.text();
            let note = format!(
                "{text}\n{}",
                tlog::sign_line(&text, &self.log, &self.log_secret, 0)
            );
            write_atomic(&self.dir.join("checkpoint"), note.as_bytes())?;
            Ok(note)
        }

        pub fn proof(&self, index: u64, checkpoint_note: &str) -> Result<String, String> {
            let n = tlog::parse_note(checkpoint_note)?;
            let cp = tlog::parse_checkpoint(&n.text)?;
            let leaves = &self.leaves[..cp.size as usize];
            let hashes = tlog::inclusion_proof(&mut tlog::Leaves(leaves), index, cp.size)?;
            Ok(tlog::format_tlog_proof(index, &hashes, checkpoint_note))
        }
    }

    /// The TEST witness adds its cosignature at `time` to a checkpoint note.
    /// It verifies the log's signature, and consistency with the last
    /// checkpoint it cosigned (`<witness_dir>/witness-state`) from the tiles
    /// the log serves: a fork is refused.
    pub fn cosign(
        witness_dir: &Path,
        log_tiles: &dyn TileSource,
        note: &str,
        log: &NoteKey,
        time: u64,
    ) -> Result<String, String> {
        let n = tlog::parse_note(note)?;
        tlog::open_note(&n, std::slice::from_ref(log)).map_err(|e| format!("witness: {e}"))?;
        let cp = tlog::parse_checkpoint(&n.text)?;
        let state = witness_dir.join("witness-state");
        if let Ok(prev) = std::fs::read_to_string(&state) {
            let prev = tlog::parse_checkpoint(&prev)?;
            if prev.size > cp.size {
                return Err("witness: refused, the log went back".into());
            }
            let mut t = tlog::TileHashes::new(log_tiles, cp.size);
            tlog::consistency_proof(&mut t, prev.size, cp.size)
                .and_then(|p| {
                    tlog::verify_consistency(prev.size, cp.size, &p, &prev.root, &cp.root)
                })
                .map_err(|e| format!("witness: refused, {e}"))?;
        }
        write_atomic(&state, n.text.as_bytes())?;
        Ok(format!(
            "{note}{}",
            tlog::sign_line(&n.text, &witness_key(), &secret("witness"), time)
        ))
    }

    /// Log a reference file in the TEST log next to it (`<dir>/tlog/`),
    /// cosign at `time`, and write `<reference>.tlog-proof`.
    pub fn log_reference(reference: &Path, time: u64) -> Result<u64, String> {
        let bytes =
            std::fs::read(reference).map_err(|e| format!("{}: {e}", reference.display()))?;
        let dir = reference.parent().unwrap_or(Path::new(".")).join("tlog");
        let mut log = LocalLog::open(&dir)?;
        let index = log.append(&entry(&bytes))?;
        let note = log.publish()?;
        let note = cosign(&dir, &DirTiles(dir.clone()), &note, &log.log, time)?;
        write_atomic(&dir.join("checkpoint"), note.as_bytes())?;
        write_atomic(&proof_path(reference), log.proof(index, &note)?.as_bytes())?;
        Ok(index)
    }
}

#[cfg(all(test, not(x0ne_sdk)))]
pub(crate) mod tests {
    use super::test_log::*;
    use super::*;

    const NOW: u64 = 1_792_627_200; // 2026-10-22T00:00:00Z

    /// The mode of `p` set to `mode`.
    pub(crate) fn set_mode(p: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    /// The names in the directory `p`.
    pub(crate) fn listed(p: &Path) -> Vec<String> {
        std::fs::read_dir(p)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    }

    /// `p`, itself if it is a link (lchown), given to uid 65534: whether it
    /// could be, as root only.
    pub(crate) fn given_away(p: &Path) -> bool {
        euid() == 0 && std::os::unix::fs::lchown(p, Some(65534), Some(65534)).is_ok()
    }

    thread_local! {
        /// The account databases the checks of this thread read in place of
        /// the system's, while a test sets them ([`with_accounts`]).
        pub(crate) static ACCOUNTS: std::cell::RefCell<Option<Box<dyn crate::private_group::Accounts>>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Databases where the group of every file is `team`, the primary group
    /// of this user alone, its entry listing the names given: none, `team`
    /// is this user's private group; another, `team` has another member.
    pub(crate) struct Team(pub Vec<&'static str>);

    impl crate::private_group::Accounts for Team {
        fn group(&self, _: u32) -> Result<Option<crate::private_group::Group>, String> {
            Ok(Some(crate::private_group::Group {
                name: "team".into(),
                listed: self.0.iter().map(|n| String::from(*n)).collect(),
            }))
        }
        fn primary(&self, _: u32) -> Result<Vec<(String, u32)>, String> {
            Ok(vec![("me".into(), euid())])
        }
        fn user(&self, uid: u32) -> Result<Option<String>, String> {
            Ok((uid == euid()).then(|| "me".into()))
        }
    }

    /// What reads an object's access ACL in place of the system
    /// (`private_group::access_acl`): the bytes of one, None, or an error.
    pub(crate) type AclReader = Box<dyn Fn(&std::fs::File) -> std::io::Result<Option<Vec<u8>>>>;

    thread_local! {
        /// The access ACL reader the checks of this thread use in place of
        /// the system's, while a test sets one ([`with_acl`]).
        pub(crate) static ACLS: std::cell::RefCell<Option<AclReader>> =
            const { std::cell::RefCell::new(None) };
    }

    /// `f` run with the checks of this thread reading every access ACL with
    /// `read`, then the system's again.
    pub(crate) fn with_acl<T>(
        read: impl Fn(&std::fs::File) -> std::io::Result<Option<Vec<u8>>> + 'static,
        f: impl FnOnce() -> T,
    ) -> T {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                ACLS.with(|a| *a.borrow_mut() = None);
            }
        }
        ACLS.with(|a| *a.borrow_mut() = Some(Box::new(read)));
        let _reset = Reset;
        f()
    }

    /// The access ACL of the object `path` set to `acl` (its xattr bytes),
    /// as setfacl sets it: Err when this file system keeps none.
    pub(crate) fn set_acl(path: &Path, acl: &[u8]) -> std::io::Result<()> {
        use std::os::unix::ffi::OsStrExt as _;
        let c = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: both strings are NUL-terminated and `acl` readable for its
        // length; all alive for the call.
        let r = unsafe {
            libc::setxattr(
                c.as_ptr(),
                c"system.posix_acl_access".as_ptr(),
                acl.as_ptr().cast(),
                acl.len(),
                0,
            )
        };
        if r != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    /// `f` run with the checks of this thread reading `db`, then the
    /// system's again.
    pub(crate) fn with_accounts<T>(
        db: impl crate::private_group::Accounts + 'static,
        f: impl FnOnce() -> T,
    ) -> T {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                ACCOUNTS.with(|a| *a.borrow_mut() = None);
            }
        }
        ACCOUNTS.with(|a| *a.borrow_mut() = Some(Box::new(db)));
        let _reset = Reset;
        f()
    }

    /// [`super::check_file`], its refusal as text, as these tests read it.
    fn check_file(
        reference_path: &Path,
        reference: &[u8],
        anchor: &Anchor,
        state_dir: &Path,
        now: u64,
        how: &LogCheck,
    ) -> Result<Logged, String> {
        super::check_file(reference_path, reference, anchor, state_dir, now, how)
            .map_err(|e| e.to_string())
    }
    const DAY: u64 = 24 * 3600;

    /// The TEST log with a one-day freshness window.
    fn day() -> Policy {
        Policy {
            max_age_s: DAY,
            ..policy()
        }
    }

    fn setup(n: usize) -> (tempfile::TempDir, Vec<PathBuf>) {
        let dir = tempfile::tempdir().unwrap();
        let refs = (0..n)
            .map(|i| {
                let p = dir.path().join(format!("x0ne-cvm-0.{i}.0.json"));
                std::fs::write(&p, format!("{{\"reference\": {i}}}")).unwrap();
                log_reference(&p, NOW - 60).unwrap();
                p
            })
            .collect();
        (dir, refs)
    }

    fn state(dir: &tempfile::TempDir) -> PathBuf {
        dir.path().join("state")
    }

    fn checked(p: &Path, dir: &tempfile::TempDir, now: u64) -> Result<Logged, String> {
        let bytes = std::fs::read(p).unwrap();
        check_file(
            p,
            &bytes,
            &Anchor::of(day()),
            &state(dir),
            now,
            &LogCheck::default(),
        )
    }

    #[test]
    fn a_logged_reference_passes_and_names_its_checkpoint() {
        let (dir, refs) = setup(3);
        let l = checked(&refs[1], &dir, NOW).unwrap();
        assert_eq!((l.index, l.size, l.refreshed), (1, 2, false), "{l:?}");
        assert_eq!(l.cosigned_by, [(WITNESS.to_string(), NOW - 60)]);
        // The proof of the third holds the size-3 checkpoint, consistent with size 2.
        let l = checked(&refs[2], &dir, NOW).unwrap();
        assert_eq!((l.index, l.size), (2, 3));
        // An older proof after a newer one: proven consistent from the tiles.
        checked(&refs[0], &dir, NOW).unwrap();
    }

    /// SECURITY: no proof, a proof of another reference (a valid proof of
    /// another entry, CVE-2026-22703 in Cosign), changed bytes, a changed
    /// index or hash: refused.
    #[test]
    fn a_reference_absent_from_the_log_is_refused() {
        let (dir, refs) = setup(2);
        let unlogged = dir.path().join("x0ne-cvm-9.9.9.json");
        std::fs::write(&unlogged, b"{\"reference\": \"targeted\"}").unwrap();
        let err = checked(&unlogged, &dir, NOW).unwrap_err();
        assert!(err.contains("no proof of inclusion"), "{err}");
        std::fs::copy(proof_path(&refs[0]), proof_path(&unlogged)).unwrap();
        let err = checked(&unlogged, &dir, NOW).unwrap_err();
        assert!(err.contains("not shown in the log"), "{err}");
        // The logged file, one byte changed.
        let mut b = std::fs::read(&refs[1]).unwrap();
        b[3] ^= 1;
        std::fs::write(&refs[1], &b).unwrap();
        assert!(checked(&refs[1], &dir, NOW)
            .unwrap_err()
            .contains("not shown in the log"));
    }

    #[test]
    fn a_false_inclusion_proof_is_refused() {
        let (dir, refs) = setup(5);
        let good = std::fs::read_to_string(proof_path(&refs[3])).unwrap();
        for (what, bad) in [
            ("index", good.replacen("index 3", "index 2", 1)),
            ("hash", {
                let lines: Vec<&str> = good.lines().collect();
                good.replacen(lines[2], "47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=", 1)
            }),
            ("short", {
                let lines: Vec<&str> = good.lines().collect();
                good.replacen(&format!("{}\n", lines[3]), "", 1)
            }),
        ] {
            std::fs::write(proof_path(&refs[3]), &bad).unwrap();
            let err = checked(&refs[3], &dir, NOW).unwrap_err();
            assert!(err.contains("not shown in the log"), "{what}: {err}");
        }
    }

    /// SECURITY: a checkpoint without the log's signature, signed by another
    /// key under the log's name, or for another origin: refused.
    #[test]
    fn an_unsigned_or_foreign_checkpoint_is_refused() {
        let (dir, refs) = setup(1);
        let good = std::fs::read_to_string(proof_path(&refs[0])).unwrap();
        let log_line = good
            .lines()
            .find(|l| l.starts_with(&format!("\u{2014} {ORIGIN} ")))
            .unwrap();
        let unsigned = good.replacen(&format!("{log_line}\n"), "", 1);
        std::fs::write(proof_path(&refs[0]), &unsigned).unwrap();
        let err = checked(&refs[0], &dir, NOW).unwrap_err();
        assert!(err.contains("not signed by the pinned log"), "{err}");
        // A rogue log key, same origin, same witness: the impostor's own log.
        let rogue_dir = dir.path().join("rogue");
        let mut rogue = LocalLog::open_as(&rogue_dir, ORIGIN, secret("rogue")).unwrap();
        let bytes = std::fs::read(&refs[0]).unwrap();
        rogue.append(&entry(&bytes)).unwrap();
        let note = rogue.publish().unwrap();
        let note = format!(
            "{note}{}",
            tlog::sign_line(
                &tlog::parse_note(&note).unwrap().text,
                &witness_key(),
                &secret("witness"),
                NOW
            )
        );
        std::fs::write(proof_path(&refs[0]), rogue.proof(0, &note).unwrap()).unwrap();
        let err = checked(&refs[0], &dir, NOW).unwrap_err();
        assert!(err.contains("not signed by the pinned log"), "{err}");
        // The TEST log's key, but another origin.
        let other = Policy {
            origin: "test.invalid/other".into(),
            ..day()
        };
        std::fs::write(proof_path(&refs[0]), &good).unwrap();
        let err = check_file(
            &refs[0],
            &bytes,
            &Anchor::of(other),
            &state(&dir),
            NOW,
            &LogCheck::default(),
        )
        .unwrap_err();
        assert!(err.contains("pinned log"), "{err}");
    }

    /// SECURITY: a checkpoint cosigned by no pinned witness, or only long
    /// ago, with no newer one to be read from the log: refused.
    #[test]
    fn an_uncosigned_or_stale_checkpoint_is_refused_unless_the_log_shows_a_fresh_one() {
        let (dir, refs) = setup(2);
        let good = std::fs::read_to_string(proof_path(&refs[1])).unwrap();
        let witness_line = good
            .lines()
            .find(|l| l.starts_with(&format!("\u{2014} {WITNESS} ")))
            .unwrap();
        let tlog = dir.path().join("tlog");
        let log_only = std::fs::read_to_string(tlog.join("checkpoint"))
            .unwrap()
            .replacen(&format!("{witness_line}\n"), "", 1);
        // Not cosigned, and the log serves no cosigned checkpoint either.
        std::fs::write(
            proof_path(&refs[1]),
            good.replacen(&format!("{witness_line}\n"), "", 1),
        )
        .unwrap();
        std::fs::write(tlog.join("checkpoint"), &log_only).unwrap();
        let err = checked(&refs[1], &dir, NOW).unwrap_err();
        assert!(
            err.contains("cosigned by 0 of the pinned witnesses"),
            "{err}"
        );
        // Cosigned two days ago, the log unreadable.
        std::fs::write(proof_path(&refs[1]), &good).unwrap();
        std::fs::remove_file(tlog.join("checkpoint")).unwrap();
        let later = NOW + 2 * DAY;
        let err = checked(&refs[1], &dir, later).unwrap_err();
        assert!(err.contains("checkpoint stale"), "{err}");
        assert!(err.contains("unreadable"), "{err}");
        // Cosigned in the future beyond the skew: not counted either.
        let err = checked(&refs[1], &dir, NOW - 60 - FUTURE_SKEW_S - 1).unwrap_err();
        assert!(err.contains("stale"), "{err}");
        // The log shows a checkpoint cosigned now: the reference passes on it.
        let log = LocalLog::open(&tlog).unwrap();
        let note = cosign(
            &tlog,
            &DirTiles(tlog.clone()),
            &log.publish().unwrap(),
            &log.log,
            later,
        )
        .unwrap();
        std::fs::write(tlog.join("checkpoint"), note).unwrap();
        let l = checked(&refs[1], &dir, later).unwrap();
        assert!(l.refreshed, "{l:?}");
        assert_eq!(l.cosigned_by, [(WITNESS.to_string(), later)]);
    }

    /// SECURITY: two signed heads that are not a prefix of each other. Same
    /// size, two roots; or a larger head whose log rewrote what this
    /// machine saw: refused, both kept as evidence.
    #[test]
    fn a_forked_log_is_refused_and_both_heads_are_kept() {
        let (dir, refs) = setup(2);
        checked(&refs[1], &dir, NOW).unwrap();
        // The log's key signs another tree of size 2 for a targeted reference.
        let target = dir.path().join("x0ne-cvm-6.6.6.json");
        std::fs::write(&target, b"{\"reference\": \"targeted\"}").unwrap();
        let fork_dir = dir.path().join("fork");
        let mut fork = LocalLog::open(&fork_dir).unwrap();
        fork.append(&entry(&std::fs::read(&refs[0]).unwrap()))
            .unwrap();
        fork.append(&entry(&std::fs::read(&target).unwrap()))
            .unwrap();
        let note = fork.publish().unwrap();
        let note = format!(
            "{note}{}",
            tlog::sign_line(
                &tlog::parse_note(&note).unwrap().text,
                &witness_key(),
                &secret("witness"),
                NOW
            )
        );
        std::fs::write(proof_path(&target), fork.proof(1, &note).unwrap()).unwrap();
        let err = checked(&target, &dir, NOW).unwrap_err();
        assert!(
            err.contains("the log forked: two signed checkpoints of size 2"),
            "{err}"
        );
        let evidence: Vec<_> = std::fs::read_dir(state(&dir).join("tlog"))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.starts_with("fork-"))
            .collect();
        assert_eq!(evidence.len(), 1, "{evidence:?}");
        // A larger forked head (size 3, rewriting index 1), its tiles served.
        fork.append(b"padding").unwrap();
        let note = fork.publish().unwrap();
        let note = format!(
            "{note}{}",
            tlog::sign_line(
                &tlog::parse_note(&note).unwrap().text,
                &witness_key(),
                &secret("witness"),
                NOW
            )
        );
        std::fs::write(proof_path(&target), fork.proof(1, &note).unwrap()).unwrap();
        let tlog_dir = dir.path().join("tlog");
        std::fs::rename(&tlog_dir, dir.path().join("honest")).unwrap();
        std::fs::rename(&fork_dir, &tlog_dir).unwrap();
        let err = checked(&target, &dir, NOW + 1).unwrap_err();
        assert!(
            err.contains(
                "the log forked, or its tiles do not match its signed checkpoints: size 2"
            ),
            "{err}"
        );
        // The TEST witness itself refuses to cosign that fork.
        let honest = dir.path().join("honest");
        let err = cosign(&honest, &DirTiles(tlog_dir.clone()), &note, &log_key(), NOW).unwrap_err();
        assert!(err.contains("witness: refused"), "{err}");
    }

    /// SECURITY: this machine remembers the largest head it verified. Seen
    /// at size 3, a size-4 head that keeps entries 0 and 1 but rewrites
    /// entry 2 is a fork, though it extends the size-2 head seen before it.
    #[test]
    fn a_rewrite_of_what_the_largest_seen_head_holds_is_refused() {
        let (dir, refs) = setup(3);
        checked(&refs[1], &dir, NOW).unwrap();
        checked(&refs[2], &dir, NOW).unwrap();
        let target = dir.path().join("x0ne-cvm-6.6.6.json");
        std::fs::write(&target, b"{\"reference\": \"targeted\"}").unwrap();
        let fork_dir = dir.path().join("fork");
        let mut fork = LocalLog::open(&fork_dir).unwrap();
        for r in &refs[..2] {
            fork.append(&entry(&std::fs::read(r).unwrap())).unwrap();
        }
        fork.append(&entry(&std::fs::read(&target).unwrap()))
            .unwrap();
        fork.append(b"padding").unwrap();
        let note = fork.publish().unwrap();
        let note = format!(
            "{note}{}",
            tlog::sign_line(
                &tlog::parse_note(&note).unwrap().text,
                &witness_key(),
                &secret("witness"),
                NOW
            )
        );
        std::fs::write(proof_path(&target), fork.proof(2, &note).unwrap()).unwrap();
        let tlog_dir = dir.path().join("tlog");
        std::fs::rename(&tlog_dir, dir.path().join("honest")).unwrap();
        std::fs::rename(&fork_dir, &tlog_dir).unwrap();
        let err = checked(&target, &dir, NOW + 1).unwrap_err();
        assert!(
            err.contains(
                "the log forked, or its tiles do not match its signed checkpoints: size 3"
            ),
            "{err}"
        );
    }

    /// SECURITY: a stale proof gives way to the log's current checkpoint only
    /// if that one extends it: a stale fork head that holds this reference at
    /// the same index is refused, on a machine that verified no head before.
    #[test]
    fn a_stale_head_of_a_fork_is_refused_though_the_log_holds_the_reference() {
        let (dir, refs) = setup(4);
        let fork_dir = dir.path().join("fork");
        let mut fork = LocalLog::open(&fork_dir).unwrap();
        for r in &refs[..2] {
            fork.append(&entry(&std::fs::read(r).unwrap())).unwrap();
        }
        fork.append(b"rewritten").unwrap();
        let note = fork.publish().unwrap();
        let note = format!(
            "{note}{}",
            tlog::sign_line(
                &tlog::parse_note(&note).unwrap().text,
                &witness_key(),
                &secret("witness"),
                NOW - 2 * DAY
            )
        );
        std::fs::write(proof_path(&refs[1]), fork.proof(1, &note).unwrap()).unwrap();
        let err = checked(&refs[1], &dir, NOW).unwrap_err();
        assert!(
            err.contains("size 3 root") && err.contains("is not a prefix of size 4 root"),
            "{err}"
        );
    }

    /// SECURITY: a quorum is of distinct witnesses. One witness that cosigns
    /// twice, at two times, must not count twice: the note parser refuses a
    /// second signature line of one key (sumdb/note skips it; neither counts
    /// it), so a quorum of two is not reached with one witness.
    #[test]
    fn a_quorum_counts_each_witness_once() {
        let (dir, refs) = setup(1);
        let second = NoteKey::new(
            "test.invalid/x0ne-engine/witness-2",
            KeyKind::CosignatureV1,
            secret("witness-2").verifying_key().to_bytes(),
        )
        .unwrap();
        let two = Policy {
            witnesses: vec![witness_key(), second.clone()],
            quorum: 2,
            ..day()
        };
        let bytes = std::fs::read(&refs[0]).unwrap();
        let proof = std::fs::read_to_string(proof_path(&refs[0])).unwrap();
        let text = tlog::parse_note(&tlog::parse_tlog_proof(&proof).unwrap().checkpoint)
            .unwrap()
            .text;
        // The first witness again, 30 s later: still one witness of two.
        let twice = format!(
            "{proof}{}",
            tlog::sign_line(&text, &witness_key(), &secret("witness"), NOW - 30)
        );
        std::fs::write(proof_path(&refs[0]), &twice).unwrap();
        let checked_by_two = |dir: &tempfile::TempDir| {
            check_file(
                &refs[0],
                &bytes,
                &Anchor::of(two.clone()),
                &state(dir),
                NOW,
                &LogCheck::default(),
            )
        };
        let err = checked_by_two(&dir).unwrap_err();
        assert!(
            err.contains("two signature lines of test.invalid/x0ne-engine/witness"),
            "{err}"
        );
        // The first witness alone, once: one of two.
        std::fs::write(proof_path(&refs[0]), &proof).unwrap();
        let err = checked_by_two(&dir).unwrap_err();
        assert!(
            err.contains("cosigned by 1 of the pinned witnesses, 2 required"),
            "{err}"
        );
        // The second witness: the quorum, each named once.
        let both = format!(
            "{proof}{}",
            tlog::sign_line(&text, &second, &secret("witness-2"), NOW - 30)
        );
        std::fs::write(proof_path(&refs[0]), &both).unwrap();
        let l = check_file(
            &refs[0],
            &bytes,
            &Anchor::of(two),
            &state(&dir),
            NOW,
            &LogCheck::default(),
        )
        .unwrap();
        assert_eq!(l.cosigned_by.len(), 2, "{l:?}");
        assert_ne!(l.cosigned_by[0].0, l.cosigned_by[1].0, "{l:?}");
    }

    /// [`check_file`] under the TEST log of one day, as `how` reads.
    fn checked_as(
        p: &Path,
        dir: &tempfile::TempDir,
        now: u64,
        how: &LogCheck,
    ) -> Result<Logged, String> {
        let bytes = std::fs::read(p).unwrap();
        check_file(p, &bytes, &Anchor::of(day()), &state(dir), now, how)
    }

    fn proof_at(file: &Path) -> LogCheck {
        LogCheck {
            proof: Some(file.to_path_buf()),
            offline: false,
            since: None,
        }
    }

    /// `--tlog-proof`: the proof named is read, wherever it lies, and only
    /// it: no fall back to the one next to the reference, either way. Every
    /// error names the file read. Without it, the file next to the
    /// reference, as before.
    #[test]
    fn a_proof_named_elsewhere_is_read_there_and_named_in_its_errors() {
        let (dir, refs) = setup(2);
        let beside = proof_path(&refs[1]);
        let elsewhere = dir
            .path()
            .join("proofs")
            .join("x0ne-cvm-0.1.0.json.tlog-proof");
        std::fs::create_dir_all(elsewhere.parent().unwrap()).unwrap();
        std::fs::rename(&beside, &elsewhere).unwrap();
        // Not named: the file next to the reference, absent now.
        let err = checked_as(&refs[1], &dir, NOW, &LogCheck::default()).unwrap_err();
        assert!(
            err.contains("no proof of inclusion") && err.contains(&beside.display().to_string()),
            "{err}"
        );
        // Named: read there, and the reference passes on it.
        let l = checked_as(&refs[1], &dir, NOW, &proof_at(&elsewhere)).unwrap();
        assert_eq!((l.index, l.size, l.refreshed), (1, 2, false), "{l:?}");
        // Named and absent: refused, naming it, not the file beside.
        std::fs::copy(&elsewhere, &beside).unwrap();
        let missing = dir.path().join("proofs").join("absent.tlog-proof");
        let err = checked_as(&refs[1], &dir, NOW, &proof_at(&missing)).unwrap_err();
        assert!(
            err.contains("no proof of inclusion") && err.contains(&missing.display().to_string()),
            "{err}"
        );
        assert!(!err.contains(&beside.display().to_string()), "{err}");
        // Named, the proof of another reference, a valid one beside: the
        // file named is judged, and refused.
        let err = checked_as(&refs[1], &dir, NOW, &proof_at(&proof_path(&refs[0]))).unwrap_err();
        assert!(
            err.contains("not shown in the log")
                && err.contains(&proof_path(&refs[0]).display().to_string()),
            "{err}"
        );
        // The default reads the file next to the reference, as before.
        let l = checked_as(&refs[1], &dir, NOW, &LogCheck::default()).unwrap();
        assert_eq!((l.index, l.size), (1, 2), "{l:?}");
    }

    /// SECURITY: a symbolic link named as the proof is refused, as one next
    /// to the reference is (`fsread::open_regular`, O_NOFOLLOW): the file
    /// read is the file named, never where a link points.
    #[cfg(unix)]
    #[test]
    fn a_link_named_as_the_proof_is_refused() {
        let (dir, refs) = setup(1);
        let real = dir.path().join("real.tlog-proof");
        std::fs::rename(proof_path(&refs[0]), &real).unwrap();
        let link = dir.path().join("link.tlog-proof");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let err = checked_as(&refs[0], &dir, NOW, &proof_at(&link)).unwrap_err();
        assert!(
            err.contains(&link.display().to_string()) && err.contains("not a regular file"),
            "{err}"
        );
        // Next to the reference, a link is refused the same way.
        std::os::unix::fs::symlink(&real, proof_path(&refs[0])).unwrap();
        let err = checked_as(&refs[0], &dir, NOW, &LogCheck::default()).unwrap_err();
        assert!(err.contains("not a regular file"), "{err}");
        // The file it points to, named itself, passes.
        checked_as(&refs[0], &dir, NOW, &proof_at(&real)).unwrap();
    }

    /// `offline`: nothing of the log is read. A stale proof the log's
    /// current checkpoint would refresh, and a checkpoint of another size
    /// than the last one verified, which the log's tiles would show
    /// consistent, are refused, saying the log was not read; the relay's
    /// own check admits both.
    #[test]
    fn offline_reads_nothing_of_the_log() {
        let (dir, refs) = setup(2);
        let offline = LogCheck {
            proof: None,
            offline: true,
            since: None,
        };
        let later = NOW + 2 * DAY;
        let tlog = dir.path().join("tlog");
        let log = LocalLog::open(&tlog).unwrap();
        let note = cosign(
            &tlog,
            &DirTiles(tlog.clone()),
            &log.publish().unwrap(),
            &log.log,
            later,
        )
        .unwrap();
        std::fs::write(tlog.join("checkpoint"), note).unwrap();
        let err = checked_as(&refs[1], &dir, later, &offline).unwrap_err();
        assert!(
            err.contains("checkpoint stale") && err.contains(OFFLINE),
            "{err}"
        );
        assert!(
            !state(&dir).join("tlog").exists(),
            "nothing verified, nothing kept"
        );
        let l = checked_as(&refs[1], &dir, later, &LogCheck::default()).unwrap();
        assert!(l.refreshed, "{l:?}");
        // Fresh, but of size 1 where size 2 was verified: compared from the
        // tiles by the relay, refused offline.
        let (dir, refs) = setup(2);
        checked_as(&refs[1], &dir, NOW, &offline).unwrap();
        let err = checked_as(&refs[0], &dir, NOW, &offline).unwrap_err();
        assert!(
            err.contains("cannot be compared with the last one verified here")
                && err.contains(OFFLINE),
            "{err}"
        );
        checked_as(&refs[0], &dir, NOW, &LogCheck::default()).unwrap();
    }

    /// The date a proof stops being accepted alone: the `quorum`-th newest
    /// cosignature of its checkpoint plus the maximum age. Accepted through
    /// that second, refused from the next one, the log not read.
    #[test]
    fn the_proof_expires_with_the_oldest_cosignature_of_its_quorum() {
        let offline = LogCheck {
            proof: None,
            offline: true,
            since: None,
        };
        // One witness, cosigned at NOW - 60, one day.
        let (dir, refs) = setup(1);
        let l = checked_as(&refs[0], &dir, NOW, &offline).unwrap();
        let expires = NOW - 60 + DAY;
        assert_eq!(l.expires_at, expires, "{l:?}");
        let l = checked_as(&refs[0], &dir, expires, &offline).unwrap();
        assert_eq!(l.expires_at, expires, "{l:?}");
        let err = checked_as(&refs[0], &dir, expires + 1, &offline).unwrap_err();
        assert!(err.contains("checkpoint stale"), "{err}");
        // The same date from the check of the proof alone (x0ne-sdk).
        let bytes = std::fs::read(&refs[0]).unwrap();
        let proof = std::fs::read_to_string(proof_path(&refs[0])).unwrap();
        let l = check_offline(&bytes, &proof, &day(), NOW).unwrap();
        assert_eq!(l.expires_at, expires, "{l:?}");
        // Two witnesses, at NOW - 60 and NOW - 30: a quorum of two lasts as
        // long as the older, a quorum of one as long as the newer.
        let second = NoteKey::new(
            "test.invalid/x0ne-engine/witness-2",
            KeyKind::CosignatureV1,
            secret("witness-2").verifying_key().to_bytes(),
        )
        .unwrap();
        let text = tlog::parse_note(&tlog::parse_tlog_proof(&proof).unwrap().checkpoint)
            .unwrap()
            .text;
        let both = format!(
            "{proof}{}",
            tlog::sign_line(&text, &second, &secret("witness-2"), NOW - 30)
        );
        std::fs::write(proof_path(&refs[0]), &both).unwrap();
        let of = |quorum| Policy {
            witnesses: vec![witness_key(), second.clone()],
            quorum,
            ..day()
        };
        let state_of = tempfile::tempdir().unwrap();
        let at = |quorum, now| {
            check_file(
                &refs[0],
                &bytes,
                &Anchor::of(of(quorum)),
                state_of.path(),
                now,
                &offline,
            )
        };
        assert_eq!(at(2, NOW).unwrap().expires_at, expires);
        let newer = NOW - 30 + DAY;
        assert_eq!(at(1, NOW).unwrap().expires_at, newer);
        assert_eq!(at(1, newer).unwrap().expires_at, newer);
        assert!(at(1, newer + 1).unwrap_err().contains("checkpoint stale"));
        assert!(at(2, expires + 1).unwrap_err().contains("checkpoint stale"));
        // A cosignature dated beyond the skew is not counted toward the date.
        let ahead = [("w".to_string(), NOW + FUTURE_SKEW_S + 1)];
        assert_eq!(day().expires_at(&ahead, NOW), None);
        let near = [("w".to_string(), NOW + FUTURE_SKEW_S)];
        assert_eq!(
            day().expires_at(&near, NOW),
            Some(NOW + FUTURE_SKEW_S + DAY)
        );
    }

    /// `Logged::fresh_at`, which every keeper of an admitted reference asks
    /// at each use: Ok up to `expires_at`, that second included, refused
    /// from the next, the date named in UTC with the remedy. On a TEST proof
    /// under a one-day policy it agrees, second by second around the date,
    /// with a new admission of the same proof (`check_offline`). A failure
    /// is a kept reference that outlives what a new admission accepts, or
    /// one refused a second early.
    #[test]
    fn a_kept_proof_is_fresh_to_its_expiry_included_as_a_new_admission_is() {
        let logged = |expires_at| Logged {
            origin: ORIGIN.into(),
            index: 0,
            size: 1,
            root_hex: "00".repeat(32),
            cosigned_by: vec![],
            refreshed: false,
            expires_at,
        };
        let l = logged(NOW);
        assert_eq!(l.fresh_at(NOW - 1), Ok(()));
        assert_eq!(l.fresh_at(NOW), Ok(()));
        let e = l.fresh_at(NOW + 1).unwrap_err();
        assert!(
            e.contains("log proof expired at 1792627200 (2026-10-22T00:00:00Z), 1 s before now")
                && e.contains("admit the reference again, with a fresh checkpoint"),
            "{e}"
        );
        assert!(l.fresh_at(u64::MAX).unwrap_err().contains("s before now"));
        assert_eq!(logged(u64::MAX).fresh_at(u64::MAX), Ok(()));
        let reference = br#"{"schema":"TEST reference of fresh_at"}"#;
        let proof = proof_of_one(reference, NOW);
        let admitted = check_offline(reference, &proof, &day(), NOW).unwrap();
        assert_eq!(admitted.expires_at, NOW + DAY);
        for at in [
            NOW + 1,
            NOW + DAY - 1,
            NOW + DAY,
            NOW + DAY + 1,
            NOW + 2 * DAY,
        ] {
            assert_eq!(
                admitted.fresh_at(at).is_ok(),
                check_offline(reference, &proof, &day(), at).is_ok(),
                "at NOW + {}",
                at - NOW
            );
        }
        assert!(admitted.fresh_at(NOW + DAY).is_ok());
        assert!(admitted.fresh_at(NOW + DAY + 1).is_err());
    }

    /// SECURITY: an admission ends where the cosignatures it
    /// counted no longer make its quorum, and a verdict built on it ends
    /// there too: the `quorum`-th newest counted cosignature plus the
    /// maximum age, plus one. Replayed at that second the proof is refused,
    /// a second before it is admitted.
    #[test]
    fn an_admission_ends_where_the_cosignatures_it_counted_no_longer_make_its_quorum() {
        let reference = b"{\"reference\": 1662}";
        let mut log = MemoryLog::new();
        log.append(reference);
        let proof = log.proof(0, NOW - 1000);
        let second = NoteKey::new(
            "test.invalid/x0ne-engine/witness-2",
            KeyKind::CosignatureV1,
            secret("witness-2").verifying_key().to_bytes(),
        )
        .unwrap();
        let text = tlog::parse_note(&tlog::parse_tlog_proof(&proof).unwrap().checkpoint)
            .unwrap()
            .text;
        let both = format!(
            "{proof}{}",
            tlog::sign_line(&text, &second, &secret("witness-2"), NOW - 800)
        );
        let of = |quorum| Policy {
            witnesses: vec![witness_key(), second.clone()],
            quorum,
            max_age_s: 1100,
            ..policy()
        };
        let at = |quorum, now| check_offline(reference, &both, &of(quorum), now);
        // Quorum 2: the older cosignature, NOW - 1000 + 1100, plus one.
        let two = at(2, NOW).unwrap();
        assert_eq!(two.admitted_until_unix(), NOW + 101, "{two:?}");
        assert_eq!(at(2, NOW + 100).unwrap().admitted_until_unix(), NOW + 101);
        assert!(at(2, NOW + 101).unwrap_err().contains("checkpoint stale"));
        // Quorum 1: the newer one, NOW - 800 + 1100, plus one.
        let one = at(1, NOW).unwrap();
        assert_eq!(one.admitted_until_unix(), NOW + 301, "{one:?}");
        at(1, NOW + 300).unwrap();
        assert!(at(1, NOW + 301).unwrap_err().contains("checkpoint stale"));
        // At the last second u64 holds, no addition wraps.
        let last = Logged {
            expires_at: u64::MAX,
            ..two
        };
        assert_eq!(last.admitted_until_unix(), u64::MAX);
    }

    /// A proof the log refreshed is dated by the checkpoint admitted, the
    /// log's current one: the date of what was accepted, never of a
    /// checkpoint that was not.
    #[test]
    fn a_refreshed_proof_is_dated_by_the_checkpoint_admitted() {
        let (dir, refs) = setup(1);
        let later = NOW + 2 * DAY;
        let tlog = dir.path().join("tlog");
        let log = LocalLog::open(&tlog).unwrap();
        let note = cosign(
            &tlog,
            &DirTiles(tlog.clone()),
            &log.publish().unwrap(),
            &log.log,
            later,
        )
        .unwrap();
        std::fs::write(tlog.join("checkpoint"), note).unwrap();
        let l = checked_as(&refs[0], &dir, later, &LogCheck::default()).unwrap();
        assert!(l.refreshed, "{l:?}");
        assert_eq!(l.expires_at, later + DAY, "{l:?}");
    }

    /// A quorum of two whose second
    /// cosignature is dated past the skew (NOW + 301) is not fresh, the log's
    /// current checkpoint admits the reference, and the date printed was 0.
    /// It is the admitted checkpoint's.
    #[test]
    fn a_cosignature_past_the_skew_leaves_the_admitted_date() {
        let (dir, refs) = setup(1);
        let second = NoteKey::new(
            "test.invalid/x0ne-engine/witness-2",
            KeyKind::CosignatureV1,
            secret("witness-2").verifying_key().to_bytes(),
        )
        .unwrap();
        let two = Policy {
            witnesses: vec![witness_key(), second.clone()],
            quorum: 2,
            ..day()
        };
        let proof = std::fs::read_to_string(proof_path(&refs[0])).unwrap();
        let text = tlog::parse_note(&tlog::parse_tlog_proof(&proof).unwrap().checkpoint)
            .unwrap()
            .text;
        let ahead = NOW + FUTURE_SKEW_S + 1;
        std::fs::write(
            proof_path(&refs[0]),
            format!(
                "{proof}{}",
                tlog::sign_line(&text, &second, &secret("witness-2"), ahead)
            ),
        )
        .unwrap();
        // The log's current checkpoint, the same, cosigned by both within the age.
        let tlog_dir = dir.path().join("tlog");
        let log = LocalLog::open(&tlog_dir).unwrap();
        let note = cosign(
            &tlog_dir,
            &DirTiles(tlog_dir.clone()),
            &log.publish().unwrap(),
            &log.log,
            NOW - 30,
        )
        .unwrap();
        let note = format!(
            "{note}{}",
            tlog::sign_line(&text, &second, &secret("witness-2"), NOW - 20)
        );
        std::fs::write(tlog_dir.join("checkpoint"), note).unwrap();
        let bytes = std::fs::read(&refs[0]).unwrap();
        let l = check_file(
            &refs[0],
            &bytes,
            &Anchor::of(two),
            &state(&dir),
            NOW,
            &LogCheck::default(),
        )
        .unwrap();
        assert!(l.refreshed, "{l:?}");
        assert_eq!(l.expires_at, NOW - 30 + DAY, "{l:?}");
    }

    /// A checkpoint of `root`'s TEST log of `size`, `<root>/note-<size>`,
    /// against the state under `<root>/state`, as a session checks it.
    fn record(root: &Path, size: u64, tiles: &dyn TileSource) -> Result<(), String> {
        record_waiting(root, size, tiles, STATE_WAIT)
    }

    /// [`record`], the state waited for `wait` at most.
    fn record_waiting(
        root: &Path,
        size: u64,
        tiles: &dyn TileSource,
        wait: Duration,
    ) -> Result<(), String> {
        let note = std::fs::read_to_string(root.join(format!("note-{size}"))).unwrap();
        let (cp, _) = policy().open(&note).unwrap();
        let state = StateDir::open(&root.join("state"), wait).map_err(|e| e.to_string())?;
        consistent_with_last_seen(&policy(), &cp, &note, tiles, &state, NOW)
            .map_err(|e| e.to_string())
    }

    /// `root`'s TEST log in `<root>/log`, and its checkpoint at each of
    /// `sizes` cosigned at NOW - 60 in `<root>/note-<size>`. The log's path.
    fn notes(root: &Path, sizes: &[u64]) -> PathBuf {
        let log_dir = root.join("log");
        let mut log = LocalLog::open(&log_dir).unwrap();
        for &size in sizes {
            while log.size() < size {
                log.append(format!("entry {}", log.size()).as_bytes())
                    .unwrap();
            }
            let note = log.publish().unwrap();
            let note = cosign(
                &log_dir,
                &DirTiles(log_dir.clone()),
                &note,
                &log.log,
                NOW - 60,
            )
            .unwrap();
            std::fs::write(root.join(format!("note-{size}")), note).unwrap();
        }
        log_dir
    }

    /// The log's tiles, the first of them given only once `<dir>/newer-done`
    /// exists or after two seconds: the state was read before it.
    struct Pausing<'a>(DirTiles, &'a Path, std::cell::Cell<bool>);

    impl TileSource for Pausing<'_> {
        fn checkpoint(&self) -> Result<String, String> {
            self.0.checkpoint()
        }

        fn read(&self, path: &str) -> Result<Vec<u8>, String> {
            if !self.2.replace(true) {
                std::fs::write(self.1.join("stale-reading"), "").unwrap();
                let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
                while !self.1.join("newer-done").exists() && std::time::Instant::now() < until {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
            self.0.read(path)
        }
    }

    /// SECURITY: the state never goes back.
    /// A gateway runs a relay per session and its probe beside them, each a
    /// process that updates the same state. Here the state is at 10; a first
    /// child checks 20 and, having read the state, waits on its first tile;
    /// a second checks 30 meanwhile. Read, check and write unlocked, the
    /// second wrote 30 and the first then 20 over it, read at 10: the state
    /// went back, and a fork after 20 would be compared with 20 alone. The
    /// log is read unlocked, the state read
    /// again under the lock: the first finds 30 there, compares 20 with it
    /// from the tiles, and leaves 30.
    #[test]
    fn a_stale_read_never_takes_the_state_back() {
        const STAGE: &str = "X0NE_TLOG_STATE_RACE";
        const DIR: &str = "X0NE_TLOG_STATE_RACE_DIR";
        if let Ok(stage) = std::env::var(STAGE) {
            let dir = PathBuf::from(std::env::var(DIR).unwrap());
            let tiles = DirTiles(dir.join("log"));
            match stage.as_str() {
                "stale" => {
                    record(&dir, 20, &Pausing(tiles, &dir, std::cell::Cell::new(false))).unwrap();
                    eprintln!("child: recorded 20");
                }
                "newer" => {
                    record(&dir, 30, &tiles).unwrap();
                    std::fs::write(dir.join("newer-done"), "").unwrap();
                    eprintln!("child: recorded 30");
                }
                other => panic!("{other}"),
            }
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let log_dir = notes(dir.path(), &[10, 20, 30]);
        record(dir.path(), 10, &DirTiles(log_dir.clone())).unwrap();
        let child = |stage: &str| {
            std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "transparency::tests::a_stale_read_never_takes_the_state_back",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(STAGE, stage)
                .env(DIR, dir.path())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap()
        };
        let mut stale = child("stale");
        let until = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !dir.path().join("stale-reading").exists() {
            if let Some(status) = stale.try_wait().unwrap() {
                panic!("the first child ended ({status}) before it read a tile");
            }
            assert!(std::time::Instant::now() < until, "no tile read");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let newer = child("newer");
        for (out, said) in [
            (stale.wait_with_output().unwrap(), "child: recorded 20"),
            (newer.wait_with_output().unwrap(), "child: recorded 30"),
        ] {
            let journal = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(out.status.success() && journal.contains(said), "{journal}");
        }
        let kept = std::fs::read_to_string(state_file(&dir.path().join("state"), ORIGIN)).unwrap();
        assert_eq!(policy().open(&kept).unwrap().0.size, 30, "{kept}");
    }

    /// SECURITY: each write of the state goes
    /// through a temporary file of its own, created anew (O_EXCL, never
    /// through a link, 0600), synced, then renamed. A fixed `<state>.tmp`
    /// was shared by every process: here a link planted there received the
    /// note and became the state. A write that fails leaves no temporary.
    #[cfg(unix)]
    #[test]
    fn the_state_is_written_through_a_temporary_file_of_its_own() {
        use std::os::unix::fs::PermissionsExt as _;
        let (dir, refs) = setup(1);
        let file = state_file(&state(&dir), ORIGIN);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        let victim = dir.path().join("victim");
        std::fs::write(&victim, "untouched").unwrap();
        std::os::unix::fs::symlink(&victim, file.with_extension("tmp")).unwrap();
        checked(&refs[0], &dir, NOW).unwrap();
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "untouched");
        let m = std::fs::symlink_metadata(&file).unwrap();
        assert!(m.file_type().is_file(), "{m:?}");
        assert_eq!(m.permissions().mode() & 0o777, 0o600);
        // A write that fails (a directory where the state goes) leaves none
        // of its temporaries, `.<name>.<pid>.<n>.tmp`.
        let st = StateDir::open(&state(&dir), STATE_WAIT).unwrap();
        std::fs::create_dir_all(st.file("busy").join("inside")).unwrap();
        assert!(st.write_atomic("busy", b"x").is_err());
        let left: Vec<_> = std::fs::read_dir(&st.path)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with('.') && Path::new(n).extension().is_some_and(|e| e == "tmp"))
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }

    const HOLD: &str = "X0NE_TLOG_STATE_HOLD";

    /// In a child of this test binary started by [`holder`]: takes the lock
    /// `X0NE_TLOG_STATE_HOLD` names (`<lock>|<marker>|<ms>`), writes the
    /// marker once it holds it, and keeps it `ms` milliseconds. False in the
    /// test itself.
    fn holding() -> bool {
        let Ok(what) = std::env::var(HOLD) else {
            return false;
        };
        let parts: Vec<&str> = what.split('|').collect();
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(parts[0])
            .unwrap();
        f.lock().unwrap();
        std::fs::write(parts[1], "").unwrap();
        std::thread::sleep(Duration::from_millis(parts[2].parse().unwrap()));
        true
    }

    /// A child of this test binary, running `test` alone, that holds `lock`
    /// for `ms` milliseconds; returned once it holds it.
    fn holder(test: &str, lock: &Path, marker: &Path, ms: u64) -> std::process::Child {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture", "--test-threads=1"])
            .env(
                HOLD,
                format!("{}|{}|{ms}", lock.display(), marker.display()),
            )
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let until = std::time::Instant::now() + Duration::from_secs(60);
        while !marker.exists() {
            if let Some(status) = child.try_wait().unwrap() {
                panic!(
                    "the holder ended ({status}) before it held {}",
                    lock.display()
                );
            }
            assert!(std::time::Instant::now() < until, "the lock was never held");
            std::thread::sleep(Duration::from_millis(10));
        }
        child
    }

    /// SECURITY: a check waits for the state
    /// of the log a bounded time. Another process holds its lock and never
    /// lets it go: the check is refused, "tlog state busy", naming the lock,
    /// once its wait is over, and the state is left as it was. The relay
    /// waits [`STATE_WAIT`], 30 s; this test 1 s.
    #[test]
    fn a_check_waits_for_the_state_no_longer_than_its_deadline() {
        if holding() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let log = notes(dir.path(), &[10, 20]);
        record(dir.path(), 10, &DirTiles(log.clone())).unwrap();
        let file = state_file(&dir.path().join("state"), ORIGIN);
        let lock = file.with_extension("lock");
        let mut held = holder(
            "transparency::tests::a_check_waits_for_the_state_no_longer_than_its_deadline",
            &lock,
            &dir.path().join("held"),
            20_000,
        );
        let start = std::time::Instant::now();
        let r = record_waiting(dir.path(), 20, &DirTiles(log), Duration::from_secs(1));
        let took = start.elapsed();
        let _ = held.kill();
        let _ = held.wait();
        let err = r.unwrap_err();
        assert!(
            err.contains("tlog state busy") && err.contains(&lock.display().to_string()),
            "{err}"
        );
        assert!(
            took >= Duration::from_secs(1) && took < Duration::from_secs(10),
            "{took:?}"
        );
        let kept = std::fs::read_to_string(&file).unwrap();
        assert_eq!(policy().open(&kept).unwrap().0.size, 10, "{kept}");
    }

    /// SECURITY: the checkpoint admitted is
    /// fresh again last, once the state is kept.
    /// A proof accepted through `exp`, checked at `exp`, waits some three
    /// seconds for the state another process holds: it has expired meanwhile,
    /// and is refused as stale, as a check begun then refuses it.
    #[test]
    fn a_proof_that_expires_while_the_state_is_held_is_refused() {
        if holding() {
            return;
        }
        let (dir, refs) = setup(1);
        let exp = NOW - 60 + DAY;
        checked(&refs[0], &dir, exp).unwrap();
        let lock = state_file(&state(&dir), ORIGIN).with_extension("lock");
        let mut held = holder(
            "transparency::tests::a_proof_that_expires_while_the_state_is_held_is_refused",
            &lock,
            &dir.path().join("held"),
            3000,
        );
        let r = checked(&refs[0], &dir, exp);
        let _ = held.wait();
        let err = r.unwrap_err();
        assert!(
            err.contains("checkpoint stale") && err.contains("once the state of the log was kept"),
            "{err}"
        );
    }

    /// The log's tiles, every path read noted; at the first read, another
    /// check moves the state to `<root>/note-30`, in a thread given 10 s:
    /// the state is not held while the log is read.
    struct Moving<'a>(DirTiles, &'a Path, std::cell::RefCell<Vec<String>>);

    impl TileSource for Moving<'_> {
        fn checkpoint(&self) -> Result<String, String> {
            self.0.checkpoint()
        }

        fn read(&self, path: &str) -> Result<Vec<u8>, String> {
            let first = self.2.borrow().is_empty();
            self.2.borrow_mut().push(path.to_string());
            if first {
                let root = self.1.to_path_buf();
                let (tx, rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let _ = tx.send(record(&root, 30, &DirTiles(root.join("log"))));
                });
                rx.recv_timeout(Duration::from_secs(10))
                    .expect("the state was held while the log was read")
                    .unwrap();
            }
            self.0.read(path)
        }
    }

    /// SECURITY: the log is read with the
    /// state unlocked, and the state read again under the lock. The state is
    /// at 10; a check of 20 reads the tiles that compare 10 and 20, and
    /// meanwhile another check moves the state to 30. Under the lock the
    /// first finds 30, which its tiles do not compare: it reads the log again
    /// (a tree of 30), compares 20 with 30, and passes. The state stays at 30.
    #[test]
    fn a_state_moved_while_the_log_is_read_is_compared_again() {
        let dir = tempfile::tempdir().unwrap();
        let log = notes(dir.path(), &[10, 20, 30]);
        record(dir.path(), 10, &DirTiles(log.clone())).unwrap();
        let moving = Moving(DirTiles(log), dir.path(), std::cell::RefCell::default());
        record(dir.path(), 20, &moving).unwrap();
        let reads = moving.2.into_inner();
        assert!(reads.iter().any(|p| p.ends_with("/30")), "{reads:?}");
        let kept = std::fs::read_to_string(state_file(&dir.path().join("state"), ORIGIN)).unwrap();
        assert_eq!(policy().open(&kept).unwrap().0.size, 30, "{kept}");
    }

    /// SECURITY: the state directory and its
    /// `tlog/` are this user's alone. Writable by a group with another
    /// member or by others, a link, or another user's (as root only, where
    /// it can be made): refused, "tlog state refused", naming the directory,
    /// and nothing written in it.
    #[cfg(unix)]
    #[test]
    fn a_state_directory_not_this_users_alone_is_refused_untouched() {
        let refused = |err: &str, what: &str| {
            assert!(
                err.contains("tlog state refused") && err.contains(what),
                "{what}: {err}"
            );
        };
        // The state directory, writable by its group, which has another member.
        let (dir, refs) = setup(1);
        let st = state(&dir);
        std::fs::create_dir(&st).unwrap();
        set_mode(&st, 0o770);
        let err =
            with_accounts(Team(vec!["mallory"]), || checked(&refs[0], &dir, NOW)).unwrap_err();
        refused(
            &err,
            &format!(
                "{}: writable by its group (mode 770), and its group team",
                st.display()
            ),
        );
        refused(&err, "has another member: mallory");
        assert!(listed(&st).is_empty(), "{:?}", listed(&st));
        // Its tlog/, writable by others.
        set_mode(&st, 0o700);
        std::fs::create_dir(st.join("tlog")).unwrap();
        set_mode(&st.join("tlog"), 0o703);
        let err = checked(&refs[0], &dir, NOW).unwrap_err();
        refused(
            &err,
            &format!(
                "{}: writable by others (mode 703)",
                st.join("tlog").display()
            ),
        );
        assert!(listed(&st.join("tlog")).is_empty());
        // A link to a directory of this user's own.
        let (dir, refs) = setup(1);
        let real = dir.path().join("real-state");
        std::fs::create_dir(&real).unwrap();
        set_mode(&real, 0o700);
        std::os::unix::fs::symlink(&real, state(&dir)).unwrap();
        let err = checked(&refs[0], &dir, NOW).unwrap_err();
        refused(
            &err,
            &format!("{} is a symbolic link", state(&dir).display()),
        );
        assert!(listed(&real).is_empty(), "{:?}", listed(&real));
        // Another user's.
        let (dir, refs) = setup(1);
        let st = state(&dir);
        std::fs::create_dir(&st).unwrap();
        set_mode(&st, 0o700);
        if given_away(&st) {
            let err = checked(&refs[0], &dir, NOW).unwrap_err();
            refused(&err, &format!("{}: owned by uid 65534", st.display()));
            assert!(listed(&st).is_empty(), "{:?}", listed(&st));
        }
    }

    /// SECURITY: the state and its lock are
    /// never made safe here, since a chmod does not take back a descriptor
    /// another user opened before. A state readable by others passes (it
    /// holds nothing secret) and is left so; one others, or a group with
    /// another member, can write, and a lock open to its group or to others
    /// at all, its group this user's alone included, are refused (109),
    /// saying what to do, and left as found. The state is said to be kept,
    /// replaced by a copy no one else can write, and never to be removed: it
    /// holds the last checkpoint verified, what a fork is caught against. A
    /// lock of another user's (as root only, where it can be made) is
    /// refused.
    #[cfg(unix)]
    #[test]
    fn a_state_or_lock_others_could_write_or_hold_is_refused() {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let (dir, refs) = setup(1);
        checked(&refs[0], &dir, NOW).unwrap();
        let file = state_file(&state(&dir), ORIGIN);
        let lock = file.with_extension("lock");
        set_mode(&file, 0o644);
        checked(&refs[0], &dir, NOW).unwrap();
        assert_eq!(mode(&file), 0o644);
        let kept = std::fs::read(&file).unwrap();
        for (path, m, says, members) in [
            (&file, 0o664, COPY, vec!["mallory"]),
            (&file, 0o646, "move it, never delete it", vec![]),
            (&lock, 0o644, "remove it", vec![]),
            (&lock, 0o640, "remove it", vec![]),
            (&lock, 0o660, "remove it", vec![]),
        ] {
            set_mode(path, m);
            let err = with_accounts(Team(members), || checked(&refs[0], &dir, NOW)).unwrap_err();
            assert!(
                err.contains("tlog state refused")
                    && err.contains(&format!("{}: mode {m:o}", path.display()))
                    && err.contains(says),
                "{m:o}: {err}"
            );
            assert!(*path != file || !err.contains("remove"), "{m:o}: {err}");
            assert_eq!(mode(path), m, "left as found");
            assert_eq!(std::fs::read(&file).unwrap(), kept);
            set_mode(path, if *path == file { 0o644 } else { 0o600 });
        }
        checked(&refs[0], &dir, NOW).unwrap();
        if given_away(&lock) {
            let err = checked(&refs[0], &dir, NOW).unwrap_err();
            assert!(
                err.contains("tlog state refused")
                    && err.contains(&format!("{}: owned by uid 65534", lock.display())),
                "{err}"
            );
        }
    }

    /// SECURITY: the state as a umask of 002 leaves it under Debian's and
    /// Ubuntu's defaults, where each user has a group of their own: a
    /// directory above the state directory, the state directory and `tlog/`
    /// in 0775, the state in 0664, made by an older relay. Their group has
    /// one member, this user, by primary group: no one else can write them,
    /// and they pass, left as found (as Debian's OpenSSH accepts
    /// `~/.ssh/config` so). The same group with another member: each is
    /// refused (109) in turn, from `/` down, naming the member, and the
    /// state is kept. Writable by others: refused whatever the group. The
    /// lock is open to no group at all, as this code makes it (0600).
    #[cfg(unix)]
    #[test]
    fn what_a_group_of_this_user_alone_can_write_passes() {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o7777;
        let (dir, refs) = setup(1);
        let bytes = std::fs::read(&refs[0]).unwrap();
        let local = dir.path().join("local");
        let st = local.join("state");
        let at = |members: Vec<&'static str>| {
            with_accounts(Team(members), || {
                check_file(
                    &refs[0],
                    &bytes,
                    &Anchor::of(day()),
                    &st,
                    NOW,
                    &LogCheck::default(),
                )
            })
        };
        at(vec![]).unwrap();
        let tlog = st.join("tlog");
        let file = state_file(&st, ORIGIN);
        let lock = file.with_extension("lock");
        let shared = [
            (&local, 0o775),
            (&st, 0o775),
            (&tlog, 0o775),
            (&file, 0o664),
        ];
        for (p, m) in shared {
            set_mode(p, m);
        }
        let kept = std::fs::read(&file).unwrap();
        at(vec![]).unwrap();
        at(vec![]).unwrap();
        for (p, m) in shared {
            assert_eq!(mode(p), m, "{}: left as found", p.display());
        }
        assert_eq!(std::fs::read(&file).unwrap(), kept);
        // Another member: refused from the top down, the member named.
        for (p, m) in shared {
            let err = at(vec!["mallory"]).unwrap_err();
            let said = if p == &file {
                format!(
                    "{}: mode {m:o}: writable by its group, and its group team",
                    p.display()
                )
            } else {
                format!(
                    "{}: writable by its group (mode {m:o}), and its group team",
                    p.display()
                )
            };
            assert!(
                err.contains("tlog state refused")
                    && err.contains(&said)
                    && err.contains("has another member: mallory"),
                "{said}: {err}"
            );
            assert_eq!(std::fs::read(&file).unwrap(), kept);
            set_mode(p, if p == &file { 0o644 } else { 0o755 });
        }
        at(vec!["mallory"]).unwrap();
        // Writable by others: refused, the group this user's alone or not.
        for (p, m) in [
            (&local, 0o777),
            (&st, 0o777),
            (&tlog, 0o757),
            (&file, 0o666),
        ] {
            set_mode(p, m);
            let err = at(vec![]).unwrap_err();
            let said = if p == &file {
                format!("{}: mode {m:o}: writable by others", p.display())
            } else {
                format!("{}: writable by others (mode {m:o})", p.display())
            };
            assert!(
                err.contains("tlog state refused") && err.contains(&said),
                "{said}: {err}"
            );
            set_mode(p, if p == &file { 0o664 } else { 0o775 });
        }
        at(vec![]).unwrap();
        // The lock: open to its group, this user's alone, refused.
        set_mode(&lock, 0o660);
        let err = at(vec![]).unwrap_err();
        assert!(
            err.contains(&format!("{}: mode 660", lock.display())) && err.contains("remove it"),
            "{err}"
        );
        assert_eq!(std::fs::read(&file).unwrap(), kept);
    }

    /// SECURITY: the group bits of a mode are an access ACL's mask when it
    /// has one, and the mask also bounds the users and groups it names
    /// (acl(5)): a directory of this user's group alone, 0775 through
    /// `setfacl -m u:65534:rwx`, lets uid 65534 rename what is in it. A
    /// directory above the state directory, the state directory, `tlog/` and
    /// the state, their group this user's alone, each with such an ACL in
    /// turn: refused (109) from the top down, the entry named, the state
    /// kept. An ACL of the base entries alone, no ACL, or a file system that
    /// keeps none passes; an ACL that cannot be read is refused, its error
    /// said. Group write is the only bit read through the mask: 0755 with
    /// the same ACL's mask r-x passes.
    #[cfg(unix)]
    #[test]
    fn a_group_writable_state_whose_acl_names_another_user_is_refused() {
        use crate::private_group::{acl_base, acl_naming};
        let (dir, refs) = setup(1);
        let bytes = std::fs::read(&refs[0]).unwrap();
        let local = dir.path().join("local");
        let st = local.join("state");
        let at = || {
            check_file(
                &refs[0],
                &bytes,
                &Anchor::of(day()),
                &st,
                NOW,
                &LogCheck::default(),
            )
        };
        with_accounts(Team(vec![]), at).unwrap();
        let tlog = st.join("tlog");
        let file = state_file(&st, ORIGIN);
        let shared = [
            (local.clone(), 0o775),
            (st.clone(), 0o775),
            (tlog.clone(), 0o775),
            (file.clone(), 0o664),
        ];
        for (p, m) in &shared {
            set_mode(p, *m);
        }
        let kept = std::fs::read(&file).unwrap();
        let id = |p: &Path| {
            use std::os::unix::fs::MetadataExt as _;
            let m = std::fs::metadata(p).unwrap();
            (m.dev(), m.ino())
        };
        // Each object in turn carries the ACL; the others none.
        for (p, m) in &shared {
            let named = id(p);
            let err = with_accounts(Team(vec![]), || {
                with_acl(
                    move |f| {
                        use std::os::unix::fs::MetadataExt as _;
                        let m = f.metadata()?;
                        Ok(((m.dev(), m.ino()) == named).then(|| acl_naming(65534)))
                    },
                    at,
                )
            })
            .unwrap_err();
            let said = if *p == file {
                format!(
                    "{}: mode {m:o}: writable by its group, and its access ACL",
                    p.display()
                )
            } else {
                format!(
                    "{}: writable by its group (mode {m:o}), and its access ACL",
                    p.display()
                )
            };
            assert!(
                err.contains("tlog state refused")
                    && err.contains(&said)
                    && err.contains("(user 65534 rwx, mask rwx)"),
                "{said}: {err}"
            );
            assert_eq!(std::fs::read(&file).unwrap(), kept);
        }
        // Base entries alone, none, no ACL kept: pass.
        let base = || with_acl(|_| Ok(Some(acl_base())), at);
        with_accounts(Team(vec![]), base).unwrap();
        with_accounts(Team(vec![]), || with_acl(|_| Ok(None), at)).unwrap();
        // An ACL that cannot be read: refused, said.
        let err = with_accounts(Team(vec![]), || {
            with_acl(|_| Err(std::io::Error::from_raw_os_error(libc::EIO)), at)
        })
        .unwrap_err();
        assert!(
            err.contains(&format!(
                "{}: writable by its group (mode 775), and its access ACL could not be read",
                local.display()
            )),
            "{err}"
        );
        // The mask without write: no group write, nothing read through it.
        set_mode(&local, 0o755);
        let masked = || with_acl(|_| Ok(Some(acl_naming(65534))), at);
        let err = with_accounts(Team(vec![]), masked).unwrap_err();
        assert!(
            err.contains(&format!("{}: writable by its group", st.display())),
            "{err}"
        );
        for (p, _) in &shared {
            set_mode(p, if *p == file { 0o644 } else { 0o755 });
        }
        with_accounts(Team(vec![]), masked).unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), kept);
    }

    /// The same on this machine's file system, the ACL written as setfacl
    /// writes it (`system.posix_acl_access`), the kernel's own: a directory
    /// above the state directory, of this user's group alone, given
    /// `u:65534:rwx` (0755 becomes 0775), is refused, the entry named; the
    /// state, given it, too. The ACL removed, they pass. Skipped, said, where
    /// the file system keeps no ACL.
    #[cfg(unix)]
    #[test]
    fn a_group_writable_state_whose_acl_names_another_user_is_refused_on_this_machine() {
        use crate::private_group::acl_naming;
        let (dir, refs) = setup(1);
        let bytes = std::fs::read(&refs[0]).unwrap();
        let local = dir.path().join("local");
        let st = local.join("state");
        let at = || {
            with_accounts(Team(vec![]), || {
                check_file(
                    &refs[0],
                    &bytes,
                    &Anchor::of(day()),
                    &st,
                    NOW,
                    &LogCheck::default(),
                )
            })
        };
        at().unwrap();
        set_mode(&local, 0o755);
        if let Err(e) = set_acl(&local, &acl_naming(65534)) {
            eprintln!("skipped: this file system keeps no access ACL here: {e}");
            return;
        }
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&local).unwrap().permissions().mode() & 0o7777;
            assert_eq!(mode, 0o775, "the mask is the group bits");
        }
        let err = at().unwrap_err();
        assert!(
            err.contains(&format!(
                "{}: writable by its group (mode 775), and its access ACL names more than its \
                 owner, group and others (user 65534 rwx, mask rwx)",
                local.display()
            )),
            "{err}"
        );
        set_acl(&local, &crate::private_group::acl_base()).unwrap();
        at().unwrap();
        let file = state_file(&st, ORIGIN);
        let kept = std::fs::read(&file).unwrap();
        set_mode(&file, 0o644);
        set_acl(&file, &acl_naming(65534)).unwrap();
        let err = at().unwrap_err();
        assert!(
            err.contains(&format!(
                "{}: mode 775: writable by its group, and its access ACL names more than its \
                 owner, group and others (user 65534 rwx, mask rwx)",
                file.display()
            )),
            "{err}"
        );
        assert_eq!(std::fs::read(&file).unwrap(), kept);
    }

    /// Whether the group `gid` is the account `uid`'s alone, as `getent`
    /// shows the databases this machine uses (Debian's count: the accounts
    /// whose primary group it is, the names its entry lists): Ok, or why
    /// not. None when getent cannot be run.
    fn private_by_getent(gid: u32, uid: u32) -> Option<Result<(), String>> {
        let getent = |args: &[&str]| -> std::io::Result<Option<String>> {
            let o = std::process::Command::new("getent").args(args).output()?;
            Ok(o.status
                .success()
                .then(|| String::from_utf8_lossy(&o.stdout).into_owned()))
        };
        let Some(group) = getent(&["group", &gid.to_string()]).ok()? else {
            return Some(Err(format!("no group of gid {gid}")));
        };
        let listed: Vec<String> = group
            .trim_end()
            .rsplit(':')
            .next()
            .unwrap_or("")
            .split(',')
            .filter(|n| !n.is_empty())
            .map(String::from)
            .collect();
        let me = getent(&["passwd", &uid.to_string()])
            .ok()?
            .and_then(|l| l.split(':').next().map(String::from));
        let mut primary = Vec::new();
        for line in getent(&["passwd"]).ok()?.unwrap_or_default().lines() {
            let f: Vec<&str> = line.split(':').collect();
            if f.len() > 3 && f[3].parse::<u32>().ok() == Some(gid) {
                primary.push((f[0].to_string(), f[2].parse::<u32>().unwrap_or(u32::MAX)));
            }
        }
        if let Some((n, u)) = primary.iter().find(|(_, u)| *u != uid) {
            return Some(Err(format!("{n} (uid {u}) has gid {gid} as primary group")));
        }
        if let Some(n) = listed.iter().find(|n| Some(*n) != me.as_ref()) {
            return Some(Err(format!("gid {gid} lists {n}")));
        }
        if primary.is_empty() && listed.is_empty() {
            return Some(Err(format!("gid {gid} has no member")));
        }
        Some(Ok(()))
    }

    /// The same on this machine's own databases, read through NSS: the
    /// state's directories in 0775 and the state in 0664, their group this
    /// process's. Where `getent` shows that group as this user's private
    /// group (as in the image of make ci, and under Debian's and Ubuntu's
    /// defaults), they pass; where it shows another member, they are
    /// refused, the group named. Skipped, said, only without getent.
    #[cfg(unix)]
    #[test]
    fn what_a_group_of_this_user_alone_can_write_passes_on_this_machine() {
        // SAFETY: getegid has no preconditions.
        let gid = unsafe { libc::getegid() };
        let Some(private) = private_by_getent(gid, euid()) else {
            eprintln!("skipped: getent cannot be run, so whose group gid {gid} is is not known");
            return;
        };
        let (dir, refs) = setup(1);
        let bytes = std::fs::read(&refs[0]).unwrap();
        let local = dir.path().join("local");
        std::fs::create_dir(&local).unwrap();
        let st = local.join("state");
        let at = || {
            check_file(
                &refs[0],
                &bytes,
                &Anchor::of(day()),
                &st,
                NOW,
                &LogCheck::default(),
            )
        };
        set_mode(&local, 0o775);
        match private {
            Ok(()) => {
                at().unwrap();
                set_mode(&st, 0o775);
                set_mode(&st.join("tlog"), 0o775);
                set_mode(&state_file(&st, ORIGIN), 0o664);
                at().unwrap();
            }
            Err(why) => {
                eprintln!("gid {gid} is not this user's private group here: {why}");
                let err = at().unwrap_err();
                assert!(
                    err.contains(&format!(
                        "{}: writable by its group (mode 775), and its group",
                        local.display()
                    )),
                    "{why}: {err}"
                );
            }
        }
    }

    /// SECURITY: every directory above the
    /// state directory, to the root, is root's or this user's and writable by
    /// no one else, unless root's and sticky (as /tmp, which every tempdir
    /// here is in): one another user can write in lets them rename the state
    /// directory away between two admissions, and the next would begin a
    /// new state. Refused (109), naming it, before anything is made under
    /// it; a directory of this user's in 0755 passes. As root only, where it
    /// can be made: one of another user's is refused.
    #[cfg(unix)]
    #[test]
    fn a_directory_above_the_state_another_user_can_write_is_refused() {
        let bytes = |p: &Path| std::fs::read(p).unwrap();
        let (dir, refs) = setup(1);
        let at = |state: &Path| {
            check_file(
                &refs[0],
                &bytes(&refs[0]),
                &Anchor::of(day()),
                state,
                NOW,
                &LogCheck::default(),
            )
        };
        let open = dir.path().join("open");
        std::fs::create_dir(&open).unwrap();
        set_mode(&open, 0o777);
        let err = at(&open.join("deeper").join("state")).unwrap_err();
        assert!(
            err.contains("tlog state refused")
                && err.contains(&format!(
                    "{}: writable by others (mode 777)",
                    open.display()
                )),
            "{err}"
        );
        assert_eq!(std::fs::read_dir(&open).unwrap().count(), 0, "nothing made");
        // The state directory there already: refused the same way.
        std::fs::create_dir(open.join("state")).unwrap();
        set_mode(&open.join("state"), 0o700);
        let err = at(&open.join("state")).unwrap_err();
        assert!(
            err.contains(&format!("{}: writable", open.display())),
            "{err}"
        );
        assert_eq!(std::fs::read_dir(open.join("state")).unwrap().count(), 0);
        // This user's, 0755: passes.
        let ours = dir.path().join("ours");
        std::fs::create_dir(&ours).unwrap();
        set_mode(&ours, 0o755);
        at(&ours.join("state")).unwrap();
        // Sticky and this user's, not root's: refused (as root, it is root's).
        if euid() != 0 {
            set_mode(&open, 0o1777);
            let err = at(&open.join("state")).unwrap_err();
            assert!(
                err.contains(&format!("{}: writable", open.display())),
                "{err}"
            );
        }
        // Another user's, 0755.
        let theirs = dir.path().join("theirs");
        std::fs::create_dir(&theirs).unwrap();
        set_mode(&theirs, 0o755);
        if given_away(&theirs) {
            let err = at(&theirs.join("state")).unwrap_err();
            assert!(
                err.contains(&format!("{}: owned by uid 65534", theirs.display())),
                "{err}"
            );
            assert_eq!(std::fs::read_dir(&theirs).unwrap().count(), 0);
        }
    }

    /// SECURITY: a link on the way to the
    /// state directory, as it is configured, is followed only from a
    /// directory that root or this user alone can change. One in a directory
    /// another user can write in could be pointed elsewhere between two
    /// admissions, each of which would then keep a state of its own.
    /// `XDG_STATE_HOME` through a link in a 0777 directory, not sticky:
    /// refused (109), the directory named, nothing made at the link's target.
    /// The same link, absolute or relative, in a directory of this user's in
    /// 0755: followed, the state kept at the target.
    #[cfg(unix)]
    #[test]
    fn a_link_on_the_way_to_the_state_another_user_could_change_is_refused() {
        let (dir, refs) = setup(1);
        let bytes = std::fs::read(&refs[0]).unwrap();
        let at = |state: &Path| {
            check_file(
                &refs[0],
                &bytes,
                &Anchor::of(day()),
                state,
                NOW,
                &LogCheck::default(),
            )
        };
        let target = dir.path().join("target");
        std::fs::create_dir(&target).unwrap();
        set_mode(&target, 0o700);
        for (shared, mode) in [("open", 0o777), ("ours", 0o755)] {
            let d = dir.path().join(shared);
            std::fs::create_dir(&d).unwrap();
            std::os::unix::fs::symlink(&target, d.join("route")).unwrap();
            std::os::unix::fs::symlink("../target", d.join("relative")).unwrap();
            set_mode(&d, mode);
        }
        let open = dir.path().join("open");
        for link in ["route", "relative"] {
            let err = at(&open.join(link).join("x0ne-engine")).unwrap_err();
            assert!(
                err.contains("tlog state refused")
                    && err.contains(&format!(
                        "{}: writable by others (mode 777)",
                        open.display()
                    )),
                "{link}: {err}"
            );
            assert_eq!(
                std::fs::read_dir(&target).unwrap().count(),
                0,
                "nothing made"
            );
        }
        let ours = dir.path().join("ours");
        at(&ours.join("route").join("x0ne-engine")).unwrap();
        let kept = state_file(&target.join("x0ne-engine"), ORIGIN);
        assert!(kept.is_file(), "{}", kept.display());
        std::fs::remove_dir_all(target.join("x0ne-engine")).unwrap();
        at(&ours.join("relative").join("x0ne-engine")).unwrap();
        assert!(kept.is_file(), "{}", kept.display());
    }

    /// SECURITY: a link on the way to the
    /// state directory is followed only if it is root's or this user's, as
    /// Linux's protected_symlinks has it: a sticky directory of root's keeps
    /// others from replacing a link, not its owner from pointing it
    /// elsewhere. As root only, where a link of another user's can be made
    /// (lchown): `XDG_STATE_HOME` through a link of uid 65534 in a sticky
    /// directory of root's is refused (109), the link named, nothing made
    /// at its target; the same link of root's (this user's) is followed.
    #[cfg(unix)]
    #[test]
    fn a_link_of_another_user_on_the_way_to_the_state_is_refused() {
        if euid() != 0 {
            return;
        }
        let (dir, refs) = setup(1);
        let bytes = std::fs::read(&refs[0]).unwrap();
        let at = |state: &Path| {
            check_file(
                &refs[0],
                &bytes,
                &Anchor::of(day()),
                state,
                NOW,
                &LogCheck::default(),
            )
        };
        let target = dir.path().join("target");
        std::fs::create_dir(&target).unwrap();
        let sticky = dir.path().join("sticky");
        std::fs::create_dir(&sticky).unwrap();
        set_mode(&sticky, 0o1777);
        for link in ["theirs", "ours"] {
            std::os::unix::fs::symlink(&target, sticky.join(link)).unwrap();
        }
        let theirs = sticky.join("theirs");
        if !given_away(&theirs) {
            return;
        }
        let err = at(&theirs.join("x0ne-engine")).unwrap_err();
        assert!(
            err.contains("tlog state refused")
                && err.contains(&format!(
                    "{}: a symbolic link of uid 65534",
                    theirs.display()
                )),
            "{err}"
        );
        assert_eq!(
            std::fs::read_dir(&target).unwrap().count(),
            0,
            "nothing made"
        );
        at(&sticky.join("ours").join("x0ne-engine")).unwrap();
        assert!(state_file(&target.join("x0ne-engine"), ORIGIN).is_file());
    }

    /// The recovery the refusal of a state others can write gives, in a
    /// shell: a copy made by mktemp beside the state and filled by cp; then,
    /// the copy checked, moved onto the state.
    const COPY: &str = "new=$(mktemp -- <state>.XXXXXX) && cp -- <state> \"$new\"";
    const CHECK: &str = "check the copy, \"$new\", not the state";
    const MOVE: &str = "mv -- \"$new\" <state>";
    const WHERE: &str = "every directory on the way to it is yours or root's and no one else \
                         can write it, but a sticky directory of root's above it";

    /// The recovery is given only where no one else can write: every
    /// directory on the way to the state is checked before the state's own
    /// mode is read. With `tlog/` writable by others, the refusal names the
    /// directory and gives no copy to make beside the state, where a name
    /// could be swapped; the directory closed again, the state's mode is
    /// refused with the recovery, which says that only this user can write
    /// there.
    #[cfg(unix)]
    #[test]
    fn the_recovery_is_given_only_where_no_one_else_can_write() {
        let (dir, refs) = setup(1);
        checked(&refs[0], &dir, NOW).unwrap();
        let file = state_file(&state(&dir), ORIGIN);
        let tlog_dir = file.parent().unwrap().to_path_buf();
        set_mode(&file, 0o646);
        set_mode(&tlog_dir, 0o777);
        let err = checked(&refs[0], &dir, NOW).unwrap_err();
        assert!(err.contains(&tlog_dir.display().to_string()), "{err}");
        assert!(!err.contains("mktemp"), "{err}");
        set_mode(&tlog_dir, 0o700);
        let err = checked(&refs[0], &dir, NOW).unwrap_err();
        assert!(err.contains(COPY), "{err}");
        assert!(err.contains(WHERE), "{err}");
    }

    /// The recovery the refusal of a state others can write gives, run as it
    /// says in `/bin/sh`, under `umask 000`. mktemp makes the copy under a
    /// name no file had (O_EXCL) and 0600 whatever the umask, the mode a
    /// default ACL of the directory cannot widen either (acl(5): the mode
    /// given at creation bounds the mask); cp fills it and keeps that mode.
    /// The copy, not the state others can still write, is what is checked
    /// (here: it holds the state's bytes). Moved onto the state, it keeps the
    /// checkpoint, 0600; no copy is left beside it, and the next check passes.
    #[cfg(unix)]
    #[test]
    fn the_recovery_a_refusal_gives_keeps_the_state() {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let (dir, refs) = setup(1);
        checked(&refs[0], &dir, NOW).unwrap();
        let file = state_file(&state(&dir), ORIGIN);
        let kept = std::fs::read(&file).unwrap();
        set_mode(&file, 0o646);
        let err = checked(&refs[0], &dir, NOW).unwrap_err();
        for said in [COPY, CHECK, MOVE] {
            assert!(err.contains(said), "{said}: {err}");
        }
        let script = format!("umask 000; {COPY} && cmp -s -- \"$new\" <state> && {MOVE}")
            .replace("<state>", "\"$1\"");
        let recovered = std::process::Command::new("/bin/sh")
            .args(["-c", &script, "sh"])
            .arg(&file)
            .status()
            .unwrap();
        assert!(recovered.success());
        assert_eq!((mode(&file), std::fs::read(&file).unwrap()), (0o600, kept));
        let copies = format!("{}.", state_names(ORIGIN).0);
        let tlog = listed(file.parent().unwrap());
        assert!(!tlog.iter().any(|n| n.starts_with(&copies)), "{tlog:?}");
        checked(&refs[0], &dir, NOW).unwrap();
    }

    /// A state of the log this machine cannot use is refused as the state's,
    /// 109, never as the log's, 100, which says the reference is not shown
    /// in the log: a state that is not a checkpoint the pinned log signed,
    /// left as found and said to be moved aside, kept; and, as an ordinary user (root reads and writes
    /// whatever the modes say), a state it cannot read, a lock it cannot
    /// make in `tlog/`, and a state directory it cannot search. Each made
    /// usable again, the check passes.
    #[cfg(unix)]
    #[test]
    fn a_state_this_machine_cannot_use_is_refused_as_the_states() {
        let (dir, refs) = setup(1);
        let bytes = std::fs::read(&refs[0]).unwrap();
        let at = || {
            super::check_file(
                &refs[0],
                &bytes,
                &Anchor::of(day()),
                &state(&dir),
                NOW,
                &LogCheck::default(),
            )
        };
        at().unwrap();
        let file = state_file(&state(&dir), ORIGIN);
        let tlog_dir = file.parent().unwrap().to_path_buf();
        let lock = tlog_dir.join(state_names(ORIGIN).1);
        let local = |what: &str| {
            let refused = at().unwrap_err();
            assert_eq!(refused.exit_code(), EXIT_STATE_UNSAFE, "{what}: {refused}");
            let said = refused.to_string();
            assert!(
                said.starts_with("tlog state refused") && said.contains(what),
                "{what}: {said}"
            );
        };
        let kept = std::fs::read(&file).unwrap();
        std::fs::write(&file, "not a checkpoint\n").unwrap();
        local(&format!("{}: checkpoint", file.display()));
        let said = at().unwrap_err().to_string();
        assert!(
            said.contains("keep it: move it aside") && !said.contains("remove"),
            "{said}"
        );
        assert_eq!(std::fs::read(&file).unwrap(), b"not a checkpoint\n");
        std::fs::write(&file, &kept).unwrap();
        at().unwrap();
        if euid() != 0 {
            set_mode(&file, 0o200);
            local(&format!("{}: Permission denied", file.display()));
            set_mode(&file, 0o600);
            std::fs::remove_file(&lock).unwrap();
            set_mode(&tlog_dir, 0o500);
            local(&format!("{}: Permission denied", lock.display()));
            set_mode(&tlog_dir, 0o700);
            set_mode(&state(&dir), 0o600);
            local("Permission denied");
            set_mode(&state(&dir), 0o700);
            at().unwrap();
        }
    }

    thread_local! {
        /// How long `check_file`'s read of the proof takes, on top of the
        /// read, in this thread: a slow disk or network file system.
        pub(super) static PROOF_READ_TAKES: std::cell::Cell<Duration> =
            const { std::cell::Cell::new(Duration::ZERO) };
    }

    /// SECURITY: the time the whole admission
    /// takes counts, from before the reference and its proof are read to
    /// after the state is written and synced. A proof accepted through
    /// `exp`, checked at `exp - 1`, passes; its read made to take 2.5 s, it
    /// is refused as stale. So is it when the admission began 3 s before the
    /// log check (`LogCheck::since`, as the relay sets it before it reads
    /// the reference).
    #[test]
    fn the_time_an_admission_takes_counts_toward_the_proofs_expiry() {
        let (dir, refs) = setup(1);
        let exp = NOW - 60 + DAY;
        checked(&refs[0], &dir, exp - 1).unwrap();
        PROOF_READ_TAKES.with(|t| t.set(Duration::from_millis(2500)));
        let slow = checked(&refs[0], &dir, exp - 1);
        PROOF_READ_TAKES.with(|t| t.set(Duration::ZERO));
        let err = slow.unwrap_err();
        assert!(
            err.contains("checkpoint stale") && err.contains("after the admission began"),
            "{err}"
        );
        let began = LogCheck {
            since: std::time::Instant::now().checked_sub(Duration::from_secs(3)),
            ..LogCheck::default()
        };
        assert!(began.since.is_some());
        let err = checked_as(&refs[0], &dir, exp - 1, &began).unwrap_err();
        assert!(err.contains("checkpoint stale"), "{err}");
        checked(&refs[0], &dir, exp - 1).unwrap();
    }

    /// The pin of 2026-12-06 passes `pinned` and is not the TEST log; a
    /// release relay without one refuses every reference saying why. A pin without
    /// a witness, with a log key of another name, or with a plain HTTP
    /// location is refused.
    #[test]
    fn the_release_pin_is_the_ceremony_log() {
        let Some(pin) = &RELEASE else {
            panic!("RELEASE is None")
        };
        assert_eq!(pin.origin, "x0ne.co/tlog/engine");
        let release = pinned(pin).expect("the pin is the log written down");
        assert_ne!(release.log, log_key(), "the TEST log key");
        assert!(
            !release.witnesses.contains(&witness_key()),
            "the TEST witness key"
        );
        let (dir, refs) = setup(1);
        let bytes = std::fs::read(&refs[0]).unwrap();
        let err = check_file(
            &refs[0],
            &bytes,
            &Anchor::none(),
            &state(&dir),
            NOW,
            &LogCheck::default(),
        )
        .unwrap_err();
        assert!(err.contains("pins no transparency log"), "{err}");
        let log = log_key().vkey();
        let w = witness_key().vkey();
        let ws = [w.as_str()];
        let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
        let pin =
            |origin: &str, quorum: usize, tiles: &str, witnesses: &'static [&'static str]| Pin {
                origin: leak(origin.into()),
                log_key: leak(log.clone()),
                witnesses,
                quorum,
                max_age_s: 3600,
                tiles: leak(tiles.into()),
            };
        let ws: &'static [&'static str] = Box::leak(vec![leak(ws[0].into())].into_boxed_slice());
        assert!(pinned(&pin(ORIGIN, 1, "https://log.example/", ws)).is_ok());
        assert!(pinned(&pin(ORIGIN, 0, "https://log.example/", ws))
            .unwrap_err()
            .contains("quorum"));
        assert!(pinned(&pin(ORIGIN, 1, "https://log.example/", &[])).is_err());
        assert!(pinned(&pin(ORIGIN, 1, "http://log.example/", ws)).is_err());
        assert!(pinned(&pin("other.invalid/log", 1, "https://log.example/", ws)).is_err());
        // A pinned HTTPS log is read at its location and nowhere else; here
        // nothing answers (no network in the CI), and the refresh fails closed.
        let p = pinned(&pin(ORIGIN, 1, "https://log.example/", ws)).unwrap();
        let err = p.source(&refs[0]).checkpoint().unwrap_err();
        assert!(err.starts_with("https://log.example/checkpoint: "), "{err}");
        // A policy whose location is not https and not the loopback reads nothing.
        let p = Policy {
            tiles: Tiles::Https("http://log.example/".into()),
            ..day()
        };
        let err = p.source(&refs[0]).checkpoint().unwrap_err();
        assert!(err.contains("an https:// location is required"), "{err}");
    }

    /// A pin of the TEST log, its HTTPS location, one hour, these witnesses.
    fn test_pin(witnesses: &[String], quorum: usize) -> Pin {
        let leak = |s: &str| -> &'static str { Box::leak(s.to_owned().into_boxed_str()) };
        let witnesses: Vec<&'static str> = witnesses.iter().map(|w| leak(w)).collect();
        Pin {
            origin: ORIGIN,
            log_key: leak(&log_key().vkey()),
            witnesses: Box::leak(witnesses.into_boxed_slice()),
            quorum,
            max_age_s: 3600,
            tiles: "https://log.example/",
        }
    }

    /// A location a pin takes is one the HTTP client takes: a port out of
    /// range, a port of 0, credentials or no host are refused by the pin's
    /// reader as by the client, so no pin is written whose log can never
    /// be read. Nothing is asked of the network.
    #[test]
    fn a_pinned_location_is_one_the_client_can_ask() {
        let ws = [witness_key().vkey()];
        let at = |tiles: &str| Pin {
            tiles: Box::leak(tiles.to_owned().into_boxed_str()),
            ..test_pin(&ws, 1)
        };
        for good in [
            "https://log.example/",
            "https://log.example",
            "https://log.example:443/engine/",
            "https://log.example:65535/",
            "https://192.0.2.1:8443/tlog",
            "https://203.0.113.255/",
            "https://log-1.x0ne.example/",
        ] {
            assert!(https_location(good).is_ok(), "{good}");
            assert!(pinned(&at(good)).is_ok(), "{good}");
            assert!(HttpTiles::new(good).is_ok(), "{good}");
        }
        for bad in [
            "https://log.example:99999/",
            "https://log.example:65536/",
            "https://log.example:0/",
            "https://log.example:/",
            "https://log.example:44a/",
            "https://user@log.example/",
            "https://user:word@log.example/",
            "https:///engine/",
            "https://",
            "https://log.example/engine?x=1",
            "https://log.example/engine#x",
            "https://log example/",
            "http://log.example/",
            // Hosts the client's parser refuses, or reads as another host:
            // a name that ends in a number is an IPv4 address or nothing.
            "https://256.0.0.1/",
            "https://999999999999/",
            "https://log.09/",
            "https://log.example.0x10/",
            "https://0x7f.1/",
            "https://2130706433/",
            "https://192.0.2.1./",
            "https://192.0.2.01/",
            "https://log..example/",
            "https://.log.example/",
        ] {
            let err = pinned(&at(bad))
                .err()
                .unwrap_or_else(|| panic!("{bad} is pinned"));
            assert!(err.starts_with("pinned log: "), "{bad}: {err}");
            assert!(HttpTiles::new(bad).is_err(), "{bad}: the client takes it");
        }
    }

    /// The client says why it refuses a location: the reason of the rule,
    /// not one sentence for every refusal.
    #[test]
    fn the_client_says_why_it_refuses_a_location() {
        for (base, why) in [
            (
                "https://log.example:0/",
                "the port is not a number from 1 to 65535",
            ),
            (
                "https://256.0.0.1/",
                "the host or the port is not one the client takes",
            ),
            ("https://0x7f.1/", "the host ends in a number"),
            ("https://user@log.example/", "credentials"),
            ("http://log.example/", "an https:// location is required"),
        ] {
            let err = HttpTiles::new(base)
                .err()
                .unwrap_or_else(|| panic!("{base} is taken"));
            assert!(err.contains(why) && err.contains(base), "{base}: {err}");
            assert!(!err.contains("https only"), "{base}: {err}");
        }
    }

    /// SECURITY: a build trusts no log of a rehearsal. A pin whose origin
    /// or a witness of which says REHEARSAL, in any case, is refused by
    /// `pinned`, the reader of a build; `pinned_shape`, the check a pin
    /// passes before it is written, takes it, so that a rehearsal pins.
    #[test]
    fn a_rehearsal_log_is_refused_by_a_build() {
        let key = |name: &str, kind, label: &str| {
            NoteKey::new(name, kind, secret(label).verifying_key().to_bytes())
                .unwrap()
                .vkey()
        };
        let pin_of = |origin: &'static str, witness: &str| Pin {
            origin,
            log_key: Box::leak(key(origin, KeyKind::Ed25519, "log").into_boxed_str()),
            witnesses: Box::leak(
                vec![&*Box::leak(
                    key(witness, KeyKind::CosignatureV1, "witness").into_boxed_str(),
                )]
                .into_boxed_slice(),
            ),
            quorum: 1,
            max_age_s: 3600,
            tiles: "https://log.example/",
        };
        let fine = pin_of("log.x0ne.example/engine", "witness.x0ne.example");
        assert!(pinned(&fine).is_ok() && pinned_shape(&fine).is_ok());
        for (origin, witness) in [
            ("rehearsal.x0ne.example/engine", "witness.x0ne.example"),
            ("log.x0ne.example/REHEARSAL", "witness.x0ne.example"),
            ("log.x0ne.example/engine", "witness.Rehearsal.example"),
        ] {
            let pin = pin_of(origin, witness);
            assert!(pinned_shape(&pin).is_ok(), "{origin} {witness}");
            let err = pinned(&pin)
                .err()
                .unwrap_or_else(|| panic!("{origin} {witness}: a build trusts it"));
            assert!(err.contains("REHEARSAL"), "{err}");
        }
    }

    /// A refused pin names the one condition that failed.
    #[test]
    fn a_pin_without_a_maximum_age_says_so() {
        let ws = [witness_key().vkey()];
        let err = pinned(&Pin {
            max_age_s: 0,
            ..test_pin(&ws, 1)
        })
        .err()
        .unwrap_or_else(|| panic!("a pin without a maximum age is taken"));
        assert!(err.contains("maximum age"), "{err}");
        assert!(!err.contains("location"), "{err}");
    }

    /// SECURITY: a cosignature/v1 does not sign its cosigner's name (C2SP
    /// tlog-cosignature): one key pinned under two names would count twice
    /// toward the quorum. tlog-policy forbids it; the pin is refused.
    #[test]
    fn a_witness_key_pinned_under_two_names_is_refused() {
        let key = |name: &str, label: &str| {
            NoteKey::new(
                name,
                KeyKind::CosignatureV1,
                secret(label).verifying_key().to_bytes(),
            )
            .unwrap()
            .vkey()
        };
        let alias = key("test.invalid/x0ne-engine/witness-alias", "witness");
        let other = key("test.invalid/x0ne-engine/witness-2", "witness-2");
        assert!(pinned(&test_pin(&[witness_key().vkey(), other], 2)).is_ok());
        let err = pinned(&test_pin(&[witness_key().vkey(), alias], 2)).unwrap_err();
        assert!(
            err.contains("witness-alias") && err.contains(WITNESS),
            "{err}"
        );
    }

    /// A witness named as the log, with a key of its own: a signature line
    /// under the origin's name is the log's, so its cosignature would never
    /// be counted by the tool that builds proofs, and no proof would come
    /// out of a quorum met. Refused by the reader of the shape, and so by
    /// the reader of a build.
    #[test]
    fn a_witness_named_as_the_log_is_refused() {
        let named_as_the_log = NoteKey::new(
            ORIGIN,
            KeyKind::CosignatureV1,
            secret("witness").verifying_key().to_bytes(),
        )
        .unwrap();
        let pin = test_pin(&[named_as_the_log.vkey()], 1);
        for err in [pinned_shape(&pin).unwrap_err(), pinned(&pin).unwrap_err()] {
            assert!(
                err.contains("carries the log's name")
                    && err.contains("a witness is named by its own key"),
                "{err}"
            );
        }
    }

    /// SECURITY: the log's own key pinned as a witness lets the log cosign
    /// its own checkpoints, a quorum of one met by the log alone. Refused.
    #[test]
    fn the_log_key_pinned_as_a_witness_is_refused() {
        let log_as_witness = NoteKey::new(
            WITNESS,
            KeyKind::CosignatureV1,
            secret("log").verifying_key().to_bytes(),
        )
        .unwrap();
        let err = pinned(&test_pin(&[log_as_witness.vkey()], 1)).unwrap_err();
        assert!(err.contains("the log's own key"), "{err}");
    }

    /// The lifecycle's real_relay fixture is in the TEST log, cosigned
    /// within the TEST window: the debug relay it runs accepts it.
    #[test]
    fn the_real_relay_fixture_is_in_the_test_log() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../x0ne-engine-cloud/tests/real_relay/x0ne-cvm-0.1.0.json");
        let bytes = std::fs::read(&p).unwrap();
        let state = tempfile::tempdir().unwrap();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let l = check_file(
            &p,
            &bytes,
            &Anchor::of(policy()),
            state.path(),
            now,
            &LogCheck::default(),
        )
        .unwrap();
        assert_eq!((l.index, l.size, l.refreshed), (0, 1, false), "{l:?}");
    }

    #[test]
    fn only_tile_paths_are_read_from_a_log_directory() {
        let dir = tempfile::tempdir().unwrap();
        let src = DirTiles(dir.path().to_path_buf());
        for bad in [
            "../etc/passwd",
            "tile/../../x",
            "checkpoint",
            "/etc/passwd",
            "tile/0/A",
        ] {
            assert!(
                src.read(bad).unwrap_err().contains("not a tile path"),
                "{bad}"
            );
        }
    }
}

/// The rules of a location on its text alone, as the SDK's build applies
/// them: it carries no URL parser, so nothing but these rules stands between
/// a pin and the hosts a parser would refuse or read as another host. This
/// module is compiled in the SDK's test build only (`cargo test -p x0ne-sdk
/// --lib https_location`).
#[cfg(all(test, x0ne_sdk))]
mod text_rules_alone {
    use super::https_location;

    #[test]
    fn https_location_on_the_text_alone_refuses_what_a_parser_would() {
        for good in [
            "https://log.example/",
            "https://log.example",
            "https://log-1.x0ne.example:443/engine/",
            "https://192.0.2.1:8443/tlog",
            "https://203.0.113.255/",
        ] {
            assert!(https_location(good).is_ok(), "{good}");
        }
        for bad in [
            "https://256.0.0.1/",
            "https://999999999999/",
            "https://log.09/",
            "https://0x7f.1/",
            "https://log.example.0x10/",
            "https://2130706433/",
            "https://192.0.2.01/",
            "https://192.0.2.1./",
            "https://log.example./",
            "https://log..example/",
            "https://.log.example/",
            "https:///engine/",
            "https://",
            "https://log.example:0/",
            "https://log.example:65536/",
            "https://log.example:/",
            "https://user@log.example/",
            "https://log.example/engine?x=1",
            "https://log.example/engine#x",
            "https://log example/",
            "HTTPS://log.example/",
            "http://log.example/",
        ] {
            assert!(https_location(bad).is_err(), "{bad} is taken");
        }
    }
}
