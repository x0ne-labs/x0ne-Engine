//! `x0ne-proxy`: an OpenAI-compatible API on the client's own
//! machine, in front of the sealed path (README.md).
//!
//! A client that speaks OpenAI's API points its `base_url` at this proxy. The
//! proxy does what `x0ne-service ask` does: it verifies the TD's key itself
//! (`x0ne_sdk::attest::verify_key`, over a nonce of its own, against the
//! signed image reference the client pinned), seals the question to that key,
//! sends the sealed bytes to the gateway's `/v2/e2e/chat`, opens the answer,
//! and checks its receipt and the usage record the gateway bills on. Whatever
//! does not verify is refused. This file has no call to the gateway's plain
//! route: there is nothing to fall back to.
//!
//! A key is verified once and reused while its evidence holds ([`Reuse`],
//! [`valid_until`]): every request after that is sealed to it at once, with a
//! nonce, a reference, a receipt check and a usage-record check of its own.
//! The binary verifies each pinned model's key as it starts and again ahead of
//! its end, without a request, by an ask that starts no node
//! ([`Proxy::warm_keys`], [`KeySource::key_if_up`]).

// A refusal is the response to hand back to the local client.
#![allow(clippy::result_large_err)]

use crate::release::{grown, same_checkpoint, DevAnchors, NotAdmitted, Signed};
use crate::wire::{capped, capped_json, error};
use crate::wire::{ERROR_BODY_MAX, MAX_PROOF_BYTES, SEALED_MAX, USAGE_MAX};
use axum::extract::{DefaultBodyLimit, Query, State as AxState};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::future::Future;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, PoisonError};
use std::time::Duration;
use subtle::ConstantTimeEq as _;
use x0ne_sdk::attest::LogMemory;
use x0ne_sdk::e2e::Answer;
use x0ne_sdk::ohttp::{MEDIA_TYPE_REQUEST, MEDIA_TYPE_RESPONSE};
use x0ne_sdk::receipt::Checked;
use x0ne_sdk::usage::{RECORD_HEADER, REFERENCE_HEADER};

/// One line on stderr, through the one place a line leaves by ([`crate::say::err`]).
macro_rules! say {
    ($($t:tt)*) => {
        crate::say::err(&std::fmt::format(format_args!($($t)*)))
    };
}

pub const DEFAULT_LISTEN: &str = "127.0.0.1:8627";
/// Said in every answer and at start when the anchors are a development node's.
pub const DEV_WARNING: &str = "development anchors: a SIMULATED platform under TEST keys; \
                               this proves the plumbing, not confidentiality";
/// Said in every answer and at start when a pinned reference is a rehearsal's
/// (`release::kind`): signed by a rehearsal's key or shown in a rehearsal's log.
pub const REHEARSAL_WARNING: &str = "a rehearsal's release: keys and log of a rehearsal, \
                                     not x0ne's release; this proves the plumbing, not \
                                     confidentiality";
/// A sealed answer, from the request sent to its last byte: past it, outcome unknown. The
/// gateway ends a sealed request 25 s sooner, counted from its head, and counts nothing after
/// that; its build is held to this wait (2026-12-02: its waits added up to 630 s).
pub const ANSWER_TIMEOUT: Duration = Duration::from_secs(330);
/// A node's key and collateral: the gateway holds them while an on-demand node starts (its
/// `start_wait_secs`, 240 s at most), then waits up to 60 s for the relay; 30 s left over.
/// At 30 s, a start of 132 to 187 s came back as a 502 (audit of the client's path, 2026-11-20).
pub const KEY_TIMEOUT: Duration = Duration::from_secs(330);
/// How long before the log proof in use stops admitting its reference the gateway's copy is asked
/// for (a proof's cosignatures hold for a week, then every key was refused).
pub const PROOF_MARGIN_SECS: u64 = 24 * 3600;
/// The gateway's log proof, from the request to its last byte: a start and a key's verification
/// wait no longer for it, then go on with the proof they have.
pub const PROOF_TIMEOUT: Duration = Duration::from_secs(10);
/// The least time between two asks for one model's log proof while its reference is refused.
pub const PROOF_ASK_REFUSED_SECS: u64 = 60;
/// The same while the proof in use still admits it, within [`PROOF_MARGIN_SECS`] of its end.
pub const PROOF_ASK_AHEAD_SECS: u64 = 3600;
/// The largest request the sealed path pads (x0ne-sdk `MAX_PADDED`).
const MAX_BODY: usize = x0ne_sdk::e2e::MAX_PADDED;

pub type Fut<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// A TD's key this end verified: the only thing a question is sealed to.
pub trait TdKey: Send + Sync {
    /// The key the TD signs receipts and usage records with, as the quote bound it.
    fn session_pubkey(&self) -> [u8; 32];
    /// What was verified, shown in every answer (`x0ne_proxy.verified`).
    fn verified(&self) -> Value;
    /// When this key was verified, and until when the evidence it was verified on holds, by
    /// that evidence itself.
    fn evidence(&self) -> Evidence;
    /// When its evidence was judged, on this machine's monotonic clock: its windows are counted
    /// from there. `None`: from when the key is handed over.
    fn judged_on(&self) -> Option<std::time::Instant> {
        None
    }
    /// Seals a chat request body; what comes back opens its answer and no other.
    fn seal(
        &self,
        body: &[u8],
        ikm: &[u8; 32],
        now: u64,
    ) -> Result<(Vec<u8>, Box<dyn Opener>), String>;
}

/// One sealed request in flight.
pub trait Opener: Send {
    /// The answer, opened, and for a 200 its receipt checked under the
    /// attested key for the pinned model. A 200 whose receipt fails is an error.
    fn open_verified(
        &self,
        sealed: &[u8],
        model_digest_hex: &str,
        now: u64,
    ) -> Result<(Answer, Option<Checked>), String>;
}

/// When a key was verified, and until when the evidence it was verified on holds, as that
/// evidence says it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Evidence {
    /// The time `verify_key` judged the evidence at: this proxy's clock once the key document
    /// and the collateral had arrived, not before they were asked for.
    pub verified_at_unix: u64,
    /// The end of the TD's session, which the quote bound (`session_config.expires_at_unix`).
    pub session_expires_at_unix: u64,
    /// The earliest `exp` of NVIDIA's signed verdict on the GPUs that read, which the key
    /// document carried and `verify_key` accepted; `None` for a document without GPU evidence,
    /// which only a development node's policy admits, or when no token's `exp` read.
    pub gpu_verdict_expires_at_unix: Option<u64>,
    /// The earliest deadline `verify_key` holds the collateral and the certificates to (TCB
    /// info, QE identity, CRLs, certificate windows, OCSP under `required`) of those that read:
    /// past it the key is not used (`crate::deadlines`, [`evidence_until`]). `u64::MAX`: none.
    pub collateral_expires_at_unix: u64,
    /// The earliest deadline the policy accepts past (an OCSP `good` gone stale under
    /// `transparent`, a rated collateral's window) of those that read: past it the key is used
    /// for its own verification's requests and not reused ([`valid_until`]). `u64::MAX`: none.
    pub reuse_expires_at_unix: u64,
    /// False when a deadline `verify_key` holds the evidence to did not read: the key is then
    /// not used at all ([`evidence_until`]), not even for the requests that waited for its
    /// verification. Nothing allowed a time between a verification and its sealing before keys
    /// were reused (on 2026-11-24, no wait lay between the two), so there is no grace to give.
    pub use_bounds_read: bool,
    /// False when any deadline of the evidence did not read: the key is then reused for none
    /// ([`valid_until`]); used, when [`Self::use_bounds_read`], within the deadlines that read.
    pub all_read: bool,
}

/// The longest a verified key is reused when nothing says otherwise, in seconds.
///
/// Why a bound of its own: a key reused is not verified again, so what a new verification
/// would see is seen that much later: a platform whose TCB Intel recovered or whose
/// certificate Intel revoked, a GPU verdict NVIDIA would no longer give, a reference whose
/// log proof went stale.
///
/// What the path verified for every request tolerated already (x0ne-sdk as of 2026-11-19,
/// `attest.rs`, the module's text and `Policy::max_collateral_age_secs`): Intel's TCB info,
/// QE identity and PCK CRL are relayed, and accepted up to a day old, so a recovery or a
/// revocation was seen up to a day after Intel published it, not at the next request. Every
/// deadline of that evidence bounds the reuse as it bounded the acceptance: the session's end,
/// the GPU verdict's expiry, the collateral's nextUpdate and age, the certificates' windows
/// ([`evidence_until`]).
///
/// 300 s adds five minutes to that day (0.35 %) for Intel's collateral, and puts five minutes,
/// or the evidence's own first deadline when it comes first, where there was one request for
/// the rest. A node that restarted is another matter: its TD refuses the old key, the proxy
/// forgets it, answers that one request with a refusal no client resends on its own, and the
/// next request verifies again (`Proxy::complete`). Nothing is resent by the proxy.
pub const DEFAULT_KEY_MAX_AGE_SECS: u64 = 300;

/// The longest age that can be asked for: the day the SDK accepts relayed collateral for.
/// Past it, the key's age would be the loosest of the bounds on a revocation, not one of them.
pub const MAX_KEY_MAX_AGE_SECS: u64 = 86_400;

/// The first second the evidence of a key no longer holds, reused or not: the earliest of the
/// session's end less the guard `verify_key` and `seal_chat` apply
/// (`SESSION_EXPIRY_GUARD_SECS`), the GPU verdict's expiry, and the first deadline `verify_key`
/// holds the collateral and the certificates to. Never later than any of them; its verification
/// itself, so that it is never used, when one of those did not read (`Evidence::use_bounds_read`):
/// an unknown deadline is not taken to be later than the sealing. Counted on the monotonic clock
/// too, from when the evidence was judged ([`Verified::usable_at`]).
pub fn evidence_until(evidence: &Evidence) -> u64 {
    if !evidence.use_bounds_read {
        return evidence.verified_at_unix;
    }
    let session = evidence
        .session_expires_at_unix
        .saturating_sub(x0ne_sdk::attest::SESSION_EXPIRY_GUARD_SECS);
    let gpu = evidence.gpu_verdict_expires_at_unix.unwrap_or(u64::MAX);
    session.min(gpu).min(evidence.collateral_expires_at_unix)
}

/// The first second a key is no longer reused: [`evidence_until`], the first deadline the policy
/// accepts past (`Evidence::reuse_expires_at_unix`), or its verification plus the age this proxy
/// allows, whichever comes first; its verification itself when a deadline of its evidence did
/// not read (`Evidence::all_read`). The age is also counted on the monotonic clock ([`Reuse`]):
/// the key is out when either clock says so.
pub fn valid_until(max_age_secs: u64, evidence: &Evidence) -> u64 {
    if !evidence.all_read || !evidence.use_bounds_read {
        return evidence.verified_at_unix;
    }
    evidence_until(evidence)
        .min(evidence.reuse_expires_at_unix)
        .min(evidence.verified_at_unix.saturating_add(max_age_secs))
}

/// The evidence of a key `verify_key` accepted at `verified_at_unix` on `doc` and `collateral`,
/// read from those documents: NVIDIA's verdict token by token, the collateral item by item
/// (`crate::deadlines`). Every deadline that reads bounds the key, whatever else does not; what
/// does not read is returned by name: one that `verify_key` holds the evidence to makes the key
/// used for nothing, any other makes it reused for none.
pub fn evidence_of(
    verified_at_unix: u64,
    session_expires_at_unix: u64,
    doc: &Value,
    collateral: &Value,
    judged: &crate::deadlines::Judged<'_>,
) -> (Evidence, Vec<crate::deadlines::Unread>) {
    let (gpu, gpu_unread) = crate::release::nras_expiry_read(doc, collateral);
    let bounds = crate::deadlines::evidence_bounds(doc, collateral, judged);
    // `verify_key` holds the evidence to every token's `exp`.
    let mut unread: Vec<_> = gpu_unread
        .into_iter()
        .map(|part| crate::deadlines::Unread {
            part,
            forbids_use: true,
        })
        .collect();
    unread.extend(bounds.unread);
    let at = |d: Option<crate::deadlines::Deadline>| d.map_or(u64::MAX, |d| d.at_unix);
    let evidence = Evidence {
        verified_at_unix,
        session_expires_at_unix,
        gpu_verdict_expires_at_unix: gpu,
        collateral_expires_at_unix: at(bounds.use_until),
        reuse_expires_at_unix: at(bounds.reuse_until),
        use_bounds_read: !unread.iter().any(|u| u.forbids_use),
        all_read: unread.is_empty(),
    };
    (evidence, unread)
}

/// The age a verified key is reused for: the flag's, else the pins file's, else
/// [`DEFAULT_KEY_MAX_AGE_SECS`]; 0 verifies for every request. Nothing is guessed from a
/// value that does not read.
pub fn key_max_age(flag: Option<&str>, pinned: Option<u64>) -> Result<u64, String> {
    let (name, secs) = match (flag, pinned) {
        (Some(text), _) => (
            "--key-max-age-secs",
            text.parse::<u64>()
                .ok()
                .filter(|_| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())),
        ),
        (None, Some(secs)) => ("key_max_age_secs (pins file)", Some(secs)),
        (None, None) => return Ok(DEFAULT_KEY_MAX_AGE_SECS),
    };
    match secs {
        Some(secs) if secs <= MAX_KEY_MAX_AGE_SECS => Ok(secs),
        Some(secs) => Err(format!(
            "{name} {secs}: at most {MAX_KEY_MAX_AGE_SECS} (a day, what relayed collateral is \
             accepted for); 0 verifies the key for every request"
        )),
        None => Err(format!(
            "{name}: a number of seconds, 0 to {MAX_KEY_MAX_AGE_SECS}"
        )),
    }
}

/// A key this proxy verified, and the windows it is sealed to in.
pub struct Verified {
    pub key: Box<dyn TdKey>,
    /// The time `verify_key` judged its evidence at (`Evidence::verified_at_unix`).
    pub verified_at_unix: u64,
    /// [`valid_until`] of it: the first second it is no longer reused.
    pub valid_until_unix: u64,
    /// [`evidence_until`] of it: the first second it is no longer sealed to at all.
    pub evidence_until_unix: u64,
    /// The monotonic clock when its evidence was judged ([`TdKey::judged_on`]): its age and its
    /// windows are counted from there.
    judged_on: Duration,
    /// When a verification begun ahead of its end did not verify, on the wall clock: from then on
    /// nothing is sealed to it, by any request, even one that held it already ([`Reuse::holds`]).
    /// 0: never.
    ended_at_unix: std::sync::atomic::AtomicU64,
    /// True once a verification ahead of its end was begun without a request
    /// ([`Reuse::begin_ahead`]): one per key at most, whatever came of it.
    asked_if_up: std::sync::atomic::AtomicBool,
}

impl Verified {
    /// A key whose evidence was judged at `judged_on` on the monotonic clock of the caller.
    fn new(key: Box<dyn TdKey>, max_age_secs: u64, judged_on: Duration) -> Self {
        let evidence = key.evidence();
        Verified {
            key,
            verified_at_unix: evidence.verified_at_unix,
            valid_until_unix: valid_until(max_age_secs, &evidence),
            evidence_until_unix: evidence_until(&evidence),
            judged_on,
            ended_at_unix: std::sync::atomic::AtomicU64::default(),
            asked_if_up: std::sync::atomic::AtomicBool::default(),
        }
    }

    /// Ends it at `now`, for every request ([`Self::ended_at_unix`]).
    fn end(&self, now: u64) {
        let _ = self.ended_at_unix.compare_exchange(
            0,
            now.max(1),
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
        );
    }

    /// How long ago its evidence was judged, by the monotonic clock at `mono`.
    fn age(&self, mono: Duration) -> Option<Duration> {
        mono.checked_sub(self.judged_on)
    }

    /// True while its evidence holds: a request may be sealed to it. By the wall clock at `now`,
    /// from its verification to [`evidence_until`]: a clock behind the verification is not a
    /// younger key, it holds nothing. And by the monotonic clock at `mono`, for no longer than
    /// that window was when the evidence was judged: a wall clock set back gives it no time.
    pub fn usable_at(&self, now: u64, mono: Duration) -> bool {
        let window = self
            .evidence_until_unix
            .saturating_sub(self.verified_at_unix);
        self.verified_at_unix <= now
            && now < self.evidence_until_unix
            && self
                .age(mono)
                .is_some_and(|age| age < Duration::from_secs(window))
    }

    /// True while a new request may be sealed to it without a new verification: its evidence
    /// holds ([`Self::usable_at`]), the wall clock is before [`valid_until`], and the monotonic
    /// clock says it is younger than `max_age_secs` and than the window [`valid_until`] gave.
    /// A wall clock set back does not make it younger.
    pub fn reusable_at(&self, now: u64, mono: Duration, max_age_secs: u64) -> bool {
        let window = self
            .valid_until_unix
            .saturating_sub(self.verified_at_unix)
            .min(max_age_secs);
        self.usable_at(now, mono)
            && now < self.valid_until_unix
            && self
                .age(mono)
                .is_some_and(|age| age < Duration::from_secs(window))
    }

    /// True when a verification begun now should end before this key stops being reused: it is
    /// reused ([`Self::reusable_at`]) and in the lead of its window, by either clock
    /// ([`ahead_lead_secs`]). A window too short for a lead has none.
    pub fn ahead_due(&self, now: u64, mono: Duration, max_age_secs: u64) -> bool {
        let window = self
            .valid_until_unix
            .saturating_sub(self.verified_at_unix)
            .min(max_age_secs);
        let lead = ahead_lead_secs(window);
        if lead == 0 || !self.reusable_at(now, mono, max_age_secs) {
            return false;
        }
        let by_wall = self.valid_until_unix.saturating_sub(now);
        let by_mono =
            Duration::from_secs(window).saturating_sub(self.age(mono).unwrap_or_default());
        Duration::from_secs(by_wall).min(by_mono) <= Duration::from_secs(lead)
    }

    /// [`TdKey::verified`], with the window: when the key was verified, until when it is used.
    fn shown(&self) -> Value {
        let mut v = self.key.verified();
        if let Some(o) = v.as_object_mut() {
            o.insert("verified_at_unix".into(), self.verified_at_unix.into());
            o.insert("valid_until_unix".into(), self.valid_until_unix.into());
            o.insert(
                "evidence_until_unix".into(),
                self.evidence_until_unix.into(),
            );
        }
        v
    }
}

/// A key handed to one request: the key, and whether it was verified before that request asked
/// (`reused`) or by the verification it waited for.
#[derive(Clone)]
pub struct Lease {
    pub verified: Arc<Verified>,
    pub reused: bool,
}

impl std::ops::Deref for Lease {
    type Target = Verified;
    fn deref(&self) -> &Verified {
        &self.verified
    }
}

/// Why a request was not sealed to its key.
#[derive(Debug)]
pub enum Unsealed {
    /// The key left its window between the request's lookup and its sealing: nothing sealed.
    WindowClosed { now: u64, until: u64 },
    /// The key refused to seal (`seal_chat`'s own checks).
    Refused(String),
}

/// One verification of a model's key, and its outcome once it has one: whoever asks while it
/// runs waits for it and gets the same key, or the same refusal.
type Verification = tokio::sync::OnceCell<Result<Arc<Verified>, KeyRefusal>>;

type WallClock = Box<dyn Fn() -> u64 + Send + Sync>;
type MonoClock = Box<dyn Fn() -> Duration + Send + Sync>;

/// How long, at most, before a key stops being reused its next verification is begun, in seconds
/// ([`Reuse::key_ahead`]).
pub const AHEAD_MAX_SECS: u64 = 60;

/// How far ahead of the end of a key's window, `window_secs` long, its next verification is begun:
/// the last fifth of the window, [`AHEAD_MAX_SECS`] at most; none for a window under 5 s.
///
/// Why these: a verification took 2.55 s on H100 TDX, its two documents fetched in turn (1.43 and
/// 1.12 s, Engine's hardware runs of 2026-10-17 and 18), and takes the longer of the two since they
/// are fetched at once: a minute is some forty of them. A key in steady use is then
/// verified every 240 s instead of every 300 s by default, one quote of its TD more every 20
/// minutes; a proxy without requests begins none.
pub fn ahead_lead_secs(window_secs: u64) -> u64 {
    (window_secs / 5).min(AHEAD_MAX_SECS)
}

/// One model's verifications: the one whose key is handed out or waited for, and the one begun
/// ahead of that key's end while it is still handed out ([`Reuse::key_ahead`]).
struct Slot {
    current: Arc<Verification>,
    /// Begun ahead of `current`'s key's end: once its key is there and may be reused, it takes
    /// that one's place; once `current`'s key no longer holds, whoever needs a key waits for it.
    /// `None`: none begun, or it ended without a key in place.
    ahead: Option<Arc<Verification>>,
    /// True once a verification was begun ahead of `current`'s key's end: one per key at most.
    ahead_begun: bool,
}

impl Slot {
    fn of(current: Arc<Verification>) -> Self {
        Slot {
            current,
            ahead: None,
            ahead_begun: false,
        }
    }

    /// True when `current` holds `key`.
    fn holds(&self, key: &Arc<Verified>) -> bool {
        matches!(self.current.get(), Some(Ok(held)) if Arc::ptr_eq(held, key))
    }

    /// Begins the verification ahead of the end of `current`'s key, when that key is reused,
    /// in the lead of its window ([`Verified::ahead_due`]), and none was begun for it.
    fn begin_ahead(
        &mut self,
        model: &str,
        now: u64,
        mono: Duration,
        max_age_secs: u64,
    ) -> Option<Ahead> {
        let of = match self.current.get() {
            Some(Ok(key)) if !self.ahead_begun && key.ahead_due(now, mono, max_age_secs) => {
                key.clone()
            }
            _ => return None,
        };
        let cell = Arc::new(Verification::new());
        self.ahead = Some(cell.clone());
        self.ahead_begun = true;
        Some(Ahead {
            model: model.to_string(),
            cell,
            of,
        })
    }

    /// The verification begun ahead takes `current`'s place.
    fn promote(&mut self) {
        if let Some(ahead) = self.ahead.take() {
            self.current = ahead;
            self.ahead_begun = false;
        }
    }

    /// Once the verification begun ahead has ended: its key takes the place of the one in use
    /// if it may be reused now and for longer ([`takes_over`]); a refusal of its documents
    /// ([`KeyRefusal::Unverified`]) ends the key in use too, and the next request verifies on its
    /// path; any other outcome is let go, and the key in use holds until its own end, no
    /// further. It was begun for `current`'s key: nothing else sets `ahead`.
    fn settle(&mut self, now: u64, mono: Duration, max_age_secs: u64) {
        let Some(ahead) = &self.ahead else {
            return;
        };
        let current = match self.current.get() {
            Some(Ok(key)) => Some(key),
            _ => None,
        };
        match ahead.get() {
            None => {}
            Some(Ok(key)) if takes_over(key, current, now, mono, max_age_secs) => self.promote(),
            Some(Err(KeyRefusal::Unverified { .. })) => {
                if let Some(key) = current {
                    key.end(now);
                }
                *self = Slot::of(Arc::new(Verification::new()));
            }
            Some(_) => self.ahead = None,
        }
    }
}

/// True when `new`, verified ahead of `old`'s end, takes its place: it may be reused now, and is
/// reused past `old`'s end. One that ends no later (its evidence bound by the same deadline: a
/// collateral, a GPU verdict) is let go, else each key verified ahead would be due ahead at once,
/// and the node asked again and again for nothing.
fn takes_over(
    new: &Verified,
    old: Option<&Arc<Verified>>,
    now: u64,
    mono: Duration,
    max_age_secs: u64,
) -> bool {
    new.reusable_at(now, mono, max_age_secs)
        && old.is_none_or(|old| new.valid_until_unix > old.valid_until_unix)
}

/// A verification begun ahead of a key's end ([`Reuse::key_ahead`]), to run with [`Reuse::refresh`]
/// off the request's path. Dropped without being run, it is run by the first request that needs a
/// key once the key in use no longer holds, as any verification it waits for.
pub struct Ahead {
    model: String,
    cell: Arc<Verification>,
    /// The key in use when it was begun.
    of: Arc<Verified>,
}

/// The verified keys this proxy reuses, one per model, each while it holds
/// ([`valid_until`], [`Verified::reusable_at`]). A request for a model whose key holds gets it
/// under a lock held for a map's lookup, never across the network. Without one, the requests
/// there at once share one verification: one key document, one collateral, one check.
/// The window is checked when a key is handed out and again when a
/// question is sealed to it ([`Self::seal`]). A key in use is verified again ahead of its end,
/// off the requests' path, when a request comes in the lead of its window ([`Self::key_ahead`]),
/// or without one where [`Self::warm_keys`] is set. One verification per model runs at a time,
/// whether begun ahead or on a request's path.
pub struct Reuse {
    max_age_secs: u64,
    /// The wall clock, for the evidence's deadlines, which are dates.
    wall: WallClock,
    /// A monotonic clock, for the age: a wall clock set back does not lengthen it.
    mono: MonoClock,
    verifications: std::sync::Mutex<BTreeMap<String, Slot>>,
    /// The connection to the gateway kept open between requests ([`Self::keep_warm`]).
    warm: Warm,
    /// Keys verified ahead of the questions ([`Self::warm_keys`]): how often the keys held are
    /// looked at, and how long one such verification may take. `None`: off.
    ahead_of_questions: Option<(Duration, Duration)>,
}

/// What a request finds for its model: a key it may be sealed to now, or the verification to
/// wait for.
enum Found {
    Held(Lease, Option<Ahead>),
    Wait(Arc<Verification>),
}

// ── The connection to the gateway, kept open between requests ─────────

/// The pool's idle timeout ([`gateway_client`]): a connection idle this long is closed here, before
/// nginx closes it (`keepalive_timeout`, 75 s by default; deploy/nginx/x0ne-service.conf sets
/// none), so that no request is written to a connection nginx is closing.
pub const POOL_IDLE: Duration = Duration::from_secs(60);

/// How long a connection to the gateway stays idle before the proxy uses it to keep it open
/// ([`Reuse::keep_warm`]): under [`POOL_IDLE`].
pub const WARM_EVERY: Duration = Duration::from_secs(45);

/// How long after a client's last request the connection is kept open: the default age of a key
/// (`DEFAULT_KEY_MAX_AGE_SECS`). Past it, nothing is sent.
pub const WARM_FOR: Duration = Duration::from_secs(300);

/// The most of a `GET /healthz` answer read; the rest closes the connection.
const WARM_MAX_BODY: usize = 4096;

/// How often the keys held are looked at for one in the lead of its window
/// ([`Reuse::warm_keys`]): well under the lead of a default key, 60 s.
pub const KEYS_EVERY: Duration = Duration::from_secs(5);

/// How long a verification ahead of the questions may take, its fetches included: a key
/// document took 1.43 s and a collateral 1.12 s on H100 TDX (2026-10-17 and 18), asked at once.
pub const WARM_KEY_TIMEOUT: Duration = Duration::from_secs(10);

/// The state of [`Reuse::keep_warm`].
#[derive(Default)]
struct Warm {
    /// `None`: off.
    every_for: Option<(Duration, Duration)>,
    state: std::sync::Mutex<WarmState>,
}

#[derive(Default)]
struct WarmState {
    /// When a client's request last began or ended.
    last_client: Option<std::time::Instant>,
    /// When the connection last carried anything: a client's request, or a `GET /healthz`.
    last_wire: Option<std::time::Instant>,
    /// Client requests in flight.
    busy: usize,
    /// True while a task keeps the connection open.
    running: bool,
}

/// A client's request in flight ([`Proxy::in_flight`]): no `GET /healthz` is sent meanwhile.
struct InFlight(Option<Arc<Proxy>>);

impl Drop for InFlight {
    fn drop(&mut self) {
        if let Some(p) = &self.0 {
            let mut s = p.reuse.warm.lock();
            let now = std::time::Instant::now();
            s.busy = s.busy.saturating_sub(1);
            s.last_client = Some(now);
            s.last_wire = Some(now);
        }
    }
}

impl Warm {
    fn lock(&self) -> std::sync::MutexGuard<'_, WarmState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Reuse {
    /// Keys are reused up to `max_age_secs` after their verification; 0: never.
    pub fn new(max_age_secs: u64) -> Self {
        let origin = std::time::Instant::now();
        Self::with_clocks(max_age_secs, crate::time::now_unix, move || {
            origin.elapsed()
        })
    }

    /// [`Self::new`] on a wall clock other than the system's, for a test; the monotonic clock
    /// follows it, second for second.
    pub fn with_clock(max_age_secs: u64, clock: impl Fn() -> u64 + Send + Sync + 'static) -> Self {
        let clock = Arc::new(clock);
        let wall = clock.clone();
        Self::with_clocks(
            max_age_secs,
            move || wall(),
            move || Duration::from_secs(clock()),
        )
    }

    /// [`Self::new`] on a wall clock and a monotonic clock of the test's.
    pub fn with_clocks(
        max_age_secs: u64,
        wall: impl Fn() -> u64 + Send + Sync + 'static,
        mono: impl Fn() -> Duration + Send + Sync + 'static,
    ) -> Self {
        Reuse {
            max_age_secs,
            wall: Box::new(wall),
            mono: Box::new(mono),
            verifications: std::sync::Mutex::default(),
            warm: Warm::default(),
            ahead_of_questions: None,
        }
    }

    /// Verifies keys ahead of the questions ([`Proxy::warm_keys`]): looked at `every`,
    /// one verification `within` at most, by [`KeySource::key_if_up`] alone, once per key.
    /// Off unless set, and where keys are reused for none.
    #[must_use]
    pub fn warm_keys(mut self, every: Duration, within: Duration) -> Self {
        self.ahead_of_questions = (self.max_age_secs > 0).then_some((every, within));
        self
    }

    /// Keeps the proxy's connection to the gateway open between a client's requests:
    /// while a request ended less than `for_` ago and none is in flight, a connection idle for
    /// `every` carries a `GET /healthz` (`Proxy::keep_warm`). Off unless set; the proxy's
    /// binary sets [`WARM_EVERY`] and [`WARM_FOR`].
    #[must_use]
    pub fn keep_warm(mut self, every: Duration, for_: Duration) -> Self {
        self.warm.every_for = Some((every, for_));
        self
    }

    pub fn max_age_secs(&self) -> u64 {
        self.max_age_secs
    }

    /// The model's key: the one held if it may be reused now, else the outcome of the one
    /// verification that runs, begun here if none does (the one begun ahead of the held key's
    /// end, when one was). A refusal is kept for nobody: the next request verifies again.
    /// Whoever waited for a verification gets its key even when that key holds for nobody after
    /// them (an age of 0), as a request that verified for itself did; but only while its
    /// evidence holds. Nothing is begun ahead here: [`Self::key_ahead`] does.
    pub async fn key(&self, source: &dyn KeySource, model: &str) -> Result<Lease, KeyRefusal> {
        self.lease(source, model, false)
            .await
            .map(|(lease, _)| lease)
    }

    /// [`Self::key`], and, when the key held is in the lead of its window ([`Verified::ahead_due`])
    /// and none was begun for it, the verification to run ahead of its end, off this request's
    /// path ([`Self::refresh`]). The request is sealed to the key held meanwhile, within its own
    /// window: nothing begun ahead lengthens it.
    pub async fn key_ahead(
        &self,
        source: &dyn KeySource,
        model: &str,
    ) -> Result<(Lease, Option<Ahead>), KeyRefusal> {
        self.lease(source, model, true).await
    }

    /// Runs a verification begun ahead ([`Self::key_ahead`]), and puts its key in place of the
    /// one in use once it may be reused. A refusal of the gateway (an error status, unreachable)
    /// leaves the key in use until its own end, and no other verification is begun ahead of it:
    /// past its end the next request verifies on its path, as when nothing was begun ahead. A
    /// refusal of the documents (they do not verify) ends the key in use at once: what a
    /// verification sees now is not overridden by an older one.
    pub async fn refresh(&self, source: &dyn KeySource, ahead: Ahead) {
        let outcome = ahead
            .cell
            .get_or_init(|| self.verify(source, &ahead.model))
            .await
            .clone();
        self.refreshed(&ahead, outcome);
    }

    /// The models of `models` whose key held is in the lead of its window, none begun ahead of
    /// its end and none asked for it without a request yet: to run with
    /// [`Self::refresh_if_up`]. A model without a key held has none.
    pub fn begin_ahead(&self, models: &[String]) -> Vec<Ahead> {
        let mut all = self
            .verifications
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (now, mono) = ((self.wall)(), (self.mono)());
        let mut begun = Vec::new();
        for model in models {
            let Some(slot) = all.get_mut(model) else {
                continue;
            };
            slot.settle(now, mono, self.max_age_secs);
            let asked = matches!(slot.current.get(), Some(Ok(key))
                if key.asked_if_up.load(std::sync::atomic::Ordering::SeqCst));
            if asked {
                continue;
            }
            if let Some(ahead) = slot.begin_ahead(model, now, mono, self.max_age_secs) {
                ahead
                    .of
                    .asked_if_up
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                begun.push(ahead);
            }
        }
        begun
    }

    /// Runs a verification begun without a request through the ask that starts no node,
    /// `within` at most, settled as [`Self::refresh`]. Not served: nothing is put in place, and
    /// a request in the key's lead begins its own; `503 node_not_up` also ends the key's reuse.
    pub async fn refresh_if_up(&self, source: &dyn KeySource, ahead: Ahead, within: Duration) {
        let Some(ask) = source.key_if_up(&ahead.model) else {
            self.let_go(&ahead);
            return;
        };
        let run = || async move {
            match self.verify_if_up(ask, within).await {
                Ok(key) => Ok(Ok(key)),
                Err(refused @ KeyRefusal::Unverified { .. }) => Ok(Err(refused)),
                Err(KeyRefusal::Gateway(refusal)) => Err(refusal),
                Err(KeyRefusal::Unreached(said)) => Err(own(502, "gateway_unreachable", &said)),
            }
        };
        let refusal = match ahead.cell.get_or_try_init(run).await.cloned() {
            Ok(outcome) => return self.refreshed(&ahead, outcome),
            Err(refusal) => refusal,
        };
        self.let_go(&ahead);
        let until = ahead.of.valid_until_unix;
        let said = if node_not_up(&refusal) {
            self.forget(&ahead.model, &ahead.of);
            "no node of the model serves now (node_not_up), asked ahead of the key's end without \
             a request: the key held is reused no more, the next request verifies on its path"
                .to_string()
        } else {
            format!(
                "a verification ahead of the key's end, asked without a request, was not served \
                 ({}); the key in use holds until {until}, no further, and a request in the \
                 lead of its window begins its own",
                not_served(&refusal)
            )
        };
        say!(
            "{} proxy model={} {said}",
            crate::time::rfc3339(crate::time::now_unix()),
            ahead.model
        );
    }

    /// A verification begun ahead that put no outcome in place is let go, if no request waits
    /// for it: a request in the lead of the key's window may begin its own.
    fn let_go(&self, ahead: &Ahead) {
        let mut all = self
            .verifications
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(slot) = all.get_mut(&ahead.model) {
            if slot
                .ahead
                .as_ref()
                .is_some_and(|cell| Arc::ptr_eq(cell, &ahead.cell) && cell.get().is_none())
            {
                slot.ahead = None;
                slot.ahead_begun = false;
            }
        }
    }

    /// Verifies `model`'s key before any request, through the ask that starts no node, `within`
    /// at most; a request that comes meanwhile waits for it. Anything but a key puts nothing in
    /// place and is told to no request: that one verifies on its own path.
    pub async fn verify_at_start(&self, source: &dyn KeySource, model: &str, within: Duration) {
        let Some(ask) = source.key_if_up(model) else {
            return;
        };
        let cell = {
            let mut all = self
                .verifications
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if all.contains_key(model) {
                return;
            }
            let cell = Arc::new(Verification::new());
            all.insert(model.to_string(), Slot::of(cell.clone()));
            cell
        };
        let mut ran = false;
        let run = || {
            ran = true;
            async move { self.verify_if_up(ask, within).await.map(Ok) }
        };
        let outcome = cell.get_or_try_init(run).await.cloned();
        // A request's own verification got there first: its outcome is that request's to say.
        if !ran {
            return;
        }
        let (now, mono) = ((self.wall)(), (self.mono)());
        let said = match outcome {
            Ok(Ok(key)) if key.reusable_at(now, mono, self.max_age_secs) => format!(
                "the key is verified ahead of the first request; it is reused until {}",
                key.valid_until_unix
            ),
            Ok(_) => "the key verified ahead of the first request is reused for none; the \
                      first request verifies on its path"
                .to_string(),
            Err(KeyRefusal::Unverified { why, .. }) => format!(
                "no key is held ahead of the first request: {why}; the first request verifies \
                 on its path"
            ),
            Err(KeyRefusal::Gateway(r)) => format!(
                "no key is held ahead of the first request ({}); the first request verifies on \
                 its path",
                not_served(&r)
            ),
            Err(KeyRefusal::Unreached(said)) => format!(
                "no key is held ahead of the first request ({said}); the first request verifies \
                 on its path"
            ),
        };
        say!(
            "{} proxy model={model} {said}",
            crate::time::rfc3339(crate::time::now_unix())
        );
    }

    /// One verification through an ask that starts no node, `within` at most, its fetches and
    /// its judging included: past it the ask is dropped, and said not served in time. No
    /// timeout ends a call that blocks in place: [`Attested`]'s ask reads and writes no file.
    async fn verify_if_up(
        &self,
        ask: Fut<'_, Result<Box<dyn TdKey>, KeyRefusal>>,
        within: Duration,
    ) -> Result<Arc<Verified>, KeyRefusal> {
        match tokio::time::timeout(within, ask).await {
            Ok(key) => Ok(self.judged(key?)),
            Err(_) => Err(KeyRefusal::Gateway(unanswered(within))),
        }
    }

    /// What a verification begun ahead of a key's end came to ([`Self::refresh`],
    /// [`Self::refresh_if_up`]): the slot settled, the key it was begun for ended if the
    /// documents did not verify, and one line.
    fn refreshed(&self, ahead: &Ahead, outcome: Result<Arc<Verified>, KeyRefusal>) {
        let (now, mono) = ((self.wall)(), (self.mono)());
        {
            let mut all = self
                .verifications
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(slot) = all.get_mut(&ahead.model) {
                slot.settle(now, mono, self.max_age_secs);
            }
        }
        // The key it was begun for ends too if the slot no longer holds it (forgotten meanwhile,
        // its place taken by this verification: `settle` sees no verification ahead then).
        if let Err(KeyRefusal::Unverified { .. }) = &outcome {
            ahead.of.end(now);
        }
        let until = ahead.of.valid_until_unix;
        let said = match outcome {
            Ok(key) if takes_over(&key, Some(&ahead.of), now, mono, self.max_age_secs) => format!(
                "the key is verified again ahead of the end of the one in use (until {until}); \
                 the new one is reused until {}",
                key.valid_until_unix
            ),
            Ok(key) => format!(
                "a key verified ahead of the end of the one in use is not reused past it (until \
                 {}); that one holds until {until}, no further, then the next request verifies \
                 again",
                key.valid_until_unix
            ),
            // Its `why` only, as `verified_key` logs: the detail may carry the gateway's words.
            Err(KeyRefusal::Unverified { why, .. }) => format!(
                "a verification ahead of the key's end was refused: {why}; the key it was begun \
                 for is no longer used, the next request verifies again"
            ),
            Err(KeyRefusal::Gateway(r)) => format!(
                "a verification ahead of the key's end was not served ({}); the key in use \
                 holds until {until}, no further, then the next request verifies again",
                not_served(&r)
            ),
            Err(KeyRefusal::Unreached(said)) => format!(
                "a verification ahead of the key's end was not served ({said}); the key in use \
                 holds until {until}, no further, then the next request verifies again"
            ),
        };
        say!(
            "{} proxy model={} {said}",
            crate::time::rfc3339(crate::time::now_unix()),
            ahead.model
        );
    }

    /// One verification of the model's key, its windows counted from when its evidence was
    /// judged.
    async fn verify(
        &self,
        source: &dyn KeySource,
        model: &str,
    ) -> Result<Arc<Verified>, KeyRefusal> {
        Ok(self.judged(source.key(model).await?))
    }

    /// A key its source just verified, with its windows.
    fn judged(&self, key: Box<dyn TdKey>) -> Arc<Verified> {
        // Its windows run from when its evidence was judged, before the waits that followed:
        // on this clock, that is as long ago as on the system's.
        let mono = (self.mono)();
        let judged_on = key
            .judged_on()
            .map_or(mono, |at| mono.saturating_sub(at.elapsed()));
        Arc::new(Verified::new(key, self.max_age_secs, judged_on))
    }

    /// What a request for `model` finds now, under the lock, never across the network.
    fn find(&self, model: &str, begin_ahead: bool) -> Found {
        let mut all = self
            .verifications
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (now, mono) = ((self.wall)(), (self.mono)());
        let Some(slot) = all.get_mut(model) else {
            let v = Arc::new(Verification::new());
            all.insert(model.to_string(), Slot::of(v.clone()));
            return Found::Wait(v);
        };
        slot.settle(now, mono, self.max_age_secs);
        match slot.current.get() {
            // Running: wait for it.
            None => return Found::Wait(slot.current.clone()),
            Some(Ok(key)) if key.reusable_at(now, mono, self.max_age_secs) => {
                let lease = Lease {
                    verified: key.clone(),
                    reused: true,
                };
                let ahead = begin_ahead
                    .then(|| slot.begin_ahead(model, now, mono, self.max_age_secs))
                    .flatten();
                return Found::Held(lease, ahead);
            }
            Some(_) => {}
        }
        // The key in use no longer holds, or there is none: the verification begun ahead, if
        // one was, is the one to wait for; else a new one.
        if slot.ahead.is_none() {
            slot.ahead = Some(Arc::new(Verification::new()));
        }
        slot.promote();
        Found::Wait(slot.current.clone())
    }

    async fn lease(
        &self,
        source: &dyn KeySource,
        model: &str,
        begin_ahead: bool,
    ) -> Result<(Lease, Option<Ahead>), KeyRefusal> {
        let (lease, ahead) = self.lease_any(source, model, begin_ahead).await?;
        // A Reuse shared by sources of two TCB policies held, or was verifying, the other's key
        // (twelfth audit, 2026-12-12): forgotten, refused; the next request verifies again.
        if let Some(mode) = source.tcb() {
            let under = lease.verified.key.verified()["tcb"]["policy"].clone();
            if under != mode.as_str() {
                self.forget(model, &lease.verified);
                let under = under.as_str().unwrap_or("none said").to_string();
                return Err(KeyRefusal::unverified(
                    "the key in hand was verified under another TCB policy",
                    format!(
                        "under {under}, asked under {}; the next request verifies again",
                        mode.as_str()
                    ),
                ));
            }
        }
        Ok((lease, ahead))
    }

    /// [`Self::lease`], whatever policy the key was verified under.
    async fn lease_any(
        &self,
        source: &dyn KeySource,
        model: &str,
        begin_ahead: bool,
    ) -> Result<(Lease, Option<Ahead>), KeyRefusal> {
        let verification = match self.find(model, begin_ahead) {
            Found::Held(lease, ahead) => return Ok((lease, ahead)),
            Found::Wait(v) => v,
        };
        // One of those who wait runs it; if that one goes away (its client hung up), another
        // of them does, from the start.
        let verified = verification
            .get_or_init(|| self.verify(source, model))
            .await
            .clone()?;
        // The evidence may have run out while it was fetched and verified (a deadline that
        // passed during a slow collateral): such a key is
        // handed to nobody. The waiters get a refusal, not a verification of their own: a
        // gateway that held the documents back until the evidence ran out could do so again,
        // and the waiters would wait in a loop. Refused at once, each request is answered, and
        // the next one verifies afresh.
        let (now, mono) = ((self.wall)(), (self.mono)());
        if !verified.usable_at(now, mono) {
            self.forget(model, &verified);
            let age = verified.age(mono).unwrap_or_default().as_secs();
            return Err(KeyRefusal::unverified(
                "the node's proof ran out while it was verified",
                format!(
                    "its evidence holds from {} until {}, it is {now}, {age} s after it was \
                     judged by the monotonic clock; the next request verifies again",
                    verified.verified_at_unix, verified.evidence_until_unix
                ),
            ));
        }
        let lease = Lease {
            verified,
            reused: false,
        };
        Ok((lease, None))
    }

    /// Seals `body` to the lease's key if its window still holds now: [`Verified::reusable_at`]
    /// for a key reused, [`Verified::usable_at`] for one its request verified or waited for.
    /// A key past it is not used.
    pub fn seal(
        &self,
        lease: &Lease,
        body: &[u8],
        ikm: &[u8; 32],
    ) -> Result<(Vec<u8>, Box<dyn Opener>), Unsealed> {
        let now = self.holds(lease)?;
        lease.key.seal(body, ikm, now).map_err(Unsealed::Refused)
    }

    /// The wall clock's time if the lease's window holds now, by both clocks
    /// ([`Self::seal`]); [`Unsealed::WindowClosed`] if not.
    pub fn holds(&self, lease: &Lease) -> Result<u64, Unsealed> {
        let (now, mono) = ((self.wall)(), (self.mono)());
        let ended = lease
            .ended_at_unix
            .load(std::sync::atomic::Ordering::SeqCst);
        if ended != 0 {
            return Err(Unsealed::WindowClosed { now, until: ended });
        }
        let (holds, until) = if lease.reused {
            (
                lease.reusable_at(now, mono, self.max_age_secs),
                lease.valid_until_unix,
            )
        } else {
            (lease.usable_at(now, mono), lease.evidence_until_unix)
        };
        if holds {
            Ok(now)
        } else {
            Err(Unsealed::WindowClosed { now, until })
        }
    }

    /// Forgets `key` if it is still the model's: the next request verifies again, or waits for
    /// the verification begun ahead of its end if one runs (one verification per model at a
    /// time). A key verified since stays.
    pub fn forget(&self, model: &str, key: &Arc<Verified>) {
        let mut all = self
            .verifications
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let Some(slot) = all.get_mut(model) else {
            return;
        };
        slot.settle((self.wall)(), (self.mono)(), self.max_age_secs);
        if !slot.holds(key) {
            return;
        }
        if slot.ahead.as_ref().is_some_and(|a| a.get().is_none()) {
            slot.promote();
        } else {
            all.remove(model);
        }
    }
}

/// A refusal the gateway sent, handed back to the local client: its status, and its words and
/// code as [`crate::say`] lets them through.
#[derive(Debug, Clone)]
pub struct Relayed {
    pub status: u16,
    pub retry_after: Option<String>,
    pub body: Vec<u8>,
}

#[derive(Debug, Clone)]
pub enum KeyRefusal {
    /// The gateway did not serve the key document (bad API key, payment, quota, node starting).
    Gateway(Relayed),
    /// No answer came from the gateway: this proxy's own sentence on it, no word of another
    /// machine's in it.
    Unreached(String),
    /// The key did not verify: nothing is sealed, nothing is sent. `why` is a
    /// sentence for the person who reads the refusal, `next` what to do about it where that is
    /// known, `detail` the verifier's, code included.
    Unverified {
        why: &'static str,
        next: Option<&'static str>,
        detail: String,
    },
}

impl KeyRefusal {
    fn unverified(why: &'static str, detail: impl Into<String>) -> Self {
        KeyRefusal::Unverified {
            why,
            next: None,
            detail: detail.into(),
        }
    }

    /// The reference the pins name was not admitted, for a question.
    fn of_the_reference(e: crate::release::NotAdmitted) -> Self {
        KeyRefusal::Unverified {
            why: "the reference your pins name was refused",
            next: e.lacks_fresh_quorum.then_some(PROOF_TOO_OLD),
            detail: e.detail,
        }
    }
}

/// What to do when the node runs another image than the pinned one: it does at every send, and
/// the choice of the image is the user's, not the proxy's.
const ANOTHER_IMAGE: &str = "Sending it again will not help. If x0ne has announced a new image, \
     write its pins and restart x0ne-proxy. If not, stop here and tell x0ne";

/// What to do when a question is refused for its log proof alone, too old here: the gateway is
/// asked for a newer one once a minute at most (`PROOF_ASK_REFUSED_SECS`).
const PROOF_TOO_OLD: &str = "The log proof in your pins is too old and x0ne-proxy got no newer \
     one. Wait a minute and send again. If it is refused again, write new pins and restart \
     x0ne-proxy";

/// The same at the start, said before the model and the verifier's detail.
const NOT_STARTED: &str = "x0ne-proxy did not start: the log proof in your pins is too old and \
     the gateway gave none it can use. Write new pins from the pins.json of x0ne's chat page, then \
     start x0ne-proxy again.";

impl From<crate::release::Refused> for KeyRefusal {
    fn from(r: crate::release::Refused) -> Self {
        let why = if r.step == "gpu" && claims_of_another_version(&r.detail) {
            "NVIDIA's verdict on the node's GPU is not in the version this proxy requires (claims \
             4.0): the node runs an older image, or this proxy is out of date"
        } else {
            why_refused(r.step)
        };
        KeyRefusal::Unverified {
            why,
            next: (r.step == "measurement").then_some(ANOTHER_IMAGE),
            detail: r.detail,
        }
    }
}

/// The GPU was refused for the version its claims name, or for naming none: x0ne-infer's
/// `nras.rs`, 2026-12-23. The nodes of x0ne-cvm 0.2.16 and before ask NVIDIA for claims 3.0.
fn claims_of_another_version(detail: &str) -> bool {
    detail
        .strip_prefix("verify_key: gpu: NRAS: per-GPU token GPU-")
        .and_then(|rest| rest.split_once(": "))
        .is_some_and(|(gpu, claim)| {
            gpu.bytes().all(|b| b.is_ascii_digit())
                && claim.starts_with("x-nvidia-gpu-claims-version is ")
        })
}

/// What a step of `verify_key` (x0ne-sdk `attest::Refusal`) means to the
/// person who pinned the node; the step's code stays in the detail.
fn why_refused(step: &str) -> &'static str {
    match step {
        "measurement" => "the node does not run the image your pins name",
        "binding" => "the node's proof was not made for this request (old or replayed)",
        "quote" => "the node's proof does not chain to the hardware root this proxy trusts",
        "revocation" => {
            "a certificate of the node's proof is revoked, or Intel's revocation list is unusable"
        }
        "tcb" => "the node's platform is not at a security level this proxy accepts",
        "gpu" => "the node's GPU evidence did not verify",
        "session" => "the node's session does not fit this request (it expires, or another mode)",
        "document" => "the node's key document is malformed",
        "schema" => "the node's key document is of a format this proxy does not read",
        "key" => "a field of the node's key document does not read (its key, its session or its GPU evidence)",
        _ => "the node's proof did not verify",
    }
}

/// This proxy's own word on an ask ahead of a question, in the shape of the gateway's refusals:
/// it is logged by its code, and handed to no client.
fn own(status: u16, code: &str, message: &str) -> Relayed {
    Relayed {
        status,
        retry_after: None,
        body: json!({ "error": { "message": message, "type": "x0ne_proxy_refusal",
            "param": null, "code": code } })
        .to_string()
        .into_bytes(),
    }
}

/// [`own`]: an ask ahead of a question that got no answer `within`.
fn unanswered(within: Duration) -> Relayed {
    let message = format!("no answer within {} ms", within.as_millis());
    own(504, "no_answer_in_time", &message)
}

/// True for the gateway's `503 node_not_up`: no node of the model serves now, and the ask that
/// starts nothing started none.
fn node_not_up(r: &Relayed) -> bool {
    r.status == 503
        && serde_json::from_slice::<Value>(&r.body)
            .is_ok_and(|v| v["error"]["code"] == "node_not_up")
}

/// Where a model's verified key comes from: one verification per call ([`Reuse`] decides
/// when one is due).
pub trait KeySource: Send + Sync {
    /// The key a question is sealed to. The gateway may start the model's node for this ask,
    /// and hold its answer while it starts.
    fn key<'a>(&'a self, model: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>>;

    /// The same verification, asked so that the gateway starts nothing and waits for nothing:
    /// what is asked ahead of a question. `None`: no such ask, and [`Self::key`] is
    /// never asked in its place.
    fn key_if_up<'a>(
        &'a self,
        _model: &'a str,
    ) -> Option<Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>>> {
        None
    }

    /// The TCB policy its keys are verified under, when it says one: [`Reuse`] hands a key
    /// verified under another to nobody.
    fn tcb(&self) -> Option<x0ne_sdk::TcbMode> {
        None
    }

    /// What `model`'s pinned reference was last admitted as here, a release or a rehearsal's
    /// ([`crate::release::kind`]). `None`: this source admitted none.
    fn release_kind(&self, _model: &str) -> Option<crate::release::Kind> {
        None
    }
}

/// The proxy's state. `pins`: model id to its digest (hex), the client's own pin.
pub struct Proxy {
    /// The gateway's base URL, without a trailing slash.
    pub gateway: String,
    pub api_key: String,
    pub pins: BTreeMap<String, String>,
    pub keys: Box<dyn KeySource>,
    /// The verified keys reused, and for how long.
    pub reuse: Reuse,
    pub http: reqwest::Client,
    /// When set, local clients must send it as their bearer.
    pub local_token: Option<String>,
    /// The address listened on: the one `Host` answered, port included ([`authorities`]).
    pub bound: SocketAddr,
    /// True under development anchors: every answer says so.
    pub dev: bool,
    /// Whether a client's automatic retry that names no call is refused ([`RetryGuard`]).
    pub retries: RetryGuard,
}

// ── One reference per client call ────────────────────────────────────────────

/// The header the OpenAI SDKs send with every request: how many times the same call was sent
/// before, `0` on its first sending (openai-python `src/openai/_base_client.py` `_build_headers`,
/// branch main read on 2026-11-26 and releases 1.109.1 and 3.36.0; openai-node 4.104.0
/// `core.js` `buildHeaders`). Both resend a call on their own after a timeout or a lost
/// connection, the same body, and the same headers.
pub const RETRY_COUNT_HEADER: &str = "x-stainless-retry-count";

/// The header by which a client names one call, the same on every sending of it. With it, the
/// request's nonce is derived from it ([`call_nonce`]) instead of drawn at random, so every
/// sending of the call carries one reference and the gateway bills it once at most. It is read
/// here and goes no further: the gateway never gets it.
pub const IDEMPOTENCY_HEADER: &str = "idempotency-key";

/// The longest [`IDEMPOTENCY_HEADER`] taken, in bytes.
pub const MAX_IDEMPOTENCY_KEY: usize = 255;

/// What the key a call's nonce is derived under is for (HKDF's `info`).
const CALL_NONCE_INFO: &[u8] = b"x0ne call nonce v1";

/// The waits before this proxy sends a sealed request again, itself, when the gateway could not
/// be reached and nothing of it left ([`Proxy::sealed`]): two more tries at most.
const UNSENT_RETRIES: [Duration; 2] = [Duration::from_millis(250), Duration::from_millis(500)];

/// True when the request says it is a client's automatic resending of a call it sent before:
/// [`RETRY_COUNT_HEADER`] is there and says anything else than 0, a value that is no integer
/// included. Absent, it is a first sending.
pub fn automatic_retry(headers: &HeaderMap) -> bool {
    headers.get_all(RETRY_COUNT_HEADER).iter().any(|v| {
        let b = v.as_bytes();
        b.is_empty() || !b.iter().all(u8::is_ascii_digit) || b.iter().any(|&d| d != b'0')
    })
}

/// HMAC-SHA256 (RFC 2104), on sha2: what a call's nonce is derived with ([`call_nonce`]).
fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    const BLOCK: usize = 64;
    let mut k = [0u8; BLOCK];
    if key.len() > BLOCK {
        k[..32].copy_from_slice(&Sha256::digest(key)[..]);
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let pad = |b: u8| k.map(|x| x ^ b);
    let inner = Sha256::new()
        .chain_update(pad(0x36))
        .chain_update(message)
        .finalize();
    let outer = Sha256::new()
        .chain_update(pad(0x5c))
        .chain_update(&inner[..])
        .finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&outer[..]);
    out
}

/// The call's [`IDEMPOTENCY_HEADER`], if the request carries one: 1 to
/// [`MAX_IDEMPOTENCY_KEY`] bytes of visible ASCII (0x21 to 0x7e), given once. Anything else is
/// why it is refused: a request that names its call in a way this proxy does not take is not
/// sent as one that names none.
pub fn idempotency_key(headers: &HeaderMap) -> Result<Option<&[u8]>, &'static str> {
    let mut given = headers.get_all(IDEMPOTENCY_HEADER).iter();
    let Some(key) = given.next().map(HeaderValue::as_bytes) else {
        return Ok(None);
    };
    if given.next().is_some() {
        return Err("it is given more than once");
    }
    if key.is_empty() {
        return Err("it is empty");
    }
    if key.len() > MAX_IDEMPOTENCY_KEY {
        return Err("it is longer than 255 bytes");
    }
    if !key.iter().all(|b| (0x21..=0x7e).contains(b)) {
        return Err("it holds something else than visible ASCII (0x21 to 0x7e), a space included");
    }
    Ok(Some(key))
}

/// The nonce of every sending of the call `idempotency_key` names, under `api_key`:
/// HMAC-SHA256(k, idempotency_key), where k = HKDF-SHA256(the API key's secret part, no salt,
/// info `x0ne call nonce v1`, 32 bytes). The same call gives the same nonce, so the same
/// reference ([`crate::wire::reference_of`]), whatever the order its sendings arrive in, the
/// process that sends them, a restart of it or the time between them: nothing is kept here.
///
/// It is the anti-replay and billing reference's input, bound inside the envelope, and nothing
/// else: never a nonce of the AEAD nor of HPKE. Every sending is sealed afresh, under its own
/// ephemeral key (`Proxy::sealed`).
///
/// The gateway holds the API key, so it can derive k: it cannot tell two calls apart from
/// their nonces alone, but it can check a guess of a call's key. Calls stay unlinkable to it
/// only under keys it cannot guess: a random UUID per call.
pub fn call_nonce(api_key: &str, idempotency_key: &[u8]) -> Result<[u8; 32], String> {
    let secret = api_key
        .strip_prefix(crate::wire::KEY_PREFIX)
        .and_then(|rest| rest.split_once('.'))
        .map(|(_, secret)| secret)
        .filter(|secret| !secret.is_empty())
        .ok_or_else(|| "the key file does not hold an x0ne-sk key".to_string())?;
    let prk = x0ne_sdk::hpke::kdf::extract(&[], secret.as_bytes());
    let k = x0ne_sdk::hpke::kdf::expand(&prk[..], CALL_NONCE_INFO, 32)
        .map_err(|_| "HKDF-Expand refused 32 bytes".to_string())?;
    Ok(hmac_sha256(&k, idempotency_key))
}

/// The one rule left of the guard of a client's automatic retries, and it keeps nothing: a
/// request that says it is an automatic retry ([`automatic_retry`]) and names no call
/// ([`IDEMPOTENCY_HEADER`]) is refused before anything is sealed. Its earlier sending may have
/// left, run and been billed, and without a call's name nothing here or at the gateway can tell
/// the two are one call. With the header, a retry is sealed and sent: the gateway refuses the
/// one that is not the first (`already_sent`). `--retry-guard off` turns the rule off.
pub struct RetryGuard {
    on: bool,
}

impl RetryGuard {
    /// On (`on`) or off.
    pub fn new(on: bool) -> Self {
        RetryGuard { on }
    }

    pub fn is_on(&self) -> bool {
        self.on
    }
}

/// The API alone: what a caller that embeds the proxy serves.
pub fn router(p: Arc<Proxy>) -> Router {
    routes(Router::new(), "", p)
}

/// The API and, at `/`, the chat page compiled into this crate ([`crate::page`]): what the
/// `x0ne-proxy` binary serves under `--chat`. One listener, so the page and the API are one origin: the page
/// needs no CORS header, and none is sent.
pub fn router_with_chat(p: Arc<Proxy>) -> Router {
    routes(crate::page::routes(), ", and the chat page at /", p)
}

/// The API's routes, added to those served `beside` it, which the refusal of any other path
/// names (`more`).
fn routes(beside: Router<Arc<Proxy>>, more: &'static str, p: Arc<Proxy>) -> Router {
    beside
        .route("/v1/chat/completions", post(chat))
        .route("/v1/models", get(models))
        .route("/v1/usage", get(usage))
        .fallback(move || async move {
            error(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "not_served",
                format!(
                    "this proxy serves POST /v1/chat/completions, GET /v1/models and \
                     GET /v1/usage only{more}"
                ),
            )
        })
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .layer(axum::middleware::from_fn_with_state(p.clone(), local_only))
        .layer(axum::middleware::map_response(typed))
        .with_state(p)
}

/// Before any route, the page's, the fallback and a wrong method included, and before the body
/// is read: [`Proxy::local`]. Until 2026-12-22 each route asked it, and the fallback did not.
async fn local_only(
    AxState(p): AxState<Arc<Proxy>>,
    asked: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    match p.local(asked.headers()) {
        Ok(()) => next.run(asked).await,
        Err(refusal) => refusal,
    }
}

/// Every answer of the listener, a refusal and the fallback included, says its type is not to
/// be guessed: what holds the gateway's or the node's words is never sniffed into markup.
async fn typed(mut resp: Response) -> Response {
    resp.headers_mut().insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    resp
}

fn refused(code: &str, message: impl Into<String>) -> Response {
    error(StatusCode::BAD_GATEWAY, "x0ne_proxy_refusal", code, message)
}

fn bad(code: &str, message: impl Into<String>) -> Response {
    error(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        code,
        message,
    )
}

/// The gateway's refusal before any sealed byte left (a key not served, the usage page): its
/// status, its body when it is an OpenAI error, its `Retry-After`. After the sealed request left,
/// [`relay_after_send`].
fn relay(r: Relayed) -> Response {
    let status = StatusCode::from_u16(r.status)
        .ok()
        .filter(|s| s.is_client_error() || s.is_server_error())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let shaped = serde_json::from_slice::<Value>(&r.body)
        .ok()
        .filter(|v| v["error"].is_object());
    let mut resp = match shaped {
        // The gateway's words, never as they came: it holds the bearer (`say::refusal`). Said
        // the gateway's, so that none passes for this proxy's own.
        Some(mut v) => {
            crate::say::refusal(&mut v);
            written_by((status, Json(v)).into_response(), FROM_GATEWAY)
        }
        None => error(
            status,
            "x0ne_proxy_refusal",
            "gateway_error",
            format!(
                "the gateway answered HTTP {} without an error body",
                r.status
            ),
        ),
    };
    if let Some(v) = r.retry_after.and_then(|v| retry_after(&v)) {
        resp.headers_mut().insert(header::RETRY_AFTER, v);
    }
    resp
}

/// The header of a refusal whose words another machine wrote and this proxy hands on: who
/// wrote them ([`FROM_GATEWAY`], [`FROM_NODE`]). A refusal in this proxy's own words carries
/// none, and no refusal carries `x0ne-proxy`, which is an answer's word.
pub const RELAYED_HEADER: &str = "x0ne-proxy-relayed";

/// The gateway's words, which nothing signs: said of its usage page too, under `x0ne-proxy`.
pub const FROM_GATEWAY: &str = "from the gateway; not verified";

/// The TD's refusal inside the envelope: opened under the key the question was sealed to, so
/// the node's own word, which no receipt signs.
pub const FROM_NODE: &str = "from the node, sealed; no receipt";

/// `resp`, said to hold the words of another machine ([`RELAYED_HEADER`]).
fn written_by(mut resp: Response, from: &'static str) -> Response {
    resp.headers_mut()
        .insert(RELAYED_HEADER, HeaderValue::from_static(from));
    resp
}

/// The gateway's `Retry-After` for the local client: a short line without a secret
/// ([`crate::say::line`]), seconds or a date as it sends them.
fn retry_after(v: &str) -> Option<HeaderValue> {
    HeaderValue::from_str(&crate::say::line(v, 64)).ok()
}

/// The gateway's refusal, its body read within [`ERROR_BODY_MAX`]: a longer one, or
/// one that does not arrive whole, is a refusal without a body ([`relay`] says so).
async fn relayed(r: reqwest::Response) -> Relayed {
    Relayed {
        status: r.status().as_u16(),
        retry_after: r
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string),
        body: capped(r, ERROR_BODY_MAX)
            .await
            .map(|b| b.to_vec())
            .unwrap_or_default(),
    }
}

/// The `Host` values a listener bound to `bound` is asked under: its address and its port as
/// a client writes them, `localhost` for the two addresses that name is, and no port where it
/// is HTTP's own. A `Host` is compared with these as text: none is parsed, so none half read.
pub fn authorities(bound: SocketAddr) -> Vec<String> {
    let address = match bound.ip() {
        std::net::IpAddr::V4(a) => a.to_string(),
        std::net::IpAddr::V6(a) => format!("[{a}]"),
    };
    let named =
        bound.ip() == std::net::Ipv4Addr::LOCALHOST || bound.ip() == std::net::Ipv6Addr::LOCALHOST;
    let names = [Some(address), named.then(|| "localhost".to_string())];
    let mut all = Vec::new();
    for name in names.into_iter().flatten() {
        all.push(format!("{name}:{}", bound.port()));
        if bound.port() == 80 {
            all.push(name);
        }
    }
    all
}

/// True when `a` and `b` are the same bytes, compared as their SHA-256 digests in constant
/// time: two values of one length whatever theirs are. Compared as slices, two lengths that
/// differ were told apart at once (`subtle`), and the time said a secret's length (2026-12-22).
fn same_secret(a: &[u8], b: &[u8]) -> bool {
    use sha2::{Digest, Sha256};
    Sha256::digest(a)[..].ct_eq(&Sha256::digest(b)[..]).into()
}

impl Proxy {
    /// What every answer and `/v1/models` warn of: development anchors, else a pinned model
    /// whose reference was admitted as a rehearsal's. `None` under releases alone.
    fn warning(&self) -> Option<&'static str> {
        let rehearsal = Some(crate::release::Kind::Rehearsal);
        if self.dev {
            Some(DEV_WARNING)
        } else if self
            .pins
            .keys()
            .any(|m| self.keys.release_kind(m) == rehearsal)
        {
            Some(REHEARSAL_WARNING)
        } else {
            None
        }
    }

    /// Who may call the API, of those who may ask this proxy anything ([`local_only`]): who
    /// gives the local token, if one is set.
    fn guard(&self, headers: &HeaderMap) -> Result<(), Response> {
        if let Some(want) = &self.local_token {
            let got = headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("Bearer "))
                .unwrap_or("");
            if !same_secret(got.as_bytes(), want.as_bytes()) {
                return Err(error(
                    StatusCode::UNAUTHORIZED,
                    "invalid_request_error",
                    "local_token",
                    "this proxy asks for its local token as the API key",
                ));
            }
        }
        Ok(())
    }

    /// Who may ask this proxy anything ([`local_only`]): one `Host`, the address it
    /// listens on with its port (a name rebound to the loopback, another port of this machine
    /// and a second `Host` are refused), and, when the request names its page's origin
    /// (`Origin`), this proxy's own. A browser names it with every POST; other clients name none.
    fn local(&self, headers: &HeaderMap) -> Result<(), Response> {
        let mut hosts = headers.get_all(header::HOST).iter();
        let host = match (hosts.next().map(HeaderValue::to_str), hosts.next()) {
            (Some(Ok(host)), None) => host,
            _ => "",
        };
        if !authorities(self.bound)
            .iter()
            .any(|a| a.eq_ignore_ascii_case(host))
        {
            return Err(error(
                StatusCode::FORBIDDEN,
                "invalid_request_error",
                "host_refused",
                "this proxy answers its own loopback address only",
            ));
        }
        // The origin of a page this listener served is `http://` and the `Host` it was asked
        // under, port included: a page of another port of this machine is another origin.
        let own = |origin: &HeaderValue| {
            origin
                .to_str()
                .ok()
                .and_then(|o| o.strip_prefix("http://"))
                .is_some_and(|o| o.eq_ignore_ascii_case(host))
        };
        if !headers.get_all(header::ORIGIN).iter().all(own) {
            return Err(error(
                StatusCode::FORBIDDEN,
                "invalid_request_error",
                "origin_refused",
                "this proxy answers no page of another origin",
            ));
        }
        Ok(())
    }

    /// Has the keys verified ahead of the questions, if [`Reuse::warm_keys`] is set:
    /// each pinned model's now, then each key held in the lead of its window, by one task that
    /// ends with the proxy. To call once, on the runtime; it holds up no request.
    pub fn warm_keys(self: &Arc<Self>) {
        let Some((every, within)) = self.reuse.ahead_of_questions else {
            return;
        };
        let can = |model: &&String| self.keys.key_if_up(model).is_some();
        let models: Vec<String> = self.pins.keys().filter(can).cloned().collect();
        if models.is_empty() {
            return;
        }
        for model in models.clone() {
            let p = self.clone();
            tokio::spawn(async move { p.reuse.verify_at_start(&*p.keys, &model, within).await });
        }
        let proxy = Arc::downgrade(self);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(every).await;
                let Some(p) = proxy.upgrade() else {
                    return;
                };
                for ahead in p.reuse.begin_ahead(&models) {
                    let p = p.clone();
                    tokio::spawn(async move {
                        p.reuse.refresh_if_up(&*p.keys, ahead, within).await;
                    });
                }
            }
        });
    }

    /// Notes a client's request until the guard is dropped, and has a task keep the connection
    /// to the gateway open after it, if [`Reuse::keep_warm`] is set and none does.
    fn in_flight(self: &Arc<Self>) -> InFlight {
        let Some((every, for_)) = self.reuse.warm.every_for else {
            return InFlight(None);
        };
        let mut s = self.reuse.warm.lock();
        s.last_client = Some(std::time::Instant::now());
        s.busy += 1;
        if !s.running {
            s.running = true;
            let p = self.clone();
            tokio::spawn(async move { p.keep_warm(every, for_).await });
        }
        InFlight(Some(self.clone()))
    }

    /// While a client's request ended less than `for_` ago, sends `GET /healthz` on a
    /// connection idle for `every`: the one the next request takes, which then needs no TCP or
    /// TLS handshake (2 round trips: nginx resumes no TLS session). It carries
    /// nothing of a client's and no API key: the client sends none unless told
    /// ([`gateway_client`]). Its answer is read, 4 KiB at most, and dropped. Nothing is sent while
    /// a request is in flight, and nothing once `for_` has passed.
    async fn keep_warm(&self, every: Duration, for_: Duration) {
        loop {
            let wait = {
                let mut s = self.reuse.warm.lock();
                let quiet = s.last_client.map_or(Duration::MAX, |t| t.elapsed());
                if s.busy == 0 && quiet >= for_ {
                    s.running = false;
                    return;
                }
                if s.busy > 0 {
                    every
                } else {
                    every.saturating_sub(s.last_wire.map_or(Duration::MAX, |t| t.elapsed()))
                }
            };
            if !wait.is_zero() {
                tokio::time::sleep(wait).await;
                continue;
            }
            let sent = match gateway_at(&self.gateway, "/healthz") {
                Ok(url) => {
                    let ask = self.http.get(url).timeout(Duration::from_secs(10));
                    ask.send().await.ok()
                }
                // No base, no request: said where a question is refused.
                Err(_) => None,
            };
            if let Some(mut r) = sent {
                let mut read = 0;
                while let Ok(Some(chunk)) = r.chunk().await {
                    read += chunk.len();
                    if read > WARM_MAX_BODY {
                        break;
                    }
                }
            }
            self.reuse.warm.lock().last_wire = Some(std::time::Instant::now());
        }
    }

    /// The model's key, verified here or reused while it holds ([`Reuse`]); or the refusal to
    /// hand back: nothing is sealed before this passes. When the key reused is near its end,
    /// its next verification is run on a task of its own ([`Reuse::key_ahead`]): this request
    /// does not wait for it.
    async fn verified_key(self: &Arc<Self>, model: &str) -> Result<Lease, Response> {
        match self.reuse.key_ahead(&*self.keys, model).await {
            Ok((lease, ahead)) => {
                if let Some(ahead) = ahead {
                    let p = self.clone();
                    tokio::spawn(async move { p.reuse.refresh(&*p.keys, ahead).await });
                }
                Ok(lease)
            }
            Err(KeyRefusal::Gateway(r)) => {
                log(model, r.status, &not_served(&r));
                Err(relay(r))
            }
            Err(KeyRefusal::Unreached(said)) => {
                log(model, 502, "gateway unreachable; the question was not sent");
                Err(refused(
                    "gateway_unreachable",
                    format!("{said}. The question was not sent"),
                ))
            }
            Err(KeyRefusal::Unverified { why, next, detail }) => {
                log(model, 502, &format!("{why}; nothing sealed"));
                // The verifier's detail quotes what the gateway sent: bounded, and cleaned
                // where every refusal is made (`wire::error`).
                let detail = crate::say::line(&detail, crate::say::QUOTED_MAX);
                let next = next.map_or_else(String::new, |n| format!(". {n}"));
                Err(refused(
                    "td_key_refused",
                    format!("{why}; the question was not sent{next} ({detail})"),
                ))
            }
        }
    }

    /// One question through the sealed path. `call`: the client's name for this call
    /// ([`idempotency_key`]), if it gave one; `retry`: it says it is a client's automatic retry.
    /// `Ok`: the TD's answer, verified, in OpenAI's shape. `Err`: the refusal to hand back.
    async fn complete(
        self: &Arc<Self>,
        mut asked: Value,
        call: Option<&[u8]>,
        retry: bool,
    ) -> Result<Value, Response> {
        let Some(model) = asked["model"].as_str().map(str::to_string) else {
            return Err(bad("model_required", "model: a string"));
        };
        let Some(digest_hex) = self.pins.get(&model) else {
            return Err(error(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                "model_not_pinned",
                format!(
                    "this proxy pins no digest for that model; it pins: {}",
                    self.pins.keys().cloned().collect::<Vec<_>>().join(", ")
                ),
            ));
        };
        let id = crate::wire::key_id(&self.api_key).map_err(|e| refused("api_key", e))?;

        // 0. The call's nonce, when the client names its call: every sending of it carries one
        //    reference. A client's automatic retry that names none is refused, nothing sealed:
        //    the OpenAI SDKs resend on their own a call they gave up waiting for, and the
        //    earlier sending may still run, and be billed.
        let call = call
            .map(|key| call_nonce(&self.api_key, key))
            .transpose()
            .map_err(|e| refused("api_key", e))?;
        if call.is_none() && retry && self.retries.is_on() {
            log(
                &model,
                400,
                &format!(
                    "an automatic retry of the client ({RETRY_COUNT_HEADER} not 0) without \
                     Idempotency-Key; nothing sealed"
                ),
            );
            return Err(retry_without_key());
        }

        // 1. The TD's key, verified here: nothing is sealed before this passes.
        let lease = self.verified_key(&model).await?;
        let outcome = self
            .sealed(&model, digest_hex, id, &lease, &mut asked, call)
            .await;
        // Once the sealed question left, a refusal says too what its key was accepted on: the
        // question went to that node whatever came back (2026-12-12).
        let warned = match &outcome {
            Ok(_) | Err(Unanswered::Unsent(_)) => None,
            Err(_) => tcb_warning_header(&lease.key.verified()),
        };
        let warn = |mut refusal: Response| {
            if let Some(w) = &warned {
                let h = refusal.headers_mut();
                h.insert(TCB_WARNING_HEADER, w.clone());
                // Under development anchors that warning is of a simulated platform's collateral:
                // said, as on an answer (twelfth audit, 2026-12-12).
                if self.dev {
                    h.insert("x0ne-warning", HeaderValue::from_static(DEV_WARNING));
                }
            }
            refusal
        };
        match outcome {
            Ok(answer) => Ok(answer),
            Err(Unanswered::Unsent(r)) => Err(r),
            Err(Unanswered::Unknown(r)) => Err(warn(r)),
            // The gateway's refusal of a nonce it billed, or holds for a request in flight: with
            // a call's name, an earlier sending of this very call. Nothing signs it; it bills
            // nothing more than what the first sending billed, and the client is asked not to
            // resend.
            Err(Unanswered::Relayed {
                relayed,
                reference_hex,
            }) if call.is_some() && duplicate(&relayed).is_some() => {
                let state = duplicate(&relayed).unwrap_or_default();
                log(
                    &model,
                    409,
                    &format!(
                        "already sent under its Idempotency-Key ({state}); billed once at most \
                         ref={reference_hex}"
                    ),
                );
                Err(warn(already_sent(&reference_hex, state)))
            }
            // The TD's refusal of the sealed request before its answer, in clear. A TD refuses
            // so a request sealed to a key it no longer holds (its node restarted since the key
            // was verified, or another node of the model got it), and others too, in the same
            // words. Those words are not signed: a gateway can write them after it kept a real
            // answer and its usage record. So nothing is resent here, ever, where a resend could
            // make a second billable reference, and the answer asks the client not to resend it
            // either ([`not_to_retry`]). The key is forgotten: the next request verifies again.
            Err(Unanswered::Relayed {
                relayed,
                reference_hex,
            }) if refused_before_its_answer(&relayed) => {
                self.reuse.forget(&model, &lease.verified);
                log(
                    &model,
                    502,
                    &format!("refused by the node; {}", not_resent(&reference_hex)),
                );
                Err(warn(node_refused(&reference_hex, call.is_some())))
            }
            // Any other error status after the sealed request left, 429 and 503 included: the
            // gateway's word, which nothing signs, so whether the node ran the request cannot
            // be known here. Its status and code are kept, for the applications that branch on
            // them; it is not resent, and the client is asked not to resend it.
            Err(Unanswered::Relayed {
                relayed,
                reference_hex,
            }) => {
                log(
                    &model,
                    relayed.status,
                    &format!("{}; {}", not_served(&relayed), not_resent(&reference_hex)),
                );
                Err(warn(relay_after_send(
                    relayed,
                    &reference_hex,
                    call.is_some(),
                    FROM_GATEWAY,
                )))
            }
        }
    }

    /// One sending of the question, sealed to `lease`'s key under the call's nonce (`call`,
    /// [`call_nonce`]) or one drawn here, and its reference: the answer once every check passed,
    /// or why there is none. The sealing is fresh whatever the nonce: its ephemeral key is drawn
    /// here for this sending alone. Sent again by this proxy, the same bytes, only while none of
    /// them left: twice at most, after [`UNSENT_RETRIES`].
    async fn sealed(
        self: &Arc<Self>,
        model: &str,
        digest_hex: &str,
        id: &str,
        lease: &Lease,
        asked: &mut Value,
        call: Option<[u8; 32]>,
    ) -> Result<Value, Unanswered> {
        // Where the sealed request goes, made before anything is sealed: a base that is none
        // sends nothing.
        let route = format!("/v2/e2e/chat?model={}", urlencode(model));
        let to = gateway_at(&self.gateway, &route).map_err(|e| {
            log(model, 502, &format!("{e}; nothing sealed"));
            let said = format!("{e}. Nothing was sealed or sent");
            Unanswered::Unsent(no_client_retry(refused("gateway_url", said)))
        })?;
        let session_key = lease.key.session_pubkey();

        // 2. The question, sealed to that key while its window holds, with the reference the
        //    gateway will name.
        let keyed = call.is_some();
        let nonce: [u8; 32] = call.unwrap_or_else(crate::random_bytes);
        let reference = crate::wire::reference_of(id, &nonce);
        let reference_hex = crate::hex(&reference);
        let body = sealed_body(asked, &reference_hex)?;
        // HPKE's ephemeral key, random for this sending: never derived from the call's nonce.
        let ikm: [u8; 32] = crate::random_bytes();
        let (sealed, pending) = self
            .reuse
            .seal(lease, &body, &ikm)
            .map_err(|e| unsealed(model, e))?;
        drop(body);
        let sealed = Bytes::from(sealed);
        // The connection to the gateway is in use from the first sending to the answer read
        // ([`Reuse::keep_warm`]): a request refused before, by this proxy or on its key, sends
        // nothing and keeps nothing warm.
        let _in_flight = self.in_flight();
        // From here the sealed request may have left: every error answer is an outcome this
        // proxy cannot know, logged with its reference and answered so it is not resent.
        let unknown = |status: u16, code: &str, cause: String| {
            Unanswered::Unknown(after_send(
                model,
                &reference_hex,
                keyed,
                status,
                code,
                cause,
            ))
        };

        // 3. Through the gateway, which cannot open it.
        let mut waits = UNSENT_RETRIES.iter();
        let r = loop {
            let sent = self
                .http
                .post(to.clone())
                .bearer_auth(&self.api_key)
                .header(reqwest::header::CONTENT_TYPE, MEDIA_TYPE_REQUEST)
                .header(crate::wire::NONCE_HEADER, crate::hex(&nonce))
                .timeout(ANSWER_TIMEOUT)
                .body(sealed.clone())
                .send()
                .await;
            match sent {
                Ok(r) => break r,
                // No connection, so no byte of the sealed request left (reqwest 0.12.28
                // `Error::is_connect`: the connector failed, by name resolution, TCP or TLS,
                // the connect timeout included). Sent again here, the same bytes, so that a
                // client need not; then refused, and not to be resent by the client either.
                Err(e) if e.is_connect() => {
                    let Some(wait) = waits.next() else {
                        let tries = UNSENT_RETRIES.len() + 1;
                        log(
                            model,
                            502,
                            &format!("gateway unreachable, {tries} tries; nothing sent"),
                        );
                        return Err(Unanswered::Unsent(no_client_retry(refused(
                            "gateway_unreachable",
                            format!(
                                "the gateway is unreachable: {}. Nothing was sent; this proxy \
                                 tried {tries} times",
                                e.without_url()
                            ),
                        ))));
                    };
                    log(
                        model,
                        502,
                        "gateway unreachable; nothing sent; this proxy tries again",
                    );
                    tokio::time::sleep(*wait).await;
                    self.reuse.holds(lease).map_err(|e| unsealed(model, e))?;
                }
                Err(e) => {
                    let cause = format!(
                        "the connection to the gateway failed once the sealed request was sent: \
                         {}",
                        e.without_url()
                    );
                    return Err(unknown(502, "gateway_connection_lost", cause));
                }
            }
        };
        // One value or none: a header sent twice is two words, and neither is taken.
        let header_of = |name: &str| {
            let mut all = r.headers().get_all(name).iter();
            let one = all.next().filter(|_| all.next().is_none())?;
            one.to_str().ok().map(str::to_string)
        };
        let (media, record_header, named, node, attestation) = (
            header_of("content-type"),
            header_of(RECORD_HEADER),
            header_of(REFERENCE_HEADER),
            header_of("x0ne-node"),
            header_of("x0ne-attestation"),
        );
        if r.status() != reqwest::StatusCode::OK {
            // Logged by the caller, which hands it back.
            return Err(Unanswered::Relayed {
                relayed: relayed(r).await,
                reference_hex,
            });
        }
        if media.as_deref() != Some(MEDIA_TYPE_RESPONSE) {
            return Err(unknown(
                502,
                "not_sealed",
                "the gateway answered 200 with something else than a sealed answer".into(),
            ));
        }
        // Within what a TD seals at most: past it, as cut short, nothing of it is opened.
        let bytes = match capped(r, SEALED_MAX).await {
            Ok(bytes) => bytes,
            Err(_) => {
                return Err(unknown(
                    502,
                    "gateway_read",
                    "the sealed answer did not arrive whole".into(),
                ))
            }
        };
        if named.as_deref() != Some(reference_hex.as_str()) {
            return Err(unknown(
                502,
                "reference_refused",
                "the gateway named another reference than this request's".into(),
            ));
        }

        // 4. The answer, opened here, and its receipt under the attested key.
        let (answer, checked) = pending
            .open_verified(&bytes, digest_hex, crate::time::now_unix())
            .map_err(|e| {
                unknown(
                    502,
                    "answer_refused",
                    format!("the answer did not verify and is not shown: {e}"),
                )
            })?;
        let Some(checked) = checked else {
            let zero = record_header
                .as_deref()
                .and_then(|h| {
                    x0ne_sdk::usage::check(h, &session_key, &reference, Some(digest_hex)).ok()
                })
                .is_some_and(|rec| rec.is_zero());
            // Sealed by the TD, so its own word; whether the gateway bills it is the usage
            // record's, read above. Not resent either: a retry is a new request.
            log(
                model,
                answer.status,
                &format!(
                    "refused by the TD, inside the envelope; {}",
                    not_resent(&reference_hex)
                ),
            );
            let mut resp = relay_after_send(
                Relayed {
                    status: answer.status,
                    retry_after: None,
                    body: answer.body,
                },
                &reference_hex,
                keyed,
                FROM_NODE,
            );
            resp.headers_mut().insert(
                "x0ne-proxy-billed",
                HeaderValue::from_static(if zero { "none" } else { "unverified" }),
            );
            return Err(Unanswered::Unknown(resp));
        };
        if checked.signed["reference_hex"].as_str() != Some(reference_hex.as_str()) {
            return Err(unknown(
                502,
                "receipt_reference_refused",
                "the receipt does not sign this request's reference; the answer is not shown"
                    .into(),
            ));
        }

        // 5. What the gateway bills on.
        let record = record_header
            .as_deref()
            .ok_or_else(|| "the gateway returned no usage record".to_string())
            .and_then(|h| {
                crate::wire::check_record(h, &answer.body, &session_key, &reference, digest_hex)
            })
            .map_err(|e| {
                unknown(
                    502,
                    "usage_record_refused",
                    format!("the usage record did not verify; the answer is not shown: {e}"),
                )
            })?;

        let mut out: Value = serde_json::from_slice(&answer.body)
            .map_err(|_| unknown(502, "answer_refused", "the answer is not JSON".into()))?;
        let (p, c) = (
            u64::from(record.prompt_tokens),
            u64::from(record.completion_tokens),
        );
        // The counts the TD signed and the gateway bills, not the unsigned field.
        out["usage"] = json!({ "prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c });
        out["x0ne_proxy"] = json!({
            "sealed": true,
            "warning": self.warning(),
            "verified": lease.shown(),
            "receipt": "signed by the attested session key, for the pinned model digest and this request's reference",
            "usage_record": "signed by the same key, for the same receipt, counts and reference",
            "request_reference_hex": reference_hex,
            "usage_record_b64": record_header,
            // Unsigned: what the gateway says of itself.
            "gateway_says": { "node": node, "attestation": attestation },
        });
        // This block quotes the gateway's headers and the verifier: cleaned as a refusal is.
        // The answer itself is the TD's, signed, and is shown as it was signed.
        crate::say::json(&mut out["x0ne_proxy"]);
        log(
            model,
            200,
            &format!(
                "sealed, verified, prompt={p} completion={c} ref={}",
                &reference_hex[..16]
            ),
        );
        Ok(out)
    }
}

/// Why one sending of a question has no answer to show.
enum Unanswered {
    /// Nothing sealed left this proxy: its refusal, handed back as it is.
    Unsent(Response),
    /// The sealed request left, and the gateway answered something else than a 200: its
    /// refusal, or its node's, as it came, and the reference of the request it answered.
    Relayed {
        relayed: Relayed,
        reference_hex: String,
    },
    /// The sealed request left, and what came back is not an answer to show: this proxy's
    /// refusal, logged and made so it is not resent ([`after_send`]), or the TD's own inside
    /// the envelope.
    Unknown(Response),
}

impl From<Response> for Unanswered {
    fn from(r: Response) -> Self {
        Unanswered::Unsent(r)
    }
}

/// How long a client waits before it asks again after a refusal it may retry, in seconds.
const RETRY_AFTER_SECS: &str = "1";

/// A refusal the client may send again, given only when nothing sealed left this proxy: 503 with
/// `Retry-After`. OpenAI's SDKs retry a 408, 409, 429 and any 5xx on their own, after
/// `Retry-After`, and a retry is a new request: here nothing of the first one was sent.
fn retryable(code: &str, message: String) -> Response {
    let mut resp = error(
        StatusCode::SERVICE_UNAVAILABLE,
        "x0ne_proxy_refusal",
        code,
        message,
    );
    resp.headers_mut().insert(
        header::RETRY_AFTER,
        HeaderValue::from_static(RETRY_AFTER_SECS),
    );
    resp
}

/// The header that names the reference of a request answered with an error after its sealed
/// request left, and not resent.
pub const NOT_RESENT_HEADER: &str = "x0ne-proxy-not-resent";

/// What the OpenAI SDKs read before they retry on their own (openai-python `_base_client.py`,
/// `_should_retry`): `"false"` and no retry, whatever the status; without it, a 408, 409, 429
/// or 5xx is retried, after `retry-after-ms` or `Retry-After` when given.
pub const SHOULD_RETRY_HEADER: &str = "x-should-retry";

/// An error answer to a request whose sealed request left this proxy, made so no client resends
/// it on its own: `x-should-retry: false`, no `Retry-After` nor `retry-after-ms`, and the
/// reference named ([`NOT_RESENT_HEADER`]). Without an `Idempotency-Key`, a resend is a new
/// request under a new reference, which the gateway may bill beside the first; whether the first
/// ran cannot be known here.
fn not_to_retry(resp: Response, reference_hex: &str) -> Response {
    let mut resp = no_client_retry(resp);
    let headers = resp.headers_mut();
    if let Ok(v) = HeaderValue::from_str(reference_hex) {
        headers.insert(NOT_RESENT_HEADER, v);
    }
    resp
}

/// What every error answer after the sealed request left adds to its own cause. `keyed`: the
/// client named its call ([`IDEMPOTENCY_HEADER`]), so a retry of it carries this reference.
fn outcome_unknown(reference_hex: &str, keyed: bool) -> String {
    let retry = if keyed {
        "a retry under the same Idempotency-Key carries the same reference, which the gateway \
         bills once at most"
    } else {
        "a retry is a new request that may be billed separately"
    };
    format!(
        "Whether the node ran this request cannot be known from here; this proxy did not resend \
         it, and {retry}. Reference {reference_hex}: outcome unknown, not resent, recorded in \
         this proxy's log, the evidence a bill for it can be disputed with"
    )
}

/// This proxy's refusal after the sealed request left: logged with its reference, as outcome
/// unknown and not resent, and answered so it is not resent ([`not_to_retry`]).
fn after_send(
    model: &str,
    reference_hex: &str,
    keyed: bool,
    status: u16,
    code: &str,
    cause: String,
) -> Response {
    // A cause may quote the verifier, which quotes the gateway: bounded, so that the
    // reference after it is always in the line.
    let cause = crate::say::line(&cause, crate::say::QUOTED_MAX);
    log(
        model,
        status,
        &format!("{cause}; {}", not_resent(reference_hex)),
    );
    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
    not_to_retry(
        error(
            status,
            "x0ne_proxy_refusal",
            code,
            format!("{cause}. {}", outcome_unknown(reference_hex, keyed)),
        ),
        reference_hex,
    )
}

/// The gateway's error answer, or the TD's inside the envelope, after the sealed request left:
/// its status and its error code as they came, its message told the outcome is unknown and the
/// request not resent, and nothing that invites a retry ([`not_to_retry`]). `from`: who wrote
/// the words handed on ([`RELAYED_HEADER`]).
fn relay_after_send(r: Relayed, reference_hex: &str, keyed: bool, from: &'static str) -> Response {
    let status = StatusCode::from_u16(r.status)
        .ok()
        .filter(|s| s.is_client_error() || s.is_server_error())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let told = outcome_unknown(reference_hex, keyed);
    let shaped = serde_json::from_slice::<Value>(&r.body)
        .ok()
        .filter(|v| v["error"].is_object());
    let resp = match shaped {
        Some(mut v) => {
            crate::say::refusal(&mut v);
            let said = v["error"]["message"].as_str().unwrap_or("").to_string();
            v["error"]["message"] = if said.is_empty() {
                Value::from(told)
            } else {
                Value::from(format!("{said}. {told}"))
            };
            written_by((status, Json(v)).into_response(), from)
        }
        None => {
            let (code, who) = match from {
                FROM_NODE => ("node_error", "the node answered HTTP {}, sealed,"),
                _ => ("gateway_error", "the gateway answered HTTP {}"),
            };
            let who = who.replace("{}", &r.status.to_string());
            let said = format!("{who} without an error body. {told}");
            error(status, "x0ne_proxy_refusal", code, said)
        }
    };
    not_to_retry(resp, reference_hex)
}

/// The answer to a request whose node refused the sealed request before its answer
/// ([`refused_before_its_answer`]): 502, not resent, not to be resent by the client, and its
/// reference.
fn node_refused(reference_hex: &str, keyed: bool) -> Response {
    not_to_retry(
        refused(
            "node_refused_sealed_request",
            format!(
                "the node refused the sealed request before answering it, in words nothing \
                 signs. {} The key it was sealed to is forgotten: the next request verifies the \
                 node's key again",
                outcome_unknown(reference_hex, keyed)
            ),
        ),
        reference_hex,
    )
}

/// The log line that keeps the reference of a request answered with an error after its sealed
/// request left, whole: what a bill for it is disputed with.
fn not_resent(reference_hex: &str) -> String {
    format!("outcome unknown, not resent ref={reference_hex}")
}

/// The answer to a request whose key left its window between its lookup and its sealing:
/// nothing was sealed, so a client may send it again.
fn window_closed(now: u64, until: u64) -> Response {
    retryable(
        "key_window_closed",
        format!(
            "the key verified for this model left its window before the question was sealed \
             (until {until}, it is {now}); nothing was sealed or sent, and a retry verifies the \
             key again"
        ),
    )
}

/// Why a request was not sealed, answered: nothing was sent.
fn unsealed(model: &str, e: Unsealed) -> Unanswered {
    match e {
        Unsealed::WindowClosed { now, until } => {
            log(
                model,
                503,
                "the key left its window before sealing; nothing sealed",
            );
            Unanswered::Unsent(window_closed(now, until))
        }
        Unsealed::Refused(e) => Unanswered::Unsent(bad("sealed_request_refused", e)),
    }
}

/// An answer no OpenAI SDK resends on its own: `x-should-retry: false` (which openai-python's
/// `_should_retry` and openai-node 4.104.0's `shouldRetry` read first), and neither
/// `Retry-After` nor `retry-after-ms`.
fn no_client_retry(mut resp: Response) -> Response {
    let headers = resp.headers_mut();
    headers.remove(header::RETRY_AFTER);
    headers.remove("retry-after-ms");
    headers.insert(SHOULD_RETRY_HEADER, HeaderValue::from_static("false"));
    resp
}

/// The answer to a client's automatic retry that names no call ([`RetryGuard`]): nothing sealed
/// for it, 400 with `x-should-retry: false`. 400 and not 409: an OpenAI SDK that does not read
/// `x-should-retry` resends a 409 (openai-python `_should_retry`, openai-node 4.104.0
/// `shouldRetry`), never a 400.
fn retry_without_key() -> Response {
    no_client_retry(bad(
        "retry_without_idempotency_key",
        format!(
            "This request is an automatic retry by the client ({RETRY_COUNT_HEADER} is not 0) \
             and carries no Idempotency-Key: its earlier attempt may still run, or have run, and \
             be billed, and nothing tells this proxy or the gateway that the two are one call. \
             Nothing was sealed or sent for this one. Set max_retries=0 in the client \
             (OpenAI(max_retries=0)), or send an Idempotency-Key with every call, one random \
             value per call (a UUID), the same on its retries: the call is then billed once at \
             most"
        ),
    ))
}

/// The answer to a request whose [`IDEMPOTENCY_HEADER`] is not one this proxy takes
/// ([`idempotency_key`]): 400, nothing sealed.
fn idempotency_key_refused(why: &str) -> Response {
    no_client_retry(bad(
        "idempotency_key",
        format!(
            "Idempotency-Key: {why}. Expected once, 1 to {MAX_IDEMPOTENCY_KEY} bytes of visible \
             ASCII, for example a random UUID per call. Nothing was sealed or sent"
        ),
    ))
}

/// The state the gateway gives a nonce it refuses, when its answer is that refusal: `409
/// request_nonce_reused` (a line was billed under it) or `409 request_nonce_in_flight` (a
/// request holds it), the gateway's `sealed::fresh_nonce`.
fn duplicate(r: &Relayed) -> Option<&'static str> {
    if r.status != 409 {
        return None;
    }
    let v = serde_json::from_slice::<Value>(&r.body).ok()?;
    match v["error"]["code"].as_str()? {
        crate::wire::NONCE_REUSED => Some("the gateway says it billed an earlier sending"),
        crate::wire::NONCE_IN_FLIGHT => Some("the gateway says an earlier sending is in flight"),
        _ => None,
    }
}

/// The answer to a sending of a call the gateway refused as one it has already
/// ([`duplicate`]): 409, `x-should-retry: false`, and the call's reference
/// ([`NOT_RESENT_HEADER`]). The answer of the earlier sending went, or goes, to the request that
/// carried it: this one gets none.
fn already_sent(reference_hex: &str, state: &str) -> Response {
    not_to_retry(
        error(
            StatusCode::CONFLICT,
            "invalid_request_error",
            "already_sent",
            format!(
                "already sent; billed once at most, by the service's rule. A request under this Idempotency-Key left \
                 this machine before and the gateway refused this sending as its duplicate \
                 ({state}), in words nothing signs. This sending gets no answer: the earlier \
                 one's went, or goes, to the request that carried it. The same key with another \
                 body is refused the same way: use a new Idempotency-Key for a new call. \
                 Reference {reference_hex}, recorded in this proxy's log"
            ),
        ),
        reference_hex,
    )
}

/// What Engine's TD answers a sealed request it refuses before its answer, with a 400 and in
/// clear (x0ne-infer as of 2026-11-19, `e2e_gateway::REFUSED` and `refused`): one that does not open
/// under the key it holds, one its replay guard refuses, one that is no chat request once
/// opened or names another reference than its carrier's. The same words for all, by design.
const REFUSED_BEFORE_ITS_ANSWER: &str = "sealed request refused";

/// True for that refusal as the TD's relay and the gateway pass it on, unchanged (x0ne-infer
/// `local_api::e2e_chat`, the gateway's `api::passthrough`): HTTP 400 and exactly
/// `{"error": "sealed request refused"}`. The gateway's own refusals carry an `error` object.
/// Nothing signs it: it says what the TD answered only if the gateway passed it on as it came,
/// and proves nothing of whether the request was served (`Proxy::complete` resends nothing on
/// it).
fn refused_before_its_answer(r: &Relayed) -> bool {
    r.status == 400
        && serde_json::from_slice::<Value>(&r.body)
            .is_ok_and(|v| v == json!({ "error": REFUSED_BEFORE_ITS_ANSWER }))
}

/// The body that is sealed: the client's, without `stream` (the sealed path
/// answers whole), with this request's reference inside `x0ne`.
fn sealed_body(asked: &mut Value, reference_hex: &str) -> Result<Vec<u8>, Response> {
    let Some(o) = asked.as_object_mut() else {
        return Err(bad("body", "the body is not a JSON object"));
    };
    o.remove("stream");
    o.remove("stream_options");
    match o
        .entry("x0ne")
        .or_insert_with(|| Value::Object(serde_json::Map::default()))
    {
        Value::Object(x) => {
            x.insert("reference".into(), reference_hex.into());
        }
        _ => return Err(bad("x0ne", "x0ne: an object")),
    }
    serde_json::to_vec(asked).map_err(|e| bad("body", e.to_string()))
}

/// The outcome logged for a refusal the gateway sent: its error code names the cause, when it
/// is one this proxy lists ([`crate::say::code`]). Any other word is the gateway's to choose,
/// its bearer's secret half included (2026-12-22): it is not written.
fn not_served(r: &Relayed) -> String {
    let code = serde_json::from_slice::<Value>(&r.body)
        .ok()
        .and_then(|v| v["error"]["code"].as_str().map(str::to_string))
        .filter(|c| {
            (1..=64).contains(&c.len()) && c.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        });
    format!(
        "not served by the gateway: {}",
        code.as_deref().map_or("no error code", crate::say::code)
    )
}

/// One line per request on stderr: the model, the outcome, never a word of the text.
fn log(model: &str, status: u16, what: &str) {
    say!(
        "{} proxy model={model} status={status} {what}",
        crate::time::rfc3339(crate::time::now_unix())
    );
}

async fn chat(AxState(p): AxState<Arc<Proxy>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = p.guard(&headers) {
        return r;
    }
    // A browser cannot send this type across origins without a preflight, which is not answered.
    // The type is said once: of two, which one a body is of is nobody's to choose.
    let mut types = headers.get_all(header::CONTENT_TYPE).iter();
    let json_type = match (types.next().map(HeaderValue::to_str), types.next()) {
        (Some(Ok(v)), None) => v
            .split(';')
            .next()
            .is_some_and(|t| t.trim().eq_ignore_ascii_case("application/json")),
        _ => false,
    };
    if !json_type {
        return error(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "invalid_request_error",
            "media_type",
            "expected one Content-Type: application/json",
        );
    }
    let asked: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad("body", format!("the body is not JSON: {e}")),
    };
    drop(body);
    // The call's name, read here and sent nowhere: no header of the client's goes to the gateway.
    let call = match idempotency_key(&headers) {
        Ok(call) => call,
        Err(why) => {
            log("-", 400, "Idempotency-Key refused; nothing sealed");
            return idempotency_key_refused(why);
        }
    };
    let retry = automatic_retry(&headers);
    let stream = match &asked["stream"] {
        Value::Null => false,
        Value::Bool(b) => *b,
        _ => return bad("stream", "stream: true or false"),
    };
    let include_usage = asked["stream_options"]["include_usage"] == true;
    let answer = match p.complete(asked, call, retry).await {
        Ok(a) => a,
        Err(r) => return r,
    };
    let tcb_warning = tcb_warning_header(&answer["x0ne_proxy"]["verified"]);
    let mut resp = if stream {
        (
            [
                (header::CONTENT_TYPE, "text/event-stream"),
                (header::CACHE_CONTROL, "no-cache"),
            ],
            sse(&answer, include_usage),
        )
            .into_response()
    } else {
        Json(answer).into_response()
    };
    let h = resp.headers_mut();
    h.insert("x0ne-proxy", HeaderValue::from_static("sealed; verified"));
    if let Some(warning) = p.warning() {
        h.insert("x0ne-warning", HeaderValue::from_static(warning));
    }
    if let Some(w) = tcb_warning {
        h.insert(TCB_WARNING_HEADER, w);
    }
    resp
}

/// The header that carries a key's warning ([`tcb_warning_header`]).
const TCB_WARNING_HEADER: &str = "x0ne-tcb-warning";

/// The warning of the key a question was sealed to (`verified.tcb_warning` of
/// [`TdKey::verified`]), as the `x0ne-tcb-warning` header: a client that reads no body field
/// still sees that the node was accepted without Intel's latest verdict. On every answer once
/// the sealed question left, a refusal included. `None` without a warning.
fn tcb_warning_header(verified: &Value) -> Option<HeaderValue> {
    let warning = crate::say::line(verified["tcb_warning"].as_str()?, 1000);
    Some(
        HeaderValue::from_str(&crate::tcb::plain(&warning, 1100)).unwrap_or_else(|_| {
            HeaderValue::from_static("Intel's latest (early) verdict on this platform is missing")
        }),
    )
}

/// A verified answer as OpenAI's stream of chunks. The sealed path answers
/// whole, so the text comes in one chunk, after every check passed.
pub fn sse(answer: &Value, include_usage: bool) -> String {
    let chunk = |choices: Value| {
        json!({
            "id": answer["id"],
            "object": "chat.completion.chunk",
            "created": answer["created"].as_u64().unwrap_or_else(crate::time::now_unix),
            "model": answer["model"],
            "choices": choices,
        })
    };
    let choice = &answer["choices"][0];
    let text = choice["message"]["content"].as_str().unwrap_or("");
    let mut last = chunk(json!([{
        "index": 0,
        "delta": {},
        "finish_reason": choice["finish_reason"].as_str().unwrap_or("stop"),
    }]));
    last["x0ne"] = answer["x0ne"].clone();
    last["x0ne_proxy"] = answer["x0ne_proxy"].clone();
    let mut chunks = vec![
        chunk(
            json!([{ "index": 0, "delta": { "role": "assistant", "content": "" }, "finish_reason": null }]),
        ),
        chunk(json!([{ "index": 0, "delta": { "content": text }, "finish_reason": null }])),
        last,
    ];
    if include_usage {
        let mut u = chunk(json!([]));
        u["usage"] = answer["usage"].clone();
        chunks.push(u);
    }
    let mut out = String::new();
    for c in chunks {
        out.push_str(&format!("data: {c}\n\n"));
    }
    out.push_str("data: [DONE]\n\n");
    out
}

async fn models(AxState(p): AxState<Arc<Proxy>>, headers: HeaderMap) -> Response {
    if let Err(r) = p.guard(&headers) {
        return r;
    }
    // The pinned models, from the client's own file: the gateway is not asked.
    let data: Vec<Value> = p
        .pins
        .iter()
        .map(|(id, digest)| {
            // "release" or "rehearsal", as this proxy admitted the model's reference; null when
            // its key source admitted none.
            let kind = p.keys.release_kind(id).map(crate::release::Kind::as_str);
            json!({
                "id": id,
                "object": "model",
                "created": 0,
                "owned_by": "x0ne",
                "x0ne": { "pinned_digest_hex": digest, "path": "sealed", "release_kind": kind },
            })
        })
        .collect();
    let mut resp = Json(json!({ "object": "list", "data": data })).into_response();
    // Said before any question: the chat page reads it as it loads.
    if let Some(warning) = p.warning() {
        resp.headers_mut()
            .insert("x0ne-warning", HeaderValue::from_static(warning));
    }
    resp
}

/// The API key's usage, asked of the gateway with the key and passed on as it
/// came: the proxy holds nothing to check it against, and says so.
async fn usage(
    AxState(p): AxState<Arc<Proxy>>,
    headers: HeaderMap,
    Query(q): Query<BTreeMap<String, String>>,
) -> Response {
    if let Err(r) = p.guard(&headers) {
        return r;
    }
    // A request to the gateway: no `GET /healthz` meanwhile ([`Reuse::keep_warm`]).
    let _in_flight = p.in_flight();
    let url = match gateway_at(&p.gateway, "/v1/usage") {
        Ok(url) => url,
        Err(e) => return refused("gateway_url", format!("{e}. Nothing was sent")),
    };
    let mut ask = p
        .http
        .get(url)
        .bearer_auth(&p.api_key)
        .timeout(Duration::from_secs(30));
    if let Some(month) = q.get("month") {
        ask = ask.query(&[("month", month)]);
    }
    let r = match ask.send().await {
        Ok(r) => r,
        Err(e) => {
            return refused(
                "gateway_unreachable",
                format!("the gateway is unreachable: {}", e.without_url()),
            )
        }
    };
    if r.status() != reqwest::StatusCode::OK {
        return relay(relayed(r).await);
    }
    let Ok(body) = capped(r, USAGE_MAX).await else {
        return refused("gateway_read", "the usage did not arrive whole");
    };
    // The gateway's page, each string of it cleaned (`say::json`): what is no JSON is not
    // handed on.
    let Ok(mut page) = serde_json::from_slice::<Value>(&body) else {
        return refused("gateway_read", "the usage the gateway sent is not JSON");
    };
    crate::say::json(&mut page);
    let said = HeaderName::from_static("x0ne-proxy");
    ([(said, FROM_GATEWAY)], Json(page)).into_response()
}

/// Percent-encodes what a query value may not hold (a model name has `:` and `.`).
fn urlencode(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

// ── The key source of the real proxy: verify_key, through the gateway ───────

/// What one model's node is verified against: the signed image reference,
/// and, for a development node only, the simulated platform's roots.
pub struct Anchor {
    pub release: Signed,
    pub dev: Option<DevAnchors>,
}

impl Anchor {
    fn policy(
        &self,
        proof: &str,
        memory: &mut LogMemory,
        body: Option<&str>,
        now: u64,
    ) -> Result<x0ne_sdk::attest::Policy, NotAdmitted> {
        crate::release::policy_with(&self.release, proof, self.dev.as_ref(), memory, body, now)
    }
}

/// Verifies a TD's key as `x0ne-service ask` does, once per call, over a
/// fresh nonce: `x0ne_sdk::attest::verify_key` against the model's anchor.
pub struct Attested {
    gateway: String,
    api_key: String,
    http: reqwest::Client,
    anchors: BTreeMap<String, Anchor>,
    /// Where the memory of the transparency log is kept between runs.
    memory_dir: Option<PathBuf>,
    /// Chosen once, before the first key. Admissions work on copies of these notes.
    memory: tokio::sync::OnceCell<BTreeMap<String, LogMemory>>,
    /// The clock the reference and the evidence are judged by, read once a key document and its
    /// collateral have arrived: this machine's, or a test's ([`Attested::with_clock`]).
    clock: Arc<dyn Fn() -> u64 + Send + Sync>,
    /// Per model, the log proof taken from the gateway and when it was last asked for
    /// ([`Attested::refresh`]). In memory only: the pins' files are never written.
    proofs: std::sync::Mutex<BTreeMap<String, Refreshed>>,
    /// The TCB policy every key is verified under ([`Attested::with_tcb`]).
    tcb: x0ne_sdk::TcbMode,
    /// Per model, the provenance of its reference as last admitted here ([`Self::admitted`]).
    admitted: std::sync::Mutex<BTreeMap<String, Value>>,
}

/// One model's log proof as asked of the gateway.
#[derive(Default)]
struct Refreshed {
    /// The gateway's copy, once verified here as the pins' own is and found to outlast the one in
    /// use: used in its place.
    proof: Option<String>,
    /// When the gateway was last asked, by the source's clock.
    asked_unix: Option<u64>,
    /// After verified growth the same warning goes to each question past this proof's end.
    restart: Option<u64>,
}

/// What a look at a model's log proof came to ([`Attested::refresh`]).
#[derive(Debug, PartialEq, Eq)]
enum Refresh {
    /// The proof in use admits the reference now and a margin ahead, or what refuses it is not
    /// the age or the number of its checkpoint's cosignatures: nothing is asked of the gateway.
    NotDue,
    /// Due, and the gateway was asked too lately to be asked again.
    AskedLately,
    /// The gateway's copy verified, outlasts the one in use and shows its log: it replaces it.
    Taken,
    /// The proof in use stays, and why.
    NotTaken(String),
}

impl Refresh {
    /// The line of the log for it, when the gateway was asked. Why its proof was not taken may
    /// quote the gateway's bytes (the verifier names the line it refuses): 300 characters of it
    /// are said, anything but printable ASCII as `?`, so that no answer writes the terminal.
    fn said(&self, model: &str) -> Option<String> {
        match self {
            Refresh::Taken => Some(format!(
                "proxy model={model} log proof taken from the gateway, verified here against \
                 the pinned reference: used in place of the pins' own, in memory only"
            )),
            Refresh::NotTaken(why) => {
                let plain = |c: char| match c {
                    ' ' => c,
                    c if c.is_ascii_graphic() => c,
                    _ => '?',
                };
                let why: String = why.chars().take(300).map(plain).collect();
                Some(format!(
                    "proxy model={model} WARNING no log proof taken from the gateway ({why}): \
                     the proof in use stays"
                ))
            }
            Refresh::NotDue | Refresh::AskedLately => None,
        }
    }
}

fn memory_file(dir: &Path, model: &str) -> PathBuf {
    use sha2::{Digest, Sha256};
    let slug: String = model
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let tag = crate::hex(&Sha256::digest(model.as_bytes())[..4]);
    dir.join(format!("log-memory-{slug}-{tag}.note"))
}

async fn lock_memory(dir: Option<&Path>) -> Result<Option<std::fs::File>, String> {
    use std::fs::TryLockError;
    use std::os::unix::fs::OpenOptionsExt as _;
    use tokio::time::Instant;

    let Some(dir) = dir else {
        return Ok(None);
    };
    let path = dir.join("log-memory.lock");
    let fail = |e| format!("--log-memory-dir: log-memory.lock: {e}");
    let file = match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
    {
        Ok(file) => {
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .map_err(fail)?;
            file
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            crate::wire::open_regular_with(std::fs::OpenOptions::new().write(true), &path)
                .map_err(fail)?
        }
        Err(e) => return Err(fail(e)),
    };
    let until = Instant::now() + Duration::from_secs(100);
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(Some(file)),
            Err(TryLockError::Error(e)) => return Err(fail(e)),
            Err(TryLockError::WouldBlock) => {
                #[cfg(test)]
                crate::wire::hold::here(&path, "waiting");
                let poll = Instant::now() + Duration::from_millis(100);
                tokio::time::sleep_until(until.min(poll)).await;
                if Instant::now() >= until {
                    return Err(
                        "--log-memory-dir: log-memory.lock: still locked after 100 s".into(),
                    );
                }
            }
        }
    }
}

fn start_refusal(model: &str, e: &NotAdmitted) -> String {
    let said = format!("{model}: {}", e.detail);
    if e.lacks_fresh_quorum {
        format!("{NOT_STARTED} {said}")
    } else {
        said
    }
}

fn restart(end: u64) -> String {
    format!(
        "the log grew: restart x0ne-proxy before {}",
        crate::time::rfc3339(end)
    )
}

async fn ask_until(
    until: tokio::time::Instant,
    ask: impl Future<Output = Result<String, String>>,
) -> Result<String, String> {
    let late = "the 60 s for asks at start have passed";
    if tokio::time::Instant::now() >= until {
        return Err(late.into());
    }
    tokio::time::timeout_at(until, ask)
        .await
        .map_err(|_| late)?
}

impl Attested {
    pub fn new(
        gateway: &str,
        api_key: &str,
        http: reqwest::Client,
        anchors: BTreeMap<String, Anchor>,
        memory_dir: Option<PathBuf>,
    ) -> Self {
        Attested {
            gateway: gateway.to_string(),
            api_key: api_key.to_string(),
            http,
            anchors,
            memory_dir,
            memory: tokio::sync::OnceCell::new(),
            clock: Arc::new(crate::time::now_unix),
            proofs: std::sync::Mutex::default(),
            tcb: x0ne_sdk::TcbMode::Transparent,
            admitted: std::sync::Mutex::default(),
        }
    }

    /// The same source, verifying every key under `mode` ([`crate::tcb::under`]): `strict`
    /// refuses a key Intel's latest collateral does not accept, a forged or withheld one
    /// included, where `transparent` accepts it and says so ([`crate::tcb::warning`]).
    /// A [`Reuse`] hands a key verified under another policy to nobody ([`KeySource::tcb`]).
    #[must_use]
    pub fn with_tcb(self, mode: x0ne_sdk::TcbMode) -> Self {
        Attested { tcb: mode, ..self }
    }

    /// The TCB policy every key of this source is verified under.
    pub fn tcb(&self) -> x0ne_sdk::TcbMode {
        self.tcb
    }

    /// The same source, judging by `clock`: a test's, to show when the time is read.
    #[must_use]
    pub fn with_clock(self, clock: impl Fn() -> u64 + Send + Sync + 'static) -> Self {
        Attested {
            clock: Arc::new(clock),
            ..self
        }
    }

    /// Admit all references and settle their notes before the first key.
    pub async fn check_references(&self) -> Result<(), String> {
        if self.memory.get().is_none() {
            let lock = lock_memory(self.memory_dir.as_deref()).await?;
            self.settle_memory(lock).await?;
        }
        self.check_chosen()
    }

    /// The lock covers the first read through the last directory sync, never the listener.
    async fn settle_memory(&self, lock: Option<std::fs::File>) -> Result<(), String> {
        self.memory
            .get_or_try_init(|| async {
                let until = tokio::time::Instant::now() + Duration::from_secs(60);
                let mut notes = BTreeMap::new();
                let mut proofs = BTreeMap::new();
                for (model, anchor) in &self.anchors {
                    let base = match &self.memory_dir {
                        Some(dir) => crate::release::load_memory(&memory_file(dir, model))
                            .map_err(|e| format!("{model}: {e}"))?,
                        None => LogMemory::new(),
                    };
                    let (note, proof) = self.choose(model, anchor, &base, until).await?;
                    notes.insert(model.clone(), note);
                    proofs.insert(model.clone(), proof);
                }
                if let Some(dir) = &self.memory_dir {
                    // Even an equal note may be the rename of a start killed before its sync.
                    for (model, note) in &notes {
                        crate::release::keep_memory(&memory_file(dir, model), note)?;
                    }
                }
                *self.proofs.lock().unwrap_or_else(PoisonError::into_inner) = proofs;
                Ok::<_, String>(notes)
            })
            .await?;
        drop(lock);
        Ok(())
    }

    /// All the proofs must still hold together, including through the writes and the bind.
    fn check_chosen(&self) -> Result<(), String> {
        let now = (self.clock)();
        let notes = self.memory.get().expect("the log memory was settled");
        for (model, anchor) in &self.anchors {
            let proof = self.proof_in_use(model, anchor);
            let policy = anchor
                .policy(&proof, &mut notes[model].clone(), None, now)
                .map_err(|e| start_refusal(model, &e))?;
            self.admit(model, &policy);
        }
        Ok(())
    }

    async fn choose(
        &self,
        model: &str,
        anchor: &Anchor,
        base: &LogMemory,
        until: tokio::time::Instant,
    ) -> Result<(LogMemory, Refreshed), String> {
        let now = (self.clock)();
        let ahead = now.saturating_add(PROOF_MARGIN_SECS);
        let pins = &anchor.release;
        let mut bodies = BTreeMap::new();
        let pinned = self
            .step(anchor, base, &pins.tlog_proof, now, until, &mut bodies)
            .await;
        match &pinned {
            Ok(note)
                if anchor
                    .policy(&pins.tlog_proof, &mut note.clone(), None, ahead)
                    .is_ok() =>
            {
                return Ok((note.clone(), Refreshed::default()));
            }
            Err(e) if e.log_step.is_none() => return Err(start_refusal(model, e)),
            _ => {}
        }
        let mut chosen = Refreshed {
            asked_unix: (tokio::time::Instant::now() < until).then_some(now),
            ..Refreshed::default()
        };
        let gateway = async {
            let proof = ask_until(until, self.gateway_proof(model, &pins.json))
                .await
                .map_err(|why| (why, false))?;
            let refused = |e: NotAdmitted| (e.detail, true);
            let shown = pins
                .tlog_proof
                .split_once("\n\n")
                .map_or("", |(_, note)| note);
            let checkpoint = LogMemory::from_note(shown);
            let note = self
                .step(anchor, base, &proof, now, until, &mut bodies)
                .await
                .map_err(refused)?;
            self.step(anchor, &checkpoint, &proof, now, until, &mut bodies)
                .await
                .map_err(refused)?;
            if pinned.is_ok() {
                anchor
                    .policy(&proof, &mut note.clone(), None, ahead)
                    .map_err(refused)?;
            }
            Ok::<_, (String, bool)>((note, proof))
        }
        .await;
        let (note, refresh) = match gateway {
            Ok((note, proof)) => {
                chosen.proof = Some(proof);
                (Ok(note), Refresh::Taken)
            }
            Err((why, judged)) => {
                let note = pinned.map_err(|e| {
                    let said = start_refusal(model, &e);
                    if judged && why != e.detail {
                        format!("{said}. Gateway proof: {why}")
                    } else {
                        said
                    }
                });
                (note, Refresh::NotTaken(why))
            }
        };
        if let Some(line) = refresh.said(model) {
            say!("{} {line}", crate::time::rfc3339(now));
        }
        Ok((note?, chosen))
    }

    /// A route names only the old size. Its answer for the pins may fit the gateway instead.
    async fn step(
        &self,
        anchor: &Anchor,
        base: &LogMemory,
        proof: &str,
        now: u64,
        until: tokio::time::Instant,
        bodies: &mut BTreeMap<u64, Result<String, String>>,
    ) -> Result<LogMemory, NotAdmitted> {
        let judge = |body: Option<&str>| -> Result<LogMemory, NotAdmitted> {
            let mut note = base.clone();
            anchor.policy(proof, &mut note, body, now)?;
            Ok(note)
        };
        let Some((old, size)) = grown(base, proof) else {
            return judge(None);
        };
        let local = anchor.release.consistency.as_deref();
        let mut refusal = match judge(local) {
            Err(e) if e.log_step == Some("log-consistency") => e,
            other => return other,
        };
        let body = match bodies.entry(old) {
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::btree_map::Entry::Vacant(e) => {
                let route = format!("/tlog/engine/consistency/{old}");
                let max = usize::try_from(crate::release::CONSISTENCY_MAX_BYTES).unwrap();
                e.insert(ask_until(until, self.gateway_text(&route, max)).await)
            }
        };
        match body {
            Ok(text) => match judge(Some(text)) {
                Ok(note) => return Ok(note),
                Err(e) => refusal = e,
            },
            Err(why) => refusal.detail = format!("{} ({why})", refusal.detail),
        }
        for text in body.as_deref().ok().into_iter().chain(local) {
            let Some((_, end)) = text.split_once("\n\n") else {
                continue;
            };
            let checkpoint = LogMemory::from_note(end).checkpoint();
            if let Some((other, _)) = checkpoint.filter(|c| c.0 != size) {
                refusal.detail = format!(
                    "{}. The body ends at {other}, the proof at {size}: try again in a few minutes; \
                     if it says so again, write new pins",
                    refusal.detail
                );
                break;
            }
        }
        Err(refusal)
    }

    /// Keeps the provenance `model`'s reference was admitted with under `policy`.
    fn admit(&self, model: &str, policy: &x0ne_sdk::attest::Policy) {
        let mut admitted = self.admitted.lock().unwrap_or_else(PoisonError::into_inner);
        admitted.insert(model.to_string(), policy.reference.provenance());
    }

    /// Per model, the provenance of its reference as last admitted here, at the start
    /// ([`Self::check_references`]) or for a key: who signed it, which log shows it.
    pub fn admitted(&self) -> BTreeMap<String, Value> {
        let admitted = self.admitted.lock().unwrap_or_else(PoisonError::into_inner);
        admitted.clone()
    }

    /// The log proof a model's reference is admitted with: the gateway's copy once taken, the
    /// pins' own until then.
    fn proof_in_use(&self, model: &str, anchor: &Anchor) -> String {
        let proofs = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
        let taken = proofs.get(model).and_then(|r| r.proof.clone());
        taken.unwrap_or_else(|| anchor.release.tlog_proof.clone())
    }

    /// [`Self::proof_in_use`], after a look at `now` at the gateway's copy when it is due
    /// ([`Self::refresh`]), said in one line on stderr when the gateway was asked.
    async fn fresh_proof(
        &self,
        model: &str,
        anchor: &Anchor,
        memory: &x0ne_sdk::attest::LogMemory,
        now: u64,
    ) -> String {
        if let Some(line) = self.refresh(model, anchor, memory, now).await.said(model) {
            say!("{} {line}", crate::time::rfc3339(crate::time::now_unix()));
        }
        self.proof_in_use(model, anchor)
    }

    fn refusal(&self, model: &str, e: NotAdmitted, now: u64) -> KeyRefusal {
        if e.lacks_fresh_quorum {
            let proofs = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(end) = proofs
                .get(model)
                .and_then(|r| r.restart)
                .filter(|&t| now > t)
            {
                return KeyRefusal::unverified(
                    "the reference your pins name was refused",
                    format!("{}. {}", restart(end), e.detail),
                );
            }
        }
        KeyRefusal::of_the_reference(e)
    }

    /// Asks the gateway for `model`'s log proof when the checkpoint in use lacks a fresh quorum
    /// at `now` (the caller's reading of the clock) or within [`PROOF_MARGIN_SECS`]; takes it
    /// only if the same verifier admits it there, against `memory` and the checkpoint in use.
    async fn refresh(
        &self,
        model: &str,
        anchor: &Anchor,
        memory: &x0ne_sdk::attest::LogMemory,
        now: u64,
    ) -> Refresh {
        let admits = |memory: &LogMemory, proof: &str, at: u64| {
            anchor
                .policy(proof, &mut memory.clone(), None, at)
                .map(|p| p.reference.log_proof_expires_at())
        };
        let lacks = |r: &Result<u64, NotAdmitted>| r.as_ref().is_err_and(|r| r.lacks_fresh_quorum);
        // Where the proof in use lacks its quorum, now or, admitted now, a margin ahead, and
        // how long since the last ask before the next. Any other refusal is one no proof of
        // the gateway's lifts: nothing is asked.
        let in_use = self.proof_in_use(model, anchor);
        let ahead = now.saturating_add(PROOF_MARGIN_SECS);
        let today = admits(memory, &in_use, now);
        let (lacking_at, wait) = if lacks(&today) {
            (now, PROOF_ASK_REFUSED_SECS)
        } else if today.is_ok() && lacks(&admits(memory, &in_use, ahead)) {
            (ahead, PROOF_ASK_AHEAD_SECS)
        } else {
            return Refresh::NotDue;
        };
        {
            let mut proofs = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
            let of = proofs.entry(model.to_string()).or_default();
            // By the wall clock, which may be set back: the distance, not the difference.
            if of.asked_unix.is_some_and(|t| now.abs_diff(t) < wait) {
                return Refresh::AskedLately;
            }
            of.asked_unix = Some(now);
        }
        let theirs = match self.gateway_proof(model, &anchor.release.json).await {
            Ok(proof) => proof,
            Err(e) => return Refresh::NotTaken(e),
        };
        let same = same_checkpoint(&in_use, &theirs);
        if !same && grown(memory, &theirs).is_some() {
            if let Err(r) = admits(&LogMemory::new(), &theirs, now) {
                return Refresh::NotTaken(r.detail);
            }
            let end = today.ok().or_else(|| {
                let admitted = self.admitted.lock().unwrap_or_else(PoisonError::into_inner);
                admitted.get(model)?["log"]["admitted_until_unix"]
                    .as_u64()?
                    .checked_sub(1)
            });
            if let Some(end) = end {
                let mut proofs = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
                proofs.entry(model.to_string()).or_default().restart = Some(end);
                return Refresh::NotTaken(restart(end));
            }
        }
        if let Err(r) = admits(memory, &theirs, lacking_at) {
            return Refresh::NotTaken(r.detail);
        }
        // Before a first admission the pins' note is the only checkpoint available.
        let mut base = if memory.note().is_some() {
            memory.clone()
        } else {
            LogMemory::from_note(in_use.split_once("\n\n").map_or("", |(_, note)| note))
        };
        let policy = match anchor.policy(&theirs, &mut base, None, now) {
            Ok(policy) => policy,
            Err(r) => {
                let held = "now, against the checkpoint of the proof in use";
                return Refresh::NotTaken(format!("{held}: {}", r.detail));
            }
        };
        if !same {
            return Refresh::NotTaken("another checkpoint than the one in use".into());
        }
        self.admit(model, &policy);
        let mut proofs = self.proofs.lock().unwrap_or_else(PoisonError::into_inner);
        let of = proofs.entry(model.to_string()).or_default();
        of.proof = Some(theirs);
        of.restart = None;
        Refresh::Taken
    }

    /// The gateway's copy of the log proof of `model`'s release of `reference`, named by its
    /// SHA-256: public bytes, asked without the API key, read under a `200` only, as text within
    /// `TLOG_PROOF_MAX` and [`PROOF_TIMEOUT`]. Not trusted here: [`Self::refresh`] verifies it.
    async fn gateway_proof(&self, model: &str, reference: &[u8]) -> Result<String, String> {
        use sha2::{Digest, Sha256};
        let route = format!(
            "/v2/e2e/tlog-proof?model={}&reference={}",
            urlencode(model),
            crate::hex(&Sha256::digest(reference)[..])
        );
        self.gateway_text(&route, crate::wire::TLOG_PROOF_MAX).await
    }

    async fn gateway_text(&self, route: &str, max: usize) -> Result<String, String> {
        let url = gateway_at(&self.gateway, route)?;
        let read = async {
            let r = self.http.get(url).send().await;
            let r = r.map_err(|e| format!("the gateway is unreachable: {}", e.without_url()))?;
            if r.status() != reqwest::StatusCode::OK {
                return Err(format!("the gateway answered HTTP {}", r.status().as_u16()));
            }
            let bytes = capped(r, max).await?;
            String::from_utf8(bytes.into()).map_err(|_| "not UTF-8 text".to_string())
        };
        let whole = tokio::time::timeout(PROOF_TIMEOUT, read).await;
        whole.unwrap_or_else(|_| {
            Err(format!(
                "no whole answer within {} s",
                PROOF_TIMEOUT.as_secs()
            ))
        })
    }

    /// One of the two documents (`what` names it in the refusal's detail), read within
    /// `MAX_PROOF_BYTES` under a `200` only, `within` at most.
    async fn get(
        &self,
        path_and_query: &str,
        what: &str,
        within: Duration,
    ) -> Result<Value, KeyRefusal> {
        let url = gateway_at(&self.gateway, path_and_query)
            .map_err(|e| KeyRefusal::unverified("the gateway's address is no base URL", e))?;
        let r = self
            .http
            .get(url)
            .bearer_auth(&self.api_key)
            .timeout(within)
            .send()
            .await
            .map_err(|e| {
                KeyRefusal::Unreached(format!("the gateway is unreachable: {}", e.without_url()))
            })?;
        if r.status() != reqwest::StatusCode::OK {
            return Err(KeyRefusal::Gateway(relayed(r).await));
        }
        capped_json(r, MAX_PROOF_BYTES).await.map_err(|e| {
            KeyRefusal::unverified(
                "the node's key document is malformed",
                format!("the {what} is not JSON within its bound: {e}"),
            )
        })
    }
}

impl KeySource for Attested {
    fn key<'a>(&'a self, model: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
        self.verify(model, true)
    }

    fn key_if_up<'a>(
        &'a self,
        model: &'a str,
    ) -> Option<Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>>> {
        Some(self.verify(model, false))
    }

    fn tcb(&self) -> Option<x0ne_sdk::TcbMode> {
        Some(self.tcb)
    }

    fn release_kind(&self, model: &str) -> Option<crate::release::Kind> {
        let admitted = self.admitted.lock().unwrap_or_else(PoisonError::into_inner);
        admitted.get(model).map(crate::release::kind)
    }
}

impl Attested {
    /// One verification of `model`'s key. `start`: asked as a question asks it, where the
    /// gateway may start the node ([`KEY_TIMEOUT`]); else by `/v2/e2e/up/...`, which start
    /// nothing ([`WARM_KEY_TIMEOUT`]), no file read or written. What is verified is the same.
    fn verify<'a>(
        &'a self,
        model: &'a str,
        start: bool,
    ) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
        let (routes, within) = if start {
            ("/v2/e2e", KEY_TIMEOUT)
        } else {
            ("/v2/e2e/up", WARM_KEY_TIMEOUT)
        };
        Box::pin(async move {
            let anchor = self.anchors.get(model).ok_or_else(|| {
                KeyRefusal::unverified(
                    "this proxy pins no reference for that model",
                    "no anchor for that model",
                )
            })?;
            let mut memory = match self.memory.get().and_then(|notes| notes.get(model)) {
                Some(note) => note.clone(),
                None if self.memory_dir.is_none() => LogMemory::new(),
                None => {
                    return Err(KeyRefusal::unverified(
                        "the log memory this proxy keeps does not read",
                        "the start did not admit this model",
                    ))
                }
            };
            // A log proof near its end is asked of the gateway first, without the API key, and
            // taken only if it verifies as the pins' own (`refresh`). One reading of the clock
            // for that look and for the admission below.
            let looked = (self.clock)();
            let proof = self.fresh_proof(model, anchor, &memory, looked).await;
            // A reference refused now is refused before the node's key is asked of the gateway.
            // This admission is on a copy of the memory and decides nothing else: the one that
            // counts is the one after the fetches.
            anchor
                .policy(&proof, &mut memory.clone(), None, looked)
                .map_err(|e| self.refusal(model, e, looked))?;
            let nonce: [u8; 32] = crate::random_bytes();
            let m = urlencode(model);
            // Both documents are asked for at once: the collateral does not depend on the
            // nonce. Each is read within its bound and parsed as it arrives; neither is judged
            // before both are here, and both are judged together below, as when they were
            // fetched in turn. The first refusal of either, once read (an error's body, within
            // its bound and the key timeout), ends the other's fetch and the verification:
            // nothing is judged on one alone.
            let key_path = format!("{routes}/key?model={m}&nonce={}", crate::hex(&nonce));
            let collateral_path = format!("{routes}/collateral?model={m}");
            let (doc, collateral) = tokio::try_join!(
                self.get(&key_path, "key document", within),
                self.get(&collateral_path, "collateral", within)
            )?;
            // The reference is admitted again, and the evidence judged, at the time the documents
            // are there, read once: a deadline that passed while they were fetched (a log
            // cosignature's age, a certificate's window) is past for both.
            let now = (self.clock)();
            let judged_on = std::time::Instant::now();
            let policy = anchor
                .policy(&proof, &mut memory, None, now)
                .map_err(|e| self.refusal(model, e, now))?;
            self.admit(model, &policy);
            let policy = crate::tcb::under(policy, self.tcb);
            let key = crate::release::verify(&doc, &collateral, &policy, &nonce, now)?;
            // The deadlines of what `verify_key` just accepted, read for the reuse. Those that
            // read bound the key. One that does not read, though it verified, is named in a line,
            // by its part only: one `verify_key` holds the evidence to makes the key used for
            // nothing (refused below), any other makes it reused for none.
            let judged = crate::deadlines::Judged::of(&policy, &key.nras_revocation);
            let (evidence, unread) = evidence_of(
                now,
                key.session_config.expires_at_unix,
                &doc,
                &collateral,
                &judged,
            );
            for u in &unread {
                say!(
                    "{} proxy model={model} a deadline of the evidence does not read ({}): this \
                     key is {}",
                    crate::time::rfc3339(crate::time::now_unix()),
                    u.part,
                    if u.forbids_use {
                        "not used"
                    } else {
                        "not reused"
                    }
                );
            }
            if key.session_config.model != model {
                return Err(KeyRefusal::unverified(
                    "the node serves another model than the one asked",
                    format!(
                        "the attested TD serves {}, not {model}",
                        key.session_config.model
                    ),
                ));
            }
            // An unknown deadline is not taken to be later than the sealing: nothing allowed a
            // time between a verification and its sealing before keys were reused.
            let unknown: Vec<&str> = unread
                .iter()
                .filter(|u| u.forbids_use)
                .map(|u| u.part.as_str())
                .collect();
            if !unknown.is_empty() {
                return Err(KeyRefusal::unverified(
                    "a deadline the node's proof is held to does not read here, so its key is \
                     not used",
                    format!(
                        "verify_key accepted the evidence, and this proxy cannot read until when \
                         of: {}; the next request verifies again",
                        unknown.join(", ")
                    ),
                ));
            }
            // Intel's verdict on the platform, once per key this proxy seals to: the SDK's
            // sentence, and a warning when it stands on no view of Intel's latest collateral.
            for line in crate::tcb::logged(model, &key.tcb, anchor.dev.is_some()) {
                say!("{} {line}", crate::time::rfc3339(crate::time::now_unix()));
            }
            Ok(Box::new(SdkKey {
                nonce_hex: crate::hex(&nonce),
                evidence,
                judged_on,
                client: x0ne_sdk::e2e::Client::new(key),
            }) as Box<dyn TdKey>)
        })
    }
}

struct SdkKey {
    nonce_hex: String,
    evidence: Evidence,
    /// When `verify_key` judged its evidence.
    judged_on: std::time::Instant,
    client: x0ne_sdk::e2e::Client,
}

impl TdKey for SdkKey {
    fn session_pubkey(&self) -> [u8; 32] {
        *self.client.key().session_pubkey()
    }

    fn verified(&self) -> Value {
        let k = self.client.key();
        json!({
            "by": "x0ne_sdk::attest::verify_key, in this proxy, over its own nonce",
            "nonce_hex": self.nonce_hex,
            "image": k.image,
            "mrtd_hex": k.mrtd_hex,
            "tcb_platform": k.tcb_platform,
            "tcb_qe": k.tcb_qe,
            // The SDK's disclosure, its sentence included, and this proxy's warning when the
            // verdict stands on no view of Intel's latest collateral (null with one).
            "tcb": k.tcb,
            "tcb_warning": crate::tcb::warning(&k.tcb),
            "reference": k.reference,
            "release_kind": crate::release::kind(&k.reference).as_str(),
            "session_public_key_hex": crate::hex(k.session_pubkey()),
            "session_model": k.session_config.model,
            "session_expires_at_unix": k.session_config.expires_at_unix,
            "limitations": k.limitations,
        })
    }

    fn evidence(&self) -> Evidence {
        self.evidence
    }

    fn judged_on(&self) -> Option<std::time::Instant> {
        Some(self.judged_on)
    }

    fn seal(
        &self,
        body: &[u8],
        ikm: &[u8; 32],
        now: u64,
    ) -> Result<(Vec<u8>, Box<dyn Opener>), String> {
        let (sealed, pending) = self
            .client
            .seal_chat(body, ikm, now)
            .map_err(|e| e.to_string())?;
        Ok((sealed, Box::new(SdkPending(pending))))
    }
}

struct SdkPending(x0ne_sdk::e2e::Pending);

impl Opener for SdkPending {
    fn open_verified(
        &self,
        sealed: &[u8],
        model_digest_hex: &str,
        now: u64,
    ) -> Result<(Answer, Option<Checked>), String> {
        self.0
            .open_verified(sealed, model_digest_hex, now)
            .map_err(|e| e.to_string())
    }
}

// ── Start-up: what the proxy refuses before it listens ───────────────────────

/// The address to listen on: the loopback's, and no other. The proxy holds
/// the client's API key and spends its quota for whoever reaches it. A word that is no address
/// is not said: it may be a secret pasted for one.
pub fn listen_addr(s: &str) -> Result<SocketAddr, String> {
    let addr: SocketAddr = s
        .parse()
        .map_err(|_| "--listen: expected <ip>:<port>, as 127.0.0.1:8627")?;
    if !addr.ip().is_loopback() {
        return Err(format!(
            "--listen {addr}: not a loopback address. This proxy holds your API key and answers \
             whoever reaches it: it listens on 127.0.0.1 or [::1] only; another machine comes \
             in through an SSH tunnel or a reverse proxy of its own"
        ));
    }
    Ok(addr)
}

/// The most a secret file holds, in bytes: an API key or a local token is one short line.
pub const SECRET_FILE_MAX: u64 = 4096;

/// A secret read from a file only its owner can read (0600 or stricter): opened once, its type
/// and its mode judged on that descriptor, and read from it within [`SECRET_FILE_MAX`]. A link
/// is followed: what it names when opened is what is judged and read. The path is said only
/// once it opened as a regular file: before that the word may be a secret pasted for a path.
pub fn read_secret_file(path: &Path) -> Result<String, String> {
    use std::io::Read as _;
    let f = crate::wire::open_regular(path).map_err(|e| e.to_string())?;
    let meta = f.metadata().map_err(|e| e.to_string())?;
    let mode = meta.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(format!(
            "{}: mode {mode:o}: a secret is read from a regular file of mode 600 (chmod 600)",
            path.display()
        ));
    }
    let mut s = String::new();
    f.take(SECRET_FILE_MAX + 1)
        .read_to_string(&mut s)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if s.len() as u64 > SECRET_FILE_MAX {
        return Err(format!(
            "{}: longer than {SECRET_FILE_MAX} bytes: a secret file holds one short line",
            path.display()
        ));
    }
    let s = s.trim().to_string();
    if s.is_empty() {
        return Err(format!("{}: empty", path.display()));
    }
    Ok(s)
}

/// The least a local token holds, in characters. It is struck out of every line and of every
/// relayed string ([`crate::say`]): a shorter one, `status` say, would strike words of what was
/// verified out with it, and is soon guessed.
pub const LOCAL_TOKEN_MIN: usize = 16;

/// `token`, if a local token can be one: [`LOCAL_TOKEN_MIN`] characters at least, all of them
/// ASCII that prints and is no space, as a header holds them. Its text is not repeated.
fn plain_token(token: String) -> Result<String, String> {
    if token.len() >= LOCAL_TOKEN_MIN && token.bytes().all(|b| b.is_ascii_graphic()) {
        return Ok(token);
    }
    Err(format!(
        "a local token is {LOCAL_TOKEN_MIN} characters at least, letters, digits and signs, \
         without a space (`openssl rand -hex 16` makes one)"
    ))
}

/// The gateway's base URL: HTTPS, its certificate checked (`gateway_client`),
/// or HTTP to a development gateway on this machine. The API key is never
/// sent in clear over a network.
pub fn gateway_url(s: &str) -> Result<String, String> {
    // The value is never said again: it may hold credentials, or be a key pasted in its place.
    let url = reqwest::Url::parse(s).map_err(|e| format!("--gateway: not a URL ({e})"))?;
    // The URL parser writes these hosts so, whatever form the argument took. `localhost` is
    // placed by no resolver: the gateway's client takes it for the loopback (`Names`).
    let host = url.host_str().unwrap_or("");
    let this_machine = host == "localhost"
        || host == "[::1]"
        || host
            .parse::<std::net::Ipv4Addr>()
            .is_ok_and(|a| a.is_loopback());
    match url.scheme() {
        "https" => {}
        "http" if this_machine => {}
        _ => {
            return Err(
                "--gateway: https only (http is taken for an address of 127.0.0.0/8, [::1] or \
                 localhost, which is this machine whatever a resolver says): the API key is \
                 not sent in clear"
                    .into(),
            )
        }
    }
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err("--gateway: a base URL, without user, query or fragment (#)".into());
    }
    // As the parser wrote it, not as it was typed: what is asked is what was judged.
    Ok(url.as_str().trim_end_matches('/').to_string())
}

/// The gateway's URL for `route`, a path then its query if it has one: the base parsed and
/// the route added to its path. A base with a query or a fragment is none: joined as text,
/// what followed its `#` was never sent (2026-12-22). The base is not said: it may hold a secret.
fn gateway_at(base: &str, route: &str) -> Result<reqwest::Url, String> {
    let no_base = "the gateway's address is not a base URL (a query or a fragment in it?)";
    let mut url = reqwest::Url::parse(base).map_err(|_| no_base.to_string())?;
    if url.cannot_be_a_base() || url.query().is_some() || url.fragment().is_some() {
        return Err(no_base.into());
    }
    let (path, query) = match route.split_once('?') {
        Some((path, query)) => (path, Some(query)),
        None => (route, None),
    };
    let path = format!("{}{path}", url.path().trim_end_matches('/'));
    url.set_path(&path);
    url.set_query(query);
    Ok(url)
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PinsFile {
    /// How long a verified key is reused, in seconds ([`key_max_age`]); `--key-max-age-secs`
    /// comes before it.
    key_max_age_secs: Option<u64>,
    models: BTreeMap<String, PinEntry>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PinEntry {
    digest_hex: String,
    reference_file: PathBuf,
    signature_file: PathBuf,
    tlog_proof_file: PathBuf,
    machine_type: String,
    consistency_file: Option<PathBuf>,
    dev_root_file: Option<PathBuf>,
    dev_gce_root_file: Option<PathBuf>,
}

/// A TOML error without the line it quotes: a secret file given as the pins
/// file by mistake must not reach the terminal.
fn toml_refusal(e: &toml::de::Error, text: &str) -> String {
    match e.span().and_then(|s| text.as_bytes().get(..s.start)) {
        Some(before) => {
            #[allow(clippy::naive_bytecount)] // A refusal's message, once: no crate for it.
            let line = before.iter().filter(|&&b| b == b'\n').count() + 1;
            format!("line {line}: {}", e.message())
        }
        None => e.message().to_string(),
    }
}

/// Per model: its digest (hex), and what its node is verified against.
pub type Pins = (BTreeMap<String, String>, BTreeMap<String, Anchor>);

fn read_pins(path: &Path) -> Result<PinsFile, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_pins(path, &text)
}

fn parse_pins(path: &Path, text: &str) -> Result<PinsFile, String> {
    toml::from_str(text).map_err(|e| format!("{}: {}", path.display(), toml_refusal(&e, text)))
}

/// A file the pins name, as this crate reads one (a regular file, never a FIFO).
fn read_named(path: &Path) -> Result<Vec<u8>, String> {
    crate::wire::read_regular(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// `key_max_age_secs` of the pins file, when it names one.
pub fn pinned_key_max_age(path: &Path) -> Result<Option<u64>, String> {
    Ok(read_pins(path)?.key_max_age_secs)
}

/// The pins file: per model, its digest and the signed image reference its
/// node is verified against. Relative paths are the file's directory's.
pub fn load_pins(path: &Path) -> Result<Pins, String> {
    pins_of(
        path,
        read_pins(path)?,
        &read_named,
        &crate::release::consistency_file,
    )
}

/// [`load_pins`] and [`pinned_key_max_age`] from `text`, the pins file at `path` as its caller
/// read it once, each file it names read by `read`: what decides trust is what the caller
/// checked, never a path read again. `path` only places the relative names.
pub fn pins_from(
    path: &Path,
    text: &str,
    read: &dyn Fn(&Path) -> Result<Vec<u8>, String>,
) -> Result<(Pins, Option<u64>), String> {
    let file = parse_pins(path, text)?;
    let age = file.key_max_age_secs;
    let body = |p: &Path| {
        let bytes = read(p)?;
        let max = crate::release::CONSISTENCY_MAX_BYTES;
        if bytes.len() as u64 > max {
            return Err(format!("{}: over {max} bytes", p.display()));
        }
        String::from_utf8(bytes).map_err(|_| format!("{}: not UTF-8", p.display()))
    };
    Ok((pins_of(path, file, read, &body)?, age))
}

/// [`load_pins`], on the file `path` read once, the files it names read by `read`.
fn pins_of(
    path: &Path,
    file: PinsFile,
    read: &dyn Fn(&Path) -> Result<Vec<u8>, String>,
    body: &dyn Fn(&Path) -> Result<String, String>,
) -> Result<Pins, String> {
    let dir = path.parent().unwrap_or(Path::new("."));
    let at = |p: &Path| dir.join(p);
    let (mut pins, mut anchors) = (BTreeMap::new(), BTreeMap::new());
    if file.models.is_empty() {
        return Err(format!("{}: no model", path.display()));
    }
    // `//host/share` and `\\host\share` are another machine's files where a system reads them
    // so: refused on every system, before anything the pins name is read.
    let network = |p: &PathBuf| {
        let p = p.as_os_str().as_encoded_bytes();
        p.starts_with(b"//") || p.starts_with(b"\\\\")
    };
    for (model, e) in &file.models {
        let named = [
            ("reference_file", Some(&e.reference_file)),
            ("signature_file", Some(&e.signature_file)),
            ("tlog_proof_file", Some(&e.tlog_proof_file)),
            ("consistency_file", e.consistency_file.as_ref()),
            ("dev_root_file", e.dev_root_file.as_ref()),
            ("dev_gce_root_file", e.dev_gce_root_file.as_ref()),
        ];
        if let Some((field, _)) = named.iter().find(|(_, p)| p.is_some_and(network)) {
            return Err(format!(
                "{}: {model}: {field}: a network path is refused: the pins name files of \
                 this machine",
                path.display()
            ));
        }
    }
    let mut bodies = BTreeMap::new();
    for (model, e) in file.models {
        crate::unhex_n::<32>(&e.digest_hex)
            .map_err(|why| format!("{}: {model}: digest_hex: {why}", path.display()))?;
        let text = |p: &Path| {
            String::from_utf8(read(p)?).map_err(|_| format!("{}: not UTF-8", p.display()))
        };
        let dev = match (&e.dev_root_file, &e.dev_gce_root_file) {
            (Some(r), Some(g)) => Some(DevAnchors {
                root_der: read(&at(r))?,
                gce_root_der: read(&at(g))?,
            }),
            (None, None) => None,
            _ => {
                return Err(format!(
                    "{}: {model}: dev_root_file and dev_gce_root_file go together",
                    path.display()
                ))
            }
        };
        let release = Signed {
            json: read(&at(&e.reference_file))?,
            signature: read(&at(&e.signature_file))?,
            tlog_proof: text(&at(&e.tlog_proof_file))?,
            machine_type: e.machine_type.clone(),
            consistency: e.consistency_file.and_then(|c| {
                bodies
                    .entry(at(&c))
                    .or_insert_with_key(|file| match body(file) {
                        Ok(text) => Some(text),
                        Err(why) => {
                            say!("WARNING: {model}: consistency_file not taken: {why}");
                            None
                        }
                    })
                    .clone()
            }),
        };
        pins.insert(model.clone(), e.digest_hex.to_ascii_lowercase());
        anchors.insert(model, Anchor { release, dev });
    }
    Ok((pins, anchors))
}

pub struct Cli<'a> {
    pub gateway: &'a str,
    pub key_file: &'a Path,
    pub pins_file: &'a Path,
    pub listen: &'a str,
    pub local_token_file: Option<&'a Path>,
    pub log_memory_dir: Option<&'a Path>,
    /// `--key-max-age-secs`, as given.
    pub key_max_age_secs: Option<&'a str>,
    /// `--retry-guard`: false when `off` ([`RetryGuard`]).
    pub retry_guard: bool,
    /// `--tcb`: the TCB policy every key is verified under ([`crate::tcb::mode`]).
    pub tcb: x0ne_sdk::TcbMode,
    /// `--chat`: the chat page compiled in is served at `/` too ([`router_with_chat`]).
    /// Without it, the API alone ([`router`]).
    pub chat: bool,
}

/// The client to the gateway: certificates checked against the public roots
/// compiled in (webpki-roots), no outbound HTTP proxy, no redirect. An exchange that names no
/// wait has [`ANSWER_TIMEOUT`], its body included: until 2026-12-02, no end (`ask`, `verify`).
/// A connection idle for [`POOL_IDLE`] is closed. Its connections go to one host, under one TLS
/// configuration, and carry one API key: the proxy's, whichever local client asked.
pub fn gateway_client() -> Result<reqwest::Client, String> {
    gateway_client_over(Arc::new(System))
}

/// The system's resolver (getaddrinfo, off the runtime's workers), as reqwest's own asks it.
struct System;

impl reqwest::dns::Resolve for System {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(async move {
            let found = tokio::net::lookup_host((name.as_str(), 0)).await;
            let found: Vec<SocketAddr> = match found {
                Ok(found) => found.collect(),
                Err(e) => return Err(e.into()),
            };
            Ok(Box::new(found.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

/// The resolver the gateway's client asks: `localhost` is the loopback, said here and asked
/// of nobody (`gateway_url` takes http for that name); any other name is `system`'s to place.
struct Names {
    system: Arc<dyn reqwest::dns::Resolve>,
}

impl reqwest::dns::Resolve for Names {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        if name.as_str().eq_ignore_ascii_case("localhost") {
            let loopback = [
                SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, 0)),
                SocketAddr::from((std::net::Ipv6Addr::LOCALHOST, 0)),
            ];
            return Box::pin(
                async move { Ok(Box::new(loopback.into_iter()) as reqwest::dns::Addrs) },
            );
        }
        self.system.resolve(name)
    }
}

/// [`gateway_client`], a host name resolved by `system`: the system's resolver, or a test's.
pub fn gateway_client_over(
    system: Arc<dyn reqwest::dns::Resolve>,
) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .dns_resolver(Arc::new(Names { system }))
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(10))
        .timeout(ANSWER_TIMEOUT)
        .pool_idle_timeout(POOL_IDLE)
        .build()
        .map_err(|e| e.to_string())
}

/// What the proxy says on stderr as it starts with `--retry-guard off`, before it reads any
/// file: the one rule that refuses a client's unnamed retry is off.
pub const RETRY_GUARD_OFF_WARNING: &str =
    "WARNING: --retry-guard off: a client's automatic retry without an Idempotency-Key is sent \
     as a new request, and may be billed twice";

/// What the proxy says of a pinned reference it admitted as it starts, from its provenance
/// (`AdmittedReference::provenance`): who signed it and which log shows it. A rehearsal's
/// (`release::kind`) is a WARNING, never said as a release.
pub fn admitted_line(model: &str, provenance: &Value) -> String {
    let said = |pointer: &str| match provenance.pointer(pointer) {
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
        None => "?".into(),
    };
    let (signer, origin) = (said("/signed_by/primary_fingerprint"), said("/log/origin"));
    match crate::release::kind(provenance) {
        crate::release::Kind::Release => format!(
            "x0ne-proxy: {model}: reference admitted as a release: signed by {signer} (subkey \
             {}), shown in the log {origin}, entry {} of {}",
            said("/signed_by/subkey_fingerprint"),
            said("/log/index"),
            said("/log/size"),
        ),
        crate::release::Kind::Rehearsal => format!(
            "WARNING: {model}: REHEARSAL release: signed by {signer} (TEST key: {}), shown in \
             the log {origin}: {REHEARSAL_WARNING}",
            said("/signed_by/test_key"),
        ),
    }
}

/// The first task can stop even a start blocked in a synchronous file operation.
fn signals() -> Result<(tokio::sync::oneshot::Sender<()>, impl Future<Output = ()>), String> {
    use tokio::signal::unix::{signal, SignalKind};
    use tokio::sync::oneshot;
    let until = tokio::time::Instant::now() + Duration::from_secs(180);
    let mut term = signal(SignalKind::terminate()).map_err(|e| format!("SIGTERM: {e}"))?;
    let mut int = signal(SignalKind::interrupt()).map_err(|e| format!("SIGINT: {e}"))?;
    let (ready, started) = oneshot::channel();
    let (stop, shutdown) = oneshot::channel();
    tokio::spawn(async move {
        tokio::select! {
            biased;
            () = tokio::time::sleep_until(until) => {
                say!("x0ne-proxy did not start within 180 s");
                std::process::exit(1);
            }
            result = started => if result.is_err() { return; },
            _ = term.recv() => std::process::exit(0),
            _ = int.recv() => std::process::exit(0),
        }
        tokio::select! {
            _ = term.recv() => {}
            _ = int.recv() => {}
        }
        if stop.send(()).is_err() {
            return;
        }
        tokio::select! {
            _ = term.recv() => {}
            _ = int.recv() => {}
        }
        std::process::exit(0);
    });
    Ok((ready, async move {
        shutdown.await.expect("the signal task stopped");
    }))
}

pub async fn run(c: Cli<'_>) -> Result<(), String> {
    let (ready, shutdown) = signals()?;
    #[cfg(test)]
    crate::wire::hold::here(c.pins_file, "files");
    if !c.retry_guard {
        say!("x0ne-proxy: {RETRY_GUARD_OFF_WARNING}");
    }
    let addr = listen_addr(c.listen)?;
    // Here and below, a path is said only once it opened: before that, the word may be a
    // secret pasted for one.
    if let Some(dir) = c.log_memory_dir {
        std::fs::read_dir(dir).map_err(|e| format!("--log-memory-dir: {e}"))?;
    }
    let lock = lock_memory(c.log_memory_dir).await?;
    // A secret is named to `say` as soon as it is read: no line after that holds it. A
    // refusal names the option and the cause, never the option's value.
    let local_token = c
        .local_token_file
        .map(|file| {
            read_secret_file(file)
                .and_then(plain_token)
                .map_err(|e| format!("--local-token-file: {e}"))
        })
        .transpose()?;
    if let Some(token) = &local_token {
        crate::say::keep_out(token);
    }
    let gateway = gateway_url(c.gateway)?;
    let api_key = read_secret_file(c.key_file).map_err(|e| format!("--key-file: {e}"))?;
    crate::say::keep_out(&api_key);
    crate::wire::key_id(&api_key)?;
    let pins_text = std::fs::read_to_string(c.pins_file).map_err(|e| format!("--pins: {e}"))?;
    let file = parse_pins(c.pins_file, &pins_text)?;
    let reuse = Reuse::new(key_max_age(c.key_max_age_secs, file.key_max_age_secs)?)
        .keep_warm(WARM_EVERY, WARM_FOR)
        .warm_keys(KEYS_EVERY, WARM_KEY_TIMEOUT);
    let (pins, anchors) = pins_of(
        c.pins_file,
        file,
        &read_named,
        &crate::release::consistency_file,
    )?;
    let dev = anchors.values().any(|a| a.dev.is_some());
    let http = gateway_client()?;
    let keys = Attested::new(
        &gateway,
        &api_key,
        http.clone(),
        anchors,
        c.log_memory_dir.map(Path::to_path_buf),
    )
    .with_tcb(c.tcb);
    keys.settle_memory(lock).await?;
    #[cfg(test)]
    crate::wire::hold::here(c.pins_file, "bind");
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| format!("{addr}: {e}"))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    #[cfg(test)]
    crate::wire::hold::here(c.pins_file, "bound");
    keys.check_chosen()?;
    for (model, provenance) in keys.admitted() {
        say!("{}", admitted_line(&model, &provenance));
    }
    if dev {
        say!("WARNING: {DEV_WARNING}");
    }
    let models = pins.keys().cloned().collect::<Vec<_>>().join(", ");
    let proxy = Arc::new(Proxy {
        gateway: gateway.clone(),
        api_key,
        pins,
        keys: Box::new(keys),
        reuse,
        http,
        local_token,
        bound: addr,
        dev,
        retries: RetryGuard::new(c.retry_guard),
    });
    say!(
        "x0ne-proxy: every question is sealed to a TD key verified here, for {models}; \
         what does not verify is refused; there is no plain path"
    );
    say!("x0ne-proxy: {}", crate::tcb::policy_said(c.tcb, dev));
    match proxy.reuse.max_age_secs() {
        0 => say!("x0ne-proxy: the key is verified again for every request"),
        secs => say!(
            "x0ne-proxy: a verified key is reused for {secs} s at most, never past a \
             deadline of its evidence (session, GPU verdict, collateral, certificates); \
             where the gateway gives it to an ask that starts no node, it is verified now \
             and again ahead of its end, without a request"
        ),
    }
    if proxy.retries.is_on() {
        say!(
            "x0ne-proxy: a call sent with an Idempotency-Key is billed once at most, by the \
             service's rule, however often it is sent; a client's automatic retry \
             ({RETRY_COUNT_HEADER} not 0) without one is refused: send one random \
             Idempotency-Key per call, or set max_retries=0"
        );
    }
    say!("x0ne-proxy: gateway {gateway}");
    if c.chat {
        say!("x0ne-proxy: chat in your browser at http://{addr}/ (the page is in this binary)");
    }
    say!("x0ne-proxy: READY http://{addr}/v1");
    ready.send(()).map_err(|()| "the signal task stopped")?;
    proxy.warm_keys();
    let app = if c.chat {
        router_with_chat(proxy)
    } else {
        router(proxy)
    };
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The steps of `verify_key` ([`why_refused`]).
    const STEPS: [&str; 10] = [
        "measurement",
        "binding",
        "quote",
        "revocation",
        "tcb",
        "gpu",
        "session",
        "document",
        "schema",
        "key",
    ];

    /// Each step of `verify_key` is told by a sentence of its own, a step this proxy does not
    /// know by the general one. 2026-12-12: only `measurement`'s ran in a test, and the proof's
    /// coverage of this file fell under its floor.
    #[test]
    fn each_step_of_a_refusal_is_told_by_a_sentence_of_its_own() {
        let told: Vec<&str> = STEPS.into_iter().map(why_refused).collect();
        for (i, a) in told.iter().enumerate() {
            assert!(told[i + 1..].iter().all(|b| a != b), "{a}");
        }
        assert_eq!(
            why_refused("tcb"),
            "the node's platform is not at a security level this proxy accepts"
        );
        // 2026-12-22: `schema` and `key` were told in `document`'s words.
        assert_eq!(
            why_refused("document"),
            "the node's key document is malformed"
        );
        let general = "the node's proof did not verify";
        assert_eq!(why_refused("a step of a newer SDK"), general);
        assert!(!told.contains(&general));
    }

    /// RFC 4231, test cases 1, 2 and 6 (a key longer than the block).
    #[test]
    fn the_keyed_hash_is_hmac_sha256() {
        let cases: [(&[u8], &[u8], &str); 3] = [
            (
                &[0x0b; 20],
                b"Hi There",
                "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7",
            ),
            (
                b"Jefe",
                b"what do ya want for nothing?",
                "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
            ),
            (
                &[0xaa; 131],
                b"Test Using Larger Than Block-Size Key - Hash Key First",
                "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54",
            ),
        ];
        for (key, message, want) in cases {
            assert_eq!(crate::hex(&hmac_sha256(key, message)), want);
        }
    }

    #[test]
    fn a_retry_count_other_than_0_is_an_automatic_retry() {
        let with = |values: &[&str]| {
            let mut h = HeaderMap::new();
            for v in values {
                h.append(RETRY_COUNT_HEADER, HeaderValue::from_str(v).unwrap());
            }
            automatic_retry(&h)
        };
        assert!(!with(&[]));
        assert!(!with(&["0"]));
        assert!(!with(&["00"]));
        for retry in [
            "1", "2", "10", "abc", "", " 0", "0 ", "-0", "+1", "0x0", "1.0",
        ] {
            assert!(with(&[retry]), "{retry:?}");
        }
        assert!(with(&["0", "1"]));
        assert!(with(&["99999999999999999999999"]));
    }

    /// Worked out apart, with Python's `hmac` and `hashlib`: PRK = HMAC-SHA256(32 zero bytes,
    /// secret), k = HMAC-SHA256(PRK, "x0ne call nonce v1" || 0x01), nonce = HMAC-SHA256(k, key).
    /// The key's id is not part of it (the reference binds it); the secret is.
    #[test]
    fn a_calls_nonce_is_hmac_of_its_key_under_a_key_derived_from_the_api_keys_secret() {
        let nonce = |api_key: &str, key: &[u8]| crate::hex(&call_nonce(api_key, key).unwrap());
        let api_key = "x0ne-sk-0123abcd.TEST-not-a-real-secret";
        assert_eq!(
            nonce(api_key, b"6f1c1d0e-58a1-4c55-9d4e-0b7a51b0a001"),
            "908c983f50fb1161cb967de214ca909de26f245ba488808c18b6b29cf2330dfb"
        );
        let one = "e10c91c16f61cfe92c9b8825f6e31b62c455fed1e22c2367cf22a19d9246e156";
        assert_eq!(nonce(api_key, b"!"), one);
        assert_eq!(nonce("x0ne-sk-ffff0000.TEST-not-a-real-secret", b"!"), one);
        assert_eq!(
            nonce("x0ne-sk-0123abcd.TEST-another-secret", b"!"),
            "2b4d2516b4dd8a1ba6ee124bbdc0bde818789b6c9cc0588f9a9f4a9e00e907b2"
        );
        for no_key in [
            "",
            "sk-0123abcd.secret",
            "x0ne-sk-0123abcd",
            "x0ne-sk-0123abcd.",
        ] {
            assert!(call_nonce(no_key, b"!").is_err(), "{no_key}");
        }
    }

    #[test]
    fn an_idempotency_key_is_1_to_255_bytes_of_visible_ascii_given_once() {
        let of = |values: &[&[u8]]| {
            let mut h = HeaderMap::new();
            for v in values {
                h.append(IDEMPOTENCY_HEADER, HeaderValue::from_bytes(v).unwrap());
            }
            idempotency_key(&h).map(|k| k.map(<[u8]>::to_vec))
        };
        assert_eq!(of(&[]), Ok(None));
        let longest = [b'a'; MAX_IDEMPOTENCY_KEY];
        for taken in [&b"!"[..], b"~", b"!~", b"6f1c1d0e-58a1", &longest] {
            assert_eq!(of(&[taken]), Ok(Some(taken.to_vec())));
        }
        let too_long = [b'a'; MAX_IDEMPOTENCY_KEY + 1];
        for refused in [
            &b""[..],
            b" ",
            b"a b",
            b"a\tb",
            b"a\x80",
            "caf\u{e9}".as_bytes(),
            &too_long,
        ] {
            assert!(of(&[refused]).is_err(), "{refused:?}");
        }
        assert!(of(&[b"a", b"a"]).is_err());
        assert!(of(&[b"a", b"b"]).is_err());
        assert_eq!(MAX_IDEMPOTENCY_KEY, 255);
    }

    /// The gateway's two refusals of a nonce, and nothing else, read as a call already sent.
    #[test]
    fn the_gateways_two_nonce_refusals_are_a_call_already_sent() {
        let relayed = |status: u16, body: &str| Relayed {
            status,
            retry_after: None,
            body: body.as_bytes().to_vec(),
        };
        let coded = |code: &str| format!(r#"{{"error":{{"message":"m","code":"{code}"}}}}"#);
        assert!(duplicate(&relayed(409, &coded("request_nonce_reused"))).is_some());
        assert!(duplicate(&relayed(409, &coded("request_nonce_in_flight"))).is_some());
        assert_eq!(duplicate(&relayed(409, &coded("conflict"))), None);
        assert_eq!(
            duplicate(&relayed(400, &coded("request_nonce_reused"))),
            None
        );
        assert_eq!(duplicate(&relayed(409, "request_nonce_reused")), None);
        assert_eq!(duplicate(&relayed(409, "")), None);
    }

    #[test]
    fn only_the_loopback_is_listened_on() {
        let default = listen_addr(DEFAULT_LISTEN).unwrap();
        assert_eq!(default.ip(), std::net::Ipv4Addr::LOCALHOST);
        assert!(listen_addr("[::1]:8627").is_ok());
        for a in ["0.0.0.0:8627", "[::]:8627", "192.0.2.10:8627"] {
            let e = listen_addr(a).unwrap_err();
            assert!(e.starts_with(&format!("--listen {a}:")), "{e}");
        }
        // What is no address may be a secret pasted for one: it is not said.
        for a in ["localhost:8627", "x0ne-sk-abc.def"] {
            let e = listen_addr(a).unwrap_err();
            assert!(e.starts_with("--listen: expected"), "{e}");
        }
    }

    #[test]
    fn a_secret_is_read_from_a_file_of_mode_600_only() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("key");
        std::fs::write(&f, "x0ne-sk-abc.def\n").unwrap();
        for mode in [0o644, 0o640, 0o604, 0o660] {
            std::fs::set_permissions(&f, std::fs::Permissions::from_mode(mode)).unwrap();
            let e = read_secret_file(&f).unwrap_err();
            assert!(e.contains("chmod 600"), "{e}");
            assert!(!e.contains("x0ne-sk"), "the refusal shows the secret: {e}");
        }
        for mode in [0o600, 0o400] {
            std::fs::set_permissions(&f, std::fs::Permissions::from_mode(mode)).unwrap();
            assert_eq!(read_secret_file(&f).unwrap(), "x0ne-sk-abc.def");
        }
        assert!(read_secret_file(dir.path()).is_err());
        assert!(read_secret_file(&dir.path().join("absent")).is_err());
    }

    #[test]
    fn the_api_key_goes_over_https_or_to_the_loopback_only() {
        assert_eq!(
            gateway_url("https://inference.x0ne.co/").unwrap(),
            "https://inference.x0ne.co"
        );
        assert!(gateway_url("http://127.0.0.1:8626").is_ok());
        assert!(gateway_url("http://localhost:8626").is_ok());
        assert!(gateway_url("http://[::1]:8626").is_ok());
        // Every address of 127.0.0.0/8 is this machine's loopback (ruling of 2026-12-22).
        assert!(gateway_url("http://127.0.0.2:8626").is_ok());
        assert!(gateway_url("http://127.255.255.254:8626").is_ok());
        for u in [
            "http://inference.x0ne.co",
            "http://128.0.0.1:8626",
            "http://[::ffff:127.0.0.1]:8626",
            "http://localhost.:8626",
            "http://sub.localhost:8626",
            "http://192.0.2.1:8626",
            "http://localhost.example.com",
            "http://127.0.0.1.example.com",
            "ftp://127.0.0.1",
            "https://user:pw@inference.x0ne.co",
            "inference.x0ne.co",
        ] {
            assert!(gateway_url(u).is_err(), "{u}");
        }
    }

    /// 2026-12-22: a route was joined to the base as text, so a base with a `#` sent its
    /// requests to the path before it, the bearer with them.
    #[test]
    fn a_base_url_with_a_fragment_is_refused() {
        for u in [
            "https://inference.x0ne.co/#",
            "https://inference.x0ne.co#a",
            "https://inference.x0ne.co/v1/chat/completions#",
            "http://127.0.0.1:8626/v1#/",
        ] {
            let e = gateway_url(u).unwrap_err();
            assert!(e.starts_with("--gateway: "), "{u}: {e}");
        }
        // A path of the base is kept, and written as the parsed URL writes it.
        assert_eq!(
            gateway_url("https://inference.x0ne.co/base/").unwrap(),
            "https://inference.x0ne.co/base"
        );
    }

    #[test]
    fn a_secret_file_is_read_within_a_bound() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("key");
        std::fs::write(&f, format!("x0ne-sk-abc.{}\n", "d".repeat(1 << 20))).unwrap();
        std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o600)).unwrap();
        let e = read_secret_file(&f).unwrap_err();
        assert!(e.contains("longer than"), "{e}");
        assert!(!e.contains("ddd"), "the refusal shows the secret: {e}");
    }

    /// 2026-12-22: a key pasted where the gateway's address or a file's name
    /// goes, or credentials in the address, came back whole in the refusal.
    #[test]
    fn a_start_refused_never_repeats_a_value_that_may_be_a_secret() {
        for pasted in [
            "x0ne-sk-k1.s3cr3t-half",
            "https://user:s3cr3t-half@gateway.example",
            "https://gateway.example/?key=s3cr3t-half",
            "http://s3cr3t-half.example",
        ] {
            let e = gateway_url(pasted).unwrap_err();
            assert!(e.starts_with("--gateway: "), "{e}");
            assert!(!e.contains("s3cr3t"), "the refusal repeats the value: {e}");
        }
        let e = read_secret_file(Path::new("x0ne-sk-k1.s3cr3t-half")).unwrap_err();
        assert!(!e.contains("s3cr3t"), "the refusal repeats the value: {e}");
    }

    /// 2026-12-22: the gateway holds the bearer, and a secret half of letters,
    /// digits and `_` passed for an error code, and was logged.
    #[test]
    fn a_code_of_the_gateway_is_said_when_it_is_a_known_one_else_as_a_fixed_word() {
        let said = |code: &str| {
            let body = json!({ "error": { "message": "m", "type": "t", "param": null,
                "code": code } });
            not_served(&Relayed {
                status: 402,
                retry_after: None,
                body: body.to_string().into_bytes(),
            })
        };
        for known in [
            "invalid_api_key",
            "node_not_up",
            "node_starting",
            "insufficient_quota",
            "rate_limit_exceeded",
        ] {
            assert_eq!(said(known), format!("not served by the gateway: {known}"));
        }
        for unknown in [
            "s3cr3t_half_s3cr3t_half",
            "a_code_no_gateway_answered_on_2026_12_22",
        ] {
            assert_eq!(
                said(unknown),
                "not served by the gateway: unlisted_code",
                "{unknown}"
            );
        }
    }

    /// 2026-12-22: `http://localhost` was taken on its name alone, and the
    /// bearer went in clear wherever the machine's resolver placed that name.
    #[tokio::test]
    async fn the_gateways_client_asks_no_resolver_where_localhost_is() {
        use std::sync::atomic::{AtomicU64, Ordering};
        struct Elsewhere(SocketAddr, Arc<AtomicU64>);
        impl reqwest::dns::Resolve for Elsewhere {
            fn resolve(&self, _: reqwest::dns::Name) -> reqwest::dns::Resolving {
                self.1.fetch_add(1, Ordering::SeqCst);
                let there = self.0;
                Box::pin(async move { Ok(Box::new(std::iter::once(there)) as reqwest::dns::Addrs) })
            }
        }
        let says = |word: &'static str| Router::new().fallback(move || async move { word });
        let here = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = here.local_addr().unwrap().port();
        // Another address, the same port: where a resolver that lies places `localhost`.
        let there = tokio::net::TcpListener::bind(("127.0.0.2", port))
            .await
            .unwrap();
        let elsewhere = there.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(here, says("this machine")).await.unwrap() });
        tokio::spawn(async move { axum::serve(there, says("elsewhere")).await.unwrap() });
        let asked = Arc::new(AtomicU64::new(0));
        let client = gateway_client_over(Arc::new(Elsewhere(elsewhere, asked.clone()))).unwrap();
        let get = |host: &str| client.get(format!("http://{host}:{port}/")).send();
        let r = get("localhost").await.unwrap();
        assert_eq!(r.text().await.unwrap(), "this machine");
        assert_eq!(
            asked.load(Ordering::SeqCst),
            0,
            "the resolver was asked where localhost is"
        );
        // Any other name is the resolver's to place.
        let r = get("gateway.test").await.unwrap();
        assert_eq!(r.text().await.unwrap(), "elsewhere");
        assert_eq!(asked.load(Ordering::SeqCst), 1);
    }

    /// What the comparison answers, not how long it takes: no test here measures a time.
    #[test]
    fn two_secrets_are_the_same_when_every_byte_is() {
        assert!(same_secret(b"l0cal-t0ken", b"l0cal-t0ken"));
        assert!(same_secret(b"", b""));
        for other in [
            &b""[..],
            b"l0cal-t0ke",
            b"l0cal-t0ken ",
            b"l0cal-t0keN",
            b"L0cal-t0ken",
        ] {
            assert!(!same_secret(other, b"l0cal-t0ken"), "{other:?}");
            assert!(!same_secret(b"l0cal-t0ken", other), "{other:?}");
        }
    }

    #[test]
    fn a_listener_is_asked_under_its_address_and_port_and_localhost_where_it_is_that() {
        let of = |bound: &str| authorities(bound.parse().unwrap());
        assert_eq!(of("127.0.0.1:8627"), ["127.0.0.1:8627", "localhost:8627"]);
        assert_eq!(of("[::1]:8627"), ["[::1]:8627", "localhost:8627"]);
        // Another address of 127.0.0.0/8 is not what `localhost` names.
        assert_eq!(of("127.0.0.2:8627"), ["127.0.0.2:8627"]);
        // HTTP's own port is the one a client leaves out.
        assert_eq!(
            of("127.0.0.1:80"),
            ["127.0.0.1:80", "127.0.0.1", "localhost:80", "localhost"]
        );
        assert_eq!(of("127.0.0.2:80"), ["127.0.0.2:80", "127.0.0.2"]);
    }

    #[test]
    fn the_sealed_body_drops_stream_and_binds_the_reference() {
        let mut v = json!({ "model": "m", "stream": true, "stream_options": { "include_usage": true },
            "messages": [], "x0ne": { "conversation": "new" } });
        let body: Value = serde_json::from_slice(&sealed_body(&mut v, "ab").unwrap()).unwrap();
        assert_eq!(
            body,
            json!({ "model": "m", "messages": [], "x0ne": { "conversation": "new", "reference": "ab" } })
        );
        assert!(sealed_body(&mut json!({ "x0ne": 1 }), "ab").is_err());
        assert!(sealed_body(&mut json!([1]), "ab").is_err());
    }

    #[test]
    fn a_pins_file_names_a_digest_and_a_reference_per_model() {
        let dir = tempfile::tempdir().unwrap();
        for f in ["r.json", "r.sig", "r.proof", "root.der", "gce.der"] {
            std::fs::write(dir.path().join(f), "x").unwrap();
        }
        let write = |text: &str| {
            let p = dir.path().join("pins.toml");
            std::fs::write(&p, text).unwrap();
            p
        };
        let base = format!(
            "[models.\"qwen3:0.6b\"]\ndigest_hex = \"{}\"\nreference_file = \"r.json\"\n\
             signature_file = \"r.sig\"\ntlog_proof_file = \"r.proof\"\nmachine_type = \"a3-highgpu-1g\"\n",
            "AB".repeat(32)
        );
        let (pins, anchors) = load_pins(&write(&base)).unwrap();
        assert_eq!(pins["qwen3:0.6b"], "ab".repeat(32));
        assert!(anchors["qwen3:0.6b"].dev.is_none());
        let dev = format!("{base}dev_root_file = \"root.der\"\ndev_gce_root_file = \"gce.der\"\n");
        assert!(load_pins(&write(&dev)).unwrap().1["qwen3:0.6b"]
            .dev
            .is_some());
        for bad in [
            format!("{base}dev_root_file = \"root.der\"\n"),
            format!("{base}surprise = 1\n"),
            base.replace(&"AB".repeat(32), "abcd"),
            base.replace("r.sig", "absent.sig"),
            "[models]\n".to_string(),
        ] {
            assert!(load_pins(&write(&bad)).is_err(), "{bad}");
        }
    }

    /// A file the pins name by a network path (two slashes or two backslashes first) is
    /// refused on every system, before anything is read: on another system than this one such
    /// a name is another machine's file.
    #[test]
    fn a_file_the_pins_name_by_a_network_path_is_refused_unread() {
        let read = std::sync::Mutex::new(Vec::new());
        let reading = |p: &Path| -> Result<Vec<u8>, String> {
            read.lock().unwrap().push(p.to_path_buf());
            Ok(b"x".to_vec())
        };
        let pins = |field: &str, named: &str| {
            let mut entry = BTreeMap::from([
                ("reference_file", "r.json"),
                ("signature_file", "r.sig"),
                ("tlog_proof_file", "r.proof"),
            ]);
            entry.insert(field, named);
            let files: String = entry
                .iter()
                .map(|(k, v)| format!("{k} = '{v}'\n"))
                .collect();
            format!(
                "[models.m]\ndigest_hex = \"{}\"\nmachine_type = \"a3-highgpu-1g\"\n{files}",
                "ab".repeat(32)
            )
        };
        let at = Path::new("/etc/x0ne/pins.toml");
        assert!(pins_from(at, &pins("reference_file", "r.json"), &reading).is_ok());
        read.lock().unwrap().clear();
        for named in [
            "//server/share/r.json",
            r"\\server\share\r.json",
            "//r.json",
            r"\\r.json",
        ] {
            for field in [
                "reference_file",
                "signature_file",
                "tlog_proof_file",
                "consistency_file",
            ] {
                let e = pins_from(at, &pins(field, named), &reading)
                    .err()
                    .unwrap_or_else(|| panic!("{field} = {named} was taken"));
                assert!(e.contains("network path"), "{field} = {named}: {e}");
                assert!(e.contains(field), "{field} = {named}: {e}");
            }
        }
        let read = read.lock().unwrap();
        assert!(read.is_empty(), "read before the refusal: {read:?}");
    }

    /// The pins come from the text given and the files read through `read`: other pins put at
    /// the path once the caller read it, then again while the named files are read, are never read.
    #[test]
    fn pins_from_text_never_read_the_pins_file_again() {
        let dir = tempfile::tempdir().unwrap();
        for f in ["r.json", "r.sig", "r.proof"] {
            std::fs::write(dir.path().join(f), "x").unwrap();
        }
        let p = dir.path().join("pins.toml");
        let pins = |digest: &str, age: u64| {
            format!(
                "key_max_age_secs = {age}\n[models.m]\ndigest_hex = \"{digest}\"\n\
                 reference_file = \"r.json\"\nsignature_file = \"r.sig\"\n\
                 tlog_proof_file = \"r.proof\"\nmachine_type = \"a3-highgpu-1g\"\n"
            )
        };
        let checked = pins(&"aa".repeat(32), 120);
        std::fs::write(&p, pins(&"bb".repeat(32), 5)).unwrap();
        let reads = std::cell::Cell::new(0);
        let swap = |named: &Path| {
            reads.set(reads.get() + 1);
            std::fs::write(&p, pins(&"bb".repeat(32), 5)).unwrap();
            read_named(named)
        };
        let ((digests, _), age) = pins_from(&p, &checked, &swap).unwrap();
        assert_eq!(
            (digests["m"].as_str(), age),
            ("aa".repeat(32).as_str(), Some(120))
        );
        assert_eq!(
            reads.get(),
            3,
            "the reference, its signature and its log proof"
        );
    }

    #[test]
    fn one_consistency_file_is_read_once_for_two_models() {
        let model = |id| {
            format!(
                "[models.{id}]\ndigest_hex = '{}'\nmachine_type = 'a3-highgpu-1g'\n\
             reference_file = 'r'\nsignature_file = 's'\ntlog_proof_file = 'p'\n\
             consistency_file = 'body'\n",
                "ab".repeat(32)
            )
        };
        let reads = std::cell::Cell::new(0);
        let read = |file: &Path| {
            if file.ends_with("body") {
                reads.set(reads.get() + 1);
            }
            Ok(b"same bytes".to_vec())
        };
        let text = model("m") + &model("n");
        let ((_, anchors), _) = pins_from(Path::new("pins"), &text, &read).unwrap();
        assert_eq!(reads.get(), 1);
        for id in ["m", "n"] {
            assert_eq!(
                anchors[id].release.consistency.as_deref(),
                Some("same bytes")
            );
        }
    }

    #[test]
    fn a_key_file_given_as_the_pins_file_is_refused_without_being_quoted() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("x0ne.key");
        std::fs::write(&f, "x0ne-sk-k1.s3cr3t-half\n").unwrap();
        let e = load_pins(&f).err().expect("refused");
        assert!(e.contains("line 1"), "{e}");
        assert!(!e.contains("s3cr3t"), "the refusal quotes the file: {e}");
    }

    #[test]
    fn a_refusal_of_the_gateway_is_logged_by_its_error_code() {
        let relayed = |body: String| Relayed {
            status: 401,
            retry_after: None,
            body: body.into_bytes(),
        };
        let shaped = |code: &str| {
            json!({ "error": { "message": "m", "type": "t", "param": null, "code": code } })
                .to_string()
        };
        for code in [
            "invalid_api_key",
            "payment_failed",
            "first_payment_required",
            "node_starting",
            "gateway_unreachable",
        ] {
            assert_eq!(
                not_served(&relayed(shaped(code))),
                format!("not served by the gateway: {code}")
            );
        }
        let late = unanswered(Duration::from_secs(10));
        assert_eq!(
            not_served(&late),
            "not served by the gateway: no_answer_in_time"
        );
        let forged = own(503, "log_memory_left_to_a_request", "");
        assert_eq!(
            not_served(&forged),
            "not served by the gateway: log_memory_left_to_a_request"
        );
        assert!(!node_not_up(&forged));
        // No code, or one that would write a line of its own: the status alone tells.
        for body in [
            String::new(),
            "<html>".into(),
            shaped("a\nfake line"),
            shaped(&"x".repeat(65)),
        ] {
            assert_eq!(
                not_served(&relayed(body)),
                "not served by the gateway: no error code"
            );
        }
    }

    #[test]
    fn a_log_memory_file_is_named_after_its_model_without_a_path_in_it() {
        let d = Path::new("/m");
        let a = memory_file(d, "qwen3:0.6b");
        assert!(a.starts_with("/m") && a.parent() == Some(d));
        assert_ne!(a, memory_file(d, "qwen3_0.6b"));
        assert_eq!(memory_file(d, "../../etc/x").parent(), Some(d));
    }

    /// The gateway holds the node's key while an on-demand node starts, `start_wait_secs`
    /// (240 s by default), then answers `503 node_starting`. The proxy must wait that long and
    /// hand the 503 on; a shorter wait turns it into a 502 `gateway_unreachable`.
    #[tokio::test]
    async fn a_key_held_while_the_node_starts_is_waited_for_not_called_unreachable() {
        let at_gateway = Arc::new(tokio::sync::Notify::new());
        let reached = at_gateway.clone();
        let gateway = Router::new().route(
            "/v2/e2e/key",
            get(move || {
                let reached = reached.clone();
                async move {
                    reached.notify_one();
                    tokio::time::sleep(Duration::from_secs(240)).await;
                    // The answer crosses a socket: the paused clock must not run ahead of it.
                    tokio::time::resume();
                    let body = json!({ "error": { "message": "the node is starting",
                        "type": "server_error", "param": null, "code": "node_starting" } });
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        [(header::RETRY_AFTER, "30")],
                        Json(body),
                    )
                }
            }),
        );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, gateway).await.unwrap() });
        let a = Attested::new(
            &url,
            "x0ne-sk-k1.secret",
            reqwest::Client::new(),
            BTreeMap::new(),
            None,
        );
        let asked = tokio::spawn(async move {
            a.get("/v2/e2e/key?model=m&nonce=00", "key document", KEY_TIMEOUT)
                .await
                .map(drop)
        });
        // Paused once the request is at the gateway: the 240 s then pass in no time.
        at_gateway.notified().await;
        tokio::time::pause();
        match asked.await.unwrap() {
            Err(KeyRefusal::Gateway(r)) => assert_eq!(
                (r.status, r.retry_after.as_deref()),
                (503, Some("30")),
                "{}",
                String::from_utf8_lossy(&r.body)
            ),
            other => panic!("{other:?}"),
        }
    }

    /// A gateway whose every answer is `body`, as JSON, under `code`.
    async fn gateway_answering(code: u16, body: Value) -> String {
        gateway_sending(code, body.to_string().into_bytes()).await
    }

    /// A gateway whose every answer is the bytes of `body`, said JSON, under `code`, with a
    /// `Retry-After` of 7 seconds.
    async fn gateway_sending(code: u16, body: Vec<u8>) -> String {
        let code = StatusCode::from_u16(code).unwrap();
        let body = Bytes::from(body);
        let app = Router::new().fallback(move || {
            let body = body.clone();
            let headers = [
                (header::CONTENT_TYPE, "application/json"),
                (header::RETRY_AFTER, "7"),
            ];
            async move { (code, headers, body) }
        });
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        url
    }

    /// `shape` of a filler, as JSON of exactly `len` bytes.
    fn padded(len: usize, shape: fn(String) -> Value) -> Vec<u8> {
        let empty = shape(String::new()).to_string().len();
        let body = shape("x".repeat(len - empty)).to_string().into_bytes();
        assert_eq!(body.len(), len);
        body
    }

    /// The key source of a proxy pointed at `gateway`, with no reference pinned.
    fn attested(gateway: &str) -> Attested {
        let http = gateway_client().unwrap();
        Attested::new(gateway, "x0ne-sk-k1.secret", http, BTreeMap::new(), None)
    }

    #[test]
    fn a_key_source_verifies_under_transparent_until_strict_is_asked() {
        let a = attested("http://127.0.0.1:1");
        assert_eq!(a.tcb, x0ne_sdk::TcbMode::Transparent);
        assert_eq!(
            a.with_tcb(x0ne_sdk::TcbMode::Strict).tcb,
            x0ne_sdk::TcbMode::Strict
        );
    }

    /// The usage page asked of a proxy pointed at `gateway`: the status, the `Retry-After` and
    /// the body the local client is handed.
    async fn usage_through(gateway: String) -> (u16, Option<String>, Bytes) {
        let p = Arc::new(Proxy {
            keys: Box::new(attested(&gateway)),
            gateway,
            api_key: "x0ne-sk-k1.secret".into(),
            pins: BTreeMap::new(),
            reuse: Reuse::new(0),
            http: gateway_client().unwrap(),
            local_token: None,
            bound: "127.0.0.1:8627".parse().unwrap(),
            dev: false,
            retries: RetryGuard::new(true),
        });
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8627"));
        let r = usage(AxState(p), headers, Query(BTreeMap::new())).await;
        let retry = r.headers().get(header::RETRY_AFTER);
        let retry = retry.map(|v| v.to_str().unwrap().to_string());
        let status = r.status().as_u16();
        let body = axum::body::to_bytes(r.into_body(), usize::MAX).await;
        (status, retry, body.unwrap())
    }

    /// The key document's own ask ([`Attested::get`]), and no more of its verification.
    struct Asks(Attested);

    impl KeySource for Asks {
        fn key<'a>(&'a self, _: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
            Box::pin(async {
                let ask = "/v2/e2e/key?model=m&nonce=00";
                let got = self.0.get(ask, "key document", KEY_TIMEOUT).await?;
                panic!("a document from a gateway out of reach: {got}")
            })
        }
    }

    /// The message of the 502 a question of model `m` is refused with when `keys` gives no key.
    async fn told(keys: impl KeySource + 'static) -> String {
        let p = Arc::new(Proxy {
            keys: Box::new(keys),
            gateway: "http://127.0.0.1:9".into(),
            api_key: "x0ne-sk-k1.secret".into(),
            pins: BTreeMap::new(),
            reuse: Reuse::new(0),
            http: gateway_client().unwrap(),
            local_token: None,
            bound: "127.0.0.1:8627".parse().unwrap(),
            dev: false,
            retries: RetryGuard::new(true),
        });
        let r = match p.verified_key("m").await {
            Err(r) => r,
            Ok(_) => panic!("a key"),
        };
        assert_eq!(r.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(r.headers().get(RELAYED_HEADER), None);
        let body = axum::body::to_bytes(r.into_body(), usize::MAX).await;
        let v: Value = serde_json::from_slice(&body.unwrap()).unwrap();
        assert_eq!(v["error"]["type"], "x0ne_proxy_refusal");
        assert_eq!(v["error"]["code"], "td_key_refused");
        v["error"]["message"].as_str().unwrap().to_string()
    }

    /// A node refused at a step of `verify_key`, as [`crate::release::verify`] hands it on.
    struct RefusedAt(&'static str);

    impl KeySource for RefusedAt {
        fn key<'a>(&'a self, _: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
            Box::pin(async {
                Err(crate::release::Refused {
                    step: self.0,
                    detail: format!("verify_key: {}: said (code 65)", self.0),
                }
                .into())
            })
        }
    }

    /// Another image than the pinned one is refused the same way at each send: that refusal says
    /// what to do. Every other step's keeps its words, and all of them the detail and its code.
    #[tokio::test]
    async fn only_the_measurements_refusal_says_that_sending_again_will_not_help() {
        for step in STEPS.into_iter().chain(["a step of a newer SDK"]) {
            let next = match step {
                "measurement" => {
                    ". Sending it again will not help. If x0ne has announced a new image, write \
                     its pins and restart x0ne-proxy. If not, stop here and tell x0ne"
                }
                _ => "",
            };
            let why = why_refused(step);
            assert_eq!(
                told(RefusedAt(step)).await,
                format!(
                    "{why}; the question was not sent{next} (verify_key: {step}: said (code 65))"
                )
            );
        }
    }

    /// No answer came from the gateway, so no word of a refusal is its own: nothing says they
    /// are ([`RELAYED_HEADER`]). Until 2026-12-22 the key document's ask said so.
    #[tokio::test]
    async fn a_gateway_out_of_reach_is_said_in_this_proxys_own_words() {
        for took_the_ask in [false, true] {
            out_of_reach(took_the_ask).await;
        }
    }

    /// A gateway nothing listens for, or one that took the ask, and with it the API key, and
    /// hung up: of the two, only that the question stayed here is true.
    async fn out_of_reach(took_the_ask: bool) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gateway = format!("http://{}", l.local_addr().unwrap());
        if took_the_ask {
            tokio::spawn(async move {
                use tokio::io::AsyncReadExt as _;
                let (mut s, _) = l.accept().await.unwrap();
                assert!(s.read(&mut [0; 4096]).await.unwrap() > 0);
            });
        } else {
            drop(l);
        }
        let p = Arc::new(Proxy {
            keys: Box::new(Asks(attested(&gateway))),
            gateway,
            api_key: "x0ne-sk-k1.secret".into(),
            pins: BTreeMap::new(),
            reuse: Reuse::new(0),
            http: gateway_client().unwrap(),
            local_token: None,
            bound: "127.0.0.1:8627".parse().unwrap(),
            dev: false,
            retries: RetryGuard::new(true),
        });
        let r = match p.verified_key("m").await {
            Err(r) => r,
            Ok(_) => panic!("a key from a gateway out of reach"),
        };
        assert_eq!(r.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(r.headers().get(RELAYED_HEADER), None);
        let body = axum::body::to_bytes(r.into_body(), usize::MAX).await;
        let v: Value = serde_json::from_slice(&body.unwrap()).unwrap();
        assert_eq!(v["error"]["code"], "gateway_unreachable");
        assert_eq!(v["error"]["type"], "x0ne_proxy_refusal");
        let said = v["error"]["message"].as_str().unwrap();
        assert!(
            said.starts_with("the gateway is unreachable: ")
                && said.ends_with(". The question was not sent"),
            "{said}"
        );
    }

    /// The local token is struck out of every line and of every relayed string: a short one
    /// would strike words of the verification out with it, and is soon guessed.
    #[test]
    fn a_local_token_is_sixteen_plain_characters_at_least() {
        for (token, taken) in [
            ("status", false),
            ("OutOfDate", false),
            ("fifteen-letters", false),
            ("sixteen-letters.", true),
            ("sixteen letters.", false),
            ("sixteen-lett\u{e9}rs.", false),
        ] {
            let judged = plain_token(token.to_string());
            assert_eq!(judged.is_ok(), taken, "{token}: {judged:?}");
            if let Err(e) = judged {
                assert!(!e.contains(token), "the refusal quotes the token: {e}");
            }
        }
    }

    /// A key source that verifies nothing, and says what it admitted each model's reference as.
    struct Admitted(BTreeMap<String, crate::release::Kind>);

    impl KeySource for Admitted {
        fn key<'a>(&'a self, _: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
            Box::pin(async { Err(KeyRefusal::unverified("no key in this test", "none")) })
        }

        fn release_kind(&self, model: &str) -> Option<crate::release::Kind> {
            self.0.get(model).copied()
        }
    }

    /// `GET /v1/models` of a proxy whose key source admitted `kinds`, every model of `pinned`
    /// pinned: its `x0ne-warning`, and each model's `x0ne.release_kind`.
    async fn models_of(
        pinned: &[&str],
        kinds: &[(&str, crate::release::Kind)],
        dev: bool,
    ) -> (Option<String>, Vec<Value>) {
        let kinds = kinds.iter().map(|(m, k)| (m.to_string(), *k)).collect();
        let p = Arc::new(Proxy {
            keys: Box::new(Admitted(kinds)),
            gateway: "http://127.0.0.1:9".into(),
            api_key: "x0ne-sk-k1.secret".into(),
            pins: pinned
                .iter()
                .map(|m| (m.to_string(), "00".repeat(32)))
                .collect(),
            reuse: Reuse::new(0),
            http: gateway_client().unwrap(),
            local_token: None,
            bound: "127.0.0.1:8627".parse().unwrap(),
            dev,
            retries: RetryGuard::new(true),
        });
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, HeaderValue::from_static("127.0.0.1:8627"));
        let r = models(AxState(p), headers).await;
        let warning = r.headers().get("x0ne-warning");
        let warning = warning.map(|v| v.to_str().unwrap().to_string());
        let body = axum::body::to_bytes(r.into_body(), usize::MAX).await;
        let v: Value = serde_json::from_slice(&body.unwrap()).unwrap();
        let kinds = v["data"].as_array().unwrap().iter();
        (
            warning,
            kinds.map(|m| m["x0ne"]["release_kind"].clone()).collect(),
        )
    }

    /// Until 2026-12-10 a proxy built on a rehearsal's keys said nothing of it: its relay said
    /// `"test": false`. A pinned model whose reference was admitted as a rehearsal's is named one
    /// in the models' list, and the warning every answer carries says it; a release's is not.
    #[tokio::test]
    async fn a_rehearsals_reference_is_said_in_the_models_list_and_in_the_warning() {
        use crate::release::Kind::{Rehearsal, Release};
        let all = ["a", "b", "c"];
        let (warning, kinds) = models_of(&all, &[("a", Release), ("b", Rehearsal)], false).await;
        assert_eq!(warning.as_deref(), Some(REHEARSAL_WARNING));
        assert_eq!(kinds, [json!("release"), json!("rehearsal"), Value::Null]);
        let (warning, kinds) = models_of(&all, &[("a", Release), ("c", Release)], false).await;
        assert_eq!(warning, None);
        assert_eq!(kinds, [json!("release"), Value::Null, json!("release")]);
        // A model this proxy does not pin warns of nothing.
        let (warning, _) = models_of(&["a"], &[("a", Release), ("b", Rehearsal)], false).await;
        assert_eq!(warning, None);
        // Development anchors are said first: their references are the TEST key's.
        let (warning, kinds) = models_of(&["b"], &[("b", Rehearsal)], true).await;
        assert_eq!(warning.as_deref(), Some(DEV_WARNING));
        assert_eq!(kinds, [json!("rehearsal")]);
        assert_ne!(REHEARSAL_WARNING, DEV_WARNING);
        assert!(REHEARSAL_WARNING.is_ascii() && REHEARSAL_WARNING.contains("rehearsal"));
    }

    /// The line of the start: a release's signer and log, a rehearsal's as a WARNING; a
    /// provenance that lacks a field is a rehearsal's, its missing parts shown as `?`.
    #[test]
    fn the_start_says_what_each_reference_was_admitted_as() {
        let provenance = |origin: &str, test_key: bool| {
            json!({
                "signed_by": {
                    "primary_fingerprint": "AA11",
                    "subkey_fingerprint": "BB22",
                    "test_key": test_key,
                },
                "log": { "origin": origin, "index": 1, "size": 2 },
            })
        };
        assert_eq!(
            admitted_line("m", &provenance("x0ne.co/tlog/engine", false)),
            "x0ne-proxy: m: reference admitted as a release: signed by AA11 (subkey BB22), \
             shown in the log x0ne.co/tlog/engine, entry 1 of 2"
        );
        for (origin, test_key) in [
            ("rehearsal.x0ne.example/engine/tlog", false),
            ("x0ne.co/tlog/engine", true),
        ] {
            let line = admitted_line("m", &provenance(origin, test_key));
            let head = format!(
                "WARNING: m: REHEARSAL release: signed by AA11 (TEST key: {test_key}), shown in \
                 the log {origin}: "
            );
            assert_eq!(line, format!("{head}{REHEARSAL_WARNING}"));
        }
        let line = admitted_line("m", &json!({}));
        assert!(
            line.starts_with("WARNING: m: REHEARSAL release: signed by ? (TEST key: ?), shown"),
            "{line}"
        );
    }

    /// The statuses a document is asked under in the tests below: 200, and what is not one.
    const STATUSES: [u16; 13] = [
        200, 201, 203, 204, 206, 301, 302, 304, 400, 401, 404, 500, 503,
    ];

    /// What the local client is handed for the gateway's `code`: an error's status as it came,
    /// a 502 for any other.
    fn handed(code: u16) -> u16 {
        if code >= 400 {
            code
        } else {
            502
        }
    }

    /// Until 2026-12-02 a key document or a collateral was read under any 2xx. Each is a 200, as
    /// it is to the gateway's admission: any other status is the gateway's refusal, nothing of
    /// its body is read as a document, and the local client gets a 502 when it is no error's.
    #[tokio::test]
    async fn a_key_document_is_read_under_a_200_only() {
        let doc = json!({ "schema": "made up" });
        for code in STATUSES {
            let a = attested(&gateway_answering(code, doc.clone()).await);
            let got = a
                .get("/v2/e2e/key?model=m&nonce=00", "key document", KEY_TIMEOUT)
                .await;
            if code == 200 {
                assert_eq!(got.ok(), Some(doc.clone()), "HTTP 200");
                continue;
            }
            let r = match got {
                Err(KeyRefusal::Gateway(r)) => r,
                other => panic!("HTTP {code}: {other:?}"),
            };
            assert_eq!(r.status, code);
            assert_eq!(relay(r).status().as_u16(), handed(code), "HTTP {code}");
        }
    }

    /// Until 2026-12-02 the usage page was passed on under any 2xx. It is a 200: any other
    /// status is the gateway's refusal, and what came under it is not passed on as a page.
    #[tokio::test]
    async fn a_usage_page_is_passed_on_under_a_200_only() {
        let page = json!({ "object": "x0ne.usage", "lines": [] });
        for code in STATUSES {
            let gateway = gateway_answering(code, page.clone()).await;
            let (status, _, body) = usage_through(gateway).await;
            let said = String::from_utf8_lossy(&body).into_owned();
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            if code == 200 {
                assert_eq!((status, &v), (200, &page), "HTTP 200: {said}");
                continue;
            }
            assert_eq!(status, handed(code), "HTTP {code}: {said}");
            assert_eq!(v["error"]["code"], "gateway_error", "HTTP {code}: {said}");
            let message = format!("the gateway answered HTTP {code} without an error body");
            assert_eq!(v["error"]["message"], message.as_str(), "HTTP {code}");
        }
    }

    /// The gateway's refusal is read within `ERROR_BODY_MAX` (2026-12-02; whole before, 1 MiB as
    /// any length). At the bound it is handed back as it came; past it, a refusal without a
    /// body, under the gateway's status, with its `Retry-After`.
    #[tokio::test]
    async fn a_gateway_refusal_past_its_bound_is_not_relayed() {
        use crate::wire::ERROR_BODY_MAX;
        let refusal = |pad: String| json!({ "error": { "message": pad, "type": "server_error", "param": null, "code": "answer_timeout" } });
        let gateway = gateway_sending(503, padded(ERROR_BODY_MAX, refusal)).await;
        let (status, retry, body) = usage_through(gateway).await;
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            (status, v["error"]["code"].as_str(), retry.as_deref()),
            (503, Some("answer_timeout"), Some("7"))
        );
        assert_eq!(body.len(), ERROR_BODY_MAX);
        for len in [ERROR_BODY_MAX + 1, 1 << 20] {
            let gateway = gateway_sending(503, padded(len, refusal)).await;
            let (status, retry, body) = usage_through(gateway.clone()).await;
            assert!(body.len() < 1024, "{len}: {} bytes handed back", body.len());
            let v: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(
                (status, v["error"]["code"].as_str(), retry.as_deref()),
                (503, Some("gateway_error"), Some("7")),
                "{len}"
            );
            let message = "the gateway answered HTTP 503 without an error body";
            assert_eq!(v["error"]["message"], message, "{len}");
            // The same read under a key document that is not served.
            match attested(&gateway)
                .get("/v2/e2e/key?model=m&nonce=00", "key document", KEY_TIMEOUT)
                .await
            {
                Err(KeyRefusal::Gateway(r)) => {
                    assert_eq!((r.status, r.body.len()), (503, 0), "{len}");
                    assert_eq!(r.retry_after.as_deref(), Some("7"));
                }
                other => panic!("{len}: {:?}", other.map(drop)),
            }
        }
    }

    /// The usage page is read within `USAGE_MAX`. At the bound it is passed on as it came. Until
    /// 2026-12-02 a longer one was read whole and passed on, whatever its length: it is refused
    /// now, and nothing of it is handed to the local client.
    #[tokio::test]
    async fn a_usage_page_past_its_bound_is_refused() {
        use crate::wire::USAGE_MAX;
        let page = |pad: String| json!({ "object": "x0ne.usage", "pad": pad });
        let at = padded(USAGE_MAX, page);
        let (status, _, body) = usage_through(gateway_sending(200, at.clone()).await).await;
        assert_eq!(status, 200);
        assert!(body == at, "{} bytes handed back", body.len());
        let gateway = gateway_sending(200, padded(USAGE_MAX + 1, page)).await;
        let (status, _, body) = usage_through(gateway).await;
        assert!(body.len() < 1024, "{} bytes handed back", body.len());
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            (
                status,
                v["error"]["code"].as_str(),
                v["error"]["message"].as_str()
            ),
            (
                502,
                Some("gateway_read"),
                Some("the usage did not arrive whole")
            )
        );
    }

    /// A key document, or a collateral, is read within `MAX_PROOF_BYTES`, the most the gateway
    /// hands back of one, before anything of it is parsed. Until 2026-12-02 one of any length
    /// was read and parsed: one byte past the bound it is refused now, as a malformed one is.
    #[tokio::test]
    async fn a_key_document_is_read_within_its_bound() {
        use crate::wire::MAX_PROOF_BYTES;
        let doc = |pad: String| json!({ "schema": pad });
        let path = "/v2/e2e/key?model=m&nonce=00";
        let a = attested(&gateway_sending(200, padded(MAX_PROOF_BYTES, doc)).await);
        let read = a
            .get(path, "key document", KEY_TIMEOUT)
            .await
            .expect("at its bound");
        let empty = doc(String::new()).to_string().len();
        assert_eq!(
            read["schema"].as_str().map(str::len),
            Some(MAX_PROOF_BYTES - empty)
        );
        let a = attested(&gateway_sending(200, padded(MAX_PROOF_BYTES + 1, doc)).await);
        match a.get(path, "key document", KEY_TIMEOUT).await.map(drop) {
            Err(KeyRefusal::Unverified {
                why,
                next: None,
                detail,
            }) => {
                assert_eq!(why, "the node's key document is malformed");
                assert!(detail.ends_with(": over 4194304 bytes"), "{detail}");
            }
            other => panic!("{other:?}"),
        }
    }

    /// Review of 2026-11-21: the proxy took a log memory it could not read for none. Its key and
    /// the check of its references are refused, the key before any request: nothing listens on
    /// port 9, and a refusal there would be of the ask itself.
    #[tokio::test]
    async fn a_log_memory_the_proxy_cannot_read_refuses_its_key() {
        let tmp = tempfile::tempdir().unwrap();
        let release = Signed {
            json: b"{}".to_vec(),
            signature: Vec::new(),
            tlog_proof: String::new(),
            machine_type: String::new(),
            consistency: None,
        };
        let anchor = Anchor { release, dev: None };
        let a = Attested::new(
            "http://127.0.0.1:9",
            "x0ne-sk-k1.secret",
            reqwest::Client::new(),
            BTreeMap::from([("m".to_string(), anchor)]),
            Some(tmp.path().to_path_buf()),
        );
        let file = memory_file(tmp.path(), "m");
        let read = || crate::release::load_memory(&file);
        assert_eq!(read().map(|m| m.note().is_none()), Ok(true));
        std::fs::create_dir(&file).unwrap();
        let e = read().map(drop).unwrap_err();
        assert!(e.contains("not a regular file"), "{e}");
        match a.key("m").await.map(drop) {
            Err(KeyRefusal::Unverified {
                why,
                next: None,
                detail,
            }) => {
                assert_eq!(why, "the log memory this proxy keeps does not read");
                assert_eq!(detail, "the start did not admit this model");
            }
            other => panic!("{other:?}"),
        }
        let e = a.check_references().await.unwrap_err();
        assert!(
            e.starts_with("m: ") && e.contains("not a regular file"),
            "{e}"
        );
    }

    /// Until 2026-12-02 the client to the gateway bounded its connection alone: a gateway that
    /// answered 200, then kept its body, held `ask` and `verify` for good. An exchange that
    /// names no wait ends within the wait for an answer, its body's last byte included.
    #[tokio::test]
    async fn an_exchange_with_a_gateway_that_keeps_its_body_ends_within_the_wait_for_an_answer() {
        const BEGUN: &[u8] =
            b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 4096\r\n\r\n{";
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let (begun, at_body) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            use std::io::{Read as _, Write as _};
            let mut held = Vec::new();
            while let Ok((mut s, _)) = l.accept() {
                let _ = s.read(&mut [0u8; 2048]);
                let _ = s.write_all(BEGUN);
                let _ = begun.send(());
                held.push(s);
            }
        });
        tokio::time::pause();
        // 1 ms at a time: a paused clock jumps to its next timer when the runtime parks,
        // sockets ready or not (tokio 1.53.3).
        let tick = tokio::spawn(async {
            loop {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        });
        let began = tokio::time::Instant::now();
        let r = gateway_client().unwrap().get(&url).send().await.unwrap();
        assert_eq!(r.status(), reqwest::StatusCode::OK);
        let read = crate::wire::bounded(r, 1 << 20);
        let read = tokio::time::timeout(2 * ANSWER_TIMEOUT, read).await;
        let took = began.elapsed();
        tick.abort();
        assert!(
            matches!(read, Ok(Err(_))),
            "after {took:?}, the read still waits for the body, or took it for whole: {read:?}"
        );
        assert!(at_body.try_recv().is_ok(), "the gateway began no answer");
        assert!(
            took >= ANSWER_TIMEOUT && took < ANSWER_TIMEOUT + Duration::from_secs(1),
            "{took:?}"
        );
    }

    // ── The log proof asked of the gateway ───────────────────────────────────────

    /// A gateway double. `GET /v2/e2e/tlog-proof` answers what the test set, any other path an
    /// empty JSON object, and every request is noted as `METHOD path?query`, ` +key` after it
    /// when an Authorization came with it.
    struct ProofGateway {
        url: String,
        answer: Arc<std::sync::Mutex<(u16, Vec<u8>)>>,
        seen: Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl ProofGateway {
        async fn answering(code: u16, body: impl Into<Vec<u8>>) -> Self {
            Self::with_bodies(code, body, &[]).await
        }

        async fn with_bodies(
            code: u16,
            body: impl Into<Vec<u8>>,
            bodies: &[(u64, String)],
        ) -> Self {
            let bodies: BTreeMap<_, _> = bodies
                .iter()
                .map(|(old, s)| {
                    (
                        format!("/tlog/engine/consistency/{old}"),
                        Bytes::from(s.clone()),
                    )
                })
                .collect();
            let answer = Arc::new(std::sync::Mutex::new((code, body.into())));
            let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
            let app = Router::new().fallback({
                let (answer, seen) = (answer.clone(), seen.clone());
                move |method: axum::http::Method, uri: axum::http::Uri, headers: HeaderMap| {
                    let (answer, seen) = (answer.clone(), seen.clone());
                    let body = bodies.get(uri.path()).cloned();
                    async move {
                        let key = if headers.contains_key(header::AUTHORIZATION) {
                            " +key"
                        } else {
                            ""
                        };
                        seen.lock().unwrap().push(format!("{method} {uri}{key}"));
                        if uri.path().starts_with("/tlog/engine/consistency/") {
                            return body.map_or((StatusCode::NOT_FOUND, Bytes::new()), |b| {
                                (StatusCode::OK, b)
                            });
                        }
                        if uri.path() != "/v2/e2e/tlog-proof" {
                            return (StatusCode::OK, Bytes::from_static(b"{}"));
                        }
                        let (code, body) = answer.lock().unwrap().clone();
                        (StatusCode::from_u16(code).unwrap(), Bytes::from(body))
                    }
                }
            });
            let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", l.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
            ProofGateway { url, answer, seen }
        }

        fn answer(&self, code: u16, body: impl Into<Vec<u8>>) {
            *self.answer.lock().unwrap() = (code, body.into());
        }

        fn seen(&self) -> Vec<String> {
            self.seen.lock().unwrap().clone()
        }

        /// How many times the log proof was asked for.
        #[cfg(feature = "dev-node")]
        fn asked(&self) -> usize {
            let seen = self.seen();
            let proof = |s: &&String| s.starts_with("GET /v2/e2e/tlog-proof");
            seen.iter().filter(proof).count()
        }
    }

    /// The gateway's log proof is public: asked by its model and the SHA-256 of the reference,
    /// without the API key, and read under a 200 only. Under any other status, nothing is.
    #[tokio::test]
    async fn the_gateways_log_proof_is_asked_without_the_api_key_and_read_under_a_200_only() {
        for code in STATUSES {
            let g = ProofGateway::answering(code, "a proof").await;
            let got = attested(&g.url)
                .gateway_proof("org/m 1", b"a reference")
                .await;
            // sha256sum of "a reference", 2026-12-03.
            let asked = "GET /v2/e2e/tlog-proof?model=org%2Fm%201&reference=\
                         e80dede84293310c5a157d7bf7fa176a94d42b6c6df9a3a3bcfc823ccbdfca9d";
            assert_eq!(g.seen(), [asked], "HTTP {code}");
            match code {
                200 => assert_eq!(got.as_deref(), Ok("a proof")),
                _ => assert_eq!(
                    got,
                    Err(format!("the gateway answered HTTP {code}")),
                    "HTTP {code}"
                ),
            }
        }
    }

    /// The gateway's log proof is read within `TLOG_PROOF_MAX`, the most the verifier reads of
    /// one, and as text: one byte past the bound, or bytes that are not UTF-8, are no proof.
    #[tokio::test]
    async fn the_gateways_log_proof_is_read_within_its_bound_and_as_text() {
        use crate::wire::TLOG_PROOF_MAX;
        let at = "x".repeat(TLOG_PROOF_MAX);
        let g = ProofGateway::answering(200, at.clone()).await;
        let got = attested(&g.url).gateway_proof("m", b"r").await;
        assert!(
            got.as_ref() == Ok(&at),
            "at its bound: {:?}",
            got.map(|p| p.len())
        );
        for len in [TLOG_PROOF_MAX + 1, 4 << 20] {
            g.answer(200, "x".repeat(len));
            assert_eq!(
                attested(&g.url).gateway_proof("m", b"r").await,
                Err(format!("over {TLOG_PROOF_MAX} bytes")),
                "{len}"
            );
        }
        g.answer(200, vec![b'a', 0xff, b'b']);
        assert_eq!(
            attested(&g.url).gateway_proof("m", b"r").await,
            Err("not UTF-8 text".to_string())
        );
    }

    /// A gateway that answers a redirection is not followed to where it points: the status is
    /// its refusal, and the other host sees no request.
    #[tokio::test]
    async fn a_redirection_to_a_log_proof_is_not_followed() {
        let elsewhere = ProofGateway::answering(200, "a proof").await;
        let to = format!("{}/v2/e2e/tlog-proof?model=m", elsewhere.url);
        for code in [301u16, 302, 303, 307, 308] {
            let to = to.clone();
            let app = Router::new().fallback(move || {
                let to = to.clone();
                async move {
                    (
                        StatusCode::from_u16(code).unwrap(),
                        [(header::LOCATION, to)],
                    )
                }
            });
            let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", l.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
            assert_eq!(
                attested(&url).gateway_proof("m", b"r").await,
                Err(format!("the gateway answered HTTP {code}"))
            );
        }
        assert_eq!(elsewhere.seen(), Vec::<String>::new());
    }

    /// A gateway that keeps its log proof, before its status or once its body is begun, is
    /// waited for `PROOF_TIMEOUT` in all, not for the wait for a key (330 s).
    #[tokio::test]
    async fn a_gateway_that_keeps_its_log_proof_is_waited_for_ten_seconds() {
        const BEGUN: &[u8] =
            b"HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: 4096\r\n\r\nc2sp.org/";
        for begun in [&b""[..], BEGUN] {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}", l.local_addr().unwrap());
            let (asked, mut at_gateway) = tokio::sync::mpsc::unbounded_channel();
            std::thread::spawn(move || {
                use std::io::{Read as _, Write as _};
                let mut held = Vec::new();
                while let Ok((mut s, _)) = l.accept() {
                    let _ = s.read(&mut [0u8; 2048]);
                    let _ = s.write_all(begun);
                    let _ = asked.send(());
                    held.push(s);
                }
            });
            let began = tokio::time::Instant::now();
            let a = attested(&url);
            let got = tokio::spawn(async move { a.gateway_proof("m", b"r").await });
            // Paused once the request is at the gateway: its wait then passes in no time.
            tokio::time::timeout(Duration::from_secs(20), at_gateway.recv())
                .await
                .expect("the gateway is asked for the proof")
                .unwrap();
            tokio::time::pause();
            let got = got.await.unwrap();
            let took = began.elapsed();
            tokio::time::resume();
            assert_eq!(got, Err("no whole answer within 10 s".to_string()));
            assert!(
                took >= PROOF_TIMEOUT && took < PROOF_TIMEOUT + Duration::from_secs(1),
                "{took:?}"
            );
        }
    }

    /// A refusal that is not the log's (here an unsigned reference, 99, in a release build; the
    /// build's own, the TEST key without development anchors, in a development build) asks the
    /// gateway for nothing, at the start as for a key: no proof would change it.
    #[tokio::test]
    async fn a_reference_refused_for_another_reason_than_its_log_asks_nothing_of_the_gateway() {
        let g = ProofGateway::answering(200, "a proof").await;
        let release = Signed {
            json: b"{}".to_vec(),
            signature: Vec::new(),
            tlog_proof: String::new(),
            machine_type: String::new(),
            consistency: None,
        };
        let anchor = Anchor { release, dev: None };
        let http = gateway_client().unwrap();
        let anchors = BTreeMap::from([("m".to_string(), anchor)]);
        let a = Attested::new(&g.url, "x0ne-sk-k1.secret", http, anchors, None);
        let memory = x0ne_sdk::attest::LogMemory::new();
        let looked = a.refresh("m", &a.anchors["m"], &memory, (a.clock)());
        assert_eq!(looked.await, Refresh::NotDue);
        assert!(a.check_references().await.is_err());
        assert!(a.key("m").await.is_err());
        assert_eq!(g.seen(), Vec::<String>::new());
    }

    /// What the proxy does of the gateway's log proof, under the TEST keys and the TEST log,
    /// whose cosignatures hold ten years where the release log's hold a week.
    #[cfg(feature = "dev-node")]
    mod fresher_proof {
        use super::*;
        use std::sync::atomic::{AtomicU64, Ordering};
        use x0ne_sdk::attest::TestLog;

        /// The tests' present.
        const NOW: u64 = 1_800_000_000;
        /// How long a cosignature of the TEST log holds (x0ne-sdk, `test_log::MAX_AGE_S`): a proof
        /// cosigned at `t` admits its reference to `t + HOLDS` included.
        const HOLDS: u64 = 3650 * 24 * 3600;
        const DAY: u64 = PROOF_MARGIN_SECS;
        /// When the reference was signed: before every instant a test judges it at (a signature
        /// made after the verifier's clock is refused).
        const SIGNED: u64 = NOW - 30 * DAY;

        mod process {
            use super::*;
            include!("../tests/support/log_memory.rs");
        }

        /// An image reference of schema v2, made up, and another of the same image's next version.
        fn reference_of(version: &str) -> Vec<u8> {
            serde_json::to_vec(&json!({
                "schema": "x0ne-engine/reference/v2",
                "provider": "gcp",
                "tee": "intel-tdx",
                "image": { "name": "x0ne-cvm", "version": version, "gcp_image": "x",
                    "disk_tar_sha256": "ab".repeat(32), "source": {} },
                "mrtd": { "policy": "gce-launch-endorsement", "root_spki_sha256": "34".repeat(32),
                    "ram_gib": { "a3-highgpu-1g": 234 } },
                "rtmr0": { "policy": "gce-endorsed", "events_sha384": { "a3-highgpu-1g": ["firmware:cfv"] } },
                "rtmr1": { "policy": "eventlog", "gpt_event_sha384": "cd".repeat(48),
                    "boot_applications_sha384": ["ef".repeat(48)] },
                "rtmr2": { "policy": "eventlog", "events_sha384": { "k": "12".repeat(48) } },
                "rtmr3": { "policy": "zero" },
                "td_attributes": { "debug": false },
            }))
            .unwrap()
        }

        fn reference() -> Vec<u8> {
            reference_of("1.0.0")
        }

        /// The request for the proof of model `m` pinned on [`reference`], as the double notes it.
        fn request() -> String {
            use sha2::{Digest, Sha256};
            let pinned = crate::hex(&Sha256::digest(reference())[..]);
            format!("GET /v2/e2e/tlog-proof?model=m&reference={pinned}")
        }

        /// The TEST log that holds `entries`, in order.
        fn log_of(entries: &[&[u8]]) -> TestLog {
            let mut log = TestLog::new();
            for e in entries {
                log.append(e);
            }
            log
        }

        /// The proof of [`reference`] in a TEST log that holds it alone, cosigned at `t`.
        fn proof_at(t: u64) -> String {
            log_of(&[&reference()]).proof(0, t)
        }

        /// The pins of model `m`: [`reference`], signed under the TEST key, with `proof`.
        fn anchor(proof: &str, consistency: Option<String>) -> Anchor {
            let json = reference();
            let (signature, _) = crate::release::sign_under_test_keys(&json, SIGNED);
            Anchor {
                release: Signed {
                    json,
                    signature,
                    tlog_proof: proof.to_string(),
                    machine_type: "a3-highgpu-1g".into(),
                    consistency,
                },
                dev: Some(DevAnchors {
                    root_der: vec![1],
                    gce_root_der: vec![2],
                }),
            }
        }

        /// The key source of model `m` pinned with `anchor`, pointed at `gateway`, and its clock,
        /// at [`NOW`] until a test moves it.
        fn source_of(gateway: &str, anchor: Anchor) -> (Attested, Arc<AtomicU64>) {
            source_through(gateway_client().unwrap(), gateway, anchor)
        }

        /// [`source_of`] through `http`, for a test that makes many of them.
        fn source_through(
            http: reqwest::Client,
            gateway: &str,
            anchor: Anchor,
        ) -> (Attested, Arc<AtomicU64>) {
            let clock = Arc::new(AtomicU64::new(NOW));
            let read = clock.clone();
            let anchors = BTreeMap::from([("m".to_string(), anchor)]);
            let a = Attested::new(gateway, "x0ne-sk-k1.secret", http, anchors, None)
                .with_clock(move || read.load(Ordering::SeqCst));
            (a, clock)
        }

        fn source(gateway: &str, proof: &str) -> (Attested, Arc<AtomicU64>) {
            source_of(gateway, anchor(proof, None))
        }

        /// One look at the gateway's proof, as a key takes one.
        async fn look(a: &Attested) -> Refresh {
            let memory = a.memory.get().and_then(|notes| notes.get("m"));
            let memory = memory.cloned().unwrap_or_default();
            a.refresh("m", &a.anchors["m"], &memory, (a.clock)()).await
        }

        fn in_use(a: &Attested) -> String {
            a.proof_in_use("m", &a.anchors["m"])
        }

        /// What the verifier says of the pins with `proof` at `now`, from no memory: the refusal
        /// of before the gateway's proof was asked for.
        fn today(proof: &str, now: u64) -> Result<(), String> {
            let a = anchor(proof, None);
            let mut memory = x0ne_sdk::attest::LogMemory::new();
            crate::release::policy(&a.release, a.dev.as_ref(), &mut memory, now).map(drop)
        }

        /// The refusal a look gave for the gateway's proof, the proof in use kept.
        fn not_taken(r: Refresh) -> String {
            match r {
                Refresh::NotTaken(why) => why,
                other => panic!("{other:?}"),
            }
        }

        /// A key of model `m` as far as the node's documents, empty here: the reference was
        /// admitted, or the reason it was not.
        async fn key_refusal(a: &Attested) -> (&'static str, String) {
            match a.key("m").await.map(drop) {
                Err(KeyRefusal::Unverified { why, detail, .. }) => (why, detail),
                other => panic!("{other:?}"),
            }
        }

        const ADMITTED: &str = "the node's key document is malformed";
        const REFUSED: &str = "the reference your pins name was refused";
        /// What a start says before the model and the verifier's detail, where the proof alone
        /// is too old.
        const NOT_STARTED: &str = "x0ne-proxy did not start: the log proof in your pins is too \
             old and the gateway gave none it can use. Write new pins from the pins.json of x0ne's \
             chat page, then start x0ne-proxy again. ";
        /// What a question's refusal says there, between its first clause and the detail.
        const PROOF_TOO_OLD: &str = ". The log proof in your pins is too old and x0ne-proxy got \
             no newer one. Wait a minute and send again. If it is refused again, write new pins \
             and restart x0ne-proxy";

        fn tree(size: u8) -> TestLog {
            let mut log = log_of(&[&reference()]);
            for i in 1..size {
                log.append(&[i]);
            }
            log
        }

        fn at_five(dir: &Path) -> PathBuf {
            let file = memory_file(dir, "m");
            std::fs::write(&file, tree(5).checkpoint_note(NOW)).unwrap();
            file
        }

        fn pinned(dir: &Path, gateway: &str, proof: &str, body: Option<String>) -> Attested {
            let (mut a, _) = source_of(gateway, anchor(proof, body));
            a.memory_dir = Some(dir.to_path_buf());
            a
        }

        fn ask_body(old: u64) -> String {
            format!("GET /tlog/engine/consistency/{old}")
        }

        #[tokio::test]
        async fn one_start_5_to_6() {
            let dir = tempfile::tempdir().unwrap();
            let (six, proof) = (tree(6), tree(6).proof(0, NOW));
            let mut fork = tree(5);
            fork.append(b"fork");
            for (body, passes) in [
                (None, false),
                (Some(fork.consistency(5, NOW)), false),
                (Some(tree(7).consistency(5, NOW)), false),
                (Some(six.consistency(5, NOW - 60)), true),
            ] {
                let file = at_five(dir.path());
                let before = std::fs::read(&file).unwrap();
                let bodies: Vec<_> = body.map(|b| (5, b)).into_iter().collect();
                let g = ProofGateway::with_bodies(404, "", &bodies).await;
                let a = pinned(dir.path(), &g.url, &proof, None);
                let result = a.check_references().await;
                if passes {
                    assert_eq!(result, Ok(()));
                    assert_eq!(g.seen(), [ask_body(5)]);
                    assert_eq!(
                        std::fs::read_to_string(file).unwrap(),
                        six.checkpoint_note(NOW)
                    );
                } else {
                    assert!(result.unwrap_err().contains("log-consistency"));
                    assert_eq!(std::fs::read(file).unwrap(), before);
                    assert_eq!(g.seen(), [ask_body(5), request()]);
                }
            }
        }

        #[tokio::test]
        async fn body_ahead_of_proof() {
            let dir = tempfile::tempdir().unwrap();
            let file = at_five(dir.path());
            let before = std::fs::read(&file).unwrap();
            let proof = tree(6).proof(0, NOW);
            for size in [7, 6] {
                let g = ProofGateway::with_bodies(
                    200,
                    proof.clone(),
                    &[(5, tree(size).consistency(5, NOW))],
                )
                .await;
                let a = pinned(dir.path(), &g.url, &proof, None);
                let result = a.check_references().await;
                if size == 7 {
                    let why = result.unwrap_err();
                    assert!(
                        why.contains("body ends at 7, the proof at 6")
                            && why.contains("try again in a few minutes"),
                        "{why}"
                    );
                    assert_eq!(std::fs::read(&file).unwrap(), before);
                    assert_eq!(g.seen(), [ask_body(5), request()]);
                } else {
                    assert_eq!(result, Ok(()));
                    assert_eq!(
                        std::fs::read_to_string(&file).unwrap(),
                        tree(6).checkpoint_note(NOW)
                    );
                    assert_eq!(g.seen(), [ask_body(5)]);
                }
            }
        }

        #[tokio::test]
        async fn gateway_ahead() {
            let dir = tempfile::tempdir().unwrap();
            let seven = tree(7);
            for missing in [0, 5, 6] {
                let file = at_five(dir.path());
                let before = std::fs::read(&file).unwrap();
                let mut bodies = vec![
                    (5, seven.consistency(5, NOW - 1)),
                    (6, seven.consistency(6, NOW - 1)),
                ];
                bodies.retain(|(old, _)| *old != missing);
                let g = ProofGateway::with_bodies(200, seven.proof(0, NOW), &bodies).await;
                let a = pinned(dir.path(), &g.url, &tree(6).proof(0, NOW), None);
                let result = a.check_references().await;
                if missing == 0 {
                    assert_eq!(result, Ok(()));
                    assert_eq!(
                        std::fs::read_to_string(file).unwrap(),
                        seven.checkpoint_note(NOW)
                    );
                    assert_eq!(g.seen(), [ask_body(5), request(), ask_body(6)]);
                } else {
                    assert!(result.is_err(), "without {missing} to 7");
                    assert_eq!(std::fs::read(file).unwrap(), before);
                }
            }
        }

        #[tokio::test]
        async fn pins_behind() {
            let dir = tempfile::tempdir().unwrap();
            let file = memory_file(dir.path(), "m");
            let seven = tree(7);
            let note = seven.checkpoint_note(NOW);
            std::fs::write(&file, &note).unwrap();
            for extend in [false, true] {
                let bodies = [(6, seven.consistency(6, NOW))];
                let g = ProofGateway::with_bodies(
                    200,
                    seven.proof(0, NOW),
                    if extend { &bodies } else { &[] },
                )
                .await;
                let a = pinned(dir.path(), &g.url, &tree(6).proof(0, NOW), None);
                assert_eq!(a.check_references().await.is_ok(), extend);
                assert_eq!(g.seen(), [request(), ask_body(6)]);
                assert_eq!(std::fs::read_to_string(&file).unwrap(), note);
            }
        }

        #[tokio::test]
        async fn spent_file() {
            let dir = tempfile::tempdir().unwrap();
            let file = at_five(dir.path());
            let g = ProofGateway::answering(404, "").await;
            let six = tree(6);
            for _ in 0..2 {
                let body = six.consistency(5, NOW);
                let a = pinned(dir.path(), &g.url, &six.proof(0, NOW), Some(body));
                assert_eq!(a.check_references().await, Ok(()));
                assert_eq!(
                    std::fs::read_to_string(&file).unwrap(),
                    six.checkpoint_note(NOW)
                );
                assert_eq!(key_refusal(&a).await.0, ADMITTED);
            }
            assert_eq!(g.asked(), 0);
            assert_eq!(g.seen().len(), 4);
        }

        #[tokio::test]
        async fn first_use_stale_pins() {
            let dir = tempfile::tempdir().unwrap();
            let six = tree(6);
            let stale = tree(5).proof(0, NOW - HOLDS - 1);
            let g =
                ProofGateway::with_bodies(200, six.proof(0, NOW), &[(5, six.consistency(5, NOW))])
                    .await;
            let a = pinned(dir.path(), &g.url, &stale, None);
            assert_eq!(a.check_references().await, Ok(()));
            assert_eq!(g.seen(), [request(), ask_body(5)]);
            assert_eq!(in_use(&a), six.proof(0, NOW));
            assert_eq!(key_refusal(&a).await.0, ADMITTED);
        }

        #[tokio::test]
        async fn older_gateway_proof_keeps_the_pins() {
            let proof = proof_at(NOW - HOLDS + 20 * 3600);
            for left in [3600, 5] {
                let g = ProofGateway::answering(200, proof_at(NOW - HOLDS + left)).await;
                let (a, clock) = source(&g.url, &proof);
                assert_eq!(a.check_references().await, Ok(()));
                assert_eq!(g.seen(), [request()]);
                assert_eq!(in_use(&a), proof);
                clock.store(NOW + left + 1, Ordering::SeqCst);
                assert_eq!(key_refusal(&a).await.0, ADMITTED);
                assert_eq!(in_use(&a), proof);
            }
        }

        #[tokio::test]
        async fn equal_note_is_written_again() {
            use std::os::unix::fs::MetadataExt as _;
            let dir = tempfile::tempdir().unwrap();
            let file = at_five(dir.path());
            let old = std::fs::File::open(&file).unwrap();
            let a = pinned(
                dir.path(),
                "http://127.0.0.1:9",
                &tree(5).proof(0, NOW),
                None,
            );
            assert_eq!(a.check_references().await, Ok(()));
            assert_ne!(
                old.metadata().unwrap().ino(),
                file.metadata().unwrap().ino()
            );
            assert_eq!(
                std::fs::read_to_string(file).unwrap(),
                tree(5).checkpoint_note(NOW)
            );
            let lock = std::fs::File::open(dir.path().join("log-memory.lock")).unwrap();
            assert_eq!(lock.metadata().unwrap().mode() & 0o777, 0o600);
            lock.try_lock().unwrap();
        }

        fn chmod(dir: &Path, mode: u32) {
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(mode)).unwrap();
        }

        #[tokio::test]
        async fn not_durable_refuses() {
            let dir = tempfile::tempdir().unwrap();
            let file = at_five(dir.path());
            let six = tree(6);
            let a = pinned(
                dir.path(),
                "http://127.0.0.1:9",
                &six.proof(0, NOW),
                Some(six.consistency(5, NOW)),
            );
            chmod(dir.path(), 0o300);
            let result = a.check_references().await;
            chmod(dir.path(), 0o700);
            let why = result.unwrap_err();
            assert!(why.contains("a power cut"), "{why}");
            assert_eq!(
                std::fs::read_to_string(file).unwrap(),
                six.checkpoint_note(NOW)
            );
        }

        #[tokio::test]
        async fn second_write_fails() {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path();
            let file = at_five(dir);
            let six = tree(6);
            let other = memory_file(dir, "n");
            let blocked = dir.join(format!(
                "{}.tmp-{}-held",
                other.file_name().unwrap().to_str().unwrap(),
                std::process::id()
            ));
            std::fs::create_dir(&blocked).unwrap();
            for fails in [true, false] {
                let (mut a, _) = source_in("http://127.0.0.1:9", NOW, dir);
                let keys = Arc::get_mut(&mut a).unwrap();
                let pins = anchor(&six.proof(0, NOW), Some(six.consistency(5, NOW)));
                keys.anchors.insert("m".into(), pins);
                let result = keys.check_references().await;
                assert_eq!(
                    std::fs::read_to_string(&file).unwrap(),
                    six.checkpoint_note(NOW)
                );
                if fails {
                    assert!(result.unwrap_err().contains("held"));
                    assert!(!other.try_exists().unwrap());
                    std::fs::remove_dir(&blocked).unwrap();
                } else {
                    assert_eq!(result, Ok(()));
                    assert_eq!(
                        std::fs::read_to_string(&other).unwrap(),
                        tree(1).checkpoint_note(NOW)
                    );
                }
            }
        }

        #[tokio::test]
        async fn one_refused_writes_none() {
            let dir = tempfile::tempdir().unwrap();
            let file = at_five(dir.path());
            let before = std::fs::read(&file).unwrap();
            let (mut a, _) = source_in("http://127.0.0.1:9", NOW, dir.path());
            let keys = Arc::get_mut(&mut a).unwrap();
            let six = tree(6);
            let pins = anchor(&six.proof(0, NOW), Some(six.consistency(5, NOW)));
            keys.anchors.insert("m".into(), pins);
            keys.anchors.get_mut("n").unwrap().release.signature.clear();
            assert!(keys.check_references().await.is_err());
            assert_eq!(std::fs::read(&file).unwrap(), before);
            assert!(!memory_file(dir.path(), "n").try_exists().unwrap());
        }

        #[tokio::test]
        async fn same_size_other_root() {
            let dir = tempfile::tempdir().unwrap();
            let file = at_five(dir.path());
            let before = std::fs::read(&file).unwrap();
            let mut fork = tree(4);
            fork.append(b"fork");
            let other = fork.proof(0, NOW);
            let g = ProofGateway::answering(200, other.clone()).await;
            for proof in [&other, &tree(5).proof(0, NOW - HOLDS - 1)] {
                let a = pinned(dir.path(), &g.url, proof, None);
                assert!(a.check_references().await.is_err());
                assert_eq!(std::fs::read(&file).unwrap(), before);
            }
            let proof = tree(5).proof(0, NOW - HOLDS + 2 * DAY);
            let (mut a, clock) = source(&g.url, &proof);
            a.memory_dir = Some(dir.path().to_path_buf());
            assert_eq!(a.check_references().await, Ok(()));
            clock.store(NOW + 2 * DAY + 1, Ordering::SeqCst);
            assert!(not_taken(look(&a).await).contains("log-fork"));
            assert_eq!(in_use(&a), proof);
            assert_eq!(key_refusal(&a).await.0, REFUSED);
            a.anchors.get_mut("m").unwrap().release.tlog_proof = other;
            assert!(key_refusal(&a).await.1.contains("log-fork"));
        }

        #[tokio::test]
        async fn no_directory() {
            let dir = tempfile::tempdir().unwrap();
            process::pins(dir.path(), 6, None);
            let before = contents(dir.path());
            let g = ProofGateway::answering(404, "").await;
            let (_, anchors) = load_pins(&dir.path().join("pins")).unwrap();
            let a = Attested::new(
                &g.url,
                "x0ne-sk-k1.secret",
                gateway_client().unwrap(),
                anchors,
                None,
            );
            assert_eq!(a.check_references().await, Ok(()));
            assert_eq!(g.seen(), Vec::<String>::new());
            assert_eq!(key_refusal(&a).await.0, ADMITTED);
            assert_eq!(contents(dir.path()), before);
        }

        #[tokio::test]
        async fn offline_start() {
            let dir = tempfile::tempdir().unwrap();
            let file = at_five(dir.path());
            let offline = "http://127.0.0.1:9";
            let a = pinned(dir.path(), offline, &tree(5).proof(0, NOW), None);
            assert_eq!(a.check_references().await, Ok(()));
            let a = pinned(dir.path(), offline, &tree(4).proof(0, NOW), None);
            assert!(a
                .check_references()
                .await
                .unwrap_err()
                .contains("log-rollback"));
            assert_eq!(
                std::fs::read_to_string(file).unwrap(),
                tree(5).checkpoint_note(NOW)
            );
        }

        fn contents(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
            std::fs::read_dir(dir)
                .unwrap()
                .map(|f| {
                    let file = f.unwrap().path();
                    let bytes = std::fs::read(&file).unwrap();
                    (file, bytes)
                })
                .collect()
        }

        async fn running(answer: String, taken: bool) -> (Refresh, String) {
            let dir = tempfile::tempdir().unwrap();
            let proof = tree(5).proof(0, NOW - HOLDS + 2 * DAY);
            let g = ProofGateway::answering(200, answer.clone()).await;
            let (mut a, clock) = source(&g.url, &proof);
            a.memory_dir = Some(dir.path().to_path_buf());
            assert_eq!(a.check_references().await, Ok(()));
            let before = contents(dir.path());
            chmod(dir.path(), 0o500);
            clock.store(NOW + 2 * DAY - 1, Ordering::SeqCst);
            let refresh = look(&a).await;
            assert_eq!(in_use(&a), if taken { answer } else { proof });
            assert_eq!(ahead_of_a_question(&a).await, ADMITTED);
            clock.store(NOW + 2 * DAY + 1, Ordering::SeqCst);
            let why = key_refusal(&a).await;
            assert_eq!(why.0, if taken { ADMITTED } else { REFUSED });
            let said = told(a).await;
            assert_eq!(g.asked(), 1);
            assert_eq!(contents(dir.path()), before);
            chmod(dir.path(), 0o700);
            (refresh, said)
        }

        #[tokio::test]
        async fn running_same_tree_is_taken() {
            let (refresh, _) = running(tree(5).proof(0, NOW), true).await;
            assert_eq!(refresh, Refresh::Taken);
        }

        #[tokio::test]
        async fn running_growth_is_not_taken() {
            let (refresh, said) = running(tree(6).proof(0, NOW), false).await;
            let end = crate::time::rfc3339(NOW + 2 * DAY);
            let warning = format!("the log grew: restart x0ne-proxy before {end}");
            assert_eq!(refresh.said("m").unwrap().matches(&warning).count(), 1);
            assert!(not_taken(refresh).contains(&warning));
            assert!(said.contains(&warning), "{said}");
        }

        #[tokio::test]
        async fn garbage_says_no_restart() {
            let mut six = tree(5);
            six.append(b"another reference");
            for answer in [six.proof(5, NOW), "garbage".to_string()] {
                let (refresh, said) = running(answer, false).await;
                let why = not_taken(refresh);
                assert!(
                    why.ends_with("(code 100)") && !why.contains("restart"),
                    "{why}"
                );
                assert!(!said.contains("the log grew"), "{said}");
            }
        }

        #[tokio::test]
        async fn asks_are_counted() {
            let dir = tempfile::tempdir().unwrap();
            at_five(dir.path());
            let seven = tree(7);
            let g = ProofGateway::with_bodies(
                200,
                seven.proof(0, NOW),
                &[
                    (5, seven.consistency(5, NOW)),
                    (6, seven.consistency(6, NOW)),
                ],
            )
            .await;
            let a = pinned(
                dir.path(),
                &g.url,
                &tree(6).proof(0, NOW),
                Some("bad".into()),
            );
            assert_eq!(a.check_references().await, Ok(()));
            assert_eq!(g.seen(), [ask_body(5), request(), ask_body(6)]);

            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let (asked, mut seen) = tokio::sync::mpsc::unbounded_channel();
            let app = Router::new().fallback(move || {
                asked.send(()).unwrap();
                std::future::pending::<()>()
            });
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let mut anchors = BTreeMap::new();
            for i in 0..8 {
                anchors.insert(i.to_string(), anchor(&proof_at(NOW - HOLDS + 3600), None));
            }
            let a = Attested::new(&url, "", gateway_client().unwrap(), anchors, None)
                .with_clock(|| NOW);
            let start = tokio::time::Instant::now();
            let run = tokio::spawn(async move { a.check_references().await });
            tokio::time::timeout(PROOF_TIMEOUT, seen.recv())
                .await
                .unwrap()
                .unwrap();
            for _ in 1..6 {
                tokio::time::pause();
                tokio::time::advance(PROOF_TIMEOUT).await;
                tokio::time::resume();
                tokio::time::timeout(PROOF_TIMEOUT, seen.recv())
                    .await
                    .unwrap()
                    .unwrap();
            }
            tokio::time::pause();
            assert_eq!(run.await.unwrap(), Ok(()));
            let took = start.elapsed();
            assert!(
                took >= 6 * PROOF_TIMEOUT && took < 7 * PROOF_TIMEOUT,
                "{took:?}"
            );
            assert!(seen.try_recv().is_err());
        }

        #[tokio::test]
        async fn two_starts_at_once() {
            let dir = tempfile::tempdir().unwrap();
            let file = at_five(dir.path());
            let six = tree(6);
            let mut fork = tree(5);
            fork.append(b"fork");
            let g = ProofGateway::answering(404, "").await;
            let start = |log: &TestLog| {
                pinned(
                    dir.path(),
                    &g.url,
                    &log.proof(0, NOW),
                    Some(log.consistency(5, NOW)),
                )
            };
            let (a, b) = (start(&six), start(&fork));
            let lock = std::fs::File::create(dir.path().join("log-memory.lock")).unwrap();
            chmod(&dir.path().join("log-memory.lock"), 0o600);
            lock.try_lock().unwrap();
            let both = async { tokio::join!(a.check_references(), b.check_references()) };
            tokio::pin!(both);
            assert!(tokio::time::timeout(Duration::from_millis(100), &mut both)
                .await
                .is_err());
            drop(lock);
            let (first, second) = both.await;
            assert_ne!(first.is_ok(), second.is_ok());
            let won = if first.is_ok() { six } else { fork };
            assert_eq!(
                std::fs::read_to_string(file).unwrap(),
                won.checkpoint_note(NOW)
            );
        }

        #[tokio::test]
        async fn two_run_side_by_side() {
            let dir = tempfile::tempdir().unwrap();
            let file = at_five(dir.path());
            let (six, seven) = (tree(6), tree(7));
            let g = ProofGateway::answering(404, "").await;
            let a = pinned(
                dir.path(),
                &g.url,
                &six.proof(0, NOW),
                Some(six.consistency(5, NOW)),
            );
            let body = seven.consistency(6, NOW);
            let b = pinned(dir.path(), &g.url, &seven.proof(0, NOW), Some(body));
            assert_eq!(a.check_references().await, Ok(()));
            assert_eq!(
                std::fs::read_to_string(&file).unwrap(),
                six.checkpoint_note(NOW)
            );
            assert_eq!(b.check_references().await, Ok(()));
            let before = contents(dir.path());
            for (keys, size) in [(&a, 6), (&b, 7), (&a, 6)] {
                assert_eq!(key_refusal(keys).await.0, ADMITTED);
                assert_eq!(keys.admitted()["m"]["log"]["size"], size);
                assert_eq!(contents(dir.path()), before);
            }
            assert_eq!(
                std::fs::read_to_string(file).unwrap(),
                seven.checkpoint_note(NOW)
            );
        }

        #[tokio::test(start_paused = true)]
        async fn the_lock_is_waited_for_one_hundred_seconds() {
            let dir = tempfile::tempdir().unwrap();
            let file = at_five(dir.path());
            let lock = std::fs::File::create(dir.path().join("log-memory.lock")).unwrap();
            chmod(&dir.path().join("log-memory.lock"), 0o600);
            lock.try_lock().unwrap();
            let a = pinned(
                dir.path(),
                "http://127.0.0.1:9",
                &tree(5).proof(0, NOW),
                None,
            );
            let began = tokio::time::Instant::now();
            let why = a.check_references().await.unwrap_err();
            assert!(
                why.contains("log-memory.lock") && why.contains("100 s"),
                "{why}"
            );
            assert_eq!(began.elapsed(), Duration::from_secs(100));
            assert_eq!(
                std::fs::read_to_string(file).unwrap(),
                tree(5).checkpoint_note(NOW)
            );
        }

        #[tokio::test]
        async fn a_body_that_cannot_be_read_leaves_the_gateway_to_try() {
            let dir = tempfile::tempdir().unwrap();
            let six = tree(6);
            let valid = six.consistency(5, crate::time::now_unix());
            let g = ProofGateway::with_bodies(404, "", &[(5, valid)]).await;
            let p = dir.path().join("pins");
            let body = dir.path().join("body");
            process::pins(dir.path(), 6, None);
            for bytes in [
                vec![0xff],
                vec![0; crate::wire::TLOG_PROOF_MAX + 1],
                Vec::new(),
            ] {
                at_five(dir.path());
                if bytes.is_empty() {
                    std::fs::remove_file(&body).unwrap();
                    std::fs::create_dir(&body).unwrap();
                } else {
                    std::fs::write(&body, bytes).unwrap();
                }
                let (_, anchors) = load_pins(&p).unwrap();
                assert!(anchors["m"].release.consistency.is_none());
                let keys = Attested::new(
                    &g.url,
                    "",
                    gateway_client().unwrap(),
                    anchors,
                    Some(dir.path().to_path_buf()),
                );
                assert_eq!(keys.check_references().await, Ok(()));
            }
            assert_eq!(g.seen(), [ask_body(5), ask_body(5), ask_body(5)]);
        }

        /// A question refused for its reference is told what to do where a newer proof would
        /// lift the refusal, before the node is asked and after its documents came; a reference
        /// refused for more than its proof's age is told in the words of before.
        #[tokio::test]
        async fn a_question_refused_for_an_old_proof_is_told_what_to_do() {
            let g = ProofGateway::answering(404, "").await;
            let stale = proof_at(NOW - HOLDS - 1);
            let (a, _) = source(&g.url, &stale);
            let detail = today(&stale, NOW).unwrap_err();
            assert_eq!(
                told(a).await,
                format!("{REFUSED}; the question was not sent{PROOF_TOO_OLD} ({detail})")
            );
            assert_eq!(g.seen(), [request()], "the node was asked");

            // One second left at the look, past it once the node's two documents are here.
            let ending = proof_at(NOW - HOLDS + 1);
            let (a, _) = source(&g.url, &ending);
            let reads = AtomicU64::new(0);
            let a = a.with_clock(move || match reads.fetch_add(1, Ordering::SeqCst) {
                0 => NOW,
                _ => NOW + 2,
            });
            let detail = today(&ending, NOW + 2).unwrap_err();
            assert_eq!(
                told(a).await,
                format!("{REFUSED}; the question was not sent{PROOF_TOO_OLD} ({detail})")
            );
            assert_eq!(g.seen().len(), 4, "a proof and two documents asked");

            // Not shown in the log at all, and not signed by the release key.
            let two = log_of(&[&reference(), &reference_of("1.0.1")]);
            let mut unsigned = anchor(&stale, None);
            let last = unsigned.release.signature.len() - 1;
            unsigned.release.signature[last] ^= 1;
            for pins in [anchor(&two.proof(1, NOW), None), unsigned] {
                let mut memory = x0ne_sdk::attest::LogMemory::new();
                let detail =
                    crate::release::policy(&pins.release, pins.dev.as_ref(), &mut memory, NOW)
                        .map(drop)
                        .unwrap_err();
                let (a, _) = source_of(&g.url, pins);
                assert_eq!(
                    told(a).await,
                    format!("{REFUSED}; the question was not sent ({detail})")
                );
            }
            assert_eq!(g.seen().len(), 4);
        }

        /// Measured on 2026-12-03: a stale proof refused the start, the same reference admitted
        /// once the proof was fresh. The gateway's copy, verified here, is taken in memory: the
        /// start passes, a key is verified, and the log's memory keeps its checkpoint.
        #[tokio::test]
        async fn a_stale_proof_is_replaced_by_the_gateways_and_the_start_passes() {
            let stale = proof_at(NOW - HOLDS - 1);
            let refusal = today(&stale, NOW).unwrap_err();
            assert!(
                refusal.contains("checkpoint stale: 0 of its cosignatures are within")
                    && refusal.ends_with("(code 100)"),
                "{refusal}"
            );
            assert_eq!(today(&proof_at(NOW - HOLDS), NOW), Ok(()));
            let g = ProofGateway::answering(200, proof_at(NOW - 60)).await;
            let tmp = tempfile::tempdir().unwrap();
            let (a, _) = source(&g.url, &stale);
            let a = Attested {
                memory_dir: Some(tmp.path().to_path_buf()),
                ..a
            };
            assert_eq!(a.check_references().await, Ok(()));
            assert_eq!(g.seen(), [request()]);
            assert_eq!(key_refusal(&a).await.0, ADMITTED);
            let seen = g.seen();
            assert_eq!(seen.len(), 3, "{seen:?}");
            assert!(seen[1..].iter().all(|s| s.ends_with(" +key")), "{seen:?}");
            assert_eq!(in_use(&a), proof_at(NOW - 60));
            // The pins are as they were read, and nothing but the log's memory is written.
            assert_eq!(a.anchors["m"].release.tlog_proof, stale);
            let kept = log_of(&[&reference()]).checkpoint_note(NOW - 60);
            let mut files: Vec<_> = std::fs::read_dir(tmp.path())
                .unwrap()
                .map(|f| f.unwrap().path())
                .collect();
            files.sort();
            assert_eq!(
                files,
                [
                    memory_file(tmp.path(), "m"),
                    tmp.path().join("log-memory.lock")
                ]
            );
            assert_eq!(std::fs::read_to_string(&files[0]).unwrap(), kept);
        }

        /// A gateway without the route (404), or that refuses, fails or redirects, leaves the
        /// refusal of before, word for word, for a key and, after what to do, at the start:
        /// neither the node's key nor its collateral is asked for, and the API key does not leave.
        #[tokio::test]
        async fn a_gateway_that_serves_no_proof_leaves_the_refusal_of_before() {
            let stale = proof_at(NOW - HOLDS - 1);
            let refusal = today(&stale, NOW).unwrap_err();
            for code in [404u16, 403, 500, 503, 301, 204] {
                // A proof that would be taken under a 200.
                let g = ProofGateway::answering(code, proof_at(NOW)).await;
                let (a, _) = source(&g.url, &stale);
                assert_eq!(
                    a.check_references().await,
                    Err(format!("{NOT_STARTED}m: {refusal}")),
                    "HTTP {code}"
                );
                let (a, _) = source(&g.url, &stale);
                assert_eq!(
                    key_refusal(&a).await,
                    (REFUSED, refusal.clone()),
                    "HTTP {code}"
                );
                let (a, _) = source(&g.url, &stale);
                assert_eq!(
                    not_taken(look(&a).await),
                    format!("the gateway answered HTTP {code}")
                );
                assert_eq!(in_use(&a), stale);
                assert_eq!(g.seen(), [request().as_str(); 3], "HTTP {code}");
            }
        }

        /// What a gateway, or the network before it, may answer in place of the proof: each is
        /// refused by the verifier that judges the pins' own, for its reason, and the proof in
        /// use stays. The same answers are no better ahead of the pins' end.
        #[tokio::test]
        async fn a_proof_the_verifier_refuses_is_not_taken() {
            let fresh = proof_at(NOW);
            let lines = |keep: &dyn Fn(&str) -> bool| -> String {
                let kept = fresh.lines().filter(|l| keep(l));
                kept.map(|l| format!("{l}\n")).collect()
            };
            assert_eq!(lines(&|_| true), fresh);
            let uncosigned = lines(&|l| !l.contains("/witness "));
            assert_ne!(uncosigned, fresh);
            let cases = [
                (
                    "of another reference",
                    log_of(&[&reference_of("1.0.1")]).proof(0, NOW),
                    "this reference is not shown in the log",
                ),
                (
                    "without its witness's cosignature",
                    uncosigned,
                    "checkpoint cosigned by 0 of the pinned witnesses, 1 required",
                ),
                (
                    "cosigned too long ago",
                    proof_at(NOW - HOLDS - 2),
                    "checkpoint stale: 0 of its cosignatures",
                ),
                (
                    "cosigned ahead of this clock",
                    proof_at(NOW + 301),
                    "checkpoint stale: 0 of its cosignatures",
                ),
                ("empty", String::new(), "not in the transparency log"),
                (
                    "the reference in its place",
                    String::from_utf8(reference()).unwrap(),
                    "not in the transparency log",
                ),
                (
                    "its checkpoint alone",
                    log_of(&[&reference()]).checkpoint_note(NOW),
                    "not in the transparency log",
                ),
            ];
            for pinned in [proof_at(NOW - HOLDS - 1), proof_at(NOW - HOLDS + 3600)] {
                for (what, answer, why) in &cases {
                    let g = ProofGateway::answering(200, answer.clone()).await;
                    let (a, _) = source(&g.url, &pinned);
                    let said = not_taken(look(&a).await);
                    assert!(
                        said.contains(why) && said.ends_with("(code 100)"),
                        "{what}: {said}"
                    );
                    assert_eq!(in_use(&a), pinned, "{what}");
                    assert_eq!(g.asked(), 1, "{what}");
                }
            }
            // The control: the proof those were made from is taken.
            let g = ProofGateway::answering(200, fresh.clone()).await;
            let (a, _) = source(&g.url, &proof_at(NOW - HOLDS - 1));
            assert_eq!(look(&a).await, Refresh::Taken);
            assert_eq!(in_use(&a), fresh);
            // A look verifies on copies of the log's memory: only an admission keeps a checkpoint.
            assert_eq!(a.memory.get(), None);
        }

        /// What the verifier says of a gateway's answer quotes it: all of a line it refuses,
        /// escaped, and a signature's key name as it came. Said in the proxy's log, it is one
        /// bounded line of printable ASCII: no escape sequence, no line of its own.
        #[tokio::test]
        async fn a_refused_answer_is_said_in_one_bounded_plain_line() {
            let head = "c2sp.org/tlog-proof@v1\n\x1b[2J\x1b]0;owned\x07 READY \u{202e}\r";
            let long = [head, &"A".repeat(60_000), "\n\n"].concat();
            // A fresh proof with one signature line more, of a key named by a right-to-left
            // override, a one-character CSI and a DEL: the note's parser takes such a name.
            let name = "\u{202e}\u{9b}2J\u{7f}";
            let named = format!("{}\u{2014} {name} AAAA\n", proof_at(NOW));
            let g = ProofGateway::answering(200, Vec::new()).await;
            for (hostile, quoted, longer_than) in [(long, "owned", 60_000), (named, name, 0)] {
                g.answer(200, hostile);
                let (a, _) = source(&g.url, &proof_at(NOW - HOLDS - 1));
                let refused = look(&a).await;
                let Refresh::NotTaken(raw) = &refused else {
                    panic!("{refused:?}")
                };
                assert!(raw.contains(quoted), "{raw:?}");
                assert!(raw.len() > longer_than, "{}", raw.len());
                let line = refused.said("m").unwrap();
                assert!(
                    line.starts_with("proxy model=m WARNING no log proof taken"),
                    "{line}"
                );
                assert!(line.ends_with("the proof in use stays"), "{line}");
                assert!(line.len() < 450, "{}", line.len());
                assert!(
                    line.chars().all(|c| c == ' ' || c.is_ascii_graphic()),
                    "{line:?}"
                );
            }
            assert_eq!(Refresh::NotDue.said("m"), None);
            assert_eq!(Refresh::AskedLately.said("m"), None);
            assert!(Refresh::Taken
                .said("m")
                .unwrap()
                .contains("taken from the gateway"));
        }

        /// A fresh proof with one byte changed is not taken, wherever the byte: header, index,
        /// checkpoint, log signature, cosignature. One byte in five is tried (each costs two
        /// admissions; all of them took 28 s in a debug build, measured 2026-12-03).
        #[tokio::test]
        async fn a_proof_falsified_by_one_byte_is_not_taken() {
            let stale = proof_at(NOW - HOLDS - 1);
            let fresh = proof_at(NOW).into_bytes();
            let g = ProofGateway::answering(200, fresh.clone()).await;
            let http = gateway_client().unwrap();
            let tried: Vec<usize> = (0..fresh.len()).step_by(5).collect();
            let mut refused_as_text = 0;
            for &i in &tried {
                let mut falsified = fresh.clone();
                falsified[i] ^= 1;
                g.answer(200, falsified);
                let (a, _) = source_through(http.clone(), &g.url, anchor(&stale, None));
                let said = not_taken(look(&a).await);
                refused_as_text += usize::from(said == "not UTF-8 text");
                assert!(
                    said == "not UTF-8 text" || said.ends_with("(code 100)"),
                    "byte {i}: {said}"
                );
                assert_eq!(in_use(&a), stale, "byte {i}");
            }
            assert_eq!(g.asked(), tried.len());
            // Nearly all of them reach the verifier: the proof is ASCII but for its em dashes.
            assert!(tried.len() > 60 && refused_as_text < 5, "{refused_as_text}");
        }

        /// A proof is taken only where the one in use is refused: now for a stale one, a day
        /// ahead for one near its end. So one older than the proof in use, the same one, or one
        /// that would not last the day, changes nothing: no answer takes the proof in use back.
        #[tokio::test]
        async fn a_proof_that_does_not_outlast_the_one_in_use_is_not_taken() {
            // One hour left.
            let pinned = proof_at(NOW - HOLDS + 3600);
            assert_eq!(today(&pinned, NOW), Ok(()));
            let older = [
                ("older", NOW - HOLDS + 1800),
                ("the same", NOW - HOLDS + 3600),
                ("a second younger", NOW - HOLDS + 3601),
                ("a second short of the day", NOW - HOLDS + DAY - 1),
            ];
            for (what, t) in older {
                // Each is admitted now: only its end refuses it.
                assert_eq!(today(&proof_at(t), NOW), Ok(()), "{what}");
                let g = ProofGateway::answering(200, proof_at(t)).await;
                let (a, _) = source(&g.url, &pinned);
                let said = not_taken(look(&a).await);
                assert!(said.contains("checkpoint stale"), "{what}: {said}");
                assert_eq!(in_use(&a), pinned, "{what}");
            }
            let g = ProofGateway::answering(200, proof_at(NOW - HOLDS + DAY)).await;
            let (a, _) = source(&g.url, &pinned);
            assert_eq!(look(&a).await, Refresh::Taken);
            assert_eq!(in_use(&a), proof_at(NOW - HOLDS + DAY));
            // The one taken is the one in use from then on: an older one, good for half an hour
            // more, does not take it back.
            let (a, clock) = source(&g.url, &proof_at(NOW - HOLDS - 1));
            g.answer(200, proof_at(NOW - HOLDS + 7200));
            assert_eq!(look(&a).await, Refresh::Taken);
            clock.store(NOW + 3600, Ordering::SeqCst);
            g.answer(200, proof_at(NOW - HOLDS + 5400));
            assert_eq!(today(&proof_at(NOW - HOLDS + 5400), NOW + 3600), Ok(()));
            assert!(not_taken(look(&a).await).contains("checkpoint stale"));
            assert_eq!(in_use(&a), proof_at(NOW - HOLDS + 7200));
        }

        /// The gateway's proof is held to the log's memory as the pins' own is: a fork of the
        /// log remembered, a log gone back, and a log grown without its consistency proof are
        /// refused. Growth with a consistency proof is taken at the next start.
        #[tokio::test]
        async fn a_proof_that_contradicts_the_logs_memory_is_not_taken() {
            let (r, other, third) = (reference(), reference_of("1.0.1"), reference_of("1.0.2"));
            let one = log_of(&[&r]);
            let two = log_of(&[&r, &other]);
            let fork = log_of(&[&r, &third]);
            let cases = [
                ("a fork", &two, &two, &fork, None, Some("log-fork: ")),
                ("the log's own", &two, &two, &two, None, None),
                ("gone back", &two, &two, &one, None, Some("log-rollback: ")),
                (
                    "grown",
                    &one,
                    &one,
                    &two,
                    None,
                    Some("the log grew from 1 to 2: a consistency proof from 1 is required"),
                ),
                (
                    "grown, shown consistent",
                    &one,
                    &one,
                    &two,
                    Some(two.consistency(1, NOW)),
                    None,
                ),
                (
                    "a fork shown consistent with another",
                    &one,
                    &one,
                    &fork,
                    Some(two.consistency(1, NOW)),
                    Some("log-consistency: "),
                ),
                // The memory alone refuses it: the pins' proof shows the same log as the answer.
                (
                    "the pins' own log, behind the memory",
                    &two,
                    &one,
                    &one,
                    None,
                    Some("log-rollback: "),
                ),
            ];
            for (what, remembered, pinned, answered, consistency, why) in cases {
                let pinned = pinned.proof(0, NOW - HOLDS - 1);
                let g = ProofGateway::answering(200, answered.proof(0, NOW)).await;
                let note = remembered.checkpoint_note(NOW - HOLDS - 1);
                let (a, _) = source_of(&g.url, anchor(&pinned, consistency.clone()));
                let memory = LogMemory::from_note(note.clone());
                a.memory
                    .set(BTreeMap::from([("m".into(), memory.clone())]))
                    .unwrap();
                let dir = tempfile::tempdir().unwrap();
                let file = memory_file(dir.path(), "m");
                std::fs::write(&file, &note).unwrap();
                let start = self::pinned(dir.path(), &g.url, &pinned, consistency);
                if let Some(why) = why {
                    let said = not_taken(look(&a).await);
                    assert!(
                        said.contains(why) && said.ends_with("(code 100)"),
                        "{what}: {said}"
                    );
                    assert_eq!(in_use(&a), pinned, "{what}");
                    assert_eq!(key_refusal(&a).await.0, REFUSED, "{what}");
                    assert!(start.check_references().await.is_err(), "{what}");
                    assert_eq!(std::fs::read_to_string(&file).unwrap(), note, "{what}");
                } else {
                    if same_checkpoint(&pinned, &answered.proof(0, NOW)) {
                        assert_eq!(look(&a).await, Refresh::Taken, "{what}");
                        assert_eq!(key_refusal(&a).await.0, ADMITTED, "{what}");
                    } else {
                        assert!(not_taken(look(&a).await).contains("log-consistency"));
                        assert_eq!(in_use(&a), pinned, "{what}");
                        assert_eq!(key_refusal(&a).await.0, REFUSED, "{what}");
                    }
                    assert_eq!(start.check_references().await, Ok(()), "{what}");
                    assert_eq!(key_refusal(&start).await.0, ADMITTED, "{what}");
                    let saved = std::fs::read_to_string(&file).unwrap();
                    assert_eq!(saved, answered.checkpoint_note(NOW), "{what}");
                }
                assert_eq!(a.memory.get().unwrap()["m"], memory, "{what}");
            }
        }

        /// With no memory of the log (a first run, or no `--log-memory-dir`), the checkpoint of
        /// the proof in use stands for it: a fork's head, a smaller log and a grown one are
        /// refused, as x0ne Engine's online check holds the log to a stale proof's checkpoint.
        #[tokio::test]
        async fn a_proof_that_does_not_extend_the_checkpoint_in_use_is_not_taken() {
            let (r, other, third) = (reference(), reference_of("1.0.1"), reference_of("1.0.2"));
            let one = log_of(&[&r]);
            let two = log_of(&[&r, &other]);
            let fork = log_of(&[&r, &third]);
            let cases = [
                ("the head of a fork", &two, &fork, "log-fork: "),
                ("a smaller log", &two, &one, "log-rollback: "),
                (
                    "a grown log",
                    &one,
                    &two,
                    "the log grew from 1 to 2: a consistency proof from 1 is required",
                ),
            ];
            // Stale, then an hour from its end.
            for cosigned in [NOW - HOLDS - 1, NOW - HOLDS + 3600] {
                for (what, pinned, answered, why) in &cases {
                    let pinned = pinned.proof(0, cosigned);
                    // From no memory, the answer alone is admitted: a proof of the reference,
                    // cosigned now, under the pinned log's key.
                    let alone = anchor(&answered.proof(0, NOW), None);
                    let mut none = x0ne_sdk::attest::LogMemory::new();
                    let dev = alone.dev.as_ref();
                    let admitted = crate::release::policy(&alone.release, dev, &mut none, NOW);
                    assert!(admitted.is_ok(), "{what}");
                    let g = ProofGateway::answering(200, answered.proof(0, NOW)).await;
                    let (a, _) = source(&g.url, &pinned);
                    let said = not_taken(look(&a).await);
                    let held = "now, against the checkpoint of the proof in use: release";
                    assert!(
                        said.starts_with(held)
                            && said.contains(why)
                            && said.ends_with("(code 100)"),
                        "{what}: {said}"
                    );
                    assert_eq!(in_use(&a), pinned, "{what}");
                    assert_eq!(g.asked(), 1, "{what}");
                    assert_eq!(a.memory.get(), None, "{what}");
                }
                // The control: the same log, cosigned anew.
                let g = ProofGateway::answering(200, two.proof(0, NOW)).await;
                let (a, _) = source(&g.url, &two.proof(0, cosigned));
                assert_eq!(look(&a).await, Refresh::Taken);
                assert_eq!(in_use(&a), two.proof(0, NOW));
            }
            // A running proxy never takes growth, even with a body in the pins.
            let g = ProofGateway::answering(200, two.proof(0, NOW)).await;
            let pinned = one.proof(0, NOW - HOLDS - 1);
            let (a, _) = source_of(&g.url, anchor(&pinned, Some(two.consistency(1, NOW))));
            let said = not_taken(look(&a).await);
            assert!(
                said.starts_with("now, against the checkpoint of the proof in use: release")
                    && said.contains("log-consistency")
                    && said.ends_with("(code 100)"),
                "{said}"
            );
            assert_eq!(in_use(&a), pinned);
        }

        /// Once running, only a lack of fresh cosignatures asks for another proof.
        /// Another entry, no proof or a memory that contradicts it sends nothing.
        #[tokio::test]
        async fn a_proof_refused_for_more_than_its_age_asks_nothing_of_the_gateway() {
            let (r, other, third) = (reference(), reference_of("1.0.1"), reference_of("1.0.2"));
            let one = log_of(&[&r]);
            let two = log_of(&[&r, &other]);
            let fork = log_of(&[&r, &third]);
            let cases = [
                (
                    "of another entry of the log",
                    two.proof(1, NOW),
                    None,
                    "this reference is not shown in the log",
                ),
                ("empty", String::new(), None, "not in the transparency log"),
                (
                    "its checkpoint alone",
                    two.checkpoint_note(NOW),
                    None,
                    "not in the transparency log",
                ),
                (
                    "of a fork of the log remembered",
                    fork.proof(0, NOW),
                    Some(two.checkpoint_note(NOW)),
                    "log-fork: ",
                ),
                (
                    "of a fork of the log remembered, an hour from its end",
                    fork.proof(0, NOW - HOLDS + 3600),
                    Some(two.checkpoint_note(NOW)),
                    "log-fork: ",
                ),
                (
                    "of a log gone back",
                    one.proof(0, NOW),
                    Some(two.checkpoint_note(NOW)),
                    "log-rollback: ",
                ),
                (
                    "of a log grown, without its consistency proof",
                    two.proof(0, NOW),
                    Some(one.checkpoint_note(NOW)),
                    "the log grew from 1 to 2",
                ),
            ];
            // A running check never asks. A separate start can ask for proof of this entry.
            let g = ProofGateway::answering(200, two.proof(0, NOW)).await;
            let gateway = ProofGateway::answering(200, two.proof(0, NOW)).await;
            for (what, pinned, remembered, why) in cases {
                let (a, _) = source(&g.url, &pinned);
                let memory = remembered
                    .clone()
                    .map_or_else(LogMemory::new, LogMemory::from_note);
                a.memory
                    .set(BTreeMap::from([("m".into(), memory)]))
                    .unwrap();
                assert_eq!(look(&a).await, Refresh::NotDue, "{what}");
                let e = a.check_chosen().unwrap_err();
                assert!(e.contains(why) && e.ends_with("(code 100)"), "{what}: {e}");
                let (said, detail) = key_refusal(&a).await;
                assert_eq!((said, format!("m: {detail}")), (REFUSED, e), "{what}");
                assert_eq!(in_use(&a), pinned, "{what}");
                assert_eq!(a.memory.get().unwrap()["m"].note(), remembered.as_deref());

                let dir = tempfile::tempdir().unwrap();
                let file = memory_file(dir.path(), "m");
                if let Some(note) = &remembered {
                    std::fs::write(&file, note).unwrap();
                }
                let start = self::pinned(dir.path(), &gateway.url, &pinned, None);
                let result = start.check_references().await;
                if pinned == two.proof(1, NOW) {
                    assert_eq!(result, Ok(()));
                    assert_eq!(in_use(&start), two.proof(0, NOW));
                } else {
                    assert!(result.unwrap_err().contains(why), "{what}");
                    assert_eq!(file.try_exists().unwrap(), remembered.is_some(), "{what}");
                    if let Some(note) = remembered {
                        assert_eq!(std::fs::read_to_string(file).unwrap(), note, "{what}");
                    }
                }
            }
            assert_eq!(g.seen(), Vec::<String>::new());
            assert_eq!(gateway.asked(), 7);
        }

        /// A proof whose checkpoint lacks a witness's cosignature is short of its quorum as a
        /// stale one is: the gateway's copy of the same checkpoint, cosigned, is taken.
        #[tokio::test]
        async fn a_proof_short_of_its_witnesses_is_replaced_as_a_stale_one() {
            let fresh = proof_at(NOW);
            let uncosigned: String = fresh
                .lines()
                .filter(|l| !l.contains("/witness "))
                .map(|l| format!("{l}\n"))
                .collect();
            let refusal = today(&uncosigned, NOW).unwrap_err();
            assert!(
                refusal.contains("checkpoint cosigned by 0 of the pinned witnesses, 1 required"),
                "{refusal}"
            );
            let g = ProofGateway::answering(200, fresh.clone()).await;
            let (a, _) = source(&g.url, &uncosigned);
            assert_eq!(a.check_references().await, Ok(()));
            assert_eq!(in_use(&a), fresh);
            assert_eq!(g.asked(), 1);
        }

        /// The gateway is asked from a day before the proof in use ends, to the second, and not
        /// before: a proxy whose proof has more than a day left sends nothing.
        #[tokio::test]
        async fn the_gateway_is_asked_from_a_day_before_the_proofs_end() {
            // Its last second is NOW + DAY.
            let pinned = proof_at(NOW - HOLDS + DAY);
            let g = ProofGateway::answering(404, "").await;
            let (a, clock) = source(&g.url, &pinned);
            for at in [NOW - 3 * DAY, NOW - 1, NOW] {
                clock.store(at, Ordering::SeqCst);
                assert_eq!(look(&a).await, Refresh::NotDue, "{at}");
                assert_eq!(a.check_references().await, Ok(()), "{at}");
                assert_eq!(key_refusal(&a).await.0, ADMITTED, "{at}");
            }
            assert_eq!(g.asked(), 0);
            // A second later it is due. Not served, the start and a key go on with the pins' own.
            clock.store(NOW + 1, Ordering::SeqCst);
            assert_eq!(not_taken(look(&a).await), "the gateway answered HTTP 404");
            assert_eq!(g.asked(), 1);
            let (a, clock) = source(&g.url, &pinned);
            clock.store(NOW + 1, Ordering::SeqCst);
            assert_eq!(a.check_references().await, Ok(()));
            assert_eq!(key_refusal(&a).await.0, ADMITTED);
            assert_eq!(g.asked(), 2);
            // Served, it is taken a day ahead, and nothing more is asked while it lasts.
            g.answer(200, proof_at(NOW));
            let (a, clock) = source(&g.url, &pinned);
            clock.store(NOW + 1, Ordering::SeqCst);
            assert_eq!(a.check_references().await, Ok(()));
            assert_eq!(in_use(&a), proof_at(NOW));
            clock.store(NOW + 30 * DAY, Ordering::SeqCst);
            assert_eq!(key_refusal(&a).await.0, ADMITTED);
            assert_eq!(g.asked(), 3);
        }

        /// A proxy that runs past its proof's end takes the gateway's at the next key: the pins'
        /// own admitted the start, a week later a key is verified with the gateway's.
        #[tokio::test]
        async fn a_proof_that_ends_while_the_proxy_runs_is_replaced_at_the_next_key() {
            let pinned = proof_at(NOW - HOLDS + 2 * DAY);
            let g = ProofGateway::answering(200, pinned.clone()).await;
            let (a, clock) = source(&g.url, &pinned);
            assert_eq!(a.check_references().await, Ok(()));
            assert_eq!(g.asked(), 0);
            clock.store(NOW + 7 * DAY, Ordering::SeqCst);
            let refusal = today(&pinned, NOW + 7 * DAY).unwrap_err();
            assert_eq!(key_refusal(&a).await, (REFUSED, refusal));
            assert_eq!(g.seen(), [request()]);
            // The operator refreshed the gateway's copy: a minute later it is taken.
            g.answer(200, proof_at(NOW + 7 * DAY - 3600));
            clock.store(NOW + 7 * DAY + PROOF_ASK_REFUSED_SECS, Ordering::SeqCst);
            assert_eq!(key_refusal(&a).await.0, ADMITTED);
            assert_eq!(g.asked(), 2);
            assert_eq!(g.seen().len(), 4);
        }

        /// The gateway is asked for the proof of the reference the pins name, by its SHA-256: a
        /// gateway whose nodes run several releases of a model serves each client its own.
        #[tokio::test]
        async fn the_gateway_is_asked_for_the_proof_of_the_pinned_reference() {
            use sha2::{Digest, Sha256};
            let g = ProofGateway::answering(404, "").await;
            let (a, _) = source(&g.url, &proof_at(NOW - HOLDS - 1));
            assert!(matches!(look(&a).await, Refresh::NotTaken(_)));
            let pinned = crate::hex(&Sha256::digest(reference())[..]);
            let asked = format!("GET /v2/e2e/tlog-proof?model=m&reference={pinned}");
            assert_eq!(g.seen(), [asked]);
        }

        /// The start's admission is judged at a reading of the clock made after the gateway was
        /// asked, as a key's is after its fetches: a proof taken that ended meanwhile fails it.
        #[tokio::test]
        async fn the_start_judges_at_a_time_read_after_the_gateway_was_asked() {
            let theirs = proof_at(NOW - HOLDS + 5);
            let g = ProofGateway::answering(200, theirs.clone()).await;
            let (a, _) = source(&g.url, &proof_at(NOW - HOLDS - 1));
            // NOW for the look, ten seconds on at every reading after it.
            let reads = AtomicU64::new(0);
            let a = a.with_clock(move || match reads.fetch_add(1, Ordering::SeqCst) {
                0 => NOW,
                _ => NOW + 10,
            });
            let e = a.check_references().await.unwrap_err();
            let detail = today(&theirs, NOW + 10).unwrap_err();
            assert_eq!(e, format!("{NOT_STARTED}m: {detail}"));
            assert_eq!((g.asked(), in_use(&a)), (1, theirs));
        }

        /// The gateway is asked for a model's proof once a minute at most while its reference is
        /// refused, once an hour while its proof is only near its end, by a clock that may be
        /// set back: a proxy asked for keys in a loop does not ask the gateway in one.
        #[tokio::test]
        async fn the_gateway_is_asked_once_a_minute_refused_and_once_an_hour_ahead() {
            let g = ProofGateway::answering(404, "").await;
            let (a, clock) = source(&g.url, &proof_at(NOW - HOLDS - 1));
            let at = |t: u64| clock.store(t, Ordering::SeqCst);
            assert!(matches!(look(&a).await, Refresh::NotTaken(_)));
            for t in [NOW, NOW + 59] {
                at(t);
                assert_eq!(look(&a).await, Refresh::AskedLately, "{t}");
                assert_eq!(key_refusal(&a).await.0, REFUSED, "{t}");
            }
            assert_eq!(g.asked(), 1);
            at(NOW + 60);
            assert!(matches!(look(&a).await, Refresh::NotTaken(_)));
            assert_eq!(g.asked(), 2);
            // Set back: a minute from the last ask either way.
            at(NOW + 1);
            assert_eq!(look(&a).await, Refresh::AskedLately);
            at(NOW);
            assert!(matches!(look(&a).await, Refresh::NotTaken(_)));
            assert_eq!(g.asked(), 3);

            // Two hours left: asked once an hour.
            let g = ProofGateway::answering(404, "").await;
            let (a, clock) = source(&g.url, &proof_at(NOW - HOLDS + 7200));
            let at = |t: u64| clock.store(t, Ordering::SeqCst);
            assert!(matches!(look(&a).await, Refresh::NotTaken(_)));
            for t in [NOW + 60, NOW + 3599] {
                at(t);
                assert_eq!(look(&a).await, Refresh::AskedLately, "{t}");
            }
            at(NOW + 3600);
            assert!(matches!(look(&a).await, Refresh::NotTaken(_)));
            assert_eq!(g.asked(), 2);

            // A hundred seconds left: asked ahead, then, its end passed, by the minute.
            let g = ProofGateway::answering(404, "").await;
            let (a, clock) = source(&g.url, &proof_at(NOW - HOLDS + 100));
            let at = |t: u64| clock.store(t, Ordering::SeqCst);
            assert!(matches!(look(&a).await, Refresh::NotTaken(_)));
            at(NOW + 100);
            assert_eq!(look(&a).await, Refresh::AskedLately);
            at(NOW + 101);
            assert!(matches!(look(&a).await, Refresh::NotTaken(_)));
            at(NOW + 160);
            assert_eq!(look(&a).await, Refresh::AskedLately);
            at(NOW + 161);
            assert!(matches!(look(&a).await, Refresh::NotTaken(_)));
            assert_eq!(g.asked(), 3);
        }

        /// A reference whose signature does not verify is refused by the release key, not by
        /// the log: the gateway is asked for nothing, whatever its proof's age.
        #[tokio::test]
        async fn a_signature_that_does_not_verify_asks_nothing_of_the_gateway() {
            let g = ProofGateway::answering(200, proof_at(NOW)).await;
            for proof in [proof_at(NOW), proof_at(NOW - HOLDS - 1)] {
                let mut pins = anchor(&proof, None);
                let last = pins.release.signature.len() - 1;
                pins.release.signature[last] ^= 1;
                let (a, _) = source_of(&g.url, pins);
                assert_eq!(look(&a).await, Refresh::NotDue);
                let e = a.check_references().await.unwrap_err();
                assert!(e.ends_with("(code 99)"), "{e}");
                assert_eq!(key_refusal(&a).await.0, REFUSED);
            }
            assert_eq!(g.seen(), Vec::<String>::new());
        }

        /// The key source of models `m` and `n`, each pinned as [`source`] pins `m` with the
        /// proof cosigned at `cosigned`, their log memory kept in `dir`; and its clock.
        fn source_in(
            gateway: &str,
            cosigned: u64,
            dir: &std::path::Path,
        ) -> (Arc<Attested>, Arc<AtomicU64>) {
            let clock = Arc::new(AtomicU64::new(NOW));
            let read = clock.clone();
            let pins = |model: &str| (model.to_string(), anchor(&proof_at(cosigned), None));
            let anchors = BTreeMap::from([pins("m"), pins("n")]);
            let (http, dir) = (gateway_client().unwrap(), Some(dir.to_path_buf()));
            let a = Attested::new(gateway, "x0ne-sk-k1.secret", http, anchors, dir)
                .with_clock(move || read.load(Ordering::SeqCst));
            (Arc::new(a), clock)
        }

        /// What an ask ahead of a question of `m` came to: its refusal's code, or its `why`.
        async fn ahead_of_a_question(a: &Attested) -> String {
            match a.key_if_up("m").expect("asked ahead").await.map(drop) {
                Err(KeyRefusal::Gateway(r)) => {
                    let v: Value = serde_json::from_slice(&r.body).unwrap();
                    v["error"]["code"].as_str().unwrap_or("").to_string()
                }
                Err(KeyRefusal::Unverified { why, .. }) => why.to_string(),
                Err(KeyRefusal::Unreached(said)) => said,
                Ok(()) => "a key".to_string(),
            }
        }
    }

    /// The tests of this module held on the host's clock: `ci/proxy-tests.sh` runs them
    /// alone, one at a time, once the others are done (`--alone`); its runs of the
    /// others skip them.
    mod host_clock {
        use super::*;

        /// 2026-12-22: the mode was checked on one opening of the path, and the
        /// secret read from another. A link stays allowed: what it names when opened is judged.
        #[test]
        fn a_secret_file_replaced_between_its_check_and_its_read_never_gives_another_files_words() {
            use std::sync::atomic::{AtomicBool, Ordering};
            let dir = tempfile::tempdir().unwrap();
            let at = |name: &str| dir.path().join(name);
            for (name, words, mode) in [
                ("mine", "kept-to-its-owner\n", 0o600),
                ("theirs", "open-to-everyone\n", 0o644),
            ] {
                std::fs::write(at(name), words).unwrap();
                std::fs::set_permissions(at(name), std::fs::Permissions::from_mode(mode)).unwrap();
            }
            let key = at("key");
            std::os::unix::fs::symlink("mine", &key).unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let flip = {
                let (next, key, stop) = (at("next"), key.clone(), stop.clone());
                std::thread::spawn(move || {
                    for to in ["theirs", "mine"].iter().cycle() {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        std::os::unix::fs::symlink(to, &next).unwrap();
                        std::fs::rename(&next, &key).unwrap();
                    }
                })
            };
            let until = std::time::Instant::now() + Duration::from_millis(1_500);
            let (mut kept, mut other) = (0u64, None);
            while other.is_none() && std::time::Instant::now() < until {
                match read_secret_file(&key) {
                    Ok(s) if s == "kept-to-its-owner" => kept += 1,
                    Ok(s) => other = Some(s),
                    Err(_) => {}
                }
            }
            stop.store(true, Ordering::Relaxed);
            flip.join().unwrap();
            assert_eq!(
                other, None,
                "a secret came from a file open to others, after {kept} reads of the owner's"
            );
            assert!(
                kept > 0,
                "the owner's file was never read: nothing was tried"
            );
        }
    }
}
