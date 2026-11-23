//! The fleet directory (`x0ne-fleet/directory/v1`, `docs/fleet-directory.md`):
//! the TDs a gateway lists for one model, each with an id, a state and a load.
//!
//! Hints only. The directory is not authenticated and carries no proof:
//! whoever serves it can list a TD that does not exist, leave one out, or
//! give a false state or load. That costs availability, not confidentiality,
//! as long as the caller seals only to a TD it verified itself, under its
//! own nonce ([`crate::attest::verify_key`]). [`Directory::parse`] holds the
//! document to its format and to the caller's clock, and refuses it whole.
//!
//! [`Selector`] draws a TD from the directory by load, has the caller verify
//! it under its own nonce, keeps the keys that passed, and reads the
//! gateway's answers to each request ([`classify`]). It names a TD to seal
//! to only when that TD's key passed, serves the caller's model and is live
//! at the caller's `now`: never a TD the caller did not verify, whatever the
//! gateway answers. A request sealed to a TD stays on it, goes out again
//! only on one of the gateway's answers that say it did not reach the TD,
//! once at most, and is bounded in time and in waits ([`Limits`]).

use crate::attest::{VerifiedKey, SESSION_EXPIRY_GUARD_SECS};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

/// The schema of a directory.
pub const DIRECTORY_SCHEMA: &str = "x0ne-fleet/directory/v1";
/// A directory larger than this is refused before it is parsed.
pub const MAX_DIRECTORY_BYTES: usize = 64 * 1024;
/// At most this many TDs in one directory.
pub const MAX_TDS: usize = 256;
/// `expires_at_unix - issued_at_unix` is at most this.
pub const MAX_DIRECTORY_TTL_SECS: u64 = 300;
/// A TD's load runs from 0 to this.
pub const MAX_LOAD: u16 = 1000;
/// The longest id `^[a-z0-9][a-z0-9-]{0,62}$` allows.
const MAX_ID_LEN: usize = 63;

/// The state the gateway gives a TD: a hint, like the rest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TdState {
    /// `ready`: takes new requests.
    Ready,
    /// `draining`: leaving the pool, finishes its requests, takes no new one.
    Draining,
}

/// One TD of a directory, as the gateway lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TdEntry {
    /// `^[a-z0-9][a-z0-9-]{0,62}$`, unique in its directory: the `<id>` of
    /// `/v2/fleet/td/<id>/<rest>`.
    pub id: String,
    pub state: TdState,
    /// 0 to [`MAX_LOAD`].
    pub load: u16,
}

/// A directory that [`Directory::parse`] accepted: its format holds, and
/// nothing in it is proven.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Directory {
    /// The catalogue name of the model the listed TDs serve, as the gateway says.
    pub model: String,
    /// Expired once the caller's `now` reaches it.
    pub expires_at_unix: u64,
    pub tds: Vec<TdEntry>,
}

/// The document on the wire.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireDirectory {
    schema: String,
    model: String,
    issued_at_unix: u64,
    expires_at_unix: u64,
    tds: Vec<WireTd>,
}

/// One entry on the wire. `state` and `load` are read wider than they may
/// be, then judged, so that their refusal names them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireTd {
    id: String,
    state: String,
    load: u64,
}

impl Directory {
    /// The directory in `bytes`, judged at the caller's `now` (Unix
    /// seconds), or why it is refused. In order: the size
    /// ([`MAX_DIRECTORY_BYTES`]), before any parsing; the fields, exactly
    /// these at both levels; the schema; `expires_at_unix` after
    /// `issued_at_unix`, by at most [`MAX_DIRECTORY_TTL_SECS`]; `now` before
    /// `expires_at_unix`; at most [`MAX_TDS`] TDs; then each TD's id, its
    /// uniqueness, its state and its load. `issued_at_unix` is not compared
    /// with `now`: a clock behind the gateway's still drops the directory at
    /// `expires_at_unix`.
    pub fn parse(bytes: &[u8], now: u64) -> Result<Directory, String> {
        if bytes.len() > MAX_DIRECTORY_BYTES {
            return Err(format!(
                "fleet directory: {} bytes, too large (at most {MAX_DIRECTORY_BYTES})",
                bytes.len()
            ));
        }
        let w: WireDirectory =
            serde_json::from_slice(bytes).map_err(|e| format!("fleet directory: {e}"))?;
        if w.schema != DIRECTORY_SCHEMA {
            return Err(format!(
                "fleet directory: schema {:?}, expected {DIRECTORY_SCHEMA:?}",
                w.schema
            ));
        }
        // checked_sub: the times are the sender's, and a subtraction that
        // overflowed would panic in a debug build.
        let ttl = match w.expires_at_unix.checked_sub(w.issued_at_unix) {
            Some(ttl) if ttl > 0 => ttl,
            _ => {
                return Err(format!(
                    "fleet directory: expires_at_unix {} is not after issued_at_unix {}",
                    w.expires_at_unix, w.issued_at_unix
                ))
            }
        };
        if ttl > MAX_DIRECTORY_TTL_SECS {
            return Err(format!(
                "fleet directory: ttl {ttl} s, more than {MAX_DIRECTORY_TTL_SECS}"
            ));
        }
        if now >= w.expires_at_unix {
            return Err(format!(
                "fleet directory: expired at {} (unix), now is {now}",
                w.expires_at_unix
            ));
        }
        if w.tds.len() > MAX_TDS {
            return Err(format!(
                "fleet directory: {} tds, too many (at most {MAX_TDS})",
                w.tds.len()
            ));
        }
        let mut seen = BTreeSet::new();
        let mut tds = Vec::with_capacity(w.tds.len());
        for td in &w.tds {
            if !is_td_id(&td.id) {
                return Err(format!(
                    "fleet directory: td id {:?} is not 1 to {MAX_ID_LEN} characters of \
                     a-z, 0-9 and '-', opening on a letter or a digit",
                    td.id
                ));
            }
            if !seen.insert(td.id.as_str()) {
                return Err(format!("fleet directory: duplicate td id {:?}", td.id));
            }
            let state = match td.state.as_str() {
                "ready" => TdState::Ready,
                "draining" => TdState::Draining,
                other => {
                    return Err(format!(
                        "fleet directory: td {:?}: state {other:?}, \
                         expected \"ready\" or \"draining\"",
                        td.id
                    ))
                }
            };
            let load = u16::try_from(td.load)
                .ok()
                .filter(|l| *l <= MAX_LOAD)
                .ok_or_else(|| {
                    format!(
                        "fleet directory: td {:?}: load {}, more than {MAX_LOAD}",
                        td.id, td.load
                    )
                })?;
            tds.push(TdEntry {
                id: td.id.clone(),
                state,
                load,
            });
        }
        Ok(Directory {
            model: w.model,
            expires_at_unix: w.expires_at_unix,
            tds,
        })
    }
}

/// `^[a-z0-9][a-z0-9-]{0,62}$`, by hand: this crate has no regex. Anchored
/// at both ends, so a final newline is refused too.
fn is_td_id(id: &str) -> bool {
    let alnum = |c: u8| c.is_ascii_lowercase() || c.is_ascii_digit();
    match id.as_bytes().split_first() {
        Some((&first, rest)) => {
            id.len() <= MAX_ID_LEN && alnum(first) && rest.iter().all(|&c| alnum(c) || c == b'-')
        }
        None => false,
    }
}

/// What the gateway said, in front of the TD, to one request under
/// `/v2/fleet/td/<id>/`: [`classify`] reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GatewayAnswer {
    /// A 2xx: the body is the TD's answer, for the caller to read.
    Ok,
    /// `409 {"error":"td_draining","td":"<id>"}`: the TD leaves the pool.
    TdDraining,
    /// `404 {"error":"td_unknown","td":"<id>"}`: no such TD for this client,
    /// the same answer for an absent TD and for another account's.
    TdUnknown,
    /// `429 {"error":"rate_limited","retry_after_s":N}`, N from 1 to 3600:
    /// wait, then ask the same TD again.
    RateLimited { retry_after_s: u64 },
    /// `503 {"error":"td_starting","td":"<id>","retry_after_s":N}`, N from 1
    /// to 3600: the TD is starting; wait, then ask the same TD again.
    TdStarting { retry_after_s: u64 },
    /// Anything else, a 409, 404, 429 or 503 that is not exactly the above
    /// included: the request fails, nothing is retried. A send that got no
    /// HTTP status at all (the connection lost, a timeout) is reported as
    /// this too: the request may have run, and is not sent again. The
    /// caller bounds each send by [`Selector::deadline`].
    Error(String),
}

/// The longest wait a 429 may ask for.
const MAX_RETRY_AFTER_SECS: u64 = 3600;

/// The body of a 409 or a 404.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireTdAnswer {
    error: String,
    td: String,
}

/// The body of a 429.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireRateLimited {
    error: String,
    retry_after_s: u64,
}

/// The body of a 503 `td_starting`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireTdStarting {
    error: String,
    td: String,
    retry_after_s: u64,
}

/// A wait a 429 or a 503 `td_starting` may ask for: 1 to 3600 s.
fn wait_in_range(secs: u64) -> bool {
    (1..=MAX_RETRY_AFTER_SECS).contains(&secs)
}

/// The gateway's answer to a request for `asked_td`, from its HTTP status
/// and body. A 409 or 404 counts only with exactly its body, naming
/// `asked_td`; a 429 only with exactly its body and a wait of 1 to 3600 s; a
/// 503 only as `td_starting`, exactly, naming `asked_td`, with a wait of 1
/// to 3600 s. Any other non-2xx is a [`GatewayAnswer::Error`]. Nothing of the body is
/// echoed: the error names the status and `asked_td` only.
pub fn classify(asked_td: &str, status: u16, body: &[u8]) -> GatewayAnswer {
    match status {
        200..=299 => GatewayAnswer::Ok,
        409 => td_answer(
            asked_td,
            status,
            body,
            "td_draining",
            GatewayAnswer::TdDraining,
        ),
        404 => td_answer(
            asked_td,
            status,
            body,
            "td_unknown",
            GatewayAnswer::TdUnknown,
        ),
        429 => match serde_json::from_slice::<WireRateLimited>(body) {
            Ok(w) if w.error == "rate_limited" && wait_in_range(w.retry_after_s) => {
                GatewayAnswer::RateLimited {
                    retry_after_s: w.retry_after_s,
                }
            }
            Ok(w) if w.error == "rate_limited" => GatewayAnswer::Error(format!(
                "gateway: 429 for td {asked_td:?}: retry_after_s is not 1 to {MAX_RETRY_AFTER_SECS}"
            )),
            _ => GatewayAnswer::Error(format!(
                "gateway: 429 for td {asked_td:?}, with a body other than \
                 {{\"error\":\"rate_limited\",\"retry_after_s\":N}}"
            )),
        },
        503 => td_starting(asked_td, body),
        _ => GatewayAnswer::Error(format!("gateway: HTTP {status} for td {asked_td:?}")),
    }
}

/// A 503: `{"error":"td_starting","td":<asked>,"retry_after_s":N}` exactly,
/// N from 1 to 3600, else an error.
fn td_starting(asked: &str, body: &[u8]) -> GatewayAnswer {
    match serde_json::from_slice::<WireTdStarting>(body) {
        Ok(w) if w.error == "td_starting" && w.td != asked => GatewayAnswer::Error(format!(
            "gateway: 503 td_starting for td {asked:?} names another td"
        )),
        Ok(w) if w.error == "td_starting" && wait_in_range(w.retry_after_s) => {
            GatewayAnswer::TdStarting {
                retry_after_s: w.retry_after_s,
            }
        }
        Ok(w) if w.error == "td_starting" => GatewayAnswer::Error(format!(
            "gateway: 503 td_starting for td {asked:?}: retry_after_s is not 1 to {MAX_RETRY_AFTER_SECS}"
        )),
        _ => GatewayAnswer::Error(format!(
            "gateway: 503 for td {asked:?}, with a body other than \
             {{\"error\":\"td_starting\",\"td\":{asked:?},\"retry_after_s\":N}}"
        )),
    }
}

/// A 409 or 404: `{"error":<code>,"td":<asked>}` exactly, else an error.
fn td_answer(
    asked: &str,
    status: u16,
    body: &[u8],
    code: &str,
    answer: GatewayAnswer,
) -> GatewayAnswer {
    match serde_json::from_slice::<WireTdAnswer>(body) {
        Ok(w) if w.error == code && w.td == asked => answer,
        Ok(w) if w.error == code => GatewayAnswer::Error(format!(
            "gateway: {status} {code} for td {asked:?} names another td"
        )),
        _ => GatewayAnswer::Error(format!(
            "gateway: {status} for td {asked:?}, with a body other than \
             {{\"error\":\"{code}\",\"td\":{asked:?}}}"
        )),
    }
}

/// What the caller does next, for the request a [`Selector`] drives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Next {
    /// Seal to [`Selector::key`] of this TD, send, and report the answer
    /// ([`classify`]) to [`Selector::answered`]: a send that got no HTTP
    /// status (the connection lost, a timeout) as
    /// [`GatewayAnswer::Error`]. The selector reads no clock: the caller
    /// bounds the send by [`Selector::deadline`], past which a
    /// [`Selector::next`] ends the request.
    Use(String),
    /// Fetch this TD's key under a nonce of the caller's own
    /// (`/v2/fleet/td/<id>/e2e/key?nonce=<64 lowercase hex>`). A 2xx goes to
    /// [`crate::attest::verify_key`], then to [`Selector::verified`] or
    /// [`Selector::refused`], never to [`Selector::answered`]; any other
    /// status goes to [`classify`], then [`Selector::answered`]. Then ask
    /// [`Selector::next`].
    Verify(String),
    /// Wait `secs`, then ask [`Selector::next`]: it gives this TD again,
    /// unless the TD was dropped meanwhile. The wait ends before the
    /// request's deadline ([`Limits`]).
    Wait { td: String, secs: u64 },
    /// The TD the request was sealed to answered a 2xx: the request is
    /// over, and the body is its answer, opened under the key it was sealed
    /// to.
    Done,
    /// The request fails, for this reason; nothing is retried. When the
    /// cause is the caller's own call (an answer for a TD other than the
    /// request's, a 2xx with no request on its way, a wait out of range),
    /// the selector changes nothing.
    Fail(String),
    /// The request was sent to this TD by the last [`Next::Use`], and the
    /// answer to that send is not reported: report it to
    /// [`Selector::answered`], or end the request with
    /// [`Selector::abandon`]. The request is not over, and nothing changed.
    Report(String),
}

/// What the selector reads of a verified key: the model its TD serves and
/// when its session ends, both bound by the quote.
pub trait VerifiedTd {
    fn model(&self) -> &str;
    fn session_expires_at_unix(&self) -> u64;
}

impl VerifiedTd for VerifiedKey {
    fn model(&self) -> &str {
        &self.session_config.model
    }

    fn session_expires_at_unix(&self) -> u64 {
        self.session_config.expires_at_unix
    }
}

/// A request is retried on another TD at most this many times.
const MAX_RETRIES: u8 = 1;
/// A request goes out at most this many times, to one TD or two: the
/// gateway's 409, 429 or 503 `td_starting` to the last send fails it.
const MAX_SENDS: u8 = 2;

/// [`Limits::request_secs`] by default: a request may last ten minutes from
/// its first [`Selector::next`]. A choice, not a measurement.
pub const DEFAULT_REQUEST_SECS: u64 = 600;
/// [`Limits::max_waits`] by default. A choice, not a measurement.
pub const DEFAULT_MAX_WAITS: u8 = 8;

/// How long one request may last, and how many times it may wait. The
/// selector reads no clock: both are judged on the caller's `now`. A
/// request keeps the limits it began with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Seconds from the request's first [`Selector::next`] to its deadline
    /// ([`Selector::deadline`]): a later step at the deadline, its send
    /// reported or not, or a wait that would end at or past it, fails the
    /// request at once.
    pub request_secs: u64,
    /// The most [`Next::Wait`]s one request gets, its key fetches' waits and
    /// its own together: the gateway's next 429 or 503 `td_starting` fails
    /// it. A 429 or `td_starting` that answers the request itself is
    /// honoured once at most: one that answers its second send fails it.
    /// The waits of its key fetches stay under this, on the next TD after a
    /// 409 too, and a request runs twice at most.
    pub max_waits: u8,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            request_secs: DEFAULT_REQUEST_SECS,
            max_waits: DEFAULT_MAX_WAITS,
        }
    }
}

/// The request in progress.
#[derive(Debug)]
struct Request {
    /// Its TD: drawn, sealed to, or waited on.
    td: Option<String>,
    /// A [`Next::Use`] named `td`: the request was sealed to it, and stays
    /// on it until the gateway's 409 or `td` is dropped.
    sealed: bool,
    /// That [`Next::Use`] was given, and its answer not yet reported.
    in_flight: bool,
    /// At most `MAX_RETRIES`.
    retries: u8,
    /// The [`Next::Use`]s given, at most `MAX_SENDS`.
    sends: u8,
    /// The [`Next::Wait`]s so far, at most `max_waits`.
    waits: u8,
    /// [`Limits::max_waits`] when the request began.
    max_waits: u8,
    /// Unix seconds: its first `next`, plus [`Limits::request_secs`] when
    /// the request began.
    deadline: u64,
}

/// Chooses the TD of each request from a [`Directory`], keeps the keys the
/// caller verified, and reads the gateway's answers. Holds no socket, clock
/// or randomness: `now` and `draw` come from the caller, and so does every
/// wait.
///
/// The model is the caller's: a directory or a key for another one is
/// refused. One request at a time: it runs from a [`Selector::next`] to a
/// [`Next::Done`] or a [`Next::Fail`]. A TD is drawn among the ready TDs not
/// dropped, with a weight of `1001 - load`, by `draw % total` in directory
/// order: `draw` is a fresh random `u64` on each call, or the draw is the
/// caller's choice, not the load's. Nothing is drawn once `now` reaches the directory's
/// `expires_at_unix`: [`Selector::refresh`] gives a new one and keeps the
/// keys of the TDs it still lists. [`Next::Use`] names only a TD whose key
/// was verified, serves the caller's model, and is live at `now`: before its
/// session's `expires_at_unix - SESSION_EXPIRY_GUARD_SECS`. A TD is dropped
/// for good, its key with it, when it is refused, serves another model,
/// answers 404 `td_unknown` or 409 `td_draining`.
///
/// Once a [`Next::Use`] seals the request to a TD, the request stays on it:
/// a refresh never moves it, and its 2xx is judged on the session as it
/// stood at sealing. Of the gateway's four answers that say it did not
/// reach the TD, 409, 429 and 503 `td_starting` send it out again, and 404
/// fails it; any other failure once sent is final. A request goes out
/// twice at most: a 409, 429 or `td_starting` answering its second send
/// fails it, so a gateway that carries every send to its TD and still
/// answers one of them has it run twice at most. A 409, or the sealed TD
/// dropped, moves it to one other TD, once; a 429 or a `td_starting`
/// waits on the same TD and costs no retry. Each request is bounded by the
/// [`Limits`] it began with: a deadline on the caller's `now`
/// ([`Selector::deadline`]), past which a [`Selector::next`] ends it even
/// with its send unreported, and a number of waits. A caller that will not
/// report a send ends its request with [`Selector::abandon`].
#[derive(Debug)]
pub struct Selector<K: VerifiedTd = VerifiedKey> {
    directory: Directory,
    /// The catalog name the caller asks for.
    model: String,
    keys: BTreeMap<String, K>,
    dropped: BTreeSet<String>,
    limits: Limits,
    request: Option<Request>,
}

impl<K: VerifiedTd> Selector<K> {
    /// A selector for `model`, the catalog name the caller asks for, with
    /// [`Limits::default`]. The gateway writes `directory.model`: a
    /// directory for another model is refused.
    pub fn new(directory: Directory, model: &str) -> Result<Selector<K>, String> {
        same_model(&directory, model)?;
        Ok(Selector {
            directory,
            model: model.to_owned(),
            keys: BTreeMap::new(),
            dropped: BTreeSet::new(),
            limits: Limits::default(),
            request: None,
        })
    }

    /// The same selector with the caller's `limits`, for the requests it
    /// begins from now on: the request in progress keeps its own.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Selector<K> {
        self.limits = limits;
        self
    }

    /// The deadline of the request in progress, in Unix seconds: its first
    /// [`Selector::next`] plus [`Limits::request_secs`]. `None` when no
    /// request is in progress. The caller bounds each send by it: a
    /// [`Selector::next`] at or past it ends the request, its send reported
    /// or not.
    #[must_use]
    pub fn deadline(&self) -> Option<u64> {
        self.request.as_ref().map(|r| r.deadline)
    }

    /// Ends the request in progress, if any: for a caller whose send failed
    /// in a way it will not report, or that gives the request up. Nothing is
    /// dropped and no retry is spent; the verified keys stay, but for those
    /// of TDs no longer listed, which go as at every end. A request
    /// abandoned after its send may have run: the next [`Selector::next`]
    /// begins a new request, sent anew.
    pub fn abandon(&mut self) {
        self.end();
    }

    /// A new directory in place of the current one, for the same model. The
    /// keys of the TDs it still lists are kept, the others dropped; a TD
    /// dropped stays dropped. The request in progress goes on, on its TD if
    /// it was sealed to one, whatever the new directory says of that TD. A
    /// directory for another model is refused, and nothing changes.
    pub fn refresh(&mut self, directory: Directory) -> Result<(), String> {
        same_model(&directory, &self.model)?;
        self.keys
            .retain(|id, _| directory.tds.iter().any(|t| t.id == *id));
        self.directory = directory;
        Ok(())
    }

    /// The request's next step, begun on the first call: [`Next::Use`] if
    /// its TD's key is live at `now`, [`Next::Verify`] otherwise. Its TD is
    /// the one it was sealed to, if any and not dropped; else the one drawn
    /// for it, while still ready and listed; else a TD drawn now with
    /// `draw`, the sealed TD's one retry spent if it was dropped.
    /// [`Next::Fail`] when, past its first step, `now` reaches the request's
    /// deadline, its send reported or not: the request is over; or when a TD
    /// is to be drawn and the directory expired or no ready TD is left.
    /// Before the deadline, [`Next::Report`] when the request was sent and
    /// its answer not reported to [`Selector::answered`]: that one changes
    /// nothing.
    pub fn next(&mut self, now: u64, draw: u64) -> Next {
        // The first step begins the request, under the limits of the moment:
        // it is never at its own deadline, even when `now + request_secs`
        // saturates.
        let first = self.request.is_none();
        let limits = self.limits;
        let r = self.request.get_or_insert(Request {
            td: None,
            sealed: false,
            in_flight: false,
            retries: 0,
            sends: 0,
            waits: 0,
            max_waits: limits.max_waits,
            deadline: now.saturating_add(limits.request_secs),
        });
        if !first && now >= r.deadline {
            let deadline = r.deadline;
            let unreported = match (&r.td, r.in_flight) {
                (Some(td), true) => format!(", its send to td {td:?} not reported"),
                _ => String::new(),
            };
            return self.fail(format!(
                "fleet: the request reached its deadline, {deadline} (unix), now is \
                 {now}{unreported}: it fails"
            ));
        }
        if r.in_flight {
            return Next::Report(r.td.clone().unwrap_or_default());
        }
        let (td, sealed) = (r.td.clone(), r.sealed);
        if let Some(td) = td {
            if sealed && !self.dropped.contains(&td) {
                return self.name(td, now);
            }
            if sealed {
                let spent = format!(
                    "fleet: td {td:?}, the request was sealed to, is dropped and the \
                     request's one retry is spent: no verified TD takes it"
                );
                if let Err(fail) = self.move_on(spent) {
                    return fail;
                }
            } else if self.selectable(&td) {
                return self.name(td, now);
            }
        }
        if now >= self.directory.expires_at_unix {
            return self.fail(format!(
                "fleet: the directory expired at {} (unix), now is {now}: \
                 no TD is drawn from it before a refresh",
                self.directory.expires_at_unix
            ));
        }
        match self.draw(draw) {
            Some(td) => {
                let td = td.to_owned();
                self.name(td, now)
            }
            None => self.fail(format!(
                "fleet: no verified TD for {:?}: none of the {} listed is ready and not dropped",
                self.directory.model,
                self.directory.tds.len()
            )),
        }
    }

    /// `key` is what `verify_key` returned for `td`, under the caller's
    /// nonce. Kept if `td` is listed, or is the TD the request in progress
    /// was sealed to, is not dropped, serves the caller's model and is live
    /// at `now`; a key of another model, or one already within the guard,
    /// drops `td` (as a refusal does). The key of a TD no longer listed goes
    /// when its request ends.
    pub fn verified(&mut self, td: &str, key: K, now: u64) -> Result<(), String> {
        let sealed_to = self
            .request
            .as_ref()
            .is_some_and(|r| r.sealed && r.td.as_deref() == Some(td));
        if !sealed_to && !self.directory.tds.iter().any(|t| t.id == td) {
            return Err(format!("fleet: td {td:?} is not in the directory"));
        }
        if self.dropped.contains(td) {
            return Err(format!(
                "fleet: td {td:?} was dropped, it is not used again"
            ));
        }
        if key.model() != self.model {
            let e = format!(
                "fleet: td {td:?} serves model {:?}, the caller asked for {:?}: refused",
                key.model(),
                self.model
            );
            self.drop_td(td);
            return Err(e);
        }
        if !live(&key, now) {
            let e = format!(
                "fleet: td {td:?}: its session ends at {} (unix), within \
                 {SESSION_EXPIRY_GUARD_SECS}s of now ({now}): refused",
                key.session_expires_at_unix()
            );
            self.drop_td(td);
            return Err(e);
        }
        self.keys.insert(td.to_owned(), key);
        Ok(())
    }

    /// `verify_key` refused `td`, or its key could not be fetched: it is
    /// dropped, never drawn again.
    pub fn refused(&mut self, td: &str) {
        self.drop_td(td);
    }

    /// What the gateway answered to the request in progress, sent to `td`:
    /// the request itself, or its key fetch but for a 2xx ([`Next::Verify`]).
    /// An answer for a TD other than the request's, or with no request in
    /// progress, is a [`Next::Fail`] that changes nothing. Then:
    /// - `Ok`: [`Next::Done`] if the request was sealed to `td` by the last
    ///   [`Next::Use`] and no answer was reported since, whatever `now` is:
    ///   the key was live when the request was sealed. Otherwise a Fail that
    ///   changes nothing.
    /// - `RateLimited`, `TdStarting`: [`Next::Wait`] on `td`, the retry
    ///   unspent. A wait outside 1 to 3600 s, which only a hand-built answer
    ///   carries, is a Fail that changes nothing. The request fails instead
    ///   if this answers its second send, if it has had its
    ///   [`Limits::max_waits`], or if `now` plus the wait reaches its
    ///   deadline.
    /// - `TdDraining`: `td` is dropped and the request goes to another TD
    ///   drawn with `draw`, once; a second one fails, and so does one that
    ///   answers the request's second send.
    /// - `TdUnknown`: `td` is dropped and the request fails.
    /// - `Error`: the request fails, `td` is kept.
    pub fn answered(&mut self, td: &str, answer: GatewayAnswer, now: u64, draw: u64) -> Next {
        let Some(r) = self.request.as_mut() else {
            return Next::Fail(format!(
                "fleet: an answer for td {td:?}, but no request is in progress: \
                 nothing changed"
            ));
        };
        match r.td.as_deref() {
            Some(current) if current == td => {}
            Some(current) => {
                return Next::Fail(format!(
                    "fleet: an answer for td {td:?}, but the request is on td {current:?}: \
                     nothing changed"
                ))
            }
            None => {
                return Next::Fail(format!(
                    "fleet: an answer for td {td:?}, but the request has no TD yet: \
                     nothing changed"
                ))
            }
        }
        // A 409, 429 or `td_starting` to the request's last send fails it.
        let last_send = r.in_flight && r.sends >= MAX_SENDS;
        let sent_twice = |what: &str| {
            format!(
                "fleet: td {td:?} answered {what} to the request's second send: a request \
                 is sent at most twice, it fails"
            )
        };
        match answer {
            GatewayAnswer::Ok => {
                if !r.in_flight {
                    return Next::Fail(format!(
                        "fleet: td {td:?} answered a 2xx, but the request was not sealed \
                         to it since its last answer: not done, nothing changed"
                    ));
                }
                self.end();
                Next::Done
            }
            GatewayAnswer::RateLimited { retry_after_s }
            | GatewayAnswer::TdStarting { retry_after_s } => {
                if !wait_in_range(retry_after_s) {
                    return Next::Fail(format!(
                        "fleet: a wait of {retry_after_s} s for td {td:?} is not 1 to \
                         {MAX_RETRY_AFTER_SECS}: nothing changed"
                    ));
                }
                if last_send {
                    let what = if matches!(answer, GatewayAnswer::RateLimited { .. }) {
                        "429 rate_limited"
                    } else {
                        "503 td_starting"
                    };
                    return self.fail(sent_twice(what));
                }
                let (waits, deadline) = (r.waits, r.deadline);
                if waits >= r.max_waits {
                    return self.fail(format!(
                        "fleet: td {td:?} asks for a wait again, after {waits} waits, \
                         the request's most: it fails"
                    ));
                }
                if now.saturating_add(retry_after_s) >= deadline {
                    return self.fail(format!(
                        "fleet: td {td:?} asks for a wait of {retry_after_s} s at {now}, \
                         which would reach the request's deadline, {deadline} (unix): \
                         it fails at once"
                    ));
                }
                r.waits += 1;
                r.in_flight = false;
                Next::Wait {
                    td: td.to_owned(),
                    secs: retry_after_s,
                }
            }
            GatewayAnswer::TdUnknown => {
                self.drop_td(td);
                self.fail(format!(
                    "fleet: the gateway does not know td {td:?} (404 td_unknown): dropped, not retried"
                ))
            }
            GatewayAnswer::TdDraining => {
                self.drop_td(td);
                let spent = format!(
                    "fleet: td {td:?} is draining (409) and the request's one retry is spent: \
                     no verified TD takes it"
                );
                match self.move_on(spent) {
                    Ok(()) if last_send => self.fail(sent_twice("409 td_draining")),
                    Ok(()) => self.next(now, draw),
                    Err(fail) => fail,
                }
            }
            GatewayAnswer::Error(e) => self.fail(e),
        }
    }

    /// `td`'s verified key, while live at `now`.
    pub fn key(&self, td: &str, now: u64) -> Option<&K> {
        self.keys.get(td).filter(|k| live(*k, now))
    }

    /// Ready, and not dropped.
    fn in_play(&self, t: &TdEntry) -> bool {
        t.state == TdState::Ready && !self.dropped.contains(&t.id)
    }

    fn selectable(&self, td: &str) -> bool {
        self.directory
            .tds
            .iter()
            .any(|t| t.id == td && self.in_play(t))
    }

    /// `td` as the request's TD: [`Next::Use`], and the request sealed to it
    /// and on its way, if its key is live at `now`; [`Next::Verify`]
    /// otherwise.
    fn name(&mut self, td: String, now: u64) -> Next {
        let live = self.key(&td, now).is_some();
        let Some(r) = self.request.as_mut() else {
            return Next::Fail("fleet: no request is in progress".into());
        };
        r.td = Some(td.clone());
        if live {
            r.sealed = true;
            r.in_flight = true;
            r.sends = r.sends.saturating_add(1);
            Next::Use(td)
        } else {
            Next::Verify(td)
        }
    }

    /// The request leaves its TD for another, to be drawn: the one retry
    /// spent, or the request failed with `spent` if it was.
    fn move_on(&mut self, spent: String) -> Result<(), Next> {
        let Some(r) = self.request.as_mut() else {
            return Err(Next::Fail("fleet: no request is in progress".into()));
        };
        if r.retries >= MAX_RETRIES {
            return Err(self.fail(spent));
        }
        r.retries += 1;
        r.td = None;
        r.sealed = false;
        r.in_flight = false;
        Ok(())
    }

    /// The TD that `draw % total` lands on, walking the TDs in play in
    /// directory order, each weighing `1001 - load`. A load past
    /// [`MAX_LOAD`], only in a directory built by hand, weighs nothing.
    fn draw(&self, draw: u64) -> Option<&str> {
        let weight = |t: &TdEntry| (u64::from(MAX_LOAD) + 1).saturating_sub(u64::from(t.load));
        let candidates = || self.directory.tds.iter().filter(|t| self.in_play(t));
        let total = candidates().map(weight).fold(0, u64::saturating_add);
        if total == 0 {
            return None;
        }
        let mut rest = draw % total;
        for t in candidates() {
            let w = weight(t);
            if rest < w {
                return Some(&t.id);
            }
            rest -= w;
        }
        None
    }

    /// `td` is dropped, its key with it. The request leaves it at once if it
    /// was only drawn; a request sealed to it leaves it at its next step,
    /// spending the retry.
    fn drop_td(&mut self, td: &str) {
        self.keys.remove(td);
        self.dropped.insert(td.to_owned());
        if let Some(r) = self.request.as_mut() {
            if !r.sealed && r.td.as_deref() == Some(td) {
                r.td = None;
            }
        }
    }

    /// The request is over. The keys of TDs no longer listed, kept for it,
    /// go.
    fn end(&mut self) {
        self.request = None;
        let tds = &self.directory.tds;
        self.keys.retain(|id, _| tds.iter().any(|t| t.id == *id));
    }

    fn fail(&mut self, why: String) -> Next {
        self.end();
        Next::Fail(why)
    }
}

/// `directory` lists TDs for `model`, the caller's.
fn same_model(directory: &Directory, model: &str) -> Result<(), String> {
    if directory.model == model {
        Ok(())
    } else {
        Err(format!(
            "fleet: the directory is for model {:?}, the caller asked for {model:?}",
            directory.model
        ))
    }
}

/// Live at `now`: before `expires_at_unix - SESSION_EXPIRY_GUARD_SECS`. A
/// session that ends within the guard of 0 is never live.
fn live<K: VerifiedTd>(key: &K, now: u64) -> bool {
    key.session_expires_at_unix()
        .checked_sub(SESSION_EXPIRY_GUARD_SECS)
        .is_some_and(|last| now < last)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ISSUED: u64 = 1_763_500_000;

    fn body(issued: u64, expires: u64, tds: &str) -> String {
        format!(
            r#"{{"schema":"x0ne-fleet/directory/v1","model":"qwen3-8b","issued_at_unix":{issued},"expires_at_unix":{expires},"tds":[{tds}]}}"#
        )
    }

    fn td(id: &str, state: &str, load: u64) -> String {
        format!(r#"{{"id":"{id}","state":"{state}","load":{load}}}"#)
    }

    fn tds(n: usize) -> String {
        (0..n)
            .map(|i| td(&format!("td-{i}"), "ready", 0))
            .collect::<Vec<_>>()
            .join(",")
    }

    fn two() -> String {
        format!(
            "{},{}",
            td("td-a1", "ready", 0),
            td("td-b2", "draining", 1000)
        )
    }

    #[test]
    fn a_directory_reads() {
        let d = Directory::parse(body(ISSUED, ISSUED + 300, &two()).as_bytes(), ISSUED).unwrap();
        assert_eq!(d.model, "qwen3-8b");
        assert_eq!(d.expires_at_unix, ISSUED + 300);
        assert_eq!(
            d.tds,
            vec![
                TdEntry {
                    id: "td-a1".into(),
                    state: TdState::Ready,
                    load: 0
                },
                TdEntry {
                    id: "td-b2".into(),
                    state: TdState::Draining,
                    load: 1000
                },
            ]
        );
    }

    /// Each limit is the last value accepted: a refusal one past it is in
    /// `directory_refusals`.
    #[test]
    fn the_limits_themselves_are_accepted() {
        let id63 = format!("a{}", "-9".repeat(31));
        assert_eq!(id63.len(), 63);
        let cases = [
            (
                "an id of 63 characters",
                body(ISSUED, ISSUED + 1, &td(&id63, "ready", 0)),
                ISSUED,
            ),
            (
                "an id of one digit",
                body(ISSUED, ISSUED + 1, &td("7", "ready", 0)),
                ISSUED,
            ),
            ("256 tds", body(ISSUED, ISSUED + 1, &tds(MAX_TDS)), ISSUED),
            ("no td", body(ISSUED, ISSUED + 1, ""), ISSUED),
            (
                "one second before expiry",
                body(ISSUED, ISSUED + 300, &two()),
                ISSUED + 299,
            ),
            (
                "a clock behind issued_at_unix",
                body(ISSUED, ISSUED + 300, &two()),
                0,
            ),
        ];
        for (case, b, now) in cases {
            if let Err(e) = Directory::parse(b.as_bytes(), now) {
                panic!("{case}: refused: {e}");
            }
        }
    }

    #[test]
    fn directory_refusals() {
        let ok = two();
        let cases: Vec<(&str, String, u64, &str)> = vec![
            (
                "schema v0",
                body(ISSUED, ISSUED + 300, &ok).replace("directory/v1", "directory/v0"),
                ISSUED,
                "schema",
            ),
            (
                "now at expires_at_unix",
                body(ISSUED, ISSUED + 300, &ok),
                ISSUED + 300,
                "expired",
            ),
            (
                "now past expires_at_unix",
                body(ISSUED, ISSUED + 300, &ok),
                u64::MAX,
                "expired",
            ),
            (
                "a ttl of 301 s",
                body(ISSUED, ISSUED + 301, &ok),
                ISSUED,
                "ttl",
            ),
            (
                "a ttl of 0 s",
                body(ISSUED, ISSUED, &ok),
                ISSUED,
                "not after",
            ),
            (
                "expiry before issue",
                body(ISSUED, ISSUED - 1, &ok),
                0,
                "not after",
            ),
            (
                "expiry before issue, u64 bounds",
                body(u64::MAX, 0, &ok),
                0,
                "not after",
            ),
            (
                "a duplicate id",
                body(
                    ISSUED,
                    ISSUED + 300,
                    &format!("{ok},{}", td("td-a1", "ready", 5)),
                ),
                ISSUED,
                "duplicate td id",
            ),
            (
                "an id in upper case",
                body(ISSUED, ISSUED + 300, &td("TD-1", "ready", 0)),
                ISSUED,
                "td id",
            ),
            (
                "an empty id",
                body(ISSUED, ISSUED + 300, &td("", "ready", 0)),
                ISSUED,
                "td id",
            ),
            (
                "an id of 64 characters",
                body(ISSUED, ISSUED + 300, &td(&"a".repeat(64), "ready", 0)),
                ISSUED,
                "td id",
            ),
            (
                "an id that opens on a dash",
                body(ISSUED, ISSUED + 300, &td("-td", "ready", 0)),
                ISSUED,
                "td id",
            ),
            (
                "an id with a trailing newline",
                body(ISSUED, ISSUED + 300, &td("td-1\\n", "ready", 0)),
                ISSUED,
                "td id",
            ),
            (
                "an id out of ASCII",
                body(ISSUED, ISSUED + 300, &td("td-\u{e9}", "ready", 0)),
                ISSUED,
                "td id",
            ),
            (
                "a load of 1001",
                body(ISSUED, ISSUED + 300, &td("td-1", "ready", 1001)),
                ISSUED,
                "load",
            ),
            (
                "a load past u16",
                body(ISSUED, ISSUED + 300, &td("td-1", "ready", 65_536)),
                ISSUED,
                "load",
            ),
            (
                "an extra quote in the directory",
                body(ISSUED, ISSUED + 300, &ok).replacen('{', r#"{"quote":"AAAA","#, 1),
                ISSUED,
                "unknown field",
            ),
            (
                "an extra quote in a td",
                body(
                    ISSUED,
                    ISSUED + 300,
                    r#"{"id":"td-1","state":"ready","load":0,"quote":"AAAA"}"#,
                ),
                ISSUED,
                "unknown field",
            ),
            (
                "a repeated field",
                body(ISSUED, ISSUED + 300, &ok).replacen(
                    r#""model""#,
                    r#""model":"other","model""#,
                    1,
                ),
                ISSUED,
                "duplicate field",
            ),
            (
                "no issued_at_unix",
                body(ISSUED, ISSUED + 300, &ok)
                    .replace(&format!(r#""issued_at_unix":{ISSUED},"#), ""),
                ISSUED,
                "missing field",
            ),
            (
                "257 tds",
                body(ISSUED, ISSUED + 300, &tds(MAX_TDS + 1)),
                ISSUED,
                "too many",
            ),
            (
                "a stopped td",
                body(ISSUED, ISSUED + 300, &td("td-1", "stopped", 0)),
                ISSUED,
                "state",
            ),
            (
                "a state in upper case",
                body(ISSUED, ISSUED + 300, &td("td-1", "Ready", 0)),
                ISSUED,
                "state",
            ),
        ];
        for (case, b, now, word) in cases {
            match Directory::parse(b.as_bytes(), now) {
                Ok(d) => panic!("{case}: accepted: {d:?}"),
                Err(e) => assert!(e.contains(word), "{case}: {e:?} does not say {word:?}"),
            }
        }
    }

    #[test]
    fn a_directory_is_bounded_in_bytes() {
        let mut at_cap = body(ISSUED, ISSUED + 300, &two()).into_bytes();
        at_cap.resize(MAX_DIRECTORY_BYTES, b' ');
        assert!(Directory::parse(&at_cap, ISSUED).is_ok());
        let mut over = at_cap;
        over.push(b' ');
        let e = Directory::parse(&over, ISSUED).unwrap_err();
        assert!(e.contains("too large"), "{e}");
        // Before parsing: bytes that are not JSON meet the size refusal, not a JSON error.
        let e = Directory::parse(&vec![b'['; MAX_DIRECTORY_BYTES + 1], ISSUED).unwrap_err();
        assert!(e.contains("too large"), "{e}");
    }

    /// What `verify_key` would return, reduced to what the selector reads.
    #[derive(Debug)]
    struct FakeKey {
        model: String,
        expires: u64,
    }

    impl VerifiedTd for FakeKey {
        fn model(&self) -> &str {
            &self.model
        }
        fn session_expires_at_unix(&self) -> u64 {
            self.expires
        }
    }

    /// The directory expires at `ISSUED + 300`; a session lasts longer.
    const SESSION_ENDS: u64 = ISSUED + 3600;

    fn fake(expires: u64) -> FakeKey {
        FakeKey {
            model: "qwen3-8b".into(),
            expires,
        }
    }

    /// The model the caller asks for, the one `body` and `fake` name.
    const MODEL: &str = "qwen3-8b";

    /// A parsed directory for `model`, issued at `issued`, valid 300 s.
    fn listed_as(model: &str, issued: u64, entries: &[(&str, &str, u64)]) -> Directory {
        let list = entries
            .iter()
            .map(|(id, state, load)| td(id, state, *load))
            .collect::<Vec<_>>()
            .join(",");
        let b = body(issued, issued + 300, &list).replace(MODEL, model);
        Directory::parse(b.as_bytes(), issued).unwrap()
    }

    /// A parsed directory of `(id, state, load)`, valid until `ISSUED + 300`.
    fn listed(entries: &[(&str, &str, u64)]) -> Directory {
        listed_as(MODEL, ISSUED, entries)
    }

    fn selector(entries: &[(&str, &str, u64)]) -> Selector<FakeKey> {
        Selector::new(listed(entries), MODEL).unwrap()
    }

    fn verify(id: &str) -> Next {
        Next::Verify(id.into())
    }

    fn use_(id: &str) -> Next {
        Next::Use(id.into())
    }

    fn report(id: &str) -> Next {
        Next::Report(id.into())
    }

    /// The TDs that new requests draw at `now`, one request per draw, each
    /// verified if need be, used, and done before the next.
    fn drawn_at(
        s: &mut Selector<FakeKey>,
        now: u64,
        draws: std::ops::Range<u64>,
    ) -> BTreeSet<String> {
        let mut ids = BTreeSet::new();
        for draw in draws {
            let id = match s.next(now, draw) {
                Next::Use(id) => id,
                Next::Verify(id) => {
                    s.verified(&id, fake(SESSION_ENDS), now).unwrap();
                    assert_eq!(s.next(now, draw), use_(&id), "draw {draw}");
                    id
                }
                other => panic!("draw {draw}: {other:?}"),
            };
            assert_eq!(s.answered(&id, GatewayAnswer::Ok, now, 0), Next::Done);
            ids.insert(id);
        }
        ids
    }

    fn drawn(s: &mut Selector<FakeKey>, draws: std::ops::Range<u64>) -> BTreeSet<String> {
        drawn_at(s, ISSUED, draws)
    }

    fn ids(list: &[&str]) -> BTreeSet<String> {
        list.iter().map(|id| (*id).to_string()).collect()
    }

    fn fails_with(n: &Next, word: &str) {
        match n {
            Next::Fail(e) => assert!(e.contains(word), "{e:?} does not say {word:?}"),
            other => panic!("{other:?}, expected a Fail saying {word:?}"),
        }
    }

    #[test]
    fn the_draw_is_weighted_by_load() {
        // Weights 1001 and 1, total 1002. A draining TD weighs nothing, even
        // listed first with load 0.
        for entries in [
            &[("td-a", "ready", 0), ("td-b", "ready", 1000)][..],
            &[
                ("td-d", "draining", 0),
                ("td-a", "ready", 0),
                ("td-b", "ready", 1000),
            ][..],
        ] {
            for draw in 0..=1000 {
                assert_eq!(
                    selector(entries).next(ISSUED, draw),
                    verify("td-a"),
                    "{draw}"
                );
            }
            assert_eq!(selector(entries).next(ISSUED, 1001), verify("td-b"));
            assert_eq!(selector(entries).next(ISSUED, 1002), verify("td-a"));
            assert_eq!(selector(entries).next(ISSUED, 2003), verify("td-b"));
            // u64::MAX % 1002 == 549.
            assert_eq!(selector(entries).next(ISSUED, u64::MAX), verify("td-a"));
        }
        // Equal loads split evenly, in directory order.
        let even = [("td-a", "ready", 500), ("td-b", "ready", 500)];
        assert_eq!(selector(&even).next(ISSUED, 500), verify("td-a"));
        assert_eq!(selector(&even).next(ISSUED, 501), verify("td-b"));
    }

    /// `Directory`'s fields are public: one built by hand, with loads past
    /// `MAX_LOAD`, never makes the draw panic, and such a TD is never drawn.
    #[test]
    fn a_directory_built_by_hand_cannot_make_the_draw_panic() {
        let entry = |id: &str, load| TdEntry {
            id: id.into(),
            state: TdState::Ready,
            load,
        };
        let d = Directory {
            model: "qwen3-8b".into(),
            expires_at_unix: ISSUED + 300,
            tds: vec![
                entry("td-x", 1001),
                entry("td-a", 0),
                entry("td-y", u16::MAX),
            ],
        };
        let mut s: Selector<FakeKey> = Selector::new(d, MODEL).unwrap();
        assert_eq!(drawn(&mut s, 0..3000), BTreeSet::from(["td-a".to_string()]));
    }

    #[test]
    fn a_td_serving_another_model_is_refused() {
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
        assert_eq!(s.next(ISSUED, 0), verify("td-a"));
        let other = FakeKey {
            model: "llama3-70b".into(),
            expires: SESSION_ENDS,
        };
        let e = s.verified("td-a", other, ISSUED).unwrap_err();
        assert!(e.contains("model"), "{e}");
        assert!(s.key("td-a", ISSUED).is_none());
        // The same request goes on with another TD, and td-a never comes back,
        // not even verified again with the right model.
        assert_eq!(s.next(ISSUED, 0), verify("td-b"));
        assert!(s.verified("td-a", fake(SESSION_ENDS), ISSUED).is_err());
        s.verified("td-b", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-b"));
        assert_eq!(s.answered("td-b", GatewayAnswer::Ok, ISSUED, 0), Next::Done);
        assert_eq!(drawn(&mut s, 0..2002), BTreeSet::from(["td-b".to_string()]));
    }

    #[test]
    fn an_expired_session_is_verified_again() {
        let mut s = selector(&[("td-a", "ready", 0)]);
        assert_eq!(s.next(ISSUED, 0), verify("td-a"));
        let ends = ISSUED + 200;
        let last = ends - SESSION_EXPIRY_GUARD_SECS;
        s.verified("td-a", fake(ends), ISSUED).unwrap();
        assert!(s.key("td-a", last - 1).is_some());
        assert_eq!(s.next(last - 1, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::Ok, last - 1, 0),
            Next::Done
        );
        assert!(s.key("td-a", last).is_none());
        assert_eq!(s.next(last, 0), verify("td-a"));
        // A new session of the same TD is used again.
        s.verified("td-a", fake(SESSION_ENDS), last).unwrap();
        assert_eq!(s.next(last, 0), use_("td-a"));
    }

    /// A key already within the guard, or whose end is below it, is refused
    /// as `verify_key` refuses it, without an underflow.
    #[test]
    fn a_session_that_ends_now_is_refused() {
        for ends in [
            ISSUED + SESSION_EXPIRY_GUARD_SECS,
            SESSION_EXPIRY_GUARD_SECS - 1,
            0,
        ] {
            let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
            let e = s.verified("td-a", fake(ends), ISSUED).unwrap_err();
            assert!(e.contains("session"), "{ends}: {e}");
            assert!(s.key("td-a", ISSUED).is_none());
            assert_eq!(s.next(ISSUED, 0), verify("td-b"), "{ends}");
        }
        let mut s = selector(&[("td-a", "ready", 0)]);
        s.verified(
            "td-a",
            fake(u64::MAX),
            u64::MAX - SESSION_EXPIRY_GUARD_SECS - 1,
        )
        .unwrap();
        assert!(s
            .key("td-a", u64::MAX - SESSION_EXPIRY_GUARD_SECS)
            .is_none());
        assert!(s.key("td-a", u64::MAX).is_none());
    }

    #[test]
    fn only_a_listed_td_is_verified() {
        let mut s = selector(&[("td-a", "ready", 0)]);
        let e = s.verified("td-z", fake(SESSION_ENDS), ISSUED).unwrap_err();
        assert!(e.contains("not in the directory"), "{e}");
        assert!(s.key("td-z", ISSUED).is_none());
    }

    #[test]
    fn draining_retries_once_on_another_verified_td() {
        // The other TD is verified already: the retry uses it.
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        s.verified("td-b", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::TdDraining, ISSUED, 0),
            use_("td-b")
        );
        assert!(s.key("td-a", ISSUED).is_none());
        fails_with(
            &s.answered("td-b", GatewayAnswer::TdDraining, ISSUED, 0),
            "no verified TD",
        );
        fails_with(&s.next(ISSUED, 0), "no verified TD");

        // It is not: the retry verifies it first.
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::TdDraining, ISSUED, 0),
            verify("td-b")
        );
        s.verified("td-b", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-b"));
        fails_with(
            &s.answered("td-b", GatewayAnswer::TdDraining, ISSUED, 0),
            "no verified TD",
        );

        // Its key is past the guard: verified again, never used as it is.
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        s.verified("td-b", fake(ISSUED + 100), ISSUED).unwrap();
        let now = ISSUED + 100 - SESSION_EXPIRY_GUARD_SECS;
        assert_eq!(s.next(now, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::TdDraining, now, 0),
            verify("td-b")
        );

        // One retry at most, even with a third TD left; the next request
        // draws again, from what is left.
        let mut s = selector(&[
            ("td-a", "ready", 0),
            ("td-b", "ready", 0),
            ("td-c", "ready", 0),
        ]);
        assert_eq!(s.next(ISSUED, 0), verify("td-a"));
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::TdDraining, ISSUED, 0),
            verify("td-b")
        );
        s.verified("td-b", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-b"));
        fails_with(
            &s.answered("td-b", GatewayAnswer::TdDraining, ISSUED, 0),
            "no verified TD",
        );
        assert_eq!(s.next(ISSUED, 0), verify("td-c"));
    }

    /// A TD refused at verification during the retry does not spend it: the
    /// request was never sent there.
    #[test]
    fn a_refusal_during_the_retry_draws_again() {
        let mut s = selector(&[
            ("td-a", "ready", 0),
            ("td-b", "ready", 0),
            ("td-c", "ready", 0),
        ]);
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::TdDraining, ISSUED, 0),
            verify("td-b")
        );
        s.refused("td-b");
        assert_eq!(s.next(ISSUED, 0), verify("td-c"));
        s.verified("td-c", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-c"));
        fails_with(
            &s.answered("td-c", GatewayAnswer::TdDraining, ISSUED, 0),
            "no verified TD",
        );
    }

    #[test]
    fn unknown_is_dropped_and_never_retried() {
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        fails_with(
            &s.answered("td-a", GatewayAnswer::TdUnknown, ISSUED, 0),
            "td_unknown",
        );
        assert!(s.key("td-a", ISSUED).is_none());
        assert!(s.verified("td-a", fake(SESSION_ENDS), ISSUED).is_err());
        assert_eq!(drawn(&mut s, 0..2002), BTreeSet::from(["td-b".to_string()]));
    }

    #[test]
    fn rate_limited_waits_on_the_same_td() {
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
        // On the key itself, before any verification: the same TD, still
        // to verify, whatever the draw.
        assert_eq!(s.next(ISSUED, 0), verify("td-a"));
        let limited = GatewayAnswer::RateLimited { retry_after_s: 30 };
        assert_eq!(
            s.answered("td-a", limited.clone(), ISSUED, 1001),
            Next::Wait {
                td: "td-a".into(),
                secs: 30
            }
        );
        assert_eq!(s.next(ISSUED + 30, 1001), verify("td-a"));
        s.verified("td-a", fake(SESSION_ENDS), ISSUED + 30).unwrap();
        // On the request: the same TD, and the retry is not spent (a second
        // 429 on the request: `a_sent_request_goes_out_again_once_at_most`).
        assert_eq!(s.next(ISSUED + 30, 1001), use_("td-a"));
        assert_eq!(
            s.answered("td-a", limited.clone(), ISSUED + 30, 1001),
            Next::Wait {
                td: "td-a".into(),
                secs: 30
            }
        );
        assert_eq!(
            s.answered("td-a", GatewayAnswer::TdDraining, ISSUED + 60, 1001),
            verify("td-b")
        );
        // A wait longer than the directory lives comes back to the same TD,
        // within a deadline of the caller's longer than that wait.
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]).with_limits(Limits {
            request_secs: 7200,
            ..Limits::default()
        });
        assert_eq!(s.next(ISSUED, 0), verify("td-a"));
        let longest = GatewayAnswer::RateLimited {
            retry_after_s: 3600,
        };
        assert_eq!(
            s.answered("td-a", longest, ISSUED, 0),
            Next::Wait {
                td: "td-a".into(),
                secs: 3600
            }
        );
        assert_eq!(s.next(ISSUED + 3600, 1001), verify("td-a"));
        // The TD stays selectable after a 429.
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
        assert_eq!(s.next(ISSUED, 0), verify("td-a"));
        s.answered("td-a", limited, ISSUED, 0);
        assert_eq!(
            drawn(&mut s, 0..2002),
            BTreeSet::from(["td-a".to_string(), "td-b".to_string()])
        );
    }

    #[test]
    fn the_gateway_answers_are_read_exactly() {
        let cases: Vec<(u16, &str, GatewayAnswer)> = vec![
            (200, "anything", GatewayAnswer::Ok),
            (204, "", GatewayAnswer::Ok),
            (
                409,
                r#"{"error":"td_draining","td":"td-a"}"#,
                GatewayAnswer::TdDraining,
            ),
            (
                404,
                r#"{"error":"td_unknown","td":"td-a"}"#,
                GatewayAnswer::TdUnknown,
            ),
            (
                429,
                r#"{"error":"rate_limited","retry_after_s":1}"#,
                GatewayAnswer::RateLimited { retry_after_s: 1 },
            ),
            (
                429,
                r#" {"retry_after_s":3600,"error":"rate_limited"} "#,
                GatewayAnswer::RateLimited {
                    retry_after_s: 3600,
                },
            ),
            (
                503,
                r#"{"error":"td_starting","td":"td-a","retry_after_s":1}"#,
                GatewayAnswer::TdStarting { retry_after_s: 1 },
            ),
            (
                503,
                r#" {"retry_after_s":3600,"td":"td-a","error":"td_starting"} "#,
                GatewayAnswer::TdStarting {
                    retry_after_s: 3600,
                },
            ),
        ];
        for (status, b, want) in cases {
            assert_eq!(classify("td-a", status, b.as_bytes()), want, "{status} {b}");
        }
    }

    #[test]
    fn answers_that_lie_are_plain_errors() {
        let cases: Vec<(&str, u16, &str)> = vec![
            (
                "a 409 naming another id",
                409,
                r#"{"error":"td_draining","td":"td-b"}"#,
            ),
            (
                "a 404 naming another id",
                404,
                r#"{"error":"td_unknown","td":"td-b"}"#,
            ),
            ("a 409 that does not parse", 409, "td_draining"),
            ("a 409 without its td", 409, r#"{"error":"td_draining"}"#),
            ("a 409 with an empty body", 409, ""),
            (
                "a 409 with an extra field",
                409,
                r#"{"error":"td_draining","td":"td-a","load":0}"#,
            ),
            (
                "a 409 naming td twice",
                409,
                r#"{"error":"td_draining","td":"td-b","td":"td-a"}"#,
            ),
            (
                "a 409 saying td_unknown",
                409,
                r#"{"error":"td_unknown","td":"td-a"}"#,
            ),
            (
                "a 404 saying td_draining",
                404,
                r#"{"error":"td_draining","td":"td-a"}"#,
            ),
            (
                "a 409 in upper case",
                409,
                r#"{"error":"TD_DRAINING","td":"td-a"}"#,
            ),
            (
                "a 404 of the TD itself",
                404,
                r#"{"error":{"message":"not found"}}"#,
            ),
            (
                "a 429 of 0 s",
                429,
                r#"{"error":"rate_limited","retry_after_s":0}"#,
            ),
            (
                "a 429 of 3601 s",
                429,
                r#"{"error":"rate_limited","retry_after_s":3601}"#,
            ),
            (
                "a 429 without retry_after_s",
                429,
                r#"{"error":"rate_limited"}"#,
            ),
            (
                "a 429 of -1 s",
                429,
                r#"{"error":"rate_limited","retry_after_s":-1}"#,
            ),
            (
                "a 429 of 1.5 s",
                429,
                r#"{"error":"rate_limited","retry_after_s":1.5}"#,
            ),
            (
                "a 429 of \"30\" s",
                429,
                r#"{"error":"rate_limited","retry_after_s":"30"}"#,
            ),
            (
                "a 429 with a td",
                429,
                r#"{"error":"rate_limited","retry_after_s":5,"td":"td-a"}"#,
            ),
            (
                "a 503 saying td_draining",
                503,
                r#"{"error":"td_draining","td":"td-a"}"#,
            ),
            (
                "a 503 td_starting naming another id",
                503,
                r#"{"error":"td_starting","td":"td-b","retry_after_s":5}"#,
            ),
            (
                "a 503 td_starting of 0 s",
                503,
                r#"{"error":"td_starting","td":"td-a","retry_after_s":0}"#,
            ),
            (
                "a 503 td_starting of 3601 s",
                503,
                r#"{"error":"td_starting","td":"td-a","retry_after_s":3601}"#,
            ),
            (
                "a 503 td_starting with an extra field",
                503,
                r#"{"error":"td_starting","td":"td-a","retry_after_s":5,"load":0}"#,
            ),
            (
                "a 503 td_starting without its td",
                503,
                r#"{"error":"td_starting","retry_after_s":5}"#,
            ),
            (
                "a 503 td_starting without retry_after_s",
                503,
                r#"{"error":"td_starting","td":"td-a"}"#,
            ),
            (
                "a 503 td_starting of -1 s",
                503,
                r#"{"error":"td_starting","td":"td-a","retry_after_s":-1}"#,
            ),
            (
                "a 503 td_starting nested",
                503,
                r#"{"error":{"error":"td_starting","td":"td-a","retry_after_s":5}}"#,
            ),
            (
                "a 503 saying rate_limited",
                503,
                r#"{"error":"rate_limited","retry_after_s":5}"#,
            ),
            (
                "a 429 saying td_starting",
                429,
                r#"{"error":"td_starting","td":"td-a","retry_after_s":5}"#,
            ),
            ("a 503 of the TD itself, busy", 503, r#"{"error":"busy"}"#),
            ("a 500", 500, ""),
            ("a 302", 302, ""),
        ];
        for (case, status, b) in cases {
            let answer = classify("td-a", status, b.as_bytes());
            assert!(
                matches!(answer, GatewayAnswer::Error(_)),
                "{case}: {answer:?}"
            );
            // answered gives Fail: no retry, and the TD is not dropped either.
            let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
            s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
            s.verified("td-b", fake(SESSION_ENDS), ISSUED).unwrap();
            assert_eq!(s.next(ISSUED, 0), use_("td-a"), "{case}");
            assert!(
                matches!(s.answered("td-a", answer, ISSUED, 1001), Next::Fail(_)),
                "{case}"
            );
            assert!(s.key("td-a", ISSUED).is_some(), "{case}");
            assert_eq!(s.next(ISSUED, 0), use_("td-a"), "{case}");
        }
    }

    #[test]
    fn nothing_ready_fails() {
        fails_with(&selector(&[]).next(ISSUED, 0), "no verified TD");
        let draining = [("td-a", "draining", 0), ("td-b", "draining", 0)];
        fails_with(&selector(&draining).next(ISSUED, 0), "no verified TD");
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "draining", 0)]);
        assert_eq!(s.next(ISSUED, 0), verify("td-a"));
        s.refused("td-a");
        fails_with(&s.next(ISSUED, 0), "no verified TD");
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 1000)]);
        s.refused("td-a");
        s.refused("td-b");
        fails_with(&s.next(ISSUED, 0), "no verified TD");
    }

    /// The gateway writes the directory's model: the caller's own decides.
    #[test]
    fn a_directory_for_another_model_is_refused() {
        let other = listed_as("llama3-70b", ISSUED, &[("td-a", "ready", 0)]);
        match Selector::<FakeKey>::new(other, MODEL) {
            Ok(s) => panic!("accepted: {s:?}"),
            Err(e) => assert!(e.contains("model"), "{e}"),
        }
        let mut s = selector(&[("td-a", "ready", 0)]);
        let llama = FakeKey {
            model: "llama3-70b".into(),
            expires: SESSION_ENDS,
        };
        let e = s.verified("td-a", llama, ISSUED).unwrap_err();
        assert!(e.contains("model"), "{e}");
    }

    #[test]
    fn done_only_for_the_td_the_request_was_sealed_to() {
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
        fails_with(
            &s.answered("td-a", GatewayAnswer::Ok, ISSUED, 0),
            "no request",
        );
        // The request's TD, not verified yet: a 2xx is not done, and
        // nothing changes.
        assert_eq!(s.next(ISSUED, 0), verify("td-a"));
        fails_with(
            &s.answered("td-a", GatewayAnswer::Ok, ISSUED, 0),
            "not sealed",
        );
        assert_eq!(s.next(ISSUED, 1001), verify("td-a"));
        // Verified and sealed to: done, at any `now` of the answer, past the
        // guard included (`a_2xx_is_judged_at_sealing_time`).
        let ends = ISSUED + 200;
        let last = ends - SESSION_EXPIRY_GUARD_SECS;
        s.verified("td-a", fake(ends), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 1001), use_("td-a"));
        assert_eq!(s.answered("td-a", GatewayAnswer::Ok, last, 0), Next::Done);
        // Done ends the request.
        fails_with(
            &s.answered("td-a", GatewayAnswer::Ok, ISSUED, 0),
            "no request",
        );
    }

    /// The 2xx of the retried TD's key fetch goes to `verify_key`, then
    /// `verified`. Handed to `answered` by mistake, it neither ends the
    /// request nor gives the retry back.
    #[test]
    fn the_retry_survives_the_key_fetch_of_the_retried_td() {
        let mut s = selector(&[
            ("td-a", "ready", 0),
            ("td-b", "ready", 0),
            ("td-c", "ready", 0),
        ]);
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::TdDraining, ISSUED, 0),
            verify("td-b")
        );
        fails_with(
            &s.answered("td-b", GatewayAnswer::Ok, ISSUED, 0),
            "not sealed",
        );
        assert_eq!(s.next(ISSUED, 0), verify("td-b"));
        s.verified("td-b", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-b"));
        fails_with(
            &s.answered("td-b", GatewayAnswer::TdDraining, ISSUED, 0),
            "no verified TD",
        );
    }

    #[test]
    fn an_answer_for_another_td_changes_nothing() {
        let answers = [
            GatewayAnswer::Ok,
            GatewayAnswer::TdDraining,
            GatewayAnswer::TdUnknown,
            GatewayAnswer::RateLimited { retry_after_s: 30 },
            GatewayAnswer::TdStarting { retry_after_s: 30 },
            GatewayAnswer::Error("gateway: HTTP 500".into()),
        ];
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        s.verified("td-b", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        for answer in &answers {
            fails_with(
                &s.answered("td-b", answer.clone(), ISSUED, 1001),
                "the request is on td",
            );
            assert!(s.key("td-b", ISSUED).is_some(), "{answer:?}");
            // Still on its way to td-a: not sent again.
            assert_eq!(s.next(ISSUED, 1001), report("td-a"));
        }
        // The retry is unspent, and td-b is still there to take it.
        assert_eq!(
            s.answered("td-a", GatewayAnswer::TdDraining, ISSUED, 1001),
            use_("td-b")
        );
        assert_eq!(s.answered("td-b", GatewayAnswer::Ok, ISSUED, 0), Next::Done);
        // No request in progress: the same.
        for answer in &answers {
            fails_with(&s.answered("td-b", answer.clone(), ISSUED, 0), "no request");
            assert!(s.key("td-b", ISSUED).is_some(), "{answer:?}");
        }
        assert_eq!(drawn(&mut s, 0..1001), ids(&["td-b"]));
    }

    /// `RateLimited` and `TdStarting` are public: one built by hand with a
    /// wait out of range is refused again, and changes nothing.
    #[test]
    fn a_wait_out_of_range_is_refused_again() {
        for secs in [0, 3601, u64::MAX] {
            for answer in [
                GatewayAnswer::RateLimited {
                    retry_after_s: secs,
                },
                GatewayAnswer::TdStarting {
                    retry_after_s: secs,
                },
            ] {
                let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
                s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
                s.verified("td-b", fake(SESSION_ENDS), ISSUED).unwrap();
                assert_eq!(s.next(ISSUED, 0), use_("td-a"));
                fails_with(&s.answered("td-a", answer.clone(), ISSUED, 0), "1 to 3600");
                assert_eq!(s.next(ISSUED, 1001), report("td-a"));
                assert_eq!(
                    s.answered("td-a", GatewayAnswer::TdDraining, ISSUED, 1001),
                    use_("td-b"),
                    "{answer:?}"
                );
            }
        }
    }

    #[test]
    fn td_starting_waits_on_the_same_td() {
        let starting = classify(
            "td-a",
            503,
            br#"{"error":"td_starting","td":"td-a","retry_after_s":20}"#,
        );
        assert_eq!(starting, GatewayAnswer::TdStarting { retry_after_s: 20 });
        let wait = Next::Wait {
            td: "td-a".into(),
            secs: 20,
        };
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
        // On the key fetch: the same TD, still to verify, whatever the draw.
        assert_eq!(s.next(ISSUED, 0), verify("td-a"));
        assert_eq!(s.answered("td-a", starting.clone(), ISSUED, 1001), wait);
        assert_eq!(s.next(ISSUED + 20, 1001), verify("td-a"));
        s.verified("td-a", fake(SESSION_ENDS), ISSUED + 20).unwrap();
        // On the request: the same TD, the retry unspent.
        assert_eq!(s.next(ISSUED + 20, 1001), use_("td-a"));
        assert_eq!(
            s.answered("td-a", starting.clone(), ISSUED + 20, 1001),
            wait
        );
        assert_eq!(
            s.answered("td-a", GatewayAnswer::TdDraining, ISSUED + 40, 1001),
            verify("td-b")
        );
    }

    /// Nothing is drawn from an expired directory, the retry's draw
    /// included; the request's TD is kept across a wait past it.
    #[test]
    fn no_td_is_drawn_from_an_expired_directory() {
        let expires = ISSUED + 300;
        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        s.verified("td-b", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(expires - 1, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::Ok, expires - 1, 0),
            Next::Done
        );
        fails_with(&s.next(expires, 0), "directory expired");
        fails_with(&s.next(u64::MAX, 0), "directory expired");

        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]);
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        s.verified("td-b", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(expires - 1, 0), use_("td-a"));
        fails_with(
            &s.answered("td-a", GatewayAnswer::TdDraining, expires, 0),
            "directory expired",
        );

        let mut s = selector(&[("td-a", "ready", 0), ("td-b", "ready", 0)]).with_limits(Limits {
            request_secs: 7200,
            ..Limits::default()
        });
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(expires - 1, 0), use_("td-a"));
        let longest = GatewayAnswer::RateLimited {
            retry_after_s: 3600,
        };
        assert_eq!(
            s.answered("td-a", longest, expires - 1, 0),
            Next::Wait {
                td: "td-a".into(),
                secs: 3600
            }
        );
        let after = expires - 1 + 3600;
        assert_eq!(s.next(after, 1001), verify("td-a"));
        s.verified("td-a", fake(after + 3600), after).unwrap();
        assert_eq!(s.next(after, 1001), use_("td-a"));
        assert_eq!(s.answered("td-a", GatewayAnswer::Ok, after, 0), Next::Done);
        fails_with(&s.next(after, 0), "directory expired");
    }

    #[test]
    fn refresh_keeps_the_keys_of_the_tds_still_listed() {
        let mut s = selector(&[
            ("td-a", "ready", 0),
            ("td-b", "ready", 0),
            ("td-c", "ready", 0),
        ]);
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        s.verified("td-b", fake(SESSION_ENDS), ISSUED).unwrap();
        s.refused("td-c");
        let later = ISSUED + 290;
        let next_list = [
            ("td-a", "ready", 0),
            ("td-c", "ready", 0),
            ("td-d", "ready", 0),
        ];
        s.refresh(listed_as(MODEL, later, &next_list)).unwrap();
        // Past the first directory's end, the new one draws. td-a keeps its
        // key; td-b, no longer listed, lost it; td-c stays refused.
        let now = ISSUED + 400;
        assert!(s.key("td-a", now).is_some());
        assert!(s.key("td-b", now).is_none());
        assert_eq!(s.next(now, 0), use_("td-a"));
        assert_eq!(s.answered("td-a", GatewayAnswer::Ok, now, 0), Next::Done);
        assert_eq!(drawn_at(&mut s, now, 0..2002), ids(&["td-a", "td-d"]));
        // A directory for another model is refused, and nothing changes.
        let e = s
            .refresh(listed_as("llama3-70b", later, &[("td-e", "ready", 0)]))
            .unwrap_err();
        assert!(e.contains("model"), "{e}");
        assert!(s.key("td-a", now).is_some());
        assert_eq!(drawn_at(&mut s, now, 0..2002), ids(&["td-a", "td-d"]));
    }

    fn limited(secs: u64) -> GatewayAnswer {
        GatewayAnswer::RateLimited {
            retry_after_s: secs,
        }
    }

    fn wait(id: &str, secs: u64) -> Next {
        Next::Wait {
            td: id.into(),
            secs,
        }
    }

    /// A selector over `entries`, every TD verified at `ISSUED`, its session
    /// ending at `SESSION_ENDS`.
    fn all_verified(entries: &[(&str, &str, u64)]) -> Selector<FakeKey> {
        let mut s = selector(entries);
        for (id, _, _) in entries {
            s.verified(id, fake(SESSION_ENDS), ISSUED).unwrap();
        }
        s
    }

    const AB: [(&str, &str, u64); 2] = [("td-a", "ready", 0), ("td-b", "ready", 0)];
    const ABC: [(&str, &str, u64); 3] = [
        ("td-a", "ready", 0),
        ("td-b", "ready", 0),
        ("td-c", "ready", 0),
    ];

    /// A 2xx is judged against the session as it stood when the request was
    /// sealed, not at the answer's `now`: a request whose answer comes back
    /// past the session's guard ran on that TD, and is done, never sent
    /// again.
    #[test]
    fn a_2xx_is_judged_at_sealing_time() {
        let ends = ISSUED + 200;
        let last = ends - SESSION_EXPIRY_GUARD_SECS;
        let mut s = selector(&AB);
        s.verified("td-a", fake(ends), ISSUED).unwrap();
        assert_eq!(s.next(last - 1, 0), use_("td-a"));
        assert!(s.key("td-a", last).is_none());
        assert_eq!(
            s.answered("td-a", GatewayAnswer::Ok, u64::MAX, 0),
            Next::Done
        );
        // The next request verifies td-a again.
        assert_eq!(s.next(last, 0), verify("td-a"));
    }

    /// A request sealed to a TD stays on it. A refresh does not move it,
    /// whatever the new directory says of that TD; its 2xx ends it even
    /// once that TD is no longer listed; and only the gateway's own 409
    /// takes it elsewhere, spending the retry.
    #[test]
    fn a_refresh_never_moves_a_sealed_request() {
        // In flight, then td-a leaves the directory: its 2xx is the answer.
        let mut s = all_verified(&AB);
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        s.refresh(listed_as(MODEL, ISSUED + 10, &[("td-b", "ready", 0)]))
            .unwrap();
        assert!(s.key("td-a", ISSUED + 10).is_none());
        assert_eq!(
            s.answered("td-a", GatewayAnswer::Ok, ISSUED + 10, 0),
            Next::Done
        );

        // In flight, then td-a listed draining: still td-a, the retry
        // unspent until the gateway's 409.
        let drained = [
            ("td-a", "draining", 0),
            ("td-b", "ready", 0),
            ("td-c", "ready", 0),
        ];
        let mut s = all_verified(&ABC);
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        s.refresh(listed_as(MODEL, ISSUED + 5, &drained)).unwrap();
        assert_eq!(s.next(ISSUED + 5, 0), report("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::TdDraining, ISSUED + 5, 0),
            use_("td-b")
        );
        fails_with(
            &s.answered("td-b", GatewayAnswer::TdDraining, ISSUED + 5, 0),
            "retry is spent",
        );

        // Waiting on td-a after a 429, then td-a listed draining: still
        // td-a, and its 2xx is the answer.
        let mut s = all_verified(&ABC);
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(s.answered("td-a", limited(5), ISSUED, 0), wait("td-a", 5));
        s.refresh(listed_as(MODEL, ISSUED + 5, &drained)).unwrap();
        assert_eq!(s.next(ISSUED + 5, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::Ok, ISSUED + 5, 0),
            Next::Done
        );

        // Waiting on td-a, then td-a no longer listed: still td-a. Its key
        // went with the listing, so it is verified again, and that key is
        // taken though td-a is not listed.
        let mut s = all_verified(&AB);
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(s.answered("td-a", limited(5), ISSUED, 0), wait("td-a", 5));
        s.refresh(listed_as(MODEL, ISSUED + 5, &[("td-b", "ready", 0)]))
            .unwrap();
        assert_eq!(s.next(ISSUED + 5, 1001), verify("td-a"));
        s.verified("td-a", fake(SESSION_ENDS), ISSUED + 5).unwrap();
        assert_eq!(s.next(ISSUED + 5, 1001), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::Ok, ISSUED + 5, 0),
            Next::Done
        );
        // The request over, td-a is neither kept nor verified again.
        assert!(s.key("td-a", ISSUED + 5).is_none());
        assert!(s.verified("td-a", fake(SESSION_ENDS), ISSUED + 5).is_err());
        assert_eq!(drawn_at(&mut s, ISSUED + 5, 0..2002), ids(&["td-b"]));
    }

    /// Leaving the TD a request was sealed to spends the retry, whatever
    /// makes it leave: here its key, refused when verified again after a
    /// wait. A second TD that drains then fails the request.
    #[test]
    fn leaving_the_sealed_td_spends_the_retry() {
        let ends = ISSUED + 100;
        let last = ends - SESSION_EXPIRY_GUARD_SECS;
        let mut s = all_verified(&ABC);
        s.verified("td-a", fake(ends), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", limited(last - ISSUED), ISSUED, 0),
            wait("td-a", last - ISSUED)
        );
        assert_eq!(s.next(last, 0), verify("td-a"));
        s.refused("td-a");
        assert_eq!(s.next(last, 0), use_("td-b"));
        fails_with(
            &s.answered("td-b", GatewayAnswer::TdDraining, last, 0),
            "retry is spent",
        );
        assert_eq!(s.next(last, 0), use_("td-c"));
    }

    /// A request goes out again only after a gateway answer that proves it
    /// was not forwarded (409, 404, 429, `td_starting`). Before its answer
    /// is reported, `next` names no TD to send to and changes nothing: it
    /// asks for that answer (`Next::Report`), which is neither a Done nor a
    /// Fail; a 2xx after a 429 answers no request on its way; any other
    /// failure is final.
    #[test]
    fn a_sealed_request_is_not_sent_again_without_the_gateways_proof() {
        let mut s = all_verified(&AB);
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(s.next(ISSUED, 0), report("td-a"));
        assert_eq!(s.next(ISSUED, 1001), report("td-a"));
        assert_eq!(s.answered("td-a", GatewayAnswer::Ok, ISSUED, 0), Next::Done);

        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(s.answered("td-a", limited(5), ISSUED, 0), wait("td-a", 5));
        fails_with(
            &s.answered("td-a", GatewayAnswer::Ok, ISSUED, 0),
            "not sealed",
        );
        assert_eq!(s.next(ISSUED + 5, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::Ok, ISSUED + 5, 0),
            Next::Done
        );

        // A 500 after sending: final, and td-a is not given up.
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        fails_with(
            &s.answered(
                "td-a",
                GatewayAnswer::Error("gateway: HTTP 500 for td \"td-a\"".into()),
                ISSUED,
                1001,
            ),
            "HTTP 500",
        );
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
    }

    /// A gateway that answers 429 and `td_starting` to a TD's key without
    /// end, however short the waits, gets a Fail after `DEFAULT_MAX_WAITS`
    /// of them; the next request counts from zero. (On the request itself,
    /// the second such answer fails it:
    /// `a_sent_request_goes_out_again_once_at_most`.)
    #[test]
    fn a_gateway_that_never_stops_asking_to_wait_gets_a_fail() {
        assert!(DEFAULT_MAX_WAITS <= 9, "a single-digit cap");
        let mut s = selector(&AB);
        let mut now = ISSUED;
        let mut waits = 0u32;
        let mut step = s.next(now, 0);
        let end = loop {
            assert!(waits <= 100, "{waits} waits");
            step = match step {
                Next::Use(td) | Next::Verify(td) => {
                    let answer = if waits.is_multiple_of(2) {
                        limited(1)
                    } else {
                        GatewayAnswer::TdStarting { retry_after_s: 1 }
                    };
                    s.answered(&td, answer, now, 0)
                }
                Next::Wait { secs, .. } => {
                    waits += 1;
                    now += secs;
                    s.next(now, 0)
                }
                other => break other,
            };
        };
        fails_with(&end, "waits");
        assert_eq!(waits, u32::from(DEFAULT_MAX_WAITS));
        assert_eq!(s.next(now, 0), verify("td-a"));
        assert_eq!(s.answered("td-a", limited(1), now, 0), wait("td-a", 1));
    }

    /// A `next` at or past the request's deadline, its send not reported,
    /// ends the request: a Fail that says so. A 2xx reported after that call
    /// answers no request; one reported before it is Done, whatever its
    /// `now` (`a_2xx_is_judged_at_sealing_time`).
    #[test]
    fn the_deadline_ends_a_request_in_flight() {
        let limits = Limits {
            request_secs: 100,
            max_waits: DEFAULT_MAX_WAITS,
        };
        for late in [ISSUED + 100, ISSUED + 101, u64::MAX] {
            let mut s = all_verified(&AB).with_limits(limits);
            assert_eq!(s.next(ISSUED, 0), use_("td-a"));
            fails_with(&s.next(late, 0), "deadline");
            fails_with(
                &s.answered("td-a", GatewayAnswer::Ok, late, 0),
                "no request",
            );
            // td-a is kept: the next request is sealed to it.
            assert_eq!(s.next(ISSUED + 100, 0), use_("td-a"), "{late}");
        }
        let mut s = all_verified(&AB).with_limits(limits);
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::Ok, ISSUED + 100, 0),
            Next::Done
        );
    }

    /// `with_limits` binds the requests begun after it: the request in
    /// progress keeps the deadline and the number of waits it began with.
    #[test]
    fn new_limits_bind_only_the_requests_begun_after_them() {
        let mut s = selector(&AB);
        assert_eq!(s.next(ISSUED, 0), verify("td-a"));
        let tight = Limits {
            request_secs: 10,
            max_waits: 1,
        };
        let mut s = s.with_limits(tight);
        let mut now = ISSUED;
        for _ in 0..DEFAULT_MAX_WAITS {
            assert_eq!(s.answered("td-a", limited(20), now, 0), wait("td-a", 20));
            now += 20;
            assert_eq!(s.next(now, 0), verify("td-a"));
        }
        assert!(now - ISSUED > tight.request_secs);
        fails_with(&s.answered("td-a", limited(20), now, 0), "waits");
        // The next request has the new limits: one wait, and 10 s.
        assert_eq!(s.next(now, 0), verify("td-a"));
        assert_eq!(s.answered("td-a", limited(1), now, 0), wait("td-a", 1));
        assert_eq!(s.next(now + 1, 0), verify("td-a"));
        fails_with(&s.answered("td-a", limited(1), now + 1, 0), "waits");
        assert_eq!(s.next(now, 0), verify("td-a"));
        fails_with(&s.answered("td-a", limited(10), now, 0), "deadline");
    }

    /// A request sent and answered 409, 429 or `td_starting` goes out again
    /// once at most, whatever the answers: to the same TD after a 429 or a
    /// `td_starting`, to another verified TD after a 409. Any of the three
    /// answering its second send fails it: a gateway that carries every
    /// send to its TD and still answers one of them has it run twice at
    /// most, each time sealed to a TD the caller verified.
    #[test]
    fn a_sent_request_goes_out_again_once_at_most() {
        let starting = GatewayAnswer::TdStarting { retry_after_s: 1 };
        let answers = [limited(1), starting, GatewayAnswer::TdDraining];
        for first in &answers {
            for second in &answers {
                let mut s = all_verified(&ABC);
                let mut now = ISSUED;
                assert_eq!(s.next(now, 0), use_("td-a"));
                let again = match s.answered("td-a", first.clone(), now, 0) {
                    Next::Wait { td, secs } => {
                        assert_eq!(td, "td-a");
                        now += secs;
                        s.next(now, 0)
                    }
                    other => other,
                };
                let Next::Use(td) = again else {
                    panic!("{first:?}: {again:?}");
                };
                let twice =
                    *first == GatewayAnswer::TdDraining && *second == GatewayAnswer::TdDraining;
                let word = if twice {
                    "retry is spent"
                } else {
                    "at most twice"
                };
                let case = format!("{first:?}, then {second:?}");
                match s.answered(&td, second.clone(), now, 0) {
                    Next::Fail(e) => assert!(e.contains(word), "{case}: {e}"),
                    other => panic!("{case}: {other:?}"),
                }
                // The request is over; the next one is sent afresh.
                let next = s.next(now, 0);
                assert!(matches!(next, Next::Use(_)), "{case}: {next:?}");
            }
        }
        // The waits on a key fetch are not sends: a 409 on the first send,
        // a 429 on the next TD's key, and that TD's 429 on the second send
        // fails the request.
        let mut s = selector(&AB);
        s.verified("td-a", fake(SESSION_ENDS), ISSUED).unwrap();
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::TdDraining, ISSUED, 0),
            verify("td-b")
        );
        assert_eq!(s.answered("td-b", limited(1), ISSUED, 0), wait("td-b", 1));
        assert_eq!(s.next(ISSUED + 1, 0), verify("td-b"));
        s.verified("td-b", fake(SESSION_ENDS), ISSUED + 1).unwrap();
        assert_eq!(s.next(ISSUED + 1, 0), use_("td-b"));
        fails_with(
            &s.answered("td-b", limited(1), ISSUED + 1, 0),
            "at most twice",
        );
    }

    /// A send not reported: `next` asks for its answer (`Next::Report`)
    /// until the deadline, which `deadline` gives the caller to bound its
    /// send by. `abandon` ends the request: no TD is dropped, the keys stay,
    /// a 2xx reported after it answers no request, and the next request
    /// begins afresh, its own retry and deadline with it.
    #[test]
    fn abandon_ends_the_request_in_progress() {
        let mut s = all_verified(&AB);
        assert_eq!(s.deadline(), None);
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        let deadline = ISSUED + DEFAULT_REQUEST_SECS;
        assert_eq!(s.deadline(), Some(deadline));
        assert_eq!(s.next(deadline - 1, 1001), report("td-a"));
        assert_eq!(s.deadline(), Some(deadline));
        s.abandon();
        assert_eq!(s.deadline(), None);
        fails_with(
            &s.answered("td-a", GatewayAnswer::Ok, ISSUED + 1, 0),
            "no request",
        );
        assert!(s.key("td-a", ISSUED + 1).is_some());
        // A new request: its own deadline, and its retry unspent.
        assert_eq!(s.next(ISSUED + 1, 0), use_("td-a"));
        assert_eq!(s.deadline(), Some(ISSUED + 1 + DEFAULT_REQUEST_SECS));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::TdDraining, ISSUED + 1, 0),
            use_("td-b")
        );
        s.abandon();
        // No request in progress: nothing changes.
        s.abandon();
        assert_eq!(s.deadline(), None);
        assert_eq!(s.next(ISSUED + 2, 0), use_("td-b"));
        assert_eq!(
            s.answered("td-b", GatewayAnswer::Ok, ISSUED + 2, 0),
            Next::Done
        );
        // The deadline after a wait is the request's, from its first step.
        assert_eq!(s.next(ISSUED + 3, 0), use_("td-b"));
        assert_eq!(
            s.answered("td-b", limited(5), ISSUED + 3, 0),
            wait("td-b", 5)
        );
        assert_eq!(s.deadline(), Some(ISSUED + 3 + DEFAULT_REQUEST_SECS));
    }

    /// A wait that would reach the request's deadline is a Fail at once:
    /// the caller never waits it. So is a `next` at the deadline.
    #[test]
    fn a_wait_past_the_deadline_fails_at_once() {
        assert!(DEFAULT_REQUEST_SECS < 3600);
        for longest in [
            limited(3600),
            GatewayAnswer::TdStarting {
                retry_after_s: 3600,
            },
        ] {
            let mut s = all_verified(&AB);
            assert_eq!(s.next(ISSUED, 0), use_("td-a"));
            fails_with(&s.answered("td-a", longest, ISSUED, 0), "deadline");
            // The request is over; td-a stays.
            assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        }
        // The caller's limits: the deadline is 100 s after the request's
        // first `next`. A wait that ends a second before it is waited; one
        // that ends at it is not. On a TD's key, then on the request.
        let limits = Limits {
            request_secs: 100,
            max_waits: DEFAULT_MAX_WAITS,
        };
        let mut s = selector(&AB).with_limits(limits);
        assert_eq!(s.next(ISSUED, 0), verify("td-a"));
        assert_eq!(
            s.answered("td-a", limited(60), ISSUED + 10, 0),
            wait("td-a", 60)
        );
        assert_eq!(s.next(ISSUED + 70, 0), verify("td-a"));
        assert_eq!(
            s.answered("td-a", limited(29), ISSUED + 70, 0),
            wait("td-a", 29)
        );
        assert_eq!(s.next(ISSUED + 99, 0), verify("td-a"));
        fails_with(&s.answered("td-a", limited(1), ISSUED + 99, 0), "deadline");
        let mut s = all_verified(&AB).with_limits(limits);
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", limited(89), ISSUED + 10, 0),
            wait("td-a", 89)
        );
        assert_eq!(s.next(ISSUED + 99, 0), use_("td-a"));
        assert_eq!(
            s.answered("td-a", GatewayAnswer::Ok, ISSUED + 99, 0),
            Next::Done
        );
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        fails_with(&s.answered("td-a", limited(90), ISSUED + 10, 0), "deadline");
        // `next` at the deadline, between two verifications.
        let mut s = selector(&ABC).with_limits(limits);
        assert_eq!(s.next(ISSUED, 0), verify("td-a"));
        s.refused("td-a");
        fails_with(&s.next(ISSUED + 100, 0), "deadline");
        // No time at all: the first step is taken, and no wait.
        let mut s = all_verified(&AB).with_limits(Limits {
            request_secs: 0,
            max_waits: DEFAULT_MAX_WAITS,
        });
        assert_eq!(s.next(ISSUED, 0), use_("td-a"));
        fails_with(&s.answered("td-a", limited(1), ISSUED, 0), "deadline");
        assert_eq!(Limits::default().request_secs, DEFAULT_REQUEST_SECS);
        assert_eq!(Limits::default().max_waits, DEFAULT_MAX_WAITS);
    }
}
