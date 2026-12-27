// SPDX-License-Identifier: Apache-2.0
//! The images and the models a service may answer with, followed from one document to the next.
//!
//! x0ne signs one document at a time for a service and names each in its transparency log. A
//! client keeps a [`State`], as text, between two visits to the service it is for. At each: the
//! checkpoint (`<log>/checkpoint`), the entries added since ([`to_ask`], paths below the log's
//! own), [`advance`], then the document that [`State::latest`] names and its signature, and
//! [`read`]. The state that [`advance`] returns is kept at once, before the document is there:
//! from then on that document alone will do, and one that is not served stops the client.
//!
//! [`Reading::expires_at`] is the last second a reading may be relied on. No network here, no
//! clock and no file: the caller brings the bytes and `now`.

pub use crate::log_range::MAX_BUNDLE_BYTES;
pub use crate::service_pins::{
    Document, Image, Latest, Model, Reading, State, MAX_AGE_S, MAX_DOCUMENT_BYTES,
};
pub use crate::tlog::MAX_NOTE_BYTES;

/// The longest signature read of a document.
pub const MAX_SIGNATURE_BYTES: usize = crate::openpgp::MAX_SIGNATURE_BYTES as usize;

use crate::attest::Refusal;
use crate::service_pins::{self, Refused};
use crate::{archive_key, reference, transparency};

/// The entry bundles to ask the log for, by their paths below its own: what [`advance`] is given,
/// in this order. A checkpoint that does not verify under the pinned log's keys names none.
pub fn to_ask(state: &State, checkpoint: &str, now: u64) -> Result<Vec<String>, Refusal> {
    to_ask_under(state, checkpoint, &transparency::Anchor::production(), now)
}

/// Reads on from `state` to the log that `checkpoint` signs, under the pinned log's keys.
pub fn advance(
    state: &State,
    checkpoint: &str,
    bundles: &[Vec<u8>],
    now: u64,
) -> Result<Reading, Refusal> {
    let log = transparency::Anchor::production();
    advance_under(state, checkpoint, bundles, &log, now)
}

/// The document `latest` names, once its bytes, its signature by the pinned archive key and
/// what it says pass, for the service it names it for.
pub fn read(
    document: &[u8],
    signature: &[u8],
    latest: &Latest,
    now: u64,
) -> Result<Document, Refusal> {
    let key = archive_key::Anchor::production();
    read_under(document, signature, latest, &key, now)
}

/// Whether the pinned archive key signed `bytes`: an image's reference as served, before
/// [`crate::attest::admit_reference`] judges it whole.
pub fn signed(bytes: &[u8], signature: &[u8], now: u64) -> Result<(), Refusal> {
    signed_under(bytes, signature, &archive_key::Anchor::production(), now)
}

/// [`to_ask`] on the TEST log: `test-anchor` builds only.
#[cfg(feature = "test-anchor")]
pub fn to_ask_under_test_keys(
    state: &State,
    checkpoint: &str,
    now: u64,
) -> Result<Vec<String>, Refusal> {
    to_ask_under(state, checkpoint, &transparency::Anchor::test(), now)
}

/// [`advance`] on the TEST log, whose secrets anyone can derive: `test-anchor` builds only.
#[cfg(feature = "test-anchor")]
pub fn advance_under_test_keys(
    state: &State,
    checkpoint: &str,
    bundles: &[Vec<u8>],
    now: u64,
) -> Result<Reading, Refusal> {
    let log = transparency::Anchor::test();
    advance_under(state, checkpoint, bundles, &log, now)
}

/// [`read`] under the TEST archive key: `test-anchor` builds only.
#[cfg(feature = "test-anchor")]
pub fn read_under_test_keys(
    document: &[u8],
    signature: &[u8],
    latest: &Latest,
    now: u64,
) -> Result<Document, Refusal> {
    let key = archive_key::Anchor::test();
    read_under(document, signature, latest, &key, now)
}

/// [`signed`] under the TEST archive key: `test-anchor` builds only.
#[cfg(feature = "test-anchor")]
pub fn signed_under_test_keys(bytes: &[u8], signature: &[u8], now: u64) -> Result<(), Refusal> {
    signed_under(bytes, signature, &archive_key::Anchor::test(), now)
}

/// The TEST archive key's signature of `document` at `now`: `test-anchor` builds only.
#[cfg(feature = "test-anchor")]
pub fn sign_under_test_keys(document: &[u8], now: u64) -> Vec<u8> {
    archive_key::test_key::sign(document, u32::try_from(now).unwrap_or(u32::MAX))
}

fn log_refusal(step: &'static str, reason: String) -> Refusal {
    Refusal {
        step,
        code: transparency::EXIT_NOT_LOGGED,
        reason,
    }
}

fn not_read(e: Refused) -> Refusal {
    log_refusal(e.step(), e.to_string())
}

fn policy_of(log: &transparency::Anchor) -> Result<&transparency::Policy, Refusal> {
    log.policy().map_err(|e| log_refusal("log-checkpoint", e))
}

fn to_ask_under(
    state: &State,
    checkpoint: &str,
    log: &transparency::Anchor,
    now: u64,
) -> Result<Vec<String>, Refusal> {
    service_pins::to_ask(state, checkpoint, policy_of(log)?, now).map_err(not_read)
}

fn advance_under(
    state: &State,
    checkpoint: &str,
    bundles: &[Vec<u8>],
    log: &transparency::Anchor,
    now: u64,
) -> Result<Reading, Refusal> {
    service_pins::advance(state, checkpoint, bundles, policy_of(log)?, now).map_err(not_read)
}

fn signed_under(
    bytes: &[u8],
    signature: &[u8],
    key: &archive_key::Anchor,
    now: u64,
) -> Result<(), Refusal> {
    let read = key.verify(bytes, signature, now);
    read.map(drop).map_err(|e| Refusal {
        step: "signature",
        code: reference::EXIT_SIGNATURE,
        reason: format!("its signature: {e}"),
    })
}

fn read_under(
    document: &[u8],
    signature: &[u8],
    latest: &Latest,
    key: &archive_key::Anchor,
    now: u64,
) -> Result<Document, Refusal> {
    service_pins::read(document, signature, latest, key, now).map_err(|reason| Refusal {
        step: "service-pins",
        code: reference::EXIT_SIGNATURE,
        reason,
    })
}
