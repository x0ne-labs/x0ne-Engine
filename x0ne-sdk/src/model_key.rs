//! The model owner's release of its model key, done by the owner's SDK: the
//! key goes, wrapped, to the TD the owner verified, and to no other.
//!
//! The order, every step here, nothing on the network (the caller carries
//! the documents, draws the nonces and the random bytes, and passes `now`):
//!
//! 1. the owner draws a nonce, the TD answers its key document, and
//!    [`crate::attest::verify_key`] accepts it under the owner's
//!    [`Policy`]: a [`VerifiedKey`];
//! 2. the owner draws a release nonce, the TD answers a [`RecipientDoc`]
//!    (`GET /v2/model-key/recipient?nonce=`), and [`verify_recipient`] holds
//!    it to that verified key: the same platform (PCK), the same quoting
//!    enclave (the QE report's MRSIGNER, ISVPRODID, ATTRIBUTES and
//!    MISCSELECT equal to those Intel's QE identity was judged on for the
//!    key document, its ISVSVN not lower), the same TD and TCB
//!    (the quote byte for byte up to `report_data`), a `report_data` over
//!    this release nonce, the X25519 key it names, and the session the key
//!    document bound. 88 if not, as the relay
//!    (`remote_verify::TdxSessionCheck::verify_recipient`, the same code);
//! 3. [`release`] judges the owner's release policy file on what
//!    [`crate::attest::verify_key`] attested, never on what a gateway or the
//!    caller says of the TD (102 if not), then wraps the key to that X25519
//!    key: HPKE (RFC 9180, DHKEM(X25519, HKDF-SHA256), HKDF-SHA256,
//!    AES-256-GCM), `info` the binding, `aad` the grant. The [`Wrapped`] is
//!    the body of `POST /v2/model-key`, which the carrier relays.
//!
//! The checks and the wrapping are x0ne-infer's (`model_key_wire.rs`,
//! `hpke.rs`, compiled here as they are): the relay's and the SDK's wrapped
//! keys are the same bytes for the same inputs. The TD opens the key once:
//! it issued the release nonce and takes one wrapped key for it.

use crate::attest::{Policy, Refusal, VerifiedKey};
use crate::model_key_wire as wire;

pub use crate::model_key_wire::{RecipientDoc, Wrapped};

/// The relay's exit when the TD refuses or the key cannot be wrapped.
const EXIT_WRAP: i32 = 70;

/// A recipient [`verify_recipient`] accepted under one verified key
/// document: what the model key may be wrapped to, and the document it was
/// checked under. Only that function builds one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecipientBinding {
    wire: wire::RecipientBinding,
    pck_sha256_hex: String,
    /// The quoting enclave judged on that document's quote: the recipient
    /// quote was held to it, and may not pass under a document judged on
    /// another.
    qe: crate::tcb::JudgedQe,
    quote_prefix: Vec<u8>,
}

impl RecipientBinding {
    /// The release nonce the recipient quote answered.
    pub fn release_nonce(&self) -> &[u8; 32] {
        &self.wire.release_nonce
    }

    /// The TD's X25519 key the quote names: the key is wrapped to it.
    pub fn kem_pk(&self) -> &[u8; 32] {
        &self.wire.kem_pk
    }
}

fn refused(step: &'static str, code: i32, reason: String) -> Refusal {
    Refusal { step, code, reason }
}

/// The recipient document `doc`, answered for `release_nonce`, held to the
/// TD `verified` accepted, its quote under `policy`'s Intel root at `now`.
/// Every no is at `recipient`, with the relay's code and reason: 88 schema,
/// suite, release nonce, key, platform, quoting enclave, TD or binding; 65
/// the quote itself, and a quote whose base64 could hold more than
/// [`crate::attest::MAX_COLLATERAL_BYTES`], refused unread as
/// [`crate::attest::verify_key`] refuses one.
pub fn verify_recipient(
    verified: &VerifiedKey,
    doc: &RecipientDoc,
    release_nonce: &[u8; 32],
    policy: &Policy,
    now: u64,
) -> Result<RecipientBinding, Refusal> {
    crate::attest::b64_within(
        "recipient quote_b64",
        &doc.quote_b64,
        crate::attest::MAX_COLLATERAL_BYTES,
    )
    .map_err(|e| refused("recipient", 65, e))?;
    let accepted = verified.accepted();
    let binding = wire::verify_recipient(&accepted, doc, release_nonce, &policy.anchor, now)
        .map_err(|(code, reason)| refused("recipient", code, reason))?;
    Ok(RecipientBinding {
        wire: binding,
        pck_sha256_hex: accepted.pck_sha256_hex.to_string(),
        qe: accepted.qe.clone(),
        quote_prefix: accepted.quote_prefix.to_vec(),
    })
}

/// Whether `binding` was checked under the key document `accepted` describes:
/// the same platform (PCK), the same quoting enclave (its whole QE report),
/// the same quote up to `report_data`, and the same session key, TLS SPKI
/// digest and config digest. Each one alone decides.
fn checked_under(binding: &RecipientBinding, accepted: &wire::Accepted<'_>) -> bool {
    binding.pck_sha256_hex == accepted.pck_sha256_hex
        && binding.qe == *accepted.qe
        && binding.quote_prefix == accepted.quote_prefix
        && binding.wire.session_pubkey == accepted.session_pubkey
        && binding.wire.tls_spki_sha256 == accepted.tls_spki_sha256
        && binding.wire.config_sha256 == accepted.config_sha256
}

/// The owner's key `owner_key`, wrapped to the TD `binding` names, once the
/// owner's release policy file (`policy_bytes`, its exact bytes: their
/// SHA-256 goes in the grant) says yes at `now` to what `verified` attested.
/// `digest_hex`: the served digest the TD's session config names, 64
/// lowercase hex characters (the owner has it from sealing; the TD refuses
/// a grant for another). `ikm_e`: 32 fresh random bytes, the caller's.
///
/// Refused, and nothing wrapped: `key-expired`
/// [`crate::attest::CODE_KEY_EXPIRED`] (110), `now` at or past
/// `verified.evidence_until_unix()`, the first second a proof the TD's key was
/// verified on no longer holds; `recipient` 88, a binding checked under
/// another key document than `verified`; `policy` 102, a policy file that
/// does not parse or that says no; `grant` 102, a malformed `digest_hex`.
pub fn release(
    verified: &VerifiedKey,
    binding: &RecipientBinding,
    owner_key: &[u8; 32],
    policy_bytes: &[u8],
    digest_hex: &str,
    now: u64,
    ikm_e: &[u8; 32],
) -> Result<Wrapped, Refusal> {
    let until = verified.evidence_until_unix();
    if now >= until {
        return Err(refused(
            "key-expired",
            crate::attest::CODE_KEY_EXPIRED,
            format!(
                "the evidence the TD's key was verified on holds until {until}, now is {now}: \
                 the model key goes to no TD past it, verify its key again"
            ),
        ));
    }
    if !checked_under(binding, &verified.accepted()) {
        return Err(refused(
            "recipient",
            88,
            "the recipient was checked under another key document than this one".into(),
        ));
    }
    let policy = wire::ReleasePolicy::parse(policy_bytes).map_err(|e| {
        refused(
            "policy",
            wire::EXIT_POLICY,
            format!("the model owner's policy file: {e}"),
        )
    })?;
    wire::judge(&policy, &verified.observed(), now)
        .map_err(|(code, reason)| refused("policy", code, reason))?;
    let grant = wire::Grant::of(&policy, &wire::policy_sha256(policy_bytes), digest_hex)
        .map_err(|e| refused("grant", wire::EXIT_POLICY, e))?;
    wire::wrap_key(owner_key, &binding.wire, &grant, ikm_e)
        .map_err(|e| refused("wrap", EXIT_WRAP, format!("wrapping the model key: {e}")))
}

/// The recipient binding's `report_data` and HPKE `info` for its five
/// fields, in `from_parts` order: x0ne-infer holds this crate's copy of the
/// wire to its fixed vectors.
#[cfg(feature = "test-anchor")]
#[doc(hidden)]
pub fn binding_vectors(fields: [[u8; 32]; 5]) -> ([u8; 64], Vec<u8>) {
    let [n, k, s, t, c] = fields;
    let b = wire::RecipientBinding::from_parts(n, k, s, t, c);
    (b.tdx_report_data(), b.hpke_info())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `release` wraps only to a binding checked under the key document it
    /// is given: each of the six things that identify that document,
    /// changed alone, makes `checked_under` say no; unchanged, yes.
    #[test]
    fn a_binding_is_checked_under_one_document_by_each_field_alone() {
        let pck = "ab".repeat(32);
        let qe = crate::tcb::JudgedQe::unjudged_for_tests(&[0; 384]);
        let prefix = vec![0x07; wire::TDX_QUOTE_REPORT_DATA_AT];
        let binding = RecipientBinding {
            wire: wire::RecipientBinding::from_parts([1; 32], [2; 32], [3; 32], [4; 32], [5; 32]),
            pck_sha256_hex: pck.clone(),
            qe: qe.clone(),
            quote_prefix: prefix.clone(),
        };
        let same = wire::Accepted {
            pck_sha256_hex: &pck,
            qe: &qe,
            quote_prefix: &prefix,
            session_pubkey: [3; 32],
            tls_spki_sha256: [4; 32],
            config_sha256: [5; 32],
        };
        assert!(
            checked_under(&binding, &same),
            "the document it was checked under"
        );
        let other_pck = "ac".repeat(32);
        // An ISVSVN of 1 for 0, in the QE report, which is past the prefix.
        let mut newer = [0; 384];
        newer[258] = 1;
        let other_qe = crate::tcb::JudgedQe::unjudged_for_tests(&newer);
        let mut other_prefix = prefix.clone();
        other_prefix[wire::TDX_QUOTE_REPORT_DATA_AT - 1] ^= 1;
        let cases = [
            (
                "another PCK",
                wire::Accepted {
                    pck_sha256_hex: &other_pck,
                    ..same
                },
            ),
            (
                "another quoting enclave",
                wire::Accepted {
                    qe: &other_qe,
                    ..same
                },
            ),
            (
                "a quote prefix one byte off",
                wire::Accepted {
                    quote_prefix: &other_prefix,
                    ..same
                },
            ),
            (
                "another session key",
                wire::Accepted {
                    session_pubkey: [0x33; 32],
                    ..same
                },
            ),
            (
                "another TLS SPKI digest",
                wire::Accepted {
                    tls_spki_sha256: [0x44; 32],
                    ..same
                },
            ),
            (
                "another config digest",
                wire::Accepted {
                    config_sha256: [0x55; 32],
                    ..same
                },
            ),
        ];
        for (name, other) in &cases {
            assert!(!checked_under(&binding, other), "{name}");
        }
    }
}
