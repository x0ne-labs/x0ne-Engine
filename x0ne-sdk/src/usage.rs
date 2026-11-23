//! The usage record of a sealed answer, checked by whoever carries it.
//!
//! On the caller-sealed path the receipt travels inside the sealed answer: a
//! carrier that holds no key (a gateway that bills) cannot read the token
//! counts. A carrier that sends [`REFERENCE_HEADER`] with `POST /v2/e2e/chat`
//! gets [`RECORD_HEADER`] back next to the sealed body: a record of fixed
//! size, signed by the TD's session key under [`USAGE_DOMAIN`], never the
//! receipt domain. It names the token counts, the model digest, the session
//! key, the carrier's reference and the SHA-256 of the receipt's signed
//! payload. Nothing of the question or the answer: the receipt's commitments
//! are salted, and the salt stays inside the envelope.
//!
//! What a record tells its carrier, and whoever reads the carrier's link to
//! the TD in clear: the two token counts of that answer. A carrier that
//! sends no reference gets no record.
//!
//! The record of an answer that is not a 200 with a receipt is the zero
//! record: no tokens, an all-zero receipt digest, signed all the same, so
//! the header's size says nothing of the outcome.

use base64::Engine as _;
use sha2::{Digest, Sha256};

/// The session key's domain for usage records. NUL-terminated, as the
/// receipt's: neither prefixes the other.
pub const USAGE_DOMAIN: &[u8] = b"x0ne-infer/usage/v1\0";
/// The request header: the carrier's reference, 64 lowercase hex digits.
pub const REFERENCE_HEADER: &str = "x0ne-usage-reference";
/// The response header: base64 of the record's body and its signature.
pub const RECORD_HEADER: &str = "x0ne-usage-record";
/// The record's body, bytes.
pub const BODY_LEN: usize = 136;
/// Body and Ed25519 signature, bytes.
pub const SIGNED_LEN: usize = BODY_LEN + 64;
/// [`SIGNED_LEN`] bytes in standard base64, padded: the header's value.
pub const HEADER_VALUE_LEN: usize = SIGNED_LEN.div_ceil(3) * 4;

/// One answer's usage, as the TD signed it. Body layout, big-endian:
/// `prompt_tokens` u32, `completion_tokens` u32, `model_digest` 32,
/// `session_pubkey` 32, `reference` 32, `receipt_sha256` 32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsageRecord {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// The served model's digest, as the receipt names it.
    pub model_digest: [u8; 32],
    /// The Ed25519 key that signed this record and the receipt.
    pub session_pubkey: [u8; 32],
    /// The carrier's reference, as it came in [`REFERENCE_HEADER`].
    pub reference: [u8; 32],
    /// SHA-256 of the receipt's signed payload (`x0ne.signed_payload_b64`,
    /// decoded); all zero on the zero record.
    pub receipt_sha256: [u8; 32],
}

impl UsageRecord {
    /// The record of an answer with no receipt: nothing to bill.
    #[must_use]
    pub fn zero(model_digest: [u8; 32], session_pubkey: [u8; 32], reference: [u8; 32]) -> Self {
        Self {
            prompt_tokens: 0,
            completion_tokens: 0,
            model_digest,
            session_pubkey,
            reference,
            receipt_sha256: [0; 32],
        }
    }

    /// True for a record that names no receipt.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.receipt_sha256 == [0; 32]
    }

    /// The bytes the TD signs under [`USAGE_DOMAIN`].
    #[must_use]
    pub fn body(&self) -> [u8; BODY_LEN] {
        let mut b = [0u8; BODY_LEN];
        b[..4].copy_from_slice(&self.prompt_tokens.to_be_bytes());
        b[4..8].copy_from_slice(&self.completion_tokens.to_be_bytes());
        b[8..40].copy_from_slice(&self.model_digest);
        b[40..72].copy_from_slice(&self.session_pubkey);
        b[72..104].copy_from_slice(&self.reference);
        b[104..136].copy_from_slice(&self.receipt_sha256);
        b
    }

    fn parse(b: &[u8; BODY_LEN]) -> Self {
        let field = |at: usize| {
            let mut f = [0u8; 32];
            f.copy_from_slice(&b[at..at + 32]);
            f
        };
        Self {
            prompt_tokens: u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
            completion_tokens: u32::from_be_bytes([b[4], b[5], b[6], b[7]]),
            model_digest: field(8),
            session_pubkey: field(40),
            reference: field(72),
            receipt_sha256: field(104),
        }
    }

    /// The record of the 200 `answer` (the TD's JSON), for `reference`:
    /// counts and model digest read from the receipt's signed payload. `None`
    /// when `answer` carries no such payload: the caller signs the zero record.
    #[must_use]
    pub fn of_answer(answer: &[u8], session_pubkey: [u8; 32], reference: [u8; 32]) -> Option<Self> {
        let answer: serde_json::Value = serde_json::from_slice(answer).ok()?;
        let payload = base64::engine::general_purpose::STANDARD
            .decode(answer.get("x0ne")?.get("signed_payload_b64")?.as_str()?)
            .ok()?;
        let signed: serde_json::Value = serde_json::from_slice(&payload).ok()?;
        let count = |k: &str| u32::try_from(signed.get(k)?.as_u64()?).ok();
        Some(Self {
            prompt_tokens: count("prompt_tokens")?,
            completion_tokens: count("completion_tokens")?,
            model_digest: crate::unhex::<32>(signed.get("model_digest_hex")?.as_str()?).ok()?,
            session_pubkey,
            reference,
            receipt_sha256: Sha256::digest(&payload).into(),
        })
    }
}

/// What the session key signs for a record: [`USAGE_DOMAIN`] ‖ `body`.
#[must_use]
pub fn message(body: &[u8; BODY_LEN]) -> Vec<u8> {
    let mut m = Vec::with_capacity(USAGE_DOMAIN.len() + BODY_LEN);
    m.extend_from_slice(USAGE_DOMAIN);
    m.extend_from_slice(body);
    m
}

/// The value of [`RECORD_HEADER`] for `body` and its signature.
#[must_use]
pub fn header_value(body: &[u8; BODY_LEN], signature: &[u8; 64]) -> String {
    let mut all = Vec::with_capacity(SIGNED_LEN);
    all.extend_from_slice(body);
    all.extend_from_slice(signature);
    base64::engine::general_purpose::STANDARD.encode(all)
}

/// A reference as [`REFERENCE_HEADER`] carries it: 64 lowercase hex digits.
pub fn parse_reference(s: &str) -> Result<[u8; 32], String> {
    if s.len() != 64 || !s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return Err("a reference is 64 lowercase hex digits".into());
    }
    crate::unhex::<32>(s)
}

/// The check of one [`RECORD_HEADER`] value, each refusal naming its check:
///
/// 1. `record`: base64 of exactly [`SIGNED_LEN`] bytes;
/// 2. `signature`: by `attested_key`, the session key a quote bound, under
///    [`USAGE_DOMAIN`];
/// 3. `session key`: the record names that key;
/// 4. `reference`: the record names `reference`, the one that was sent;
/// 5. `model`: the record names the pinned digest, when one is pinned.
pub fn check(
    header: &str,
    attested_key: &[u8; 32],
    reference: &[u8; 32],
    model_pin: Option<&str>,
) -> Result<UsageRecord, String> {
    if header.len() != HEADER_VALUE_LEN {
        return Err(format!(
            "record: {} characters, expected {HEADER_VALUE_LEN}",
            header.len()
        ));
    }
    let all = base64::engine::general_purpose::STANDARD
        .decode(header)
        .map_err(|e| format!("record: {e}"))?;
    let Some((body, signature)) = all.split_first_chunk::<BODY_LEN>() else {
        return Err("record: too short".into());
    };
    let signature: &[u8; 64] = signature
        .try_into()
        .map_err(|_| format!("record: {} bytes, expected {SIGNED_LEN}", all.len()))?;
    let key = ed25519_dalek::VerifyingKey::from_bytes(attested_key)
        .map_err(|e| format!("signature: attested key: {e}"))?;
    key.verify_strict(
        &message(body),
        &ed25519_dalek::Signature::from_bytes(signature),
    )
    .map_err(|_| {
        "signature: not by the attested session key, under the usage domain".to_string()
    })?;
    let record = UsageRecord::parse(body);
    if &record.session_pubkey != attested_key {
        return Err("session key: the record names another key".into());
    }
    if &record.reference != reference {
        return Err("reference: the record names another reference than the one sent".into());
    }
    if let Some(pin) = model_pin {
        let pin = crate::unhex::<32>(pin).map_err(|e| format!("model: pin: {e}"))?;
        if record.model_digest != pin {
            return Err("model: the record names another digest than the pinned one".into());
        }
    }
    Ok(record)
}

/// The caller's check of a record against the answer it opened, once the
/// answer's receipt checked ([`crate::receipt::check_answer`]): the record
/// names that receipt's signed payload, its counts, and the reference the
/// receipt signs as `reference_hex`.
pub fn matches_answer(record: &UsageRecord, answer: &[u8]) -> Result<(), String> {
    let of = UsageRecord::of_answer(answer, record.session_pubkey, record.reference)
        .ok_or("record: the answer carries no signed payload to compare")?;
    if of.receipt_sha256 != record.receipt_sha256 {
        return Err("record: it names another receipt than the answer's".into());
    }
    if (of.prompt_tokens, of.completion_tokens) != (record.prompt_tokens, record.completion_tokens)
        || of.model_digest != record.model_digest
    {
        return Err("record: its counts or model differ from the receipt's".into());
    }
    let answer: serde_json::Value =
        serde_json::from_slice(answer).map_err(|e| format!("answer: {e}"))?;
    let payload = answer["x0ne"]["signed_payload_b64"]
        .as_str()
        .and_then(|s| base64::engine::general_purpose::STANDARD.decode(s).ok())
        .ok_or("record: the answer carries no signed payload to compare")?;
    let signed: serde_json::Value =
        serde_json::from_slice(&payload).map_err(|e| format!("signed payload: {e}"))?;
    let want: String = record
        .reference
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if signed["reference_hex"].as_str() != Some(want.as_str()) {
        return Err("reference: the receipt does not sign the record's reference".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::Signer as _;

    fn key() -> ed25519_dalek::SigningKey {
        ed25519_dalek::SigningKey::from_bytes(&[7; 32])
    }

    fn record() -> UsageRecord {
        UsageRecord {
            prompt_tokens: 17,
            completion_tokens: 4,
            model_digest: [0xab; 32],
            session_pubkey: key().verifying_key().to_bytes(),
            reference: [0x11; 32],
            receipt_sha256: [0x22; 32],
        }
    }

    fn signed(r: &UsageRecord, domain: &[u8]) -> String {
        let body = r.body();
        let mut m = domain.to_vec();
        m.extend_from_slice(&body);
        header_value(&body, &key().sign(&m).to_bytes())
    }

    #[test]
    fn a_record_checks_under_the_attested_key_and_reads_back_as_signed() {
        let r = record();
        let h = signed(&r, USAGE_DOMAIN);
        assert_eq!(h.len(), HEADER_VALUE_LEN);
        let pin = "ab".repeat(32);
        assert_eq!(
            check(&h, &r.session_pubkey, &r.reference, Some(&pin)),
            Ok(r)
        );
    }

    #[test]
    fn every_record_has_one_size_whatever_its_counts() {
        let big = UsageRecord {
            prompt_tokens: u32::MAX,
            completion_tokens: u32::MAX,
            ..record()
        };
        let zero = UsageRecord::zero([0; 32], [0; 32], [0; 32]);
        assert!(zero.is_zero() && !big.is_zero());
        assert_eq!(
            signed(&big, USAGE_DOMAIN).len(),
            signed(&zero, USAGE_DOMAIN).len()
        );
    }

    #[test]
    fn a_signature_under_the_receipt_domain_is_not_a_usage_record() {
        let r = record();
        let h = signed(&r, crate::receipt::RECEIPT_DOMAIN);
        let e = check(&h, &r.session_pubkey, &r.reference, None).unwrap_err();
        assert!(e.starts_with("signature"), "{e}");
    }

    #[test]
    fn another_key_reference_model_or_a_changed_count_is_refused_by_name() {
        let r = record();
        let h = signed(&r, USAGE_DOMAIN);
        let other = ed25519_dalek::SigningKey::from_bytes(&[8; 32])
            .verifying_key()
            .to_bytes();
        let e = check(&h, &other, &r.reference, None).unwrap_err();
        assert!(e.starts_with("signature"), "{e}");
        let e = check(&h, &r.session_pubkey, &[0x12; 32], None).unwrap_err();
        assert!(e.starts_with("reference"), "{e}");
        let e = check(&h, &r.session_pubkey, &r.reference, Some(&"cd".repeat(32))).unwrap_err();
        assert!(e.starts_with("model"), "{e}");
        // One count lowered in the body, the signature kept.
        let mut all = base64::engine::general_purpose::STANDARD
            .decode(&h)
            .unwrap();
        all[3] = 1;
        let forged = base64::engine::general_purpose::STANDARD.encode(all);
        let e = check(&forged, &r.session_pubkey, &r.reference, None).unwrap_err();
        assert!(e.starts_with("signature"), "{e}");
        let e = check(&h[..h.len() - 4], &r.session_pubkey, &r.reference, None).unwrap_err();
        assert!(e.starts_with("record"), "{e}");
    }

    #[test]
    fn a_record_that_names_a_key_other_than_its_signer_is_refused() {
        let r = UsageRecord {
            session_pubkey: [9; 32],
            ..record()
        };
        let h = signed(&r, USAGE_DOMAIN);
        let e = check(&h, &key().verifying_key().to_bytes(), &r.reference, None).unwrap_err();
        assert!(e.starts_with("session key"), "{e}");
    }

    fn answer(reference_hex: Option<&str>, prompt_tokens: u32) -> Vec<u8> {
        let mut payload = serde_json::json!({
            "model_digest_hex": "ab".repeat(32),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 4,
        });
        if let Some(r) = reference_hex {
            payload["reference_hex"] = r.into();
        }
        let payload = serde_json::to_vec(&payload).unwrap();
        serde_json::to_vec(&serde_json::json!({ "x0ne": {
            "signed_payload_b64": base64::engine::general_purpose::STANDARD.encode(payload),
        }}))
        .unwrap()
    }

    #[test]
    fn a_record_is_matched_to_the_receipt_the_answer_carries() {
        let reference = [0x11; 32];
        let hex = "11".repeat(32);
        let a = answer(Some(&hex), 17);
        let pk = key().verifying_key().to_bytes();
        let r = UsageRecord::of_answer(&a, pk, reference).unwrap();
        assert_eq!((r.prompt_tokens, r.completion_tokens), (17, 4));
        assert_eq!(matches_answer(&r, &a), Ok(()));
        // Another receipt, or a receipt that signs no such reference.
        let e = matches_answer(&r, &answer(Some(&hex), 18)).unwrap_err();
        assert!(e.starts_with("record"), "{e}");
        let unsigned = answer(None, 17);
        let r2 = UsageRecord::of_answer(&unsigned, pk, reference).unwrap();
        let e = matches_answer(&r2, &unsigned).unwrap_err();
        assert!(e.starts_with("reference"), "{e}");
        assert!(UsageRecord::of_answer(b"{}", pk, reference).is_none());
    }

    #[test]
    fn a_reference_is_64_lowercase_hex_digits() {
        assert_eq!(parse_reference(&"0a".repeat(32)), Ok([0x0a; 32]));
        assert!(parse_reference(&"0A".repeat(32)).is_err());
        assert!(parse_reference(&"0a".repeat(31)).is_err());
        assert!(parse_reference(&"zz".repeat(32)).is_err());
    }
}
