// SPDX-License-Identifier: Apache-2.0
//! The wire of `x0ne-infer/model-key/v1`: the binding the recipient quote
//! carries, the recipient document, the wrapped key, the grant, the owner's
//! release policy and its judgement on what a verdict established.
//! `model_key.rs` re-exports it all; x0ne-sdk compiles this file too
//! (`#[path]`), so that both sides speak one wire. The crate paths used here
//! exist in both builds (`ccel`, `reference`, `cloud_config_types`); what needs
//! x0ne-infer alone is left out under the `x0ne_sdk` cfg that
//! `x0ne-sdk/build.rs` sets. Nothing here reads a disk, a clock or a socket:
//! the caller passes `now`, the anchor and the random bytes.

use crate::ccel::hex;
// The model key's HPKE suite (x0ne-infer's `hpke.rs`); x0ne-sdk compiles that
// file as `model_key_hpke`, its own `hpke` being OHTTP's.
#[cfg(not(x0ne_sdk))]
use crate::hpke as key_hpke;
#[cfg(x0ne_sdk)]
use crate::model_key_hpke as key_hpke;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha512};

/// The domain of the recipient quote's `report_data`.
pub const CONTEXT: &[u8] = b"x0ne-infer/model-key/v1";
/// The domain of the HPKE `info`: never equal to [`CONTEXT`]'s input.
pub const INFO_DOMAIN: &[u8] = b"x0ne-infer/model-key/v1/hpke\0";
/// `GET /v2/model-key/recipient`.
pub const RECIPIENT_SCHEMA: &str = "x0ne-infer/model-key-recipient/v1";
/// `POST /v2/model-key`.
pub const WRAPPED_SCHEMA: &str = "x0ne-infer/model-key/v1";
/// The grant: what the key is released for, authenticated by the HPKE.
pub const GRANT_SCHEMA: &str = "x0ne-infer/model-key-grant/v1";
/// The owner's release policy file.
pub const POLICY_SCHEMA: &str = "x0ne-engine/model-key-policy/v1";
/// The relay's exit when the OWNER's policy refuses a TD the verdict accepted.
/// Neither `x0ne-infer` nor the lifecycle uses it; 100 is the relay's refusal
/// of an unlogged reference (`transparency.rs`), 101 a Rust panic.
pub const EXIT_POLICY: i32 = 102;
/// A wrapped key, its grant included, is a few hundred bytes.
pub const MAX_BODY_BYTES: usize = 16 * 1024;
/// TDX platform statuses a policy may accept: the verifier refuses the others.
pub const TCB_VALUES: &[&str] = &["UpToDate", "SWHardeningNeeded"];
/// Offset of `report_data` in a TDX v4 quote: header (48) + body up to it (520).
pub(crate) const TDX_QUOTE_REPORT_DATA_AT: usize = 568;

// -- The binding --------------------------------------------------------------

/// What the recipient quote's `report_data` covers, and the HPKE `info`.
/// Every field is 32 bytes: no framing to get wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecipientBinding {
    /// The relay's, fresh for this release.
    pub release_nonce: [u8; 32],
    /// The TD's X25519 key for this boot.
    pub kem_pk: [u8; 32],
    pub session_pubkey: [u8; 32],
    pub tls_spki_sha256: [u8; 32],
    pub config_sha256: [u8; 32],
}

impl RecipientBinding {
    /// The binding from its five fields, in this order: the release nonce,
    /// the TD's X25519 key, then the session's key, the SHA-256 of its TLS
    /// SPKI and the SHA-256 of its config, as the key document bound them.
    /// x0ne-infer builds it from the session's binding instead
    /// (`RecipientBinding::of`, `model_key.rs`).
    pub fn from_parts(
        release_nonce: [u8; 32],
        kem_pk: [u8; 32],
        session_pubkey: [u8; 32],
        tls_spki_sha256: [u8; 32],
        config_sha256: [u8; 32],
    ) -> Self {
        Self {
            release_nonce,
            kem_pk,
            session_pubkey,
            tls_spki_sha256,
            config_sha256,
        }
    }

    fn fields(&self) -> [&[u8; 32]; 5] {
        [
            &self.release_nonce,
            &self.kem_pk,
            &self.session_pubkey,
            &self.tls_spki_sha256,
            &self.config_sha256,
        ]
    }

    /// `SHA-512("x0ne-infer/model-key/v1" || N || kem_pk || session key || SHA-256(SPKI) || SHA-256(config))`.
    pub fn tdx_report_data(&self) -> [u8; 64] {
        let mut h = Sha512::new();
        h.update(CONTEXT);
        for f in self.fields() {
            h.update(f);
        }
        h.finalize().into()
    }

    pub fn matches(&self, report_data: &[u8; 64]) -> bool {
        &self.tdx_report_data() == report_data
    }

    /// `INFO_DOMAIN ||` the same fields.
    pub fn hpke_info(&self) -> Vec<u8> {
        let mut info = INFO_DOMAIN.to_vec();
        for f in self.fields() {
            info.extend_from_slice(f);
        }
        info
    }
}

// -- The wire -----------------------------------------------------------------

/// `GET /v2/model-key/recipient?nonce=<64 hex>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecipientDoc {
    pub schema: String,
    pub suite: String,
    pub release_nonce_hex: String,
    pub kem_pk_hex: String,
    pub quote_b64: String,
}

/// `POST /v2/model-key`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wrapped {
    pub schema: String,
    pub release_nonce_hex: String,
    pub enc_hex: String,
    /// The grant's exact bytes: the HPKE's `aad`.
    pub grant_b64: String,
    pub ct_hex: String,
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// What the key is released for. Its bytes are the HPKE `aad`: changed in
/// transit, the key does not open.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grant {
    pub schema: String,
    /// The catalog model whose config.json and tokenizer.json the weights use.
    pub model: String,
    /// SHA-256 of the sealed file the TD holds.
    pub sealed_sha256: String,
    /// The served digest (v2) the unsealed model must have: every receipt carries it.
    pub digest_hex: String,
    /// The TD serves no request once its own wall clock, which the host
    /// sets, passes this instant.
    pub not_after_unix: u64,
    /// SHA-256 of the owner's policy file that released the key.
    pub policy_sha256: String,
}

impl Grant {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let g: Grant = serde_json::from_slice(bytes).map_err(|e| format!("grant: {e}"))?;
        if g.schema != GRANT_SCHEMA {
            return Err(format!(
                "grant schema {:?}, expected {GRANT_SCHEMA:?}",
                g.schema
            ));
        }
        Ok(g)
    }
}

// -- The owner's policy -------------------------------------------------------

/// What `rtmr0` of an [`ImagePin`] says to require the RTMR0 the verdict
/// pinned to Google's endorsed firmware (the reference's `gce-endorsed`).
pub const RTMR0_GCE_ENDORSED: &str = crate::reference::RTMR0_GCE_ENDORSED;

/// One image the key may go to: MRTD, RTMR1 and RTMR2, 96 hex each, and
/// RTMR0 if the owner pins it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImagePin {
    pub mrtd: String,
    pub rtmr1: String,
    pub rtmr2: String,
    /// Absent: RTMR0 is the reference's business (the relay admits a
    /// reference that pins it, `gce-endorsed`, and no other). 96 hex: this
    /// value exactly. [`RTMR0_GCE_ENDORSED`]: the verdict must have pinned
    /// RTMR0 to the firmware Google endorsed, whatever its value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtmr0: Option<String>,
}

/// The owner's release policy (`x0ne-engine/model-key-policy/v1`). It pins
/// the image itself, beside the x0ne reference the verdict already checks:
/// whoever holds the x0ne archive key cannot have the model key released to
/// an image the owner did not name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleasePolicy {
    pub schema: String,
    /// The catalog model whose config.json and tokenizer.json the weights use.
    pub model: String,
    /// SHA-256 of the sealed file.
    pub sealed_sha256: String,
    /// SHA-256 of the plaintext `model.safetensors`.
    pub weights_sha256: String,
    /// The key goes to a TD running one of these, and no other.
    pub images: Vec<ImagePin>,
    /// The platform TCB statuses accepted (a subset of [`TCB_VALUES`]).
    pub tcb: Vec<String>,
    /// The key goes only to a TD whose GPU is attested in CC mode.
    pub require_gpu: bool,
    /// No release after this instant by the relay's clock; the TD stops
    /// serving once its own clock, which the host sets, passes it.
    pub not_after_unix: u64,
    /// Where the TD fetches the sealed file (`cloud_config::SealedSource`):
    /// copied into the session config, so it is in the quote. Absent: the
    /// file must reach the VM by other means (`--sealed-weights`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sealed_source: Option<crate::cloud_config_types::SealedSource>,
}

/// What the verdict established, as the policy reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Observed {
    pub mrtd: [u8; 48],
    pub rtmr0: [u8; 48],
    /// The verdict pinned RTMR0 to Google's endorsed firmware
    /// (`Report::rtmr0_pinned`), not merely reported it.
    pub rtmr0_pinned: bool,
    pub rtmr1: [u8; 48],
    pub rtmr2: [u8; 48],
    pub tcb_platform: String,
    pub gpu_count: usize,
    pub model: String,
    pub sealed_sha256: Option<String>,
}

impl ReleasePolicy {
    /// The policy file's bytes, read strictly. In x0ne-sdk the model is not
    /// looked up in x0ne-infer's catalog and `sealed_source` is not judged:
    /// both checks need x0ne-infer's `registry` (see below).
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_BODY_BYTES * 4 {
            return Err("policy file too large".into());
        }
        let p: ReleasePolicy =
            serde_json::from_slice(bytes).map_err(|e| format!("model key policy: {e}"))?;
        if p.schema != POLICY_SCHEMA {
            return Err(format!("schema {:?}, expected {POLICY_SCHEMA:?}", p.schema));
        }
        #[cfg(not(x0ne_sdk))]
        check_model(&p.model)?;
        for (name, v) in [
            ("sealed_sha256", &p.sealed_sha256),
            ("weights_sha256", &p.weights_sha256),
        ] {
            if !is_hex(v, 64) {
                return Err(format!("{name}: 64 lowercase hex characters expected"));
            }
        }
        if p.images.is_empty() {
            return Err("images: empty; the key would go to no image".into());
        }
        for (i, img) in p.images.iter().enumerate() {
            for (name, v) in [
                ("mrtd", &img.mrtd),
                ("rtmr1", &img.rtmr1),
                ("rtmr2", &img.rtmr2),
            ] {
                if !is_hex(v, 96) {
                    return Err(format!(
                        "images[{i}].{name}: 96 lowercase hex characters expected"
                    ));
                }
            }
            if let Some(r) = &img.rtmr0 {
                if r != RTMR0_GCE_ENDORSED && !is_hex(r, 96) {
                    return Err(format!(
                        "images[{i}].rtmr0: 96 lowercase hex characters or {RTMR0_GCE_ENDORSED:?} expected"
                    ));
                }
            }
        }
        if p.tcb.is_empty() {
            return Err("tcb: empty; the key would go to no platform".into());
        }
        if let Some(t) = p.tcb.iter().find(|t| !TCB_VALUES.contains(&t.as_str())) {
            return Err(format!(
                "tcb: {t:?} is not one of {TCB_VALUES:?}, the statuses the verdict accepts"
            ));
        }
        if p.not_after_unix == 0 {
            return Err("not_after_unix is 0: a release policy always ends".into());
        }
        #[cfg(not(x0ne_sdk))]
        check_sealed_source(p.sealed_source.as_ref())?;
        Ok(p)
    }
}

/// The policy's model must be in x0ne-infer's catalog. Not in x0ne-sdk, which
/// has no catalog: there the model is held to the verified session's by
/// [`judge`].
#[cfg(not(x0ne_sdk))]
fn check_model(model: &str) -> Result<(), String> {
    crate::registry::Catalog::embedded()
        .get(model)
        .map(|_| ())
        .map_err(|e| format!("model: {e}"))
}

/// The source's URL is judged as a catalog endpoint is, its size as a weight
/// file. Not in x0ne-sdk: the URL parser is x0ne-infer's (`registry`); the TD
/// judges the source again in its session config before any fetch.
#[cfg(not(x0ne_sdk))]
fn check_sealed_source(
    source: Option<&crate::cloud_config_types::SealedSource>,
) -> Result<(), String> {
    if let Some(src) = source {
        crate::registry::check_source_url(&src.url)
            .map_err(|e| format!("sealed_source.url: {e}"))?;
        if src.size == 0 || src.size > crate::fsread::WEIGHTS_CAP {
            return Err(format!(
                "sealed_source.size {} outside 1..={}",
                src.size,
                crate::fsread::WEIGHTS_CAP
            ));
        }
    }
    Ok(())
}

/// The owner's yes or no to `seen`, after the verdict's yes, at `now_unix`.
/// Every no is [`EXIT_POLICY`] with its reason (x0ne-infer's
/// `ReleasePolicy::judge` makes it a `remote_verify::Refusal`).
pub(crate) fn judge(
    policy: &ReleasePolicy,
    seen: &Observed,
    now_unix: u64,
) -> Result<(), (i32, String)> {
    let no = |reason: String| {
        (
            EXIT_POLICY,
            format!("the model owner's key policy: {reason}"),
        )
    };
    if now_unix >= policy.not_after_unix {
        return Err(no(format!("expired at {} (unix)", policy.not_after_unix)));
    }
    if seen.model != policy.model {
        return Err(no(format!(
            "the session's base model is {:?}, the policy's is {:?}",
            seen.model, policy.model
        )));
    }
    if seen.sealed_sha256.as_deref() != Some(policy.sealed_sha256.as_str()) {
        return Err(no(format!(
            "the session's sealed file is {:?}, the policy's is {}",
            seen.sealed_sha256, policy.sealed_sha256
        )));
    }
    let (mrtd, rtmr1, rtmr2) = (hex(&seen.mrtd), hex(&seen.rtmr1), hex(&seen.rtmr2));
    let rtmr0 = hex(&seen.rtmr0);
    let rtmr0_as_pinned = |i: &ImagePin| match i.rtmr0.as_deref() {
        None => true,
        Some(RTMR0_GCE_ENDORSED) => seen.rtmr0_pinned,
        Some(value) => value == rtmr0,
    };
    if !policy
        .images
        .iter()
        .any(|i| i.mrtd == mrtd && i.rtmr1 == rtmr1 && i.rtmr2 == rtmr2 && rtmr0_as_pinned(i))
    {
        return Err(no(format!(
            "the TD's image (MRTD {mrtd}, RTMR1 {rtmr1}, RTMR2 {rtmr2}, RTMR0 {rtmr0}{}) is \
             not one the policy names",
            if seen.rtmr0_pinned {
                " pinned to the endorsed firmware"
            } else {
                " not pinned"
            }
        )));
    }
    if !policy.tcb.contains(&seen.tcb_platform) {
        return Err(no(format!(
            "platform TCB {:?} is not one of {:?}",
            seen.tcb_platform, policy.tcb
        )));
    }
    if policy.require_gpu && seen.gpu_count == 0 {
        return Err(no(
            "no GPU attested in CC mode, and the policy requires one".into(),
        ));
    }
    Ok(())
}

// -- One code for the relay and the model owner's SDK ------------------------
//
// The relay (`remote_verify::TdxSessionCheck::verify_recipient`,
// `model_key::OwnerKey`) and x0ne-sdk (`model_key.rs` there) check the
// recipient and wrap the key with the functions below, so that a model key
// wrapped by either opens in the TD under the same conditions.

impl Grant {
    /// The grant `policy` gives, for the served digest the TD's session
    /// config must name (`digest_hex`, 64 lowercase hex characters, refused
    /// otherwise): the relay computes it from x0ne-infer's catalog
    /// (`OwnerKey::grant`), the model owner's SDK takes the owner's.
    /// `policy_sha256`: SHA-256 of the policy file's exact bytes.
    pub(crate) fn of(
        policy: &ReleasePolicy,
        policy_sha256: &[u8; 32],
        digest_hex: &str,
    ) -> Result<Self, String> {
        if !is_hex(digest_hex, 64) {
            return Err("the served digest: 64 lowercase hex characters expected".into());
        }
        Ok(Grant {
            schema: GRANT_SCHEMA.into(),
            model: policy.model.clone(),
            sealed_sha256: policy.sealed_sha256.clone(),
            digest_hex: digest_hex.into(),
            not_after_unix: policy.not_after_unix,
            policy_sha256: hex(policy_sha256),
        })
    }
}

/// SHA-256 of a policy file's exact bytes, as the grant names it.
pub(crate) fn policy_sha256(policy_bytes: &[u8]) -> [u8; 32] {
    sha2::Sha256::digest(policy_bytes).into()
}

/// The model key wrapped for the TD `binding` names: HPKE to its `kem_pk`,
/// `info` the binding's fields, `aad` the grant's exact bytes. `ikm_e`: 32
/// fresh random bytes, the caller's.
pub(crate) fn wrap_key(
    key: &[u8; 32],
    binding: &RecipientBinding,
    grant: &Grant,
    ikm_e: &[u8; 32],
) -> Result<Wrapped, String> {
    let grant_bytes = serde_json::to_vec(grant).map_err(|e| e.to_string())?;
    let (enc, ct) = key_hpke::seal(
        &binding.kem_pk,
        &binding.hpke_info(),
        &grant_bytes,
        &key[..],
        ikm_e,
    )
    .map_err(|e| e.to_string())?;
    Ok(Wrapped {
        schema: WRAPPED_SCHEMA.into(),
        release_nonce_hex: hex(&binding.release_nonce),
        enc_hex: hex(&enc),
        grant_b64: base64::engine::general_purpose::STANDARD.encode(&grant_bytes),
        ct_hex: hex(&ct),
    })
}

/// What a verified key document established about its TD, which the
/// recipient quote is held to: its platform (the PCK's SHA-256), its
/// quoting enclave (the QE report Intel's QE identity was judged on), its
/// quote up to `report_data` (header and TD report body: the TD and its
/// TCB), and the session's key, the SHA-256 of its TLS SPKI and of its
/// config, as the document's quote bound them.
pub(crate) struct Accepted<'a> {
    pub(crate) pck_sha256_hex: &'a str,
    /// Built by `tcb::judge_live` alone: an `Accepted` stands on a judged
    /// document.
    pub(crate) qe: &'a crate::tcb::JudgedQe,
    pub(crate) quote_prefix: &'a [u8],
    pub(crate) session_pubkey: [u8; 32],
    pub(crate) tls_spki_sha256: [u8; 32],
    pub(crate) config_sha256: [u8; 32],
}

/// The recipient quote for `release_nonce`: the same TD, platform and
/// quoting enclave as the accepted document's, under the Intel root `anchor`
/// at `now_unix`, over THIS release, THIS session and the X25519 key it
/// names. What it returns is what the model key may be wrapped to. Every no
/// is a code and a reason: 88 channel not bound, 65 quote.
pub(crate) fn verify_recipient(
    accepted: &Accepted<'_>,
    doc: &RecipientDoc,
    release_nonce: &[u8; 32],
    anchor: &crate::pcs::TrustAnchor,
    now_unix: u64,
) -> Result<RecipientBinding, (i32, String)> {
    if doc.schema != RECIPIENT_SCHEMA {
        return Err((
            88,
            format!(
                "recipient schema {:?}, expected {:?}",
                doc.schema, RECIPIENT_SCHEMA
            ),
        ));
    }
    if doc.suite != key_hpke::SUITE {
        return Err((88, format!("recipient suite {:?}", doc.suite)));
    }
    if doc.release_nonce_hex != hex(release_nonce) {
        return Err((
            88,
            "the recipient quote answers another release nonce: a replay".into(),
        ));
    }
    let kem_pk = crate::cloud_config::unhex::<32>(&doc.kem_pk_hex)
        .map_err(|e| (88, format!("recipient kem_pk_hex: {e}")))?;
    let quote = base64::engine::general_purpose::STANDARD
        .decode(&doc.quote_b64)
        .map_err(|e| (65, format!("recipient quote_b64: base64: {e}")))?;
    let chain = crate::pcs::verify_tdx_chain(&quote, anchor, now_unix)
        .map_err(|e| (65, format!("recipient TDX quote: {e}")))?;
    if chain.pck_sha256_hex != accepted.pck_sha256_hex {
        return Err((
            88,
            "the recipient quote comes from another platform than the document's".into(),
        ));
    }
    // SECURITY: the PCK signs the report of an enclave; which enclave is in
    // that report. The document's was judged against Intel's QE identity, and
    // the quote a key is wrapped on must be signed by the same one.
    accepted.qe.holds(&quote).map_err(|e| {
        (
            88,
            format!(
                "the recipient quote comes from another quoting enclave than the document's: {e}"
            ),
        )
    })?;
    if quote.get(..TDX_QUOTE_REPORT_DATA_AT) != Some(accepted.quote_prefix) {
        return Err((
            88,
            "the recipient quote reports another TD or TCB than the document's".into(),
        ));
    }
    let binding = RecipientBinding::from_parts(
        *release_nonce,
        kem_pk,
        accepted.session_pubkey,
        accepted.tls_spki_sha256,
        accepted.config_sha256,
    );
    if !binding.matches(&chain.report_data) {
        return Err((
            88,
            "the recipient quote does not bind this release, this session and the key it names: replayed or substituted".into(),
        ));
    }
    Ok(binding)
}

// Not when compiled into x0ne-sdk (its build.rs sets `x0ne_sdk`): the
// session's binding (`binding.rs`) is x0ne-infer's.
#[cfg(all(test, not(x0ne_sdk)))]
pub(crate) mod tests {
    use super::*;
    use crate::binding::{BindingV2, SessionIdentity};

    /// The five fields of the fixed vectors, in `from_parts` order: 0x01 to
    /// 0x05, 32 bytes each.
    pub(crate) const VECTOR_FIELDS: [[u8; 32]; 5] = [[1; 32], [2; 32], [3; 32], [4; 32], [5; 32]];
    /// `tdx_report_data` of [`VECTOR_FIELDS`]: SHA-512 of [`CONTEXT`] and the
    /// fields, computed apart from this code (Python's hashlib, 2026-11-20).
    pub(crate) const VECTOR_REPORT_DATA_HEX: &str = concat!(
        "67e2d52834610672c21c0f57f1df2a2bf1633a9e76effbec995516e319b44e68",
        "1af2740799389b5d4fa277594001314831ef9ba5770973d55100f7c27cfa296b",
    );
    /// `hpke_info` of [`VECTOR_FIELDS`]: [`INFO_DOMAIN`] (its final NUL
    /// included), then the fields.
    pub(crate) const VECTOR_HPKE_INFO_HEX: &str = concat!(
        "78306e652d696e6665722f6d6f64656c2d6b65792f76312f68706b6500",
        "0101010101010101010101010101010101010101010101010101010101010101",
        "0202020202020202020202020202020202020202020202020202020202020202",
        "0303030303030303030303030303030303030303030303030303030303030303",
        "0404040404040404040404040404040404040404040404040404040404040404",
        "0505050505050505050505050505050505050505050505050505050505050505",
    );

    /// What a TD and a model owner compute apart is these bytes, whichever
    /// build computes them: x0ne-sdk's copy of this file is held to the same
    /// vectors in `e2e_sdk_tests`.
    #[test]
    fn the_recipient_binding_has_fixed_vectors() {
        let [n, k, s, t, c] = VECTOR_FIELDS;
        let b = RecipientBinding::from_parts(n, k, s, t, c);
        assert_eq!(hex(&b.tdx_report_data()), VECTOR_REPORT_DATA_HEX);
        assert_eq!(hex(&b.hpke_info()), VECTOR_HPKE_INFO_HEX);
    }

    /// x0ne-sdk has no `BindingV2`: it builds the binding from the fields of
    /// the key document it verified. Five distinct fields, so any two
    /// swapped in `from_parts` give another binding.
    #[test]
    fn from_parts_equals_of() {
        let id = SessionIdentity::generate([7u8; 32], [9u8; 32]);
        let s = BindingV2::of(&id, [0x11; 32], [0x22; 32]);
        let (n, k) = ([0x55; 32], [0x66; 32]);
        let fields = [n, k, s.session_pubkey, s.tls_spki_sha256, s.config_sha256];
        for (i, a) in fields.iter().enumerate() {
            for b in &fields[i + 1..] {
                assert_ne!(a, b, "two fields of the fixture are equal");
            }
        }
        let b = RecipientBinding::from_parts(
            n,
            k,
            s.session_pubkey,
            s.tls_spki_sha256,
            s.config_sha256,
        );
        assert_eq!(b, RecipientBinding::of(&s, n, k));
        assert_eq!(
            b.tdx_report_data(),
            RecipientBinding::of(&s, n, k).tdx_report_data()
        );
    }
}
