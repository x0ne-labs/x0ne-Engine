//! The deadlines of the evidence `verify_key` accepted, read in the bytes it accepted, in two
//! sets ([`Bounds`]):
//! - those `verify_key` holds the evidence to: past the earliest, a new verification of the same
//!   documents would be refused, so the key is neither reused nor sealed to
//!   ([`crate::proxy::evidence_until`]);
//! - those the policy chosen accepts past, rating or naming what went stale: past the earliest,
//!   the key is used for the requests of its own verification and reused for none
//!   ([`crate::proxy::valid_until`]).
//!
//! x0ne-sdk as of 2026-11-19 judges each of them against the time it is given and keeps none after the
//! verification, but the OCSP standings (`VerifiedKey::nras_revocation`). So each kind is read
//! here by one function, where `verify_key` reads it (x0ne-infer `pcs.rs`, `tcb.rs`,
//! `gce_endorsement.rs`, `nras.rs`, `nras_ocsp.rs`).
//!
//! Held to by `verify_key`, so they forbid any use:
//! - the notAfter of every certificate whose window it checks: the quote's PCK chain (the PCK,
//!   its CA, Intel's root); both certificates of each chain of the TCB info and of the QE
//!   identity the platform is accepted on; under `transparent`, the signer heading each chain of
//!   Intel's `early` collateral, which the root's CRL check verifies in its window; Google's
//!   endorsement signer; NVIDIA's NRAS signing leaf and its pinned intermediate, for every token;
//! - the nextUpdate of the TCB info and of the QE identity accepted on, of Intel's PCK CRL and of
//!   its root CA CRL; and the issue date of the first three (thisUpdate for the CRL) plus the
//!   collateral age the policy allows;
//! - under the OCSP mode `required`, for a verified `good` standing of the NRAS signing chain:
//!   its nextUpdate plus the clock skew `nras_ocsp` allows, and its thisUpdate plus the OCSP age
//!   the policy allows; and the notAfter of every certificate the stapled responses carry. The
//!   responder's certificate is among them, and `verify_key` holds it to its window, but it does
//!   not say which responder it accepted: so every one bounds the use.
//!
//! Accepted past, so they only stop the reuse:
//! - under `transparent`, the windows of Intel's `early` TCB info and QE identity (nextUpdate,
//!   issue date plus the age, the second certificate of their chains), which a verdict rates and
//!   names and never refuses on;
//! - for a verified `good` OCSP standing, its nextUpdate and its thisUpdate plus the age (under
//!   `transparent` a `good` gone stale is admitted, named), and under `transparent` the notAfter
//!   of every certificate the stapled responses carry.
//!
//! Not read: an OCSP standing other than `good` (admitted and named under `transparent`, refused
//! at the verification under `required`), the root CA CRL's age (not judged). The NRAS verdict's
//! `exp` and the session's end are read beside these ([`crate::release::nras_expiry_read`],
//! `session_config`).
//!
//! Nothing here verifies anything: the bytes are those `verify_key` accepted, read after it.
//! Every item is read on its own (a certificate, a date, a standing, a response), and every
//! deadline that reads is kept, whatever else does not. An item that does not read is named in
//! [`Bounds::unread`], by the name of its part only, never by what it holds, and is never taken
//! for an absent deadline: when its deadline would forbid use, the key is not used at all
//! ([`crate::proxy::evidence_until`]); else it is reused for none.

use serde_json::Value;
use x0ne_sdk::{NrasOcspMode, TcbMode};

/// The clock skew `nras_ocsp` allows past an OCSP response's nextUpdate (x0ne-infer `nras.rs`
/// `CLOCK_SKEW_SECS`, read at `nras_ocsp.rs` `verify_response`): not exported by x0ne-sdk.
pub const OCSP_CLOCK_SKEW_SECS: u64 = 300;

/// A deadline of a verification's evidence, and what it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deadline {
    pub at_unix: u64,
    pub what: String,
}

/// An item of the evidence whose deadline did not read: the name of its part, never what it
/// holds, which no log and no answer repeats.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unread {
    /// The part, and the item in it when it has several: `the PCK CRL: nextUpdate`, `the OCSP of
    /// the NRAS signing chain: standing 2`.
    pub part: String,
    /// True when the deadline that did not read is one `verify_key` holds the evidence to: the
    /// key is then not used at all. False: it is used for the requests of its verification and
    /// reused for none.
    pub forbids_use: bool,
}

/// The deadlines of one verification's evidence, in their two sets, and what did not read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Bounds {
    /// The earliest deadline `verify_key` holds the evidence to, of those that read: past it,
    /// the key is not used.
    pub use_until: Option<Deadline>,
    /// The earliest deadline the policy accepts past, of those that read: past it, the key is
    /// not reused.
    pub reuse_until: Option<Deadline>,
    /// Each item whose deadline did not read, once.
    pub unread: Vec<Unread>,
}

/// What the policy `verify_key` ran under says of the deadlines: which collateral the platform is
/// accepted on, how OCSP is judged, how old collateral and an OCSP response may be; and the OCSP
/// standings the verified key names (`VerifiedKey::nras_revocation`).
pub struct Judged<'a> {
    pub tcb_mode: TcbMode,
    pub ocsp_mode: NrasOcspMode,
    pub max_collateral_age_secs: u64,
    pub ocsp_max_age_secs: u64,
    pub nras_revocation: &'a [String],
}

impl<'a> Judged<'a> {
    /// What `policy` says, and the standings a key verified under it names.
    pub fn of(policy: &x0ne_sdk::attest::Policy, nras_revocation: &'a [String]) -> Self {
        Judged {
            tcb_mode: policy.tcb_mode,
            ocsp_mode: policy.nras_ocsp.mode,
            max_collateral_age_secs: policy.max_collateral_age_secs,
            ocsp_max_age_secs: policy.nras_ocsp.max_age_secs,
            nras_revocation,
        }
    }
}

/// The earliest of the deadlines seen, and what it is.
#[derive(Default)]
struct Earliest(Option<Deadline>);

impl Earliest {
    fn at(&mut self, at_unix: u64, what: impl Into<String>) {
        if self.0.as_ref().is_none_or(|e| at_unix < e.at_unix) {
            self.0 = Some(Deadline {
                at_unix,
                what: what.into(),
            });
        }
    }
}

/// The two sets, and what did not read, as they are read.
#[derive(Default)]
struct Sets {
    forbid: Earliest,
    reuse: Earliest,
    unread: Vec<Unread>,
}

impl Sets {
    /// `part` did not read: named once, forbidding use when any of its deadlines would.
    fn unread(&mut self, part: impl Into<String>, forbids_use: bool) {
        let part = part.into();
        match self.unread.iter_mut().find(|u| u.part == part) {
            Some(u) => u.forbids_use |= forbids_use,
            None => self.unread.push(Unread { part, forbids_use }),
        }
    }

    /// The deadline `read` gave, into the set that forbids use (`forbids`) or into the one that
    /// stops the reuse, as `what`; or `part` named, when it did not read.
    fn at(&mut self, forbids: bool, part: &str, read: Result<u64, String>, what: &str) {
        match read {
            Ok(at) if forbids => self.forbid.at(at, what),
            Ok(at) => self.reuse.at(at, what),
            Err(_) => self.unread(part, forbids),
        }
    }
}

/// The deadlines of a key document and its collateral, both as `verify_key` accepted them, as
/// the relay serves them (`/v2/e2e/key`, `/v2/e2e/collateral`). Each item is read on its own:
/// one that does not read is named, and the others' deadlines are kept.
pub fn evidence_bounds(doc: &Value, collateral: &Value, judged: &Judged<'_>) -> Bounds {
    let mut sets = Sets::default();
    pck_chain(&mut sets, doc);
    for (body, chain, key) in accepted_collateral(judged.tcb_mode) {
        pcs_body(&mut sets, collateral, judged, body, key, true);
        pcs_chain(&mut sets, collateral, chain, true);
    }
    if judged.tcb_mode == TcbMode::Transparent {
        early_collateral(&mut sets, collateral, judged);
    }
    pck_crl(&mut sets, collateral, judged);
    root_crl(&mut sets, collateral);
    gce(&mut sets, collateral);
    nras_chain(&mut sets, doc, collateral);
    ocsp(&mut sets, doc, judged);
    Bounds {
        use_until: sets.forbid.0,
        reuse_until: sets.reuse.0,
        unread: sets.unread,
    }
}

const EARLY: [&str; 4] = [
    "tcb_info",
    "tcb_info_chain_pem",
    "qe_identity",
    "qe_identity_chain_pem",
];
const STANDARD: [&str; 4] = [
    "tcb_info_standard",
    "tcb_info_standard_chain_pem",
    "qe_identity_standard",
    "qe_identity_standard_chain_pem",
];

/// The TCB info and the QE identity the platform is accepted on: `early` under strict,
/// `standard` under transparent. Body, chain, and the object the body signs.
fn accepted_collateral(mode: TcbMode) -> [(&'static str, &'static str, &'static str); 2] {
    let [tcb, tcb_chain, qe, qe_chain] = match mode {
        TcbMode::Strict => EARLY,
        TcbMode::Transparent => STANDARD,
    };
    [
        (tcb, tcb_chain, "tcbInfo"),
        (qe, qe_chain, "enclaveIdentity"),
    ]
}

/// The quote's PCK chain: three certificates, each window checked.
fn pck_chain(sets: &mut Sets, doc: &Value) {
    const PART: &str = "the quote's PCK chain";
    let read = || -> Result<Vec<Vec<u8>>, String> {
        let quote = base64_std(field(doc, "quote_b64")?).ok_or("quote_b64: not base64")?;
        pem_certificates(quote_pck_chain(&quote)?)
    };
    let Ok(chain) = read() else {
        return sets.unread(PART, true);
    };
    if chain.len() != 3 {
        sets.unread(PART, true);
    }
    let names = ["the PCK", "the PCK's CA", "Intel's root"];
    for (i, der) in chain.iter().enumerate() {
        let name = names
            .get(i)
            .copied()
            .unwrap_or("a certificate past the third");
        let what = format!("{name}: notAfter");
        sets.at(true, &format!("{PART}: {name}"), cert_not_after(der), &what);
    }
}

/// A TCB info or a QE identity: its nextUpdate, and its issue date plus the collateral age
/// allowed. Into the set that forbids use when the platform is accepted on it (`accepted`),
/// into the set that stops the reuse when it is only rated.
fn pcs_body(
    sets: &mut Sets,
    collateral: &Value,
    judged: &Judged<'_>,
    body: &str,
    key: &str,
    accepted: bool,
) {
    let Ok((issued, next)) = field(collateral, body).and_then(|b| pcs_dates(b, key)) else {
        return sets.unread(body, accepted);
    };
    let what = format!("{body}: nextUpdate");
    sets.at(accepted, &what, next, &what);
    let age = judged.max_collateral_age_secs;
    sets.at(
        accepted,
        &format!("{body}: issueDate"),
        issued.map(|at| at.saturating_add(age)),
        &format!("{body}: issueDate and the collateral age allowed"),
    );
}

/// The chain of a TCB info or of a QE identity: its two certificates, into the set that forbids
/// use when the platform is accepted on it (`accepted`).
fn pcs_chain(sets: &mut Sets, collateral: &Value, chain: &str, accepted: bool) {
    let Ok(certs) = field(collateral, chain).and_then(|c| pem_certificates(c.as_bytes())) else {
        return sets.unread(chain, accepted);
    };
    if certs.len() != 2 {
        sets.unread(chain, accepted);
    }
    let what = format!("{chain}: notAfter");
    for (i, der) in certs.iter().enumerate() {
        let part = format!("{chain}: certificate {}", i + 1);
        sets.at(accepted, &part, cert_not_after(der), &what);
    }
}

/// Under transparent, Intel's `early` TCB info and QE identity when the relay sent them: the
/// signer heading each chain, which the root's CRL check verifies in its window, forbids use;
/// the rest is rated, never refused on, and stops the reuse.
fn early_collateral(sets: &mut Sets, collateral: &Value, judged: &Judged<'_>) {
    match EARLY
        .iter()
        .map(|f| field(collateral, f))
        .collect::<Result<Vec<_>, _>>()
    {
        Err(_) => return sets.unread("Intel's early collateral", true),
        Ok(relayed) if relayed.iter().all(|v| v.is_empty()) => return,
        Ok(_) => {}
    }
    for chain in [EARLY[1], EARLY[3]] {
        let Ok(certs) = field(collateral, chain).and_then(|c| pem_certificates(c.as_bytes()))
        else {
            sets.unread(chain, true);
            continue;
        };
        if certs.len() != 2 {
            sets.unread(chain, false);
        }
        for (i, der) in certs.iter().enumerate() {
            if i == 0 {
                let what = format!("{chain}: its signer's notAfter");
                sets.at(
                    true,
                    &format!("{chain}: its signer"),
                    cert_not_after(der),
                    &what,
                );
            } else {
                let what = format!("{chain}: notAfter");
                let part = format!("{chain}: certificate {}", i + 1);
                sets.at(false, &part, cert_not_after(der), &what);
            }
        }
    }
    let [tcb, _, qe, _] = EARLY;
    pcs_body(sets, collateral, judged, tcb, "tcbInfo", false);
    pcs_body(sets, collateral, judged, qe, "enclaveIdentity", false);
}

/// Intel's PCK CRL: its nextUpdate, and its age, which the policy judges.
fn pck_crl(sets: &mut Sets, collateral: &Value, judged: &Judged<'_>) {
    const PART: &str = "the PCK CRL";
    let read = field(collateral, "pck_crl_der_b64")
        .and_then(|t| base64_std(t).ok_or_else(|| "pck_crl_der_b64: not base64".into()))
        .and_then(|crl| crl_times(&crl));
    let Ok((this_update, next_update)) = read else {
        return sets.unread(PART, true);
    };
    let next = "the PCK CRL: nextUpdate";
    sets.at(true, next, next_update, next);
    sets.at(
        true,
        "the PCK CRL: thisUpdate",
        this_update.map(|at| at.saturating_add(judged.max_collateral_age_secs)),
        "the PCK CRL: thisUpdate and the collateral age allowed",
    );
}

/// Intel's root CA CRL: its nextUpdate; its age is not judged.
fn root_crl(sets: &mut Sets, collateral: &Value) {
    const PART: &str = "the root CA CRL";
    let read = field(collateral, "root_ca_crl_der_b64")
        .and_then(|t| base64_std(t).ok_or_else(|| "root_ca_crl_der_b64: not base64".into()))
        .and_then(|crl| crl_times(&crl));
    let Ok((_, next_update)) = read else {
        return sets.unread(PART, true);
    };
    let next = "the root CA CRL: nextUpdate";
    sets.at(true, next, next_update, next);
}

/// Google's launch endorsement: its signer's window.
fn gce(sets: &mut Sets, collateral: &Value) {
    const PART: &str = "Google's endorsement";
    let read = field(collateral, "gce_endorsement_b64")
        .and_then(|t| base64_std(t).ok_or_else(|| "gce_endorsement_b64: not base64".into()))
        .and_then(|blob| gce_signer(&blob).and_then(cert_not_after));
    sets.at(true, PART, read, "Google's endorsement signer: notAfter");
}

/// NVIDIA's signing chain: the leaf and the intermediate of every token.
fn nras_chain(sets: &mut Sets, doc: &Value, collateral: &Value) {
    const PART: &str = "the NRAS signing chain";
    let tokens = match nras_signing_certificates(doc, collateral) {
        Err(_) => return sets.unread(PART, true),
        Ok(None) => return,
        Ok(Some(tokens)) => tokens,
    };
    for (i, token) in tokens.iter().enumerate() {
        let item = format!("{PART}: token {}", i + 1);
        let Ok(certs) = token else {
            sets.unread(item, true);
            continue;
        };
        for (j, der) in certs.iter().enumerate() {
            let part = format!("{item}, x5c[{j}]");
            sets.at(
                true,
                &part,
                cert_not_after(der),
                "the NRAS signing chain: notAfter",
            );
        }
    }
}

/// What OCSP said of the NRAS signing chain. A verified `good` standing: under `required`,
/// `verify_key` holds it to its window (nextUpdate plus the skew, thisUpdate plus the age);
/// under both modes, the reuse stops at its nextUpdate and at its age. Each certificate a
/// stapled response carries: under `required` it bounds the use (which responder was accepted
/// is not said), under `transparent` the reuse. A standing or a response that does not read is
/// named on its own, and forbids use under `required`.
fn ocsp(sets: &mut Sets, doc: &Value, judged: &Judged<'_>) {
    const PART: &str = "the OCSP of the NRAS signing chain";
    let what = "an OCSP good of the NRAS signing chain";
    let required = judged.ocsp_mode == NrasOcspMode::Required;
    let age = judged.ocsp_max_age_secs;
    let (current, unread) = ocsp_good_until(judged.nras_revocation, age, 0);
    for item in unread {
        sets.unread(format!("{PART}: {item}"), required);
    }
    if let Some(current) = current {
        sets.reuse.at(current, what);
    }
    if required {
        if let (Some(held), _) = ocsp_good_until(judged.nras_revocation, age, OCSP_CLOCK_SKEW_SECS)
        {
            sets.forbid.at(held, what);
        }
    }
    let stapled = match doc.get("nras_ocsp") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(list)) => list.as_slice(),
        Some(_) => return sets.unread(format!("{PART}: nras_ocsp"), required),
    };
    for (i, response) in stapled.iter().enumerate() {
        let item = format!("{PART}: response {}", i + 1);
        let Some(der) = response.as_str().and_then(base64_std) else {
            sets.unread(item, required);
            continue;
        };
        let Ok(certs) = ocsp_certificates(&der) else {
            sets.unread(item, required);
            continue;
        };
        for (j, cert) in certs.iter().enumerate() {
            sets.at(
                required,
                &format!("{item}, certificate {}", j + 1),
                cert_not_after(cert),
                "a certificate of a stapled OCSP response: notAfter",
            );
        }
    }
}

/// A text field of the key document or of the collateral.
fn field<'a>(v: &'a Value, name: &str) -> Result<&'a str, String> {
    v.get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{name}: not a string"))
}

// ── DER ──────────────────────────────────────────────────────────────────────

const SEQUENCE: u8 = 0x30;
const INTEGER: u8 = 0x02;
const UTC_TIME: u8 = 0x17;
const GENERALIZED_TIME: u8 = 0x18;

/// One DER element: its tag, its content, what follows. Low tag numbers, definite lengths of at
/// most four bytes: what a certificate or a CRL is written with up to its times.
fn tlv(der: &[u8]) -> Result<(u8, &[u8], &[u8]), String> {
    let truncated = || "DER: truncated".to_string();
    let (&tag, rest) = der.split_first().ok_or_else(truncated)?;
    if tag & 0x1f == 0x1f {
        return Err("DER: a high tag number".into());
    }
    let (&first, rest) = rest.split_first().ok_or_else(truncated)?;
    let (len, rest) = if first < 0x80 {
        (usize::from(first), rest)
    } else {
        let n = usize::from(first & 0x7f);
        if n == 0 || n > 4 {
            return Err("DER: an indefinite or overlong length".into());
        }
        let (bytes, rest) = rest.split_at_checked(n).ok_or_else(truncated)?;
        let len = bytes.iter().fold(0usize, |l, b| (l << 8) | usize::from(*b));
        (len, rest)
    };
    let (content, after) = rest.split_at_checked(len).ok_or_else(truncated)?;
    Ok((tag, content, after))
}

/// [`tlv`], of the tag expected.
fn tlv_of<'a>(der: &'a [u8], tag: u8, what: &str) -> Result<(&'a [u8], &'a [u8]), String> {
    match tlv(der)? {
        (t, content, after) if t == tag => Ok((content, after)),
        (t, _, _) => Err(format!("DER: {what} has tag {t:#04x}, not {tag:#04x}")),
    }
}

/// An X.509 `Time` at the start of `der`: UTCTime (`YYMMDDHHMMSSZ`, years 1950 to 2049) or
/// GeneralizedTime (`YYYYMMDDHHMMSSZ`), as RFC 5280 (4.1.2.5) writes them. And what follows.
fn asn1_time(der: &[u8]) -> Result<(u64, &[u8]), String> {
    let (tag, content, after) = tlv(der)?;
    let text = std::str::from_utf8(content)
        .ok()
        .filter(|t| t.is_ascii())
        .ok_or("DER: a time that is not ASCII")?;
    let digits = |r: std::ops::Range<usize>| -> Result<i64, String> {
        text.get(r)
            .filter(|d| d.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|d| d.parse().ok())
            .ok_or_else(|| format!("DER: time {text:?}"))
    };
    let (year, rest) = match (tag, text.len()) {
        (UTC_TIME, 13) => {
            let yy = digits(0..2)?;
            (if yy < 50 { 2000 + yy } else { 1900 + yy }, 2)
        }
        (GENERALIZED_TIME, 15) => (digits(0..4)?, 4),
        _ => return Err(format!("DER: time {text:?} of tag {tag:#04x}")),
    };
    if !text.ends_with('Z') {
        return Err(format!("DER: time {text:?} is not UTC"));
    }
    let n = |i: usize| digits(rest + i..rest + i + 2);
    let unix = civil_unix(year, n(0)?, n(2)?, n(4)?, n(6)?, n(8)?)
        .ok_or_else(|| format!("DER: time {text:?}"))?;
    Ok((unix, after))
}

/// Seconds since the epoch of a UTC civil time; `None` out of range or before 1970.
fn civil_unix(y: i64, mo: i64, d: i64, h: i64, mi: i64, s: i64) -> Option<u64> {
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || s > 60 {
        return None;
    }
    let days = crate::time::days_from_civil(y, mo as u32, d as u32);
    u64::try_from(days * 86_400 + h * 3600 + mi * 60 + s).ok()
}

/// The notAfter of a certificate (DER), as RFC 5280 (4.1) places it in its `TBSCertificate`:
/// after the optional version, the serial number, the signature algorithm and the issuer, the
/// second time of the validity.
pub fn cert_not_after(der: &[u8]) -> Result<u64, String> {
    let (cert, _) = tlv_of(der, SEQUENCE, "a certificate")?;
    let (tbs, _) = tlv_of(cert, SEQUENCE, "a TBSCertificate")?;
    let tbs = match tlv(tbs)? {
        (0xa0, _, after) => after,
        _ => tbs,
    };
    let (_, tbs) = tlv_of(tbs, INTEGER, "the serial number")?;
    let (_, tbs) = tlv_of(tbs, SEQUENCE, "the signature algorithm")?;
    let (_, tbs) = tlv_of(tbs, SEQUENCE, "the issuer")?;
    let (validity, _) = tlv_of(tbs, SEQUENCE, "the validity")?;
    let (_, rest) = asn1_time(validity)?;
    Ok(asn1_time(rest)?.0)
}

/// The thisUpdate and the nextUpdate of a CRL (DER), as RFC 5280 (5.1) places them in its
/// `TBSCertList`, after the optional version, the signature algorithm and the issuer. A CRL
/// without nextUpdate is an error: `verify_key` refuses one.
pub fn crl_window(der: &[u8]) -> Result<(u64, u64), String> {
    let (this_update, next_update) = crl_times(der)?;
    Ok((this_update?, next_update?))
}

/// Two times of one document, each read on its own: one that does not read takes nothing from
/// the other.
type TwoTimes = (Result<u64, String>, Result<u64, String>);

/// [`crl_window`], each time read on its own: one that does not read takes nothing from the
/// other. `Err` when the CRL does not read up to its thisUpdate.
fn crl_times(der: &[u8]) -> Result<TwoTimes, String> {
    let (list, _) = tlv_of(der, SEQUENCE, "a CRL")?;
    let (tbs, _) = tlv_of(list, SEQUENCE, "a TBSCertList")?;
    let tbs = match tlv(tbs)? {
        (INTEGER, _, after) => after,
        _ => tbs,
    };
    let (_, tbs) = tlv_of(tbs, SEQUENCE, "the signature algorithm")?;
    let (_, tbs) = tlv_of(tbs, SEQUENCE, "the issuer")?;
    let (_, _, after_this) = tlv(tbs)?;
    let this_update = asn1_time(tbs).map(|(at, _)| at);
    let next_update = asn1_time(after_this)
        .map(|(at, _)| at)
        .map_err(|e| format!("the CRL's nextUpdate: {e}"));
    Ok((this_update, next_update))
}

// ── PEM and base64 ───────────────────────────────────────────────────────────

/// Base64 of RFC 4648, with or without its padding (`url`: the URL-safe alphabet). `None` for
/// anything else.
pub(crate) fn base64_decode(text: &str, url: bool) -> Option<Vec<u8>> {
    let body = text.trim_end_matches('=');
    let padding = text.len() - body.len();
    if padding > 2 || (padding > 0 && !text.len().is_multiple_of(4)) || body.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    let (mut bits, mut held) = (0u32, 0u32);
    for b in body.bytes() {
        let six = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'-' if url => 62,
            b'_' if url => 63,
            b'+' if !url => 62,
            b'/' if !url => 63,
            _ => return None,
        };
        bits = (bits << 6) | u32::from(six);
        held += 6;
        if held >= 8 {
            held -= 8;
            out.push((bits >> held) as u8);
            bits &= (1 << held) - 1;
        }
    }
    Some(out)
}

/// [`base64_decode`], the standard alphabet: the collateral's DER fields, the quote, PEM bodies,
/// a JWKS `x5c`.
fn base64_std(text: &str) -> Option<Vec<u8>> {
    base64_decode(text, false)
}

/// The certificates of a PEM text, in order (DER). Bytes outside the blocks, as the NUL that
/// ends a quote's PCK chain, are not read; a block of another kind is an error.
pub fn pem_certificates(pem: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    const BEGIN: &str = "-----BEGIN CERTIFICATE-----";
    const END: &str = "-----END CERTIFICATE-----";
    let text = std::str::from_utf8(pem).map_err(|_| "PEM: not UTF-8".to_string())?;
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find("-----BEGIN ") {
        let body = rest[i..]
            .strip_prefix(BEGIN)
            .ok_or("PEM: a block other than a certificate")?;
        let end = body.find(END).ok_or("PEM: a certificate without its end")?;
        let b64: String = body[..end]
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        out.push(base64_std(&b64).ok_or("PEM: a certificate that is not base64")?);
        rest = &body[end + END.len()..];
    }
    if out.is_empty() {
        return Err("PEM: no certificate".into());
    }
    Ok(out)
}

// ── Intel ────────────────────────────────────────────────────────────────────

/// The PCK chain (PEM) a TD Quote v4 carries, where `pcs::parse_sig_section` reads it: after the
/// signed header and body (632 bytes), the signature data's length, the quote's signature, the
/// attestation key, certification data of type 6 (its size, the QE report, its signature, the QE
/// authentication data), then inner certification data of type 5 and its size.
pub fn quote_pck_chain(quote: &[u8]) -> Result<&[u8], String> {
    const SIGNED: usize = 632;
    let mut at = SIGNED;
    let mut take = |n: usize, what: &str| -> Result<&[u8], String> {
        let s = at
            .checked_add(n)
            .and_then(|end| quote.get(at..end))
            .ok_or_else(|| format!("the quote: {what}: need {n} bytes at {at}"))?;
        at += n;
        Ok(s)
    };
    let le = |b: &[u8]| {
        b.iter()
            .rev()
            .fold(0usize, |n, x| (n << 8) | usize::from(*x))
    };
    take(4, "the signature data's length")?;
    take(64 + 64, "the signature and the attestation key")?;
    if le(take(2, "the certification data's type")?) != 6 {
        return Err("the quote: certification data not of type 6".into());
    }
    take(4 + 384 + 64, "the QE report and its signature")?;
    let auth = le(take(2, "the QE authentication data's size")?);
    take(auth, "the QE authentication data")?;
    if le(take(2, "the inner certification data's type")?) != 5 {
        return Err("the quote: inner certification data not of type 5 (PCK chain)".into());
    }
    let len = le(take(4, "the PCK chain's size")?);
    take(len, "the PCK chain")
}

/// The issueDate and the nextUpdate of Intel's TCB info (`tcbInfo`) or QE identity
/// (`enclaveIdentity`), as PCS writes them (`YYYY-MM-DDTHH:MM:SSZ`), in the object `verify_key`
/// read its verdict from.
pub fn pcs_window(body: &str, key: &str) -> Result<(u64, u64), String> {
    let (issued, next) = pcs_dates(body, key)?;
    Ok((issued?, next?))
}

/// [`pcs_window`], each date read on its own. `Err` when the body is not JSON.
fn pcs_dates(body: &str, key: &str) -> Result<TwoTimes, String> {
    let v: Value = serde_json::from_str(body).map_err(|e| format!("{key}: {e}"))?;
    let date = |name: &str| {
        v[key][name]
            .as_str()
            .and_then(pcs_date)
            .ok_or_else(|| format!("{key}: {name} does not read"))
    };
    Ok((date("issueDate"), date("nextUpdate")))
}

/// `YYYY-MM-DDTHH:MM:SSZ`, the one form `tcb::date_unix` reads.
fn pcs_date(s: &str) -> Option<u64> {
    let b = s.as_bytes();
    if b.len() != 20 || !s.is_ascii() || b[4] != b'-' || b[7] != b'-' || b[10] != b'T' {
        return None;
    }
    if b[13] != b':' || b[16] != b':' || b[19] != b'Z' {
        return None;
    }
    let n = |r: std::ops::Range<usize>| -> Option<i64> {
        s.get(r)
            .filter(|d| d.bytes().all(|b| b.is_ascii_digit()))?
            .parse()
            .ok()
    };
    civil_unix(
        n(0..4)?,
        n(5..7)?,
        n(8..10)?,
        n(11..13)?,
        n(14..16)?,
        n(17..19)?,
    )
}

// ── Google ───────────────────────────────────────────────────────────────────

/// The signer certificate (DER) of Google's launch endorsement, where `gce_endorsement::verify`
/// reads it: field 4 of the `VMGoldenMeasurement` that is field 1 of the `VMLaunchEndorsement`,
/// the last of each when repeated.
pub fn gce_signer(blob: &[u8]) -> Result<&[u8], String> {
    let golden = last_bytes_field(blob, 1)
        .map_err(|e| format!("Google's endorsement: {e}"))?
        .ok_or("Google's endorsement: no golden measurement")?;
    last_bytes_field(golden, 4)
        .map_err(|e| format!("Google's golden measurement: {e}"))?
        .ok_or_else(|| "Google's golden measurement: no signer certificate".into())
}

/// The last length-delimited field `n` of a protobuf message.
fn last_bytes_field(b: &[u8], n: u64) -> Result<Option<&[u8]>, String> {
    fn varint(b: &[u8], i: &mut usize) -> Result<u64, String> {
        let mut out = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *b.get(*i).ok_or("truncated varint")?;
            *i += 1;
            out |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(out);
            }
        }
        Err("varint longer than 64 bits".into())
    }
    let (mut i, mut found) = (0, None);
    while i < b.len() {
        let key = varint(b, &mut i)?;
        let skip = match key & 7 {
            0 => {
                varint(b, &mut i)?;
                0
            }
            1 => 8,
            2 => {
                let len = usize::try_from(varint(b, &mut i)?).map_err(|_| "length overflow")?;
                let end = i
                    .checked_add(len)
                    .filter(|e| *e <= b.len())
                    .ok_or("truncated bytes")?;
                if key >> 3 == n {
                    found = Some(&b[i..end]);
                }
                len
            }
            5 => 4,
            w => return Err(format!("wire type {w}")),
        };
        i = i
            .checked_add(skip)
            .filter(|e| *e <= b.len())
            .ok_or("truncated field")?;
    }
    Ok(found)
}

// ── NVIDIA ───────────────────────────────────────────────────────────────────

/// The certificates (DER) `verify_key` checked the window of for NVIDIA's verdict: for each
/// token of the NRAS answer, the JWKS key its header names, `x5c[0]` (the signing leaf) and
/// `x5c[1]` (the pinned intermediate). The answer and the JWKS are the document's, or the
/// collateral's for a TD that carries none (`checked_gpus`). `None` without GPU evidence.
pub fn nras_signing_chain(doc: &Value, collateral: &Value) -> Result<Option<Vec<Vec<u8>>>, String> {
    let Some(tokens) = nras_signing_certificates(doc, collateral)? else {
        return Ok(None);
    };
    let mut out = Vec::new();
    for certs in tokens {
        out.extend(certs?);
    }
    Ok(Some(out))
}

/// [`nras_signing_chain`], token by token: a token whose key does not read takes nothing from
/// the others. `Err` when the tokens or the JWKS do not read.
#[allow(clippy::type_complexity)]
fn nras_signing_certificates(
    doc: &Value,
    collateral: &Value,
) -> Result<Option<Vec<Result<Vec<Vec<u8>>, String>>>, String> {
    let Some(tokens) = crate::release::nras_tokens(doc, collateral)? else {
        return Ok(None);
    };
    let jwks = match doc.get("nras_answer").filter(|a| !a.is_null()) {
        Some(_) => &doc["nras_jwks"],
        None => &collateral["nras_jwks"],
    };
    let jwks: Value = serde_json::from_str(jwks.as_str().ok_or("nras_jwks: not a string")?)
        .map_err(|e| format!("nras_jwks: {e}"))?;
    let keys = jwks["keys"].as_array().ok_or("nras_jwks: no keys")?;
    let certificates = |token: &str| -> Result<Vec<Vec<u8>>, String> {
        let header = token
            .split('.')
            .next()
            .and_then(|h| base64_decode(h, true))
            .and_then(|h| serde_json::from_slice::<Value>(&h).ok())
            .ok_or("an NRAS token's header does not read")?;
        let kid = header["kid"].as_str().ok_or("an NRAS token names no kid")?;
        let key = keys
            .iter()
            .find(|k| k["kid"] == kid)
            .ok_or_else(|| format!("nras_jwks: no key {kid:?}"))?;
        (0..2)
            .map(|i| {
                key["x5c"][i]
                    .as_str()
                    .and_then(base64_std)
                    .ok_or_else(|| format!("nras_jwks: {kid:?}: x5c[{i}] does not read"))
            })
            .collect()
    };
    Ok(Some(tokens.iter().map(|t| certificates(t)).collect()))
}

/// Until when the verified `good` OCSP standings of the NRAS signing chain stay current: for
/// each, the earlier of its nextUpdate plus `skew_secs` and its thisUpdate plus `max_age_secs`
/// (`nras_ocsp`'s `OcspStanding` line: `<what> (serial <hex>): good (thisUpdate <n>,
/// nextUpdate <n>)`), the earliest of those that read; `None` when none that read is `good`.
/// Beside it, each standing that does not read, by its rank only (`standing 2`): it takes
/// nothing from the others, and what it says is not repeated.
pub fn ocsp_good_until(
    standings: &[String],
    max_age_secs: u64,
    skew_secs: u64,
) -> (Option<u64>, Vec<String>) {
    let (mut until, mut unread) = (None::<u64>, Vec::new());
    for (i, line) in standings.iter().enumerate() {
        match ocsp_standing(line, max_age_secs, skew_secs) {
            Some(None) => {}
            Some(Some(at)) => until = Some(until.map_or(at, |u| u.min(at))),
            None => unread.push(format!("standing {}", i + 1)),
        }
    }
    (until, unread)
}

/// One standing of [`ocsp_good_until`]: `Some(None)` when it is not `good`, `None` when it does
/// not read.
#[allow(clippy::option_option)] // Two outcomes apart: read and not good, and not read.
fn ocsp_standing(line: &str, max_age_secs: u64, skew_secs: u64) -> Option<Option<u64>> {
    // The serial is hex: the first `): ` after it ends the name.
    let i = line.find(" (serial ")?;
    let (_, status) = line[i..].split_once("): ")?;
    let Some(window) = status.strip_prefix("good (") else {
        return Some(None);
    };
    let (this, next) = window.strip_suffix(')')?.split_once(", ")?;
    let this: u64 = this.strip_prefix("thisUpdate ")?.parse().ok()?;
    let next: u64 = next.strip_prefix("nextUpdate ")?.parse().ok()?;
    Some(Some(
        next.saturating_add(skew_secs)
            .min(this.saturating_add(max_age_secs)),
    ))
}

/// The certificates (DER) an OCSP response carries (RFC 6960, 4.2.1): `OCSPResponse`, its
/// `responseBytes`, the `BasicOCSPResponse` they hold, its optional `certs`. A response whose
/// status is not `successful` carries none.
pub fn ocsp_certificates(der: &[u8]) -> Result<Vec<&[u8]>, String> {
    const ENUMERATED: u8 = 0x0a;
    const OCTET_STRING: u8 = 0x04;
    const BIT_STRING: u8 = 0x03;
    const OID: u8 = 0x06;
    let (response, _) = tlv_of(der, SEQUENCE, "an OCSP response")?;
    let (status, rest) = tlv_of(response, ENUMERATED, "the response status")?;
    if status != [0] {
        return Ok(Vec::new());
    }
    let (bytes, _) = tlv_of(rest, 0xa0, "the response bytes")?;
    let (bytes, _) = tlv_of(bytes, SEQUENCE, "the response bytes")?;
    let (_, bytes) = tlv_of(bytes, OID, "the response type")?;
    let (basic, _) = tlv_of(bytes, OCTET_STRING, "the response")?;
    let (basic, _) = tlv_of(basic, SEQUENCE, "a basic OCSP response")?;
    let (_, rest) = tlv_of(basic, SEQUENCE, "the response data")?;
    let (_, rest) = tlv_of(rest, SEQUENCE, "the signature algorithm")?;
    let (_, rest) = tlv_of(rest, BIT_STRING, "the signature")?;
    if rest.is_empty() {
        return Ok(Vec::new());
    }
    let (certs, _) = tlv_of(rest, 0xa0, "the certificates")?;
    let (mut list, _) = tlv_of(certs, SEQUENCE, "the certificates")?;
    let mut out = Vec::new();
    while !list.is_empty() {
        let (_, _, after) = tlv(list)?;
        out.push(&list[..list.len() - after.len()]);
        list = after;
    }
    Ok(out)
}
