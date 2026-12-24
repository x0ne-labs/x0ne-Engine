//! The deadlines of the evidence `verify_key` accepted (`x0ne_proxy::deadlines`), read where it
//! reads them: one reader per kind, each with its test, then every deadline in turn as the one
//! that binds, in its set: those that forbid any use, those that only stop the reuse. An item
//! that does not read is named by its part, never by what it holds, never taken for an absent
//! deadline, and the others' deadlines are kept; one that would forbid use makes the key used
//! for nothing. Then the bounds a key is held to through `proxy::Reuse`, read from its documents.

use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use x0ne_proxy::deadlines::{self, Bounds, Judged};
use x0ne_proxy::proxy::{
    self, Evidence, Fut, KeyRefusal, KeySource, Opener, Reuse, TdKey, Unsealed,
};
use x0ne_sdk::{NrasOcspMode, TcbMode};

/// 2026-11-26T00:00:00Z.
const T0: u64 = 1_795_651_200;
/// 2026-11-01T00:00:00Z: what the times of the test's certificates are counted from.
const NOV1: u64 = 1_793_491_200;
/// 2051-01-01T00:00:00Z: past 2049, a certificate's time is a GeneralizedTime.
const Y2051: u64 = 2_556_144_000;
const AGE: u64 = 86_400;
const OCSP_AGE: u64 = 43_200;
/// Earlier than any other deadline of [`Deadlines::default`].
const FIRST: u64 = T0 + 100;

/// `unix` as rcgen writes a time (its type is the `time` crate's, not named here).
macro_rules! at {
    ($unix:expr) => {
        rcgen::date_time_ymd(2026, 11, 1) + Duration::from_secs($unix - NOV1)
    };
}

/// A self-signed certificate (DER) whose notAfter is `not_after`.
fn cert(not_after: u64) -> Vec<u8> {
    let key = rcgen::KeyPair::generate().unwrap();
    let mut params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
    params.not_before = at!(NOV1);
    params.not_after = at!(not_after);
    params.self_signed(&key).unwrap().der().to_vec()
}

/// A CRL (DER) of this window.
fn crl(this_update: u64, next_update: u64) -> Vec<u8> {
    let key = rcgen::KeyPair::generate().unwrap();
    let params = rcgen::CertificateParams::new(Vec::<String>::new()).unwrap();
    let issuer = rcgen::Issuer::new(params, key);
    rcgen::CertificateRevocationListParams {
        this_update: at!(this_update),
        next_update: at!(next_update),
        crl_number: rcgen::SerialNumber::from(vec![1u8]),
        issuing_distribution_point: None,
        revoked_certs: vec![],
        key_identifier_method: rcgen::KeyIdMethod::Sha256,
    }
    .signed_by(&issuer)
    .unwrap()
    .der()
    .to_vec()
}

fn b64_with(alphabet: &[u8; 64], bytes: &[u8], pad: bool) -> String {
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().fold(0u32, |n, b| (n << 8) | u32::from(*b)) << (8 * (3 - chunk.len()));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(alphabet[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else if pad {
                out.push('=');
            }
        }
    }
    out
}

fn b64(bytes: &[u8]) -> String {
    b64_with(
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/",
        bytes,
        true,
    )
}

fn b64url(bytes: &[u8]) -> String {
    b64_with(
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_",
        bytes,
        false,
    )
}

fn pem(certs: &[Vec<u8>]) -> String {
    let mut out = String::new();
    for der in certs {
        out.push_str("-----BEGIN CERTIFICATE-----\n");
        for line in b64(der).as_bytes().chunks(64) {
            out.push_str(std::str::from_utf8(line).unwrap());
            out.push('\n');
        }
        out.push_str("-----END CERTIFICATE-----\n");
    }
    out
}

/// `YYYY-MM-DDTHH:MM:SSZ`, as Intel's PCS writes a date.
fn iso(unix: u64) -> String {
    let (days, secs) = ((unix / 86_400) as i64, unix % 86_400);
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    )
}

/// A TD Quote v4 as `pcs::parse_sig_section` reads it, carrying `chain` (PEM) and its NUL.
fn quote(chain: &str) -> Vec<u8> {
    let mut q = vec![0u8; 632];
    q.extend(1000u32.to_le_bytes());
    q.extend([0u8; 128]);
    q.extend(6u16.to_le_bytes());
    q.extend(2000u32.to_le_bytes());
    q.extend([0u8; 384 + 64]);
    q.extend(2u16.to_le_bytes());
    q.extend([0xaa, 0xbb]);
    q.extend(5u16.to_le_bytes());
    q.extend((chain.len() as u32 + 1).to_le_bytes());
    q.extend(chain.as_bytes());
    q.push(0);
    q
}

fn varint(mut n: u64, out: &mut Vec<u8>) {
    while n >= 0x80 {
        out.push((n as u8) | 0x80);
        n >>= 7;
    }
    out.push(n as u8);
}

fn bytes_field(n: u64, bytes: &[u8], out: &mut Vec<u8>) {
    varint((n << 3) | 2, out);
    varint(bytes.len() as u64, out);
    out.extend(bytes);
}

/// Google's `VMLaunchEndorsement`: its golden measurement (a timestamp, then each signer
/// certificate given as field 4) and a signature.
fn endorsement(signers: &[Vec<u8>]) -> Vec<u8> {
    let mut golden = Vec::new();
    varint(1 << 3, &mut golden);
    varint(1_700_000_000, &mut golden);
    for s in signers {
        bytes_field(4, s, &mut golden);
    }
    let mut outer = Vec::new();
    bytes_field(1, &golden, &mut outer);
    bytes_field(2, &[7u8; 64], &mut outer);
    outer
}

/// One DER element.
fn der(tag: u8, content: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    match content.len() {
        n if n < 0x80 => out.push(n as u8),
        n if n < 0x100 => out.extend([0x81, n as u8]),
        n => out.extend([0x82, (n >> 8) as u8, n as u8]),
    }
    out.extend(content);
    out
}

/// An OCSP response (RFC 6960, 4.2.1) of `status` that carries `certs`.
fn ocsp_response(status: u8, certs: Option<&[Vec<u8>]>) -> Vec<u8> {
    let status = der(0x0a, &[status]);
    let mut basic = [der(0x30, &[]), der(0x30, &[]), der(0x03, &[0, 1, 2])].concat();
    if let Some(certs) = certs {
        basic.extend(der(0xa0, &der(0x30, &certs.concat())));
    }
    let basic_oid = der(0x06, &[0x2b, 6, 1, 5, 5, 7, 0x30, 1, 1]);
    let bytes = der(0x30, &[basic_oid, der(0x04, &der(0x30, &basic))].concat());
    der(0x30, &[status, der(0xa0, &bytes)].concat())
}

fn token(kid: &str) -> String {
    format!(
        "{}.{}.{}",
        b64url(json!({ "alg": "ES384", "kid": kid }).to_string().as_bytes()),
        b64url(json!({ "exp": T0 + 999_999 }).to_string().as_bytes()),
        b64url(&[7u8; 96])
    )
}

fn good(this: u64, next: u64) -> String {
    format!("x5c leaf (serial 0a1b): good (thisUpdate {this}, nextUpdate {next})")
}

// ── One reader per kind ──────────────────────────────────────────────────────

#[test]
fn a_certificates_not_after_is_read_as_a_utc_time_or_a_generalized_time() {
    assert_eq!(deadlines::cert_not_after(&cert(T0 + 5)), Ok(T0 + 5));
    assert_eq!(deadlines::cert_not_after(&cert(Y2051)), Ok(Y2051));
    let c = cert(T0);
    for bad in [&c[..c.len() / 2], &[0x31, 0x00][..], &[][..]] {
        assert!(deadlines::cert_not_after(bad).is_err());
    }
}

#[test]
fn a_crls_window_is_read_and_one_without_next_update_is_an_error() {
    assert_eq!(
        deadlines::crl_window(&crl(T0 - 10, T0 + 7)),
        Ok((T0 - 10, T0 + 7))
    );
    // A TBSCertList cut after its thisUpdate: no nextUpdate.
    let time = der(0x17, b"261126000000Z");
    let tbs = der(0x30, &[der(0x30, &[]), der(0x30, &[]), time].concat());
    let cut = der(0x30, &[tbs, der(0x30, &[]), der(0x03, &[0])].concat());
    let e = deadlines::crl_window(&cut).unwrap_err();
    assert!(e.contains("nextUpdate"), "{e}");
    assert!(deadlines::crl_window(&cert(T0)).is_err());
}

#[test]
fn the_pck_chain_is_read_where_the_quote_carries_it() {
    let certs = [cert(T0 + 1), cert(T0 + 2), cert(T0 + 3)];
    let chain = pem(&certs);
    let q = quote(&chain);
    let read = deadlines::quote_pck_chain(&q).unwrap();
    assert_eq!(&read[..chain.len()], chain.as_bytes());
    assert_eq!(deadlines::pem_certificates(read).unwrap(), certs.to_vec());
    // Truncated, or certification data of another type.
    assert!(deadlines::quote_pck_chain(&q[..q.len() - 10]).is_err());
    assert!(deadlines::quote_pck_chain(&q[..700]).is_err());
    let mut other = q.clone();
    other[632 + 4 + 128] = 7;
    assert!(deadlines::quote_pck_chain(&other).is_err());
}

#[test]
fn a_pem_text_gives_its_certificates_and_nothing_else() {
    let certs = [cert(T0), cert(T0 + 1)];
    assert_eq!(
        deadlines::pem_certificates(pem(&certs).as_bytes()).unwrap(),
        certs.to_vec()
    );
    for bad in [
        String::new(),
        "no block".to_string(),
        "-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----\n".to_string(),
        "-----BEGIN CERTIFICATE-----\n!!!!\n-----END CERTIFICATE-----\n".to_string(),
        "-----BEGIN CERTIFICATE-----\nAAAA\n".to_string(),
    ] {
        assert!(
            deadlines::pem_certificates(bad.as_bytes()).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn a_tcb_info_or_qe_identity_window_is_read_in_pcss_one_date_form() {
    let body = |issue: &str, next: &str| {
        json!({ "tcbInfo": { "issueDate": issue, "nextUpdate": next }, "signature": "00" })
            .to_string()
    };
    assert_eq!(
        deadlines::pcs_window(&body(&iso(T0 - 50), &iso(T0 + 30)), "tcbInfo"),
        Ok((T0 - 50, T0 + 30))
    );
    assert_eq!(iso(T0), "2026-11-26T00:00:00Z");
    for bad in [
        body("2026-11-26 00:00:00", &iso(T0)),
        body(&iso(T0), "2026-11-26T00:00:00.000Z"),
        body(&iso(T0), "2026-13-01T00:00:00Z"),
        body(&iso(T0), "+026-11-26T00:00:00Z"),
        json!({ "tcbInfo": { "issueDate": iso(T0) } }).to_string(),
        "not json".to_string(),
    ] {
        assert!(deadlines::pcs_window(&bad, "tcbInfo").is_err(), "{bad}");
    }
    // The object read is the one named: a QE identity's is `enclaveIdentity`.
    assert!(deadlines::pcs_window(&body(&iso(T0), &iso(T0)), "enclaveIdentity").is_err());
}

#[test]
fn googles_endorsement_signer_is_the_last_field_4_of_its_golden_measurement() {
    let (first, last) = (cert(T0 + 1), cert(T0 + 2));
    let blob = endorsement(&[first, last.clone()]);
    assert_eq!(deadlines::gce_signer(&blob).unwrap(), &last[..]);
    assert!(deadlines::gce_signer(&endorsement(&[])).is_err());
    assert!(deadlines::gce_signer(&blob[..blob.len() - 70]).is_err());
    assert!(deadlines::gce_signer(&[0x0b]).is_err());
}

#[test]
fn the_nras_signing_chain_is_each_tokens_jwks_leaf_and_intermediate() {
    let certs: Vec<Vec<u8>> = (1..=4).map(|i| cert(T0 + i)).collect();
    let jwks = json!({ "keys": [
        { "kid": "k1", "x5c": [b64(&certs[0]), b64(&certs[1])] },
        { "kid": "k2", "x5c": [b64(&certs[2]), b64(&certs[3]), b64(&cert(T0))] },
    ] })
    .to_string();
    let answer = json!([["JWT", token("k1")], { "GPU-0": token("k2") }]).to_string();
    let gpus = json!([{ "evidence": "AA==", "certificate": "AA==" }]);
    let doc = json!({ "gpu_evidence_list": gpus, "nras_answer": answer, "nras_jwks": jwks });
    assert_eq!(
        deadlines::nras_signing_chain(&doc, &json!({})),
        Ok(Some(certs.clone()))
    );
    // From an older TD, in the collateral; none without GPU evidence.
    let relayed = json!({ "nras_answer": answer, "nras_jwks": jwks });
    assert_eq!(
        deadlines::nras_signing_chain(&json!({ "gpu_evidence_list": gpus }), &relayed),
        Ok(Some(certs))
    );
    assert_eq!(
        deadlines::nras_signing_chain(&json!({}), &relayed),
        Ok(None)
    );
    // A kid the JWKS does not hold, or a key without its intermediate.
    let lone = json!({ "keys": [{ "kid": "k1", "x5c": [b64(&cert(T0))] }] }).to_string();
    for jwks in [json!({ "keys": [] }).to_string(), lone] {
        let doc = json!({ "gpu_evidence_list": gpus, "nras_answer": answer, "nras_jwks": jwks });
        assert!(deadlines::nras_signing_chain(&doc, &json!({})).is_err());
    }
}

#[test]
fn an_ocsp_good_holds_until_its_next_update_or_its_age_whichever_comes_first() {
    let lines = [
        good(T0, T0 + 600),
        "x5c intermediate (serial 01): not judged: its issuer CA 001 is not published, the \
         certificate is pinned whole"
            .to_string(),
        good(T0 - 1_000, T0 + 50_000),
        "x5c leaf (serial 02): no response verified (good (thisUpdate 1, nextUpdate 2))"
            .to_string(),
    ];
    // The first: its nextUpdate. The third: its thisUpdate plus the age allowed.
    assert_eq!(
        deadlines::ocsp_good_until(&lines[..2], OCSP_AGE, 0),
        (Some(T0 + 600), vec![])
    );
    assert_eq!(
        deadlines::ocsp_good_until(&lines[2..], OCSP_AGE, 0),
        (Some(T0 - 1_000 + OCSP_AGE), vec![])
    );
    assert_eq!(
        deadlines::ocsp_good_until(&lines, 100, 0),
        (Some(T0 - 900), vec![])
    );
    assert_eq!(
        deadlines::ocsp_good_until(&lines[1..2], OCSP_AGE, 0),
        (None, vec![])
    );
    assert_eq!(deadlines::ocsp_good_until(&[], OCSP_AGE, 0), (None, vec![]));
    for bad in [
        "x5c leaf (serial 0a): good (thisUpdate soon, nextUpdate 2)",
        "x5c leaf (serial 0a): good (thisUpdate 1)",
        "a line of another shape",
    ] {
        assert_eq!(
            deadlines::ocsp_good_until(&[bad.to_string()], OCSP_AGE, 0),
            (None, vec!["standing 1".to_string()]),
            "{bad}"
        );
    }
}

/// Measured on 2026-11-26: a `good` read at T0 + 1 before a standing that did not read was lost
/// with it, and nothing of OCSP bounded the key. Each standing is read on its own: the earliest
/// of those that read is kept, and each that does not read is named by its rank, never by what
/// it says.
#[test]
fn an_ocsp_standing_that_does_not_read_takes_nothing_from_those_that_did() {
    let first = good(T0 + 1 - OCSP_AGE, T0 + 50_000);
    let unread =
        "x5c intermediate (serial 0b): good (thisUpdate soon, nextUpdate later)".to_string();
    for (lines, rank) in [
        (vec![first.clone(), unread.clone()], "standing 2"),
        (vec![unread.clone(), first.clone()], "standing 1"),
    ] {
        let (until, names) = deadlines::ocsp_good_until(&lines, OCSP_AGE, 0);
        assert_eq!(
            (until, names.clone()),
            (Some(T0 + 1), vec![rank.to_string()])
        );
        assert!(!names[0].contains("serial") && !names[0].contains("soon"));
        let skew = deadlines::OCSP_CLOCK_SKEW_SECS;
        assert_eq!(
            deadlines::ocsp_good_until(&lines, OCSP_AGE, skew).0,
            Some(T0 + 1)
        );
    }
}

#[test]
fn an_ocsp_response_gives_the_certificates_it_carries() {
    let certs = [cert(T0 + 1), cert(T0 + 2)];
    assert_eq!(
        deadlines::ocsp_certificates(&ocsp_response(0, Some(&certs))).unwrap(),
        vec![&certs[0][..], &certs[1][..]]
    );
    assert!(deadlines::ocsp_certificates(&ocsp_response(0, None))
        .unwrap()
        .is_empty());
    // Not successful: no response bytes, no certificate.
    assert!(deadlines::ocsp_certificates(&der(0x30, &der(0x0a, &[6])))
        .unwrap()
        .is_empty());
    assert!(deadlines::ocsp_certificates(b"garbage").is_err());
}

// ── Every deadline in turn binds, in its set ─────────────────────────────────

#[derive(Clone, Copy)]
struct Pcs {
    issued: u64,
    next: u64,
    chain: [u64; 2],
}

/// The deadlines of one piece of evidence; [`Deadlines::default`]: all distinct, none before
/// `T0 + 10_000`.
#[derive(Clone, Copy)]
struct Deadlines {
    pck: [u64; 3],
    tcb: Pcs,
    qe: Pcs,
    tcb_early: Pcs,
    qe_early: Pcs,
    pck_crl: (u64, u64),
    root_crl: (u64, u64),
    gce: u64,
    nras: [u64; 2],
    ocsp: (u64, u64),
    ocsp_cert: u64,
}

impl Default for Deadlines {
    fn default() -> Self {
        let mut n = T0 + 10_000;
        let mut next = || {
            n += 10;
            n
        };
        let issued = T0 + 50_000 - AGE;
        let mut pcs = || Pcs {
            issued,
            next: next(),
            chain: [next(), next()],
        };
        let (tcb, qe, tcb_early, qe_early) = (pcs(), pcs(), pcs(), pcs());
        Deadlines {
            pck: [next(), next(), next()],
            tcb,
            qe,
            tcb_early,
            qe_early,
            pck_crl: (issued, next()),
            root_crl: (issued, next()),
            gce: next(),
            nras: [next(), next()],
            ocsp: (T0 + 50_000 - OCSP_AGE, next()),
            ocsp_cert: next(),
        }
    }
}

impl Deadlines {
    /// The key document, the collateral and the OCSP standings `verify_key` would name.
    fn evidence(&self) -> (Value, Value, Vec<String>) {
        let body = |key: &str, p: &Pcs| {
            json!({ key: { "issueDate": iso(p.issued), "nextUpdate": iso(p.next) }, "signature": "00" })
                .to_string()
        };
        let chain = |p: &Pcs| pem(&[cert(p.chain[0]), cert(p.chain[1])]);
        let pck = pem(&self.pck.map(cert));
        let answer = json!([["JWT", token("k1")], { "GPU-0": token("k1") }]).to_string();
        let jwks = json!({ "keys": [{ "kid": "k1",
            "x5c": [b64(&cert(self.nras[0])), b64(&cert(self.nras[1]))] }] })
        .to_string();
        let doc = json!({
            "quote_b64": b64(&quote(&pck)),
            "gpu_evidence_list": [{ "evidence": "AA==", "certificate": "AA==" }],
            "nras_answer": answer,
            "nras_jwks": jwks,
            "nras_ocsp": [b64(&ocsp_response(0, Some(&[cert(self.ocsp_cert)])))],
        });
        let collateral = json!({
            "tcb_info_standard": body("tcbInfo", &self.tcb),
            "tcb_info_standard_chain_pem": chain(&self.tcb),
            "qe_identity_standard": body("enclaveIdentity", &self.qe),
            "qe_identity_standard_chain_pem": chain(&self.qe),
            "tcb_info": body("tcbInfo", &self.tcb_early),
            "tcb_info_chain_pem": chain(&self.tcb_early),
            "qe_identity": body("enclaveIdentity", &self.qe_early),
            "qe_identity_chain_pem": chain(&self.qe_early),
            "pck_crl_der_b64": b64(&crl(self.pck_crl.0, self.pck_crl.1)),
            "root_ca_crl_der_b64": b64(&crl(self.root_crl.0, self.root_crl.1)),
            "gce_endorsement_b64": b64(&endorsement(&[cert(self.gce)])),
        });
        (doc, collateral, vec![good(self.ocsp.0, self.ocsp.1)])
    }

    fn bounds(&self, mode: TcbMode, ocsp: NrasOcspMode) -> Bounds {
        let (doc, collateral, standings) = self.evidence();
        let got = deadlines::evidence_bounds(&doc, &collateral, &judged(mode, ocsp, &standings));
        assert!(got.unread.is_empty(), "{got:?}");
        got
    }
}

/// The policy's word on the deadlines: `mode`, `ocsp`, a day of collateral age, 12 h of OCSP age.
fn judged(mode: TcbMode, ocsp: NrasOcspMode, standings: &[String]) -> Judged<'_> {
    Judged {
        tcb_mode: mode,
        ocsp_mode: ocsp,
        max_collateral_age_secs: AGE,
        ocsp_max_age_secs: OCSP_AGE,
        nras_revocation: standings,
    }
}

fn at(d: Option<&deadlines::Deadline>) -> u64 {
    d.map_or(u64::MAX, |d| d.at_unix)
}

/// `change` made a deadline [`FIRST`] that `verify_key` holds the evidence to: past it the key is
/// not used, under the name `what`.
fn binds(mode: TcbMode, what: &str, change: impl Fn(&mut Deadlines)) {
    let mut d = Deadlines::default();
    change(&mut d);
    let got = d.bounds(mode, NrasOcspMode::Required);
    let first = got.use_until.as_ref().unwrap();
    assert_eq!(first.at_unix, FIRST, "{what}: {got:?}");
    assert!(first.what.contains(what), "{what}: {got:?}");
}

/// `change` made a deadline [`FIRST`] that the policy `mode`, `ocsp` accepts past: past it the key
/// is not reused, and still used, under the name `what`.
fn binds_reuse(mode: TcbMode, ocsp: NrasOcspMode, what: &str, change: impl Fn(&mut Deadlines)) {
    let mut d = Deadlines::default();
    change(&mut d);
    let got = d.bounds(mode, ocsp);
    let first = got.reuse_until.as_ref().unwrap();
    assert_eq!(first.at_unix, FIRST, "{what}: {got:?}");
    assert!(first.what.contains(what), "{what}: {got:?}");
    assert!(at(got.use_until.as_ref()) > FIRST, "{what}: {got:?}");
}

/// `change` made a deadline [`FIRST`] that neither set holds: `verify_key` does not judge it.
fn binds_not(mode: TcbMode, change: impl Fn(&mut Deadlines)) {
    let mut d = Deadlines::default();
    change(&mut d);
    for ocsp in [NrasOcspMode::Required, NrasOcspMode::Transparent] {
        let got = d.bounds(mode, ocsp);
        assert!(at(got.use_until.as_ref()) > FIRST, "{got:?}");
        assert!(at(got.reuse_until.as_ref()) > FIRST, "{got:?}");
    }
}

#[test]
fn with_nothing_early_the_first_deadline_of_each_set_is_the_earliest_default() {
    let d = Deadlines::default();
    let got = d.bounds(TcbMode::Transparent, NrasOcspMode::Required);
    assert_eq!(at(got.use_until.as_ref()), d.tcb.next, "{got:?}");
    // Intel's early collateral, rated under transparent: the first that stops the reuse.
    assert_eq!(at(got.reuse_until.as_ref()), d.tcb_early.next, "{got:?}");
}

#[test]
fn each_certificate_of_the_pck_chain_binds() {
    for (i, what) in [
        "the PCK: notAfter",
        "the PCK's CA: notAfter",
        "Intel's root: notAfter",
    ]
    .into_iter()
    .enumerate()
    {
        binds(TcbMode::Transparent, what, |d| d.pck[i] = FIRST);
    }
}

/// The TCB info (or the QE identity) the platform is accepted on: `early` under strict, `standard`
/// under transparent.
fn accepted(d: &mut Deadlines, strict: bool, qe: bool) -> &mut Pcs {
    match (strict, qe) {
        (false, false) => &mut d.tcb,
        (false, true) => &mut d.qe,
        (true, false) => &mut d.tcb_early,
        (true, true) => &mut d.qe_early,
    }
}

#[test]
fn the_accepted_tcb_info_and_qe_identity_bind_by_next_update_age_and_chain() {
    let issued = FIRST - AGE;
    for strict in [false, true] {
        let mode = if strict {
            TcbMode::Strict
        } else {
            TcbMode::Transparent
        };
        let (tcb, qe) = if strict {
            ("tcb_info", "qe_identity")
        } else {
            ("tcb_info_standard", "qe_identity_standard")
        };
        for (is_qe, name) in [(false, tcb), (true, qe)] {
            binds(mode, &format!("{name}: nextUpdate"), |d| {
                accepted(d, strict, is_qe).next = FIRST
            });
            binds(
                mode,
                &format!("{name}: issueDate and the collateral age allowed"),
                |d| accepted(d, strict, is_qe).issued = issued,
            );
            for i in 0..2 {
                binds(mode, &format!("{name}_chain_pem: notAfter"), |d| {
                    accepted(d, strict, is_qe).chain[i] = FIRST
                });
            }
        }
    }
}

#[test]
fn under_transparent_the_early_collateral_forbids_use_by_its_signers_and_stops_reuse_by_the_rest() {
    let mode = TcbMode::Transparent;
    binds(mode, "tcb_info_chain_pem: its signer's notAfter", |d| {
        d.tcb_early.chain[0] = FIRST
    });
    binds(mode, "qe_identity_chain_pem: its signer's notAfter", |d| {
        d.qe_early.chain[0] = FIRST
    });
    // Rated and named, never refused on: they stop the reuse, not the use.
    for ocsp in [NrasOcspMode::Required, NrasOcspMode::Transparent] {
        binds_reuse(mode, ocsp, "tcb_info: nextUpdate", |d| {
            d.tcb_early.next = FIRST
        });
        binds_reuse(
            mode,
            ocsp,
            "qe_identity: issueDate and the collateral age allowed",
            |d| d.qe_early.issued = FIRST - AGE,
        );
        binds_reuse(mode, ocsp, "tcb_info_chain_pem: notAfter", |d| {
            d.tcb_early.chain[1] = FIRST
        });
    }
    // Under strict, the standard collateral is not read at all.
    binds_not(TcbMode::Strict, |d| d.tcb.next = FIRST);
    binds_not(TcbMode::Strict, |d| d.qe.chain[0] = FIRST);
}

#[test]
fn the_crls_bind_by_next_update_and_the_pck_crl_by_its_age() {
    let mode = TcbMode::Transparent;
    binds(mode, "the PCK CRL: nextUpdate", |d| d.pck_crl.1 = FIRST);
    binds(
        mode,
        "the PCK CRL: thisUpdate and the collateral age allowed",
        |d| d.pck_crl.0 = FIRST - AGE,
    );
    binds(mode, "the root CA CRL: nextUpdate", |d| {
        d.root_crl.1 = FIRST
    });
    // The root CA CRL's age is not judged by `verify_key`.
    binds_not(mode, |d| d.root_crl.0 = FIRST - AGE);
}

#[test]
fn googles_signer_and_nvidias_signing_chain_bind() {
    let mode = TcbMode::Transparent;
    binds(mode, "Google's endorsement signer: notAfter", |d| {
        d.gce = FIRST
    });
    for i in 0..2 {
        binds(mode, "the NRAS signing chain: notAfter", |d| {
            d.nras[i] = FIRST
        });
    }
}

/// An OCSP `good` of the NRAS signing chain: under `required`, `verify_key` holds it to its
/// nextUpdate plus the skew it allows and to its age, so it forbids use there; under both modes
/// the reuse stops at its nextUpdate and its age. Under `transparent` a stale `good` is admitted,
/// named: it forbids nothing.
#[test]
fn an_ocsp_good_forbids_use_only_under_required_and_stops_the_reuse_under_both() {
    let what = "an OCSP good of the NRAS signing chain";
    let next = Deadlines {
        ocsp: (FIRST - 1_000, FIRST),
        ..Deadlines::default()
    };
    let got = next.bounds(TcbMode::Transparent, NrasOcspMode::Required);
    assert_eq!(
        got.use_until,
        Some(deadlines::Deadline {
            at_unix: FIRST + deadlines::OCSP_CLOCK_SKEW_SECS,
            what: what.into()
        }),
        "{got:?}"
    );
    assert_eq!(at(got.reuse_until.as_ref()), FIRST, "{got:?}");
    assert_eq!(deadlines::OCSP_CLOCK_SKEW_SECS, 300);
    // Its age has no skew.
    binds(TcbMode::Transparent, what, |d| d.ocsp.0 = FIRST - OCSP_AGE);
    // Under transparent: the reuse only.
    binds_reuse(TcbMode::Transparent, NrasOcspMode::Transparent, what, |d| {
        d.ocsp = (FIRST - 1_000, FIRST)
    });
    binds_reuse(TcbMode::Strict, NrasOcspMode::Transparent, what, |d| {
        d.ocsp.0 = FIRST - OCSP_AGE
    });
    // The certificates the stapled responses carry: `verify_key` holds the responder's to its
    // window under required, and does not say which one it accepted, so under required each one
    // forbids use. Under transparent, a `good` gone stale is admitted: each stops the reuse.
    let what = "a certificate of a stapled OCSP response: notAfter";
    binds(TcbMode::Transparent, what, |d| d.ocsp_cert = FIRST);
    binds(TcbMode::Strict, what, |d| d.ocsp_cert = FIRST);
    binds_reuse(TcbMode::Transparent, NrasOcspMode::Transparent, what, |d| {
        d.ocsp_cert = FIRST
    });
}

#[test]
fn an_ocsp_good_holds_its_skew_only_where_asked() {
    let lines = [good(T0, T0 + 600), good(T0 - 1_000, T0 + 50_000)];
    let skew = deadlines::OCSP_CLOCK_SKEW_SECS;
    assert_eq!(
        deadlines::ocsp_good_until(&lines[..1], OCSP_AGE, skew),
        (Some(T0 + 600 + skew), vec![])
    );
    // The age bounds it first: no skew on it.
    assert_eq!(
        deadlines::ocsp_good_until(&lines, 500, skew),
        (Some(T0 - 500), vec![])
    );
    assert_eq!(
        deadlines::ocsp_good_until(&[], OCSP_AGE, skew),
        (None, vec![])
    );
}

/// A part whose deadlines do not read is named, never taken for an absent deadline, never by
/// what it holds, and takes nothing from the parts that did read. One that `verify_key` holds the
/// evidence to forbids use.
#[test]
fn a_part_that_does_not_read_is_named_and_the_deadlines_of_the_others_are_kept() {
    let mut d = Deadlines {
        pck_crl: (FIRST - 1_000, FIRST),
        ..Deadlines::default()
    };
    d.tcb_early.next = FIRST + 1;
    let (doc, collateral, standings) = d.evidence();
    let judged = judged(TcbMode::Transparent, NrasOcspMode::Required, &standings);
    let whole = deadlines::evidence_bounds(&doc, &collateral, &judged);
    assert!(whole.unread.is_empty(), "{whole:?}");
    assert_eq!(
        (at(whole.use_until.as_ref()), at(whole.reuse_until.as_ref())),
        (FIRST, FIRST + 1)
    );
    let named = |got: &Bounds, part: &str, forbids: bool| {
        assert!(!got.unread.is_empty(), "{part}: {got:?}");
        for u in &got.unread {
            assert!(u.part.starts_with(part), "{part}: {got:?}");
            assert_eq!(u.forbids_use, forbids, "{part}: {got:?}");
            for content in ["not base64", "garbage", "soon", "not a list", "{", "AA=="] {
                assert!(!u.part.contains(content), "{part}: {got:?}");
            }
        }
    };
    let two = pem(&[cert(T0 + 20_000), cert(T0 + 20_000)]);
    let docs = [
        ("quote_b64", json!("not base64!"), "the quote's PCK chain"),
        (
            "quote_b64",
            json!(b64(&quote(&two))),
            "the quote's PCK chain",
        ),
        (
            "nras_jwks",
            json!(json!({ "keys": [] }).to_string()),
            "the NRAS signing chain",
        ),
        (
            "nras_ocsp",
            json!([b64(b"garbage")]),
            "the OCSP of the NRAS signing chain: response 1",
        ),
        (
            "nras_ocsp",
            json!("not a list"),
            "the OCSP of the NRAS signing chain: nras_ocsp",
        ),
    ];
    for (field, value, part) in docs {
        let mut doc = doc.clone();
        doc[field] = value;
        let got = deadlines::evidence_bounds(&doc, &collateral, &judged);
        named(&got, part, true);
        assert_eq!(at(got.use_until.as_ref()), FIRST, "{field}: {got:?}");
    }
    // The responses of OCSP under transparent stop the reuse only: so does what does not read.
    let mut garbage = doc.clone();
    garbage["nras_ocsp"] = json!([b64(b"garbage")]);
    let transparent = Judged {
        tcb_mode: TcbMode::Transparent,
        ocsp_mode: NrasOcspMode::Transparent,
        max_collateral_age_secs: AGE,
        ocsp_max_age_secs: OCSP_AGE,
        nras_revocation: &standings,
    };
    let got = deadlines::evidence_bounds(&garbage, &collateral, &transparent);
    named(
        &got,
        "the OCSP of the NRAS signing chain: response 1",
        false,
    );
    let collaterals = [
        (
            "tcb_info_standard",
            json!(json!({ "tcbInfo": { "issueDate": iso(T0), "nextUpdate": "soon" } }).to_string()),
            "tcb_info_standard",
            true,
        ),
        (
            "qe_identity_standard_chain_pem",
            json!(pem(&[cert(T0 + 20_000)])),
            "qe_identity_standard_chain_pem",
            true,
        ),
        ("root_ca_crl_der_b64", json!(""), "the root CA CRL", true),
        (
            "gce_endorsement_b64",
            json!(b64(&endorsement(&[]))),
            "Google's endorsement",
            true,
        ),
        ("tcb_info_chain_pem", json!(""), "tcb_info_chain_pem", true),
        // Intel's early TCB info is rated, never refused on: its own window stops the reuse.
        (
            "tcb_info",
            json!(json!({ "tcbInfo": { "issueDate": iso(T0), "nextUpdate": "soon" } }).to_string()),
            "tcb_info",
            false,
        ),
    ];
    for (field, value, part, forbids) in collaterals {
        let mut collateral = collateral.clone();
        collateral[field] = value;
        let got = deadlines::evidence_bounds(&doc, &collateral, &judged);
        named(&got, part, forbids);
        assert_eq!(at(got.use_until.as_ref()), FIRST, "{field}: {got:?}");
    }
    // The CRL itself: the others' deadlines are kept.
    let mut broken = collateral.clone();
    broken["pck_crl_der_b64"] = json!(b64(&cert(T0 + 20_000)));
    let got = deadlines::evidence_bounds(&doc, &broken, &judged);
    named(&got, "the PCK CRL", true);
    assert_eq!(at(got.use_until.as_ref()), d.tcb.next, "{got:?}");
    // A standing that does not read, beside one that does.
    let unread = "x5c leaf (serial 0a): good (thisUpdate x, nextUpdate y)".to_string();
    let standings2 = [standings[0].clone(), unread];
    let got = deadlines::evidence_bounds(
        &doc,
        &collateral,
        &Judged {
            nras_revocation: &standings2,
            ..judged
        },
    );
    named(&got, "the OCSP of the NRAS signing chain: standing 2", true);
    assert_eq!(at(got.use_until.as_ref()), FIRST, "{got:?}");
}

#[test]
fn a_document_without_gpu_evidence_has_no_nras_deadline() {
    let d = Deadlines {
        nras: [FIRST, FIRST],
        ocsp: (FIRST - OCSP_AGE, FIRST),
        ..Deadlines::default()
    };
    let (mut doc, collateral, _) = d.evidence();
    let o = doc.as_object_mut().unwrap();
    for f in ["gpu_evidence_list", "nras_answer", "nras_jwks", "nras_ocsp"] {
        o.remove(f);
    }
    let got = deadlines::evidence_bounds(
        &doc,
        &collateral,
        &judged(TcbMode::Transparent, NrasOcspMode::Required, &[]),
    );
    assert!(got.unread.is_empty(), "{got:?}");
    assert_eq!(at(got.use_until.as_ref()), d.tcb.next, "{got:?}");
    assert_eq!(at(got.reuse_until.as_ref()), d.tcb_early.next, "{got:?}");
}

// ── The bounds a key is held to, read from its evidence ──────────────────────

/// The end of the test's TD session.
const FAR: u64 = T0 + 1_000_000;

/// A token on NVIDIA's GPUs whose claims carry `exp`.
fn token_with(kid: &str, exp: Value) -> String {
    format!(
        "{}.{}.{}",
        b64url(json!({ "alg": "ES384", "kid": kid }).to_string().as_bytes()),
        b64url(json!({ "exp": exp }).to_string().as_bytes()),
        b64url(&[7u8; 96])
    )
}

/// The evidence of a key verified at [`T0`] on `doc` and `collateral` under `transparent` and
/// `required`, and the parts that did not read.
fn evidence_at_t0(
    doc: &Value,
    collateral: &Value,
    standings: &[String],
) -> (Evidence, Vec<String>) {
    let judged = judged(TcbMode::Transparent, NrasOcspMode::Required, standings);
    let (e, unread) = proxy::evidence_of(T0, FAR, doc, collateral, &judged);
    assert_eq!(
        e.use_bounds_read,
        !unread.iter().any(|u| u.forbids_use),
        "{unread:?}"
    );
    (e, unread.into_iter().map(|u| u.part).collect())
}

/// A CRL read as expiring 1 s after the verification, beside a part that does not read. When that
/// part is one the policy accepts past (Intel's early TCB info, rated), the key is held to the
/// CRL, not to nothing, and reused for none. When it is one `verify_key` holds the evidence to,
/// the key is used for nothing: nothing allowed a time between a verification and its sealing
/// before keys were reused, so an unknown deadline is not taken to be later than the sealing.
/// What did read is kept all the same.
#[test]
fn a_bound_read_beside_a_part_that_does_not_read_holds() {
    let d = Deadlines {
        pck_crl: (T0 - 1_000, T0 + 1),
        ..Deadlines::default()
    };
    let (doc, collateral, standings) = d.evidence();
    let mut rated = collateral.clone();
    rated["tcb_info"] =
        json!(json!({ "tcbInfo": { "issueDate": iso(T0), "nextUpdate": "soon" } }).to_string());
    let (e, unread) = evidence_at_t0(&doc, &rated, &standings);
    assert_eq!(unread, ["tcb_info: nextUpdate"]);
    assert_eq!(
        (e.collateral_expires_at_unix, e.use_bounds_read, e.all_read),
        (T0 + 1, true, false)
    );
    assert_eq!(proxy::evidence_until(&e), T0 + 1);
    assert_eq!(proxy::valid_until(300, &e), T0);

    // Google's endorsement, which `verify_key` holds to its signer's window, does not read.
    let mut broken = collateral.clone();
    broken["gce_endorsement_b64"] = json!(b64(&endorsement(&[])));
    let (e, unread) = evidence_at_t0(&doc, &broken, &standings);
    assert_eq!(unread, ["Google's endorsement"]);
    assert_eq!(
        (e.collateral_expires_at_unix, e.use_bounds_read, e.all_read),
        (T0 + 1, false, false)
    );
    assert_eq!(proxy::evidence_until(&e), T0);
    assert_eq!(proxy::valid_until(300, &e), T0);

    // NVIDIA's verdict: one token whose `exp` does not read. The other's `exp` and the CRL are
    // kept; the key is used for nothing.
    let mut doc_gpu = doc.clone();
    doc_gpu["nras_answer"] = json!(json!([
        ["JWT", token_with("k1", json!(T0 + 500))],
        { "GPU-0": token_with("k1", json!("soon")) }
    ])
    .to_string());
    let (e, unread) = evidence_at_t0(&doc_gpu, &collateral, &standings);
    assert_eq!(unread, ["the GPU verdict's expiry: token 2"]);
    assert_eq!(
        (
            e.gpu_verdict_expires_at_unix,
            e.collateral_expires_at_unix,
            e.use_bounds_read
        ),
        (Some(T0 + 500), T0 + 1, false)
    );
    assert_eq!(proxy::evidence_until(&e), T0);
    // No token reads at all (nor, then, NVIDIA's signing chain): the collateral's bound is kept.
    doc_gpu["nras_answer"] = json!("not json");
    let (e, unread) = evidence_at_t0(&doc_gpu, &collateral, &standings);
    assert!(
        unread.contains(&"the GPU verdict's expiry".to_string()),
        "{unread:?}"
    );
    assert!(unread.iter().all(|u| !u.contains("not json")), "{unread:?}");
    assert_eq!(
        (e.gpu_verdict_expires_at_unix, e.collateral_expires_at_unix),
        (None, T0 + 1)
    );
    assert_eq!(proxy::evidence_until(&e), T0);
}

/// Measured on 2026-11-26: an OCSP standing that did not read took the `good` read before it with
/// it, and the key was held to a margin instead. Two standings, the first `good` until T0 + 1,
/// the second unreadable, under `required`: the first's bound is kept, and the key is used for
/// nothing, as `verify_key` holds the evidence to the second too.
#[test]
fn an_ocsp_standing_that_does_not_read_keeps_the_bound_of_the_one_before_it() {
    let (doc, collateral, _) = Deadlines::default().evidence();
    let standings = [
        good(T0 + 1 - OCSP_AGE, T0 + 50_000),
        "x5c intermediate (serial 0b): good (thisUpdate x, nextUpdate y)".to_string(),
    ];
    let (e, unread) = evidence_at_t0(&doc, &collateral, &standings);
    assert_eq!(unread, ["the OCSP of the NRAS signing chain: standing 2"]);
    assert_eq!(
        (
            e.collateral_expires_at_unix,
            e.reuse_expires_at_unix,
            e.use_bounds_read
        ),
        (T0 + 1, T0 + 1, false)
    );
    assert_eq!(proxy::evidence_until(&e), T0);
}

/// A key source verifying on fixed documents: each key's evidence read from them by
/// `proxy::evidence_of`, judged on the test's clock, which then moves `takes` seconds before
/// the key is handed out.
struct Documents {
    clock: Arc<AtomicU64>,
    doc: Value,
    collateral: Value,
    ocsp_mode: NrasOcspMode,
    standings: Vec<String>,
    takes: u64,
    asked: AtomicU64,
    seals: Arc<AtomicU64>,
}

impl Documents {
    fn new(clock: &Arc<AtomicU64>, d: &Deadlines, ocsp_mode: NrasOcspMode) -> Self {
        let (doc, collateral, standings) = d.evidence();
        Documents {
            clock: clock.clone(),
            doc,
            collateral,
            ocsp_mode,
            standings,
            takes: 0,
            asked: AtomicU64::new(0),
            seals: Arc::default(),
        }
    }

    fn counts(&self) -> (u64, u64) {
        (
            self.asked.load(Ordering::SeqCst),
            self.seals.load(Ordering::SeqCst),
        )
    }
}

struct DocumentKey {
    evidence: Evidence,
    seals: Arc<AtomicU64>,
}

struct NotOpened;

impl Opener for NotOpened {
    fn open_verified(
        &self,
        _: &[u8],
        _: &str,
        _: u64,
    ) -> Result<(x0ne_sdk::e2e::Answer, Option<x0ne_sdk::receipt::Checked>), String> {
        Err("not opened in this test".into())
    }
}

impl TdKey for DocumentKey {
    fn session_pubkey(&self) -> [u8; 32] {
        [0; 32]
    }
    fn verified(&self) -> Value {
        json!({ "by": "the test" })
    }
    fn evidence(&self) -> Evidence {
        self.evidence
    }
    fn seal(
        &self,
        body: &[u8],
        _: &[u8; 32],
        _: u64,
    ) -> Result<(Vec<u8>, Box<dyn Opener>), String> {
        self.seals.fetch_add(1, Ordering::SeqCst);
        Ok((body.to_vec(), Box::new(NotOpened)))
    }
}

impl KeySource for Documents {
    fn key<'a>(&'a self, _: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
        Box::pin(async move {
            self.asked.fetch_add(1, Ordering::SeqCst);
            let now = self.clock.load(Ordering::SeqCst);
            let judged = Judged {
                tcb_mode: TcbMode::Transparent,
                ocsp_mode: self.ocsp_mode,
                max_collateral_age_secs: AGE,
                ocsp_max_age_secs: OCSP_AGE,
                nras_revocation: &self.standings,
            };
            let (evidence, _) = proxy::evidence_of(now, FAR, &self.doc, &self.collateral, &judged);
            if self.takes > 0 {
                // Others ask meanwhile, and wait for this verification.
                tokio::time::sleep(Duration::from_millis(50)).await;
                self.clock.store(now + self.takes, Ordering::SeqCst);
            }
            Ok(Box::new(DocumentKey {
                evidence,
                seals: self.seals.clone(),
            }) as Box<dyn TdKey>)
        })
    }
}

/// A clock the test sets, and the reuse that reads it.
fn clocked(max_age_secs: u64) -> (Reuse, Arc<AtomicU64>) {
    let clock = Arc::new(AtomicU64::new(T0));
    let read = clock.clone();
    (
        Reuse::with_clock(max_age_secs, move || read.load(Ordering::SeqCst)),
        clock,
    )
}

/// The CRL read as expiring 1 s after the verification, beside Intel's early TCB info (rated)
/// whose window does not read, and 2 s before the sealing: never sealed past the CRL, whether the
/// key waited in a lease or those who asked waited for its verification.
#[tokio::test]
async fn a_bound_read_beside_a_part_that_does_not_read_holds_at_the_sealing_and_for_those_who_wait()
{
    let d = Deadlines {
        pck_crl: (T0 - 1_000, T0 + 1),
        ..Deadlines::default()
    };
    let (reuse, clock) = clocked(300);
    let mut source = Documents::new(&clock, &d, NrasOcspMode::Required);
    source.collateral["tcb_info"] =
        json!(json!({ "tcbInfo": { "issueDate": iso(T0), "nextUpdate": "soon" } }).to_string());
    let lease = reuse.key(&source, "m").await.unwrap();
    assert!(!lease.reused);
    clock.store(T0 + 2, Ordering::SeqCst);
    match reuse.seal(&lease, b"q", &[0; 32]).map(drop) {
        Err(Unsealed::WindowClosed { now, until }) => assert_eq!((now, until), (T0 + 2, T0 + 1)),
        other => panic!("{other:?}"),
    }
    assert_eq!(source.counts(), (1, 0));

    // Four ask at T0; the verification is judged at T0 and comes back at T0 + 2.
    clock.store(T0, Ordering::SeqCst);
    source.takes = 2;
    let k = || reuse.key(&source, "m");
    let (a, b, c, e) = tokio::join!(k(), k(), k(), k());
    for got in [a, b, c, e].map(|r| r.map(drop)) {
        assert!(matches!(got, Err(KeyRefusal::Unverified { .. })), "{got:?}");
    }
    assert_eq!(source.counts(), (2, 0));
}

/// A `good` OCSP standing whose nextUpdate has passed is admitted, named, under `transparent`:
/// the key is used for the request that verified it and reused for none. Under `required` it
/// is held to the window `verify_key` holds it to.
#[tokio::test]
async fn a_stale_ocsp_good_admitted_under_transparent_answers_its_request_and_is_not_reused() {
    let stale = Deadlines {
        ocsp: (T0 - 2_000, T0 - 10),
        ..Deadlines::default()
    };
    let (reuse, clock) = clocked(300);
    let source = Documents::new(&clock, &stale, NrasOcspMode::Transparent);
    for n in 1..=2 {
        let lease = reuse.key(&source, "m").await.unwrap();
        assert!(!lease.reused);
        assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok());
        assert_eq!(source.counts(), (n, n));
    }

    // Under required: within the skew `verify_key` allows, used and not reused; past it, never.
    let (reuse, clock) = clocked(300);
    let source = Documents::new(&clock, &stale, NrasOcspMode::Required);
    for n in 1..=2 {
        let lease = reuse.key(&source, "m").await.unwrap();
        assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok());
        assert_eq!(source.counts(), (n, n));
    }
    let past = Deadlines {
        ocsp: (T0 - 2_000, T0 - deadlines::OCSP_CLOCK_SKEW_SECS - 1),
        ..Deadlines::default()
    };
    let (reuse, clock) = clocked(300);
    let source = Documents::new(&clock, &past, NrasOcspMode::Required);
    let got = reuse.key(&source, "m").await.map(drop);
    assert!(matches!(got, Err(KeyRefusal::Unverified { .. })), "{got:?}");
    assert_eq!(source.counts(), (1, 0));
}

/// A certificate past its notAfter forbids any use, under either OCSP mode.
#[tokio::test]
async fn a_key_whose_certificate_is_past_its_not_after_is_refused() {
    let expired = Deadlines {
        pck: [T0 + 20_000, T0 - 1, T0 + 20_000],
        ..Deadlines::default()
    };
    for ocsp in [NrasOcspMode::Transparent, NrasOcspMode::Required] {
        let (reuse, clock) = clocked(300);
        let source = Documents::new(&clock, &expired, ocsp);
        let got = reuse.key(&source, "m").await.map(drop);
        assert!(matches!(got, Err(KeyRefusal::Unverified { .. })), "{got:?}");
        assert_eq!(source.counts(), (1, 0));
    }
}

/// Measured on 2026-11-26: under `required`, the certificate of a stapled OCSP response bounded the
/// reuse only, so a key handed out before it ended was sealed to after. `verify_key` holds the
/// responder's certificate to its window under `required` and does not say which one it was:
/// each one bounds the use. Its notAfter at T0 + 1, the sealing delayed to T0 + 2: never sealed.
/// Under `transparent`, the reuse only.
#[tokio::test]
async fn under_required_the_certificate_of_a_stapled_ocsp_response_bounds_the_sealing() {
    let d = Deadlines {
        ocsp_cert: T0 + 1,
        ..Deadlines::default()
    };
    let (reuse, clock) = clocked(300);
    let source = Documents::new(&clock, &d, NrasOcspMode::Required);
    let lease = reuse.key(&source, "m").await.unwrap();
    assert!(!lease.reused);
    clock.store(T0 + 2, Ordering::SeqCst);
    match reuse.seal(&lease, b"q", &[0; 32]).map(drop) {
        Err(Unsealed::WindowClosed { now, until }) => assert_eq!((now, until), (T0 + 2, T0 + 1)),
        other => panic!("{other:?}"),
    }
    // The next request verifies again, on the same documents: refused, never sealed.
    let got = reuse.key(&source, "m").await.map(drop);
    assert!(matches!(got, Err(KeyRefusal::Unverified { .. })), "{got:?}");
    assert_eq!(source.counts(), (2, 0));

    let (reuse, clock) = clocked(300);
    let source = Documents::new(&clock, &d, NrasOcspMode::Transparent);
    let lease = reuse.key(&source, "m").await.unwrap();
    clock.store(T0 + 2, Ordering::SeqCst);
    assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok());
    let lease = reuse.key(&source, "m").await.unwrap();
    assert!(!lease.reused);
    assert_eq!(source.counts(), (2, 1));
}

/// Two OCSP standings, the first `good` until T0 + 1, the second unreadable, under `required`:
/// the key is handed to nobody, so never sealed at T0 + 2 nor at T0; and a deadline `verify_key`
/// holds the evidence to that does not read alone (Google's endorsement) refuses the key at the
/// very time of its verification. Under `transparent` the unreadable standing stops the reuse.
#[tokio::test]
async fn a_use_bound_that_does_not_read_refuses_the_key_at_its_verification() {
    let source_of = |ocsp| {
        let (reuse, clock) = clocked(300);
        let mut source = Documents::new(&clock, &Deadlines::default(), ocsp);
        source.standings = vec![
            good(T0 + 1 - OCSP_AGE, T0 + 50_000),
            "x5c intermediate (serial 0b): good (thisUpdate x, nextUpdate y)".to_string(),
        ];
        (reuse, clock, source)
    };
    let (reuse, clock, source) = source_of(NrasOcspMode::Required);
    let got = reuse.key(&source, "m").await.map(drop);
    assert!(matches!(got, Err(KeyRefusal::Unverified { .. })), "{got:?}");
    clock.store(T0 + 2, Ordering::SeqCst);
    let got = reuse.key(&source, "m").await.map(drop);
    assert!(matches!(got, Err(KeyRefusal::Unverified { .. })), "{got:?}");
    assert_eq!(source.counts(), (2, 0));

    let (reuse, _, source) = source_of(NrasOcspMode::Transparent);
    for n in 1..=2 {
        let lease = reuse.key(&source, "m").await.unwrap();
        assert!(!lease.reused);
        assert!(reuse.seal(&lease, b"q", &[0; 32]).is_ok());
        assert_eq!(source.counts(), (n, n));
    }

    let (reuse, clock) = clocked(300);
    let mut source = Documents::new(&clock, &Deadlines::default(), NrasOcspMode::Required);
    source.collateral["gce_endorsement_b64"] = json!(b64(&endorsement(&[])));
    let got = reuse.key(&source, "m").await.map(drop);
    assert!(matches!(got, Err(KeyRefusal::Unverified { .. })), "{got:?}");
    assert_eq!(source.counts(), (1, 0));
    assert_eq!(clock.load(Ordering::SeqCst), T0);
}
