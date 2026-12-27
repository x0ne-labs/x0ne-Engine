//! The client's verdict on a cloud TD, computed on the client's machine from
//! the attestation document and its own anchors, in order:
//! the image reference's log proof, clock, config, binding, quote and live
//! Intel collateral, Google firmware endorsement, event log against the image
//! reference, GPU, model. The reference was admitted when the relay started
//! (`reference::load`); its log proof must still hold when the TD's document
//! comes (`transparency::Logged::fresh_at`), as a new admission would
//! require: past it, refused with the log's code, 100.
//!
//! Nothing but `GET /v2/attestation` has been sent when this runs, and
//! nothing but `GET /v2/attestation/session` is sent unless it returns `Ok`
//! and that connection's session quote (and, with the GPU product, its GPU
//! evidence) passes [`SessionCheck`](crate::remote_verify::SessionCheck).
//!
//! Under an SEV-SNP reference ([`Pinned::Snp`](crate::remote_verify::Pinned::Snp)) the order is the
//! reference's log proof, clock and AMD CRL, config, binding, SEV-SNP report against the reference's policy and
//! predicted launch digests, GPU, model
//! ([`verify_snp_document`](crate::remote_verify::verify_snp_document)); a session
//! pins one TEE and never falls back to the other.

use crate::attest_v2::{unb64, Document};
use crate::binding::BindingV2;
use crate::cloud_config::{hex, unhex32, Loaded};
use crate::model_key_wire::TDX_QUOTE_REPORT_DATA_AT;
use crate::pcs::TrustAnchor;
use crate::tls::{ServerPin, TlsIdentity};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use x0ne_confidential::model::{AttestationEvidence, EvidenceFormat, Verdict, VerifierStrength};
use x0ne_confidential::policy::VerificationPolicy;

/// The clock may differ from Intel's by this much; more is a wrong clock.
pub const CLOCK_SKEW_SECS: u64 = crate::nras::CLOCK_SKEW_SECS;
const PCS_TIMEOUT_SECS: u64 = 20;
const MAX_COLLATERAL_BYTES: usize = 4 * 1024 * 1024;

/// The firmware line of [`LIMITATIONS`]: what pinning RTMR0 to the endorsed
/// binary (`rtmr0.policy` `gce-endorsed`, the only policy admitted) leaves.
pub const FIRMWARE_LIMITATION_GCE_ENDORSED: &str = "Google's firmware: the binary Google signed is the one this TD measured (MRTD recomputed here), but its source is not published and its code is not audited; RTMR0 is pinned to the reference's host events (TD HOB, Secure Boot variables, ACPI tables, boot variables) as one boot showed them, not audited; Google's signing key can endorse any binary";

/// What the client does not establish, said in every verdict.
pub const LIMITATIONS: &[&str] = &[
    "this machine: software in the same session can read the local key and the questions",
    FIRMWARE_LIMITATION_GCE_ENDORSED,
    "revocations: the TD's PCK certificate is checked against Intel's PCK CRL, and its PCK CA and Intel's TCB signing certificate against Intel's root CA CRL, both fetched live at each verdict (the root CA CRL is issued for a year and judged by its own window); the NRAS signing chain's revocation is judged from the OCSP responses the document staples, under the policy the verdict names, a verified revoked refusing under every policy; no TD staples them yet, and the verdict says so",
    "the GPU verdict is NVIDIA's NRAS service; each connection's GPU evidence answers a nonce derived from that connection's TLS exporter and TDX quote, so the TD holding this TLS session asked for it, but CPU and GPU are bound by the TD's software, not by hardware (Hopper's GPU report names no VM): the link falls with the CPU TEE (TEE.fail)",
    "physical attacks on memory and side channels are out of scope",
    "a compromise of the Intel, NVIDIA or Google roots defeats this verdict",
    "availability: Google may stop a spot VM; it sees timing, sizes, IP addresses and the bill",
    "the image reference (the installed one or your --reference) is checked against the x0ne archive key pinned in this build: whoever holds its signing subkey can sign any image, and a revocation reaches you only with a new build",
    "the prompt commitment in a receipt is not opened by the relay (the chat template is applied in the TD)",
    "a streamed answer's text is passed on before its receipt is verified: only text followed by a final chunk with receipt_verified is covered, and text kept above an error is unverified",
    "the model's own behaviour",
];

/// The client's anchors. Production values only through [`Anchors::production`].
pub struct Anchors {
    pub tdx: TrustAnchor,
    pub nras_intermediate_pins: Vec<crate::nras::NrasIntermediatePin>,
    pub gce_root_der: Vec<u8>,
    pub pcs_base_url: String,
    /// Where the pinned Intel root publishes its CRL (its CRL distribution point).
    pub root_crl_url: String,
    pub gce_bucket_base_url: String,
    /// The minimum TCB evaluation and the maximum age of Intel's collateral.
    pub tcb_policy: crate::tcb::TcbPolicy,
    /// How the NRAS signing chain's revocation is judged from the OCSP
    /// responses the document staples (`nras.ocsp_b64`): `transparent` in
    /// production, named in every verdict; a verified revoked refuses either way.
    pub nras_ocsp: crate::nras_ocsp::NrasOcspPolicy,
    /// The pinned AMD roots and the KDS that serves their CRLs (SEV-SNP).
    pub snp: crate::snp::SnpAnchors,
}

impl Anchors {
    pub fn production() -> Self {
        Self {
            tdx: TrustAnchor::intel_production(),
            nras_intermediate_pins: crate::nras::NVIDIA_NRAS_GPU_INTERMEDIATE_PINS.to_vec(),
            gce_root_der: crate::gce_endorsement::ROOT_1_DER.to_vec(),
            pcs_base_url: crate::tcb::PCS_BASE_URL.into(),
            root_crl_url: crate::tcb::INTEL_SGX_ROOT_CA_CRL_URL.into(),
            gce_bucket_base_url: crate::gce_endorsement::BUCKET_BASE_URL.into(),
            tcb_policy: crate::tcb::TcbPolicy::production(),
            nras_ocsp: crate::nras_ocsp::NrasOcspPolicy::production(),
            snp: crate::snp::SnpAnchors::production(),
        }
    }

    /// SHA-256 of the Google root's SPKI: what a reference names in `mrtd.root_spki_sha256`.
    pub fn gce_root_spki_sha256_hex(&self) -> Result<String, String> {
        crate::tls::spki_sha256_of_cert(&self.gce_root_der).map(|d| hex(&d))
    }
}

/// What this session expects the TD to prove.
pub struct Expectations<'a> {
    pub config: &'a Loaded,
    /// The SPKI of the server this connection shook hands with.
    pub tls_spki_sha256: [u8; 32],
    pub machine_type: &'a str,
    pub reference: &'a crate::reference::Loaded,
    pub catalog_entry: &'a crate::registry::Entry,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Refusal {
    /// 65 measurement or verdict, 66 not cryptographic, 75 NRAS, 76 Intel
    /// or Google unreachable, 77 model, 87 clock, 88 channel not bound,
    /// 89 reference unusable, 104 reference reporting RTMR0 instead of
    /// pinning it (`reference::EXIT_RTMR0_UNPINNED`).
    pub code: i32,
    pub reason: String,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (exit {})", self.reason, self.code)
    }
}

/// What was established, for the status page and the audit file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub verdict: serde_json::Value,
    pub environment: String,
    pub session_pubkey_hex: String,
    pub model_name: String,
    pub model_digest_hex: String,
    pub tcb_platform: String,
    pub tcb_qe: String,
    pub endorsement_signer: String,
    pub endorsement_timestamp_unix: u64,
    pub firmware_svn: u32,
    pub mrtd_hex: String,
    pub image_name: String,
    pub image_version: String,
    pub rtmr0_hex: String,
    pub rtmr0_known: Option<bool>,
    /// RTMR0 pinned (reference policy `gce-endorsed`), not only reported.
    #[serde(default)]
    pub rtmr0_pinned: bool,
    /// SHA-384 of the firmware binary this client fetched, checked against
    /// Google's endorsement and measured (empty in an SEV-SNP verdict).
    #[serde(default)]
    pub firmware_sha384_hex: String,
    pub sections: Vec<String>,
    pub gpu_count: usize,
    pub reference_path: String,
    pub reference_sha256_hex: String,
    pub reference_explicit: bool,
    /// The archive subkey that signed the reference, and when.
    #[serde(default)]
    pub reference_signer_subkey: String,
    #[serde(default)]
    pub reference_signed_at_unix: u64,
    pub summary: Vec<String>,
    pub limitations: Vec<String>,
    /// SEV-SNP sessions only; the TDX fields above then say "not
    /// applicable" or stay empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snp: Option<SnpView>,
    /// What this verdict says about the platform's patch level: Intel's
    /// latest collateral or AMD's bulletins (`tcb_disclosure`, 2026-10-28).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tcb: Option<crate::tcb_disclosure::TcbDisclosure>,
}

fn refuse(code: i32, reason: impl Into<String>) -> Refusal {
    Refusal {
        code,
        reason: reason.into(),
    }
}

// ── HTTP dates ───────────────────────────────────────────────────────────────

const DAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// `(year, month, day, hour, minute, second)` in UTC.
pub fn civil_from_unix(unix: u64) -> (i64, i64, i64, u64, u64, u64) {
    let days = (unix / 86400) as i64;
    let secs = unix % 86400;
    let (y, m, d) = civil_from_days(days);
    (y, m, d, secs / 3600, secs % 3600 / 60, secs % 60)
}

/// `2026-10-12T21-09Z`: a file-name-safe UTC stamp to the minute.
pub fn file_stamp(unix: u64) -> String {
    let (y, m, d, hh, mm, _) = civil_from_unix(unix);
    format!("{y:04}-{m:02}-{d:02}T{hh:02}-{mm:02}Z")
}

/// RFC 7231 IMF-fixdate, `Sun, 06 Nov 1994 08:49:37 GMT`.
pub fn http_date(unix: u64) -> String {
    let days = (unix / 86400) as i64;
    let secs = unix % 86400;
    let (y, m, d) = civil_from_days(days);
    format!(
        "{}, {:02} {} {:04} {:02}:{:02}:{:02} GMT",
        DAYS[(days.rem_euclid(7)) as usize],
        d,
        MONTHS[(m - 1) as usize],
        y,
        secs / 3600,
        secs % 3600 / 60,
        secs % 60
    )
}

/// An IMF-fixdate's fields are unsigned decimals (`tcb::date_field`):
/// `str::parse` alone reads a sign, and a year of any length overflows the
/// day count.
pub fn parse_http_date(s: &str) -> Option<u64> {
    use crate::tcb::date_field as digits;
    let (_, rest) = s.trim().split_once(", ")?;
    let mut it = rest.split(' ');
    let d = digits(it.next()?, 2)?;
    let month = it.next()?;
    let m = MONTHS.iter().position(|x| *x == month)? as i64 + 1;
    let y = digits(it.next()?, 4)?;
    let mut t = it.next()?.split(':');
    let hh = digits(t.next()?, 2)?;
    let mm = digits(t.next()?, 2)?;
    let ss = digits(t.next()?, 2)?;
    if it.next()? != "GMT"
        || it.next().is_some()
        || !(1..=31).contains(&d)
        || hh > 23
        || mm > 59
        || ss > 60
    {
        return None;
    }
    u64::try_from(days_from_civil(y, m, d) * 86400 + hh * 3600 + mm * 60 + ss).ok()
}

// ── Intel PCS, fetched by the client ─────────────────────────────────────────

pub struct Collateral {
    pub body: String,
    pub chain_pem: String,
    pub date_unix: Option<u64>,
}

fn percent_decode(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' => {
                out.push(u8::from_str_radix(s.get(i + 1..i + 3)?, 16).ok()?);
                i += 3;
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8(out).ok()
}

/// Pauses before the second and third GET to Intel (PCS, root CA CRL), after
/// a transport error, a 5xx or a 429 only. With 20 s per GET, one document
/// takes 63 s at most. 2026-11-06: one transport error refused a paid VM (76).
pub const PCS_RETRY_PAUSES_SECS: [u64; 2] = [1, 2];

/// One failed GET: why, and whether another may pass.
struct Failed {
    retry: bool,
    why: String,
}

/// reqwest's summary and the causes under it, without its copy of the URL:
/// "error sending request" alone does not say what failed.
fn cause_chain(e: reqwest::Error) -> String {
    let e = e.without_url();
    let mut out = e.to_string();
    let mut next = std::error::Error::source(&e);
    while let Some(cause) = next {
        let said = cause.to_string();
        if !out.ends_with(&said) {
            out.push_str(": ");
            out.push_str(&said);
        }
        next = cause.source();
    }
    out
}

/// GET `url` at Intel, `read` taking a 2xx answer, retried as
/// [`PCS_RETRY_PAUSES_SECS`] says; an error after a retry names the attempts.
async fn pcs_get<T, F, Fut>(http: &reqwest::Client, url: &str, read: F) -> Result<T, String>
where
    F: Fn(reqwest::Response) -> Fut,
    Fut: std::future::Future<Output = Result<T, Failed>>,
{
    let mut pauses = PCS_RETRY_PAUSES_SECS.iter();
    let mut attempts = 1;
    loop {
        let sent = http
            .get(url)
            .timeout(std::time::Duration::from_secs(PCS_TIMEOUT_SECS))
            .send()
            .await;
        let failed = match sent {
            Ok(resp) if resp.status().is_success() => match read(resp).await {
                Ok(v) => return Ok(v),
                Err(f) => f,
            },
            Ok(resp) => {
                let s = resp.status();
                Failed {
                    retry: s.is_server_error() || s == reqwest::StatusCode::TOO_MANY_REQUESTS,
                    why: format!("PCS answered {s} for {url}"),
                }
            }
            Err(e) => Failed {
                retry: !(e.is_builder() || e.is_redirect()),
                why: format!("GET {url}: {}", cause_chain(e)),
            },
        };
        match pauses.next().filter(|_| failed.retry) {
            Some(secs) => tokio::time::sleep(std::time::Duration::from_secs(*secs)).await,
            None if attempts == 1 => return Err(failed.why),
            None => return Err(format!("{} ({attempts} attempts)", failed.why)),
        }
        attempts += 1;
    }
}

/// A PCS body: past the cap is final, a broken transfer may pass again.
async fn pcs_body(resp: reqwest::Response) -> Result<Vec<u8>, Failed> {
    use crate::http_body::BodyError;
    crate::http_body::read_body(resp, MAX_COLLATERAL_BYTES)
        .await
        .map_err(|e| match e {
            BodyError::Over(_) => Failed {
                retry: false,
                why: format!("PCS body: {e}"),
            },
            BodyError::Transfer(t) => Failed {
                retry: true,
                why: format!("PCS body: {}", cause_chain(t)),
            },
        })
}

pub async fn fetch_pcs(http: &reqwest::Client, url: &str) -> Result<Collateral, String> {
    pcs_get(http, url, |resp| async move {
        let bad = |why: &str| Failed {
            retry: false,
            why: why.into(),
        };
        let date_unix = resp
            .headers()
            .get(reqwest::header::DATE)
            .and_then(|v| v.to_str().ok())
            .and_then(parse_http_date);
        let chain_encoded = ["TCB-Info-Issuer-Chain", "SGX-Enclave-Identity-Issuer-Chain"]
            .iter()
            .find_map(|h| resp.headers().get(*h))
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
            .ok_or_else(|| bad("PCS answer carries no issuer-chain header"))?;
        let chain_pem = percent_decode(&chain_encoded)
            .ok_or_else(|| bad("issuer-chain header is not valid percent-encoding"))?;
        let body = pcs_body(resp).await?;
        Ok(Collateral {
            body: String::from_utf8(body).map_err(|_| bad("PCS body is not UTF-8"))?,
            chain_pem,
            date_unix,
        })
    })
    .await
}

/// Intel's `early` tcbInfo and QE identity for a transparent verdict, or
/// why they could not be fetched: named in the verdict, never a refusal.
/// Where [`sdk_collateral`] fetches: the relay's own [`Anchors`] URLs.
#[derive(Debug, Clone)]
pub struct CollateralSources {
    pub pcs_base_url: String,
    pub root_crl_url: String,
    pub gce_bucket_base_url: String,
}

/// The collateral an SDK verifies a key document of this session's TD with
/// (`x0ne_sdk::attest::Collateral`), fetched as the relay fetches its own:
/// Intel's tcbInfo and QE identity, both `standard` and `early`, the PCK
/// CRL, the root CA's CRL, Google's launch endorsement of the quote's MRTD
/// and the firmware binary it names. All signed by Intel or Google, or
/// named by what Google signed: the SDK checks them, not this relay. An
/// answer Intel did not give is left empty, for the SDK's policy to judge;
/// the CRLs, the endorsement and the binary are required.
pub async fn sdk_collateral(
    http: &reqwest::Client,
    sources: &CollateralSources,
    quote: &[u8],
) -> Result<x0ne_sdk::attest::Collateral, String> {
    use crate::tcb::PcsUpdate::{Early, Standard};
    use base64::Engine as _;
    let anchors = sources;
    let base = anchors.pcs_base_url.as_str();
    let fmspc = crate::tcb::pck_tcb(quote)
        .map_err(|e| format!("platform identity: {e}"))?
        .fmspc_hex;
    let fmspc = fmspc.as_str();
    let ca = crate::tcb::pck_crl_ca(quote).map_err(|e| format!("platform identity: {e}"))?;
    let mrtd = x0ne_confidential::tdx_quote::parse(quote)
        .map_err(|e| format!("TDX quote: {e:?}"))?
        .mr_td;
    // Seven GETs, none of which waits for another's answer: together, each
    // read where a serial run read it, so the error is the serial one.
    let urls = [Early, Standard].map(|update| {
        (
            crate::tcb::pcs_tcb_url_for(base, fmspc, update),
            crate::tcb::pcs_qe_identity_url_for(base, update),
        )
    });
    let pck_crl_url = crate::tcb::pcs_pck_crl_url(base, ca);
    let mut abreast = crate::abreast::Abreast::new();
    let [early, standard] = urls.each_ref().map(|(tcb_url, qe_url)| {
        (
            abreast.start(fetch_pcs(http, tcb_url)),
            abreast.start(fetch_pcs(http, qe_url)),
        )
    });
    let pck_crl = abreast.start(fetch_pcs_der(http, &pck_crl_url));
    let root_crl = abreast.start(fetch_pcs_der(http, &anchors.root_crl_url));
    let endorsement = abreast.start(crate::gce_endorsement::fetch(
        http,
        &anchors.gce_bucket_base_url,
        &mrtd,
    ));
    let pair = |t: Result<Collateral, String>, q: Result<Collateral, String>| match (t, q) {
        (Ok(t), Ok(q)) => (t.body, t.chain_pem, q.body, q.chain_pem),
        _ => Default::default(),
    };
    let (tcb_info, tcb_info_chain_pem, qe_identity, qe_identity_chain_pem) =
        pair(abreast.read(early.0).await, abreast.read(early.1).await);
    let (
        tcb_info_standard,
        tcb_info_standard_chain_pem,
        qe_identity_standard,
        qe_identity_standard_chain_pem,
    ) = pair(
        abreast.read(standard.0).await,
        abreast.read(standard.1).await,
    );
    let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
    let pck_crl = abreast
        .read(pck_crl)
        .await
        .map_err(|e| format!("PCK CRL: {e}"))?;
    let root_crl = abreast
        .read(root_crl)
        .await
        .map_err(|e| format!("root CA CRL: {e}"))?;
    let endorsement = abreast
        .read(endorsement)
        .await
        .map_err(|e| format!("Google endorsement: {e}"))?
        .unwrap_or_default();
    drop(abreast);
    // The binary the endorsement names, which the SDK measures itself; an
    // endorsement that names none, or a bucket that lacks it, is left empty
    // for the SDK to refuse, as it refuses the endorsement.
    let firmware = match crate::gce_endorsement::uefi_sha384_hex_unverified(&endorsement) {
        Ok(digest) if !digest.is_empty() => {
            crate::tdvf::fetch(http, &anchors.gce_bucket_base_url, &digest)
                .await
                .map_err(|e| format!("Google firmware binary: {e}"))?
                .unwrap_or_default()
        }
        _ => Vec::new(),
    };
    Ok(x0ne_sdk::attest::Collateral {
        tcb_info,
        tcb_info_chain_pem,
        qe_identity,
        qe_identity_chain_pem,
        tcb_info_standard,
        tcb_info_standard_chain_pem,
        qe_identity_standard,
        qe_identity_standard_chain_pem,
        pck_crl_der_b64: b64(&pck_crl),
        root_ca_crl_der_b64: b64(&root_crl),
        gce_endorsement_b64: b64(&endorsement),
        gce_firmware_b64: b64(&firmware),
        nras_answer: String::new(),
        nras_jwks: String::new(),
    })
}

/// The two GETs together; the tcbInfo's failure is the one named when both fail.
async fn fetch_early(
    http: &reqwest::Client,
    base: &str,
    fmspc_hex: &str,
) -> Result<(Collateral, Collateral), String> {
    let (tcb_url, qe_url) = (
        crate::tcb::pcs_tcb_url(base, fmspc_hex),
        crate::tcb::pcs_qe_identity_url(base),
    );
    let mut abreast = crate::abreast::Abreast::new();
    let t = abreast.start(fetch_pcs(http, &tcb_url));
    let q = abreast.start(fetch_pcs(http, &qe_url));
    let t = abreast
        .read(t)
        .await
        .map_err(|e| format!("early tcbInfo not fetched: {e}"))?;
    let q = abreast
        .read(q)
        .await
        .map_err(|e| format!("early QE identity not fetched: {e}"))?;
    Ok((t, q))
}

/// GET one binary PCS answer (the PCK CRL, DER): status and size checked.
pub async fn fetch_pcs_der(http: &reqwest::Client, url: &str) -> Result<Vec<u8>, String> {
    pcs_get(http, url, pcs_body).await
}

// ── The verdict ──────────────────────────────────────────────────────────────

/// The firmware binary `endorsement` names, from Google's bucket: its
/// SHA-384 is the signed one and the MRTD it measures is the quote's (65).
/// A bucket that cannot be read refuses with 76, a binary it lacks with 65.
async fn endorsed_firmware(
    http: &reqwest::Client,
    anchors: &Anchors,
    endorsement: &crate::gce_endorsement::Endorsement,
    quote_mrtd: &[u8; 48],
) -> Result<crate::tdvf::EndorsedFirmware, Refusal> {
    let digest = &endorsement.uefi_sha384_hex;
    crate::tdvf::object_name(digest).map_err(|e| {
        refuse(
            65,
            format!("firmware: the Google endorsement names no firmware binary: {e}"),
        )
    })?;
    let binary = crate::tdvf::fetch(http, &anchors.gce_bucket_base_url, digest)
        .await
        .map_err(|e| {
            refuse(
                76,
                format!("Google bucket unreachable: firmware binary: {e}"),
            )
        })?
        .ok_or_else(|| {
            refuse(
                65,
                format!("firmware: Google's bucket has no firmware binary {digest}"),
            )
        })?;
    crate::tdvf::verify_endorsed(&binary, endorsement, quote_mrtd)
        .map_err(|e| refuse(65, format!("firmware: {e}")))
}

pub async fn verify_document(
    doc: &Document,
    exp: &Expectations<'_>,
    anchors: &Anchors,
    http: &reqwest::Client,
    now: u64,
) -> Result<(Report, crate::tcb::JudgedQe), Refusal> {
    // 0. The reference's log proof, admitted when the relay started: past
    // its date a new admission is refused as stale, and so is this verdict.
    exp.reference.logged().fresh_at(now).map_err(|why| {
        refuse(
            crate::transparency::EXIT_NOT_LOGGED,
            format!("image reference {}: {why}", exp.reference.path.display()),
        )
    })?;
    if doc.schema != crate::attest_v2::SCHEMA {
        return Err(refuse(
            88,
            format!(
                "attestation schema {:?}, expected {:?}",
                doc.schema,
                crate::attest_v2::SCHEMA
            ),
        ));
    }
    if doc.snp.is_some() {
        return Err(refuse(
            88,
            "the TD sent AMD SEV-SNP evidence and this session pins an Intel TDX image: refused, no fallback",
        ));
    }
    // 1. The clock, against Intel's, on the QE identity the acceptance
    // stands on: `standard` under the transparent policy, `early` under strict.
    let update = anchors.tcb_policy.acceptance_update();
    let qe = fetch_pcs(
        http,
        &crate::tcb::pcs_qe_identity_url_for(&anchors.pcs_base_url, update),
    )
    .await
    .map_err(|e| refuse(76, format!("Intel PCS unreachable: {e}")))?;
    let intel_now = qe
        .date_unix
        .ok_or_else(|| refuse(87, "clock cannot be checked: Intel PCS sent no Date header"))?;
    if now.abs_diff(intel_now) > CLOCK_SKEW_SECS {
        return Err(refuse(
            87,
            format!("clock is wrong: this machine says {now}, Intel PCS says {intel_now} (more than {CLOCK_SKEW_SECS} s apart)"),
        ));
    }
    // 2-3. The config and the binding.
    let binding = check_config_and_binding(doc, exp.config, &exp.tls_spki_sha256)?;
    let report_data = binding.tdx_report_data();
    // 4. The quote: DCAP to the pinned Intel root, then live collateral.
    let quote = unb64(&doc.tdx.quote_b64).map_err(|e| refuse(65, format!("quote_b64: {e}")))?;
    let chain = crate::pcs::verify_tdx_chain(&quote, &anchors.tdx, now)
        .map_err(|e| refuse(65, format!("TDX quote: {e}")))?;
    if !binding.matches(&chain.report_data) {
        return Err(refuse(
            88,
            "the quote does not bind this channel: report_data differs from SHA-512 over the session key, this connection's TLS key and this session's config",
        ));
    }
    let claims = x0ne_confidential::tdx_quote::parse(&quote)
        .map_err(|e| refuse(65, format!("TDX quote: {e:?}")))?;
    let fmspc = crate::tcb::pck_tcb(&quote)
        .map_err(|e| refuse(65, format!("platform identity: {e}")))?
        .fmspc_hex;
    // The quote is Intel's and binds this channel: what is left to fetch
    // that waits for no other answer is asked for together (tcbInfo, the
    // `early` pair, both CRLs, Google's endorsement). Each answer is read
    // below where a serial run fetched it, so the checks keep their order
    // and a refusal is the serial one; one that refuses drops the GETs not
    // read yet. The firmware binary waits for the verified endorsement.
    let ca = crate::tcb::pck_crl_ca(&quote);
    let tcb_url = crate::tcb::pcs_tcb_url_for(&anchors.pcs_base_url, &fmspc, update);
    let pck_crl_url = ca
        .as_ref()
        .ok()
        .map(|ca| crate::tcb::pcs_pck_crl_url(&anchors.pcs_base_url, ca));
    let mut abreast = crate::abreast::Abreast::new();
    let tcb = abreast.start(fetch_pcs(http, &tcb_url));
    let early = match update {
        crate::tcb::PcsUpdate::Early => None,
        crate::tcb::PcsUpdate::Standard => {
            Some(abreast.start(fetch_early(http, &anchors.pcs_base_url, &fmspc)))
        }
    };
    let crl = abreast.start(async {
        match &pck_crl_url {
            Some(url) => fetch_pcs_der(http, url).await,
            // Never read: the CA that names no CRL refuses first, below.
            None => Err("the PCK names no CRL".to_string()),
        }
    });
    let root_crl = abreast.start(fetch_pcs_der(http, &anchors.root_crl_url));
    let blob = abreast.start(crate::gce_endorsement::fetch(
        http,
        &anchors.gce_bucket_base_url,
        &claims.mr_td,
    ));
    let tcb = abreast
        .read(tcb)
        .await
        .map_err(|e| refuse(76, format!("Intel PCS unreachable: {e}")))?;
    // Transparent: Intel's latest (`early`) answer too, named in the verdict;
    // one that cannot be fetched is said so, not refused.
    let early = match early {
        None => None,
        Some(early) => Some(abreast.read(early).await),
    };
    let latest = early.as_ref().map(|r| {
        r.as_ref()
            .map(|(t, q)| crate::tcb::Collateral {
                tcb_body: &t.body,
                tcb_chain_pem: &t.chain_pem,
                qe_body: &q.body,
                qe_chain_pem: &q.chain_pem,
            })
            .map_err(Clone::clone)
    });
    let judgement = crate::tcb::judge_live(
        &quote,
        &crate::tcb::Collateral {
            tcb_body: &tcb.body,
            tcb_chain_pem: &tcb.chain_pem,
            qe_body: &qe.body,
            qe_chain_pem: &qe.chain_pem,
        },
        latest,
        &anchors.tdx,
        now,
        &anchors.tcb_policy,
    )
    .map_err(|e| refuse(76, format!("live Intel TCB: {e}")))?;
    let (platform, qe_status) = judgement.statuses();
    let disclosure = crate::tcb_disclosure::TcbDisclosure::intel(
        &judgement,
        anchors.tcb_policy.min_tcb_evaluation_data_number,
        anchors.tcb_policy.max_collateral_age_secs,
        now,
    );
    // The PCK itself: a key extracted from one machine signs genuine-looking
    // quotes (TEE.fail, 2025); Intel revokes it on the PCK CRL.
    ca.map_err(|e| refuse(65, format!("platform identity: {e}")))?;
    let crl = abreast
        .read(crl)
        .await
        .map_err(|e| refuse(76, format!("Intel PCS unreachable: PCK CRL: {e}")))?;
    crate::tcb::verify_pck_crl(&quote, &crl, &anchors.tdx, now, &anchors.tcb_policy).map_err(
        |e| match e {
            crate::tcb::TcbRejected::PckRevoked { .. } => refuse(65, format!("TDX quote: {e}")),
            _ => refuse(76, format!("live Intel {e}")),
        },
    )?;
    // What the root issued, the PCK CA and the TCB signer: Intel's root CA CRL.
    let root_crl = abreast
        .read(root_crl)
        .await
        .map_err(|e| refuse(76, format!("Intel root CA CRL unreachable: {e}")))?;
    let mut signer_chains: Vec<&str> = vec![&tcb.chain_pem, &qe.chain_pem];
    if let Some(Ok((t, q))) = &early {
        signer_chains.extend([t.chain_pem.as_str(), q.chain_pem.as_str()]);
    }
    crate::tcb::verify_root_crl(&quote, &signer_chains, &root_crl, &anchors.tdx, now).map_err(
        |e| match e {
            crate::tcb::TcbRejected::CaRevoked { .. } => refuse(65, format!("TDX quote: {e}")),
            _ => refuse(76, format!("live Intel {e}")),
        },
    )?;
    // 5. MRTD: Google's launch endorsement for exactly this firmware.
    let reference = &exp.reference.reference;
    let root_spki = anchors
        .gce_root_spki_sha256_hex()
        .map_err(|e| refuse(89, e))?;
    if reference.mrtd.root_spki_sha256 != root_spki {
        return Err(refuse(
            89,
            format!(
                "reference {} names Google root {} but this verifier pins {}",
                exp.reference.path.display(),
                reference.mrtd.root_spki_sha256,
                root_spki
            ),
        ));
    }
    let blob = abreast
        .read(blob)
        .await
        .map_err(|e| refuse(76, format!("Google endorsement bucket unreachable: {e}")))?
        .ok_or_else(|| {
            refuse(
                65,
                format!(
                    "MRTD {} has no Google launch endorsement",
                    hex(&claims.mr_td)
                ),
            )
        })?;
    let endorsement = crate::gce_endorsement::verify(&blob, &anchors.gce_root_der, now)
        .map_err(|e| refuse(65, format!("Google endorsement: {e}")))?;
    crate::reference::check_mrtd(reference, exp.machine_type, &endorsement, &claims.mr_td)
        .map_err(|e| refuse(65, format!("MRTD: {e}")))?;
    // The binary the endorsement names: Google's signature over its SHA-384,
    // and the MRTD computed here from it. Every admitted reference pins RTMR0
    // to it (`gce-endorsed`, `reference::load`); `check_image_with` refuses
    // one that does not.
    let firmware = endorsed_firmware(http, anchors, &endorsement, &claims.mr_td).await?;
    // 6. The event log against the image reference.
    let log = unb64(&doc.tdx.ccel_b64).map_err(|e| refuse(65, format!("ccel_b64: {e}")))?;
    let events = crate::ccel::parse(&log).map_err(|e| refuse(65, format!("CCEL: {e}")))?;
    let image = crate::reference::check_image_with(
        reference,
        exp.machine_type,
        &claims,
        &events,
        &firmware,
    )
    .map_err(|e| refuse(65, format!("image: {e}")))?;
    // 7. The GPU, under a pinned NVIDIA intermediate (004 or 005), for the v2 nonce.
    let gpu_required = exp.config.config.gpu_required();
    let evidence = AttestationEvidence {
        format: EvidenceFormat::TdxQuote,
        payload: quote.clone(),
        collected_at_unix: now,
    };
    let policy = VerificationPolicy {
        workload_name: "x0ne-infer".into(),
        accepted_cpu: vec![x0ne_confidential::model::TeeTechnology::IntelTdx],
        require_gpu_cc_on: gpu_required,
        expected_measurements: vec![],
    };
    let mut per_gpu = Vec::new();
    let mut serials = Vec::new();
    let mut ocsp = Vec::new();
    if gpu_required {
        (per_gpu, serials, ocsp, _) = doc_gpu(doc, &binding, anchors, now)?;
    }
    let verdict = if gpu_required {
        crate::verify::cryptographic_with_anchors(
            &crate::verify::CompositeEvidence {
                tdx: &evidence,
                nras_token: &doc.nras.overall_token,
                nras_jwks: &doc.nras.jwks,
                nonce_hex: &binding.gpu_nonce_hex(),
                expected_tdx_report_data: &report_data,
                nras_per_gpu: &per_gpu,
                local_gpu_serials: &serials,
                nras_ocsp_responses: &ocsp,
                nras_ocsp: &anchors.nras_ocsp,
            },
            &policy,
            now,
            &anchors.tdx,
            &anchors.nras_intermediate_pins,
            Some((platform.as_str(), qe_status.as_str())),
        )
    } else {
        crate::verify::cryptographic_tdx_after_live_tcb_with_anchor(
            &evidence,
            &policy,
            now,
            &anchors.tdx,
            &report_data,
            &platform,
            &qe_status,
        )
    };
    let (identity, verifier) = match &verdict {
        Verdict::Rejected { reason, .. } => {
            return Err(refuse(65, format!("verdict rejected: {reason}")))
        }
        Verdict::Verified { strength, .. } if *strength != VerifierStrength::Cryptographic => {
            return Err(refuse(
                66,
                format!("verdict is {strength:?}, not cryptographic"),
            ))
        }
        Verdict::Verified {
            identity, verifier, ..
        } => (identity.clone(), verifier.clone()),
    };
    // 8. The model: the name asked for, the catalog's files.
    check_model(doc, exp.config, exp.catalog_entry)?;

    let mut limitations: Vec<String> = LIMITATIONS.iter().map(|s| (*s).to_string()).collect();
    limitations.extend(image.warnings.iter().cloned());
    limitations.push(format!("verdict verifier: {verifier}"));
    if exp.reference.explicit {
        limitations.push(format!(
            "image reference given explicitly: {} (sha256 {})",
            exp.reference.path.display(),
            exp.reference.sha256_hex
        ));
    }
    // `check_image_with` pinned it or refused: no other note.
    debug_assert!(image.rtmr0_pinned);
    let rtmr0_note =
        "; RTMR0 pinned (the endorsed firmware's configuration volume, the reference's host events)";
    let accepted_under = match judgement.mode {
        crate::tcb::TcbMode::Strict => format!(
            "Intel PCS, fetched now: TCB evaluation {} or later, collateral at most {} s old",
            anchors.tcb_policy.min_tcb_evaluation_data_number,
            anchors.tcb_policy.max_collateral_age_secs
        ),
        crate::tcb::TcbMode::Transparent => format!(
            "Intel PCS standard collateral, fetched now: TCB evaluation {}, collateral at most {} s old; transparent TCB policy, Intel's latest collateral on the TCB line",
            judgement.accepted.tcb_evaluation,
            anchors.tcb_policy.max_collateral_age_secs
        ),
    };
    let mut summary = vec![
        format!(
            "CPU   Intel TDX quote genuine, TCB {} / QE {}, TDX module identity matched, PCK not on Intel's CRL, its CA and Intel's TCB signer not on Intel's root CA CRL ({accepted_under})",
            platform.as_str(),
            qe_status.as_str(),
        ),
        format!(
            "Firm  Google-endorsed firmware binary {}... measures the quoted MRTD {}... (svn {}, signed {})",
            &firmware.sha384_hex[..8],
            &hex(&claims.mr_td)[..8],
            endorsement.tdx_svn,
            endorsement.signer_subject
        ),
        format!(
            "Image {} {} (reference signed {} by archive subkey with key ID {}{}; logged at index {} of {}, size {}): RTMR1, RTMR2 match the reference; RTMR3 empty{rtmr0_note}",
            reference.image.name,
            reference.image.version,
            crate::openpgp::utc_date(exp.reference.signed_by().signed_at_unix),
            exp.reference.signed_by().subkey_key_id(),
            if exp.reference.signed_by().test_key {
                "; TEST key, not for release"
            } else {
                ""
            },
            exp.reference.logged().index,
            exp.reference.logged().origin,
            exp.reference.logged().size,
        ),
        if gpu_required {
            format!("GPU   {} GPU(s), confidential computing on (NRAS tokens, nonce bound to this session, then to each connection's TLS exporter and quote)", doc.gpu.len())
        } else {
            "GPU   not attested: the cpu product (TDX only)".to_string()
        },
        "Link  TLS key and your session config are bound to this quote".to_string(),
        format!(
            "Model {}, digest {}... matches the catalog",
            doc.model.name,
            &doc.model.digest_hex[..8]
        ),
    ];
    summary.push(format!("TCB   {}", disclosure.line));
    let report = Report {
        verdict: serde_json::to_value(&verdict).unwrap_or_default(),
        environment: format!("{:?}", identity.environment),
        session_pubkey_hex: doc.binding.session_pubkey_hex.clone(),
        model_name: doc.model.name.clone(),
        model_digest_hex: doc.model.digest_hex.clone(),
        tcb_platform: platform.as_str().to_string(),
        tcb_qe: qe_status.as_str().to_string(),
        endorsement_signer: endorsement.signer_subject,
        endorsement_timestamp_unix: endorsement.timestamp_unix,
        firmware_svn: endorsement.tdx_svn,
        mrtd_hex: hex(&claims.mr_td),
        image_name: reference.image.name.clone(),
        image_version: reference.image.version.clone(),
        rtmr0_hex: image.rtmr0_hex,
        rtmr0_known: image.rtmr0_known,
        rtmr0_pinned: image.rtmr0_pinned,
        firmware_sha384_hex: firmware.sha384_hex,
        sections: image.sections,
        gpu_count: doc.gpu.len(),
        reference_path: exp.reference.path.display().to_string(),
        reference_sha256_hex: exp.reference.sha256_hex.clone(),
        reference_explicit: exp.reference.explicit,
        reference_signer_subkey: exp.reference.signed_by().subkey_fingerprint.clone(),
        reference_signed_at_unix: exp.reference.signed_by().signed_at_unix,
        summary,
        limitations,
        snp: None,
        tcb: Some(disclosure),
    };
    // The quoting enclave Intel's QE identity was judged on at step 4: every
    // later quote of the session is held to it (`SessionCheck::new`).
    Ok((report, judgement.quoting_enclave))
}

/// Steps 2 and 3, the same for every TEE: the config bytes this session
/// sent, then the binding of the session key, this connection's TLS key and
/// the config hash (88).
fn check_config_and_binding(
    doc: &Document,
    config: &Loaded,
    tls_spki_sha256: &[u8; 32],
) -> Result<BindingV2, Refusal> {
    // 2. The config: the exact bytes this session sent.
    let config_bytes =
        unb64(&doc.config_b64).map_err(|e| refuse(88, format!("config_b64: {e}")))?;
    if config_bytes != config.bytes {
        return Err(refuse(
            88,
            "the TD's config is not the one this session sent (bytes differ)",
        ));
    }
    // 3. The binding: session key, TLS key of THIS connection, config hash.
    let session_nonce = unhex32(&doc.binding.session_nonce_hex)
        .map_err(|e| refuse(88, format!("session_nonce_hex: {e}")))?;
    let session_pubkey = unhex32(&doc.binding.session_pubkey_hex)
        .map_err(|e| refuse(88, format!("session_pubkey_hex: {e}")))?;
    ed25519_dalek::VerifyingKey::from_bytes(&session_pubkey)
        .map_err(|e| refuse(88, format!("session_pubkey_hex: {e}")))?;
    if doc.binding.tls_spki_sha256_hex != hex(tls_spki_sha256) {
        return Err(refuse(
            88,
            format!(
                "the TD attested TLS key {} but this connection sees {}",
                doc.binding.tls_spki_sha256_hex,
                hex(tls_spki_sha256)
            ),
        ));
    }
    if doc.binding.config_sha256_hex != hex(&config.sha256) {
        return Err(refuse(
            88,
            "the TD attested another config hash than this session's",
        ));
    }
    Ok(BindingV2 {
        session_nonce,
        session_pubkey,
        tls_spki_sha256: *tls_spki_sha256,
        config_sha256: config.sha256,
    })
}

/// The document's GPUs, under a pinned NVIDIA intermediate, for the v2
/// nonce (75): the same for every TEE.
fn doc_gpu(
    doc: &Document,
    binding: &BindingV2,
    anchors: &Anchors,
    now: u64,
) -> Result<
    (
        Vec<(String, String)>,
        Vec<String>,
        Vec<Vec<u8>>,
        crate::nras::VerifiedGpu,
    ),
    Refusal,
> {
    if doc.gpu.is_empty() {
        return Err(refuse(
            75,
            "the config asked for cpu+gpu and the document attests no GPU",
        ));
    }
    let mut per_gpu = Vec::new();
    let mut serials = Vec::new();
    for g in &doc.gpu {
        per_gpu.push((g.nras_name.clone(), g.nras_token.clone()));
        serials.push(
            crate::nras::gpu_leaf_serial_decimal(&g.certificate_b64)
                .map_err(|e| refuse(75, format!("GPU {}: {e}", g.index)))?,
        );
    }
    let ocsp = stapled_ocsp(&doc.nras.ocsp_b64)?;
    let verified = crate::nras::verify_nras_attestation(
        &doc.nras.overall_token,
        &per_gpu,
        &serials,
        &doc.nras.jwks,
        &binding.gpu_nonce_hex(),
        now,
        &anchors.nras_intermediate_pins,
        &ocsp,
        &anchors.nras_ocsp,
    )
    .map_err(|e| refuse(75, format!("NRAS: {e}")))?;
    Ok((per_gpu, serials, ocsp, verified))
}

/// The OCSP responses a document staples about the NRAS signing chain
/// (`nras.ocsp_b64`), DER; one that is not base64 refuses (75).
fn stapled_ocsp(b64: &[String]) -> Result<Vec<Vec<u8>>, Refusal> {
    b64.iter()
        .enumerate()
        .map(|(i, s)| unb64(s).map_err(|e| refuse(75, format!("nras.ocsp_b64[{i}]: {e}"))))
        .collect()
}

/// Step 8, the same for every TEE: the model the config asked for, the
/// catalog's files (or the sealed file the config names), the digest every
/// receipt will carry (77).
fn check_model(
    doc: &Document,
    config: &Loaded,
    entry: &crate::registry::Entry,
) -> Result<(), Refusal> {
    if doc.model.name != config.config.model {
        return Err(refuse(
            77,
            format!(
                "the TD serves model {:?}, this session asked for {:?}",
                doc.model.name, config.config.model
            ),
        ));
    }
    let mut have: Vec<(String, String)> = doc
        .model
        .files
        .iter()
        .map(|f| (f.path.clone(), f.sha256.clone()))
        .collect();
    have.sort();
    // Sealed weights: the base model's files but the weights, the sealed
    // file the config names, and the digest the config promises (the
    // owner's, from the policy); the catalog pins neither.
    let sealed = config.config.sealed.as_ref();
    let want = match sealed {
        Some(s) => crate::model_key::sealed_files(entry, &s.sealed_sha256),
        None => crate::attest_v2::catalog_files(entry),
    };
    if have != want {
        return Err(refuse(
            77,
            match sealed {
                Some(_) => format!(
                    "the TD's files for {} are not the base model's with the sealed file the config names",
                    doc.model.name
                ),
                None => format!("the TD's files for {} are not the catalog's", doc.model.name),
            },
        ));
    }
    if unhex32(&doc.model.digest_hex).is_err() {
        return Err(refuse(
            77,
            format!("model digest {:?} is not 64 hex", doc.model.digest_hex),
        ));
    }
    // The digest every receipt will carry, against the catalog's pin: the
    // file list above says what was pulled, this says what is served.
    let pinned = match sealed {
        Some(s) => Some(s.digest_hex.as_str()),
        None => entry.digest_sha256.as_deref(),
    };
    let Some(pinned) = pinned else {
        return Err(refuse(
            77,
            format!(
                "the catalog pins no served-model digest for {}: not servable in cloud mode",
                doc.model.name
            ),
        ));
    };
    if doc.model.digest_hex != pinned {
        return Err(refuse(
            77,
            format!(
                "the TD's model digest {} is not the catalog's served-model digest {} for {}",
                doc.model.digest_hex, pinned, doc.model.name
            ),
        ));
    }
    Ok(())
}

// ── Per-connection binding (v3) ──────────────────────────────────────────────

fn clone_anchor(a: &TrustAnchor) -> TrustAnchor {
    match a {
        TrustAnchor::SpkiSha256Hex(s) => TrustAnchor::SpkiSha256Hex(s.clone()),
        TrustAnchor::RootDer(d) => TrustAnchor::RootDer(d.clone()),
    }
}

/// What every connection's session quote must show, fixed by a verified
/// document: the same TD (header and body up to `report_data` byte for
/// byte), the same platform (PCK), the same quoting enclave (the QE report
/// Intel's QE identity was judged on, `tcb::JudgedQe`), and `BindingV3` over
/// THIS connection's exporter. With the GPU product, also that connection's
/// GPU evidence: NRAS tokens for `session_gpu_nonce(exporter, the session
/// quote's TD report)`, naming the GPUs the document attested.
struct TdxSessionCheck {
    binding: BindingV2,
    doc_quote_prefix: Vec<u8>,
    doc_pck_sha256_hex: String,
    /// The document's quoting enclave, as [`verify_document`] judged it. The
    /// chain of a session quote says its PCK signed its QE report, not which
    /// enclave the report names.
    doc_qe: crate::tcb::JudgedQe,
    anchor: TrustAnchor,
    gpu: Option<SessionGpuCheck>,
    clock: Arc<dyn Fn() -> u64 + Send + Sync>,
}

/// The document's GPUs (their certificate serials) and the NRAS pins.
struct SessionGpuCheck {
    serials: Vec<String>,
    pins: Vec<crate::nras::NrasIntermediatePin>,
    ocsp: crate::nras_ocsp::NrasOcspPolicy,
}

impl SessionGpuCheck {
    /// This connection's GPU evidence, `signed` being the signed report of
    /// its verified session evidence (a TD report, or an SNP report's
    /// first 0x2A0 bytes).
    fn verify(
        &self,
        gpu: Option<&crate::attest_v2::SessionGpuDoc>,
        exporter: &[u8; 32],
        signed: &[u8],
        now: u64,
    ) -> Result<(), Refusal> {
        let gpu = gpu.ok_or_else(|| {
            refuse(
                75,
                "the config asked for cpu+gpu and this connection's session attests no GPU",
            )
        })?;
        let nonce = crate::binding::session_gpu_nonce(exporter, signed);
        let mut per_gpu = Vec::with_capacity(gpu.gpu.len());
        let mut serials = Vec::with_capacity(gpu.gpu.len());
        for g in &gpu.gpu {
            per_gpu.push((g.nras_name.clone(), g.nras_token.clone()));
            serials.push(
                crate::nras::gpu_leaf_serial_decimal(&g.certificate_b64).map_err(|e| {
                    refuse(
                        75,
                        format!("this connection's GPU evidence: GPU {}: {e}", g.index),
                    )
                })?,
            );
        }
        let ocsp = stapled_ocsp(&gpu.nras.ocsp_b64)?;
        crate::nras::verify_nras_attestation(
            &gpu.nras.overall_token,
            &per_gpu,
            &serials,
            &gpu.nras.jwks,
            &hex(&nonce),
            now,
            &self.pins,
            &ocsp,
            &self.ocsp,
        )
        .map_err(|e| refuse(75, format!("this connection's GPU evidence: NRAS: {e}")))?;
        let (mut now_seen, mut at_boot) = (serials, self.serials.clone());
        now_seen.sort();
        at_boot.sort();
        if now_seen != at_boot {
            return Err(refuse(
                75,
                format!(
                    "the GPUs attested on this connection are not the document's: certificate serials {now_seen:?}, document {at_boot:?}"
                ),
            ));
        }
        Ok(())
    }
}

impl TdxSessionCheck {
    /// `doc` passed [`verify_document`] with `exp`, which returned
    /// `quoting_enclave`: the quoting enclave of `doc`'s quote, judged
    /// against Intel's QE identity. A quoting enclave judged on another
    /// document's quote is refused (88).
    pub fn new(
        doc: &Document,
        exp: &Expectations<'_>,
        anchors: &Anchors,
        quoting_enclave: &crate::tcb::JudgedQe,
        clock: Arc<dyn Fn() -> u64 + Send + Sync>,
    ) -> Result<Self, Refusal> {
        let quote = unb64(&doc.tdx.quote_b64).map_err(|e| refuse(65, format!("quote_b64: {e}")))?;
        let chain = crate::pcs::verify_tdx_chain(&quote, &anchors.tdx, clock())
            .map_err(|e| refuse(65, format!("TDX quote: {e}")))?;
        quoting_enclave.is_of(&quote).map_err(|e| {
            refuse(
                88,
                format!("the quoting enclave judged is not the one of this document's quote: {e}"),
            )
        })?;
        let prefix = quote
            .get(..TDX_QUOTE_REPORT_DATA_AT)
            .ok_or_else(|| refuse(65, "TDX quote too short"))?
            .to_vec();
        let session_pubkey = unhex32(&doc.binding.session_pubkey_hex)
            .map_err(|e| refuse(88, format!("session_pubkey_hex: {e}")))?;
        let session_nonce = unhex32(&doc.binding.session_nonce_hex)
            .map_err(|e| refuse(88, format!("session_nonce_hex: {e}")))?;
        let gpu = if exp.config.config.gpu_required() {
            let serials = doc
                .gpu
                .iter()
                .map(|g| {
                    crate::nras::gpu_leaf_serial_decimal(&g.certificate_b64)
                        .map_err(|e| refuse(75, format!("GPU {}: {e}", g.index)))
                })
                .collect::<Result<Vec<_>, _>>()?;
            if serials.is_empty() {
                return Err(refuse(
                    75,
                    "the config asked for cpu+gpu and the document attests no GPU",
                ));
            }
            Some(SessionGpuCheck {
                serials,
                pins: anchors.nras_intermediate_pins.clone(),
                ocsp: anchors.nras_ocsp.clone(),
            })
        } else {
            None
        };
        Ok(Self {
            binding: BindingV2 {
                session_nonce,
                session_pubkey,
                tls_spki_sha256: exp.tls_spki_sha256,
                config_sha256: exp.config.sha256,
            },
            doc_quote_prefix: prefix,
            doc_pck_sha256_hex: chain.pck_sha256_hex,
            doc_qe: quoting_enclave.clone(),
            anchor: clone_anchor(&anchors.tdx),
            gpu,
            clock,
        })
    }

    /// The session quote of the connection that exported `exporter`.
    pub fn verify(
        &self,
        session: &crate::attest_v2::SessionDoc,
        exporter: &[u8; 32],
    ) -> Result<(), Refusal> {
        if session.schema != crate::attest_v2::SESSION_SCHEMA {
            return Err(refuse(
                88,
                format!(
                    "session attestation schema {:?}, expected {:?}",
                    session.schema,
                    crate::attest_v2::SESSION_SCHEMA
                ),
            ));
        }
        if session.snp.is_some() {
            return Err(refuse(
                88,
                "the session attestation carries AMD SEV-SNP evidence and this session pins Intel TDX: refused, no fallback",
            ));
        }
        let quote =
            unb64(&session.quote_b64).map_err(|e| refuse(65, format!("session quote_b64: {e}")))?;
        let chain = crate::pcs::verify_tdx_chain(&quote, &self.anchor, (self.clock)())
            .map_err(|e| refuse(65, format!("session TDX quote: {e}")))?;
        if chain.pck_sha256_hex != self.doc_pck_sha256_hex {
            return Err(refuse(
                88,
                "the session quote comes from another platform than the document's",
            ));
        }
        // SECURITY: the PCK signs the report of an enclave; which enclave
        // is in that report. The document's was judged against Intel's QE
        // identity, and this quote must be signed by the same one.
        self.doc_qe.holds(&quote).map_err(|e| {
            refuse(
                88,
                format!(
                    "the session quote comes from another quoting enclave than the document's: {e}"
                ),
            )
        })?;
        if quote.get(..TDX_QUOTE_REPORT_DATA_AT) != Some(&self.doc_quote_prefix[..]) {
            return Err(refuse(
                88,
                "the session quote reports another TD or TCB than the document's",
            ));
        }
        let v3 = crate::binding::BindingV3::of(&self.binding, *exporter);
        if !v3.matches(&chain.report_data) {
            return Err(refuse(
                88,
                "the session quote does not bind this connection's TLS exporter: the TLS session is not the TD's (relay or replay)",
            ));
        }
        if let Some(gpu) = &self.gpu {
            let report = crate::pcs::signed_td_report(&quote)
                .ok_or_else(|| refuse(65, "session TDX quote too short"))?;
            gpu.verify(session.gpu.as_ref(), exporter, report, (self.clock)())?;
        }
        Ok(())
    }

    /// The recipient quote for `release_nonce`: the same TD, platform and
    /// quoting enclave as the document's, over THIS release, THIS session
    /// and the X25519 key it names. What it returns is what the model key
    /// may be wrapped to.
    pub fn verify_recipient(
        &self,
        doc: &crate::model_key::RecipientDoc,
        release_nonce: &[u8; 32],
    ) -> Result<crate::model_key::RecipientBinding, Refusal> {
        // The model owner's SDK checks a recipient with this same code.
        let accepted = crate::model_key_wire::Accepted {
            pck_sha256_hex: &self.doc_pck_sha256_hex,
            qe: &self.doc_qe,
            quote_prefix: &self.doc_quote_prefix,
            session_pubkey: self.binding.session_pubkey,
            tls_spki_sha256: self.binding.tls_spki_sha256,
            config_sha256: self.binding.config_sha256,
        };
        crate::model_key_wire::verify_recipient(
            &accepted,
            doc,
            release_nonce,
            &self.anchor,
            (self.clock)(),
        )
        .map_err(|(code, reason)| refuse(code, reason))
    }
}

/// What every connection's attestation must show once the document passed:
/// the TDX check ([`verify_document`]) or the SEV-SNP one
/// ([`verify_snp_document`]), by the TEE the session pins.
pub struct SessionCheck(SessionKind);

enum SessionKind {
    Tdx(TdxSessionCheck),
    Snp(SnpSessionCheck),
}

impl SessionCheck {
    /// `doc` passed [`verify_document`] with `exp`, which returned
    /// `quoting_enclave`: the session's later quotes are held to it.
    pub fn new(
        doc: &Document,
        exp: &Expectations<'_>,
        anchors: &Anchors,
        quoting_enclave: &crate::tcb::JudgedQe,
        clock: Arc<dyn Fn() -> u64 + Send + Sync>,
    ) -> Result<Self, Refusal> {
        TdxSessionCheck::new(doc, exp, anchors, quoting_enclave, clock)
            .map(|c| Self(SessionKind::Tdx(c)))
    }

    /// `doc` must already have passed [`verify_snp_document`] with `exp`,
    /// which returned `crl`.
    pub fn snp(
        doc: &Document,
        exp: &SnpExpectations<'_>,
        anchors: &Anchors,
        crl: &SnpCrl,
        clock: Arc<dyn Fn() -> u64 + Send + Sync>,
    ) -> Result<Self, Refusal> {
        let payload = snp_payload(
            &doc.tdx.quote_b64,
            &doc.tdx.ccel_b64,
            doc.snp.as_ref(),
            "document",
        )?;
        let binding = check_config_and_binding(doc, exp.config, &exp.tls_spki_sha256)?;
        let gpu = if exp.config.config.gpu_required() {
            let serials = doc
                .gpu
                .iter()
                .map(|g| {
                    crate::nras::gpu_leaf_serial_decimal(&g.certificate_b64)
                        .map_err(|e| refuse(75, format!("GPU {}: {e}", g.index)))
                })
                .collect::<Result<Vec<_>, _>>()?;
            if serials.is_empty() {
                return Err(refuse(
                    75,
                    "the config asked for cpu+gpu and the document attests no GPU",
                ));
            }
            Some(SessionGpuCheck {
                serials,
                pins: anchors.nras_intermediate_pins.clone(),
                ocsp: anchors.nras_ocsp.clone(),
            })
        } else {
            None
        };
        SnpSessionCheck::new(
            &payload,
            &crl.der,
            binding,
            &exp.reference.reference,
            &anchors.snp,
            anchors.tcb_policy.mode,
            gpu,
            clock,
        )
        .map(|c| Self(SessionKind::Snp(c)))
    }

    /// The session attestation of the connection that exported `exporter`.
    pub fn verify(
        &self,
        session: &crate::attest_v2::SessionDoc,
        exporter: &[u8; 32],
    ) -> Result<(), Refusal> {
        match &self.0 {
            SessionKind::Tdx(c) => c.verify(session, exporter),
            SessionKind::Snp(c) => c.verify(session, exporter),
        }
    }

    /// The recipient quote for `release_nonce` (TDX). An SEV-SNP guest
    /// gets no model key: the release is written for a TDX quote.
    pub fn verify_recipient(
        &self,
        doc: &crate::model_key::RecipientDoc,
        release_nonce: &[u8; 32],
    ) -> Result<crate::model_key::RecipientBinding, Refusal> {
        match &self.0 {
            SessionKind::Tdx(c) => c.verify_recipient(doc, release_nonce),
            SessionKind::Snp(_) => Err(refuse(
                88,
                "the model key is released to Intel TDX guests only: this session's guest is AMD SEV-SNP",
            )),
        }
    }
}

// ── AMD SEV-SNP ──────────────────────────────────────────────────────────────

/// The image reference a session pins, by TEE. The relay holds one and
/// verifies only that TEE's evidence: a TDX reference refuses an SEV-SNP
/// document and an SEV-SNP reference a TDX one (88), no fallback.
pub enum Pinned {
    Tdx(Box<crate::reference::Loaded>),
    Snp(Box<crate::snp_reference::Loaded>),
}

impl Pinned {
    pub fn provider(&self) -> &str {
        match self {
            Self::Tdx(r) => &r.reference.provider,
            Self::Snp(r) => &r.reference.provider,
        }
    }

    pub fn tee(&self) -> &'static str {
        match self {
            Self::Tdx(_) => "intel-tdx",
            Self::Snp(_) => crate::snp_reference::TEE,
        }
    }

    /// A reference file, by its schema: signature and log first
    /// (`reference::load_signed`, its proof where `how` says), then the TDX
    /// or the SEV-SNP parser. An unknown schema falls to the TDX parser,
    /// which names it and refuses.
    pub fn load(
        path: &std::path::Path,
        explicit: bool,
        key: &crate::archive_key::Anchor,
        log: &crate::transparency::Anchor,
        state_dir: &std::path::Path,
        now_unix: u64,
        how: &crate::transparency::LogCheck,
    ) -> Result<Self, crate::reference::LoadError> {
        #[derive(Deserialize)]
        struct Head {
            schema: Option<serde_json::Value>,
        }
        let s = crate::reference::load_signed(path, explicit, key, log, state_dir, now_unix, how)?;
        let snp = serde_json::from_slice::<Head>(&s.bytes)
            .ok()
            .and_then(|h| h.schema)
            .is_some_and(|v| v.as_str() == Some(crate::snp_reference::SCHEMA));
        Ok(if snp {
            Self::Snp(Box::new(crate::snp_reference::from_signed(
                s, path, explicit,
            )?))
        } else {
            Self::Tdx(Box::new(crate::reference::from_signed(s, path, explicit)?))
        })
    }
}

/// What an SEV-SNP session expects the guest to prove: as [`Expectations`],
/// the SEV-SNP reference in place of the TDX one, no machine type (the
/// launch digest names the vCPU count and type).
pub struct SnpExpectations<'a> {
    pub config: &'a Loaded,
    pub tls_spki_sha256: [u8; 32],
    pub reference: &'a crate::snp_reference::Loaded,
    pub catalog_entry: &'a crate::registry::Entry,
}

/// What an SEV-SNP verdict established beyond the TDX fields of [`Report`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnpView {
    pub product: String,
    /// "VCEK" or "VLEK".
    pub signing_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub csp_id: Option<String>,
    pub key_sha256_hex: String,
    pub report_version: u32,
    pub measurement_hex: String,
    pub host_data_hex: String,
    /// boot loader, TEE, SNP, microcode, FMC.
    pub reported_tcb: [u8; 5],
    pub minimum_tcb: [u8; 5],
    pub minimum_source: String,
    pub crl_url: String,
    pub crl_this_update_unix: i64,
    pub crl_next_update_unix: i64,
}

/// AMD's CRL the verdict was given under, kept for the per-connection
/// checks of the same session ([`SessionCheck::snp`]).
pub struct SnpCrl {
    der: Vec<u8>,
}

/// What every SEV-SNP verdict says it did not establish, beside the
/// verifier's own lines (`snp::LIMITATIONS`).
pub const SNP_LIMITATIONS: &[&str] = &[
    "this machine: software in the same session can read the local key and the questions",
    "launch digests: the reference lists digests computed outside this verifier from the firmware, kernel, initrd, command line and vCPUs (sev-snp-measure, x0ne-engine snp-measure); its signer vouches for those inputs, nothing here rebuilds them",
    "no event log: an SEV-SNP guest has no RTMR; what it loads after launch is covered only by the launch digest of the code that loads it",
    "TCB: AMD publishes no live status like Intel PCS; the report's TCB is held to the reference's floor and to the bulletins' default compiled into this build",
    "a compromise of the AMD or NVIDIA roots defeats this verdict",
    "availability: whoever runs the host may stop the guest; it sees timing, sizes, IP addresses",
    "the SEV-SNP reference (your --reference) is checked against the x0ne archive key pinned in this build: whoever holds its signing subkey can sign any launch digest, and a revocation reaches you only with a new build",
    "the prompt commitment in a receipt is not opened by the relay (the chat template is applied in the guest)",
    "a streamed answer's text is passed on before its receipt is verified: only text followed by a final chunk with receipt_verified is covered, and text kept above an error is unverified",
    "the model's own behaviour",
];

const SNP_GPU_LIMITATION: &str = "the GPU verdict is NVIDIA's NRAS service; each connection's GPU evidence answers a nonce derived from that connection's TLS exporter and the signed bytes of its SEV-SNP report, so the guest holding this TLS session asked for it, but CPU and GPU are bound by the guest's software, not by hardware (Hopper's GPU report names no VM)";

const SNP_TCB_QE: &str = "not applicable (AMD SEV-SNP)";

/// The SEV-SNP evidence of a document or a session: present under `snp`,
/// with no TDX evidence beside it (88), base64 (65).
fn snp_payload(
    tdx_quote_b64: &str,
    extra_tdx: &str,
    snp: Option<&crate::attest_v2::SnpDoc>,
    what: &str,
) -> Result<Vec<u8>, Refusal> {
    if !tdx_quote_b64.is_empty() || !extra_tdx.is_empty() {
        return Err(refuse(
            88,
            format!("the {what} carries Intel TDX evidence and this session pins an AMD SEV-SNP image: refused, no fallback"),
        ));
    }
    let snp = snp.ok_or_else(|| refuse(88, format!("the {what} carries no SEV-SNP evidence")))?;
    unb64(&snp.evidence_b64).map_err(|e| refuse(65, format!("{what} SEV-SNP evidence_b64: {e}")))
}

/// GET AMD's CRL (DER) from KDS, with the server's clock.
async fn fetch_kds_der(
    http: &reqwest::Client,
    url: &str,
) -> Result<(Vec<u8>, Option<u64>), String> {
    let resp = http
        .get(url)
        .timeout(std::time::Duration::from_secs(PCS_TIMEOUT_SECS))
        .send()
        .await
        .map_err(|e| format!("GET {url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("KDS answered {} for {url}", resp.status()));
    }
    let date_unix = resp
        .headers()
        .get(reqwest::header::DATE)
        .and_then(|v| v.to_str().ok())
        .and_then(parse_http_date);
    let body = crate::http_body::read_capped(resp, MAX_COLLATERAL_BYTES)
        .await
        .map_err(|e| format!("KDS body: {e}"))?;
    Ok((body, date_unix))
}

/// The client's check of one SEV-SNP evidence payload (report ‖ VCEK or
/// VLEK) for the session `binding` names, under the written `reference`:
/// the report verified to a pinned AMD root under the reference's policy
/// and AMD's CRL (65), `REPORT_DATA` equal to the same v2 binding a TDX
/// quote carries — session key, this connection's TLS key, the config hash
/// (88) — and the launch digest one the reference predicts (65). Returns
/// what the verdict says about the launch. `mode` is the relay's TCB policy
/// mode: which of AMD's bulletins the default minimum imposes.
pub fn verify_snp_evidence(
    payload: &[u8],
    crl_der: &[u8],
    binding: &BindingV2,
    reference: &crate::snp_reference::SnpReference,
    anchors: &crate::snp::SnpAnchors,
    mode: crate::tcb::TcbMode,
    now: u64,
) -> Result<(crate::snp::VerifiedSnp, Vec<String>), Refusal> {
    let v =
        crate::snp::verify_snp_report(payload, crl_der, anchors, &reference.policy_with(mode), now)
            .map_err(|e| refuse(65, format!("SEV-SNP report: {e}")))?;
    if !binding.matches(v.report_data()) {
        return Err(refuse(
            88,
            "the SEV-SNP report does not bind this session: REPORT_DATA is not SHA-512 over its key, this connection's TLS key and the config (another session or a relay)",
        ));
    }
    let launch = reference
        .check_launch(&v)
        .map_err(|e| refuse(65, format!("SEV-SNP launch: {e}")))?;
    Ok((v, launch))
}

fn tcb5(t: x0ne_confidential::snp_report::TcbParts) -> [u8; 5] {
    [t.boot_loader, t.tee, t.snp, t.microcode, t.fmc]
}

/// The client's verdict on an SEV-SNP guest, in the order of
/// [`verify_document`]: clock (against AMD KDS, which serves the CRL),
/// config, binding, the report under the written reference, GPU, model.
/// Every step refuses; none falls back to TDX or to "not verified".
pub async fn verify_snp_document(
    doc: &Document,
    exp: &SnpExpectations<'_>,
    anchors: &Anchors,
    http: &reqwest::Client,
    now: u64,
) -> Result<(Report, SnpCrl), Refusal> {
    // 0. The reference's log proof, as for TDX (`verify_document`).
    exp.reference.logged().fresh_at(now).map_err(|why| {
        refuse(
            crate::transparency::EXIT_NOT_LOGGED,
            format!("image reference {}: {why}", exp.reference.path.display()),
        )
    })?;
    if doc.schema != crate::attest_v2::SCHEMA {
        return Err(refuse(
            88,
            format!(
                "attestation schema {:?}, expected {:?}",
                doc.schema,
                crate::attest_v2::SCHEMA
            ),
        ));
    }
    let payload = snp_payload(
        &doc.tdx.quote_b64,
        &doc.tdx.ccel_b64,
        doc.snp.as_ref(),
        "document",
    )?;
    // 1. The clock, against AMD's, on the CRL of the product the report
    // claims: read unverified here only to name the URL, verified below.
    let (product, key) = crate::snp::evidence_product(&payload)
        .map_err(|e| refuse(65, format!("SEV-SNP evidence: {e}")))?;
    let crl_url = crate::snp::kds_crl_url(&anchors.snp.kds_base_url, product, key);
    let (crl, kds_now) = fetch_kds_der(http, &crl_url)
        .await
        .map_err(|e| refuse(76, format!("AMD KDS unreachable: {e}")))?;
    let kds_now = kds_now
        .ok_or_else(|| refuse(87, "clock cannot be checked: AMD KDS sent no Date header"))?;
    if now.abs_diff(kds_now) > CLOCK_SKEW_SECS {
        return Err(refuse(
            87,
            format!("clock is wrong: this machine says {now}, AMD KDS says {kds_now} (more than {CLOCK_SKEW_SECS} s apart)"),
        ));
    }
    // 2-3. The config and the binding, as for TDX.
    let binding = check_config_and_binding(doc, exp.config, &exp.tls_spki_sha256)?;
    // 4. The report: AMD's chain and CRL, the written policy, REPORT_DATA,
    // the predicted launch digest.
    let reference = &exp.reference.reference;
    let mode = anchors.tcb_policy.mode;
    let (v, launch) =
        verify_snp_evidence(&payload, &crl, &binding, reference, &anchors.snp, mode, now)?;
    // 5. The GPU, as for TDX: NRAS tokens for the v2 nonce.
    let gpu_required = exp.config.config.gpu_required();
    let gpu = if gpu_required {
        Some(doc_gpu(doc, &binding, anchors, now)?)
    } else {
        None
    };
    // The verdict the gate issues, the launch digest pinned to the one matched.
    let mut expected = vec![crate::snp::parse_expected_snp_measurement(&format!(
        "snp_measurement={}",
        hex(&v.report.measurement)
    ))
    .map_err(|e| refuse(65, e))?];
    if reference.launch.host_data.is_some() {
        expected.push(
            crate::snp::parse_expected_snp_measurement(&format!(
                "snp_host_data={}",
                hex(&v.report.host_data)
            ))
            .map_err(|e| refuse(65, e))?,
        );
    }
    let policy = VerificationPolicy {
        workload_name: "x0ne-infer".into(),
        accepted_cpu: vec![x0ne_confidential::model::TeeTechnology::AmdSevSnp],
        require_gpu_cc_on: false,
        expected_measurements: expected,
    };
    let evidence = AttestationEvidence {
        format: EvidenceFormat::SevSnpReport,
        payload: payload.clone(),
        collected_at_unix: now,
    };
    let cpu = crate::verify::cryptographic_snp(
        &evidence,
        &policy,
        &reference.policy_with(mode),
        &anchors.snp,
        &crl,
        Some(&binding.snp_report_data()),
        now,
    );
    let verdict = match (cpu, &gpu) {
        (
            Verdict::Verified {
                identity,
                verifier,
                strength,
            },
            Some((_, _, _, g)),
        ) => Verdict::Verified {
            identity: x0ne_confidential::model::WorkloadIdentity {
                environment:
                    x0ne_confidential::model::ExecutionEnvironment::ConfidentialVmWithGpu {
                        cpu: x0ne_confidential::model::TeeTechnology::AmdSevSnp,
                        gpu_mode: x0ne_confidential::model::GpuCcMode::On,
                    },
                ..identity
            },
            verifier: format!(
                "{} + x0ne-infer::nras ({} GPU(s) bound by ueid; {}; limitations: {})",
                verifier.replace(&format!("{}; ", crate::snp::CPU_ONLY), ""),
                g.gpu_ueids.len(),
                crate::verify::revocation_note(&anchors.nras_ocsp, g),
                g.limitations.join("; ")
            ),
            strength,
        },
        (other, _) => other,
    };
    let (identity, verifier) = match &verdict {
        Verdict::Rejected { reason, .. } => {
            return Err(refuse(65, format!("verdict rejected: {reason}")))
        }
        Verdict::Verified { strength, .. } if *strength != VerifierStrength::Cryptographic => {
            return Err(refuse(
                66,
                format!("verdict is {strength:?}, not cryptographic"),
            ))
        }
        Verdict::Verified {
            identity, verifier, ..
        } => (identity.clone(), verifier.clone()),
    };
    // 6. The model, as for TDX.
    check_model(doc, exp.config, exp.catalog_entry)?;

    let mut limitations: Vec<String> = SNP_LIMITATIONS.iter().map(|s| s.to_string()).collect();
    for l in &v.limitations {
        // The CPU-only line stands for the cpu product; with the GPU the
        // NRAS line below replaces it.
        if gpu.is_some() && l == crate::snp::CPU_ONLY {
            continue;
        }
        limitations.push(l.clone());
    }
    if gpu.is_some() {
        limitations.push(SNP_GPU_LIMITATION.into());
    }
    limitations.extend(launch.iter().filter(|l| l.contains("not judged")).cloned());
    limitations.push(format!("verdict verifier: {verifier}"));
    if exp.reference.explicit {
        limitations.push(format!(
            "SEV-SNP reference given explicitly: {} (sha256 {})",
            exp.reference.path.display(),
            exp.reference.sha256_hex
        ));
    }
    let t = v.reported_tcb;
    let m = v.minimum;
    let summary = vec![
        format!(
            "CPU   AMD SEV-SNP report genuine ({} {} chained to the pinned ARK, its {} not on AMD's CRL fetched now from KDS), TCB boot loader {:#04x} TEE {:#04x} SNP {:#04x} microcode {:#04x} at or above {} ; VMPL 0, debug off, no migration agent, SMT {}",
            v.product.name(),
            v.signing_key.name(),
            v.signing_key.intermediate(),
            t.boot_loader,
            t.tee,
            t.snp,
            t.microcode,
            v.minimum_source,
            match reference.guest_policy.smt {
                crate::snp::SnpSmt::Forbidden => "off",
                crate::snp::SnpSmt::Allowed => "allowed by the reference",
            }
        ),
        format!(
            "Image {} {} (reference signed {} by archive subkey with key ID {}{}; logged at index {} of {}, size {}): {}",
            reference.image.name,
            reference.image.version,
            crate::openpgp::utc_date(exp.reference.signed_by().signed_at_unix),
            exp.reference.signed_by().subkey_key_id(),
            if exp.reference.signed_by().test_key {
                "; TEST key, not for release"
            } else {
                ""
            },
            exp.reference.logged().index,
            exp.reference.logged().origin,
            exp.reference.logged().size,
            launch.join("; "),
        ),
        if gpu_required {
            format!("GPU   {} GPU(s), confidential computing on (NRAS tokens, nonce bound to this session, then to each connection's TLS exporter and SEV-SNP report)", doc.gpu.len())
        } else {
            "GPU   not attested: the cpu product (SEV-SNP only)".to_string()
        },
        "Link  TLS key and your session config are bound to this report (REPORT_DATA)".to_string(),
        format!(
            "Model {}, digest {}... matches the catalog",
            doc.model.name,
            &doc.model.digest_hex[..8]
        ),
        format!(
            "TCB   {}",
            crate::tcb_disclosure::TcbDisclosure::amd(&v, now).line
        ),
    ];
    let snp = SnpView {
        product: v.product.name().into(),
        signing_key: v.signing_key.name().into(),
        csp_id: v.csp_id.clone(),
        key_sha256_hex: v.key_sha256_hex.clone(),
        report_version: v.report.version,
        measurement_hex: hex(&v.report.measurement),
        host_data_hex: hex(&v.report.host_data),
        reported_tcb: tcb5(t),
        minimum_tcb: [m.boot_loader, m.tee, m.snp, m.microcode, m.fmc],
        minimum_source: v.minimum_source.clone(),
        crl_url,
        crl_this_update_unix: v.crl_window.0,
        crl_next_update_unix: v.crl_window.1,
    };
    let report = Report {
        verdict: serde_json::to_value(&verdict).unwrap_or_default(),
        environment: format!("{:?}", identity.environment),
        session_pubkey_hex: doc.binding.session_pubkey_hex.clone(),
        model_name: doc.model.name.clone(),
        model_digest_hex: doc.model.digest_hex.clone(),
        tcb_platform: format!(
            "SEV-SNP boot loader {:#04x} TEE {:#04x} SNP {:#04x} microcode {:#04x} FMC {:#04x}",
            t.boot_loader, t.tee, t.snp, t.microcode, t.fmc
        ),
        tcb_qe: SNP_TCB_QE.into(),
        endorsement_signer: format!("AMD {} {}", v.product.name(), v.signing_key.name()),
        endorsement_timestamp_unix: 0,
        firmware_svn: 0,
        mrtd_hex: String::new(),
        image_name: reference.image.name.clone(),
        image_version: reference.image.version.clone(),
        rtmr0_hex: String::new(),
        rtmr0_known: None,
        rtmr0_pinned: false,
        firmware_sha384_hex: String::new(),
        sections: Vec::new(),
        gpu_count: if gpu_required { doc.gpu.len() } else { 0 },
        reference_path: exp.reference.path.display().to_string(),
        reference_sha256_hex: exp.reference.sha256_hex.clone(),
        reference_explicit: exp.reference.explicit,
        reference_signer_subkey: exp.reference.signed_by().subkey_fingerprint.clone(),
        reference_signed_at_unix: exp.reference.signed_by().signed_at_unix,
        summary,
        limitations,
        snp: Some(snp),
        tcb: Some(crate::tcb_disclosure::TcbDisclosure::amd(&v, now)),
    };
    Ok((report, SnpCrl { der: crl }))
}

/// What every connection's SEV-SNP report must show once the document
/// passed [`verify_snp_document`]: the same guest on the same chip and TCB
/// (every signed byte but `REPORT_DATA`, and the same VCEK or VLEK), and
/// `BindingV3` over THIS connection's exporter; with the GPU product, that
/// connection's NRAS tokens for `session_gpu_nonce(exporter, the report's
/// signed bytes)`.
pub struct SnpSessionCheck {
    binding: BindingV2,
    doc_body: Vec<u8>,
    doc_key_sha256_hex: String,
    crl_der: Vec<u8>,
    anchors: crate::snp::SnpAnchors,
    policy: crate::snp::SnpPolicy,
    gpu: Option<SessionGpuCheck>,
    clock: Arc<dyn Fn() -> u64 + Send + Sync>,
}

impl SnpSessionCheck {
    /// `doc_payload` is verified again here, under `reference`: a check
    /// built on an unverified report would compare against the attacker's.
    fn new(
        doc_payload: &[u8],
        crl_der: &[u8],
        binding: BindingV2,
        reference: &crate::snp_reference::SnpReference,
        anchors: &crate::snp::SnpAnchors,
        mode: crate::tcb::TcbMode,
        gpu: Option<SessionGpuCheck>,
        clock: Arc<dyn Fn() -> u64 + Send + Sync>,
    ) -> Result<Self, Refusal> {
        let (v, _) = verify_snp_evidence(
            doc_payload,
            crl_der,
            &binding,
            reference,
            anchors,
            mode,
            clock(),
        )?;
        let (report, _) =
            crate::snp::split_evidence(doc_payload).map_err(|e| refuse(65, e.to_string()))?;
        let doc_body = crate::snp::signed_body_without_report_data(report)
            .ok_or_else(|| refuse(65, "SEV-SNP report of the wrong length"))?;
        Ok(Self {
            binding,
            doc_body,
            doc_key_sha256_hex: v.key_sha256_hex,
            crl_der: crl_der.to_vec(),
            anchors: anchors.clone(),
            policy: reference.policy_with(mode),
            gpu,
            clock,
        })
    }

    /// The report of the connection that exported `exporter`.
    fn verify_report(&self, session_payload: &[u8], exporter: &[u8; 32]) -> Result<(), Refusal> {
        let v = crate::snp::verify_snp_report(
            session_payload,
            &self.crl_der,
            &self.anchors,
            &self.policy,
            (self.clock)(),
        )
        .map_err(|e| refuse(65, format!("session SEV-SNP report: {e}")))?;
        if v.key_sha256_hex != self.doc_key_sha256_hex {
            return Err(refuse(
                88,
                "the session report comes from another chip or TCB than the document's (another VCEK or VLEK)",
            ));
        }
        let (report, _) =
            crate::snp::split_evidence(session_payload).map_err(|e| refuse(65, e.to_string()))?;
        if crate::snp::signed_body_without_report_data(report).as_deref()
            != Some(&self.doc_body[..])
        {
            return Err(refuse(
                88,
                "the session report describes another guest than the document's (launch digest, report ID, policy or TCB)",
            ));
        }
        let v3 = crate::binding::BindingV3::of(&self.binding, *exporter);
        if v3.snp_report_data() != *v.report_data() {
            return Err(refuse(
                88,
                "the session report does not bind this connection's TLS exporter: the TLS session is not the guest's (relay or replay)",
            ));
        }
        Ok(())
    }

    fn verify(
        &self,
        session: &crate::attest_v2::SessionDoc,
        exporter: &[u8; 32],
    ) -> Result<(), Refusal> {
        if session.schema != crate::attest_v2::SESSION_SCHEMA {
            return Err(refuse(
                88,
                format!(
                    "session attestation schema {:?}, expected {:?}",
                    session.schema,
                    crate::attest_v2::SESSION_SCHEMA
                ),
            ));
        }
        let payload = snp_payload(
            &session.quote_b64,
            "",
            session.snp.as_ref(),
            "session attestation",
        )?;
        self.verify_report(&payload, exporter)?;
        if let Some(gpu) = &self.gpu {
            let signed = payload
                .get(..x0ne_confidential::snp_report::SIGNED_LEN)
                .ok_or_else(|| refuse(65, "session SEV-SNP report too short"))?;
            gpu.verify(session.gpu.as_ref(), exporter, signed, (self.clock)())?;
        }
        Ok(())
    }
}

// ── The TD's client ──────────────────────────────────────────────────────────

/// `GET /v2/ready`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ReadyStatus {
    pub ready: bool,
    pub state: String,
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub code: Option<i32>,
    #[serde(default)]
    pub gpu_ready_state: Option<u32>,
    #[serde(default)]
    pub model_digest_hex: Option<String>,
    /// Longest prompt plus completion the TD accepts; absent before 0.2.0-beta.6.
    #[serde(default)]
    pub context_tokens: Option<u64>,
    /// Tokens per prefill pass at the full context.
    #[serde(default)]
    pub prefill_chunk: Option<u64>,
    /// The ceiling on one answer a request's `max_completion_tokens` is cut
    /// to; absent from a TD built before 2026-12-09.
    #[serde(default)]
    pub max_completion_tokens: Option<u64>,
    /// The TD streams chat answers; absent, false, from a TD that does not.
    #[serde(default)]
    pub streaming: bool,
    /// `(prompt tokens, chunk)` rows, the chunk being sized per prompt; absent in older files.
    #[serde(default)]
    pub prefill_chunks: Option<Vec<(u64, u64)>>,
    /// The answers the TD computes at once: the slots of its batch, 1 for
    /// one at a time; absent from a TD built before its batch:
    /// one.
    #[serde(default)]
    pub lanes: Option<u32>,
}

/// The largest answer the relay carries for the model owner's SDK
/// (`--owner-key-from-client`). The largest such answer is the recipient
/// document: the TD's whole quote in base64 and four short fields.
/// Measured: the 8000-byte quote a GCE a3-highgpu-1g (H100) TD served on
/// 2026-10-18 (`tests/run_fixtures/gce-a3-tdx-2026-10-18.quote`, its PCK
/// chain inside) makes a document of 10959 bytes. Linux 6.12.111 returns
/// no quote longer than its 8 KiB buffer less a 24-byte header
/// (`drivers/virt/coco/tdx-guest/tdx-guest.c`): a document of 11183 bytes
/// at most. The bound is chosen with a wide margin over both, 16 times at
/// least (`cloud_e2e_tests::the_bound_on_carried_answers_holds_a_real_recipient_document`).
pub const MAX_CARRIED_ANSWER_BYTES: usize = 256 * 1024;

const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
const REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);
/// One chat, headers and body, whole or streamed.
pub const CHAT_TIMEOUT: std::time::Duration = std::time::Duration::from_mins(15);
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;

/// One TLS connection to the TD and its exporter.
struct Conn {
    send: hyper::client::conn::http1::SendRequest<axum::body::Body>,
    exporter: [u8; 32],
    /// The task driving the connection: aborted, the TCP connection closes.
    task: tokio::task::AbortHandle,
    /// The session's stop, looked at last before a request is handed to
    /// the connection ([`Self::send_by`]).
    stop: Arc<Stop>,
}

impl Conn {
    /// A connection whose HTTP `driver` runs in a task of its own, until
    /// it ends or the session stops ([`Stop`]): at the stop the driver is
    /// dropped the next time its task runs, and the connection closed, a
    /// request handed to it just before the stop cut with it. The driver is
    /// not held to the stop's own lock: what it is writing as the stop is
    /// recorded, a request already in its hands or part of one, may still
    /// go out. What holds is that no request is handed to a connection
    /// once the stop is recorded ([`Self::send_by`]). A loss of the TD
    /// closes nothing.
    fn driven<F>(
        send: hyper::client::conn::http1::SendRequest<axum::body::Body>,
        exporter: [u8; 32],
        stop: &Arc<Stop>,
        driver: F,
    ) -> Self
    where
        F: std::future::Future + Send + 'static,
    {
        let mut halt = stop.watch();
        let task = tokio::spawn(async move {
            tokio::select! {
                biased;
                () = halted(&mut halt, |h| h.stopped.is_some()) => {}
                _ = driver => {}
            }
        })
        .abort_handle();
        Self {
            send,
            exporter,
            task,
            stop: stop.clone(),
        }
    }

    /// Hands `req` to the connection once it is ready, unless the session
    /// stopped or lost its TD, or `by` refuses ([`HandOver::refused`]):
    /// its caller gone ([`TdError::Left`]) or its `not_after` passed
    /// ([`TdError::Late`]). The wait for the connection to be ready is the
    /// one wait of a request ([`Stop::waits`]): it ends at the stop and at
    /// the loss of the TD too, whoever sends (until 2026-12-13 at a stop
    /// only: a request held a connection that was not ready through a loss
    /// of the TD, until it was ready or until its own deadline).
    /// Then, under a read of the session's stop ([`Stop::gate`]), with no
    /// `.await` between: the look at the stop, the look at the caller and
    /// the clock, and `send_request`, which queues the request for the
    /// connection's task at once. A stop, which writes that value, comes
    /// either before (nothing handed over) or after (handed over before it:
    /// its connection is then closed, and a write of it already in the
    /// driver's hands may still complete, [`Self::driven`]). This is the one
    /// call of `send_request` to the TD. A caller who leaves once its
    /// request is handed over does not cut it; the call timeout of
    /// [`CHAT_TIMEOUT`] (15 minutes), applied by the callers, still ends it.
    async fn send_by(
        &mut self,
        req: axum::http::Request<axum::body::Body>,
        by: Option<HandOver<'_>>,
        what: &str,
    ) -> Result<axum::http::Response<hyper::body::Incoming>, TdError> {
        let stop = self.stop.clone();
        if let Err(e) = stop.waits(by, self.send.ready()).await? {
            // Closed by the session's stop, or of its own.
            if stop.gate().halted() {
                return Err(TdError::Stopped);
            }
            return Err(TdError::Failed(format!("{what}: {e}")));
        }
        #[cfg(test)]
        stop.writes_now(AtTheWrite::Looks);
        let answered = {
            let halt = stop.gate();
            if halt.halted() {
                return Err(TdError::Stopped);
            }
            if let Some(refused) = by.and_then(|by| by.refused()) {
                return Err(refused);
            }
            #[cfg(test)]
            stop.writes_now(AtTheWrite::Writes);
            #[cfg(test)]
            stop.note(Mark::Sent);
            self.send.send_request(req)
        };
        answered.await.map_err(|e| {
            // Handed over before the stop and cut with its connection at it.
            if stop.gate().stopped.is_some() {
                TdError::Failed(format!("{what}: cut as the session stopped"))
            } else {
                TdError::Failed(format!("{what}: {e}"))
            }
        })
    }
}

/// Whether a connection goes back to the pool after `out`: after an
/// answer, or a request never handed to it ([`TdError::Late`],
/// [`TdError::Left`]).
fn keeps_conn<T>(out: &Result<T, TdError>) -> bool {
    matches!(out, Ok(_) | Err(TdError::Late | TdError::Left))
}

/// Until when, and for whom, a request may be handed to a connection to the
/// TD: before `not_after`, and while its `caller`, when it has one, still
/// waits for the answer. Every wait of the request ends there
/// (`Stop::waits`), and the request's hand-over looks at both last
/// (`Conn::send_by`); never after, so neither the wait's end nor the
/// caller leaving cuts a request handed over.
#[derive(Clone, Copy)]
pub struct HandOver<'a> {
    not_after: tokio::time::Instant,
    caller: Option<&'a crate::server::Caller>,
}

impl<'a> HandOver<'a> {
    /// Before `not_after`, whoever asked.
    pub fn before(not_after: tokio::time::Instant) -> Self {
        Self {
            not_after,
            caller: None,
        }
    }

    /// Only while `caller`, when given, still waits.
    #[must_use]
    pub fn asked_by(self, caller: Option<&'a crate::server::Caller>) -> Self {
        Self { caller, ..self }
    }

    /// The instant past which nothing is handed over.
    pub fn not_after(&self) -> tokio::time::Instant {
        self.not_after
    }

    /// The caller, when the request has one.
    pub fn caller(&self) -> Option<&'a crate::server::Caller> {
        self.caller
    }

    /// Why the request is not handed over now, if it is not: its caller
    /// gone ([`TdError::Left`]), or `not_after` reached ([`TdError::Late`]).
    fn refused(&self) -> Option<TdError> {
        if self.caller.is_some_and(crate::server::Caller::gone) {
            Some(TdError::Left)
        } else if tokio::time::Instant::now() >= self.not_after {
            Some(TdError::Late)
        } else {
            None
        }
    }
}

/// A connection dropped is closed, never left to hyper: a stream's TD then
/// sees its reader leave and stops generating.
impl Drop for Conn {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Resolves once `halt` says `so`, or its session is gone. The value read
/// is let go here, not held.
async fn halted(halt: &mut tokio::sync::watch::Receiver<Halt>, so: impl FnMut(&Halt) -> bool) {
    let _ = halt.wait_for(so).await;
}

/// Whether the session may still send, and why not: one value for every
/// reason a session stops sending (`Stop`).
#[derive(Clone, Debug, Default)]
pub struct Halt {
    /// The session stopped, and why: the first stop stands.
    pub stopped: Option<Stopped>,
    /// Its TD was lost: no new request is sent, and what is under way goes
    /// on to its end.
    pub lost: bool,
    /// SECURITY (invariant 9): its TD was lost because it
    /// said its model left service ([`TdClient::lose_out_of_service`]),
    /// not because it could not be reached. What the relay has not handed
    /// to that TD was never computed: its caller may send it to another
    /// node, and is told so.
    pub out_of_service: bool,
}

impl Halt {
    /// Nothing more is handed to the TD.
    pub fn halted(&self) -> bool {
        self.stopped.is_some() || self.lost
    }
}

/// Why a session stopped.
#[derive(Clone, Debug)]
pub enum Stopped {
    /// A new connection's attestation was refused (`TdClient::stop_on`).
    Refused(Refusal),
    /// The relay refused what the TD answered, a receipt or its protocol:
    /// the relay's exit code, and why.
    Failed { code: i32, why: String },
    /// The relay was told to stop.
    Operator,
}

/// The session's stop: one value ([`Halt`]) written by every stop, an
/// attestation refusal ([`TdClient::stop_on`]), a receipt or a protocol
/// the relay refused, the relay's own stop ([`TdClient::stop_with`]), and
/// by the loss of the TD ([`TdClient::lose`]). Every hand-out reads it, of
/// a connection to a request ([`Pool::ask`]) and of a request to a
/// connection ([`Conn::send_by`]), and hands out under that read; every
/// wait of a request ends when it changes ([`Self::waits`]); every
/// connection's driver ends at a stop ([`Conn::driven`]). Until 2026-12-13
/// the relay's own stops and the loss were flags of the local endpoint that
/// the hand-out of a request to a connection did not look at.
struct Stop {
    halt: tokio::sync::watch::Sender<Halt>,
    /// In tests, what went on under the stop's value, in its order. A build
    /// that serves has no such field.
    #[cfg(test)]
    trace: std::sync::Mutex<Vec<Mark>>,
    /// In tests, what happens at the one write ([`Conn::send_by`]), at each
    /// of its two instants ([`AtTheWrite`]), on the request's own thread:
    /// where a stop from another thread falls. A build that serves has no
    /// such field.
    #[cfg(test)]
    at_the_write: std::sync::Mutex<Option<Arc<dyn Fn(AtTheWrite) + Send + Sync>>>,
}

/// The two instants of the one write ([`Conn::send_by`]) a test can hold.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AtTheWrite {
    /// Past every wait of the request, before its look at the stop.
    Looks,
    /// Past the look, under the same read of the stop, before the write.
    Writes,
}

/// What goes on under the stop's value, as a test reads it back.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mark {
    /// The session stopped.
    Refused,
    /// The TD was lost.
    Lost,
    /// A connection handed to a request ([`Pool::ask`]).
    Out,
    /// A request handed to a connection ([`Conn::send_by`]).
    Sent,
}

impl Default for Stop {
    fn default() -> Self {
        Self {
            halt: tokio::sync::watch::Sender::new(Halt::default()),
            #[cfg(test)]
            trace: std::sync::Mutex::default(),
            #[cfg(test)]
            at_the_write: std::sync::Mutex::new(None),
        }
    }
}

impl Stop {
    /// The stop as it is, read: no stop is recorded while the read lives.
    /// Each caller reads it once and never across an `.await`.
    fn gate(&self) -> tokio::sync::watch::Ref<'_, Halt> {
        self.halt.borrow()
    }

    /// Stops the session for `why`, unless it stopped already: the first
    /// stop stands. Whether this one was recorded.
    fn stop(&self, why: Stopped) -> bool {
        self.halt.send_if_modified(|h| {
            if h.stopped.is_some() {
                return false;
            }
            h.stopped = Some(why);
            #[cfg(test)]
            self.note(Mark::Refused);
            true
        })
    }

    /// The TD was lost.
    fn lose(&self) {
        self.halt.send_if_modified(|h| {
            if h.lost {
                return false;
            }
            h.lost = true;
            #[cfg(test)]
            self.note(Mark::Lost);
            true
        });
    }

    /// The TD said its model left service: lost, as [`Self::lose`], and
    /// said out of service ([`Halt::out_of_service`]), whether or not it
    /// was held lost before.
    fn lose_out_of_service(&self) {
        self.halt.send_if_modified(|h| {
            if h.lost && h.out_of_service {
                return false;
            }
            #[cfg(test)]
            if !h.lost {
                self.note(Mark::Lost);
            }
            h.lost = true;
            h.out_of_service = true;
            true
        });
    }

    /// The stop's value as it changes.
    fn watch(&self) -> tokio::sync::watch::Receiver<Halt> {
        self.halt.subscribe()
    }

    /// The one wait of a request: `fut`'s output, unless, first, the
    /// session stops or loses its TD ([`TdError::Stopped`]), the caller of
    /// `by` leaves ([`TdError::Left`], as its connection closes:
    /// [`crate::server::Caller::left`]) or `by`'s `not_after` comes
    /// ([`TdError::Late`]); in that order when several are so at once.
    /// Without `by`, only the stop ends it. `fut` is dropped when it ends
    /// otherwise, which gives back whatever it was handed. A wait whose
    /// time runs out on a session that halted ends with the halt
    /// ([`TdError::Stopped`]), never as one that ran out of time: until
    /// 2026-12-13 the wait for a connection being opened, which a loss
    /// does not end, ended late on a lost session, and its request was
    /// told busy.
    async fn waits<F: std::future::Future>(
        &self,
        by: Option<HandOver<'_>>,
        fut: F,
    ) -> Result<F::Output, TdError> {
        self.waits_in(by, fut, false).await
    }

    /// [`Self::waits`] for the connection the TD client hands a request,
    /// from the line or by opening one ([`TdClient::checked`]), and for
    /// that wait alone: `fut`'s outcome is looked at first, so that a
    /// request failed with an opening gets that failure, which was handed
    /// to it before the session lost its TD; and a loss of the TD does not
    /// end it (a stop does): an opening under way ends with its own
    /// outcome, the requests that wait in the line are told of the loss by
    /// the pool ([`Pool::close`]). A request that has its connection waits
    /// for it to be ready with [`Self::waits`], which a loss ends. Nothing
    /// handed this way reaches the TD after a stop or a loss: the hand-out
    /// of a connection reads both ([`Pool::ask`], [`Opening::opened`]), and
    /// so does the one write ([`Conn::send_by`]).
    async fn waits_for_conn<F: std::future::Future>(
        &self,
        by: Option<HandOver<'_>>,
        fut: F,
    ) -> Result<F::Output, TdError> {
        self.waits_in(by, fut, true).await
    }

    /// [`Self::waits`], `fut` looked at first or last.
    async fn waits_in<F: std::future::Future>(
        &self,
        by: Option<HandOver<'_>>,
        fut: F,
        fut_first: bool,
    ) -> Result<F::Output, TdError> {
        use std::future::Future as _;
        use std::task::Poll;
        let mut halt = self.watch();
        let caller = by.and_then(|by| by.caller);
        let not_after = by.map(|by| by.not_after);
        let left = async {
            match caller {
                Some(caller) => caller.left().await,
                None => std::future::pending().await,
            }
        };
        let late = async {
            match not_after {
                Some(at) => tokio::time::sleep_until(at).await,
                None => std::future::pending().await,
            }
        };
        let ends: fn(&Halt) -> bool = if fut_first {
            |h| h.stopped.is_some()
        } else {
            Halt::halted
        };
        let halts = halted(&mut halt, ends);
        let (mut fut, mut halts) = (std::pin::pin!(fut), std::pin::pin!(halts));
        let (mut left, mut late) = (std::pin::pin!(left), std::pin::pin!(late));
        std::future::poll_fn(|cx| {
            if fut_first {
                if let Poll::Ready(out) = fut.as_mut().poll(cx) {
                    return Poll::Ready(Ok(out));
                }
            }
            if halts.as_mut().poll(cx).is_ready() {
                return Poll::Ready(Err(TdError::Stopped));
            }
            if left.as_mut().poll(cx).is_ready() {
                return Poll::Ready(Err(TdError::Left));
            }
            if late.as_mut().poll(cx).is_ready() {
                // Its time ran out: on a session that halted meanwhile the
                // halt is its answer. A wait for a connection being opened
                // does not end at a loss, and so reaches its deadline on a
                // session that lost its TD.
                let ended = if self.gate().halted() {
                    TdError::Stopped
                } else {
                    TdError::Late
                };
                return Poll::Ready(Err(ended));
            }
            if !fut_first {
                if let Poll::Ready(out) = fut.as_mut().poll(cx) {
                    return Poll::Ready(Ok(out));
                }
            }
            Poll::Pending
        })
        .await
    }

    /// Notes `mark`; called under the stop's value, whose order the trace
    /// then has.
    #[cfg(test)]
    fn note(&self, mark: Mark) {
        self.trace
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(mark);
    }

    /// In tests, runs what [`Self::at_the_write`] holds, at `at`.
    #[cfg(test)]
    fn writes_now(&self, at: AtTheWrite) {
        let then = self
            .at_the_write
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(then) = then {
            then(at);
        }
    }
}

/// The session's checked connections that are free, and the requests that
/// wait for one, in the order they came, each with what it was handed
/// ([`Got`]): one lock, and one function that assigns
/// ([`Pool::hand_out`], through [`Pool::serve`]), run under it after every
/// change. Its rule, the path's fifth invariant: **every usable connection,
/// and the turn to open one, is at the request that waited longest**. So,
/// each time: what was handed and not taken yet comes back; a connection
/// the TD closed is dropped, before any is assigned; the connections there
/// are go to the oldest requests that wait; and, with none left, none
/// being opened and no refusal of the TD's quote limits in force, the
/// oldest request that has nothing is handed the turn to open one. A
/// connection that an opening yields is the line's, not its opener's
/// ([`Opening::opened`]): it goes to the request that waited longest, as
/// one given back does. A request that opens stays at its place in the
/// line, and is handed nothing while it does. A new connection that fails
/// fails, in the same step, every request that waits for one
/// ([`Opening::failed`]); one that the TD's quote limits refuse leaves its
/// request waiting at its place, and the pool wakes the line itself when
/// the refusal's wait ends ([`Pool::refuses`]). A request that ends gives
/// back what it was handed ([`Place`], dropped).
///
/// Until 2026-12-13 a connection just opened was its opener's, a
/// connection handed to a request and closed by the TD before it was
/// taken was found closed only once the turn to open had gone to a later
/// request, and what was handed stayed where it was handed: a request
/// could lose its rank to a later one, and wait to its deadline behind it.
struct Pool {
    stop: Arc<Stop>,
    state: std::sync::Mutex<Pooled>,
    /// In tests, told when no request holds the turn to open
    /// (`Pool::open_now`).
    #[cfg(test)]
    turn_free: tokio::sync::Notify,
    /// This pool, for its own wake-up of the line ([`Pool::refuses`]).
    me: std::sync::Weak<Pool>,
}

#[derive(Default)]
struct Pooled {
    /// Free, the one given back last at the end.
    free: Vec<Conn>,
    /// The requests that wait, by the order they came in.
    line: std::collections::BTreeMap<u64, Slot>,
    /// The order of the request that joined the line last.
    came: u64,
    /// The turn to open a connection is out: handed to a request, or taken
    /// by one (in tests, also taken out of the line, `Pool::open_now`).
    opening: bool,
    /// The TD's quote limits refused a new connection: none is opened for
    /// a request before this instant, and a request that does not wait
    /// such refusals out gets this one.
    refused: Option<(tokio::time::Instant, TdError)>,
    /// The pool's one wake-up of the line, armed for the instant `refused`
    /// ends ([`Pool::refuses`]).
    wakes: Option<tokio::task::AbortHandle>,
}

/// A request's place in the line, as the pool holds it.
struct Slot {
    got: Got,
    /// Woken when it is handed something it did not have.
    wake: Arc<tokio::sync::Notify>,
    /// It waits out the TD's quote refusals (it has a deadline).
    waits_out: bool,
}

/// SECURITY (invariant 9 at the relay; audit of stage 4a,
/// pass 2): what a request that waits for a connection is told of a failure
/// handed to it, `handed`: that failure, unless the TD has said its model
/// left service ([`Halt::out_of_service`]); then the session's halt
/// ([`TdError::Stopped`]), which the relay answers as a request its caller
/// may send to another node. Nothing of a request in the line was sent,
/// whatever handed it the failure: the pool closed for a TD that could not
/// be reached ([`TdClient::lose`]), a new connection that failed
/// ([`Opening::failed`]), the TD's quote limits. Read where the request
/// takes what it was handed ([`Pool::ask`]), under the pool's lock and the
/// read of the halt: the TD's word and the failure may come in any order,
/// from any thread, and the word wins. Until this was written the pool was
/// closed with one reason or the other, by whichever loss closed it first:
/// a broken connection handled between the TD's word and its own close left
/// the line the failure of a TD lost.
fn unsent(halt: &Halt, handed: TdError) -> TdError {
    if halt.out_of_service {
        TdError::Stopped
    } else {
        handed
    }
}

/// What a request in the line was handed.
enum Got {
    Nothing,
    /// The turn to open a connection, not taken yet.
    Open,
    /// It opens a connection: the turn taken, until the opening ends
    /// ([`Opening`]). It is handed nothing meanwhile.
    Opening,
    Conn(Conn),
    /// Why it gets none: a new connection failed, the TD's quote limits,
    /// the session's stop.
    Failed(TdError),
}

impl Got {
    /// It holds something to act on: a connection, the turn, a failure.
    fn told(&self) -> u8 {
        match self {
            Self::Nothing | Self::Opening => 0,
            Self::Open => 1,
            Self::Conn(_) => 2,
            Self::Failed(_) => 3,
        }
    }
}

/// What [`Pool::ask`] gives a request.
enum Next<'a> {
    Conn(Conn),
    /// It was handed the turn to open a connection, which it takes by
    /// asking again: a connection handed to it by then is taken instead.
    Turn,
    /// It opens a connection, its turn held until the opening ends.
    Open(Opening<'a>),
    /// It waits to be told.
    Wait,
}

impl Pool {
    fn new(stop: Arc<Stop>) -> Arc<Self> {
        Arc::new_cyclic(|me| Self {
            stop,
            state: std::sync::Mutex::default(),
            #[cfg(test)]
            turn_free: tokio::sync::Notify::new(),
            me: me.clone(),
        })
    }

    /// The TD's quote limits refuse new connections for `wait` from now,
    /// `busy`, and the pool arms its one wake-up of the line for the
    /// instant that wait ends: a task of the pool's own, which serves the
    /// line then, so that the request that waited longest is handed the
    /// turn to open whoever is left in the line, and whatever became of the
    /// request whose connection was refused. Until 2026-12-13 the wait was
    /// timed by the requests, each for itself and only by one that asked
    /// once the refusal was recorded: with that one gone, on a connection
    /// given back, a request that waited from before slept until its own
    /// deadline. A wake-up armed before is let go: one at a time.
    fn refuses(&self, state: &mut Pooled, wait: std::time::Duration, busy: TdError) {
        let at = tokio::time::Instant::now() + wait;
        state.refused = Some((at, busy));
        Self::disarm(state);
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let pool = self.me.clone();
        let woken = runtime.spawn(async move {
            tokio::time::sleep_until(at).await;
            if let Some(pool) = pool.upgrade() {
                let mut state = pool.lock();
                pool.serve(&mut state);
            }
        });
        // Kept until the next refusal, the next opening, the halt or the
        // pool's end, even once it has run: letting go of one that has run
        // does nothing.
        state.wakes = Some(woken.abort_handle());
    }

    /// Lets the wake-up go, if one is armed.
    fn disarm(state: &mut Pooled) {
        if let Some(armed) = state.wakes.take() {
            armed.abort();
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Pooled> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `conn` given back: to the request that waited longest, free when
    /// none waits. Closed, or the session halted: dropped, which closes it.
    fn put(&self, conn: Conn) {
        let mut state = self.lock();
        if conn.send.is_closed() || self.stop.gate().halted() {
            return;
        }
        state.free.push(conn);
        self.serve(&mut state);
    }

    /// The hand-out, under the lock, after every change
    /// ([`Self::hand_out`]): in a build that serves, nothing else assigns a
    /// connection or the turn to open.
    fn serve(&self, state: &mut Pooled) {
        self.hand_out(state);
        #[cfg(test)]
        self.turn_told(state);
    }

    /// In tests, the turn to open told free to an opening out of the line
    /// (`Pool::open_now`).
    #[cfg(test)]
    fn turn_told(&self, state: &Pooled) {
        if !state.opening {
            self.turn_free.notify_waiters();
        }
    }

    /// The one function that assigns (the pool's rule, [`Pool`]): after
    /// it, the usable connections are at the oldest requests that wait, the
    /// turn to open at the next when it may be handed, and no connection
    /// the TD closed is anywhere. A request is woken when it holds
    /// something it did not.
    fn hand_out(&self, state: &mut Pooled) {
        let now = tokio::time::Instant::now();
        if state.refused.as_ref().is_some_and(|(at, _)| *at <= now) {
            state.refused = None;
        }
        let Pooled {
            free,
            line,
            opening,
            refused,
            ..
        } = state;
        // What was handed and not taken yet comes back, to be handed again
        // from the oldest request on.
        let mut handed = std::collections::VecDeque::new();
        let mut told = Vec::with_capacity(line.len());
        for slot in line.values_mut() {
            told.push(slot.got.told());
            match std::mem::replace(&mut slot.got, Got::Nothing) {
                Got::Conn(conn) => handed.push_back(conn),
                Got::Open => *opening = false,
                kept @ (Got::Nothing | Got::Opening | Got::Failed(_)) => slot.got = kept,
            }
        }
        // A connection the TD closed is dropped before any is assigned.
        handed.retain(|conn: &Conn| !conn.send.is_closed());
        free.retain(|conn| !conn.send.is_closed());
        for slot in line.values_mut() {
            if !matches!(slot.got, Got::Nothing) {
                continue;
            }
            let Some(conn) = handed.pop_front().or_else(|| free.pop()) else {
                break;
            };
            slot.got = Got::Conn(conn);
        }
        // None is left: each came from a request that waits.
        free.extend(handed);
        if let Some((_, busy)) = refused {
            for slot in line.values_mut() {
                if matches!(slot.got, Got::Nothing) && !slot.waits_out {
                    slot.got = Got::Failed(busy.clone());
                }
            }
        } else if !*opening {
            // A request has nothing only when no connection is free.
            if let Some(slot) = line.values_mut().find(|s| matches!(s.got, Got::Nothing)) {
                slot.got = Got::Open;
                *opening = true;
            }
        }
        for (slot, told) in line.values().zip(told) {
            let tells = slot.got.told();
            if tells != 0 && tells != told {
                slot.wake.notify_one();
            }
        }
    }

    /// What the request of `place` takes now: a connection, the turn to
    /// open one, or to wait; or why it gets none. In the line from its
    /// first ask on, at the place of its first ask, until it takes a
    /// connection or ends. Handed the turn to open, it is told so
    /// ([`Next::Turn`]) and takes it at its next ask, with `take`: a
    /// connection handed to it in between is taken instead. The stop is
    /// read first, and held until what is handed is out: nothing is handed
    /// to a request once the session stopped or lost its TD, and a failure
    /// handed to it is told under that same read ([`unsent`]).
    fn ask<'p>(&'p self, place: &mut Place<'_>, take: bool) -> Result<Next<'p>, TdError> {
        let mut state = self.lock();
        let halt = self.stop.gate();
        // A failure handed to it before the session halted is its answer:
        // it hands nothing out.
        if let Some(came) = place.came {
            let failed = state
                .line
                .get(&came)
                .is_some_and(|slot| matches!(slot.got, Got::Failed(_)));
            if failed {
                if let Some(Slot {
                    got: Got::Failed(why),
                    ..
                }) = state.line.remove(&came)
                {
                    return Err(unsent(&halt, why));
                }
            }
        }
        if halt.halted() {
            return Err(TdError::Stopped);
        }
        let came = *place.came.get_or_insert_with(|| {
            state.came += 1;
            state.came
        });
        state.line.entry(came).or_insert_with(|| Slot {
            got: Got::Nothing,
            wake: place.wake.clone(),
            waits_out: place.waits_out,
        });
        // Served again at each ask: a refusal's wait that has passed ends
        // here, and a connection closed since it was handed is dropped.
        self.serve(&mut state);
        let Some(slot) = state.line.get_mut(&came) else {
            return Ok(Next::Wait);
        };
        match std::mem::replace(&mut slot.got, Got::Nothing) {
            Got::Conn(conn) => {
                state.line.remove(&came);
                #[cfg(test)]
                self.stop.note(Mark::Out);
                Ok(Next::Conn(conn))
            }
            Got::Open if take => {
                slot.got = Got::Opening;
                Ok(Next::Open(Opening {
                    pool: self,
                    done: false,
                    came: Some(came),
                }))
            }
            Got::Open => {
                slot.got = Got::Open;
                Ok(Next::Turn)
            }
            Got::Failed(why) => {
                state.line.remove(&came);
                Err(unsent(&halt, why))
            }
            // Told when it is handed something; when a refusal's wait
            // ends, by the pool's own wake-up ([`Self::refuses`]).
            kept @ (Got::Nothing | Got::Opening) => {
                slot.got = kept;
                Ok(Next::Wait)
            }
        }
    }

    /// In tests, the turn to open a connection, out of the line, once
    /// nothing is being opened ([`TdClient::connect_verified`]), or the
    /// stop: what such an opening yields is the line's, as any is. No build
    /// that serves has it: there the turn is handed by [`Self::hand_out`]
    /// only (until 2026-12-13 this was product code that nothing called).
    #[cfg(test)]
    async fn open_now(&self) -> Result<Opening<'_>, TdError> {
        loop {
            let free = self.turn_free.notified();
            let mut free = std::pin::pin!(free);
            free.as_mut().enable();
            {
                let mut state = self.lock();
                if self.stop.gate().halted() {
                    return Err(TdError::Stopped);
                }
                if !state.opening {
                    state.opening = true;
                    return Ok(Opening {
                        pool: self,
                        done: false,
                        came: None,
                    });
                }
            }
            self.stop.waits(None, free).await?;
        }
    }

    /// The TD's quote limits refuse new connections for `wait` from now
    /// (zero: no more).
    #[cfg(test)]
    fn refuse_for(&self, wait: std::time::Duration, why: TdError) {
        let mut state = self.lock();
        if wait.is_zero() {
            state.refused = None;
            Self::disarm(&mut state);
        } else {
            self.refuses(&mut state, wait, why);
        }
        self.serve(&mut state);
    }

    /// The session halted: every free connection is closed, and every
    /// request that waits gets `why`: the stop, or for a loss of the TD the
    /// failure it is, as a failed opening gives. What the request is told
    /// of it is decided when it takes it, under the halt as it is then
    /// ([`unsent`]): a TD that said its model left service is the halt.
    fn close(&self, why: &TdError) {
        let mut state = self.lock();
        Self::disarm(&mut state);
        state.free.clear();
        for slot in state.line.values_mut() {
            // A failure handed before stays the request's answer.
            if !matches!(slot.got, Got::Failed(_)) {
                slot.got = Got::Failed(why.clone());
                slot.wake.notify_one();
            }
        }
    }

    /// The free connections.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.lock().free.len()
    }

    /// The requests in the line that have no connection yet.
    #[cfg(test)]
    fn waiting(&self) -> usize {
        self.waiting_places().len()
    }

    /// Their places, the oldest first.
    #[cfg(test)]
    fn waiting_places(&self) -> Vec<u64> {
        let state = self.lock();
        let waits = state
            .line
            .iter()
            .filter(|(_, s)| matches!(s.got, Got::Nothing | Got::Open));
        waits.map(|(came, _)| *came).collect()
    }

    /// The places of the requests that were handed a connection and have
    /// not taken it yet.
    #[cfg(test)]
    fn handed_places(&self) -> Vec<u64> {
        let state = self.lock();
        let handed = state
            .line
            .iter()
            .filter(|(_, s)| matches!(s.got, Got::Conn(_)));
        handed.map(|(came, _)| *came).collect()
    }

    /// The pool as it stands, for a test that checks its rule: the line,
    /// the oldest first, each request's place and what it holds (`n`
    /// nothing, `t` the turn to open, `o` opening, `c` a connection, `x` a
    /// connection the TD closed, `f` a failure); the free connections;
    /// whether the turn to open is out; whether a refusal is in force; and
    /// the connections the TD closed among the free and the handed.
    #[cfg(test)]
    fn shape(&self) -> Shape {
        let state = self.lock();
        let now = tokio::time::Instant::now();
        let closed = |conn: &Conn| usize::from(conn.send.is_closed());
        let mut shape = Shape {
            line: Vec::new(),
            free: state.free.len(),
            opening: state.opening,
            refused: state.refused.as_ref().is_some_and(|(at, _)| *at > now),
            closed: state.free.iter().map(closed).sum(),
        };
        for (came, slot) in &state.line {
            let holds = match &slot.got {
                Got::Nothing => 'n',
                Got::Open => 't',
                Got::Opening => 'o',
                Got::Conn(conn) if conn.send.is_closed() => {
                    shape.closed += 1;
                    'x'
                }
                Got::Conn(_) => 'c',
                Got::Failed(_) => 'f',
            };
            shape.line.push((*came, holds));
        }
        shape
    }
}

impl Drop for Pool {
    /// Its wake-up goes with it: a task that would sleep on to the end of
    /// a refusal's wait for a pool that is no more.
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        Self::disarm(state);
    }
}

/// [`Pool::shape`].
#[cfg(test)]
#[derive(Debug)]
struct Shape {
    line: Vec<(u64, char)>,
    free: usize,
    opening: bool,
    refused: bool,
    closed: usize,
}

/// A turn to open a connection, taken: one at a time. It ends with the
/// opening's outcome, each told under the pool's lock; dropped before (the
/// request ended), it is given back and passes on. The opening serves the
/// line, not the request that makes it: what it yields goes to the request
/// that waited longest.
struct Opening<'a> {
    pool: &'a Pool,
    done: bool,
    /// The place of the request of the line that opens; none, in tests,
    /// for an opening out of the line (`Pool::open_now`).
    came: Option<u64>,
}

impl Opening<'_> {
    /// The request that opened waits again, at its place: its opening
    /// ended. Not one told a failure meanwhile, which stays its answer.
    fn back(&self, state: &mut Pooled) {
        let Some(came) = self.came else {
            return;
        };
        if let Some(slot) = state.line.get_mut(&came) {
            if matches!(slot.got, Got::Opening) {
                slot.got = Got::Nothing;
            }
        }
    }

    /// The new connection, the line's: handed, in this step, to the
    /// request that waited longest, its opener when that is the one; free
    /// when none waits. Until 2026-12-13 it was its opener's whoever
    /// waited. Once the session halted it is closed, and none is handed.
    fn opened(mut self, conn: Conn) -> Result<(), TdError> {
        self.done = true;
        let mut state = self.pool.lock();
        let halt = self.pool.stop.gate();
        state.opening = false;
        state.refused = None;
        Pool::disarm(&mut state);
        self.back(&mut state);
        if halt.halted() {
            return Err(TdError::Stopped);
        }
        state.free.push(conn);
        self.pool.serve(&mut state);
        Ok(())
    }

    /// The TD's quote limits refused it, `busy`: none is opened for `wait`,
    /// and the request that opened it waits again at its own place, in this
    /// one step under the pool's lock: a connection given back from now on
    /// is handed to it before it is to a request that came after it, and
    /// one that does not wait such refusals out is handed this one. On a
    /// session that halted nothing is recorded and no wake-up is armed: its
    /// pool is closed (until 2026-12-13 a refusal that came back after a
    /// loss armed a wake-up again, for nobody).
    fn refused(mut self, wait: std::time::Duration, busy: TdError) {
        self.done = true;
        let mut state = self.pool.lock();
        state.opening = false;
        if !self.pool.stop.gate().halted() {
            self.pool.refuses(&mut state, wait, busy);
        }
        self.back(&mut state);
        self.pool.serve(&mut state);
    }

    /// It failed otherwise: every request that waits for a connection
    /// fails too, in this step, unsent; a request that asks after it is
    /// not touched. Its opener has the opening's own failure. On a session
    /// that stopped, the requests that wait get the stop, not this
    /// failure: a stop writes its halt, which ends every connection's
    /// driver, before it closes the pool, and an opening cut that way can
    /// fail between the two (until 2026-12-13 the requests that waited
    /// then ended as on a TD that failed, and the pool's close left them
    /// that answer).
    fn failed(mut self) {
        self.done = true;
        let mut state = self.pool.lock();
        state.opening = false;
        let why = if self.pool.stop.gate().stopped.is_some() {
            TdError::Stopped
        } else {
            TdError::Failed(
                "a new connection to the attested VM failed while this request waited for one"
                    .into(),
            )
        };
        for slot in state.line.values_mut() {
            if matches!(slot.got, Got::Nothing) {
                slot.got = Got::Failed(why.clone());
                slot.wake.notify_one();
            }
        }
        self.pool.serve(&mut state);
    }
}

impl Drop for Opening<'_> {
    fn drop(&mut self) {
        if !self.done {
            let mut state = self.pool.lock();
            state.opening = false;
            self.back(&mut state);
            self.pool.serve(&mut state);
        }
    }
}

/// A request's place among those that wait for a connection: the order it
/// came in, kept through all its waits and its own opening, and what wakes
/// it. Dropped, as when its request ends or its wait is cut, it leaves the
/// line and gives back what it was handed: a connection to the next
/// request, the turn to open to the next.
struct Place<'a> {
    pool: &'a Pool,
    /// Its order among the requests that waited, from its first ask on.
    came: Option<u64>,
    wake: Arc<tokio::sync::Notify>,
    waits_out: bool,
}

impl<'a> Place<'a> {
    fn of(pool: &'a Pool, waits_out: bool) -> Self {
        Self {
            pool,
            came: None,
            wake: Arc::new(tokio::sync::Notify::new()),
            waits_out,
        }
    }

    /// Until it is told something: handed a connection, the turn to open
    /// or a failure, by whoever changed the line or by the pool's own
    /// wake-up at the end of a refusal's wait ([`Pool::refuses`]).
    async fn wakes(&self) {
        self.wake.notified().await;
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        let Some(came) = self.came else {
            return;
        };
        let mut state = self.pool.lock();
        let Some(slot) = state.line.remove(&came) else {
            return;
        };
        match slot.got {
            Got::Conn(conn) => {
                if !self.pool.stop.gate().halted() {
                    state.free.push(conn);
                }
            }
            Got::Open => state.opening = false,
            // Nothing of the pool's goes with it: an opening's turn is its
            // guard's ([`Opening`], dropped before this).
            Got::Nothing | Got::Opening | Got::Failed(_) => return,
        }
        self.pool.serve(&mut state);
    }
}

/// The body of a streamed answer, read a frame at a time. Behind a trait so
/// the relay's reading of it is tested with a scripted source.
pub trait FrameSource: Send + 'static {
    /// The next bytes; `Ok(None)` at the clean end, `Err` if the body broke.
    /// Cancel-safe: nothing is lost when the future is dropped unfinished.
    fn next_bytes(
        &mut self,
    ) -> impl std::future::Future<Output = Result<Option<hyper::body::Bytes>, BodyBroke>> + Send;
    /// The body ended clean, whole and right or right after its error event:
    /// its connection may carry another request.
    fn keep(self);
}

/// A streamed body ended without its clean end, or past its size bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BodyBroke;

/// A streamed answer from the TD. Dropped without [`FrameSource::keep`], its
/// connection is closed: the TD sees the reader leave and stops generating.
pub struct TdStream {
    body: std::pin::Pin<Box<hyper::body::Incoming>>,
    conn: Conn,
    pool: Arc<Pool>,
    read: usize,
    since: tokio::time::Instant,
}

impl TdStream {
    /// The instant its request had its connection in hand: the stream's
    /// time counts from there.
    pub fn since(&self) -> tokio::time::Instant {
        self.since
    }
}

impl FrameSource for TdStream {
    async fn next_bytes(&mut self) -> Result<Option<hyper::body::Bytes>, BodyBroke> {
        use hyper::body::Body as _;
        loop {
            let frame = std::future::poll_fn(|cx| self.body.as_mut().poll_frame(cx)).await;
            let Some(frame) = frame else {
                return Ok(None);
            };
            // Trailers are not part of this protocol: a broken body too.
            let data = frame
                .map_err(|_| BodyBroke)?
                .into_data()
                .map_err(|_| BodyBroke)?;
            self.read += data.len();
            if self.read > MAX_BODY_BYTES {
                return Err(BodyBroke);
            }
            if !data.is_empty() {
                return Ok(Some(data));
            }
        }
    }

    fn keep(self) {
        self.pool.put(self.conn);
    }
}

/// How the TD took a streamed chat.
pub enum ChatStream {
    /// Not 2xx: the body read whole, as [`TdClient::chat`] gives it.
    Status(TdAnswer),
    /// 2xx, and whether its content type is `text/event-stream`.
    Open { event_stream: bool, body: TdStream },
}

/// How the TD took an SDK's chunked sealed request.
pub enum SealedStream {
    /// Not 2xx: the TD's refusal, read whole, with its `Retry-After`.
    Refused {
        status: axum::http::StatusCode,
        retry_after: Option<u32>,
        body: hyper::body::Bytes,
    },
    /// 2xx, and whether its content type is the one its request asked for
    /// ([`sealed_stream_type`]).
    Open { as_asked: bool, body: TdStream },
}

/// The content type of the TD's stream to a chunked sealed request:
/// `metered` when that request carries a usage reference, and only then.
pub fn sealed_stream_type(metered: bool) -> &'static str {
    if metered {
        x0ne_sdk::metered::MEDIA_TYPE_METERED
    } else {
        x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_RESPONSE
    }
}

/// A TD answer read whole.
#[derive(Debug)]
pub struct TdAnswer {
    pub status: axum::http::StatusCode,
    /// The body as JSON, or the start of its text as `{"error": ...}`.
    pub body: serde_json::Value,
    /// `Retry-After` in delay-seconds, when the TD sent one; 120 at most.
    pub retry_after: Option<u32>,
}

/// The longest `Retry-After` taken from the TD, and so passed on to a client.
const MAX_RETRY_AFTER_SECS: u32 = 120;

/// `Retry-After` as delay-seconds (RFC 9110: digits only), capped at
/// [`MAX_RETRY_AFTER_SECS`]; an HTTP date or anything else is dropped.
fn retry_after_secs(headers: &axum::http::HeaderMap) -> Option<u32> {
    let v = headers.get(axum::http::header::RETRY_AFTER)?.as_bytes();
    if v.is_empty() || v.len() > 9 || !v.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let secs: u32 = std::str::from_utf8(v).ok()?.parse().ok()?;
    Some(secs.min(MAX_RETRY_AFTER_SECS))
}

/// How long a request waits after the TD's quote limits refused the session
/// quote of a new connection for it, before that connection is opened
/// again: the refusal's `Retry-After` (120 s at most, [`retry_after_secs`]),
/// `local_api::TD_QUOTE_WAIT` when it names none, and never less than
/// `local_api::TD_BUSY_RETRY_EVERY`, which a `Retry-After: 0` would make a
/// loop.
pub(crate) fn quote_wait(retry_after: Option<u32>) -> std::time::Duration {
    retry_after
        .map_or(crate::local_api::TD_QUOTE_WAIT, |secs| {
            std::time::Duration::from_secs(u64::from(secs))
        })
        .max(crate::local_api::TD_BUSY_RETRY_EVERY)
}

/// A body as JSON, or the start of its text as an error.
fn json_or_error(bytes: &[u8]) -> serde_json::Value {
    serde_json::from_slice(bytes).unwrap_or_else(
        |_| serde_json::json!({ "error": String::from_utf8_lossy(&bytes[..bytes.len().min(500)]) }),
    )
}

/// Why a request got no answer from the TD.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TdError {
    /// The TD's quote limits turned a new connection away (429, or 503
    /// `busy`): it answered over the pinned channel and is at its limit.
    /// Nothing else was sent on that connection. `retry_after`: the
    /// refusal's `Retry-After`, in seconds. A request sent with a
    /// [`HandOver`] never gets it: it waits the refusal out
    /// (`TdClient::checked`).
    Busy {
        why: String,
        retry_after: Option<u32>,
    },
    /// The request's `not_after` came before it was handed to a connection
    /// (`Conn::send_by`): nothing of it was sent.
    Late,
    /// The request's caller left before it was handed to a connection
    /// (`Conn::send_by`): nothing of it was sent.
    Left,
    /// The session stopped, or lost its TD, before the request was handed
    /// to a connection (`Stop`): nothing of it was sent.
    Stopped,
    /// No answer, or one the session cannot go on with.
    Failed(String),
}

impl std::fmt::Display for TdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy { why, .. } | Self::Failed(why) => f.write_str(why),
            Self::Late => {
                f.write_str("its wait ran out before it was handed over: nothing was sent")
            }
            Self::Left => {
                f.write_str("its caller left before it was handed over: nothing was sent")
            }
            Self::Stopped => {
                f.write_str("the session stopped before it was handed over: nothing was sent")
            }
        }
    }
}

impl From<String> for TdError {
    fn from(why: String) -> Self {
        Self::Failed(why)
    }
}

impl From<TdError> for String {
    fn from(e: TdError) -> Self {
        e.to_string()
    }
}

/// Pinned, mutually authenticated HTTP/1.1 connections to one TD. No request
/// but the two attestation GETs and an SDK's e2e key GET ([`Self::e2e_key`],
/// whose answer this relay neither reads nor vouches for) goes over a
/// connection whose session quote has not passed [`SessionCheck`]; every new
/// connection is checked first.
pub struct TdClient {
    connector: tokio_rustls::TlsConnector,
    endpoint: String,
    host: String,
    client_nonce: [u8; 32],
    pin: Arc<ServerPin>,
    /// The key exchange group of the connection opened last.
    key_exchange: std::sync::Mutex<Option<rustls::NamedGroup>>,
    /// The connection the document came on, not yet checked.
    pending: tokio::sync::Mutex<Option<Conn>>,
    /// Checked connections, free, the requests that wait for one, and the
    /// one turn to open a new one ([`Pool`]): one at a time, so the TD has
    /// one session quote of this client in flight at most, however many
    /// requests ask for a connection at once.
    idle: Arc<Pool>,
    check: std::sync::OnceLock<SessionCheck>,
    /// Whether the session may still send ([`Stop`]): stopped by a check a
    /// later connection failed ([`Self::stop_on`]), by the relay
    /// ([`Self::stop_with`]), or its TD lost ([`Self::lose`]).
    stop: Arc<Stop>,
    /// In tests, the connections [`Self::open`] gives, in this order,
    /// instead of dialing the endpoint, which is unreachable once none is
    /// left: the session quote and the check of each are the real ones. A
    /// build that serves has no such field.
    #[cfg(test)]
    dialed: std::sync::Mutex<Option<std::collections::VecDeque<Conn>>>,
    /// In tests, the next refused connection is refused without the
    /// session's stop ([`Self::attested_conn`]): a client that tells its
    /// caller of a refusal and goes on serving, for the tests that must
    /// find one. A build that serves has no such field.
    #[cfg(test)]
    skips_a_stop: std::sync::atomic::AtomicBool,
    /// In tests, what happens, once, at the instant a request handed the
    /// turn to open a connection is about to take it ([`Self::checked`]):
    /// where a connection that another thread gives back falls. A build
    /// that serves has no such field.
    #[cfg(test)]
    at_the_leave: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// In tests, what happens, once, at the instant a new connection that
    /// failed has failed the requests that wait ([`Self::checked`]). A
    /// build that serves has no such field.
    #[cfg(test)]
    at_the_failure: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// In tests, what happens at the instant the TD's quote limits have
    /// refused the connection a request opened, when that request waits
    /// such refusals out ([`Self::checked`]), with its place in the line:
    /// where a connection that another thread gives back falls. A build
    /// that serves has no such field.
    #[cfg(test)]
    at_the_refusal: std::sync::Mutex<Option<Box<dyn FnMut(Option<u64>) + Send>>>,
    /// In tests, what happens, once, between the two steps of a stop
    /// ([`Self::stop_with`]): its halt written, its pool not closed yet,
    /// where an opening that another thread makes can fail. A build that
    /// serves has no such field.
    #[cfg(test)]
    at_the_halt: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    /// In tests, what every opening waits for before anything of it, one
    /// permit each ([`Self::open`]): a handshake that does not end until the
    /// test lets it. A build that serves has no such field.
    #[cfg(test)]
    open_gate: std::sync::Mutex<Option<Arc<tokio::sync::Semaphore>>>,
}

impl TdClient {
    /// `endpoint` is `host:port`. TLS 1.3, our certificate offered, the
    /// server pinned on first use (`tls::client_config`); `client_nonce` is
    /// the config's, the exporter context.
    pub fn new(
        identity: &TlsIdentity,
        endpoint: &str,
        client_nonce: [u8; 32],
    ) -> Result<Self, String> {
        let pin = ServerPin::new();
        let tls =
            crate::tls::client_config(identity, pin.clone()).map_err(|e| format!("TLS: {e}"))?;
        if endpoint.is_empty() || endpoint.contains('/') {
            return Err(format!("endpoint {endpoint:?} is not host:port"));
        }
        let host = endpoint
            .rsplit_once(':')
            .map(|(h, _)| h)
            .ok_or_else(|| format!("endpoint {endpoint:?} is not host:port"))?;
        let host = host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .to_string();
        rustls::pki_types::ServerName::try_from(host.clone())
            .map_err(|e| format!("endpoint {endpoint:?}: {e}"))?;
        let stop = Arc::new(Stop::default());
        Ok(Self {
            connector: tokio_rustls::TlsConnector::from(Arc::new(tls)),
            endpoint: endpoint.to_string(),
            host,
            client_nonce,
            pin,
            key_exchange: std::sync::Mutex::new(None),
            pending: tokio::sync::Mutex::new(None),
            idle: Pool::new(stop.clone()),
            check: std::sync::OnceLock::new(),
            stop,
            #[cfg(test)]
            dialed: std::sync::Mutex::new(None),
            #[cfg(test)]
            skips_a_stop: std::sync::atomic::AtomicBool::new(false),
            #[cfg(test)]
            at_the_leave: std::sync::Mutex::new(None),
            #[cfg(test)]
            at_the_failure: std::sync::Mutex::new(None),
            #[cfg(test)]
            at_the_refusal: std::sync::Mutex::new(None),
            #[cfg(test)]
            at_the_halt: std::sync::Mutex::new(None),
            #[cfg(test)]
            open_gate: std::sync::Mutex::new(None),
        })
    }

    pub fn pinned_spki(&self) -> Option<[u8; 32]> {
        self.pin.pinned()
    }

    /// Server certificates checked: one per connection, none resumed.
    pub fn server_checks(&self) -> u64 {
        self.pin.checks()
    }

    /// The key exchange group of the connection opened last, as this end
    /// computed its keys: the hybrid group (`tls::HYBRID_GROUP`) with a TD
    /// that has it, X25519 with a TD built before. None before any handshake.
    pub fn key_exchange_group(&self) -> Option<rustls::NamedGroup> {
        *self.key_exchange.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Why a later connection was refused, once one was.
    pub fn refusal(&self) -> Option<Refusal> {
        match &self.stop.gate().stopped {
            Some(Stopped::Refused(r)) => Some(r.clone()),
            _ => None,
        }
    }

    /// Whether the session may still send, as it is now.
    pub fn halt(&self) -> Halt {
        self.stop.gate().clone()
    }

    /// [`Self::halt`] as it changes.
    pub fn halts(&self) -> tokio::sync::watch::Receiver<Halt> {
        self.stop.watch()
    }

    /// The session stops for `why`, unless it stopped already: from then on
    /// nothing is handed to the TD, every request that waits gets the stop,
    /// every connection is closed (`Stop`).
    pub fn stop_with(&self, why: Stopped) {
        self.stop.stop(why);
        #[cfg(test)]
        self.halts_now();
        self.idle.close(&TdError::Stopped);
    }

    /// In tests, waits for [`Self::open_gate`] to let one more opening
    /// through, when a test set one.
    #[cfg(test)]
    async fn opens_now(&self) {
        let gate = self
            .open_gate
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(gate) = gate {
            if let Ok(through) = gate.acquire().await {
                through.forget();
            }
        }
    }

    /// In tests, runs what [`Self::at_the_halt`] holds, once.
    #[cfg(test)]
    fn halts_now(&self) {
        let then = self
            .at_the_halt
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(then) = then {
            then();
        }
    }

    /// The TD was lost: nothing more is handed to it, every request that
    /// waits gets the stop, the free connections are closed; what is under
    /// way goes on.
    pub fn lose(&self) {
        self.says_lost();
        self.closes_as_lost();
    }

    /// The first half of [`Self::lose`]: the halt says the TD is lost.
    fn says_lost(&self) {
        self.stop.lose();
    }

    /// Its second half: the pool closed, each request that waits for a
    /// connection handed the loss, as a failure of the TD.
    fn closes_as_lost(&self) {
        self.idle.close(&TdError::Failed(
            "the attested VM was lost while this request waited for a connection".into(),
        ));
    }

    /// SECURITY (invariant 9): the TD said its model left
    /// service. Lost, as [`Self::lose`]: nothing more is handed to it, the
    /// free connections are closed, what is under way goes on. A request
    /// that waits for a connection gets the session's halt
    /// ([`TdError::Stopped`]: nothing of it was sent), not the failure of a
    /// TD that cannot be reached: the relay answers it, and every request
    /// it has not handed over, as one its caller may send to another node
    /// ([`Halt::out_of_service`]). So does it whatever closes the pool, and
    /// when: from the instant the halt says so, a request of the line is
    /// told the halt for any failure it was handed, before or after
    /// (`unsent`, read in `Pool::ask`).
    pub fn lose_out_of_service(&self) {
        self.says_out_of_service();
        self.closes_as_out_of_service();
    }

    /// The first half of [`Self::lose_out_of_service`]: the halt says the
    /// TD is lost, and that it said its model left service.
    fn says_out_of_service(&self) {
        self.stop.lose_out_of_service();
    }

    /// Its second half: the pool closed, each request that waits for a
    /// connection handed the session's halt.
    fn closes_as_out_of_service(&self) {
        self.idle.close(&TdError::Stopped);
    }

    /// The one wait of a request: `fut`, until the session stops or loses
    /// its TD, or `by`'s caller leaves or its time ends (`Stop::waits`).
    pub async fn awaits<F: std::future::Future>(
        &self,
        by: Option<HandOver<'_>>,
        fut: F,
    ) -> Result<F::Output, TdError> {
        self.stop.waits(by, fut).await
    }

    async fn open(&self) -> Result<Conn, String> {
        #[cfg(test)]
        self.opens_now().await;
        #[cfg(test)]
        if let Some(dialed) = self
            .dialed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            return dialed
                .pop_front()
                .ok_or_else(|| format!("connect {}: nothing listens (test)", self.endpoint));
        }
        let tcp = tokio::time::timeout(
            CONNECT_TIMEOUT,
            tokio::net::TcpStream::connect(&self.endpoint),
        )
        .await
        .map_err(|_| format!("connect {}: timed out", self.endpoint))?
        .map_err(|e| format!("connect {}: {e}", self.endpoint))?;
        let _ = tcp.set_nodelay(true);
        let name = rustls::pki_types::ServerName::try_from(self.host.clone())
            .map_err(|e| format!("server name: {e}"))?;
        let tls = tokio::time::timeout(CONNECT_TIMEOUT, self.connector.connect(name, tcp))
            .await
            .map_err(|_| "TLS handshake: timed out".to_string())?
            .map_err(|e| format!("TLS handshake: {e}"))?;
        *self.key_exchange.lock().unwrap_or_else(|e| e.into_inner()) =
            crate::tls::negotiated_group(tls.get_ref().1);
        let exporter = crate::tls::exporter(tls.get_ref().1, &self.client_nonce)
            .map_err(|e| format!("TLS exporter: {e}"))?;
        let (send, conn) = hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(tls))
            .await
            .map_err(|e| format!("HTTP: {e}"))?;
        Ok(Conn::driven(send, exporter, &self.stop, conn))
    }

    async fn exchange(
        &self,
        conn: &mut Conn,
        method: axum::http::Method,
        path: &str,
        body: Option<Vec<u8>>,
        timeout: std::time::Duration,
    ) -> Result<TdAnswer, String> {
        self.exchange_by(conn, method, path, body.map(Into::into), timeout, None)
            .await
            .map_err(|e| e.to_string())
    }

    /// [`Self::exchange`], handed to the connection only as `by` lets it
    /// when given ([`Conn::send_by`]).
    async fn exchange_by(
        &self,
        conn: &mut Conn,
        method: axum::http::Method,
        path: &str,
        body: Option<hyper::body::Bytes>,
        timeout: std::time::Duration,
        by: Option<HandOver<'_>>,
    ) -> Result<TdAnswer, TdError> {
        let body = body.map(|b| ("application/json", b));
        let (status, retry_after, bytes) = self
            .exchange_capped_by(conn, method, path, body, timeout, MAX_BODY_BYTES, by)
            .await?;
        Ok(TdAnswer {
            status,
            body: json_or_error(&bytes),
            retry_after,
        })
    }

    /// One request, its body of this content type, the answer's bytes as
    /// they came, refused past `cap` bytes; handed to the connection only
    /// as `by` lets it when given ([`Conn::send_by`]). An error names the
    /// method, the path and the transport's reason, never a byte of either
    /// body; a stop stays the stop ([`TdError::Stopped`]), not its text
    /// (until 2026-12-13 these exchanges were typed as text).
    #[allow(clippy::too_many_arguments)]
    async fn exchange_capped_by(
        &self,
        conn: &mut Conn,
        method: axum::http::Method,
        path: &str,
        body: Option<(&'static str, hyper::body::Bytes)>,
        timeout: std::time::Duration,
        cap: usize,
        by: Option<HandOver<'_>>,
    ) -> Result<(axum::http::StatusCode, Option<u32>, hyper::body::Bytes), TdError> {
        let what = format!("{method} {path}");
        let mut req = axum::http::Request::builder()
            .method(method)
            .uri(path)
            .header(axum::http::header::HOST, &self.endpoint);
        let body = match body {
            Some((content_type, b)) => {
                req = req.header(axum::http::header::CONTENT_TYPE, content_type);
                b
            }
            None => hyper::body::Bytes::new(),
        };
        let req = req
            .body(axum::body::Body::from(body))
            .map_err(|e| format!("{what}: {e}"))?;
        let exchange = async {
            let resp = conn.send_by(req, by, &what).await?;
            let status = resp.status();
            let retry_after = retry_after_secs(resp.headers());
            let bytes = axum::body::to_bytes(axum::body::Body::new(resp.into_body()), cap)
                .await
                .map_err(|e| self.cut_or(&what, &e))?;
            Ok::<_, TdError>((status, retry_after, bytes))
        };
        tokio::time::timeout(timeout, exchange)
            .await
            .map_err(|_| format!("{what}: timed out"))?
    }

    /// `GET /v2/e2e/key?nonce=<nonce>` for an SDK, on a new connection to
    /// the pinned TD: the TD quotes once per connection, and a checked one
    /// took its session quote. The answer is the TD's status and bytes as
    /// they came: the SDK verifies the document, this relay does not. The
    /// opening of that connection is the request's one wait
    /// (`Stop::waits`): it ends when the session stops or loses its TD,
    /// when `by`'s caller leaves, and at `by`'s `not_after`; and the
    /// request is handed to the connection only as `by` lets it
    /// (`Conn::send_by`). Until 2026-12-14 the opening was awaited as it
    /// was: a stop met only once the handshake had ended, and a caller's
    /// leaving not at all.
    pub async fn e2e_key(
        &self,
        nonce: &[u8; 32],
        by: HandOver<'_>,
    ) -> Result<(axum::http::StatusCode, hyper::body::Bytes), TdError> {
        let path = format!("/v2/e2e/key?nonce={}", hex(nonce));
        let opened = self.stop.waits(Some(by), self.open()).await?;
        let mut conn = opened.map_err(TdError::Failed)?;
        let (status, _, bytes) = self
            .exchange_capped_by(
                &mut conn,
                axum::http::Method::GET,
                &path,
                None,
                REQUEST_TIMEOUT,
                MAX_BODY_BYTES,
                Some(by),
            )
            .await?;
        Ok((status, bytes))
    }

    /// `POST /v2/e2e/chat` for an SDK: its sealed request, carried as it
    /// came, on a checked connection, handed to it only as `by` lets it
    /// when given (`Conn::send_by`); the sealed answer as it came, with the
    /// TD's `Retry-After`. Nothing here can open either.
    pub async fn e2e_chat(
        &self,
        sealed: hyper::body::Bytes,
        by: Option<HandOver<'_>>,
    ) -> Result<(axum::http::StatusCode, Option<u32>, hyper::body::Bytes), TdError> {
        let mut conn = self.checked_by(by).await?;
        let out = self
            .exchange_capped_by(
                &mut conn,
                axum::http::Method::POST,
                "/v2/e2e/chat",
                Some((x0ne_sdk::ohttp::MEDIA_TYPE_REQUEST, sealed)),
                CHAT_TIMEOUT,
                MAX_BODY_BYTES,
                by,
            )
            .await;
        if keeps_conn(&out) {
            self.idle.put(conn);
        }
        out
    }

    /// [`Self::e2e_chat`] with the carrier's `reference`
    /// (`x0ne-usage-reference`, 64 lowercase hex digits): the TD's answer and,
    /// next to it, its `x0ne-usage-record` as it came, when it is one header
    /// of that record's size. Verified by whoever bills on it, not here.
    pub async fn e2e_chat_referenced(
        &self,
        sealed: hyper::body::Bytes,
        reference: &str,
        by: Option<HandOver<'_>>,
    ) -> Result<
        (
            axum::http::StatusCode,
            Option<u32>,
            hyper::body::Bytes,
            Option<axum::http::HeaderValue>,
        ),
        TdError,
    > {
        let what = "POST /v2/e2e/chat";
        let mut conn = self.checked_by(by).await?;
        let req = axum::http::Request::builder()
            .method(axum::http::Method::POST)
            .uri("/v2/e2e/chat")
            .header(axum::http::header::HOST, &self.endpoint)
            .header(
                axum::http::header::CONTENT_TYPE,
                x0ne_sdk::ohttp::MEDIA_TYPE_REQUEST,
            )
            .header(x0ne_sdk::usage::REFERENCE_HEADER, reference)
            .body(axum::body::Body::from(sealed))
            .map_err(|e| TdError::Failed(format!("{what}: {e}")))?;
        let exchange = async {
            let resp = conn.send_by(req, by, what).await?;
            let status = resp.status();
            let retry_after = retry_after_secs(resp.headers());
            let record = resp
                .headers()
                .get(x0ne_sdk::usage::RECORD_HEADER)
                .filter(|v| v.len() == x0ne_sdk::usage::HEADER_VALUE_LEN)
                .cloned();
            let bytes =
                axum::body::to_bytes(axum::body::Body::new(resp.into_body()), MAX_BODY_BYTES)
                    .await
                    .map_err(|e| self.cut_or(what, &e))?;
            Ok::<_, TdError>((status, retry_after, bytes, record))
        };
        let out = tokio::time::timeout(CHAT_TIMEOUT, exchange)
            .await
            .map_err(|_| TdError::Failed(format!("{what}: timed out")))
            .and_then(|r| r);
        if keeps_conn(&out) {
            self.idle.put(conn);
        }
        out
    }

    /// `POST /v2/e2e/chat` for an SDK's chunked request
    /// (`message/ohttp-chunked-req`), carried as it came, with the carrier's
    /// usage `reference` when it gave one (`x0ne-usage-reference`), on a
    /// checked connection, handed to it only as `by` lets it when given
    /// (`Conn::send_by`); the TD's head `within` that long of the instant
    /// the connection is in hand ([`TdStream::since`]), not of the instant
    /// the request asked for one: the wait for a connection has its own
    /// bound, `by`. A 2xx hands the body over unread, frame by frame: its
    /// connection returns to the pool only through [`FrameSource::keep`].
    /// Nothing here can open either side.
    pub async fn e2e_chat_stream(
        &self,
        sealed: hyper::body::Bytes,
        reference: Option<&str>,
        within: std::time::Duration,
        by: Option<HandOver<'_>>,
    ) -> Result<SealedStream, TdError> {
        let what = "POST /v2/e2e/chat";
        let mut conn = self.checked_by(by).await?;
        let since = tokio::time::Instant::now();
        let deadline = since + within;
        let mut req = axum::http::Request::builder()
            .method(axum::http::Method::POST)
            .uri("/v2/e2e/chat")
            .header(axum::http::header::HOST, &self.endpoint)
            .header(
                axum::http::header::CONTENT_TYPE,
                x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_REQUEST,
            );
        if let Some(reference) = reference {
            req = req.header(x0ne_sdk::usage::REFERENCE_HEADER, reference);
        }
        let req = req
            .body(axum::body::Body::from(sealed))
            .map_err(|e| format!("{what}: {e}"))?;
        let sent = tokio::time::timeout_at(deadline, conn.send_by(req, by, what)).await;
        let resp = match sent {
            Ok(Ok(resp)) => resp,
            Ok(Err(unsent @ (TdError::Late | TdError::Left))) => {
                self.idle.put(conn);
                return Err(unsent);
            }
            Ok(Err(e)) => return Err(e),
            Err(_) => return Err(format!("{what}: timed out").into()),
        };
        let status = resp.status();
        if !status.is_success() {
            let retry_after = retry_after_secs(resp.headers());
            let read =
                axum::body::to_bytes(axum::body::Body::new(resp.into_body()), MAX_BODY_BYTES);
            let body = tokio::time::timeout_at(deadline, read)
                .await
                .map_err(|_| format!("{what}: timed out"))?
                .map_err(|e| format!("{what}: {e}"))?;
            self.idle.put(conn);
            return Ok(SealedStream::Refused {
                status,
                retry_after,
                body,
            });
        }
        let as_asked = resp
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v == sealed_stream_type(reference.is_some()));
        Ok(SealedStream::Open {
            as_asked,
            body: TdStream {
                body: Box::pin(resp.into_body()),
                conn,
                pool: self.idle.clone(),
                read: 0,
                since,
            },
        })
    }

    async fn session_doc(&self, conn: &mut Conn) -> Result<crate::attest_v2::SessionDoc, TdError> {
        let TdAnswer {
            status,
            body: value,
            retry_after,
        } = self
            .exchange_by(
                conn,
                axum::http::Method::GET,
                "/v2/attestation/session",
                None,
                REQUEST_TIMEOUT,
                None,
            )
            .await?;
        if !status.is_success() {
            let why = format!("/v2/attestation/session answered {status}: {value}");
            // The TD's quote limits (`cloud_serve::refused`); a quote that
            // failed in the TD (503 "session quote unavailable") is no limit.
            let limited = status == axum::http::StatusCode::TOO_MANY_REQUESTS
                || (status == axum::http::StatusCode::SERVICE_UNAVAILABLE
                    && value["error"] == "busy");
            return Err(if limited {
                TdError::Busy { why, retry_after }
            } else {
                TdError::Failed(why)
            });
        }
        serde_json::from_value(value)
            .map_err(|e| TdError::Failed(format!("/v2/attestation/session: {e}")))
    }

    /// `GET /v2/attestation` on a new connection, kept for [`Self::establish`].
    pub async fn attestation(&self) -> Result<Document, String> {
        let mut conn = self
            .open()
            .await
            .map_err(|e| format!("GET /v2/attestation: {e}"))?;
        let TdAnswer {
            status,
            body: value,
            ..
        } = self
            .exchange(
                &mut conn,
                axum::http::Method::GET,
                "/v2/attestation",
                None,
                REQUEST_TIMEOUT,
            )
            .await?;
        if !status.is_success() {
            return Err(format!("/v2/attestation answered {status}: {value}"));
        }
        let doc = serde_json::from_value(value)
            .map_err(|e| format!("/v2/attestation is not an attestation document: {e}"))?;
        *self.pending.lock().await = Some(conn);
        Ok(doc)
    }

    /// The verdict passed: check the session quote of the connection the
    /// document came on, then admit it. Nothing else is sent before.
    pub async fn establish(&self, check: SessionCheck) -> Result<(), Refusal> {
        let mut conn = self
            .pending
            .lock()
            .await
            .take()
            .ok_or_else(|| refuse(88, "no connection carried the document"))?;
        let session = self
            .session_doc(&mut conn)
            .await
            .map_err(|e| refuse(88, format!("session attestation: {e}")))?;
        check.verify(&session, &conn.exporter)?;
        self.check
            .set(check)
            .map_err(|_| refuse(88, "the session was already established"))?;
        self.idle.put(conn);
        Ok(())
    }

    /// In tests, a new connection whose session quote passed the check, or
    /// the refusal.
    #[cfg(test)]
    pub async fn connect_verified(&self) -> Result<(), String> {
        self.verified_conn_new(None).await?;
        Ok(())
    }

    /// In tests, [`Self::connect_verified`] on `conn`: the turn to open
    /// taken first, then `conn` opened by it, its session quote read and
    /// checked; no request can open `conn` meanwhile, nor any other.
    #[cfg(test)]
    async fn connect_verified_on(&self, conn: Conn) -> Result<(), String> {
        self.verified_conn_new(Some(conn)).await?;
        Ok(())
    }

    /// In tests, the next refused connection is refused without the
    /// session's stop ([`Self::attested_conn`]).
    #[cfg(test)]
    fn skips_the_next_stop(&self) {
        self.skips_a_stop
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// In tests, a new connection, opened and attested now, out of the
    /// line, when no other is being opened ([`Pool::open_now`]): the line's,
    /// as every connection opened is ([`Opening::opened`]); none once the
    /// session stopped.
    #[cfg(test)]
    async fn verified_conn_new(&self, first: Option<Conn>) -> Result<(), TdError> {
        let opening = self.idle.open_now().await?;
        // The turn is this opening's: `first` is the connection it opens.
        if let Some(conn) = first {
            let mut dialed = self.dialed.lock().unwrap();
            dialed.as_mut().expect("a scripted client").push_front(conn);
        }
        match self.attested_conn().await {
            Ok(conn) => opening.opened(conn),
            Err(TdError::Busy { why, retry_after }) => {
                let busy = TdError::Busy { why, retry_after };
                opening.refused(quote_wait(retry_after), busy.clone());
                Err(busy)
            }
            Err(failed) => {
                opening.failed();
                Err(failed)
            }
        }
    }

    /// A new connection: its handshake, its session quote, and that quote
    /// checked against the session before anything else is sent on it.
    /// Called with the turn to open only ([`Opening`]).
    async fn attested_conn(&self) -> Result<Conn, TdError> {
        let check = self.check.get().ok_or_else(|| {
            TdError::Failed("the session is not established: nothing is sent".into())
        })?;
        let mut conn = self.open().await?;
        let session = self.session_doc(&mut conn).await?;
        if let Err(r) = check.verify(&session, &conn.exporter) {
            #[cfg(test)]
            if self
                .skips_a_stop
                .swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                return Err(TdError::Failed(format!("new connection refused: {r}")));
            }
            self.stop_on(&r);
            return Err(TdError::Failed(format!("new connection refused: {r}")));
        }
        Ok(conn)
    }

    /// Why an answer broke off, `e`: cut as the session stopped, which
    /// closed its connection, or `e` itself.
    fn cut_or(&self, what: &str, e: &dyn std::fmt::Display) -> TdError {
        if self.stop.gate().stopped.is_some() {
            TdError::Failed(format!("{what}: cut as the session stopped"))
        } else {
            TdError::Failed(format!("{what}: {e}"))
        }
    }

    /// The session stops on `r`, the refusal of a connection's attestation
    /// ([`Self::stop_with`]): the first stop stands.
    fn stop_on(&self, r: &Refusal) {
        self.stop_with(Stopped::Refused(r.clone()));
    }

    /// A checked connection for one request: the one the pool hands it, in
    /// the order the requests came ([`Pool`]): a free one, one given back,
    /// or one just opened, by this request or by another. It opens one when
    /// it is handed the turn to open, one opening at a time: the lanes of a
    /// batch ask for theirs together, and the TD's quote limits, which take
    /// one quote at a time and 8 waiting, would refuse the rest. A request
    /// handed that turn that is given a connection back before it opens
    /// takes that one and opens none. What its opening yields is the
    /// line's: it asks again, and takes it when it is the request that
    /// waited longest ([`Opening::opened`]); refused by the TD's quote
    /// limits, it waits again at its place ([`Opening::refused`]).
    ///
    /// With `waits_out`, a new connection the TD's quote limits refuse
    /// ([`TdError::Busy`]) is not an error: no new connection is opened
    /// before the refusal's wait has passed ([`quote_wait`]), and meanwhile
    /// the request is in the line for a connection given back; when that
    /// wait ends the pool hands the turn to open to the request that
    /// waited longest ([`Pool::refuses`]). Only for a
    /// caller that waits within its own deadline ([`Self::checked_by`] with
    /// a [`HandOver`]): nothing here ends the wait on a TD that refuses for
    /// ever. Without, the refusal is the error, at once, whoever met it.
    ///
    /// A new connection that fails otherwise ([`TdError::Failed`]: the TD
    /// not reached, a handshake or a session quote that does not end, a
    /// quote the session refuses) fails the requests that wait for a
    /// connection then, in the same step, unsent ([`Opening::failed`]).
    async fn checked(&self, waits_out: bool) -> Result<Conn, TdError> {
        let mut place = Place::of(&self.idle, waits_out);
        let mut take = false;
        loop {
            match self.idle.ask(&mut place, take)? {
                Next::Conn(conn) => return Ok(conn),
                Next::Wait => {
                    take = false;
                    place.wakes().await;
                }
                // Handed the turn to open: taken at once, by the next ask;
                // a connection handed to it in between wins.
                Next::Turn => {
                    #[cfg(test)]
                    self.leaves_now();
                    take = true;
                }
                Next::Open(opening) => {
                    take = false;
                    match self.attested_conn().await {
                        // The line's: this request's when it asks again,
                        // if it is the one that waited longest.
                        Ok(conn) => opening.opened(conn)?,
                        // A request that does not wait refusals out is
                        // handed this one when it asks again.
                        Err(TdError::Busy { why, retry_after }) => {
                            let busy = TdError::Busy { why, retry_after };
                            opening.refused(quote_wait(retry_after), busy);
                            #[cfg(test)]
                            self.refused_now(place.came);
                        }
                        Err(failed) => {
                            opening.failed();
                            #[cfg(test)]
                            self.fails_now();
                            return Err(failed);
                        }
                    }
                }
            }
        }
    }

    /// In tests, runs what [`Self::at_the_leave`] holds, once.
    #[cfg(test)]
    fn leaves_now(&self) {
        let then = self
            .at_the_leave
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(then) = then {
            then();
        }
    }

    /// In tests, runs what [`Self::at_the_failure`] holds, once.
    #[cfg(test)]
    fn fails_now(&self) {
        let then = self
            .at_the_failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(then) = then {
            then();
        }
    }

    /// In tests, runs what [`Self::at_the_refusal`] holds, for the request
    /// whose place in the line is `came`.
    #[cfg(test)]
    fn refused_now(&self, came: Option<u64>) {
        let mut then = self
            .at_the_refusal
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(then) = then.as_mut() {
            then(came);
        }
    }

    /// In tests, as if the TD's quote limits had refused a new connection
    /// for `wait` from now (zero: no more).
    #[cfg(test)]
    fn refuse_for(&self, wait: std::time::Duration) {
        let busy = TdError::Busy {
            why: "/v2/attestation/session answered 429 Too Many Requests".into(),
            retry_after: u32::try_from(wait.as_secs()).ok(),
        };
        self.idle.refuse_for(wait, busy);
    }

    /// [`Self::checked`], then the connection ready to take a request,
    /// both waited for as the request's one wait ([`Stop::waits`]): until
    /// `by`'s `not_after` at most ([`TdError::Late`]), no longer than its
    /// caller waits ([`TdError::Left`]), and no longer than the session
    /// serves ([`TdError::Stopped`]); without `by`, until the session stops
    /// only. A new connection's handshake and session quote are cut there,
    /// as nothing was handed to it yet, and so is the wait for the TD's
    /// quote limits, which only a request with a `by` waits out. A loss of
    /// the TD ends the second wait, of a request that has its connection,
    /// as a stop does, and the connection is closed; the first it leaves to
    /// its own outcome ([`Stop::waits_for_conn`]). Whoever sends on it
    /// looks at `by` and the stop once more, last, right before handing the
    /// request over ([`Conn::send_by`]).
    async fn checked_by(&self, by: Option<HandOver<'_>>) -> Result<Conn, TdError> {
        let mut conn = self
            .stop
            .waits_for_conn(by, self.checked(by.is_some()))
            .await??;
        // Its error, if any, is the send's own, met again where it sends.
        let ready = self.stop.waits(by, conn.send.ready()).await;
        if let Err(ended) = ready {
            self.idle.put(conn);
            return Err(ended);
        }
        Ok(conn)
    }

    async fn request(
        &self,
        method: axum::http::Method,
        path: &str,
        body: Option<Vec<u8>>,
        timeout: std::time::Duration,
    ) -> Result<TdAnswer, TdError> {
        self.request_by(method, path, body.map(Into::into), timeout, None)
            .await
    }

    /// [`Self::request`], handed to a connection only as `by` lets it
    /// when given ([`Self::checked_by`], [`Conn::send_by`]).
    async fn request_by(
        &self,
        method: axum::http::Method,
        path: &str,
        body: Option<hyper::body::Bytes>,
        timeout: std::time::Duration,
        by: Option<HandOver<'_>>,
    ) -> Result<TdAnswer, TdError> {
        let mut conn = self.checked_by(by).await?;
        let out = self
            .exchange_by(&mut conn, method, path, body, timeout, by)
            .await;
        if keeps_conn(&out) {
            self.idle.put(conn);
        }
        out
    }

    pub async fn post_key(&self, key: &[u8]) -> Result<(), String> {
        let body = zeroize::Zeroizing::new(crate::channel_key::KeyRequest::to_json(key));
        let TdAnswer {
            status,
            body: value,
            ..
        } = self
            .request(
                axum::http::Method::POST,
                "/v2/key",
                Some(body.to_string().into_bytes()),
                REQUEST_TIMEOUT,
            )
            .await?;
        if status != axum::http::StatusCode::ACCEPTED {
            return Err(format!(
                "/v2/key answered {status}: {}",
                value["error"].as_str().unwrap_or("")
            ));
        }
        Ok(())
    }

    /// The TD's recipient key for one release, checked against the session:
    /// the key the owner's model key may be wrapped to, or the refusal.
    pub async fn model_key_recipient(
        &self,
        release_nonce: &[u8; 32],
    ) -> Result<crate::model_key::RecipientBinding, Refusal> {
        let check = self
            .check
            .get()
            .ok_or_else(|| refuse(88, "the session is not established: nothing is sent"))?;
        let path = format!("/v2/model-key/recipient?nonce={}", hex(release_nonce));
        let TdAnswer {
            status,
            body: value,
            ..
        } = self
            .request(axum::http::Method::GET, &path, None, REQUEST_TIMEOUT)
            .await
            .map_err(|e| refuse(88, format!("recipient quote: {e}")))?;
        if !status.is_success() {
            return Err(refuse(
                70,
                format!(
                    "the TD gave no recipient quote ({status}): {}",
                    value["error"].as_str().unwrap_or("")
                ),
            ));
        }
        let doc: crate::model_key::RecipientDoc = serde_json::from_value(value)
            .map_err(|e| refuse(88, format!("recipient document: {e}")))?;
        check.verify_recipient(&doc, release_nonce)
    }

    /// `GET /v2/model-key/recipient?nonce=` for the model owner's SDK
    /// (`--owner-key-from-client`), on a checked connection: the TD's status
    /// and bytes as they came, at most [`MAX_CARRIED_ANSWER_BYTES`]. The SDK
    /// verifies the document; this relay neither reads nor vouches for it.
    /// Waited for and handed over as `by` lets it (`TdClient::carry`).
    pub async fn carry_model_key_recipient(
        &self,
        release_nonce: &[u8; 32],
        by: HandOver<'_>,
    ) -> Result<(axum::http::StatusCode, hyper::body::Bytes), TdError> {
        let path = format!("/v2/model-key/recipient?nonce={}", hex(release_nonce));
        self.carry(axum::http::Method::GET, &path, None, by).await
    }

    /// `POST /v2/model-key` for the model owner's SDK: its wrapped key as it
    /// came, on a checked connection; the TD's status and bytes as they came,
    /// at most [`MAX_CARRIED_ANSWER_BYTES`]. Waited for and handed over as
    /// `by` lets it (`TdClient::carry`).
    pub async fn carry_model_key(
        &self,
        wrapped: hyper::body::Bytes,
        by: HandOver<'_>,
    ) -> Result<(axum::http::StatusCode, hyper::body::Bytes), TdError> {
        let body = Some(("application/json", wrapped));
        self.carry(axum::http::Method::POST, "/v2/model-key", body, by)
            .await
    }

    /// One exchange carried for the model owner's SDK, as a chat request
    /// is sent: its connection waited for as the request's one wait
    /// ([`Self::checked_by`]: within `by`, no longer than its caller waits
    /// nor than the session serves, a refusal of the TD's quote limits
    /// waited out in the line), and the request handed over only as `by`
    /// lets it ([`Conn::send_by`]). The connection goes back to the pool
    /// after a whole answer, or unsent. Until 2026-12-13 these exchanges
    /// took a connection outside that wait: a stop did not end the opening
    /// of one, a refusal of the quote limits was their answer at once, on
    /// a lost session too, and nothing bounded their time in the line.
    async fn carry(
        &self,
        method: axum::http::Method,
        path: &str,
        body: Option<(&'static str, hyper::body::Bytes)>,
        by: HandOver<'_>,
    ) -> Result<(axum::http::StatusCode, hyper::body::Bytes), TdError> {
        let mut conn = self.checked_by(Some(by)).await?;
        let out = self
            .exchange_capped_by(
                &mut conn,
                method,
                path,
                body,
                REQUEST_TIMEOUT,
                MAX_CARRIED_ANSWER_BYTES,
                Some(by),
            )
            .await;
        if keeps_conn(&out) {
            self.idle.put(conn);
        }
        out.map(|(status, _, bytes)| (status, bytes))
    }

    /// `POST /v2/model-key`: the owner's key, wrapped.
    pub async fn post_model_key(&self, wrapped: &crate::model_key::Wrapped) -> Result<(), String> {
        let body = serde_json::to_vec(wrapped).map_err(|e| e.to_string())?;
        let TdAnswer {
            status,
            body: value,
            ..
        } = self
            .request(
                axum::http::Method::POST,
                "/v2/model-key",
                Some(body),
                REQUEST_TIMEOUT,
            )
            .await?;
        if status != axum::http::StatusCode::ACCEPTED {
            return Err(format!(
                "/v2/model-key answered {status}: {}",
                value["error"].as_str().unwrap_or("")
            ));
        }
        Ok(())
    }

    pub async fn ready(&self) -> Result<ReadyStatus, String> {
        let TdAnswer {
            status,
            body: value,
            ..
        } = self
            .request(axum::http::Method::GET, "/v2/ready", None, REQUEST_TIMEOUT)
            .await?;
        if !status.is_success() {
            return Err(format!("/v2/ready answered {status}"));
        }
        serde_json::from_value(value).map_err(|e| format!("/v2/ready: {e}"))
    }

    /// `body`, handed to a connection only as `by` lets it when given
    /// (`Conn::send_by`).
    pub async fn chat(
        &self,
        body: &serde_json::Value,
        by: Option<HandOver<'_>>,
    ) -> Result<TdAnswer, TdError> {
        let bytes = serde_json::to_vec(body).map_err(|e| format!("chat body: {e}"))?;
        self.chat_bytes(bytes.into(), by).await
    }

    /// [`Self::chat`], its body as the bytes that go to the TD.
    pub async fn chat_bytes(
        &self,
        body: hyper::body::Bytes,
        by: Option<HandOver<'_>>,
    ) -> Result<TdAnswer, TdError> {
        self.request_by(
            axum::http::Method::POST,
            "/v1/chat/completions",
            Some(body),
            CHAT_TIMEOUT,
            by,
        )
        .await
    }

    /// `body` with `stream: true`, on a checked connection, handed to it
    /// only as `by` lets it when given (`Conn::send_by`); the headers
    /// `within` that long of the instant the connection is in hand
    /// ([`TdStream::since`]). A 2xx hands the body over unread: its
    /// connection returns to the pool only through [`FrameSource::keep`].
    /// Until 2026-12-13 the stream's time was counted from before the wait
    /// for a connection: a request that waited a refusal of the TD's quote
    /// limits out had that much less for its stream, which the relay then
    /// cut, losing the session, while the TD answered as it should.
    pub async fn chat_stream(
        &self,
        body: &serde_json::Value,
        within: std::time::Duration,
        by: Option<HandOver<'_>>,
    ) -> Result<ChatStream, TdError> {
        let bytes = serde_json::to_vec(body).map_err(|e| format!("chat body: {e}"))?;
        self.chat_stream_bytes(bytes.into(), within, by).await
    }

    /// [`Self::chat_stream`], its body as the bytes that go to the TD,
    /// `stream: true` in them.
    pub async fn chat_stream_bytes(
        &self,
        bytes: hyper::body::Bytes,
        within: std::time::Duration,
        by: Option<HandOver<'_>>,
    ) -> Result<ChatStream, TdError> {
        let what = "POST /v1/chat/completions";
        let mut conn = self.checked_by(by).await?;
        let since = tokio::time::Instant::now();
        let deadline = since + within;
        let req = axum::http::Request::builder()
            .method(axum::http::Method::POST)
            .uri("/v1/chat/completions")
            .header(axum::http::header::HOST, &self.endpoint)
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .body(axum::body::Body::from(bytes))
            .map_err(|e| format!("{what}: {e}"))?;
        let sent = tokio::time::timeout_at(deadline, conn.send_by(req, by, what)).await;
        let resp = match sent {
            Ok(Ok(resp)) => resp,
            Ok(Err(unsent @ (TdError::Late | TdError::Left))) => {
                self.idle.put(conn);
                return Err(unsent);
            }
            Ok(Err(e)) => return Err(e),
            Err(_) => return Err(format!("{what}: timed out").into()),
        };
        let status = resp.status();
        if !status.is_success() {
            let retry_after = retry_after_secs(resp.headers());
            let read =
                axum::body::to_bytes(axum::body::Body::new(resp.into_body()), MAX_BODY_BYTES);
            let bytes = tokio::time::timeout_at(deadline, read)
                .await
                .map_err(|_| format!("{what}: timed out"))?
                .map_err(|e| format!("{what}: {e}"))?;
            self.idle.put(conn);
            return Ok(ChatStream::Status(TdAnswer {
                status,
                body: json_or_error(&bytes),
                retry_after,
            }));
        }
        let event_stream = resp
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("text/event-stream"));
        Ok(ChatStream::Open {
            event_stream,
            body: TdStream {
                body: Box::pin(resp.into_body()),
                conn,
                pool: self.idle.clone(),
                read: 0,
                since,
            },
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// What one request to [`flaky`] gets.
    #[derive(Clone, Copy, Debug)]
    enum Answer {
        /// The connection closed once the request is read: a transport error.
        Drop,
        Status(u16),
        /// 200, the body `crl`.
        Crl,
        /// 200 with an issuer chain: what [`fetch_pcs`] reads.
        Collateral,
        /// 200 without the issuer chain: a document that does not parse.
        NoChain,
    }

    /// A loopback URL whose first `n` requests get `first`, the others
    /// `then`; and the count of requests it read.
    async fn flaky(
        n: usize,
        first: Answer,
        then: Answer,
    ) -> (String, Arc<std::sync::atomic::AtomicUsize>) {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/crl", listener.local_addr().unwrap());
        let hits = Arc::new(AtomicUsize::new(0));
        let count = hits.clone();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let mut head = Vec::new();
                let mut buf = [0u8; 1024];
                while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                    match sock.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(k) => head.extend_from_slice(&buf[..k]),
                    }
                }
                let answer = if count.fetch_add(1, SeqCst) < n {
                    first
                } else {
                    then
                };
                let ok = |extra: &str, body: &str| {
                    format!(
                        "HTTP/1.1 200 OK\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                };
                let reply = match answer {
                    Answer::Drop => continue,
                    Answer::Status(s) => {
                        format!("HTTP/1.1 {s} X\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    }
                    Answer::Crl => ok("", "crl"),
                    Answer::Collateral => ok("TCB-Info-Issuer-Chain: chain\r\n", "{}"),
                    Answer::NoChain => ok("", "{}"),
                };
                let _ = sock.write_all(reply.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });
        (url, hits)
    }

    fn requests(hits: &std::sync::atomic::AtomicUsize) -> usize {
        hits.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// A GET to Intel is tried again after a transport error, at most twice,
    /// 1 s then 2 s later; the third failure is one error that names its
    /// cause and the attempts. On 2026-11-06 one transport error to Intel's
    /// root CA CRL refused a paid VM with 76; the server answered 2 min later.
    #[tokio::test]
    async fn a_pcs_get_is_retried_twice_after_a_transport_error() {
        let http = reqwest::Client::new();
        for (fails, waited) in [(1, 1), (2, 3)] {
            let (url, hits) = flaky(fails, Answer::Drop, Answer::Crl).await;
            let t = std::time::Instant::now();
            let got = fetch_pcs_der(&http, &url).await;
            assert_eq!(got.as_deref(), Ok(&b"crl"[..]), "{fails} failure(s)");
            assert_eq!(requests(&hits), fails + 1);
            assert!(
                t.elapsed() >= std::time::Duration::from_secs(waited),
                "{fails} failure(s) in {:?}",
                t.elapsed()
            );
        }
        let (url, hits) = flaky(3, Answer::Drop, Answer::Crl).await;
        let e = fetch_pcs_der(&http, &url).await.unwrap_err();
        assert_eq!(requests(&hits), 3, "{e}");
        assert!(e.ends_with("(3 attempts)"), "{e}");
        // The cause, not reqwest's summary alone, and the URL once.
        assert!(
            e.starts_with(&format!("GET {url}: error sending request: ")),
            "{e}"
        );
        assert_eq!(e.matches(url.as_str()).count(), 1, "{e}");
    }

    /// A 5xx or a 429 is tried again; a 4xx, or a document that does not
    /// parse, is not: another try would get the same answer.
    #[tokio::test]
    async fn a_5xx_or_429_is_retried_a_4xx_or_a_bad_document_is_not() {
        let http = reqwest::Client::new();
        for status in [500, 503, 429] {
            let (url, hits) = flaky(1, Answer::Status(status), Answer::Collateral).await;
            let got = fetch_pcs(&http, &url).await;
            assert!(got.is_ok(), "{status}: {:?}", got.err());
            assert_eq!(requests(&hits), 2, "{status}");
        }
        let (url, hits) = flaky(3, Answer::Status(503), Answer::Crl).await;
        let e = fetch_pcs_der(&http, &url).await.unwrap_err();
        assert_eq!(requests(&hits), 3, "{e}");
        assert!(e.contains("503") && e.ends_with("(3 attempts)"), "{e}");
        for status in [400, 401, 403, 404] {
            let (url, hits) = flaky(1, Answer::Status(status), Answer::Crl).await;
            let e = fetch_pcs_der(&http, &url).await.unwrap_err();
            assert_eq!(requests(&hits), 1, "{status}: {e}");
            assert!(!e.contains("attempts"), "{e}");
        }
        let (url, hits) = flaky(1, Answer::NoChain, Answer::Collateral).await;
        let e = fetch_pcs(&http, &url).await.err().unwrap();
        assert_eq!(requests(&hits), 1, "{e}");
        assert!(e.contains("issuer-chain"), "{e}");
    }

    /// Every verdict says that a stream's text comes before its receipt (D1).
    #[test]
    fn the_limitations_say_a_streamed_text_precedes_its_receipt() {
        let line = LIMITATIONS
            .iter()
            .find(|l| l.contains("passed on before its receipt is verified"))
            .expect("a limitation on streamed text");
        assert!(line.contains("receipt_verified") && line.contains("unverified"));
    }

    #[test]
    fn http_dates_round_trip_and_match_the_rfc_example() {
        assert_eq!(
            parse_http_date("Sun, 06 Nov 1994 08:49:37 GMT"),
            Some(784_111_777)
        );
        assert_eq!(http_date(784_111_777), "Sun, 06 Nov 1994 08:49:37 GMT");
        for t in [0u64, 951_782_400, 1_789_000_000, 4_102_444_800] {
            assert_eq!(parse_http_date(&http_date(t)), Some(t), "{t}");
        }
        assert_eq!(http_date(0), "Thu, 01 Jan 1970 00:00:00 GMT");
        assert_eq!(file_stamp(1_760_303_100), "2025-10-12T21-05Z");
        assert_eq!(parse_http_date("Sun, 06 Nov 1994 08:49:37 PST"), None);
        assert_eq!(parse_http_date("garbage"), None);
    }

    /// A `Date` header is written by the server that answered: a year past
    /// what the arithmetic holds overflowed it (a panic where overflow is
    /// checked, another date where it is not), and a signed field was read
    /// as a time of day.
    #[test]
    fn an_http_date_with_a_year_or_a_time_no_clock_shows_is_refused() {
        for date in [
            "Thu, 22 Oct 9223372036854775807 07:35:40 GMT",
            "Thu, 22 Oct 106751991167301 07:35:40 GMT",
            "Thu, 22 Oct 10000 07:35:40 GMT",
            "Thu, 22 Oct -2026 07:35:40 GMT",
            "Thu, 22 Oct +2026 07:35:40 GMT",
            "Thu, +22 Oct 2026 07:35:40 GMT",
            "Thu, 22 Oct 2026 -7:35:40 GMT",
            "Thu, 22 Oct 2026 07:-5:40 GMT",
            "Thu, 22 Oct 2026 07:35:-9 GMT",
            "Thu, 22 Oct 2026 +7:35:40 GMT",
        ] {
            assert_eq!(parse_http_date(date), None, "{date}");
        }
        assert_eq!(
            parse_http_date("Thu, 22 Oct 2026 07:35:40 GMT"),
            Some(1_792_654_540)
        );
        assert_eq!(
            parse_http_date("Fri, 31 Dec 9999 23:59:59 GMT"),
            Some(253_402_300_799)
        );
    }

    /// The wait after the TD's quote limits refused a new connection: what
    /// the refusal's `Retry-After` says, a second when it says nothing, and
    /// never less than 100 ms, which a `Retry-After: 0` would make a loop
    /// of handshakes against a TD that refuses.
    #[test]
    fn a_quote_refusal_is_waited_as_long_as_it_says_and_never_in_a_loop() {
        let secs = std::time::Duration::from_secs;
        assert_eq!(quote_wait(Some(2)), secs(2));
        assert_eq!(quote_wait(Some(120)), secs(120));
        assert_eq!(quote_wait(None), secs(1));
        assert_eq!(quote_wait(Some(0)), std::time::Duration::from_millis(100));
    }

    #[test]
    fn retry_after_is_read_as_delay_seconds_only() {
        let of = |v: &str| {
            let mut h = axum::http::HeaderMap::new();
            h.insert(axum::http::header::RETRY_AFTER, v.parse().unwrap());
            retry_after_secs(&h)
        };
        assert_eq!(of("5"), Some(5));
        assert_eq!(of("0"), Some(0));
        assert_eq!(of("120"), Some(120));
        assert_eq!(of("121"), Some(120));
        assert_eq!(of("999999999"), Some(120));
        for bad in [
            "",
            "+5",
            "-1",
            "5.0",
            " 5",
            "1e3",
            "1234567890",
            "Sun, 06 Nov 1994 08:49:37 GMT",
        ] {
            assert_eq!(of(bad), None, "{bad:?}");
        }
        assert_eq!(retry_after_secs(&axum::http::HeaderMap::new()), None);
    }

    #[test]
    fn percent_decoding_is_strict() {
        assert_eq!(percent_decode("a%20b+c").as_deref(), Some("a b c"));
        assert_eq!(percent_decode("a%2"), None);
        assert_eq!(percent_decode("%zz"), None);
    }

    #[test]
    fn production_anchors_are_the_pinned_constants() {
        let a = Anchors::production();
        assert!(a
            .pcs_base_url
            .starts_with("https://api.trustedservices.intel.com"));
        assert!(a
            .gce_bucket_base_url
            .starts_with("https://storage.googleapis.com/"));
        assert_eq!(a.gce_root_der, crate::gce_endorsement::ROOT_1_DER);
        assert_eq!(a.gce_root_spki_sha256_hex().unwrap().len(), 64);
        assert_eq!(a.tcb_policy, crate::tcb::TcbPolicy::production());
        assert_eq!(a.root_crl_url, crate::tcb::INTEL_SGX_ROOT_CA_CRL_URL);
        assert_eq!(
            crate::attest_v2::TdAnchors::production().root_crl_url,
            crate::tcb::INTEL_SGX_ROOT_CA_CRL_URL
        );
        assert_eq!(
            crate::attest_v2::TdAnchors::production().tcb_policy,
            crate::tcb::TcbPolicy::production()
        );
    }

    // ── AMD SEV-SNP ─────────────────────────────────────────────────────

    use crate::snp::tests::{genoa_evidence, test_anchors, NOW as SNP_NOW, TEST_GENOA_CRL};

    fn snp_binding() -> BindingV2 {
        BindingV2 {
            session_nonce: [0x01; 32],
            session_pubkey: [0x02; 32],
            tls_spki_sha256: [0x03; 32],
            config_sha256: [0x04; 32],
        }
    }

    /// The TEST reference: Genoa or Turin, 0x4D… among its two predicted
    /// launch digests, the TEST guest's TCB as its floor, SMT forbidden.
    fn snp_ref() -> crate::snp_reference::SnpReference {
        crate::snp_reference::tests::reference()
    }

    /// A Genoa report bound to `report_data`, launch digest 0x4D…
    fn bound(report_data: [u8; 64]) -> Vec<u8> {
        genoa_evidence(|s| s.report_data = report_data)
    }

    fn check_with(
        payload: &[u8],
        reference: &crate::snp_reference::SnpReference,
        anchors: &crate::snp::SnpAnchors,
    ) -> Result<crate::snp::VerifiedSnp, Refusal> {
        verify_snp_evidence(
            payload,
            TEST_GENOA_CRL,
            &snp_binding(),
            reference,
            anchors,
            crate::tcb::TcbMode::Strict,
            SNP_NOW,
        )
        .map(|(v, _)| v)
    }

    fn check(payload: &[u8]) -> Result<crate::snp::VerifiedSnp, Refusal> {
        check_with(payload, &snp_ref(), &test_anchors())
    }

    #[test]
    fn an_snp_report_bound_to_this_session_with_a_predicted_launch_digest_verifies() {
        let v = check(&bound(snp_binding().snp_report_data())).expect("verifies");
        assert_eq!(v.product, crate::snp::SnpProduct::Genoa);
        let (_, launch) = verify_snp_evidence(
            &bound(snp_binding().snp_report_data()),
            TEST_GENOA_CRL,
            &snp_binding(),
            &snp_ref(),
            &test_anchors(),
            crate::tcb::TcbMode::Strict,
            SNP_NOW,
        )
        .unwrap();
        assert!(launch.iter().any(|l| l.contains("predicts")), "{launch:?}");
    }

    /// Required refusal: REPORT_DATA not bound to this session. The same
    /// binding as TDX: another session, TLS key or config is another value.
    #[test]
    fn an_snp_report_of_another_session_tls_key_or_config_is_refused() {
        for i in 0..4 {
            let mut other = snp_binding();
            match i {
                0 => other.session_nonce[0] ^= 1,
                1 => other.session_pubkey[0] ^= 1,
                2 => other.tls_spki_sha256[0] ^= 1,
                _ => other.config_sha256[0] ^= 1,
            }
            let e = check(&bound(other.snp_report_data())).unwrap_err();
            assert_eq!(e.code, 88, "field {i}: {e}");
            assert!(e.reason.contains("REPORT_DATA"), "{e}");
        }
    }

    /// Required refusal: a launch digest the reference does not predict is
    /// genuine hardware running another image.
    #[test]
    fn an_snp_report_whose_launch_digest_is_not_predicted_is_refused() {
        let p = genoa_evidence(|s| {
            s.report_data = snp_binding().snp_report_data();
            s.measurement = [0x4E; 48];
        });
        let e = check(&p).unwrap_err();
        assert_eq!(e.code, 65, "{e}");
        assert!(e.reason.contains("not this image"), "{e}");
    }

    /// Required refusal: DEBUG, whatever the reference allows (no field of
    /// it can allow DEBUG; SMT allowed and Milan listed change nothing).
    #[test]
    fn a_debug_guest_is_refused_whatever_the_reference_says() {
        let p = genoa_evidence(|s| {
            s.report_data = snp_binding().snp_report_data();
            s.policy |= x0ne_confidential::snp_report::POLICY_DEBUG;
        });
        let mut lenient = snp_ref();
        lenient.guest_policy.smt = crate::snp::SnpSmt::Allowed;
        lenient.products.push("Milan".into());
        for r in [snp_ref(), lenient] {
            let e = check_with(&p, &r, &test_anchors()).unwrap_err();
            assert_eq!(e.code, 65);
            assert!(e.reason.contains("DEBUG"), "{e}");
        }
    }

    /// Required refusal: a TCB under the reference's written floor.
    #[test]
    fn a_tcb_under_the_written_floor_is_refused() {
        let p = bound(snp_binding().snp_report_data());
        for edit in [
            (|r: &mut crate::snp_reference::SnpReference| r.tcb_minimum.snp = 0x1C)
                as fn(&mut crate::snp_reference::SnpReference),
            |r| r.tcb_minimum.microcode = 0x59,
            |r| r.tcb_minimum.boot_loader = 0x0B,
            |r| r.tcb_minimum.tee = 1,
        ] {
            let mut r = snp_ref();
            edit(&mut r);
            let e = check_with(&p, &r, &test_anchors()).unwrap_err();
            assert_eq!(e.code, 65, "{e}");
            assert!(e.reason.contains("TCB"), "{e}");
        }
    }

    /// Required refusal: a chain to another root than the pinned one. The
    /// TEST chain under the production anchors (AMD's pinned ARKs).
    #[test]
    fn a_report_chained_to_another_root_is_refused() {
        let p = bound(snp_binding().snp_report_data());
        let e = check_with(&p, &snp_ref(), &crate::snp::SnpAnchors::production()).unwrap_err();
        assert_eq!(e.code, 65, "{e}");
        assert!(e.reason.contains("SEV-SNP report"), "{e}");
    }

    fn session_check() -> SnpSessionCheck {
        SnpSessionCheck::new(
            &bound(snp_binding().snp_report_data()),
            TEST_GENOA_CRL,
            snp_binding(),
            &snp_ref(),
            &test_anchors(),
            crate::tcb::TcbMode::Strict,
            None,
            Arc::new(|| SNP_NOW),
        )
        .expect("the document's report verifies")
    }

    fn v3(exporter: [u8; 32]) -> [u8; 64] {
        crate::binding::BindingV3::of(&snp_binding(), exporter).snp_report_data()
    }

    fn snp_session(payload: &[u8]) -> crate::attest_v2::SessionDoc {
        crate::attest_v2::SessionDoc {
            schema: crate::attest_v2::SESSION_SCHEMA.into(),
            quote_b64: String::new(),
            snp: Some(crate::attest_v2::SnpDoc {
                evidence_b64: crate::attest_v2::b64(payload),
            }),
            gpu: None,
        }
    }

    /// SECURITY: each connection's report binds its own TLS exporter; a
    /// party relaying the session runs two handshakes, two exporters.
    #[test]
    fn a_session_report_binds_this_connections_exporter_and_nothing_else() {
        let c = session_check();
        c.verify(&snp_session(&bound(v3([0x33; 32]))), &[0x33; 32])
            .expect("same guest, this connection");
        let e = c
            .verify(&snp_session(&bound(v3([0x34; 32]))), &[0x33; 32])
            .unwrap_err();
        assert_eq!(e.code, 88, "{e}");
        // The document's v2 report replayed on a connection.
        let e = c
            .verify(
                &snp_session(&bound(snp_binding().snp_report_data())),
                &[0x33; 32],
            )
            .unwrap_err();
        assert_eq!(e.code, 88, "{e}");
    }

    /// No fallback: a TDX quote in an SEV-SNP session, no SNP evidence, or
    /// another schema is refused before anything is parsed.
    #[test]
    fn a_session_attestation_that_is_not_snp_is_refused() {
        let c = session_check();
        let good = snp_session(&bound(v3([0x33; 32])));
        let mut tdx = good.clone();
        tdx.quote_b64 = "AAAA".into();
        let e = c.verify(&tdx, &[0x33; 32]).unwrap_err();
        assert_eq!(e.code, 88, "{e}");
        assert!(e.reason.contains("no fallback"), "{e}");
        let mut none = good.clone();
        none.snp = None;
        let e = c.verify(&none, &[0x33; 32]).unwrap_err();
        assert_eq!(e.code, 88, "{e}");
        let mut schema = good.clone();
        schema.schema = "x0ne-infer/session-attestation/v3".into();
        assert_eq!(c.verify(&schema, &[0x33; 32]).unwrap_err().code, 88);
        let mut garbled = good;
        garbled.snp = Some(crate::attest_v2::SnpDoc {
            evidence_b64: "not base64!".into(),
        });
        assert_eq!(c.verify(&garbled, &[0x33; 32]).unwrap_err().code, 65);
    }

    /// Azure's paravisor stays out: a genuine Azure report (AMD's chain,
    /// AMD's CRL of 2026-10-27) through the client path is refused under
    /// any written reference, by SMT, then by the bulletins' minimum (the
    /// floor only raises it), and its REPORT_DATA binds no session of ours.
    #[test]
    fn a_genuine_azure_paravisor_report_is_refused_by_the_client() {
        use crate::snp::tests::{AMD_GENOA_CRL, AZURE_GENOA_REPORT, AZURE_GENOA_VCEK, NOW_REAL};
        let p = crate::snp::evidence_payload(AZURE_GENOA_REPORT, AZURE_GENOA_VCEK);
        let run = |r: &crate::snp_reference::SnpReference| {
            verify_snp_evidence(
                &p,
                AMD_GENOA_CRL,
                &snp_binding(),
                r,
                &crate::snp::SnpAnchors::production(),
                crate::tcb::TcbMode::Strict,
                NOW_REAL,
            )
            .map(|_| ())
            .unwrap_err()
        };
        let e = run(&snp_ref());
        assert_eq!(e.code, 65);
        assert!(e.reason.contains("SMT"), "{e}");
        let mut lenient = snp_ref();
        lenient.guest_policy.smt = crate::snp::SnpSmt::Allowed;
        lenient.tcb_minimum = crate::snp_reference::TcbMinimum {
            boot_loader: 0,
            tee: 0,
            snp: 0,
            microcode: 0,
            fmc: 0,
        };
        let e = run(&lenient);
        assert_eq!(e.code, 65);
        assert!(e.reason.contains("TCB"), "{e}");
        let (report, _) = crate::snp::split_evidence(&p).unwrap();
        let parsed = x0ne_confidential::snp_report::parse(report).unwrap();
        assert!(!snp_binding().matches(&parsed.report_data));
    }

    /// The model key is not released to an SEV-SNP guest.
    #[test]
    fn an_snp_session_releases_no_model_key() {
        let c = SessionCheck(SessionKind::Snp(session_check()));
        let doc = crate::model_key::RecipientDoc {
            schema: crate::model_key::RECIPIENT_SCHEMA.into(),
            suite: crate::hpke::SUITE.into(),
            release_nonce_hex: hex(&[7; 32]),
            kem_pk_hex: hex(&[8; 32]),
            quote_b64: String::new(),
        };
        let e = c.verify_recipient(&doc, &[7; 32]).unwrap_err();
        assert_eq!(e.code, 88, "{e}");
        assert!(e.reason.contains("TDX guests only"), "{e}");
    }

    /// Another guest (another launch digest, another report ID) or another
    /// chip, even genuine and bound to this connection, is not the document's.
    #[test]
    fn a_session_report_from_another_guest_or_chip_is_refused() {
        let c = session_check();
        for edit in [
            (|s: &mut crate::snp::tests::Spec| s.measurement = [0x4C; 48])
                as fn(&mut crate::snp::tests::Spec),
            |s| s.report_id = [0x1E; 32],
            |s| s.host_data = [0x01; 32],
        ] {
            let p = genoa_evidence(|s| {
                edit(s);
                s.report_data = v3([0x33; 32]);
            });
            let e = c.verify(&snp_session(&p), &[0x33; 32]).unwrap_err();
            assert_eq!(e.code, 88, "{e}");
        }
        // Another TCB of the same chip: another VCEK.
        let mut spec = crate::snp::tests::Spec::genoa();
        spec.report_data = v3([0x33; 32]);
        for t in [
            &mut spec.reported_tcb,
            &mut spec.current_tcb,
            &mut spec.committed_tcb,
            &mut spec.launch_tcb,
        ] {
            *t = crate::snp::tests::GENOA_TCB_OLD;
        }
        let p = crate::snp::evidence_payload(
            &crate::snp::tests::sign(spec.bytes(), crate::snp::tests::OLD),
            crate::snp::tests::VCEK_OLD,
        );
        let e = c.verify(&snp_session(&p), &[0x33; 32]).unwrap_err();
        // Refused by the written floor before the comparison: still refused.
        assert!(matches!(e.code, 65 | 88), "{e}");
    }

    /// A client with one connection in its pool, over an in-memory pipe of
    /// `pipe` bytes: the TD's end of the pipe, and what lets the
    /// connection's HTTP driver run, held back until then so that the
    /// connection is not ready.
    async fn piped(
        pipe: usize,
    ) -> (
        TdClient,
        tokio::io::DuplexStream,
        tokio::sync::oneshot::Sender<()>,
    ) {
        let identity = TlsIdentity::generate("relay").unwrap();
        let client = TdClient::new(&identity, "td.invalid:443", [7; 32]).unwrap();
        let (ours, theirs) = tokio::io::duplex(pipe);
        let (send, driver) =
            hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(ours))
                .await
                .unwrap();
        let (go, held) = tokio::sync::oneshot::channel::<()>();
        client
            .idle
            .put(Conn::driven(send, [0; 32], &client.stop, async move {
                let _ = held.await;
                let _ = driver.await;
            }));
        (client, theirs, go)
    }

    /// A request handed to its connection goes out whole when its caller
    /// leaves during the write. Over an in-memory pipe of 16 KiB, a chat
    /// request of 1 MiB: once the TD's end has read its first bytes the
    /// caller leaves, and the TD's end still reads the whole request, head
    /// and body.
    #[tokio::test]
    async fn a_request_handed_over_goes_out_whole_when_its_caller_leaves() {
        use std::time::Duration;
        use tokio::io::AsyncReadExt as _;
        use tokio::time::{timeout, Instant};
        let (client, mut theirs, go) = piped(16 * 1024).await;
        go.send(()).unwrap();
        let text = "a".repeat(1 << 20);
        let body = serde_json::json!({ "messages": [{ "role": "user", "content": text }] });
        let len = serde_json::to_vec(&body).unwrap().len();
        let caller = crate::server::Caller::default();
        let far = Instant::now() + Duration::from_secs(60);
        let sending = {
            let caller = caller.clone();
            tokio::spawn(async move {
                let by = HandOver::before(far).asked_by(Some(&caller));
                client.chat(&body, Some(by)).await
            })
        };
        let mut seen = vec![0u8; 4096];
        let mut got = timeout(Duration::from_secs(5), theirs.read(&mut seen))
            .await
            .expect("the first bytes")
            .unwrap();
        seen.truncate(got);
        assert!(got > 0 && got < len, "{got} of {len} bytes at first");
        caller.leaves();
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        let head_end = loop {
            if let Some(at) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                break at + 4;
            }
            let mut more = [0u8; 4096];
            let n = theirs.read(&mut more).await.unwrap();
            assert!(n > 0, "the pipe closed in the head");
            seen.extend_from_slice(&more[..n]);
        };
        got = seen.len();
        let mut more = vec![0u8; 64 * 1024];
        while got < head_end + len {
            let n = timeout(Duration::from_secs(5), theirs.read(&mut more))
                .await
                .expect("the rest of the request")
                .unwrap();
            assert!(n > 0, "cut at {got} of {} bytes", head_end + len);
            got += n;
        }
        assert_eq!(got, head_end + len);
        assert!(!sending.is_finished(), "it waits for the TD's answer");
        sending.abort();
    }

    // ── The session's stop, and the order of the requests that wait ─────────

    /// The exporter of every connection a scripted TD is given.
    const EXPORTER: [u8; 32] = [0x33; 32];
    /// Longer than any wait of these tests: on the paused clock, reached
    /// only by a request that nothing answers.
    const LONG: std::time::Duration = std::time::Duration::from_secs(600);

    /// How a scripted TD answers the session quote of one connection.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Quote {
        /// Evidence bound to the connection's exporter: the check passes.
        Honest,
        /// Evidence bound to another connection's exporter, as a quote
        /// replayed onto this one: the check refuses it (88) and the
        /// session stops.
        Replayed,
        /// The TD's quote limits: 429 with this `Retry-After`.
        Limited(u32),
        /// 500: a quote that failed in the TD.
        Broken,
    }

    /// One connection of a scripted TD: how it answers the session quote,
    /// and what lets that answer and each chat answer go, one permit each.
    #[derive(Clone)]
    struct FarLine {
        quote: Quote,
        quotes: Arc<tokio::sync::Semaphore>,
        answers: Arc<tokio::sync::Semaphore>,
        /// Told, the TD closes its end of the connection.
        gone: Arc<tokio::sync::Notify>,
    }

    /// The TD's end of connections over in-memory pipes, scripted: an HTTP
    /// server on each that notes every request it reads and holds each
    /// answer until the test lets it go.
    #[derive(Clone)]
    pub(crate) struct Far(Arc<FarState>);

    /// What the line did with a connection given back at the instant the
    /// TD's quote limits had refused the connection a request opened
    /// ([`Far::gives_back_at_refusals`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct AtARefusal {
        /// The place of the request whose opening was refused.
        pub(crate) opener: u64,
        /// The oldest place among the requests without a connection as it
        /// was given back, the opener's counted.
        pub(crate) oldest: u64,
        /// The place the connection was handed to; none: it is free.
        pub(crate) handed: Option<u64>,
        /// The requests that waited behind the opener then.
        pub(crate) behind: usize,
    }

    struct FarState {
        /// Each request read, in the order they came: its connection and
        /// what it asked, `quote` for a session quote, else the chat's text
        /// or the sealed bytes.
        seen: std::sync::Mutex<Vec<(usize, String)>>,
        /// The connections whose pipe the client closed.
        closed: std::sync::Mutex<Vec<usize>>,
        lines: std::sync::Mutex<Vec<FarLine>>,
        /// The next chat answers, whatever their connection: a status and
        /// a body; `200 {"ok":true}` once none is left ([`Far::says`]).
        said: std::sync::Mutex<std::collections::VecDeque<(u16, String)>>,
        /// How long after it is let go each session quote is answered
        /// ([`Far::answers_quotes_after`]).
        quotes_after: std::sync::Mutex<std::time::Duration>,
        /// Every session quote answered from now on is a replayed one,
        /// whatever its connection was to answer ([`Far::replays_quotes`]).
        replays: std::sync::atomic::AtomicBool,
        /// The next quote replayed is answered with the honest document,
        /// logged as replayed ([`Far::slips_one_replay`]).
        slips: std::sync::atomic::AtomicBool,
        /// Every session quote document answered, in order: its connection,
        /// and whether it was a replayed one ([`Far::served`]).
        served: std::sync::Mutex<Vec<(usize, bool)>>,
        /// Once a replayed quote is answered, no other is until this says
        /// the session stopped ([`Far::holds_quotes_after_a_replay`]).
        until_the_stop: std::sync::Mutex<Option<Arc<dyn Fn() -> bool + Send + Sync>>>,
    }

    /// The session documents a scripted TD answers: the one bound to
    /// [`EXPORTER`], and one bound to another connection's.
    fn session_docs() -> &'static (String, String) {
        static DOCS: std::sync::OnceLock<(String, String)> = std::sync::OnceLock::new();
        DOCS.get_or_init(|| {
            let doc = |exporter| serde_json::to_string(&snp_session(&bound(v3(exporter)))).unwrap();
            (doc(EXPORTER), doc([0x34; 32]))
        })
    }

    /// A chat body whose text is `what`.
    fn chat(what: &str) -> serde_json::Value {
        serde_json::json!({ "messages": [{ "role": "user", "content": what }] })
    }

    /// Every task run until none can go on: on the paused clock a sleep
    /// ends only once the runtime has nothing else to do.
    async fn settle() {
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }

    /// A connection of `client` over `ours`, its HTTP driver held back
    /// until `held` resolves when given: not ready before.
    async fn conn_on(
        client: &TdClient,
        ours: tokio::io::DuplexStream,
        held: Option<tokio::sync::oneshot::Receiver<()>>,
    ) -> Conn {
        let (send, driver) =
            hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(ours))
                .await
                .unwrap();
        Conn::driven(send, EXPORTER, &client.stop, async move {
            if let Some(held) = held {
                let _ = held.await;
            }
            let _ = driver.await;
        })
    }

    impl Far {
        pub(crate) fn new() -> Self {
            Self(Arc::new(FarState {
                seen: std::sync::Mutex::default(),
                closed: std::sync::Mutex::default(),
                lines: std::sync::Mutex::default(),
                said: std::sync::Mutex::default(),
                quotes_after: std::sync::Mutex::default(),
                replays: std::sync::atomic::AtomicBool::new(false),
                slips: std::sync::atomic::AtomicBool::new(false),
                served: std::sync::Mutex::default(),
                until_the_stop: std::sync::Mutex::new(None),
            }))
        }

        /// A client whose session is established on an SEV-SNP check, and
        /// whose new connections are the ones [`Self::dial`] gives: with
        /// none, the TD is not reached.
        pub(crate) fn client(&self, identity: &TlsIdentity) -> TdClient {
            let client = TdClient::new(identity, "td.invalid:443", [7; 32]).unwrap();
            assert!(client
                .check
                .set(SessionCheck(SessionKind::Snp(session_check())))
                .is_ok());
            *client.dialed.lock().unwrap() = Some(std::collections::VecDeque::new());
            client
        }

        /// A new connection served by this TD, which answers its session
        /// quote as `quote` says: the client's end, its number, and what
        /// holds its HTTP driver back when `held`.
        async fn pipe_as(
            &self,
            client: &TdClient,
            quote: Quote,
            held: bool,
        ) -> (Conn, usize, Option<tokio::sync::oneshot::Sender<()>>) {
            let (ours, theirs) = tokio::io::duplex(64 * 1024);
            let id = {
                let mut lines = self.0.lines.lock().unwrap();
                lines.push(FarLine {
                    quote,
                    quotes: Arc::new(tokio::sync::Semaphore::new(0)),
                    answers: Arc::new(tokio::sync::Semaphore::new(0)),
                    gone: Arc::new(tokio::sync::Notify::new()),
                });
                lines.len() - 1
            };
            let gone = self.line(id).gone;
            let far = self.clone();
            let service = hyper::service::service_fn(
                move |req: axum::http::Request<hyper::body::Incoming>| {
                    let far = far.clone();
                    async move { Ok::<_, std::convert::Infallible>(far.answered(id, req).await) }
                },
            );
            let far = self.clone();
            tokio::spawn(async move {
                let serving = hyper::server::conn::http1::Builder::new()
                    .serve_connection(hyper_util::rt::TokioIo::new(theirs), service);
                tokio::select! {
                    _ = serving => far.0.closed.lock().unwrap().push(id),
                    () = gone.notified() => {}
                }
            });
            let (go, wait) = if held {
                let (go, wait) = tokio::sync::oneshot::channel();
                (Some(go), Some(wait))
            } else {
                (None, None)
            };
            (conn_on(client, ours, wait).await, id, go)
        }

        /// [`Self::pipe_as`], the connection ready at once.
        async fn pipe(&self, client: &TdClient, quote: Quote) -> (Conn, usize) {
            let (conn, id, _) = self.pipe_as(client, quote, false).await;
            (conn, id)
        }

        /// The next connection `client` opens is a new one of this TD,
        /// which answers its session quote as `quote` says: its number.
        pub(crate) async fn dial(&self, client: &TdClient, quote: Quote) -> usize {
            let (conn, id) = self.pipe(client, quote).await;
            let mut dialed = client.dialed.lock().unwrap();
            dialed.as_mut().expect("a scripted client").push_back(conn);
            id
        }

        /// A checked connection of this TD, free in `client`'s pool, its
        /// HTTP driver held back until what is returned is sent or dropped:
        /// the request that takes it has a connection that is not ready.
        /// Its number.
        pub(crate) async fn gives_held(
            &self,
            client: &TdClient,
        ) -> (usize, tokio::sync::oneshot::Sender<()>) {
            let (conn, id, go) = self.pipe_as(client, Quote::Honest, true).await;
            client.idle.put(conn);
            (id, go.expect("a held driver"))
        }

        /// From now on, at each instant the TD's quote limits have refused
        /// the connection a request of `client` opened (a request that
        /// waits such refusals out), a checked connection of this TD is
        /// given back to the pool, as from another thread, `spares` times
        /// at most; what the line did with each is noted in what is
        /// returned.
        pub(crate) async fn gives_back_at_refusals(
            &self,
            client: &TdClient,
            spares: usize,
        ) -> Arc<std::sync::Mutex<Vec<AtARefusal>>> {
            let mut spare = Vec::new();
            for _ in 0..spares {
                spare.push(self.pipe(client, Quote::Honest).await.0);
            }
            let noted = Arc::new(std::sync::Mutex::new(Vec::new()));
            let (pool, notes) = (client.idle.clone(), noted.clone());
            *client.at_the_refusal.lock().unwrap() = Some(Box::new(move |came| {
                let (Some(opener), Some(conn)) = (came, spare.pop()) else {
                    return;
                };
                let (waited, had) = (pool.waiting_places(), pool.handed_places());
                pool.put(conn);
                let handed = pool.handed_places().into_iter().find(|c| !had.contains(c));
                notes.lock().unwrap().push(AtARefusal {
                    opener,
                    oldest: waited
                        .iter()
                        .copied()
                        .chain([opener])
                        .min()
                        .unwrap_or(opener),
                    handed,
                    behind: waited.iter().filter(|c| **c > opener).count(),
                });
            }));
            noted
        }

        fn line(&self, id: usize) -> FarLine {
            self.0.lines.lock().unwrap()[id].clone()
        }

        /// Lets one session quote of connection `id` be answered.
        pub(crate) fn quote(&self, id: usize) {
            self.line(id).quotes.add_permits(1);
        }

        /// Lets one chat of connection `id` be answered.
        pub(crate) fn answer(&self, id: usize) {
            self.line(id).answers.add_permits(1);
        }

        /// From now on each session quote is answered `late` after it is
        /// let go: a host on which an exchange with the TD takes longer
        /// than a caller's short wait.
        fn answers_quotes_after(&self, late: std::time::Duration) {
            *self.0.quotes_after.lock().unwrap() = late;
        }

        /// From now on every session quote this TD answers is one replayed
        /// from another connection ([`Quote::Replayed`]), on every
        /// connection, opened already or to come: the first quote the
        /// client reads is refused, whoever asked it.
        fn replays_quotes(&self) {
            self.0
                .replays
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }

        /// From now on the first quote this TD replays is answered with the
        /// honest document all the same, and logged as replayed
        /// ([`Self::served`]): what a client that took a replayed quote does
        /// next, the client does, and the log tells which connection it was.
        fn slips_one_replay(&self) {
            self.0
                .slips
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }

        /// From now on, once this TD has answered a replayed quote, it
        /// answers no other quote, so lets no other opening end, until
        /// `stopped` says the session stopped: a client that goes on after
        /// the first replayed quote it read, the session not stopped, hangs
        /// there and is found.
        fn holds_quotes_after_a_replay(&self, stopped: impl Fn() -> bool + Send + Sync + 'static) {
            *self.0.until_the_stop.lock().unwrap() = Some(Arc::new(stopped));
        }

        /// Every session quote document this TD answered, in order: the
        /// connection, and whether the document was a replayed one.
        pub(crate) fn served(&self) -> Vec<(usize, bool)> {
            self.0.served.lock().unwrap().clone()
        }

        /// The TD closes its end of connection `id`.
        fn hangs_up(&self, id: usize) {
            self.line(id).gone.notify_one();
        }

        /// Every request this TD read, in the order they came.
        pub(crate) fn seen(&self) -> Vec<(usize, String)> {
            self.0.seen.lock().unwrap().clone()
        }

        /// What the chats this TD read asked, in the order they came.
        pub(crate) fn asked(&self) -> Vec<String> {
            let seen = self.seen();
            let chats = seen.into_iter().filter(|(_, what)| what != "quote");
            chats.map(|(_, what)| what).collect()
        }

        /// The connections whose pipe the client closed.
        pub(crate) fn closed(&self) -> Vec<usize> {
            self.0.closed.lock().unwrap().clone()
        }

        /// The next chat answer this TD lets go, whatever its connection,
        /// is `status` and `body`.
        pub(crate) fn says(&self, status: u16, body: &str) {
            self.0.said.lock().unwrap().push_back((status, body.into()));
        }

        /// Lets every answer of every connection go, held or to come.
        pub(crate) fn answers_all(&self) {
            for line in self.0.lines.lock().unwrap().iter() {
                line.quotes.add_permits(1 << 16);
                line.answers.add_permits(1 << 16);
            }
        }

        async fn answered(
            &self,
            id: usize,
            req: axum::http::Request<hyper::body::Incoming>,
        ) -> axum::http::Response<axum::body::Body> {
            let json = |status: u16, body: &str| {
                axum::http::Response::builder()
                    .status(status)
                    .header(axum::http::header::CONTENT_TYPE, "application/json")
                    .body(axum::body::Body::from(body.to_string()))
                    .unwrap()
            };
            let quote = req.uri().path() == "/v2/attestation/session";
            let body = axum::body::to_bytes(axum::body::Body::new(req.into_body()), 1 << 22)
                .await
                .unwrap_or_default();
            let line = self.line(id);
            let note = |what: String| self.0.seen.lock().unwrap().push((id, what));
            if quote {
                note("quote".into());
                line.quotes.acquire().await.unwrap().forget();
                let late = *self.0.quotes_after.lock().unwrap();
                if !late.is_zero() {
                    tokio::time::sleep(late).await;
                }
                let replayed_before = self.0.served.lock().unwrap().iter().any(|(_, r)| *r);
                let held = self.0.until_the_stop.lock().unwrap().clone();
                if let (true, Some(stopped)) = (replayed_before, held) {
                    while !stopped() {
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    }
                }
                let (honest, replayed) = session_docs();
                let served = |replayed: bool| self.0.served.lock().unwrap().push((id, replayed));
                // Read as it answers: a quote asked before the TD replayed
                // them and answered after is a replayed one.
                if self.0.replays.load(std::sync::atomic::Ordering::SeqCst) {
                    served(true);
                    let slipped = self
                        .0
                        .slips
                        .swap(false, std::sync::atomic::Ordering::SeqCst);
                    return json(200, if slipped { honest } else { replayed });
                }
                return match line.quote {
                    Quote::Honest => {
                        served(false);
                        json(200, honest)
                    }
                    Quote::Replayed => {
                        served(true);
                        json(200, replayed)
                    }
                    Quote::Limited(secs) => {
                        let mut refused = json(429, r#"{"error":"too many quotes"}"#);
                        refused
                            .headers_mut()
                            .insert(axum::http::header::RETRY_AFTER, secs.into());
                        refused
                    }
                    Quote::Broken => json(500, r#"{"error":"session quote unavailable"}"#),
                };
            }
            let text = serde_json::from_slice::<serde_json::Value>(&body)
                .ok()
                .and_then(|v| v["messages"][0]["content"].as_str().map(str::to_string));
            note(text.unwrap_or_else(|| String::from_utf8_lossy(&body).into_owned()));
            line.answers.acquire().await.unwrap().forget();
            let said = self.0.said.lock().unwrap().pop_front();
            let (status, body) = said.unwrap_or((200, r#"{"ok":true}"#.into()));
            json(status, &body)
        }
    }

    /// From now on every connection `client` opens waits, before anything
    /// of it, for a permit of the gate returned: a handshake that does not
    /// end until the test lets it.
    pub(crate) fn holds_openings(client: &TdClient) -> Arc<tokio::sync::Semaphore> {
        let gate = Arc::new(tokio::sync::Semaphore::new(0));
        *client.open_gate.lock().unwrap() = Some(gate.clone());
        gate
    }

    /// Whether `out` is the error of a session that stopped.
    fn stopped<T>(out: &Result<T, TdError>) -> bool {
        matches!(out, Err(TdError::Stopped))
    }

    /// What went on under the stop's lock of `client`, in its order.
    pub(crate) fn trace(client: &TdClient) -> Vec<Mark> {
        client.stop.trace.lock().unwrap().clone()
    }

    /// Panics, naming `when`, if `client` handed a connection to a request
    /// or a request to a connection once a refusal was recorded.
    fn nothing_out_after_the_stop(client: &TdClient, when: &str) {
        let trace = trace(client);
        let Some(at) = trace.iter().position(|mark| *mark == Mark::Refused) else {
            return;
        };
        assert_eq!(
            trace[at + 1..],
            [] as [Mark; 0],
            "{when}: handed out after the refusal was recorded (before it: {:?})",
            &trace[..at]
        );
    }

    /// Panics, naming `when`, if a request of `client` went out on a
    /// connection whose session quote the TD replayed: a replayed quote
    /// taken, whether a later replayed quote stopped the session or not (the
    /// fourth pass of the second audit of the tests made to hold on a loaded
    /// host, finding 2: the session's stop on a later replayed quote stood
    /// for the refusal of the first). A connection is opened for a request,
    /// which goes out on it once its quote is taken: a quote taken is a
    /// request the TD read on that connection, and a quote refused, or
    /// left unread by an opener whose wait ended, leaves its connection with
    /// none. No request read on a replayed connection: every replayed quote
    /// the client read was refused, the first refusal recorded is that of
    /// the first replayed quote read, and no answer came on a connection
    /// whose quote was replayed. A replayed quote served also ends in the
    /// session's refusal.
    fn no_replayed_quote_taken(far: &Far, client: &TdClient, when: &str) {
        let replayed: Vec<usize> = far
            .served()
            .into_iter()
            .filter_map(|(id, replayed)| replayed.then_some(id))
            .collect();
        if !replayed.is_empty() {
            assert_eq!(client.refusal().map(|r| r.code), Some(88), "{when}");
        }
        let taken: Vec<(usize, String)> = far
            .seen()
            .into_iter()
            .filter(|(id, what)| what != "quote" && replayed.contains(id))
            .collect();
        assert!(
            taken.is_empty(),
            "{when}: requests went out on connections whose quote was replayed: {taken:?} \
             (replayed: {replayed:?})"
        );
    }

    /// SECURITY (the session's stop): once the attestation of a new
    /// connection is refused, no request goes out, whatever it was waiting
    /// for. The interleaving an audit found on 2026-12-11: A's request is on
    /// an attested connection; B opens another, whose session quote is one
    /// replayed from another connection; C waits behind B for its turn to
    /// open its own. B's check refuses the quote, which stops the session,
    /// and at that instant A's answer ends and its connection goes back to
    /// the pool, before C runs again. C gets the refusal, and nothing of it
    /// reaches the TD, on A's connection or on any other. Until 2026-12-12
    /// a request woken with its turn to open took the connection given back
    /// without looking at the stop again: C's request went out on a session
    /// that had just refused its TD. Which of its two wake-ups such a
    /// request acted on was drawn, one time in two each: hence the trials.
    #[tokio::test(start_paused = true)]
    async fn a_request_that_waits_to_open_gets_the_refusal_not_a_connection_given_back() {
        const TRIALS: usize = 48;
        let identity = TlsIdentity::generate("relay").unwrap();
        for trial in 0..TRIALS {
            let far = Far::new();
            let client = Arc::new(far.client(&identity));
            let until = tokio::time::Instant::now() + LONG;
            // A's connection: checked, in use.
            let (a_conn, a) = far.pipe(&client, Quote::Honest).await;
            // B's: the next one opened, its session quote a replayed one.
            let b = far.dial(&client, Quote::Replayed).await;
            let asks_b = {
                let client = client.clone();
                tokio::spawn(async move {
                    let out = client.chat(&chat("b"), Some(HandOver::before(until))).await;
                    // A's answer ends at this instant: its connection goes
                    // back to the pool before C runs again.
                    client.idle.put(a_conn);
                    out.map(|answer| answer.status.as_u16())
                })
            };
            settle().await;
            assert_eq!(
                far.seen(),
                [(b, "quote".to_string())],
                "trial {trial}: B's session quote is asked"
            );
            let asks_c = {
                let client = client.clone();
                tokio::spawn(async move {
                    let out = client.chat(&chat("c"), Some(HandOver::before(until))).await;
                    out.map(|answer| answer.status.as_u16())
                })
            };
            settle().await;
            assert!(
                !asks_b.is_finished() && !asks_c.is_finished(),
                "trial {trial}: B waits for its quote, C behind B"
            );
            far.quote(b);
            let refused_b = tokio::time::timeout(LONG, asks_b)
                .await
                .expect("B is answered")
                .unwrap();
            assert!(
                matches!(&refused_b, Err(TdError::Failed(why)) if why.contains("new connection refused")),
                "trial {trial}: {refused_b:?}"
            );
            assert_eq!(client.refusal().map(|r| r.code), Some(88), "trial {trial}");
            settle().await;
            let seen = far.seen();
            assert!(
                !seen.iter().any(|(_, what)| what == "c"),
                "trial {trial}: C's request went out after the refusal (A's connection is {a}, \
                 B's {b}): {seen:?}"
            );
            assert!(
                asks_c.is_finished(),
                "trial {trial}: C still waits after the refusal"
            );
            let refused_c = asks_c.await.unwrap();
            assert!(stopped(&refused_c), "trial {trial}: {refused_c:?}");
            assert_eq!(far.asked(), [] as [String; 0], "trial {trial}");
            // Read under the stop's own lock: B's session quote was handed
            // to its connection, then the refusal, then nothing.
            assert_eq!(trace(&client), [Mark::Sent, Mark::Refused], "trial {trial}");
            // A's connection, given back to a session that had stopped, is
            // closed, as B's is.
            let mut closed = far.closed();
            closed.sort_unstable();
            assert_eq!(closed, [a, b], "trial {trial}: the connections closed");
            assert_eq!(
                (client.idle.len(), client.idle.waiting()),
                (0, 0),
                "trial {trial}"
            );
        }
    }

    /// SECURITY (the session's stop): a request that already has its
    /// connection is not handed to it once the session has stopped. For
    /// each send of the relay (whole and streamed chat, whole, referenced
    /// and chunked sealed chat): the request takes a checked connection
    /// whose HTTP driver is held back, so that it waits for it to be ready;
    /// a new connection's session quote is then refused, a replayed one,
    /// which stops the session; the first connection becomes ready. The
    /// request gets the refusal and the TD reads nothing of it. Until
    /// 2026-12-12 the stop was looked at when a connection was taken, not
    /// when the request was handed to it.
    #[tokio::test(start_paused = true)]
    async fn nothing_is_handed_to_a_connection_once_the_session_has_stopped() {
        let identity = TlsIdentity::generate("relay").unwrap();
        for kind in 0..5 {
            let far = Far::new();
            let client = Arc::new(far.client(&identity));
            let until = tokio::time::Instant::now() + LONG;
            let (conn, _, go) = far.pipe_as(&client, Quote::Honest, true).await;
            client.idle.put(conn);
            let sends = {
                let client = client.clone();
                tokio::spawn(async move {
                    let by = Some(HandOver::before(until));
                    let sealed = hyper::body::Bytes::from(vec![0x5a; 64]);
                    match kind {
                        0 => client.chat(&chat("c"), by).await.map(|_| ()),
                        1 => client.chat_stream(&chat("c"), LONG, by).await.map(|_| ()),
                        2 => client.e2e_chat(sealed, by).await.map(|_| ()),
                        3 => client
                            .e2e_chat_referenced(sealed, &"ab".repeat(32), by)
                            .await
                            .map(|_| ()),
                        _ => client
                            .e2e_chat_stream(sealed, None, LONG, by)
                            .await
                            .map(|_| ()),
                    }
                })
            };
            settle().await;
            assert!(!sends.is_finished(), "kind {kind}: its connection is ready");
            assert_eq!(client.idle.len(), 0, "kind {kind}: it has its connection");
            let replayed = far.dial(&client, Quote::Replayed).await;
            far.quote(replayed);
            let refused = client.connect_verified().await.unwrap_err();
            assert!(refused.contains("new connection refused"), "{refused}");
            assert_eq!(client.refusal().map(|r| r.code), Some(88), "kind {kind}");
            // The connection's driver ended with the stop: nothing to let go.
            let _ = go.expect("held").send(());
            settle().await;
            assert_eq!(
                far.asked(),
                [] as [String; 0],
                "kind {kind}: handed to its connection after the session stopped"
            );
            assert!(sends.is_finished(), "kind {kind}: still waits");
            let out = sends.await.unwrap();
            assert!(stopped(&out), "kind {kind}: {out:?}");
            // The connection went out before the stop, the request never.
            assert_eq!(
                trace(&client),
                [Mark::Out, Mark::Sent, Mark::Refused],
                "kind {kind}: its connection, the new one's session quote, the refusal"
            );
        }
    }

    /// The request that waited longest gets each connection given back,
    /// before any that came after it. One connection to the TD, and the
    /// TD's quote limits have refused another for the next 120 s. A caller
    /// holds the connection and asks again the instant it is answered, six
    /// times; three requests come while its first is at the TD, then one
    /// more before each of the TD's next five answers. The TD reads the
    /// requests in the order they came, each at the next answer, and all
    /// are answered. Until 2026-12-12 a connection given back woke every
    /// request that waited and went to whichever ran first: the caller that
    /// had just been answered took its own connection back each time, and
    /// the requests that waited got none before their own deadline.
    #[tokio::test(start_paused = true)]
    async fn the_request_that_waited_longest_gets_the_connection_given_back() {
        const AGAIN: usize = 6;
        const LATER: usize = 5;
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let (conn, line) = far.pipe(&client, Quote::Honest).await;
        client.idle.put(conn);
        client.refuse_for(std::time::Duration::from_secs(120));
        let until = tokio::time::Instant::now() + std::time::Duration::from_secs(100);
        let asks = |what: String| {
            let client = client.clone();
            tokio::spawn(async move {
                let out = client
                    .chat(&chat(&what), Some(HandOver::before(until)))
                    .await;
                out.map(|answer| answer.status.as_u16())
            })
        };
        let mut callers = Vec::new();
        callers.push({
            let client = client.clone();
            tokio::spawn(async move {
                for n in 0..AGAIN {
                    let what = format!("again {n}");
                    let by = Some(HandOver::before(until));
                    client.chat(&chat(&what), by).await?;
                }
                Ok(200)
            })
        });
        settle().await;
        // The order the requests came in.
        let mut came = vec!["again 0".to_string()];
        for n in 0..3 {
            came.push(format!("waits {n}"));
            callers.push(asks(format!("waits {n}")));
            settle().await;
        }
        assert_eq!(far.asked(), came[..1], "the first request is at the TD");
        let mut answered = 0;
        while answered < came.len() {
            if answered < LATER {
                came.push(format!("later {answered}"));
                callers.push(asks(format!("later {answered}")));
                settle().await;
            }
            // The TD answers the request it holds: its connection goes
            // back, and the caller that asks again does so at once.
            far.answer(line);
            if let Some(n) = came[answered].strip_prefix("again ") {
                let next = n.parse::<usize>().unwrap() + 1;
                if next < AGAIN {
                    came.push(format!("again {next}"));
                }
            }
            answered += 1;
            settle().await;
            let at_the_td = far.asked();
            let due = &came[..came.len().min(answered + 1)];
            assert_eq!(
                at_the_td, due,
                "after {answered} answers, the TD read the requests in another order than they came"
            );
        }
        assert_eq!(came.len(), AGAIN + 3 + LATER);
        for caller in callers {
            let out: Result<u16, TdError> = tokio::time::timeout(LONG, caller)
                .await
                .expect("answered")
                .unwrap();
            assert_eq!(out, Ok(200));
        }
        assert_eq!(client.idle.len(), 1, "the connection is free again");
        assert_eq!(client.idle.waiting(), 0, "no request is left in the line");
    }

    /// SECURITY (the session's stop): a connection handed to a request
    /// that waits, before the session stops, is not taken by it after. Two
    /// requests wait in the line; a connection is given back, which hands
    /// it to the first, and at that same instant, before that request
    /// runs, a refusal is recorded. Both requests get the refusal; the
    /// connection is closed, and the TD reads nothing. A failure is a
    /// request that wakes with a connection in hand and goes on with it:
    /// the look at the stop must follow the wait, not precede it.
    #[tokio::test(start_paused = true)]
    async fn a_connection_handed_over_before_the_stop_is_not_taken_after_it() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        client.refuse_for(std::time::Duration::from_secs(120));
        let until = tokio::time::Instant::now() + std::time::Duration::from_secs(100);
        let began = tokio::time::Instant::now();
        let waits: Vec<_> = ["first", "second"]
            .into_iter()
            .map(|what| {
                let client = client.clone();
                tokio::spawn(async move {
                    let by = Some(HandOver::before(until));
                    client.chat(&chat(what), by).await.map(|_| ())
                })
            })
            .collect();
        settle().await;
        assert_eq!(client.idle.waiting(), 2, "both wait in the line");
        let (conn, line) = far.pipe(&client, Quote::Honest).await;
        client.idle.put(conn);
        assert_eq!(
            client.idle.waiting(),
            1,
            "the first was handed the connection"
        );
        client.stop_on(&refuse(88, "a connection's quote was refused"));
        settle().await;
        for (n, wait) in waits.into_iter().enumerate() {
            assert!(wait.is_finished(), "request {n} still waits after the stop");
            let out = wait.await.unwrap();
            assert!(stopped(&out), "request {n}: {out:?}");
        }
        assert!(
            began.elapsed() < std::time::Duration::from_secs(1),
            "told {:?} after",
            began.elapsed()
        );
        assert_eq!(trace(&client), [Mark::Refused], "nothing was handed out");
        assert_eq!(far.asked(), [] as [String; 0], "the TD read a request");
        assert_eq!(far.closed(), [line], "the connection handed over is closed");
        assert_eq!((client.idle.len(), client.idle.waiting()), (0, 0));
    }

    /// SECURITY (the session's stop): a session that stopped keeps no
    /// connection to its TD and opens no other. Two connections are free
    /// and a third is in use when a fourth's session quote, a replayed
    /// one, stops the session: the TD's ends of all four close at once,
    /// the one in use too (its driver ends at the stop); given back, it is
    /// not kept; and a connection asked for after that is not dialed, a new
    /// one on the side or a request's. A failure is a session that refused
    /// its TD and keeps attested channels to it open, or still opens one.
    /// Until 2026-12-13 a connection in use was closed only once given
    /// back, and what was handed to it went on being written.
    #[tokio::test(start_paused = true)]
    async fn a_stopped_session_closes_its_connections_and_opens_no_other() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let (in_use, used) = far.pipe(&client, Quote::Honest).await;
        let mut free = Vec::new();
        for _ in 0..2 {
            let (conn, id) = far.pipe(&client, Quote::Honest).await;
            client.idle.put(conn);
            free.push(id);
        }
        assert_eq!(client.idle.len(), 2);
        let replayed = far.dial(&client, Quote::Replayed).await;
        far.quote(replayed);
        let refused = client.connect_verified().await.unwrap_err();
        assert!(refused.contains("new connection refused"), "{refused}");
        settle().await;
        let closed = || {
            let mut closed = far.closed();
            closed.sort_unstable();
            closed
        };
        assert_eq!(
            closed(),
            [used, free[0], free[1], replayed],
            "the free connections, the one in use and the refused one, closed at the stop"
        );
        assert_eq!(client.idle.len(), 0);
        client.idle.put(in_use);
        settle().await;
        assert_eq!(client.idle.len(), 0, "kept after the stop");
        // Nothing is dialed any more.
        let never = far.dial(&client, Quote::Honest).await;
        let refused = client.connect_verified().await.unwrap_err();
        assert!(refused.contains("session stopped"), "{refused}");
        let out = client.chat(&chat("after"), None).await;
        assert!(stopped(&out), "{out:?}");
        settle().await;
        assert_eq!(
            client.dialed.lock().unwrap().as_ref().map(|d| d.len()),
            Some(1),
            "a connection was opened after the stop"
        );
        assert!(!far.seen().iter().any(|(id, _)| *id == never));
        assert_eq!(trace(&client), [Mark::Sent, Mark::Refused]);
    }

    /// SECURITY (the session's stop): the requests that wait for a
    /// connection are told of the stop at once, and a request already at
    /// the TD is cut with its connection. One connection, its request held
    /// at the TD; two more requests wait in the line through a quote
    /// refusal of 120 s. A new connection's session quote, a replayed one,
    /// stops the session: both get the refusal in that instant, not at the
    /// end of the 120 s or of their own 100 s; the request at the TD ends
    /// then too, cut with its connection, which is closed (a write already
    /// in that connection's hands may still complete: `Conn::driven`).
    /// A failure is a request left to wait on a TD its session refused.
    /// Until 2026-12-13 a request handed to its connection before the stop
    /// went on to its answer, which the relay did not return anyway.
    #[tokio::test(start_paused = true)]
    async fn the_requests_that_wait_are_told_of_the_stop_at_once() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        client.refuse_for(std::time::Duration::from_secs(120));
        let until = tokio::time::Instant::now() + std::time::Duration::from_secs(100);
        let asks = |what: &'static str| {
            let client = client.clone();
            tokio::spawn(async move {
                let by = Some(HandOver::before(until));
                client.chat(&chat(what), by).await.map(|_| ())
            })
        };
        let (conn, line) = far.pipe(&client, Quote::Honest).await;
        client.idle.put(conn);
        let at_the_td = asks("at the TD");
        settle().await;
        let waits = [asks("first"), asks("second")];
        settle().await;
        assert_eq!(far.asked(), ["at the TD"]);
        assert_eq!((client.idle.len(), client.idle.waiting()), (0, 2));
        let stopped_at = tokio::time::Instant::now();
        let replayed = far.dial(&client, Quote::Replayed).await;
        far.quote(replayed);
        let refused = client.connect_verified().await.unwrap_err();
        assert!(refused.contains("new connection refused"), "{refused}");
        settle().await;
        for (n, wait) in waits.into_iter().enumerate() {
            assert!(wait.is_finished(), "request {n} was not told of the stop");
            let out = wait.await.unwrap();
            assert!(stopped(&out), "request {n}: {out:?}");
        }
        assert!(
            stopped_at.elapsed() < std::time::Duration::from_secs(1),
            "told {:?} after the stop",
            stopped_at.elapsed()
        );
        assert_eq!(client.idle.waiting(), 0);
        assert!(
            at_the_td.is_finished(),
            "a request at the TD goes on after the stop"
        );
        let cut = at_the_td.await.unwrap();
        assert!(matches!(cut, Err(TdError::Failed(_))), "{cut:?}");
        far.answer(line);
        settle().await;
        let mut closed = far.closed();
        closed.sort_unstable();
        assert_eq!(closed, [line, replayed], "closed at the stop");
        assert_eq!(
            far.asked(),
            ["at the TD"],
            "the TD read a request that waited"
        );
        assert_eq!(
            trace(&client),
            [Mark::Out, Mark::Sent, Mark::Sent, Mark::Refused],
            "the first request and the new connection's quote, then the refusal"
        );
    }

    /// A request that leaves the line leaves nothing in it, and passes on
    /// a connection it was handed. Three requests wait for one connection,
    /// in use. The second's caller gives up: the line holds two. The
    /// connection is given back, which hands it to the first, whose caller
    /// gives up at that instant, before it ran: the connection goes to the
    /// third, which the TD reads, and is free once it is answered. A
    /// fourth request whose own deadline passes while it waits leaves the
    /// line too. A failure is a connection lost with the request it was
    /// handed to, the next one waiting beside nothing, or a line that
    /// keeps the places of the requests that left.
    #[tokio::test(start_paused = true)]
    async fn a_request_that_leaves_the_line_passes_on_what_it_was_handed() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        client.refuse_for(std::time::Duration::from_secs(120));
        let secs = std::time::Duration::from_secs;
        let asks = |what: &'static str, within: std::time::Duration| {
            let client = client.clone();
            let until = tokio::time::Instant::now() + within;
            tokio::spawn(async move {
                let by = Some(HandOver::before(until));
                client.chat(&chat(what), by).await.map(|_| ())
            })
        };
        let first = asks("first", secs(100));
        settle().await;
        let second = asks("second", secs(100));
        settle().await;
        let third = asks("third", secs(100));
        settle().await;
        assert_eq!(client.idle.waiting(), 3);
        second.abort();
        settle().await;
        assert_eq!(
            client.idle.waiting(),
            2,
            "the request that left kept its place"
        );
        let (conn, line) = far.pipe(&client, Quote::Honest).await;
        client.idle.put(conn);
        assert_eq!(client.idle.waiting(), 1, "handed to the first");
        first.abort();
        settle().await;
        assert_eq!(far.asked(), ["third"], "the connection went on to the next");
        assert_eq!((client.idle.len(), client.idle.waiting()), (0, 0));
        let fourth = asks("fourth", secs(5));
        settle().await;
        assert_eq!(client.idle.waiting(), 1);
        tokio::time::sleep(secs(6)).await;
        assert_eq!(fourth.await.unwrap(), Err(TdError::Late));
        assert_eq!(
            client.idle.waiting(),
            0,
            "a request cut at its deadline kept its place"
        );
        far.answer(line);
        assert_eq!(third.await.unwrap(), Ok(()));
        assert_eq!((client.idle.len(), client.idle.waiting()), (1, 0));
        assert_eq!(far.closed(), [] as [usize; 0], "no connection was lost");
    }

    /// A connection the TD closed is not handed to a request: neither a
    /// free one, which a request passes over for the next, nor one handed
    /// to a request that waits, which goes on waiting in its place. Two
    /// free connections, the one given back last closed by the TD: a
    /// request goes out on the other. Then a place in the line, handed a
    /// connection that the TD closes before the request looks: it gets
    /// none and is still in the line. A failure is a request sent on a
    /// closed connection, which fails it, beside one that was open.
    #[tokio::test(start_paused = true)]
    async fn a_connection_the_td_closed_is_not_handed_to_a_request() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        client.refuse_for(std::time::Duration::from_secs(120));
        let until = tokio::time::Instant::now() + std::time::Duration::from_secs(100);
        let (conn, open) = far.pipe(&client, Quote::Honest).await;
        client.idle.put(conn);
        let (conn, closed) = far.pipe(&client, Quote::Honest).await;
        client.idle.put(conn);
        far.hangs_up(closed);
        settle().await;
        assert_eq!(
            client.idle.len(),
            2,
            "both are in the pool, one of them closed"
        );
        let asks = {
            let client = client.clone();
            tokio::spawn(async move { asks_as(&client, Asks::Chat, "asks".into(), until).await })
        };
        settle().await;
        assert_eq!(far.seen(), [(open, "asks".to_string())]);
        assert_eq!(client.idle.len(), 0, "the closed one is dropped");
        far.answer(open);
        assert_eq!(asks.await.unwrap(), Ok(()));
        // Handed to a place in the line, then closed before it looks.
        let mut taker = Place::of(&client.idle, true);
        let Ok(Next::Conn(_taken)) = client.idle.ask(&mut taker, false) else {
            panic!("the open connection, free again, not taken");
        };
        let mut place = Place::of(&client.idle, true);
        assert!(matches!(client.idle.ask(&mut place, false), Ok(Next::Wait)));
        let came = place.came;
        assert_eq!(client.idle.waiting(), 1, "it waits in the line");
        let (conn, handed) = far.pipe(&client, Quote::Honest).await;
        client.idle.put(conn);
        assert_eq!(
            (client.idle.len(), client.idle.waiting()),
            (0, 0),
            "handed over"
        );
        far.hangs_up(handed);
        settle().await;
        assert!(
            matches!(client.idle.ask(&mut place, false), Ok(Next::Wait)),
            "a closed connection was handed to the request"
        );
        assert_eq!(client.idle.waiting(), 1, "it waits again, in its place");
        assert_eq!(place.came, came);
    }

    /// A request keeps its place in the line through an opening of its
    /// own, and a connection just opened goes to the request that waited
    /// longest. Three times two requests and no connection, the first to
    /// come opening one while the second waits. The TD's quote limits
    /// refuse that opening for 120 s: of the two, which then wait for a
    /// connection given back, the first gets the one that comes, though it
    /// was handed nothing while it opened. The opening passes: the
    /// connection goes to its opener, the request that waited longest, and
    /// the second request opens the next. And one of the relay's own
    /// exchanges, which does not wait a quote refusal out, is handed the
    /// refusal at once while an older request waits it out, and a
    /// connection opened out of the line goes to that older request. A
    /// failure is a request sent to the back of the line by the TD's own
    /// refusal, or a connection that a later request takes from the one
    /// that waited longest.
    #[tokio::test(start_paused = true)]
    async fn a_request_keeps_its_place_in_the_line_through_its_own_opening() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let until = tokio::time::Instant::now() + std::time::Duration::from_secs(100);
        let asks = |client: &Arc<TdClient>, how: Asks, what: &'static str| {
            let client = client.clone();
            tokio::spawn(async move { asks_as(&client, how, what.into(), until).await })
        };

        // Refused by the quote limits: back in the line at its place.
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let limited = far.dial(&client, Quote::Limited(120)).await;
        let first = asks(&client, Asks::Chat, "first");
        settle().await;
        let second = asks(&client, Asks::Chat, "second");
        settle().await;
        assert_eq!(far.seen(), [(limited, "quote".to_string())]);
        assert_eq!(
            client.idle.waiting(),
            1,
            "the second waits, the first opens"
        );
        far.quote(limited);
        settle().await;
        assert_eq!(client.idle.waiting(), 2, "both wait the refusal out");
        let (conn, line) = far.pipe(&client, Quote::Honest).await;
        client.idle.put(conn);
        settle().await;
        assert_eq!(far.asked(), ["first"], "the request that came first");
        far.answer(line);
        settle().await;
        assert_eq!(far.asked(), ["first", "second"]);
        far.answer(line);
        assert_eq!(first.await.unwrap(), Ok(()));
        assert_eq!(second.await.unwrap(), Ok(()));

        // An opening that passes: the connection goes to its opener, the
        // request that waited longest.
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let opened = far.dial(&client, Quote::Honest).await;
        let next = far.dial(&client, Quote::Honest).await;
        far.quote(next);
        let first = asks(&client, Asks::Chat, "first");
        settle().await;
        let second = asks(&client, Asks::Chat, "second");
        settle().await;
        assert_eq!(client.idle.waiting(), 1);
        far.quote(opened);
        settle().await;
        let chats = |far: &Far| -> Vec<(usize, String)> {
            let seen = far.seen();
            seen.into_iter().filter(|(_, w)| w != "quote").collect()
        };
        assert_eq!(
            chats(&far),
            [(opened, "first".to_string()), (next, "second".to_string())],
            "each on the connection it opened"
        );
        far.answers_all();
        assert_eq!(first.await.unwrap(), Ok(()));
        assert_eq!(second.await.unwrap(), Ok(()));
        assert_eq!((client.idle.len(), client.idle.waiting()), (2, 0));

        // A refusal pending: a request that does not wait refusals out gets
        // it at once and opens nothing (until 2026-12-13 it opened one, and
        // asked the TD a quote it had just refused); a connection opened out
        // of the line goes to the request that waited longest.
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        client.refuse_for(std::time::Duration::from_secs(120));
        let opened = far.dial(&client, Quote::Honest).await;
        far.quote(opened);
        let older = asks(&client, Asks::Chat, "older");
        settle().await;
        assert_eq!(client.idle.waiting(), 1, "it waits the refusal out");
        let owner = asks(&client, Asks::Unbound, "its own");
        settle().await;
        let refused = owner.await.unwrap();
        assert!(matches!(refused, Err(TdError::Busy { .. })), "{refused:?}");
        assert!(far.seen().is_empty(), "a quote asked during the refusal");
        client.connect_verified().await.unwrap();
        settle().await;
        assert_eq!(
            chats(&far),
            [(opened, "older".to_string())],
            "the connection opened goes to the request that waited longest"
        );
        far.answers_all();
        assert_eq!(older.await.unwrap(), Ok(()));
    }

    /// What [`Opening::opened`] gave its caller: the connection, where an
    /// opening's yield was its opener's; nothing, where it is the line's.
    trait Yielded {
        fn kept(self) -> Option<Conn>;
    }

    impl Yielded for () {
        fn kept(self) -> Option<Conn> {
            None
        }
    }

    /// A refusal of the TD's quote limits, as an opening meets it.
    fn limits_refuse(secs: u32) -> TdError {
        TdError::Busy {
            why: "/v2/attestation/session answered 429 Too Many Requests".into(),
            retry_after: Some(secs),
        }
    }

    /// The path's fifth invariant, on the interleaving of the audit of
    /// 2026-12-13: a connection handed to a request and closed by the TD
    /// before the request takes it does not cost the request its rank.
    /// A waits before B, both through a refusal of the TD's quote limits. A
    /// connection given back is handed to A, and the TD closes it before A
    /// looks. The refusal's wait ends: the turn to open is A's, the oldest
    /// request that has nothing, not B's. Until 2026-12-13 the pool handed
    /// the turn to B, as A still held the closed connection, and found it
    /// closed only then: B opened and kept the first connection, and A
    /// could wait to its deadline behind it. Then an opening serves the
    /// line, not its opener: B opens while A, older, holds a connection
    /// the TD then closes; what B's opening yields goes to A, and B opens
    /// the next. A failure is a request overtaken by one that came after
    /// it.
    #[tokio::test(start_paused = true)]
    async fn a_connection_closed_in_a_requests_hands_does_not_cost_it_its_rank() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let secs = std::time::Duration::from_secs;
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let pool: &Pool = &client.idle;
        client.refuse_for(secs(1));
        let (mut a, mut b) = (Place::of(pool, true), Place::of(pool, true));
        assert!(matches!(pool.ask(&mut a, false), Ok(Next::Wait)));
        assert!(matches!(pool.ask(&mut b, false), Ok(Next::Wait)));
        let (conn, handed) = far.pipe(&client, Quote::Honest).await;
        pool.put(conn);
        assert_eq!(pool.handed_places(), [a.came.unwrap()], "handed to A");
        far.hangs_up(handed);
        settle().await;
        tokio::time::advance(secs(1) + std::time::Duration::from_millis(100)).await;
        settle().await;
        // The refusal's wait has ended, and the pool has served its line.
        assert!(
            matches!(pool.ask(&mut a, false), Ok(Next::Turn)),
            "A, which waited longest and whose connection the TD closed, is not handed the turn \
             to open: {:?}",
            pool.shape()
        );
        assert!(
            matches!(pool.ask(&mut b, false), Ok(Next::Wait)),
            "B, which came after A, opens before it"
        );
        drop((a, b));

        // An opening serves the line.
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let pool: &Pool = &client.idle;
        let (mut a, mut b) = (Place::of(pool, true), Place::of(pool, true));
        assert!(matches!(pool.ask(&mut a, false), Ok(Next::Turn)));
        assert!(matches!(pool.ask(&mut b, false), Ok(Next::Wait)));
        // A, handed the turn and not opening yet, is handed a connection
        // given back instead, and the turn passes to B, which opens.
        let (conn, handed) = far.pipe(&client, Quote::Honest).await;
        pool.put(conn);
        assert!(matches!(pool.ask(&mut b, false), Ok(Next::Turn)));
        let Ok(Next::Open(opening)) = pool.ask(&mut b, true) else {
            panic!("B does not open: {:?}", pool.shape());
        };
        far.hangs_up(handed);
        settle().await;
        assert!(
            matches!(pool.ask(&mut a, false), Ok(Next::Wait)),
            "A waits again: its connection is closed, and B opens"
        );
        let (opened, _) = far.pipe(&client, Quote::Honest).await;
        let kept = opening.opened(opened).map(Yielded::kept);
        assert!(
            matches!(kept, Ok(None)),
            "the connection B opened stayed B's, while A, which came before it, waits"
        );
        assert!(
            matches!(pool.ask(&mut a, false), Ok(Next::Conn(_))),
            "what B's opening yields goes to A, which waited longest: {:?}",
            pool.shape()
        );
        assert!(
            matches!(pool.ask(&mut b, false), Ok(Next::Turn)),
            "B, left with nothing, is handed the turn to open the next"
        );
    }

    /// A refusal of the TD's quote limits that comes back once the session
    /// lost its TD arms no wake-up of the line: the pool is closed, and
    /// nobody waits in it. An opening is under way; the TD is lost, which
    /// closes the pool and lets its wake-up go; the opening's quote then
    /// comes back refused for 120 s. Until 2026-12-13 that refusal armed
    /// the wake-up again: a task that slept two minutes on a session that
    /// was over.
    #[tokio::test(start_paused = true)]
    async fn a_refusal_that_comes_back_after_a_loss_arms_no_wake_up() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let pool: &Pool = &client.idle;
        let mut a = Place::of(pool, true);
        assert!(matches!(pool.ask(&mut a, false), Ok(Next::Turn)));
        let Ok(Next::Open(opening)) = pool.ask(&mut a, true) else {
            panic!("A does not open");
        };
        client.lose();
        opening.refused(std::time::Duration::from_secs(120), limits_refuse(120));
        assert!(
            pool.lock().wakes.is_none(),
            "a wake-up is armed on a pool that the loss closed"
        );
        assert!(
            pool.ask(&mut a, false).is_err(),
            "A is told of the loss, not to wait"
        );
    }

    /// A pool that ends takes its wake-up with it. A refusal of 120 s arms
    /// the pool's wake-up; the client, and its pool, are dropped: the
    /// wake-up's task ends then, not two minutes later. Until 2026-12-13
    /// the task slept on to the end of the refusal's wait, to find its pool
    /// gone.
    #[tokio::test(start_paused = true)]
    async fn a_pool_that_ends_takes_its_wake_up_with_it() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        client.refuse_for(std::time::Duration::from_secs(120));
        let armed = client.idle.lock().wakes.clone().expect("a wake-up armed");
        settle().await;
        assert!(!armed.is_finished(), "it sleeps to the end of the refusal");
        drop(client);
        settle().await;
        assert!(
            armed.is_finished(),
            "the wake-up of a pool that is no more still sleeps"
        );
    }

    /// The path's fifth invariant over drawn schedules, on the pool itself:
    /// **every usable connection, and the turn to open one, is at the
    /// request that waited longest**. The requests are played by the test,
    /// each a place of the real pool that asks when the draw lets it run,
    /// one in three slowly, so that what a request was handed can stay in
    /// its hands for a while: requests come, some of which do not wait a
    /// refusal out; connections are given back; a request handed the turn
    /// takes it, and its opening passes, is refused by the TD's quote
    /// limits for 1 to 30 s, fails, or is dropped with its request;
    /// requests leave, wherever they are; the TD closes connections that
    /// are free or in a request's hands, one or all of them; the clock
    /// moves, past the end of a refusal's wait or not. Half of the
    /// schedules start where an audit found, on 2026-12-13, a request's
    /// rank lost: a slow request with a connection in its hands, and a
    /// later one that opens. Each time the pool has served its line, read
    /// under its lock ([`Pool::shape`]):
    ///
    /// - no connection the TD closed is in a request's hands;
    /// - no request holds a connection while an older one has none, and
    ///   none is free while a request waits (the service follows the
    ///   order the requests came in, and nothing usable is left unused);
    /// - the turn to open is out once at most, and, handed, it is at the
    ///   oldest request that has nothing;
    /// - it is handed to nobody while the TD's quote limits refuse;
    /// - and no request waits with nothing while no connection is being
    ///   opened and no refusal is in force (the line goes on).
    ///
    /// And a request that takes a connection, from the pool or from its
    /// own opening, leaves no older request with nothing behind it. The
    /// draws do reach the audit's interleaving, a connection closed in a
    /// request's hands with another request in the line, and an opening
    /// that passes while an older request has nothing or a closed
    /// connection: counted, and asserted. A failure prints its seed and
    /// its schedule.
    #[tokio::test(start_paused = true)]
    async fn every_connection_and_turn_is_at_the_request_that_waited_longest() {
        /// A request, played by the test.
        struct Req<'a> {
            /// Its opening, when it opens: declared, and so dropped,
            /// before its place.
            opening: Option<Opening<'a>>,
            place: Place<'a>,
            /// The pool told it the turn to open is its.
            turn: bool,
            /// It runs one step in this many.
            runs: usize,
        }
        /// The pool's rule, read on what it holds once it has served.
        fn rule(shape: &Shape, openings: usize) -> Result<(), &'static str> {
            let holds = shape.line.iter().map(|(_, holds)| *holds);
            let waits: Vec<char> = holds
                .filter(|h| matches!(h, 'n' | 't' | 'c' | 'x'))
                .collect();
            let served = waits
                .iter()
                .position(|h| !matches!(h, 'c' | 'x'))
                .unwrap_or(waits.len());
            let turns = waits.iter().filter(|h| **h == 't').count();
            if shape.line.iter().any(|(_, holds)| *holds == 'x') {
                return Err("a connection the TD closed is in a request's hands");
            }
            if waits[served..].contains(&'c') {
                return Err("a request holds a connection while an older one has none");
            }
            if shape.free > 0 && served < waits.len() {
                return Err("a connection is free while a request waits");
            }
            if turns + openings > 1 || shape.opening != (turns + openings == 1) {
                return Err("the turn to open is not out exactly as often as it is held");
            }
            if turns == 1 && waits[served] != 't' {
                return Err("the turn to open is not at the oldest request that has nothing");
            }
            if turns == 1 && shape.refused {
                return Err("the turn to open is handed while the TD's quote limits refuse");
            }
            if turns + openings == 0 && !shape.refused && served < waits.len() {
                return Err("a request waits with nothing, none opened and no refusal in force");
            }
            let opens = shape.line.iter().filter(|(_, holds)| *holds == 'o').count();
            if opens != openings {
                return Err("a request is held as opening with no opening of its own");
            }
            Ok(())
        }
        /// Whether a request older than `came` has nothing, or a
        /// connection the TD closed.
        fn overtakes(shape: &Shape, came: u64) -> bool {
            let mut older = shape.line.iter().filter(|(place, _)| *place < came);
            older.any(|(_, holds)| matches!(holds, 'n' | 't' | 'x'))
        }
        let cases = 240 * crate::prop_kit_tests::deep();
        let identity = TlsIdentity::generate("relay").unwrap();
        let secs = |n: usize| std::time::Duration::from_secs(n as u64);
        let (mut closed_in_hand, mut yielded_behind) = (0, 0);
        for seed in 0..cases as u64 {
            let mut rng = crate::prop_kit_tests::Rng::new(0x15_1669_1001 + seed);
            let far = Far::new();
            let client = Arc::new(far.client(&identity));
            let pool: &Pool = &client.idle;
            let mut reqs: Vec<Req<'_>> = Vec::new();
            // The connections given to the pool, by their number at the TD.
            let mut given: Vec<usize> = Vec::new();
            let mut log: Vec<String> = Vec::new();
            // A connection was closed since the pool last served its line.
            let mut stale = false;
            if seed % 2 == 1 {
                // The audit's setup: a slow request, handed the turn, then
                // a connection given back; and a later request that opens.
                let mut slow = Req {
                    opening: None,
                    place: Place::of(pool, true),
                    turn: true,
                    runs: 8,
                };
                assert!(matches!(pool.ask(&mut slow.place, false), Ok(Next::Turn)));
                let (conn, id) = far.pipe(&client, Quote::Honest).await;
                given.push(id);
                pool.put(conn);
                let mut later = Req {
                    opening: None,
                    place: Place::of(pool, true),
                    turn: false,
                    runs: 2,
                };
                assert!(matches!(pool.ask(&mut later.place, false), Ok(Next::Turn)));
                let Ok(Next::Open(opening)) = pool.ask(&mut later.place, true) else {
                    panic!("seed {seed}: the later request does not open");
                };
                later.opening = Some(opening);
                log.push(format!(
                    "a slow request holds connection {id}, a later one opens"
                ));
                reqs.push(slow);
                reqs.push(later);
            }
            for step in 0..rng.between(20, 70) {
                let draw = rng.below(100);
                let opens: Vec<usize> = (0..reqs.len())
                    .filter(|r| reqs[*r].opening.is_some())
                    .collect();
                let turns: Vec<usize> = (0..reqs.len()).filter(|r| reqs[*r].turn).collect();
                let mut served = false;
                if draw < 20 {
                    let waits_out = rng.chance(5, 6);
                    let runs = if rng.chance(1, 3) { 8 } else { 2 };
                    log.push(format!("{step}: a request comes (waits out: {waits_out})"));
                    reqs.push(Req {
                        opening: None,
                        place: Place::of(pool, waits_out),
                        turn: false,
                        runs,
                    });
                } else if draw < 36 {
                    let (conn, id) = far.pipe(&client, Quote::Honest).await;
                    log.push(format!("{step}: connection {id} given back"));
                    given.push(id);
                    pool.put(conn);
                    served = true;
                } else if draw < 52 && !turns.is_empty() {
                    let who = *rng.pick(&turns);
                    reqs[who].turn = false;
                    // A failure handed before is its answer: the pool
                    // serves nothing as it gives it.
                    served = true;
                    match pool.ask(&mut reqs[who].place, true) {
                        Ok(Next::Open(opening)) => {
                            log.push(format!("{step}: {:?} opens", reqs[who].place.came));
                            reqs[who].opening = Some(opening);
                        }
                        Ok(Next::Conn(_)) => {
                            log.push(format!("{step}: {:?} takes one", reqs[who].place.came));
                            drop(reqs.remove(who));
                        }
                        Err(_) => {
                            served = false;
                            drop(reqs.remove(who));
                        }
                        Ok(Next::Turn) => reqs[who].turn = true,
                        Ok(Next::Wait) => {}
                    }
                } else if draw < 70 && !opens.is_empty() {
                    let who = *rng.pick(&opens);
                    let opening = reqs[who].opening.take().expect("an opening");
                    let came = reqs[who].place.came.expect("a place");
                    match rng.below(10) {
                        0..=4 => {
                            let (conn, id) = far.pipe(&client, Quote::Honest).await;
                            log.push(format!("{step}: {came}'s opening passes, connection {id}"));
                            given.push(id);
                            yielded_behind += usize::from(overtakes(&pool.shape(), came));
                            if let Ok(Some(_kept)) = opening.opened(conn).map(Yielded::kept) {
                                assert!(
                                    !overtakes(&pool.shape(), came),
                                    "seed {seed}, step {step}: {came} keeps the connection it \
                                     opened while an older request has nothing; {:?}; {log:#?}",
                                    pool.shape()
                                );
                                drop(reqs.remove(who));
                            }
                        }
                        5..=7 => {
                            let wait = rng.between(1, 30);
                            log.push(format!("{step}: {came}'s opening refused for {wait} s"));
                            opening.refused(secs(wait), limits_refuse(wait as u32));
                        }
                        8 => {
                            log.push(format!("{step}: {came}'s opening fails"));
                            opening.failed();
                            drop(reqs.remove(who));
                        }
                        _ => {
                            log.push(format!("{step}: {came} leaves as it opens"));
                            drop(opening);
                            drop(reqs.remove(who));
                        }
                    }
                    served = true;
                } else if draw < 76 && !reqs.is_empty() {
                    let mut left = reqs.remove(rng.below(reqs.len()));
                    log.push(format!("{step}: {:?} leaves", left.place.came));
                    drop(left.opening.take());
                    drop(left);
                } else if draw < 92 && !given.is_empty() {
                    // All it has, or one of the last given, likely still in
                    // the pool.
                    let closes: Vec<usize> = if rng.chance(1, 3) {
                        std::mem::take(&mut given)
                    } else {
                        let last = given.len() - 1 - rng.below(given.len().min(3));
                        vec![given.remove(last)]
                    };
                    for id in &closes {
                        far.hangs_up(*id);
                    }
                    settle().await;
                    let shape = pool.shape();
                    log.push(format!("{step}: the TD closes connections {closes:?}"));
                    let in_hand = shape.line.iter().any(|(_, holds)| *holds == 'x');
                    closed_in_hand += usize::from(in_hand && shape.line.len() > 1);
                    stale = stale || shape.closed > 0;
                } else {
                    let by = rng.between(1, 40);
                    log.push(format!("{step}: {by} s pass"));
                    tokio::time::advance(secs(by)).await;
                    settle().await;
                }
                stale = stale && !served;
                if !stale {
                    let openings = reqs.iter().filter(|r| r.opening.is_some()).count();
                    let shape = pool.shape();
                    if let Err(broken) = rule(&shape, openings) {
                        panic!("seed {seed}, step {step}: {broken}; {shape:?}; {log:#?}");
                    }
                }
                // Then some of the requests run, in a drawn order: each asks,
                // as when it is woken.
                let mut order: Vec<Option<u64>> = reqs.iter().map(|r| r.place.came).collect();
                for _ in 0..order.len() {
                    let came = order.swap_remove(rng.below(order.len()));
                    let who = reqs.iter().position(|r| r.place.came == came);
                    let Some(who) = who.filter(|who| rng.below(reqs[*who].runs) == 0) else {
                        continue;
                    };
                    if reqs[who].opening.is_some() {
                        continue;
                    }
                    let asked = match pool.ask(&mut reqs[who].place, false) {
                        Ok(asked) => asked,
                        // A failure handed before: the pool serves nothing
                        // as it gives it.
                        Err(_) => {
                            log.push(format!("{step}: {came:?} is told why it gets none"));
                            drop(reqs.remove(who));
                            continue;
                        }
                    };
                    stale = false;
                    let came = reqs[who].place.came.expect("a place");
                    let openings = reqs.iter().filter(|r| r.opening.is_some()).count();
                    let shape = pool.shape();
                    if let Err(broken) = rule(&shape, openings) {
                        panic!(
                            "seed {seed}, step {step}, as {came} asks: {broken}; {shape:?}; \
                             {log:#?}"
                        );
                    }
                    match asked {
                        Next::Conn(_) => {
                            assert!(
                                !overtakes(&shape, came),
                                "seed {seed}, step {step}: {came} takes a connection while an \
                                 older request has nothing; {shape:?}; {log:#?}"
                            );
                            log.push(format!("{step}: {came} takes a connection"));
                            drop(reqs.remove(who));
                        }
                        Next::Turn => reqs[who].turn = true,
                        Next::Wait => reqs[who].turn = false,
                        Next::Open(_) => panic!("seed {seed}: an opening not asked for"),
                    }
                }
            }
            for mut left in reqs {
                drop(left.opening.take());
            }
            assert_eq!(pool.waiting(), 0, "seed {seed}: the line at the end");
        }
        // The draws reach the interleaving an audit found on 2026-12-13.
        assert!(
            closed_in_hand * 8 >= cases && yielded_behind * 120 >= cases,
            "{closed_in_hand} connections closed in a request's hands and {yielded_behind} \
             openings that passed behind an older request with nothing, in {cases} schedules"
        );
    }

    /// SECURITY (the session's stop): a stop wins over an opening that fails
    /// as it comes. A stop is two steps, its halt written and then its pool
    /// closed, and the halt ends every connection's driver: an opening
    /// under way on another thread can fail between the two. A opens; B
    /// waits behind it; the session stops from another thread, and between
    /// the stop's two steps A's opening fails. B is told the session
    /// stopped. Until 2026-12-13 B was handed the opening's failure, which
    /// the pool's close then left as its answer: a request that waited as
    /// the session stopped ended as on a TD that failed.
    #[tokio::test(start_paused = true)]
    async fn a_stop_wins_over_an_opening_that_fails_between_its_two_steps() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let pool: &Pool = &client.idle;
        let (mut a, mut b) = (Place::of(pool, true), Place::of(pool, true));
        assert!(matches!(pool.ask(&mut a, false), Ok(Next::Turn)));
        let Ok(Next::Open(opening)) = pool.ask(&mut a, true) else {
            panic!("A does not open");
        };
        assert!(matches!(pool.ask(&mut b, false), Ok(Next::Wait)));
        // The stop, held between its two steps.
        let (reached, is_reached) = std::sync::mpsc::channel::<()>();
        let (go_on, may_go_on) = std::sync::mpsc::channel::<()>();
        *client.at_the_halt.lock().unwrap() = Some(Box::new(move || {
            reached.send(()).unwrap();
            may_go_on.recv().unwrap();
        }));
        let stops = {
            let client = client.clone();
            std::thread::spawn(move || client.stop_with(Stopped::Operator))
        };
        is_reached.recv().unwrap();
        assert!(client.halt().stopped.is_some(), "the halt is written");
        assert_eq!(pool.waiting(), 1, "B still waits: the pool is not closed");
        opening.failed();
        go_on.send(()).unwrap();
        stops.join().unwrap();
        let told = pool.ask(&mut b, false);
        assert!(
            matches!(told, Err(TdError::Stopped)),
            "B waited as the session stopped, and is told of a connection that failed: {:?}",
            told.err()
        );
    }

    /// What happens, once, at the instant a request of `client` that has
    /// its turn to open a connection, and found none, is about to leave
    /// the line to open its own.
    fn at_the_leave(client: &TdClient, then: impl FnOnce() + Send + 'static) {
        *client.at_the_leave.lock().unwrap() = Some(Box::new(then));
    }

    /// The connections whose session quote a scripted TD was asked, in the
    /// order they were opened.
    fn quoted(far: &Far) -> Vec<usize> {
        let seen = far.seen();
        let quotes = seen.into_iter().filter(|(_, what)| what == "quote");
        quotes.map(|(id, _)| id).collect()
    }

    /// The request that waited longest keeps the connection handed to it
    /// at the instant it leaves the line to open one of its own. The
    /// interleaving an audit found on 2026-12-12: A waits before B, both
    /// behind a request that opens a connection. That opening ends, and A
    /// takes the turn to open, looks, and finds no connection. At that
    /// instant a connection is given back, as from another thread, which
    /// hands it to A, the first of the line; then A leaves the line to
    /// open its own. A's request goes out on the connection it was handed,
    /// the TD reads it before B's, and A opens nothing: the one connection
    /// opened after that is B's. Until 2026-12-12 the look and the leave
    /// were two steps: A, as it left, passed the connection on to B, whose
    /// request overtook A's, and A went on to open another, which the TD's
    /// quote limits may refuse and which may fail, though A's caller had
    /// neither left nor run out of time.
    #[tokio::test(start_paused = true)]
    async fn a_request_keeps_the_connection_handed_to_it_as_it_leaves_to_open() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        const TRIALS: usize = 16;
        let identity = TlsIdentity::generate("relay").unwrap();
        for trial in 0..TRIALS {
            let far = Far::new();
            let client = Arc::new(far.client(&identity));
            let until = tokio::time::Instant::now() + LONG;
            let asks = |what: &'static str| {
                let client = client.clone();
                tokio::spawn(async move {
                    let out = client
                        .chat(&chat(what), Some(HandOver::before(until)))
                        .await;
                    out.map(|answer| answer.status.as_u16())
                })
            };
            // A checked connection, in use: given back as A leaves.
            let (in_use, given) = far.pipe(&client, Quote::Honest).await;
            // A request opens a connection, its session quote held back: A
            // and B wait behind it for their turn to open one.
            let first = far.dial(&client, Quote::Honest).await;
            let opens = asks("opens");
            settle().await;
            assert_eq!(quoted(&far), [first], "trial {trial}: the first opening");
            let a = asks("a");
            settle().await;
            let b = asks("b");
            settle().await;
            assert_eq!(
                client.idle.waiting(),
                2,
                "trial {trial}: A and B wait in the line, A first"
            );
            // The one connection that can still be opened, its quote let go.
            let second = far.dial(&client, Quote::Honest).await;
            far.quote(second);
            // The line as the connection is given back, and right after.
            let line = Arc::new((AtomicUsize::new(usize::MAX), AtomicUsize::new(usize::MAX)));
            {
                let (pool, line) = (client.idle.clone(), line.clone());
                at_the_leave(&client, move || {
                    line.0.store(pool.waiting(), SeqCst);
                    pool.put(in_use);
                    line.1.store(pool.waiting(), SeqCst);
                });
            }
            // The first opening ends: its opener has its connection, and A
            // the turn to open.
            far.quote(first);
            settle().await;
            assert_eq!(
                (line.0.load(SeqCst), line.1.load(SeqCst)),
                (2, 1),
                "trial {trial}: A took the turn to open with B behind it in the line, and the \
                 connection given back was handed to A, the first of the line"
            );
            let seen = far.seen();
            let of_a_and_b: Vec<(usize, &str)> = seen
                .iter()
                .filter(|(_, what)| what == "a" || what == "b")
                .map(|(id, what)| (*id, what.as_str()))
                .collect();
            assert_eq!(
                of_a_and_b,
                [(given, "a"), (second, "b")],
                "trial {trial}: A was handed connection {given} as it left the line to open: its \
                 request goes out on it, before B's, and B opens connection {second}; the TD read \
                 {seen:?}"
            );
            assert!(
                seen.contains(&(first, "opens".to_string())),
                "trial {trial}: {seen:?}"
            );
            assert_eq!(
                quoted(&far),
                [first, second],
                "trial {trial}: the connections opened"
            );
            far.answers_all();
            for (who, asked) in [opens, a, b].into_iter().enumerate() {
                let out = tokio::time::timeout(LONG, asked)
                    .await
                    .expect("answered")
                    .unwrap();
                assert_eq!(out, Ok(200), "trial {trial}: request {who}");
            }
            assert_eq!(
                (client.idle.len(), client.idle.waiting()),
                (3, 0),
                "trial {trial}: the three connections free, the line empty"
            );
            assert_eq!(
                far.closed(),
                [] as [usize; 0],
                "trial {trial}: a connection was closed"
            );
        }
    }

    /// SECURITY (the session's stop): a connection handed to a request at
    /// the instant it leaves the line to open its own is not taken by it
    /// once the session has stopped. The turn to open a connection is
    /// held, as by a request that opens one, and A and B wait for it in
    /// the line; the turn is let go and A takes it and finds no
    /// connection; at that instant a connection is given back, which hands
    /// it to A, and a refusal is recorded. A and B get the refusal, the TD
    /// reads nothing, the connection handed to A is closed, and none is
    /// opened. A failure is a request that, leaving the line, takes what
    /// it was handed without a look at the stop.
    #[tokio::test(start_paused = true)]
    async fn a_connection_handed_at_the_leave_is_not_taken_once_the_session_stopped() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let until = tokio::time::Instant::now() + LONG;
        let asks = |what: &'static str| {
            let client = client.clone();
            tokio::spawn(async move {
                let by = Some(HandOver::before(until));
                client.chat(&chat(what), by).await.map(|_| ())
            })
        };
        let (in_use, given) = far.pipe(&client, Quote::Honest).await;
        let turn = client.idle.open_now().await.expect("the turn to open");
        let waits = [asks("a"), asks("b")];
        settle().await;
        assert_eq!(client.idle.waiting(), 2, "A and B wait in the line");
        // A connection that could be opened: it must not be.
        let never = far.dial(&client, Quote::Honest).await;
        far.quote(never);
        {
            let stops = client.clone();
            at_the_leave(&client, move || {
                stops.idle.put(in_use);
                stops.stop_on(&refuse(88, "a connection's quote was refused"));
            });
        }
        drop(turn);
        settle().await;
        assert_eq!(
            client.refusal().map(|r| r.code),
            Some(88),
            "no request took the turn to open"
        );
        for (n, wait) in waits.into_iter().enumerate() {
            assert!(wait.is_finished(), "request {n} still waits after the stop");
            let out = wait.await.unwrap();
            assert!(stopped(&out), "request {n}: {out:?}");
        }
        assert_eq!(
            far.seen(),
            [] as [(usize, String); 0],
            "the TD read a request, or a connection was opened, after the stop"
        );
        assert_eq!(trace(&client), [Mark::Refused], "nothing was handed out");
        let mut closed = far.closed();
        closed.sort_unstable();
        assert_eq!(
            closed,
            [given, never],
            "the connection handed to A is closed, and the one never opened goes with the session"
        );
        assert_eq!((client.idle.len(), client.idle.waiting()), (0, 0));
        assert_eq!(
            client.dialed.lock().unwrap().as_ref().map(|d| d.len()),
            Some(1),
            "a connection was opened after the stop"
        );
    }

    // ── The fifth audit (2026-12-12), its findings 5, 6 and 8 ─────────────

    /// The requests that waited for a connection while a new one was opened
    /// fail with it when it fails, whatever is given back at that instant
    /// (fifth audit, finding 5). A's connection is in use; B opens a new
    /// one, whose session quote fails in the TD (500); C waits behind B. At
    /// the instant B's failure is recorded, A's connection is given back.
    /// C fails as B does, unsent: the TD reads no chat. Until 2026-12-13 C
    /// took the connection given back at its next look, before the count of
    /// failed openings was looked at, and went out on it.
    #[tokio::test(start_paused = true)]
    async fn the_requests_behind_a_failed_opening_fail_whatever_is_given_back_then() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let until = tokio::time::Instant::now() + LONG;
        let asks = |what: &'static str| {
            let client = client.clone();
            tokio::spawn(async move {
                let out = client
                    .chat(&chat(what), Some(HandOver::before(until)))
                    .await;
                out.map(|answer| answer.status.as_u16())
            })
        };
        let (in_use, given) = far.pipe(&client, Quote::Honest).await;
        let broken = far.dial(&client, Quote::Broken).await;
        let b = asks("b");
        settle().await;
        let c = asks("c");
        settle().await;
        assert_eq!(client.idle.waiting(), 1, "C waits behind B's opening");
        {
            let pool = client.idle.clone();
            *client.at_the_failure.lock().unwrap() = Some(Box::new(move || pool.put(in_use)));
        }
        far.quote(broken);
        settle().await;
        let b = tokio::time::timeout(LONG, b)
            .await
            .expect("B answered")
            .unwrap();
        assert!(matches!(b, Err(TdError::Failed(_))), "B: {b:?}");
        assert_eq!(
            far.asked(),
            [] as [String; 0],
            "C went out on connection {given}, given back as B's opening failed"
        );
        let c = tokio::time::timeout(LONG, c)
            .await
            .expect("C answered")
            .unwrap();
        assert!(matches!(c, Err(TdError::Failed(_))), "C: {c:?}");
        assert_eq!(client.idle.len(), 1, "the connection given back is free");
    }

    /// A request that joins the line as a new connection fails keeps its
    /// rank (fifth audit, finding 6): the connection given back next goes to
    /// it, not to a request that came after it; and a request that waited
    /// while that connection was opened fails with it. No turn to open is
    /// handed (the TD's quote limits refused one for 120 s); B opens one out
    /// of the line; C1 waits; B's opening fails; C2 asks at that instant;
    /// then a connection is given back, and D asks. C1 fails, C2 gets the
    /// connection, D waits. Until 2026-12-13 the failure was told by
    /// clearing the whole line after it was counted: a request that joined
    /// between the two was taken out of the line, the connection given back
    /// went to the pool, and D, later, took it.
    #[tokio::test(start_paused = true)]
    async fn a_request_that_joins_the_line_as_an_opening_fails_keeps_its_rank() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = far.client(&identity);
        let (conn, _) = far.pipe(&client, Quote::Honest).await;
        client.refuse_for(std::time::Duration::from_secs(120));
        let pool = &client.idle;
        let b = pool.open_now().await.expect("B's turn to open");
        let mut c1 = Place::of(pool, true);
        assert!(
            matches!(pool.ask(&mut c1, false), Ok(Next::Wait)),
            "C1 waits"
        );
        b.failed();
        let mut c2 = Place::of(pool, true);
        assert!(
            matches!(pool.ask(&mut c2, false), Ok(Next::Wait)),
            "C2 waits"
        );
        pool.put(conn);
        let mut d = Place::of(pool, true);
        assert!(
            matches!(pool.ask(&mut d, false), Ok(Next::Wait)),
            "D, who came after C2, took the connection given back while C2 was in the line"
        );
        assert!(
            matches!(pool.ask(&mut c1, false), Err(TdError::Failed(_))),
            "C1 waited while B's connection was opened, and does not fail with it"
        );
        assert!(
            matches!(pool.ask(&mut c2, false), Ok(Next::Conn(_))),
            "C2 was not handed the connection given back"
        );
    }

    /// SECURITY (the session's stop, fifth audit, finding 8): a request that
    /// has its connection and waits for it to be ready gets the refusal at
    /// the stop, not at its own deadline. The connection's HTTP driver is
    /// held back, so that it is not ready; a new connection's replayed
    /// quote stops the session; the driver stays held. The request ends
    /// with the refusal within a second, its deadline 600 s away, and the
    /// TD reads nothing. Until 2026-12-13 the wait for the connection to be
    /// ready looked at the caller and the clock only: the request held its
    /// connection, and its lane at the relay, until its deadline.
    #[tokio::test(start_paused = true)]
    async fn a_stop_reaches_at_once_a_request_whose_connection_is_not_ready() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let until = tokio::time::Instant::now() + LONG;
        let (conn, _, go) = far.pipe_as(&client, Quote::Honest, true).await;
        client.idle.put(conn);
        let sends = {
            let client = client.clone();
            tokio::spawn(
                async move { client.chat(&chat("c"), Some(HandOver::before(until))).await },
            )
        };
        settle().await;
        assert!(!sends.is_finished(), "its connection is ready");
        let replayed = far.dial(&client, Quote::Replayed).await;
        far.quote(replayed);
        let refused = client.connect_verified().await.unwrap_err();
        assert!(refused.contains("new connection refused"), "{refused}");
        let out = tokio::time::timeout(std::time::Duration::from_secs(1), sends)
            .await
            .expect("still waits for its connection 1 s after the stop")
            .unwrap();
        assert!(stopped(&out), "{out:?}");
        drop(go);
        assert_eq!(far.asked(), [] as [String; 0]);
    }

    // ── The sixth audit (2026-12-13), its findings 2 and 3 ────────────────

    /// A request whose new connection the TD's quote limits refuse is back
    /// in the line, at its own place, in the step that ends its opening
    /// (sixth audit, finding 2). At the pool: C's connection is in use; A
    /// is handed the turn to open and takes it; B waits behind A. A's quote
    /// is refused for 120 s and, before A asks anything again, C's
    /// connection is given back. It is A's: B, asking, still waits, and A
    /// takes it at its next ask. Until 2026-12-13 a request was out of the
    /// line from the refusal of its quote to its next ask: a connection
    /// given back in between went to the request behind it, which
    /// overtook it, and it could then run out of time behind that one.
    #[tokio::test(start_paused = true)]
    async fn a_request_refused_a_quote_is_back_at_its_place_in_the_step_that_refuses_it() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = far.client(&identity);
        let (in_use, _) = far.pipe(&client, Quote::Honest).await;
        let pool = &client.idle;
        let mut a = Place::of(pool, true);
        assert!(
            matches!(pool.ask(&mut a, false), Ok(Next::Turn)),
            "A is handed the turn to open"
        );
        let Ok(Next::Open(opening)) = pool.ask(&mut a, true) else {
            panic!("A takes the turn to open");
        };
        let mut b = Place::of(pool, true);
        assert!(
            matches!(pool.ask(&mut b, false), Ok(Next::Wait)),
            "B waits behind A's opening"
        );
        let busy = TdError::Busy {
            why: "/v2/attestation/session answered 429 Too Many Requests".into(),
            retry_after: Some(120),
        };
        opening.refused(std::time::Duration::from_secs(120), busy);
        pool.put(in_use);
        assert!(
            matches!(pool.ask(&mut b, false), Ok(Next::Wait)),
            "B, who came after A, took the connection given back as A's quote was refused"
        );
        assert!(
            matches!(pool.ask(&mut a, false), Ok(Next::Conn(_))),
            "A was not handed the connection given back"
        );
        assert_eq!(pool.waiting(), 1, "B alone waits the refusal out");
    }

    /// The sixth audit's interleaving for its finding 2, through the
    /// client: A opens a connection, B waits behind it; the TD's quote
    /// limits refuse A's connection (429, `Retry-After: 120`), and at that
    /// instant, before A does anything else, a connection in use is given
    /// back, as from another thread. A's request goes out on it; B still
    /// waits, and goes out on the same connection once A is answered. A
    /// failure is B's request read by the TD before A's.
    #[tokio::test(start_paused = true)]
    async fn a_connection_given_back_as_a_quote_is_refused_goes_to_the_request_refused() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let until = tokio::time::Instant::now() + LONG;
        let asks = |what: &'static str| {
            let client = client.clone();
            tokio::spawn(async move {
                let out = client
                    .chat(&chat(what), Some(HandOver::before(until)))
                    .await;
                out.map(|answer| answer.status.as_u16())
            })
        };
        // The connection in use, the TD's first: given back at the refusal.
        let given = 0;
        let noted = far.gives_back_at_refusals(&client, 1).await;
        let limited = far.dial(&client, Quote::Limited(120)).await;
        let a = asks("a");
        settle().await;
        assert_eq!(quoted(&far), [limited], "A opens a connection");
        let b = asks("b");
        settle().await;
        assert_eq!(client.idle.waiting(), 1, "B waits behind A's opening");
        far.quote(limited);
        settle().await;
        assert_eq!(
            far.asked(),
            ["a"],
            "B overtook A, whose quote was refused as connection {given} was given back; at \
             the refusal: {:?}",
            noted.lock().unwrap()
        );
        assert_eq!(
            *noted.lock().unwrap(),
            [AtARefusal {
                opener: 1,
                oldest: 1,
                handed: Some(1),
                behind: 1
            }]
        );
        assert_eq!(client.idle.waiting(), 1, "B waits the refusal out");
        far.answer(given);
        settle().await;
        assert_eq!(far.asked(), ["a", "b"]);
        far.answer(given);
        for (who, asked) in [("A", a), ("B", b)] {
            let out = tokio::time::timeout(LONG, asked)
                .await
                .expect("answered")
                .unwrap();
            assert_eq!(out, Ok(200), "{who}");
        }
        assert_eq!(quoted(&far), [limited], "a quote asked during the refusal");
    }

    /// SECURITY (the loss of the TD, sixth audit, finding 3): a request
    /// that has its connection and waits for it to be ready ends at the
    /// loss of the TD, as at a stop, not at its own deadline. The
    /// connection's HTTP driver is held back, so that it is not ready; the
    /// TD is lost; the driver stays held. The request ends with the
    /// session's halt at once, its deadline 600 s away, the TD reads
    /// nothing, and its connection is closed, not kept. Until 2026-12-13
    /// that wait ended at a stop only, as the wait for a connection being
    /// opened does: the request held its connection, its lane and its
    /// place at the relay until its deadline, and was then told busy.
    #[tokio::test(start_paused = true)]
    async fn a_loss_of_the_td_reaches_at_once_a_request_whose_connection_is_not_ready() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let until = tokio::time::Instant::now() + LONG;
        let (held, go) = far.gives_held(&client).await;
        let sends = {
            let client = client.clone();
            tokio::spawn(
                async move { client.chat(&chat("c"), Some(HandOver::before(until))).await },
            )
        };
        settle().await;
        assert!(!sends.is_finished(), "its connection is ready");
        assert_eq!(
            (client.idle.len(), client.idle.waiting()),
            (0, 0),
            "the request has the connection"
        );
        let lost_at = tokio::time::Instant::now();
        client.lose();
        let out = tokio::time::timeout(std::time::Duration::from_secs(1), sends)
            .await
            .expect("still waits for its connection 1 s after the loss of the TD")
            .unwrap();
        assert!(stopped(&out), "{out:?}");
        assert!(lost_at.elapsed() < std::time::Duration::from_millis(10));
        drop(go);
        settle().await;
        assert_eq!(far.asked(), [] as [String; 0]);
        assert_eq!(client.idle.len(), 0, "its connection is kept");
        assert_eq!(far.closed(), [held], "its connection is not closed");
        assert_eq!(trace(&client), [Mark::Out, Mark::Lost]);
    }

    /// SECURITY (the loss of the TD, sixth audit, finding 3, at the one
    /// write): the wait of the write itself for its connection to be ready
    /// ends at the loss of the TD too, whoever asks and with no deadline. A
    /// connection whose driver is held back; a request handed to
    /// `send_by`, with no deadline; the TD is lost: the request ends with
    /// the session's halt at once, unsent. Until 2026-12-13 it waited
    /// until the connection was ready, and with a driver that never runs
    /// for ever.
    #[tokio::test(start_paused = true)]
    async fn the_one_write_stops_waiting_for_its_connection_at_a_loss_of_the_td() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let client = Arc::new(TdClient::new(&identity, "td.invalid:443", [7; 32]).unwrap());
        let (ours, _theirs) = tokio::io::duplex(64 * 1024);
        let (go, held) = tokio::sync::oneshot::channel();
        let mut conn = conn_on(&client, ours, Some(held)).await;
        let sends = tokio::spawn(async move {
            let out = conn
                .send_by(post("after"), None, "POST /v1/chat/completions")
                .await;
            (out.map(|_| ()), conn)
        });
        settle().await;
        assert!(!sends.is_finished(), "its connection is ready");
        client.lose();
        let (out, conn) = tokio::time::timeout(std::time::Duration::from_secs(1), sends)
            .await
            .expect("still waits for its connection 1 s after the loss of the TD")
            .unwrap();
        assert_eq!(out, Err(TdError::Stopped));
        assert_eq!(trace(&client), [Mark::Lost]);
        drop((go, conn));
    }

    /// What a loss of the TD does not end: a connection being opened, its
    /// session quote asked, ends with its own outcome, and the request that
    /// opens it gets that outcome, not the loss; the request that waits
    /// behind it in the line is told of the loss at once, as a failure of
    /// the TD. A opens a connection whose quote the TD holds; B waits; the
    /// TD is lost: B fails at once, A goes on; the quote then fails in the
    /// TD (500), and A fails with that. A failure is an opening cut by the
    /// loss before its own outcome is known: its caller is then told of
    /// the loss where the TD's own failure was the answer (the first race
    /// `make ci` found on 2026-12-13).
    #[tokio::test(start_paused = true)]
    async fn a_loss_of_the_td_lets_an_opening_end_with_its_own_outcome() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let until = tokio::time::Instant::now() + LONG;
        let asks = |what: &'static str| {
            let client = client.clone();
            tokio::spawn(async move {
                let by = Some(HandOver::before(until));
                client.chat(&chat(what), by).await.map(|_| ())
            })
        };
        let broken = far.dial(&client, Quote::Broken).await;
        let a = asks("a");
        settle().await;
        assert_eq!(quoted(&far), [broken], "A opens a connection");
        let b = asks("b");
        settle().await;
        assert_eq!(client.idle.waiting(), 1, "B waits behind A's opening");
        client.lose();
        let b = tokio::time::timeout(std::time::Duration::from_secs(1), b)
            .await
            .expect("B still waits in the line 1 s after the loss of the TD")
            .unwrap();
        let lost = "was lost while this request waited";
        assert!(
            matches!(&b, Err(TdError::Failed(why)) if why.contains(lost)),
            "B: {b:?}"
        );
        settle().await;
        assert!(
            !a.is_finished(),
            "the loss of the TD cut an opening whose session quote was asked"
        );
        far.quote(broken);
        let a = tokio::time::timeout(std::time::Duration::from_secs(1), a)
            .await
            .expect("A's opening ends with its quote")
            .unwrap();
        let its_own = "/v2/attestation/session answered 500";
        assert!(
            matches!(&a, Err(TdError::Failed(why)) if why.contains(its_own)),
            "A: {a:?}"
        );
        assert_eq!(far.asked(), [] as [String; 0]);
    }

    // ── The audit of stage 4a, pass 2 ───────────────────────

    /// One half of a loss of the TD, as [`TdClient::lose_out_of_service`]
    /// and [`TdClient::lose`] run them: the halt written, then the pool
    /// closed.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum LossHalf {
        SaysOutOfService,
        ClosesAsOutOfService,
        SaysLost,
        ClosesAsLost,
    }

    /// `half`, run by the client's own function for it.
    pub(crate) fn loss_half(client: &TdClient, half: LossHalf) {
        match half {
            LossHalf::SaysOutOfService => client.says_out_of_service(),
            LossHalf::ClosesAsOutOfService => client.closes_as_out_of_service(),
            LossHalf::SaysLost => client.says_lost(),
            LossHalf::ClosesAsLost => client.closes_as_lost(),
        }
    }

    /// Every order in which a TD said out of service and a TD lost can run
    /// beside each other, on two threads: the four halves, each loss's
    /// first before its second. Six orders.
    pub(crate) fn loss_orders() -> Vec<[LossHalf; 4]> {
        use LossHalf::{ClosesAsLost, ClosesAsOutOfService, SaysLost, SaysOutOfService};
        let halves = [
            SaysOutOfService,
            ClosesAsOutOfService,
            SaysLost,
            ClosesAsLost,
        ];
        let mut orders = Vec::new();
        for a in halves {
            for b in halves {
                for c in halves {
                    for d in halves {
                        let order = [a, b, c, d];
                        let at = |half| order.iter().position(|h| *h == half);
                        if halves.iter().all(|h| order.contains(h))
                            && at(SaysOutOfService) < at(ClosesAsOutOfService)
                            && at(SaysLost) < at(ClosesAsLost)
                        {
                            orders.push(order);
                        }
                    }
                }
            }
        }
        orders
    }

    /// SECURITY (invariant 9 at the relay; audit of stage 4a,
    /// pass 2): once the TD said its model left service, a request that
    /// waits for a connection is told the session's halt, never the failure
    /// of a TD that cannot be reached, whatever else loses that TD and at
    /// whatever point. The relay runs on several threads: the 503
    /// `out_of_service` of one request and the broken connection of another
    /// are handled side by side, each in two steps (the halt written, the
    /// pool closed). In each of the six orders of those four steps: A opens
    /// a connection, whose session quote the TD holds; B waits behind that
    /// opening; the four steps run; B is told the halt at once
    /// ([`TdError::Stopped`]: the relay answers it as a request its caller
    /// may send to another node), and so is A once its connection is
    /// attested; nothing is sent. Until this was fixed, in the three orders
    /// where the pool is closed for the loss first, B kept the failure
    /// that close handed it, and was answered 502, never to come back. A
    /// failure is a request of which nothing was sent told not to send
    /// again, by the order of two threads.
    #[tokio::test(start_paused = true)]
    async fn out_of_service_wins_over_a_loss_of_the_td_in_every_order_of_their_steps() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let orders = loss_orders();
        assert_eq!(orders.len(), 6, "{orders:?}");
        for order in orders {
            let far = Far::new();
            let client = Arc::new(far.client(&identity));
            let until = tokio::time::Instant::now() + LONG;
            let asks = |what: &'static str| {
                let client = client.clone();
                tokio::spawn(async move {
                    let by = Some(HandOver::before(until));
                    client.chat(&chat(what), by).await.map(|_| ())
                })
            };
            let held = far.dial(&client, Quote::Honest).await;
            let a = asks("a");
            settle().await;
            assert_eq!(quoted(&far), [held], "{order:?}: A opens a connection");
            let b = asks("b");
            settle().await;
            assert_eq!(
                client.idle.waiting(),
                1,
                "{order:?}: B waits behind A's opening"
            );
            for half in order {
                loss_half(&client, half);
            }
            let halt = client.halt();
            assert!(halt.lost && halt.out_of_service, "{order:?}: {halt:?}");
            let b = tokio::time::timeout(std::time::Duration::from_secs(1), b)
                .await
                .unwrap_or_else(|_| panic!("{order:?}: B still waits in the line"))
                .unwrap();
            assert_eq!(
                b,
                Err(TdError::Stopped),
                "{order:?}: B, of which nothing was sent"
            );
            far.quote(held);
            let a = tokio::time::timeout(std::time::Duration::from_secs(1), a)
                .await
                .unwrap_or_else(|_| panic!("{order:?}: A's opening does not end"))
                .unwrap();
            assert_eq!(
                a,
                Err(TdError::Stopped),
                "{order:?}: A, once its connection is attested"
            );
            assert_eq!(far.asked(), [] as [String; 0], "{order:?}");
        }
    }

    /// SECURITY (invariant 9 at the relay; audit of stage 4a,
    /// pass 2): the same for the other failure the line is handed, a new
    /// connection that fails. A opens a connection whose session quote the
    /// TD holds; B waits behind it. The TD is said out of service; before
    /// the pool is closed for it, A's quote fails in the TD (500), which
    /// hands B the failure of a new connection. B, of which nothing was
    /// sent, is told the halt; A, whose own exchange failed, has that
    /// failure. A failure is B told a new connection failed, never to come
    /// back, on a TD that had said it serves nothing more.
    #[tokio::test(start_paused = true)]
    async fn a_new_connection_that_fails_once_the_td_said_out_of_service_costs_the_line_the_halt() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let until = tokio::time::Instant::now() + LONG;
        let asks = |what: &'static str| {
            let client = client.clone();
            tokio::spawn(async move {
                let by = Some(HandOver::before(until));
                client.chat(&chat(what), by).await.map(|_| ())
            })
        };
        let broken = far.dial(&client, Quote::Broken).await;
        let a = asks("a");
        settle().await;
        assert_eq!(quoted(&far), [broken], "A opens a connection");
        let b = asks("b");
        settle().await;
        assert_eq!(client.idle.waiting(), 1, "B waits behind A's opening");
        loss_half(&client, LossHalf::SaysOutOfService);
        far.quote(broken);
        let a = tokio::time::timeout(std::time::Duration::from_secs(1), a)
            .await
            .expect("A's opening ends with its quote")
            .unwrap();
        let its_own = "/v2/attestation/session answered 500";
        assert!(
            matches!(&a, Err(TdError::Failed(why)) if why.contains(its_own)),
            "A: {a:?}"
        );
        settle().await;
        loss_half(&client, LossHalf::ClosesAsOutOfService);
        let b = tokio::time::timeout(std::time::Duration::from_secs(1), b)
            .await
            .expect("B still waits in the line")
            .unwrap();
        assert_eq!(b, Err(TdError::Stopped), "B, of which nothing was sent");
        assert_eq!(far.asked(), [] as [String; 0]);
    }

    // ── The seventh audit (2026-12-13), its findings 1 and 4 ──────────────

    /// The line goes on when a quote refusal's wait ends, whoever is still
    /// in it (seventh audit, finding 1). A opens a connection and B waits
    /// behind it; the TD's quote limits refuse A's connection (429,
    /// `Retry-After: 1`); a connection in use is given back at that
    /// instant, which A takes for a request the TD holds, as a long stream
    /// is held. B is alone in the line, and nothing else happens in the
    /// pool. One second after the refusal B is handed the turn to open and
    /// asks its own connection's session quote; attested, its request goes
    /// out. Until 2026-12-13 the wait of a refusal was timed by the
    /// requests themselves, and only by one that asked once the refusal was
    /// recorded: B, who waited before it, slept until its own deadline,
    /// with a TD that could have served it, and was told busy.
    #[tokio::test(start_paused = true)]
    async fn the_line_goes_on_when_a_refusals_wait_ends_whoever_is_left_in_it() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let until = tokio::time::Instant::now() + LONG;
        let asks = |what: &'static str| {
            let client = client.clone();
            tokio::spawn(async move {
                let out = client
                    .chat(&chat(what), Some(HandOver::before(until)))
                    .await;
                out.map(|answer| answer.status.as_u16())
            })
        };
        // The connection in use, the TD's first: given back at the refusal.
        let given = 0;
        let noted = far.gives_back_at_refusals(&client, 1).await;
        let limited = far.dial(&client, Quote::Limited(1)).await;
        let second = far.dial(&client, Quote::Honest).await;
        let a = asks("a");
        settle().await;
        let b = asks("b");
        settle().await;
        assert_eq!(client.idle.waiting(), 1, "B waits behind A's opening");
        let refused_at = tokio::time::Instant::now();
        far.quote(limited);
        settle().await;
        assert_eq!(far.seen().last(), Some(&(given, "a".to_string())));
        assert_eq!(
            noted.lock().unwrap().len(),
            1,
            "A took the connection given back"
        );
        assert_eq!(quoted(&far), [limited], "a quote asked during the refusal");
        // A second and a little more: nothing else happens in the pool.
        tokio::time::sleep(std::time::Duration::from_millis(1100)).await;
        settle().await;
        assert_eq!(
            quoted(&far),
            [limited, second],
            "B, alone in the line, was not handed the turn to open {:?} after a refusal of 1 s",
            refused_at.elapsed()
        );
        far.quote(second);
        settle().await;
        assert_eq!(far.asked(), ["a", "b"]);
        assert!(refused_at.elapsed() < std::time::Duration::from_secs(2));
        far.answers_all();
        for (who, asked) in [("A", a), ("B", b)] {
            let out = tokio::time::timeout(LONG, asked)
                .await
                .expect("answered")
                .unwrap();
            assert_eq!(out, Ok(200), "{who}");
        }
    }

    /// SECURITY (the loss of the TD, seventh audit, finding 4): a request
    /// whose own time runs out while the connection it opens is still
    /// being attested, on a session that lost its TD meanwhile, ends with
    /// the session's halt, not as one that ran out of time. A opens a
    /// connection whose session quote the TD holds; the TD is lost, and the
    /// opening goes on, as an opening does; A's deadline comes first. A
    /// failure is A told that its wait ran out: at the relay that is the
    /// busy 503, `Retry-After: 5`, for a session that is over.
    #[tokio::test(start_paused = true)]
    async fn a_request_out_of_time_in_its_opening_after_a_loss_ends_with_the_loss() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let held = far.dial(&client, Quote::Honest).await;
        let until = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
        let a = {
            let client = client.clone();
            tokio::spawn(async move {
                let by = Some(HandOver::before(until));
                client.chat(&chat("a"), by).await.map(|_| ())
            })
        };
        settle().await;
        assert_eq!(quoted(&far), [held], "A opens a connection");
        client.lose();
        settle().await;
        assert!(!a.is_finished(), "the loss cut an opening under way");
        let out = tokio::time::timeout(std::time::Duration::from_secs(31), a)
            .await
            .expect("A ends at its own deadline")
            .unwrap();
        assert_eq!(
            out,
            Err(TdError::Stopped),
            "its wait ran out on a lost session"
        );
        // Without a loss, the same request is late, and only late.
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        far.dial(&client, Quote::Honest).await;
        let until = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
        let by = Some(HandOver::before(until));
        assert_eq!(
            client.chat(&chat("a"), by).await.map(|_| ()),
            Err(TdError::Late)
        );
    }

    /// SECURITY (I1, the one write): the call that hands a request to a
    /// connection looks at the session's stop itself, whatever else did.
    /// A connection ready, its driver not tied to the stop (as a driver
    /// that had not yet run since the stop): the session stops, then the
    /// request is handed to `send_by` directly, past every wait. It gets
    /// the stop, and the TD reads nothing. A failure is a write that relies
    /// on the waits before it, which another thread can pass the instant
    /// before the stop.
    #[tokio::test(start_paused = true)]
    async fn the_one_write_looks_at_the_stop_whatever_came_before() {
        use tokio::io::AsyncReadExt as _;
        let identity = TlsIdentity::generate("relay").unwrap();
        let client = TdClient::new(&identity, "td.invalid:443", [7; 32]).unwrap();
        let (mut conn, mut theirs) = raw_conn(&client).await;
        settle().await;
        client.stop_with(Stopped::Operator);
        let out = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            conn.send_by(post("after"), None, "POST /v1/chat/completions"),
        )
        .await
        .expect("handed over after the stop: it waits for an answer");
        assert!(matches!(out, Err(TdError::Stopped)), "{out:?}");
        drop(conn);
        let mut seen = Vec::new();
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            theirs.read_to_end(&mut seen),
        )
        .await
        .expect("the pipe closes")
        .unwrap();
        assert!(
            seen.is_empty(),
            "{} bytes reached the TD after the stop",
            seen.len()
        );
    }

    /// A connection of `client`'s session over an in-memory pipe, the TD's
    /// end returned, its driver not tied to the stop (as a driver that had
    /// not yet run since the stop), outside the pool.
    async fn raw_conn(client: &TdClient) -> (Conn, tokio::io::DuplexStream) {
        let (ours, theirs) = tokio::io::duplex(64 * 1024);
        let (send, driver) =
            hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(ours))
                .await
                .unwrap();
        let task = tokio::spawn(async move {
            let _ = driver.await;
        })
        .abort_handle();
        let conn = Conn {
            send,
            exporter: EXPORTER,
            task,
            stop: client.stop.clone(),
        };
        (conn, theirs)
    }

    /// A chat request to the TD, its question `what`.
    fn post(what: &str) -> axum::http::Request<axum::body::Body> {
        axum::http::Request::post("/v1/chat/completions")
            .header(axum::http::header::HOST, "td.invalid:443")
            .body(axum::body::Body::from(chat(what).to_string()))
            .unwrap()
    }

    /// Holds the request's own thread at `at` of the one write until `go`
    /// is sent, after telling `there`.
    fn hold_at(
        client: &TdClient,
        at: AtTheWrite,
        there: std::sync::mpsc::Sender<()>,
        go: std::sync::mpsc::Receiver<()>,
    ) {
        let (there, go) = (std::sync::Mutex::new(there), std::sync::Mutex::new(go));
        *client.stop.at_the_write.lock().unwrap() = Some(Arc::new(move |now| {
            if now == at {
                there.lock().unwrap().send(()).unwrap();
                go.lock()
                    .unwrap()
                    .recv_timeout(std::time::Duration::from_secs(20))
                    .expect("let go within 20 s");
            }
        }));
    }

    /// SECURITY (I1, the one write, across threads): a request past every
    /// wait of its own, on one thread, and the session stopped from another
    /// thread before it looks at the stop: the write's own look is all that
    /// stands between it and the TD. Held there by the test hook, the
    /// request is let go once the stop is recorded: it gets the stop, the
    /// TD reads nothing, and nothing was handed out after the stop. A
    /// failure is a write that relies on the waits before it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stop_from_another_thread_past_every_wait_is_seen_by_the_write() {
        use tokio::io::AsyncReadExt as _;
        let identity = TlsIdentity::generate("relay").unwrap();
        let client = Arc::new(TdClient::new(&identity, "td.invalid:443", [7; 32]).unwrap());
        let (mut conn, mut theirs) = raw_conn(&client).await;
        let (there, looks) = std::sync::mpsc::channel();
        let (go, gone) = std::sync::mpsc::channel();
        hold_at(&client, AtTheWrite::Looks, there, gone);
        let sends = tokio::spawn(async move {
            let out = conn
                .send_by(post("after"), None, "POST /v1/chat/completions")
                .await;
            (out, conn)
        });
        tokio::task::spawn_blocking(move || looks.recv_timeout(std::time::Duration::from_secs(5)))
            .await
            .unwrap()
            .expect("the request past its waits, at its look");
        let stopper = {
            let client = client.clone();
            std::thread::spawn(move || client.stop_with(Stopped::Operator))
        };
        stopper.join().unwrap();
        go.send(()).unwrap();
        let (out, conn) = tokio::time::timeout(std::time::Duration::from_secs(5), sends)
            .await
            .expect("handed over after the stop: it waits for an answer")
            .unwrap();
        assert!(matches!(out, Err(TdError::Stopped)), "{out:?}");
        assert_eq!(trace(&client), [Mark::Refused]);
        drop(conn);
        let mut seen = Vec::new();
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            theirs.read_to_end(&mut seen),
        )
        .await
        .expect("the pipe closes")
        .unwrap();
        assert!(
            seen.is_empty(),
            "{} bytes reached the TD after the stop",
            seen.len()
        );
    }

    /// SECURITY (I1, the look and the write under one read of the stop):
    /// a request that looked at the stop and found none, held by the test
    /// hook between its look and its write, and a stop from another thread
    /// meanwhile: the stop waits for the write, 300 ms and more, and is
    /// recorded after it (the trace: the request handed over, then the
    /// stop). The request reaches the TD, handed over before the stop. A failure is a stop recorded between a look and the write
    /// it allowed: a request sent after the stop.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stop_from_another_thread_waits_for_the_write_it_did_not_precede() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        use tokio::io::AsyncReadExt as _;
        let identity = TlsIdentity::generate("relay").unwrap();
        let client = Arc::new(TdClient::new(&identity, "td.invalid:443", [7; 32]).unwrap());
        let (mut conn, mut theirs) = raw_conn(&client).await;
        let (there, writes) = std::sync::mpsc::channel();
        let (go, gone) = std::sync::mpsc::channel();
        hold_at(&client, AtTheWrite::Writes, there, gone);
        let sends = tokio::spawn(async move {
            let _ = conn
                .send_by(post("before"), None, "POST /v1/chat/completions")
                .await;
        });
        tokio::task::spawn_blocking(move || writes.recv_timeout(std::time::Duration::from_secs(5)))
            .await
            .unwrap()
            .expect("the request past its look, at its write");
        let stopped = Arc::new(AtomicBool::new(false));
        let stopper = {
            let (client, stopped) = (client.clone(), stopped.clone());
            std::thread::spawn(move || {
                client.stop_with(Stopped::Operator);
                stopped.store(true, SeqCst);
            })
        };
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert!(
            !stopped.load(SeqCst),
            "the stop was recorded between the look and the write"
        );
        go.send(()).unwrap();
        tokio::task::spawn_blocking(move || stopper.join().unwrap())
            .await
            .unwrap();
        assert_eq!(trace(&client), [Mark::Sent, Mark::Refused]);
        let mut seen = [0u8; 25];
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            theirs.read_exact(&mut seen),
        )
        .await
        .expect("the request reaches the TD")
        .unwrap();
        assert_eq!(&seen, b"POST /v1/chat/completions");
        sends.abort();
    }

    /// The three exchanges that are not a caller's request, each overtaken
    /// by the session's stop at its one write (held there by the test hook,
    /// the stop made from another thread): a new connection's session quote
    /// (a chat that opens one), the SDK's `GET /v2/e2e/key` and a carried
    /// exchange of the model owner. Each ends with the stop itself,
    /// `TdError::Stopped`, as a request does, and nothing is sent. A failure
    /// is the stop read back from its own text as another failure: a caller
    /// behind it is then told of a failure of the TD, not of the stop; one
    /// such opening failed a run of `make ci`, in
    /// `the_line_and_the_stop_hold_with_callers_on_several_threads`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_exchange_overtaken_by_the_stop_ends_with_the_stop() {
        let identity = TlsIdentity::generate("relay").unwrap();
        for kind in ["session quote", "e2e key", "carried"] {
            let far = Far::new();
            let client = Arc::new(far.client(&identity));
            match kind {
                "carried" => {
                    let (conn, _) = far.pipe(&client, Quote::Honest).await;
                    client.idle.put(conn);
                }
                _ => {
                    far.dial(&client, Quote::Honest).await;
                }
            }
            let (there, looks) = std::sync::mpsc::channel();
            let (go, gone) = std::sync::mpsc::channel();
            hold_at(&client, AtTheWrite::Looks, there, gone);
            let asks = {
                let client = client.clone();
                tokio::spawn(async move {
                    match kind {
                        "session quote" => client.chat(&chat("a"), None).await.map(|_| ()),
                        "e2e key" => {
                            let by = HandOver::before(tokio::time::Instant::now() + LONG);
                            client.e2e_key(&[1; 32], by).await.map(|_| ())
                        }
                        _ => {
                            let by = HandOver::before(tokio::time::Instant::now() + LONG);
                            let key = hyper::body::Bytes::from_static(b"{}");
                            client.carry_model_key(key, by).await.map(|_| ())
                        }
                    }
                })
            };
            tokio::task::spawn_blocking(move || {
                looks.recv_timeout(std::time::Duration::from_secs(5))
            })
            .await
            .unwrap()
            .unwrap_or_else(|_| panic!("{kind}: at its write within 5 s"));
            let stopper = {
                let client = client.clone();
                std::thread::spawn(move || client.stop_with(Stopped::Operator))
            };
            stopper.join().unwrap();
            go.send(()).unwrap();
            let out = tokio::time::timeout(std::time::Duration::from_secs(5), asks)
                .await
                .unwrap_or_else(|_| panic!("{kind}: still waits 5 s after the stop"))
                .unwrap();
            assert!(stopped(&out), "{kind}: {out:?}");
            assert!(
                !trace(&client).contains(&Mark::Sent),
                "{kind}: sent after the stop"
            );
        }
    }

    /// SECURITY (I1, the one wait): every wait of a request ends at the
    /// stop by itself, whatever it waits for: a wait for what never comes,
    /// with no deadline, ends the instant the session stops, and so does
    /// one whose caller and deadline are far. A failure is a wait that ends
    /// at a stop only when something else wakes it.
    #[tokio::test(start_paused = true)]
    async fn the_one_wait_ends_at_the_stop_by_itself() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let client = Arc::new(TdClient::new(&identity, "td.invalid:443", [7; 32]).unwrap());
        let caller = crate::server::Caller::default();
        let far = tokio::time::Instant::now() + LONG;
        let waits = {
            let (client, caller) = (client.clone(), caller.clone());
            tokio::spawn(async move {
                let by = Some(HandOver::before(far).asked_by(Some(&caller)));
                let none = client.awaits(None, std::future::pending::<()>());
                let some = client.awaits(by, std::future::pending::<()>());
                tokio::join!(none, some)
            })
        };
        settle().await;
        assert!(!waits.is_finished());
        let stopped_at = tokio::time::Instant::now();
        client.stop_with(Stopped::Operator);
        let (none, some) = tokio::time::timeout(std::time::Duration::from_secs(1), waits)
            .await
            .expect("a wait outlived the stop")
            .unwrap();
        assert_eq!((none, some), (Err(TdError::Stopped), Err(TdError::Stopped)));
        assert!(stopped_at.elapsed() < std::time::Duration::from_millis(10));
    }

    /// The first refusal stands: a second one neither replaces it nor is
    /// recorded.
    #[test]
    fn the_first_refusal_of_a_session_stands() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let client = TdClient::new(&identity, "td.invalid:443", [7; 32]).unwrap();
        assert_eq!(client.refusal().map(|r| r.code), None);
        client.stop_on(&refuse(88, "the first"));
        client.stop_on(&refuse(65, "another"));
        let stands = client.refusal().expect("stopped");
        assert_eq!((stands.code, stands.reason.as_str()), (88, "the first"));
        assert_eq!(trace(&client), [Mark::Refused]);
    }

    /// Every request to the TD goes through one call, in
    /// [`Conn::send_by`], after its look at the session's stop and with no
    /// `.await` between the two: this file hands a request to hyper in one
    /// place. A second call anywhere in it would be a way to the TD that
    /// the stop does not guard, whatever the tests above say of the first.
    #[test]
    fn a_request_reaches_the_td_through_one_call_after_a_look_at_the_stop() {
        let source = include_str!("remote_verify.rs");
        // Written in two halves: this test is in the file it reads.
        let call = ["self.send.send", "_request(req)"].concat();
        let hands_over = ["send", "_request("].concat();
        let look = ["let halt = stop.", "gate();"].concat();
        let calls: Vec<&str> = source
            .lines()
            .filter(|line| line.contains(&hands_over) && !line.trim_start().starts_with("//"))
            .map(str::trim)
            .collect();
        assert_eq!(
            calls,
            [call.as_str()],
            "the calls that hand a request to hyper"
        );
        let at = source.find(&call).expect("the call");
        let before = &source[..at];
        let send_by = before.rfind("async fn send_by(").expect("Conn::send_by");
        let looked = before
            .rfind(&look)
            .expect("a look at the stop before the call");
        assert!(send_by < looked, "the look at the stop is not in send_by");
        assert!(
            !before[looked..].contains(".await"),
            "an await between the look at the stop and the call"
        );
        assert!(
            before[looked..].contains("by.refused()"),
            "the look at the caller and the clock is no longer between them"
        );
        assert!(
            before[looked..].contains("halt.halted()"),
            "the stop read is not looked at before the call"
        );
    }

    /// How a drawn caller asks.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Asks {
        Chat,
        Stream,
        Sealed,
        /// One of the model owner's routes: waited for and handed over as
        /// a chat is, its answer carried as it came.
        Carried,
        /// One of the relay's own exchanges: no deadline, and a quote
        /// refusal is its answer.
        Unbound,
    }

    /// One request of `client` as `how` says, its text `what`: sent, and
    /// its answer read whole, a stream's connection given back.
    async fn asks_as(
        client: &TdClient,
        how: Asks,
        what: String,
        until: tokio::time::Instant,
    ) -> Result<(), TdError> {
        let by = Some(HandOver::before(until));
        match how {
            Asks::Chat => client.chat(&chat(&what), by).await.map(|_| ()),
            Asks::Stream => match client.chat_stream(&chat(&what), LONG, by).await? {
                ChatStream::Status(_) => Ok(()),
                ChatStream::Open { mut body, .. } => {
                    while let Ok(Some(_)) = body.next_bytes().await {}
                    body.keep();
                    Ok(())
                }
            },
            Asks::Sealed => client
                .e2e_chat(what.into_bytes().into(), by)
                .await
                .map(|_| ()),
            Asks::Carried => client
                .carry_model_key(what.into_bytes().into(), HandOver::before(until))
                .await
                .map(|_| ()),
            Asks::Unbound => client
                .request(
                    axum::http::Method::POST,
                    "/v2/model-key",
                    Some(what.into_bytes()),
                    REQUEST_TIMEOUT,
                )
                .await
                .map(|_| ()),
        }
    }

    /// The line for a connection over drawn schedules: 1 to 3 connections
    /// to the TD and none to be opened (its quote limits refuse for longer
    /// than the schedule); callers that come one at a time, whole chats,
    /// streams and sealed requests, some asking again the instant they are
    /// answered; answers of the TD in a drawn order; callers who give up,
    /// in the line or with their request at the TD, which closes its
    /// connection; and up to two more connections given back by hand, half
    /// of them at the instant the first request of the line gives up, which
    /// was handed the connection and passes it on. After every step the TD
    /// has read exactly the requests a first-come-first-served line gives a
    /// connection to, in that order: a request goes at once only when a
    /// connection is free and no request waits, and each connection given
    /// back goes to the one that waited longest. At the end every caller
    /// who stayed is answered, the free connections are the ones not
    /// closed, and the line is empty. A failure prints its seed.
    #[tokio::test(start_paused = true)]
    async fn the_line_for_a_connection_is_first_come_first_served_over_drawn_schedules() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Is {
            InLine,
            AtTheTd,
            Done,
            Left,
        }
        struct Caller {
            task: tokio::task::JoinHandle<Result<(), TdError>>,
            /// Its request now, and how many it still asks after it.
            what: String,
            again: usize,
            is: Is,
        }
        let cases = 96 * crate::prop_kit_tests::deep();
        let identity = TlsIdentity::generate("relay").unwrap();
        for seed in 0..cases as u64 {
            let mut rng = crate::prop_kit_tests::Rng::new(0xB5_1605_F1F0 + seed);
            let far = Far::new();
            let client = Arc::new(far.client(&identity));
            client.refuse_for(LONG * 4);
            let until = tokio::time::Instant::now() + LONG * 2;
            let mut conns = rng.between(1, 3);
            for _ in 0..conns {
                let (conn, _) = far.pipe(&client, Quote::Honest).await;
                client.idle.put(conn);
            }
            let mut spare = Vec::new();
            for _ in 0..rng.below(3) {
                spare.push(far.pipe(&client, Quote::Honest).await.0);
            }
            // The model: the free connections, the line, what the TD read.
            let mut free = conns;
            let mut closed = 0;
            let mut line: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
            let mut read: Vec<String> = Vec::new();
            let mut callers: Vec<Caller> = Vec::new();
            let steps = rng.between(12, 40);
            let mut log = Vec::new();
            // A request `what` of caller `who` comes: at once on a free
            // connection when none waits, else last in the line.
            fn comes(
                who: usize,
                what: &str,
                free: &mut usize,
                line: &mut std::collections::VecDeque<usize>,
                read: &mut Vec<String>,
            ) -> Is {
                if *free > 0 && line.is_empty() {
                    *free -= 1;
                    read.push(what.to_string());
                    Is::AtTheTd
                } else {
                    line.push_back(who);
                    Is::InLine
                }
            }
            for step in 0..steps + 200 {
                let draining = step >= steps;
                let at_the_td: Vec<usize> = (0..callers.len())
                    .filter(|c| callers[*c].is == Is::AtTheTd)
                    .collect();
                if draining && at_the_td.is_empty() {
                    break;
                }
                let draw = if draining { 50 } else { rng.below(100) };
                if draw < 45 || (at_the_td.is_empty() && draw < 85) {
                    // A caller comes.
                    let how = *rng.pick(&[Asks::Chat, Asks::Chat, Asks::Stream, Asks::Sealed]);
                    let again = if rng.chance(1, 4) {
                        rng.between(1, 3)
                    } else {
                        0
                    };
                    let who = callers.len();
                    let what = format!("{who}.0");
                    log.push(format!("{what} comes ({how:?}, {again} more)"));
                    let task = {
                        let client = client.clone();
                        tokio::spawn(async move {
                            for n in 0..=again {
                                asks_as(&client, how, format!("{who}.{n}"), until).await?;
                            }
                            Ok(())
                        })
                    };
                    let is = comes(who, &what, &mut free, &mut line, &mut read);
                    callers.push(Caller {
                        task,
                        what,
                        again,
                        is,
                    });
                } else if draw < 85 {
                    // The TD answers one of the requests it holds: its
                    // connection goes to the one that waited longest, and
                    // a caller that asks again comes after that.
                    let who = *rng.pick(&at_the_td);
                    let what = callers[who].what.clone();
                    let on = far.seen().iter().find(|(_, w)| *w == what).unwrap().0;
                    log.push(format!("{what} answered on connection {on}"));
                    far.answer(on);
                    match line.pop_front() {
                        Some(next) => {
                            callers[next].is = Is::AtTheTd;
                            read.push(callers[next].what.clone());
                        }
                        None => free += 1,
                    }
                    if callers[who].again == 0 {
                        callers[who].is = Is::Done;
                    } else {
                        callers[who].again -= 1;
                        let n: usize = what.split_once('.').unwrap().1.parse().unwrap();
                        callers[who].what = format!("{who}.{}", n + 1);
                        let what = callers[who].what.clone();
                        callers[who].is = comes(who, &what, &mut free, &mut line, &mut read);
                    }
                } else if draw < 92 && !spare.is_empty() {
                    // A connection is given back by hand: to the first of
                    // the line, which, one time in two, gives up at that
                    // very instant, the connection in its hands.
                    conns += 1;
                    client.idle.put(spare.pop().expect("a spare connection"));
                    if let Some(first) = line.front().copied().filter(|_| rng.chance(1, 2)) {
                        log.push(format!(
                            "a connection given back as {} leaves",
                            callers[first].what
                        ));
                        callers[first].task.abort();
                        callers[first].is = Is::Left;
                        line.pop_front();
                    } else {
                        log.push("a connection given back".to_string());
                    }
                    match line.pop_front() {
                        Some(next) => {
                            callers[next].is = Is::AtTheTd;
                            read.push(callers[next].what.clone());
                        }
                        None => free += 1,
                    }
                } else if !callers.is_empty() {
                    // A caller gives up, wherever it is.
                    let who = rng.below(callers.len());
                    log.push(format!(
                        "{} leaves ({:?})",
                        callers[who].what, callers[who].is
                    ));
                    callers[who].task.abort();
                    match callers[who].is {
                        Is::InLine => line.retain(|c| *c != who),
                        Is::AtTheTd => closed += 1,
                        Is::Done | Is::Left => {}
                    }
                    if callers[who].is != Is::Done {
                        callers[who].is = Is::Left;
                    }
                }
                settle().await;
                assert_eq!(
                    far.asked(),
                    read,
                    "seed {seed}, step {step}: the TD read the requests in another order than a \
                     first-come-first-served line gives; {log:#?}"
                );
                assert_eq!(
                    client.idle.waiting(),
                    line.len(),
                    "seed {seed}, step {step}: the line; {log:#?}"
                );
            }
            // Callers still in the line have no connection left to wait
            // for: each ends at its own deadline, unsent.
            if !line.is_empty() {
                assert_eq!(
                    (free, closed),
                    (0, conns),
                    "seed {seed}: requests wait beside a connection; {log:#?}"
                );
                tokio::time::sleep(LONG * 2).await;
                line.clear();
            }
            // The TD's ends of the connections their callers left see them
            // closed once their held answers are let go.
            far.answers_all();
            settle().await;
            assert_eq!(far.asked(), read, "seed {seed}: at the end; {log:#?}");
            for (who, caller) in callers.into_iter().enumerate() {
                assert!(
                    caller.task.is_finished(),
                    "seed {seed}: caller {who} still waits"
                );
                match (caller.is, caller.task.await) {
                    (Is::Done, Ok(out)) => assert_eq!(out, Ok(()), "seed {seed}: caller {who}"),
                    (Is::InLine, Ok(out)) => {
                        assert_eq!(out, Err(TdError::Late), "seed {seed}: caller {who}");
                    }
                    (Is::Left, Err(gone)) => assert!(gone.is_cancelled(), "seed {seed}"),
                    (Is::Left, Ok(_)) => {}
                    (is, out) => panic!("seed {seed}: caller {who} is {is:?} and ended {out:?}"),
                }
            }
            assert_eq!(
                (client.idle.len(), client.idle.waiting()),
                (conns - closed, 0),
                "seed {seed}: the free connections and the line at the end; {log:#?}"
            );
            assert_eq!(free, conns - closed, "seed {seed}: the model's own count");
            assert_eq!(
                far.closed().len(),
                closed,
                "seed {seed}: connections closed"
            );
            assert!(!trace(&client).contains(&Mark::Refused));
        }
    }

    /// The line for a connection through openings, over drawn schedules:
    /// 0 to 2 connections to the TD at first, and the TD lets every
    /// request that finds none open its own, one at a time, each new
    /// connection's session quote held back until a drawn instant. Callers
    /// come one at a time, whole chats, streams, sealed requests and the
    /// model owner's, some asking again the instant they are answered;
    /// the TD answers in a drawn order; callers give up, in the line,
    /// while they open a connection, or with their request at the TD;
    /// connections are given back by hand, some of them at the very
    /// instant a request that has its turn to open, and found no
    /// connection, is about to leave the line, which hands the connection
    /// to the first of the line. After every step the TD has read exactly
    /// the requests a first-come-first-served line gives a connection to,
    /// in that order, and has been asked exactly the session quotes of the
    /// connections that line opens: a request that leaves the line to open
    /// takes the connection handed to it by then and opens nothing; a
    /// connection given back or just opened goes to the request that
    /// waited longest, its opener when it is that one; a request that
    /// comes goes at once only when a connection is free and none waits.
    /// At the end every caller who stayed is answered, the line is empty,
    /// and the connections closed are those of the callers who left. The
    /// schedules must hand a connection to a leaving request with another
    /// behind it in the line more than a few times. A failure prints its
    /// seed.
    #[tokio::test(start_paused = true)]
    async fn the_line_holds_through_openings_over_drawn_schedules() {
        use std::collections::{BTreeMap, VecDeque};
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Is {
            InLine,
            Opens,
            AtTheTd,
            Done,
            Left,
        }
        struct Caller {
            task: tokio::task::JoinHandle<Result<(), TdError>>,
            /// Its request now, and how many it still asks after it.
            what: String,
            again: usize,
            is: Is,
            /// The place of its request in the line: the order it first
            /// waited in.
            place: u64,
        }
        /// What a first-come-first-served line does, one connection opened
        /// at a time.
        #[derive(Default)]
        struct Model {
            free: usize,
            /// The requests in the line, by their place.
            line: BTreeMap<u64, usize>,
            /// The requests that wait for the turn to open a connection, in
            /// the order they asked for it.
            turn: VecDeque<usize>,
            /// The request that has that turn, and the connection it opens.
            opens: Option<(usize, usize)>,
            /// The connections the client opens next, in that order.
            dialed: VecDeque<usize>,
            places: u64,
            /// The requests the TD read, and the session quotes it was asked.
            read: Vec<String>,
            quotes: usize,
            closed: usize,
            /// A connection is given back at the instant the next request
            /// is about to leave the line to open.
            armed: bool,
            /// How often that connection found another request behind the
            /// one that left.
            with_one_behind: usize,
        }
        impl Model {
            /// `who` is given a connection: its request goes to the TD.
            fn takes(&mut self, callers: &mut [Caller], who: usize) {
                self.line.remove(&callers[who].place);
                self.turn.retain(|waits| *waits != who);
                callers[who].is = Is::AtTheTd;
                self.read.push(callers[who].what.clone());
            }
            /// A connection is free: to the first of the line, if any.
            fn given_back(&mut self, callers: &mut [Caller]) {
                match self.line.first_key_value().map(|(_, who)| *who) {
                    Some(first) => self.takes(callers, first),
                    None => self.free += 1,
                }
            }
            /// A request of `who` comes: at once on a free connection when
            /// none waits, else last in the line and for the turn to open.
            fn comes(&mut self, callers: &mut [Caller], who: usize) {
                if self.free > 0 && self.line.is_empty() {
                    self.free -= 1;
                    callers[who].is = Is::AtTheTd;
                    self.read.push(callers[who].what.clone());
                    return;
                }
                self.places += 1;
                callers[who].place = self.places;
                callers[who].is = Is::InLine;
                self.line.insert(self.places, who);
                self.turn.push_back(who);
                self.turn_passes(callers);
            }
            /// The turn to open is free: the first that asked for it takes
            /// it, in the line and with no connection, and leaves the line
            /// to open one, unless it is handed one at that instant.
            fn turn_passes(&mut self, callers: &mut [Caller]) {
                while self.opens.is_none() {
                    let Some(who) = self.turn.pop_front() else {
                        break;
                    };
                    if self.armed {
                        self.armed = false;
                        self.with_one_behind += usize::from(self.line.len() > 1);
                        self.given_back(callers);
                        if callers[who].is == Is::AtTheTd {
                            // It has a connection: it opens none.
                            continue;
                        }
                    }
                    self.line.remove(&callers[who].place);
                    callers[who].is = Is::Opens;
                    let opened = self.dialed.pop_front().expect("a connection to open");
                    self.opens = Some((who, opened));
                    self.quotes += 1;
                }
            }
            /// The connection being opened passed its check: its opener is
            /// back in the line at its place, and the connection goes to the
            /// first of the line. An opener left without it asks for the
            /// turn again, last.
            fn opened(&mut self, callers: &mut [Caller]) {
                let (who, _) = self.opens.take().expect("an opening");
                callers[who].is = Is::InLine;
                self.line.insert(callers[who].place, who);
                self.given_back(callers);
                if callers[who].is == Is::InLine {
                    self.turn.push_back(who);
                }
                self.turn_passes(callers);
            }
            /// The caller `who` gives up, wherever its request is.
            fn leaves(&mut self, callers: &mut [Caller], who: usize) {
                match callers[who].is {
                    Is::InLine => {
                        self.line.remove(&callers[who].place);
                        self.turn.retain(|waits| *waits != who);
                    }
                    // The connection it opened is closed, unchecked.
                    Is::Opens => {
                        self.opens = None;
                        self.closed += 1;
                    }
                    Is::AtTheTd => self.closed += 1,
                    Is::Done | Is::Left => {}
                }
                if callers[who].is != Is::Done {
                    callers[who].is = Is::Left;
                }
                self.turn_passes(callers);
            }
        }
        let cases = 96 * crate::prop_kit_tests::deep();
        let identity = TlsIdentity::generate("relay").unwrap();
        let mut with_one_behind = 0;
        for seed in 0..cases as u64 {
            let mut rng = crate::prop_kit_tests::Rng::new(0xB6_1605_09E0 + seed);
            let far = Far::new();
            let client = Arc::new(far.client(&identity));
            let until = tokio::time::Instant::now() + LONG * 2;
            let mut model = Model::default();
            for _ in 0..rng.below(3) {
                let (conn, _) = far.pipe(&client, Quote::Honest).await;
                client.idle.put(conn);
                model.free += 1;
            }
            let mut spare = Vec::new();
            for _ in 0..rng.between(1, 4) {
                spare.push(far.pipe(&client, Quote::Honest).await.0);
            }
            let mut callers: Vec<Caller> = Vec::new();
            let steps = rng.between(12, 40);
            let mut log = Vec::new();
            for step in 0..steps + 400 {
                // Three connections ahead of the client's next opening.
                while client.dialed.lock().unwrap().as_ref().map(|d| d.len()) < Some(3) {
                    model
                        .dialed
                        .push_back(far.dial(&client, Quote::Honest).await);
                }
                let draining = step >= steps;
                let at_the_td: Vec<usize> = (0..callers.len())
                    .filter(|c| callers[*c].is == Is::AtTheTd)
                    .collect();
                if draining && at_the_td.is_empty() && model.opens.is_none() {
                    break;
                }
                let draw = match (draining, model.opens.is_some()) {
                    (false, _) => rng.below(100),
                    (true, true) if at_the_td.is_empty() || rng.chance(1, 2) => 60,
                    (true, _) => 40,
                };
                if draw < 35 || (draw < 55 && at_the_td.is_empty() && !draining) {
                    // A caller comes.
                    let how = *rng.pick(&[
                        Asks::Chat,
                        Asks::Chat,
                        Asks::Stream,
                        Asks::Sealed,
                        Asks::Carried,
                        Asks::Unbound,
                    ]);
                    let again = if rng.chance(1, 4) {
                        rng.between(1, 3)
                    } else {
                        0
                    };
                    let who = callers.len();
                    let what = format!("{who}.0");
                    log.push(format!("{step}: {what} comes ({how:?}, {again} more)"));
                    let task = {
                        let client = client.clone();
                        tokio::spawn(async move {
                            for n in 0..=again {
                                asks_as(&client, how, format!("{who}.{n}"), until).await?;
                            }
                            Ok(())
                        })
                    };
                    callers.push(Caller {
                        task,
                        what,
                        again,
                        is: Is::Left,
                        place: 0,
                    });
                    model.comes(&mut callers, who);
                } else if draw < 55 {
                    // The TD answers one of the requests it holds: its
                    // connection goes to the first of the line, and a
                    // caller that asks again comes after that.
                    let who = *rng.pick(&at_the_td);
                    let what = callers[who].what.clone();
                    let on = far.seen().iter().find(|(_, w)| *w == what).unwrap().0;
                    log.push(format!("{step}: {what} answered on connection {on}"));
                    far.answer(on);
                    model.given_back(&mut callers);
                    if callers[who].again == 0 {
                        callers[who].is = Is::Done;
                    } else {
                        callers[who].again -= 1;
                        let n: usize = what.split_once('.').unwrap().1.parse().unwrap();
                        callers[who].what = format!("{who}.{}", n + 1);
                        model.comes(&mut callers, who);
                    }
                } else if draw < 75 {
                    // The connection being opened passes its check.
                    if let Some((who, opened)) = model.opens {
                        log.push(format!(
                            "{step}: connection {opened}, opened by {}, passes its check",
                            callers[who].what
                        ));
                        far.quote(opened);
                        model.opened(&mut callers);
                    }
                } else if draw < 80 {
                    // A connection is given back by hand.
                    if let Some(conn) = spare.pop() {
                        log.push(format!("{step}: a connection given back"));
                        client.idle.put(conn);
                        model.given_back(&mut callers);
                    }
                } else if draw < 90 {
                    // A connection will be given back at the instant the
                    // next request is about to leave the line to open.
                    // One at a time.
                    let conn = if model.armed { None } else { spare.pop() };
                    if let Some(conn) = conn {
                        log.push(format!(
                            "{step}: a connection to give back as the next request leaves to open"
                        ));
                        let pool = client.idle.clone();
                        at_the_leave(&client, move || pool.put(conn));
                        model.armed = true;
                    }
                } else if !callers.is_empty() {
                    // A caller gives up, wherever it is.
                    let who = rng.below(callers.len());
                    log.push(format!(
                        "{step}: {} leaves ({:?})",
                        callers[who].what, callers[who].is
                    ));
                    callers[who].task.abort();
                    model.leaves(&mut callers, who);
                }
                settle().await;
                assert_eq!(
                    far.asked(),
                    model.read,
                    "seed {seed}, step {step}: the TD read the requests in another order than a \
                     first-come-first-served line gives; {log:#?}"
                );
                assert_eq!(
                    quoted(&far).len(),
                    model.quotes,
                    "seed {seed}, step {step}: the connections opened; {log:#?}"
                );
                assert_eq!(
                    (client.idle.len(), client.idle.waiting()),
                    (model.free, model.line.len()),
                    "seed {seed}, step {step}: the free connections and the line; {log:#?}"
                );
            }
            // A connection still to give back at a leave is given back as is.
            if model.armed {
                client.leaves_now();
                model.armed = false;
                model.given_back(&mut callers);
                settle().await;
            }
            assert!(
                model.line.is_empty() && model.opens.is_none() && model.turn.is_empty(),
                "seed {seed}: the model's line at the end; {log:#?}"
            );
            // The TD's ends of the connections their callers left see them
            // closed once their held answers are let go.
            far.answers_all();
            settle().await;
            assert_eq!(far.asked(), model.read, "seed {seed}: at the end; {log:#?}");
            assert_eq!(quoted(&far).len(), model.quotes, "seed {seed}: at the end");
            for (who, caller) in callers.into_iter().enumerate() {
                assert!(
                    caller.task.is_finished(),
                    "seed {seed}: caller {who} still waits; {log:#?}"
                );
                match (caller.is, caller.task.await) {
                    (Is::Done, Ok(out)) => assert_eq!(out, Ok(()), "seed {seed}: caller {who}"),
                    (Is::Left, Err(gone)) => assert!(gone.is_cancelled(), "seed {seed}"),
                    (Is::Left, Ok(_)) => {}
                    (is, out) => panic!("seed {seed}: caller {who} is {is:?} and ended {out:?}"),
                }
            }
            assert_eq!(
                (client.idle.len(), client.idle.waiting()),
                (model.free, 0),
                "seed {seed}: the free connections and the line at the end; {log:#?}"
            );
            assert_eq!(
                far.closed().len(),
                model.closed,
                "seed {seed}: connections closed; {log:#?}"
            );
            assert!(!trace(&client).contains(&Mark::Refused));
            with_one_behind += model.with_one_behind;
        }
        // The draws do hand a connection to a request that leaves the line
        // while another waits behind it.
        assert!(
            with_one_behind * 8 >= cases,
            "{with_one_behind} connections given back at a leave with a request behind, in {cases} \
             schedules"
        );
    }

    /// SECURITY (the session's stop) over drawn schedules: callers of
    /// every kind, with deadlines of 1 to 200 s and the relay's own
    /// exchanges with none; connections in the pool and given back by hand, one in
    /// three not ready until a drawn instant, so that a request waits with
    /// it in hand; connections opened, their session quotes honest, refused
    /// by the TD's quote limits for 0 to 30 s, failed, held back, or
    /// replayed, which stops the session; answers in a drawn order; callers
    /// who give up; the clock moved; and, in half of the schedules, a
    /// refusal recorded at a drawn instant, in the same instant as the
    /// event before it or after the tasks ran. Whatever the draw, read
    /// under the stop's own lock: once a refusal is recorded, no connection
    /// is handed to a request and no request to a connection. And: the TD
    /// reads no more requests than were handed over; a request that comes
    /// after the stop gets the refusal; once the stop is recorded and the
    /// tasks have run, no request waits for a connection and none is free;
    /// at the end, the connections ready, the answers let go and the
    /// deadlines passed, every caller has ended. A failure prints its seed.
    #[tokio::test(start_paused = true)]
    async fn nothing_is_handed_out_after_the_stop_over_drawn_schedules() {
        let cases = 160 * crate::prop_kit_tests::deep();
        let identity = TlsIdentity::generate("relay").unwrap();
        let secs = std::time::Duration::from_secs;
        let (mut stops, mut waited_at_a_stop) = (0, 0);
        for seed in 0..cases as u64 {
            let mut rng = crate::prop_kit_tests::Rng::new(0xB5_1605_5709 + seed);
            let far = Far::new();
            let client = Arc::new(far.client(&identity));
            let stops_by_hand = rng.chance(1, 2);
            let replays = rng.chance(1, 3);
            if rng.chance(1, 2) {
                client.refuse_for(secs(rng.between(1, 60) as u64));
            }
            // The connections whose HTTP driver is held back: not ready.
            let mut not_ready = Vec::new();
            for _ in 0..rng.below(3) {
                let held = rng.chance(1, 3);
                let (conn, _, go) = far.pipe_as(&client, Quote::Honest, held).await;
                not_ready.extend(go);
                client.idle.put(conn);
            }
            let mut spare = Vec::new();
            for _ in 0..rng.below(3) {
                let held = rng.chance(1, 3);
                let (conn, _, go) = far.pipe_as(&client, Quote::Honest, held).await;
                not_ready.extend(go);
                spare.push(conn);
            }
            let mut callers: Vec<(tokio::task::JoinHandle<Result<(), TdError>>, bool)> = Vec::new();
            let mut held_quotes = Vec::new();
            let mut answered = std::collections::BTreeSet::new();
            let mut log = Vec::new();
            let steps = rng.between(10, 45);
            for step in 0..steps {
                let stopped_before = client.refusal().is_some();
                match rng.below(100) {
                    0..=37 => {
                        let how = *rng.pick(&[
                            Asks::Chat,
                            Asks::Chat,
                            Asks::Stream,
                            Asks::Sealed,
                            Asks::Carried,
                            Asks::Unbound,
                        ]);
                        let until = tokio::time::Instant::now() + secs(rng.between(1, 200) as u64);
                        let what = format!("{}", callers.len());
                        log.push(format!("{step}: {what} comes ({how:?})"));
                        let client = client.clone();
                        callers.push((
                            tokio::spawn(async move { asks_as(&client, how, what, until).await }),
                            stopped_before,
                        ));
                    }
                    38..=57 => {
                        let held: Vec<(usize, String)> = far
                            .seen()
                            .into_iter()
                            .filter(|(_, what)| what != "quote" && !answered.contains(what))
                            .collect();
                        if !held.is_empty() {
                            let (on, what) = rng.pick(&held).clone();
                            log.push(format!("{step}: {what} answered on connection {on}"));
                            far.answer(on);
                            answered.insert(what);
                        }
                    }
                    58..=63 if !callers.is_empty() => {
                        let who = rng.below(callers.len());
                        log.push(format!("{step}: {who} leaves"));
                        callers[who].0.abort();
                    }
                    64..=78 => {
                        let quote = match rng.below(10) {
                            0..=5 => Quote::Honest,
                            6 | 7 => Quote::Limited(rng.below(31) as u32),
                            8 if replays => Quote::Replayed,
                            _ => Quote::Broken,
                        };
                        let id = far.dial(&client, quote).await;
                        if rng.chance(3, 4) {
                            far.quote(id);
                            log.push(format!("{step}: connection {id} to open, {quote:?}"));
                        } else {
                            held_quotes.push(id);
                            log.push(format!("{step}: connection {id} to open, {quote:?}, held"));
                        }
                    }
                    79..=83 => {
                        if let Some(id) = held_quotes.pop() {
                            log.push(format!("{step}: the quote of connection {id} let go"));
                            far.quote(id);
                        }
                    }
                    84..=87 => {
                        if let Some(conn) = spare.pop() {
                            log.push(format!("{step}: a connection given back"));
                            client.idle.put(conn);
                        }
                    }
                    88 | 89 => {
                        if let Some(go) = not_ready.pop() {
                            log.push(format!("{step}: a connection becomes ready"));
                            let _ = go.send(());
                        }
                    }
                    90..=94 => {
                        let by = std::time::Duration::from_millis(rng.between(50, 40_000) as u64);
                        log.push(format!("{step}: {by:?} pass"));
                        tokio::time::advance(by).await;
                    }
                    _ if stops_by_hand && !stopped_before => {
                        log.push(format!("{step}: a refusal recorded"));
                        waited_at_a_stop += client.idle.waiting();
                        client.stop_on(&refuse(88, "a drawn refusal"));
                    }
                    _ => {}
                }
                // The tasks run, or the next event comes in the same instant.
                if rng.chance(2, 3) {
                    settle().await;
                    if client.refusal().is_some() {
                        assert_eq!(
                            (client.idle.len(), client.idle.waiting()),
                            (0, 0),
                            "seed {seed}, step {step}: after the stop, connections free and \
                             requests in the line; {log:#?}"
                        );
                    }
                }
                nothing_out_after_the_stop(&client, &format!("seed {seed}, step {step}; {log:#?}"));
            }
            // The end: every connection ready, every answer let go, every
            // deadline passed.
            for go in not_ready {
                let _ = go.send(());
            }
            far.answers_all();
            for _ in 0..40 {
                tokio::time::advance(secs(10)).await;
                settle().await;
            }
            nothing_out_after_the_stop(&client, &format!("seed {seed}, the end; {log:#?}"));
            let marks = trace(&client);
            let handed = marks.iter().filter(|mark| **mark == Mark::Sent).count();
            assert!(
                far.seen().len() <= handed,
                "seed {seed}: the TD read {} requests, {handed} were handed over; {log:#?}",
                far.seen().len()
            );
            let stopped_now = client.refusal().is_some();
            stops += usize::from(stopped_now);
            for (who, (caller, after_the_stop)) in callers.into_iter().enumerate() {
                assert!(
                    caller.is_finished(),
                    "seed {seed}: caller {who} never ended; {log:#?}"
                );
                if let (Ok(out), true) = (caller.await, after_the_stop) {
                    assert!(
                        stopped(&out),
                        "seed {seed}: caller {who} came after the stop and got {out:?}; {log:#?}"
                    );
                }
            }
            assert_eq!(client.idle.waiting(), 0, "seed {seed}: the line at the end");
            if stopped_now {
                assert_eq!(client.idle.len(), 0, "seed {seed}: free after the stop");
            }
        }
        // The draws do stop sessions, with requests in the line when they do.
        assert!(
            stops * 5 >= cases && waited_at_a_stop > 0,
            "{stops} of {cases} schedules stopped, {waited_at_a_stop} requests waited at a stop"
        );
    }

    /// Stops the session of `client` on a replayed quote while its callers
    /// ask, as the test below does, as its form on the base did: one
    /// connection whose quote is replayed, the ones after it honest, and the
    /// opening made here refused on it (`unwrap_err`), which stops the
    /// session. That opening takes the turn to open first and opens the
    /// connection itself ([`TdClient::connect_verified_on`]): no caller can
    /// open it. Until 2026-12-18 the connection was put first in the line of
    /// connections to open, and a caller of a short wait could take it and
    /// close it unread, its wait over: no refusal, and the opening made here,
    /// on the next connection, honest, passed (one run in eighty, every CPU
    /// of the host taken). From then to 2026-12-20 the TD replayed every
    /// quote instead, and a replayed quote taken, or a refusal that did not
    /// stop the session, could stand behind a later one that did (the fourth
    /// and fifth passes of the second audit of the tests made to hold on a
    /// loaded host).
    async fn stops_on_a_replayed_quote(far: &Far, client: &TdClient) -> String {
        let (conn, replayed) = far.pipe(client, Quote::Replayed).await;
        far.quote(replayed);
        client.connect_verified_on(conn).await.unwrap_err()
    }

    /// What the callers of a test were told, each request by the instant it
    /// began, on a count the test shares with them ([`Self::now`]).
    #[derive(Default)]
    struct Told {
        next: std::sync::atomic::AtomicUsize,
        answers: std::sync::Mutex<Vec<(usize, bool)>>,
    }

    impl Told {
        /// One request of `client` as [`asks_as`] makes it, noted: when it
        /// began, and whether it was answered.
        async fn asks(
            &self,
            client: &TdClient,
            how: Asks,
            what: String,
            until: tokio::time::Instant,
        ) -> Result<(), TdError> {
            let began = self.now();
            let out = asks_as(client, how, what, until).await;
            self.answers.lock().unwrap().push((began, out.is_ok()));
            out
        }

        /// The instant, on the count of the requests' beginnings.
        fn now(&self) -> usize {
            self.next.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        }

        /// Panics, naming `when`, if a request begun after `refused` was
        /// answered: `refused` taken once the first refusal was returned, by
        /// which the session stops, before the opening that was refused
        /// returns ([`TdClient::stop_on`]). A request under way then may
        /// still end as it does; one begun after cannot be answered.
        fn none_answered_after(&self, refused: usize, when: &str) {
            let answers = self.answers.lock().unwrap();
            let late: Vec<usize> = answers
                .iter()
                .filter(|(began, answered)| *answered && *began > refused)
                .map(|(began, _)| *began)
                .collect();
            assert!(
                late.is_empty(),
                "{when}: requests begun after the first refusal were answered: at {late:?}, \
                 the refusal at {refused}"
            );
        }
    }

    /// The stop by a replayed quote of the test below
    /// ([`stops_on_a_replayed_quote`]), on the schedule a loaded host drew: a
    /// caller of a short wait holds the turn to open a connection when the
    /// script stops the session (an exchange with the TD takes 50 ms here,
    /// the caller waits 10 ms). The caller opens the honest connection, its
    /// wait ends before its quote is read, and it closes it; the opening made
    /// here, which waited for the turn, then opens the connection whose quote
    /// is replayed, itself, and is refused (88): the caller ended with its
    /// own wait, and nothing was handed out after the refusal. A failure is a
    /// caller that takes the replayed connection and closes it unread, no
    /// refusal recorded, and the opening made here passing on an honest one
    /// (one run in eighty did, every CPU of the host taken, until
    /// 2026-12-18).
    #[tokio::test(start_paused = true)]
    async fn the_stop_by_a_replayed_quote_comes_though_a_caller_gave_up_opening() {
        let ms = std::time::Duration::from_millis;
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        far.answers_quotes_after(ms(50));
        // One more connection can be opened, honest.
        let honest = far.dial(&client, Quote::Honest).await;
        far.quote(honest);
        // A caller of a short wait finds no connection, is handed the turn
        // to open one, and is held as it opens.
        let gate = holds_openings(&client);
        let short = {
            let client = client.clone();
            let until = tokio::time::Instant::now() + ms(10);
            tokio::spawn(async move { asks_as(&client, Asks::Chat, "short".into(), until).await })
        };
        settle().await;
        assert!(client.idle.shape().opening, "the caller does not open");
        // The stop's script: it waits for the turn to open, the caller's,
        // then opens the connection of the replayed quote itself.
        let stops = {
            let (far, client) = (far.clone(), client.clone());
            tokio::spawn(async move { stops_on_a_replayed_quote(&far, &client).await })
        };
        settle().await;
        gate.add_permits(2);
        let refused = stops.await.expect("the stop's script");
        assert!(refused.contains("new connection refused"), "{refused}");
        assert_eq!(client.refusal().map(|r| r.code), Some(88));
        assert_eq!(short.await.unwrap(), Err(TdError::Late));
        // The caller asked the quote of the honest connection and left; the
        // opening made here asked the replayed one's.
        let quotes: Vec<usize> = far.seen().into_iter().map(|(on, _)| on).collect();
        assert_eq!(quotes.len(), 2, "{:?}", far.seen());
        assert_eq!(
            quotes[0], honest,
            "the caller did not open the honest connection"
        );
        assert_ne!(quotes[1], honest);
        nothing_out_after_the_stop(&client, "a stop after a caller gave up opening");
        no_replayed_quote_taken(&far, &client, "a stop after a caller gave up opening");
    }

    /// A replayed quote the client took is found, though a later replayed
    /// quote stops the session (the fourth pass of the second audit of the
    /// tests made to hold on a loaded host, finding 2). Once the TD replays
    /// every quote ([`Far::replays_quotes`]), the first is answered
    /// with the honest document, logged replayed ([`Far::slips_one_replay`]):
    /// the client takes it, as one that took a replayed quote would, and a
    /// caller asks on that connection; the next quote read, replayed, stops
    /// the session. A failure is that quote let through, the stop on the
    /// later one standing for its refusal.
    #[tokio::test(start_paused = true)]
    async fn a_replayed_quote_taken_is_found_though_a_later_one_stops_the_session() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        far.replays_quotes();
        far.slips_one_replay();
        let first = far.dial(&client, Quote::Honest).await;
        far.answers_all();
        let until = tokio::time::Instant::now() + LONG;
        asks_as(&client, Asks::Chat, "taken".into(), until)
            .await
            .expect("asked on the connection of the slipped quote");
        let refused = stops_on_a_replayed_quote(&far, &client).await;
        assert!(refused.contains("new connection refused"), "{refused}");
        assert_eq!(far.served().first(), Some(&(first, true)));
        let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            no_replayed_quote_taken(&far, &client, "a replayed quote taken");
        }));
        let said = found.expect_err("a replayed quote taken, let through");
        let said = said.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(said.contains("whose quote was replayed"), "{said}");
    }

    /// A refusal that does not stop the session is found, though a later
    /// refusal stops it (the fifth pass of the second audit of the tests
    /// made to hold on a loaded host, finding 2). The client tells the
    /// opening made here of the refusal of a replayed quote and goes on, the
    /// session not stopped ([`TdClient::skips_the_next_stop`]); a caller
    /// begun after asks on a connection the client holds, and is answered;
    /// the next replayed quote stops the session. A failure is that first
    /// refusal let through, the later stop standing for it.
    #[tokio::test(start_paused = true)]
    async fn a_refusal_that_does_not_stop_the_session_is_found_though_a_later_one_does() {
        let identity = TlsIdentity::generate("relay").unwrap();
        let far = Far::new();
        let client = Arc::new(far.client(&identity));
        let (conn, _) = far.pipe(&client, Quote::Honest).await;
        client.idle.put(conn);
        far.answers_all();
        let told = Told::default();
        client.skips_the_next_stop();
        let refused = stops_on_a_replayed_quote(&far, &client).await;
        assert!(refused.contains("new connection refused"), "{refused}");
        let refused_at = told.now();
        let until = tokio::time::Instant::now() + LONG;
        told.asks(&client, Asks::Chat, "after".into(), until)
            .await
            .expect("answered: the session did not stop");
        let _ = stops_on_a_replayed_quote(&far, &client).await;
        assert_eq!(client.refusal().map(|r| r.code), Some(88));
        let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            told.none_answered_after(refused_at, "a refusal that did not stop the session");
        }));
        let said =
            found.expect_err("a request begun after the first refusal, answered, let through");
        let said = said.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(said.contains("begun after the first refusal"), "{said}");
    }

    /// The line and the stop with callers on several threads, on the real
    /// clock: what the schedules above cannot draw, two threads at the same
    /// lock. Forty rounds of 1 to 4 connections, whose TD answers at once.
    /// One round in two none can be opened, and the requests wait for the
    /// ones there are; the other, a request that finds none opens its own,
    /// while other threads give theirs back: a request that leaves the
    /// line to open beside a connection handed to it. First 16 callers ask 20 times each, whole
    /// chats, streams and sealed requests, beside 4 callers whose own wait
    /// is a few milliseconds, which leave the line when it ends: every
    /// request of the 16 is answered, none waits for ever beside a
    /// connection given back, and at the end the line is empty and every
    /// connection is free, the ones opened too, but those closed with a
    /// caller whose wait ended while it opened one; no more connections
    /// are open than there are callers. Then the same callers ask without end while the
    /// session stops, by a replayed quote on a new connection, opened by the
    /// stop or by a caller, or by a refusal recorded as is: every caller ends within 20 s, with the
    /// refusal or its own short wait; read under the stop's lock, nothing
    /// was handed out once the refusal was recorded; no connection is free
    /// and no request in the line. A failure is a wake-up lost between a
    /// request that joins the line and a connection given back, two locks
    /// taken in two orders, or a request handed over by one thread while
    /// another records the refusal.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_line_and_the_stop_hold_with_callers_on_several_threads() {
        const PATIENT: usize = 16;
        const SHORT: usize = 4;
        const TIMES: usize = 20;
        // The connections a round can open: one a caller, and one more for
        // each time a caller of a short wait gives up while it opens one.
        const TO_OPEN: usize = PATIENT + SHORT + 4 * SHORT;
        let ms = std::time::Duration::from_millis;
        let in_time = std::time::Duration::from_secs(20);
        let identity = TlsIdentity::generate("relay").unwrap();
        for round in 0..40 * crate::prop_kit_tests::deep() as u64 {
            let mut rng = crate::prop_kit_tests::Rng::new(0xB5_1605_7EAD + round);
            let far = Far::new();
            let client = Arc::new(far.client(&identity));
            let opens = round % 2 == 1;
            if opens {
                for _ in 0..TO_OPEN {
                    far.dial(&client, Quote::Honest).await;
                }
            } else {
                client.refuse_for(LONG);
            }
            let to_open = || {
                client
                    .dialed
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map_or(0, |d| d.len())
            };
            let conns = rng.between(1, 4);
            for _ in 0..conns {
                let (conn, _) = far.pipe(&client, Quote::Honest).await;
                client.idle.put(conn);
            }
            far.answers_all();
            // Once the TD answered a replayed quote, it answers no other until
            // the session's stop is published.
            let refused = client.clone();
            far.holds_quotes_after_a_replay(move || refused.refusal().is_some());
            // What every caller is told, each request by when it began.
            let told = Arc::new(Told::default());
            // A caller that asks `times` times, each request within `wait`,
            // and stops at the first that is not answered. One of a short
            // wait asks whole answers only: a stream's head has that wait
            // too, and would end it otherwise than by its place in the line.
            let caller = |who: usize, times: usize, wait: std::time::Duration, seed: u64| {
                let (client, told) = (client.clone(), told.clone());
                tokio::spawn(async move {
                    let mut rng = crate::prop_kit_tests::Rng::new(seed);
                    for n in 0..times {
                        let how = if wait == LONG {
                            *rng.pick(&[Asks::Chat, Asks::Stream, Asks::Sealed])
                        } else {
                            *rng.pick(&[Asks::Chat, Asks::Sealed])
                        };
                        let until = tokio::time::Instant::now() + wait;
                        told.asks(&client, how, format!("{who}.{n}"), until).await?;
                        if rng.chance(1, 4) {
                            tokio::task::yield_now().await;
                        }
                    }
                    Ok::<(), TdError>(())
                })
            };

            // Without a stop: every patient caller is answered each time.
            let mut asking = Vec::new();
            for who in 0..PATIENT + SHORT {
                let wait = if who < PATIENT {
                    LONG
                } else {
                    ms(rng.between(0, 3) as u64)
                };
                asking.push(caller(who, TIMES, wait, rng.next()));
            }
            for (who, asked) in asking.into_iter().enumerate() {
                let out = tokio::time::timeout(in_time, asked)
                    .await
                    .unwrap_or_else(|_| {
                        panic!("round {round}: caller {who} still waits after 20 s")
                    })
                    .unwrap();
                if who < PATIENT {
                    assert_eq!(out, Ok(()), "round {round}: caller {who}");
                } else {
                    assert!(
                        matches!(out, Ok(()) | Err(TdError::Late)),
                        "round {round}: caller {who}, of a short wait: {out:?}"
                    );
                }
            }
            // Every connection is free again, the ones opened too, but
            // those closed with the caller that gave up as it opened one:
            // the TD sees these closed a moment after.
            let opened = if opens { TO_OPEN - to_open() } else { 0 };
            assert!(
                opens || to_open() == 0,
                "round {round}: a connection was opened"
            );
            let settled = tokio::time::Instant::now() + in_time;
            while client.idle.len() + far.closed().len() != conns + opened {
                assert!(
                    tokio::time::Instant::now() < settled,
                    "round {round}: {conns} connections and {opened} opened, {} free and {} \
                     closed, once all were answered",
                    client.idle.len(),
                    far.closed().len()
                );
                tokio::time::sleep(ms(1)).await;
            }
            assert_eq!(
                client.idle.waiting(),
                0,
                "round {round}: the line, once all were answered"
            );
            assert!(
                client.idle.len() <= PATIENT + SHORT,
                "round {round}: {} connections free for {} callers: one was opened beside a \
                 connection that was free or handed over",
                client.idle.len(),
                PATIENT + SHORT
            );
            assert!(!trace(&client).contains(&Mark::Refused));

            // With a stop while they ask: every caller ends, with the refusal.
            let mut asking = Vec::new();
            for who in 0..PATIENT + SHORT {
                let wait = if who < PATIENT {
                    LONG
                } else {
                    ms(rng.between(0, 3) as u64)
                };
                asking.push(caller(who, usize::MAX, wait, rng.next()));
            }
            tokio::time::sleep(ms(rng.between(1, 20) as u64)).await;
            // The callers that can read the refusal on a connection of theirs.
            let mut could_be_refused = 0;
            match rng.between(0, 3) {
                // A connection the stop opens itself.
                0 => {
                    let refused = stops_on_a_replayed_quote(&far, &client).await;
                    assert!(
                        refused.contains("new connection refused"),
                        "round {round}: {refused}"
                    );
                }
                // The next one opened, whoever opens it: the opening made
                // here, or a caller that finds none, whichever has the turn
                // first. Every quote is a replayed one from now on, and
                // none is held back: a caller of a short wait may leave the
                // first unread, and the next opening reads another.
                1 => {
                    far.holds_quotes_after_a_replay(|| true);
                    far.replays_quotes();
                    far.quote(far.dial(&client, Quote::Honest).await);
                    let refused = client.connect_verified().await.unwrap_err();
                    let here = refused.contains("new connection refused");
                    assert!(
                        here || refused.contains("session stopped"),
                        "round {round}: {refused}"
                    );
                    could_be_refused = usize::from(opens && !here);
                }
                _ => client.stop_on(&refuse(88, "a refusal recorded as is")),
            }
            assert_eq!(client.refusal().map(|r| r.code), Some(88), "round {round}");
            let refused_at = told.now();
            // One end for them all: the time one takes is not given to the next.
            let by = tokio::time::Instant::now() + in_time;
            let mut refused_callers = 0;
            for (who, asked) in asking.into_iter().enumerate() {
                let out = tokio::time::timeout_at(by, asked)
                    .await
                    .unwrap_or_else(|_| {
                        panic!("round {round}: caller {who} still asks 20 s after the stop")
                    })
                    .unwrap();
                // The caller that opened the connection of the replayed
                // quote gets that refusal itself: one at most, and none when
                // the stop's opening got it.
                let its_own = matches!(&out, Err(TdError::Failed(why)) if why.contains("new connection refused"));
                refused_callers += usize::from(its_own);
                // Handed over before the stop, and cut with its connection
                // at it (since 2026-12-13).
                let cut = matches!(&out, Err(TdError::Failed(why))
                    if why.contains("cut as the session stopped"));
                assert!(
                    stopped(&out)
                        || its_own
                        || cut
                        || (who >= PATIENT && out == Err(TdError::Late)),
                    "round {round}: caller {who} ended with {out:?}"
                );
            }
            assert!(
                refused_callers <= could_be_refused,
                "round {round}: {refused_callers} callers were refused a connection of their own, \
                 {could_be_refused} at most could be"
            );
            nothing_out_after_the_stop(&client, &format!("round {round}"));
            no_replayed_quote_taken(&far, &client, &format!("round {round}"));
            told.none_answered_after(refused_at, &format!("round {round}"));
            let handed = trace(&client).iter().filter(|m| **m == Mark::Sent).count();
            assert!(
                far.seen().len() <= handed,
                "round {round}: the TD read {} requests, {handed} were handed over",
                far.seen().len()
            );
            assert_eq!(
                (client.idle.len(), client.idle.waiting()),
                (0, 0),
                "round {round}: after the stop"
            );
        }
    }

    /// The tests of this module held on the host's clock: `make ci` runs them
    /// alone, one at a time, in steps of their own (`test-timing*`,
    /// ci/inside.sh); the steps that run tests at once skip them: a host whose
    /// CPUs are all taken can fail them with nothing wrong in the code.
    mod host_clock {
        use super::*;

        /// Nothing is handed to a connection once the request's `not_after` has
        /// passed. Over an in-memory pipe whose HTTP driver is held back, so that
        /// the connection is not ready: a chat request with `not_after` 200 ms
        /// on gets [`TdError::Late`] at 200 ms ([`TdClient::checked_by`]).
        /// Driven, so that it is ready at once: with a `not_after` already
        /// reached, each send of the relay (whole and streamed chat, whole,
        /// referenced and chunked sealed chat) gets [`TdError::Late`] from its
        /// last look at the clock ([`Conn::send_by`]). Each time the connection
        /// stays in the pool, and the TD's end of the pipe reads no byte.
        #[tokio::test]
        async fn nothing_is_handed_to_a_connection_once_the_deadline_has_passed() {
            use std::time::Duration;
            use tokio::io::AsyncReadExt as _;
            use tokio::time::{timeout, Instant};
            let identity = TlsIdentity::generate("relay").unwrap();
            let client = TdClient::new(&identity, "td.invalid:443", [7; 32]).unwrap();
            let (ours, mut theirs) = tokio::io::duplex(64 * 1024);
            let (send, driver) =
                hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(ours))
                    .await
                    .unwrap();
            let (go, held) = tokio::sync::oneshot::channel::<()>();
            client
                .idle
                .put(Conn::driven(send, [0; 32], &client.stop, async move {
                    let _ = held.await;
                    let _ = driver.await;
                }));
            let kept = || client.idle.len();
            let body = serde_json::json!({ "messages": [{ "role": "user", "content": "hi" }] });
            let in_time = Duration::from_secs(5);
            let late = Some(&TdError::Late);

            let asked = Instant::now();
            let not_after = asked + Duration::from_millis(200);
            let got = timeout(
                in_time,
                client.chat(&body, Some(HandOver::before(not_after))),
            )
            .await
            .expect("not ready: Late at its deadline");
            assert_eq!(got.as_ref().err(), late);
            let took = asked.elapsed();
            assert!(took >= Duration::from_millis(200), "{took:?}");
            assert!(took < Duration::from_secs(1), "{took:?}");
            assert_eq!(kept(), 1, "the connection is kept");

            go.send(()).unwrap();
            tokio::time::sleep(Duration::from_millis(50)).await;
            let got = timeout(
                in_time,
                client.chat(&body, Some(HandOver::before(Instant::now()))),
            )
            .await
            .expect("whole chat, past its deadline: Late");
            assert_eq!(got.as_ref().err(), late);
            assert_eq!(kept(), 1, "the connection is kept");
            let far = Duration::from_secs(60);
            let got = timeout(
                in_time,
                client.chat_stream(&body, far, Some(HandOver::before(Instant::now()))),
            )
            .await
            .expect("streamed chat, past its deadline: Late");
            assert_eq!(got.as_ref().err(), late);
            assert_eq!(kept(), 1, "the connection is kept");
            let sealed = hyper::body::Bytes::from(vec![0x5a; 64]);
            let got = timeout(
                in_time,
                client.e2e_chat(sealed.clone(), Some(HandOver::before(Instant::now()))),
            )
            .await
            .expect("whole sealed chat, past its deadline: Late");
            assert_eq!(got.as_ref().err(), late);
            assert_eq!(kept(), 1, "the connection is kept");
            let reference = "ab".repeat(32);
            let got = timeout(
                in_time,
                client.e2e_chat_referenced(
                    sealed.clone(),
                    &reference,
                    Some(HandOver::before(Instant::now())),
                ),
            )
            .await
            .expect("referenced sealed chat, past its deadline: Late");
            assert_eq!(got.as_ref().err(), late);
            assert_eq!(kept(), 1, "the connection is kept");
            let got = timeout(
                in_time,
                client.e2e_chat_stream(sealed, None, far, Some(HandOver::before(Instant::now()))),
            )
            .await
            .expect("chunked sealed chat, past its deadline: Late");
            assert_eq!(got.as_ref().err(), late);
            assert_eq!(kept(), 1, "the connection is kept");

            // Dropped, the pool's connection aborts its driver: the pipe closes.
            drop(client);
            let mut seen = Vec::new();
            timeout(in_time, theirs.read_to_end(&mut seen))
                .await
                .expect("the pipe closes")
                .unwrap();
            assert!(seen.is_empty(), "{} bytes reached the TD", seen.len());
        }

        /// Nothing is handed to a connection for a caller who has left, its
        /// deadline 60 s away. Over an in-memory pipe whose HTTP driver is held
        /// back, so that the connection is not ready, as one still in its
        /// handshake: a chat request whose caller leaves 250 ms on gets
        /// [`TdError::Left`] within 150 ms of that ([`TdClient::checked_by`]
        /// looks every 100 ms). Driven, so that it is ready at once: for a
        /// caller already gone, each send of the relay (whole and streamed chat,
        /// whole, referenced and chunked sealed chat) gets [`TdError::Left`]
        /// from its last look ([`Conn::send_by`]). Each time the connection
        /// stays in the pool, and the TD's end of the pipe reads no byte.
        #[tokio::test]
        async fn nothing_is_handed_to_a_connection_once_the_caller_has_left() {
            use std::time::Duration;
            use tokio::io::AsyncReadExt as _;
            use tokio::time::{timeout, Instant};
            let (client, mut theirs, go) = piped(64 * 1024).await;
            let kept = || client.idle.len();
            let body = serde_json::json!({ "messages": [{ "role": "user", "content": "hi" }] });
            let in_time = Duration::from_secs(5);
            let left = Some(&TdError::Left);
            let far = Instant::now() + Duration::from_secs(60);
            // A stream's own time, from its connection on.
            let in_all = Duration::from_secs(60);

            let caller = crate::server::Caller::default();
            let by = || Some(HandOver::before(far).asked_by(Some(&caller)));
            let asked = Instant::now();
            let leaving = {
                let caller = caller.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(250)).await;
                    caller.leaves();
                })
            };
            let got = timeout(in_time, client.chat(&body, by()))
                .await
                .expect("not ready, its caller gone: Left");
            assert_eq!(got.as_ref().err(), left);
            let took = asked.elapsed();
            assert!(took >= Duration::from_millis(250), "{took:?}");
            assert!(took < Duration::from_millis(400), "{took:?}");
            assert_eq!(kept(), 1, "the connection is kept");
            leaving.await.unwrap();

            go.send(()).unwrap();
            tokio::time::sleep(Duration::from_millis(50)).await;
            let got = timeout(in_time, client.chat(&body, by()))
                .await
                .expect("whole chat, its caller gone: Left");
            assert_eq!(got.as_ref().err(), left);
            assert_eq!(kept(), 1, "the connection is kept");
            let got = timeout(in_time, client.chat_stream(&body, in_all, by()))
                .await
                .expect("streamed chat, its caller gone: Left");
            assert_eq!(got.as_ref().err(), left);
            assert_eq!(kept(), 1, "the connection is kept");
            let sealed = hyper::body::Bytes::from(vec![0x5a; 64]);
            let got = timeout(in_time, client.e2e_chat(sealed.clone(), by()))
                .await
                .expect("whole sealed chat, its caller gone: Left");
            assert_eq!(got.as_ref().err(), left);
            assert_eq!(kept(), 1, "the connection is kept");
            let reference = "ab".repeat(32);
            let got = timeout(
                in_time,
                client.e2e_chat_referenced(sealed.clone(), &reference, by()),
            )
            .await
            .expect("referenced sealed chat, its caller gone: Left");
            assert_eq!(got.as_ref().err(), left);
            assert_eq!(kept(), 1, "the connection is kept");
            let got = timeout(in_time, client.e2e_chat_stream(sealed, None, in_all, by()))
                .await
                .expect("chunked sealed chat, its caller gone: Left");
            assert_eq!(got.as_ref().err(), left);
            assert_eq!(kept(), 1, "the connection is kept");

            // Dropped, the pool's connection aborts its driver: the pipe closes.
            drop(client);
            let mut seen = Vec::new();
            timeout(in_time, theirs.read_to_end(&mut seen))
                .await
                .expect("the pipe closes")
                .unwrap();
            assert!(seen.is_empty(), "{} bytes reached the TD", seen.len());
        }
    }
}
