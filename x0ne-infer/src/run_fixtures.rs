//! The fixtures of one real GCE boot, rebuilt from the attestation document
//! the relay serves for the run (`GET /x0ne/v1/attestation`) and the image's v2
//! reference: `measurements/<version>.json` and, under `x0ne-infer/tests/`,
//! `ccel/gce-<family>-tdx-<date>.bin`, `ccel/tdreport-gce-<family>-tdx-<date>.bin`
//! and `reference/x0ne-cvm-<image version>.json`. Nothing is written unless the
//! relay's report in the document says VERIFIED with this very reference, the
//! quote verifies to the pinned Intel root, the log replays to the quote, the
//! reference passes that log and the release archive key signed it; `test_key`
//! accepts a TEST-key run and says so in the notes. A reference that pins RTMR0
//! (`gce-endorsed`, the only policy the relay takes since 2026-10-31) passes by
//! the relay's own checks, on Google's firmware binary and its endorsement,
//! given as files and verified first; one that reports it, by the lab's replay
//! (`reference::check_image_rtmr0_reported`), which takes no such file.
//! `make run-fixtures` (ci/ci.sh), `examples/run_fixtures.rs`.

use crate::pcs::TrustAnchor;
use crate::{ccel, measurements, reference};
use base64::Engine as _;
use sha2::{Digest, Sha256};

/// 0xFF bytes kept after the last event: the cut of the 2026-10-14 and
/// 2026-10-17 logs (`ccel.rs`, `reference.rs` tests).
pub const PADDING_KEPT: usize = 256;
/// The TD report body of a v4 TDX quote.
pub const TD_REPORT: std::ops::Range<usize> = 48..632;

pub struct Inputs<'a> {
    /// The JSON the relay serves: `document.tdx.{quote_b64,ccel_b64}`, `report`.
    pub attestation: &'a [u8],
    /// The image's reference, schema v2, as published with the image.
    pub reference: &'a [u8],
    /// `<reference>.sig`, its detached signature; empty when there is none.
    pub signature: &'a [u8],
    /// The run's date, `YYYY-MM-DD`: it names the log and the TD report.
    pub date: &'a str,
    /// `image.name` of the measurements file.
    pub image: &'a str,
    pub machine: &'a str,
    /// The root the quote's PCK chain must end on: Intel's, outside tests.
    pub tdx: &'a TrustAnchor,
    /// Google's firmware binary of the run and its launch endorsement
    /// (`.binarypb`): both for a reference that pins RTMR0 (`gce-endorsed`),
    /// neither for one that reports it.
    pub firmware: Option<&'a [u8]>,
    pub endorsement: Option<&'a [u8]>,
    /// The root the endorsement's signer must chain to: Google's, outside tests.
    pub gce_root_der: &'a [u8],
    /// The clock the quote's certificates and the signature are judged at.
    pub now_unix: u64,
    /// Accept a reference the release archive key did not sign (TEST key).
    pub test_key: bool,
}

#[derive(Debug)]
pub struct Fixtures {
    /// Path from the repository root, bytes.
    pub files: Vec<(String, Vec<u8>)>,
    pub notes: Vec<String>,
}

fn b64(doc: &serde_json::Value, field: &str) -> Result<Vec<u8>, String> {
    let s = doc["document"]["tdx"][field]
        .as_str()
        .ok_or_else(|| format!("no document.tdx.{field}"))?;
    base64::engine::general_purpose::STANDARD
        .decode(s)
        .map_err(|e| format!("document.tdx.{field}: {e}"))
}

fn sha256_hex(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

/// The second the run's relay verified its TD, as its document says it, once `date` is that
/// second's day (UTC).
fn attested_on(date: &str, doc: &serde_json::Value) -> Result<u64, String> {
    let day = crate::tcb::date_unix(&format!("{date}T00:00:00Z"))
        .ok_or_else(|| format!("date {date:?}: no such day"))?;
    let at = doc["document"]["server"]["attested_at_unix"]
        .as_u64()
        .ok_or("no document.server.attested_at_unix: the document does not say its day")?;
    if at.checked_sub(day).is_none_or(|second| second >= 86_400) {
        return Err(format!(
            "date {date:?}: the run's relay verified its TD at Unix second {at}, another day (UTC)"
        ));
    }
    Ok(at)
}

/// The run's log against its reference, RTMR0 included. `gce-endorsed`: the
/// relay's own checks (`remote_verify.rs`, steps 5 and 6) on the binary and
/// the endorsement given, each verified first. Any other policy: the lab's
/// replay, which reads neither and so refuses to be given one.
fn check_image(
    i: &Inputs,
    doc: &serde_json::Value,
    r: &reference::Reference,
    claims: &x0ne_confidential::tdx_quote::TdxQuoteClaims,
    events: &[ccel::Event],
    attested_at: u64,
) -> Result<(reference::ImageReport, Option<String>), String> {
    let against = |e: String| format!("reference against this run: {e}");
    if r.rtmr0.policy != reference::RTMR0_GCE_ENDORSED {
        if i.firmware.is_some() || i.endorsement.is_some() {
            return Err(format!(
                "a firmware binary or an endorsement was given, and the reference's rtmr0.policy \
                 {:?} checks neither",
                r.rtmr0.policy
            ));
        }
        return reference::check_image_rtmr0_reported(r, i.machine, claims, events)
            .map(|report| (report, None))
            .map_err(against);
    }
    let (Some(binary), Some(blob)) = (i.firmware, i.endorsement) else {
        return Err(
            "the reference pins RTMR0 to Google's endorsed firmware (gce-endorsed): it needs that \
             binary (--firmware, RUN_FIRMWARE) and its endorsement (--endorsement, \
             RUN_ENDORSEMENT), both"
                .into(),
        );
    };
    let root = ccel::hex(&crate::tls::spki_sha256_of_cert(i.gce_root_der)?);
    if r.mrtd.root_spki_sha256 != root {
        return Err(format!(
            "the reference names Google root {}, this tool pins {root}",
            r.mrtd.root_spki_sha256
        ));
    }
    // The signer's certificate is judged at the second the run's relay verified its TD.
    let endorsement = crate::gce_endorsement::verify(blob, i.gce_root_der, attested_at)
        .map_err(|e| format!("Google endorsement: {e}"))?;
    reference::check_mrtd(r, i.machine, &endorsement, &claims.mr_td)
        .map_err(|e| format!("MRTD: {e}"))?;
    let firmware = crate::tdvf::verify_endorsed(binary, &endorsement, &claims.mr_td)
        .map_err(|e| format!("firmware: {e}"))?;
    let said = doc["report"]["firmware_sha384_hex"]
        .as_str()
        .ok_or("the relay's report names no firmware (firmware_sha384_hex)")?;
    if said != firmware.sha384_hex {
        return Err(format!(
            "the run's relay measured firmware {said}, the binary given is {}",
            firmware.sha384_hex
        ));
    }
    let report =
        reference::check_image_with(r, i.machine, claims, events, &firmware).map_err(against)?;
    let note = format!(
        "RTMR0 pinned to Google's firmware {} (svn {}), endorsed by {}",
        firmware.sha384_hex, firmware.tdx_svn, endorsement.signer_subject
    );
    Ok((report, Some(note)))
}

pub fn build(i: &Inputs) -> Result<Fixtures, String> {
    let d = i.date.as_bytes();
    if d.len() != 10
        || d.iter().enumerate().any(|(n, &c)| {
            if n == 4 || n == 7 {
                c != b'-'
            } else {
                !c.is_ascii_digit()
            }
        })
    {
        return Err(format!("date {:?}: expected YYYY-MM-DD", i.date));
    }
    let family = i.machine.split('-').next().unwrap_or("");
    if family.is_empty()
        || !family
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
    {
        return Err(format!("machine type {:?}", i.machine));
    }
    let doc: serde_json::Value =
        serde_json::from_slice(i.attestation).map_err(|e| format!("attestation: {e}"))?;
    if doc["report"]["verdict"].get("Verified").is_none() {
        return Err("the relay's report in this document is not VERIFIED".into());
    }
    let used = doc["report"]["reference_sha256_hex"]
        .as_str()
        .ok_or("the relay's report names no reference (reference_sha256_hex)")?;
    if used != sha256_hex(i.reference) {
        return Err(format!(
            "the run's relay took another reference: sha256 {used}, this one is {}",
            sha256_hex(i.reference)
        ));
    }
    let attested_at = attested_on(i.date, &doc)?;
    let quote = b64(&doc, "quote_b64")?;
    if quote.len() < TD_REPORT.end || quote[..2] != [4, 0] {
        return Err("document.tdx.quote_b64 is not a v4 TDX quote".into());
    }
    // The relay's VERIFIED is its own word: the quote is verified again here.
    crate::pcs::verify_tdx_chain(&quote, i.tdx, i.now_unix)
        .map_err(|e| format!("quote: DCAP to the pinned root: {e}"))?;
    let claims =
        x0ne_confidential::tdx_quote::parse(&quote).map_err(|e| format!("quote: {e:?}"))?;
    let log = b64(&doc, "ccel_b64")?;
    let (events, end) = ccel::parse_with_end(&log).map_err(|e| format!("CCEL: {e}"))?;
    let tail = &log[end..];
    if tail.len() < PADDING_KEPT || tail.iter().any(|&b| b != 0xFF) {
        return Err(format!(
            "CCEL: {} bytes after the events, not all 0xFF or fewer than {PADDING_KEPT}",
            tail.len()
        ));
    }
    let r = reference::parse(i.reference).map_err(|e| format!("reference: {e}"))?;
    let (report, firmware_note) = check_image(i, &doc, &r, &claims, &events, attested_at)?;
    // A relay pinning the TEST key says VERIFIED too (remote_verify.rs).
    let release = crate::archive_key::RELEASE
        .as_ref()
        .ok_or_else(|| "this build pins no release archive key".to_string())
        .and_then(crate::archive_key::pinned)
        .and_then(|key| key.verify_detached(i.reference, i.signature, i.now_unix));
    let (provenance, test_note) = match release {
        Ok(signer) => (
            measurements::Provenance {
                reference_signed_by: signer.subkey_fingerprint,
                release: true,
            },
            None,
        ),
        Err(e) if i.test_key => (
            measurements::Provenance {
                reference_signed_by: measurements::TEST_ARCHIVE_KEY.into(),
                release: false,
            },
            Some(format!(
                "TEST key run, not for release: the reference is not signed by the release \
                 archive key ({e}); the relay's report names signing subkey {}",
                doc["report"]["reference_signer_subkey"]
                    .as_str()
                    .unwrap_or("none")
            )),
        ),
        Err(e) => {
            return Err(format!(
                "the reference is not signed by the release archive key: {e}; a TEST-key \
                 run is written only with --test-key (make run-fixtures RUN_TEST_KEY=1)"
            ))
        }
    };
    let quote_b64 = doc["document"]["tdx"]["quote_b64"].clone();
    let m = measurements::render(
        &serde_json::json!({ "evidence": { "tdx_quote_b64": quote_b64 } }),
        &["rtmr1", "rtmr2"],
        Some(i.image),
        Some(&provenance),
    )?;
    let mut notes = vec![
        format!("RTMR1 {}", ccel::hex(&claims.rtmr[1])),
        format!("RTMR2 {}", ccel::hex(&claims.rtmr[2])),
        format!(
            "{} events, {end} bytes, cut at {} of {}",
            events.len(),
            end + PADDING_KEPT,
            log.len()
        ),
        format!("reference sha256 {}", sha256_hex(i.reference)),
    ];
    notes.extend(firmware_note);
    if let Some(n) = test_note {
        notes.insert(0, n);
    }
    notes.extend(report.warnings.iter().map(|w| format!("warning: {w}")));
    let at = format!("gce-{family}-tdx-{}", i.date);
    Ok(Fixtures {
        files: vec![
            (
                format!("measurements/{}.json", measurements::VERSION),
                format!("{m}\n").into_bytes(),
            ),
            (
                format!("x0ne-infer/tests/ccel/{at}.bin"),
                log[..end + PADDING_KEPT].to_vec(),
            ),
            (
                format!("x0ne-infer/tests/ccel/tdreport-{at}.bin"),
                quote[TD_REPORT].to_vec(),
            ),
            (
                format!(
                    "x0ne-infer/tests/reference/x0ne-cvm-{}.json",
                    r.image.version
                ),
                i.reference.to_vec(),
            ),
        ],
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &[u8] = include_bytes!("../tests/ccel/gce-a3-tdx-2026-10-17.bin");
    const TDREPORT: &[u8] = include_bytes!("../tests/ccel/tdreport-gce-a3-tdx-2026-10-17.bin");
    const REFERENCE: &[u8] = include_bytes!("../tests/reference/x0ne-cvm-0.2.json");
    const MEASUREMENTS: &str = include_str!("../../measurements/0.2.0-beta.5.json");
    const IMAGE: &str = "x0ne-cvm 0.2 beta5c (tar 48180d78, run 2026-10-17)";
    // The 2026-10-18 run of x0ne-cvm 0.2.3, from the relay's document (sha256
    // 8b8f6c6c…): whole quote, log cut 256 bytes into its padding, reference
    // and its .sig by the TEST archive key.
    const QUOTE_1018: &[u8] = include_bytes!("../tests/run_fixtures/gce-a3-tdx-2026-10-18.quote");
    const LOG_1018: &[u8] = include_bytes!("../tests/run_fixtures/gce-a3-tdx-2026-10-18.ccel");
    const REFERENCE_023: &[u8] = include_bytes!("../tests/run_fixtures/x0ne-cvm-0.2.3.json");
    const SIG_023: &[u8] = include_bytes!("../tests/run_fixtures/x0ne-cvm-0.2.3.json.sig");
    /// `document.server.attested_at_unix` of that document.
    const NOW: u64 = 1_792_346_090;

    /// [`document_at`], of the run of 2026-10-18.
    fn document(quote: &[u8], log: &[u8], report: serde_json::Value) -> Vec<u8> {
        document_at(NOW, quote, log, report)
    }

    /// The day before: the run of 2026-10-17.
    const ON_1017: u64 = NOW - 86_400;

    /// A document as far as the fixtures read it: the quote, the log padded
    /// to 256 KiB with 0xFF as GCE serves it, the second its relay verified
    /// them and the relay's report.
    fn document_at(at: u64, quote: &[u8], log: &[u8], report: serde_json::Value) -> Vec<u8> {
        let mut ccel = log.to_vec();
        ccel.resize(262_144, 0xFF);
        let e = base64::engine::general_purpose::STANDARD;
        serde_json::to_vec(&serde_json::json!({
            "document": {
                "tdx": { "quote_b64": e.encode(quote), "ccel_b64": e.encode(&ccel) },
                "server": { "attested_at_unix": at }
            },
            "report": report
        }))
        .unwrap()
    }

    fn report(verdict: &str, reference: &[u8]) -> serde_json::Value {
        serde_json::json!({
            "verdict": { verdict: {} },
            "reference_sha256_hex": sha256_hex(reference)
        })
    }

    /// The 2026-10-17 TD report (the fixtures keep no signature), signed
    /// under the root of the `pcs` tests.
    fn quote_1017() -> (Vec<u8>, TrustAnchor) {
        let mut quote = crate::pcs::tests::td_quote_header_and_body();
        quote.truncate(48);
        quote.extend_from_slice(TDREPORT);
        let fx = crate::pcs::tests::fixture_signing(&quote);
        (fx.quote, TrustAnchor::RootDer(fx.root_der))
    }

    fn inputs<'a>(attestation: &'a [u8], reference: &'a [u8], tdx: &'a TrustAnchor) -> Inputs<'a> {
        Inputs {
            attestation,
            reference,
            signature: b"",
            date: "2026-10-17",
            image: IMAGE,
            machine: "a3-highgpu-1g",
            tdx,
            firmware: None,
            endorsement: None,
            gce_root_der: crate::gce_endorsement::ROOT_1_DER,
            now_unix: NOW,
            test_key: true,
        }
    }

    fn run_1018<'a>(attestation: &'a [u8], tdx: &'a TrustAnchor) -> Inputs<'a> {
        Inputs {
            signature: SIG_023,
            date: "2026-10-18",
            image: "x0ne-cvm 0.2.3 (tar 9537364d, run 2026-10-18)",
            ..inputs(attestation, REFERENCE_023, tdx)
        }
    }

    /// The reference of the 2026-10-18 run with RTMR0 pinned
    /// (`x0ne-cvm-0.2.3-rtmr0-pinned.json`, the SDK's test reference since
    /// 2026-10-31): the published 0.2.3 in every field but `rtmr0`, whose
    /// list is `rtmr0_template` of that run's log under Google's binary
    /// 53c558fe, and the run passes it with RTMR0 pinned.
    #[test]
    fn the_pinned_0_2_3_reference_is_the_published_one_with_the_runs_rtmr0_events() {
        const PINNED: &[u8] =
            include_bytes!("../tests/run_fixtures/x0ne-cvm-0.2.3-rtmr0-pinned.json");
        let mut published: serde_json::Value = serde_json::from_slice(REFERENCE_023).unwrap();
        let pinned: serde_json::Value = serde_json::from_slice(PINNED).unwrap();
        assert_eq!(published["rtmr0"]["policy"], "report");
        published["rtmr0"] = pinned["rtmr0"].clone();
        assert_eq!(published, pinned, "a field other than rtmr0 differs");
        let (events, _) = ccel::parse_with_end(LOG_1018).unwrap();
        let cfv = crate::tdvf::tests::unhex48(crate::reference::tests::CFV_53C558FE);
        let template = reference::rtmr0_template(&events, &cfv).unwrap();
        assert_eq!(
            pinned["rtmr0"]["events_sha384"]["a3-highgpu-1g"],
            serde_json::json!(template)
        );
        let reference = reference::parse(PINNED).unwrap();
        assert_eq!(reference.rtmr0.policy, reference::RTMR0_GCE_ENDORSED);
        let claims = x0ne_confidential::tdx_quote::parse(QUOTE_1018).unwrap();
        let firmware = crate::reference::tests::firmware_53c558fe(claims.mr_td);
        let report =
            reference::check_image_with(&reference, "a3-highgpu-1g", &claims, &events, &firmware)
                .expect("the run of 2026-10-18 under its reference with RTMR0 pinned");
        assert!(
            report.rtmr0_pinned && report.warnings.is_empty(),
            "{report:?}"
        );
        // The published reference reports RTMR0: refused by the attested path.
        let published = reference::parse(REFERENCE_023).unwrap();
        let e =
            reference::check_image_with(&published, "a3-highgpu-1g", &claims, &events, &firmware)
                .unwrap_err();
        assert!(e.contains("RTMR0") && e.contains("\"report\""), "{e}");
    }

    #[test]
    fn the_2026_10_17_document_gives_back_the_committed_fixtures() {
        let (quote, root) = quote_1017();
        let doc = document_at(ON_1017, &quote, LOG, report("Verified", REFERENCE));
        let f = build(&inputs(&doc, REFERENCE, &root)).expect("the real run");
        // The committed file predates `provenance`: a TEST-key run adds it.
        let want = MEASUREMENTS
            .replace(
                "\"version\": \"0.2.0-beta.5\"",
                &format!("\"version\": \"{}\"", measurements::VERSION),
            )
            .replace(
                "  \"registers\"",
                "  \"provenance\": {\n    \"reference_signed_by\": \"test-archive-key\",\n    \
                 \"release\": false\n  },\n  \"registers\"",
            );
        let expected: Vec<(String, Vec<u8>)> = vec![
            (
                format!("measurements/{}.json", measurements::VERSION),
                want.into_bytes(),
            ),
            (
                "x0ne-infer/tests/ccel/gce-a3-tdx-2026-10-17.bin".into(),
                LOG.to_vec(),
            ),
            (
                "x0ne-infer/tests/ccel/tdreport-gce-a3-tdx-2026-10-17.bin".into(),
                TDREPORT.to_vec(),
            ),
            (
                "x0ne-infer/tests/reference/x0ne-cvm-0.2.json".into(),
                REFERENCE.to_vec(),
            ),
        ];
        for ((p, b), (q, c)) in f.files.iter().zip(&expected) {
            assert_eq!(p, q);
            assert!(b == c, "{p} differs from the committed file");
        }
        assert_eq!(f.files.len(), expected.len());
    }

    /// The input of `make run-fixtures` for x0ne-cvm 0.2.3: its registers are
    /// the ones the image build predicted.
    #[test]
    fn the_2026_10_18_document_gives_its_fixtures() {
        let intel = TrustAnchor::intel_production();
        let doc = document(QUOTE_1018, LOG_1018, report("Verified", REFERENCE_023));
        let f = build(&run_1018(&doc, &intel)).expect("the real run");
        let paths: Vec<&str> = f.files.iter().map(|(p, _)| p.as_str()).collect();
        assert_eq!(
            paths,
            [
                format!("measurements/{}.json", measurements::VERSION).as_str(),
                "x0ne-infer/tests/ccel/gce-a3-tdx-2026-10-18.bin",
                "x0ne-infer/tests/ccel/tdreport-gce-a3-tdx-2026-10-18.bin",
                "x0ne-infer/tests/reference/x0ne-cvm-0.2.3.json",
            ]
        );
        assert_eq!(f.files[1].1, LOG_1018);
        assert_eq!(f.files[2].1, QUOTE_1018[TD_REPORT]);
        assert_eq!(f.files[3].1, REFERENCE_023);
        for rtmr in ["RTMR1 758a634e6bf5d06a", "RTMR2 8b1d6ce2e48f55ac"] {
            assert!(f.notes.iter().any(|n| n.starts_with(rtmr)), "{:?}", f.notes);
        }
    }

    /// The 0.2.3 reference with RTMR0 pinned, from the boot of 2026-10-18.
    const PINNED_023: &[u8] =
        include_bytes!("../tests/run_fixtures/x0ne-cvm-0.2.3-rtmr0-pinned.json");
    /// Google's endorsement of the MRTD that boot quoted.
    const ENDORSED_1018: &[u8] = include_bytes!("../tests/gce_endorsement_tdx_c1ee9c16.binarypb");

    /// The boot of 2026-10-18 as it would read on the synthetic firmware
    /// (`tdvf.rs` tests): the log with that firmware's configuration volume in
    /// its slot, the TD report with its MRTD and the RTMR0 the log replays to,
    /// signed under the `pcs` tests' root, and the reference that pins RTMR0,
    /// naming the TEST Google root of the endorsement. Google's own binary is
    /// not in the tree: the good case under Google's root is the real run's.
    struct Pinned {
        quote: Vec<u8>,
        log: Vec<u8>,
        reference: serde_json::Value,
        endorsement: Vec<u8>,
        tdx: TrustAnchor,
    }

    /// What a test changes of the tool's inputs.
    struct Given<'a> {
        date: &'a str,
        firmware: Option<&'a [u8]>,
        endorsement: Option<&'a [u8]>,
        gce_root_der: &'a [u8],
    }

    fn google() -> &'static crate::gce_endorsement::tests::fake_google::FakeGoogle {
        crate::gce_endorsement::tests::fake_google::fake_google()
    }

    fn put(bytes: &mut [u8], from: &[u8; 48], to: &[u8; 48]) {
        let at = bytes.windows(48).position(|w| w == from).unwrap();
        bytes[at..at + 48].copy_from_slice(to);
    }

    fn pinned() -> Pinned {
        use crate::tdvf::tests::{synthetic, synthetic_cfv, synthetic_mrtd, unhex48};
        let mut log = LOG_1018.to_vec();
        let cfv = unhex48(crate::reference::tests::CFV_53C558FE);
        put(&mut log, &cfv, &synthetic_cfv());
        let (events, _) = ccel::parse_with_end(&log).unwrap();
        let claims = x0ne_confidential::tdx_quote::parse(QUOTE_1018).unwrap();
        let mut quote = QUOTE_1018[..TD_REPORT.end].to_vec();
        put(&mut quote, &claims.mr_td, &synthetic_mrtd());
        let rtmr0 = ccel::replay(&events).unwrap()[0];
        put(&mut quote, &claims.rtmr[0], &rtmr0);
        let signed = crate::pcs::tests::fixture_signing(&quote);
        let mut reference: serde_json::Value = serde_json::from_slice(PINNED_023).unwrap();
        let root = crate::tls::spki_sha256_of_cert(&google().root_der).unwrap();
        reference["mrtd"]["root_spki_sha256"] = ccel::hex(&root).into();
        Pinned {
            quote: signed.quote,
            log,
            reference,
            endorsement: google().endorse_binary(synthetic(), &[synthetic_mrtd()]),
            tdx: TrustAnchor::RootDer(signed.root_der),
        }
    }

    impl Pinned {
        /// What the relay reported of the run: this reference, this firmware.
        fn report(&self) -> serde_json::Value {
            let mut said = report("Verified", &self.reference_bytes());
            let binary = sha2::Sha384::digest(crate::tdvf::tests::synthetic());
            said["firmware_sha384_hex"] = ccel::hex(&binary).into();
            said
        }

        fn reference_bytes(&self) -> Vec<u8> {
            serde_json::to_vec(&self.reference).unwrap()
        }

        /// The fixtures of this run, `edit` applied to what the tool is given.
        fn build_with<'a>(&'a self, edit: impl FnOnce(&mut Given<'a>)) -> Result<Fixtures, String> {
            self.build_reported(self.report(), edit)
        }

        fn build_reported<'a>(
            &'a self,
            report: serde_json::Value,
            edit: impl FnOnce(&mut Given<'a>),
        ) -> Result<Fixtures, String> {
            let mut given = Given {
                date: "2026-10-18",
                firmware: Some(crate::tdvf::tests::synthetic()),
                endorsement: Some(&self.endorsement),
                gce_root_der: &google().root_der,
            };
            edit(&mut given);
            let doc = document(&self.quote, &self.log, report);
            let reference = self.reference_bytes();
            build(&Inputs {
                date: given.date,
                firmware: given.firmware,
                endorsement: given.endorsement,
                gce_root_der: given.gce_root_der,
                ..inputs(&doc, &reference, &self.tdx)
            })
        }
    }

    /// A reference that pins RTMR0 gives its fixtures once the binary and its
    /// endorsement verify, and the notes name the firmware.
    #[test]
    fn a_run_whose_reference_pins_rtmr0_gives_its_fixtures() {
        let run = pinned();
        let f = run.build_with(|_| ()).expect("the pinned run");
        assert_eq!(f.files.len(), 4);
        assert_eq!(f.files[3].1, run.reference_bytes());
        let m: serde_json::Value = serde_json::from_slice(&f.files[0].1).unwrap();
        let claims = x0ne_confidential::tdx_quote::parse(QUOTE_1018).unwrap();
        for n in [1, 2] {
            assert_eq!(
                m["registers"][format!("rtmr{n}")],
                ccel::hex(&claims.rtmr[n]).as_str()
            );
        }
        let binary = ccel::hex(&sha2::Sha384::digest(crate::tdvf::tests::synthetic()));
        assert!(
            f.notes
                .iter()
                .any(|n| n.starts_with("RTMR0 pinned") && n.contains(&binary)),
            "{:?}",
            f.notes
        );
    }

    /// SECURITY: RTMR0 pinned and nothing to check it on: refused, naming both
    /// files, whichever is missing. Never the replay that reports RTMR0.
    #[test]
    fn a_run_that_pins_rtmr0_needs_the_binary_and_its_endorsement() {
        let run = pinned();
        let without: [fn(&mut Given); 3] = [
            |i| (i.firmware, i.endorsement) = (None, None),
            |i| i.firmware = None,
            |i| i.endorsement = None,
        ];
        for edit in without {
            let e = run.build_with(edit).unwrap_err();
            assert!(
                e.contains("RUN_FIRMWARE") && e.contains("RUN_ENDORSEMENT"),
                "{e}"
            );
        }
    }

    /// A reference that reports RTMR0 checks no firmware: a file given for it
    /// is refused, not passed over.
    #[test]
    fn a_firmware_given_for_a_reference_that_checks_none_is_refused() {
        let intel = TrustAnchor::intel_production();
        let doc = document(QUOTE_1018, LOG_1018, report("Verified", REFERENCE_023));
        let synthetic = crate::tdvf::tests::synthetic();
        for (firmware, endorsement) in [
            (Some(synthetic), Some(ENDORSED_1018)),
            (Some(synthetic), None),
            (None, Some(ENDORSED_1018)),
        ] {
            let e = build(&Inputs {
                firmware,
                endorsement,
                ..run_1018(&doc, &intel)
            })
            .unwrap_err();
            assert!(e.contains("checks neither"), "{e}");
        }
    }

    /// SECURITY: one byte of the binary changed, wherever it is, and an empty
    /// file: not the firmware Google endorsed.
    #[test]
    fn a_binary_google_did_not_endorse_is_refused() {
        let run = pinned();
        let good = crate::tdvf::tests::synthetic();
        let mut others = vec![Vec::new()];
        for at in [0, good.len() / 2, good.len() - 1] {
            let mut b = good.to_vec();
            b[at] ^= 1;
            others.push(b);
        }
        for other in others {
            let e = run.build_with(|i| i.firmware = Some(&other)).unwrap_err();
            assert!(e.contains("is not the firmware Google endorsed"), "{e}");
        }
    }

    /// SECURITY: an endorsement of another MRTD than the quote's: our Google's
    /// for this very binary, and Google's own of the real boot. The real boot
    /// with Google's endorsement and another binary is refused on the binary.
    #[test]
    fn an_endorsement_of_another_mrtd_is_refused() {
        let run = pinned();
        let synthetic = crate::tdvf::tests::synthetic();
        let other = google().endorse_binary(synthetic, &[[0x66; 48]]);
        let e = run
            .build_with(|i| i.endorsement = Some(&other))
            .unwrap_err();
        assert!(e.contains("is not in the Google endorsement"), "{e}");

        let mut under_google = pinned();
        under_google.reference = serde_json::from_slice(PINNED_023).unwrap();
        let e = under_google
            .build_with(|i| {
                i.endorsement = Some(ENDORSED_1018);
                i.gce_root_der = crate::gce_endorsement::ROOT_1_DER;
            })
            .unwrap_err();
        assert!(e.contains("is not in the Google endorsement"), "{e}");

        let intel = TrustAnchor::intel_production();
        let doc = document(QUOTE_1018, LOG_1018, report("Verified", PINNED_023));
        let e = build(&Inputs {
            reference: PINNED_023,
            firmware: Some(synthetic),
            endorsement: Some(ENDORSED_1018),
            ..run_1018(&doc, &intel)
        })
        .unwrap_err();
        assert!(e.contains("is not the firmware Google endorsed"), "{e}");
    }

    /// SECURITY: the endorsement stands on the pinned root alone: its signature
    /// altered, or signed under another root than the one pinned, refused.
    #[test]
    fn an_endorsement_the_pinned_root_did_not_sign_is_refused() {
        let run = pinned();
        let mut altered = run.endorsement.clone();
        *altered.last_mut().unwrap() ^= 1;
        let e = run
            .build_with(|i| i.endorsement = Some(&altered))
            .unwrap_err();
        assert!(e.starts_with("Google endorsement: "), "{e}");

        let mut under_google = pinned();
        under_google.reference = serde_json::from_slice(PINNED_023).unwrap();
        let e = under_google
            .build_with(|i| i.gce_root_der = crate::gce_endorsement::ROOT_1_DER)
            .unwrap_err();
        assert!(e.contains("not issued by the pinned root"), "{e}");

        // The reference names the root it was written under: another is refused.
        let e = under_google.build_with(|_| ()).unwrap_err();
        assert!(e.contains("names Google root"), "{e}");
    }

    /// SECURITY: the relay's report names the firmware it measured: another
    /// one, or none, is not the run these files are of.
    #[test]
    fn a_report_that_names_another_firmware_is_refused() {
        let run = pinned();
        let mut other = run.report();
        other["firmware_sha384_hex"] = "53".repeat(48).into();
        let e = run.build_reported(other, |_| ()).unwrap_err();
        assert!(e.contains("relay measured firmware"), "{e}");
        let mut none = run.report();
        none.as_object_mut().unwrap().remove("firmware_sha384_hex");
        let e = run.build_reported(none, |_| ()).unwrap_err();
        assert!(e.contains("names no firmware"), "{e}");
    }

    /// SECURITY: with a firmware that verifies, the reference still pins each
    /// RTMR0 event of the host and the firmware's lowest SVN.
    #[test]
    fn a_verified_firmware_does_not_excuse_the_rest_of_the_reference() {
        let mut run = pinned();
        run.reference["rtmr0"]["events_sha384"]["a3-highgpu-1g"][0] = "ab".repeat(48).into();
        let e = run.build_with(|_| ()).unwrap_err();
        assert!(e.contains("RTMR0 event"), "{e}");
        let mut run = pinned();
        run.reference["mrtd"]["min_svn"] = 3.into();
        let e = run.build_with(|_| ()).unwrap_err();
        assert!(e.contains("below the reference's minimum"), "{e}");
    }

    /// The day is the relay's, read in its document: another one given to the tool would
    /// name the fixtures after it and judge Google's certificate on it. A document that says
    /// no second is refused too.
    #[test]
    fn a_date_that_is_not_the_day_of_the_relays_verification_is_refused() {
        for date in ["2026-10-17", "2026-10-19"] {
            let e = pinned().build_with(|i| i.date = date).unwrap_err();
            assert!(
                e.contains(date) && e.contains("another day") && e.contains(&NOW.to_string()),
                "{e}"
            );
        }
        let intel = TrustAnchor::intel_production();
        let doc = document(QUOTE_1018, LOG_1018, report("Verified", REFERENCE_023));
        let mut doc: serde_json::Value = serde_json::from_slice(&doc).unwrap();
        doc["document"]["server"] = serde_json::json!({});
        let doc = serde_json::to_vec(&doc).unwrap();
        let e = build(&run_1018(&doc, &intel)).unwrap_err();
        assert!(e.contains("attested_at_unix"), "{e}");
    }

    /// The first and the last second of the day are the day's.
    #[test]
    fn the_day_of_a_run_is_whole() {
        let midnight = NOW - NOW % 86_400;
        let of = |at: u64| {
            let doc = serde_json::json!({ "document": { "server": { "attested_at_unix": at } } });
            attested_on("2026-10-18", &doc)
        };
        assert_eq!(of(midnight), Ok(midnight));
        assert_eq!(of(midnight + 86_399), Ok(midnight + 86_399));
        assert!(of(midnight - 1).is_err() && of(midnight + 86_400).is_err());
    }

    /// A date that is no day of the calendar is refused.
    #[test]
    fn a_run_on_a_day_that_does_not_exist_is_refused() {
        let e = pinned().build_with(|i| i.date = "2026-02-30").unwrap_err();
        assert!(e.contains("no such day"), "{e}");
    }

    /// SECURITY: the reference copied is the one the run's relay
    /// checked the log against, named in its report by its digest.
    #[test]
    fn a_reference_the_relay_did_not_take_is_refused() {
        let intel = TrustAnchor::intel_production();
        let mut other = report("Verified", REFERENCE_023);
        other["reference_sha256_hex"] = "d1589ae8".into();
        let doc = document(QUOTE_1018, LOG_1018, other);
        let e = build(&run_1018(&doc, &intel)).unwrap_err();
        assert!(e.contains("another reference"), "{e}");
        let mut none = report("Verified", REFERENCE_023);
        none.as_object_mut().unwrap().remove("reference_sha256_hex");
        let doc = document(QUOTE_1018, LOG_1018, none);
        let e = build(&run_1018(&doc, &intel)).unwrap_err();
        assert!(e.contains("names no reference"), "{e}");
    }

    /// SECURITY: the relay's VERIFIED is its word; the quote is
    /// verified again, to the pinned Intel root, before a byte is written.
    #[test]
    fn a_quote_that_does_not_verify_to_intel_is_refused() {
        let intel = TrustAnchor::intel_production();
        // One byte of the quote's ECDSA signature, after the signed TD report.
        let mut forged = QUOTE_1018.to_vec();
        forged[TD_REPORT.end + 4] ^= 1;
        let doc = document(&forged, LOG_1018, report("Verified", REFERENCE_023));
        let e = build(&run_1018(&doc, &intel)).unwrap_err();
        assert!(e.contains("DCAP"), "{e}");
        // The real quote under another root than Intel's.
        let other = TrustAnchor::RootDer(crate::pcs::tests::fixture_signing(QUOTE_1018).root_der);
        let doc = document(QUOTE_1018, LOG_1018, report("Verified", REFERENCE_023));
        let e = build(&run_1018(&doc, &other)).unwrap_err();
        assert!(e.contains("DCAP"), "{e}");
    }

    /// SECURITY: the relay says VERIFIED under the TEST archive key
    /// too. Without the release key's signature, nothing unless `test_key`,
    /// and then the notes say TEST.
    #[test]
    fn a_reference_not_signed_by_the_release_key_needs_test_key() {
        let intel = TrustAnchor::intel_production();
        let doc = document(QUOTE_1018, LOG_1018, report("Verified", REFERENCE_023));
        let mut i = run_1018(&doc, &intel);
        i.test_key = false;
        let e = build(&i).unwrap_err();
        assert!(e.contains("release archive key"), "{e}");
        i.test_key = true;
        let f = build(&i).expect("a TEST-key run, accepted as such");
        assert!(
            f.notes.iter().any(|n| n.starts_with("TEST")),
            "{:?}",
            f.notes
        );
    }

    /// SECURITY: the provenance is in the measurements file itself,
    /// where a release build reads it (`measurements::resolve_from`).
    #[test]
    fn a_test_key_run_writes_its_provenance_into_the_measurements_file() {
        let intel = TrustAnchor::intel_production();
        let doc = document(QUOTE_1018, LOG_1018, report("Verified", REFERENCE_023));
        let f = build(&run_1018(&doc, &intel)).expect("a TEST-key run");
        let m: serde_json::Value = serde_json::from_slice(&f.files[0].1).unwrap();
        assert_eq!(
            m["provenance"],
            serde_json::json!({ "reference_signed_by": "test-archive-key", "release": false })
        );
    }

    #[test]
    fn nothing_is_written_for_a_run_the_fixtures_do_not_explain() {
        let (quote, root) = quote_1017();
        let good = document_at(ON_1017, &quote, LOG, report("Verified", REFERENCE));
        let refused =
            |doc: &[u8], reference: &[u8]| build(&inputs(doc, reference, &root)).unwrap_err();
        assert!(refused(
            &document_at(ON_1017, &quote, LOG, report("Refused", REFERENCE)),
            REFERENCE
        )
        .contains("not VERIFIED"));
        // A log that does not replay to the quote: one RTMR1 digest changed.
        let mut log = LOG.to_vec();
        let events = ccel::parse(LOG).unwrap();
        let gpt = events
            .iter()
            .find(|e| e.event_type == ccel::EV_EFI_GPT_EVENT)
            .unwrap()
            .sha384()
            .unwrap();
        let at = log.windows(48).position(|w| w == gpt).unwrap();
        log[at] ^= 1;
        assert!(refused(
            &document_at(ON_1017, &quote, &log, report("Verified", REFERENCE)),
            REFERENCE
        )
        .contains("differs from the quote"));
        // A reference of another image: its UKI digest changed.
        let other = String::from_utf8(REFERENCE.to_vec())
            .unwrap()
            .replacen("27a2435a", "27a2435b", 1);
        let doc = document_at(ON_1017, &quote, LOG, report("Verified", other.as_bytes()));
        assert!(refused(&doc, other.as_bytes()).starts_with("reference against this run"));
        // A log cut inside its events: the padding is not all 0xFF.
        let cut = document_at(
            ON_1017,
            &quote,
            &LOG[..LOG.len() - 300],
            report("Verified", REFERENCE),
        );
        assert!(build(&inputs(&cut, REFERENCE, &root)).is_err());
        let mut i = inputs(&good, REFERENCE, &root);
        i.date = "17/10/2026";
        assert!(build(&i).unwrap_err().contains("YYYY-MM-DD"));
    }
}
