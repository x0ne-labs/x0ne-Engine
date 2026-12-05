//! The attestation evidence a caller is handed by a party it does not trust
//! (the relay, the TD's host), read before any signature settles anything:
//! the TDX quote and its PCK chain, the CC event log, an SEV-SNP report and
//! its VCEK, then the whole verdict `attest::verify_quote` gives on the run's
//! real evidence with one piece replaced. The parsers are x0ne-infer's, the
//! same files the SDK compiles (`#[path]`).
//!
//! The first byte picks the case:
//! - 0: a TDX quote: header, claims, `tdx_quote::verify`, `pcs::verify_tdx_chain`;
//! - 1: an event log: parse, replay, and what `ccel::encode` writes of it
//!   parses back to the same events;
//! - 2: an SEV-SNP evidence payload: report, then the VCEK's DER;
//! - 3, 4: the whole verdict with the quote (3) or the event log (4) replaced;
//! - 5: the whole verdict with one of Intel's or Google's answers replaced.
//!
//! Held, beyond "no panic", as `x0ne-sdk/tests/hostile_bytes.rs` holds it:
//! evidence that changed is refused, or the verdict is the intact one's,
//! field for field, the PCK's fingerprint aside (`same`); a quote whose
//! signed bytes changed is refused.

#![no_main]

use base64::Engine as _;
use libfuzzer_sys::fuzz_target;
use sha2::{Digest, Sha256, Sha512};
use std::sync::OnceLock;
use x0ne_sdk::attest::{self, Collateral, Policy, SignedReference, VerifiedQuote};

const QUOTE: &[u8] =
    include_bytes!("../../x0ne-infer/tests/run_fixtures/gce-a3-tdx-2026-10-18.quote");
const CCEL: &[u8] =
    include_bytes!("../../x0ne-infer/tests/run_fixtures/gce-a3-tdx-2026-10-18.ccel");
const REFERENCE_PINNED: &[u8] =
    include_bytes!("../../x0ne-infer/tests/run_fixtures/x0ne-cvm-0.2.3-rtmr0-pinned.json");
const FIRMWARE_SHA384: &str = "53c558fe06714203d7428484c46ee7c0b9df748a9789e173421c28d097115b30efb8476304617532488ab40c3122db88";
const CFV_SHA384: &str = "4e1221cf6f7815beec39a994bff99142ed305210e2735b1134fc8ef363923cbdcca91fa71e2e25ee8e689fb7d2c075bf";
const MACHINE: &str = "a3-highgpu-1g";
const ENDORSEMENT: &[u8] =
    include_bytes!("../../x0ne-infer/tests/gce_endorsement_tdx_c1ee9c16.binarypb");
const TCB: &str =
    include_str!("../../x0ne-infer/tests/pcs_live/2026-10-22/tcb_info_00806f050000_early.json");
const QE: &str = include_str!("../../x0ne-infer/tests/pcs_live/2026-10-22/qe_identity_early.json");
const CRL: &[u8] =
    include_bytes!("../../x0ne-infer/tests/pcs_live/2026-10-22/pck_crl_platform.der");
const TCB_CHAIN: &str = include_str!("../../x0ne-infer/tests/pcs_live/tcb_issuer_chain.pem");
const QE_CHAIN: &str = include_str!("../../x0ne-infer/tests/pcs_live/qe_issuer_chain.pem");
const ROOT_CA_CRL: &[u8] =
    include_bytes!("../../x0ne-infer/tests/pcs_live/2026-10-23/root_ca_crl.der");
/// 2026-10-22, the day the collateral was fetched.
const NOW: u64 = 1_792_666_540;
// What the run's quote binds (`tests/real_quote_2026_10_18.rs`).
const SESSION_NONCE: &str = "0e4309d4f93f2f8b74bdc1bd4485ef5b37d83778aabad6e08e6d2caa56d0ddd5";
const SESSION_PUBKEY: &str = "96dbaeb08eca9927f7816c66ceaa0c0047fdbeced5b87b7098273f85f8fcf58b";
const TLS_SPKI_SHA256: &str = "10220d5ab17f39e4a3782aa2c44c986799886aec5750c0c310e6a831fdfe4538";
const CONFIG: &str = r#"{"schema":"x0ne-engine/cloud-config/v1","model":"qwen3:32b","client_spki_sha256":"55cd175f360c4ffc1a784d79cf991b95c6f03b637c9ee08ff4102a7116e0c9a6","client_nonce":"04025646154239a270373a4a6cfac613fd918844793a0824cfab93326a4f077e","expires_at_unix":1792348209,"attest":"cpu+gpu","listen_port":443,"max_completion_tokens":4096}"#;
/// Header and TD report body: what the attestation key signs.
const SIGNED: usize = 632;

fn unhex<const N: usize>(s: &str) -> [u8; N] {
    let v: Vec<u8> = (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect();
    v.try_into().unwrap()
}

fn b64(b: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(b)
}

struct Run {
    policy: Policy,
    collateral: Collateral,
    bound: [u8; 64],
    control: VerifiedQuote,
}

fn run() -> &'static Run {
    static R: OnceLock<Run> = OnceLock::new();
    R.get_or_init(|| {
        let mut h = Sha512::new();
        h.update(b"x0ne-infer/v2");
        h.update(unhex::<32>(SESSION_NONCE));
        h.update(unhex::<32>(SESSION_PUBKEY));
        h.update(unhex::<32>(TLS_SPKI_SHA256));
        h.update(Sha256::digest(CONFIG.as_bytes()));
        let bound: [u8; 64] = h.finalize().into();
        let collateral = Collateral {
            tcb_info: TCB.into(),
            tcb_info_chain_pem: TCB_CHAIN.into(),
            qe_identity: QE.into(),
            qe_identity_chain_pem: QE_CHAIN.into(),
            pck_crl_der_b64: b64(CRL),
            root_ca_crl_der_b64: b64(ROOT_CA_CRL),
            gce_endorsement_b64: b64(ENDORSEMENT),
            ..Collateral::default()
        };
        let (signature, tlog_proof) = attest::sign_reference_under_test_keys(REFERENCE_PINNED, NOW);
        let reference = attest::admit_reference_under_test_keys(
            &SignedReference {
                json: REFERENCE_PINNED,
                signature: &signature,
                tlog_proof: &tlog_proof,
            },
            &mut attest::LogMemory::new(),
            None,
            NOW,
        )
        .expect("signed and logged");
        let policy = Policy::production(reference, MACHINE)
            .with_strict_tcb()
            .with_firmware_measured_elsewhere(attest::FirmwareMeasuredElsewhere {
                sha384_hex: FIRMWARE_SHA384.into(),
                cfv_sha384: unhex(CFV_SHA384),
            });
        let control = attest::verify_quote(QUOTE, CCEL, &bound, &collateral, &policy, NOW)
            .expect("the run's evidence verifies");
        Run {
            policy,
            collateral,
            bound,
            control,
        }
    })
}

fn verify(quote: &[u8], ccel: &[u8], col: &Collateral) -> Option<VerifiedQuote> {
    let r = run();
    attest::verify_quote(quote, ccel, &r.bound, col, &r.policy, NOW).ok()
}

/// The verdict on the intact evidence. The PCK's fingerprint is the digest
/// of the whole certificate, whose bytes after its signed part can be
/// written in more than one way: it is left out.
fn same(v: &VerifiedQuote) -> bool {
    let control = &run().control;
    let mut v = v.clone();
    v.pck_sha256_hex.clone_from(&control.pck_sha256_hex);
    v == *control
}

fuzz_target!(|data: &[u8]| {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };
    match mode % 6 {
        0 => {
            let _ = x0ne_confidential::tdx_quote::check_header(rest);
            let _ = x0ne_confidential::tdx_quote::parse(rest);
            let _ = x0ne_confidential::tdx_quote::verify(rest, &[0; 64]);
            let anchor = x0ne_infer::pcs::TrustAnchor::intel_production();
            let _ = x0ne_infer::pcs::verify_tdx_chain(rest, &anchor, NOW);
        }
        1 => {
            if let Ok((events, end)) = x0ne_infer::ccel::parse_with_end(rest) {
                assert!(end <= rest.len());
                let _ = x0ne_infer::ccel::replay(&events);
                let again = x0ne_infer::ccel::parse(&x0ne_infer::ccel::encode(&events));
                assert_eq!(
                    again.as_ref(),
                    Ok(&events),
                    "an encoded log reads back otherwise"
                );
            }
        }
        2 => {
            let _ = x0ne_confidential::snp_report::parse(rest);
            let _ = x0ne_infer::snp::evidence_product(rest);
            let _ = x0ne_infer::snp::signed_body_without_report_data(rest);
        }
        3 => {
            if let Some(v) = verify(rest, CCEL, &run().collateral) {
                assert!(
                    rest.get(..SIGNED) == Some(&QUOTE[..SIGNED]),
                    "a quote with changed signed bytes is believed"
                );
                assert!(same(&v), "a changed quote gives another verdict");
            }
        }
        4 => {
            if let Some(v) = verify(QUOTE, rest, &run().collateral) {
                assert!(
                    v == run().control,
                    "a changed event log gives another verdict"
                );
            }
        }
        _ => {
            let Some((&which, bytes)) = rest.split_first() else {
                return;
            };
            let mut col = run().collateral.clone();
            let text = String::from_utf8_lossy(bytes).into_owned();
            match which % 7 {
                0 => col.tcb_info = text,
                1 => col.tcb_info_chain_pem = text,
                2 => col.qe_identity = text,
                3 => col.qe_identity_chain_pem = text,
                // The DER fields: the bytes under the base64, or its spelling.
                4 if which & 8 == 0 => col.pck_crl_der_b64 = b64(bytes),
                5 if which & 8 == 0 => col.root_ca_crl_der_b64 = b64(bytes),
                6 if which & 8 == 0 => col.gce_endorsement_b64 = b64(bytes),
                4 => col.pck_crl_der_b64 = text,
                5 => col.root_ca_crl_der_b64 = text,
                _ => col.gce_endorsement_b64 = text,
            }
            if let Some(v) = verify(QUOTE, CCEL, &col) {
                assert!(
                    v == run().control,
                    "changed collateral gives another verdict"
                );
            }
        }
    }
});
