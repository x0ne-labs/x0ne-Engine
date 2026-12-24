//! NVIDIA's verdict on a node's GPU, held to claims 4.0 by the proxy itself: `release::verify`,
//! what it runs on the two documents a gateway hands it, whichever of them carries the verdict.
//!
//! Everything is simulated: the node is a record of x0ne-infer's bench (`gpu_td.json`, written by
//! `write_the_gpu_td_that_the_proxys_tests_read` in its `e2e_sdk_tests.rs`), and the tokens are
//! signed here by a throwaway NVIDIA. Their claims are those of NRAS's own tokens of 2026-12-23
//! for an H100, the nonce, the dates and the GPU's serial replaced by the record's.
#![cfg(feature = "dev-node")]

use rcgen::{BasicConstraints, CertificateParams, IsCa, Issuer, KeyPair, SigningKey as _};
use serde_json::{json, Value};
use sha2::{Digest as _, Sha256};
use x0ne_proxy::proxy::KeyRefusal;
use x0ne_proxy::release::{self, DevAnchors, Signed};
use x0ne_sdk::attest::{self, LogMemory, Policy};

/// What NRAS signed for one H100, driver 595.112.13: asked in 4.0, then in 3.0 (error 4024).
const CLAIMS_4: &str = include_str!("../../x0ne-infer/tests/nras_live/gpu0_2026-12-23.claims.json");
const ERROR_4024: &str =
    include_str!("../../x0ne-infer/tests/nras_live/gpu0_2026-12-23_error4024.claims.json");

/// What the user reads before the verifier's words when the claims are not in 4.0.
const OTHER_CLAIMS: &str = "NVIDIA's verdict on the node's GPU is not in the version this proxy \
                            requires (claims 4.0): the node runs an older image, or this proxy \
                            is out of date";
const GPU_REFUSED: &str = "the node's GPU evidence did not verify";

/// The record's OHTTP key configuration, apart from it for the scanner's mark.
#[rustfmt::skip]
const KEY_CONFIG: &str = "AQAgUpVgkiAJxDX/vEywqg2Egtl4ej06o2I1KkFDUvs7z1EABAABAAE="; // gitleaks:allow (a simulated node's public key, no secret)

fn base64(alphabet_end: [u8; 2], pad: bool, bytes: &[u8]) -> String {
    let mut alphabet: Vec<u8> = (b'A'..=b'Z')
        .chain(b'a'..=b'z')
        .chain(b'0'..=b'9')
        .collect();
    alphabet.extend(alphabet_end);
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().fold(0u32, |n, b| (n << 8) | u32::from(*b)) << (8 * (3 - chunk.len()));
        for i in 0..=chunk.len() {
            out.push(alphabet[((n >> (18 - 6 * i)) & 63) as usize] as char);
        }
        if pad {
            out.extend(std::iter::repeat_n('=', 3 - chunk.len()));
        }
    }
    out
}

fn b64url(bytes: &[u8]) -> String {
    base64(*b"-_", false, bytes)
}

/// ES384's `r || s` (RFC 7518, section 3.4), from the DER that rcgen's signer writes.
fn r_and_s(der: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 96];
    let mut rest = &der[2..];
    for half in out.as_chunks_mut::<48>().0 {
        let (n, after) = rest[2..].split_at(usize::from(rest[1]));
        let n = n.strip_prefix(&[0]).unwrap_or(n);
        half[48 - n.len()..].copy_from_slice(n);
        rest = after;
    }
    out
}

/// A throwaway NVIDIA: a P-384 intermediate, the leaf it signed, NRAS's key set over both.
struct Nvidia {
    leaf: KeyPair,
    intermediate: Vec<u8>,
    jwks: String,
}

impl Nvidia {
    fn new() -> Self {
        let key = || KeyPair::generate_for(&rcgen::PKCS_ECDSA_P384_SHA384).unwrap();
        let mut ca = CertificateParams::new(vec![]).unwrap();
        ca.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let ca_key = key();
        let intermediate = ca.self_signed(&ca_key).unwrap().der().to_vec();
        let leaf = key();
        let leaf_der = CertificateParams::new(vec![])
            .unwrap()
            .signed_by(&leaf, &Issuer::new(ca, ca_key))
            .unwrap()
            .der()
            .to_vec();
        let x5c = [&leaf_der, &intermediate].map(|der| base64(*b"+/", true, der));
        let jwks = json!({ "keys": [{ "kid": "test", "kty": "EC", "crv": "P-384", "x5c": x5c }] });
        Nvidia {
            leaf,
            intermediate,
            jwks: jwks.to_string(),
        }
    }

    fn token(&self, claims: &Value) -> String {
        let signed = format!(
            "{}.{}",
            b64url(br#"{"alg":"ES384","kid":"test"}"#),
            b64url(claims.to_string().as_bytes())
        );
        let signature = r_and_s(&self.leaf.sign(signed.as_bytes()).unwrap());
        format!("{signed}.{}", b64url(&signature))
    }
}

/// The recorded node, and the policy the proxy verifies it under.
struct Node {
    now: u64,
    nonce: [u8; 32],
    doc: Value,
    collateral: Value,
    ueid: String,
    policy: Policy,
    nvidia: Nvidia,
}

/// Which of the gateway's two documents carries NVIDIA's verdict: the node's own since
/// 2026-10-28, the collateral for a node before that.
#[derive(Clone, Copy, Debug)]
enum Carrier {
    KeyDocument,
    Collateral,
}

const CARRIERS: [Carrier; 2] = [Carrier::KeyDocument, Carrier::Collateral];

impl Node {
    fn recorded() -> Self {
        let r: Value = serde_json::from_str(include_str!("gpu_td.json")).unwrap();
        let text = |k: &str| r[k].as_str().unwrap().to_string();
        let der = |k: &str| x0ne_proxy::unhex(&text(k)).unwrap();
        let now = r["now_unix"].as_u64().unwrap();
        let json = text("reference_json").into_bytes();
        let (signature, tlog_proof) = release::sign_under_test_keys(&json, now);
        let signed = Signed {
            json,
            signature,
            tlog_proof,
            machine_type: text("machine_type"),
            consistency: None,
        };
        let dev = DevAnchors {
            root_der: der("intel_root_der_hex"),
            gce_root_der: der("gce_root_der_hex"),
        };
        let nvidia = Nvidia::new();
        let mut memory = LogMemory::new();
        let policy =
            release::policy_under(&signed, &signed.tlog_proof, Some(&dev), &mut memory, now)
                .unwrap_or_else(|e| panic!("{}", e.detail));
        // As for a real node (`Policy::production`): the GPU's evidence is required. Its pins
        // are this test's NVIDIA, where a release has NVIDIA's.
        let policy = Policy {
            attest: attest::Attest::CpuGpu,
            nras_pins: vec![x0ne_sdk::nras_test_pin(&nvidia.intermediate).unwrap()],
            ..policy
        };
        let mut doc = r["key_document"].clone();
        doc["key_config_b64"] = KEY_CONFIG.into();
        Node {
            now,
            nonce: x0ne_proxy::unhex_n(&text("nonce_hex")).unwrap(),
            doc,
            collateral: r["collateral"].clone(),
            ueid: text("gpu_ueid"),
            policy,
            nvidia,
        }
    }

    /// NRAS's answer for this node: `gpu`'s claims in a token, and the overall token over it.
    fn answer(&self, overall: bool, gpu: &Value) -> String {
        let doc: attest::KeyDocument = serde_json::from_value(self.doc.clone()).unwrap();
        let nonce = attest::nras_request(&doc, &self.nonce).unwrap()["nonce"].clone();
        let dated = |claims: &Value| {
            let mut c = claims.clone();
            c["eat_nonce"] = nonce.clone();
            (c["iat"], c["nbf"], c["exp"]) =
                (self.now.into(), self.now.into(), (self.now + 3600).into());
            c
        };
        let mut gpu = dated(gpu);
        gpu["ueid"] = self.ueid.clone().into();
        let gpu = self.nvidia.token(&gpu);
        let digest = x0ne_proxy::hex(&Sha256::digest(gpu.as_bytes()));
        let overall = self.nvidia.token(&dated(&json!({
            "iss": "https://nras.attestation.nvidia.com",
            "x-nvidia-overall-att-result": overall,
            "submods": { "GPU-0": ["DIGEST", ["SHA-256", digest]] },
        })));
        json!([["JWT", overall], { "GPU-0": gpu }]).to_string()
    }

    /// The serials of the GPUs the proxy accepts, or what it says to its user: why, and the
    /// verifier's words.
    fn judged(&self, answer: &str, carrier: Carrier) -> Result<Vec<String>, (&str, String)> {
        let (mut doc, mut collateral) = (self.doc.clone(), self.collateral.clone());
        let carries = match carrier {
            Carrier::KeyDocument => &mut doc,
            Carrier::Collateral => &mut collateral,
        };
        carries["nras_answer"] = answer.into();
        carries["nras_jwks"] = self.nvidia.jwks.clone().into();
        match release::verify(&doc, &collateral, &self.policy, &self.nonce, self.now) {
            Ok(key) => Ok(key.gpu_ueids),
            Err(refused) => match KeyRefusal::from(refused) {
                KeyRefusal::Unverified {
                    why,
                    next: None,
                    detail,
                } => Err((why, detail)),
                other => panic!("{other:?}"),
            },
        }
    }
}

fn claims(recorded: &str) -> Value {
    serde_json::from_str(recorded).unwrap()
}

/// The control of every refusal below: this node, this policy and this NVIDIA are accepted.
#[test]
fn a_node_whose_gpu_nvidia_judged_in_claims_4_is_accepted() {
    let node = Node::recorded();
    let answer = node.answer(true, &claims(CLAIMS_4));
    for carrier in CARRIERS {
        let accepted = node.judged(&answer, carrier);
        assert_eq!(accepted, Ok(vec![node.ueid.clone()]), "{carrier:?}");
    }
}

/// SECURITY: a token in claims 3.0, as the nodes of x0ne-cvm 0.2.16 and before carry, names no
/// version: refused though every other claim is met, and the user is told which side is old.
#[test]
fn a_node_whose_gpu_nvidia_judged_in_claims_3_is_refused_in_words_that_say_so() {
    let node = Node::recorded();
    let mut gpu = claims(CLAIMS_4);
    gpu.as_object_mut()
        .unwrap()
        .remove("x-nvidia-gpu-claims-version");
    let mut other = claims(CLAIMS_4);
    other["x-nvidia-gpu-claims-version"] = "5.0".into();
    for (gpu, version) in [(gpu, "null"), (other, "\"5.0\"")] {
        let answer = node.answer(true, &gpu);
        for carrier in CARRIERS {
            let detail = format!(
                "verify_key: gpu: NRAS: per-GPU token GPU-0: x-nvidia-gpu-claims-version is \
                 {version}, not \"4.0\" (code 75)"
            );
            let refused = node.judged(&answer, carrier);
            assert_eq!(refused, Err((OTHER_CLAIMS, detail)), "{carrier:?}");
        }
    }
}

/// SECURITY: NVIDIA's own refusal is not taken for an old node: its verdict is negative, its error
/// code is in the detail. Nor is a claim that fails in 4.0.
#[test]
fn another_refusal_of_the_gpu_is_not_told_as_an_old_node() {
    let node = Node::recorded();
    let mut debug = claims(CLAIMS_4);
    debug["dbgstat"] = "enabled".into();
    for (answer, says) in [
        (
            node.answer(false, &claims(ERROR_4024)),
            "claims: x-nvidia-overall-att-result is not true (NRAS error 4024)",
        ),
        (
            node.answer(true, &debug),
            "per-GPU token GPU-0: dbgstat is \"enabled\", not \"disabled\"",
        ),
    ] {
        for carrier in CARRIERS {
            let detail = format!("verify_key: gpu: NRAS: {says} (code 75)");
            let refused = node.judged(&answer, carrier);
            assert_eq!(refused, Err((GPU_REFUSED, detail)), "{carrier:?}");
        }
    }
}
