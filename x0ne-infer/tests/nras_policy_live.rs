//! The per-GPU NRAS policy (`nras::gpu_policy`) and the claims required true
//! (`nras::REQUIRED_TRUE_PER_GPU`) accept the claims of the production tokens
//! of the cloud runs of 2026-10-17 and 2026-10-18 and of the H100 of 2026-12-23, as
//! NRAS signed them (provenance in VENDORED.md). The refusals are tested on
//! signed fixtures in `nras.rs`.

const CLAIMS: [(&str, &str); 3] = [
    (
        "2026-10-17",
        include_str!("nras_live/gpu0_2026-10-17.claims.json"),
    ),
    (
        "2026-10-18",
        include_str!("nras_live/gpu0_2026-10-18.claims.json"),
    ),
    (
        "2026-12-23",
        include_str!("nras_live/gpu0_2026-12-23.claims.json"),
    ),
];

#[test]
fn the_production_tokens_meet_the_gpu_policy() {
    for (day, json) in CLAIMS {
        let c: serde_json::Value = serde_json::from_str(json).expect("JSON claims");
        assert_eq!(c["measres"], "success", "{day}");
        for claim in x0ne_infer::nras::REQUIRED_TRUE_PER_GPU {
            assert_eq!(c[*claim], true, "{day}: {claim}");
        }
        for chain in x0ne_infer::nras::CERT_CHAINS_PER_GPU {
            assert!(c[*chain].is_object(), "{day}: {chain} is {}", c[*chain]);
        }
        x0ne_infer::nras::gpu_policy(&c).unwrap_or_else(|e| panic!("{day}: {e}"));
        let mut revoked = c.clone();
        revoked["x-nvidia-gpu-vbios-rim-cert-chain"]["x-nvidia-cert-ocsp-status"] =
            serde_json::json!("revoked");
        assert!(x0ne_infer::nras::gpu_policy(&revoked).is_err(), "{day}");
    }
}

/// One evidence, driver 595.112.13, judged twice by NRAS on 2026-12-23: in
/// the claims version this crate asks for it passes, in 3.0 it is error 4024.
#[test]
fn one_evidence_passes_in_the_version_asked_for_and_not_in_3_0() {
    let asked: serde_json::Value = serde_json::from_str(CLAIMS[2].1).expect("JSON claims");
    let version = x0ne_infer::nras::CLAIMS_VERSION;
    assert_eq!(asked["x-nvidia-gpu-claims-version"], version);
    assert!(asked["x-nvidia-mismatch-opaque-data-records"].is_null());
    let error = include_str!("nras_live/gpu0_2026-12-23_error4024.claims.json");
    let error: serde_json::Value = serde_json::from_str(error).expect("JSON claims");
    assert_eq!(error["x-nvidia-error-details"]["code"], 4024);
    assert!(error.get("x-nvidia-gpu-claims-version").is_none());
    assert!(error["measres"].is_null());
    assert!(x0ne_infer::nras::gpu_policy(&error).is_err());
}
