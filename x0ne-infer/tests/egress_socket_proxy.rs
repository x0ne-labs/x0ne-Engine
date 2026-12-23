//! Through a Unix socket, the attestation calls carry no proxy credentials
//! from the environment to the process on the socket. A file of its own: the
//! test sets `HTTP_PROXY` and `ALL_PROXY` for its whole process.

use std::sync::{Arc, Mutex};

use x0ne_infer::nras_http::{self as nras, Egress};

/// A user and password in the proxy variables; the canary is the password.
const PROXY: &str = "http://u:CANARY@127.0.0.1:1";

/// SECURITY: with proxy credentials in the environment, none of the four
/// calls through the socket carries a `Proxy-Authorization` header or any
/// header holding the password.
#[tokio::test]
async fn egress_socket_carries_no_proxy_credentials() {
    for var in ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"] {
        std::env::set_var(var, PROXY);
    }
    for var in ["NO_PROXY", "no_proxy", "REQUEST_METHOD"] {
        std::env::remove_var(var);
    }
    let seen: Arc<Mutex<Vec<axum::http::HeaderMap>>> = Arc::default();
    let record = seen.clone();
    let app = axum::Router::new().fallback(move |req: axum::extract::Request| {
        let record = record.clone();
        async move {
            use axum::response::IntoResponse as _;
            record.lock().unwrap().push(req.headers().clone());
            match req.uri().path() {
                "/nras/attest" => {
                    axum::Json(serde_json::json!([["JWT", "o.o.o"], {"GPU-0": "g.g.g"}]))
                        .into_response()
                }
                "/nras/jwks" => {
                    axum::Json(serde_json::json!({"keys": [{"kty": "EC"}]})).into_response()
                }
                "/pcs/collateral" => ([("TCB-Info-Issuer-Chain", "a%20b")], "{}").into_response(),
                _ => vec![0x30u8, 0x01, 0x00].into_response(),
            }
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s");
    let listener = tokio::net::UnixListener::bind(&path).unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let egress = Egress::socket(&path);

    let req = x0ne_infer::nras_client::AttestRequest {
        nonce: "0".repeat(64),
        evidence_list: Vec::new(),
        arch: "HOPPER".into(),
        claims_version: x0ne_infer::nras::CLAIMS_VERSION.into(),
    };
    nras::attest_gpu(nras::EGRESS_NRAS_ATTEST_URL, &req, None, &egress)
        .await
        .unwrap();
    nras::fetch_jwks(nras::EGRESS_NRAS_JWKS_URL, &egress)
        .await
        .unwrap();
    let collateral = format!("{}/collateral", nras::EGRESS_PCS_URL);
    nras::fetch_pcs_collateral(&collateral, &egress)
        .await
        .unwrap();
    nras::fetch_pcs_der(nras::EGRESS_ROOT_CRL_URL, &egress)
        .await
        .unwrap();

    // The password as it would travel: plain, or in a Basic credential.
    let basic = {
        use base64::Engine as _;
        base64::engine::general_purpose::STANDARD.encode("u:CANARY")
    };
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 4, "requests on the socket");
    for headers in seen.iter() {
        assert!(
            !headers.contains_key(axum::http::header::PROXY_AUTHORIZATION),
            "{headers:?}"
        );
        for (name, value) in headers {
            let value = String::from_utf8_lossy(value.as_bytes());
            assert!(
                !value.contains("CANARY") && !value.contains(&basic),
                "{name}: {value}"
            );
        }
    }
}
