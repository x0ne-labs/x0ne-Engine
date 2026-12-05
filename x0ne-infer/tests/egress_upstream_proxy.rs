//! The egress process (`x0ne-infer egress`) dials its routes' upstreams
//! itself: no proxy of the environment applies to them, and no proxy
//! credential reaches them. A file of its own: the test sets `HTTP_PROXY` and
//! `ALL_PROXY` for its whole process.

use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

use x0ne_infer::egress::{serve, Upstream};
use x0ne_infer::nras_http::{self as nras, Egress};

/// SECURITY: with proxy credentials in the environment, pointing at a
/// listener that counts what reaches it, the egress process sends the JWKS
/// call straight to its upstream: the proxy counts nothing, and the
/// upstream sees an origin-form request with no `Proxy-Authorization` and
/// no header holding the password.
#[tokio::test]
async fn egress_upstream_takes_no_proxy_from_the_environment() {
    // The proxy: counts each connection and closes it unanswered.
    let proxy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_addr = proxy.local_addr().unwrap();
    proxy.set_nonblocking(true).unwrap();
    let proxy = tokio::net::TcpListener::from_std(proxy).unwrap();
    let proxied = Arc::new(AtomicUsize::new(0));
    let count = proxied.clone();
    tokio::spawn(async move {
        while let Ok((conn, _)) = proxy.accept().await {
            count.fetch_add(1, SeqCst);
            drop(conn);
        }
    });
    for var in ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"] {
        std::env::set_var(var, format!("http://u:CANARY@{proxy_addr}"));
    }
    for var in ["NO_PROXY", "no_proxy", "REQUEST_METHOD"] {
        std::env::remove_var(var);
    }

    // The upstream: records each request's target and headers.
    let seen: Arc<Mutex<Vec<(String, axum::http::HeaderMap)>>> = Arc::default();
    let record = seen.clone();
    let app = axum::Router::new().fallback(move |req: axum::extract::Request| {
        let record = record.clone();
        async move {
            record
                .lock()
                .unwrap()
                .push((req.uri().to_string(), req.headers().clone()));
            axum::Json(serde_json::json!({"keys": [{"kty": "EC"}]}))
        }
    });
    let upstream = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", upstream.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(upstream, app).await.unwrap() });

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("s");
    let listener = tokio::net::UnixListener::bind(&path).unwrap();
    let up = Upstream {
        nras_attest: format!("{base}/v4/attest/gpu"),
        nras_jwks: format!("{base}/.well-known/jwks.json"),
        pcs_base: base.clone(),
        root_crl: format!("{base}/root.crl"),
    };
    tokio::spawn(async move { serve(listener, up, None).await.unwrap() });

    let jwks = nras::fetch_jwks(nras::EGRESS_NRAS_JWKS_URL, &Egress::socket(&path)).await;
    let basic = {
        use base64::Engine as _;
        base64::engine::general_purpose::STANDARD.encode("u:CANARY")
    };
    assert_eq!(proxied.load(SeqCst), 0, "connections to the proxy");
    let jwks = jwks.unwrap();
    assert_eq!(jwks["keys"][0]["kty"], "EC");
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1, "requests upstream");
    let (target, headers) = &seen[0];
    assert_eq!(target, "/.well-known/jwks.json", "not origin-form");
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
