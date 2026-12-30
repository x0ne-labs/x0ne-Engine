//! The proxy fails closed on its real code (`Attested`, `gateway_client`, the built binary):
//! what does not verify sends nothing, an unverified certificate included; it listens on the
//! loopback only, and no secret reaches the terminal.

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, Method, Uri};
use axum::Router;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt as _;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use x0ne_proxy::proxy::{self, Anchor, Attested, Proxy};
use x0ne_proxy::release::{DevAnchors, Signed, DEV_BUILD};

const MODEL: &str = "qwen3:0.6b";
/// What only the client may hold: its question, its key's secret half, its local token.
const QUESTION: &str = "tangerine quorum seventeen";
const KEY_SECRET: &str = "k3y-s3cr3t-half";
const LOCAL_TOKEN: &str = "l0cal-t0ken-s3cr3t";

/// Every request that reached the gateway, as one line: method, path, bearer, body.
type Seen = Arc<Mutex<Vec<String>>>;

async fn record(
    State(seen): State<Seen>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> &'static str {
    let bearer = headers.get("authorization");
    let body = String::from_utf8_lossy(&body);
    seen.lock()
        .unwrap()
        .push(format!("{method} {uri} {bearer:?} {body}"));
    "{}"
}

/// A gateway that answers every request and keeps a trace of it.
async fn gateway() -> (String, Seen) {
    let seen = Seen::default();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let app = Router::new().fallback(record).with_state(seen.clone());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    (url, seen)
}

fn api_key() -> String {
    format!("x0ne-sk-k1.{KEY_SECRET}")
}

/// A reference this build refuses: it is not signed under the pinned release key
/// (99), and the development one is not signed under the TEST key.
fn refused_anchor(dev: bool) -> Anchor {
    Anchor {
        release: Signed {
            json: b"{}".to_vec(),
            signature: Vec::new(),
            tlog_proof: String::new(),
            machine_type: "a3-highgpu-1g".into(),
            consistency: None,
        },
        dev: dev.then(|| DevAnchors {
            root_der: Vec::new(),
            gce_root_der: Vec::new(),
        }),
    }
}

/// The proxy's router on the loopback, with the real key source.
async fn proxy_in_front_of(gateway: &str, dev: bool) -> String {
    proxy_pinning(gateway, refused_anchor(dev), dev).await
}

/// [`proxy_in_front_of`], with `anchor` for the reference of [`MODEL`].
async fn proxy_pinning(gateway: &str, anchor: Anchor, dev: bool) -> String {
    let http = reqwest::Client::new();
    let anchors = BTreeMap::from([(MODEL.to_string(), anchor)]);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p = Arc::new(Proxy {
        gateway: gateway.to_string(),
        api_key: api_key(),
        pins: BTreeMap::from([(MODEL.to_string(), "ab".repeat(32))]),
        keys: Box::new(Attested::new(
            gateway,
            &api_key(),
            http.clone(),
            anchors,
            None,
        )),
        reuse: proxy::Reuse::new(proxy::DEFAULT_KEY_MAX_AGE_SECS),
        http,
        local_token: None,
        bound: l.local_addr().unwrap(),
        dev,
        retries: proxy::RetryGuard::new(true),
    });
    let base = format!("http://{}/v1", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, proxy::router(p)).await.unwrap() });
    base
}

#[tokio::test]
async fn a_key_that_does_not_verify_sends_neither_the_question_nor_the_api_key() {
    let (gw, seen) = gateway().await;
    for dev in [false, true] {
        let base = proxy_in_front_of(&gw, dev).await;
        for stream in [false, true] {
            let r = reqwest::Client::new()
                .post(format!("{base}/chat/completions"))
                .json(&json!({ "model": MODEL, "stream": stream,
                    "messages": [{ "role": "user", "content": QUESTION }] }))
                .send()
                .await
                .unwrap();
            assert_eq!(r.status(), 502);
            let v: Value = r.json().await.unwrap();
            assert_eq!(v["error"]["code"], "td_key_refused", "{v}");
            let text = v.to_string();
            assert!(
                !text.contains("tangerine") && !text.contains(KEY_SECRET),
                "{text}"
            );
        }
    }
    let seen = seen.lock().unwrap();
    assert!(seen.is_empty(), "requests reached the gateway: {seen:?}");
}

fn spawn_bin(args: &[&str]) -> tokio::process::Child {
    tokio::process::Command::new(env!("CARGO_BIN_EXE_x0ne-proxy"))
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap()
}

/// This build's x0ne-proxy. One still running after 20 s is killed: the test fails.
async fn run_bin(args: &[&str]) -> (Option<i32>, String) {
    let child = spawn_bin(args);
    let out = tokio::time::timeout(Duration::from_secs(20), child.wait_with_output())
        .await
        .expect("x0ne-proxy exits by itself")
        .unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// `--retry-guard off` lets a client's marked retry without an `Idempotency-Key` through as a new
/// request: the proxy says so on stderr as it starts, before it reads any file, so the warning
/// is there whatever becomes of the start. On, by the flag or by default, it is not said.
#[tokio::test]
async fn the_binary_warns_at_its_start_when_the_retry_guard_is_off() {
    let common = [
        "--gateway",
        "https://gateway.invalid",
        "--key-file",
        "/nonexistent/x0ne.key",
        "--pins",
        "/nonexistent/pins.toml",
    ];
    let with = |extra: &[&'static str]| [&common[..], extra].concat();
    let warning = "WARNING: --retry-guard off";
    let (code, err) = run_bin(&with(&["--retry-guard", "off"])).await;
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains(warning), "{err}");
    assert!(err.contains("may be billed twice"), "{err}");
    assert_eq!(err.matches(warning).count(), 1, "{err}");
    // Said before the first file is read, which stops this start.
    let stopped = err.find("--key-file: ").expect("the start stops on a file");
    assert!(err.find(warning).unwrap() < stopped, "{err}");
    let guarded: [&[&'static str]; 2] = [&["--retry-guard", "on"], &[]];
    for on in guarded {
        let (code, err) = run_bin(&with(on)).await;
        assert_eq!(code, Some(1), "{err}");
        assert!(err.contains("x0ne-proxy: --key-file: "), "{err}");
        assert!(!err.contains("retry-guard"), "{err}");
    }
}

/// Started on pins whose log proof ended on 2026-12-17, with no gateway to give a newer one, the
/// binary says first that it did not start and what to do, once, then the verifier's detail.
#[cfg(not(feature = "dev-node"))]
#[tokio::test]
async fn the_binary_says_what_to_do_when_its_log_proof_is_too_old() {
    let tmp = tempfile::tempdir().unwrap();
    let key = write(tmp.path(), "x0ne.key", &format!("{}\n", api_key()), 0o600);
    let pins = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/pins/x0ne-cvm-0.2.14/pins.toml"
    );
    let (code, err) = run_bin(&[
        "--gateway",
        "http://127.0.0.1:9",
        "--key-file",
        &key,
        "--pins",
        pins,
    ])
    .await;
    assert_eq!(code, Some(1), "{err}");
    let last = err.lines().last().unwrap();
    assert!(
        last.starts_with(
            "x0ne-proxy did not start: the log proof in your pins is too old and the gateway gave \
             none it can use. Write new pins from the pins.json of x0ne's chat page, then start \
             x0ne-proxy again. qwen3:8b: release: "
        ) && last.contains("checkpoint stale: 0 of its cosignatures are within")
            && last.ends_with("(code 100)"),
        "{err}"
    );
    assert!(!err.contains("READY"), "{err}");
}

#[tokio::test]
async fn the_binary_listens_on_the_loopback_only() {
    let common = [
        "--gateway",
        "https://gateway.invalid",
        "--key-file",
        "/nonexistent/x0ne.key",
        "--pins",
        "/nonexistent/pins.toml",
    ];
    let with = |extra: &[&'static str]| [&common[..], extra].concat();
    for listen in ["0.0.0.0:8627", "[::]:8627", "192.0.2.10:8627"] {
        let (code, err) = run_bin(&with(&["--listen", listen])).await;
        assert_eq!(code, Some(1), "{err}");
        assert!(err.contains(&format!("--listen {listen}:")), "{err}");
    }
    let (code, err) = run_bin(&with(&["--listen", "localhost:8627"])).await;
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains("--listen: expected <ip>:<port>"), "{err}");
    // No switch opens another address: another machine comes in through a tunnel.
    let (code, err) = run_bin(&with(&["--listen", "0.0.0.0:8627", "--allow-non-loopback"])).await;
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains("unknown option --allow-non-loopback"), "{err}");
    // The default and the loopback pass: what stops them is the absent key file.
    for extra in [
        &[][..],
        &["--listen", "127.0.0.1:8627"][..],
        &["--listen", "[::1]:8627"][..],
    ] {
        let (code, err) = run_bin(&with(extra)).await;
        assert_eq!(code, Some(1), "{err}");
        assert!(err.contains("x0ne-proxy: --key-file: "), "{err}");
    }
}

/// 2026-12-22: a key pasted where a file's name goes, or credentials in the
/// gateway's address, came back whole on stderr. The option is named, and why; never its value.
#[tokio::test]
async fn a_start_refused_names_the_option_and_never_repeats_a_value_that_may_be_a_secret() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let key = write(d, "x0ne.key", &format!("{}\n", api_key()), 0o600);
    let token = write(d, "local.token", LOCAL_TOKEN, 0o600);
    let pasted = api_key();
    let with_credentials = format!("https://user:{KEY_SECRET}@gateway.invalid");
    let as_a_host = format!("http://{KEY_SECRET}.invalid");
    let start = |gateway: &'static str, key_file: &'static str, token_file: &'static str| {
        [
            "--gateway",
            gateway,
            "--key-file",
            key_file,
            "--local-token-file",
            token_file,
            "--pins",
            "/nonexistent/pins.toml",
        ]
    };
    // Leaked for the test's life: the arguments of four starts.
    let own = |s: &str| -> &'static str { Box::leak(s.to_string().into_boxed_str()) };
    let (key, token) = (own(&key), own(&token));
    let gateway = "https://gateway.invalid";
    let short = own(&write(d, "short.token", "OutOfDate", 0o600));
    let (code, err) = run_bin(&start(gateway, key, short)).await;
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains("x0ne-proxy: --local-token-file: "), "{err}");
    assert!(err.contains("16 characters"), "{err}");
    assert!(!err.contains("OutOfDate"), "a secret on stderr: {err}");
    for (option, args) in [
        ("--key-file: ", start(gateway, own(&pasted), token)),
        ("--local-token-file: ", start(gateway, key, LOCAL_TOKEN)),
        ("--gateway: ", start(own(&with_credentials), key, token)),
        ("--gateway: ", start(own(&as_a_host), key, token)),
    ] {
        let (code, err) = run_bin(&args).await;
        assert_eq!(code, Some(1), "{err}");
        assert!(err.contains(&format!("x0ne-proxy: {option}")), "{err}");
        for secret in [KEY_SECRET, LOCAL_TOKEN] {
            assert!(!err.contains(secret), "a secret on stderr: {err}");
        }
    }
    // Every other place a key can be pasted in: until 2026-12-22 most of them said it whole.
    // Another key than the file's, which `say` strikes out once it is read.
    let pasted = "x0ne-sk-k2.an0th3r-h4lf";
    let good = start(gateway, key, token);
    let but_pins = &good[..6];
    let (as_an_option, with_a_value) = (format!("--{pasted}"), format!("--{pasted}=1"));
    // As long as a token of `openssl rand -hex 16`, and of an option's letters.
    let as_a_token = format!("--an0th3r{}", "0".repeat(25));
    for (says, args) in [
        ("--listen: ", [&good[..], &["--listen", pasted]].concat()),
        ("--pins: ", [but_pins, &["--pins", pasted]].concat()),
        (
            "--log-memory-dir: ",
            [&good[..], &["--log-memory-dir", pasted]].concat(),
        ),
        (
            "unknown option",
            [&good[..], &[own(&as_an_option), "1"]].concat(),
        ),
        (
            "unknown option",
            [&good[..], &[own(&as_a_token), "1"]].concat(),
        ),
        (
            "an option and its value",
            [&good[..], &[own(&with_a_value)]].concat(),
        ),
        ("unexpected argument", [&good[..], &[pasted]].concat()),
        ("--tcb: ", [&good[..], &["--tcb", pasted]].concat()),
        (
            "--retry-guard: ",
            [&good[..], &["--retry-guard", pasted]].concat(),
        ),
        (
            "--key-max-age-secs: ",
            [&good[..], &["--key-max-age-secs", pasted]].concat(),
        ),
    ] {
        let (code, err) = run_bin(&args).await;
        assert_eq!(code, Some(1), "{says}{err}");
        assert!(err.contains(says), "{says}{err}");
        assert!(!err.contains("an0th3r"), "a secret on stderr: {err}");
    }
}

fn write(dir: &Path, name: &str, text: &str, mode: u32) -> String {
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(mode)).unwrap();
    p.to_str().unwrap().to_string()
}

#[tokio::test]
async fn a_proxy_whose_references_do_not_verify_exits_before_it_listens_sends_or_says_a_secret() {
    let (gw, seen) = gateway().await;
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let key = write(d, "x0ne.key", &format!("{}\n", api_key()), 0o600);
    let token = write(d, "local.token", LOCAL_TOKEN, 0o600);
    for f in [
        "reference.json",
        "reference.json.sig",
        "reference.json.tlog-proof",
    ] {
        write(d, f, "{}", 0o644);
    }
    let pins = write(
        d,
        "pins.toml",
        &format!(
            "[models.\"{MODEL}\"]\ndigest_hex = \"{}\"\nreference_file = \"reference.json\"\n\
             signature_file = \"reference.json.sig\"\ntlog_proof_file = \"reference.json.tlog-proof\"\n\
             machine_type = \"a3-highgpu-1g\"\n",
            "ab".repeat(32)
        ),
        0o644,
    );
    let (code, err) = run_bin(&[
        "--gateway",
        &gw,
        "--key-file",
        &key,
        "--pins",
        &pins,
        "--local-token-file",
        &token,
        "--listen",
        "127.0.0.1:0",
    ])
    .await;
    assert_eq!(code, Some(1), "{err}");
    assert!(!err.contains("READY"), "{err}");
    let why = if DEV_BUILD {
        "TEST release key"
    } else {
        "(code 99)"
    };
    assert!(err.contains(why), "{err}");
    for secret in [KEY_SECRET, LOCAL_TOKEN] {
        assert!(!err.contains(secret), "a secret on stderr: {err}");
    }
    let seen = seen.lock().unwrap();
    assert!(seen.is_empty(), "requests reached the gateway: {seen:?}");
}

/// A TLS server on the loopback whose certificate no public root signs, as a
/// gateway in the middle would show; it answers 200 to whoever completes the handshake.
async fn untrusted_tls_server() -> (String, reqwest::Certificate, Seen) {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    use tokio_rustls::rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
    let ck = rcgen::generate_simple_self_signed(vec!["127.0.0.1".to_string()]).unwrap();
    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(ck.signing_key.serialize_der()));
    // The workspace test build enables both ring and aws-lc-rs (2026-12-18): no
    // process default exists, so the provider is named here.
    let ring = Arc::new(tokio_rustls::rustls::crypto::ring::default_provider());
    let config = tokio_rustls::rustls::ServerConfig::builder_with_provider(ring)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![ck.cert.der().clone()], key)
        .unwrap();
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("https://{}", l.local_addr().unwrap());
    let seen = Seen::default();
    let kept = seen.clone();
    tokio::spawn(async move {
        loop {
            let (tcp, _) = l.accept().await.unwrap();
            let Ok(mut tls) = acceptor.accept(tcp).await else {
                continue;
            };
            let mut buf = vec![0u8; 4096];
            let n = tls.read(&mut buf).await.unwrap_or(0);
            kept.lock()
                .unwrap()
                .push(String::from_utf8_lossy(&buf[..n]).into_owned());
            let ok = b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}";
            let _ = tls.write_all(ok).await;
            let _ = tls.shutdown().await;
        }
    });
    let cert = reqwest::Certificate::from_der(ck.cert.der()).unwrap();
    (url, cert, seen)
}

#[tokio::test]
async fn the_gateway_client_sends_nothing_past_a_certificate_it_cannot_verify() {
    let (url, cert, seen) = untrusted_tls_server().await;
    let key_doc = format!("{url}/v2/e2e/key?model=m&nonce={}", "00".repeat(32));
    let e = proxy::gateway_client()
        .unwrap()
        .get(&key_doc)
        .bearer_auth(api_key())
        .send()
        .await
        .unwrap_err();
    assert!(format!("{e:?}").contains("InvalidCertificate"), "{e:?}");
    assert!(
        seen.lock().unwrap().is_empty(),
        "a request went past the certificate"
    );
    // The same server, its certificate trusted: the refusal above was the certificate's.
    let trusting = reqwest::Client::builder()
        .no_proxy()
        .add_root_certificate(cert)
        .build()
        .unwrap();
    assert_eq!(trusting.get(&key_doc).send().await.unwrap().status(), 200);
    assert_eq!(seen.lock().unwrap().len(), 1);
}

/// A name resolver that resolves nothing, as for a name that does not exist: no network.
struct NoNames;

impl reqwest::dns::Resolve for NoNames {
    fn resolve(&self, _: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(async { Err("no such name".into()) })
    }
}

/// A server on the loopback that reads what comes first and hangs up: a TLS client's hello,
/// or a plain request whole. What it read, by connection.
async fn hangs_up() -> (std::net::SocketAddr, Seen) {
    use tokio::io::AsyncReadExt as _;
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let seen = Seen::default();
    let kept = seen.clone();
    tokio::spawn(async move {
        loop {
            let (mut tcp, _) = l.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let n = tcp.read(&mut buf).await.unwrap_or(0);
            kept.lock()
                .unwrap()
                .push(String::from_utf8_lossy(&buf[..n]).into_owned());
        }
    });
    (addr, seen)
}

/// What the proxy sends a sealed request again on, itself (`Error::is_connect` of reqwest
/// 0.12.28, the version Cargo.lock pins): a name that does not resolve, a certificate refused at
/// the TLS handshake, a server that hangs up during the handshake. In each, no byte of the
/// request left: no HTTP request reached a server. A connection lost once the request was
/// written is not one of them.
#[tokio::test]
async fn a_name_that_does_not_resolve_and_a_refused_handshake_are_connect_errors_before_any_byte() {
    let sealed = vec![7u8; 64];
    let by_name = reqwest::Client::builder()
        .no_proxy()
        .dns_resolver(Arc::new(NoNames))
        .build()
        .unwrap();
    let e = by_name
        .post("https://gateway.invalid/v2/e2e/chat?model=m")
        .body(sealed.clone())
        .send()
        .await
        .unwrap_err();
    assert!(e.is_connect(), "{e:?}");

    let (url, _, seen) = untrusted_tls_server().await;
    let e = proxy::gateway_client()
        .unwrap()
        .post(format!("{url}/v2/e2e/chat?model=m"))
        .body(sealed.clone())
        .send()
        .await
        .unwrap_err();
    assert!(e.is_connect(), "{e:?}");
    assert!(
        seen.lock().unwrap().is_empty(),
        "a request went past the certificate"
    );

    let (addr, read) = hangs_up().await;
    let e = proxy::gateway_client()
        .unwrap()
        .post(format!("https://{addr}/v2/e2e/chat?model=m"))
        .body(sealed.clone())
        .send()
        .await
        .unwrap_err();
    assert!(e.is_connect(), "{e:?}");
    let hello = read.lock().unwrap().clone();
    assert!(hello.iter().all(|r| !r.contains("POST")), "{hello:?}");

    // The request written whole, then the connection lost: not a connect error, and what the
    // proxy answers as an outcome it cannot know.
    let (addr, read) = hangs_up().await;
    let e = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .post(format!("http://{addr}/v2/e2e/chat?model=m"))
        .body(sealed)
        .send()
        .await
        .unwrap_err();
    assert!(!e.is_connect(), "{e:?}");
    assert!(
        read.lock()
            .unwrap()
            .iter()
            .any(|r| r.starts_with("POST /v2/e2e/chat")),
        "{read:?}"
    );
}

/// No code of the crate turns the certificate check off, and the CLI has no
/// option for it (main.rs refuses every unknown option).
#[test]
fn no_code_turns_the_certificate_check_off() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for f in std::fs::read_dir(&src).unwrap() {
        let path = f.unwrap().path();
        let code = std::fs::read_to_string(&path).unwrap();
        for knob in [
            "danger_accept_invalid",
            "accept_invalid_certs",
            "accept_invalid_hostnames",
        ] {
            assert!(!code.contains(knob), "{}: {knob}", path.display());
        }
    }
}

/// 2026-12-22: a route was joined to the gateway's base as text. Behind a `#` or a `?` of the
/// base it was never sent: the request went to the base's own path, the bearer with it.
#[tokio::test]
async fn a_base_url_with_a_fragment_or_a_query_sends_nothing_to_the_path_before_it() {
    let (gw, seen) = gateway().await;
    for base in [
        format!("{gw}/v1/chat/completions#"),
        format!("{gw}/v1/chat/completions#x"),
        format!("{gw}/v1/chat/completions?x=1"),
    ] {
        let local = proxy_in_front_of(&base, false).await;
        let c = reqwest::Client::new();
        let usage = c.get(format!("{local}/usage")).send().await.unwrap();
        let chat = c
            .post(format!("{local}/chat/completions"))
            .json(&json!({ "model": MODEL,
                "messages": [{ "role": "user", "content": QUESTION }] }))
            .send()
            .await
            .unwrap();
        let seen = seen.lock().unwrap().clone();
        assert!(
            seen.is_empty(),
            "{base}: asked under a base that is no base: {seen:?}"
        );
        let got = (usage.status().as_u16(), chat.status().as_u16());
        assert_eq!(got, (502, 502), "{base}");
        let v: Value = usage.json().await.unwrap();
        assert_eq!(v["error"]["code"], "gateway_url", "{base}: {v}");
    }
}

/// The proxy has one way out to the gateway for a question: the sealed route.
#[test]
fn the_proxy_has_no_call_to_the_gateways_plain_route() {
    let src = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/proxy.rs"))
        .unwrap();
    let (code, _) = src.split_once("#[cfg(test)]\nmod tests {").unwrap();
    let posts: Vec<&str> = code
        .match_indices(".post(")
        .map(|(i, _)| &code[i..i + 120])
        .collect();
    assert_eq!(posts.len(), 1, "{posts:?}");
    // What is posted to is `to`, made once, on the parsed base, from the sealed route's name.
    assert!(posts[0].starts_with(".post(to.clone())"), "{posts:?}");
    for made in [
        "let route = format!(\"/v2/e2e/chat?model={}\", urlencode(model));",
        "let to = gateway_at(&self.gateway, &route)",
    ] {
        assert_eq!(code.matches(made).count(), 1, "{made}");
    }
    assert_eq!(code.matches("let to = ").count(), 1);
    for line in code.lines().filter(|l| l.contains("/v1/chat/completions")) {
        let l = line.trim();
        assert!(
            l.starts_with("//") || l.starts_with(".route(") || l.starts_with('"'),
            "the plain route outside a comment, the local route or a message: {l}"
        );
    }
}

/// An image reference of schema v2 for the TEST keys: what a development node's is, made up.
#[cfg(feature = "dev-node")]
fn test_reference() -> Vec<u8> {
    serde_json::to_vec(&json!({
        "schema": "x0ne-engine/reference/v2",
        "provider": "gcp",
        "tee": "intel-tdx",
        "image": { "name": "x0ne-cvm", "version": "1.0.0", "gcp_image": "x",
            "disk_tar_sha256": "ab".repeat(32), "source": {} },
        "mrtd": { "policy": "gce-launch-endorsement", "root_spki_sha256": "34".repeat(32),
            "ram_gib": { "a3-highgpu-1g": 234 } },
        "rtmr0": { "policy": "gce-endorsed", "events_sha384": { "a3-highgpu-1g": ["firmware:cfv"] } },
        "rtmr1": { "policy": "eventlog", "gpt_event_sha384": "cd".repeat(48),
            "boot_applications_sha384": ["ef".repeat(48)] },
        "rtmr2": { "policy": "eventlog", "events_sha384": { "k": "12".repeat(48) } },
        "rtmr3": { "policy": "zero" },
        "td_attributes": { "debug": false },
    }))
    .unwrap()
}

/// Before 2026-11-26 the log memory's mutex was held across a key's fetches and its check, so a
/// model whose node was slow held up every other model's key. Two models under one admitted
/// reference: the key document of one is held back; the other's key is fetched and judged
/// meanwhile (refused here, its document being empty: no TD answers in this test).
#[cfg(feature = "dev-node")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_whose_node_is_slow_holds_up_no_other_models_key() {
    use axum::extract::Query;
    use axum::routing::get;
    use proxy::{KeyRefusal, KeySource as _};
    let json = test_reference();
    let (signature, tlog_proof) =
        x0ne_proxy::release::sign_under_test_keys(&json, x0ne_proxy::time::now_unix());
    let anchor = || Anchor {
        release: Signed {
            json: json.clone(),
            signature: signature.clone(),
            tlog_proof: tlog_proof.clone(),
            machine_type: "a3-highgpu-1g".into(),
            consistency: None,
        },
        dev: Some(DevAnchors {
            root_der: vec![1],
            gce_root_der: vec![2],
        }),
    };
    let held = Arc::new(tokio::sync::Notify::new());
    let asked = Seen::default();
    let serve = |what: &'static str| {
        let (held, asked) = (held.clone(), asked.clone());
        move |Query(q): Query<BTreeMap<String, String>>| {
            let (held, asked) = (held.clone(), asked.clone());
            async move {
                let model = q.get("model").cloned().unwrap_or_default();
                asked.lock().unwrap().push(format!("{what} {model}"));
                if what == "key" && model == "slow" {
                    held.notify_one();
                    tokio::time::sleep(Duration::from_secs(300)).await;
                }
                axum::Json(json!({}))
            }
        }
    };
    let app = Router::new()
        .route("/v2/e2e/key", get(serve("key")))
        .route("/v2/e2e/collateral", get(serve("collateral")));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    let keys = Arc::new(Attested::new(
        &url,
        &api_key(),
        reqwest::Client::new(),
        BTreeMap::from([
            ("slow".to_string(), anchor()),
            ("fast".to_string(), anchor()),
        ]),
        None,
    ));
    let slow = {
        let keys = keys.clone();
        tokio::spawn(async move { keys.key("slow").await.map(drop) })
    };
    tokio::time::timeout(Duration::from_secs(20), held.notified())
        .await
        .expect("the slow model's key document is asked for: its reference was admitted");
    let fast = tokio::time::timeout(Duration::from_secs(20), keys.key("fast"))
        .await
        .expect("the fast model's key is judged while the slow one's is held back");
    match fast.map(drop) {
        Err(KeyRefusal::Unverified { why, .. }) => {
            assert_eq!(why, "the node's key document is malformed")
        }
        other => panic!("{other:?}"),
    }
    let asked = asked.lock().unwrap().clone();
    for want in ["key slow", "key fast", "collateral fast"] {
        assert!(asked.iter().any(|a| a == want), "{want}: {asked:?}");
    }
    assert!(!slow.is_finished());
    slow.abort();
}

/// A key document past `wire::MAX_PROOF_BYTES` is refused on its length, unparsed, and nothing is
/// sealed. Until 2026-12-02 it was read whole, parsed, and its collateral fetched and read the
/// same way. The collateral is asked for at the same time as the key document: it may
/// reach the gateway, and is dropped with the refusal. The collateral here is within its bound:
/// the refusal is the key document's.
#[cfg(feature = "dev-node")]
#[tokio::test]
async fn a_key_document_past_its_bound_is_refused_and_nothing_sealed() {
    use x0ne_proxy::wire::MAX_PROOF_BYTES;
    let json = test_reference();
    let (signature, tlog_proof) =
        x0ne_proxy::release::sign_under_test_keys(&json, x0ne_proxy::time::now_unix());
    let anchor = Anchor {
        release: Signed {
            json,
            signature,
            tlog_proof,
            machine_type: "a3-highgpu-1g".into(),
            consistency: None,
        },
        dev: Some(DevAnchors {
            root_der: vec![1],
            gce_root_der: vec![2],
        }),
    };
    let filler = "x".repeat(MAX_PROOF_BYTES + 1 - r#"{"pad":""}"#.len());
    let long = Bytes::from(format!(r#"{{"pad":"{filler}"}}"#));
    assert_eq!(long.len(), MAX_PROOF_BYTES + 1);
    let seen = Seen::default();
    let app = Router::new().fallback({
        let seen = seen.clone();
        move |method: Method, uri: Uri| {
            let (seen, long) = (seen.clone(), long.clone());
            async move {
                seen.lock()
                    .unwrap()
                    .push(format!("{method} {}", uri.path()));
                let body = if uri.path() == "/v2/e2e/key" {
                    long
                } else {
                    Bytes::from_static(b"{}")
                };
                (
                    [(axum::http::header::CONTENT_TYPE, "application/json")],
                    body,
                )
            }
        }
    });
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    let base = proxy_pinning(&url, anchor, true).await;
    let r = reqwest::Client::new()
        .post(format!("{base}/chat/completions"))
        .json(&json!({ "model": MODEL, "messages": [{ "role": "user", "content": QUESTION }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 502);
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["error"]["code"], "td_key_refused", "{v}");
    let message = v["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("the key document is not JSON within its bound"),
        "{v}"
    );
    let seen = seen.lock().unwrap().clone();
    assert!(seen.iter().any(|s| s == "GET /v2/e2e/key"), "{seen:?}");
    assert!(
        seen.iter()
            .all(|s| s == "GET /v2/e2e/key" || s == "GET /v2/e2e/collateral"),
        "{seen:?}"
    );
}

/// The anchor of a development node's reference, signed now under the TEST keys: admitted, so a
/// verification goes on to fetch the node's documents.
#[cfg(feature = "dev-node")]
fn admitted_anchor() -> Anchor {
    let json = test_reference();
    let (signature, tlog_proof) =
        x0ne_proxy::release::sign_under_test_keys(&json, x0ne_proxy::time::now_unix());
    Anchor {
        release: Signed {
            json,
            signature,
            tlog_proof,
            machine_type: "a3-highgpu-1g".into(),
            consistency: None,
        },
        dev: Some(DevAnchors {
            root_der: vec![1],
            gce_root_der: vec![2],
        }),
    }
}

#[cfg(feature = "dev-node")]
#[tokio::test]
async fn the_first_signal_closes_the_port_and_the_second_ends_an_open_answer() {
    use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
    use tokio::time::timeout;
    const LIMIT: Duration = Duration::from_secs(10);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let key = write(dir, "key", &api_key(), 0o600);
    let signed = admitted_anchor().release;
    std::fs::write(dir.join("r"), signed.json).unwrap();
    std::fs::write(dir.join("s"), signed.signature).unwrap();
    write(dir, "proof", &signed.tlog_proof, 0o600);
    let pins = write(
        dir,
        "pins",
        &format!(
            "[models.m]\ndigest_hex = '{}'\nreference_file = 'r'\nsignature_file = 's'\n\
         tlog_proof_file = 'proof'\nmachine_type = 'a3-highgpu-1g'\n\
         dev_root_file = 'r'\ndev_gce_root_file = 'r'\n",
            "ab".repeat(32)
        ),
        0o600,
    );
    let gateway = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", gateway.local_addr().unwrap());
    let signal = |pid: u32, kind: &str| {
        assert!(std::process::Command::new("sh")
            .args(["-c", &format!("kill {kind} {pid}")])
            .status()
            .unwrap()
            .success());
    };
    for finish in [true, false] {
        let mut child = spawn_bin(&[
            "--gateway",
            &url,
            "--pins",
            &pins,
            "--key-file",
            &key,
            "--listen",
            "127.0.0.1:0",
            "--log-memory-dir",
            dir.to_str().unwrap(),
            "--key-max-age-secs",
            "0",
        ]);
        let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let addr = timeout(LIMIT, async {
            loop {
                let line = lines.next_line().await.unwrap().unwrap();
                if let Some((_, url)) = line.split_once("READY http://") {
                    break url.trim_end_matches("/v1").to_owned();
                }
            }
        })
        .await
        .unwrap();
        std::fs::File::open(dir.join("log-memory.lock"))
            .unwrap()
            .try_lock()
            .unwrap();
        let client = proxy::gateway_client().unwrap();
        let answer = tokio::spawn(client.get(format!("http://{addr}/v1/usage")).send());
        let (mut socket, _) = timeout(LIMIT, gateway.accept()).await.unwrap().unwrap();
        let mut request = String::new();
        BufReader::new(&mut socket)
            .read_line(&mut request)
            .await
            .unwrap();
        assert!(request.starts_with("GET /v1/usage"));
        let pid = child.id().unwrap();
        signal(pid, "-TERM");
        timeout(LIMIT, async {
            while tokio::net::TcpStream::connect(&addr).await.is_ok() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let _new = tokio::net::TcpListener::bind(&addr).await.unwrap();
        assert!(child.try_wait().unwrap().is_none());
        if finish {
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                .await
                .unwrap();
            let response = timeout(LIMIT, answer).await.unwrap().unwrap().unwrap();
            assert_eq!(response.status(), 200);
        } else {
            signal(pid, "-INT");
        }
        assert!(timeout(LIMIT, child.wait())
            .await
            .unwrap()
            .unwrap()
            .success());
    }
}

/// When each of the two documents reached a gateway double, and when its answer left, both from
/// the double's start.
#[cfg(feature = "dev-node")]
type Timeline = Arc<Mutex<Vec<(&'static str, Duration, Duration)>>>;

/// One answer of the double: its status, its body, after how many ms.
#[cfg(feature = "dev-node")]
type Answer = (u16, Bytes, u64);

/// A gateway double that answers the key document with `key` and the collateral with
/// `collateral`, each `(status, body, delay in ms)`, and notes its timeline. Its start too.
#[cfg(feature = "dev-node")]
async fn timed_gateway(key: Answer, collateral: Answer) -> (String, Timeline, std::time::Instant) {
    use axum::routing::get;
    let start = std::time::Instant::now();
    let timeline = Timeline::default();
    let serve = |what: &'static str, (code, body, ms): (u16, Bytes, u64)| {
        let timeline = timeline.clone();
        move || {
            let (timeline, body) = (timeline.clone(), body.clone());
            async move {
                let asked = start.elapsed();
                tokio::time::sleep(Duration::from_millis(ms)).await;
                timeline
                    .lock()
                    .unwrap()
                    .push((what, asked, start.elapsed()));
                let code = axum::http::StatusCode::from_u16(code).unwrap();
                let headers = [
                    (axum::http::header::CONTENT_TYPE, "application/json"),
                    (axum::http::header::RETRY_AFTER, "3"),
                ];
                (code, headers, body)
            }
        }
    };
    // Anything else, a sealed request included, is noted as `other` and refused.
    let other = {
        let timeline = timeline.clone();
        move || {
            let timeline = timeline.clone();
            async move {
                let at = start.elapsed();
                timeline.lock().unwrap().push(("other", at, at));
                axum::http::StatusCode::IM_A_TEAPOT
            }
        }
    };
    let app = Router::new()
        .route("/v2/e2e/key", get(serve("key", key)))
        .route("/v2/e2e/collateral", get(serve("collateral", collateral)))
        .fallback(other);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    (url, timeline, start)
}

/// The measured times of a key document and a collateral on H100 TDX (17-18/10): 1.43 s and
/// 1.12 s.
#[cfg(feature = "dev-node")]
const KEY_DOC_MS: u64 = 1_430;
#[cfg(feature = "dev-node")]
const COLLATERAL_MS: u64 = 1_120;

/// The time the reference is admitted at, and the evidence judged at, is read once both documents
/// have arrived. A reference signed and cosigned now is fresh now; the clock this proxy reads
/// jumps past the TEST log's cosignature age (3650 days, x0ne-infer `transparency::test_log`
/// `MAX_AGE_S`) while the key document is fetched. Admitted at the time read after the fetches,
/// the reference is refused; admitted at a time read before them, it would pass, and the empty
/// documents would be refused instead, as they are when the clock does not move.
#[cfg(feature = "dev-node")]
#[tokio::test]
async fn the_reference_and_the_evidence_are_judged_at_a_time_read_after_the_fetches() {
    use axum::routing::get;
    use proxy::{KeyRefusal, KeySource as _};
    use std::sync::atomic::{AtomicU64, Ordering};
    const LATE_BY: u64 = 3651 * 86_400;
    let start = x0ne_proxy::time::now_unix();
    let json = test_reference();
    let (signature, tlog_proof) = x0ne_proxy::release::sign_under_test_keys(&json, start);
    let anchor = || Anchor {
        release: Signed {
            json: json.clone(),
            signature: signature.clone(),
            tlog_proof: tlog_proof.clone(),
            machine_type: "a3-highgpu-1g".into(),
            consistency: None,
        },
        dev: Some(DevAnchors {
            root_der: vec![1],
            gce_root_der: vec![2],
        }),
    };
    for moves in [true, false] {
        let clock = Arc::new(AtomicU64::new(start));
        let served = Arc::new(AtomicU64::new(0));
        let serve = |key: bool| {
            let (clock, served) = (clock.clone(), served.clone());
            move || {
                let (clock, served) = (clock.clone(), served.clone());
                async move {
                    if key && moves {
                        clock.store(start + LATE_BY, Ordering::SeqCst);
                    }
                    served.fetch_add(1, Ordering::SeqCst);
                    axum::Json(json!({}))
                }
            }
        };
        let app = Router::new()
            .route("/v2/e2e/key", get(serve(true)))
            .route("/v2/e2e/collateral", get(serve(false)));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        // Each read of the clock: its value, and how many documents had been served then.
        let reads = Arc::new(Mutex::new(Vec::<(u64, u64)>::new()));
        let keys = Attested::new(
            &url,
            &api_key(),
            reqwest::Client::new(),
            BTreeMap::from([(MODEL.to_string(), anchor())]),
            None,
        )
        .with_clock({
            let (clock, served, reads) = (clock.clone(), served.clone(), reads.clone());
            move || {
                let now = clock.load(Ordering::SeqCst);
                reads
                    .lock()
                    .unwrap()
                    .push((now, served.load(Ordering::SeqCst)));
                now
            }
        });
        let why = match keys.key(MODEL).await.map(drop) {
            Err(KeyRefusal::Unverified { why, .. }) => why,
            other => panic!("{other:?}"),
        };
        let reads = reads.lock().unwrap().clone();
        assert_eq!(served.load(Ordering::SeqCst), 2, "both documents fetched");
        // Read before anything is asked (a reference refused then sends nothing), and once
        // after both documents: the time both judgements are made at.
        let late = if moves { start + LATE_BY } else { start };
        assert_eq!(reads, vec![(start, 0), (late, 2)], "moves {moves}");
        if moves {
            assert_eq!(why, "the reference your pins name was refused");
        } else {
            assert_eq!(why, "the node's key document is malformed");
        }
    }
}

/// Standard base64, as a key document carries its fields.
#[cfg(feature = "dev-node")]
fn b64(bytes: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = u32::from(b[0]) << 16 | u32::from(b[1]) << 8 | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A TD Quote v4 whose header is Intel's QE's, its TD report all zero, its PCK chain `chain_pem`,
/// and signatures that do not verify: what `verify_key` reads up to the QE report's signature,
/// after it walked the PCK chain, each certificate in its window.
#[cfg(feature = "dev-node")]
fn quote_with_chain(chain_pem: &str) -> Vec<u8> {
    const SIGNED_LEN: usize = 632;
    const INTEL_QE_VENDOR_ID: [u8; 16] = [
        0x93, 0x9a, 0x72, 0x33, 0xf7, 0x9c, 0x4c, 0xa9, 0x94, 0x0a, 0x0d, 0xb3, 0x95, 0x7f, 0x06,
        0x07,
    ];
    let mut quote = vec![0u8; SIGNED_LEN];
    quote[0] = 4;
    quote[2] = 2;
    quote[4] = 0x81;
    quote[12..28].copy_from_slice(&INTEL_QE_VENDOR_ID);
    let mut certification = vec![0u8; 384];
    certification.extend([1u8; 64]);
    certification.extend(0u16.to_le_bytes());
    certification.extend(5u16.to_le_bytes());
    certification.extend((chain_pem.len() as u32).to_le_bytes());
    certification.extend(chain_pem.as_bytes());
    let mut sig = vec![1u8; 64];
    sig.extend([2u8; 64]);
    sig.extend(6u16.to_le_bytes());
    sig.extend((certification.len() as u32).to_le_bytes());
    sig.extend(certification);
    quote.extend((sig.len() as u32).to_le_bytes());
    quote.extend(sig);
    quote
}

/// The time `verify_key` itself judges the evidence at is the one read after the fetches, not
/// only the reference's admission. A key document whose PCK certificate holds until an hour from
/// now, on a chain under the development root this proxy pins: the clock jumps two hours while
/// the key document is fetched, and `verify_key` refuses the PCK as outside its window at that
/// time. When the clock does not move, the chain passes and the quote is refused further on, at
/// the QE report's signature (which is no signature here).
#[cfg(feature = "dev-node")]
#[tokio::test]
async fn verify_key_judges_the_evidence_at_the_time_read_after_the_fetches() {
    use axum::routing::get;
    use proxy::{KeyRefusal, KeySource as _};
    use rcgen::{BasicConstraints, CertificateParams, IsCa, Issuer, KeyPair};
    use std::sync::atomic::{AtomicU64, Ordering};
    let start = x0ne_proxy::time::now_unix();
    let ca = || {
        let mut p = CertificateParams::new(vec![]).unwrap();
        p.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        p
    };
    let root_kp = KeyPair::generate().unwrap();
    let root = ca().self_signed(&root_kp).unwrap();
    let root_issuer = Issuer::new(ca(), root_kp);
    let inter_kp = KeyPair::generate().unwrap();
    let inter = ca().signed_by(&inter_kp, &root_issuer).unwrap();
    let inter_issuer = Issuer::new(ca(), inter_kp);
    let pck_kp = KeyPair::generate().unwrap();
    let mut pck_params = CertificateParams::new(vec![]).unwrap();
    pck_params.not_before = rcgen::date_time_ymd(1970, 1, 1);
    pck_params.not_after = rcgen::date_time_ymd(1970, 1, 1) + Duration::from_secs(start + 3_600);
    let pck = pck_params.signed_by(&pck_kp, &inter_issuer).unwrap();
    let chain = format!("{}{}{}", pck.pem(), inter.pem(), root.pem());
    let session_config = json!({
        "schema": "x0ne-engine/cloud-config/v1",
        "model": MODEL,
        "client_spki_sha256": "00".repeat(32),
        "client_nonce": "00".repeat(32),
        "expires_at_unix": start + 86_400,
        "attest": "cpu",
        "listen_port": 8443,
        "max_completion_tokens": 256,
    });
    let doc = json!({
        "schema": x0ne_sdk::attest::KEY_SCHEMA,
        "key_config_b64": b64(&x0ne_sdk::e2e::Gateway::from_seed(&[1; 32]).key_config()),
        "session_pubkey_hex": format!("58{}", "66".repeat(31)),
        "session_config_b64": b64(session_config.to_string().as_bytes()),
        "boot_nonce_hex": "00".repeat(32),
        "tls_spki_sha256_hex": "00".repeat(32),
        "quote_b64": b64(&quote_with_chain(&chain)),
        "ccel_b64": "",
    });
    let collateral = json!({
        "tcb_info": "", "tcb_info_chain_pem": "", "qe_identity": "",
        "qe_identity_chain_pem": "", "pck_crl_der_b64": "", "root_ca_crl_der_b64": "",
        "gce_endorsement_b64": "",
    });
    let json = test_reference();
    let (signature, tlog_proof) = x0ne_proxy::release::sign_under_test_keys(&json, start);
    let anchor = || Anchor {
        release: Signed {
            json: json.clone(),
            signature: signature.clone(),
            tlog_proof: tlog_proof.clone(),
            machine_type: "a3-highgpu-1g".into(),
            consistency: None,
        },
        dev: Some(DevAnchors {
            root_der: root.der().to_vec(),
            gce_root_der: vec![2],
        }),
    };
    for moves in [true, false] {
        let clock = Arc::new(AtomicU64::new(start));
        let key_doc = {
            let (clock, doc) = (clock.clone(), doc.clone());
            move || {
                let (clock, doc) = (clock.clone(), doc.clone());
                async move {
                    if moves {
                        clock.store(start + 7_200, Ordering::SeqCst);
                    }
                    axum::Json(doc)
                }
            }
        };
        let coll = {
            let collateral = collateral.clone();
            move || {
                let collateral = collateral.clone();
                async move { axum::Json(collateral) }
            }
        };
        let app = Router::new()
            .route("/v2/e2e/key", get(key_doc))
            .route("/v2/e2e/collateral", get(coll));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        let keys = Attested::new(
            &url,
            &api_key(),
            reqwest::Client::new(),
            BTreeMap::from([(MODEL.to_string(), anchor())]),
            None,
        )
        .with_clock({
            let clock = clock.clone();
            move || clock.load(Ordering::SeqCst)
        });
        let detail = match keys.key(MODEL).await.map(drop) {
            Err(KeyRefusal::Unverified { detail, .. }) => detail,
            other => panic!("{other:?}"),
        };
        if moves {
            assert!(detail.contains("outside its validity window"), "{detail}");
            assert!(
                detail.contains(&format!("at {}", start + 7_200)),
                "{detail}"
            );
        } else {
            assert!(detail.contains("QE report signature"), "{detail}");
        }
    }
}

/// In the proxy as in the gateway: until a TD batches a request only with those that
/// hold its caller's sealed secret, a key document whose session config sets `batch`, whatever its
/// value, is refused at `session`, naming the field, before `verify_key`, which takes `null` for
/// no batch, refuses Engine's `scope` as a field it does not know, and the shape it reads only
/// once all the evidence holds. The same document without it is refused by `verify_key` (its quote
/// is none), not for a batch.
#[cfg(feature = "dev-node")]
#[tokio::test]
async fn a_key_whose_session_config_sets_batch_is_refused_naming_it() {
    use axum::routing::get;
    use proxy::{KeyRefusal, KeySource as _};
    let base = json!({
        "schema": "x0ne-engine/cloud-config/v1",
        "model": MODEL,
        "client_spki_sha256": "00".repeat(32),
        "client_nonce": "00".repeat(32),
        "expires_at_unix": x0ne_proxy::time::now_unix() + 86_400,
        "attest": "cpu",
        "listen_port": 8443,
        "max_completion_tokens": 256,
    });
    let with = |batch: Value| {
        let mut config = base.clone();
        config["batch"] = batch;
        config.to_string()
    };
    let blind = json!({ "slots": 4, "class": 4096, "chunk": 512, "cadence": 4, "host_rows": 4,
        "host_window_ms": 3 });
    let mut scoped = blind.clone();
    scoped["scope"] = "client".into();
    let to_come = json!({ "scope": "sealed_caller", "lanes": 32, "max_ctx": 16384, "chunk": 512,
        "pages": 0 });
    let escaped = with(blind.clone()).replace("\"batch\"", "\"b\\u0061tch\"");
    assert!(escaped.contains("b\\u0061tch"), "{escaped}");
    let mut array: Vec<Value> = [
        "schema",
        "model",
        "client_spki_sha256",
        "client_nonce",
        "expires_at_unix",
        "attest",
        "listen_port",
        "max_completion_tokens",
    ]
    .iter()
    .map(|f| base[*f].clone())
    .collect();
    // `sealed`, `e2e_stream`, then `batch`.
    array.extend([Value::Null, Value::Null, blind.clone()]);
    let refusal = |config: String| async move {
        let doc = json!({
            "schema": x0ne_sdk::attest::KEY_SCHEMA,
            "key_config_b64": b64(&x0ne_sdk::e2e::Gateway::from_seed(&[1; 32]).key_config()),
            "session_pubkey_hex": format!("58{}", "66".repeat(31)),
            "session_config_b64": b64(config.as_bytes()),
            "boot_nonce_hex": "00".repeat(32),
            "tls_spki_sha256_hex": "00".repeat(32),
            "quote_b64": b64(&[4u8; 1200]),
            "ccel_b64": "",
        });
        let collateral = json!({
            "tcb_info": "", "tcb_info_chain_pem": "", "qe_identity": "",
            "qe_identity_chain_pem": "", "pck_crl_der_b64": "", "root_ca_crl_der_b64": "",
            "gce_endorsement_b64": "",
        });
        let app = Router::new()
            .route("/v2/e2e/key", get(move || async move { axum::Json(doc) }))
            .route(
                "/v2/e2e/collateral",
                get(move || async move { axum::Json(collateral) }),
            );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        let keys = Attested::new(
            &url,
            &api_key(),
            reqwest::Client::new(),
            BTreeMap::from([(MODEL.to_string(), admitted_anchor())]),
            None,
        );
        match keys.key(MODEL).await.map(drop) {
            Err(KeyRefusal::Unverified {
                why,
                next: None,
                detail,
            }) => (why, detail),
            other => panic!("{other:?}"),
        }
    };
    let (_, detail) = refusal(base.to_string()).await;
    assert!(
        detail.starts_with("verify_key: quote: ") && !detail.contains("batch"),
        "{detail}"
    );
    for (what, config) in [
        ("the blind batch", with(blind)),
        ("Engine's scope client", with(scoped)),
        ("null", with(Value::Null)),
        ("a shape to come", with(to_come)),
        ("its name escaped", escaped),
        ("an array", Value::from(array).to_string()),
    ] {
        let (why, detail) = refusal(config).await;
        assert!(
            detail.starts_with("session: ") && detail.contains("`batch`"),
            "{what}: {detail}"
        );
        assert!(why.contains("session"), "{what}: {why}");
    }
}

/// 2026-12-22: the local token and what a client sent were compared as two slices, which
/// `subtle` tells apart at once when their lengths differ: the time taken said the token's
/// length. They are compared as two digests, of one length. Read in the source: no test here
/// measures a time.
#[test]
fn the_local_token_is_compared_as_two_digests_of_one_length() {
    let src = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/proxy.rs"))
        .unwrap();
    let (code, _) = src.split_once("#[cfg(test)]\nmod tests {").unwrap();
    let from = |head: &str, end: &str| {
        let at = code.find(head).unwrap_or_else(|| panic!("no {head}"));
        &code[at..at + code[at..].find(end).unwrap()]
    };
    let guard = from("    fn guard(", "\n    }\n");
    assert!(
        guard.contains("same_secret(got.as_bytes(), want.as_bytes())"),
        "{guard}"
    );
    let same = from("fn same_secret(", "\n}\n");
    assert!(
        same.contains("Sha256::digest(a)[..].ct_eq(&Sha256::digest(b)[..])"),
        "{same}"
    );
    assert_eq!(code.matches("ct_eq(").count(), 1, "another comparison");
}

/// Its module `host_clock` is not at the root of this file: the filter of the runs is
/// `::host_clock::`, a module within another.
#[cfg(feature = "dev-node")]
mod documents {
    /// The tests of this file held on the host's clock: `ci/proxy-tests.sh` runs them
    /// alone, one at a time, once the others are done (`--alone`); its runs of the
    /// others skip them.
    mod host_clock {
        use super::super::*;

        /// The collateral does not depend on the nonce: both documents are asked for at once, and
        /// a verification takes the longer of the two, not their sum (2.55 s before). Neither is judged
        /// before both are there: the key is refused here on the documents' content (empty), after both
        /// arrived, as it was when they were fetched in turn.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn the_key_document_and_the_collateral_are_fetched_at_once_and_judged_together() {
            use proxy::{KeyRefusal, KeySource as _};
            let empty = || Bytes::from_static(b"{}");
            let (url, timeline, start) =
                timed_gateway((200, empty(), KEY_DOC_MS), (200, empty(), COLLATERAL_MS)).await;
            let keys = Attested::new(
                &url,
                &api_key(),
                reqwest::Client::new(),
                BTreeMap::from([(MODEL.to_string(), admitted_anchor())]),
                None,
            );
            let asked_at = start.elapsed();
            let got = keys.key(MODEL).await.map(drop);
            let took = start.elapsed().saturating_sub(asked_at);
            eprintln!("verification of a key over two documents of 1.43 s and 1.12 s: {took:?}");
            match got {
                Err(KeyRefusal::Unverified { why, .. }) => {
                    assert_eq!(why, "the node's key document is malformed")
                }
                other => panic!("{other:?}"),
            }
            let timeline = timeline.lock().unwrap().clone();
            let at = |what| {
                timeline
                    .iter()
                    .find(|(w, _, _)| *w == what)
                    .copied()
                    .unwrap_or_else(|| panic!("no {what} asked: {timeline:?}"))
            };
            let (key, collateral) = (at("key"), at("collateral"));
            // Asked at once: within 300 ms of each other, where in turn they were 1.43 s apart.
            let apart = key.1.abs_diff(collateral.1);
            assert!(apart < Duration::from_millis(300), "{timeline:?}");
            // Judged once both had arrived.
            assert!(took >= Duration::from_millis(KEY_DOC_MS), "{took:?}");
            let sum = Duration::from_millis(KEY_DOC_MS + COLLATERAL_MS);
            assert!(
                took < sum.saturating_sub(Duration::from_millis(500)),
                "{took:?}: the two documents' times added up ({sum:?})"
            );
        }

        /// Fail closed. A refusal of either document refuses the key at once, whichever comes
        /// first: the other's fetch is dropped, nothing is judged, and through the proxy nothing is
        /// sealed. A collateral past its bound, or not JSON, is a malformed one, as a key document is.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_refusal_of_either_document_refuses_the_key_at_once_and_nothing_is_sealed() {
            use proxy::{KeyRefusal, KeySource as _};
            use x0ne_proxy::wire::MAX_PROOF_BYTES;
            let empty = || Bytes::from_static(b"{}");
            let refusal = |code: &str| {
                Bytes::from(
                    json!({ "error": { "message": "no", "type": "server_error", "param": null,
                        "code": code } })
                    .to_string(),
                )
            };
            let long = Bytes::from(format!(
                r#"{{"pad":"{}"}}"#,
                "x".repeat(MAX_PROOF_BYTES + 1 - r#"{"pad":""}"#.len())
            ));
            // Which document refuses, how, and what the key's refusal is.
            let cases: [(&str, Answer, Answer, &str); 4] = [
                (
                    "the collateral refused by the gateway, the key document still on its way",
                    (200, empty(), KEY_DOC_MS),
                    (503, refusal("node_starting"), 50),
                    "gateway 503",
                ),
                (
                    "the key document refused by the gateway, the collateral still on its way",
                    (401, refusal("invalid_api_key"), 50),
                    (200, empty(), COLLATERAL_MS),
                    "gateway 401",
                ),
                (
                    "a collateral past its bound, the key document still on its way",
                    (200, empty(), KEY_DOC_MS),
                    (200, long, 50),
                    "malformed collateral",
                ),
                (
                    "a collateral that is not JSON, the key document still on its way",
                    (200, empty(), KEY_DOC_MS),
                    (200, Bytes::from_static(b"<html>"), 50),
                    "malformed collateral",
                ),
            ];
            for (case, key, collateral, want) in cases {
                let (url, _, _) = timed_gateway(key.clone(), collateral.clone()).await;
                let keys = Attested::new(
                    &url,
                    &api_key(),
                    reqwest::Client::new(),
                    BTreeMap::from([(MODEL.to_string(), admitted_anchor())]),
                    None,
                );
                let t = std::time::Instant::now();
                let got = keys.key(MODEL).await.map(drop);
                let took = t.elapsed();
                let said = match got {
                    Err(KeyRefusal::Gateway(r)) => format!("gateway {}", r.status),
                    Err(KeyRefusal::Unreached(said)) => said,
                    // The collateral named: neither the empty key document nor a later check refused it.
                    Err(KeyRefusal::Unverified { why, next, detail }) => {
                        assert_eq!(next, None, "{case}");
                        assert_eq!(why, "the node's key document is malformed", "{case}");
                        assert!(
                            detail.starts_with("the collateral is not JSON within its bound"),
                            "{case}: {detail}"
                        );
                        "malformed collateral".into()
                    }
                    Ok(()) => panic!("{case}: a key"),
                };
                assert_eq!(said, want, "{case}");
                // Refused when the first refusal came, not once the other document arrived.
                assert!(took < Duration::from_millis(1_000), "{case}: {took:?}");

                // Through the proxy: the refusal handed back, nothing sealed, nothing sent but the two
                // documents' requests.
                let (url, timeline, _) = timed_gateway(key, collateral).await;
                let base = proxy_pinning(&url, admitted_anchor(), true).await;
                let r = reqwest::Client::new()
                    .post(format!("{base}/chat/completions"))
                    .json(&json!({ "model": MODEL, "messages": [{ "role": "user", "content": QUESTION }] }))
                    .send()
                    .await
                    .unwrap();
                let status = r.status().as_u16();
                let v: Value = r.json().await.unwrap();
                match want {
                    "malformed collateral" => {
                        assert_eq!(
                            (status, v["error"]["code"].as_str()),
                            (502, Some("td_key_refused")),
                            "{case}: {v}"
                        );
                        let message = v["error"]["message"].as_str().unwrap_or_default();
                        assert!(
                            message.contains("the collateral is not JSON"),
                            "{case}: {v}"
                        );
                    }
                    _ => assert_eq!(format!("gateway {status}"), want, "{case}: {v}"),
                }
                assert!(!v.to_string().contains("tangerine"), "{case}: {v}");
                let timeline = timeline.lock().unwrap().clone();
                assert!(
                    timeline
                        .iter()
                        .all(|(w, _, _)| *w == "key" || *w == "collateral"),
                    "{case}: {timeline:?}"
                );
            }
        }
    }
}
