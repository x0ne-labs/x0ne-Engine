//! x0ne-proxy verifies a node's key ahead of the questions: as it starts, then in the
//! lead of each key held, by the one ask that starts no node (`KeySource::key_if_up`). What is
//! not served or does not verify puts no key in place; `KeySource::key` waits for a question.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use x0ne_proxy::proxy::{
    self, Evidence, Fut, KeyRefusal, KeySource, Lease, Opener, Proxy, Relayed, Reuse, TdKey,
    Unsealed,
};

const MODEL: &str = "m";
/// A model whose ask ahead of a question never answers.
const SLOW: &str = "slow";
/// 2026-11-26T00:00:00Z, computed with `date -u -d`.
const T0: u64 = 1_795_651_200;
const FAR: u64 = T0 + 1_000_000;
/// How often the proxy of these tests looks at its keys, and how long it lets one verification
/// ahead of a question take (the binary: 5 s and 10 s).
const EVERY: Duration = Duration::from_millis(20);
const WITHIN: Duration = Duration::from_millis(500);

/// What the ask that starts nothing is answered: the node's documents, which verify.
const SERVED: u64 = 0;
/// `503 node_not_up`: the gateway says no node of the model serves now.
const NOT_UP: u64 = 1;
/// `404 unknown_route`: a gateway older than that ask.
const NO_ROUTE: u64 = 2;
/// `429 rate_limit_exceeded`.
const LIMITED: u64 = 3;
/// Documents that do not verify.
const UNVERIFIED: u64 = 4;
/// Nothing, ever.
const HANGS: u64 = 5;
/// `503 no_key_ahead`: a gateway whose node a request starts gives no key ahead of one.
const NO_KEY_AHEAD: u64 = 6;

/// A key source that counts its two asks apart: the one a question makes, which may start a
/// node, and the one that starts nothing.
struct Source {
    clock: Arc<AtomicU64>,
    /// False: a source with no ask that starts nothing.
    has_up: bool,
    asked: AtomicU64,
    asked_up: AtomicU64,
    /// The asks that start nothing whose answer came.
    answered_up: AtomicU64,
    up: AtomicU64,
    /// The ask a question makes is refused on its documents.
    refuse: AtomicBool,
    /// Milliseconds of real time either ask takes.
    delay_ms: AtomicU64,
    keys: AtomicU64,
    seals: Arc<AtomicU64>,
}

impl Source {
    fn new(clock: &Arc<AtomicU64>, has_up: bool) -> Arc<Self> {
        Arc::new(Source {
            clock: clock.clone(),
            has_up,
            asked: AtomicU64::default(),
            asked_up: AtomicU64::default(),
            answered_up: AtomicU64::default(),
            up: AtomicU64::new(SERVED),
            refuse: AtomicBool::default(),
            delay_ms: AtomicU64::default(),
            keys: AtomicU64::default(),
            seals: Arc::default(),
        })
    }

    /// The asks made: a question's, then the ones that start nothing.
    fn asks(&self) -> (u64, u64) {
        (
            self.asked.load(Ordering::SeqCst),
            self.asked_up.load(Ordering::SeqCst),
        )
    }

    fn answered_up(&self) -> u64 {
        self.answered_up.load(Ordering::SeqCst)
    }

    async fn wait(&self) {
        let delay = self.delay_ms.load(Ordering::SeqCst);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }
    }

    /// A key verified now on the test's clock, numbered, saying which ask it came from.
    fn hand(&self, ahead: bool) -> Box<dyn TdKey> {
        Box::new(Key {
            nth: self.keys.fetch_add(1, Ordering::SeqCst) + 1,
            ahead,
            verified_at_unix: self.clock.load(Ordering::SeqCst),
            seals: self.seals.clone(),
        })
    }
}

/// A refusal of the gateway, as `Attested` hands it back.
fn gateway(status: u16, code: &str) -> KeyRefusal {
    let body = json!({ "error": { "message": "refused", "type": "server_error", "param": null,
        "code": code } });
    KeyRefusal::Gateway(Relayed {
        status,
        retry_after: None,
        body: body.to_string().into_bytes(),
    })
}

impl KeySource for Source {
    fn key<'a>(&'a self, _: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
        Box::pin(async move {
            self.asked.fetch_add(1, Ordering::SeqCst);
            self.wait().await;
            if self.refuse.load(Ordering::SeqCst) {
                return Err(KeyRefusal::Unverified {
                    why: "the node's GPU evidence did not verify",
                    next: None,
                    detail: "a question's ask".into(),
                });
            }
            Ok(self.hand(false))
        })
    }

    fn key_if_up<'a>(
        &'a self,
        model: &'a str,
    ) -> Option<Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>>> {
        if !self.has_up {
            return None;
        }
        Some(Box::pin(async move {
            self.asked_up.fetch_add(1, Ordering::SeqCst);
            let up = self.up.load(Ordering::SeqCst);
            if up == HANGS || model == SLOW {
                std::future::pending::<()>().await;
            }
            self.wait().await;
            let answer = match up {
                SERVED => Ok(self.hand(true)),
                UNVERIFIED => Err(KeyRefusal::Unverified {
                    why: "the node's GPU evidence did not verify",
                    next: None,
                    detail: "an ask ahead of a question".into(),
                }),
                NOT_UP => Err(gateway(503, "node_not_up")),
                NO_ROUTE => Err(gateway(404, "unknown_route")),
                NO_KEY_AHEAD => Err(gateway(503, "no_key_ahead")),
                _ => Err(gateway(429, "rate_limit_exceeded")),
            };
            self.answered_up.fetch_add(1, Ordering::SeqCst);
            answer
        }))
    }
}

struct Key {
    nth: u64,
    ahead: bool,
    verified_at_unix: u64,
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

impl TdKey for Key {
    fn session_pubkey(&self) -> [u8; 32] {
        [self.nth as u8; 32]
    }
    fn verified(&self) -> Value {
        json!({ "by": "the test", "nth": self.nth, "ahead": self.ahead })
    }
    fn evidence(&self) -> Evidence {
        Evidence {
            verified_at_unix: self.verified_at_unix,
            session_expires_at_unix: FAR,
            gpu_verdict_expires_at_unix: Some(FAR),
            collateral_expires_at_unix: FAR,
            reuse_expires_at_unix: FAR,
            use_bounds_read: true,
            all_read: true,
        }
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

/// A key source the test keeps a hand on, given to a proxy.
struct Shared(Arc<Source>);

impl KeySource for Shared {
    fn key<'a>(&'a self, model: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
        self.0.key(model)
    }
    fn key_if_up<'a>(
        &'a self,
        model: &'a str,
    ) -> Option<Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>>> {
        self.0.key_if_up(model)
    }
}

fn clock_at(now: u64) -> Arc<AtomicU64> {
    Arc::new(AtomicU64::new(now))
}

/// A reuse on the test's clock, which verifies ahead of the questions.
fn warm(clock: &Arc<AtomicU64>, max_age_secs: u64) -> Reuse {
    cold(clock, max_age_secs).warm_keys(EVERY, WITHIN)
}

/// The same, which does not: what `Reuse` is unless told.
fn cold(clock: &Arc<AtomicU64>, max_age_secs: u64) -> Reuse {
    let read = clock.clone();
    Reuse::with_clock(max_age_secs, move || read.load(Ordering::SeqCst))
}

/// A proxy that pins `models`, its keys from `source`; `gateway` is where its sealed requests
/// go, when a test sends any.
fn proxy_to(gateway: &str, source: &Arc<Source>, reuse: Reuse, models: &[&str]) -> Arc<Proxy> {
    let pins = models.iter().map(|m| (m.to_string(), "ab".repeat(32)));
    Arc::new(Proxy {
        gateway: gateway.to_string(),
        api_key: "x0ne-sk-k1.secret".into(),
        pins: pins.collect::<BTreeMap<_, _>>(),
        keys: Box::new(Shared(source.clone())),
        reuse,
        http: reqwest::Client::new(),
        local_token: None,
        // No test asks this proxy over HTTP but one, which says where it listens.
        bound: std::net::SocketAddr::from(([127, 0, 0, 1], 0)),
        dev: false,
        retries: proxy::RetryGuard::new(true),
    })
}

fn proxy_of(source: &Arc<Source>, reuse: Reuse) -> Arc<Proxy> {
    proxy_to("http://127.0.0.1:9", source, reuse, &[MODEL])
}

/// What a question does for its key (`Proxy::verified_key`): the key, how long it waited, and
/// whether it began a verification ahead of its end, which is then run on a task as there.
async fn question(p: &Arc<Proxy>) -> (Result<Lease, KeyRefusal>, Duration, bool) {
    let t = Instant::now();
    let got = p.reuse.key_ahead(&*p.keys, MODEL).await;
    let took = t.elapsed();
    match got {
        Ok((lease, ahead)) => {
            let begun = ahead.is_some();
            if let Some(ahead) = ahead {
                let p = p.clone();
                tokio::spawn(async move { p.reuse.refresh(&*p.keys, ahead).await });
            }
            (Ok(lease), took, begun)
        }
        Err(e) => (Err(e), took, false),
    }
}

/// The verification a lease's key came from, and whether that was one ahead of a question.
fn nth(lease: &Lease) -> (u64, bool) {
    let v = lease.key.verified();
    (v["nth"].as_u64().unwrap(), v["ahead"].as_bool().unwrap())
}

async fn until(what: &str, cond: impl Fn() -> bool) {
    let t = Instant::now();
    while !cond() {
        assert!(t.elapsed() < Duration::from_secs(10), "never: {what}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Fifteen looks of the proxy at its keys, and the bound of a verification ahead on top.
async fn quiet() {
    tokio::time::sleep(EVERY * 15 + WITHIN).await;
}

/// A moment for an answer that came to be put in place.
async fn settled() {
    tokio::time::sleep(Duration::from_millis(60)).await;
}

/// What is not served, or does not verify, at the start puts no key in place and is asked once:
/// the ask that may start a node is not made in its place, and the first question verifies on
/// its path, as before.
#[tokio::test]
async fn a_key_not_given_at_the_start_is_asked_once_and_the_question_takes_its_own_path() {
    for up in [NOT_UP, NO_KEY_AHEAD, NO_ROUTE, LIMITED, UNVERIFIED] {
        let clock = clock_at(T0);
        let source = Source::new(&clock, true);
        source.up.store(up, Ordering::SeqCst);
        let p = proxy_of(&source, warm(&clock, 300));
        p.warm_keys();
        until("the ask ahead answered", || source.answered_up() == 1).await;
        quiet().await;
        assert_eq!(source.asks(), (0, 1), "{up}");
        let (lease, _, _) = question(&p).await;
        let lease = lease.expect("a key");
        assert_eq!((nth(&lease), lease.reused), ((1, false), false), "{up}");
        assert_eq!(source.asks(), (1, 1), "{up}");
    }
}

/// The refusal a question gets is its own verification's, never the one of a verification
/// ahead of it: that one is kept for nobody.
#[tokio::test]
async fn a_refusal_at_the_start_is_kept_for_nobody() {
    let clock = clock_at(T0);
    let source = Source::new(&clock, true);
    source.up.store(UNVERIFIED, Ordering::SeqCst);
    source.refuse.store(true, Ordering::SeqCst);
    let p = proxy_of(&source, warm(&clock, 300));
    p.warm_keys();
    until("the ask ahead answered", || source.answered_up() == 1).await;
    settled().await;
    match question(&p).await.0.map(drop) {
        Err(KeyRefusal::Unverified { detail, .. }) => assert_eq!(detail, "a question's ask"),
        other => panic!("{other:?}"),
    }
    assert_eq!(source.asks(), (1, 1));
    assert_eq!(source.seals.load(Ordering::SeqCst), 0);
}

/// Without a request in the lead of its window, the key whose verification ahead was not served
/// ends at its own end, and the next question verifies on its path.
#[tokio::test]
async fn a_key_whose_verification_ahead_was_not_served_ends_at_its_own_end() {
    let clock = clock_at(T0);
    let source = Source::new(&clock, true);
    let p = proxy_of(&source, warm(&clock, 300));
    p.warm_keys();
    until("the key verified at the start", || {
        source.answered_up() == 1
    })
    .await;
    settled().await;
    let held = question(&p).await.0.expect("a key");
    source.up.store(LIMITED, Ordering::SeqCst);
    clock.store(T0 + 240, Ordering::SeqCst);
    until("the ask ahead of its end", || source.answered_up() == 2).await;
    settled().await;
    clock.store(T0 + 299, Ordering::SeqCst);
    assert!(p.reuse.seal(&held, b"q", &[0; 32]).is_ok());
    clock.store(T0 + 300, Ordering::SeqCst);
    let closed = p.reuse.seal(&held, b"q", &[0; 32]).map(drop);
    assert!(
        matches!(closed, Err(Unsealed::WindowClosed { .. })),
        "{:?}",
        closed.map_err(|_| "refused")
    );
    let (lease, _, _) = question(&p).await;
    let lease = lease.expect("a key");
    assert_eq!((nth(&lease), lease.reused), ((2, false), false));
    assert_eq!(source.asks(), (1, 2));
}

/// The gateway says no node of the model serves now (`503 node_not_up`): the key held was
/// another node's, or is of one that stops. It is used no more, and the next question verifies
/// on its path, where a node that starts is waited for as before.
#[tokio::test]
async fn a_node_the_gateway_says_is_not_up_ends_the_key_held_for_it() {
    let clock = clock_at(T0);
    let source = Source::new(&clock, true);
    let p = proxy_of(&source, warm(&clock, 300));
    p.warm_keys();
    until("the key verified at the start", || {
        source.answered_up() == 1
    })
    .await;
    source.up.store(NOT_UP, Ordering::SeqCst);
    clock.store(T0 + 240, Ordering::SeqCst);
    until("the ask ahead of its end", || source.answered_up() == 2).await;
    settled().await;
    clock.store(T0 + 250, Ordering::SeqCst);
    let (lease, _, _) = question(&p).await;
    let lease = lease.expect("a key");
    assert_eq!((nth(&lease), lease.reused), ((2, false), false));
    assert_eq!(source.asks(), (1, 2));
    quiet().await;
    assert_eq!(source.asks(), (1, 2));
}

/// Fail closed. A verification ahead of a key's end whose documents do not verify ends the key
/// in use at once, for a request that held it already too; it is not tried again, and the next
/// question verifies on its path, refused there: nothing is sealed.
#[tokio::test]
async fn a_verification_ahead_that_does_not_verify_ends_the_key_at_once() {
    let clock = clock_at(T0);
    let source = Source::new(&clock, true);
    let p = proxy_of(&source, warm(&clock, 300));
    p.warm_keys();
    until("the key verified at the start", || {
        source.answered_up() == 1
    })
    .await;
    settled().await;
    let held = question(&p).await.0.expect("a key");
    assert_eq!(nth(&held), (1, true));
    source.up.store(UNVERIFIED, Ordering::SeqCst);
    source.refuse.store(true, Ordering::SeqCst);
    clock.store(T0 + 240, Ordering::SeqCst);
    until("the ask ahead of its end", || source.answered_up() == 2).await;
    settled().await;
    let closed = p.reuse.seal(&held, b"q", &[0; 32]).map(drop);
    assert!(
        matches!(closed, Err(Unsealed::WindowClosed { .. })),
        "{:?}",
        closed.map_err(|_| "refused")
    );
    match question(&p).await.0.map(drop) {
        Err(KeyRefusal::Unverified { detail, .. }) => assert_eq!(detail, "a question's ask"),
        other => panic!("{other:?}"),
    }
    assert_eq!(source.asks(), (1, 2));
    assert_eq!(source.seals.load(Ordering::SeqCst), 0);
    quiet().await;
    assert_eq!(source.asks(), (1, 2));
}

/// A source with no ask that starts nothing is asked nothing without a question: the ask a
/// question makes is never made in its place. A question's key is then verified ahead of its
/// end when a request comes in its lead, as before.
#[tokio::test]
async fn a_source_with_no_ask_that_starts_nothing_is_asked_nothing_without_a_question() {
    let clock = clock_at(T0);
    let source = Source::new(&clock, false);
    let p = proxy_of(&source, warm(&clock, 300));
    p.warm_keys();
    quiet().await;
    assert_eq!(source.asks(), (0, 0));
    let lease = question(&p).await.0.expect("a key");
    assert_eq!((nth(&lease), lease.reused), ((1, false), false));
    clock.store(T0 + 240, Ordering::SeqCst);
    quiet().await;
    assert_eq!(source.asks(), (1, 0));
    clock.store(T0 + 250, Ordering::SeqCst);
    let (lease, _, begun) = question(&p).await;
    assert_eq!((nth(&lease.expect("a key")), begun), ((1, false), true));
    until("the verification a request began", || source.asks().0 == 2).await;
    assert_eq!(source.asks(), (2, 0));
}

/// Off unless set (`Reuse::warm_keys`), and off where a key is reused for none
/// (`--key-max-age-secs 0`): a verification ahead would be for nobody.
#[tokio::test]
async fn nothing_is_verified_ahead_unless_set_or_when_keys_are_reused_for_none() {
    let clock = clock_at(T0);
    for reuse in [cold(&clock, 300), warm(&clock, 0)] {
        clock.store(T0, Ordering::SeqCst);
        let source = Source::new(&clock, true);
        let p = proxy_of(&source, reuse);
        p.warm_keys();
        quiet().await;
        assert_eq!(source.asks(), (0, 0));
        question(&p).await.0.expect("a key");
        clock.store(T0 + 240, Ordering::SeqCst);
        quiet().await;
        assert_eq!(source.asks(), (1, 0));
    }
}

/// The time a verification takes here, both documents asked at once: the longer of the two,
/// the key document's, as measured on H100 TDX (17-18/10; `fail_closed.rs`, `KEY_DOC_MS`).
const VERIFICATION_MS: u64 = 1_430;

/// A gateway double that refuses every sealed request (503) and counts them.
async fn refusing_gateway() -> (String, Arc<AtomicU64>) {
    use axum::routing::post;
    let sealed = Arc::new(AtomicU64::new(0));
    let refusal = json!({ "error": { "message": "full", "type": "server_error",
        "param": null, "code": "queue_full" } });
    let count = sealed.clone();
    let app = axum::Router::new().route(
        "/v2/e2e/chat",
        post(move || {
            let (refusal, count) = (refusal.clone(), count.clone());
            async move {
                count.fetch_add(1, Ordering::SeqCst);
                (
                    axum::http::StatusCode::SERVICE_UNAVAILABLE,
                    axum::Json(refusal),
                )
            }
        }),
    );
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    (url, sealed)
}

/// The secret half of the API key of the binary's test, and its local token.
#[cfg(feature = "dev-node")]
const KEY_SECRET: &str = "k3y-s3cr3t-half";
#[cfg(feature = "dev-node")]
const LOCAL_TOKEN: &str = "l0cal-t0ken-s3cr3t";

/// The binary before a gateway that keeps every request and answers `503 node_not_up`: as it
/// starts it asks its model's key by the two routes that start nothing, and no other; refused,
/// it asks nothing more and says so, with no secret half of the key or local token on stderr.
#[cfg(feature = "dev-node")]
#[tokio::test]
async fn the_binary_asks_at_its_start_only_what_starts_no_node_and_says_no_secret() {
    use std::os::unix::fs::PermissionsExt as _;
    use std::sync::Mutex;
    let seen: Arc<Mutex<Vec<String>>> = Arc::default();
    let record = {
        let seen = seen.clone();
        move |method: axum::http::Method, uri: axum::http::Uri, headers: axum::http::HeaderMap| {
            let bearer = headers.get("authorization").cloned();
            seen.lock()
                .unwrap()
                .push(format!("{method} {uri} {bearer:?}"));
            let refusal = json!({ "error": { "message": "the node does not serve now",
                "type": "server_error", "param": null, "code": "node_not_up" } });
            async move {
                (
                    axum::http::StatusCode::SERVICE_UNAVAILABLE,
                    axum::Json(refusal),
                )
            }
        }
    };
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gateway = format!("http://{}", l.local_addr().unwrap());
    let app = axum::Router::new().fallback(record);
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });

    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, bytes: &[u8], mode: u32| {
        let p = dir.path().join(name);
        std::fs::write(&p, bytes).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(mode)).unwrap();
        p.to_str().unwrap().to_string()
    };
    // An image reference of schema v2, made up, as a development node's is.
    let reference = serde_json::to_vec(&json!({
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
    .unwrap();
    let (signature, tlog_proof) =
        x0ne_proxy::release::sign_under_test_keys(&reference, x0ne_proxy::time::now_unix());
    write("reference.json", &reference, 0o644);
    write("reference.json.sig", &signature, 0o644);
    write("reference.json.tlog-proof", tlog_proof.as_bytes(), 0o644);
    write("root.der", &[1], 0o644);
    write("gce-root.der", &[2], 0o644);
    let api_key = format!("x0ne-sk-k1.{KEY_SECRET}");
    let key = write("x0ne.key", format!("{api_key}\n").as_bytes(), 0o600);
    let token = write("local.token", LOCAL_TOKEN.as_bytes(), 0o600);
    let pins = format!(
        "[models.\"qwen3:0.6b\"]\ndigest_hex = \"{}\"\nreference_file = \"reference.json\"\n\
         signature_file = \"reference.json.sig\"\ntlog_proof_file = \"reference.json.tlog-proof\"\n\
         machine_type = \"a3-highgpu-1g\"\ndev_root_file = \"root.der\"\n\
         dev_gce_root_file = \"gce-root.der\"\n",
        "ab".repeat(32)
    );
    let pins = write("pins.toml", pins.as_bytes(), 0o644);
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_x0ne-proxy"))
        .args(["--gateway", &gateway, "--key-file", &key, "--pins", &pins])
        .args(["--local-token-file", &token, "--listen", "127.0.0.1:0"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    until("the binary's ask ahead of a question", || {
        !seen.lock().unwrap().is_empty()
    })
    .await;
    // Time for a second ask, were one made, and for the line to be written.
    tokio::time::sleep(Duration::from_millis(1_500)).await;
    child.start_kill().unwrap();
    let out = child.wait_with_output().await.unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("x0ne-proxy: READY http://127.0.0.1:"), "{err}");
    let seen = seen.lock().unwrap();
    // Both documents are asked at once; the first refusal read ends the other's fetch.
    assert!((1..=2).contains(&seen.len()), "{seen:?}");
    let bearer = format!("Some(\"Bearer {api_key}\")");
    for (i, asked) in seen.iter().enumerate() {
        let path = asked.split(' ').nth(1).unwrap();
        let known = path.starts_with("/v2/e2e/up/key?model=qwen3%3A0.6b&nonce=")
            || path == "/v2/e2e/up/collateral?model=qwen3%3A0.6b";
        assert!(asked.starts_with("GET ") && known, "{asked}");
        assert!(asked.ends_with(&bearer), "{asked}");
        assert!(!seen[..i].contains(asked), "asked twice: {seen:?}");
    }
    let said = "no key is held ahead of the first request (not served by the gateway: \
                node_not_up); the first request verifies on its path";
    assert_eq!(err.matches(said).count(), 1, "{err}");
    for secret in [KEY_SECRET, LOCAL_TOKEN] {
        assert!(!err.contains(secret), "a secret on stderr: {err}");
    }
}

/// Its module `host_clock` is not at the root of this file: the filter of the runs is
/// `::host_clock::`, a module within another.
mod start {
    /// The tests of this file held on the host's clock: `ci/proxy-tests.sh` runs them
    /// alone, one at a time, once the others are done (`--alone`); its runs of the
    /// others skip them.
    mod host_clock {
        use super::super::*;

        /// The key of a node that is up is verified as the proxy starts: the first question finds it,
        /// waits for no verification and makes no ask of its own. Far from the key's end, nothing more
        /// is asked.
        #[tokio::test]
        async fn as_it_starts_the_proxy_verifies_the_key_and_the_first_question_finds_it() {
            let clock = clock_at(T0);
            let source = Source::new(&clock, true);
            // A verification takes 300 ms of real time here.
            source.delay_ms.store(300, Ordering::SeqCst);
            let p = proxy_of(&source, warm(&clock, 300));
            p.warm_keys();
            until("the key verified ahead", || source.answered_up() == 1).await;
            settled().await;
            let (lease, took, begun) = question(&p).await;
            let lease = lease.expect("a key");
            assert!(took < Duration::from_millis(150), "{took:?}");
            assert_eq!((nth(&lease), lease.reused, begun), ((1, true), true, false));
            assert!(p.reuse.seal(&lease, b"q", &[0; 32]).is_ok());
            assert_eq!(source.asks(), (0, 1));
            quiet().await;
            assert_eq!(source.asks(), (0, 1));
            // Verified as any key: reused for the age this proxy allows, and no longer.
            assert_eq!(lease.valid_until_unix, T0 + 300);
            clock.store(T0 + 239, Ordering::SeqCst);
            assert!(p.reuse.seal(&lease, b"q", &[0; 32]).is_ok());
            clock.store(T0 + 300, Ordering::SeqCst);
            let closed = p.reuse.seal(&lease, b"q", &[0; 32]).map(drop);
            assert!(
                matches!(closed, Err(Unsealed::WindowClosed { .. })),
                "{:?}",
                closed.map_err(|_| "refused")
            );
        }

        /// A question that comes while the key is verified at the start waits for that verification,
        /// the one that runs for its model, and makes no ask of its own.
        #[tokio::test]
        async fn a_question_during_the_verification_at_the_start_waits_for_it_and_asks_nothing() {
            let clock = clock_at(T0);
            let source = Source::new(&clock, true);
            source.delay_ms.store(400, Ordering::SeqCst);
            let p = proxy_of(&source, warm(&clock, 300));
            p.warm_keys();
            until("the verification ahead begun", || source.asks().1 == 1).await;
            let (lease, took, _) = question(&p).await;
            let lease = lease.expect("a key");
            assert_eq!((nth(&lease), lease.reused), ((1, true), false));
            assert!(took < Duration::from_millis(1_500), "{took:?}");
            assert_eq!(source.asks(), (0, 1));
        }

        /// Without a question, a key held is verified again in the lead of its window by the ask that
        /// starts nothing: over twenty minutes, at the seconds of a client in steady use
        /// (`key_reuse.rs`). A key whose end passed unseen is not verified again before a question.
        #[tokio::test]
        async fn without_a_question_the_key_is_verified_again_ahead_of_its_end() {
            let clock = clock_at(T0);
            let source = Source::new(&clock, true);
            let p = proxy_of(&source, warm(&clock, 300));
            p.warm_keys();
            until("the key verified at the start", || {
                source.answered_up() == 1
            })
            .await;
            for (done, t) in [240, 480, 720, 960, 1_200].into_iter().enumerate() {
                let done = done as u64 + 1;
                // A second before the lead: nothing.
                clock.store(T0 + t - 1, Ordering::SeqCst);
                quiet().await;
                assert_eq!(source.asks(), (0, done), "+{t}");
                let (lease, took, begun) = question(&p).await;
                let lease = lease.expect("a key");
                assert_eq!(
                    (nth(&lease), lease.reused, begun),
                    ((done, true), true, false)
                );
                assert!(took < Duration::from_millis(100), "+{t}: {took:?}");
                clock.store(T0 + t, Ordering::SeqCst);
                until("the key verified again", || {
                    source.answered_up() == done + 1
                })
                .await;
                settled().await;
                let (lease, _, begun) = question(&p).await;
                let lease = lease.expect("a key");
                assert_eq!(
                    (nth(&lease), lease.reused, begun),
                    ((done + 1, true), true, false),
                    "+{t}"
                );
                assert_eq!(lease.valid_until_unix, T0 + t + 300);
            }
            assert_eq!(source.asks(), (0, 6));
            clock.store(T0 + 100_000, Ordering::SeqCst);
            quiet().await;
            assert_eq!(source.asks(), (0, 6));
        }

        /// An ask ahead of a key's end that is not served (`503 no_key_ahead`, an older gateway's 404,
        /// a 429) or does not answer in time is made once per key. The key holds until its own end, and
        /// a request in the lead of its window begins the verification ahead of its end, as before.
        #[tokio::test]
        async fn a_verification_ahead_that_is_not_served_is_asked_once_and_a_request_begins_its_own(
        ) {
            for up in [LIMITED, NO_KEY_AHEAD, NO_ROUTE, HANGS] {
                let clock = clock_at(T0);
                let source = Source::new(&clock, true);
                let p = proxy_of(&source, warm(&clock, 300));
                p.warm_keys();
                until("the key verified at the start", || {
                    source.answered_up() == 1
                })
                .await;
                source.up.store(up, Ordering::SeqCst);
                clock.store(T0 + 240, Ordering::SeqCst);
                until("the ask ahead of its end", || source.asks().1 == 2).await;
                // Without a request: nothing more, to the key's last second.
                for t in [250, 299] {
                    clock.store(T0 + t, Ordering::SeqCst);
                    quiet().await;
                    assert_eq!(source.asks(), (0, 2), "{up} +{t}");
                }
                let (lease, took, begun) = question(&p).await;
                let lease = lease.expect("a key");
                assert_eq!(
                    (nth(&lease), lease.reused, begun),
                    ((1, true), true, true),
                    "{up}"
                );
                assert!(took < Duration::from_millis(100), "{up}: {took:?}");
                until("the verification the request began", || {
                    source.asks().0 == 1
                })
                .await;
                settled().await;
                let (lease, _, begun) = question(&p).await;
                let lease = lease.expect("a key");
                assert_eq!(
                    (nth(&lease), lease.reused, begun),
                    ((2, false), true, false),
                    "{up}"
                );
                assert_eq!(source.asks(), (1, 2), "{up}");
                source.up.store(SERVED, Ordering::SeqCst);
                clock.store(T0 + 299 + 240, Ordering::SeqCst);
                until("that key verified again without a request", || {
                    source.answered_up() >= 2 && source.asks().1 == 3
                })
                .await;
                assert_eq!(source.asks().0, 1, "{up}");
            }
        }

        /// A verification at the start that never answers is dropped within its bound: the question
        /// that waited for it then verifies on its path, and nothing is asked again.
        #[tokio::test]
        async fn a_verification_at_the_start_that_never_answers_is_dropped_within_its_bound() {
            let clock = clock_at(T0);
            let source = Source::new(&clock, true);
            source.up.store(HANGS, Ordering::SeqCst);
            let p = proxy_of(&source, warm(&clock, 300));
            p.warm_keys();
            until("the verification ahead begun", || source.asks().1 == 1).await;
            let (lease, took, _) = question(&p).await;
            let lease = lease.expect("a key");
            assert_eq!((nth(&lease), lease.reused), ((1, false), false));
            assert!(
                took >= WITHIN / 2 && took < WITHIN + Duration::from_secs(2),
                "{took:?}"
            );
            assert_eq!(source.asks(), (1, 1));
            quiet().await;
            assert_eq!(source.asks(), (1, 1));
        }

        /// A model whose verification at the start does not answer holds up no other model's.
        #[tokio::test]
        async fn a_model_whose_node_does_not_answer_holds_up_no_other_models_key() {
            let clock = clock_at(T0);
            let source = Source::new(&clock, true);
            let p = proxy_to(
                "http://127.0.0.1:9",
                &source,
                warm(&clock, 300),
                &[MODEL, SLOW],
            );
            let t = Instant::now();
            p.warm_keys();
            until("the other model's key", || source.answered_up() == 1).await;
            assert!(t.elapsed() < WITHIN, "{:?}", t.elapsed());
            settled().await;
            let lease = question(&p).await.0.expect("a key");
            assert_eq!((nth(&lease), lease.reused), ((1, true), true));
            assert_eq!(source.asks(), (0, 2));
        }

        /// The measure, through the proxy's own listener, with a verification of 1.43 s: the
        /// first question's wait with the verification on its path (before), with the key verified as
        /// the proxy started 2 s earlier (none), and 0.5 s earlier (what is left of the one that runs).
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn the_first_question_does_not_wait_for_a_key_verified_as_the_proxy_started() {
            let verification = Duration::from_millis(VERIFICATION_MS);
            let (mut took, mut after) = (Vec::new(), Vec::new());
            for (ahead, after_ms) in [(false, 2_000), (true, 2_000), (true, 500)] {
                let (gateway, sealed) = refusing_gateway().await;
                let clock = clock_at(T0);
                let source = Source::new(&clock, true);
                source.delay_ms.store(VERIFICATION_MS, Ordering::SeqCst);
                let reuse = if ahead {
                    cold(&clock, 300).warm_keys(EVERY, Duration::from_secs(10))
                } else {
                    cold(&clock, 300)
                };
                let mut p = proxy_to(&gateway, &source, reuse, &[MODEL]);
                let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                Arc::get_mut(&mut p).unwrap().bound = l.local_addr().unwrap();
                let base = format!("http://{}/v1", l.local_addr().unwrap());
                let began = Instant::now();
                p.warm_keys();
                tokio::spawn(async move { axum::serve(l, proxy::router(p)).await.unwrap() });
                tokio::time::sleep(Duration::from_millis(after_ms)).await;
                let t = Instant::now();
                after.push(t - began);
                let r = reqwest::Client::new()
                    .post(format!("{base}/chat/completions"))
                    .json(&json!({ "model": MODEL, "messages": [{ "role": "user", "content": "q" }] }))
                    .send()
                    .await
                    .unwrap();
                let waited = t.elapsed();
                assert_eq!(r.status(), 503);
                assert_eq!(sealed.load(Ordering::SeqCst), 1);
                assert_eq!(source.asks(), (u64::from(!ahead), u64::from(ahead)));
                took.push(waited);
            }
            eprintln!(
                "first question, a verification of {VERIFICATION_MS} ms: on its path {:?}; verified as \
                 the proxy started, question 2 s later {:?}; question 0.5 s after the start {:?}",
                took[0], took[1], took[2]
            );
            assert!(took[0] >= verification, "{took:?}");
            assert!(took[1] < Duration::from_millis(400), "{took:?}");
            // What is left of the verification when the question is sent, from the time that passed
            // since it began (2026-12-05: was 0.5 s, the sleep's nominal time).
            let left = verification.saturating_sub(after[2]);
            assert!(
                took[2] >= left.saturating_sub(Duration::from_millis(200))
                    && took[2] < verification,
                "{took:?} {after:?}"
            );
        }
    }
}
