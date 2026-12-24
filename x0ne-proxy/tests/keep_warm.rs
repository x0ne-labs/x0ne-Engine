//! The proxy's connection to the gateway is kept open between a client's requests: nginx
//! closes a connection idle for 75 s, and a new one costs a TCP and a TLS handshake. While a
//! request ended less than a while ago, an idle connection carries a `GET /healthz`, which says
//! nothing of a client's and carries no API key; past that while, nothing is sent. The gateway
//! double here closes a connection idle for longer than `IDLE_CLOSE`, as nginx does, and counts
//! the connections it accepted.

use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use x0ne_proxy::proxy::{
    self, Evidence, Fut, KeyRefusal, KeySource, Opener, Proxy, RetryGuard, Reuse, TdKey,
};

const MODEL: &str = "m";
/// The double closes a connection idle this long (nginx: `keepalive_timeout`, 75 s).
const IDLE_CLOSE: Duration = Duration::from_millis(1_000);
/// The proxy's: under `IDLE_CLOSE`, as `WARM_EVERY` (45 s) is under 75 s.
const EVERY: Duration = Duration::from_millis(300);
const FOR: Duration = Duration::from_millis(3_000);

/// What the double saw: per request, its connection, its request line, and whether it carried
/// an `Authorization` header or a body.
#[derive(Debug, Clone)]
struct Seen {
    conn: u64,
    line: String,
    authorization: bool,
    body: usize,
}

struct Gateway {
    url: String,
    conns: Arc<AtomicU64>,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Gateway {
    fn conns(&self) -> u64 {
        self.conns.load(Ordering::SeqCst)
    }
    fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
    fn pings(&self) -> usize {
        self.seen()
            .iter()
            .filter(|s| s.line == "GET /healthz HTTP/1.1")
            .count()
    }
}

/// An HTTP/1.1 gateway double with keep-alive: `GET /healthz` is answered 200, any other request
/// 503 (the sealed request: what counts here is the connection it took). A connection idle for
/// `IDLE_CLOSE` is closed.
async fn gateway() -> Gateway {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let conns = Arc::new(AtomicU64::new(0));
    let seen: Arc<Mutex<Vec<Seen>>> = Arc::default();
    let (c, s) = (conns.clone(), seen.clone());
    tokio::spawn(async move {
        loop {
            let (tcp, _) = l.accept().await.unwrap();
            let conn = c.fetch_add(1, Ordering::SeqCst) + 1;
            let seen = s.clone();
            tokio::spawn(async move {
                let mut tcp = BufReader::new(tcp);
                loop {
                    let mut line = String::new();
                    match tokio::time::timeout(IDLE_CLOSE, tcp.read_line(&mut line)).await {
                        Ok(Ok(n)) if n > 0 => {}
                        _ => return,
                    }
                    let (mut length, mut authorization) = (0, false);
                    loop {
                        let mut h = String::new();
                        if tcp.read_line(&mut h).await.unwrap_or(0) == 0 {
                            return;
                        }
                        let h = h.trim_end().to_ascii_lowercase();
                        if h.is_empty() {
                            break;
                        }
                        if let Some(v) = h.strip_prefix("content-length:") {
                            length = v.trim().parse().unwrap();
                        }
                        authorization |= h.starts_with("authorization:");
                    }
                    let mut body = vec![0; length];
                    tcp.read_exact(&mut body).await.unwrap();
                    let line = line.trim_end().to_string();
                    let ping = line == "GET /healthz HTTP/1.1";
                    seen.lock().unwrap().push(Seen {
                        conn,
                        line,
                        authorization,
                        body: length,
                    });
                    let (status, body) = if ping {
                        ("200 OK", json!({ "status": "ok" }))
                    } else {
                        (
                            "503 Service Unavailable",
                            json!({ "error": { "message": "full", "type": "server_error",
                                "param": null, "code": "queue_full" } }),
                        )
                    };
                    let body = body.to_string();
                    let head = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\n\r\n",
                        body.len()
                    );
                    let tcp = tcp.get_mut();
                    if tcp.write_all(head.as_bytes()).await.is_err()
                        || tcp.write_all(body.as_bytes()).await.is_err()
                    {
                        return;
                    }
                }
            });
        }
    });
    Gateway { url, conns, seen }
}

/// A key source that hands out a key without the network: the sealed request is the only one a
/// client's request sends.
struct Keys;

impl KeySource for Keys {
    fn key<'a>(&'a self, _: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
        Box::pin(async { Ok(Box::new(Key) as Box<dyn TdKey>) })
    }
}

struct Key;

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
        [7; 32]
    }
    fn verified(&self) -> Value {
        json!({ "by": "the test" })
    }
    fn evidence(&self) -> Evidence {
        let now = x0ne_proxy::time::now_unix();
        Evidence {
            verified_at_unix: now,
            session_expires_at_unix: now + 100_000,
            gpu_verdict_expires_at_unix: None,
            collateral_expires_at_unix: now + 100_000,
            reuse_expires_at_unix: now + 100_000,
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
        Ok((body.to_vec(), Box::new(NotOpened)))
    }
}

/// A proxy before `gateway`, keeping its connection warm or not; its local base URL.
async fn proxy_to(gateway: &str, warm: bool) -> String {
    let reuse = Reuse::new(300);
    let reuse = if warm {
        reuse.keep_warm(EVERY, FOR)
    } else {
        reuse
    };
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p = Arc::new(Proxy {
        gateway: gateway.to_string(),
        api_key: "x0ne-sk-k1.secret".into(),
        pins: std::collections::BTreeMap::from([(MODEL.to_string(), "ab".repeat(32))]),
        keys: Box::new(Keys),
        reuse,
        http: proxy::gateway_client().unwrap(),
        local_token: None,
        bound: l.local_addr().unwrap(),
        dev: false,
        retries: RetryGuard::new(true),
    });
    let base = format!("http://{}/v1", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, proxy::router(p)).await.unwrap() });
    base
}

async fn ask(base: &str) -> u16 {
    ask_for(base, MODEL).await
}

async fn ask_for(base: &str, model: &str) -> u16 {
    reqwest::Client::new()
        .post(format!("{base}/chat/completions"))
        .json(&json!({ "model": model, "messages": [{ "role": "user", "content": "q" }] }))
        .send()
        .await
        .unwrap()
        .status()
        .as_u16()
}

/// Before: a request after a silence longer than nginx's keep-alive took a new connection. Now
/// the connection is used while the client is silent, and the next request takes it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn after_a_silence_the_next_request_takes_the_connection_kept_open() {
    for warm in [false, true] {
        let g = gateway().await;
        let base = proxy_to(&g.url, warm).await;
        assert_eq!(ask(&base).await, 503);
        assert_eq!(g.conns(), 1, "warm {warm}");
        // A silence of twice the double's keep-alive.
        tokio::time::sleep(IDLE_CLOSE * 2 + Duration::from_millis(200)).await;
        assert_eq!(ask(&base).await, 503);
        let chats: Vec<_> = g
            .seen()
            .into_iter()
            .filter(|s| s.line.starts_with("POST "))
            .collect();
        assert_eq!(chats.len(), 2, "warm {warm}: {chats:?}");
        if warm {
            assert_eq!((g.conns(), chats[1].conn), (1, 1), "{:?}", g.seen());
            assert!(g.pings() >= 3, "{:?}", g.seen());
        } else {
            assert_eq!((g.conns(), chats[1].conn), (2, 2), "{:?}", g.seen());
            assert_eq!(g.pings(), 0);
        }
    }
}

/// While a request is in flight, a chat or `/v1/usage`, nothing else is begun: a ping then would
/// open a second connection for nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nothing_is_sent_to_keep_the_connection_while_a_request_is_in_flight() {
    // A double whose sealed path answers after 2 s.
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let pings = Arc::new(AtomicU64::new(0));
    let counted = pings.clone();
    let app = axum::Router::new()
        .route(
            "/healthz",
            axum::routing::get(move || {
                counted.fetch_add(1, Ordering::SeqCst);
                async { axum::Json(json!({ "status": "ok" })) }
            }),
        )
        .fallback(|| async {
            tokio::time::sleep(Duration::from_millis(2_000)).await;
            (
                axum::http::StatusCode::SERVICE_UNAVAILABLE,
                axum::Json(
                    json!({ "error": { "message": "full", "type": "server_error",
                    "param": null, "code": "queue_full" } }),
                ),
            )
        });
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    let base = proxy_to(&url, true).await;
    // 2 s in flight: some six turns of `EVERY`, and nothing sent.
    assert_eq!(ask(&base).await, 503);
    assert_eq!(pings.load(Ordering::SeqCst), 0);
    // Then the connection is kept again: one ping a turn of `EVERY` at most, of the time that
    // passed (2026-12-05: was at most 3, whatever a loaded machine's sleep took).
    let t = Instant::now();
    tokio::time::sleep(EVERY * 3 + Duration::from_millis(100)).await;
    let (got, passed) = (pings.load(Ordering::SeqCst), t.elapsed());
    let most = u64::try_from(passed.as_millis() / EVERY.as_millis()).unwrap() + 1;
    assert!((1..=most).contains(&got), "{got} pings in {passed:?}");
    // `/v1/usage`, 2 s in flight: nothing begun meanwhile (one begun just before may land).
    let before = pings.load(Ordering::SeqCst);
    let status = reqwest::Client::new()
        .get(format!("{base}/usage"))
        .send()
        .await
        .unwrap()
        .status();
    assert_eq!(status, 503);
    assert!(pings.load(Ordering::SeqCst) <= before + 1);
}

/// Its module `host_clock` is not at the root of this file: the filter of the runs is
/// `::host_clock::`, a module within another.
mod connection {
    /// The tests of this file held on the host's clock: `ci/proxy-tests.sh` runs them
    /// alone, one at a time, once the others are done (`--alone`); its runs of the
    /// others skip them.
    mod host_clock {
        use super::super::*;

        /// What keeps the connection open carries nothing of a client's: a `GET /healthz`, no API key,
        /// no body. Nothing is sent before a client's first request to the gateway (one refused here, for
        /// a model not pinned, is none), nor once `FOR` has passed since its last; the next request starts
        /// it again.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn the_connection_is_kept_with_nothing_of_a_client_and_only_for_a_while_after_a_request(
        ) {
            let g = gateway().await;
            let base = proxy_to(&g.url, true).await;
            assert_eq!(ask_for(&base, "not-pinned").await, 404);
            // Refused once its key is verified, before anything is sealed: nothing sent either (a
            // review's finding, 2026-12-02).
            let status = reqwest::Client::new()
                .post(format!("{base}/chat/completions"))
                .json(
                    &json!({ "model": MODEL, "messages": [{ "role": "user", "content": "q" }],
                    "x0ne": 1 }),
                )
                .send()
                .await
                .unwrap()
                .status();
            assert_eq!(status, 400);
            tokio::time::sleep(EVERY * 3).await;
            assert_eq!((g.conns(), g.seen().len()), (0, 0));
            assert_eq!(ask(&base).await, 503);
            tokio::time::sleep(FOR + EVERY * 2).await;
            let pings = g.pings();
            // One every `EVERY` for `FOR`: 10 here, give or take the scheduler.
            assert!((7..=11).contains(&pings), "{pings}: {:?}", g.seen());
            for s in g.seen() {
                if s.line.starts_with("POST ") {
                    assert!(s.authorization, "{s:?}");
                } else {
                    assert_eq!(
                        (s.line.as_str(), s.authorization, s.body),
                        ("GET /healthz HTTP/1.1", false, 0),
                        "{s:?}"
                    );
                }
            }
            // Past `FOR`: nothing more.
            tokio::time::sleep(EVERY * 4).await;
            assert_eq!(g.pings(), pings);
            // The next request starts it again (2026-12-05: was 3 turns of `EVERY`, then the count).
            assert_eq!(ask(&base).await, 503);
            let t = Instant::now();
            while g.pings() == pings && t.elapsed() < Duration::from_secs(5) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert!(g.pings() > pings, "{:?}", g.seen());
        }
    }
}
