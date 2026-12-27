//! An answer given as it comes (`stream: true`, on a key whose TD meters its streams): what the
//! local client reads before the receipt is checked, and what it never reads when a check fails.
//! The gateway and the TD are one stand-in that writes the real frames, sealed and signed; the
//! reader is x0ne-sdk's own, on a key no quote bound (`dev-node`).

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use ed25519_dalek::{Signer as _, SigningKey};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::sync::{mpsc, Semaphore};
use x0ne_proxy::proxy::{self, Evidence, Fut, KeyRefusal, KeySource, Opener, Proxy, TdKey};
use x0ne_proxy::{hex, wire};
use x0ne_sdk::attest::E2eStream;
use x0ne_sdk::e2e::{self, Gateway};
use x0ne_sdk::metered::{self, MEDIA_TYPE_METERED};
use x0ne_sdk::ohttp::{self, KeyConfig, MEDIA_TYPE_CHUNKED_REQUEST, MEDIA_TYPE_REQUEST};
use x0ne_sdk::sealed_stream::{Framer, PendingStream, MIN_CHUNKS};
use x0ne_sdk::usage::{self, UsageRecord, REFERENCE_HEADER};

const MODEL: &str = "qwen3:0.6b";
const API_KEY: &str = "x0ne-sk-k1.k3y-s3cr3t-half";
const DIGEST: &str = "4242424242424242424242424242424242424242424242424242424242424242";
const SEED: [u8; 32] = [0x41; 32];
const L: E2eStream = E2eStream::DEFAULT;
const PARTS: [&str; 5] = ["The", " quorum", " is", " seven", "teen."];
const TEXT: &str = "The quorum is seventeen.";
/// The frames of a stream of [`MIN_CHUNKS`]: its chunks and its record.
const FRAMES: usize = MIN_CHUNKS as usize + 1;
/// How often an idle connection to the gateway carries a `GET /healthz`.
const WARM: Duration = Duration::from_millis(100);
const AT_THE_END: &str = "sealed; receipt checked at the end";
const BEFORE: &str = "sealed; verified";
const CALL: &str =
    "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

fn session() -> SigningKey {
    SigningKey::from_bytes(&[5; 32])
}

fn public() -> [u8; 32] {
    session().verifying_key().to_bytes()
}

/// Standard base64, padded.
fn b64(bytes: &[u8]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = c
            .iter()
            .enumerate()
            .fold(0u32, |n, (i, b)| n | (u32::from(*b) << (16 - 8 * i)));
        for i in 0..4 {
            if i <= c.len() {
                out.push(char::from(ABC[(n >> (18 - 6 * i)) as usize & 63]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

// ── The stand-in ───────────────────────────────────────────────────────

/// The usage record that goes with a stream.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Recorded {
    /// The one of its answer, as a TD signs it.
    Its,
    /// None: its frame is left out.
    Missing,
    /// The record of an answer that never was.
    Zero,
    OtherReference,
    OtherKey,
    OtherCounts,
}

/// How a stream ends.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ends {
    Receipt,
    /// A 200 whose generation fails after its words.
    Fails,
    /// The TD's refusal, inside the chunks.
    Refused,
}

/// What the stand-in answers its next question with.
#[derive(Clone)]
struct Script {
    parts: Vec<&'static str>,
    ends: Ends,
    /// The receipt signs another text than the one sent.
    forged: bool,
    /// The receipt signs another reference than the request's.
    receipt_of_another: bool,
    recorded: Recorded,
    /// The frames as they leave, bent.
    bend: Arc<dyn Fn(Vec<Vec<u8>>) -> Vec<Vec<u8>> + Send + Sync>,
    /// Frames sent before [`Node::go`] is waited for.
    hold_after: usize,
    /// The wait before the head, and before each frame but the first.
    head_after: Duration,
    pace: Duration,
    /// Its count of chunks: a power of two from [`MIN_CHUNKS`] on.
    chunks: u64,
    /// The connection is cut after the frames, and not ended.
    cut: bool,
    media: &'static str,
    /// The references its head names, given the request's.
    names: fn(String) -> Vec<String>,
    /// The gateway refuses with this status before the TD.
    refuses: Option<u16>,
}

impl Default for Script {
    fn default() -> Self {
        Self {
            parts: PARTS.to_vec(),
            ends: Ends::Receipt,
            forged: false,
            receipt_of_another: false,
            recorded: Recorded::Its,
            bend: Arc::new(|f| f),
            hold_after: usize::MAX,
            head_after: Duration::ZERO,
            pace: Duration::ZERO,
            chunks: MIN_CHUNKS,
            cut: false,
            media: MEDIA_TYPE_METERED,
            names: |its| vec![its],
            refuses: None,
        }
    }
}

struct Node {
    script: Mutex<Script>,
    /// Every request to the sealed route: its headers, and its body opened if it was a stream's.
    came: Mutex<Vec<(HeaderMap, Option<Value>)>>,
    go: Semaphore,
    /// Frames its caller took.
    sent: AtomicUsize,
    whole: AtomicBool,
    /// Its answer was let go of before its end.
    left: AtomicBool,
    /// The `GET /healthz` it answered.
    pings: AtomicUsize,
}

/// A body made of what a channel brings.
struct Frames(mpsc::Receiver<Result<Bytes, std::io::Error>>);

impl futures_core::Stream for Frames {
    type Item = Result<Bytes, std::io::Error>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

fn sse(v: &Value) -> Vec<u8> {
    format!("data: {v}\n\n").into_bytes()
}

fn chunk_of(delta: Value, finish_reason: Value) -> Value {
    json!({
        "id": "chatcmpl-0000000000000000000000ff", "object": "chat.completion.chunk", "created": 1,
        "model": MODEL,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }],
    })
}

/// The event that carries the receipt over `text`, for `reference`.
fn receipt_event(text: &str, reference: &[u8; 32], asked: &Value) -> Value {
    let salt = [0x5a; 32];
    let commitment = Sha256::new()
        .chain_update(x0ne_sdk::receipt::OUTPUT_LABEL)
        .chain_update(salt)
        .chain_update(text.as_bytes())
        .finalize();
    let mut signed = json!({
        "model_digest_hex": DIGEST,
        "output_commitment_hex": hex(&commitment[..]),
        "prompt_tokens": 13,
        "completion_tokens": 5,
        "compute_device": "cpu",
        "session_public_key_hex": hex(&public()),
        "reference_hex": hex(reference),
    });
    if asked["temperature"].as_f64().is_some_and(|t| t > 0.0) {
        signed["sampling"] =
            json!({ "temperature": asked["temperature"], "top_p": 1.0, "seed": 7 });
    }
    let payload = serde_json::to_vec(&signed).unwrap();
    let mut message = x0ne_sdk::receipt::RECEIPT_DOMAIN.to_vec();
    message.extend_from_slice(&payload);
    let mut event = chunk_of(json!({}), json!("stop"));
    event["x0ne"] = json!({
        "signed_payload_b64": b64(&payload),
        "receipt": { "signature_hex": hex(&session().sign(&message).to_bytes()) },
        "opening": { "salt_hex": hex(&salt) },
    });
    event
}

/// The frames of the answer `script` says, to a question asked under `reference`.
fn frames_of(
    script: &Script,
    writer: ohttp::ChunkedResponseWriter,
    reference: &[u8; 32],
    asked: &Value,
) -> Vec<Vec<u8>> {
    let text = script.parts.concat();
    let refusal = json!({ "error": { "message": "no such option", "type": "invalid_request_error",
        "code": "invalid_body" } });
    let failure = sse(&json!({ "error": { "message": "generation stalled",
        "type": "server_error", "code": "generation_failed" } }));
    let signed_text = if script.forged { "another text" } else { &text };
    let signed_for = if script.receipt_of_another {
        [0x77; 32]
    } else {
        *reference
    };
    let last = receipt_event(signed_text, &signed_for, asked);
    let mut queued: Vec<Vec<u8>> = script
        .parts
        .iter()
        .map(|p| sse(&chunk_of(json!({ "content": p }), Value::Null)))
        .collect();
    let (status, ctype, tail) = match script.ends {
        Ends::Receipt => {
            let tail = [sse(&last), b"data: [DONE]\n\n".to_vec()].concat();
            (200, "text/event-stream", tail)
        }
        Ends::Fails => (200, "text/event-stream", failure),
        Ends::Refused => {
            queued = vec![serde_json::to_vec(&refusal).unwrap()];
            (400, "application/json", Vec::new())
        }
    };
    let mut framer = Framer::new(L, status, ctype, &[]);
    for e in &queued {
        framer.push(e);
    }
    let mut writer = writer;
    let mut frames: Vec<Vec<u8>> = (1..script.chunks)
        .map(|_| {
            let sealed = writer.chunk(&framer.chunk().unwrap()).unwrap();
            metered::ohttp_frame(&sealed).unwrap()
        })
        .collect();
    let its = if script.ends == Ends::Receipt {
        UsageRecord::of_answer(&serde_json::to_vec(&last).unwrap(), public(), signed_for).unwrap()
    } else {
        UsageRecord::zero([0x42; 32], public(), *reference)
    };
    let (record, signer) = match script.recorded {
        Recorded::Its | Recorded::Missing => (its, session()),
        Recorded::Zero => (
            UsageRecord::zero([0x42; 32], public(), *reference),
            session(),
        ),
        Recorded::OtherReference => {
            let mut other = its;
            other.reference = [0x77; 32];
            (other, session())
        }
        Recorded::OtherKey => (its, SigningKey::from_bytes(&[6; 32])),
        Recorded::OtherCounts => {
            let mut other = its;
            other.completion_tokens += 1;
            (other, session())
        }
    };
    let body = record.body();
    let value = usage::header_value(&body, &signer.sign(&usage::message(&body)).to_bytes());
    if script.recorded != Recorded::Missing {
        frames.push(metered::record_frame(&value).unwrap());
    }
    let sealed = writer.last(&framer.last(&tail).unwrap()).unwrap();
    frames.push(metered::ohttp_frame(&sealed).unwrap());
    (script.bend)(frames)
}

/// `POST /v2/e2e/chat`, as the gateway and the TD behind it serve it to a stream.
async fn node(State(n): State<Arc<Node>>, headers: HeaderMap, body: Bytes) -> Response {
    let script = n.script.lock().unwrap().clone();
    if headers[header::CONTENT_TYPE] != MEDIA_TYPE_CHUNKED_REQUEST {
        n.came.lock().unwrap().push((headers, None));
        let said = json!({ "error": { "message": "a whole question", "type": "test",
            "code": "asked_whole" } });
        return (StatusCode::IM_A_TEAPOT, axum::Json(said)).into_response();
    }
    let nonce = headers[wire::NONCE_HEADER].to_str().unwrap();
    let nonce = x0ne_proxy::unhex_n::<32>(nonce).unwrap();
    let reference = wire::reference_of(wire::key_id(API_KEY).unwrap(), &nonce);
    let (opened, responder) = Gateway::from_seed(&SEED).open_stream(&body).unwrap();
    let asked: Value = serde_json::from_slice(&opened.body).unwrap();
    n.came.lock().unwrap().push((headers, Some(asked.clone())));
    if let Some(status) = script.refuses {
        let said = json!({ "error": { "message": "not now", "type": "test", "code": "busy" } });
        let status = StatusCode::from_u16(status).unwrap();
        return (status, [("retry-after", "2")], axum::Json(said)).into_response();
    }
    if !script.head_after.is_zero() {
        tokio::time::sleep(script.head_after).await;
    }
    let writer = responder.writer(&[3; ohttp::RESPONSE_NONCE_LEN]).unwrap();
    let frames = frames_of(&script, writer, &reference, &asked);
    let (tx, rx) = mpsc::channel(1);
    let on = n.clone();
    tokio::spawn(async move {
        for (i, frame) in frames.into_iter().enumerate() {
            if i == script.hold_after {
                on.go.acquire().await.unwrap().forget();
            }
            if i > 0 && !script.pace.is_zero() {
                tokio::time::sleep(script.pace).await;
            }
            if tx.send(Ok(frame.into())).await.is_err() {
                on.left.store(true, SeqCst);
                return;
            }
            on.sent.fetch_add(1, SeqCst);
        }
        if script.cut {
            let _ = tx.send(Err(std::io::Error::other("cut"))).await;
        }
        on.whole.store(true, SeqCst);
    });
    let head = [
        (header::CONTENT_TYPE.as_str(), script.media),
        ("x0ne-node", "n1"),
    ];
    let mut r = (head, Body::from_stream(Frames(rx))).into_response();
    for named in (script.names)(hex(&reference)) {
        r.headers_mut()
            .append(REFERENCE_HEADER, named.parse().unwrap());
    }
    r
}

// ── The proxy in front of it ───────────────────────────────────────────

struct Keys {
    streams: bool,
}

struct Key {
    streams: bool,
}

impl KeySource for Keys {
    fn key<'a>(&'a self, _model: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
        let streams = self.streams;
        Box::pin(async move { Ok(Box::new(Key { streams }) as Box<dyn TdKey>) })
    }
}

/// A whole answer's opener: no test here gets one from the stand-in.
struct NoWhole;

impl Opener for NoWhole {
    fn open_verified(
        &self,
        _sealed: &[u8],
        _model_digest_hex: &str,
        _now: u64,
    ) -> Result<(e2e::Answer, Option<x0ne_sdk::receipt::Checked>), String> {
        Err("the stand-in answers no whole question".into())
    }
}

impl TdKey for Key {
    fn session_pubkey(&self) -> [u8; 32] {
        public()
    }
    fn verified(&self) -> Value {
        json!({ "by": "the test", "tcb_warning": "the test's warning" })
    }
    fn evidence(&self) -> Evidence {
        Evidence {
            verified_at_unix: x0ne_proxy::time::now_unix(),
            session_expires_at_unix: u64::MAX,
            gpu_verdict_expires_at_unix: None,
            collateral_expires_at_unix: u64::MAX,
            reuse_expires_at_unix: u64::MAX,
            use_bounds_read: true,
            all_read: true,
        }
    }
    fn seal(
        &self,
        body: &[u8],
        ikm: &[u8; 32],
        now: u64,
    ) -> Result<(Vec<u8>, Box<dyn Opener>), String> {
        let config = KeyConfig::parse(&Gateway::from_seed(&SEED).key_config()).unwrap();
        let inner = e2e::chat_request(body, now).map_err(|e| e.to_string())?;
        let (sealed, _) = ohttp::encapsulate_request(&config, &inner, ikm).unwrap();
        Ok((sealed, Box::new(NoWhole)))
    }
    fn streams(&self) -> bool {
        self.streams
    }
    /// What `x0ne_sdk::e2e::Client::seal_chat_stream_metered` does, on a key no quote bound.
    fn seal_stream(
        &self,
        body: &[u8],
        ikm: &[u8; 32],
        now: u64,
        reference: &[u8; 32],
    ) -> Result<(Vec<u8>, PendingStream), String> {
        let config = KeyConfig::parse(&Gateway::from_seed(&SEED).key_config()).unwrap();
        let body = e2e::referenced_body(body, reference).map_err(|e| e.to_string())?;
        let inner = e2e::chat_request(&body, now).map_err(|e| e.to_string())?;
        let (sealed, response) =
            ohttp::encapsulate_chunked_request(&config, &[&inner[..]], ikm).unwrap();
        let pending = PendingStream::for_tests(response, L, public(), &body, now, now + 3600, None);
        let pending = pending.map_err(|e| e.to_string())?;
        Ok((sealed, pending.metered_for_tests(*reference)))
    }
}

struct Up {
    url: String,
    node: Arc<Node>,
}

async fn listening(app: Router) -> String {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = l.local_addr().unwrap().to_string();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    at
}

async fn up_with(script: Script, streams: bool) -> Up {
    let n = Arc::new(Node {
        script: Mutex::new(script),
        came: Mutex::default(),
        go: Semaphore::new(0),
        sent: AtomicUsize::new(0),
        whole: AtomicBool::new(false),
        left: AtomicBool::new(false),
        pings: AtomicUsize::new(0),
    });
    let gateway = Router::new()
        .route("/v2/e2e/chat", post(node))
        .route(
            "/healthz",
            get(|State(n): State<Arc<Node>>| async move {
                n.pings.fetch_add(1, SeqCst);
                "ok"
            }),
        )
        .with_state(n.clone());
    let gateway = format!("http://{}", listening(gateway).await);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bound = l.local_addr().unwrap();
    let app = proxy::router(Arc::new(Proxy {
        gateway,
        api_key: API_KEY.into(),
        pins: BTreeMap::from([(MODEL.to_string(), DIGEST.to_string())]),
        keys: Box::new(Keys { streams }),
        reuse: proxy::Reuse::new(proxy::DEFAULT_KEY_MAX_AGE_SECS)
            .keep_warm(WARM, Duration::from_hours(1)),
        http: proxy::gateway_client().unwrap(),
        local_token: None,
        bound,
        dev: false,
        retries: proxy::RetryGuard::new(true),
    }));
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    Up {
        url: format!("http://{bound}/v1/chat/completions"),
        node: n,
    }
}

async fn up(script: Script) -> Up {
    up_with(script, true).await
}

/// What the local client read.
#[derive(Debug, Default)]
struct Read {
    status: u16,
    headers: HeaderMap,
    events: Vec<Value>,
    done: bool,
    /// The body broke off and was not ended.
    cut: bool,
    raw: String,
}

impl Read {
    fn take(&mut self, bytes: &[u8]) {
        self.raw.push_str(std::str::from_utf8(bytes).unwrap());
        self.events.clear();
        for event in self.raw.split_inclusive("\n\n") {
            let Some(data) = event
                .strip_prefix("data: ")
                .and_then(|e| e.strip_suffix("\n\n"))
            else {
                continue;
            };
            if data == "[DONE]" {
                self.done = true;
            } else {
                assert!(!self.done, "an event after [DONE]: {data}");
                self.events.push(serde_json::from_str(data).unwrap());
            }
        }
    }
    fn text(&self) -> String {
        self.events
            .iter()
            .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
            .collect()
    }
    fn header(&self, name: &str) -> &str {
        self.headers.get(name).map_or("", |v| v.to_str().unwrap())
    }
    fn error(&self) -> &Value {
        self.events.last().map_or(&Value::Null, |e| &e["error"])
    }
    /// Nothing in it says the answer is whole: what every refused answer must hold to.
    fn never_whole(&self, what: &str) {
        assert!(!self.done, "{what}: {}", self.raw);
        for said in [
            "\"finish_reason\":\"",
            "\"x0ne\":",
            "\"x0ne_proxy\":",
            "\"usage\":",
        ] {
            assert!(!self.raw.contains(said), "{what}: {said} in {}", self.raw);
        }
        assert!(!self.raw.contains("tool_calls"), "{what}: {}", self.raw);
    }
}

impl Up {
    fn call(&self, more: &Value) -> reqwest::RequestBuilder {
        let mut body = json!({ "model": MODEL, "stream": true,
            "messages": [{ "role": "user", "content": "how many" }] });
        for (k, v) in more.as_object().unwrap() {
            body[k] = v.clone();
        }
        reqwest::Client::new().post(&self.url).json(&body)
    }
    async fn begun(&self, more: Value) -> (reqwest::Response, Read) {
        let r = self.call(&more).send().await.unwrap();
        let read = Read {
            status: r.status().as_u16(),
            headers: r.headers().clone(),
            ..Read::default()
        };
        (r, read)
    }
    async fn ask(&self, more: Value) -> Read {
        let (r, read) = self.begun(more).await;
        rest_of(r, read).await
    }
    fn came(&self) -> usize {
        self.node.came.lock().unwrap().len()
    }
}

async fn rest_of(mut r: reqwest::Response, mut read: Read) -> Read {
    loop {
        match r.chunk().await {
            Ok(Some(bytes)) => read.take(&bytes),
            Ok(None) => return read,
            Err(_) => {
                read.cut = true;
                return read;
            }
        }
    }
}

async fn eventually(what: &str, so: impl Fn() -> bool) {
    for _ in 0..1000 {
        if so() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("never: {what}");
}

// ── What a client reads ────────────────────────────────────────────────

/// The words reach the client while the TD still writes: here it stops half way and waits. A
/// failure is an answer still given in one piece, at its end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_first_words_leave_before_the_node_has_ended() {
    let up = up(Script {
        hold_after: 8,
        ..Script::default()
    })
    .await;
    let asked = json!({ "stream_options": { "include_usage": true } });
    let (mut r, mut read) = up.begun(asked).await;
    assert_eq!(read.status, 200);
    while !read.text().starts_with("The quorum") {
        read.take(&r.chunk().await.unwrap().expect("words before the end"));
    }
    assert!(!up.node.whole.load(SeqCst), "the node had ended");
    read.never_whole("half way");
    assert_eq!(read.header("x0ne-proxy"), AT_THE_END);
    assert_eq!(read.header("content-type"), "text/event-stream");
    assert_eq!(read.header("x0ne-tcb-warning"), "the test's warning");

    up.node.go.add_permits(1);
    let read = rest_of(r, read).await;
    assert!(read.done && !read.cut, "{}", read.raw);
    assert_eq!(read.text(), TEXT);
    assert_eq!(up.came(), 1, "one sending");
}

/// A stream whose every check passed ends as OpenAI's does, with what was checked: the TD's
/// receipt, the proxy's word on it, and the counts the TD signed. The question left as a stream
/// asked for by name, its reference inside. A failure is a client left without its receipt.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_checked_stream_ends_with_its_receipt_and_its_signed_counts() {
    let up = up(Script::default()).await;
    let read = up
        .ask(json!({ "stream_options": { "include_usage": true }, "temperature": 0.5 }))
        .await;
    assert!(read.done && !read.cut, "{}", read.raw);
    assert_eq!(read.text(), TEXT);
    let first = &read.events[0]["choices"][0]["delta"];
    assert_eq!(*first, json!({ "role": "assistant", "content": "" }));
    let id = read.events[0]["id"].as_str().unwrap();
    assert!(id.starts_with("chatcmpl-"), "{id}");
    for e in &read.events {
        assert_eq!(e["object"], "chat.completion.chunk");
        assert_eq!((&e["id"], &e["model"]), (&json!(id), &json!(MODEL)));
    }
    let [.., last, counts] = &read.events[..] else {
        panic!("{}", read.raw)
    };
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert!(last["x0ne"]["receipt"]["signature_hex"].is_string());
    assert!(last["x0ne"]["signed_payload_b64"].is_string());
    assert_eq!(counts["choices"], json!([]));
    let usage = json!({ "prompt_tokens": 13, "completion_tokens": 5, "total_tokens": 18 });
    assert_eq!(counts["usage"], usage);
    let whole: Vec<_> = read.events[..read.events.len() - 2]
        .iter()
        .filter(|e| !e["choices"][0]["finish_reason"].is_null() || e["x0ne"].is_object())
        .collect();
    assert!(whole.is_empty(), "{whole:?}");

    let came = up.node.came.lock().unwrap();
    let [(headers, Some(asked))] = &came[..] else {
        panic!("{came:?}")
    };
    assert_eq!(headers[header::ACCEPT], MEDIA_TYPE_METERED);
    assert_eq!(asked["stream"], true);
    assert_eq!(
        asked["stream_options"],
        Value::Null,
        "the counts are the TD's"
    );
    let said = &last["x0ne_proxy"];
    assert_eq!(said["sealed"], true);
    assert_eq!(said["request_reference_hex"], asked["x0ne"]["reference"]);
    assert_eq!(said["usage_record_b64"].as_str().unwrap().len(), 268);
    assert_eq!(said["gateway_says"]["node"], "n1");
    assert_eq!(said["verified"]["by"], "the test");
}

/// Without `include_usage`, no usage chunk, as OpenAI's API says it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_counts_come_only_when_asked_for() {
    let up = up(Script::default()).await;
    let read = up.ask(json!({})).await;
    assert!(read.done, "{}", read.raw);
    assert!(!read.raw.contains("\"usage\":"), "{}", read.raw);
}

// ── What a client never reads ──────────────────────────────────────────

/// SECURITY: an answer whose receipt or usage record fails says so and never ends as a whole
/// one: an `error` event, then the connection cut, so a client that reads no `error` does not
/// take it for whole either. A failure is a client that trusts an answer nothing signs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_whose_receipt_or_record_fails_ends_in_an_error() {
    let base = Script::default;
    let recorded = |recorded| Script { recorded, ..base() };
    for (what, script) in [
        (
            "a receipt over another text",
            Script {
                forged: true,
                ..base()
            },
        ),
        (
            "a receipt of another request",
            Script {
                receipt_of_another: true,
                ..base()
            },
        ),
        ("no record", recorded(Recorded::Missing)),
        ("the zero record", recorded(Recorded::Zero)),
        (
            "another request's record",
            recorded(Recorded::OtherReference),
        ),
        ("a record another key signed", recorded(Recorded::OtherKey)),
        ("a record of other counts", recorded(Recorded::OtherCounts)),
    ] {
        let up = up(script).await;
        let read = up
            .ask(json!({ "stream_options": { "include_usage": true } }))
            .await;
        assert_eq!(read.status, 200, "{what}: {}", read.raw);
        assert_eq!(read.header("x0ne-proxy"), AT_THE_END, "{what}");
        read.never_whole(what);
        assert_eq!(
            read.error()["type"],
            "x0ne_proxy_refusal",
            "{what}: {}",
            read.raw
        );
        assert_eq!(
            read.error()["code"],
            "answer_refused",
            "{what}: {}",
            read.raw
        );
        let said = read.error()["message"].as_str().unwrap();
        assert!(said.contains("discard"), "{what}: {said}");
        assert!(read.cut, "{what}: ended as a whole answer is");
        assert_eq!(up.came(), 1, "{what}: sent again");
    }
}

/// SECURITY: a stream broken off after any of its frames, ended or cut, is never whole. Before
/// a word left, the client gets an HTTP error; after, an `error` event. A failure is a carrier
/// that shortens an answer unseen.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_broken_off_after_any_frame_is_never_whole() {
    let mut told = [0, 0];
    for keep in 0..FRAMES {
        for cut in [false, true] {
            let what = format!("{keep} frames, cut {cut}");
            let up = up(Script {
                bend: Arc::new(move |f| f[..keep].to_vec()),
                cut,
                ..Script::default()
            })
            .await;
            let read = up.ask(json!({})).await;
            read.never_whole(&what);
            if read.status == 200 {
                assert!(TEXT.starts_with(&read.text()), "{what}: {}", read.raw);
                assert!(read.error().is_object() && read.cut, "{what}: {}", read.raw);
                told[1] += 1;
            } else {
                assert_eq!(read.status, 502, "{what}: {}", read.raw);
                assert_eq!(read.header("x-should-retry"), "false", "{what}");
                told[0] += 1;
            }
            assert_eq!(up.came(), 1, "{what}: sent again");
        }
    }
    assert!(told[0] >= 2 && told[1] >= 20, "{told:?}");
}

/// SECURITY: a frame changed, sent twice, dropped or out of its place ends the stream there. A
/// failure is a carrier that changes an answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_frame_changed_replayed_dropped_or_moved_ends_the_stream() {
    type Bend = Arc<dyn Fn(Vec<Vec<u8>>) -> Vec<Vec<u8>> + Send + Sync>;
    let bends: [(&str, Bend); 5] = [
        (
            "changed",
            Arc::new(|mut f| {
                let end = f[6].len() - 20;
                f[6][end] ^= 1;
                f
            }),
        ),
        (
            "sent twice",
            Arc::new(|mut f| {
                let again = f[6].clone();
                f.insert(7, again);
                f
            }),
        ),
        (
            "dropped",
            Arc::new(|mut f| {
                f.remove(6);
                f
            }),
        ),
        (
            "moved",
            Arc::new(|mut f| {
                f.swap(6, 7);
                f
            }),
        ),
        (
            "the last one changed",
            Arc::new(|mut f| {
                let (last, mid) = (f.len() - 1, f[f.len() - 1].len() / 2);
                f[last][mid] ^= 1;
                f
            }),
        ),
    ];
    for (what, bend) in bends {
        let up = up(Script {
            bend,
            ..Script::default()
        })
        .await;
        let read = up.ask(json!({})).await;
        read.never_whole(what);
        assert!(TEXT.starts_with(&read.text()), "{what}: {}", read.raw);
        assert_eq!(
            read.error()["code"],
            "answer_refused",
            "{what}: {}",
            read.raw
        );
        assert!(read.cut, "{what}");
    }
}

fn with_a_tool() -> Value {
    json!({ "tools": [{ "type": "function",
        "function": { "name": "weather", "parameters": { "type": "object" } } }] })
}

/// A call the model wrote comes as OpenAI's `tool_calls` once every check passed, and never as
/// text. When a call is all the answer holds, nothing left before those checks, and the answer's
/// header says so.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_tool_call_is_given_once_the_answer_is_checked() {
    for (parts, text, said) in [
        (vec!["Let me look.", "\n", CALL], "Let me look.", AT_THE_END),
        (vec![CALL], "", BEFORE),
    ] {
        let signed = parts.concat();
        let up = up(Script {
            parts,
            ..Script::default()
        })
        .await;
        let read = up.ask(with_a_tool()).await;
        assert!(read.done && !read.cut, "{}", read.raw);
        assert_eq!(read.header("x0ne-proxy"), said);
        assert_eq!(read.text(), text);
        let last = read.events.last().unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(last["x0ne_proxy"]["signed_text"], signed);
        let call = &read.events[read.events.len() - 2]["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(call["index"], 0);
        assert_eq!(call["function"]["name"], "weather");
        assert_eq!(call["function"]["arguments"], "{\"city\": \"Paris\"}");
    }
}

/// The words of the last chunk, and those held back as a call may begin with them, come once the
/// answer is checked. A failure is an answer said whole that lacks its end.
#[tokio::test]
async fn the_end_of_the_text_is_given_with_the_last_chunk() {
    // More events than the chunks before the last hold: 40 of over 200 bytes in 15 of 256.
    let long = || PARTS.repeat(8);
    let with_a_call = [long(), vec!["\n", CALL]].concat();
    for (what, parts, more, text, why) in [
        ("a long answer", long(), json!({}), TEXT.repeat(8), "stop"),
        (
            "a long answer and its call",
            with_a_call,
            with_a_tool(),
            TEXT.repeat(8),
            "tool_calls",
        ),
        (
            "what looked like a call",
            vec!["The tag is ", "<tool_call"],
            with_a_tool(),
            "The tag is <tool_call".to_string(),
            "stop",
        ),
    ] {
        let up = up(Script {
            parts,
            ..Script::default()
        })
        .await;
        let read = up.ask(more).await;
        assert!(read.done && !read.cut, "{what}: {}", read.raw);
        assert_eq!(read.text(), text, "{what}");
        let last = read.events.last().unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], why, "{what}");
    }
}

/// SECURITY: no call comes of an answer that does not check, nor its text. A failure is a tool
/// run on an answer nothing signs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_tool_call_comes_of_a_stream_refused() {
    for (what, bent) in [
        (
            "forged",
            Script {
                forged: true,
                ..Script::default()
            },
        ),
        (
            "no record",
            Script {
                recorded: Recorded::Missing,
                ..Script::default()
            },
        ),
    ] {
        for (parts, status) in [(vec!["Let me look.", "\n", CALL], 200), (vec![CALL], 502)] {
            let up = up(Script {
                parts,
                ..bent.clone()
            })
            .await;
            let read = up.ask(with_a_tool()).await;
            assert_eq!(read.status, status, "{what}: {}", read.raw);
            read.never_whole(what);
            assert!(!read.raw.contains("Paris"), "{what}: {}", read.raw);
            assert!(!read.raw.contains("<tool_call>"), "{what}: {}", read.raw);
        }
    }
}

// ── What is refused before a word ──────────────────────────────────────

/// The TD's refusal inside the chunks comes back with its own status and code, as that of a
/// whole answer, and says the signed record bills nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_nodes_refusal_inside_the_stream_keeps_its_status() {
    let up = up(Script {
        ends: Ends::Refused,
        ..Script::default()
    })
    .await;
    let read = up.ask(json!({})).await;
    assert_eq!(read.status, 400, "{}", read.raw);
    let said: Value = serde_json::from_str(&read.raw).unwrap();
    assert_eq!(said["error"]["code"], "invalid_body");
    assert_eq!(read.header("x0ne-proxy-billed"), "none");
    assert_eq!(
        read.header("x0ne-proxy-relayed"),
        "from the node, sealed; no receipt"
    );
    assert_eq!(read.header("x-should-retry"), "false");
}

/// A generation that fails says so with the node's own code: in an event after its words, as an
/// HTTP error before any.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_generation_that_fails_says_so() {
    let up_after = up(Script {
        ends: Ends::Fails,
        ..Script::default()
    })
    .await;
    let read = up_after.ask(json!({})).await;
    assert_eq!(read.status, 200);
    read.never_whole("after its words");
    assert_eq!(read.error()["code"], "generation_failed", "{}", read.raw);
    let said = read.error()["message"].as_str().unwrap();
    assert!(said.contains("is not verified: discard it."), "{said}");
    assert!(read.cut);

    let up_before = up(Script {
        ends: Ends::Fails,
        parts: vec![],
        ..Script::default()
    })
    .await;
    let read = up_before.ask(json!({})).await;
    assert_eq!(read.status, 502, "{}", read.raw);
    let said: Value = serde_json::from_str(&read.raw).unwrap();
    assert_eq!(said["error"]["code"], "generation_failed");
    assert_eq!(read.header("x0ne-proxy-billed"), "none");
}

/// The gateway's refusal of a stream comes back as that of any question: its status, its code,
/// and nothing that invites a client to send it again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_gateways_refusal_of_a_stream_is_handed_back_as_any_other() {
    for status in [415, 429, 503] {
        let up = up(Script {
            refuses: Some(status),
            ..Script::default()
        })
        .await;
        let read = up.ask(json!({})).await;
        assert_eq!(read.status, status, "{}", read.raw);
        let said: Value = serde_json::from_str(&read.raw).unwrap();
        assert_eq!(said["error"]["code"], "busy");
        assert_eq!(read.header("x-should-retry"), "false");
        assert_eq!(read.header("retry-after"), "");
        assert_eq!(up.came(), 1);
    }
}

/// SECURITY: an answer of another kind than the one asked for is refused, and not read as what
/// it says it is. A failure is a gateway that chooses which checks an answer gets.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answer_of_another_kind_than_a_metered_stream_is_refused() {
    for media in [
        ohttp::MEDIA_TYPE_RESPONSE,
        ohttp::MEDIA_TYPE_CHUNKED_RESPONSE,
        "text/event-stream",
    ] {
        let up = up(Script {
            media,
            ..Script::default()
        })
        .await;
        let read = up.ask(json!({})).await;
        assert_eq!(read.status, 502, "{media}: {}", read.raw);
        let said: Value = serde_json::from_str(&read.raw).unwrap();
        assert_eq!(said["error"]["code"], "not_sealed", "{media}");
        assert!(!read.raw.contains("quorum"));
        assert_eq!(up.came(), 1, "{media}: sent again");
    }
}

/// The gateway names the request it answers. A failure is another request's answer read as this
/// one's, up to its receipt.
#[tokio::test]
async fn a_stream_named_for_another_request_is_refused_before_its_first_word() {
    for (what, names) in [
        (
            "another",
            (|_| vec!["0".repeat(64)]) as fn(String) -> Vec<String>,
        ),
        ("none", |_| vec![]),
        ("two", |its| vec![its.clone(), its]),
    ] {
        let up = up(Script {
            names,
            ..Script::default()
        })
        .await;
        let read = up.ask(json!({})).await;
        assert_eq!(read.status, 502, "{what}: {}", read.raw);
        let said: Value = serde_json::from_str(&read.raw).unwrap();
        assert_eq!(said["error"]["code"], "reference_refused", "{what}");
        assert!(!read.raw.contains("quorum"), "{what}: {}", read.raw);
        assert_eq!(up.came(), 1, "{what}: sent again");
    }
}

// ── Who asks for a stream ──────────────────────────────────────────────

/// SECURITY: whether a question leaves as a stream is said by the key verified and the client's
/// own question, and by nothing an answer holds: on a key that does not say it, or without
/// `stream: true`, it leaves whole. So does one that turns thinking on, which no TD streams. A
/// failure is a question sent as a stream to a node that signs no record of one, a client given
/// words unchecked that asked for none, or a question refused that was answered before.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_leaves_whole_unless_the_key_and_the_client_both_say_a_stream() {
    let thinking = |on: bool| json!({ "chat_template_kwargs": { "enable_thinking": on } });
    for (streams, more, live) in [
        (false, json!({}), false),
        (true, json!({ "stream": false }), false),
        (true, json!({ "stream": null }), false),
        (true, thinking(true), false),
        (true, thinking(false), true),
        (true, json!({}), true),
    ] {
        let what = format!("{streams} {more}");
        let up = up_with(Script::default(), streams).await;
        let read = up.ask(more).await;
        let came = up.node.came.lock().unwrap();
        let [(headers, opened)] = &came[..] else {
            panic!("{what}: {came:?}")
        };
        assert_eq!(opened.is_some(), live, "{what}");
        assert_eq!(
            read.status,
            if live { 200 } else { 418 },
            "{what}: {}",
            read.raw
        );
        let sealed_as = if live {
            MEDIA_TYPE_CHUNKED_REQUEST
        } else {
            MEDIA_TYPE_REQUEST
        };
        assert_eq!(headers[header::CONTENT_TYPE], sealed_as, "{what}");
    }
}

// ── How long a stream is waited for ────────────────────────────────────

/// How long an answer took on tokio's clock: `whole` from its question, `paused` from the pause
/// on, the part no busy machine makes longer. Held from below by the first, from above by the
/// second.
struct Took {
    whole: Duration,
    paused: Duration,
}

/// The question asked of `script`, and how long its answer took, on tokio's clock paused once the
/// question is at the node: its waits then pass in no time.
async fn on_a_paused_clock(script: Script) -> (Read, Took) {
    let up = up(script).await;
    let ask = up.call(&json!({}));
    let node = up.node.clone();
    let began = tokio::time::Instant::now();
    let asking = tokio::spawn(async move {
        let r = ask.send().await.unwrap();
        let read = Read {
            status: r.status().as_u16(),
            headers: r.headers().clone(),
            ..Read::default()
        };
        rest_of(r, read).await
    });
    eventually("the question at the node", || {
        !node.came.lock().unwrap().is_empty()
    })
    .await;
    tokio::time::pause();
    let from = tokio::time::Instant::now();
    // A paused clock jumps to its next timer when the runtime parks, sockets ready or not.
    let tick = tokio::spawn(async {
        loop {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
    let read = asking.await.unwrap();
    let took = Took {
        whole: began.elapsed(),
        paused: from.elapsed(),
    };
    tick.abort();
    tokio::time::resume();
    (read, took)
}

/// A stream has its own waits, longer than a whole answer's 330 s: 300 s for its head, 60 s for
/// a silence, 960 s from its head to its end. A failure is a long answer cut by the wait of a
/// whole one, or a client left waiting on a gateway that says nothing.
#[tokio::test]
async fn a_stream_is_waited_for_as_long_as_the_gateway_may_take_and_no_longer() {
    let s = Duration::from_secs;
    let base = Script::default;
    let head = |after| Script {
        head_after: s(after),
        ..base()
    };
    let pace = |pace| Script {
        pace: s(pace),
        ..base()
    };
    for (what, script, status, code, took) in [
        ("a head after 299 s", head(299), 200, None, 299),
        (
            "no head for 300 s",
            head(301),
            502,
            Some("gateway_connection_lost"),
            300,
        ),
        // 17 frames, so 16 waits.
        ("an answer of 944 s", pace(59), 200, None, 944),
        ("a silence of 61 s", pace(61), 200, Some("gateway_read"), 60),
    ] {
        let (read, was) = on_a_paused_clock(script).await;
        assert_eq!(read.status, status, "{what}: {}", read.raw);
        assert!(was.whole >= s(took), "{what}: {:?}", was.whole);
        assert!(was.paused < s(took + 2), "{what}: {:?}", was.paused);
        let Some(code) = code else {
            assert!(read.done && read.text() == TEXT, "{what}: {}", read.raw);
            continue;
        };
        read.never_whole(what);
        let said = if status == 200 {
            read.error().clone()
        } else {
            serde_json::from_str::<Value>(&read.raw).unwrap()["error"].clone()
        };
        assert_eq!(said["code"], code, "{what}: {}", read.raw);
    }
}

/// A node that is never silent for long, and whose answer, honest to its end, goes past 960 s.
#[tokio::test]
async fn a_stream_that_does_not_end_is_cut_at_its_whole_wait() {
    let (read, was) = on_a_paused_clock(Script {
        pace: Duration::from_secs(59),
        chunks: 2 * MIN_CHUNKS,
        ..Script::default()
    })
    .await;
    read.never_whole("past 960 s");
    assert_eq!(read.error()["code"], "gateway_read", "{}", read.raw);
    assert!(
        read.error()["message"].as_str().unwrap().contains("960 s"),
        "{}",
        read.raw
    );
    let s = Duration::from_secs;
    assert!(was.whole >= s(960), "{:?}", was.whole);
    assert!(was.paused < s(962), "{:?}", was.paused);
}

// ── A client that leaves, or does not read ─────────────────────────────

/// A client that leaves lets go of the gateway's answer: a failure is a proxy that reads on for
/// nobody.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_that_leaves_lets_go_of_the_answer() {
    let up = up(Script {
        hold_after: 8,
        // As a TD's, its frames leave one by one: sent at once, all are gone before it learns.
        pace: Duration::from_millis(20),
        ..Script::default()
    })
    .await;
    let (mut r, mut read) = up.begun(json!({})).await;
    while read.text().is_empty() {
        read.take(&r.chunk().await.unwrap().unwrap());
    }
    drop(r);
    // The stand-in learns it at its next frames.
    up.node.go.add_permits(1);
    eventually("the answer let go of", || up.node.left.load(SeqCst)).await;
}

/// A question is in flight until its answer's last byte: nothing else is begun on the gateway
/// meanwhile. A failure is a second connection opened for nothing during each answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn nothing_is_sent_to_keep_the_connection_while_an_answer_comes() {
    let up = up(Script {
        hold_after: 8,
        ..Script::default()
    })
    .await;
    let (r, read) = up.begun(json!({})).await;
    tokio::time::sleep(10 * WARM).await;
    assert_eq!(up.node.pings.load(SeqCst), 0);
    up.node.go.add_permits(1);
    assert!(rest_of(r, read).await.done);
    // Then the connection is kept again.
    eventually("a ping", || up.node.pings.load(SeqCst) > 0).await;
}

/// A client that reads nothing does not hold the gateway's answer back: a failure is a stream
/// the gateway cuts because this client was slow.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_that_reads_nothing_does_not_hold_the_node_back() {
    let up = up(Script::default()).await;
    let (r, read) = up.begun(json!({})).await;
    eventually("the node's whole answer taken", || {
        up.node.whole.load(SeqCst)
    })
    .await;
    assert_eq!(up.node.sent.load(SeqCst), FRAMES);
    let read = rest_of(r, read).await;
    assert!(read.done, "{}", read.raw);
    assert_eq!(read.text(), TEXT);
}
