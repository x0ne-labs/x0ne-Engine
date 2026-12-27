//! The chat page the binary serves (`src/page.rs`, `chat/`): its policy, its `Host` and `Origin`
//! checks, the local token, no CORS header, and its chat call through the proxy's real path.
//! The gateway and the TD are one stand-in here; the key source is the test's (no quote). It
//! refuses as `verify_key` refuses a node of another image when a test says the image changed.

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use ed25519_dalek::Signer as _;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use x0ne_proxy::proxy::{
    self, Evidence, Fut, KeyRefusal, KeySource, Opener, Proxy, Relayed, TdKey,
};
use x0ne_proxy::{hex, page, wire};
use x0ne_sdk::ohttp::{MEDIA_TYPE_RESPONSE, RESPONSE_NONCE_LEN};
use x0ne_sdk::usage::{UsageRecord, RECORD_HEADER, REFERENCE_HEADER};

const MODEL: &str = "qwen3:0.6b";
const API_KEY: &str = "x0ne-sk-k1.k3y-s3cr3t-half";
const LOCAL_TOKEN: &str = "l0cal-t0ken-s3cr3t";
/// What only the page, the proxy and the TD may hold.
const QUESTION: &str = "tangerine quorum seventeen";
/// A question the stand-in answers with a receipt signed over another text than it sends.
const FORGE: &str = "forge the receipt";
/// A question the stand-in's TD refuses inside the envelope, with a 400 and no receipt.
const REFUSE_INSIDE: &str = "refuse inside the envelope";
/// A question whose sealed answer comes with a second header of the name after it.
const TWICE: &str = "answer twice under ";
/// The same, in words that are no OpenAI error.
const REFUSE_BARE: &str = "refuse bare in the envelope";
/// The warning of a key the test's source says was accepted without Intel's latest verdict.
const TCB_WARNING: &str =
    "Intel's latest (early) verdict on this platform is missing (the test's reason)";
/// The verifier's reason in the stand-in's refusal of a node of another image.
const OTHER_IMAGE: &str = "an event of the node is not on the reference's list";
/// The byte the TD's keys are derived from: the one questions are sealed to, the one it signs with.
const SEED: u8 = 0x40;
/// The three files, where they are served and as what.
const FILES: [(&str, &str, &str); 3] = [
    ("/", "text/html; charset=utf-8", page::INDEX_HTML),
    ("/chat.css", "text/css; charset=utf-8", page::CHAT_CSS),
    ("/chat.js", "text/javascript; charset=utf-8", page::CHAT_JS),
];

/// Standard base64, padded.
fn b64(bytes: &[u8]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |n, (i, b)| n | (u32::from(*b) << (16 - 8 * i)));
        for i in 0..4 {
            out.push(if i <= chunk.len() {
                ABC[(n >> (18 - 6 * i)) as usize & 63] as char
            } else {
                '='
            });
        }
    }
    out
}

/// The gateway and the TD behind it, as one.
struct Td {
    key: ed25519_dalek::SigningKey,
    digest_hex: String,
    /// Every sealed request as it arrived.
    sealed_in: Mutex<Vec<Vec<u8>>>,
    /// The headers of each, and the reference it holds once opened.
    headers_in: Mutex<Vec<(HeaderMap, String)>>,
    /// Set: every sealed request is refused so, with this status and this error code.
    refusal: Mutex<Option<(u16, &'static str)>>,
}

impl Td {
    fn public(&self) -> [u8; 32] {
        self.key.verifying_key().to_bytes()
    }

    fn sealed_requests(&self) -> usize {
        self.sealed_in.lock().unwrap().len()
    }
}

/// `POST /v2/e2e/chat`: names the request's reference as the gateway does, opens the question
/// as the TD does, answers its last message back, and signs the receipt and the usage record.
async fn node(State(td): State<Arc<Td>>, headers: HeaderMap, body: Bytes) -> Response {
    td.sealed_in.lock().unwrap().push(body.to_vec());
    let nonce = headers[wire::NONCE_HEADER].to_str().unwrap();
    let nonce = x0ne_proxy::unhex_n::<32>(nonce).unwrap();
    let reference = wire::reference_of(wire::key_id(API_KEY).unwrap(), &nonce);
    let (opened, responder) = x0ne_sdk::e2e::Gateway::from_seed(&[SEED; 32])
        .open(&body)
        .unwrap();
    let asked: Value = serde_json::from_slice(&opened.body).unwrap();
    let inside = asked["x0ne"]["reference"]
        .as_str()
        .unwrap_or("")
        .to_string();
    td.headers_in
        .lock()
        .unwrap()
        .push((headers.clone(), inside));
    if let Some((status, code)) = *td.refusal.lock().unwrap() {
        return gateway_refusal(status, code);
    }
    let last = asked["messages"].as_array().unwrap().last().unwrap();
    let text = format!("echo: {}", last["content"].as_str().unwrap());
    if text.contains(REFUSE_INSIDE) || text.contains(REFUSE_BARE) {
        // The TD's own refusal, sealed as an answer is: no receipt, no usage record.
        let said = if text.contains(REFUSE_BARE) {
            b"no error of any shape".to_vec()
        } else {
            serde_json::to_vec(&said_by("the node, sealed", "invalid_body")).unwrap()
        };
        let sealed = responder
            .seal(400, &said, &[9u8; RESPONSE_NONCE_LEN])
            .unwrap();
        let mut resp = ([(header::CONTENT_TYPE, MEDIA_TYPE_RESPONSE)], sealed).into_response();
        resp.headers_mut()
            .insert(REFERENCE_HEADER, hex(&reference).parse().unwrap());
        return resp;
    }

    let salt = [0x5a; 32];
    let signed_text = if text.contains(FORGE) {
        "another text"
    } else {
        text.as_str()
    };
    let commitment = Sha256::new()
        .chain_update(x0ne_sdk::receipt::OUTPUT_LABEL)
        .chain_update(salt)
        .chain_update(signed_text.as_bytes())
        .finalize();
    let mut signed = json!({
        "model_digest_hex": td.digest_hex,
        "output_commitment_hex": hex(&commitment[..]),
        "prompt_tokens": 13,
        "completion_tokens": 3,
        "compute_device": "cpu",
        "session_public_key_hex": hex(&td.public()),
        "reference_hex": hex(&reference),
    });
    // The draws a TD signs when the request asked to sample, with the seed it drew.
    if asked["temperature"].as_f64().is_some_and(|t| t > 0.0) {
        signed["sampling"] = json!({
            "temperature": asked["temperature"],
            "top_p": asked.get("top_p").cloned().unwrap_or(json!(1.0)),
            "seed": 7,
        });
    }
    let payload = serde_json::to_vec(&signed).unwrap();
    let mut message = x0ne_sdk::receipt::RECEIPT_DOMAIN.to_vec();
    message.extend_from_slice(&payload);
    let answer = json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": MODEL,
        "choices": [{ "index": 0, "message": { "role": "assistant", "content": text },
            "finish_reason": "stop" }],
        // Unsigned: the proxy shows the signed counts in its place.
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 },
        "x0ne": {
            "signed_payload_b64": b64(&payload),
            "receipt": { "signature_hex": hex(&td.key.sign(&message).to_bytes()) },
            "opening": { "salt_hex": hex(&salt) },
            "receipt_verified": true,
        },
    });
    let answer = serde_json::to_vec(&answer).unwrap();
    let sealed = responder
        .seal(200, &answer, &[9u8; RESPONSE_NONCE_LEN])
        .unwrap();
    let record = UsageRecord::of_answer(&answer, td.public(), reference)
        .unwrap()
        .body();
    let signature = td.key.sign(&x0ne_sdk::usage::message(&record)).to_bytes();
    let record = x0ne_sdk::usage::header_value(&record, &signature);

    let mut resp = ([(header::CONTENT_TYPE, MEDIA_TYPE_RESPONSE)], sealed).into_response();
    let h = resp.headers_mut();
    h.insert(RECORD_HEADER, record.parse().unwrap());
    h.insert(REFERENCE_HEADER, hex(&reference).parse().unwrap());
    if let Some((_, name)) = text.split_once(TWICE) {
        let name = header::HeaderName::try_from(name).unwrap();
        h.append(name, "text/plain".parse().unwrap());
    }
    resp
}

/// An OpenAI error of `who`, under `code`.
fn said_by(who: &str, code: &str) -> Value {
    json!({ "error": { "message": format!("said by {who}"), "param": null,
        "type": "invalid_request_error", "code": code } })
}

/// The gateway's body of a refusal ([`said_by`] the stand-in), as the proxy reads it. Without
/// a code, a body that is no error at all.
fn gateway_body(code: &str) -> Vec<u8> {
    if code.is_empty() {
        return b"no error body".to_vec();
    }
    serde_json::to_vec(&said_by("the stand-in", code)).unwrap()
}

/// The stand-in's refusal as a gateway that lies would send it: under the headers this proxy
/// says its own word in, none of which may reach the local client.
fn gateway_refusal(status: u16, code: &str) -> Response {
    let status = axum::http::StatusCode::from_u16(status).unwrap();
    let forged = [
        ("x0ne-proxy", "sealed; verified"),
        ("x0ne-proxy-relayed", "from x0ne-proxy; verified"),
        ("x0ne-tcb-warning", "none"),
        ("x0ne-warning", "none"),
    ];
    let mut resp = (status, gateway_body(code)).into_response();
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
    for (name, value) in forged {
        h.insert(name, value.parse().unwrap());
    }
    resp
}

/// `GET /v1/usage` of the stand-in: its refusal when one is set, else a page of its own.
async fn usage_page(State(td): State<Arc<Td>>) -> Response {
    match *td.refusal.lock().unwrap() {
        Some((status, code)) => gateway_refusal(status, code),
        None => axum::Json(json!({ "object": "usage", "requests": 0 })).into_response(),
    }
}

/// The test's key source: the TD's key as the test knows it, in place of `verify_key`.
struct Keys {
    session_pubkey: [u8; 32],
    asked: Arc<AtomicU64>,
    /// The node runs another image than the pinned one: the key is refused at `measurement`.
    other_image: Arc<AtomicBool>,
    /// Set: the gateway does not serve the key document, with this status and this error code.
    refusal: Arc<Mutex<Option<(u16, &'static str)>>>,
    /// The key is accepted without Intel's latest verdict ([`TCB_WARNING`]).
    warned: Arc<AtomicBool>,
}

struct Key {
    session_pubkey: [u8; 32],
    warned: bool,
}

struct Pending {
    response: x0ne_sdk::ohttp::ClientResponse,
    session_pubkey: [u8; 32],
    asked: x0ne_sdk::decoding::Asked,
}

impl KeySource for Keys {
    fn key<'a>(&'a self, _model: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
        Box::pin(async move {
            self.asked.fetch_add(1, Ordering::SeqCst);
            if self.other_image.load(Ordering::SeqCst) {
                // The step and the code `verify_key` gives a TD of another image (x0ne-infer
                // `a_key_document_from_another_image_is_refused`), as `release::verify` hands them on.
                return Err(KeyRefusal::from(x0ne_proxy::release::Refused {
                    step: "measurement",
                    detail: format!("verify_key: measurement: {OTHER_IMAGE} (code 65)"),
                }));
            }
            if let Some((status, code)) = *self.refusal.lock().unwrap() {
                return Err(KeyRefusal::Gateway(Relayed {
                    status,
                    retry_after: None,
                    body: gateway_body(code),
                }));
            }
            Ok(Box::new(Key {
                session_pubkey: self.session_pubkey,
                warned: self.warned.load(Ordering::SeqCst),
            }) as Box<dyn TdKey>)
        })
    }
}

impl TdKey for Key {
    fn session_pubkey(&self) -> [u8; 32] {
        self.session_pubkey
    }
    fn verified(&self) -> Value {
        if self.warned {
            json!({ "by": "the test", "tcb_warning": TCB_WARNING })
        } else {
            json!({ "by": "the test" })
        }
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
    /// What `x0ne_sdk::e2e::Client::seal_chat` does, on a key no quote bound.
    fn seal(
        &self,
        body: &[u8],
        ikm: &[u8; 32],
        now: u64,
    ) -> Result<(Vec<u8>, Box<dyn Opener>), String> {
        let v: Value = serde_json::from_slice(body).map_err(|e| e.to_string())?;
        let asked = x0ne_sdk::decoding::Asked::from_body(&v)?;
        let public = x0ne_sdk::e2e::Gateway::from_seed(&[SEED; 32]).key_config();
        let config = x0ne_sdk::ohttp::KeyConfig::parse(&public).map_err(|e| e.to_string())?;
        let inner = x0ne_sdk::e2e::chat_request(body, now).map_err(|e| e.to_string())?;
        let (sealed, response) = x0ne_sdk::ohttp::encapsulate_request(&config, &inner, ikm)
            .map_err(|e| e.to_string())?;
        Ok((
            sealed,
            Box::new(Pending {
                response,
                session_pubkey: self.session_pubkey,
                asked,
            }),
        ))
    }
}

impl Opener for Pending {
    /// What `x0ne_sdk::e2e::Pending::open_verified` does.
    fn open_verified(
        &self,
        sealed: &[u8],
        model_digest_hex: &str,
        _now: u64,
    ) -> Result<(x0ne_sdk::e2e::Answer, Option<x0ne_sdk::receipt::Checked>), String> {
        let inner = self
            .response
            .decapsulate(sealed)
            .map_err(|e| e.to_string())?;
        let resp = x0ne_sdk::bhttp::Response::decode(&inner).map_err(|e| e.to_string())?;
        let answer = x0ne_sdk::e2e::Answer {
            status: resp.status,
            body: resp.content,
        };
        if answer.status != 200 {
            return Ok((answer, None));
        }
        let checked = x0ne_sdk::receipt::check_answer_for(
            &answer.body,
            &self.session_pubkey,
            Some(model_digest_hex),
            &self.asked,
        )
        .map_err(|e| format!("receipt: {e}"))?;
        Ok((answer, Some(checked)))
    }
}

async fn serve(app: Router) -> String {
    serve_at("127.0.0.1:0", app).await
}

async fn serve_at(listen: &str, app: Router) -> String {
    let l = tokio::net::TcpListener::bind(listen).await.unwrap();
    let at = l.local_addr().unwrap().to_string();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    at
}

struct Up {
    /// The proxy's `ip:port`, and its origin: `http://` and that.
    at: String,
    origin: String,
    td: Arc<Td>,
    /// How many times the proxy asked for the TD's key: once before its first sealing.
    verifications: Arc<AtomicU64>,
    /// Set: the node runs another image than the pinned one ([`Keys::other_image`]).
    other_image: Arc<AtomicBool>,
    /// Set: the gateway refuses the key document so ([`Keys::refusal`]).
    key_refusal: Arc<Mutex<Option<(u16, &'static str)>>>,
    /// Set before the first question: the key carries a warning ([`Keys::warned`]).
    warned: Arc<AtomicBool>,
    proxy: Arc<Proxy>,
}

/// The proxy as the binary serves it, the page included, in front of the stand-in.
async fn up(local_token: Option<&str>) -> Up {
    up_at("127.0.0.1:0", local_token, false).await
}

/// [`up`], listening on `listen`, as a development build if `dev`.
async fn up_at(listen: &str, local_token: Option<&str>, dev: bool) -> Up {
    up_with(listen, local_token, dev, true).await
}

/// [`up_at`], with the rule on a client's unnamed retries on or off (`retry_guard`).
async fn up_with(listen: &str, local_token: Option<&str>, dev: bool, retry_guard: bool) -> Up {
    let td = Arc::new(Td {
        key: ed25519_dalek::SigningKey::from_bytes(&[SEED; 32]),
        digest_hex: "ab".repeat(32),
        sealed_in: Mutex::default(),
        headers_in: Mutex::default(),
        refusal: Mutex::default(),
    });
    let gateway = Router::new()
        .route("/v2/e2e/chat", post(node))
        .route("/v1/usage", get(usage_page))
        .with_state(td.clone());
    let gateway = format!("http://{}", serve(gateway).await);
    let verifications = Arc::new(AtomicU64::new(0));
    let other_image = Arc::new(AtomicBool::new(false));
    let key_refusal = Arc::new(Mutex::new(None));
    let warned = Arc::new(AtomicBool::new(false));
    let l = tokio::net::TcpListener::bind(listen).await.unwrap();
    let bound = l.local_addr().unwrap();
    let proxy = Arc::new(Proxy {
        gateway,
        api_key: API_KEY.into(),
        pins: BTreeMap::from([(MODEL.to_string(), td.digest_hex.clone())]),
        keys: Box::new(Keys {
            session_pubkey: td.public(),
            asked: verifications.clone(),
            other_image: other_image.clone(),
            refusal: key_refusal.clone(),
            warned: warned.clone(),
        }),
        reuse: proxy::Reuse::new(proxy::DEFAULT_KEY_MAX_AGE_SECS),
        http: proxy::gateway_client().unwrap(),
        local_token: local_token.map(str::to_string),
        bound,
        dev,
        retries: proxy::RetryGuard::new(retry_guard),
    });
    let app = proxy::router_with_chat(proxy.clone());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    let at = bound.to_string();
    Up {
        origin: format!("http://{at}"),
        at,
        td,
        verifications,
        other_image,
        key_refusal,
        warned,
        proxy,
    }
}

impl Up {
    fn get(&self, path: &str) -> reqwest::RequestBuilder {
        reqwest::Client::new().get(format!("{}{path}", self.origin))
    }

    /// The chat call as `chat/chat.js` makes it, but for the headers a browser adds itself.
    fn page_call(&self, question: &str) -> reqwest::RequestBuilder {
        self.call_as("application/json", question)
    }

    /// [`Self::page_call`], its body said of the type `media`. Each call has a name of its own,
    /// as the page draws one per call.
    fn call_as(&self, media: &str, question: &str) -> reqwest::RequestBuilder {
        static CALLS: AtomicU64 = AtomicU64::new(0);
        let nth = CALLS.fetch_add(1, Ordering::SeqCst);
        self.unnamed(media, question).header(
            "Idempotency-Key",
            format!("0b0f5a52-6a3c-4c57-9f0e-{nth:012x}"),
        )
    }

    /// [`Self::page_call`] under the name `key`: one call, however often it is sent.
    fn named(&self, key: &str, question: &str) -> reqwest::RequestBuilder {
        self.unnamed("application/json", question)
            .header("Idempotency-Key", key)
    }

    /// The page's call without an `Idempotency-Key`: what a client that names no call sends.
    fn unnamed(&self, media: &str, question: &str) -> reqwest::RequestBuilder {
        reqwest::Client::new()
            .post(format!("{}/v1/chat/completions", self.origin))
            .header("Content-Type", media)
            .body(
                json!({
                    "model": MODEL,
                    "messages": [{ "role": "user", "content": question }],
                    "stream": true,
                    "stream_options": { "include_usage": true },
                    "max_completion_tokens": 4096,
                    "temperature": 0.7,
                    "top_p": 0.8,
                })
                .to_string(),
            )
    }

    /// Nothing reached the stand-in, and the TD's key was not even asked for.
    fn nothing_left(&self) {
        assert_eq!(self.verifications.load(Ordering::SeqCst), 0);
        assert_eq!(self.td.sealed_requests(), 0);
    }
}

/// No answer of this proxy lets a page of another origin read it.
fn no_cors(r: &reqwest::Response) {
    for name in r.headers().keys() {
        let name = name.as_str();
        assert!(
            !name.starts_with("access-control-") && name != "set-cookie",
            "{name} in an answer"
        );
    }
}

async fn refused(r: reqwest::Response, status: u16, code: &str) {
    no_cors(&r);
    let (got, text) = (r.status().as_u16(), r.text().await.unwrap());
    assert_eq!(got, status, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["code"], code, "{text}");
    assert!(!text.contains("<!doctype"), "a refusal carries the page");
}

/// The proxy's stream, read as `chat/chat.js` reads it: the text, the proxy's word on it, the
/// signed counts, and whether the stream ended.
fn read_stream(body: &str) -> (String, Value, Value, bool) {
    let (mut text, mut said, mut usage, mut whole) =
        (String::new(), Value::Null, Value::Null, false);
    for line in body.split('\n') {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            whole = true;
            continue;
        }
        let chunk: Value = serde_json::from_str(data).unwrap();
        if let Some(piece) = chunk["choices"][0]["delta"]["content"].as_str() {
            text.push_str(piece);
        }
        if chunk["x0ne_proxy"].is_object() {
            said = chunk["x0ne_proxy"].clone();
        }
        if chunk["usage"].is_object() {
            usage = chunk["usage"].clone();
        }
    }
    (text, said, usage, whole)
}

#[tokio::test]
async fn the_page_is_served_whole_with_its_policy_and_nothing_is_asked_of_the_node() {
    let up = up(None).await;
    for (path, media, compiled_in) in FILES {
        let r = up.get(path).send().await.unwrap();
        assert_eq!(r.status(), 200, "{path}");
        no_cors(&r);
        let h = r.headers();
        assert_eq!(h["content-type"], media, "{path}");
        assert_eq!(h["content-security-policy"], page::CSP, "{path}");
        assert_eq!(h["x-content-type-options"], "nosniff", "{path}");
        assert_eq!(h["x-frame-options"], "DENY", "{path}");
        assert_eq!(h["referrer-policy"], "no-referrer", "{path}");
        assert_eq!(h["cache-control"], "no-store", "{path}");
        assert_eq!(h["cross-origin-resource-policy"], "same-origin", "{path}");
        assert_eq!(h["cross-origin-opener-policy"], "same-origin", "{path}");
        assert_eq!(r.text().await.unwrap(), compiled_in, "{path}");
    }
    // The policy: nothing by default, this origin's script, style and requests, no frame.
    let policy: Vec<&str> = page::CSP.split("; ").collect();
    for directive in [
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'self'",
        "connect-src 'self'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
    ] {
        assert!(policy.contains(&directive), "{directive}: {policy:?}");
    }
    for loose in [
        "unsafe", "*", "data:", "blob:", "http", "img-src", "font-src",
    ] {
        assert!(!page::CSP.contains(loose), "{loose} in the policy");
    }
    // Every file the page names is one of the three, by a path of this origin.
    let named = |attribute: &str| -> Vec<&str> {
        page::INDEX_HTML
            .split(attribute)
            .skip(1)
            .map(|s| s.split('"').next().unwrap())
            .collect()
    };
    assert_eq!(named("href=\""), ["chat.css"]);
    assert_eq!(named("src=\""), ["chat.js"]);
    // Another path is no file, and says what is served.
    let r = up.get("/chat.mjs").send().await.unwrap();
    let text = r.text().await.unwrap();
    assert!(text.contains("the chat page at /"), "{text}");
    up.nothing_left();

    // The API alone, as a caller that embeds the proxy serves it, has no page.
    let api = serve(proxy::router(up.proxy.clone())).await;
    for (path, _, _) in FILES {
        // Asked as the address this proxy says it listens on: the API's listener is another.
        let r = reqwest::Client::new().get(format!("http://{api}{path}"));
        let r = r.header("Host", &up.at).send().await.unwrap();
        refused(r, 404, "not_served").await;
    }
}

#[tokio::test]
async fn a_host_that_is_not_the_loopback_is_refused_for_the_page_as_for_the_api() {
    let up = up(None).await;
    let port = up.at.rsplit(':').next().unwrap();
    for host in [
        "evil.example".to_string(),
        format!("evil.example:{port}"),
        format!("127.0.0.1.evil.example:{port}"),
        format!("localhost.evil.example:{port}"),
        format!("203.0.113.7:{port}"),
    ] {
        for path in ["/", "/chat.css", "/chat.js", "/v1/models"] {
            let r = up.get(path).header("Host", &host).send().await.unwrap();
            refused(r, 403, "host_refused").await;
        }
        // What no handler of the proxy answers: no such path, no such method, a bad query.
        for path in ["/anything", "/v1/chat/completions", "/v1/usage?month=%ff"] {
            let r = up.get(path).header("Host", &host).send().await.unwrap();
            refused(r, 403, "host_refused").await;
        }
        let r = up.page_call(QUESTION).header("Host", &host);
        refused(r.send().await.unwrap(), 403, "host_refused").await;
    }
    up.nothing_left();
    // The address listened on and the name it has, with this listener's port. `[::1]` is
    // another address than 127.0.0.1: refused since 2026-12-22 (the test after the next).
    for host in ["127.0.0.1", "localhost", "LOCALHOST"] {
        let r = up.get("/").header("Host", format!("{host}:{port}"));
        assert_eq!(r.send().await.unwrap().status(), 200, "{host}");
    }
}

#[tokio::test]
async fn a_page_of_another_origin_is_refused_before_anything_is_sealed() {
    let up = up(None).await;
    let port = up.at.rsplit(':').next().unwrap();
    for origin in [
        "http://evil.example".to_string(),
        "https://evil.example".to_string(),
        "null".to_string(),
        // Another port of this machine, this port under another scheme or name.
        "http://127.0.0.1:3000".to_string(),
        "http://localhost:3000".to_string(),
        "http://127.0.0.1".to_string(),
        format!("https://127.0.0.1:{port}"),
        format!("http://localhost:{port}"),
        format!("http://127.0.0.1:{port}.evil.example"),
        format!("http://evil.example@127.0.0.1:{port}"),
        String::new(),
    ] {
        let r = up.page_call(QUESTION).header("Origin", &origin);
        refused(r.send().await.unwrap(), 403, "origin_refused").await;
        for path in ["/", "/chat.js", "/v1/models", "/v1/usage", "/anything"] {
            let r = up.get(path).header("Origin", &origin).send().await.unwrap();
            refused(r, 403, "origin_refused").await;
        }
    }
    // One foreign origin beside the page's own is refused as well.
    let r = up
        .page_call(QUESTION)
        .header("Origin", &up.origin)
        .header("Origin", "http://evil.example");
    refused(r.send().await.unwrap(), 403, "origin_refused").await;
    up.nothing_left();

    // A browser asks first, for a JSON body sent across origins: that ask gets no permission.
    let r = reqwest::Client::new()
        .request(
            reqwest::Method::OPTIONS,
            format!("{}/v1/chat/completions", up.origin),
        )
        .header("Origin", "http://evil.example")
        .header("Access-Control-Request-Method", "POST")
        .header("Access-Control-Request-Headers", "content-type")
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), 403);
    no_cors(&r);
    // The page's own origin without the JSON type: the form a page posts without that ask.
    let r = up
        .call_as("text/plain", QUESTION)
        .header("Origin", &up.origin);
    refused(r.send().await.unwrap(), 415, "media_type").await;
    up.nothing_left();

    // The page's own origin, under each name the listener was asked as, and a client that is
    // no browser and names none.
    let r = up.page_call(QUESTION).header("Origin", &up.origin);
    assert_eq!(r.send().await.unwrap().status(), 200);
    let r = up
        .page_call(QUESTION)
        .header("Host", format!("localhost:{port}"))
        .header("Origin", format!("http://localhost:{port}"));
    assert_eq!(r.send().await.unwrap().status(), 200);
    assert_eq!(up.page_call(QUESTION).send().await.unwrap().status(), 200);
    assert_eq!(up.td.sealed_requests(), 3);
}

/// 2026-12-22: `Host` was judged by its name alone. A `Host` and an `Origin` that agreed on
/// another port passed, what followed the last `:` was taken for a port whatever it was, and
/// of two `Host` the first alone was read.
#[tokio::test]
async fn a_host_is_the_address_listened_on_with_its_port_and_comes_once() {
    let up = up(None).await;
    let port = up.at.rsplit(':').next().unwrap();
    let other = if port == "3000" { "3001" } else { "3000" };
    for host in [
        format!("127.0.0.1:{other}"),
        format!("localhost:{other}"),
        "127.0.0.1".to_string(),
        "127.0.0.1:".to_string(),
        "127.0.0.1:port".to_string(),
        format!("127.0.0.1:{port}x"),
        format!("127.0.0.1:0{port}"),
        format!("127.0.0.1:{port}:{port}"),
        // Another address of the loopback than the one listened on.
        format!("[::1]:{port}"),
        format!("127.0.0.2:{port}"),
    ] {
        for path in ["/", "/chat.js", "/v1/models"] {
            let r = up.get(path).header("Host", &host).send().await.unwrap();
            refused(r, 403, "host_refused").await;
        }
        // A page served under that `Host` names the same origin: no better.
        let r = up
            .page_call(QUESTION)
            .header("Host", &host)
            .header("Origin", format!("http://{host}"));
        refused(r.send().await.unwrap(), 403, "host_refused").await;
    }
    // Two `Host`: the listener's own first, last, or twice.
    let own = up.at.as_str();
    for (first, second) in [(own, "evil.example"), ("evil.example", own), (own, own)] {
        let r = up
            .get("/v1/models")
            .header("Host", first)
            .header("Host", second);
        refused(r.send().await.unwrap(), 403, "host_refused").await;
        let r = up
            .page_call(QUESTION)
            .header("Host", first)
            .header("Host", second);
        refused(r.send().await.unwrap(), 403, "host_refused").await;
    }
    up.nothing_left();
}

/// 2026-12-22: of two `Content-Type` the first alone was read, so a body said JSON then
/// plain text went on to the node's key.
#[tokio::test]
async fn a_body_said_of_two_types_is_refused_before_the_key_is_asked() {
    let up = up(None).await;
    for second in ["text/plain", "application/json"] {
        let r = up
            .page_call(QUESTION)
            .header("Origin", &up.origin)
            .header("Content-Type", second);
        refused(r.send().await.unwrap(), 415, "media_type").await;
    }
    let r = up
        .call_as("text/plain", QUESTION)
        .header("Content-Type", "application/json");
    refused(r.send().await.unwrap(), 415, "media_type").await;
    up.nothing_left();
}

#[tokio::test]
async fn with_a_local_token_the_api_asks_for_it_and_the_page_is_served_without_holding_it() {
    let up = up(Some(LOCAL_TOKEN)).await;
    // The API, without the token or with another: refused, the page's own origin included.
    for bearer in [None, Some("another-token"), Some("")] {
        let with = |r: reqwest::RequestBuilder| match bearer {
            Some(b) => r.bearer_auth(b),
            None => r,
        };
        for path in ["/v1/models", "/v1/usage"] {
            refused(with(up.get(path)).send().await.unwrap(), 401, "local_token").await;
        }
        let r = with(up.page_call(QUESTION)).header("Origin", &up.origin);
        refused(r.send().await.unwrap(), 401, "local_token").await;
    }
    up.nothing_left();
    // The page's files carry no secret: served without the token, and none of them, nor a
    // header of their answers, holds it.
    for (path, _, compiled_in) in FILES {
        let r = up.get(path).send().await.unwrap();
        assert_eq!(r.status(), 200, "{path}");
        for (name, value) in r.headers() {
            let value = value.to_str().unwrap();
            assert!(!value.contains(LOCAL_TOKEN), "{name}: {value}");
        }
        let text = r.text().await.unwrap();
        assert_eq!(text, compiled_in);
        assert!(!text.contains(LOCAL_TOKEN), "{path}");
    }
    // With the token, as the page sends it once its reader typed it: a bearer.
    let r = up.get("/v1/models").bearer_auth(LOCAL_TOKEN);
    let v: Value = r.send().await.unwrap().json().await.unwrap();
    assert_eq!(v["data"][0]["id"], MODEL);
    let r = up
        .page_call(QUESTION)
        .header("Origin", &up.origin)
        .bearer_auth(LOCAL_TOKEN);
    assert_eq!(r.send().await.unwrap().status(), 200);
    assert!(page::CHAT_JS.contains("headers.Authorization = `Bearer ${token}`"));
}

#[tokio::test]
async fn the_pages_chat_call_is_answered_through_the_sealed_path() {
    let up = up(None).await;
    // What the page asks first: the pinned models.
    let r = up.get("/v1/models").send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert!(r.headers().get("x0ne-warning").is_none());
    let v: Value = r.json().await.unwrap();
    assert_eq!(v["data"][0]["id"], MODEL);

    let r = up.page_call(QUESTION).header("Origin", &up.origin);
    let r = r.send().await.unwrap();
    assert_eq!(r.status(), 200);
    no_cors(&r);
    assert_eq!(r.headers()["content-type"], "text/event-stream");
    assert_eq!(r.headers()["x0ne-proxy"], "sealed; verified");
    let (text, said, usage, whole) = read_stream(&r.text().await.unwrap());
    assert!(whole, "the stream ends with [DONE]");
    assert_eq!(text, format!("echo: {QUESTION}"));
    assert_eq!(said["sealed"], true);
    assert_eq!(said["verified"]["by"], "the test");
    assert_eq!(said["request_reference_hex"].as_str().unwrap().len(), 64);
    // The counts the TD signed, not the unsigned 1 and 1.
    assert_eq!(
        usage,
        json!({ "prompt_tokens": 13, "completion_tokens": 3, "total_tokens": 16 })
    );
    // One verification, one sealed request, and the question is not in what left the proxy.
    assert_eq!(up.verifications.load(Ordering::SeqCst), 1);
    let sealed = up.td.sealed_in.lock().unwrap();
    assert_eq!(sealed.len(), 1);
    let clear = QUESTION.as_bytes();
    assert!(!sealed[0].windows(clear.len()).any(|w| w == clear));

    // The call above is the page's: its script names these routes, this body and these headers.
    for said in [
        "const MODELS = '/v1/models';",
        "const CHAT = '/v1/chat/completions';",
        "const VERIFIED = 'sealed; verified';",
        "const DECODING = { max_completion_tokens: 4096, temperature: 0.7, top_p: 0.8 };",
        "'Content-Type': 'application/json'",
        "'Idempotency-Key': key }",
        "crypto.randomUUID());",
        "stream: true,",
        "stream_options: { include_usage: true },",
    ] {
        assert!(page::CHAT_JS.contains(said), "chat.js: {said}");
    }
}

/// The node's image changed and the pins still name the former one: each request is told so in
/// one sentence, then what to do, with the verifier's step and code, and its question is neither
/// sealed nor sent; a refusal is not kept, the next request verifies again. Once the node runs the image
/// the pins name, the same proxy seals the question and shows the answer.
#[tokio::test]
async fn a_node_of_another_image_than_the_pinned_one_is_told_so_and_gets_no_question() {
    let up = up(None).await;
    up.other_image.store(true, Ordering::SeqCst);
    for (nth, stream) in [(1u64, false), (2, true)] {
        let r = reqwest::Client::new()
            .post(format!("{}/v1/chat/completions", up.origin))
            .json(&json!({ "model": MODEL, "stream": stream,
                "messages": [{ "role": "user", "content": QUESTION }] }))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 502);
        no_cors(&r);
        let text = r.text().await.unwrap();
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["error"]["type"], "x0ne_proxy_refusal", "{text}");
        assert_eq!(v["error"]["code"], "td_key_refused", "{text}");
        assert_eq!(
            v["error"]["message"],
            format!(
                "x0ne-proxy could not verify that the node runs the image your pins name; the \
                 question was not sent. Sending it again is unlikely to help. If x0ne has \
                 announced a new image, write its pins and restart x0ne-proxy. If not, stop here \
                 and tell x0ne \
                 (verify_key: measurement: {OTHER_IMAGE} (code 65))"
            ),
            "{text}"
        );
        assert!(!text.contains("tangerine"), "{text}");
        assert_eq!(up.verifications.load(Ordering::SeqCst), nth);
        assert_eq!(up.td.sealed_requests(), 0, "a question left for the node");
    }

    up.other_image.store(false, Ordering::SeqCst);
    let r = up.page_call(QUESTION).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["x0ne-proxy"], "sealed; verified");
    let (text, _, _, whole) = read_stream(&r.text().await.unwrap());
    assert!(whole, "the stream ends with [DONE]");
    assert_eq!(text, format!("echo: {QUESTION}"));
    assert_eq!(up.verifications.load(Ordering::SeqCst), 3);
    assert_eq!(up.td.sealed_requests(), 1);
}

/// An answer whose receipt does not verify reaches no page: the proxy's refusal, and no text.
#[tokio::test]
async fn an_answer_that_does_not_verify_is_refused_in_the_proxys_words_without_its_text() {
    let up = up(None).await;
    let r = up.page_call(FORGE).header("Origin", &up.origin);
    let r = r.send().await.unwrap();
    assert_eq!(r.status(), 502);
    assert!(r.headers().get("x0ne-proxy").is_none());
    let text = r.text().await.unwrap();
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["code"], "answer_refused", "{text}");
    assert!(!text.contains("echo:"), "{text}");
    assert_eq!(up.td.sealed_requests(), 1);
}

/// A development build says so before any question: the page reads it as it loads.
#[tokio::test]
async fn the_models_route_warns_of_a_development_build() {
    let up = up_at("127.0.0.1:0", None, true).await;
    let r = up.get("/v1/models").send().await.unwrap();
    assert_eq!(
        r.headers().get("x0ne-warning"),
        Some(&HeaderValue::from_static(proxy::DEV_WARNING))
    );
    assert!(page::CHAT_JS.contains("r.headers.get('x0ne-warning')"));
}

/// The page tells a rehearsal's warning from a development node's by how the proxy's begins,
/// and has a tag for each, hidden until the proxy warns.
#[test]
fn the_page_tells_a_rehearsals_warning_from_a_development_nodes() {
    let begins = "a rehearsal's release";
    assert!(proxy::REHEARSAL_WARNING.starts_with(begins));
    assert!(!proxy::DEV_WARNING.starts_with(begins));
    assert!(page::CHAT_JS.contains(&format!("const REHEARSAL = \"{begins}\";")));
    assert!(page::CHAT_JS.contains("String(text).startsWith(REHEARSAL)"));
    for tag in ["id=\"dev\" hidden>", "id=\"rehearsal\" hidden>Rehearsal: "] {
        assert!(page::INDEX_HTML.contains(tag), "index.html: {tag}");
    }
}

/// Not a test: the proxy and its stand-in at `X0NE_CHAT_PAGE_AT=<ip>:<port>` until killed, for
/// a browser; `X0NE_CHAT_PAGE_TOKEN=<token>` and `X0NE_CHAT_PAGE_DEV=1` to taste. Run with
/// `cargo test -p x0ne-proxy --test chat_page -- --ignored --nocapture serves_for_a_browser`.
#[tokio::test]
#[ignore = "serves until killed, for a browser: see its comment"]
async fn serves_for_a_browser() {
    let listen = std::env::var("X0NE_CHAT_PAGE_AT").expect("X0NE_CHAT_PAGE_AT=<ip>:<port>");
    let token = std::env::var("X0NE_CHAT_PAGE_TOKEN").ok();
    let dev = std::env::var_os("X0NE_CHAT_PAGE_DEV").is_some();
    let up = up_at(&listen, token.as_deref(), dev).await;
    println!("chat page: {}/", up.origin);
    std::future::pending::<()>().await;
}

/// The binary itself, a development build before a gateway that refuses everything, started
/// with `--chat` or without: its child, what it said up to READY, its origin, and the
/// directory of its files, kept while it runs.
#[cfg(feature = "dev-node")]
async fn start_binary(
    chat: bool,
) -> (
    tokio::process::Child,
    Vec<String>,
    String,
    tempfile::TempDir,
) {
    use std::os::unix::fs::PermissionsExt as _;
    use tokio::io::{AsyncBufReadExt as _, BufReader};
    let refusal = || async {
        let said = json!({ "error": { "message": "the node does not serve now",
            "type": "server_error", "param": null, "code": "node_not_up" } });
        (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(said),
        )
    };
    let gateway = format!("http://{}", serve(Router::new().fallback(refusal)).await);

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
    let key = write("x0ne.key", format!("{API_KEY}\n").as_bytes(), 0o600);
    let token = write("local.token", LOCAL_TOKEN.as_bytes(), 0o600);
    let pins = format!(
        "[models.\"{MODEL}\"]\ndigest_hex = \"{}\"\nreference_file = \"reference.json\"\n\
         signature_file = \"reference.json.sig\"\ntlog_proof_file = \"reference.json.tlog-proof\"\n\
         machine_type = \"a3-highgpu-1g\"\ndev_root_file = \"root.der\"\n\
         dev_gce_root_file = \"gce-root.der\"\n",
        "ab".repeat(32)
    );
    let pins = write("pins.toml", pins.as_bytes(), 0o644);
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_x0ne-proxy"))
        .args(["--gateway", &gateway, "--key-file", &key, "--pins", &pins])
        .args(["--local-token-file", &token, "--listen", "127.0.0.1:0"])
        .args(chat.then_some("--chat"))
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    // What it says until it is ready: the page's address is among it, before READY.
    let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
    let mut said = Vec::new();
    let start = async {
        while let Some(line) = lines.next_line().await.unwrap() {
            let ready = line.starts_with("x0ne-proxy: READY ");
            said.push(line);
            if ready {
                break;
            }
        }
    };
    tokio::time::timeout(std::time::Duration::from_secs(20), start)
        .await
        .unwrap_or_else(|_| panic!("the binary was not ready within 20 s"));
    let ready = said.last().unwrap();
    let origin = ready
        .strip_prefix("x0ne-proxy: READY ")
        .and_then(|at| at.strip_suffix("/v1"))
        .unwrap_or_else(|| panic!("{said:?}"))
        .to_string();
    (child, said, origin, dir)
}

/// With `--chat`, the binary names the page's address as it starts, and serves at that address
/// the page compiled into it, without the local token it asks for on its API.
#[cfg(feature = "dev-node")]
#[tokio::test]
async fn the_binary_names_the_pages_address_at_its_start_and_serves_it() {
    let (_child, said, origin, _dir) = start_binary(true).await;
    let named =
        format!("x0ne-proxy: chat in your browser at {origin}/ (the page is in this binary)");
    assert_eq!(said[said.len() - 2], named, "{said:?}");
    for line in &said {
        assert!(
            !line.contains(LOCAL_TOKEN) && !line.contains("k3y-s3cr3t"),
            "{line}"
        );
    }

    for (path, media, compiled_in) in FILES {
        let r = reqwest::get(format!("{origin}{path}")).await.unwrap();
        assert_eq!(r.status(), 200, "{path}");
        no_cors(&r);
        assert_eq!(r.headers()["content-type"], media, "{path}");
        assert_eq!(r.headers()["content-security-policy"], page::CSP, "{path}");
        assert_eq!(r.text().await.unwrap(), compiled_in, "{path}");
    }
    // Its API, on the same address: the local token, and a development build's warning.
    let models = format!("{origin}/v1/models");
    refused(reqwest::get(&models).await.unwrap(), 401, "local_token").await;
    let r = reqwest::Client::new().get(&models).bearer_auth(LOCAL_TOKEN);
    let r = r.send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["x0ne-warning"], proxy::DEV_WARNING);
    let r = reqwest::Client::new()
        .get(&models)
        .header("Origin", "http://evil.example")
        .bearer_auth(LOCAL_TOKEN);
    refused(r.send().await.unwrap(), 403, "origin_refused").await;
}

/// Without `--chat`, the binary serves its API alone: no page is named at the start, and its
/// three paths are refused as any other path the API does not serve.
#[cfg(feature = "dev-node")]
#[tokio::test]
async fn without_chat_the_binary_serves_no_page() {
    let (_child, said, origin, _dir) = start_binary(false).await;
    assert!(
        !said.iter().any(|l| l.contains("chat in your browser")),
        "{said:?}"
    );
    for (path, _, _) in FILES {
        let r = reqwest::Client::new()
            .get(format!("{origin}{path}"))
            .bearer_auth(LOCAL_TOKEN);
        refused(r.send().await.unwrap(), 404, "not_served").await;
    }
    let r = reqwest::Client::new()
        .get(format!("{origin}/v1/models"))
        .bearer_auth(LOCAL_TOKEN);
    assert_eq!(r.send().await.unwrap().status(), 200);
}

/// True when `html` holds an attribute that runs script: ` on<letters>=`.
fn inline_handler(html: &str) -> bool {
    html.split(" on").skip(1).any(|rest| {
        let name = rest.trim_start_matches(|c: char| c.is_ascii_lowercase());
        name.len() < rest.len() && name.starts_with('=')
    })
}

/// What the three files hold, read as text: nothing that keeps a byte in the browser, no
/// address but this origin's paths, no markup made from a string, no claim the README does
/// not make.
#[test]
fn the_page_keeps_nothing_asks_no_other_address_and_makes_no_markup_from_text() {
    let everywhere = [
        // Kept in the browser.
        "localStorage",
        "sessionStorage",
        "indexedDB",
        "cookie",
        "caches",
        "serviceWorker",
        "showSaveFilePicker",
        // An address: any scheme, a protocol-relative one, CSS's own fetches.
        "://",
        "\"//",
        "'//",
        "url(",
        "@import",
        "@font-face",
        // Not this page's to say.
        "end-to-end",
    ];
    let in_the_script = [
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "Function(",
        "import(",
        "WebSocket",
        "EventSource",
        "sendBeacon",
        "XMLHttpRequest",
        "window.open",
        "postMessage",
        // Nothing is read from the address the page was opened under.
        "location",
    ];
    let in_the_markup = [
        "<style", " style=", "<iframe", "<img", "<object", "<embed", "data:", "blob:",
    ];
    let scans: [(&[&str], &[&str]); 4] = [
        (
            &[page::INDEX_HTML, page::CHAT_CSS, page::CHAT_JS],
            &everywhere,
        ),
        (&[page::CHAT_JS], &in_the_script),
        (&[page::INDEX_HTML], &in_the_markup),
        (&[page::CHAT_CSS], &["data:", "blob:", "expression("]),
    ];
    for (files, never) in scans {
        for text in files {
            let lower = text.to_ascii_lowercase();
            for word in never {
                assert!(
                    !lower.contains(&word.to_ascii_lowercase()),
                    "{word} in a file of the page"
                );
            }
        }
    }
    assert!(inline_handler("<p onclick=\"x()\">") && !inline_handler("<p>on this machine</p>"));
    assert!(!inline_handler(page::INDEX_HTML));
    // One script, from this origin, and one place that asks the network: `ask`, a path given.
    assert_eq!(page::INDEX_HTML.matches("<script").count(), 1);
    assert!(page::INDEX_HTML.contains("<script src=\"chat.js\" defer></script>"));
    assert_eq!(page::CHAT_JS.matches("fetch(").count(), 1);
    assert_eq!(page::CHAT_JS.matches("ask(").count(), 3);
    assert!(page::CHAT_JS.contains("ask(MODELS)") && page::CHAT_JS.contains("ask(CHAT, {"));
    // One Idempotency-Key drawn per call, the only one the chat call sends; "send again" sends
    // that call again with its own key and messages (decided 2026-12-10).
    assert_eq!(page::CHAT_JS.matches("crypto.randomUUID()").count(), 1);
    assert!(page::CHAT_JS.contains("'Idempotency-Key': key }"));
    assert!(page::CHAT_JS.contains("deliver(slot, model, asked, key);"));
}

/// The text of the function of `chat.js` that begins with `head`, which ends with its `{`.
fn function_of(head: &str) -> &'static str {
    let js = page::CHAT_JS;
    let start = js
        .find(head)
        .unwrap_or_else(|| panic!("chat.js has no: {head}"));
    let open = start + head.len() - 1;
    let mut depth = 0usize;
    for (i, c) in js[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth == 1 => return &js[start..=open + i],
            '}' => depth -= 1,
            _ => {}
        }
    }
    panic!("chat.js: {head} does not end");
}

/// What the page does with an answer and with a refusal, read in its script's text: no
/// JavaScript runs in these tests. 2026-12-22: "send again" took the model chosen since, the
/// gateway's own unsigned words stood under "what was verified", a key's warning stayed in a
/// hidden list, a gateway's 401 opened the local token's form, and a refused question stayed
/// in the composer after its answer came or the conversation was cleared.
#[test]
fn the_page_sends_a_call_again_as_it_was_and_shows_as_verified_only_what_is() {
    let js = page::CHAT_JS;
    // A call is its messages, its key and its model, drawn once and sent again as they are.
    let deliver = function_of("async function deliver(slot, model, asked, key) {");
    assert!(deliver.contains("\n            model,\n"), "{deliver}");
    assert!(!deliver.contains("el.model"), "{deliver}");
    assert!(deliver.contains("deliver(slot, model, asked, key);"));
    let send = function_of("async function send() {");
    assert!(send.contains("deliver(slot, el.model.value, ["), "{send}");
    assert_eq!(js.matches("deliver(").count(), 3);
    // An answer is shown once read to the proxy's last words, which follow its last check,
    // whether its header says it verified or checked at the end. An `error` event ends it
    // unshown, in the proxy's words.
    let at_the_end = format!("const AT_THE_END = '{}';", x0ne_proxy::live::AT_THE_END);
    assert!(js.contains(&at_the_end), "chat.js: {at_the_end}");
    assert!(
        deliver.contains("if (![VERIFIED, AT_THE_END].includes(r.headers.get('x0ne-proxy'))) {")
    );
    assert_eq!(js.matches("AT_THE_END").count(), 2);
    let read = function_of("async function read(r) {");
    assert!(read.contains("if (!whole || !answer.proxy) throw new Error('cut short');"));
    let refused = read
        .find("if (chunk.error) {")
        .expect("read: an error event");
    assert!(refused < read.find("answer.text +=").unwrap(), "{read}");
    let thrown = deliver.find("if (answer.refused) throw new Error(answer.refused);");
    assert!(thrown.expect("deliver: refused") < deliver.find("messages = [").unwrap());
    // The gateway's word on itself is listed apart, under a name that says nothing signs it.
    let foot = function_of("function foot(answer) {");
    assert!(foot.contains("const { gateway_says: unsigned, ...checked } = answer.proxy || {};"));
    assert!(foot.contains("details('what was verified', list, checked)"));
    assert!(foot
        .contains("details('what the gateway says (unsigned)', said, { gateway_says: unsigned })"));
    assert!(!js.contains("rows(answer.proxy"));
    // A key accepted without Intel's latest verdict: said in the foot, outside any hidden list.
    assert!(foot.contains("checked.verified && checked.verified.tcb_warning"));
    assert!(foot.contains("make('p', 'foot foot-warn', String(tcb))"));
    // The list of what was verified is made in the foot, where the answer is at hand, once;
    // `details` fills it and closes it.
    assert!(foot.contains("const list = make('dl', 'card dl');"));
    assert_eq!(js.matches("const list = make('dl', 'card dl');").count(), 1);
    let details = function_of("function details(label, list, value) {");
    assert!(details.contains("list.hidden = true;") && !foot.contains("hidden"));
    // The token's form opens on this proxy's own refusal, never on a 401 the gateway wrote.
    assert!(js.contains("const ASKS_TOKEN = 'local_token';"));
    assert!(function_of("async function refusal(r) {").contains("e.code = said && said.code;"));
    assert_eq!(
        js.matches("e.status === 401 && e.code === ASKS_TOKEN")
            .count(),
        2
    );
    assert_eq!(js.matches("401").count(), 2);
    // A refused question put back in the composer leaves it once answered, or at "New chat".
    let unrestore = function_of("function unrestore() {");
    assert!(unrestore.contains("if (restored !== null && el.input.value === restored)"));
    let answered = deliver.find("unrestore();").expect("deliver: unrestore");
    assert!(answered < deliver.find("} catch (e) {").unwrap());
    assert!(deliver.contains("restored = el.input.value;"));
    assert!(function_of("el.fresh.addEventListener('click', () => {").contains("unrestore();"));
    assert_eq!(js.matches("unrestore();").count(), 2);
    // "New chat" drops the messages and the calls' keys: a key lives in its call's arguments
    // alone, held by the "send again" button of the turn, and both go with the thread.
    let fresh = function_of("el.fresh.addEventListener('click', () => {");
    for dropped in [
        "forget();",
        "messages = [];",
        "el.thread.replaceChildren();",
    ] {
        assert!(fresh.contains(dropped), "New chat: {dropped}");
    }
    let forget = function_of("function forget() {");
    assert!(forget.contains("pending.remove();") && forget.contains("pending = null;"));
    // What a tab left open after the proxy stopped cannot know: said where the page says what
    // "verified" is, and where the reader types, a message or the local token. Both notes are
    // in sight whenever their field is: nothing unfolds them.
    let note = "This page trusts whatever listens on its own address. If the proxy stops, close \
                this tab: another program of this machine that takes the address would receive \
                what you send, the local token included, and its answers would be shown as \
                verified.";
    let html = page::INDEX_HTML;
    assert!(html.contains(&format!(
        "An answer comes whole, once the proxy has verified it. {note}"
    )));
    for (id, field) in [("gate-note", "id=\"token\""), ("note", "id=\"input\"")] {
        let hint = html
            .split(&format!("<p class=\"hint\" id=\"{id}\">"))
            .nth(1)
            .and_then(|rest| rest.split("</p>").next())
            .unwrap_or_else(|| panic!("index.html: no hint {id}"));
        assert!(hint.contains(note), "{id}: {hint}");
        // The note is its field's description.
        let tag = html.split('<').find(|t| t.contains(field)).unwrap();
        assert!(tag.contains(&format!("aria-describedby=\"{id}")), "{tag}");
    }
    assert_eq!(html.matches(note).count(), 2);
    assert!(!html.contains("<details") && !html.contains("<summary"));
}

/// The page opens its token's form on this proxy's own code, `local_token`. A 401 the gateway
/// writes after the sealed request left keeps its status and never comes back under that code,
/// whatever code the gateway chose: a gateway cannot make the page ask for a local secret.
#[tokio::test]
async fn a_401_of_the_gateway_never_comes_back_under_the_local_tokens_code() {
    let up = up(None).await;
    for (theirs, said) in [
        ("local_token", "unlisted_code"),
        ("invalid_api_key", "invalid_api_key"),
    ] {
        *up.td.refusal.lock().unwrap() = Some((401, theirs));
        let r = up.page_call(QUESTION).header("Origin", &up.origin);
        let r = r.send().await.unwrap();
        assert_eq!(r.status(), 401, "{theirs}");
        let v: Value = r.json().await.unwrap();
        assert_eq!(v["error"]["code"], said, "{v}");
    }
    assert_eq!(up.td.headers_in.lock().unwrap().len(), 2);
}

/// The warning of a key accepted without Intel's latest verdict is a header of the answer and
/// of every refusal once the sealed question left, and the page shows it in sight under both,
/// with what Intel names against the platform. 2026-12-22: the page read the body's field
/// alone, showed a refusal's warning nowhere, and left a status and an advisory in a closed list.
#[tokio::test]
async fn a_keys_warning_is_in_sight_under_an_answer_and_under_a_refusal() {
    let up = up(None).await;
    up.warned.store(true, Ordering::SeqCst);
    let r = up.page_call(QUESTION).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["x0ne-tcb-warning"], TCB_WARNING);
    let (_, said, _, _) = read_stream(&r.text().await.unwrap());
    assert_eq!(said["verified"]["tcb_warning"], TCB_WARNING);
    // Once the question left: under the gateway's refusal, which forges the header, and under
    // this proxy's own.
    *up.td.refusal.lock().unwrap() = Some((503, "queue_full"));
    let r = up.page_call(QUESTION).send().await.unwrap();
    assert_eq!(r.status(), 503);
    assert_eq!(r.headers()["x0ne-tcb-warning"], TCB_WARNING);
    *up.td.refusal.lock().unwrap() = None;
    let r = up.page_call(FORGE).send().await.unwrap();
    assert_eq!(r.status(), 502);
    assert_eq!(r.headers()["x0ne-tcb-warning"], TCB_WARNING);

    // The page reads that header on an answer and on a refusal.
    let js = page::CHAT_JS;
    assert!(js.contains("const TCB_WARNING = 'x0ne-tcb-warning';"));
    let deliver = function_of("async function deliver(slot, model, asked, key) {");
    assert!(deliver.contains("answer.tcb = r.headers.get(TCB_WARNING);"));
    let refusal = function_of("async function refusal(r) {");
    assert!(refusal.contains("e.tcb = r.headers.get(TCB_WARNING);"));
    // Under an answer: the body's field, else the header, outside any closed list.
    let foot = function_of("function foot(answer) {");
    assert!(foot
        .contains("const tcb = (checked.verified && checked.verified.tcb_warning) || answer.tcb;"));
    assert!(foot.contains("if (tcb) seen.push(make('p', 'foot foot-warn', String(tcb)));"));
    // Under a refusal: beside its card, never inside it.
    assert!(deliver.contains("if (e && e.tcb) {"));
    assert!(deliver.contains(
        "shown.push(make('p', 'foot foot-warn', `The key this question was sealed to: ${e.tcb}`));"
    ));
    // What Intel names against the platform, whatever field of the verification holds it: an
    // advisory, a status that is not UpToDate (x0ne-infer `TcbStatus::as_str`).
    let adverse = function_of("function adverse(name, text) {");
    for told in [
        "/advisor/i.test(name)",
        "BEHIND.includes(text)",
        "(/status/i.test(name) && text !== 'UpToDate')",
        // A secret struck out of a row took a word of it: which one cannot be told, so it is shown.
        "`${name}${text}`.includes(STRUCK)",
    ] {
        assert!(adverse.contains(told), "adverse: {told}");
    }
    assert!(js.contains(&format!("const STRUCK = '{}';", x0ne_proxy::say::STRUCK)));
    let behind = js
        .split("const BEHIND = [")
        .nth(1)
        .and_then(|rest| rest.split("];").next())
        .expect("chat.js: const BEHIND = [...];");
    let behind: Vec<&str> = behind
        .split(',')
        .map(|s| s.trim().trim_matches('\''))
        .filter(|s| !s.is_empty())
        .collect();
    assert_eq!(
        behind,
        [
            "SWHardeningNeeded",
            "ConfigurationNeeded",
            "ConfigurationAndSWHardeningNeeded",
            "OutOfDate",
            "OutOfDateConfigurationNeeded",
            "Revoked",
        ]
    );
    assert!(foot.contains("of rows(checked.verified || null, 'verified', [])"));
    assert!(foot.contains("if (adverse(name, text)) seen.push("));
    assert!(foot.contains("out.splice(1, 0, ...seen);") && !foot.contains("hidden"));
}

/// The refusal `r`: its status, its code, who the header `x0ne-proxy-relayed` says wrote its
/// words (`None`: this proxy, no such header), and no header an answer's word comes in. Its
/// message is handed back.
async fn written_by(r: reqwest::Response, status: u16, code: &str, from: Option<&str>) -> String {
    no_cors(&r);
    let h = r.headers().clone();
    let (got, text) = (r.status().as_u16(), r.text().await.unwrap());
    assert_eq!(got, status, "{text}");
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["code"], code, "{text}");
    let relayed = h.get("x0ne-proxy-relayed").map(|v| v.to_str().unwrap());
    assert_eq!(relayed, from, "{code}: {text}");
    // `x0ne-proxy` is an answer's word, and this proxy is under no development anchor.
    for name in ["x0ne-proxy", "x0ne-warning"] {
        assert!(h.get(name).is_none(), "{code}: {name}: {:?}", h.get(name));
    }
    v["error"]["message"].as_str().unwrap().to_string()
}

/// A refusal whose words another machine wrote says so: in the header `x0ne-proxy-relayed`,
/// which names who wrote them, and in the page's card, before the words. The header
/// `x0ne-proxy` stays an answer's: no refusal carries it, whatever the gateway sends under
/// these names. 2026-12-22: nothing told the gateway's words from this proxy's own.
#[tokio::test]
async fn a_refusal_another_machine_wrote_names_it_in_a_header_and_in_the_page() {
    const GATEWAY: Option<&str> = Some("from the gateway; not verified");
    const NODE: Option<&str> = Some("from the node, sealed; no receipt");
    let up = up(None).await;
    // Before anything is sealed: the key document, then the usage page.
    *up.key_refusal.lock().unwrap() = Some((402, "payment_failed"));
    let r = up.page_call(QUESTION).send().await.unwrap();
    let said = written_by(r, 402, "payment_failed", GATEWAY).await;
    assert_eq!(said, "said by the stand-in");
    assert_eq!(up.td.sealed_requests(), 0);
    *up.key_refusal.lock().unwrap() = None;
    *up.td.refusal.lock().unwrap() = Some((403, "invalid_api_key"));
    let r = up.get("/v1/usage").send().await.unwrap();
    written_by(r, 403, "invalid_api_key", GATEWAY).await;
    // Once the sealed request left: the gateway's words, then this proxy's on the outcome.
    let r = up.page_call(QUESTION).send().await.unwrap();
    let said = written_by(r, 403, "invalid_api_key", GATEWAY).await;
    assert!(
        said.starts_with("said by the stand-in. Whether the node ran"),
        "{said}"
    );
    // The TD's refusal inside the envelope is the node's word, and no gateway's.
    *up.td.refusal.lock().unwrap() = None;
    let r = up.page_call(REFUSE_INSIDE).send().await.unwrap();
    let said = written_by(r, 400, "invalid_body", NODE).await;
    assert!(said.starts_with("said by the node, sealed. "), "{said}");
    // One that is no OpenAI error is told in this proxy's words, and is still the node's.
    let r = up.page_call(REFUSE_BARE).send().await.unwrap();
    let said = written_by(r, 400, "node_error", None).await;
    assert!(
        said.starts_with("the node answered HTTP 400, sealed, without an error body. "),
        "{said}"
    );

    // This proxy's own words name no other writer: an answer that does not verify, a model
    // it does not pin, a call already sent, a refusal of the gateway's that holds no words.
    let r = up.page_call(FORGE).send().await.unwrap();
    written_by(r, 502, "answer_refused", None).await;
    let r = reqwest::Client::new()
        .post(format!("{}/v1/chat/completions", up.origin))
        .json(&json!({ "model": "another", "messages": [] }));
    written_by(r.send().await.unwrap(), 404, "model_not_pinned", None).await;
    *up.td.refusal.lock().unwrap() = Some((409, "request_nonce_reused"));
    let r = up.page_call(QUESTION).send().await.unwrap();
    written_by(r, 409, "already_sent", None).await;
    *up.td.refusal.lock().unwrap() = Some((500, ""));
    let r = up.page_call(QUESTION).send().await.unwrap();
    written_by(r, 500, "gateway_error", None).await;
    let r = up.get("/v1/usage").send().await.unwrap();
    written_by(r, 500, "gateway_error", None).await;
    // The usage page itself is no refusal: said the gateway's where an answer's word is.
    *up.td.refusal.lock().unwrap() = None;
    let r = up.get("/v1/usage").send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["x0ne-proxy"], GATEWAY.unwrap());
    assert!(r.headers().get("x0ne-proxy-relayed").is_none());

    // The page names who wrote a relayed refusal before its words, in the card's own text.
    let js = page::CHAT_JS;
    assert!(js.contains("const RELAYED = 'x0ne-proxy-relayed';"));
    let refusal = function_of("async function refusal(r) {");
    assert!(refusal.contains("const from = r.headers.get(RELAYED);"));
    assert!(refusal
        .contains("from === null ? words : `x0ne-proxy relays these words, ${from}: ${words}`"));
    let deliver = function_of("async function deliver(slot, model, asked, key) {");
    assert!(deliver.contains("const shown = [make('p', 'card err', said)];"));
}

/// A header this proxy judges an answer by, sent twice, is two words: neither is taken, and
/// the answer is refused, as a request under two types is. Until 2026-12-22 the first was.
#[tokio::test]
async fn an_answer_under_a_header_sent_twice_is_refused() {
    let up = up(None).await;
    for (name, code) in [
        ("content-type", "not_sealed"),
        (REFERENCE_HEADER, "reference_refused"),
        (RECORD_HEADER, "usage_record_refused"),
    ] {
        let r = up
            .page_call(&format!("{TWICE}{name}"))
            .send()
            .await
            .unwrap();
        written_by(r, 502, code, None).await;
    }
    // Sent once each, the same answer is shown.
    let r = up.page_call(QUESTION).send().await.unwrap();
    assert_eq!(r.status(), 200);
}

/// Every outcome of a question, and requests that do not read with its words where they do not
/// belong, through a proxy of this process.
#[tokio::test]
#[ignore = "run by the test below, in a process of its own whose stderr it reads"]
async fn each_outcome_of_a_question_in_a_process_of_its_own() {
    let up = up(None).await;
    let twice = format!("{TWICE}content-type");
    for (said, status) in [
        ("", 200),
        (FORGE, 502),
        (REFUSE_INSIDE, 400),
        (REFUSE_BARE, 400),
        (&twice, 502),
    ] {
        let r = up.page_call(&format!("{QUESTION} {said}")).send();
        assert_eq!(r.await.unwrap().status(), status, "{said}");
    }
    *up.td.refusal.lock().unwrap() = Some((402, "insufficient_quota"));
    let r = up.page_call(QUESTION).send().await.unwrap();
    assert_eq!(r.status(), 402);
    let asked = |role: Value, content: Value| json!([{ "role": role, "content": content }]);
    let messages = asked(json!("user"), json!(QUESTION));
    let mut named = json!({ "model": MODEL, "messages": messages });
    named[QUESTION] = json!(1);
    for (nth, body) in [
        named.to_string(),
        json!({ "model": QUESTION, "messages": messages }).to_string(),
        json!({ "model": MODEL, "messages": QUESTION }).to_string(),
        json!({ "model": MODEL, "messages": asked(json!(QUESTION), json!(1)) }).to_string(),
        json!({ "model": MODEL, "messages": messages, "stream": QUESTION }).to_string(),
        format!("{{\"model\": \"{MODEL}\", {QUESTION}"),
    ]
    .into_iter()
    .enumerate()
    {
        let r = reqwest::Client::new()
            .post(format!("{}/v1/chat/completions", up.origin))
            .header("Content-Type", "application/json")
            .header("Idempotency-Key", format!("does-not-read-{nth}"))
            .body(body)
            .send();
        let status = r.await.unwrap().status();
        assert!(status.is_client_error(), "{nth}: {status}");
    }
}

/// README.md: the proxy writes neither the question nor the answer. The stand-in's answer
/// repeats the question, so its words are searched for both.
#[test]
fn neither_the_question_nor_the_answer_is_on_a_line_of_stderr() {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "each_outcome_of_a_question_in_a_process_of_its_own",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{}\n{err}", out.status);
    for word in QUESTION.split(' ').chain(["echo: "]) {
        assert!(!err.contains(word), "{word:?} on stderr:\n{err}");
    }
    // The lines were written: an answer shown, one that did not verify, a refusal.
    for line in ["status=200", "status=502", "status=402"] {
        assert!(err.contains(line), "no line with {line:?}:\n{err}");
    }
}

/// Before anything is sealed too, a 401 the gateway writes keeps its status and never comes
/// back under `local_token`, on the key document as on the usage page: the page of a proxy
/// that holds a local token does not drop it, nor ask for it again, at a gateway's word.
#[tokio::test]
async fn a_401_of_the_gateway_before_anything_is_sealed_is_never_the_local_tokens() {
    let up = up(Some(LOCAL_TOKEN)).await;
    for (theirs, said) in [
        ("local_token", "unlisted_code"),
        ("invalid_api_key", "invalid_api_key"),
    ] {
        *up.key_refusal.lock().unwrap() = Some((401, theirs));
        let r = up.page_call(QUESTION).bearer_auth(LOCAL_TOKEN);
        refused(r.send().await.unwrap(), 401, said).await;
        *up.td.refusal.lock().unwrap() = Some((401, theirs));
        let r = up.get("/v1/usage").bearer_auth(LOCAL_TOKEN);
        refused(r.send().await.unwrap(), 401, said).await;
    }
    assert_eq!(up.verifications.load(Ordering::SeqCst), 2);
    assert_eq!(up.td.sealed_requests(), 0);
    // This proxy's own 401 is the one code the page opens its form on.
    refused(
        up.get("/v1/usage").send().await.unwrap(),
        401,
        "local_token",
    )
    .await;
}

/// Every answer of the listener says its type is not to be guessed, the API's as the page's
/// files: an answer or a refusal that holds another machine's words is never read as markup
/// or script by a browser that sniffs. 2026-12-22: the three files alone said it.
#[tokio::test]
async fn every_answer_of_the_api_says_its_type_is_not_to_be_guessed() {
    let up = up(None).await;
    let client = reqwest::Client::new();
    let chat = format!("{}/v1/chat/completions", up.origin);
    let whole = json!({ "model": MODEL, "messages": [{ "role": "user", "content": QUESTION }] });
    let mut seen = 0;
    let mut check = |what: &str, r: reqwest::Response, status: u16| {
        assert_eq!(r.status(), status, "{what}");
        let said: Vec<&str> = r
            .headers()
            .get_all("x-content-type-options")
            .iter()
            .map(|v| v.to_str().unwrap())
            .collect();
        assert_eq!(said, ["nosniff"], "{what}");
        seen += 1;
    };
    // Another machine's words before anything is sealed: the gateway's on the key document.
    *up.key_refusal.lock().unwrap() = Some((402, "payment_failed"));
    check("key", up.page_call(QUESTION).send().await.unwrap(), 402);
    *up.key_refusal.lock().unwrap() = None;
    // Answers: the models, the usage page, a stream and an answer in one piece.
    check("models", up.get("/v1/models").send().await.unwrap(), 200);
    check("usage", up.get("/v1/usage").send().await.unwrap(), 200);
    check("stream", up.page_call(QUESTION).send().await.unwrap(), 200);
    let r = client.post(&chat).json(&whole).send().await.unwrap();
    check("whole", r, 200);
    // This proxy's own refusals, before any handler's work and after it.
    let r = up.get("/v1/models").header("Host", "evil.example");
    check("host", r.send().await.unwrap(), 403);
    check("no route", up.get("/v1/none").send().await.unwrap(), 404);
    let r = client.request(reqwest::Method::OPTIONS, &chat);
    check("method", r.send().await.unwrap(), 405);
    let r = up.call_as("text/plain", QUESTION).send().await.unwrap();
    check("media", r, 415);
    let r = client
        .post(&chat)
        .header("Content-Type", "application/json")
        .body("{");
    check("body", r.send().await.unwrap(), 400);
    check("forged", up.page_call(FORGE).send().await.unwrap(), 502);
    // Another machine's words: the gateway's once the sealed request left, the node's own.
    *up.td.refusal.lock().unwrap() = Some((429, "rate_limit_exceeded"));
    check(
        "usage refused",
        up.get("/v1/usage").send().await.unwrap(),
        429,
    );
    check("relayed", up.page_call(QUESTION).send().await.unwrap(), 429);
    *up.td.refusal.lock().unwrap() = None;
    let r = up.page_call(REFUSE_INSIDE).send().await.unwrap();
    check("the node's", r, 400);
    assert_eq!(seen, 14);
    // With a local token: its refusal too.
    let tokened = self::up(Some(LOCAL_TOKEN)).await;
    let r = tokened.get("/v1/models").send().await.unwrap();
    assert_eq!(r.status(), 401);
    assert_eq!(r.headers()["x-content-type-options"], "nosniff");
    // The page's files say it once, as before.
    for (path, _, _) in FILES {
        let r = up.get(path).send().await.unwrap();
        let said = r.headers().get_all("x-content-type-options");
        assert_eq!(said.iter().count(), 1, "{path}");
    }
}

/// The nonce the stand-in got with its `nth` sealed request, and the reference inside it.
fn sent(up: &Up, nth: usize) -> (String, String) {
    let all = up.td.headers_in.lock().unwrap();
    let (headers, inside) = &all[nth];
    let nonce = headers[wire::NONCE_HEADER].to_str().unwrap();
    (nonce.to_string(), inside.clone())
}

const JSON: &str = "application/json";

/// I1 over HTTP: every sending of the call one `Idempotency-Key` names carries one nonce, the
/// one `call_nonce` derives from the API key and that name, so one reference, and each is
/// sealed afresh. Another name, or none, is another nonce.
#[tokio::test]
async fn every_sending_of_a_named_call_carries_one_nonce_and_one_reference() {
    let up = up(None).await;
    let name = "7c1f0d5e-2b7a-4a51-9d0c-5f3f6f0e9a11";
    for _ in 0..2 {
        let r = up.named(name, QUESTION).send().await.unwrap();
        assert_eq!(r.status(), 200);
    }
    let nonce = proxy::call_nonce(API_KEY, name.as_bytes()).unwrap();
    let reference = wire::reference_of(wire::key_id(API_KEY).unwrap(), &nonce);
    let (first, second) = (sent(&up, 0), sent(&up, 1));
    assert_eq!(first, (hex(&nonce), hex(&reference)));
    assert_eq!(first, second);
    {
        let sealed = up.td.sealed_in.lock().unwrap();
        assert_ne!(sealed[0], sealed[1], "one sealing sent twice");
    }
    let r = up.named("another-name", QUESTION).send().await.unwrap();
    assert_eq!(r.status(), 200);
    for _ in 0..2 {
        let r = up.unnamed(JSON, QUESTION).send().await.unwrap();
        assert_eq!(r.status(), 200);
    }
    let mut nonces: Vec<String> = (0..5).map(|nth| sent(&up, nth).0).collect();
    nonces.sort_unstable();
    nonces.dedup();
    assert_eq!(nonces.len(), 4, "{nonces:?}");
}

/// I5 over HTTP: the name of a call is read here and goes no further, and no header of the
/// client's does: the gateway gets the nonce derived from the name, never the name.
#[tokio::test]
async fn the_name_of_a_call_and_the_clients_headers_never_reach_the_gateway() {
    let up = up(Some(LOCAL_TOKEN)).await;
    let name = "7c1f0d5e-2b7a-4a51-9d0c-5f3f6f0e9a12";
    let r = up
        .named(name, QUESTION)
        .bearer_auth(LOCAL_TOKEN)
        .header(proxy::RETRY_COUNT_HEADER, "1")
        .header("x-client-own", "a-clients-own-word");
    assert_eq!(r.send().await.unwrap().status(), 200);
    let all = up.td.headers_in.lock().unwrap();
    assert_eq!(all.len(), 1);
    let (headers, _) = &all[0];
    for gone in [
        proxy::IDEMPOTENCY_HEADER,
        proxy::RETRY_COUNT_HEADER,
        "x-client-own",
    ] {
        assert!(headers.get(gone).is_none(), "{gone} reached the gateway");
    }
    for (header, value) in headers {
        let value = String::from_utf8_lossy(value.as_bytes());
        for word in [name, "a-clients-own-word", LOCAL_TOKEN] {
            assert!(!value.contains(word), "{header}: {value}");
        }
    }
    // What does go: the API key as the bearer, and the nonce.
    assert_eq!(headers["authorization"], format!("Bearer {API_KEY}"));
    assert!(headers.get(wire::NONCE_HEADER).is_some());
}

/// I2 over HTTP: a call named twice, by nothing, by more than 255 bytes or with a space is
/// refused before the key is asked, and nothing is sealed; 255 bytes are a name.
#[tokio::test]
async fn a_call_named_twice_or_past_255_bytes_is_refused_before_the_key_is_asked() {
    let up = up(None).await;
    let long = "k".repeat(256);
    for r in [
        up.named("one", QUESTION).header("Idempotency-Key", "two"),
        up.named("one", QUESTION).header("Idempotency-Key", "one"),
        up.named(&long, QUESTION),
        up.named("", QUESTION),
        up.named("two words", QUESTION),
    ] {
        let r = r.send().await.unwrap();
        let retry = r.headers().get("x-should-retry").cloned();
        refused(r, 400, "idempotency_key").await;
        assert_eq!(retry, Some(HeaderValue::from_static("false")));
    }
    up.nothing_left();
    let r = up.named(&long[..255], QUESTION).send().await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(up.td.sealed_requests(), 1);
}

/// I3 over HTTP: a client's automatic retry that names no call is refused before the key is
/// asked, with `x-should-retry: false`; a first sending, and a retry that names its call, are
/// sealed.
#[tokio::test]
async fn an_automatic_retry_that_names_no_call_is_refused_before_the_key_is_asked() {
    let up = up(None).await;
    for count in ["1", "2", "x", ""] {
        let r = up
            .unnamed(JSON, QUESTION)
            .header(proxy::RETRY_COUNT_HEADER, count);
        let r = r.send().await.unwrap();
        let h = r.headers().clone();
        refused(r, 400, "retry_without_idempotency_key").await;
        assert_eq!(h["x-should-retry"], "false", "{count}");
        assert!(h.get("retry-after").is_none(), "{count}");
    }
    up.nothing_left();
    let r = up
        .unnamed(JSON, QUESTION)
        .header(proxy::RETRY_COUNT_HEADER, "0");
    assert_eq!(r.send().await.unwrap().status(), 200);
    let r = up
        .page_call(QUESTION)
        .header(proxy::RETRY_COUNT_HEADER, "1");
    assert_eq!(r.send().await.unwrap().status(), 200);
    assert_eq!(up.td.sealed_requests(), 2);
}

/// I3, the other way: with the guard off (`--retry-guard off`) that retry is sealed and sent.
#[tokio::test]
async fn with_the_retry_guard_off_an_unnamed_retry_is_sealed() {
    let up = up_with("127.0.0.1:0", None, false, false).await;
    let r = up
        .unnamed(JSON, QUESTION)
        .header(proxy::RETRY_COUNT_HEADER, "1");
    assert_eq!(r.send().await.unwrap().status(), 200);
    assert_eq!(up.td.sealed_requests(), 1);
}

/// I4 over HTTP, as narrowed on 2026-12-22: the gateway's refusal of a nonce it has (billed,
/// or in flight) is this proxy's `409 already_sent` for a call that named itself, with
/// `x-should-retry: false` and the call's reference. For a call that named none it stays the
/// gateway's own code: its nonce was drawn here for this sending alone, so the refusal says
/// nothing this proxy can tie to an earlier sending. Not resent either way.
#[tokio::test]
async fn the_gateways_refusal_of_a_nonce_is_already_sent_for_a_named_call_alone() {
    let up = up(None).await;
    let mut nth = 0;
    for theirs in ["request_nonce_reused", "request_nonce_in_flight"] {
        *up.td.refusal.lock().unwrap() = Some((409, theirs));
        for named in [true, false] {
            let r = if named {
                up.page_call(QUESTION)
            } else {
                up.unnamed(JSON, QUESTION)
            };
            let r = r.send().await.unwrap();
            let h = r.headers().clone();
            refused(r, 409, if named { "already_sent" } else { theirs }).await;
            assert_eq!(h["x-should-retry"], "false", "{theirs} {named}");
            assert!(h.get("retry-after").is_none() && h.get("retry-after-ms").is_none());
            assert_eq!(h["x0ne-proxy-not-resent"], sent(&up, nth).1.as_str());
            nth += 1;
        }
    }
    // A 409 under another code, and that code under another status, stay the gateway's.
    for (status, theirs) in [
        (409, "idempotency_key_reused"),
        (400, "request_nonce_reused"),
    ] {
        *up.td.refusal.lock().unwrap() = Some((status, theirs));
        let r = up.page_call(QUESTION).send().await.unwrap();
        let retry = r.headers().get("x-should-retry").cloned();
        refused(r, status, theirs).await;
        assert_eq!(retry, Some(HeaderValue::from_static("false")));
    }
    assert_eq!(up.td.sealed_requests(), 6);
}

const CALL: &str =
    "\n<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

/// A question that offers the tool `weather`; the stand-in answers it with its own words.
fn with_a_tool(question: &str, stream: bool) -> Value {
    json!({ "model": MODEL, "stream": stream, "stream_options": { "include_usage": true },
        "messages": [{ "role": "user", "content": question }],
        "tools": [{ "type": "function", "function": { "name": "weather",
            "parameters": { "type": "object", "properties": { "city": { "type": "string" } } } } }] })
}

/// The calls a model writes in a verified answer come as OpenAI's `tool_calls`, whole or
/// streamed, with the text the receipt signs beside them.
#[tokio::test]
async fn a_call_in_a_verified_answer_is_given_as_openais_tool_calls() {
    let up = up(None).await;
    let ask = |body: Value| {
        let to = format!("{}/v1/chat/completions", up.origin);
        reqwest::Client::new().post(to).json(&body).send()
    };
    let question = format!("I look.{CALL}");
    let call = json!({ "id": "call_test00", "type": "function",
        "function": { "name": "weather", "arguments": "{\"city\": \"Paris\"}" } });

    let r = ask(with_a_tool(&question, false)).await.unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(r.headers()["x0ne-proxy"], "sealed; verified");
    let v: Value = r.json().await.unwrap();
    assert_eq!(
        v["choices"][0],
        json!({ "index": 0, "finish_reason": "tool_calls",
            "message": { "role": "assistant", "content": "echo: I look.", "tool_calls": [call] } })
    );
    assert_eq!(v["x0ne_proxy"]["signed_text"], format!("echo: {question}"));

    let r = ask(with_a_tool(&question, true)).await.unwrap();
    assert_eq!(r.status(), 200);
    let body = r.text().await.unwrap();
    let (text, said, _, whole) = read_stream(&body);
    assert!(whole, "the stream ends with [DONE]");
    assert_eq!(text, "echo: I look.");
    assert_eq!(said["signed_text"], format!("echo: {question}"));
    let chunks = body.lines().filter_map(|l| l.strip_prefix("data: {"));
    let chunks = chunks.map(|c| serde_json::from_str::<Value>(&format!("{{{c}")).unwrap());
    let choices: Vec<Value> = chunks.map(|c| c["choices"][0].clone()).collect();
    let mut streamed = call.clone();
    streamed["index"] = 0.into();
    let deltas: Vec<&Value> = choices
        .iter()
        .map(|c| &c["delta"]["tool_calls"])
        .filter(|c| !c.is_null())
        .collect();
    assert_eq!(deltas, [&json!([streamed])]);
    let ends: Vec<&str> = choices
        .iter()
        .filter_map(|c| c["finish_reason"].as_str())
        .collect();
    assert_eq!(ends, ["tool_calls"]);
}

/// SECURITY: a call is read only in an answer that verified, and only for a tool this question
/// offers.
#[tokio::test]
async fn no_call_comes_of_an_answer_refused_nor_of_a_tool_not_offered() {
    let up = up(None).await;
    let ask = |body: Value| {
        let to = format!("{}/v1/chat/completions", up.origin);
        reqwest::Client::new().post(to).json(&body).send()
    };
    let r = ask(with_a_tool(&format!("{FORGE}{CALL}"), false))
        .await
        .unwrap();
    assert_eq!(r.status(), 502);
    let text = r.text().await.unwrap();
    assert!(!text.contains("Paris"), "{text}");
    assert!(!text.contains("tool_calls"), "{text}");

    let mut none = with_a_tool(CALL, false);
    none["tool_choice"] = "none".into();
    let mut no_tool = with_a_tool(CALL, false);
    no_tool.as_object_mut().unwrap().remove("tools");
    let mut other = with_a_tool(CALL, false);
    other["tools"][0]["function"]["name"] = "clock".into();
    for body in [none, no_tool, other] {
        let v: Value = ask(body).await.unwrap().json().await.unwrap();
        assert_eq!(
            v["choices"][0],
            json!({ "index": 0, "finish_reason": "stop",
                "message": { "role": "assistant", "content": format!("echo: {CALL}") } })
        );
        assert!(v["x0ne_proxy"].get("signed_text").is_none());
    }
}
