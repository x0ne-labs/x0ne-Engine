//! The metered stream read by its caller, x0ne-sdk, against the TD's own
//! routes: sealed by a client that verified the TD's key, carried with the
//! reference as a header, read to its receipt and its usage record. The
//! Rust client on the TD's paused clock, then the C ABI through the carrier.
//! What a bent stream is refused by is in x0ne-sdk
//! (`tests/sealed_stream/metered.rs`).

use super::*;
use x0ne_sdk::e2e::E2eError;
use x0ne_sdk::metered::MEDIA_TYPE_METERED;
use x0ne_sdk::sealed_stream::{PendingStream, StreamAnswer};
use x0ne_sdk::usage;

const REFERENCE: [u8; 32] = [0x3c; 32];

/// `request` POSTed to the TD's routes, `reference` its header: the answer's
/// content type and its body.
async fn posted(td: &Td, request: Vec<u8>, reference: Option<[u8; 32]>) -> (u16, String, Vec<u8>) {
    use hyper::service::Service as _;
    let routes = cloud_serve::router(td.state.clone());
    let svc = hyper_util::service::TowerToHyperService::new(routes);
    let mut req = axum::http::Request::builder()
        .method("POST")
        .uri("/v2/e2e/chat")
        .header(header::CONTENT_TYPE, ohttp::MEDIA_TYPE_CHUNKED_REQUEST);
    if let Some(reference) = reference {
        req = req.header(usage::REFERENCE_HEADER, hex(&reference));
    }
    let req = req.body(axum::body::Body::from(request)).unwrap();
    let (head, body) = svc.call(req).await.unwrap().into_parts();
    let ctype = head.headers.get(header::CONTENT_TYPE).unwrap();
    let ctype = ctype.to_str().unwrap().to_string();
    let body = axum::body::to_bytes(body, 8 << 20).await.unwrap();
    (head.status.as_u16(), ctype, body.to_vec())
}

fn seal(client: &Client, body: &[u8], reference: Option<[u8; 32]>) -> (Vec<u8>, PendingStream) {
    let ikm = test_random();
    match reference {
        Some(r) => client.seal_chat_stream_metered(body, &ikm, now(), &r),
        None => client.seal_chat_stream(body, &ikm, now()),
    }
    .unwrap()
}

/// The caller's reading of `body`: the deltas shown, then what `finish` says.
#[allow(clippy::type_complexity)]
fn read(
    mut p: PendingStream,
    body: &[u8],
) -> (
    String,
    Result<(StreamAnswer, Option<x0ne_sdk::receipt::Checked>), E2eError>,
) {
    let mut shown = String::new();
    for piece in body.chunks(1000) {
        match p.push(piece) {
            Ok(deltas) => deltas
                .iter()
                .for_each(|d| shown.push_str(d.unverified_text())),
            Err(e) => return (shown, Err(e)),
        }
    }
    (shown, p.finish(&catalog_digest(), now()))
}

/// A metered stream sealed by the client comes back with its answer, its
/// receipt, and the record of that receipt: its counts, its reference.
#[tokio::test]
async fn a_client_reads_the_stream_it_sealed_as_metered_and_its_counts() {
    let (_lab, td, _carrier, client, _) = stream_lab().await;
    tokio::time::pause();
    let (request, mut p) = seal(&client, &stream_question(QUESTION), Some(REFERENCE));
    let (status, ctype, body) = posted(&td, request, Some(REFERENCE)).await;
    assert_eq!((status, ctype.as_str()), (200, MEDIA_TYPE_METERED));
    p.answered_as(&ctype).unwrap();
    let (shown, finished) = read(p, &body);
    let (answer, checked) = finished.unwrap();
    let signed = checked.expect("a receipt").signed;
    assert_eq!((shown.as_str(), answer.text.as_str()), (ANSWER, ANSWER));
    assert_eq!(signed["reference_hex"], hex(&REFERENCE));
    let record = answer.record.expect("a record").usage;
    assert_eq!(record.prompt_tokens, signed["prompt_tokens"]);
    assert_eq!(record.completion_tokens, signed["completion_tokens"]);
    assert!(record.completion_tokens > 0 && !record.is_zero());
    assert_eq!(record.reference, REFERENCE);
    // The receipt comes back as the TD sent it: whoever is handed it checks it.
    let handed = json!({ "x0ne": answer.x0ne.expect("the receipt as sent") });
    let key = &record.session_pubkey;
    let again = x0ne_sdk::receipt::check_text(ANSWER, &handed, key, None).unwrap();
    assert_eq!(again.signed, signed);
}

/// SECURITY: a stream the TD ends without a receipt, failed after its 200 or
/// refused inside its chunks, comes back as that error with the zero record,
/// checked: the caller knows it owes nothing.
#[tokio::test]
async fn a_client_reads_a_failure_and_a_refusal_with_the_zero_record() {
    let (_lab, td, _carrier, client, _) = stream_lab().await;
    tokio::time::pause();
    for (question, status) in [(PANIC_IN_GENERATION, 200), (PANIC_IN_TEMPLATE, 500)] {
        let (request, mut p) = seal(&client, &stream_question(question), Some(REFERENCE));
        let (_, ctype, body) = posted(&td, request, Some(REFERENCE)).await;
        p.answered_as(&ctype).unwrap();
        let (answer, checked) = read(p, &body).1.unwrap();
        assert!(checked.is_none(), "{question}");
        assert_eq!(answer.status, status, "{question}");
        assert!(answer.error.is_some(), "{question}");
        let record = answer.record.expect("a record").usage;
        assert!(record.is_zero(), "{question}: {record:?}");
        assert_eq!((record.prompt_tokens, record.completion_tokens), (0, 0));
    }
}

/// SECURITY: which stream a caller reads is decided at its sealing. A
/// carrier that sends another reference has nothing answered; one that
/// sends none, or adds one nobody named, brings a stream its caller refuses,
/// by its content type and, that unsaid, before a delta is shown.
#[tokio::test]
async fn a_client_refuses_the_other_kind_of_stream_than_the_one_it_sealed() {
    let (_lab, td, _carrier, client, runs) = stream_lab().await;
    tokio::time::pause();
    let ran = runs.load(SeqCst);
    let (request, _) = seal(&client, &stream_question(QUESTION), Some(REFERENCE));
    let (status, _, body) = posted(&td, request, Some([0x3d; 32])).await;
    assert_eq!(status, 400, "{}", String::from_utf8_lossy(&body));
    assert_eq!(runs.load(SeqCst), ran, "nothing ran");
    for (sealed, sent) in [(Some(REFERENCE), None), (None, Some(REFERENCE))] {
        let (request, mut p) = seal(&client, &stream_question(QUESTION), sealed);
        let (status, ctype, body) = posted(&td, request, sent).await;
        assert_eq!(status, 200);
        let e = p.answered_as(&ctype).unwrap_err().to_string();
        for named in [MEDIA_TYPE_METERED, ohttp::MEDIA_TYPE_CHUNKED_RESPONSE] {
            assert!(e.contains(named), "{sealed:?} {sent:?}: {e}");
        }
        // The same stream, its type not said to the reader.
        let (request, p) = seal(&client, &stream_question(QUESTION), sealed);
        let (_, _, again) = posted(&td, request, sent).await;
        assert_eq!(again.len(), body.len());
        let (shown, finished) = read(p, &again);
        assert_eq!(shown, "", "{sealed:?} {sent:?}");
        assert!(finished.is_err(), "{sealed:?} {sent:?}");
    }
}

/// A body that names the reference itself is sealed when it is the one
/// asked, and refused before anything is sealed when it is another's.
#[tokio::test]
async fn a_client_seals_no_body_that_names_another_reference() {
    let (_lab, td, _carrier, client, _) = stream_lab().await;
    tokio::time::pause();
    let named = |r: [u8; 32]| {
        let mut body: Value = serde_json::from_slice(&stream_question(QUESTION)).unwrap();
        body["x0ne"] = json!({ "reference": hex(&r) });
        serde_json::to_vec(&body).unwrap()
    };
    let ikm = test_random();
    let other = client.seal_chat_stream_metered(&named([0x3d; 32]), &ikm, now(), &REFERENCE);
    assert!(
        matches!(other, Err(E2eError::Refused(_))),
        "{:?}",
        other.err()
    );
    let whole = client.seal_chat_stream_metered(&question(QUESTION), &ikm, now(), &REFERENCE);
    assert!(
        matches!(whole, Err(E2eError::Refused(_))),
        "{:?}",
        whole.err()
    );
    let (request, p) = seal(&client, &named(REFERENCE), Some(REFERENCE));
    let (_, _, body) = posted(&td, request, Some(REFERENCE)).await;
    assert!(read(p, &body).1.unwrap().0.record.is_some());
}

/// The C ABI over the carrier's HTTP, one key verified.
struct Page {
    http: reqwest::Client,
    url: String,
    key: Value,
}

fn op(op: u32, v: &Value) -> Value {
    x0ne_sdk::abi::call(op, &serde_json::to_vec(v).unwrap())
}

fn error_of(v: &Value) -> &str {
    v["error"].as_str().unwrap_or_default()
}

impl Page {
    async fn of(lab: &Lab, carrier: &Carrier) -> Self {
        let caller = Caller::of(carrier);
        let nonce = test_random();
        let doc = caller.document(&nonce).await;
        let col = caller.collateral().await;
        let v = op(
            x0ne_sdk::abi::OP_VERIFY_KEY,
            &json!({ "document": doc, "collateral": col, "policy": abi_policy(lab, false),
                     "client_nonce_hex": hex(&nonce), "now": now() }),
        );
        assert_eq!(v["ok"], true, "{v}");
        Self {
            http: caller.http,
            url: caller.url,
            key: v["key"].clone(),
        }
    }

    /// `text` asked under [`REFERENCE`]: the stream's handle, the answer's
    /// content type and its body.
    async fn ask(&self, text: &str) -> (Value, String, Vec<u8>) {
        let body: Value = serde_json::from_slice(&stream_question(text)).unwrap();
        let s = op(
            x0ne_sdk::abi::OP_SEAL_CHAT_STREAM,
            &json!({ "key": self.key, "body": body, "ikm_hex": hex(&test_random()),
                     "now": now(), "reference_hex": hex(&REFERENCE) }),
        );
        assert_eq!(s["ok"], true, "{s}");
        let request = base64::engine::general_purpose::STANDARD
            .decode(s["request_b64"].as_str().unwrap())
            .unwrap();
        let resp = self
            .http
            .post(format!("{}/v2/e2e/chat", self.url))
            .header("content-type", ohttp::MEDIA_TYPE_CHUNKED_REQUEST)
            .header(usage::REFERENCE_HEADER, hex(&REFERENCE))
            .body(request)
            .send()
            .await
            .unwrap();
        let ctype = resp.headers()["content-type"].to_str().unwrap().to_string();
        (
            s["stream"].clone(),
            ctype,
            resp.bytes().await.unwrap().to_vec(),
        )
    }
}

fn push(stream: &Value, bytes: &[u8]) -> Value {
    op(
        x0ne_sdk::abi::OP_STREAM_PUSH,
        &json!({ "stream": stream, "bytes_b64": b64(bytes) }),
    )
}

/// `bytes` pushed, the content type said first.
fn push_as(stream: &Value, media_type: &str, bytes: &[u8]) -> Value {
    op(
        x0ne_sdk::abi::OP_STREAM_PUSH,
        &json!({ "stream": stream, "bytes_b64": b64(bytes), "media_type": media_type }),
    )
}

fn finish(stream: &Value) -> Value {
    op(
        x0ne_sdk::abi::OP_STREAM_FINISH,
        &json!({ "stream": stream, "now": now() }),
    )
}

/// The C ABI reads a metered stream as the Rust client does: the reference
/// at op 6, the content type at the first op 7, the checked counts and the
/// record at op 8, apart from what no receipt signs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_c_abi_reads_a_metered_stream_and_gives_its_checked_counts() {
    let (lab, _td, carrier, client, _) = stream_lab().await;
    let page = Page::of(&lab, &carrier).await;
    let (stream, ctype, body) = page.ask(QUESTION).await;
    let p = push_as(&stream, &ctype, &body);
    assert_eq!(p["ok"], true, "{p}");
    let deltas = p["unverified_deltas"].as_array().unwrap();
    let shown: String = deltas.iter().filter_map(Value::as_str).collect();
    assert_eq!(shown, ANSWER);
    let f = finish(&stream);
    assert_eq!(f["ok"], true, "{f}");
    assert_eq!(f["text"], ANSWER, "{f}");
    let counted = &f["usage"];
    assert_eq!(counted["zero"], false, "{f}");
    for count in ["prompt_tokens", "completion_tokens"] {
        assert_eq!(counted[count], f["receipt"]["signed"][count], "{f}");
    }
    let record = counted["record_b64"].as_str().unwrap();
    let key = client.key().session_pubkey();
    let read = usage::check(record, key, &REFERENCE, Some(&catalog_digest())).unwrap();
    assert_eq!(read.completion_tokens, counted["completion_tokens"]);

    // A stream that failed: an error, the zero record beside it, checked;
    // what the TD said of it still apart, unsigned.
    let (stream, ctype, body) = page.ask(PANIC_IN_GENERATION).await;
    assert_eq!(push_as(&stream, &ctype, &body)["ok"], true);
    let f = finish(&stream);
    assert!(error_of(&f).contains("no checked receipt"), "{f}");
    assert_eq!(f["usage"]["zero"], true, "{f}");
    assert_eq!(f["usage"]["prompt_tokens"], 0, "{f}");
    assert_eq!(f["usage"]["completion_tokens"], 0, "{f}");
    assert!(f["unverified"]["error"].is_object(), "{f}");
    assert!(f.get("text").is_none() && f.get("receipt").is_none(), "{f}");
    assert_carried_blind(&carrier.seen, &[QUESTION_NEEDLE, ANSWER_NEEDLE]);
}

/// SECURITY: a gateway that gives its caller another record than the TD's,
/// one of another answer under the same reference, or takes it out: op 8
/// fails, and gives neither the text nor a count.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_c_abi_gives_no_answer_whose_record_fails() {
    use x0ne_sdk::metered::{FRAME_HEAD, RECORD_FRAME_LEN};
    let (lab, _td, carrier, _, _) = stream_lab().await;
    let page = Page::of(&lab, &carrier).await;
    let (other, _, first) = page.ask(QUESTION).await;
    // The record's frame, before the last chunk's.
    let last = FRAME_HEAD + 1 + x0ne_sdk::sealed_stream::FINAL_CHUNK_BYTES + ohttp::CHUNK_TAG;
    let at = first.len() - last - RECORD_FRAME_LEN;
    let (stream, _, mut body) = page.ask(QUESTION).await;
    assert_eq!(body.len(), first.len());
    let own = body.clone();
    body[at..at + RECORD_FRAME_LEN].copy_from_slice(&first[at..at + RECORD_FRAME_LEN]);
    assert_ne!(own, body);
    assert_eq!(push(&stream, &body)["ok"], true, "the frames are in order");
    let f = finish(&stream);
    assert!(error_of(&f).starts_with("usage: record: "), "{f}");
    let (gone, _, mut body) = page.ask(QUESTION).await;
    body.drain(at..at + RECORD_FRAME_LEN);
    assert_eq!(push(&gone, &body)["ok"], false);
    let g = finish(&gone);
    for f in [f, g] {
        for given in ["text", "receipt", "usage", "unverified", "final_deltas"] {
            assert!(f.get(given).is_none(), "{given}: {f}");
        }
    }
    // The control: the first stream as it came.
    assert_eq!(push(&other, &first)["ok"], true);
    assert_eq!(finish(&other)["ok"], true);
}

/// The content type is said at the first push and held to what was sealed;
/// said later, or wrong, it refuses the stream. A failure is a page that
/// reads a stream as the kind its server says it is.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn abi_stream_push_takes_the_media_type_once() {
    let (lab, _td, carrier, _, _) = stream_lab().await;
    let page = Page::of(&lab, &carrier).await;
    let (stream, ctype, body) = page.ask(QUESTION).await;
    assert_eq!(push_as(&stream, &ctype, b"")["ok"], true);
    let (first, rest) = body.split_at(700);
    assert_eq!(push(&stream, first)["ok"], true);
    let again = push_as(&stream, &ctype, rest);
    assert!(error_of(&again).contains("said once"), "{again}");
    assert!(error_of(&push(&stream, rest)).contains("refused already"));
    assert_eq!(finish(&stream)["ok"], false);

    let (stream, _, body) = page.ask(QUESTION).await;
    let wrong = push_as(&stream, ohttp::MEDIA_TYPE_CHUNKED_RESPONSE, &body);
    assert!(error_of(&wrong).contains(MEDIA_TYPE_METERED), "{wrong}");
    assert!(wrong.get("unverified_deltas").is_none(), "{wrong}");
    assert_eq!(finish(&stream)["ok"], false);

    // Not said, the frames are still required, and are there.
    let (stream, _, body) = page.ask(QUESTION).await;
    assert_eq!(push(&stream, &body)["ok"], true);
    assert_eq!(finish(&stream)["ok"], true);
}
