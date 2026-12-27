//! The sealed stream a carrier meters: asked with `x0ne-usage-reference` of
//! the TD's own routes, the TLS channel aside, on the TD's own clock, paused
//! once its client is verified. The body is read twice: as the carrier reads
//! it (`x0ne_sdk::metered::Demux`, `x0ne_sdk::usage::check` under the attested
//! key), then opened as the caller opens it.

use super::*;
use x0ne_sdk::metered::{Demux, Frame, MEDIA_TYPE_METERED};
use x0ne_sdk::usage;

const REFERENCE: [u8; 32] = [0x3c; 32];

/// A TD serving `model` as `name`, its attested session key, its runs' clock
/// paused from here on.
struct Bench {
    _lab: Lab,
    td: Td,
    _carrier: Carrier,
    client: Client,
    digest: String,
}

async fn bench_as(name: &str, model: Maker) -> Bench {
    let (lab, td, carrier, client) = lab_serving_as(name, model).await;
    tokio::time::pause();
    Bench {
        _lab: lab,
        td,
        _carrier: carrier,
        client,
        digest: digest_of(name),
    }
}

/// [`bench_as`] with the scripted model, and its count of generations.
async fn bench() -> (Bench, Arc<AtomicUsize>) {
    let runs = Arc::new(AtomicUsize::new(0));
    let b = bench_as(MODEL, scripted(&runs)).await;
    (b, runs)
}

/// A sealed stream's answer as its carrier holds it, and what opens it.
struct Carried {
    status: u16,
    headers: HeaderMap,
    body: Vec<u8>,
    opens: ohttp::ChunkedClientResponse,
}

/// The same answer read as metered: what the carrier reads in clear (each
/// frame's head, the record), and the chunks, which it does not.
struct Read {
    clear: Vec<u8>,
    record: String,
    chunks: Vec<Vec<u8>>,
}

/// `body` sealed as a chunked request to the TD's gateway key.
fn sealed(b: &Bench, body: &Value) -> (Vec<u8>, ohttp::ChunkedClientResponse) {
    let key = ohttp::KeyConfig::parse(&b.td.state.e2e.key_config()).unwrap();
    let inner = x0ne_sdk::e2e::chat_request(&serde_json::to_vec(body).unwrap(), now()).unwrap();
    ohttp::encapsulate_chunked_request(&key, &[&inner[..]], &test_random()).unwrap()
}

impl Bench {
    /// `request` POSTed to the TD's routes, with `reference` as its header:
    /// the answer once its head is in.
    fn send(
        &self,
        request: Vec<u8>,
        reference: Option<&str>,
    ) -> impl std::future::Future<Output = axum::response::Response> + Send + 'static {
        use hyper::service::Service as _;
        let routes = cloud_serve::router(self.td.state.clone());
        let svc = hyper_util::service::TowerToHyperService::new(routes);
        let mut req = axum::http::Request::builder()
            .method("POST")
            .uri("/v2/e2e/chat")
            .header(header::CONTENT_TYPE, ohttp::MEDIA_TYPE_CHUNKED_REQUEST);
        if let Some(reference) = reference {
            req = req.header(usage::REFERENCE_HEADER, reference);
        }
        let req = req.body(axum::body::Body::from(request)).unwrap();
        async move { svc.call(req).await.unwrap() }
    }

    /// [`Self::send`], the answer read whole.
    fn post(
        &self,
        request: Vec<u8>,
        reference: Option<&str>,
    ) -> impl std::future::Future<Output = (u16, HeaderMap, Vec<u8>)> + Send + 'static {
        let sent = self.send(request, reference);
        async move {
            let (head, body) = sent.await.into_parts();
            let body = axum::body::to_bytes(body, 8 << 20).await.unwrap();
            (head.status.as_u16(), head.headers, body.to_vec())
        }
    }

    async fn ask(&self, body: &Value, reference: Option<&str>) -> Carried {
        let (request, opens) = sealed(self, body);
        let (status, headers, body) = self.post(request, reference).await;
        Carried {
            status,
            headers,
            body,
            opens,
        }
    }

    /// The record of `read`, checked as a carrier checks it: under the
    /// attested session key, for [`REFERENCE`] and the pinned model.
    fn billed(&self, read: &Read) -> usage::UsageRecord {
        let key = self.client.key().session_pubkey();
        usage::check(&read.record, key, &REFERENCE, Some(&self.digest)).expect("the record")
    }
}

impl Carried {
    /// The body read as a metered one: it is refused if it is not.
    fn metered(&self) -> Read {
        assert_eq!(self.status, 200, "{}", String::from_utf8_lossy(&self.body));
        let ctype = self.headers.get(header::CONTENT_TYPE).unwrap();
        assert_eq!(ctype, MEDIA_TYPE_METERED);
        let mut demux = Demux::new();
        let frames = demux.push(&self.body).unwrap();
        demux.end().unwrap();
        let (mut clear, mut record, mut chunks) = (Vec::new(), None, Vec::new());
        for frame in frames {
            match frame {
                Frame::Ohttp(chunk) => {
                    clear.push(0);
                    clear.extend(u32::try_from(chunk.len()).unwrap().to_be_bytes());
                    chunks.push(chunk);
                }
                Frame::Record(value) => {
                    clear.push(1);
                    clear.extend(u32::try_from(value.len()).unwrap().to_be_bytes());
                    clear.extend(value.as_bytes());
                    record = Some(value);
                }
            }
        }
        Read {
            clear,
            record: record.unwrap(),
            chunks,
        }
    }

    /// `chunks` opened by the caller: the sealed status, the content.
    fn opened(self, chunks: &[Vec<u8>]) -> (u16, String) {
        opened(self.opens, chunks)
    }
}

fn opened(opens: ohttp::ChunkedClientResponse, chunks: &[Vec<u8>]) -> (u16, String) {
    use x0ne_sdk::bhttp::{Part, ResponseReader};
    let mut reader = opens.reader();
    let mut pts: Vec<Vec<u8>> = Vec::new();
    for chunk in chunks {
        pts.extend(reader.push(chunk).unwrap().into_iter().map(|p| p.to_vec()));
    }
    pts.push(reader.finish().unwrap().to_vec());
    let mut r = ResponseReader::new(1 << 24);
    let (mut status, mut content) = (0, Vec::new());
    for part in pts.iter().flat_map(|pt| r.push(pt).unwrap()) {
        match part {
            Part::Head { status: s, .. } => status = s,
            Part::Content(c) => content.extend(c),
        }
    }
    r.finish().unwrap();
    (status, String::from_utf8(content).unwrap())
}

/// The final event's `x0ne` block, as a whole answer carries it; `None` for
/// a stream without a receipt.
fn receipt_of(content: &str) -> Option<Value> {
    content
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l.strip_prefix("data: ")?).ok())
        .find_map(|v| v.get("x0ne").map(|x0ne| json!({ "x0ne": x0ne })))
}

fn stream_of(text: &str) -> Value {
    json!({ "stream": true, "messages": [{ "role": "user", "content": text }] })
}

/// The one refusal of a sealed request that is not answered: 400 in clear,
/// held to a stream's floor, no stream and no record.
fn assert_refused(c: &Carried, after: Duration, what: &str) {
    assert_eq!(c.status, 400, "{what}");
    let said: Value = serde_json::from_slice(&c.body).unwrap();
    assert_eq!(said["error"], crate::e2e_gateway::REFUSED, "{what}");
    assert!(c.headers.get(usage::RECORD_HEADER).is_none(), "{what}");
    assert!(after >= Duration::from_secs(1), "{what}: after {after:?}");
}

/// A sealed chunked request with a usage reference is answered as a metered
/// stream: its media type, 16 chunks here, the record's frame before the
/// last, 20880 bytes; and without a reference it is the stream of before,
/// its media type and its 20527 bytes. No record is in a header either way:
/// a stream's head leaves before its counts are known. A failure is a
/// carrier that asked for a record and cannot find it, or one that did not
/// ask and gets frames its caller cannot read.
#[tokio::test]
async fn a_referenced_stream_ends_with_its_record_then_its_last_chunk() {
    let (b, runs) = bench().await;
    let ran = runs.load(SeqCst);
    let c = b.ask(&stream_of(QUESTION), Some(&hex(&REFERENCE))).await;
    let read = c.metered();
    assert_eq!(c.headers.get("incremental").unwrap(), "?1");
    assert!(c.headers.get(usage::RECORD_HEADER).is_none());
    let sizes: Vec<usize> = read.chunks.iter().map(Vec::len).collect();
    assert_eq!(sizes, stream_sizes(16));
    assert_eq!(c.body.len(), 20_880);
    assert_eq!(read.record.len(), usage::HEADER_VALUE_LEN);

    let c = b.ask(&stream_of(QUESTION), None).await;
    let ctype = c.headers.get(header::CONTENT_TYPE).unwrap();
    assert_eq!(ctype, ohttp::MEDIA_TYPE_CHUNKED_RESPONSE);
    assert!(c.headers.get(usage::RECORD_HEADER).is_none());
    let chunks = chunks_of(&c.body);
    let sizes: Vec<usize> = chunks.iter().map(Vec::len).collect();
    assert_eq!(sizes, stream_sizes(16));
    let (_, content) = c.opened(&chunks);
    let x0ne = receipt_of(&content).expect("a receipt");
    assert!(!x0ne.to_string().contains(&hex(&REFERENCE)));
    assert_eq!(runs.load(SeqCst), ran + 2, "the model ran once each");
}

/// The head of a referenced stream leaves one tick after its request, on the
/// TD's clock, as that of a stream without a reference: served, refused in
/// its 16 chunks, or failed once started. So a carrier has the head of any
/// stream the TD opens long before it stops waiting for one. A failure is a
/// head held for the model, or a time that tells how a stream will end.
#[tokio::test]
async fn the_head_of_a_referenced_stream_leaves_one_tick_after_its_request() {
    let (b, _) = bench().await;
    let reference = hex(&REFERENCE);
    for (what, body) in [
        ("served", stream_of(QUESTION)),
        ("refused", json!({ "stream": true, "messages": [] })),
        ("failed", stream_of(PANIC_IN_GENERATION)),
    ] {
        for reference in [None, Some(reference.as_str())] {
            let (request, _opens) = sealed(&b, &body);
            let asked = tokio::time::Instant::now();
            let answer = b.send(request, reference).await;
            let head = asked.elapsed().as_millis();
            assert_eq!(answer.status().as_u16(), 200, "{what}, {reference:?}");
            // One tick, to the millisecond tokio's timers round up to.
            assert!(
                (100..=101).contains(&head),
                "{head} ms: {what}, {reference:?}"
            );
            let read = axum::body::to_bytes(answer.into_body(), 8 << 20).await;
            assert!(read.unwrap().len() > 20_000, "{what}, {reference:?}");
        }
    }
}

/// SECURITY: a carrier that holds no key bills a stream on its record. It
/// verifies under the attested session key, for the reference sent and the
/// model pinned; it names the very receipt the caller opens in the last
/// chunk, with its counts, and that receipt signs the reference. A failure
/// is a stream billed for other counts, another answer or another request
/// than the one its caller read.
#[tokio::test]
async fn a_referenced_stream_leaves_with_a_record_that_names_its_receipt() {
    let (b, _) = bench().await;
    let c = b.ask(&stream_of(QUESTION), Some(&hex(&REFERENCE))).await;
    let read = c.metered();
    let billed = b.billed(&read);
    assert_eq!((billed.prompt_tokens, billed.completion_tokens), (12, 6));
    let key = b.client.key().session_pubkey();
    let other = usage::check(&read.record, key, &[0x3d; 32], Some(&b.digest)).unwrap_err();
    assert!(other.starts_with("reference"), "{other}");

    let (status, content) = c.opened(&read.chunks);
    assert_eq!(status, 200);
    let x0ne = receipt_of(&content).expect("a receipt");
    let answer = serde_json::to_vec(&x0ne).unwrap();
    assert_eq!(usage::matches_answer(&billed, &answer), Ok(()));

    // Another stream of the same question under the same reference: another
    // receipt, which the first record does not name.
    let c = b.ask(&stream_of(QUESTION), Some(&hex(&REFERENCE))).await;
    let chunks = c.metered().chunks;
    let (_, content) = c.opened(&chunks);
    let second = serde_json::to_vec(&receipt_of(&content).unwrap()).unwrap();
    let e = usage::matches_answer(&billed, &second).unwrap_err();
    assert!(e.contains("another receipt"), "{e}");
}

/// SECURITY: a stream that ends without a receipt is billed nothing. Failed
/// once its 200 had left, refused inside its 16 chunks (a bad request, a
/// conversation the model does not keep, thinking asked), or its start
/// panicked: its record is the zero record, signed for the reference, in a
/// body of the size and the frames of a served one. A failure is a caller
/// billed for an error, or an outcome its carrier's own carrier reads off a
/// length.
#[tokio::test]
async fn a_stream_without_a_receipt_carries_the_zero_record_of_the_same_size() {
    let (b, _) = bench().await;
    let served = b.ask(&stream_of(QUESTION), Some(&hex(&REFERENCE))).await;
    let mut thinks = stream_of(QUESTION);
    thinks["chat_template_kwargs"] = json!({ "enable_thinking": true });
    let mut converses = stream_of(QUESTION);
    converses["x0ne"] = json!({ "conversation": "new" });
    for (what, body, sealed) in [
        (
            "failed after its start",
            stream_of(PANIC_IN_GENERATION),
            200,
        ),
        ("a panic of the start", stream_of(PANIC_IN_TEMPLATE), 500),
        ("no message", json!({ "stream": true, "messages": [] }), 400),
        ("thinking", thinks, 400),
        ("a conversation", converses, 200),
    ] {
        let c = b.ask(&body, Some(&hex(&REFERENCE))).await;
        let read = c.metered();
        assert_eq!(c.body.len(), served.body.len(), "{what}");
        assert_eq!(read.clear.len(), served.metered().clear.len(), "{what}");
        let billed = b.billed(&read);
        assert!(billed.is_zero(), "{what}");
        assert_eq!((billed.prompt_tokens, billed.completion_tokens), (0, 0));
        let (status, content) = c.opened(&read.chunks);
        assert_eq!(status, sealed, "{what}: {content}");
        assert!(receipt_of(&content).is_none(), "{what}: {content}");
        assert!(content.contains("\"error\""), "{what}: {content}");
    }
}

/// gpt-oss is served whole only: a stream of it asked with a reference is
/// refused inside its 16 chunks as one asked without, the model not run, and
/// carries the zero record. A failure is a refusal that a reference opened,
/// or one that is billed.
#[tokio::test]
async fn gpt_oss_refuses_a_referenced_stream_with_the_zero_record() {
    let runs = Arc::new(AtomicUsize::new(0));
    let b = bench_as(GPT_OSS, gpt_oss(&runs)).await;
    let c = b.ask(&stream_of(QUESTION), Some(&hex(&REFERENCE))).await;
    let read = c.metered();
    assert!(b.billed(&read).is_zero());
    let (status, content) = c.opened(&read.chunks);
    assert_eq!(status, 400, "{content}");
    assert!(content.contains(crate::harmony::WHOLE_ONLY), "{content}");
    assert_eq!(runs.load(SeqCst), 0, "the model did not run");
}

/// SECURITY: the caller names, inside the envelope, the reference it is
/// billed under. A carrier that sends another gets the one refusal of a
/// request that does not open, at a stream's floor: no stream, no record,
/// the model not run. A reference that is none is refused the same way,
/// before the request is opened: the same bytes are answered next. A failure
/// is a caller billed under a reference it did not seal, or a stream that
/// goes unmetered to a carrier that asked for a record.
#[tokio::test]
async fn a_stream_whose_sealed_reference_differs_from_the_header_is_refused() {
    let (b, runs) = bench().await;
    let ran = runs.load(SeqCst);
    let mut named = stream_of(QUESTION);
    named["x0ne"] = json!({ "reference": hex(&REFERENCE) });
    let t = tokio::time::Instant::now();
    let c = b.ask(&named, Some(&hex(&[0x3d; 32]))).await;
    assert_refused(&c, t.elapsed(), "another reference");
    let counts = &b.td.state.e2e.counts;
    assert_eq!(counts.opened.load(SeqCst), 1);
    assert_eq!(counts.streams.load(SeqCst), 0);
    assert_eq!(runs.load(SeqCst), ran, "the model did not run");

    let (request, opens) = sealed(&b, &named);
    let upper = hex(&REFERENCE).to_uppercase();
    for bad in ["", "3c", upper.as_str(), &format!("{}00", hex(&REFERENCE))] {
        let t = tokio::time::Instant::now();
        let (status, headers, body) = b.post(request.clone(), Some(bad)).await;
        let c = Carried {
            status,
            headers,
            body,
            opens: sealed(&b, &named).1,
        };
        assert_refused(&c, t.elapsed(), bad);
    }
    assert_eq!(counts.opened.load(SeqCst), 1, "opened under no reference");
    let (status, headers, body) = b.post(request, Some(&hex(&REFERENCE))).await;
    let c = Carried {
        status,
        headers,
        body,
        opens,
    };
    let read = c.metered();
    assert!(!b.billed(&read).is_zero());
    let (_, content) = c.opened(&read.chunks);
    let answer = serde_json::to_vec(&receipt_of(&content).unwrap()).unwrap();
    assert_eq!(usage::matches_answer(&b.billed(&read), &answer), Ok(()));
}

/// A referenced stream that finds the model taken is the busy 503 any
/// request gets, in clear and at once: not a metered stream, no record, the
/// request not opened. The same bytes, under the same reference, are
/// answered once the model is free. A failure is a refusal taken for a
/// stream billed zero, or a reference spent on a request nothing opened.
#[tokio::test]
async fn a_busy_referenced_stream_has_no_record_and_may_be_sent_again() {
    let (b, runs) = bench().await;
    let ran = runs.load(SeqCst);
    let (first, _) = sealed(&b, &stream_of(QUESTION));
    let first = tokio::spawn(b.post(first, None));
    while b.td.state.serving.admission.in_flight() == 0 {
        tokio::task::yield_now().await;
    }
    let (request, opens) = sealed(&b, &stream_of(QUESTION));
    let t = tokio::time::Instant::now();
    let (status, headers, body) = b.post(request.clone(), Some(&hex(&REFERENCE))).await;
    assert_eq!(t.elapsed(), Duration::ZERO);
    assert_busy_answer(status, &headers, &body, "a referenced stream");
    let ctype = headers.get(header::CONTENT_TYPE).unwrap();
    assert_eq!(ctype, "application/json");
    assert!(headers.get(usage::RECORD_HEADER).is_none());

    assert_eq!(first.await.unwrap().0, 200);
    tokio::time::sleep(Duration::from_millis(100)).await;
    let (status, headers, body) = b.post(request, Some(&hex(&REFERENCE))).await;
    let c = Carried {
        status,
        headers,
        body,
        opens,
    };
    let read = c.metered();
    assert!(!b.billed(&read).is_zero());
    let (_, content) = c.opened(&read.chunks);
    assert!(receipt_of(&content).is_some());
    assert_eq!(runs.load(SeqCst), ran + 2);
}

/// SECURITY: what a carrier reads of a metered stream in clear is a type and
/// a length a frame, and the record. The first follow the count of chunks
/// alone; the record holds the two counts, the model, the session key, the
/// reference and the receipt's digest. No word of the question or of the
/// answer is there, coded or not. A failure is a carrier that reads its
/// callers.
#[tokio::test]
async fn no_byte_of_the_question_or_the_answer_is_in_a_frame_head_or_a_record() {
    use base64::Engine as _;
    let (b, _) = bench().await;
    let mut heads = Vec::new();
    for (question, answer) in [
        (QUESTION, ANSWER.to_string()),
        (LONG_QUESTION, long_answer()),
    ] {
        let c = b.ask(&stream_of(question), Some(&hex(&REFERENCE))).await;
        let read = c.metered();
        let billed = b.billed(&read);
        let signed = base64::engine::general_purpose::STANDARD
            .decode(&read.record)
            .unwrap();
        let (_, content) = opened(c.opens, &read.chunks);
        let x0ne = serde_json::to_vec(&receipt_of(&content).unwrap()).unwrap();
        // The 136 bytes the TD signed, each of them said.
        let key = *b.client.key().session_pubkey();
        let expected = [
            &billed.prompt_tokens.to_be_bytes()[..],
            &billed.completion_tokens.to_be_bytes()[..],
            &crate::cloud_config::hex_array::<32>(&b.digest).unwrap()[..],
            &key[..],
            &REFERENCE[..],
            &usage::UsageRecord::of_answer(&x0ne, key, REFERENCE)
                .unwrap()
                .receipt_sha256[..],
        ]
        .concat();
        assert_eq!(signed[..136], expected);
        for text in [question, answer.as_str()] {
            for word in text.split_whitespace().filter(|w| w.len() > 3) {
                assert!(!contains(&read.clear, word.as_bytes()), "{word}");
                assert!(!contains(&signed, word.as_bytes()), "{word}");
                assert!(!contains(&c.body, word.as_bytes()), "{word}");
            }
        }
        // The heads: the clear bytes less the record's 268.
        let at = 15 * 5 + 5;
        heads.push([&read.clear[..at], &read.clear[at + 268..]].concat());
    }
    assert_eq!(heads[0], heads[1], "a head follows the answer");
}
