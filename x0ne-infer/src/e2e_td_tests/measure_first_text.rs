//! A measure, not a check: when a caller of the sealed path has its first
//! byte, its first text and its verified answer, from the whole answer and
//! from the stream, each as its carrier meters it. Qwen3-0.6B on CPU behind
//! the TD's own routes, on synthetic TDX evidence, over loopback. Ignored; run
//! alone, release, by `X0NE_E2E_MEASURE=20 make e2e-local` or as
//! `cargo test --release -p x0ne-infer --lib -- --ignored --nocapture
//! --test-threads=1 measure_qwen3_first_text_whole_against_stream`, with
//! `X0NE_E2E_QWEN3_DIR`.
//!
//! Three arms: A, the whole answer with a usage reference; B, the stream
//! without one; C, the stream with one. For each length, one triplet thrown
//! away, then `X0NE_E2E_MEASURE` of them (20 by default), the arm that goes
//! first changing with each. A TD that refuses C answers it 400: its runs say
//! so, and the measure goes on. Every line of it is `measure ` and one JSON
//! object, of numbers, never of a word of the answer: `setup` (load, round
//! trips), `run` (one request), `summary` (median and 90th percentile of an
//! arm at a length), `record` (what the usage record costs the TD). Times
//! are milliseconds since the request left on a connection already open.

use super::*;
use x0ne_sdk::metered::{self, Demux, Frame, MEDIA_TYPE_METERED};
use x0ne_sdk::usage::{self, UsageRecord};

/// Long enough an answer for the longest length: the model is cut there.
const LONG: &str = "Write a long story, two thousand words at least, about a lighthouse keeper \
    and the ship that comes back every winter. Describe every scene in detail.";

const LENGTHS: [usize; 3] = [1, 64, 256];

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    /// The whole answer, its usage record in a header.
    Whole,
    /// The stream nobody meters.
    Stream,
    /// The stream with its usage record in a frame.
    Metered,
}

impl Arm {
    const ALL: [Self; 3] = [Self::Whole, Self::Stream, Self::Metered];

    fn letter(self) -> &'static str {
        match self {
            Self::Whole => "A",
            Self::Stream => "B",
            Self::Metered => "C",
        }
    }
}

/// One request, as its caller saw it. `None` for what a refusal has not.
struct Run {
    status: u16,
    /// The answer's head.
    head: Duration,
    /// The body's first byte.
    octet: Duration,
    /// The first text the caller could show.
    text: Option<Duration>,
    /// The body's last byte.
    last: Duration,
    /// The answer checked, its receipt and its record, if any, with it.
    end: Duration,
    bytes: usize,
    chunks: Option<u64>,
    counts: Option<(u64, u64)>,
    /// The answer's `x0ne` block, of a whole answer.
    x0ne: Option<Value>,
}

fn millis(d: Duration) -> f64 {
    (d.as_secs_f64() * 1e6).round() / 1e3
}

fn say(line: &Value) {
    println!("measure {line}");
}

/// The median and the 90th percentile (nearest rank) of `v`, sorted here.
fn middle_and_p90(mut v: Vec<f64>) -> Value {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        return Value::Null;
    }
    let median = f64::midpoint(v[(n - 1) / 2], v[n / 2]);
    json!({ "median": median, "p90": v[(9 * n).div_ceil(10) - 1], "max": v[n - 1] })
}

fn asked(arm: Arm, tokens: usize) -> Vec<u8> {
    let mut body = json!({
        "messages": [{ "role": "user", "content": LONG }],
        "temperature": 0,
        "max_tokens": tokens,
    });
    if arm != Arm::Whole {
        body["stream"] = json!(true);
    }
    serde_json::to_vec(&body).unwrap()
}

/// The two counts the receipt signed.
fn counts_of(signed: &Value) -> (u64, u64) {
    let of = |name: &str| signed[name].as_u64().expect("a signed count");
    (of("prompt_tokens"), of("completion_tokens"))
}

/// The record `value` checked as its carrier checks it, and against the
/// counts the caller's receipt signed.
fn billed(value: &str, client: &Client, reference: &[u8; 32], counts: (u64, u64)) -> UsageRecord {
    let key = client.key().session_pubkey();
    let record = usage::check(value, key, reference, Some(&catalog_digest())).expect("the record");
    let of = (record.prompt_tokens, record.completion_tokens);
    assert_eq!((u64::from(of.0), u64::from(of.1)), counts);
    record
}

/// A connection to the TD as the relay holds one: opened to the TD itself,
/// small writes sent at once, one answer already read on it. Through the
/// lab's recording forwarder, whose sockets keep Nagle's delay, a stream's
/// first chunk came 80 ms late (2026-12-23).
async fn connected(td: &Td) -> Send1 {
    let tcp = tokio::net::TcpStream::connect(&td.endpoint).await.unwrap();
    tcp.set_nodelay(true).unwrap();
    let mut send = mtls_on(tcp, &td.carrier_tls).await;
    let r = request(&mut send, "GET", "/v2/ready", None, vec![]).await;
    assert_eq!(r.status, 200);
    send
}

/// `arm`'s question of `tokens` tokens sealed by `client`, sent to the TD as
/// its carrier does, read as it comes and opened at once.
async fn one(td: &Td, client: &Client, arm: Arm, tokens: usize) -> Run {
    use hyper::body::Body as _;
    let body = asked(arm, tokens);
    let reference = test_random();
    let (ctype, request, mut whole, mut stream) = if arm == Arm::Whole {
        let (request, pending) = client.seal_chat(&body, &test_random(), now()).unwrap();
        (ohttp::MEDIA_TYPE_REQUEST, request, Some(pending), None)
    } else {
        let sealed = client.seal_chat_stream(&body, &test_random(), now());
        let (request, pending) = sealed.unwrap();
        let ctype = ohttp::MEDIA_TYPE_CHUNKED_REQUEST;
        (ctype, request, None, Some(pending))
    };
    let mut post = axum::http::Request::builder()
        .method("POST")
        .uri("/v2/e2e/chat")
        .header(header::HOST, "td")
        .header(header::CONTENT_TYPE, ctype);
    if arm != Arm::Stream {
        post = post.header(usage::REFERENCE_HEADER, hex(&reference));
    }
    let request = post.body(axum::body::Body::from(request)).unwrap();
    let mut send = connected(td).await;
    send.ready().await.unwrap();

    let left = Instant::now();
    let answer = send.send_request(request).await.unwrap();
    let head = left.elapsed();
    let (status, headers) = (answer.status().as_u16(), answer.headers().clone());
    let metered = arm == Arm::Metered && status == 200;
    if metered {
        assert_eq!(headers[header::CONTENT_TYPE], MEDIA_TYPE_METERED);
    }
    let mut demux = Demux::new();
    let (mut octet, mut text, mut last) = (None, None, Duration::ZERO);
    let (mut held, mut bytes, mut record) = (Vec::new(), 0, None);
    let mut incoming = Box::pin(answer.into_body());
    while let Some(frame) = std::future::poll_fn(|cx| incoming.as_mut().poll_frame(cx)).await {
        let Ok(data) = frame.unwrap().into_data() else {
            continue;
        };
        last = left.elapsed();
        octet.get_or_insert(last);
        bytes += data.len();
        let mut chunks = Vec::new();
        if metered {
            for frame in demux.push(&data).unwrap() {
                match frame {
                    Frame::Ohttp(chunk) => chunks.push(chunk),
                    Frame::Record(value) => record = Some(value),
                }
            }
        } else {
            chunks.push(data.to_vec());
        }
        match &mut stream {
            Some(pending) if status == 200 => {
                for chunk in &chunks {
                    if !pending.push(chunk).unwrap().is_empty() {
                        text.get_or_insert(left.elapsed());
                    }
                }
            }
            _ => held.extend(chunks.concat()),
        }
    }
    let mut run = Run {
        status,
        head,
        octet: octet.expect("a body"),
        text,
        last,
        end: last,
        bytes,
        chunks: None,
        counts: None,
        x0ne: None,
    };
    if status != 200 {
        assert!(arm == Arm::Metered, "{} refused: {status}", arm.letter());
        run.end = left.elapsed();
        return run;
    }
    if let Some(pending) = whole.take() {
        let opened = pending.open_verified(&held, &catalog_digest(), now());
        let (answer, checked) = opened.expect("the answer opens and its receipt checks");
        let counts = counts_of(&checked.expect("a receipt").signed);
        let value = headers[usage::RECORD_HEADER].to_str().unwrap();
        let record = billed(value, client, &reference, counts);
        usage::matches_answer(&record, &answer.body).unwrap();
        run.end = left.elapsed();
        run.text = Some(run.end);
        run.counts = Some(counts);
        let answer: Value = serde_json::from_slice(&answer.body).unwrap();
        run.x0ne = Some(answer["x0ne"].clone());
        return run;
    }
    if metered {
        demux.end().unwrap();
    }
    let finished = stream.take().unwrap().finish(&catalog_digest(), now());
    let (answer, checked) = finished.expect("the stream ends on a receipt that checks");
    let counts = counts_of(&checked.expect("a receipt").signed);
    if metered {
        billed(&record.expect("a record"), client, &reference, counts);
    }
    run.end = left.elapsed();
    if run.text.is_none() && !answer.final_deltas.is_empty() {
        run.text = Some(run.end);
    }
    run.chunks = Some(answer.chunks);
    run.counts = Some(counts);
    run
}

/// The round trips of a small answer on one connection to the TD.
async fn round_trips(td: &Td) -> Vec<f64> {
    let mut send = connected(td).await;
    let mut took = Vec::new();
    for _ in 0..21 {
        let left = Instant::now();
        let r = request(&mut send, "GET", "/v2/ready", None, vec![]).await;
        took.push(millis(left.elapsed()));
        assert_eq!(r.status, 200);
    }
    took.split_off(1)
}

/// What a metered stream's last write costs the TD beside the same stream
/// unmetered, by the steps its record takes (`e2e_gateway::Usage`,
/// `e2e_stream`): `x0ne`, a real answer's block, read and digested, the
/// record signed and framed. 100 of them, 5 ms apart, on a runtime's thread.
async fn cost_of_records(x0ne: &Value) -> Value {
    let x0ne = x0ne.to_string();
    let identity = SessionIdentity::generate(test_random(), test_random());
    let mut took = Vec::new();
    for _ in 0..100 {
        tokio::time::sleep(Duration::from_millis(5)).await;
        let reference = test_random();
        let at = Instant::now();
        let answer = format!("{{\"x0ne\":{x0ne}}}");
        let key = identity.public_key().to_bytes();
        let record = UsageRecord::of_answer(answer.as_bytes(), key, reference).expect("a receipt");
        let body = record.body();
        let value = usage::header_value(&body, &identity.sign_usage(&body).to_bytes());
        let frame = metered::record_frame(&value).unwrap();
        took.push(millis(at.elapsed()));
        assert_eq!(frame.len(), metered::RECORD_FRAME_LEN);
    }
    json!({ "kind": "record", "x0ne_bytes": x0ne.len(), "ms": took.clone(),
        "of": middle_and_p90(took) })
}

/// The three arms at each length, one after the other: see the module.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a measure; needs X0NE_E2E_QWEN3_DIR and a release build: X0NE_E2E_MEASURE of scripts/e2e-local.sh"]
async fn measure_qwen3_first_text_whole_against_stream() {
    let dir = std::env::var("X0NE_E2E_QWEN3_DIR").expect("X0NE_E2E_QWEN3_DIR");
    let triplets = std::env::var("X0NE_E2E_MEASURE").map_or(20, |n| {
        n.parse::<usize>()
            .expect("X0NE_E2E_MEASURE: how many triplets")
    });
    let lab = Lab::new().await;
    let spec = Spec {
        td: lab.honest(),
        gpu: false,
        model: Arc::new(move |key| qwen3(&dir, key)),
        max_completion_tokens: LENGTHS[2],
        quote_limits: cloud_serve::QuoteLimits::default(),
    };
    let td = start_td(&lab, spec).await;
    let loading = Instant::now();
    release_and_wait(&td).await;
    let loaded = millis(loading.elapsed());
    let carrier = Carrier::start(&lab, &td).await;
    let client = Caller::of(&carrier)
        .verified(&lab.policy(&lab.honest()))
        .await
        .expect("the honest TD's key verifies");
    // libtest leaves its own line open.
    println!();
    let trips = round_trips(&td).await;
    say(
        &json!({ "kind": "setup", "loaded_ms": loaded, "triplets": triplets,
        "round_trip_ms": trips.clone(), "round_trip": middle_and_p90(trips) }),
    );

    let mut block = None;
    for tokens in LENGTHS {
        let mut kept: Vec<(Arm, Run)> = Vec::new();
        for triplet in 0..=triplets {
            for place in 0..Arm::ALL.len() {
                let arm = Arm::ALL[(triplet + place) % Arm::ALL.len()];
                let run = one(&td, &client, arm, tokens).await;
                if let Some((_, completion)) = run.counts {
                    assert_eq!(completion, tokens as u64, "the model stopped by itself");
                }
                say(
                    &json!({ "kind": "run", "tokens": tokens, "triplet": triplet,
                    "thrown_away": triplet == 0, "place": place, "arm": arm.letter(),
                    "status": run.status, "head_ms": millis(run.head), "octet_ms": millis(run.octet),
                    "text_ms": run.text.map(millis), "last_ms": millis(run.last),
                    "end_ms": millis(run.end), "bytes": run.bytes, "chunks": run.chunks,
                    "counts": run.counts }),
                );
                block = run.x0ne.clone().or(block);
                if triplet > 0 {
                    kept.push((arm, run));
                }
            }
        }
        for arm in Arm::ALL {
            let of = |time: &dyn Fn(&Run) -> Option<Duration>| {
                let runs = kept.iter().filter(|(a, _)| *a == arm);
                middle_and_p90(runs.filter_map(|(_, r)| time(r)).map(millis).collect())
            };
            let runs = kept.iter().filter(|(a, _)| *a == arm);
            let served = runs.filter(|(_, r)| r.counts.is_some()).count();
            say(
                &json!({ "kind": "summary", "tokens": tokens, "arm": arm.letter(),
                "served": served, "octet_ms": of(&|r| Some(r.octet)), "text_ms": of(&|r| r.text),
                "last_ms": of(&|r| Some(r.last)), "end_ms": of(&|r| Some(r.end)) }),
            );
        }
    }
    say(&cost_of_records(&block.expect("a whole answer's block")).await);
}
