//! The sealed stream a carrier meters, through the relay: asked with
//! `x0ne-usage-reference` on a chunked request of `POST /v2/e2e/chat`,
//! answered in the frames of `x0ne_sdk::metered`. What the caller read is
//! judged as its carrier does ([`x0ne_sdk::usage::check`] under the attested
//! key), then opened as the caller's SDK opens it.

use super::*;
use crate::local_api::{SEALED_STREAM_CLIENT_GONE, SEALED_STREAM_TOO_LARGE};
use x0ne_sdk::metered::{Demux, Frame, MEDIA_TYPE_METERED};
use x0ne_sdk::ohttp::{MEDIA_TYPE_CHUNKED_REQUEST, MEDIA_TYPE_CHUNKED_RESPONSE};
use x0ne_sdk::usage::{self, REFERENCE_HEADER};

const REFERENCE: [u8; 32] = [0x3c; 32];
const ASKED: &str = "which tram stops at Perrache after midnight";

/// A layer over the TD's sealed route: `change` may change a request on its
/// way in, and answer in the TD's place.
fn at_the_route(
    change: impl Fn(&mut axum::extract::Request) -> Option<axum::response::Response>
        + Send
        + Sync
        + 'static,
) -> Box<dyn FnOnce(axum::Router) -> axum::Router + Send> {
    let change = Arc::new(change);
    Box::new(move |app| {
        app.layer(axum::middleware::from_fn(
            move |mut req: axum::extract::Request, next: axum::middleware::Next| {
                let change = change.clone();
                async move {
                    if req.uri().path() == "/v2/e2e/chat" {
                        if let Some(answer) = change(&mut req) {
                            return answer;
                        }
                    }
                    next.run(req).await
                }
            },
        ))
    })
}

/// A session up on a TD behind `layer`, its caller, and the caller's client.
async fn up_behind(
    lab: &Lab,
    layer: Box<dyn FnOnce(axum::Router) -> axum::Router + Send>,
) -> (Up, SealedCaller, x0ne_sdk::e2e::Client) {
    let opts = TdOpts {
        wrap_app: Some(layer),
        ..TdOpts::default()
    };
    let up = bring_up_on(lab, "cpu", lab.env(), opts, false).await;
    let caller = SealedCaller::of(&up, Exchanges::default());
    let client = caller
        .verified(&sdk_policy(lab))
        .await
        .expect("the TD's key, verified by the caller");
    (up, caller, client)
}

fn question() -> Vec<u8> {
    let messages = json!([{ "role": "user", "content": ASKED }]);
    serde_json::to_vec(&json!({ "stream": true, "messages": messages })).unwrap()
}

/// `sealed` POSTed to the relay as a chunked request, its body unread.
async fn post(
    caller: &SealedCaller,
    sealed: Vec<u8>,
    reference: Option<&str>,
) -> reqwest::Response {
    let mut post = http()
        .post(format!("{}/v2/e2e/chat", caller.base))
        .bearer_auth(&caller.bearer)
        .header("content-type", MEDIA_TYPE_CHUNKED_REQUEST);
    if let Some(reference) = reference {
        post = post.header(REFERENCE_HEADER, reference);
    }
    post.body(sealed).send().await.unwrap()
}

fn type_of(resp: &reqwest::Response) -> String {
    let ctype = resp.headers().get("content-type");
    ctype.map_or("", |v| v.to_str().unwrap()).to_string()
}

/// A metered body: its record, and its chunks one after the other.
fn read(body: &[u8]) -> (String, Vec<u8>) {
    let mut demux = Demux::new();
    let frames = demux.push(body).expect("metered frames");
    demux.end().expect("a whole metered body");
    let (mut record, mut chunks) = (None, Vec::new());
    for frame in frames {
        match frame {
            Frame::Ohttp(chunk) => chunks.extend(chunk),
            Frame::Record(value) => record = Some(value),
        }
    }
    (record.expect("a record"), chunks)
}

/// The relay refuses the TD's answer: 502 to the caller, and the session
/// ends in a refusal, 65.
async fn assert_refused_with_65(mut up: Up, resp: reqwest::Response, what: &str) {
    let status = resp.status().as_u16();
    let said = resp.text().await.unwrap();
    assert_eq!(status, 502, "{what}: {said}");
    let said: Value = serde_json::from_str(&said).unwrap();
    assert_eq!(said["error"]["code"], "stream_protocol", "{what}: {said}");
    let event = up.relay.next_outcome().await;
    assert_eq!(
        (&event["event"], &event["code"]),
        (&json!("refused"), &json!(65)),
        "{what}: {event}"
    );
    assert_eq!(up.relay.exit().await, 65, "{what}");
}

/// SECURITY: a referenced stream crosses the relay unchanged. The caller
/// reads the very bytes the TD wrote, under the TD's metered type; the
/// first of them while the TD still writes; the record in them checks under
/// the attested key for the reference sent, and names the counts of the
/// receipt the caller's SDK opens in the last chunk, which signs that
/// reference. No byte of the question or the answer is in what the relay
/// held. A failure is a record made, moved or held back by a carrier, or a
/// stream billed for another.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_relay_carries_a_referenced_stream_unchanged() {
    let lab = Lab::new().await;
    let (seen, left) = (Exchanges::default(), Frames::default());
    let layer = recording_e2e_frames(seen.clone(), left.clone());
    let (up, caller, client) = up_behind(&lab, layer).await;
    let sealed = client.seal_chat_stream(&question(), &test_random(), now());
    let (request, mut pending) = sealed.unwrap();
    let mut resp = post(&caller, request, Some(&hex(&REFERENCE))).await;
    assert_eq!(resp.status().as_u16(), 200);
    assert_eq!(type_of(&resp), MEDIA_TYPE_METERED);
    assert!(resp.headers().get(usage::RECORD_HEADER).is_none());
    let mut body = resp.chunk().await.unwrap().expect("a first frame").to_vec();
    let written = left.lock().unwrap().len();
    assert!(
        written < 16,
        "held back: the TD had written {written} frames"
    );
    while let Some(chunk) = resp.chunk().await.unwrap() {
        body.extend_from_slice(&chunk);
    }

    let seen = seen.lock().unwrap().clone();
    let of = |label: &str| -> Vec<u8> {
        let frames = seen.iter().filter(|(l, _)| l == label);
        frames.flat_map(|(_, b)| b.clone()).collect()
    };
    assert!(body == of("td->relay /v2/e2e/chat"), "not the TD's bytes");
    for held in [&body, &of("relay->td /v2/e2e/chat")] {
        assert!(!held.windows(8).any(|w| w == b"Perrache"));
    }

    let (record, chunks) = read(&body);
    let key = client.key().session_pubkey();
    let billed = usage::check(&record, key, &REFERENCE, Some(&digest())).expect("the record");
    pending
        .push(&chunks)
        .expect("the chunks as the TD sealed them");
    let finished = pending.finish(&digest(), now());
    let (answer, checked) = finished.expect("the final receipt checks");
    assert_eq!(answer.status, 200, "{answer:?}");
    let checked = checked.expect("a receipt");
    assert!(checked.text.contains("Perrache"), "{}", checked.text);
    let signed = &checked.signed;
    assert_eq!(signed["reference_hex"], hex(&REFERENCE).as_str());
    let counts = [billed.prompt_tokens, billed.completion_tokens];
    assert_eq!(signed["prompt_tokens"], counts[0]);
    assert_eq!(signed["completion_tokens"], counts[1]);

    let status = relay_status(&up).await;
    assert_eq!(status["sealed_streams"]["carried"], 1, "{status}");
    assert_eq!(status["sealed_streams"]["cut"], json!({}), "{status}");
    stop(up).await;
}

/// SECURITY: a caller that sent no reference is never handed a metered
/// stream, whose frames its SDK cannot read and whose record names a
/// reference it did not choose: here the host's, added on the way to the
/// TD. The relay stops the session, 65.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_relay_refuses_a_metered_answer_it_did_not_ask_for_with_65() {
    let lab = Lab::new().await.short_tick();
    let adds = at_the_route(|req| {
        let reference = hex(&REFERENCE).parse().unwrap();
        req.headers_mut().insert(REFERENCE_HEADER, reference);
        None
    });
    let (up, caller, client) = up_behind(&lab, adds).await;
    let sealed = client.seal_chat_stream(&question(), &test_random(), now());
    let resp = post(&caller, sealed.unwrap().0, None).await;
    assert_refused_with_65(up, resp, "a metered answer").await;
}

/// SECURITY: a referenced stream answered without its frames, here by a TD
/// that never saw the reference, reaches no caller: a carrier would hand
/// out an answer no record bills. The relay stops the session, 65.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_relay_refuses_an_unmetered_answer_to_a_referenced_stream_with_65() {
    let lab = Lab::new().await.short_tick();
    let drops = at_the_route(|req| {
        req.headers_mut().remove(REFERENCE_HEADER);
        None
    });
    let (up, caller, client) = up_behind(&lab, drops).await;
    let sealed = client.seal_chat_stream(&question(), &test_random(), now());
    let resp = post(&caller, sealed.unwrap().0, Some(&hex(&REFERENCE))).await;
    assert_refused_with_65(up, resp, "an unmetered answer").await;
}

/// SECURITY: a stream is held to the bytes its cadence allows, its frames
/// and its record counted when it is metered and only then. A metered body
/// of the most bytes is carried whole; one byte more, or an unmetered body
/// one byte past its own bound, is cut, named, and the session stops, 65.
/// A failure is a full stream cut, or a host given room for bytes nobody
/// asked for.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_relay_bounds_a_metered_stream_by_its_frames() {
    let cadence = x0ne_sdk::attest::E2eStream::DEFAULT;
    let metered = x0ne_sdk::metered::max_metered_wire_bytes(&cadence);
    let plain = x0ne_sdk::sealed_stream::max_wire_bytes(&cadence);
    assert!(plain < metered);
    for (what, ctype, reference, bytes, whole) in [
        ("the most, metered", MEDIA_TYPE_METERED, true, metered, true),
        (
            "over, metered",
            MEDIA_TYPE_METERED,
            true,
            metered + 1,
            false,
        ),
        (
            "over, plain",
            MEDIA_TYPE_CHUNKED_RESPONSE,
            false,
            plain + 1,
            false,
        ),
    ] {
        let lab = Lab::new().await.short_tick();
        let stands_in = at_the_route(move |_| {
            use axum::response::IntoResponse as _;
            Some(([("content-type", ctype)], vec![7u8; bytes]).into_response())
        });
        let (mut up, caller, client) = up_behind(&lab, stands_in).await;
        let sealed = client.seal_chat_stream(&question(), &test_random(), now());
        let reference = reference.then(|| hex(&REFERENCE));
        let resp = post(&caller, sealed.unwrap().0, reference.as_deref()).await;
        assert_eq!(resp.status().as_u16(), 200, "{what}");
        assert_eq!(type_of(&resp), ctype, "{what}");
        let read = resp.bytes().await;
        if whole {
            assert_eq!(read.expect("carried whole").len(), bytes, "{what}");
            stop(up).await;
            continue;
        }
        assert!(read.is_err(), "{what}: read whole");
        let event = up.relay.next_outcome().await;
        assert_eq!(event["code"], 65, "{what}: {event}");
        let named = event.to_string();
        assert!(named.contains(SEALED_STREAM_TOO_LARGE), "{what}: {named}");
        assert_eq!(up.relay.exit().await, 65, "{what}");
    }
}

/// A referenced stream the TD answers busy is sent again as it came: the
/// same bytes, the same reference, and the caller reads one metered answer.
/// A failure is a stream sent again without its reference, which the relay
/// then refuses, or billed under another.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_busy_referenced_stream_is_sent_again_with_its_reference() {
    let lab = Lab::new().await.short_tick();
    let sent: Arc<std::sync::Mutex<Vec<Option<String>>>> = Arc::default();
    let noted = sent.clone();
    let busy_twice = at_the_route(move |req| {
        use axum::response::IntoResponse as _;
        let reference = req.headers().get(REFERENCE_HEADER);
        let mut sent = noted.lock().unwrap();
        sent.push(reference.map(|v| v.to_str().unwrap().to_string()));
        (sent.len() < 3).then(|| {
            let status = axum::http::StatusCode::SERVICE_UNAVAILABLE;
            crate::openai::error::ApiError::new(status, "busy")
                .code(crate::server::BUSY_CODE)
                .into_response()
        })
    });
    let (up, caller, client) = up_behind(&lab, busy_twice).await;
    let sealed = client.seal_chat_stream(&question(), &test_random(), now());
    let (request, mut pending) = sealed.unwrap();
    let resp = post(&caller, request, Some(&hex(&REFERENCE))).await;
    assert_eq!(resp.status().as_u16(), 200);
    let (record, chunks) = read(&resp.bytes().await.unwrap());
    let sent = sent.lock().unwrap().clone();
    assert_eq!(sent, vec![Some(hex(&REFERENCE)); 3]);
    let key = client.key().session_pubkey();
    let billed = usage::check(&record, key, &REFERENCE, Some(&digest())).expect("the record");
    assert!(!billed.is_zero());
    pending.push(&chunks).unwrap();
    pending
        .finish(&digest(), now())
        .expect("the bytes sealed once");
    stop(up).await;
}

/// What is not a reference is refused on a stream as on a whole request:
/// 400, before the TD, in words that hold for both.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn what_is_not_a_reference_never_leaves_the_relay_on_a_stream() {
    let lab = Lab::new().await.short_tick();
    let came = Arc::new(AtomicUsize::new(0));
    let counted = came.clone();
    let counts = at_the_route(move |_| {
        counted.fetch_add(1, SeqCst);
        None
    });
    let (up, caller, client) = up_behind(&lab, counts).await;
    let good = hex(&REFERENCE);
    for bad in ["", "not-a-reference", &good[1..], &good.to_uppercase()] {
        let sealed = client.seal_chat_stream(&question(), &test_random(), now());
        let resp = post(&caller, sealed.unwrap().0, Some(bad)).await;
        assert_eq!(resp.status().as_u16(), 400, "{bad:?}");
        let said: Value = resp.json().await.unwrap();
        let said = said["error"]["message"].as_str().unwrap();
        assert_eq!(
            said,
            format!("{REFERENCE_HEADER} is 64 lowercase hex digits")
        );
    }
    assert_eq!(came.load(SeqCst), 0, "refused before the TD");
    stop(up).await;
}

/// A caller that leaves a referenced stream still cancels it at the TD, as
/// one that leaves any stream: its model writes no further word, and the
/// next stream is served. A carrier that bills an answer left half read
/// reads it to its end itself. A failure is a turn held for nobody.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_that_leaves_still_cancels_the_td() {
    let lab = Lab::new().await.short_tick();
    let hold = Latch::default();
    let _open = hold.guard();
    let words = Words {
        hold: Some(hold.clone()),
        ..Words::default()
    };
    let at_the_td = AtTheTd::default();
    let opts = TdOpts {
        wrap_app: Some(at_the_td.layer()),
        ..TdOpts::default()
    };
    let up = bring_up_words(&lab, &words, opts, false).await;
    let caller = SealedCaller::of(&up, Exchanges::default());
    let verified = caller.verified(&sdk_policy(&lab)).await;
    let client = verified.expect("the TD's key, verified by the caller");
    let reference = hex(&REFERENCE);
    let ask = || {
        let sealed = client.seal_chat_stream(&question(), &test_random(), now());
        post(&caller, sealed.unwrap().0, Some(&reference))
    };
    let mut resp = ask().await;
    assert_eq!(resp.status().as_u16(), 200);
    assert!(resp.chunk().await.unwrap().is_some());
    let in_flight = || at_the_td.in_flight.load(SeqCst);
    eventually("a first word", || words.steps.load(SeqCst) == 1).await;
    assert_eq!((in_flight(), words.ended.load(SeqCst)), (1, 0));
    drop(resp);
    eventually("the TD's body dropped", || in_flight() == 0).await;
    hold.open();
    eventually("the generation ended", || words.ended.load(SeqCst) == 1).await;
    let steps = words.steps.load(SeqCst);
    assert!(steps <= 2, "{steps} words, one of them past the caller");
    let status = relay_status(&up).await;
    assert_eq!(
        status["sealed_streams"]["cut"][SEALED_STREAM_CLIENT_GONE], 1,
        "{status}"
    );
    assert_eq!(status["state"], "serving", "{status}");
    let next = ask().await;
    assert_eq!(next.status().as_u16(), 200);
    let (record, _) = read(&next.bytes().await.unwrap());
    let key = client.key().session_pubkey();
    assert!(!usage::check(&record, key, &REFERENCE, None)
        .unwrap()
        .is_zero());
    stop(up).await;
}
