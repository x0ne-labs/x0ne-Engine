//! The caller's reader of a metered stream (`metered.rs`): the stream of
//! the tests above in its frames, its usage record checked at `finish`.
//! Every way a carrier or a wrong TD can bend the frames or the record is
//! refused, each by the check that finds it.

use super::*;
use x0ne_sdk::e2e::E2eError;
use x0ne_sdk::metered::{self, FRAME_HEAD, MEDIA_TYPE_METERED, RECORD_FRAME_LEN};
use x0ne_sdk::usage::{self, UsageRecord};

const REFERENCE: [u8; 32] = [0x3c; 32];
const TEXT: &str = "Hello, world";
/// Frames before the record in a stream of [`MIN_CHUNKS`].
const BEFORE: usize = MIN_CHUNKS as usize - 1;

fn session_key() -> [u8; 32] {
    session().verifying_key().to_bytes()
}

/// A reader that asked for a metered stream, and the TD's writer.
fn metered_exchange() -> (PendingStream, ohttp::ChunkedResponseWriter) {
    let (p, w) = exchange(L);
    (p.metered_for_tests(REFERENCE), w)
}

/// The final event over `text`, its receipt signing what a TD signs of a
/// metered stream: its counts and the reference. `f` bends the payload.
fn last_metered(text: &str, f: &dyn Fn(&mut Value)) -> Value {
    last_event_for(text, &session(), "stop", &|p| {
        p["prompt_tokens"] = json!(17);
        p["completion_tokens"] = json!(4);
        p["reference_hex"] = json!(hex(&REFERENCE));
        f(p);
    })
}

/// The record of the answer that ends on `event`, as the TD builds it.
fn record_beside(event: &Value) -> UsageRecord {
    let event = serde_json::to_vec(event).unwrap();
    UsageRecord::of_answer(&event, session_key(), REFERENCE).unwrap()
}

fn zero() -> UsageRecord {
    // The model is DIGEST's.
    UsageRecord::zero([0x42; 32], session_key(), REFERENCE)
}

fn signed_by(record: &UsageRecord, signer: &SigningKey) -> String {
    let body = record.body();
    usage::header_value(&body, &signer.sign(&usage::message(&body)).to_bytes())
}

fn signed(record: &UsageRecord) -> String {
    signed_by(record, &session())
}

/// `chunks` and `record` in the frames a TD writes: the record in the last
/// place but one.
fn framed(chunks: &[Vec<u8>], record: &str) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = chunks
        .iter()
        .map(|c| metered::ohttp_frame(c).unwrap())
        .collect();
    out.insert(out.len() - 1, metered::record_frame(record).unwrap());
    out
}

/// The chunks of an answer of [`TEXT`] that ends on `event`.
fn chunks_ending(w: ohttp::ChunkedResponseWriter, event: &Value) -> Vec<Vec<u8>> {
    let mut tail = sse(event);
    tail.extend_from_slice(b"data: [DONE]\n\n");
    let events = answer_events(&["Hel", "lo", ", world"]);
    let pts = plaintexts(L, 200, "text/event-stream", &events, &tail, MIN_CHUNKS);
    sealed(&mut Some(w), &pts)
}

/// A metered answer of [`TEXT`] ending on `event`, with `record`.
fn metered_ending(event: &Value, record: &str) -> (PendingStream, Vec<Vec<u8>>) {
    let (p, w) = metered_exchange();
    let chunks = chunks_ending(w, event);
    (p, framed(&chunks, record))
}

/// The honest one, its record bent by `f` and signed by the session.
fn metered_with(f: &dyn Fn(&mut UsageRecord)) -> (PendingStream, Vec<Vec<u8>>) {
    let event = last_metered(TEXT, &|_| {});
    let mut record = record_beside(&event);
    f(&mut record);
    metered_ending(&event, &signed(&record))
}

fn honest() -> (PendingStream, Vec<Vec<u8>>) {
    metered_with(&|_| {})
}

/// Whole streams a TD ends without a receipt: a generation that failed
/// after a delta, and a refusal inside the chunks. `record` goes with them.
fn without_a_receipt(record: &str) -> [(PendingStream, Vec<Vec<u8>>); 2] {
    let (failed, w) = metered_exchange();
    let error = sse(&json!({ "error": { "message": "generation stalled" } }));
    let events = answer_events(&["par"]);
    let pts = plaintexts(L, 200, "text/event-stream", &events, &error, MIN_CHUNKS);
    let failure = framed(&sealed(&mut Some(w), &pts), record);
    let (turned, w) = metered_exchange();
    let body = br#"{"error":{"message":"busy","type":"server_error"}}"#.to_vec();
    let pts = plaintexts(L, 503, "application/json", &[body], b"", MIN_CHUNKS);
    let refusal = framed(&sealed(&mut Some(w), &pts), record);
    [(failed, failure), (turned, refusal)]
}

fn error_of(p: PendingStream, wire: &[Vec<u8>]) -> E2eError {
    match read_all(p, wire) {
        Ok((a, ..)) => panic!("read as whole: {a:?}"),
        Err(e) => e,
    }
}

/// Refused at `finish` by the check of the record named `check`, every
/// byte of the stream taken before.
fn record_refused(what: &str, (mut p, wire): (PendingStream, Vec<Vec<u8>>), check: &str) {
    for piece in &wire {
        p.push(piece).unwrap_or_else(|e| panic!("{what}: {e}"));
    }
    match p.finish(DIGEST, NOW) {
        Err(E2eError::Usage(e)) => assert!(e.starts_with(check), "{what}: {e}"),
        other => panic!("{what}: {other:?}"),
    }
}

/// Refused as a stream, naming the frame.
fn frame_refused(what: &str, p: PendingStream, wire: &[Vec<u8>]) {
    match error_of(p, wire) {
        E2eError::Stream(e) => assert!(e.starts_with("frame: "), "{what}: {e}"),
        other => panic!("{what}: {other}"),
    }
}

#[test]
fn a_metered_stream_finishes_with_its_record_checked() {
    let (_, wire) = honest();
    let all = wire.concat();
    for cut in [1, 7, 1399, 4096, all.len()] {
        let (p, _) = honest();
        let pieces: Vec<Vec<u8>> = all.chunks(cut).map(<[u8]>::to_vec).collect();
        let (a, checked, deltas) = read_all(p, &pieces).unwrap();
        assert_eq!(deltas, ["Hel", "lo", ", world"], "cut in {cut}");
        assert_eq!((a.status, a.text.as_str()), (200, TEXT));
        assert_eq!((a.chunks, a.usage), (MIN_CHUNKS, None));
        assert_eq!(checked.unwrap().text, TEXT);
        assert_eq!(a.x0ne, last_metered(TEXT, &|_| {}).get("x0ne").cloned());
        let record = a.record.unwrap();
        let counts = (record.usage.prompt_tokens, record.usage.completion_tokens);
        assert_eq!(counts, (17, 4));
        assert!(!record.usage.is_zero());
        let read = usage::check(&record.value, &session_key(), &REFERENCE, Some(DIGEST));
        assert_eq!(read, Ok(record.usage));
    }
}

/// A stream that ends without a receipt comes back with the zero record,
/// checked: the caller can show it was billed nothing.
#[test]
fn a_metered_stream_without_a_receipt_finishes_with_the_zero_record() {
    for (p, wire) in without_a_receipt(&signed(&zero())) {
        let (a, checked, _) = read_all(p, &wire).unwrap();
        assert!(checked.is_none() && a.error.is_some());
        assert_eq!(a.x0ne, None);
        let record = a.record.unwrap();
        assert!(record.usage.is_zero());
        assert_eq!(record.usage, zero());
        assert_eq!(record.value, signed(&zero()));
    }
}

/// SECURITY: a record with one bit flipped, in its counts, its model, its
/// key, its reference, its receipt or its signature. A failure is a count
/// the TD did not sign read as signed.
#[test]
fn finish_refuses_an_altered_record() {
    let event = last_metered(TEXT, &|_| {});
    let engine = base64::engine::general_purpose::STANDARD;
    let bytes = engine.decode(signed(&record_beside(&event))).unwrap();
    for at in [0, 3, 7, 8, 39, 40, 72, 103, 104, 135, 136, 199] {
        let mut bent = bytes.clone();
        bent[at] ^= 1;
        let stream = metered_ending(&event, &engine.encode(&bent));
        record_refused(&format!("byte {at}"), stream, "signature: ");
    }
}

/// SECURITY: a record the session signed for another request.
#[test]
fn finish_refuses_a_record_of_another_reference() {
    let stream = metered_with(&|r| r.reference = [0x3d; 32]);
    record_refused("another request's", stream, "reference: ");
    // The receipt of that other request with it: the two agree, and neither
    // is of the reference this question was sealed with.
    let event = last_metered(TEXT, &|p| p["reference_hex"] = json!("3d".repeat(32)));
    let record = UsageRecord {
        reference: [0x3d; 32],
        ..record_beside(&event)
    };
    let both = metered_ending(&event, &signed(&record));
    record_refused("another request's, receipt and all", both, "reference: ");
}

/// SECURITY: the record of another answer, under the same reference: the
/// one bent record a carrier cannot tell, so the caller must.
#[test]
fn finish_refuses_the_record_of_another_stream() {
    let other = record_beside(&last_metered("another answer", &|_| {}));
    let stream = metered_with(&|r| *r = other);
    record_refused(
        "another answer's",
        stream,
        "record: it names another receipt",
    );
}

/// SECURITY: a record another session signed, one that names a key other
/// than its signer's, and one of another model.
#[test]
fn finish_refuses_the_record_of_another_session_or_model() {
    let event = last_metered(TEXT, &|_| {});
    let other = SigningKey::from_bytes(&[6; 32]);
    let mut record = record_beside(&event);
    record.session_pubkey = other.verifying_key().to_bytes();
    let stream = metered_ending(&event, &signed_by(&record, &other));
    record_refused("another session's", stream, "signature: ");
    let stream = metered_with(&|r| r.session_pubkey = other.verifying_key().to_bytes());
    record_refused("another key named", stream, "session key: ");
    let stream = metered_with(&|r| r.model_digest = [0x43; 32]);
    record_refused("another model's", stream, "model: ");
    for (p, wire) in without_a_receipt(&signed(&UsageRecord {
        model_digest: [0x43; 32],
        ..zero()
    })) {
        record_refused("a zero record of another model", (p, wire), "model: ");
    }
}

/// SECURITY: a record that says nothing was served, beside a receipt: the
/// carrier was told not to bill what the caller was answered.
#[test]
fn finish_refuses_a_zero_record_beside_a_receipt() {
    let stream = metered_with(&|r| *r = zero());
    record_refused("zero", stream, "record: it names another receipt");
}

/// SECURITY: counts signed for a stream that ended without a receipt, by
/// its error event or as a refusal. Counts beside an all-zero receipt
/// digest are no zero record either. A failure is a caller billed for an
/// answer it did not get, and not told.
#[test]
fn finish_refuses_a_billing_record_beside_an_error() {
    let served = record_beside(&last_metered(TEXT, &|_| {}));
    let bent = [
        served,
        UsageRecord {
            receipt_sha256: [0; 32],
            ..served
        },
        UsageRecord {
            completion_tokens: 1,
            ..zero()
        },
        UsageRecord {
            receipt_sha256: [1; 32],
            ..zero()
        },
    ];
    for record in bent {
        for stream in without_a_receipt(&signed(&record)) {
            record_refused(&format!("{record:?}"), stream, "record: ");
        }
    }
}

/// SECURITY: the receipt's own digest beside counts it does not sign, and
/// a receipt that does not sign the reference, or signs another.
#[test]
fn finish_refuses_a_record_the_receipt_does_not_bear_out() {
    for f in [
        (|r: &mut UsageRecord| r.prompt_tokens += 1) as fn(&mut UsageRecord),
        |r| r.completion_tokens -= 1,
    ] {
        record_refused("counts", metered_with(&f), "record: its counts");
    }
    for f in [
        (|p: &mut Value| p["reference_hex"] = Value::Null) as fn(&mut Value),
        |p| p["reference_hex"] = json!(hex(&[0x3d; 32])),
    ] {
        let event = last_metered(TEXT, &f);
        let stream = metered_ending(&event, &signed(&record_beside(&event)));
        record_refused("the receipt's reference", stream, "reference: the receipt");
    }
}

/// SECURITY: a gateway that keeps the record to itself, and the stream it
/// would leave: never whole.
#[test]
fn finish_refuses_a_metered_stream_without_its_record() {
    let (p, mut wire) = honest();
    wire.remove(BEFORE);
    frame_refused("no record", p, &wire);
    let (p, wire) = honest();
    frame_refused("no record nor final chunk", p, &wire[..BEFORE]);
}

/// SECURITY: a metered stream cut at a frame's edge, inside a head, inside
/// the record or inside its last chunk never reads as whole.
#[test]
fn a_metered_stream_cut_anywhere_is_refused() {
    let (p, wire) = honest();
    assert!(read_all(p, &wire).is_ok(), "the control");
    let all = wire.concat();
    let edges: Vec<usize> = wire
        .iter()
        .scan(0, |at, c| {
            *at += c.len();
            Some(*at)
        })
        .collect();
    let mut cuts = vec![0, 1, FRAME_HEAD, FRAME_HEAD + 16, all.len() - 1];
    for edge in &edges[..edges.len() - 1] {
        cuts.extend([edge - 1, *edge, edge + 1, edge + FRAME_HEAD, edge + 6]);
    }
    for cut in cuts {
        let (p, _) = honest();
        frame_refused(&format!("cut at {cut}"), p, &[all[..cut].to_vec()]);
    }
    // The last chunk short of 16 bytes, its frame's length made to fit.
    let (p, mut wire) = honest();
    let last = wire.pop().unwrap();
    wire.push(metered::ohttp_frame(&last[FRAME_HEAD..last.len() - 16]).unwrap());
    assert!(read_all(p, &wire).is_err(), "a shorter final chunk");
}

/// SECURITY: two records, a frame after the end, a type that is neither
/// frame, a length out of its bounds, a record out of its place.
#[test]
fn a_metered_stream_out_of_its_order_is_refused() {
    let bend = |what: &str, f: &dyn Fn(&mut Vec<Vec<u8>>)| {
        let (p, mut wire) = honest();
        f(&mut wire);
        frame_refused(what, p, &wire);
    };
    bend("two records", &|w| w.insert(BEFORE, w[BEFORE].clone()));
    bend("a chunk after the end", &|w| w.push(w[1].clone()));
    bend("a record after the end", &|w| w.push(w[BEFORE].clone()));
    bend("a byte after the end", &|w| w.push(vec![0]));
    bend("the record last", &|w| w.swap(BEFORE, BEFORE + 1));
    bend("the record a chunk early", &|w| w.swap(BEFORE - 1, BEFORE));
    bend("an unknown type", &|w| w[2][0] = 2);
    bend("an empty frame", &|w| w.insert(2, vec![0; FRAME_HEAD]));
    bend("a length past its bound", &|w| w[2][1] = 0xff);
    bend("a record of another length", &|w| w[BEFORE][4] ^= 4);
}

/// SECURITY: a chunk altered, sent twice in place of another, swapped with
/// its neighbour or dropped for a repeat, in frames that are in order: the
/// seal refuses them, whatever the frames say.
#[test]
fn a_metered_chunk_altered_replayed_or_swapped_is_refused() {
    let bend = |what: &str, f: &dyn Fn(&mut Vec<Vec<u8>>)| {
        let (p, mut wire) = honest();
        f(&mut wire);
        match error_of(p, &wire) {
            E2eError::Ohttp(_) => {}
            other => panic!("{what}: {other}"),
        }
    };
    let last = BEFORE + 1;
    bend("altered", &|w| w[3][FRAME_HEAD + 9] ^= 1);
    bend("the last altered", &|w| w[last][FRAME_HEAD + 9] ^= 1);
    bend("replayed", &|w| w[4] = w[3].clone());
    bend("swapped", &|w| w.swap(3, 4));
    // The same frames, not bent, are a whole answer.
    let (p, wire) = honest();
    read_all(p, &wire).unwrap();
}

/// A frame is one chunk of the stream, as the TD writes it: chunks cut over
/// two frames, or two in one, read alike once joined, and are refused.
#[test]
fn a_frame_that_is_not_one_chunk_is_refused() {
    let (p, wire) = honest();
    let payload = |w: &[Vec<u8>], i: usize| w[i][FRAME_HEAD..].to_vec();
    // Chunk 3 over two frames, 4 and 5 in one: as many frames as before.
    let mut recut = wire.clone();
    let third = payload(&wire, 3);
    let both = [payload(&wire, 4), payload(&wire, 5)].concat();
    recut[3] = metered::ohttp_frame(&third[..100]).unwrap();
    recut[4] = metered::ohttp_frame(&third[100..]).unwrap();
    recut[5] = metered::ohttp_frame(&both).unwrap();
    assert_eq!(recut.concat().len(), wire.concat().len());
    frame_refused("recut", p, &recut);
    // The byte that says the last chunk is final, sent before the record.
    let (p, _) = honest();
    let mut moved = wire.clone();
    let end = payload(&wire, BEFORE + 1);
    let early = [payload(&wire, BEFORE - 1), end[..1].to_vec()].concat();
    moved[BEFORE - 1] = metered::ohttp_frame(&early).unwrap();
    moved[BEFORE + 1] = metered::ohttp_frame(&end[1..]).unwrap();
    frame_refused("the end told early", p, &moved);
    // The final chunk a byte short, then a byte long, in a frame that says so.
    for bent in [end[1..].to_vec(), [&end[..], &[0]].concat()] {
        let (p, _) = honest();
        let mut wire = wire.clone();
        wire[BEFORE + 1] = metered::ohttp_frame(&bent).unwrap();
        frame_refused("the final chunk resized", p, &wire);
    }
}

/// The deltas come before the record and before the receipt: whatever the
/// stream carries, `push` marks them unverified.
#[test]
fn deltas_before_the_record_are_still_unverified() {
    let (mut p, wire) = metered_with(&|r| *r = zero());
    let mut shown: Vec<sealed_stream::UnverifiedDelta> = Vec::new();
    for piece in &wire[..BEFORE] {
        shown.extend(p.push(piece).unwrap());
    }
    let text: String = shown.iter().map(|d| d.unverified_text()).collect();
    assert_eq!(text, TEXT);
    // The record is in, and wrong: `push` says nothing of it, `finish` does.
    assert_eq!(p.push(&wire[BEFORE]).unwrap(), []);
    assert_eq!(p.push(&wire[BEFORE + 1]).unwrap(), []);
    assert!(matches!(p.finish(DIGEST, NOW), Err(E2eError::Usage(_))));
}

/// SECURITY: a record that fails is an error, with a receipt that checks
/// beside it: no answer, no warning a caller could miss.
#[test]
fn a_record_that_fails_is_an_error_at_finish_not_a_warning() {
    let (p, wire) = metered_with(&|r| r.completion_tokens = 400);
    let e = error_of(p, &wire);
    assert!(matches!(e, E2eError::Usage(_)), "{e}");
    assert!(e.to_string().starts_with("usage: record: "), "{e}");
    // The receipt fails first when both do: the text is what fails.
    let event = last_event_for("another text", &session(), "stop", &|_| {});
    let (p, wire) = metered_ending(&event, &signed(&zero()));
    assert!(matches!(error_of(p, &wire), E2eError::Receipt(_)));
}

/// A stream nobody meters comes back with no record: the frames change
/// nothing of its reading.
#[test]
fn an_unmetered_stream_reads_as_today() {
    let (p, w) = exchange(L);
    let event = last_metered(TEXT, &|_| {});
    let chunks = chunks_ending(w, &event);
    let (plain, plain_receipt, plain_deltas) = read_all(p, &chunks).unwrap();
    assert_eq!(plain.record, None);
    let (p, wire) = honest();
    let (metered, metered_receipt, metered_deltas) = read_all(p, &wire).unwrap();
    assert_eq!(plain_deltas, metered_deltas);
    assert_eq!(plain_receipt, metered_receipt);
    let metered = sealed_stream::StreamAnswer {
        record: None,
        ..metered
    };
    assert_eq!(plain, metered);
    // The frames hold the unmetered body, byte for byte.
    let payloads: Vec<u8> = wire
        .iter()
        .filter(|f| f[0] == metered::FRAME_OHTTP)
        .flat_map(|f| f[FRAME_HEAD..].to_vec())
        .collect();
    assert_eq!(payloads, chunks.concat());
}

/// SECURITY: a caller that sealed an unmetered stream and is handed a
/// metered one (its carrier sent a reference it never named) shows nothing.
#[test]
fn an_unmetered_reader_refuses_a_metered_body() {
    let (_, wire) = honest();
    let (mut p, _) = exchange(L);
    let read: Vec<_> = wire.iter().map(|c| p.push(c)).collect();
    let refused = read.iter().position(Result::is_err);
    assert!(refused.is_some_and(|at| at <= 1), "{refused:?}");
    let shown = read.into_iter().flatten().flatten().count();
    assert_eq!(shown, 0);
    assert!(p.finish(DIGEST, NOW).is_err());
}

/// SECURITY: a caller that sealed a metered stream reads no other: an
/// unmetered body is refused before a delta, though its nonce, which the
/// carrier may choose, reads as a frame's head.
#[test]
fn a_metered_reader_refuses_an_unmetered_body() {
    let chunk = 2 + L.chunk_bytes as usize + 16;
    let mut nonces = vec![[3; 16], [0; 16], [1; 16]];
    for len in [1, 11, 11 + chunk, 16 + chunk, 16_420] {
        let mut nonce = [0; 16];
        nonce[1..FRAME_HEAD].copy_from_slice(&u32::try_from(len).unwrap().to_be_bytes());
        nonces.push(nonce);
    }
    for nonce in nonces {
        let g = Gateway::from_seed(&[7; 32]);
        let config = KeyConfig::parse(&g.key_config()).unwrap();
        let body = br#"{"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        let inner = e2e::chat_request(body, NOW).unwrap();
        let (request, client) =
            ohttp::encapsulate_chunked_request(&config, &[&inner[..]], &[1; 32]).unwrap();
        let (_, responder) = g.open_stream(&request).unwrap();
        let ends = NOW + 3600;
        let mut p = PendingStream::for_tests(client, L, session_key(), body, NOW, ends, None)
            .unwrap()
            .metered_for_tests(REFERENCE);
        let event = last_metered(TEXT, &|_| {});
        let wire = chunks_ending(responder.writer(&nonce).unwrap(), &event);
        assert_eq!(wire[0][..16], nonce);
        let read: Vec<_> = wire.iter().map(|c| p.push(c)).collect();
        assert!(read.iter().any(Result::is_err), "{nonce:?}");
        assert_eq!(read.into_iter().flatten().flatten().count(), 0, "{nonce:?}");
        assert!(p.finish(DIGEST, NOW).is_err(), "{nonce:?}");
    }
}

/// SECURITY: the content type is held to what was sealed, both ways, and
/// the refusal names both. It is never what chooses the reader.
#[test]
fn the_media_type_must_be_the_one_sealed() {
    let chunked = ohttp::MEDIA_TYPE_CHUNKED_RESPONSE;
    for (sealed_as, other, metered) in [
        (MEDIA_TYPE_METERED, chunked, true),
        (chunked, MEDIA_TYPE_METERED, false),
    ] {
        let reader = || {
            let (p, _) = exchange(L);
            if metered {
                p.metered_for_tests(REFERENCE)
            } else {
                p
            }
        };
        for same in [
            sealed_as.to_string(),
            sealed_as.to_uppercase(),
            format!(" {sealed_as} ; charset=utf-8"),
        ] {
            assert_eq!(reader().answered_as(&same), Ok(()), "{same}");
        }
        for wrong in [other, "", "application/json", &format!("{sealed_as}2")] {
            let mut p = reader();
            let Err(E2eError::Stream(e)) = p.answered_as(wrong) else {
                panic!("{wrong:?} taken for {sealed_as}");
            };
            assert!(e.contains(sealed_as), "{wrong:?}: {e}");
            assert!(e.contains(&format!("{wrong:?}")), "{wrong:?}: {e}");
            // Refused for good.
            assert!(p.push(b"").is_err() && p.finish(DIGEST, NOW).is_err());
        }
        // A carrier's header is quoted, escaped and cut short.
        let hostile = format!("{sealed_as}\u{1b}[2J{}", "\"".repeat(5000));
        let e = reader().answered_as(&hostile).unwrap_err().to_string();
        assert!(e.len() < 400 && !e.contains('\u{1b}'), "{}", e.len());
    }
}

/// The content type is said once, before the first byte: later, it would
/// judge what was already shown.
#[test]
fn the_media_type_is_said_once_and_first() {
    let (mut p, _) = honest();
    assert_eq!(p.answered_as(MEDIA_TYPE_METERED), Ok(()));
    let again = p.answered_as(MEDIA_TYPE_METERED);
    assert!(matches!(again, Err(E2eError::Stream(_))), "{again:?}");
    let (mut p, wire) = honest();
    p.push(&wire[0][..1]).unwrap();
    let late = p.answered_as(MEDIA_TYPE_METERED);
    assert!(matches!(late, Err(E2eError::Stream(_))), "{late:?}");
    assert!(p.push(&wire[0][1..]).is_err());
    // Said and right, it changes nothing.
    let (mut p, wire) = honest();
    p.answered_as(MEDIA_TYPE_METERED).unwrap();
    assert!(read_all(p, &wire).is_ok());
}

/// Once a frame is refused, the rest of a whole stream does not mend it.
#[test]
fn a_refused_metered_stream_stays_refused() {
    let (mut p, wire) = honest();
    assert!(p.push(&[9]).is_ok());
    assert!(p.push(&[0; 4]).is_err());
    for piece in &wire {
        assert!(p.push(piece).is_err());
    }
    let e = p.finish(DIGEST, NOW).unwrap_err().to_string();
    assert!(e.contains("refused already"), "{e}");
}

/// The end of a text that the final chunk carries comes after the record,
/// under the receipt, as without a record.
#[test]
fn the_deltas_after_the_record_reach_the_caller_checked() {
    let (p, w) = metered_exchange();
    let event = last_metered(TEXT, &|_| {});
    let mut tail = delta(", world");
    tail.extend_from_slice(&sse(&event));
    tail.extend_from_slice(b"data: [DONE]\n\n");
    let events = answer_events(&["Hello"]);
    let pts = plaintexts(L, 200, "text/event-stream", &events, &tail, MIN_CHUNKS);
    let wire = framed(&sealed(&mut Some(w), &pts), &signed(&record_beside(&event)));
    let (a, checked, deltas) = read_all(p, &wire).unwrap();
    assert_eq!(deltas, ["Hello"]);
    assert_eq!(a.final_deltas, [", world"]);
    assert_eq!(checked.unwrap().text, TEXT);
    assert_eq!(a.record.unwrap().usage, record_beside(&event));
}

/// The caller names the reference inside the seal, and no other: what it
/// had there must be the same.
#[test]
fn a_body_is_sealed_with_the_reference_asked_or_not_at_all() {
    let named = |body: &[u8]| e2e::referenced_body(body, &REFERENCE);
    let of = |body: &[u8]| -> Value { serde_json::from_slice(&named(body).unwrap()).unwrap() };
    let want = json!(hex(&REFERENCE));
    let v = of(br#"{"stream":true,"messages":[]}"#);
    assert_eq!(
        v,
        json!({ "stream": true, "messages": [], "x0ne": { "reference": want } })
    );
    let v = of(br#"{"stream":true,"x0ne":{"conversation":"new"}}"#);
    assert_eq!(
        v["x0ne"],
        json!({ "conversation": "new", "reference": want })
    );
    // Named already, and the same: the caller's bytes as they are.
    let same = format!("{{ \"x0ne\" : {{\"reference\":{want}}},\"stream\":true}}");
    assert_eq!(named(same.as_bytes()).unwrap().as_slice(), same.as_bytes());
    for bad in [
        json!({ "x0ne": { "reference": hex(&[0x3d; 32]) } }),
        json!({ "x0ne": { "reference": hex(&REFERENCE).to_uppercase() } }),
        json!({ "x0ne": { "reference": null } }),
        json!({ "x0ne": { "reference": 7 } }),
        json!({ "x0ne": null }),
        json!({ "x0ne": [] }),
        json!([]),
    ] {
        let r = named(bad.to_string().as_bytes());
        assert!(matches!(r, Err(E2eError::Refused(_))), "{bad}");
    }
    assert!(named(br#"{"x0ne":{},"x0ne":{}}"#).is_err());
}

/// The size a carrier reads: that of an unmetered stream, five bytes a
/// chunk and the record's frame.
#[test]
fn a_metered_stream_is_as_long_whatever_it_carries() {
    let (_, wire) = honest();
    let (_, plain) = stream(&["4"], MIN_CHUNKS);
    let len = |w: &[Vec<u8>]| w.iter().map(Vec::len).sum::<usize>();
    let heads = plain.len() * FRAME_HEAD;
    assert_eq!(len(&wire), len(&plain) + heads + RECORD_FRAME_LEN);
    for (_, other) in without_a_receipt(&signed(&zero())) {
        assert_eq!(len(&other), len(&wire));
    }
}
