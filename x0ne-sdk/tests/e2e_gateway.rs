//! The two ends of the encrypted path without the attestation (that half is
//! tested against the simulated TD in x0ne-infer, `e2e_sdk_tests.rs`):
//! padding, the gateway's refusals, the binding's inputs, Binary HTTP bounds.

use x0ne_sdk::bhttp::{self, BhttpError};
use x0ne_sdk::e2e::{self, E2eError, Gateway};
use x0ne_sdk::ohttp::{self, KeyConfig};

const SEED: [u8; 32] = [7; 32];
/// The caller's clock when it seals (Unix seconds).
const NOW: u64 = 1_800_000_000;

fn config(g: &Gateway) -> KeyConfig {
    KeyConfig::parse(&g.key_config()).unwrap()
}

fn chat(text: &str) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "model": "qwen3:0.6b",
        "messages": [{ "role": "user", "content": text }],
    }))
    .unwrap()
}

#[test]
fn a_question_and_its_answer_cross_the_gateway() {
    let g = Gateway::from_seed(&SEED);
    let inner = e2e::chat_request(&chat("what is 2+2?"), NOW).unwrap();
    let (request, client) = ohttp::encapsulate_request(&config(&g), &inner, &[1; 32]).unwrap();
    let (opened, responder) = g.open(&request).unwrap();
    assert_eq!(*opened.body, chat("what is 2+2?"));
    assert_eq!(opened.sent_at, NOW);
    let response = responder.seal(200, b"{\"answer\":4}", &[9; 16]).unwrap();
    let inner = client.decapsulate(&response).unwrap();
    let resp = bhttp::Response::decode(&inner).unwrap();
    assert_eq!(
        (resp.status, resp.content.as_slice()),
        (200, &b"{\"answer\":4}"[..])
    );
}

/// SECURITY: the carrier sees one size per bucket, not the question's length.
#[test]
fn questions_of_different_lengths_in_one_bucket_have_one_size_on_the_wire() {
    let g = Gateway::from_seed(&SEED);
    let short = e2e::chat_request(&chat("hi"), NOW).unwrap();
    let long = e2e::chat_request(&chat(&"x".repeat(3000)), NOW).unwrap();
    assert_eq!(short.len(), e2e::MIN_PADDED);
    assert_eq!(long.len(), e2e::MIN_PADDED);
    let (a, _) = ohttp::encapsulate_request(&config(&g), &short, &[1; 32]).unwrap();
    let (b, _) = ohttp::encapsulate_request(&config(&g), &long, &[2; 32]).unwrap();
    assert_eq!(a.len(), b.len());
    let bigger = e2e::chat_request(&chat(&"x".repeat(5000)), NOW).unwrap();
    assert_eq!(bigger.len(), 2 * e2e::MIN_PADDED);
    // Answers too.
    let (_, r1) = g.open(&a).unwrap();
    let (_, r2) = g.open(&b).unwrap();
    assert_eq!(
        r1.seal(200, b"4", &[3; 16]).unwrap().len(),
        r2.seal(200, &[b'a'; 3000], &[3; 16]).unwrap().len()
    );
}

#[test]
fn the_buckets_are_powers_of_two_from_4_kib_to_4_mib() {
    assert_eq!(e2e::padded_len(0).unwrap(), 4096);
    assert_eq!(e2e::padded_len(4096).unwrap(), 4096);
    assert_eq!(e2e::padded_len(4097).unwrap(), 8192);
    assert_eq!(e2e::padded_len(4 << 20).unwrap(), 4 << 20);
    assert_eq!(e2e::MAX_PADDED, 4 << 20);
    assert!(matches!(
        e2e::padded_len((4 << 20) + 1),
        Err(E2eError::TooLarge(_))
    ));
}

/// The largest sealed request is the 4 MiB bucket sealed, 55 bytes more, and
/// the client seals nothing larger: what the TD's route reads at most.
#[test]
fn the_largest_sealed_request_is_the_largest_bucket_sealed() {
    assert_eq!(e2e::MAX_SEALED_REQUEST, (4 << 20) + 55);
    let g = Gateway::from_seed(&SEED);
    let at = e2e::chat_request(&chat(&"a".repeat(3 << 20)), NOW).unwrap();
    assert_eq!(at.len(), e2e::MAX_PADDED);
    let (sealed, _) = ohttp::encapsulate_request(&config(&g), &at, &[1; 32]).unwrap();
    assert_eq!(sealed.len(), e2e::MAX_SEALED_REQUEST);
    assert!(g.open(&sealed).is_ok());
    assert!(matches!(
        e2e::chat_request(&chat(&"a".repeat(4 << 20)), NOW),
        Err(E2eError::TooLarge(_))
    ));
}

/// An unpadded message, sealed by something other than this SDK, is refused:
/// its length would say more than a bucket.
#[test]
fn the_gateway_refuses_an_unpadded_request() {
    let g = Gateway::from_seed(&SEED);
    let req = bhttp::Request {
        method: "POST".into(),
        scheme: "https".into(),
        authority: String::new(),
        path: e2e::CHAT_PATH.into(),
        headers: vec![
            ("content-type".into(), "application/json".into()),
            (e2e::SENT_AT_HEADER.into(), e2e::http_date(NOW)),
        ],
        content: chat("hi"),
    };
    let (request, _) = ohttp::encapsulate_request(&config(&g), &req.encode(0), &[1; 32]).unwrap();
    assert!(matches!(g.open(&request), Err(E2eError::NotPadded { .. })));
}

#[test]
fn the_gateway_forwards_the_chat_route_and_nothing_else() {
    let g = Gateway::from_seed(&SEED);
    for (method, path) in [
        ("GET", "/v2/attestation"),
        ("POST", "/v2/key"),
        ("GET", e2e::CHAT_PATH),
        ("POST", "/v1/chat/completions/../../v2/key"),
    ] {
        let req = bhttp::Request {
            method: method.into(),
            scheme: "https".into(),
            authority: String::new(),
            path: path.into(),
            headers: vec![
                ("content-type".into(), "application/json".into()),
                (e2e::SENT_AT_HEADER.into(), e2e::http_date(NOW)),
            ],
            content: b"{}".to_vec(),
        };
        let (request, _) =
            ohttp::encapsulate_request(&config(&g), &req.encode(e2e::MIN_PADDED), &[1; 32])
                .unwrap();
        assert!(
            matches!(g.open(&request), Err(E2eError::Refused(_))),
            "{method} {path}"
        );
    }
}

/// The time a question was sealed travels inside the encryption, where the
/// carrier can neither read nor move it; without it the gateway refuses.
#[test]
fn a_request_without_a_valid_date_is_refused() {
    let good = e2e::http_date(NOW);
    assert_eq!(good, "Fri, 15 Jan 2027 08:00:00 GMT");
    for date in [
        vec![],
        vec!["soon"],
        vec!["1800000000"],
        vec![" Fri, 15 Jan 2027 08:00:00 GMT"],
        vec!["Fri, 15 Jan 2027 08:00:00 UTC"],
        vec!["Thu, 15 Jan 2027 08:00:00 GMT"],
        vec!["Fri, 32 Jan 2027 08:00:00 GMT"],
        vec!["Mon, 29 Feb 2027 08:00:00 GMT"],
        vec!["Fri, 15 Jan 2027 24:00:00 GMT"],
        vec!["Friday, 15-Jan-27 08:00:00 GMT"],
        vec!["Fri Jan 15 08:00:00 2027"],
        vec![good.as_str(), good.as_str()],
    ] {
        let mut headers = vec![("content-type".to_string(), "application/json".to_string())];
        for v in &date {
            headers.push((e2e::SENT_AT_HEADER.into(), v.to_string()));
        }
        let req = bhttp::Request {
            method: "POST".into(),
            scheme: "https".into(),
            authority: String::new(),
            path: e2e::CHAT_PATH.into(),
            headers,
            content: chat("hi"),
        };
        let (request, _) =
            ohttp::encapsulate_request(&config(&g()), &req.encode(e2e::MIN_PADDED), &[1; 32])
                .unwrap();
        assert!(
            matches!(g().open(&request), Err(E2eError::Refused(_))),
            "{date:?}"
        );
    }
}

fn g() -> Gateway {
    Gateway::from_seed(&SEED)
}

#[test]
fn http_dates_round_trip_and_name_their_weekday() {
    for (unix, text) in [
        (0, "Thu, 01 Jan 1970 00:00:00 GMT"),
        (784_111_777, "Sun, 06 Nov 1994 08:49:37 GMT"),
        (951_782_400, "Tue, 29 Feb 2000 00:00:00 GMT"),
        (4_102_444_799, "Thu, 31 Dec 2099 23:59:59 GMT"),
        (4_107_542_399, "Sun, 28 Feb 2100 23:59:59 GMT"),
    ] {
        assert_eq!(e2e::http_date(unix), text);
        assert_eq!(e2e::parse_http_date(text), Some(unix), "{text}");
    }
    for unix in (0..4_000_000_000u64).step_by(7_919_993) {
        assert_eq!(e2e::parse_http_date(&e2e::http_date(unix)), Some(unix));
    }
    assert_eq!(e2e::parse_http_date("Sat, 01 Jan 1969 00:00:00 GMT"), None);
    assert_eq!(e2e::parse_http_date("Fri, 1a Jan 2027 08:00:00 GMT"), None);
    assert_eq!(
        e2e::parse_http_date("Fri, 15 Jan 2027 08:00:00 GMT\n"),
        None
    );
}

/// SECURITY: a carrier that keeps a sealed question and sends it again gets
/// no second answer: the gateway answers one `enc` once, and only inside
/// its window of the `Date` sealed in the request.
#[test]
fn the_replay_guard_answers_each_request_once_and_only_in_its_window() {
    let gw = g();
    let inner = e2e::chat_request(&chat("hi"), NOW).unwrap();
    let (request, _) = ohttp::encapsulate_request(&config(&gw), &inner, &[1; 32]).unwrap();
    let mut guard = e2e::ReplayGuard::new(120, 8);
    let admit = |guard: &mut e2e::ReplayGuard, now: u64| {
        let (opened, responder) = gw.open(&request).unwrap();
        guard.admit(responder.replay_id(), opened.sent_at, now)
    };
    assert_eq!(admit(&mut guard, NOW + 5), Ok(()));
    assert!(matches!(
        admit(&mut guard, NOW + 6),
        Err(E2eError::Replay(_))
    ));
    // Past the window its date refuses it, held or not.
    assert!(matches!(
        admit(&mut guard, NOW + 121),
        Err(E2eError::Replay(_))
    ));
    // A question dated ahead of the gateway's clock by more than the window.
    let mut fresh = e2e::ReplayGuard::new(120, 8);
    assert!(matches!(
        admit(&mut fresh, NOW - 121),
        Err(E2eError::Replay(_))
    ));
    assert_eq!(admit(&mut fresh, NOW - 120), Ok(()));
}

/// SECURITY: the host sets the TD's wall clock. Pushed past a request's
/// window, the guard drops the request's entry; set back inside it, the same
/// request was answered a second time until 2026-10-30. The window is judged
/// on the highest time the guard was given: what it dropped stays refused.
#[test]
fn a_clock_moved_back_does_not_reopen_a_dropped_request() {
    let gw = g();
    let inner = e2e::chat_request(&chat("hi"), NOW).unwrap();
    let (request, _) = ohttp::encapsulate_request(&config(&gw), &inner, &[1; 32]).unwrap();
    let (guard, monotonic) = replay_on_a_clock(120, 8);
    let mut guard = guard.into_inner().unwrap();
    let admit = |guard: &mut e2e::ReplayGuard, now: u64| {
        let (opened, responder) = gw.open(&request).unwrap();
        guard.admit(responder.replay_id(), opened.sent_at, now)
    };
    assert_eq!(admit(&mut guard, NOW + 5), Ok(()));
    // The clock pushed 250 s on, 240 s on the monotonic clock gone: a request
    // admitted then drops the first entry.
    monotonic.store(240, std::sync::atomic::Ordering::SeqCst);
    guard.admit([7; 32], NOW + 250, NOW + 250).unwrap();
    assert_eq!(guard.len(), 1, "the first request's entry is dropped");
    // The clock set back inside the first request's window.
    for back in [NOW + 10, NOW + 119, NOW] {
        assert!(
            matches!(admit(&mut guard, back), Err(E2eError::Replay(_))),
            "replayed with the clock at NOW + {}",
            back - NOW
        );
    }
    // Nor does the window go back with the clock for a request never seen.
    assert!(matches!(
        guard.admit([8; 32], NOW + 9, NOW + 10),
        Err(E2eError::Replay(_))
    ));
    // Inside the window of the highest time, and not ahead of this clock: once.
    assert_eq!(guard.admit([9; 32], NOW + 130, NOW + 10), Ok(()));
    assert!(matches!(
        guard.admit([9; 32], NOW + 130, NOW + 10),
        Err(E2eError::Replay(_))
    ));
}

#[test]
fn the_replay_guard_forgets_only_what_its_window_refuses_and_stays_bounded() {
    let (guard, monotonic) = replay_on_a_clock(60, 3);
    let mut guard = guard.into_inner().unwrap();
    for i in 0..3u8 {
        guard.admit([i; 32], NOW, NOW).unwrap();
    }
    // Full, every entry still in the window: refused, nothing forgotten.
    assert!(matches!(
        guard.admit([9; 32], NOW, NOW + 1),
        Err(E2eError::Replay(_))
    ));
    assert_eq!(guard.len(), 3);
    assert!(matches!(
        guard.admit([0; 32], NOW, NOW + 1),
        Err(E2eError::Replay(_))
    ));
    // Two windows on by the wall clock alone: still full.
    assert!(matches!(
        guard.admit([9; 32], NOW + 121, NOW + 121),
        Err(E2eError::Replay(_))
    ));
    assert_eq!(guard.len(), 3);
    // Once they age out on both clocks, room again; the table never grows
    // past capacity.
    monotonic.store(120, std::sync::atomic::Ordering::SeqCst);
    guard.admit([9; 32], NOW + 121, NOW + 121).unwrap();
    assert_eq!(guard.len(), 1);
}

#[test]
fn a_request_to_another_gateway_key_does_not_open() {
    let g = Gateway::from_seed(&SEED);
    let other = Gateway::from_seed(&[8; 32]);
    let inner = e2e::chat_request(&chat("hi"), NOW).unwrap();
    let (request, _) = ohttp::encapsulate_request(&config(&other), &inner, &[1; 32]).unwrap();
    assert!(g.open(&request).is_err());
}

/// The response of one request does not open as the response of another,
/// even to the same gateway: each is keyed by its own request's context.
#[test]
fn a_response_opens_for_its_own_request_only() {
    let g = Gateway::from_seed(&SEED);
    let inner = e2e::chat_request(&chat("hi"), NOW).unwrap();
    let (a, client_a) = ohttp::encapsulate_request(&config(&g), &inner, &[1; 32]).unwrap();
    let (b, client_b) = ohttp::encapsulate_request(&config(&g), &inner, &[2; 32]).unwrap();
    let (_, ra) = g.open(&a).unwrap();
    let (_, rb) = g.open(&b).unwrap();
    let resp_a = ra.seal(200, b"for a", &[5; 16]).unwrap();
    let resp_b = rb.seal(200, b"for b", &[5; 16]).unwrap();
    assert!(client_a.decapsulate(&resp_b).is_err());
    assert!(client_b.decapsulate(&resp_a).is_err());
    assert!(client_a.decapsulate(&resp_a).is_ok());
}

/// The same ephemeral input twice gives the same `enc`: the replay id a
/// gateway remembers is the request's, not the caller's.
#[test]
fn the_replay_id_is_the_requests_encapsulated_key() {
    let g = Gateway::from_seed(&SEED);
    let inner = e2e::chat_request(&chat("hi"), NOW).unwrap();
    let (a, _) = ohttp::encapsulate_request(&config(&g), &inner, &[1; 32]).unwrap();
    let (b, _) = ohttp::encapsulate_request(&config(&g), &inner, &[1; 32]).unwrap();
    let (c, _) = ohttp::encapsulate_request(&config(&g), &inner, &[2; 32]).unwrap();
    let id = |r: &[u8]| g.open(r).unwrap().1.replay_id();
    assert_eq!(id(&a), id(&b));
    assert_ne!(id(&a), id(&c));
    assert_eq!(
        id(&a).as_slice(),
        &a[ohttp::HEADER_LEN..ohttp::HEADER_LEN + 32]
    );
}

fn sealed_at(g: &Gateway, text: &str, sent_at: u64, ikm: u8) -> Vec<u8> {
    let inner = e2e::chat_request(&chat(text), sent_at).unwrap();
    ohttp::encapsulate_request(&config(g), &inner, &[ikm; 32])
        .unwrap()
        .0
}

type Replay = std::sync::Mutex<e2e::ReplayGuard>;

/// A replay memory and the hand of its monotonic clock, in seconds.
fn replay_on_a_clock(
    window: u64,
    capacity: usize,
) -> (Replay, std::sync::Arc<std::sync::atomic::AtomicU64>) {
    let secs = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let hand = secs.clone();
    let guard = e2e::ReplayGuard::with_monotonic(window, capacity, move || {
        std::time::Duration::from_secs(hand.load(std::sync::atomic::Ordering::SeqCst))
    });
    (std::sync::Mutex::new(guard), secs)
}

fn let_through(replay: &Replay) -> u64 {
    replay.lock().unwrap().let_through()
}

fn bodies_read(replay: &Replay) -> u64 {
    replay.lock().unwrap().bodies_read()
}

/// SECURITY: a carrier that sends a sealed request again and again reads
/// nothing from how long its refusals take: while the memory holds it, it
/// is refused on its encapsulated key, before anything is decrypted. A
/// failure is a replay that was decrypted and parsed once more.
#[test]
fn a_request_sent_again_is_refused_without_being_opened() {
    let gw = g();
    let replay = std::sync::Mutex::new(e2e::ReplayGuard::new(120, 8));
    let request = sealed_at(&gw, "hi", NOW, 1);
    assert!(gw.open_once(&request, NOW + 5, &replay).is_ok());
    assert_eq!(let_through(&replay), 1);
    for _ in 0..3 {
        assert!(matches!(
            gw.open_once(&request, NOW + 6, &replay),
            Err(E2eError::Replay(_))
        ));
    }
    assert_eq!(let_through(&replay), 1, "a replay was decrypted");
}

/// SECURITY: the same for a request that authenticated and was refused
/// after: a stale one, one dated ahead, one that is no chat. Each is
/// decrypted once and then refused on its key. A failure is a refused
/// request a carrier can have opened as often as it likes.
#[test]
fn a_request_refused_after_it_authenticated_is_not_opened_again() {
    let gw = g();
    let replay = std::sync::Mutex::new(e2e::ReplayGuard::new(120, 8));
    let stale = sealed_at(&gw, "hi", NOW - 3600, 1);
    let ahead = sealed_at(&gw, "hi", NOW + 3600, 2);
    let get = bhttp::Request {
        method: "GET".into(),
        scheme: "https".into(),
        authority: String::new(),
        path: e2e::CHAT_PATH.into(),
        headers: vec![],
        content: vec![],
    };
    let no_chat = ohttp::encapsulate_request(&config(&gw), &get.encode(e2e::MIN_PADDED), &[3; 32])
        .unwrap()
        .0;
    for (n, request) in [&stale, &ahead, &no_chat].into_iter().enumerate() {
        let first = gw.open_once(request, NOW, &replay).err().expect("refused");
        if n < 2 {
            assert!(matches!(first, E2eError::Replay(_)), "{first}");
        } else {
            assert!(matches!(first, E2eError::Refused(_)), "{first}");
        }
        assert_eq!(let_through(&replay), n as u64 + 1);
        assert!(matches!(
            gw.open_once(request, NOW + 1, &replay),
            Err(E2eError::Replay(_))
        ));
        assert_eq!(let_through(&replay), n as u64 + 1, "request {n} reopened");
    }
    assert_eq!(bodies_read(&replay), 0, "refused by the head, each of them");
}

/// SECURITY: a step of the wall clock does not move the monotonic one. An
/// entry is held for two windows of both: a wall clock pushed forward drops
/// nothing before 240 s on the monotonic clock, and the monotonic clock
/// alone drops nothing either. A failure is a host that has a request
/// decrypted again as often as it steps the wall clock.
#[test]
fn an_entry_is_held_for_two_windows_of_both_clocks() {
    let gw = g();
    let (replay, monotonic) = replay_on_a_clock(120, 8);
    let request = sealed_at(&gw, "hi", NOW, 1);
    assert!(gw.open_once(&request, NOW, &replay).is_ok());
    let again = |now: u64| {
        assert!(matches!(
            gw.open_once(&request, now, &replay),
            Err(E2eError::Replay(_))
        ));
        let_through(&replay)
    };
    // The wall clock a day on, the monotonic one where it was.
    assert_eq!(again(NOW + 86_400), 1, "dropped on the wall clock alone");
    assert_eq!(replay.lock().unwrap().len(), 1);
    // The monotonic clock at two windows less a second: held.
    monotonic.store(239, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(again(NOW + 86_400), 1);
    // Both past two windows: decrypted once more, stale, held again.
    monotonic.store(240, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(again(NOW + 86_400), 2);
    assert_eq!(again(NOW + 86_400), 2);

    // The monotonic clock alone: nothing dropped while the wall clock stays.
    let (replay, monotonic) = replay_on_a_clock(120, 8);
    assert!(gw.open_once(&request, NOW, &replay).is_ok());
    monotonic.store(86_400, std::sync::atomic::Ordering::SeqCst);
    for now in [NOW, NOW + 240] {
        assert!(gw.open_once(&request, now, &replay).is_err());
        assert_eq!(let_through(&replay), 1, "at NOW + {}", now - NOW);
    }
    assert!(gw.open_once(&request, NOW + 241, &replay).is_err());
    assert_eq!(let_through(&replay), 2);
}

/// A monotonic clock that steps back does not stop eviction for good.
/// Held on a clock that went back, an entry outlives one reserved after it,
/// and the later one, sent again past its hold, is reserved anew while its
/// first ticket still waits in line. Once that ticket reaches the head it
/// names an entry another reservation wrote, then none: it is dropped and
/// the line moves on. A failure is a line stopped at that ticket, behind
/// which nothing is dropped again: the table fills and every new request is
/// refused.
#[test]
fn a_ticket_whose_entry_is_gone_does_not_stop_eviction() {
    let (replay, monotonic) = replay_on_a_clock(120, 3);
    let at = |secs: u64| monotonic.store(secs, std::sync::atomic::Ordering::SeqCst);
    let admit = |id: u8, now: u64| replay.lock().unwrap().admit([id; 32], now, now);
    let len = || replay.lock().unwrap().len();
    // A is held to 1240 s of the monotonic clock, which then steps back: B
    // to 240 s.
    at(1000);
    assert!(admit(b'a', NOW).is_ok());
    at(0);
    assert!(admit(b'b', NOW).is_ok());
    // B past its hold while A, older, is not: B is reserved anew, and its
    // first ticket stays in line behind A's.
    at(300);
    assert!(admit(b'b', NOW + 300).is_ok());
    assert_eq!(len(), 2);
    // Everything past its hold: all of it is dropped, tickets included.
    at(1300);
    assert!(admit(b'c', NOW + 600).is_ok());
    assert_eq!(len(), 1, "A and B dropped");
    // Each later request finds the ones before it past their hold.
    for (i, id) in b"defg".iter().copied().enumerate() {
        let step = 300 * (i as u64 + 1);
        at(1300 + step);
        assert!(
            admit(id, NOW + 600 + step).is_ok(),
            "request {i} refused, {} held",
            len()
        );
        assert_eq!(len(), 1, "request {i}: the one before it not dropped");
    }
}

/// The padding scan names the first byte that is not zero, wherever it is
/// and whatever follows it.
#[test]
fn a_padding_refusal_names_its_first_non_zero_byte() {
    let padded = |marks: &[usize]| {
        let mut padded = bhttp::Response {
            status: 200,
            headers: vec![],
            content: b"x".to_vec(),
        }
        .encode(64);
        for at in marks {
            padded[*at] = 0x80;
        }
        bhttp::Response::decode(&padded)
    };
    let from = bhttp::Response {
        status: 200,
        headers: vec![],
        content: b"x".to_vec(),
    }
    .encode(0)
    .len();
    // The byte at `from` is the trailer section's length: the padding starts after it.
    for first in [from + 1, from + 2, 40, 62, 63] {
        assert_eq!(padded(&[first]), Err(BhttpError::Padding(first)));
        for second in [first + 1, 63] {
            if second > first && second < 64 {
                assert_eq!(
                    padded(&[second, first]),
                    Err(BhttpError::Padding(first)),
                    "{first} then {second}"
                );
            }
        }
    }
}

/// SECURITY: the padding scan of a whole message has no early exit, on the
/// path that accepts and on the one that refuses: its time follows the
/// message's size, not where the padding starts nor where a byte that is not
/// zero sits. Read in the source of `Reader::finish`: no search that stops
/// at a byte. A failure is a refusal whose time tells where the first
/// non-zero byte is.
#[test]
fn the_padding_scan_has_no_early_exit() {
    let source = include_str!("../src/bhttp.rs");
    let start = source.find("    fn finish(&mut self)").expect("finish");
    let body = &source[start..];
    let body = &body[..body.find("\n    }\n").expect("its end")];
    // The whole line: an adapter after `enumerate()`, a `.skip(from)` among
    // them, would start the pass where the padding starts.
    assert!(body.contains("\n        for (i, b) in self.b.iter().enumerate() {\n"));
    for stops in [
        ".position(",
        ".rposition(",
        ".find(",
        ".rfind(",
        ".find_map(",
        ".any(",
        ".all(",
        ".take_while(",
        ".skip_while(",
        ".map_while(",
        ".scan(",
        ".try_for_each(",
        "try_fold",
        "break",
        "while",
    ] {
        assert!(!body.contains(stops), "finish: {stops}");
    }
    assert_eq!(body.matches("for ").count(), 1, "finish: one pass");
    // Two ways out before the end, both outside the loop: the trailers'
    // refusal before it, the padding's after it.
    assert_eq!(body.matches("return").count(), 2, "finish: its returns");
    let pass = &body[body.find("for (i, b)").unwrap()..];
    let pass = &pass[..pass.find("\n        }\n").expect("the loop's end")];
    for leaves in ["?", "return", "continue"] {
        assert!(!pass.contains(leaves), "the loop: {leaves}");
    }
    // No branch on a byte: the loop's work is masks.
    for branches in ["if ", "match ", "&&", "||"] {
        assert!(!pass.contains(branches), "the loop: {branches}");
    }
}

/// SECURITY: once its entry is dropped a request is decrypted again, and
/// its date refuses it before its content is read: not the content, not its
/// length, not the padding, not its JSON. What that refusal takes says
/// nothing of what was sealed. A failure is a request whose body is read a
/// second time, one more sample of its length for whoever replays it.
#[test]
fn a_request_decrypted_again_is_refused_before_its_body_is_read() {
    let gw = g();
    let (replay, monotonic) = replay_on_a_clock(120, 8);
    let answered = sealed_at(&gw, "hi", NOW, 1);
    // Fresh by its date, refused by its body: read once, never again.
    let inner = e2e::chat_request(b"not json", NOW).unwrap();
    let no_json = ohttp::encapsulate_request(&config(&gw), &inner, &[2; 32])
        .unwrap()
        .0;
    assert!(gw.open_once(&answered, NOW, &replay).is_ok());
    assert!(matches!(
        gw.open_once(&no_json, NOW, &replay),
        Err(E2eError::Refused(_))
    ));
    assert_eq!((let_through(&replay), bodies_read(&replay)), (2, 2));
    for round in 1..=3u64 {
        monotonic.store(240 * round, std::sync::atomic::Ordering::SeqCst);
        let now = NOW + 241 * round;
        for request in [&answered, &no_json] {
            assert!(matches!(
                gw.open_once(request, now, &replay),
                Err(E2eError::Replay(_))
            ));
        }
        assert_eq!(let_through(&replay), 2 + 2 * round, "decrypted again");
        assert_eq!(bodies_read(&replay), 2, "a body was read again");
    }
}

/// SECURITY: the date refuses a stale request whatever follows its headers:
/// a trailer section, padding that is not zeros. Finding either means
/// reading the content's length and the message to its end, which the date
/// is judged before. A failure is a stale request refused as malformed: its
/// refusal came after the reading its date was to spare.
#[test]
fn a_stale_request_is_refused_by_its_date_whatever_follows_its_headers() {
    let gw = g();
    let replay = std::sync::Mutex::new(e2e::ReplayGuard::new(120, 8));
    let body = chat("hi");
    let unpadded = bhttp::Request {
        method: "POST".into(),
        scheme: "https".into(),
        authority: String::new(),
        path: e2e::CHAT_PATH.into(),
        headers: vec![
            ("content-type".into(), "application/json".into()),
            (e2e::SENT_AT_HEADER.into(), e2e::http_date(NOW - 3600)),
        ],
        content: body.clone(),
    }
    .encode(0)
    .len();
    let honest = e2e::chat_request(&body, NOW - 3600).unwrap();
    let mut dirty_padding = honest.clone();
    *dirty_padding.last_mut().unwrap() = 1;
    let mut trailers = honest.clone();
    // The trailer section's length, the last byte before the padding.
    trailers[unpadded - 1] = 5;
    for (n, inner) in [dirty_padding, trailers].into_iter().enumerate() {
        // Malformed, as the opening without a memory says.
        let sealed = ohttp::encapsulate_request(&config(&gw), &inner, &[n as u8 + 1; 32])
            .unwrap()
            .0;
        assert!(matches!(gw.open(&sealed), Err(E2eError::Bhttp(_))), "{n}");
        let refused = gw.open_once(&sealed, NOW, &replay).err().expect("refused");
        assert!(
            matches!(refused, E2eError::Replay(_)),
            "case {n}: {refused}"
        );
    }
    assert_eq!(bodies_read(&replay), 0);
}

/// SECURITY: a request that does not authenticate leaves nothing in the
/// memory, so a carrier cannot fill it with keys it made up, nor spend an
/// honest request by sending an altered copy first.
#[test]
fn an_altered_request_records_nothing_and_the_original_still_opens() {
    let gw = g();
    let replay = std::sync::Mutex::new(e2e::ReplayGuard::new(120, 8));
    let request = sealed_at(&gw, "hi", NOW, 1);
    let mut altered = request.clone();
    *altered.last_mut().unwrap() ^= 1;
    assert!(matches!(
        gw.open_once(&altered, NOW, &replay),
        Err(E2eError::Ohttp(_))
    ));
    let mut made_up = request.clone();
    made_up[ohttp::HEADER_LEN] ^= 1;
    assert!(gw.open_once(&made_up, NOW, &replay).is_err());
    assert!(gw.open_once(&request[..20], NOW, &replay).is_err());
    assert!(replay.lock().unwrap().is_empty());
    assert!(gw.open_once(&request, NOW, &replay).is_ok());
    assert_eq!(replay.lock().unwrap().len(), 1);
}

/// SECURITY: a replay's refusal reads one entry, whatever the memory holds,
/// and drops none, even at a time that would: its time says nothing of how
/// many requests the gateway saw. A failure is a refusal that walks the
/// table.
#[test]
fn a_replay_is_refused_without_reading_the_rest_of_the_memory() {
    let gw = g();
    let (replay, monotonic) = replay_on_a_clock(120, 4096);
    for i in 0..1000u32 {
        let mut id = [0xee; 32];
        id[..4].copy_from_slice(&i.to_be_bytes());
        replay.lock().unwrap().admit(id, NOW, NOW).unwrap();
    }
    monotonic.store(100, std::sync::atomic::Ordering::SeqCst);
    let request = sealed_at(&gw, "hi", NOW + 100, 1);
    assert!(gw.open_once(&request, NOW + 100, &replay).is_ok());
    assert_eq!(replay.lock().unwrap().len(), 1001);
    // A replay at a time past both clocks for the thousand before it.
    monotonic.store(300, std::sync::atomic::Ordering::SeqCst);
    let read = replay.lock().unwrap().scanned();
    for _ in 0..10 {
        assert!(matches!(
            gw.open_once(&request, NOW + 300, &replay),
            Err(E2eError::Replay(_))
        ));
    }
    assert_eq!(replay.lock().unwrap().scanned(), read);
    assert_eq!(
        replay.lock().unwrap().len(),
        1001,
        "a replay dropped entries"
    );
    // They go when a request is added.
    replay
        .lock()
        .unwrap()
        .admit([0xdd; 32], NOW + 300, NOW + 300)
        .unwrap();
    assert_eq!(replay.lock().unwrap().len(), 2);
}

/// A full memory refuses a new request before it is decrypted, and still
/// refuses what it holds.
#[test]
fn a_full_memory_refuses_a_new_request_unopened() {
    let gw = g();
    let (replay, monotonic) = replay_on_a_clock(120, 1);
    let first = sealed_at(&gw, "hi", NOW, 1);
    let second = sealed_at(&gw, "hi", NOW, 2);
    assert!(gw.open_once(&first, NOW, &replay).is_ok());
    assert!(matches!(
        gw.open_once(&second, NOW, &replay),
        Err(E2eError::Replay(_))
    ));
    assert!(gw.open_once(&first, NOW, &replay).is_err());
    assert_eq!(let_through(&replay), 1);
    monotonic.store(240, std::sync::atomic::Ordering::SeqCst);
    let later = sealed_at(&gw, "hi", NOW + 241, 3);
    assert!(gw.open_once(&later, NOW + 241, &replay).is_ok());
}

/// A streamed chat request of two chunks, sealed at `NOW`.
fn sealed_stream(g: &Gateway, ikm: u8) -> Vec<u8> {
    sealed_stream_at(g, ikm, NOW)
}

/// [`sealed_stream`] sealed at `sent_at`.
fn sealed_stream_at(g: &Gateway, ikm: u8, sent_at: u64) -> Vec<u8> {
    let body = serde_json::to_vec(&serde_json::json!({
        "stream": true,
        "messages": [{ "role": "user", "content": "x".repeat(20_000) }],
    }))
    .unwrap();
    let inner = e2e::chat_request(&body, sent_at).unwrap();
    assert_eq!(inner.len(), 2 * ohttp::MAX_CHUNK_DATA);
    let chunks: Vec<&[u8]> = inner.chunks(ohttp::MAX_CHUNK_DATA).collect();
    ohttp::encapsulate_chunked_request(&config(g), &chunks, &[ikm; 32])
        .unwrap()
        .0
}

/// SECURITY: the chunked path shares the rule. A streamed request sent
/// again is refused undecrypted, whole or chunked. One cut inside its first
/// chunk authenticated nothing and leaves nothing; one cut after a chunk
/// that opened is held as a request that opened, and the bytes it was cut
/// from are refused undecrypted: no part of a request is opened twice while
/// the memory holds it.
#[test]
fn a_chunked_request_is_opened_at_most_once() {
    let gw = g();
    let replay = std::sync::Mutex::new(e2e::ReplayGuard::new(120, 8));
    let request = sealed_stream(&gw, 1);
    assert!(gw.open_stream_once(&request, NOW, &replay).is_ok());
    assert!(matches!(
        gw.open_stream_once(&request, NOW, &replay),
        Err(E2eError::Replay(_))
    ));
    assert!(matches!(
        gw.open_once(&request, NOW, &replay),
        Err(E2eError::Replay(_))
    ));
    assert_eq!(let_through(&replay), 1);

    let other = sealed_stream(&gw, 2);
    let in_the_first_chunk = &other[..ohttp::HEADER_LEN + 32 + 1000];
    assert!(matches!(
        gw.open_stream_once(in_the_first_chunk, NOW, &replay),
        Err(E2eError::Ohttp(_))
    ));
    assert_eq!(replay.lock().unwrap().len(), 1, "nothing authenticated");
    let after_the_first_chunk = &other[..other.len() - 10];
    assert!(matches!(
        gw.open_stream_once(after_the_first_chunk, NOW, &replay),
        Err(E2eError::Ohttp(_))
    ));
    assert_eq!(replay.lock().unwrap().len(), 2, "a chunk of it opened");
    assert_eq!(let_through(&replay), 3);
    assert!(matches!(
        gw.open_stream_once(&other, NOW, &replay),
        Err(E2eError::Replay(_))
    ));
    assert_eq!(let_through(&replay), 3, "its first chunk was opened twice");
    assert_eq!(bodies_read(&replay), 1);
}

/// SECURITY: a chunked copy cut after its first chunk holds its request's
/// key, and its date is never judged. While the memory holds the key, two
/// windows of both clocks, the original is refused unopened. Past them its
/// date decides: an original dated when the copy came is stale by then, and
/// one dated more than a window ahead of the clock the copy came at is in
/// the window and opens, once. Either way the request gets one answer at
/// most: the copy got none. A failure of the first half is an original
/// opened while its key is held; of the second, an exception the texts do
/// not say.
#[test]
fn a_cut_chunked_copy_holds_the_original_two_windows_then_its_date_decides() {
    use std::sync::atomic::Ordering::SeqCst;
    let gw = g();
    let (replay, monotonic) = replay_on_a_clock(120, 8);
    let on_time = sealed_stream_at(&gw, 1, NOW);
    // Sealed by a caller whose clock runs 300 s ahead of the TD's.
    let ahead = sealed_stream_at(&gw, 2, NOW + 300);
    for request in [&on_time, &ahead] {
        let cut = &request[..request.len() - 10];
        assert!(matches!(
            gw.open_stream_once(cut, NOW, &replay),
            Err(E2eError::Ohttp(_))
        ));
    }
    assert_eq!(replay.lock().unwrap().len(), 2, "a chunk of each opened");
    assert_eq!(let_through(&replay), 2);

    // Two windows less a second on both clocks: held, refused unopened.
    // Only `ahead` is in the window there; `let_through` shows neither was
    // opened.
    monotonic.store(239, SeqCst);
    for request in [&on_time, &ahead] {
        assert!(matches!(
            gw.open_stream_once(request, NOW + 240, &replay),
            Err(E2eError::Replay(_))
        ));
    }
    assert_eq!(let_through(&replay), 2, "opened while its key is held");

    // Past the hold on both clocks, at NOW + 241: decrypted again, and the
    // date decides.
    monotonic.store(240, SeqCst);
    let stale = gw.open_stream_once(&on_time, NOW + 241, &replay);
    assert!(
        matches!(&stale, Err(E2eError::Replay(why)) if why.contains("before the latest time")),
        "{:?}",
        stale.err()
    );
    assert_eq!(bodies_read(&replay), 0, "the stale one's body was read");
    // Dated more than a window ahead of NOW, where the copy came: in the
    // window at NOW + 241, it opens.
    assert!(gw.open_stream_once(&ahead, NOW + 241, &replay).is_ok());
    assert_eq!(let_through(&replay), 4);
    assert_eq!(bodies_read(&replay), 1, "`ahead`'s body, read once");
    // Once: held again from its opening.
    assert!(matches!(
        gw.open_stream_once(&ahead, NOW + 241, &replay),
        Err(E2eError::Replay(_))
    ));
    assert_eq!(let_through(&replay), 4);
}

/// The TD's boot binding, as a key document names it.
const BOOT: e2e::Boot = e2e::Boot {
    nonce: [4; 32],
    tls_spki_sha256: [5; 32],
    config_sha256: [6; 32],
};

/// SECURITY (step 4 of docs/sdk-e2e.md): each input moves the binding, the
/// boot binding's fields too, so a key document naming another session
/// config, boot nonce or TLS key does not match the TD's quote.
#[test]
fn the_binding_changes_with_each_of_its_inputs() {
    let cfg = Gateway::from_seed(&SEED).key_config();
    let other_cfg = Gateway::from_seed(&[8; 32]).key_config();
    let bind = |cfg: &[u8], nonce: [u8; 32], pk: [u8; 32], boot: e2e::Boot| {
        e2e::key_binding(cfg, &nonce, &pk, &boot)
    };
    let base = bind(&cfg, [1; 32], [2; 32], BOOT);
    assert_ne!(base, bind(&other_cfg, [1; 32], [2; 32], BOOT));
    assert_ne!(base, bind(&cfg, [3; 32], [2; 32], BOOT));
    assert_ne!(base, bind(&cfg, [1; 32], [3; 32], BOOT));
    for (boot, what) in [
        (
            e2e::Boot {
                nonce: [7; 32],
                ..BOOT
            },
            "boot nonce",
        ),
        (
            e2e::Boot {
                tls_spki_sha256: [7; 32],
                ..BOOT
            },
            "TLS key",
        ),
        (
            e2e::Boot {
                config_sha256: [7; 32],
                ..BOOT
            },
            "session config",
        ),
    ] {
        assert_ne!(base, bind(&cfg, [1; 32], [2; 32], boot), "{what}");
    }
    assert_eq!(base, bind(&cfg, [1; 32], [2; 32], BOOT));
}

/// The key binding spelled out, as a verifier in another language hashes it.
#[test]
fn the_key_binding_is_sha512_over_its_spelled_layout() {
    use sha2::{Digest, Sha512};
    let cfg = Gateway::from_seed(&SEED).key_config();
    let mut h = Sha512::new();
    h.update(b"x0ne-e2e/v2/ohttp-key\0");
    h.update((cfg.len() as u16).to_be_bytes());
    h.update(&cfg);
    h.update([1; 32]);
    h.update([2; 32]);
    h.update(BOOT.nonce);
    h.update(BOOT.tls_spki_sha256);
    h.update(BOOT.config_sha256);
    let want: [u8; 64] = h.finalize().into();
    assert_eq!(e2e::BINDING_LABEL, b"x0ne-e2e/v2/ohttp-key");
    assert_eq!(e2e::key_binding(&cfg, &[1; 32], &[2; 32], &BOOT), want);
}

#[test]
fn binary_http_refuses_what_it_does_not_speak() {
    // Indeterminate-length request (framing 2).
    assert_eq!(bhttp::Request::decode(&[2]), Err(BhttpError::Framing(2)));
    // A request where a response is expected.
    assert_eq!(bhttp::Response::decode(&[0]), Err(BhttpError::Framing(0)));
    // Informational status.
    assert_eq!(
        bhttp::Response::decode(&[1, 0x40, 100]),
        Err(BhttpError::Status(100))
    );
    // Trailers.
    let mut with_trailer = bhttp::Response {
        status: 200,
        headers: vec![],
        content: b"x".to_vec(),
    }
    .encode(0);
    with_trailer.pop();
    with_trailer.extend_from_slice(&[4, 1, b'a', 1, b'b']);
    assert_eq!(
        bhttp::Response::decode(&with_trailer),
        Err(BhttpError::Trailers)
    );
    // A non-zero byte in the padding.
    let mut padded = bhttp::Response {
        status: 200,
        headers: vec![],
        content: b"x".to_vec(),
    }
    .encode(64);
    padded[60] = 1;
    assert_eq!(
        bhttp::Response::decode(&padded),
        Err(BhttpError::Padding(60))
    );
    // A content length past the message.
    assert_eq!(
        bhttp::Response::decode(&[1, 0x40, 200, 0, 0x44, 0]),
        Err(BhttpError::Truncated("content"))
    );
    // A content length past the bound, refused before any allocation.
    let mut huge = vec![1, 0x40, 200, 0];
    bhttp::put_varint(&mut huge, (bhttp::MAX_CONTENT_BYTES + 1) as u64);
    assert!(matches!(
        bhttp::Response::decode(&huge),
        Err(BhttpError::TooLong {
            what: "content",
            ..
        })
    ));
    // Too many fields.
    let many: Vec<(String, String)> = (0..=bhttp::MAX_FIELDS)
        .map(|i| (format!("h{i}"), "v".into()))
        .collect();
    let r = bhttp::Response {
        status: 200,
        headers: many,
        content: vec![],
    }
    .encode(0);
    assert_eq!(
        bhttp::Response::decode(&r),
        Err(BhttpError::Fields(bhttp::MAX_FIELDS))
    );
}

#[test]
fn binary_http_round_trips_with_padding() {
    let req = bhttp::Request {
        method: "POST".into(),
        scheme: "https".into(),
        authority: String::new(),
        path: "/v1/chat/completions".into(),
        headers: vec![("content-type".into(), "application/json".into())],
        content: vec![0x7b; 70_000],
    };
    let bytes = req.encode(1 << 17);
    assert_eq!(bytes.len(), 1 << 17);
    assert_eq!(bhttp::Request::decode(&bytes).unwrap(), req);
    for v in [
        0u64,
        63,
        64,
        16383,
        16384,
        (1 << 30) - 1,
        1 << 30,
        (1 << 62) - 1,
    ] {
        let mut b = Vec::new();
        bhttp::put_varint(&mut b, v);
        assert_eq!(
            b.len(),
            match v {
                0..=63 => 1,
                64..=16383 => 2,
                16384..=0x3fff_ffff => 4,
                _ => 8,
            }
        );
    }
}

/// SECURITY: a key configuration whose public key has low order would give
/// every sender the same shared secret (RFC 9180 §7.1.4). HPKE refuses it
/// at seal time; the SDK must refuse it when it reads the configuration, so
/// a verdict never says "verified" about such a key.
#[test]
fn a_key_configuration_with_a_low_order_public_key_is_refused() {
    let mut one = [0u8; 32];
    one[0] = 1;
    let mut minus_one = [0xff_u8; 32];
    minus_one[0] = 0xec;
    minus_one[31] = 0x7f; // p - 1, order 4
    for low in [[0u8; 32], one, minus_one] {
        let cfg = KeyConfig {
            key_id: 1,
            public_key: low,
        };
        assert!(
            KeyConfig::parse(&cfg.encode()).is_err(),
            "{:02x?}",
            &low[..4]
        );
    }
    let honest = Gateway::from_seed(&SEED).key_config();
    assert!(KeyConfig::parse(&honest).is_ok());
}

fn sealed_chat(g: &Gateway, body: &[u8]) -> Vec<u8> {
    let inner = e2e::chat_request(body, NOW).unwrap();
    ohttp::encapsulate_request(&config(g), &inner, &[1; 32])
        .unwrap()
        .0
}

/// The gateway forwards a JSON object, as its documentation says, whoever
/// sealed it: the public OHTTP API seals any bytes, not only `Client`'s.
#[test]
fn the_gateway_refuses_a_body_that_is_not_a_json_object() {
    let g = Gateway::from_seed(&SEED);
    assert!(g.open(&sealed_chat(&g, &chat("hi"))).is_ok(), "control");
    for body in [
        &b"this is not json"[..],
        b"",
        b"{",
        b"{} {}",
        b"[]",
        b"\"hi\"",
        br#"{"stream":false,"stream":true}"#,
    ] {
        assert!(
            matches!(g.open(&sealed_chat(&g, body)), Err(E2eError::Refused(_))),
            "{}",
            String::from_utf8_lossy(body)
        );
    }
}

/// A string the JSON grammar allows but no text holds, a lone surrogate
/// (`\ud800`), is refused at opening, by `Client::seal_chat`'s rule: the TD
/// never opens a question it then cannot read.
/// A surrogate pair is text, and opens.
#[test]
fn the_gateway_refuses_a_lone_surrogate_as_the_client_does() {
    let g = Gateway::from_seed(&SEED);
    for content in [r"\ud800", r"\udc00", r"a\ud800b", r"\ud800\u0041"] {
        let body = format!(r#"{{"messages":[{{"role":"user","content":"{content}"}}]}}"#);
        assert!(
            matches!(
                g.open(&sealed_chat(&g, body.as_bytes())),
                Err(E2eError::Refused(_))
            ),
            "{content} opened"
        );
    }
    let pair = br#"{"messages":[{"role":"user","content":"\ud83d\ude00"}]}"#;
    assert!(g.open(&sealed_chat(&g, pair)).is_ok(), "a pair is text");
}

/// One sealed answer per question: `Client` refuses `stream: true`, and so
/// does the gateway, for a request sealed without `Client`.
#[test]
fn the_gateway_refuses_a_streamed_request_as_the_client_does() {
    let g = Gateway::from_seed(&SEED);
    let refused = sealed_chat(&g, br#"{"stream":true,"messages":[]}"#);
    assert!(
        matches!(g.open(&refused), Err(E2eError::Refused(why)) if why.contains("stream")),
        "stream: true forwarded"
    );
    assert!(g
        .open(&sealed_chat(&g, br#"{"stream":false,"messages":[]}"#))
        .is_ok());
}

/// A refusal leaves the TD in clear, to the carrier: it names no byte of
/// the question it refused.
#[test]
fn a_refused_body_is_not_echoed_in_the_refusal() {
    let g = Gateway::from_seed(&SEED);
    for body in [
        &br#"{"messages":[{"role":"user","content":"SECRET-WORD"}],"stream":"SECRET-WORD"}"#[..],
        br#"{"messages":"SECRET-WORD" SECRET-WORD"#,
    ] {
        let Err(e) = g.open(&sealed_chat(&g, body)) else {
            panic!("opened {}", String::from_utf8_lossy(body))
        };
        assert!(!e.to_string().contains("SECRET"), "{e}");
    }
}

/// The whole path and the streamed path open their own requests only: a
/// chunked request asks to stream, a whole one does not, and neither
/// opens under the other's labels.
#[test]
fn the_whole_and_the_streamed_paths_open_their_own_requests_only() {
    let g = Gateway::from_seed(&SEED);
    let streamed = e2e::chat_request(br#"{"stream":true,"messages":[]}"#, NOW).unwrap();
    let whole = e2e::chat_request(br#"{"messages":[]}"#, NOW).unwrap();
    let chunked = |inner: &[u8], ikm: u8| {
        ohttp::encapsulate_chunked_request(&config(&g), &[inner], &[ikm; 32])
            .unwrap()
            .0
    };
    let chunked_streamed = chunked(&streamed, 1);
    assert!(g.open_stream(&chunked_streamed).is_ok());
    assert!(matches!(
        g.open_stream(&chunked(&whole, 2)),
        Err(E2eError::Refused(why)) if why.contains("stream")
    ));
    let (whole_streamed, _) = ohttp::encapsulate_request(&config(&g), &streamed, &[3; 32]).unwrap();
    assert!(g.open_stream(&whole_streamed).is_err());
    assert!(g.open(&chunked_streamed).is_err());
    // Unpadded, refused as on the whole path.
    let mut short = streamed.clone();
    short.truncate(streamed.len() - 1);
    assert!(matches!(
        g.open_stream(&chunked(&short, 4)),
        Err(E2eError::NotPadded { .. })
    ));
}

/// The largest chunked request is the 4 MiB bucket in 256 chunks of 16384
/// bytes: 255 non-final ones, 20 bytes more each, and the final one, 1 byte
/// more. Larger chunks would be refused at 16384 (draft-08 §3).
#[test]
fn the_largest_chunked_request_is_the_largest_bucket_in_chunks_of_16_kib() {
    let g = Gateway::from_seed(&SEED);
    let body = format!(
        r#"{{"stream":true,"messages":[{{"role":"user","content":"{}"}}]}}"#,
        "a".repeat(3 << 20)
    );
    let inner = e2e::chat_request(body.as_bytes(), NOW).unwrap();
    assert_eq!(inner.len(), e2e::MAX_PADDED);
    assert!(ohttp::encapsulate_chunked_request(&config(&g), &[&inner], &[1; 32]).is_err());
    let chunks: Vec<&[u8]> = inner.chunks(ohttp::MAX_CHUNK_DATA).collect();
    assert_eq!(chunks.len(), 256);
    let (sealed, _) = ohttp::encapsulate_chunked_request(&config(&g), &chunks, &[1; 32]).unwrap();
    assert_eq!(sealed.len(), e2e::MAX_SEALED_STREAM_REQUEST);
    assert_eq!(
        e2e::MAX_SEALED_STREAM_REQUEST,
        e2e::MAX_SEALED_REQUEST + 1 + 255 * 20
    );
    assert!(g.open_stream(&sealed).is_ok());
}

/// SECURITY, cost: the client seals a chunked request in chunks of 16384
/// bytes, the final one excepted (`Client::seal_chat_stream`). A request in
/// smaller non-final chunks is refused before any of them is opened: one
/// of one-byte chunks within the route's bound held 233 300 of them, opened
/// in 67.9 ms against 9.4 ms for the largest honest one (an audit, 2026-10-30). A
/// failure is a gateway that decrypts chunks no client writes.
#[test]
fn a_chunked_request_in_chunks_under_16_kib_is_refused_unopened() {
    let g = Gateway::from_seed(&SEED);
    let body = format!(
        r#"{{"stream":true,"messages":[{{"role":"user","content":"{}"}}]}}"#,
        "a".repeat(20_000)
    );
    let inner = e2e::chat_request(body.as_bytes(), NOW).unwrap();
    assert_eq!(inner.len(), 32 * 1024);
    let seal = |chunks: &[&[u8]]| {
        ohttp::encapsulate_chunked_request(&config(&g), chunks, &[1; 32])
            .unwrap()
            .0
    };
    let honest: Vec<&[u8]> = inner.chunks(ohttp::MAX_CHUNK_DATA).collect();
    assert!(g.open_stream(&seal(&honest)).is_ok());
    for size in [1, 100, ohttp::MAX_CHUNK_DATA - 1] {
        let chunks: Vec<&[u8]> = inner.chunks(size).collect();
        let e = g.open_stream(&seal(&chunks)).err().expect("refused");
        assert!(e.to_string().contains("16384"), "{size}: {e}");
    }
    // One short chunk after a full one, its tag broken: refused for its
    // size, so before its tag is checked.
    let (a, rest) = inner.split_at(ohttp::MAX_CHUNK_DATA + 100);
    let mut wire = seal(&[
        &a[..ohttp::MAX_CHUNK_DATA],
        &a[ohttp::MAX_CHUNK_DATA..],
        rest,
    ]);
    // Header, encapsulated key, the first chunk (4-byte length), the second's length.
    let second = ohttp::HEADER_LEN + 32 + 4 + ohttp::MAX_CHUNK_DATA + ohttp::CHUNK_TAG + 2;
    wire[second] ^= 1;
    let e = g.open_stream(&wire).err().expect("refused");
    assert!(e.to_string().contains("16384"), "{e}");
}
