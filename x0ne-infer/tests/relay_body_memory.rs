//! What the relay holds for the chat requests it has: the bytes of their
//! bodies, and one body decoded at a time, measured on the relay's own
//! type (`local_api::ChatBody`, under its gate `local_api::Decoding`) by
//! this binary's allocator. docs/limitations.md says what the relay holds,
//! from the measures printed here, and this test holds them within what it
//! states.
//! One test in this binary, so that no other test allocates while it
//! counts.

use hyper::body::Bytes;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use x0ne_infer::local_api::{line_places, ChatBody, Decoding, DECODED_AT_ONCE, MAX_CHAT_REQUEST};

/// The system's allocator, with the bytes held now and the most held
/// since [`Held::since`].
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to `System` with the caller's arguments; the
// counters are atomics and allocate nothing. `realloc` is the trait's own,
// through `alloc` and `dealloc`: a block that grows counts for its old and
// its new size while it is copied.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc`, passed on.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let live = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
            MOST.fetch_max(live, Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract for `dealloc`, passed on.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The bytes held when it was taken: what is held now, and the most that
/// was held since, are counted from there.
struct Held(usize);

impl Held {
    fn since() -> Self {
        let now = LIVE.load(Relaxed);
        MOST.store(now, Relaxed);
        Self(now)
    }

    fn now(&self) -> usize {
        LIVE.load(Relaxed).saturating_sub(self.0)
    }

    fn most(&self) -> usize {
        MOST.load(Relaxed).saturating_sub(self.0)
    }
}

const MIB: f64 = (1u64 << 20) as f64;

/// A chat body of `messages` messages, each of `text`, as a client sends
/// it: no space between its tokens.
fn body_of(messages: usize, text: &str) -> Vec<u8> {
    let message = format!(r#"{{"role":"user","content":"{text}"}}"#);
    let all = vec![message; messages].join(",");
    format!(r#"{{"messages":[{all}]}}"#).into_bytes()
}

/// The largest chat body made of one long text, as a prompt is.
fn long_body() -> Vec<u8> {
    let frame = body_of(1, "").len();
    let long = body_of(1, &"x".repeat(MAX_CHAT_REQUEST - frame));
    assert_eq!(long.len(), MAX_CHAT_REQUEST);
    long
}

/// The largest chat body made of one-character messages, the densest the
/// relay's check accepts, and how many they are.
fn small_body() -> (Vec<u8>, usize) {
    let one = body_of(2, "x").len() - body_of(1, "x").len();
    let messages = (MAX_CHAT_REQUEST - (body_of(1, "x").len() - one)) / one;
    let small = body_of(messages, "x");
    assert!(small.len() <= MAX_CHAT_REQUEST && small.len() + one > MAX_CHAT_REQUEST);
    (small, messages)
}

/// A chat body of one long text followed by as many spaces: half of the
/// largest size is its JSON, which is all that goes to the TD.
fn spaced_body() -> Vec<u8> {
    let frame = body_of(1, "").len();
    let mut spaced = body_of(1, &"x".repeat(MAX_CHAT_REQUEST / 2 - frame));
    spaced.resize(MAX_CHAT_REQUEST, b' ');
    spaced
}

/// The bytes the decoded form of `body` takes: what the relay's JSON
/// decoding makes of it, which its check of a chat request accepts.
fn decoded_form(body: &[u8]) -> usize {
    let held = Held::since();
    let decoded: serde_json::Value = serde_json::from_slice(body).expect("JSON");
    let takes = held.now();
    let checked = x0ne_infer::openai::request::parse_chat_request(decoded);
    assert!(
        checked.is_ok(),
        "the relay refuses this body: {:?}",
        checked.err()
    );
    takes
}

/// What one body costs the relay through its life, in bytes: while it
/// waits for its turn, the most while it is checked, once it is in its
/// turn.
struct Life {
    waits: usize,
    most_checked: usize,
    in_turn: usize,
    /// The bytes that go to the TD.
    sent: usize,
    /// Sent again, the same bytes, not made again.
    sent_again_as_made: bool,
    /// What it still holds once it has ended.
    ended: usize,
    checked_in: std::time::Duration,
}

/// One body through the relay's own type, as its chat handler takes it:
/// checked as it comes, the bytes for the TD made then, held while it
/// waits, sent and sent again as the same bytes in its turn, dropped at the
/// end. `streaming`: the TD streams, and a body that asks a stream is sent
/// as one.
async fn life_of(body: &[u8], streaming: bool) -> Life {
    let gate = Decoding::new();
    let held = Held::since();
    let came = Bytes::copy_from_slice(body);
    let began = std::time::Instant::now();
    let (waiting, asks) = {
        let turn = gate.turn().await;
        ChatBody::read(&turn, came, streaming, "").expect("JSON")
    };
    let checked_in = began.elapsed();
    assert!(asks.is_ok(), "the relay refuses this body");
    let (waits, most_checked) = (held.now(), held.most());
    // Its turn has come: the bytes for the TD, made as it was checked.
    let sent = waiting.bytes();
    let again = waiting.bytes();
    let sent_again_as_made = sent == again && sent.as_ptr() == again.as_ptr();
    let sent_len = sent.len();
    drop((sent, again));
    let in_turn = held.now();
    drop((waiting, asks));
    Life {
        waits,
        most_checked,
        in_turn,
        sent: sent_len,
        sent_again_as_made,
        ended: held.now(),
        checked_in,
    }
}

/// `bodies` requests at once on `threads` threads, each with its own copy
/// of `body`: all checked as they come, then all in their turn at once,
/// under one gate as the relay has one. The most held from before the
/// first came until all are in their turn, their own bytes included.
fn most_held_at_once(body: &[u8], bodies: usize, threads: usize) -> usize {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(threads)
        .build()
        .expect("a runtime");
    let body: Arc<[u8]> = Arc::from(body);
    let most = runtime.block_on(async {
        let gate = Arc::new(Decoding::new());
        let together = Arc::new(tokio::sync::Barrier::new(bodies));
        let held = Held::since();
        let mut requests = Vec::new();
        for _ in 0..bodies {
            let (body, gate, together) = (body.clone(), gate.clone(), together.clone());
            requests.push(tokio::spawn(async move {
                let came = Bytes::copy_from_slice(&body);
                together.wait().await;
                let (waiting, asks) = {
                    let turn = gate.turn().await;
                    ChatBody::read(&turn, came, true, "").expect("JSON")
                };
                assert!(asks.is_ok());
                // Every request waits with its body, then all get a turn.
                together.wait().await;
                let sent = waiting.bytes();
                together.wait().await;
                drop(sent);
                waiting
            }));
        }
        let mut waiting = Vec::new();
        for request in requests {
            waiting.push(request.await.expect("a request"));
        }
        let most = held.most();
        drop(waiting);
        most
    });
    drop(runtime);
    most
}

/// The relay holds a chat body as its bytes, and decodes one at a time,
/// once.
///
/// One body, each of two shapes at the largest size of its route (2 MiB):
/// one long text, as a prompt is, and as many one-character messages as
/// fit, the densest the relay's check accepts. Its decoded form takes
/// 1.00 and about 23.6 times its bytes. While it checks the body the relay
/// holds the decoded form beside its bytes, for that step only, and makes
/// there the bytes that go to the TD; from then on, waiting and in its
/// turn, it holds those bytes and no more; sent again, the same bytes go;
/// ended, nothing. A third body, half JSON and half the spaces after it,
/// is held from its check in the half that goes to the TD.
///
/// A body that came as a part of a larger buffer, as a small body comes
/// from the HTTP stack, is held as its own bytes, not as that buffer.
///
/// Then a full line of the largest bodies at once (the 65 places behind a
/// TD of one lane), on eight threads, and 32 of the densest: all checked as
/// they come, all in their turn at once. The most the relay holds is their
/// bytes and one body's decoded form, not one a thread nor one a request:
/// one body is decoded at a time ([`DECODED_AT_ONCE`]).
///
/// docs/limitations.md states these multiples and the most the relay
/// holds; a decoder, a check or a handler that changes them past what it
/// states turns this red. Until 2026-12-12 the relay held every waiting
/// request's body decoded: 23.6 times the bytes it counted; until
/// 2026-12-13 it decoded a body twice, to check it and in its turn.
#[test]
fn the_relay_holds_a_chat_body_as_its_bytes_and_decodes_one_at_a_time() {
    let long = long_body();
    let (small, messages) = small_body();
    let multiple = |bytes: usize, body: &[u8]| bytes as f64 / body.len() as f64;
    let spaced = spaced_body();
    let (long_decoded, small_decoded) = (decoded_form(&long), decoded_form(&small));
    let spaced_decoded = decoded_form(&spaced);
    eprintln!(
        "MEASURE a chat body of {} bytes, decoded: one long text {:.2} times its bytes; {messages} \
         messages of one character {:.1} times ({:.1} MiB)",
        long.len(),
        multiple(long_decoded, &long),
        multiple(small_decoded, &small),
        small_decoded as f64 / MIB,
    );
    assert!(
        (1.0..1.01).contains(&multiple(long_decoded, &long)),
        "one long text decodes into {:.3} times its bytes",
        multiple(long_decoded, &long)
    );
    assert!(
        (20.0..28.0).contains(&multiple(small_decoded, &small)),
        "small messages decode into {:.1} times their bytes: docs/limitations.md says 23.6",
        multiple(small_decoded, &small)
    );

    // The embedded catalog, read once by a process whatever its requests are:
    // read here, so that no body's measure holds it.
    assert!(!x0ne_infer::tools::prompted(""));

    // One body through its life: every measure first, then what each must be,
    // the densest shape first.
    let one_thread = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime");
    let mut lives = Vec::new();
    for (shape, body, decoded) in [
        ("one-character messages", &small, small_decoded),
        ("one long text", &long, long_decoded),
        ("one long text and as many spaces", &spaced, spaced_decoded),
    ] {
        for streamed in [false, true] {
            let life = one_thread.block_on(life_of(body, streamed));
            eprintln!(
                "MEASURE {shape}, {} bytes{}: checked in {:?}, {:.2} times its bytes at most; \
                 waits in {:.3} times; in its turn {:.3} times, the {} bytes that go to the TD",
                body.len(),
                if streamed {
                    ", to a TD that streams"
                } else {
                    ""
                },
                life.checked_in,
                multiple(life.most_checked, body),
                multiple(life.waits, body),
                multiple(life.in_turn, body),
                life.sent,
            );
            lives.push((shape, body, decoded, life));
        }
    }
    // The most a step that decodes holds beyond the body's own bytes.
    let mut beyond_its_bytes = 0;
    for (shape, body, decoded, life) in &lives {
        let (shape, body, decoded) = (*shape, *body, *decoded);
        assert!(
            (life.sent..life.sent + 1024).contains(&life.waits),
            "{shape}: a body that waits is held in {} bytes, and {} go to the TD",
            life.waits,
            life.sent,
        );
        assert!(
            life.sent <= body.len() + 64 && (life.sent..life.sent + 1024).contains(&life.in_turn),
            "{shape}: a body in its turn is held in {} bytes, and {} go to the TD of the {} that \
             came",
            life.in_turn,
            life.sent,
            body.len()
        );
        assert!(
            life.sent_again_as_made,
            "{shape}: a request sent again is made ready again, or as other bytes"
        );
        assert!(
            life.ended < 1024,
            "{shape}: a request that ended still holds {} bytes",
            life.ended
        );
        // The decoded form beside the bytes that came, and the bytes that
        // go to the TD while they are made: no second decoded form, no
        // copy more.
        let beside = decoded + 2 * body.len() + body.len() / 4;
        let most = life.most_checked;
        assert!(
            most <= beside,
            "{shape}, checked: {:.2} times its bytes at most, more than its decoded form \
             ({:.2} times) beside two copies of its bytes",
            multiple(most, body),
            multiple(decoded, body)
        );
        beyond_its_bytes = beyond_its_bytes.max(most.saturating_sub(body.len()));
    }

    // What a turn to decode costs the request behind it: a prompt's body.
    let prompt = body_of(1, &"x".repeat(22_400 - body_of(1, "").len()));
    let life = one_thread.block_on(life_of(&prompt, true));
    eprintln!(
        "MEASURE a body of {} bytes, as a prompt of 3 604 tokens is: checked in {:?}",
        prompt.len(),
        life.checked_in
    );

    // A small body that came as a part of a larger buffer.
    let question = body_of(1, "hi");
    let gate = Decoding::new();
    let held = Held::since();
    let mut buffer = vec![b' '; 1 << 20];
    buffer[..question.len()].copy_from_slice(&question);
    let buffer = Bytes::from(buffer);
    let part = buffer.slice(..question.len());
    drop(buffer);
    assert!(held.now() >= 1 << 20, "the part keeps its buffer");
    let (waiting, asks) = one_thread
        .block_on(async {
            let turn = gate.turn().await;
            ChatBody::read(&turn, part, false, "")
        })
        .expect("JSON");
    assert!(asks.is_ok());
    drop(asks);
    assert!(
        held.now() < 4096,
        "a body of {} bytes that came in a buffer of 1 MiB is held in {} bytes",
        question.len(),
        held.now()
    );
    drop(waiting);
    drop(one_thread);

    // Many at once: their bytes, and one decoded form.
    assert_eq!(DECODED_AT_ONCE, 1, "the bodies decoded at once");
    let full = line_places(1);
    for (shape, body, bodies) in [
        ("one long text", &long, full),
        ("one-character messages", &small, 32),
    ] {
        let began = std::time::Instant::now();
        let most = most_held_at_once(body, bodies, 8);
        let theirs = bodies * body.len();
        eprintln!(
            "MEASURE {bodies} bodies of {shape} at once on 8 threads, {:.0} MiB of bodies: {:.1} \
             MiB held at most, {:.1} MiB beyond their bytes ({:?})",
            theirs as f64 / MIB,
            most as f64 / MIB,
            most.saturating_sub(theirs) as f64 / MIB,
            began.elapsed(),
        );
        // Their bytes, what the one step that decodes holds beyond them,
        // and 2 % for what the tasks themselves take.
        let at_most = theirs + beyond_its_bytes + theirs / 50;
        assert!(
            most <= at_most,
            "{bodies} bodies of {shape} at once: {:.1} MiB held at most, more than their {:.0} \
             MiB and one body decoded ({:.1} MiB beyond its bytes): more than one is decoded at \
             a time, or a request holds more than its bytes",
            most as f64 / MIB,
            theirs as f64 / MIB,
            beyond_its_bytes as f64 / MIB,
        );
        assert!(most >= theirs, "the bodies themselves were not held");
    }
    eprintln!(
        "MEASURE the {full} places behind a TD of one lane hold chat bodies in {:.1} MiB at \
         most: their bytes, and {:.1} MiB beyond them while one is decoded",
        (full * MAX_CHAT_REQUEST + beyond_its_bytes) as f64 / MIB,
        beyond_its_bytes as f64 / MIB,
    );
}
