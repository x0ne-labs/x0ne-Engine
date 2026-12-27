//! What the relay holds while it checks a chat body and while the request
//! waits, whatever the body's shape: the bound of the fifth audit of the
//! relay (2026-12-12, findings 1 and 7), measured on the relay's own type
//! (`local_api::ChatBody`) and its count of a decoded form
//! (`local_api::charge`) by this binary's allocator. One test in this
//! binary, so that no other test allocates while it counts.

use hyper::body::Bytes;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use x0ne_infer::local_api::{charge, ChatBody, Decoding, DECODED_AT_MOST, MAX_CHAT_REQUEST};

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

/// `items` repeated as the first `messages` of a chat body, a valid
/// `messages` after them: as many as fit in the largest chat body.
fn twice_messages(item: &str) -> (Vec<u8>, usize) {
    let tail = r#"],"messages":[{"role":"user","content":"hi"}]}"#;
    let head = r#"{"messages":["#;
    let n = (MAX_CHAT_REQUEST - head.len() - tail.len() + 1) / (item.len() + 1);
    let body = format!("{head}{}{tail}", vec![item; n].join(",")).into_bytes();
    assert!(body.len() <= MAX_CHAT_REQUEST, "{}", body.len());
    (body, n)
}

/// A chat body asking for a JSON schema whose compiled form is far larger
/// than its canonical bytes: twelve properties, each an enum of 256
/// two-letter strings, within the 16 KiB a schema takes.
fn schema_body() -> Vec<u8> {
    let letters: Vec<char> = ('a'..='p').collect();
    let values: Vec<String> = letters
        .iter()
        .flat_map(|a| letters.iter().map(move |b| format!("\"{a}{b}\"")))
        .collect();
    assert_eq!(values.len(), 256);
    let enumerated = format!("{{\"enum\":[{}]}}", values.join(","));
    let properties: Vec<String> = (0..12).map(|p| format!("\"p{p}\":{enumerated}")).collect();
    let schema = format!(
        "{{\"type\":\"object\",\"properties\":{{{}}}}}",
        properties.join(",")
    );
    let compact = x0ne_infer::json_schema::canonical(&serde_json::from_str(&schema).unwrap());
    assert!(
        compact.len() <= x0ne_infer::json_schema::MAX_SCHEMA_BYTES,
        "{}",
        compact.len()
    );
    format!(
        "{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"response_format\":\
         {{\"type\":\"json_schema\",\"json_schema\":{{\"name\":\"a\",\"schema\":{schema}}}}}}}"
    )
    .into_bytes()
}

/// The most held beyond its bytes while `body` is checked, and what is
/// held beyond them once checked, as the request waits; whether the check
/// took it. The body is held when the count starts ([`Held::since`]): what
/// is counted is already beyond it. Until 2026-12-13 its size was taken
/// off once more, and every figure of the check was that much too small.
fn checked(body: Vec<u8>) -> (usize, usize, bool) {
    // Its own size exactly, so that what the check frees of it is that.
    let bytes = Bytes::copy_from_slice(&body);
    drop(body);
    let gate = Decoding::new();
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let held = Held::since();
    let read = rt.block_on(async {
        let turn = gate.turn().await;
        ChatBody::read(&turn, bytes, false, "")
    });
    let most = held.most();
    let taken = matches!(&read, Ok((_, Ok(_))));
    let waiting = held.now();
    drop(read);
    (most, waiting, taken)
}

/// A number below `n`, from the xorshift `seed`.
fn next(seed: &mut u64, n: u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed % n
}

/// A drawn JSON value of `depth` levels at most: objects and arrays of
/// drawn sizes, keys of 0 to 3 characters, some given twice, strings with
/// escapes, numbers.
fn drawn_json(seed: &mut u64, depth: usize, out: &mut String) {
    match next(seed, if depth == 0 { 4 } else { 6 }) {
        0 => out.push_str(["1", "-2.5e3", "0", "18446744073709551615"][next(seed, 4) as usize]),
        1 => out.push_str(["true", "null", "false"][next(seed, 3) as usize]),
        2 | 3 => {
            out.push('"');
            for _ in 0..next(seed, 6) {
                out.push_str(["a", "\\n", "\\u00e9", "xyz", "\\\""][next(seed, 5) as usize]);
            }
            out.push('"');
        }
        4 => {
            out.push('[');
            let n = [0, 1, 2, 5, 40][next(seed, 5) as usize];
            for i in 0..n {
                if i > 0 {
                    out.push(',');
                }
                drawn_json(seed, depth - 1, out);
            }
            out.push(']');
        }
        _ => {
            out.push('{');
            let n = [0, 1, 2, 11, 12, 13, 40][next(seed, 7) as usize];
            for i in 0..n {
                if i > 0 {
                    out.push(',');
                }
                let key = ["", "a", "ab", "abc", "a"][next(seed, 5) as usize];
                let twice = next(seed, 3) == 0;
                let key = if twice {
                    key.to_string()
                } else {
                    format!("{key}{i}")
                };
                out.push_str(&format!("\"{key}\":"));
                drawn_json(seed, depth - 1, out);
            }
            out.push('}');
        }
    }
}

/// What the relay's decoding of `body` holds beyond its bytes, as the
/// route's JSON extractor decodes it: at most, and once it is decoded.
fn decoded_form(body: &[u8]) -> (usize, usize) {
    let held = Held::since();
    let decoded = axum::Json::<serde_json::Value>::from_bytes(body);
    let (most, holds) = (held.most(), held.now());
    drop(decoded);
    (most, holds)
}

/// The most the relay's decoding of `body` holds beyond its bytes, as the
/// route's JSON extractor decodes it.
fn decoded_most(body: &[u8]) -> usize {
    let held = Held::since();
    let decoded = axum::Json::<serde_json::Value>::from_bytes(body);
    let most = held.most();
    drop(decoded);
    most
}

#[test]
fn a_chat_body_is_checked_and_waits_within_its_bound_whatever_its_shape() {
    let mut over = Vec::new();
    // The count is an upper bound of what the decoding takes: over drawn
    // shapes, what it held at most is within what was counted and the
    // decoder's own scratch for a string with escapes, a buffer that
    // doubles from 8 bytes: twice the body at most, and 64 bytes.
    let mut seed = 0x0B7_1621_u64;
    for case in 0..400 {
        let mut body = String::new();
        drawn_json(&mut seed, 1 + case % 5, &mut body);
        let counted = charge(body.as_bytes()).unwrap_or(DECODED_AT_MOST);
        let most = decoded_most(body.as_bytes());
        if most > counted + 2 * body.len() + 64 {
            over.push(format!(
                "drawn shape {case}: {most} bytes held decoding {} bytes, {counted} counted: {body}",
                body.len()
            ));
        }
    }
    // Objects of many entries, their keys in the order that leaves std's
    // B-tree nodes fullest and in the one that leaves them emptiest (5 keys
    // a node): the count of an entry past the 12th holds there.
    for entries in [200usize, 3000] {
        for descending in [false, true] {
            let keys: Vec<usize> = if descending {
                (0..entries).rev().collect()
            } else {
                (0..entries).collect()
            };
            let fields: Vec<String> = keys.iter().map(|k| format!("\"{k:05}\":0")).collect();
            let body = format!("{{{}}}", fields.join(","));
            let counted = charge(body.as_bytes()).unwrap_or(DECODED_AT_MOST);
            let most = decoded_most(body.as_bytes());
            if most > counted + 2 * body.len() + 64 {
                over.push(format!(
                    "an object of {entries} entries, descending {descending}: {most} bytes held, \
                     {counted} counted"
                ));
            }
        }
    }
    // The densest body the server's rules take, at the route's largest:
    // taken, and counted within the bound.
    let item = r#"{"role":"","content":""}"#;
    let head = r#"{"messages":["#;
    let n = (MAX_CHAT_REQUEST - head.len() - 2 + 1) / (item.len() + 1);
    let densest = format!("{head}{}]}}", vec![item; n].join(","));
    assert!(densest.len() <= MAX_CHAT_REQUEST);
    let counted = charge(densest.as_bytes()).expect("within the bound");
    println!(
        "MEASURE the densest body the rules take, {n} messages in {} bytes: counted {:.1} MiB, \
         {:.2} times its bytes",
        densest.len(),
        counted as f64 / MIB,
        counted as f64 / densest.len() as f64
    );
    let (most, waiting, taken) = checked(densest.into_bytes());
    assert!(taken, "the densest body the rules take is refused");
    println!(
        "MEASURE it, checked: {:.1} MiB beyond its bytes at most; {waiting} bytes held as it waits",
        most as f64 / MIB
    );
    if most > DECODED_AT_MOST {
        over.push(format!(
            "the densest body the rules take: {:.1} MiB beyond its bytes while checked",
            most as f64 / MIB
        ));
    }
    // Finding 1: the decoded form of a body the check takes, built whole
    // before the check, a first `messages` of any shape replaced by a second.
    for (name, item) in [
        ("110 000 objects of two keys", r#"{"a":"x","b":"x"}"#),
        ("objects of one empty key", r#"{"":0}"#),
    ] {
        let (body, n) = twice_messages(item);
        let (most, _, taken) = checked(body);
        println!(
            "MEASURE {name}: {n} items, {:.1} MiB beyond its bytes while checked, taken {taken}",
            most as f64 / MIB
        );
        if most > DECODED_AT_MOST {
            over.push(format!(
                "{name}: {:.1} MiB beyond its bytes while checked, more than {:.0} MiB",
                most as f64 / MIB,
                DECODED_AT_MOST as f64 / MIB
            ));
        }
    }
    // Finding 7: what a request whose body asks for a schema holds as it
    // waits, beyond its bytes: the schema's canonical form at most.
    let (_, waiting, taken) = checked(schema_body());
    assert!(taken, "the schema's body is a valid request");
    println!(
        "MEASURE a schema of 12 enums of 256 values: {waiting} bytes held beyond its body as it waits"
    );
    let bound = x0ne_infer::json_schema::MAX_SCHEMA_BYTES + 1024;
    if waiting > bound {
        over.push(format!(
            "a request asking a schema holds {waiting} bytes beyond its body as it waits, more \
             than its canonical schema ({bound})"
        ));
    }
    // The seventh audit's finding 6: numbers the serialiser writes longer
    // than they came (`9e15`, four bytes, in eighteen). A body that is an
    // array of them under a field the rules do not take, and one whose
    // schema is: each is refused, and neither the bytes for the TD nor a
    // schema's canonical form is written past the body and 16 448 bytes
    // (a schema's 16 KiB and 64). The check holds at most what its decoding alone holds at
    // most, or, the body let go, its decoded form and the bytes for the
    // TD in their room: no third thing as large.
    let numbers = vec!["9e15"; (MAX_CHAT_REQUEST - 256) / 5].join(",");
    let asked = r#"{"messages":[{"role":"user","content":"hi"}],"response_format":"#;
    for (name, body) in [
        (
            "an array of 9e15 under a field the rules do not take",
            format!(r#"{{"x":[{numbers}]}}"#),
        ),
        (
            "a schema that is an array of 9e15",
            format!(
                r#"{asked}{{"type":"json_schema","json_schema":{{"name":"a","schema":{{"enum":[{numbers}]}}}}}}}}"#
            ),
        ),
    ] {
        let len = body.len();
        assert!(len <= MAX_CHAT_REQUEST, "{name}: {len} bytes");
        let (decoding, decoded) = decoded_form(body.as_bytes());
        let (most, _, taken) = checked(body.into_bytes());
        // What is held beyond the body: the decoding at its most, or, the
        // body let go, the decoded form with the bytes for the TD in their
        // room, which is the body's size at least: the decoded form and
        // what that room adds to the body's size, a schema's bytes at most.
        let beside = x0ne_infer::local_api::FOR_TD_BEYOND;
        let written = decoded + beside;
        println!(
            "MEASURE {name}, {len} bytes: {:.1} MiB beyond its bytes while checked, its decoding \
             alone {:.1} MiB, its decoded form and the room for the TD's bytes {:.1} MiB, taken \
             {taken}",
            most as f64 / MIB,
            decoding as f64 / MIB,
            written as f64 / MIB
        );
        let bound = decoding.max(written) + 4096;
        if taken || most > bound {
            over.push(format!(
                "{name}: {:.1} MiB beyond its bytes while checked, {:.1} MiB more than its \
                 decoding and the bytes for the TD in their room, taken {taken}",
                most as f64 / MIB,
                most.saturating_sub(bound) as f64 / MIB
            ));
        }
    }
    assert!(over.is_empty(), "{over:#?}");
}
