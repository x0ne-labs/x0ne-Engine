//! The Engine's copies of a client's text are zeroed before they are freed.
//!
//! This test binary's allocator searches every block as it is freed, while a
//! test has armed it, and counts the blocks that still hold a witness: a
//! run of the prompt, of the generated text, of the generated token ids or
//! of a row of logits. Its `realloc` always moves a block, so that a buffer
//! that grows leaves a freed block behind as it may on any allocator. Every
//! block it hands out is zeroed first, so that a witness found in a freed
//! block was written there while the test ran. The search is the C
//! library's `memmem`, declared here for Linux only; elsewhere the tests
//! are ignored.
//!
//! What it measures, and what it cannot:
//! - Each test drives Engine code alone where it can (a prompt, the sampler,
//!   the stream's body) or through a tokenizer that holds no whole copy of
//!   the witness (no decoder: its decode writes the one string it returns).
//!   A copy the tokenizer, serde or the HTTP stack makes of a whole witness
//!   would count too; these tests do not reach those paths.
//! - A zeroed block is read just before it is freed. What a buffer held
//!   before it was written over in place, or what the kernel or a swap file
//!   kept, is not read; nor are registers or the stack.
//! - The candle backend's loop and the whole answer's JSON are not driven
//!   here: they need a model, or the server.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst};
use std::sync::Mutex;

use zeroize::Zeroizing;

/// Patterns a block is searched for, `MAX_LEN` bytes each at most.
const PATTERNS: usize = 4;
const MAX_LEN: usize = 64;

static ARMED: AtomicBool = AtomicBool::new(false);
static PATTERN: [[AtomicU8; MAX_LEN]; PATTERNS] =
    [const { [const { AtomicU8::new(0) }; MAX_LEN] }; PATTERNS];
static PATTERN_LEN: [AtomicUsize; PATTERNS] = [const { AtomicUsize::new(0) }; PATTERNS];
static HITS: [AtomicUsize; PATTERNS] = [const { AtomicUsize::new(0) }; PATTERNS];

/// One test at a time arms the allocator.
static ONE: Mutex<()> = Mutex::new(());

#[cfg(target_os = "linux")]
extern "C" {
    /// The first `needlelen` bytes at `needle` as they first occur in the
    /// `haystacklen` bytes at `haystack`, or null (glibc and musl both have it).
    fn memmem(
        haystack: *const std::ffi::c_void,
        haystacklen: usize,
        needle: *const std::ffi::c_void,
        needlelen: usize,
    ) -> *mut std::ffi::c_void;
}

/// Counts the `len` bytes at `block` once for each pattern they hold.
/// Allocates nothing, and reads none of them as a Rust value: the C library
/// searches them.
///
/// # Safety
///
/// `block` is valid for reads of `len` bytes.
#[cfg(target_os = "linux")]
unsafe fn scan(block: *const u8, len: usize) {
    for k in 0..PATTERNS {
        let n = PATTERN_LEN[k].load(SeqCst);
        if n == 0 || len < n {
            continue;
        }
        // Zeroed when dropped: left on the stack, this copy of the witness could
        // end in the padding of a block made next (a channel's), and count.
        let mut needle = Zeroizing::new([0u8; MAX_LEN]);
        for (i, b) in needle[..n].iter_mut().enumerate() {
            *b = PATTERN[k][i].load(SeqCst);
        }
        // SAFETY: `block` is valid for `len` bytes (the caller's promise),
        // `needle` for `n`; `memmem` only reads them. See the allocator's
        // SAFETY for why the block's bytes may be read this way.
        let at = unsafe { memmem(block.cast(), len, needle.as_ptr().cast(), n) };
        if !at.is_null() {
            HITS[k].fetch_add(1, SeqCst);
        }
    }
}

/// No search off Linux: the tests are ignored there.
#[cfg(not(target_os = "linux"))]
unsafe fn scan(_block: *const u8, _len: usize) {}

struct Scanning;

// SAFETY: every call goes to `System` with the layout it was given, so the
// blocks are `System`'s and are freed with the layouts they were made with.
// Every block handed out is initialized: `alloc` asks `System` for a zeroed
// one, and `realloc` moves into a block made by `alloc`, the bytes past the
// ones it copies left zero. `dealloc` hands the block it is given, still
// allocated and `layout.size()` bytes long, to `scan` before it frees it.
// The block is never read as Rust values: the program may have left some of
// its bytes uninitialized to Rust since (the padding of a value written
// into it, a `MaybeUninit` written over it), and to make a `&[u8]` of such
// bytes is undefined behaviour, whatever the memory holds. `scan` passes a
// pointer and a length to `memmem`, a foreign function whose body the
// compiler does not see; C reads the bytes as `unsigned char`, which has no
// trap representation, so each byte reads as what the memory holds. The
// copy `realloc` makes is `copy_nonoverlapping`, an untyped copy, which may
// copy uninitialized bytes.
unsafe impl GlobalAlloc for Scanning {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ARMED.load(SeqCst) && layout.size() > 0 {
            // SAFETY: the block is allocated and `layout.size()` bytes long.
            unsafe { scan(ptr, layout.size()) };
        }
        unsafe { System.dealloc(ptr, layout) }
    }
    /// Always a new block, zeroed: the old one is copied into it and freed
    /// through `dealloc`, searched.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let Ok(grown) = Layout::from_size_align(new_size, layout.align()) else {
            return std::ptr::null_mut();
        };
        let to = unsafe { self.alloc(grown) };
        if !to.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, to, layout.size().min(new_size));
                self.dealloc(ptr, layout);
            }
        }
        to
    }
}

#[global_allocator]
static GLOBAL: Scanning = Scanning;

/// Disarms on drop, a panic included.
struct Armed;
impl Drop for Armed {
    fn drop(&mut self) {
        ARMED.store(false, SeqCst);
    }
}

/// Runs `f` with the allocator armed for `patterns`; the blocks freed
/// meanwhile that held each one.
fn freed_holding(patterns: &[&[u8]], f: impl FnOnce()) -> Vec<usize> {
    assert!(patterns.len() <= PATTERNS);
    for k in 0..PATTERNS {
        let p = patterns.get(k).copied().unwrap_or_default();
        assert!(p.len() <= MAX_LEN);
        for (i, b) in p.iter().enumerate() {
            PATTERN[k][i].store(*b, SeqCst);
        }
        PATTERN_LEN[k].store(p.len(), SeqCst);
        HITS[k].store(0, SeqCst);
    }
    {
        ARMED.store(true, SeqCst);
        let _armed = Armed;
        f();
    }
    (0..patterns.len()).map(|k| HITS[k].load(SeqCst)).collect()
}

fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    ONE.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The bytes of `xs`, little-endian: a row or ids as they sit in memory.
fn le_f32(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn le_u32(xs: &[u32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The allocator finds a witness left in a freed block, grown or dropped:
/// without this, a zero below would prove nothing.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn the_scan_finds_a_witness_left_in_a_freed_block() {
    let _one = one_at_a_time();
    let witness = b"SCAN-WITNESS-0e5d";
    let hits = freed_holding(&[witness], || {
        let mut s = String::new();
        for _ in 0..40 {
            s.push_str("SCAN-WITNESS-0e5d");
        }
        drop(s);
    });
    // Each growth past the first copy, and the drop.
    assert!(hits[0] >= 3, "{hits:?}");
    let hits = freed_holding(&[witness], || {
        drop(Zeroizing::new(String::from("SCAN-WITNESS-0e5d")));
    });
    assert_eq!(hits, [0]);
}

/// The rendered prompt: built in pieces, grown, cloned, dropped.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_prompt_leaves_no_copy_when_it_grows_or_is_dropped() {
    use x0ne_infer::prompt::Prompt;
    let _one = one_at_a_time();
    const W: &str = "PROMPT-WITNESS-7b2e";
    let hits = freed_holding(&[W.as_bytes()], || {
        let mut p = Prompt::new();
        for _ in 0..50 {
            p.push_control("<|im_start|>");
            p.push_text(W);
            p.push_control("<|im_end|>");
        }
        let mut q = Prompt::text(String::from(W));
        q.push_prompt(&p);
        let r = q.clone();
        let s: Prompt = W.into();
        let t: Prompt = String::from(W).into();
        assert!(r.parts().len() > 100 && s.as_str() == W && t == W);
        drop((p, q, r, s, t));
    });
    assert_eq!(hits, [0], "freed blocks that held the prompt");
}

/// SECURITY: the SDK's Binary HTTP request of a chat body,
/// which holds the question and, toward a TD of the scope `sealed_caller`,
/// the client session's batch secret (`x0ne.batch_secret`), leaves no copy
/// of the body in a freed block: the body copied into the request, and the
/// request encoded once to measure it, are wiped before they are freed;
/// what the caller keeps is the caller's. A secret's own bytes, held by
/// `BatchSecret`, live in no heap block. A failure is a client whose copies
/// of its secret or its question outlive the request in freed memory.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_sealed_requests_body_leaves_no_copy_of_its_batch_secret() {
    let _one = one_at_a_time();
    const SECRET: &str = "5ec7e75ec7e75ec7e75ec7e75ec7e75ec7e75ec7e75ec7e75ec7e75ec7e75ec7";
    const QUESTION: &str = "QUESTION-WITNESS-41c9";
    let body = Zeroizing::new(
        format!(
            r#"{{"messages":[{{"role":"user","content":"{QUESTION}"}}],"x0ne":{{"batch_secret":"{SECRET}"}}}}"#
        )
        .into_bytes(),
    );
    let hits = freed_holding(&[SECRET.as_bytes(), QUESTION.as_bytes()], || {
        for _ in 0..3 {
            let request =
                Zeroizing::new(x0ne_sdk::e2e::chat_request(&body, 1_800_000_000).unwrap());
            assert!(request
                .windows(SECRET.len())
                .any(|w| w == SECRET.as_bytes()));
        }
        let secret = x0ne_sdk::e2e::BatchSecret::new(Zeroizing::new([0x5e; 32])).unwrap();
        drop(secret);
    });
    assert_eq!(
        hits,
        [0, 0],
        "freed blocks that held the secret, the question"
    );
}

/// SECURITY: what a request with tools holds of its client is wiped: a tool's
/// name and description, a call's arguments and id, a result, once its prompt
/// is written and when it is refused. A failure is a tool's result left in a
/// freed block, where a question is not.
#[test]
#[cfg_attr(not(target_os = "linux"), ignore = "memmem is declared for Linux")]
fn a_request_with_tools_leaves_no_copy_of_them() {
    use x0ne_infer::openai::request::{parse_chat_request_for, Reads};
    let _one = one_at_a_time();
    const NAME: &str = "NAME-WITNESS-77a1";
    const ARGUMENT: &str = "ARGUMENT-WITNESS-0b52";
    const ID: &str = "ID-WITNESS-e3f4";
    const RESULT: &str = "RESULT-WITNESS-5d6c";
    let body = |choice: &str| {
        serde_json::json!({"tool_choice": choice,
            "tools": [{"type": "function", "function": {"name": NAME, "description": NAME,
                "parameters": {"type": "object", "properties": {ARGUMENT: {"title": NAME}}}}}],
            "messages": [{"role": "user", "content": RESULT},
                {"role": "assistant", "content": null, "tool_calls": [{"id": ID,
                    "type": "function", "function": {"name": NAME,
                        "arguments": format!("{{\"{ARGUMENT}\": \"{ARGUMENT}\"}}")}}]},
                {"role": "tool", "tool_call_id": ID, "content": RESULT}]})
    };
    let witnesses = [NAME, ARGUMENT, ID, RESULT].map(str::as_bytes);
    let read = body("auto");
    let hits = freed_holding(&witnesses, || {
        let request = parse_chat_request_for(read, Reads::Tools).unwrap();
        let prompt = request.tools.as_ref().unwrap().prompt();
        assert!([NAME, ARGUMENT, RESULT]
            .iter()
            .all(|w| prompt.as_str().contains(w)));
    });
    assert_eq!(hits, [0; 4], "read: a name, an argument, an id, a result");
    // Refused once its tools and messages are read.
    let mut thinking = body("auto");
    thinking["chat_template_kwargs"] = serde_json::json!({"enable_thinking": true});
    for refused in [body("required"), thinking] {
        let hits = freed_holding(&witnesses, || {
            assert!(parse_chat_request_for(refused, Reads::Tools).is_err());
        });
        assert_eq!(
            hits, [0; 4],
            "refused: a name, an argument, an id, a result"
        );
    }
}

/// A batch secret's text and a question, as witnesses.
const SECRET_HEX: &str = "5ec7e75ec7e75ec7e75ec7e75ec7e75ec7e75ec7e75ec7e75ec7e75ec7e75ec7";
const ASKED: &str = "QUESTION-WITNESS-9d04";

/// A chat body naming [`SECRET_HEX`] under `x0ne.batch_secret`, asking to
/// stream or not.
fn body_with_secret(stream: bool) -> Zeroizing<Vec<u8>> {
    Zeroizing::new(
        format!(
            r#"{{"messages":[{{"role":"user","content":"{ASKED}"}}],"stream":{stream},"x0ne":{{"batch_secret":"{SECRET_HEX}"}}}}"#
        )
        .into_bytes(),
    )
}

/// SECURITY: the TD's end of the sealed route, opening a
/// request whose body seals a batch secret, whole or chunked, leaves no
/// copy of the secret's text or of the question in a freed block: the
/// check of the body (one JSON object of text whose `stream` is right)
/// reads it without copying its strings, and the body is held in wiped
/// memory from the moment it is decoded, a body the check refuses too. Then
/// the TD's own reading of the opened body (`batch_secret::take`) wipes the
/// secret's text it took out. A failure is a secret, or a question, left in
/// freed memory by the opening of a sealed request.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_gateway_that_opens_a_batch_secret_leaves_no_copy_of_it() {
    use x0ne_sdk::{e2e, ohttp};
    let _one = one_at_a_time();
    let gateway = e2e::Gateway::from_seed(&[0x29; 32]);
    let config = ohttp::KeyConfig::parse(&gateway.key_config()).unwrap();
    let now = 1_800_000_000;
    let whole = |stream: bool| {
        let inner = Zeroizing::new(e2e::chat_request(&body_with_secret(stream), now).unwrap());
        ohttp::encapsulate_request(&config, &inner, &[0x31; 32])
            .unwrap()
            .0
    };
    let chunked = {
        let inner = Zeroizing::new(e2e::chat_request(&body_with_secret(true), now).unwrap());
        let chunks: Vec<&[u8]> = inner.chunks(ohttp::MAX_CHUNK_DATA).collect();
        ohttp::encapsulate_chunked_request(&config, &chunks, &[0x32; 32])
            .unwrap()
            .0
    };
    let (sealed, refused) = (whole(false), whole(true));
    let hits = freed_holding(&[SECRET_HEX.as_bytes(), ASKED.as_bytes()], || {
        let (opened, _) = gateway.open(&sealed).unwrap();
        assert!(opened.body.windows(64).any(|w| w == SECRET_HEX.as_bytes()));
        drop(opened);
        let (opened, _) = gateway.open_stream(&chunked).unwrap();
        drop(opened);
        // stream: true on the whole route: refused at the check.
        assert!(gateway.open(&refused).is_err());
    });
    assert_eq!(
        hits,
        [0, 0],
        "freed blocks that held the secret, the question"
    );
    let identity = x0ne_infer::binding::SessionIdentity::generate([0x41; 32], [0x42; 32]);
    let boot = x0ne_infer::binding::BindingV2::of(&identity, [0x43; 32], [0x44; 32]);
    let key = x0ne_infer::batch_secret::BootKey::draw().unwrap();
    let (opened, _) = gateway.open(&sealed).unwrap();
    let mut body: serde_json::Value = serde_json::from_slice(&opened.body).unwrap();
    drop(opened);
    let hits = freed_holding(&[SECRET_HEX.as_bytes()], || {
        let taken = x0ne_infer::batch_secret::take(&key, &boot, &mut body);
        assert!(matches!(taken, x0ne_infer::backend::BatchKey::Sealed(_)));
    });
    assert_eq!(hits, [0], "freed blocks that held the secret the TD took");
}

/// A second secret's text, a witness of its own.
const SECOND_HEX: &str = "dd02dd02dd02dd02dd02dd02dd02dd02dd02dd02dd02dd02dd02dd02dd02dd02";

/// SECURITY: a sealed body the gateway refuses
/// leaves no copy of a secret in a freed block. One that names
/// `x0ne.batch_secret` twice is refused at the opening, before any value of
/// it is kept, so the TD's reading of the body (`batch_secret::take`, after
/// `serde_json::Value`) never meets it: a key given twice anywhere in a
/// sealed body is refused. One whose `stream` holds the secret's text in
/// place of a boolean is refused with a message that quotes none of it. A
/// failure is a secret left in freed memory by a duplicate the parse
/// replaced, or by an error that quoted it.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_sealed_body_with_a_secret_twice_or_in_a_bad_field_leaves_no_copy_of_it() {
    use x0ne_sdk::{e2e, ohttp};
    let _one = one_at_a_time();
    let gateway = e2e::Gateway::from_seed(&[0x2a; 32]);
    let config = ohttp::KeyConfig::parse(&gateway.key_config()).unwrap();
    let seal = |body: String| {
        let body = Zeroizing::new(body.into_bytes());
        let inner = Zeroizing::new(e2e::chat_request(&body, 1_800_000_000).unwrap());
        ohttp::encapsulate_request(&config, &inner, &[0x33; 32])
            .unwrap()
            .0
    };
    let twice = seal(format!(
        r#"{{"messages":[{{"role":"user","content":"{ASKED}"}}],"x0ne":{{"batch_secret":"{SECRET_HEX}","batch_secret":"{SECOND_HEX}"}}}}"#
    ));
    let nested_twice = seal(format!(
        r#"{{"messages":[{{"role":"user","content":"{ASKED}","content":"{SECOND_HEX}"}}],"x0ne":{{"batch_secret":"{SECRET_HEX}"}}}}"#
    ));
    let in_stream = seal(format!(
        r#"{{"messages":[{{"role":"user","content":"{ASKED}"}}],"stream":"{SECOND_HEX}"}}"#
    ));
    let identity = x0ne_infer::binding::SessionIdentity::generate([0x41; 32], [0x42; 32]);
    let boot = x0ne_infer::binding::BindingV2::of(&identity, [0x43; 32], [0x44; 32]);
    let key = x0ne_infer::batch_secret::BootKey::draw().unwrap();
    let mut refused = Vec::new();
    let hits = freed_holding(&[SECRET_HEX.as_bytes(), SECOND_HEX.as_bytes()], || {
        for sealed in [&twice, &nested_twice, &in_stream] {
            // As `e2e_gateway::answer` reads an opened body, when one opens.
            match gateway.open(sealed) {
                Ok((opened, _)) => {
                    let mut body: serde_json::Value = serde_json::from_slice(&opened.body).unwrap();
                    drop(opened);
                    let _ = x0ne_infer::batch_secret::take(&key, &boot, &mut body);
                    refused.push(false);
                }
                Err(e) => {
                    let text = e.to_string();
                    assert!(
                        !text.contains(SECRET_HEX) && !text.contains(SECOND_HEX),
                        "{text}"
                    );
                    refused.push(true);
                }
            }
        }
    });
    assert_eq!(
        refused,
        [true, true, true],
        "each body refused at the opening"
    );
    assert_eq!(
        hits,
        [0, 0],
        "freed blocks that held the first secret, the second"
    );
}

/// SECURITY: `x0ne.batch_secret`, when a
/// sealed body names it, is a string of exactly 64 hex digits, or the body
/// is refused at the opening, before the TD reads it into a `Value`: an
/// array or an object holding the secret's text, a number, a boolean,
/// `null`, a string of another length or of another alphabet. And
/// `batch_secret::take`, the second wall, wipes whatever it takes out of a
/// body, whatever its type. Neither leaves a copy of the secret's text in a
/// freed block. A failure is a secret left in freed memory because it came
/// in a shape the TD does not take.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_batch_secret_of_another_shape_is_refused_and_leaves_no_copy() {
    use x0ne_sdk::{e2e, ohttp};
    let _one = one_at_a_time();
    let gateway = e2e::Gateway::from_seed(&[0x2b; 32]);
    let config = ohttp::KeyConfig::parse(&gateway.key_config()).unwrap();
    let body = |secret: String| {
        format!(
            r#"{{"messages":[{{"role":"user","content":"{ASKED}"}}],"x0ne":{{"batch_secret":{secret}}}}}"#
        )
    };
    let seal = |text: String| {
        let text = Zeroizing::new(text.into_bytes());
        let inner = Zeroizing::new(e2e::chat_request(&text, 1_800_000_000).unwrap());
        ohttp::encapsulate_request(&config, &inner, &[0x34; 32])
            .unwrap()
            .0
    };
    let shapes = [
        format!(r#"["{SECRET_HEX}"]"#),
        format!(r#"{{"a":"{SECRET_HEX}"}}"#),
        format!(r#"[["{SECRET_HEX}"],{{"b":["{SECRET_HEX}"]}}]"#),
        "123".into(),
        "true".into(),
        "null".into(),
        format!(r#""{}""#, &SECRET_HEX[..63]),
        format!(r#""{SECRET_HEX}0""#),
        format!(r#""{}""#, "zz".repeat(32)),
    ];
    let sealed: Vec<Vec<u8>> = shapes.iter().map(|s| seal(body(s.clone()))).collect();
    let mut refused = Vec::new();
    let hits = freed_holding(&[SECRET_HEX.as_bytes()], || {
        for s in &sealed {
            refused.push(gateway.open(s).is_err());
        }
    });
    assert_eq!(refused, [true; 9], "each shape refused at the opening");
    assert_eq!(
        hits,
        [0],
        "freed blocks that held the secret, at the opening"
    );
    // The second wall: `take` on bodies read before the scan, as the TD
    // would read them had the opening let them through.
    let identity = x0ne_infer::binding::SessionIdentity::generate([0x41; 32], [0x42; 32]);
    let boot = x0ne_infer::binding::BindingV2::of(&identity, [0x43; 32], [0x44; 32]);
    let key = x0ne_infer::batch_secret::BootKey::draw().unwrap();
    let mut bodies: Vec<serde_json::Value> = shapes[..3]
        .iter()
        .map(|s| serde_json::from_str(&body(s.clone())).unwrap())
        .collect();
    let mut taken = Vec::new();
    let hits = freed_holding(&[SECRET_HEX.as_bytes()], || {
        for b in &mut bodies {
            taken.push(x0ne_infer::batch_secret::take(&key, &boot, b));
        }
    });
    for (t, b) in taken.iter().zip(&bodies) {
        assert!(
            matches!(t, x0ne_infer::backend::BatchKey::Alone(_)),
            "{t:?}"
        );
        assert!(b["x0ne"].get("batch_secret").is_none(), "{b}");
    }
    assert_eq!(hits, [0], "freed blocks that held the secret, at take");
}

/// An answer read for its tool calls, in parts that make the reader grow and
/// whole: its texts, a call, one of a tool not offered, one left open.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn an_answer_read_for_tool_calls_leaves_no_copy() {
    use x0ne_sdk::tool_calls::{read_answer, CallReader};
    let _one = one_at_a_time();
    const W: &str = "CALLED-WITNESS-4c3d";
    let call = |name: &str| {
        let q = W.repeat(40);
        format!("<tool_call>{{\"name\":\"{name}\",\"arguments\":{{\"q\":\"{q}\"}}}}</tool_call>")
    };
    let answer = format!("{W}\n{}{}{W}<tool_call>{{\"{W}", call("f"), call("g"));
    let names = || vec!["f".to_string()];
    let mut calls = 0;
    let hits = freed_holding(&[W.as_bytes()], || {
        let mut reader = CallReader::new(names(), "chatcmpl-0");
        for part in answer.as_bytes().chunks(7) {
            drop(reader.push(std::str::from_utf8(part).unwrap()));
        }
        drop(reader.finish());
        let whole = read_answer(&answer, names(), "chatcmpl-0");
        calls = whole.calls.len();
    });
    assert_eq!(calls, 1);
    assert_eq!(hits, [0], "freed blocks that held the answer");
}

/// SECURITY: the TD reads an opened body once
/// (`E2e::read_opened`), and right then takes `x0ne.batch_secret` out of it,
/// wiped, on every gateway: one that batches by secret keys the request by
/// it; one that does not leaves `null` in its place (the chat validator
/// still refuses the field by its name) and keys nothing. Whatever refusal
/// then drops the body (a carrier's reference the body contradicts, a
/// sealing that fails, the validator), the body holds no secret: dropped
/// here as those refusals drop it, it leaves no copy in a freed block. A
/// failure is a secret sent to a node that does not batch by it, left in
/// freed memory by a refusal.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_secret_read_by_a_gateway_is_wiped_whatever_it_batches_by() {
    use x0ne_sdk::{e2e, ohttp};
    let _one = one_at_a_time();
    let now = 1_800_000_000;
    let config = x0ne_infer::cloud_config::CloudConfig::new(
        "qwen3:0.6b",
        [0x52; 32],
        [0x43; 32],
        now + 3600,
        "cpu",
        443,
        64,
    )
    .to_loaded()
    .unwrap();
    let identity = x0ne_infer::binding::SessionIdentity::generate([0x45; 32], [0x46; 32]);
    let boot = x0ne_infer::binding::BindingV2::of(&identity, [0x47; 32], config.sha256);
    let plain = x0ne_infer::e2e_gateway::E2e::from_seed(&[0x2c; 32], boot, &config.bytes).unwrap();
    let batching = x0ne_infer::e2e_gateway::E2e::from_seed(&[0x2d; 32], boot, &config.bytes)
        .unwrap()
        .batching_by_secret()
        .unwrap();
    let seal = |gateway: &x0ne_infer::e2e_gateway::E2e, ikm: u8| {
        let key = ohttp::KeyConfig::parse(&gateway.key_config()).unwrap();
        let inner = Zeroizing::new(e2e::chat_request(&body_with_secret(false), now).unwrap());
        ohttp::encapsulate_request(&key, &inner, &[ikm; 32])
            .unwrap()
            .0
    };
    let (to_plain, to_batching) = (seal(&plain, 0x35), seal(&batching, 0x36));
    let mut keys = Vec::new();
    let hits = freed_holding(&[SECRET_HEX.as_bytes()], || {
        for (gateway, sealed) in [(&plain, &to_plain), (&batching, &to_batching)] {
            let (opened, _) = gateway.admit(sealed, now).unwrap();
            let (body, key) = gateway.read_opened(opened).unwrap();
            let left = body["x0ne"].get("batch_secret").cloned();
            keys.push((key.is_some(), left));
            // As every refusal after the reading drops it.
            drop(body);
        }
    });
    assert_eq!(
        keys,
        [(false, Some(serde_json::Value::Null)), (true, None)],
        "plain: no key, null in the field's place; batching: a key, the field gone"
    );
    assert_eq!(hits, [0], "freed blocks that held the secret");
}

/// SECURITY: the body a client seals (`e2e::sealed_body`, what
/// `Client::seal_chat` puts inside the encryption, and
/// `e2e::referenced_body` before it for a metered stream): the caller's
/// question read, the session's batch secret added, written once; then every copy it
/// made of the question and of the secret is wiped, whether it seals or
/// refuses (a body that names the field itself). A failure is a client that
/// leaves its secret or its question in freed memory.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_clients_sealed_body_leaves_no_copy_of_its_secret_or_its_question() {
    use x0ne_sdk::e2e;
    let _one = one_at_a_time();
    let secret = e2e::BatchSecret::new(Zeroizing::new([0x5e; 32])).unwrap();
    let secret_hex = "5e".repeat(32);
    let asked = Zeroizing::new(
        format!(r#"{{"messages":[{{"role":"user","content":"{ASKED}"}}],"max_tokens":3}}"#)
            .into_bytes(),
    );
    let named = body_with_secret(false);
    let hits = freed_holding(&[secret_hex.as_bytes(), ASKED.as_bytes()], || {
        for _ in 0..3 {
            let sealed = e2e::sealed_body(&asked, Some(&secret)).unwrap();
            assert!(sealed.windows(64).any(|w| w == secret_hex.as_bytes()));
            drop(sealed);
            drop(e2e::sealed_body(&asked, None).unwrap());
            // A metered stream's body, its reference added first.
            let referenced = e2e::referenced_body(&asked, &[0x3c; 32]).unwrap();
            assert!(referenced
                .windows(64)
                .any(|w| w == "3c".repeat(32).as_bytes()));
            drop(e2e::referenced_body(&referenced, &[0x3c; 32]).unwrap());
            assert!(e2e::referenced_body(&referenced, &[0x3d; 32]).is_err());
            drop(referenced);
        }
        assert!(e2e::sealed_body(&named, Some(&secret)).is_err());
        assert!(e2e::sealed_body(&named, None).is_err());
    });
    assert_eq!(
        hits,
        [0, 0],
        "freed blocks that held the secret, the question"
    );
}

/// SECURITY: the C ABI's copies of a caller's input leave
/// nothing in a freed block. The batch secret handed to `OP_VERIFY_KEY`
/// (`batch_secret_hex`) is decoded straight into wiped memory, whatever
/// fails after it in the input (here a field missing); the body handed to
/// `OP_SEAL_CHAT` is read and written into wiped memory, whatever fails
/// after (here a key handle that names nothing). A failure is a secret or a
/// question the ABI leaves behind in freed memory.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn the_c_abi_leaves_no_copy_of_a_batch_secret_or_a_body() {
    use x0ne_sdk::abi::{call, OP_SEAL_CHAT, OP_VERIFY_KEY};
    let _one = one_at_a_time();
    let verify = Zeroizing::new(
        format!(
            r#"{{"batch_secret_hex":"{SECRET_HEX}","document":{{}},"client_nonce_hex":"{}"}}"#,
            "00".repeat(32)
        )
        .into_bytes(),
    );
    // A body longer than any first buffer a writer starts with: a copy
    // written into one that grows leaves the question behind it.
    let seal = Zeroizing::new(
        format!(
            r#"{{"key":4000000000,"body":{{"messages":[{{"role":"user","content":"{ASKED}"}},{{"role":"user","content":"{}"}}]}},"ikm_hex":"{}","now":1800000000}}"#,
            "padding ".repeat(64),
            "11".repeat(32)
        )
        .into_bytes(),
    );
    // A key name given twice: refused, both copies wiped.
    let twice = Zeroizing::new(
        format!(
            r#"{{"key":4000000000,"body":{{"messages":[],"{SECOND_HEX}":1,"{SECOND_HEX}":2}},"ikm_hex":"{}","now":1800000000}}"#,
            "11".repeat(32)
        )
        .into_bytes(),
    );
    let mut outs = Vec::new();
    let hits = freed_holding(
        &[
            SECRET_HEX.as_bytes(),
            ASKED.as_bytes(),
            SECOND_HEX.as_bytes(),
        ],
        || {
            outs.push(call(OP_VERIFY_KEY, &verify));
            outs.push(call(OP_SEAL_CHAT, &seal));
            outs.push(call(OP_SEAL_CHAT, &twice));
        },
    );
    for out in &outs {
        assert_eq!(out["ok"], false, "{out}");
        let text = out.to_string();
        assert!(
            !text.contains(SECRET_HEX) && !text.contains(ASKED) && !text.contains(SECOND_HEX),
            "{text}"
        );
    }
    assert!(
        outs[2]["error"].as_str().unwrap().starts_with("input: "),
        "{}",
        outs[2]
    );
    assert_eq!(
        hits,
        [0, 0, 0],
        "freed blocks that held the secret, the question, a key name given twice"
    );
}

/// A word-level tokenizer over `tokens`, ids in order, without a decoder:
/// its decode writes the tokens joined by spaces into the one string it
/// returns. `fuse`: with the Fuse decoder, which `json_schema` needs.
fn tokenizer(tokens: &[&str], fuse: bool) -> tokenizers::Tokenizer {
    let vocab: serde_json::Map<String, serde_json::Value> = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| ((*t).to_string(), i.into()))
        .collect();
    let decoder = if fuse {
        serde_json::json!({"type": "Fuse"})
    } else {
        serde_json::Value::Null
    };
    let json = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null, "decoder": decoder,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": tokens[0]},
    });
    let t = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
    x0ne_infer::prompt::text_only(t)
}

/// A backend that emits `script`, then `eos`: each row is `base`
/// everywhere but the next token, `base + 100`.
struct Scripted {
    script: &'static [u32],
    eos: u32,
    row: Zeroizing<Vec<f32>>,
    base: f32,
    at: usize,
}

impl Scripted {
    fn new(script: &'static [u32], eos: u32, vocab: usize, base: f32) -> Self {
        let mut s = Self {
            script,
            eos,
            row: Zeroizing::new(vec![base; vocab]),
            base,
            at: 0,
        };
        s.peak();
        s
    }
    fn peak(&mut self) {
        let next = self.script.get(self.at).copied().unwrap_or(self.eos);
        for (i, x) in self.row.iter_mut().enumerate() {
            *x = if i == next as usize {
                self.base + 100.0
            } else {
                self.base
            };
        }
    }
}

impl x0ne_infer::stepped::LogitsSession for Scripted {
    fn logits(&self) -> &[f32] {
        &self.row
    }
    fn step(&mut self, _token: u32) -> anyhow::Result<()> {
        self.at += 1;
        self.peak();
        Ok(())
    }
    fn finish(self) -> anyhow::Result<()> {
        Ok(())
    }
}

const WORDS: &[&str] = &[
    "eos", "a", "qz", "wx", "kj", "vb", "nm", "yh", "gf", "dr", "tp", "lc",
];
/// The answer `stepped` generates: ids into `WORDS`, never `eos` (0).
const ANSWER: [u32; 12] = [4, 7, 2, 9, 5, 11, 3, 8, 6, 10, 2, 4];

/// The generation loop's own copies: the text it emitted, the text held
/// back for stop sequences, the decoded answer and its copy cut at a stop,
/// the ids generated, and the completion it returns.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_generation_leaves_no_copy_of_its_text_or_its_ids() {
    use x0ne_infer::backend::{GenerationParams, NoSink};
    let _one = one_at_a_time();
    let tk = tokenizer(WORDS, false);
    // "kj yh qz dr vb lc": the first six tokens of the answer as decoded.
    let text: String = ANSWER[..6]
        .iter()
        .map(|&i| WORDS[i as usize])
        .collect::<Vec<_>>()
        .join(" ");
    let ids = le_u32(&ANSWER[..6]);
    let hits = freed_holding(&[text.as_bytes(), ids.as_slice()], || {
        let prompt = x0ne_infer::prompt::Prompt::text("a");
        let req = x0ne_infer::stepped::prepare(&tk, &prompt, 64, 128).unwrap();
        let mut params = GenerationParams::greedy(64);
        // A stop sequence the answer never holds: the text goes through the holdback.
        params.stop = vec!["zz".into()];
        let done = x0ne_infer::stepped::run(&tk, &[0], &req, &params, &mut NoSink, |_| {
            Ok(Scripted::new(&ANSWER, 0, WORDS.len(), 0.0))
        })
        .unwrap();
        assert_eq!(done.completion_tokens, 12);
        assert!(
            done.text.starts_with("kj yh qz dr vb lc "),
            "{}",
            &*done.text
        );
        drop(done);
        drop((req, params, prompt));
    });
    assert_eq!(
        hits,
        [0, 0],
        "freed blocks that held the answer's text, its ids"
    );
}

/// Under `json_schema` the row of logits is copied to be masked: that copy.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_masked_row_of_logits_leaves_no_copy() {
    use x0ne_infer::backend::{GenerationParams, NoSink};
    let _one = one_at_a_time();
    const LETTERS: &[&str] = &[
        "eos", "\"", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l",
    ];
    // A string of seven letters: `"` a..g `"`, then nothing may follow.
    const DOC: &[u32] = &[1, 2, 3, 4, 5, 6, 7, 8, 1];
    let tk = tokenizer(LETTERS, true);
    let base = 1234.5f32;
    let row = le_f32(&[base; 8]);
    let hits = freed_holding(&[row.as_slice()], || {
        let prompt = x0ne_infer::prompt::Prompt::text("a");
        let req = x0ne_infer::stepped::prepare(&tk, &prompt, 32, 128).unwrap();
        let schema = serde_json::json!({"type": "string"});
        let params = GenerationParams {
            json_schema: Some(x0ne_infer::json_schema::JsonSchema::compile(&schema).unwrap()),
            ..GenerationParams::greedy(32)
        };
        let done = x0ne_infer::stepped::run(&tk, &[0], &req, &params, &mut NoSink, |_| {
            Ok(Scripted::new(DOC, 0, LETTERS.len(), base))
        })
        .unwrap();
        assert_eq!(&*done.text, "\"abcdefg\"");
        drop(done);
    });
    assert_eq!(hits, [0], "freed blocks that held a row of logits");
}

/// Under `json_schema` the bytes the mask let through are compared with the
/// answer as decoded, U+FFFD for a character the budget cut at its end: the
/// comparison makes no copy of the answer.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_character_cut_under_a_schema_leaves_no_copy_of_the_answer() {
    use x0ne_infer::constrain::{Constraint, TokenTable};
    let _one = one_at_a_time();
    const PIECES: [&str; 5] = ["JOI", "NS-W", "ITN", "ESS-", "93d8"];
    let witness = b"JOINS-WITNESS-93d8";
    // `"`, the pieces, then the first byte of a two-byte character.
    let mut pieces: Vec<Option<Vec<u8>>> = vec![Some(b"\"".to_vec())];
    pieces.extend(PIECES.iter().map(|p| Some(p.as_bytes().to_vec())));
    pieces.push(Some(vec![0xc3]));
    let table = TokenTable::new(pieces);
    let schema =
        x0ne_infer::json_schema::JsonSchema::compile(&serde_json::json!({"type": "string"}))
            .unwrap();
    // The answer as the tokenizer decodes it, built before the allocator is armed.
    let mut decoded = Zeroizing::new(String::from("\""));
    for _ in 0..20 {
        for p in PIECES {
            decoded.push_str(p);
        }
    }
    decoded.push('\u{FFFD}');
    let hits = freed_holding(&[witness], || {
        let mut c = Constraint::new(&schema, &table, &[]);
        c.advance(0).unwrap();
        for _ in 0..20 {
            for id in 1..=5 {
                c.advance(id).unwrap();
            }
        }
        c.advance(6).unwrap();
        assert!(c.joins_to(&decoded));
        assert!(c.text().ends_with("93d8"));
        drop(c);
    });
    assert_eq!(hits, [0], "freed blocks that held the answer");
    drop((decoded, table, schema));
}

/// The sampler's probabilities of a row, and its order of the nucleus.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn the_sampler_leaves_no_copy_of_a_row() {
    use x0ne_infer::backend::Sampling;
    use x0ne_infer::sampler::Sampler;
    let _one = one_at_a_time();
    let n = 1000;
    // A flat row: every probability is 1/n, and the nucleus is 0, 1, 2…
    let probabilities = le_f32(&[1.0 / n as f32; 8]);
    let order = le_u32(&[0, 1, 2, 3, 4, 5, 6, 7]);
    let hits = freed_holding(&[probabilities.as_slice(), order.as_slice()], || {
        let row = Zeroizing::new(vec![0.5f32; n]);
        for top_p in [1.0, 0.5] {
            let mut s = Sampler::new(Sampling {
                temperature: 1.0,
                top_p,
                seed: 7,
            });
            for _ in 0..3 {
                s.sample(&row).unwrap();
            }
            drop(s);
        }
    });
    assert_eq!(
        hits,
        [0, 0],
        "freed blocks that held probabilities, an order"
    );
}

/// A stand-in for a session engine of one lane
/// (`session_batch::SessionStep`), for a request that picks its tokens on
/// the host: at its prompt's last chunk, and at each token handed back, a
/// row that is `base` everywhere but the next token of `script`,
/// `base + 100`. Its own row is zeroed when dropped.
struct ScriptedLane {
    script: &'static [u32],
    base: f32,
    row: Zeroizing<Vec<f32>>,
    word: [u32; 1],
    held: bool,
    at: usize,
}

impl ScriptedLane {
    fn new(script: &'static [u32], vocab: usize, base: f32) -> Self {
        Self {
            script,
            base,
            row: Zeroizing::new(vec![base; vocab]),
            word: [x0ne_infer::core_batch::DUMMY_WORD],
            held: false,
            at: 0,
        }
    }
    /// Writes the row of the script's next token, and gives that token.
    fn peak(&mut self) -> u32 {
        let next = self.script[self.at.min(self.script.len() - 1)];
        for (i, x) in self.row.iter_mut().enumerate() {
            *x = if i == next as usize {
                self.base + 100.0
            } else {
                self.base
            };
        }
        next
    }
}

impl x0ne_infer::session_batch::SessionStep for ScriptedLane {
    fn shape(&self) -> x0ne_infer::session_batch::SessionShape {
        x0ne_infer::session_batch::SessionShape {
            lanes: 1,
            max_ctx: 128,
            pages: 1,
            chunk: 64,
        }
    }
    fn can_open(&self, _prompt: usize, _max_tokens: usize) -> Option<usize> {
        (!self.held).then_some(0)
    }
    fn open(
        &mut self,
        _lane: usize,
        _prompt: usize,
        _max_tokens: usize,
        _mode: x0ne_infer::core_batch::Mode,
    ) -> anyhow::Result<()> {
        self.held = true;
        self.at = 0;
        Ok(())
    }
    fn step(
        &mut self,
        ops: &[x0ne_infer::session_batch::LaneOp],
        chunk: Option<x0ne_infer::session_batch::ChunkIn<'_>>,
        launched: &mut dyn FnMut(),
    ) -> anyhow::Result<&[u32]> {
        use x0ne_infer::session_batch::LaneOp;
        launched();
        self.word[0] = x0ne_infer::core_batch::DUMMY_WORD;
        match (ops[0], chunk) {
            (LaneOp::Release, _) => self.held = false,
            // The prompt's last chunk gives the first row.
            (_, Some(c)) if c.last => self.word[0] = self.peak(),
            (LaneOp::Next { .. }, None) => {
                self.at += 1;
                self.word[0] = self.peak();
            }
            _ => {}
        }
        Ok(&self.word)
    }
    fn row(&self, _lane: usize) -> Option<&[f32]> {
        Some(&self.row)
    }
    fn lane_free(&self, _lane: usize) -> bool {
        !self.held
    }
    fn pages(&self) -> (usize, usize) {
        (1, usize::from(!self.held))
    }
    fn scrub_all(&mut self) -> anyhow::Result<()> {
        self.held = false;
        Ok(())
    }
}

/// A session batch's copies of a row of logits (the
/// adapter's sheet: the private outputs still owed to a request's reader
/// are zeroed when dropped). The step thread hands a request that picks on
/// the host each row in a buffer of its own, through the request's channel,
/// and the request's session keeps the last one: twelve rows here, each
/// with twenty values of the witness in a run.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_session_batch_leaves_no_copy_of_a_row() {
    use x0ne_infer::backend::{GenerationParams, LoadedModel, Sampling};
    let _one = one_at_a_time();
    let tk = tokenizer(WORDS, false);
    let base = 4321.5f32;
    let row = le_f32(&[base; 8]);
    let hits = freed_holding(&[row.as_slice()], || {
        // Rows of 32 values: the twenty past the tokenizer's words are
        // never the peak.
        let model = x0ne_infer::session_batch::SessionBatchModel::over(
            Box::new(ScriptedLane::new(&ANSWER, 32, base)),
            tk,
            vec![0],
            "00".repeat(32),
            "cpu".into(),
        )
        .unwrap();
        let prompt = x0ne_infer::prompt::Prompt::text("a");
        // Sampling: the tokens are picked on the host, from the rows.
        let params = GenerationParams {
            sampling: Some(Sampling {
                temperature: 0.8,
                top_p: 0.95,
                seed: 7,
            }),
            ..GenerationParams::greedy(12)
        };
        let done = model.generate_with(&prompt, &params).unwrap();
        assert_eq!(done.completion_tokens, 12);
        assert!(
            done.text.starts_with("kj yh qz dr vb lc "),
            "{}",
            &*done.text
        );
        drop(done);
        drop(model);
        drop((params, prompt));
    });
    assert_eq!(hits, [0], "freed blocks that held a row of logits");
}

/// The stream: the text the sink keeps, the events, the body's pending text
/// and the frames it writes, once the reader has dropped them.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_stream_leaves_no_copy_of_its_text() {
    use std::pin::Pin;
    use std::task::{Context, Poll};
    use x0ne_infer::backend::TokenSink;
    use x0ne_infer::stream::{Cadence, ChannelSink, Shape, SseBody};

    /// Every frame built and written at once.
    struct AtOnce;
    impl Cadence for AtOnce {
        fn poll_prepare(&mut self, _cx: &mut Context<'_>) -> Poll<tokio::time::Instant> {
            Poll::Ready(tokio::time::Instant::now())
        }
        fn poll_release(&mut self, _cx: &mut Context<'_>) -> Poll<()> {
            Poll::Ready(())
        }
    }

    let _one = one_at_a_time();
    const PIECES: [&str; 8] = ["STR", "EAM-", "WIT", "NESS", "-4c", "1a ", "and ", "more"];
    let witness = b"STREAM-WITNESS-4c1a";
    let hits = freed_holding(&[witness], || {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let mut sink = ChannelSink::new(tx);
        assert!(sink.started().is_continue());
        for _ in 0..60 {
            for piece in PIECES {
                assert!(sink.delta(piece).is_continue());
            }
        }
        let shape = Shape {
            id: "chatcmpl-000000000000000000000000".into(),
            created: 0,
            model: "m".into(),
            include_usage: false,
        };
        let mut body = SseBody::new(rx, shape, AtOnce, tokio::time::Instant::now());
        let mut cx = Context::from_waker(std::task::Waker::noop());
        let mut next = || match hyper::body::Body::poll_frame(Pin::new(&mut body), &mut cx) {
            Poll::Ready(Some(Ok(frame))) => frame.into_data().ok(),
            _ => None,
        };
        // The role, the text in frames of the body's size, then padding.
        let mut said = 0;
        for _ in 0..40 {
            let frame = next().expect("a frame");
            said += usize::from(frame.windows(4).any(|w| w == b"NESS"));
        }
        assert!(said >= 4, "{said}");
        // The generation ends without its final event: an error, then the end.
        drop(sink);
        let mut frames = 0;
        while next().is_some() && frames < 10_000 {
            frames += 1;
        }
        drop(body);
    });
    assert_eq!(hits, [0], "freed blocks that held the streamed text");
}

/// [`WORDS`], the word `final` and three of harmony's special tokens after
/// them, without a decoder, as [`tokenizer`] is.
fn harmony_tokenizer() -> tokenizers::Tokenizer {
    let words: Vec<&str> = WORDS.iter().copied().chain(["final"]).collect();
    let vocab: serde_json::Map<String, serde_json::Value> = words
        .iter()
        .enumerate()
        .map(|(i, t)| ((*t).to_string(), i.into()))
        .collect();
    let added: Vec<serde_json::Value> = ["<|channel|>", "<|message|>", "<|return|>"]
        .iter()
        .enumerate()
        .map(|(i, m)| {
            serde_json::json!({"id": words.len() + i, "content": m, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
    let json = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
        "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": words[0]},
    });
    let t = tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&json).unwrap()).unwrap();
    x0ne_infer::prompt::text_only(t)
}

/// The harmony split's own copies of a gpt-oss answer: the ids of each run
/// it decodes at once, as the run grows, is emptied and is dropped, and the
/// text of its channels.
#[test]
#[cfg_attr(
    not(target_os = "linux"),
    ignore = "the scan of freed blocks is the C library's memmem, declared for Linux only"
)]
fn a_harmony_split_leaves_no_copy_of_the_ids_it_decodes() {
    let _one = one_at_a_time();
    let tk = harmony_tokenizer();
    let n = WORDS.len() as u32;
    let (word_final, channel, message, returned) = (n, n + 1, n + 2, n + 3);
    // The final message: the answer eight times over, so that its run of ids grows.
    let mut written = vec![channel, word_final, message];
    written.extend(ANSWER.iter().cycle().take(96));
    written.push(returned);
    let text: String = ANSWER[..6]
        .iter()
        .map(|&i| WORDS[i as usize])
        .collect::<Vec<_>>()
        .join(" ");
    let ids = le_u32(&ANSWER[..6]);
    let hits = freed_holding(&[text.as_bytes(), ids.as_slice()], || {
        let split = x0ne_infer::harmony::split_ids(&tk, &written, false).unwrap();
        assert!(split.content().starts_with("kj yh qz dr vb lc "));
        assert_eq!(split.reasoning(), "");
        drop(split);
    });
    assert_eq!(
        hits,
        [0, 0],
        "freed blocks that held the final message's text, its ids"
    );
}
