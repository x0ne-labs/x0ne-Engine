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
        let mut needle = [0u8; MAX_LEN];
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
