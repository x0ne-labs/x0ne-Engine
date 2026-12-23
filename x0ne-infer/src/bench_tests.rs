//! make bench's tiers that go through x0ne-infer (`scripts/bench.sh`), and their CPU tests.
//!
//! On a GPU, ignored here, run one at a time by `make bench` from the release test binary
//! built with `--features cuda`:
//!
//! - `gpu::engine`: the kit's chat prompts (`<name>.chat.json`) through the server of this
//!   crate's unit tests on x0ne Core, streamed and whole, at the ticks of `X0NE_BENCH_TICKS`.
//! - `gpu::load`: levels of callers against that server (`bench_load_tests.rs`).
//! - `gpu::soak`: callers for a long while, throughput per window, host and device memory.
//! - `baseline_llama`: llama.cpp's llama-server on the same ids as core-bench (x0ne-core's
//!   `oracle/examples/core-bench.rs`), as a comparison, never a reference.
//!
//! The server is the unit tests' one: a test proof, no TDX, no relay, its client in the same
//! process over loopback. Each prints one line `x0ne-bench-result: <JSON>` (schema 1, kind: the
//! tier), or one with `refused` when the card cannot hold the model. Nothing here judges the
//! numbers: `scripts/bench.sh` does, against `ci/bench-baseline.json`.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::backend::{
    Cancelled, Completion, GenerationParams, Isolation, LoadedModel, NoSink, TokenSink,
};
use crate::bench_load_tests::{
    body, chat, client, level_summary, run_clients, soak, soak_summary, stats, Seen,
};
use crate::binding::SessionIdentity;
use crate::padding::Tick;
use crate::prompt::Prompt;
use crate::server::tests::{challenge_fixture, live_lease, proof};
use crate::server::{
    serve_with, Admission, ChatMessage, RawEvidence, ServerState, Serving,
    DEFAULT_MAX_COMPLETION_TOKENS,
};

/// The ceiling of the bench's server: the default of a served one.
const CEILING: usize = DEFAULT_MAX_COMPLETION_TOKENS;

/// What `scripts/bench.sh` passes, in `X0NE_BENCH_*` variables; lists comma-separated.
#[derive(Debug, Clone, PartialEq)]
struct Settings {
    model: Option<PathBuf>,
    prompts: Option<PathBuf>,
    reps: usize,
    decode: usize,
    engine_prompts: Vec<String>,
    ticks: Vec<String>,
    clients: Vec<usize>,
    level_secs: usize,
    load_prompt: String,
    load_tokens: usize,
    max_queue: usize,
    soak_secs: usize,
    soak_clients: usize,
    soak_window_secs: usize,
    llama_server: Option<PathBuf>,
    llama_lib: Option<PathBuf>,
    gguf: Option<PathBuf>,
    lengths: Vec<String>,
    /// `X0NE_BENCH_BATCH`, `slots,class,chunk,cadence,window_ms` or
    /// `slots,class,chunk,cadence,decode_ms,prefill_ms`: the server's model
    /// is x0ne Core's blind batch of that shape, each step its kind's window
    /// after the one before (one window: the same for both kinds); none, one
    /// answer at a time.
    batch: Option<(crate::core_batch::BatchShape, crate::core_batch::Windows)>,
    /// `X0NE_BENCH_SESSION`, `lanes,max_ctx,chunk` or `lanes,max_ctx,chunk,pages`: the
    /// server's model is x0ne Core's session batch of that shape (`pages` 0 or absent: as
    /// many as the device holds), its steps back to back.
    session: Option<crate::session_batch::SessionShape>,
    /// `X0NE_BENCH_STEP_TIMES` set: the batch's steps are timed on the host
    /// (`core_backend::step_gauge`), and `gpu::load` prints them on stderr
    /// after each level.
    step_times: bool,
}

/// `X0NE_BENCH_BATCH`: five or six whole numbers, the shape held to its
/// bounds ([`crate::core_batch::BatchShape::check`]), then one window of at
/// least 1 ms for both kinds of step, or a decode window of at least 1 ms
/// and a prefill window of a whole number of them
/// ([`crate::core_batch::Windows::by_kind`]).
fn batch_of(
    v: &str,
) -> Result<(crate::core_batch::BatchShape, crate::core_batch::Windows), String> {
    const FORMS: &str =
        "slots,class,chunk,cadence,window_ms or slots,class,chunk,cadence,decode_ms,prefill_ms";
    let bad = |why: &str| format!("X0NE_BENCH_BATCH={v:?}: {why}");
    let n: Vec<usize> = v
        .split(',')
        .map(|x| x.trim().parse::<usize>())
        .collect::<Result<_, _>>()
        .map_err(|_| bad(&format!("whole numbers: {FORMS}")))?;
    let (slots, class, chunk, cadence, decode_ms, prefill_ms) = match n[..] {
        [slots, class, chunk, cadence, window_ms] => {
            (slots, class, chunk, cadence, window_ms, window_ms)
        }
        [slots, class, chunk, cadence, decode_ms, prefill_ms] => {
            (slots, class, chunk, cadence, decode_ms, prefill_ms)
        }
        _ => return Err(bad(&format!("five or six numbers: {FORMS}"))),
    };
    let shape = crate::core_batch::BatchShape {
        slots,
        class,
        chunk,
        cadence,
        host_rows: slots,
    };
    shape.check().map_err(|e| bad(&format!("{e:#}")))?;
    if decode_ms == 0 {
        return Err(bad("a window of no time"));
    }
    let ms = |n: usize| Duration::from_millis(n as u64);
    let windows = crate::core_batch::Windows::by_kind(ms(decode_ms), ms(prefill_ms))
        .map_err(|e| bad(&format!("{e:#}")))?;
    Ok((shape, windows))
}

/// `X0NE_BENCH_SESSION`: three or four whole numbers, the shape held to x0ne Core's
/// bounds ([`crate::session_batch::SessionShape::check`]).
fn session_of(v: &str) -> Result<crate::session_batch::SessionShape, String> {
    const FORMS: &str = "lanes,max_ctx,chunk or lanes,max_ctx,chunk,pages";
    let bad = |why: &str| format!("X0NE_BENCH_SESSION={v:?}: {why}");
    let n: Vec<usize> = v
        .split(',')
        .map(|x| x.trim().parse::<usize>())
        .collect::<Result<_, _>>()
        .map_err(|_| bad(&format!("whole numbers: {FORMS}")))?;
    let (lanes, max_ctx, chunk, pages) = match n[..] {
        [lanes, max_ctx, chunk] => (lanes, max_ctx, chunk, 0),
        [lanes, max_ctx, chunk, pages] => (lanes, max_ctx, chunk, pages),
        _ => return Err(bad(&format!("three or four numbers: {FORMS}"))),
    };
    let shape = crate::session_batch::SessionShape {
        lanes,
        max_ctx,
        pages,
        chunk,
    };
    shape.check().map_err(|e| bad(&format!("{e:#}")))?;
    Ok(shape)
}

/// The positions of a lane of gate G1's session batch
/// (`gpu::g1_session_answers_are_their_alone_answers`): 4096, or `X0NE_G1_MAX_CTX` when it
/// names more, a whole number of pages: the shape a node serves. SECURITY: fewer than 4096 is
/// refused, the gate never runs on a smaller batch than its own.
fn g1_max_ctx(get: &dyn Fn(&str) -> Option<String>) -> Result<usize, String> {
    const OWN: usize = 4096;
    let Some(v) = get("X0NE_G1_MAX_CTX") else {
        return Ok(OWN);
    };
    let bad = |why: &str| format!("X0NE_G1_MAX_CTX={v:?}: {why}");
    let n: usize = v.trim().parse().map_err(|_| bad("a whole number"))?;
    if n < OWN {
        return Err(bad("fewer positions than the gate's own 4096"));
    }
    crate::session_batch::SessionShape {
        lanes: 32,
        max_ctx: n,
        pages: 0,
        chunk: 512,
    }
    .check()
    .map_err(|e| bad(&format!("{e:#}")))?;
    Ok(n)
}

/// What `gpu::served_waves` reads beyond the bench's settings, in `X0NE_SERVED_*` variables.
#[derive(Debug, Clone, PartialEq)]
struct Served {
    /// `X0NE_SERVED_MODEL` (qwen3:8b): the catalog model the relay asks for.
    model: String,
    /// `X0NE_SERVED_CALLERS` (16): client sessions, request `i` of a wave by caller `i` mod it.
    callers: usize,
    /// `X0NE_SERVED_SECRETS`: batch secrets the callers hold between them. Over a session
    /// batch (`X0NE_BENCH_SESSION`), 1 to the callers, and it must be given; without one, 0.
    secrets: usize,
    /// `X0NE_SERVED_SPREAD` (interleaved): `interleaved` or `blocks`.
    spread: crate::cloud_e2e_tests::served_load::Spread,
    /// `X0NE_SERVED_AGAIN`: waves sent once more after the plan, `16x60,48x3600`.
    again: Vec<(u64, u64)>,
    /// `X0NE_SERVED_ALONE`: waves each of whose questions is first asked alone, same form.
    alone: Vec<(u64, u64)>,
}

/// The served load's settings `get` gives; `batch`: over a session batch.
fn served(get: &dyn Fn(&str) -> Option<String>, batch: bool) -> Result<Served, String> {
    use crate::cloud_e2e_tests::served_load::Spread;
    let number = |k: &str| match get(k) {
        None => Ok(None),
        Some(v) => v
            .trim()
            .parse::<usize>()
            .map(Some)
            .map_err(|_| format!("{k}={v:?}: a whole number")),
    };
    let cells = |k: &str| -> Result<Vec<(u64, u64)>, String> {
        let Some(v) = get(k).filter(|v| !v.trim().is_empty()) else {
            return Ok(Vec::new());
        };
        v.split(',')
            .map(|cell| {
                let (c, length) = cell.trim().split_once('x')?;
                Some((c.parse().ok()?, length.parse().ok()?))
            })
            .collect::<Option<_>>()
            .ok_or_else(|| format!("{k}={v:?}: cells as 16x60,48x3600"))
    };
    let callers = number("X0NE_SERVED_CALLERS")?.unwrap_or(16);
    if !(1..=64).contains(&callers) {
        return Err(format!("X0NE_SERVED_CALLERS={callers}: 1 to 64"));
    }
    let secrets = match (batch, number("X0NE_SERVED_SECRETS")?) {
        (true, Some(n)) if (1..=callers).contains(&n) => n,
        (true, got) => {
            return Err(format!(
                "X0NE_SERVED_SECRETS={got:?}: over a session batch, 1 to the {callers} callers"
            ))
        }
        (false, None | Some(0)) => 0,
        (false, Some(n)) => {
            return Err(format!(
                "X0NE_SERVED_SECRETS={n}: no batch secret without X0NE_BENCH_SESSION"
            ))
        }
    };
    let spread = match get("X0NE_SERVED_SPREAD") {
        None => Spread::Interleaved,
        Some(v) => Spread::named(v.trim())
            .ok_or_else(|| format!("X0NE_SERVED_SPREAD={v:?}: interleaved or blocks"))?,
    };
    Ok(Served {
        model: get("X0NE_SERVED_MODEL").unwrap_or_else(|| "qwen3:8b".into()),
        callers,
        secrets,
        spread,
        again: cells("X0NE_SERVED_AGAIN")?,
        alone: cells("X0NE_SERVED_ALONE")?,
    })
}

/// The settings `get` gives, defaults where it gives none.
fn settings(get: &dyn Fn(&str) -> Option<String>) -> Result<Settings, String> {
    let number = |k: &str, default: usize, least: usize| match get(k) {
        None => Ok(default),
        Some(v) => v
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&n| n >= least)
            .ok_or_else(|| format!("{k}={v:?}: a whole number of at least {least}")),
    };
    let list = |k: &str, default: &str| {
        let v = get(k).unwrap_or_else(|| default.to_owned());
        let items: Vec<String> = v.split(',').map(|x| x.trim().to_owned()).collect();
        if items.iter().any(String::is_empty) {
            return Err(format!("{k}={v:?}: an empty name"));
        }
        Ok(items)
    };
    let path = |k: &str| get(k).map(PathBuf::from);
    let ticks = list("X0NE_BENCH_TICKS", "production,short")?;
    if let Some(t) = ticks
        .iter()
        .find(|t| !matches!(t.as_str(), "production" | "short"))
    {
        return Err(format!(
            "X0NE_BENCH_TICKS: {t:?} is neither production nor short"
        ));
    }
    let clients = list("X0NE_BENCH_CLIENTS", "1,2,4,8,16,32")?
        .iter()
        .map(|c| {
            c.parse::<usize>()
                .ok()
                .filter(|&n| n >= 1)
                .ok_or_else(|| format!("X0NE_BENCH_CLIENTS: {c:?} is not a number of clients"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let s = Settings {
        model: path("X0NE_BENCH_MODEL"),
        prompts: path("X0NE_BENCH_PROMPTS"),
        reps: number("X0NE_BENCH_REPS", 5, 1)?,
        decode: number("X0NE_BENCH_DECODE", 256, 2)?,
        engine_prompts: list("X0NE_BENCH_ENGINE_PROMPTS", "short,4k,8k,16k")?,
        ticks,
        clients,
        level_secs: number("X0NE_BENCH_LEVEL_SECS", 30, 1)?,
        load_prompt: get("X0NE_BENCH_LOAD_PROMPT").unwrap_or_else(|| "short".to_owned()),
        load_tokens: number("X0NE_BENCH_LOAD_TOKENS", 256, 1)?,
        max_queue: number("X0NE_BENCH_MAX_QUEUE", 8, 0)?,
        soak_secs: number("X0NE_BENCH_SOAK_SECS", 600, 1)?,
        soak_clients: number("X0NE_BENCH_SOAK_CLIENTS", 4, 1)?,
        soak_window_secs: number("X0NE_BENCH_SOAK_WINDOW_SECS", 60, 1)?,
        llama_server: path("X0NE_BENCH_LLAMA_SERVER"),
        llama_lib: path("X0NE_BENCH_LLAMA_LIB"),
        gguf: path("X0NE_BENCH_GGUF"),
        lengths: list("X0NE_BENCH_LENGTHS", "short,1k,4k,8k,16k,max")?,
        batch: get("X0NE_BENCH_BATCH").map(|v| batch_of(&v)).transpose()?,
        session: get("X0NE_BENCH_SESSION")
            .map(|v| session_of(&v))
            .transpose()?,
        step_times: get("X0NE_BENCH_STEP_TIMES").is_some(),
    };
    if s.soak_window_secs > s.soak_secs {
        return Err(format!(
            "X0NE_BENCH_SOAK_WINDOW_SECS={} is longer than the soak ({} s)",
            s.soak_window_secs, s.soak_secs
        ));
    }
    if s.batch.is_some() && s.session.is_some() {
        return Err("X0NE_BENCH_BATCH and X0NE_BENCH_SESSION name two engines: one".to_owned());
    }
    if s.step_times && s.batch.is_none() {
        return Err(
            "X0NE_BENCH_STEP_TIMES times the steps of a batch, and X0NE_BENCH_BATCH is not set"
                .to_owned(),
        );
    }
    Ok(s)
}

/// The turns at once of the settings' engine: a batch's slots, a session batch's lanes.
fn lanes(s: &Settings) -> Option<usize> {
    s.batch
        .map(|(shape, _)| shape.slots)
        .or(s.session.map(|shape| shape.lanes))
}

/// The batch of the settings, as a result names it.
fn batch_json(s: &Settings) -> Value {
    if let Some(v) = s.session {
        return json!({"session": {"lanes": v.lanes, "max_ctx": v.max_ctx, "pages": v.pages,
                                  "chunk": v.chunk}});
    }
    s.batch.map_or(Value::Null, |(b, w)| {
        json!({"slots": b.slots, "class": b.class, "chunk": b.chunk, "cadence": b.cadence,
               "window_ms": w.decode().as_millis() as u64,
               "prefill_window_ms": w.prefill().as_millis() as u64})
    })
}

fn from_env() -> Settings {
    let get = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    settings(&get).unwrap_or_else(|e| panic!("{e}"))
}

/// The line `scripts/bench.sh` reads: one, after a newline (libtest's `--nocapture` may have
/// left one open).
fn result_line(v: &Value) -> String {
    format!("\nx0ne-bench-result: {v}")
}

fn print_result(v: &Value) {
    println!("{}", result_line(v));
}

// ---- the ids of each length, as core-bench draws them.

/// splitmix64, as core-bench and core-perf.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

/// `n` ids below `vocab` from core-bench's fixed seed.
fn synthetic(n: usize, vocab: usize) -> Vec<u32> {
    let mut rng = Rng(0x0C0E_5EED);
    (0..n).map(|_| rng.below(vocab) as u32).collect()
}

/// What a length's ids are, before the context is known.
#[derive(Debug, PartialEq)]
enum Ids {
    Ready(Vec<u32>),
    /// `max`: drawn once the context is known.
    Max,
    /// Why there are none.
    Bad(String),
}

#[derive(Debug, PartialEq)]
struct Planned {
    name: String,
    ids: Ids,
    /// `<name>.ids.json`, `4k.ids.json[..1024]` or `synthetic`.
    source: String,
}

/// core-bench's plan: the kit's `<name>.ids.json`; `1k` the first 1024 ids of `4k.ids.json`;
/// `short` (20), `<n>k` and `<n>` drawn ids without a file; `max` later; anything else, or a
/// file that is not a list of ids of this vocabulary, why not.
fn plan(names: &[String], prompts: Option<&Path>, vocab: usize) -> Vec<Planned> {
    let has = |f: &str| prompts.is_some_and(|d| d.join(f).is_file());
    let read = |f: &str| read_ids(prompts.expect("a file of the kit"), f, vocab);
    let drawn = |n: usize| (Ids::Ready(synthetic(n, vocab)), "synthetic".to_owned());
    names
        .iter()
        .map(|name| {
            let file = format!("{name}.ids.json");
            let (ids, source) = if name == "max" {
                (Ids::Max, "synthetic".to_owned())
            } else if has(&file) {
                (read(&file).map_or_else(Ids::Bad, Ids::Ready), file)
            } else if name == "1k" && has("4k.ids.json") {
                match read("4k.ids.json") {
                    Ok(v) if v.len() >= 1024 => (
                        Ids::Ready(v[..1024].to_vec()),
                        "4k.ids.json[..1024]".to_owned(),
                    ),
                    Ok(_) => drawn(1024),
                    Err(e) => (Ids::Bad(e), "4k.ids.json[..1024]".to_owned()),
                }
            } else if let Some(n) = size_of(name) {
                drawn(n)
            } else {
                let why = match prompts {
                    Some(d) => format!("no {file} in {}", d.display()),
                    None => format!("no prompt kit (X0NE_BENCH_PROMPTS) for {name}"),
                };
                (Ids::Bad(why), file)
            };
            Planned {
                name: name.clone(),
                ids,
                source,
            }
        })
        .collect()
}

/// The ids a name says without a file: `short` 20, `<n>k` n * 1024, `<n>` n.
fn size_of(name: &str) -> Option<usize> {
    if name == "short" {
        return Some(20);
    }
    let n = match name.strip_suffix('k') {
        Some(k) => k.parse::<usize>().ok()?.checked_mul(1024)?,
        None => name.parse::<usize>().ok()?,
    };
    (n > 0).then_some(n)
}

/// `<dir>/<file>`: a JSON list of ids below `vocab`.
fn read_ids(dir: &Path, file: &str, vocab: usize) -> Result<Vec<u32>, String> {
    let path = dir.join(file);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let ids: Vec<u32> =
        serde_json::from_str(&text).map_err(|_| format!("{file}: not a JSON list of token ids"))?;
    match ids.iter().find(|&&i| i as usize >= vocab) {
        Some(i) => Err(format!(
            "{file}: id {i} is not below the vocabulary of {vocab}"
        )),
        None => Ok(ids),
    }
}

// ---- the server.

/// One loaded model behind several servers, one per tick.
struct Shared(Arc<dyn LoadedModel>);

impl LoadedModel for Shared {
    fn speaks_harmony(&self) -> bool {
        self.0.speaks_harmony()
    }
    fn generate_harmony(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &crate::backend::GenerationParams,
        sink: &mut dyn crate::backend::TokenSink,
    ) -> anyhow::Result<crate::harmony::Answer> {
        self.0.generate_harmony(prompt, params, sink)
    }
    fn generate(&self, prompt: &Prompt, max_tokens: usize) -> anyhow::Result<(String, (u32, u32))> {
        self.0.generate(prompt, max_tokens)
    }
    fn generate_with(
        &self,
        prompt: &Prompt,
        params: &GenerationParams,
    ) -> anyhow::Result<Completion> {
        self.0.generate_with(prompt, params)
    }
    fn generate_whole(
        &self,
        prompt: &Prompt,
        params: &GenerationParams,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        self.0.generate_whole(prompt, params, sink)
    }
    fn generate_streaming(
        &self,
        prompt: &Prompt,
        params: &GenerationParams,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        self.0.generate_streaming(prompt, params, sink)
    }
    fn generate_turn(
        &self,
        prompt: &Prompt,
        params: &GenerationParams,
        conversation: Option<&crate::conversation::Turn>,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        self.0.generate_turn(prompt, params, conversation, sink)
    }
    fn generate_turn_as(
        &self,
        key: crate::backend::BatchKey,
        prompt: &Prompt,
        params: &GenerationParams,
        conversation: Option<&crate::conversation::Turn>,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        self.0
            .generate_turn_as(key, prompt, params, conversation, sink)
    }
    fn chat_prompt(&self, messages: &[ChatMessage]) -> Prompt {
        self.0.chat_prompt(messages)
    }
    fn model_digest_hex(&self) -> String {
        self.0.model_digest_hex()
    }
    fn compute_device(&self) -> String {
        self.0.compute_device()
    }
    fn isolation(&self) -> Isolation {
        self.0.isolation()
    }
    fn serving_limits(&self) -> Option<(usize, usize)> {
        self.0.serving_limits()
    }
    fn prefill_chunk_for(&self, prompt_tokens: usize) -> Option<usize> {
        self.0.prefill_chunk_for(prompt_tokens)
    }
    fn line_full(&self) -> bool {
        self.0.line_full()
    }
    fn keeps_a_line(&self) -> bool {
        self.0.keeps_a_line()
    }
}

/// The unit tests' server on `model`: a test proof, the ceiling of a served one.
async fn spawn(
    model: Arc<dyn LoadedModel>,
    tick: Tick,
    admission: Admission,
    lanes: Option<usize>,
) -> SocketAddr {
    let p = proof();
    let listener = crate::gate::bind(&p, "127.0.0.1:0")
        .await
        .expect("a loopback port");
    let addr = listener.local_addr().expect("its address");
    tokio::spawn(async move {
        let _ = serve_with(
            listener,
            ServerState {
                raw_evidence: RawEvidence::default(),
                proof: p,
                identity: SessionIdentity::generate([7u8; 32], [9u8; 32]),
                model: Box::new(Shared(model)),
                max_completion_tokens: CEILING,
                lease: match lanes {
                    Some(n) => live_lease().ticking(tick).with_lanes(n),
                    None => live_lease().ticking(tick),
                },
                salt_source: Box::new(|| [3u8; 32]),
                challenge_source: challenge_fixture(),
            },
            Serving {
                admission,
                tick,
                ..Serving::default()
            },
        )
        .await;
    });
    addr
}

fn url(addr: SocketAddr) -> String {
    format!("http://{addr}/v1/chat/completions")
}

fn tick_of(name: &str) -> Tick {
    match name {
        "short" => Tick::SHORT,
        _ => Tick::PRODUCTION,
    }
}

fn tick_ms(tick: Tick) -> f64 {
    tick.period().as_micros() as f64 / 1000.0
}

/// The kit's `<name>.chat.json`: its messages.
fn chat_messages(prompts: &Path, name: &str) -> Option<Value> {
    let v: Value =
        serde_json::from_slice(&std::fs::read(prompts.join(format!("{name}.chat.json"))).ok()?)
            .ok()?;
    v.get("messages").filter(|m| m.is_array()).cloned()
}

/// The count of the kit's `<name>.ids.json`: the chat template applied, as the server does.
fn ids_count(prompts: &Path, name: &str) -> Option<usize> {
    let v: Value =
        serde_json::from_slice(&std::fs::read(prompts.join(format!("{name}.ids.json"))).ok()?)
            .ok()?;
    v.as_array().map(Vec::len)
}

/// Why a pass is not an answer, or nothing.
fn failure(s: &Seen) -> Option<String> {
    s.error
        .clone()
        .or_else(|| (s.status != 200).then(|| format!("HTTP {}", s.status)))
}

fn finishes(passes: &[Seen]) -> Vec<String> {
    let mut f: Vec<String> = passes.iter().filter_map(|s| s.finish.clone()).collect();
    f.sort();
    f.dedup();
    f
}

fn token_range(passes: &[Seen]) -> Value {
    let n: Vec<u64> = passes.iter().filter_map(|s| s.completion_tokens).collect();
    json!({"min": n.iter().min(), "max": n.iter().max()})
}

/// A stream's passes: the first apart, the others' times; its decode rate from the first
/// content to the last, which a tick quantizes (a frame carries what came during it).
fn stream_section(passes: &[Seen]) -> Value {
    let (first, rest) = passes.split_first().expect("one pass at least");
    let good: Vec<&Seen> = rest.iter().filter(|s| s.ok()).collect();
    let decode: Vec<f64> = good
        .iter()
        .filter_map(
            |s| match (s.ttft_s, s.last_content_s, s.completion_tokens) {
                (Some(a), Some(b), Some(n)) if b > a && n > 1 => Some((n - 1) as f64 / (b - a)),
                _ => None,
            },
        )
        .collect();
    json!({
        "first": {"ttft_s": first.ttft_s, "end_s": first.end_s},
        "ttft_s": stats(&good.iter().filter_map(|s| s.ttft_s).collect::<Vec<_>>()),
        "last_content_s": stats(&good.iter().filter_map(|s| s.last_content_s).collect::<Vec<_>>()),
        "end_s": stats(&good.iter().map(|s| s.end_s).collect::<Vec<_>>()),
        "decode_tok_s": stats(&decode),
        "completion_tokens": token_range(passes),
        "finish": finishes(passes),
        "errors": passes.iter().filter_map(failure).collect::<Vec<_>>(),
    })
}

fn whole_section(passes: &[Seen]) -> Value {
    let (first, rest) = passes.split_first().expect("one pass at least");
    let e2e: Vec<f64> = rest.iter().filter(|s| s.ok()).map(|s| s.end_s).collect();
    json!({
        "first": {"e2e_s": first.end_s},
        "e2e_s": stats(&e2e),
        "completion_tokens": token_range(passes),
        "finish": finishes(passes),
        "errors": passes.iter().filter_map(failure).collect::<Vec<_>>(),
    })
}

/// The prompt `name` of the kit at the server `addr`: `1 + reps` streams, then as many whole
/// answers, of `decode` tokens at most; skipped, with why, when the kit has no chat of that
/// name or its ids and the tokens exceed `context`.
async fn engine_case(
    addr: SocketAddr,
    prompts: &Path,
    name: &str,
    tick: &str,
    s: &Settings,
    context: Option<usize>,
) -> Value {
    let ids_tokens = ids_count(prompts, name);
    let head = json!({"prompt": name, "tick": tick, "tick_ms": tick_ms(tick_of(tick)), "ids_tokens": ids_tokens});
    let skipped = |why: String| {
        let mut v = head.clone();
        v["skipped"] = json!(why);
        v
    };
    let Some(messages) = chat_messages(prompts, name) else {
        return skipped(format!("no {name}.chat.json in the kit"));
    };
    if let (Some(n), Some(ctx)) = (ids_tokens, context) {
        if n + s.decode > ctx {
            return skipped(format!(
                "{n} + {} tokens exceed the context of {ctx}",
                s.decode
            ));
        }
    }
    let (pool, url) = (client(), url(addr));
    let mut out = head.clone();
    let mut prompt_tokens = None;
    for (key, stream) in [("stream", true), ("whole", false)] {
        let b = body(&messages, s.decode, stream);
        let mut passes = Vec::new();
        for _ in 0..=s.reps {
            passes.push(chat(&pool, &url, &b, Instant::now(), 0).await);
        }
        prompt_tokens = prompt_tokens.or(passes[0].prompt_tokens);
        out[key] = if stream {
            stream_section(&passes)
        } else {
            whole_section(&passes)
        };
    }
    out["prompt_tokens"] = json!(prompt_tokens);
    out
}

// ---- llama.cpp's llama-server.

/// (version, file type) from llama-server's log: `build: N (sha) with ...` (`build = ` in
/// older ones), `file type = BF16` (`model ftype = ` in older ones).
fn llama_facts(log: &str) -> (Option<String>, Option<String>) {
    let version = log
        .lines()
        .find_map(|l| {
            ["build: ", "build = "]
                .iter()
                .find_map(|k| l.find(k).map(|i| &l[i + k.len()..]))
        })
        .and_then(|v| v.split(" with ").next())
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_owned);
    let file_type = log
        .lines()
        .find(|l| l.contains("file type") || l.contains("model ftype"))
        .and_then(|l| l.split_once('='))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
        .map(str::to_owned);
    (version, file_type)
}

/// (prefill seconds, prefill rate, decode rate) as llama-server's `timings` give them; refused
/// when it read other than the `tokens` ids sent, or decoded other than `decode` tokens.
fn llama_rates(v: &Value, tokens: usize, decode: usize) -> Result<(f64, f64, f64), String> {
    let t = &v["timings"];
    let number = |k: &str| {
        t[k].as_f64()
            .filter(|x| *x > 0.0)
            .ok_or_else(|| format!("llama-server's timings: no {k} above 0"))
    };
    let (prompt_n, prompt_ms) = (number("prompt_n")?, number("prompt_ms")?);
    let (predicted_n, predicted_ms) = (number("predicted_n")?, number("predicted_ms")?);
    if prompt_n != tokens as f64 {
        return Err(format!(
            "llama-server read {prompt_n} of the {tokens} ids sent"
        ));
    }
    if predicted_n != decode as f64 {
        return Err(format!(
            "llama-server decoded {predicted_n} tokens, not {decode}"
        ));
    }
    Ok((
        prompt_ms / 1000.0,
        prompt_n * 1000.0 / prompt_ms,
        predicted_n * 1000.0 / predicted_ms,
    ))
}

/// A llama-server, killed when dropped.
struct Llama {
    child: std::process::Child,
    port: u16,
    log: PathBuf,
}

impl Drop for Llama {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Llama {
    /// `server -m gguf -c ctx`, every layer on the GPU, one slot; ready once `/health` says so.
    async fn start(
        server: &Path,
        lib: Option<&Path>,
        gguf: &Path,
        ctx: usize,
    ) -> Result<Llama, String> {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .map_err(|e| format!("a loopback port: {e}"))?
            .port();
        let log = std::env::temp_dir().join(format!("x0ne-bench-llama-{}.log", std::process::id()));
        let file = std::fs::File::create(&log).map_err(|e| format!("{}: {e}", log.display()))?;
        let mut cmd = std::process::Command::new(server);
        cmd.arg("-m")
            .arg(gguf)
            .args(["-c", &ctx.to_string(), "-ngl", "999", "--host", "127.0.0.1"])
            .args(["--port", &port.to_string(), "-np", "1"])
            .stdin(std::process::Stdio::null())
            .stdout(file.try_clone().map_err(|e| e.to_string())?)
            .stderr(file);
        if let Some(lib) = lib {
            let old = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            let path = if old.is_empty() {
                lib.display().to_string()
            } else {
                format!("{}:{old}", lib.display())
            };
            cmd.env("LD_LIBRARY_PATH", path);
        }
        let child = cmd
            .spawn()
            .map_err(|e| format!("{}: {e}", server.display()))?;
        let mut l = Llama { child, port, log };
        let pool = client();
        let t = Instant::now();
        loop {
            if let Ok(Some(status)) = l.child.try_wait() {
                return Err(format!("llama-server left ({status}): {}", l.tail()));
            }
            if let Ok(r) = pool.get(l.at("/health")).send().await {
                if r.status() == 200 {
                    return Ok(l);
                }
            }
            if t.elapsed() > Duration::from_mins(15) {
                return Err(format!("llama-server not ready after 900 s: {}", l.tail()));
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    fn at(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }

    fn read_log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// The end of its log, for a reason.
    fn tail(&self) -> String {
        let log = self.read_log();
        let lines: Vec<&str> = log.lines().collect();
        lines[lines.len().saturating_sub(8)..].join(" | ")
    }

    /// One greedy completion of `ids`, `decode` tokens whatever the end of sentence says.
    async fn complete(
        &self,
        pool: &reqwest::Client,
        ids: &[u32],
        decode: usize,
    ) -> Result<(f64, f64, f64, f64), String> {
        let b = json!({"prompt": ids, "n_predict": decode, "temperature": 0, "top_k": 1,
                       "ignore_eos": true, "cache_prompt": false, "stream": false});
        let t = Instant::now();
        let r = pool
            .post(self.at("/completion"))
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(b.to_string())
            .send()
            .await
            .map_err(|e| format!("no answer: {e}"))?;
        let status = r.status().as_u16();
        let bytes = r.bytes().await.map_err(|e| format!("body cut: {e}"))?;
        let e2e_s = t.elapsed().as_secs_f64();
        if status != 200 {
            let head: String = String::from_utf8_lossy(&bytes).chars().take(160).collect();
            return Err(format!("HTTP {status}: {head}"));
        }
        let v: Value = serde_json::from_slice(&bytes).map_err(|e| format!("not JSON: {e}"))?;
        let (prefill_s, prefill, rate) = llama_rates(&v, ids.len(), decode)?;
        Ok((prefill_s, prefill, rate, e2e_s))
    }
}

/// The settings' model directory and its name.
fn model_of(s: &Settings) -> (PathBuf, Option<String>) {
    let dir = s
        .model
        .clone()
        .expect("X0NE_BENCH_MODEL: the model's directory");
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned());
    (dir, name)
}

/// llama.cpp on the ids core-bench measures: `X0NE_BENCH_LENGTHS` of the kit or drawn from
/// its seed, `max` as long as the model's positions allow, `1 + reps` passes each. Its
/// rates are llama-server's own `timings`; the response time is this client's.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "llama-server on a GPU: X0NE_BENCH_LLAMA_SERVER, X0NE_BENCH_GGUF (make bench)"]
async fn baseline_llama() {
    let s = from_env();
    let server = s
        .llama_server
        .clone()
        .expect("X0NE_BENCH_LLAMA_SERVER: a llama-server built for this GPU");
    let gguf = s
        .gguf
        .clone()
        .expect("X0NE_BENCH_GGUF: a GGUF of the model");
    let (dir, name) = model_of(&s);
    let config: Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).expect("config.json"))
            .expect("config.json is JSON");
    let field = |k: &str| {
        config[k]
            .as_u64()
            .unwrap_or_else(|| panic!("config.json: no {k}")) as usize
    };
    let (vocab, mpe) = (field("vocab_size"), field("max_position_embeddings"));
    let planned = plan(&s.lengths, s.prompts.as_deref(), vocab);
    let need = |n: usize| n + s.decode;
    let ctx = if planned.iter().any(|p| p.ids == Ids::Max) {
        mpe
    } else {
        planned
            .iter()
            .filter_map(|p| match &p.ids {
                Ids::Ready(v) if need(v.len()) <= mpe => Some(need(v.len())),
                _ => None,
            })
            .max()
            .unwrap_or_else(|| need(20).min(mpe))
    };
    let llama = match Llama::start(&server, s.llama_lib.as_deref(), &gguf, ctx).await {
        Ok(l) => l,
        Err(why) if why.to_lowercase().contains("out of memory") => {
            print_result(
                &json!({"schema": 1, "kind": "baseline", "engine": "llama.cpp",
                                 "model": name, "refused": why}),
            );
            return;
        }
        Err(why) => panic!("{why}"),
    };
    let (version, file_type) = llama_facts(&llama.read_log());
    let pool = client();
    let mut lengths = Vec::new();
    for p in planned {
        let ids = match p.ids {
            Ids::Ready(v) => v,
            Ids::Max => synthetic(ctx - s.decode, vocab),
            Ids::Bad(why) => {
                lengths.push(
                    json!({"name": p.name, "source": p.source, "status": "error", "reason": why}),
                );
                continue;
            }
        };
        let tokens = ids.len();
        if need(tokens) > ctx {
            lengths.push(json!({"name": p.name, "tokens": tokens, "source": p.source, "status": "refused",
                                "reason": format!("{tokens} + {} tokens exceed the context of {ctx}", s.decode)}));
            continue;
        }
        eprintln!("baseline: {}: {tokens} ids, 1 + {} passes", p.name, s.reps);
        let mut passes = Vec::new();
        let mut failed = None;
        for _ in 0..=s.reps {
            match llama.complete(&pool, &ids, s.decode).await {
                Ok(r) => passes.push(r),
                Err(why) => {
                    failed = Some(why);
                    break;
                }
            }
        }
        if let Some(why) = failed {
            lengths.push(json!({"name": p.name, "tokens": tokens, "source": p.source, "status": "error", "reason": why}));
            continue;
        }
        let (first, rest) = passes.split_first().expect("1 + reps passes");
        let col =
            |f: fn(&(f64, f64, f64, f64)) -> f64| stats(&rest.iter().map(f).collect::<Vec<_>>());
        lengths.push(json!({
            "name": p.name, "tokens": tokens, "source": p.source, "status": "ok",
            "first": {"prefill_s": first.0, "prefill_tok_s": first.1, "decode_tok_s": first.2, "e2e_s": first.3},
            "prefill_s": col(|r| r.0), "prefill_tok_s": col(|r| r.1), "decode_tok_s": col(|r| r.2),
            "e2e_s": col(|r| r.3),
        }));
    }
    print_result(&json!({
        "schema": 1, "kind": "baseline", "engine": "llama.cpp", "model": name,
        "server_version": version, "file_type": file_type, "ctx": ctx,
        "decode_tokens": s.decode, "reps": s.reps, "lengths": lengths,
    }));
}

/// On a GPU, through x0ne Core: `make bench` runs each alone (`--exact`).
mod gpu {
    use super::*;

    /// A model loaded through the registry as a server loads it, at its whole context.
    struct Loaded {
        model: Arc<dyn LoadedModel>,
        load_s: f64,
        context: Option<usize>,
        name: Option<String>,
        /// `X0NE_BENCH_STEP_TIMES`: the batch's steps, timed.
        steps: Option<Steps>,
    }

    /// The batch of `X0NE_BENCH_STEP_TIMES`: the model as itself, whose step thread counts
    /// its overruns, the gauge its steps are timed into, and its windows.
    struct Steps {
        model: Arc<crate::core_batch::CoreBatchModel>,
        gauge: Arc<crate::core_backend::step_gauge::Gauge>,
        windows: crate::core_batch::Windows,
    }

    /// The model of the settings; or, the card refusing it (out of memory), `None` and the
    /// refusal printed as the result of `kind`.
    fn loaded(s: &Settings, kind: &str) -> Option<Loaded> {
        let (dir, name) = model_of(s);
        eprintln!("bench: {kind}: loading {}", dir.display());
        let read = |f: &str| {
            crate::fsread::read_model_file(&dir, f)
                .unwrap_or_else(|e| panic!("{}: {e}", dir.join(f).display()))
        };
        let registry = crate::backends::Registry::default();
        let entry = registry
            .get("core")
            .expect("no core backend in this build: --features cuda");
        let t = Instant::now();
        let artifacts = crate::model_spec::ModelArtifacts {
            config_json: read("config.json"),
            tokenizer_json: read("tokenizer.json"),
        };
        let weights =
            crate::shards::map_dir(&dir).unwrap_or_else(|e| panic!("{}: {e:#}", dir.display()));
        let key = crate::keys::test_released_key(vec![7u8; 32]);
        let loading = match (s.batch, s.step_times) {
            // The same batch, its steps timed, and the model kept as itself for its overruns.
            (Some((shape, windows)), true) => {
                let gauge = Arc::new(crate::core_backend::step_gauge::Gauge::default());
                timed_batch(&artifacts, &weights.as_files(), shape, windows, &gauge).map(|m| {
                    let m = Arc::new(m);
                    let model: Arc<dyn LoadedModel> = m.clone();
                    let steps = Steps {
                        model: m,
                        gauge,
                        windows,
                    };
                    (model, Some(steps))
                })
            }
            (batch, _) => match (batch, s.session) {
                (None, None) => entry.open(artifacts, "cuda"),
                (Some((shape, windows)), _) => batch_backend(artifacts, shape, windows),
                (None, Some(shape)) => session_backend(artifacts, shape),
            }
            .unwrap_or_else(|e| panic!("core: {e:#}"))
            .load_files(&weights.as_files(), &key)
            .map(|m| (Arc::from(m), None)),
        };
        match loading {
            Ok((model, steps)) => {
                let context = model.serving_limits().map(|(c, _)| c);
                Some(Loaded {
                    model,
                    load_s: t.elapsed().as_secs_f64(),
                    context,
                    name,
                    steps,
                })
            }
            Err(e) if format!("{e:#}").contains("OUT_OF_MEMORY") => {
                print_result(
                    &json!({"schema": 1, "kind": kind, "model": name, "refused": format!("{e:#}")}),
                );
                None
            }
            Err(e) => panic!("core: loading {}: {e:#}", dir.display()),
        }
    }

    /// x0ne Core's blind batch of `shape`, as a cloud config that names it.
    #[cfg(feature = "cuda")]
    fn batch_backend(
        artifacts: crate::model_spec::ModelArtifacts,
        shape: crate::core_batch::BatchShape,
        windows: crate::core_batch::Windows,
    ) -> anyhow::Result<Box<dyn crate::backend::InferenceBackend + Send + Sync>> {
        crate::core_backend::open_engine(
            artifacts,
            "cuda",
            crate::core_backend::CoreEngine::Batch { shape, windows },
        )
    }

    /// x0ne Core's session batch of `shape`.
    #[cfg(feature = "cuda")]
    fn session_backend(
        artifacts: crate::model_spec::ModelArtifacts,
        shape: crate::session_batch::SessionShape,
    ) -> anyhow::Result<Box<dyn crate::backend::InferenceBackend + Send + Sync>> {
        crate::core_backend::open_engine(
            artifacts,
            "cuda",
            crate::core_backend::CoreEngine::Session { shape },
        )
    }

    #[cfg(not(feature = "cuda"))]
    fn session_backend(
        _: crate::model_spec::ModelArtifacts,
        _: crate::session_batch::SessionShape,
    ) -> anyhow::Result<Box<dyn crate::backend::InferenceBackend + Send + Sync>> {
        anyhow::bail!("X0NE_BENCH_SESSION: this build links no session engine (--features cuda)")
    }

    #[cfg(not(feature = "cuda"))]
    fn batch_backend(
        _: crate::model_spec::ModelArtifacts,
        _: crate::core_batch::BatchShape,
        _: crate::core_batch::Windows,
    ) -> anyhow::Result<Box<dyn crate::backend::InferenceBackend + Send + Sync>> {
        anyhow::bail!("X0NE_BENCH_BATCH: this build links no batch engine (--features cuda)")
    }

    /// That batch, its engine's steps timed into `gauge` (`X0NE_BENCH_STEP_TIMES`).
    #[cfg(feature = "cuda")]
    fn timed_batch(
        artifacts: &crate::model_spec::ModelArtifacts,
        weights: &crate::backend::WeightFiles<'_>,
        shape: crate::core_batch::BatchShape,
        windows: crate::core_batch::Windows,
        gauge: &Arc<crate::core_backend::step_gauge::Gauge>,
    ) -> anyhow::Result<crate::core_batch::CoreBatchModel> {
        crate::core_backend::step_gauge::batch(
            artifacts,
            weights,
            shape,
            windows,
            Arc::clone(gauge),
        )
    }

    #[cfg(not(feature = "cuda"))]
    fn timed_batch(
        _: &crate::model_spec::ModelArtifacts,
        _: &crate::backend::WeightFiles<'_>,
        _: crate::core_batch::BatchShape,
        _: crate::core_batch::Windows,
        _: &Arc<crate::core_backend::step_gauge::Gauge>,
    ) -> anyhow::Result<crate::core_batch::CoreBatchModel> {
        anyhow::bail!("X0NE_BENCH_STEP_TIMES: this build links no batch engine (--features cuda)")
    }

    fn prompts(s: &Settings) -> PathBuf {
        s.prompts
            .clone()
            .expect("X0NE_BENCH_PROMPTS: the prompt kit")
    }

    /// The device memory in use, MiB, read through a CUDA context of its own: the whole
    /// device, the engine's and this reading's.
    #[cfg(feature = "cuda")]
    fn vram_reader() -> Arc<dyn Fn() -> Option<u64> + Send + Sync> {
        match x0ne_core_runtime::gpu::Gpu::new() {
            Ok(g) => {
                let g = std::sync::Mutex::new(g);
                Arc::new(move || {
                    let (free, total) = g.lock().ok()?.mem_info().ok()?;
                    Some(total.saturating_sub(free) >> 20)
                })
            }
            Err(e) => {
                eprintln!("bench: soak: no reading of the device memory: {e}");
                Arc::new(|| None)
            }
        }
    }

    #[cfg(not(feature = "cuda"))]
    fn vram_reader() -> Arc<dyn Fn() -> Option<u64> + Send + Sync> {
        Arc::new(|| None)
    }

    /// One answer before the measures: a fresh server's first request is not one of them.
    async fn warm(url: &str, b: &Value) {
        let w = chat(&client(), url, b, Instant::now(), 0).await;
        assert!(w.ok(), "the warm-up request: {w:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "GPU: X0NE_BENCH_MODEL (make bench)"]
    async fn engine() {
        let s = from_env();
        let Some(Loaded {
            model,
            load_s,
            context,
            name,
            steps: _,
        }) = loaded(&s, "engine")
        else {
            return;
        };
        let kit = prompts(&s);
        let mut cases = Vec::new();
        for tick in &s.ticks {
            let addr = spawn(
                model.clone(),
                tick_of(tick),
                Admission::new(s.max_queue),
                lanes(&s),
            )
            .await;
            for p in &s.engine_prompts {
                eprintln!("bench: engine: {p} at the {tick} tick");
                cases.push(engine_case(addr, &kit, p, tick, &s, context).await);
            }
        }
        print_result(&json!({
            "schema": 1, "kind": "engine", "model": name, "decode_tokens": s.decode, "reps": s.reps,
            "context_tokens": context, "load_s": load_s, "device": model.compute_device(), "cases": cases,
        }));
    }

    /// A cloud start's stages that need no TD, timed as the journal's lines
    /// (`startup`): the catalog model of `X0NE_STARTUP_MODEL` found in the
    /// store `X0NE_STARTUP_STORE` and hashed by the cloud intake, offline; the
    /// backend opened; the model loaded from the intake's mappings; the
    /// warm-up generation of `cloud_serve::load`. No attestation, no
    /// download, no TLS and no client: their lines are written at once, so
    /// the nine lines and their order are a real start's.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "GPU: X0NE_STARTUP_STORE, X0NE_STARTUP_MODEL"]
    async fn startup() {
        use crate::startup::{Reading, Stage, Timeline};
        let began = Instant::now();
        let lines = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let kept = lines.clone();
        let timeline = Arc::new(Timeline::with(
            Box::new(move || Reading {
                process: began.elapsed(),
                boot: crate::startup::boottime(),
            }),
            Box::new(move |stage, took, at| {
                let l = crate::startup::line(stage, took, at);
                eprintln!("x0ne-infer: {l}");
                kept.lock().unwrap().push(l);
                Ok(())
            }),
        ));
        timeline.mark(Stage::Process);
        let root = std::env::var_os("X0NE_STARTUP_STORE")
            .map(PathBuf::from)
            .expect("X0NE_STARTUP_STORE: a model store's root");
        let name = std::env::var("X0NE_STARTUP_MODEL").expect("X0NE_STARTUP_MODEL: a catalog name");
        let catalog = crate::registry::Catalog::embedded();
        let entry = catalog.get(&name).unwrap_or_else(|e| panic!("{name}: {e}"));
        timeline.mark(Stage::Attestation);
        struct Fetched(Arc<Timeline>);
        impl crate::registry::Progress for Fetched {
            fn fetched(&mut self) {
                self.0.mark(Stage::WeightPull);
            }
        }
        let store = crate::registry::Store::new(root);
        let served = crate::registry::pull_served(
            &store,
            &crate::registry::Source::offline(),
            entry,
            &mut Fetched(timeline.clone()),
        )
        .await
        .unwrap_or_else(|(code, why)| panic!("intake of {name}: {code}: {why}"));
        timeline.mark(Stage::Hashing);
        let registry = crate::backends::Registry::default();
        let backend = registry
            .get("core")
            .expect("no core backend in this build: --features cuda")
            .open(
                crate::model_spec::ModelArtifacts {
                    config_json: served.config_json.clone(),
                    tokenizer_json: served.tokenizer_json.clone(),
                },
                "cuda",
            )
            .unwrap_or_else(|e| panic!("core: {e:#}"));
        timeline.mark(Stage::Listening);
        let key = crate::keys::test_released_key(vec![7u8; 32]);
        timeline.mark(Stage::Key);
        let model = backend
            .load_files(&served.weight_files(), &key)
            .unwrap_or_else(|e| panic!("core: loading {name}: {e:#}"));
        assert_eq!(model.model_digest_hex(), served.digest_hex);
        timeline.mark(Stage::ModelLoad);
        model
            .generate(
                &Prompt::text(crate::cloud_serve::WARM_UP_PROMPT),
                crate::cloud_serve::WARM_UP_TOKENS,
            )
            .unwrap_or_else(|e| panic!("warm-up: {e:#}"));
        timeline.mark(Stage::WarmUp);
        timeline.mark(Stage::Ready);
        // After ready: the first question's first token, and a second one.
        let mut first_tokens = Vec::new();
        for _ in 0..2 {
            let t = Instant::now();
            model
                .generate(&Prompt::text(crate::cloud_serve::WARM_UP_PROMPT), 1)
                .unwrap_or_else(|e| panic!("first token: {e:#}"));
            first_tokens.push(t.elapsed().as_secs_f64());
        }
        let lines = lines.lock().unwrap().clone();
        print_result(&json!({
            "schema": 1, "kind": "startup", "model": name, "lines": lines,
            "one_token_after_ready_s": first_tokens,
            "weight_bytes": served.weights.iter().map(|(_, m)| m.len() as u64).sum::<u64>(),
        }));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "GPU: X0NE_BENCH_MODEL (make bench)"]
    async fn load() {
        let s = from_env();
        let Some(Loaded {
            model,
            load_s,
            context,
            name,
            steps,
        }) = loaded(&s, "load")
        else {
            return;
        };
        let kit = prompts(&s);
        let messages = chat_messages(&kit, &s.load_prompt)
            .unwrap_or_else(|| panic!("no {}.chat.json in {}", s.load_prompt, kit.display()));
        let addr = spawn(
            model,
            Tick::PRODUCTION,
            Admission::new(s.max_queue),
            lanes(&s),
        )
        .await;
        let (u, b) = (url(addr), body(&messages, s.load_tokens, true));
        warm(&u, &b).await;
        let mut levels = Vec::new();
        for &c in &s.clients {
            // X0NE_BENCH_STEP_TIMES: the steps of this level alone, and the overruns before it.
            let before = steps.as_ref().map(|st| {
                drop(st.gauge.take());
                st.model.overruns()
            });
            eprintln!("bench: load: {c} clients for {} s", s.level_secs);
            let run_for = Duration::from_secs(s.level_secs as u64);
            let (seen, seconds) = run_clients(&u, &b, c, Instant::now(), run_for).await;
            levels.push(level_summary(&seen, c, seconds));
            if let (Some(st), Some(before)) = (&steps, before) {
                let overruns = st.model.overruns().saturating_sub(before);
                let taken = st.gauge.take();
                for line in crate::core_backend::step_gauge::report(c, &taken, st.windows, overruns)
                {
                    eprintln!("{line}");
                }
            }
        }
        print_result(&json!({
            "schema": 1, "kind": "load", "model": name, "tick": "production",
            "tick_ms": tick_ms(Tick::PRODUCTION), "max_queue": s.max_queue, "ceiling": CEILING,
            "prompt": s.load_prompt, "max_tokens": s.load_tokens, "level_s": s.level_secs,
            "context_tokens": context, "load_s": load_s, "levels": levels, "batch": batch_json(&s),
        }));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "GPU: X0NE_BENCH_MODEL (make bench)"]
    async fn soak() {
        let s = from_env();
        let Some(Loaded {
            model,
            load_s,
            context,
            name,
            steps: _,
        }) = loaded(&s, "soak")
        else {
            return;
        };
        let kit = prompts(&s);
        let messages = chat_messages(&kit, &s.load_prompt)
            .unwrap_or_else(|| panic!("no {}.chat.json in {}", s.load_prompt, kit.display()));
        let addr = spawn(
            model,
            Tick::PRODUCTION,
            Admission::new(s.max_queue),
            lanes(&s),
        )
        .await;
        let (u, b) = (url(addr), body(&messages, s.load_tokens, true));
        warm(&u, &b).await;
        eprintln!(
            "bench: soak: {} clients for {} s",
            s.soak_clients, s.soak_secs
        );
        let (seen, samples, ran_s) = super::soak(
            &u,
            &b,
            s.soak_clients,
            Duration::from_secs(s.soak_secs as u64),
            Duration::from_secs(s.soak_window_secs as u64),
            vram_reader(),
        )
        .await;
        let (windows, summary) = soak_summary(
            &seen,
            &samples,
            s.soak_secs as f64,
            s.soak_window_secs as f64,
        );
        print_result(&json!({
            "schema": 1, "kind": "soak", "model": name, "tick": "production",
            "clients": s.soak_clients, "seconds": s.soak_secs, "window_s": s.soak_window_secs,
            "ran_s": ran_s, "prompt": s.load_prompt, "max_tokens": s.load_tokens,
            "max_queue": s.max_queue, "context_tokens": context, "load_s": load_s,
            "windows": windows, "summary": summary,
        }));
    }

    /// The directory an environment variable of the G1 test names.
    #[cfg(feature = "cuda")]
    fn b1_dir(var: &str) -> PathBuf {
        PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("set {var}")))
    }

    /// The model's metadata, as the registry reads it.
    #[cfg(feature = "cuda")]
    fn g1_artifacts(d: &Path) -> crate::model_spec::ModelArtifacts {
        let read = |f: &str| crate::fsread::read_model_file(d, f).unwrap();
        crate::model_spec::ModelArtifacts {
            config_json: read("config.json"),
            tokenizer_json: read("tokenizer.json"),
        }
    }

    /// Leaves after `after` reads of `alive`: a caller gone mid-answer.
    #[cfg(feature = "cuda")]
    struct LeavesAfter {
        after: usize,
        reads: std::cell::Cell<usize>,
    }

    #[cfg(feature = "cuda")]
    impl crate::backend::TokenSink for LeavesAfter {
        fn started(&mut self) -> std::ops::ControlFlow<()> {
            std::ops::ControlFlow::Continue(())
        }
        fn delta(&mut self, _: &str) -> std::ops::ControlFlow<()> {
            std::ops::ControlFlow::Continue(())
        }
        fn alive(&self) -> bool {
            let n = self.reads.get();
            self.reads.set(n + 1);
            n < self.after
        }
    }

    /// The session batch of `shape` over the model of `X0NE_BENCH_MODEL`, as itself.
    #[cfg(feature = "cuda")]
    fn session_model(
        shape: crate::session_batch::SessionShape,
    ) -> crate::session_batch::SessionBatchModel {
        let d = model_of(&from_env()).0;
        let weights = crate::shards::map_dir(&d).unwrap();
        crate::core_backend::load_session(&g1_artifacts(&d), &weights.as_files(), "cuda", shape)
            .unwrap()
    }

    /// Every lane and page of `model` free, nothing waiting, and the engine's client bytes and
    /// page-locked buffers all zero, as x0ne Core reads them back.
    #[cfg(feature = "cuda")]
    fn session_empty(model: &crate::session_batch::SessionBatchModel, what: &str) {
        let i = model.inspect().expect("the step thread runs");
        assert_eq!(
            (i.waiting, i.lanes_held, i.lanes_free, i.pages.1),
            (0, 0, model.shape().lanes, i.pages.0),
            "{what}: {i:?}"
        );
        assert!(i.no_client_data, "{what}: client data left: {i:?}");
    }

    /// SECURITY, gate G1 of the session batch, through the Engine on the model
    /// of `X0NE_BENCH_MODEL` (Qwen3-8B): `SessionBatchModel` over x0ne Core's session engine
    /// (32 lanes of 4096 positions, chunks of 512, pages as the card holds; with
    /// `X0NE_G1_MAX_CTX`, lanes of that many positions, never fewer than 4096: the shape a
    /// node serves, before it is switched on). 32 requests, the
    /// 16 prompts of G1 greedy (picked on the device) and the same 16 sampled with their own
    /// seeds (picked on the host from their rows), each alone first; then groups of 2, 8, 16
    /// and 32 sent at once, in two drawn orders each, the first of each group leaving after
    /// five reads: every other answer is its answer alone, text and token count, bit for bit.
    /// The requests of a group did share steps: no step held two requests while each ran
    /// alone, and every group ran steps of two requests or more (counted by the step thread,
    /// the widest printed). After every group, every lane and page free and the engine's
    /// client data zero. A failure is an answer that follows its neighbours, their order or a
    /// cancellation (a row read from another lane's pages, a token fed to another lane), a
    /// lane or page kept, or a group served one request after another.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU: X0NE_BENCH_MODEL (Qwen3-8B)"]
    fn g1_session_answers_are_their_alone_answers() {
        use crate::backend::{BatchKey, Sampling};
        let shape = crate::session_batch::SessionShape {
            lanes: 32,
            max_ctx: g1_max_ctx(&|k| std::env::var(k).ok()).unwrap_or_else(|e| panic!("{e}")),
            pages: 0,
            chunk: 512,
        };
        println!(
            "MEASURE g1-session shape: {} lanes of {} positions, chunks of {}",
            shape.lanes, shape.max_ctx, shape.chunk
        );
        let model = session_model(shape);
        let client = BatchKey::Client([9u8; 32]);
        let max = 32;
        let prompts = g1_prompts();
        let params_of = |i: usize| {
            let mut p = GenerationParams::greedy(max);
            if i >= 16 {
                p.sampling = Some(Sampling {
                    temperature: 0.8,
                    top_p: 0.95,
                    seed: 1660 + i as u64,
                });
            }
            p
        };
        let ask = |i: usize, sink: &mut dyn crate::backend::TokenSink| {
            model.generate_ids(client, &Prompt::text(&prompts[i % 16]), &params_of(i), sink)
        };
        let t = Instant::now();
        // Each request's token ids alone, and the text they decode to.
        let alone: Vec<(Vec<u32>, String)> = (0..32)
            .map(|i| {
                let (c, ids) = ask(i, &mut NoSink).unwrap();
                (ids, c.text.clone())
            })
            .collect();
        println!(
            "MEASURE g1-session alone 32 requests in {:.2} s",
            t.elapsed().as_secs_f64()
        );
        session_empty(&model, "after the requests alone");
        let widths = || model.inspect().expect("the step thread runs").widths;
        let alone_widths = widths();
        assert_eq!(
            alone_widths[2..].iter().sum::<u64>(),
            0,
            "a step of two requests while each ran alone: {alone_widths:?}"
        );
        let mut rng = crate::prop_kit_tests::Rng::new(0xA1_1660);
        let mut checked = 0;
        for b in [2usize, 8, 16, 32] {
            for order in 0..2 {
                let mut idx: Vec<usize> = (0..32).collect();
                for i in (1..idx.len()).rev() {
                    idx.swap(i, rng.below(i + 1));
                }
                let group: Vec<usize> = idx.into_iter().take(b).collect();
                let before = widths();
                let t = Instant::now();
                let got: Vec<(
                    usize,
                    anyhow::Result<(crate::backend::Completion, Vec<u32>)>,
                )> = std::thread::scope(|scope| {
                    let runs: Vec<_> = group
                        .iter()
                        .enumerate()
                        .map(|(n, &i)| {
                            let ask = &ask;
                            scope.spawn(move || {
                                std::thread::sleep(std::time::Duration::from_millis(3 * n as u64));
                                let r = if n == 0 {
                                    let mut sink = LeavesAfter {
                                        after: 5,
                                        reads: std::cell::Cell::new(0),
                                    };
                                    ask(i, &mut sink)
                                } else {
                                    ask(i, &mut NoSink)
                                };
                                (i, r)
                            })
                        })
                        .collect();
                    runs.into_iter().map(|r| r.join().unwrap()).collect()
                });
                let took = t.elapsed().as_secs_f64();
                for (n, (i, r)) in got.into_iter().enumerate() {
                    if n == 0 {
                        let e = r.expect_err("the leaver was answered");
                        assert!(
                            e.downcast_ref::<crate::backend::Cancelled>().is_some(),
                            "group {b} order {order}: the leaver ended otherwise: {e:#}"
                        );
                        continue;
                    }
                    let (c, ids) =
                        r.unwrap_or_else(|e| panic!("group {b} order {order}: request {i}: {e:#}"));
                    assert_eq!(
                        (&ids, &c.text),
                        (&alone[i].0, &alone[i].1),
                        "group {b} order {order}: request {i} ({}) is not its answer alone",
                        if i < 16 { "greedy" } else { "sampled" }
                    );
                    checked += 1;
                }
                session_empty(&model, &format!("after group {b} order {order}"));
                let after = widths();
                let shared: u64 = (2..after.len()).map(|w| after[w] - before[w]).sum();
                let widest = (0..after.len())
                    .rev()
                    .find(|&w| after[w] > before[w])
                    .unwrap_or(0);
                assert!(
                    shared > 0,
                    "group {b} order {order}: no step held two of its requests"
                );
                println!(
                    "MEASURE g1-session group {b} order {order}: {took:.2} s, {shared} steps \
                     of two requests or more, the widest of {widest}"
                );
            }
        }
        println!("MEASURE g1-session answers compared {checked}, all identical");
    }

    /// SECURITY, stage 4b (invariants 1, 1b, 2 and 5 on x0ne Core's session
    /// engine): the three boots of `cloud_e2e_tests::session_callers` on the model of
    /// `X0NE_BENCH_MODEL` (Qwen3-8B) at G1's shape (32 lanes of 4096 positions, chunks of 512,
    /// pages as the card holds). Each boot loads the engine anew, its step thread recording
    /// each launch to the file `X0NE_STEP_KEYS` names (`core_backend::load_session_recording`);
    /// a relay asked for that session batch stands before the first two, and callers who are
    /// x0ne-sdk seal their batch secrets to the TD it verified. Read from the history files and
    /// each answer's `x0ne.step_request`: no step holds two keys, and two requests of one
    /// caller shared one (two secrets); two sessions of one secret shared a step and the caller
    /// of another never joined them, each answer its answer alone; one secret is one key
    /// whatever the session, the connection and the carrier's header, and the same sealed bytes
    /// sent again are refused with no line; one secret is two keys at two boots, of one config
    /// byte for byte too. It prints the first token and the tokens per second of A, B and C,
    /// alone and together. The TDs pad at the production tick; the evidence is the lab's
    /// (no TDX here). A failure is one of `session_callers::served`'s.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU: X0NE_BENCH_MODEL (Qwen3-8B), X0NE_STEP_KEYS"]
    fn sealed_callers_share_a_session_steps_by_their_secret_behind_a_relay() {
        use crate::cloud_e2e_tests::session_callers::{served, Load, Run};
        let d = model_of(&from_env()).0;
        let history = PathBuf::from(
            std::env::var_os(crate::step_keys::ENV)
                .unwrap_or_else(|| panic!("set {}", crate::step_keys::ENV)),
        );
        let shape = crate::session_batch::SessionShape {
            lanes: 32,
            max_ctx: 4096,
            pages: 0,
            chunk: 512,
        };
        let load: Load = Arc::new(move || {
            let weights = crate::shards::map_dir(&d)?;
            let model = crate::core_backend::load_session_recording(
                &g1_artifacts(&d),
                &weights.as_files(),
                "cuda",
                shape,
            )?;
            Ok(Box::new(model) as Box<dyn LoadedModel>)
        });
        served(&Run {
            on: "the RTX 5090 (Qwen3-8B, 32 lanes of 4096, chunks of 512)",
            model: "qwen3:8b".into(),
            shape: crate::cloud_config::SessionBatch {
                lanes: 32,
                max_ctx: 4096,
                chunk: 512,
                pages: 0,
            },
            load,
            history,
            prompts: g1_prompts().into_iter().take(12).collect(),
            max_tokens: 32,
            timed: (5, 64),
            load_within: Duration::from_secs(900),
            production_tick: true,
        });
    }

    /// Stage 5, measurement only: the plan of [`b1_waves`] (`X0NE_B1_PLAN`, bench-engine.py's
    /// load) sent through the served sealed path on the model of `X0NE_BENCH_MODEL`:
    /// `X0NE_SERVED_CALLERS` (16) sessions of x0ne-sdk, each question sealed as a stream, the
    /// relay (`relay::run`), the TD's own server over mutual TLS, each receipt checked
    /// (`cloud_e2e_tests::served_load`). Without `X0NE_BENCH_SESSION`: the relay asks for no
    /// batch, the TD answers one stream at a time on x0ne Core (before). With it: the relay
    /// asks for that session batch, and the callers hold `X0NE_SERVED_SECRETS` batch secrets
    /// between them, spread as `X0NE_SERVED_SPREAD` says (after); with `X0NE_STEP_KEYS` its
    /// step thread records each launch to that file (`core_backend::load_session_recording`),
    /// read after every wave for the requests each step held and the batch keys they ran
    /// under, and without it the session batch is loaded as a server loads it and no step is
    /// read. The waves of `X0NE_SERVED_AGAIN` are sent once more after the plan; each question
    /// of the waves of `X0NE_SERVED_ALONE` is first asked alone, and every later answer to it
    /// must be that one. The ceiling of a completion is the plan's largest `max_tokens`. One
    /// line per request and per wave (`served-request:`, `served-wave:`); a refusal is a line.
    /// The TD pads at the production tick; the evidence is the lab's (no TDX here). A failure
    /// is a TD that does not come to serve, an answer that is not its answer alone, or a launch
    /// that held requests of two batch keys.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU: X0NE_BENCH_MODEL (Qwen3-8B), X0NE_B1_PLAN, X0NE_SERVED_SECRETS"]
    fn served_waves() {
        use crate::cloud_e2e_tests::served_load::{run, Bench, Load};
        let s = from_env();
        let set = served(&|k| std::env::var(k).ok(), s.session.is_some())
            .unwrap_or_else(|e| panic!("{e}"));
        let d = model_of(&s).0;
        let plan_path = std::env::var("X0NE_B1_PLAN").expect("X0NE_B1_PLAN: the plan file");
        let plan: Value = serde_json::from_slice(&std::fs::read(&plan_path).expect("the plan"))
            .expect("the plan's JSON");
        let ceiling = plan["waves"]
            .as_array()
            .expect("waves")
            .iter()
            .filter_map(|w| w["max_tokens"].as_u64())
            .max()
            .expect("a wave") as usize;
        let history = s
            .session
            .and_then(|_| std::env::var_os(crate::step_keys::ENV))
            .map(PathBuf::from);
        let recording = history.is_some();
        let (batch, load): (_, Load) = match s.session {
            None => (
                None,
                Arc::new(move || {
                    let registry = crate::backends::Registry::default();
                    let entry = registry
                        .get("core")
                        .ok_or_else(|| anyhow::anyhow!("no core backend in this build"))?;
                    let weights = crate::shards::map_dir(&d)?;
                    let key = crate::keys::test_released_key(vec![7u8; 32]);
                    entry
                        .open(g1_artifacts(&d), "cuda")?
                        .load_files(&weights.as_files(), &key)
                }),
            ),
            Some(shape) => (
                Some(crate::cloud_config::SessionBatch {
                    lanes: u32::try_from(shape.lanes).expect("lanes"),
                    max_ctx: u32::try_from(shape.max_ctx).expect("max_ctx"),
                    chunk: u32::try_from(shape.chunk).expect("chunk"),
                    pages: u32::try_from(shape.pages).expect("pages"),
                }),
                Arc::new(move || {
                    let weights = crate::shards::map_dir(&d)?;
                    let (artifacts, files) = (g1_artifacts(&d), weights.as_files());
                    let model = if recording {
                        crate::core_backend::load_session_recording(
                            &artifacts, &files, "cuda", shape,
                        )?
                    } else {
                        crate::core_backend::load_session(&artifacts, &files, "cuda", shape)?
                    };
                    Ok(Box::new(model) as Box<dyn LoadedModel>)
                }),
            ),
        };
        run(&Bench {
            on: format!(
                "x0ne Core ({}), {}",
                set.model,
                s.session
                    .map_or("one answer at a time".to_owned(), |v| format!(
                        "session batch {},{},{}{}",
                        v.lanes,
                        v.max_ctx,
                        v.chunk,
                        if recording {
                            ", its launches recorded"
                        } else {
                            ""
                        }
                    ))
            ),
            model: set.model,
            batch,
            load,
            history,
            callers: set.callers,
            secrets: set.secrets,
            spread: set.spread,
            plan,
            again: set.again,
            alone: set.alone,
            max_completion_tokens: ceiling,
            load_within: Duration::from_secs(900),
            waves_within: Duration::from_secs(3600),
            production_tick: true,
        });
    }

    /// Callers who leave free their lane and pages, on x0ne Core's session
    /// engine through the Engine. `X0NE_A1_CANCELS` (10 000) requests of the model of
    /// `X0NE_BENCH_MODEL`, 32 callers at a time over 32 lanes of 1024 positions and **16 pages**
    /// (about four requests at once: the line holds the rest), chunks of 512, each of a drawn
    /// prompt (1 to 400 words), budget (1 to 48) and route (a third sampled on the host), and
    /// **every caller leaving** at a drawn read of `alive` before its last token (in the line,
    /// in its prompt or mid-answer): every request ends cancelled, counted; with
    /// `X0NE_A1_CHECK_RELEASES` set, after every step that releases a lane x0ne Core reads back
    /// that no page of K/V outside the open lanes holds a byte, every release of every request
    /// opened checked (the pages of K/V alone while another lane is open: its other buffers
    /// then hold that lane's data); when a release leaves no lane open, and after the last
    /// one, every lane and page is free and x0ne Core reads back no client byte in its arena
    /// nor in its page-locked buffers. Not read here: the answer's text and tokens that wait
    /// in host memory for a reader after its lane is released (zeroed when dropped). A failure is a cancel that keeps
    /// its lane or pages, a request answered, or a client's byte left behind.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU: X0NE_BENCH_MODEL, X0NE_A1_CANCELS, X0NE_A1_CHECK_RELEASES"]
    fn session_cancels_free_every_lane_and_page() {
        use crate::backend::{BatchKey, Sampling};
        use std::sync::atomic::{AtomicUsize, Ordering};
        let total: usize = std::env::var("X0NE_A1_CANCELS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(10_000);
        let shape = crate::session_batch::SessionShape {
            lanes: 32,
            max_ctx: 1024,
            pages: 16,
            chunk: 512,
        };
        let model = session_model(shape);
        let pages = model.inspect().expect("the thread").pages;
        let words = [
            "river", "bridge", "garden", "window", "market", "island", "forest", "summer",
        ];
        let next = AtomicUsize::new(0);
        let left = AtomicUsize::new(0);
        let t = Instant::now();
        std::thread::scope(|scope| {
            for w in 0..32u64 {
                let (model, next, left) = (&model, &next, &left);
                scope.spawn(move || {
                    let mut rng = crate::prop_kit_tests::Rng::new(0xA1_1660_C000 + w);
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= total {
                            break;
                        }
                        let len = rng.between(1, 400);
                        let prompt: Vec<&str> = (0..len).map(|_| *rng.pick(&words)).collect();
                        let max = rng.between(1, 48);
                        let mut params = GenerationParams::greedy(max);
                        if rng.chance(1, 3) {
                            params.sampling = Some(Sampling {
                                temperature: 0.9,
                                top_p: 0.9,
                                seed: rng.next(),
                            });
                        }
                        // Before its last token: `alive` is read once before each token,
                        // and every 20 ms while it waits for its first.
                        let mut sink = LeavesAfter {
                            after: rng.below(max),
                            reads: std::cell::Cell::new(0),
                        };
                        let got = model.generate_turn_as(
                            BatchKey::Client([3u8; 32]),
                            &Prompt::text(&prompt.join(" ")),
                            &params,
                            None,
                            &mut sink,
                        );
                        match got {
                            Ok(c) => {
                                panic!("request {i} answered ({} tokens)", c.completion_tokens)
                            }
                            Err(e) => {
                                assert!(
                                    e.downcast_ref::<crate::backend::Cancelled>().is_some(),
                                    "request {i}: {e:#}"
                                );
                                left.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        });
        let cancelled = left.load(Ordering::Relaxed);
        let i = model.inspect().unwrap();
        println!(
            "MEASURE session-cancels {total} requests in {:.1} s: {cancelled} cancelled; pages \
             {pages:?}; {} opened, {} releases checked on the device, {} of them with no lane \
             open after, the whole engine read back; {} joins, {} steps",
            t.elapsed().as_secs_f64(),
            i.release_checks.1,
            i.release_checks.0,
            i.whole_checks,
            i.joins,
            i.steps,
        );
        assert_eq!(cancelled, total, "requests cancelled");
        if std::env::var_os("X0NE_A1_CHECK_RELEASES").is_some() {
            assert_eq!(
                i.release_checks.0, i.release_checks.1,
                "a release checked per open"
            );
            assert!(
                i.whole_checks >= 1,
                "no release left the engine empty and read back whole"
            );
        }
        session_empty(
            &model,
            &format!("after {total} requests, {cancelled} cancelled"),
        );
        println!(
            "MEASURE session-cancels after: {:?}",
            model.inspect().unwrap()
        );
    }

    /// Sixteen distinct prompts, about 10 to 1500 tokens.
    #[cfg(feature = "cuda")]
    fn g1_prompts() -> Vec<String> {
        let words = [
            "river", "bridge", "garden", "window", "market", "island", "forest", "summer",
            "winter", "music", "street", "light", "voice", "paper", "table", "color",
        ];
        (0..16)
            .map(|i| {
                let n = [
                    4, 9, 17, 33, 60, 95, 140, 210, 290, 380, 480, 600, 730, 870, 1020, 1200,
                ][i];
                let body: Vec<&str> = (0..n)
                    .map(|j| words[(i * 7 + j * 3 + j / 5) % 16])
                    .collect();
                format!(
                    "{} Write the next {} words of this list.",
                    body.join(" "),
                    i + 3
                )
            })
            .collect()
    }

    /// SECURITY, gate G1 of the batch of one client, on
    /// Qwen3-8B through the Engine (`CoreBatchModel` over Core's blind
    /// batch, 16 slots of 2048): each prompt's greedy answer alone (B=1),
    /// then in groups of 2, 8 and 16 sent at once, in two drawn orders,
    /// the first of each group leaving after five reads: every other answer
    /// is its B=1 answer, text and token count, bit for bit. Then, Core's
    /// batch driven directly in host mode on the frozen reference `short`
    /// (teacher-forced, a row per position): its 84 rows alone and beside
    /// 15 decoding neighbours are the same bytes, and they hold the KL and
    /// top-1 gates of `model.qwen3_8b` (refs/thresholds.json) against the
    /// f32 reference. A failure is an answer that follows its neighbours,
    /// their order or a cancellation, or a batch that computes off the
    /// reference.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU: X0NE_BENCH_MODEL (Qwen3-8B), X0NE_B1_REFS_8B, X0NE_B1_REFS_8B_BIG"]
    fn g1_batch_answers_are_their_alone_answers_8b() {
        use crate::backend::BatchKey;
        let d = model_of(&from_env()).0;
        let weights = crate::shards::map_dir(&d).unwrap();
        let files = weights.as_files();
        let key = crate::keys::test_released_key(vec![7u8; 32]);
        let client = BatchKey::Client([9u8; 32]);
        let max = 32;
        let prompts = g1_prompts();
        {
            let shape = crate::core_batch::BatchShape {
                slots: 16,
                class: 2048,
                chunk: 512,
                cadence: 4,
                host_rows: 16,
            };
            let backend = crate::core_backend::open_engine(
                g1_artifacts(&d),
                "cuda",
                crate::core_backend::CoreEngine::Batch {
                    shape,
                    windows: crate::core_batch::Windows::same(std::time::Duration::from_millis(2)),
                },
            )
            .unwrap();
            let model = backend.load_files(&files, &key).unwrap();
            let ask = |p: &str| {
                model
                    .generate_turn_as(
                        client,
                        &Prompt::text(p),
                        &GenerationParams::greedy(max),
                        None,
                        &mut NoSink,
                    )
                    .unwrap()
            };
            let alone: Vec<(String, u32)> = prompts
                .iter()
                .map(|p| {
                    let c = ask(p);
                    (c.text.clone(), c.completion_tokens)
                })
                .collect();
            let mut rng = crate::prop_kit_tests::Rng::new(0x61_1578);
            let mut checked = 0;
            for b in [2usize, 8, 16] {
                for order in 0..2 {
                    let mut idx: Vec<usize> = (0..16).collect();
                    for i in (1..idx.len()).rev() {
                        idx.swap(i, rng.below(i + 1));
                    }
                    let group: Vec<usize> = idx.into_iter().take(b).collect();
                    let got: Vec<(usize, anyhow::Result<crate::backend::Completion>)> =
                        std::thread::scope(|scope| {
                            let runs: Vec<_> = group
                                .iter()
                                .enumerate()
                                .map(|(n, &i)| {
                                    let (model, p) = (&model, prompts[i].as_str());
                                    scope.spawn(move || {
                                        std::thread::sleep(std::time::Duration::from_millis(
                                            3 * n as u64,
                                        ));
                                        let params = GenerationParams::greedy(max);
                                        let r = if n == 0 {
                                            let mut sink = LeavesAfter {
                                                after: 5,
                                                reads: std::cell::Cell::new(0),
                                            };
                                            model.generate_turn_as(
                                                client,
                                                &Prompt::text(p),
                                                &params,
                                                None,
                                                &mut sink,
                                            )
                                        } else {
                                            model.generate_turn_as(
                                                client,
                                                &Prompt::text(p),
                                                &params,
                                                None,
                                                &mut NoSink,
                                            )
                                        };
                                        (i, r)
                                    })
                                })
                                .collect();
                            runs.into_iter().map(|r| r.join().unwrap()).collect()
                        });
                    for (n, (i, r)) in got.into_iter().enumerate() {
                        if n == 0 {
                            continue;
                        }
                        let c =
                            r.unwrap_or_else(|e| panic!("B={b} order {order}: prompt {i}: {e:#}"));
                        let same = (c.text.clone(), c.completion_tokens) == alone[i];
                        let n = c.completion_tokens;
                        println!("MEASURE g1 B={b} order {order} request {i}: {n} tokens, identical {same}");
                        assert!(
                            same,
                            "B={b} order {order}: prompt {i} differs from its answer alone"
                        );
                        checked += 1;
                    }
                }
            }
            println!("MEASURE g1 answers compared {checked}, all identical");
        }
        // Core's batch in host mode, teacher-forced on the frozen reference.
        let refs = x0ne_core_runtime::refs::RefSet::open(
            &b1_dir("X0NE_B1_REFS_8B"),
            &b1_dir("X0NE_B1_REFS_8B_BIG"),
        )
        .unwrap();
        let short = refs
            .sequences()
            .unwrap()
            .into_iter()
            .find(|q| q.name == "short")
            .expect("the reference short");
        let want = short.full_logits().unwrap();
        assert_eq!(
            short.full_positions,
            (0..short.ids.len()).collect::<Vec<_>>()
        );
        let thresholds: serde_json::Value = serde_json::from_slice(
            &std::fs::read(b1_dir("X0NE_B1_REFS_8B").join("../thresholds.json")).unwrap(),
        )
        .unwrap();
        let gate = |k: &str| {
            thresholds["model"]["qwen3_8b"][k]["value"]
                .as_f64()
                .unwrap()
        };
        // The config as every load of Core reads it (`linked::Opened::of`);
        // the weights were checked by the load above.
        let config = crate::core_backend::core_config(&g1_artifacts(&d).config_json).unwrap();
        let (cfg, _) = x0ne_core_runtime::config::read_any(&config).unwrap();
        let source =
            x0ne_core_runtime::st::SliceSource::new(files.index_json, &files.files).unwrap();
        let shape = x0ne_core_runtime::batch::BatchShape {
            slots: 16,
            class: 1024,
            chunk: 512,
            cadence: 4,
            host_rows: 16,
        };
        let mut engine = x0ne_core_runtime::batch::BatchEngine::build(
            cfg,
            None,
            &source,
            x0ne_core_runtime::engine::EngineOptions {
                max_ctx: shape.class,
            },
            shape,
        )
        .unwrap();
        let rows_alone = teacher_forced(&mut engine, &short.ids, 0);
        let rows_beside = teacher_forced(&mut engine, &short.ids, 15);
        assert_eq!(rows_alone.len(), want.len());
        let bits = |r: &[f32]| r.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let same = rows_alone
            .iter()
            .zip(&rows_beside)
            .all(|(a, b)| bits(a) == bits(b));
        println!("MEASURE g1 host rows beside 15 neighbours identical to alone: {same}");
        assert!(same, "a row of the reference follows its neighbours");
        let (mut kls, mut top1) = (Vec::new(), 0usize);
        for (got, r) in rows_alone.iter().zip(&want) {
            let lse = |v: &[f32]| {
                let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
            };
            let (lg, lr) = (lse(got), lse(r));
            let kl: f64 = r
                .iter()
                .zip(got)
                .map(|(&x, &y)| {
                    let lp = x as f64 - lr;
                    lp.exp() * (lp - (y as f64 - lg))
                })
                .sum();
            kls.push(kl.max(0.0));
            let am = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
            top1 += usize::from(am(got) == am(r));
        }
        let mean = kls.iter().sum::<f64>() / kls.len() as f64;
        let mut sorted = kls.clone();
        sorted.sort_by(f64::total_cmp);
        let p99 = sorted[(0.99 * sorted.len() as f64).ceil() as usize - 1];
        let agree = top1 as f64 / kls.len() as f64;
        println!(
            "MEASURE g1 short vs f32 reference: kl_mean {mean:.3e} (max {:.3e}), kl_p99 {p99:.3e} (max {:.3e}), top1 {agree:.4} (min {:.4})",
            gate("kl_mean_max"),
            gate("kl_p99_max"),
            gate("top1_agreement_min")
        );
        assert!(mean <= gate("kl_mean_max"), "kl_mean {mean}");
        assert!(p99 <= gate("kl_p99_max"), "kl_p99 {p99}");
        assert!(agree >= gate("top1_agreement_min"), "top1 {agree}");
    }

    /// `ids` teacher-forced through slot 0 of `engine` in host mode, its
    /// first token as a one-row chunk, then one host token a step; with
    /// `neighbours` other slots decoding prompts of their own on the device
    /// from the start. The row of every position of `ids`, then every slot
    /// released and filled again.
    #[cfg(feature = "cuda")]
    fn teacher_forced(
        engine: &mut x0ne_core_runtime::batch::BatchEngine,
        ids: &[u32],
        neighbours: usize,
    ) -> Vec<Vec<f32>> {
        use x0ne_core_runtime::batch::{ChunkIn, Mode, SlotOp, StepIn, StepKind};
        let s = engine.shape();
        let vocab = 151_936;
        let mut rng = crate::prop_kit_tests::Rng::new(0x7EAC_4E12);
        let others: Vec<Vec<u32>> = (0..neighbours)
            .map(|_| {
                (0..rng.between(20, 300))
                    .map(|_| rng.below(150_000) as u32)
                    .collect()
            })
            .collect();
        // Slot 0 first, then each neighbour, one chunk a prefill step.
        let mut pending: std::collections::VecDeque<usize> = (0..=neighbours).collect();
        let mut live = vec![false; s.slots];
        let (mut fed, mut rows) = (1usize, Vec::new());
        let mut ops = vec![SlotOp::Idle; s.slots];
        while rows.len() < ids.len() {
            let chunk_slot = (engine.next_kind() == StepKind::Prefill)
                .then(|| pending.front().copied())
                .flatten();
            for slot in 0..s.slots {
                ops[slot] = if !live[slot] {
                    SlotOp::Idle
                } else if slot == 0 {
                    if fed < ids.len() {
                        SlotOp::Next {
                            host_token: Some(ids[fed]),
                        }
                    } else {
                        SlotOp::Hold
                    }
                } else {
                    SlotOp::Next { host_token: None }
                };
            }
            let tokens: Vec<u32> = match chunk_slot {
                Some(0) => ids[..1].to_vec(),
                Some(n) => others[n - 1].clone(),
                None => Vec::new(),
            };
            let chunk = chunk_slot.map(|slot| ChunkIn {
                slot,
                offset: 0,
                tokens: &tokens,
                last: true,
                mode: if slot == 0 { Mode::Host } else { Mode::Device },
            });
            let feeding = live[0] && fed < ids.len();
            let out = engine.step(&StepIn { ops: &ops, chunk }).unwrap();
            if chunk_slot == Some(0) || feeding {
                rows.push(out.rows[..vocab].to_vec());
            }
            if feeding {
                fed += 1;
            }
            if let Some(slot) = chunk_slot {
                live[slot] = true;
                pending.pop_front();
            }
        }
        for slot in 0..s.slots {
            ops[slot] = if live[slot] {
                SlotOp::Release
            } else {
                SlotOp::Idle
            };
        }
        engine
            .step(&StepIn {
                ops: &ops,
                chunk: None,
            })
            .unwrap();
        ops.fill(SlotOp::Idle);
        while (0..s.slots).any(|slot| !engine.slot_free(slot)) {
            engine
                .step(&StepIn {
                    ops: &ops,
                    chunk: None,
                })
                .unwrap();
        }
        rows
    }

    /// The cloud TD's router over `model`, as `main.rs` builds its serving: the cloud admission
    /// (over the batch's lanes with X0NE_BENCH_BATCH), the production tick, the stream head a
    /// tick after the request, the one pinned client as every `/v1` request's batch key. Its
    /// `Serving` too, to read its admission.
    fn td_app(model: Arc<dyn LoadedModel>, s: &Settings) -> (axum::Router, Arc<Serving>) {
        let serving = Arc::new(Serving {
            admission: Admission::cloud_lanes(lanes(s)),
            tick: Tick::PRODUCTION,
            stream_head: crate::server::StreamHead::AtFirstTick,
            batch_client: Some([0xC1; 32]),
            ..Serving::default()
        });
        let lease = match lanes(s) {
            Some(n) => live_lease().ticking(Tick::PRODUCTION).with_lanes(n),
            None => live_lease().ticking(Tick::PRODUCTION),
        };
        let app = crate::server::app(
            ServerState {
                raw_evidence: RawEvidence::default(),
                proof: proof(),
                identity: SessionIdentity::generate([7u8; 32], [9u8; 32]),
                model: Box::new(Shared(model)),
                max_completion_tokens: CEILING,
                lease,
                salt_source: Box::new(|| [3u8; 32]),
                challenge_source: challenge_fixture(),
            },
            serving.clone(),
        );
        (app, serving)
    }

    /// The soak of the batch of one client. `X0NE_B1_SOAK_C` (16) callers of the
    /// one pinned client, each sending again as soon as its answer ends (the bench's 3600-token
    /// prompt of `X0NE_B1_PLAN`'s last wave, 256 tokens, stream), against the cloud TD's router
    /// over the batch of X0NE_BENCH_BATCH, for `X0NE_B1_SOAK_SECS` (600) seconds, the relay's
    /// turns as many as the lanes. Per 60 s window: answers, tokens, errors, the process's
    /// resident memory, the device's. Then, nothing in flight: every admission place given back,
    /// and a last wave of as many requests as lanes all served, its first chunks as quick as the
    /// first wave's. One line `b1-soak: <JSON>`. A failure is a slot, a place or a turn kept by
    /// an answer that ended (the batch shrinking under load), memory growing with the answers,
    /// or an error.
    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    #[ignore = "GPU: X0NE_BENCH_MODEL, X0NE_BENCH_BATCH, X0NE_B1_PLAN"]
    async fn b1_soak() {
        let s = from_env();
        let slots = lanes(&s).expect("X0NE_BENCH_BATCH: the soak is of a batch");
        let callers: usize = std::env::var("X0NE_B1_SOAK_C")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let secs: u64 = std::env::var("X0NE_B1_SOAK_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(600);
        let plan: Value = serde_json::from_slice(
            &std::fs::read(std::env::var("X0NE_B1_PLAN").expect("X0NE_B1_PLAN")).unwrap(),
        )
        .unwrap();
        let mut body = plan["waves"].as_array().unwrap().last().unwrap()["bodies"][0].clone();
        body.as_object_mut().unwrap().remove("model");
        let Some(Loaded { model, load_s, .. }) = loaded(&s, "b1-soak") else {
            return;
        };
        let vram = vram_reader();
        let (app, serving) = td_app(model, &s);
        let turn = Arc::new(tokio::sync::Semaphore::new(slots));
        // As the relay asks (local_api.rs `in_turn`): in its turn, a busy answer of the TD sent
        // again every TD_BUSY_RETRY_EVERY within TD_BUSY_WAIT_AT_MOST. The busy resends counted.
        let ask = |app: axum::Router, turn: Arc<tokio::sync::Semaphore>, body: Value| async move {
            let sent = Instant::now();
            let until = sent + crate::local_api::TD_BUSY_WAIT_AT_MOST;
            let permit = turn.acquire_owned().await.unwrap();
            let mut resends = 0u64;
            let r = loop {
                let r = ask_as_bench(&app, &body, sent).await;
                let busy = r.status == 503 && r.code.as_deref() == Some("busy");
                if busy && Instant::now() + crate::local_api::TD_BUSY_RETRY_EVERY < until {
                    resends += 1;
                    tokio::time::sleep(crate::local_api::TD_BUSY_RETRY_EVERY).await;
                    continue;
                }
                break r;
            };
            drop(permit);
            (r, resends)
        };
        let wave = |n: usize| {
            let (app, turn, body) = (app.clone(), turn.clone(), body.clone());
            async move {
                let tasks: Vec<_> = (0..n)
                    .map(|_| tokio::spawn(ask(app.clone(), turn.clone(), body.clone())))
                    .collect();
                let mut firsts = Vec::new();
                for t in tasks {
                    let (r, _) = t.await.unwrap();
                    assert!(
                        r.status == 200 && r.code.is_none(),
                        "{:?} {:?}",
                        r.status,
                        r.code
                    );
                    firsts.push(r.first_chunk_s.unwrap());
                }
                firsts.sort_by(f64::total_cmp);
                firsts[firsts.len() / 2]
            }
        };
        let first_wave = wave(slots).await;
        let t0 = Instant::now();
        let windows = secs.div_ceil(60) as usize;
        let tally = Arc::new(std::sync::Mutex::new(vec![
            (0u64, 0u64, 0u64, 0u64);
            windows
        ]));
        let codes = Arc::new(std::sync::Mutex::new(std::collections::BTreeMap::<
            String,
            u64,
        >::new()));
        let tasks: Vec<_> = (0..callers)
            .map(|_| {
                let (app, turn, body, tally, codes) = (
                    app.clone(),
                    turn.clone(),
                    body.clone(),
                    tally.clone(),
                    codes.clone(),
                );
                tokio::spawn(async move {
                    while t0.elapsed() < Duration::from_secs(secs) {
                        let (r, resends) = ask(app.clone(), turn.clone(), body.clone()).await;
                        let w = ((t0.elapsed().as_secs() / 60) as usize).min(windows - 1);
                        let mut t = tally.lock().unwrap();
                        t[w].0 += 1;
                        t[w].1 += r.completion_tokens.unwrap_or(0);
                        t[w].3 += resends;
                        if r.status != 200 || r.code.is_some() {
                            t[w].2 += 1;
                            let code = format!("{} {}", r.status, r.code.as_deref().unwrap_or("-"));
                            *codes.lock().unwrap().entry(code).or_default() += 1;
                        }
                    }
                })
            })
            .collect();
        let mut samples = Vec::new();
        for w in 0..windows {
            tokio::time::sleep_until(tokio::time::Instant::from_std(
                (t0 + Duration::from_secs(60 * (w as u64 + 1))).min(t0 + Duration::from_secs(secs)),
            ))
            .await;
            samples.push(json!({"window": w, "rss_kib": crate::bench_load_tests::rss_kib(), "vram_mib": vram()}));
        }
        for t in tasks {
            t.await.unwrap();
        }
        let in_flight = serving.admission.in_flight();
        let last_wave = wave(slots).await;
        let tally = tally.lock().unwrap().clone();
        let errors: u64 = tally.iter().map(|w| w.2).sum();
        let rss: Vec<u64> = samples
            .iter()
            .filter_map(|x| x["rss_kib"].as_u64())
            .collect();
        let vrams: Vec<u64> = samples
            .iter()
            .filter_map(|x| x["vram_mib"].as_u64())
            .collect();
        let line = json!({
            "load_s": load_s, "callers": callers, "seconds": secs, "slots": slots,
            "windows": tally.iter().zip(&samples).map(|(t, x)| json!({
                "answers": t.0, "tokens": t.1, "errors": t.2, "busy_resends": t.3,
                "tok_s": t.1 as f64 / 60.0, "rss_kib": x["rss_kib"], "vram_mib": x["vram_mib"],
            })).collect::<Vec<_>>(),
            "in_flight_after": in_flight, "first_wave_first_chunk_med_s": first_wave,
            "last_wave_first_chunk_med_s": last_wave, "errors": errors,
            "error_codes": codes.lock().unwrap().clone(),
        });
        println!("b1-soak: {line}");
        assert_eq!(errors, 0, "errors in the soak");
        assert_eq!(in_flight, 0, "admission places kept after the soak");
        assert!(
            last_wave <= first_wave * 1.5 + 0.5,
            "the last wave waits longer: {last_wave} s against {first_wave} s"
        );
        if let (Some(a), Some(b)) = (rss.first(), rss.last()) {
            assert!(
                *b <= a + a / 10 + 65_536,
                "resident memory grew: {a} to {b} KiB"
            );
        }
        if let (Some(a), Some(b)) = (vrams.first(), vrams.last()) {
            assert!(b.abs_diff(*a) <= 64, "device memory moved: {a} to {b} MiB");
        }
    }

    /// One request of [`b1_waves`] as bench-engine.py's `ask` reads it: times from its
    /// wave's send, in seconds.
    #[derive(Default)]
    struct Asked {
        status: u16,
        code: Option<String>,
        message: Option<String>,
        headers_s: Option<f64>,
        first_chunk_s: Option<f64>,
        last_chunk_s: Option<f64>,
        end_s: Option<f64>,
        chunks: u64,
        prompt_tokens: Option<u64>,
        completion_tokens: Option<u64>,
        finish: Option<String>,
        /// The keys of the `x0ne` block of the chunk that carries `finish_reason`.
        x0ne_keys: Vec<String>,
        /// SHA-256 of the answer's text, its content and reasoning_content deltas in order:
        /// the reference a batched run's greedy answer must equal.
        text_sha256: Option<String>,
    }

    /// bench-engine.py's `ask`, in Rust, over a fresh in-memory connection to `app` served by the
    /// TD's own HTTP/1.1 connection code (`server::serve_connection`), one connection a request as
    /// the bench opens them. No socket: the GPU microVM's program runs without a network. A chunk
    /// counts when its delta has `content` or `reasoning_content`; `[DONE]` ends the stream; an
    /// error event or a cut is a code.
    async fn ask_as_bench(app: &axum::Router, b: &Value, sent: Instant) -> Asked {
        use hyper::body::Body as _;
        let mut r = Asked::default();
        let (client_io, server_io) = tokio::io::duplex(1 << 20);
        // Kept until the answer is read: the connection shuts down once nothing holds it.
        let (stopping, _keep) = tokio::sync::watch::channel(());
        let (_open_tx, open) = tokio::sync::watch::channel(());
        tokio::spawn(crate::server::serve_connection(
            server_io,
            app.clone(),
            crate::server::HEAD_TIMEOUT,
            stopping,
            open,
        ));
        let (mut send, conn) =
            match hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(client_io))
                .await
            {
                Ok(pair) => pair,
                Err(e) => {
                    r.code = Some(format!("no connection: {e}"));
                    return r;
                }
            };
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("host", "127.0.0.1")
            .header("content-type", "application/json")
            .header("accept", "text/event-stream")
            .body(axum::body::Body::from(b.to_string()))
            .expect("a request");
        let resp = match send.send_request(req).await {
            Ok(resp) => resp,
            Err(e) => {
                r.code = Some(format!("no answer: {e}"));
                return r;
            }
        };
        r.headers_s = Some(sent.elapsed().as_secs_f64());
        r.status = resp.status().as_u16();
        let mut body = resp.into_body();
        if r.status != 200 {
            let mut raw = Vec::new();
            while let Some(Ok(f)) =
                std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx)).await
            {
                if let Ok(d) = f.into_data() {
                    raw.extend_from_slice(&d);
                }
            }
            let v: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
            r.code = Some(v["error"]["code"].as_str().unwrap_or("-").to_owned());
            r.message = v["error"]["message"].as_str().map(str::to_owned);
            return r;
        }
        let mut reader = crate::sse::SseReader::new();
        let mut events = Vec::new();
        let mut done = false;
        let mut text = {
            use sha2::Digest as _;
            sha2::Sha256::new()
        };
        loop {
            let frame =
                std::future::poll_fn(|cx| std::pin::Pin::new(&mut body).poll_frame(cx)).await;
            match frame.map(|f| f.map(|f| f.into_data().unwrap_or_default())) {
                Some(Ok(bytes)) => {
                    if reader.push(&bytes, &mut events).is_err() {
                        r.code = Some("not SSE".into());
                        return r;
                    }
                    let at = sent.elapsed().as_secs_f64();
                    for event in events.drain(..) {
                        match event {
                            crate::sse::Data::Done => {
                                done = true;
                                r.end_s = Some(at);
                            }
                            crate::sse::Data::Json(v) => {
                                if v.get("error").is_some() {
                                    r.code = Some("stream_error".into());
                                    return r;
                                }
                                for c in v["choices"].as_array().into_iter().flatten() {
                                    let d = &c["delta"];
                                    let mut seen = false;
                                    for k in ["reasoning_content", "content"] {
                                        if let Some(t) = d[k].as_str().filter(|t| !t.is_empty()) {
                                            use sha2::Digest as _;
                                            text.update(k.as_bytes());
                                            text.update(t.as_bytes());
                                            seen = true;
                                        }
                                    }
                                    if seen {
                                        r.chunks += 1;
                                        r.first_chunk_s.get_or_insert(at);
                                        r.last_chunk_s = Some(at);
                                    }
                                    if let Some(f) = c["finish_reason"].as_str() {
                                        r.finish = Some(f.to_owned());
                                        r.x0ne_keys = v["x0ne"]
                                            .as_object()
                                            .map(|o| o.keys().cloned().collect())
                                            .unwrap_or_default();
                                    }
                                }
                                if let Some(p) = v["usage"]["prompt_tokens"].as_u64() {
                                    r.prompt_tokens = Some(p);
                                }
                                if let Some(c) = v["usage"]["completion_tokens"].as_u64() {
                                    r.completion_tokens = Some(c);
                                }
                            }
                        }
                    }
                }
                None => break,
                Some(Err(e)) => {
                    r.code = Some(format!("stream cut: {e}"));
                    return r;
                }
            }
        }
        if !done {
            r.code = Some("stream_cut".into());
        }
        use sha2::Digest as _;
        r.text_sha256 = Some(text.finalize().iter().map(|b| format!("{b:02x}")).collect());
        r
    }

    /// B1, measurement only: the load of bench-engine.py (the H100 bench tool,
    /// the H100 run of 2026-12-10) replayed on this GPU against the unit tests' server on
    /// x0ne Core, one answer at a time, at the production tick, with the cloud TD's admission
    /// (no queue: a second request is busy at once). In front of it, the relay's turn
    /// (local_api.rs `in_turn`): one request to the server at a time, in the order they came,
    /// each waiting at most `TD_BUSY_WAIT_AT_MOST` from its wave's send, then the relay's busy
    /// 503; a busy answer of the server is sent again every `TD_BUSY_RETRY_EVERY` within that
    /// wait. The bodies are the bench's own (`X0NE_B1_PLAN`, written by bench-engine.py's
    /// `prompt` and `body`), their `model` dropped: this server serves under its digest. One line
    /// per request, `b1-request: <JSON>`. Not in it: TLS, the relay process, the network, the
    /// relay's check of the receipt.
    #[tokio::test(flavor = "multi_thread", worker_threads = 8)]
    #[ignore = "GPU: X0NE_BENCH_MODEL, X0NE_B1_PLAN"]
    async fn b1_waves() {
        let s = from_env();
        let plan_path = std::env::var("X0NE_B1_PLAN").expect("X0NE_B1_PLAN: the plan file");
        let plan: Value = serde_json::from_slice(&std::fs::read(&plan_path).expect("the plan"))
            .expect("the plan's JSON");
        let Some(Loaded {
            model,
            load_s,
            context,
            name,
            ..
        }) = loaded(&s, "b1")
        else {
            return;
        };
        println!(
            "b1-load: {}",
            json!({"model": name, "load_s": load_s, "context_tokens": context})
        );
        // The router of `spawn`'s server, with the cloud TD's admission and stream head (main.rs:
        // a stream's 200 a tick after the request, whatever the model does), served per connection.
        // With X0NE_BENCH_BATCH: the TD of a batch, its lanes in its admission
        // and its lease, every `/v1` request of its one pinned client; the relay's turns as many
        // as its lanes (local_api.rs `td_lanes`).
        let (app, _serving) = td_app(model, &s);
        let turn = Arc::new(tokio::sync::Semaphore::new(lanes(&s).unwrap_or(1)));
        let wait_at_most = crate::local_api::TD_BUSY_WAIT_AT_MOST;
        let every = crate::local_api::TD_BUSY_RETRY_EVERY;
        let t0 = Instant::now();
        for wave in plan["waves"].as_array().expect("waves") {
            let bodies: Vec<Value> = wave["bodies"]
                .as_array()
                .expect("bodies")
                .iter()
                .map(|b| {
                    let mut b = b.clone();
                    b.as_object_mut().expect("a body").remove("model");
                    b
                })
                .collect();
            let sent = Instant::now();
            let until = tokio::time::Instant::now() + wait_at_most;
            let mut tasks = Vec::new();
            for b in bodies {
                let (app, turn) = (app.clone(), turn.clone());
                tasks.push(tokio::spawn(async move {
                    let Ok(Ok(permit)) = tokio::time::timeout_at(until, turn.acquire_owned()).await
                    else {
                        let mut r = Asked {
                            status: 503,
                            code: Some("busy".into()),
                            message: Some(crate::server::BUSY_MESSAGE.into()),
                            ..Asked::default()
                        };
                        r.headers_s = Some(sent.elapsed().as_secs_f64());
                        return (r, 0u32, sent.elapsed().as_secs_f64());
                    };
                    let mut resends = 0u32;
                    let r = loop {
                        let r = ask_as_bench(&app, &b, sent).await;
                        let busy = r.status == 503 && r.code.as_deref() == Some("busy");
                        if busy && tokio::time::Instant::now() + every < until {
                            resends += 1;
                            tokio::time::sleep(every).await;
                            continue;
                        }
                        break r;
                    };
                    drop(permit);
                    (r, resends, sent.elapsed().as_secs_f64())
                }));
            }
            for (i, t) in tasks.into_iter().enumerate() {
                let (r, resends, latency_s) = t.await.expect("a request's task");
                let line = json!({
                    "phase": wave["phase"], "concurrency": wave["concurrency"],
                    "length": wave["length"], "kind": wave["kind"], "wave": wave["wave"],
                    "max_tokens": wave["max_tokens"], "prompt_sha256": wave["prompt_sha256"][i],
                    "sent_s": sent.duration_since(t0).as_secs_f64(), "busy_resends": resends,
                    "status": r.status, "code": r.code, "message": r.message,
                    "latency_s": latency_s, "headers_s": r.headers_s,
                    "first_chunk_s": r.first_chunk_s, "last_chunk_s": r.last_chunk_s,
                    "end_s": r.end_s, "chunks": r.chunks, "prompt_tokens": r.prompt_tokens,
                    "completion_tokens": r.completion_tokens, "finish": r.finish,
                    "x0ne_keys": r.x0ne_keys, "text_sha256": r.text_sha256,
                });
                println!("b1-request: {line}");
            }
            eprintln!(
                "b1: wave {} c={} len={} {} done at {:.1} s",
                wave["wave"],
                wave["concurrency"],
                wave["length"],
                wave["kind"],
                t0.elapsed().as_secs_f64()
            );
        }
    }
}

// ---- the CPU tests.

/// A model that takes `step` a token and hands each to its sink: 7 prompt tokens, its whole
/// budget, `t` per token.
struct Paced {
    step: Duration,
}

impl LoadedModel for Paced {
    fn generate(&self, prompt: &Prompt, max_tokens: usize) -> anyhow::Result<(String, (u32, u32))> {
        let c = self.generate_with(prompt, &GenerationParams::greedy(max_tokens))?;
        Ok((c.text.clone(), (c.prompt_tokens, c.completion_tokens)))
    }
    fn generate_with(
        &self,
        prompt: &Prompt,
        params: &GenerationParams,
    ) -> anyhow::Result<Completion> {
        self.generate_streaming(prompt, params, &mut NoSink)
    }
    fn generate_whole(
        &self,
        prompt: &Prompt,
        params: &GenerationParams,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        self.generate_streaming(prompt, params, sink)
    }
    fn generate_streaming(
        &self,
        _prompt: &Prompt,
        params: &GenerationParams,
        sink: &mut dyn TokenSink,
    ) -> anyhow::Result<Completion> {
        if sink.started().is_break() {
            return Err(Cancelled.into());
        }
        for _ in 0..params.max_tokens {
            if !sink.alive() {
                return Err(Cancelled.into());
            }
            std::thread::sleep(self.step);
            if sink.delta("t").is_break() {
                return Err(Cancelled.into());
            }
        }
        Ok(Completion {
            text: "t".repeat(params.max_tokens),
            prompt_tokens: 7,
            completion_tokens: params.max_tokens as u32,
            stopped: false,
            length: true,
        })
    }
    fn model_digest_hex(&self) -> String {
        "bench".into()
    }
    fn compute_device(&self) -> String {
        "cpu".into()
    }
    fn isolation(&self) -> Isolation {
        Isolation::NONE_OF_IT
    }
}

fn paced(ms: u64) -> Arc<dyn LoadedModel> {
    Arc::new(Paced {
        step: Duration::from_millis(ms),
    })
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| (*x).to_owned()).collect()
}

fn env_of<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |k| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| (*v).to_owned())
    }
}

/// A temporary prompt kit, removed when dropped.
struct Kit(PathBuf);

impl Kit {
    fn new(tag: &str) -> Kit {
        let dir = std::env::temp_dir().join(format!("x0ne-bench-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Kit(dir)
    }
    fn put(&self, file: &str, text: &str) {
        std::fs::write(self.0.join(file), text).unwrap();
    }
}

impl Drop for Kit {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The ids core-bench pins too (`x0ne-core/oracle/examples/core-bench.rs`): a failure means
/// the baseline's drawn lengths are no longer core's, and comparing the two is void.
#[test]
fn the_synthetic_ids_are_core_bench_s() {
    assert_eq!(
        synthetic(6, 151_936),
        [126_819, 135_692, 59_481, 30_850, 145_817, 72_711]
    );
    assert!(synthetic(40_000, 1000).iter().all(|&i| i < 1000));
}

/// The kit's files first; `1k` from `4k`; drawn ids for the sizes a name says; `max` later;
/// anything else, or a file that is not a list of ids of this vocabulary, an error.
#[test]
fn the_ids_of_each_length_are_core_bench_s() {
    let kit = Kit::new("plan");
    kit.put("short.ids.json", "[1, 2, 3]");
    let four: Vec<u32> = (0..2000).collect();
    kit.put("4k.ids.json", &serde_json::to_string(&four).unwrap());
    kit.put("big.ids.json", "[1, 5000]");
    kit.put("text.ids.json", "\"hello\"");
    let p = plan(
        &s(&[
            "short", "1k", "4k", "2k", "300", "max", "weird", "big", "text",
        ]),
        Some(&kit.0),
        4096,
    );
    let got: Vec<(&str, &str, Option<usize>)> = p
        .iter()
        .map(|x| {
            let n = match &x.ids {
                Ids::Ready(v) => Some(v.len()),
                _ => None,
            };
            (x.name.as_str(), x.source.as_str(), n)
        })
        .collect();
    assert_eq!(
        got,
        [
            ("short", "short.ids.json", Some(3)),
            ("1k", "4k.ids.json[..1024]", Some(1024)),
            ("4k", "4k.ids.json", Some(2000)),
            ("2k", "synthetic", Some(2048)),
            ("300", "synthetic", Some(300)),
            ("max", "synthetic", None),
            ("weird", "weird.ids.json", None),
            ("big", "big.ids.json", None),
            ("text", "text.ids.json", None),
        ]
    );
    assert_eq!(p[1].ids, Ids::Ready((0..1024).collect()));
    assert_eq!(p[3].ids, Ids::Ready(synthetic(2048, 4096)));
    assert_eq!(p[5].ids, Ids::Max);
    for (i, want) in [
        (6, "no weird.ids.json in"),
        (7, "5000"),
        (8, "not a JSON list"),
    ] {
        match &p[i].ids {
            Ids::Bad(why) => assert!(why.contains(want), "{why}"),
            other => panic!("{}: {other:?}", p[i].name),
        }
    }
    let q = plan(&s(&["short", "1k", "weird"]), None, 4096);
    assert_eq!(q[0].ids, Ids::Ready(synthetic(20, 4096)));
    assert_eq!(q[1].ids, Ids::Ready(synthetic(1024, 4096)));
    assert!(matches!(&q[2].ids, Ids::Bad(why) if why.contains("no prompt kit")));
}

/// `X0NE_BENCH_SESSION` names x0ne Core's session batch: three or four numbers
/// held to the session engine's bounds, its lanes the server's; never beside
/// `X0NE_BENCH_BATCH`. A failure is a shape Core refuses at build taken here, or two engines.
#[test]
fn the_session_setting_names_a_session_batch() {
    let session = |v: &str| settings(&env_of(&[("X0NE_BENCH_SESSION", v)]));
    let s = session("32,16384,512").unwrap();
    let want = crate::session_batch::SessionShape {
        lanes: 32,
        max_ctx: 16384,
        pages: 0,
        chunk: 512,
    };
    assert_eq!((s.session, lanes(&s)), (Some(want), Some(32)));
    assert_eq!(
        session("8,4096,256,300").unwrap().session.map(|v| v.pages),
        Some(300)
    );
    for bad in [
        "0,4096,512",
        "33,4096,512",
        "8,4000,512",
        "8,4096,96",
        "8,4096",
        "x,1,2",
    ] {
        assert!(session(bad).is_err(), "{bad} taken");
    }
    assert!(settings(&env_of(&[
        ("X0NE_BENCH_SESSION", "8,4096,512"),
        ("X0NE_BENCH_BATCH", "16,1024,128,4,18"),
    ]))
    .is_err());
    assert_eq!(settings(&env_of(&[])).unwrap().session, None);
}

/// SECURITY: gate G1 runs on lanes of 4096 positions unless `X0NE_G1_MAX_CTX` names more,
/// a shape the session engine takes (the served 16384); a smaller batch than the gate's own,
/// or a shape the engine refuses, stops the gate before it loads. A failure is G1 run, and
/// reported green, on a smaller batch than its own.
#[test]
fn gate_g1_runs_at_its_own_shape_or_a_larger_one() {
    assert_eq!(g1_max_ctx(&env_of(&[])), Ok(4096));
    assert_eq!(
        g1_max_ctx(&env_of(&[("X0NE_G1_MAX_CTX", "16384")])),
        Ok(16384)
    );
    assert_eq!(
        g1_max_ctx(&env_of(&[("X0NE_G1_MAX_CTX", "4096")])),
        Ok(4096)
    );
    for bad in ["2048", "0", "4095", "5000", "x", "-1", ""] {
        assert!(
            g1_max_ctx(&env_of(&[("X0NE_G1_MAX_CTX", bad)])).is_err(),
            "{bad:?} taken"
        );
    }
}

/// The served load's settings: sixteen callers by default; over a session batch the secrets
/// must be given, 1 to the callers; without one, none may be; the spread and the cells by
/// their names. A failure is a run that would measure another load than the one asked.
#[test]
fn the_served_load_s_settings_name_its_callers_and_their_secrets() {
    use crate::cloud_e2e_tests::served_load::Spread;
    let off = served(&env_of(&[]), false).unwrap();
    assert_eq!(
        (off.model.as_str(), off.callers, off.secrets, off.spread),
        ("qwen3:8b", 16, 0, Spread::Interleaved)
    );
    assert!(off.again.is_empty() && off.alone.is_empty());
    assert_eq!(
        served(&env_of(&[("X0NE_SERVED_SECRETS", "0")]), false).unwrap(),
        off
    );
    let on = served(
        &env_of(&[
            ("X0NE_SERVED_SECRETS", "2"),
            ("X0NE_SERVED_SPREAD", "blocks"),
            ("X0NE_SERVED_AGAIN", "16x60"),
            ("X0NE_SERVED_ALONE", "16x60, 16x3600"),
            ("X0NE_SERVED_MODEL", "qwen3:14b"),
        ]),
        true,
    )
    .unwrap();
    assert_eq!(
        (on.model.as_str(), on.secrets, on.spread),
        ("qwen3:14b", 2, Spread::Blocks)
    );
    assert_eq!(on.again, [(16, 60)]);
    assert_eq!(on.alone, [(16, 60), (16, 3600)]);
    let sixteen = served(&env_of(&[("X0NE_SERVED_SECRETS", "16")]), true).unwrap();
    assert_eq!(sixteen.secrets, 16);
    // A batch without its secrets named, with none, or with more than callers; secrets
    // without a batch; a spread, a cell or a count that is not one.
    assert!(served(&env_of(&[]), true).is_err());
    assert!(served(&env_of(&[("X0NE_SERVED_SECRETS", "0")]), true).is_err());
    assert!(served(&env_of(&[("X0NE_SERVED_SECRETS", "17")]), true).is_err());
    assert!(served(&env_of(&[("X0NE_SERVED_SECRETS", "1")]), false).is_err());
    for (k, v) in [
        ("X0NE_SERVED_SPREAD", "round"),
        ("X0NE_SERVED_AGAIN", "16-60"),
        ("X0NE_SERVED_ALONE", "16x"),
        ("X0NE_SERVED_CALLERS", "0"),
        ("X0NE_SERVED_CALLERS", "65"),
        ("X0NE_SERVED_CALLERS", "x"),
    ] {
        assert!(
            served(&env_of(&[("X0NE_SERVED_SECRETS", "1"), (k, v)]), true).is_err(),
            "{k}={v} taken"
        );
    }
}

#[test]
fn the_settings_scripts_bench_sh_passes() {
    let d = settings(&env_of(&[])).unwrap();
    assert_eq!(
        (d.reps, d.decode, d.max_queue, d.level_secs, d.load_tokens),
        (5, 256, 8, 30, 256)
    );
    assert_eq!(
        (d.soak_secs, d.soak_clients, d.soak_window_secs),
        (600, 4, 60)
    );
    assert_eq!(d.clients, [1, 2, 4, 8, 16, 32]);
    assert_eq!(d.ticks, s(&["production", "short"]));
    assert_eq!(d.engine_prompts, s(&["short", "4k", "8k", "16k"]));
    assert_eq!(d.lengths, s(&["short", "1k", "4k", "8k", "16k", "max"]));
    assert_eq!(
        (d.model, d.prompts, d.load_prompt),
        (None, None, "short".into())
    );
    assert_eq!(
        d.batch, None,
        "one answer at a time unless a batch is named"
    );
    assert!(!d.step_times, "steps untimed unless asked");
    let timed = settings(&env_of(&[
        ("X0NE_BENCH_BATCH", "16,1024,128,4,18"),
        ("X0NE_BENCH_STEP_TIMES", "1"),
    ]))
    .unwrap();
    assert!(timed.step_times);
    let batch = |v: &str| settings(&env_of(&[("X0NE_BENCH_BATCH", v)])).unwrap().batch;
    let shape = crate::core_batch::BatchShape {
        slots: 16,
        class: 1024,
        chunk: 128,
        cadence: 4,
        host_rows: 16,
    };
    let ms = Duration::from_millis;
    // One window: the same for both kinds of step.
    let one = crate::core_batch::Windows::same(ms(12));
    assert_eq!(batch("16,1024,128,4,12"), Some((shape, one)));
    assert_eq!(batch("16,1024,128,4,12,12"), Some((shape, one)));
    let two = batch("16,1024,128,4,16,32").map(|(_, w)| (w.decode(), w.prefill()));
    assert_eq!(two, Some((ms(16), ms(32))));
    let set = settings(&env_of(&[
        ("X0NE_BENCH_MODEL", "/data/model"),
        ("X0NE_BENCH_CLIENTS", "1,3"),
        ("X0NE_BENCH_TICKS", "short"),
        ("X0NE_BENCH_MAX_QUEUE", "0"),
        ("X0NE_BENCH_SOAK_SECS", "120"),
        ("X0NE_BENCH_SOAK_WINDOW_SECS", "120"),
    ]))
    .unwrap();
    assert_eq!(set.model, Some(PathBuf::from("/data/model")));
    assert_eq!(
        (set.clients, set.ticks, set.max_queue),
        (vec![1, 3], s(&["short"]), 0)
    );
    for bad in [
        ("X0NE_BENCH_DECODE", "1"),
        ("X0NE_BENCH_REPS", "0"),
        ("X0NE_BENCH_LEVEL_SECS", "x"),
        ("X0NE_BENCH_CLIENTS", "1,,2"),
        ("X0NE_BENCH_CLIENTS", "0"),
        ("X0NE_BENCH_TICKS", "fast"),
        ("X0NE_BENCH_SOAK_WINDOW_SECS", "900"),
        ("X0NE_BENCH_LENGTHS", "short,"),
        ("X0NE_BENCH_BATCH", "16,1024,128,4"),
        ("X0NE_BENCH_BATCH", "16,1024,128,4,0"),
        ("X0NE_BENCH_BATCH", "16,1024,128,4,0,32"),
        ("X0NE_BENCH_BATCH", "16,1024,128,4,16,0"),
        ("X0NE_BENCH_BATCH", "16,1024,128,4,16,8"),
        ("X0NE_BENCH_BATCH", "16,1024,128,4,16,24"),
        ("X0NE_BENCH_BATCH", "16,1024,128,4,16,32,48"),
        ("X0NE_BENCH_BATCH", "0,1024,128,4,16,32"),
        ("X0NE_BENCH_BATCH", "0,1024,128,4,12"),
        ("X0NE_BENCH_BATCH", "16,100,128,4,12"),
        ("X0NE_BENCH_BATCH", "16,1024,x,4,12"),
        ("X0NE_BENCH_STEP_TIMES", "1"),
    ] {
        let pairs = [bad];
        assert!(settings(&env_of(&pairs)).is_err(), "{bad:?}");
    }
}

/// One line, after a newline, whatever the strings of the result hold.
#[test]
fn a_result_is_one_line() {
    let v = json!({"schema": 1, "kind": "engine", "reason": "two\nlines"});
    let out = result_line(&v);
    assert!(out.starts_with('\n'));
    let lines: Vec<&str> = out
        .lines()
        .filter(|l| l.contains("x0ne-bench-result: "))
        .collect();
    assert_eq!(lines.len(), 1, "{out}");
    let json = lines[0].strip_prefix("x0ne-bench-result: ").unwrap();
    assert_eq!(serde_json::from_str::<Value>(json).unwrap(), v);
}

#[test]
fn llama_server_s_version_file_type_and_rates() {
    let log = "ggml_cuda_init: found 1 CUDA devices\n\
               build: 6400 (abc1234) with cc (GCC) 12.2.0 for x86_64-linux-gnu\n\
               print_info: file type   = BF16\n";
    assert_eq!(
        llama_facts(log),
        (Some("6400 (abc1234)".into()), Some("BF16".into()))
    );
    let old = "main: build = 3000 (deadbee)\nllm_load_print_meta: model ftype      = BF16\n";
    assert_eq!(
        llama_facts(old),
        (Some("3000 (deadbee)".into()), Some("BF16".into()))
    );
    assert_eq!(llama_facts("nothing here\n"), (None, None));

    let v = json!({"timings": {"prompt_n": 100, "prompt_ms": 50.0, "predicted_n": 256, "predicted_ms": 1000.0}});
    assert_eq!(llama_rates(&v, 100, 256), Ok((0.05, 2000.0, 256.0)));
    let short = llama_rates(&v, 101, 256).unwrap_err();
    assert!(short.contains("100 of the 101"), "{short}");
    let fewer = llama_rates(&v, 100, 128).unwrap_err();
    assert!(fewer.contains("256"), "{fewer}");
    assert!(llama_rates(&json!({}), 100, 256).is_err());
}

/// A stream and a whole answer, a first pass apart and two repetitions, against the unit
/// tests' server; a prompt the kit lacks, or too long for the context, skipped with why.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_engine_case_measures_a_stream_and_a_whole_answer() {
    let kit = Kit::new("engine");
    kit.put(
        "short.chat.json",
        r#"{"messages": [{"role": "user", "content": "hi"}]}"#,
    );
    kit.put("short.ids.json", "[1, 2, 3]");
    let st = Settings {
        reps: 2,
        decode: 6,
        ..settings(&env_of(&[])).unwrap()
    };
    let addr = spawn(paced(2), Tick::SHORT, Admission::new(8), None).await;
    let c = engine_case(addr, &kit.0, "short", "short", &st, Some(4096)).await;
    assert_eq!(
        (
            &c["prompt"],
            &c["tick"],
            &c["tick_ms"],
            &c["ids_tokens"],
            &c["prompt_tokens"]
        ),
        (
            &json!("short"),
            &json!("short"),
            &json!(5.0),
            &json!(3),
            &json!(7)
        ),
        "{c}"
    );
    for key in ["stream", "whole"] {
        assert_eq!(c[key]["errors"], json!([]), "{c}");
        assert_eq!(c[key]["finish"], json!(["length"]), "{c}");
        assert_eq!(
            c[key]["completion_tokens"],
            json!({"min": 6, "max": 6}),
            "{c}"
        );
    }
    assert_eq!(c["stream"]["ttft_s"]["n"], 2, "{c}");
    assert!(
        c["stream"]["first"]["ttft_s"]
            .as_f64()
            .is_some_and(|t| t > 0.0),
        "{c}"
    );
    assert_eq!(c["whole"]["e2e_s"]["n"], 2, "{c}");
    let rate = &c["stream"]["decode_tok_s"];
    assert!(
        rate.is_null() || rate["median"].as_f64().is_some_and(|r| r > 0.0),
        "{c}"
    );

    let none = engine_case(addr, &kit.0, "4k", "short", &st, Some(4096)).await;
    assert_eq!(none["skipped"], "no 4k.chat.json in the kit");
    let long = engine_case(addr, &kit.0, "short", "short", &st, Some(8)).await;
    assert_eq!(long["skipped"], "3 + 6 tokens exceed the context of 8");
}

/// The tests of this module held on the host's clock: `make ci` runs them
/// alone, one at a time, in steps of their own (`test-timing*`,
/// ci/inside.sh); the steps that run tests at once skip them: a host whose
/// CPUs are all taken can fail them with nothing wrong in the code.
mod host_clock {
    use super::*;

    /// One place and no waiting room: the callers beyond it are refused with a Retry-After of 1 s,
    /// counted, never errors, and wait it out within the level.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_full_queue_is_counted_as_refusals_with_their_retry_after() {
        let mut admission = Admission::new(0);
        admission.retry_after_seconds = 1;
        let addr = spawn(paced(5), Tick::SHORT, admission, None).await;
        let b = body(&json!([{"role": "user", "content": "hi"}]), 4, true);
        let (seen, seconds) = run_clients(
            &url(addr),
            &b,
            4,
            Instant::now(),
            Duration::from_millis(300),
        )
        .await;
        let v = level_summary(&seen, 4, seconds);
        assert_eq!(v["errors"], 0, "{v}");
        assert!(v["ok"].as_u64().is_some_and(|n| n >= 1), "{v}");
        assert!(v["rejected"].as_u64().is_some_and(|n| n >= 1), "{v}");
        assert_eq!(v["rejected_without_retry_after"], 0, "{v}");
        assert_eq!(v["retry_after_s"], json!({"min": 1.0, "max": 1.0}), "{v}");
        assert_eq!(
            v["requests"].as_u64(),
            Some(v["ok"].as_u64().unwrap() + v["rejected"].as_u64().unwrap())
        );
    }

    /// A soak of three windows: four samples of memory, one before and one at each window's end.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_soak_samples_memory_at_each_window() {
        let addr = spawn(paced(2), Tick::SHORT, Admission::new(8), None).await;
        let b = body(&json!([{"role": "user", "content": "hi"}]), 4, true);
        let vram: Arc<dyn Fn() -> Option<u64> + Send + Sync> = Arc::new(|| Some(42));
        let (seen, samples, _) = soak(
            &url(addr),
            &b,
            2,
            Duration::from_millis(300),
            Duration::from_millis(100),
            vram,
        )
        .await;
        assert_eq!(samples.len(), 4, "{samples:?}");
        assert!(samples
            .iter()
            .all(|x| x.rss_kib.is_some() && x.vram_used_mib == Some(42)));
        assert!(samples.windows(2).all(|w| w[0].at_s <= w[1].at_s));
        let (windows, summary) = soak_summary(&seen, &samples, 0.3, 0.1);
        assert_eq!(windows.as_array().map(Vec::len), Some(3));
        assert_eq!(summary["errors"], 0, "{summary}");
        assert!(summary["ok"].as_u64().is_some_and(|n| n >= 2), "{summary}");
    }
}
