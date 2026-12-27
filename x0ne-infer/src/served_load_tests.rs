//! Stage 5, measurement: the load `bench_tests::gpu::b1_waves` replays in
//! process, sent through the served sealed path instead. Callers who are
//! x0ne-sdk (each a session of its own: the TD's key document verified, each
//! question sealed as a stream, each receipt checked) reach the relay's
//! local endpoint (`relay::run`), which reaches the TD's own server over
//! mutual TLS. The same waves are sent to a TD whose relay asked for no
//! batch (one answer at a time, one request handed over at a time) and to a
//! TD whose relay asked for the session batch (the scope `sealed_caller`),
//! its callers holding one batch secret, a few, or one each.
//!
//! One line per request, `served-request: <JSON>`, with the times the
//! caller saw, each counted from its wave's send: the answer's head, its
//! first frame, the first frame that opened to text, the last one, the
//! stream's end; and each answer that is not one, with its status, its code,
//! its sentence and whether it came in clear or sealed by the TD. One line
//! per wave, `served-wave: <JSON>`: over a session batch whose step thread
//! records its launches (`crate::step_keys`), how many requests each of its
//! steps held, under how many batch keys, and how often the batch changed
//! hands; and what the TD counted of new connections. Nothing here judges
//! a number.
//!
//! The model is given by the test: an echo and the stand-in engine of the
//! session batch's tests here, which `make ci` runs; x0ne Core on a
//! GPU in `bench_tests::gpu`. A child module of the cloud tests' lab: the
//! fakes and the relay under test are its parent's; the evidence is the
//! lab's.

use super::*;
use crate::cloud_config::SessionBatch;
use crate::step_keys::{self, Op, Record};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// What loads the model the TD serves, as itself.
pub(crate) type Load = Arc<dyn Fn() -> anyhow::Result<Box<dyn LoadedModel>> + Send + Sync>;

/// How the batch secrets are spread over the callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Spread {
    /// Caller `i` holds secret `i mod secrets`: the callers of two secrets
    /// alternate.
    Interleaved,
    /// The first callers hold the first secret, the next ones the second,
    /// and so on, as many callers a secret.
    Blocks,
}

impl Spread {
    /// The secret caller `caller` of `callers` holds, of `secrets`.
    pub(crate) fn secret_of(self, caller: usize, callers: usize, secrets: usize) -> usize {
        match self {
            Self::Interleaved => caller % secrets,
            Self::Blocks => caller * secrets / callers,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Interleaved => "interleaved",
            Self::Blocks => "blocks",
        }
    }

    pub(crate) fn named(name: &str) -> Option<Self> {
        match name {
            "interleaved" => Some(Self::Interleaved),
            "blocks" => Some(Self::Blocks),
            _ => None,
        }
    }
}

/// One run: a boot of the TD behind its relay, the callers' sessions, the
/// waves.
pub(crate) struct Bench {
    /// What the model runs on, for the lines printed.
    pub(crate) on: String,
    /// The catalog model the relay asks for and the TD reports.
    pub(crate) model: String,
    /// The session batch the relay asks for; none: no batch.
    pub(crate) batch: Option<SessionBatch>,
    /// What loads the TD's model: one that answers a request at a time
    /// without a batch, a session batch with one.
    pub(crate) load: Load,
    /// The file the session batch's step thread records each launch to
    /// (`crate::step_keys`), read after every wave: the requests each step
    /// held, and the keys they ran under. None: no step is read (no batch,
    /// or a model that records nothing).
    pub(crate) history: Option<PathBuf>,
    /// Client sessions: request `i` of a wave is sent by caller
    /// `i mod callers`.
    pub(crate) callers: usize,
    /// Batch secrets the callers hold between them; 0 without a batch.
    pub(crate) secrets: usize,
    pub(crate) spread: Spread,
    /// The plan bench-engine.py wrote: `waves`, each with its `bodies`.
    pub(crate) plan: Value,
    /// The waves sent once more after the plan, by (concurrency, length):
    /// the relay's connections to the TD are open by then.
    pub(crate) again: Vec<(u64, u64)>,
    /// The waves, by (concurrency, length), each of whose questions is
    /// first asked alone, before the plan: every later answer to it is
    /// compared with that one.
    pub(crate) alone: Vec<(u64, u64)>,
    /// The ceiling of a completion: the relay writes it in the config, the
    /// TD cuts at it.
    pub(crate) max_completion_tokens: usize,
    /// The most a load takes.
    pub(crate) load_within: Duration,
    /// The most the waves take, the sessions and the questions alone
    /// included.
    pub(crate) waves_within: Duration,
    /// The TD pads at the production tick; else at the tests' short one.
    pub(crate) production_tick: bool,
}

/// What a run measured, for a test to read: the lines it printed.
pub(crate) struct Measured {
    /// One per request, the questions asked alone included.
    pub(crate) requests: Vec<Value>,
    /// One per wave.
    pub(crate) waves: Vec<Value>,
    /// Answers compared with their answer alone, and those that differ.
    pub(crate) compared: (usize, usize),
    /// Launches of the session batch that held requests of two batch
    /// keys: none, ever.
    pub(crate) two_keys: usize,
}

/// 32 bytes of the system's random source: a secret, a nonce, a key.
fn drawn() -> [u8; 32] {
    use std::io::Read as _;
    let mut b = [0u8; 32];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .expect("/dev/urandom");
    b
}

/// What a TD of the catalog model `name` reports.
fn report_of(name: &str) -> ModelReport {
    let catalog = crate::registry::Catalog::embedded();
    let entry = catalog
        .get(name)
        .unwrap_or_else(|e| panic!("the catalog: {name}: {e}"));
    ModelReport {
        name: name.into(),
        digest_hex: entry
            .digest_sha256
            .clone()
            .expect("the catalog pins the served digest"),
        files: catalog_files(entry),
    }
}

/// The relay's next event that is not a progress line, `bound` at most.
async fn outcome_within(relay: &mut Relay, bound: Duration, what: &str) -> Value {
    let end = tokio::time::Instant::now() + bound;
    loop {
        let line = tokio::time::timeout_at(end, relay.events.next_line())
            .await
            .unwrap_or_else(|_| panic!("{what}: no event of the relay in {bound:?}"))
            .expect("readable")
            .expect("the relay closed its output");
        let v: Value = serde_json::from_str(&line).unwrap_or_else(|e| panic!("{line}: {e}"));
        if v["event"] != "progress" {
            return v;
        }
    }
}

/// SHA-256 of `bytes`, in hex.
fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    hex(&sha2::Sha256::digest(bytes))
}

/// One client session of x0ne-sdk: the secret it seals, by its number, and
/// the SDK's client over the key it verified, with an HTTP client of its
/// own to the relay.
struct Caller {
    index: usize,
    /// Which of the run's batch secrets it holds; none without a batch.
    secret: Option<usize>,
    client: x0ne_sdk::e2e::Client,
    http: reqwest::Client,
}

/// What every caller shares: the relay's local endpoint and its bearer, the
/// digest every receipt must name.
struct Desk {
    base: String,
    bearer: String,
    digest: String,
}

/// One request as its caller saw it: times in seconds from its wave's send.
#[derive(Debug, Default, Clone)]
struct Asked {
    caller: usize,
    secret: Option<usize>,
    /// The sealed request's size, as sent.
    sealed_bytes: usize,
    /// The HTTP status the relay answered.
    status: u16,
    /// The status inside the sealed answer, once the SDK opened it.
    td_status: Option<u16>,
    /// What refused or broke it: the error's code, or what went wrong on
    /// the caller's side. None: an answer.
    code: Option<String>,
    message: Option<String>,
    retry_after: Option<String>,
    /// `clear`: the refusal's JSON came unsealed (the relay's, or the TD's
    /// before it opened anything); `sealed`: the TD sealed it to the caller.
    said: Option<&'static str>,
    /// When it was sent, from the start of its wave.
    sent_after_s: f64,
    headers_s: Option<f64>,
    first_frame_s: Option<f64>,
    first_chunk_s: Option<f64>,
    last_chunk_s: Option<f64>,
    end_s: Option<f64>,
    /// Frames that opened to text.
    chunks: u64,
    /// The chunks of the sealed stream, the last included.
    stream_chunks: Option<u64>,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    finish: Option<String>,
    /// The SDK checked the answer's receipt against the catalog's digest.
    verified: bool,
    /// SHA-256 of the answer's text, as the SDK opened it.
    text_sha256: Option<String>,
}

impl Asked {
    /// An answer: a 200 whose receipt the SDK checked.
    fn answered(&self) -> bool {
        self.status == 200 && self.td_status == Some(200) && self.code.is_none() && self.verified
    }

    /// What tells one answer from another: its text, its tokens, its end.
    fn answer(&self) -> (Option<String>, Option<u64>, Option<String>) {
        (
            self.text_sha256.clone(),
            self.completion_tokens,
            self.finish.clone(),
        )
    }

    fn json(&self) -> Value {
        json!({
            "caller": self.caller, "secret": self.secret, "sealed_bytes": self.sealed_bytes,
            "status": self.status, "td_status": self.td_status, "code": self.code,
            "message": self.message, "retry_after": self.retry_after, "said": self.said,
            "sent_after_s": self.sent_after_s,
            "headers_s": self.headers_s, "first_frame_s": self.first_frame_s,
            "first_chunk_s": self.first_chunk_s, "last_chunk_s": self.last_chunk_s,
            "end_s": self.end_s, "latency_s": self.end_s, "chunks": self.chunks,
            "stream_chunks": self.stream_chunks, "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens, "finish": self.finish,
            "verified": self.verified, "text_sha256": self.text_sha256,
        })
    }
}

/// The code and the sentence of a refusal's JSON: `{"error": {"code",
/// "message"}}`, or `{"error": "<sentence>"}`.
fn refusal(v: &Value) -> (String, Option<String>) {
    let e = &v["error"];
    match e.as_str() {
        Some(sentence) => ("-".into(), Some(sentence.to_owned())),
        None => (
            e["code"].as_str().unwrap_or("-").to_owned(),
            e["message"].as_str().map(str::to_owned),
        ),
    }
}

/// `caller` asks `body` as a sealed stream through the relay, as
/// bench-engine.py's `ask` reads a stream: sealed by its SDK, each frame
/// opened as it comes, the receipt checked at the end. `sent`: its wave's
/// send, the sealing counted with the rest.
async fn ask(desk: &Desk, caller: &Caller, body: &Value, sent: Instant) -> Asked {
    let mut r = Asked {
        caller: caller.index,
        secret: caller.secret,
        ..Asked::default()
    };
    let at = || sent.elapsed().as_secs_f64();
    let sealing =
        caller
            .client
            .seal_chat_stream(&serde_json::to_vec(body).expect("a body"), &drawn(), now());
    let (sealed, mut pending) = match sealing {
        Ok(pair) => pair,
        Err(e) => {
            r.code = Some(format!("not sealed: {e:?}"));
            return r;
        }
    };
    r.sealed_bytes = sealed.len();
    let post = caller
        .http
        .post(format!("{}/v2/e2e/chat", desk.base))
        .bearer_auth(&desk.bearer)
        .header("content-type", x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_REQUEST)
        .body(sealed)
        .send()
        .await;
    let mut resp = match post {
        Ok(resp) => resp,
        Err(e) => {
            r.code = Some(format!("no answer: {e}"));
            return r;
        }
    };
    r.headers_s = Some(at());
    r.status = resp.status().as_u16();
    let header = |name: &str| {
        resp.headers()
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
    };
    r.retry_after = header("retry-after");
    let ctype = header("content-type").unwrap_or_default();
    if r.status != 200 || ctype != x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_RESPONSE {
        let raw = resp.bytes().await.unwrap_or_default();
        r.end_s = Some(at());
        let v: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
        let (code, message) = refusal(&v);
        r.code = Some(if r.status == 200 {
            format!("not a sealed stream: {ctype}")
        } else {
            code
        });
        r.message = message;
        r.said = Some("clear");
        return r;
    }
    loop {
        match resp.chunk().await {
            Ok(Some(frame)) => {
                let now_s = at();
                r.first_frame_s.get_or_insert(now_s);
                match pending.push(&frame) {
                    Ok(deltas) => {
                        if deltas.iter().any(|d| !d.unverified_text().is_empty()) {
                            r.chunks += 1;
                            r.first_chunk_s.get_or_insert(now_s);
                            r.last_chunk_s = Some(now_s);
                        }
                    }
                    Err(e) => {
                        r.code = Some(format!("a frame the SDK refuses: {e:?}"));
                        return r;
                    }
                }
            }
            Ok(None) => {
                r.end_s = Some(at());
                break;
            }
            Err(e) => {
                r.code = Some(format!("stream cut: {e}"));
                return r;
            }
        }
    }
    match pending.finish(&desk.digest, now()) {
        Ok((answer, checked)) => {
            r.td_status = Some(answer.status);
            r.stream_chunks = Some(answer.chunks);
            match (&answer.error, answer.status) {
                (None, 200) => {
                    let usage = answer.usage.unwrap_or(Value::Null);
                    r.prompt_tokens = usage["prompt_tokens"].as_u64();
                    r.completion_tokens = usage["completion_tokens"].as_u64();
                    r.finish = answer.finish_reason;
                    r.verified = checked.is_some();
                    r.text_sha256 = Some(sha256_hex(answer.text.as_bytes()));
                    if !r.verified {
                        r.code = Some("no receipt".into());
                    }
                }
                (error, _) => {
                    let v = json!({ "error": error.clone().unwrap_or(Value::Null) });
                    let (code, message) = refusal(&v);
                    r.code = Some(code);
                    r.message = message;
                    r.said = Some("sealed");
                }
            }
        }
        Err(e) => r.code = Some(format!("an answer the SDK refuses: {e:?}")),
    }
    r
}

/// The TD's key document for `nonce` and its collateral, through the relay.
/// A key document is a quote of the TD's key gate, which gives a few back to
/// back and then one per second: a refusal is waited out, `bound` at most.
async fn key_of(
    desk: &Desk,
    http: &reqwest::Client,
    nonce: &[u8; 32],
    bound: Duration,
) -> (x0ne_sdk::attest::KeyDocument, x0ne_sdk::attest::Collateral) {
    let get = |path: String| async move {
        let end = Instant::now() + bound;
        loop {
            let resp = http
                .get(format!("{}{path}", desk.base))
                .bearer_auth(&desk.bearer)
                .send()
                .await
                .unwrap_or_else(|e| panic!("{path}: the relay does not answer: {e}"));
            let status = resp.status().as_u16();
            let bytes = resp.bytes().await.expect("its body");
            if status == 200 {
                return bytes;
            }
            assert!(
                Instant::now() < end,
                "{path}: still {status} after {bound:?}: {}",
                String::from_utf8_lossy(&bytes)
            );
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    };
    let doc = get(format!("/v2/e2e/key?nonce={}", hex(nonce))).await;
    let col = get("/v2/e2e/collateral".into()).await;
    (
        serde_json::from_slice(&doc).expect("a key document"),
        serde_json::from_slice(&col).expect("its collateral"),
    )
}

/// The waves of `plan` whose (concurrency, length) is in `named`.
fn waves_named<'a>(plan: &'a Value, named: &[(u64, u64)]) -> Vec<&'a Value> {
    plan["waves"]
        .as_array()
        .expect("waves")
        .iter()
        .filter(|w| {
            let cell = (
                w["concurrency"].as_u64().unwrap_or(0),
                w["length"].as_u64().unwrap_or(0),
            );
            named.contains(&cell)
        })
        .collect()
}

/// The cells of `alone` of which no wave's line has an answer compared with
/// its answer alone: every one was refused, and the run says nothing of them.
fn cells_not_compared(alone: &[(u64, u64)], waves: &[Value]) -> Vec<(u64, u64)> {
    let compared = |&(c, l): &(u64, u64)| {
        waves
            .iter()
            .filter(|w| w["concurrency"] == c && w["length"] == l)
            .any(|w| w["compared_with_alone"].as_u64().unwrap_or(0) > 0)
    };
    alone.iter().filter(|c| !compared(c)).copied().collect()
}

/// How long after its wave's start each request is sent: the wave's
/// `after_ms`, one number a body, or none for a wave sent at once. A mixed
/// wave sends its short questions once its documents are being read.
fn delays_of(wave: &Value) -> Vec<Duration> {
    let bodies = wave["bodies"].as_array().expect("bodies").len();
    let Some(after) = wave.get("after_ms") else {
        return vec![Duration::ZERO; bodies];
    };
    let after = after.as_array().expect("after_ms, a list");
    assert_eq!(after.len(), bodies, "after_ms: one number a body");
    let ms = |v: &Value| v.as_u64().expect("after_ms: whole milliseconds");
    after.iter().map(|v| Duration::from_millis(ms(v))).collect()
}

/// The bodies of a wave as they are sealed: bench-engine.py's, their
/// `model` dropped (the TD serves under its digest).
fn bodies_of(wave: &Value) -> Vec<Value> {
    wave["bodies"]
        .as_array()
        .expect("bodies")
        .iter()
        .map(|b| {
            let mut b = b.clone();
            b.as_object_mut().expect("a body").remove("model");
            b
        })
        .collect()
}

/// What the TD counted of new connections so far.
struct Counts {
    handshakes: u64,
    session_quotes: u64,
    session_refused: u64,
}

/// A boot of the TD behind its relay, and what the waves need of it.
struct Up {
    relay: Relay,
    td: Td,
    desk: Arc<Desk>,
    callers: Vec<Arc<Caller>>,
}

impl Up {
    fn counts(&self) -> Counts {
        let stats = &self.td.state.stats;
        Counts {
            handshakes: stats.handshakes.load(SeqCst),
            session_quotes: stats.session_quotes.load(SeqCst),
            session_refused: stats.session_refused.load(SeqCst),
        }
    }
}

/// The launches of one wave, as the session batch's history has them.
#[derive(Debug, Default, PartialEq, Eq)]
struct Steps {
    /// Launches: opens, steps and releases.
    launches: usize,
    /// Launches by how many requests each held at work (a chunk of a
    /// prompt, a row).
    by_requests: BTreeMap<usize, u64>,
    /// The most requests at work in one launch.
    widest: usize,
    /// Batch keys the launches ran under.
    keys: usize,
    /// Times the batch changed hands: a launch under another key than the
    /// launch before it.
    hands: usize,
    /// SECURITY: launches that held requests of two batch keys. None, ever.
    two_keys: usize,
}

/// What `records` say of their launches.
fn steps_of(records: &[Record]) -> Steps {
    let mut steps = Steps {
        launches: records.len(),
        ..Steps::default()
    };
    let mut keys = BTreeSet::new();
    let mut last: Option<&str> = None;
    for r in records {
        let at_work = r
            .lanes
            .iter()
            .filter(|l| matches!(l.op, Op::Decode | Op::Prefill))
            .count();
        *steps.by_requests.entry(at_work).or_default() += 1;
        steps.widest = steps.widest.max(at_work);
        let of: BTreeSet<&str> = r.lanes.iter().map(|l| l.key.as_str()).collect();
        if of.len() > 1 {
            steps.two_keys += 1;
        }
        for key in of {
            if last.is_some_and(|was| was != key) {
                steps.hands += 1;
            }
            last = Some(key);
            keys.insert(key);
        }
    }
    steps.keys = keys.len();
    steps
}

/// The history's records so far, whole lines numbered from 0: read again
/// while a line is being written, `bound` at most.
async fn records_so_far(history: &Path, bound: Duration) -> Vec<Record> {
    let end = Instant::now() + bound;
    loop {
        match step_keys::read(history).and_then(|entries| step_keys::so_far(&entries)) {
            Ok(records) => return records,
            Err(e) => assert!(
                Instant::now() < end,
                "the history {}: not read in {bound:?}: {e}",
                history.display()
            ),
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The requests `bodies`, each sent `after` its own delay, request `i` by
/// caller `i mod callers`; with `only`, by that caller alone. The instants of
/// an answer count from its own send.
async fn send_wave(
    up: &Up,
    bodies: &[Value],
    after: &[Duration],
    only: Option<usize>,
) -> Vec<Asked> {
    let began = Instant::now();
    let tasks: Vec<_> = bodies
        .iter()
        .enumerate()
        .map(|(i, body)| {
            let caller = up.callers[only.unwrap_or(i) % up.callers.len()].clone();
            let (desk, body) = (up.desk.clone(), body.clone());
            let sent = began + after[i];
            tokio::spawn(async move {
                tokio::time::sleep_until(sent.into()).await;
                let mut asked = ask(&desk, &caller, &body, sent).await;
                asked.sent_after_s = sent.duration_since(began).as_secs_f64();
                asked
            })
        })
        .collect();
    let mut got = Vec::with_capacity(tasks.len());
    for t in tasks {
        got.push(t.await.expect("a request's task"));
    }
    got
}

/// The run on the runtime it is given: the boot, the sessions, the
/// questions asked alone, the plan's waves, the waves sent again.
async fn waves(b: &Bench) -> Measured {
    let what = b.on.as_str();
    assert!(
        b.history.is_none() || b.batch.is_some(),
        "{what}: a history of steps without a session batch"
    );
    assert_eq!(
        b.batch.is_some(),
        b.secrets > 0,
        "{what}: batch secrets go with a session batch"
    );
    assert!(
        b.callers > 0 && b.secrets <= b.callers,
        "{what}: {} secrets for {} callers",
        b.secrets,
        b.callers
    );
    let began = Instant::now();
    let lab = Lab::new().await;
    let lab = if b.production_tick {
        lab
    } else {
        lab.short_tick()
    };
    let mut env = lab.env();
    env.load_timeout = b.load_within;
    if b.production_tick {
        // As `bin/proxy.rs`: a load of real weights is asked of every 3 s.
        env.poll_interval = Duration::from_secs(3);
    }
    let mut args = lab.args("cpu+gpu");
    args.model.clone_from(&b.model);
    args.max_completion_tokens = b.max_completion_tokens;
    args.session_batch = b.batch;
    let mut relay = start_relay(args, env);
    let config = relay_config(&mut relay).await;
    assert_eq!(
        config.config.batches_by_secret(),
        b.batch.is_some(),
        "{what}: the relay's config and the batch asked"
    );
    let report = report_of(&b.model);
    let td = start_td(
        &lab,
        config.clone(),
        FakeTd::honest(lab.intel.clone(), lab.nvidia.clone(), now()),
        report.clone(),
        None,
        Box::new(|_, _| {}),
        None,
        TdOpts {
            bare_model: Some(b.load.clone()),
            lanes: b.batch.map(|s| s.lanes as usize),
            // As `main.rs`: the ceiling the relay wrote in the config.
            max_completion_tokens: Some(config.config.max_completion_tokens),
            ..TdOpts::default()
        },
    )
    .await;
    relay
        .send(json!({ "v": 1, "cmd": "connect", "endpoint": td.endpoint, "boot_deadline_unix": now() + 600 }))
        .await;
    let verified = outcome_within(&mut relay, Duration::from_secs(120), what).await;
    assert_eq!(verified["event"], "verified", "{what}: {verified}");
    let serving = outcome_within(&mut relay, b.load_within, what).await;
    assert_eq!(serving["event"], "serving", "{what}: {serving}");
    let boot_s = began.elapsed().as_secs_f64();
    let desk = Arc::new(Desk {
        base: format!("http://{}", serving["listen"].as_str().expect("listen")),
        bearer: std::fs::read_to_string(serving["key_file"].as_str().expect("key_file"))
            .expect("the bearer's file")
            .trim()
            .to_string(),
        digest: report.digest_hex.clone(),
    });

    // The callers' sessions: a key document each, verified by the SDK.
    let policy = gpu_sdk_policy(&lab);
    let secrets: Vec<[u8; 32]> = (0..b.secrets).map(|_| drawn()).collect();
    let sessions = Instant::now();
    let mut callers = Vec::with_capacity(b.callers);
    for index in 0..b.callers {
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
        let nonce = drawn();
        let (doc, col) = key_of(&desk, &http, &nonce, Duration::from_secs(120)).await;
        let key =
            x0ne_sdk::attest::verify_key(&doc, &col, &policy, &nonce, now()).unwrap_or_else(|r| {
                panic!(
                    "{what}: caller {index}: the SDK refuses the TD: {} {}: {}",
                    r.step, r.code, r.reason
                )
            });
        assert_eq!(
            key.batches_by_secret(),
            b.batch.is_some(),
            "{what}: caller {index}: the verified config and the batch asked"
        );
        let (secret, client) = if secrets.is_empty() {
            (None, x0ne_sdk::e2e::Client::new(key))
        } else {
            let of = b.spread.secret_of(index, b.callers, secrets.len());
            let held = x0ne_sdk::e2e::BatchSecret::new(zeroize::Zeroizing::new(secrets[of]))
                .expect("a drawn secret");
            let client = x0ne_sdk::e2e::Client::with_batch_secret(key, held);
            assert!(
                client.seals_a_batch_secret(),
                "{what}: caller {index}: no secret sealed"
            );
            (Some(of), client)
        };
        callers.push(Arc::new(Caller {
            index,
            secret,
            client,
            http,
        }));
    }
    let sessions_s = sessions.elapsed().as_secs_f64();
    let up = Up {
        relay,
        td,
        desk,
        callers,
    };
    println!(
        "served-boot: {}",
        json!({
            "on": b.on, "model": b.model, "batch": b.batch, "callers": b.callers,
            "secrets": b.secrets, "spread": b.spread.name(),
            "secret_of_caller": up.callers.iter().map(|c| c.secret).collect::<Vec<_>>(),
            "max_completion_tokens": b.max_completion_tokens,
            "config_sha256": hex(&config.sha256), "boot_s": boot_s, "sessions_s": sessions_s,
            "production_tick": b.production_tick,
        })
    );

    let mut measured = Measured {
        requests: Vec::new(),
        waves: Vec::new(),
        compared: (0, 0),
        two_keys: 0,
    };
    // Each question's answer alone, by its body's hash.
    let mut alone: BTreeMap<String, (Option<String>, Option<u64>, Option<String>)> =
        BTreeMap::new();
    let key_of_body = |body: &Value| sha256_hex(body.to_string().as_bytes());
    let t0 = Instant::now();
    let say = |measured: &mut Measured, wave: &Value, phase: &str, i: usize, r: &Asked| {
        let mut line = r.json();
        let more = json!({
            "phase": phase, "concurrency": wave["concurrency"], "length": wave["length"],
            "kind": wave["kind"], "wave": wave["wave"], "max_tokens": wave["max_tokens"],
            "index": i, "prompt_sha256": wave["prompt_sha256"][i],
        });
        for (k, v) in more.as_object().expect("an object") {
            line[k] = v.clone();
        }
        println!("served-request: {line}");
        measured.requests.push(line);
    };

    // The questions of the waves named, each alone: by the caller that
    // sends it in its wave, one after the other.
    for wave in waves_named(&b.plan, &b.alone) {
        for (i, body) in bodies_of(wave).iter().enumerate() {
            let one = std::slice::from_ref(body);
            let got = send_wave(&up, one, &[Duration::ZERO], Some(i)).await;
            let r = &got[0];
            assert!(
                r.answered(),
                "{what}: a question asked alone is not answered: {:?}",
                r.json()
            );
            // A body asked alone twice has one answer: the later ones are
            // held to it, and a second one that differs is a failure here.
            let first = alone.entry(key_of_body(body)).or_insert_with(|| r.answer());
            assert!(
                *first == r.answer(),
                "{what}: one question asked alone twice has two answers: {first:?}, then {:?}",
                r.answer()
            );
            say(&mut measured, wave, "alone", i, r);
        }
    }

    let plan_waves: Vec<(&Value, &str)> = b.plan["waves"]
        .as_array()
        .expect("waves")
        .iter()
        .map(|w| (w, w["phase"].as_str().unwrap_or("cell")))
        .chain(
            waves_named(&b.plan, &b.again)
                .into_iter()
                .map(|w| (w, "again")),
        )
        .collect();
    // The history so far is the TD's own warm-up and the questions asked
    // alone: each wave's launches are the lines it gains.
    let settles = Duration::from_secs(30);
    let mut read = match &b.history {
        Some(history) => records_so_far(history, settles).await.len(),
        None => 0,
    };
    for (wave, phase) in plan_waves {
        let bodies = bodies_of(wave);
        let before = up.counts();
        let sent_s = t0.elapsed().as_secs_f64();
        let after_start = delays_of(wave);
        let got = send_wave(&up, &bodies, &after_start, None).await;
        let after = up.counts();
        let (mut compared, mut differ) = (0, 0);
        for (i, (r, body)) in got.iter().zip(&bodies).enumerate() {
            if let (true, Some(lone)) = (r.answered(), alone.get(&key_of_body(body))) {
                compared += 1;
                if r.answer() != *lone {
                    differ += 1;
                    println!(
                        "served-differs: {}",
                        json!({
                            "phase": phase, "concurrency": wave["concurrency"],
                            "length": wave["length"], "wave": wave["wave"], "index": i,
                            "caller": r.caller, "alone": lone, "now": r.answer(),
                        })
                    );
                }
            }
            say(&mut measured, wave, phase, i, r);
        }
        measured.compared.0 += compared;
        measured.compared.1 += differ;
        let answered: Vec<&Asked> = got.iter().filter(|r| r.answered()).collect();
        let last = |f: fn(&Asked) -> Option<f64>| {
            answered
                .iter()
                .filter_map(|r| f(r).map(|s| r.sent_after_s + s))
                .fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x))))
        };
        let steps = match &b.history {
            Some(history) => {
                let records = records_so_far(history, settles).await;
                let steps = steps_of(&records[read.min(records.len())..]);
                read = records.len();
                measured.two_keys += steps.two_keys;
                Some(steps)
            }
            None => None,
        };
        let of_steps = |f: fn(&Steps) -> Value| steps.as_ref().map_or(Value::Null, f);
        let line = json!({
            "phase": phase, "concurrency": wave["concurrency"], "length": wave["length"],
            "kind": wave["kind"], "wave": wave["wave"], "max_tokens": wave["max_tokens"],
            "sent_s": sent_s, "sent": got.len(), "answered": answered.len(),
            "tokens": answered.iter().filter_map(|r| r.completion_tokens).sum::<u64>(),
            "wall_end_s": last(|r| r.end_s), "wall_text_s": last(|r| r.last_chunk_s),
            "launches": of_steps(|s| json!(s.launches)),
            "steps_by_requests": of_steps(|s| json!(s.by_requests)),
            "widest_step": of_steps(|s| json!(s.widest)),
            "batch_keys": of_steps(|s| json!(s.keys)),
            "changes_of_hands": of_steps(|s| json!(s.hands)),
            "launches_of_two_keys": of_steps(|s| json!(s.two_keys)),
            "td_handshakes": after.handshakes - before.handshakes,
            "td_session_quotes": after.session_quotes - before.session_quotes,
            "td_session_quotes_refused": after.session_refused - before.session_refused,
            "compared_with_alone": compared, "differ_from_alone": differ,
        });
        println!("served-wave: {line}");
        measured.waves.push(line);
    }

    let Up {
        mut relay,
        td,
        callers,
        ..
    } = up;
    drop(callers);
    relay.send(json!({ "v": 1, "cmd": "stop" })).await;
    let stopped = outcome_within(&mut relay, Duration::from_secs(60), what).await;
    assert_eq!(stopped["event"], "stopped", "{what}: {stopped}");
    assert_eq!(relay.exit().await, 0, "{what}: a stopped relay ends with 0");
    drop(td);
    println!(
        "served-run: {}",
        json!({
            "on": b.on, "secrets": b.secrets, "spread": b.spread.name(),
            "batch": b.batch.is_some(), "requests": measured.requests.len(),
            "waves": measured.waves.len(), "compared_with_alone": measured.compared.0,
            "differ_from_alone": measured.compared.1,
            "launches_of_two_keys": measured.two_keys,
            "seconds": began.elapsed().as_secs_f64(),
        })
    );
    measured
}

/// One run of `b`, on a runtime of its own that ends with it: the lines
/// printed, and the same handed back. It fails when the TD does not come to
/// serve, when a question asked alone is not answered, when the run
/// outlasts its bounds, or when an answer differs from its answer alone
/// (SECURITY: the gate of the session batch's outputs, on the served path),
/// when the answers alone are asked of a cell the plan has not (nothing
/// would be compared), or when a launch of the session batch held requests of two batch keys
/// (SECURITY: read from its history, when the run has one). A refusal in a
/// wave is a line, not a failure.
pub(crate) fn run(b: &Bench) -> Measured {
    for cell in &b.alone {
        assert!(
            !waves_named(&b.plan, &[*cell]).is_empty(),
            "{}: the answers alone of {cell:?} are asked, and no wave of the plan is one",
            b.on
        );
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(8)
        .enable_all()
        .build()
        .unwrap();
    let bound = b.load_within + b.waves_within;
    let done = rt.block_on(async { tokio::time::timeout(bound, Box::pin(waves(b))).await });
    rt.shutdown_timeout(Duration::from_secs(30));
    let measured = done.unwrap_or_else(|_| panic!("{}: not done in {bound:?}", b.on));
    let unheld = cells_not_compared(&b.alone, &measured.waves);
    assert!(
        unheld.is_empty(),
        "{}: questions of {unheld:?} asked alone, and no answer of theirs compared",
        b.on
    );
    assert_eq!(
        measured.compared.1, 0,
        "{}: {} of {} answers differ from their answer alone",
        b.on, measured.compared.1, measured.compared.0
    );
    assert_eq!(
        measured.two_keys, 0,
        "{}: {} launches of the session batch held requests of two batch keys",
        b.on, measured.two_keys
    );
    measured
}

// ---- the CPU tests: an echo, and the stand-in engine.

/// A plan as bench-engine.py writes one, of `waves`: (concurrency, length,
/// kind, max_tokens), each question its own words of the stand-in's
/// tokenizer.
fn plan_of(waves: &[(u64, u64, &str, u64)]) -> Value {
    let mut n = 0u64;
    let waves: Vec<Value> = waves
        .iter()
        .enumerate()
        .map(|(w, &(c, length, kind, max_tokens))| {
            let bodies: Vec<Value> = (0..c)
                .map(|_| {
                    n += 1;
                    let words: Vec<String> = (0..length)
                        .map(|k| format!("t{}", 1 + (n * 7 + k * 3) % 60))
                        .collect();
                    json!({
                        "model": MODEL,
                        "messages": [{ "role": "user", "content": words.join(" ") }],
                        "max_tokens": max_tokens, "stream": true,
                        "stream_options": { "include_usage": true },
                    })
                })
                .collect();
            let hashes: Vec<String> = bodies
                .iter()
                .map(|b| sha256_hex(b["messages"][0]["content"].as_str().unwrap().as_bytes()))
                .collect();
            json!({
                "phase": "cell", "concurrency": c, "length": length, "kind": kind,
                "wave": w + 1, "max_tokens": max_tokens, "bodies": bodies,
                "prompt_sha256": hashes,
            })
        })
        .collect();
    json!({ "waves": waves })
}

/// A run of four callers on the stand-in engine of the session batch's
/// tests (eight lanes, 8 ms a step, its launches recorded to a file of the
/// run), `secrets` between them: one question alone, then four at once,
/// each first asked alone, and the four again.
fn on_the_stand_in(secrets: usize, spread: Spread) -> Measured {
    let digest = report_of(MODEL).digest_hex;
    let dir = tempfile::tempdir().unwrap();
    let history = dir.path().join("step-keys.jsonl");
    let file = history.clone();
    let load: Load = Arc::new(move || {
        let keys = step_keys::StepKeys::to_file(&file)?;
        let model = crate::session_batch::tests::recording_stand_in(
            8,
            64,
            Duration::from_millis(8),
            digest.clone(),
            keys,
        )?;
        Ok(Box::new(model) as Box<dyn LoadedModel>)
    });
    run(&Bench {
        on: format!("the stand-in engine, {secrets} secrets, {}", spread.name()),
        model: MODEL.into(),
        batch: Some(SessionBatch {
            lanes: 8,
            max_ctx: 4096,
            chunk: 512,
            pages: 0,
        }),
        load,
        history: Some(history),
        callers: 4,
        secrets,
        spread,
        plan: plan_of(&[(1, 6, "full", 24), (4, 6, "full", 48)]),
        again: vec![(4, 6)],
        alone: vec![(4, 6)],
        max_completion_tokens: 48,
        load_within: Duration::from_secs(60),
        waves_within: Duration::from_secs(120),
        production_tick: false,
    })
}

/// What the waves of `measured` whose concurrency is `c` say of `field`.
fn of_waves(measured: &Measured, c: u64, field: &str) -> Vec<u64> {
    measured
        .waves
        .iter()
        .filter(|w| w["concurrency"] == c)
        .map(|w| {
            w[field]
                .as_u64()
                .unwrap_or_else(|| panic!("no {field}: {w}"))
        })
        .collect()
}

/// Every request of `measured` is an answer whose receipt the SDK checked,
/// of the tokens it asked at most.
fn all_answered(measured: &Measured, what: &str) {
    for r in &measured.requests {
        assert!(
            r["status"] == 200 && r["td_status"] == 200 && r["code"].is_null(),
            "{what}: {r}"
        );
        assert_eq!(r["verified"], true, "{what}: {r}");
        let tokens = r["completion_tokens"].as_u64().unwrap_or(0);
        assert!(
            tokens >= 1 && tokens <= r["max_tokens"].as_u64().unwrap(),
            "{what}: {r}"
        );
        assert!(
            r["first_chunk_s"].as_f64() <= r["end_s"].as_f64(),
            "{what}: {r}"
        );
    }
}

/// A model whose every generation answers another text: what a batch that
/// let a neighbour into an answer would look like from outside.
struct Drifts(AtomicUsize);

impl LoadedModel for Drifts {
    fn generate(
        &self,
        _: &crate::prompt::Prompt,
        max_tokens: usize,
    ) -> anyhow::Result<(String, (u32, u32))> {
        let n = self.0.fetch_add(1, SeqCst);
        Ok((format!("answer {n}"), (3, max_tokens.min(2) as u32)))
    }
    fn model_digest_hex(&self) -> String {
        report_of(MODEL).digest_hex
    }
    fn compute_device(&self) -> String {
        "cpu".into()
    }
    fn isolation(&self) -> crate::backend::Isolation {
        crate::backend::Isolation::NONE_OF_IT
    }
}

/// The bench of [`Drifts`] on `plan`, the questions of `alone` first asked
/// alone.
fn on_a_model_that_drifts(plan: Value, alone: Vec<(u64, u64)>) -> Measured {
    let load: Load = Arc::new(|| Ok(Box::new(Drifts(AtomicUsize::new(0))) as Box<dyn LoadedModel>));
    run(&Bench {
        on: "a model that drifts".into(),
        model: MODEL.into(),
        batch: None,
        load,
        history: None,
        callers: 2,
        secrets: 0,
        spread: Spread::Interleaved,
        plan,
        again: vec![],
        alone,
        max_completion_tokens: 8,
        load_within: Duration::from_secs(60),
        waves_within: Duration::from_secs(120),
        production_tick: false,
    })
}

/// SECURITY, the gate of the outputs compares or fails: a run asked for the
/// answers alone of a cell its plan has no wave of (a plan filtered down,
/// `X0NE_SERVED_ALONE` left as it was) fails before the model loads. A
/// failure is a run that ends green having compared nothing.
#[test]
#[should_panic(expected = "the answers alone of (4, 6) are asked, and no wave of the plan is one")]
fn answers_alone_of_a_cell_the_plan_has_not_fail_the_run() {
    on_a_model_that_drifts(plan_of(&[(2, 6, "full", 8)]), vec![(2, 6), (4, 6)]);
}

/// SECURITY, the gate of the outputs holds each cell asked, not the run as
/// a whole: a cell whose every answer was refused in its waves is named,
/// whatever the others compared; one compared in one of its waves is held.
/// A failure is a run that ends green with a cell nobody looked at.
#[test]
fn a_cell_with_no_answer_compared_is_named_whatever_the_others_did() {
    let wave = |c: u64, l: u64, compared: u64| json!({"concurrency": c, "length": l, "compared_with_alone": compared});
    let waves = [
        wave(4, 6, 4),
        wave(16, 6, 0),
        wave(16, 6, 1),
        wave(16, 512, 0),
    ];
    let asked = [(4, 6), (16, 6), (16, 512)];
    assert_eq!(cells_not_compared(&asked, &waves), [(16, 512)]);
    assert_eq!(cells_not_compared(&asked, &[]), asked);
    assert!(cells_not_compared(&asked[..2], &waves).is_empty());
    assert!(cells_not_compared(&[], &waves).is_empty());
}

/// A wave's `after_ms` holds each of its requests back by its own delay, and
/// the wave's walls count from its start. A failure is a mixed wave whose
/// short questions leave with its documents.
#[test]
fn a_wave_sends_each_request_after_its_own_delay() {
    let mut plan = plan_of(&[(2, 6, "full", 8), (1, 6, "full", 8)]);
    plan["waves"][0]["after_ms"] = json!([0, 400]);
    let measured = on_a_model_that_drifts(plan, vec![]);
    all_answered(&measured, "a delayed wave");
    let after: Vec<f64> = measured
        .requests
        .iter()
        .map(|r| r["sent_after_s"].as_f64().unwrap())
        .collect();
    assert_eq!(after, [0.0, 0.4, 0.0]);
    let end = |i: usize| after[i] + measured.requests[i]["end_s"].as_f64().unwrap();
    let wall = measured.waves[0]["wall_end_s"].as_f64().unwrap();
    assert_eq!(
        wall,
        end(0).max(end(1)),
        "a wall counts from its wave's start"
    );
}

#[test]
#[should_panic(expected = "after_ms: one number a body")]
fn a_wave_with_a_delay_missing_is_refused() {
    let mut plan = plan_of(&[(2, 6, "full", 8)]);
    plan["waves"][0]["after_ms"] = json!([0]);
    delays_of(&plan["waves"][0]);
}

/// SECURITY, the gate of the outputs: two questions of one body share their
/// answer alone, so the second one asked alone must have the first one's. A
/// failure is a model whose answers to one question differ, compared with
/// the last of them only.
#[test]
#[should_panic(expected = "one question asked alone twice has two answers")]
fn one_question_asked_alone_twice_with_two_answers_fails_the_run() {
    let mut plan = plan_of(&[(2, 6, "full", 8)]);
    plan["waves"][0]["bodies"][1] = plan["waves"][0]["bodies"][0].clone();
    on_a_model_that_drifts(plan, vec![(2, 6)]);
}

/// SECURITY, the gate of the outputs on the served path: a question asked
/// alone, then in its wave, whose two answers are not one text fails the
/// run. Here the model answers another text at each generation. A failure
/// is a run that ends green on answers that follow what else was asked.
#[test]
#[should_panic(expected = "2 of 2 answers differ from their answer alone")]
fn an_answer_that_is_not_its_answer_alone_fails_the_run() {
    on_a_model_that_drifts(plan_of(&[(2, 6, "full", 8)]), vec![(2, 6)]);
}

/// SECURITY, the control of the measure: with one secret a caller, the four
/// questions sent at once run under four batch keys and no step of the
/// session batch holds two requests; with two secrets for four callers,
/// under two keys, and none holds more than the two requests of one secret,
/// however the secrets are spread. No launch holds two keys. Each answer is
/// its answer alone. A failure is a step that held requests of two secrets.
#[test]
fn callers_of_different_secrets_are_measured_sharing_no_step() {
    let measured = on_the_stand_in(4, Spread::Interleaved);
    all_answered(&measured, "a secret each");
    let secrets: BTreeSet<u64> = measured
        .requests
        .iter()
        .filter_map(|r| r["secret"].as_u64())
        .collect();
    assert_eq!(secrets.len(), 4, "four callers, four secrets");
    assert_eq!(of_waves(&measured, 4, "batch_keys"), [4, 4]);
    assert_eq!(
        of_waves(&measured, 4, "widest_step"),
        [1, 1],
        "a step held two requests of two secrets: {:?}",
        measured.waves
    );
    // The batch drains before it changes hands: three times a wave.
    assert_eq!(of_waves(&measured, 4, "changes_of_hands"), [3, 3]);
    assert_eq!(measured.two_keys, 0);
    assert_eq!(
        measured.compared,
        (8, 0),
        "answers compared with theirs alone"
    );
    for spread in [Spread::Interleaved, Spread::Blocks] {
        let measured = on_the_stand_in(2, spread);
        all_answered(&measured, spread.name());
        assert_eq!(
            of_waves(&measured, 4, "batch_keys"),
            [2, 2],
            "{}",
            spread.name()
        );
        assert!(
            of_waves(&measured, 4, "widest_step")
                .iter()
                .all(|&w| w <= 2),
            "{}: a step held three requests, and a secret has two callers: {:?}",
            spread.name(),
            measured.waves
        );
        assert_eq!(measured.two_keys, 0, "{}", spread.name());
        assert_eq!(measured.compared, (8, 0), "{}", spread.name());
    }
}

/// What a wave's lines say of its launches: how many requests each held at
/// work, the keys, the changes of hands, and a launch of two keys counted
/// as one (SECURITY: the run fails on it).
#[test]
fn the_steps_of_a_wave_are_read_from_its_launches() {
    use step_keys::LaneLine;
    let line = |lane, request, key: &str, op| LaneLine {
        lane,
        request,
        key: key.into(),
        op,
    };
    let record = |seq, lanes: Vec<LaneLine>| Record {
        seq,
        step: seq,
        lanes,
    };
    let records = vec![
        record(0, vec![line(0, 1, "sealed:aa", Op::Open)]),
        record(1, vec![line(0, 1, "sealed:aa", Op::Prefill)]),
        record(
            2,
            vec![
                line(0, 1, "sealed:aa", Op::Decode),
                line(1, 2, "sealed:aa", Op::Prefill),
                line(2, 3, "sealed:aa", Op::Held),
            ],
        ),
        record(3, vec![line(0, 1, "sealed:aa", Op::Release)]),
        record(4, vec![line(0, 4, "sealed:bb", Op::Decode)]),
        record(5, vec![line(0, 5, "sealed:aa", Op::Decode)]),
    ];
    let steps = steps_of(&records);
    assert_eq!(
        (steps.launches, steps.widest, steps.keys, steps.hands),
        (6, 2, 2, 2)
    );
    assert_eq!(steps.by_requests, BTreeMap::from([(0, 2), (1, 3), (2, 1)]));
    assert_eq!(steps.two_keys, 0);
    let mixed = vec![record(
        0,
        vec![
            line(0, 1, "sealed:aa", Op::Decode),
            line(1, 2, "sealed:bb", Op::Decode),
        ],
    )];
    assert_eq!(steps_of(&mixed).two_keys, 1);
    assert_eq!(steps_of(&[]), Steps::default());
}

/// The secrets are spread as said: interleaved, the callers of two secrets
/// alternate; in blocks, they follow each other; either way each secret has
/// as many callers.
#[test]
fn the_secrets_are_spread_over_the_callers_as_named() {
    let of = |spread: Spread, secrets| -> Vec<usize> {
        (0..16).map(|i| spread.secret_of(i, 16, secrets)).collect()
    };
    assert_eq!(of(Spread::Interleaved, 2)[..4], [0, 1, 0, 1]);
    assert_eq!(of(Spread::Blocks, 2)[6..10], [0, 0, 1, 1]);
    assert_eq!(of(Spread::Interleaved, 1), vec![0; 16]);
    assert_eq!(of(Spread::Blocks, 16), (0..16).collect::<Vec<_>>());
    assert_eq!(of(Spread::Interleaved, 16), (0..16).collect::<Vec<_>>());
    for spread in [Spread::Interleaved, Spread::Blocks] {
        for secrets in [1, 2, 4, 8, 16] {
            let held = of(spread, secrets);
            for s in 0..secrets {
                assert_eq!(
                    held.iter().filter(|&&x| x == s).count(),
                    16 / secrets,
                    "{} {secrets}: {held:?}",
                    spread.name()
                );
            }
        }
        assert_eq!(Spread::named(spread.name()), Some(spread));
    }
    assert_eq!(Spread::named("round"), None);
}

/// The tests of this module held on the host's clock: `make ci` runs them
/// alone, one at a time, in steps of their own (`test-timing*`,
/// ci/inside.sh); the steps that run tests at once skip them: a host whose
/// CPUs are all taken can fail them with nothing wrong in the code.
mod host_clock {
    use super::*;

    /// The bench without a batch, on an echo the TD loads as itself: the relay
    /// is asked for none, no caller seals a secret, the TD answers one stream at
    /// a time (the relay hands the next request over once the stream before has
    /// ended), and a question that asks more than the lab's 64 tokens is not cut
    /// at 64.
    #[test]
    fn a_load_without_a_batch_is_served_one_stream_at_a_time_through_the_sealed_path() {
        let digest = report_of(MODEL).digest_hex;
        let load: Load = Arc::new(move || {
            let key = crate::keys::test_released_key(vec![7u8; 32]);
            Ok(Box::new(FixedDigest {
                inner: crate::backend::EchoBackend.load(b"weights", &key)?,
                digest: Arc::new(std::sync::Mutex::new(digest.clone())),
                log: Arc::default(),
                asked: Arc::default(),
                prompts: Arc::default(),
                fails: false,
            }) as Box<dyn LoadedModel>)
        });
        let measured = run(&Bench {
            on: "an echo".into(),
            model: MODEL.into(),
            batch: None,
            load,
            history: None,
            callers: 3,
            secrets: 0,
            spread: Spread::Interleaved,
            plan: plan_of(&[(1, 100, "full", 100), (3, 6, "full", 8)]),
            again: vec![],
            alone: vec![],
            max_completion_tokens: 100,
            load_within: Duration::from_secs(60),
            waves_within: Duration::from_secs(120),
            production_tick: false,
        });
        all_answered(&measured, "no batch");
        assert_eq!(measured.requests.len(), 4);
        assert!(
            measured.requests.iter().all(|r| r["secret"].is_null()),
            "a caller sealed a secret to a TD that batches by none"
        );
        assert!(
            measured
                .waves
                .iter()
                .all(|w| w["widest_step"].is_null() && w["batch_keys"].is_null()),
            "steps read without a session batch"
        );
        // The echo answers the words asked: 100 of them, past the lab's 64.
        assert_eq!(
            measured.requests[0]["completion_tokens"], 100,
            "{}",
            measured.requests[0]
        );
        // One stream at a time: by their first frames, each begins once the one
        // before has ended at the relay (50 ms for the caller's own reading).
        let mut wave: Vec<(f64, f64)> = measured.requests[1..]
            .iter()
            .map(|r| {
                (
                    r["first_frame_s"].as_f64().unwrap(),
                    r["end_s"].as_f64().unwrap(),
                )
            })
            .collect();
        wave.sort_by(|a, b| a.0.total_cmp(&b.0));
        for pair in wave.windows(2) {
            assert!(
                pair[1].0 >= pair[0].1 - 0.05,
                "two streams at once without a batch: {wave:?}"
            );
        }
    }

    /// The bench over a session batch, its four callers holding one secret:
    /// every caller seals it, the four questions sent at once run under one
    /// batch key and share steps (in their wave, or in the wave sent again on
    /// the relay's open connections), and each answer is its answer alone.
    #[test]
    fn callers_of_one_secret_are_measured_sharing_the_steps_of_a_session_batch() {
        let measured = on_the_stand_in(1, Spread::Interleaved);
        all_answered(&measured, "one secret");
        // 4 alone, 1 + 4 of the plan, 4 again.
        assert_eq!(measured.requests.len(), 13);
        assert!(
            measured.requests.iter().all(|r| r["secret"] == 0),
            "a caller without the one secret"
        );
        assert_eq!(
            measured.compared,
            (8, 0),
            "answers compared with theirs alone"
        );
        assert_eq!(of_waves(&measured, 4, "batch_keys"), [1, 1]);
        assert_eq!(of_waves(&measured, 4, "changes_of_hands"), [0, 0]);
        assert_eq!(of_waves(&measured, 4, "launches_of_two_keys"), [0, 0]);
        assert!(
            of_waves(&measured, 4, "widest_step")
                .iter()
                .any(|&w| w >= 2),
            "four requests of one secret sent at once, twice, and no step held two: {:?}",
            measured.waves
        );
        assert_eq!(
            of_waves(&measured, 1, "widest_step"),
            [1],
            "{:?}",
            measured.waves
        );
        // Each of its 24 tokens is a launch of one request, after its prompt's.
        assert!(
            measured.waves[0]["steps_by_requests"]["1"].as_u64() >= Some(24),
            "{}",
            measured.waves[0]
        );
    }

    /// SECURITY (availability, the first wave of a session batch's callers): a
    /// TD of a session batch of 32 lanes behind its relay, its quote limits
    /// left to it, as `main.rs` takes them from its lanes. Sixteen callers,
    /// each a session of its own, send their first question at once: the relay
    /// holds one connection to the TD and opens one for each other request, one
    /// at a time, each attested by a session quote of its own. The TD refuses
    /// none of them and gives one to every connection opened, more back to back
    /// than the bucket of a TD without lanes holds; every answer's head is at
    /// its caller within the bucket's refill, one second: a head later than
    /// that is a request that waited for a quote, or as long for something
    /// else. Each answer lasts longer than that second (64 steps of 20 ms), so
    /// the sixteen then share a step of the batch. A failure is a first wave
    /// whose late callers each wait a second for a quote the TD could give,
    /// miss the steps of the first ones and end after them.
    #[test]
    fn a_first_wave_of_sixteen_callers_is_refused_no_session_quote() {
        const CALLERS: u64 = 16;
        const LANES: u32 = 32;
        let alone = cloud_serve::QuoteLimits::default();
        let heads_within = alone.refill_every;
        assert_eq!(heads_within, Duration::from_secs(1), "the bucket's refill");
        let digest = report_of(MODEL).digest_hex;
        let dir = tempfile::tempdir().unwrap();
        let history = dir.path().join("step-keys.jsonl");
        let file = history.clone();
        let load: Load = Arc::new(move || {
            let keys = step_keys::StepKeys::to_file(&file)?;
            let model = crate::session_batch::tests::recording_stand_in(
                LANES as usize,
                128,
                Duration::from_millis(20),
                digest.clone(),
                keys,
            )?;
            Ok(Box::new(model) as Box<dyn LoadedModel>)
        });
        let measured = run(&Bench {
            on: "the stand-in engine, 32 lanes, a first wave of 16 callers".into(),
            model: MODEL.into(),
            batch: Some(SessionBatch {
                lanes: LANES,
                max_ctx: 4096,
                chunk: 512,
                pages: 0,
            }),
            load,
            history: Some(history),
            callers: 16,
            secrets: 1,
            spread: Spread::Interleaved,
            plan: plan_of(&[(CALLERS, 6, "full", 64)]),
            again: vec![],
            alone: vec![],
            max_completion_tokens: 64,
            load_within: Duration::from_secs(60),
            waves_within: Duration::from_secs(120),
            // The TD's own tick: a head is a tick after its request, as served.
            production_tick: true,
        });
        all_answered(&measured, "a first wave of 16");
        assert_eq!(measured.waves.len(), 1);
        let wave = &measured.waves[0];
        let of = |field: &str| {
            wave[field]
                .as_u64()
                .unwrap_or_else(|| panic!("no {field}: {wave}"))
        };
        let mut heads: Vec<f64> = measured
            .requests
            .iter()
            .map(|r| r["headers_s"].as_f64().expect("a head"))
            .collect();
        heads.sort_by(f64::total_cmp);
        eprintln!(
            "MEASURE first wave of {CALLERS} callers, {LANES} lanes: {} session quotes given, {} \
             refused, {} handshakes, widest step {}, heads {heads:.3?}",
            of("td_session_quotes"),
            of("td_session_quotes_refused"),
            of("td_handshakes"),
            of("widest_step"),
        );
        assert_eq!((of("sent"), of("answered")), (CALLERS, CALLERS), "{wave}");
        assert_eq!(
            of("td_session_quotes_refused"),
            0,
            "session quotes refused to a first wave of {CALLERS} callers of {LANES} lanes: {wave}"
        );
        assert!(
            of("td_session_quotes") > u64::from(alone.burst),
            "the wave asked no more quotes than a TD without lanes gives back to back: {wave}"
        );
        assert_eq!(
            of("td_handshakes"),
            of("td_session_quotes"),
            "a connection opened without its session quote: {wave}"
        );
        assert!(
            heads.iter().all(|&h| h < heads_within.as_secs_f64()),
            "a head later than {heads_within:?}: {heads:.3?}; {wave}"
        );
        assert_eq!(
            of("widest_step"),
            CALLERS,
            "the {CALLERS} requests shared no step: {wave}"
        );
    }
}
