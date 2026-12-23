//! Stage 4b: the session batch end to end, read from the
//! history of its steps. A relay asked for a session batch (`relay::run`,
//! the scope `sealed_caller`), the TD's own server behind it with a model
//! whose step thread records each launch to a file (`crate::step_keys`),
//! and callers who are x0ne-sdk: each verifies the TD's key document, seals
//! its questions with the batch secret of its session and checks each
//! answer's receipt. Every whole answer names its request
//! (`x0ne.step_request`); the history file says which requests each launch
//! held and under which key. Three boots of the TD:
//!
//! 1. behind a relay: callers A and B, two secrets (invariant 1); A's
//!    secret again from another session, with the carrier's reference
//!    header, and the same sealed bytes sent twice (invariant 2);
//! 2. behind a second relay: A's secret of the first boot again; then A and
//!    B, two sessions that hold one secret, C who holds another and D who
//!    seals none (invariant 1b), each answer against its answer alone; then
//!    the times of A, B and C, alone and together;
//! 3. the second boot's config again, byte for byte (invariant 5). No relay
//!    serves a second boot of its config, and a relay writes a config of
//!    its own: this TD is reached with the relay's client under a TLS key
//!    the test holds, which the lab's TD accepts in place of the config's.
//!
//! The model is given by the test: the stand-in engine here, which `make
//! ci` runs, and x0ne Core's session engine on a GPU in
//! `bench_tests::gpu`. A child module of the cloud end to end: the lab, the
//! fakes and the relay under test are its parent's.

use super::*;
use crate::cloud_config::SessionBatch;
use crate::step_keys::{self, Entry, Op, Record};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// What loads the model of a boot: a session batch whose step thread
/// records each launch to [`Run::history`].
pub(crate) type Load = Arc<dyn Fn() -> anyhow::Result<Box<dyn LoadedModel>> + Send + Sync>;

/// One run of the three boots.
pub(crate) struct Run {
    /// What the model runs on, for the lines printed.
    pub(crate) on: &'static str,
    /// The catalog model the relay asks for and the TD reports.
    pub(crate) model: String,
    /// The session batch the relay asks for.
    pub(crate) shape: SessionBatch,
    pub(crate) load: Load,
    /// The file the model of a boot writes its history to: created or
    /// emptied at each load, kept beside itself once the boot has ended
    /// ([`kept`]).
    pub(crate) history: PathBuf,
    /// The questions: twelve at least.
    pub(crate) prompts: Vec<String>,
    /// `max_tokens` of a question.
    pub(crate) max_tokens: usize,
    /// The question and `max_tokens` of the timed answers.
    pub(crate) timed: (usize, usize),
    /// The most a load takes.
    pub(crate) load_within: Duration,
    /// The TDs pad at the production tick; else at the tests' short one.
    pub(crate) production_tick: bool,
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

/// How a caller reaches the TD.
enum Reach {
    /// The relay's local endpoint, behind its bearer.
    Relay(SealedCaller),
    /// The relay's client, on the TD's own listener; the quote of the
    /// session it established, and where Intel's and Google's bytes are.
    Direct {
        client: Box<TdClient>,
        quote: Vec<u8>,
        sources: crate::remote_verify::CollateralSources,
    },
}

impl Reach {
    /// The TD's key document for `nonce` and the collateral to judge it on.
    async fn key(
        &self,
        nonce: &[u8; 32],
    ) -> (x0ne_sdk::attest::KeyDocument, x0ne_sdk::attest::Collateral) {
        match self {
            Self::Relay(caller) => {
                let (status, doc) = caller
                    .get(&format!("/v2/e2e/key?nonce={}", hex(nonce)))
                    .await;
                assert_eq!(status, 200, "{}", String::from_utf8_lossy(&doc));
                let (status, col) = caller.get("/v2/e2e/collateral").await;
                assert_eq!(status, 200, "{}", String::from_utf8_lossy(&col));
                (
                    serde_json::from_slice(&doc).expect("a key document"),
                    serde_json::from_slice(&col).expect("its collateral"),
                )
            }
            Self::Direct {
                client,
                quote,
                sources,
            } => {
                let by = crate::remote_verify::HandOver::before(
                    tokio::time::Instant::now() + Duration::from_secs(60),
                );
                let (status, doc) = client
                    .e2e_key(nonce, by)
                    .await
                    .unwrap_or_else(|e| panic!("the key document: {e:?}"));
                assert_eq!(status, 200, "{}", String::from_utf8_lossy(&doc));
                let col = crate::remote_verify::sdk_collateral(&http(), sources, quote)
                    .await
                    .unwrap_or_else(|e| panic!("the collateral: {e}"));
                (serde_json::from_slice(&doc).expect("a key document"), col)
            }
        }
    }

    /// One whole sealed request, with the carrier's `reference` when given:
    /// the status and the body as they came.
    async fn chat(&self, sealed: Vec<u8>, reference: Option<[u8; 32]>) -> (u16, Vec<u8>) {
        match self {
            Self::Relay(caller) => {
                // A client of its own: a connection of its own to the relay.
                let post = http()
                    .post(format!("{}/v2/e2e/chat", caller.base))
                    .bearer_auth(&caller.bearer)
                    .header("content-type", x0ne_sdk::ohttp::MEDIA_TYPE_REQUEST);
                let post = match reference {
                    Some(r) => post.header(x0ne_sdk::usage::REFERENCE_HEADER, hex(&r)),
                    None => post,
                };
                let resp = post.body(sealed).send().await.expect("the relay answers");
                let status = resp.status().as_u16();
                (status, resp.bytes().await.expect("its body").to_vec())
            }
            Self::Direct { client, .. } => {
                assert!(reference.is_none(), "a reference is the relay's to carry");
                let (status, _, bytes) = client
                    .e2e_chat(sealed.into(), None)
                    .await
                    .unwrap_or_else(|e| panic!("the sealed request: {e:?}"));
                (status.as_u16(), bytes.to_vec())
            }
        }
    }
}

/// The name of the secret of a session that seals none.
const NO_SECRET: &str = "none";

/// One client session of x0ne-sdk: who holds it, the name of the secret it
/// seals, and the SDK's client over the key it verified.
struct Caller {
    who: &'static str,
    secret: &'static str,
    client: x0ne_sdk::e2e::Client,
}

/// A whole answer, opened and its receipt checked by the SDK.
#[derive(Debug, Clone)]
struct Answered {
    who: &'static str,
    secret: &'static str,
    phase: &'static str,
    /// The question, by its place in [`Run::prompts`].
    prompt: usize,
    /// `x0ne.step_request`: the request the TD served it as.
    request: u64,
    text: String,
    tokens: u64,
    finish: String,
    took: Duration,
}

/// What every caller of a boot shares.
struct Desk {
    reach: Reach,
    policy: x0ne_sdk::attest::Policy,
    /// The digest every receipt must name: the catalog's.
    digest: String,
    prompts: Vec<String>,
}

impl Desk {
    /// A new client session of `who`: the key document fetched for a nonce
    /// drawn now, verified by the SDK, and `secret` as its batch secret;
    /// without one, a session that seals none ([`NO_SECRET`]).
    async fn session(
        &self,
        who: &'static str,
        secret: Option<(&'static str, [u8; 32])>,
    ) -> Arc<Caller> {
        let nonce = drawn();
        let (doc, col) = self.reach.key(&nonce).await;
        let key = x0ne_sdk::attest::verify_key(&doc, &col, &self.policy, &nonce, now())
            .unwrap_or_else(|r| {
                panic!(
                    "{who}: the SDK refuses the TD: {} {}: {}",
                    r.step, r.code, r.reason
                )
            });
        assert!(
            key.batches_by_secret(),
            "{who}: the verified config names no batch by secret"
        );
        let (secret, client) = match secret {
            Some((name, drawn)) => {
                let held = x0ne_sdk::e2e::BatchSecret::new(zeroize::Zeroizing::new(drawn))
                    .expect("a drawn secret");
                let client = x0ne_sdk::e2e::Client::with_batch_secret(key, held);
                assert!(client.seals_a_batch_secret(), "{who}: no secret sealed");
                (name, client)
            }
            None => (NO_SECRET, x0ne_sdk::e2e::Client::new(key)),
        };
        Arc::new(Caller {
            who,
            secret,
            client,
        })
    }

    /// `caller` asks question `prompt`, whole: sealed by its SDK, sent,
    /// opened, its receipt checked, the request it names read.
    async fn ask(
        &self,
        caller: &Caller,
        phase: &'static str,
        prompt: usize,
        max_tokens: usize,
        reference: Option<[u8; 32]>,
    ) -> Answered {
        let who = caller.who;
        let body = json!({
            "messages": [{ "role": "user", "content": self.prompts[prompt] }],
            "max_tokens": max_tokens,
            "stream": false,
        });
        let (sealed, pending) = caller
            .client
            .seal_chat(&serde_json::to_vec(&body).unwrap(), &drawn(), now())
            .unwrap_or_else(|e| panic!("{who} ({phase}): sealing: {e:?}"));
        let sent = std::time::Instant::now();
        let (status, bytes) = self.reach.chat(sealed, reference).await;
        let took = sent.elapsed();
        assert_eq!(
            status,
            200,
            "{who} ({phase}), question {prompt}: {}",
            String::from_utf8_lossy(&bytes)
        );
        let (answer, checked) = pending
            .open_verified(&bytes, &self.digest, now())
            .unwrap_or_else(|e| panic!("{who} ({phase}): its answer: {e:?}"));
        assert_eq!(
            answer.status,
            200,
            "{who} ({phase}), question {prompt}: {}",
            String::from_utf8_lossy(&answer.body)
        );
        let checked = checked.expect("a 200 carries a receipt");
        let v: Value = serde_json::from_slice(&answer.body).expect("a chat completion");
        let request = v["x0ne"]["step_request"]
            .as_u64()
            .unwrap_or_else(|| panic!("{who} ({phase}): an answer that names no request: {v}"));
        Answered {
            who,
            secret: caller.secret,
            phase,
            prompt,
            request,
            text: checked.text,
            tokens: v["usage"]["completion_tokens"].as_u64().unwrap_or(0),
            finish: v["choices"][0]["finish_reason"]
                .as_str()
                .unwrap_or("")
                .to_string(),
            took,
        }
    }
}

/// The questions `prompts` of `caller`, sent at once: one task each.
fn send(
    desk: &Arc<Desk>,
    caller: &Arc<Caller>,
    phase: &'static str,
    prompts: std::ops::Range<usize>,
    max_tokens: usize,
) -> Vec<tokio::task::JoinHandle<Answered>> {
    prompts
        .map(|prompt| {
            let (desk, caller) = (desk.clone(), caller.clone());
            tokio::spawn(async move { desk.ask(&caller, phase, prompt, max_tokens, None).await })
        })
        .collect()
}

/// Every answer of `sent`; a task that failed fails the test with its words.
async fn answers(sent: Vec<tokio::task::JoinHandle<Answered>>) -> Vec<Answered> {
    let mut got = Vec::with_capacity(sent.len());
    for task in sent {
        match task.await {
            Ok(a) => got.push(a),
            Err(e) => std::panic::resume_unwind(e.into_panic()),
        }
    }
    got
}

/// The records of the history file as another reader finds them while the
/// TD runs: none when a line is being written.
fn read_so_far(history: &Path) -> Option<Vec<Record>> {
    step_keys::so_far(&step_keys::read(history).ok()?).ok()
}

/// The records of the history file now, whole lines numbered from 0.
fn so_far(history: &Path) -> Vec<Record> {
    let entries = step_keys::read(history).unwrap_or_else(|e| panic!("the history: {e}"));
    step_keys::so_far(&entries).unwrap_or_else(|e| panic!("the history while the TD runs: {e}"))
}

/// The requests at work in a record: a chunk of a prompt, a row.
fn at_work(r: &Record) -> BTreeSet<u64> {
    r.lanes
        .iter()
        .filter(|l| matches!(l.op, Op::Decode | Op::Prefill))
        .map(|l| l.request)
        .collect()
}

/// How many times a group of requests is sent at once before its proof is
/// given up: on a busy machine, requests sent at once may reach the TD one
/// after the other and share no step. A batch that never puts two requests
/// of one key in a step fails every round, and the test with them.
const ROUNDS: usize = 6;

/// The first record that names, at work in one step, a request of each of
/// `groups`; two requests of it when there is one group.
fn sharing<'a>(records: &'a [Record], groups: &[&[u64]]) -> Option<&'a Record> {
    let least = if groups.len() == 1 { 2 } else { 1 };
    records.iter().find(|r| {
        let working = at_work(r);
        groups
            .iter()
            .all(|of| of.iter().filter(|id| working.contains(id)).count() >= least)
    })
}

/// The requests `answered` name.
fn requests(answered: &[Answered]) -> Vec<u64> {
    answered.iter().map(|a| a.request).collect()
}

/// Waits, `bound` at most, for a record numbered `from` or more that holds
/// two requests at work, read from the file while the requests `sent` are
/// under way: true once there is one, false when they all ended first (the
/// file read a last time after).
async fn two_at_work(
    history: &Path,
    from: usize,
    bound: Duration,
    what: &str,
    sent: &[tokio::task::JoinHandle<Answered>],
) -> bool {
    let end = tokio::time::Instant::now() + bound;
    loop {
        let ended = sent.iter().all(tokio::task::JoinHandle::is_finished);
        let shared = read_so_far(history)
            .is_some_and(|records| records.iter().skip(from).any(|r| at_work(r).len() >= 2));
        if shared || ended {
            return shared;
        }
        assert!(
            tokio::time::Instant::now() < end,
            "{what}: no step of the history held two requests in {bound:?}"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

/// Waits, `bound` at most, for the record that releases `request`.
async fn released(history: &Path, request: u64, bound: Duration) {
    let end = tokio::time::Instant::now() + bound;
    loop {
        let gone = read_so_far(history).is_some_and(|records| {
            records.iter().any(|r| {
                r.lanes
                    .iter()
                    .any(|l| l.request == request && l.op == Op::Release)
            })
        });
        if gone {
            return;
        }
        assert!(
            tokio::time::Instant::now() < end,
            "request {request}: no release in the history in {bound:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The relay's next event that is not a progress line, `bound` at most: a
/// load of real weights outlasts the minute [`Relay::next`] gives an event.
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

/// The lab of a boot, at the tick `run` asks.
async fn lab_of(run: &Run) -> Lab {
    let lab = Lab::new().await;
    if run.production_tick {
        lab
    } else {
        lab.short_tick()
    }
}

/// The SDK's policy for the lab's GPU-attested TD.
fn policy_of(lab: &Lab) -> x0ne_sdk::attest::Policy {
    gpu_sdk_policy(lab)
}

/// What the lab's TD is built with: `run`'s model as itself, as many
/// answers at once as the batch has lanes.
fn td_opts(run: &Run) -> TdOpts {
    TdOpts {
        bare_model: Some(run.load.clone()),
        lanes: Some(run.shape.lanes as usize),
        ..TdOpts::default()
    }
}

/// A TD behind a relay asked for `run`'s session batch: verified, its model
/// loaded, the relay's local endpoint open.
struct Behind {
    relay: Relay,
    td: Td,
    config: Loaded,
    desk: Arc<Desk>,
    /// The requests of the TD's own warm-up: in the history before any
    /// caller's.
    warm: BTreeSet<u64>,
}

impl Behind {
    async fn up(run: &Run, lab: &Lab, what: &str) -> Self {
        let began = std::time::Instant::now();
        let mut env = lab.env();
        env.load_timeout = run.load_within;
        if run.production_tick {
            // As `bin/proxy.rs`: a load of real weights is asked of every 3 s.
            env.poll_interval = Duration::from_secs(3);
        }
        let mut args = lab.args("cpu+gpu");
        args.model.clone_from(&run.model);
        args.session_batch = Some(run.shape);
        let mut relay = start_relay(args, env);
        let config = relay_config(&mut relay).await;
        assert!(
            config.config.batches_by_secret(),
            "{what}: the relay's config names no batch by secret"
        );
        let td = start_td(
            lab,
            config.clone(),
            FakeTd::honest(lab.intel.clone(), lab.nvidia.clone(), now()),
            report_of(&run.model),
            None,
            Box::new(|_, _| {}),
            None,
            td_opts(run),
        )
        .await;
        relay
            .send(json!({ "v": 1, "cmd": "connect", "endpoint": td.endpoint, "boot_deadline_unix": now() + 600 }))
            .await;
        let verified = outcome_within(&mut relay, Duration::from_secs(120), what).await;
        assert_eq!(verified["event"], "verified", "{what}: {verified}");
        let serving = outcome_within(&mut relay, run.load_within, what).await;
        assert_eq!(serving["event"], "serving", "{what}: {serving}");
        println!(
            "MEASURE 4b {what}: behind its relay, verified, its model loaded and serving in {:.1} s",
            began.elapsed().as_secs_f64()
        );
        let listen = serving["listen"].as_str().expect("listen").to_string();
        let bearer = std::fs::read_to_string(serving["key_file"].as_str().expect("key_file"))
            .expect("the bearer's file")
            .trim()
            .to_string();
        // The TD's warm-up is the history so far: a request of its own, alone.
        let mut warm = BTreeSet::new();
        for r in so_far(&run.history) {
            for l in &r.lanes {
                assert!(
                    l.key.starts_with("alone:"),
                    "{what}: the warm-up under the key {}",
                    l.key
                );
                warm.insert(l.request);
            }
        }
        let desk = Arc::new(Desk {
            reach: Reach::Relay(SealedCaller {
                base: format!("http://{listen}"),
                bearer,
                seen: Exchanges::default(),
            }),
            policy: policy_of(lab),
            digest: report_of(&run.model).digest_hex,
            prompts: run.prompts.clone(),
        });
        Self {
            relay,
            td,
            config,
            desk,
            warm,
        }
    }

    /// `stop`: the relay says `stopped` and ends with 0.
    async fn down(mut self, what: &str) -> Loaded {
        self.relay.send(json!({ "v": 1, "cmd": "stop" })).await;
        let stopped = outcome_within(&mut self.relay, Duration::from_secs(60), what).await;
        assert_eq!(stopped["event"], "stopped", "{what}: {stopped}");
        assert_eq!(
            self.relay.exit().await,
            0,
            "{what}: a stopped relay ends with 0"
        );
        self.config
    }
}

/// What the first boot hands on.
struct First {
    answered: Vec<Answered>,
    warm: BTreeSet<u64>,
    /// A's secret, sealed again to the second boot.
    sa: [u8; 32],
    /// The request whose sealed bytes were sent twice.
    replayed: u64,
    /// The TLS handshakes the TD accepted while it served.
    handshakes: u64,
}

/// The first boot: A and B, two secrets, each four questions at once, B's
/// once the history shows two of A's in one step; A's secret again from
/// another session, plain then with the carrier's reference, and once more
/// from the first with another reference; then the same sealed bytes twice.
async fn first_boot(run: &Run) -> First {
    let what = "boot 1";
    let lab = lab_of(run).await;
    let up = Behind::up(run, &lab, what).await;
    let (desk, history) = (up.desk.clone(), run.history.clone());
    let handshakes = up.td.state.stats.handshakes.load(SeqCst);
    let (sa, sb) = (drawn(), drawn());
    let a = desk.session("A", Some(("Sa", sa))).await;
    let b = desk.session("B", Some(("Sb", sb))).await;
    let mut answered = Vec::new();
    for round in 1..=ROUNDS {
        let from = so_far(&history).len();
        let of_a = send(&desk, &a, "two secrets", 0..4, run.max_tokens);
        two_at_work(&history, from, Duration::from_secs(120), what, &of_a).await;
        let of_b = send(&desk, &b, "two secrets", 4..8, run.max_tokens);
        let (of_a, of_b) = (answers(of_a).await, answers(of_b).await);
        let (ids_a, ids_b) = (requests(&of_a), requests(&of_b));
        answered.extend(of_a);
        answered.extend(of_b);
        let records = so_far(&history);
        if sharing(&records, &[&ids_a]).is_some() && sharing(&records, &[&ids_b]).is_some() {
            break;
        }
        println!("MEASURE 4b {what}: round {round}: A's or B's requests shared no step");
    }

    // Invariant 2: the key follows the sealed secret, not the session, the
    // connection or what a carrier writes beside the sealed bytes.
    let again = desk.session("A", Some(("Sa", sa))).await;
    answered.push(
        desk.ask(&again, "another session", 8, run.max_tokens, None)
            .await,
    );
    answered.push(
        desk.ask(&again, "a reference", 9, run.max_tokens, Some(drawn()))
            .await,
    );
    answered.push(
        desk.ask(&a, "another reference", 10, run.max_tokens, Some(drawn()))
            .await,
    );

    // The same sealed bytes twice: answered once, then refused unopened.
    let body = json!({
        "messages": [{ "role": "user", "content": desk.prompts[11] }],
        "max_tokens": run.max_tokens,
        "stream": false,
    });
    let (sealed, pending) = a
        .client
        .seal_chat(&serde_json::to_vec(&body).unwrap(), &drawn(), now())
        .expect("sealed");
    let (status, bytes) = desk.reach.chat(sealed.clone(), None).await;
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&bytes));
    let (answer, _) = pending
        .open_verified(&bytes, &desk.digest, now())
        .expect("the first sending is answered");
    let v: Value = serde_json::from_slice(&answer.body).unwrap();
    let replayed = v["x0ne"]["step_request"]
        .as_u64()
        .unwrap_or_else(|| panic!("an answer that names no request: {v}"));
    answered.push(Answered {
        who: "A",
        secret: "Sa",
        phase: "sent twice",
        prompt: 11,
        request: replayed,
        text: String::new(),
        tokens: v["usage"]["completion_tokens"].as_u64().unwrap_or(0),
        finish: String::new(),
        took: Duration::ZERO,
    });
    released(&history, replayed, Duration::from_secs(60)).await;
    let before = std::fs::read(&history).expect("the history");
    let refused = up.td.state.e2e.counts.refused_replay.load(SeqCst);
    let (status, bytes) = desk.reach.chat(sealed, None).await;
    assert_eq!(
        status,
        400,
        "the second sending of the same sealed bytes: answered {} bytes",
        bytes.len()
    );
    let said: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    assert_eq!(said["error"], crate::e2e_gateway::REFUSED, "{said}");
    assert_eq!(
        up.td.state.e2e.counts.refused_replay.load(SeqCst),
        refused + 1,
        "the replay memory did not count the second sending"
    );
    tokio::time::sleep(Duration::from_millis(500)).await;
    let after = std::fs::read(&history).expect("the history");
    assert!(
        after == before,
        "the second sending left a line in the history: {}",
        String::from_utf8_lossy(&after[before.len().min(after.len())..])
    );
    println!(
        "MEASURE 4b boot 1 inv 2 replay: request {replayed} answered once; its sealed bytes sent \
         again: 400 {said}, refused_replay {refused} -> {}, the history file the same {} bytes",
        refused + 1,
        before.len()
    );
    let handshakes = up.td.state.stats.handshakes.load(SeqCst) - handshakes;
    let warm = up.warm.clone();
    up.down(what).await;
    First {
        answered,
        warm,
        sa,
        replayed,
        handshakes,
    }
}

/// One caller's timed answers, each from its sending to its last byte read:
/// a whole answer of one token (a whole answer leaves when it is ready: its
/// time is the first token's, the path around it included), a sealed stream
/// to its first frame of text (frames leave at the TD's ticks), and a whole
/// answer of the tokens asked.
#[derive(Debug, Clone)]
struct Timed {
    who: &'static str,
    /// The whole answer of one token.
    first: Duration,
    /// The sealed stream, to its first frame that opened to text.
    frame: Duration,
    whole: Duration,
    tokens: u64,
}

/// `caller`'s question `prompt` as a sealed stream through the relay: the
/// time from its sending to the first frame the SDK opened to text (to its
/// last frame when no frame before the final one carried any).
async fn first_token(desk: &Desk, caller: &Caller, prompt: usize, max_tokens: usize) -> Duration {
    let Reach::Relay(relay) = &desk.reach else {
        panic!("a stream is timed through the relay");
    };
    let body = json!({
        "messages": [{ "role": "user", "content": desk.prompts[prompt] }],
        "max_tokens": max_tokens,
        "stream": true,
    });
    let (request, mut pending) = caller
        .client
        .seal_chat_stream(&serde_json::to_vec(&body).unwrap(), &drawn(), now())
        .unwrap_or_else(|e| panic!("{}: sealing a stream: {e:?}", caller.who));
    let sent = tokio::time::Instant::now();
    let back = relay.chat_stream(request).await;
    assert_eq!(
        (back.status, back.ctype.as_str()),
        (200, x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_RESPONSE),
        "{}: {}",
        caller.who,
        String::from_utf8_lossy(&back.bytes())
    );
    let mut first = None;
    let mut last = sent;
    for (at, frame) in &back.frames {
        let deltas = pending.push(frame).expect("a frame as the TD sealed it");
        if first.is_none() && deltas.iter().any(|d| !d.unverified_text().is_empty()) {
            first = Some(*at - sent);
        }
        last = *at;
    }
    let (answer, _) = pending
        .finish(&desk.digest, now())
        .unwrap_or_else(|e| panic!("{}: the stream's receipt: {e:?}", caller.who));
    assert_eq!(answer.status, 200, "{}: {answer:?}", caller.who);
    first.unwrap_or(last - sent)
}

/// A timed stream's request. A stream names none: the history tells it,
/// and whose it is ([`timed`]).
#[derive(Debug, Clone)]
struct Streamed {
    who: &'static str,
    secret: &'static str,
    phase: &'static str,
    request: u64,
}

/// The requests `records` name.
fn named(records: &[Record]) -> BTreeSet<u64> {
    records
        .iter()
        .flat_map(|r| r.lanes.iter().map(|l| l.request))
        .collect()
}

/// What tells one request's stream from another's in the history: the
/// chunks of its prompt and the rows of its answer, each a line of its own.
fn shape(records: &[Record], request: u64) -> (usize, usize) {
    let lines = |op: Op| {
        records
            .iter()
            .flat_map(|r| r.lanes.iter())
            .filter(|l| l.request == request && l.op == op)
            .count()
    };
    (lines(Op::Prefill), lines(Op::Decode))
}

/// The `count` requests the history names beyond `before`, once each is
/// released, `bound` at most: those of the `count` streams just read to
/// their end, nothing else being sent. More than `count`, or fewer by the
/// bound, fails: a request nobody sent, or a stream the history never saw.
async fn gained(
    history: &Path,
    before: &BTreeSet<u64>,
    count: usize,
    bound: Duration,
    what: &str,
) -> (Vec<Record>, Vec<u64>) {
    let end = tokio::time::Instant::now() + bound;
    loop {
        let records = read_so_far(history).unwrap_or_default();
        let new: Vec<u64> = named(&records).difference(before).copied().collect();
        assert!(
            new.len() <= count,
            "{what}: {count} sent, and the history gained the requests {new:?}"
        );
        let released = |request: &u64| {
            records.iter().any(|r| {
                r.lanes
                    .iter()
                    .any(|l| l.request == *request && l.op == Op::Release)
            })
        };
        if new.len() == count && new.iter().all(released) {
            return (records, new);
        }
        assert!(
            tokio::time::Instant::now() < end,
            "{what}: {count} sent and read to their end, and the history gained {new:?} in {bound:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// The times of `callers`, each alone and then all at once, their whole
/// answers, and the request of each of their streams.
///
/// SECURITY: a stream names no request, so each is tied to
/// its caller by the history itself, and [`judge`] holds it to the key of
/// its caller's secret. Alone, a stream is the one request the history
/// gains while it is the only request sent. Sent at once, the streams are
/// the requests the history gains then, as many as were sent, each told by
/// its shape ([`shape`]) when its caller's stream ran alone: each caller's
/// stream asks one token fewer than the caller's before, so no two have the
/// same rows. Streams the history cannot tell apart fail the test.
async fn timed(
    desk: &Arc<Desk>,
    callers: &[Arc<Caller>],
    run: &Run,
) -> (Vec<Timed>, Vec<Timed>, Vec<Answered>, Vec<Streamed>) {
    let (prompt, max_tokens) = run.timed;
    let history = run.history.as_path();
    let settles = Duration::from_secs(60);
    assert!(max_tokens > callers.len(), "a token fewer a caller");
    let mut joined = Vec::new();
    let mut alone = Vec::new();
    let mut streamed = Vec::new();
    let mut shapes = Vec::new();
    for (i, caller) in callers.iter().enumerate() {
        let who = caller.who;
        let first = desk.ask(caller, "timed alone", prompt, 1, None).await;
        let before = named(&so_far(history));
        let frame = first_token(desk, caller, prompt, max_tokens - i).await;
        let (records, new) = gained(history, &before, 1, settles, who).await;
        shapes.push(shape(&records, new[0]));
        streamed.push(Streamed {
            who,
            secret: caller.secret,
            phase: "timed alone",
            request: new[0],
        });
        let whole = desk
            .ask(caller, "timed alone", prompt, max_tokens, None)
            .await;
        alone.push(Timed {
            who,
            first: first.took,
            frame,
            whole: whole.took,
            tokens: whole.tokens,
        });
        joined.extend([first, whole]);
    }
    let told: BTreeSet<&(usize, usize)> = shapes.iter().collect();
    assert_eq!(
        told.len(),
        callers.len(),
        "the streams of the callers, each alone, have the shapes {shapes:?} (chunks, rows) in \
         the history: sent at once, it could not tell them apart"
    );
    let at_once = |max_tokens: usize| -> Vec<tokio::task::JoinHandle<Answered>> {
        callers
            .iter()
            .flat_map(|caller| {
                send(
                    desk,
                    caller,
                    "timed together",
                    prompt..prompt + 1,
                    max_tokens,
                )
            })
            .collect()
    };
    let firsts = answers(at_once(1)).await;
    let before = named(&so_far(history));
    let streams: Vec<_> = callers
        .iter()
        .enumerate()
        .map(|(i, caller)| {
            let (desk, caller) = (desk.clone(), caller.clone());
            tokio::spawn(async move { first_token(&desk, &caller, prompt, max_tokens - i).await })
        })
        .collect();
    let mut frames = Vec::new();
    for s in streams {
        match s.await {
            Ok(frame) => frames.push(frame),
            Err(e) => std::panic::resume_unwind(e.into_panic()),
        }
    }
    let (records, new) = gained(
        history,
        &before,
        callers.len(),
        settles,
        "the streams sent at once",
    )
    .await;
    for (caller, of_caller) in callers.iter().zip(&shapes) {
        let its: Vec<u64> = new
            .iter()
            .copied()
            .filter(|request| shape(&records, *request) == *of_caller)
            .collect();
        assert_eq!(
            its.len(),
            1,
            "{}'s stream, sent at once with the others: the requests {its:?} have its shape \
             {of_caller:?} among {new:?}",
            caller.who
        );
        streamed.push(Streamed {
            who: caller.who,
            secret: caller.secret,
            phase: "timed together",
            request: its[0],
        });
    }
    let wholes = answers(at_once(max_tokens)).await;
    let together = callers
        .iter()
        .zip(&firsts)
        .zip(frames)
        .zip(&wholes)
        .map(|(((caller, first), frame), whole)| Timed {
            who: caller.who,
            first: first.took,
            frame,
            whole: whole.took,
            tokens: whole.tokens,
        })
        .collect();
    joined.extend(firsts);
    joined.extend(wholes);
    (alone, together, joined, streamed)
}

/// What the second boot hands on.
struct Second {
    answered: Vec<Answered>,
    warm: BTreeSet<u64>,
    /// The request of each timed stream, tied to its caller ([`timed`]).
    streamed: Vec<Streamed>,
    alone: Vec<Timed>,
    together: Vec<Timed>,
    /// The secret A and B hold, sealed again to the third boot.
    s: [u8; 32],
    config: Loaded,
}

/// The second boot, behind a relay of its own: A's secret of the first boot
/// again; then A and B on one secret, C on another and D who seals none,
/// each question alone, then A's and B's at once, and C's and D's once two
/// of those share a step, then all ten at once; then the timed answers of
/// A, B and C.
async fn second_boot(run: &Run, sa: [u8; 32]) -> Second {
    let what = "boot 2";
    let lab = lab_of(run).await;
    let up = Behind::up(run, &lab, what).await;
    let (desk, history) = (up.desk.clone(), run.history.clone());
    let returning = desk.session("A", Some(("Sa", sa))).await;
    let mut answered = answers(send(
        &desk,
        &returning,
        "another relay",
        0..2,
        run.max_tokens,
    ))
    .await;

    let (s, other) = (drawn(), drawn());
    let a = desk.session("A", Some(("S", s))).await;
    let b = desk.session("B", Some(("S", s))).await;
    let c = desk.session("C", Some(("S'", other))).await;
    let d = desk.session("D", None).await;
    let asked = [(&a, 0..3), (&b, 3..6), (&c, 6..9), (&d, 9..10)];
    for (caller, prompts) in &asked {
        for prompt in prompts.clone() {
            answered.push(
                desk.ask(caller, "alone", prompt, run.max_tokens, None)
                    .await,
            );
        }
    }
    for round in 1..=ROUNDS {
        let from = so_far(&history).len();
        let mut together = send(&desk, &a, "together", 0..3, run.max_tokens);
        together.extend(send(&desk, &b, "together", 3..6, run.max_tokens));
        two_at_work(&history, from, Duration::from_secs(120), what, &together).await;
        together.extend(send(&desk, &c, "together", 6..9, run.max_tokens));
        together.extend(send(&desk, &d, "together", 9..10, run.max_tokens));
        let together = answers(together).await;
        let ids = |who: &str| -> Vec<u64> {
            together
                .iter()
                .filter(|a| a.who == who)
                .map(|a| a.request)
                .collect()
        };
        let (ids_a, ids_b, ids_c) = (ids("A"), ids("B"), ids("C"));
        answered.extend(together);
        let records = so_far(&history);
        if sharing(&records, &[&ids_a, &ids_b]).is_some() && sharing(&records, &[&ids_c]).is_some()
        {
            break;
        }
        println!("MEASURE 4b {what}: round {round}: A's with B's, or C's, shared no step");
    }
    let at_once: Vec<_> = asked
        .iter()
        .flat_map(|(caller, prompts)| {
            send(&desk, caller, "at once", prompts.clone(), run.max_tokens)
        })
        .collect();
    answered.extend(answers(at_once).await);

    let (alone, together, joined, streamed) = timed(&desk, &[a, b, c], run).await;
    answered.extend(joined);
    let warm = up.warm.clone();
    let config = up.down(what).await;
    Second {
        answered,
        warm,
        streamed,
        alone,
        together,
        s,
        config,
    }
}

/// What the third boot hands on.
struct Third {
    answered: Vec<Answered>,
    warm: BTreeSet<u64>,
}

/// The third boot: `config`, the second boot's, byte for byte, on a TD
/// booted anew; its TLS accepts a key this test holds in place of the
/// relay's, and the relay's client establishes a session under it, releases
/// a key and waits for the model. A, with the secret `s` of the second
/// boot, asks two questions at once.
async fn third_boot(run: &Run, config: &Loaded, s: [u8; 32]) -> Third {
    let what = "boot 3";
    let began = std::time::Instant::now();
    let lab = lab_of(run).await;
    let carrier = TlsIdentity::generate("carrier").unwrap();
    let td = start_td(
        &lab,
        config.clone(),
        FakeTd::honest(lab.intel.clone(), lab.nvidia.clone(), now()),
        report_of(&run.model),
        None,
        Box::new(|_, _| {}),
        None,
        TdOpts {
            accept_client_spki: Some(carrier.spki_sha256()),
            ..td_opts(run)
        },
    )
    .await;
    assert_eq!(
        td.state.config.bytes, config.bytes,
        "{what}: another config"
    );
    let client = TdClient::new(&carrier, &td.endpoint, config.config.nonce()).unwrap();
    let doc = client
        .attestation()
        .await
        .expect("the attestation document");
    let reference = lab.reference();
    let catalog = crate::registry::Catalog::embedded();
    let exp = crate::remote_verify::Expectations {
        config,
        tls_spki_sha256: client.pinned_spki().unwrap(),
        machine_type: MACHINE,
        reference: &reference,
        catalog_entry: catalog.get(&run.model).unwrap(),
    };
    let check = session_check(&doc, &exp, &lab.anchors()).await;
    client.establish(check).await.expect("a session");
    client.post_key(&drawn()).await.expect("the key is taken");
    let loading = std::time::Instant::now();
    loop {
        let ready = client.ready().await.expect("/v2/ready");
        if ready.ready {
            break;
        }
        assert!(
            ready.state != "failed" && loading.elapsed() < run.load_within,
            "{what}: not ready after {:?}: {}",
            loading.elapsed(),
            ready.state
        );
        let poll = if run.production_tick { 3000 } else { 50 };
        tokio::time::sleep(Duration::from_millis(poll)).await;
    }
    println!(
        "MEASURE 4b {what}: under the test's TLS key, its session established, its model loaded \
         and ready in {:.1} s",
        began.elapsed().as_secs_f64()
    );
    let mut warm = BTreeSet::new();
    for r in so_far(&run.history) {
        warm.extend(r.lanes.iter().map(|l| l.request));
    }
    let desk = Arc::new(Desk {
        reach: Reach::Direct {
            client: Box::new(client),
            quote: unb64(&doc.tdx.quote_b64).expect("the session's quote"),
            sources: crate::remote_verify::CollateralSources {
                pcs_base_url: lab.pcs.base_url.clone(),
                root_crl_url: lab.pcs.root_crl_url.clone(),
                gce_bucket_base_url: lab.bucket.clone(),
            },
        },
        policy: policy_of(&lab),
        digest: report_of(&run.model).digest_hex,
        prompts: run.prompts.clone(),
    });
    let a = desk.session("A", Some(("S", s))).await;
    let mut answered = Vec::new();
    for round in 1..=ROUNDS {
        let of_a = answers(send(&desk, &a, "another boot", 0..2, run.max_tokens)).await;
        let ids = requests(&of_a);
        answered.extend(of_a);
        if sharing(&so_far(&run.history), &[&ids]).is_some() {
            break;
        }
        println!("MEASURE 4b {what}: round {round}: A's two requests shared no step");
    }
    Third { answered, warm }
}

/// A boot on a runtime of its own, `bound` at most; the runtime ends with
/// it, and with it every task that held the TD.
fn in_a_boot<T>(bound: Duration, what: &str, boot: impl std::future::Future<Output = T>) -> T {
    struct Ends(Option<tokio::runtime::Runtime>);
    impl Drop for Ends {
        fn drop(&mut self) {
            if let Some(rt) = self.0.take() {
                rt.shutdown_timeout(Duration::from_secs(30));
            }
        }
    }
    let rt = Ends(Some(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(8)
            .enable_all()
            .build()
            .unwrap(),
    ));
    let done =
        rt.0.as_ref()
            .unwrap()
            .block_on(async { tokio::time::timeout(bound, Box::pin(boot)).await });
    done.unwrap_or_else(|_| panic!("{what}: not done in {bound:?}"))
}

/// The history of boot `n`, once its TD has ended: whole, its stop line
/// read within two minutes of the boot's end, then kept beside the file its
/// next boot empties (`<history>.boot<n>`).
fn kept(history: &Path, n: usize) -> Vec<Record> {
    let end = std::time::Instant::now() + Duration::from_secs(120);
    let records = loop {
        match step_keys::read(history).and_then(|entries| step_keys::whole(&entries)) {
            Ok(records) => break records,
            Err(e) => assert!(
                std::time::Instant::now() < end,
                "boot {n}: its history is not whole two minutes after its end: {e}"
            ),
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let mut name = history.as_os_str().to_owned();
    name.push(format!(".boot{n}"));
    std::fs::rename(history, &name).expect("the history kept");
    println!(
        "MEASURE 4b boot {n}: history whole, {} launches, kept as {}",
        records.len(),
        Path::new(&name).display()
    );
    records
}

/// What the history of a boot says of the answers joined to it.
struct Judged {
    boot: usize,
    records: Vec<Record>,
    /// The key of each secret, by its name.
    keys: BTreeMap<&'static str, String>,
}

/// SECURITY: the history of boot `boot` against its answers.
/// No record holds two keys. Every answer's request is in the history,
/// under one key, derived from a sealed secret; the answers of one secret
/// are under one key and two secrets under two; a request that seals no
/// secret is under a key of its own; no record names the requests of two
/// secrets, nor one without a secret beside another. A timed stream's
/// request (`streamed`: tied to its caller by [`timed`]) is no answer's, is
/// under one key, and that key is its caller's secret's, the one its
/// caller's whole answers are under: a stream keyed as another secret, or
/// a stream of a secret no whole answer shows, fails. Every request the
/// history names is an answer's, such a stream's, or the TD's own warm-up:
/// any other is refused.
fn judge(
    boot: usize,
    records: Vec<Record>,
    answered: &[Answered],
    warm: &BTreeSet<u64>,
    streamed: &[Streamed],
) -> Judged {
    let mut seen: BTreeMap<u64, BTreeSet<&str>> = BTreeMap::new();
    let mut opened_at: BTreeMap<u64, u64> = BTreeMap::new();
    for r in &records {
        let keys: BTreeSet<&str> = r.lanes.iter().map(|l| l.key.as_str()).collect();
        assert!(
            keys.len() <= 1,
            "boot {boot}: record {} holds keys {keys:?}",
            r.seq
        );
        for l in &r.lanes {
            seen.entry(l.request).or_default().insert(l.key.as_str());
            opened_at.entry(l.request).or_insert(r.seq);
        }
    }
    let mut by: BTreeMap<u64, &Answered> = BTreeMap::new();
    let mut keys: BTreeMap<&'static str, String> = BTreeMap::new();
    // The keys of the requests that seal no secret: one each.
    let mut alone: BTreeSet<&str> = BTreeSet::new();
    for a in answered {
        assert!(
            by.insert(a.request, a).is_none(),
            "boot {boot}: two answers name request {}",
            a.request
        );
        let under = seen.get(&a.request).unwrap_or_else(|| {
            panic!(
                "boot {boot}: {}'s request {} ({}) is in no record",
                a.who, a.request, a.phase
            )
        });
        assert_eq!(
            under.len(),
            1,
            "boot {boot}: {}'s request {} under keys {under:?}",
            a.who,
            a.request
        );
        let key = *under.first().unwrap();
        if a.secret == NO_SECRET {
            assert!(
                key.starts_with("alone:") && alone.insert(key),
                "boot {boot}: {}'s request {}, which seals no secret, under {key}",
                a.who,
                a.request
            );
            continue;
        }
        assert!(
            key.starts_with("sealed:"),
            "boot {boot}: {}'s request {} under {key}",
            a.who,
            a.request
        );
        let of_secret = keys.entry(a.secret).or_insert_with(|| key.to_string());
        assert_eq!(
            of_secret.as_str(),
            key,
            "boot {boot}: the secret {} under two keys ({}'s request {}, {})",
            a.secret,
            a.who,
            a.request,
            a.phase
        );
    }
    let distinct: BTreeSet<&String> = keys.values().collect();
    assert_eq!(
        distinct.len(),
        keys.len(),
        "boot {boot}: two secrets under one key: {keys:?}"
    );
    // Each timed stream's request: its caller's secret's key, and no other.
    let mut of_stream: BTreeMap<u64, &Streamed> = BTreeMap::new();
    for s in streamed {
        assert!(
            !by.contains_key(&s.request) && of_stream.insert(s.request, s).is_none(),
            "boot {boot}: {}'s stream ({}) is told as request {}, which another answer or \
             stream is",
            s.who,
            s.phase,
            s.request
        );
        let under = seen.get(&s.request).unwrap_or_else(|| {
            panic!(
                "boot {boot}: {}'s stream ({}), request {}, is in no record",
                s.who, s.phase, s.request
            )
        });
        let of_secret = keys.get(s.secret).unwrap_or_else(|| {
            panic!(
                "boot {boot}: {}'s stream ({}): no whole answer shows the key of its secret {}",
                s.who, s.phase, s.secret
            )
        });
        assert!(
            under.len() == 1 && under.contains(of_secret.as_str()),
            "boot {boot}: {}'s stream ({}), request {}, under {under:?}, not under the key of \
             its secret {}, {of_secret}",
            s.who,
            s.phase,
            s.request,
            s.secret
        );
    }
    for (request, under) in &seen {
        if by.contains_key(request) || of_stream.contains_key(request) {
            continue;
        }
        assert!(
            warm.contains(request),
            "boot {boot}: the history names request {request} (record {}, {under:?}), which no \
             answer named and no stream is",
            opened_at[request]
        );
        assert!(
            under.iter().all(|k| k.starts_with("alone:")),
            "boot {boot}: the warm-up's request {request} under {under:?}"
        );
    }
    for r in &records {
        let secrets: BTreeSet<&str> = r
            .lanes
            .iter()
            .filter_map(|l| {
                by.get(&l.request)
                    .map(|a| a.secret)
                    .or_else(|| of_stream.get(&l.request).map(|s| s.secret))
            })
            .collect();
        assert!(
            secrets.len() <= 1,
            "boot {boot}: record {} names requests of the secrets {secrets:?}",
            r.seq
        );
        let named: BTreeSet<u64> = r.lanes.iter().map(|l| l.request).collect();
        assert!(
            !secrets.contains(NO_SECRET) || named.len() == 1,
            "boot {boot}: record {} names a request without a secret beside another: {named:?}",
            r.seq
        );
    }
    Judged {
        boot,
        records,
        keys,
    }
}

impl Judged {
    /// The first record that names, at work in one step, a request of each
    /// of `groups` (two of it when there is one group: [`sharing`]): the
    /// positive proof that those requests shared a step. Printed with the
    /// requests of each group it names, and as the history file holds it.
    fn shared(&self, invariant: &str, groups: &[(&str, &[u64])]) -> u64 {
        let several = groups.len() > 1;
        let what: Vec<String> = groups
            .iter()
            .map(|(who, _)| {
                if several {
                    format!("a request of {who}")
                } else {
                    format!("two requests of {who}")
                }
            })
            .collect();
        let what = what.join(" and ");
        let ids: Vec<&[u64]> = groups.iter().map(|(_, of)| *of).collect();
        let r = sharing(&self.records, &ids).unwrap_or_else(|| {
            panic!(
                "boot {}: no record names {what} at work in one step, in {ROUNDS} rounds: nothing \
                 is proved",
                self.boot
            )
        });
        let working = at_work(r);
        let named: Vec<String> = groups
            .iter()
            .map(|(who, of)| {
                let held: Vec<u64> = of
                    .iter()
                    .copied()
                    .filter(|id| working.contains(id))
                    .collect();
                format!("{who}'s {held:?}")
            })
            .collect();
        println!(
            "MEASURE 4b boot {} {invariant}: record {} names {what} at work in one step ({}): {}",
            self.boot,
            r.seq,
            named.join(", "),
            serde_json::to_string(&Entry::Launch(r.clone())).unwrap()
        );
        r.seq
    }

    /// The records that name two requests or more at work.
    fn steps_shared(&self) -> usize {
        self.records
            .iter()
            .filter(|r| at_work(r).len() >= 2)
            .count()
    }

    /// The records that name a request of `ids`, at work or not.
    fn naming(&self, ids: &[u64]) -> usize {
        self.records
            .iter()
            .filter(|r| r.lanes.iter().any(|l| ids.contains(&l.request)))
            .count()
    }

    /// The records that name a request of `ids` and one of `others`.
    fn naming_both(&self, ids: &[u64], others: &[u64]) -> usize {
        self.records
            .iter()
            .filter(|r| {
                r.lanes.iter().any(|l| ids.contains(&l.request))
                    && r.lanes.iter().any(|l| others.contains(&l.request))
            })
            .count()
    }
}

/// The requests of `who` in `phase`.
fn of(answered: &[Answered], who: &str, phase: &str) -> Vec<u64> {
    answered
        .iter()
        .filter(|a| a.who == who && a.phase == phase)
        .map(|a| a.request)
        .collect()
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// SECURITY (invariants 1, 1b, 2 and 5, from the callers to the TD's steps): the
/// three boots of this module's head, on `run`'s model, each judged on its
/// history file ([`judge`]) and on the positive proofs printed
/// ([`Judged::shared`]); then, across the boots: one secret under two keys
/// at two boots, whether a relay or a boot changed, and under one key
/// within a boot, whatever the session, the connection and the carrier's
/// header. A group sent at once whose requests shared no step (a busy
/// machine hands them over one after the other) is sent again, [`ROUNDS`]
/// times at most; every answer of every round is judged. A failure is a
/// step that held two secrets, callers of one secret who never shared a
/// step, a key that follows what a carrier writes, a replay that reached
/// the step thread, or one key at two boots.
pub(crate) fn served(run: &Run) {
    assert!(run.prompts.len() >= 12, "twelve questions at least");
    let boot = run.load_within + Duration::from_secs(600);

    let first = in_a_boot(boot, "boot 1", first_boot(run));
    let one = judge(1, kept(&run.history, 1), &first.answered, &first.warm, &[]);
    let (ka, kb) = (one.keys["Sa"].clone(), one.keys["Sb"].clone());
    let of_a = of(&first.answered, "A", "two secrets");
    let of_b = of(&first.answered, "B", "two secrets");
    println!(
        "MEASURE 4b boot 1 inv 1: {} records, each of one key; A's requests {of_a:?} under {ka}, \
         B's {of_b:?} under {kb}; {} records of two requests or more at work",
        one.records.len(),
        one.steps_shared()
    );
    one.shared("inv 1", &[("A", &of_a)]);
    one.shared("inv 1", &[("B", &of_b)]);
    let same: Vec<String> = first
        .answered
        .iter()
        .filter(|a| a.phase != "two secrets" && a.secret == "Sa")
        .map(|a| format!("{} ({})", a.request, a.phase))
        .collect();
    println!(
        "MEASURE 4b boot 1 inv 2: A's secret from another session, with a reference, with another \
         reference and before its replay: requests {} all under {ka}; the TD accepted {} TLS \
         handshakes while it served; the replayed request is {}",
        same.join(", "),
        first.handshakes,
        first.replayed
    );
    assert!(same.len() >= 4, "{same:?}");

    let second = in_a_boot(boot, "boot 2", second_boot(run, first.sa));
    let two = judge(
        2,
        kept(&run.history, 2),
        &second.answered,
        &second.warm,
        &second.streamed,
    );
    let (k2a, ks, kc) = (
        two.keys["Sa"].clone(),
        two.keys["S"].clone(),
        two.keys["S'"].clone(),
    );
    assert_ne!(
        k2a, ka,
        "A's secret under one key at two boots, behind two relays"
    );
    println!(
        "MEASURE 4b boot 2 inv 2 and 5: A's secret of boot 1, behind another relay, at another \
         boot: requests {:?} under {k2a}, not {ka}",
        of(&second.answered, "A", "another relay")
    );
    let (a_together, b_together, c_together) = (
        of(&second.answered, "A", "together"),
        of(&second.answered, "B", "together"),
        of(&second.answered, "C", "together"),
    );
    println!(
        "MEASURE 4b boot 2 inv 1b: {} records, each of one key; A and B (one secret) under {ks}, C \
         under {kc}; {} records of two requests or more at work",
        two.records.len(),
        two.steps_shared()
    );
    two.shared("inv 1b", &[("A", &a_together), ("B", &b_together)]);
    two.shared("inv 1b", &[("C", &c_together)]);
    // C's requests, of every phase, against those of A and B's secret.
    let of_secret = |secret: &str| -> Vec<u64> {
        let whole = second.answered.iter().filter(|a| a.secret == secret);
        let streams = second.streamed.iter().filter(|s| s.secret == secret);
        whole
            .map(|a| a.request)
            .chain(streams.map(|s| s.request))
            .collect()
    };
    let (of_s, of_c) = (of_secret("S"), of_secret("S'"));
    let mixed = two.naming_both(&of_s, &of_c);
    println!(
        "MEASURE 4b boot 2 inv 1b: {} records name a request of A or B's secret ({} requests), {} \
         a request of C's ({} requests), {mixed} one of each",
        two.naming(&of_s),
        of_s.len(),
        two.naming(&of_c),
        of_c.len()
    );
    assert_eq!(mixed, 0, "boot 2: a record names C with A or B");
    // Each answer, together or at once, is its answer alone.
    let alone: BTreeMap<(&str, usize), &Answered> = second
        .answered
        .iter()
        .filter(|a| a.phase == "alone")
        .map(|a| ((a.who, a.prompt), a))
        .collect();
    let mut compared = 0;
    for a in second
        .answered
        .iter()
        .filter(|a| a.phase == "together" || a.phase == "at once")
    {
        let lone = alone[&(a.who, a.prompt)];
        assert_eq!(
            (&a.text, a.tokens, &a.finish),
            (&lone.text, lone.tokens, &lone.finish),
            "boot 2: {}'s question {} ({}) is not its answer alone",
            a.who,
            a.prompt,
            a.phase
        );
        compared += 1;
    }
    println!(
        "MEASURE 4b boot 2 inv 1b: {compared} answers together and at once, each its answer alone"
    );
    assert!(compared >= 20 && compared % 10 == 0, "{compared}");
    let of_d = of_secret(NO_SECRET);
    let keys_of_d: BTreeSet<&str> = two
        .records
        .iter()
        .flat_map(|r| r.lanes.iter())
        .filter(|l| of_d.contains(&l.request))
        .map(|l| l.key.as_str())
        .collect();
    println!(
        "MEASURE 4b boot 2 inv 1b: D seals no secret: requests {of_d:?} under {keys_of_d:?}, a key \
         each; {} records name one of them, none beside another request",
        two.naming(&of_d)
    );
    assert_eq!(keys_of_d.len(), of_d.len());
    let streams: Vec<String> = second
        .streamed
        .iter()
        .map(|s| {
            let key = two
                .records
                .iter()
                .flat_map(|r| r.lanes.iter())
                .find(|l| l.request == s.request)
                .map_or("no key", |l| l.key.as_str());
            format!("{}'s {} ({}) under {key}", s.who, s.request, s.phase)
        })
        .collect();
    println!(
        "MEASURE 4b boot 2 inv 1b: the timed streams, each told from the history and held to its \
         caller's secret's key: {}",
        streams.join("; ")
    );
    assert_eq!(streams.len(), 6);
    for (how, times) in [("alone", &second.alone), ("together", &second.together)] {
        for t in times {
            // The tokens after the first, over the time after the first.
            let after = t.whole.saturating_sub(t.first).as_secs_f64();
            println!(
                "MEASURE 4b times on {}: {} {how}: first token {:.0} ms (a whole answer of one \
                 token), first text frame of a sealed stream {:.0} ms, whole answer of {} tokens \
                 in {:.3} s: {:.1} tokens/s over the whole answer, {:.1} after the first token",
                run.on,
                t.who,
                ms(t.first),
                ms(t.frame),
                t.tokens,
                t.whole.as_secs_f64(),
                t.tokens as f64 / t.whole.as_secs_f64(),
                (t.tokens.saturating_sub(1)) as f64 / after
            );
        }
    }

    let third = in_a_boot(boot, "boot 3", third_boot(run, &second.config, second.s));
    let three = judge(3, kept(&run.history, 3), &third.answered, &third.warm, &[]);
    let k3 = three.keys["S"].clone();
    assert_ne!(k3, ks, "one config, one secret, two boots: one key");
    let again = of(&third.answered, "A", "another boot");
    println!(
        "MEASURE 4b boot 3 inv 5: the config of boot 2 again (sha256 {}), the secret of A and B \
         again: requests {again:?} under {k3}, not {ks}; within boot 2 every request of that \
         secret under {ks}",
        hex(&second.config.sha256)
    );
    three.shared("inv 5", &[("A", &again)]);
}

/// SECURITY (invariants 1, 1b, 2 and 5 on the served path):
/// [`served`] on the stand-in engine of the session batch's tests, eight
/// lanes, its history in a file of this test. The relay, the TD's server,
/// its sealed gateway and the SDK are the shipped ones; the evidence is the
/// lab's. A failure is one of [`served`]'s.
#[test]
fn callers_of_one_secret_share_the_steps_of_a_td_behind_its_relay_and_two_boots_give_two_keys() {
    let dir = tempfile::tempdir().unwrap();
    let history = dir.path().join("step-keys.jsonl");
    let (digest, file) = (report_of(MODEL).digest_hex, history.clone());
    let load: Load = Arc::new(move || {
        let keys = step_keys::StepKeys::to_file(&file)?;
        let model = crate::session_batch::tests::recording_stand_in(
            8,
            64,
            Duration::from_millis(4),
            digest.clone(),
            keys,
        )?;
        Ok(Box::new(model) as Box<dyn LoadedModel>)
    });
    let run = Run {
        on: "the stand-in engine",
        model: MODEL.into(),
        shape: SessionBatch {
            lanes: 8,
            max_ctx: 4096,
            chunk: 512,
            pages: 0,
        },
        load,
        history,
        prompts: (0..12)
            .map(|i| format!("t{} t{} t{} t{}", i + 1, 2 * i + 3, 3 * i + 5, i + 20))
            .collect(),
        max_tokens: 32,
        timed: (4, 32),
        load_within: Duration::from_secs(60),
        production_tick: false,
    };
    let done = std::thread::spawn(move || served(&run));
    let end = std::time::Instant::now() + Duration::from_secs(240);
    while !done.is_finished() {
        assert!(
            std::time::Instant::now() < end,
            "the three boots: not done in 240 s"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    if let Err(e) = done.join() {
        std::panic::resume_unwind(e);
    }
}
