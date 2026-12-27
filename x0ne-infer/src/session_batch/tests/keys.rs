//! The TD side of option A: the step thread's history of
//! launches (`crate::step_keys`, invariant 0), the batch keys derived from
//! sealed secrets in its steps (invariants 1 and 1b), and the sealed path
//! that derives them (invariant 2), over the stand-in engine.

use super::*;
use crate::batch_secret;
use crate::binding::{BindingV2, SessionIdentity};
use crate::cloud_config::hex;
use crate::step_keys::{self, Entry, History, LaneLine, Op, Record, StepKeys};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// 32 bytes of the system's random source.
fn drawn() -> [u8; 32] {
    use std::io::Read;
    let mut b = [0u8; 32];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .expect("/dev/urandom");
    b
}

/// One boot of a TD: its batch key, receipt key and boot nonce drawn now.
fn a_boot() -> (batch_secret::BootKey, BindingV2) {
    let identity = SessionIdentity::generate(drawn(), drawn());
    let key = batch_secret::BootKey::draw().expect("a boot key");
    (key, BindingV2::of(&identity, [0x54; 32], [0x43; 32]))
}

/// The key the TD takes from a sealed body naming `secret` (none: no field).
fn sealed_key(boot: &(batch_secret::BootKey, BindingV2), secret: Option<&[u8; 32]>) -> BatchKey {
    let mut body = json!({ "messages": [{ "role": "user", "content": "t1" }], "x0ne": {} });
    if let Some(s) = secret {
        body["x0ne"]["batch_secret"] = json!(hex(s));
    }
    batch_secret::take(&boot.0, &boot.1, &mut body)
}

/// A line no drawn schedule fills, and no wait it reaches.
fn wide_line() -> Line {
    Line {
        at_most: 1000,
        wait: Duration::from_secs(600),
        reader: Duration::from_secs(600),
    }
}

impl Rig {
    /// [`Rig::with_line`], its step thread recording each launch to `keys`.
    fn recording(fake: Fake, line: Line, keys: StepKeys) -> Self {
        let (seen, scrubs) = (fake.seen.clone(), fake.scrubs.clone());
        let (opens, checked) = (fake.opens.clone(), fake.checked.clone());
        let (entered, began) = (fake.entered.clone(), fake.began.clone());
        let model = SessionBatchModel::over_unbounded_recording(
            Box::new(fake),
            crate::stepped::tests::tokenizer(WORDS),
            Vec::new(),
            "00".repeat(32),
            "cuda:0".into(),
            line,
            keys,
        )
        .unwrap();
        Self {
            model,
            seen,
            scrubs,
            opens,
            checked,
            entered,
            began,
        }
    }
}

/// The history of a rig whose thread has stopped (its model dropped):
/// whole, or the test fails saying how it was cut.
fn whole_of(history: &History, what: &str) -> Vec<Record> {
    step_keys::whole(&history.entries()).unwrap_or_else(|e| panic!("{what}: {e}"))
}

/// The records of an open (one `Open` line) and of a step (none).
fn split(records: &[Record]) -> (Vec<&Record>, Vec<&Record>) {
    records
        .iter()
        .partition(|r| r.lanes.iter().any(|l| l.op == Op::Open))
}

/// SECURITY, invariant 0: a batch that launches nothing has a history of no
/// record and a stop line of 0 launches. A failure is a thread that records
/// what it never launched, or says nothing when it stops.
#[test]
fn a_batch_that_launches_nothing_says_so_at_its_stop() {
    let (keys, history) = StepKeys::memory();
    let rig = Rig::recording(Fake::new(2, 8, 512, 64), wide_line(), keys);
    assert!(history.entries().is_empty(), "a record before any request");
    drop(rig);
    assert_eq!(history.entries(), [Entry::Stop { launches: 0 }]);
    assert!(whole_of(&history, "idle").is_empty());
}

/// SECURITY, invariant 0: every launch of the step thread is one record, in
/// order, numbered from 0, and the thread's count of its launches closes the
/// history at its stop. Each open of the stand-in has its record (one
/// `Open` line, on the lane it opened) and each step its own (the chunk's
/// lane `Prefill`, each row's `Decode`, each release's `Release`); every
/// record has one line per lane that holds a request, with that request
/// and its key, and nothing else. A failure is a launch with no record, a
/// lane held and not named, a lane named that holds nothing, or a record
/// that names another request or another key than its lane holds.
#[test]
fn each_launch_is_one_record_of_the_lanes_that_hold_a_request() {
    within(60 * deep() as u64, "each_launch_is_one_record", || {
        for seed in 0..(4 * deep()) as u64 {
            let mut rng = crate::prop_kit_tests::Rng::new(0xA1_1737_0000 + seed);
            let lanes = rng.between(1, 4);
            let (keys, history) = StepKeys::memory();
            let rig = Rig::recording(Fake::new(lanes, 24, 512, 64), wide_line(), keys);
            let n = rng.between(3, 9);
            let drawn: Vec<(String, usize, usize, Option<usize>, u64)> = (0..n)
                .map(|i| {
                    (
                        prompt_of(seed * 100 + i as u64, rng.between(1, 150)),
                        rng.between(1, 12),
                        rng.below(2),
                        rng.chance(1, 4).then(|| rng.below(6)),
                        rng.below(6) as u64,
                    )
                })
                .collect();
            std::thread::scope(|scope| {
                for (p, max, key, leaves, at) in &drawn {
                    let model = &rig.model;
                    scope.spawn(move || {
                        std::thread::sleep(Duration::from_millis(*at));
                        let mut sink = leaves.map_or_else(Leaves::stays, Leaves::after);
                        let _ = model.generate_turn_as(
                            client(*key),
                            &p.as_str().into(),
                            &params(*max, None),
                            None,
                            &mut sink,
                        );
                    });
                }
            });
            let (opens, steps) = (rig.opens.clone(), rig.seen.clone());
            let entered = rig.entered.clone();
            drop(rig);
            let records = whole_of(&history, &format!("seed {seed}"));
            let (open_records, step_records) = split(&records);
            let opens = opens.lock().unwrap().clone();
            let steps = steps.lock().unwrap().clone();
            assert_eq!(open_records.len(), opens.len(), "seed {seed}: opens");
            assert_eq!(
                step_records.len(),
                entered.load(Ordering::SeqCst),
                "seed {seed}: steps launched"
            );
            assert_eq!(step_records.len(), steps.len(), "seed {seed}: steps run");
            for (r, o) in open_records.iter().zip(&opens) {
                let open: Vec<&LaneLine> = r.lanes.iter().filter(|l| l.op == Op::Open).collect();
                assert_eq!(open.len(), 1, "seed {seed}: record {}", r.seq);
                assert_eq!(open[0].lane, o.0, "seed {seed}: record {}", r.seq);
            }
            for (r, s) in step_records.iter().zip(&steps) {
                let lanes_of = |op: Op| -> Vec<usize> {
                    r.lanes
                        .iter()
                        .filter(|l| l.op == op)
                        .map(|l| l.lane)
                        .collect()
                };
                assert_eq!(
                    lanes_of(Op::Prefill),
                    s.chunk.map(|c| c.0).into_iter().collect::<Vec<_>>(),
                    "seed {seed}: record {}",
                    r.seq
                );
                assert_eq!(
                    lanes_of(Op::Decode),
                    s.rows,
                    "seed {seed}: record {}",
                    r.seq
                );
                assert_eq!(
                    lanes_of(Op::Release),
                    s.released,
                    "seed {seed}: record {}",
                    r.seq
                );
            }
            // The lanes each record names are those its requests hold: a lane
            // is taken by an open, given back by the step that releases it.
            let mut held: BTreeMap<usize, (u64, String)> = BTreeMap::new();
            let mut opened = BTreeSet::new();
            for r in &records {
                let mut lanes: Vec<usize> = r.lanes.iter().map(|l| l.lane).collect();
                lanes.dedup();
                assert_eq!(
                    lanes.len(),
                    r.lanes.len(),
                    "seed {seed}: a lane twice in {}",
                    r.seq
                );
                assert!(
                    lanes.windows(2).all(|w| w[0] < w[1]),
                    "seed {seed}: lane order"
                );
                let mut expected = held.clone();
                for l in r.lanes.iter().filter(|l| l.op == Op::Open) {
                    assert!(
                        !held.contains_key(&l.lane),
                        "seed {seed}: lane {} opened held",
                        l.lane
                    );
                    assert!(
                        opened.insert(l.request),
                        "seed {seed}: request {} opened twice",
                        l.request
                    );
                    expected.insert(l.lane, (l.request, l.key.clone()));
                }
                let named: BTreeMap<usize, (u64, String)> = r
                    .lanes
                    .iter()
                    .map(|l| (l.lane, (l.request, l.key.clone())))
                    .collect();
                assert_eq!(named, expected, "seed {seed}: record {}", r.seq);
                held = expected;
                for l in r.lanes.iter().filter(|l| l.op == Op::Release) {
                    held.remove(&l.lane);
                }
            }
            assert!(
                held.is_empty(),
                "seed {seed}: lanes never released: {held:?}"
            );
            assert_eq!(opened.len(), opens.len(), "seed {seed}");
            let wanted: BTreeSet<String> =
                (0..2).map(|k| step_keys::key_text(&client(k))).collect();
            for r in &records {
                for l in &r.lanes {
                    assert!(wanted.contains(&l.key), "seed {seed}: key {}", l.key);
                }
            }
        }
    });
}

/// SECURITY, invariant 0, read from another process: the history the
/// thread writes to a file is read by `cat` while the thread runs, one
/// whole JSON line per launch so far, numbered from 0; the stop line comes
/// when the thread stops, and nothing was lost between. A failure is a line
/// held in a buffer the reader cannot see, or a history the stop cuts.
#[test]
fn the_history_file_is_read_by_another_process_while_the_thread_runs() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("step-keys.jsonl");
    let keys = StepKeys::to_file(&path).unwrap();
    let rig = Rig::recording(Fake::new(2, 8, 512, 64), wide_line(), keys);
    let done = rig
        .model
        .generate_turn_as(
            client(0),
            &prompt_of(3, 70).as_str().into(),
            &params(3, None),
            None,
            &mut NoSink,
        )
        .unwrap();
    assert_eq!(done.completion_tokens, 3);
    let read = || -> Vec<Entry> {
        let out = std::process::Command::new("cat")
            .arg(&path)
            .output()
            .unwrap();
        assert!(out.status.success());
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(
            text.is_empty() || text.ends_with('\n'),
            "a line cut: {text:?}"
        );
        text.lines()
            .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{l}: {e}")))
            .collect()
    };
    let running = read();
    let so_far = step_keys::so_far(&running).unwrap_or_else(|e| panic!("{e}"));
    // An open, two chunks, two rows, the release.
    assert_eq!(so_far.len(), 6, "{so_far:?}");
    let last = so_far.last().unwrap();
    assert_eq!(
        last.lanes.iter().map(|l| l.op).collect::<Vec<_>>(),
        [Op::Release]
    );
    assert_eq!(step_keys::read(&path).unwrap(), running);
    drop(rig);
    let stopped = read();
    assert_eq!(
        step_keys::whole(&stopped).unwrap_or_else(|e| panic!("{e}")),
        so_far
    );
    assert_eq!(stopped.last(), Some(&Entry::Stop { launches: 6 }));
}

/// Who sent each request of a drawn schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Caller {
    /// Two accounts that hold one secret S.
    A,
    B,
    /// Another secret, S'.
    C,
    /// No secret.
    D,
}

/// SECURITY, invariants 1 and 1b at the TD: requests whose keys the TD
/// derived from sealed secrets, A and B holding S, C holding S', D none,
/// over drawn schedules and a group sent at once. Every record of the
/// history holds one key; the steps' requests, named through the stand-in's
/// own view of each lane, never put C or D beside another caller; A and B
/// do share steps, and the test says in which record; and some decode or
/// prefill record names two requests of one secret, without which nothing
/// is proved. Each answer is its answer alone. A failure is two secrets in
/// one step, a request without a secret beside another, or a batch that
/// never groups the holders of one secret.
#[test]
fn two_secrets_never_share_a_step_and_the_holders_of_one_do() {
    within(
        240 * deep() as u64,
        "two_secrets_never_share_a_step",
        || {
            let boot = a_boot();
            let (s, other) = (drawn(), drawn());
            let key_of = |c: Caller| match c {
                Caller::A | Caller::B => sealed_key(&boot, Some(&s)),
                Caller::C => sealed_key(&boot, Some(&other)),
                Caller::D => sealed_key(&boot, None),
            };
            let shared = step_keys::key_text(&key_of(Caller::A));
            assert_eq!(shared, step_keys::key_text(&key_of(Caller::B)));
            let mut a_with_b = Vec::new();
            let mut two_of_one = 0usize;
            for seed in 0..(1 + 12 * deep()) as u64 {
                let mut rng = crate::prop_kit_tests::Rng::new(0xA1_1737_1000 + seed);
                // Seed 0: A, B, A, B sent at once, one chunk each, room for all.
                let together = seed == 0;
                let lanes = if together { 4 } else { rng.between(1, 6) };
                let pages = if together { 24 } else { rng.between(4, 24) };
                let mut fake = Fake::new(lanes, pages, 512, 64);
                fake.delay = Duration::from_millis(2);
                let (keys, history) = StepKeys::memory();
                let rig = Rig::recording(fake, wide_line(), keys);
                let n = if together { 4 } else { rng.between(4, 12) };
                let schedule: Vec<(Caller, String, usize, Option<usize>, u64)> = (0..n)
                    .map(|i| {
                        let caller = if together {
                            [Caller::A, Caller::B][i % 2]
                        } else {
                            [Caller::A, Caller::B, Caller::C, Caller::D][rng.below(4)]
                        };
                        let len = if together { 20 } else { rng.between(1, 140) };
                        let max = if together { 16 } else { rng.between(1, 20) };
                        let leaves = (!together && rng.chance(1, 5)).then(|| rng.below(8));
                        let at = if together { 0 } else { rng.below(10) as u64 };
                        (
                            caller,
                            prompt_of(seed * 1000 + i as u64, len),
                            max,
                            leaves,
                            at,
                        )
                    })
                    .collect();
                let tokenizer = crate::stepped::tests::tokenizer(WORDS);
                let mut whose = HashMap::new();
                for (caller, p, ..) in &schedule {
                    let ids = crate::prompt::encode(&tokenizer, &p.as_str().into()).unwrap();
                    whose.insert(ids[..ids.len().min(64)].to_vec(), *caller);
                }
                // Each request alone first, its own key: what it must answer beside others.
                let alone: Vec<Vec<u32>> = schedule
                    .iter()
                    .map(|(_, p, max, _, _)| {
                        rig.model
                            .generate_ids(
                                BatchKey::alone(),
                                &p.as_str().into(),
                                &params(*max, None),
                                &mut NoSink,
                            )
                            .unwrap()
                            .1
                    })
                    .collect();
                let before = history.entries().len();
                let got: Vec<anyhow::Result<(Completion, Vec<u32>)>> =
                    std::thread::scope(|scope| {
                        let runs: Vec<_> = schedule
                            .iter()
                            .map(|(caller, p, max, leaves, at)| {
                                let (model, key) = (&rig.model, key_of(*caller));
                                scope.spawn(move || {
                                    std::thread::sleep(Duration::from_millis(*at));
                                    let mut sink = leaves.map_or_else(Leaves::stays, Leaves::after);
                                    model.generate_ids(
                                        key,
                                        &p.as_str().into(),
                                        &params(*max, None),
                                        &mut sink,
                                    )
                                })
                            })
                            .collect();
                        runs.into_iter().map(|r| r.join().unwrap()).collect()
                    });
                for (i, r) in got.iter().enumerate() {
                    match r {
                        Ok((_, ids)) => {
                            assert_eq!(ids, &alone[i], "seed {seed}: request {i} beside others")
                        }
                        Err(e) => assert!(
                            schedule[i].3.is_some() && e.downcast_ref::<Cancelled>().is_some(),
                            "seed {seed}: request {i}: {e:#}"
                        ),
                    }
                }
                let steps = rig.steps();
                drop(rig);
                let records = whole_of(&history, &format!("seed {seed}"));
                for r in &records {
                    let keys: BTreeSet<&str> = r.lanes.iter().map(|l| l.key.as_str()).collect();
                    assert!(
                        keys.len() <= 1,
                        "seed {seed}: record {} holds keys {keys:?}",
                        r.seq
                    );
                }
                // The steps of the group, named through the stand-in's view of each lane.
                let (_, step_records) = split(&records);
                assert_eq!(step_records.len(), steps.len(), "seed {seed}");
                for (r, step) in step_records
                    .iter()
                    .zip(&steps)
                    .filter(|(r, _)| r.seq as usize >= before)
                {
                    let working: Vec<&LaneLine> = r
                        .lanes
                        .iter()
                        .filter(|l| matches!(l.op, Op::Decode | Op::Prefill))
                        .collect();
                    let callers: BTreeSet<Caller> = working
                        .iter()
                        .filter_map(|l| step.holding[l.lane].as_ref().map(|who| whose[who]))
                        .collect();
                    assert!(
                        callers.iter().all(|c| matches!(c, Caller::A | Caller::B))
                            || callers.len() <= 1,
                        "seed {seed}: record {} holds callers {callers:?}",
                        r.seq
                    );
                    let requests: BTreeSet<u64> = working.iter().map(|l| l.request).collect();
                    if requests.len() >= 2 && working.iter().all(|l| l.key == shared) {
                        two_of_one += 1;
                        if callers.contains(&Caller::A) && callers.contains(&Caller::B) {
                            a_with_b.push((seed, r.seq, requests));
                        }
                    }
                }
            }
            assert!(two_of_one > 0, "no record named two requests of one secret");
            let (seed, seq, requests) = a_with_b
                .first()
                .expect("A and B, one secret, never shared a step");
            println!(
            "MEASURE keys: {two_of_one} records of two requests or more of one secret; A and B \
             shared {} records, the first seed {seed} record {seq} (requests {requests:?})",
            a_with_b.len()
        );
        },
    );
}

/// SECURITY, invariant 2 at the TD: on a gateway that batches by secret, the
/// key of a sealed request is the one its sealed body names, derived under
/// this boot: one secret sealed in two fresh envelopes, one of them carried
/// with a reference header, is one key in the history; another secret is
/// another key; no secret, a key of its own. The same sealed bytes sent
/// again are refused before the service (400 `sealed request refused`,
/// `refused_replay` + 1) and leave no line in the history. The sealed
/// answers hold neither the secret nor the key. On a gateway that does not
/// batch by secret (every served TD of this stage) a body that names one is
/// refused by the chat validator, inside its sealed answer, with nothing
/// launched. A failure is a key a carrier can move, a replay that reaches
/// the step thread, or a secret that leaves the TD.
#[test]
fn one_secret_sealed_twice_is_one_key_and_a_replay_leaves_no_line() {
    on_a_runtime(120, sealed_keys());
}

async fn sealed_keys() {
    use crate::e2e_gateway::{E2e, REFUSED};
    use x0ne_sdk::ohttp;
    let now = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
    };
    let (keys, history) = StepKeys::memory();
    let Rig { model, .. } = Rig::recording(Fake::new(4, 16, 512, 64), Line::of(4), keys);
    let served = model.model_digest_hex();
    let identity = SessionIdentity::generate(drawn(), drawn());
    let config = crate::cloud_config::CloudConfig::new(
        "qwen3:0.6b",
        [0x52; 32],
        [0x43; 32],
        now() + 3600,
        "cpu",
        443,
        64,
    )
    .to_loaded()
    .unwrap();
    let boot = BindingV2::of(&identity, [0x54; 32], config.sha256);
    let state = Arc::new(crate::server::ServerState {
        raw_evidence: crate::server::RawEvidence::default(),
        proof: crate::server::tests::proof(),
        identity,
        model: Box::new(model),
        max_completion_tokens: 64,
        lease: crate::server::tests::short_tick_lease(),
        salt_source: Box::new(|| [3u8; 32]),
        challenge_source: crate::server::tests::challenge_fixture(),
    });
    let batching = E2e::from_seed(&drawn(), boot, &config.bytes)
        .unwrap()
        .batching_by_secret()
        .expect("a boot key");
    let plain = E2e::from_seed(&drawn(), boot, &config.bytes).unwrap();
    let seal = |e2e: &E2e, body: &Value| {
        let config = ohttp::KeyConfig::parse(&e2e.key_config()).unwrap();
        let inner = x0ne_sdk::e2e::chat_request(&serde_json::to_vec(body).unwrap(), now()).unwrap();
        ohttp::encapsulate_request(&config, &inner, &drawn()).unwrap()
    };
    let ask = |e2e: &'static E2e, sealed: Vec<u8>, reference: Option<[u8; 32]>| {
        let (state, served) = (state.clone(), served.clone());
        async move {
            let r = crate::e2e_gateway::answer(
                e2e,
                state,
                None,
                &sealed,
                &served,
                drawn()[..ohttp::RESPONSE_NONCE_LEN].try_into().unwrap(),
                now(),
                tokio::time::Instant::now(),
                reference,
            )
            .await;
            let status = r.status();
            (
                status,
                axum::body::to_bytes(r.into_body(), 8 << 20)
                    .await
                    .unwrap()
                    .to_vec(),
            )
        }
    };
    let batching: &'static E2e = Box::leak(Box::new(batching));
    let plain: &'static E2e = Box::leak(Box::new(plain));
    let body = |words: &str, secret: Option<&[u8; 32]>| {
        let mut b = json!({
            "messages": [{ "role": "user", "content": words }],
            "max_tokens": 3,
            "x0ne": {},
        });
        if let Some(s) = secret {
            b["x0ne"]["batch_secret"] = json!(hex(s));
        }
        b
    };
    let contains = |hay: &[u8], needle: &[u8]| hay.windows(needle.len()).any(|w| w == needle);
    let (s, other) = (drawn(), drawn());
    // What a caller can compute from its secret and the published binding:
    // the hash of the separator, the binding's fields and the secret.
    let outside = |secret: &[u8; 32]| {
        use sha2::Digest as _;
        let mut h = sha2::Sha256::new();
        h.update(batch_secret::DOMAIN);
        for field in [
            boot.session_nonce,
            boot.session_pubkey,
            boot.tls_spki_sha256,
            boot.config_sha256,
        ] {
            h.update(field);
        }
        h.update(secret);
        step_keys::key_text(&BatchKey::Sealed(h.finalize().into()))
    };
    // The requests opened so far, in order, each with its key.
    let opened = || -> Vec<(u64, String)> {
        step_keys::so_far(&history.entries())
            .unwrap_or_else(|e| panic!("{e}"))
            .iter()
            .flat_map(|r| r.lanes.iter().filter(|l| l.op == Op::Open))
            .map(|l| (l.request, l.key.clone()))
            .collect()
    };
    let (one, one_pending) = seal(batching, &body("t1 t2 t3", Some(&s)));
    let cases = [
        ((one.clone(), one_pending), None),
        (seal(batching, &body("t4 t5", Some(&s))), Some([0x3c; 32])),
        (seal(batching, &body("t6", Some(&other))), None),
        (seal(batching, &body("t7 t8", None)), None),
    ];
    let mut answers = Vec::new();
    for (n, ((sealed, pending), reference)) in cases.into_iter().enumerate() {
        let (status, bytes) = ask(batching, sealed, reference).await;
        assert_eq!(
            status,
            200,
            "request {n}: {}",
            String::from_utf8_lossy(&bytes)
        );
        let answer = pending.decapsulate(&bytes).unwrap();
        assert!(contains(&answer, b"choices"), "request {n} not answered");
        answers.push(answer);
        assert_eq!(opened().len(), n + 1, "request {n} not served");
    }
    let keys: Vec<String> = opened().into_iter().map(|(_, k)| k).collect();
    assert!(keys[0].starts_with("sealed:"), "{}", keys[0]);
    assert_eq!(keys[1], keys[0], "a carrier's header moved the key");
    assert!(keys[2].starts_with("sealed:"), "{}", keys[2]);
    assert_ne!(keys[2], keys[0]);
    assert!(keys[3].starts_with("alone:"), "{}", keys[3]);
    // The TD's keys are not what a caller computes outside it.
    assert_ne!(keys[0], outside(&s), "the key is computed outside the TD");
    assert_ne!(
        keys[2],
        outside(&other),
        "the key is computed outside the TD"
    );
    // No answer holds a secret or a key.
    let key_hex = keys[0].trim_start_matches("sealed:");
    let key_bytes = crate::cloud_config::unhex32(key_hex).unwrap();
    for (n, answer) in answers.iter().enumerate() {
        for (what, needle) in [
            ("the secret", &s[..]),
            ("the secret's text", hex(&s).as_bytes()),
            ("the key", &key_bytes[..]),
            ("the key's text", key_hex.as_bytes()),
        ] {
            assert!(
                !contains(answer, needle),
                "request {n}: its answer holds {what}"
            );
        }
    }
    // The same bytes again: refused unopened, nothing launched.
    let entries = history.entries();
    let replays = batching.counts.refused_replay.load(Ordering::SeqCst);
    let (status, bytes) = ask(batching, one, None).await;
    assert_eq!(status, 400);
    assert_eq!(
        bytes,
        serde_json::to_vec(&json!({ "error": REFUSED })).unwrap()
    );
    assert_eq!(
        batching.counts.refused_replay.load(Ordering::SeqCst),
        replays + 1
    );
    assert_eq!(history.entries(), entries, "the replay left a line");
    // A gateway that does not batch by secret: the validator refuses the field.
    let (sealed, pending) = seal(plain, &body("t9", Some(&s)));
    let (status, bytes) = ask(plain, sealed, None).await;
    assert_eq!(status, 200);
    let answer = pending.decapsulate(&bytes).unwrap();
    assert!(
        contains(&answer, b"x0ne.batch_secret"),
        "{}",
        String::from_utf8_lossy(&answer)
    );
    assert!(
        !contains(&answer, hex(&s).as_bytes()),
        "the refusal quotes the secret"
    );
    assert_eq!(history.entries(), entries, "a refused request was launched");
}

/// The variable that makes a run of the test below the TD of its parent:
/// the directory the two processes share.
const TD_CHILD: &str = "X0NE_STEP_KEYS_TD_CHILD";

/// Every sealed answer of the cross-process test.
const ANSWERS: usize = 8;

/// The seconds a process of the cross-process test waits for the other.
const WAIT_SECS: u64 = 90;

/// SECURITY (invariants 0 and 1, across processes): in a
/// build with the hook, a sealed answer of a recording batch names its
/// request (`x0ne.step_request`, the `request` of the history's lines),
/// and a process other than the TD's joins each answer to the history file
/// the TD's step thread writes. The TD runs in a child process (this test
/// binary, `TD_CHILD`), its history in the file `step_keys::ENV` names;
/// this process seals four requests of caller A (secret S) and four of
/// caller B (secret S'), sends A's at once, then B's at once while A's
/// hold the batch (`ask_by_caller`), and reads each answer's request, its
/// receipt checked as a caller's SDK checks it. Then, from the file alone,
/// while the TD runs and after its stop: the history is whole; each
/// answer's request was opened under one key; A's under one, B's under
/// another; no record holds two keys; and, for each caller, some prefill
/// or decode record names two of its requests, without which nothing is
/// proved. A failure is an answer joined to no request, or to another
/// caller's key, or a history another process cannot read.
#[test]
fn answers_name_their_request_and_another_process_joins_them_to_the_history() {
    if let Some(dir) = std::env::var_os(TD_CHILD) {
        return td_child(std::path::Path::new(&dir));
    }
    let dir = tempfile::tempdir().unwrap();
    let history = dir.path().join("step-keys.jsonl");
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "session_batch::tests::keys::answers_name_their_request_and_another_process_joins_them_to_the_history",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(TD_CHILD, dir.path())
        .env(step_keys::ENV, &history)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // The child's end, whatever this test does: killed by its PID if this
    // test fails before it stops it.
    struct Td(Option<std::process::Child>);
    impl Drop for Td {
        fn drop(&mut self) {
            if let Some(mut c) = self.0.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }
    let mut td = Td(Some(child));
    let addr = waited_for(&dir.path().join("addr"), &mut td.0);
    let key_config = std::fs::read(dir.path().join("key_config")).unwrap();
    let receipt_key: [u8; 32] = std::fs::read(dir.path().join("receipt_key"))
        .unwrap()
        .try_into()
        .expect("the TD's receipt key");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    let answered: Vec<(char, u64)> = rt.block_on(async {
        tokio::time::timeout(
            Duration::from_secs(WAIT_SECS),
            ask_by_caller(&addr, &key_config, receipt_key, &history),
        )
        .await
        .expect("the answers within the wait")
    });
    // The history so far, read from the file while the TD runs.
    let running = step_keys::so_far(&step_keys::read(&history).unwrap())
        .unwrap_or_else(|e| panic!("the history while the TD runs: {e}"));
    let opened_so_far: BTreeSet<u64> = running
        .iter()
        .flat_map(|r| r.lanes.iter().filter(|l| l.op == Op::Open))
        .map(|l| l.request)
        .collect();
    for (who, id) in &answered {
        assert!(
            opened_so_far.contains(id),
            "{who}'s request {id} answered and not opened in the history"
        );
    }
    std::fs::write(dir.path().join("stop"), b"").unwrap();
    let mut child = td.0.take().unwrap();
    let ended = wait_child(&mut child);
    let mut err = String::new();
    if let Some(mut e) = child.stderr.take() {
        use std::io::Read as _;
        let _ = e.read_to_string(&mut err);
    }
    assert!(ended.success(), "the TD's process: {ended:?}\n{err}");
    let records = step_keys::whole(&step_keys::read(&history).unwrap())
        .unwrap_or_else(|e| panic!("the history after the TD's stop: {e}"));
    let mut key_of: HashMap<u64, BTreeSet<String>> = HashMap::new();
    for r in &records {
        let keys: BTreeSet<&str> = r.lanes.iter().map(|l| l.key.as_str()).collect();
        assert!(keys.len() <= 1, "record {} holds keys {keys:?}", r.seq);
        for l in &r.lanes {
            key_of.entry(l.request).or_default().insert(l.key.clone());
        }
    }
    let caller_of: HashMap<u64, char> = answered.iter().map(|(c, id)| (*id, *c)).collect();
    assert_eq!(caller_of.len(), ANSWERS, "two answers named one request");
    let mut by_caller: BTreeMap<char, BTreeSet<String>> = BTreeMap::new();
    for (who, id) in &answered {
        let keys = key_of
            .get(id)
            .unwrap_or_else(|| panic!("{who}'s request {id} is in no record"));
        assert_eq!(keys.len(), 1, "{who}'s request {id} under keys {keys:?}");
        by_caller
            .entry(*who)
            .or_default()
            .extend(keys.iter().cloned());
    }
    let (a, b) = (&by_caller[&'A'], &by_caller[&'B']);
    assert_eq!(a.len(), 1, "A's requests under keys {a:?}");
    assert_eq!(b.len(), 1, "B's requests under keys {b:?}");
    assert_ne!(a, b, "A and B, two secrets, under one key");
    assert!(
        a.iter().chain(b).all(|k| k.starts_with("sealed:")),
        "{a:?} {b:?}"
    );
    // Every line names a request this process sent.
    for r in &records {
        for l in &r.lanes {
            assert!(
                caller_of.contains_key(&l.request),
                "record {} names request {}, which nobody sent",
                r.seq,
                l.request
            );
        }
    }
    let shared: Vec<(u64, char)> = at_work_together(&records)
        .into_iter()
        .filter_map(|(seq, working)| {
            let callers: BTreeSet<char> = working.iter().map(|id| caller_of[id]).collect();
            (callers.len() == 1).then(|| (seq, *callers.first().unwrap()))
        })
        .collect();
    let (seq, who) = shared
        .first()
        .expect("no record named two requests of one caller");
    for caller in ['A', 'B'] {
        assert!(
            shared.iter().any(|(_, c)| *c == caller),
            "no record named two requests of {caller}"
        );
    }
    println!(
        "MEASURE cross-process: {} answers joined to {} records; {} records of two requests or \
         more of one caller, the first record {seq} ({who})",
        answered.len(),
        records.len(),
        shared.len()
    );
}

/// The contents of `path`, once the child has written it, within
/// [`WAIT_SECS`]; a child that ended first fails the test with its words.
fn waited_for(path: &std::path::Path, child: &mut Option<std::process::Child>) -> String {
    let bound = Instant::now() + Duration::from_secs(WAIT_SECS);
    loop {
        if let Ok(text) = std::fs::read_to_string(path) {
            if !text.is_empty() {
                return text;
            }
        }
        if let Some(c) = child.as_mut() {
            if let Ok(Some(status)) = c.try_wait() {
                let mut err = String::new();
                if let Some(mut e) = c.stderr.take() {
                    use std::io::Read as _;
                    let _ = e.read_to_string(&mut err);
                }
                panic!("the TD's process ended first: {status:?}\n{err}");
            }
        }
        assert!(
            Instant::now() < bound,
            "{}: not after {WAIT_SECS} s",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The child's exit, within [`WAIT_SECS`].
fn wait_child(child: &mut std::process::Child) -> std::process::ExitStatus {
    let bound = Instant::now() + Duration::from_secs(WAIT_SECS);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        assert!(
            Instant::now() < bound,
            "the TD's process: not ended after {WAIT_SECS} s"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The records of the history file `path` as another process reads them
/// while the TD runs, when the file reads whole so far.
fn read_so_far(path: &std::path::Path) -> Option<Vec<Record>> {
    step_keys::so_far(&step_keys::read(path).ok()?).ok()
}

/// The records that name two requests or more at work (a chunk of a
/// prompt, a row), each with those requests.
fn at_work_together(records: &[Record]) -> Vec<(u64, BTreeSet<u64>)> {
    records
        .iter()
        .filter_map(|r| {
            let working: BTreeSet<u64> = r
                .lanes
                .iter()
                .filter(|l| matches!(l.op, Op::Decode | Op::Prefill))
                .map(|l| l.request)
                .collect();
            (working.len() >= 2).then_some((r.seq, working))
        })
        .collect()
}

/// A's four requests then B's four, sealed to the TD at `addr` under
/// `key_config`: each one's caller and the request its answer names, each
/// answer's receipt checked under `receipt_key` as a caller's SDK checks
/// it. A's four are sent at once; B's four at once too, as soon as the
/// history file at `history`, read from this process, shows two of A's
/// requests at work in one step: B's reach a batch that A's hold, wait in
/// its line for it to drain, then share its steps. Sent all eight at once,
/// the order they reach the line in is anyone's: a request of the other
/// secret at the head of the line holds back those behind it, of the
/// batch's secret too, and requests that come one A, one B, each run alone.
async fn ask_by_caller(
    addr: &str,
    key_config: &[u8],
    receipt_key: [u8; 32],
    history: &std::path::Path,
) -> Vec<(char, u64)> {
    use x0ne_sdk::ohttp;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let config = ohttp::KeyConfig::parse(key_config).unwrap();
    let http = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut sent = Vec::new();
    for (g, who) in ['A', 'B'].into_iter().enumerate() {
        let secret = drawn();
        for n in 0..ANSWERS / 2 {
            let n = g * ANSWERS / 2 + n;
            let body = json!({
                "messages": [{ "role": "user", "content": format!("t{} t{} t{}", n, n + 1, n + 2) }],
                "max_tokens": 32,
                "x0ne": { "batch_secret": hex(&secret) },
            });
            let inner =
                x0ne_sdk::e2e::chat_request(&serde_json::to_vec(&body).unwrap(), now).unwrap();
            let (sealed, pending) = ohttp::encapsulate_request(&config, &inner, &drawn()).unwrap();
            let (http, url) = (http.clone(), format!("http://{addr}/v2/e2e/chat"));
            sent.push(tokio::spawn(async move {
                let r = http.post(url).body(sealed).send().await.unwrap();
                let status = r.status().as_u16();
                let bytes = r.bytes().await.unwrap();
                assert_eq!(status, 200, "{who}: {}", String::from_utf8_lossy(&bytes));
                let answer = pending.decapsulate(&bytes).unwrap();
                let inner = x0ne_sdk::bhttp::Response::decode(&answer).unwrap();
                assert_eq!(
                    inner.status,
                    200,
                    "{who}: {}",
                    String::from_utf8_lossy(&inner.content)
                );
                // The request it names leaves the receipt what it was.
                x0ne_sdk::receipt::check_answer(&inner.content, &receipt_key, None)
                    .unwrap_or_else(|e| panic!("{who}: the answer's receipt: {e}"));
                let v: Value = serde_json::from_slice(&inner.content).unwrap();
                let id = v["x0ne"]["step_request"]
                    .as_u64()
                    .unwrap_or_else(|| panic!("{who}: an answer that names no request: {v}"));
                (who, id)
            }));
        }
        if who == 'A' {
            // Bounded by the caller's timeout.
            while read_so_far(history).is_none_or(|r| at_work_together(&r).is_empty()) {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        }
    }
    let mut answered = Vec::new();
    for s in sent {
        answered.push(s.await.unwrap());
    }
    answered
}

/// The TD of the cross-process test, in its own process: a recording batch
/// over the stand-in, its history in the file `step_keys::ENV` names, on
/// four lanes, behind the sealed route of a gateway that batches by
/// secret; its address and key config written to `dir`, served until the
/// parent writes `dir/stop`, then its model dropped: its thread writes the
/// count of its launches.
fn td_child(dir: &std::path::Path) {
    use crate::e2e_gateway::E2e;
    let dir = dir.to_path_buf();
    on_a_runtime(2 * WAIT_SECS, async move {
        let keys = StepKeys::from_env()
            .unwrap()
            .expect("the parent names the history");
        let mut fake = Fake::new(4, 32, 512, 64);
        // Each request's 32 steps outlast the sends of its group.
        fake.delay = Duration::from_millis(4);
        let Rig { model, .. } = Rig::recording(fake, Line::of(4), keys);
        let served = model.model_digest_hex();
        let identity = SessionIdentity::generate(drawn(), drawn());
        let config = crate::cloud_config::CloudConfig::new(
            "qwen3:0.6b",
            [0x52; 32],
            [0x43; 32],
            4_000_000_000,
            "cpu",
            443,
            64,
        )
        .to_loaded()
        .unwrap();
        let boot = BindingV2::of(&identity, [0x54; 32], config.sha256);
        let state = Arc::new(crate::server::ServerState {
            raw_evidence: crate::server::RawEvidence::default(),
            proof: crate::server::tests::proof(),
            identity,
            model: Box::new(model),
            max_completion_tokens: 64,
            lease: crate::server::tests::short_tick_lease().with_lanes(4),
            salt_source: Box::new(|| [3u8; 32]),
            challenge_source: crate::server::tests::challenge_fixture(),
        });
        let e2e: &'static E2e = Box::leak(Box::new(
            E2e::from_seed(&drawn(), boot, &config.bytes)
                .unwrap()
                .batching_by_secret()
                .expect("a boot key"),
        ));
        std::fs::write(dir.join("key_config"), e2e.key_config()).unwrap();
        std::fs::write(
            dir.join("receipt_key"),
            state.identity.public_key().to_bytes(),
        )
        .unwrap();
        let (served_state, served_name) = (state.clone(), served.clone());
        let app = axum::Router::new().route(
            "/v2/e2e/chat",
            axum::routing::post(move |body: axum::body::Bytes| {
                let (state, served) = (served_state.clone(), served_name.clone());
                async move {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_secs();
                    crate::e2e_gateway::answer(
                        e2e,
                        state,
                        None,
                        &body,
                        &served,
                        drawn()[..x0ne_sdk::ohttp::RESPONSE_NONCE_LEN]
                            .try_into()
                            .unwrap(),
                        now,
                        tokio::time::Instant::now(),
                        None,
                    )
                    .await
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        // Whole when the parent reads it: written aside, then renamed.
        std::fs::write(dir.join("addr.part"), &addr).unwrap();
        std::fs::rename(dir.join("addr.part"), dir.join("addr")).unwrap();
        let bound = Instant::now() + Duration::from_secs(WAIT_SECS);
        while !dir.join("stop").exists() {
            assert!(Instant::now() < bound, "no stop from the parent");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        server.abort();
        let _ = server.await;
        // The connections the parent closed let their router go.
        while Arc::strong_count(&state) > 1 {
            assert!(Instant::now() < bound, "the TD's state held elsewhere");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // The last holder of the model: its thread stops and says so.
        let state = Arc::try_unwrap(state)
            .ok()
            .expect("the TD's state held elsewhere");
        drop(state);
    });
}

/// SECURITY (invariant 9, the sealed route): once the batch
/// stopped, a sealed request, whole or chunked, is refused in clear before
/// it is opened: 503, `Retry-After`, code `out_of_service`, what the relay
/// reads to hold its TD lost; nothing of it is opened, counted against
/// replay, or launched. A failure is a node out of service that opens
/// requests it cannot answer, or hides its state inside a sealed answer the
/// relay cannot read.
#[test]
fn a_sealed_request_to_a_batch_out_of_service_is_refused_in_clear_unopened() {
    on_a_runtime(60, sealed_out_of_service());
}

async fn sealed_out_of_service() {
    use crate::e2e_gateway::E2e;
    use x0ne_sdk::ohttp;
    let now = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
    };
    let (keys, history) = StepKeys::memory();
    let mut fake = Fake::new(2, 16, 512, 64);
    fake.fail_at = Some((0, "the device is gone"));
    let Rig { model, .. } = Rig::recording(fake, Line::of(2), keys);
    let failed = model
        .generate_turn_as(
            BatchKey::alone(),
            &"t1 t2".into(),
            &params(3, None),
            None,
            &mut NoSink,
        )
        .unwrap_err();
    assert_eq!(format!("{failed:#}"), STOPPED);
    assert!(model.out_of_service());
    let served = model.model_digest_hex();
    let identity = SessionIdentity::generate(drawn(), drawn());
    let config = crate::cloud_config::CloudConfig::new(
        "qwen3:0.6b",
        [0x52; 32],
        [0x43; 32],
        now() + 3600,
        "cpu",
        443,
        64,
    )
    .to_loaded()
    .unwrap();
    let boot = BindingV2::of(&identity, [0x54; 32], config.sha256);
    let state = Arc::new(crate::server::ServerState {
        raw_evidence: crate::server::RawEvidence::default(),
        proof: crate::server::tests::proof(),
        identity,
        model: Box::new(model),
        max_completion_tokens: 64,
        lease: crate::server::tests::short_tick_lease().with_lanes(2),
        salt_source: Box::new(|| [3u8; 32]),
        challenge_source: crate::server::tests::challenge_fixture(),
    });
    let e2e: &'static E2e = Box::leak(Box::new(
        E2e::from_seed(&drawn(), boot, &config.bytes)
            .unwrap()
            .batching_by_secret()
            .expect("a boot key"),
    ));
    let key_config = ohttp::KeyConfig::parse(&e2e.key_config()).unwrap();
    let body = serde_json::to_vec(&json!({
        "messages": [{ "role": "user", "content": "t1" }],
        "max_tokens": 3,
        "x0ne": { "batch_secret": hex(&drawn()) },
    }))
    .unwrap();
    let launched = history.entries().len();
    let inner = x0ne_sdk::e2e::chat_request(&body, now()).unwrap();
    let (whole, _) = ohttp::encapsulate_request(&key_config, &inner, &drawn()).unwrap();
    let nonce = || -> [u8; ohttp::RESPONSE_NONCE_LEN] {
        drawn()[..ohttp::RESPONSE_NONCE_LEN].try_into().unwrap()
    };
    let r = crate::e2e_gateway::answer(
        e2e,
        state.clone(),
        None,
        &whole,
        &served,
        nonce(),
        now(),
        tokio::time::Instant::now(),
        None,
    )
    .await;
    let streamed = {
        let cadence = crate::e2e_stream::cadence_of(&config.config);
        let (chunked, _) =
            ohttp::encapsulate_chunked_request(&key_config, &[&inner[..]], &drawn()).unwrap();
        crate::e2e_gateway::answer_stream(
            e2e,
            state.clone(),
            None,
            &chunked,
            &served,
            nonce(),
            now(),
            tokio::time::Instant::now(),
            crate::e2e_gateway::StreamTerms {
                cadence,
                ends: now() + 3600,
            },
            None,
        )
        .await
    };
    for (what, r) in [("whole", r), ("chunked", streamed)] {
        assert_eq!(r.status(), 503, "{what}");
        assert!(r.headers().contains_key("retry-after"), "{what}");
        let bytes = axum::body::to_bytes(r.into_body(), 1 << 16).await.unwrap();
        let v: Value = serde_json::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("{what}: not a clear JSON refusal: {e}"));
        assert_eq!(
            v["error"]["code"],
            crate::server::OUT_OF_SERVICE_CODE,
            "{what}: {v}"
        );
    }
    let counts = &e2e.counts;
    assert_eq!(
        counts.opened.load(Ordering::SeqCst),
        0,
        "a request was opened"
    );
    assert_eq!(counts.refused_replay.load(Ordering::SeqCst), 0);
    assert_eq!(counts.refused_open.load(Ordering::SeqCst), 0);
    assert_eq!(history.entries().len(), launched, "a request was launched");
}

/// SECURITY (invariant 9, the sealed route, a fault injected,
/// two keys in the line): callers A, B and C seal three secrets. A's two
/// requests hold the batch's two lanes; B's and C's, opened by the gateway
/// and keyed by their secrets, wait in the model's line for A's batch to
/// drain; A's third step fails. A's two answers are sealed errors, the one
/// fixed text and nothing of the engine's; B's and C's are sealed 503s of
/// the code `out_of_service`, which their callers may seal again to another
/// node; the history names A's two requests under one key and no request of
/// B or C: nothing of them was launched; a request sealed after is refused
/// in clear, unopened. A failure is another secret's request told the error
/// of a step it was never in, or launched by a batch that stopped.
#[test]
fn a_step_that_fails_costs_two_other_secrets_in_the_line_a_sealed_503_and_no_launch() {
    on_a_runtime(60, sealed_fault_with_two_keys_in_the_line());
}

async fn sealed_fault_with_two_keys_in_the_line() {
    use crate::e2e_gateway::E2e;
    use x0ne_sdk::ohttp;
    const ENGINE_SAYS: &str = "the device is gone (token 4321)";
    let now = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
    };
    let (keys, history) = StepKeys::memory();
    let mut fake = Fake::new(2, 16, 512, 64);
    let (gate, gated) = std::sync::mpsc::channel();
    fake.gate = Some(gated);
    fake.fail_at = Some((2, ENGINE_SAYS));
    let Rig {
        model,
        entered,
        opens,
        ..
    } = Rig::recording(fake, Line::of(2), keys);
    let queued = model.queued.clone();
    let served = model.model_digest_hex();
    let identity = SessionIdentity::generate(drawn(), drawn());
    let config = crate::cloud_config::CloudConfig::new(
        "qwen3:0.6b",
        [0x52; 32],
        [0x43; 32],
        now() + 3600,
        "cpu",
        443,
        64,
    )
    .to_loaded()
    .unwrap();
    let boot = BindingV2::of(&identity, [0x54; 32], config.sha256);
    // A turn for each of the four requests: two in the lanes, two in the line.
    let state = Arc::new(crate::server::ServerState {
        raw_evidence: crate::server::RawEvidence::default(),
        proof: crate::server::tests::proof(),
        identity,
        model: Box::new(model),
        max_completion_tokens: 64,
        lease: crate::server::tests::short_tick_lease().with_lanes(4),
        salt_source: Box::new(|| [3u8; 32]),
        challenge_source: crate::server::tests::challenge_fixture(),
    });
    let e2e: &'static E2e = Box::leak(Box::new(
        E2e::from_seed(&drawn(), boot, &config.bytes)
            .unwrap()
            .batching_by_secret()
            .expect("a boot key"),
    ));
    let key_config = ohttp::KeyConfig::parse(&e2e.key_config()).unwrap();
    // One sealed request of `secret`, sent: its sealed answer, opened, as
    // (outer status, inner status, inner body).
    let ask = |secret: [u8; 32], words: &'static str| {
        let body = serde_json::to_vec(&json!({
            "messages": [{ "role": "user", "content": words }],
            "max_tokens": 30,
            "x0ne": { "batch_secret": hex(&secret) },
        }))
        .unwrap();
        let inner = x0ne_sdk::e2e::chat_request(&body, now()).unwrap();
        let (sealed, pending) = ohttp::encapsulate_request(&key_config, &inner, &drawn()).unwrap();
        let (state, served) = (state.clone(), served.clone());
        tokio::spawn(async move {
            let r = crate::e2e_gateway::answer(
                e2e,
                state,
                None,
                &sealed,
                &served,
                drawn()[..ohttp::RESPONSE_NONCE_LEN].try_into().unwrap(),
                now(),
                tokio::time::Instant::now(),
                None,
            )
            .await;
            let outer = r.status().as_u16();
            let bytes = axum::body::to_bytes(r.into_body(), 8 << 20).await.unwrap();
            assert_eq!(outer, 200, "{}", String::from_utf8_lossy(&bytes));
            let opened = pending.decapsulate(&bytes).unwrap();
            let inner = x0ne_sdk::bhttp::Response::decode(&opened).unwrap();
            (inner.status, inner.content)
        })
    };
    let (sa, sb, sc) = (drawn(), drawn(), drawn());
    let a1 = ask(sa, "t1 t2 t3");
    in_time("A1 in step 0", || entered.load(Ordering::SeqCst) == 1).await;
    let a2 = ask(sa, "t4 t5 t6");
    in_time("A2's place in the line", || {
        queued.load(Ordering::SeqCst) == 1
    })
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    gate.send(()).unwrap();
    in_time("A2 opened, step 1 engaged", || {
        entered.load(Ordering::SeqCst) == 2 && opens.lock().unwrap().len() == 2
    })
    .await;
    let b1 = ask(sb, "t7 t8");
    let c1 = ask(sc, "t9");
    in_time("B's and C's places in the line", || {
        queued.load(Ordering::SeqCst) == 2
    })
    .await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    // Step 1 ends; the thread reads the joins of B and C, which wait (two
    // other keys in the line); step 2 fails.
    gate.send(()).unwrap();
    in_time("step 2 engaged", || entered.load(Ordering::SeqCst) == 3).await;
    gate.send(()).unwrap();
    let contains = |hay: &[u8], needle: &[u8]| hay.windows(needle.len()).any(|w| w == needle);
    for (who, t) in [("A1", a1), ("A2", a2)] {
        let (status, body) = t.await.unwrap();
        let said = String::from_utf8_lossy(&body);
        assert_eq!(status, 500, "{who}: {said}");
        assert!(contains(&body, STOPPED.as_bytes()), "{who}: {said}");
        assert!(!contains(&body, ENGINE_SAYS.as_bytes()), "{who}: {said}");
        assert!(!contains(&body, b"out_of_service"), "{who}: {said}");
    }
    for (who, t) in [("B1", b1), ("C1", c1)] {
        let (status, body) = t.await.unwrap();
        let said = String::from_utf8_lossy(&body).into_owned();
        assert_eq!(status, 503, "{who}: {said}");
        let v: Value = serde_json::from_slice(&body).unwrap_or_else(|e| panic!("{who}: {e}"));
        assert_eq!(
            v["error"]["code"],
            crate::server::OUT_OF_SERVICE_CODE,
            "{who}: {said}"
        );
        assert_eq!(
            v["error"]["message"],
            crate::server::OUT_OF_SERVICE_MESSAGE,
            "{who}: {said}"
        );
        assert!(!contains(&body, ENGINE_SAYS.as_bytes()), "{who}: {said}");
    }
    // The four were opened by the gateway; the batch launched A's alone.
    let counts = &e2e.counts;
    assert_eq!(counts.opened.load(Ordering::SeqCst), 4);
    assert_eq!(opens.lock().unwrap().len(), 2, "B or C was opened");
    assert_eq!(
        queued.load(Ordering::SeqCst),
        0,
        "a place of the line is kept"
    );
    // The thread writes its stop line once its lanes are cleared.
    in_time("the count of launches at the thread's stop", || {
        matches!(history.entries().last(), Some(Entry::Stop { .. }))
    })
    .await;
    let entries = history.entries();
    let records = step_keys::whole(&entries).unwrap_or_else(|e| panic!("{e}"));
    let named: BTreeSet<(u64, &str)> = records
        .iter()
        .flat_map(|r| r.lanes.iter().map(|l| (l.request, l.key.as_str())))
        .collect();
    let requests: BTreeSet<u64> = named.iter().map(|(id, _)| *id).collect();
    let keys: BTreeSet<&str> = named.iter().map(|(_, k)| *k).collect();
    assert_eq!(requests.len(), 2, "the history names {named:?}");
    assert_eq!(keys.len(), 1, "the history names {named:?}");
    assert!(keys.iter().all(|k| k.starts_with("sealed:")), "{keys:?}");
    // A request sealed after: in clear, unopened, nothing launched.
    let body = serde_json::to_vec(&json!({
        "messages": [{ "role": "user", "content": "t1" }],
        "max_tokens": 3,
        "x0ne": { "batch_secret": hex(&sb) },
    }))
    .unwrap();
    let inner = x0ne_sdk::e2e::chat_request(&body, now()).unwrap();
    let (late, _) = ohttp::encapsulate_request(&key_config, &inner, &drawn()).unwrap();
    let r = crate::e2e_gateway::answer(
        e2e,
        state.clone(),
        None,
        &late,
        &served,
        drawn()[..ohttp::RESPONSE_NONCE_LEN].try_into().unwrap(),
        now(),
        tokio::time::Instant::now(),
        None,
    )
    .await;
    assert_eq!(r.status(), 503);
    assert!(r.headers().contains_key("retry-after"));
    let bytes = axum::body::to_bytes(r.into_body(), 1 << 16).await.unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        v["error"]["code"],
        crate::server::OUT_OF_SERVICE_CODE,
        "{v}"
    );
    assert_eq!(counts.opened.load(Ordering::SeqCst), 4, "it was opened");
    assert_eq!(history.entries(), entries, "it was launched");
}

/// The tests of this module held on the host's clock: `make ci` runs them
/// alone, one at a time, in steps of their own (`test-timing*`,
/// ci/inside.sh); the steps that run tests at once skip them: a host whose
/// CPUs are all taken can fail them with nothing wrong in the code.
mod host_clock {
    use super::*;

    /// SECURITY (invariant 9, an open that fails): an open the
    /// engine allowed and then failed stops the batch as a step's error does.
    /// A1 holds a lane; A2, of its key, is at the head of the line and B1, of
    /// another key, behind it; the open of A2 is launched and fails. A1, in a
    /// lane, and A2, whose open was launched, are told the batch stopped, the
    /// one fixed text; B1, which no launch held, is told the model is out of
    /// service and may be sent to another node. The history says the same: it
    /// names A1 and A2 and never B1. A failure is a request the history names
    /// told to send itself again, a request no launch held told the stop, or
    /// the engine's text reaching a request.
    #[test]
    fn an_open_that_fails_stops_the_batch_and_the_line_behind_it_is_out_of_service() {
        const ENGINE_SAYS: &str = "the device took no open (token 9876)";
        within(60, "an open that fails", || {
            let (keys, history) = StepKeys::memory();
            let mut fake = Fake::new(2, 16, 512, 64);
            let (gate, gated) = std::sync::mpsc::channel();
            fake.gate = Some(gated);
            fake.open_fails = Some((1, ENGINE_SAYS));
            let rig = Arc::new(Rig::recording(fake, Line::of(2), keys));
            let ask = |key: BatchKey, seed: u64| {
                let r = rig.clone();
                std::thread::spawn(move || {
                    r.model.generate_turn_as(
                        key,
                        &prompt_of(seed, 10).as_str().into(),
                        &params(30, None),
                        None,
                        &mut NoSink,
                    )
                })
            };
            let a1 = ask(client(0), 601);
            until("A1 in step 0", || rig.entered.load(Ordering::SeqCst) == 1);
            let a2 = ask(client(0), 602);
            until("A2's place in the line", || {
                rig.model.queued.load(Ordering::SeqCst) == 1
            });
            std::thread::sleep(Duration::from_millis(50));
            let b1 = ask(client(1), 603);
            until("B1's place in the line", || {
                rig.model.queued.load(Ordering::SeqCst) == 2
            });
            std::thread::sleep(Duration::from_millis(50));
            // Step 0 ends; the thread reads the joins of A2 and B1, and the
            // open of A2, at the head of the line, fails.
            gate.send(()).unwrap();
            for (who, t) in [("A1", a1), ("A2", a2)] {
                let e = t.join().unwrap().expect_err("stopped");
                assert_eq!(format!("{e:#}"), STOPPED, "{who}");
            }
            let b = b1.join().unwrap().expect_err("out of service");
            assert!(b.downcast_ref::<OutOfService>().is_some(), "B1: {b:#}");
            assert_eq!(format!("{b:#}"), crate::server::OUT_OF_SERVICE_MESSAGE);
            assert!(rig.model.out_of_service());
            assert_eq!(
                rig.opens.lock().unwrap().len(),
                1,
                "an open after the first"
            );
            assert_eq!(rig.model.queued.load(Ordering::SeqCst), 0);
            until("the count of launches at the thread's stop", || {
                matches!(history.entries().last(), Some(Entry::Stop { .. }))
            });
            let records = whole_of(&history, "an open that fails");
            let opened: Vec<u64> = records
                .iter()
                .flat_map(|r| r.lanes.iter().filter(|l| l.op == Op::Open))
                .map(|l| l.request)
                .collect();
            let named: BTreeSet<u64> = records
                .iter()
                .flat_map(|r| r.lanes.iter().map(|l| l.request))
                .collect();
            // Requests are numbered as they join: A1 0, A2 1, B1 2.
            assert_eq!(opened, [0, 1], "the opens launched");
            assert_eq!(named, BTreeSet::from([0, 1]), "B1 is in the history");
            assert_eq!(rig.scrubs.load(Ordering::SeqCst), 1);
        });
    }
}
