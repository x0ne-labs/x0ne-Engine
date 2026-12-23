//! Measures, not checks: what caps the caller-sealed path on one
//! TD, on the simulated TD of `make e2e-local` (the TD's own server, mutual
//! TLS, the recording carrier, x0ne-sdk). Every test is ignored and prints
//! lines that start with `rate `; run them one at a time, release, as
//! `cargo test --release -p x0ne-infer --lib -- e2e_td_tests::measure_sealed_rate
//! --ignored --nocapture --test-threads=1` (one at a time: the lock test
//! holds the process's `server::CHALLENGE_LOCK`). `measure_qwen3_*` needs
//! `X0NE_E2E_QWEN3_DIR`, as `qwen3_*`.
//!
//! What they measure: the key documents a TD gives one caller and several
//! (its bucket: `cloud_serve::QuoteLimits::default`); what a fresh document
//! costs the caller; sealed chats on one verified key, whether they take a
//! quote or wait on the quote lock, and what bounds them; the same with a
//! fresh document per chat; a request sealed to a TD that rebooted; and
//! whether one caller looping on key documents leaves another any.

use super::*;
use std::collections::BTreeMap;

/// The question the scripted model answers.
fn ask() -> Vec<u8> {
    question(QUESTION)
}

fn ms(d: Duration) -> String {
    format!("{:.1} ms", d.as_secs_f64() * 1000.0)
}

/// Smallest, median and largest of `v`, in milliseconds.
fn spread(mut v: Vec<Duration>) -> String {
    if v.is_empty() {
        return "none".into();
    }
    v.sort();
    format!(
        "min {} median {} max {} (n = {})",
        ms(v[0]),
        ms(v[v.len() / 2]),
        ms(v[v.len() - 1]),
        v.len()
    )
}

/// How many of `at` fall in each whole second since the start, for `secs`.
fn per_second(at: impl Iterator<Item = Duration>, secs: u64) -> Vec<u32> {
    let mut v = vec![0u32; usize::try_from(secs).unwrap()];
    for d in at {
        let i = usize::try_from(d.as_secs()).unwrap_or(usize::MAX);
        if let Some(n) = v.get_mut(i) {
            *n += 1;
        }
    }
    v
}

/// Count of each status.
fn statuses(all: impl Iterator<Item = u16>) -> BTreeMap<u16, usize> {
    let mut m = BTreeMap::new();
    for s in all {
        *m.entry(s).or_insert(0) += 1;
    }
    m
}

/// One `GET /v2/e2e/key` straight to the TD on a fresh mutual-TLS connection,
/// under the relay's client key, as the relay asks it (one quote per
/// connection): when it was whole since `t0`, how long it took, its status
/// and `Retry-After`.
#[derive(Clone, Copy, Debug)]
struct Asked {
    done: Duration,
    took: Duration,
    status: u16,
    retry_after: Option<u64>,
}

async fn ask_key(endpoint: &str, tls: &TlsIdentity, t0: Instant) -> Asked {
    let start = Instant::now();
    let mut send = mtls(endpoint, tls).await;
    let path = format!("/v2/e2e/key?nonce={}", hex(&test_random()));
    let r = request(&mut send, "GET", &path, None, vec![]).await;
    let retry_after = r
        .headers
        .get(header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok());
    Asked {
        done: t0.elapsed(),
        took: start.elapsed(),
        status: r.status,
        retry_after,
    }
}

/// The documents served in `asked`, when each was whole.
fn served(asked: &[Asked]) -> Vec<Duration> {
    let mut v: Vec<Duration> = asked
        .iter()
        .filter(|a| a.status == 200)
        .map(|a| a.done)
        .collect();
    v.sort();
    v
}

fn print_keys(what: &str, asked: &[Asked], secs: u64) {
    let got = served(asked);
    println!(
        "rate {what}: {} asked in {secs} s, statuses {:?}",
        asked.len(),
        statuses(asked.iter().map(|a| a.status))
    );
    println!(
        "rate {what}: documents served per second {:?}",
        per_second(got.iter().copied(), secs)
    );
    let gaps: Vec<Duration> = got
        .windows(2)
        .skip(10)
        .map(|w| w[1].saturating_sub(w[0]))
        .collect();
    println!(
        "rate {what}: the 10th served at {:?}, the 11th at {:?}; gaps between documents after the 11th: {}",
        got.get(9),
        got.get(10),
        spread(gaps)
    );
    println!(
        "rate {what}: time of a served document {}; of a refusal {}; Retry-After seen {:?}",
        spread(
            asked
                .iter()
                .filter(|a| a.status == 200)
                .map(|a| a.took)
                .collect()
        ),
        spread(
            asked
                .iter()
                .filter(|a| a.status != 200)
                .map(|a| a.took)
                .collect()
        ),
        statuses(
            asked
                .iter()
                .filter_map(|a| a.retry_after)
                .map(|s| u16::try_from(s).unwrap_or(u16::MAX))
        )
    );
}

/// 1. The key documents of one TD without lanes
///    (`QuoteLimits::default()`: burst 10, then one a second): one caller
///    back to back; one that waits the `Retry-After` it is given; eight at
///    once, each every 10 ms.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a measure"]
async fn measure_key_documents_of_one_td() {
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(&lab, &runs).await;
    println!("rate key: limits {:?}", cloud_serve::QuoteLimits::default());
    let (endpoint, tls) = (td.endpoint.clone(), td.carrier_tls.clone());

    // (a) One caller, back to back, from a full bucket.
    let secs = 15;
    let t0 = Instant::now();
    let mut asked = Vec::new();
    while t0.elapsed() < Duration::from_secs(secs) {
        asked.push(ask_key(&endpoint, &tls, t0).await);
    }
    print_keys("key/back-to-back", &asked, secs);

    // (b) The bucket refilled; one caller that waits what Retry-After says.
    tokio::time::sleep(Duration::from_secs(11)).await;
    let secs = 15;
    let t0 = Instant::now();
    let mut asked = Vec::new();
    while t0.elapsed() < Duration::from_secs(secs) {
        let a = ask_key(&endpoint, &tls, t0).await;
        asked.push(a);
        if a.status != 200 {
            tokio::time::sleep(Duration::from_secs(a.retry_after.unwrap_or(1))).await;
        }
    }
    print_keys("key/polite", &asked, secs);

    // (c) The bucket refilled; eight callers at once, each every 10 ms.
    tokio::time::sleep(Duration::from_secs(11)).await;
    let secs = 10;
    let t0 = Instant::now();
    let tasks: Vec<_> = (0..8)
        .map(|_| {
            let (endpoint, tls) = (endpoint.clone(), tls.clone());
            tokio::spawn(async move {
                let mut asked = Vec::new();
                while t0.elapsed() < Duration::from_secs(secs) {
                    asked.push(ask_key(&endpoint, &tls, t0).await);
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                asked
            })
        })
        .collect();
    let mut asked = Vec::new();
    for t in tasks {
        asked.extend(t.await.unwrap());
    }
    print_keys("key/eight-callers", &asked, secs);
    let s = &td.state.stats;
    println!(
        "rate key: quotes taken {}, refused {}",
        s.e2e_key_quotes.load(SeqCst),
        s.e2e_key_refused.load(SeqCst)
    );
}

/// 2. What a fresh key document costs the caller, through the carrier: the
///    fetch (the TD's quote on synthetic evidence), the document's size, and
///    `attest::verify_key`; against sealing a question to a key held.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a measure"]
async fn measure_what_a_fresh_key_costs_the_caller() {
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(&lab, &runs).await;
    let carrier = Carrier::start(&lab, &td).await;
    let caller = Caller::of(&carrier);
    let policy = lab.policy(&lab.honest());
    let collateral = caller.collateral().await;
    let (mut fetched, mut verified) = (Vec::new(), Vec::new());
    let mut client = None;
    let mut size = 0;
    // Nine: within the burst of ten.
    for _ in 0..9 {
        let nonce = test_random();
        let t = Instant::now();
        let doc = caller.document(&nonce).await;
        fetched.push(t.elapsed());
        size = serde_json::to_vec(&doc).unwrap().len();
        let t = Instant::now();
        let key = attest::verify_key(&doc, &collateral, &policy, &nonce, now())
            .expect("the honest TD's key verifies");
        verified.push(t.elapsed());
        client = Some(Client::new(key));
    }
    let client = client.unwrap();
    let mut sealed = Vec::new();
    for _ in 0..100 {
        let t = Instant::now();
        let _ = client.seal_chat(&ask(), &test_random(), now()).unwrap();
        sealed.push(t.elapsed());
    }
    println!(
        "rate cost: key document {} bytes, collateral {} bytes (fetched once, cached by the carrier)",
        size,
        serde_json::to_vec(&collateral).unwrap().len()
    );
    println!(
        "rate cost: fetch of a document through the carrier {}",
        spread(fetched)
    );
    println!("rate cost: verify_key {}", spread(verified));
    println!("rate cost: seal_chat to a held key {}", spread(sealed));
}

/// One sealed question to `client` through `caller`: its status and time.
/// A 200 is opened and its receipt checked.
async fn sealed_chat(caller: &Caller, client: &Client) -> (u16, Duration) {
    let (request, pending) = client.seal_chat(&ask(), &test_random(), now()).unwrap();
    let (status, body, took) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
    if status == 200 {
        let (answer, checked) = pending
            .open_verified(&body, &catalog_digest(), now())
            .expect("the answer opens and its receipt checks");
        assert_eq!(answer.status, 200);
        assert!(checked.is_some());
    }
    (status, took)
}

/// The quotes a TD took, by kind: key documents, session, recipient.
fn quotes(td: &Td) -> (u64, u64, u64) {
    let s = &td.state.stats;
    (
        s.e2e_key_quotes.load(SeqCst),
        s.session_quotes.load(SeqCst),
        s.recipient_quotes.load(SeqCst),
    )
}

/// Sequential then concurrent sealed chats on one verified key, on `lab`'s
/// tick: their times, their statuses, the quotes taken meanwhile.
async fn chats_on_one_key(lab: &Lab, what: &str) -> (Td, Carrier, Arc<Client>) {
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(lab, &runs).await;
    let carrier = Carrier::start(lab, &td).await;
    let caller = Caller::of(&carrier);
    let client = Arc::new(
        caller
            .verified(&lab.policy(&lab.honest()))
            .await
            .expect("the honest TD's key verifies"),
    );
    let before = quotes(&td);
    let ran = runs.load(SeqCst);

    // (a) Twenty in a row on the one key.
    let n = 20;
    let t0 = Instant::now();
    let mut took = Vec::new();
    for _ in 0..n {
        let (status, t) = sealed_chat(&caller, &client).await;
        assert_eq!(status, 200);
        took.push(t);
    }
    let all = t0.elapsed();
    println!(
        "rate {what}/sequential: {n} sealed chats on one key in {:.2} s ({:.2} per second); each {}",
        all.as_secs_f64(),
        f64::from(n) / all.as_secs_f64(),
        spread(took)
    );

    // (b) Twelve at once: one runs, and the TD, which keeps no queue, tells
    // the eleven others busy (503) at once. Until 2026-11-23 eight waited.
    let t0 = Instant::now();
    let tasks: Vec<_> = (0..12)
        .map(|_| {
            let client = client.clone();
            let caller = Caller::of(&carrier);
            tokio::spawn(async move {
                let (status, _) = sealed_chat(&caller, &client).await;
                (status, t0.elapsed())
            })
        })
        .collect();
    let mut done = Vec::new();
    for t in tasks {
        done.push(t.await.unwrap());
    }
    done.sort_by_key(|(_, at)| *at);
    let all = t0.elapsed();
    let ok = done.iter().filter(|(s, _)| *s == 200).count();
    println!(
        "rate {what}/twelve-at-once: statuses {:?}; {ok} answered in {:.2} s ({:.2} per second); done at {:?}",
        statuses(done.iter().map(|(s, _)| *s)),
        all.as_secs_f64(),
        f64::from(u32::try_from(ok).unwrap()) / all.as_secs_f64(),
        done.iter()
            .map(|(s, at)| format!("{s}@{:.2}s", at.as_secs_f64()))
            .collect::<Vec<_>>()
    );
    let after = quotes(&td);
    println!(
        "rate {what}: model runs {}; quotes taken during the chats (key, session, recipient): {:?} -> {:?}",
        runs.load(SeqCst) - ran,
        before,
        after
    );
    (td, carrier, client)
}

/// 3. Sealed chats on one verified key: what bounds them. At the production
///    tick (100 ms: a turn lasts 10 ticks at least, one at a time), then with
///    the quote lock held by another thread for 6 s (a key document asked
///    then must wait it out; a chat that does not take the lock must not),
///    then at the 5 ms tick of the unit tests (if the turn's floor is the
///    bound, the rate follows the tick).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a measure"]
async fn measure_sealed_chats_on_one_key() {
    let lab = Lab::new().await;
    // Through `padding::Tick` and `floor()`: `cloud_source_sweep` holds every
    // file of a module directory to the shipped code's rule on the tick.
    println!(
        "rate chats: production tick {:?}, floor {:?}",
        crate::padding::Tick::PRODUCTION.period(),
        floor()
    );
    let (td, carrier, client) = chats_on_one_key(&lab, "chats/tick-100ms").await;
    let caller = Caller::of(&carrier);

    // The quote lock held 6 s by another thread, from t = 0.
    let (held, holding) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        let _one_at_a_time = crate::server::CHALLENGE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        held.send(()).unwrap();
        std::thread::sleep(Duration::from_secs(6));
    });
    holding.recv().unwrap();
    let t0 = Instant::now();
    let (endpoint, tls) = (td.endpoint.clone(), td.carrier_tls.clone());
    let doc = tokio::spawn(async move { ask_key(&endpoint, &tls, Instant::now()).await });
    let mut chats = Vec::new();
    for _ in 0..4 {
        let (status, took) = sealed_chat(&caller, &client).await;
        chats.push(format!("{status} in {}", ms(took)));
    }
    let chats_done = t0.elapsed();
    let doc = doc.await.unwrap();
    holder.join().unwrap();
    println!(
        "rate chats/lock-held: CHALLENGE_LOCK held 6 s from t = 0: four sealed chats {chats:?}, all done at {:.2} s; a key document asked at t = 0: {} after {:.2} s",
        chats_done.as_secs_f64(),
        doc.status,
        doc.took.as_secs_f64()
    );
    drop((td, carrier));

    let short = Lab::new().await.short_tick();
    let _ = chats_on_one_key(&short, "chats/tick-5ms").await;
}

/// What a run of workers got: answers (when each was whole), refusals.
#[derive(Default)]
struct Run {
    answered: Vec<Duration>,
    docs: usize,
    key_refused: BTreeMap<u16, usize>,
    chat_refused: BTreeMap<u16, usize>,
}

impl Run {
    fn add(&mut self, other: Run) {
        self.answered.extend(other.answered);
        self.docs += other.docs;
        for (k, v) in other.key_refused {
            *self.key_refused.entry(k).or_insert(0) += v;
        }
        for (k, v) in other.chat_refused {
            *self.chat_refused.entry(k).or_insert(0) += v;
        }
    }
}

/// One worker until `until`: a sealed chat after another, to `held` when
/// given, else to a key it fetches and verifies first each time (the
/// pattern of a proxy that asks a fresh document per request). A refusal,
/// of the document or the chat, waits 1 s (the carrier does not relay
/// `Retry-After`, nor does the relay for a key document).
async fn worker(
    url: String,
    policy: Policy,
    collateral: Collateral,
    held: Option<Arc<Client>>,
    t0: Instant,
    until: Duration,
) -> Run {
    let caller = Caller {
        url,
        http: reqwest::Client::builder().no_proxy().build().unwrap(),
    };
    let mut run = Run::default();
    while t0.elapsed() < until {
        let client = if let Some(held) = &held {
            held.clone()
        } else {
            let nonce = test_random();
            let resp = caller
                .http
                .get(format!("{}/v2/e2e/key?nonce={}", caller.url, hex(&nonce)))
                .send()
                .await
                .unwrap();
            let status = resp.status().as_u16();
            if status != 200 {
                *run.key_refused.entry(status).or_insert(0) += 1;
                tokio::time::sleep(Duration::from_secs(1)).await;
                continue;
            }
            let doc: KeyDocument = resp.json().await.unwrap();
            run.docs += 1;
            let key = attest::verify_key(&doc, &collateral, &policy, &nonce, now())
                .expect("the honest TD's key verifies");
            Arc::new(Client::new(key))
        };
        let (status, _) = sealed_chat(&caller, &client).await;
        if status == 200 {
            run.answered.push(t0.elapsed());
        } else {
            *run.chat_refused.entry(status).or_insert(0) += 1;
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }
    run
}

/// `workers` workers for `secs` on a fresh TD of `lab`, reusing one key or
/// fetching one per chat.
async fn throughput(lab: &Lab, what: &str, workers: usize, secs: u64, reuse: bool) {
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(lab, &runs).await;
    let carrier = Carrier::start(lab, &td).await;
    let caller = Caller::of(&carrier);
    let collateral = caller.collateral().await;
    let held = if reuse {
        Some(Arc::new(
            caller
                .verified(&lab.policy(&lab.honest()))
                .await
                .expect("the honest TD's key verifies"),
        ))
    } else {
        None
    };
    let until = Duration::from_secs(secs);
    let t0 = Instant::now();
    let tasks: Vec<_> = (0..workers)
        .map(|_| {
            tokio::spawn(worker(
                carrier.url.clone(),
                lab.policy(&lab.honest()),
                collateral.clone(),
                held.clone(),
                t0,
                until,
            ))
        })
        .collect();
    let mut run = Run::default();
    for t in tasks {
        run.add(t.await.unwrap());
    }
    run.answered.sort();
    let late = run
        .answered
        .iter()
        .filter(|at| at.as_secs() >= secs - 10)
        .count();
    println!(
        "rate {what}: {workers} workers, {secs} s: {} answered ({:.2} per second; {:.2} per second over the last 10 s); documents {}; key refusals {:?}; chat refusals {:?}; quotes (key, session, recipient) {:?}",
        run.answered.len(),
        f64::from(u32::try_from(run.answered.len()).unwrap()) / f64::from(u32::try_from(secs).unwrap()),
        f64::from(u32::try_from(late).unwrap()) / 10.0,
        run.docs,
        run.key_refused,
        run.chat_refused,
        quotes(&td)
    );
    println!(
        "rate {what}: answered per second {:?}",
        per_second(run.answered.iter().copied(), secs)
    );
}

/// 4. Four workers for 20 s: one key reused, against a fresh document per
///    chat, at the production tick and at the 5 ms tick.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a measure"]
async fn measure_one_key_reused_against_a_fresh_key_per_chat() {
    let lab = Lab::new().await;
    throughput(&lab, "rate/tick-100ms/reuse", 4, 20, true).await;
    throughput(&lab, "rate/tick-100ms/fresh", 4, 20, false).await;
    let short = Lab::new().await.short_tick();
    throughput(&short, "rate/tick-5ms/reuse", 4, 20, true).await;
    throughput(&short, "rate/tick-5ms/fresh", 4, 20, false).await;
}

/// 5. The TD reboots: a new boot, a new OHTTP key, a new receipt key. A
///    question sealed to the old key, carried to the new TD: what comes back,
///    when, whether the model ran, and whether it differs from a request the
///    carrier altered; then the caller verifies again and is answered.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a measure"]
async fn measure_a_question_sealed_to_a_rebooted_tds_old_key() {
    let lab = Lab::new().await;
    let (runs_a, runs_b) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let td_a = ready_td(&lab, &runs_a).await;
    let carrier_a = Carrier::start(&lab, &td_a).await;
    let old = Caller::of(&carrier_a)
        .verified(&lab.policy(&lab.honest()))
        .await
        .expect("the first boot's key verifies");
    let (status, _) = sealed_chat(&Caller::of(&carrier_a), &old).await;
    assert_eq!(status, 200);
    // The reboot: the carrier now reaches the second boot.
    let td_b = ready_td(&lab, &runs_b).await;
    let carrier_b = Carrier::start(&lab, &td_b).await;
    let caller_b = Caller::of(&carrier_b);

    let (request, pending) = old.seal_chat(&ask(), &test_random(), now()).unwrap();
    let (status, body, took) = caller_b.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
    let opened = pending
        .open(&body)
        .map(|a| a.status)
        .map_err(|e| e.to_string());
    println!(
        "rate reboot/old-key: status {status}, body {:?}, after {:.3} s; model runs on the new boot {}; the SDK opening it: {opened:?}",
        String::from_utf8_lossy(&body),
        took.as_secs_f64(),
        runs_b.load(SeqCst)
    );
    let e2e = &td_b.state.e2e.counts;
    println!(
        "rate reboot/old-key: new boot's gateway: opened {}, refused_open {}, refused_replay {}",
        e2e.opened.load(SeqCst),
        e2e.refused_open.load(SeqCst),
        e2e.refused_replay.load(SeqCst)
    );

    let new = caller_b
        .verified(&lab.policy(&lab.honest()))
        .await
        .expect("the second boot's key verifies");
    carrier_b.tamper(Tamper::FlipRequest);
    let (request, _) = new.seal_chat(&ask(), &test_random(), now()).unwrap();
    let (bent_status, bent_body, bent_took) =
        caller_b.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
    carrier_b.tamper(Tamper::None);
    println!(
        "rate reboot/bent-request: status {bent_status}, body {:?}, after {:.3} s; same status and body as the old key's: {}",
        String::from_utf8_lossy(&bent_body),
        bent_took.as_secs_f64(),
        bent_status == status && bent_body == body
    );
    let (status, _) = sealed_chat(&caller_b, &new).await;
    println!(
        "rate reboot/verified-again: status {status}; the two keys: boot nonce {} -> {}, key config differs: {}, receipt key differs: {}",
        &old.key().boot_nonce_hex[..16],
        &new.key().boot_nonce_hex[..16],
        old.key().key_config() != new.key().key_config(),
        old.key().session_pubkey() != new.key().session_pubkey()
    );
}

/// One caller asking `asks` documents, `every` apart from `start`, each with
/// up to three tries 1 s apart: per ask, the try that was served (none) and
/// how long it took.
async fn victim(
    endpoint: String,
    tls: Arc<TlsIdentity>,
    start: Instant,
    asks: u32,
    every: Duration,
) -> Vec<(Option<u32>, Duration)> {
    let mut out = Vec::new();
    for i in 0..asks {
        tokio::time::sleep_until((start + every * i).into()).await;
        let began = Instant::now();
        let mut got = None;
        for attempt in 1..=3 {
            if ask_key(&endpoint, &tls, began).await.status == 200 {
                got = Some(attempt);
                break;
            }
            if attempt < 3 {
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
        out.push((got, began.elapsed()));
    }
    out
}

fn print_victim(what: &str, v: &[(Option<u32>, Duration)]) {
    let served = v.iter().filter(|(g, _)| g.is_some()).count();
    println!(
        "rate {what}: {served} of {} asks served; tries {:?}; time to a document {}",
        v.len(),
        statuses(
            v.iter()
                .map(|(g, _)| g.map_or(0, |n| u16::try_from(n).unwrap()))
        ),
        spread(
            v.iter()
                .filter(|(g, _)| g.is_some())
                .map(|(_, d)| *d)
                .collect()
        )
    );
}

/// 6. Fairness: one caller asks a document every 2 s, with up to
///    three tries 1 s apart; alone, then while another asks every 10 ms.
///    The TD sees one client (the relay's key), whoever asks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a measure"]
async fn measure_one_caller_looping_on_key_documents_and_another() {
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(&lab, &runs).await;
    let (endpoint, tls) = (td.endpoint.clone(), td.carrier_tls.clone());

    let alone = victim(
        endpoint.clone(),
        tls.clone(),
        Instant::now(),
        10,
        Duration::from_secs(2),
    )
    .await;
    print_victim("fair/alone", &alone);

    tokio::time::sleep(Duration::from_secs(11)).await;
    let t0 = Instant::now();
    let flood = {
        let (endpoint, tls) = (endpoint.clone(), tls.clone());
        tokio::spawn(async move {
            let mut asked = Vec::new();
            while t0.elapsed() < Duration::from_secs(26) {
                asked.push(ask_key(&endpoint, &tls, t0).await);
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            asked
        })
    };
    let under = victim(
        endpoint,
        tls,
        t0 + Duration::from_secs(3),
        10,
        Duration::from_secs(2),
    )
    .await;
    let flood = flood.await.unwrap();
    print_victim("fair/under-flood", &under);
    print_keys("fair/flooder", &flood, 26);
}

// ── Qwen3-0.6B on CPU ────────────────────────────────────────────────────────

/// A model that times each whole generation.
struct Timed {
    inner: Box<dyn LoadedModel>,
    took: Arc<Mutex<Vec<Duration>>>,
}

impl LoadedModel for Timed {
    fn speaks_harmony(&self) -> bool {
        self.inner.speaks_harmony()
    }
    fn generate_harmony(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &crate::backend::GenerationParams,
        sink: &mut dyn crate::backend::TokenSink,
    ) -> anyhow::Result<crate::harmony::Answer> {
        self.inner.generate_harmony(prompt, params, sink)
    }
    fn generate(
        &self,
        prompt: &crate::prompt::Prompt,
        max_tokens: usize,
    ) -> anyhow::Result<(String, (u32, u32))> {
        self.inner.generate(prompt, max_tokens)
    }
    fn generate_with(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &GenerationParams,
    ) -> anyhow::Result<crate::backend::Completion> {
        self.inner.generate_with(prompt, params)
    }
    fn generate_whole(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &GenerationParams,
        sink: &mut dyn crate::backend::TokenSink,
    ) -> anyhow::Result<crate::backend::Completion> {
        let t = Instant::now();
        let c = self.inner.generate_whole(prompt, params, sink);
        self.took.lock().unwrap().push(t.elapsed());
        c
    }
    fn generate_streaming(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &GenerationParams,
        sink: &mut dyn crate::backend::TokenSink,
    ) -> anyhow::Result<crate::backend::Completion> {
        self.inner.generate_streaming(prompt, params, sink)
    }
    fn generate_turn(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &GenerationParams,
        conversation: Option<&crate::conversation::Turn>,
        sink: &mut dyn crate::backend::TokenSink,
    ) -> anyhow::Result<crate::backend::Completion> {
        self.inner.generate_turn(prompt, params, conversation, sink)
    }
    fn chat_prompt(&self, messages: &[crate::server::ChatMessage]) -> crate::prompt::Prompt {
        self.inner.chat_prompt(messages)
    }
    fn model_digest_hex(&self) -> String {
        self.inner.model_digest_hex()
    }
    fn compute_device(&self) -> String {
        self.inner.compute_device()
    }
    fn isolation(&self) -> crate::backend::Isolation {
        self.inner.isolation()
    }
    fn serving_limits(&self) -> Option<(usize, usize)> {
        self.inner.serving_limits()
    }
    fn prefill_chunk_for(&self, prompt_tokens: usize) -> Option<usize> {
        self.inner.prefill_chunk_for(prompt_tokens)
    }
}

/// One sealed question of `text` to `client`, greedy: status, time, text.
async fn qwen3_chat(caller: &Caller, client: &Client, text: &str) -> (u16, Duration, String) {
    let body = serde_json::to_vec(&json!({
        "messages": [{ "role": "user", "content": text }],
        "temperature": 0,
    }))
    .unwrap();
    let (request, pending) = client.seal_chat(&body, &test_random(), now()).unwrap();
    let (status, response, took) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
    let text = if status == 200 {
        let (_, checked) = pending
            .open_verified(&response, &catalog_digest(), now())
            .expect("the answer opens and its receipt checks");
        checked.map(|c| c.text).unwrap_or_default()
    } else {
        String::new()
    };
    (status, took, text)
}

/// 7. Qwen3-0.6B on CPU behind the TD: sealed chats on one key, then with a
///    fresh document each, then three at once on one key; the generation's
///    own time against the time the caller waited.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a measure; needs X0NE_E2E_QWEN3_DIR and a release build"]
async fn measure_qwen3_sealed_chats() {
    let dir = std::env::var("X0NE_E2E_QWEN3_DIR").expect("X0NE_E2E_QWEN3_DIR");
    let took = Arc::new(Mutex::new(Vec::new()));
    let (d, t) = (dir.clone(), took.clone());
    let model: Maker = Arc::new(move |key| {
        Ok(Box::new(Timed {
            inner: qwen3(&d, key)?,
            took: t.clone(),
        }) as Box<dyn LoadedModel>)
    });
    let lab = Lab::new().await;
    let td = start_td(
        &lab,
        Spec {
            td: lab.honest(),
            gpu: false,
            model,
            max_completion_tokens: 32,
            quote_limits: cloud_serve::QuoteLimits::default(),
        },
    )
    .await;
    let t0 = Instant::now();
    release_and_wait(&td).await;
    println!("rate qwen3: loaded in {:.1} s", t0.elapsed().as_secs_f64());
    let carrier = Carrier::start(&lab, &td).await;
    let caller = Caller::of(&carrier);
    let policy = lab.policy(&lab.honest());
    let collateral = caller.collateral().await;
    let client = Arc::new(caller.verified(&policy).await.unwrap());
    let long = "Count from one to twenty in English words, separated by commas.";
    // Its length, not its words: the crate logs no completion
    // (`receipt::tests::no_module_of_this_crate_logs_prompt_or_completion_text`).
    let (s, _, warm) = qwen3_chat(&caller, &client, QWEN3_QUESTION).await;
    println!("rate qwen3: warm-up {s}, {} bytes", warm.len());
    took.lock().unwrap().clear();

    for (what, q) in [("short", QWEN3_QUESTION), ("long", long)] {
        let mut waited = Vec::new();
        let mut text = String::new();
        for _ in 0..5 {
            let (s, w, t) = qwen3_chat(&caller, &client, q).await;
            assert_eq!(s, 200);
            waited.push(w);
            text = t;
        }
        let generated = std::mem::take(&mut *took.lock().unwrap());
        println!(
            "rate qwen3/{what}/one-key: the caller waited {}; the generation took {}; text {text:?}",
            spread(waited),
            spread(generated)
        );
    }

    let (mut fetch, mut verify, mut chat) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..5 {
        let nonce = test_random();
        let t = Instant::now();
        let doc = caller.document(&nonce).await;
        fetch.push(t.elapsed());
        let t = Instant::now();
        let fresh = Client::new(
            attest::verify_key(&doc, &collateral, &policy, &nonce, now()).expect("verifies"),
        );
        verify.push(t.elapsed());
        let (s, w, _) = qwen3_chat(&caller, &fresh, QWEN3_QUESTION).await;
        assert_eq!(s, 200);
        chat.push(w);
    }
    let generated = std::mem::take(&mut *took.lock().unwrap());
    println!(
        "rate qwen3/short/fresh-key: document {}; verify_key {}; chat {}; generation {}",
        spread(fetch),
        spread(verify),
        spread(chat),
        spread(generated)
    );

    let t0 = Instant::now();
    let tasks: Vec<_> = (0..3)
        .map(|_| {
            let client = client.clone();
            let caller = Caller::of(&carrier);
            tokio::spawn(async move {
                let (s, _, _) = qwen3_chat(&caller, &client, QWEN3_QUESTION).await;
                (s, t0.elapsed())
            })
        })
        .collect();
    let mut done = Vec::new();
    for t in tasks {
        done.push(t.await.unwrap());
    }
    done.sort_by_key(|(_, at)| *at);
    let generated = std::mem::take(&mut *took.lock().unwrap());
    println!(
        "rate qwen3/short/three-at-once: done at {:?}; generation {}",
        done.iter()
            .map(|(s, at)| format!("{s}@{:.2}s", at.as_secs_f64()))
            .collect::<Vec<_>>(),
        spread(generated)
    );
    println!(
        "rate qwen3: quotes (key, session, recipient) {:?}",
        quotes(&td)
    );
}
