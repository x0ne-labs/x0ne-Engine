//! A proxy that follows a document, before a node that x0ne-infer's bench recorded
//! (`tests/cpu_td.json`), both served over HTTP as the gateway serves them. The record answers
//! one nonce, its own: these tests alone have the proxy ask with it.

use super::*;
use crate::follow::{Follow, Now};
use std::sync::Mutex;
use x0ne_sdk::attest::TestLog;
use x0ne_sdk::pins::{self, Latest};

const SERVICE: &str = "rehearsal.invalid/service/inference";
const MODEL: &str = "qwen3:0.6b";
const API_KEY: &str = "x0ne-sk-k1.secret";

/// The record, its document's key configuration apart from it as in `tests/nvidia_claims.rs`.
struct Record {
    now: u64,
    nonce: [u8; 32],
    doc: Value,
    collateral: Value,
    reference: Vec<u8>,
    machine: String,
    dev: DevAnchors,
}

#[rustfmt::skip]
const KEY_CONFIG: &str = "AQAgUpVgkiAJxDX/vEywqg2Egtl4ej06o2I1KkFDUvs7z1EABAABAAE="; // gitleaks:allow (a simu

fn record() -> Record {
    read(include_str!("../tests/cpu_td.json"))
}

/// The same bench's node, its session config a batch of the scope `sealed_caller`.
fn batched() -> Record {
    read(include_str!("../tests/batch_td.json"))
}

fn read(record: &str) -> Record {
    let r: Value = serde_json::from_str(record).unwrap();
    let text = |k: &str| r[k].as_str().unwrap().to_string();
    let der = |k: &str| crate::unhex(&text(k)).unwrap();
    let mut doc = r["key_document"].clone();
    doc["key_config_b64"] = KEY_CONFIG.into();
    Record {
        now: r["now_unix"].as_u64().unwrap(),
        nonce: crate::unhex_n(&text("nonce_hex")).unwrap(),
        doc,
        collateral: r["collateral"].clone(),
        reference: text("reference_json").into_bytes(),
        machine: text("machine_type"),
        dev: DevAnchors {
            root_der: der("intel_root_der_hex"),
            gce_root_der: der("gce_root_der_hex"),
        },
    }
}

/// The reference of another image: one event of the recorded one's measured boot replaced.
fn another(reference: &[u8]) -> Vec<u8> {
    let text = std::str::from_utf8(reference).unwrap();
    let other = text.replace(&"b3".repeat(48), &"c4".repeat(48));
    assert_ne!(other, text);
    other.into_bytes()
}

type Images<'a> = &'a [(&'a [u8], &'a [&'a str])];

/// The gateway: the log, what it names and the proofs by their route, the record's documents
/// under `/v2/e2e`; and each request it was sent, `+key` after one that carried the API key.
#[derive(Clone, Default)]
struct Gateway(Arc<Mutex<Served>>, Arc<Mutex<Option<&'static str>>>);

/// What is served by route, the requests, and how many more of a route are answered 429 first.
type Served = (
    BTreeMap<String, Vec<u8>>,
    Vec<String>,
    BTreeMap<String, usize>,
);

impl Gateway {
    fn serves(&self, route: String, bytes: impl Into<Vec<u8>>) {
        self.0.lock().unwrap().0.insert(route, bytes.into());
    }

    /// The log of `documents`, each of its images' references in it too, all of it served, with
    /// the log's proof of each reference.
    fn publishes(&self, r: &Record, documents: &[Images<'_>]) {
        self.publishes_until(r, documents, None);
    }

    /// The same, the first image of each document accepted until `until` only.
    fn publishes_until(&self, r: &Record, documents: &[Images<'_>], until: Option<u64>) {
        let mut log = TestLog::new();
        let mut logged: Vec<(Vec<u8>, u64)> = Vec::new();
        for (serial, images) in (1..).zip(documents) {
            let mut listed = Vec::new();
            for (n, (reference, machines)) in images.iter().enumerate() {
                if !logged.iter().any(|(l, _)| l == reference) {
                    logged.push((reference.to_vec(), log.append(reference)));
                }
                let sha256 = sha256_hex(reference);
                self.signed(&format!("references/{sha256}.json"), reference, r.now);
                let mut image = json!({ "version": format!("0.{serial}.{n}"),
                    "reference_sha256": sha256, "machine_types": machines });
                if let (0, Some(until)) = (n, until) {
                    image["accepted_until_unix"] = until.into();
                }
                listed.push(image);
            }
            let document = json!({
                "schema": "x0ne-engine/service-pins/v1", "service": SERVICE, "serial": serial,
                "images": listed,
                "models": [{ "name": MODEL, "digest_hex": "ab".repeat(32) }],
            });
            let document = document.to_string().into_bytes();
            let named = Latest::of(SERVICE, serial, &document);
            log.append_entry(named.entry());
            let path = format!("service-pins/{}.json", crate::hex(&named.sha256));
            self.signed(&path, &document, r.now);
        }
        self.serves("/tlog/engine/checkpoint".into(), log.checkpoint_note(r.now));
        let tile = format!("/tlog/engine/tile/entries/000.p/{}", log.size());
        self.serves(tile, log.bundles(0).concat());
        for (reference, index) in &logged {
            self.serves(proof_route(reference), log.proof(*index, r.now));
        }
    }

    fn signed(&self, path: &str, bytes: &[u8], now: u64) {
        let signature = pins::sign_under_test_keys(bytes, now);
        self.serves(format!("/tlog/engine/{path}.sig"), signature);
        self.serves(format!("/tlog/engine/{path}"), bytes);
    }

    fn drops(&self, route: &str) {
        assert!(self.0.lock().unwrap().0.remove(route).is_some(), "{route}");
    }

    /// The next `times` requests of `route` are answered 429, as nginx's limits by address do.
    fn busy(&self, route: String, times: usize) {
        self.0.lock().unwrap().2.insert(route, times);
    }

    /// What is below the path `below` is answered once this is told of none.
    fn holds(&self, below: Option<&'static str>) {
        *self.1.lock().unwrap() = below;
    }

    /// The requests since the last call, without the nonce.
    fn asked(&self) -> Vec<String> {
        std::mem::take(&mut self.0.lock().unwrap().1)
    }

    fn asked_for_the_key(&self) -> usize {
        let asked = self.asked();
        asked.iter().filter(|a| a.contains("/key?")).count()
    }

    async fn listens(&self, r: &Record) -> String {
        for up in ["", "/up"] {
            self.serves(format!("/v2/e2e{up}/key"), r.doc.to_string());
            self.serves(format!("/v2/e2e{up}/collateral"), r.collateral.to_string());
        }
        let g = self.clone();
        let app = Router::new().fallback(move |uri: axum::http::Uri, headers: HeaderMap| {
            let g = g.clone();
            async move {
                let held = || {
                    g.1.lock()
                        .unwrap()
                        .is_some_and(|p| uri.path().starts_with(p))
                };
                while held() {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
                let mut g = g.0.lock().unwrap();
                let key = if headers.contains_key(header::AUTHORIZATION) {
                    " +key"
                } else {
                    ""
                };
                let (path, whole) = (uri.path().to_string(), uri.to_string());
                g.1.push(format!("{whole}{key}"));
                if let Some(times @ 1..) = g.2.get_mut(&whole) {
                    *times -= 1;
                    return StatusCode::TOO_MANY_REQUESTS.into_response();
                }
                let answer = g.0.get(&whole).or_else(|| g.0.get(&path)).cloned();
                match answer {
                    Some(bytes) => bytes.into_response(),
                    None => StatusCode::NOT_FOUND.into_response(),
                }
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        url
    }
}

fn proof_route(reference: &[u8]) -> String {
    proof_route_of(MODEL, reference)
}

fn proof_route_of(model: &str, reference: &[u8]) -> String {
    let sha256 = sha256_hex(reference);
    let model = urlencode(model);
    format!("/v2/e2e/tlog-proof?model={model}&reference={sha256}")
}

/// A source that follows the documents `g` serves at `url`, once it looked, and what moves its
/// clocks on.
async fn following(r: &Record, url: &str, dir: Option<&Path>) -> (Attested, Arc<Mutex<u64>>) {
    let http = gateway_client().unwrap();
    let served = GatewayLog {
        http: http.clone(),
        gateway: url.into(),
    };
    let past = Arc::new(Mutex::new(0));
    let (now, of) = (r.now, past.clone());
    let follow = Follow::open(served, SERVICE, None).unwrap();
    let watch = Arc::new(Watch::new(follow, move || {
        let past = *of.lock().unwrap();
        Now {
            unix: now + past,
            mono: Duration::from_secs(1000 + past),
        }
    }));
    watch.look().await;
    let (dev, dir) = (Some(r.dev.clone()), dir.map(Path::to_path_buf));
    let mut a = Attested::following(url, API_KEY, http, watch, dev, dir);
    a.recorded = Some(r.nonce);
    (a.with_clock(move || now), past)
}

/// The batch secret that a question sealed to `r`'s node by `a` carries, opened as the node
/// does; `a` verifies the node for each.
async fn secret_sealed(r: &Record, a: &Attested) -> Option<String> {
    let key = a.key(MODEL).await.map_err(|e| format!("{e:?}")).unwrap();
    let question = json!({ "model": MODEL, "messages": [{ "role": "user", "content": "hi" }] });
    let body = question.to_string();
    let (sealed, _) = key.seal(body.as_bytes(), &[3; 32], r.now).unwrap();
    // The seed the bench drew its node's key from: `write_a_cpu_td`.
    let node = x0ne_sdk::e2e::Gateway::from_seed(&[0x45; 32]);
    let opened: Value = serde_json::from_slice(&node.open(&sealed).unwrap().0.body).unwrap();
    assert_eq!(opened["messages"], question["messages"]);
    let secret = opened["x0ne"]["batch_secret"].as_str()?.to_string();
    let said = key.verified().to_string();
    assert!(!said.contains(&secret), "the secret is told: {said}");
    Some(secret)
}

/// SECURITY: a node that batches by its callers' secrets is sealed one by this proxy, the same for
/// the whole of a boot, however often its key is verified; another run of the proxy draws another,
/// and a node that does not batch is sealed none.
#[tokio::test]
async fn a_batching_node_is_sealed_one_secret_of_this_proxy_for_its_boot() {
    let of = |r: &Record| {
        let g = Gateway::default();
        g.publishes(r, &[&[(&r.reference, &[r.machine.as_str()])]]);
        g
    };
    let r = batched();
    let url = of(&r).listens(&r).await;
    let (a, _) = following(&r, &url, None).await;
    let first = secret_sealed(&r, &a).await.expect("a secret");
    assert_eq!(first.len(), 64, "{first}");
    assert_eq!(secret_sealed(&r, &a).await.as_ref(), Some(&first));
    let (other, _) = following(&r, &url, None).await;
    assert_ne!(secret_sealed(&r, &other).await, Some(first));
    let alone = record();
    let url = of(&alone).listens(&alone).await;
    let (a, _) = following(&alone, &url, None).await;
    assert_eq!(secret_sealed(&alone, &a).await, None);
}

/// SECURITY: a secret serves one boot of one model's node: a node started again has another
/// session key, and is sealed another secret.
#[tokio::test]
async fn another_boot_or_another_model_has_another_batch_secret() {
    let r = batched();
    let g = Gateway::default();
    let (a, _) = following(&r, &g.listens(&r).await, None).await;
    let first = a.secret_of(MODEL, &[1; 32]);
    assert_eq!(a.secret_of(MODEL, &[1; 32]), first);
    let elsewhere = a.secret_of("another", &[1; 32]);
    assert_ne!(elsewhere, first);
    let again = a.secret_of(MODEL, &[2; 32]);
    assert_ne!(again, first);
    assert_ne!(again, elsewhere);
    assert_eq!(a.secret_of("another", &[1; 32]), elsewhere);
}

/// The SHA-256 of the reference the record's key was verified on, or what was refused.
async fn runs(a: &Attested) -> Result<String, String> {
    match a.key(MODEL).await {
        Ok(key) => Ok(key.runs().unwrap().0.into()),
        Err(KeyRefusal::Unverified { why, detail, .. }) => Err(format!("{why}: {detail}")),
        Err(other) => panic!("{other:?}"),
    }
}

/// [`runs`], where the document names `images`.
async fn runs_of(images: Images<'_>) -> Result<String, String> {
    let r = record();
    let g = Gateway::default();
    g.publishes(&r, &[images]);
    let (a, _) = following(&r, &g.listens(&r).await, None).await;
    runs(&a).await
}

const NONE_OF_THEM: &str = "the node runs none of the images x0ne's signed document accepts";

fn none_of_them(r: Result<String, String>) {
    let said = r.unwrap_err();
    assert!(said.starts_with(NONE_OF_THEM), "{said}");
}

/// SECURITY: the node is held to each image accepted, wherever it is in the document, and to no
/// other image, nor to its own on a machine type the document does not give it.
#[tokio::test]
async fn a_node_is_held_to_the_images_accepted_and_to_no_other() {
    let r = record();
    let (own, other) = (r.reference.as_slice(), another(&r.reference));
    let machine: &[&str] = &[&r.machine];
    let own_runs = Ok(sha256_hex(own));
    assert_eq!(runs_of(&[(own, machine)]).await, own_runs);
    assert_eq!(
        runs_of(&[(&other, machine), (own, machine)]).await,
        own_runs
    );
    none_of_them(runs_of(&[(&other, machine)]).await);
    let elsewhere = ["a3-megagpu-8g"];
    none_of_them(runs_of(&[(own, &elsewhere), (&other, machine)]).await);
}

/// SECURITY: an image that the gateway gives no log proof of is left out, whatever the document
/// says of it: the reference is admitted under the log's proof, as one the pins name.
#[tokio::test]
async fn an_image_without_its_log_proof_is_left_out() {
    let r = record();
    let other = another(&r.reference);
    let machine: &[&str] = &[&r.machine];
    let g = Gateway::default();
    g.publishes(&r, &[&[(&r.reference, machine), (&other, machine)]]);
    let url = g.listens(&r).await;
    let fresh = || async { following(&r, &url, None).await.0 };
    g.drops(&proof_route(&r.reference));
    none_of_them(runs(&fresh().await).await);
    // Another entry's proof is not this image's.
    let mut log = TestLog::new();
    log.append(&other);
    g.serves(proof_route(&r.reference), log.proof(0, r.now));
    none_of_them(runs(&fresh().await).await);
    // Without any, the node is not asked for its key.
    g.drops(&proof_route(&r.reference));
    g.drops(&proof_route(&other));
    let a = fresh().await;
    g.asked();
    let said = runs(&a).await.unwrap_err();
    assert!(said.contains("gave no log proof of an image"), "{said}");
    assert_eq!(g.asked_for_the_key(), 0);
}

/// A gateway too busy to give the log proof says nothing of the image: it is asked once more, a
/// little later, and the question goes on. Until 2026-12-24 the first 429 refused the key, and
/// every question of the minute after it.
#[tokio::test]
async fn a_gateway_busy_for_the_log_proof_is_asked_once_more() {
    let r = record();
    let machine: &[&str] = &[&r.machine];
    let g = Gateway::default();
    g.publishes(&r, &[&[(&r.reference, machine)]]);
    let (a, _) = following(&r, &g.listens(&r).await, None).await;
    let route = proof_route(&r.reference);
    g.busy(route.clone(), 1);
    g.asked();
    assert_eq!(runs(&a).await, Ok(sha256_hex(&r.reference)));
    let asked = g.asked();
    assert_eq!(
        asked.iter().filter(|a| **a == route).count(),
        2,
        "{asked:?}"
    );
}

/// SECURITY: while it stays busy nothing is sealed and the node is not asked for its key; the
/// first question once it is free is served, not refused for the rest of a minute.
#[tokio::test]
async fn a_gateway_that_stays_busy_holds_up_no_question_after_it() {
    let r = record();
    let machine: &[&str] = &[&r.machine];
    let g = Gateway::default();
    g.publishes(&r, &[&[(&r.reference, machine)]]);
    let (a, _) = following(&r, &g.listens(&r).await, None).await;
    g.busy(proof_route(&r.reference), 2);
    g.asked();
    let refused = a.key(MODEL).await.map(drop);
    assert!(matches!(refused, Err(KeyRefusal::Busy)), "{refused:?}");
    assert_eq!(g.asked_for_the_key(), 0);
    assert_eq!(runs(&a).await, Ok(sha256_hex(&r.reference)));
}

/// An image left out because the gateway is busy may be the node's: the node is not said to run
/// none of the images accepted, and the log is not read again for it.
#[tokio::test]
async fn an_image_left_out_by_a_busy_gateway_is_not_held_against_the_node() {
    let r = record();
    let other = another(&r.reference);
    let machine: &[&str] = &[&r.machine];
    let g = Gateway::default();
    g.publishes(&r, &[&[(&other, machine), (&r.reference, machine)]]);
    let (a, _) = following(&r, &g.listens(&r).await, None).await;
    g.busy(proof_route(&r.reference), 2);
    g.asked();
    let refused = a.key(MODEL).await.map(drop);
    assert!(matches!(refused, Err(KeyRefusal::Busy)), "{refused:?}");
    let asked = g.asked();
    assert!(
        !asked.iter().any(|a| a.contains("/checkpoint")),
        "{asked:?}"
    );
    assert_eq!(runs(&a).await, Ok(sha256_hex(&r.reference)));
}

/// A node on an image the document does not name has the log read again, and is asked once more
/// when a later document names it: not twice in a minute, and never ahead of a question.
#[tokio::test]
async fn a_node_on_an_image_a_later_document_names_is_asked_again() {
    let r = record();
    let other = another(&r.reference);
    let machine: &[&str] = &[&r.machine];
    let first: Images<'_> = &[(&other, machine)];
    let second: Images<'_> = &[(&other, machine), (&r.reference, machine)];
    let g = Gateway::default();
    g.publishes(&r, &[first]);
    let (a, past) = following(&r, &g.listens(&r).await, None).await;
    g.publishes(&r, &[first, second]);
    g.asked();
    // The log was read a second ago.
    none_of_them(runs(&a).await);
    assert_eq!(g.asked_for_the_key(), 1);
    *past.lock().unwrap() = 60;
    assert!(a.key_if_up(MODEL).unwrap().await.is_err());
    let asked = g.asked();
    assert!(!asked.iter().any(|r| r.contains("/tlog/")), "{asked:?}");
    assert_eq!(runs(&a).await, Ok(sha256_hex(&r.reference)));
    assert_eq!(g.asked_for_the_key(), 2);
    // Withdrawn, and nothing later: the log is read again, and the node asked once.
    g.publishes(&r, &[first, second, first]);
    *past.lock().unwrap() = 120;
    a.follows().unwrap().look().await;
    *past.lock().unwrap() = 180;
    g.asked();
    none_of_them(runs(&a).await);
    let asked = g.asked();
    let of = |what: &str| asked.iter().filter(|a| a.contains(what)).count();
    assert_eq!((of("/key?"), of("/tlog/engine/checkpoint")), (1, 1));
}

/// SECURITY: a node refused for anything but its image is refused for that, in the refusal's own
/// words: the other images are not looked at for one that would take it, and the log is not read
/// again for it.
#[tokio::test]
async fn a_node_refused_for_another_reason_than_its_image_is_not_asked_again() {
    let r = record();
    let other = another(&r.reference);
    let machine: &[&str] = &[&r.machine];
    let g = Gateway::default();
    g.publishes(&r, &[&[(&r.reference, machine), (&other, machine)]]);
    let (mut a, past) = following(&r, &g.listens(&r).await, None).await;
    // The record does not answer this nonce.
    a.recorded = Some([7; 32]);
    *past.lock().unwrap() = 60;
    g.asked();
    let said = runs(&a).await.unwrap_err();
    assert!(!said.starts_with(NONE_OF_THEM), "{said}");
    assert!(said.contains("nonce"), "{said}");
    let asked = g.asked();
    let of = |what: &str| asked.iter().filter(|a| a.contains(what)).count();
    assert_eq!((of("/key?"), of("/tlog/engine/checkpoint")), (1, 0));
}

/// SECURITY: no node is asked for a key for a model the document does not name, and an image is
/// not looked at past the last second the document accepts it.
#[tokio::test]
async fn what_the_document_does_not_accept_now_has_no_key() {
    let r = record();
    let other = another(&r.reference);
    let machine: &[&str] = &[&r.machine];
    let g = Gateway::default();
    let images: Images<'_> = &[(&r.reference, machine), (&other, machine)];
    g.publishes_until(&r, &[images], Some(r.now + 60));
    let (a, past) = following(&r, &g.listens(&r).await, None).await;
    // The gateway gives the log's proof of the image for a model of its own naming.
    let proof = g.0.lock().unwrap().0[&proof_route(&r.reference)].clone();
    g.serves(proof_route_of("another:1b", &r.reference), proof);
    g.asked();
    assert!(a.key("another:1b").await.is_err());
    assert_eq!(g.asked_for_the_key(), 0);
    *past.lock().unwrap() = 60;
    assert_eq!(runs(&a).await, Ok(sha256_hex(&r.reference)));
    *past.lock().unwrap() = 61;
    none_of_them(runs(&a).await);
}

/// SECURITY: the API key goes to the node's routes alone: the log, the documents, the
/// references and the proofs are public, and asked for without it.
#[tokio::test]
async fn the_log_is_read_without_the_api_key() {
    let r = record();
    let machine: &[&str] = &[&r.machine];
    let g = Gateway::default();
    g.publishes(&r, &[&[(&r.reference, machine)]]);
    let (a, _) = following(&r, &g.listens(&r).await, None).await;
    runs(&a).await.unwrap();
    let asked = g.asked();
    let (with, without): (Vec<_>, Vec<_>) = asked.iter().partition(|a| a.ends_with(" +key"));
    assert!(with.iter().all(|a| !a.contains("tlog")), "{with:?}");
    assert_eq!(with.len(), 2, "{with:?}");
    assert!(without.iter().all(|a| a.contains("tlog")), "{without:?}");
    assert_eq!(without.len(), 7, "{without:?}");
}

/// What the gateway serves of the log is read within its bound, under a 200 only.
#[tokio::test]
async fn what_is_served_of_the_log_is_read_within_its_bound() {
    use crate::follow::Served as _;
    let g = Gateway::default();
    g.serves("/tlog/engine/checkpoint".into(), "12345");
    let served = GatewayLog {
        http: gateway_client().unwrap(),
        gateway: g.listens(&record()).await,
    };
    assert_eq!(served.get("checkpoint", 5).await, Ok(b"12345".to_vec()));
    assert!(served.get("checkpoint", 4).await.is_err());
    let absent = served.get("service-pins/absent.json", 5).await;
    assert_eq!(absent, Err("the gateway answered HTTP 404".into()));
}

/// Who follows a service has no pins: where the log proof of an image is too old, the refusal
/// speaks of the image, and of what to do without a pins file.
#[tokio::test]
async fn who_follows_a_service_is_not_told_of_pins() {
    let r = record();
    let machine: &[&str] = &[&r.machine];
    let g = Gateway::default();
    g.publishes(&r, &[&[(&r.reference, machine)]]);
    let (a, _) = following(&r, &g.listens(&r).await, None).await;
    // A cosignature of the TEST log holds 3650 days (x0ne-sdk, `test_log::MAX_AGE_S`): its last
    // second when the proof is looked at, past it once the node's two documents are here.
    let last = r.now + 3650 * 24 * 3600;
    let reads = std::sync::atomic::AtomicU64::new(0);
    let a = a.with_clock(move || {
        last + reads
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            .min(1)
    });
    let Err(KeyRefusal::Unverified { why, next, .. }) = a.key(MODEL).await.map(drop) else {
        panic!("not refused");
    };
    assert_eq!(why, "an image x0ne's signed document accepts was refused");
    let next = next.unwrap();
    assert!(next.starts_with("Its log proof is too old, or this machine's clock is wrong"));
    assert!(!next.contains("pins"), "{next}");
}

/// A key asked for while the later document is awaited is verified under that one: it waits for
/// it, and is not refused for want of a document.
#[tokio::test]
async fn a_key_asked_for_during_a_look_waits_for_its_end() {
    let r = record();
    let machine: &[&str] = &[&r.machine];
    let other = another(&r.reference);
    let (one, two): (Images, Images) = (&[(&other, machine)], &[(&r.reference, machine)]);
    let g = Gateway::default();
    g.publishes(&r, &[one]);
    let (a, _) = following(&r, &g.listens(&r).await, None).await;
    let watch = a.follows().unwrap().clone();
    g.publishes(&r, &[one, two]);
    g.holds(Some("/tlog/engine/service-pins/"));
    let looking = watch.clone();
    let look = tokio::spawn(async move { looking.look().await });
    while watch.accepted().is_ok() {
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let key = tokio::spawn(async move { runs(&a).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!key.is_finished());
    g.holds(None);
    assert_eq!(key.await.unwrap(), Ok(sha256_hex(&r.reference)));
    look.await.unwrap();
}
