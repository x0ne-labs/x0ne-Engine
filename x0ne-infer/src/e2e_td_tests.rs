//! The TD's `/v2/e2e/*` routes, caller to model on one host, no network: the
//! cloud TD's own server (`cloud_serve::serve_tls`, mutual TLS, the chat
//! handler with its padding, cadence and receipts) on the synthetic Intel of
//! `attest_v2::fixtures`; a carrier that holds the client's TLS key, relays
//! Intel's collateral from the (fake) PCS and, for a GPU-attested TD,
//! NVIDIA's verdict from the (fake) NRAS, and records every byte it moves;
//! and x0ne-sdk on the caller's side, which verifies the key document,
//! seals the question, opens the answer and checks its receipt.
//!
//! The TD binary has no simulated evidence source (`evidence.rs`): what runs
//! here is the library code `run_cloud` assembles, on `FakeTd` evidence, as
//! in `cloud_e2e_tests`. The model is scripted (`Scripted`), under the
//! catalog's digest for qwen3:0.6b; `qwen3_*` runs the real weights on CPU
//! and `wasm_*` the wasm32 build in Node (`scripts/e2e-local.sh`).

use crate::attest_v2::fixtures::{
    bucket_with_endorsed, fake_nras, fake_pcs, FakeIntel, FakeNvidia, FakePcs, FakeTd, NrasLie,
};
use crate::attest_v2::{attest_td, catalog_files, unb64, ModelReport, TdAnchors};
use crate::backend::{GenerationParams, LoadedModel};
use crate::binding::{BindingV2, SessionIdentity};
use crate::ccel::{Event, EV_IPL};
use crate::cloud_config::{CloudConfig, Loaded};
use crate::cloud_serve::{self, CloudParts, CloudState};
use crate::cpu_waits::{CpuWaits, Span};
use crate::e2e_gateway::REFUSED;
use crate::keys::ReleasedKey;
use crate::tls::TlsIdentity;
use axum::body::Bytes;
use axum::extract::{RawQuery, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use serde_json::{json, Value};
use std::sync::atomic::Ordering::SeqCst;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use x0ne_sdk::attest::{self, Collateral, KeyDocument, Policy};
use x0ne_sdk::e2e::{Client, Gateway, Pending};
use x0ne_sdk::ohttp;

/// When the first byte, the first text and the end come, ignored.
mod measure_first_text;
/// Measures of what caps the sealed path, ignored.
mod measure_sealed_rate;
/// The sealed stream a carrier meters.
mod metered;
/// The same stream, read by x0ne-sdk: Rust, C ABI, wasm.
mod metered_client;

const MODEL: &str = "qwen3:0.6b";
/// The machine type the image reference names and Google's vendored
/// endorsement lists.
const MACHINE: &str = "a3-highgpu-1g";

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn b64(b: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(b)
}

/// Deterministic but distinct 32-byte values, one per call.
fn test_random() -> [u8; 32] {
    use sha2::{Digest, Sha256};
    static N: AtomicU64 = AtomicU64::new(1 << 40);
    Sha256::digest(N.fetch_add(1, SeqCst).to_le_bytes()).into()
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

/// The served-model digest the catalog pins for [`MODEL`].
fn catalog_digest() -> String {
    digest_of(MODEL)
}

/// The served-model digest the catalog pins for `name`.
fn digest_of(name: &str) -> String {
    crate::registry::Catalog::embedded()
        .get(name)
        .unwrap()
        .digest_sha256
        .clone()
        .expect("the catalog pins the served digest")
}

// ── The model ────────────────────────────────────────────────────────────────

/// The question the caller asks, and the word of it a carrier would look for.
const QUESTION: &str = "Which quay of Lyon-Perrache does the 7:42 to Grenoble leave from?";
const QUESTION_NEEDLE: &[u8] = b"Perrache";
/// The scripted model's answer to [`QUESTION`]; no word of it is in the question.
const ANSWER: &str = "Quai Fourvirelle, voie onze.";
const ANSWER_NEEDLE: &[u8] = b"Fourvirelle";

/// A question of another subject whose answer is twenty times longer.
const LONG_QUESTION: &str = "How did the Thirty Years War end, and who signed for whom?";
const LONG_NEEDLE: &[u8] = b"Osnabruck";

/// The scripted model's answer to [`LONG_QUESTION`]: about 600 bytes.
fn long_answer() -> String {
    "Two treaties signed at Munster and Osnabruck in October 1648 ended it:      the Emperor, Sweden and France settled their claims, the princes kept      their own churches, and the Dutch Republic left the Empire for good. "
        .repeat(3)
}

/// A question whose answer [`Scripted`] streams in 34 words of 63 bytes:
/// at L = 256 its last event is queued at the 16th tick, and its rest
/// leaves in the final chunk.
const FULL_QUESTION: &str = "Where did the Empire's diet sit for good after 1663?";
const FULL_NEEDLE: &[u8] = b"Ratisbonne";

fn full_answer() -> String {
    (0..34)
        .map(|i| format!("{i:02}{} ", "Ratisbonne".repeat(6)))
        .collect()
}

/// A question whose template takes [`LATE_TEMPLATE`], before its stream's
/// clock is made, and whose generation then takes [`LATE_GENERATION`]: on
/// the wall clock it ends after the 16th tick since its request; on its
/// stream's clock, which started 7 ticks late, before the 16th chunk.
const LATE_QUESTION: &str = "Which bridge of Lyon did the 1840 flood take first?";
const LATE_TEMPLATE: Duration = Duration::from_millis(800);
const LATE_GENERATION: Duration = Duration::from_millis(1_150);

/// Questions that make [`Scripted`] panic: in its chat template, before
/// the model's turn, or in its generation, during it.
const PANIC_IN_TEMPLATE: &str = "scripted panic in the template";
const PANIC_IN_GENERATION: &str = "scripted panic in the generation";

fn question(text: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({ "messages": [{ "role": "user", "content": text }] })).unwrap()
}

/// The model of `make ci`: no weights, the catalog's digest for [`MODEL`].
/// It answers [`ANSWER`] to a prompt holding [`QUESTION`], "?" to any other,
/// counts its generations, and panics on [`PANIC_IN_TEMPLATE`] and
/// [`PANIC_IN_GENERATION`].
struct Scripted {
    runs: Arc<AtomicUsize>,
}

impl LoadedModel for Scripted {
    fn generate(
        &self,
        prompt: &crate::prompt::Prompt,
        _max_tokens: usize,
    ) -> anyhow::Result<(String, (u32, u32))> {
        self.runs.fetch_add(1, SeqCst);
        assert!(
            !prompt.as_str().contains(PANIC_IN_GENERATION),
            "scripted panic"
        );
        let text = if prompt.as_str().contains(QUESTION) {
            ANSWER.to_string()
        } else if prompt.as_str().contains(LONG_QUESTION) {
            long_answer()
        } else if prompt.as_str().contains(FULL_QUESTION) {
            full_answer()
        } else {
            "?".to_string()
        };
        Ok((text, (12, 6)))
    }
    /// Word by word, 5 ms apart: a stream whose length and pace follow its text.
    fn generate_streaming(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &GenerationParams,
        sink: &mut dyn crate::backend::TokenSink,
    ) -> anyhow::Result<crate::backend::Completion> {
        let c = self.generate_with(prompt, params)?;
        if prompt.as_str().contains(LATE_QUESTION) {
            std::thread::sleep(LATE_GENERATION);
        }
        if sink.started().is_break() || !sink.alive() {
            return Err(crate::backend::Cancelled.into());
        }
        for word in c.text.split_inclusive(' ') {
            std::thread::sleep(Duration::from_millis(5));
            if sink.delta(word).is_break() {
                return Err(crate::backend::Cancelled.into());
            }
        }
        Ok(c)
    }
    fn chat_prompt(&self, messages: &[crate::server::ChatMessage]) -> crate::prompt::Prompt {
        assert!(
            !messages
                .iter()
                .any(|m| m.content.contains(PANIC_IN_TEMPLATE)),
            "scripted panic"
        );
        if messages.iter().any(|m| m.content.contains(LATE_QUESTION)) {
            std::thread::sleep(LATE_TEMPLATE);
        }
        crate::server::chat_prompt(messages)
    }
    fn model_digest_hex(&self) -> String {
        catalog_digest()
    }
    fn compute_device(&self) -> String {
        "cpu".into()
    }
    fn isolation(&self) -> crate::backend::Isolation {
        crate::backend::Isolation::NONE_OF_IT
    }
}

type Maker = Arc<dyn Fn(&ReleasedKey) -> anyhow::Result<Box<dyn LoadedModel>> + Send + Sync>;

fn scripted(runs: &Arc<AtomicUsize>) -> Maker {
    let runs = runs.clone();
    Arc::new(move |_| Ok(Box::new(Scripted { runs: runs.clone() }) as Box<dyn LoadedModel>))
}

// ── The TD ───────────────────────────────────────────────────────────────────

/// The synthetic Intel, NVIDIA and PCS of one test.
/// Our Google's root, the signer of the honest TD's endorsement.
fn google_root() -> Vec<u8> {
    crate::gce_endorsement::tests::fake_google::fake_google()
        .root_der
        .clone()
}

/// The image reference of `reference::tests`, RTMR0 pinned to the boot of
/// the synthetic firmware (`FakeTd::honest`), our Google's root named.
fn reference_json() -> Vec<u8> {
    let spki = crate::tls::spki_sha256_of_cert(&google_root()).unwrap();
    serde_json::to_vec(&crate::reference::tests::endorsed_reference(
        &hex(&spki),
        MACHINE,
        crate::reference::tests::rtmr0_pins(),
    ))
    .unwrap()
}

struct Lab {
    intel: Arc<FakeIntel>,
    nvidia: Arc<FakeNvidia>,
    pcs: FakePcs,
    /// Google's bucket, mirrored: our Google's endorsement of the honest
    /// TD's firmware, and the binary (`bucket_with_endorsed`).
    bucket: String,
    /// NVIDIA's NRAS, simulated: what the carrier asks for a GPU TD's documents.
    nras: String,
    /// Answers that NRAS gave.
    nras_answers: Arc<AtomicUsize>,
    /// The tick the lab's TDs pad at: production's, unless the test took
    /// [`Lab::short_tick`].
    tick: crate::padding::Tick,
}

impl Lab {
    async fn new() -> Self {
        let intel = Arc::new(FakeIntel::new());
        let pcs = fake_pcs(&intel, Some(now())).await;
        let nvidia = Arc::new(FakeNvidia::new());
        let (nras, nras_answers) = fake_nras(nvidia.clone(), NrasLie::None).await;
        Self {
            intel,
            nvidia,
            pcs,
            bucket: bucket_with_endorsed().await,
            nras,
            nras_answers,
            tick: crate::padding::Tick::PRODUCTION,
        }
    }

    /// The same lab, its TDs padding at [`crate::padding::Tick::SHORT`]: for
    /// a test that asserts no time, no number of chunks and no size of ticks.
    #[must_use]
    fn short_tick(mut self) -> Self {
        self.tick = crate::padding::Tick::SHORT;
        self
    }

    fn td_anchors(&self) -> TdAnchors {
        TdAnchors {
            tdx: self.intel.anchor(),
            nras_intermediate_pins: self.nvidia.intermediate_pins(),
            tcb_policy: crate::tcb::TcbPolicy::production(),
            root_crl_url: self.pcs.root_crl_url.clone(),
            snp: crate::snp::SnpAnchors::production(),
            snp_policy: crate::snp::SnpPolicy::default(),
            egress: crate::nras_http::Egress::Direct,
        }
    }

    fn honest(&self) -> FakeTd {
        FakeTd::honest(self.intel.clone(), self.nvidia.clone(), now())
    }

    /// The caller's policy for the honest image: the synthetic Intel root,
    /// Google's root, the image reference of `reference::tests` (the log
    /// `FakeTd::honest` replays), signed by the TEST archive key and shown
    /// in the TEST log, and the machine type; `transparent`; no pin.
    fn reference_only(&self) -> Policy {
        let json = reference_json();
        let (signature, tlog_proof) = attest::sign_reference_under_test_keys(&json, now());
        let reference = attest::admit_reference_under_test_keys(
            &attest::SignedReference {
                json: &json,
                signature: &signature,
                tlog_proof: &tlog_proof,
            },
            &mut attest::LogMemory::new(),
            None,
            now(),
        )
        .expect("the lab's reference, signed and logged");
        Policy {
            anchor: x0ne_sdk::TrustAnchor::RootDer(self.intel.root_der.clone()),
            gce_root_der: google_root(),
            // A simulated TD serves on the CPU: the tests' `attest=cpu` (x0ne-sdk `test-anchor`).
            attest: x0ne_sdk::attest::Attest::Cpu,
            ..Policy::production(reference, MACHINE)
        }
    }

    /// [`Self::reference_only`], `td`'s MRTD and RTMR1..3 pinned on top.
    fn policy(&self, td: &FakeTd) -> Policy {
        let r = td.rtmr();
        self.reference_only().pinned(td.mrtd, [r[1], r[2], r[3]])
    }

    /// [`Self::policy`] under `attest=cpu+gpu`, this lab's NVIDIA
    /// intermediate pinned in place of NVIDIA's two.
    fn gpu_policy(&self, td: &FakeTd) -> Policy {
        let mut p = self.policy(td);
        p.attest = attest::Attest::CpuGpu;
        p.nras_pins = vec![x0ne_sdk::nras_test_pin(&self.nvidia.intermediate_der()).unwrap()];
        p
    }
}

/// What a test sets on its TD.
struct Spec {
    td: FakeTd,
    gpu: bool,
    model: Maker,
    max_completion_tokens: usize,
    quote_limits: cloud_serve::QuoteLimits,
}

/// A running TD and the client TLS identity its config pins.
struct Td {
    state: Arc<CloudState>,
    endpoint: String,
    carrier_tls: Arc<TlsIdentity>,
    /// Seconds the host moves the TD's wall clock by (`CloudState::clock`).
    clock_skew: Arc<AtomicI64>,
}

/// The TD `run_cloud` assembles, on `spec.td`'s synthetic evidence, serving
/// `spec.model` under the catalog's name and digest for [`MODEL`].
async fn start_td(lab: &Lab, spec: Spec) -> Td {
    start_td_drawing(lab, spec, Arc::new(test_random)).await
}

/// [`start_td`] with the TD's salt source given.
async fn start_td_drawing(
    lab: &Lab,
    spec: Spec,
    salt_source: Arc<dyn Fn() -> [u8; 32] + Send + Sync>,
) -> Td {
    // A day: a caller whose clock is an hour ahead still seals (the SDK
    // refuses within a minute of the end), and the TD judges its Date.
    start_td_lasting(lab, spec, salt_source, 86_400).await
}

/// [`start_td_drawing`] with a session that ends `session_secs` from now.
async fn start_td_lasting(
    lab: &Lab,
    spec: Spec,
    salt_source: Arc<dyn Fn() -> [u8; 32] + Send + Sync>,
    session_secs: u64,
) -> Td {
    start_td_of(MODEL, lab, spec, salt_source, session_secs).await
}

/// [`start_td_lasting`] of a session of the catalog's model `name`.
async fn start_td_of(
    name: &str,
    lab: &Lab,
    spec: Spec,
    salt_source: Arc<dyn Fn() -> [u8; 32] + Send + Sync>,
    session_secs: u64,
) -> Td {
    let carrier_tls = TlsIdentity::generate("carrier").unwrap();
    let attest = if spec.gpu { "cpu+gpu" } else { "cpu" };
    let config: Loaded = CloudConfig::new(
        name,
        carrier_tls.spki_sha256(),
        test_random(),
        now() + session_secs,
        attest,
        443,
        spec.max_completion_tokens,
    )
    .to_loaded()
    .unwrap();
    let catalog = crate::registry::Catalog::embedded();
    let model = ModelReport {
        name: name.into(),
        digest_hex: digest_of(name),
        files: catalog_files(catalog.get(name).unwrap()),
    };
    let identity = SessionIdentity::generate(test_random(), test_random());
    let tls = TlsIdentity::generate("td").unwrap();
    let binding = BindingV2::of(&identity, tls.spki_sha256(), config.sha256);
    let (gpu, anchors, pcs) = (spec.gpu, lab.td_anchors(), lab.pcs.base_url.clone());
    let attestation = attest_td(&spec.td, &binding, gpu, &pcs, &anchors, &|| now())
        .await
        .unwrap_or_else(|e| panic!("the fake TD attests honestly: {e}"));
    let td = Arc::new(spec.td);
    let evidence: Arc<dyn crate::attest_v2::TdEvidence> = td.clone();
    let refresh: cloud_serve::Refresh = Box::new(move || {
        let (td, anchors, pcs) = (td.clone(), anchors.clone(), pcs.clone());
        Box::pin(async move { attest_td(&*td, &binding, gpu, &pcs, &anchors, &|| now()).await })
    });
    let make = spec.model;
    let loader: cloud_serve::Loader = Box::new(move |key: &ReleasedKey| make(key));
    let client_spki = config.config.client_spki();
    let clock_skew = Arc::new(AtomicI64::new(0));
    let skew = clock_skew.clone();
    let e2e = crate::e2e_gateway::E2e::from_seed(&test_random(), binding, &config.bytes).unwrap();
    let state = CloudState::new(CloudParts {
        identity,
        binding,
        config,
        model,
        version: "test".into(),
        max_completion_tokens: spec.max_completion_tokens,
        attestation,
        evidence,
        refresh,
        loader,
        gpu_ready: Box::new(|| Some(cloud_serve::NVML_CC_ACCEPTING_CLIENT_REQUESTS_TRUE)),
        serving: crate::server::Serving {
            // As `main.rs`: no queue, a busy model is a 503 at once.
            admission: crate::server::Admission::cloud(),
            stream_head: crate::server::StreamHead::AtFirstTick,
            tick: lab.tick,
            ..crate::server::Serving::default()
        },
        salt_source,
        clock: Arc::new(move || now().saturating_add_signed(skew.load(SeqCst))),
        // Both gates on the limits the test names.
        quote_limits: cloud_serve::GateLimits::both(spec.quote_limits),
        handshake_limits: cloud_serve::HandshakeLimits::default(),
        standing: Arc::new(crate::tcb_standing::PlatformStanding::verified_at(
            now(),
            crate::tcb::TcbPolicy::production(),
        )),
        recipient: None,
        e2e,
        timeline: Arc::new(crate::startup::Timeline::quiet()),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = listener.local_addr().unwrap().to_string();
    let tls_config = crate::tls::server_config(&tls, client_spki).unwrap();
    tokio::spawn(cloud_serve::serve_tls(listener, tls_config, state.clone()));
    Td {
        state,
        endpoint,
        carrier_tls: Arc::new(carrier_tls),
        clock_skew,
    }
}

/// An honest TD on the scripted model, its model key released and loaded.
async fn ready_td(lab: &Lab, runs: &Arc<AtomicUsize>) -> Td {
    let td = start_td(
        lab,
        Spec {
            td: lab.honest(),
            gpu: false,
            model: scripted(runs),
            max_completion_tokens: 64,
            quote_limits: cloud_serve::QuoteLimits::default(),
        },
    )
    .await;
    release_and_wait(&td).await;
    td
}

type Send1 = hyper::client::conn::http1::SendRequest<axum::body::Body>;

/// One mutual-TLS connection to `endpoint` under the client key `tls`.
async fn mtls(endpoint: &str, tls: &TlsIdentity) -> Send1 {
    mtls_on(tokio::net::TcpStream::connect(endpoint).await.unwrap(), tls).await
}

/// [`mtls`] on a connection already open.
async fn mtls_on(tcp: tokio::net::TcpStream, tls: &TlsIdentity) -> Send1 {
    let cfg = crate::tls::client_config(tls, crate::tls::ServerPin::new()).unwrap();
    let name = rustls::pki_types::ServerName::try_from("127.0.0.1").unwrap();
    let tls = tokio_rustls::TlsConnector::from(Arc::new(cfg))
        .connect(name, tcp)
        .await
        .unwrap();
    let (send, conn) = hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(tls))
        .await
        .unwrap();
    tokio::spawn(conn);
    send
}

/// What came back: status, its headers as sent, body.
struct Reply {
    status: u16,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Reply {
    fn content_type(&self) -> &str {
        self.headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    }
}

/// One request on the connection `send`.
async fn request(
    send: &mut Send1,
    method: &str,
    path: &str,
    ctype: Option<&str>,
    body: Vec<u8>,
) -> Reply {
    referenced_request(send, method, path, ctype, None, body).await
}

/// [`request`] with a carrier's usage reference, when it has one.
async fn referenced_request(
    send: &mut Send1,
    method: &str,
    path: &str,
    ctype: Option<&str>,
    reference: Option<&str>,
    body: Vec<u8>,
) -> Reply {
    let mut req = axum::http::Request::builder()
        .method(method)
        .uri(path)
        .header(header::HOST, "td");
    if let Some(ct) = ctype {
        req = req.header(header::CONTENT_TYPE, ct);
    }
    if let Some(reference) = reference {
        req = req.header(x0ne_sdk::usage::REFERENCE_HEADER, reference);
    }
    let req = req.body(axum::body::Body::from(body)).unwrap();
    send.ready().await.unwrap();
    let resp = send.send_request(req).await.unwrap();
    let status = resp.status().as_u16();
    let headers = resp.headers().clone();
    let body = axum::body::to_bytes(axum::body::Body::new(resp.into_body()), 8 << 20)
        .await
        .unwrap()
        .to_vec();
    Reply {
        status,
        headers,
        body,
    }
}

/// The floor of a stream's refusal, which a whole answer's no longer waits.
fn floor() -> Duration {
    crate::stream::TICK * u32::try_from(crate::padding::MIN_TICKS).unwrap()
}

/// How far past the floor a refusal may arrive: scheduling and the hops,
/// never a second floor nor a model run.
const CADENCE_SLACK: Duration = Duration::from_millis(500);

/// One request on a fresh connection to the TD.
async fn call(td: &Td, method: &str, path: &str, ctype: Option<&str>, body: Vec<u8>) -> Reply {
    let mut send = mtls(&td.endpoint, &td.carrier_tls).await;
    request(&mut send, method, path, ctype, body).await
}

/// The key released, the model loaded: `/v2/ready` says so.
async fn release_and_wait(td: &Td) {
    let key = crate::channel_key::KeyRequest::to_json(&[9u8; 32]).into_bytes();
    let r = call(td, "POST", "/v2/key", Some("application/json"), key).await;
    assert_eq!(r.status, 202, "{}", String::from_utf8_lossy(&r.body));
    let deadline = Instant::now() + Duration::from_secs(600);
    loop {
        let r = call(td, "GET", "/v2/ready", None, vec![]).await;
        let v: Value = serde_json::from_slice(&r.body).unwrap();
        if v["ready"] == true {
            return;
        }
        assert!(v["state"] != "failed", "{v}");
        assert!(Instant::now() < deadline, "not ready: {v}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

// ── The carrier ──────────────────────────────────────────────────────────────

/// What the carrier does to what it carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tamper {
    None,
    /// One bit of the quote's MRTD flipped in the key document.
    FlipQuote,
    /// Its own OHTTP key in the document, next to the TD's quote.
    OwnKey,
    /// Another receipt key in the document.
    OtherReceiptKey,
    /// One bit of the sealed request flipped.
    FlipRequest,
    /// One bit of the sealed answer flipped.
    FlipResponse,
    /// The GPU evidence dropped from the key document, NRAS's verdict on it
    /// with it: a CPU document as far as its fields go.
    DropGpu,
    /// The usage reference of a sealed request, kept from the TD.
    DropReference,
}

/// One recorded byte stream: a direction of a TCP connection, or one
/// exchange the carrier had in clear with the TD.
type Streams = Arc<Mutex<Vec<(String, Arc<Mutex<Vec<u8>>>)>>>;

fn stream(seen: &Streams, label: String) -> Arc<Mutex<Vec<u8>>> {
    let bytes = Arc::new(Mutex::new(Vec::new()));
    seen.lock().unwrap().push((label, bytes.clone()));
    bytes
}

/// Everything recorded so far, one buffer per stream.
fn recorded(seen: &Streams) -> Vec<(String, Vec<u8>)> {
    seen.lock()
        .unwrap()
        .iter()
        .map(|(l, b)| (l.clone(), b.lock().unwrap().clone()))
        .collect()
}

async fn pump(
    mut from: tokio::net::tcp::OwnedReadHalf,
    mut to: tokio::net::tcp::OwnedWriteHalf,
    into: Arc<Mutex<Vec<u8>>>,
) {
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = match from.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        into.lock().unwrap().extend_from_slice(&buf[..n]);
        if to.write_all(&buf[..n]).await.is_err() {
            break;
        }
    }
    let _ = to.shutdown().await;
}

/// A TCP relay to `upstream` that records both directions of every
/// connection under `name`. Its address.
async fn tap(upstream: String, seen: Streams, name: &'static str) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    tokio::spawn(async move {
        let mut n = 0;
        while let Ok((client, _)) = listener.accept().await {
            n += 1;
            let Ok(server) = tokio::net::TcpStream::connect(&upstream).await else {
                continue;
            };
            let up = stream(&seen, format!("{name} #{n} up"));
            let down = stream(&seen, format!("{name} #{n} down"));
            let ((cr, cw), (sr, sw)) = (client.into_split(), server.into_split());
            tokio::spawn(pump(cr, sw, up));
            tokio::spawn(pump(sr, cw, down));
        }
    });
    addr
}

struct CarrierState {
    /// The TD, through the tap that records the TLS bytes.
    td: String,
    tls: Arc<TlsIdentity>,
    pcs: String,
    /// Where the carrier fetches Intel's root CA CRL (the relay's
    /// `attest::ROOT_CA_CRL_URL`, here the fake PCS's).
    root_crl: String,
    /// The mirror of Google's bucket the endorsement URL is rebased on.
    bucket: String,
    /// NRAS: where the carrier POSTs what the caller asks, and fetches the JWKS.
    nras: String,
    seen: Streams,
    tamper: Mutex<Tamper>,
    collateral: tokio::sync::Mutex<Option<Collateral>>,
}

/// The carrier: plain HTTP towards the caller, mutual TLS towards the TD
/// (one connection per request: one quote each), Intel's collateral relayed
/// from PCS. It reads all it carries; `seen` holds all of it.
struct Carrier {
    url: String,
    seen: Streams,
    state: Arc<CarrierState>,
}

impl Carrier {
    async fn start(lab: &Lab, td: &Td) -> Self {
        let seen: Streams = Arc::default();
        let td_tap = tap(td.endpoint.clone(), seen.clone(), "carrier-td TLS").await;
        let state = Arc::new(CarrierState {
            td: td_tap,
            tls: td.carrier_tls.clone(),
            pcs: lab.pcs.base_url.clone(),
            root_crl: lab.pcs.root_crl_url.clone(),
            bucket: lab.bucket.clone(),
            nras: lab.nras.clone(),
            seen: seen.clone(),
            tamper: Mutex::new(Tamper::None),
            collateral: tokio::sync::Mutex::new(None),
        });
        let app = Router::new()
            .route("/v2/e2e/key", get(carried_key))
            .route("/v2/e2e/collateral", get(carried_collateral))
            .route("/v2/e2e/nras", post(carried_nras))
            .route("/v2/e2e/chat", post(carried_chat))
            .route("/v1/chat/completions", post(carried_clear_chat))
            .with_state(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let carrier = listener.local_addr().unwrap().to_string();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let front = tap(carrier, seen.clone(), "caller-carrier HTTP").await;
        Self {
            url: format!("http://{front}"),
            seen,
            state,
        }
    }

    fn tamper(&self, t: Tamper) {
        *self.state.tamper.lock().unwrap() = t;
    }
}

/// The request to the TD, in clear as the carrier holds it, recorded with
/// the answer.
async fn forward(
    c: &CarrierState,
    method: &str,
    uri: &str,
    ctype: Option<&str>,
    body: Vec<u8>,
) -> Reply {
    forward_referenced(c, method, uri, ctype, None, body).await
}

/// [`forward`] with the caller's usage reference, when it gave one.
async fn forward_referenced(
    c: &CarrierState,
    method: &str,
    uri: &str,
    ctype: Option<&str>,
    reference: Option<&str>,
    body: Vec<u8>,
) -> Reply {
    let sent = stream(&c.seen, format!("carrier->td clear {method} {uri}"));
    {
        let mut s = sent.lock().unwrap();
        s.extend_from_slice(
            format!("{method} {uri}\r\ncontent-type: {ctype:?}\r\n\r\n").as_bytes(),
        );
        s.extend_from_slice(&body);
    }
    let mut send = mtls(&c.td, &c.tls).await;
    let reply = referenced_request(&mut send, method, uri, ctype, reference, body).await;
    let got = stream(&c.seen, format!("td->carrier clear {method} {uri}"));
    {
        let mut g = got.lock().unwrap();
        g.extend_from_slice(format!("{}\r\n", reply.status).as_bytes());
        for (k, v) in &reply.headers {
            g.extend_from_slice(k.as_str().as_bytes());
            g.extend_from_slice(b": ");
            g.extend_from_slice(v.as_bytes());
            g.extend_from_slice(b"\r\n");
        }
        g.extend_from_slice(b"\r\n");
        g.extend_from_slice(&reply.body);
    }
    reply
}

fn relay(reply: Reply, body: Vec<u8>) -> Response {
    let ct = reply.content_type().to_string();
    (
        StatusCode::from_u16(reply.status).unwrap(),
        [(header::CONTENT_TYPE, ct)],
        body,
    )
        .into_response()
}

async fn carried_key(State(c): State<Arc<CarrierState>>, RawQuery(q): RawQuery) -> Response {
    let uri = format!("/v2/e2e/key?{}", q.unwrap_or_default());
    let reply = forward(&c, "GET", &uri, None, vec![]).await;
    let tamper = *c.tamper.lock().unwrap();
    if reply.status != 200 || tamper == Tamper::None {
        let body = reply.body.clone();
        return relay(reply, body);
    }
    let mut doc: KeyDocument = serde_json::from_slice(&reply.body).unwrap();
    match tamper {
        Tamper::FlipQuote => {
            let mut quote = unb64(&doc.quote_b64).unwrap();
            // The TD report's MRTD: header 48 bytes, then 136 into the body.
            quote[48 + 136] ^= 0x01;
            doc.quote_b64 = b64(&quote);
        }
        Tamper::OwnKey => doc.key_config_b64 = b64(&Gateway::from_seed(&[0xCA; 32]).key_config()),
        Tamper::OtherReceiptKey => {
            doc.session_pubkey_hex = hex(&SessionIdentity::generate([0xCB; 32], [0; 32])
                .public_key()
                .to_bytes());
        }
        Tamper::DropGpu => {
            doc.gpu_evidence_list = None;
            doc.nras_answer = None;
            doc.nras_jwks = None;
        }
        _ => {}
    }
    let body = serde_json::to_vec(&doc).unwrap();
    relay(reply, body)
}

/// Intel's collateral for the TD's platform, from PCS: the FMSPC and the
/// CRL's CA read from the quote of the TD's attestation document; Intel's
/// root CA CRL; Google's endorsement of the quote's MRTD, from the URL the
/// SDK names (`attest::gce_endorsement_url`) on the bucket's mirror, a 404
/// relayed empty as the SDK expects; the firmware binary that endorsement
/// names (`attest::gce_firmware_url`), the same way.
async fn carried_collateral(State(c): State<Arc<CarrierState>>) -> Json<Collateral> {
    let mut cached = c.collateral.lock().await;
    if let Some(col) = &*cached {
        return Json(col.clone());
    }
    let doc = forward(&c, "GET", "/v2/attestation", None, vec![]).await;
    let doc: Value = serde_json::from_slice(&doc.body).unwrap();
    let quote = unb64(doc["tdx"]["quote_b64"].as_str().unwrap()).unwrap();
    let fmspc = attest::fmspc_hex(&quote).unwrap();
    let ca = attest::pck_crl_ca(&quote).unwrap();
    let fetch = crate::nras_http::fetch_pcs_collateral;
    let direct = crate::nras_http::Egress::Direct;
    let (tcb_info, tcb_info_chain_pem) = fetch(&crate::tcb::pcs_tcb_url(&c.pcs, &fmspc), &direct)
        .await
        .unwrap();
    let (qe_identity, qe_identity_chain_pem) =
        fetch(&crate::tcb::pcs_qe_identity_url(&c.pcs), &direct)
            .await
            .unwrap();
    let standard = crate::tcb::PcsUpdate::Standard;
    let (tcb_info_standard, tcb_info_standard_chain_pem) = fetch(
        &crate::tcb::pcs_tcb_url_for(&c.pcs, &fmspc, standard),
        &direct,
    )
    .await
    .unwrap();
    let (qe_identity_standard, qe_identity_standard_chain_pem) = fetch(
        &crate::tcb::pcs_qe_identity_url_for(&c.pcs, standard),
        &direct,
    )
    .await
    .unwrap();
    let crl = crate::nras_http::fetch_pcs_der(&crate::tcb::pcs_pck_crl_url(&c.pcs, ca), &direct)
        .await
        .unwrap();
    let root_crl = crate::nras_http::fetch_pcs_der(&c.root_crl, &direct)
        .await
        .unwrap();
    let mirrored = attest::gce_endorsement_url(&quote).unwrap();
    let http = reqwest::Client::builder().no_proxy().build().unwrap();
    let from_bucket = |url: String| {
        let http = http.clone();
        let bucket = c.bucket.clone();
        async move {
            let mirrored = url
                .strip_prefix(crate::gce_endorsement::BUCKET_BASE_URL)
                .map(|path| format!("{bucket}{path}"))
                .expect("the URL is Google's bucket");
            let resp = http.get(&mirrored).send().await.unwrap();
            match resp.status().as_u16() {
                200 => resp.bytes().await.unwrap().to_vec(),
                404 => Vec::new(),
                other => panic!("bucket answered {other}"),
            }
        }
    };
    let endorsement = from_bucket(mirrored).await;
    let firmware = if endorsement.is_empty() {
        Vec::new()
    } else {
        from_bucket(attest::gce_firmware_url(&endorsement).unwrap()).await
    };
    let jwks = http
        .get(format!("{}/.well-known/jwks.json", c.nras))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let col = Collateral {
        tcb_info,
        tcb_info_chain_pem,
        qe_identity,
        qe_identity_chain_pem,
        tcb_info_standard,
        tcb_info_standard_chain_pem,
        qe_identity_standard,
        qe_identity_standard_chain_pem,
        pck_crl_der_b64: b64(&crl),
        root_ca_crl_der_b64: b64(&root_crl),
        gce_endorsement_b64: b64(&endorsement),
        gce_firmware_b64: b64(&firmware),
        nras_answer: String::new(),
        nras_jwks: jwks,
    };
    *cached = Some(col.clone());
    Json(col)
}

/// The caller's NRAS request (`attest::nras_request`), POSTed to NRAS as it
/// came, NRAS's answer returned as it came: NVIDIA signs it, the caller
/// checks it. Recorded, as all the carrier moves.
async fn carried_nras(State(c): State<Arc<CarrierState>>, body: Bytes) -> Response {
    stream(&c.seen, "carrier->nras".into())
        .lock()
        .unwrap()
        .extend_from_slice(&body);
    let answer = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .post(format!("{}/v4/attest/gpu", c.nras))
        .header("content-type", "application/json")
        .body(body.to_vec())
        .send()
        .await
        .unwrap();
    let status = StatusCode::from_u16(answer.status().as_u16()).unwrap();
    let body = answer.bytes().await.unwrap().to_vec();
    stream(&c.seen, "nras->carrier".into())
        .lock()
        .unwrap()
        .extend_from_slice(&body);
    (status, [(header::CONTENT_TYPE, "application/json")], body).into_response()
}

async fn carried_chat(
    State(c): State<Arc<CarrierState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let ctype = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let tamper = *c.tamper.lock().unwrap();
    let reference = headers
        .get(x0ne_sdk::usage::REFERENCE_HEADER)
        .and_then(|v| v.to_str().ok())
        .filter(|_| tamper != Tamper::DropReference);
    let mut body = body.to_vec();
    if tamper == Tamper::FlipRequest && body.len() > 32 {
        // Inside the AEAD ciphertext, past the header and the encapsulated key.
        let i = body.len() - 32;
        body[i] ^= 0x01;
    }
    let ctype = ctype.as_deref();
    let reply = forward_referenced(&c, "POST", "/v2/e2e/chat", ctype, reference, body).await;
    let mut out = reply.body.clone();
    if tamper == Tamper::FlipResponse && reply.status == 200 {
        let i = out.len() / 2;
        out[i] ^= 0x01;
    }
    relay(reply, out)
}

/// The control: the plain chat route, carried the same way.
async fn carried_clear_chat(State(c): State<Arc<CarrierState>>, body: Bytes) -> Response {
    let reply = forward(
        &c,
        "POST",
        "/v1/chat/completions",
        Some("application/json"),
        body.to_vec(),
    )
    .await;
    let out = reply.body.clone();
    relay(reply, out)
}

// ── The caller ───────────────────────────────────────────────────────────────

struct Caller {
    url: String,
    http: reqwest::Client,
}

impl Caller {
    fn of(carrier: &Carrier) -> Self {
        Self {
            url: carrier.url.clone(),
            http: reqwest::Client::builder().no_proxy().build().unwrap(),
        }
    }

    async fn document(&self, nonce: &[u8; 32]) -> KeyDocument {
        let resp = self
            .http
            .get(format!("{}/v2/e2e/key?nonce={}", self.url, hex(nonce)))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        resp.json().await.unwrap()
    }

    async fn collateral(&self) -> Collateral {
        self.http
            .get(format!("{}/v2/e2e/collateral", self.url))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap()
    }

    /// NRAS's answer to `doc`, through the carrier: the body as it came.
    async fn nras(&self, doc: &KeyDocument, nonce: &[u8; 32]) -> String {
        let Ok(request) = attest::nras_request(doc, nonce) else {
            return String::new();
        };
        let resp = self
            .http
            .post(format!("{}/v2/e2e/nras", self.url))
            .json(&request)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        resp.text().await.unwrap()
    }

    /// Fetch, verify: the SDK's client, or the step it refused at. A key
    /// document with GPU evidence carries NRAS's verdict; one that does not
    /// (a TD before 2026-10-28) gets it through the carrier.
    async fn verified(&self, policy: &Policy) -> Result<Client, attest::Refusal> {
        let nonce = test_random();
        let doc = self.document(&nonce).await;
        let mut col = self.collateral().await;
        if doc.nras_answer.is_none() {
            col.nras_answer = self.nras(&doc, &nonce).await;
        }
        attest::verify_key(&doc, &col, policy, &nonce, now()).map(Client::new)
    }

    /// POST the sealed request: status, body, how long it took.
    async fn send(&self, request: Vec<u8>, ctype: &str) -> (u16, Vec<u8>, Duration) {
        let t = Instant::now();
        let resp = self
            .http
            .post(format!("{}/v2/e2e/chat", self.url))
            .header("content-type", ctype)
            .body(request)
            .send()
            .await
            .unwrap();
        let status = resp.status().as_u16();
        let body = resp.bytes().await.unwrap().to_vec();
        (status, body, t.elapsed())
    }

    // Async like the other requests of Caller: every call site awaits it.
    #[allow(clippy::unused_async, clippy::unused_async_trait_impl)]
    async fn sealed(&self, client: &Client, text: &str, sent_at: u64) -> (Vec<u8>, Pending) {
        client
            .seal_chat(&question(text), &test_random(), sent_at)
            .unwrap()
    }
}

/// No recorded stream holds a byte of `needles`; and there were streams.
fn assert_carried_blind(seen: &Streams, needles: &[&[u8]]) {
    let streams = recorded(seen);
    assert!(streams.len() >= 4, "nothing was recorded: {streams:?}");
    for (label, bytes) in &streams {
        for needle in needles {
            assert!(
                !contains(bytes, needle),
                "{label} carried {:?} in clear",
                String::from_utf8_lossy(needle)
            );
        }
    }
}

// ── The accepting path ───────────────────────────────────────────────────────

/// SECURITY, (a) (b) (d): the SDK verifies the TD's key document through the
/// carrier, seals the question, and opens the model's answer, whose receipt
/// it checks under the key the quote bound. Neither the question nor the
/// answer is in any byte the carrier moved or held in clear; the same
/// recorder sees both in the plain route's traffic.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sealed_question_crosses_the_carrier_and_its_answer_and_receipt_check() {
    let lab = Lab::new().await.short_tick();
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(&lab, &runs).await;
    let carrier = Carrier::start(&lab, &td).await;
    let caller = Caller::of(&carrier);
    let client = caller
        .verified(&lab.policy(&lab.honest()))
        .await
        .expect("the honest TD's key verifies");
    assert_eq!(client.key().tcb_platform, "UpToDate");
    assert_eq!(
        client.key().session_pubkey(),
        &td.state.identity.public_key().to_bytes(),
        "the quote binds the TD's receipt key"
    );
    // Before sealing: the session config and the boot binding the quote
    // bound, the TD's own (the model, its end, the relay's TLS key).
    let key = client.key();
    assert_eq!(
        serde_json::to_value(&key.session_config).unwrap(),
        serde_json::to_value(&td.state.config.config).unwrap()
    );
    assert_eq!(key.session_config.model, MODEL);
    assert_eq!(
        key.session_config.client_spki_sha256,
        hex(&td.carrier_tls.spki_sha256())
    );
    assert_eq!(
        key.session_config_sha256_hex,
        hex(&td.state.binding.config_sha256)
    );
    assert_eq!(key.boot_nonce_hex, hex(&td.state.binding.session_nonce));
    assert_eq!(
        key.tls_spki_sha256_hex,
        hex(&td.state.binding.tls_spki_sha256)
    );
    let ran = runs.load(SeqCst);
    let (request, pending) = caller.sealed(&client, QUESTION, now()).await;
    let (status, response, _) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&response));
    assert_eq!(runs.load(SeqCst), ran + 1, "the model ran once");

    // (a) The model's answer, as the TD's chat handler gave it.
    let digest = catalog_digest();
    let (answer, checked) = pending
        .open_verified(&response, &digest, now())
        .expect("the answer opens and its receipt checks");
    assert_eq!(answer.status, 200);
    let shown: Value = serde_json::from_slice(&answer.body).unwrap();
    assert_eq!(shown["choices"][0]["message"]["content"], ANSWER);
    assert_eq!(shown["model"], MODEL);

    // (d) The receipt: signed by the bound key over the text shown, for the
    // pinned model; under another key or another pin it does not check.
    let checked = checked.expect("a 200 carries a receipt");
    assert_eq!(checked.text, ANSWER);
    assert_eq!(checked.model_digest_hex, digest);
    assert_eq!(checked.compute_device, "cpu");
    let bound = client.key().session_pubkey();
    assert!(x0ne_sdk::receipt::check_answer(&answer.body, bound, Some(&digest)).is_ok());
    let other = SessionIdentity::generate([0xCC; 32], [0; 32])
        .public_key()
        .to_bytes();
    assert!(x0ne_sdk::receipt::check_answer(&answer.body, &other, None).is_err());
    assert!(x0ne_sdk::receipt::check_answer(&answer.body, bound, Some(&"00".repeat(32))).is_err());

    // (b) What the carrier moved and held: no word of either.
    assert_carried_blind(&carrier.seen, &[QUESTION_NEEDLE, ANSWER_NEEDLE]);
    let e2e = &td.state.e2e.counts;
    assert_eq!((e2e.opened.load(SeqCst), e2e.sealed.load(SeqCst)), (1, 1));
    assert_eq!(td.state.stats.chat_posts.load(SeqCst), 0, "no clear chat");
    assert_eq!(td.state.stats.e2e_key_quotes.load(SeqCst), 1);

    // The control: the same recorder, the plain route, the same question.
    let clear = Carrier::start(&lab, &td).await;
    let resp = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .post(format!("{}/v1/chat/completions", clear.url))
        .header("content-type", "application/json")
        .body(question(QUESTION))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let streams = recorded(&clear.seen);
    for needle in [QUESTION_NEEDLE, ANSWER_NEEDLE] {
        assert!(
            streams.iter().any(|(_, b)| contains(b, needle)),
            "the recorder misses {:?} in clear",
            String::from_utf8_lossy(needle)
        );
    }
    // TLS hides them from the wire, not from the carrier that holds the key.
    for (label, bytes) in &streams {
        if label.starts_with("carrier-td TLS") {
            assert!(!contains(bytes, QUESTION_NEEDLE), "{label}");
        }
    }
}

// ── (c) The caller's refusals ────────────────────────────────────────────────

/// SECURITY (c): a carrier that alters the proof, puts its own key or another
/// receipt key in the document is refused before anything is sealed; so is
/// a TD whose measurement is not the pinned one, and a pin that is not the
/// TD's. Each refusal names its step.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_caller_refuses_an_altered_proof_key_or_measurement() {
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(&lab, &runs).await;
    let carrier = Carrier::start(&lab, &td).await;
    let caller = Caller::of(&carrier);
    let policy = lab.policy(&lab.honest());
    for (tamper, step) in [
        (Tamper::FlipQuote, "quote"),
        (Tamper::OwnKey, "binding"),
        (Tamper::OtherReceiptKey, "binding"),
    ] {
        carrier.tamper(tamper);
        match caller.verified(&policy).await {
            Ok(_) => panic!("{tamper:?}: accepted"),
            Err(r) => assert_eq!(r.step, step, "{tamper:?}: {r:?}"),
        }
    }
    carrier.tamper(Tamper::None);
    let nonce = test_random();
    let doc = caller.document(&nonce).await;
    let col = caller.collateral().await;
    assert!(attest::verify_key(&doc, &col, &policy, &nonce, now()).is_ok());
    assert!(attest::verify_key(&doc, &col, &lab.reference_only(), &nonce, now()).is_ok());
    let mut pin = lab.policy(&lab.honest());
    pin.mrtd_pin.as_mut().unwrap()[0] ^= 1;
    assert_eq!(
        attest::verify_key(&doc, &col, &pin, &nonce, now())
            .unwrap_err()
            .step,
        "measurement"
    );
    for i in 0..3 {
        let mut pin = lab.policy(&lab.honest());
        pin.rtmr_pins[i].as_mut().unwrap()[47] ^= 1;
        let e = attest::verify_key(&doc, &col, &pin, &nonce, now()).unwrap_err();
        assert_eq!(e.step, "measurement", "RTMR{}", i + 1);
    }
    let late = now() + 2 * 86_400;
    assert!(attest::verify_key(&doc, &col, &policy, &nonce, late).is_err());
    assert_eq!(
        attest::verify_key(&doc, &Collateral::default(), &policy, &nonce, now())
            .unwrap_err()
            .step,
        "tcb"
    );
    assert_eq!(
        td.state.stats.e2e_chat_posts.load(SeqCst),
        0,
        "nothing sealed"
    );

    // Another image (an RTMR2 event the pins do not list) on the same Intel.
    let mut other = lab.honest();
    other.events.push(Event::new_sha384(
        2,
        EV_IPL,
        [0x42; 48],
        b"another kernel".to_vec(),
    ));
    let runs = Arc::new(AtomicUsize::new(0));
    let other_td = start_td(
        &lab,
        Spec {
            td: other,
            gpu: false,
            model: scripted(&runs),
            max_completion_tokens: 64,
            quote_limits: cloud_serve::QuoteLimits::default(),
        },
    )
    .await;
    release_and_wait(&other_td).await;
    let other_carrier = Carrier::start(&lab, &other_td).await;
    let e = Caller::of(&other_carrier)
        .verified(&policy)
        .await
        .err()
        .expect("another image is refused");
    assert_eq!(e.step, "measurement", "{e:?}");
}

/// SECURITY: the key document carries the TD's event log, the bytes its
/// attestation document carries for the relay, which the SDK replays into
/// the quote's RTMRs and judges against the image reference. Withheld, or
/// one event more, it is refused at `measurement`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_key_document_carries_the_event_log_the_relay_reads() {
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(&lab, &runs).await;
    let carrier = Carrier::start(&lab, &td).await;
    let caller = Caller::of(&carrier);
    let nonce = test_random();
    let doc = caller.document(&nonce).await;
    let attested = forward(&carrier.state, "GET", "/v2/attestation", None, vec![]).await;
    let attested: Value = serde_json::from_slice(&attested.body).unwrap();
    assert_eq!(
        doc.ccel_b64,
        attested["tdx"]["ccel_b64"].as_str().unwrap(),
        "the log the relay reads"
    );
    let events = lab.honest().events;
    assert_eq!(unb64(&doc.ccel_b64).unwrap(), crate::ccel::encode(&events));
    let col = caller.collateral().await;
    let policy = lab.reference_only();
    assert!(attest::verify_key(&doc, &col, &policy, &nonce, now()).is_ok());
    let mut withheld = doc.clone();
    withheld.ccel_b64 = String::new();
    let mut longer = events.clone();
    longer.push(Event::new_sha384(
        2,
        EV_IPL,
        [0x42; 48],
        b"another kernel".to_vec(),
    ));
    let mut other = doc.clone();
    other.ccel_b64 = b64(&crate::ccel::encode(&longer));
    for (what, d) in [("withheld", withheld), ("one event more", other)] {
        let e = attest::verify_key(&d, &col, &policy, &nonce, now()).unwrap_err();
        assert_eq!(e.step, "measurement", "{what}: {e:?}");
    }
}

/// The paths `cloud_serve::router` serves, read from its source: a route
/// added there is asked through the sealed path by the test below without
/// that test being touched.
fn td_routes() -> Vec<String> {
    let src = include_str!("cloud_serve.rs");
    let router = &src[src.find("pub fn router(").expect("cloud_serve::router")..];
    let router = &router[..router.find("\n}\n").expect("the router's end")];
    router
        .split(".route(")
        .skip(1)
        .map(|after| {
            let path = after.split('"').nth(1).expect("a route's path");
            assert!(path.starts_with('/'), "not a path: {path:?}");
            path.to_string()
        })
        .collect()
}

/// SECURITY: the sealed path reaches one route, `POST /v1/chat/completions`,
/// and no other. A caller that holds the TD's OHTTP key seals a request for
/// every route the TD's router serves (the key release, the attestation, the
/// sealed path itself), under `GET` and `POST`, and for spellings of the chat
/// route a router might normalise; whole and chunked, each gets the answer
/// of a request that does not open, the model does not run, and no key
/// route is called. The same request for the chat route is answered.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_sealed_path_reaches_the_chat_route_and_no_other_route_of_the_td() {
    use x0ne_sdk::bhttp;
    use x0ne_sdk::e2e::{http_date, padded_len, CHAT_PATH, MIN_PADDED, SENT_AT_HEADER};
    let lab = Lab::new().await.short_tick();
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(&lab, &runs).await;
    let ran = runs.load(SeqCst);
    let config = ohttp::KeyConfig::parse(&td.state.e2e.key_config()).unwrap();

    let routes = td_routes();
    for known in [
        CHAT_PATH,
        "/v2/key",
        "/v2/model-key",
        "/v2/attestation",
        "/v2/e2e/chat",
    ] {
        assert!(routes.iter().any(|r| r == known), "{known}: {routes:?}");
    }
    let mut targets: Vec<(String, String)> = Vec::new();
    for route in &routes {
        for method in ["GET", "POST"] {
            if (method, route.as_str()) != ("POST", CHAT_PATH) {
                targets.push((method.into(), route.clone()));
            }
        }
    }
    for method in ["post", "PUT", "OPTIONS", "CONNECT", ""] {
        targets.push((method.into(), CHAT_PATH.into()));
    }
    for path in [
        "/v1/chat/completions/",
        "/v1/chat/completions?stream=false",
        "/v1/chat/completions#",
        "/V1/CHAT/COMPLETIONS",
        "//v1/chat/completions",
        "/v1/%63hat/completions",
        "/v1/chat/completions/../../v2/key",
        "/v2/../v1/chat/completions",
        "https://td/v1/chat/completions",
        "v1/chat/completions",
        "*",
        "",
    ] {
        targets.push(("POST".into(), path.into()));
    }

    // The inner request of the SDK (`e2e::chat_request`), its method and path given.
    let inner = |method: &str, path: &str, content: &[u8]| {
        let req = bhttp::Request {
            method: method.into(),
            scheme: "https".into(),
            authority: String::new(),
            path: path.into(),
            headers: vec![
                ("content-type".into(), "application/json".into()),
                (SENT_AT_HEADER.into(), http_date(now())),
            ],
            content: content.to_vec(),
        };
        req.encode(padded_len(req.encode(0).len()).unwrap())
    };
    let whole = |method: &str, path: &str| {
        let plain = inner(method, path, &question(QUESTION));
        ohttp::encapsulate_request(&config, &plain, &test_random())
            .unwrap()
            .0
    };
    let chunked = |method: &str, path: &str| {
        let plain = inner(method, path, &stream_question(QUESTION));
        let chunks: Vec<&[u8]> = plain.chunks(ohttp::MAX_CHUNK_DATA).collect();
        ohttp::encapsulate_chunked_request(&config, &chunks, &test_random())
            .unwrap()
            .0
    };
    let ask = |ctype: &'static str, sealed: Vec<u8>| {
        call(&td, "POST", "/v2/e2e/chat", Some(ctype), sealed)
    };

    // What a request that does not open is answered: the one refusal.
    let unopened = ask(ohttp::MEDIA_TYPE_REQUEST, vec![0x40; MIN_PADDED]).await;
    assert_eq!(unopened.status, 400);
    assert_eq!(
        unopened.body,
        serde_json::to_vec(&json!({ "error": REFUSED })).unwrap()
    );
    let stats = &td.state.stats;
    let (keys, clear_chats) = (stats.key_posts.load(SeqCst), stats.chat_posts.load(SeqCst));

    for (method, path) in &targets {
        for (kind, ctype, sealed) in [
            ("whole", ohttp::MEDIA_TYPE_REQUEST, whole(method, path)),
            (
                "chunked",
                ohttp::MEDIA_TYPE_CHUNKED_REQUEST,
                chunked(method, path),
            ),
        ] {
            let r = ask(ctype, sealed).await;
            let what = format!("{kind} {method:?} {path:?}");
            assert_eq!(r.status, unopened.status, "{what}");
            assert_eq!(r.body, unopened.body, "{what}");
            assert_eq!(r.content_type(), unopened.content_type(), "{what}");
        }
    }
    let counts = &td.state.e2e.counts;
    assert_eq!(
        counts.refused_open.load(SeqCst),
        1 + 2 * targets.len() as u64
    );
    assert_eq!(counts.opened.load(SeqCst), 0);
    assert_eq!(counts.streams.load(SeqCst), 0);
    assert_eq!(runs.load(SeqCst), ran, "the model did not run");
    assert_eq!(stats.key_posts.load(SeqCst), keys, "a key route was called");
    assert_eq!(
        stats.chat_posts.load(SeqCst),
        clear_chats,
        "the clear chat route was called"
    );

    // Control: the same two requests for the chat route are answered.
    let r = ask(ohttp::MEDIA_TYPE_REQUEST, whole("POST", CHAT_PATH)).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.content_type(), ohttp::MEDIA_TYPE_RESPONSE);
    let r = ask(
        ohttp::MEDIA_TYPE_CHUNKED_REQUEST,
        chunked("POST", CHAT_PATH),
    )
    .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.content_type(), ohttp::MEDIA_TYPE_CHUNKED_RESPONSE);
    assert_eq!(counts.opened.load(SeqCst), 2);
    assert_eq!(runs.load(SeqCst), ran + 2, "the two chat requests ran");
}

/// SECURITY (c): an answer with one bit flipped, or another request's
/// answer, does not open: the caller is told nothing it did not get sealed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_caller_refuses_an_altered_or_swapped_answer() {
    let lab = Lab::new().await.short_tick();
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(&lab, &runs).await;
    let carrier = Carrier::start(&lab, &td).await;
    let caller = Caller::of(&carrier);
    let client = caller.verified(&lab.policy(&lab.honest())).await.unwrap();

    carrier.tamper(Tamper::FlipResponse);
    let (request, pending) = caller.sealed(&client, QUESTION, now()).await;
    let (status, response, _) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
    assert_eq!(status, 200);
    assert!(pending.open(&response).is_err(), "a flipped answer opened");
    carrier.tamper(Tamper::None);

    let (a, pending_a) = caller.sealed(&client, QUESTION, now()).await;
    let (b, pending_b) = caller.sealed(&client, QUESTION, now()).await;
    let (_, answer_a, _) = caller.send(a, ohttp::MEDIA_TYPE_REQUEST).await;
    let (_, answer_b, _) = caller.send(b, ohttp::MEDIA_TYPE_REQUEST).await;
    assert!(
        pending_a.open(&answer_b).is_err(),
        "B's answer opened as A's"
    );
    assert!(
        pending_b.open(&answer_a).is_err(),
        "A's answer opened as B's"
    );
    assert!(pending_a.open(&answer_a).is_ok() && pending_b.open(&answer_b).is_ok());
}

// ── The TD's side of the routes ──────────────────────────────────────────────

/// The e2e routes answer once the model is ready, take one quote per
/// connection (a session quote counts), and refuse a nonce that is not 64
/// lowercase hex digits.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_routes_wait_for_the_model_and_take_one_quote_per_connection() {
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    let td = start_td(
        &lab,
        Spec {
            td: lab.honest(),
            gpu: false,
            model: scripted(&runs),
            max_completion_tokens: 64,
            quote_limits: cloud_serve::QuoteLimits::default(),
        },
    )
    .await;
    let key = format!("/v2/e2e/key?nonce={}", hex(&[0x51; 32]));
    assert_eq!(call(&td, "GET", &key, None, vec![]).await.status, 503);
    let chat = call(
        &td,
        "POST",
        "/v2/e2e/chat",
        Some(ohttp::MEDIA_TYPE_REQUEST),
        vec![0; 64],
    )
    .await;
    assert_eq!(chat.status, 503);
    release_and_wait(&td).await;

    let mut conn = mtls(&td.endpoint, &td.carrier_tls).await;
    let first = request(&mut conn, "GET", &key, None, vec![]).await;
    assert_eq!(
        first.status,
        200,
        "{}",
        String::from_utf8_lossy(&first.body)
    );
    assert_eq!(first.content_type(), "application/json");
    let second = request(&mut conn, "GET", &key, None, vec![]).await;
    assert_eq!(second.status, 429, "one quote per connection");

    let mut conn = mtls(&td.endpoint, &td.carrier_tls).await;
    let session = request(&mut conn, "GET", "/v2/attestation/session", None, vec![]).await;
    assert_eq!(session.status, 200);
    let after = request(&mut conn, "GET", &key, None, vec![]).await;
    assert_eq!(after.status, 429, "the session quote used the connection's");

    for bad in ["", "?nonce=11", &format!("?nonce={}", "AB".repeat(32))] {
        let r = call(&td, "GET", &format!("/v2/e2e/key{bad}"), None, vec![]).await;
        assert_eq!(r.status, 400, "{bad}");
    }
    assert_eq!(td.state.stats.e2e_key_quotes.load(SeqCst), 1);
}

/// SECURITY: key documents draw on a bucket of
/// their own. Once callers have emptied it, the relay still opens a session
/// on `/v1`: its quote and its chat answer; the e2e refusals are counted
/// apart from the session's.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn key_documents_that_empty_their_bucket_leave_v1_sessions_open() {
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    let limits = cloud_serve::QuoteLimits {
        burst: 3,
        refill_every: Duration::from_secs(3600),
        ..cloud_serve::QuoteLimits::default()
    };
    let td = start_td(
        &lab,
        Spec {
            td: lab.honest(),
            gpu: false,
            model: scripted(&runs),
            max_completion_tokens: 64,
            quote_limits: limits,
        },
    )
    .await;
    release_and_wait(&td).await;
    let key = format!("/v2/e2e/key?nonce={}", hex(&[0x52; 32]));
    for n in 0..3 {
        assert_eq!(
            call(&td, "GET", &key, None, vec![]).await.status,
            200,
            "{n}"
        );
    }
    assert_eq!(
        call(&td, "GET", &key, None, vec![]).await.status,
        429,
        "empty"
    );

    let mut conn = mtls(&td.endpoint, &td.carrier_tls).await;
    let session = request(&mut conn, "GET", "/v2/attestation/session", None, vec![]).await;
    assert_eq!(
        session.status,
        200,
        "{}",
        String::from_utf8_lossy(&session.body)
    );
    let chat = request(
        &mut conn,
        "POST",
        "/v1/chat/completions",
        Some("application/json"),
        question(QUESTION),
    )
    .await;
    assert_eq!(chat.status, 200);
    let stats = &td.state.stats;
    assert_eq!(stats.e2e_key_quotes.load(SeqCst), 3);
    assert_eq!(stats.e2e_key_refused.load(SeqCst), 1);
    assert_eq!(stats.session_refused.load(SeqCst), 0);
}

/// SECURITY: `CloudState::new` holds a served TD's quote limits to their
/// ceiling, whoever built them: a bucket one quote wider than the widest a
/// TD takes from its lanes (34) is refused before the state exists. A
/// failure is a ceiling that lives in the limits' constructor alone, which
/// the next caller of `new` need not use.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[should_panic(expected = "quote limits are past their ceiling")]
async fn a_state_is_not_built_on_quote_limits_past_their_ceiling() {
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    start_td(
        &lab,
        Spec {
            td: lab.honest(),
            gpu: false,
            model: scripted(&runs),
            max_completion_tokens: 64,
            quote_limits: cloud_serve::QuoteLimits {
                burst: 35,
                ..cloud_serve::QuoteLimits::default()
            },
        },
    )
    .await;
}

/// SECURITY: the gateway's private scalar is in
/// `harden::SecretBytes`, as the model key's recipient key; on Linux, never the heap.
#[test]
fn the_gateway_key_is_in_secret_bytes() {
    let config = CloudConfig::new(MODEL, [1; 32], [2; 32], now() + 3600, "cpu", 443, 64)
        .to_loaded()
        .unwrap();
    let boot = BindingV2::of(
        &SessionIdentity::generate(test_random(), test_random()),
        [3; 32],
        config.sha256,
    );
    let e2e = crate::e2e_gateway::E2e::from_seed(&test_random(), boot, &config.bytes)
        .expect("SecretBytes");
    if cfg!(target_os = "linux") {
        assert_ne!(e2e.key_backing(), crate::harden::Backing::Heap);
    }
}

/// The gateway's documents carry the config bytes its boot binding names,
/// never others: `run_cloud` stops (97) rather than serve a document whose
/// quote no caller would verify.
#[test]
fn the_gateway_carries_only_the_config_its_boot_binding_names() {
    let config = CloudConfig::new(MODEL, [1; 32], [2; 32], now() + 3600, "cpu", 443, 64)
        .to_loaded()
        .unwrap();
    let boot = BindingV2::of(
        &SessionIdentity::generate(test_random(), test_random()),
        [3; 32],
        config.sha256,
    );
    let mut other = config.bytes.clone();
    other.push(b'\n');
    let e = crate::e2e_gateway::E2e::from_seed(&test_random(), boot, &other)
        .err()
        .expect("a config the binding does not name");
    assert!(
        e.to_string().contains("not the one the boot binding names"),
        "{e}"
    );
}

/// A request body that never sends a byte and never ends.
struct BodyThatNeverComes;

impl hyper::body::Body for BodyThatNeverComes {
    type Data = Bytes;
    type Error = std::convert::Infallible;
    fn poll_frame(
        self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<hyper::body::Frame<Bytes>, Self::Error>>> {
        std::task::Poll::Pending
    }
}

/// What [`a_nonce_draw_that_panics`] saw, each time after its request.
struct NoncePanic {
    /// When the refusal of the same bytes left, the draw working.
    refused_after: Duration,
    /// When the panic's answer left.
    took: Duration,
    /// A stream's refusal floor in this configuration: it has no lanes, so
    /// `padding::MIN_TICKS` of the lease's ticks after the request.
    floor: Duration,
    status: StatusCode,
    head: HeaderMap,
    body: Bytes,
}

/// What the TD's router gives bytes of `ctype` that do not open, the
/// response nonce's draw working, then panicking as it does without
/// `/dev/urandom`: the refusal's time, then the panic's time, status, head
/// and body. The nonce is drawn before the request is opened, so without
/// `/dev/urandom` every sealed request fails there. Paused clock, the TD's
/// router called directly; the model never runs and no queue place is kept.
async fn a_nonce_draw_that_panics(ctype: &'static str) -> NoncePanic {
    use hyper::service::Service as _;
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    let no_urandom = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let gone = no_urandom.clone();
    let td = start_td_drawing(
        &lab,
        Spec {
            td: lab.honest(),
            gpu: false,
            model: scripted(&runs),
            max_completion_tokens: 64,
            quote_limits: cloud_serve::QuoteLimits::default(),
        },
        Arc::new(move || {
            assert!(!gone.load(SeqCst), "urandom");
            test_random()
        }),
    )
    .await;
    release_and_wait(&td).await;
    let floor = {
        let server = td.state.serving_state().unwrap();
        assert!(!server.lease.on_edges(), "a configuration without lanes");
        server.lease.tick().floor()
    };
    tokio::time::pause();
    let ran = runs.load(SeqCst);
    let post = || {
        let svc =
            hyper_util::service::TowerToHyperService::new(cloud_serve::router(td.state.clone()));
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/v2/e2e/chat")
            .header(header::CONTENT_TYPE, ctype)
            .body(axum::body::Body::from(&b"not sealed to this key"[..]))
            .unwrap();
        async move {
            let asked = tokio::time::Instant::now();
            let resp = svc.call(req).await.unwrap();
            let took = asked.elapsed();
            let (head, body) = resp.into_parts();
            let body = axum::body::to_bytes(body, 1 << 20).await.unwrap();
            (head.status, head.headers, body, took)
        }
    };
    // The route's refusal of bytes that do not open, and when it leaves.
    let (status, _, refusal, refused_after) = post().await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{ctype}");
    assert_eq!(
        refusal,
        serde_json::to_vec(&json!({ "error": REFUSED })).unwrap()
    );
    no_urandom.store(true, SeqCst);
    let (status, head, body, took) = post().await;
    no_urandom.store(false, SeqCst);
    assert_eq!(runs.load(SeqCst), ran, "{ctype}: the model ran");
    assert_eq!(td.state.serving.admission.in_flight(), 0, "{ctype}");
    NoncePanic {
        refused_after,
        took,
        floor,
        status,
        head,
        body,
    }
}

/// `server::error_padded`'s internal error, rendered directly: the status,
/// the head and the body a panic of the nonce's draw is to leave with. The
/// head is its headers and the `content-length` of its body, which the
/// router writes for a body of a known size, as hyper does on the wire.
async fn the_padded_internal_error() -> (StatusCode, HeaderMap, Bytes) {
    let (head, body) = crate::server::error_padded((
        StatusCode::INTERNAL_SERVER_ERROR,
        crate::stream::INTERNAL.to_string(),
    ))
    .into_parts();
    let body = axum::body::to_bytes(body, 1 << 20).await.unwrap();
    let mut headers = head.headers;
    headers.insert(header::CONTENT_LENGTH, body.len().into());
    (head.status, headers, body)
}

/// SECURITY: a panic of the response nonce's draw on a whole request leaves
/// when its refusal leaves, at the instant it was asked, as
/// `server::error_padded`'s internal error: its status, head and body, the
/// body padded to 16 KiB. A failure is the panic unwinding out of the
/// handler: the 500 that answers it then is 134 bytes in clear.
#[tokio::test]
async fn a_panic_of_the_nonce_draw_on_a_whole_request_leaves_padded_at_once() {
    let NoncePanic {
        refused_after,
        took,
        status,
        head,
        body,
        ..
    } = a_nonce_draw_that_panics(ohttp::MEDIA_TYPE_REQUEST).await;
    assert_eq!(refused_after, Duration::ZERO, "a whole request's 400");
    assert_eq!(took, refused_after, "not when its refusal leaves");
    let (want_status, want_head, want_body) = the_padded_internal_error().await;
    assert_eq!(status, want_status);
    assert_eq!(head, want_head, "not the padded error's head");
    assert_eq!(body, want_body, "not the padded error's body");
    assert_eq!(body.len() as u64, crate::padding::MIN_WHOLE_BYTES);
}

/// SECURITY: the same panic on a chunked request leaves at the floor its
/// refusal waits (`padding::MIN_TICKS` ticks, one second at
/// `stream::TICK`), with the same status, head and body. A failure is the
/// panic unwinding out of the handler: its 500 leaves at once, under the
/// floor of every other refusal of a stream, 134 bytes in clear.
#[tokio::test]
async fn a_panic_of_the_nonce_draw_on_a_chunked_request_leaves_padded_at_its_floor() {
    let NoncePanic {
        refused_after,
        took,
        floor,
        status,
        head,
        body,
    } = a_nonce_draw_that_panics(ohttp::MEDIA_TYPE_CHUNKED_REQUEST).await;
    assert!(
        refused_after > Duration::ZERO,
        "a stream's 400, at its floor"
    );
    assert_eq!(took, refused_after, "not when its refusal leaves");
    // The floor itself. The paused clock wakes a timer at the end of its
    // millisecond (tokio rounds a deadline up to it): up to 1 ms later.
    assert!(
        took >= floor && took <= floor + Duration::from_millis(1),
        "{took:?}, not at the floor of {floor:?}"
    );
    let (want_status, want_head, want_body) = the_padded_internal_error().await;
    assert_eq!(status, want_status);
    assert_eq!(head, want_head, "not the padded error's head");
    assert_eq!(body, want_body, "not the padded error's body");
}

/// SECURITY: a question whose JSON holds a lone
/// surrogate (`\ud800`) is refused by the caller before anything leaves,
/// and, sealed by other code, by the gateway as it opens: the TD opens no
/// request it then cannot read, and the model does not run.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lone_surrogate_is_refused_before_sending_and_at_opening() {
    let lab = Lab::new().await.short_tick();
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(&lab, &runs).await;
    let carrier = Carrier::start(&lab, &td).await;
    let caller = Caller::of(&carrier);
    let client = caller.verified(&lab.policy(&lab.honest())).await.unwrap();
    let body = br#"{"messages":[{"role":"user","content":"\ud800"}]}"#;
    assert!(
        client.seal_chat(body, &test_random(), now()).is_err(),
        "the caller sealed a lone surrogate"
    );
    let config = ohttp::KeyConfig::parse(&td.state.e2e.key_config()).unwrap();
    let inner = x0ne_sdk::e2e::chat_request(body, now()).unwrap();
    let (sealed, _) = ohttp::encapsulate_request(&config, &inner, &test_random()).unwrap();
    let ran = runs.load(SeqCst);
    let r = call(
        &td,
        "POST",
        "/v2/e2e/chat",
        Some(ohttp::MEDIA_TYPE_REQUEST),
        sealed,
    )
    .await;
    assert_eq!(r.status, 400);
    assert_eq!(
        r.body,
        serde_json::to_vec(&json!({ "error": REFUSED })).unwrap()
    );
    let counts = &td.state.e2e.counts;
    assert_eq!(counts.opened.load(SeqCst), 0, "refused as it opened");
    assert_eq!(counts.refused_open.load(SeqCst), 1);
    assert_eq!(runs.load(SeqCst), ran);
}

/// A GPU-attested TD on the scripted model, released and loaded.
async fn ready_gpu_td(lab: &Lab, td: FakeTd, runs: &Arc<AtomicUsize>) -> Td {
    let td = start_td(
        lab,
        Spec {
            td,
            gpu: true,
            model: scripted(runs),
            max_completion_tokens: 64,
            quote_limits: cloud_serve::QuoteLimits::default(),
        },
    )
    .await;
    release_and_wait(&td).await;
    td
}

/// SECURITY: a GPU-attested session, caller to model. The key document
/// carries the H100's report and chain, bound by the quote, and NRAS's
/// verdict on them that the TD fetched for this document's nonce (the
/// relay's per-connection check, here per document); the caller checks it,
/// then seals the question, opens the answer and checks its receipt. The
/// carrier asks NRAS nothing. Nothing it moved holds a word of either. The
/// same document is refused under `attest=cpu`, and without its GPU
/// evidence.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_gpu_session_seals_through_the_carrier_with_its_gpu_attested() {
    let lab = Lab::new().await.short_tick();
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_gpu_td(&lab, lab.honest(), &runs).await;
    let carrier = Carrier::start(&lab, &td).await;
    let caller = Caller::of(&carrier);
    let asked = lab.nras_answers.load(SeqCst);
    let doc = caller.document(&test_random()).await;
    let carried: Value = serde_json::from_str(doc.nras_answer.as_deref().unwrap()).unwrap();
    assert_eq!(
        carried[0][0], "JWT",
        "NRAS's unified answer, in the document"
    );
    assert!(doc.nras_jwks.is_some());
    let client = caller
        .verified(&lab.gpu_policy(&lab.honest()))
        .await
        .expect("the honest GPU TD's key verifies");
    assert_eq!(
        lab.nras_answers.load(SeqCst),
        asked,
        "the carrier asked NRAS nothing"
    );
    assert_eq!(
        client.key().gpu_ueids,
        vec![crate::nras::tests::GPU_SERIAL_DECIMAL.to_string()]
    );
    let (request, pending) = caller.sealed(&client, QUESTION, now()).await;
    let (status, response, _) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&response));
    let (answer, checked) = pending
        .open_verified(&response, &catalog_digest(), now())
        .expect("the answer opens and its receipt checks");
    let shown: Value = serde_json::from_slice(&answer.body).unwrap();
    assert_eq!(shown["choices"][0]["message"]["content"], ANSWER);
    assert_eq!(checked.expect("a receipt").text, ANSWER);
    assert_carried_blind(&carrier.seen, &[QUESTION_NEEDLE, ANSWER_NEEDLE]);
    let streams = recorded(&carrier.seen);
    assert!(!streams.iter().any(|(l, _)| l.starts_with("nras")));

    let e = caller
        .verified(&lab.policy(&lab.honest()))
        .await
        .err()
        .expect("attest=cpu refuses a GPU TD");
    assert_eq!(e.step, "gpu", "{e}");
    carrier.tamper(Tamper::DropGpu);
    let e = caller
        .verified(&lab.gpu_policy(&lab.honest()))
        .await
        .err()
        .expect("the quote bound the GPU evidence");
    assert_eq!(e.step, "binding", "{e}");
    assert_eq!(td.state.stats.e2e_key_quotes.load(SeqCst), 4);
}

/// SECURITY: NRAS's verdict is the TD's to fetch and the caller's to judge.
/// A verdict for another nonce, or naming another GPU than the one the
/// quote bound, is refused at `gpu` with the relay's 75; NRAS down, the TD
/// serves no key document (503), and nothing is sealed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_nras_verdict_unbound_or_missing_gets_the_caller_no_key() {
    let lab = Lab::new().await;
    for (lie, says) in [
        (NrasLie::OtherNonce, "eat_nonce"),
        (NrasLie::OtherUeid, "ueid"),
    ] {
        let runs = Arc::new(AtomicUsize::new(0));
        let mut fake = lab.honest();
        fake.nras_lie = lie;
        let td = ready_gpu_td(&lab, fake, &runs).await;
        let carrier = Carrier::start(&lab, &td).await;
        let e = Caller::of(&carrier)
            .verified(&lab.gpu_policy(&lab.honest()))
            .await
            .err()
            .expect("an unbound verdict accepted");
        assert_eq!((e.step, e.code), ("gpu", 75), "{lie:?}: {e}");
        assert!(e.reason.contains(says), "{lie:?}: {e}");
    }
    let runs = Arc::new(AtomicUsize::new(0));
    let mut fake = lab.honest();
    fake.nras_down = true;
    let td = ready_gpu_td(&lab, fake, &runs).await;
    let key = format!("/v2/e2e/key?nonce={}", hex(&[0x52; 32]));
    let r = call(&td, "GET", &key, None, vec![]).await;
    assert_eq!(r.status, 503);
    let body = String::from_utf8_lossy(&r.body);
    assert!(body.contains("e2e key GPU verdict unavailable"), "{body}");
    assert!(!body.contains("NRAS"), "{body}");
}

/// SECURITY: a CPU-attested session's key is refused under
/// `attest=cpu+gpu`: its document carries no GPU evidence.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cpu_session_is_refused_under_attest_cpu_gpu() {
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(&lab, &runs).await;
    let carrier = Carrier::start(&lab, &td).await;
    let caller = Caller::of(&carrier);
    let e = caller
        .verified(&lab.gpu_policy(&lab.honest()))
        .await
        .err()
        .expect("refused");
    assert_eq!(e.step, "gpu", "{e}");
    assert!(e.reason.contains("no GPU evidence"), "{e}");
    caller
        .verified(&lab.policy(&lab.honest()))
        .await
        .expect("the control, under attest=cpu");
}

/// SECURITY: a GPU that gives the TD no report (outside CC mode, NVML
/// "Not Supported"), or whose NVML says CC is off, devtools on or the
/// environment not production (review of 2026-10-27, finding 3), gets the
/// caller no key document: one generic 503, the detail in the TD's log
/// only, no quote taken.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_gpu_td_without_gpu_evidence_serves_no_key_document() {
    let lab = Lab::new().await;
    let prod = crate::attest_v2::CcSystemState::PRODUCTION;
    let cases: [(&str, fn(&mut FakeTd)); 4] = [
        ("NVML: Not Supported", |f| f.gpu_cc_off = true),
        ("devtools on", |f| f.gpu_cc_state.dev_tools_mode = 1),
        ("CC feature off", |f| f.gpu_cc_state.cc_feature = 0),
        ("simulated environment", |f| f.gpu_cc_state.environment = 1),
    ];
    for (why, lie) in cases {
        let runs = Arc::new(AtomicUsize::new(0));
        let mut fake = lab.honest();
        assert_eq!(fake.gpu_cc_state, prod);
        lie(&mut fake);
        let td = start_td(
            &lab,
            Spec {
                td: fake,
                gpu: true,
                model: scripted(&runs),
                max_completion_tokens: 64,
                quote_limits: cloud_serve::QuoteLimits::default(),
            },
        )
        .await;
        release_and_wait(&td).await;
        let key = format!("/v2/e2e/key?nonce={}", hex(&[0x51; 32]));
        let r = call(&td, "GET", &key, None, vec![]).await;
        assert_eq!(r.status, 503, "{why}");
        let body = String::from_utf8_lossy(&r.body);
        assert!(body.contains("e2e key quote unavailable"), "{why}: {body}");
        assert!(
            !body.contains("NVML") && !body.contains("GPU"),
            "{why}: {body}"
        );
        assert_eq!(td.state.stats.e2e_key_quotes.load(SeqCst), 0, "{why}");
    }
}

/// SECURITY: no byte string a carrier sends opens, panics or reaches the
/// model: truncations and bit flips of a real sealed request, and noise;
/// the route still answers afterwards.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_bytes_a_carrier_sends_panic_the_gateway_or_reach_the_model() {
    let lab = Lab::new().await.short_tick();
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(&lab, &runs).await;
    let carrier = Carrier::start(&lab, &td).await;
    let caller = Caller::of(&carrier);
    let client = caller.verified(&lab.policy(&lab.honest())).await.unwrap();
    let (request, _) = caller.sealed(&client, QUESTION, now()).await;
    let e2e = &td.state.e2e;
    let mut tried = 0u64;
    for n in 0..request.len() {
        assert!(e2e.admit(&request[..n], now()).is_err(), "{n} bytes opened");
        tried += 1;
    }
    for i in 0..request.len() {
        let mut flipped = request.clone();
        flipped[i] ^= 0x80;
        assert!(
            e2e.admit(&flipped, now()).is_err(),
            "byte {i} flipped opened"
        );
        tried += 1;
    }
    let mut noise = vec![0u8; 3 * 4096];
    for (i, b) in noise.iter_mut().enumerate() {
        *b = (i.wrapping_mul(2_654_435_761) >> 13) as u8;
    }
    for len in [1, 7, 39, 55, 4151, noise.len()] {
        let mut probe = noise[..len].to_vec();
        if len > 7 {
            probe[..7].copy_from_slice(&request[..7]);
        }
        assert!(e2e.admit(&probe, now()).is_err());
        tried += 1;
    }
    assert_eq!(e2e.counts.refused_open.load(SeqCst), tried);
    assert_eq!(e2e.counts.opened.load(SeqCst), 0);
    for body in [vec![], vec![0u8], noise.clone()] {
        let r = call(
            &td,
            "POST",
            "/v2/e2e/chat",
            Some(ohttp::MEDIA_TYPE_REQUEST),
            body,
        )
        .await;
        assert_eq!(r.status, 400);
    }
    let (status, response, _) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
    assert_eq!(status, 200);
    assert!(!response.is_empty());
}

// ── The real model, on CPU ───────────────────────────────────────────────────

/// A model that records each generation: prompt, decoding and text.
struct Recorded {
    inner: Box<dyn LoadedModel>,
    log: Arc<Mutex<Vec<(crate::prompt::Prompt, GenerationParams, String)>>>,
}

impl LoadedModel for Recorded {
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
        let c = self.inner.generate_with(prompt, params)?;
        self.log
            .lock()
            .unwrap()
            .push((prompt.clone(), params.clone(), c.text.clone()));
        Ok(c)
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

const QWEN3_QUESTION: &str = "What is the capital of France? Answer with one word.";

/// Qwen3-0.6B from `dir` (the catalog's files), through the candle backend.
fn qwen3(dir: &str, key: &ReleasedKey) -> anyhow::Result<Box<dyn LoadedModel>> {
    use crate::backend::InferenceBackend as _;
    let read = |f: &str| std::fs::read(format!("{dir}/{f}"));
    crate::candle_backend::CandleBackend::cpu(crate::candle_backend::ModelArtifacts {
        config_json: read("config.json")?,
        tokenizer_json: read("tokenizer.json")?,
    })
    .load(&read("model.safetensors")?, key)
}

/// (a) with the real model: Qwen3-0.6B's weights, the catalog's digest,
/// on CPU, behind the TD. The caller's text is what the model generated
/// for the question, and what a second load generates from the same prompt.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs X0NE_E2E_QWEN3_DIR (Qwen3-0.6B) and a release build: scripts/e2e-local.sh"]
async fn qwen3_answers_a_sealed_question_through_the_carrier() {
    let dir = std::env::var("X0NE_E2E_QWEN3_DIR").expect("X0NE_E2E_QWEN3_DIR");
    let log = Arc::new(Mutex::new(Vec::new()));
    let (d, l) = (dir.clone(), log.clone());
    let model: Maker = Arc::new(move |key| {
        Ok(Box::new(Recorded {
            inner: qwen3(&d, key)?,
            log: l.clone(),
        }) as Box<dyn LoadedModel>)
    });
    let lab = Lab::new().await;
    let t0 = Instant::now();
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
    release_and_wait(&td).await;
    eprintln!("qwen3: loaded in {:.1} s", t0.elapsed().as_secs_f32());
    let carrier = Carrier::start(&lab, &td).await;
    let caller = Caller::of(&carrier);
    let client = caller.verified(&lab.policy(&lab.honest())).await.unwrap();
    let body = serde_json::to_vec(&json!({
        "messages": [{ "role": "user", "content": QWEN3_QUESTION }],
        "temperature": 0,
    }))
    .unwrap();
    let (request, pending) = client.seal_chat(&body, &test_random(), now()).unwrap();
    let t1 = Instant::now();
    let (status, response, _) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
    eprintln!(
        "qwen3: sealed answer in {:.1} s",
        t1.elapsed().as_secs_f32()
    );
    assert_eq!(status, 200);
    let digest = catalog_digest();
    let (answer, checked) = pending.open_verified(&response, &digest, now()).unwrap();
    let checked = checked.expect("receipt");
    let (prompt, params, generated) = log.lock().unwrap().last().cloned().expect("a generation");
    assert!(prompt.as_str().contains(QWEN3_QUESTION));
    assert!(params.sampling.is_none(), "greedy");
    assert_eq!(checked.text, generated, "the text is the model's");
    assert_eq!(answer.status, 200);
    assert!(checked.text.contains("Paris"), "{:?}", checked.text);

    let key = crate::keys::release(
        &crate::server::tests::proof(),
        &x0ne_confidential::model::AttestationEvidence {
            format: x0ne_confidential::model::EvidenceFormat::StructuredClaims,
            payload: vec![],
            collected_at_unix: 1_000,
        },
        "model-key-1",
        &crate::server::tests::MemBroker,
        1_000,
    )
    .unwrap();
    let again = qwen3(&dir, &key)
        .unwrap()
        .generate_with(&prompt, &params)
        .unwrap();
    assert_eq!(again.text, generated, "another load, the same prompt");
    assert_carried_blind(&carrier.seen, &[b"France", b"Paris"]);
}

// ── The wasm32 build, in Node, through the carrier ───────────────────────────

/// The browser's path through the carrier: the wasm32 build (`test-anchor`,
/// the synthetic root) in Node verifies, seals, opens, checks the receipt.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the wasm32 build and Node: scripts/e2e-local.sh"]
async fn wasm_in_node_through_the_carrier() {
    wasm_through_the_carrier(false).await;
}

/// The same on a GPU-attested session: the page asks the carrier for
/// NRAS's verdict (`OP_NRAS_REQUEST`, `/v2/e2e/nras`), the wasm module
/// checks it, the bench's NVIDIA intermediate pinned.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the wasm32 build and Node: scripts/e2e-local.sh"]
async fn wasm_gpu_session_in_node_through_the_carrier() {
    wasm_through_the_carrier(true).await;
}

/// The C ABI's policy for the honest TD of `lab`: the lab's reference under
/// the TEST keys, its measurements pinned, the catalog's digest, the lab's
/// Intel root, and NVIDIA's intermediate for a GPU session.
fn abi_policy(lab: &Lab, gpu: bool) -> Value {
    let honest = lab.honest();
    let r = honest.rtmr();
    let json = String::from_utf8(reference_json()).unwrap();
    let (signature, proof) = attest::sign_reference_under_test_keys(json.as_bytes(), now());
    let mut policy = json!({
        "reference_json": json,
        "reference_sig_b64": b64(&signature),
        "reference_tlog_proof": proof,
        "reference_keys": "test",
        "machine_type": MACHINE,
        "mrtd_hex": hex(&honest.mrtd),
        "rtmr1_hex": hex(&r[1]),
        "rtmr2_hex": hex(&r[2]),
        "rtmr3_hex": hex(&r[3]),
        "model_digest_hex": catalog_digest(),
        "root_der_b64": b64(&lab.intel.root_der),
        "gce_root_der_b64": b64(&google_root()),
        "attest": "cpu",
    });
    if gpu {
        policy["attest"] = json!("cpu+gpu");
        policy["nras_intermediate_der_b64"] = json!(b64(&lab.nvidia.intermediate_der()));
    }
    policy
}

async fn wasm_through_the_carrier(gpu: bool) {
    let wasm = std::env::var("X0NE_SDK_WASM").expect("X0NE_SDK_WASM: the test-anchor build");
    let node = std::env::var("X0NE_NODE").unwrap_or_else(|_| "node".into());
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    let td = if gpu {
        ready_gpu_td(&lab, lab.honest(), &runs).await
    } else {
        ready_td(&lab, &runs).await
    };
    let carrier = Carrier::start(&lab, &td).await;
    let policy = abi_policy(&lab, gpu);
    let asked = lab.nras_answers.load(SeqCst);
    let reference = hex(&[0x3c; 32]);
    let smoke = |streamed: bool, reference: Option<&str>| {
        let reference = reference.unwrap_or_default().to_string();
        let (node, wasm, url, policy) = (
            node.clone(),
            wasm.clone(),
            carrier.url.clone(),
            policy.to_string(),
        );
        async move {
            let out = tokio::task::spawn_blocking(move || {
                std::process::Command::new(node)
                    .arg(concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/../x0ne-sdk/js/smoke.mjs"
                    ))
                    .arg(wasm)
                    .arg(url)
                    .arg(policy)
                    .arg(QUESTION)
                    .env("X0NE_SMOKE_STREAM", if streamed { "1" } else { "0" })
                    .env("X0NE_SMOKE_REFERENCE", reference)
                    .output()
                    .expect("node runs")
            })
            .await
            .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout).to_string();
            let v: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
                panic!("{e}: {stdout} {}", String::from_utf8_lossy(&out.stderr))
            });
            assert_eq!(out.status.success(), v["error"].is_null(), "{v}");
            v
        }
    };
    // The same question as a sealed stream: every frame pushed as it came,
    // the deltas shown unverified, the receipt checked at the end. This
    // carrier's HTTP route answers the TD's body whole, so Node may read it
    // in one frame; the frame-by-frame reading is the relay's test.
    let v = smoke(true, None).await;
    assert_eq!(v["status"], 200, "{v}");
    assert_eq!(v["receipt"]["checked"], true, "{v}");
    assert_eq!(v["text"], ANSWER, "{v}");
    assert_eq!(v["chunks"], 16, "{v}");
    assert!(v["streamed"]["frames"].as_u64().unwrap() >= 1, "{v}");
    assert!(v["streamed"]["deltas"].as_u64().unwrap() >= 1, "{v}");
    assert_eq!(v["streamed"]["unverified_matches"], true, "{v}");
    assert!(v.get("usage").is_none(), "{v}");
    // Asked with a usage reference: the same stream in frames, its counts
    // those the receipt signs.
    let v = smoke(true, Some(&reference)).await;
    assert_eq!(v["text"], ANSWER, "{v}");
    assert_eq!(v["chunks"], 16, "{v}");
    assert_eq!(v["streamed"]["unverified_matches"], true, "{v}");
    assert_eq!(v["usage"]["zero"], false, "{v}");
    for count in ["prompt_tokens", "completion_tokens"] {
        assert!(v["usage"][count].as_u64().unwrap() > 0, "{v}");
        assert_eq!(v["usage"][count], v["receipt"]["signed"][count], "{v}");
    }
    // It says so to a gateway, which serves this stream to no other caller.
    let accept = format!("accept: {}", x0ne_sdk::metered::MEDIA_TYPE_METERED);
    let heads = recorded(&carrier.seen);
    let asking = heads.iter().filter(|(_, b)| contains(b, accept.as_bytes()));
    assert_eq!(asking.count(), 1, "one request, the metered one");
    // A carrier that keeps the reference from the TD: the stream it brings
    // is not the one asked, refused before a delta is shown.
    carrier.tamper(Tamper::DropReference);
    let v = smoke(true, Some(&reference)).await;
    let e = v["error"].as_str().unwrap();
    assert!(e.contains(x0ne_sdk::metered::MEDIA_TYPE_METERED), "{e}");
    assert!(e.contains(ohttp::MEDIA_TYPE_CHUNKED_RESPONSE), "{e}");
    carrier.tamper(Tamper::None);
    let v = smoke(false, None).await;
    assert_eq!(v["status"], 200, "{v}");
    assert_eq!(v["receipt"]["checked"], true, "{v}");
    assert_eq!(v["text"], ANSWER, "{v}");
    assert_eq!(v["wasm_imports"], 0, "{v}");
    assert_eq!(
        v["verified"]["session_config"],
        serde_json::to_value(&td.state.config.config).unwrap(),
        "the page reads the session config the quote bound: {v}"
    );
    if gpu {
        assert_eq!(
            v["verified"]["gpu_ueids"],
            json!([crate::nras::tests::GPU_SERIAL_DECIMAL]),
            "{v}"
        );
        assert_eq!(
            lab.nras_answers.load(SeqCst),
            asked,
            "NRAS's verdict came in the document"
        );
    } else {
        assert_eq!(v["verified"]["gpu_ueids"], json!([]), "{v}");
        assert_eq!(lab.nras_answers.load(SeqCst), asked, "no NRAS call");
    }
    assert_carried_blind(&carrier.seen, &[QUESTION_NEEDLE, ANSWER_NEEDLE]);
}

// ── The sealed stream (docs/sdk-e2e.md, step 6) ──────────────────────────────

fn stream_question(text: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "stream": true,
        "messages": [{ "role": "user", "content": text }],
    }))
    .unwrap()
}

/// One chunk of a sealed stream as the carrier saw it: when its last byte
/// came, after the request left, and its bytes; the response nonce leads
/// the first.
struct SeenChunk {
    at: Duration,
    bytes: Vec<u8>,
}

/// The TD's reply to a sealed request, read frame by frame as a carrier
/// reads it.
struct Streamed {
    status: u16,
    headers: HeaderMap,
    /// When the head came, after the request left.
    head: Duration,
    /// Each body frame: when it came, its bytes.
    frames: Vec<(Duration, Vec<u8>)>,
}

impl Streamed {
    fn bytes(&self) -> Vec<u8> {
        self.frames.iter().flat_map(|(_, b)| b.clone()).collect()
    }

    /// The body cut at its chunks (draft-08 §6.2): the 16-byte nonce and
    /// the first chunk, then one per varint length, the final one (a zero
    /// length) to the end.
    fn chunks(&self) -> Vec<SeenChunk> {
        let mut arrival = Vec::new();
        for (at, b) in &self.frames {
            arrival.extend(std::iter::repeat_n(*at, b.len()));
        }
        let wire = self.bytes();
        let mut out = Vec::new();
        let mut from = 0;
        for bytes in chunks_of(&wire) {
            from += bytes.len();
            out.push(SeenChunk {
                at: arrival[from - 1],
                bytes,
            });
        }
        out
    }
}

/// `wire`, a chunked response body, cut at its chunks (draft-08 §6.2): the
/// 16-byte nonce and the first chunk, then one per varint length, the final
/// one (a zero length) to the end.
pub(crate) fn chunks_of(wire: &[u8]) -> Vec<Vec<u8>> {
    let (mut out, mut from, mut at) = (Vec::new(), 0, 16);
    while at < wire.len() {
        let first = wire[at];
        let n = 1usize << (first >> 6);
        let mut len = u64::from(first & 0x3f);
        for b in &wire[at + 1..at + n] {
            len = (len << 8) | u64::from(*b);
        }
        let end = if len == 0 {
            wire.len()
        } else {
            at + n + len as usize
        };
        out.push(wire[from..end].to_vec());
        from = end;
        at = end;
    }
    out
}

/// `body` POSTed to the TD as the carrier does, with `ctype`; the answer
/// read frame by frame. Both recorded in clear, as the carrier holds them.
async fn carry_stream(c: &CarrierState, ctype: &str, body: Vec<u8>) -> Streamed {
    use hyper::body::Body as _;
    let sent = stream(
        &c.seen,
        "carrier->td clear POST /v2/e2e/chat (stream)".into(),
    );
    sent.lock().unwrap().extend_from_slice(&body);
    let mut send = mtls(&c.td, &c.tls).await;
    let req = axum::http::Request::builder()
        .method("POST")
        .uri("/v2/e2e/chat")
        .header(header::HOST, "td")
        .header(header::CONTENT_TYPE, ctype)
        .body(axum::body::Body::from(body))
        .unwrap();
    send.ready().await.unwrap();
    let t = Instant::now();
    let resp = send.send_request(req).await.unwrap();
    let head = t.elapsed();
    let (status, headers) = (resp.status().as_u16(), resp.headers().clone());
    let mut incoming = Box::pin(resp.into_body());
    let mut frames = Vec::new();
    while let Some(frame) = std::future::poll_fn(|cx| incoming.as_mut().poll_frame(cx)).await {
        let Ok(data) = frame.unwrap().into_data() else {
            continue;
        };
        frames.push((t.elapsed(), data.to_vec()));
    }
    let got = stream(
        &c.seen,
        "td->carrier clear POST /v2/e2e/chat (stream)".into(),
    );
    {
        let mut g = got.lock().unwrap();
        g.extend_from_slice(format!("{status}\r\n").as_bytes());
        for (k, v) in &headers {
            g.extend_from_slice(format!("{k}: {}\r\n", v.to_str().unwrap_or("")).as_bytes());
        }
        for (_, b) in &frames {
            g.extend_from_slice(b);
        }
    }
    Streamed {
        status,
        headers,
        head,
        frames,
    }
}

/// The text of deltas a stream handed out, still unverified.
fn unverified(deltas: Vec<x0ne_sdk::sealed_stream::UnverifiedDelta>) -> Vec<String> {
    deltas
        .into_iter()
        .map(x0ne_sdk::sealed_stream::UnverifiedDelta::into_unverified_text)
        .collect()
}

/// A verified client of a ready TD, and its carrier.
async fn stream_lab() -> (Lab, Td, Carrier, Client, Arc<AtomicUsize>) {
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    let td = ready_td(&lab, &runs).await;
    let carrier = Carrier::start(&lab, &td).await;
    let client = Caller::of(&carrier)
        .verified(&lab.policy(&lab.honest()))
        .await
        .expect("the honest TD's key verifies");
    (lab, td, carrier, client, runs)
}

/// Sizes of a stream's chunks as the carrier sees them, at L = 256: the
/// first carries the nonce, the last 16384 bytes of plaintext.
pub(crate) fn stream_sizes(chunks: usize) -> Vec<usize> {
    let mut sizes = vec![16 + 2 + 256 + 16];
    sizes.extend(std::iter::repeat_n(2 + 256 + 16, chunks - 2));
    sizes.push(1 + 16_384 + 16);
    sizes
}

/// SECURITY, step 6: a question sealed as a chunked request crosses the
/// carrier; its answer comes back chunk by chunk, the caller opens each as
/// it arrives and checks the receipt of the last over the whole text. No
/// byte the carrier moved or held holds the question or the answer; every
/// chunk is of the cadence's size. A failure is a stream that tells a
/// carrier its text, or one the caller cannot read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sealed_stream_crosses_the_carrier_chunk_by_chunk_and_its_receipt_checks() {
    let (_lab, td, carrier, client, runs) = stream_lab().await;
    let ran = runs.load(SeqCst);
    let (request, mut pending) = client
        .seal_chat_stream(&stream_question(QUESTION), &test_random(), now())
        .unwrap();
    let r = carry_stream(&carrier.state, ohttp::MEDIA_TYPE_CHUNKED_REQUEST, request).await;
    assert_eq!(r.status, 200);
    assert_eq!(
        r.headers.get(header::CONTENT_TYPE).unwrap(),
        ohttp::MEDIA_TYPE_CHUNKED_RESPONSE
    );
    assert_eq!(r.headers.get("incremental").unwrap(), "?1");
    let mut deltas = Vec::new();
    for (_, frame) in &r.frames {
        deltas.extend(unverified(pending.push(frame).unwrap()));
    }
    let (answer, checked) = pending.finish(&catalog_digest(), now()).unwrap();
    assert_eq!(answer.status, 200);
    assert_eq!(answer.text, ANSWER);
    // Words come 5 ms apart, ticks 100 ms: the text pending at a tick is one event.
    assert_eq!(deltas.concat(), ANSWER);
    assert_eq!(checked.unwrap().text, ANSWER);
    assert_eq!(runs.load(SeqCst), ran + 1, "the model ran once");
    let chunks = r.chunks();
    let sizes: Vec<usize> = chunks.iter().map(|c| c.bytes.len()).collect();
    assert_eq!(sizes, stream_sizes(16));
    assert_eq!(answer.chunks, 16);
    assert_carried_blind(&carrier.seen, &[QUESTION_NEEDLE, ANSWER_NEEDLE]);
    assert_eq!(td.state.e2e.counts.streams.load(SeqCst), 1);
}

/// `0` under the catalog's digest, so the TD serves it.
struct Cataloged(Box<dyn LoadedModel>);

impl LoadedModel for Cataloged {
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
    fn generate(
        &self,
        prompt: &crate::prompt::Prompt,
        max_tokens: usize,
    ) -> anyhow::Result<(String, (u32, u32))> {
        self.0.generate(prompt, max_tokens)
    }
    fn generate_with(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &GenerationParams,
    ) -> anyhow::Result<crate::backend::Completion> {
        self.0.generate_with(prompt, params)
    }
    fn generate_streaming(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &GenerationParams,
        sink: &mut dyn crate::backend::TokenSink,
    ) -> anyhow::Result<crate::backend::Completion> {
        self.0.generate_streaming(prompt, params, sink)
    }
    fn chat_prompt(&self, messages: &[crate::server::ChatMessage]) -> crate::prompt::Prompt {
        self.0.chat_prompt(messages)
    }
    fn generate_turn(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &GenerationParams,
        conversation: Option<&crate::conversation::Turn>,
        sink: &mut dyn crate::backend::TokenSink,
    ) -> anyhow::Result<crate::backend::Completion> {
        self.0.generate_turn(prompt, params, conversation, sink)
    }
    fn model_digest_hex(&self) -> String {
        catalog_digest()
    }
    fn compute_device(&self) -> String {
        self.0.compute_device()
    }
    fn isolation(&self) -> crate::backend::Isolation {
        self.0.isolation()
    }
}

/// [`Scripted`] blind to the decoding asked: no sampling, no schema refused,
/// the scripted text streamed whatever the request, as a backend that
/// dropped them would.
struct Blind(Scripted);

impl LoadedModel for Blind {
    fn generate(
        &self,
        prompt: &crate::prompt::Prompt,
        max_tokens: usize,
    ) -> anyhow::Result<(String, (u32, u32))> {
        self.0.generate(prompt, max_tokens)
    }
    fn generate_streaming(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &GenerationParams,
        sink: &mut dyn crate::backend::TokenSink,
    ) -> anyhow::Result<crate::backend::Completion> {
        let (text, (prompt_tokens, completion_tokens)) =
            self.0.generate(prompt, params.max_tokens)?;
        if sink.started().is_break() || sink.delta(&text).is_break() {
            return Err(crate::backend::Cancelled.into());
        }
        Ok(crate::backend::Completion {
            text,
            prompt_tokens,
            completion_tokens,
            stopped: false,
            length: false,
        })
    }
    fn chat_prompt(&self, messages: &[crate::server::ChatMessage]) -> crate::prompt::Prompt {
        self.0.chat_prompt(messages)
    }
    fn model_digest_hex(&self) -> String {
        self.0.model_digest_hex()
    }
    fn compute_device(&self) -> String {
        self.0.compute_device()
    }
    fn isolation(&self) -> crate::backend::Isolation {
        self.0.isolation()
    }
}

/// A verified client of a ready TD serving `model`, and its carrier.
async fn lab_serving(model: Maker) -> (Lab, Td, Carrier, Client) {
    lab_serving_as(MODEL, model).await
}

/// [`lab_serving`] of a session of the catalog's model `name`.
async fn lab_serving_as(name: &str, model: Maker) -> (Lab, Td, Carrier, Client) {
    lab_serving_up_to(name, model, 64).await
}

/// [`lab_serving_as`], under a ceiling of `max_completion_tokens` per answer.
async fn lab_serving_up_to(
    name: &str,
    model: Maker,
    max_completion_tokens: usize,
) -> (Lab, Td, Carrier, Client) {
    let lab = Lab::new().await;
    let spec = Spec {
        td: lab.honest(),
        gpu: false,
        model,
        max_completion_tokens,
        quote_limits: cloud_serve::QuoteLimits::default(),
    };
    let td = start_td_of(name, &lab, spec, Arc::new(test_random), 86_400).await;
    release_and_wait(&td).await;
    let carrier = Carrier::start(&lab, &td).await;
    let client = Caller::of(&carrier)
        .verified(&lab.policy(&lab.honest()))
        .await
        .expect("the honest TD's key verifies");
    (lab, td, carrier, client)
}

/// `body` sealed as a stream across `carrier`: the sizes the carrier saw,
/// and what the caller's `finish` made of it.
async fn stream_through(
    client: &Client,
    carrier: &Carrier,
    body: &[u8],
) -> (
    Vec<usize>,
    x0ne_sdk::sealed_stream::StreamAnswer,
    Option<x0ne_sdk::receipt::Checked>,
) {
    let (request, mut pending) = client
        .seal_chat_stream(body, &test_random(), now())
        .unwrap();
    let r = carry_stream(&carrier.state, ohttp::MEDIA_TYPE_CHUNKED_REQUEST, request).await;
    assert_eq!(r.status, 200);
    let sizes: Vec<usize> = r.chunks().iter().map(|c| c.bytes.len()).collect();
    for (_, frame) in &r.frames {
        pending.push(frame).unwrap();
    }
    let (answer, checked) = pending.finish(&catalog_digest(), now()).unwrap();
    (sizes, answer, checked)
}

/// SECURITY: a sealed stream's final receipt signs the decoding its
/// question asked, which the caller checks (`PendingStream::finish`): the
/// sampling and seed, the schema's digest, a text that is a document of it.
/// The model is the qwen3 fixture over JSON pieces, on CPU. A failure: a
/// stream drawn or shaped otherwise than asked taken as asked.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sealed_stream_signs_the_decoding_asked_and_holds_its_schema() {
    let maker: Maker =
        Arc::new(|_| Ok(Box::new(Cataloged(crate::e2e_sdk_tests::json_model())) as _));
    let (_lab, _td, carrier, client) = lab_serving(maker).await;
    let schema = json!({"type": "object", "properties": {"ok": {"type": "boolean"},
        "n": {"enum": [0, 1, 2, 10]}}, "required": ["ok", "n"], "additionalProperties": false});
    let body = serde_json::to_vec(&json!({
        "stream": true,
        "messages": [{"role": "user", "content": "x y"}],
        "temperature": 1.0, "seed": 4, "max_tokens": 40,
        "response_format": {"type": "json_schema",
            "json_schema": {"name": "r", "strict": true, "schema": schema}},
    }))
    .unwrap();
    let (sizes, answer, checked) = stream_through(&client, &carrier, &body).await;
    assert_eq!(answer.status, 200, "{answer:?}");
    assert_eq!(sizes, stream_sizes(sizes.len()));
    let checked = checked.expect("a 200 without an error carries a receipt");
    let v: Value = serde_json::from_str(&checked.text).unwrap();
    assert!(v["ok"].is_boolean() && v["n"].is_u64(), "{}", checked.text);
    assert_eq!(
        checked.signed["json_schema_sha256_hex"],
        json!(x0ne_sdk::json_schema::schema_sha256_hex(&schema))
    );
    assert_eq!(
        checked.signed["sampling"],
        json!({"temperature": 1.0, "top_p": 1.0, "seed": 4})
    );
}

/// SECURITY: a conversation crosses the sealed stream as it crosses the
/// whole path: the TD serves it with its signed context, the handle of the
/// next turn comes back from `finish` alone, checked against the receipt's
/// commitment, and the next turn, streamed, reuses the first one's keys
/// and values. No byte the carrier moved holds a handle. A failure: a turn
/// served on the sealed stream with no signed context, a handle the SDK
/// takes unchecked, or one the carrier can read.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_conversation_crosses_the_sealed_stream_and_the_sdk_checks_its_context() {
    let maker: Maker =
        Arc::new(|_| Ok(Box::new(Cataloged(crate::e2e_sdk_tests::chat_model())) as _));
    let (_lab, _td, carrier, client) = lab_serving(maker).await;
    let question = json!({"role": "user", "content": "t1 t2 t3 t4 t5"});
    let body = serde_json::to_vec(&json!({"stream": true, "messages": [question],
        "max_tokens": 2, "x0ne": {"conversation": "new"}}))
    .unwrap();
    let (_, answer, checked) = stream_through(&client, &carrier, &body).await;
    assert_eq!(answer.status, 200, "{answer:?}");
    let checked = checked.expect("a 200 without an error carries a receipt");
    assert_eq!(checked.signed["context"]["turn"], json!(1));
    assert_eq!(
        checked.signed["isolation"]["kv_cache_shared_between_requests"],
        json!(true)
    );
    let handle = answer.conversation.expect("the next turn's handle").handle;
    let body = serde_json::to_vec(&json!({"stream": true, "messages": [question,
        {"role": "assistant", "content": checked.text}, {"role": "user", "content": "t6"}],
        "max_tokens": 2, "x0ne": {"conversation": handle.hex()}}))
    .unwrap();
    let (_, answer, checked) = stream_through(&client, &carrier, &body).await;
    assert_eq!(answer.status, 200, "{answer:?}");
    let checked = checked.expect("a 200 without an error carries a receipt");
    assert_eq!(checked.signed["context"]["turn"], json!(2));
    assert!(checked.signed["context"]["reused_tokens"].as_u64().unwrap() > 0);
    let next = answer.conversation.expect("the next turn's handle").handle;
    assert_ne!(next, handle, "a handle serves one turn");
    let (handle, next) = (handle.hex(), next.hex());
    assert_carried_blind(&carrier.seen, &[handle.as_bytes(), next.as_bytes()]);
}

/// SECURITY: a model that keeps no conversation refuses one asked on the
/// sealed stream by name, inside the stream, as the whole path answers 400
/// (docs/api.md): never a stream served as if no conversation were asked,
/// whose receipt would sign no context. A failure: a conversation silently
/// dropped, the model run.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_model_that_keeps_no_conversation_refuses_one_on_the_sealed_stream() {
    let (_lab, _td, carrier, client, runs) = stream_lab().await;
    let ran = runs.load(SeqCst);
    let body = serde_json::to_vec(&json!({"stream": true,
        "messages": [{"role": "user", "content": QUESTION}],
        "x0ne": {"conversation": "new"}}))
    .unwrap();
    let (sizes, answer, checked) = stream_through(&client, &carrier, &body).await;
    assert_eq!(sizes, stream_sizes(16));
    assert!(checked.is_none());
    let error = answer.error.expect("refused inside the stream");
    assert_eq!(error["status"], json!(400), "{error}");
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .contains("x0ne.conversation"),
        "{error}"
    );
    assert_eq!(runs.load(SeqCst), ran, "the model did not run");
}

/// Thinking on the sealed stream is refused by name, 400 at a success's
/// sizes, the model not run: its framer counts the text one way. A
/// failure: reasoning streamed as `content`, or the field ignored.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn thinking_is_refused_on_the_sealed_stream_before_the_model() {
    let (_lab, _td, carrier, client, runs) = stream_lab().await;
    let ran = runs.load(SeqCst);
    let body = serde_json::to_vec(&json!({"stream": true,
        "messages": [{"role": "user", "content": QUESTION}],
        "chat_template_kwargs": {"enable_thinking": true}}))
    .unwrap();
    let (sizes, answer, checked) = stream_through(&client, &carrier, &body).await;
    assert_eq!(sizes, stream_sizes(16));
    assert!(checked.is_none());
    assert_eq!(answer.status, 400);
    let error = answer.error.expect("refused inside the stream");
    assert!(
        error["message"]
            .as_str()
            .unwrap()
            .contains("chat_template_kwargs.enable_thinking"),
        "{error}"
    );
    assert_eq!(runs.load(SeqCst), ran, "the model did not run");
}

/// The catalog's name [`gpt_oss`] is served under, a session of its own family.
const GPT_OSS: &str = "gpt-oss:20b";

/// The scripted gpt-oss under the catalog's digest for [`GPT_OSS`], counting
/// its runs in `runs` (`harmony::scripted`).
fn gpt_oss(runs: &Arc<AtomicUsize>) -> Maker {
    let runs = runs.clone();
    Arc::new(move |_| {
        let mut model = crate::harmony::scripted::Model::new(crate::harmony::scripted::ANSWERED);
        model.digest = digest_of(GPT_OSS);
        model.runs = runs.clone();
        Ok(Box::new(model) as Box<dyn LoadedModel>)
    })
}

/// SECURITY: gpt-oss's first client path. A question sealed whole crosses
/// the carrier unread; the answer the caller opens shows the analysis as
/// `reasoning_content` and the final message as `content`, and x0ne-sdk
/// checks both against the receipt, which signs the effort asked. No byte
/// the carrier moved holds the question, the reasoning or the answer. A
/// failure: a gpt-oss answer the caller cannot check, or a carrier that
/// reads it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sealed_gpt_oss_answer_crosses_the_carrier_and_both_channels_check() {
    let runs = Arc::new(AtomicUsize::new(0));
    let (_lab, _td, carrier, client) = lab_serving_as(GPT_OSS, gpt_oss(&runs)).await;
    let caller = Caller::of(&carrier);
    let body = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": QUESTION}],
        "reasoning_effort": "high", "max_completion_tokens": 32}))
    .unwrap();
    let (request, pending) = client.seal_chat(&body, &test_random(), now()).unwrap();
    let (status, response, _) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&response));
    assert_eq!(runs.load(SeqCst), 1, "the model ran once");
    let (answer, checked) = pending
        .open_verified(&response, &digest_of(GPT_OSS), now())
        .expect("the answer opens and its receipt checks");
    assert_eq!(answer.status, 200);
    let shown: Value = serde_json::from_slice(&answer.body).unwrap();
    assert_eq!(shown["choices"][0]["finish_reason"], "stop");
    let checked = checked.expect("a 200 carries a receipt");
    assert_eq!(checked.text, "Paris is the capital.");
    assert_eq!(checked.reasoning.as_deref(), Some("The user asks."));
    assert_eq!(checked.signed["reasoning_effort"], json!("high"));
    assert!(checked.signed["reasoning_commitment_hex"].is_string());
    assert_carried_blind(
        &carrier.seen,
        &[QUESTION_NEEDLE, b"user asks", b"Paris", b"reasoning_effort"],
    );
}

/// SECURITY: the served context, 8192 tokens, through the sealed path: `/v2/ready` names it; an
/// answer that fills it opens and its receipt checks; a prompt that fills it is a sealed 413 and
/// opens no session. The carrier reads neither. A failure: a long question or answer the
/// sealed path cannot carry, or one the carrier reads.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_whole_gpt_oss_context_crosses_the_sealed_path() {
    let opened: Arc<Mutex<Vec<Vec<u32>>>> = Arc::default();
    let sessions = opened.clone();
    let model: Maker = Arc::new(move |_| {
        let long = format!(
            "<|channel|> final <|message|> {}",
            vec!["Paris"; 9000].join(" ")
        );
        let mut model = crate::harmony::scripted::Model::new(&long);
        model.digest = digest_of(GPT_OSS);
        model.opened = sessions.clone();
        Ok(Box::new(model) as Box<dyn LoadedModel>)
    });
    let (_lab, td, carrier, client) = lab_serving_up_to(GPT_OSS, model, 16_384).await;
    let ready = call(&td, "GET", "/v2/ready", None, vec![]).await;
    let ready: Value = serde_json::from_slice(&ready.body).unwrap();
    assert_eq!(ready["context_tokens"], 8192, "{ready}");
    let caller = Caller::of(&carrier);
    for (words, want, sessions) in [(1, 200, 1), (4000, 200, 2), (8192, 413, 2)] {
        let text = format!("{QUESTION}{}", " Grenoble".repeat(words));
        let body = serde_json::to_vec(&json!({
            "messages": [{"role": "user", "content": text}],
            "max_completion_tokens": 16_384}))
        .unwrap();
        let (request, pending) = client.seal_chat(&body, &test_random(), now()).unwrap();
        let (_, response, _) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
        let (answer, checked) = pending
            .open_verified(&response, &digest_of(GPT_OSS), now())
            .expect("the answer opens");
        assert_eq!(answer.status, want, "{words}");
        assert_eq!(opened.lock().unwrap().len(), sessions, "{words}");
        if want == 200 {
            let checked = checked.expect("a 200 carries a receipt");
            let count = |field: &str| checked.signed[field].as_u64().unwrap();
            assert_eq!(count("prompt_tokens") + count("completion_tokens"), 8192);
            // `<|channel|> final <|message|>` before the text.
            let written = usize::try_from(count("completion_tokens")).unwrap() - 3;
            assert_eq!(checked.text, vec!["Paris"; written].join(" "));
        }
    }
    assert_carried_blind(&carrier.seen, &[QUESTION_NEEDLE, b"Grenoble", b"Paris"]);
}

/// SECURITY: no log line, no error and no `/v2/ready` of a TD that serves
/// gpt-oss holds a word of the question, of its reasoning or of its answer.
/// A child process serves the sealed path with the scripted gpt-oss: a whole
/// answer, one refused because it calls a tool (500), a prompt past the
/// context (413), and 400s: a stop, a schema, a field named by the request's
/// own words, at the top and in an object, and a JSON cut in its middle;
/// then a TD whose load failed is asked. It checks each error, `/v2/ready`
/// after each request, and all it wrote on stdout and stderr is read here. A
/// failure: the text of a request where the host reads it.
#[test]
fn a_gpt_oss_question_and_its_answer_are_in_no_log_no_error_and_no_ready() {
    const NAME: &str = "a_gpt_oss_question_and_its_answer_are_in_no_log_no_error_and_no_ready";
    let Some(journal) = journal_of_a_child(NAME, gpt_oss_asked_and_refused) else {
        return;
    };
    for needle in GPT_OSS_NEEDLES {
        assert!(
            !journal.contains(needle),
            "{needle:?} is written: {journal}"
        );
    }
}

/// What the test `name` of this file writes on stdout and stderr in a
/// process of its own, where it runs `served` to its end; `None` there.
fn journal_of_a_child<F: std::future::Future<Output = ()>>(
    name: &str,
    served: impl FnOnce() -> F,
) -> Option<String> {
    const CHILD: &str = "X0NE_JOURNAL_CHILD";
    const DONE: &str = "child: every case asked";
    if std::env::var_os(CHILD).is_some() {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .unwrap()
            .block_on(served());
        eprintln!("{DONE}");
        return None;
    }
    let test = format!("e2e_td_tests::{name}");
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &test, "--nocapture", "--test-threads=1"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let journal = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
    assert!(out.status.success(), "{journal}");
    assert!(
        journal.contains(DONE),
        "the child served nothing: {journal}"
    );
    Some(journal)
}

/// SECURITY: on a model that takes a `response_format` schema, the refusal
/// of a schema gives back the path of its subschema in JSON Schema's own
/// words and positions, and no property name: not to the caller who sent
/// it, and nowhere else. A child serves the sealed path; the answer the
/// caller opens holds the path and not the name, and neither what the
/// carrier moved, `/v2/ready` nor all the child wrote holds the name. A
/// failure: a name of the caller's schema in an error or where the host
/// reads it.
#[test]
fn the_path_a_schema_error_gives_back_is_in_no_log_and_no_ready() {
    const NAME: &str = "the_path_a_schema_error_gives_back_is_in_no_log_and_no_ready";
    let served = || async {
        let (_lab, td, carrier, client, runs) = stream_lab().await;
        let ran = runs.load(SeqCst);
        let schema = json!({"type": "object", "properties": {"Perrache": {"pattern": "a"}}});
        let body = serde_json::to_vec(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema",
                "json_schema": {"name": "x", "schema": schema}}}))
        .unwrap();
        let (request, pending) = client.seal_chat(&body, &test_random(), now()).unwrap();
        let (_, response, _) = Caller::of(&carrier)
            .send(request, ohttp::MEDIA_TYPE_REQUEST)
            .await;
        let (answer, _) = pending
            .open_verified(&response, &catalog_digest(), now())
            .expect("the answer opens");
        assert_eq!(answer.status, 400);
        assert!(
            contains(&answer.body, b"schema.properties[0]: `pattern`"),
            "no path given back"
        );
        assert!(
            !contains(&answer.body, QUESTION_NEEDLE),
            "a property name in the 400"
        );
        assert_eq!(runs.load(SeqCst), ran, "the model did not run");
        assert_carried_blind(&carrier.seen, &[QUESTION_NEEDLE]);
        let ready = call(&td, "GET", "/v2/ready", None, vec![]).await;
        assert!(contains(&ready.body, b"\"ready\":true"));
        assert!(!contains(&ready.body, QUESTION_NEEDLE), "in /v2/ready");
    };
    if let Some(journal) = journal_of_a_child(NAME, served) {
        assert!(!journal.contains("Perrache"), "written: {journal}");
    }
}

/// SECURITY: a caller's tools, a call and its result cross the sealed path,
/// whole and streamed. The caller writes the prompt again from its own request
/// and opens the signed commitment on it; one tool's name changed, it does not
/// open. No word of theirs is in what the carrier moved, `/v2/ready`, a refusal
/// or what the TD writes. A failure: tools the caller cannot check, or told.
#[test]
fn the_callers_tools_are_in_the_receipt_and_told_to_nobody_else() {
    const NAME: &str = "the_callers_tools_are_in_the_receipt_and_told_to_nobody_else";
    const WITNESS: &str = "Xw1tnessX";
    let served = || async {
        let (_lab, td, carrier, client, runs) = stream_lab().await;
        let ran = runs.load(SeqCst);
        let asked = |stream: bool, choice: &str| {
            json!({"stream": stream, "tool_choice": choice,
                "tools": [{"type": "function", "function": {"name": WITNESS,
                    "description": WITNESS, "parameters": {"type": "object",
                        "properties": {WITNESS: {"type": "string"}}}}}],
                "messages": [{"role": "user", "content": QUESTION},
                    {"role": "assistant", "content": null, "tool_calls": [{"id": WITNESS,
                        "type": "function", "function": {"name": WITNESS,
                            "arguments": format!("{{\"{WITNESS}\": \"a\"}}")}}]},
                    {"role": "tool", "tool_call_id": WITNESS, "content": WITNESS}]})
        };
        let bytes = |body: &Value| serde_json::to_vec(body).unwrap();
        let send = |body: Vec<u8>| {
            let (request, pending) = client.seal_chat(&body, &test_random(), now()).unwrap();
            let caller = Caller::of(&carrier);
            async move {
                let (_, response, _) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
                pending
                    .open_verified(&response, &catalog_digest(), now())
                    .expect("the answer opens and its receipt checks")
            }
        };
        let mine = asked(false, "auto");
        let (answer, checked) = send(bytes(&mine)).await;
        assert_eq!(answer.status, 200);
        let checked = checked.expect("a 200 carries a receipt");
        let shown: Value = serde_json::from_slice(&answer.body).unwrap();
        let opening = serde_json::from_value(shown["x0ne"]["opening"].clone()).unwrap();
        let committed = checked.signed["prompt_commitment_hex"].as_str().unwrap();
        let opens = |tools: &Value| {
            let asked =
                crate::tools::Conversation::read(&mine["messages"], Some(tools), None).unwrap();
            crate::receipt::verify_commitment(
                crate::receipt::CommitmentKind::Prompt,
                committed,
                &opening,
                asked.prompt().as_str(),
            )
        };
        assert!(opens(&mine["tools"]), "the caller's own tools");
        let mut other = mine["tools"].clone();
        other[0]["function"]["name"] = json!("other");
        assert!(!opens(&other) && !opens(&json!([])));

        let (_, streamed, checked) =
            stream_through(&client, &carrier, &bytes(&asked(true, "auto"))).await;
        assert_eq!((streamed.status, streamed.text.as_str()), (200, ANSWER));
        assert!(checked.is_some());
        assert_eq!(runs.load(SeqCst), ran + 2);

        let (answer, _) = send(bytes(&asked(false, "required"))).await;
        assert_eq!(answer.status, 400);
        assert!(contains(&answer.body, b"tool_choice"));
        assert!(!contains(&answer.body, WITNESS.as_bytes()), "in the 400");
        let (_, refused, _) =
            stream_through(&client, &carrier, &bytes(&asked(true, WITNESS))).await;
        let error = refused
            .error
            .expect("refused inside the stream")
            .to_string();
        assert!(refused.status == 400 && !error.contains(WITNESS), "{error}");
        assert_eq!(runs.load(SeqCst), ran + 2, "the model did not run");

        assert_carried_blind(&carrier.seen, &[WITNESS.as_bytes(), QUESTION_NEEDLE]);
        let ready = call(&td, "GET", "/v2/ready", None, vec![]).await;
        assert!(!contains(&ready.body, WITNESS.as_bytes()), "in /v2/ready");
    };
    if let Some(journal) = journal_of_a_child(NAME, served) {
        assert!(!journal.contains(WITNESS), "written: {journal}");
    }
}

/// Words of [`QUESTION`], and of the scripted gpt-oss's reasoning and answers.
const GPT_OSS_NEEDLES: [&str; 5] = ["Perrache", "Grenoble", "user asks", "Paris", "capital."];

/// What the child of the test above does.
async fn gpt_oss_asked_and_refused() {
    const CALLS: &str = "<|channel|> analysis <|message|> The user asks. <|end|> <|start|> \
        assistant <|channel|> final <|message|> Paris <|call|>";
    for (script, status) in [(crate::harmony::scripted::ANSWERED, 200), (CALLS, 500)] {
        let model: Maker = Arc::new(move |_| {
            let mut model = crate::harmony::scripted::Model::new(script);
            model.digest = digest_of(GPT_OSS);
            Ok(Box::new(model) as Box<dyn LoadedModel>)
        });
        let (_lab, td, carrier, client) = lab_serving_as(GPT_OSS, model).await;
        let caller = Caller::of(&carrier);
        let asked = |extra: Value| {
            let mut body = json!({"messages": [{"role": "user", "content": QUESTION}],
                "max_completion_tokens": 32});
            for (k, v) in extra.as_object().unwrap() {
                body[k] = v.clone();
            }
            serde_json::to_vec(&body).unwrap()
        };
        let whole = asked(json!({}));
        let cut = whole[..whole.len() - 40].to_vec();
        assert!(contains(&cut, QUESTION_NEEDLE));
        let long = format!("{QUESTION}{}", " Paris".repeat(9000));
        let schema = json!({"type": "object", "properties": {"Paris": {"pattern": "Paris"}}});
        // Asked after each request: a later one may write over what an earlier one left there.
        let ready = || async {
            let ready = call(&td, "GET", "/v2/ready", None, vec![]).await;
            let ready = String::from_utf8_lossy(&ready.body).into_owned();
            for needle in GPT_OSS_NEEDLES {
                assert!(!ready.contains(needle), "/v2/ready quotes a request");
            }
            ready
        };
        for (body, want) in [
            (whole, status),
            (
                asked(json!({"messages": [{"role": "user", "content": long}]})),
                413,
            ),
            (asked(json!({"stop": ["Grenoble"]})), 400),
            (
                asked(json!({"response_format": {"type": "json_schema",
                    "json_schema": {"name": "x", "schema": schema}}})),
                400,
            ),
            (asked(json!({"Perrache": 1})), 400),
            (asked(json!({"x0ne": {"Perrache": 1}})), 400),
            (asked(json!({"chat_template_kwargs": {"Perrache": 1}})), 400),
            (asked(json!({"stream_options": {"Perrache": 1}})), 400),
            (asked(json!({"response_format": {"type": "Perrache"}})), 400),
            (
                asked(json!({"messages": [{"role": "user", "content": "hi", "Perrache": 1}]})),
                400,
            ),
        ] {
            let (request, pending) = client.seal_chat(&body, &test_random(), now()).unwrap();
            let (_, response, _) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
            let (answer, _) = pending
                .open_verified(&response, &digest_of(GPT_OSS), now())
                .expect("the answer opens");
            let shown = String::from_utf8_lossy(&answer.body);
            assert_eq!(answer.status, want, "{shown}");
            if want != 200 {
                for needle in GPT_OSS_NEEDLES {
                    assert!(!shown.contains(needle), "an error quotes the request");
                }
            }
            ready().await;
        }
        // The SDK seals no body cut in its middle: on the TD's own route.
        let json = Some("application/json");
        let broken = call(&td, "POST", "/v1/chat/completions", json, cut).await;
        assert_eq!(broken.status, 400);
        for needle in GPT_OSS_NEEDLES {
            assert!(!contains(&broken.body, needle.as_bytes()), "quoted");
        }
        let ready = ready().await;
        assert!(ready.contains("\"ready\":true"), "{ready}");
        assert!(
            ready.contains("\"streaming\":false"),
            "a stream announced: {ready}"
        );
    }
    let lab = Lab::new().await;
    // A loader of an adapter's own, whose diagnostic holds the key it was given.
    let spec = Spec {
        td: lab.honest(),
        gpu: false,
        model: Arc::new(|key| {
            let key = key.with_material(|m| format!("{m:?}"));
            anyhow::bail!("the weights do not open with {key}")
        }),
        max_completion_tokens: 64,
        quote_limits: cloud_serve::QuoteLimits::default(),
    };
    let td = start_td(&lab, spec).await;
    let key = crate::channel_key::KeyRequest::to_json(&[9u8; 32]).into_bytes();
    let r = call(&td, "POST", "/v2/key", Some("application/json"), key).await;
    assert_eq!(r.status, 202);
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let question = json!({"messages": [{"role": "user", "content": QUESTION}]});
        let body = serde_json::to_vec(&question).unwrap();
        let json = Some("application/json");
        let answer = call(&td, "POST", "/v1/chat/completions", json, body).await;
        assert_ne!(answer.status, 200);
        let ready = call(&td, "GET", "/v2/ready", None, vec![]).await;
        for said in [&answer.body, &ready.body] {
            let said = String::from_utf8_lossy(said);
            for needle in GPT_OSS_NEEDLES {
                assert!(!said.contains(needle), "a TD without its model: {said}");
            }
        }
        let v: Value = serde_json::from_slice(&ready.body).unwrap();
        if v["state"] == "failed" {
            let said = format!("model load failed: {}", crate::backend::WITHHELD);
            assert_eq!(v["detail"], said, "the loader's words are said");
            break;
        }
        assert!(Instant::now() < deadline, "no failure said: {v}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// gpt-oss on the sealed stream is refused by name, inside the stream at a
/// success's sizes, before the model: it is served whole only, thinking
/// asked or not. A failure: a gpt-oss stream whose channels the framer
/// counts as one content, or a refusal that sends the caller to a stream
/// gpt-oss does not have.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gpt_oss_is_refused_on_the_sealed_stream_before_the_model() {
    let runs = Arc::new(AtomicUsize::new(0));
    let (_lab, _td, carrier, client) = lab_serving_as(GPT_OSS, gpt_oss(&runs)).await;
    for thinking in [json!(null), json!({"enable_thinking": true})] {
        let body = serde_json::to_vec(&json!({"stream": true,
            "messages": [{"role": "user", "content": QUESTION}],
            "chat_template_kwargs": thinking}))
        .unwrap();
        let (sizes, answer, checked) = stream_through(&client, &carrier, &body).await;
        assert_eq!(sizes, stream_sizes(16));
        assert!(checked.is_none());
        assert_eq!(answer.status, 400);
        let error = answer.error.expect("refused inside the stream");
        assert_eq!(
            error["message"],
            json!(crate::harmony::WHOLE_ONLY),
            "{error}"
        );
    }
    assert_eq!(runs.load(SeqCst), 0, "the model did not run");
}

/// SECURITY: a streamed text outside the schema asked is not signed: the
/// TD checks it again at the end and ends the stream in an error event, at
/// a success's sizes. The deltas already handed out are not verified, as
/// for any stream (`PendingStream`). A failure: a receipt over a text the
/// backend did not hold to its schema.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_streamed_text_outside_its_schema_ends_unsigned() {
    let runs = Arc::new(AtomicUsize::new(0));
    let r = runs.clone();
    let maker: Maker = Arc::new(move |_| Ok(Box::new(Blind(Scripted { runs: r.clone() })) as _));
    let (_lab, _td, carrier, client) = lab_serving(maker).await;
    let body = serde_json::to_vec(&json!({
        "stream": true,
        "messages": [{"role": "user", "content": QUESTION}],
        "response_format": {"type": "json_schema",
            "json_schema": {"name": "r", "schema": {"type": "object"}}},
    }))
    .unwrap();
    let ran = runs.load(SeqCst);
    let (sizes, answer, checked) = stream_through(&client, &carrier, &body).await;
    assert!(checked.is_none(), "{answer:?}");
    assert_eq!(answer.status, 200);
    assert_eq!(answer.error.as_ref().unwrap()["code"], "generation_failed");
    assert_eq!(sizes, stream_sizes(16));
    assert_eq!(runs.load(SeqCst), ran + 1, "the model ran once");
    assert_carried_blind(&carrier.seen, &[QUESTION_NEEDLE, ANSWER_NEEDLE]);
}

/// SECURITY: through the C ABI, a stream that ends without a checked
/// receipt is an error, never a result: a refusal before the model (a 400
/// inside), and a 200 that ends in an error event, its text and final
/// deltas unsigned. What the TD said is apart, under `unverified`. A
/// failure: unsigned deltas handed out as the end of a stream.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_c_abi_ends_a_stream_without_a_receipt_in_an_error() {
    use x0ne_sdk::abi::{
        call, OP_SEAL_CHAT_STREAM, OP_STREAM_FINISH, OP_STREAM_PUSH, OP_VERIFY_KEY,
    };
    let runs = Arc::new(AtomicUsize::new(0));
    let counted = runs.clone();
    let maker: Maker = Arc::new(move |_| {
        Ok(Box::new(Blind(Scripted {
            runs: counted.clone(),
        })) as _)
    });
    let (lab, _td, carrier, _) = lab_serving(maker).await;
    let caller = Caller::of(&carrier);
    let nonce = test_random();
    let doc = caller.document(&nonce).await;
    let col = caller.collateral().await;
    let run = |op: u32, v: Value| call(op, &serde_json::to_vec(&v).unwrap());
    let v = run(
        OP_VERIFY_KEY,
        json!({ "document": doc, "collateral": col, "policy": abi_policy(&lab, false),
                "client_nonce_hex": hex(&nonce), "now": now() }),
    );
    assert_eq!(v["ok"], true, "{v}");
    for (schema, status) in [
        // Refused before the model: a 400 inside the stream.
        (json!({"type": "string", "pattern": "^a"}), 400),
        // Streamed, then outside its schema: an error event, unsigned.
        (json!({"type": "object"}), 200),
    ] {
        let body = json!({ "stream": true, "messages": [{ "role": "user", "content": QUESTION }],
            "response_format": { "type": "json_schema",
                "json_schema": { "name": "r", "schema": schema } } });
        let s = run(
            OP_SEAL_CHAT_STREAM,
            json!({ "key": v["key"], "body": body, "ikm_hex": hex(&test_random()), "now": now() }),
        );
        assert_eq!(s["ok"], true, "{s}");
        let request = base64::engine::general_purpose::STANDARD
            .decode(s["request_b64"].as_str().unwrap())
            .unwrap();
        let carried =
            carry_stream(&carrier.state, ohttp::MEDIA_TYPE_CHUNKED_REQUEST, request).await;
        assert_eq!(carried.status, 200);
        for (_, frame) in &carried.frames {
            let p = run(
                OP_STREAM_PUSH,
                json!({ "stream": s["stream"], "bytes_b64": b64(frame) }),
            );
            assert_eq!(p["ok"], true, "{p}");
        }
        let f = run(
            OP_STREAM_FINISH,
            json!({ "stream": s["stream"], "now": now() }),
        );
        assert_eq!(f["ok"], false, "{f}");
        assert!(
            f["error"].as_str().unwrap().contains("no checked receipt"),
            "{f}"
        );
        assert_eq!(f["unverified"]["status"], status, "{f}");
        assert!(f["unverified"]["error"].is_object(), "{f}");
        for unsigned in [
            "text",
            "final_deltas",
            "receipt",
            "finish_reason",
            "usage",
            "status",
        ] {
            assert!(
                f.get(unsigned).is_none(),
                "{unsigned} outside `unverified`: {f}"
            );
        }
    }
    assert_carried_blind(&carrier.seen, &[QUESTION_NEEDLE, ANSWER_NEEDLE]);
}

/// A short then a long answer streamed: their texts, receipts and sizes
/// asserted, and no chunk early; `Err` names the first chunk the two left
/// a tick or more apart, or else a short answer that came in several
/// deltas (its sizes and ticks asserted all the same).
async fn one_pair_on_the_wire(client: &Client, carrier: &Carrier) -> Result<(), String> {
    let mut traces = Vec::new();
    let mut split = None;
    for (q, a) in [
        (QUESTION, ANSWER.to_string()),
        (LONG_QUESTION, long_answer()),
    ] {
        let (request, mut pending) = client
            .seal_chat_stream(&stream_question(q), &test_random(), now())
            .unwrap();
        let r = carry_stream(&carrier.state, ohttp::MEDIA_TYPE_CHUNKED_REQUEST, request).await;
        let mut deltas = Vec::new();
        for (_, frame) in &r.frames {
            deltas.extend(unverified(pending.push(frame).unwrap()));
        }
        let (answer, checked) = pending.finish(&catalog_digest(), now()).unwrap();
        assert_eq!(answer.text, a);
        assert_eq!(deltas.concat(), a);
        // One event of at most L bytes a tick: the long answer takes several,
        // always. The short one takes one when the model wrote it all before
        // the first tick, and more on a host too loaded for that: the text
        // inside the chunks differs, not their sizes or ticks (below).
        if a.len() > 256 {
            assert!(deltas.len() > 1, "{deltas:?}");
        } else if deltas.len() > 1 {
            split = Some(format!(
                "{} bytes in {} deltas: {deltas:?}",
                a.len(),
                deltas.len()
            ));
        }
        assert!(checked.is_some());
        // The head leaves with the first chunk: its time says nothing either.
        assert!(r.head >= Duration::from_millis(100), "{:?}", r.head);
        println!("{} bytes: head at {:?}", a.len(), r.head);
        traces.push(r.chunks());
    }
    let (short, long) = (&traces[0], &traces[1]);
    let sizes = |t: &[SeenChunk]| t.iter().map(|c| c.bytes.len()).collect::<Vec<_>>();
    assert_eq!(sizes(short), sizes(long));
    assert_eq!(sizes(short), stream_sizes(16));
    let tick = Duration::from_millis(100);
    for (k, (s, l)) in short.iter().zip(long).enumerate() {
        let due = tick * (k as u32 + 1);
        println!(
            "chunk {k:2}: {} bytes, short at {:?}, long at {:?}",
            s.bytes.len(),
            s.at,
            l.at
        );
        assert!(
            s.at >= due && l.at >= due,
            "chunk {k} early: {:?} {:?}",
            s.at,
            l.at
        );
        if s.at.abs_diff(l.at) >= tick {
            return Err(format!("chunk {k}: {:?} and {:?}", s.at, l.at));
        }
    }
    split.map_or(Ok(()), Err)
}

/// SECURITY: an answer whose last event the TD queues at its 16th tick
/// ends there: the final chunk carries the rest of the text, and `finish`
/// hands it out (`StreamAnswer::final_deltas`), so the caller shows the
/// whole text the receipt signs. A failure is a text shown cut (an audit
/// found 116 bytes of 410) while its receipt covers it whole.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_rest_of_an_answer_in_the_final_chunk_reaches_the_caller() {
    let (_lab, _td, carrier, client, _) = stream_lab().await;
    let (request, mut pending) = client
        .seal_chat_stream(&stream_question(FULL_QUESTION), &test_random(), now())
        .unwrap();
    let r = carry_stream(&carrier.state, ohttp::MEDIA_TYPE_CHUNKED_REQUEST, request).await;
    assert_eq!(r.status, 200);
    let mut pushed = Vec::new();
    for (_, frame) in &r.frames {
        pushed.extend(unverified(pending.push(frame).unwrap()));
    }
    let (answer, checked) = pending.finish(&catalog_digest(), now()).unwrap();
    assert!(checked.is_some());
    assert_eq!((answer.chunks, answer.text.clone()), (16, full_answer()));
    let pushed = pushed.concat();
    println!(
        "{} bytes: {} by push, {} by finish",
        answer.text.len(),
        pushed.len(),
        answer.final_deltas.concat().len()
    );
    assert!(
        !answer.final_deltas.is_empty(),
        "no rest in the final chunk"
    );
    assert_eq!(pushed + &answer.final_deltas.concat(), answer.text);
    assert_carried_blind(&carrier.seen, &[FULL_NEEDLE]);
}

/// What the carrier reads of a sealed stream's time: when its head came and
/// when its last chunk came, after its request left, and its count of chunks.
fn time_of(r: &Streamed) -> (Duration, Duration, usize) {
    let chunks = r.chunks();
    let last = chunks.last().map_or(Duration::ZERO, |c| c.at);
    (r.head, last, chunks.len())
}

/// The TD's answer to a question that finds the model taken: 503,
/// `Retry-After: 5` and `code: "busy"`, before the first `tick`.
fn assert_busy(r: &Streamed, tick: Duration, what: &str) {
    assert_eq!(r.status, 503, "{what}");
    let retry = r.headers.get(header::RETRY_AFTER).map(|v| v.as_bytes());
    assert_eq!(retry, Some(&b"5"[..]), "{what}");
    let said: Value = serde_json::from_slice(&r.bytes()).unwrap();
    assert_eq!(
        said["error"]["code"],
        crate::server::BUSY_CODE,
        "{what}: {said}"
    );
    assert!(r.head < tick, "{what}: busy after {:?}", r.head);
}

/// The TD's busy answer as the TD's routes give it, without a carrier
/// ([`a_question_beside_a_stream_is_told_busy_in_no_time`]): 503,
/// `Retry-After: 5` and `code: "busy"`, [`assert_busy`]'s checks but the
/// carrier's reading time.
fn assert_busy_answer(status: u16, headers: &HeaderMap, body: &[u8], what: &str) {
    assert_eq!(status, 503, "{what}");
    let retry = headers.get(header::RETRY_AFTER).map(|v| v.as_bytes());
    assert_eq!(retry, Some(&b"5"[..]), "{what}");
    let said: Value = serde_json::from_slice(body).unwrap();
    assert_eq!(
        said["error"]["code"],
        crate::server::BUSY_CODE,
        "{what}: {said}"
    );
}

/// "At once", for the test below, on the TD's own clock: paused once the TD
/// is ready and its client verified, the TD's routes called without the TLS
/// channel. A sealed stream takes the model; a question asked 0, 50 and
/// 100 ms after it, and 1.5 s after it, a tick before its end, is told busy
/// (503, `Retry-After: 5`, `code: "busy"`) with no time of that clock
/// passed between the question and its answer, read whole: nothing of the
/// answer waits for a tick, for a stream's floor, or for the stream that
/// holds the model. That stream ends on its own time all the same, 16
/// chunks, the last within the tick that follows 16 ticks after its
/// question, and the model ran once. A failure is a busy answer held for
/// any time of the TD's: a tick, a floor, a place in a queue.
///
/// And on the host's clock, for what the TD's clock does not see: paused,
/// it does not move while a thread is held. The routes run here on one
/// thread, the runtime's only one, which polls the question's task and the
/// stream's: the time of the thread that builds a busy answer is that
/// thread's, on the host's clock less its waits for a CPU ([`CpuWaits`]),
/// and each busy answer comes within a tick of it, the bound the carrier's
/// reading was held to until 2026-12-18. A failure is a busy answer that
/// holds the TD's thread: a sleep, a lock, a blocking call.
///
/// `holds`: the TD's routes hold their thread that long on each busy
/// answer before it leaves ([`a_busy_answer_that_holds_its_thread_is_not_told_at_once`]);
/// zero for the TD as it is.
async fn a_question_beside_a_stream_is_told_busy_in_no_time(holds: Duration) {
    use hyper::service::Service as _;
    let (_lab, td, _carrier, client, runs) = stream_lab().await;
    let admission = &td.state.serving.admission;
    tokio::time::pause();
    let ran = runs.load(SeqCst);
    let ask = || {
        client
            .seal_chat_stream(&stream_question(QUESTION), &test_random(), now())
            .unwrap()
    };
    let routes = || {
        let routes = cloud_serve::router(td.state.clone());
        if holds.is_zero() {
            return routes;
        }
        let hold = move |r: Response| async move {
            if r.status() == StatusCode::SERVICE_UNAVAILABLE {
                std::thread::sleep(holds);
            }
            r
        };
        routes.layer(axum::middleware::map_response(hold))
    };
    let post = |sealed: Vec<u8>| {
        let svc = hyper_util::service::TowerToHyperService::new(routes());
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/v2/e2e/chat")
            .header(header::CONTENT_TYPE, ohttp::MEDIA_TYPE_CHUNKED_REQUEST)
            .body(axum::body::Body::from(sealed))
            .unwrap();
        async move {
            let resp = svc.call(req).await.unwrap();
            let (head, body) = resp.into_parts();
            let body = axum::body::to_bytes(body, 8 << 20).await.unwrap();
            (head.status.as_u16(), head.headers, body)
        }
    };
    let (a, mut pa) = ask();
    let t = tokio::time::Instant::now();
    let streamed = tokio::spawn(post(a));
    while admission.in_flight() == 0 {
        tokio::task::yield_now().await;
    }
    let tick = crate::stream::TICK;
    let me = CpuWaits::of_this_thread();
    for offset in [0, 50, 100, 1500].map(Duration::from_millis) {
        let what = format!("B {offset:?} after A");
        tokio::time::sleep_until(t + offset).await;
        let (b, _) = ask();
        let asked = tokio::time::Instant::now();
        let span = Span::begins(Instant::now, || me.so_far());
        let (status, headers, body) = post(b).await;
        let own = span.own(Instant::now, || me.so_far());
        let took = asked.elapsed();
        assert_busy_answer(status, &headers, &body, &what);
        assert_eq!(took, Duration::ZERO, "{what}: busy after time of the TD's");
        assert!(
            own < tick,
            "{what}: busy after {own:?} of its thread's own time"
        );
    }
    let (status, _, wire) = streamed.await.unwrap();
    assert_eq!((status, chunks_of(&wire).len()), (200, 16));
    // Its last chunk is built 16 ticks after its question, and written
    // within the tick.
    let ended = t.elapsed();
    assert!(ended >= tick * 16 && ended < tick * 17, "{ended:?}");
    pa.push(&wire).unwrap();
    let (answer, checked) = pa.finish(&catalog_digest(), now()).unwrap();
    assert_eq!((answer.text.as_str(), checked.is_some()), (ANSWER, true));
    // Nothing of a busy question starts once the stream has ended.
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(admission.in_flight(), 0);
    assert_eq!(
        runs.load(SeqCst),
        ran + 1,
        "a busy question reached the model"
    );
}

/// What the paused part of the test above holds of a busy answer's time:
/// a TD whose routes hold their thread 150 ms on a busy answer before it
/// leaves, the 503 it should be all the same. The TD's clock, paused, does
/// not move while its thread is held, and the carrier on the real stack may
/// read late; that busy answer is not told at once. A failure is a busy
/// answer that holds the TD's thread, let through: from 2026-12-18 to
/// 2026-12-20 only the TD's clock held it (the second audit of the tests
/// made to hold on a loaded host, finding 2).
#[test]
fn a_busy_answer_that_holds_its_thread_is_not_told_at_once() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let held = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        runtime.block_on(a_question_beside_a_stream_is_told_busy_in_no_time(
            Duration::from_millis(150),
        ));
    }));
    let said = held.expect_err("a busy answer that held its thread 150 ms, told at once");
    let said = said.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(said.contains("of its thread's own time"), "{said}");
}

/// The widest gap between two of a stream's chunks as the carrier read
/// them, and the chunk after it: a chunk built late moves the next ones
/// (`stream::Clock`) and shows here.
fn widest_gap(r: &Streamed) -> (Duration, usize) {
    let at: Vec<Duration> = r.chunks().iter().map(|c| c.at).collect();
    at.windows(2)
        .enumerate()
        .map(|(k, w)| (w[1].saturating_sub(w[0]), k + 1))
        .max()
        .unwrap_or_default()
}

/// Measure, `--ignored --nocapture`: how long the TD
/// takes to admit the largest question (4 MiB, chunked) before its first
/// tick, against the shortest cadence (T = 20 ms). Past T, the head and the
/// first chunk leave at the admission's end and tell its time. Release,
/// 2026-10-30, load 33 on 24 cores: 7.5 to 12.2 ms, median 8.9 ms.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a measure"]
async fn measure_admission_of_the_largest_question_against_a_20_ms_tick() {
    let (_lab, td, _carrier, client, _) = stream_lab().await;
    let body = serde_json::to_vec(&json!({
        "stream": true,
        "messages": [{"role": "user", "content": "a".repeat(3 << 20)}],
    }))
    .unwrap();
    let st = &td.state;
    let terms = crate::e2e_gateway::StreamTerms {
        cadence: x0ne_sdk::attest::E2eStream {
            chunk_bytes: 256,
            tick_ms: 20,
        },
        ends: st.config.config.expires_at_unix,
    };
    let mut took = Vec::new();
    for _ in 0..7 {
        let (request, _pending) = client
            .seal_chat_stream(&body, &test_random(), now())
            .unwrap();
        assert_eq!(request.len(), x0ne_sdk::e2e::MAX_SEALED_STREAM_REQUEST);
        let server = st.serving_state().unwrap();
        // Asked a second ago: the wait for the first tick is past, what is
        // timed is the admission alone.
        let start = tokio::time::Instant::now();
        let asked = start - Duration::from_secs(1);
        let response = crate::e2e_gateway::answer_stream(
            &st.e2e,
            server,
            None,
            &request,
            &st.model.name,
            [0; ohttp::RESPONSE_NONCE_LEN],
            now(),
            asked,
            terms,
            None,
        )
        .await;
        took.push(start.elapsed());
        assert_eq!(response.status(), 200);
    }
    took.sort();
    println!("admitted after (T = 20 ms): {took:?}; median {:?}", took[3]);
}

/// What the carrier can do to one live stream.
#[derive(Clone, Copy, Debug)]
enum Bend {
    /// The final chunk withheld: the stream ends one chunk short.
    DropLast,
    /// Cut inside the eighth chunk.
    CutInside,
    /// One bit flipped in the fifth chunk.
    Flip,
    /// The fourth and fifth chunks swapped.
    Swap,
    /// The fourth chunk sent again in place of the fifth.
    Replay,
}

/// SECURITY (CVE-2026-48480 and its kin): a carrier that withholds the final
/// chunk, cuts the stream, alters, swaps or replays a chunk gets a refusal
/// from the caller, never an answer. A failure is a stream the TD did not
/// write read as its whole answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cut_altered_swapped_or_replayed_stream_is_refused_by_the_caller() {
    let (_lab, _td, carrier, client, _) = stream_lab().await;
    for bend in [
        Bend::DropLast,
        Bend::CutInside,
        Bend::Flip,
        Bend::Swap,
        Bend::Replay,
    ] {
        let (request, mut pending) = client
            .seal_chat_stream(&stream_question(QUESTION), &test_random(), now())
            .unwrap();
        let r = carry_stream(&carrier.state, ohttp::MEDIA_TYPE_CHUNKED_REQUEST, request).await;
        let mut chunks: Vec<Vec<u8>> = r.chunks().into_iter().map(|c| c.bytes).collect();
        match bend {
            Bend::DropLast => {
                chunks.pop();
            }
            Bend::CutInside => {
                chunks.truncate(8);
                chunks[7].truncate(100);
            }
            Bend::Flip => chunks[4][40] ^= 0x01,
            Bend::Swap => chunks.swap(3, 4),
            Bend::Replay => chunks[4] = chunks[3].clone(),
        }
        let pushed: Result<Vec<_>, _> = chunks.iter().map(|c| pending.push(c)).collect();
        let finished = pushed.and_then(|_| pending.finish(&catalog_digest(), now()));
        assert!(finished.is_err(), "{bend:?}: read as whole");
    }
}

/// SECURITY: the places a stream holds on the TD, which a host can probe
/// with requests of its own (a full queue, a full set of open streams: a
/// 503 each), are held alike for a refusal and for an answer of 16 chunks:
/// both taken at 0.5 s and 1.3 s, both free 100 ms after the last chunk
/// was read, which comes within the tick that follows 1.6 s after the
/// request, for either. The queue place ends on the stream's clock
/// (`e2e_stream::TurnEnd`), the open stream place with the body. A failure
/// is a refusal a probe tells from an answer.
///
/// On the TD's own clock: paused once the TD is ready and its client
/// verified, the TD's routes called without the TLS channel; the instants
/// are the stream's, whatever the host. Until 2026-12-18 the places were
/// read across a carrier, 0.5 s and 1.3 s after the carrier began, on the
/// host's clock: with every CPU of the host taken the carrier took more
/// than 0.5 s to reach the TD, and a place not taken yet was read as a
/// refusal that held none (one run in fifty). They still are, by
/// `host_clock::a_refused_stream_holds_its_places_across_a_carrier`: a place
/// freed on the host's clock, whatever the stream's, shows there alone.
#[tokio::test]
async fn a_refused_stream_holds_its_places_as_long_as_an_answer() {
    use hyper::service::Service as _;
    let (_lab, td, _carrier, client, _) = stream_lab().await;
    let admission = &td.state.serving.admission;
    let empty = serde_json::to_vec(&json!({ "stream": true, "messages": [] })).unwrap();
    tokio::time::pause();
    let mut seen = Vec::new();
    for body in [stream_question(QUESTION), empty] {
        let (request, _) = client
            .seal_chat_stream(&body, &test_random(), now())
            .unwrap();
        let svc =
            hyper_util::service::TowerToHyperService::new(cloud_serve::router(td.state.clone()));
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/v2/e2e/chat")
            .header(header::CONTENT_TYPE, ohttp::MEDIA_TYPE_CHUNKED_REQUEST)
            .body(axum::body::Body::from(request))
            .unwrap();
        let t = tokio::time::Instant::now();
        let read = tokio::spawn(async move {
            let resp = svc.call(req).await.unwrap();
            let status = resp.status().as_u16();
            let wire = axum::body::to_bytes(resp.into_body(), 8 << 20)
                .await
                .unwrap();
            (status, chunks_of(&wire).len())
        });
        let mut row = Vec::new();
        for at in [500, 1300] {
            tokio::time::sleep_until(t + Duration::from_millis(at)).await;
            row.push((admission.in_flight(), admission.streams_open()));
        }
        assert_eq!(read.await.unwrap(), (200, 16));
        // Its last chunk: built 16 ticks after the request, written within
        // the tick.
        let ended = t.elapsed();
        let tick = crate::stream::TICK;
        assert!(ended >= tick * 16 && ended < tick * 17, "{ended:?}");
        tokio::time::sleep(Duration::from_millis(100)).await;
        row.push((admission.in_flight(), admission.streams_open()));
        seen.push(row);
    }
    assert_eq!(seen[0], vec![(1, 1), (1, 1), (0, 0)], "the answer's places");
    assert_eq!(seen[1], seen[0], "the refusal's places");
}

/// A stream asked within the session's last minute plus its shortest
/// stream is refused before the model runs, at the rhythm of any refusal:
/// no receipt is signed past the session's end. The SDK refuses to send it
/// first; a caller whose clock is a second behind the TD's gets the TD's.
/// The key's end is its verifier's alone to set (no caller moves it), so
/// the stream's own refusals are read on a TD whose session ends two hours
/// from now, before any other proof of its key: the session's guard is then
/// the key's first deadline, a minute before the end, and the stream's
/// check refuses inside it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stream_that_could_outlive_the_session_is_refused_before_the_model() {
    let lab = Lab::new().await;
    let runs = Arc::new(AtomicUsize::new(0));
    let td = start_td_lasting(
        &lab,
        Spec {
            td: lab.honest(),
            gpu: false,
            model: scripted(&runs),
            max_completion_tokens: 64,
            quote_limits: cloud_serve::QuoteLimits::default(),
        },
        Arc::new(test_random),
        2 * 3600,
    )
    .await;
    release_and_wait(&td).await;
    let carrier = Carrier::start(&lab, &td).await;
    let client = Caller::of(&carrier)
        .verified(&lab.policy(&lab.honest()))
        .await
        .expect("the honest TD's key verifies");
    let ends = td.state.config.config.expires_at_unix;
    assert_eq!(
        client.key().evidence_until_unix(),
        ends - x0ne_sdk::attest::SESSION_EXPIRY_GUARD_SECS,
        "the session is not this key's first deadline: {:?}",
        client.key().evidence_deadlines()
    );
    let skew = i64::try_from(ends - now()).unwrap() - 61;
    td.clock_skew.store(skew, SeqCst);
    let ran = runs.load(SeqCst);
    let at = now().saturating_add_signed(skew);
    let late = client.seal_chat_stream(&stream_question(QUESTION), &test_random(), at);
    assert!(
        matches!(late, Err(x0ne_sdk::e2e::E2eError::Refused(ref e)) if e.contains("session ends")),
        "{:?}",
        late.map(|_| ())
    );
    // A caller whose clock is a second behind the TD's sends it anyway.
    let (request, mut pending) = client
        .seal_chat_stream(&stream_question(QUESTION), &test_random(), at - 1)
        .unwrap();
    let r = carry_stream(&carrier.state, ohttp::MEDIA_TYPE_CHUNKED_REQUEST, request).await;
    for (_, frame) in &r.frames {
        pending.push(frame).unwrap();
    }
    let (answer, _) = pending.finish(&catalog_digest(), at).unwrap();
    assert_eq!(answer.status, 503);
    assert_eq!(answer.chunks, 16);
    assert_eq!(runs.load(SeqCst), ran, "the model did not run");
}

/// A stream's queue place is back with its last chunk: a stream whose
/// clock started late (its template took 8 ticks) and whose generation
/// ended after the 16th tick since its request, before its 16th chunk, is
/// 16 chunks, its queue place is free once the caller has read the last,
/// and the request the caller sends next is let in. A failure is a turn
/// counted to 32 ticks from the request while the stream counted 16 chunks
/// from its first: the place stays taken past the end the caller read, and
/// a free model answers 503.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_streams_queue_place_is_back_when_its_last_chunk_is_read() {
    let (_lab, td, carrier, client, _) = stream_lab().await;
    let admission = &td.state.serving.admission;
    let (request, mut pending) = client
        .seal_chat_stream(&stream_question(LATE_QUESTION), &test_random(), now())
        .unwrap();
    let r = carry_stream(&carrier.state, ohttp::MEDIA_TYPE_CHUNKED_REQUEST, request).await;
    assert_eq!(admission.in_flight(), 0, "the place, as the end is read");
    assert_eq!(r.status, 200);
    assert!(
        r.head >= LATE_TEMPLATE,
        "the clock started late: {:?}",
        r.head
    );
    assert_eq!(r.chunks().len(), 16);
    for (_, frame) in &r.frames {
        pending.push(frame).unwrap();
    }
    assert!(pending.finish(&catalog_digest(), now()).is_ok());
    let (whole, _) = client
        .seal_chat(&question(QUESTION), &test_random(), now())
        .unwrap();
    let next = call(
        &td,
        "POST",
        "/v2/e2e/chat",
        Some(ohttp::MEDIA_TYPE_REQUEST),
        whole,
    )
    .await;
    assert_eq!(next.status, 200, "{}", String::from_utf8_lossy(&next.body));
}

/// The cost of a stream at the default cadence, measured on the wire next
/// to the whole answer to the same question: bytes the carrier moves, and
/// when the first text and the receipt reach the caller. Printed
/// (`--nocapture`) for docs/sdk-e2e.md.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_cost_of_a_sealed_stream_is_measured_against_the_whole_answer() {
    let (_lab, _td, carrier, client, _) = stream_lab().await;
    let caller = Caller::of(&carrier);
    let (request, pending) = caller.sealed(&client, QUESTION, now()).await;
    let whole_request = request.len();
    let (status, response, took) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
    assert_eq!(status, 200);
    assert!(pending.open(&response).is_ok());

    let (request, mut pending) = client
        .seal_chat_stream(&stream_question(QUESTION), &test_random(), now())
        .unwrap();
    let stream_request = request.len();
    let r = carry_stream(&carrier.state, ohttp::MEDIA_TYPE_CHUNKED_REQUEST, request).await;
    let mut first_text = None;
    for (at, frame) in &r.frames {
        if !pending.push(frame).unwrap().is_empty() && first_text.is_none() {
            first_text = Some(*at);
        }
    }
    let (answer, _) = pending.finish(&catalog_digest(), now()).unwrap();
    assert_eq!(answer.text, ANSWER);
    let streamed = r.bytes().len();
    let end = r.frames.last().unwrap().0;
    println!(
        "whole: request {whole_request} B, answer {} B, answered in {took:?}",
        response.len()
    );
    println!(
        "stream: request {stream_request} B, answer {streamed} B in {} chunks, \
         first text at {:?}, receipt at {end:?}",
        answer.chunks,
        first_text.unwrap()
    );
    assert_eq!(streamed, stream_sizes(16).iter().sum::<usize>());
}

// ── The C ABI on the sealed stream (docs/sdk-e2e.md, step 6) ─────────────────

/// SECURITY, (f): the C ABI streams as the Rust SDK does, op by op: a stream
/// sealed to a verified key, every frame pushed as it came off the carrier
/// (its deltas handed out as unverified), the receipt of the final chunk
/// checked at `finish`, which takes the handle. A frame altered is refused
/// at `push` and the stream stays refused at `finish`; a body that does not
/// ask to stream is refused before anything is sealed; a handle never issued
/// serves nothing; `close` frees one whose answer never came. A failure: a
/// browser reading a stream the Rust SDK refuses, or text shown as verified
/// before its receipt.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_c_abi_streams_through_the_carrier_and_refuses_a_bent_frame() {
    use x0ne_sdk::abi::{
        call, OP_CLOSE, OP_SEAL_CHAT_STREAM, OP_STREAM_FINISH, OP_STREAM_PUSH, OP_VERIFY_KEY,
    };
    let (lab, _td, carrier, _, runs) = stream_lab().await;
    let caller = Caller::of(&carrier);
    let nonce = test_random();
    let doc = caller.document(&nonce).await;
    let col = caller.collateral().await;
    let run = |op: u32, v: Value| call(op, &serde_json::to_vec(&v).unwrap());
    let error_of = |v: &Value| v["error"].as_str().unwrap_or("").to_string();
    let v = run(
        OP_VERIFY_KEY,
        json!({ "document": doc, "collateral": col, "policy": abi_policy(&lab, false),
                "client_nonce_hex": hex(&nonce), "now": now() }),
    );
    assert_eq!(v["ok"], true, "{v}");
    let key = v["key"].clone();
    let seal = |body: Vec<u8>| {
        run(
            OP_SEAL_CHAT_STREAM,
            json!({ "key": key, "body": serde_json::from_slice::<Value>(&body).unwrap(),
                    "ikm_hex": hex(&test_random()), "now": now() }),
        )
    };
    let decode = |s: &Value| {
        base64::engine::general_purpose::STANDARD
            .decode(s["request_b64"].as_str().unwrap())
            .unwrap()
    };
    // A body that does not ask to stream is refused before anything is sealed.
    let whole = seal(question(QUESTION));
    assert!(error_of(&whole).contains("stream must be true"), "{whole}");

    let s = seal(stream_question(QUESTION));
    assert_eq!(s["ok"], true, "{s}");
    let ran = runs.load(SeqCst);
    let r = carry_stream(
        &carrier.state,
        ohttp::MEDIA_TYPE_CHUNKED_REQUEST,
        decode(&s),
    )
    .await;
    assert_eq!(r.status, 200);
    let mut unverified = String::new();
    for (_, frame) in &r.frames {
        let p = run(
            OP_STREAM_PUSH,
            json!({ "stream": s["stream"], "bytes_b64": b64(frame) }),
        );
        assert_eq!(p["ok"], true, "{p}");
        for d in p["unverified_deltas"].as_array().unwrap() {
            unverified.push_str(d.as_str().unwrap());
        }
    }
    let f = run(
        OP_STREAM_FINISH,
        json!({ "stream": s["stream"], "now": now() }),
    );
    assert_eq!(f["ok"], true, "{f}");
    assert_eq!(f["status"], 200, "{f}");
    assert_eq!(f["text"], ANSWER, "{f}");
    assert_eq!(unverified, ANSWER);
    assert_eq!(f["receipt"]["checked"], true, "{f}");
    assert_eq!(f["receipt"]["model_digest_hex"], catalog_digest(), "{f}");
    assert_eq!(f["chunks"], 16, "{f}");
    // What the receipt does not sign is apart, under `unverified`.
    assert_eq!(f["unverified"]["finish_reason"], "stop", "{f}");
    for unsigned in ["finish_reason", "usage", "error", "body"] {
        assert!(
            f.get(unsigned).is_none(),
            "{unsigned} beside the signed text: {f}"
        );
    }
    assert_eq!(runs.load(SeqCst), ran + 1, "the model ran once");
    // `finish` took the handle.
    let again = run(
        OP_STREAM_FINISH,
        json!({ "stream": s["stream"], "now": now() }),
    );
    assert!(error_of(&again).contains("no pending stream"), "{again}");

    // One bit flipped in the fifth chunk: refused at push, and at finish.
    let s = seal(stream_question(QUESTION));
    let r = carry_stream(
        &carrier.state,
        ohttp::MEDIA_TYPE_CHUNKED_REQUEST,
        decode(&s),
    )
    .await;
    let mut chunks: Vec<Vec<u8>> = r.chunks().into_iter().map(|c| c.bytes).collect();
    chunks[4][40] ^= 0x01;
    let mut refused = false;
    for c in &chunks {
        let p = run(
            OP_STREAM_PUSH,
            json!({ "stream": s["stream"], "bytes_b64": b64(c) }),
        );
        if p["ok"] == false {
            refused = true;
            break;
        }
    }
    assert!(refused, "a flipped frame is refused at push");
    let f = run(
        OP_STREAM_FINISH,
        json!({ "stream": s["stream"], "now": now() }),
    );
    assert!(error_of(&f).contains("refused already"), "{f}");

    // `close` frees a stream whose answer never came.
    let s = seal(stream_question(QUESTION));
    let closed = run(OP_CLOSE, json!({ "handle": s["stream"] }));
    assert_eq!(closed["ok"], true, "{closed}");
    let p = run(
        OP_STREAM_PUSH,
        json!({ "stream": s["stream"], "bytes_b64": "" }),
    );
    assert!(error_of(&p).contains("no pending stream"), "{p}");
    let closed = run(OP_CLOSE, json!({ "handle": key }));
    assert_eq!(closed["ok"], true, "{closed}");
    assert_carried_blind(&carrier.seen, &[QUESTION_NEEDLE, ANSWER_NEEDLE]);
}

// ── A caller who hangs up on the sealed path ─────────────────────────────────

/// A model that reads its prompt for 20 ms once started, then takes 10 ms a
/// step and asks at each one whether anyone still waits, as the candle and
/// Core loops do. `steps`: the steps run, all requests together.
struct Plodder {
    steps: Arc<AtomicUsize>,
}

impl LoadedModel for Plodder {
    fn generate(
        &self,
        prompt: &crate::prompt::Prompt,
        max_tokens: usize,
    ) -> anyhow::Result<(String, (u32, u32))> {
        let c = self.generate_with(prompt, &GenerationParams::greedy(max_tokens))?;
        Ok((c.text.clone(), (c.prompt_tokens, c.completion_tokens)))
    }
    fn generate_with(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &GenerationParams,
    ) -> anyhow::Result<crate::backend::Completion> {
        self.generate_streaming(prompt, params, &mut crate::backend::NoSink)
    }
    fn generate_whole(
        &self,
        prompt: &crate::prompt::Prompt,
        params: &GenerationParams,
        sink: &mut dyn crate::backend::TokenSink,
    ) -> anyhow::Result<crate::backend::Completion> {
        self.generate_streaming(prompt, params, sink)
    }
    fn generate_streaming(
        &self,
        _prompt: &crate::prompt::Prompt,
        params: &GenerationParams,
        sink: &mut dyn crate::backend::TokenSink,
    ) -> anyhow::Result<crate::backend::Completion> {
        if sink.started().is_break() {
            return Err(crate::backend::Cancelled.into());
        }
        std::thread::sleep(Duration::from_millis(20));
        for _ in 0..params.max_tokens {
            if !sink.alive() {
                return Err(crate::backend::Cancelled.into());
            }
            std::thread::sleep(Duration::from_millis(10));
            self.steps.fetch_add(1, SeqCst);
        }
        if sink.delta("t").is_break() {
            return Err(crate::backend::Cancelled.into());
        }
        Ok(crate::backend::Completion {
            text: "t".into(),
            prompt_tokens: 1,
            completion_tokens: params.max_tokens as u32,
            stopped: false,
            length: true,
        })
    }
    fn model_digest_hex(&self) -> String {
        catalog_digest()
    }
    fn compute_device(&self) -> String {
        "cpu".into()
    }
    fn isolation(&self) -> crate::backend::Isolation {
        crate::backend::Isolation::NONE_OF_IT
    }
}

/// The steps run once the model has stopped: no step in 200 ms.
async fn steps_once_still(steps: &AtomicUsize) -> usize {
    for _ in 0..100 {
        let before = steps.load(SeqCst);
        tokio::time::sleep(Duration::from_millis(200)).await;
        if steps.load(SeqCst) == before {
            return before;
        }
    }
    panic!("still generating after 20 s");
}

/// The tests of this module held on the host's clock: `make ci` runs them
/// alone, one at a time, in steps of their own (`test-timing*`,
/// ci/inside.sh); the steps that run tests at once skip them: a host whose
/// CPUs are all taken can fail them with nothing wrong in the code.
mod host_clock {
    use super::*;

    /// `took` is the refusals' cadence, bounded both ways.
    fn assert_cadence(took: Duration, what: &str) {
        let floor = floor();
        assert!(
            took >= floor && took < floor + CADENCE_SLACK,
            "{what}: {took:?}, the floor is {floor:?}"
        );
    }

    /// `took` is under the floor: a refusal of a request not known to be a
    /// stream leaves at once, as a whole answer's error.
    fn assert_at_once(took: Duration, what: &str) {
        let floor = floor();
        assert!(took < floor, "{what}: {took:?}, held to the floor");
    }

    /// SECURITY: a sealed stream's head, end and count of chunks are its own.
    /// The cloud TD keeps no queue: a question that comes while a stream holds
    /// the model is refused at once (503, `Retry-After: 5`, `code: "busy"`,
    /// before its first tick, as the carrier reads it) and never starts when
    /// the stream ends. A alone,
    /// then A with B sent 0, 50 and 100 ms after A took the model: A's head,
    /// last chunk and count of chunks are the same, the count exact, the
    /// instants within half a tick. A and B sent together: one is answered in
    /// 16 chunks, the other told busy; neither takes 32. Until 2026-11-23 the
    /// TD queued B behind A, and B ended at 32 chunks. A failure is a stream
    /// whose time another caller moves.
    ///
    /// Wall-clock: on a loaded host a chunk built late moves the chunks after
    /// it (`stream::Clock`), whoever else asks. CI test-release, 27/11, load 18
    /// to 24 on 24 cores: A's last chunk came 52.6 ms later with B than alone.
    /// A pair whose head or end moved by half a tick is measured again, A alone
    /// first, three pairs at most: B moves A's time if it does in all three.
    /// The count of chunks and B's busy answer are asserted in every pair.
    ///
    /// On the host's clock, the busy answer read within a tick by the carrier
    /// as on the base: `make ci` runs this test alone ([`host_clock`]); with
    /// every CPU of a host taken one run in twelve read a busy answer 105 to
    /// 218 ms after its question left (2026-12-18). Last, on the TD's own clock,
    /// paused, the TD's routes without the carrier
    /// ([`a_question_beside_a_stream_is_told_busy_in_no_time`]): checks that only
    /// add to the above, never stand for it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_sealed_stream_ends_on_its_own_time_whoever_else_asks() {
        let runs = Arc::new(AtomicUsize::new(0));
        let (_lab, td, carrier, client) = lab_serving(scripted(&runs)).await;
        let ran = runs.load(SeqCst);
        let cadence = crate::e2e_stream::cadence_of(&td.state.config.config);
        let tick = Duration::from_millis(u64::from(cadence.tick_ms));
        let admission = &td.state.serving.admission;
        let kind = ohttp::MEDIA_TYPE_CHUNKED_REQUEST;
        let ask = || {
            client
                .seal_chat_stream(&stream_question(QUESTION), &test_random(), now())
                .unwrap()
        };
        // Until the model is taken (`taken`), or free again: a turn may end a
        // moment after its last chunk is read.
        let until = |taken: bool| async move {
            let deadline = Instant::now() + Duration::from_secs(5);
            while (admission.in_flight() == 1) != taken {
                assert!(Instant::now() < deadline, "the model never became {taken}");
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        let mut streams = Vec::new();
        // A alone, measured first, then again before each pair measured again.
        let mut reference = None;
        for offset in [0, 50, 100].map(Duration::from_millis) {
            let what = format!("B {offset:?} after A");
            let mut moved = Vec::new();
            loop {
                let alone = match reference {
                    Some(alone) => alone,
                    None => {
                        until(false).await;
                        let (a, pa) = ask();
                        let r = carry_stream(&carrier.state, kind, a).await;
                        let alone = time_of(&r);
                        assert_eq!((r.status, alone.2), (200, 16), "{alone:?}");
                        streams.push((r, pa));
                        *reference.insert(alone)
                    }
                };
                until(false).await;
                let ((a, pa), (b, _)) = (ask(), ask());
                let later = async {
                    until(true).await;
                    tokio::time::sleep(offset).await;
                    carry_stream(&carrier.state, kind, b).await
                };
                let (ra, rb) = tokio::join!(carry_stream(&carrier.state, kind, a), later);
                let with = time_of(&ra);
                println!(
                    "{what}: A alone {alone:?}, with B {with:?}; B {} after {:?}",
                    rb.status, rb.head
                );
                assert_eq!((ra.status, with.2), (200, alone.2), "{what}: {with:?}");
                assert_busy(&rb, tick, &what);
                let gap = widest_gap(&ra);
                streams.push((ra, pa));
                if with.0.abs_diff(alone.0) < tick / 2 && with.1.abs_diff(alone.1) < tick / 2 {
                    break;
                }
                moved.push(format!(
                    "with {with:?} alone {alone:?}, widest gap {:?} before chunk {}",
                    gap.0, gap.1
                ));
                assert!(
                    moved.len() < 3,
                    "{what}: head or end moved in 3 pairs of 3: {moved:?}"
                );
                reference = None;
            }
        }
        until(false).await;
        let ((a, pa), (b, pb)) = (ask(), ask());
        let (ra, rb) = tokio::join!(
            carry_stream(&carrier.state, kind, a),
            carry_stream(&carrier.state, kind, b)
        );
        println!("together: statuses {} {}", ra.status, rb.status);
        // Only a 200 is read as chunks: a 503 is a JSON body.
        let (busy, answered) = if ra.status == 200 {
            (rb, (ra, pa))
        } else {
            (ra, (rb, pb))
        };
        assert_eq!(answered.0.status, 200, "together");
        let together = time_of(&answered.0);
        println!("together: the one answered {together:?}");
        assert_eq!(together.2, 16, "together: {together:?}");
        assert_busy(&busy, tick, "together");
        streams.push(answered);
        // Each stream answered ran the model once; no busy question did.
        let answered = streams.len();
        for (r, mut p) in streams {
            for (_, frame) in &r.frames {
                p.push(frame).unwrap();
            }
            let (answer, checked) = p.finish(&catalog_digest(), now()).unwrap();
            assert_eq!((answer.text.as_str(), checked.is_some()), (ANSWER, true));
        }
        assert_eq!(
            runs.load(SeqCst),
            ran + answered,
            "a busy question never reached the model"
        );
        // "At once", on the TD's own clock: a runtime of its own, whose clock
        // it pauses.
        let paused = tokio::task::spawn_blocking(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(a_question_beside_a_stream_is_told_busy_in_no_time(
                    Duration::ZERO,
                ));
        });
        paused.await.unwrap();
    }
    /// SECURITY: refused before the model (an empty conversation, a panic in
    /// the template), failed in it (a panic in the generation): each answer
    /// is a stream of the same sizes as a success's, 16 chunks, at the same
    /// rhythm; the caller reads the refusal or the error inside.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_refused_or_failed_stream_has_the_shape_of_a_success() {
        let (_lab, _td, carrier, client, _) = stream_lab().await;
        let empty = serde_json::to_vec(&json!({ "stream": true, "messages": [] })).unwrap();
        let cases = [
            (empty, 400),
            (stream_question(PANIC_IN_TEMPLATE), 500),
            (stream_question(PANIC_IN_GENERATION), 200),
        ];
        for (body, want) in cases {
            let (request, mut pending) = client
                .seal_chat_stream(&body, &test_random(), now())
                .unwrap();
            let r = carry_stream(&carrier.state, ohttp::MEDIA_TYPE_CHUNKED_REQUEST, request).await;
            assert_eq!(r.status, 200);
            let chunks = r.chunks();
            let sizes: Vec<usize> = chunks.iter().map(|c| c.bytes.len()).collect();
            assert_eq!(sizes, stream_sizes(16), "{want}");
            let last = chunks.last().unwrap().at;
            assert!(
                last >= Duration::from_millis(1600)
                    && last < Duration::from_millis(1600) + CADENCE_SLACK,
                "{want}: {last:?}"
            );
            for (_, frame) in &r.frames {
                pending.push(frame).unwrap();
            }
            let (answer, checked) = pending.finish(&catalog_digest(), now()).unwrap();
            assert_eq!(answer.status, want);
            assert!(answer.error.is_some(), "{want}");
            assert!(checked.is_none());
        }
    }

    /// SECURITY: `a_refused_stream_holds_its_places_as_long_as_an_answer`
    /// over the TLS channel, through a carrier, on the host's clock: the
    /// places of a refusal and of an answer of 16 chunks, both taken 0.5 s and
    /// 1.3 s after the carrier began, both free 100 ms after the last chunk
    /// was read. A failure is a place freed on another clock than the
    /// stream's (a cleanup's own timer), or a host with no CPU for the
    /// carrier's first half second.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_refused_stream_holds_its_places_across_a_carrier() {
        let (_lab, td, carrier, client, _) = stream_lab().await;
        let admission = &td.state.serving.admission;
        let empty = serde_json::to_vec(&json!({ "stream": true, "messages": [] })).unwrap();
        let mut seen = Vec::new();
        for body in [stream_question(QUESTION), empty] {
            let (request, _) = client
                .seal_chat_stream(&body, &test_random(), now())
                .unwrap();
            let state = carrier.state.clone();
            let t = Instant::now();
            let carried = tokio::spawn(async move {
                carry_stream(&state, ohttp::MEDIA_TYPE_CHUNKED_REQUEST, request).await
            });
            let mut row = Vec::new();
            for at in [500, 1300] {
                tokio::time::sleep_until((t + Duration::from_millis(at)).into()).await;
                row.push((admission.in_flight(), admission.streams_open()));
            }
            assert_eq!(carried.await.unwrap().chunks().len(), 16);
            tokio::time::sleep(Duration::from_millis(100)).await;
            row.push((admission.in_flight(), admission.streams_open()));
            seen.push(row);
        }
        assert_eq!(seen[0], vec![(1, 1), (1, 1), (0, 0)], "the answer's places");
        assert_eq!(seen[1], seen[0], "the refusal's places");
    }

    /// SECURITY: two answers twenty times apart in length, of two subjects,
    /// streamed: the carrier records the same chunk sizes, and each chunk
    /// leaves one tick after the one before whatever the text, measured here
    /// on the real stack (the exact instants are `e2e_stream`'s paused-clock
    /// tests). The offsets are printed (`--nocapture`). A failure is a size, an
    /// early chunk, or a time that follows the answer in three pairs in a row.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn two_streamed_answers_of_different_lengths_have_one_shape_on_the_wire() {
        let (_lab, _td, carrier, client, _) = stream_lab().await;
        assert!(long_answer().len() / ANSWER.len() >= 20);
        // CI test-all, 30/10, load 23 on 24 cores: 1 pair in 15 drifted 101 ms
        // apart, the long one late from its third tick on. Wall-clock: measured again.
        // A loaded host can also give the short answer's text to several ticks: the
        // chunks keep their sizes and ticks, and the pair is measured again too.
        let mut drifts = Vec::new();
        for _ in 0..3 {
            match one_pair_on_the_wire(&client, &carrier).await {
                Ok(()) => break,
                Err(drift) => drifts.push(drift),
            }
        }
        assert!(drifts.len() < 3, "every pair drifted or split: {drifts:?}");
        assert_carried_blind(
            &carrier.seen,
            &[QUESTION_NEEDLE, ANSWER_NEEDLE, LONG_NEEDLE],
        );
    }

    /// SECURITY: a model that panics on a question,
    /// in its template before its turn or in its generation during it, answers
    /// as a failed answer does: 200 sealed, an error padded to an answer's size
    /// inside, when it is decided, as an answer leaves; never a 500 in clear,
    /// which would tell the carrier that this question broke the model. The TD
    /// answers the next question.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_panic_of_the_model_leaves_sealed_and_padded_as_an_answer() {
        let lab = Lab::new().await;
        let runs = Arc::new(AtomicUsize::new(0));
        let td = ready_td(&lab, &runs).await;
        let carrier = Carrier::start(&lab, &td).await;
        let caller = Caller::of(&carrier);
        let client = caller.verified(&lab.policy(&lab.honest())).await.unwrap();
        let floor = floor();
        let (honest, _) = caller.sealed(&client, QUESTION, now()).await;
        let (status, reference, _) = caller.send(honest, ohttp::MEDIA_TYPE_REQUEST).await;
        assert_eq!(status, 200);

        for marker in [PANIC_IN_TEMPLATE, PANIC_IN_GENERATION] {
            let (request, pending) = caller.sealed(&client, marker, now()).await;
            let (status, response, took) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
            assert_eq!(
                status,
                200,
                "{marker}: {}",
                String::from_utf8_lossy(&response)
            );
            assert!(took < floor, "{marker}: held, left after {took:?}");
            assert_eq!(
                response.len(),
                reference.len(),
                "{marker}: an answer's size"
            );
            let answer = pending.open(&response).expect("sealed for the caller");
            assert_eq!(answer.status, 500, "{marker}");
            assert!(
                crate::padding::is_size(answer.body.len() as u64, crate::padding::MIN_WHOLE_BYTES),
                "{marker}: padded"
            );
        }
        let (request, pending) = caller.sealed(&client, QUESTION, now()).await;
        let (status, response, _) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
        assert_eq!(status, 200);
        let (answer, _) = pending
            .open_verified(&response, &catalog_digest(), now())
            .unwrap();
        assert_eq!(answer.status, 200, "the TD answers after the panics");
        assert_carried_blind(
            &carrier.seen,
            &[QUESTION_NEEDLE, ANSWER_NEEDLE, b"scripted panic"],
        );
    }

    /// SECURITY: the chat route reads the largest
    /// request the SDK seals, its 4 MiB bucket, and refuses one byte more as it
    /// refuses anything else, before trying to open it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_chat_route_reads_the_largest_sealed_request_and_no_byte_more() {
        let lab = Lab::new().await;
        let runs = Arc::new(AtomicUsize::new(0));
        let td = ready_td(&lab, &runs).await;
        let carrier = Carrier::start(&lab, &td).await;
        let caller = Caller::of(&carrier);
        let client = caller.verified(&lab.policy(&lab.honest())).await.unwrap();
        let floor = floor();
        let counts = &td.state.e2e.counts;
        let (largest, pending) = client
            .seal_chat(&question(&"a".repeat(3 << 20)), &test_random(), now())
            .unwrap();
        assert_eq!(largest.len(), x0ne_sdk::e2e::MAX_SEALED_REQUEST);
        let ctype = Some(ohttp::MEDIA_TYPE_REQUEST);
        let r = call(&td, "POST", "/v2/e2e/chat", ctype, largest.clone()).await;
        assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
        assert!(pending.open(&r.body).is_ok());
        assert_eq!(counts.opened.load(SeqCst), 1);

        let mut over = largest;
        over.push(0);
        let t = Instant::now();
        let r = call(&td, "POST", "/v2/e2e/chat", ctype, over).await;
        assert_eq!(r.status, 400);
        assert!(t.elapsed() < floor, "held: {:?}", t.elapsed());
        assert_eq!(
            r.body,
            serde_json::to_vec(&json!({ "error": REFUSED })).unwrap()
        );
        assert_eq!(counts.refused_open.load(SeqCst), 0, "not read, not opened");
    }

    /// The TD's two queued routes give a queue place 30 s to send its body
    /// (`server::admit`): a carrier that sends a head and no body holds the
    /// place that long, not for as long as it stays connected. A sealed request
    /// is then refused as any other, 400 and [`REFUSED`], unopened; a chat in
    /// clear is told 408 in the error shape. Until 2026-11-10 neither was
    /// answered and the place stayed taken.
    ///
    /// The routes are called without the TLS channel, the clock paused once the
    /// TD is ready: the wait costs no time.
    #[tokio::test]
    async fn a_request_whose_body_does_not_come_gives_the_tds_queue_place_back() {
        use hyper::service::Service as _;
        let lab = Lab::new().await;
        let runs = Arc::new(AtomicUsize::new(0));
        let td = ready_td(&lab, &runs).await;
        let admission = &td.state.serving.admission;
        assert_eq!(admission.in_flight(), 0);
        tokio::time::pause();
        let (almost, wait) = (Duration::from_secs(29), Duration::from_secs(30));
        let ran = runs.load(SeqCst);
        for (path, ctype) in [
            ("/v2/e2e/chat", ohttp::MEDIA_TYPE_REQUEST),
            ("/v2/e2e/chat", ohttp::MEDIA_TYPE_CHUNKED_REQUEST),
            ("/v1/chat/completions", "application/json"),
        ] {
            let svc = hyper_util::service::TowerToHyperService::new(cloud_serve::router(
                td.state.clone(),
            ));
            let req = axum::http::Request::builder()
                .method("POST")
                .uri(path)
                .header(header::CONTENT_TYPE, ctype)
                .body(axum::body::Body::new(BodyThatNeverComes))
                .unwrap();
            let asked = tokio::time::Instant::now();
            let answered = tokio::spawn(svc.call(req));
            tokio::time::sleep(almost).await;
            assert_eq!(admission.in_flight(), 1, "{path} {ctype}: held");
            let resp = tokio::time::timeout(wait, answered)
                .await
                .unwrap_or_else(|_| panic!("{path} {ctype}: no answer {wait:?} past the wait"))
                .unwrap()
                .unwrap();
            let took = asked.elapsed();
            // A stream's refusal waits its floor; any other leaves at once.
            let held = if ctype == ohttp::MEDIA_TYPE_CHUNKED_REQUEST {
                floor()
            } else {
                Duration::ZERO
            };
            assert!(
                took >= wait + held && took < wait + held + CADENCE_SLACK,
                "{path} {ctype}: {took:?}"
            );
            let status = resp.status();
            let body = axum::body::to_bytes(resp.into_body(), 1 << 20)
                .await
                .unwrap();
            if path == "/v2/e2e/chat" {
                assert_eq!(status, 400, "{ctype}");
                assert_eq!(
                    body,
                    serde_json::to_vec(&json!({ "error": REFUSED })).unwrap()
                );
            } else {
                assert_eq!(status, 408);
                let said: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(said["error"]["type"], crate::openai::error::TYPE, "{said}");
            }
            assert_eq!(admission.in_flight(), 0, "{path} {ctype}: given back");
        }
        let counts = &td.state.e2e.counts;
        assert_eq!(counts.refused_open.load(SeqCst), 0, "not read, not opened");
        assert_eq!(counts.opened.load(SeqCst), 0);
        assert_eq!(runs.load(SeqCst), ran, "the model did not run");
    }

    /// SECURITY (c): a carrier that flips a bit of the sealed request, replays
    /// it, sends it under another type, or one sealed an hour ago, gets one
    /// answer from the TD: 400, the same body, at once; the
    /// model never runs. The request it altered still opens afterwards.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_altered_replayed_or_stale_sealed_request_gets_one_uniform_refusal() {
        let lab = Lab::new().await;
        let runs = Arc::new(AtomicUsize::new(0));
        let td = ready_td(&lab, &runs).await;
        let carrier = Carrier::start(&lab, &td).await;
        let caller = Caller::of(&carrier);
        let client = caller.verified(&lab.policy(&lab.honest())).await.unwrap();
        let ran = runs.load(SeqCst);
        let (request, pending) = caller.sealed(&client, QUESTION, now()).await;
        let mut bodies = Vec::new();

        carrier.tamper(Tamper::FlipRequest);
        let (status, body, took) = caller
            .send(request.clone(), ohttp::MEDIA_TYPE_REQUEST)
            .await;
        assert_eq!(status, 400);
        assert_at_once(took, "flipped");
        bodies.push(body);
        carrier.tamper(Tamper::None);

        let (status, response, _) = caller
            .send(request.clone(), ohttp::MEDIA_TYPE_REQUEST)
            .await;
        assert_eq!(status, 200, "the flip used nothing up");
        assert!(pending
            .open_verified(&response, &catalog_digest(), now())
            .is_ok());

        let (status, body, took) = caller
            .send(request.clone(), ohttp::MEDIA_TYPE_REQUEST)
            .await;
        assert_eq!(status, 400, "replayed");
        assert_at_once(took, "replayed");
        bodies.push(body);

        let (other, _) = caller.sealed(&client, QUESTION, now()).await;
        let (status, body, took) = caller.send(other, "application/json").await;
        assert_eq!(status, 400, "another type");
        assert_at_once(took, "another type");
        bodies.push(body);

        let (stale, _) = caller.sealed(&client, QUESTION, now() - 3600).await;
        let (status, body, took) = caller.send(stale, ohttp::MEDIA_TYPE_REQUEST).await;
        assert_eq!(status, 400, "stale");
        assert_at_once(took, "stale");
        bodies.push(body);

        let (ahead, _) = caller.sealed(&client, QUESTION, now() + 3600).await;
        let (status, body, took) = caller.send(ahead, ohttp::MEDIA_TYPE_REQUEST).await;
        assert_eq!(status, 400, "dated an hour ahead");
        assert_at_once(took, "dated an hour ahead");
        bodies.push(body);

        let expected = serde_json::to_vec(&json!({ "error": REFUSED })).unwrap();
        for body in &bodies {
            assert_eq!(body, &expected, "{}", String::from_utf8_lossy(body));
        }
        assert_eq!(runs.load(SeqCst), ran + 1, "only the honest request ran");
        let e2e = &td.state.e2e.counts;
        assert_eq!(e2e.refused_open.load(SeqCst), 1);
        assert_eq!(e2e.refused_replay.load(SeqCst), 3);
        assert_carried_blind(&carrier.seen, &[QUESTION_NEEDLE, ANSWER_NEEDLE]);
    }

    /// SECURITY: the host sets the TD's wall clock. It lets a sealed request be
    /// answered, moves the TD's clock 130 s on, where an honest request answered
    /// makes the gateway drop the first one's entry, then sets the clock back
    /// inside the first request's window and replays it. Until 2026-10-30 the
    /// model answered it a second time: one more size and timing sample for the
    /// host. Now the route's one refusal, and the model does not run.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_request_replayed_after_the_host_set_the_tds_clock_back_gets_no_answer() {
        let lab = Lab::new().await;
        let runs = Arc::new(AtomicUsize::new(0));
        let td = ready_td(&lab, &runs).await;
        let carrier = Carrier::start(&lab, &td).await;
        let caller = Caller::of(&carrier);
        let client = caller.verified(&lab.policy(&lab.honest())).await.unwrap();
        let ran = runs.load(SeqCst);
        let (request, _) = caller.sealed(&client, QUESTION, now()).await;
        let (status, _, _) = caller
            .send(request.clone(), ohttp::MEDIA_TYPE_REQUEST)
            .await;
        assert_eq!(status, 200);

        td.clock_skew.store(130, SeqCst);
        let (later, _) = caller.sealed(&client, QUESTION, now() + 130).await;
        let (status, _, _) = caller.send(later, ohttp::MEDIA_TYPE_REQUEST).await;
        assert_eq!(status, 200, "a request dated at the TD's new time");

        td.clock_skew.store(10, SeqCst);
        let (status, body, took) = caller.send(request, ohttp::MEDIA_TYPE_REQUEST).await;
        assert_eq!(status, 400, "replayed with the TD's clock set back");
        assert_at_once(took, "replayed with the clock set back");
        assert_eq!(
            body,
            serde_json::to_vec(&json!({ "error": REFUSED })).unwrap()
        );
        assert_eq!(runs.load(SeqCst), ran + 2, "the two honest requests only");
        let e2e = &td.state.e2e.counts;
        assert_eq!(e2e.refused_replay.load(SeqCst), 1);
        assert_eq!(e2e.opened.load(SeqCst), 2);
    }

    /// SECURITY: requests sealed to the TD's key, so
    /// past the AEAD, that are not a chat request the gateway forwards: each gets
    /// the route's one refusal, at once, and the model does not
    /// run. Then an honest request is answered.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn opened_requests_that_are_no_chat_get_the_one_refusal() {
        use x0ne_sdk::bhttp;
        use x0ne_sdk::e2e::{chat_request, http_date, padded_len, CHAT_PATH, SENT_AT_HEADER};
        let lab = Lab::new().await;
        let runs = Arc::new(AtomicUsize::new(0));
        let td = ready_td(&lab, &runs).await;
        let ran = runs.load(SeqCst);
        let config = ohttp::KeyConfig::parse(&td.state.e2e.key_config()).unwrap();
        let chat = question(QUESTION);
        let json = || ("content-type".to_string(), "application/json".to_string());
        let date = || (SENT_AT_HEADER.to_string(), http_date(now()));
        let inner = |method: &str, path: &str, headers: Vec<(String, String)>, content: &[u8]| {
            bhttp::Request {
                method: method.into(),
                scheme: "https".into(),
                authority: String::new(),
                path: path.into(),
                headers,
                content: content.to_vec(),
            }
        };
        let padded = |req: bhttp::Request| req.encode(padded_len(req.encode(0).len()).unwrap());
        let honest = chat_request(&chat, now()).unwrap();
        let mut framing = honest.clone();
        framing[0] = 1;
        let mut trailer = honest.clone();
        *trailer.last_mut().unwrap() = 1;
        let mut noise = vec![0u8; x0ne_sdk::e2e::MIN_PADDED];
        for (i, b) in noise.iter_mut().enumerate() {
            *b = (i.wrapping_mul(2_654_435_761) >> 11) as u8 | 0x40;
        }
        let hostile: Vec<(&str, Vec<u8>)> = vec![
            ("not Binary HTTP", noise),
            ("another framing", framing),
            ("padding not zero", trailer),
            (
                "unpadded",
                inner("POST", CHAT_PATH, vec![json(), date()], &chat).encode(0),
            ),
            (
                "GET",
                padded(inner("GET", CHAT_PATH, vec![json(), date()], &chat)),
            ),
            (
                "another path",
                padded(inner("POST", "/v1/models", vec![json(), date()], &chat)),
            ),
            (
                "text/plain",
                padded(inner(
                    "POST",
                    CHAT_PATH,
                    vec![("content-type".into(), "text/plain".into()), date()],
                    &chat,
                )),
            ),
            (
                "no content-type",
                padded(inner("POST", CHAT_PATH, vec![date()], &chat)),
            ),
            (
                "stream",
                padded(inner(
                    "POST",
                    CHAT_PATH,
                    vec![json(), date()],
                    br#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#,
                )),
            ),
            (
                "not JSON",
                padded(inner("POST", CHAT_PATH, vec![json(), date()], b"Perrache?")),
            ),
            (
                "an array",
                padded(inner("POST", CHAT_PATH, vec![json(), date()], b"[1]")),
            ),
            (
                "no date",
                padded(inner("POST", CHAT_PATH, vec![json()], &chat)),
            ),
            (
                "two dates",
                padded(inner(
                    "POST",
                    CHAT_PATH,
                    vec![json(), date(), date()],
                    &chat,
                )),
            ),
            (
                "not an IMF-fixdate",
                padded(inner(
                    "POST",
                    CHAT_PATH,
                    vec![json(), (SENT_AT_HEADER.into(), "yesterday".into())],
                    &chat,
                )),
            ),
        ];
        let expected = serde_json::to_vec(&json!({ "error": REFUSED })).unwrap();
        for (what, plaintext) in &hostile {
            let (sealed, _) =
                ohttp::encapsulate_request(&config, plaintext, &test_random()).unwrap();
            let t = Instant::now();
            let r = call(
                &td,
                "POST",
                "/v2/e2e/chat",
                Some(ohttp::MEDIA_TYPE_REQUEST),
                sealed,
            )
            .await;
            assert_eq!(r.status, 400, "{what}");
            assert_eq!(r.body, expected, "{what}");
            assert_at_once(t.elapsed(), what);
        }
        let counts = &td.state.e2e.counts;
        assert_eq!(counts.refused_open.load(SeqCst), hostile.len() as u64);
        assert_eq!(counts.opened.load(SeqCst), 0);
        assert_eq!(runs.load(SeqCst), ran, "the model did not run");
        let (sealed, _) = ohttp::encapsulate_request(&config, &honest, &test_random()).unwrap();
        let r = call(
            &td,
            "POST",
            "/v2/e2e/chat",
            Some(ohttp::MEDIA_TYPE_REQUEST),
            sealed,
        )
        .await;
        assert_eq!(r.status, 200);
        assert_eq!(runs.load(SeqCst), ran + 1);
    }

    /// SECURITY (RFC 9458 §6.5.1): a chunked request is answered once; sent
    /// again, it gets the one refusal at its cadence and the model does not
    /// run again. A failure is a second stream for one request.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_replayed_chunked_request_is_refused_and_not_run_again() {
        let (_lab, td, carrier, client, runs) = stream_lab().await;
        let (request, _) = client
            .seal_chat_stream(&stream_question(QUESTION), &test_random(), now())
            .unwrap();
        let ran = runs.load(SeqCst);
        let r = carry_stream(
            &carrier.state,
            ohttp::MEDIA_TYPE_CHUNKED_REQUEST,
            request.clone(),
        )
        .await;
        assert_eq!(r.chunks().len(), 16);
        let t = Instant::now();
        let again = call(
            &td,
            "POST",
            "/v2/e2e/chat",
            Some(ohttp::MEDIA_TYPE_CHUNKED_REQUEST),
            request,
        )
        .await;
        assert_eq!(again.status, 400);
        assert_eq!(
            again.body,
            serde_json::to_vec(&json!({ "error": REFUSED })).unwrap()
        );
        assert_cadence(t.elapsed(), "replayed");
        assert_eq!(td.state.e2e.counts.refused_replay.load(SeqCst), 1);
        assert_eq!(runs.load(SeqCst), ran + 1, "the model ran once");
    }

    /// The two paths do not cross: a chunked request sent as a whole one, or a
    /// whole one sent as chunked, is the one refusal, unopened as a chat; the
    /// largest chunked request is read, one byte more is not.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_paths_do_not_cross_and_the_chunked_route_reads_no_byte_more() {
        let (_lab, td, carrier, client, _) = stream_lab().await;
        let counts = &td.state.e2e.counts;
        let (chunked, _) = client
            .seal_chat_stream(&stream_question(QUESTION), &test_random(), now())
            .unwrap();
        let (whole, _) = client
            .seal_chat(&question(QUESTION), &test_random(), now())
            .unwrap();
        for (body, ctype) in [
            (chunked, ohttp::MEDIA_TYPE_REQUEST),
            (whole, ohttp::MEDIA_TYPE_CHUNKED_REQUEST),
        ] {
            let t = Instant::now();
            let r = call(&td, "POST", "/v2/e2e/chat", Some(ctype), body).await;
            assert_eq!(r.status, 400, "{ctype}");
            assert_eq!(
                r.body,
                serde_json::to_vec(&json!({ "error": REFUSED })).unwrap()
            );
            // The wire names a stream: its floor. A whole request: at once.
            if ctype == ohttp::MEDIA_TYPE_CHUNKED_REQUEST {
                assert_cadence(t.elapsed(), ctype);
            } else {
                assert_at_once(t.elapsed(), ctype);
            }
        }
        assert_eq!(counts.opened.load(SeqCst), 0);

        let (largest, mut pending) = client
            .seal_chat_stream(
                &stream_question(&"a".repeat(3 << 20)),
                &test_random(),
                now(),
            )
            .unwrap();
        assert_eq!(largest.len(), x0ne_sdk::e2e::MAX_SEALED_STREAM_REQUEST);
        let mut over = largest.clone();
        let r = carry_stream(&carrier.state, ohttp::MEDIA_TYPE_CHUNKED_REQUEST, largest).await;
        assert_eq!(r.status, 200);
        for (_, frame) in &r.frames {
            pending.push(frame).unwrap();
        }
        assert!(pending.finish(&catalog_digest(), now()).is_ok());
        let refused_before = counts.refused_open.load(SeqCst);
        over.push(0);
        let r = call(
            &td,
            "POST",
            "/v2/e2e/chat",
            Some(ohttp::MEDIA_TYPE_CHUNKED_REQUEST),
            over,
        )
        .await;
        assert_eq!(r.status, 400);
        assert_eq!(
            counts.refused_open.load(SeqCst),
            refused_before,
            "not read, not opened"
        );
    }

    /// SECURITY: a key document's NVML collection runs outside the quote lock
    /// that session quotes share (review of 2026-10-27, finding 1): a session
    /// quote asked while a GPU key document waits on a slow NVML (3 s here)
    /// takes no longer than one asked alone, give or take a second.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_key_documents_nvml_collection_does_not_hold_the_session_quote() {
        let lab = Lab::new().await;
        let runs = Arc::new(AtomicUsize::new(0));
        let mut fake = lab.honest();
        fake.gpu_delay = Duration::from_secs(3);
        let td = ready_gpu_td(&lab, fake, &runs).await;
        let t = Instant::now();
        let r = call(&td, "GET", "/v2/attestation/session", None, vec![]).await;
        assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
        let alone = t.elapsed();
        let key = format!("/v2/e2e/key?nonce={}", hex(&[0x51; 32]));
        let (endpoint, tls) = (td.endpoint.clone(), td.carrier_tls.clone());
        let document = tokio::spawn(async move {
            let mut send = mtls(&endpoint, &tls).await;
            request(&mut send, "GET", &key, None, vec![]).await.status
        });
        tokio::time::sleep(Duration::from_millis(300)).await;
        let t = Instant::now();
        let r = call(&td, "GET", "/v2/attestation/session", None, vec![]).await;
        let behind = t.elapsed();
        assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
        assert_eq!(document.await.unwrap(), 200, "the slow document is served");
        assert!(
            behind < alone + Duration::from_secs(1),
            "the session quote waited {behind:?} behind a key document's NVML (alone {alone:?})"
        );
    }

    /// A sealed question, whole then streamed, whose carrier closes the
    /// connection once the model is three steps in: the generation stops there,
    /// as on the attested route (`service_prop_tests`, item 5), and the TD's
    /// queue place comes back. A failure is a TD that computes a sealed answer
    /// to its last token for a caller who left.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_caller_who_hangs_up_on_a_sealed_answer_stops_its_generation() {
        const STEPS: usize = 300;
        let lab = Lab::new().await;
        let steps = Arc::new(AtomicUsize::new(0));
        let model: Maker = {
            let steps = steps.clone();
            Arc::new(move |_| {
                Ok(Box::new(Plodder {
                    steps: steps.clone(),
                }) as Box<dyn LoadedModel>)
            })
        };
        let td = start_td(
            &lab,
            Spec {
                td: lab.honest(),
                gpu: false,
                model,
                max_completion_tokens: STEPS,
                quote_limits: cloud_serve::QuoteLimits::default(),
            },
        )
        .await;
        release_and_wait(&td).await;
        let carrier = Carrier::start(&lab, &td).await;
        let client = Caller::of(&carrier)
            .verified(&lab.policy(&lab.honest()))
            .await
            .expect("the honest TD's key verifies");
        let ask = |stream: bool| {
            serde_json::to_vec(&json!({
                "stream": stream,
                "messages": [{ "role": "user", "content": "hi" }],
                "max_tokens": STEPS,
            }))
            .unwrap()
        };
        let whole = client
            .seal_chat(&ask(false), &test_random(), now())
            .unwrap()
            .0;
        let streamed = client
            .seal_chat_stream(&ask(true), &test_random(), now())
            .unwrap()
            .0;
        for (what, ctype, sealed) in [
            ("whole", ohttp::MEDIA_TYPE_REQUEST, whole),
            ("streamed", ohttp::MEDIA_TYPE_CHUNKED_REQUEST, streamed),
        ] {
            let before = steps.load(SeqCst);
            let mut send = mtls(&td.endpoint, &td.carrier_tls).await;
            let req = axum::http::Request::builder()
                .method("POST")
                .uri("/v2/e2e/chat")
                .header(header::HOST, "td")
                .header(header::CONTENT_TYPE, ctype)
                .body(axum::body::Body::from(sealed))
                .unwrap();
            send.ready().await.unwrap();
            // The connection lives as long as this task: aborted, it is closed.
            let asked = tokio::spawn(async move {
                let answer = send.send_request(req).await;
                std::future::pending::<()>().await;
                drop((answer, send));
            });
            let deadline = Instant::now() + Duration::from_secs(10);
            while steps.load(SeqCst) < before + 3 {
                assert!(
                    Instant::now() < deadline,
                    "{what}: the generation never began"
                );
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            asked.abort();
            let ran = steps_once_still(&steps).await - before;
            assert!(
                ran < STEPS / 2,
                "{what}: {ran} of {STEPS} steps ran for a caller who had left"
            );
            let deadline = Instant::now() + Duration::from_secs(10);
            while td.state.serving.admission.in_flight() != 0 {
                assert!(
                    Instant::now() < deadline,
                    "{what}: its place did not come back"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
    }
}
