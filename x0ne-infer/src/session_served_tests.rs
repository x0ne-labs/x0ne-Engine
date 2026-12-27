//! Stage 4a: the session batch on the served path, as the relay
//! asks for it and the TD serves it. The relay's `session_batch` writes the
//! scope `sealed_caller` and the session's shape into the config it sends,
//! and refuses before the config (so before any VM) a model x0ne Core's
//! session engine does not take (invariant 8); the TD serves a model that
//! bounds its reader only on connections whose writes hold a reader to that
//! bound; a relay binds only the config it wrote, batch and scope included;
//! a TD whose batch stopped answers a retryable 503 and leaves service, and
//! its relay holds it lost (invariant 9). A child module of the cloud end to
//! end: the lab, the fakes and the relay under test are its parent's.

use super::*;
use crate::cloud_config::{Batch, ScopedBatch, SessionBatch};

/// The shape served on an H100 on 2026-12-16: 32 lanes, 16 384 positions,
/// chunks of 512, every page.
fn served_shape() -> SessionBatch {
    SessionBatch {
        lanes: 32,
        max_ctx: 16384,
        chunk: 512,
        pages: 0,
    }
}

/// The relay's args in `lab`, asking for `batch`.
fn args_batching(lab: &Lab, model: &str, batch: Option<SessionBatch>) -> Args {
    let mut args = lab.args("cpu+gpu");
    args.model = model.into();
    args.session_batch = batch;
    args
}

/// SECURITY (invariants 7 and 8, the relay): asked for a
/// session batch, the relay writes the scope `sealed_caller` and the shape
/// it was given into the config it sends, every field as given; asked for
/// none, the config names no batch, and its bytes are a config's of before
/// the field. A failure is a batch the relay was not asked for, a shape
/// moved on the way, or the blind batch's scope.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_relay_writes_the_session_batch_it_is_asked_for_and_none_otherwise() {
    let lab = Lab::new().await.short_tick();
    let small = SessionBatch {
        lanes: 4,
        max_ctx: 4096,
        chunk: 256,
        pages: 96,
    };
    for asked in [None, Some(served_shape()), Some(small)] {
        let mut relay = start_relay(args_batching(&lab, MODEL, asked), lab.env());
        let config = relay_config(&mut relay).await;
        let text = String::from_utf8(config.bytes.clone()).unwrap();
        match asked {
            None => {
                assert_eq!(config.config.batch, None, "{text}");
                assert!(!text.contains("batch"), "{text}");
            }
            Some(shape) => {
                assert_eq!(
                    config.config.batch,
                    Some(ScopedBatch::SealedCaller(shape)),
                    "{text}"
                );
                assert!(config.config.batches_by_secret(), "{text}");
                assert_eq!(config.config.v1_batch_client(), None, "{text}");
                assert!(text.contains(r#""scope":"sealed_caller""#), "{text}");
                assert_eq!(
                    crate::core_backend::CoreEngine::of(config.config.batch.as_ref()),
                    crate::core_backend::CoreEngine::Session {
                        shape: crate::session_batch::SessionShape {
                            lanes: shape.lanes as usize,
                            max_ctx: shape.max_ctx as usize,
                            pages: shape.pages as usize,
                            chunk: shape.chunk as usize,
                        }
                    }
                );
            }
        }
        relay.send(json!({ "v": 1, "cmd": "stop" })).await;
        assert_eq!(relay.next().await["event"], "stopped");
        assert_eq!(relay.exit().await, 0);
    }
}

/// SECURITY (invariant 8): the relay asks for a session batch
/// only for a model x0ne Core's session engine takes
/// (`CoreEngine::admits`): every catalog model is tried, a Qwen3 dense one
/// gets its config, any other (Ministral 3, gpt-oss) is refused with 96
/// before the config, which the lifecycle waits for before it creates the VM: nothing
/// is created, nothing is paid for. Without the batch, the same model gets
/// its config. A failure is a VM booted for a batch its TD would refuse at
/// its load, or a refusal that does not name why.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_session_batch_for_a_model_the_session_engine_refuses_is_refused_before_the_config() {
    let lab = Lab::new().await.short_tick();
    let (mut refused, mut taken) = (Vec::new(), Vec::new());
    for e in crate::registry::Catalog::embedded().models {
        if e.cloud_refusal().is_some() {
            continue;
        }
        let engine =
            crate::core_backend::CoreEngine::of(Some(&ScopedBatch::SealedCaller(served_shape())));
        let arch = crate::arch::Architecture::from_name(&e.architecture)
            .unwrap_or_else(|| panic!("{}: architecture {:?}", e.name, e.architecture));
        let mut relay = start_relay(
            args_batching(&lab, &e.name, Some(served_shape())),
            lab.env(),
        );
        let first = relay.next().await;
        match engine.admits(arch) {
            Ok(()) => {
                assert_eq!(first["event"], "config", "{}: {first}", e.name);
                relay.send(json!({ "v": 1, "cmd": "stop" })).await;
                assert_eq!(relay.next().await["event"], "stopped");
                assert_eq!(relay.exit().await, 0);
                taken.push(e.name.clone());
            }
            Err(why) => {
                assert_eq!(first["event"], "refused", "{}: {first}", e.name);
                assert_eq!(first["code"], 96, "{first}");
                let reason = first["reason"].as_str().unwrap();
                assert!(reason.contains(&why), "{}: {reason}", e.name);
                assert!(reason.contains(&e.name), "{reason}");
                assert!(reason.contains("nothing was created"), "{reason}");
                assert_eq!(relay.exit().await, 96);
                // Without the batch, the same model gets its config.
                let mut plain = start_relay(args_batching(&lab, &e.name, None), lab.env());
                assert_eq!(plain.next().await["event"], "config", "{}", e.name);
                plain.send(json!({ "v": 1, "cmd": "stop" })).await;
                assert_eq!(plain.next().await["event"], "stopped");
                assert_eq!(plain.exit().await, 0);
                refused.push(e.name.clone());
            }
        }
    }
    assert!(
        refused.iter().any(|m| m.starts_with("ministral3")),
        "no Ministral 3 was refused: {refused:?}"
    );
    assert!(
        refused.iter().any(|m| m.starts_with("gpt-oss")),
        "no gpt-oss was refused: {refused:?}"
    );
    assert!(
        taken.iter().any(|m| m.starts_with("qwen3")),
        "no Qwen3 dense was taken: {taken:?}"
    );
}

/// SECURITY: asked for a batch across callers, the relay writes that scope
/// for a listed model, its shape as given. It refuses any other model, too
/// few lanes, and the option without a session batch, before the config:
/// nothing is created. Not asked, it never writes the scope.
#[tokio::test]
async fn the_relay_writes_the_scope_across_callers_for_a_listed_model_alone() {
    // The relay runs on this thread, where the list is the injected one.
    let _injected =
        crate::cloud_config::InjectedModels::of(crate::cloud_config::InjectedModels::ONE);
    let lab = Lab::new().await.short_tick();
    let first = SessionBatch {
        lanes: 4,
        max_ctx: 8192,
        chunk: 512,
        pages: 0,
    };
    let few = SessionBatch { lanes: 3, ..first };
    for (model, batch, asked, why) in [
        ("qwen3:32b", Some(first), true, None),
        ("qwen3:32b", Some(first), false, None),
        ("qwen3:32b", Some(few), true, Some("at least 4")),
        ("qwen3:32b", None, true, Some("needs --session-batch")),
        (MODEL, Some(first), true, Some("across_callers")),
    ] {
        let mut args = args_batching(&lab, model, batch);
        args.across_callers = asked;
        let mut relay = start_relay(args, lab.env());
        let Some(why) = why else {
            let config = relay_config(&mut relay).await;
            let scope = if asked {
                ScopedBatch::AcrossCallers
            } else {
                ScopedBatch::SealedCaller
            };
            assert_eq!(config.config.batch, batch.map(scope));
            relay.send(json!({ "v": 1, "cmd": "stop" })).await;
            assert_eq!(relay.next().await["event"], "stopped");
            assert_eq!(relay.exit().await, 0);
            continue;
        };
        let said = relay.next().await;
        assert_eq!(said["event"], "refused", "{model}: {said}");
        let reason = said["reason"].as_str().unwrap();
        assert!(reason.contains(why), "{model}: {reason}");
        assert_ne!(relay.exit().await, 0);
    }
}

/// A model of the session batch's kind for the TD's load: its requests
/// batched within one client's, its reader bounded, as
/// `crate::session_batch::SessionBatchModel` declares; it answers as any
/// other. `out_of_service` (when given) says the model left service.
struct BatchLike {
    reader: Duration,
    out_of_service: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl LoadedModel for BatchLike {
    fn generate(
        &self,
        _prompt: &crate::prompt::Prompt,
        _max_tokens: usize,
    ) -> anyhow::Result<(String, (u32, u32))> {
        Ok(("ok".into(), (1, 1)))
    }
    fn model_digest_hex(&self) -> String {
        "00".repeat(32)
    }
    fn compute_device(&self) -> String {
        "cpu".into()
    }
    fn isolation(&self) -> crate::backend::Isolation {
        crate::backend::Isolation::WITHIN_ONE_CLIENT
    }
    fn reader_bound(&self) -> Option<Duration> {
        Some(self.reader)
    }
    fn out_of_service(&self) -> bool {
        self.out_of_service.as_ref().is_some_and(|o| o.load(SeqCst))
    }
}

/// The relay `args` asks a session of, against a TD that serves `opts`:
/// verified, then the relay's next outcome after its verdict and the TD.
async fn session_of(lab: &Lab, args: Args, opts: TdOpts) -> (Relay, Td, Value) {
    let mut relay = start_relay(args, lab.env());
    let config = relay_config(&mut relay).await;
    let td = start_td(
        lab,
        config,
        FakeTd::honest(lab.intel.clone(), lab.nvidia.clone(), now()),
        model_report(),
        None,
        Box::new(|_, _| {}),
        None,
        opts,
    )
    .await;
    relay
        .send(json!({ "v": 1, "cmd": "connect", "endpoint": td.endpoint, "boot_deadline_unix": now() + 600 }))
        .await;
    let verified = relay.next_outcome().await;
    assert_eq!(verified["event"], "verified", "{verified}");
    let next = relay.next_outcome().await;
    (relay, td, next)
}

/// SECURITY (the write delay): a config of the session batch
/// is served, from the relay to the TD's answer, by a TD whose TLS connections hold a reader to
/// the model's bound: the relay asked for the batch, the TD loaded a model
/// that bounds its reader to 30 s, it serves (not 72 at its load), and a
/// question through the relay is answered. The same model under a config
/// without a batch is still refused at its load
/// (`a_model_that_bounds_its_reader_is_refused_at_its_load`). A failure is
/// the session batch kept off the served path for a write delay its
/// connections now have.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_relay_asked_for_a_session_batch_is_served_by_a_td_whose_connections_have_a_write_delay()
{
    let lab = Lab::new().await.short_tick();
    let opts = TdOpts {
        model: Some(Box::new(|| -> Box<dyn LoadedModel> {
            Box::new(BatchLike {
                reader: crate::session_batch::READER_WAIT_AT_MOST,
                out_of_service: None,
            })
        })),
        ..TdOpts::default()
    };
    let (relay, td, serving) =
        session_of(&lab, args_batching(&lab, MODEL, Some(served_shape())), opts).await;
    assert_eq!(serving["event"], "serving", "{serving}");
    assert_eq!(td.state.phase_name(), "ready");
    assert_eq!(
        td.state.write_delay(),
        Some(crate::session_batch::READER_WAIT_AT_MOST)
    );
    let listen = serving["listen"].as_str().unwrap().to_string();
    let key_file = serving["key_file"].as_str().unwrap().to_string();
    let bearer = std::fs::read_to_string(&key_file)
        .unwrap()
        .trim()
        .to_string();
    let r = http()
        .post(format!("http://{listen}/v1/chat/completions"))
        .bearer_auth(&bearer)
        .json(&chat_body())
        .send()
        .await
        .unwrap();
    let status = r.status();
    let body: Value = r.json().await.unwrap();
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], "ok", "{body}");
    // A model whose step thread records no history names no request.
    assert!(body["x0ne"].get("step_request").is_none(), "{body}");
    let mut up = relay;
    up.send(json!({ "v": 1, "cmd": "stop" })).await;
    assert_eq!(up.next_outcome().await["event"], "stopped");
    assert_eq!(up.exit().await, 0);
}

/// SECURITY: the write delay of a TD's connections comes from
/// its config: the session batch's reader bound
/// (`crate::session_batch::READER_WAIT_AT_MOST`) under the scope
/// `sealed_caller`, none under any other config. A failure is a session
/// batch served on connections that wait on a reader without an end.
#[test]
fn the_write_delay_of_a_tds_connections_is_its_session_batchs_reader_bound() {
    let base = || CloudConfig::new(MODEL, [5; 32], [6; 32], now() + 3600, "cpu+gpu", 443, 64);
    let blind = Batch {
        slots: 4,
        class: 4096,
        chunk: 512,
        cadence: 4,
        host_rows: 4,
        host_window_ms: 3,
    };
    assert_eq!(cloud_serve::write_delay_of(&base()), None);
    assert_eq!(
        cloud_serve::write_delay_of(&base().with_batch(ScopedBatch::Client(blind))),
        None
    );
    assert_eq!(
        cloud_serve::write_delay_of(&base().with_batch(ScopedBatch::SealedCaller(served_shape()))),
        Some(crate::session_batch::READER_WAIT_AT_MOST)
    );
}

/// The bytes of `/huge`, in frames of [`HUGE_CHUNK`].
const HUGE: usize = 64 << 20;
const HUGE_CHUNK: usize = 1 << 16;

/// An answer of [`HUGE`] bytes, a frame each time it is polled.
struct Huge {
    left: usize,
}

impl hyper::body::Body for Huge {
    type Data = axum::body::Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<hyper::body::Frame<axum::body::Bytes>, std::io::Error>>>
    {
        let this = self.get_mut();
        if this.left == 0 {
            return std::task::Poll::Ready(None);
        }
        this.left -= 1;
        let frame = axum::body::Bytes::from(vec![0x5a_u8; HUGE_CHUNK]);
        std::task::Poll::Ready(Some(Ok(hyper::body::Frame::data(frame))))
    }
}

/// How many bytes of `/huge` a peer that took nothing for `idle` reads
/// after, on a TLS connection of its own to a TD of `config` whose write
/// delay is `delay`; the read ends with the TD's close or the whole body.
async fn read_after_idle(
    lab: &Lab,
    relay_tls: &TlsIdentity,
    config: Loaded,
    delay: Option<Duration>,
    idle: Duration,
) -> (usize, Result<(), String>) {
    let td = start_td(
        lab,
        config,
        FakeTd::honest(lab.intel.clone(), lab.nvidia.clone(), now()),
        model_report(),
        None,
        Box::new(|_, _| {}),
        None,
        TdOpts {
            handshake_limits: Some(cloud_serve::HandshakeLimits {
                write_delay: delay,
                ..cloud_serve::HandshakeLimits::default()
            }),
            wrap_app: Some(Box::new(|app: axum::Router| {
                app.route(
                    "/huge",
                    axum::routing::get(|| async {
                        axum::body::Body::new(Huge {
                            left: HUGE / HUGE_CHUNK,
                        })
                    }),
                )
            })),
            ..TdOpts::default()
        },
    )
    .await;
    let cfg = crate::tls::client_config(relay_tls, crate::tls::ServerPin::new()).unwrap();
    let tcp = tokio::net::TcpStream::connect(&td.endpoint).await.unwrap();
    let name = rustls::pki_types::ServerName::try_from("127.0.0.1").unwrap();
    let mut tls = tokio_rustls::TlsConnector::from(Arc::new(cfg))
        .connect(name, tcp)
        .await
        .unwrap();
    tls.write_all(b"GET /huge HTTP/1.1\r\nHost: td\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    tokio::time::sleep(idle).await;
    let mut got = 0usize;
    let mut buf = vec![0u8; 1 << 16];
    let read = tokio::time::timeout(Duration::from_secs(60), async {
        loop {
            match tls.read(&mut buf).await {
                Ok(0) => return Ok(()),
                Ok(n) => got += n,
                Err(e) => return Err(e.to_string()),
            }
        }
    })
    .await
    .expect("the read ends within 60 s");
    (got, read)
}

/// SECURITY (the write delay): on a TD of the session batch, a
/// TLS connection that takes no byte of an answer waiting on it for the
/// write delay is closed, and the answer dropped with it: a peer that slept
/// three times the delay before it read gets a few socket buffers of a 64
/// MiB body, then the close. On a TD of no batch, which has no write delay,
/// the same peer reads the whole body. A failure is a reader that holds an
/// answer, and what it keeps, for as long as it keeps its connection.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_tds_connection_that_takes_nothing_of_an_answer_is_closed_at_its_write_delay() {
    let lab = Lab::new().await.short_tick();
    let relay_tls = TlsIdentity::generate("relay").unwrap();
    let config = |batch: Option<ScopedBatch>| {
        let mut c = CloudConfig::new(
            MODEL,
            relay_tls.spki_sha256(),
            test_random(),
            now() + 3600,
            "cpu+gpu",
            443,
            64,
        );
        c.batch = batch;
        c.to_loaded().unwrap()
    };
    let delay = Duration::from_millis(300);
    let (cut, how) = read_after_idle(
        &lab,
        &relay_tls,
        config(Some(ScopedBatch::SealedCaller(served_shape()))),
        Some(delay),
        delay * 6,
    )
    .await;
    assert!(
        cut < 32 << 20,
        "{cut} bytes of 64 MiB after the write delay, then {how:?}"
    );
    let (whole, ended) = read_after_idle(&lab, &relay_tls, config(None), None, delay * 6).await;
    assert_eq!(ended, Ok(()));
    // The body and its HTTP head.
    assert!(whole > 64 << 20, "{whole} bytes without a write delay");
}

/// SECURITY (stage 2's refusal at the relay, true by
/// construction): the relay binds the config it wrote and no other, its
/// batch and scope included. A TD booted with the relay's config plus a
/// batch the relay did not ask for, of either scope, is refused before the
/// key (88); so is a TD that drops, or changes the scope or the shape of,
/// the batch a relay asked for. Each is refused by the first of the relay's
/// checks of a config, in its words: the bytes the TD's document carries
/// are not the bytes this session sent (`remote_verify`,
/// `check_config_and_binding`; the hash in the binding and the quote's
/// report data, which bind those bytes, stand behind it). A failure is a
/// batch, or a batch's scope, the TD chose over the relay.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_relay_refuses_a_td_bound_to_a_batch_or_a_scope_it_did_not_write() {
    let blind = Batch {
        slots: 4,
        class: 4096,
        chunk: 512,
        cadence: 4,
        host_rows: 4,
        host_window_ms: 3,
    };
    let with = |batch: Option<ScopedBatch>| -> Box<dyn FnOnce(&Loaded) -> Loaded + Send> {
        Box::new(move |c: &Loaded| {
            let mut config = c.config.clone();
            config.batch = batch;
            config.to_loaded().unwrap()
        })
    };
    let cases: Vec<(&str, Option<SessionBatch>, Option<ScopedBatch>)> = vec![
        (
            "no batch asked, the TD's sealed_caller",
            None,
            Some(ScopedBatch::SealedCaller(served_shape())),
        ),
        (
            "no batch asked, the TD's client",
            None,
            Some(ScopedBatch::Client(blind)),
        ),
        (
            "a session batch asked, the TD's none",
            Some(served_shape()),
            None,
        ),
        (
            "a session batch asked, the TD's client",
            Some(served_shape()),
            Some(ScopedBatch::Client(blind)),
        ),
        (
            "a session batch asked, the TD's another shape",
            Some(served_shape()),
            Some(ScopedBatch::SealedCaller(SessionBatch {
                lanes: 16,
                ..served_shape()
            })),
        ),
    ];
    for (name, asked, td_batch) in cases {
        let lab = Lab::new().await.short_tick();
        let mut s = Scenario::honest(&lab);
        s.session_batch = asked;
        s.td_config = Some(with(td_batch));
        let (event, exit, td) = refusal(&lab, s).await;
        assert_refused_unsent(
            name,
            &event,
            exit,
            &td,
            88,
            "config is not the one this session sent (bytes differ)",
        );
    }
}

/// SECURITY (invariant 9, the TD and its relay): a TD whose
/// model left service (a session batch whose step failed) answers every
/// new request with a 503 its caller may send to another node
/// (`Retry-After`, code `out_of_service`), at once and in clear, and says
/// so on `/v2/ready`; the relay passes that answer on, holds its TD lost
/// (`/x0ne/v1/status`: `lost`) and sends it nothing more: a request that
/// comes after is answered by the relay, the same 503, with `Retry-After`
/// and no `x-should-retry: false` (nothing of it was computed either). A
/// failure is a node that keeps taking requests it cannot serve, a refusal
/// a caller cannot tell from a failed answer, or a caller told not to send
/// again a request nothing computed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_td_out_of_service_answers_a_retryable_503_and_its_relay_holds_it_lost() {
    let lab = Lab::new().await;
    let out = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let flag = out.clone();
    let opts = TdOpts {
        model: Some(Box::new(move || -> Box<dyn LoadedModel> {
            Box::new(BatchLike {
                reader: Duration::from_secs(30),
                out_of_service: Some(flag.clone()),
            })
        })),
        ..TdOpts::default()
    };
    let (mut relay, td, serving) =
        session_of(&lab, args_batching(&lab, MODEL, Some(served_shape())), opts).await;
    assert_eq!(serving["event"], "serving", "{serving}");
    let listen = serving["listen"].as_str().unwrap().to_string();
    let bearer = std::fs::read_to_string(serving["key_file"].as_str().unwrap())
        .unwrap()
        .trim()
        .to_string();
    let ask = || async {
        let r = http()
            .post(format!("http://{listen}/v1/chat/completions"))
            .bearer_auth(&bearer)
            .json(&chat_body())
            .send()
            .await
            .unwrap();
        let retry_after = r.headers().get("retry-after").cloned();
        let no_retry = r.headers().get("x-should-retry").cloned();
        (
            r.status().as_u16(),
            retry_after,
            no_retry,
            r.json::<Value>().await.unwrap(),
        )
    };
    let status = || async {
        http()
            .get(format!("http://{listen}/x0ne/v1/status"))
            .bearer_auth(&bearer)
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap()["state"]
            .clone()
    };
    let (code, _, _, body) = ask().await;
    assert_eq!(code, 200, "{body}");
    let (_, ready) = call_td(&td.state, "GET", "/v2/ready", Vec::new()).await;
    assert_eq!(ready["ready"], true, "{ready}");
    let chats = td.state.stats.chat_posts.load(SeqCst);
    out.store(true, SeqCst);
    // The TD says it, on its own routes.
    let (_, ready) = call_td(&td.state, "GET", "/v2/ready", Vec::new()).await;
    assert_eq!(ready["ready"], false, "{ready}");
    assert_eq!(ready["state"], "out_of_service", "{ready}");
    // Through the relay: the TD's retryable 503, then the relay's own.
    for from in ["the TD", "the relay"] {
        let (code, retry_after, no_retry, body) = ask().await;
        assert_eq!(code, 503, "{from}: {body}");
        assert!(retry_after.is_some(), "{from}: no Retry-After: {body}");
        assert!(no_retry.is_none(), "{from}: told not to send again: {body}");
        assert_eq!(
            body["error"]["code"],
            crate::server::OUT_OF_SERVICE_CODE,
            "{from}: {body}"
        );
        assert_eq!(status().await, "lost", "{from}");
    }
    // The second request reached the TD and was refused before its model;
    // the third never left the relay.
    assert_eq!(
        td.state.stats.chat_posts.load(SeqCst),
        chats + 1,
        "the relay sent on to a TD out of service"
    );
    relay.send(json!({ "v": 1, "cmd": "stop" })).await;
    assert_eq!(relay.next_outcome().await["event"], "stopped");
    assert_eq!(relay.exit().await, 0);
}

/// SECURITY (invariant 9, the sealed route through the
/// relay): a TD whose model left service answers a sealed request, whole or
/// chunked, in clear and unopened (503, `Retry-After`, code
/// `out_of_service`); the relay passes that answer on as it is, holds its
/// TD lost from it (`/x0ne/v1/status`: `lost`) and sends the TD nothing
/// more: the next sealed request is answered by the relay, the same 503 in
/// clear, with `Retry-After` and no `x-should-retry: false`. The bytes sent
/// here open under no key: the TD never tries. A failure is a relay that
/// keeps handing sealed requests to a node that serves nothing, a refusal
/// its caller cannot read, or a caller told not to send again a request
/// nothing computed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sealed_request_to_a_td_out_of_service_comes_back_in_clear_and_its_relay_holds_it_lost() {
    for media in [
        x0ne_sdk::ohttp::MEDIA_TYPE_REQUEST,
        x0ne_sdk::ohttp::MEDIA_TYPE_CHUNKED_REQUEST,
    ] {
        let lab = Lab::new().await;
        let out = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = out.clone();
        let opts = TdOpts {
            model: Some(Box::new(move || -> Box<dyn LoadedModel> {
                Box::new(BatchLike {
                    reader: Duration::from_secs(30),
                    out_of_service: Some(flag.clone()),
                })
            })),
            ..TdOpts::default()
        };
        let (mut relay, td, serving) =
            session_of(&lab, args_batching(&lab, MODEL, Some(served_shape())), opts).await;
        assert_eq!(serving["event"], "serving", "{media}: {serving}");
        let listen = serving["listen"].as_str().unwrap().to_string();
        let bearer = std::fs::read_to_string(serving["key_file"].as_str().unwrap())
            .unwrap()
            .trim()
            .to_string();
        let ask = || async {
            let r = http()
                .post(format!("http://{listen}/v2/e2e/chat"))
                .bearer_auth(&bearer)
                .header("content-type", media)
                .body(vec![0x5a_u8; 96])
                .send()
                .await
                .unwrap();
            let retry_after = r.headers().get("retry-after").cloned();
            let no_retry = r.headers().get("x-should-retry").cloned();
            let kind = r.headers().get("content-type").cloned();
            (
                r.status().as_u16(),
                retry_after,
                no_retry,
                kind,
                r.bytes().await.unwrap(),
            )
        };
        let posts = td.state.stats.e2e_chat_posts.load(SeqCst);
        out.store(true, SeqCst);
        // The TD's 503, then the relay's own: the same answer.
        for from in ["the TD", "the relay"] {
            let (code, retry_after, no_retry, kind, bytes) = ask().await;
            let said = String::from_utf8_lossy(&bytes).into_owned();
            assert_eq!(code, 503, "{media}, {from}: {said}");
            assert!(
                retry_after.is_some(),
                "{media}, {from}: no Retry-After: {said}"
            );
            assert!(
                no_retry.is_none(),
                "{media}, {from}: told not to send again: {said}"
            );
            assert_eq!(kind.unwrap(), "application/json", "{media}, {from}");
            let body: Value = serde_json::from_slice(&bytes)
                .unwrap_or_else(|e| panic!("{media}, {from}: {e}: {said}"));
            assert_eq!(
                body["error"]["code"],
                crate::server::OUT_OF_SERVICE_CODE,
                "{media}, {from}: {said}"
            );
            let state = http()
                .get(format!("http://{listen}/x0ne/v1/status"))
                .bearer_auth(&bearer)
                .send()
                .await
                .unwrap()
                .json::<Value>()
                .await
                .unwrap()["state"]
                .clone();
            assert_eq!(state, "lost", "{media}, {from}");
        }
        assert_eq!(
            td.state.stats.e2e_chat_posts.load(SeqCst),
            posts + 1,
            "{media}: the relay sent on to a TD out of service"
        );
        relay.send(json!({ "v": 1, "cmd": "stop" })).await;
        assert_eq!(relay.next_outcome().await["event"], "stopped");
        assert_eq!(relay.exit().await, 0);
    }
}

/// SECURITY (the write delay): a model that bounds its reader
/// is served only on connections whose write delay is that bound or
/// shorter; a model that bounds none is served on any. A failure is a
/// reader of a session batch held longer by its connection than by its
/// lane.
#[test]
fn a_model_that_bounds_its_reader_is_served_within_the_write_delay_alone() {
    let bound = Duration::from_secs(30);
    let model = BatchLike {
        reader: bound,
        out_of_service: None,
    };
    let refused = cloud_serve::serves_within_the_write_delay(&model, None).unwrap_err();
    assert!(refused.contains("write delay"), "{refused}");
    let refused =
        cloud_serve::serves_within_the_write_delay(&model, Some(bound + Duration::from_millis(1)))
            .unwrap_err();
    assert!(refused.contains("write delay"), "{refused}");
    assert_eq!(
        cloud_serve::serves_within_the_write_delay(&model, Some(bound)),
        Ok(())
    );
    assert_eq!(
        cloud_serve::serves_within_the_write_delay(&model, Some(bound / 2)),
        Ok(())
    );
    // One request at a time: no bound of its own.
    struct OneAtATime;
    impl LoadedModel for OneAtATime {
        fn generate(
            &self,
            _prompt: &crate::prompt::Prompt,
            _max_tokens: usize,
        ) -> anyhow::Result<(String, (u32, u32))> {
            Ok(("ok".into(), (1, 1)))
        }
        fn model_digest_hex(&self) -> String {
            "00".repeat(32)
        }
        fn compute_device(&self) -> String {
            "cpu".into()
        }
        fn isolation(&self) -> crate::backend::Isolation {
            crate::backend::Isolation::NONE_OF_IT
        }
    }
    for delay in [None, Some(bound)] {
        assert_eq!(
            cloud_serve::serves_within_the_write_delay(&OneAtATime, delay),
            Ok(())
        );
    }
}

/// The `/v1` route under `sealed_caller`: with lanes, the
/// server reads nothing of a request before the tick edge its turn begins
/// on, on both routes (`server::chat_answer`, `e2e_gateway::answer`). The
/// router reads `/v1` on the edges when `cloud_serve::v1_on_edges` says so
/// (its one condition, held by `cloud_source_sweep`): under either batch,
/// and first, as ever, without one. That is when the TD's lease has lanes
/// (`CoreEngine::lanes`, which `load` gives it): the session batch's as the
/// blind batch's, none without a batch. The edges do not make the session
/// batch blind: its steps' time follows the requests that run
/// (docs/limitations.md). A failure is a `/v1` body parsed before the edge
/// on a TD whose lease has lanes, or edges without lanes.
#[test]
fn v1_reads_its_body_on_the_edges_of_either_batch_and_first_without() {
    let base = || CloudConfig::new(MODEL, [5; 32], [6; 32], now() + 3600, "cpu+gpu", 443, 64);
    let blind = Batch {
        slots: 4,
        class: 4096,
        chunk: 512,
        cadence: 4,
        host_rows: 4,
        host_window_ms: 3,
    };
    assert!(!cloud_serve::v1_on_edges(&base()));
    assert!(cloud_serve::v1_on_edges(
        &base().with_batch(ScopedBatch::Client(blind))
    ));
    assert!(cloud_serve::v1_on_edges(
        &base().with_batch(ScopedBatch::SealedCaller(served_shape()))
    ));
    // The route follows the lanes of the lease, config by config.
    for (config, lanes) in [
        (base(), None),
        (base().with_batch(ScopedBatch::Client(blind)), Some(4)),
        (
            base().with_batch(ScopedBatch::SealedCaller(served_shape())),
            Some(32),
        ),
    ] {
        let engine = crate::core_backend::CoreEngine::of(config.batch.as_ref());
        assert_eq!(engine.lanes(), lanes, "{:?}", config.batch);
        assert_eq!(
            cloud_serve::v1_on_edges(&config),
            lanes.is_some(),
            "{:?}",
            config.batch
        );
    }
    // Under the scope sealed_caller a `/v1` request is still a key of its
    // own (invariant 4): on the edges, and alone.
    let sealed = base().with_batch(ScopedBatch::SealedCaller(served_shape()));
    assert_eq!(sealed.v1_batch_client(), None);
}
