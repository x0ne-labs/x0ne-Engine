//! The program started with `--follow`, before a gateway that serves the TEST log: what it takes
//! at its start, what it keeps for the next one, and when it does not start or does not answer.
//! `dev-node` builds only: their anchors are the TEST ones.
#![cfg(feature = "dev-node")]

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt as _;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt as _, BufReader};
use x0ne_sdk::attest::TestLog;
use x0ne_sdk::pins::{self, Latest};

const SERVICE: &str = "rehearsal.invalid/service/inference";
const API_KEY: &str = "x0ne-sk-k1.0123456789abcdef0123456789abcdef";

fn sha256(bytes: &[u8]) -> String {
    x0ne_proxy::hex(&Sha256::digest(bytes))
}

fn reference(serial: u64) -> Vec<u8> {
    format!("reference {serial}").into_bytes()
}

/// Document `serial`: one image, and the models `m` and `only-<serial>`.
fn document(serial: u64) -> Vec<u8> {
    json!({
        "schema": "x0ne-engine/service-pins/v1", "service": SERVICE, "serial": serial,
        "images": [{ "version": format!("0.0.{serial}"), "machine_types": ["a3-highgpu-1g"],
            "reference_sha256": sha256(&reference(serial)) }],
        "models": [
            { "name": "m", "digest_hex": sha256(b"weights") },
            { "name": format!("only-{serial}"), "digest_hex": sha256(b"other weights") },
        ],
    })
    .to_string()
    .into_bytes()
}

/// What the gateway serves by path, the rest an HTTP 404, and each path asked, with whether the
/// API key came with it.
#[derive(Clone, Default)]
struct Gateway(Arc<Mutex<Served>>);

#[derive(Default)]
struct Served {
    files: BTreeMap<String, Vec<u8>>,
    asked: Vec<(String, bool)>,
    /// What is below this folder is answered with this status.
    waits: Option<(&'static str, axum::http::StatusCode)>,
}

impl Gateway {
    async fn start(&self) -> String {
        let of = self.clone();
        let answer = move |uri: axum::http::Uri, headers: axum::http::HeaderMap| async move {
            let mut served = of.0.lock().unwrap();
            let path = uri.path().to_string();
            let file = served.files.get(&path).cloned();
            let with_key = headers.contains_key("authorization");
            let waits = served.waits.filter(|(folder, _)| path.contains(folder));
            served.asked.push((path, with_key));
            if let Some((_, status)) = waits {
                return Err(status);
            }
            file.ok_or(axum::http::StatusCode::NOT_FOUND)
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let router = axum::Router::new().fallback(answer);
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        url
    }

    fn serve(&self, path: &str, bytes: Vec<u8>) {
        let path = format!("/tlog/engine/{path}");
        self.0.lock().unwrap().files.insert(path, bytes);
    }

    /// The log of documents 1 to `n`, cosigned now.
    fn log(&self, n: u64) {
        let mut log = TestLog::new();
        log.append(b"a reference");
        for serial in 1..=n {
            log.append_entry(Latest::of(SERVICE, serial, &document(serial)).entry());
        }
        let now = x0ne_proxy::time::now_unix();
        self.serve("checkpoint", log.checkpoint_note(now).into_bytes());
        let entries = format!("tile/entries/000.p/{}", log.size());
        self.serve(&entries, log.bundles(0).concat());
    }

    /// Document `serial` and the reference of its image, each signed.
    fn publish(&self, serial: u64) {
        let signed = [
            ("service-pins", document(serial)),
            ("references", reference(serial)),
        ];
        for (folder, bytes) in signed {
            let path = format!("{folder}/{}.json", sha256(&bytes));
            let signature = pins::sign_under_test_keys(&bytes, x0ne_proxy::time::now_unix());
            self.serve(&format!("{path}.sig"), signature);
            self.serve(&path, bytes);
        }
    }
}

/// The program following [`SERVICE`] behind `gateway`, `kept` its `--log-memory-dir`: what it
/// said, then its address where it got to READY, or its exit code.
async fn start(gateway: &str, kept: Option<&Path>) -> (String, Result<Running, Option<i32>>) {
    let dir = tempfile::tempdir().unwrap();
    let write = |name: &str, bytes: &[u8], mode| {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
        path.to_str().unwrap().to_string()
    };
    write("root.der", &[1], 0o644);
    write("gce_root.der", &[2], 0o644);
    let key = write("x0ne.key", API_KEY.as_bytes(), 0o600);
    let mut command = tokio::process::Command::new(env!("CARGO_BIN_EXE_x0ne-proxy"));
    command
        .args([
            "--gateway",
            gateway,
            "--key-file",
            &key,
            "--follow",
            SERVICE,
        ])
        .args(["--dev-roots", dir.path().to_str().unwrap()])
        .args(["--listen", "127.0.0.1:0"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(kept) = kept {
        command.arg("--log-memory-dir").arg(kept);
    }
    let mut child = command.spawn().unwrap();
    let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
    let mut said = String::new();
    let mut ready = None;
    let read = async {
        while let Some(line) = lines.next_line().await.unwrap() {
            said += &format!("{line}\n");
            if let Some(at) = line.strip_prefix("x0ne-proxy: READY ") {
                ready = Some(at.to_string());
                break;
            }
        }
    };
    let in_time = tokio::time::timeout(Duration::from_secs(20), read).await;
    in_time.expect("the program is ready, or stops, within 20 s");
    assert!(!said.contains(API_KEY), "{said}");
    match ready {
        Some(base) => (
            said,
            Ok(Running {
                base,
                _child: child,
                _dir: dir,
            }),
        ),
        None => (said, Err(child.wait().await.unwrap().code())),
    }
}

struct Running {
    base: String,
    _child: tokio::process::Child,
    _dir: tempfile::TempDir,
}

impl Running {
    async fn models(&self) -> Vec<String> {
        let url = format!("{}/models", self.base);
        let list: Value = reqwest::get(url).await.unwrap().json().await.unwrap();
        let models = list["data"].as_array().unwrap().iter();
        models.map(|m| m["id"].as_str().unwrap().into()).collect()
    }

    /// The code of the refusal of a question for `model`, and its words.
    async fn refusal(&self, model: &str) -> (String, String) {
        let question = json!({ "model": model,
            "messages": [{ "role": "user", "content": "a tangerine" }] });
        let url = format!("{}/chat/completions", self.base);
        let asked = reqwest::Client::new().post(url).json(&question).send();
        let answer: Value = asked.await.unwrap().json().await.unwrap();
        let of = |field: &str| answer["error"][field].as_str().unwrap().to_string();
        (of("code"), of("message"))
    }
}

/// The models are those of the last document, at each start; nothing of the log is asked with the
/// API key; and what one start read, the next goes on from.
#[tokio::test]
async fn the_program_takes_the_last_document_at_each_start() {
    let (g, kept) = (Gateway::default(), tempfile::tempdir().unwrap());
    let url = g.start().await;
    for serial in [1, 2] {
        g.log(serial);
        g.publish(serial);
        let (said, running) = start(&url, Some(kept.path())).await;
        let running = running.unwrap_or_else(|code| panic!("{code:?}: {said}"));
        let own = format!("only-{serial}");
        assert_eq!(running.models().await, ["m".to_string(), own], "{said}");
        assert!(said.contains(&format!("document {serial} ")), "{said}");
        assert!(!said.contains("without --log-memory-dir"), "{said}");
        let files = std::fs::read_dir(kept.path()).unwrap();
        let names = files.map(|f| f.unwrap().file_name().into_string().unwrap());
        let state = |name: &String| {
            let extension = Path::new(name).extension();
            name.starts_with("service-pins-") && extension.is_some_and(|e| e == "state")
        };
        assert_eq!(names.filter(state).count(), 1);
    }
    let served = g.0.lock().unwrap();
    let mut of_the_log = served.asked.iter().filter(|(p, _)| p.starts_with("/tlog/"));
    assert!(of_the_log.clone().count() > 0);
    assert!(of_the_log.all(|(_, with_key)| !with_key));
}

/// SECURITY: a log taken back to where it did not name the last document yet is not one the next
/// start goes by: no model is offered and no question leaves. A start that kept nothing cannot
/// tell, and says so.
#[tokio::test]
async fn a_log_taken_back_between_two_starts_is_seen_by_what_was_kept() {
    let (g, kept) = (Gateway::default(), tempfile::tempdir().unwrap());
    let url = g.start().await;
    g.log(2);
    g.publish(1);
    g.publish(2);
    drop(start(&url, Some(kept.path())).await.1.ok().unwrap());
    g.log(1);
    let (said, running) = start(&url, Some(kept.path())).await;
    let running = running.unwrap_or_else(|code| panic!("{code:?}: {said}"));
    assert!(said.contains("it went back"), "{said}");
    assert_eq!(running.models().await, [""; 0], "{said}");
    let (code, why) = running.refusal("m").await;
    assert_eq!(code, "pins_not_current", "{why}");
    let (said, forgetful) = start(&url, None).await;
    let forgetful = forgetful.unwrap_or_else(|code| panic!("{code:?}: {said}"));
    assert_eq!(forgetful.models().await, ["m", "only-1"], "{said}");
    assert!(said.contains("without --log-memory-dir"), "{said}");
}

/// SECURITY: a document the log names and the gateway holds back, or another service's: the
/// program does not start, and says why.
#[tokio::test]
async fn a_document_held_back_stops_the_start() {
    let g = Gateway::default();
    let url = g.start().await;
    g.log(2);
    g.publish(1);
    let (said, running) = start(&url, None).await;
    assert_eq!(running.err(), Some(Some(1)), "{said}");
    let why = "--follow: the last document the transparency log names is not had: ";
    assert!(said.contains(why), "{said}");
    g.log(0);
    let (said, running) = start(&url, None).await;
    assert_eq!(running.err(), Some(Some(1)), "{said}");
    assert!(
        said.contains("names no document for this service"),
        "{said}"
    );
}

/// A gateway that is not there yet does not stop the program, which answers nothing until it has
/// read the log.
#[tokio::test]
async fn a_log_not_read_at_the_start_leaves_every_question_here() {
    let g = Gateway::default();
    let url = g.start().await;
    let (said, running) = start(&url, None).await;
    let running = running.unwrap_or_else(|code| panic!("{code:?}: {said}"));
    assert_eq!(running.models().await, [""; 0]);
    let (code, why) = running.refusal("m").await;
    assert_eq!(code, "pins_not_current", "{why}");
    assert!(why.contains("the question was not sent"), "{why}");
    let served = g.0.lock().unwrap();
    assert!(served.asked.iter().all(|(p, _)| p.starts_with("/tlog/")));
}

/// A gateway that says to come back later (HTTP 429 or 503) for the document or for a reference
/// does not stop the program either, which answers nothing until it has them.
#[tokio::test]
async fn a_gateway_that_says_to_come_back_later_leaves_every_question_here() {
    use axum::http::StatusCode;
    for (folder, status) in [
        ("/service-pins/", StatusCode::TOO_MANY_REQUESTS),
        ("/references/", StatusCode::SERVICE_UNAVAILABLE),
    ] {
        let g = Gateway::default();
        let url = g.start().await;
        g.log(1);
        g.publish(1);
        g.0.lock().unwrap().waits = Some((folder, status));
        let (said, running) = start(&url, None).await;
        let running = running.unwrap_or_else(|code| panic!("{code:?}: {said}"));
        let answered = format!("HTTP {}", status.as_u16());
        assert!(said.contains(&answered), "{said}");
        assert_eq!(running.models().await, [""; 0]);
        let (code, why) = running.refusal("m").await;
        assert_eq!(code, "pins_not_current", "{why}");
        assert!(why.contains("the question was not sent"), "{why}");
        let served = g.0.lock().unwrap();
        assert!(served.asked.iter().all(|(p, _)| p.starts_with("/tlog/")));
    }
}
