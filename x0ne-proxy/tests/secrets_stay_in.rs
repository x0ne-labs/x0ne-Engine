//! Whatever a gateway writes back, no secret of the caller's reaches stderr or the local client
//! (2026-12-22): the API key whole, its secret half, the local token,
//! in the code, message, type or param of an error, in a field beside them or in a key
//! document, before the sealed request leaves, after it left, and as the binary starts.

use axum::http::{header, StatusCode};
use axum::Router;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use x0ne_proxy::proxy::{
    self, Evidence, Fut, KeyRefusal, KeySource, Opener, Proxy, Relayed, TdKey,
};

const MODEL: &str = "qwen3:0.6b";
/// Letters, digits and `_` only: a word that passes for an error code.
const KEY_SECRET: &str = "s3cr3t_half_s3cr3t_half";
const LOCAL_TOKEN: &str = "l0cal_t0ken_l0cal_t0ken";

fn api_key() -> String {
    format!("x0ne-sk-k1.{KEY_SECRET}")
}

/// What is written back. The gateway holds the bearer; it never gets the local token, which is
/// tried all the same.
fn secrets() -> [(&'static str, String); 3] {
    [
        ("the key whole", api_key()),
        ("its secret half", KEY_SECRET.into()),
        ("the local token", LOCAL_TOKEN.into()),
    ]
}

/// Where an error holds what it writes back.
const PLACES: [&str; 7] = [
    "code", "message", "type", "param", "extra", "beside", "name",
];

/// An OpenAI error with `secret` at `place`.
fn refusal(place: &str, secret: &str) -> Value {
    let mut v = json!({ "error": { "message": "refused", "type": "invalid_request_error",
        "param": null, "code": "invalid_api_key" } });
    match place {
        "extra" => v["error"]["extra"] = json!({ "echo": [secret] }),
        "beside" => v["echo"] = json!(secret),
        "name" => v["error"][secret] = json!(true),
        field => v["error"][field] = json!(secret),
    }
    v
}

/// What the gateway's double answers next, to any request: status, `Retry-After`, body.
type Next = Arc<Mutex<(u16, String, Vec<u8>)>>;

/// A gateway that answers [`Next`] to everything; its address.
async fn gateway(next: Next) -> String {
    let app = Router::new().fallback(move || {
        let (status, retry, body) = next.lock().unwrap().clone();
        let headers = [
            (header::CONTENT_TYPE, "application/json".to_string()),
            (header::RETRY_AFTER, retry),
        ];
        async move { (StatusCode::from_u16(status).unwrap(), headers, body) }
    });
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    url
}

/// What the local client was handed, headers and body: each secret it holds is named in
/// `leaks`, never quoted.
async fn leaks_of(r: reqwest::Response, when: &str, leaks: &mut Vec<String>) {
    let mut got = String::new();
    for (name, value) in r.headers() {
        got.push_str(&format!(
            "{name}: {}\n",
            String::from_utf8_lossy(value.as_bytes())
        ));
    }
    got.push_str(&r.text().await.unwrap());
    for (which, secret) in secrets() {
        if got.contains(&secret) {
            leaks.push(format!("{when}: handed {which}"));
        }
    }
}

fn question() -> Value {
    json!({ "model": MODEL, "messages": [{ "role": "user", "content": "hello" }] })
}

/// A key source that refuses as it is told, else gives a key nothing verified.
struct Keys {
    refusal: Arc<Mutex<Option<KeyRefusal>>>,
}

impl KeySource for Keys {
    fn key<'a>(&'a self, _: &'a str) -> Fut<'a, Result<Box<dyn TdKey>, KeyRefusal>> {
        Box::pin(async move {
            match self.refusal.lock().unwrap().clone() {
                Some(refusal) => Err(refusal),
                None => Ok(Box::new(Key) as Box<dyn TdKey>),
            }
        })
    }
}

struct Key;

impl TdKey for Key {
    fn session_pubkey(&self) -> [u8; 32] {
        [7; 32]
    }
    fn verified(&self) -> Value {
        json!({ "by": "the test" })
    }
    fn evidence(&self) -> Evidence {
        Evidence {
            verified_at_unix: x0ne_proxy::time::now_unix(),
            session_expires_at_unix: u64::MAX,
            gpu_verdict_expires_at_unix: None,
            collateral_expires_at_unix: u64::MAX,
            reuse_expires_at_unix: u64::MAX,
            use_bounds_read: true,
            all_read: true,
        }
    }
    fn seal(&self, _: &[u8], _: &[u8; 32], _: u64) -> Result<(Vec<u8>, Box<dyn Opener>), String> {
        Ok((b"sealed".to_vec(), Box::new(Unopened)))
    }
}

struct Unopened;

impl Opener for Unopened {
    fn open_verified(
        &self,
        _: &[u8],
        _: &str,
        _: u64,
    ) -> Result<(x0ne_sdk::e2e::Answer, Option<x0ne_sdk::receipt::Checked>), String> {
        Err("no answer is opened in this test".into())
    }
}

/// The refusals of one proxy in this process, each secret at each place, before and after its
/// sealed request leaves, then a key document's detail and the usage page. Its lines go to this
/// process's stderr, which the test below reads; what the local client is handed is judged here.
#[tokio::test]
#[ignore = "run by the test below, in a process of its own whose stderr it reads"]
async fn every_refusal_a_gateway_writes_through_a_proxy_of_this_process() {
    x0ne_proxy::say::keep_out(&api_key());
    x0ne_proxy::say::keep_out(LOCAL_TOKEN);
    let next: Next = Arc::new(Mutex::new((402, "1".into(), b"{}".to_vec())));
    let gateway = gateway(next.clone()).await;
    let refused: Arc<Mutex<Option<KeyRefusal>>> = Arc::default();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let p = Arc::new(Proxy {
        gateway,
        api_key: api_key(),
        pins: BTreeMap::from([(MODEL.to_string(), "ab".repeat(32))]),
        keys: Box::new(Keys {
            refusal: refused.clone(),
        }),
        // No key is reused: each request asks the source, which refuses or not as told.
        reuse: proxy::Reuse::new(0),
        http: proxy::gateway_client().unwrap(),
        local_token: Some(LOCAL_TOKEN.into()),
        bound: l.local_addr().unwrap(),
        dev: false,
        retries: proxy::RetryGuard::new(true),
    });
    let base = format!("http://{}/v1", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, proxy::router(p)).await.unwrap() });
    let ask = || {
        reqwest::Client::new()
            .post(format!("{base}/chat/completions"))
            .bearer_auth(LOCAL_TOKEN)
            .json(&question())
            .send()
    };
    let usage = || {
        reqwest::Client::new()
            .get(format!("{base}/usage"))
            .bearer_auth(LOCAL_TOKEN)
            .send()
    };
    let mut leaks = Vec::new();
    for place in PLACES {
        for (which, secret) in secrets() {
            let body = refusal(place, &secret).to_string().into_bytes();
            // Before the sealed request leaves: the key document is not served.
            *refused.lock().unwrap() = Some(KeyRefusal::Gateway(Relayed {
                status: 402,
                retry_after: Some(secret.clone()),
                body: body.clone(),
            }));
            let when = format!("before sending, {which} at {place}");
            leaks_of(ask().await.unwrap(), &when, &mut leaks).await;
            // After it left: the gateway's answer to the sealed request.
            *refused.lock().unwrap() = None;
            *next.lock().unwrap() = (402, secret.clone(), body.clone());
            let when = format!("after sending, {which} at {place}");
            leaks_of(ask().await.unwrap(), &when, &mut leaks).await;
            let when = format!("the usage page refused, {which} at {place}");
            leaks_of(usage().await.unwrap(), &when, &mut leaks).await;
        }
    }
    for (which, secret) in secrets() {
        // A key document that does not read: the verifier's detail quotes what it read.
        *refused.lock().unwrap() = Some(KeyRefusal::Unverified {
            why: "the node's key document is malformed",
            next: None,
            detail: format!(
                "the key document is not JSON within its bound: invalid type: string \
                 \"{secret}\", expected a map"
            ),
        });
        let when = format!("before sending, {which} in a key document's detail");
        leaks_of(ask().await.unwrap(), &when, &mut leaks).await;
        let page = json!({ "month": "2026-12", "lines": [{ "note": secret }] });
        *next.lock().unwrap() = (200, "1".into(), page.to_string().into_bytes());
        let when = format!("the usage page, {which} in a line");
        leaks_of(usage().await.unwrap(), &when, &mut leaks).await;
    }
    assert!(
        leaks.is_empty(),
        "the local client was handed a secret {} times: {leaks:#?}",
        leaks.len()
    );
}

/// `text` with each secret struck out: what a failure of these tests prints.
fn struck(text: &str) -> String {
    let mut text = text.to_string();
    for (which, secret) in secrets() {
        text = text.replace(&secret, &format!("<{which}>"));
    }
    text
}

#[test]
fn whatever_a_gateway_writes_back_no_secret_reaches_stderr_or_the_local_client() {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "every_refusal_a_gateway_writes_through_a_proxy_of_this_process",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    let written: Vec<&str> = secrets()
        .iter()
        .filter(|(_, secret)| err.contains(secret.as_str()))
        .map(|(which, _)| *which)
        .collect();
    // The process ends in failure when its local client was handed a secret: it names each.
    assert!(
        written.is_empty() && out.status.success(),
        "on stderr: {written:?}; the process: {}\n{}",
        out.status,
        struck(&err)
    );
    // The lines were written: a refusal before the sealed request left, one after.
    for line in [
        "not served by the gateway: ",
        "outcome unknown, not resent ref=",
    ] {
        assert!(
            err.contains(line),
            "no line with {line:?}:\n{}",
            struck(&err)
        );
    }
}

/// The binary of a development build, in front of a gateway's double: as it starts and before
/// it sends, on its real key source.
#[cfg(feature = "dev-node")]
mod binary {
    use super::*;
    use std::os::unix::fs::PermissionsExt as _;
    use std::path::Path;
    use std::time::Duration;
    use tokio::io::AsyncBufReadExt as _;

    /// The files of a start under development anchors, in `dir`: the key, the local token, and
    /// pins for a model named `model` (TOML, as written between quotes).
    fn files(dir: &Path, model: &str) -> [String; 3] {
        let write = |name: &str, bytes: &[u8], mode: u32| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(mode)).unwrap();
            p.to_str().unwrap().to_string()
        };
        // An image reference of schema v2, made up, as a development node's is.
        let reference = serde_json::to_vec(&json!({
            "schema": "x0ne-engine/reference/v2",
            "provider": "gcp",
            "tee": "intel-tdx",
            "image": { "name": "x0ne-cvm", "version": "1.0.0", "gcp_image": "x",
                "disk_tar_sha256": "ab".repeat(32), "source": {} },
            "mrtd": { "policy": "gce-launch-endorsement", "root_spki_sha256": "34".repeat(32),
                "ram_gib": { "a3-highgpu-1g": 234 } },
            "rtmr0": { "policy": "gce-endorsed", "events_sha384": { "a3-highgpu-1g": ["firmware:cfv"] } },
            "rtmr1": { "policy": "eventlog", "gpt_event_sha384": "cd".repeat(48),
                "boot_applications_sha384": ["ef".repeat(48)] },
            "rtmr2": { "policy": "eventlog", "events_sha384": { "k": "12".repeat(48) } },
            "rtmr3": { "policy": "zero" },
            "td_attributes": { "debug": false },
        }))
        .unwrap();
        let (signature, tlog_proof) =
            x0ne_proxy::release::sign_under_test_keys(&reference, x0ne_proxy::time::now_unix());
        write("reference.json", &reference, 0o644);
        write("reference.json.sig", &signature, 0o644);
        write("reference.json.tlog-proof", tlog_proof.as_bytes(), 0o644);
        write("root.der", &[1], 0o644);
        write("gce-root.der", &[2], 0o644);
        let pins = format!(
            "[models.\"{model}\"]\ndigest_hex = \"{}\"\nreference_file = \"reference.json\"\n\
             signature_file = \"reference.json.sig\"\ntlog_proof_file = \"reference.json.tlog-proof\"\n\
             machine_type = \"a3-highgpu-1g\"\ndev_root_file = \"root.der\"\n\
             dev_gce_root_file = \"gce-root.der\"\n",
            "ab".repeat(32)
        );
        [
            write("x0ne.key", format!("{}\n", api_key()).as_bytes(), 0o600),
            write("local.token", LOCAL_TOKEN.as_bytes(), 0o600),
            write("pins.toml", pins.as_bytes(), 0o644),
        ]
    }

    /// The binary running, and what it wrote to stderr so far.
    struct Bin {
        child: tokio::process::Child,
        lines: tokio::io::Lines<tokio::io::BufReader<tokio::process::ChildStderr>>,
        said: String,
    }

    impl Bin {
        fn start(gateway: &str, [key, token, pins]: &[String; 3]) -> Bin {
            let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_x0ne-proxy"))
                .args(["--gateway", gateway, "--key-file", key.as_str()])
                .args([
                    "--pins",
                    pins.as_str(),
                    "--local-token-file",
                    token.as_str(),
                ])
                .args(["--listen", "127.0.0.1:0"])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .unwrap();
            let lines = tokio::io::BufReader::new(child.stderr.take().unwrap()).lines();
            Bin {
                child,
                lines,
                said: String::new(),
            }
        }

        /// Reads stderr up to the first line that holds `what`: that line.
        async fn until(&mut self, what: &str) -> String {
            let read = async {
                while let Some(line) = self.lines.next_line().await.unwrap() {
                    self.said.push_str(&line);
                    self.said.push('\n');
                    if line.contains(what) {
                        return line;
                    }
                }
                panic!("the binary ended without {what:?}:\n{}", struck(&self.said));
            };
            tokio::time::timeout(Duration::from_secs(20), read)
                .await
                .unwrap_or_else(|_| panic!("no line with {what:?} in 20 s"))
        }

        /// Stops the binary: all it wrote to stderr.
        async fn end(mut self) -> String {
            self.child.start_kill().unwrap();
            while let Some(line) = self.lines.next_line().await.unwrap() {
                self.said.push_str(&line);
                self.said.push('\n');
            }
            let _ = self.child.wait().await;
            self.said
        }
    }

    /// One start of the binary before a gateway that answers `answer` to everything: its line
    /// on the key asked as it starts, then one question of a local client, refused before
    /// anything is sealed. Each secret found on stderr or handed to the client is named.
    async fn one_start(
        next: &Next,
        gateway: &str,
        answer: (u16, String, Vec<u8>),
        what: &str,
    ) -> Vec<String> {
        *next.lock().unwrap() = answer;
        let dir = tempfile::tempdir().unwrap();
        let mut bin = Bin::start(gateway, &files(dir.path(), MODEL));
        let ready = bin.until("x0ne-proxy: READY http://").await;
        let base = ready.rsplit(' ').next().unwrap().to_string();
        bin.until("ahead of the first request").await;
        let asked = reqwest::Client::new()
            .post(format!("{base}/chat/completions"))
            .bearer_auth(LOCAL_TOKEN)
            .json(&question())
            .send();
        let mut found = Vec::new();
        leaks_of(
            asked.await.unwrap(),
            &format!("the binary before sending, {what}"),
            &mut found,
        )
        .await;
        let err = bin.end().await;
        for (which, secret) in secrets() {
            if err.contains(&secret) {
                found.push(format!("the binary's stderr, {what}: {which} written"));
            }
        }
        found
    }

    #[tokio::test]
    async fn the_binary_writes_no_secret_a_gateway_hands_back_as_it_starts_or_before_it_sends() {
        let next: Next = Arc::new(Mutex::new((402, "1".into(), b"{}".to_vec())));
        let gateway = gateway(next.clone()).await;
        let mut found = Vec::new();
        for place in PLACES {
            for (which, secret) in secrets() {
                let body = refusal(place, &secret).to_string().into_bytes();
                let what = format!("{which} at {place}");
                found.extend(one_start(&next, &gateway, (402, secret.clone(), body), &what).await);
            }
        }
        // Served under a 200, documents that do not read: the verifier says what it found.
        for (which, secret) in secrets() {
            let mut named = json!({ "schema": secret });
            named[secret.as_str()] = json!(1);
            for (shape, body) in [
                ("a string", json!(secret)),
                ("a list", json!([secret])),
                ("a field", named),
            ] {
                let what = format!("{which} as {shape} for a key document");
                let body = body.to_string().into_bytes();
                found.extend(one_start(&next, &gateway, (200, "1".into(), body), &what).await);
            }
        }
        assert!(found.is_empty(), "{} times: {found:#?}", found.len());
    }

    /// 2026-12-22: a model's name is the pins file's, and one with a line break
    /// in it wrote a line of its own in the log.
    #[tokio::test]
    async fn a_model_named_with_a_line_break_writes_no_line_of_its_own() {
        let next: Next = Arc::new(Mutex::new((503, "1".into(), b"{}".to_vec())));
        let gateway = gateway(next.clone()).await;
        let forged = "2026-12-22T00:00:00Z proxy model=forged status=200 sealed, verified";
        let dir = tempfile::tempdir().unwrap();
        let model = format!("qwen3:0.6b\\n{forged}");
        let mut bin = Bin::start(&gateway, &files(dir.path(), &model));
        bin.until("x0ne-proxy: READY http://").await;
        bin.until("ahead of the first request").await;
        let err = bin.end().await;
        assert!(err.contains("model=qwen3:0.6b"), "{err}");
        for line in err.lines() {
            assert!(
                !line.starts_with(forged),
                "a line of the model's own: {err}"
            );
        }
    }
}
