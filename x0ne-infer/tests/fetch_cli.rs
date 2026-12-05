//! `x0ne-infer fetch`, the binary: it downloads the model a cloud config names
//! into the store and exits. It collects no evidence and attests nothing, and
//! what it refuses has an exit code of its own.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use x0ne_infer::cloud_config::CloudConfig;

const BIN: &str = env!("CARGO_BIN_EXE_x0ne-infer");

/// A loopback TCP acceptor that counts every connection. With `answer`, it
/// reads the request head and writes `answer`; without, it answers nothing.
fn counting_server(answer: Option<&'static [u8]>) -> (String, Arc<AtomicUsize>, TcpListener) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = hits.clone();
    let acceptor = listener.try_clone().unwrap();
    std::thread::spawn(move || {
        for stream in acceptor.incoming() {
            counter.fetch_add(1, Ordering::SeqCst);
            let Ok(mut s) = stream else { continue };
            let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
            let mut head = Vec::new();
            let mut buf = [0u8; 1024];
            while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                match s.read(&mut buf) {
                    Ok(n) if n > 0 => head.extend_from_slice(&buf[..n]),
                    _ => break,
                }
            }
            if let Some(answer) = answer {
                let _ = s.write_all(answer);
            }
        }
    });
    (endpoint, hits, listener)
}

const NOT_FOUND: &[u8] =
    b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";

/// A cloud config for `model`, written as `cloud_attest_before_pull.rs`
/// writes it; a model the embedded catalog does not know is written unchecked.
fn config_file(dir: &std::path::Path, model: &str) -> std::path::PathBuf {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let config = CloudConfig::new(model, [0xab; 32], [0xcd; 32], now + 3600, "cpu", 443, 64);
    let bytes = match config.to_loaded() {
        Ok(loaded) => loaded.bytes,
        Err(_) => serde_json::to_vec(&config).unwrap(),
    };
    let path = dir.join("config.json");
    std::fs::write(&path, bytes).unwrap();
    path
}

/// `x0ne-infer fetch <args>` to its exit, killed after 60 s: (code, stderr).
fn fetch(args: &[&str]) -> (i32, String) {
    let mut child = Command::new(BIN)
        // cargo sets LD_LIBRARY_PATH for tests; a release x0ne-infer refuses it (73).
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("X0NE_INFER_KEY_HEX")
        .arg("fetch")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let until = Instant::now() + Duration::from_secs(60);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() > until {
            child.kill().unwrap();
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let out = child.wait_with_output().unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn fetch_unknown_model_exits_95() {
    let (endpoint, hits, _keep) = counting_server(None);
    let dir = tempfile::tempdir().unwrap();
    let config = config_file(dir.path(), "no-such:model");
    let store = dir.path().join("models");
    let (code, err) = fetch(&[
        "--cloud-config",
        config.to_str().unwrap(),
        "--model-store",
        store.to_str().unwrap(),
        "--catalog-endpoint",
        &endpoint,
    ]);
    assert_eq!(code, 95, "exit {code}, want 95: {err}");
    assert_eq!(hits.load(Ordering::SeqCst), 0, "the catalog was contacted");
    assert!(!store.exists(), "the store was created");
}

#[test]
fn fetch_tries_the_catalog_and_never_attests() {
    let (endpoint, hits, _keep) = counting_server(Some(NOT_FOUND));
    let dir = tempfile::tempdir().unwrap();
    let config = config_file(dir.path(), "qwen3:0.6b");
    let store = dir.path().join("models");
    let (code, err) = fetch(&[
        "--cloud-config",
        config.to_str().unwrap(),
        "--model-store",
        store.to_str().unwrap(),
        "--catalog-endpoint",
        &endpoint,
    ]);
    assert_ne!(code, 64, "evidence was collected: {err}");
    assert_eq!(code, 96, "exit {code}, want 96: {err}");
    assert!(
        hits.load(Ordering::SeqCst) >= 1,
        "the catalog was not tried"
    );
    assert!(!err.contains("attest"), "stderr: {err}");
}

/// `--help` anywhere on the line prints the help, which holds the fetch
/// line, and exits 0 before any sub-command runs.
#[test]
fn fetch_help_prints_the_fetch_usage_and_exits_0() {
    let out = Command::new(BIN)
        .env_remove("LD_LIBRARY_PATH")
        .args(["fetch", "--help"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let help = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{help}");
    assert!(
        help.contains(
            "x0ne-infer fetch --cloud-config <file> [--model-store <dir>] [--catalog-endpoint <url>]"
        ),
        "{help}"
    );
}

#[test]
fn fetch_refuses_an_unknown_argument_exits_2() {
    let secret = "5ec7".repeat(16);
    let dir = tempfile::tempdir().unwrap();
    let config = config_file(dir.path(), "qwen3:0.6b");
    for args in [
        vec!["--cloud-config", config.to_str().unwrap(), "--listen", "x"],
        vec!["--cloud-config", config.to_str().unwrap(), &secret],
        vec!["--model-store", "/tmp/x"],
        vec!["--cloud-config"],
    ] {
        let (code, err) = fetch(&args);
        assert_eq!(code, 2, "{args:?}: exit {code}, want 2: {err}");
        assert!(!err.contains(&secret), "{args:?}: {err}");
        // The sub-command's own parser, not the server's refusing "fetch".
        assert!(err.starts_with("x0ne-infer fetch: "), "{args:?}: {err}");
    }
}
