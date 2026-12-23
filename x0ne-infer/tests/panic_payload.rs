//! A program that embeds the server and keeps Rust's own panic report: a
//! panic behind `server::isolate_panics` prints no payload, which may quote
//! the prompt. Outside the crate, on the library as an embedder compiles it.

use std::io::{Read, Write};

const CHILD: &str = "X0NE_PANIC_PAYLOAD_CHILD";
const CANARY: &str = "CANARY-7d20c4aa";

/// SECURITY: the canary a handler panics with reaches neither the caller nor
/// stderr, from the first request on, in a process that installed nothing. A
/// failure: a prompt in the journal of whoever embeds the server. The child
/// is a process of its own: a panic hook is process-wide.
#[test]
fn a_panic_of_an_embedded_server_prints_no_payload() {
    if std::env::var_os(CHILD).is_some() {
        return child();
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_panic_of_an_embedded_server_prints_no_payload",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "{said}");
    assert!(said.contains("child: two panics answered"), "{said}");
    assert!(said.contains("panic at "), "still reported: {said}");
    assert!(!said.contains(CANARY), "{said}");
}

fn child() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let addr = rt.block_on(async {
        let app = axum::Router::new()
            .route("/", axum::routing::get(panics))
            .layer(axum::middleware::from_fn(
                x0ne_infer::server::isolate_panics,
            ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        addr
    });
    for _ in 0..2 {
        let mut tcp = std::net::TcpStream::connect(addr).unwrap();
        tcp.write_all(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
            .unwrap();
        let mut answer = String::new();
        tcp.read_to_string(&mut answer).unwrap();
        assert!(answer.starts_with("HTTP/1.1 500 "), "not a 500");
        assert!(!answer.contains(CANARY), "the caller was shown the payload");
    }
    eprintln!("child: two panics answered");
}

async fn panics() -> &'static str {
    let model = tokio::task::spawn_blocking(|| panic!("cannot serve {CANARY}"));
    match model.await {
        Ok(()) => "answered",
        Err(e) => x0ne_infer::server::rethrow(e),
    }
}
