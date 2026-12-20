//! What the relay holds for a chat body that comes in HTTP chunks of one
//! byte: the sixth audit of the relay (2026-12-13, finding 1), measured over
//! the relay's own endpoint (`local_api::start`) and a raw socket, then on
//! the relay's own reading of a body (`local_api::whole`), by this binary's
//! allocator. docs/limitations.md states what a place holds for its body;
//! this test holds the relay within it.
//! One test in this binary, so that no other test allocates while it counts.

use hyper::body::{Bytes, Frame, SizeHint};
use std::alloc::{GlobalAlloc, Layout, System};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use x0ne_infer::local_api::{
    whole, LocalState, Session, MAX_CHAT_REQUEST, SEALED_BUSY_WAIT_AT_MOST, TD_BUSY_WAIT_AT_MOST,
};

/// The system's allocator, with the bytes held now and the most held
/// since [`Held::since`].
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to `System` with the caller's arguments; the
// counters are atomics and allocate nothing. `realloc` is the trait's own,
// through `alloc` and `dealloc`: a block that grows counts for its old and
// its new size while it is copied.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc`, passed on.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let live = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
            MOST.fetch_max(live, Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract for `dealloc`, passed on.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The bytes held when it was taken: what is held now, and the most that
/// was held since, are counted from there.
struct Held(usize);

impl Held {
    fn since() -> Self {
        let now = LIVE.load(Relaxed);
        MOST.store(now, Relaxed);
        Self(now)
    }

    fn now(&self) -> usize {
        LIVE.load(Relaxed).saturating_sub(self.0)
    }

    fn most(&self) -> usize {
        MOST.load(Relaxed).saturating_sub(self.0)
    }

    /// What is held once it is `at_least` and has not changed for 300 ms:
    /// the relay holds the body sent, of `at_least` bytes, and no longer
    /// makes room for it. Panics after 60 s without that.
    async fn settled(&self, at_least: usize) -> usize {
        let (mut last, mut same) = (self.now(), 0);
        for _ in 0..6000 {
            tokio::time::sleep(Duration::from_millis(10)).await;
            let now = self.now();
            if now == last && now >= at_least {
                same += 1;
                if same == 30 {
                    return now;
                }
            } else {
                (last, same) = (now, 0);
            }
        }
        panic!(
            "what the relay holds does not settle in 60 s: {} bytes, of a body of {at_least}",
            self.now()
        );
    }
}

const BEARER: [u8; 32] = [1; 32];

/// The largest read buffer of the HTTP stack for one connection
/// [by reading hyper 1.12.0, `proto::h1::io`: 8192 + 4096 * 100], which the
/// relay's bound leaves out with the connection's other buffers; twice,
/// as the buffer is doubled when it grows.
const HTTP_BUFFERS: usize = 2 * (8192 + 4096 * 100);

/// A verified session over a TD nothing reaches: its session was never
/// established, so that a request sent on fails before any connection.
fn relay() -> (
    Arc<LocalState>,
    tokio::sync::watch::Receiver<Option<(i32, String)>>,
) {
    let id = x0ne_infer::binding::SessionIdentity::generate([21; 32], [22; 32]);
    let report = serde_json::from_value(serde_json::json!({
        "verdict": {}, "environment": "test",
        "session_pubkey_hex": x0ne_infer::cloud_config::hex(id.public_key().as_bytes()),
        "model_name": "m", "model_digest_hex": "ab".repeat(32),
        "tcb_platform": "", "tcb_qe": "", "endorsement_signer": "",
        "endorsement_timestamp_unix": 0, "firmware_svn": 0, "mrtd_hex": "",
        "image_name": "", "image_version": "", "rtmr0_hex": "", "rtmr0_known": null,
        "sections": [], "gpu_count": 0, "reference_path": "",
        "reference_sha256_hex": "", "reference_explicit": false,
        "summary": [], "limitations": [],
    }))
    .expect("a report");
    let document: x0ne_infer::attest_v2::Document = serde_json::from_value(serde_json::json!({
        "schema": "",
        "binding": { "context": "", "session_nonce_hex": "", "session_pubkey_hex": "",
                     "tls_spki_sha256_hex": "", "config_sha256_hex": "" },
        "config_b64": "",
        "tdx": { "quote_b64": "", "ccel_b64": "" },
        "gpu": [],
        "nras": { "overall_token": "", "jwks": {} },
        "model": { "name": "", "digest_hex": "", "files": [] },
        "server": { "version": "", "attested_at_unix": 0, "verdict": {}, "live_tcb": ["", ""] },
    }))
    .expect("a document");
    let tls = x0ne_infer::tls::TlsIdentity::generate("td.test").expect("an identity");
    let client =
        x0ne_infer::remote_verify::TdClient::new(&tls, "127.0.0.1:9", [0; 32]).expect("a client");
    let session = Session {
        client,
        document: Arc::new(document),
        report,
        provider: "test".into(),
        machine_type: "test".into(),
        expires_at_unix: u64::MAX / 2,
        started_at_unix: 0,
        limits: std::sync::OnceLock::new(),
        owner_key_from_client: false,
        e2e: None,
    };
    LocalState::new(
        session,
        &BEARER,
        Arc::new(|| 1_000u64),
        TD_BUSY_WAIT_AT_MOST,
        SEALED_BUSY_WAIT_AT_MOST,
    )
}

/// A body of `left` spaces in parts of `part` bytes that are no
/// allocation of their own, announcing its length or not: what is held as
/// it is read is the reader's.
struct Spaces {
    left: usize,
    part: usize,
    announced: bool,
}

impl hyper::body::Body for Spaces {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        static SPACES: [u8; 4096] = [b' '; 4096];
        if self.left == 0 {
            return Poll::Ready(None);
        }
        let n = self.part.min(self.left).min(SPACES.len());
        self.left -= n;
        Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(&SPACES[..n])))))
    }

    fn size_hint(&self) -> SizeHint {
        if self.announced {
            SizeHint::with_exact(self.left as u64)
        } else {
            SizeHint::default()
        }
    }
}

/// What the runtime may allocate while a body is read, beside it.
const BESIDE: usize = 4096;

/// What the relay wrote on `sock`, read until it holds a whole head, 10 s
/// at most.
async fn answer(sock: &mut tokio::net::TcpStream) -> String {
    let mut got = Vec::new();
    let mut buf = [0u8; 4096];
    let read = async {
        while !got.windows(4).any(|w| w == b"\r\n\r\n") {
            match sock.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => got.extend_from_slice(&buf[..n]),
            }
        }
    };
    let _ = tokio::time::timeout(Duration::from_secs(10), read).await;
    String::from_utf8_lossy(&got).into_owned()
}

/// SECURITY (availability of the relay, its memory; sixth audit, finding 1):
/// a body in HTTP chunks of one byte costs the relay about its bytes.
///
/// Over the relay's endpoint, one connection: a chat request whose body is
/// 1 MiB, spaces, each in a chunk of its own (6 MiB on the wire), and
/// nothing after them yet. Once the relay holds them and makes no more
/// room, it holds the body's bytes and the connection's buffers. The body
/// then ends with a chat in one chunk: it is read whole, judged and sent on
/// (502: no TD here), and the relay held at most half the body's bytes more
/// while its buffer grew.
///
/// Then the relay's own reading, apart from the HTTP stack, of bodies
/// whose parts are no allocation: the same body in parts of one byte is
/// held in exactly its bytes, and in half as much again at most while its
/// buffer is copied to a larger one; a body of 300 000 bytes that announces
/// its length, in parts of 1 000, the same, and never in more than it
/// announces and half of it; a body of 45 bytes more than 1 MiB that
/// announces nothing is held in the next room of its buffer, the route's
/// largest: at most twice its bytes, never more than the route takes; and
/// one of 45 bytes that announces nothing is held in the first room, 8 KiB:
/// more than twice its bytes, which docs/limitations.md said it never was.
///
/// Until 2026-12-13 the route's extractor kept every chunk until the body
/// ended, a descriptor of 32 bytes each and the read buffer it came in: 38
/// times the body's bytes and more, for each of the relay's places (160 at
/// most), where the relay stated that a place holds its body's bytes.
#[test]
fn a_body_in_chunks_of_one_byte_costs_the_relay_about_its_bytes() {
    // Half of the route's largest body, in writes of 4 096 chunks.
    const BODY: usize = MAX_CHAT_REQUEST / 2;
    const AT_ONCE: usize = 4096;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("a runtime");
    runtime.block_on(async {
        let (st, _fatal) = relay();
        let server = x0ne_infer::local_api::start(st, "127.0.0.1:0")
            .await
            .expect("the endpoint");
        let addr = server.listen;
        let bearer = x0ne_infer::cloud_config::hex(&BEARER);
        let head = |method: &str, path: &str, more: &str| {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer \
                 {bearer}\r\n{more}\r\n",
                addr.port()
            )
        };
        // A first request, so that what the endpoint allocates once is not
        // counted with the body.
        let mut first = tokio::net::TcpStream::connect(addr)
            .await
            .expect("connected");
        first
            .write_all(head("GET", "/x0ne/v1/status", "").as_bytes())
            .await
            .expect("sent");
        let status = answer(&mut first).await;
        assert!(status.starts_with("HTTP/1.1 200"), "{status}");
        drop(first);

        let mut sock = tokio::net::TcpStream::connect(addr)
            .await
            .expect("connected");
        let chunked = "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n";
        sock.write_all(head("POST", "/v1/chat/completions", chunked).as_bytes())
            .await
            .expect("sent");
        // BODY bytes in all: spaces, each in a chunk of its own, then a
        // chat in one chunk.
        let chat = br#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let spaces = BODY - chat.len();
        let chunks = b"1\r\n \r\n".repeat(AT_ONCE);
        tokio::time::sleep(Duration::from_millis(100)).await;
        let held = Held::since();
        for _ in 0..spaces / AT_ONCE {
            sock.write_all(&chunks).await.expect("sent");
        }
        sock.write_all(&chunks[..6 * (spaces % AT_ONCE)])
            .await
            .expect("sent");
        let waits = held.settled(BODY).await;
        // Its end, the chat. The relay answers once it has read the body
        // whole: what it held at most while the body came is known then,
        // not before.
        sock.write_all(format!("{:x}\r\n", chat.len()).as_bytes())
            .await
            .expect("sent");
        sock.write_all(chat).await.expect("sent");
        sock.write_all(b"\r\n0\r\n\r\n").await.expect("sent");
        let said = answer(&mut sock).await;
        let most = held.most();
        eprintln!(
            "MEASURE a chat body of {BODY} bytes in chunks of one byte: the relay holds {waits} \
             bytes ({:.2} times) while it waits for its end, {most} at most ({:.2} times)",
            waits as f64 / BODY as f64,
            most as f64 / BODY as f64
        );
        assert!(
            said.starts_with("HTTP/1.1 502"),
            "a body read whole is sent on to the TD, which nothing reaches: {said}"
        );
        assert!(
            waits <= BODY + HTTP_BUFFERS,
            "a body of {BODY} bytes in chunks of one byte, not ended: {waits} bytes held, {:.1} \
             times its bytes",
            waits as f64 / BODY as f64
        );
        assert!(
            most <= BODY + BODY / 2 + HTTP_BUFFERS,
            "a body of {BODY} bytes in chunks of one byte: {most} bytes held at most while it \
             came, {:.1} times its bytes",
            most as f64 / BODY as f64
        );
        drop(sock);
        server.stop().await;

        // The relay's own reading of a body, apart from the HTTP stack.
        for (bytes, part, announced, room) in [
            (BODY, 1, false, BODY),
            (300_000, 1_000, true, 300_000),
            (BODY + 45, 4_096, false, MAX_CHAT_REQUEST),
            (45, 45, false, 8 * 1024),
        ] {
            let body = Spaces {
                left: bytes,
                part,
                announced,
            };
            let held = Held::since();
            let read = whole(body, MAX_CHAT_REQUEST).await.expect("read whole");
            let (holds, most) = (held.now(), held.most());
            eprintln!(
                "MEASURE a body of {bytes} bytes in parts of {part} (announced: {announced}), \
                 read by the relay: held in {holds} bytes, {most} at most"
            );
            assert_eq!(read.len(), bytes);
            assert!(
                holds >= room && holds <= room + BESIDE,
                "{bytes} bytes in parts of {part}: held in {holds}, not in {room}"
            );
            assert!(
                most <= room + room / 2 + BESIDE,
                "{bytes} bytes in parts of {part}: {most} bytes held at most"
            );
            drop(read);
        }
    });
}
