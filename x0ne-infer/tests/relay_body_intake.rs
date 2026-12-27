//! What the relay holds for a chat body that comes in HTTP chunks of one
//! byte: the sixth audit of the relay (2026-12-13, finding 1), measured over
//! the relay's own endpoint (`local_api::start`) and a raw socket, then on
//! the relay's own reading of a body (`local_api::whole`), by this binary's
//! allocator. docs/limitations.md states what a place holds for its body;
//! this test holds the relay within it.
//! Two tests in this binary, never at once ([`ONE_AT_A_TIME`]), so that no
//! other test allocates while one counts: the second is of `host_clock`. The
//! endpoint's tasks run on the runtime's threads: what they hold is counted
//! over the process ([`Held`]). The relay's own reading runs on the thread
//! that asks for it: the first test counts it on that thread alone
//! ([`Here`]), where what another thread frees or takes meanwhile is not its
//! own; the second, on a quiet host, over the process too, where a copy that
//! another thread keeps shows.

use hyper::body::{Bytes, Frame, SizeHint};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use x0ne_infer::local_api::{
    whole, LocalState, Session, BODY_WITHIN, MAX_CHAT_REQUEST, SEALED_BUSY_WAIT_AT_MOST,
    TD_BUSY_WAIT_AT_MOST,
};

/// The system's allocator, with the bytes held now and the most held
/// since [`Held::since`], over the process, and the same of each thread for
/// itself, since [`Here::since`].
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// What this thread took less what it gave back, and the most that was
    /// since [`Here::since`]: below zero for a thread that frees what
    /// another took. A plain value with no destructor: reading it allocates
    /// nothing, and it is there for as long as its thread allocates.
    static HERE: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
}

// SAFETY: every call goes to `System` with the caller's arguments; the
// counters are atomics and a thread's own cell, and allocate nothing.
// `realloc` is the trait's own, through `alloc` and `dealloc`: a block that
// grows counts for its old and its new size while it is copied.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc`, passed on.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let live = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
            MOST.fetch_max(live, Relaxed);
            let _ = HERE.try_with(|here| {
                let (live, most) = here.get();
                let live = live + layout.size().cast_signed();
                here.set((live, most.max(live)));
            });
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract for `dealloc`, passed on.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
        let _ = HERE.try_with(|here| {
            let (live, most) = here.get();
            here.set((live - layout.size().cast_signed(), most));
        });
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

/// What the thread that took it held then, by its own count: what it
/// holds now, and the most it held since, are counted from there, whatever
/// the other threads of the process allocate or free meanwhile. For what
/// one thread reads and keeps by itself, as [`whole`] on the thread that
/// polls it.
struct Here(isize);

impl Here {
    fn since() -> Self {
        HERE.with(|here| {
            let (live, _) = here.get();
            here.set((live, live));
            Self(live)
        })
    }

    fn now(&self) -> usize {
        let (live, _) = HERE.with(Cell::get);
        usize::try_from(live - self.0).unwrap_or(0)
    }

    fn most(&self) -> usize {
        let (_, most) = HERE.with(Cell::get);
        usize::try_from(most - self.0).unwrap_or(0)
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

/// A thread beside the one that reads, which holds a block of
/// [`Aside::BLOCK`] bytes and, each time it is told ([`Aside::moves`]), frees
/// it, or takes one again: what the tasks of the endpoint, once it stopped,
/// still do on the runtime's threads when the host is slow to run them.
/// None of it is the relay's reading of a body, and none of it is counted
/// with it ([`Here`]). Until 2026-12-18 the relay's reading was counted
/// over the process: on a host whose CPUs were all taken, a body of
/// 1 048 576 bytes was found held in 1 045 728 to 1 048 288, the endpoint's
/// threads having freed the rest meanwhile, and the test failed with
/// nothing wrong in the relay (67 runs of 144).
struct Aside {
    turn: Arc<std::sync::Barrier>,
    over: Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Aside {
    /// What the tasks of a stopped endpoint freed late on a loaded host, in
    /// the run that showed it: 1 048 576 bytes read, counted as 1 046 880.
    const BLOCK: usize = 1_696;

    /// The thread, started, holding its block.
    fn holding() -> Self {
        let turn = Arc::new(std::sync::Barrier::new(2));
        let over = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (told, ends) = (turn.clone(), over.clone());
        let thread = std::thread::spawn(move || {
            let mut block = Some(vec![0u8; Self::BLOCK]);
            // Started, its block held: said to the thread that waits for it.
            told.wait();
            loop {
                told.wait();
                if ends.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }
                match block.take() {
                    Some(held) => drop(held),
                    None => block = Some(vec![0u8; Self::BLOCK]),
                }
                told.wait();
            }
        });
        // Nothing of its start is left to allocate once this returns.
        turn.wait();
        Self {
            turn,
            over,
            thread: Some(thread),
        }
    }

    /// The thread frees its block, or takes one again when it has none: done
    /// when this returns. Nothing is allocated on the thread that calls.
    fn moves(&self) {
        self.turn.wait();
        self.turn.wait();
    }
}

impl Drop for Aside {
    fn drop(&mut self) {
        self.over.store(true, std::sync::atomic::Ordering::SeqCst);
        self.turn.wait();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// How long [`answer`] waits for a relay that neither answers nor closes:
/// four times the relay's own bound for a body. Never reached by a relay
/// that ends its requests: a hang then fails the test and does not hold it.
/// Alone on its host ([`bodies`]) the relay is given [`SOON`].
const ANSWERS_WITHIN: Duration = Duration::from_secs(4 * BODY_WITHIN.as_secs());

/// What the relay has to answer a status, and to judge a body once it is
/// whole, on a host it does not share with other tests.
const SOON: Duration = Duration::from_secs(10);

/// What the relay wrote on `sock`, read until it holds a whole head or the
/// relay closes the connection, `within` this time. The relay ends a request
/// by itself: with its answer once it has read the body, however long its
/// host takes to run it, or with the 408 it gives a body not whole
/// [`BODY_WITHIN`] after its head. Until 2026-12-18 this wait ended after
/// 10 s, with nothing read, while the relay still read the body on a host
/// whose CPUs were all taken (4 runs of 144): that bound is held alone now.
async fn answer(sock: &mut tokio::net::TcpStream, within: Duration) -> String {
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
    let ended = tokio::time::timeout(within, read).await;
    assert!(
        ended.is_ok(),
        "the relay neither answered nor closed in {within:?}"
    );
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
/// The relay gives a body [`BODY_WITHIN`] from its head, on its own clock.
/// On a host too slow to give it these chunks in that time the relay cuts
/// the body (408) and nothing is measured: the test fails then, and says
/// so. That bound is the relay's, not the test's: with two busy loops on
/// each CPU and twelve copies of this test at once, the test took 16 s at
/// most, for 3 s on a quiet host; it took a test nicer than four busy loops
/// on each CPU to reach it.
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
/// While each of these is read another thread frees a block it held
/// ([`Aside`]), as the endpoint's tasks do after its stop on a host slow to
/// run them: what the relay's reading holds is its own, counted on the
/// thread that reads ([`Here`]), whatever another thread frees meanwhile.
///
/// Until 2026-12-13 the route's extractor kept every chunk until the body
/// ended, a descriptor of 32 bytes each and the read buffer it came in: 38
/// times the body's bytes and more, for each of the relay's places (160 at
/// most), where the relay stated that a place holds its body's bytes.
#[test]
fn a_body_in_chunks_of_one_byte_costs_the_relay_about_its_bytes() {
    costs_about_its_bytes(false);
}

/// Its module `host_clock` is not at the root of this file: the steps' filter
/// is `::host_clock::`, a module within another.
mod bodies {
    /// The tests of this module held on the host's clock: `make ci` runs them
    /// alone, one at a time, in steps of their own (`test-timing*`,
    /// ci/inside.sh); the steps that run tests at once skip them.
    mod host_clock {
        /// The same bodies with the process to itself: the relay answers a
        /// status, and judges a body once it is whole, in ten seconds
        /// ([`SOON`](crate::SOON)), and what its reading of a body holds is
        /// counted over the process, whatever thread took it. A failure is a
        /// relay that answers late, or a copy of a body of announced length
        /// that another thread than the reading one keeps: the test above
        /// counts over the process a body in chunks only.
        #[test]
        fn a_body_in_chunks_costs_the_process_about_its_bytes_and_is_judged_soon() {
            crate::costs_about_its_bytes(true);
        }
    }
}

/// Held by the test that counts what the process holds.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// What the two tests assert; `alone`, this process runs nothing beside it,
/// on a host whose CPUs are free: the second's bounds then hold too.
fn costs_about_its_bytes(alone: bool) {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // Half of the route's largest body, in writes of 4 096 chunks.
    const BODY: usize = MAX_CHAT_REQUEST / 2;
    const AT_ONCE: usize = 4096;
    let within = if alone { SOON } else { ANSWERS_WITHIN };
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
        let status = answer(&mut first, within).await;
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
        // The relay says nothing before the body's end, unless it cuts the
        // body at its own time (408, `BODY_WITHIN` after the head) and lets
        // go of what it held: a host too slow to give it these chunks in
        // that time cannot hold this test, which says so here.
        let waits = tokio::select! {
            waits = held.settled(BODY) => waits,
            said = answer(&mut sock, ANSWERS_WITHIN) => panic!(
                "the relay answered before the body's end, as it does for a body not whole \
                 {BODY_WITHIN:?} after its head: this host is too slow to give it {} bytes in \
                 chunks of one byte in that time. It answered: {said}",
                6 * spaces
            ),
        };
        // Its end, the chat. The relay answers once it has read the body
        // whole: what it held at most while the body came is known then,
        // not before.
        sock.write_all(format!("{:x}\r\n", chat.len()).as_bytes())
            .await
            .expect("sent");
        sock.write_all(chat).await.expect("sent");
        sock.write_all(b"\r\n0\r\n\r\n").await.expect("sent");
        let said = answer(&mut sock, within).await;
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
    });
    // The endpoint's tasks and the threads that ran them end here: until then
    // they free what they held, late on a host whose CPUs are taken.
    drop(runtime);

    // The relay's own reading of a body, apart from the HTTP stack:
    // counted on this thread, which polls it, while another thread
    // frees what it held; alone, over the process, which has no thread
    // left that allocates or frees beside it.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime");
    runtime.block_on(async {
        let aside = (!alone).then(Aside::holding);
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
            let (process, here) = (Held::since(), Here::since());
            if let Some(aside) = &aside {
                aside.moves();
            }
            let read = whole(body, MAX_CHAT_REQUEST).await.expect("read whole");
            // At least its bytes, on this thread: another that ends may free
            // some of its own meanwhile. If alone, over the process too, and
            // at most over it.
            let own = here.now();
            let (holds, most) = if alone {
                (process.now(), process.most())
            } else {
                (own, here.most())
            };
            eprintln!(
                "MEASURE a body of {bytes} bytes in parts of {part} (announced: {announced}), \
                 read by the relay: held in {holds} bytes, {most} at most"
            );
            assert_eq!(read.len(), bytes);
            assert!(
                own >= room && holds >= room && holds <= room + BESIDE,
                "{bytes} bytes in parts of {part}: held in {holds}, {own} by the thread that reads, \
                 not in {room}"
            );
            assert!(
                most <= room + room / 2 + BESIDE,
                "{bytes} bytes in parts of {part}: {most} bytes held at most"
            );
            drop(read);
            // The other thread holds a block again, before the next count.
            if let Some(aside) = &aside {
                aside.moves();
            }
        }
    });
}
