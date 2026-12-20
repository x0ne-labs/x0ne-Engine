//! A thousand handshakes in a row between the TD's listener and the relay's
//! client, over TCP on the loopback through tokio-rustls, for each key
//! exchange the TD can be told to take (`tls::KeyExchange`): every one
//! finishes, each end having computed its keys with the hybrid group, and at
//! the end the process holds the file descriptors it held after its warm-up
//! and, within the gauge's noise, the memory.
//!
//! One test in this file, on one thread: nothing else in the process opens a
//! descriptor or allocates while it counts. The memory is the C allocator's
//! own account (`malloc_info`: what every arena took from the system, less
//! what it holds free), which sees aws-lc's allocations as it sees Rust's;
//! the gauge is checked first, on a kilobyte lost per round, which it must
//! see.

use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use x0ne_infer::tls::{self, KeyExchange, ServerPin, TlsIdentity, HYBRID_GROUP};

/// Handshakes per mode: 1000, or `X0NE_SOAK_HANDSHAKES` for a longer run
/// (the memory bound stays the one of a thousand).
fn handshakes() -> usize {
    std::env::var("X0NE_SOAK_HANDSHAKES")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n| *n >= 1000)
        .unwrap_or(1000)
}
const WARM_UP: usize = 200;
/// What the memory in use may grow by over the run: a quarter of a kilobyte
/// per handshake of a thousand. Measured on 2026-12-11 (debug build, the CI
/// image, four runs of a thousand): between 0.8 and 24.5 KiB in either mode,
/// reached in the first hundreds of handshakes and flat after; one run of
/// 20000 per mode ended at 38.1 KiB and 0.6 KiB. One hybrid key share kept
/// per handshake would be 1.2 MiB over a thousand.
const MEMORY_NOISE: i64 = 256 * 1024;

/// The file descriptors this process holds (the one that lists them included).
fn descriptors() -> usize {
    std::fs::read_dir("/proc/self/fd").unwrap().count()
}

/// One number of glibc's `malloc_info`, among its totals for all arenas:
/// `<tag type="kind" ... size="N"/>`.
fn total(report: &str, tag: &str, kind: &str) -> i64 {
    let totals = &report[report.rfind("</heap>").expect("an arena")..];
    let start = format!("<{tag} type=\"{kind}\"");
    let line = totals
        .lines()
        .find(|l| l.starts_with(&start))
        .unwrap_or_else(|| panic!("no {start} in:\n{totals}"));
    let size = &line[line.find("size=\"").expect("a size") + 6..];
    size[..size.find('"').unwrap()].parse().expect("a number")
}

/// The bytes the C allocator has in use, all arenas together: what it took
/// from the system (heaps and mapped blocks) less what it holds free.
fn memory_in_use() -> i64 {
    let mut buf: *mut libc::c_char = std::ptr::null_mut();
    let mut len: libc::size_t = 0;
    // SAFETY: open_memstream gives a stream that writes to a buffer it
    // allocates; fclose completes `buf` and `len`, and the buffer is ours to
    // read, then to free.
    let report = unsafe {
        let stream = libc::open_memstream(&mut buf, &mut len);
        assert!(!stream.is_null(), "open_memstream");
        assert_eq!(libc::malloc_info(0, stream), 0, "malloc_info");
        assert_eq!(libc::fclose(stream), 0, "fclose");
        let bytes = std::slice::from_raw_parts(buf.cast::<u8>(), len);
        let report = String::from_utf8_lossy(bytes).into_owned();
        libc::free(buf.cast());
        report
    };
    total(&report, "system", "current") + total(&report, "total", "mmap")
        - total(&report, "total", "fast")
        - total(&report, "total", "rest")
}

/// One connection: handshake, four bytes each way, both ends closed. The
/// group each end computed its keys with: client, server.
async fn one(
    listener: &tokio::net::TcpListener,
    acceptor: &tokio_rustls::TlsAcceptor,
    connector: &tokio_rustls::TlsConnector,
) -> (Option<rustls::NamedGroup>, Option<rustls::NamedGroup>) {
    let addr = listener.local_addr().unwrap();
    let serve = async {
        let (tcp, _) = listener.accept().await.expect("accept");
        // As the TD and the relay set it: without it a close waits 40 ms
        // for the peer's delayed acknowledgement.
        tcp.set_nodelay(true).expect("nodelay");
        let mut tls = acceptor.accept(tcp).await.expect("the TD's handshake");
        let mut buf = [0u8; 4];
        tls.read_exact(&mut buf).await.expect("the relay's bytes");
        tls.write_all(&buf).await.expect("write");
        tls.shutdown().await.expect("close");
        tls::negotiated_group(tls.get_ref().1)
    };
    let ask = async {
        let tcp = tokio::net::TcpStream::connect(addr).await.expect("connect");
        tcp.set_nodelay(true).expect("nodelay");
        let name = rustls::pki_types::ServerName::try_from("x0ne-infer").unwrap();
        let mut tls = connector
            .connect(name, tcp)
            .await
            .expect("the relay's handshake");
        tls.write_all(b"ping").await.expect("write");
        let mut buf = [0u8; 4];
        tls.read_exact(&mut buf).await.expect("the TD's bytes");
        assert_eq!(&buf, b"ping");
        let mut rest = Vec::new();
        tls.read_to_end(&mut rest).await.expect("the TD's close");
        assert!(rest.is_empty());
        tls::negotiated_group(tls.get_ref().1)
    };
    let (server, client) = tokio::join!(serve, ask);
    (client, server)
}

#[test]
fn a_thousand_handshakes_in_each_mode_leak_no_descriptor_and_no_memory() {
    // The gauges, before they are trusted. A descriptor held is one more;
    // a kilobyte lost per round is seen as at least that.
    let before = descriptors();
    let held = std::fs::File::open("/proc/self/status").unwrap();
    assert_eq!(descriptors(), before + 1);
    drop(held);
    assert_eq!(descriptors(), before);
    // A kilobyte lost per round of a thousand: more than the bound allows.
    const LOST: i64 = 1000 * 1024;
    const _: () = assert!(LOST > 2 * MEMORY_NOISE);
    let in_use = memory_in_use();
    for _ in 0..1000 {
        // `black_box`: an allocation nothing reads is one the optimizer may
        // remove, and a release build did: the gauge saw 48 bytes of LOST.
        std::mem::forget(std::hint::black_box(vec![1u8; 1024]));
    }
    let lost = memory_in_use() - in_use;
    assert!(lost >= LOST, "the gauge saw {lost} bytes of {LOST} lost");
    let handshakes = handshakes();

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let td = TlsIdentity::generate("x0ne-infer").unwrap();
        let relay = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
        for mode in [KeyExchange::HybridFirst, KeyExchange::HybridOnly] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let acceptor = tokio_rustls::TlsAcceptor::from(
                tls::server_config_with(&td, relay.spki_sha256(), mode).unwrap(),
            );
            let pin = ServerPin::new();
            let connector = tokio_rustls::TlsConnector::from(Arc::new(
                tls::client_config(&relay, pin.clone()).unwrap(),
            ));
            for _ in 0..WARM_UP {
                one(&listener, &acceptor, &connector).await;
            }
            let (descriptors_before, memory_before) = (descriptors(), memory_in_use());
            let mut series = Vec::new();
            for i in 0..handshakes {
                let groups = one(&listener, &acceptor, &connector).await;
                assert_eq!(
                    groups,
                    (Some(HYBRID_GROUP), Some(HYBRID_GROUP)),
                    "{mode:?}, handshake {i}"
                );
                if (i + 1) % (handshakes / 4) == 0 {
                    series.push(memory_in_use() - memory_before);
                }
            }
            // One certificate check per connection: none was resumed.
            assert_eq!(pin.checks(), (WARM_UP + handshakes) as u64);
            assert_eq!(pin.pinned(), Some(td.spki_sha256()));
            let grown = memory_in_use() - memory_before;
            eprintln!(
                "{mode:?}: {handshakes} handshakes, {} descriptors before and {} after, \
                 memory in use grown by {grown} bytes (at each quarter: {series:?})",
                descriptors_before,
                descriptors()
            );
            assert_eq!(descriptors(), descriptors_before, "{mode:?}: descriptors");
            assert!(
                grown <= MEMORY_NOISE,
                "{mode:?}: memory in use grew by {grown} bytes over {handshakes} handshakes \
                 (at each quarter: {series:?})"
            );
        }
    });
}
