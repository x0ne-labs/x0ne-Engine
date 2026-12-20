//! What one handshake of the attested channel costs, measured between the
//! TD's config and the relay's (`tls::server_config`, `tls::client_config`),
//! as this build makes them. A measurement, not a check: it prints, and
//! asserts only that every handshake finished.
//!
//! ```text
//! cargo test --release -p x0ne-infer --test tls_handshake_cost -- --ignored --nocapture
//! ```
//!
//! `first_use_cost` times what a process pays once, run alone. The two
//! others are runs of `X0NE_HANDSHAKES` handshakes (1000 when unset), each
//! after a warm-up of a tenth as many:
//!
//! - in memory, no socket and no runtime: the two rustls connections hand
//!   each other their flights. The time of one handshake is then the
//!   protocol and its cryptography, both ends together; the sizes are those
//!   of the records each end wrote.
//! - over TCP on the loopback, through tokio-rustls, as the TD's listener and
//!   the relay's client run: connect, handshake, four bytes each way.
//!
//! Each prints one line of JSON: the group the client computed its keys
//! with, the wall time of a handshake (p50, p95, mean, in microseconds), the
//! processor time of the process per handshake (user and system, both ends),
//! and for the first run the sizes in bytes of the ClientHello and
//! ServerHello records and of everything each end sent in one handshake (the
//! hellos have one size; the rest varies by a byte or two with the length of
//! the two ECDSA signatures), and what the process
//! paid once before its warm-up: making the two identities and configs, and
//! its very first handshake.
//!
//! It uses nothing a build before the hybrid key exchange lacks, so the same
//! file measures both sides of that change.

use std::io::{Read as _, Write as _};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use x0ne_infer::tls::{self, ServerPin, TlsIdentity};

fn handshakes() -> usize {
    std::env::var("X0NE_HANDSHAKES")
        .ok()
        .and_then(|n| n.parse().ok())
        .filter(|n| *n >= 10)
        .unwrap_or(1000)
}

/// User and system time this process has used.
fn processor_time() -> Duration {
    // SAFETY: getrusage writes one rusage, which is zeroed plain data.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, &mut usage), 0);
        usage
    };
    let of = |t: libc::timeval| Duration::new(t.tv_sec as u64, t.tv_usec as u32 * 1000);
    of(usage.ru_utime) + of(usage.ru_stime)
}

fn micros(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

/// p50, p95 and mean of `times`, in microseconds.
fn summary(times: &mut [Duration]) -> (f64, f64, f64) {
    times.sort_unstable();
    let at = |q: f64| micros(times[((times.len() - 1) as f64 * q).round() as usize]);
    let mean = micros(times.iter().sum::<Duration>()) / times.len() as f64;
    (at(0.50), at(0.95), mean)
}

/// Gives `bytes` to `conn` as the network would.
fn feed<D>(conn: &mut rustls::ConnectionCommon<D>, mut bytes: &[u8]) {
    while !bytes.is_empty() {
        conn.read_tls(&mut bytes).expect("read");
        conn.process_new_packets().expect("a record the peer wrote");
    }
}

/// What `conn` has to send now.
fn flight<D>(conn: &mut rustls::ConnectionCommon<D>) -> Vec<u8> {
    let mut out = Vec::new();
    while conn.wants_write() {
        conn.write_tls(&mut out).expect("write");
    }
    out
}

/// The length of the first TLS record of `bytes`, header included.
fn first_record(bytes: &[u8]) -> usize {
    5 + u16::from_be_bytes([bytes[3], bytes[4]]) as usize
}

/// The sizes of one handshake in memory.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
struct Sizes {
    client_hello: usize,
    server_hello: usize,
    client_sent: usize,
    server_sent: usize,
}

/// One handshake in memory, then four bytes each way: the group the client
/// computed its keys with, and what each end wrote until both were done.
fn in_memory(
    client: &Arc<rustls::ClientConfig>,
    server: &Arc<rustls::ServerConfig>,
) -> (String, Sizes) {
    let name = rustls::pki_types::ServerName::try_from("x0ne-infer").unwrap();
    let mut c = rustls::ClientConnection::new(client.clone(), name).expect("client");
    let mut s = rustls::ServerConnection::new(server.clone()).expect("server");
    let mut sizes = Sizes {
        client_hello: 0,
        server_hello: 0,
        client_sent: 0,
        server_sent: 0,
    };
    while c.is_handshaking() || s.is_handshaking() {
        let out = flight(&mut c);
        if sizes.client_sent == 0 {
            sizes.client_hello = first_record(&out);
        }
        sizes.client_sent += out.len();
        feed(&mut s, &out);
        let out = flight(&mut s);
        if sizes.server_sent == 0 && !out.is_empty() {
            sizes.server_hello = first_record(&out);
        }
        sizes.server_sent += out.len();
        feed(&mut c, &out);
    }
    c.writer().write_all(b"ping").unwrap();
    feed(&mut s, &flight(&mut c));
    let mut buf = [0u8; 4];
    s.reader().read_exact(&mut buf).unwrap();
    s.writer().write_all(&buf).unwrap();
    feed(&mut c, &flight(&mut s));
    c.reader().read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"ping");
    let group = c
        .negotiated_key_exchange_group()
        .map_or_else(|| "none".to_string(), |g| format!("{:?}", g.name()));
    (group, sizes)
}

fn configs() -> (Arc<rustls::ClientConfig>, Arc<rustls::ServerConfig>) {
    let td = TlsIdentity::generate("x0ne-infer").unwrap();
    let relay = TlsIdentity::generate("x0ne-engine-proxy").unwrap();
    let server = tls::server_config(&td, relay.spki_sha256()).unwrap();
    let client = Arc::new(tls::client_config(&relay, ServerPin::new()).unwrap());
    (client, server)
}

#[test]
#[ignore = "measurement, prints timings"]
fn handshake_cost_in_memory() {
    let n = handshakes();
    // What a process pays once: the two identities and configs, then its
    // very first handshake, with whatever the provider sets up on first use.
    let cold = Instant::now();
    let (client, server) = configs();
    let configs_us = micros(cold.elapsed());
    let cold = Instant::now();
    in_memory(&client, &server);
    let first_us = micros(cold.elapsed());
    for _ in 0..n / 10 {
        in_memory(&client, &server);
    }
    let mut times = Vec::with_capacity(n);
    let (group, sizes) = in_memory(&client, &server);
    let cpu = processor_time();
    let started = Instant::now();
    for _ in 0..n {
        let t = Instant::now();
        let (g, s) = in_memory(&client, &server);
        times.push(t.elapsed());
        assert_eq!(g, group);
        // The two hellos have one size; what follows them varies by a byte
        // or two with the length of each end's ECDSA signature.
        assert_eq!(
            (s.client_hello, s.server_hello),
            (sizes.client_hello, sizes.server_hello),
            "the size of a hello does not vary"
        );
    }
    let wall = started.elapsed();
    let cpu = processor_time().saturating_sub(cpu);
    let (p50, p95, mean) = summary(&mut times);
    println!(
        "{{\"run\": \"in-memory\", \"handshakes\": {n}, \"group\": \"{group}\", \
         \"p50_us\": {p50:.1}, \"p95_us\": {p95:.1}, \"mean_us\": {mean:.1}, \
         \"cpu_us_per_handshake\": {:.1}, \"wall_ms\": {:.1}, \
         \"configs_us\": {configs_us:.1}, \"first_handshake_us\": {first_us:.1}, \
         \"client_hello_bytes\": {}, \"server_hello_bytes\": {}, \
         \"client_sent_bytes\": {}, \"server_sent_bytes\": {}}}",
        micros(cpu) / n as f64,
        wall.as_secs_f64() * 1e3,
        sizes.client_hello,
        sizes.server_hello,
        sizes.client_sent,
        sizes.server_sent,
    );
}

/// What a process pays the first time, in the order it would: the
/// provider's first random bytes and its second, the two identities and
/// configs, the first handshake and the second. One process per run: run it
/// alone (`--exact first_use_cost`).
#[test]
#[ignore = "measurement, prints timings"]
fn first_use_cost() {
    let mut buf = [0u8; 32];
    let t = Instant::now();
    let provider = tls::provider();
    provider.secure_random.fill(&mut buf).expect("random bytes");
    let first_random_us = micros(t.elapsed());
    let t = Instant::now();
    provider.secure_random.fill(&mut buf).expect("random bytes");
    let second_random_us = micros(t.elapsed());
    let t = Instant::now();
    let (client, server) = configs();
    let configs_us = micros(t.elapsed());
    let t = Instant::now();
    let (group, _) = in_memory(&client, &server);
    let first_us = micros(t.elapsed());
    let t = Instant::now();
    in_memory(&client, &server);
    let second_us = micros(t.elapsed());
    println!(
        "{{\"run\": \"first-use\", \"group\": \"{group}\", \
         \"first_random_us\": {first_random_us:.1}, \"second_random_us\": {second_random_us:.1}, \
         \"configs_us\": {configs_us:.1}, \"first_handshake_us\": {first_us:.1}, \
         \"second_handshake_us\": {second_us:.1}}}"
    );
}

/// One connection over TCP: connect, handshake, four bytes each way, close.
async fn over_tcp(
    listener: &tokio::net::TcpListener,
    acceptor: &tokio_rustls::TlsAcceptor,
    connector: &tokio_rustls::TlsConnector,
) -> String {
    let addr = listener.local_addr().unwrap();
    let serve = async {
        let (tcp, _) = listener.accept().await.unwrap();
        tcp.set_nodelay(true).unwrap();
        let mut tls = acceptor.accept(tcp).await.expect("the TD's handshake");
        let mut buf = [0u8; 4];
        tls.read_exact(&mut buf).await.unwrap();
        tls.write_all(&buf).await.unwrap();
        tls.flush().await.unwrap();
    };
    let ask = async {
        let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
        tcp.set_nodelay(true).unwrap();
        let name = rustls::pki_types::ServerName::try_from("x0ne-infer").unwrap();
        let mut tls = connector
            .connect(name, tcp)
            .await
            .expect("the relay's handshake");
        tls.write_all(b"ping").await.unwrap();
        tls.flush().await.unwrap();
        let mut buf = [0u8; 4];
        tls.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, b"ping");
        tls.get_ref()
            .1
            .negotiated_key_exchange_group()
            .map_or_else(|| "none".to_string(), |g| format!("{:?}", g.name()))
    };
    let ((), group) = tokio::join!(serve, ask);
    group
}

#[test]
#[ignore = "measurement, prints timings"]
fn handshake_cost_over_tcp() {
    let n = handshakes();
    let (client, server) = configs();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(server);
        let connector = tokio_rustls::TlsConnector::from(client);
        for _ in 0..n / 10 {
            over_tcp(&listener, &acceptor, &connector).await;
        }
        let group = over_tcp(&listener, &acceptor, &connector).await;
        let mut times = Vec::with_capacity(n);
        let cpu = processor_time();
        let started = Instant::now();
        for _ in 0..n {
            let t = Instant::now();
            let g = over_tcp(&listener, &acceptor, &connector).await;
            times.push(t.elapsed());
            assert_eq!(g, group);
        }
        let wall = started.elapsed();
        let cpu = processor_time().saturating_sub(cpu);
        let (p50, p95, mean) = summary(&mut times);
        println!(
            "{{\"run\": \"tcp-loopback\", \"handshakes\": {n}, \"group\": \"{group}\", \
             \"p50_us\": {p50:.1}, \"p95_us\": {p95:.1}, \"mean_us\": {mean:.1}, \
             \"cpu_us_per_handshake\": {:.1}, \"wall_ms\": {:.1}}}",
            micros(cpu) / n as f64,
            wall.as_secs_f64() * 1e3,
        );
    });
}
