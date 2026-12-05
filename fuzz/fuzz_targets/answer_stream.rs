//! A streamed sealed answer, as the SDK reads it off the wire
//! (`sealed_stream::PendingStream`): chunked OHTTP, then Binary HTTP of
//! indeterminate length, then SSE and each event's JSON. Whoever carries the
//! stream (the relay, the network) holds the wire bytes; what is inside the
//! encryption is the TD's. The target seals what libFuzzer writes, so the
//! readers under the encryption see chosen bytes too.
//!
//! The first byte picks the case:
//! - 0: a stream the TD's `Framer` writes: a status, then chosen content;
//! - 1: chunks whose plaintext is chosen whole (Binary HTTP included);
//! - 2: case 0's stream, one wire byte changed or the wire cut.
//!
//! Held, beyond "no panic": a stream read in one piece and the same stream
//! cut at the offsets the input picks over its whole length (`cuts`: four
//! bytes, each a fraction of the wire's length in 255ths, 255 its end) give
//! the same deltas and the same end, or are refused both ways; a stream
//! changed or cut on the wire is refused (CVE-2026-48480: a cut stream read
//! as whole).

#![no_main]

use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;
use x0ne_sdk::attest::E2eStream;
use x0ne_sdk::hpke::PrivateKey;
use x0ne_sdk::ohttp::{self, KeyConfig};
use x0ne_sdk::sealed_stream::{Framer, PendingStream, StreamAnswer, FINAL_CHUNK_BYTES};

const CADENCE: E2eStream = E2eStream::DEFAULT;
const NOW: u64 = 1_800_000_000;
const ENDS: u64 = NOW + 3600;
const QUESTION: &[u8] = br#"{"messages":[{"role":"user","content":"x"}],"stream":true}"#;
const STATUS: [u16; 6] = [200, 400, 413, 429, 500, 503];

fn key() -> &'static (PrivateKey, KeyConfig) {
    static K: OnceLock<(PrivateKey, KeyConfig)> = OnceLock::new();
    K.get_or_init(|| {
        let (sk, public_key) = x0ne_sdk::hpke::derive_key_pair(&[7; 32]);
        (
            sk,
            KeyConfig {
                key_id: 1,
                public_key,
            },
        )
    })
}

/// A fresh request's reader, and the stream `plaintexts` sealed as its
/// answer (the last one final).
fn sealed(plaintexts: &[Vec<u8>]) -> (PendingStream, Vec<u8>) {
    let (sk, config) = key();
    let (enc, client) =
        ohttp::encapsulate_chunked_request(config, &[QUESTION], &[9; 32]).expect("sealed");
    let (_, server) = ohttp::decapsulate_chunked_request(sk, 1, &enc, 1 << 20).expect("opened");
    let mut writer = server
        .writer(&[5; ohttp::RESPONSE_NONCE_LEN])
        .expect("writer");
    let (last, rest) = plaintexts.split_last().expect("a final chunk");
    let mut wire = Vec::new();
    for pt in rest {
        wire.extend(writer.chunk(pt).expect("a chunk"));
    }
    wire.extend(writer.last(last).expect("the final chunk"));
    let stream = PendingStream::for_tests(client, CADENCE, [3; 32], QUESTION, NOW, ENDS, None)
        .expect("reader");
    (stream, wire)
}

/// Deltas handed out, and how the stream ended.
type Read = (String, Result<StreamAnswer, String>);

fn read(mut stream: PendingStream, wire: &[u8], cuts: &[usize]) -> Read {
    let mut deltas = String::new();
    let mut at = 0;
    for &cut in cuts.iter().chain([wire.len()].iter()) {
        let cut = cut.clamp(at, wire.len());
        match stream.push(&wire[at..cut]) {
            Ok(ds) => ds.iter().for_each(|d| deltas.push_str(d.unverified_text())),
            Err(e) => return (deltas, Err(e.to_string())),
        }
        at = cut;
    }
    let end = stream
        .finish("00", NOW)
        .map(|(answer, _)| answer)
        .map_err(|e| e.to_string());
    (deltas, end)
}

/// The plaintexts of the stream the TD's `Framer` writes for `content`: a
/// power of two of chunks, 16 at least, as the TD ends one.
fn framed(sel: u8, content: &[u8]) -> Option<Vec<Vec<u8>>> {
    let status = STATUS[usize::from(sel % 6)];
    let json = (status == 200) == (sel & 0x80 != 0);
    let ctype = if json {
        "application/json"
    } else {
        "text/event-stream"
    };
    let mut framer = Framer::new(CADENCE, status, ctype, &[]);
    framer.push(content);
    let mut pts = Vec::new();
    loop {
        let n = pts.len() + 1;
        if n >= 16 && n.is_power_of_two() && framer.fits_last(0) {
            break;
        }
        if pts.len() >= 1023 {
            return None;
        }
        pts.push(framer.chunk().ok()?);
    }
    pts.push(framer.last(b"").ok()?);
    Some(pts)
}

/// Offsets into a wire of `len` bytes, one per byte `x` of `b`:
/// `x * len / 255`, so that a cut reaches any part of the stream, its final
/// chunk included.
fn cuts(b: &[u8], len: usize) -> Vec<usize> {
    let mut c: Vec<usize> = b.iter().map(|&x| usize::from(x) * len / 255).collect();
    c.sort_unstable();
    c
}

fn same_either_way(pts: &[Vec<u8>], cut_bytes: &[u8]) {
    let (stream, wire) = sealed(pts);
    let whole = read(stream, &wire, &[]);
    let (stream, wire) = sealed(pts);
    let cut = read(stream, &wire, &cuts(cut_bytes, wire.len()));
    assert_eq!(
        whole.1.is_ok(),
        cut.1.is_ok(),
        "one stream, two ends: {:?} and {:?}",
        whole.1,
        cut.1
    );
    if whole.1.is_ok() {
        assert_eq!(whole, cut, "one stream, two readings");
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 6 {
        return;
    }
    let (mode, sel, cut_bytes, content) = (data[0], data[1], &data[2..6], &data[6..]);
    match mode % 3 {
        0 => {
            if let Some(pts) = framed(sel, content) {
                same_either_way(&pts, cut_bytes);
            }
        }
        1 => {
            let chunk = CADENCE.chunk_bytes as usize;
            let whole = content.len() / chunk * chunk;
            let mut pts: Vec<Vec<u8>> =
                content[..whole].chunks(chunk).map(<[u8]>::to_vec).collect();
            let mut last = content[whole..].to_vec();
            last.resize(FINAL_CHUNK_BYTES, 0);
            pts.push(last);
            same_either_way(&pts, cut_bytes);
        }
        _ => {
            let Some(pts) = framed(sel, content) else {
                return;
            };
            let (stream, mut wire) = sealed(&pts);
            let at = usize::from(u16::from_le_bytes([cut_bytes[0], cut_bytes[1]])) % wire.len();
            if cut_bytes[2] & 1 == 0 {
                wire.truncate(at);
            } else {
                wire[at] ^= cut_bytes[3] | 1;
            }
            let (_, end) = read(stream, &wire, &cuts(&cut_bytes[2..], wire.len()));
            assert!(
                end.is_err(),
                "a stream changed on the wire is read as whole"
            );
        }
    }
});
