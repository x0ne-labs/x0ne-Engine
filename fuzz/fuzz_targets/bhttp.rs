//! Binary HTTP (RFC 9292) as the SDK and x0ne-ohttp read it out of an
//! opened OHTTP message: known-length requests and responses
//! (`bhttp::Request::decode`, `Response::decode`), the indeterminate-length
//! response of a stream (`bhttp::ResponseReader`), and x0ne-ohttp's inner
//! messages. These bytes are under an AEAD: the peer that holds the key
//! (the TD for an answer, the client for a request) chooses them.
//!
//! The first byte picks the case:
//! - 0: a request; 1: a response;
//! - 2: a streamed response, read whole and cut at the offset the next two
//!   bytes give;
//! - 3: x0ne-ohttp's inner request; 4: its inner response.
//!
//! Held, beyond "no panic": a request or response the SDK decodes reads back
//! the same from what it encodes, and x0ne-ohttp's inner response does once
//! encoded (its inner request is only read); a stream read in one piece and
//! in two gives the same head and content, or is refused both ways.

#![no_main]

use libfuzzer_sys::fuzz_target;
use x0ne_ohttp::message;
use x0ne_sdk::bhttp::{self, BhttpError, Part};

type Read = Result<(Option<(u16, Vec<(String, String)>)>, Vec<u8>), BhttpError>;

fn read(wire: &[u8], cut: usize) -> Read {
    let mut reader = bhttp::ResponseReader::new(1 << 16);
    let (a, b) = wire.split_at(cut.min(wire.len()));
    let mut head = None;
    let mut content = Vec::new();
    for piece in [a, b] {
        for part in reader.push(piece)? {
            match part {
                Part::Head { status, headers } => head = Some((status, headers)),
                Part::Content(bytes) => content.extend(bytes),
            }
        }
    }
    reader.finish()?;
    Ok((head, content))
}

fuzz_target!(|data: &[u8]| {
    let Some((&case, rest)) = data.split_first() else {
        return;
    };
    match case % 5 {
        0 => {
            if let Ok(r) = bhttp::Request::decode(rest) {
                assert_eq!(
                    bhttp::Request::decode(&r.encode(0)),
                    Ok(r),
                    "a request does not read back the same"
                );
            }
        }
        1 => {
            if let Ok(r) = bhttp::Response::decode(rest) {
                assert_eq!(
                    bhttp::Response::decode(&r.encode(0)),
                    Ok(r),
                    "a response does not read back the same"
                );
            }
        }
        2 => {
            if rest.len() < 2 {
                return;
            }
            let cut = usize::from(u16::from_le_bytes([rest[0], rest[1]]));
            let wire = &rest[2..];
            let at_once = read(wire, wire.len());
            let in_two = read(wire, cut);
            assert_eq!(
                at_once.as_ref().ok(),
                in_two.as_ref().ok(),
                "a stream reads otherwise when cut elsewhere"
            );
        }
        3 => {
            if let Ok(d) = message::decode_request(rest) {
                let _ = message::check_fields(&d.request.headers);
                for (k, v) in &d.request.headers {
                    let _ = message::check_header(k, v);
                    let _ = message::is_private_token(v);
                }
            }
        }
        _ => {
            if let Ok(r) = message::decode_response(rest) {
                // Encoding writes field names in lower case: what was
                // encoded once reads back the same from then on.
                let once = message::encode_response(&r).and_then(|b| message::decode_response(&b));
                if let Ok(once) = once {
                    let twice =
                        message::encode_response(&once).and_then(|b| message::decode_response(&b));
                    assert_eq!(
                        twice.as_ref(),
                        Ok(&once),
                        "an inner response does not read back the same"
                    );
                }
            }
        }
    }
});
