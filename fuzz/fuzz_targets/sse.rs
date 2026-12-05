//! The strict SSE reader of x0ne's servers (`sse::SseReader`), which the
//! relay and the local client run on the event stream an engine sends them,
//! and the writer of the unpadded events (`sse::Chunks`, `error_event`).
//! The server at the other end of the connection chooses these bytes, and
//! the network cuts them where it likes.
//!
//! The first byte picks the case:
//! - 0: a stream, read whole, in two pieces and in three, cut at the
//!   offsets the next four bytes give;
//! - 1: a text written as a content chunk and as an error event, then read.
//!
//! Held, beyond "no panic": the events read and whether the stream ends on
//! an event boundary do not depend on where it was cut, and a stream is
//! refused or not whatever the cut; what the writer writes of a text up to
//! 10 KiB reads back as one event that holds the text (a longer text is
//! skipped: escaped, it could pass `MAX_LINE_BYTES`).

#![no_main]

use libfuzzer_sys::fuzz_target;
use x0ne_infer::sse::{error_event, Chunks, Data, SseError, SseReader};

type Read = Result<(Vec<Data>, bool), SseError>;

fn read(pieces: &[&[u8]]) -> Read {
    let mut reader = SseReader::new();
    let mut out = Vec::new();
    for p in pieces {
        reader.push(p, &mut out)?;
    }
    Ok((out, reader.at_boundary()))
}

fn one_event(text: &str) -> serde_json::Value {
    match read(&[text.as_bytes()]) {
        Ok((events, true)) if events.len() == 1 => match &events[0] {
            Data::Json(v) => v.clone(),
            Data::Done => panic!("a written event reads as [DONE]"),
        },
        other => panic!("a written event does not read back as one event: {other:?}"),
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&case, rest)) = data.split_first() else {
        return;
    };
    if case % 2 == 0 {
        if rest.len() < 4 {
            return;
        }
        let s = &rest[4..];
        let x = usize::from(u16::from_le_bytes([rest[0], rest[1]])).min(s.len());
        let y = usize::from(u16::from_le_bytes([rest[2], rest[3]])).min(s.len());
        let (x, y) = (x.min(y), x.max(y));
        let whole = read(&[s]);
        let two = read(&[&s[..x], &s[x..]]);
        let three = read(&[&s[..x], &s[x..y], &s[y..]]);
        match (&whole, &two, &three) {
            (Ok(a), Ok(b), Ok(c)) => {
                assert!(a == b && a == c, "an SSE stream reads otherwise when cut elsewhere");
            }
            _ => assert!(
                whole.is_ok() == two.is_ok() && whole.is_ok() == three.is_ok(),
                "an SSE stream is refused or not by where it is cut"
            ),
        }
    } else {
        // A line over MAX_LINE_BYTES is refused by design: a text whose JSON
        // escapes (six bytes a control character) could reach it is skipped.
        let Ok(text) = std::str::from_utf8(rest) else {
            return;
        };
        if text.len() * 6 + 512 > x0ne_infer::sse::MAX_LINE_BYTES {
            return;
        }
        let c = Chunks::new("chatcmpl-fuzz", 1_800_000_000, "m", case & 2 != 0);
        let v = one_event(&c.content(text));
        assert_eq!(
            v["choices"][0]["delta"]["content"].as_str(),
            Some(text),
            "a content chunk reads back as another text"
        );
        let v = one_event(&error_event("fuzz", text));
        assert_eq!(
            v["error"]["message"].as_str(),
            Some(text),
            "an error event reads back as another text"
        );
    }
});
