//! A sealed chat request on `POST /v2/e2e/chat`, as the TD's gateway opens it
//! (`x0ne_sdk::e2e::Gateway`, behind `e2e_gateway::admit`). The gateway's key
//! is public, so whoever reaches the TD chooses the plaintext too: the
//! target seals what libFuzzer writes, to reach Binary HTTP, the chat
//! request's checks, the `Date`, the replay memory and `parse_chat_request`.
//!
//! The first byte picks the case:
//! - 0: the bytes as the wire carries them, whole and chunked;
//! - 1, 2: the bytes as the plaintext, padded, sealed whole (1) or chunked (2);
//! - 3: `POST /v1/chat/completions`, a `Date` and a body, both chosen,
//!   sealed whole and chunked: `!` and eight bytes of Unix time, which the
//!   SDK's own `http_date` writes, then the body; or a `Date` as text, a
//!   0x00, then the body.
//!
//! Held, beyond "no panic": what opens is the body sealed, at a `Date` that
//! writes back to itself; the body is JSON the TD's handler reads. On the
//! TD's path (`open_once`, `open_stream_once`), in cases 1 to 3: the sealed
//! bytes open as they do without the replay memory, the memory holds them,
//! and sent again they are refused as a replay that leaves it as it was.

#![no_main]

use libfuzzer_sys::fuzz_target;
use std::sync::{Mutex, OnceLock};
use x0ne_sdk::bhttp;
use x0ne_sdk::e2e::{self, E2eError, Gateway, Opened, ReplayGuard};
use x0ne_sdk::ohttp::{self, KeyConfig};

/// Fixed: libFuzzer replays a finding byte for byte.
const SEED: [u8; 32] = [7; 32];
const IKM_E: [u8; 32] = [9; 32];

fn gateway() -> &'static (Gateway, KeyConfig) {
    static G: OnceLock<(Gateway, KeyConfig)> = OnceLock::new();
    G.get_or_init(|| {
        let g = Gateway::from_seed(&SEED);
        let config = KeyConfig::parse(&g.key_config()).expect("the gateway's own configuration");
        (g, config)
    })
}

fn padded(inner: &[u8]) -> Option<Vec<u8>> {
    let len = e2e::padded_len(inner.len()).ok()?;
    let mut out = inner.to_vec();
    out.resize(len, 0);
    Some(out)
}

fn seal_whole(inner: &[u8]) -> Vec<u8> {
    let (_, config) = gateway();
    ohttp::encapsulate_request(config, inner, &IKM_E)
        .expect("sealed")
        .0
}

fn seal_chunked(inner: &[u8]) -> Vec<u8> {
    let (_, config) = gateway();
    let chunks: Vec<&[u8]> = inner.chunks(ohttp::MAX_CHUNK_DATA).collect();
    let chunks = if chunks.is_empty() {
        vec![&[][..]]
    } else {
        chunks
    };
    ohttp::encapsulate_chunked_request(config, &chunks, &IKM_E)
        .expect("sealed")
        .0
}

/// What the TD does with an opened request: the replay memory at a clock
/// near its `Date`, then the chat handler's reading of its body.
fn admitted(opened: &Opened, id: [u8; 32], skew: u8) {
    let sent_at = opened.sent_at;
    assert_eq!(
        e2e::parse_http_date(&e2e::http_date(sent_at)),
        Some(sent_at),
        "an admitted Date does not write back to itself"
    );
    let now = match skew % 3 {
        0 => sent_at,
        1 => sent_at.saturating_add(u64::from(skew) * 3),
        _ => sent_at.saturating_sub(u64::from(skew) * 3),
    };
    let mut guard = ReplayGuard::new(e2e::DEFAULT_WINDOW_SECS, 4);
    if guard.admit(id, sent_at, now).is_ok() {
        assert!(
            guard.admit(id, sent_at, now).is_err(),
            "a request is admitted twice"
        );
    }
    let body: serde_json::Value =
        serde_json::from_slice(&opened.body).expect("the gateway checked the body is JSON");
    let _ = x0ne_infer::server::parse_chat_request(body);
}

/// The TD's path on bytes sealed to its key, whole or chunked
/// (`open_once`, `open_stream_once`), on one replay memory at the clock
/// `now`. They authenticate, so the memory holds them whatever is refused
/// after; sent again on either path they are refused as a replay, and that
/// refusal leaves the memory as it was. `opened`: what the plain opening of
/// the same bytes gave, when it opened; at its own `Date` the TD's path
/// opens the same body.
fn opened_once(sealed: &[u8], chunked: bool, opened: Option<&Opened>) {
    let (gw, _) = gateway();
    let replay = Mutex::new(ReplayGuard::default());
    let now = opened.map_or(1_800_000_000, |o| o.sent_at);
    let first = if chunked {
        gw.open_stream_once(sealed, now, &replay).map(|(o, _)| o)
    } else {
        gw.open_once(sealed, now, &replay).map(|(o, _)| o)
    };
    match (opened, &first) {
        (Some(plain), Ok(once)) => {
            assert_eq!(plain.body, once.body, "another body on the TD's path");
            assert_eq!(plain.sent_at, once.sent_at);
        }
        (Some(_), Err(e)) => panic!("opens, and not on the TD's path at its own Date: {e}"),
        (None, Ok(_)) => panic!("opens on the TD's path only"),
        (None, Err(_)) => {}
    }
    assert_eq!(
        replay.lock().unwrap().len(),
        1,
        "authenticated bytes not held"
    );
    for _ in 0..2 {
        assert!(
            matches!(
                gw.open_once(sealed, now, &replay),
                Err(E2eError::Replay(_))
            ),
            "sent again, not refused as a replay"
        );
        assert!(
            matches!(
                gw.open_stream_once(sealed, now, &replay),
                Err(E2eError::Replay(_))
            ),
            "sent again chunked, not refused as a replay"
        );
        assert_eq!(replay.lock().unwrap().len(), 1, "a replay moved the memory");
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };
    let (gw, _) = gateway();
    match mode % 4 {
        0 => {
            if let Ok((o, r)) = gw.open(rest) {
                admitted(&o, r.replay_id(), mode);
            }
            if let Ok((o, r)) = gw.open_stream(rest) {
                admitted(&o, r.replay_id(), mode);
            }
            // The TD's path: the replay memory asked before the decryption.
            let replay = Mutex::new(ReplayGuard::default());
            for now in [1_800_000_000, 1_800_000_000 + u64::from(mode)] {
                let whole = gw.open_once(rest, now, &replay).is_ok();
                let chunked = gw.open_stream_once(rest, now, &replay).is_ok();
                assert!(!(whole && chunked), "one request opened on both paths");
            }
            let held = replay.lock().unwrap().len();
            assert!(gw.open_once(rest, 1_800_000_000, &replay).is_err() || held == 0);
            assert_eq!(replay.lock().unwrap().len(), held, "a replay moved the memory");
        }
        1 | 2 => {
            let Some(inner) = padded(rest) else {
                return;
            };
            if mode % 4 == 1 {
                let sealed = seal_whole(&inner);
                let opened = gw.open(&sealed).ok();
                if let Some((o, r)) = &opened {
                    admitted(o, r.replay_id(), mode);
                }
                opened_once(&sealed, false, opened.as_ref().map(|(o, _)| o));
            } else {
                let sealed = seal_chunked(&inner);
                let opened = gw.open_stream(&sealed).ok();
                if let Some((o, r)) = &opened {
                    admitted(o, r.replay_id(), mode);
                }
                opened_once(&sealed, true, opened.as_ref().map(|(o, _)| o));
            }
        }
        _ => {
            // '!' ‖ 8 bytes of Unix time ‖ body, the time read before any
            // 0x00 is looked for (its bytes hold some); or date ‖ 0x00 ‖ body.
            let (date, body) = match rest {
                [b'!', t @ ..] if t.len() >= 8 => (
                    e2e::http_date(u64::from_le_bytes(t[..8].try_into().unwrap())),
                    &t[8..],
                ),
                _ => {
                    let at = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                    (
                        String::from_utf8_lossy(&rest[..at]).into_owned(),
                        rest.get(at + 1..).unwrap_or_default(),
                    )
                }
            };
            let request = bhttp::Request {
                method: "POST".into(),
                scheme: "https".into(),
                authority: "td".into(),
                path: e2e::CHAT_PATH.into(),
                headers: vec![
                    ("content-type".into(), "application/json".into()),
                    (e2e::SENT_AT_HEADER.into(), date),
                ],
                content: body.to_vec(),
            };
            let unpadded = request.encode(0).len();
            let Ok(len) = e2e::padded_len(unpadded) else {
                return;
            };
            let inner = request.encode(len);
            let (whole, chunked) = (seal_whole(&inner), seal_chunked(&inner));
            let opened = [
                gw.open(&whole).map(|(o, r)| (o, r.replay_id())).ok(),
                gw.open_stream(&chunked)
                    .map(|(o, r)| (o, r.replay_id()))
                    .ok(),
            ];
            for (opened, id) in opened.iter().flatten() {
                assert_eq!(&opened.body[..], body, "another body opened than sealed");
                admitted(opened, *id, mode);
            }
            opened_once(&whole, false, opened[0].as_ref().map(|(o, _)| o));
            opened_once(&chunked, true, opened[1].as_ref().map(|(o, _)| o));
        }
    }
});
