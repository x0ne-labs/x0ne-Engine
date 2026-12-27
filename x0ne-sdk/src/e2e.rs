//! The caller-to-TD path: what binds the TD's OHTTP key to its quote, what
//! a question and an answer look like inside the encryption, and the two ends.
//!
//! - [`key_binding`]: the 64 bytes the TD writes into `report_data`, over
//!   its OHTTP key, the caller's nonce, the receipt key and the TD's [`Boot`]
//!   (its boot nonce, its TLS key, its session config's digest);
//!   [`key_binding_gpu`] for a TD that attests GPUs, over their evidence
//!   too, which answers [`gpu_nonce`].
//! - [`Client`]: built only from a [`VerifiedKey`]; seals a chat request,
//!   opens its response and checks the receipt under the attested key.
//! - [`Gateway`]: the TD's end; holds the private key, opens a request,
//!   refuses anything but `POST /v1/chat/completions` with a JSON object body
//!   and one valid `Date`, and seals the answer. [`ReplayGuard`] answers each
//!   request once, inside a time window.
//!
//! A question that asks to stream is sealed as a chunked OHTTP request
//! ([`Client::seal_chat_stream`], [`Gateway::open_stream`]) and answered by
//! a chunked response at the session's cadence ([`crate::sealed_stream`]);
//! one that does not, as one Encapsulated Request, answered whole. Neither
//! path opens the other's requests.
//!
//! Both directions are padded (RFC 9292 §3.8) to [`padded_len`]: a carrier
//! learns the bucket, not the length.

use crate::attest::VerifiedKey;
use crate::bhttp::{self, BhttpError};
use crate::hpke::{self, PrivateKey};
use crate::ohttp::{self, KeyConfig, OhttpError, RESPONSE_NONCE_LEN};
use crate::receipt::{self, Checked};
use crate::sealed_stream::PendingStream;
use sha2::{Digest, Sha256, Sha512};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;
use zeroize::{Zeroize, Zeroizing};

/// Domain of [`key_binding`]: no other x0ne `report_data` starts with it.
/// v2 since 2026-10-30, when the binding took in the TD's [`Boot`]; a quote
/// over v1 binds no session config and is refused.
pub const BINDING_LABEL: &[u8] = b"x0ne-e2e/v2/ohttp-key";
/// Domain of [`key_binding_gpu`]: neither it nor [`BINDING_LABEL`] starts
/// with the other, nor with any other x0ne `report_data` context.
pub const GPU_BINDING_LABEL: &[u8] = b"x0ne-e2e/v2/ohttp-gpu-key";
/// Domain of [`gpu_nonce`], the nonce the TD's GPUs sign their reports over.
pub const GPU_NONCE_LABEL: &[u8] = b"x0ne-e2e/v1/gpu";
/// GPUs a key document may carry evidence for: an a3-highgpu-8g has 8.
pub const MAX_GPUS: usize = 8;
/// The one route the gateway forwards.
pub const CHAT_PATH: &str = "/v1/chat/completions";
/// Smallest padded message; then powers of two.
pub const MIN_PADDED: usize = 4096;
/// Largest message either way, padded: 4 MiB.
pub const MAX_PADDED: usize = 4 * 1024 * 1024;
/// The largest sealed request on the wire: [`MAX_PADDED`] sealed. The
/// gateway's route reads no more; [`Client::seal_chat`] makes no larger.
pub const MAX_SEALED_REQUEST: usize = MAX_PADDED + ohttp::REQUEST_OVERHEAD;
/// The largest chunked request: the same bucket cut in chunks of 16384
/// bytes (draft-08 §3), each non-final one 20 bytes more (a 4-byte length
/// and its tag), the final one 1 byte more (its zero length).
pub const MAX_SEALED_STREAM_REQUEST: usize =
    MAX_SEALED_REQUEST + 1 + (MAX_PADDED / ohttp::MAX_CHUNK_DATA - 1) * (4 + ohttp::CHUNK_TAG);
/// The gateway's key id in its configuration.
pub const KEY_ID: u8 = 1;
/// The header that carries, inside the encryption, when the caller sealed
/// the question: HTTP `Date` (RFC 9458 §6.5.1), IMF-fixdate (RFC 9110 §5.6.7).
pub const SENT_AT_HEADER: &str = "date";
/// How far from the gateway's clock a `Date` may be, either way, by default.
pub const DEFAULT_WINDOW_SECS: u64 = 120;
/// Requests a [`ReplayGuard`] remembers at most, by default.
pub const DEFAULT_REPLAY_CAPACITY: usize = 65_536;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum E2eError {
    #[error("{0}")]
    Ohttp(#[from] OhttpError),
    #[error("binary HTTP: {0}")]
    Bhttp(#[from] BhttpError),
    #[error("message of {0} bytes is larger than the largest bucket ({MAX_PADDED})")]
    TooLarge(usize),
    #[error("message of {len} bytes is not padded to its bucket ({bucket})")]
    NotPadded { len: usize, bucket: usize },
    #[error("refused: {0}")]
    Refused(String),
    #[error("replay: {0}")]
    Replay(String),
    #[error("receipt: {0}")]
    Receipt(String),
    #[error("stream: {0}")]
    Stream(String),
    /// The usage record of a metered stream does not check
    /// ([`crate::usage`]), or is not the one of what the stream came to.
    #[error("usage: {0}")]
    Usage(String),
    /// The key no longer holds: past
    /// [`crate::attest::VerifiedKey::evidence_until_unix`] or within the
    /// session's guard. Nothing is sealed to it; verify a new key. The C ABI
    /// returns it with code [`crate::attest::CODE_KEY_EXPIRED`].
    #[error("key expired: {0}")]
    KeyExpired(String),
}

/// What the TD's boot binding names besides the receipt key (x0ne-infer's
/// `binding::BindingV2`, the `report_data` of its boot quote and, per
/// connection, of the relay's session quotes): the nonce the TD drew at
/// boot, SHA-256 of its TLS key, SHA-256 of its session config's exact bytes
/// (`x0ne-engine/cloud-config/v1`: the model it serves, `expires_at_unix`,
/// the relay's TLS key). Every field is 32 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Boot {
    pub nonce: [u8; 32],
    pub tls_spki_sha256: [u8; 32],
    pub config_sha256: [u8; 32],
}

impl Boot {
    /// boot.nonce ‖ boot.tls_spki_sha256 ‖ boot.config_sha256, fixed width.
    fn feed(&self, h: &mut Sha512) {
        h.update(self.nonce);
        h.update(self.tls_spki_sha256);
        h.update(self.config_sha256);
    }
}

/// SHA-512(label ‖ 0x00 ‖ len(key_config) as u16 ‖ key_config ‖
/// client_nonce ‖ session_public_key ‖ boot.nonce ‖ boot.tls_spki_sha256 ‖
/// boot.config_sha256): the TD's `report_data` for the key document that
/// answers `client_nonce`. The receipt key rides along, so a caller can
/// check receipts with the key the hardware vouched for; the boot binding
/// too, so the caller reads, before sending, the session config this TD
/// serves under, as its quote binds it.
pub fn key_binding(
    key_config: &[u8],
    client_nonce: &[u8; 32],
    session_public_key: &[u8; 32],
    boot: &Boot,
) -> [u8; 64] {
    let len = u16::try_from(key_config.len()).expect("a key configuration is short");
    let mut h = Sha512::new();
    h.update(BINDING_LABEL);
    h.update([0u8]);
    h.update(len.to_be_bytes());
    h.update(key_config);
    h.update(client_nonce);
    h.update(session_public_key);
    boot.feed(&mut h);
    h.finalize().into()
}

/// The 32 bytes the TD's GPUs answer for the key document that answers
/// `client_nonce`: SHA-256(label ‖ 0x00 ‖ len(key_config) as u16 ‖
/// key_config ‖ client_nonce ‖ session_public_key). Anyone can compute it:
/// what ties the GPUs' evidence to the TD is [`key_binding_gpu`], in the quote.
pub fn gpu_nonce(
    key_config: &[u8],
    client_nonce: &[u8; 32],
    session_public_key: &[u8; 32],
) -> [u8; 32] {
    let len = u16::try_from(key_config.len()).expect("a key configuration is short");
    let mut h = Sha256::new();
    h.update(GPU_NONCE_LABEL);
    h.update([0u8]);
    h.update(len.to_be_bytes());
    h.update(key_config);
    h.update(client_nonce);
    h.update(session_public_key);
    h.finalize().into()
}

/// [`key_binding`] for a TD that attests GPUs: SHA-512(label ‖ 0x00 ‖
/// len(key_config) as u16 ‖ key_config ‖ client_nonce ‖ session_public_key ‖
/// boot.nonce ‖ boot.tls_spki_sha256 ‖ boot.config_sha256 ‖
/// count as u64 ‖ for each GPU, in the document's order: len(report) as u64
/// ‖ report ‖ len(certificate chain) as u64 ‖ chain). Each `(report, chain)`
/// is the decoded bytes of one `gpu_evidence_list` entry: the quote binds
/// the very evidence the carrier hands NRAS, and the chain whose leaf
/// serial the NRAS token must name.
pub fn key_binding_gpu(
    key_config: &[u8],
    client_nonce: &[u8; 32],
    session_public_key: &[u8; 32],
    boot: &Boot,
    gpus: &[(&[u8], &[u8])],
) -> [u8; 64] {
    let len = u16::try_from(key_config.len()).expect("a key configuration is short");
    let mut h = Sha512::new();
    h.update(GPU_BINDING_LABEL);
    h.update([0u8]);
    h.update(len.to_be_bytes());
    h.update(key_config);
    h.update(client_nonce);
    h.update(session_public_key);
    boot.feed(&mut h);
    h.update((gpus.len() as u64).to_be_bytes());
    for (report, chain) in gpus {
        h.update((report.len() as u64).to_be_bytes());
        h.update(report);
        h.update((chain.len() as u64).to_be_bytes());
        h.update(chain);
    }
    h.finalize().into()
}

/// The padded length of an `n`-byte message: 4 KiB, then the next power of two.
pub fn padded_len(n: usize) -> Result<usize, E2eError> {
    let bucket = n.max(MIN_PADDED).next_power_of_two();
    if bucket > MAX_PADDED {
        return Err(E2eError::TooLarge(n));
    }
    Ok(bucket)
}

/// A message is exactly its bucket: a shorter or longer one was not padded
/// by this code, and its length says more than the bucket would.
fn check_padded(len: usize) -> Result<(), E2eError> {
    if len != MIN_PADDED && !(len > MIN_PADDED && len.is_power_of_two() && len <= MAX_PADDED) {
        return Err(E2eError::NotPadded {
            len,
            bucket: padded_len(len).unwrap_or(MAX_PADDED),
        });
    }
    Ok(())
}

// ── HTTP dates (RFC 9110 §5.6.7, IMF-fixdate only) ──────────────────────────

const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTHS: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

/// Days since 1970-01-01 of a proleptic Gregorian date (H. Hinnant's
/// `days_from_civil`).
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = i64::from((m + 9) % 12);
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The inverse of [`days_from_civil`].
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        2 if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// `unix` (seconds) as an IMF-fixdate: `Fri, 15 Jan 2027 08:00:00 GMT`.
pub fn http_date(unix: u64) -> String {
    let days = (unix / 86_400) as i64;
    let secs = unix % 86_400;
    let (y, m, d) = civil_from_days(days);
    format!(
        "{}, {d:02} {} {y:04} {:02}:{:02}:{:02} GMT",
        DAYS[((days + 4) % 7) as usize],
        MONTHS[(m - 1) as usize],
        secs / 3600,
        (secs / 60) % 60,
        secs % 60
    )
}

/// An IMF-fixdate, exactly: 29 bytes, the weekday that date falls on, a real
/// day of a real month, 1970 or later, `GMT`. The obsolete RFC 850 and
/// asctime forms are refused: this SDK writes neither.
pub fn parse_http_date(s: &str) -> Option<u64> {
    let b = s.as_bytes();
    if b.len() != 29 || &b[3..5] != b", " || &b[25..] != b" GMT" {
        return None;
    }
    let num = |r: std::ops::Range<usize>| -> Option<u32> {
        let part = &b[r];
        if part.iter().all(u8::is_ascii_digit) {
            std::str::from_utf8(part).ok()?.parse().ok()
        } else {
            None
        }
    };
    let sep = |i: usize, c: u8| b[i] == c;
    if !(sep(7, b' ') && sep(11, b' ') && sep(16, b' ') && sep(19, b':') && sep(22, b':')) {
        return None;
    }
    let weekday = DAYS.iter().position(|d| d.as_bytes() == &b[..3])?;
    let day = num(5..7)?;
    let month = MONTHS.iter().position(|m| m.as_bytes() == &b[8..11])? as u32 + 1;
    let year = i64::from(num(12..16)?);
    let (hour, min, sec) = (num(17..19)?, num(20..22)?, num(23..25)?);
    if year < 1970
        || day == 0
        || day > days_in_month(year, month)
        || hour > 23
        || min > 59
        || sec > 59
    {
        return None;
    }
    let days = days_from_civil(year, month, day);
    if ((days + 4) % 7) as usize != weekday {
        return None;
    }
    Some(days as u64 * 86_400 + u64::from(hour) * 3600 + u64::from(min) * 60 + u64::from(sec))
}

/// Both ends' rule: one JSON object whose `stream` is `streamed`: `true` on
/// the chunked path, absent or `false` on the whole one. Every string in it
/// is text: a lone surrogate (`\ud800`), which the grammar allows and the
/// TD's chat cannot read, is refused here, by the caller before sending and
/// by the gateway at opening. No object in it names a key twice. A refusal
/// leaves the TD in clear: it names no byte of the body.
fn check_chat_body(body: &[u8], streamed: bool) -> Result<(), E2eError> {
    let object = body.iter().find(|c| !c.is_ascii_whitespace()) == Some(&b'{');
    // One pass, `ChatBody`: every string decoded, as the TD's chat handler
    // does, and none kept or quoted, a key given twice refused before its
    // value is read (a body may seal a batch secret).
    let parsed = serde_json::from_slice::<ChatBody>(body)
        .ok()
        .filter(|_| object);
    match parsed {
        None => Err(E2eError::Refused(
            "the body is not one JSON object with a boolean stream".into(),
        )),
        Some(ChatBody { stream: Some(true) }) if !streamed => Err(E2eError::Refused(
            "stream: true is sealed as a chunked request (seal_chat_stream)".into(),
        )),
        Some(ChatBody {
            stream: None | Some(false),
        }) if streamed => Err(E2eError::Refused(
            "a chunked request asks to stream: stream must be true".into(),
        )),
        Some(_) => Ok(()),
    }
}

/// What `body` asks of the decoding, read as the TD reads it; else why not
/// (the TD refuses such a body, so no 200 is checked against it).
pub(crate) fn asked_of(body: &[u8]) -> Result<crate::decoding::Asked, String> {
    serde_json::from_slice::<Wiped>(body)
        .map_err(|e| e.to_string())
        .and_then(|v| crate::decoding::Asked::from_body(&v.0))
}

/// Any JSON value, every string in it decoded (a lone surrogate fails, as
/// with `serde_json::Value`), and none of it kept: a string the parser can
/// lend (one with no escape) is not copied at all.
struct Text;

impl<'de> serde::Deserialize<'de> for Text {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(TextVisitor)
    }
}

struct TextVisitor;

impl<'de> serde::de::Visitor<'de> for TextVisitor {
    type Value = Text;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON value")
    }
    fn visit_bool<E>(self, _: bool) -> Result<Text, E> {
        Ok(Text)
    }
    fn visit_i64<E>(self, _: i64) -> Result<Text, E> {
        Ok(Text)
    }
    fn visit_u64<E>(self, _: u64) -> Result<Text, E> {
        Ok(Text)
    }
    fn visit_f64<E>(self, _: f64) -> Result<Text, E> {
        Ok(Text)
    }
    fn visit_str<E>(self, _: &str) -> Result<Text, E> {
        Ok(Text)
    }
    fn visit_unit<E>(self) -> Result<Text, E> {
        Ok(Text)
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Text, A::Error> {
        while seq.next_element::<Text>()?.is_some() {}
        Ok(Text)
    }
    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Text, A::Error> {
        let mut keys = Keys::default();
        while let Some(key) = map.next_key::<Key<'de>>()? {
            keys.first(key)?;
            map.next_value::<Text>()?;
        }
        Ok(Text)
    }
}

/// What every failed parse of a body says: none of the body.
const NOT_ONE_OBJECT: &str = "not one JSON object of text, each key once, a boolean stream";

/// A chat body's top: one JSON object, its `stream` a boolean or `null`
/// if it has one, every other value [`Text`], no key twice.
struct ChatBody {
    stream: Option<bool>,
}

impl<'de> serde::Deserialize<'de> for ChatBody {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Top;
        impl<'de> serde::de::Visitor<'de> for Top {
            type Value = ChatBody;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<ChatBody, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<ChatBody, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<ChatBody, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<ChatBody, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<ChatBody, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<ChatBody, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, _: A) -> Result<ChatBody, A::Error> {
                Err(serde::de::Error::custom(NOT_ONE_OBJECT))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<ChatBody, A::Error> {
                let mut keys = Keys::default();
                let mut stream = None;
                while let Some(key) = map.next_key::<Key<'de>>()? {
                    let (is_stream, is_x0ne) = (key.text() == "stream", key.text() == "x0ne");
                    keys.first(key)?;
                    if is_stream {
                        stream = map.next_value::<Stream>()?.0;
                    } else if is_x0ne {
                        map.next_value::<X0ne>()?;
                    } else {
                        map.next_value::<Text>()?;
                    }
                }
                Ok(ChatBody { stream })
            }
        }
        d.deserialize_any(Top)
    }
}

/// A chat body's `stream`: a boolean, or `null` (none); any other value
/// fails the parse with a message that quotes none of it.
struct Stream(Option<bool>);

impl<'de> serde::Deserialize<'de> for Stream {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> serde::de::Visitor<'de> for Read {
            type Value = Stream;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a boolean")
            }
            fn visit_bool<E: serde::de::Error>(self, b: bool) -> Result<Stream, E> {
                Ok(Stream(Some(b)))
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<Stream, E> {
                Ok(Stream(None))
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Stream, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Stream, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Stream, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Stream, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, _: A) -> Result<Stream, A::Error> {
                Err(serde::de::Error::custom(NOT_ONE_OBJECT))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, _: A) -> Result<Stream, A::Error> {
                Err(serde::de::Error::custom(NOT_ONE_OBJECT))
            }
        }
        d.deserialize_any(Read)
    }
}

/// A chat body's `x0ne` options, as [`Text`], but for `batch_secret` when
/// they are an object that names it: [`SecretText`].
struct X0ne;

impl<'de> serde::Deserialize<'de> for X0ne {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> serde::de::Visitor<'de> for Read {
            type Value = X0ne;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON value")
            }
            fn visit_bool<E>(self, _: bool) -> Result<X0ne, E> {
                Ok(X0ne)
            }
            fn visit_i64<E>(self, _: i64) -> Result<X0ne, E> {
                Ok(X0ne)
            }
            fn visit_u64<E>(self, _: u64) -> Result<X0ne, E> {
                Ok(X0ne)
            }
            fn visit_f64<E>(self, _: f64) -> Result<X0ne, E> {
                Ok(X0ne)
            }
            fn visit_str<E>(self, _: &str) -> Result<X0ne, E> {
                Ok(X0ne)
            }
            fn visit_unit<E>(self) -> Result<X0ne, E> {
                Ok(X0ne)
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, seq: A) -> Result<X0ne, A::Error> {
                TextVisitor.visit_seq(seq).map(|Text| X0ne)
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<X0ne, A::Error> {
                let mut keys = Keys::default();
                while let Some(key) = map.next_key::<Key<'de>>()? {
                    let is_secret = key.text() == BATCH_SECRET_FIELD;
                    keys.first(key)?;
                    if is_secret {
                        map.next_value::<SecretText>()?;
                    } else {
                        map.next_value::<Text>()?;
                    }
                }
                Ok(X0ne)
            }
        }
        d.deserialize_any(Read)
    }
}

/// SECURITY: `x0ne.batch_secret` as a sealed body may carry
/// it: a string of exactly 64 hex digits, read and kept nowhere. Any other
/// shape (an array or an object, which could hold the secret's text in
/// values the TD would read, a number, a boolean, `null`, another length or
/// alphabet) fails the parse with a message that quotes none of it, before
/// the TD reads the body.
struct SecretText;

impl<'de> serde::Deserialize<'de> for SecretText {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> serde::de::Visitor<'de> for Read {
            type Value = SecretText;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("64 hex digits")
            }
            fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<SecretText, E> {
                if text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit()) {
                    Ok(SecretText)
                } else {
                    Err(E::custom(NOT_ONE_OBJECT))
                }
            }
            fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<SecretText, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<SecretText, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<SecretText, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<SecretText, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_unit<E: serde::de::Error>(self) -> Result<SecretText, E> {
                Err(E::custom(NOT_ONE_OBJECT))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, _: A) -> Result<SecretText, A::Error> {
                Err(serde::de::Error::custom(NOT_ONE_OBJECT))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, _: A) -> Result<SecretText, A::Error> {
                Err(serde::de::Error::custom(NOT_ONE_OBJECT))
            }
        }
        d.deserialize_any(Read)
    }
}

/// A key as read: lent by the input where the parser can (no escape), else
/// copied into memory wiped as it drops.
enum Key<'de> {
    Lent(&'de str),
    Copied(Zeroizing<String>),
}

impl Key<'_> {
    fn text(&self) -> &str {
        match self {
            Self::Lent(text) => text,
            Self::Copied(text) => text,
        }
    }
}

impl PartialEq for Key<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.text() == other.text()
    }
}

impl Eq for Key<'_> {}

impl std::hash::Hash for Key<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.text().hash(state);
    }
}

impl<'de> serde::Deserialize<'de> for Key<'de> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> serde::de::Visitor<'de> for Read {
            type Value = Key<'de>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a key")
            }
            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                text: &'de str,
            ) -> Result<Key<'de>, E> {
                Ok(Key::Lent(text))
            }
            fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<Key<'de>, E> {
                Ok(Key::Copied(Zeroizing::new(text.to_owned())))
            }
        }
        d.deserialize_str(Read)
    }
}

/// The keys of one object read so far.
#[derive(Default)]
struct Keys<'de>(std::collections::HashSet<Key<'de>>);

impl<'de> Keys<'de> {
    /// `key`, an error when the object named it already: the error quotes
    /// none of it.
    fn first<E: serde::de::Error>(&mut self, key: Key<'de>) -> Result<(), E> {
        if self.0.insert(key) {
            Ok(())
        } else {
            Err(E::custom(NOT_ONE_OBJECT))
        }
    }
}

/// A JSON value whose strings, keys included, are wiped as it drops, and
/// as it is read: a read that fails wipes what it had read. What the parser
/// copies of a string with escapes into its own scratch is not.
pub(crate) struct Wiped(pub(crate) serde_json::Value);

impl Drop for Wiped {
    fn drop(&mut self) {
        wipe(&mut self.0);
    }
}

/// Every string of `value`, keys included, wiped.
fn wipe(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::String(s) => s.zeroize(),
        serde_json::Value::Array(items) => items.iter_mut().for_each(wipe),
        serde_json::Value::Object(map) => {
            for (mut key, mut item) in std::mem::take(map) {
                key.zeroize();
                wipe(&mut item);
            }
        }
        _ => {}
    }
}

impl<'de> serde::Deserialize<'de> for Wiped {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(WipedVisitor)
    }
}

struct WipedVisitor;

impl<'de> serde::de::Visitor<'de> for WipedVisitor {
    type Value = Wiped;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON value")
    }
    fn visit_bool<E>(self, b: bool) -> Result<Wiped, E> {
        Ok(Wiped(serde_json::Value::Bool(b)))
    }
    fn visit_i64<E>(self, n: i64) -> Result<Wiped, E> {
        Ok(Wiped(n.into()))
    }
    fn visit_u64<E>(self, n: u64) -> Result<Wiped, E> {
        Ok(Wiped(n.into()))
    }
    fn visit_f64<E>(self, n: f64) -> Result<Wiped, E> {
        Ok(Wiped(
            serde_json::Number::from_f64(n).map_or(serde_json::Value::Null, Into::into),
        ))
    }
    fn visit_str<E>(self, s: &str) -> Result<Wiped, E> {
        Ok(Wiped(serde_json::Value::String(s.to_owned())))
    }
    fn visit_unit<E>(self) -> Result<Wiped, E> {
        Ok(Wiped(serde_json::Value::Null))
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Wiped, A::Error> {
        let mut out = Wiped(serde_json::Value::Array(Vec::new()));
        while let Some(mut item) = seq.next_element::<Wiped>()? {
            if let serde_json::Value::Array(items) = &mut out.0 {
                items.push(std::mem::take(&mut item.0));
            }
        }
        Ok(out)
    }
    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Wiped, A::Error> {
        let mut out = Wiped(serde_json::Value::Object(serde_json::Map::new()));
        while let Some(mut key) = map.next_key::<Wiped>()? {
            let mut item = map.next_value::<Wiped>()?;
            let (serde_json::Value::String(name), serde_json::Value::Object(entries)) =
                (&mut key.0, &mut out.0)
            else {
                continue;
            };
            // A key given twice is refused: `key` and `item` are wiped as
            // they go, the refusal quotes neither.
            if entries.contains_key(name.as_str()) {
                return Err(serde::de::Error::custom(NOT_ONE_OBJECT));
            }
            entries.insert(std::mem::take(name), std::mem::take(&mut item.0));
        }
        Ok(out)
    }
}

/// `value` written once into wiped memory of its exact size: no copy left
/// behind by a buffer that grows.
pub(crate) fn to_vec_wiped(value: &serde_json::Value) -> serde_json::Result<Zeroizing<Vec<u8>>> {
    let mut counted = Counted(0);
    serde_json::to_writer(&mut counted, value)?;
    let mut out = Zeroizing::new(Vec::with_capacity(counted.0));
    serde_json::to_writer(&mut *out, value)?;
    Ok(out)
}

fn json_headers() -> Vec<(String, String)> {
    vec![("content-type".into(), "application/json".into())]
}

/// The Binary HTTP chat request for `body` (JSON), sealed at `sent_at`
/// (Unix seconds, the caller's clock), padded.
pub fn chat_request(body: &[u8], sent_at: u64) -> Result<Vec<u8>, E2eError> {
    let mut headers = json_headers();
    headers.push((SENT_AT_HEADER.into(), http_date(sent_at)));
    let mut req = bhttp::Request {
        method: "POST".into(),
        scheme: "https".into(),
        authority: String::new(),
        path: CHAT_PATH.into(),
        headers,
        content: body.to_vec(),
    };
    // The copies of the body made here are wiped as they go: it holds the
    // question, and the caller's batch secret when it has one.
    let unpadded = Zeroizing::new(req.encode(0)).len();
    let encoded = padded_len(unpadded).map(|len| req.encode(len));
    req.content.zeroize();
    encoded
}

/// The Binary HTTP response for (`status`, JSON `body`), padded.
pub fn chat_response(status: u16, body: &[u8]) -> Result<Vec<u8>, E2eError> {
    let resp = bhttp::Response {
        status,
        headers: json_headers(),
        content: body.to_vec(),
    };
    let unpadded = resp.encode(0).len();
    Ok(resp.encode(padded_len(unpadded)?))
}

// ── The caller's end ─────────────────────────────────────────────────────────

/// The field of a chat request's `x0ne` options that carries a client
/// session's batch secret, inside the sealed request (x0ne-infer's
/// `batch_secret::FIELD`).
pub const BATCH_SECRET_FIELD: &str = "batch_secret";

/// The field of a chat request's `x0ne` options that carries the usage
/// reference its receipt signs, inside the sealed request.
pub const REFERENCE_FIELD: &str = "reference";

/// SECURITY: the batch secret of one client session, 32 bytes its caller drew
/// from its system's random source for that session (in a page,
/// `crypto.getRandomValues`; this crate never draws). A TD whose session
/// config names the scope `sealed_caller` puts in one step only the requests
/// that carry one secret, keyed under a key of its boot: the requests of one
/// session may share steps, and those of a caller who does not hold the secret
/// never join them. Under the scope `across_callers` they may join them, and
/// one secret holds a quarter of the lanes at most. Held in memory wiped as it
/// drops; no `Debug`, no `Clone`, no accessor: it leaves this crate only
/// inside the requests [`Client::seal_chat`] and [`Client::seal_chat_stream`]
/// seal to such a TD, and is written in no error. Another session draws
/// another.
pub struct BatchSecret(Zeroizing<[u8; 32]>);

impl BatchSecret {
    /// The secret of `drawn`. 32 zero bytes are not taken: a source that
    /// drew nothing (the TD would serve their requests alone anyway).
    pub fn new(drawn: Zeroizing<[u8; 32]>) -> Result<Self, E2eError> {
        if drawn.iter().all(|&b| b == 0) {
            return Err(E2eError::Refused(
                "batch secret: 32 zero bytes, not drawn from a random source".into(),
            ));
        }
        Ok(Self(drawn))
    }

    /// Its 64 lowercase hex digits, in memory wiped as it drops.
    fn hex(&self) -> Zeroizing<String> {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        let mut out = Zeroizing::new(String::with_capacity(64));
        for b in self.0.iter() {
            out.push(char::from(DIGITS[usize::from(b >> 4)]));
            out.push(char::from(DIGITS[usize::from(b & 0x0f)]));
        }
        out
    }
}

/// Seals to a key [`crate::attest::verify_key`] accepted, and to no other.
pub struct Client {
    key: VerifiedKey,
    /// This client session's batch secret ([`Self::with_batch_secret`]).
    batch_secret: Option<BatchSecret>,
}

/// One request in flight: opens its own response and no other, and checks
/// its receipt under the key the quote bound.
pub struct Pending {
    response: ohttp::ClientResponse,
    session_pubkey: [u8; 32],
    /// The key's TCB verdict when its policy is `strict`: every receipt is
    /// held to it, as a strict relay holds them.
    strict_tcb: Option<crate::tcb_disclosure::TcbDisclosure>,
    /// The decoding the body asked for, which the receipt must sign; the
    /// reason, for a body the TD will refuse (no 200 is checked against it).
    /// The body itself is not kept: it holds the prompt.
    asked: Result<crate::decoding::Asked, String>,
    /// The key's `batches_across_callers`: what the receipt must sign.
    across: bool,
}

/// What came back, decrypted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    pub status: u16,
    pub body: Vec<u8>,
}

/// SECURITY: the chat body a [`Client`] puts inside the
/// encryption: the caller's JSON object `body`, which may not name
/// `x0ne.batch_secret` itself, with `secret` (64 lowercase hex digits)
/// added under that name when there is one; without, the caller's bytes as
/// they are. Every copy made of the body and of the secret on the way is
/// wiped as it drops, whatever the outcome; what the caller holds is the
/// caller's.
pub fn sealed_body(
    body: &[u8],
    secret: Option<&BatchSecret>,
) -> Result<Zeroizing<Vec<u8>>, E2eError> {
    let not_an_object =
        || E2eError::Refused("the body is not one JSON object with a boolean stream".into());
    let mut value = serde_json::from_slice::<Wiped>(body).map_err(|_| not_an_object())?;
    let Some(object) = value.0.as_object_mut() else {
        return Err(not_an_object());
    };
    if object
        .get("x0ne")
        .and_then(serde_json::Value::as_object)
        .is_some_and(|options| options.contains_key(BATCH_SECRET_FIELD))
    {
        return Err(E2eError::Refused(format!(
            "the body names x0ne.{BATCH_SECRET_FIELD}: a client puts its session's own, or none"
        )));
    }
    let Some(secret) = secret else {
        return Ok(Zeroizing::new(body.to_vec()));
    };
    let options = object
        .entry("x0ne")
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
    let Some(options) = options.as_object_mut() else {
        return Err(E2eError::Refused(
            "x0ne is not an object: the batch secret has no place".into(),
        ));
    };
    let text = std::mem::take(&mut *secret.hex());
    options.insert(BATCH_SECRET_FIELD.into(), serde_json::Value::String(text));
    // `value` wipes the secret's text with the rest as it drops.
    to_vec_wiped(&value.0).map_err(|e| E2eError::Refused(format!("the body: {e}")))
}

/// SECURITY: the chat body of a metered stream: the caller's JSON object
/// `body` with `reference` as its `x0ne.reference` (64 lowercase hex
/// digits), inside the encryption, where no carrier changes it: the TD
/// refuses a request whose carrier sends another. A body that names that
/// one already is kept as it is; one that names another, or anything else
/// there, is refused. Every copy made of the body is wiped as it drops.
pub fn referenced_body(body: &[u8], reference: &[u8; 32]) -> Result<Zeroizing<Vec<u8>>, E2eError> {
    let refused = |m: &str| E2eError::Refused(m.into());
    let mut value = serde_json::from_slice::<Wiped>(body)
        .map_err(|_| refused("the body is not one JSON object with a boolean stream"))?;
    let object = value
        .0
        .as_object_mut()
        .ok_or_else(|| refused("the body is not one JSON object with a boolean stream"))?;
    let options = object
        .entry("x0ne")
        .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()))
        .as_object_mut()
        .ok_or_else(|| refused("x0ne is not an object: the usage reference has no place"))?;
    let hex: String = reference.iter().map(|b| format!("{b:02x}")).collect();
    match options.get(REFERENCE_FIELD) {
        None => {
            options.insert(REFERENCE_FIELD.into(), hex.into());
            to_vec_wiped(&value.0).map_err(|e| E2eError::Refused(format!("the body: {e}")))
        }
        Some(named) if named.as_str() == Some(hex.as_str()) => Ok(Zeroizing::new(body.to_vec())),
        Some(_) => Err(refused(
            "the body names another x0ne.reference than the one its stream is sealed for",
        )),
    }
}

/// A writer that counts what it is given and keeps none of it.
struct Counted(usize);

impl std::io::Write for Counted {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Client {
    /// A client session with no batch secret: each request it seals to a
    /// TD of the scope `sealed_caller` is served alone; one of the scope
    /// `across_callers` answers it 400.
    pub fn new(key: VerifiedKey) -> Self {
        Self {
            key,
            batch_secret: None,
        }
    }

    /// SECURITY: a client session with its batch secret, drawn by its caller
    /// for this session alone. Each request it seals to a TD whose verified
    /// session config names the scope `sealed_caller` or `across_callers`
    /// carries the secret inside the encryption, as `x0ne.batch_secret` (64
    /// lowercase hex digits), the caller's body otherwise kept; to a TD of
    /// another config it is sealed in no request. The carrier, the relay and
    /// the host never see it.
    pub fn with_batch_secret(key: VerifiedKey, secret: BatchSecret) -> Self {
        Self {
            key,
            batch_secret: Some(secret),
        }
    }

    /// Whether the requests this client seals carry its batch secret: it
    /// has one, and the key's session config names the scope
    /// `sealed_caller` or `across_callers`.
    pub fn seals_a_batch_secret(&self) -> bool {
        self.batch_secret.is_some() && self.key.batches_by_secret()
    }

    pub fn key(&self) -> &VerifiedKey {
        &self.key
    }

    /// The body that goes inside the encryption ([`sealed_body`]): this
    /// session's secret added when [`Self::seals_a_batch_secret`].
    fn inner_body(&self, body: &[u8]) -> Result<Zeroizing<Vec<u8>>, E2eError> {
        let secret = self
            .batch_secret
            .as_ref()
            .filter(|_| self.seals_a_batch_secret());
        sealed_body(body, secret)
    }

    /// `body`: the JSON of a chat completion request. `ikm`: 32 fresh random
    /// bytes (the ephemeral key); never reused. `now`: the caller's clock,
    /// sealed inside as the request's `Date`. Refused with
    /// [`E2eError::KeyExpired`] from the key's
    /// [`crate::attest::VerifiedKey::evidence_until_unix`] on, the first
    /// second a proof it was verified on no longer holds, which is never
    /// later than [`crate::attest::SESSION_EXPIRY_GUARD_SECS`] before the
    /// session's end, where the relay refuses new requests.
    pub fn seal_chat(
        &self,
        body: &[u8],
        ikm: &[u8; 32],
        now: u64,
    ) -> Result<(Vec<u8>, Pending), E2eError> {
        self.check_session(now)?;
        check_chat_body(body, false)?;
        let asked = asked_of(body);
        let body = self.inner_body(body)?;
        let inner = Zeroizing::new(chat_request(&body, now)?);
        let (bytes, response) = ohttp::encapsulate_request(self.key.key_config(), &inner, ikm)?;
        Ok((
            bytes,
            Pending {
                response,
                session_pubkey: *self.key.session_pubkey(),
                strict_tcb: self.strict_tcb(),
                asked,
                across: self.key.batches_across_callers(),
            },
        ))
    }

    /// [`Self::seal_chat`] for a question whose `stream` is `true`: the same
    /// padded request, sealed as a chunked OHTTP request
    /// (`message/ohttp-chunked-req`) in chunks of 16384 bytes, the last one
    /// final (draft-08 §3: what every receiver takes), so its size is the
    /// bucket's; its answer comes as a chunked
    /// response at the cadence of the session config the quote bound
    /// ([`crate::sealed_stream`]).
    pub fn seal_chat_stream(
        &self,
        body: &[u8],
        ikm: &[u8; 32],
        now: u64,
    ) -> Result<(Vec<u8>, PendingStream), E2eError> {
        self.check_session(now)?;
        let cadence =
            crate::sealed_stream::cadence(&self.key.session_config).map_err(E2eError::Stream)?;
        check_chat_body(body, true)?;
        let asked = asked_of(body);
        let body = self.inner_body(body)?;
        let inner = Zeroizing::new(chat_request(&body, now)?);
        let chunks: Vec<&[u8]> = inner.chunks(ohttp::MAX_CHUNK_DATA).collect();
        let (bytes, response) =
            ohttp::encapsulate_chunked_request(self.key.key_config(), &chunks, ikm)?;
        let pending = PendingStream::new(
            response,
            cadence,
            (now, self.key.session_config.expires_at_unix),
            *self.key.session_pubkey(),
            self.strict_tcb(),
            asked,
            self.key.batches_across_callers(),
        )?;
        Ok((bytes, pending))
    }

    /// SECURITY: [`Self::seal_chat_stream`] for a stream whose carrier bills
    /// ([`crate::metered`]): `reference` goes inside the encryption
    /// ([`referenced_body`]), and the reader it returns takes the metered
    /// framing alone and a usage record the TD signed for that reference.
    /// Decided here, before anything is sent: nothing in the answer turns one
    /// kind of stream into the other. The caller gives `reference` to its
    /// carrier too, which sends it as [`crate::usage::REFERENCE_HEADER`]: a
    /// fresh one for each request, since a carrier cannot tell apart two
    /// answers under one.
    pub fn seal_chat_stream_metered(
        &self,
        body: &[u8],
        ikm: &[u8; 32],
        now: u64,
        reference: &[u8; 32],
    ) -> Result<(Vec<u8>, PendingStream), E2eError> {
        let body = referenced_body(body, reference)?;
        let (bytes, pending) = self.seal_chat_stream(&body, ikm, now)?;
        Ok((bytes, pending.metered(*reference)))
    }

    /// [`E2eError::KeyExpired`] from
    /// [`crate::attest::VerifiedKey::evidence_until_unix`] on, the first
    /// second at which a proof the key was verified on no longer holds (the
    /// session's guard among them), which no caller can move; and within
    /// [`crate::attest::SESSION_EXPIRY_GUARD_SECS`] of the end the key's
    /// session config says, as the relay refuses new requests then: a
    /// caller that edited that public field to an earlier end is held to it.
    fn check_session(&self, now: u64) -> Result<(), E2eError> {
        let until = self.key.evidence_until_unix();
        if now >= until {
            return Err(E2eError::KeyExpired(format!(
                "the evidence the key was verified on holds until {until} (first to end: {}), \
                 now is {now}: nothing is sealed to it, verify a new key",
                self.key.first_deadline()
            )));
        }
        let ends = self.key.session_config.expires_at_unix;
        if now.saturating_add(crate::attest::SESSION_EXPIRY_GUARD_SECS) >= ends {
            return Err(E2eError::KeyExpired(format!(
                "the TD's session expires at {ends}: no new request within {}s of it, as the relay",
                crate::attest::SESSION_EXPIRY_GUARD_SECS
            )));
        }
        Ok(())
    }

    /// The key's TCB verdict when its policy is `strict`.
    fn strict_tcb(&self) -> Option<crate::tcb_disclosure::TcbDisclosure> {
        (self.key.tcb.policy == crate::tcb::TcbMode::Strict.as_str()).then(|| self.key.tcb.clone())
    }
}

/// Under `strict` (`want`), the receipt's signed TCB disclosure at the key's
/// floor and judged within its age limit at `now`
/// (`tcb_disclosure::strict_receipt_check`, the relay's check).
pub(crate) fn strict_check(
    want: Option<&crate::tcb_disclosure::TcbDisclosure>,
    checked: &Checked,
    now: u64,
) -> Result<(), E2eError> {
    let Some(want) = want else {
        return Ok(());
    };
    let signed = match checked.signed.get("tcb") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => Some(
            serde_json::from_value::<crate::tcb_disclosure::TcbDisclosure>(v.clone())
                .map_err(|e| E2eError::Receipt(format!("tcb: {e}")))?,
        ),
    };
    crate::tcb_disclosure::strict_receipt_check(want, signed.as_ref(), now)
        .map_err(E2eError::Receipt)
}

impl Pending {
    /// The response, decrypted: only the TD that opened this request could
    /// have sealed it. Its receipt is not checked here: see [`Self::open_verified`].
    pub fn open(&self, encapsulated: &[u8]) -> Result<Answer, E2eError> {
        let inner = self.response.decapsulate(encapsulated)?;
        check_padded(inner.len())?;
        let resp = bhttp::Response::decode(&inner)?;
        Ok(Answer {
            status: resp.status,
            body: resp.content,
        })
    }

    /// [`Self::open`], then, for a 200, the receipt: signed by the session
    /// key the quote bound, over the text shown, for the model whose digest
    /// the caller names (the relay checks its catalogue's; required here
    /// since 2026-10-27); under `strict`, its signed TCB disclosure at the
    /// key's floor and judged within its age limit at `now`, the caller's
    /// clock (`tcb_disclosure::strict_receipt_check`, the relay's check). A
    /// 200 without a receipt that checks is refused. Another status is
    /// returned as the TD sent it, with no receipt.
    pub fn open_verified(
        &self,
        encapsulated: &[u8],
        model_digest_hex: &str,
        now: u64,
    ) -> Result<(Answer, Option<Checked>), E2eError> {
        let answer = self.open(encapsulated)?;
        if answer.status != 200 {
            return Ok((answer, None));
        }
        // A body this end could not read as a decoding was still answered:
        // nothing says what its receipt must sign, so it is refused.
        let asked = self
            .asked
            .as_ref()
            .map_err(|e| E2eError::Receipt(format!("decoding: the request: {e}")))?;
        let checked = receipt::check_answer_under(
            &answer.body,
            &self.session_pubkey,
            Some(model_digest_hex),
            asked,
            self.across,
        )
        .map_err(E2eError::Receipt)?;
        strict_check(self.strict_tcb.as_ref(), &checked, now)?;
        Ok((answer, Some(checked)))
    }
}

// ── The TD's end ─────────────────────────────────────────────────────────────

/// The TD's OHTTP gateway: one key per boot, derived from a seed the TD
/// draws (RFC 9180 `DeriveKeyPair`).
pub struct Gateway {
    sk: PrivateKey,
    config: KeyConfig,
}

/// One opened request: writes its one response.
pub struct Responder(ohttp::ServerResponse);

/// An opened chat request: its JSON body and the `Date` it was sealed at.
pub struct Opened {
    pub body: Zeroizing<Vec<u8>>,
    pub sent_at: u64,
}

impl Gateway {
    pub fn from_seed(seed: &[u8; 32]) -> Self {
        let (sk, public_key) = hpke::derive_key_pair(seed);
        Self {
            sk,
            config: KeyConfig {
                key_id: KEY_ID,
                public_key,
            },
        }
    }

    /// [`Self::from_seed`], the private scalar moved into the memory `store`
    /// returns (the TD's `memfd_secret` or `mlock`ed memory); the derived
    /// copy is wiped.
    ///
    /// # Errors
    /// `store`'s.
    pub fn from_seed_held_by<S: hpke::SecretScalar + 'static, E>(
        seed: &[u8; 32],
        store: impl FnOnce(&[u8]) -> Result<S, E>,
    ) -> Result<Self, E> {
        let (sk, public_key) = hpke::derive_key_pair(seed);
        Ok(Self {
            sk: sk.held_by(store)?,
            config: KeyConfig {
                key_id: KEY_ID,
                public_key,
            },
        })
    }

    /// The configuration bytes the binding and the key document carry.
    pub fn key_config(&self) -> Vec<u8> {
        self.config.encode()
    }

    /// The chat request, or why not: padded, `POST` [`CHAT_PATH`], a JSON
    /// object that does not ask to stream ([`Client::seal_chat`]'s rule), one
    /// valid `Date`. The caller then runs [`ReplayGuard::admit`] on
    /// [`Responder::replay_id`] and [`Opened::sent_at`] before answering;
    /// [`Self::open_once`] does both, and asks the guard first.
    pub fn open(&self, encapsulated: &[u8]) -> Result<(Opened, Responder), E2eError> {
        let (inner, responder) = ohttp::decapsulate_request(&self.sk, KEY_ID, encapsulated)?;
        let head = chat_head(&inner)?;
        Ok((chat_body(&inner, head, false)?, Responder(responder)))
    }

    /// [`Self::open`] for a chunked request (`message/ohttp-chunked-req`):
    /// its chunks opened in order, whole, to at most [`MAX_PADDED`] bytes,
    /// the same chat request inside, whose `stream` is `true`. Its non-final
    /// chunks carry [`ohttp::MAX_CHUNK_DATA`] bytes, as
    /// [`Client::seal_chat_stream`] seals them: a smaller one is refused
    /// before any chunk is opened, so at most 257 are.
    pub fn open_stream(&self, encapsulated: &[u8]) -> Result<(Opened, StreamResponder), E2eError> {
        let (inner, responder) = self.decrypt_stream(encapsulated, &mut false)?;
        let head = chat_head(&inner)?;
        Ok((chat_body(&inner, head, true)?, StreamResponder(responder)))
    }

    fn decrypt_stream(
        &self,
        encapsulated: &[u8],
        authenticated: &mut bool,
    ) -> Result<(Zeroizing<Vec<u8>>, ohttp::ChunkedServerResponse), OhttpError> {
        ohttp::decapsulate_chunked_request_noting(
            &self.sk,
            KEY_ID,
            encapsulated,
            ohttp::MAX_CHUNK_DATA,
            MAX_PADDED,
            authenticated,
        )
    }

    /// [`Self::open`] with the replay memory in its path, as the TD runs it.
    /// `replay` is asked for the request's encapsulated key before anything
    /// is decrypted: a request it holds is refused unopened. It holds a
    /// request from the moment any of it authenticates, whatever is refused
    /// after, for two windows of both its clocks. Past them the bytes are
    /// decrypted again, at most once per two windows; a request that was
    /// admitted is then refused by its date before its body is read. A
    /// request of which nothing authenticates leaves nothing behind. The
    /// lock is not held while the request is decrypted.
    ///
    /// The date is judged on the control data and the header section, before
    /// the content, its length or the padding is read. The padding scan
    /// reads the whole message; the body's reading still follows its length,
    /// once per request.
    ///
    /// # Errors
    /// [`Self::open`]'s, and [`E2eError::Replay`].
    pub fn open_once(
        &self,
        encapsulated: &[u8],
        now: u64,
        replay: &Mutex<ReplayGuard>,
    ) -> Result<(Opened, Responder), E2eError> {
        let (opened, responder) = once(replay, encapsulated, now, false, |authenticated| {
            ohttp::decapsulate_request_noting(&self.sk, KEY_ID, encapsulated, authenticated)
        })?;
        Ok((opened, Responder(responder)))
    }

    /// [`Self::open_once`] for a chunked request, in the same memory. A
    /// request cut after a chunk that opened is held as one that opened.
    ///
    /// # Errors
    /// [`Self::open_stream`]'s, and [`E2eError::Replay`].
    pub fn open_stream_once(
        &self,
        encapsulated: &[u8],
        now: u64,
        replay: &Mutex<ReplayGuard>,
    ) -> Result<(Opened, StreamResponder), E2eError> {
        let (opened, responder) = once(replay, encapsulated, now, true, |authenticated| {
            self.decrypt_stream(encapsulated, authenticated)
        })?;
        Ok((opened, StreamResponder(responder)))
    }
}

/// The encapsulated key of a sealed request, as its wire carries it.
fn wire_enc(encapsulated: &[u8]) -> Option<[u8; 32]> {
    encapsulated
        .get(ohttp::HEADER_LEN..ohttp::HEADER_LEN + 32)?
        .try_into()
        .ok()
}

fn once<R>(
    replay: &Mutex<ReplayGuard>,
    encapsulated: &[u8],
    now: u64,
    streamed: bool,
    decrypt: impl FnOnce(&mut bool) -> Result<(Zeroizing<Vec<u8>>, R), OhttpError>,
) -> Result<(Opened, R), E2eError> {
    let guard = || replay.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(id) = wire_enc(encapsulated) else {
        // Shorter than a header and a key: refused by its length.
        let (inner, responder) = decrypt(&mut false)?;
        let head = chat_head(&inner)?;
        return Ok((chat_body(&inner, head, streamed)?, responder));
    };
    let ticket = guard().reserve(id, now)?;
    let mut authenticated = false;
    let (inner, responder) = match decrypt(&mut authenticated) {
        Ok(decrypted) => decrypted,
        Err(e) => {
            // Forgotten only if nothing opened under the request's key: its
            // header, the decapsulation or its first chunk refused it.
            if !authenticated {
                guard().forget(id, ticket);
            }
            return Err(e.into());
        }
    };
    // SECURITY: the date is judged before the content is read. A request
    // decrypted again once its entry is dropped is stale by then, and is
    // refused here in a time that does not follow what it holds.
    let head = chat_head(&inner)?;
    {
        let mut guard = guard();
        guard.settle(id, ticket, head.sent_at, now)?;
        guard.bodies_read += 1;
    }
    Ok((chat_body(&inner, head, streamed)?, responder))
}

/// What of an opened request is read before its content: where the content
/// starts, and the `Date` it was sealed at.
struct ChatHead {
    content_at: usize,
    sent_at: u64,
}

/// The control data and the headers of the chat request inside an opened
/// request, or why not. Nothing here reads the content or the padding.
fn chat_head(inner: &[u8]) -> Result<ChatHead, E2eError> {
    check_padded(inner.len())?;
    let (req, content_at) = bhttp::Request::decode_head(inner)?;
    if req.method != "POST" || req.path != CHAT_PATH {
        return Err(E2eError::Refused(format!(
            "{} {}: only POST {CHAT_PATH} is forwarded",
            req.method, req.path
        )));
    }
    if req.header("content-type") != Some("application/json") {
        return Err(E2eError::Refused(
            "content-type is not application/json".into(),
        ));
    }
    let mut dates = req
        .headers
        .iter()
        .filter(|(n, _)| n.eq_ignore_ascii_case(SENT_AT_HEADER))
        .map(|(_, v)| v.as_str());
    let sent_at = match (dates.next(), dates.next()) {
        (Some(v), None) => parse_http_date(v)
            .ok_or_else(|| E2eError::Refused(format!("date {v:?} is not an IMF-fixdate")))?,
        (None, _) => return Err(E2eError::Refused("no date: RFC 9458 §6.5.1".into())),
        (Some(_), Some(_)) => return Err(E2eError::Refused("more than one date".into())),
    };
    Ok(ChatHead {
        content_at,
        sent_at,
    })
}

/// The content of the chat request whose head is `head`: no trailers, padded
/// with zeros, one JSON object ([`check_chat_body`]).
fn chat_body(inner: &[u8], head: ChatHead, streamed: bool) -> Result<Opened, E2eError> {
    // Wiped as it drops from here, a body the check refuses included.
    let content = bhttp::Request::decode_content(inner, head.content_at)?;
    check_chat_body(&content, streamed)?;
    Ok(Opened {
        body: content,
        sent_at: head.sent_at,
    })
}

/// One opened chunked request: writes its one chunked response.
pub struct StreamResponder(ohttp::ChunkedServerResponse);

impl StreamResponder {
    /// The request's encapsulated key (RFC 9458 §6.5): unique per request.
    pub fn replay_id(&self) -> [u8; 32] {
        self.0.enc()
    }

    /// The writer of the chunked response under `nonce`, fresh random.
    pub fn writer(
        &self,
        nonce: &[u8; RESPONSE_NONCE_LEN],
    ) -> Result<ohttp::ChunkedResponseWriter, E2eError> {
        Ok(self.0.writer(nonce)?)
    }
}

impl Responder {
    /// The request's encapsulated key (RFC 9458 §6.5): unique per request.
    pub fn replay_id(&self) -> [u8; 32] {
        self.0.enc()
    }

    /// The padded response, sealed. `nonce`: fresh random.
    pub fn seal(
        &self,
        status: u16,
        body: &[u8],
        nonce: &[u8; RESPONSE_NONCE_LEN],
    ) -> Result<Vec<u8>, E2eError> {
        let inner = Zeroizing::new(chat_response(status, body)?);
        Ok(self.0.encapsulate(&inner, nonce)?)
    }
}

/// The gateway's memory of the requests it opened (RFC 9458 §6.5.1): a
/// request is answered once, and only within `window` seconds of the
/// gateway's clock. That clock is the TD's wall clock, which the host sets:
/// the window's old edge follows the highest `now` the guard was given, a
/// high-water mark as in IPsec's anti-replay window (RFC 4303 §3.4.3), so
/// a clock set back reopens nothing. The memory lives as long as the
/// gateway's key, one boot: a request sealed to an earlier boot's key does
/// not open.
///
/// It is keyed by the request's encapsulated key, which the wire carries in
/// the clear, so [`Gateway::open_once`] asks it before anything is
/// decrypted: a key it holds is refused by one hash lookup, whatever the
/// table's size. An entry is held for two windows of both clocks, counted
/// from its reservation: the high-water one, and a monotonic clock that a
/// step of the wall clock does not move. Past the first, every date the
/// window admitted is stale: the high-water clock alone is what answers a
/// request once. The second keeps a wall clock pushed forward from dropping
/// an entry sooner than two windows of the monotonic clock. That clock's
/// rate is not protected from the host on a TD whose kernel takes its clock
/// calibration from the hypervisor (the paravirtual clock), which the
/// image does as of 2026-12-04: there the host can make it run fast, and
/// what falls is how often the same bytes are decrypted again, not what is
/// answered nor what of a body is read. Entries past both are dropped when
/// one is added, oldest first; a full table refuses new requests rather
/// than forget one it holds.
pub struct ReplayGuard {
    window: u64,
    capacity: usize,
    /// The highest `now` the guard was given.
    high: u64,
    /// Time on the monotonic clock, since any fixed instant.
    monotonic: Box<dyn Fn() -> Duration + Send>,
    seen: HashMap<[u8; 32], Held>,
    /// `seen` by ticket, the order the entries came in: what eviction reads
    /// from its old end.
    by_ticket: BTreeMap<u64, [u8; 32]>,
    tickets: u64,
    let_through: u64,
    bodies_read: u64,
    scanned: u64,
}

/// One entry: the reservation that wrote it, and the two clocks past which
/// it is dropped.
struct Held {
    ticket: Ticket,
    high_end: u64,
    monotonic_end: Duration,
}

/// One reservation of one key: what [`ReplayGuard::forget`] and
/// [`ReplayGuard::settle`] name, so that neither touches an entry another
/// call wrote under the same key since.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ticket(u64);

impl Default for ReplayGuard {
    fn default() -> Self {
        Self::new(DEFAULT_WINDOW_SECS, DEFAULT_REPLAY_CAPACITY)
    }
}

impl ReplayGuard {
    /// The guard on the monotonic clock of the machine. Where there is
    /// none (wasm32, where no gateway runs) that clock stands still, and an
    /// entry is held for good.
    pub fn new(window: u64, capacity: usize) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let start = std::time::Instant::now();
            Self::with_monotonic(window, capacity, move || start.elapsed())
        }
        #[cfg(target_arch = "wasm32")]
        Self::with_monotonic(window, capacity, || Duration::ZERO)
    }

    /// [`Self::new`] on a monotonic clock given, for the tests.
    #[doc(hidden)]
    pub fn with_monotonic(
        window: u64,
        capacity: usize,
        monotonic: impl Fn() -> Duration + Send + 'static,
    ) -> Self {
        Self {
            window,
            capacity,
            high: 0,
            monotonic: Box::new(monotonic),
            seen: HashMap::new(),
            by_ticket: BTreeMap::new(),
            tickets: 0,
            let_through: 0,
            bodies_read: 0,
            scanned: 0,
        }
    }

    /// Requests remembered now.
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }

    /// Requests the guard let through to decryption so far.
    #[doc(hidden)]
    pub fn let_through(&self) -> u64 {
        self.let_through
    }

    /// Requests let through whose content was read so far: one refused by
    /// its date is not among them.
    #[doc(hidden)]
    pub fn bodies_read(&self) -> u64 {
        self.bodies_read
    }

    /// Entries eviction has read so far: a refused replay reads none.
    #[doc(hidden)]
    pub fn scanned(&self) -> u64 {
        self.scanned
    }

    /// Admit the request `id` sealed at `sent_at`, at the gateway's `now`:
    /// no older than the window before the highest `now` seen, no further
    /// ahead of this `now` than the window, not held by the guard.
    pub fn admit(&mut self, id: [u8; 32], sent_at: u64, now: u64) -> Result<(), E2eError> {
        self.high = self.high.max(now);
        self.in_window(sent_at, now)?;
        self.reserve(id, now).map(|_| ())
    }

    /// Before `id`'s request is decrypted: refused if the guard holds `id`,
    /// by one lookup, or if the table is full; held from here on otherwise,
    /// under the ticket returned.
    pub(crate) fn reserve(&mut self, id: [u8; 32], now: u64) -> Result<Ticket, E2eError> {
        self.high = self.high.max(now);
        let (high, monotonic) = (self.high, (self.monotonic)());
        let past = |held: &Held| held.high_end < high && held.monotonic_end <= monotonic;
        if self.seen.get(&id).is_some_and(|held| !past(held)) {
            return Err(E2eError::Replay("this request was opened already".into()));
        }
        // SECURITY: dropped only two windows past its reservation on both
        // clocks. The high-water one never goes back: whatever date the
        // window admitted then is refused from now on, and that alone is
        // what answers a request once. The monotonic one is a clock that a
        // step of the wall clock does not move: a push of the TD's clock
        // drops no entry early. Its rate is the kernel's; where the kernel
        // calibrates on the hypervisor's word, the host can speed it up.
        //
        // A ticket at the head whose entry is gone, or was written again
        // under another ticket, names nothing to hold: it is dropped and the
        // line moves on. Left there it would stop eviction for good, and the
        // table would fill. It takes a monotonic clock that goes back to
        // leave one: a request reserved anew past its hold while an older
        // entry, held longer on that clock, still waits ahead of it.
        while let Some((&ticket, old)) = self.by_ticket.first_key_value() {
            self.scanned += 1;
            let old = *old;
            match self.seen.get(&old) {
                Some(held) if held.ticket.0 == ticket => {
                    if !past(held) {
                        break;
                    }
                    self.seen.remove(&old);
                }
                _ => {}
            }
            self.by_ticket.remove(&ticket);
        }
        if self.seen.len() >= self.capacity {
            return Err(E2eError::Replay(format!(
                "{} requests held, the most this gateway remembers",
                self.capacity
            )));
        }
        self.let_through += 1;
        self.tickets += 1;
        let ticket = Ticket(self.tickets);
        let hold = self.window.saturating_mul(2);
        self.seen.insert(
            id,
            Held {
                ticket,
                high_end: high.saturating_add(hold),
                monotonic_end: monotonic.saturating_add(Duration::from_secs(hold)),
            },
        );
        self.by_ticket.insert(ticket.0, id);
        Ok(ticket)
    }

    /// Drop the reservation `ticket` of `id`, whose request did not
    /// authenticate: the request it was copied from still opens. An entry
    /// another reservation wrote under `id` since is left as it is.
    pub(crate) fn forget(&mut self, id: [u8; 32], ticket: Ticket) {
        if self.seen.get(&id).is_some_and(|held| held.ticket == ticket) {
            self.seen.remove(&id);
            self.by_ticket.remove(&ticket.0);
        }
    }

    /// The date of the request reserved under `ticket`, once it opened:
    /// [`Self::admit`]'s window. Refused too if `id` is no longer held under
    /// `ticket`: another copy of the request was let through since.
    pub(crate) fn settle(
        &mut self,
        id: [u8; 32],
        ticket: Ticket,
        sent_at: u64,
        now: u64,
    ) -> Result<(), E2eError> {
        self.high = self.high.max(now);
        if !self.seen.get(&id).is_some_and(|held| held.ticket == ticket) {
            return Err(E2eError::Replay(
                "this request was opened again since".into(),
            ));
        }
        self.in_window(sent_at, now)
    }

    fn in_window(&self, sent_at: u64, now: u64) -> Result<(), E2eError> {
        let high = self.high;
        if sent_at.saturating_add(self.window) < high {
            return Err(E2eError::Replay(format!(
                "sealed {}s before the latest time this gateway saw, outside the {}s window",
                high - sent_at,
                self.window
            )));
        }
        if sent_at > now.saturating_add(self.window) {
            return Err(E2eError::Replay(format!(
                "sealed {}s ahead of this clock, outside the {}s window",
                sent_at - now,
                self.window
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod replay_tickets {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    const NOW: u64 = 1_800_000_000;

    /// SECURITY: a copy of a request that is still being decrypted when its
    /// reservation runs out, the clock pushed or its vCPU stalled, does not
    /// undo what the next copy did. An altered copy that fails then forgets
    /// nothing, where it removed the answered request's entry and the same
    /// bytes were answered again; an honest copy that opens then is refused,
    /// where it was a second answer. A failure is k slow copies giving k + 1
    /// answers.
    #[test]
    fn a_late_copy_does_not_touch_the_entry_of_the_copy_let_through_after_it() {
        let secs = Arc::new(AtomicU64::new(0));
        let hand = secs.clone();
        let mut guard = ReplayGuard::with_monotonic(120, 8, move || {
            Duration::from_secs(hand.load(Ordering::SeqCst))
        });
        let id = [7; 32];
        let slow = guard.reserve(id, NOW).unwrap();
        secs.store(240, Ordering::SeqCst);
        let later = NOW + 241;
        let answered = guard.reserve(id, later).unwrap();
        assert_ne!(slow, answered);
        assert_eq!(guard.settle(id, answered, later, later), Ok(()));

        guard.forget(id, slow);
        assert_eq!(guard.len(), 1, "the late copy removed the answered entry");
        assert!(matches!(guard.reserve(id, later), Err(E2eError::Replay(_))));
        assert!(matches!(
            guard.settle(id, slow, later, later),
            Err(E2eError::Replay(_))
        ));
        // Its own reservation it does drop.
        guard.forget(id, answered);
        assert!(guard.is_empty());
    }
}
