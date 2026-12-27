//! The sealed route against another implementation of the same standards: the
//! `ohttp` and `bhttp` crates (RFC 9458, RFC 9180, RFC 9292), which share no
//! code with this one. `rfc_vectors.rs` holds one exchange of the RFC; here
//! each side opens what the other wrote, for bodies around every length
//! prefix of Binary HTTP and every padded size.
//!
//! What is not held here: that the key belongs to a verified machine
//! (`attest.rs`), and the chunked messages (`chunked_ohttp.rs`), which these
//! crates only offer with dependencies this workspace does not have.

use std::io::Cursor;

use bhttp::{Message, Mode, StatusCode};
use ohttp::hpke::{Aead, Kdf, Kem};
use ohttp::SymmetricSuite;
use x0ne_sdk::bhttp as our_bhttp;
use x0ne_sdk::e2e::{self, E2eError, Gateway};
use x0ne_sdk::ohttp as our_ohttp;

const SEED: [u8; 32] = [7; 32];
const SENT_AT: u64 = 1_766_556_000;

/// Lengths around each Binary HTTP length prefix (1, 2 and 4 bytes) and
/// around the first two padded sizes.
const LENGTHS: [usize; 13] = [
    0, 1, 62, 63, 64, 65, 3_900, 4_096, 8_192, 16_383, 16_384, 16_385, 70_000,
];

/// A chat body of `n` bytes, or the shortest one when `n` is less.
fn chat_body(n: usize) -> Vec<u8> {
    let empty = br#"{"model":"m","messages":[{"role":"user","content":""}]}"#;
    let text = "a".repeat(n.saturating_sub(empty.len()));
    format!(r#"{{"model":"m","messages":[{{"role":"user","content":"{text}"}}]}}"#).into_bytes()
}

fn suite(aead: Aead) -> SymmetricSuite {
    SymmetricSuite::new(Kdf::HkdfSha256, aead)
}

/// Their key configuration, from the seed our machine's key is drawn from.
fn their_config(aeads: &[Aead]) -> ohttp::KeyConfig {
    let suites = aeads.iter().map(|a| suite(*a)).collect();
    ohttp::KeyConfig::derive(e2e::KEY_ID, Kem::X25519Sha256, suites, &SEED).unwrap()
}

fn their_encoding(message: &Message) -> Vec<u8> {
    let mut out = Vec::new();
    message.write_bhttp(Mode::KnownLength, &mut out).unwrap();
    out
}

/// What they read of `bytes`, which must end in nothing but zeros.
fn their_reading(bytes: &[u8]) -> Message {
    let mut at = Cursor::new(bytes);
    let message = Message::read_bhttp(&mut at).unwrap();
    let end = usize::try_from(at.position()).unwrap();
    assert!(bytes[end..].iter().all(|b| *b == 0), "padding");
    message
}

fn header<'a>(message: &'a Message, name: &str) -> &'a [u8] {
    let mut all = message.header().get_all(name.as_bytes());
    let first = all.next().unwrap();
    assert!(all.next().is_none(), "{name} twice");
    first
}

/// The chat request the profile asks for, written by them and padded by hand.
fn their_chat_request(body: &[u8]) -> Vec<u8> {
    let mut message = Message::request(
        b"POST".to_vec(),
        b"https".to_vec(),
        Vec::new(),
        e2e::CHAT_PATH.as_bytes().to_vec(),
    );
    message.put_header("content-type", "application/json");
    message.put_header("date", e2e::http_date(SENT_AT));
    message.write_content(body);
    let mut out = their_encoding(&message);
    out.resize(out.len().max(4_096).next_power_of_two(), 0);
    out
}

#[test]
fn both_derive_the_same_key_and_write_the_same_configuration() {
    let ours = Gateway::from_seed(&SEED).key_config();
    let theirs = their_config(&[Aead::Aes128Gcm]);
    assert_eq!(ours, theirs.encode().unwrap());
    // `application/ohttp-keys` (RFC 9458 section 3.2): each configuration
    // after its length.
    let list = ohttp::KeyConfig::encode_list(&[theirs]).unwrap();
    let length = u16::try_from(ours.len()).unwrap().to_be_bytes();
    assert_eq!(list, [&length[..], &ours].concat());
}

#[test]
fn their_client_asks_and_our_machine_answers() {
    let machine = Gateway::from_seed(&SEED);
    for n in LENGTHS {
        let body = chat_body(n);
        let client = ohttp::ClientRequest::from_encoded_config(&machine.key_config()).unwrap();
        let (sealed, pending) = client.encapsulate(&their_chat_request(&body)).unwrap();

        let (opened, responder) = machine.open(&sealed).unwrap();
        assert_eq!(*opened.body, body, "{n}");
        assert_eq!(opened.sent_at, SENT_AT);

        let answer = responder.seal(200, &body, &[9; 16]).unwrap();
        let read = their_reading(&pending.decapsulate(&answer).unwrap());
        assert_eq!(read.control().status().map(StatusCode::code), Some(200));
        assert_eq!(header(&read, "content-type"), b"application/json");
        assert_eq!(read.content(), body, "{n}");
        assert!(read.trailer().is_empty());
    }
}

#[test]
fn our_client_asks_and_their_gateway_answers() {
    let gateway = ohttp::Server::new(their_config(&[Aead::Aes128Gcm])).unwrap();
    let key = our_ohttp::KeyConfig::parse(&gateway.config().encode().unwrap()).unwrap();
    for (i, n) in LENGTHS.into_iter().enumerate() {
        let body = chat_body(n);
        let request = e2e::chat_request(&body, SENT_AT).unwrap();
        let drawn = [u8::try_from(i).unwrap() + 1; 32];
        let (sealed, pending) = our_ohttp::encapsulate_request(&key, &request, &drawn).unwrap();

        let (opened, responder) = gateway.decapsulate(&sealed).unwrap();
        let read = their_reading(&opened);
        assert_eq!(read.control().method(), Some(&b"POST"[..]));
        assert_eq!(read.control().scheme(), Some(&b"https"[..]));
        assert_eq!(read.control().path(), Some(e2e::CHAT_PATH.as_bytes()));
        assert_eq!(header(&read, "content-type"), b"application/json");
        assert_eq!(header(&read, "date"), e2e::http_date(SENT_AT).as_bytes());
        assert_eq!(read.content(), body, "{n}");

        let mut answer = Message::response(StatusCode::try_from(503_u16).unwrap());
        answer.put_header("content-type", "application/json");
        answer.write_content(&body);
        let answer = responder.encapsulate(&their_encoding(&answer)).unwrap();
        let read = our_bhttp::Response::decode(&pending.decapsulate(&answer).unwrap()).unwrap();
        assert_eq!(read.status, 503);
        assert_eq!(read.header("content-type"), Some("application/json"));
        assert_eq!(read.content, body, "{n}");
    }
}

#[test]
fn both_write_a_message_with_the_same_bytes() {
    for n in LENGTHS {
        let content = vec![b'x'; n];
        let value = "v".repeat(n.min(8_000));
        let ours = our_bhttp::Request {
            method: "POST".into(),
            scheme: "https".into(),
            authority: "x0ne.test".into(),
            path: "/v1/chat/completions".into(),
            headers: vec![("a".into(), value.clone()), ("b".into(), String::new())],
            content: content.clone(),
        };
        let mut theirs = Message::request(
            b"POST".to_vec(),
            b"https".to_vec(),
            b"x0ne.test".to_vec(),
            b"/v1/chat/completions".to_vec(),
        );
        theirs.put_header("a", value.clone());
        theirs.put_header("b", "");
        theirs.write_content(&content);
        assert_eq!(ours.encode(0), their_encoding(&theirs), "request {n}");

        let ours = our_bhttp::Response {
            status: 429,
            headers: vec![("a".into(), value.clone())],
            content: content.clone(),
        };
        let mut theirs = Message::response(StatusCode::try_from(429_u16).unwrap());
        theirs.put_header("a", value);
        theirs.write_content(&content);
        assert_eq!(ours.encode(0), their_encoding(&theirs), "response {n}");
    }
}

#[test]
fn a_sealed_request_changed_anywhere_opens_on_neither_side() {
    let machine = Gateway::from_seed(&SEED);
    let gateway = ohttp::Server::new(their_config(&[Aead::Aes128Gcm])).unwrap();
    let client = ohttp::ClientRequest::from_encoded_config(&machine.key_config()).unwrap();
    let (sealed, _) = client
        .encapsulate(&their_chat_request(&chat_body(0)))
        .unwrap();
    assert!(machine.open(&sealed).is_ok() && gateway.decapsulate(&sealed).is_ok());
    // The header and the encapsulated key whole, then a byte in 97, the tag's last.
    let end = sealed.len() - 1;
    for at in (0..64).chain((64..end).step_by(97)).chain([end]) {
        let mut changed = sealed.clone();
        changed[at] ^= 0x80;
        assert!(machine.open(&changed).is_err(), "ours, byte {at}");
        assert!(gateway.decapsulate(&changed).is_err(), "theirs, byte {at}");
    }
}

#[test]
fn what_the_standard_allows_and_the_machine_refuses() {
    let machine = Gateway::from_seed(&SEED);
    let sealed = |config: &[u8], request: &[u8]| {
        let client = ohttp::ClientRequest::from_encoded_config(config).unwrap();
        client.encapsulate(request).unwrap().0
    };
    let asked = their_chat_request(&chat_body(0));

    // Another cipher, for the same key.
    let chacha = their_config(&[Aead::ChaCha20Poly1305]).encode().unwrap();
    assert!(matches!(
        machine.open(&sealed(&chacha, &asked)),
        Err(E2eError::Ohttp(our_ohttp::OhttpError::Suite { .. }))
    ));

    // A message of indeterminate length (RFC 9292 section 3.2).
    let mut message = Message::request(
        b"POST".to_vec(),
        b"https".to_vec(),
        Vec::new(),
        e2e::CHAT_PATH.as_bytes().to_vec(),
    );
    message.write_content(chat_body(0));
    let mut streamed = Vec::new();
    message
        .write_bhttp(Mode::IndeterminateLength, &mut streamed)
        .unwrap();
    streamed.resize(4_096, 0);
    assert!(matches!(
        machine.open(&sealed(&machine.key_config(), &streamed)),
        Err(E2eError::Bhttp(our_bhttp::BhttpError::Framing(2)))
    ));

    // A message its writer did not pad.
    let unpadded = &asked[..1_000];
    assert!(matches!(
        machine.open(&sealed(&machine.key_config(), unpadded)),
        Err(E2eError::NotPadded {
            len: 1_000,
            bucket: 4_096
        })
    ));
}
