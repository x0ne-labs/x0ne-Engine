//! `sealed_route_vectors.json`: the sealed route's messages with every input
//! that made them, for a client written in another language. Each value is
//! computed here from its inputs by this crate. The `ohttp` and `bhttp`
//! crates, which share no code with it, then open each sealed request of the
//! file and read each message; `ohttp_interop.rs` has them open the answers.
//!
//! `X0NE_UPDATE_GOLDEN=1 cargo test -p x0ne-sdk --test sealed_route_vectors`
//! writes the file anew: a change of it is a change of the protocol.
//!
//! The file says nothing of whether a machine deserves its key: that is the
//! key document's verification (`attest.rs`), for which it holds the two
//! hashes to compare, not the evidence.

use std::io::Cursor;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use bhttp::{Message, StatusCode};
use ed25519_dalek::{Signer as _, SigningKey};
use ohttp::hpke::{Aead, Kdf, Kem};
use serde_json::{json, Value};
use x0ne_sdk::e2e::{self, Boot, Gateway};
use x0ne_sdk::usage::{self, UsageRecord};
use x0ne_sdk::{bhttp as our_bhttp, ohttp as our_ohttp};

const FILE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/sealed_route_vectors.json"
);
const SEED: [u8; 32] = [0x07; 32];
const SENT_AT: u64 = 1_766_556_000;
const QUESTION: &str = r#"{"model":"m","messages":[{"role":"user","content":"Is 5 Ω enough?"}]}"#;

fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(v: &Value) -> Vec<u8> {
    let s = v.as_str().unwrap();
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn unb64(v: &Value) -> Vec<u8> {
    STANDARD.decode(v.as_str().unwrap()).unwrap()
}

/// The message without its padding: every byte up to the last that is not
/// zero, and the empty trailer section's length after it.
fn without_padding(message: &[u8]) -> &[u8] {
    let last = message.iter().rposition(|b| *b != 0).unwrap();
    &message[..last + 2]
}

fn configurations() -> Value {
    let config = Gateway::from_seed(&SEED).key_config();
    let mut list = u16::try_from(config.len()).unwrap().to_be_bytes().to_vec();
    list.extend_from_slice(&config);

    let mut two_suites = config[..35].to_vec();
    two_suites.extend_from_slice(&[0, 8, 0, 1, 0, 1, 0, 1, 0, 3]);
    let mut other_cipher = config.clone();
    other_cipher[40] = 3;
    let mut other_kem = config.clone();
    other_kem[2] = 0x10;
    let mut low_order = config.clone();
    low_order[3..35].fill(0);
    let mut longer = config.clone();
    longer.push(0);
    let refused: Vec<Value> = [
        ("two suites, where one is expected", two_suites),
        ("ChaCha20-Poly1305", other_cipher),
        ("DHKEM(P-256, HKDF-SHA256)", other_kem),
        ("a public key of low order", low_order),
        ("a byte after the last suite", longer),
    ]
    .into_iter()
    .map(|(why, bytes)| {
        assert!(our_ohttp::KeyConfig::parse(&bytes).is_err(), "{why}");
        json!({ "why": why, "config_hex": hex(&bytes) })
    })
    .collect();
    json!({
        "seed_hex": hex(&SEED),
        "public_key_hex": hex(&config[3..35]),
        "config_hex": hex(&config),
        "config_list_hex": hex(&list),
        "refused": refused,
    })
}

fn bindings() -> Value {
    let config = Gateway::from_seed(&SEED).key_config();
    let (nonce, receipt_key) = ([0x21; 32], [0x22; 32]);
    let boot = Boot {
        nonce: [0x23; 32],
        tls_spki_sha256: [0x24; 32],
        config_sha256: [0x25; 32],
    };
    let evidence: [(&[u8], &[u8]); 2] = [(b"report 0", b"chain 0"), (b"report 1", b"chain 1")];
    let one = |gpus: &[(&[u8], &[u8])]| {
        let report_data = if gpus.is_empty() {
            e2e::key_binding(&config, &nonce, &receipt_key, &boot)
        } else {
            e2e::key_binding_gpu(&config, &nonce, &receipt_key, &boot, gpus)
        };
        let listed: Vec<Value> = gpus
            .iter()
            .map(|(r, c)| json!({ "report_hex": hex(r), "certificate_chain_hex": hex(c) }))
            .collect();
        json!({
            "config_hex": hex(&config),
            "client_nonce_hex": hex(&nonce),
            "receipt_public_key_hex": hex(&receipt_key),
            "boot_nonce_hex": hex(&boot.nonce),
            "tls_spki_sha256_hex": hex(&boot.tls_spki_sha256),
            "session_config_sha256_hex": hex(&boot.config_sha256),
            "gpus": listed,
            "gpu_nonce_hex": hex(&e2e::gpu_nonce(&config, &nonce, &receipt_key)),
            "report_data_hex": hex(&report_data),
        })
    };
    json!([one(&[]), one(&evidence[..1]), one(&evidence)])
}

/// One question sealed under `ikm`, and its answer under `nonce`.
fn exchange(name: &str, question: &str, ikm: u8, status: u16, answer: &str, nonce: u8) -> Value {
    let machine = Gateway::from_seed(&SEED);
    let key = our_ohttp::KeyConfig::parse(&machine.key_config()).unwrap();
    let request = e2e::chat_request(question.as_bytes(), SENT_AT).unwrap();
    let (sealed, pending) = our_ohttp::encapsulate_request(&key, &request, &[ikm; 32]).unwrap();
    let (opened, responder) = machine.open(&sealed).unwrap();
    assert_eq!(*opened.body, question.as_bytes());
    let sealed_answer = responder
        .seal(status, answer.as_bytes(), &[nonce; 16])
        .unwrap();
    let response = pending.decapsulate(&sealed_answer).unwrap();
    json!({
        "name": name,
        "request": {
            "body": question,
            "sent_at_unix": SENT_AT,
            "date": e2e::http_date(SENT_AT),
            "bhttp_hex": hex(without_padding(&request)),
            "padded_len": request.len(),
            "ephemeral_ikm_hex": hex(&[ikm; 32]),
            "encapsulated_b64": STANDARD.encode(&sealed),
        },
        "response": {
            "status": status,
            "body": answer,
            "bhttp_hex": hex(without_padding(&response)),
            "padded_len": response.len(),
            "response_nonce_hex": hex(&[nonce; 16]),
            "encapsulated_b64": STANDARD.encode(&sealed_answer),
        },
    })
}

fn exchanges() -> Value {
    let long = format!(r#"{{"text":"{}"}}"#, "Ω".repeat(2_100));
    json!([
        exchange("an answer", QUESTION, 0x31, 200, r#"{"text":"Yes."}"#, 0x41),
        exchange(
            "an answer past the first size",
            QUESTION,
            0x32,
            200,
            &long,
            0x42
        ),
        exchange(
            "a refusal, sealed like an answer",
            r#"{"model":"m","messages":[]}"#,
            0x33,
            400,
            r#"{"error":"no message"}"#,
            0x43
        ),
    ])
}

/// Answers to the first exchange that a client refuses: what it cannot
/// decrypt, then what decrypts and is not one padded response.
fn refused_answers() -> Value {
    let machine = Gateway::from_seed(&SEED);
    let key = our_ohttp::KeyConfig::parse(&machine.key_config()).unwrap();
    let request = e2e::chat_request(QUESTION.as_bytes(), SENT_AT).unwrap();
    let (sealed, pending) = our_ohttp::encapsulate_request(&key, &request, &[0x31; 32]).unwrap();
    let (sk, _) = x0ne_sdk::hpke::derive_key_pair(&SEED);
    let (_, server) = our_ohttp::decapsulate_request(&sk, e2e::KEY_ID, &sealed).unwrap();
    let genuine = e2e::chat_response(200, br#"{"text":"Yes."}"#).unwrap();
    let seal = |inner: &[u8]| server.encapsulate(inner, &[0x41; 16]).unwrap();

    let whole = seal(&genuine);
    let mut flipped = whole.clone();
    *flipped.last_mut().unwrap() ^= 1;
    let mut nonce = whole.clone();
    nonce[0] ^= 1;
    let mut padding = genuine.clone();
    *padding.last_mut().unwrap() = 1;
    let mut trailers = genuine.clone();
    let end = without_padding(&genuine).len();
    trailers[end - 1..end + 4].copy_from_slice(&[4, 1, b'a', 1, b'b']);
    let mut informational = genuine.clone();
    informational[1..3].copy_from_slice(&[0x40, 100]);
    let mut a_request = genuine.clone();
    a_request[0] = 0;
    let refused: Vec<Value> = [
        ("decrypt", "the last bit of the tag changed", flipped),
        ("decrypt", "a bit of the response nonce changed", nonce),
        (
            "decrypt",
            "cut by one byte",
            whole[..whole.len() - 1].to_vec(),
        ),
        ("decrypt", "the response nonce alone", whole[..16].to_vec()),
        ("message", "padding that is not zeros", seal(&padding)),
        ("message", "a trailer section", seal(&trailers)),
        ("message", "an informational status", seal(&informational)),
        (
            "message",
            "a request where a response is due",
            seal(&a_request),
        ),
    ]
    .into_iter()
    .map(|(stage, why, bytes)| {
        match pending.decapsulate(&bytes) {
            Err(_) => assert_eq!(stage, "decrypt", "{why}"),
            Ok(inner) => {
                assert_eq!(stage, "message", "{why}");
                assert!(our_bhttp::Response::decode(&inner).is_err(), "{why}");
            }
        }
        json!({ "stage": stage, "why": why, "encapsulated_b64": STANDARD.encode(&bytes) })
    })
    .collect();
    Value::Array(refused)
}

fn usage_records() -> Value {
    let session = SigningKey::from_bytes(&[0x51; 32]);
    let session_pubkey = session.verifying_key().to_bytes();
    let record = UsageRecord {
        prompt_tokens: 12,
        completion_tokens: 345,
        model_digest: [0x52; 32],
        session_pubkey,
        reference: [0x53; 32],
        receipt_sha256: [0x54; 32],
    };
    let zero = UsageRecord::zero([0x52; 32], session_pubkey, [0x53; 32]);
    let signed = |record: &UsageRecord| {
        let body = record.body();
        let header = usage::header_value(&body, &session.sign(&usage::message(&body)).to_bytes());
        assert_eq!(
            usage::check(
                &header,
                &session_pubkey,
                &[0x53; 32],
                Some(&hex(&[0x52; 32]))
            ),
            Ok(*record)
        );
        json!({
            "prompt_tokens": record.prompt_tokens,
            "completion_tokens": record.completion_tokens,
            "model_digest_hex": hex(&record.model_digest),
            "session_public_key_hex": hex(&record.session_pubkey),
            "reference_hex": hex(&record.reference),
            "receipt_sha256_hex": hex(&record.receipt_sha256),
            "body_hex": hex(&body),
            "header": header,
        })
    };
    json!({
        "signed_prefix_hex": hex(usage::USAGE_DOMAIN),
        "records": [signed(&record), signed(&zero)],
    })
}

fn vectors() -> Value {
    json!({
        "about": [
            "Test vectors of x0ne's sealed route: RFC 9180, RFC 9458 and RFC 9292 with the values below.",
            "Every key, nonce and seed here is public and for tests: never use one of them.",
            "Names in _hex are hexadecimal, names in _b64 are standard base64 with padding.",
            "seed_hex: the machine's key pair is RFC 9180 DeriveKeyPair of it. ephemeral_ikm_hex: the client's, likewise.",
            "bhttp_hex is followed by zeros up to padded_len bytes: 4096, or the next power of two.",
            "report_data_hex is what the machine's TDX quote must carry for that key, that nonce and that boot.",
            "refused_answers answer the first exchange."
        ],
        "key_configuration": configurations(),
        "bindings": bindings(),
        "exchanges": exchanges(),
        "refused_answers": refused_answers(),
        "usage": usage_records(),
    })
}

fn kept() -> Value {
    serde_json::from_slice(&std::fs::read(FILE).unwrap()).unwrap()
}

#[test]
fn the_file_is_what_this_crate_computes() {
    let computed = vectors();
    if std::env::var_os("X0NE_UPDATE_GOLDEN").is_some() {
        let mut text = serde_json::to_string_pretty(&computed).unwrap();
        text.push('\n');
        std::fs::write(FILE, text).unwrap();
    }
    let kept = kept();
    for (name, value) in computed.as_object().unwrap() {
        assert!(kept[name] == *value, "{name} is not what the file holds");
    }
    assert_eq!(kept.as_object().unwrap().len(), 6);
}

/// The file alone, read by the other implementation as a machine would.
#[test]
fn another_implementation_opens_what_the_file_holds() {
    let kept = kept();
    let key = &kept["key_configuration"];
    let config = ohttp::KeyConfig::derive(
        e2e::KEY_ID,
        Kem::X25519Sha256,
        vec![ohttp::SymmetricSuite::new(Kdf::HkdfSha256, Aead::Aes128Gcm)],
        &unhex(&key["seed_hex"]),
    )
    .unwrap();
    assert_eq!(config.encode().unwrap(), unhex(&key["config_hex"]));
    let list = ohttp::KeyConfig::encode_list(std::slice::from_ref(&config)).unwrap();
    assert_eq!(list, unhex(&key["config_list_hex"]));

    let gateway = ohttp::Server::new(config).unwrap();
    for exchange in kept["exchanges"].as_array().unwrap() {
        let request = &exchange["request"];
        let (inner, _) = gateway
            .decapsulate(&unb64(&request["encapsulated_b64"]))
            .unwrap();
        let read = same_message(&inner, request);
        assert_eq!(
            read.header().get(b"date"),
            Some(request["date"].as_str().unwrap().as_bytes())
        );
        let response = &exchange["response"];
        let mut inner = unhex(&response["bhttp_hex"]);
        inner.resize(
            usize::try_from(response["padded_len"].as_u64().unwrap()).unwrap(),
            0,
        );
        let read = same_message(&inner, response);
        assert_eq!(
            read.control().status().map(StatusCode::code).map(u64::from),
            response["status"].as_u64()
        );
    }
}

/// `inner` is the message `said` describes, as the other implementation reads it.
fn same_message(inner: &[u8], said: &Value) -> Message {
    let bhttp = unhex(&said["bhttp_hex"]);
    assert_eq!(said["padded_len"].as_u64(), Some(inner.len() as u64));
    assert_eq!(inner[..bhttp.len()], bhttp);
    assert!(inner[bhttp.len()..].iter().all(|b| *b == 0));
    let read = Message::read_bhttp(&mut Cursor::new(&bhttp[..])).unwrap();
    assert_eq!(read.content(), said["body"].as_str().unwrap().as_bytes());
    read
}
