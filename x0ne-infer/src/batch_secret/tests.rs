//! The batch key of a caller-sealed request: keyed by a secret of the TD's
//! own boot that never leaves it, bound to that boot, one key per secret on
//! that boot, and a request with no valid secret alone.

use super::*;
use crate::backend::BatchKey;
use crate::binding::{BindingV2, SessionIdentity};
use crate::cloud_config::hex;
use hmac::{Hmac, KeyInit};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// 32 bytes of the system's random source, as a TD draws its boot nonce and
/// receipt key (`main.rs`, `urandom32`).
fn drawn() -> [u8; 32] {
    use std::io::Read;
    let mut b = [0u8; 32];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .expect("/dev/urandom");
    b
}

/// The binding of one boot of a TD under the session config `config`: its
/// receipt key and boot nonce drawn now, its TLS key fixed.
fn boot_under(config: [u8; 32]) -> BindingV2 {
    let identity = SessionIdentity::generate(drawn(), drawn());
    BindingV2::of(&identity, [0x54; 32], config)
}

/// One boot of a TD: its binding and the batch key it draws.
fn a_boot(config: [u8; 32]) -> (BootKey, BindingV2) {
    (BootKey::draw().expect("a boot key"), boot_under(config))
}

/// A chat body whose `x0ne` options are `x0ne`.
fn body_with(x0ne: Value) -> Value {
    json!({
        "messages": [{ "role": "user", "content": "t1 t2 t3" }],
        "max_tokens": 4,
        "x0ne": x0ne,
    })
}

/// The message the key's MAC covers: the sheet's separator, the binding's
/// four fields, the secret.
fn message(boot: &BindingV2, secret: &[u8]) -> Vec<u8> {
    let mut m = DOMAIN.to_vec();
    for field in [
        boot.session_nonce,
        boot.session_pubkey,
        boot.tls_spki_sha256,
        boot.config_sha256,
    ] {
        m.extend_from_slice(&field);
    }
    m.extend_from_slice(secret);
    m
}

/// HMAC-SHA256 of `m` under `key`.
fn mac(key: &[u8], m: &[u8]) -> [u8; 32] {
    let mut h = <Hmac<Sha256> as KeyInit>::new_from_slice(key).unwrap();
    h.update(m);
    h.finalize().into_bytes().into()
}

/// SECURITY, invariant 5 (one boot): one secret on one boot is one key,
/// whatever else the request says, and that key is HMAC-SHA256 under the
/// boot's own key of "x0ne batch key v1" || nonce || receipt key || TLS key
/// || config || secret. A failure is a key drawn per request (two requests
/// of one caller never share a step) or a key of other bytes.
#[test]
fn one_boot_and_one_secret_give_one_key() {
    let (key, boot) = a_boot([0x43; 32]);
    let secret = drawn();
    let first = derive(&key, &boot, &secret);
    assert!(matches!(first, BatchKey::Sealed(_)), "{first:?}");
    assert_eq!(derive(&key, &boot, &secret), first, "derived twice");
    assert_eq!(DOMAIN, b"x0ne batch key v1");
    // The construction, on a boot key the test knows.
    let known = BootKey::of(&[0x07; 32]).unwrap();
    assert_eq!(
        derive(&known, &boot, &secret),
        BatchKey::Sealed(mac(&[0x07; 32], &message(&boot, &secret)))
    );
    // Two sealed bodies of one caller: other prompts, other options.
    let mut one = body_with(json!({ "batch_secret": hex(&secret) }));
    let mut two = json!({
        "messages": [{ "role": "user", "content": "t9" }],
        "temperature": 0.7,
        "x0ne": { "reference": "ab".repeat(32), "batch_secret": hex(&secret) },
    });
    assert_eq!(take(&key, &boot, &mut one), first);
    assert_eq!(take(&key, &boot, &mut two), first);
}

/// SECURITY, invariant 5 (two boots): two boots of a TD under one session
/// config, byte for byte, draw two boot keys, two receipt keys and two boot
/// nonces: one secret gives them two keys; so do two boot keys over one
/// binding. Each field of the binding moves the key on its own, and so does
/// the secret. A failure is a key a config alone decides (two TDs of one
/// config would share a key), or a field left out of the derivation.
#[test]
fn two_boots_of_one_config_give_one_secret_two_keys() {
    let config = [0x43; 32];
    let ((ka, a), (kb, b)) = (a_boot(config), a_boot(config));
    assert_eq!(
        (a.tls_spki_sha256, a.config_sha256),
        (b.tls_spki_sha256, b.config_sha256)
    );
    let secret = drawn();
    let first = derive(&ka, &a, &secret);
    assert!(matches!(first, BatchKey::Sealed(_)), "{first:?}");
    assert_ne!(first, derive(&kb, &b, &secret), "two boots, one key");
    assert_ne!(first, derive(&kb, &a, &secret), "two boot keys, one key");
    let flip = |mut f: [u8; 32]| {
        f[0] ^= 1;
        f
    };
    for (field, moved) in [
        (
            "the boot nonce",
            BindingV2 {
                session_nonce: flip(a.session_nonce),
                ..a
            },
        ),
        (
            "the receipt key",
            BindingV2 {
                session_pubkey: flip(a.session_pubkey),
                ..a
            },
        ),
        (
            "the TLS key",
            BindingV2 {
                tls_spki_sha256: flip(a.tls_spki_sha256),
                ..a
            },
        ),
        (
            "the session config",
            BindingV2 {
                config_sha256: flip(a.config_sha256),
                ..a
            },
        ),
    ] {
        assert_ne!(derive(&ka, &moved, &secret), first, "{field} left out");
    }
    assert_ne!(
        derive(&ka, &a, &flip(secret)),
        first,
        "two secrets, one key"
    );
}

/// SECURITY: the key cannot be computed outside the TD. A caller holds its
/// secret and the attestation document, which publishes the binding's four
/// fields: no hash of those and the secret, keyed or not by a published
/// field, gives the TD's key; the boot key that does is drawn in the TD,
/// held out of swap and core dumps (`harden::SecretBytes`), and has no
/// accessor but the derivation. A failure is a key a caller or a carrier
/// can recompute.
#[test]
fn the_key_cannot_be_computed_outside_the_td() {
    let (key, boot) = a_boot([0x43; 32]);
    let secret = drawn();
    let BatchKey::Sealed(td) = derive(&key, &boot, &secret) else {
        panic!("a valid secret gives a sealed key");
    };
    let m = message(&boot, &secret);
    let public: Vec<(&str, [u8; 32])> = vec![
        ("SHA-256 of the message", Sha256::digest(&m).into()),
        ("HMAC under no key", mac(&[], &m)),
        ("HMAC under zero bytes", mac(&[0; 32], &m)),
        ("HMAC under the boot nonce", mac(&boot.session_nonce, &m)),
        ("HMAC under the receipt key", mac(&boot.session_pubkey, &m)),
        ("HMAC under the TLS key", mac(&boot.tls_spki_sha256, &m)),
        ("HMAC under the config", mac(&boot.config_sha256, &m)),
        ("HMAC under the secret", mac(&secret, &m)),
    ];
    for (what, outside) in public {
        assert_ne!(outside, td, "{what} is the TD's key");
    }
    assert_ne!(
        key.backing(),
        crate::harden::Backing::Heap,
        "the boot key on the heap"
    );
}

/// SECURITY: the hashers that see a secret zero their state as they drop:
/// SHA-256's core and buffer (and so the two cores and the buffer of the
/// HMAC over them) are `ZeroizeOnDrop` in this build. A failure does not
/// compile.
///
/// The trait alone does not tell who turned the feature on: `rsa` turns on
/// `sha2`'s too (`cargo tree -e features -i sha2`, 2026-12-17). This crate's
/// own manifest asks for it, for `sha2` and for `hmac`, so that no change of
/// another crate's features takes it away.
#[test]
fn the_hashers_that_see_a_secret_zero_their_state_on_drop() {
    fn wiped<T: zeroize::ZeroizeOnDrop>() {}
    wiped::<Sha256>();
    wiped::<sha2::block_api::Sha256VarCore>();
    let manifest: toml::Table = include_str!("../../Cargo.toml").parse().unwrap();
    for dep in ["sha2", "hmac"] {
        let features: Vec<&str> = manifest["dependencies"][dep]
            .get("features")
            .and_then(toml::Value::as_array)
            .map(|f| f.iter().filter_map(toml::Value::as_str).collect())
            .unwrap_or_default();
        assert!(
            features.contains(&"zeroize"),
            "x0ne-infer's {dep} without its zeroize feature: {features:?}"
        );
    }
}

/// SECURITY, invariant 3: a sealed request with no secret, or one that is
/// not 32 bytes in 64 lowercase hex digits, or 32 zero bytes, is alone: a
/// key of its own, equal to no other request's, the next one with the same
/// value included. The field leaves the body whatever it held, so the chat
/// validator never reads it. A failure is a malformed or forgotten secret
/// that puts two requests in one step, or a field left for the validator to
/// refuse (and quote) on the sealed path.
#[test]
fn a_request_with_no_valid_secret_is_alone_and_the_field_is_gone() {
    let (bk, boot) = a_boot([0x43; 32]);
    // Letters in it: its upper case differs.
    let secret = [0xab; 32];
    let text = hex(&secret);
    let cases: Vec<(&str, Option<Value>)> = vec![
        ("absent", None),
        ("null", Some(Value::Null)),
        ("a number", Some(json!(7))),
        ("the bytes as an array", Some(json!(secret.to_vec()))),
        ("an object", Some(json!({ "hex": text }))),
        ("empty", Some(json!(""))),
        ("63 hex digits", Some(json!(text[..63]))),
        ("65 hex digits", Some(json!(format!("{text}0")))),
        ("31 bytes", Some(json!(hex(&secret[..31])))),
        ("33 bytes", Some(json!(format!("{text}ab")))),
        ("upper case", Some(json!(text.to_uppercase()))),
        ("not hex", Some(json!("zz".repeat(32)))),
        ("a space in it", Some(json!(format!(" {}", &text[1..])))),
        ("32 zero bytes", Some(json!("00".repeat(32)))),
    ];
    for (what, value) in cases {
        let mut keys = Vec::new();
        for _ in 0..2 {
            let mut x0ne = json!({ "reference": "cd".repeat(32) });
            if let Some(v) = &value {
                x0ne[FIELD] = v.clone();
            }
            let mut body = body_with(x0ne);
            let key = take(&bk, &boot, &mut body);
            assert!(matches!(key, BatchKey::Alone(_)), "{what}: {key:?}");
            assert!(body["x0ne"].get(FIELD).is_none(), "{what}: left in {body}");
            assert_eq!(body["x0ne"]["reference"], "cd".repeat(32), "{what}");
            keys.push(key);
        }
        assert_ne!(keys[0], keys[1], "{what}: two requests share a key");
    }
    // The bytes themselves: none, 31, 33, 32 zero bytes.
    let long = [secret.as_slice(), &[1]].concat();
    for (what, bad) in [
        ("no byte", &[][..]),
        ("31 bytes", &secret[..31]),
        ("33 bytes", &long[..]),
        ("32 zero bytes", &[0u8; 32][..]),
    ] {
        let key = derive(&bk, &boot, bad);
        assert!(matches!(key, BatchKey::Alone(_)), "{what}: {key:?}");
    }
    // One byte that is not zero is enough: entropy is not judged here.
    let mut one = [0u8; 32];
    one[31] = 1;
    assert!(matches!(derive(&bk, &boot, &one), BatchKey::Sealed(_)));
    // A body with no options, or options that are not an object: untouched.
    for odd in [
        json!({ "messages": [{ "role": "user", "content": "t1" }] }),
        body_with(json!("not an object")),
        json!("not an object either"),
    ] {
        let mut body = odd.clone();
        assert!(matches!(take(&bk, &boot, &mut body), BatchKey::Alone(_)));
        assert_eq!(body, odd);
    }
}

/// SECURITY, invariant 5 (the secret kept nowhere): taken, the secret is
/// out of the body, which keeps its other options, and the validator then
/// reads the body as a chat request; the key is not the secret. On a route
/// that takes no secret (`/v1`, a sealed path that does not batch by
/// secret) the validator refuses the field by its name, never quoting its
/// value. A failure is a secret that reaches the chat handler, a log or a
/// refusal's text.
#[test]
fn the_secret_leaves_the_body_and_no_refusal_quotes_it() {
    let (bk, boot) = a_boot([0x43; 32]);
    let secret = drawn();
    let text = hex(&secret);
    let sealed = body_with(json!({ FIELD: text, "reference": "ef".repeat(32) }));
    let (status, refused) = crate::openai::request::parse_chat_request(sealed.clone())
        .expect_err("the validator takes no batch secret");
    assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
    assert!(refused.contains("x0ne.batch_secret"), "{refused}");
    assert!(!refused.contains(&text), "the refusal quotes the secret");
    let mut body = sealed;
    let key = take(&bk, &boot, &mut body);
    let BatchKey::Sealed(bytes) = key else {
        panic!("{key:?}");
    };
    assert_ne!(bytes, secret);
    assert!(!body.to_string().contains(&text), "{body}");
    assert_eq!(body["x0ne"], json!({ "reference": "ef".repeat(32) }));
    let req = crate::openai::request::parse_chat_request(body).expect("a chat request");
    assert_eq!(req.max_tokens, 4);
}
