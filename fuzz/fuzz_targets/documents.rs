//! The JSON documents a deployment publishes and the engine reads: reference
//! measurements (`reference::parse`, `snp_reference::parse`), the published
//! measurements (`measurements::parse`), model configurations, model keys,
//! shard indexes, the cloud configuration, the transparency log's pin files,
//! the model catalog, and inference receipts. Whoever serves the reference
//! or the model files writes them; a receipt comes from the engine that
//! answered.
//!
//! The first byte picks the case:
//! - 0: bytes read as every document, as hostile_text_tests.rs does;
//! - 1: a receipt, verified alone and against the intact payload;
//! - 2: a payload, verified under the intact receipt;
//! - 3: the intact receipt with up to eight bytes replaced (`edited`), at
//!   offsets and with values the input picks, verified alone.
//!
//! Held, beyond "no panic": a receipt that verifies against the intact
//! payload reads as the intact one, its signature aside (`unsigned`); the
//! intact receipt, edited, verifies only while it reads as the intact one,
//! its signature aside; a payload that verifies under the intact receipt is
//! the intact payload. A receipt is verified under the session key it
//! carries, so another inference's receipt verifies alone: only case 3,
//! whose receipt is the intact one edited, holds `verify_signed` to it.

#![no_main]

use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;
use x0ne_infer::receipt::{self, InferenceReceipt};

const PAYLOAD: &[u8] =
    include_bytes!("../../x0ne-infer/tests/receipts/receipt_before_tcb_disclosure.payload.json");
const RECEIPT: &str =
    include_str!("../../x0ne-infer/tests/receipts/receipt_before_tcb_disclosure.receipt.json");

fn intact() -> &'static (InferenceReceipt, Vec<u8>) {
    static R: OnceLock<(InferenceReceipt, Vec<u8>)> = OnceLock::new();
    R.get_or_init(|| {
        let r: InferenceReceipt = serde_json::from_str(RECEIPT).expect("a receipt");
        assert!(receipt::verify_signed(&r) && receipt::verify_signed_payload(PAYLOAD, &r));
        let u = unsigned(&r);
        assert_eq!(
            u, PAYLOAD,
            "the payload is the receipt without its signature"
        );
        (r, u)
    })
}

/// What a receipt's signature covers: the receipt without its signature,
/// written as `receipt::signable_bytes` writes it.
fn unsigned(r: &InferenceReceipt) -> Vec<u8> {
    let mut u = r.clone();
    u.signature_hex = String::new();
    serde_json::to_vec(&u).expect("a receipt is JSON")
}

/// At most this many bytes of the intact receipt are replaced: too few to
/// write another signature (128 hex digits) in place of the intact one's.
const MAX_EDITS: usize = 8;

/// `intact` with up to `MAX_EDITS` bytes replaced: each three bytes of
/// `edits` are an offset (two bytes, little-endian, modulo the length) and
/// the byte written there.
fn edited(intact: &[u8], edits: &[u8]) -> Vec<u8> {
    let mut out = intact.to_vec();
    for e in edits.chunks_exact(3).take(MAX_EDITS) {
        let at = usize::from(u16::from_le_bytes([e[0], e[1]])) % out.len();
        out[at] = e[2];
    }
    out
}

fn read_as_every_document(bytes: &[u8]) {
    use x0ne_infer as i;
    let _ = i::reference::parse(bytes);
    let _ = i::snp_reference::parse(bytes);
    let _ = i::arch::DecoderConfig::parse(bytes);
    let _ = i::model_spec::parse_qwen3_config(bytes);
    let _ = i::model_key::Wrapped::parse(bytes);
    let _ = i::model_key::Grant::parse(bytes);
    let _ = i::model_key::ReleasePolicy::parse(bytes);
    let _ = i::channel_key::KeyRequest::parse(bytes);
    let _ = i::shards::Index::parse(bytes);
    let _ = i::nras_http::NrasKey::parse(bytes);
    if let Ok(loaded) = i::cloud_config::parse(bytes) {
        let _ = format!("{loaded:?}");
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        let _ = i::measurements::parse(text, "0.2.3", "a test");
        let _ = i::tlog_ops::PinFile::parse(text);
        let _ = i::tlog_ops::Secret::parse(text);
        let _ = i::registry::catalog::Catalog::parse(text);
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&case, rest)) = data.split_first() else {
        return;
    };
    let (receipt_intact, unsigned_intact) = intact();
    match case % 4 {
        0 => read_as_every_document(rest),
        1 => {
            let Ok(r) = serde_json::from_slice::<InferenceReceipt>(rest) else {
                return;
            };
            let _ = receipt::verify_signed(&r);
            assert!(
                !receipt::verify_signed_payload(PAYLOAD, &r) || unsigned(&r) == *unsigned_intact,
                "a changed receipt verifies against the payload of the intact one"
            );
        }
        2 => {
            assert!(
                !receipt::verify_signed_payload(rest, receipt_intact) || rest == PAYLOAD,
                "a changed payload verifies under the intact receipt"
            );
        }
        _ => {
            let bytes = edited(RECEIPT.as_bytes(), rest);
            let Ok(r) = serde_json::from_slice::<InferenceReceipt>(&bytes) else {
                return;
            };
            assert!(
                !receipt::verify_signed(&r) || unsigned(&r) == *unsigned_intact,
                "an edited receipt verifies"
            );
        }
    }
});
