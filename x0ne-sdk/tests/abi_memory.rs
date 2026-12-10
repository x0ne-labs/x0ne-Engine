//! What the C ABI holds while it reads a `tlog_consistency` it will not
//! take: its length is read in the JSON as the caller wrote it, before a
//! character of it is decoded, so that a body of megabytes of escaped
//! newlines is never unescaped into memory. Counted by this binary's
//! allocator; the one test in it, so that no other test allocates while it
//! counts. `abi::call` is the gateway's way in, which no `MAX_INPUT_BYTES`
//! bounds.

use serde_json::json;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use x0ne_sdk::abi::{self, OP_VERIFY_KEY};

/// The system's allocator, with the bytes held now and the most held since
/// `PEAK` was last set.
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes to `System` with the caller's arguments; the
// counters are atomics and allocate nothing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc`, passed on.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = LIVE.fetch_add(layout.size(), Relaxed) + layout.size();
            PEAK.fetch_max(now, Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract for `dealloc`, passed on.
        unsafe { System.dealloc(ptr, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The reference of the 2026-10-18 run with RTMR0 pinned, as `abi.rs` uses it.
const REFERENCE: &str =
    include_str!("../../x0ne-infer/tests/run_fixtures/x0ne-cvm-0.2.3-rtmr0-pinned.json");
const NOW: u64 = 1_800_000_000;

fn b64(b: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(b)
}

/// A request to OP_VERIFY_KEY, as `abi.rs` builds one, whose
/// `tlog_consistency` is `old 2` and `newlines` newlines: in JSON, two
/// characters each.
fn request(newlines: usize) -> Vec<u8> {
    use x0ne_sdk::attest::TestLog;
    let mut log = TestLog::new();
    log.append(b"entry 0");
    log.append(REFERENCE.as_bytes());
    let remembered = log.checkpoint_note(NOW);
    log.append(b"entry 2");
    let (sig, _) = x0ne_sdk::attest::sign_reference_under_test_keys(REFERENCE.as_bytes(), NOW);
    let config = x0ne_sdk::e2e::Gateway::from_seed(&[0x31; 32]).key_config();
    serde_json::to_vec(&json!({
        "document": {
            "schema": x0ne_sdk::attest::KEY_SCHEMA,
            "key_config_b64": b64(&config),
            "session_pubkey_hex": format!("03{}", "00".repeat(31)),
            "session_config_b64": "",
            "boot_nonce_hex": "09".repeat(32),
            "tls_spki_sha256_hex": "54".repeat(32),
            "quote_b64": "",
            "ccel_b64": "",
        },
        "collateral": {
            "tcb_info": "", "tcb_info_chain_pem": "", "qe_identity": "",
            "qe_identity_chain_pem": "", "pck_crl_der_b64": "",
            "root_ca_crl_der_b64": "", "gce_endorsement_b64": "",
        },
        "policy": {
            "reference_json": REFERENCE,
            "reference_sig_b64": b64(&sig),
            "reference_tlog_proof": log.proof(1, NOW),
            "reference_keys": "test",
            "machine_type": "a3-highgpu-1g",
            "model_digest_hex": "ab".repeat(32),
            "attest": "cpu+gpu",
        },
        "client_nonce_hex": "11".repeat(32),
        "now": NOW,
        "tlog_checkpoint": remembered,
        "tlog_consistency": format!("old 2{}", "\n".repeat(newlines)),
    }))
    .unwrap()
}

/// SECURITY: 8 MiB of escaped newlines in `tlog_consistency` (4 MiB once
/// decoded, 60 times the cap) are refused with 100 at `log-consistency`,
/// and the call holds less than 1 MiB beyond its input while it refuses.
#[test]
fn a_consistency_body_past_its_cap_is_refused_before_it_is_decoded() {
    let input = request(4 << 20);
    assert!(input.len() > 8 << 20);
    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    let out = abi::call(OP_VERIFY_KEY, &input);
    let held = PEAK.load(Relaxed) - before;
    println!("{held} bytes held beyond an input of {} bytes", input.len());
    assert_eq!(
        (out["code"].as_i64(), out["step"].as_str()),
        (Some(100), Some("log-consistency")),
        "{out}"
    );
    assert!(held < 1 << 20, "{held} bytes held while refusing");
}
