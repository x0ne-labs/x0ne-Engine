//! OpenPGP keys and detached signatures (`openpgp::Cert`), as the engine
//! reads a signed reference and the archive key that signs it. Whoever serves
//! the reference holds the signature and the signed bytes; the keyring is
//! pinned by the build and read here for panics.
//!
//! The first byte picks the case:
//! - 0: a signature over the TEST reference, under the TEST keyring;
//! - 1: a signed file under the intact signature;
//! - 2: a keyring (`Cert::parse` and `parse_strict`) that then checks the
//!   intact signature;
//! - 3: a keyring and a signature, split at the next two bytes.
//!
//! Held, beyond "no panic": a signature that verifies names the signer of
//! the intact one, and no longer verifies once the signed bytes change; a
//! changed file does not verify under the intact signature; a keyring that
//! verifies the intact signature holds the same two keys.

#![no_main]

use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;
use x0ne_infer::openpgp::{Cert, Signer};

const KEYRING: &[u8] =
    include_bytes!("../../x0ne-infer/tests/archive_key/test-archive-keyring.gpg");
const DATA: &[u8] = include_bytes!("../../x0ne-infer/tests/archive_key/reference.json");
const SIG: &[u8] = include_bytes!("../../x0ne-infer/tests/archive_key/reference.json.sig");
/// 2026-10-17, the day after the fixtures were made (hostile_bytes_tests.rs).
const NOW: u64 = 1_792_108_800 + 86_400;

fn fixed() -> &'static (Cert, Signer) {
    static F: OnceLock<(Cert, Signer)> = OnceLock::new();
    F.get_or_init(|| {
        let cert = Cert::parse(KEYRING).expect("GnuPG's keyring parses");
        let signer = cert.verify_detached(DATA, SIG, NOW).expect("GnuPG's signature verifies");
        (cert, signer)
    })
}

/// `DATA` with one bit flipped at a place picked by `at`.
fn changed_data(at: usize) -> Vec<u8> {
    let mut d = DATA.to_vec();
    let i = at % d.len();
    d[i] ^= 1 << (at % 8);
    d
}

fn same_keys(a: &Signer, b: &Signer) -> bool {
    (a.primary_fingerprint.as_str(), a.subkey_fingerprint.as_str())
        == (b.primary_fingerprint.as_str(), b.subkey_fingerprint.as_str())
}

fuzz_target!(|data: &[u8]| {
    let Some((&case, rest)) = data.split_first() else {
        return;
    };
    let (cert, control) = fixed();
    match case % 4 {
        0 => {
            if let Ok(s) = cert.verify_detached(DATA, rest, NOW) {
                assert!(same_keys(&s, control), "a signature names another signer");
                assert!(
                    cert.verify_detached(&changed_data(rest.len()), rest, NOW).is_err(),
                    "a signature verifies a changed file"
                );
            }
        }
        1 => {
            let r = cert.verify_detached(rest, SIG, NOW);
            assert!(r.is_err() || rest == DATA, "a changed file verifies under the intact signature");
        }
        2 => {
            let _ = Cert::parse_strict(rest);
            if let Ok(k) = Cert::parse(rest) {
                if let Ok(s) = k.verify_detached(DATA, SIG, NOW) {
                    assert!(same_keys(&s, control), "a changed keyring verifies under other keys");
                }
            }
        }
        _ => {
            if rest.len() < 2 {
                return;
            }
            let at = usize::from(u16::from_le_bytes([rest[0], rest[1]]));
            let (keyring, sig) = rest[2..].split_at(at.min(rest.len() - 2));
            if let Ok(k) = Cert::parse(keyring) {
                if k.verify_detached(DATA, sig, NOW).is_ok() {
                    assert!(
                        k.verify_detached(&changed_data(at), sig, NOW).is_err(),
                        "a signature verifies a changed file"
                    );
                }
            }
        }
    }
});
