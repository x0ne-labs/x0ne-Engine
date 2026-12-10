// SPDX-License-Identifier: Apache-2.0
//! The x0ne archive key, pinned in this binary: its signing subkey signs
//! every image reference the relay accepts. The maintainer generates it
//! offline: an Ed25519 primary and one Ed25519 signing subkey bound to it.
//! A build carries the public part and the primary's fingerprint, and
//! nothing at run time adds a key.
//!
//! A release relay of this tree that checks the reference's signature,
//! built before the signing ceremony without debug assertions and without
//! `test-archive-key`, pins no key (its `RELEASE` is None), refuses every
//! reference with 99 and says so. A debug
//! build with `test-archive-key` pins a TEST key instead, and the verdict
//! names it TEST. Without debug assertions the feature pins nothing: the
//! release test build and the release `cloud_probe` keep `RELEASE`.
//!
//! The key carries the floor of the images it admits
//! (`Anchor::min_image_version`): `reference::MIN_IMAGE_VERSION` for the
//! release key, and for the TEST key the floor of the test fixtures, which
//! name images a release relay refuses.

use crate::openpgp::{Cert, Signer};

/// A public key and the fingerprint written down at its generation.
pub struct Pin {
    /// The `primary` line of the ceremony's `public/FINGERPRINTS`.
    pub primary_fingerprint: &'static str,
    /// The ceremony's `public/x0ne-archive-keyring.gpg`, binary.
    pub keyring: &'static [u8],
}

/// The release pin of the signing ceremony, written on 2026-12-02 by
/// scripts/pin-archive-key.sh. A tree made before it had None.
pub const RELEASE: Option<Pin> = Some(Pin {
    primary_fingerprint: "4ABAB3DA15976EB6054D030B2467A45BD3127429",
    keyring: include_bytes!("../archive-key/x0ne-archive-keyring.gpg"),
});

#[cfg_attr(all(feature = "test-archive-key", debug_assertions), allow(dead_code))]
const NO_KEY: &str = "this build pins no x0ne archive key: it was built before the signing \
     ceremony, so it verifies no image reference; a build made after the ceremony pins the \
     key, and no flag replaces it";

/// The key every reference must be signed by, or why there is none, and the
/// oldest image a reference signed by it may name.
pub struct Anchor(Result<Cert, String>, &'static str);

impl Anchor {
    pub fn production() -> Self {
        // `cargo test --release` and release examples carry the feature too
        // (self dev-dependency): only a debug build may pin the TEST key.
        #[cfg(all(feature = "test-archive-key", debug_assertions))]
        {
            Anchor(
                Cert::parse(&test_key::keyring()),
                test_key::MIN_IMAGE_VERSION,
            )
        }
        #[cfg(not(all(feature = "test-archive-key", debug_assertions)))]
        {
            Anchor(
                match &RELEASE {
                    Some(pin) => pinned(pin),
                    None => Err(NO_KEY.into()),
                },
                crate::reference::MIN_IMAGE_VERSION,
            )
        }
    }

    /// The pinned key, or why this build has none (no pin, or a broken one):
    /// then every reference is refused, whatever its signature.
    pub fn key(&self) -> Result<&Cert, String> {
        self.0.as_ref().map_err(Clone::clone)
    }

    /// `data` signed by a live signing subkey of the pinned key, at `now`.
    pub fn verify(&self, data: &[u8], signature: &[u8], now_unix: u64) -> Result<Signer, String> {
        let cert = self.key()?;
        cert.verify_detached(data, signature, now_unix)
            .map_err(|e| format!("{e} (pinned archive key {})", cert.primary_fingerprint()))
    }

    /// The oldest image a reference signed by this key may name: the loaders
    /// refuse an older one once it is signed, logged and parsed
    /// (`reference::require_not_retired`). The release key retires every
    /// image below `reference::MIN_IMAGE_VERSION`. The TEST key, which anyone
    /// can sign with, retires none of the images its fixtures name.
    pub fn min_image_version(&self) -> &'static str {
        self.1
    }
}

/// The key a build trusts: `read`, and no user ID that says REHEARSAL, in
/// any case. A rehearsal of the ceremony pins its throwaway key in a
/// throwaway clone (scripts/pin-archive-key.sh, ALLOW_REHEARSAL_KEY=1); a
/// build of such a tree refuses the key, as it refuses a TEST key.
pub fn pinned(pin: &Pin) -> Result<Cert, String> {
    let cert = read(pin)?;
    if let Some(uid) = cert
        .user_ids()
        .iter()
        .find(|u| u.to_ascii_uppercase().contains("REHEARSAL"))
    {
        return Err(format!(
            "pinned archive key: REHEARSAL user ID {uid:?}: the throwaway key of a rehearsal, \
             never trusted by a build"
        ));
    }
    Ok(cert)
}

/// The keyring parses, its primary is the fingerprint written down, it has
/// a signing subkey (bound, signed back, not revoked), and it is not a TEST
/// key (as x0ne-OS `archive-key.sh check` and `dist-check.sh`).
fn read(pin: &Pin) -> Result<Cert, String> {
    let cert = Cert::parse(pin.keyring).map_err(|e| format!("pinned archive key: {e}"))?;
    let want = pin.primary_fingerprint.to_ascii_uppercase();
    if cert.primary_fingerprint() != want {
        return Err(format!(
            "pinned archive key: the keyring's primary is {}, the pin says {want}",
            cert.primary_fingerprint()
        ));
    }
    // A reference is signed by a subkey, never by the primary: a keyring
    // without a signing subkey verifies none.
    if cert.signing_subkeys().is_empty() {
        return Err(format!(
            "pinned archive key: {want} has no signing subkey (bound for signing, signed back, \
             not revoked), so it verifies no reference"
        ));
    }
    if let Some(uid) = cert.user_ids().iter().find(|u| u.contains("TEST")) {
        return Err(format!("pinned archive key: TEST user ID {uid:?}"));
    }
    Ok(cert)
}

/// `read`, with every signature packet of the keyring verified and none by
/// another key (`Cert::parse_strict`), then the key judged at `at` as a
/// signature made then would be (`Cert::valid_at`): the primary neither
/// revoked nor expired, a signing subkey live. Returns the key and that
/// subkey's fingerprint. A REHEARSAL user ID is not refused here: the pin
/// script refuses it unless a rehearsal is declared, and `pinned` refuses
/// it in the build. The pin script runs it at the end of PIN_DATE
/// before it writes anything (`x0ne-engine-tlog check-archive-key`), and the
/// test it writes runs it at that time again.
pub fn pinned_at(pin: &Pin, at: u64) -> Result<(Cert, String), String> {
    Cert::parse_strict(pin.keyring).map_err(|e| format!("pinned archive key: {e}"))?;
    let cert = read(pin)?;
    let sub = cert
        .valid_at(at)
        .map_err(|e| format!("pinned archive key: {e}"))?;
    Ok((cert, sub))
}

#[cfg(test)]
impl Anchor {
    /// A test key, with the floor of the TEST key.
    pub(crate) fn of(cert: Result<Cert, String>) -> Self {
        Anchor(cert, test_key::MIN_IMAGE_VERSION)
    }
    /// A test key held to the floor of the release key: what a release build
    /// does with a reference, short of the key that signs it.
    pub(crate) fn with_release_floor(cert: Result<Cert, String>) -> Self {
        Anchor(cert, crate::reference::MIN_IMAGE_VERSION)
    }
    pub(crate) fn none() -> Self {
        Anchor(Err(NO_KEY.into()), crate::reference::MIN_IMAGE_VERSION)
    }
}

/// The TEST key, pinned on a bench: x0ne-sdk's `test-anchor` builds only,
/// debug or release (its wasm smoke build is a release one).
#[cfg(x0ne_sdk_test_anchor)]
impl Anchor {
    pub(crate) fn test() -> Self {
        Anchor(
            Cert::parse(&test_key::keyring()),
            test_key::MIN_IMAGE_VERSION,
        )
    }
}

/// The TEST key: derived from public strings, so anyone can sign with it.
/// Same shape as the archive key. Compiled in every `test-archive-key`
/// build, pinned only by a debug one (`Anchor::production`).
#[cfg(any(test, feature = "test-archive-key"))]
pub mod test_key {
    use crate::openpgp::build::{detached, primary_block, subkey_block, KeyPair};
    use sha2::{Digest, Sha256};

    pub const USER_ID: &str = "x0ne Engine TEST archive key, not for release <test@invalid>";
    /// The oldest image a reference signed by the TEST key may name: 0.1.0 is
    /// the name the test fixtures carry, and the references kept from GCE
    /// boots (`tests/reference/`) name 0.2 (2026-10-17), 0.2.3 (2026-10-18)
    /// and 0.2.4 (2026-10-25). A release relay refuses them all
    /// (`reference::MIN_IMAGE_VERSION`).
    pub const MIN_IMAGE_VERSION: &str = "0.1";
    /// 2026-10-16T00:00:00Z. No expiry: the tests run on the real clock.
    pub const CREATED: u32 = 1_792_108_800;

    fn pair(label: &str) -> KeyPair {
        let seed: [u8; 32] = Sha256::digest(format!(
            "x0ne-engine TEST archive key, not for release: {label}"
        ))
        .into();
        KeyPair::from_seed(seed, CREATED)
    }

    pub fn keyring() -> Vec<u8> {
        let (p, s) = (pair("primary"), pair("signing subkey"));
        let mut v = primary_block(&p, USER_ID.as_bytes(), 0);
        v.extend(subkey_block(&p, &p, &s, 0x02, 0, true));
        v
    }

    /// A detached signature over `data`, as `<reference>.sig`.
    pub fn sign(data: &[u8], created_unix: u32) -> Vec<u8> {
        detached(&pair("signing subkey"), data, created_unix)
    }
}

#[cfg(all(test, not(x0ne_sdk)))]
mod tests {
    use super::*;

    const GNUPG_TEST: &[u8] = include_bytes!("../tests/archive_key/test-archive-keyring.gpg");
    const GNUPG_TEST_FPR: &str = "2F957D30FAE5CD616C23FD44AAC12AC5E4D7FDCB";

    /// The pin of 2026-12-02 passes the check it was pinned with
    /// (`pinned_at`); a release relay without one still refuses with NO_KEY.
    #[test]
    fn the_release_pin_is_the_ceremony_key() {
        let Some(pin) = &RELEASE else {
            panic!("RELEASE is None")
        };
        assert_eq!(
            pin.primary_fingerprint,
            "4ABAB3DA15976EB6054D030B2467A45BD3127429"
        );
        // Every signature packet of the keyring verified and none by
        // another key, and a signature made at the end of 2026-12-02
        // verifies: the key was valid through the day it was pinned.
        let (cert, _) =
            pinned_at(pin, 1796255999).expect("the keyring passes the check it was pinned with");
        assert_eq!(
            cert.primary_fingerprint(),
            "4ABAB3DA15976EB6054D030B2467A45BD3127429"
        );
        // The key a build trusts (`pinned`, which refuses a REHEARSAL user
        // ID), and the one a build without the TEST key pins: this one.
        let trusted = pinned(pin).expect("a build trusts the release pin");
        assert_eq!(
            trusted.primary_fingerprint(),
            "4ABAB3DA15976EB6054D030B2467A45BD3127429"
        );
        #[cfg(not(all(feature = "test-archive-key", debug_assertions)))]
        assert_eq!(
            Anchor::production()
                .key()
                .expect("a build without the TEST key pins the release key")
                .primary_fingerprint(),
            "4ABAB3DA15976EB6054D030B2467A45BD3127429"
        );
        let err = Anchor::none().verify(b"x", b"", 0).unwrap_err();
        assert!(err.contains("pins no x0ne archive key"), "{err}");
        assert!(err.contains("built before the signing ceremony"), "{err}");
    }

    /// SECURITY: a release pin is refused when the keyring is not the key
    /// written down, or when it is a TEST key.
    #[test]
    fn a_release_pin_must_match_its_fingerprint_and_not_be_a_test_key() {
        let err = pinned(&Pin {
            primary_fingerprint: GNUPG_TEST_FPR,
            keyring: GNUPG_TEST,
        })
        .unwrap_err();
        assert!(err.contains("TEST user ID"), "{err}");
        let err = pinned(&Pin {
            primary_fingerprint: "0000000000000000000000000000000000000000",
            keyring: GNUPG_TEST,
        })
        .unwrap_err();
        assert!(err.contains("the pin says"), "{err}");
        let err = pinned(&Pin {
            primary_fingerprint: GNUPG_TEST_FPR,
            keyring: b"not a key",
        })
        .unwrap_err();
        assert!(err.starts_with("pinned archive key:"), "{err}");
    }

    /// SECURITY: a build never trusts the throwaway key of a rehearsal. A
    /// pin whose keyring has a user ID that says REHEARSAL, in any case, is
    /// refused by the reader of a build, as a TEST key is; the check of a
    /// key to pin still clears it, so that a rehearsal in a throwaway clone
    /// can run the pin script to its end.
    #[test]
    fn a_rehearsal_key_is_refused_by_a_build() {
        use crate::openpgp::build::{primary_block, subkey_block, KeyPair};
        for (uid, seed) in [
            (
                "x0ne archive key REHEARSAL throwaway <rehearsal@x0ne.invalid>",
                11u8,
            ),
            ("x0ne archive key (rehearsal) <archive@invalid>", 13),
            ("x0ne archive key ReHearSal <archive@invalid>", 14),
        ] {
            let primary = KeyPair::from_seed([seed; 32], 1_792_108_800);
            let sub = KeyPair::from_seed([seed ^ 0x5a; 32], 1_792_108_800);
            let mut ring = primary_block(&primary, uid.as_bytes(), 0);
            ring.extend(subkey_block(&primary, &primary, &sub, 0x02, 0, true));
            let fpr: String = primary
                .fingerprint()
                .iter()
                .map(|b| format!("{b:02X}"))
                .collect();
            let pin = Pin {
                primary_fingerprint: Box::leak(fpr.into_boxed_str()),
                keyring: Box::leak(ring.into_boxed_slice()),
            };
            let err = pinned(&pin)
                .err()
                .unwrap_or_else(|| panic!("{uid} is trusted"));
            assert!(err.contains("REHEARSAL user ID"), "{uid}: {err}");
            assert!(pinned_at(&pin, 1_792_200_000).is_ok(), "{uid}");
        }
    }

    /// SECURITY: the key a build pins carries the floor of the images it
    /// admits. A build that pins no TEST key (a relay built without debug
    /// assertions or without the feature) carries
    /// `reference::MIN_IMAGE_VERSION`, with or without a release pin; a debug
    /// build with `test-archive-key` carries the floor of the TEST key,
    /// below it. A failure means a release relay would
    /// admit a retired image, or that the two floors are one again and the
    /// fixtures of the tests are refused.
    #[test]
    fn the_key_of_a_build_carries_its_floor() {
        let release = crate::reference::MIN_IMAGE_VERSION;
        assert_eq!(Anchor::none().min_image_version(), release);
        let of_test = Anchor::of(Cert::parse(&test_key::keyring()));
        assert_eq!(of_test.min_image_version(), test_key::MIN_IMAGE_VERSION);
        let held = Anchor::with_release_floor(Cert::parse(&test_key::keyring()));
        assert_eq!(held.min_image_version(), release);
        let floor = |v: &str| crate::reference::dotted_version(v).expect("a dotted version");
        assert!(floor(test_key::MIN_IMAGE_VERSION) < floor(release));
        #[cfg(all(feature = "test-archive-key", debug_assertions))]
        assert_eq!(
            Anchor::production().min_image_version(),
            test_key::MIN_IMAGE_VERSION
        );
        #[cfg(not(all(feature = "test-archive-key", debug_assertions)))]
        assert_eq!(Anchor::production().min_image_version(), release);
    }

    #[test]
    fn the_test_key_signs_and_verifies_and_names_itself() {
        let anchor = Anchor::of(Cert::parse(&test_key::keyring()));
        let sig = test_key::sign(b"reference", test_key::CREATED + 60);
        let signer = anchor
            .verify(b"reference", &sig, u64::from(test_key::CREATED) + 3600)
            .unwrap();
        assert_eq!(signer.signed_at_unix, u64::from(test_key::CREATED) + 60);
        let err = anchor
            .verify(b"other", &sig, u64::from(test_key::CREATED) + 3600)
            .unwrap_err();
        assert!(err.contains("pinned archive key"), "{err}");
        let cert = Cert::parse(&test_key::keyring()).unwrap();
        assert_eq!(cert.user_ids(), [test_key::USER_ID]);
    }
}
