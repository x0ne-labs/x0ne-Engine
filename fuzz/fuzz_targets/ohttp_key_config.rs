//! OHTTP key configurations (RFC 9458, section 3) and what carries them: the
//! SDK's `ohttp::KeyConfig`, x0ne-ohttp's pinned configuration, its
//! `application/ohttp-keys` body and its node set. A relay, a gateway or a
//! directory the client does not trust serves these bytes.
//!
//! The first byte picks the case:
//! - 0: the SDK's `KeyConfig::parse` and `parse_any_suite`;
//! - 1: x0ne-ohttp's `PinnedConfig::from_config`, under the pin of the RFC's
//!   configuration and under the bytes' own pin;
//! - 2: an `application/ohttp-keys` body (`split_keys_media`), read by
//!   `PinnedConfig::from_keys_media` under the pin of the RFC's
//!   configuration and under the pin of the body's first configuration;
//! - 3: a node set under its own digest (`NodeSet::verify`), at an epoch
//!   picked by the next byte;
//! - 4: a pin in hex (`KeyPin::from_hex`).
//!
//! Held, beyond "no panic": a configuration reads back the same from what it
//! writes, and the SDK's two readers agree on it; only the pinned bytes match
//! a pin, and a configuration is kept as the bytes it was read from; a keys
//! body gives a configuration only when it holds exactly one, whose bytes
//! match the pin, and gives those bytes; what splits joins back to the same
//! body; a node set holds two nodes or more, no repeated key ID, of the
//! epoch asked or the next; one pin has one spelling, case aside.

#![no_main]

use libfuzzer_sys::fuzz_target;
use std::collections::BTreeSet;
use x0ne_ohttp::config::{join_keys_media, split_keys_media, KeyPin, PinnedConfig};
use x0ne_ohttp::nodes::{NodePolicy, NodeSet, SetDigest};
use x0ne_sdk::ohttp::KeyConfig;

/// RFC 9458, appendix A: X25519, HKDF-SHA256 with AES-128-GCM and with
/// ChaCha20-Poly1305.
const RFC_CONFIG_HEX: &str =
    "010020668eb21aace159803974a4c67f08b4152d29bed10735fd08f98ccdd6fe09570800080001000100010003";

fn rfc_config() -> Vec<u8> {
    (0..RFC_CONFIG_HEX.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&RFC_CONFIG_HEX[i..i + 2], 16).expect("hex"))
        .collect()
}

const EPOCHS: [u64; 5] = [0, 6, 7, 8, u64::MAX];

fuzz_target!(|data: &[u8]| {
    let Some((&case, rest)) = data.split_first() else {
        return;
    };
    match case % 5 {
        0 => {
            let strict = KeyConfig::parse(rest);
            let any = KeyConfig::parse_any_suite(rest);
            if let Ok(k) = &strict {
                assert_eq!(
                    KeyConfig::parse(&k.encode()).as_ref(),
                    Ok(k),
                    "a key configuration does not read back the same"
                );
                assert_eq!(any.as_ref(), Ok(k), "the two readers disagree on a key");
            }
            if let Ok(k) = &any {
                assert_eq!(
                    KeyConfig::parse_any_suite(&k.encode()).as_ref(),
                    Ok(k),
                    "a key configuration does not read back the same"
                );
            }
        }
        1 => {
            let rfc = rfc_config();
            let pinned = PinnedConfig::from_config(rest, &KeyPin::of(&rfc));
            assert!(
                pinned.is_err() || rest == rfc.as_slice(),
                "a changed key configuration matches its pin"
            );
            if let Ok(k) = PinnedConfig::from_config(rest, &KeyPin::of(rest)) {
                assert_eq!(k.encoded(), rest, "a configuration is kept as other bytes");
            }
        }
        2 => {
            let rfc = rfc_config();
            let under_rfc = PinnedConfig::from_keys_media(rest, &KeyPin::of(&rfc));
            let Ok(parts) = split_keys_media(rest) else {
                assert!(
                    under_rfc.is_err(),
                    "a keys body that does not split gives a configuration"
                );
                return;
            };
            if let Ok(k) = &under_rfc {
                assert!(
                    parts == [rfc.as_slice()] && k.encoded() == rfc.as_slice(),
                    "a keys body gives a configuration its pin does not match, or one of several"
                );
            }
            if let Some(&first) = parts.first() {
                if let Ok(k) = PinnedConfig::from_keys_media(rest, &KeyPin::of(first)) {
                    assert!(
                        parts.len() == 1 && k.encoded() == first,
                        "a keys body gives a configuration of several, or other bytes"
                    );
                }
            }
            assert_eq!(
                join_keys_media(&parts).as_deref(),
                Ok(rest),
                "a keys media body does not read back the same"
            );
        }
        3 => {
            let Some((&e, set)) = rest.split_first() else {
                return;
            };
            let epoch = EPOCHS[usize::from(e) % EPOCHS.len()];
            let policy = NodePolicy { min_nodes: 2 };
            if let Ok(s) = NodeSet::verify(set, &SetDigest::of(set), epoch, &policy) {
                let ids: BTreeSet<u8> = s.nodes().iter().map(PinnedConfig::key_id).collect();
                assert!(
                    s.len() >= 2 && ids.len() == s.len(),
                    "a node set under the policy's minimum or with a repeated key ID"
                );
                assert!(
                    s.epoch() == epoch || Some(s.epoch()) == epoch.checked_add(1),
                    "a node set of another epoch"
                );
            }
        }
        _ => {
            let Ok(m) = std::str::from_utf8(rest) else {
                return;
            };
            if let Ok(k) = KeyPin::from_hex(m) {
                assert!(
                    k.to_hex().eq_ignore_ascii_case(m),
                    "two spellings of one pin"
                );
            }
        }
    }
});
