//! SECURITY: the batch key of a caller-sealed request (option
//! A). The caller draws a batch secret, 32 bytes of its system's random
//! source, and seals it in its request as `x0ne.batch_secret` (64 lowercase
//! hex digits): the carrier, the relay and the host never see it. The TD
//! opens the request and derives the request's batch key under a key of its
//! own boot ([`crate::batch_secret::BootKey`]: 32 bytes it draws from the system's random source,
//! held out of swap and core dumps, never published, never written) and its
//! boot binding ([`crate::binding::BindingV2`]: the boot nonce and receipt
//! key drawn at this boot, the TLS key, the session config's digest, all
//! bound by the boot quote):
//!
//! ```text
//! HMAC-SHA256(boot key, "x0ne batch key v1" ‖ boot nonce ‖ receipt key ‖ SHA-256(TLS SPKI) ‖ SHA-256(config) ‖ secret)
//! ```
//!
//! The binding's fields are published (the attestation and key documents):
//! without the boot key, a caller who holds its secret still cannot compute
//! the key the TD files its requests under.
//!
//! Under the session scope `sealed_caller`, a batch puts in one step the
//! requests of one key only (`crate::session_batch`): requests share a step
//! only when they carry the same secret to the same boot. Under
//! `across_callers` a step may hold the requests of several keys, and one key
//! holds a quarter of the lanes at most. A key is not an account: callers who
//! share a secret, on purpose or by reusing a constant, have one key; length
//! and a byte that is not zero are checked, the secret's entropy cannot be.
//! Two boots of one config draw two boot keys and two boot nonces, so one
//! secret gives them two keys.
//!
//! A request with no secret, or one that is not 32 bytes in 64 lowercase hex
//! digits, or 32 zero bytes, is alone ([`crate::backend::BatchKey::alone`]),
//! and refused under `across_callers`. The field leaves the request's body
//! whatever it held, before the chat validator reads it, and its text and
//! bytes are zeroed once the key is derived; the key, never the secret, goes
//! on. The MAC's state, which saw the boot key and the secret, is zeroed as it
//! drops (`sha2` and `hmac` are built with their `zeroize` feature); what the
//! compression function leaves on the stack is not.
//!
//! Only the sealed path of a gateway that batches by secret takes the field
//! (`crate::e2e_gateway::E2e::batching_by_secret`), which the TD's start-up
//! turns on under a session config of the scope `sealed_caller` or
//! `across_callers` alone
//! (`crate::cloud_config::CloudConfig::batches_by_secret`); the relay writes
//! either only when it is asked for a session batch, which no caller of this
//! tree asks, and every other route refuses the field by its name.

use hmac::{Hmac, KeyInit, Mac as _};
use sha2::Sha256;
use zeroize::{Zeroize, Zeroizing};

use crate::backend::BatchKey;
use crate::binding::BindingV2;

/// The bytes of a batch secret.
pub const SECRET_LEN: usize = 32;

/// What the key's hash starts with: no other hash of this crate does.
pub const DOMAIN: &[u8] = b"x0ne batch key v1";

/// The field of a chat request's `x0ne` options that carries the secret.
pub const FIELD: &str = "batch_secret";

/// The bytes of a boot key.
const BOOT_KEY_LEN: usize = 32;

/// SECURITY: the key of one boot of the TD that every batch key of that boot
/// is a MAC under: drawn in the TD from the system's random source, held in
/// `memfd_secret` memory, else `mlock`ed (`crate::harden::SecretBytes`, as
/// the gateway's private key), zeroed as it drops. It is never published,
/// never written to a log, a receipt or an error, and has no accessor but
/// [`derive()`]; it has no `Debug`.
pub struct BootKey(crate::harden::SecretBytes);

impl BootKey {
    /// A new boot key from `/dev/urandom`, the source the TD's boot nonce
    /// and receipt key come from (`main.rs`); the bytes read are zeroed once
    /// they are in the held memory.
    ///
    /// # Errors
    /// The source cannot be read, or neither `memfd_secret` nor `mlock`
    /// works (Linux).
    pub fn draw() -> std::io::Result<Self> {
        use std::io::Read as _;
        let mut drawn = Zeroizing::new([0u8; BOOT_KEY_LEN]);
        std::fs::File::open("/dev/urandom")?.read_exact(drawn.as_mut_slice())?;
        Ok(Self(crate::harden::SecretBytes::from_slice(
            drawn.as_slice(),
        )?))
    }

    /// A boot key of the bytes a test chooses, to pin the construction.
    #[cfg(test)]
    pub(crate) fn of(bytes: &[u8; BOOT_KEY_LEN]) -> std::io::Result<Self> {
        Ok(Self(crate::harden::SecretBytes::from_slice(bytes)?))
    }

    /// Where it is held: never [`crate::harden::Backing::Heap`] on Linux.
    #[must_use]
    pub fn backing(&self) -> crate::harden::Backing {
        self.0.backing()
    }
}

/// The key of `secret` under the boot key `key` and the boot binding `boot`:
/// [`BatchKey::Sealed`] of the MAC when the secret is [`SECRET_LEN`] bytes
/// and not all zero, else [`BatchKey::alone`].
#[must_use]
pub fn derive(key: &BootKey, boot: &BindingV2, secret: &[u8]) -> BatchKey {
    if secret.len() != SECRET_LEN || secret.iter().all(|&b| b == 0) {
        return BatchKey::alone();
    }
    // A key of any length is taken (RFC 2104); this one is 32 bytes.
    let Ok(mut mac) = <Hmac<Sha256> as KeyInit>::new_from_slice(key.0.expose()) else {
        return BatchKey::alone();
    };
    mac.update(DOMAIN);
    mac.update(&boot.session_nonce);
    mac.update(&boot.session_pubkey);
    mac.update(&boot.tls_spki_sha256);
    mac.update(&boot.config_sha256);
    mac.update(secret);
    BatchKey::Sealed(mac.finalize().into_bytes().into())
}

/// The key of an opened sealed request's `body`: `x0ne.batch_secret` taken
/// out of it, whatever it held, and derived under `key` and `boot`
/// ([`derive()`]); its text and its bytes zeroed, and a value of any other
/// type wiped whole, every string in it (the gateway's opening refuses
/// those already: this is the second wall). The body's other fields are
/// left as they are. No field, or a body or options that are not an
/// object: alone, the body untouched.
#[must_use]
pub fn take(key: &BootKey, boot: &BindingV2, body: &mut serde_json::Value) -> BatchKey {
    let taken = body
        .get_mut("x0ne")
        .and_then(serde_json::Value::as_object_mut)
        .and_then(|options| options.remove(FIELD));
    let Some(value) = taken else {
        return BatchKey::alone();
    };
    let serde_json::Value::String(mut text) = value else {
        // Not text, never a secret of this format: every string it holds,
        // keys included, wiped before it drops.
        let mut value = value;
        wipe(&mut value);
        return BatchKey::alone();
    };
    let secret = unhex(&text);
    text.zeroize();
    match secret {
        Some(secret) => derive(key, boot, secret.as_slice()),
        None => BatchKey::alone(),
    }
}

/// SECURITY: `x0ne.batch_secret` out of an opened `body` on a
/// gateway that does not batch by secret: wiped, whatever it held, and
/// `null` left in its place, so the chat validator still refuses the field
/// by its name. True when the body named it. No field, or options that are
/// not an object: the body untouched.
pub fn scrub(body: &mut serde_json::Value) -> bool {
    let Some(field) = body
        .get_mut("x0ne")
        .and_then(serde_json::Value::as_object_mut)
        .and_then(|options| options.get_mut(FIELD))
    else {
        return false;
    };
    let mut taken = std::mem::replace(field, serde_json::Value::Null);
    wipe(&mut taken);
    true
}

/// Every string of `value`, keys included, wiped.
pub(crate) fn wipe(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::String(text) => text.zeroize(),
        serde_json::Value::Array(items) => items.iter_mut().for_each(wipe),
        serde_json::Value::Object(map) => {
            for (mut name, mut item) in std::mem::take(map) {
                name.zeroize();
                wipe(&mut item);
            }
        }
        _ => {}
    }
}

/// [`SECRET_LEN`] bytes from exactly twice as many lowercase hex digits, in
/// a buffer zeroed as it drops; `None` for anything else.
fn unhex(text: &str) -> Option<Zeroizing<[u8; SECRET_LEN]>> {
    let digits = text.as_bytes();
    if digits.len() != 2 * SECRET_LEN {
        return None;
    }
    let nibble = |d: u8| match d {
        b'0'..=b'9' => Some(d - b'0'),
        b'a'..=b'f' => Some(d - b'a' + 10),
        _ => None,
    };
    let mut out = Zeroizing::new([0u8; SECRET_LEN]);
    let (pairs, _) = digits.as_chunks::<2>();
    for (byte, [high, low]) in out.iter_mut().zip(pairs) {
        *byte = (nibble(*high)? << 4) | nibble(*low)?;
    }
    Some(out)
}

#[cfg(test)]
mod tests;
