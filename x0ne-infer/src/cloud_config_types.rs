// SPDX-License-Identifier: Apache-2.0
//! The session config's shape, `x0ne-engine/cloud-config/v1`: what the relay
//! serializes and the TD hashes into every quote (`cloud_config.rs` parses,
//! validates and hashes it). Compiled into x0ne-sdk too (`#[path]`), which
//! reads it from a key document: serde only, no crate paths here.

use serde::{Deserialize, Serialize};

pub const SCHEMA: &str = "x0ne-engine/cloud-config/v1";
/// A config is a few hundred bytes; anything bigger is not one.
pub const MAX_BYTES: u64 = 64 * 1024;
/// `cpu` is parsed so x0ne-infer refuses it by name (exit 90, `cpu_serving` in
/// main.rs), not as an unknown value; only a candle-reference test build serves it.
pub const ATTEST_VALUES: &[&str] = &["cpu+gpu", "cpu"];

/// The session the relay asks of one TD; the TD serves under it and binds
/// the SHA-256 of its exact bytes into every quote. Nothing in it is secret.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CloudConfig {
    pub schema: String,
    /// A catalog name (`qwen3:0.6b`): the TD pulls it, the client checks it.
    pub model: String,
    /// SHA-256 of the client's TLS SubjectPublicKeyInfo, hex: the one client
    /// certificate the TD accepts, on every route.
    pub client_spki_sha256: String,
    /// 32 random bytes, hex. Freshness: the quote is made after this exists.
    pub client_nonce: String,
    pub expires_at_unix: u64,
    /// `cpu+gpu` or `cpu`.
    pub attest: String,
    pub listen_port: u16,
    pub max_completion_tokens: usize,
    /// Absent: the catalog model, public weights. Present: the model owner's
    /// sealed weights for that base model (`model_key.rs`); the TD loads
    /// nothing until the owner's relay releases the key to it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sealed: Option<SealedWeights>,
    /// The cadence of a caller-sealed stream (docs/sdk-e2e.md, step 6).
    /// Absent: [`E2eStream::DEFAULT`]. Bound into every quote with the rest:
    /// the caller reads it before sealing, the host knows it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e2e_stream: Option<E2eStream>,
    /// The batch: requests served together, its `scope` saying whose and
    /// with which engine ([`ScopedBatch`]). Absent: one request at a time, and the
    /// config's bytes are those of a config written before the field
    /// existed. Bound into every quote with the rest: the caller reads the
    /// batch its requests are served in, the host knows it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<ScopedBatch>,
}

/// A batch, by its `scope`, which names the engine and the fields of its
/// shape: all of them or none, none with a default. The scope travels
/// first: `{"scope":"client","slots":...}`, the bytes a config of the blind
/// batch had before the session batch existed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case")]
pub enum ScopedBatch {
    /// `client`: the blind batch of the requests of the one client the TD's
    /// mutual TLS accepts, never two clients' in one step; a caller-sealed
    /// request shares a step with none.
    Client(Batch),
    /// `sealed_caller`: x0ne Core's session batch. A step
    /// holds the caller-sealed requests of one batch secret, which their
    /// caller sealed inside them and the TD derives a key from under a key
    /// of its boot; a `/v1` request, and a sealed request with no valid
    /// secret, is a key of its own. It names no account: callers who share
    /// a secret share steps.
    SealedCaller(SessionBatch),
    /// `across_callers`: the session batch, a step of which may hold the
    /// caller-sealed requests of different batch secrets, so of different
    /// callers. A `/v1` request, and a sealed one with no valid secret, is
    /// refused.
    AcrossCallers(SessionBatch),
}

impl ScopedBatch {
    /// Its scope.
    pub fn scope(&self) -> BatchScope {
        match self {
            Self::Client(_) => BatchScope::Client,
            Self::SealedCaller(_) => BatchScope::SealedCaller,
            Self::AcrossCallers(_) => BatchScope::AcrossCallers,
        }
    }

    /// Bounds a parser cannot judge, each refusal naming its field.
    pub fn check(&self) -> Result<(), String> {
        match self {
            Self::Client(b) => b.check(),
            // One caller holds a quarter of the lanes at most.
            Self::AcrossCallers(s) if s.lanes < 4 => Err(format!(
                "batch.lanes {}: at least 4 under the scope `across_callers`",
                s.lanes
            )),
            Self::SealedCaller(s) | Self::AcrossCallers(s) => s.check(),
        }
    }
}

/// The shape of the blind batch (the scope `client`), public: what every
/// step's timing, transfers and launches follow, and nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Batch {
    /// Slots of a step: requests served together.
    pub slots: u32,
    /// Tokens a slot holds, prompt and completion together: a request whose
    /// prompt and `max_completion_tokens` need more is refused.
    pub class: u32,
    /// Rows of a prefill step: one chunk of one request's prompt, padded.
    pub chunk: u32,
    /// One prefill step every `cadence` steps; the others decode.
    pub cadence: u32,
    /// Rows of logits every step sends back to the host: one per slot.
    pub host_rows: u32,
    /// Milliseconds between the starts of two steps: the steps keep to a
    /// grid of this period. A token the host picks and hands over too late
    /// for a step goes into the next one, its slot held meanwhile.
    pub host_window_ms: u32,
}

/// Whose requests a batch serves in one step: the `scope` of a [`ScopedBatch`].
/// No other value parses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchScope {
    /// The requests of the one client the TD's mutual TLS accepts, never
    /// two clients' in one step; a caller-sealed request shares a step with
    /// no other.
    Client,
    /// The caller-sealed requests of one batch secret.
    SealedCaller,
    /// The caller-sealed requests of any batch secrets: different callers'
    /// in one step. A client takes it only when its policy says so.
    AcrossCallers,
}

/// The shape of x0ne Core's session batch (the scopes `sealed_caller` and
/// `across_callers`): its steps follow the requests that run, back to back
/// under the first, by turns under the second, and so does their time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionBatch {
    /// Requests served together, 1 to [`SessionBatch::LANES_AT_MOST`].
    pub lanes: u32,
    /// Positions one request holds, prompt and completion together: a
    /// whole number of pages of [`SessionBatch::PAGE`].
    pub max_ctx: u32,
    /// Prompt rows of one prefill chunk: [`SessionBatch::CHUNK_ALIGN`]
    /// times a power of two, at most [`SessionBatch::CHUNK_AT_MOST`].
    pub chunk: u32,
    /// Pages of keys and values the lanes share; 0: as many as the device
    /// holds.
    pub pages: u32,
}

impl SessionBatch {
    /// x0ne Core's session engine's bounds (`session_batch.rs` holds its
    /// own to them): the most lanes, the positions of a page, the rows a
    /// chunk is a power of two times, the largest chunk.
    pub const LANES_AT_MOST: u32 = 32;
    pub const PAGE: u32 = 128;
    pub const CHUNK_ALIGN: u32 = 64;
    pub const CHUNK_AT_MOST: u32 = 4096;

    /// Bounds a parser cannot judge, each refusal naming its field.
    pub fn check(&self) -> Result<(), String> {
        if !(1..=Self::LANES_AT_MOST).contains(&self.lanes) {
            return Err(format!(
                "batch.lanes {}: 1 to {}",
                self.lanes,
                Self::LANES_AT_MOST
            ));
        }
        if self.max_ctx < Self::PAGE || !self.max_ctx.is_multiple_of(Self::PAGE) {
            return Err(format!(
                "batch.max_ctx {}: a whole number of pages of {}",
                self.max_ctx,
                Self::PAGE
            ));
        }
        let chunk = self.chunk;
        if !(Self::CHUNK_ALIGN..=Self::CHUNK_AT_MOST).contains(&chunk)
            || !chunk.is_multiple_of(Self::CHUNK_ALIGN)
            || !(chunk / Self::CHUNK_ALIGN).is_power_of_two()
        {
            return Err(format!(
                "batch.chunk {chunk}: {} times a power of two, at most {}",
                Self::CHUNK_ALIGN,
                Self::CHUNK_AT_MOST
            ));
        }
        Ok(())
    }
}

impl Batch {
    /// Bounds a parser cannot judge, each refusal naming its field.
    pub fn check(&self) -> Result<(), String> {
        let at_least = |name: &str, value: u32, least: u64| {
            if u64::from(value) < least {
                Err(format!("batch.{name} {value}: at least {least}"))
            } else {
                Ok(())
            }
        };
        at_least("slots", self.slots, 1)?;
        if self.host_rows != self.slots {
            return Err(format!(
                "batch.host_rows {}: one row per slot, batch.slots {}",
                self.host_rows, self.slots
            ));
        }
        at_least("cadence", self.cadence, 2)?;
        at_least("chunk", self.chunk, 1)?;
        at_least(
            "class",
            self.class,
            u64::from(self.chunk) + u64::from(self.slots),
        )?;
        at_least("host_window_ms", self.host_window_ms, 1)
    }
}

/// What every caller-sealed stream of the session looks like on the wire,
/// whatever its text: a chunk of `chunk_bytes` bytes of plaintext every
/// `tick_ms`, the first `tick_ms` after the request, then one last chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct E2eStream {
    /// Plaintext bytes of every chunk but the last (L).
    pub chunk_bytes: u32,
    /// Milliseconds from one chunk to the next (T).
    pub tick_ms: u32,
}

impl E2eStream {
    /// L = 256: one chunk holds an SSE event of about 100 bytes of text, at
    /// 2.5 kB/s of stream for T = 100 ms; T = 100 ms: the tick of `/v1`.
    pub const DEFAULT: Self = Self {
        chunk_bytes: 256,
        tick_ms: 100,
    };
    /// Under 128 a chunk cannot hold the response's head; over 4096 the
    /// queue and the receipt no longer fit the last chunk together.
    pub const CHUNK_BYTES: std::ops::RangeInclusive<u32> = 128..=4096;
    pub const TICK_MS: std::ops::RangeInclusive<u32> = 20..=1000;

    /// Bounds a parser cannot judge.
    pub fn check(&self) -> Result<(), String> {
        if !Self::CHUNK_BYTES.contains(&self.chunk_bytes) {
            return Err(format!(
                "e2e_stream.chunk_bytes {} outside {:?}",
                self.chunk_bytes,
                Self::CHUNK_BYTES
            ));
        }
        if !Self::TICK_MS.contains(&self.tick_ms) {
            return Err(format!(
                "e2e_stream.tick_ms {} outside {:?}",
                self.tick_ms,
                Self::TICK_MS
            ));
        }
        Ok(())
    }
}

/// The sealed file the TD holds and the digest it must serve once unsealed.
/// Neither is secret; both are hashed into every quote with the config.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedWeights {
    /// SHA-256 of the sealed file (`x0ne-infer seal` prints it).
    pub sealed_sha256: String,
    /// The served-model digest (v2) of the base model's config.json and
    /// tokenizer.json with the unsealed weights: what every receipt carries.
    pub digest_hex: String,
    /// Where the TD fetches the sealed file when it is not given one
    /// (`--sealed-weights`). Absent: the file must be on the VM already.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<SealedSource>,
}

/// The sealed file's URL and size, for the TD to fetch it after its
/// attestation, as it pulls the catalog model: https to a host that is no
/// literal non-public address nor metadata name (DNS is not checked), or
/// plain http towards the loopback (a local bench); see
/// `registry::check_source_url`. The bytes are ciphertext; the host sees the
/// URL and the size, as it sees the file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedSource {
    pub url: String,
    pub size: u64,
}
