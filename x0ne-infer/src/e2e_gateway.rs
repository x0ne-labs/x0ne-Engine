//! The TD's end of the caller-sealed path (docs/sdk-e2e.md): an OHTTP key
//! born at boot, its key document under a quote over that key, the caller's
//! nonce and this boot's binding (the receipt key, the boot nonce, the TLS
//! key, the session config, whose bytes the document carries), over the
//! GPUs' evidence too on a GPU-attested session, and the sealed chat, which
//! opens a request, answers it through the attested chat handler
//! (`server::chat_as`: padding, turn cadence, receipts) and seals the answer;
//! a chunked request (`message/ohttp-chunked-req`, draft-ietf-ohai-chunked-
//! ohttp-08) is answered as a chunked response at the session's cadence
//! (`crate::e2e_stream`, docs/sdk-e2e.md step 6).
//!
//! The caller's end is x0ne-sdk: it seals to this key until the evidence it
//! verified the key on ends, an end it reads and cannot write.
//! Reading it compiles:
//!
//! ```
//! fn until(key: &x0ne_sdk::attest::VerifiedKey) -> u64 {
//!     key.evidence_until_unix()
//! }
//! ```
//!
//! Writing it does not, the field being private to x0ne-sdk:
//!
//! ```compile_fail,E0616
//! fn later(key: &mut x0ne_sdk::attest::VerifiedKey) {
//!     key.evidence_until_unix = u64::MAX;
//! }
//! ```
//!
//! No log macro in this file: it holds the question and the answer in clear.
//! Refusals are counted by class (`Counts`), never described: every request
//! refused before its answer gets the same status, body and delay.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use x0ne_sdk::attest::{GpuEvidence, KeyDocument, KEY_SCHEMA, MAX_GPU_EVIDENCE_BYTES};
use x0ne_sdk::e2e::{self, Gateway, Opened, ReplayGuard, Responder, StreamResponder};
use x0ne_sdk::metered::MEDIA_TYPE_METERED;
use x0ne_sdk::ohttp::{MEDIA_TYPE_CHUNKED_RESPONSE, MEDIA_TYPE_RESPONSE, RESPONSE_NONCE_LEN};

/// The body of every sealed request refused before its answer.
pub const REFUSED: &str = "sealed request refused";
/// The body of an answer that ran but could not be sealed: never its text.
pub const UNSEALED: &str = "sealed answer unavailable";

/// Counts by class, for tests and the operator; nothing of a request.
#[derive(Default)]
pub struct Counts {
    /// Requests opened and admitted: they reached the chat handler.
    pub opened: AtomicU64,
    /// Not a sealed request to this key, or not a chat request once opened.
    pub refused_open: AtomicU64,
    /// Refused by the replay memory: held already, so not opened; a full
    /// table, not opened either; opened, then out of the window; or opened,
    /// then refused as it settles because another copy was reserved since.
    pub refused_replay: AtomicU64,
    /// Answers sealed and sent.
    pub sealed: AtomicU64,
    /// Answers that ran and could not be sealed: [`UNSEALED`] went instead.
    pub unsealed: AtomicU64,
    /// Chunked requests opened and admitted, counted in `opened` too: their
    /// answer went as a chunked response.
    pub streams: AtomicU64,
}

/// The gateway of one boot: its key, the boot binding its documents name,
/// its replay memory, its counts.
pub struct E2e {
    gateway: Gateway,
    /// The receipt key, the boot nonce, the TLS key and the session config's
    /// digest, as the boot quote binds them.
    boot: crate::binding::BindingV2,
    /// The session config's exact bytes, whose SHA-256 `boot` names.
    session_config: Vec<u8>,
    replay: Mutex<ReplayGuard>,
    backing: crate::harden::Backing,
    /// The key of this boot that an opened request's batch key is a MAC
    /// under, with `boot`, when this gateway batches by secret
    /// ([`Self::batching_by_secret`]); `None` otherwise.
    by_secret: Option<crate::batch_secret::BootKey>,
    pub counts: Counts,
}

/// The gateway key's scalar in `harden::SecretBytes`, as the model key's recipient
/// key (`model_key::Recipient`): `memfd_secret`, else `mlock`.
struct Locked(crate::harden::SecretBytes);

impl x0ne_sdk::hpke::SecretScalar for Locked {
    fn expose(&self) -> &[u8] {
        self.0.expose()
    }
}

/// Why a sealed request got no answer; the caller is told none of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    Open,
    Replay,
}

impl E2e {
    /// The gateway whose key `seed` derives (RFC 9180 `DeriveKeyPair`), its
    /// private scalar in `harden::SecretBytes`, out of swap and core dumps,
    /// wiped on drop. Its
    /// key documents name `boot`, this boot's binding, and carry
    /// `session_config`, the exact bytes whose SHA-256 `boot` names.
    ///
    /// # Errors
    /// `session_config` is not the config `boot` names; neither
    /// `memfd_secret` nor `mlock` works (Linux).
    pub fn from_seed(
        seed: &[u8; 32],
        boot: crate::binding::BindingV2,
        session_config: &[u8],
    ) -> std::io::Result<Self> {
        if crate::cloud_config::sha256(session_config) != boot.config_sha256 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "the session config is not the one the boot binding names",
            ));
        }
        let mut backing = crate::harden::Backing::Heap;
        let gateway = Gateway::from_seed_held_by(seed, |scalar| {
            let held = crate::harden::SecretBytes::from_slice(scalar)?;
            backing = held.backing();
            Ok::<_, std::io::Error>(Locked(held))
        })?;
        Ok(Self {
            gateway,
            boot,
            session_config: session_config.to_vec(),
            replay: Mutex::new(ReplayGuard::default()),
            backing,
            by_secret: None,
            counts: Counts::default(),
        })
    }

    /// SECURITY: this gateway, giving each opened request the batch key its
    /// sealed body names (`x0ne.batch_secret`), a MAC under a key this boot
    /// draws now and keeps to itself, and over this boot's binding
    /// (`crate::batch_secret`): requests that carry one secret to this boot
    /// have one key, and no one outside it computes that key. The session
    /// batch decides which keys share a step, by its scope. The field leaves
    /// the body before the chat handler reads it; a body with no valid secret
    /// is a key of its own. Without it, every sealed request is a key of its
    /// own and the chat validator refuses the field by its name. The TD's
    /// start-up calls it under a session config of the scope `sealed_caller`
    /// or `across_callers` alone
    /// (`crate::cloud_config::CloudConfig::batches_by_secret`), which the
    /// relay writes only when asked.
    ///
    /// # Errors
    /// The boot key cannot be drawn or held
    /// (`crate::batch_secret::BootKey::draw`).
    pub fn batching_by_secret(mut self) -> std::io::Result<Self> {
        self.by_secret = Some(crate::batch_secret::BootKey::draw()?);
        Ok(self)
    }

    /// SECURITY: `x0ne.batch_secret` out of an opened
    /// request's `body`, wiped, on every gateway. On one that batches by
    /// secret, the key it names (`crate::batch_secret::take`); on any other,
    /// `None`, and `null` left in the field's place
    /// (`crate::batch_secret::scrub`): the chat validator still refuses the
    /// field by its name, and no copy of the secret is left for a refusal to
    /// drop.
    fn batch_key(&self, body: &mut serde_json::Value) -> Option<crate::backend::BatchKey> {
        match &self.by_secret {
            Some(key) => Some(crate::batch_secret::take(key, &self.boot, body)),
            None => {
                crate::batch_secret::scrub(body);
                None
            }
        }
    }

    /// SECURITY: an opened request's body, read once into a
    /// `Value`, and right then, before anything can refuse it and drop it,
    /// rid of `x0ne.batch_secret` (`Self::batch_key`), with the key that
    /// gives the request; `opened`'s bytes are wiped as it drops here. The
    /// only reading of an opened body on both sealed paths. `None`: not
    /// JSON (the opening read it as JSON already).
    pub fn read_opened(
        &self,
        opened: e2e::Opened,
    ) -> Option<(serde_json::Value, Option<crate::backend::BatchKey>)> {
        let mut body = serde_json::from_slice::<serde_json::Value>(&opened.body).ok()?;
        drop(opened);
        let key = self.batch_key(&mut body);
        Some((body, key))
    }

    /// The boot binding's fields the SDK hashes besides the receipt key.
    fn sdk_boot(&self) -> e2e::Boot {
        e2e::Boot {
            nonce: self.boot.session_nonce,
            tls_spki_sha256: self.boot.tls_spki_sha256,
            config_sha256: self.boot.config_sha256,
        }
    }

    /// Where the private scalar lives: never [`crate::harden::Backing::Heap`] on Linux.
    #[must_use]
    pub fn key_backing(&self) -> crate::harden::Backing {
        self.backing
    }

    /// The key configuration the document carries and the binding hashes.
    #[must_use]
    pub fn key_config(&self) -> Vec<u8> {
        self.gateway.key_config()
    }

    /// The quote's `report_data` for the caller's `nonce`: this key, the
    /// receipt key and this boot's binding under the e2e label
    /// (`e2e::key_binding`), never chosen bytes.
    #[must_use]
    pub fn report_data(&self, nonce: &[u8; 32]) -> [u8; 64] {
        e2e::key_binding(
            &self.key_config(),
            nonce,
            &self.boot.session_pubkey,
            &self.sdk_boot(),
        )
    }

    /// The nonce this TD's GPUs answer for the key document of the caller's
    /// `nonce` (`e2e::gpu_nonce`): their reports are read for it, then bound.
    #[must_use]
    pub fn gpu_nonce(&self, nonce: &[u8; 32]) -> [u8; 32] {
        e2e::gpu_nonce(&self.key_config(), nonce, &self.boot.session_pubkey)
    }

    /// The quote's `report_data` on a GPU-attested session: this key, the
    /// receipt key, this boot's binding, `nonce` and each GPU's report and
    /// certificate chain, as decoded bytes (`e2e::key_binding_gpu`).
    ///
    /// # Errors
    /// Evidence the caller's SDK refuses: none, more than `e2e::MAX_GPUS`,
    /// not base64, or a field over `attest::MAX_GPU_EVIDENCE_BYTES`.
    pub fn report_data_gpu(
        &self,
        nonce: &[u8; 32],
        gpus: &[crate::nras_client::GpuEvidence],
    ) -> Result<[u8; 64], String> {
        if gpus.is_empty() || gpus.len() > e2e::MAX_GPUS {
            return Err(format!("{} GPU evidence entries", gpus.len()));
        }
        let decode = |s: &str| {
            base64::engine::general_purpose::STANDARD
                .decode(s)
                .map_err(|e| e.to_string())
                .and_then(|b| {
                    (b.len() <= MAX_GPU_EVIDENCE_BYTES)
                        .then_some(b)
                        .ok_or_else(|| "GPU evidence over the cap".to_string())
                })
        };
        let decoded = gpus
            .iter()
            .map(|g| Ok((decode(&g.evidence)?, decode(&g.certificate)?)))
            .collect::<Result<Vec<_>, String>>()?;
        let views: Vec<(&[u8], &[u8])> = decoded
            .iter()
            .map(|(r, c)| (r.as_slice(), c.as_slice()))
            .collect();
        Ok(e2e::key_binding_gpu(
            &self.key_config(),
            nonce,
            &self.boot.session_pubkey,
            &self.sdk_boot(),
            &views,
        ))
    }

    /// [`Self::document`] of a quote over [`Self::report_data_gpu`], with the
    /// GPUs' evidence that quote bound.
    #[must_use]
    pub fn document_gpu(
        &self,
        quote: &[u8],
        ccel: &[u8],
        gpus: Vec<crate::nras_client::GpuEvidence>,
    ) -> KeyDocument {
        KeyDocument {
            gpu_evidence_list: Some(
                gpus.into_iter()
                    .map(|g| GpuEvidence {
                        evidence: g.evidence,
                        certificate: g.certificate,
                    })
                    .collect(),
            ),
            ..self.document(quote, ccel)
        }
    }

    /// The key document of one quote taken over [`Self::report_data`], with
    /// this boot's binding and session config, which the quote bound, and the
    /// TD's event log (`ccel`), which the caller replays into the quote's
    /// RTMRs: the log the attestation document carries for the relay.
    #[must_use]
    pub fn document(&self, quote: &[u8], ccel: &[u8]) -> KeyDocument {
        let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        let hex = crate::cloud_config::hex;
        KeyDocument {
            schema: KEY_SCHEMA.into(),
            key_config_b64: b64(&self.key_config()),
            session_pubkey_hex: hex(&self.boot.session_pubkey),
            session_config_b64: b64(&self.session_config),
            boot_nonce_hex: hex(&self.boot.session_nonce),
            tls_spki_sha256_hex: hex(&self.boot.tls_spki_sha256),
            quote_b64: b64(quote),
            ccel_b64: b64(ccel),
            gpu_evidence_list: None,
            nras_answer: None,
            nras_jwks: None,
            nras_ocsp: None,
        }
    }

    /// [`Self::document_gpu`] with NVIDIA's verdict on that evidence, as
    /// [`crate::attest_v2::TdEvidence::nras`] fetched it: the caller checks
    /// it under its own pins, as the relay checks a session's.
    #[must_use]
    pub fn with_nras(doc: KeyDocument, verdict: crate::attest_v2::NrasVerdict) -> KeyDocument {
        KeyDocument {
            nras_answer: Some(verdict.answer.to_string()),
            nras_jwks: Some(verdict.jwks.to_string()),
            ..doc
        }
    }

    /// Opens `sealed` and admits it once, at the gateway's `now`. The replay
    /// memory is asked for the request's encapsulated key first: a request
    /// that authenticated, answered or refused, is refused unopened while
    /// the memory holds it, two windows of both its clocks. Past them its
    /// bytes are decrypted again, at most once per two windows; a request
    /// that was admitted is then refused by its date before its body is read
    /// (`x0ne_sdk::e2e::Gateway::open_once`).
    ///
    /// # Errors
    /// [`Refusal::Open`] or [`Refusal::Replay`], counted.
    pub fn admit(&self, sealed: &[u8], now: u64) -> Result<(Opened, Responder), Refusal> {
        self.admitted(self.gateway.open_once(sealed, now, &self.replay))
    }

    /// [`Self::admit`] for a chunked request. One replay memory for both: an
    /// encapsulated key is opened once, whole or streamed.
    ///
    /// # Errors
    /// [`Refusal::Open`] or [`Refusal::Replay`], counted.
    pub fn admit_stream(
        &self,
        sealed: &[u8],
        now: u64,
    ) -> Result<(Opened, StreamResponder), Refusal> {
        self.admitted(self.gateway.open_stream_once(sealed, now, &self.replay))
    }

    fn admitted<R>(
        &self,
        opened: Result<(Opened, R), e2e::E2eError>,
    ) -> Result<(Opened, R), Refusal> {
        match opened {
            Ok(opened) => {
                self.counts.opened.fetch_add(1, Ordering::SeqCst);
                Ok(opened)
            }
            Err(e2e::E2eError::Replay(_)) => {
                self.counts.refused_replay.fetch_add(1, Ordering::SeqCst);
                Err(Refusal::Replay)
            }
            Err(_) => {
                self.counts.refused_open.fetch_add(1, Ordering::SeqCst);
                Err(Refusal::Open)
            }
        }
    }

    /// Requests the replay memory let through to decryption so far.
    #[cfg(test)]
    pub(crate) fn decrypted(&self) -> u64 {
        self.replay
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .let_through()
    }
}

/// A sealed stream request refused before its answer: [`refusal`] at
/// `leaves`, the floor of a stream's refusal, one second after its request,
/// counted with lanes from the edge its turn would have started on
/// ([`crate::serving_lease::ServingLease::refusal_at`]).
pub async fn refused(leaves: crate::padding::Leaves) -> Response {
    tokio::time::sleep_until(leaves.at()).await;
    refusal()
}

/// A sealed request refused before its answer: 400, [`REFUSED`]. One not
/// known to be a stream leaves so at once, as a whole answer's error does.
pub fn refusal() -> Response {
    (
        StatusCode::BAD_REQUEST,
        axum::Json(serde_json::json!({ "error": REFUSED })),
    )
        .into_response()
}

/// The padded JSON error sealed in place of an answer that cannot be.
fn unsealed_error() -> Vec<u8> {
    crate::padding::pad_json(
        serde_json::json!({ "error": { "message": UNSEALED, "type": "server_error" } })
            .to_string()
            .into_bytes(),
    )
}

/// Who signs the usage record of a referenced request, and for what: the
/// session identity, the served model's digest, the carrier's reference.
struct Usage {
    server: Arc<crate::server::ServerState>,
    reference: [u8; 32],
}

impl Usage {
    /// The value of `x0ne-usage-record` for an answer sealed as `status`:
    /// the receipt's counts for a 200 that carries one, else the zero
    /// record. One size either way. `None` only if the model's digest is not
    /// 32 bytes of hex: no record is better than one that names another model.
    fn record(&self, status: u16, answer: &[u8]) -> Option<axum::http::HeaderValue> {
        let value = self.signed((status == 200).then_some(answer))?;
        axum::http::HeaderValue::from_str(&value).ok()
    }

    /// [`Self::record`]'s value for a stream whose last chunk carries the
    /// `x0ne` block `x0ne`, or no receipt.
    fn of_stream(&self, x0ne: Option<&str>) -> Option<String> {
        let answer = x0ne.map(|x0ne| format!("{{\"x0ne\":{x0ne}}}"));
        self.signed(answer.as_ref().map(String::as_bytes))
    }

    /// The record of `answer`, by the `x0ne` block it holds, signed: the
    /// zero record for none, and for one without a receipt of this model.
    fn signed(&self, answer: Option<&[u8]>) -> Option<String> {
        use x0ne_sdk::usage::UsageRecord;
        let key = self.server.identity.public_key().to_bytes();
        let digest =
            crate::cloud_config::hex_array::<32>(&self.server.model.model_digest_hex()).ok()?;
        let record = answer
            .and_then(|answer| UsageRecord::of_answer(answer, key, self.reference))
            .filter(|r| r.model_digest == digest)
            .unwrap_or_else(|| UsageRecord::zero(digest, key, self.reference));
        let body = record.body();
        let signature = self.server.identity.sign_usage(&body).to_bytes();
        Some(x0ne_sdk::usage::header_value(&body, &signature))
    }
}

/// `answer` sealed for `responder`: 200, `message/ohttp-res`. An answer the
/// SDK cannot pad (past 4 MiB) is sealed as a padded 500; if even that
/// fails, a clear 500 [`UNSEALED`], never the answer. With `usage`, the
/// sealed answer leaves with its usage record (`x0ne_sdk::usage`).
fn seal(
    counts: &Counts,
    responder: &Responder,
    status: u16,
    answer: &[u8],
    nonce: &[u8; RESPONSE_NONCE_LEN],
    usage: Option<&Usage>,
) -> Response {
    let sealed = responder
        .seal(status, answer, nonce)
        .map(|bytes| (bytes, usage.and_then(|u| u.record(status, answer))))
        .or_else(|_| {
            responder
                .seal(500, &unsealed_error(), nonce)
                .map(|bytes| (bytes, usage.and_then(|u| u.record(500, &[]))))
        });
    match sealed {
        Ok((bytes, record)) => {
            counts.sealed.fetch_add(1, Ordering::SeqCst);
            let mut response = (
                StatusCode::OK,
                [(axum::http::header::CONTENT_TYPE, MEDIA_TYPE_RESPONSE)],
                bytes,
            )
                .into_response();
            if let Some(record) = record {
                response.headers_mut().insert(
                    axum::http::HeaderName::from_static(x0ne_sdk::usage::RECORD_HEADER),
                    record,
                );
            }
            response
        }
        Err(_) => {
            counts.unsealed.fetch_add(1, Ordering::SeqCst);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                axum::Json(serde_json::json!({ "error": UNSEALED })),
            )
                .into_response()
        }
    }
}

/// `POST /v2/e2e/chat` once the TD serves: `sealed` opened and admitted,
/// answered by `server::chat_contained_from` under `served` with the queue
/// place `slot`, the answer sealed under `nonce`. Refused before the answer:
/// [`refusal`], at once. A panic is never answered in clear: the chat
/// handler turns the backend's into a padded error, and one anywhere else
/// in the answer is sealed as [`UNSEALED`]'s padded 500. Every outcome of
/// a whole answer leaves when it is decided, an error as an answer.
///
/// `reference`, the carrier's (`x0ne-usage-reference`): the receipt signs it
/// as `reference_hex` and the sealed answer leaves with a usage record that
/// names it. A sealed body that names another `x0ne.reference` is refused
/// as a request that does not open.
#[allow(clippy::too_many_arguments)]
pub async fn answer(
    e2e: &E2e,
    server: Arc<crate::server::ServerState>,
    slot: Option<axum::Extension<crate::server::AdmissionSlot>>,
    sealed: &[u8],
    served: &str,
    nonce: [u8; RESPONSE_NONCE_LEN],
    now: u64,
    asked: tokio::time::Instant,
    reference: Option<[u8; 32]>,
) -> Response {
    crate::server::withhold_at_entry();
    // SECURITY (invariant 9): a model out of service is said
    // at once, in clear, before anything is opened or counted against
    // replay: the relay reads it to hold its TD lost, and the caller may
    // seal the request again, to another node (these bytes open on this
    // TD alone).
    let retry_after = slot
        .as_ref()
        .map_or(crate::server::DEFAULT_RETRY_AFTER_SECONDS, |s| {
            s.0.retry_after_seconds()
        });
    if let Some(refused) = crate::server::out_of_service(&*server.model, retry_after) {
        return refused.into_response();
    }
    // With lanes, nothing sealed is opened or read before the edge the
    // answer's turn begins on (`server::chat_contained_from`).
    if server.lease.on_edges() {
        tokio::time::sleep_until(server.lease.next_edge(asked)).await;
    }
    let Ok((opened, responder)) = e2e.admit(sealed, now) else {
        return refusal();
    };
    // `Gateway::open` parsed it as one JSON object of text already. Its
    // batch secret out of it at once, wiped, whatever this gateway batches
    // by; when it batches by secret, the key on the request's place.
    let Some((mut body, key)) = e2e.read_opened(opened) else {
        e2e.counts.refused_open.fetch_add(1, Ordering::SeqCst);
        return refusal();
    };
    let slot = keyed(slot, key);
    if let Some(reference) = &reference {
        if !referenced(&mut body, reference) {
            e2e.counts.refused_open.fetch_add(1, Ordering::SeqCst);
            return refusal();
        }
    }
    let usage = reference.map(|reference| Usage {
        server: server.clone(),
        reference,
    });
    let usage = usage.as_ref();
    let served = served.to_string();
    let answered = tokio::spawn(async move {
        let response = crate::server::chat_contained_from(server, slot, body, &served, asked).await;
        let status = response.status().as_u16();
        let body = axum::body::to_bytes(response.into_body(), e2e::MAX_PADDED).await;
        (status, body)
    })
    .await;
    match answered {
        Ok((status, Ok(answer))) => seal(&e2e.counts, &responder, status, &answer, &nonce, usage),
        // An answer the SDK cannot pad, or a panic: its payload is dropped
        // unread, it may quote the question.
        Ok((_, Err(_))) | Err(_) => seal(
            &e2e.counts,
            &responder,
            500,
            &unsealed_error(),
            &nonce,
            usage,
        ),
    }
}

/// The queue place `slot` of a sealed request whose body named the batch
/// key `key` ([`E2e::batching_by_secret`]): `slot` with that key, or, outside
/// an admission, a place of none with it
/// (`crate::server::AdmissionSlot::unadmitted`). No key: `slot` as it is.
fn keyed(
    slot: Option<axum::Extension<crate::server::AdmissionSlot>>,
    key: Option<crate::backend::BatchKey>,
) -> Option<axum::Extension<crate::server::AdmissionSlot>> {
    let Some(key) = key else {
        return slot;
    };
    let place = slot.map_or_else(crate::server::AdmissionSlot::unadmitted, |s| s.0);
    Some(axum::Extension(place.sealed_as(key)))
}

/// Writes the carrier's `reference` into the opened `body` as
/// `x0ne.reference`, which the receipt signs. False when the sealed body
/// names another one: the caller and its carrier disagree, nothing is answered.
fn referenced(body: &mut serde_json::Value, reference: &[u8; 32]) -> bool {
    let hex = crate::cloud_config::hex(reference);
    let Some(fields) = body.as_object_mut() else {
        return true;
    };
    let options = fields
        .entry("x0ne")
        .or_insert_with(|| serde_json::json!({}));
    // Not an object: the chat validator refuses it, sealed, as it would unreferenced.
    let Some(options) = options.as_object_mut() else {
        return true;
    };
    match options.get("reference") {
        None => {
            options.insert("reference".into(), hex.into());
            true
        }
        Some(named) => named.as_str() == Some(hex.as_str()),
    }
}

/// How long after `on_time`, the first tick of its request, a stream begins
/// when the model decided of the request at `decided`: not at all when the
/// decision came by then; else whole ticks, to the first tick at or after
/// the decision. The stream stays on the ticks counted from its request.
fn begins_after(
    on_time: tokio::time::Instant,
    tick: std::time::Duration,
    decided: tokio::time::Instant,
) -> std::time::Duration {
    let late = decided.saturating_duration_since(on_time);
    let ticks = late.as_nanos().div_ceil(tick.as_nanos().max(1));
    tick.saturating_mul(u32::try_from(ticks).unwrap_or(u32::MAX))
}

/// The most chunks a stream asked at `now` (Unix seconds) may take when it
/// begins `waited` after the first tick of its request, in a session ending
/// at `ends`: the SDK's cap (`x0ne_sdk::sealed_stream::cap`, which the
/// caller bounds its reading by) counted from when the stream begins, and
/// no more than still leave within the longest stream
/// (`x0ne_sdk::sealed_stream::MAX_STREAM_MS`, the relay's 15 minutes, which
/// run from the request). `None` below
/// [`x0ne_sdk::sealed_stream::MIN_CHUNKS`]. With no wait, the SDK's cap.
fn cap_after(
    cadence: x0ne_sdk::attest::E2eStream,
    now: u64,
    ends: u64,
    waited: std::time::Duration,
) -> Option<u64> {
    use x0ne_sdk::sealed_stream::{cap, MAX_STREAM_MS, MIN_CHUNKS};
    let secs = waited
        .as_secs()
        .saturating_add(u64::from(waited.subsec_nanos() > 0));
    let by_session = cap(&cadence, now.saturating_add(secs), ends)?;
    let waited_ms = u64::try_from(waited.as_millis()).unwrap_or(u64::MAX);
    let fit = MAX_STREAM_MS.saturating_sub(waited_ms) / u64::from(cadence.tick_ms.max(1));
    (fit >= MIN_CHUNKS).then(|| by_session.min(1 << fit.ilog2()))
}

/// The refusal of a stream asked too close to the session's end: 503 at
/// [`x0ne_sdk::sealed_stream::MIN_CHUNKS`] chunks, before the model.
pub const SESSION_ENDS: &str =
    "the session ends before a stream asked now could: ask the next session";

/// What a chunked request is answered under: the session's cadence, and its
/// end (Unix seconds) that bounds the stream (`e2e_stream::cap`).
#[derive(Clone, Copy)]
pub struct StreamTerms {
    pub cadence: x0ne_sdk::attest::E2eStream,
    pub ends: u64,
}

/// `POST /v2/e2e/chat` for a chunked request: `sealed` opened and admitted,
/// started by `server::sealed_stream_start` under `served`, answered as a
/// chunked response under `nonce` at `terms.cadence`, its first chunk and
/// the head with it one tick after `asked`. With every open stream place
/// taken: the busy 503 at once ([`crate::server::StreamsFull`]), before
/// `sealed` is opened; the same when the model's own line is full
/// (`LoadedModel::line_full`). Over a model that keeps a line of its own
/// the start waits for the model's decision of the request, and the stream
/// begins, its head and its first chunk, on the first tick at or after it,
/// counted from the one after `asked`: no status leaves for a request that
/// does not hold its lane, and a refusal of the line is the stream's own
/// status. Refused before it opens: [`refused`], the one 400 of
/// a whole request, held to a stream's floor where a whole request's leaves
/// at once. Every outcome after that is a stream of the cadence's shape: a
/// stream that could end past `terms.ends` less the relay's guard is refused
/// [`SESSION_ENDS`] inside one, the model not run; a panic of the start is a
/// sealed 500.
///
/// `reference`, the carrier's, as [`answer`] takes it: the receipt signs it,
/// and the stream leaves as [`MEDIA_TYPE_METERED`], the same chunks at the
/// same ticks in frames, its usage record before the last, the zero record
/// for a stream that ends without a receipt. The two busy 503s, out of
/// service and the 400 are what they are without it, and carry none.
#[allow(clippy::too_many_arguments)]
pub async fn answer_stream(
    e2e: &E2e,
    server: Arc<crate::server::ServerState>,
    slot: Option<axum::Extension<crate::server::AdmissionSlot>>,
    sealed: &[u8],
    served: &str,
    nonce: [u8; RESPONSE_NONCE_LEN],
    now: u64,
    asked: tokio::time::Instant,
    terms: StreamTerms,
    reference: Option<[u8; 32]>,
) -> Response {
    crate::server::withhold_at_entry();
    use crate::e2e_stream::{SealedStream, Start, TurnEnd};
    use crate::openai::error::ApiError;
    // The seconds of this request's busy answers, the admission's.
    let retry_after = slot
        .as_ref()
        .map_or(crate::server::DEFAULT_RETRY_AFTER_SECONDS, |s| {
            s.0.retry_after_seconds()
        });
    // A model whose own line is full: the busy 503 at once, in clear, as
    // `server::chat_answer` gives it and as a full set of open streams gets
    // it below. Decided by a count alone, before the request is opened or
    // counted against replay: its caller may send the same bytes again. A
    // look only: a request that races past it is refused by the model, in
    // its line, and that refusal is its sealed stream's status
    // (`server::sealed_stream_start`).
    // Invariant 9: a model out of service, as for a whole
    // request ([`answer`]).
    if let Some(refused) = crate::server::out_of_service(&*server.model, retry_after) {
        return refused.into_response();
    }
    if server.model.line_full() {
        return crate::server::busy_refusal(crate::server::BUSY_MESSAGE, retry_after)
            .into_response();
    }
    // The open stream place first, before the request is opened: a refusal
    // decided by the count of open streams alone, on a request the wire
    // already names chunked, says nothing of what was sealed, so it leaves as
    // the plain busy 503 a full model gets, at once, and holds no place. Its
    // request was neither opened nor counted against replay: the caller may
    // send the same bytes again.
    let slot = slot.map(|axum::Extension(s)| s).unwrap_or_default();
    let place = match slot.open_stream() {
        Ok(place) => place,
        Err(full) => return full.into_response(),
    };
    let Ok((opened, responder)) = e2e.admit_stream(sealed, now) else {
        drop(place);
        return refused(server.lease.refusal_at(asked)).await;
    };
    // Its batch secret out of it at once, as for a whole answer ([`answer`]).
    let Some((mut body, key)) = e2e.read_opened(opened) else {
        drop(place);
        e2e.counts.refused_open.fetch_add(1, Ordering::SeqCst);
        return refused(server.lease.refusal_at(asked)).await;
    };
    let named = reference.as_ref();
    if !named.is_none_or(|reference| referenced(&mut body, reference)) {
        drop(place);
        e2e.counts.refused_open.fetch_add(1, Ordering::SeqCst);
        return refused(server.lease.refusal_at(asked)).await;
    }
    let usage = reference.map(|reference| Usage {
        server: server.clone(),
        reference,
    });
    let slot = match key {
        Some(key) => slot.sealed_as(key),
        None => slot,
    };
    let Ok(writer) = responder.writer(&nonce) else {
        drop(place);
        e2e.counts.unsealed.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep_until(server.lease.refusal_at(asked).at()).await;
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            axum::Json(serde_json::json!({ "error": UNSEALED })),
        )
            .into_response();
    };
    let shortest = x0ne_sdk::sealed_stream::MIN_CHUNKS;
    let tick = std::time::Duration::from_millis(u64::from(terms.cadence.tick_ms));
    let capped = cap_after(terms.cadence, now, terms.ends, std::time::Duration::ZERO);
    let mut chunks = capped.unwrap_or(shortest);
    // Over a model that keeps a line of its own the stream begins once the
    // model has decided of the request: its clock is not set before.
    let waits = server.model.keeps_a_line();
    let mut first = asked + tick;
    // The stream's turn, ended on the stream's clock (`e2e_stream::TurnEnd`).
    let turn_end = if waits {
        TurnEnd::unanchored(tick, chunks)
    } else {
        TurnEnd::new(first, tick, chunks)
    };
    let mut start = match capped {
        None => Start::Refused(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, SESSION_ENDS)),
        Some(_) => {
            let (slot, end, served) = (slot.clone(), turn_end.clone(), served.to_string());
            // A task of its own: a panic of the start is a sealed 500.
            let started = tokio::spawn(async move {
                crate::server::sealed_stream_start(server, slot, body, &served, end, retry_after)
                    .await
            });
            started.await.unwrap_or_else(|_| {
                Start::Refused(ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    crate::stream::INTERNAL,
                ))
            })
        }
    };
    if waits {
        // The first tick, counted from the one after the request, at or
        // after the model's decision; a stream begun that much later may
        // take that much fewer chunks before the session's end and before
        // the relay stops waiting.
        let waited = begins_after(first, tick, tokio::time::Instant::now());
        first += waited;
        match cap_after(terms.cadence, now, terms.ends, waited) {
            Some(fewer) => chunks = fewer,
            // The session ends before a stream begun now could: refused as
            // one asked too late, its generation cancelled as its channel
            // drops with the start it replaces, its lane given back.
            None => {
                chunks = shortest;
                if matches!(start, Start::Running { .. }) {
                    start = Start::Refused(ApiError::new(
                        StatusCode::SERVICE_UNAVAILABLE,
                        SESSION_ENDS,
                    ));
                }
            }
        }
        turn_end.begins(first, chunks);
    }
    // A refusal holds the queue place as a 16-chunk answer holds its turn,
    // on the stream's clock, and its open stream place to the body's end,
    // as an answer: a host that probes either tells no refusal from an
    // answer of 16 chunks. A refusal made once the start had waited was
    // decided in the request's turn, which took the place and is kept by
    // `server::supervise`: there is none to keep here then.
    if matches!(start, Start::Refused(_)) {
        let held = slot.take();
        if held.is_some() || !waits {
            turn_end.keep(crate::padding::Turn::of_place(held));
        }
    }
    e2e.counts.streams.fetch_add(1, Ordering::SeqCst);
    let clock = crate::stream::Clock::every(first, tick);
    let mut body = SealedStream::new(start, terms.cadence, chunks, writer, clock)
        .holding(place)
        .ending(turn_end);
    let mut media_type = MEDIA_TYPE_CHUNKED_RESPONSE;
    if let Some(usage) = usage {
        media_type = MEDIA_TYPE_METERED;
        body = body.metered(Box::new(move |x0ne| usage.of_stream(x0ne)));
    }
    // The head leaves with the first chunk, not before: its time says
    // nothing, but, over a model that keeps a line, how long the request
    // waited for the model's decision, to within a tick.
    tokio::time::sleep_until(first).await;
    (
        StatusCode::OK,
        [
            (axum::http::header::CONTENT_TYPE, media_type),
            (
                axum::http::HeaderName::from_static(x0ne_sdk::ohttp::INCREMENTAL.0),
                x0ne_sdk::ohttp::INCREMENTAL.1,
            ),
        ],
        axum::body::Body::new(body),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::{begins_after, cap_after};
    use std::time::Duration;
    use x0ne_sdk::attest::E2eStream;
    use x0ne_sdk::sealed_stream::cap;

    const NOW: u64 = 1_800_000_000;

    /// A stream whose start waited begins on a tick counted from its
    /// request: at its first tick when the model had decided by then, else
    /// at the first tick at or after the decision, never between two. A
    /// failure is a head that leaves off the stream's ticks, or a tick
    /// before the request held its lane.
    #[test]
    fn a_stream_whose_start_waited_begins_on_a_tick_of_its_request() {
        let tick = Duration::from_millis(100);
        let on_time = tokio::time::Instant::now() + Duration::from_secs(1);
        let after = |late: Duration| begins_after(on_time, tick, on_time + late);
        let (ms, ns) = (Duration::from_millis, Duration::from_nanos);
        assert_eq!(
            begins_after(on_time, tick, on_time - ms(70)),
            Duration::ZERO
        );
        assert_eq!(after(Duration::ZERO), Duration::ZERO);
        assert_eq!(after(ns(1)), ms(100));
        assert_eq!(after(ms(100)), ms(100));
        assert_eq!(after(ms(100) + ns(1)), ms(200));
        assert_eq!(after(ms(12_340)), ms(12_400));
    }

    /// A stream that begins late may take fewer chunks: its cap counts from
    /// when it begins for the session's end, a wait in whole seconds
    /// upward, and from its request for the relay's wait. With no wait it
    /// is the SDK's cap. At 256 bytes every 100 ms. A failure is a stream
    /// that waited for its place and may still end past its session, or
    /// past the 870.4 s the relay gives a stream.
    #[test]
    fn a_stream_begun_late_is_capped_from_when_it_begins() {
        let c = E2eStream::DEFAULT;
        let (ms, secs) = (Duration::from_millis, Duration::from_secs);
        for ends in [NOW, NOW + 61, NOW + 62, NOW + 160, NOW + 3600] {
            assert_eq!(
                cap_after(c, NOW, ends, Duration::ZERO),
                cap(&c, NOW, ends),
                "{ends}"
            );
        }
        // The relay's wait: 8192 chunks take 819.2 s of its 870.4 s.
        let far = NOW + 3600;
        assert_eq!(cap_after(c, NOW, far, ms(51_200)), Some(8192));
        assert_eq!(cap_after(c, NOW, far, ms(51_300)), Some(4096));
        assert_eq!(cap_after(c, NOW, far, secs(120)), Some(4096));
        // The session's end, 100 s before its guard's minute: 999 ticks.
        let near = NOW + 160;
        assert_eq!(cap_after(c, NOW, near, Duration::ZERO), Some(512));
        assert_eq!(cap_after(c, NOW, near, secs(50)), Some(256), "499 ticks");
        assert_eq!(cap_after(c, NOW, near, ms(97_100)), Some(16), "98 s: 19");
        assert_eq!(cap_after(c, NOW, near, secs(99)), None, "9 ticks");
    }
}
