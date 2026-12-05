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
            counts: Counts::default(),
        })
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
        use x0ne_sdk::usage::UsageRecord;
        let key = self.server.identity.public_key().to_bytes();
        let digest =
            crate::cloud_config::hex_array::<32>(&self.server.model.model_digest_hex()).ok()?;
        let record = (status == 200)
            .then(|| UsageRecord::of_answer(answer, key, self.reference))
            .flatten()
            .filter(|r| r.model_digest == digest)
            .unwrap_or_else(|| UsageRecord::zero(digest, key, self.reference));
        let body = record.body();
        let signature = self.server.identity.sign_usage(&body).to_bytes();
        axum::http::HeaderValue::from_str(&x0ne_sdk::usage::header_value(&body, &signature)).ok()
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
    // With lanes, nothing sealed is opened or read before the edge the
    // answer's turn begins on (`server::chat_contained_from`).
    if server.lease.on_edges() {
        tokio::time::sleep_until(server.lease.next_edge(asked)).await;
    }
    let Ok((opened, responder)) = e2e.admit(sealed, now) else {
        return refusal();
    };
    // `Gateway::open` parsed it as one JSON object of text already.
    let Ok(mut body) = serde_json::from_slice::<serde_json::Value>(&opened.body) else {
        e2e.counts.refused_open.fetch_add(1, Ordering::SeqCst);
        return refusal();
    };
    drop(opened);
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
/// `sealed` is opened. Refused before it opens: [`refused`], the one 400 of
/// a whole request, held to a stream's floor where a whole request's leaves
/// at once. Every outcome after that is a stream of the cadence's shape: a
/// stream that could end past `terms.ends` less the relay's guard is refused
/// [`SESSION_ENDS`] inside one, the model not run; a panic of the start is a
/// sealed 500.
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
) -> Response {
    use crate::e2e_stream::{cap, SealedStream, Start};
    use crate::openai::error::ApiError;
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
    let Ok(body) = serde_json::from_slice::<serde_json::Value>(&opened.body) else {
        drop(place);
        e2e.counts.refused_open.fetch_add(1, Ordering::SeqCst);
        return refused(server.lease.refusal_at(asked)).await;
    };
    drop(opened);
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
    let capped = cap(&terms.cadence, now, terms.ends);
    let chunks = capped.unwrap_or(shortest);
    // The stream's turn, ended on the stream's clock (`e2e_stream::TurnEnd`).
    let turn_end = crate::e2e_stream::TurnEnd::new(asked + tick, tick, chunks);
    let start = match capped {
        None => Start::Refused(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, SESSION_ENDS)),
        Some(_) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            crate::server::sealed_stream_start(server, slot.clone(), body, served, turn_end.clone())
        }))
        .unwrap_or_else(|_| {
            Start::Refused(ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                crate::stream::INTERNAL,
            ))
        }),
    };
    // A refusal holds the queue place as a 16-chunk answer holds its turn,
    // on the stream's clock, and its open stream place to the body's end,
    // as an answer: a host that probes either tells no refusal from an
    // answer of 16 chunks.
    if matches!(start, Start::Refused(_)) {
        turn_end.keep(crate::padding::Turn::of_place(slot.take()));
    }
    e2e.counts.streams.fetch_add(1, Ordering::SeqCst);
    let clock = crate::stream::Clock::every(asked + tick, tick);
    let body = SealedStream::new(start, terms.cadence, chunks, writer, clock)
        .holding(place)
        .ending(turn_end);
    // The head leaves with the first chunk, not before: its time says nothing.
    tokio::time::sleep_until(asked + tick).await;
    (
        StatusCode::OK,
        [
            (
                axum::http::header::CONTENT_TYPE,
                MEDIA_TYPE_CHUNKED_RESPONSE,
            ),
            (
                axum::http::HeaderName::from_static(x0ne_sdk::ohttp::INCREMENTAL.0),
                x0ne_sdk::ohttp::INCREMENTAL.1,
            ),
        ],
        axum::body::Body::new(body),
    )
        .into_response()
}
