//! Receipts: the durable, client-verifiable record of where an inference ran.
//!
//! Built on [`x0ne_confidential::model::ExecutionReceipt`] (environment,
//! verdict, timings, action facts), extended with what an inference needs:
//! the model digest, token counts, COMMITMENTS to prompt and output — never
//! the text, and never a bare hash of it either: a bare SHA-256 of a short
//! or predictable prompt falls to a dictionary. The commitment is salted
//! per-request (`commit = SHA-256(label ‖ salt ‖ text)`, salt random,
//! returned to the CALLER only), so the client can prove what was said and
//! nobody else can test guesses against the receipt. The label says WHICH
//! text — see [`CommitmentKind`].
//!
//! Signed with the per-boot session key (`binding::SessionIdentity`), whose
//! public key the hardware attested (report_data) — so a receipt verifies
//! offline against the attestation the client already checked.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use x0ne_confidential::model::ExecutionReceipt;

use crate::binding::SessionIdentity;
use crate::cloud_config::hex_array;
use crate::gate::Attested;
use crate::registry::catalog::{is_gpt_oss_digest, reservation_of};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceReceipt {
    pub execution: ExecutionReceipt,
    pub model_digest_hex: String,
    /// SHA-256(prompt label ‖ salt ‖ prompt), salt handed to the caller, not
    /// in the receipt.
    pub prompt_commitment_hex: String,
    /// SHA-256(output label ‖ salt ‖ output), same salt discipline.
    pub output_commitment_hex: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Where the arithmetic ran: `"cpu"` or `"cuda:N"`. The
    /// environment above says what the MACHINE proved; this says which of
    /// its processors did the work. `ConfidentialVmWithGpu { gpu_mode: On }`
    /// with `compute_device: "cpu"` is an honest and cheaper product — a
    /// TDX-confidential inference on an attested GPU machine — but a reader
    /// who cannot tell it from the other one is being misled by omission.
    pub compute_device: String,
    /// What this engine did NOT do with the text. Signed like the
    /// rest, so the statement is durable and attributable rather than a
    /// sentence on a marketing page. These are the properties that are
    /// impossible to claim without owning the generation loop.
    pub isolation: crate::backend::Isolation,
    /// On a turn of a conversation only: the context it reused, from an
    /// earlier turn of the same conversation in this TD (`crate::context`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<crate::context::SignedContext>,
    /// What the platform's last verdict said about its patch level when
    /// this answer was computed ([`crate::tcb_disclosure`], since
    /// 2026-10-28). Absent from older receipts, whose signed bytes are
    /// unchanged: absent is not serialized.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tcb: Option<crate::tcb_disclosure::TcbDisclosure>,
    /// The draws of a sampled answer: `temperature`, `top_p`, and the seed,
    /// the caller's or drawn by the TD (since 2026-10-30). Absent: greedy;
    /// a greedy receipt's signed bytes are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<crate::decoding::SignedSampling>,
    /// SHA-256 of the `response_format` schema that masked every token
    /// ([`crate::json_schema::canonical`]), since 2026-10-30. Absent:
    /// unconstrained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema_sha256_hex: Option<String>,
    /// The caller's reference, 64 hex digits (`x0ne.reference`, or the
    /// carrier's `x0ne-usage-reference` on the sealed path), since
    /// 2026-11-18: it ties this receipt to the usage record that names it.
    /// Absent: none was given; such a receipt's signed bytes are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_hex: Option<String>,
    /// SHA-256(reasoning label ‖ salt ‖ reasoning), on an answer that asked for
    /// Qwen3's thinking mode (since 2026-12-18, [`crate::reasoning`]) and on
    /// every gpt-oss answer (since 2026-12-19, [`crate::harmony`]):
    /// `output_commitment_hex` then commits to `content`, this to
    /// `reasoning_content`. Absent: no thinking asked; signed bytes unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_commitment_hex: Option<String>,
    /// gpt-oss only, on its every answer (since 2026-12-18,
    /// [`crate::harmony::asked_effort`]): the reasoning effort its system
    /// message named, `low`, `medium` or `high`. Absent on every other model;
    /// signed bytes unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<crate::harmony::Effort>,
    /// What the model is served with a reservation about, as the catalog of the build that signed
    /// states it ([`crate::registry::catalog::Entry::reservation`], since 2026-12-22). Absent on a
    /// model without one; signed bytes unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_reservation: Option<String>,
    /// Hex of the session public key the hardware attested (report_data
    /// binding, `binding` module) — what the signature verifies under.
    pub session_public_key_hex: String,
    /// Hex ed25519 signature over the canonical JSON of every field above.
    pub signature_hex: String,
}

/// What the caller gets besides the receipt: the salt that opens the
/// commitments. Losing it only loses the ability to PROVE the text —
/// the receipt stays valid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommitmentOpening {
    pub salt_hex: String,
}

/// Which of the two texts a commitment is about.
///
/// SECURITY (2026-09-18): both commitments share one salt, and until
/// this label existed they were the same function of (salt, text). So the two
/// fields were interchangeable: an opening that proved "this was the OUTPUT"
/// proved equally well "this was the PROMPT", and a receipt whose two fields
/// had been swapped still opened. The label makes each commitment say what it
/// is a commitment TO. NUL-terminated so no label is a prefix of another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitmentKind {
    Prompt,
    Output,
    /// `reasoning_content`, on an answer that asked for thinking.
    Reasoning,
}

impl CommitmentKind {
    /// PROTOCOL: `console.html` spells the output label too — a test holds
    /// the two together.
    pub const fn label(self) -> &'static [u8] {
        match self {
            Self::Prompt => b"x0ne-infer/commit/prompt/v1\0",
            Self::Output => b"x0ne-infer/commit/output/v1\0",
            Self::Reasoning => b"x0ne-infer/commit/reasoning/v1\0",
        }
    }
}

fn commit(kind: CommitmentKind, salt: &[u8; 32], text: &str) -> String {
    let mut h = Sha256::new();
    h.update(kind.label());
    h.update(salt);
    h.update(text.as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// The bytes the signature covers: the receipt WITHOUT its signature field,
/// serialized canonically (serde_json preserves struct order).
///
/// PROTOCOL: a verifier in another language cannot be asked to reproduce
/// "whatever serde_json emitted" — key order, escaping and number
/// formatting are implementation details, and a signature scheme whose
/// message is not specifiable is not verifiable by anyone but us. So the
/// answer carries these exact bytes alongside the receipt
/// (`signed_payload_b64`, the JWS pattern): a client verifies the signature
/// over the bytes it was given, then checks that those bytes, parsed, say
/// what the receipt it is displaying says. See `verify_signed_payload`.
///
/// SECURITY: this returned `unwrap_or_default()` — a serialization
/// failure became the EMPTY message, signed without complaint, and every
/// receipt that failed the same way verified against the same signature.
/// A failure is now a failure: nothing is signed, and a verifier says no.
pub(crate) fn signable_bytes(r: &InferenceReceipt) -> Result<Vec<u8>, serde_json::Error> {
    let mut unsigned = r.clone();
    unsigned.signature_hex = String::new();
    serde_json::to_vec(&unsigned)
}

/// One inference, signed: the receipt, the salt that opens it, and the EXACT
/// bytes the signature covers — handed out as they were signed, never
/// re-serialized on the way to the client.
#[derive(Debug, Clone)]
pub struct Signed {
    pub receipt: InferenceReceipt,
    pub opening: CommitmentOpening,
    pub payload: Vec<u8>,
}

/// What a receipt signs about the decoding, besides the texts, and the
/// context a turn of a conversation reused.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecodingClaims {
    pub sampling: Option<crate::decoding::SignedSampling>,
    pub json_schema_sha256_hex: Option<String>,
    pub context: Option<crate::context::SignedContext>,
    /// The caller's reference, signed as `reference_hex`.
    pub reference_hex: Option<String>,
    /// Thinking asked: the output is split ([`crate::reasoning::split`]) and
    /// each part committed apart.
    pub thinking: bool,
    /// gpt-oss: the reasoning effort its system message named, signed as
    /// `reasoning_effort` only beside `thinking` (refused otherwise).
    pub reasoning_effort: Option<crate::harmony::Effort>,
    /// The catalog's reservation on the model served, signed as `model_reservation`: refused
    /// unless it is the one of the receipt's digest ([`reservation_of`]).
    pub model_reservation: Option<String>,
}

impl DecodingClaims {
    /// The claims of the decoding `params` asked for: the receipt says
    /// what the loop was handed, seed included.
    pub fn of(params: &crate::backend::GenerationParams) -> Self {
        Self {
            sampling: params.sampling.map(|s| crate::decoding::SignedSampling {
                temperature: s.temperature,
                top_p: s.top_p,
                seed: s.seed,
            }),
            json_schema_sha256_hex: params
                .json_schema
                .as_ref()
                .map(|s| s.sha256_hex().to_string()),
            context: None,
            reference_hex: None,
            thinking: false,
            reasoning_effort: None,
            model_reservation: None,
        }
    }
}

/// Build and SIGN the receipt for one inference under `proof`.
#[allow(clippy::too_many_arguments)]
pub fn build_signed(
    proof: &Attested,
    identity: &SessionIdentity,
    salt: [u8; 32],
    model_digest_hex: &str,
    prompt: &str,
    output: &str,
    tokens: (u32, u32),
    compute_device: &str,
    isolation: crate::backend::Isolation,
    started_at_unix: u64,
    finished_at_unix: u64,
) -> Result<Signed, serde_json::Error> {
    build_signed_disclosing(
        proof,
        identity,
        salt,
        model_digest_hex,
        prompt,
        output,
        tokens,
        compute_device,
        isolation,
        started_at_unix,
        finished_at_unix,
        None,
    )
}

/// [`build_signed`], the receipt carrying `tcb`: what the platform's last
/// verdict said about its patch level, signed with the rest.
#[allow(clippy::too_many_arguments)]
pub fn build_signed_disclosing(
    proof: &Attested,
    identity: &SessionIdentity,
    salt: [u8; 32],
    model_digest_hex: &str,
    prompt: &str,
    output: &str,
    tokens: (u32, u32),
    compute_device: &str,
    isolation: crate::backend::Isolation,
    started_at_unix: u64,
    finished_at_unix: u64,
    tcb: Option<crate::tcb_disclosure::TcbDisclosure>,
) -> Result<Signed, serde_json::Error> {
    build_signed_decoding(
        proof,
        identity,
        salt,
        model_digest_hex,
        prompt,
        output,
        tokens,
        compute_device,
        isolation,
        started_at_unix,
        finished_at_unix,
        tcb,
        DecodingClaims::default(),
    )
}

/// [`build_signed_disclosing`], the receipt carrying the decoding's
/// `claims`: the sampling and its seed, the schema's digest.
#[allow(clippy::too_many_arguments)]
pub fn build_signed_decoding(
    proof: &Attested,
    identity: &SessionIdentity,
    salt: [u8; 32],
    model_digest_hex: &str,
    prompt: &str,
    output: &str,
    tokens: (u32, u32),
    compute_device: &str,
    isolation: crate::backend::Isolation,
    started_at_unix: u64,
    finished_at_unix: u64,
    tcb: Option<crate::tcb_disclosure::TcbDisclosure>,
    claims: DecodingClaims,
) -> Result<Signed, serde_json::Error> {
    build_signed_decoding_judged(
        proof,
        identity,
        salt,
        model_digest_hex,
        prompt,
        output,
        tokens,
        compute_device,
        isolation,
        started_at_unix,
        finished_at_unix,
        tcb,
        claims,
        || Ok::<(), std::convert::Infallible>(()),
    )
    .map_err(|e| match e {
        NotSigned::Serialize(e) => e,
        NotSigned::Refused(never) => match never {},
    })
}

/// Why [`build_signed_decoding_judged`] handed out no receipt.
#[derive(Debug)]
pub enum NotSigned<E> {
    /// The receipt did not serialize: nothing was judged or signed.
    Serialize(serde_json::Error),
    /// The judgment refused, immediately before the signature or immediately
    /// after it; a signature already made is dropped, never handed out.
    Refused(E),
}

/// What a receipt commits to as the answer.
///
/// gpt-oss's channels are not two strings a caller holds: what a split had
/// written when its answer stopped before `<|return|>`, or was refused, is
/// not an answer to sign.
///
/// ```compile_fail
/// use x0ne_infer::receipt::Output;
/// // What `Split::feed` wrote of an answer that then stopped on `<|endoftext|>`.
/// let _ = Output::Channels { reasoning: "", content: "Paris" };
/// ```
///
/// They are an answer [`crate::harmony::generate`] gave, counts included, and
/// nothing else is taken: channels split from pieces a caller holds are none.
///
/// ```
/// use x0ne_infer::harmony::{split, Marker, Piece};
/// let said = [
///     Piece::Marker(Marker::Channel),
///     Piece::Text("final"),
///     Piece::Marker(Marker::Message),
///     Piece::Text("Paris"),
/// ];
/// // Stopped before `<|return|>` with budget left: no channels at all.
/// assert!(split(&said, false).is_err());
/// let whole = [&said[..], &[Piece::Marker(Marker::Return)]].concat();
/// let channels = split(&whole, false).unwrap();
/// assert_eq!((channels.reasoning(), channels.content()), ("", "Paris"));
/// ```
///
/// ```compile_fail
/// use x0ne_infer::harmony::{split, Marker, Piece};
/// use x0ne_infer::receipt::Output;
/// let whole = [
///     Piece::Marker(Marker::Channel),
///     Piece::Text("final"),
///     Piece::Marker(Marker::Message),
///     Piece::Text("Paris"),
///     Piece::Marker(Marker::Return),
/// ];
/// let channels = split(&whole, false).unwrap();
/// let _ = Output::Channels(&channels);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output<'a> {
    /// The model's text: committed whole, or split by Qwen3's block
    /// ([`crate::reasoning::split`]) when the claims say thinking.
    Text(&'a str),
    /// gpt-oss's answer split by channel: the final message as `content`,
    /// the analysis as `reasoning_content`. Only a split that reached its
    /// end makes one ([`crate::harmony::Channels`]).
    Channels(&'a crate::harmony::Answer),
}

/// [`build_signed_decoding`], judged by `live` immediately before the
/// signature and again immediately after it: a receipt is handed out only
/// when both judgments passed. The arguments are evaluated, the commitments
/// computed and the payload serialized before the first judgment; between
/// it and the second there is only the signing call and the hex of its
/// result. What happens past the second is not judged here.
#[allow(clippy::too_many_arguments)]
pub fn build_signed_decoding_judged<E>(
    proof: &Attested,
    identity: &SessionIdentity,
    salt: [u8; 32],
    model_digest_hex: &str,
    prompt: &str,
    output: &str,
    tokens: (u32, u32),
    compute_device: &str,
    isolation: crate::backend::Isolation,
    started_at_unix: u64,
    finished_at_unix: u64,
    tcb: Option<crate::tcb_disclosure::TcbDisclosure>,
    claims: DecodingClaims,
    live: impl Fn() -> Result<(), E>,
) -> Result<Signed, NotSigned<E>> {
    build_signed_output_judged(
        proof,
        identity,
        salt,
        model_digest_hex,
        prompt,
        Output::Text(output),
        tokens,
        compute_device,
        isolation,
        started_at_unix,
        finished_at_unix,
        tcb,
        claims,
        live,
    )
}

/// [`build_signed_decoding_judged`] over an [`Output`]: a text, or
/// gpt-oss's channels, each committed apart, always, beside the effort the
/// claims sign; a harmony answer without its effort is not built.
#[allow(clippy::too_many_arguments)]
pub fn build_signed_output_judged<E>(
    proof: &Attested,
    identity: &SessionIdentity,
    salt: [u8; 32],
    model_digest_hex: &str,
    prompt: &str,
    output: Output<'_>,
    tokens: (u32, u32),
    compute_device: &str,
    isolation: crate::backend::Isolation,
    started_at_unix: u64,
    finished_at_unix: u64,
    tcb: Option<crate::tcb_disclosure::TcbDisclosure>,
    claims: DecodingClaims,
    live: impl Fn() -> Result<(), E>,
) -> Result<Signed, NotSigned<E>> {
    // An effort qualifies a reasoning: signed only beside its commitment.
    if claims.reasoning_effort.is_some() && !claims.thinking {
        return Err(NotSigned::Serialize(serde::ser::Error::custom(
            "a reasoning effort is signed only beside a reasoning commitment",
        )));
    }
    // SECURITY: the receipt states the catalog's reservation on its model, exactly: a receipt silent
    // on it, or that says another, is not built.
    if claims.model_reservation.as_deref() != reservation_of(model_digest_hex) {
        return Err(NotSigned::Serialize(serde::ser::Error::custom(
            "a receipt is signed only with the catalog's reservation on its model",
        )));
    }
    let (reasoning_commitment_hex, output_commitment_hex) = match output {
        // SECURITY: gpt-oss's answer is its channels, whoever builds the receipt: a text under one
        // of its digests would commit to no reasoning, or to one split another way.
        Output::Text(_) if is_gpt_oss_digest(model_digest_hex) => {
            return Err(NotSigned::Serialize(serde::ser::Error::custom(
                "a gpt-oss answer is signed by channel, never as one text",
            )));
        }
        // SECURITY: an effort is gpt-oss's, whose answer is never a text: under any other digest,
        // known or not, a text signed with one would state what its model has no meaning for.
        Output::Text(_) if claims.reasoning_effort.is_some() => {
            return Err(NotSigned::Serialize(serde::ser::Error::custom(
                "a reasoning effort is signed only beside a harmony answer's channels",
            )));
        }
        // Thinking asked: `output` is the model's text, block included; each
        // part is committed as the answer shows it (`crate::reasoning::split`).
        Output::Text(output) if claims.thinking => {
            let (reasoning, content) = crate::reasoning::split(output);
            (
                Some(commit(CommitmentKind::Reasoning, &salt, &reasoning)),
                commit(CommitmentKind::Output, &salt, &content),
            )
        }
        Output::Text(output) => (None, commit(CommitmentKind::Output, &salt, output)),
        // gpt-oss: both channels, always, an empty reasoning included, beside
        // the effort its prompt named.
        Output::Channels(answer) => {
            // SECURITY: under any other digest, known or not, a receipt would state an effort its
            // model has no meaning for.
            if !is_gpt_oss_digest(model_digest_hex) {
                return Err(NotSigned::Serialize(serde::ser::Error::custom(
                    "a harmony answer is signed only under a digest the catalog pins for gpt-oss",
                )));
            }
            // SECURITY: no figure is signed past the context gpt-oss is served in.
            if u64::from(tokens.0) + u64::from(tokens.1)
                > crate::core_backend::GPT_OSS_CONTEXT as u64
            {
                return Err(NotSigned::Serialize(serde::ser::Error::custom(
                    "a harmony answer is signed only within the context gpt-oss is served in",
                )));
            }
            // SECURITY: the counts signed are those of the loop that wrote these channels.
            if tokens != answer.tokens() {
                return Err(NotSigned::Serialize(serde::ser::Error::custom(
                    "a harmony answer is signed only with the counts of the loop that wrote it",
                )));
            }
            // SECURITY: the effort signed is read back from the prompt committed beside it.
            if claims.reasoning_effort.is_none()
                || claims.reasoning_effort != crate::harmony::effort_of(prompt)
            {
                return Err(NotSigned::Serialize(serde::ser::Error::custom(
                    "a harmony answer is signed only with the reasoning effort its prompt names",
                )));
            }
            let channels = answer.channels();
            (
                Some(commit(
                    CommitmentKind::Reasoning,
                    &salt,
                    channels.reasoning(),
                )),
                commit(CommitmentKind::Output, &salt, channels.content()),
            )
        }
    };
    let mut receipt = InferenceReceipt {
        execution: ExecutionReceipt {
            workload: proof.identity().name.clone(),
            environment: proof.environment().clone(),
            verdict: Some(proof.verdict().clone()),
            started_at_unix,
            finished_at_unix,
            actions: vec![("Infer".into(), true)],
        },
        model_digest_hex: model_digest_hex.to_string(),
        prompt_commitment_hex: commit(CommitmentKind::Prompt, &salt, prompt),
        output_commitment_hex,
        prompt_tokens: tokens.0,
        completion_tokens: tokens.1,
        compute_device: compute_device.to_string(),
        isolation,
        context: claims.context,
        tcb,
        sampling: claims.sampling,
        json_schema_sha256_hex: claims.json_schema_sha256_hex,
        reference_hex: claims.reference_hex,
        reasoning_commitment_hex,
        reasoning_effort: claims.reasoning_effort,
        model_reservation: claims.model_reservation,
        session_public_key_hex: identity
            .public_key()
            .as_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
        signature_hex: String::new(),
    };
    let payload = signable_bytes(&receipt).map_err(NotSigned::Serialize)?;
    let opening = CommitmentOpening {
        salt_hex: salt.iter().map(|b| format!("{b:02x}")).collect(),
    };
    live().map_err(NotSigned::Refused)?;
    let sig = identity.sign_receipt(&payload);
    receipt.signature_hex = sig.to_bytes().iter().map(|b| format!("{b:02x}")).collect();
    live().map_err(NotSigned::Refused)?;
    Ok(Signed {
        receipt,
        opening,
        payload,
    })
}

/// Client-side verification: signature under the receipt's own key, and —
/// given the opening and the texts — the commitments. Checking that the KEY
/// is the attested one is `binding::verify_binding`, against the quote.
pub fn verify_signed(receipt: &InferenceReceipt) -> bool {
    let Ok(key_bytes) = hex_array::<32>(&receipt.session_public_key_hex) else {
        return false;
    };
    let Ok(sig_bytes) = hex_array::<64>(&receipt.signature_hex) else {
        return false;
    };
    let Ok(key) = ed25519_dalek::VerifyingKey::from_bytes(&key_bytes) else {
        return false;
    };
    let sig = ed25519_dalek::Signature::from_bytes(&sig_bytes);
    let Ok(payload) = signable_bytes(receipt) else {
        return false;
    };
    crate::binding::verify_receipt_signature(&key, &payload, &sig)
}

/// Open a commitment: does (salt, text) match what the receipt committed to?
/// Verify a signature over the EXACT bytes a client was handed, and confirm
/// those bytes are the receipt it is looking at.
///
/// This is what a third-party verifier runs. `payload` is what the answer
/// carried verbatim; `receipt` is the parsed object the caller is about to
/// trust. Both must agree, or the answer is showing one thing and proving
/// another — the substitution this function exists to catch.
pub fn verify_signed_payload(payload: &[u8], receipt: &InferenceReceipt) -> bool {
    let Ok(sig_bytes) = hex_array::<64>(&receipt.signature_hex) else {
        return false;
    };
    let Ok(key_bytes) = hex_array::<32>(&receipt.session_public_key_hex) else {
        return false;
    };
    let Ok(key) = ed25519_dalek::VerifyingKey::from_bytes(&key_bytes) else {
        return false;
    };
    let sig = ed25519_dalek::Signature::from_bytes(&sig_bytes);
    if !crate::binding::verify_receipt_signature(&key, payload, &sig) {
        return false;
    }
    // The signed bytes must BE this receipt, minus its signature.
    signable_bytes(receipt).is_ok_and(|b| b == payload)
}

pub fn verify_commitment(
    kind: CommitmentKind,
    commitment_hex: &str,
    opening: &CommitmentOpening,
    text: &str,
) -> bool {
    let Ok(salt) = hex_array::<32>(&opening.salt_hex) else {
        return false;
    };
    commit(kind, &salt, text) == commitment_hex
}

#[cfg(test)]
mod tests {

    /// A third-party verifier checks the signature over the bytes it was
    /// GIVEN, then that those bytes are the receipt it is displaying.
    ///
    /// SECURITY: this is what a browser console runs. A failure means either
    /// the two halves disagree (a client could verify a signature over one
    /// document while showing another — the substitution the payload exists
    /// to prevent) or the payload no longer matches what we sign.
    #[test]
    fn the_signed_payload_is_the_receipt_and_any_substitution_is_caught() {
        let id = SessionIdentity::generate([11u8; 32], [13u8; 32]);
        let Signed {
            receipt, payload, ..
        } = build_signed(
            &proof(),
            &id,
            [5u8; 32],
            "abcd",
            "a prompt",
            "an output",
            (2, 2),
            "cpu",
            crate::backend::Isolation::NONE_OF_IT,
            1_000,
            1_001,
        )
        .unwrap();
        // The bytes handed out ARE the bytes signed, not a second serialization.
        assert_eq!(payload, signable_bytes(&receipt).unwrap());
        assert!(verify_signed_payload(&payload, &receipt));

        // A payload that verifies under the signature but is NOT this
        // receipt cannot exist — but a client handed a DIFFERENT receipt
        // with the same payload must refuse.
        let mut swapped = receipt.clone();
        swapped.model_digest_hex = "0".repeat(64);
        assert!(
            !verify_signed_payload(&payload, &swapped),
            "the payload must be checked against the receipt, not just the signature"
        );

        // And a tampered payload fails the signature outright.
        let mut tampered = payload.clone();
        let last = tampered.len() - 2;
        tampered[last] ^= 0x20;
        assert!(!verify_signed_payload(&tampered, &receipt));
    }
    /// SECURITY: the caller's reference is signed with the rest: a failure
    /// means a receipt can be shown under another reference than the one its
    /// usage record names. Without one, the signed bytes are the old ones.
    #[test]
    fn a_reference_is_signed_and_its_absence_changes_no_byte() {
        let id = SessionIdentity::generate([11u8; 32], [13u8; 32]);
        let build = |reference_hex: Option<String>| {
            build_signed_decoding(
                &proof(),
                &id,
                [5u8; 32],
                "abcd",
                "a prompt",
                "an output",
                (2, 2),
                "cpu",
                crate::backend::Isolation::NONE_OF_IT,
                1_000,
                1_001,
                None,
                DecodingClaims {
                    reference_hex,
                    ..DecodingClaims::default()
                },
            )
            .unwrap()
        };
        let plain = build(None);
        assert!(!String::from_utf8_lossy(&plain.payload).contains("reference_hex"));
        let named = build(Some("3c".repeat(32)));
        let signed: serde_json::Value = serde_json::from_slice(&named.payload).unwrap();
        assert_eq!(signed["reference_hex"], "3c".repeat(32));
        assert!(verify_signed_payload(&named.payload, &named.receipt));
        let mut other = named.receipt.clone();
        other.reference_hex = Some("3d".repeat(32));
        assert!(!verify_signed_payload(&named.payload, &other));
        assert!(!verify_signed(&other));
    }

    /// gpt-oss's reasoning effort, the one its system message named, is
    /// signed with the rest, beside the channels it qualifies: a failure
    /// means the effort an answer shows is not attributable to the TD.
    /// Without one, a text's signed bytes are the old ones.
    #[test]
    fn a_reasoning_effort_is_signed_and_its_absence_changes_no_byte() {
        let said = crate::harmony::said("why", "an output", (2, 2));
        let build = |reasoning_effort: Option<crate::harmony::Effort>| {
            let output = match reasoning_effort {
                Some(_) => Output::Channels(&said),
                None => Output::Text("an output"),
            };
            let claims = DecodingClaims {
                thinking: true,
                reasoning_effort,
                ..DecodingClaims::default()
            };
            signed_output(output, claims).unwrap()
        };
        let plain = build(None);
        assert!(!String::from_utf8_lossy(&plain.payload).contains("reasoning_effort"));
        for (effort, said) in [
            (crate::harmony::Effort::Low, "low"),
            (crate::harmony::Effort::Medium, "medium"),
            (crate::harmony::Effort::High, "high"),
        ] {
            let named = build(Some(effort));
            let signed: serde_json::Value = serde_json::from_slice(&named.payload).unwrap();
            assert_eq!(signed["reasoning_effort"], said);
            assert_eq!(
                serde_json::to_value(&named.receipt).unwrap()["reasoning_effort"],
                said
            );
            assert!(verify_signed_payload(&named.payload, &named.receipt));
            let mut other = named.receipt.clone();
            other.reasoning_effort = Some(if effort == crate::harmony::Effort::Low {
                crate::harmony::Effort::High
            } else {
                crate::harmony::Effort::Low
            });
            assert!(!verify_signed_payload(&named.payload, &other));
            assert!(!verify_signed(&other));
        }
    }

    /// SECURITY: an effort is signed only beside the reasoning commitment it
    /// qualifies: a failure means a receipt names how hard the model reasoned
    /// while committing to no reasoning the client was shown.
    #[test]
    fn a_reasoning_effort_without_a_reasoning_commitment_is_not_signed() {
        let id = SessionIdentity::generate([11u8; 32], [13u8; 32]);
        let built = build_signed_decoding(
            &proof(),
            &id,
            [5u8; 32],
            "abcd",
            "a prompt",
            "an output",
            (2, 2),
            "cpu",
            crate::backend::Isolation::NONE_OF_IT,
            1_000,
            1_001,
            None,
            DecodingClaims {
                reasoning_effort: Some(crate::harmony::Effort::Low),
                ..DecodingClaims::default()
            },
        );
        assert!(built.is_err());
    }

    /// [`build_signed_output_judged`] with `output` and `claims`, never refused by its judgment:
    /// channels under gpt-oss:20b's digest, a text under one no catalog pins.
    fn signed_output(output: Output<'_>, claims: DecodingClaims) -> Result<Signed, String> {
        match output {
            Output::Channels(_) => signed_model(&pinned_digest("gpt-oss:20b"), output, claims),
            Output::Text(_) => signed_model("abcd", output, claims),
        }
    }

    /// [`signed_output`], for the model of the served digest `digest`.
    /// A harmony answer's prompt, on a fixed day, that names `effort`.
    fn harmony_prompt(effort: crate::harmony::Effort) -> String {
        let hi = [crate::server::ChatMessage {
            role: "user".into(),
            content: "hi".into(),
        }];
        let day = crate::harmony::Day::parse("2026-12-22").unwrap();
        let prompt = crate::harmony::prompt(&hi, effort, &day).unwrap();
        prompt.as_str().to_string()
    }

    /// [`signed_prompt`] of the prompt `output`'s model reads: gpt-oss's names the effort claimed.
    fn signed_model(
        digest: &str,
        output: Output<'_>,
        claims: DecodingClaims,
    ) -> Result<Signed, String> {
        let prompt = match output {
            Output::Channels(_) => harmony_prompt(
                claims
                    .reasoning_effort
                    .unwrap_or(crate::harmony::Effort::DEFAULT),
            ),
            Output::Text(_) => "a prompt".into(),
        };
        signed_prompt(digest, &prompt, output, claims)
    }

    fn signed_prompt(
        digest: &str,
        prompt: &str,
        output: Output<'_>,
        claims: DecodingClaims,
    ) -> Result<Signed, String> {
        signed_counted(digest, prompt, output, (2, 2), claims)
    }

    fn signed_counted(
        digest: &str,
        prompt: &str,
        output: Output<'_>,
        tokens: (u32, u32),
        claims: DecodingClaims,
    ) -> Result<Signed, String> {
        let id = SessionIdentity::generate([11u8; 32], [13u8; 32]);
        build_signed_output_judged(
            &proof(),
            &id,
            [5u8; 32],
            digest,
            prompt,
            output,
            tokens,
            "cpu",
            crate::backend::Isolation::NONE_OF_IT,
            1_000,
            1_001,
            None,
            claims,
            || Ok::<(), std::convert::Infallible>(()),
        )
        .map_err(|e| match e {
            NotSigned::Serialize(e) => e.to_string(),
            NotSigned::Refused(never) => match never {},
        })
    }

    /// SECURITY: gpt-oss's two channels are committed apart, each on the
    /// text shown: the output commitment opens on `content` alone, the
    /// reasoning commitment on `reasoning_content` alone, an empty reasoning
    /// included, and neither on the other nor on the two joined; the effort
    /// is signed beside them. A failure: a receipt that commits to a text the
    /// client was not shown, or omits one it was.
    #[test]
    fn a_harmony_answer_commits_each_channel_apart_and_signs_its_effort() {
        let claims = DecodingClaims {
            thinking: true,
            reasoning_effort: Some(crate::harmony::Effort::High),
            ..DecodingClaims::default()
        };
        for (reasoning, content) in [
            ("The user asks.", "Paris"),
            ("", "Paris"),
            ("The user asks.", ""),
            ("<think>a</think>b", "c"),
        ] {
            let said = crate::harmony::said(reasoning, content, (2, 2));
            let s = signed_output(Output::Channels(&said), claims.clone()).unwrap();
            let r = &s.receipt;
            assert!(verify_signed_payload(&s.payload, r));
            let committed = r.reasoning_commitment_hex.as_deref().expect("committed");
            let opens = |kind, commitment: &str, text: &str| {
                verify_commitment(kind, commitment, &s.opening, text)
            };
            use CommitmentKind::{Output as Out, Reasoning};
            assert!(opens(Out, &r.output_commitment_hex, content), "{content:?}");
            assert!(opens(Reasoning, committed, reasoning), "{reasoning:?}");
            if reasoning != content {
                assert!(!opens(Out, &r.output_commitment_hex, reasoning));
                assert!(!opens(Reasoning, committed, content));
            }
            let joined = format!("{reasoning}{content}");
            if !reasoning.is_empty() && !content.is_empty() {
                assert!(!opens(Out, &r.output_commitment_hex, &joined));
            }
            let signed: serde_json::Value = serde_json::from_slice(&s.payload).unwrap();
            assert_eq!(signed["reasoning_effort"], "high");
        }
    }

    /// SECURITY: a harmony answer is signed only with its effort and its
    /// reasoning commitment: one without either is not built. A failure: a
    /// gpt-oss receipt that says nothing of how hard the model reasoned, or
    /// of what it reasoned.
    #[test]
    fn a_harmony_answer_without_its_effort_or_its_reasoning_is_not_signed() {
        let said = crate::harmony::said("r", "c", (2, 2));
        let channels = Output::Channels(&said);
        for claims in [
            DecodingClaims::default(),
            DecodingClaims {
                thinking: true,
                ..DecodingClaims::default()
            },
            DecodingClaims {
                reasoning_effort: Some(crate::harmony::Effort::Low),
                ..DecodingClaims::default()
            },
        ] {
            assert!(
                signed_output(channels, claims.clone()).is_err(),
                "{claims:?}"
            );
        }
    }

    /// SECURITY: an effort is signed beside a harmony answer's channels and nowhere else: a text
    /// is never signed with one, whatever its model's digest and whether or not it reasons. A
    /// failure: a receipt of Qwen3 or Ministral 3 carries a `reasoning_effort`, a field its model
    /// has no meaning for and that docs/api.md says is absent there.
    #[test]
    fn a_text_is_never_signed_with_a_reasoning_effort() {
        let mut digests = vec!["abcd".to_string(), "ab".repeat(32)];
        digests.extend(["qwen3:0.6b", "qwen3:32b", "ministral3:14b"].map(pinned_digest));
        for digest in digests {
            for effort in [
                crate::harmony::Effort::Low,
                crate::harmony::Effort::Medium,
                crate::harmony::Effort::High,
            ] {
                for text in ["<think>why</think>an output", "an output"] {
                    let claims = DecodingClaims {
                        thinking: true,
                        reasoning_effort: Some(effort),
                        ..DecodingClaims::default()
                    };
                    let why = signed_model(&digest, Output::Text(text), claims)
                        .map(|s| String::from_utf8(s.payload).unwrap())
                        .expect_err("a text signed with an effort");
                    assert!(why.contains("effort"), "{digest} {effort:?}: {why}");
                }
            }
            // The same text without an effort is signed as it always was.
            let plain = DecodingClaims {
                thinking: true,
                ..DecodingClaims::default()
            };
            let signed = signed_model(&digest, Output::Text("an output"), plain).unwrap();
            assert!(!String::from_utf8_lossy(&signed.payload).contains("reasoning_effort"));
        }
    }

    /// SECURITY: harmony's channels, and the effort beside them, are signed under gpt-oss's
    /// digests alone: under Qwen3's, Ministral 3's or one no catalog pins, nothing is built. A
    /// failure: a receipt of another family carries a `reasoning_effort`, a field its model has
    /// no meaning for and that docs/api.md says is absent there.
    #[test]
    fn channels_are_signed_under_gpt_oss_digests_alone() {
        let said = crate::harmony::said("why", "an output", (2, 2));
        let mut digests = vec!["abcd".to_string(), "ab".repeat(32), String::new()];
        for entry in crate::registry::Catalog::embedded().models {
            if !crate::harmony::is_gpt_oss(&entry.name) {
                digests.extend(entry.digest_sha256);
            }
        }
        assert!(digests.len() > 5, "the catalog's other families");
        for digest in digests {
            let why = signed_model(&digest, Output::Channels(&said), harmony_claims())
                .map(|s| String::from_utf8(s.payload).unwrap())
                .expect_err("channels signed under another model's digest");
            assert!(why.contains("gpt-oss"), "{digest}: {why}");
        }
        let small = pinned_digest("gpt-oss:20b");
        for digest in [small.to_uppercase(), small] {
            assert!(signed_model(&digest, Output::Channels(&said), harmony_claims()).is_ok());
        }
    }

    /// SECURITY: no receipt of a gpt-oss answer counts more tokens than its served context: the
    /// signer refuses, whatever produced the answer. A failure: a signed figure of an answer
    /// computed where the engine was never checked.
    #[test]
    fn channels_past_the_served_context_are_not_signed() {
        let context = u32::try_from(crate::core_backend::GPT_OSS_CONTEXT).unwrap();
        let digest = pinned_digest("gpt-oss:20b");
        let prompt = harmony_prompt(harmony_claims().reasoning_effort.unwrap());
        let signed = |tokens| {
            signed_counted(
                &digest,
                &prompt,
                Output::Channels(&crate::harmony::said("why", "an output", tokens)),
                tokens,
                harmony_claims(),
            )
        };
        for tokens in [(1, 1), (context - 1, 1), (1000, context - 1000)] {
            assert!(signed(tokens).is_ok(), "{tokens:?}");
        }
        for tokens in [
            (context, 1),
            (context - 1, 2),
            (context + 1, 0),
            (0, context + 1),
            (u32::MAX, u32::MAX),
        ] {
            let why = signed(tokens)
                .map(|_| ())
                .expect_err("signed past the context");
            assert!(why.contains("context"), "{tokens:?}: {why}");
        }
    }

    /// SECURITY: a harmony answer is signed under the counts of the loop that wrote its channels,
    /// and no others, even within the context. A failure: an adapter that counts the final
    /// channel alone, 4 tokens of 16, gets 2056 tokens signed as 2044.
    #[test]
    fn channels_are_signed_only_with_the_counts_of_their_own_loop() {
        let digest = pinned_digest("gpt-oss:20b");
        let prompt = harmony_prompt(harmony_claims().reasoning_effort.unwrap());
        let said = crate::harmony::said("why", "an output", (1000, 16));
        let signed = |tokens| {
            let output = Output::Channels(&said);
            signed_counted(&digest, &prompt, output, tokens, harmony_claims())
        };
        let s = signed((1000, 16)).unwrap();
        assert_eq!(
            (s.receipt.prompt_tokens, s.receipt.completion_tokens),
            (1000, 16)
        );
        for tokens in [
            (1000, 4),
            (1000, 15),
            (1000, 17),
            (999, 16),
            (16, 1000),
            (0, 0),
        ] {
            let why = signed(tokens)
                .map(|_| ())
                .expect_err("signed under other counts than the loop's");
            assert!(why.contains("counts of the loop"), "{tokens:?}: {why}");
        }
    }

    /// SECURITY: the effort a harmony answer signs is the one its committed prompt names, in the
    /// system message the template opens with: another one, a prompt that names none, and one that
    /// only quotes such a message in a user's turn are refused. A failure: a receipt that commits
    /// to a prompt of one effort and states another.
    #[test]
    fn an_effort_is_signed_only_with_the_prompt_that_names_it() {
        use crate::harmony::Effort::{High, Low, Medium};
        let said = crate::harmony::said("why", "an output", (2, 2));
        let digest = pinned_digest("gpt-oss:20b");
        let sign = |prompt: &str, effort| {
            let claims = DecodingClaims {
                reasoning_effort: Some(effort),
                ..harmony_claims()
            };
            signed_prompt(&digest, prompt, Output::Channels(&said), claims)
                .map(|s| String::from_utf8(s.payload).unwrap())
        };
        for named in [Low, Medium, High] {
            let prompt = harmony_prompt(named);
            for claimed in [Low, Medium, High] {
                let signed = sign(&prompt, claimed);
                assert_eq!(signed.is_ok(), claimed == named, "{named:?} {claimed:?}");
                if let Err(why) = signed {
                    assert!(why.contains("effort"), "{why}");
                }
            }
            let quoted = format!("<|start|>user<|message|>{prompt}");
            let undated = prompt.replacen("2026-12-22", "2026-13-22", 1);
            let other = prompt.replacen("Reasoning: ", "Reasoning: x", 1);
            for prompt in ["a prompt", "", &quoted, &undated, &other] {
                assert!(sign(prompt, named).is_err(), "{prompt:.80}");
            }
        }
    }

    use crate::harmony::scripted::pinned as pinned_digest;

    /// `name`'s answer as its server commits it: gpt-oss's by channel beside its effort, any other
    /// model's as a text, with the catalog's reservation if any. Every value but the model's digest is fixed.
    fn signed_for(name: &str) -> Result<Signed, String> {
        if name.starts_with("gpt-oss:") {
            let said = crate::harmony::said("r", "c", (2, 2));
            let output = Output::Channels(&said);
            let digest = pinned_digest(name);
            let claims = DecodingClaims {
                model_reservation: reservation_of(&digest).map(str::to_string),
                ..harmony_claims()
            };
            signed_model(&digest, output, claims)
        } else {
            let output = Output::Text("an output");
            signed_model(&pinned_digest(name), output, DecodingClaims::default())
        }
    }

    fn harmony_claims() -> DecodingClaims {
        DecodingClaims {
            thinking: true,
            reasoning_effort: Some(crate::harmony::Effort::Medium),
            ..DecodingClaims::default()
        }
    }

    /// SECURITY: the receipts of every model but gpt-oss:120b keep, byte for byte, the payload
    /// they had before a receipt could sign a model's reservation
    /// (tests/receipts/payloads_before_model_reservation.tsv: name, tab, payload). A failure: a
    /// model without a reservation has another signed payload, which a published verifier may
    /// refuse.
    #[test]
    fn every_other_models_receipt_keeps_the_bytes_it_had_before_reservations() {
        let frozen = include_str!("../tests/receipts/payloads_before_model_reservation.tsv");
        let mut now = String::new();
        for e in crate::registry::Catalog::embedded().models {
            if e.name != "gpt-oss:120b" {
                let signed = signed_for(&e.name).unwrap();
                assert!(verify_signed_payload(&signed.payload, &signed.receipt));
                let payload = String::from_utf8(signed.payload).unwrap();
                now += &format!("{}\t{payload}\n", e.name);
            }
        }
        assert!(now == frozen, "the payloads now:\n{now}");
    }

    /// SECURITY: gpt-oss:120b's reservation is under the signature: its receipt verifies, and one
    /// that shows another text, an empty one or none does not, nor does a payload without it. The
    /// console page compares every key of the two sides: they agree on the receipt as signed, and
    /// part on each of those. A failure: a carrier can soften or drop the reservation unseen.
    #[test]
    fn a_reservation_altered_or_removed_is_refused() {
        let s = signed_for("gpt-oss:120b").unwrap();
        let said = s.receipt.model_reservation.clone().expect("a reservation");
        assert_eq!(
            Some(said.as_str()),
            reservation_of(&pinned_digest("gpt-oss:120b"))
        );
        assert!(verify_signed(&s.receipt) && verify_signed_payload(&s.payload, &s.receipt));
        let page = include_str!("console.html");
        assert!(page.contains("new Set([...Object.keys(signed), ...Object.keys(receipt)])"));
        let shown_as_signed = |r: &InferenceReceipt| {
            let mut shown = serde_json::to_value(r).unwrap();
            shown["signature_hex"] = "".into();
            shown == serde_json::from_slice::<serde_json::Value>(&s.payload).unwrap()
        };
        assert!(shown_as_signed(&s.receipt));
        for other in [
            None,
            Some(String::new()),
            Some(said.replace("0.391", "0.191")),
        ] {
            let mut r = s.receipt.clone();
            r.model_reservation = other;
            assert!(!verify_signed(&r), "{:?}", r.model_reservation);
            assert!(!verify_signed_payload(&s.payload, &r));
            assert!(!shown_as_signed(&r));
            let payload = signable_bytes(&r).unwrap();
            assert!(!verify_signed_payload(&payload, &r), "payload rewritten");
        }
    }

    /// A reservation the catalog does not hold for the model is not signed: another text on
    /// gpt-oss:120b, or any text on a model without one.
    #[test]
    fn a_reservation_that_is_not_the_catalogs_is_not_signed() {
        for name in ["gpt-oss:120b", "gpt-oss:20b"] {
            let said = crate::harmony::said("r", "c", (2, 2));
            let output = Output::Channels(&said);
            let claims = DecodingClaims {
                model_reservation: Some("Every gate is green.".into()),
                ..harmony_claims()
            };
            let built = signed_model(&pinned_digest(name), output, claims);
            assert!(built.is_err(), "{name}");
        }
    }

    /// SECURITY: gpt-oss:120b is served with a quality gate red, and its receipt says so or is not
    /// signed. A failure: an answer of it leaves with a receipt that is silent on the gate.
    #[test]
    fn a_gpt_oss_120b_receipt_without_its_reservation_is_not_signed() {
        let digest = pinned_digest("gpt-oss:120b");
        let said = crate::harmony::said("r", "c", (2, 2));
        let channels = Output::Channels(&said);
        for (digest, output, claims) in [
            (digest.clone(), channels, harmony_claims()),
            (digest.to_uppercase(), channels, harmony_claims()),
            (digest, Output::Text("t"), DecodingClaims::default()),
        ] {
            let why = signed_model(&digest, output, claims)
                .map(|s| String::from_utf8(s.payload).unwrap())
                .expect_err("signed without its reservation");
            assert!(why.contains("reservation"), "{why}");
        }
    }

    /// SECURITY: an answer of gpt-oss is signed by channel or not at all,
    /// whoever asks: a text under either of its served digests, in either
    /// case, thinking claimed or not, its reservation right, is refused by
    /// name. A failure: a gpt-oss receipt that commits to no reasoning.
    #[test]
    fn a_text_under_gpt_oss_digests_is_not_signed() {
        for name in ["gpt-oss:20b", "gpt-oss:120b"] {
            let pin = pinned_digest(name);
            for digest in [pin.clone(), pin.to_uppercase()] {
                for claims in [DecodingClaims::default(), harmony_claims()] {
                    let claims = DecodingClaims {
                        model_reservation: reservation_of(&pin).map(str::to_string),
                        ..claims
                    };
                    let why = signed_model(&digest, Output::Text("t"), claims)
                        .map(|s| String::from_utf8(s.payload).unwrap())
                        .expect_err("a text signed for gpt-oss");
                    assert!(why.contains("channel"), "{name}: {why}");
                }
            }
        }
    }

    /// SECURITY: a text's receipt, Qwen3's and Ministral 3's, keeps the
    /// bytes it had before gpt-oss was served: the SHA-256 of its signed
    /// payload and of its signature, with and without thinking, as the tree
    /// before gpt-oss was served built them from this fixture (key, salt,
    /// proof, texts, times fixed; Ed25519 is deterministic). Through both entries,
    /// [`build_signed_decoding`] and [`build_signed_output_judged`] over
    /// [`Output::Text`]. A failure: one byte of a text's receipt moved.
    #[test]
    fn a_texts_receipt_keeps_the_bytes_it_had_before_harmony() {
        let id = SessionIdentity::generate([11u8; 32], [13u8; 32]);
        let sha = |b: &[u8]| -> String {
            Sha256::digest(b)
                .iter()
                .map(|x| format!("{x:02x}"))
                .collect()
        };
        // (thinking, payload SHA-256, signature_hex SHA-256, payload length)
        let pinned = [
            (
                false,
                "cc587663c7c24fa9beafa29cb0b4542680cc3166ed394bfd0de1f4f018f722d2",
                "8014c0b9dbaf65bb844b971b97a61ca128aa071e66d598f2ef83cbb4dd0ef50a",
                933,
            ),
            (
                true,
                "7075905854e5e2dfccb586b9f49541cff5e5aedf4834a1b7867f6641ac92a685",
                "ecfabb5ab441e732490e3e8f4040dc4d57363a0e637fb1e0240174746b369799",
                1027,
            ),
        ];
        let text = "<think>\nr\n</think>\n\nc";
        for (thinking, payload, signature, len) in pinned {
            let claims = DecodingClaims {
                thinking,
                ..DecodingClaims::default()
            };
            let decoding = build_signed_decoding(
                &proof(),
                &id,
                [5u8; 32],
                "abcd",
                "a prompt",
                text,
                (2, 2),
                "cpu",
                crate::backend::Isolation::NONE_OF_IT,
                1_000,
                1_001,
                None,
                claims.clone(),
            )
            .unwrap();
            let output = signed_output(Output::Text(text), claims).unwrap();
            for s in [decoding, output] {
                assert_eq!(s.payload.len(), len, "{thinking}");
                assert_eq!(sha(&s.payload), payload, "{thinking}");
                assert_eq!(
                    sha(s.receipt.signature_hex.as_bytes()),
                    signature,
                    "{thinking}"
                );
                assert!(verify_signed_payload(&s.payload, &s.receipt));
            }
        }
    }

    /// SECURITY: a judged receipt is handed out only when its judgment passed
    /// immediately before the signature and again immediately after it. A
    /// failure means a receipt leaves although the lease it is judged with
    /// had ended by the time it was signed.
    #[test]
    fn a_judged_receipt_is_handed_out_only_when_live_on_both_sides_of_its_signature() {
        let id = SessionIdentity::generate([11u8; 32], [13u8; 32]);
        // `refuse_at`: the judgment (1st, 2nd) that refuses; the judgments made.
        let build = |refuse_at: usize| {
            let asked = std::cell::Cell::new(0usize);
            let signed = build_signed_decoding_judged(
                &proof(),
                &id,
                [5u8; 32],
                "abcd",
                "a prompt",
                "an output",
                (2, 2),
                "cpu",
                crate::backend::Isolation::NONE_OF_IT,
                1_000,
                1_001,
                None,
                DecodingClaims::default(),
                || {
                    asked.set(asked.get() + 1);
                    if asked.get() == refuse_at {
                        Err("ended")
                    } else {
                        Ok(())
                    }
                },
            );
            (signed, asked.get())
        };
        let (live, asked) = build(0);
        let live = live.unwrap();
        assert_eq!(asked, 2, "judged before and after the signature");
        assert!(verify_signed_payload(&live.payload, &live.receipt));
        for refuse_at in [1, 2] {
            let (refused, asked) = build(refuse_at);
            assert!(
                matches!(refused, Err(NotSigned::Refused("ended"))),
                "refused at judgment {refuse_at}: {refused:?}"
            );
            assert_eq!(asked, refuse_at);
        }
    }

    /// SECURITY: a failure means anyone forges a receipt offline: the identity
    /// point as its key, (R = identity, s = 0) as its signature, any content.
    #[test]
    fn a_receipt_under_a_small_order_key_is_refused_whatever_it_says() {
        let id = SessionIdentity::generate([11u8; 32], [13u8; 32]);
        let Signed { mut receipt, .. } = build_signed(
            &proof(),
            &id,
            [5u8; 32],
            "abcd",
            "a prompt",
            "an output",
            (2, 2),
            "cpu",
            crate::backend::Isolation::NONE_OF_IT,
            1_000,
            1_001,
        )
        .unwrap();
        receipt.model_digest_hex = "0".repeat(64);
        receipt.session_public_key_hex = format!("01{}", "00".repeat(31));
        receipt.signature_hex = format!("01{}", "00".repeat(63));
        assert!(!verify_signed(&receipt));
        let payload = signable_bytes(&receipt).unwrap();
        assert!(!verify_signed_payload(&payload, &receipt));
    }

    /// 2026-10-28: a receipt signed before the TCB disclosure existed (the
    /// build of that morning, tests/VENDORED.md) still parses, still verifies
    /// over its bytes, and has no `tcb`; one signed with a disclosure
    /// carries it under the signature.
    #[test]
    fn a_receipt_from_before_the_tcb_disclosure_still_verifies() {
        let payload =
            include_bytes!("../tests/receipts/receipt_before_tcb_disclosure.payload.json");
        let json = include_str!("../tests/receipts/receipt_before_tcb_disclosure.receipt.json");
        let old: InferenceReceipt = serde_json::from_str(json).unwrap();
        assert_eq!(old.tcb, None);
        assert!(verify_signed(&old));
        assert!(verify_signed_payload(payload, &old));
        assert!(!String::from_utf8_lossy(payload).contains("\"tcb\""));

        let id = SessionIdentity::generate([11u8; 32], [13u8; 32]);
        let tcb = crate::tcb_disclosure::TcbDisclosure {
            schema: crate::tcb_disclosure::SCHEMA.into(),
            policy: "transparent".into(),
            as_of_unix: 1_000,
            intel: None,
            amd: None,
            line: "Platform TCB 2026-02-11, OutOfDate under Intel's TCB evaluation 22".into(),
        };
        let signed = build_signed_disclosing(
            &proof(),
            &id,
            [5u8; 32],
            "abcd",
            "a prompt",
            "an output",
            (2, 2),
            "cpu",
            crate::backend::Isolation::NONE_OF_IT,
            1_000,
            1_001,
            Some(tcb.clone()),
        )
        .unwrap();
        assert_eq!(signed.receipt.tcb.as_ref(), Some(&tcb));
        assert!(verify_signed_payload(&signed.payload, &signed.receipt));
        // The disclosure is under the signature: another one breaks it.
        let mut swapped = signed.receipt.clone();
        swapped.tcb.as_mut().unwrap().line = "Platform TCB 2026-08-12, UpToDate".into();
        assert!(!verify_signed_payload(&signed.payload, &swapped));
        assert!(!verify_signed(&swapped));
        let mut dropped = signed.receipt;
        dropped.tcb = None;
        assert!(!verify_signed(&dropped));
    }

    use super::*;
    use crate::gate::Gate;
    use x0ne_confidential::model::{
        AttestationEvidence, EvidenceFormat, ExecutionEnvironment, GpuCcMode, TeeTechnology,
        Verdict, VerifierStrength, WorkloadIdentity,
    };

    fn proof() -> Attested {
        let env = ExecutionEnvironment::ConfidentialVmWithGpu {
            cpu: TeeTechnology::IntelTdx,
            gpu_mode: GpuCcMode::On,
        };
        Gate::attest(
            env.clone(),
            &AttestationEvidence {
                format: EvidenceFormat::StructuredClaims,
                payload: vec![],
                collected_at_unix: 1_000,
            },
            Verdict::Verified {
                identity: WorkloadIdentity {
                    name: "x0ne-infer".into(),
                    environment: env,
                    measurements: vec![],
                },
                verifier: "test".into(),
                strength: VerifierStrength::Cryptographic,
            },
            1_000,
        )
        .unwrap()
    }

    /// A receipt: signature verifies, tampering any field breaks it, the
    /// commitments open with the salt and text — and the raw text appears
    /// nowhere in the JSON (zero retention, dictionary-resistant).
    #[test]
    fn a_signed_receipt_verifies_commits_and_carries_no_text() {
        let id = SessionIdentity::generate([7u8; 32], [9u8; 32]);
        let Signed {
            receipt, opening, ..
        } = build_signed(
            &proof(),
            &id,
            [3u8; 32],
            "abcd",
            "secret prompt",
            "secret output",
            (2, 2),
            "cpu",
            crate::backend::Isolation::NONE_OF_IT,
            1_000,
            1_001,
        )
        .unwrap();
        assert!(verify_signed(&receipt));
        let json = serde_json::to_string(&receipt).unwrap();
        assert!(!json.contains("secret"));
        assert!(verify_commitment(
            CommitmentKind::Prompt,
            &receipt.prompt_commitment_hex,
            &opening,
            "secret prompt"
        ));
        assert!(!verify_commitment(
            CommitmentKind::Prompt,
            &receipt.prompt_commitment_hex,
            &opening,
            "guessed prompt"
        ));
        let mut tampered = receipt.clone();
        tampered.model_digest_hex = "beef".into();
        assert!(!verify_signed(&tampered), "tampering breaks the signature");
        // Same prompt, different salt: different commitment — no dictionary.
        let Signed { receipt: r2, .. } = build_signed(
            &proof(),
            &id,
            [4u8; 32],
            "abcd",
            "secret prompt",
            "secret output",
            (2, 2),
            "cpu",
            crate::backend::Isolation::NONE_OF_IT,
            1_000,
            1_001,
        )
        .unwrap();
        assert_ne!(r2.prompt_commitment_hex, receipt.prompt_commitment_hex);
    }

    /// SECURITY: the receipt says which processor did the work, and
    /// the signature covers it. A failure here means the field is decorative
    /// — an operator could serve CPU inference on an attested GPU machine
    /// and hand out a receipt saying `cuda:0`, or a proxy could rewrite the
    /// word in transit, and the client's own verification would still pass.
    #[test]
    fn the_compute_device_is_in_the_receipt_and_under_the_signature() {
        let id = SessionIdentity::generate([21u8; 32], [23u8; 32]);
        let Signed { receipt, .. } = build_signed(
            &proof(),
            &id,
            [7u8; 32],
            "abcd",
            "a prompt",
            "an output",
            (2, 2),
            "cuda:0",
            crate::backend::Isolation::NONE_OF_IT,
            1_000,
            1_001,
        )
        .unwrap();
        assert_eq!(receipt.compute_device, "cuda:0");
        assert!(verify_signed(&receipt));
        // The lie a receipt must not be able to tell.
        let mut lying = receipt.clone();
        lying.compute_device = "cpu".into();
        assert!(
            !verify_signed(&lying),
            "rewriting the device must break the signature"
        );
    }

    /// SECURITY: the negative attestations are under the signature.
    /// Their entire value is that they are durable and attributable — a
    /// claim a client can hold us to three weeks later. A field a proxy can
    /// rewrite in flight is a sentence on a marketing page, not an
    /// attestation.
    #[test]
    fn the_isolation_claims_are_in_the_receipt_and_under_the_signature() {
        let id = SessionIdentity::generate([31u8; 32], [33u8; 32]);
        let Signed { receipt, .. } = build_signed(
            &proof(),
            &id,
            [7u8; 32],
            "abcd",
            "a prompt",
            "an output",
            (2, 2),
            "cpu",
            crate::backend::Isolation::NONE_OF_IT,
            1_000,
            1_001,
        )
        .unwrap();
        assert!(!receipt.isolation.kv_cache_shared_between_requests);
        assert!(!receipt.isolation.prefix_cache_shared_between_sessions);
        assert!(!receipt.isolation.requests_batched_across_clients);
        assert!(!receipt.isolation.prompt_text_logged);
        assert!(verify_signed(&receipt));
        let mut lying = receipt.clone();
        lying.isolation.prefix_cache_shared_between_sessions = true;
        assert!(
            !verify_signed(&lying),
            "rewriting an isolation claim must break the signature"
        );
    }

    /// SECURITY: an engine that batches the requests of one client says so
    /// under the signature ("batched within your session"), and one that
    /// serves one request at a time signs the bytes it signed before the
    /// field existed: the field is absent there, not false. A failure is a
    /// batch a receipt hides, a flag a proxy can flip, or every older
    /// receipt's signed bytes changed.
    #[test]
    fn a_batch_of_one_client_is_signed_and_one_at_a_time_keeps_its_bytes() {
        let id = SessionIdentity::generate([31u8; 32], [33u8; 32]);
        let sign = |isolation| {
            build_signed(
                &proof(),
                &id,
                [7u8; 32],
                "abcd",
                "a prompt",
                "an output",
                (2, 2),
                "cuda:0",
                isolation,
                1_000,
                1_001,
            )
            .unwrap()
        };
        let one = sign(crate::backend::Isolation::NONE_OF_IT);
        let text = String::from_utf8(one.payload.clone()).unwrap();
        assert!(!text.contains("requests_batched_within_client"), "{text}");
        let batched = sign(crate::backend::Isolation::WITHIN_ONE_CLIENT);
        let signed: serde_json::Value = serde_json::from_slice(&batched.payload).unwrap();
        assert_eq!(
            signed["isolation"]["requests_batched_within_client"],
            serde_json::json!(true)
        );
        assert_eq!(
            signed["isolation"]["requests_batched_across_clients"],
            serde_json::json!(false)
        );
        assert!(verify_signed(&batched.receipt));
        let mut hidden = batched.receipt.clone();
        hidden.isolation.requests_batched_within_client = false;
        assert!(
            !verify_signed(&hidden),
            "hiding the batch must break the signature"
        );
    }

    /// SECURITY: a failure means the two commitments are interchangeable
    /// again — an opening that proves "this was the OUTPUT" also proves "this
    /// was the PROMPT", and a receipt with its two fields swapped still opens.
    #[test]
    fn an_opening_for_the_output_does_not_open_the_prompt() {
        let id = SessionIdentity::generate([41u8; 32], [43u8; 32]);
        let Signed {
            receipt, opening, ..
        } = build_signed(
            &proof(),
            &id,
            [6u8; 32],
            "abcd",
            "the same words",
            "the same words",
            (3, 3),
            "cpu",
            crate::backend::Isolation::NONE_OF_IT,
            1_000,
            1_001,
        )
        .unwrap();
        assert_ne!(
            receipt.prompt_commitment_hex, receipt.output_commitment_hex,
            "same salt, same text, different field: the label is what differs"
        );
        assert!(verify_commitment(
            CommitmentKind::Output,
            &receipt.output_commitment_hex,
            &opening,
            "the same words"
        ));
        assert!(!verify_commitment(
            CommitmentKind::Prompt,
            &receipt.output_commitment_hex,
            &opening,
            "the same words"
        ));
    }

    /// PROTOCOL: the browser console recomputes the commitment and the signed
    /// message by itself, in JavaScript. If the bytes drift apart, every
    /// honest answer shows a red badge — or, worse, someone "fixes" the page
    /// by loosening the check. The page must spell exactly what this crate
    /// signs.
    #[test]
    fn the_browser_console_spells_the_same_domain_and_label() {
        let page = include_str!("console.html");
        for bytes in [
            crate::binding::RECEIPT_DOMAIN,
            CommitmentKind::Output.label(),
        ] {
            let text = std::str::from_utf8(&bytes[..bytes.len() - 1]).unwrap();
            assert_eq!(bytes[bytes.len() - 1], 0, "NUL-terminated");
            assert!(
                page.contains(&format!("\"{text}\\0\"")),
                "console.html must contain the literal \"{text}\\0\""
            );
        }
    }

    /// The page verifies the signature under the key the RECEIPT names;
    /// it may only call that key hardware-attested if it compares it to
    /// `/attestation`'s.
    #[test]
    fn the_console_does_not_call_an_unchecked_key_attested() {
        let page = include_str!("console.html");
        if page.contains("the hardware attested") {
            assert!(
                page.contains("attestation.session_public_key_hex"),
                "console.html calls the receipt key attested and never compares it"
            );
        }
    }

    /// SECURITY: the claim `prompt_text_logged: false` is checked
    /// against the crate, not trusted. Every receipt this engine signs
    /// asserts that no fragment of prompt or completion reaches a log; the
    /// cheapest way for that to become false is someone adding a `println!`
    /// while debugging and leaving it. A failure here means the receipt is
    /// making a statement the source no longer supports — fix the source, or
    /// stop making the claim.
    #[test]
    fn no_module_of_this_crate_logs_prompt_or_completion_text() {
        // Every source file of the crate, read at test time so a new module
        // cannot escape by not being listed.
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut offenders: Vec<String> = Vec::new();
        let mut stack = vec![dir];
        while let Some(d) = stack.pop() {
            for entry in std::fs::read_dir(&d).expect("src is readable") {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    // `src/bin` holds the CLIENTS: they run on the user's own
                    // machine and print the answer to the person who asked for
                    // it. The claim is about what the ENCLAVE does with the
                    // text, and the enclave is the library.
                    if path.file_name().and_then(|n| n.to_str()) != Some("bin") {
                        stack.push(path);
                    }
                    continue;
                }
                if path.extension().and_then(|e| e.to_str()) != Some("rs") {
                    continue;
                }
                let text = std::fs::read_to_string(&path).expect("source is UTF-8");
                for (n, line) in text.lines().enumerate() {
                    let l = line.trim_start();
                    // Comments and doc-comments talk ABOUT prompts; code logs
                    // them. Only the latter is the defect.
                    if l.starts_with("//") {
                        continue;
                    }
                    let logs = [
                        "println!",
                        "eprintln!",
                        "info!",
                        "warn!",
                        "debug!",
                        "trace!",
                        "error!",
                        "dbg!",
                    ]
                    .iter()
                    .any(|m| l.contains(m));
                    if logs
                        && (l.contains("prompt") || l.contains("completion") || l.contains("text"))
                    {
                        offenders.push(format!("{}:{}: {}", path.display(), n + 1, line.trim()));
                    }
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "the receipt claims prompt_text_logged: false, but:\n{}",
            offenders.join("\n")
        );
    }

    /// T22.
    /// The streaming path holds the answer's text in every frame it builds:
    /// no log macro there at all, whatever the line names. A failure is one
    /// `dbg!(frame)` away from the text in the journal.
    #[test]
    fn streaming_code_has_no_log_macro() {
        const MACROS: [&str; 12] = [
            "println!",
            "eprintln!",
            "print!",
            "eprint!",
            "info!",
            "warn!",
            "debug!",
            "trace!",
            "error!",
            "dbg!",
            "log::",
            "tracing::",
        ];
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let candle = std::fs::read_to_string(src.join("candle_backend.rs")).expect("readable");
        let streaming = candle
            .split("fn generate_streaming(")
            .nth(1)
            .expect("generate_streaming exists")
            .split("\n    fn ")
            .next()
            .unwrap_or_default()
            .to_string();
        let mut checked = vec![("generate_streaming".to_string(), streaming)];
        // The TD's frames, the relay's reader of them and the relay's stream.
        for file in ["stream.rs", "sse.rs", "local_api.rs"] {
            match std::fs::read_to_string(src.join(file)) {
                Ok(text) => checked.push((file.to_string(), text)),
                Err(e) => panic!("{file}: {e}"),
            }
        }
        let mut offenders = Vec::new();
        for (name, text) in &checked {
            for (n, line) in text.lines().enumerate() {
                let l = line.trim_start();
                if !l.starts_with("//") && MACROS.iter().any(|m| l.contains(m)) {
                    offenders.push(format!("{name}:{}: {l}", n + 1));
                }
            }
        }
        assert!(offenders.is_empty(), "{}", offenders.join("\n"));
    }

    /// T8.
    /// SECURITY: the claim `kv_cache_shared_between_requests: false`
    /// rests on the candle loop clearing its cache on EVERY exit path. It did
    /// not until 2026-08-22 — the clear sat after the loop, and each `?`
    /// inside jumped over it, so a failed generation left one caller's keys
    /// and values in place for the next. A failure here means the clear has
    /// drifted back behind a fallible expression and the receipt is again
    /// asserting something the error path contradicts.
    #[test]
    fn the_kv_cache_is_cleared_on_every_exit_path_of_generate() {
        let src = include_str!("candle_backend.rs");
        let body_of = |name: &str| {
            src.split(&format!("fn {name}("))
                .nth(1)
                .unwrap_or_else(|| panic!("{name} exists"))
                .split("\n    fn ")
                .next()
                .unwrap_or_else(|| panic!("{name} has an end"))
        };
        // The loop is in generate_turn; the other three only delegate to it.
        for delegate in ["generate", "generate_with", "generate_streaming"] {
            assert!(
                !body_of(delegate).contains("forward("),
                "a second generation loop in {delegate} would bypass the clear below"
            );
        }
        let body = body_of("generate_turn");
        // Kept for a conversation's next turn, or zeroed (`Slot::settle`).
        let clear = body.find("model.settle(").expect("the cache is settled");
        // Nothing fallible may sit between the clear and the end of the
        // function, and nothing fallible may be able to return before it —
        // which is what the closure buys: its `?` returns into `run`, a
        // value, not out of `generate`. Since 2026-10-31 the call is under
        // `catch_unwind`: a panic inside the loop evicts the cache before it
        // goes on, so the panic path keeps nothing either.
        let call = body[..clear]
            .find("catch_unwind(std::panic::AssertUnwindSafe(run))")
            .expect(
                "the clear must follow a call that CAPTURES the failure instead \
                 of propagating it; if the closure is gone, every `?` skips the \
                 clear, and if catch_unwind is gone, a panic skips it",
            );
        let guarded = &body[call..clear];
        let evict = guarded
            .find("model.evict()")
            .expect("a panic inside the loop evicts the cache before it goes on");
        let resume = guarded
            .find("resume_unwind(")
            .expect("the panic goes on, after the eviction");
        assert!(
            evict < resume,
            "the eviction must come BEFORE the panic resumes, or it never runs"
        );
        assert!(
            body[clear..].contains("let generated = generated?;"),
            "the captured failure must be re-raised AFTER the clear, not before"
        );
    }

    /// SECURITY: a receipt is untrusted input. A key, signature or salt that
    /// is not hex, multibyte UTF-8 at the length check's exact byte count
    /// included, is refused. Before 2026-10-23 the decoder sliced the str by
    /// two bytes and panicked on "€" (end byte index 2 is not a char boundary).
    #[test]
    fn non_ascii_hex_in_a_receipt_is_refused_and_never_panics() {
        let id = SessionIdentity::generate([3u8; 32], [4u8; 32]);
        let Signed {
            receipt, payload, ..
        } = build_signed(
            &proof(),
            &id,
            [6u8; 32],
            "abcd",
            "a prompt",
            "an output",
            (1, 1),
            "cpu",
            crate::backend::Isolation::NONE_OF_IT,
            1_000,
            1_001,
        )
        .unwrap();
        assert!(verify_signed(&receipt));
        let euro64 = format!("€{}", "0".repeat(61)); // 64 bytes, 62 chars
        let euro128 = format!("€{}", "0".repeat(125)); // 128 bytes
        for (key, sig) in [
            (euro64.as_str(), receipt.signature_hex.as_str()),
            (receipt.session_public_key_hex.as_str(), euro128.as_str()),
            ("0".repeat(63).as_str(), receipt.signature_hex.as_str()), // odd length
            ("zz".repeat(32).as_str(), receipt.signature_hex.as_str()), // not hex
        ] {
            let mut bad = receipt.clone();
            bad.session_public_key_hex = key.to_string();
            bad.signature_hex = sig.to_string();
            assert!(!verify_signed(&bad), "{key} / {sig}");
            assert!(!verify_signed_payload(&payload, &bad), "{key} / {sig}");
        }
        let opening = CommitmentOpening { salt_hex: euro64 };
        assert!(!verify_commitment(
            CommitmentKind::Output,
            &receipt.output_commitment_hex,
            &opening,
            "an output"
        ));
    }
}
