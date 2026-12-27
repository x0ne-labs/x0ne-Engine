//! The full check of a node's key, `x0ne_sdk::attest::verify_key`, against a
//! signed image reference: what the gateway runs at admission when a node
//! names its release, and what the client runs before it seals anything.
//!
//! A real node is held to Intel's root, Google's root, x0ne's release key and
//! its transparency log. A development node is held to the TEST anchors of
//! x0ne-sdk, which only a build with the `dev-node` feature carries: that
//! proves the plumbing, never confidentiality.

use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use x0ne_sdk::attest::{self, LogMemory, Policy, VerifiedKey};

/// A reference as published: its JSON, its detached signature, its log proof.
#[derive(Clone)]
pub struct Signed {
    pub json: Vec<u8>,
    pub signature: Vec<u8>,
    pub tlog_proof: String,
    pub machine_type: String,
    pub consistency: Option<String>,
}

/// The simulated platform's roots, in place of Intel's and Google's.
#[derive(Clone)]
pub struct DevAnchors {
    pub root_der: Vec<u8>,
    pub gce_root_der: Vec<u8>,
}

/// True in a build that carries the TEST anchors.
pub const DEV_BUILD: bool = cfg!(feature = "dev-node");

/// A release's file, or a development root: a regular file only, so that a FIFO at its path holds
/// neither an admission nor a start (review of 2026-11-22). A pipe (`<(...)`) is refused too.
fn read(path: &Path) -> Result<Vec<u8>, String> {
    crate::wire::read_regular(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// [`read`], as text.
fn read_text(path: &Path) -> Result<String, String> {
    crate::wire::read_regular_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

impl Signed {
    pub fn load(
        reference: &Path,
        signature: &Path,
        tlog_proof: &Path,
        machine_type: &str,
        consistency: Option<&Path>,
    ) -> Result<Self, String> {
        Ok(Signed {
            json: read(reference)?,
            signature: read(signature)?,
            tlog_proof: read_text(tlog_proof)?,
            machine_type: machine_type.to_string(),
            consistency: consistency.map(read_text).transpose()?,
        })
    }
}

/// The most of a consistency body read: Engine's tool refuses a log whose proof would pass 63
/// hashes, and its body then stays under 68 397 bytes (2026-12-09).
pub const CONSISTENCY_MAX_BYTES: u64 = 69_632;

/// The size of the checkpoint `memory` keeps and of the one `tlog_proof` is against, when the
/// proof's is the larger: the log grew past the memory. None without a memory, when the log did
/// not grow, or when a size does not read. Both are read unverified, to choose a consistency body
/// and nothing else: x0ne-sdk verifies the memory, the proof and what leads from one to the other.
pub fn grown(memory: &LogMemory, tlog_proof: &str) -> Option<(u64, u64)> {
    let (kept, _) = memory.checkpoint()?;
    let (_, note) = tlog_proof.split_once("\n\n")?;
    let (size, _) = LogMemory::from_note(note).checkpoint()?;
    (size > kept).then_some((kept, size))
}

/// Whether two log proofs are against the same checkpoint: the same size and the same root, as
/// their notes say them. Read unverified, to choose between two proofs of one reference and for
/// nothing else: x0ne-sdk verifies the one chosen. False when either does not read as a proof.
pub fn same_checkpoint(a: &str, b: &str) -> bool {
    let of = |proof: &str| {
        let (_, note) = proof.split_once("\n\n")?;
        LogMemory::from_note(note).checkpoint()
    };
    matches!((of(a), of(b)), (Some(a), Some(b)) if a == b)
}

/// The tlog-witness `add-checkpoint` body `memory` needs to take `tlog_proof`: `dir/<k>`, `k` the
/// size of the kept checkpoint, when the proof's checkpoint is larger ([`grown`]); none without a
/// memory or when it is not. A body absent, not a regular file, over [`CONSISTENCY_MAX_BYTES`] or
/// not UTF-8 refuses. The body is what its origin wrote, trusted for nothing: x0ne-sdk verifies it.
pub fn consistency_from(
    dir: &Path,
    memory: &LogMemory,
    tlog_proof: &str,
) -> Result<Option<String>, String> {
    let Some((kept, size)) = grown(memory, tlog_proof) else {
        return Ok(None);
    };
    let file = dir.join(kept.to_string());
    let body = bounded_body(&file).map_err(|e| {
        let file = file.display();
        format!("log consistency {file}: {e} (the log grew from {kept} to {size})")
    })?;
    Ok(Some(body))
}

/// The one body of a `consistency_file`, the setting of before `consistency_dir`: read whole at
/// each judgment, as it was at each admission, and within [`CONSISTENCY_MAX_BYTES`] as any body
/// is. Refused as a release's other files are, `<file>: <why>`. x0ne-sdk verifies it.
pub fn consistency_file(file: &Path) -> Result<String, String> {
    bounded_body(file).map_err(|e| format!("{}: {e}", file.display()))
}

/// One consistency body, read whole from the regular file at `file`, with no wait on a FIFO,
/// within [`CONSISTENCY_MAX_BYTES`] and as UTF-8; else why it is not read.
fn bounded_body(file: &Path) -> Result<String, String> {
    let mut body = String::new();
    let f = crate::wire::open_regular(file).map_err(|e| e.to_string())?;
    std::io::Read::read_to_string(
        &mut std::io::Read::take(f, CONSISTENCY_MAX_BYTES + 1),
        &mut body,
    )
    .map_err(|e| e.to_string())?;
    if body.len() as u64 > CONSISTENCY_MAX_BYTES {
        return Err(format!("over {CONSISTENCY_MAX_BYTES} bytes"));
    }
    Ok(body)
}

impl DevAnchors {
    pub fn load(root: &Path, gce_root: &Path) -> Result<Self, String> {
        Ok(DevAnchors {
            root_der: read(root)?,
            gce_root_der: read(gce_root)?,
        })
    }
}

/// How x0ne-sdk's verifier, which reads no log, ends the one refusal a fresher copy of the proof
/// lifts: the proof shows the reference under the pinned log's signature, and its checkpoint has
/// no fresh quorum of cosignatures (x0ne-infer `transparency::check_offline`, Engine as of 2026-11-19).
const LACKS_FRESH_QUORUM: &str = "this verifier reads no log to refresh it";

/// A reference [`policy_under`] did not admit.
#[derive(Debug)]
pub struct NotAdmitted {
    /// The whole reason, as [`policy`] gives it.
    pub detail: String,
    /// True when the proof's checkpoint alone was refused, for the age or the number of its
    /// cosignatures (`LACKS_FRESH_QUORUM`): where x0ne Engine's online check reads the log.
    pub lacks_fresh_quorum: bool,
    /// True when the memory alone refused it, for want of a consistency proof from the size it
    /// keeps to the proof's checkpoint: none was given, or the one given does not lead there.
    pub lacks_consistency: bool,
    /// True when the memory alone refused it, for a proof that shows the log at a smaller size
    /// than the one it keeps: a log gone back, or a proof made before that checkpoint.
    pub behind_the_memory: bool,
}

impl NotAdmitted {
    /// Refused by this build or these anchors, before the verifier read anything.
    fn by_the_build(detail: &str) -> Self {
        NotAdmitted {
            detail: detail.into(),
            lacks_fresh_quorum: false,
            lacks_consistency: false,
            behind_the_memory: false,
        }
    }

    /// Refused by the verifier, under the release keys or `keys`.
    fn by_the_verifier(keys: &str, r: attest::Refusal) -> Self {
        NotAdmitted {
            detail: format!("{keys}: {r} (code {})", r.code),
            lacks_fresh_quorum: r.reason.ends_with(LACKS_FRESH_QUORUM),
            lacks_consistency: r.step == "log-consistency",
            behind_the_memory: r.step == "log-rollback",
        }
    }
}

/// The reference alone, as [`policy`] admits it, for a check made before a node exists: its
/// signature, its log proof, and `memory` held to the proof's checkpoint, with
/// `signed.consistency` when the log grew past it. `dev`: under the TEST keys, as a development
/// node's release is. One function with the admission: whatever [`policy`] refuses of a
/// reference, this refuses, in the same words. On success `memory` holds the checkpoint an
/// admission would keep; the caller that only asks keeps nothing.
pub fn reference_admits(
    signed: &Signed,
    dev: bool,
    memory: &mut LogMemory,
    now: u64,
) -> Result<(), String> {
    // A development policy's roots are what a key is held to: no key here, none is read.
    let roots = dev.then(|| DevAnchors {
        root_der: Vec::new(),
        gce_root_der: Vec::new(),
    });
    policy(signed, roots.as_ref(), memory, now).map(drop)
}

/// The policy a key is verified under. `memory` is the caller's memory of the
/// transparency log; it holds the checkpoint to keep on success.
pub fn policy(
    signed: &Signed,
    dev: Option<&DevAnchors>,
    memory: &mut LogMemory,
    now: u64,
) -> Result<Policy, String> {
    policy_under(signed, &signed.tlog_proof, dev, memory, now).map_err(|r| r.detail)
}

/// [`policy`] with `tlog_proof` in place of the log proof `signed` came with: the reference, its
/// signature and every check are the same. For a proof read elsewhere than beside the reference.
pub fn policy_under(
    signed: &Signed,
    tlog_proof: &str,
    dev: Option<&DevAnchors>,
    memory: &mut LogMemory,
    now: u64,
) -> Result<Policy, NotAdmitted> {
    let reference = attest::SignedReference {
        json: &signed.json,
        signature: &signed.signature,
        tlog_proof,
    };
    // Handed on only where the log grew past `memory`: the verifier refuses a body from any other
    // size than the kept one, so one left in the pins refused every judgment after its own start.
    let consistency = grown(memory, tlog_proof).and(signed.consistency.as_deref());
    match dev {
        None if DEV_BUILD => Err(NotAdmitted::by_the_build(
            "release: this build carries the TEST release key (feature dev-node): \
             it verifies development nodes only",
        )),
        None => {
            let admitted = attest::admit_reference(&reference, memory, consistency, now)
                .map_err(|r| NotAdmitted::by_the_verifier("release", r))?;
            Ok(Policy::production(admitted, &signed.machine_type))
        }
        Some(dev) => dev_policy(
            &reference,
            dev,
            memory,
            consistency,
            &signed.machine_type,
            now,
        ),
    }
}

#[cfg(feature = "dev-node")]
fn dev_policy(
    reference: &attest::SignedReference<'_>,
    dev: &DevAnchors,
    memory: &mut LogMemory,
    consistency: Option<&str>,
    machine_type: &str,
    now: u64,
) -> Result<Policy, NotAdmitted> {
    let admitted = attest::admit_reference_under_test_keys(reference, memory, consistency, now)
        .map_err(|r| NotAdmitted::by_the_verifier("release (TEST keys)", r))?;
    Ok(Policy {
        anchor: x0ne_sdk::TrustAnchor::RootDer(dev.root_der.clone()),
        gce_root_der: dev.gce_root_der.clone(),
        // A simulated TD serves on the CPU.
        attest: attest::Attest::Cpu,
        ..Policy::production(admitted, machine_type)
    })
}

#[cfg(not(feature = "dev-node"))]
fn dev_policy(
    _: &attest::SignedReference<'_>,
    _: &DevAnchors,
    _: &mut LogMemory,
    _: Option<&str>,
    _: &str,
    _: u64,
) -> Result<Policy, NotAdmitted> {
    Err(NotAdmitted::by_the_build(
        "release: development anchors need a build with the dev-node feature",
    ))
}

/// A reference's signature and log proof under the TEST key and the TEST log,
/// as a development node publishes its own.
#[cfg(feature = "dev-node")]
pub fn sign_under_test_keys(json: &[u8], now: u64) -> (Vec<u8>, String) {
    attest::sign_reference_under_test_keys(json, now)
}

/// A key [`verify`] refused: the step of `verify_key` that refused it (`document` when the
/// key document or its collateral does not parse, `session` for a config whose `batch` is not
/// its callers' own, [`batch_by_secret_alone`]), and the whole reason, code included.
#[derive(Debug)]
pub struct Refused {
    pub step: &'static str,
    pub detail: String,
}

impl From<Refused> for String {
    fn from(r: Refused) -> String {
        r.detail
    }
}

/// SECURITY: `Ok` when a TD's session config sets no `batch`, or one of the scope
/// `sealed_caller`, whose steps hold the requests of one secret sealed inside them. Any other
/// value is refused, whatever it is: the blind batch, whose one client is here the gateway that
/// carries everyone's questions, a scope to come, `null`. On the config's bytes as a key document
/// carries them, which its quote must bind, read as the TD reads them (serde_json): the field at
/// the top of the object, its name escaped or not. The batch's shape, and a field named twice,
/// are `verify_key`'s to refuse. A config that is no JSON object is refused too: an array, which
/// serde reads into the TD's fields by position, carries no name to judge.
pub fn batch_by_secret_alone(session_config: &[u8]) -> Result<(), String> {
    batch_accepted(session_config, false)
}

/// SECURITY: [`batch_by_secret_alone`], and, for a policy that accepts it (`across`,
/// `--accept-across-callers`), a `batch` of the scope `across_callers`: different callers'
/// requests in one step. Off, that scope is refused by the option's name.
fn batch_accepted(session_config: &[u8], across: bool) -> Result<(), String> {
    let config: serde_json::Map<String, Value> =
        serde_json::from_slice(session_config).map_err(|e| {
            format!("the TD's session config is not a JSON object: no `batch` is ruled out: {e}")
        })?;
    let Some(batch) = config.get("batch") else {
        return Ok(());
    };
    match batch.get("scope").and_then(Value::as_str) {
        Some("sealed_caller") => return Ok(()),
        Some("across_callers") if across => return Ok(()),
        Some("across_callers") => {
            return Err(
                "the TD's session config sets `batch` under the scope `across_callers`: its steps \
                 are not held to one caller's requests; x0ne-proxy takes it with \
                 --accept-across-callers only"
                    .into(),
            )
        }
        _ => {}
    }
    Err(
        "the TD's session config sets `batch` under another scope than `sealed_caller`: its steps \
         are not held to one caller's requests"
            .into(),
    )
}

/// A key document and its collateral, as the relay serves them
/// (`/v2/e2e/key?nonce=`, `/v2/e2e/collateral`), verified for `nonce`.
pub fn verify(
    doc: &Value,
    collateral: &Value,
    policy: &Policy,
    nonce: &[u8; 32],
    now: u64,
) -> Result<VerifiedKey, Refused> {
    let unparsed = |detail: String| Refused {
        step: "document",
        detail,
    };
    let doc: attest::KeyDocument =
        serde_json::from_value(doc.clone()).map_err(|e| unparsed(format!("key document: {e}")))?;
    let collateral: attest::Collateral = serde_json::from_value(collateral.clone())
        .map_err(|e| unparsed(format!("collateral: {e}")))?;
    // Before `verify_key`, which takes `null` for no batch and judges a scope only once all the
    // evidence holds: here the field is named whatever its value, and a refusal needs no proof.
    // The lenient decoder reads all that the SDK's strict one does, the same bytes.
    let config =
        crate::deadlines::base64_decode(&doc.session_config_b64, false).ok_or_else(|| Refused {
            step: "key",
            detail: "session_config_b64: not base64".into(),
        })?;
    batch_accepted(&config, policy.across_callers).map_err(|e| Refused {
        step: "session",
        detail: format!("session: {e}"),
    })?;
    attest::verify_key(&doc, &collateral, policy, nonce, now).map_err(|r| Refused {
        step: r.step,
        detail: format!("verify_key: {r} (code {})", r.code),
    })
}

/// The earliest `exp` of NVIDIA's verdict on the GPUs in a key document [`verify`] accepted:
/// of the overall token and of each GPU's, all of which `verify_key` held to `now <= exp`
/// (x0ne-infer `nras::verified_claims`). Read where `verify_key` read it: the document's
/// `nras_answer`, or the collateral's for a TD that carries none. `None` for a document
/// without GPU evidence, which has no verdict. The signatures are `verify_key`'s to check:
/// this reads a document only after it passed, and what does not read is an error, never an
/// absent expiry.
pub fn nras_expiry(doc: &Value, collateral: &Value) -> Result<Option<u64>, String> {
    match nras_expiry_parts(doc, collateral) {
        (_, unread) if !unread.is_empty() => Err(unread
            .iter()
            .map(|(part, why)| format!("{part}: {why}"))
            .collect::<Vec<_>>()
            .join("; ")),
        (earliest, _) => Ok(earliest),
    }
}

/// [`nras_expiry`], token by token: the earliest `exp` of the tokens that read, and the name of
/// each part that did not (`the GPU verdict's expiry: token 2`), never what it holds. A token
/// that does not read takes nothing from the `exp` of those that did: the caller keeps that
/// bound and knows the verdict is not wholly read. `(None, [])` for a document without GPU
/// evidence.
pub fn nras_expiry_read(doc: &Value, collateral: &Value) -> (Option<u64>, Vec<String>) {
    let (earliest, unread) = nras_expiry_parts(doc, collateral);
    (earliest, unread.into_iter().map(|(part, _)| part).collect())
}

/// [`nras_expiry_read`], and why each part did not read.
fn nras_expiry_parts(doc: &Value, collateral: &Value) -> (Option<u64>, Vec<(String, String)>) {
    const PART: &str = "the GPU verdict's expiry";
    let tokens = match nras_tokens(doc, collateral) {
        Ok(Some(tokens)) => tokens,
        Ok(None) => return (None, Vec::new()),
        Err(e) => return (None, vec![(PART.to_string(), e)]),
    };
    let (mut earliest, mut unread) = (None::<u64>, Vec::new());
    for (i, token) in tokens.iter().enumerate() {
        match jwt_exp(token) {
            Ok(exp) => earliest = Some(earliest.map_or(exp, |e| e.min(exp))),
            Err(e) => unread.push((format!("{PART}: token {}", i + 1), e)),
        }
    }
    (earliest, unread)
}

/// NVIDIA's tokens on the GPUs of a key document [`verify`] accepted, the overall one first,
/// read where `verify_key` read them (see [`nras_expiry`]). `None` without GPU evidence.
pub(crate) fn nras_tokens(doc: &Value, collateral: &Value) -> Result<Option<Vec<String>>, String> {
    if doc.get("gpu_evidence_list").is_none_or(Value::is_null) {
        return Ok(None);
    }
    let answer = match doc.get("nras_answer").filter(|a| !a.is_null()) {
        Some(a) => a,
        None => &collateral["nras_answer"],
    };
    let answer = answer
        .as_str()
        .filter(|a| !a.is_empty())
        .ok_or("no NRAS answer beside the GPU evidence")?;
    let answer: Value = serde_json::from_str(answer).map_err(|e| format!("nras_answer: {e}"))?;
    // `[["JWT", <overall>], {"GPU-0": <token>, ..}]`, as `verify_key` splits it.
    let (overall, per_gpu) = match answer.as_array().map(Vec::as_slice) {
        Some([first, Value::Object(per_gpu)]) if !per_gpu.is_empty() => {
            match first.as_array().map(Vec::as_slice) {
                Some([kind, Value::String(token)]) if kind == "JWT" => (token, per_gpu),
                _ => return Err("nras_answer: no overall token".into()),
            }
        }
        _ => return Err("nras_answer: not an overall token and its GPUs' tokens".into()),
    };
    let mut tokens = vec![overall.clone()];
    for (gpu, token) in per_gpu {
        let token = token
            .as_str()
            .ok_or_else(|| format!("nras_answer: {gpu}: not a token"))?;
        tokens.push(token.to_string());
    }
    Ok(Some(tokens))
}

/// The `exp` claim of a JWT, unverified: its second part, base64url, a JSON object.
fn jwt_exp(token: &str) -> Result<u64, String> {
    let mut parts = token.split('.');
    let claims = match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(_), Some(claims), Some(_), None) => claims,
        _ => return Err("an NRAS token is not a JWT".into()),
    };
    let claims: Value = serde_json::from_slice(&unb64url(claims)?)
        .map_err(|e| format!("an NRAS token's claims: {e}"))?;
    claims["exp"]
        .as_u64()
        .ok_or_else(|| "an NRAS token has no exp".to_string())
}

/// Base64url without padding (RFC 7515, section 2), as a JWT's parts are written.
fn unb64url(text: &str) -> Result<Vec<u8>, String> {
    let refusal = || "an NRAS token's claims are not base64url".to_string();
    if text.len() % 4 == 1 {
        return Err(refusal());
    }
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut bits, mut held) = (0u32, 0u32);
    for b in text.bytes() {
        let six = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            _ => return Err(refusal()),
        };
        bits = (bits << 6) | u32::from(six);
        held += 6;
        if held >= 8 {
            held -= 8;
            out.push((bits >> held) as u8);
            bits &= (1 << held) - 1;
        }
    }
    Ok(out)
}

/// What a reference was admitted under: a release, or a rehearsal's test keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Release,
    Rehearsal,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Release => "release",
            Kind::Rehearsal => "rehearsal",
        }
    }
}

/// The words that mark a log no release is shown in (`rehearsal-markers.txt`, which a
/// release build reads too).
const MARKERS: &str = include_str!("../rehearsal-markers.txt");

/// `text` holds a word of `MARKERS` (`rehearsal-markers.txt`), without regard to case.
pub fn marked(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    MARKERS
        .lines()
        .map(str::trim)
        .filter(|m| !m.is_empty() && !m.starts_with('#'))
        .any(|m| text.contains(&m.to_ascii_lowercase()))
}

/// The kind an admitted reference's provenance says (`AdmittedReference::provenance`): a release
/// only when a key other than the TEST key signed it and its log's origin is named and holds no
/// marker; a rehearsal otherwise, a field missing or of another type included.
pub fn kind(provenance: &Value) -> Kind {
    let origin = provenance.pointer("/log/origin").and_then(Value::as_str);
    let test_key = provenance
        .pointer("/signed_by/test_key")
        .and_then(Value::as_bool);
    match (origin, test_key) {
        (Some(o), Some(false)) if !o.is_empty() && !marked(o) => Kind::Release,
        _ => Kind::Rehearsal,
    }
}

/// The log memory kept in `file` between runs: empty when nothing is at `file`, refused on any
/// other failure (rights, I/O, a directory, a FIFO, not UTF-8, empty, a link that leads nowhere),
/// which it read as empty, letting the log go back before its checkpoint (review of 2026-11-21).
pub fn load_memory(file: &Path) -> Result<LogMemory, String> {
    #[cfg(test)]
    crate::wire::hold::here(file, crate::wire::hold::READING);
    let note = kept_text(file).map_err(|e| format!("log memory {}: {e}", file.display()))?;
    Ok(note.map_or_else(LogMemory::new, LogMemory::from_note))
}

/// The text kept in `file` between runs, `None` when nothing is at `file`: any other failure is
/// an error ([`load_memory`]).
pub(crate) fn kept_text(file: &Path) -> Result<Option<String>, String> {
    match crate::wire::read_regular_to_string(file) {
        Ok(text) if !text.trim().is_empty() => Ok(Some(text)),
        Ok(_) => Err("empty".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            match std::fs::symlink_metadata(file) {
                Err(m) if m.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Ok(_) => Err("a link that leads nowhere".into()),
                Err(m) => Err(m.to_string()),
            }
        }
        Err(e) => Err(e.to_string()),
    }
}

/// The log memory in `file` read ([`load_memory`]), given to `f`, and kept when `f` passes, one
/// caller at a time per file in this process: side by side, two admissions read before the other's
/// keep, and the later keep could take the memory back (review of 2026-11-22).
pub fn with_memory<T>(
    file: &Path,
    f: impl FnOnce(&mut LogMemory) -> Result<T, String>,
) -> Result<T, String> {
    let turn = memory_turn(file);
    let _turn = turn.lock().unwrap_or_else(|e| e.into_inner());
    let mut memory = load_memory(file)?;
    let out = f(&mut memory)?;
    // As `keep_memory`, but a refused keep's temporary file removed apart: in place, a mount that
    // hung there held a gateway's start before its on-demand's recovery (review of 2026-11-23).
    if let Some(note) = memory.note() {
        crate::wire::write_private_apart(file, note.as_bytes())?.durable()?;
    }
    Ok(out)
}

/// The turn of `file`'s readers and keepers in this process ([`with_memory`]). One entry per file,
/// kept for the process's life: one per node or model.
fn memory_turn(file: &Path) -> Arc<Mutex<()>> {
    static TURNS: Mutex<BTreeMap<PathBuf, Arc<Mutex<()>>>> = Mutex::new(BTreeMap::new());
    let mut all = TURNS.lock().unwrap_or_else(|e| e.into_inner());
    all.entry(file.to_path_buf()).or_default().clone()
}

/// Keeps `memory` in `file` (0600).
pub fn keep_memory(file: &Path, memory: &LogMemory) -> Result<(), String> {
    match memory.note() {
        // Not known to hold is a failure here: the caller says the memory was not kept.
        Some(note) => crate::wire::write_private(file, note.as_bytes())?.durable(),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A node of the scope `across_callers` is refused, by the option's name, unless the policy
    /// accepts it; accepting it opens no other scope.
    #[test]
    fn a_node_across_callers_is_taken_with_the_option_only() {
        use serde_json::json;
        let of = |batch: Value| json!({ "model": "m", "batch": batch }).to_string();
        let shape = |scope: &str| json!({ "scope": scope, "lanes": 32 });
        let across = of(shape("across_callers"));
        let e = batch_accepted(across.as_bytes(), false).expect_err("refused by default");
        assert!(e.contains("--accept-across-callers"), "{e}");
        assert_eq!(batch_by_secret_alone(across.as_bytes()), Err(e));
        assert_eq!(batch_accepted(across.as_bytes(), true), Ok(()));
        for other in [
            shape("client"),
            shape("across"),
            shape(""),
            Value::Null,
            json!([]),
        ] {
            assert!(
                batch_accepted(of(other.clone()).as_bytes(), true).is_err(),
                "{other}"
            );
        }
    }

    /// A session config that sets `batch` is taken for the scope `sealed_caller` alone, and
    /// refused for any other value, naming the field; one that is no JSON object too.
    #[test]
    fn a_session_config_batches_by_its_callers_secret_or_not_at_all() {
        use serde_json::json;
        let config = json!({ "schema": "x0ne-engine/cloud-config/v1", "model": "m",
            "attest": "cpu", "max_completion_tokens": 64 });
        let with = |batch: Value| {
            let mut config = config.clone();
            config["batch"] = batch;
            config.to_string()
        };
        let escaped = |text: String| text.replace("\"batch\"", "\"b\\u0061tch\"");
        let sealed = json!({ "scope": "sealed_caller", "lanes": 32, "max_ctx": 16384,
            "chunk": 512, "pages": 0 });
        for (what, text) in [
            ("no batch", config.to_string()),
            ("the callers' secrets", with(sealed.clone())),
            ("the same, its name escaped", escaped(with(sealed.clone()))),
        ] {
            assert_eq!(batch_by_secret_alone(text.as_bytes()), Ok(()), "{what}");
        }
        let blind = json!({ "slots": 4, "class": 4096, "chunk": 512, "cadence": 4,
            "host_rows": 4, "host_window_ms": 3 });
        let of_scope = |scope: Value| {
            let mut batch = sealed.clone();
            batch["scope"] = scope;
            with(batch)
        };
        for (what, text) in [
            ("the blind batch", with(blind.clone())),
            ("scope client", of_scope("client".into())),
            ("a scope to come", of_scope("across_callers".into())),
            ("another case", of_scope("Sealed_Caller".into())),
            ("a list of scopes", of_scope(json!(["sealed_caller"]))),
            ("no scope", of_scope(Value::Null)),
            ("the scope alone", with("sealed_caller".into())),
            ("null", with(Value::Null)),
            ("an empty object", with(json!({}))),
            ("false", with(false.into())),
            ("its name escaped", escaped(with(blind))),
            (
                "an array",
                json!(["x0ne-engine/cloud-config/v1", "m"]).to_string(),
            ),
            ("no JSON", "batch".to_string()),
            ("nothing", String::new()),
        ] {
            let e = batch_by_secret_alone(text.as_bytes()).expect_err(what);
            assert!(e.contains("`batch`"), "{what}: {e}");
        }
    }

    /// Review of 2026-11-22: two callers of one memory side by side each kept what it read before
    /// the other's keep. The first held in its turn 500 ms: the second reads what the first kept.
    #[test]
    fn the_callers_of_one_log_memory_take_turns() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("log-memory.note");
        let (inside, first_in) = std::sync::mpsc::channel();
        let first = {
            let file = file.clone();
            std::thread::spawn(move || {
                with_memory(&file, |m| {
                    let _ = inside.send(());
                    std::thread::sleep(std::time::Duration::from_millis(500));
                    *m = LogMemory::from_note("first");
                    Ok(())
                })
            })
        };
        first_in
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the first caller's turn");
        let seen = with_memory(&file, |m| {
            let seen = m.note().map(str::to_string);
            *m = LogMemory::from_note("second");
            Ok(seen)
        });
        assert_eq!(first.join().unwrap(), Ok(()));
        assert_eq!(seen, Ok(Some("first".to_string())));
        let kept = load_memory(&file).map(|m| m.note().map(str::to_string));
        assert_eq!(kept, Ok(Some("second".to_string())));
        // A caller that fails keeps nothing.
        let refused = with_memory(&file, |m| -> Result<(), String> {
            *m = LogMemory::from_note("third");
            Err("refused".into())
        });
        assert_eq!(refused, Err("refused".to_string()));
        let kept = load_memory(&file).map(|m| m.note().map(str::to_string));
        assert_eq!(kept, Ok(Some("second".to_string())));
    }

    /// Review of 2026-11-21: any read of the log memory that failed was taken for a first run, an
    /// empty memory, and the log could go back before the checkpoint kept. Nothing at the path
    /// alone is a first run; any other failure refuses, a FIFO at once.
    #[test]
    fn the_log_memory_is_empty_only_when_nothing_is_at_its_path() {
        use std::os::unix::fs::PermissionsExt as _;
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("memory.note");
        let note = |f: &Path| load_memory(f).map(|m| m.note().map(str::to_string));
        assert_eq!(note(&file), Ok(None));
        std::fs::write(&file, "a note\n").unwrap();
        assert_eq!(note(&file), Ok(Some("a note\n".into())));
        let refused = |f: &Path, why: &str| {
            let e = note(f).unwrap_err();
            assert!(e.contains(why), "{why}: {e}");
        };
        std::fs::write(&file, " \n").unwrap();
        refused(&file, "empty");
        std::fs::write(&file, [0xff, 0xfe, b'\n']).unwrap();
        refused(&file, "UTF-8");
        std::fs::write(&file, "a note\n").unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).unwrap();
        refused(&file, "denied");
        let dir = tmp.path().join("a-dir");
        std::fs::create_dir(&dir).unwrap();
        refused(&dir, "not a regular file");
        let nowhere = tmp.path().join("link");
        std::os::unix::fs::symlink(tmp.path().join("gone"), &nowhere).unwrap();
        refused(&nowhere, "leads nowhere");
        // A FIFO no writer opens: refused at once, never waited on.
        let fifo = tmp.path().join("fifo");
        mkfifo(&fifo);
        let e = at_once(move || note(&fifo)).unwrap_err();
        assert!(e.contains("not a regular file"), "{e}");
    }

    /// A FIFO at `path` (mkfifo(1)).
    fn mkfifo(path: &Path) {
        let made = std::process::Command::new("mkfifo")
            .arg(path)
            .status()
            .unwrap();
        assert!(made.success(), "mkfifo {}", path.display());
    }

    /// What `f` gave, if it ended within 10 s: an open held on a FIFO fails the test.
    fn at_once<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        let (told, answer) = std::sync::mpsc::channel();
        std::thread::spawn(move || told.send(f()));
        answer
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("an open held on a FIFO past 10 s")
    }

    /// Review of 2026-11-22: a release's files and the development roots were read as any file. A
    /// FIFO at one of their paths held an admission, or the proxy's start, for good: each is
    /// refused at once.
    #[test]
    fn a_release_file_that_is_a_fifo_is_refused_at_once() {
        const FILES: [&str; 6] = [
            "reference",
            "signature",
            "proof",
            "consistency",
            "root",
            "gce",
        ];
        let tmp = tempfile::tempdir().unwrap();
        for (i, fifo) in FILES.into_iter().enumerate() {
            let dir = tmp.path().join(i.to_string());
            std::fs::create_dir(&dir).unwrap();
            for name in FILES {
                if name == fifo {
                    mkfifo(&dir.join(name));
                } else {
                    std::fs::write(dir.join(name), b"{}").unwrap();
                }
            }
            let refused = at_once(move || {
                let at = |name: &str| dir.join(name);
                let (reference, signature) = (at("reference"), at("signature"));
                let (proof, consistency) = (at("proof"), at("consistency"));
                let signed = Signed::load(&reference, &signature, &proof, "m", Some(&consistency));
                let dev = DevAnchors::load(&at("root"), &at("gce"));
                signed.err().or(dev.err())
            });
            let e = refused.unwrap_or_else(|| panic!("{fifo}: not refused"));
            let named = e.ends_with(&format!("/{fifo}: not a regular file"));
            assert!(named, "{fifo}: {e}");
        }
    }

    fn signed() -> Signed {
        Signed {
            json: b"{}".to_vec(),
            signature: Vec::new(),
            tlog_proof: String::new(),
            machine_type: "a3-highgpu-1g".into(),
            consistency: None,
        }
    }

    /// The Engine built in pins the release key and the log; the log held no entry on 2026-12-06.
    /// An unsigned reference: a build without `dev-node` refuses it with 99 before the log is
    /// read; a build with it refuses every real node.
    #[test]
    fn no_reference_admits_a_real_node_today() {
        let e = policy(&signed(), None, &mut LogMemory::new(), 1_795_000_000)
            .err()
            .expect("refused");
        if DEV_BUILD {
            assert!(e.contains("TEST release key"), "{e}");
        } else {
            assert!(e.starts_with("release:") && e.contains("99"), "{e}");
        }
    }

    fn provenance(origin: Value, test_key: Value) -> Value {
        serde_json::json!({
            "signed_by": { "primary_fingerprint": "0000", "test_key": test_key },
            "log": { "origin": origin, "index": 1 },
        })
    }

    /// A release only under a key that is not the TEST key, in a log whose origin holds no
    /// marker; a rehearsal otherwise, whatever is missing.
    #[test]
    fn a_reference_is_a_release_only_when_neither_its_key_nor_its_log_says_otherwise() {
        use serde_json::json;
        let of = |origin: &str, test_key: bool| kind(&provenance(json!(origin), json!(test_key)));
        assert_eq!(of("log.x0ne.co/engine/tlog", false), Kind::Release);
        assert_eq!(
            of("rehearsal.x0ne.example/engine/tlog", false),
            Kind::Rehearsal
        );
        assert_eq!(of("log.x0ne.co/engine/tlog", true), Kind::Rehearsal);
        for origin in [
            "Rehearsal.x0ne.co/tlog",
            "log.x0ne.EXAMPLE/tlog",
            "test.invalid/other",
            "log.x0ne.test/tlog",
            "x0ne.localhost/tlog",
            "",
        ] {
            assert_eq!(of(origin, false), Kind::Rehearsal, "{origin:?}");
        }
        let release = provenance(json!("log.x0ne.co/engine/tlog"), json!(false));
        for (field, wrong) in [
            ("/log/origin", Value::Null),
            ("/log/origin", json!(7)),
            ("/signed_by/test_key", Value::Null),
            ("/signed_by/test_key", json!("false")),
        ] {
            let mut p = release.clone();
            *p.pointer_mut(field).unwrap() = wrong.clone();
            assert_eq!(kind(&p), Kind::Rehearsal, "{field} = {wrong}");
        }
        assert_eq!(kind(&Value::Null), Kind::Rehearsal);
        assert_eq!(kind(&json!({})), Kind::Rehearsal);
        assert_eq!(
            (Kind::Release.as_str(), Kind::Rehearsal.as_str()),
            ("release", "rehearsal")
        );
    }

    #[test]
    fn development_anchors_need_the_dev_build_and_a_reference_signed_under_the_test_key() {
        let dev = DevAnchors {
            root_der: Vec::new(),
            gce_root_der: Vec::new(),
        };
        let e = policy(&signed(), Some(&dev), &mut LogMemory::new(), 1_795_000_000)
            .err()
            .expect("refused");
        if DEV_BUILD {
            assert!(e.starts_with("release (TEST keys):"), "{e}");
        } else {
            assert!(e.contains("dev-node feature"), "{e}");
        }
    }

    /// A note of a checkpoint of `size`: well formed, signed by no key the verifier pins.
    fn note_of(size: u64) -> String {
        let (root, sig) = ("A".repeat(43) + "=", "B".repeat(88));
        format!("example.invalid/log\n{size}\n{root}\n\n\u{2014} example.invalid/log {sig}\n")
    }

    /// A tlog-proof of index 0 whose checkpoint is of `size`.
    fn proof_of(size: u64) -> String {
        format!("c2sp.org/tlog-proof@v1\nindex 0\n\n{}", note_of(size))
    }

    /// The body is chosen by the kept size `k` and the proof's `N`: read from
    /// `<dir>/<k>` when `N > k`; none without a memory, at `N <= k`, or when a size does not read.
    #[test]
    fn the_consistency_body_is_read_from_the_kept_size_only_when_the_log_grew() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        std::fs::write(dir.join("2"), "old 2\nbody\n").unwrap();
        std::fs::write(dir.join("3"), "old 3\nother\n").unwrap();
        let kept = LogMemory::from_note(note_of(2));
        let body = |m: &LogMemory, proof: &str| consistency_from(dir, m, proof);
        assert_eq!(body(&kept, &proof_of(3)), Ok(Some("old 2\nbody\n".into())));
        assert_eq!(body(&kept, &proof_of(9)), Ok(Some("old 2\nbody\n".into())));
        for (n, what) in [(2, "same size"), (1, "smaller: the verifier refuses it")] {
            assert_eq!(body(&kept, &proof_of(n)), Ok(None), "{what}");
        }
        assert_eq!(body(&LogMemory::new(), &proof_of(3)), Ok(None), "no memory");
        let unread = LogMemory::from_note("not a note");
        assert_eq!(
            body(&unread, &proof_of(3)),
            Ok(None),
            "the verifier refuses the memory"
        );
        for proof in ["", "c2sp.org/tlog-proof@v1\nindex 0\n", "no blank line\n"] {
            assert_eq!(body(&kept, proof), Ok(None), "{proof:?}");
        }
        let e = consistency_from(&dir.join("none"), &kept, &proof_of(3)).unwrap_err();
        assert!(
            e.contains("/none/2: ") && e.contains("the log grew from 2 to 3"),
            "{e}"
        );
    }

    /// A body over the bound, not UTF-8, a directory or a FIFO at `<dir>/<k>`: refused, at once.
    #[test]
    fn a_consistency_body_that_does_not_read_whole_is_refused() {
        let kept = LogMemory::from_note(note_of(2));
        let tmp = tempfile::tempdir().unwrap();
        let at = |name: &str| tmp.path().join(name);
        for d in ["big", "fit", "bytes", "dir", "fifo"] {
            std::fs::create_dir(at(d)).unwrap();
        }
        let max = CONSISTENCY_MAX_BYTES as usize;
        std::fs::write(at("big/2"), "a".repeat(max + 1)).unwrap();
        std::fs::write(at("fit/2"), "a".repeat(max)).unwrap();
        std::fs::write(at("bytes/2"), b"old 2\n\xff\n").unwrap();
        std::fs::create_dir(at("dir/2")).unwrap();
        mkfifo(&at("fifo/2"));
        let fit = consistency_from(&at("fit"), &kept, &proof_of(3)).unwrap();
        assert_eq!(fit.map(|b| b.len()), Some(max));
        for (d, why) in [
            ("big", "over 69632 bytes"),
            ("bytes", "valid UTF-8"),
            ("dir", "not a regular file"),
            ("fifo", "not a regular file"),
        ] {
            let (dir, kept) = (at(d), kept.clone());
            let e = at_once(move || consistency_from(&dir, &kept, &proof_of(3))).unwrap_err();
            assert!(
                e.contains(&format!("/{d}/2: ")) && e.contains(why),
                "{d}: {e}"
            );
        }
    }

    /// An image reference of schema v2, made up: what the TEST logs below hold.
    #[cfg(feature = "dev-node")]
    fn made_up_reference() -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "schema": "x0ne-engine/reference/v2",
            "provider": "gcp",
            "tee": "intel-tdx",
            "image": { "name": "x0ne-cvm", "version": "1.0.0", "gcp_image": "x",
                "disk_tar_sha256": "ab".repeat(32), "source": {} },
            "mrtd": { "policy": "gce-launch-endorsement", "root_spki_sha256": "34".repeat(32),
                "ram_gib": { "a3-highgpu-1g": 234 } },
            "rtmr0": { "policy": "gce-endorsed", "events_sha384": { "a3-highgpu-1g": ["firmware:cfv"] } },
            "rtmr1": { "policy": "eventlog", "gpt_event_sha384": "cd".repeat(48),
                "boot_applications_sha384": ["ef".repeat(48)] },
            "rtmr2": { "policy": "eventlog", "events_sha384": { "k": "12".repeat(48) } },
            "rtmr3": { "policy": "zero" },
            "td_attributes": { "debug": false },
        }))
        .unwrap()
    }

    /// The verifier behind the choice: a memory at 2 takes a proof at 3 with the
    /// body from 2, and keeps 3; without it, or with a fork's, it refuses and keeps 2.
    #[cfg(feature = "dev-node")]
    #[test]
    fn a_grown_log_is_taken_with_its_body_and_refused_without() {
        use x0ne_sdk::attest::TestLog;
        const NOW: u64 = 1_800_000_000;
        let json = made_up_reference();
        let (signature, _) = sign_under_test_keys(&json, NOW - 86_400);
        let log_of = |entries: &[&[u8]]| {
            let mut log = TestLog::new();
            for e in entries {
                log.append(e);
            }
            log
        };
        let two = log_of(&[b"filler 0", &json]);
        let three = log_of(&[b"filler 0", &json, b"filler 2"]);
        let fork = log_of(&[b"another 0", &json, b"filler 2"]);
        let dev = DevAnchors {
            root_der: vec![1],
            gce_root_der: vec![2],
        };
        let tmp = tempfile::tempdir().unwrap();
        let dirs = std::cell::Cell::new(0);
        // Under a memory at 2, the proof at 3 with `body` at <dir>/2 when given: the choice, then
        // the verifier; what each said, and the size the memory then holds.
        let admit = |body: Option<String>| {
            let mut memory = LogMemory::from_note(two.checkpoint_note(NOW));
            dirs.set(dirs.get() + 1);
            let dir = tmp.path().join(dirs.get().to_string());
            std::fs::create_dir(&dir).unwrap();
            if let Some(b) = body {
                std::fs::write(dir.join("2"), b).unwrap();
            }
            let mut signed = Signed {
                json: json.clone(),
                signature: signature.clone(),
                tlog_proof: three.proof(1, NOW),
                machine_type: "a3-highgpu-1g".into(),
                consistency: None,
            };
            let chosen = consistency_from(&dir, &memory, &signed.tlog_proof);
            signed.consistency = chosen.clone().ok().flatten();
            let verified = policy(&signed, Some(&dev), &mut memory, NOW).map(drop);
            let size = memory.checkpoint().map(|(size, _)| size);
            (chosen.map(|b| b.is_some()), verified, size)
        };
        assert_eq!(
            admit(Some(three.consistency(2, NOW))),
            (Ok(true), Ok(()), Some(3))
        );
        let (chosen, verified, kept) = admit(None);
        let (chosen, verified) = (chosen.unwrap_err(), verified.unwrap_err());
        assert!(chosen.contains("grew from 2 to 3"), "{chosen}");
        assert!(verified.contains("grew from 2 to 3"), "{verified}");
        assert_eq!(kept, Some(2));
        for (name, other) in [
            ("a fork", fork.consistency(2, NOW)),
            ("to 2", two.consistency(1, NOW)),
        ] {
            let (chosen, verified, kept) = admit(Some(other));
            assert_eq!(chosen, Ok(true), "{name}");
            let e = verified.unwrap_err();
            assert!(e.contains("log-consistency"), "{name}: {e}");
            assert_eq!(kept, Some(2), "{name}");
        }
    }

    /// Two proofs are against one checkpoint when their notes say the same size and the same
    /// root, whatever else they hold; not at another size, not under another root, and never
    /// when one does not read.
    #[test]
    fn two_proofs_are_of_one_checkpoint_at_the_same_size_and_root_alone() {
        let proof = |index: u64, size: u64, root: &str, sig: &str| {
            let (root, sig) = (root.repeat(43) + "=", sig.repeat(88));
            format!(
                "c2sp.org/tlog-proof@v1\nindex {index}\n\nexample.invalid/log\n{size}\n{root}\n\n\
                 \u{2014} example.invalid/log {sig}\n"
            )
        };
        let judged = proof(0, 2, "A", "B");
        assert!(same_checkpoint(&judged, &judged));
        assert!(same_checkpoint(&judged, &proof(1, 2, "A", "C")), "renewed");
        assert!(!same_checkpoint(&judged, &proof(0, 3, "A", "B")), "larger");
        assert!(!same_checkpoint(&judged, &proof(0, 1, "A", "B")), "smaller");
        assert!(!same_checkpoint(&judged, &proof(0, 2, "E", "B")), "a root");
        let other = proof(0, 2, "E", "B");
        assert!(same_checkpoint(&other, &proof(5, 2, "E", "C")), "its own");
        for unread in [
            "",
            "no blank line\n",
            "c2sp.org/tlog-proof@v1\nindex 0\n\nnot a note\n",
        ] {
            assert!(!same_checkpoint(&judged, unread), "{unread:?}");
            assert!(!same_checkpoint(unread, &judged), "{unread:?}");
            assert!(!same_checkpoint(unread, unread), "{unread:?}");
        }
    }

    /// The sizes that choose a body: the kept one and the proof's, when the proof's is larger.
    #[test]
    fn a_log_is_grown_when_the_proofs_checkpoint_is_larger_than_the_kept_one() {
        let kept = LogMemory::from_note(note_of(2));
        assert_eq!(grown(&kept, &proof_of(3)), Some((2, 3)));
        assert_eq!(grown(&kept, &proof_of(9)), Some((2, 9)));
        for (n, what) in [(2, "the same size"), (1, "a smaller one")] {
            assert_eq!(grown(&kept, &proof_of(n)), None, "{what}");
        }
        assert_eq!(grown(&LogMemory::new(), &proof_of(3)), None, "no memory");
        let unread = LogMemory::from_note("not a note");
        assert_eq!(grown(&unread, &proof_of(3)), None, "a memory that is none");
        assert_eq!(
            grown(&kept, "no blank line\n"),
            None,
            "a proof that is none"
        );
    }

    /// The reference alone, judged before a node exists, is taken and refused as the admission's
    /// policy takes and refuses it, in the same words, and leaves the memory it is handed where
    /// the admission would: a first checkpoint, the same log, a log grown with and without the
    /// body that proves it, a fork's body, a log gone back, a fork at the kept size, a memory that
    /// is no checkpoint. A body still named once the log has not grown changes none of it.
    #[cfg(feature = "dev-node")]
    #[test]
    fn the_reference_alone_is_judged_as_the_admission_judges_it() {
        use x0ne_sdk::attest::TestLog;
        const NOW: u64 = 1_800_000_000;
        let json = made_up_reference();
        let (signature, _) = sign_under_test_keys(&json, NOW - 86_400);
        let log_of = |entries: &[&[u8]]| {
            let mut log = TestLog::new();
            for e in entries {
                log.append(e);
            }
            log
        };
        let two = log_of(&[b"filler 0", &json]);
        let three = log_of(&[b"filler 0", &json, b"filler 2"]);
        let four = log_of(&[b"filler 0", &json, b"filler 2", b"filler 3"]);
        let fork = log_of(&[b"another 0", &json, b"filler 2"]);
        let dev = DevAnchors {
            root_der: vec![1],
            gce_root_der: vec![2],
        };
        // Under the memory `kept`, the proof `proof` with `body`: what both said, which is the
        // same, and the size the memory then holds, which is the same too.
        let judged = |kept: Option<String>, proof: String, body: Option<String>| {
            let signed = Signed {
                json: json.clone(),
                signature: signature.clone(),
                tlog_proof: proof,
                machine_type: "a3-highgpu-1g".into(),
                consistency: body,
            };
            let memory = || match &kept {
                Some(note) => LogMemory::from_note(note.clone()),
                None => LogMemory::new(),
            };
            let (mut alone, mut whole) = (memory(), memory());
            let said = reference_admits(&signed, true, &mut alone, NOW);
            let admission = policy(&signed, Some(&dev), &mut whole, NOW).map(drop);
            assert_eq!(said, admission);
            assert_eq!(alone, whole, "the memory each leaves");
            (said, alone.checkpoint().map(|(size, _)| size))
        };
        let (at_two, at_three) = (two.checkpoint_note(NOW), three.checkpoint_note(NOW));
        let proof = || three.proof(1, NOW);
        assert_eq!(judged(None, proof(), None), (Ok(()), Some(3)));
        assert_eq!(
            judged(Some(at_three.clone()), proof(), None),
            (Ok(()), Some(3))
        );
        let body = three.consistency(2, NOW);
        assert_eq!(
            judged(Some(at_two.clone()), proof(), Some(body)),
            (Ok(()), Some(3))
        );
        // The same body from the proof's own size, where its start left the memory, and from none.
        let spent = || Some(three.consistency(2, NOW));
        for kept in [Some(at_three.clone()), None] {
            assert_eq!(judged(kept, proof(), spent()), (Ok(()), Some(3)));
        }
        let refused = [
            (
                "grown, no body",
                at_two.clone(),
                proof(),
                None,
                "log-consistency",
                2,
            ),
            (
                "grown, a fork's body",
                at_two.clone(),
                proof(),
                Some(fork.consistency(2, NOW)),
                "log-consistency",
                2,
            ),
            (
                "grown, a body from another size",
                at_two.clone(),
                proof(),
                Some(three.consistency(1, NOW)),
                "log-consistency",
                2,
            ),
            (
                "grown, a body to another size",
                at_two.clone(),
                proof(),
                Some(four.consistency(2, NOW)),
                "log-consistency",
                2,
            ),
            (
                "gone back",
                at_three.clone(),
                two.proof(1, NOW),
                None,
                "log-rollback",
                3,
            ),
            (
                "gone back, a body named",
                at_three.clone(),
                two.proof(1, NOW),
                spent(),
                "log-rollback",
                3,
            ),
            (
                "a fork at the kept size, a body named",
                fork.checkpoint_note(NOW),
                proof(),
                spent(),
                "log-fork",
                3,
            ),
            (
                "a fork at the kept size",
                fork.checkpoint_note(NOW),
                proof(),
                None,
                "log-fork",
                3,
            ),
        ];
        for (what, kept, proof, body, step, size) in refused {
            let (said, left) = judged(Some(kept), proof, body);
            let e = said.unwrap_err();
            assert!(e.contains(step), "{what}: {e}");
            assert_eq!(left, Some(size), "{what}");
        }
        for body in [None, spent()] {
            let (said, _) = judged(Some("not a note".into()), proof(), body);
            let e = said.unwrap_err();
            assert!(e.contains("log-memory"), "{e}");
        }
        // A development build admits no reference under the release keys, here either.
        let signed = Signed {
            json: json.clone(),
            signature: signature.clone(),
            tlog_proof: proof(),
            machine_type: "a3-highgpu-1g".into(),
            consistency: None,
        };
        let e = reference_admits(&signed, false, &mut LogMemory::new(), NOW).unwrap_err();
        assert!(e.contains("TEST release key"), "{e}");
    }

    /// Without the TEST anchors, a development node's reference is refused before any node, as
    /// its admission refuses it.
    #[cfg(not(feature = "dev-node"))]
    #[test]
    fn a_development_reference_is_refused_alone_by_a_build_without_the_test_anchors() {
        let e = reference_admits(&signed(), true, &mut LogMemory::new(), 1_795_000_000);
        let e = e.unwrap_err();
        assert!(e.contains("dev-node feature"), "{e}");
    }

    /// The tests of this module held on the host's clock: `ci/proxy-tests.sh` runs them
    /// alone, one at a time, once the others are done (`--alone`); its runs of the
    /// others skip them.
    mod host_clock {
        use super::*;

        /// Review of 2026-11-23: a keep refused removed its temporary file before it gave its refusal
        /// back, and a mount that hung there held a gateway's start. Its removal held: refused at once.
        #[test]
        fn a_refused_keep_gives_its_refusal_back_before_its_removal() {
            use crate::wire::hold;
            use std::time::Duration;
            let tmp = tempfile::tempdir().unwrap();
            let file = tmp.path().join("log-memory.note");
            let (removing, go) = hold::arm(&file, hold::REMOVING);
            let (tx, refused) = std::sync::mpsc::channel();
            let keeping = file.clone();
            std::thread::spawn(move || {
                let kept = with_memory(&keeping, |m| {
                    *m = LogMemory::from_note("kept");
                    // A directory at the memory's path: its rename is refused, its file written.
                    std::fs::create_dir(&keeping).map_err(|e| e.to_string())
                });
                let _ = tx.send(kept);
            });
            let kept = refused
                .recv_timeout(Duration::from_secs(10))
                .expect("the refusal came back before its removal");
            assert!(kept.is_err(), "{kept:?}");
            let left = crate::wire::left_of(&file)
                .expect("removed in place, before its refusal came back");
            removing
                .recv_timeout(Duration::from_secs(10))
                .expect("its removal began apart");
            drop(go);
            let t = std::time::Instant::now();
            while left.exists() {
                assert!(t.elapsed() < Duration::from_secs(10), "never removed");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}
