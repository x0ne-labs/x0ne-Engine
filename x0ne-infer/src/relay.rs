//! The relay. `x0ne-engine-proxy` is this module plus argv parsing:
//! the lifecycle (`x0ne-engine cloud`) drives it over stdin/stdout, one JSON object per
//! line; tests drive it over any pair of streams.
//!
//! ```text
//! proxy → {"v":1,"event":"config","config_b64":…,"config_sha256":…,"image":{"gcp_image":…,"disk_tar_sha256":…},
//!          "tcb_policy":{"mode":"transparent"|"strict","min_tcb_evaluation":N,"max_collateral_age_secs":N}}
//! cycle → {"v":1,"cmd":"connect","endpoint":"host:port","boot_deadline_unix":N}
//! proxy → {"v":1,"event":"progress","stage":"connecting|verifying|releasing|loading","detail":…}  (0..n)
//! proxy → {"v":1,"event":"verified","verdict":{…},"limitations":[…]}
//!      or {"v":1,"event":"refused","code":N,"reason":…,"evidence_file":…}   then exit N
//! proxy → {"v":1,"event":"serving","listen":…,"key_file":…,"context_tokens":N|null,
//!          "prefill_chunk":N|null,"prefill_chunks":[[tokens,chunk],…]|null}
//! cycle → {"v":1,"cmd":"stop"}        proxy → {"v":1,"event":"stopped"}     exit 0
//! ```
//!
//! Nothing but `GET /v2/attestation` reaches the TD before `verified`, and
//! the key is the first thing after it: `POST /v2/key`, or for sealed
//! weights the recipient quote and `POST /v2/model-key`. `stop` is honoured at every
//! step. An unexpected end of the control stream stops everything, exit 2.
//!
//! With the model owner's key (`Env::model_key`) the config names the sealed
//! weights, the owner's policy judges the verified TD (exit 102 if not), and
//! the key goes wrapped to the X25519 key a fresh recipient quote names
//! (`model_key.rs`): `GET /v2/model-key/recipient`, then `POST /v2/model-key`.
//!
//! With the owner's policy alone (`Env::owner_key_from_client`) the config
//! and the judgement are the same, then the relay sends no key: it opens
//! the local API, on the fixed port the mode needs, and its `releasing`
//! says [`AWAITING_OWNER_KEY`](crate::relay::AWAITING_OWNER_KEY). The local
//! API carries the owner's SDK's `GET /v2/model-key/recipient` and
//! `POST /v2/model-key` to the TD as they came (`local_api.rs`). Once the
//! TD took the key the relay follows its load as after its own release:
//! `loading`, then `serving` with the TD's limits once it is ready, or
//! `refused` with the TD's code. The events and their fields are protocol
//! 1's.
//!
//! With a session batch (`Args::session_batch`, `--session-batch`) the config
//! names the scope `sealed_caller` and the shape asked: the TD serves its
//! callers' sealed requests in steps of one batch secret each. With
//! `--across-callers` too the scope is `across_callers`: a step may hold
//! different callers' requests, for a listed model alone. A model x0ne
//! Core's session engine does not take is refused with
//! 96 before the config, so before any VM. Nothing in this tree asks for
//! one.

use crate::attest_v2::{b64, Document};
use crate::cloud_config::{hex, CloudConfig, Loaded, ScopedBatch, SessionBatch};
use crate::local_api::{self, LocalState, Session};
use crate::local_chat;
use crate::remote_verify::{
    self, Anchors, Expectations, Pinned, Refusal, SnpExpectations, TdClient,
};
use crate::term_color;
use crate::tls::TlsIdentity;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::mpsc;
use zeroize::Zeroizing;

pub const PROTOCOL: u64 = 1;
pub const DEFAULT_TD_PORT: u16 = 443;
/// The control stream is a program's, not a human's: a protocol error,
/// including its unexpected end, exits with the shell's usage code.
pub const EXIT_PROTOCOL: i32 = 2;
/// The local endpoint could not be opened (key file, bind).
pub const EXIT_LOCAL_ENDPOINT: i32 = 98;
/// The `releasing` detail with `--owner-key-from-client`: the relay sends no
/// key, the model owner's SDK will.
pub const AWAITING_OWNER_KEY: &str = "awaiting the model owner's key";

/// The `loading` detail once the TD took a key, the relay's or the owner's.
const LOADING: &str = "key accepted; waiting for the TD to load the model";

pub struct Args {
    pub provider: String,
    pub machine_type: String,
    pub model: String,
    pub expires_at_unix: u64,
    /// The local endpoint, loopback only (`local_api::parse_listen`).
    pub listen: String,
    pub attest: String,
    pub td_port: u16,
    pub max_completion_tokens: usize,
    /// SECURITY: the session batch the config asks of the TD,
    /// under the scope `sealed_caller` (`--session-batch`): its sealed
    /// callers' requests served in steps of one batch secret each. `None`,
    /// the default: one request at a time, as every config of before.
    pub session_batch: Option<SessionBatch>,
    /// SECURITY: that batch under the scope `across_callers` instead
    /// (`--across-callers`): different callers' sealed requests in one step.
    /// False, the default; refused without a session batch.
    pub across_callers: bool,
}

/// What the relay runs with; production values in `src/bin/proxy.rs`.
pub struct Env {
    pub anchors: Anchors,
    /// The image reference: Intel TDX or AMD SEV-SNP. The session verifies
    /// that TEE's evidence only.
    pub reference: Pinned,
    pub runtime_dir: PathBuf,
    pub state_dir: PathBuf,
    pub clock: Arc<dyn Fn() -> u64 + Send + Sync>,
    pub random: Arc<dyn Fn() -> [u8; 32] + Send + Sync>,
    pub poll_interval: Duration,
    pub load_timeout: Duration,
    pub version: String,
    /// Colors on standard error (`term_color`); presentation only, decided by the caller.
    pub color: bool,
    /// `--quiet`: the progress, the verdict and the refusals go to the events
    /// only, which the caller prints (`x0ne-engine cloud`). Other lines stay.
    pub quiet: bool,
    /// The model owner's key and release policy (`--model-key`): the session
    /// serves the owner's sealed weights, and the key goes to the TD only
    /// after the verdict and the policy. `None`: a catalog model, public.
    pub model_key: Option<Arc<crate::model_key::OwnerKey>>,
    /// `--owner-key-from-client`: the model owner's release policy, without
    /// its key. The session serves the owner's sealed weights and the policy
    /// judges the verified TD, as with [`Self::model_key`]; then the relay
    /// sends no key and waits for no model. The owner's own SDK releases the
    /// key through the local API (`GET /v2/model-key/recipient`, `POST
    /// /v2/model-key`), whose bytes the relay carries and never reads. Never
    /// beside `model_key`.
    pub owner_key_from_client: Option<Arc<crate::model_key::ReleasePolicy>>,
    /// How long a request waits at the local endpoint, from its arrival,
    /// for its turn and through a busy TD's answers, before its caller gets
    /// the busy 503 (`local_api::TD_BUSY_WAIT_AT_MOST`).
    pub busy_wait_at_most: Duration,
    /// The same for a sealed request, inside the TD's replay window
    /// (`local_api::SEALED_BUSY_WAIT_AT_MOST`).
    pub sealed_busy_wait_at_most: Duration,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cmd {
    Connect {
        endpoint: String,
        boot_deadline_unix: u64,
    },
    Stop,
    Eof,
    Bad(String),
}

pub fn parse_cmd(line: &str) -> Cmd {
    let v: serde_json::Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return Cmd::Bad(format!("not JSON: {e}")),
    };
    if v["v"].as_u64() != Some(PROTOCOL) {
        return Cmd::Bad(format!(
            "protocol {} (this relay speaks {PROTOCOL})",
            v["v"]
        ));
    }
    match v["cmd"].as_str() {
        Some("connect") => {
            let endpoint = v["endpoint"].as_str().unwrap_or("").to_string();
            let Some(boot_deadline_unix) = v["boot_deadline_unix"].as_u64() else {
                return Cmd::Bad("connect without boot_deadline_unix".into());
            };
            if endpoint.is_empty() {
                return Cmd::Bad("connect without endpoint".into());
            }
            Cmd::Connect {
                endpoint,
                boot_deadline_unix,
            }
        }
        Some("stop") => Cmd::Stop,
        other => Cmd::Bad(format!("unknown cmd {other:?}")),
    }
}

/// The control stream, and how standard error is written (`Env::color`, `Env::quiet`).
struct Out<'a, W> {
    w: &'a mut W,
    color: bool,
    quiet: bool,
}

impl<W: AsyncWrite + Unpin> Out<'_, W> {
    async fn emit(&mut self, mut v: serde_json::Value) -> Result<(), i32> {
        v["v"] = json!(PROTOCOL);
        let line = format!("{v}\n");
        self.w
            .write_all(line.as_bytes())
            .await
            .map_err(|_| EXIT_PROTOCOL)?;
        self.w.flush().await.map_err(|_| EXIT_PROTOCOL)
    }

    /// A line that is also an event: on standard error unless quiet. Text
    /// from the TD is made printable by the caller, before any color.
    fn say(&self, line: &str) {
        if !self.quiet {
            eprintln!("{line}");
        }
    }

    async fn progress(&mut self, stage: &str, detail: String) -> Result<(), i32> {
        let detail = local_chat::printable(&detail);
        self.say(&format!("x0ne-engine-proxy: {stage}: {detail}"));
        self.emit(json!({ "event": "progress", "stage": stage, "detail": detail }))
            .await
    }

    /// The refusal event, then the code to exit with.
    async fn refused(&mut self, code: i32, reason: String, evidence_file: Option<&Path>) -> i32 {
        // Reasons quote the TD (keys, error bodies): no escape sequence passes.
        let reason = local_chat::printable(&reason);
        self.say(&term_color::paint(
            self.color,
            term_color::Style::Fail,
            &format!("x0ne-engine-proxy: REFUSED ({code}): {reason}"),
        ));
        let _ = self
            .emit(json!({ "event": "refused", "code": code, "reason": reason, "evidence_file": evidence_file }))
            .await;
        code
    }

    async fn stopped(&mut self) -> i32 {
        let _ = self.emit(json!({ "event": "stopped" })).await;
        0
    }
}

/// One step of a loop that also listens to the control stream.
enum Step<T> {
    Got(T),
    Retry(String),
    Ignore,
    Stop,
    Eof,
}

fn control(cmd: Option<Cmd>) -> Step<()> {
    match cmd {
        Some(Cmd::Stop) => Step::Stop,
        None | Some(Cmd::Eof) => Step::Eof,
        Some(Cmd::Bad(why)) => {
            eprintln!("x0ne-engine-proxy: control: {why}, ignored");
            Step::Ignore
        }
        Some(Cmd::Connect { .. }) => {
            eprintln!("x0ne-engine-proxy: control: a second connect, ignored");
            Step::Ignore
        }
    }
}

/// Drives `work` to its result while reading the control channel. A command
/// that is ignored leaves `work` running: it is neither dropped half-way nor
/// started again. Never `Ignore` nor `Retry`.
async fn through_control<T>(
    rx: &mut mpsc::Receiver<Cmd>,
    work: impl std::future::Future<Output = T>,
) -> Step<T> {
    // Boxed: the callers' futures stay small.
    let mut work = Box::pin(work);
    loop {
        let step = tokio::select! {
            cmd = rx.recv() => control(cmd).map(|()| unreachable!()),
            r = &mut work => Step::Got(r),
        };
        if !matches!(step, Step::Ignore) {
            return step;
        }
    }
}

/// Run one session over `input`/`output`; the process exit code.
pub async fn run<R, W>(args: Args, env: Env, input: R, output: &mut W) -> i32
where
    R: AsyncBufRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin,
{
    let (tx, rx) = mpsc::channel::<Cmd>(8);
    let reader = tokio::spawn(async move {
        let mut lines = input.lines();
        loop {
            match lines.next_line().await {
                Ok(Some(line)) => {
                    if line.trim().is_empty() {
                        continue;
                    }
                    if tx.send(parse_cmd(&line)).await.is_err() {
                        return;
                    }
                }
                Ok(None) | Err(_) => {
                    let _ = tx.send(Cmd::Eof).await;
                    return;
                }
            }
        }
    });
    let mut out = Out {
        w: output,
        color: env.color,
        quiet: env.quiet,
    };
    // Boxed: the session's future is past clippy's bound for one held on
    // the stack (its relay's TD client and local endpoint).
    let code = match Box::pin(session(&args, &env, rx, &mut out)).await {
        Ok(code) | Err(code) => code,
    };
    reader.abort();
    code
}

/// The model owner's release policy, with its key (`--model-key`) or
/// without (`--owner-key-from-client`).
fn owner_policy(env: &Env) -> Option<&crate::model_key::ReleasePolicy> {
    match (&env.model_key, &env.owner_key_from_client) {
        (Some(owner), _) => Some(&owner.policy),
        (None, Some(policy)) => Some(policy),
        (None, None) => None,
    }
}

/// Judged before anything is sent anywhere.
fn prepare(args: &Args, env: &Env) -> Result<(TlsIdentity, Loaded), (i32, String)> {
    let listen = local_api::parse_listen(&args.listen).map_err(|e| (EXIT_PROTOCOL, e))?;
    let now = (env.clock)();
    if args.expires_at_unix <= now + local_api::EXPIRY_GUARD_SECS {
        return Err((
            EXIT_PROTOCOL,
            format!(
                "--expires-at-unix {} is not in the future (now {now})",
                args.expires_at_unix
            ),
        ));
    }
    if env.reference.provider() != args.provider {
        return Err((
            89,
            format!(
                "the image reference is for provider {:?}, this session is {:?}",
                env.reference.provider(),
                args.provider
            ),
        ));
    }
    // The key is the relay's or the owner's SDK's, never both.
    if env.model_key.is_some() && env.owner_key_from_client.is_some() {
        return Err((
            EXIT_PROTOCOL,
            "--owner-key-from-client and --model-key exclude each other".into(),
        ));
    }
    // The owner's SDK reaches the local API before `serving` names it.
    if env.owner_key_from_client.is_some() && listen.port() == 0 {
        return Err((
            EXIT_PROTOCOL,
            format!(
                "--owner-key-from-client needs a fixed --listen port, not {}: the model \
                 owner's SDK reaches the local endpoint before serving names it",
                args.listen
            ),
        ));
    }
    // The owner's release is written for a TDX quote (`model_key.rs`): an
    // SEV-SNP guest gets no model key, refused before anything is sent.
    let flag = if env.model_key.is_some() {
        "--model-key"
    } else {
        "--owner-key-from-client"
    };
    if owner_policy(env).is_some() && matches!(env.reference, Pinned::Snp(_)) {
        return Err((
            89,
            format!("{flag}: sealed weights are released to Intel TDX guests only, and the image reference is AMD SEV-SNP"),
        ));
    }
    if let Some(why) =
        owner_policy(env).and_then(|_| crate::registry::catalog::sealed_refusal(&args.model))
    {
        return Err((96, format!("{why}; nothing was created")));
    }
    let sealed = match owner_policy(env) {
        None => None,
        Some(policy) => Some(sealed_weights(policy, args, now)?),
    };
    engine_takes(&args.model, args.session_batch)?;
    let tls = TlsIdentity::generate("x0ne-engine-proxy")
        .map_err(|e| (97, format!("TLS identity: {e:#}")))?;
    let mut config = CloudConfig::new(
        &args.model,
        tls.spki_sha256(),
        (env.random)(),
        args.expires_at_unix,
        &args.attest,
        args.td_port,
        args.max_completion_tokens,
    );
    if let Some(s) = sealed {
        config = config.with_sealed(s);
    }
    if let Some(shape) = args.session_batch {
        config = config.with_batch(ScopedBatch::SealedCaller(shape));
    }
    if args.across_callers {
        config = config
            .batching_across_callers()
            .map_err(|e| (EXIT_PROTOCOL, format!("config: {e}; nothing was created")))?;
    }
    let config = config
        .to_loaded()
        .map_err(|e| (EXIT_PROTOCOL, format!("config: {e}")))?;
    Ok((tls, config))
}

/// SECURITY (invariant 8): a session is asked only for a model the x0ne
/// Core engine its config names takes (`CoreEngine::admits`, what the TD
/// judges at its load): one answer at a time without `--session-batch`
/// (Qwen3 dense, Qwen3-MoE, Ministral 3 and gpt-oss), the session batch with
/// it (Qwen3 dense). Judged from the catalog's entry before the
/// config, so before any VM, the catalog's weights or the owner's sealed
/// ones: the TD would refuse any other at its load, after the VM is paid for.
/// 96, the code of a model cloud mode does not serve, before the config as
/// after it (the TD's).
fn engine_takes(model: &str, batch: Option<SessionBatch>) -> Result<(), (i32, String)> {
    let tail = if batch.is_some() {
        "; asked with a session batch, nothing was created"
    } else {
        "; nothing was created"
    };
    let no = |why: String| (96, format!("{model}: {why}{tail}"));
    let catalog = crate::registry::Catalog::embedded();
    let entry = catalog
        .get(model)
        .map_err(|e| (EXIT_PROTOCOL, format!("config: model: {e}")))?;
    let arch = crate::arch::Architecture::from_name(&entry.architecture).ok_or_else(|| {
        no(format!(
            "architecture {:?} is not one this engine reads",
            entry.architecture
        ))
    })?;
    let batch = batch.map(ScopedBatch::SealedCaller);
    crate::core_backend::CoreEngine::of(batch.as_ref())
        .admits(arch)
        .map_err(no)
}

/// What the config says of the owner's sealed weights, from the policy;
/// nothing is created for a policy that cannot release.
fn sealed_weights(
    policy: &crate::model_key::ReleasePolicy,
    args: &Args,
    now: u64,
) -> Result<crate::cloud_config::SealedWeights, (i32, String)> {
    let no = |why: String| {
        (
            crate::model_key::EXIT_POLICY,
            format!("{why}; nothing was created"),
        )
    };
    if policy.model != args.model {
        return Err(no(format!(
            "the model key policy is for base model {:?}, this session asks for {:?}",
            policy.model, args.model
        )));
    }
    if now >= policy.not_after_unix {
        return Err(no(format!(
            "the model owner's key policy expired at {} (unix)",
            policy.not_after_unix
        )));
    }
    Ok(crate::cloud_config::SealedWeights {
        sealed_sha256: policy.sealed_sha256.clone(),
        digest_hex: policy.served_digest().map_err(no)?,
        source: policy.sealed_source.clone(),
    })
}

/// The `verifying` line. `group` is what this relay computed the connection's
/// keys with, not what the TD says: the hybrid group with a TD that has it,
/// X25519 with an older one.
fn verifying_detail(group: Option<rustls::NamedGroup>) -> String {
    let key_exchange = group.map_or_else(|| "no group".to_string(), |g| format!("{g:?}"));
    format!(
        "attestation document received (TLS 1.3, key exchange {key_exchange}); checking it on this machine, no question and no session key sent yet"
    )
}

/// The key, once the verdict and (for sealed weights) the owner's policy
/// said yes: a random session key, or the owner's key wrapped to the TD.
/// The verdict on `doc` under the pinned reference, and the check every
/// connection's attestation will pass: TDX or SEV-SNP, never the other.
#[allow(clippy::too_many_arguments)]
async fn verify_pinned(
    doc: &Document,
    config: &Loaded,
    tls_spki: [u8; 32],
    machine_type: &str,
    entry: &crate::registry::Entry,
    env: &Env,
    http: &reqwest::Client,
    now: u64,
) -> Result<(remote_verify::Report, remote_verify::SessionCheck), Refusal> {
    match &env.reference {
        Pinned::Tdx(reference) => {
            let exp = Expectations {
                config,
                tls_spki_sha256: tls_spki,
                machine_type,
                reference,
                catalog_entry: entry,
            };
            let (report, quoting_enclave) =
                remote_verify::verify_document(doc, &exp, &env.anchors, http, now).await?;
            let check = remote_verify::SessionCheck::new(
                doc,
                &exp,
                &env.anchors,
                &quoting_enclave,
                env.clock.clone(),
            )?;
            Ok((report, check))
        }
        Pinned::Snp(reference) => {
            let exp = SnpExpectations {
                config,
                tls_spki_sha256: tls_spki,
                reference,
                catalog_entry: entry,
            };
            let (report, crl) =
                remote_verify::verify_snp_document(doc, &exp, &env.anchors, http, now).await?;
            let check =
                remote_verify::SessionCheck::snp(doc, &exp, &env.anchors, &crl, env.clock.clone())?;
            Ok((report, check))
        }
    }
}

async fn send_key(client: &TdClient, env: &Env) -> Result<(), Refusal> {
    let refused = |code: i32, reason: String| Refusal { code, reason };
    let Some(owner) = &env.model_key else {
        let key = Zeroizing::new((env.random)());
        return client
            .post_key(&key[..])
            .await
            .map_err(|e| refused(70, format!("the TD refused the session key: {e}")));
    };
    let binding = client.model_key_recipient(&(env.random)()).await?;
    let grant = owner
        .grant()
        .map_err(|e| refused(crate::model_key::EXIT_POLICY, e))?;
    let wrapped = owner
        .wrap(&binding, &grant, &(env.random)())
        .map_err(|e| refused(70, e))?;
    client
        .post_model_key(&wrapped)
        .await
        .map_err(|e| refused(70, format!("the TD refused the model key: {e}")))
}

async fn session<W: AsyncWrite + Unpin>(
    args: &Args,
    env: &Env,
    mut rx: mpsc::Receiver<Cmd>,
    out: &mut Out<'_, W>,
) -> Result<i32, i32> {
    let (tls, config) = match prepare(args, env) {
        Ok(p) => p,
        Err((code, reason)) => return Ok(out.refused(code, reason, None).await),
    };
    let catalog = crate::registry::Catalog::embedded();
    let entry = catalog.get(&config.config.model).map_err(|e| {
        eprintln!("x0ne-engine-proxy: {e}");
        EXIT_PROTOCOL
    })?;
    // The TD would exit 96 on it after the VM is paid for. Sealed weights
    // carry their own digest, from the owner's policy.
    if let Some(why) = entry.cloud_refusal().filter(|_| !config.config.is_sealed()) {
        return Ok(out
            .refused(96, format!("{why}; nothing was created"), None)
            .await);
    }
    // The image of the reference verified above: the lifecycle refuses to
    // boot another, before anything is created. The TCB policy every verdict
    // will apply: the lifecycle refuses a looser one than it asked for.
    let tcb = &env.anchors.tcb_policy;
    let event = match &env.reference {
        Pinned::Tdx(r) => json!({
            "event": "config",
            "config_b64": b64(&config.bytes),
            "config_sha256": hex(&config.sha256),
            "image": {"gcp_image": r.reference.image.gcp_image, "disk_tar_sha256": r.reference.image.disk_tar_sha256},
            "tcb_policy": {
                "mode": tcb.mode.as_str(),
                "min_tcb_evaluation": tcb.min_tcb_evaluation_data_number,
                "max_collateral_age_secs": tcb.max_collateral_age_secs,
            },
        }),
        // No GCP image: the GCP lifecycle refuses this config event.
        Pinned::Snp(r) => json!({
            "event": "config",
            "config_b64": b64(&config.bytes),
            "config_sha256": hex(&config.sha256),
            "image": {
                "tee": crate::snp_reference::TEE,
                "name": r.reference.image.name,
                "version": r.reference.image.version,
                "launch_measurements_sha384": r.reference.launch.measurements_sha384,
            },
            "snp_policy": {
                "products": r.reference.products,
                "tcb_minimum": r.reference.tcb_minimum,
                "guest_policy": r.reference.guest_policy,
                "vlek_csp_ids": r.reference.signing_keys.vlek_csp_ids,
                "tcb_mode": tcb.mode.as_str(),
            },
        }),
    };
    out.emit(event).await?;

    // ── connect ──────────────────────────────────────────────────────────
    let (endpoint, boot_deadline) = loop {
        match control_or_connect(rx.recv().await) {
            Ok(c) => break c,
            Err(Step::Stop) => return Ok(out.stopped().await),
            Err(Step::Eof) => return Err(EXIT_PROTOCOL),
            Err(_) => {}
        }
    };
    let client = match TdClient::new(&tls, &endpoint, config.config.nonce()) {
        Ok(c) => c,
        Err(e) => {
            return Ok(out
                .refused(88, format!("endpoint {endpoint:?}: {e}"), None)
                .await)
        }
    };
    out.progress(
        "connecting",
        format!("waiting for the TD at {endpoint} (boot deadline {boot_deadline})"),
    )
    .await?;
    let started_at_unix = (env.clock)();
    let mut last_error = String::from("not tried yet");
    let doc: Document = loop {
        if (env.clock)() > boot_deadline {
            return Ok(out
                .refused(
                    88,
                    format!("the TD did not answer GET /v2/attestation before the boot deadline ({boot_deadline}); last error: {last_error}"),
                    None,
                )
                .await);
        }
        let step = tokio::select! {
            cmd = rx.recv() => control(cmd).map(|_| unreachable!()),
            r = client.attestation() => match r {
                Ok(d) => Step::Got(d),
                Err(e) => Step::Retry(e),
            },
        };
        match step {
            Step::Got(d) => break d,
            Step::Retry(e) => {
                last_error = e;
                tokio::time::sleep(env.poll_interval).await;
            }
            Step::Ignore => {}
            Step::Stop => return Ok(out.stopped().await),
            Step::Eof => return Err(EXIT_PROTOCOL),
        }
    };

    // ── verify, on this machine ──────────────────────────────────────────
    let Some(tls_spki) = client.pinned_spki() else {
        return Ok(out
            .refused(
                88,
                "no TLS server key was pinned on the connection".into(),
                None,
            )
            .await);
    };
    out.progress("verifying", verifying_detail(client.key_exchange_group()))
        .await?;
    let http = match reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(60))
        .build()
    {
        Ok(h) => h,
        Err(e) => return Ok(out.refused(88, format!("HTTP client: {e}"), None).await),
    };
    let now = (env.clock)();
    // An ignored command does not start the verification over.
    let verifying = verify_pinned(
        &doc,
        &config,
        tls_spki,
        &args.machine_type,
        entry,
        env,
        &http,
        now,
    );
    let verdict = match through_control(&mut rx, verifying).await {
        Step::Got(r) => r,
        Step::Stop => return Ok(out.stopped().await),
        Step::Eof => return Err(EXIT_PROTOCOL),
        Step::Ignore | Step::Retry(_) => unreachable!("through_control ends on neither"),
    };
    // The session quote of the connection the document came on: the TLS
    // session itself is the TD's, not a relay's holding its key.
    let verdict = match verdict {
        Ok((report, check)) => client.establish(check).await.map(|()| report),
        Err(refusal) => Err(refusal),
    };
    // The model owner's own yes, on what the verdict established.
    let verdict = match (verdict, owner_policy(env)) {
        (Ok(report), Some(policy)) => {
            crate::model_key::Observed::from_verified(&doc, &report, &config.config)
                .map_err(|e| Refusal {
                    code: 65,
                    reason: format!("verified document: {e}"),
                })
                .and_then(|seen| policy.judge(&seen, (env.clock)()))
                .map(|()| report)
        }
        (other, _) => other,
    };
    let report = match verdict {
        Ok(report) => report,
        Err(refusal) => {
            let file = save_evidence(&env.state_dir, now, &doc, &refusal, &config);
            return Ok(out
                .refused(refusal.code, refusal.reason, file.as_deref())
                .await);
        }
    };
    for line in &report.summary {
        out.say(&format!(
            "x0ne-engine-proxy:   {}",
            term_color::verdict_line(env.color, &local_chat::printable(line))
        ));
    }
    out.emit(json!({
        "event": "verified",
        "verdict": serde_json::to_value(&report).unwrap_or_default(),
        "limitations": report.limitations,
    }))
    .await?;

    // ── release the key, wait for the model ──────────────────────────────
    // With the owner's own release, after the local API opens, below.
    let mut limits = None;
    if env.owner_key_from_client.is_none() {
        out.progress(
            "releasing",
            if env.model_key.is_some() {
                "verdict VERIFIED, the owner's policy agrees; sending the model key, wrapped to \
                 the key the TD's fresh quote names"
                    .into()
            } else {
                "verdict VERIFIED; sending the session key over the attested channel".into()
            },
        )
        .await?;
        // An ignored command is not the key's acceptance: the key is sent to its
        // own answer, once.
        match through_control(&mut rx, send_key(&client, env)).await {
            Step::Got(Ok(())) => {}
            Step::Got(Err(r)) => return Ok(out.refused(r.code, r.reason, None).await),
            Step::Stop => return Ok(out.stopped().await),
            Step::Eof => return Err(EXIT_PROTOCOL),
            Step::Ignore | Step::Retry(_) => unreachable!("through_control ends on neither"),
        }
        out.progress("loading", LOADING.into()).await?;
        match follow_load(&mut rx, &client, env).await {
            Load::Ready(l) => limits = Some(l),
            Load::Failed(code, reason) => return Ok(out.refused(code, reason, None).await),
            Load::Stop => return Ok(out.stopped().await),
            Load::Eof => return Err(EXIT_PROTOCOL),
        }
    }

    // ── serve on the loopback ────────────────────────────────────────────
    let bearer = Zeroizing::new((env.random)());
    let key_file = match local_api::write_key_file(&env.runtime_dir, &bearer) {
        Ok(p) => p,
        Err(e) => {
            return Ok(out
                .refused(EXIT_LOCAL_ENDPOINT, format!("key file: {e}"), None)
                .await)
        }
    };
    // The TD's sealed path is TDX only (`cloud_serve::e2e_key`).
    let sealed_path = doc.snp.is_none();
    let session = Session {
        client,
        document: Arc::new(doc),
        report,
        provider: args.provider.clone(),
        machine_type: args.machine_type.clone(),
        expires_at_unix: args.expires_at_unix,
        started_at_unix,
        limits: limits.map_or_else(std::sync::OnceLock::new, std::sync::OnceLock::from),
        owner_key_from_client: env.owner_key_from_client.is_some(),
        e2e: sealed_path.then(|| {
            local_api::E2eCarrier::new(
                http.clone(),
                remote_verify::CollateralSources {
                    pcs_base_url: env.anchors.pcs_base_url.clone(),
                    root_crl_url: env.anchors.root_crl_url.clone(),
                    gce_bucket_base_url: env.anchors.gce_bucket_base_url.clone(),
                },
                crate::e2e_stream::cadence_of(&config.config),
            )
        }),
    };
    let (state, mut fatal) = LocalState::new(
        session,
        &bearer,
        env.clock.clone(),
        env.busy_wait_at_most,
        env.sealed_busy_wait_at_most,
    );
    drop(bearer);
    let server = match local_api::start(state.clone(), &args.listen).await {
        Ok(s) => s,
        Err(e) => return Ok(out.refused(EXIT_LOCAL_ENDPOINT, e, None).await),
    };
    if env.owner_key_from_client.is_some() {
        // The model owner's SDK sends the key through the local API, open
        // from here; `serving` waits for the model it releases.
        out.progress("releasing", AWAITING_OWNER_KEY.into()).await?;
        let mut posts = state.owner_release();
        let follow = follow_owner_release(&mut rx, &mut fatal, &mut posts, &state, env, out);
        match follow.await? {
            Load::Ready(l) => {
                state.td_ready(l);
                // Lost while it loaded: no `serving` for that session. A
                // loss after the limits are set ends it after `serving`.
                let lost = fatal.borrow_and_update().clone();
                if let Some((code, reason)) = lost {
                    server.stop().await;
                    return Ok(out.refused(code, reason, None).await);
                }
            }
            Load::Failed(code, reason) => {
                server.stop().await;
                return Ok(out.refused(code, reason, None).await);
            }
            Load::Stop => {
                server.stop().await;
                return Ok(out.stopped().await);
            }
            Load::Eof => {
                server.stop().await;
                return Err(EXIT_PROTOCOL);
            }
        }
    }
    let limits = state.session.limits();
    // Said once, before `serving`: the lanes the relay gives are fewer than
    // the TD named (`local_api::MAX_TD_LANES`).
    if let Some(said) = local_api::lanes_beyond(limits) {
        out.progress("loading", said).await?;
    }
    out.emit(json!({
        "event": "serving",
        "listen": server.listen.to_string(),
        "key_file": key_file,
        "context_tokens": limits.context_tokens,
        "prefill_chunk": limits.prefill_chunk,
        "prefill_chunks": limits.prefill_chunks,
    }))
    .await?;
    enum End {
        Stop,
        Eof,
        Fatal(i32, String),
    }
    let end = loop {
        tokio::select! {
            cmd = rx.recv() => match control(cmd) {
                Step::Stop => break End::Stop,
                Step::Eof => break End::Eof,
                _ => {}
            },
            changed = fatal.changed() => {
                if changed.is_err() {
                    break End::Eof;
                }
                if let Some((code, reason)) = fatal.borrow_and_update().clone() {
                    break End::Fatal(code, reason);
                }
            }
        }
    };
    server.stop().await;
    match end {
        End::Stop => Ok(out.stopped().await),
        End::Eof => Err(EXIT_PROTOCOL),
        End::Fatal(code, reason) => Ok(out.refused(code, reason, None).await),
    }
}

/// What following the TD's load came to.
enum Load {
    Ready(local_api::Limits),
    Failed(i32, String),
    Stop,
    Eof,
}

/// A TD that says `failed`: its code (72 when it gives none) and detail.
fn load_failed(s: remote_verify::ReadyStatus) -> Load {
    Load::Failed(
        s.code.unwrap_or(72),
        format!("the TD failed to load: {}", s.detail.unwrap_or_default()),
    )
}

/// The TD loading the model whose key it took: `/v2/ready` every
/// `poll_interval`, within `load_timeout`, `stop` honoured.
async fn follow_load(rx: &mut mpsc::Receiver<Cmd>, client: &TdClient, env: &Env) -> Load {
    let load_started = tokio::time::Instant::now();
    loop {
        if load_started.elapsed() > env.load_timeout {
            return Load::Failed(
                72,
                format!(
                    "the TD did not become ready within {} s",
                    env.load_timeout.as_secs()
                ),
            );
        }
        let step = tokio::select! {
            cmd = rx.recv() => control(cmd),
            r = client.ready() => match r {
                Ok(s) if s.ready => return Load::Ready(local_api::Limits {
                    context_tokens: s.context_tokens,
                    max_completion_tokens: s.max_completion_tokens,
                    streaming: s.streaming,
                    prefill_chunk: s.prefill_chunk,
                    prefill_chunks: s.prefill_chunks,
                    lanes: s.lanes,
                }),
                Ok(s) if s.state == "failed" => return load_failed(s),
                Ok(s) => Step::Retry(format!("state {}", s.state)),
                Err(e) => Step::Retry(e),
            },
        };
        match step {
            Step::Retry(_) => tokio::time::sleep(env.poll_interval).await,
            Step::Got(()) | Step::Ignore => {}
            Step::Stop => return Load::Stop,
            Step::Eof => return Load::Eof,
        }
    }
}

/// `--owner-key-from-client`, the local API open: the TD awaits the key
/// the model owner's SDK posts through it (`posts`), with no deadline of
/// the relay's own but the session's (the TD's own freshness rule ends a
/// late release). `/v2/ready` every `poll_interval`, `stop` honoured; a TD
/// that fails without taking a key, a session the local API ended
/// (`fatal`: the TD lost on a carried exchange), a `/v2/ready` that fails
/// for [`READY_FAILING_POLLS`] polls' time in a row, or the session
/// expiring with no key taken ends it (the local API takes no new request
/// from [`local_api::EXPIRY_GUARD_SECS`] before `expires_at_unix`: no
/// release can come). Past that guard the relay closes admissions
/// ([`LocalState::close_owner_release`], one lock with each admission),
/// then waits for the posts admitted before the close only, each one
/// bounded by the TD client's timeouts: a post admitted before the close
/// is followed to its answer, one after it gets the 503 of the expiry, and
/// once the relay has stopped the local API, a refused connection. The key
/// taken by one of them: the load is followed; none: the end above. From
/// the close on, that decision reads no clock: one stepped back neither
/// reopens admissions nor keeps the relay past the posts counted.
/// Once the TD took the key (a carried 202, or the TD loading with no post
/// on its way back): `loading` and [`follow_load`], as after the relay's
/// own release.
async fn follow_owner_release<W: AsyncWrite + Unpin>(
    rx: &mut mpsc::Receiver<Cmd>,
    fatal: &mut tokio::sync::watch::Receiver<Option<(i32, String)>>,
    posts: &mut tokio::sync::watch::Receiver<local_api::OwnerRelease>,
    state: &LocalState,
    env: &Env,
    out: &mut Out<'_, W>,
) -> Result<Load, i32> {
    let client = &state.session.client;
    let expires_at_unix = state.session.expires_at_unix;
    let failing_for = env.poll_interval * READY_FAILING_POLLS;
    let mut failing_since: Option<tokio::time::Instant> = None;
    // The clock's reading when the relay closed admissions: from then on,
    // the clock is not read again here, so a clock stepped back cannot
    // keep the relay waiting once the posts counted ended.
    let mut closed_at: Option<u64> = None;
    loop {
        // Past the guard: admissions close, and the posts admitted before
        // are drained, each one's end a change of `posts` that brings the
        // relay back here. Then the key taken, or the end.
        if closed_at.is_none() {
            let now = (env.clock)();
            if now.saturating_add(local_api::EXPIRY_GUARD_SECS) >= expires_at_unix {
                closed_at = Some(now);
            }
        }
        if let Some(now) = closed_at {
            let at = state.close_owner_release();
            if at.taken {
                break;
            }
            if at.in_flight == 0 {
                return Ok(Load::Failed(
                    local_api::LOST_BEFORE_READY,
                    format!(
                        "the session expired before the model owner's release: it expires at \
                         {expires_at_unix} (unix), and the local API takes no request in its \
                         last {} s (now {now})",
                        local_api::EXPIRY_GUARD_SECS
                    ),
                ));
            }
            // Posts admitted before the close: drained below, none after.
        }
        let step = tokio::select! {
            cmd = rx.recv() => control(cmd),
            changed = fatal.changed() => {
                if changed.is_err() {
                    return Ok(Load::Eof);
                }
                match fatal.borrow_and_update().clone() {
                    Some((code, reason)) => return Ok(Load::Failed(code, reason)),
                    None => Step::Ignore,
                }
            }
            changed = posts.changed() => {
                if changed.is_err() {
                    return Ok(Load::Eof);
                }
                if posts.borrow_and_update().taken {
                    Step::Got(())
                } else {
                    Step::Ignore
                }
            }
            r = client.ready() => {
                if r.is_ok() {
                    failing_since = None;
                }
                match r {
                    // A post on its way back ends in a 202 or in `fatal`.
                    Ok(s) if s.ready || s.state == "loading" => {
                        let carried = *posts.borrow();
                        if carried.in_flight > 0 && !carried.taken {
                            Step::Retry("a post of the key is not answered yet".into())
                        } else {
                            Step::Got(())
                        }
                    }
                    Ok(s) if s.state == "failed" => {
                        // A load that failed after a 202 is reported after
                        // `loading`; a post still on its way back may be one.
                        let carried = *posts.borrow();
                        if carried.taken {
                            Step::Got(())
                        } else if carried.in_flight > 0 {
                            Step::Retry("a post of the key is not answered yet".into())
                        } else {
                            return Ok(load_failed(s));
                        }
                    }
                    Ok(s) => Step::Retry(format!("state {}", s.state)),
                    Err(e) => {
                        let since = *failing_since.get_or_insert_with(tokio::time::Instant::now);
                        if since.elapsed() >= failing_for {
                            return Ok(Load::Failed(
                                local_api::LOST_BEFORE_READY,
                                format!(
                                    "the TD's /v2/ready failed for {} s while it awaited the owner's key: {e}",
                                    failing_for.as_secs()
                                ),
                            ));
                        }
                        Step::Retry(e)
                    }
                }
            }
        };
        match step {
            Step::Got(()) => break,
            Step::Retry(_) => tokio::time::sleep(env.poll_interval).await,
            Step::Ignore => {}
            Step::Stop => return Ok(Load::Stop),
            Step::Eof => return Ok(Load::Eof),
        }
    }
    // The TD loading after a post the local API saw lost: that session
    // ended.
    let lost = fatal.borrow_and_update().clone();
    if let Some((code, reason)) = lost {
        return Ok(Load::Failed(code, reason));
    }
    out.progress("loading", LOADING.into()).await?;
    Ok(follow_load(rx, client, env).await)
}

/// While the TD awaits the owner's key: `/v2/ready` failing in a row for
/// this many polls' time (a minute at the relay's 3 s poll) ends the
/// session. A failure is no answer, or any answer but a 2xx whose body
/// reads as a ready status (`TdClient::ready`): a 500, a 503 `busy`, a
/// body that does not parse. A TD that answers a state is followed until
/// the session expires.
const READY_FAILING_POLLS: u32 = 20;

fn control_or_connect(cmd: Option<Cmd>) -> Result<(String, u64), Step<()>> {
    match cmd {
        Some(Cmd::Connect {
            endpoint,
            boot_deadline_unix,
        }) => Ok((endpoint, boot_deadline_unix)),
        other => Err(control(other)),
    }
}

impl<T> Step<T> {
    fn map<U>(self, f: impl FnOnce(T) -> U) -> Step<U> {
        match self {
            Step::Got(t) => Step::Got(f(t)),
            Step::Retry(s) => Step::Retry(s),
            Step::Ignore => Step::Ignore,
            Step::Stop => Step::Stop,
            Step::Eof => Step::Eof,
        }
    }
}

/// The refused document, kept for review: public data only (the quote, the
/// log, the tokens, the config), 0600 in a 0700 directory. `None` when it
/// could not be written; the refusal stands either way.
pub fn save_evidence(
    dir: &Path,
    now: u64,
    doc: &Document,
    refusal: &Refusal,
    config: &Loaded,
) -> Option<PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .ok()?;
    }
    #[cfg(not(unix))]
    std::fs::create_dir_all(dir).ok()?;
    let body = serde_json::to_vec_pretty(&json!({
        "schema": "x0ne-engine/refused-evidence/v1",
        "at_unix": now,
        "refusal": refusal,
        "config_b64": b64(&config.bytes),
        "document": doc,
    }))
    .ok()?;
    let stamp = remote_verify::file_stamp(now);
    for n in 0..100u32 {
        let name = if n == 0 {
            format!("refused-{stamp}.json")
        } else {
            format!("refused-{stamp}-{n}.json")
        };
        let path = dir.join(name);
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&path) {
            Ok(mut f) => {
                use std::io::Write as _;
                return f.write_all(&body).ok().map(|_| path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(_) => return None,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A control line that is ignored (a bad line, a second connect) while a
    /// step is running neither ends that step nor passes for its success: the
    /// step runs once, to its own result.
    #[tokio::test]
    async fn an_ignored_command_neither_ends_nor_restarts_a_running_step() {
        let (tx, mut rx) = mpsc::channel::<Cmd>(8);
        tx.send(Cmd::Bad("not JSON".into())).await.unwrap();
        tx.send(Cmd::Connect {
            endpoint: "h:1".into(),
            boot_deadline_unix: 0,
        })
        .await
        .unwrap();
        let started = std::sync::atomic::AtomicUsize::new(0);
        let (go, wait) = tokio::sync::oneshot::channel::<()>();
        let work = async {
            started.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            wait.await.unwrap();
            7
        };
        let release = async {
            // Both commands are read before the step may end.
            while tx.capacity() < 8 {
                tokio::task::yield_now().await;
            }
            go.send(()).unwrap();
        };
        let (step, ()) = tokio::join!(through_control(&mut rx, work), release);
        assert!(
            matches!(step, Step::Got(7)),
            "the step did not run to its result"
        );
        assert_eq!(started.load(std::sync::atomic::Ordering::SeqCst), 1);
        // A stop still ends it.
        tx.send(Cmd::Stop).await.unwrap();
        let never = std::future::pending::<()>();
        assert!(matches!(through_control(&mut rx, never).await, Step::Stop));
    }

    /// A refusal reason carries text the TD chose (an attested key, an error
    /// body): written to a terminal raw, an escape sequence in it would run.
    #[tokio::test]
    async fn a_refusal_reason_reaches_no_one_with_control_characters() {
        let mut buf: Vec<u8> = Vec::new();
        let mut out = Out {
            w: &mut buf,
            color: false,
            quiet: true,
        };
        let reason = "the TD attested TLS key \x1b]0;owned\x07\x1b[2J but".to_string();
        assert_eq!(out.refused(88, reason, None).await, 88);
        out.progress("verify", "a\x1b[31mb".into()).await.unwrap();
        for line in String::from_utf8(buf).unwrap().lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            for key in ["reason", "detail"] {
                if let Some(text) = v[key].as_str() {
                    assert!(!text.chars().any(char::is_control), "{key}: {text:?}");
                }
            }
        }
    }

    #[test]
    fn commands_are_parsed_strictly() {
        assert_eq!(
            parse_cmd(
                r#"{"v":1,"cmd":"connect","endpoint":"203.0.113.7:443","boot_deadline_unix":5}"#
            ),
            Cmd::Connect {
                endpoint: "203.0.113.7:443".into(),
                boot_deadline_unix: 5
            }
        );
        assert_eq!(parse_cmd(r#"{"v":1,"cmd":"stop"}"#), Cmd::Stop);
        assert!(matches!(parse_cmd(r#"{"v":2,"cmd":"stop"}"#), Cmd::Bad(_)));
        assert!(matches!(
            parse_cmd(r#"{"v":1,"cmd":"connect","endpoint":"x"}"#),
            Cmd::Bad(_)
        ));
        assert!(matches!(
            parse_cmd(r#"{"v":1,"cmd":"connect","boot_deadline_unix":1}"#),
            Cmd::Bad(_)
        ));
        assert!(matches!(parse_cmd("nope"), Cmd::Bad(_)));
        assert!(matches!(
            parse_cmd(r#"{"v":1,"cmd":"delete"}"#),
            Cmd::Bad(_)
        ));
    }

    #[test]
    fn the_evidence_file_is_private_and_never_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let config = CloudConfig::new(
            "qwen3:0.6b",
            [1; 32],
            [2; 32],
            4_000_000_000,
            "cpu",
            443,
            64,
        )
        .to_loaded()
        .unwrap();
        let doc: Document = serde_json::from_value(serde_json::json!({
            "schema": "x", "config_b64": "",
            "binding": {"context":"","session_nonce_hex":"","session_pubkey_hex":"","tls_spki_sha256_hex":"","config_sha256_hex":""},
            "tdx": {"quote_b64":"","ccel_b64":""}, "gpu": [], "nras": {"overall_token":"","jwks":{}},
            "model": {"name":"","digest_hex":"","files":[]},
            "server": {"version":"","attested_at_unix":0,"verdict":{},"live_tcb":["",""]}
        }))
        .unwrap();
        let refusal = Refusal {
            code: 65,
            reason: "test".into(),
        };
        let a = save_evidence(dir.path(), 1_760_303_100, &doc, &refusal, &config).unwrap();
        let b = save_evidence(dir.path(), 1_760_303_100, &doc, &refusal, &config).unwrap();
        assert_ne!(a, b);
        assert!(a
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("refused-2025-10-12T21-05Z"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&a).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(&a).unwrap()).unwrap();
        assert_eq!(saved["refusal"]["code"], 65);
    }
}
