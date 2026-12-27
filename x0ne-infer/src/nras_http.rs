//! The two HTTP calls to NRAS — POST the evidence, GET the JWKS.
//!
//! Thin on purpose: everything decidable without a network lives in
//! `nras_client` (payload shape, answer splitting) and `nras` (token
//! verification). This module only moves bytes, with the URL injectable so
//! the tests talk to a local mock and real hardware talks to
//! `https://nras.attestation.nvidia.com`. A non-2xx answer is refused with
//! the status and the first bytes of the body — NRAS's words, attributed to
//! NRAS, never mistaken for a verification verdict of ours. Each call leaves
//! as its [`Egress`] says: direct, or through a Unix socket.

use crate::nras_client::{split_attest_response, AttestRequest};

const BODY_EXCERPT: usize = 500;

/// A key file is one line; anything bigger is not one.
pub const KEY_FILE_CAP: u64 = 4096;
/// The longest key taken; an NGC key is about 70 characters.
pub const MAX_KEY_BYTES: usize = 1024;
/// The shortest key taken: [`NrasKey::redact`] replaces each copy of the key,
/// and a key of 1 to 3 characters masked ordinary text (review of 2026-10-30).
pub const MIN_KEY_BYTES: usize = 16;

/// NRAS refused the key it was sent (401 or 403): a cause of its own, which
/// the next call with the same key meets again (`attest_v2`, exit 103).
/// Through a Unix socket ([`Egress::Socket`]) a 401 or 403 is this refusal
/// whether or not a key is given here. A key given here is still sent, as a
/// Bearer: the command line never gives a key together with a socket.
#[derive(Debug)]
pub struct KeyRefused(pub String);

impl std::fmt::Display for KeyRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for KeyRefused {}

/// A call through the egress socket ([`Egress::Socket`]) that connected
/// nowhere: nothing listens on the socket's path (ECONNREFUSED), or nothing
/// is there (ENOENT). A cause of its own (`attest_v2`, exit 107). A reset
/// after the connection, an answer of the process on the socket and any
/// failure of the direct path are not this.
#[derive(Debug)]
pub struct EgressDown(pub String);

impl std::fmt::Display for EgressDown {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EgressDown {}

/// An NVIDIA API key for NRAS. Its Debug says a key is there, never which.
#[derive(Clone)]
pub struct NrasKey(std::sync::Arc<zeroize::Zeroizing<String>>);

impl std::fmt::Debug for NrasKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NrasKey(not printed)")
    }
}

/// What the key is replaced with, in a text or in bytes.
const REDACTED: &str = "(key not printed)";

impl NrasKey {
    /// One token of [`MIN_KEY_BYTES`] to [`MAX_KEY_BYTES`] visible ASCII
    /// characters, one trailing newline allowed.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let token = bytes
            .strip_suffix(b"\r\n")
            .or_else(|| bytes.strip_suffix(b"\n"))
            .unwrap_or(bytes);
        if token.is_empty() {
            return Err("the key is empty".into());
        }
        if token.len() < MIN_KEY_BYTES {
            return Err(format!(
                "the key is shorter than {MIN_KEY_BYTES} characters"
            ));
        }
        if token.len() > MAX_KEY_BYTES {
            return Err(format!("the key is longer than {MAX_KEY_BYTES} bytes"));
        }
        if !token.iter().all(|b| (0x21..=0x7e).contains(b)) {
            return Err(
                "the key is not one token of visible ASCII (no space or control character, \
                 one final newline at most)"
                    .into(),
            );
        }
        // Checked ASCII above: the conversion cannot fail.
        let text = String::from_utf8(token.to_vec()).map_err(|_| "not ASCII".to_string())?;
        Ok(Self(std::sync::Arc::new(zeroize::Zeroizing::new(text))))
    }

    /// `--nras-key-file`: a regular file, not a link, of at most
    /// [`KEY_FILE_CAP`] bytes. Errors name the path, never the content.
    pub fn read(path: &std::path::Path) -> Result<Self, String> {
        let shown = path.display().to_string();
        let named = |m: String| {
            if m.contains(&shown) {
                m
            } else {
                format!("{shown}: {m}")
            }
        };
        let bytes = zeroize::Zeroizing::new(
            crate::fsread::read_capped(path, KEY_FILE_CAP).map_err(|e| named(e.to_string()))?,
        );
        Self::parse(&bytes).map_err(named)
    }

    /// `text` with the key, wherever it appears, replaced.
    pub fn redact(&self, text: &str) -> String {
        text.replace(self.0.as_str(), REDACTED)
    }

    /// `bytes` with the key, wherever its bytes appear, replaced as
    /// [`NrasKey::redact`] replaces it in a text; every other byte is left as
    /// it was, UTF-8 or not. The key is never empty (`parse`).
    pub(crate) fn redact_bytes(&self, bytes: &[u8]) -> Vec<u8> {
        let key = self.0.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        let mut rest = bytes;
        while let Some(at) = rest.windows(key.len()).position(|window| window == key) {
            out.extend_from_slice(&rest[..at]);
            out.extend_from_slice(REDACTED.as_bytes());
            rest = &rest[at + key.len()..];
        }
        out.extend_from_slice(rest);
        out
    }

    /// `request` with the key as `Authorization: Bearer`. `bearer_auth`
    /// marks the header sensitive: reqwest's Debug hides it.
    pub(crate) fn bearer(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        request.bearer_auth(self.0.as_str())
    }
}

/// Every answer here, read as it arrives. The PCS answers kept under
/// `tests/pcs_live` are 6 KB at most (2026-10-24).
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

async fn read_body(resp: reqwest::Response, what: &str) -> anyhow::Result<Vec<u8>> {
    crate::http_body::read_capped(resp, MAX_BODY_BYTES)
        .await
        .map_err(|e| anyhow::anyhow!("{what} body: {e}"))
}

/// How the attestation calls (NRAS, Intel PCS and the root CA's CRL) leave
/// the process.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Egress {
    /// Each call dials the host its URL names.
    #[default]
    Direct,
    /// Each call goes to the process listening on this Unix socket, whatever
    /// host its URL names: no name is resolved and no TCP connection is
    /// opened from here. No proxy of the environment applies, and a redirect
    /// is an answer, never followed.
    Socket(std::sync::Arc<std::path::Path>),
}

impl Egress {
    /// The calls through the Unix socket at `path`.
    pub fn socket(path: impl Into<std::path::PathBuf>) -> Self {
        Self::Socket(path.into().into())
    }

    /// Whether the calls go through a Unix socket.
    pub fn is_socket(&self) -> bool {
        matches!(self, Self::Socket(_))
    }
}

// The attestation calls' URLs through a Unix socket (`Egress::Socket`): the
// host is never resolved, and the path names the upstream call.

/// NRAS's attest call.
pub const EGRESS_NRAS_ATTEST_URL: &str = "http://x0ne-egress/nras/attest";
/// NRAS's JWKS.
pub const EGRESS_NRAS_JWKS_URL: &str = "http://x0ne-egress/nras/jwks";
/// Intel PCS: tcbInfo, the QE identity and the PCK CRL under it.
pub const EGRESS_PCS_URL: &str = "http://x0ne-egress/pcs";
/// The CRL of Intel's root CA.
pub const EGRESS_ROOT_CRL_URL: &str = "http://x0ne-egress/intel/root-crl";

/// Every call's client, 30 s per call. Through a Unix socket every
/// connection goes to the socket, no proxy of the environment applies (its
/// credentials would reach the process on the socket), and a redirect is
/// not followed.
fn client(egress: &Egress) -> anyhow::Result<reqwest::Client> {
    let builder = reqwest::Client::builder().timeout(std::time::Duration::from_secs(30));
    let builder = match egress {
        Egress::Direct => builder,
        Egress::Socket(path) => builder
            .unix_socket(path.clone())
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none()),
    };
    Ok(builder.build()?)
}

/// The error of the call `method` `url` that got no answer: [`EgressDown`]
/// when it went to the egress socket and `e`'s causes hold an I/O error of
/// kind ConnectionRefused or NotFound, its words otherwise.
fn unanswered(method: &str, url: &str, e: &reqwest::Error, egress: &Egress) -> anyhow::Error {
    let said = format!("{method} {url}: {e}");
    let Egress::Socket(path) = egress else {
        return anyhow::anyhow!(said);
    };
    let nowhere = std::iter::successors(Some(e as &(dyn std::error::Error + 'static)), |c| {
        c.source()
    })
    .filter_map(|c| c.downcast_ref::<std::io::Error>())
    .find(|io| {
        matches!(
            io.kind(),
            std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::NotFound
        )
    });
    match nowhere {
        Some(io) => anyhow::Error::new(EgressDown(format!(
            "{said}: the egress socket {} accepts no connection: {io}",
            path.display()
        ))),
        None => anyhow::anyhow!(said),
    }
}

/// The URL's host is a loopback address, written as one: no name is resolved.
pub(crate) fn on_loopback(url: &reqwest::Url) -> bool {
    url.host_str()
        .map(|h| h.trim_start_matches('[').trim_end_matches(']'))
        .and_then(|h| h.parse::<std::net::IpAddr>().ok())
        .is_some_and(|ip| ip.is_loopback())
}

/// Whether a key may be sent to `url`: https, or plain http to a loopback
/// address.
fn takes_a_key(url: &str) -> bool {
    reqwest::Url::parse(url).is_ok_and(|u| match u.scheme() {
        "https" => true,
        "http" => on_loopback(&u),
        _ => false,
    })
}

/// POST the attest request; return (overall JWT, per-GPU JWTs). A direct call
/// with a key goes over https, or to a loopback address: any other is refused
/// before anything is sent.
pub async fn attest_gpu(
    url: &str,
    req: &AttestRequest,
    key: Option<&NrasKey>,
    egress: &Egress,
) -> anyhow::Result<(String, Vec<(String, String)>)> {
    if key.is_some() && !egress.is_socket() && !takes_a_key(url) {
        anyhow::bail!("NRAS's URL is not https: an NVIDIA key is not sent to it");
    }
    let mut post = client(egress)?.post(url).json(req);
    if let Some(key) = key {
        post = key.bearer(post);
    }
    let resp = post
        .send()
        .await
        .map_err(|e| unanswered("POST", url, &e, egress))?;
    let status = resp.status();
    let body = String::from_utf8_lossy(&read_body(resp, "NRAS").await?).into_owned();
    if !status.is_success() {
        // Redacted whole, then cut: a cut key would leave its prefix.
        let body = key.map_or(body.clone(), |k| k.redact(&body));
        let said = format!(
            "NRAS answered {status}: {}",
            body.chars().take(BODY_EXCERPT).collect::<String>()
        );
        if matches!(status.as_u16(), 401 | 403) && (key.is_some() || egress.is_socket()) {
            return Err(anyhow::Error::new(KeyRefused(said)));
        }
        anyhow::bail!(said);
    }
    let value: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| anyhow::anyhow!("NRAS 2xx but not JSON: {e}"))?;
    split_attest_response(&value)
}

/// GET the JWKS the token will be verified against. An empty key set is
/// refused here: `verify_nras_token` would refuse it too, but with a message
/// about the token, when the problem is the key fetch.
pub async fn fetch_jwks(url: &str, egress: &Egress) -> anyhow::Result<serde_json::Value> {
    let resp = client(egress)?
        .get(url)
        .send()
        .await
        .map_err(|e| unanswered("GET", url, &e, egress))?;
    let status = resp.status();
    if !status.is_success() {
        anyhow::bail!("JWKS endpoint answered {status}");
    }
    let jwks: serde_json::Value = serde_json::from_slice(&read_body(resp, "JWKS").await?)
        .map_err(|e| anyhow::anyhow!("JWKS is not JSON: {e}"))?;
    match jwks.get("keys").and_then(|k| k.as_array()) {
        Some(keys) if !keys.is_empty() => Ok(jwks),
        Some(_) => anyhow::bail!("JWKS has zero keys"),
        None => anyhow::bail!("JWKS has no \"keys\" array"),
    }
}

/// GET one piece of Intel PCS collateral: the JSON body plus the issuer
/// chain that PCS returns URL-encoded in a response header
/// (`TCB-Info-Issuer-Chain` for tcbInfo, `SGX-Enclave-Identity-Issuer-Chain`
/// for the QE identity — both accepted here, by name).
pub async fn fetch_pcs_collateral(url: &str, egress: &Egress) -> anyhow::Result<(String, String)> {
    let resp = client(egress)?
        .get(url)
        .send()
        .await
        .map_err(|e| unanswered("GET", url, &e, egress))?;
    let status = resp.status();
    if !status.is_success() {
        anyhow::bail!("PCS answered {status} for {url}");
    }
    let chain_encoded = ["TCB-Info-Issuer-Chain", "SGX-Enclave-Identity-Issuer-Chain"]
        .iter()
        .find_map(|h| resp.headers().get(*h))
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .ok_or_else(|| anyhow::anyhow!("PCS answer carries no issuer-chain header"))?;
    let chain = percent_decode(&chain_encoded)
        .ok_or_else(|| anyhow::anyhow!("issuer-chain header is not valid percent-encoding"))?;
    let body = String::from_utf8(read_body(resp, "PCS").await?)
        .map_err(|_| anyhow::anyhow!("PCS body is not UTF-8"))?;
    Ok((body, chain))
}

/// GET Intel's PCK CRL (DER), at most 4 MiB.
pub async fn fetch_pcs_der(url: &str, egress: &Egress) -> anyhow::Result<Vec<u8>> {
    let resp = client(egress)?
        .get(url)
        .send()
        .await
        .map_err(|e| unanswered("GET", url, &e, egress))?;
    let status = resp.status();
    if !status.is_success() {
        anyhow::bail!("PCS answered {status} for {url}");
    }
    read_body(resp, "PCS").await
}

/// Strict percent-decoding: a lone or malformed escape is a refusal, not a
/// passthrough — this decodes certificate PEM, where silent garbage would
/// surface later as an inexplicable chain failure.
fn percent_decode(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = s.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nras_client::NRAS_URL;
    use axum::routing::{get, post};

    /// A local mock speaking NRAS's unified-EAT shape. This tests OUR
    /// transport (serialization, status handling, splitting) — the real
    /// NRAS answer is only ever exercised on real hardware.
    async fn serve(router: axum::Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn a_unified_eat_answer_is_split_into_overall_and_per_gpu() {
        let base = serve(axum::Router::new().route(
            "/v4/attest/gpu",
            post(|body: axum::Json<serde_json::Value>| async move {
                // The mock checks what NRAS would check first: our shape.
                assert_eq!(body["arch"], "HOPPER");
                assert_eq!(body["nonce"].as_str().unwrap().len(), 64);
                assert_eq!(body["claims_version"], "4.0");
                axum::Json(serde_json::json!([
                    ["JWT", "overall.jwt.here"],
                    {"GPU-0": "gpu0.jwt.here"}
                ]))
            }),
        ))
        .await;
        let req = crate::nras_client::build_attest_request(
            &"ab".repeat(32),
            vec![crate::nras_client::GpuEvidence {
                evidence: "ZXY=".into(),
                certificate: "Y2M=".into(),
            }],
            "HOPPER",
        )
        .unwrap();
        let (overall, per_gpu) = attest_gpu(
            &format!("{base}/v4/attest/gpu"),
            &req,
            None,
            &Egress::Direct,
        )
        .await
        .unwrap();
        assert_eq!(overall, "overall.jwt.here");
        assert_eq!(per_gpu, vec![("GPU-0".into(), "gpu0.jwt.here".into())]);
    }

    /// A non-2xx from NRAS is a refusal that carries NRAS's status and words.
    /// A failure here would let a 4xx flow onward as if it were evidence.
    #[tokio::test]
    async fn a_nras_error_status_is_refused_with_its_words() {
        let base = serve(axum::Router::new().route(
            "/v4/attest/gpu",
            post(|| async { (axum::http::StatusCode::UNPROCESSABLE_ENTITY, "bad evidence") }),
        ))
        .await;
        let req = crate::nras_client::build_attest_request(
            &"ab".repeat(32),
            vec![crate::nras_client::GpuEvidence {
                evidence: "eA==".into(),
                certificate: "eA==".into(),
            }],
            "HOPPER",
        )
        .unwrap();
        let err = attest_gpu(
            &format!("{base}/v4/attest/gpu"),
            &req,
            None,
            &Egress::Direct,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("422"), "{err}");
        assert!(err.contains("bad evidence"), "{err}");
    }

    /// The PCS fetch returns body AND the URL-decoded issuer chain from the
    /// header — either header name; no header is a refusal (a collateral
    /// with no chain can never verify, better refused with the true cause).
    #[tokio::test]
    async fn pcs_collateral_comes_back_with_its_decoded_issuer_chain() {
        let base = serve(
            axum::Router::new()
                .route(
                    "/tcb",
                    get(|| async {
                        (
                            [(
                                "TCB-Info-Issuer-Chain",
                                "-----BEGIN%20CERTIFICATE-----%0Aabc%0A-----END%20CERTIFICATE-----",
                            )],
                            "{\"tcbInfo\":{}}",
                        )
                    }),
                )
                .route("/bare", get(|| async { "{}" })),
        )
        .await;
        let (body, chain) = fetch_pcs_collateral(&format!("{base}/tcb"), &Egress::Direct)
            .await
            .unwrap();
        assert_eq!(body, "{\"tcbInfo\":{}}");
        assert!(
            chain.starts_with("-----BEGIN CERTIFICATE-----\nabc"),
            "{chain}"
        );
        let err = fetch_pcs_collateral(&format!("{base}/bare"), &Egress::Direct)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("no issuer-chain header"), "{err}");
    }

    /// An empty or absent key set is refused at fetch time, named as a JWKS
    /// problem — not later, misattributed to the token.
    #[tokio::test]
    async fn an_empty_jwks_is_refused_at_fetch_time() {
        let base = serve(
            axum::Router::new()
                .route(
                    "/empty",
                    get(|| async { axum::Json(serde_json::json!({"keys": []})) }),
                )
                .route(
                    "/absent",
                    get(|| async { axum::Json(serde_json::json!({"nope": 1})) }),
                )
                .route(
                    "/good",
                    get(|| async { axum::Json(serde_json::json!({"keys": [{"kty": "EC"}]})) }),
                ),
        )
        .await;
        assert!(fetch_jwks(&format!("{base}/empty"), &Egress::Direct)
            .await
            .unwrap_err()
            .to_string()
            .contains("zero keys"));
        assert!(fetch_jwks(&format!("{base}/absent"), &Egress::Direct)
            .await
            .unwrap_err()
            .to_string()
            .contains("no \"keys\""));
        assert!(fetch_jwks(&format!("{base}/good"), &Egress::Direct)
            .await
            .is_ok());
    }

    /// Shaped like an NGC key (`nvapi-` and 64 characters); a canary.
    const KEY: &str = "nvapi-CANARY0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKL_-xyz";

    fn one_gpu_request() -> AttestRequest {
        crate::nras_client::build_attest_request(
            &"ab".repeat(32),
            vec![crate::nras_client::GpuEvidence {
                evidence: "ZXY=".into(),
                certificate: "Y2M=".into(),
            }],
            "HOPPER",
        )
        .unwrap()
    }

    /// A NRAS that requires a key, as NVIDIA says it will: the Authorization
    /// header of each attest call is recorded; the right Bearer is answered,
    /// anything else is 401 with NRAS's words, which repeat the header.
    async fn nras_requiring(seen: std::sync::Arc<std::sync::Mutex<Vec<Option<String>>>>) -> String {
        serve(axum::Router::new().route(
            "/v4/attest/gpu",
            post(move |headers: axum::http::HeaderMap| async move {
                let auth = headers
                    .get(axum::http::header::AUTHORIZATION)
                    .map(|v| v.to_str().unwrap().to_string());
                seen.lock().unwrap().push(auth.clone());
                if auth.as_deref() == Some(format!("Bearer {KEY}").as_str()) {
                    axum::Json(serde_json::json!([["JWT", "o.j.t"], {"GPU-0": "g.j.t"}]))
                        .into_response()
                } else {
                    let words = format!("invalid API key: {auth:?}; expected {KEY}");
                    (axum::http::StatusCode::UNAUTHORIZED, words).into_response()
                }
            }),
        ))
        .await
    }

    use axum::response::IntoResponse as _;

    /// The key goes as `Authorization: Bearer <key>` on the attest call when
    /// one is given, and no Authorization header goes without one.
    #[tokio::test]
    async fn the_key_is_a_bearer_on_the_attest_call_when_given() {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let base = nras_requiring(seen.clone()).await;
        let key = NrasKey::parse(KEY.as_bytes()).unwrap();
        let url = format!("{base}/v4/attest/gpu");
        let (overall, per_gpu) = attest_gpu(&url, &one_gpu_request(), Some(&key), &Egress::Direct)
            .await
            .unwrap();
        assert_eq!(overall, "o.j.t");
        assert_eq!(per_gpu, vec![("GPU-0".into(), "g.j.t".into())]);
        let err = attest_gpu(&url, &one_gpu_request(), None, &Egress::Direct)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("401"), "{err:#}");
        assert_eq!(
            *seen.lock().unwrap(),
            vec![Some(format!("Bearer {KEY}")), None]
        );
    }

    /// SECURITY: a key goes over https, or to a loopback address written as
    /// one; to any other address nothing is sent, not even the evidence.
    /// Without a key the call is the one of before. A failure is a key read
    /// by whoever is on the path.
    #[tokio::test]
    async fn a_key_is_not_sent_over_plain_http() {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let base = nras_requiring(seen.clone()).await;
        let key = NrasKey::parse(KEY.as_bytes()).unwrap();
        let port = base.rsplit(':').next().unwrap();
        let named = format!("http://localhost:{port}/v4/attest/gpu");
        let err = attest_gpu(&named, &one_gpu_request(), Some(&key), &Egress::Direct)
            .await
            .unwrap_err();
        let text = format!("{err:?}");
        assert!(text.contains("not https"), "{text}");
        assert!(!text.contains("nvapi-"), "{text}");
        assert_eq!(*seen.lock().unwrap(), vec![], "nothing reached the server");

        let err = attest_gpu(&named, &one_gpu_request(), None, &Egress::Direct)
            .await
            .unwrap_err();
        assert!(format!("{err:#}").contains("401"), "{err:#}");
        assert_eq!(*seen.lock().unwrap(), vec![None]);
    }

    #[test]
    fn a_key_goes_over_https_or_to_a_loopback_address() {
        for url in [
            NRAS_URL,
            "https://nras.example/v4/attest/gpu",
            "http://127.0.0.1:8080/v4/attest/gpu",
            "http://[::1]:8080/v4/attest/gpu",
        ] {
            assert!(takes_a_key(url), "{url}");
        }
        for url in [
            "http://nras.attestation.nvidia.com/v4/attest/gpu",
            "http://localhost:8080/v4/attest/gpu",
            "http://127.0.0.1.nras.example/v4/attest/gpu",
            "http://127.0.0.1@nras.example/v4/attest/gpu",
            "http://192.0.2.1/v4/attest/gpu",
            "http://[fd00::1]/v4/attest/gpu",
            "ftp://127.0.0.1/v4/attest/gpu",
            "nras.attestation.nvidia.com",
            "",
        ] {
            assert!(!takes_a_key(url), "{url}");
        }
    }

    /// A refusal carries NRAS's status and words, never the key, even when
    /// NRAS repeats it, in any of the error's forms.
    #[tokio::test]
    async fn a_refusal_that_repeats_the_key_is_said_without_it() {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let base = nras_requiring(seen).await;
        let wrong = NrasKey::parse(b"nvapi-WRONG0123456789").unwrap();
        let url = format!("{base}/v4/attest/gpu");
        let err = attest_gpu(&url, &one_gpu_request(), Some(&wrong), &Egress::Direct)
            .await
            .unwrap_err();
        for text in [err.to_string(), format!("{err:#}"), format!("{err:?}")] {
            assert!(
                text.contains("401") && text.contains("invalid API key"),
                "{text}"
            );
            assert!(!text.contains("nvapi-WRONG"), "{text}");
            assert!(err.downcast_ref::<KeyRefused>().is_some(), "{text}");
        }
        // The server's own copy of the right key is NRAS's words, not ours.
        let key = NrasKey::parse(KEY.as_bytes()).unwrap();
        assert_eq!(
            key.redact(&format!("a{KEY}b{KEY}")),
            "a(key not printed)b(key not printed)"
        );
    }

    /// The key's bytes are replaced wherever they appear, at either end and
    /// back to back, as `redact` does in a text; every other byte, a part of
    /// the key and bytes that are not UTF-8 included, is left as it was.
    #[test]
    fn redact_bytes_changes_the_keys_bytes_and_nothing_else() {
        let key = NrasKey::parse(KEY.as_bytes()).unwrap();
        let (k, out) = (KEY.as_bytes(), &b"(key not printed)"[..]);
        let part = &k[..20];
        let bytes = [k, b"\xff", k, k, b"\x80", part, k].concat();
        let want = [out, b"\xff", out, out, b"\x80", part, out].concat();
        assert_eq!(key.redact_bytes(&bytes), want);
        assert_eq!(key.redact_bytes(b"\xff\xfe"), b"\xff\xfe");
        assert_eq!(key.redact_bytes(b""), b"");
        let text = format!("a{KEY}b{KEY}");
        assert_eq!(
            key.redact_bytes(text.as_bytes()),
            key.redact(&text).as_bytes()
        );
    }

    /// A key under 16 characters is refused: `redact` replaces each copy of
    /// the key in NRAS's words, and a key of 1 to 3 characters would mask
    /// ordinary text there. An NGC key is about 70 characters.
    #[test]
    fn a_key_shorter_than_16_characters_is_refused() {
        let (sixteen, fifteen) = (&KEY[..16], &KEY[..15]);
        assert!(NrasKey::parse(sixteen.as_bytes()).is_ok());
        assert!(NrasKey::parse(format!("{sixteen}\n").as_bytes()).is_ok());
        let shorts = [
            "e".to_string(),
            "abc".into(),
            fifteen.into(),
            format!("{fifteen}\n"),
        ];
        for short in shorts {
            let e = NrasKey::parse(short.as_bytes()).unwrap_err();
            assert!(e.contains("16"), "{short:?}: {e}");
            assert!(
                !e.contains("CANARY") && !e.contains("abc"),
                "{short:?}: {e}"
            );
        }
    }

    /// One token of visible ASCII, one trailing newline taken off; anything
    /// else is refused without its content.
    #[test]
    fn a_key_is_one_token_of_visible_ascii_and_never_printed() {
        for good in [KEY.to_string(), format!("{KEY}\n"), format!("{KEY}\r\n")] {
            let k = NrasKey::parse(good.as_bytes()).unwrap();
            assert_eq!(k.redact(KEY), "(key not printed)", "{good:?}");
            assert!(!format!("{k:?}").contains("CANARY"));
        }
        let long = format!("nvapi-CANARY{}", "x".repeat(MAX_KEY_BYTES));
        for bad in [
            String::new(),
            "\n".into(),
            "nvapi-CANARY a".into(),
            "nvapi-CANARY\tb".into(),
            "nvapi-CANARY\u{e9}".into(),
            format!("{KEY}\n\n"),
            format!("\n{KEY}"),
            "nvapi-CANARY\u{1b}[2J".into(),
            long,
        ] {
            let e = NrasKey::parse(bad.as_bytes()).unwrap_err();
            assert!(!e.contains("CANARY"), "{bad:?}: {e}");
        }
        assert!(NrasKey::parse(&[0x6e, 0xff, 0x6b]).is_err());
    }

    /// The file is read whole, through no link; every refusal names the path
    /// and never the content.
    #[test]
    fn a_key_file_is_a_regular_file_and_its_content_is_never_printed() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("nras.key");
        std::fs::write(&file, format!("{KEY}\n")).unwrap();
        let k = NrasKey::read(&file).unwrap();
        assert_eq!(k.redact(KEY), "(key not printed)");
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        let big = dir.path().join("big");
        std::fs::write(&big, format!("{KEY}{}", " ".repeat(KEY_FILE_CAP as usize))).unwrap();
        let spaced = dir.path().join("spaced");
        std::fs::write(&spaced, format!("{KEY} {KEY}")).unwrap();
        for (p, says) in [
            (link, "not a regular file"),
            (dir.path().to_path_buf(), "not a regular file"),
            (dir.path().join("absent"), "No such file"),
            (big, "cap"),
            (spaced, "one token"),
        ] {
            let e = NrasKey::read(&p).unwrap_err();
            assert!(e.contains(says), "{}: {e}", p.display());
            assert!(!e.contains("CANARY"), "{}: {e}", p.display());
        }
    }

    use crate::attest_v2::fixtures::{counting_decoy, serve_unix};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::Arc;

    /// SECURITY: through a Unix socket, each of the four calls reaches the
    /// process on the socket and dials no host of its URL: the URLs name a
    /// listening decoy, which counts no connection.
    #[tokio::test]
    async fn egress_socket_fetchers_never_dial_the_url_host() {
        let answered = Arc::new(AtomicUsize::new(0));
        let count = answered.clone();
        let app = axum::Router::new()
            .route(
                "/v4/attest/gpu",
                post(|| async {
                    axum::Json(serde_json::json!([["JWT", "o.o.o"], {"GPU-0": "g.g.g"}]))
                }),
            )
            .route(
                "/.well-known/jwks.json",
                get(|| async { axum::Json(serde_json::json!({"keys": [{"kty": "EC"}]})) }),
            )
            .route(
                "/pcs/collateral",
                get(|| async { ([("TCB-Info-Issuer-Chain", "a%20b")], "{}") }),
            )
            .route("/pcs/der", get(|| async { vec![0x30u8, 0x01, 0x00] }))
            .layer(axum::middleware::from_fn(
                move |req: axum::extract::Request, next: axum::middleware::Next| {
                    count.fetch_add(1, SeqCst);
                    next.run(req)
                },
            ));
        let (_dir, path) = serve_unix(app);
        let (decoy, dialed) = counting_decoy();
        let egress = Egress::socket(&path);
        let (overall, per_gpu) = attest_gpu(
            &format!("{decoy}/v4/attest/gpu"),
            &one_gpu_request(),
            None,
            &egress,
        )
        .await
        .unwrap();
        assert_eq!(overall, "o.o.o");
        assert_eq!(per_gpu, vec![("GPU-0".into(), "g.g.g".into())]);
        let jwks = fetch_jwks(&format!("{decoy}/.well-known/jwks.json"), &egress)
            .await
            .unwrap();
        assert_eq!(jwks["keys"][0]["kty"], "EC");
        let collateral = fetch_pcs_collateral(&format!("{decoy}/pcs/collateral"), &egress)
            .await
            .unwrap();
        assert_eq!(collateral, ("{}".to_string(), "a b".to_string()));
        let der = fetch_pcs_der(&format!("{decoy}/pcs/der"), &egress)
            .await
            .unwrap();
        assert_eq!(der, vec![0x30, 0x01, 0x00]);
        assert_eq!(dialed.load(SeqCst), 0, "connections to the URL host");
        assert_eq!(answered.load(SeqCst), 4, "requests on the socket");
    }

    /// Through a Unix socket the key is added at the other end: a 401 or a
    /// 403 there is a refused key without one here. Direct, without a key,
    /// a 401 stays an ordinary refusal.
    #[tokio::test]
    async fn egress_socket_401_403_are_key_refused_without_a_local_key() {
        let refusing = || {
            axum::Router::new().route(
                "/{status}",
                post(
                    |axum::extract::Path(status): axum::extract::Path<u16>| async move {
                        (
                            axum::http::StatusCode::from_u16(status).unwrap(),
                            "NRAS's own words",
                        )
                    },
                ),
            )
        };
        let (_dir, path) = serve_unix(refusing());
        let (decoy, dialed) = counting_decoy();
        for status in [401, 403] {
            let err = attest_gpu(
                &format!("{decoy}/{status}"),
                &one_gpu_request(),
                None,
                &Egress::socket(&path),
            )
            .await
            .unwrap_err();
            assert!(err.downcast_ref::<KeyRefused>().is_some(), "{err:#}");
            assert!(format!("{err:#}").contains(&status.to_string()), "{err:#}");
        }
        assert_eq!(dialed.load(SeqCst), 0);
        let base = serve(refusing()).await;
        let err = attest_gpu(
            &format!("{base}/401"),
            &one_gpu_request(),
            None,
            &Egress::Direct,
        )
        .await
        .unwrap_err();
        assert!(format!("{err:#}").contains("401"), "{err:#}");
        assert!(err.downcast_ref::<KeyRefused>().is_none(), "{err:#}");
    }

    /// SECURITY: a socket that is not there fails each call; none falls
    /// back to the host its URL names.
    #[tokio::test]
    async fn egress_socket_absent_fails_and_dials_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let egress = Egress::socket(dir.path().join("s"));
        let (decoy, dialed) = counting_decoy();
        let attest = attest_gpu(
            &format!("{decoy}/v4/attest/gpu"),
            &one_gpu_request(),
            None,
            &egress,
        )
        .await;
        assert!(attest.is_err());
        let jwks = fetch_jwks(&format!("{decoy}/.well-known/jwks.json"), &egress).await;
        assert!(jwks.is_err());
        let collateral = fetch_pcs_collateral(&format!("{decoy}/pcs/collateral"), &egress).await;
        assert!(collateral.is_err());
        let der = fetch_pcs_der(&format!("{decoy}/pcs/der"), &egress).await;
        assert!(der.is_err());
        assert_eq!(dialed.load(SeqCst), 0, "connections to the URL host");
    }

    /// A path where nothing listens: a Unix socket bound, then closed, its
    /// file left in place, as systemd leaves the path of a socket unit that
    /// failed.
    fn unheard_socket(dir: &std::path::Path) -> std::path::PathBuf {
        let path = dir.join("closed");
        drop(std::os::unix::net::UnixListener::bind(&path).unwrap());
        assert!(path.exists(), "the socket's file stays");
        path
    }

    /// Each of the four calls through an egress socket that accepts no
    /// connection, nothing listening on its path or nothing there, fails
    /// with [`EgressDown`], which names the socket, and dials no host of its
    /// URL.
    #[tokio::test]
    async fn egress_socket_accepting_no_connection_is_egress_down() {
        let dir = tempfile::tempdir().unwrap();
        let (decoy, dialed) = counting_decoy();
        for path in [unheard_socket(dir.path()), dir.path().join("absent")] {
            let egress = Egress::socket(&path);
            let failures = [
                attest_gpu(
                    &format!("{decoy}/v4/attest/gpu"),
                    &one_gpu_request(),
                    None,
                    &egress,
                )
                .await
                .map(drop),
                fetch_jwks(&format!("{decoy}/.well-known/jwks.json"), &egress)
                    .await
                    .map(drop),
                fetch_pcs_collateral(&format!("{decoy}/pcs/collateral"), &egress)
                    .await
                    .map(drop),
                fetch_pcs_der(&format!("{decoy}/pcs/der"), &egress)
                    .await
                    .map(drop),
            ];
            for (call, failure) in failures.into_iter().enumerate() {
                let err = failure.unwrap_err();
                let said = format!("{err:#}");
                assert!(
                    err.downcast_ref::<EgressDown>().is_some(),
                    "{}, call {call}: {said}",
                    path.display()
                );
                assert!(
                    said.contains(&path.display().to_string()),
                    "call {call}: {said}"
                );
            }
        }
        assert_eq!(dialed.load(SeqCst), 0, "connections to the URL host");
    }

    /// Not [`EgressDown`]: an answer of the process on the socket (a 502),
    /// a connection the process on the socket closes unanswered, a socket
    /// whose backlog is full, and a refused connection on the direct path.
    /// A full backlog, measured: the non-blocking connect fails with EAGAIN
    /// (`WouldBlock`), never ECONNREFUSED.
    #[tokio::test]
    async fn only_a_socket_accepting_no_connection_is_egress_down() {
        let (decoy, dialed) = counting_decoy();
        let answering = axum::Router::new().fallback(|| async {
            (
                axum::http::StatusCode::BAD_GATEWAY,
                "the upstream did not answer",
            )
        });
        let (_dir, path) = serve_unix(answering);
        let egress = Egress::socket(&path);
        let attest = attest_gpu(
            &format!("{decoy}/v4/attest/gpu"),
            &one_gpu_request(),
            None,
            &egress,
        )
        .await
        .unwrap_err();
        let jwks = fetch_jwks(&format!("{decoy}/.well-known/jwks.json"), &egress)
            .await
            .unwrap_err();
        for err in [attest, jwks] {
            assert!(err.downcast_ref::<EgressDown>().is_none(), "{err:#}");
            assert!(format!("{err:#}").contains("502"), "{err:#}");
        }

        let dir = tempfile::tempdir().unwrap();
        // The connection accepted, then closed before any answer.
        let closing = dir.path().join("closing");
        let listener = tokio::net::UnixListener::bind(&closing).unwrap();
        let closer = tokio::spawn(async move {
            while let Ok((conn, _)) = listener.accept().await {
                drop(conn);
            }
        });
        let err = fetch_jwks(EGRESS_NRAS_JWKS_URL, &Egress::socket(&closing))
            .await
            .unwrap_err();
        assert!(err.downcast_ref::<EgressDown>().is_none(), "{err:#}");
        closer.abort();

        let full = dir.path().join("full");
        let socket = tokio::net::UnixSocket::new_stream().unwrap();
        socket.bind(&full).unwrap();
        // A backlog of 0 holds one connection; nothing accepts it.
        let _listening = socket.listen(0).unwrap();
        let _waiting = std::os::unix::net::UnixStream::connect(&full).unwrap();
        let connect = tokio::net::UnixStream::connect(&full).await.unwrap_err();
        assert_eq!(connect.kind(), std::io::ErrorKind::WouldBlock, "{connect}");
        assert_eq!(connect.raw_os_error(), Some(libc::EAGAIN), "{connect}");
        let err = fetch_jwks(EGRESS_NRAS_JWKS_URL, &Egress::socket(&full))
            .await
            .unwrap_err();
        assert!(err.downcast_ref::<EgressDown>().is_none(), "{err:#}");

        let closed = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            format!("http://{}", l.local_addr().unwrap())
        };
        let err = fetch_jwks(&format!("{closed}/.well-known/jwks.json"), &Egress::Direct)
            .await
            .unwrap_err();
        assert!(err.downcast_ref::<EgressDown>().is_none(), "{err:#}");
        assert_eq!(dialed.load(SeqCst), 0, "connections to the URL host");
    }

    /// Through a Unix socket a redirect is an answer, not a new request.
    #[tokio::test]
    async fn egress_socket_follows_no_redirect() {
        let (decoy, dialed) = counting_decoy();
        let location = format!("{decoy}/x");
        let app = axum::Router::new().route(
            "/.well-known/jwks.json",
            get(move || async move {
                (
                    axum::http::StatusCode::FOUND,
                    [(axum::http::header::LOCATION, location)],
                )
            }),
        );
        let (_dir, path) = serve_unix(app);
        let err = fetch_jwks(
            &format!("{decoy}/.well-known/jwks.json"),
            &Egress::socket(&path),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("JWKS endpoint answered 302"),
            "{err:#}"
        );
        assert_eq!(dialed.load(SeqCst), 0);
    }
}
