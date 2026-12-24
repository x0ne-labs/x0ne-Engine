//! `x0ne-infer egress`: the egress process that `x0ne-infer --egress-socket`
//! sends its attestation calls to.
//!
//! It serves on the Unix socket systemd passes it (fd 3) and forwards the
//! six routes of its table (`ROUTES`) and nothing else: NVIDIA NRAS's attest call and
//! JWKS, Intel PCS's tcbInfo, QE identity and PCK CRL, and the CRL of
//! Intel's root CA. A request is matched whole, on its path, its method and
//! its raw query; anything else gets a status of its own (404, 405, 400,
//! 413) and no request leaves. A match goes to the one upstream URL its
//! route builds, under five rules:
//! - Request headers: none is forwarded. The upstream request carries
//!   `User-Agent: x0ne-egress/<version>`, on the attest call `Content-Type:
//!   application/json` and, when this process holds the NVIDIA key, that key
//!   as `Authorization: Bearer`; no other call carries a key.
//! - Response headers: the status passes, and of the headers only
//!   `Content-Type`, `Date` and the three PCS issuer chains (`KEPT_HEADERS`).
//!   An answer with a `Content-Encoding` other than `identity`, or a
//!   `Transfer-Encoding` other than `chunked` listed once, is refused (502)
//!   and none of its body passes: nothing here decodes it.
//! - Response body: at most [`MAX_BODY_BYTES`](crate::egress::MAX_BODY_BYTES)
//!   as it comes from the upstream and again as it is sent, after the
//!   redaction, else 502 with no byte of the body. While a key is held, the exact key string is replaced in every
//!   answer, its body and its kept header values, on every route and every
//!   status. The replacement is made on bytes: only the key's bytes change,
//!   and every other byte is left as it was, UTF-8 or not.
//! - Keyless 401 and 403: through the socket the engine reads NRAS's 401 or
//!   403 as a refused key, a final exit (`nras_http::KeyRefused`, 103).
//!   Without a key here none was sent, so the attest call's 401 or 403
//!   becomes a 502: an NRAS failure a later call may pass (75).
//! - Upstream client: no redirect followed, no proxy of the environment,
//!   [`UPSTREAM_TIMEOUT`](crate::egress::UPSTREAM_TIMEOUT) per call (504;
//!   502 when the upstream cannot be reached), and https only, unless every
//!   upstream URL is plain http to a loopback address (tests).
//!
//! What a caller of the socket holds is bounded. A request head must arrive
//! within [`HEAD_TIMEOUT`](crate::egress::HEAD_TIMEOUT) of the connection's
//! accept or of the answer before, else the connection is closed; its body
//! within [`BODY_TIMEOUT`](crate::egress::BODY_TIMEOUT) more, else 408. A
//! connection is closed [`CONNECTION_DEADLINE`](crate::egress::CONNECTION_DEADLINE)
//! after its accept whatever it is doing, an answer its caller does not read
//! included. At most [`MAX_CONNECTIONS`](crate::egress::MAX_CONNECTIONS)
//! connections are served at once; the next waits in the socket's backlog
//! until one closes.
//!
//! Standard error has one line at the start and one per request, its route
//! and the status answered: never a body, a query, a header value or the key.

use std::os::fd::RawFd;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::Response;

use crate::nras_http::NrasKey;
use crate::tcb::{pcs_pck_crl_url, pcs_qe_identity_url_for, pcs_tcb_url_for, PcsUpdate};

/// The largest body taken, of a request or of an upstream answer.
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

/// One upstream call, its answer read whole: below the engine's 30 s per
/// call, so that the engine reads this process's 504.
pub const UPSTREAM_TIMEOUT: Duration = Duration::from_secs(25);

/// A request head, whole, within this of the connection's accept or of the
/// answer before (hyper's header timer), else the connection is closed. The
/// engine opens a connection per call and writes its head at once.
pub const HEAD_TIMEOUT: Duration = Duration::from_secs(10);

/// A request body, whole, within this of its head, else 408: with the
/// head's timer, a request is read whole within 20 s.
pub const BODY_TIMEOUT: Duration = Duration::from_secs(10);

/// Connections served at once; the next one waits in the socket's backlog
/// until one closes. Where the engine runs its calls together, it runs two
/// (the attest call beside the JWKS); a cap of 16 leaves room for a re-check
/// that overlaps them, and bounds what callers hold to 16 requests and 16
/// answers of at most `MAX_BODY_BYTES` each.
pub const MAX_CONNECTIONS: usize = 16;

/// A connection's whole life, from its accept: past it the connection is
/// closed whatever it is doing, an answer its caller does not read included
/// (hyper times no answer). What one call needs at the worst the other
/// limits allow: its head, its body, the upstream call, and 5 s to write an
/// answer of at most `MAX_BODY_BYTES` on a local socket. The engine makes
/// one call per connection.
pub const CONNECTION_DEADLINE: Duration = Duration::from_secs(
    HEAD_TIMEOUT.as_secs() + BODY_TIMEOUT.as_secs() + UPSTREAM_TIMEOUT.as_secs() + 5,
);

/// What the socket's callers may hold: the head timer, a connection's whole
/// life, and the connections served at once.
#[derive(Clone, Copy, Debug)]
struct Limits {
    head: Duration,
    life: Duration,
    connections: usize,
}

const LIMITS: Limits = Limits {
    head: HEAD_TIMEOUT,
    life: CONNECTION_DEADLINE,
    connections: MAX_CONNECTIONS,
};

const USER_AGENT: &str = concat!("x0ne-egress/", env!("CARGO_PKG_VERSION"));

/// The headers of an upstream answer that are passed on; no other is.
const KEPT_HEADERS: [&str; 5] = [
    "content-type",
    "date",
    "tcb-info-issuer-chain",
    "sgx-enclave-identity-issuer-chain",
    "sgx-pck-crl-issuer-chain",
];

/// The first descriptor systemd passes (`SD_LISTEN_FDS_START`).
const LISTEN_FD: RawFd = 3;

/// Where the routes go.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Upstream {
    /// NRAS's attest call, for `POST /nras/attest`.
    pub nras_attest: String,
    /// NRAS's JWKS, for `GET /nras/jwks`.
    pub nras_jwks: String,
    /// Intel PCS's base URL, for `GET /pcs/...`.
    pub pcs_base: String,
    /// The CRL of Intel's root CA, for `GET /intel/root-crl`.
    pub root_crl: String,
}

impl Upstream {
    /// NVIDIA's and Intel's endpoints: those `x0ne-infer` dials itself
    /// without `--egress-socket`.
    pub fn production() -> Self {
        Self {
            nras_attest: crate::nras_client::NRAS_URL.into(),
            nras_jwks: crate::nras_client::NRAS_JWKS_URL.into(),
            pcs_base: crate::tcb::PCS_BASE_URL.into(),
            root_crl: crate::tcb::INTEL_SGX_ROOT_CA_CRL_URL.into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    NrasAttest,
    NrasJwks,
    PcsTcb,
    PcsQeIdentity,
    PcsPckCrl,
    RootCrl,
}

/// The whole table: each path, compared whole, and its route. The engine's
/// URLs for them are `nras_http::EGRESS_*`.
const ROUTES: [(&str, Route); 6] = [
    ("/nras/attest", Route::NrasAttest),
    ("/nras/jwks", Route::NrasJwks),
    ("/pcs/tdx/certification/v4/tcb", Route::PcsTcb),
    (
        "/pcs/tdx/certification/v4/qe/identity",
        Route::PcsQeIdentity,
    ),
    ("/pcs/sgx/certification/v4/pckcrl", Route::PcsPckCrl),
    ("/intel/root-crl", Route::RootCrl),
];

impl Route {
    /// The one method the route takes.
    fn method(self) -> Method {
        if self == Self::NrasAttest {
            Method::POST
        } else {
            Method::GET
        }
    }

    /// The upstream URL of a request with this raw query (`None`: no `?`),
    /// or `None` when the route does not take that query. The query is
    /// matched whole; what goes upstream is built here from its values.
    fn upstream_url(self, upstream: &Upstream, query: Option<&str>) -> Option<String> {
        match (self, query) {
            (Self::NrasAttest, None) => Some(upstream.nras_attest.clone()),
            (Self::NrasJwks, None) => Some(upstream.nras_jwks.clone()),
            (Self::RootCrl, None) => Some(upstream.root_crl.clone()),
            // fmspc=<12 hex digits>&update=(early|standard)
            (Self::PcsTcb, Some(q)) => {
                let (fmspc, update) = q.strip_prefix("fmspc=")?.split_once("&update=")?;
                if fmspc.len() != 12 || !fmspc.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return None;
                }
                Some(pcs_tcb_url_for(
                    &upstream.pcs_base,
                    fmspc,
                    update_of(update)?,
                ))
            }
            // update=(early|standard)
            (Self::PcsQeIdentity, Some(q)) => Some(pcs_qe_identity_url_for(
                &upstream.pcs_base,
                update_of(q.strip_prefix("update=")?)?,
            )),
            // ca=(processor|platform)&encoding=der
            (Self::PcsPckCrl, Some(q)) => {
                let ca = q.strip_prefix("ca=")?.strip_suffix("&encoding=der")?;
                matches!(ca, "processor" | "platform")
                    .then(|| pcs_pck_crl_url(&upstream.pcs_base, ca))
            }
            _ => None,
        }
    }
}

fn update_of(value: &str) -> Option<PcsUpdate> {
    match value {
        "early" => Some(PcsUpdate::Early),
        "standard" => Some(PcsUpdate::Standard),
        _ => None,
    }
}

/// What a request is forwarded with.
struct Forwarder {
    client: reqwest::Client,
    upstream: Upstream,
    key: Option<NrasKey>,
    body_timeout: Duration,
}

impl Forwarder {
    /// The route `req` names, for the log, and the answer.
    async fn answer(&self, req: axum::extract::Request) -> (&'static str, Response) {
        let Some(&(path, route)) = ROUTES.iter().find(|(p, _)| *p == req.uri().path()) else {
            return ("(no route)", status(StatusCode::NOT_FOUND));
        };
        let method = route.method();
        if *req.method() != method {
            let allow = if method == Method::POST {
                "POST"
            } else {
                "GET"
            };
            let mut refused = status(StatusCode::METHOD_NOT_ALLOWED);
            refused
                .headers_mut()
                .insert(header::ALLOW, HeaderValue::from_static(allow));
            return (path, refused);
        }
        let Some(url) = route.upstream_url(&self.upstream, req.uri().query()) else {
            return (path, status(StatusCode::BAD_REQUEST));
        };
        let body =
            match tokio::time::timeout(self.body_timeout, read_request(req.into_body())).await {
                Ok(Ok(body)) => body,
                Ok(Err(refused)) => return (path, status(refused)),
                Err(_) => return (path, status(StatusCode::REQUEST_TIMEOUT)),
            };
        // A GET has no body; the attest call's is one JSON object.
        let taken = if method == Method::POST {
            serde_json::from_slice::<serde_json::Value>(&body).is_ok_and(|v| v.is_object())
        } else {
            body.is_empty()
        };
        if !taken {
            return (path, status(StatusCode::BAD_REQUEST));
        }
        (path, self.forward(route, url, body).await)
    }

    async fn forward(&self, route: Route, url: String, body: Vec<u8>) -> Response {
        let request = if route == Route::NrasAttest {
            let post = self
                .client
                .post(url)
                .header(header::CONTENT_TYPE, "application/json")
                .body(body);
            match &self.key {
                Some(key) => key.bearer(post),
                None => post,
            }
        } else {
            self.client.get(url)
        };
        let answer = match request.send().await {
            Ok(answer) => answer,
            Err(e) if e.is_timeout() => {
                return said(
                    StatusCode::GATEWAY_TIMEOUT,
                    "the upstream did not answer in time",
                )
            }
            Err(_) => return said(StatusCode::BAD_GATEWAY, "the upstream could not be reached"),
        };
        let upstream_status = answer.status();
        if route == Route::NrasAttest
            && self.key.is_none()
            && matches!(upstream_status.as_u16(), 401 | 403)
        {
            return said(
                StatusCode::BAD_GATEWAY,
                format!("NRAS answered {upstream_status}; this egress process holds no key"),
            );
        }
        // This process decodes nothing, and the redaction reads the bytes
        // as they arrive: a coded body would carry the key past it.
        if !only_coding(answer.headers(), &header::CONTENT_ENCODING, "identity") {
            return said(
                StatusCode::BAD_GATEWAY,
                "the upstream answer is content-encoded",
            );
        }
        // hyper takes one `chunked` off, and no other transfer coding: a
        // second `chunked` would leave the body in its chunk framing.
        if !only_coding(answer.headers(), &header::TRANSFER_ENCODING, "chunked")
            || listed(answer.headers(), &header::TRANSFER_ENCODING) > 1
        {
            return said(
                StatusCode::BAD_GATEWAY,
                "the upstream answer is transfer-coded",
            );
        }
        let mut kept = HeaderMap::new();
        for name in KEPT_HEADERS {
            for value in answer.headers().get_all(name) {
                if let Some(value) = kept_value(self.key.as_ref(), value) {
                    kept.append(name, value);
                }
            }
        }
        let body = match crate::http_body::read_body(answer, MAX_BODY_BYTES).await {
            Ok(body) => body,
            Err(crate::http_body::BodyError::Transfer(e)) if e.is_timeout() => {
                return said(
                    StatusCode::GATEWAY_TIMEOUT,
                    "the upstream did not answer in time",
                )
            }
            Err(crate::http_body::BodyError::Over(_)) => {
                return said(
                    StatusCode::BAD_GATEWAY,
                    "the upstream answer is over the cap",
                )
            }
            Err(crate::http_body::BodyError::Transfer(_)) => {
                return said(StatusCode::BAD_GATEWAY, "the upstream answer broke off")
            }
        };
        // Redacted whole, on every route and every status: NRAS's words may
        // repeat the key they refused, nothing but NRAS's word keeps a
        // success of the attest call from echoing it, and only the key's
        // bytes change.
        let body = match &self.key {
            Some(key) => key.redact_bytes(&body),
            None => body,
        };
        // The replacement is longer than a short key, so the cap is checked
        // again on what is sent; the body is never cut.
        if body.len() > MAX_BODY_BYTES {
            return said(
                StatusCode::BAD_GATEWAY,
                "the upstream answer is over the cap",
            );
        }
        let mut response = Response::new(Body::from(body));
        *response.status_mut() = upstream_status;
        *response.headers_mut() = kept;
        response
    }
}

/// A request's body, at most [`MAX_BODY_BYTES`] (else 413); a transfer that
/// breaks is a 400.
async fn read_request(body: Body) -> Result<Vec<u8>, StatusCode> {
    use hyper::body::Body as _;
    let mut body = std::pin::pin!(body);
    let mut read = Vec::new();
    while let Some(frame) = std::future::poll_fn(|cx| body.as_mut().poll_frame(cx)).await {
        let frame = frame.map_err(|_| StatusCode::BAD_REQUEST)?;
        if let Ok(data) = frame.into_data() {
            if read.len() + data.len() > MAX_BODY_BYTES {
                return Err(StatusCode::PAYLOAD_TOO_LARGE);
            }
            read.extend_from_slice(&data);
        }
    }
    Ok(read)
}

/// A kept header's value as it leaves: with a key held, the key's bytes
/// replaced as in a body (`NrasKey::redact_bytes`), every other byte as it
/// was; a value that would not be a header value then is dropped.
fn kept_value(key: Option<&NrasKey>, value: &HeaderValue) -> Option<HeaderValue> {
    match key {
        None => Some(value.clone()),
        Some(key) => HeaderValue::from_bytes(&key.redact_bytes(value.as_bytes())).ok(),
    }
}

/// Every coding `name` lists, in each of its values, comma-separated,
/// trimmed and in any case, is `coding`; no `name` at all passes. An empty
/// or unreadable value does not.
fn only_coding(headers: &HeaderMap, name: &header::HeaderName, coding: &str) -> bool {
    headers.get_all(name).iter().all(|value| {
        value.to_str().is_ok_and(|codings| {
            codings
                .split(',')
                .all(|listed| listed.trim().eq_ignore_ascii_case(coding))
        })
    })
}

/// How many elements `name` lists, comma-separated, over all its values.
fn listed(headers: &HeaderMap, name: &header::HeaderName) -> usize {
    headers
        .get_all(name)
        .iter()
        .map(|value| value.as_bytes().split(|byte| *byte == b',').count())
        .sum()
}

fn status(code: StatusCode) -> Response {
    let mut response = Response::new(Body::empty());
    *response.status_mut() = code;
    response
}

fn said(code: StatusCode, text: impl Into<String>) -> Response {
    let mut response = Response::new(Body::from(text.into()));
    *response.status_mut() = code;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; charset=utf-8"),
    );
    response
}

/// Whether the upstream client is https only: yes, unless every upstream URL
/// is plain http to a loopback address (the tests). Any other URL, or a mix,
/// is refused.
fn https_only(upstream: &Upstream) -> anyhow::Result<bool> {
    let urls = [
        &upstream.nras_attest,
        &upstream.nras_jwks,
        &upstream.pcs_base,
        &upstream.root_crl,
    ];
    let mut https = 0;
    for url in urls {
        let parsed =
            reqwest::Url::parse(url).map_err(|e| anyhow::anyhow!("upstream URL {url:?}: {e}"))?;
        match parsed.scheme() {
            "https" => https += 1,
            "http" if on_loopback(&parsed) => {}
            _ => anyhow::bail!("upstream URL {url:?}: https, or plain http to a loopback address"),
        }
    }
    match https {
        0 => Ok(false),
        4 => Ok(true),
        _ => anyhow::bail!("upstream URLs: all https, or all plain http to a loopback address"),
    }
}

/// The URL's host is a loopback address, written as one: no name is resolved.
fn on_loopback(url: &reqwest::Url) -> bool {
    url.host_str()
        .map(|h| h.trim_start_matches('[').trim_end_matches(']'))
        .and_then(|h| h.parse::<std::net::IpAddr>().ok())
        .is_some_and(|ip| ip.is_loopback())
}

/// The routes of the table in front of `upstream`, the key held if given.
/// Refused: an upstream URL that is not https, unless every one is plain
/// http to a loopback address.
pub fn router(upstream: Upstream, key: Option<NrasKey>) -> anyhow::Result<axum::Router> {
    router_with(upstream, key, UPSTREAM_TIMEOUT, BODY_TIMEOUT)
}

fn router_with(
    upstream: Upstream,
    key: Option<NrasKey>,
    timeout: Duration,
    body_timeout: Duration,
) -> anyhow::Result<axum::Router> {
    // A fixed-route egress dials exactly its routes: no proxy of the
    // environment, whose credentials would travel with every call.
    let client = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .https_only(https_only(&upstream)?)
        .build()?;
    let forwarder = Arc::new(Forwarder {
        client,
        upstream,
        key,
        body_timeout,
    });
    Ok(
        axum::Router::new().fallback(move |req: axum::extract::Request| {
            let forwarder = forwarder.clone();
            async move {
                let (route, response) = forwarder.answer(req).await;
                eprintln!(
                    "x0ne-infer egress: {route} -> {}",
                    response.status().as_u16()
                );
                response
            }
        }),
    )
}

/// [`router`] served on `listener`, under the limits of the module's doc.
/// Returns only if the routes cannot be built.
pub async fn serve(
    listener: tokio::net::UnixListener,
    upstream: Upstream,
    key: Option<NrasKey>,
) -> std::io::Result<()> {
    let held = if key.is_some() { "held" } else { "none" };
    let app = router(upstream, key).map_err(|e| std::io::Error::other(format!("{e:#}")))?;
    eprintln!(
        "x0ne-infer egress: serving {} routes, NVIDIA key: {held}",
        ROUTES.len()
    );
    serve_with(listener, app, LIMITS).await;
    Ok(())
}

/// `app` on `listener`, each connection served as the model server serves
/// one (`server::serve_connection`: hyper's header timer, `limits.head`) and
/// dropped, its socket closed, `limits.life` after its accept whatever it is
/// doing; at most `limits.connections` at once: the next is accepted when
/// one closes, and waits in the socket's backlog until then. Returns never.
async fn serve_with(listener: tokio::net::UnixListener, app: axum::Router, limits: Limits) {
    // The egress process has no graceful stop: `stopping` never closes, as
    // `never` lives as long as this loop.
    let (stopping, never) = tokio::sync::watch::channel(());
    let open = Arc::new(tokio::sync::Semaphore::new(limits.connections));
    loop {
        let Ok(place) = open.clone().acquire_owned().await else {
            return;
        };
        let stream = accepted(&listener).await;
        let (app, stopping, never) = (app.clone(), stopping.clone(), never.clone());
        tokio::spawn(async move {
            let served = crate::server::serve_connection(stream, app, limits.head, stopping, never);
            // Past its life the connection is dropped mid-state: hyper
            // times the head only, and an answer its caller does not read
            // would hold the place for as long as the caller stays.
            let _ = tokio::time::timeout(limits.life, served).await;
            drop(place);
        });
    }
}

/// The next connection, as the model server takes one: an error of the
/// connection itself is passed over, any other (out of descriptors) waits a
/// second.
async fn accepted(listener: &tokio::net::UnixListener) -> tokio::net::UnixStream {
    use std::io::ErrorKind::{ConnectionAborted, ConnectionRefused, ConnectionReset};
    loop {
        match listener.accept().await {
            Ok((stream, _)) => return stream,
            Err(e)
                if matches!(
                    e.kind(),
                    ConnectionRefused | ConnectionAborted | ConnectionReset
                ) => {}
            Err(_) => tokio::time::sleep(Duration::from_secs(1)).await,
        }
    }
}

/// The listening Unix socket systemd passes: `LISTEN_PID` is this process,
/// `LISTEN_FDS` is 1, and fd 3 is a Unix stream socket that listens. It is
/// taken once in a process: a second call is refused and leaves fd 3 alone.
fn listener_from_systemd() -> Result<tokio::net::UnixListener, String> {
    use std::os::fd::FromRawFd as _;
    use std::sync::atomic::{AtomicBool, Ordering};
    /// Set by the one call that takes fd 3, before it takes it; never unset.
    static FD3_TAKEN: AtomicBool = AtomicBool::new(false);
    let var = |name: &str| {
        std::env::var(name).map_err(|_| format!("{name} is not set: no socket from systemd"))
    };
    if var("LISTEN_PID")?.parse::<u32>().ok() != Some(std::process::id()) {
        return Err("LISTEN_PID is not this process: the socket is not passed to it".into());
    }
    if var("LISTEN_FDS")? != "1" {
        return Err("LISTEN_FDS is not 1: one listening socket is expected".into());
    }
    // Checked as a raw descriptor: whatever fd 3 is, nothing owns it, and
    // nothing closes it, until it is known to be the socket.
    listening_stream(LISTEN_FD)?;
    if FD3_TAKEN.swap(true, Ordering::SeqCst) {
        return Err("fd 3 is already taken in this process".into());
    }
    // SAFETY: fd 3 is a listening Unix stream socket (above), and LISTEN_PID
    // and LISTEN_FDS say systemd passed it to this process. The ownership is
    // exclusive because of `FD3_TAKEN`: the swap above lets one call in a
    // process through, this is the only place where fd 3 becomes owned, and
    // the flag is never unset.
    let listener = unsafe { std::os::unix::net::UnixListener::from_raw_fd(LISTEN_FD) };
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("fd 3: {e}"))?;
    tokio::net::UnixListener::from_std(listener).map_err(|e| format!("fd 3: {e}"))
}

/// `fd` (fd 3) is a Unix stream socket that listens, read off the raw
/// descriptor with `getsockopt` alone: it is neither taken nor closed. A
/// descriptor that is not open, or not a socket, fails the first read.
fn listening_stream(fd: RawFd) -> Result<(), String> {
    let option = |name: libc::c_int| -> Result<libc::c_int, String> {
        let mut value: libc::c_int = 0;
        let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
        // SAFETY: `value` and `len` outlive the call, and `len` is the size
        // of `value`.
        let rc = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                name,
                std::ptr::addr_of_mut!(value).cast(),
                &mut len,
            )
        };
        if rc == 0 {
            Ok(value)
        } else {
            Err(format!("fd 3: {}", std::io::Error::last_os_error()))
        }
    };
    if option(libc::SO_DOMAIN)? != libc::AF_UNIX {
        return Err("fd 3 is not a Unix socket".into());
    }
    if option(libc::SO_TYPE)? != libc::SOCK_STREAM {
        return Err("fd 3 is not a stream socket".into());
    }
    if option(libc::SO_ACCEPTCONN)? != 1 {
        return Err("fd 3 is a socket that does not listen".into());
    }
    Ok(())
}

/// `x0ne-infer egress [--nras-key-file <file>]`, its exit code: 2 the
/// arguments, 101 the key file, 105 no listening socket from systemd, 106 a
/// server error. Checked in that order.
pub async fn run(args: &[String]) -> i32 {
    let key_file = match key_file_of(args) {
        Ok(file) => file,
        Err(e) => {
            eprintln!("x0ne-infer egress: {e} (see --help)");
            return 2;
        }
    };
    let key = match key_file.as_deref().map(NrasKey::read).transpose() {
        Ok(key) => key,
        Err(e) => {
            eprintln!("x0ne-infer egress: --nras-key-file {e}");
            return 101;
        }
    };
    let listener = match listener_from_systemd() {
        Ok(listener) => listener,
        Err(e) => {
            eprintln!("x0ne-infer egress: {e}");
            return 105;
        }
    };
    match serve(listener, Upstream::production(), key).await {
        Ok(()) => eprintln!("x0ne-infer egress: the server stopped"),
        Err(e) => eprintln!("x0ne-infer egress: server error: {e}"),
    }
    106
}

/// `[--nras-key-file <file>]`, else the refusal: an unknown argument is
/// named, never printed if it may be a secret.
fn key_file_of(args: &[String]) -> Result<Option<std::path::PathBuf>, String> {
    let mut key_file = None;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if arg != "--nras-key-file" {
            return Err(format!("unknown argument {}", crate::argv::shown(arg)));
        }
        if key_file.is_some() {
            return Err("--nras-key-file is given twice".into());
        }
        let value = args
            .next()
            .filter(|v| !v.is_empty())
            .ok_or("--nras-key-file needs a value")?;
        key_file = Some(value.into());
    }
    Ok(key_file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attest_v2::fixtures::{counting_decoy, fake_pcs, FakeIntel};
    use crate::attest_v2::TdEvidence as _;
    use crate::nras_http::{
        attest_gpu, fetch_jwks, fetch_pcs_collateral, fetch_pcs_der, Egress, KeyRefused, NrasKey,
        EGRESS_NRAS_ATTEST_URL, EGRESS_NRAS_JWKS_URL, EGRESS_PCS_URL, EGRESS_ROOT_CRL_URL,
    };
    use crate::tcb::{self, PcsUpdate};
    use axum::body::Body;
    use axum::http::{header, HeaderMap, Request, StatusCode};
    use axum::response::{IntoResponse as _, Response};
    use std::sync::atomic::{AtomicU16, Ordering::SeqCst};
    use std::sync::{Arc, Mutex};

    /// Shaped like an NGC key (`nvapi-` and 64 characters); a canary.
    const KEY: &str = "nvapi-CANARY0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKL_-xyz";
    const FMSPC: &str = "00806F050000";
    const AGENT: &str = concat!("x0ne-egress/", env!("CARGO_PKG_VERSION"));

    /// One request as an upstream received it.
    #[derive(Clone, Debug)]
    struct Seen {
        method: String,
        /// The path and the raw query.
        target: String,
        headers: HeaderMap,
        body: Vec<u8>,
    }

    type Log = Arc<Mutex<Vec<Seen>>>;

    /// A fake upstream on the TCP loopback, `http://127.0.0.1:<port>`: it
    /// records each request whole and answers it with `answer`.
    fn fake_upstream<F>(answer: F) -> (String, Log)
    where
        F: Fn(&Seen) -> Response + Clone + Send + Sync + 'static,
    {
        let log: Log = Arc::default();
        let record = log.clone();
        let app = axum::Router::new().fallback(move |req: axum::extract::Request| {
            let (record, answer) = (record.clone(), answer.clone());
            async move {
                let (parts, body) = req.into_parts();
                let seen = Seen {
                    method: parts.method.to_string(),
                    target: parts
                        .uri
                        .path_and_query()
                        .map(ToString::to_string)
                        .unwrap_or_default(),
                    headers: parts.headers,
                    body: axum::body::to_bytes(body, usize::MAX)
                        .await
                        .unwrap()
                        .to_vec(),
                };
                record.lock().unwrap().push(seen.clone());
                answer(&seen)
            }
        });
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (format!("http://{addr}"), log)
    }

    /// What NRAS and PCS answer the engine's fetchers, by path.
    fn engine_answers(seen: &Seen) -> Response {
        match seen.target.split('?').next().unwrap_or_default() {
            "/v4/attest/gpu" => {
                axum::Json(serde_json::json!([["JWT", "o.o.o"], {"GPU-0": "g.g.g"}]))
                    .into_response()
            }
            "/.well-known/jwks.json" => {
                axum::Json(serde_json::json!({"keys": [{"kty": "EC"}]})).into_response()
            }
            "/tdx/certification/v4/tcb" => {
                ([("TCB-Info-Issuer-Chain", "a%20b")], "{}").into_response()
            }
            "/tdx/certification/v4/qe/identity" => {
                ([("SGX-Enclave-Identity-Issuer-Chain", "a%20b")], "{}").into_response()
            }
            _ => vec![0x30u8, 0x01, 0x00].into_response(),
        }
    }

    /// The upstream of a fake at `base`: NRAS's paths, PCS at the base, the
    /// root CA's CRL at `/root.crl`.
    fn upstream_at(base: &str) -> Upstream {
        Upstream {
            nras_attest: format!("{base}/v4/attest/gpu"),
            nras_jwks: format!("{base}/.well-known/jwks.json"),
            pcs_base: base.to_string(),
            root_crl: format!("{base}/root.crl"),
        }
    }

    /// The egress process on a Unix socket, `<dir>/s`, in front of `upstream`:
    /// served as `serve` serves it, with its limits.
    fn egress_before(
        upstream: Upstream,
        key: Option<NrasKey>,
    ) -> (tempfile::TempDir, std::path::PathBuf) {
        egress_limited(router(upstream, key).unwrap(), LIMITS)
    }

    /// `app` served as `serve` serves it, on `<dir>/s`, under `limits`.
    fn egress_limited(
        app: axum::Router,
        limits: Limits,
    ) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("s");
        let listener = tokio::net::UnixListener::bind(&path).unwrap();
        tokio::spawn(serve_with(listener, app, limits));
        (dir, path)
    }

    fn key() -> NrasKey {
        NrasKey::parse(KEY.as_bytes()).unwrap()
    }

    fn one_gpu_request() -> crate::nras_client::AttestRequest {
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

    /// A request as written on the socket: `Host` and nothing else unless
    /// added; the target is sent as it is, never normalised.
    fn request(method: &str, target: &str, body: impl Into<Body>) -> Request<Body> {
        Request::builder()
            .method(method)
            .uri(target)
            .header(header::HOST, "x0ne-egress")
            .body(body.into())
            .unwrap()
    }

    /// `req` on a connection of its own to the socket at `path`: the
    /// answer's status, headers and body.
    async fn send(path: &std::path::Path, req: Request<Body>) -> (StatusCode, HeaderMap, Vec<u8>) {
        let stream = tokio::net::UnixStream::connect(path).await.unwrap();
        let (mut sender, conn) =
            hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream))
                .await
                .unwrap();
        tokio::spawn(conn);
        let (parts, body) = sender.send_request(req).await.unwrap().into_parts();
        let body = axum::body::to_bytes(Body::new(body), usize::MAX)
            .await
            .unwrap();
        (parts.status, parts.headers, body.to_vec())
    }

    /// Each URL the engine builds for the socket (`nras_http::EGRESS_*`),
    /// fetched as the engine fetches it, reaches exactly one upstream
    /// request: its method, its path and its query. The attest call's body
    /// arrives as the engine sent it.
    #[tokio::test]
    async fn egress_routes_each_engine_url_to_its_upstream() {
        let (base, log) = fake_upstream(engine_answers);
        let (_dir, path) = egress_before(upstream_at(&base), None);
        let egress = Egress::socket(&path);
        let (overall, per_gpu) =
            attest_gpu(EGRESS_NRAS_ATTEST_URL, &one_gpu_request(), None, &egress)
                .await
                .unwrap();
        assert_eq!(overall, "o.o.o");
        assert_eq!(per_gpu, vec![("GPU-0".into(), "g.g.g".into())]);
        let jwks = fetch_jwks(EGRESS_NRAS_JWKS_URL, &egress).await.unwrap();
        assert_eq!(jwks["keys"][0]["kty"], "EC");
        for url in [
            tcb::pcs_tcb_url(EGRESS_PCS_URL, FMSPC),
            tcb::pcs_tcb_url_for(EGRESS_PCS_URL, FMSPC, PcsUpdate::Standard),
            tcb::pcs_qe_identity_url(EGRESS_PCS_URL),
        ] {
            let collateral = fetch_pcs_collateral(&url, &egress).await.unwrap();
            assert_eq!(collateral, ("{}".to_string(), "a b".to_string()), "{url}");
        }
        for url in [
            tcb::pcs_pck_crl_url(EGRESS_PCS_URL, "platform"),
            EGRESS_ROOT_CRL_URL.to_string(),
        ] {
            let der = fetch_pcs_der(&url, &egress).await.unwrap();
            assert_eq!(der, [0x30, 0x01, 0x00], "{url}");
        }
        let log = log.lock().unwrap();
        let seen: Vec<String> = log
            .iter()
            .map(|s| format!("{} {}", s.method, s.target))
            .collect();
        assert_eq!(
            seen,
            [
                "POST /v4/attest/gpu",
                "GET /.well-known/jwks.json",
                "GET /tdx/certification/v4/tcb?fmspc=00806F050000&update=early",
                "GET /tdx/certification/v4/tcb?fmspc=00806F050000&update=standard",
                "GET /tdx/certification/v4/qe/identity?update=early",
                "GET /sgx/certification/v4/pckcrl?ca=platform&encoding=der",
                "GET /root.crl",
            ]
        );
        let posted: serde_json::Value = serde_json::from_slice(&log[0].body).unwrap();
        assert_eq!(posted, serde_json::to_value(one_gpu_request()).unwrap());
    }

    /// The engine's live check of the platform (tcbInfo and QE identity at
    /// both updates, the PCK CRL, the root CA's CRL) passes through the
    /// egress process to a fake Intel PCS on TCP, under the production policy.
    #[tokio::test]
    async fn egress_engine_live_check_passes_through_it() {
        const NOW: u64 = crate::gce_endorsement::tests::NOW;
        const PROD: crate::tcb::TcbPolicy = crate::tcb::TcbPolicy::production();
        let intel = FakeIntel::new();
        let pcs = fake_pcs(&intel, Some(NOW)).await;
        let (decoy, dialed) = counting_decoy();
        let upstream = Upstream {
            nras_attest: format!("{decoy}/v4/attest/gpu"),
            nras_jwks: format!("{decoy}/.well-known/jwks.json"),
            pcs_base: pcs.base_url.clone(),
            root_crl: pcs.root_crl_url.clone(),
        };
        let (_dir, path) = egress_before(upstream, None);
        let q = intel.quote(&[0x5a; 64], &[7; 48], &[[0; 48]; 4], [0; 8]);
        let (platform, qe) = crate::tcb_standing::verify_platform_live(
            &q,
            EGRESS_PCS_URL,
            EGRESS_ROOT_CRL_URL,
            &Egress::socket(&path),
            &intel.anchor(),
            &PROD,
            NOW,
        )
        .await
        .expect("fresh collateral, through the egress process");
        assert!(platform.accepted() && qe.accepted());
        assert_eq!(dialed.load(SeqCst), 0, "NRAS dialed by a PCS check");
    }

    /// SECURITY: a request the engine never sends reaches no upstream. Each
    /// row gets its status; the upstream counts no request.
    #[tokio::test]
    async fn egress_refuses_what_is_not_in_its_table() {
        let (base, log) = fake_upstream(engine_answers);
        let (_dir, path) = egress_before(upstream_at(&base), Some(key()));
        let tcb = "/pcs/tdx/certification/v4/tcb";
        let rows: [(&str, String, &str, StatusCode); 14] = [
            ("GET", "/".into(), "", StatusCode::NOT_FOUND),
            (
                "GET",
                "/nras/attest".into(),
                "",
                StatusCode::METHOD_NOT_ALLOWED,
            ),
            (
                "POST",
                "/nras/jwks".into(),
                "",
                StatusCode::METHOD_NOT_ALLOWED,
            ),
            // 11 hex digits.
            (
                "GET",
                format!("{tcb}?fmspc=00806F05000&update=early"),
                "",
                StatusCode::BAD_REQUEST,
            ),
            // A parameter more.
            (
                "GET",
                format!("{tcb}?fmspc=00806F050000&update=early&x=1"),
                "",
                StatusCode::BAD_REQUEST,
            ),
            // Reordered.
            (
                "GET",
                format!("{tcb}?update=early&fmspc=00806F050000"),
                "",
                StatusCode::BAD_REQUEST,
            ),
            // No query where one is required.
            (
                "GET",
                "/pcs/tdx/certification/v4/qe/identity".into(),
                "",
                StatusCode::BAD_REQUEST,
            ),
            (
                "GET",
                "/pcs/sgx/certification/v4/pckcrl?ca=root&encoding=der".into(),
                "",
                StatusCode::BAD_REQUEST,
            ),
            // A query where none is taken.
            (
                "GET",
                "/intel/root-crl?x".into(),
                "",
                StatusCode::BAD_REQUEST,
            ),
            ("GET", "/pcs/../nras/jwks".into(), "", StatusCode::NOT_FOUND),
            ("GET", "/nras/jwks/".into(), "", StatusCode::NOT_FOUND),
            // An encoded `?`.
            (
                "GET",
                format!("{tcb}%3Ffmspc=00806F050000&update=early"),
                "",
                StatusCode::NOT_FOUND,
            ),
            // A body on a GET.
            ("GET", "/nras/jwks".into(), "abc", StatusCode::BAD_REQUEST),
            // Not a JSON object.
            (
                "POST",
                "/nras/attest".into(),
                "[1]",
                StatusCode::BAD_REQUEST,
            ),
        ];
        for (method, target, body, want) in rows {
            let mut req = request(method, &target, body.to_string());
            if !body.is_empty() {
                req.headers_mut()
                    .insert(header::CONTENT_LENGTH, body.len().into());
            }
            let (got, _, _) = send(&path, req).await;
            assert_eq!(got, want, "{method} {target} body {body:?}");
        }
        assert_eq!(log.lock().unwrap().len(), 0, "requests upstream");
    }

    /// SECURITY: no header of the caller goes upstream. The attest call
    /// carries the key the egress process holds, as the one Authorization,
    /// and the upstream's own Host; the JWKS call carries no Authorization.
    #[tokio::test]
    async fn egress_holds_the_key_and_drops_the_callers_headers() {
        let (base, log) = fake_upstream(engine_answers);
        let port = base.rsplit(':').next().unwrap().to_string();
        let (_dir, path) = egress_before(upstream_at(&base), Some(key()));
        let mut req = request(
            "POST",
            "/nras/attest",
            serde_json::to_vec(&one_gpu_request()).unwrap(),
        );
        for (name, value) in [
            ("authorization", "Bearer caller-token"),
            ("host", "evil.example"),
            ("cookie", "a=b"),
            ("x-forwarded-for", "1.2.3.4"),
        ] {
            req.headers_mut().insert(name, value.parse().unwrap());
        }
        assert_eq!(send(&path, req).await.0, StatusCode::OK);
        let mut jwks = request("GET", "/nras/jwks", Body::empty());
        jwks.headers_mut()
            .insert("authorization", "Bearer caller-token".parse().unwrap());
        assert_eq!(send(&path, jwks).await.0, StatusCode::OK);

        let log = log.lock().unwrap();
        let all = |h: &HeaderMap, name: &str| -> Vec<String> {
            h.get_all(name)
                .iter()
                .map(|v| v.to_str().unwrap().to_string())
                .collect()
        };
        let names = |h: &HeaderMap| -> Vec<String> {
            let mut n: Vec<String> = h.keys().map(ToString::to_string).collect();
            n.sort();
            n
        };
        let (post, get) = (&log[0].headers, &log[1].headers);
        assert_eq!(all(post, "authorization"), [format!("Bearer {KEY}")]);
        assert_eq!(all(post, "host"), [format!("127.0.0.1:{port}")]);
        assert_eq!(all(post, "content-type"), ["application/json"]);
        assert_eq!(all(post, "user-agent"), [AGENT]);
        assert_eq!(
            names(post),
            [
                "accept",
                "authorization",
                "content-length",
                "content-type",
                "host",
                "user-agent"
            ]
        );
        assert_eq!(all(get, "host"), [format!("127.0.0.1:{port}")]);
        assert_eq!(all(get, "user-agent"), [AGENT]);
        assert_eq!(names(get), ["accept", "host", "user-agent"]);
    }

    /// NRAS refusing the key the egress process holds (401, 403) reaches the
    /// engine as a refused key (103), said without the key, which NRAS's
    /// words repeat. Without a key held, the same answer is a 502: the
    /// engine's NRAS call fails with 75, which a later start may pass,
    /// never 103.
    #[tokio::test]
    async fn egress_upstream_401_403() {
        let status = Arc::new(AtomicU16::new(401));
        let answer = {
            let status = status.clone();
            move |seen: &Seen| -> Response {
                if seen.target != "/v4/attest/gpu" {
                    return engine_answers(seen);
                }
                let auth = seen
                    .headers
                    .get(header::AUTHORIZATION)
                    .map(|v| v.to_str().unwrap().to_string());
                let code = StatusCode::from_u16(status.load(SeqCst)).unwrap();
                (code, format!("refused: {auth:?}")).into_response()
            }
        };
        let (base, _log) = fake_upstream(answer);
        let (_held, with_key) = egress_before(upstream_at(&base), Some(key()));
        let (_none, keyless) = egress_before(upstream_at(&base), None);
        for code in [401u16, 403] {
            status.store(code, SeqCst);
            let err = attest_gpu(
                EGRESS_NRAS_ATTEST_URL,
                &one_gpu_request(),
                None,
                &Egress::socket(&with_key),
            )
            .await
            .unwrap_err();
            let said = format!("{err:#}");
            assert!(err.downcast_ref::<KeyRefused>().is_some(), "{said}");
            assert!(said.contains(&code.to_string()), "{said}");
            assert!(said.contains("(key not printed)"), "{said}");
            assert!(!said.contains("CANARY"), "{said}");

            let (got, _, body) = send(&keyless, request("POST", "/nras/attest", "{}")).await;
            assert_eq!(got, StatusCode::BAD_GATEWAY);
            assert_eq!(
                String::from_utf8(body).unwrap(),
                format!(
                    "NRAS answered {}; this egress process holds no key",
                    StatusCode::from_u16(code).unwrap()
                )
            );
            let source = crate::attest_v2::SystemEvidence {
                nras_url: EGRESS_NRAS_ATTEST_URL.into(),
                nras_jwks_url: EGRESS_NRAS_JWKS_URL.into(),
                nras_key: None,
                gpu_arch: "HOPPER".into(),
                egress: Egress::socket(&keyless),
            };
            let evidence = one_gpu_request().evidence_list;
            let e = source.nras(&[7; 32], &evidence).await.unwrap_err();
            assert_eq!(e.code, 75, "{}", e.message);
        }
    }

    /// The answer keeps its status and five headers at most: here the four
    /// of them the upstream sent, beside hyper's framing.
    #[tokio::test]
    async fn egress_passes_only_the_kept_response_headers() {
        let sent = [
            ("content-type", "application/json"),
            ("date", "Tue, 24 Nov 2026 10:00:00 GMT"),
            ("tcb-info-issuer-chain", "a%20b"),
            ("sgx-pck-crl-issuer-chain", "c%20d"),
            ("set-cookie", "s=1"),
            ("location", "http://127.0.0.1:1/x"),
            ("x-other", "1"),
        ];
        let (base, _log) = fake_upstream(move |_: &Seen| (sent, "{}").into_response());
        let (_dir, path) = egress_before(upstream_at(&base), None);
        let target = format!("/pcs/tdx/certification/v4/tcb?fmspc={FMSPC}&update=early");
        let (status, headers, body) = send(&path, request("GET", &target, Body::empty())).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, b"{}");
        let mut names: Vec<&str> = headers
            .keys()
            .map(axum::http::HeaderName::as_str)
            .filter(|n| !matches!(*n, "content-length" | "transfer-encoding"))
            .collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "content-type",
                "date",
                "sgx-pck-crl-issuer-chain",
                "tcb-info-issuer-chain"
            ],
            "{headers:?}"
        );
        for (name, value) in &sent[..4] {
            assert_eq!(headers[*name], *value, "{name}");
        }
    }

    /// A redirect upstream is an answer: passed on without its `Location`,
    /// never followed.
    #[tokio::test]
    async fn egress_follows_no_redirect() {
        let (decoy, dialed) = counting_decoy();
        let location = format!("{decoy}/.well-known/jwks.json");
        let (base, _log) = fake_upstream(move |_: &Seen| {
            (StatusCode::FOUND, [(header::LOCATION, location.clone())]).into_response()
        });
        let (_dir, path) = egress_before(upstream_at(&base), None);
        let (status, headers, _) = send(&path, request("GET", "/nras/jwks", Body::empty())).await;
        assert_eq!(status, StatusCode::FOUND);
        assert!(headers.get(header::LOCATION).is_none(), "{headers:?}");
        assert_eq!(dialed.load(SeqCst), 0, "the redirect followed");
    }

    /// A request body over the cap is refused before anything leaves; an
    /// upstream body over it is a 502. Exactly the cap passes both ways.
    #[tokio::test]
    async fn egress_caps_bodies_at_4_mib() {
        let (base, log) = fake_upstream(|seen: &Seen| match seen.target.as_str() {
            "/.well-known/jwks.json" => vec![b' '; MAX_BODY_BYTES + 1].into_response(),
            "/root.crl" => vec![b' '; MAX_BODY_BYTES].into_response(),
            _ => engine_answers(seen),
        });
        let (_dir, path) = egress_before(upstream_at(&base), None);
        let over = vec![b' '; MAX_BODY_BYTES + 1];
        let (status, _, _) = send(&path, request("POST", "/nras/attest", over)).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(log.lock().unwrap().len(), 0, "requests upstream");
        // A JSON object of exactly the cap.
        let mut exact = b"{\"a\":\"".to_vec();
        exact.resize(MAX_BODY_BYTES - 2, b' ');
        exact.extend_from_slice(b"\"}");
        let (status, _, _) = send(&path, request("POST", "/nras/attest", exact)).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(log.lock().unwrap()[0].body.len(), MAX_BODY_BYTES);

        let (status, _, _) = send(&path, request("GET", "/nras/jwks", Body::empty())).await;
        assert_eq!(status, StatusCode::BAD_GATEWAY);
        let (status, _, body) = send(&path, request("GET", "/intel/root-crl", Body::empty())).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body.len(), MAX_BODY_BYTES);
    }

    /// The cap holds on what is sent, after the redaction: a 16-byte key
    /// becomes 17 bytes, so an upstream body of exactly the cap made of the
    /// key would pass it. That is a 502 with no byte of the body, never a
    /// truncation. A redacted body that stays under the cap is passed.
    #[tokio::test]
    async fn egress_redacted_body_keeps_the_4_mib_cap() {
        const SIXTEEN: &str = "k3y-Of-16-bytes!";
        assert_eq!(SIXTEEN.len(), 16);
        let (base, _log) = fake_upstream(|seen: &Seen| match seen.target.as_str() {
            "/.well-known/jwks.json" => SIXTEEN
                .repeat(MAX_BODY_BYTES / SIXTEEN.len())
                .into_response(),
            _ => format!("a{SIXTEEN}b{SIXTEEN}").into_response(),
        });
        let key = NrasKey::parse(SIXTEEN.as_bytes()).unwrap();
        let (_dir, path) = egress_before(upstream_at(&base), Some(key));
        let (status, _, body) = send(&path, request("GET", "/nras/jwks", Body::empty())).await;
        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert!(!String::from_utf8_lossy(&body).contains(SIXTEEN));
        assert!(
            body.len() < 4096,
            "an error text, not the body: {}",
            body.len()
        );
        assert!(!body.windows(17).any(|w| w == b"(key not printed)"));
        let (status, _, body) = send(&path, request("GET", "/intel/root-crl", Body::empty())).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, b"a(key not printed)b(key not printed)");
    }

    /// An upstream that does not answer in time is a 504; one that cannot
    /// be reached, a 502.
    #[tokio::test]
    async fn egress_upstream_timeout_is_504_and_unreachable_502() {
        // Accepted by the kernel, never answered.
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", silent.local_addr().unwrap());
        let app = router_with(
            upstream_at(&base),
            None,
            std::time::Duration::from_millis(300),
            BODY_TIMEOUT,
        )
        .unwrap();
        let (_dir, path) = egress_limited(app, LIMITS);
        let (status, _, _) = send(&path, request("GET", "/nras/jwks", Body::empty())).await;
        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
        drop(silent);

        let closed = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        let (_dir, path) = egress_before(upstream_at(&format!("http://{closed}")), None);
        let (status, _, _) = send(&path, request("GET", "/nras/jwks", Body::empty())).await;
        assert_eq!(status, StatusCode::BAD_GATEWAY);
    }

    /// The upstream is https, unless every URL is plain http to a loopback
    /// address (the tests); anything else is refused before serving.
    #[test]
    fn egress_upstream_is_https_unless_all_on_the_loopback() {
        let production = Upstream::production();
        assert_eq!(production.nras_attest, crate::nras_client::NRAS_URL);
        assert_eq!(production.nras_jwks, crate::nras_client::NRAS_JWKS_URL);
        assert_eq!(production.pcs_base, crate::tcb::PCS_BASE_URL);
        assert_eq!(production.root_crl, crate::tcb::INTEL_SGX_ROOT_CA_CRL_URL);
        assert!(router(production, None).is_ok());
        assert!(router(upstream_at("http://127.0.0.1:1"), None).is_ok());
        assert!(router(upstream_at("http://[::1]:1"), None).is_ok());
        let mixed = Upstream {
            root_crl: "http://127.0.0.1:1/root.crl".into(),
            ..Upstream::production()
        };
        for refused in [
            mixed,
            upstream_at("http://example.com"),
            upstream_at("http://localhost:1"),
            upstream_at("ftp://127.0.0.1:1"),
            upstream_at("not a url"),
        ] {
            assert!(router(refused.clone(), None).is_err(), "{refused:?}");
        }
    }

    /// A connection to the socket at `path` that stays open until dropped.
    async fn connection(
        path: &std::path::Path,
    ) -> (
        hyper::client::conn::http1::SendRequest<Body>,
        tokio::task::JoinHandle<()>,
    ) {
        let stream = tokio::net::UnixStream::connect(path).await.unwrap();
        let (sender, conn) =
            hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream))
                .await
                .unwrap();
        (
            sender,
            tokio::spawn(async move {
                let _ = conn.await;
            }),
        )
    }

    /// `GET /nras/jwks` on `sender`: the status, once the body is read.
    async fn jwks_on(sender: &mut hyper::client::conn::http1::SendRequest<Body>) -> StatusCode {
        sender.ready().await.unwrap();
        let answer = sender
            .send_request(request("GET", "/nras/jwks", Body::empty()))
            .await
            .unwrap();
        let status = answer.status();
        axum::body::to_bytes(Body::new(answer.into_body()), usize::MAX)
            .await
            .unwrap();
        status
    }

    /// A caller that sends half a request line and stalls is cut at the head
    /// timer: the connection closes, and nothing goes upstream.
    #[tokio::test]
    async fn egress_cuts_a_head_that_stalls() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let (base, log) = fake_upstream(engine_answers);
        let head = Duration::from_millis(300);
        let (_dir, path) = egress_limited(
            router(upstream_at(&base), None).unwrap(),
            Limits { head, ..LIMITS },
        );
        let mut stalled = tokio::net::UnixStream::connect(&path).await.unwrap();
        let t = std::time::Instant::now();
        stalled.write_all(b"GET /nras/jw").await.unwrap();
        let mut answer = Vec::new();
        let closed =
            tokio::time::timeout(Duration::from_secs(5), stalled.read_to_end(&mut answer)).await;
        assert!(closed.is_ok(), "half a request line still open after 5 s");
        assert!(
            t.elapsed() >= head / 2,
            "closed after {:?}, before the head timer",
            t.elapsed()
        );
        assert_eq!(log.lock().unwrap().len(), 0);
    }

    /// A head whose body stalls is answered 408 at the body deadline, and
    /// nothing goes upstream.
    #[tokio::test]
    async fn egress_answers_408_to_a_body_that_stalls() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let (base, log) = fake_upstream(engine_answers);
        let deadline = Duration::from_millis(300);
        let app = router_with(upstream_at(&base), None, UPSTREAM_TIMEOUT, deadline).unwrap();
        let (_dir, path) = egress_limited(app, LIMITS);
        let mut stalled = tokio::net::UnixStream::connect(&path).await.unwrap();
        stalled
            .write_all(
                b"POST /nras/attest HTTP/1.1\r\nHost: x0ne-egress\r\nContent-Length: 100\r\n\r\n{\"a\"",
            )
            .await
            .unwrap();
        let t = std::time::Instant::now();
        let mut answer = vec![0u8; 1024];
        let read = tokio::time::timeout(Duration::from_secs(5), stalled.read(&mut answer)).await;
        let n = read
            .expect("a stalled body still unanswered after 5 s")
            .unwrap();
        let answer = String::from_utf8_lossy(&answer[..n]);
        assert!(answer.starts_with("HTTP/1.1 408 "), "{answer}");
        assert!(
            t.elapsed() >= deadline / 2,
            "answered after {:?}, before the deadline",
            t.elapsed()
        );
        assert_eq!(log.lock().unwrap().len(), 0);
    }

    /// Past its cap of connections the egress process accepts none: the next
    /// waits, unanswered, while those within the cap are served, and is
    /// served once one of them closes.
    #[tokio::test]
    async fn egress_serves_its_cap_of_connections_and_the_next_waits() {
        let (base, log) = fake_upstream(engine_answers);
        let app = router(upstream_at(&base), None).unwrap();
        let (_dir, path) = egress_limited(
            app,
            Limits {
                connections: 2,
                ..LIMITS
            },
        );
        let (mut first, first_conn) = connection(&path).await;
        let (mut second, _second_conn) = connection(&path).await;
        assert_eq!(jwks_on(&mut first).await, StatusCode::OK);
        assert_eq!(jwks_on(&mut second).await, StatusCode::OK);
        let (mut third, _third_conn) = connection(&path).await;
        let waiting = tokio::spawn(async move { jwks_on(&mut third).await });
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(
            !waiting.is_finished(),
            "a third connection was answered past a cap of 2"
        );
        assert_eq!(
            jwks_on(&mut second).await,
            StatusCode::OK,
            "a connection within the cap is served meanwhile"
        );
        drop(first);
        first_conn.abort();
        let status = tokio::time::timeout(Duration::from_secs(5), waiting)
            .await
            .expect("the third still waits after one closed")
            .unwrap();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(log.lock().unwrap().len(), 4);
    }

    /// With a key held, every answer of the attest call leaves without it, a
    /// success too: NRAS echoing the `Authorization` header in a 200 does not
    /// hand the key to the caller. An answer without the key passes byte for
    /// byte, UTF-8 or not.
    #[tokio::test]
    async fn egress_redacts_the_key_from_every_attest_answer() {
        let (base, _log) = fake_upstream(|seen: &Seen| {
            if seen.body == br#"{"echo":true}"# {
                let echoed = seen.headers[header::AUTHORIZATION]
                    .to_str()
                    .unwrap()
                    .to_owned();
                axum::Json(serde_json::json!({ "echo": echoed })).into_response()
            } else {
                vec![0xffu8, 0xfe, b'{', b'}'].into_response()
            }
        });
        let (_dir, path) = egress_before(upstream_at(&base), Some(key()));
        let (status, _, body) =
            send(&path, request("POST", "/nras/attest", r#"{"echo":true}"#)).await;
        assert_eq!(status, StatusCode::OK);
        let body = String::from_utf8(body).unwrap();
        assert!(!body.contains("CANARY"), "{body}");
        assert!(body.contains("Bearer (key not printed)"), "{body}");
        let (status, _, body) = send(&path, request("POST", "/nras/attest", "{}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, [0xffu8, 0xfe, b'{', b'}']);
    }

    /// fd 3 is checked as a raw descriptor, before anything owns it: only a
    /// listening Unix stream socket passes. A listening TCP socket, a Unix
    /// socket that does not listen, a datagram socket and a file are refused,
    /// and the check closes none of them.
    #[test]
    fn egress_takes_only_a_listening_unix_stream_socket() {
        use std::os::fd::AsRawFd as _;
        let dir = tempfile::tempdir().unwrap();
        let unix = std::os::unix::net::UnixListener::bind(dir.path().join("s")).unwrap();
        let tcp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (stream, _peer) = std::os::unix::net::UnixStream::pair().unwrap();
        let datagram = std::os::unix::net::UnixDatagram::unbound().unwrap();
        let file = std::fs::File::create(dir.path().join("f")).unwrap();
        assert_eq!(listening_stream(unix.as_raw_fd()), Ok(()));
        for (what, fd) in [
            ("a listening TCP socket", tcp.as_raw_fd()),
            ("a Unix socket that does not listen", stream.as_raw_fd()),
            ("a Unix datagram socket", datagram.as_raw_fd()),
            ("a file", file.as_raw_fd()),
        ] {
            assert!(listening_stream(fd).is_err(), "{what}: taken");
            // SAFETY: F_GETFD reads the descriptor's flags and writes nothing.
            assert_ne!(
                unsafe { libc::fcntl(fd, libc::F_GETFD) },
                -1,
                "{what}: closed"
            );
        }
    }

    /// fd 3 is taken once in a process: a second call is refused and leaves
    /// the first listener as it was, still accepting. Run in a child process
    /// started as systemd starts the egress, with a listening socket as its
    /// fd 3; this test, started again with `FD3_SOCKET` set, is that child.
    #[tokio::test]
    async fn egress_takes_fd_3_once() {
        const FD3_SOCKET: &str = "X0NE_TEST_EGRESS_FD3_SOCKET";
        if let Some(socket) = std::env::var_os(FD3_SOCKET) {
            let first = listener_from_systemd().expect("the first call takes fd 3");
            match listener_from_systemd() {
                Ok(second) => {
                    // Two owners of fd 3: leave the closing to the first.
                    std::mem::forget(second);
                    panic!("the second call returned a listener: fd 3 has two owners");
                }
                Err(e) => assert_eq!(e, "fd 3 is already taken in this process"),
            }
            let _caller = tokio::net::UnixStream::connect(&socket)
                .await
                .expect("a connection to the socket");
            tokio::time::timeout(Duration::from_secs(5), first.accept())
                .await
                .expect("the first listener accepts within 5 s")
                .expect("the first listener accepts");
            return;
        }
        use std::os::fd::AsRawFd as _;
        use std::os::unix::process::CommandExt as _;
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("s");
        let listener = std::os::unix::net::UnixListener::bind(&socket).unwrap();
        let fd = listener.as_raw_fd();
        let mut child = std::process::Command::new("sh");
        child
            .arg("-c")
            .arg("LISTEN_PID=$$ LISTEN_FDS=1 exec \"$0\" \"$@\"")
            .arg(std::env::current_exe().unwrap())
            .args([
                "egress::tests::egress_takes_fd_3_once",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(FD3_SOCKET, &socket)
            .stdin(std::process::Stdio::null());
        // SAFETY: between fork and exec, only async-signal-safe calls (dup2,
        // fcntl) on a descriptor this process holds open.
        unsafe {
            child.pre_exec(move || {
                if fd == 3 {
                    // Already fd 3: clear the close-on-exec flag std set.
                    let flags = libc::fcntl(3, libc::F_GETFD);
                    if flags == -1 || libc::fcntl(3, libc::F_SETFD, flags & !libc::FD_CLOEXEC) == -1
                    {
                        return Err(std::io::Error::last_os_error());
                    }
                } else if libc::dup2(fd, 3) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let out = child.output().unwrap();
        let said = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.status.success(), "the child failed:\n{said}");
        assert!(said.contains("1 passed"), "the child ran no test:\n{said}");
    }

    /// With a key held, a kept header value or a body that carries the key
    /// leaves without it: on the attest call, where NRAS could echo the
    /// `Authorization` header, as on any other route, a success included.
    #[tokio::test]
    async fn egress_redacts_the_key_from_the_kept_headers() {
        let (base, _log) = fake_upstream(|seen: &Seen| {
            let echoed = seen
                .headers
                .get(header::AUTHORIZATION)
                .map_or_else(|| KEY.to_owned(), |v| v.to_str().unwrap().to_owned());
            (
                [
                    ("TCB-Info-Issuer-Chain", format!("chain {echoed}")),
                    ("Content-Type", format!("application/json; v=\"{echoed}\"")),
                ],
                format!("{{\"echo\":\"{echoed}\"}}"),
            )
                .into_response()
        });
        let (_dir, path) = egress_before(upstream_at(&base), Some(key()));
        for (method, target, body, chain) in [
            (
                "POST",
                "/nras/attest",
                "{}",
                "chain Bearer (key not printed)",
            ),
            ("GET", "/nras/jwks", "", "chain (key not printed)"),
        ] {
            let (status, headers, got) = send(&path, request(method, target, body)).await;
            assert_eq!(status, StatusCode::OK, "{target}");
            let got = String::from_utf8(got).unwrap();
            assert!(!got.contains("CANARY"), "{target}: {got}");
            assert!(got.contains("(key not printed)"), "{target}: {got}");
            assert!(
                !format!("{headers:?}").contains("CANARY"),
                "{target}: {headers:?}"
            );
            assert_eq!(headers["tcb-info-issuer-chain"], chain, "{target}");
            assert!(
                headers[header::CONTENT_TYPE]
                    .to_str()
                    .unwrap()
                    .contains("(key not printed)"),
                "{target}: {headers:?}"
            );
        }
    }

    /// An answer whose `Content-Encoding` is not `identity` is refused with
    /// 502, and none of its body passes: a key inside an encoded body would
    /// pass the redaction. `identity`, in any case, passes.
    #[tokio::test]
    async fn egress_refuses_an_encoded_answer() {
        let (base, log) = fake_upstream(|seen: &Seen| {
            let coding = match seen.target.split('?').next().unwrap_or_default() {
                "/.well-known/jwks.json" => "gzip",
                "/tdx/certification/v4/tcb" => "identity, br",
                "/v4/attest/gpu" => "Identity",
                _ => "",
            };
            ([(header::CONTENT_ENCODING, coding)], format!("body {KEY}")).into_response()
        });
        let (_dir, path) = egress_before(upstream_at(&base), Some(key()));
        for (method, target, body) in [
            ("GET", "/nras/jwks", ""),
            (
                "GET",
                "/pcs/tdx/certification/v4/tcb?fmspc=00806F050000&update=early",
                "",
            ),
            ("GET", "/intel/root-crl", ""),
        ] {
            let (status, headers, got) = send(&path, request(method, target, body)).await;
            let got = String::from_utf8_lossy(&got);
            assert_eq!(status, StatusCode::BAD_GATEWAY, "{target}: {got}");
            assert!(!got.contains("body "), "{target}: its body passed: {got}");
            assert!(headers.get(header::CONTENT_ENCODING).is_none(), "{target}");
        }
        let (status, _, got) = send(&path, request("POST", "/nras/attest", "{}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(got, b"body (key not printed)");
        assert_eq!(log.lock().unwrap().len(), 4);
    }

    /// A fake upstream on the TCP loopback that writes `answer`, raw, on each
    /// connection once a request head has arrived, then closes it: what
    /// axum's fake cannot send, a transfer coding.
    fn raw_upstream(answer: &'static [u8]) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        tokio::spawn(async move {
            use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
            loop {
                let Ok((mut tcp, _)) = listener.accept().await else {
                    continue;
                };
                tokio::spawn(async move {
                    let mut head = Vec::new();
                    let mut buf = [0u8; 1024];
                    while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                        match tcp.read(&mut buf).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => head.extend_from_slice(&buf[..n]),
                        }
                    }
                    let _ = tcp.write_all(answer).await;
                    let _ = tcp.shutdown().await;
                });
            }
        });
        format!("http://{addr}")
    }

    /// An answer with a transfer coding other than `chunked`, or with
    /// `chunked` listed more than once, is refused with 502 and none of its
    /// body passes: hyper takes one `chunked` off and nothing else, so any
    /// other coding, a second `chunked` too, would carry its bytes past the
    /// redaction. `chunked` listed once passes, its body byte for byte.
    #[tokio::test]
    async fn egress_refuses_a_transfer_coded_answer() {
        let mut got = Vec::new();
        for (case, answer) in [
            (
                "gzip, chunked",
                &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n\r\n8\r\nbody xyz\r\n0\r\n\r\n"[..],
            ),
            (
                "gzip, close-delimited",
                &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\nConnection: close\r\n\r\nbody xyz"[..],
            ),
            (
                "chunked",
                &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n8\r\nbody xyz\r\n0\r\n\r\n"[..],
            ),
            (
                "chunked, chunked",
                &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, chunked\r\n\r\n17\r\n4\r\nbody\r\n4\r\n xyz\r\n0\r\n\r\n\r\n0\r\n\r\n"[..],
            ),
            (
                "chunked on two lines",
                &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n17\r\n4\r\nbody\r\n4\r\n xyz\r\n0\r\n\r\n\r\n0\r\n\r\n"[..],
            ),
        ] {
            let base = raw_upstream(answer);
            let (_dir, path) = egress_before(upstream_at(&base), None);
            let (status, _, body) = send(&path, request("GET", "/nras/jwks", Body::empty())).await;
            // The whole body the caller got: a refusal carries the
            // egress's own sentence and no byte of the upstream's.
            got.push((
                case,
                status.as_u16(),
                String::from_utf8_lossy(&body).into_owned(),
            ));
        }
        let refused = "the upstream answer is transfer-coded";
        assert_eq!(
            got,
            [
                ("gzip, chunked", 502, refused.to_owned()),
                ("gzip, close-delimited", 502, refused.to_owned()),
                ("chunked", 200, "body xyz".to_owned()),
                ("chunked, chunked", 502, refused.to_owned()),
                ("chunked on two lines", 502, refused.to_owned()),
            ]
        );
    }

    /// The key is replaced on bytes: in a body or a kept header value that is
    /// not UTF-8, only the key's bytes change and every other byte is left as
    /// it was (a DER route, where such bodies are the rule).
    #[tokio::test]
    async fn egress_replaces_only_the_keys_bytes() {
        fn around(middle: &[u8]) -> Vec<u8> {
            [&[0x30, 0x82, 0xff][..], middle, &[0xfe, 0x80, 0x00]].concat()
        }
        fn chain(middle: &[u8]) -> Vec<u8> {
            [&b"\xff "[..], middle, &b" \x80"[..]].concat()
        }
        let (base, _log) = fake_upstream(|_: &Seen| {
            let value = HeaderValue::from_bytes(&chain(KEY.as_bytes())).unwrap();
            (
                [(
                    header::HeaderName::from_static("tcb-info-issuer-chain"),
                    value,
                )],
                around(KEY.as_bytes()),
            )
                .into_response()
        });
        let (_dir, path) = egress_before(upstream_at(&base), Some(key()));
        let (status, headers, body) =
            send(&path, request("GET", "/intel/root-crl", Body::empty())).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, around(b"(key not printed)"));
        assert_eq!(
            headers["tcb-info-issuer-chain"].as_bytes(),
            chain(b"(key not printed)")
        );
    }

    /// The tests of this module held on the host's clock: `make ci` runs them
    /// alone, one at a time, in steps of their own (`test-timing*`,
    /// ci/inside.sh); the steps that run tests at once skip them: a host whose
    /// CPUs are all taken can fail them with nothing wrong in the code.
    mod host_clock {
        use super::*;

        /// Callers that pipeline requests and stop reading hold every place, and
        /// hyper times no answer: the connection deadline frees them. 16 such
        /// callers, each answer 2 MiB (more than a socket's buffer, so its write
        /// stalls), then a 17th that reads is served within the deadline plus
        /// 2 s of its coming, and a stalled caller finds its connection closed
        /// short of its answers.
        #[tokio::test]
        async fn egress_frees_a_place_held_by_a_caller_that_stops_reading() {
            use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
            const ANSWER: usize = 2 * 1024 * 1024;
            let (base, _log) = fake_upstream(|_: &Seen| vec![b'k'; ANSWER].into_response());
            let life = Duration::from_secs(1);
            let (_dir, path) = egress_limited(
                router(upstream_at(&base), None).unwrap(),
                Limits { life, ..LIMITS },
            );
            let mut stalled = Vec::new();
            for _ in 0..MAX_CONNECTIONS {
                let mut caller = tokio::net::UnixStream::connect(&path).await.unwrap();
                caller
                    .write_all(
                        "GET /nras/jwks HTTP/1.1\r\nHost: x0ne-egress\r\n\r\n"
                            .repeat(2)
                            .as_bytes(),
                    )
                    .await
                    .unwrap();
                stalled.push(caller);
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
            let came = std::time::Instant::now();
            let (mut reader, _conn) = connection(&path).await;
            let served =
                tokio::time::timeout(life + Duration::from_secs(2), jwks_on(&mut reader)).await;
            assert_eq!(
                served.ok(),
                Some(StatusCode::OK),
                "the 17th caller still waits {:?} after it came, with a connection deadline of {life:?}",
                came.elapsed()
            );
            let mut got = Vec::new();
            let closed =
                tokio::time::timeout(Duration::from_secs(5), stalled[0].read_to_end(&mut got))
                    .await;
            assert!(
                closed.is_ok(),
                "a stalled caller's connection is still open"
            );
            assert!(
                got.len() < 2 * ANSWER,
                "{} bytes: both answers went out",
                got.len()
            );
        }
    }
}
