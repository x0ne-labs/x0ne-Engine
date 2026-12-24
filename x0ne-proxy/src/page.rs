//! The chat page of the `x0ne-proxy` binary: three files compiled in (`chat/`), served at `/` by
//! [`crate::proxy::router_with_chat`]. A client of the local API like any other. The files hold
//! no secret: served as every route is, to this listener's own address and origin alone, and
//! without the local token the API asks for.

use crate::proxy::Proxy;
use axum::http::{header, HeaderName, HeaderValue};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use std::sync::Arc;

/// The page, its style and its script, as compiled in.
pub const INDEX_HTML: &str = include_str!("../chat/index.html");
pub const CHAT_CSS: &str = include_str!("../chat/chat.css");
pub const CHAT_JS: &str = include_str!("../chat/chat.js");

/// What the page may do, whatever its script holds: load this origin's script and style, ask
/// this origin, and nothing else. No inline script or style, no image, no font, no frame, no
/// form posted, no page that frames it, no string made into markup or script.
pub const CSP: &str = "default-src 'none'; script-src 'self'; style-src 'self'; \
    connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; \
    require-trusted-types-for 'script'; trusted-types 'none'";

/// Sent with each of the three files. `no-store`: the browser keeps no copy, so the page shown
/// is the running binary's. The last two keep a page of another origin from embedding a file
/// or holding a handle on the tab. No `Access-Control-*` header is among them, nor anywhere.
pub const HEADERS: [(&str, &str); 7] = [
    ("content-security-policy", CSP),
    ("x-content-type-options", "nosniff"),
    ("x-frame-options", "DENY"),
    ("referrer-policy", "no-referrer"),
    ("cache-control", "no-store"),
    ("cross-origin-resource-policy", "same-origin"),
    ("cross-origin-opener-policy", "same-origin"),
];

fn file(media: &'static str, body: &'static str) -> Response {
    let mut resp = body.into_response();
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(media));
    for (name, value) in HEADERS {
        h.insert(
            HeaderName::from_static(name),
            HeaderValue::from_static(value),
        );
    }
    resp
}

async fn index() -> Response {
    file("text/html; charset=utf-8", INDEX_HTML)
}

async fn style() -> Response {
    file("text/css; charset=utf-8", CHAT_CSS)
}

async fn script() -> Response {
    file("text/javascript; charset=utf-8", CHAT_JS)
}

/// The page's three routes, for the proxy's router to add its API to.
pub(crate) fn routes() -> Router<Arc<Proxy>> {
    Router::new()
        .route("/", get(index))
        .route("/chat.css", get(style))
        .route("/chat.js", get(script))
}
