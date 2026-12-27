//! The one place a line leaves for stderr, and a string another machine wrote for the local
//! client: the secrets this process holds are struck out, what acts on a terminal is written
//! as its code point, and a line is bounded. The gateway holds the bearer and writes what it
//! likes in a refusal: nothing here trusts a word of it.
//!
//! [`keep_out`] names a secret; `proxy::run` names the API key and the local token as it reads
//! them. A caller that builds a `Proxy` itself names its own.

use serde_json::Value;
use std::sync::RwLock;

static KEPT_OUT: RwLock<Vec<String>> = RwLock::new(Vec::new());

/// What is written where a secret stood.
pub const STRUCK: &str = "[secret removed]";

/// What is said for an error code of the gateway that [`GATEWAY_CODES`] does not list.
pub const UNLISTED_CODE: &str = "unlisted_code";

/// The longest line written to stderr, in characters: over it, cut ([`CUT`]).
pub const LINE_MAX: usize = 4096;

/// The most of one string of another machine quoted in a line or in this proxy's own refusal.
pub const QUOTED_MAX: usize = 1000;

/// What ends a string cut at its bound.
pub const CUT: &str = "[cut]";

/// The gateway's error codes said as they come. Read on 2026-12-22 in the gateway's source
/// (its metrics' journey, the codes its routes and its tests write, each call that builds a
/// refusal on a route this proxy asks), with its node's and the ones this proxy answers
/// itself. Any other is said [`UNLISTED_CODE`]. Those that hold a word of
/// `forbidden-strings.txt` are left out, so said unlisted.
pub const GATEWAY_CODES: &[&str] = &[
    "account_queue_full",
    "allowance_exhausted",
    "answer_refused",
    "answer_timeout",
    "answer_withheld",
    "auto_recharge_not_offered",
    "balance_too_low",
    "body_timeout",
    "body_too_large",
    "busy",
    "claim_required",
    "confidential_mode",
    "credit_limit_reached",
    "dedicated_busy",
    "dedicated_not_in_subscription",
    "dedicated_not_offered",
    "dedicated_session_ended",
    "dedicated_session_required",
    "dedicated_session_unjudged",
    "directory_unavailable",
    "first_payment_required",
    "fleet_busy",
    "gateway_busy",
    "gateway_connection_lost",
    "gateway_error",
    "gateway_stopping",
    "gateway_unreachable",
    "generation_failed",
    "gpu_busy",
    "http_error",
    "idempotency_key_in_use",
    "idempotency_key_reused",
    "insufficient_quota",
    "invalid_api_key",
    "invalid_body",
    "invalid_fleet_path",
    "invalid_idempotency_key",
    "invalid_json",
    "invalid_query",
    "key_not_billed",
    "keys_busy",
    "lock_timeout",
    "log_memory_left_to_a_request",
    "media_type",
    "method_not_allowed",
    "model_key_incomplete",
    "model_key_too_large",
    "model_not_dedicated",
    "model_not_found",
    "model_not_in_subscription",
    "model_required",
    "model_unknown",
    "no_answer_in_time",
    "no_attested_node",
    "no_customer",
    "no_dedicated_session",
    "no_key_ahead",
    "no_lease",
    "no_node",
    "no_plan",
    "no_subscription",
    "no_tlog_proof",
    "node_budget_spent",
    "node_dedicated",
    "node_draining",
    "node_in_shared_use",
    "node_not_up",
    "node_preempted",
    "node_refused",
    "node_refused_sealed_request",
    "node_start_closed",
    "node_start_failed",
    "node_start_held",
    "node_starting",
    "node_starts_spent",
    "not_found",
    "out_of_service",
    "payment_failed",
    "payment_pending",
    "plain_streaming_closed",
    "prepaid_not_offered",
    "prices_unverified",
    "queue_full",
    "queue_timeout",
    "quota_in_flight",
    "rate_limit_exceeded",
    "receipt_refused",
    "refused_by_node",
    "relay_error",
    "relay_read",
    "relay_redirect",
    "relay_unreachable",
    "request_nonce",
    "request_nonce_in_flight",
    "request_nonce_reused",
    "request_too_large",
    "run_under_minimum",
    "sealed_stream_unsupported",
    "service_credit_limit_reached",
    "session_expired",
    "standard_mode",
    "starts_stopped_early",
    "subscription_cancelled",
    "subscription_unverified",
    "td_draining",
    "tier_required",
    "tlog_proof_unavailable",
    "unbilled_starts_spent",
    "unknown_route",
    "usage_record_refused",
];

/// Names a secret this process holds: an API key (its secret half is named with it) or a
/// local token. From then on no line and no relayed string of this process holds it.
pub fn keep_out(secret: &str) {
    let mut all = KEPT_OUT.write().unwrap_or_else(|e| e.into_inner());
    let half = secret
        .strip_prefix(crate::wire::KEY_PREFIX)
        .and_then(|rest| rest.split_once('.'))
        .map(|(_, half)| half);
    for word in [Some(secret), half].into_iter().flatten() {
        if !word.is_empty() && !all.iter().any(|w| w == word) {
            all.push(word.to_string());
        }
    }
}

/// `s` with each of `secrets` struck out, the longest first: a key goes before its half.
fn struck(secrets: &[String], s: &str) -> String {
    let mut longest: Vec<&String> = secrets.iter().collect();
    longest.sort_by_key(|w| std::cmp::Reverse(w.len()));
    let mut out = s.to_string();
    for word in longest {
        if out.contains(word.as_str()) {
            out = out.replace(word.as_str(), STRUCK);
        }
    }
    out
}

/// Characters that act on what shows them and are no control character: the bidirectional
/// and zero-width marks, the line and paragraph separators.
fn unseen(c: char) -> bool {
    matches!(c, '\u{61c}' | '\u{180e}' | '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}'
        | '\u{2060}'..='\u{206f}' | '\u{feff}' | '\u{fff9}'..='\u{fffb}')
}

/// `s` as text that acts on nothing: `max` characters at most, then [`CUT`]; a control
/// character or an unseen one written as its code point (`\u{a}`).
fn inert(s: &str, max: usize) -> String {
    let mut out = String::with_capacity(s.len());
    for (n, c) in s.chars().enumerate() {
        if n == max {
            out.push_str(CUT);
            break;
        }
        if c.is_control() || unseen(c) {
            out.push_str(&format!("\\u{{{:x}}}", c as u32));
        } else {
            out.push(c);
        }
    }
    out
}

/// `s` for a line of stderr, a header or a refusal's message: without the secrets named
/// ([`keep_out`]), inert, `max` characters at most. The secrets go first: a cut never leaves
/// the head of one.
pub fn line(s: &str, max: usize) -> String {
    let secrets = KEPT_OUT.read().unwrap_or_else(|e| e.into_inner());
    inert(&struck(&secrets, s), max)
}

/// An error code of the gateway: itself when [`GATEWAY_CODES`] lists it, else
/// [`UNLISTED_CODE`].
pub fn code(c: &str) -> &str {
    if GATEWAY_CODES.contains(&c) {
        c
    } else {
        UNLISTED_CODE
    }
}

/// Every string of a document another machine wrote, the names of its fields included, as
/// [`line()`] writes one, unbounded: its reader bounded the document.
pub fn json(v: &mut Value) {
    match v {
        Value::String(s) => *s = line(s, usize::MAX),
        Value::Array(all) => all.iter_mut().for_each(json),
        Value::Object(fields) => {
            for (name, mut value) in std::mem::take(fields) {
                json(&mut value);
                fields.insert(line(&name, usize::MAX), value);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// An OpenAI error another machine wrote, for the local client: [`json`], and its `code` as
/// [`code`] says it. A code that is no string is left to [`json`].
pub fn refusal(v: &mut Value) {
    json(v);
    if let Some(Value::String(c)) = v.pointer_mut("/error/code") {
        *c = code(c).to_string();
    }
}

/// One line on stderr ([`line()`], [`LINE_MAX`]).
pub fn err(text: &str) {
    eprintln!("{}", line(text, LINE_MAX));
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn held() -> Vec<String> {
        vec!["x0ne-sk-id.half-of-it".into(), "half-of-it".into()]
    }

    #[test]
    fn a_secret_is_struck_whole_before_its_half_and_a_cut_leaves_no_head_of_it() {
        let s = struck(&held(), "bearer x0ne-sk-id.half-of-it, code half-of-it");
        assert_eq!(s, format!("bearer {STRUCK}, code {STRUCK}"));
        assert_eq!(struck(&held(), "nothing held"), "nothing held");
        // Cut after the secrets went: no head of one is left before the cut.
        let cut = inert(&struck(&held(), "say half-of-it"), 8);
        assert_eq!(cut, format!("say [sec{CUT}"));
    }

    #[test]
    fn what_acts_on_a_terminal_is_written_as_its_code_point() {
        let hostile = "a\nb\r\x1b[2J\u{7f}\u{9b}\u{202e}c\u{2028}d";
        let said = inert(hostile, usize::MAX);
        assert_eq!(
            said,
            "a\\u{a}b\\u{d}\\u{1b}[2J\\u{7f}\\u{9b}\\u{202e}c\\u{2028}d"
        );
        assert!(said.chars().all(|c| !c.is_control() && !unseen(c)));
        assert_eq!(inert("é … 中", usize::MAX), "é … 中");
        assert_eq!(inert("abcdef", 3), format!("abc{CUT}"));
        assert_eq!(inert("abc", 3), "abc");
    }

    #[test]
    fn a_listed_code_is_said_and_any_other_is_a_fixed_word() {
        assert_eq!(code("invalid_api_key"), "invalid_api_key");
        assert_eq!(code("half_of_it"), UNLISTED_CODE);
        assert_eq!(code(""), UNLISTED_CODE);
        let mut sorted = GATEWAY_CODES.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted, GATEWAY_CODES, "the list is sorted, each code once");
    }

    /// The codes the node's server names in its source, each said as it comes.
    #[test]
    fn every_code_the_node_names_is_listed() {
        let node = concat!(env!("CARGO_MANIFEST_DIR"), "/../x0ne-infer/src/server.rs");
        let named: Vec<String> = std::fs::read_to_string(node)
            .unwrap()
            .lines()
            .filter_map(|l| l.split_once("_CODE: &str = \"")?.1.split_once('"'))
            .map(|(code, _)| code.to_string())
            .collect();
        assert!(named.contains(&"busy".to_string()), "{named:?}");
        for c in named {
            assert_eq!(code(&c), c, "the node's code {c} is not in the list");
        }
    }

    /// What a caller reads when a node leaves, is full or is another
    /// client's, when the gateway stops or when a request is not one it
    /// takes: under these names, which say whether to ask again.
    #[test]
    fn a_refusal_that_says_whether_to_ask_again_keeps_its_name() {
        for c in [
            "busy",
            "credit_limit_reached",
            "fleet_busy",
            "gateway_stopping",
            "gpu_busy",
            "http_error",
            "invalid_json",
            "keys_busy",
            "model_not_in_subscription",
            "model_required",
            "no_attested_node",
            "no_customer",
            "no_key_ahead",
            "no_subscription",
            "node_dedicated",
            "node_draining",
            "node_preempted",
            "node_start_closed",
            "node_start_held",
            "quota_in_flight",
            "refused_by_node",
            "request_nonce",
            "sealed_stream_unsupported",
            "service_credit_limit_reached",
            "subscription_cancelled",
            "subscription_unverified",
            "tier_required",
        ] {
            assert_eq!(code(c), c);
        }
    }

    #[test]
    fn every_string_of_a_relayed_error_is_cleaned_and_its_code_is_a_listed_one() {
        keep_out("x0ne-sk-say.t3st-half-say");
        let mut v = json!({ "error": { "message": "no\nline x0ne-sk-say.t3st-half-say",
            "type": "t3st-half-say", "param": null, "code": "t3st_code",
            "t3st-half-say": [1, true, "t3st-half-say"] }, "beside": { "k": "ok" } });
        refusal(&mut v);
        let s = STRUCK;
        assert_eq!(
            v,
            json!({ "error": { "message": format!("no\\u{{a}}line {s}"), "type": s,
                "param": null, "code": UNLISTED_CODE, s: [1, true, s] },
                "beside": { "k": "ok" } })
        );
        assert_eq!(line("x0ne-sk-say.t3st-half-say", 4), format!("[sec{CUT}"));
    }
}
