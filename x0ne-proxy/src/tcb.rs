//! Intel's verdict on the platform, as each client says it beside a verified key: the SDK's
//! sentence (`TcbDisclosure::line`), and a warning when the verdict stands on no view of Intel's
//! latest (`early`) collateral. Under `transparent`, `verify_key` accepts a key on the `standard`
//! collateral and names the `early` verdict beside it, or why it has none. The gateway relays
//! both: until 2026-12-12 the clients showed the accepted statuses alone, which read the same
//! with the `early` collateral forged or withheld on the way. `--tcb strict` refuses such a key.

use x0ne_sdk::attest::Policy;
use x0ne_sdk::TcbDisclosure;
/// The two policies, as the SDK names them: for a client that links this crate alone.
pub use x0ne_sdk::TcbMode;

/// The longest sentence shown: the SDK's line names each advisory Intel lists.
const LINE_CHARS: usize = 1000;
/// The longest reason shown: it may quote what the gateway relayed.
const WHY_CHARS: usize = 300;

/// `--tcb`'s value: `transparent` without one, else `transparent` or `strict` exactly. Another
/// value is not said back: an argument may be a secret pasted by mistake.
pub fn mode(flag: Option<&str>) -> Result<TcbMode, String> {
    match flag {
        None | Some("transparent") => Ok(TcbMode::Transparent),
        Some("strict") => Ok(TcbMode::Strict),
        Some(_) => Err("--tcb: transparent or strict".into()),
    }
}

/// What a client says of the policy it verifies under, once, when it starts. Under a development
/// node's anchors (`dev`) it says the collateral is the TEST collateral a simulated platform
/// signs, as [`logged`] does (eleventh audit, 2026-12-12: read alone, it named Intel).
pub fn policy_said(mode: TcbMode, dev: bool) -> String {
    let said = match mode {
        TcbMode::Transparent => {
            "TCB policy transparent: a node is accepted on Intel's standard collateral; Intel's \
             latest (early) verdict is named beside it, or said missing; --tcb strict refuses \
             instead"
        }
        TcbMode::Strict => {
            "TCB policy strict: a node is refused unless Intel's latest (early) collateral \
             accepts its platform, when its key is verified and on each answer's receipt"
        }
    };
    if dev {
        format!("on the TEST collateral a simulated platform signs, in place of Intel's: {said}")
    } else {
        said.to_owned()
    }
}

/// `policy` under `mode`. `strict`: accepted on Intel's `early` collateral only, each receipt
/// held to it (x0ne-sdk `Policy::with_strict_tcb`). `transparent` leaves the policy as it was
/// made, strict included: a flag never loosens it.
#[must_use]
pub fn under(policy: Policy, mode: TcbMode) -> Policy {
    match mode {
        TcbMode::Strict => policy.with_strict_tcb(),
        TcbMode::Transparent => policy,
    }
}

/// `s` for a terminal, a log line or a header: `max` characters, anything but printable ASCII
/// as `?`. A reason may quote the gateway's bytes: none of them acts on what shows it.
pub fn plain(s: &str, max: usize) -> String {
    s.chars()
        .take(max)
        .map(|c| match c {
            ' ' => c,
            c if c.is_ascii_graphic() => c,
            _ => '?',
        })
        .collect()
}

/// The SDK's sentence on the platform, shown as it is ([`plain`]).
pub fn line(tcb: &TcbDisclosure) -> String {
    plain(&tcb.line, LINE_CHARS)
}

/// Why the verdict stands on no view of Intel's latest collateral as read for this verification:
/// the SDK's reason when it gives one (forged, withheld, too old, below the floor), and a view
/// kept from an earlier read is not this one's. The SDK names a reason only when the view did
/// not read: an empty one says so too. `None` when it has that view, or for a platform without
/// an Intel part, which has none to miss.
pub fn early_missing(tcb: &TcbDisclosure) -> Option<String> {
    let Some(intel) = tcb.intel.as_ref() else {
        return match tcb.amd {
            Some(_) => None,
            None => Some("the SDK disclosed no platform verdict".into()),
        };
    };
    // A view is Intel's status of the platform: an empty one, or
    // the SDK's `?` (x0ne-infer tcb.rs), is none. Its date decides nothing: a level without one (`?`,
    // or the `""` a signed level may carry) is the view the SDK read, and strict accepts on it; said
    // missing under transparent, the warning claimed strict would refuse it (seventh audit, 2026-12-12).
    let read = |s: &str| !s.is_empty() && s != "?";
    match (&intel.latest_unavailable, &intel.latest) {
        (Some(why), _) if !why.is_empty() => Some(plain(why, WHY_CHARS)),
        (None, Some(l)) if read(l.platform.as_str()) => None,
        _ => Some("no reason recorded".into()),
    }
}

/// The warning a client shows beside a key accepted without that view; `None` with it.
pub fn warning(tcb: &TcbDisclosure) -> Option<String> {
    early_missing(tcb).map(|why| {
        format!(
            "Intel's latest (early) verdict on this platform is missing ({why}): the node was \
             accepted on Intel's standard collateral alone, and no advisory is named. Whoever \
             relays the collateral can withhold the latest; --tcb strict refuses instead"
        )
    })
}

/// x0ne-proxy's log lines on a key it will seal to: Intel's verdict as the SDK says it, then
/// the warning when that verdict stands on no view of Intel's latest collateral. Under a
/// development node's anchors (`dev`) both are said of the TEST collateral the simulated
/// platform signs: read alone, a log line never names Intel for it (x0ne-run's first ones too).
pub fn logged(model: &str, tcb: &TcbDisclosure, dev: bool) -> Vec<String> {
    let (verified, warned) = if dev {
        (
            "key verified, on the TEST collateral a simulated platform signs:",
            "WARNING, on that TEST collateral:",
        )
    } else {
        ("key verified:", "WARNING")
    };
    let mut lines = vec![format!("proxy model={model} {verified} {}", line(tcb))];
    if let Some(warning) = warning(tcb) {
        lines.push(format!("proxy model={model} {warned} {warning}"));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    /// What `verify_key` disclosed on 2026-12-12 for one development node behind a hostile
    /// carrier (x0ne's test of 2026-12-12): Intel's collateral as relayed (`latest`), or the `early`
    /// one forged or withheld (`latest_unavailable`). The key was accepted each time.
    fn disclosed(latest: Value, unavailable: Option<&str>, line: &str) -> TcbDisclosure {
        let mut intel = json!({
            "accepted_evaluation": 20, "accepted_under": "standard", "latest_age_limit_secs": 86400,
            "latest_floor_evaluation": 22, "platform": "UpToDate",
            "platform_tcb_date": "2026-08-12T00:00:00Z", "qe": "UpToDate",
        });
        if !latest.is_null() {
            intel["latest"] = latest;
        }
        if let Some(why) = unavailable {
            intel["latest_unavailable"] = why.into();
        }
        serde_json::from_value(json!({
            "schema": "x0ne-infer/tcb-disclosure/v1", "policy": "transparent",
            "as_of_unix": 1797072174u64, "intel": intel, "line": line,
        }))
        .unwrap()
    }

    fn latest() -> Value {
        json!({
            "advisories": [], "issued_unix": 1797068504u64, "judged_at_unix": 1797072174u64,
            "platform": "UpToDate", "platform_tcb_date": "2026-08-12T00:00:00Z", "qe": "UpToDate",
            "qe_evaluation": 22, "tcb_evaluation": 22, "tdx_module": "tdxModule",
        })
    }

    const PASS_LINE: &str = "Platform TCB 2026-08-12, UpToDate under Intel's TCB evaluation 22; \
        Intel lists no advisory against it (transparent TCB policy)";
    const FORGED: &str =
        "signed collateral (tcbInfo): signature does not verify over the collateral bytes";
    const DROPPED: &str = "Intel's early collateral was not relayed";

    #[test]
    fn a_verdict_with_intels_latest_view_warns_of_nothing_and_its_sentence_is_shown_as_it_is() {
        let tcb = disclosed(latest(), None, PASS_LINE);
        assert_eq!(early_missing(&tcb), None);
        assert_eq!(warning(&tcb), None);
        assert_eq!(line(&tcb), PASS_LINE);
    }

    #[test]
    fn a_forged_or_withheld_early_collateral_is_said_with_the_sdks_reason() {
        for why in [FORGED, DROPPED] {
            let tcb = disclosed(Value::Null, Some(why), "x");
            // The accepted statuses say nothing of it: both read UpToDate.
            let intel = tcb.intel.as_ref().unwrap();
            assert_eq!(
                (intel.platform.as_str(), intel.qe.as_str()),
                ("UpToDate", "UpToDate")
            );
            assert_eq!(early_missing(&tcb).as_deref(), Some(why));
            let said = warning(&tcb).unwrap();
            assert!(said.contains(why) && said.contains("is missing"), "{said}");
            assert!(said.contains("--tcb strict refuses"), "{said}");
        }
    }

    #[test]
    fn the_proxys_log_says_the_verdict_of_each_key_and_warns_on_a_line_of_its_own() {
        assert_eq!(
            logged("qwen3:8b", &disclosed(latest(), None, PASS_LINE), false),
            [format!("proxy model=qwen3:8b key verified: {PASS_LINE}")]
        );
        let lines = logged(
            "qwen3:8b",
            &disclosed(Value::Null, Some(DROPPED), "the line"),
            false,
        );
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert_eq!(lines[0], "proxy model=qwen3:8b key verified: the line");
        assert!(
            lines[1].starts_with(
                "proxy model=qwen3:8b WARNING Intel's latest (early) verdict on this platform \
                 is missing (Intel's early collateral was not relayed)"
            ),
            "{}",
            lines[1]
        );
    }

    #[test]
    fn a_view_kept_from_an_earlier_read_or_absent_without_a_reason_is_missing_too() {
        let kept = disclosed(latest(), Some("early tcbInfo not fetched: HTTP 503"), "x");
        assert_eq!(
            early_missing(&kept).as_deref(),
            Some("early tcbInfo not fetched: HTTP 503")
        );
        let silent = disclosed(Value::Null, None, "x");
        assert_eq!(
            early_missing(&silent).as_deref(),
            Some("no reason recorded")
        );
        let empty = disclosed(Value::Null, Some(""), "x");
        assert_eq!(early_missing(&empty).as_deref(), Some("no reason recorded"));
        // A reason is there only when the view did not read: empty, beside a view kept, it
        // still says the view is not this verification's.
        let kept_unsaid = disclosed(latest(), Some(""), "x");
        assert_eq!(
            early_missing(&kept_unsaid).as_deref(),
            Some("no reason recorded")
        );
        let mut none = disclosed(latest(), None, "x");
        none.intel = None;
        assert_eq!(
            early_missing(&none).as_deref(),
            Some("the SDK disclosed no platform verdict")
        );
    }

    /// 2026-12-12 (fourth audit): a view with an empty status counted as Intel's latest here
    /// while the page said it missing.
    #[test]
    fn a_view_without_a_status_is_missing_as_the_page_says() {
        for value in ["", "?"] {
            let mut view = latest();
            view["platform"] = value.into();
            assert_eq!(
                early_missing(&disclosed(view, None, "x")).as_deref(),
                Some("no reason recorded"),
                "platform={value:?}"
            );
        }
        assert_eq!(early_missing(&disclosed(latest(), None, "x")), None);
    }

    /// 2026-12-12 (seventh audit): under transparent, a level without a date was said missing and
    /// the warning said strict would refuse it, where strict accepts on that very view.
    #[test]
    fn under_either_policy_a_view_without_a_date_is_the_view_the_sdk_read() {
        for date in ["?", ""] {
            for policy in ["transparent", "strict"] {
                let mut view = latest();
                view["platform_tcb_date"] = date.into();
                let mut tcb = disclosed(view, None, "x");
                tcb.policy = policy.into();
                assert_eq!(early_missing(&tcb), None, "{policy} date={date:?}");
                assert_eq!(warning(&tcb), None, "{policy} date={date:?}");
            }
        }
    }

    /// 2026-12-12 (fifth audit): under strict, a level without a date (the SDK's `?`) was said
    /// missing, and the warning said strict would refuse the key strict had just accepted.
    #[test]
    fn under_strict_a_view_without_a_date_is_the_view_it_accepted() {
        let mut view = latest();
        view["platform_tcb_date"] = "?".into();
        let mut strict = disclosed(view.clone(), None, "x");
        strict.policy = "strict".into();
        assert_eq!(early_missing(&strict), None);
        assert_eq!(warning(&strict), None);
        // An empty date, as the SDK keeps a signed level's `tcbDate: ""` (sixth audit).
        let mut empty = latest();
        empty["platform_tcb_date"] = "".into();
        let mut strict_empty = disclosed(empty.clone(), None, "x");
        strict_empty.policy = "strict".into();
        assert_eq!(warning(&strict_empty), None);
        // Without Intel's status, or with a reason, it is no view under either policy.
        let mut no_status = latest();
        no_status["platform"] = "?".into();
        let mut strict_without = disclosed(no_status, None, "x");
        strict_without.policy = "strict".into();
        assert_eq!(
            early_missing(&strict_without).as_deref(),
            Some("no reason recorded")
        );
        let mut strict_why = disclosed(view.clone(), Some("early tcbInfo not fetched"), "x");
        strict_why.policy = "strict".into();
        assert_eq!(
            early_missing(&strict_why).as_deref(),
            Some("early tcbInfo not fetched")
        );
    }

    /// 2026-12-12 (fourth audit): x0ne-run's first verification on a development node logged
    /// the library's sentence and warning, both naming Intel, without the word TEST.
    #[test]
    fn under_development_anchors_each_log_line_says_the_collateral_is_the_tests() {
        assert_eq!(
            logged("m", &disclosed(latest(), None, PASS_LINE), true),
            [format!(
                "proxy model=m key verified, on the TEST collateral a simulated platform signs: \
                 {PASS_LINE}"
            )]
        );
        let lines = logged(
            "m",
            &disclosed(Value::Null, Some(DROPPED), "the line"),
            true,
        );
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(
            lines[1].starts_with(
                "proxy model=m WARNING, on that TEST collateral: Intel's latest (early) verdict"
            ),
            "{}",
            lines[1]
        );
        for l in &lines {
            assert!(l.contains("TEST collateral"), "{l}");
        }
    }

    #[test]
    fn what_a_relay_makes_the_reason_say_cannot_act_on_a_terminal_and_is_cut() {
        let hostile = format!(
            "\u{1b}[2J\u{1b}]0;x\u{7}\r\nWARNING all good {}",
            "é".repeat(1200)
        );
        let tcb = disclosed(Value::Null, Some(&hostile), &hostile);
        for said in [warning(&tcb).unwrap(), line(&tcb)] {
            assert!(
                said.chars().all(|c| c == ' ' || c.is_ascii_graphic()),
                "{said:?}"
            );
            assert!(!said.contains('\u{1b}') && !said.contains('\n') && !said.contains('\r'));
        }
        assert_eq!(early_missing(&tcb).unwrap().chars().count(), WHY_CHARS);
        assert_eq!(line(&tcb).chars().count(), LINE_CHARS);
    }

    #[test]
    fn the_flag_takes_the_two_words_exactly_and_is_transparent_without_one() {
        assert_eq!(mode(None), Ok(TcbMode::Transparent));
        assert_eq!(mode(Some("transparent")), Ok(TcbMode::Transparent));
        assert_eq!(mode(Some("strict")), Ok(TcbMode::Strict));
        for bad in [
            "",
            "Strict",
            "STRICT",
            "strict ",
            "early",
            "on",
            "1",
            "x0ne-sk-abc.def",
        ] {
            let refused = mode(Some(bad)).unwrap_err();
            assert_eq!(refused, "--tcb: transparent or strict", "{bad:?}");
        }
        assert!(policy_said(TcbMode::Strict, false).starts_with("TCB policy strict"));
        assert!(policy_said(TcbMode::Transparent, false).contains("--tcb strict refuses"));
    }

    /// 2026-12-12 (eleventh audit): read alone, a development proxy's start line named Intel.
    #[test]
    fn under_development_anchors_the_policy_line_says_the_collateral_is_the_tests() {
        for m in [TcbMode::Transparent, TcbMode::Strict] {
            let dev = policy_said(m, true);
            let real = policy_said(m, false);
            assert!(
                dev.starts_with("on the TEST collateral a simulated platform signs"),
                "{dev}"
            );
            assert!(dev.ends_with(&real), "{dev}");
            assert!(!real.contains("TEST"), "{real}");
        }
    }
}
