//! The TD's own refusal, read on the VM's serial console while `up` waits for
//! the relay's verdict. A TD that refuses to serve exits, and systemd starts it
//! again 10 s later, in a loop: the relay only sees a TD that does not answer,
//! until the boot deadline (39 min for `qwen3:32b`). On 2026-10-25 a TD refused
//! its host at every exit its console shows, 25 restarts in 5 min (exit 76).
//!
//! x0ne-OS writes a status block on the console every 30 s when it changed
//! (`/usr/lib/x0ne/boot-report status`, x0ne-cvm 0.2.4):
//!
//! ```text
//! x0ne-cvm-status: begin uptime_s=61
//! x0ne-cvm-status: infer=Result=exit-code NRestarts=3 ExecMainStatus=76 ActiveState=activating SubState=auto-restart
//! x0ne-cvm-status: infer_tail=…|x0ne-infer: live TCB verification failed: …|x0ne-infer.service: Main process exited, code=exited, status=76/PROTOCOL|…
//! x0ne-cvm-status: end
//! ```
//!
//! `infer=` is systemd's account of x0ne-infer, `infer_tail=` the end of its
//! journal, entries joined by `|`. Since x0ne-cvm 0.2.7 (x0ne-OS, 2026-10-27)
//! the block carries systemd's fields only, no `infer_tail=`:
//!
//! ```text
//! x0ne-cvm-status: infer=Result=exit-code NRestarts=3 ExecMainCode=1 ExecMainStatus=65 ActiveState=activating SubState=auto-restart
//! ```
//!
//! A block ends the wait at its `end` line when its exit code is final
//! ([`TD_EXITS`]) after at least [`MIN_RESTARTS`] restarts: on the code alone
//! for [`OnExit::Ends`], and for [`OnExit::EndsWhen`] only when a tail holds
//! the line x0ne-infer printed before that exit, with those words. It also
//! ends it when systemd gave up on x0ne-infer, `ActiveState=failed
//! SubState=failed` after an exit code other than 0 (a unit's
//! `RestartPreventExitStatus=`, or systemd's start limit): no start comes
//! next, whatever the code and the restarts. Anything else, a console in
//! another format included, leaves the wait as it was.
//!
//! An image that downloads the model before x0ne-infer starts adds systemd's
//! account of that download, with the same fields:
//!
//! ```text
//! x0ne-cvm-status: fetch=Result=exit-code NRestarts=3 ExecMainCode=1 ExecMainStatus=96 ActiveState=activating SubState=auto-restart
//! ```
//!
//! The download is a unit x0ne-infer requires, and systemd starts a failed
//! one again unless its unit lists the exit as final. While it runs or
//! retries, x0ne-infer has not started and its own line shows no exit. A
//! block's `fetch=` line is read at its `end` line ([`Fetch`]): `up` says a
//! download that runs, retries or is done, and the wait goes on; a download
//! systemd gave up on (`ActiveState=failed SubState=failed`, after an exit
//! code other than 0 or a result that is not an exit code) ends the wait,
//! since x0ne-infer will not start.
//!
//! An image whose x0ne-infer starts only while its egress socket listens
//! (x0ne-OS, `Requisite=`) adds systemd's account of that socket:
//!
//! ```text
//! x0ne-cvm-status: egress_socket=Result=service-start-limit-hit ActiveState=failed SubState=failed
//! ```
//!
//! Nothing starts a failed socket again before a new boot, and x0ne-infer's
//! restart then fails on it without a new exit: systemd 257.13 leaves
//! x0ne-infer `activating`/`auto-restart-queued` after one restart, a line
//! that ends no wait above. A block whose `egress_socket=` line says
//! `ActiveState=failed SubState=failed` ends the wait at its `end` line
//! ([`EgressDown`]), after x0ne-infer's own final exit if the block has one;
//! any other state of the socket, or no such line, leaves the wait as it was.

// Untrusted input: the guest writes the console and the host can forge it.
// It only ends a wait (fail-closed: a forged refusal is a denial of service the
// host can already cause); it never accepts a TD, shortens a check or yields a value.

use crate::provider::SerialChunk;

/// Restarts systemd made before a final code ends the wait: the refusal came
/// back on two more starts, 10 s apart (`RestartSec`), so one exit alone does
/// not end it. About 20 s later than stopping at the first exit.
pub const MIN_RESTARTS: u64 = 2;
/// Characters of x0ne-infer's line that `up` prints.
pub const MAX_LINE_CHARS: usize = 300;
/// The longest console line read. A status line is under 1 KiB: the image cuts
/// its tail at 900 bytes. A longer line is skipped whole.
pub const MAX_CONSOLE_LINE: usize = 4096;
/// Failed reads in a row after which `up` stops reading the console.
pub const MAX_FAILED_READS: u32 = 3;

const STATUS: &str = "x0ne-cvm-status: ";
/// How x0ne-infer prints the reason it exits (`main.rs`, `run`).
pub const SAID: &str = "x0ne-infer: ";

/// What an exit code of the TD's x0ne-infer means for the wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnExit {
    /// Final: the next start meets the same refusal. The wait ends.
    Ends,
    /// Final when x0ne-infer's line holds one of these words, its own; the
    /// code's other causes may pass on a later start.
    EndsWhen(&'static [&'static str]),
    /// May pass on a later start, or not judged: the wait goes on.
    GoesOn,
}

#[derive(Debug)]
pub struct TdExit {
    pub code: i32,
    pub on_exit: OnExit,
    pub why: &'static str,
}

/// x0ne-infer's words for Intel's rating of the host (`tcb.rs`, `TcbRejected`):
/// a TCB status not accepted, SVNs or a TDX module below every published
/// level, a module Intel lists no identity for, an evaluation under the floor.
pub const TCB_RATING: &[&str] = &[
    "is not accepted (level dated",
    "below every published level",
    "has no identity in tcbInfo",
    "this verifier requires at least",
];

/// x0ne-infer's words for a served digest other than the catalog's pin
/// (`registry/catalog.rs`, `check_served_digest`).
pub const NOT_THE_PIN: &[&str] = &["is not the catalog's pin"];

/// Every exit code of x0ne-infer in cloud mode (its `main.rs` header, `run`
/// before the cloud branch, `run_cloud`, `attest_v2::attest_td`,
/// `registry::pull_served`, `cloud_serve::load`), as of 0.2.0-beta.7.
/// `tests/source_sweep.rs` fails on a code of that header this list does not
/// judge. An image whose unit lists a code as final has systemd stop there,
/// which ends the wait whatever this list says of the code ([`Refusal::gave_up`]).
/// Each reason is what a process that exited with the code met: a code's
/// source that ends no process (72, a load after the key release) is not
/// printed from here.
pub const TD_EXITS: &[TdExit] = &[
    TdExit {
        code: 2,
        on_exit: OnExit::Ends,
        why: "command line refused: the image's unit passes the same one at every start",
    },
    TdExit {
        code: 64,
        on_exit: OnExit::GoesOn,
        why: "no TDX quote or event log: not seen on GCE; whether a later start gets one is not known",
    },
    TdExit {
        code: 65,
        on_exit: OnExit::Ends,
        why: "the TD's own verifier rejected its evidence (a GPU NRAS rates badly included), or \
              Intel's CRLs list its PCK or a CA: the same machine and image give the same evidence",
    },
    TdExit {
        code: 66,
        on_exit: OnExit::Ends,
        why: "verdict not cryptographic: a property of the build",
    },
    TdExit {
        code: 67,
        on_exit: OnExit::GoesOn,
        why: "stale evidence: a clock or a slow collection",
    },
    TdExit {
        code: 68,
        on_exit: OnExit::Ends,
        why: "not a confidential environment: the machine",
    },
    TdExit {
        code: 69,
        on_exit: OnExit::GoesOn,
        why: "bind, after the attestation and the pull",
    },
    TdExit {
        code: 71,
        on_exit: OnExit::GoesOn,
        why: "a model file unreadable: not judged",
    },
    TdExit {
        code: 72,
        on_exit: OnExit::GoesOn,
        // What an exit with 72 proves. 72 has a second source that exits
        // nothing, so no status block shows it: a model load or warm-up
        // generation that fails after the key release (`cloud_serve::load`).
        // x0ne-infer stays up and answers state failed with that code on
        // `/v2/ready`, which the relay reads and `up` prints.
        why: "the model's index and shards disagree, as read from the store",
    },
    TdExit {
        code: 73,
        on_exit: OnExit::GoesOn,
        why: "process setup or server error: not judged",
    },
    TdExit {
        code: 74,
        on_exit: OnExit::GoesOn,
        why: "GPU evidence not collected: the driver or the GPU's confidential mode may come up late",
    },
    TdExit {
        code: 75,
        on_exit: OnExit::GoesOn,
        why: "NRAS unreachable or answering an error: NVIDIA's service, not its rating of the GPU \
              (that is 65)",
    },
    TdExit {
        code: 76,
        on_exit: OnExit::EndsWhen(TCB_RATING),
        why: "Intel's rating of this host's TCB, which Intel revises months apart; 76 also stands \
              for Intel's PCS or a CRL unreachable or stale, or collateral too old, which may pass",
    },
    TdExit {
        code: 77,
        on_exit: OnExit::EndsWhen(NOT_THE_PIN),
        why: "files that matched the catalog's digests give a served digest other than its pin: \
              the same files at every start; 77 also stands for a sealed file, fetched again",
    },
    TdExit {
        code: 78,
        on_exit: OnExit::GoesOn,
        why: "NRAS request refused before sending: not judged",
    },
    TdExit {
        code: 79,
        on_exit: OnExit::GoesOn,
        why: "the GPU not yet accepting client requests: may pass",
    },
    TdExit {
        code: 80,
        on_exit: OnExit::Ends,
        why: "CUDA asked of a build without it, or a batch the cloud config names, which this \
              build links no engine to step: the image, or the session's config",
    },
    TdExit {
        code: 81,
        on_exit: OnExit::Ends,
        why: "unknown device name: the image's command line",
    },
    TdExit {
        code: 82,
        on_exit: OnExit::Ends,
        why: "unknown --attest value: the image's command line",
    },
    TdExit {
        code: 83,
        on_exit: OnExit::GoesOn,
        why: "local GPU certificate unreadable: not judged",
    },
    TdExit {
        code: 90,
        on_exit: OnExit::Ends,
        why: "the CPU asked to serve (--device cpu, --attest cpu, a config attesting the CPU \
              only): refused, x0ne-infer serves on the attested GPU",
    },
    TdExit {
        code: 95,
        on_exit: OnExit::Ends,
        why: "cloud config invalid, or a flag it excludes: the config is the VM's metadata, set \
              at its creation",
    },
    TdExit {
        code: 96,
        on_exit: OnExit::GoesOn,
        why: "the model is not available to the TD: the catalog does not serve it in cloud mode \
              (the relay refuses that before anything is created), the store does not hold it \
              as pinned on a TD that downloads nothing itself (missing, incomplete, damaged or \
              another revision), or sealed weights cannot be served (their source refused or \
              failed, or a guest that is not Intel TDX); on a TD that pulls the model itself, \
              also a pull that failed (network, the source)",
    },
    TdExit {
        code: 97,
        on_exit: OnExit::GoesOn,
        why: "key or TLS setup: not judged",
    },
    TdExit {
        code: 98,
        on_exit: OnExit::GoesOn,
        why: "cloud server error, after the attestation",
    },
    TdExit {
        code: 101,
        on_exit: OnExit::Ends,
        why: "the NRAS key file refused (--nras-key-file), whose key is the VM's metadata, set \
              at its creation; a panic of x0ne-infer also ends with 101",
    },
    TdExit {
        code: 103,
        on_exit: OnExit::Ends,
        why: "NRAS refused the key of --nras-key-file (401 or 403): the key is the VM's \
              metadata, set at its creation",
    },
    TdExit {
        code: 107,
        on_exit: OnExit::Ends,
        why: "the egress socket accepts no connection: its unit failed, and only a new boot of \
              the VM brings it back",
    },
];

/// The row of `code`; a code the list does not name goes on.
pub fn on_exit(code: i32) -> OnExit {
    TD_EXITS
        .iter()
        .find(|e| e.code == code)
        .map_or(OnExit::GoesOn, |e| e.on_exit)
}

/// What `code` means, as [`TD_EXITS`] says; none for a code it does not name.
pub fn why(code: i32) -> Option<&'static str> {
    TD_EXITS.iter().find(|e| e.code == code).map(|e| e.why)
}

/// What an exit code of the model download means (`x0ne-infer fetch`,
/// `cloud_fetch::run`); none for a code it does not exit with.
pub fn fetch_why(code: i32) -> Option<&'static str> {
    Some(match code {
        2 => "command line refused: the image's unit passes the same one at every start",
        71 => "a file unreadable once downloaded",
        72 => "the model's index and shards disagree",
        77 => "the downloaded bytes are not the pinned ones",
        95 => {
            "cloud config invalid, or a model the catalog does not hold: the config is the \
             VM's metadata, set at its creation"
        }
        96 => {
            "model unavailable: the download failed (network, the source), a source is \
             refused, or the catalog does not serve this model in cloud mode"
        }
        _ => return None,
    })
}

/// The model download, as one `fetch=` line reports it: systemd's account
/// of the unit that runs `x0ne-infer fetch` before x0ne-infer starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fetch {
    /// Its first attempt is running.
    Running,
    /// It failed and is started again: `restarts` so far, and the exit code
    /// of the last failed attempt when the line still holds one.
    Retrying {
        restarts: u64,
        last_exit: Option<i32>,
    },
    /// It ended with success, after `restarts` restarts.
    Done { restarts: u64 },
    /// systemd will not start it again (`ActiveState=failed SubState=failed`):
    /// x0ne-infer, which requires it, does not start. `code` is its exit
    /// code; none when systemd's result is not an exit code (a signal, a
    /// timeout).
    GaveUp { code: Option<i32>, restarts: u64 },
}

/// `n` restarts, in words: "1 restart", "0 restarts", "3 restarts".
pub fn restarts_said(n: u64) -> String {
    if n == 1 {
        "1 restart".into()
    } else {
        format!("{n} restarts")
    }
}

impl Fetch {
    /// One sentence for the terminal.
    pub fn said(&self) -> String {
        match *self {
            Fetch::Running => "running, first attempt".into(),
            Fetch::Retrying {
                restarts,
                last_exit,
            } => {
                let last = match last_exit {
                    Some(code) => format!(", last exit {code}{}", meaning(code)),
                    None => String::new(),
                };
                // Between the first failure and the first restart, none was made yet.
                let count = match restarts {
                    0 => "retrying after a first failure".to_string(),
                    n => format!("retrying, {} so far", restarts_said(n)),
                };
                format!("{count}{last}. x0ne-infer starts once it succeeds; the wait goes on")
            }
            Fetch::Done { restarts: 0 } => "done".into(),
            Fetch::Done { restarts } => format!("done after {}", restarts_said(restarts)),
            Fetch::GaveUp { code, restarts } => format!(
                "failed and not started again ({}): {}",
                Fetch::ended_with(code, restarts),
                Fetch::reason(code)
            ),
        }
    }

    /// A final failure's exit code, or that it has none, and its restarts:
    /// `exit 95, 0 restarts`, `no exit code, 1 restart`.
    pub fn ended_with(code: Option<i32>, restarts: u64) -> String {
        let restarts = restarts_said(restarts);
        match code {
            Some(code) => format!("exit {code}, {restarts}"),
            None => format!("no exit code, {restarts}"),
        }
    }

    /// What a final failure's code means ([`fetch_why`]), or that the list
    /// does not name it; without a code, that systemd gave none.
    pub fn reason(code: Option<i32>) -> String {
        match code.map(|c| (c, fetch_why(c))) {
            Some((code, Some(why))) => format!("exit {code} means: {why}"),
            Some((code, None)) => format!("exit {code} means: not in x0ne-engine's list"),
            None => "systemd reports it failed without an exit code (its result is not \
                     exit-code: a signal or a timeout, for instance)"
                .into(),
        }
    }

    /// Whether `up` says this state after having said `last`: a change of
    /// kind or of exit code, and a retry count at least twice the one said,
    /// so a download that retries for long is said at 1, 2, 4, 8 restarts and on
    /// and not at every block.
    fn news_after(&self, last: Option<&Fetch>) -> bool {
        match (last, self) {
            (None, _) => true,
            (
                Some(Fetch::Retrying {
                    restarts: said,
                    last_exit: said_exit,
                }),
                Fetch::Retrying {
                    restarts,
                    last_exit,
                },
            ) => {
                (last_exit.is_some() && last_exit != said_exit)
                    || *restarts >= said.saturating_mul(2).max(1)
            }
            (Some(last), now) => last != now,
        }
    }
}

/// The egress socket failed, as a status block's `egress_socket=` line
/// reports it: systemd's account of the socket x0ne-infer's attestation
/// calls go through. x0ne-infer starts only while it listens (x0ne-OS's
/// `Requisite=`), and nothing starts a failed one again before a new boot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EgressDown {
    /// systemd's result for the socket, cleaned ([`clean_line`]) and
    /// bounded; none when the line holds none.
    pub result: Option<String>,
}

/// The most characters of the socket's result kept from the console.
const MAX_RESULT_CHARS: usize = 40;

impl EgressDown {
    /// systemd's result, in words: `systemd's result service-start-limit-hit`.
    pub fn result_said(&self) -> String {
        match &self.result {
            Some(r) => format!("systemd's result {r}"),
            None => "no result from systemd".into(),
        }
    }

    /// One sentence for the terminal: the result, what it means when this
    /// reader knows it, and why the wait ends.
    pub fn reason(&self) -> String {
        let meant = match self.result.as_deref() {
            Some("service-start-limit-hit") => {
                " (the egress process failed at five starts within 10 s)"
            }
            _ => "",
        };
        format!(
            "{}{meant}. x0ne-infer starts only while the socket listens, and nothing starts \
             the socket again before a new boot of the VM",
            self.result_said()
        )
    }
}

/// `: <what the code means>` for a download's exit code, or nothing.
fn meaning(code: i32) -> String {
    fetch_why(code).map_or(String::new(), |why| format!(": {why}"))
}

/// A final refusal, as the console reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub code: i32,
    pub restarts: u64,
    /// x0ne-infer's line, cleaned ([`clean_line`]); none on a console of
    /// x0ne-cvm 0.2.7 or later, which prints systemd's fields only.
    pub line: Option<String>,
    /// systemd will not start x0ne-infer again (`ActiveState=failed`).
    pub gave_up: bool,
}

impl Refusal {
    /// x0ne-infer's line; else what its code means ([`why`]); else, for a
    /// code the list does not name, what systemd did.
    pub fn reason(&self) -> String {
        if let Some(line) = &self.line {
            return line.clone();
        }
        match (why(self.code), self.gave_up) {
            (Some(why), _) => format!("exit {} means: {why}", self.code),
            (None, true) => format!(
                "systemd stopped restarting x0ne-infer after {} restarts; last exit {}",
                self.restarts, self.code
            ),
            (None, false) => format!("exit {} means: not in x0ne-engine's list", self.code),
        }
    }
}

/// The console's lines, fed as they come.
#[derive(Debug, Default)]
pub struct Watch {
    /// The unfinished last line, at most [`MAX_CONSOLE_LINE`] bytes.
    partial: String,
    /// In a line longer than that: dropped up to its end.
    skipping: bool,
    /// The failed exit of the block being read.
    failed: Option<Exit>,
    /// x0ne-infer's line before that exit, from the block's tail.
    said: Option<String>,
    /// The download's state in the block being read.
    fetching: Option<Fetch>,
    /// The download's state in the last block read to its `end` line.
    fetch: Option<Fetch>,
    /// The egress socket failed, in the block being read.
    egress_failing: Option<EgressDown>,
    /// The egress socket failed, in the last block read to its `end` line.
    egress_down: Option<EgressDown>,
}

impl Watch {
    /// Reads `text`; the first final refusal it completes.
    pub fn feed(&mut self, text: &str) -> Option<Refusal> {
        let mut found = None;
        let mut rest = text;
        while let Some(at) = rest.find('\n') {
            let piece = &rest[..at];
            rest = &rest[at + 1..];
            if std::mem::take(&mut self.skipping)
                || self.partial.len() + piece.len() > MAX_CONSOLE_LINE
            {
                self.partial.clear();
                continue;
            }
            self.partial.push_str(piece);
            let line = std::mem::take(&mut self.partial);
            let refusal = self.line(line.trim_end_matches('\r'));
            found = found.or(refusal);
        }
        if self.skipping || self.partial.len() + rest.len() > MAX_CONSOLE_LINE {
            self.partial.clear();
            self.skipping = true;
        } else {
            self.partial.push_str(rest);
        }
        found
    }

    fn line(&mut self, line: &str) -> Option<Refusal> {
        let status = line.strip_prefix(STATUS)?;
        if status.starts_with("begin ") {
            self.failed = None;
            self.said = None;
            self.fetching = None;
            self.egress_failing = None;
        } else if status == "end" {
            if let Some(fetch) = self.fetching.take() {
                self.fetch = Some(fetch);
            }
            self.egress_down = self.egress_failing.take();
            let said = self.said.take();
            let Exit {
                code,
                restarts,
                gave_up,
            } = self.failed.take()?;
            let ends = gave_up
                || match on_exit(code) {
                    OnExit::Ends => true,
                    OnExit::EndsWhen(words) => said
                        .as_deref()
                        .is_some_and(|s| words.iter().any(|w| s.contains(w))),
                    OnExit::GoesOn => false,
                };
            return ends.then(|| Refusal {
                code,
                restarts,
                line: said.map(|s| clean_line(&s, MAX_LINE_CHARS)),
                gave_up,
            });
        } else if let Some(unit) = status.strip_prefix("infer=") {
            self.failed = failed_exit(unit);
            self.said = None;
        } else if let Some(tail) = status.strip_prefix("infer_tail=") {
            let code = self.failed?.code;
            self.said = said_before_exit(tail, code).map(str::to_string);
        } else if let Some(unit) = status.strip_prefix("fetch=") {
            self.fetching = fetch_state(unit);
        } else if let Some(unit) = status.strip_prefix("egress_socket=") {
            self.egress_failing = egress_failed(unit);
        }
        None
    }

    /// The egress socket failed, in the last whole block; none when that
    /// block had no such line or the socket did not fail.
    pub fn egress_down(&self) -> Option<&EgressDown> {
        self.egress_down.as_ref()
    }

    /// The model download's state in the last whole block that had a
    /// `fetch=` line this reader understands; none before one.
    pub fn fetch(&self) -> Option<Fetch> {
        self.fetch
    }

    /// The next text does not follow the last (the console dropped output).
    pub fn gap(&mut self) {
        self.partial.clear();
        self.skipping = false;
        self.failed = None;
        self.said = None;
        self.fetching = None;
        self.egress_failing = None;
    }
}

/// One line for the terminal: control characters (escape sequences included)
/// and invisible format characters removed, at most `max` characters, `…`
/// when cut.
pub fn clean_line(s: &str, max: usize) -> String {
    let kept: String = s
        .chars()
        .filter(|&c| !c.is_control() && !invisible(c))
        .collect();
    let kept = kept.trim();
    if kept.chars().count() <= max {
        return kept.to_string();
    }
    let mut out: String = kept.chars().take(max).collect();
    out.push('…');
    out
}

/// Format characters that hide or reorder text on a terminal: soft hyphen,
/// bidi marks and overrides, zero-width ones, interlinear annotations, tags.
fn invisible(c: char) -> bool {
    matches!(c,
        '\u{ad}' | '\u{61c}' | '\u{180e}' | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}'
        | '\u{2060}'..='\u{2064}' | '\u{2066}'..='\u{206f}' | '\u{feff}'
        | '\u{fff9}'..='\u{fffb}' | '\u{e0000}'..='\u{e007f}')
}

/// x0ne-infer's last exit, as one `infer=` line reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Exit {
    code: i32,
    restarts: u64,
    /// `ActiveState=failed SubState=failed`: systemd schedules no restart.
    gave_up: bool,
}

/// `Result=exit-code … ExecMainStatus=C … NRestarts=N`, C not 0, each key
/// once, and N at least [`MIN_RESTARTS`] unless systemd gave up
/// (`ActiveState=failed SubState=failed`). Anything else: None.
fn failed_exit(unit: &str) -> Option<Exit> {
    let f = UnitFields::of(unit)?;
    let (code, restarts) = (f.code?, f.restarts?);
    // systemd 257.13 (2026-10-30): RestartPreventExitStatus= and the start limit
    // leave `failed`/`failed`, a pending restart `failed-before-auto-restart`.
    // A forged line only ends the wait sooner; the host can stop the VM anyway.
    let gave_up = f.gave_up();
    (f.result? == "exit-code" && code != 0 && (gave_up || restarts >= MIN_RESTARTS)).then_some(
        Exit {
            code,
            restarts,
            gave_up,
        },
    )
}

/// systemd's fields of one unit, as a status line gives them.
struct UnitFields<'a> {
    result: Option<&'a str>,
    code: Option<i32>,
    restarts: Option<u64>,
    active: Option<&'a str>,
    sub: Option<&'a str>,
}

impl<'a> UnitFields<'a> {
    /// `Key=value` pairs, each key at most once and the numbers numbers;
    /// anything else: None. A key this reader does not use is skipped.
    fn of(unit: &'a str) -> Option<Self> {
        let (mut result, mut code, mut restarts) = (None, None, None);
        let (mut active, mut sub) = (None, None);
        for pair in unit.split_ascii_whitespace() {
            let (key, value) = pair.split_once('=')?;
            let slot = match key {
                "Result" => &mut result,
                "ExecMainStatus" => &mut code,
                "NRestarts" => &mut restarts,
                "ActiveState" => &mut active,
                "SubState" => &mut sub,
                _ => continue,
            };
            if slot.replace(value).is_some() {
                return None;
            }
        }
        Some(UnitFields {
            result,
            code: code.map(str::parse).transpose().ok()?,
            restarts: restarts.map(str::parse).transpose().ok()?,
            active,
            sub,
        })
    }

    /// `ActiveState=failed SubState=failed`: systemd schedules no restart.
    fn gave_up(&self) -> bool {
        self.active == Some("failed") && self.sub == Some("failed")
    }
}

/// The download's state, from one `fetch=` line. A unit that has not
/// started (`inactive`), or fields that fit none of the states: None. The
/// exit code is kept only when systemd's result is `exit-code`: after a
/// signal the same field holds the signal's number.
fn fetch_state(unit: &str) -> Option<Fetch> {
    let f = UnitFields::of(unit)?;
    let restarts = f.restarts?;
    let failed_with = f.code.filter(|c| *c != 0 && f.result == Some("exit-code"));
    match (f.active?, f.sub) {
        // With an exit code other than 0, or with a result that is neither
        // success nor an exit code: a signal, a timeout. A forged line only
        // ends the wait sooner.
        ("failed", _) if f.gave_up() => {
            let coded = f.result == Some("exit-code");
            (failed_with.is_some() || (!coded && f.result.is_some_and(|r| r != "success")))
                .then_some(Fetch::GaveUp {
                    code: failed_with,
                    restarts,
                })
        }
        ("active", _) if f.result == Some("success") => Some(Fetch::Done { restarts }),
        // Between two attempts, or in one that follows a failed one.
        ("activating", Some("auto-restart")) => Some(Fetch::Retrying {
            restarts,
            last_exit: failed_with,
        }),
        ("activating", _) if restarts > 0 => Some(Fetch::Retrying {
            restarts,
            last_exit: failed_with,
        }),
        ("activating", _) => Some(Fetch::Running),
        _ => None,
    }
}

/// The egress socket's state, from one `egress_socket=` line: failed
/// (`ActiveState=failed SubState=failed`) gives its result; a socket that
/// listens or has not started, or fields that fit nothing: None. A forged
/// line only ends the wait sooner.
fn egress_failed(unit: &str) -> Option<EgressDown> {
    let f = UnitFields::of(unit)?;
    f.gave_up().then(|| EgressDown {
        result: f.result.map(|r| clean_line(r, MAX_RESULT_CHARS)),
    })
}

/// The line x0ne-infer printed before its last exit with `code`, in the
/// journal's tail: none when another exit, a start, or the tail's cut comes first.
fn said_before_exit(tail: &str, code: i32) -> Option<&str> {
    let exit = format!("Main process exited, code=exited, status={code}/");
    let entries: Vec<&str> = tail.split('|').collect();
    let at = entries.iter().rposition(|e| e.contains(&exit))?;
    for entry in entries[..at].iter().rev() {
        if entry.starts_with(SAID) {
            return Some(entry);
        }
        if entry.contains("status=") || entry.contains("Started ") {
            return None;
        }
    }
    None
}

/// What one read of the console gave `up`.
#[derive(Debug, PartialEq, Eq)]
pub enum Read {
    Nothing,
    Refused(Refusal),
    /// The model download's state, to say: it changed since the one said
    /// last ([`Fetch`]). [`Fetch::GaveUp`] ends the wait, the others do not.
    Fetch(Fetch),
    /// The egress socket failed ([`EgressDown`]): x0ne-infer does not start
    /// again. Ends the wait.
    EgressDown(EgressDown),
    /// [`MAX_FAILED_READS`] reads failed in a row: `up` stops reading. The last error.
    GaveUp(String),
}

/// `up`'s reads of the console while it waits for the verdict.
#[derive(Debug, Default)]
pub struct Reader {
    watch: Watch,
    next: u64,
    failed: u32,
    /// The download's state `take` returned last.
    fetch_said: Option<Fetch>,
}

impl Reader {
    /// Where the next read starts (GCE's `start`).
    pub fn start(&self) -> u64 {
        self.next
    }

    /// False once [`MAX_FAILED_READS`] reads failed in a row.
    pub fn reading(&self) -> bool {
        self.failed < MAX_FAILED_READS
    }

    /// One read's result. A read that does not follow the last (`start` past
    /// it) drops the unfinished line; one that goes back counts as failed.
    pub fn take(&mut self, read: Result<SerialChunk, String>) -> Read {
        let chunk = match read {
            Ok(c) if c.start >= self.next && c.next >= c.start => c,
            Ok(c) => {
                return self.fail(format!(
                    "positions {}..{} after {}",
                    c.start, c.next, self.next
                ))
            }
            Err(e) => return self.fail(e),
        };
        self.failed = 0;
        if chunk.start > self.next {
            self.watch.gap();
        }
        self.next = chunk.next;
        if let Some(refusal) = self.watch.feed(&chunk.contents) {
            return Read::Refused(refusal);
        }
        if let Some(down) = self.watch.egress_down() {
            return Read::EgressDown(down.clone());
        }
        match self.watch.fetch() {
            Some(fetch) if fetch.news_after(self.fetch_said.as_ref()) => {
                self.fetch_said = Some(fetch);
                Read::Fetch(fetch)
            }
            _ => Read::Nothing,
        }
    }

    fn fail(&mut self, error: String) -> Read {
        self.failed += 1;
        if self.failed == MAX_FAILED_READS {
            Read::GaveUp(crate::sanitize(&error, MAX_LINE_CHARS))
        } else {
            Read::Nothing
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lines 941 and 982-1005 of the serial console of the VM refused on
    /// 2026-10-25 (x0ne-cvm 0.2.4), byte for byte: CRLF, escape sequences.
    /// Two status blocks, at 0 and 3 restarts.
    const RUN_B: &str = include_str!("../tests/serial/td-refused-76.txt");
    const RUN_B_LINE: &str = "x0ne-infer: live TCB verification failed: TCB status OutOfDate \
        for FMSPC 00806f050000 is not accepted (level dated 2026-02-11T00:00:00Z)";

    fn block(code: i32, restarts: u64, tail: &str) -> String {
        format!(
            "x0ne-cvm-status: begin uptime_s=30\r\n\
             x0ne-cvm-status: infer=Result=exit-code NRestarts={restarts} ExecMainStatus={code} ActiveState=activating SubState=auto-restart\r\n\
             x0ne-cvm-status: listen_tcp=\r\n\
             x0ne-cvm-status: infer_tail={tail}\r\n\
             x0ne-cvm-status: end\r\n"
        )
    }

    fn exit_tail(said: &str, code: i32, restart: u64) -> String {
        format!(
            "Started x0ne-infer.service - x0ne confidential inference server (I5).|{said}|\
             x0ne-infer.service: Main process exited, code=exited, status={code}/n/a|\
             x0ne-infer.service: Failed with result 'exit-code'.|\
             x0ne-infer.service: Scheduled restart job, restart counter is at {restart}.|"
        )
    }

    #[test]
    fn the_refused_run_of_2026_10_25_ends_the_wait_at_its_second_block() {
        let at = RUN_B.find("x0ne-cvm-status: begin uptime_s=61").unwrap();
        let mut w = Watch::default();
        assert_eq!(w.feed(&RUN_B[..at]), None, "0 restarts: not yet");
        let r = w
            .feed(&RUN_B[at..])
            .expect("3 restarts, exit 76, Intel's rating");
        assert_eq!(
            r,
            Refusal {
                code: 76,
                restarts: 3,
                line: Some(RUN_B_LINE.into()),
                gave_up: false,
            }
        );
    }

    /// Lines 980-1012 of the serial console of the TD that served on
    /// 2026-10-30 (x0ne-cvm 0.2.7), byte for byte: three status blocks with
    /// systemd's fields only, no `infer_tail=` (x0ne-OS removed it on 2026-10-27).
    const SERVED_0_2_7: &str = include_str!("../tests/serial/cvm-0.2.7-served.txt");
    /// Lines 980-1002 of that console, its two `infer=` lines replaced by an
    /// exit 65 at 1 then 3 restarts, in the fields and order `systemctl show`
    /// printed them, `models_gib` set to 0: that TD never exited.
    const EXIT_65_0_2_7: &str = include_str!("../tests/serial/cvm-0.2.7-exit-65.txt");

    /// x0ne-OS 0.2.7 prints systemd's fields and no journal line: a final
    /// code ends the wait on its own. Were the tail still required, `up`
    /// would wait to its boot deadline (12 min on an H100) and exit 93.
    #[test]
    fn a_0_2_7_console_ends_the_wait_on_a_final_exit_code_alone() {
        let at = EXIT_65_0_2_7
            .find("x0ne-cvm-status: begin uptime_s=62")
            .unwrap();
        let mut w = Watch::default();
        assert_eq!(w.feed(&EXIT_65_0_2_7[..at]), None, "1 restart: not yet");
        let r = w.feed(&EXIT_65_0_2_7[at..]).expect("3 restarts, exit 65");
        assert_eq!((r.code, r.restarts), (65, 3));
        assert_eq!(r.line, None, "the console carries no line of x0ne-infer");
    }

    /// The served console ends nothing, and a code final only with
    /// x0ne-infer's words (76, 77) goes on without them.
    #[test]
    fn a_0_2_7_console_without_words_ends_only_on_a_code_final_by_itself() {
        assert_eq!(Watch::default().feed(SERVED_0_2_7), None);
        for (code, ends) in [
            (65, true),
            (101, true),
            (103, true),
            (2, true),
            (95, true),
            (76, false),
            (77, false),
            (75, false),
            (64, false),
        ] {
            let console =
                EXIT_65_0_2_7.replace("ExecMainStatus=65", &format!("ExecMainStatus={code}"));
            let got = Watch::default()
                .feed(&console)
                .map(|r| (r.code, r.restarts));
            assert_eq!(got, ends.then_some((code, 3)), "exit {code}");
        }
    }

    /// The status blocks of an image whose unit sets
    /// `RestartPreventExitStatus=103`: x0ne-infer running, then its exit 103
    /// that systemd does not restart, `NRestarts=0`, the unit failed; that
    /// `infer=` line as systemd 257.13 printed it (x0ne-OS's test harness,
    /// 2026-10-30).
    const EXIT_103_NO_RESTART: &str = include_str!("../tests/serial/cvm-exit-103-no-restart.txt");
    const GAVE_UP: &str = "Result=exit-code NRestarts=0 ExecMainCode=1 ExecMainStatus=103 \
                           ActiveState=failed SubState=failed";

    /// systemd gave up (`ActiveState=failed SubState=failed`): no start comes
    /// next, so the block ends the wait, whatever the code and the restarts.
    /// Counting restarts alone, `up` waited to its boot deadline (exit 93).
    #[test]
    fn systemd_giving_up_ends_the_wait_whatever_the_code_and_the_restarts() {
        assert!(EXIT_103_NO_RESTART.contains(GAVE_UP));
        let at = EXIT_103_NO_RESTART
            .find("x0ne-cvm-status: begin uptime_s=62")
            .unwrap();
        let mut w = Watch::default();
        assert_eq!(w.feed(&EXIT_103_NO_RESTART[..at]), None, "running");
        let r = w
            .feed(&EXIT_103_NO_RESTART[at..])
            .expect("exit 103, systemd gave up");
        assert_eq!(
            (r.code, r.restarts, r.line, r.gave_up),
            (103, 0, None, true)
        );
        for (code, restarts) in [(75, 0), (76, 0), (77, 1), (64, 0), (65, 0), (96, 4)] {
            let unit = GAVE_UP
                .replace("ExecMainStatus=103", &format!("ExecMainStatus={code}"))
                .replace("NRestarts=0", &format!("NRestarts={restarts}"));
            let got = Watch::default()
                .feed(&EXIT_103_NO_RESTART.replace(GAVE_UP, &unit))
                .map(|r| (r.code, r.restarts));
            assert_eq!(got, Some((code, restarts)), "exit {code}");
        }
    }

    /// The lines systemd 257.13 printed under x0ne-OS's test harness on
    /// 2026-10-30: exit 75 at its start limit (a test drop-in,
    /// `RestartSec=100ms`) ends the wait as systemd gave up; exit 75 while
    /// systemd restarts it goes on.
    #[test]
    fn the_start_limit_ends_the_wait_and_a_restart_on_its_way_does_not() {
        let limit = "Result=exit-code NRestarts=5 ExecMainCode=1 ExecMainStatus=75 \
                     ActiveState=failed SubState=failed";
        let again = "Result=exit-code NRestarts=3 ExecMainCode=1 ExecMainStatus=75 \
                     ActiveState=activating SubState=auto-restart";
        let r = Watch::default()
            .feed(&EXIT_103_NO_RESTART.replace(GAVE_UP, limit))
            .expect("start limit");
        assert_eq!((r.code, r.restarts, r.gave_up), (75, 5, true));
        let again = EXIT_103_NO_RESTART.replace(GAVE_UP, again);
        assert_eq!(Watch::default().feed(&again), None);
    }

    /// The code's meaning when the list names it, else what systemd did;
    /// x0ne-infer's line first when a tail gives it.
    #[test]
    fn a_refusal_says_the_code_or_what_systemd_did() {
        let r = |code, restarts, gave_up, line: Option<&str>| Refusal {
            code,
            restarts,
            line: line.map(str::to_string),
            gave_up,
        };
        assert!(r(103, 0, true, None)
            .reason()
            .starts_with("exit 103 means: NRAS refused the key"));
        assert_eq!(
            r(70, 5, true, None).reason(),
            "systemd stopped restarting x0ne-infer after 5 restarts; last exit 70"
        );
        assert_eq!(
            r(70, 2, false, None).reason(),
            "exit 70 means: not in x0ne-engine's list"
        );
        assert_eq!(r(76, 3, true, Some(RUN_B_LINE)).reason(), RUN_B_LINE);
    }

    /// Only `ActiveState=failed SubState=failed` on an exit code ends the wait
    /// before two restarts: a restart on its way, a signal, an exit 0, a field
    /// twice or missing leave it as it was.
    #[test]
    fn only_systemd_giving_up_on_an_exit_code_ends_the_wait_early() {
        for (from, to) in [
            ("SubState=failed", "SubState=failed-before-auto-restart"),
            (
                "ActiveState=failed SubState=failed",
                "ActiveState=activating SubState=auto-restart",
            ),
            ("ActiveState=failed", "ActiveState=inactive"),
            ("Result=exit-code", "Result=signal"),
            ("ExecMainStatus=103", "ExecMainStatus=0"),
            (
                "ActiveState=failed",
                "ActiveState=failed ActiveState=failed",
            ),
            (" SubState=failed", ""),
        ] {
            let console = EXIT_103_NO_RESTART.replace(GAVE_UP, &GAVE_UP.replacen(from, to, 1));
            assert_ne!(console, EXIT_103_NO_RESTART, "{to}");
            assert_eq!(Watch::default().feed(&console), None, "{from} -> {to}");
        }
    }

    #[test]
    fn the_console_may_arrive_in_any_pieces() {
        for size in [1, 2, 3, 7, 64, 333] {
            let mut w = Watch::default();
            let bytes: Vec<char> = RUN_B.chars().collect();
            let found: Vec<Refusal> = bytes
                .chunks(size)
                .filter_map(|c| w.feed(&c.iter().collect::<String>()))
                .collect();
            assert_eq!(found.len(), 1, "pieces of {size}");
            assert_eq!(
                found[0].line.as_deref(),
                Some(RUN_B_LINE),
                "pieces of {size}"
            );
        }
    }

    #[test]
    fn a_final_code_ends_the_wait_only_after_two_restarts() {
        let said = "x0ne-infer: gate refused, not serving: evidence rejected by the verifier: \
                    GPU attestation: per-GPU token GPU-0: secboot is false, not true";
        for (restarts, ends) in [(0, false), (1, false), (2, true), (20, true)] {
            let mut w = Watch::default();
            let got = w.feed(&block(65, restarts, &exit_tail(said, 65, restarts)));
            assert_eq!(got.is_some(), ends, "{restarts} restarts");
        }
    }

    /// The other causes of 75 and 76, and every code the list keeps waiting
    /// on: the wait goes on however many restarts.
    #[test]
    fn a_cause_that_may_pass_never_ends_the_wait() {
        let cases = [
            (75, "x0ne-infer: NRAS attestation failed: NRAS POST https://nras.attestation.nvidia.com/v4/attest/gpu: 503"),
            (76, "x0ne-infer: live TCB verification failed: PCS answered 503 Service Unavailable for https://api.trustedservices.intel.com/tdx/certification/v4/tcb?fmspc=00806f050000"),
            (76, "x0ne-infer: PCK CRL unreachable, not serving: GET https://api.trustedservices.intel.com/sgx/certification/v4/pckcrl?ca=platform: timeout"),
            (76, "x0ne-infer: live TCB verification failed: tcbInfo was issued 90000 s before now; this verifier accepts at most 86400 s"),
            (77, "x0ne-infer: sealed weights: sha256 mismatch; the file was deleted"),
            (96, "x0ne-infer: pull qwen3:32b: GET https://huggingface.co/...: connection reset"),
            (64, "x0ne-infer: no evidence, not serving: configfs-tsm: no such file"),
            (74, "x0ne-infer: GPU evidence collection failed: NVML not ready"),
            (123, "x0ne-infer: a code this list does not know"),
        ];
        for (code, said) in cases {
            let mut w = Watch::default();
            for n in 2..30 {
                assert_eq!(
                    w.feed(&block(code, n, &exit_tail(said, code, n))),
                    None,
                    "{code}: {said}"
                );
            }
        }
    }

    #[test]
    fn each_final_cause_of_76_and_77_ends_the_wait() {
        let cases = [
            (76, "x0ne-infer: live TCB verification failed: no TCB level matches the platform's SVNs (below every published level)"),
            (76, "x0ne-infer: live TCB verification failed: TDX module version 3 (TDX_03) has no identity in tcbInfo"),
            (76, "x0ne-infer: live TCB verification failed: tcbInfo is Intel's TCB evaluation 20; this verifier requires at least 22 (the TCB recovery its policy names)"),
            (77, "x0ne-infer: qwen3:32b: served digest aaaa is not the catalog's pin bbbb; not served"),
            (95, "x0ne-infer: --cloud-config /run/x0ne/config.json: schema"),
        ];
        for (code, said) in cases {
            let mut w = Watch::default();
            let r = w.feed(&block(code, 2, &exit_tail(said, code, 2)));
            assert_eq!(
                r.map(|r| (r.code, r.line)),
                Some((code, Some(said.to_string())))
            );
        }
    }

    /// The line must be the one printed before this exit: an earlier exit's
    /// line, a tail cut before it, or a running TD end nothing.
    #[test]
    fn the_line_must_belong_to_the_exit_the_block_reports() {
        let tcb = "x0ne-infer: live TCB verification failed: TCB status OutOfDate for FMSPC 00 is not accepted (level dated 2026-02-11T00:00:00Z)";
        // 76 now, but its line was cut off; the 76 line above belongs to a 75 exit.
        let tail = format!(
            "{tcb}|x0ne-infer.service: Main process exited, code=exited, status=75/n/a|\
             Started x0ne-infer.service - x0ne confidential inference server (I5).|\
             x0ne-infer.service: Main process exited, code=exited, status=76/PROTOCOL|"
        );
        assert_eq!(Watch::default().feed(&block(76, 5, &tail)), None);
        // The status entry cut off the tail.
        let cut = format!("Started x0ne-infer.service|{tcb}");
        assert_eq!(Watch::default().feed(&block(76, 5, &cut)), None);
        // Running again: ExecMainStatus=0, the old line in its tail.
        let running = format!(
            "x0ne-cvm-status: begin uptime_s=247\r\n\
             x0ne-cvm-status: infer=Result=success NRestarts=20 ExecMainStatus=0 ActiveState=active SubState=running\r\n\
             x0ne-cvm-status: infer_tail={}\r\nx0ne-cvm-status: end\r\n",
            exit_tail(tcb, 76, 19)
        );
        assert_eq!(Watch::default().feed(&running), None);
        // A tail with no infer= line before it in its block.
        let orphan = format!(
            "x0ne-cvm-status: begin uptime_s=30\r\nx0ne-cvm-status: infer_tail={}\r\n",
            exit_tail(tcb, 76, 3)
        );
        assert_eq!(Watch::default().feed(&orphan), None);
        // Another block's infer= line does not carry over.
        let mut w = Watch::default();
        let first = block(76, 3, "nothing");
        assert_eq!(w.feed(&first), None);
        let next = format!(
            "x0ne-cvm-status: begin uptime_s=61\r\nx0ne-cvm-status: infer_tail={}\r\n",
            exit_tail(tcb, 76, 3)
        );
        assert_eq!(w.feed(&next), None);
    }

    #[test]
    fn a_hostile_line_is_cleaned_and_bounded() {
        let said = format!(
            "x0ne-infer: gate refused\x1b[2J\x1b]0;evil title\x07, not serving\u{202e}\u{200b}: {}",
            "A".repeat(2000)
        );
        let r = Watch::default()
            .feed(&block(65, 2, &exit_tail(&said, 65, 2)))
            .expect("65 is final");
        let line = r.line.expect("its line");
        assert!(
            line.starts_with("x0ne-infer: gate refused[2J]0;evil title, not serving: AAA"),
            "{line}"
        );
        assert!(!line.chars().any(|c| c.is_control()), "{line:?}");
        assert!(!line.contains('\u{202e}') && !line.contains('\u{200b}'));
        assert_eq!(line.chars().count(), MAX_LINE_CHARS + 1);
        assert!(line.ends_with('…'));
    }

    /// A line past [`MAX_CONSOLE_LINE`] is skipped whole and holds no memory;
    /// the lines after it are read.
    #[test]
    fn a_line_without_end_is_skipped_and_the_next_ones_read() {
        let mut w = Watch::default();
        let flood = "x0ne-cvm-status: infer_tail=".to_string() + &"B".repeat(64 * 1024);
        for piece in flood.as_bytes().chunks(1000) {
            assert_eq!(w.feed(std::str::from_utf8(piece).unwrap()), None);
            assert!(w.partial.len() <= MAX_CONSOLE_LINE);
        }
        assert_eq!(w.feed("\r\n"), None);
        let r = w.feed(RUN_B).expect("read after the flood");
        assert_eq!(r.line.as_deref(), Some(RUN_B_LINE));
    }

    fn chunk(start: u64, contents: &str) -> SerialChunk {
        SerialChunk {
            start,
            next: start + contents.len() as u64,
            contents: contents.into(),
        }
    }

    #[test]
    fn the_reader_follows_next_and_ends_on_the_refusal() {
        let at = RUN_B.find("x0ne-cvm-status: begin uptime_s=61").unwrap();
        let mut r = Reader::default();
        assert_eq!(r.start(), 0);
        assert_eq!(r.take(Ok(chunk(0, &RUN_B[..at]))), Read::Nothing);
        assert_eq!(r.start(), at as u64);
        assert_eq!(r.take(Ok(chunk(at as u64, ""))), Read::Nothing);
        assert_eq!(r.start(), at as u64);
        match r.take(Ok(chunk(at as u64, &RUN_B[at..]))) {
            Read::Refused(t) => assert_eq!((t.code, t.line.as_deref()), (76, Some(RUN_B_LINE))),
            other => panic!("{other:?}"),
        }
    }

    /// Output Google discarded (more than 1 MB since the last read): the
    /// unfinished line before the gap is not joined to the text after it.
    #[test]
    fn a_gap_in_the_console_drops_the_unfinished_line() {
        let mut r = Reader::default();
        let head = "x0ne-cvm-status: infer=Result=exit-code NRestarts=9 ExecMainSta";
        assert_eq!(r.take(Ok(chunk(0, head))), Read::Nothing);
        let tail = format!(
            "tus=65 ActiveState=activating\r\nx0ne-cvm-status: infer_tail={}\r\n",
            exit_tail("x0ne-infer: gate refused, not serving: x", 65, 9)
        );
        assert_eq!(r.take(Ok(chunk(5_000_000, &tail))), Read::Nothing);
        assert_eq!(r.start(), 5_000_000 + tail.len() as u64);
    }

    #[test]
    fn three_failed_reads_in_a_row_stop_the_reading_and_say_why_once() {
        let mut r = Reader::default();
        assert_eq!(r.take(Err("403".into())), Read::Nothing);
        assert_eq!(r.take(Ok(chunk(0, "SeaBIOS\r\n"))), Read::Nothing);
        assert_eq!(r.take(Err("403".into())), Read::Nothing);
        assert_eq!(r.take(Err("403".into())), Read::Nothing);
        assert!(r.reading());
        assert_eq!(
            r.take(Err("permission \x1b[31mdenied".into())),
            Read::GaveUp("permission ?[31mdenied".into())
        );
        assert!(!r.reading());
        // Positions that go backwards are a failed read, not text.
        let mut r = Reader::default();
        assert_eq!(r.take(Ok(chunk(0, "abc"))), Read::Nothing);
        let back = SerialChunk {
            start: 1,
            next: 2,
            contents: "b".into(),
        };
        assert_eq!(r.take(Ok(back)), Read::Nothing);
        assert_eq!(r.start(), 3);
    }

    /// 96 has three causes on a TD that downloads nothing itself: the
    /// catalog's refusal, a store that does not hold the model as pinned,
    /// and sealed weights that cannot be served.
    #[test]
    fn exit_96_names_the_catalog_the_store_and_sealed_weights() {
        let w = why(96).expect("96 is in the list");
        for cause in [
            "the catalog does not serve it in cloud mode",
            "the store does not hold it as pinned",
            "sealed weights",
        ] {
            assert!(w.contains(cause), "96 does not name {cause:?}: {w}");
        }
        assert!(!w.starts_with("the pull failed"), "{w}");
    }

    /// A process that exited 72 read index and shards that disagree. 72's
    /// other source, a load that fails after the key release, ends no
    /// process: a console refusal does not print it.
    #[test]
    fn a_console_refusal_of_72_names_the_store_only() {
        let w = why(72).expect("72 is in the list");
        assert!(w.contains("index and shards disagree"), "{w}");
        let refusal = Refusal {
            code: 72,
            restarts: 0,
            line: None,
            gave_up: true,
        };
        let said = refusal.reason();
        assert!(said.starts_with("exit 72 means: the model's index and shards disagree"));
        for other in ["key release", "/v2/ready", "warm-up"] {
            assert!(
                !said.contains(other),
                "a console refusal says {other:?}: {said}"
            );
        }
    }

    /// The count is worded for what it is: no "1 restarts", and a first
    /// failure is not "0 restarts so far".
    #[test]
    fn a_retry_count_is_worded_for_its_number() {
        let retrying = |restarts| {
            Fetch::Retrying {
                restarts,
                last_exit: None,
            }
            .said()
        };
        assert!(
            retrying(0).starts_with("retrying after a first failure. "),
            "{}",
            retrying(0)
        );
        assert!(
            retrying(1).starts_with("retrying, 1 restart so far. "),
            "{}",
            retrying(1)
        );
        assert!(
            retrying(2).starts_with("retrying, 2 restarts so far. "),
            "{}",
            retrying(2)
        );
        assert_eq!(Fetch::Done { restarts: 1 }.said(), "done after 1 restart");
    }

    /// A status block with a `fetch=` line, x0ne-infer not started yet.
    fn fetch_block(fetch: &str) -> String {
        format!(
            "x0ne-cvm-status: begin uptime_s=30\r\n\
             x0ne-cvm-status: infer=Result=success NRestarts=0 ExecMainCode=0 ExecMainStatus=0 ActiveState=inactive SubState=dead\r\n\
             x0ne-cvm-status: fetch={fetch}\r\n\
             x0ne-cvm-status: end\r\n"
        )
    }

    fn fetch_of(fetch: &str) -> Option<Fetch> {
        let mut w = Watch::default();
        assert_eq!(
            w.feed(&fetch_block(fetch)),
            None,
            "a download ends no wait here"
        );
        w.fetch()
    }

    #[test]
    fn a_fetch_line_reads_as_running_retrying_done_or_given_up() {
        assert_eq!(
            fetch_of("Result=success NRestarts=0 ExecMainCode=0 ExecMainStatus=0 ActiveState=activating SubState=start"),
            Some(Fetch::Running)
        );
        // Between two attempts: the failed exit is still on the line.
        assert_eq!(
            fetch_of("Result=exit-code NRestarts=0 ExecMainCode=1 ExecMainStatus=96 ActiveState=activating SubState=auto-restart"),
            Some(Fetch::Retrying { restarts: 0, last_exit: Some(96) })
        );
        // In an attempt that follows a failed one: the restarts say so.
        assert_eq!(
            fetch_of("Result=success NRestarts=4 ExecMainCode=0 ExecMainStatus=0 ActiveState=activating SubState=start"),
            Some(Fetch::Retrying { restarts: 4, last_exit: None })
        );
        assert_eq!(
            fetch_of("ActiveState=active SubState=exited Result=success ExecMainCode=1 ExecMainStatus=0 NRestarts=2"),
            Some(Fetch::Done { restarts: 2 })
        );
        assert_eq!(
            fetch_of("Result=exit-code NRestarts=0 ExecMainCode=1 ExecMainStatus=95 ActiveState=failed SubState=failed"),
            Some(Fetch::GaveUp { code: Some(95), restarts: 0 })
        );
    }

    /// Failed for good on something other than an exit code: given up, and
    /// the number in the status field (a signal's) is not taken for a code.
    #[test]
    fn a_fetch_line_failed_for_good_without_an_exit_code_is_given_up() {
        for result in ["signal", "timeout", "oom-kill"] {
            assert_eq!(
                fetch_of(&format!(
                    "Result={result} NRestarts=5 ExecMainCode=2 ExecMainStatus=9 ActiveState=failed SubState=failed"
                )),
                Some(Fetch::GaveUp { code: None, restarts: 5 }),
                "{result}"
            );
        }
        assert_eq!(Fetch::ended_with(None, 1), "no exit code, 1 restart");
        assert_eq!(Fetch::ended_with(Some(95), 0), "exit 95, 0 restarts");
        assert!(Fetch::reason(None).starts_with("systemd reports it failed without an exit code"));
    }

    #[test]
    fn a_fetch_line_that_fits_no_state_says_nothing() {
        for line in [
            // Not started, or skipped off a TD.
            "Result=success NRestarts=0 ExecMainCode=0 ExecMainStatus=0 ActiveState=inactive SubState=dead",
            // No restart count, a count that is no number, a key twice.
            "Result=success ExecMainStatus=0 ActiveState=activating SubState=start",
            "Result=success NRestarts=many ExecMainStatus=0 ActiveState=activating SubState=start",
            "Result=success NRestarts=1 NRestarts=2 ActiveState=activating SubState=start",
            // Failed, with fields that contradict it: an exit code of 0, a
            // result of success, no result.
            "Result=exit-code NRestarts=0 ExecMainCode=1 ExecMainStatus=0 ActiveState=failed SubState=failed",
            "Result=success NRestarts=0 ExecMainCode=1 ExecMainStatus=0 ActiveState=failed SubState=failed",
            "NRestarts=0 ExecMainStatus=9 ActiveState=failed SubState=failed",
            "",
            "garbage",
        ] {
            assert_eq!(fetch_of(line), None, "{line:?}");
        }
    }

    /// A `fetch=` line counts at its block's `end` line only; a console that
    /// dropped output, or a new `begin`, forgets the unfinished block's.
    #[test]
    fn a_fetch_line_counts_at_the_end_of_its_block() {
        let retrying = "x0ne-cvm-status: fetch=Result=exit-code NRestarts=1 ExecMainStatus=96 ActiveState=activating SubState=auto-restart\r\n";
        let mut w = Watch::default();
        w.feed("x0ne-cvm-status: begin uptime_s=30\r\n");
        w.feed(retrying);
        assert_eq!(w.fetch(), None, "no end line yet");
        w.gap();
        w.feed("x0ne-cvm-status: end\r\n");
        assert_eq!(w.fetch(), None, "the line was before a gap");
        w.feed(retrying);
        w.feed("x0ne-cvm-status: begin uptime_s=60\r\nx0ne-cvm-status: end\r\n");
        assert_eq!(w.fetch(), None, "the line was in a block that did not end");
        w.feed(retrying);
        w.feed("x0ne-cvm-status: end\r\n");
        assert_eq!(
            w.fetch(),
            Some(Fetch::Retrying {
                restarts: 1,
                last_exit: Some(96)
            })
        );
    }

    fn take(r: &mut Reader, text: &str) -> Read {
        let start = r.start();
        r.take(Ok(SerialChunk {
            start,
            next: start + text.len() as u64,
            contents: text.into(),
        }))
    }

    /// `up` is told a download's state when it changes, and a retry count
    /// when it has doubled: a download that retries for long is not silence,
    /// and not a line per block either.
    #[test]
    fn the_reader_gives_a_download_state_when_it_is_news() {
        let retry = |n: u64, code: i32| {
            fetch_block(&format!(
                "Result=exit-code NRestarts={n} ExecMainStatus={code} ActiveState=activating SubState=auto-restart"
            ))
        };
        let retrying = |n, code| {
            Read::Fetch(Fetch::Retrying {
                restarts: n,
                last_exit: Some(code),
            })
        };
        let mut r = Reader::default();
        let running = fetch_block(
            "Result=success NRestarts=0 ExecMainStatus=0 ActiveState=activating SubState=start",
        );
        assert_eq!(take(&mut r, &running), Read::Fetch(Fetch::Running));
        assert_eq!(take(&mut r, &running), Read::Nothing, "said once");
        assert_eq!(take(&mut r, "boot text\r\n"), Read::Nothing);
        assert_eq!(take(&mut r, &retry(1, 96)), retrying(1, 96));
        assert_eq!(take(&mut r, &retry(2, 96)), retrying(2, 96));
        assert_eq!(take(&mut r, &retry(3, 96)), Read::Nothing);
        assert_eq!(take(&mut r, &retry(4, 96)), retrying(4, 96));
        assert_eq!(take(&mut r, &retry(7, 96)), Read::Nothing);
        assert_eq!(
            take(&mut r, &retry(7, 71)),
            retrying(7, 71),
            "another exit code"
        );
        let done = fetch_block(
            "ActiveState=active SubState=exited Result=success ExecMainStatus=0 NRestarts=7",
        );
        assert_eq!(
            take(&mut r, &done),
            Read::Fetch(Fetch::Done { restarts: 7 })
        );
        assert_eq!(take(&mut r, &done), Read::Nothing);
    }

    /// x0ne-infer's own final refusal comes before the download's state.
    #[test]
    fn a_refusal_of_x0ne_infer_comes_before_the_download_state() {
        let text = "x0ne-cvm-status: begin uptime_s=90\r\n\
             x0ne-cvm-status: infer=Result=exit-code NRestarts=0 ExecMainCode=1 ExecMainStatus=96 ActiveState=failed SubState=failed\r\n\
             x0ne-cvm-status: fetch=ActiveState=active SubState=exited Result=success ExecMainStatus=0 NRestarts=0\r\n\
             x0ne-cvm-status: end\r\n";
        let mut r = Reader::default();
        let Read::Refused(refusal) = take(&mut r, text) else {
            panic!("the engine's exit 96, not restarted, ends the wait");
        };
        assert_eq!((refusal.code, refusal.gave_up), (96, true));
        assert!(refusal
            .reason()
            .contains("the store does not hold it as pinned"));
    }

    /// A status block with an `egress_socket=` line, x0ne-infer's line as
    /// x0ne-OS's test of that case printed it (systemd 257.13, its restart job
    /// failed on the failed socket): one exit 75, one restart, no new run.
    fn egress_block(socket: &str) -> String {
        format!(
            "x0ne-cvm-status: begin uptime_s=60\r\n\
             x0ne-cvm-status: infer=Result=exit-code NRestarts=1 ExecMainCode=1 ExecMainStatus=75 ActiveState=activating SubState=auto-restart-queued\r\n\
             x0ne-cvm-status: egress_socket={socket}\r\n\
             x0ne-cvm-status: failed_units=x0ne-egress.service x0ne-egress.socket \r\n\
             x0ne-cvm-status: end\r\n"
        )
    }

    const SOCKET_FAILED: &str = "Result=service-start-limit-hit ActiveState=failed SubState=failed";

    /// x0ne-infer's own line ends no wait here (75 goes on, one restart): the
    /// socket's does, at the block's `end` line.
    #[test]
    fn a_failed_egress_socket_ends_the_wait_with_its_result() {
        let mut r = Reader::default();
        let block = egress_block(SOCKET_FAILED);
        let at = block.find("x0ne-cvm-status: end").unwrap();
        assert_eq!(take(&mut r, &block[..at]), Read::Nothing, "before end");
        assert_eq!(
            take(&mut r, &block[at..]),
            Read::EgressDown(EgressDown {
                result: Some("service-start-limit-hit".into())
            })
        );
        let mut r = Reader::default();
        assert_eq!(
            take(&mut r, &egress_block("ActiveState=failed SubState=failed")),
            Read::EgressDown(EgressDown { result: None })
        );
    }

    /// A socket that listens or has not started, a state that is not failed
    /// on both fields, fields this reader does not take, or no such line:
    /// the wait goes on.
    #[test]
    fn an_egress_socket_line_other_than_failed_leaves_the_wait() {
        for socket in [
            "ActiveState=active SubState=listening Result=success",
            "ActiveState=inactive SubState=dead Result=success",
            "ActiveState=failed SubState=listening Result=resources",
            "ActiveState=failed ActiveState=failed SubState=failed",
            "ActiveState=failed SubState=failed Result",
            "",
        ] {
            let mut r = Reader::default();
            assert_eq!(
                take(&mut r, &egress_block(socket)),
                Read::Nothing,
                "{socket}"
            );
        }
        let mut r = Reader::default();
        let without = egress_block(SOCKET_FAILED).replace(
            &format!("x0ne-cvm-status: egress_socket={SOCKET_FAILED}\r\n"),
            "",
        );
        assert_eq!(take(&mut r, &without), Read::Nothing, "an older image");
    }

    /// The block decides: a failed line in a block cut before its `end`,
    /// then a gap in the console or a new block, then a whole block without
    /// the line.
    #[test]
    fn only_a_whole_block_with_a_failed_egress_socket_ends_the_wait() {
        let failed = egress_block(SOCKET_FAILED);
        let at = failed.find("x0ne-cvm-status: end").unwrap();
        let without = failed.replace(
            &format!("x0ne-cvm-status: egress_socket={SOCKET_FAILED}\r\n"),
            "",
        );
        let mut r = Reader::default();
        assert_eq!(take(&mut r, &failed[..at]), Read::Nothing);
        let start = r.start() + 1000;
        assert_eq!(
            r.take(Ok(chunk(
                start,
                &without[without.find("x0ne-cvm-status: end").unwrap()..]
            ))),
            Read::Nothing,
            "a gap drops the block being read"
        );
        let mut r = Reader::default();
        assert_eq!(take(&mut r, &failed[..at]), Read::Nothing);
        assert_eq!(
            take(&mut r, &without),
            Read::Nothing,
            "a new block starts afresh"
        );
    }

    /// x0ne-infer's own final exit comes before the socket's state.
    #[test]
    fn a_final_exit_of_x0ne_infer_comes_before_the_egress_socket() {
        let text = egress_block(SOCKET_FAILED).replace(
            "Result=exit-code NRestarts=1 ExecMainCode=1 ExecMainStatus=75 ActiveState=activating SubState=auto-restart-queued",
            "Result=exit-code NRestarts=0 ExecMainCode=1 ExecMainStatus=107 ActiveState=failed SubState=failed",
        );
        assert_ne!(text, egress_block(SOCKET_FAILED));
        let mut r = Reader::default();
        let Read::Refused(t) = take(&mut r, &text) else {
            panic!("the engine's exit 107, not restarted, ends the wait");
        };
        assert_eq!((t.code, t.gave_up), (107, true));
    }

    /// A hostile result is cleaned ([`clean_line`]) and cut; the reason says
    /// the result and why the wait ends.
    #[test]
    fn the_egress_socket_reason_says_the_result_and_what_follows() {
        let down = EgressDown {
            result: Some("service-start-limit-hit".into()),
        };
        assert_eq!(
            down.reason(),
            "systemd's result service-start-limit-hit (the egress process failed at five \
             starts within 10 s). x0ne-infer starts only while the socket listens, and \
             nothing starts the socket again before a new boot of the VM"
        );
        assert!(EgressDown { result: None }
            .reason()
            .starts_with("no result from systemd. x0ne-infer starts only"));
        let hostile = format!(
            "ActiveState=failed SubState=failed Result=\u{1b}[31m{}",
            "x".repeat(100)
        );
        let mut r = Reader::default();
        let Read::EgressDown(down) = take(&mut r, &egress_block(&hostile)) else {
            panic!("a failed socket ends the wait");
        };
        // The escape character goes; the 40 characters kept get `…`.
        assert_eq!(
            down.result.as_deref(),
            Some(format!("[31m{}…", "x".repeat(MAX_RESULT_CHARS - 4)).as_str())
        );
    }

    #[test]
    fn a_download_state_says_what_its_exit_code_means() {
        let said = Fetch::Retrying {
            restarts: 3,
            last_exit: Some(96),
        }
        .said();
        assert!(
            said.starts_with("retrying, 3 restarts so far, last exit 96: model unavailable"),
            "{said}"
        );
        assert!(said.ends_with("the wait goes on"), "{said}");
        let said = Fetch::Retrying {
            restarts: 3,
            last_exit: None,
        }
        .said();
        assert!(said.starts_with("retrying, 3 restarts so far. "), "{said}");
        assert_eq!(Fetch::Done { restarts: 0 }.said(), "done");
        assert_eq!(Fetch::Done { restarts: 2 }.said(), "done after 2 restarts");
        assert!(Fetch::reason(Some(95)).starts_with("exit 95 means: cloud config invalid"));
        assert_eq!(
            Fetch::reason(Some(1)),
            "exit 1 means: not in x0ne-engine's list"
        );
        for code in [2, 71, 72, 77, 95, 96] {
            assert!(fetch_why(code).is_some(), "{code}");
        }
        assert_eq!(fetch_why(64), None, "the download collects no evidence");
    }

    #[test]
    fn the_list_names_each_code_once_and_says_why() {
        let mut seen = std::collections::BTreeSet::new();
        for e in TD_EXITS {
            assert!(seen.insert(e.code), "{} twice", e.code);
            assert!(!e.why.is_empty());
        }
        assert_eq!(on_exit(76), OnExit::EndsWhen(TCB_RATING));
        assert_eq!(on_exit(75), OnExit::GoesOn);
        assert_eq!(on_exit(101), OnExit::Ends);
        assert_eq!(on_exit(103), OnExit::Ends);
        assert!(why(103).is_some_and(|w| w.contains("NRAS refused the key")));
        assert_eq!(on_exit(107), OnExit::Ends);
        assert!(why(107).is_some_and(|w| w.contains("egress socket accepts no connection")));
        assert_eq!(why(1000), None);
        assert_eq!(on_exit(1000), OnExit::GoesOn);
    }
}
