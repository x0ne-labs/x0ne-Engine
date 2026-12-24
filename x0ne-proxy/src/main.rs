//! `x0ne-proxy`: the local proxy alone, the binary a client installs (README.md).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use x0ne_proxy::{proxy, release};

const USAGE: &str = "\
x0ne proxy (x0ne-proxy), preview: an OpenAI-compatible API on your own machine, over x0ne's
sealed path only. Not end-to-end confidential as a whole: README.md says what is verified.

  x0ne-proxy --gateway <https url> --key-file <file, mode 600> --pins <pins.toml>
             [--listen 127.0.0.1:8627] [--log-memory-dir <dir>]
             [--local-token-file <file, mode 600>]
             [--key-max-age-secs <0 to 86400, 300 by default: how long a verified key is
              reused; 0 verifies it for every request>]
             [--retry-guard <on|off, on by default: refuse an OpenAI client's automatic
              retry that carries no Idempotency-Key, which may be billed twice; send one
              random Idempotency-Key per call, or set max_retries=0 in the client>]
             [--tcb <transparent|strict, transparent by default: a node is accepted on
              Intel's standard collateral, and each answer names Intel's latest verdict or
              warns that it is missing; strict refuses a node Intel's latest collateral
              does not accept, a forged or withheld one included>]
             [--chat: serve the chat page compiled into this binary at / as well]
  x0ne-proxy --version
  x0ne-proxy --help

With --chat, once it says READY, the same address serves a chat page from this binary:
open http://127.0.0.1:8627/ in a browser on this machine. It talks to this proxy only.
Without --chat, the address serves the API alone.
";

const FLAGS: [&str; 9] = [
    "gateway",
    "key-file",
    "pins",
    "listen",
    "log-memory-dir",
    "local-token-file",
    "key-max-age-secs",
    "retry-guard",
    "tcb",
];

/// The options that take no value: given, they are on.
const SWITCHES: [&str; 1] = ["chat"];

/// `--retry-guard`: on unless `off`; nothing else is taken.
fn retry_guard(value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("on") => Ok(true),
        Some("off") => Ok(false),
        Some(_) => Err("--retry-guard: on or off".into()),
    }
}

/// A word that reads as an option, `--` then lowercase letters, digits and dashes, with or without
/// `=` and a value after them: never taken for a value, as in `ask` and x0ne-run. 2026-12-12
/// (sixth audit): `--log-memory-dir --tcb=strict` took `--tcb=strict` for a directory, and the
/// proxy started under the transparent policy. `./--name` is how a path named like one is given.
fn reads_as_option(v: &str) -> bool {
    v.strip_prefix("--").is_some_and(|n| {
        let n = n.split_once('=').map_or(n, |(name, _)| name);
        n.starts_with(|c: char| c.is_ascii_lowercase())
            && n.chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    })
}

/// Every argument is a known flag with its value: nothing is guessed.
fn parse(args: &[String]) -> Result<HashMap<String, String>, String> {
    let mut flags = HashMap::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let Some(name) = a.strip_prefix("--") else {
            return Err(format!(
                "unexpected argument (secrets are read from files, never from arguments)\n\n{USAGE}"
            ));
        };
        // A value written after `=` is never said again: it may be a secret (sixth audit). Nor
        // is a word that has not the shape and the length of an option's name.
        let option = name.split_once('=').map_or(name, |(option, _)| option);
        let said = if reads_as_option(a) && option.len() <= 24 {
            option
        } else {
            "…"
        };
        if name.contains('=') {
            return Err(format!(
                "--{said}=…: an option and its value are two words\n\n{USAGE}"
            ));
        }
        if SWITCHES.contains(&name) {
            if flags.insert(name.to_string(), String::new()).is_some() {
                return Err(format!("--{name} is given twice"));
            }
            continue;
        }
        if !FLAGS.contains(&name) {
            return Err(format!("unknown option --{said}\n\n{USAGE}"));
        }
        let v = it.next().ok_or_else(|| format!("--{name} needs a value"))?;
        if reads_as_option(v) {
            return Err(format!(
                "--{name} needs a value, and the word after it is another option"
            ));
        }
        if flags.insert(name.to_string(), v.clone()).is_some() {
            return Err(format!("--{name} is given twice"));
        }
    }
    Ok(flags)
}

fn version() -> String {
    format!(
        "x0ne-proxy {}{}",
        env!("CARGO_PKG_VERSION"),
        if release::DEV_BUILD {
            " (dev-node build: TEST anchors, development nodes only, NOT confidential)"
        } else {
            ""
        }
    )
}

async fn run(args: Vec<String>) -> Result<(), String> {
    match args.first().map(String::as_str) {
        None => return Err(USAGE.into()),
        Some("--help" | "-h") => {
            print!("{USAGE}");
            return Ok(());
        }
        Some("--version" | "-V") => {
            println!("{}", version());
            return Ok(());
        }
        _ => {}
    }
    let flags = parse(&args)?;
    let need = |k: &str| {
        flags
            .get(k)
            .map(String::as_str)
            .ok_or_else(|| format!("--{k} is required\n\n{USAGE}"))
    };
    let (key_file, pins_file) = (
        PathBuf::from(need("key-file")?),
        PathBuf::from(need("pins")?),
    );
    // Read before any file: a value that does not read stops here.
    let key_max_age_secs = flags.get("key-max-age-secs").map(String::as_str);
    if key_max_age_secs.is_some() {
        proxy::key_max_age(key_max_age_secs, None)?;
    }
    let retry_guard = retry_guard(flags.get("retry-guard").map(String::as_str))?;
    let tcb = x0ne_proxy::tcb::mode(flags.get("tcb").map(String::as_str))?;
    if release::DEV_BUILD {
        x0ne_proxy::say::err(&format!("WARNING: {}", version()));
    }
    proxy::run(proxy::Cli {
        gateway: need("gateway")?,
        key_file: &key_file,
        pins_file: &pins_file,
        listen: flags
            .get("listen")
            .map_or(proxy::DEFAULT_LISTEN, String::as_str),
        local_token_file: flags.get("local-token-file").map(Path::new),
        log_memory_dir: flags.get("log-memory-dir").map(Path::new),
        key_max_age_secs,
        retry_guard,
        tcb,
        chat: flags.contains_key("chat"),
    })
    .await
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(args).await {
        // The usage is this binary's own text, of several lines; what comes before it, or alone, is
        // one line through the one place a line leaves by: it may quote a file or the gateway.
        match e.strip_suffix(USAGE).map(str::trim_end) {
            Some("") => eprint!("x0ne-proxy: {USAGE}"),
            Some(first) => {
                x0ne_proxy::say::err(&format!("x0ne-proxy: {first}"));
                eprint!("\n{USAGE}");
            }
            // A sentence on the program itself names it once.
            None if e.starts_with("x0ne-proxy ") => x0ne_proxy::say::err(&e),
            None => x0ne_proxy::say::err(&format!("x0ne-proxy: {e}")),
        }
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn only_known_options_are_taken_and_a_bare_argument_is_refused() {
        let flags = parse(&args(&[
            "--gateway",
            "https://g",
            "--listen",
            "127.0.0.1:1",
        ]))
        .unwrap();
        assert_eq!(flags["gateway"], "https://g");
        assert_eq!(flags["listen"], "127.0.0.1:1");
        for bad in [
            &["--key", "x0ne-sk-k"][..],
            &["x0ne-sk-k"],
            &["--gateway"],
            &["--gateway", "a", "--gateway", "b"],
            &["--dev"],
            &["--allow-non-loopback"],
            &["--key=s3cr3t-word"],
            &["--key-file=s3cr3t-word", "--tcb", "strict"],
        ] {
            let e = parse(&args(bad)).expect_err("refused");
            // The words searched are the ones given above: until 2026-12-22 this looked for
            // `x0ne-sk-abc`, which no argument held.
            assert!(
                !e.contains("x0ne-sk-k") && !e.contains("s3cr3t"),
                "the refusal echoes an argument: {e}"
            );
        }
    }

    #[test]
    fn the_chat_page_is_a_switch_off_by_default() {
        assert!(!parse(&args(&["--gateway", "https://g"]))
            .unwrap()
            .contains_key("chat"));
        let flags = parse(&args(&["--chat", "--gateway", "https://g"])).unwrap();
        assert!(flags.contains_key("chat"));
        assert_eq!(flags["gateway"], "https://g");
        // A switch takes no value: the word after it is the next option, or refused.
        assert!(parse(&args(&["--chat", "--chat"])).is_err());
        assert!(parse(&args(&["--chat", "on"])).is_err());
        assert!(parse(&args(&["--chat=on"])).is_err());
        assert!(USAGE.contains("[--chat:"));
    }

    #[test]
    fn the_retry_guard_is_on_unless_turned_off() {
        assert_eq!(retry_guard(None), Ok(true));
        assert_eq!(retry_guard(Some("on")), Ok(true));
        assert_eq!(retry_guard(Some("off")), Ok(false));
        for bad in ["", "no", "false", "0", "OFF"] {
            assert!(retry_guard(Some(bad)).is_err(), "{bad}");
        }
        let flags = parse(&args(&["--retry-guard", "off"])).unwrap();
        assert_eq!(flags["retry-guard"], "off");
    }

    #[test]
    fn the_tcb_policy_is_an_option_and_a_value_that_is_neither_word_stops_the_start() {
        let flags = parse(&args(&["--tcb", "strict"])).unwrap();
        assert_eq!(
            x0ne_proxy::tcb::mode(flags.get("tcb").map(String::as_str)),
            Ok(x0ne_sdk::TcbMode::Strict)
        );
        assert!(parse(&args(&["--tcb"])).is_err());
        assert!(parse(&args(&["--tcb", "strict", "--tcb", "transparent"])).is_err());
        // 2026-12-12 (sixth audit): the option after another was taken for its value.
        for words in [
            &["--log-memory-dir", "--tcb=strict"][..],
            &["--log-memory-dir", "--tcb", "strict"],
            &["--listen", "--tcb=strict", "--tcb", "transparent"],
        ] {
            let e = parse(&args(words)).expect_err("refused");
            assert!(
                e.ends_with("needs a value, and the word after it is another option"),
                "{words:?}: {e}"
            );
        }
        let e = parse(&args(&["--tcb=strict"])).expect_err("refused");
        assert!(
            e.starts_with("--tcb=…: an option and its value are two words"),
            "{e}"
        );
        // A path that starts with `--` and reads as no option is a value.
        let flags = parse(&args(&["--log-memory-dir", "--memory.d"])).unwrap();
        assert_eq!(flags["log-memory-dir"], "--memory.d");
        assert!(USAGE.contains("--tcb <transparent|strict"));
    }
}
