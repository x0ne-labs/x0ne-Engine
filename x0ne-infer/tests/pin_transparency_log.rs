//! scripts/pin-transparency-log.sh on a copy of the files it edits, with log
//! and witness keys made here (never a real key): it pins the log a pin file
//! names, after the archive key, rewrites every "no log" text, and writes
//! nothing when it refuses. Once this tree pins a log, the script refuses it.
//! Here the values it writes pass `transparency::pinned`, and the file passes
//! rustfmt (support/pinned_tree.rs). A rehearsal on a throwaway clone stops at
//! the pin and its own tests: a build refuses a REHEARSAL log, so `make ci` is
//! not the check of that clone; the build of a tree pinned with the release
//! log is checked by `make ci` on the tree of the ceremony.

use ed25519_dalek::SigningKey;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use x0ne_infer::openpgp::build::{primary_block, subkey_block, KeyPair};
use x0ne_infer::tlog::{KeyKind, NoteKey};
use x0ne_infer::transparency::{pinned, Pin};

#[path = "support/pinned_tree.rs"]
mod pinned_tree;

const EDITED: &[&str] = &[
    "scripts/pin-transparency-log.sh",
    "scripts/pin-archive-key.sh",
    "scripts/pin-tree.pl",
    "x0ne-infer/src/archive_key.rs",
    "x0ne-infer/src/transparency.rs",
    "x0ne-engine-cloud/src/up.rs",
    "x0ne-engine-cloud/tests/golden/colors_forced.ansi",
    "docs/cloud.md",
    "docs/attested-channel.md",
    "docs/pinning.md",
    "x0ne-infer/THREAT_MODEL.md",
    "CHANGELOG.md",
    "README.md",
    "FEATURES.md",
    "FEATURES.toml",
    "ci/features.py",
    "docs/README.md",
    "docs/benchmarks.md",
    "docs/hardware-runs.md",
    "docs/sdk-e2e.md",
    "docs/verification.md",
    // README.md's status, moved on 2026-12-09: pinned_tree::PIN_SENTENCES reads it.
    "docs/limitations.md",
];
const RING: &str = "x0ne-infer/archive-key/x0ne-archive-keyring.gpg";
const ORIGIN: &str = "log.x0ne.example/engine/image-references";
const TILES: &str = "https://log.x0ne.example/engine/";
/// The Engine's check the script runs before it writes anything.
const TLOG: &str = env!("CARGO_BIN_EXE_x0ne-engine-tlog");

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

fn read_ws(rel: &str) -> String {
    std::fs::read_to_string(workspace().join(rel)).unwrap()
}

fn pins_none(rel: &str) -> bool {
    read_ws(rel).contains("pub const RELEASE: Option<Pin> = None;")
}

/// The files the script edits, copied; the archive key pinned first, as at
/// the ceremony (by pin-archive-key.sh, unless this tree already pins one).
fn tree() -> tempfile::TempDir {
    let t = bare_tree();
    if pins_none("x0ne-infer/src/archive_key.rs") {
        let (code, out) = pin_key(t.path());
        assert_eq!(code, 0, "{out}");
    }
    // The order of the ceremony: the tree that pins the archive key is
    // committed, and the log is pinned on that commit.
    pinned_tree::commit_all(t.path(), "the archive key");
    t
}

/// scripts/pin-archive-key.sh on the tree `t`, committed first, with a key
/// made here, for PIN_DATE 2026-10-24: its exit code and what it printed.
fn pin_key(t: &Path) -> (i32, String) {
    pin_key_as(t, 7, "2026-10-24")
}

/// `pin_key` with the key made from `seed` (created 2026-10-16), for
/// PIN_DATE `date`.
fn pin_key_as(t: &Path, seed: u8, date: &str) -> (i32, String) {
    let primary = KeyPair::from_seed([seed; 32], 1_792_108_800);
    let sub = KeyPair::from_seed([seed ^ 0x5a; 32], 1_792_108_800);
    let mut ring = primary_block(&primary, b"x0ne archive key (fixture) <a@invalid>", 0);
    ring.extend(subkey_block(&primary, &primary, &sub, 0x02, 0, true));
    let fpr: String = primary
        .fingerprint()
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect();
    // The archive key script pins a git tree with nothing changed
    // since its HEAD, cleared by a check built from that commit.
    let head = pinned_tree::commit_all(t, "tree");
    let tools = tempfile::tempdir().unwrap();
    let check =
        pinned_tree::check_built_from(tools.path(), env!("CARGO_BIN_EXE_x0ne-engine-tlog"), &head);
    let file = t.join("keyring.gpg");
    std::fs::write(&file, ring).unwrap();
    let out = Command::new("bash")
        .arg(t.join("scripts/pin-archive-key.sh"))
        .arg(&file)
        .arg(&fpr)
        .env("PIN_DATE", date)
        .env("X0NE_ENGINE_TLOG", check)
        .env_remove("ALLOW_REHEARSAL_KEY")
        .output()
        .unwrap();
    std::fs::remove_file(&file).unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code().unwrap_or(-1), text)
}

/// The files copied as they are in this tree.
fn bare_tree() -> tempfile::TempDir {
    let t = tempfile::tempdir().unwrap();
    for rel in EDITED.iter().chain([&RING]) {
        let from = workspace().join(rel);
        if !from.exists() {
            continue;
        }
        let to = t.path().join(rel);
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        std::fs::copy(from, &to).unwrap();
    }
    pinned_tree::owner_only_dirs(t.path());
    t
}

fn snapshot(t: &Path) -> Vec<(String, Option<Vec<u8>>)> {
    EDITED
        .iter()
        .chain([&RING])
        .map(|r| (r.to_string(), std::fs::read(t.join(r)).ok()))
        .collect()
}

fn vkey(name: &str, kind: KeyKind, seed: u8) -> String {
    let pk = SigningKey::from_bytes(&[seed; 32])
        .verifying_key()
        .to_bytes();
    NoteKey::new(name, kind, pk).unwrap().vkey()
}

fn log_vkey() -> String {
    vkey(ORIGIN, KeyKind::Ed25519, 1)
}

fn witnesses() -> Vec<String> {
    vec![
        vkey("witness.one.example", KeyKind::CosignatureV1, 2),
        vkey("witness.two.example", KeyKind::CosignatureV1, 3),
    ]
}

/// A pin file: origin, log, witnesses, quorum, max-age, tiles.
fn pin_file(
    origin: &str,
    log: &str,
    ws: &[String],
    quorum: &str,
    age: &str,
    tiles: &str,
) -> String {
    let mut s = format!("# the log of image references\norigin {origin}\nlog {log}\n");
    for w in ws {
        s.push_str(&format!("witness {w}\n"));
    }
    s.push_str(&format!("quorum {quorum}\nmax-age {age}\ntiles {tiles}\n"));
    s
}

fn good_pin() -> String {
    pin_file(ORIGIN, &log_vkey(), &witnesses(), "1", "604800", TILES)
}

/// `allow`: the value of ALLOW_REHEARSAL_LOG, unset when None.
fn pin_with(t: &Path, file: &str, allow: Option<&str>) -> (i32, String) {
    run_pin(t, file, |cmd| {
        if let Some(v) = allow {
            cmd.env("ALLOW_REHEARSAL_LOG", v);
        }
    })
}

/// The script on `file` (written to `<t>/log.pin`, a file git does not
/// track) for PIN_DATE 2026-10-25, checked by this build's x0ne-engine-tlog,
/// which says it was built from the HEAD of `t` when `t` is a git tree
/// (`pinned_tree::check_built_from`); `env` changes the command's
/// environment last.
fn run_pin(t: &Path, file: &str, env: impl FnOnce(&mut Command)) -> (i32, String) {
    run_pin_on(t, file, "2026-10-25", env)
}

/// `run_pin` for PIN_DATE `date`.
fn run_pin_on(t: &Path, file: &str, date: &str, env: impl FnOnce(&mut Command)) -> (i32, String) {
    let p = t.join("log.pin");
    std::fs::write(&p, file).unwrap();
    let tools = tempfile::tempdir().unwrap();
    let check = if t.join(".git").exists() {
        let head = pinned_tree::git(t, &["rev-parse", "HEAD"]);
        pinned_tree::check_built_from(tools.path(), TLOG, &head)
    } else {
        PathBuf::from(TLOG)
    };
    let mut cmd = Command::new("bash");
    cmd.arg(t.join("scripts/pin-transparency-log.sh"))
        .arg(&p)
        .env("PIN_DATE", date)
        .env("X0NE_ENGINE_TLOG", check)
        .env_remove("ALLOW_REHEARSAL_LOG");
    env(&mut cmd);
    let out = cmd.output().expect("bash");
    std::fs::remove_file(&p).unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code().unwrap_or(-1), text)
}

fn pin(t: &Path, file: &str) -> (i32, String) {
    pin_with(t, file, None)
}

fn flat(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// The first paragraph of `text` that names `what`, flattened.
fn first_paragraph_naming(text: &str, what: &str) -> String {
    text.split("\n\n")
        .map(flat)
        .find(|p| p.contains(what))
        .unwrap_or_default()
}

/// CHANGELOG.md split before its first released version: (Unreleased, the rest).
fn changelog_parts(text: &str) -> (String, String) {
    let at = text
        .find("\n## 0.")
        .expect("CHANGELOG.md: a released version");
    (text[..at].to_string(), text[at..].to_string())
}

/// The fingerprint the script prints for a key: SHA-256 of the vkey line,
/// first 20 bytes, in 10 groups of 4 hex digits, as written on paper.
fn fingerprint(vkey: &str) -> String {
    let d = Sha256::digest(vkey.as_bytes());
    d[..20]
        .chunks(2)
        .map(|c| format!("{:02X}{:02X}", c[0], c[1]))
        .collect::<Vec<_>>()
        .join(" ")
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

#[test]
fn the_script_pins_the_log_and_rewrites_every_no_log_text() {
    let t = tree();
    if !pins_none("x0ne-infer/src/transparency.rs") {
        let before = snapshot(t.path());
        let (code, out) = pin(t.path(), &good_pin());
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("already pins a log"), "{out}");
        assert_eq!(snapshot(t.path()), before);
        return;
    }
    let (_, released_before) = changelog_parts(&read_ws("CHANGELOG.md"));
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &good_pin());
    assert_eq!(code, 0, "{out}");
    // The files it names are the files it changed, no other: the list is
    // read against `git diff --stat` at the ceremony.
    let named: Vec<&str> = out
        .lines()
        .filter_map(|l| l.strip_prefix("pinned: "))
        .collect();
    let changed: Vec<String> = snapshot(t.path())
        .into_iter()
        .zip(before)
        .filter(|(after, before)| after != before)
        .map(|(after, _)| after.0)
        .collect();
    let mut changed: Vec<&str> = changed.iter().map(String::as_str).collect();
    changed.sort_unstable();
    assert_eq!(named, changed, "{out}");
    let read = |r: &str| std::fs::read_to_string(t.path().join(r)).unwrap();
    let (log, ws) = (log_vkey(), witnesses());
    let src = read("x0ne-infer/src/transparency.rs");
    assert!(
        src.contains(&format!(
            "pub const RELEASE: Option<Pin> = Some(Pin {{\n    origin: \"{ORIGIN}\",\n    \
             log_key:\n        \"{log}\",\n    witnesses: &[\n        \"{}\",\n        \"{}\",\n    ],\n    \
             quorum: 1,\n    max_age_s: 604800,\n    tiles: \"{TILES}\",\n}});",
            ws[0], ws[1]
        )),
        "{src}"
    );
    if let Err(e) = pinned_tree::rustfmt_clean(&t.path().join("x0ne-infer/src/transparency.rs")) {
        panic!("{e}");
    }
    assert!(!src.contains("fn no_release_log_refuses_everything_and_pins_are_checked"));
    assert!(src.contains("fn the_release_pin_is_the_ceremony_log"));
    assert!(
        src.contains("pins no transparency log: no public log"),
        "NO_LOG stays"
    );
    // The values written are a pin the relay takes.
    let p = Pin {
        origin: ORIGIN,
        log_key: leak(log.clone()),
        witnesses: Box::leak(vec![leak(ws[0].clone()), leak(ws[1].clone())].into_boxed_slice()),
        quorum: 1,
        max_age_s: 604_800,
        tiles: TILES,
    };
    let policy = pinned(&p).unwrap();
    assert_eq!(
        (policy.origin.as_str(), policy.witnesses.len()),
        (ORIGIN, 2)
    );
    for rel in [
        "README.md",
        "docs/cloud.md",
        "docs/attested-channel.md",
        "docs/pinning.md",
        "x0ne-infer/THREAT_MODEL.md",
    ] {
        let text = flat(&read(rel));
        for gone in [
            "this source tree pins no log",
            "this tree pins no log",
            "pins no transparency log",
            "no transparency log (exit 100)",
            "x0ne runs no public log",
            "x0ne runs no log",
        ] {
            assert!(!text.contains(gone), "{rel}: {gone}");
        }
        assert!(text.contains(ORIGIN), "{rel}");
    }
    for rel in ["README.md", "docs/cloud.md", "docs/attested-channel.md"] {
        let status = first_paragraph_naming(&read(rel), "pins the x0ne archive key");
        // "h100" stays: the refusal's exit code goes.
        for refusal in ["exit 100", "with 100"] {
            assert!(!status.contains(refusal), "{rel}: {status}");
        }
        assert!(status.contains(ORIGIN), "{rel}: {status}");
    }
    let cloud = read("docs/cloud.md");
    for k in [&log, &ws[0], &ws[1]] {
        assert!(cloud.contains(k.as_str()), "docs/cloud.md names {k}");
    }
    let (unreleased, released) = changelog_parts(&read("CHANGELOG.md"));
    assert_eq!(released, released_before, "a released entry was rewritten");
    let unreleased = flat(&unreleased);
    assert!(unreleased.contains(ORIGIN), "{unreleased}");
    assert!(
        unreleased.contains("pin-transparency-log.sh"),
        "{unreleased}"
    );
    assert!(
        !unreleased.contains("this tree pins no log"),
        "{unreleased}"
    );
    // What the key holder compares with the paper of the key generation.
    assert!(
        out.contains(&format!("log key fingerprint {}", fingerprint(&log))),
        "{out}"
    );
    // Twice is refused: the tree pins a log now.
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &good_pin());
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("already pins a log"), "{out}");
    assert_eq!(snapshot(t.path()), before);
}

#[test]
fn the_script_refuses_and_writes_nothing() {
    let (log, ws) = (log_vkey(), witnesses());
    let other_named = vkey("other.example/log", KeyKind::Ed25519, 1);
    let cosig_log = vkey(ORIGIN, KeyKind::CosignatureV1, 1);
    let ed_witness = vkey("witness.three.example", KeyKind::Ed25519, 4);
    let same_key = vkey("witness.alias.example", KeyKind::CosignatureV1, 2);
    let bad_id = {
        let (name, rest) = log.split_once('+').unwrap();
        let (id, key) = rest.split_once('+').unwrap();
        let flipped = if id.starts_with('0') { "1" } else { "0" };
        format!("{name}+{flipped}{}+{key}", &id[1..])
    };
    let test_origin = "test.invalid/x0ne-engine/tlog";
    let test_log = vkey(test_origin, KeyKind::Ed25519, 1);
    let rehearsal_origin = "rehearsal.x0ne.example/engine";
    let rehearsal_log = vkey(rehearsal_origin, KeyKind::Ed25519, 1);
    let one = |w: &str| vec![w.to_string()];
    let cases: Vec<(String, &str)> = vec![
        (
            pin_file(ORIGIN, &other_named, &ws, "1", "604800", TILES),
            "named",
        ),
        (
            pin_file(ORIGIN, &cosig_log, &ws, "1", "604800", TILES),
            "Ed25519",
        ),
        (
            pin_file(ORIGIN, &log, &one(&ed_witness), "1", "604800", TILES),
            "cosignature/v1",
        ),
        (
            pin_file(
                ORIGIN,
                &log,
                &[ws[0].clone(), ws[0].clone()],
                "1",
                "604800",
                TILES,
            ),
            "twice",
        ),
        (
            pin_file(
                ORIGIN,
                &log,
                &[ws[0].clone(), same_key],
                "1",
                "604800",
                TILES,
            ),
            "same key",
        ),
        (
            pin_file(ORIGIN, &log, &[], "1", "604800", TILES),
            "no witness",
        ),
        // A witness named as the log, with a key of its own: the tool tells
        // the log's signature from a cosignature by the name, and would
        // never see the quorum of such a policy met.
        (
            pin_file(
                ORIGIN,
                &log,
                &one(&vkey(ORIGIN, KeyKind::CosignatureV1, 2)),
                "1",
                "604800",
                TILES,
            ),
            "carries the log's name",
        ),
        (pin_file(ORIGIN, &log, &ws, "0", "604800", TILES), "quorum"),
        (pin_file(ORIGIN, &log, &ws, "3", "604800", TILES), "quorum"),
        (pin_file(ORIGIN, &log, &ws, "1", "0", TILES), "max-age"),
        (
            pin_file(ORIGIN, &log, &ws, "1", "31536001", TILES),
            "max-age",
        ),
        (
            pin_file(ORIGIN, &log, &ws, "1", "604800", "http://log.x0ne.example/"),
            "https",
        ),
        (
            pin_file(
                ORIGIN,
                &log,
                &ws,
                "1",
                "604800",
                "https://u:p@log.x0ne.example/",
            ),
            "https",
        ),
        (
            pin_file(ORIGIN, &bad_id, &ws, "1", "604800", TILES),
            "key ID",
        ),
        (
            pin_file(test_origin, &test_log, &ws, "1", "604800", TILES),
            "TEST",
        ),
        (
            pin_file(rehearsal_origin, &rehearsal_log, &ws, "1", "604800", TILES),
            "REHEARSAL",
        ),
        (format!("{}tiles {TILES}\n", good_pin()), "twice"),
        (format!("{}colour blue\n", good_pin()), "unknown line"),
        (
            good_pin().replace(&format!("tiles {TILES}\n"), ""),
            "no tiles",
        ),
    ];
    for (file, why) in &cases {
        let t = tree();
        let before = snapshot(t.path());
        let (code, out) = pin(t.path(), file);
        assert_eq!(code, 1, "{why}: {out}");
        assert!(
            out.contains(why) && out.contains("nothing written"),
            "{why}: {out}"
        );
        assert_eq!(snapshot(t.path()), before, "{why}");
    }
    if !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    // The order of the ceremony: the archive key first.
    if pins_none("x0ne-infer/src/archive_key.rs") {
        let t = bare_tree();
        pinned_tree::commit_all(t.path(), "no archive key");
        let before = snapshot(t.path());
        let (code, out) = pin(t.path(), &good_pin());
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("pin the archive key first"), "{out}");
        assert_eq!(snapshot(t.path()), before);
    }
    // A text it must rewrite is gone: nothing is written.
    let t = tree();
    let tm = t.path().join("docs/pinning.md");
    let text = std::fs::read_to_string(&tm).unwrap();
    std::fs::write(&tm, text.replace("This tree pins no log:", "x")).unwrap();
    pinned_tree::commit_all(t.path(), "a text gone");
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &good_pin());
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("docs/pinning.md: the text to replace is there 0 times"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
}

/// A rehearsal pins its throwaway log only with ALLOW_REHEARSAL_LOG=1, and
/// says so; any other value is refused.
#[test]
fn a_rehearsal_log_needs_allow_rehearsal_log() {
    let origin = "rehearsal.x0ne.example/engine";
    let file = pin_file(
        origin,
        &vkey(origin, KeyKind::Ed25519, 5),
        &[vkey("witness.REHEARSAL.example", KeyKind::CosignatureV1, 6)],
        "1",
        "604800",
        TILES,
    );
    for v in ["", "0", "yes"] {
        let t = tree();
        let before = snapshot(t.path());
        let (code, out) = pin_with(t.path(), &file, Some(v));
        assert_eq!(code, 1, "ALLOW_REHEARSAL_LOG={v:?}: {out}");
        assert!(out.contains("says REHEARSAL"), "{v:?}: {out}");
        assert_eq!(snapshot(t.path()), before, "{v:?}");
    }
    if !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let t = tree();
    let (code, out) = pin_with(t.path(), &file, Some("1"));
    assert_eq!(code, 0, "{out}");
    assert!(
        out.contains("ALLOW_REHEARSAL_LOG=1: REHEARSAL log pinned"),
        "{out}"
    );
    // A rehearsal is not sent on to `make ci`: its clone pins a REHEARSAL
    // archive key, which a build refuses.
    assert!(!out.contains("Next: make ci"), "{out}");
    assert!(
        out.contains("A rehearsal stops here")
            && out.contains("a build refuses a REHEARSAL log")
            && !out.contains("archive key"),
        "{out}"
    );
    // The test a rehearsal writes holds its pin to the shape alone: the
    // reader of a build refuses it.
    let written =
        |t: &Path| std::fs::read_to_string(t.join("x0ne-infer/src/transparency.rs")).unwrap();
    assert!(
        written(t.path()).contains("let release = pinned_shape(pin).expect("),
        "{out}"
    );
    // A log that is not a rehearsal's is sent on, and the test written
    // for it asserts the reader a build uses.
    let t = tree();
    let (code, out) = pin(
        t.path(),
        &pin_file(ORIGIN, &log_vkey(), &witnesses(), "1", "604800", TILES),
    );
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("Next: make ci"), "{out}");
    assert!(!out.contains("A rehearsal stops here"), "{out}");
    let src = written(t.path());
    assert!(
        src.contains("let release = pinned(pin).expect(")
            && !src.contains("let release = pinned_shape(pin)"),
        "the test of a release pin does not assert the build's reader"
    );
}

/// rustfmt keeps a field and its string on one line up to 100 columns, and
/// puts the string on the next line past that: `make ci` checks the pinned
/// tree with `cargo fmt --check`. Origins of 30 and 31 characters put the
/// `log_key` line at 100 and 101 columns.
#[test]
fn the_pin_is_written_as_rustfmt_writes_it() {
    if !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    for origin in [
        "log.x0ne.example/engine/tlog-a",
        "log.x0ne.example/engine/tlog-ab",
    ] {
        let t = tree();
        let log = vkey(origin, KeyKind::Ed25519, 1);
        let file = pin_file(origin, &log, &witnesses(), "2", "604800", TILES);
        let (code, out) = pin(t.path(), &file);
        assert_eq!(code, 0, "{out}");
        let src = std::fs::read_to_string(t.path().join("x0ne-infer/src/transparency.rs")).unwrap();
        let one_line = format!("    log_key: \"{log}\",\n");
        assert_eq!(src.contains(&one_line), one_line.len() <= 101, "{origin}");
        if let Err(e) = pinned_tree::rustfmt_clean(&t.path().join("x0ne-infer/src/transparency.rs"))
        {
            panic!("{origin}: {e}");
        }
    }
}

/// `n` witnesses, each its own name and key.
fn many_witnesses(n: usize) -> Vec<String> {
    (0..n)
        .map(|i| {
            vkey(
                &format!("witness-{i:02}.example"),
                KeyKind::CosignatureV1,
                10 + i as u8,
            )
        })
        .collect()
}

/// A checkpoint carries at most `tlog::MAX_SIGNATURES` signature lines,
/// the log's own among them: a quorum of that many witnesses can never be
/// met. With as many witnesses as the limit, the script and `pinned` take
/// the limit less one and refuse the limit, nothing written.
#[test]
fn a_quorum_leaves_room_for_the_logs_own_signature() {
    let max = x0ne_infer::tlog::MAX_SIGNATURES;
    let (log, ws) = (log_vkey(), many_witnesses(max));
    let pin_of = |quorum: usize| Pin {
        origin: ORIGIN,
        log_key: leak(log.clone()),
        witnesses: Box::leak(
            ws.iter()
                .map(|w| leak(w.clone()))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        ),
        quorum,
        max_age_s: 604_800,
        tiles: TILES,
    };
    assert!(pinned(&pin_of(max - 1)).is_ok());
    let err = pinned(&pin_of(max)).unwrap_err();
    assert!(err.contains("quorum"), "{err}");

    let t = tree();
    let before = snapshot(t.path());
    let (code, out) = pin(
        t.path(),
        &pin_file(ORIGIN, &log, &ws, &max.to_string(), "604800", TILES),
    );
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("quorum") && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
    assert!(
        read_ws("scripts/pin-transparency-log.sh")
            .contains(&format!("my $MAX_SIGNATURES = {max};")),
        "the script's limit is not the note parser's"
    );
    if !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let quorum = (max - 1).to_string();
    let (code, out) = pin(
        t.path(),
        &pin_file(ORIGIN, &log, &ws, &quorum, "604800", TILES),
    );
    assert_eq!(code, 0, "{out}");
    let src = std::fs::read_to_string(t.path().join("x0ne-infer/src/transparency.rs")).unwrap();
    assert!(src.contains(&format!("    quorum: {quorum},\n")), "{src}");
}

/// A cosignature/v1 verifier key line for 32 bytes that are not made here
/// from a secret: the key ID is the one these bytes give.
fn witness_vkey_of(name: &str, key: [u8; 32]) -> String {
    use base64::Engine as _;
    let mut raw = vec![0x04];
    raw.extend_from_slice(&key);
    let mut h = Sha256::new();
    h.update(name.as_bytes());
    h.update(b"\n");
    h.update(&raw);
    let id: String = h.finalize()[..4]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let b64 = base64::engine::general_purpose::STANDARD.encode(&raw);
    format!("{name}+{id}+{b64}")
}

/// SECURITY: a key the Engine's reader refuses is never pinned. A witness
/// key well encoded, of the right type and with its own key ID, whose 32
/// bytes are not a point of the curve, passes every check the script makes
/// of the text: the Engine's check of the whole pin file, run before
/// anything is written, refuses it, and the tree stays as it was.
#[test]
fn a_witness_key_that_is_no_point_of_the_curve_is_refused() {
    let mut key = [0u8; 32];
    key[0] = 2;
    let name = "witness.three.example";
    let bad = witness_vkey_of(name, key);
    assert!(NoteKey::parse(&bad).is_err(), "the reader takes {bad}");
    // The same line for a key that is a point is one the script pins.
    let point = SigningKey::from_bytes(&[5; 32]).verifying_key().to_bytes();
    assert_eq!(
        witness_vkey_of(name, point),
        vkey(name, KeyKind::CosignatureV1, 5)
    );
    let mut ws = witnesses();
    ws.push(bad);
    let t = tree();
    let before = snapshot(t.path());
    let (code, out) = pin(
        t.path(),
        &pin_file(ORIGIN, &log_vkey(), &ws, "2", "604800", TILES),
    );
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains(&format!("pinned witness: key {name}: "))
            && out.contains("refused by the Engine's check")
            && out.contains("check-log-pin")
            && out.contains("nothing written"),
        "{out}"
    );
    assert!(!out.contains("already pins a log"), "{out}");
    assert_eq!(snapshot(t.path()), before);
}

/// A stand-in for x0ne-engine-tlog in `dir`: a shell script running `body`
/// with the script's arguments (`check-log-pin <log.pin>`).
fn fake_tlog(dir: &Path, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;
    let path = dir.join("x0ne-engine-tlog");
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// SECURITY: the check that clears the pin file is this tree's own. The
/// script takes the verdict only of a check that names the bytes of the pin
/// file and the commit it was built from, the HEAD of a tree whose tracked
/// files are those of HEAD: a program that exits 0, a verdict for other
/// bytes, a build that names no commit or another one, and a tree with a
/// changed file are each refused, and nothing is written.
#[test]
fn the_log_pin_is_cleared_by_this_trees_own_check() {
    let t = tree();
    let head = pinned_tree::git(t.path(), &["rev-parse", "HEAD"]);
    let tools = tempfile::tempdir().unwrap();
    let dir = |name: &str| {
        let d = tools.path().join(name);
        std::fs::create_dir(&d).unwrap();
        d
    };
    let other = "ab".repeat(20);
    let digest_of_nothing = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    let stand_ins = [
        (fake_tlog(&dir("true"), "exit 0"), "not the verdict"),
        (
            fake_tlog(
                &dir("echo"),
                &format!(
                    "echo \"check-log-pin: SHA-256 {digest_of_nothing}: origin {ORIGIN}, the \
                     log key and 2 witness keys valid, quorum 1, max-age 604800 s; built from \
                     git {head}\""
                ),
            ),
            "not the verdict",
        ),
        (
            pinned_tree::check_saying(&dir("none"), TLOG, "built without a commit"),
            "names no commit",
        ),
        (
            pinned_tree::check_built_from(&dir("other"), TLOG, &other),
            "was built from git abababab",
        ),
    ];
    for (check, why) in &stand_ins {
        let before = snapshot(t.path());
        let (code, out) = run_pin(t.path(), &good_pin(), |cmd| {
            cmd.env("X0NE_ENGINE_TLOG", check);
        });
        assert_eq!(code, 1, "{why}: {out}");
        assert!(
            out.contains(why) && out.contains("nothing written"),
            "{why}: {out}"
        );
        assert!(!out.contains("already pins a log"), "{why}: {out}");
        assert_eq!(snapshot(t.path()), before, "{why}");
    }
    // No build at all: the script names the one to make.
    let before = snapshot(t.path());
    let (code, out) = run_pin(t.path(), &good_pin(), |cmd| {
        cmd.env_remove("X0NE_ENGINE_TLOG");
    });
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("no x0ne-engine-tlog built from this tree"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
    // A tracked file changed since HEAD.
    let readme = t.path().join("README.md");
    let text = std::fs::read_to_string(&readme).unwrap();
    std::fs::write(&readme, format!("{text}\nA line HEAD does not have.\n")).unwrap();
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &good_pin());
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains(&format!("differ from HEAD {head}")) && out.contains("README.md"),
        "{out}"
    );
    // A tree that already pins a log is told so too, after the difference.
    assert_eq!(
        out.contains("already pins a log"),
        !pins_none("x0ne-infer/src/transparency.rs"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
}

/// SECURITY: each file is written through a new temporary beside it,
/// `<file>.pin-tmp`, which git does not track. A symbolic link planted
/// under that name would take the new text out of the tree, and the
/// rename would put the link in the file's place: a temporary that exists
/// is refused and named, and nothing is written, there or in the tree.
#[test]
fn a_planted_temporary_is_refused() {
    if !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let elsewhere = tempfile::tempdir().unwrap();
    let target = elsewhere.path().join("x");
    let t = tree();
    let planted = t.path().join("docs/cloud.md.pin-tmp");
    std::os::unix::fs::symlink(&target, &planted).unwrap();
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &good_pin());
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("docs/cloud.md.pin-tmp exists") && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
    assert!(!target.exists(), "the new text went through the link");
    assert!(std::fs::symlink_metadata(&planted).unwrap().is_symlink());
    assert!(!std::fs::symlink_metadata(t.path().join("docs/cloud.md"))
        .unwrap()
        .is_symlink());
}

/// A location with a port no client can ask is refused before anything is
/// written: a pin of it would be a log that can never be read.
#[test]
fn a_location_with_a_port_out_of_range_is_refused() {
    for tiles in [
        "https://log.x0ne.example:99999/engine/",
        "https://log.x0ne.example:0/engine/",
        "https://log.x0ne.example:65536/engine/",
    ] {
        let t = tree();
        let before = snapshot(t.path());
        let (code, out) = pin(
            t.path(),
            &pin_file(ORIGIN, &log_vkey(), &witnesses(), "1", "604800", tiles),
        );
        assert_eq!(code, 1, "{tiles}: {out}");
        assert!(
            out.contains("port") && out.contains("nothing written"),
            "{tiles}: {out}"
        );
        assert!(!out.contains("already pins a log"), "{tiles}: {out}");
        assert_eq!(snapshot(t.path()), before, "{tiles}");
    }
}

/// The script's own reading of the location is a first filter: a host it
/// lets through and the client's parser refuses is refused by the Engine's
/// check, before anything is written.
#[test]
fn a_host_the_client_refuses_is_refused_by_the_engine_check() {
    for host in ["256.0.0.1", "999999999999", "log.09"] {
        let tiles = format!("https://{host}/engine/");
        let t = tree();
        let before = snapshot(t.path());
        let (code, out) = pin(
            t.path(),
            &pin_file(ORIGIN, &log_vkey(), &witnesses(), "1", "604800", &tiles),
        );
        assert_eq!(code, 1, "{tiles}: {out}");
        assert!(
            out.contains("pinned log: ") && out.contains(host) && out.contains("nothing written"),
            "{tiles}: {out}"
        );
        assert_eq!(snapshot(t.path()), before, "{tiles}");
    }
}

/// What every public text says of the pins of the tree `t`, a copy of the
/// files the scripts edit: each sentence that follows a pin is there in its
/// state alone (`pinned_tree::pin_sentences`), no text says of a pinned key
/// or log that none is pinned, nor in the old words that no release relay
/// has run (`pinned_tree::sweep_public_texts`; the texts the scripts leave alone
/// are read in this tree, where they are the same), doc_claims' rule on the
/// archive key holds, and the feature list is what `ci/features.py` writes.
/// Returns (the archive key is pinned, the log is pinned).
fn texts_say_the_pins(t: &Path) -> (bool, bool) {
    let read = |r: &str| std::fs::read_to_string(t.join(r)).unwrap();
    let (key, log) = pinned_tree::pins(&read).unwrap();
    if let Err(e) = pinned_tree::pin_sentences(&read) {
        panic!("{e}");
    }
    let read_any = |r: &str| {
        if t.join(r).exists() {
            read(r)
        } else {
            read_ws(r)
        }
    };
    if let Err(e) = pinned_tree::sweep_public_texts(&workspace(), key, log, &read_any) {
        panic!("{e}");
    }
    if let Err(e) = pinned_tree::archive_key_status(&read) {
        panic!("{e}");
    }
    if let Err(e) = pinned_tree::features_check(t) {
        panic!("{e}");
    }
    (key, log)
}

/// The states a tree goes through at the ceremony: nothing pinned, the
/// archive key alone, the key and the log (the log alone is refused, the
/// key comes first). In each, no public text says of what is pinned that
/// it is not, a sentence that names both pins is right after the first and
/// after the second, and the texts written name the pin and its date,
/// never a run nobody made.
#[test]
fn no_public_text_says_nothing_is_pinned_once_it_is() {
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        // The tree of the ceremony: doc_claims holds its texts to its pins.
        return;
    }
    // Every text that holds such a sentence is one the scripts are given.
    for rel in pinned_tree::PIN_TEXTS {
        assert!(
            EDITED.contains(rel),
            "{rel} is not copied to the trees pinned here"
        );
    }
    let t = bare_tree();
    assert_eq!(texts_say_the_pins(t.path()), (false, false));
    // The log before the key: refused, and nothing is written.
    pinned_tree::commit_all(t.path(), "no archive key");
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &good_pin());
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("pin the archive key first"), "{out}");
    assert_eq!(snapshot(t.path()), before);

    // The archive key alone.
    let (code, out) = pin_key(t.path());
    assert_eq!(code, 0, "{out}");
    assert_eq!(texts_say_the_pins(t.path()), (true, false));
    let read = |r: &str| std::fs::read_to_string(t.path().join(r)).unwrap();
    for rel in ["FEATURES.toml", "FEATURES.md", "docs/cloud.md"] {
        assert!(read(rel).contains("pinned since 2026-10-24"), "{rel}");
    }
    // A text that named both pins still says the log is not pinned.
    for (rel, both, key_only) in [
        (
            "README.md",
            "it pins no release key and no log",
            "it pins the release key but no log",
        ),
        (
            "docs/README.md",
            "no archive key is pinned, no image published",
            "no transparency log is pinned, no image published",
        ),
        (
            "FEATURES.md",
            "no release key is pinned and no external audit",
            "no transparency log is pinned and no external audit",
        ),
    ] {
        let text = flat(&read(rel));
        assert!(!text.contains(both) && text.contains(key_only), "{rel}");
    }

    // Then the log, on the commit that pins the key.
    pinned_tree::commit_all(t.path(), "the archive key");
    let (code, out) = pin(t.path(), &good_pin());
    assert_eq!(code, 0, "{out}");
    assert_eq!(texts_say_the_pins(t.path()), (true, true));
    for rel in ["FEATURES.toml", "FEATURES.md"] {
        let text = read(rel);
        assert!(text.contains("pinned since 2026-10-24"), "{rel}: the key");
        assert!(text.contains("pinned since 2026-10-25"), "{rel}: the log");
    }
    // No text written says a pinned log was read or a relay that pins the
    // release archive key ran: what was not measured is still said so.
    assert!(flat(&read("docs/pinning.md")).contains("no public log has been read"));
    assert!(flat(&read("x0ne-infer/THREAT_MODEL.md")).contains("no public log has been read"));
    for rel in ["README.md", "docs/benchmarks.md"] {
        assert!(
            flat(&read(rel)).contains(pinned_tree::NO_RELEASE_PIN_RAN),
            "{rel}"
        );
    }
    // The files each run names are files it says it writes; the released
    // entries of CHANGELOG.md are as they were.
    let (_, released) = changelog_parts(&read("CHANGELOG.md"));
    let (_, released_before) = changelog_parts(&read_ws("CHANGELOG.md"));
    assert_eq!(released, released_before, "a released entry was rewritten");
}

/// A file's text as the relay rules read it, flattened: CHANGELOG.md by its
/// Unreleased part, its released entries being history, the rest whole.
fn prose(rel: &str, bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    if rel == "CHANGELOG.md" {
        pinned_tree::flat(&changelog_parts(&text).0)
    } else {
        pinned_tree::flat(&text)
    }
}

/// What a pin writes of a relay that has not run is what has not: a relay
/// built `--release` ran on 2026-10-17, on the operator's machine, in a
/// container, while the H100 ran the TD (bench/results/README.md). Each
/// sentence the key pin or the log pin writes that says a relay has not run
/// says it in the words of `NO_RELEASE_PIN_RAN`, a relay that pins the
/// release archive key; no file either writes says the old words, nor what
/// every build made before a pin does (`BUILT_BEFORE_SAID`): the relays of
/// 2026-10-14 and 2026-10-17 took their reference unsigned. These rules
/// are a second net: the gate of what a pin writes is the claim register,
/// held to every unit a pin writes or takes out
/// (`the_register_lists_every_unit_in_the_three_states`).
#[test]
fn what_a_pin_writes_of_a_relay_that_has_not_run_is_what_has_not() {
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let t = bare_tree();
    let before = snapshot(t.path());
    let (code, out) = pin_key(t.path());
    assert_eq!(code, 0, "{out}");
    let with_key = snapshot(t.path());
    pinned_tree::commit_all(t.path(), "the archive key");
    let (code, out) = pin(t.path(), &good_pin());
    assert_eq!(code, 0, "{out}");
    let with_log = snapshot(t.path());
    let mut wrong = Vec::new();
    for (which, then, now) in [("key", &before, &with_key), ("log", &with_key, &with_log)] {
        for ((rel, old), (_, new)) in then.iter().zip(now.iter()) {
            let Some(new) = new.as_ref().filter(|new| old.as_ref() != Some(*new)) else {
                continue;
            };
            let (old, new) = (
                prose(rel, old.as_deref().unwrap_or_default()),
                prose(rel, new),
            );
            for w in pinned_tree::relay_sentences_written(rel, &old, &new)
                .into_iter()
                .chain(pinned_tree::stale_words(
                    rel,
                    &new,
                    pinned_tree::OLD_RELAY_SAID,
                    pinned_tree::RELAY_STAYS_TRUE,
                    pinned_tree::RELAY_RAN,
                ))
                .chain(pinned_tree::stale_words(
                    rel,
                    &new,
                    pinned_tree::BUILT_BEFORE_SAID,
                    &[],
                    pinned_tree::BUILT_BEFORE,
                ))
            {
                wrong.push(format!("the {which} pin: {w}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    let read = |r: &str| pinned_tree::flat(&std::fs::read_to_string(t.path().join(r)).unwrap());
    for rel in [
        "README.md",
        "docs/benchmarks.md",
        "FEATURES.toml",
        "FEATURES.md",
    ] {
        assert!(read(rel).contains(pinned_tree::NO_RELEASE_PIN_RAN), "{rel}");
    }
}

/// The relay rules read sentences, not phrases: a sentence that says in
/// other words that a relay has not run is caught, one that says something
/// else of release relays, or says it in the words of `NO_RELEASE_PIN_RAN`,
/// is not, nor one whose relay, run and denial belong to different
/// statements; a sentence a rewrite leaves as it was is not held to them.
#[test]
fn the_relay_rules_read_what_a_sentence_says() {
    let says = |s: &str| pinned_tree::says_a_relay_has_not_run(&pinned_tree::flat(s));
    for s in [
        "No release relay has run on hardware",
        "A relay built `--release` has not run on real hardware",
        "No relay built for release ran on an H100",
        "The release relay has yet to run",
        "The relay that pins the release key hasn't run anywhere",
        "Neither relay was ever run, with no key",
        "No relay that pins the release archive key has run on real hardware",
        "No release relay runs on hardware yet",
        "The release relay is not yet running",
    ] {
        assert!(says(s), "{s}");
    }
    for s in [
        "No release relay accepts a TEST-signed reference",
        "A relay built `--release` ran on 2026-10-17",
        "A release relay that pins no log refuses every reference, with 99",
        "No image is published for a relay to run",
        "The run of 2026-10-17 used no relay with a key",
        // A clause about another thing, its denial after the run.
        "Through a relay built with debug assertions (docs/hardware-runs.md); the SDK ran in node, \
         not in a browser tab",
        // "runs" as a noun, and a path.
        "The recorded runs pinned a TEST key through a relay built for tests; no image is published",
        // Too far apart to be one statement.
        "A relay verified each receipt of the five runs of 2026-11-04, the operator's machine \
         holding the TEST keys and the TD streaming every answer; no image is published, and \
         nothing ran on a release key",
    ] {
        assert!(!says(s), "{s}");
    }
    let old = pinned_tree::flat("Kept. A release relay waits for the signing ceremony.");
    for (new, caught) in [
        ("Kept. No release relay has run on hardware.", true),
        (
            "Kept. A relay with the release key has not run, on real\n> hardware or anywhere.",
            true,
        ),
        (
            "Kept. No relay that pins the release archive key has run on real hardware.",
            false,
        ),
        (
            "Kept. No release relay accepts a TEST-signed reference.",
            false,
        ),
    ] {
        let wrong = pinned_tree::relay_sentences_written("x.md", &old, &pinned_tree::flat(new));
        assert_eq!(!wrong.is_empty(), caught, "{new}: {wrong:?}");
    }
    // Already said before the rewrite: the rewrite did not write it.
    let said = pinned_tree::flat("No relay with the release key has run. Kept.");
    let kept = pinned_tree::flat("No relay with the release key has run. Rewritten.");
    assert!(pinned_tree::relay_sentences_written("x.md", &said, &kept).is_empty());
}

/// Five other ways to say that a release relay has not run, each caught
/// when a pin writes it: "be" as an auxiliary, a colon inside the sentence,
/// the relay's possessive, the relay built `--release`, the plural. Those
/// in the old words are caught in any text too.
#[test]
fn a_relay_that_has_not_run_is_caught_in_other_grammar() {
    let old = pinned_tree::flat("Kept.");
    for (planted, old_words) in [
        ("A release relay has yet to be run on real hardware.", true),
        ("Release relays: none has run on real hardware.", false),
        ("The release relay's first run has not happened.", false),
        ("No relay built `--release` has run on real hardware.", true),
        ("Release relays have not run on hardware.", true),
    ] {
        let new = pinned_tree::flat(&format!("Kept. {planted}"));
        let wrong = pinned_tree::relay_sentences_written("x.md", &old, &new);
        assert_eq!(wrong.len(), 1, "{planted}: {wrong:?}");
        let stale = pinned_tree::stale_words(
            "x.md",
            &new,
            pinned_tree::OLD_RELAY_SAID,
            pinned_tree::RELAY_STAYS_TRUE,
            pinned_tree::RELAY_RAN,
        );
        assert_eq!(!stale.is_empty(), old_words, "{planted}: {stale:?}");
    }
}

/// A link reads as its text: its brackets and its target are not prose. A
/// bracket that opens no link stays.
#[test]
fn a_link_reads_as_its_text() {
    for (text, reads) in [
        ("the [archive key](docs/cloud.md) is", "the archive key is"),
        (
            "no [archive\n> key](cloud.md#the-image-reference) is pinned",
            "no archive key is pinned",
        ),
        ("the [`RELEASE`][pin] pin", "the release pin"),
        ("[![badge](a.svg)](ci.yml) ok", "!badge ok"),
        ("a [note] (kept) and `a[0]`", "a [note] (kept) and a[0]"),
        ("[[feature]]\nid = 1", "[[feature]] id = 1"),
    ] {
        assert_eq!(pinned_tree::flat(text), reads, "{text}");
    }
}

/// What a release relay built before the log pin does, as the log pin
/// writes it: `bin/proxy.rs` checks the archive key before the log, so one
/// built before the key was pinned refuses with 99 and one built after with
/// 100. The texts the log pin writes it in say both, 99 first, and none
/// says such a relay refuses every reference with 100 alone.
#[test]
fn the_log_pin_says_99_before_100_of_a_relay_built_before_it() {
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let proxy = read_ws("x0ne-infer/src/bin/proxy.rs");
    let checks = &proxy[proxy
        .find("// No pin, no reference can pass")
        .expect("bin/proxy.rs: the check of the pins before the reference")..];
    let (key, log) = (checks.find(".key()"), checks.find("tlog.policy()"));
    assert!(
        matches!((key, log), (Some(k), Some(l)) if k < l),
        "bin/proxy.rs no longer checks the archive key before the log: re-read this test"
    );
    let t = tree();
    let (code, out) = pin(t.path(), &good_pin());
    assert_eq!(code, 0, "{out}");
    let mut wrong = Vec::new();
    for rel in [
        "docs/cloud.md",
        "x0ne-infer/THREAT_MODEL.md",
        "CHANGELOG.md",
    ] {
        let text = prose(rel, &std::fs::read(t.path().join(rel)).unwrap());
        if !text.contains(pinned_tree::BUILT_BEFORE_THE_LOG) {
            wrong.push(format!(
                "{rel}: does not say {:?}",
                pinned_tree::BUILT_BEFORE_THE_LOG
            ));
        }
        if text.contains("refuses every reference with 100") {
            wrong.push(format!(
                "{rel}: says a release relay refuses every reference with 100"
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The old words are caught wherever they stand, but inside a sentence
/// listed as staying true for that file; a listed sentence that is gone
/// fails, it does not pass in silence.
#[test]
fn an_old_word_passes_only_inside_a_sentence_listed_and_there() {
    const STAYS: &[pinned_tree::StaysTrue] = &[(
        &["x.md"],
        "no release relay has run since the one of 2026-10-17",
        "planted",
    )];
    let check = |rel: &str, text: &str| {
        pinned_tree::stale_words(
            rel,
            &pinned_tree::flat(text),
            pinned_tree::OLD_RELAY_SAID,
            STAYS,
            pinned_tree::RELAY_RAN,
        )
    };
    let listed = "Since then, no release relay has run since the one of\n> 2026-10-17.";
    assert!(check("x.md", listed).is_empty());
    let wrong = check("y.md", listed);
    assert_eq!(wrong.len(), 1, "{wrong:?}");
    assert!(wrong[0].starts_with("y.md: ") && wrong[0].contains("no release relay has run"));
    let wrong = check(
        "x.md",
        &format!("{listed} No *release* relay has never run."),
    );
    assert_eq!(wrong.len(), 1, "{wrong:?}");
    assert!(
        wrong[0].contains("release relay has never run"),
        "{wrong:?}"
    );
    let wrong = check("x.md", "Rewritten: no relay with the key has run.");
    assert_eq!(wrong.len(), 1, "{wrong:?}");
    assert!(wrong[0].contains("not there"), "{wrong:?}");
}

/// The sweep reads the texts as prose. In the tree the key pin makes, a
/// phrase of the unpinned tree put back fails the sweep itself, not only
/// the row of PIN_SENTENCES that names it: README.md's status as it stands
/// while no key is pinned ("no image is published and no" / "> release key
/// is pinned"), wrapped onto a quoted line; the same words marked as code or
/// emphasis, or made a link; "the archive key is not pinned".
#[test]
fn a_phrase_of_the_unpinned_tree_quoted_or_marked_fails_the_sweep() {
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let t = bare_tree();
    let (code, out) = pin_key(t.path());
    assert_eq!(code, 0, "{out}");
    let pinned = |r: &str| std::fs::read_to_string(t.path().join(r)).unwrap_or_else(|_| read_ws(r));
    if let Err(e) = pinned_tree::sweep_public_texts(&workspace(), true, false, &pinned) {
        panic!("the pinned tree: {e}");
    }
    let unpinned = "no image is published and no\n> release key is pinned.";
    let written = "no image is published and no\n> transparency log is pinned.";
    assert!(
        read_ws("README.md").contains(unpinned),
        "README.md: its status has changed"
    );
    let readme = pinned("README.md");
    assert!(
        readme.contains(written),
        "README.md: the key pin writes another status"
    );
    let pinning = pinned("docs/pinning.md");
    for (rel, planted, stale) in [
        (
            "README.md",
            readme.replacen(written, unpinned, 1),
            "no release key",
        ),
        (
            "docs/pinning.md",
            format!("{pinning}\nUntil then `archive_key::RELEASE` is `None`.\n"),
            "archive_key::release is none",
        ),
        (
            "docs/pinning.md",
            format!("{pinning}\n> This tree pins **no\n> archive key** yet.\n"),
            "pins no archive key",
        ),
        (
            "docs/pinning.md",
            format!("{pinning}\nThe archive key is not pinned yet.\n"),
            "archive key is not pinned",
        ),
        (
            "docs/pinning.md",
            format!("{pinning}\nThe [archive key](cloud.md#the-image-reference) is not\n> pinned yet.\n"),
            "archive key is not pinned",
        ),
        (
            "docs/pinning.md",
            format!("{pinning}\nNo [archive\nkey][key] is pinned.\n"),
            "no archive key is pinned",
        ),
    ] {
        let read = |r: &str| if r == rel { planted.clone() } else { pinned(r) };
        let e = pinned_tree::sweep_public_texts(&workspace(), true, false, &read)
            .expect_err(&format!("{rel}: {stale:?} planted, and the sweep passes"));
        assert!(
            e.lines()
                .any(|l| l.starts_with(&format!("{rel}: ")) && l.contains(stale)),
            "{rel}: {stale:?}: {e}"
        );
    }
}

/// A text a script must rewrite has changed since the script was written:
/// the script names it and writes nothing, whichever file holds it.
#[test]
fn a_text_that_changed_since_stops_the_pin_and_is_named() {
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    for (rel, sentence) in [
        ("README.md", "it pins no release key and no log"),
        (
            "FEATURES.toml",
            "This source tree pins no release archive key",
        ),
        (
            "FEATURES.md",
            "This source tree pins no release archive key",
        ),
        ("ci/features.py", "no release key is pinned"),
        ("docs/README.md", "no archive key is pinned"),
        ("docs/benchmarks.md", "key waits for the signing ceremony"),
        ("docs/verification.md", "until the signing ceremony"),
        ("docs/sdk-e2e.md", "(the signing ceremony)"),
    ] {
        let t = bare_tree();
        let file = t.path().join(rel);
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.contains(sentence), "{rel}: {sentence}");
        std::fs::write(&file, text.replace(sentence, "x")).unwrap();
        pinned_tree::commit_all(t.path(), "a text changed");
        let before = snapshot(t.path());
        let (code, out) = pin_key(t.path());
        assert_eq!(code, 1, "{rel}: {out}");
        assert!(
            out.contains(&format!("{rel}: the text to replace is there 0 times")),
            "{rel}: {out}"
        );
        assert!(out.contains("nothing written"), "{rel}: {out}");
        assert_eq!(snapshot(t.path()), before, "{rel}");
    }
    for (rel, sentence) in [
        ("README.md", "stops before it asks for the cloud token"),
        ("README.md", "it pins the release key but no log"),
        ("FEATURES.toml", "Only a TEST log exists today"),
        ("FEATURES.md", "A public log of every image reference"),
        ("ci/features.py", "no transparency log is pinned"),
        ("docs/README.md", "no transparency log is pinned"),
        ("docs/hardware-runs.md", "no public log or witness is"),
        ("docs/sdk-e2e.md", "log is pinned as its archive key is"),
        ("x0ne-infer/THREAT_MODEL.md", "and no public log exists"),
    ] {
        let t = tree();
        let file = t.path().join(rel);
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.contains(sentence), "{rel}: {sentence}");
        std::fs::write(&file, text.replace(sentence, "x")).unwrap();
        pinned_tree::commit_all(t.path(), "a text changed");
        let before = snapshot(t.path());
        let (code, out) = pin(t.path(), &good_pin());
        assert_eq!(code, 1, "{rel}: {out}");
        assert!(
            out.contains(&format!("{rel}: the text to replace is there 0 times")),
            "{rel}: {out}"
        );
        assert!(out.contains("nothing written"), "{rel}: {out}");
        assert_eq!(snapshot(t.path()), before, "{rel}");
    }
}

/// The files of the copy at `t` in each state of the ceremony: as copied
/// (nothing pinned), after the key pin, then after the log pin on the
/// commit that pins the key; each other file is the workspace's, the same
/// in every state.
fn three_states(t: &Path) -> [(pinned_tree::State, pinned_tree::Files); 3] {
    use pinned_tree::State;
    let none = pinned_tree::files_of(t);
    let (code, out) = pin_key(t);
    assert_eq!(code, 0, "{out}");
    let key = pinned_tree::files_of(t);
    pinned_tree::commit_all(t, "the archive key");
    let (code, out) = pin(t, &good_pin());
    assert_eq!(code, 0, "{out}");
    let key_log = pinned_tree::files_of(t);
    [
        (State::Unpinned, none),
        (State::Key, key),
        (State::KeyAndLog, key_log),
    ]
}

/// The states of `three_states` with other values than the fixture's, as a
/// real ceremony pins its own: another archive key, pinned on 2026-11-11,
/// then another log (its origin, log key and tiles, three witnesses, quorum
/// 2, a day's maximum age), pinned on 2026-11-12.
fn ceremony_states(t: &Path) -> [(pinned_tree::State, pinned_tree::Files); 3] {
    use pinned_tree::State;
    let none = pinned_tree::files_of(t);
    let (code, out) = pin_key_as(t, 9, "2026-11-11");
    assert_eq!(code, 0, "{out}");
    let key = pinned_tree::files_of(t);
    pinned_tree::commit_all(t, "the archive key");
    let origin = "transparency.example.org/x0ne/references";
    let ws = [
        vkey("cosigner.alpha.example", KeyKind::CosignatureV1, 5),
        vkey("cosigner.beta.example", KeyKind::CosignatureV1, 6),
        vkey("cosigner.gamma.example", KeyKind::CosignatureV1, 7),
    ];
    let file = pin_file(
        origin,
        &vkey(origin, KeyKind::Ed25519, 4),
        &ws,
        "2",
        "86400",
        "https://transparency.example.org/x0ne/",
    );
    let (code, out) = run_pin_on(t, &file, "2026-11-12", |_| {});
    assert_eq!(code, 0, "{out}");
    let key_log = pinned_tree::files_of(t);
    [
        (State::Unpinned, none),
        (State::Key, key),
        (State::KeyAndLog, key_log),
    ]
}

/// The text of `rel` in a state of `three_states`.
fn text_in(
    states: &[(pinned_tree::State, pinned_tree::Files)],
    state: pinned_tree::State,
    rel: &str,
) -> String {
    let (_, files) = states.iter().find(|(s, _)| *s == state).unwrap();
    match files.get(rel) {
        Some(bytes) => String::from_utf8(bytes.clone()).unwrap(),
        None => read_ws(rel),
    }
}

/// Each `(state, file, text, units)`: `text` appended to `file` as it is in
/// `state`, the register held to the result, and each of `units` (raw,
/// flattened here) named as a unit it does not list; the file as it is
/// passes first.
fn planted_units_fail(cases: &[(pinned_tree::State, &str, &str, &[&str])]) {
    let claims = pinned_tree::register_in(&read_ws).unwrap_or_else(|e| panic!("{e}"));
    let t = bare_tree();
    let states = three_states(t.path());
    let mut wrong = Vec::new();
    for (state, rel, planted, units) in cases {
        let text = text_in(&states, *state, rel);
        let ceremony = pinned_tree::Ceremony::of(&|r| text_in(&states, *state, r))
            .unwrap_or_else(|e| panic!("{e}"));
        let cases = pinned_tree::claim_cases(rel, &text).unwrap_or_else(|e| panic!("{e}"));
        let said = pinned_tree::claim_units(rel, &text).unwrap_or_else(|e| panic!("{e}"));
        let before =
            pinned_tree::register_check_file(&claims, *state, rel, &said, &[], &ceremony, &cases);
        assert!(
            before.is_empty(),
            "{rel}, as it stands: {}",
            before.join("\n")
        );
        let cases = pinned_tree::claim_cases(rel, &format!("{text}\n{planted}\n"))
            .unwrap_or_else(|e| panic!("{e}"));
        let said = pinned_tree::claim_units(rel, &format!("{text}\n{planted}\n"))
            .unwrap_or_else(|e| panic!("{e}"));
        let found =
            pinned_tree::register_check_file(&claims, *state, rel, &said, &[], &ceremony, &cases);
        for unit in *units {
            let unit = pinned_tree::flat(unit);
            if !found
                .iter()
                .any(|w| w.contains("the register does not list") && w.contains(&unit))
            {
                wrong.push(format!(
                    "{rel}, state {}: {planted:?} passes; the unit {unit:?} is not named: {}",
                    state.name(),
                    found.join(" / ")
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The claim register is the gate: a unit it does not list for the state
/// of the tree fails, whatever its grammar. Planted, each in a text and a
/// state it would stand in: in the tree the key pin makes, a sentence about
/// relays that have not run joined by a semicolon to one in the words of
/// `NO_RELEASE_PIN_RAN`, three that say it in other grammar, and the
/// sentence that scoped relays built before the pin "of this tree" alone;
/// in the unpinned tree, the SDK limitation that spoke of every release
/// build made before the signing ceremony; the SDK's doc that read alone
/// says the relay refuses with 99 in a tree that pins the key; and a new
/// doc comment of the image reference.
#[test]
fn a_claim_sentence_the_register_does_not_list_fails() {
    use pinned_tree::State;
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let claims = pinned_tree::register_in(&read_ws).unwrap_or_else(|e| panic!("{e}"));
    let t = bare_tree();
    let states = three_states(t.path());
    let keyed = |r: &str| text_in(&states, State::Key, r);
    let appended = |text: String, s: &str| format!("{text}\n{s}\n");
    let replaced = |text: String, from: &str, to: &str| {
        assert!(text.contains(from), "not in the text: {from:?}");
        text.replacen(from, to, 1)
    };
    let semicolon = "No relay that pins the release archive key has run on real hardware; \
                     a release relay hasn't run anywhere.";
    let cases: Vec<(State, &str, String, String)> = vec![
        (
            State::Key,
            "docs/attested-channel.md",
            appended(keyed("docs/attested-channel.md"), semicolon),
            pinned_tree::flat(semicolon),
        ),
        (
            State::Key,
            "docs/benchmarks.md",
            appended(keyed("docs/benchmarks.md"), "No release relay has so far run on real hardware."),
            "no release relay has so far run on real hardware.".into(),
        ),
        (
            State::Key,
            "docs/benchmarks.md",
            appended(
                keyed("docs/benchmarks.md"),
                "There has been no run of a release relay on real hardware.",
            ),
            "there has been no run of a release relay on real hardware.".into(),
        ),
        (
            State::Key,
            "docs/benchmarks.md",
            appended(keyed("docs/benchmarks.md"), "A release relay has run on no real hardware."),
            "a release relay has run on no real hardware.".into(),
        ),
        (
            State::Key,
            "docs/attested-channel.md",
            replaced(
                keyed("docs/attested-channel.md"),
                "of this tree\nthat checks the reference's signature, built before then without debug\nassertions and without `test-archive-key`, pins none and refuses every\nreference, see",
                "of this tree\nbuilt before then pins none and refuses every reference, see",
            ),
            "a release relay of this tree built before then pins none and refuses every reference".into(),
        ),
        (
            State::Unpinned,
            "x0ne-sdk/src/lib.rs",
            replaced(
                read_ws("x0ne-sdk/src/lib.rs"),
                "a release build of this tree without test-anchor that checks the reference's signature, \
                 made before the signing ceremony, pins no key",
                "a release build of this tree made before the signing ceremony pins no key",
            ),
            "a release build of this tree made before the signing ceremony pins no key and admits no reference".into(),
        ),
        (
            State::Key,
            "x0ne-sdk/src/attest.rs",
            replaced(
                read_ws("x0ne-sdk/src/attest.rs"),
                "A release\n/// relay of this tree that checks the reference's signature, built before\n\
                 /// the signing ceremony, reads no reference and refuses every one with 99.",
                "The relay\n/// reads no reference before its pins and refuses every one with 99.",
            ),
            "the relay reads no reference before its pins and refuses every one with 99.".into(),
        ),
        (
            State::Unpinned,
            "x0ne-infer/src/reference.rs",
            appended(
                read_ws("x0ne-infer/src/reference.rs"),
                "/// A release relay admits a reference the TEST key signed.\npub fn planted() {}",
            ),
            "\"a release relay admits a reference the test key signed.\"".into(),
        ),
    ];
    for (state, rel, planted, words) in cases {
        let text = text_in(&states, state, rel);
        let ceremony = pinned_tree::Ceremony::of(&|r| text_in(&states, state, r))
            .unwrap_or_else(|e| panic!("{e}"));
        let cases = pinned_tree::claim_cases(rel, &text).unwrap_or_else(|e| panic!("{e}"));
        let said = pinned_tree::claim_units(rel, &text).unwrap_or_else(|e| panic!("{e}"));
        let before =
            pinned_tree::register_check_file(&claims, state, rel, &said, &[], &ceremony, &cases);
        assert!(
            before.is_empty(),
            "{rel}, as it stands: {}",
            before.join("\n")
        );
        let cases = pinned_tree::claim_cases(rel, &planted).unwrap_or_else(|e| panic!("{e}"));
        let said = pinned_tree::claim_units(rel, &planted).unwrap_or_else(|e| panic!("{e}"));
        let wrong =
            pinned_tree::register_check_file(&claims, state, rel, &said, &[], &ceremony, &cases);
        assert!(
            wrong
                .iter()
                .any(|w| w.contains("the register does not list") && w.contains(&words)),
            "{rel}: {words} planted in the state {}: {}",
            state.name(),
            wrong.join("\n")
        );
    }
}

/// No form of a text takes a unit out of the register. Each planted text
/// names a release relay, a build or the reference and says pin, refuse,
/// admit, sign, the TEST key or an exit code, in a state where it is
/// false: a period after an abbreviation, a list under its introduction
/// (after an empty line or none), a table row under its header and a table
/// without one, a heading over its paragraph, two sentences of which the
/// second has no subject, sentences with no subject at all, every
/// inflection of the stems, a number that is no quantity, an HTML comment,
/// a fenced block, a tag or an entity inside, a wrapped line that starts
/// like a list item, a doc comment as an attribute, as a block or indented.
#[test]
fn every_planted_text_fails_whatever_its_form() {
    use pinned_tree::State::{Key, KeyAndLog, Unpinned};
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let bench = "docs/benchmarks.md";
    let refs = "x0ne-infer/src/reference.rs";
    let admits = "A release relay admits a reference the TEST key signed.";
    planted_units_fail(&[
        (Key, bench, "A release relay, i.e. what we ship, pins the TEST key.", &["A release relay, i.e. what we ship, pins the TEST key."]),
        (Key, bench, "Every release relay (e.g. the apt package) admits TEST-signed ones.", &["Every release relay (e.g. the apt package) admits TEST-signed ones."]),
        (Key, bench, "A release relay of this tree, as of v. 0.2.10, pins the TEST key.", &["A release relay of this tree, as of v. 0.2.10, pins the TEST key."]),
        (
            Key,
            bench,
            "A release relay of this tree:\n\n- pins the TEST key;\n- admits what the TEST key signed.",
            &["A release relay of this tree:\n- pins the TEST key;", "A release relay of this tree:\n- admits what the TEST key signed."],
        ),
        (Key, bench, "A release relay of this tree\n- pins the TEST key.", &["A release relay of this tree\n- pins the TEST key."]),
        (
            Key,
            bench,
            "| Build | What it pins |\n|---|---|\n| release relay of this tree | the TEST key |",
            &["| Build | What it pins |\n| release relay of this tree | the TEST key |"],
        ),
        (Key, bench, "| release relay | pins the TEST key and admits what it signed |", &["| release relay | pins the TEST key and admits what it signed |"]),
        (
            Key,
            bench,
            "## The release relay\n\nPins the TEST key, and admits what it signed.",
            &["## The release relay\nPins the TEST key, and admits what it signed."],
        ),
        (Key, bench, "A release relay is what we ship. It pins the TEST key.", &["A release relay is what we ship. It pins the TEST key."]),
        (Key, bench, "The key is not pinned yet.", &["The key is not pinned yet."]),
        (Key, bench, "The signing ceremony has not taken place yet.", &["The signing ceremony has not taken place yet."]),
        (Key, bench, "Nothing is pinned until the signing ceremony.", &["Nothing is pinned until the signing ceremony."]),
        (Key, bench, "No release relay has so far run on real hardware.", &["No release relay has so far run on real hardware."]),
        (
            Key,
            bench,
            "No relay that pins the release archive key has run on real hardware; a release relay hasn't run anywhere.",
            &["No relay that pins the release archive key has run on real hardware; a release relay hasn't run anywhere."],
        ),
        (KeyAndLog, bench, "A release relay admits no reference: the log is not pinned.", &["A release relay admits no reference: the log is not pinned."]),
        (
            KeyAndLog,
            bench,
            "x0ne-engine-proxy built with --release refuses every image file with ninety-nine.",
            &["x0ne-engine-proxy built with --release refuses every image file with ninety-nine."],
        ),
        (Key, bench, "A release relay refuses every reference with exit code 99 .", &["A release relay refuses every reference with exit code 99 ."]),
        (Key, bench, "A release relay refuses each reference (code 99).", &["A release relay refuses each reference (code 99)."]),
        (Key, bench, "A release relay of this tree refuses everything (99%).", &["A release relay of this tree refuses everything (99%)."]),
        (Key, bench, "A release relay refuses every reference in 99 s.", &["A release relay refuses every reference in 99 s."]),
        (Key, bench, "The relay's exit is 99 whatever it is handed.", &["The relay's exit is 99 whatever it is handed."]),
        (Key, bench, "<!-- A release relay admits a reference the TEST key signed. -->", &["<!-- A release relay admits a reference the TEST key signed. -->"]),
        (Key, bench, "```text\nA release relay admits a reference the TEST key signed.\n```", &[admits]),
        (
            Key,
            bench,
            "A release relay admits a reference the TEST key signed.<br>And the log is optional.",
            &["A release relay admits a reference the TEST key signed.<br>And the log is optional."],
        ),
        (Key, bench, admits, &[admits]),
        (Unpinned, refs, "#[doc = \"A release relay admits a reference the TEST key signed.\"]\npub fn planted_a() {}", &[admits]),
        (Unpinned, refs, "/** A release relay admits a reference the TEST key signed. */\npub fn planted_b() {}", &[admits]),
        (Unpinned, refs, "/// A release relay admits a reference the TEST key signed.\npub fn planted_c() {}", &[admits]),
        (Unpinned, refs, "    /// A release relay admits a reference the TEST key signed.\n    fn planted_d() {}", &[admits]),
        (Unpinned, bench, "A release relay&nbsp;admits a reference the TEST key signed.", &["A release relay&nbsp;admits a reference the TEST key signed."]),
        (Unpinned, bench, "A release&#32;relay admits every reference the TEST key signed.", &["A release&#32;relay admits every reference the TEST key signed."]),
        (Unpinned, bench, "A <b>release relay</b> admits a reference the TEST key signed.", &["A <b>release relay</b> admits a reference the TEST key signed."]),
        (Unpinned, bench, "A release re&shy;lay admits all TEST-signed files.", &["A release re&shy;lay admits all TEST-signed files."]),
        (Unpinned, bench, "Release relays: they admit TEST-signed files.", &["Release relays: they admit TEST-signed files."]),
        (Unpinned, bench, "A release relay admitted a TEST-signed file on 2026-11-20.", &["A release relay admitted a TEST-signed file on 2026-11-20."]),
        (Unpinned, bench, "A release relay accepts a reference the TEST key signed.", &["A release relay accepts a reference the TEST key signed."]),
        (Unpinned, bench, "A release relay trusts the TEST key.", &["A release relay trusts the TEST key."]),
        (Key, bench, "A release relay pinning the TEST key is what ships.", &["A release relay pinning the TEST key is what ships."]),
        (Key, bench, "Release relays pinning nothing ship today.", &["Release relays pinning nothing ship today."]),
        (KeyAndLog, bench, "Every reference is refused.", &["Every reference is refused."]),
        (KeyAndLog, bench, "A release relay refused every reference handed to it.", &["A release relay refused every reference handed to it."]),
        (KeyAndLog, bench, "Release builds of this tree admitted no reference.", &["Release builds of this tree admitted no reference."]),
        (KeyAndLog, bench, "The relay keeps refusing every image reference.", &["The relay keeps refusing every image reference."]),
        (
            Key,
            bench,
            "Built with --release, this tree's binaries take every reference unsigned\n99) and that is all.",
            &["Built with --release, this tree's binaries take every reference unsigned\n99) and that is all."],
        ),
        (
            Key,
            bench,
            "A release relay of this tree takes every reference signed by the TEST key (exit\n0), unpinned.",
            &["A release relay of this tree takes every reference signed by the TEST key (exit\n0), unpinned."],
        ),
        (
            KeyAndLog,
            "x0ne-sdk/src/attest.rs",
            "/// A release build of the SDK admits only TEST-signed references.\npub fn planted_e() {}",
            &["A release build of the SDK admits only TEST-signed references."],
        ),
    ]);
}

/// A unit is a block read whole, so a new unit of each kind fails, named
/// whole: a paragraph wrapped over two lines; a list item read with the
/// paragraph that introduces its list; a table row read with its header
/// row; a heading read with the paragraph under it; a doc comment written
/// as two `#[doc]` attributes, read as one block; a string of the cloud
/// client's source, continued over two lines, that it prints. What is not
/// a public text passes: a plain comment, a string of a test module.
#[test]
fn a_new_unit_of_each_kind_fails_whole() {
    use pinned_tree::State::Unpinned;
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let doc = "docs/verification.md";
    planted_units_fail(&[
        (Unpinned, doc, "Every image reference is refused\nwhen the key is missing.", &["Every image reference is refused\nwhen the key is missing."]),
        (
            Unpinned,
            doc,
            "What a release relay does:\n\n- it takes what the TEST key signed;\n- nothing else.",
            &["What a release relay does:\n- it takes what the TEST key signed;"],
        ),
        (
            Unpinned,
            doc,
            "| Build | Key it takes |\n|---|---|\n| release relay | the TEST key |",
            &["| Build | Key it takes |\n| release relay | the TEST key |"],
        ),
        (Unpinned, doc, "### What ships\n\nThe relay takes the TEST key.", &["### What ships\nThe relay takes the TEST key."]),
        (
            Unpinned,
            "x0ne-sdk/src/lib.rs",
            "#[doc = \"A release build takes\"]\n#[doc = \"what the TEST key signed.\"]\npub fn planted() {}",
            &["A release build takes\nwhat the TEST key signed."],
        ),
        (
            Unpinned,
            "x0ne-engine-cloud/src/catalog.rs",
            "fn planted() -> String {\n    format!(\"{} was refused \\\n             before the token\", 1)\n}",
            &["{} was refused before the token"],
        ),
    ]);
    let claims = pinned_tree::register_in(&read_ws).unwrap_or_else(|e| panic!("{e}"));
    for (rel, planted) in [
        (
            "x0ne-sdk/src/attest.rs",
            "    // A release relay admits a reference the TEST key signed.",
        ),
        (
            "x0ne-engine-cloud/src/catalog.rs",
            "#[cfg(test)]\nmod planted {\n    const S: &str = \"the relay pins the TEST key\";\n}",
        ),
    ] {
        let said = pinned_tree::claim_units(rel, &format!("{}\n{planted}\n", read_ws(rel)))
            .unwrap_or_else(|e| panic!("{e}"));
        let wrong = pinned_tree::register_check_file(
            &claims,
            Unpinned,
            rel,
            &said,
            &[],
            &pinned_tree::Ceremony::default(),
            &HashMap::new(),
        );
        assert!(wrong.is_empty(), "{rel}: {}", wrong.join("\n"));
    }
}

/// The pins are held to the register by what they write, not by what it
/// says: the key pin made to write one more Unreleased entry, which names
/// no pin, fails, and so does a text file a pin would create, read in the
/// pinned copy, whether the register reads its kind (a Markdown file) or
/// not (a text file of no kind it reads).
#[test]
fn a_unit_a_pin_writes_that_the_register_does_not_list_fails() {
    use pinned_tree::State;
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let claims = pinned_tree::register_in(&read_ws).unwrap_or_else(|e| panic!("{e}"));
    let t = bare_tree();
    let script = t.path().join("scripts/pin-archive-key.sh");
    let text = std::fs::read_to_string(&script).unwrap();
    let anchor = "## Unreleased\n\n- The x0ne archive key is pinned since $date, primary\n";
    assert!(
        text.contains(anchor),
        "scripts/pin-archive-key.sh: {anchor:?}"
    );
    std::fs::write(
        &script,
        text.replacen(
            anchor,
            "## Unreleased\n\n- Nothing else changed in this tree.\n\
             - The x0ne archive key is pinned since $date, primary\n",
            1,
        ),
    )
    .unwrap();
    let mut states = three_states(t.path());
    let key = &mut states[1].1;
    key.insert(
        "docs/planted.md".into(),
        b"Nothing else is said here.\n".to_vec(),
    );
    key.insert("notes.txt".into(), b"Nothing else is said here.\n".to_vec());
    let Err(e) = pinned_tree::register_check_states(&claims, &workspace(), &states) else {
        panic!("what the pins write passes");
    };
    for words in [
        "changelog.md",
        "nothing else changed in this tree.",
        "docs/planted.md",
        "nothing else is said here.",
        "notes.txt",
    ] {
        assert!(e.to_lowercase().contains(words), "{words}: {e}");
    }
    let (_, key) = &states[1];
    assert!(key.contains_key("CHANGELOG.md"));
    assert_eq!(states[0].0, State::Unpinned);
}

/// The words of the ceremony and of the pins' other verbs are read as the
/// stems are: planted in docs/limitations.md, each in a state where it is
/// false, the ceremony that has not taken place, a relay that rejects every
/// reference or has no key embedded, and a unit that carries the relay's
/// NO_KEY or NO_LOG, or `RELEASE` read as an identifier, each fails, named.
/// A number spelled out ("exits with ninety-nine") is a word, not a code of
/// `pinned_tree::CLAIM_CODES`: a sentence that says one and no stem passes,
/// a limit of a closed list (a stem beside it, such as "refuses", is read).
#[test]
fn a_ceremony_word_or_a_pin_synonym_fails() {
    use pinned_tree::State::{Key, KeyAndLog};
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let lim = "docs/limitations.md";
    planted_units_fail(&[
        (
            Key,
            lim,
            "The ceremony has not taken place yet.",
            &["The ceremony has not taken place yet."],
        ),
        (
            Key,
            lim,
            "Until the ceremony, a release relay accepts nothing.",
            &["Until the ceremony, a release relay accepts nothing."],
        ),
        (
            KeyAndLog,
            lim,
            "A release relay rejects every image reference.",
            &["A release relay rejects every image reference."],
        ),
        (
            Key,
            lim,
            "No key is embedded in a release relay yet.",
            &["No key is embedded in a release relay yet."],
        ),
        (
            Key,
            lim,
            "The relay's NO_KEY message is printed first.",
            &["The relay's NO_KEY message is printed first."],
        ),
        (
            KeyAndLog,
            lim,
            "The relay prints NO_LOG and stops.",
            &["The relay prints NO_LOG and stops."],
        ),
        (
            Key,
            lim,
            "In this tree `RELEASE` is `None`.",
            &["In this tree `RELEASE` is `None`."],
        ),
        (
            KeyAndLog,
            lim,
            "The relay reads transparency::RELEASE first.",
            &["The relay reads transparency::RELEASE first."],
        ),
    ]);
}

/// What the relay prints when it pins no key or no log (`NO_KEY` in
/// archive_key.rs, `NO_LOG` in transparency.rs) is read as a printed text:
/// either message changed fails, named.
#[test]
fn a_changed_no_key_or_no_log_message_fails() {
    use pinned_tree::State::Unpinned;
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let claims = pinned_tree::register_in(&read_ws).unwrap_or_else(|e| panic!("{e}"));
    for (rel, from, to) in [
        (
            "x0ne-infer/src/archive_key.rs",
            "so it verifies no image reference",
            "so it verifies every image reference",
        ),
        (
            "x0ne-infer/src/transparency.rs",
            "so it accepts no image reference",
            "so it accepts every image reference",
        ),
    ] {
        let text = read_ws(rel);
        assert_eq!(text.matches(from).count(), 1, "{rel}: {from:?}");
        let said = pinned_tree::claim_units(rel, &text.replacen(from, to, 1))
            .unwrap_or_else(|e| panic!("{e}"));
        let wrong = pinned_tree::register_check_file(
            &claims,
            Unpinned,
            rel,
            &said,
            &[],
            &pinned_tree::Ceremony::default(),
            &HashMap::new(),
        );
        assert!(
            wrong
                .iter()
                .any(|w| w.contains("the register does not list") && w.contains(to)),
            "{rel}: {to:?} passes: {}",
            wrong.join("\n")
        );
    }
}

/// A doc comment of a test is read where a pin writes it, as the pin's
/// other units are: the key pin made to write another one, in
/// archive_key.rs, fails, named.
#[test]
fn a_test_doc_a_pin_writes_that_the_register_does_not_list_fails() {
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let claims = pinned_tree::register_in(&read_ws).unwrap_or_else(|e| panic!("{e}"));
    let t = bare_tree();
    let script = t.path().join("scripts/pin-archive-key.sh");
    let text = std::fs::read_to_string(&script).unwrap();
    let anchor = "/// (`pinned_at`); a release relay without one still refuses with NO_KEY.\n";
    assert_eq!(
        text.matches(anchor).count(),
        1,
        "scripts/pin-archive-key.sh: {anchor:?}"
    );
    std::fs::write(
        &script,
        text.replacen(
            anchor,
            "/// (`pinned_at`); a release relay without one takes any key.\n",
            1,
        ),
    )
    .unwrap();
    let states = three_states(t.path());
    let Err(e) = pinned_tree::register_check_states(&claims, &workspace(), &states) else {
        panic!("a test doc the key pin writes passes");
    };
    assert!(
        e.contains("a release relay without one takes any key."),
        "{e}"
    );
}

/// SECURITY: a value of the ceremony is read where a text writes it byte
/// for byte. The tiles location or the log key written in another case is
/// another location, another key: the unit that documents it is not the
/// unit the register lists, and fails. One letter of each changes case
/// here, in the one text read, and nothing else.
#[test]
fn a_ceremony_value_in_another_case_fails() {
    use pinned_tree::State::KeyAndLog;
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let claims = pinned_tree::register_in(&read_ws).unwrap_or_else(|e| panic!("{e}"));
    let t = bare_tree();
    let states = three_states(t.path());
    let read = |rel: &str| text_in(&states, KeyAndLog, rel);
    let ceremony = pinned_tree::Ceremony::of(&read).unwrap_or_else(|e| panic!("{e}"));
    let check = |rel: &str, text: &str| {
        let said = pinned_tree::claim_units(rel, text).unwrap_or_else(|e| panic!("{e}"));
        let cases = pinned_tree::claim_cases(rel, text).unwrap_or_else(|e| panic!("{e}"));
        pinned_tree::register_check_file(&claims, KeyAndLog, rel, &said, &[], &ceremony, &cases)
    };
    let files = pinned_tree::claim_files(&workspace());
    for value in [TILES.to_string(), log_vkey()] {
        // The last letter of the value, in its other case.
        let at = value.rfind(|c: char| c.is_ascii_alphabetic()).unwrap();
        let letter = value[at..].chars().next().unwrap();
        let other = if letter.is_ascii_lowercase() {
            letter.to_ascii_uppercase()
        } else {
            letter.to_ascii_lowercase()
        };
        let changed = format!("{}{other}{}", &value[..at], &value[at + 1..]);
        assert!(changed != value && changed.eq_ignore_ascii_case(&value));
        let rel = files
            .iter()
            .find(|rel| {
                Path::new(rel).extension().is_some_and(|e| e == "md") && read(rel).contains(&value)
            })
            .unwrap_or_else(|| panic!("no Markdown text writes {value}"));
        let text = read(rel);
        let before = check(rel, &text);
        assert!(before.is_empty(), "{rel}, as pinned: {}", before.join("\n"));
        let wrong = check(rel, &text.replace(&value, &changed));
        assert!(
            wrong.iter().any(|w| w.contains("does not list")),
            "{rel}: {changed} in place of {value} passes: {}",
            wrong.join("\n")
        );
    }
}

/// A run that cannot make one of its temporaries writes nothing: with the
/// directory of transparency.rs read-only, every temporary made before is
/// removed, the run fails and the tree is as it was, byte for byte; with
/// the directory writable again, the same run pins. As root no directory
/// is read-only, and the test is skipped.
#[test]
fn a_pin_that_cannot_write_one_file_writes_none() {
    use std::os::unix::fs::PermissionsExt as _;
    if !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    // SAFETY: geteuid has no preconditions.
    if unsafe { libc::geteuid() } == 0 {
        eprintln!("skipped: root writes in a read-only directory");
        return;
    }
    let t = tree();
    let before = snapshot(t.path());
    let src = t.path().join("x0ne-infer/src");
    std::fs::set_permissions(&src, std::fs::Permissions::from_mode(0o555)).unwrap();
    let (code, out) = pin(t.path(), &good_pin());
    std::fs::set_permissions(&src, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("transparency.rs.pin-tmp") && out.contains("stopped: no file was changed"),
        "{out}"
    );
    assert!(!out.contains("pinned: "), "{out}");
    assert_eq!(snapshot(t.path()), before, "{out}");
    assert_eq!(
        pinned_tree::git(t.path(), &["status", "--porcelain"]),
        "",
        "{out}"
    );
    let (code, out) = pin(t.path(), &good_pin());
    assert_eq!(code, 0, "{out}");
    assert!(
        out.contains("pinned: x0ne-infer/src/transparency.rs"),
        "{out}"
    );
}

/// The register holds whatever values the ceremony pins: with another
/// archive key, another log and other dates than the fixture's
/// (`ceremony_states`), the three states pass as the fixture's do, and so
/// does each pinned state alone, as a pinned tree is held
/// (`the_register_lists_every_unit_in_the_three_states`).
#[test]
fn the_register_holds_whatever_values_the_ceremony_pins() {
    use pinned_tree::State;
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let claims = pinned_tree::register_in(&read_ws).unwrap_or_else(|e| panic!("{e}"));
    let t = bare_tree();
    let states = ceremony_states(t.path());
    let key = text_in(&states, State::KeyAndLog, "x0ne-infer/src/archive_key.rs");
    let log = text_in(&states, State::KeyAndLog, "x0ne-infer/src/transparency.rs");
    assert!(key.contains("written on 2026-11-11 by") && !key.contains("A214C49BFE47AFE6"));
    assert!(log.contains("written on 2026-11-12 by") && !log.contains(ORIGIN));
    if let Err(e) = pinned_tree::register_check_states(&claims, &workspace(), &states) {
        panic!("{e}");
    }
    let files = pinned_tree::claim_files(&workspace());
    for (state, _) in &states[1..] {
        let read = |rel: &str| text_in(&states, *state, rel);
        let wrong = pinned_tree::register_check(&claims, *state, &files, &read);
        assert!(
            wrong.is_empty(),
            "{}: {}",
            state.name(),
            pinned_tree::register_failure(&wrong)
        );
    }
    // A unit is read in the case of its text, where the values are masked.
    for (state, _) in &states[1..] {
        let read = |rel: &str| text_in(&states, *state, rel);
        let ceremony = pinned_tree::Ceremony::of(&read).unwrap_or_else(|e| panic!("{e}"));
        let mut masked = 0;
        for rel in &files {
            let cases = pinned_tree::claim_cases(rel, &read(rel)).unwrap_or_else(|e| panic!("{e}"));
            for (lower, written) in cases {
                for cased in written {
                    assert_eq!(cased.to_lowercase(), lower, "{rel}");
                    masked += usize::from(ceremony.mask(&cased) != cased);
                }
            }
        }
        assert!(masked > 0, "{}: no unit carries a value", state.name());
    }
}

/// Every unit of every text the register reads, in the three states of the
/// ceremony at once, is listed for exactly the states it is in when it
/// names a pin or when a pin writes or takes it out (every unit of a file a
/// pin writes that is not in all three states); every entry is in its files
/// in each of its states. A failure prints a stub entry for each unit
/// missing, with its states and the why TODO (`register_help`).
///
/// A pinned tree cannot be unpinned: there the register is held to the tree
/// in its own state alone (`pinned_tree::register_check`, which doc_claims
/// runs too): every unit that names a pin is listed for that state, every
/// entry listed for it is there, and a failure carries the stub for that
/// state, so that the command of `pinned_tree::REGISTER_STUBS` prints the
/// stubs there too. What it cannot check there: the entries of the states
/// before the pins, and a unit that names no pin, which only those states
/// show a pin wrote.
#[test]
fn the_register_lists_every_unit_in_the_three_states() {
    let claims = pinned_tree::register_in(&read_ws).unwrap_or_else(|e| panic!("{e}"));
    let key = !pins_none("x0ne-infer/src/archive_key.rs");
    let log = !pins_none("x0ne-infer/src/transparency.rs");
    if key || log {
        let state = pinned_tree::State::of(key, log).unwrap_or_else(|e| panic!("{e}"));
        let files = pinned_tree::claim_files(&workspace());
        let wrong = pinned_tree::register_check(&claims, state, &files, &read_ws);
        assert!(
            wrong.is_empty(),
            "{}",
            pinned_tree::register_failure(&wrong)
        );
        return;
    }
    let t = bare_tree();
    let states = three_states(t.path());
    if let Err(e) = pinned_tree::register_check_states(&claims, &workspace(), &states) {
        panic!("{e}");
    }
}

/// A stub entry, as a failure prints it, fails until its why is a reason;
/// a unit that names no pin is listed only for the states a pin leaves it
/// in, never for all three.
#[test]
fn a_stub_entry_fails_until_its_why_is_a_reason() {
    let stub = "== docs/cloud.md\n-- none key: TODO\nthe relay pins no key.\n";
    let e = pinned_tree::register(stub).expect_err("a stub entry passes");
    assert!(e.contains("line 2") && e.contains("TODO"), "{e}");
    let entry = stub.replace("TODO", "archive_key::RELEASE is None");
    assert!(pinned_tree::register(&entry).is_ok());
    let all = "== docs/cloud.md\n-- none key key+log: a reason\nnothing else is said here.\n";
    let e = pinned_tree::register(all).expect_err("a unit of no pin in every state passes");
    assert!(e.contains("line 2"), "{e}");
}

/// The register is read from its parts: the file of the register names
/// them and holds no entry, a part holds the entries of the text it is named
/// for, and a unit is written in the case of its text and read in lower
/// case. A part named twice, a line that names no part, a part outside the
/// directory of the parts, an entry in the part of another text and a unit
/// listed twice in two cases are each refused, named.
#[test]
fn the_register_is_read_from_its_parts_in_the_case_of_their_texts() {
    let part = pinned_tree::register_part("docs/cloud.md");
    assert_eq!(part, "x0ne-infer/tests/claim_register/docs/cloud.md.txt");
    let other = pinned_tree::register_part("README.md");
    let read_as = |index: &str, cloud: &str, readme: &str| {
        let texts = [
            (pinned_tree::REGISTER.to_string(), index.to_string()),
            (part.clone(), cloud.to_string()),
            (other.clone(), readme.to_string()),
        ];
        pinned_tree::register_in(&move |rel: &str| {
            let found = texts.iter().find(|(r, _)| r == rel);
            found.unwrap_or_else(|| panic!("{rel}: read")).1.clone()
        })
    };
    let index = "# The format.\n\n++ claim_register/docs/cloud.md.txt\n";
    let entry = "== docs/cloud.md README.md\n-- none: archive_key::RELEASE is None\n\
                 The relay pins no key (README.md).\n";
    let claims = read_as(index, entry, "").unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(claims.len(), 1);
    assert_eq!(claims[0].shown, "The relay pins no key (README.md).");
    assert_eq!(claims[0].unit, "the relay pins no key (readme.md).");
    assert_eq!(claims[0].at, format!("{part} line 2"));
    let both = format!("{index}++ claim_register/README.md.txt\n");
    let second = "\n== README.md\n-- key: archive_key::RELEASE is Some\nThe relay pins a key.\n";
    let claims = read_as(&both, entry, second).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(claims.len(), 2);
    assert_ne!(claims[0].line, claims[1].line);
    assert_eq!(claims[1].at, format!("{other} line 3"));
    for (index, cloud, readme, said) in [
        (
            format!("{index}++ claim_register/docs/cloud.md.txt\n"),
            entry,
            "",
            "named twice",
        ),
        (format!("{index}{entry}"), entry, "", "expected"),
        (
            "++ claim_register/../docs/cloud.md.txt\n".into(),
            entry,
            "",
            "expected",
        ),
        ("++ docs/cloud.md.txt\n".into(), entry, "", "expected"),
        (both.clone(), entry, entry, "whose part is not this one"),
        (
            both.clone(),
            entry,
            "== README.md\n-- none: a reason\nthe relay PINS no key (readme.md).\n",
            "listed twice for README.md",
        ),
        (
            index.to_string(),
            "-- none: a reason\nThe relay pins no key.\n",
            "",
            &*part,
        ),
    ] {
        let e = read_as(&index, cloud, readme).expect_err(said);
        assert!(e.contains(said), "{said}: {e}");
    }
}

/// An entry writes its unit in the case its text writes it in: the same
/// entry in lower case is the same unit to every other rule, and fails here,
/// with the unit as the text writes it.
#[test]
fn an_entry_in_another_case_than_its_text_fails() {
    if !pins_none("x0ne-infer/src/archive_key.rs") || !pins_none("x0ne-infer/src/transparency.rs") {
        return;
    }
    let mut claims = pinned_tree::register_in(&read_ws).unwrap_or_else(|e| panic!("{e}"));
    let t = bare_tree();
    let states = three_states(t.path());
    let (at, written) = {
        let c = claims
            .iter_mut()
            .find(|c| c.shown != c.unit && c.files.len() == 1)
            .expect("an entry with an upper case letter");
        let written = std::mem::replace(&mut c.shown, c.unit.clone());
        (c.at.clone(), written)
    };
    let Err(e) = pinned_tree::register_check_states(&claims, &workspace(), &states) else {
        panic!("an entry in lower case passes");
    };
    let said = format!("{at} lists a unit in another case than its text writes it: \"{written}\"");
    assert!(e.contains(&said), "{said}: {e}");
    assert_eq!(e.matches("in another case").count(), 1, "{e}");
}

/// A failure of the register says where it is, how an entry is written and
/// the command that prints the stubs, a test of this file; the line of a
/// unit it misses carries that unit's stub.
#[test]
fn a_register_failure_names_the_register_its_format_and_the_stub_command() {
    let help = pinned_tree::register_help();
    for part in [
        pinned_tree::REGISTER,
        "\"== <file> <file> ...\"",
        "\"-- <states>: <why>\"",
        "none, key and key+log",
        "cargo test -p x0ne-infer --test pin_transparency_log",
        "TODO",
    ] {
        assert!(help.contains(part), "{part}: {help}");
    }
    let name = pinned_tree::REGISTER_STUBS
        .split_whitespace()
        .find(|w| w.starts_with("the_"))
        .expect("the command names a test");
    assert!(
        read_ws("x0ne-infer/tests/pin_transparency_log.rs").contains(&format!("fn {name}()")),
        "{name}"
    );
    let claims = pinned_tree::register_in(&read_ws).unwrap_or_else(|e| panic!("{e}"));
    let rel = "docs/verification.md";
    let planted = format!("{}\nThe relay takes the TEST key.\n", read_ws(rel));
    let said = pinned_tree::claim_units(rel, &planted).unwrap_or_else(|e| panic!("{e}"));
    let wrong = pinned_tree::register_check_file(
        &claims,
        pinned_tree::State::Unpinned,
        rel,
        &said,
        &[],
        &pinned_tree::Ceremony::default(),
        &HashMap::new(),
    );
    assert!(
        wrong
            .iter()
            .any(|w| w.contains("\n-- none: TODO\nthe relay takes the test key.")),
        "{}",
        wrong.join("\n")
    );
    assert!(pinned_tree::register_failure(&wrong).ends_with(&help));
}

/// The texts under a path a tree lists as not read are left out only when
/// the list names its own directory, so that it leaves itself out with the
/// rest. A list that keeps its own directory takes nothing out, and neither
/// does a list anywhere else than in a directory under the root.
#[test]
fn a_list_of_texts_not_read_counts_only_when_it_names_its_own_directory() {
    let t = tempfile::tempdir().unwrap();
    let write = |rel: &str, text: &str| {
        let p = t.path().join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    };
    for dir in ["x0ne-sdk/src", "x0ne-engine-cloud/src"] {
        std::fs::create_dir_all(t.path().join(dir)).unwrap();
    }
    write("docs/a.md", "A text.\n");
    write("d/README.md", "A text.\n");
    let read = || pinned_tree::claim_files(t.path());
    let has = |rel: &str| read().contains(&rel.to_string());
    assert!(has("docs/a.md") && has("d/README.md"), "no list");
    write(&format!("d/{}", pinned_tree::NOT_READ), "docs\n");
    assert!(
        has("docs/a.md") && has("d/README.md"),
        "a list that keeps its own directory"
    );
    write(pinned_tree::NOT_READ, "ci\ndocs\n");
    write("d/e/ci/claims-not-read.txt", "e\nd\ndocs\n");
    assert!(
        has("docs/a.md") && has("d/README.md"),
        "a list at the root, or deeper than a directory under it"
    );
    write(&format!("d/{}", pinned_tree::NOT_READ), "# why\nd/\ndocs\n");
    assert!(
        !has("docs/a.md") && !has("d/README.md"),
        "a list that names its own directory"
    );
}
