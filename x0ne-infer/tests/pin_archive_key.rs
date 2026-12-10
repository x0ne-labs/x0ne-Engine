//! scripts/pin-archive-key.sh on a copy of the files it edits, with keyrings
//! made here (never a real key): it pins a v4 key whose fingerprint is the one
//! given and whose user IDs say neither TEST nor REHEARSAL (unless
//! ALLOW_REHEARSAL_KEY=1), rewrites every "no pin" text, and writes nothing when
//! it refuses. Once this tree pins a key, the script refuses it. Here, the
//! files it writes pass rustfmt and doc_claims' rule (support/pinned_tree.rs).
//! A rehearsal on a throwaway clone stops at the pin and the tests of the pin
//! (the one the script writes in archive_key, the doc claims, the golden): a
//! build refuses a REHEARSAL key, so `make ci` fails on that clone by design.
//! No test here builds a tree pinned with a release key: that one is `make ci`
//! on the tree of the ceremony.

use std::path::{Path, PathBuf};
use std::process::Command;
use x0ne_infer::openpgp::build::{primary_block, subkey_block, KeyPair};

#[path = "support/pinned_tree.rs"]
mod pinned_tree;

const EDITED: &[&str] = &[
    "scripts/pin-archive-key.sh",
    "scripts/pin-tree.pl",
    "x0ne-infer/src/archive_key.rs",
    "x0ne-engine-cloud/src/up.rs",
    "x0ne-engine-cloud/tests/golden/colors_forced.ansi",
    "docs/cloud.md",
    "docs/attested-channel.md",
    "x0ne-infer/THREAT_MODEL.md",
    "CHANGELOG.md",
    "README.md",
    "x0ne-infer/src/transparency.rs",
    "FEATURES.md",
    "FEATURES.toml",
    "ci/features.py",
    "docs/README.md",
    "docs/benchmarks.md",
    "docs/hardware-runs.md",
    "docs/sdk-e2e.md",
    "docs/verification.md",
    "docs/pinning.md",
    // README.md's status, moved on 2026-12-09: pinned_tree::PIN_SENTENCES reads it.
    "docs/limitations.md",
];
const RING: &str = "x0ne-infer/archive-key/x0ne-archive-keyring.gpg";
/// The Engine's check the script runs before it writes anything.
const TLOG: &str = env!("CARGO_BIN_EXE_x0ne-engine-tlog");
/// A user ID as a rehearsal of the ceremony gives its throwaway key.
const REHEARSAL_UID: &str = "x0ne OS archive key REHEARSAL throwaway <rehearsal@x0ne.invalid>";

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}

/// The files the script edits, copied and committed: a git tree with
/// nothing changed since its HEAD, as the script wants the tree it pins.
fn tree() -> tempfile::TempDir {
    let t = bare_tree();
    pinned_tree::commit_all(t.path(), "tree");
    t
}

/// The same files in a directory that is not a git tree.
fn bare_tree() -> tempfile::TempDir {
    let t = tempfile::tempdir().unwrap();
    copy_edited(t.path());
    t
}

fn copy_edited(to: &Path) {
    for rel in EDITED {
        let to = to.join(rel);
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        std::fs::copy(workspace().join(rel), &to).unwrap();
    }
    pinned_tree::owner_only_dirs(to);
}

/// The HEAD of a tree made by `tree`.
fn head(t: &Path) -> String {
    pinned_tree::git(t, &["rev-parse", "HEAD"])
}

fn snapshot(t: &Path) -> Vec<(String, Option<Vec<u8>>)> {
    EDITED
        .iter()
        .chain([&RING])
        .map(|r| (r.to_string(), std::fs::read(t.join(r)).ok()))
        .collect()
}

/// A certify-only primary and a signing subkey, as the ceremony makes them.
fn keyring(uid: &str, seed: u8) -> (Vec<u8>, String) {
    let primary = KeyPair::from_seed([seed; 32], 1_792_108_800);
    let sub = KeyPair::from_seed([seed ^ 0x5a; 32], 1_792_108_800);
    let mut ring = primary_block(&primary, uid.as_bytes(), 0);
    ring.extend(subkey_block(&primary, &primary, &sub, 0x02, 0, true));
    let fpr: String = primary
        .fingerprint()
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect();
    (ring, fpr)
}

fn pin(t: &Path, ring: &[u8], fpr: &str) -> (i32, String) {
    pin_with(t, ring, fpr, None)
}

/// `allow`: the value of ALLOW_REHEARSAL_KEY, unset when None.
fn pin_with(t: &Path, ring: &[u8], fpr: &str, allow: Option<&str>) -> (i32, String) {
    run_pin(t, ring, fpr, |cmd| {
        if let Some(v) = allow {
            cmd.env("ALLOW_REHEARSAL_KEY", v);
        }
    })
}

/// The script on `ring` (written to `<t>/keyring.gpg`, a file git does not
/// track) for PIN_DATE 2026-10-17, checked by this build's x0ne-engine-tlog,
/// which says it was built from the HEAD of `t` when `t` is a git tree
/// (`pinned_tree::check_built_from`); `env` changes the command's
/// environment last.
fn run_pin(t: &Path, ring: &[u8], fpr: &str, env: impl FnOnce(&mut Command)) -> (i32, String) {
    let file = t.join("keyring.gpg");
    std::fs::write(&file, ring).unwrap();
    let tools = tempfile::tempdir().unwrap();
    let check = if t.join(".git").exists() {
        pinned_tree::check_built_from(tools.path(), TLOG, &head(t))
    } else {
        PathBuf::from(TLOG)
    };
    let mut cmd = Command::new("bash");
    cmd.arg(t.join("scripts/pin-archive-key.sh"))
        .arg(&file)
        .arg(fpr)
        .env("PIN_DATE", "2026-10-17")
        .env("X0NE_ENGINE_TLOG", check)
        .env_remove("ALLOW_REHEARSAL_KEY");
    env(&mut cmd);
    let out = cmd.output().expect("bash");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code().unwrap_or(-1), text)
}

/// A stand-in for x0ne-engine-tlog in `dir`: a shell script running `body`
/// with the script's arguments (`check-archive-key <keyring> <fpr> <date>`).
fn fake_tlog(dir: &Path, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;
    let path = dir.join("x0ne-engine-tlog");
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// The verdict line of `check-archive-key` for its arguments, in shell, of
/// a build that says it was built from `commit` and found `subkey` live.
fn verdict(commit: &str, subkey: &str) -> String {
    format!(
        "echo \"check-archive-key: $3: every signature packet verified, none by another key; \
         valid at the end of $4 (UTC); signing subkey {subkey}; built from git {commit}\""
    )
}

/// The fingerprint of the keyring's signing subkey, as the Engine reads it.
fn subkey_of(ring: &[u8]) -> String {
    let subkeys = x0ne_infer::openpgp::Cert::parse(ring)
        .unwrap()
        .signing_subkeys();
    assert_eq!(subkeys.len(), 1);
    subkeys[0].clone()
}

/// archive_key::RELEASE is Some: the script runs once, at the ceremony.
fn already_pinned() -> bool {
    !std::fs::read_to_string(workspace().join("x0ne-infer/src/archive_key.rs"))
        .unwrap()
        .contains("pub const RELEASE: Option<Pin> = None;")
}

fn log_pinned() -> bool {
    !std::fs::read_to_string(workspace().join("x0ne-infer/src/transparency.rs"))
        .unwrap()
        .contains("pub const RELEASE: Option<Pin> = None;")
}

/// CHANGELOG.md split before its first released version: (Unreleased, the rest).
fn changelog_parts(text: &str) -> (String, String) {
    let at = text
        .find("\n## 0.")
        .expect("CHANGELOG.md: a released version");
    (text[..at].to_string(), text[at..].to_string())
}

/// The first paragraph of `text` that names `what`, flattened.
fn first_paragraph_naming(text: &str, what: &str) -> String {
    text.split("\n\n")
        .map(flat)
        .find(|p| p.contains(what))
        .unwrap_or_default()
}

fn flat(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

#[test]
fn the_script_pins_the_ceremony_key_and_rewrites_every_no_pin_text() {
    let t = tree();
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    if already_pinned() {
        let before = snapshot(t.path());
        let (code, out) = pin(t.path(), &ring, &fpr);
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("already pins a key"), "{out}");
        assert_eq!(snapshot(t.path()), before);
        return;
    }
    let (code, out) = pin(t.path(), &ring, &fpr.to_lowercase());
    assert_eq!(code, 0, "{out}");
    let read = |r: &str| std::fs::read_to_string(t.path().join(r)).unwrap();
    assert_eq!(std::fs::read(t.path().join(RING)).unwrap(), ring);
    let key = read("x0ne-infer/src/archive_key.rs");
    assert!(key.contains(&format!(
        "pub const RELEASE: Option<Pin> = Some(Pin {{\n    primary_fingerprint: \"{fpr}\",\n    \
         keyring: include_bytes!(\"../archive-key/x0ne-archive-keyring.gpg\"),\n}});"
    )));
    assert!(!key.contains("fn no_release_key_refuses_everything"));
    assert!(key.contains("fn the_release_pin_is_the_ceremony_key"));
    // The test written repeats the check the script ran before writing
    // (`pinned_at`: every signature packet verified, none by another key, the key
    // valid at the end of PIN_DATE, 2026-10-17 23:59:59 UTC), so `make ci`
    // on the pinned tree runs it again.
    let written = &key[key.find("fn the_release_pin_is_the_ceremony_key").unwrap()..];
    let written = &written[..written.find("\n    }\n").unwrap()];
    assert!(
        written.contains("pinned_at(pin, 1792281599).expect("),
        "{written}"
    );
    assert!(!written.contains("pinned(pin)"), "{written}");
    assert!(
        key.contains("built before the signing ceremony"),
        "NO_KEY stays"
    );
    let up = read("x0ne-engine-cloud/src/up.rs");
    let limits = &up[up.find("pub const LIMITS").unwrap()..];
    let limits = &limits[..limits.find("];").unwrap()];
    assert!(!limits.contains("signing ceremony"), "{limits}");
    assert!(limits.contains(&format!("pinned in its build, primary {fpr}; \\\n")));
    let golden = read("x0ne-engine-cloud/tests/golden/colors_forced.ansi");
    assert!(golden.contains(&format!(
        "pinned in its build, primary {fpr}; whoever holds"
    )));
    for rel in [
        "docs/cloud.md",
        "docs/attested-channel.md",
        "x0ne-infer/THREAT_MODEL.md",
        "README.md",
    ] {
        let text = flat(&read(rel));
        assert!(!text.contains("pins no archive key"), "{rel}");
        assert!(text.contains(&fpr.to_lowercase()), "{rel}");
    }
    // Released CHANGELOG entries are history: the pin is a new Unreleased
    // entry, and every released section stays byte for byte.
    let (unreleased, released) = changelog_parts(&read("CHANGELOG.md"));
    let (_, released_before) =
        changelog_parts(&std::fs::read_to_string(workspace().join("CHANGELOG.md")).unwrap());
    assert_eq!(released, released_before, "a released entry was rewritten");
    let unreleased = flat(&unreleased);
    assert!(unreleased.contains(&fpr.to_lowercase()), "{unreleased}");
    assert!(unreleased.contains("pin-archive-key.sh"), "{unreleased}");
    // What `make ci` holds the pinned tree to: doc_claims' rule, and rustfmt.
    if let Err(e) = pinned_tree::archive_key_status(&read) {
        panic!("{e}");
    }
    for rel in [
        "x0ne-infer/src/archive_key.rs",
        "x0ne-engine-cloud/src/up.rs",
    ] {
        if let Err(e) = pinned_tree::rustfmt_clean(&t.path().join(rel)) {
            panic!("{e}");
        }
    }
    // The log is pinned apart: while it is not, each rewritten status line
    // (the one that says this tree pins the x0ne archive key: other lines
    // name the archive key too) still says that a release relay refuses
    // every reference with 100.
    if !log_pinned() {
        for rel in ["README.md", "docs/cloud.md", "docs/attested-channel.md"] {
            let status = first_paragraph_naming(&read(rel), "pins the x0ne archive key");
            assert!(
                status.contains("no transparency log") && status.contains("100"),
                "{rel}: the pinned status hides the 100 of the missing log: {status}"
            );
        }
    }
    // Twice is refused: the tree pins a key now.
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &ring, &fpr);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("already pins a key"), "{out}");
    assert_eq!(snapshot(t.path()), before);
}

#[test]
fn the_script_refuses_and_writes_nothing() {
    let (good, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let (test, test_fpr) = keyring("x0ne TEST archive key <test@invalid>", 9);
    let (rehearsal, rehearsal_fpr) = keyring(REHEARSAL_UID, 11);
    let (lower, lower_fpr) = keyring("x0ne archive key (rehearsal) <archive@invalid>", 13);
    let mut armored = b"-----BEGIN PGP PUBLIC KEY BLOCK-----\n".to_vec();
    armored.extend_from_slice(&good);
    let mut secret = good.clone();
    secret[0] = 0xC5; // a secret-key packet in place of the primary
    let cases: [(&[u8], &str, &str); 8] = [
        (&test, &test_fpr, "says TEST"),
        (&rehearsal, &rehearsal_fpr, "says REHEARSAL"),
        (&lower, &lower_fpr, "says REHEARSAL"),
        (&good, &test_fpr, "its primary is"),
        (&good, "0123", "40 hex digits"),
        (&armored, &fpr, "ASCII-armored"),
        (&secret, &fpr, "secret key material"),
        (b"", &fpr, "is empty"),
    ];
    for (ring, f, why) in cases {
        let t = tree();
        let before = snapshot(t.path());
        let (code, out) = pin(t.path(), ring, f);
        assert_eq!(code, 1, "{why}: {out}");
        assert!(
            out.contains(why) && out.contains("nothing written"),
            "{why}: {out}"
        );
        assert_eq!(snapshot(t.path()), before, "{why}");
    }
    // A text it must rewrite is gone: nothing is written, not even the keyring.
    if already_pinned() {
        return;
    }
    let t = tree();
    let tm = t.path().join("x0ne-infer/THREAT_MODEL.md");
    let text = std::fs::read_to_string(&tm).unwrap();
    std::fs::write(
        &tm,
        text.replace("This source tree pins no archive key", "x"),
    )
    .unwrap();
    pinned_tree::commit_all(t.path(), "a text is gone");
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &good, &fpr);
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("x0ne-infer/THREAT_MODEL.md: the text to replace is there 0 times"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
}

/// A rehearsal pins its throwaway key only with ALLOW_REHEARSAL_KEY=1, and says
/// so; any other value is refused.
#[test]
fn a_rehearsal_key_needs_allow_rehearsal_key() {
    let (ring, fpr) = keyring(REHEARSAL_UID, 11);
    for v in ["", "0", "yes"] {
        let t = tree();
        let before = snapshot(t.path());
        let (code, out) = pin_with(t.path(), &ring, &fpr, Some(v));
        assert_eq!(code, 1, "ALLOW_REHEARSAL_KEY={v:?}: {out}");
        assert!(out.contains("says REHEARSAL"), "{v:?}: {out}");
        assert_eq!(snapshot(t.path()), before, "{v:?}");
    }
    if already_pinned() {
        return;
    }
    let t = tree();
    let (code, out) = pin_with(t.path(), &ring, &fpr, Some("1"));
    assert_eq!(code, 0, "{out}");
    assert!(
        out.contains("ALLOW_REHEARSAL_KEY=1: REHEARSAL key pinned"),
        "{out}"
    );
    assert_eq!(std::fs::read(t.path().join(RING)).unwrap(), ring);
    // A build refuses a REHEARSAL key: the script does not send the
    // rehearsal on to `make ci`, which fails on that tree by design.
    assert!(!out.contains("Next: make ci"), "{out}");
    assert!(
        out.contains("stops here") && out.contains("make ci fails on this tree"),
        "{out}"
    );
    // A key that is not a rehearsal's is sent on.
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let t = tree();
    let (code, out) = pin(t.path(), &ring, &fpr);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("Next: make ci"), "{out}");
}

/// The GnuPG keyrings of `tests/archive_key/` (TEST keys, see its README).
fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/archive_key")
            .join(name),
    )
    .unwrap()
}

fn fingerprint_of(ring: &[u8]) -> String {
    x0ne_infer::openpgp::Cert::parse(ring)
        .unwrap()
        .primary_fingerprint()
}

/// The packets of a keyring: (tag, offset, header length, body length).
fn packets(ring: &[u8]) -> Vec<(u8, usize, usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < ring.len() {
        let ctb = ring[i];
        assert!(ctb & 0x80 != 0, "not a packet at byte {i}");
        let b = |j: usize| usize::from(ring[i + j]);
        let (tag, header, len) = if ctb & 0x40 != 0 {
            match b(1) {
                n @ 0..=191 => (ctb & 0x3f, 2, n),
                n @ 192..=223 => (ctb & 0x3f, 3, ((n - 192) << 8) + b(2) + 192),
                255 => (
                    ctb & 0x3f,
                    6,
                    (b(2) << 24) | (b(3) << 16) | (b(4) << 8) | b(5),
                ),
                _ => panic!("partial length"),
            }
        } else {
            let tag = (ctb >> 2) & 0x0f;
            match ctb & 3 {
                0 => (tag, 2, b(1)),
                1 => (tag, 3, (b(1) << 8) | b(2)),
                2 => (tag, 5, (b(1) << 24) | (b(2) << 16) | (b(3) << 8) | b(4)),
                _ => panic!("indeterminate length"),
            }
        };
        out.push((tag, i, header, len));
        i += header + len;
    }
    out
}

/// The keyring up to its first subkey: the primary, its user IDs and their
/// self-signatures, the same fingerprint.
fn without_subkeys(ring: &[u8]) -> Vec<u8> {
    let end = packets(ring)
        .into_iter()
        .find(|p| p.0 == 14)
        .map_or(ring.len(), |p| p.1);
    ring[..end].to_vec()
}

/// The offset of the 16-bit digest prefix of the keyring's last packet, a
/// v4 signature: after version, type, algorithms and both subpacket areas.
fn last_digest_prefix(ring: &[u8]) -> usize {
    let (tag, at, header, _) = *packets(ring).last().unwrap();
    assert_eq!(tag, 2);
    let body = at + header;
    let hashed = usize::from(u16::from_be_bytes([ring[body + 4], ring[body + 5]]));
    let unhashed_at = body + 6 + hashed;
    let unhashed = usize::from(u16::from_be_bytes([
        ring[unhashed_at],
        ring[unhashed_at + 1],
    ]));
    unhashed_at + 2 + unhashed
}

fn refused_whole(ring: &[u8], fpr: &str, why: &str) {
    let t = tree();
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), ring, fpr);
    assert_eq!(code, 1, "{why}: {out}");
    assert!(
        out.contains(why) && out.contains("nothing written"),
        "{why}: {out}"
    );
    assert_eq!(snapshot(t.path()), before, "{why}");
}

/// SECURITY: the pinned keyring verifies what the signing subkey signs.
/// Without the subkey and its binding (the primary, its user ID and
/// self-signature kept, so the fingerprint is the one given), it verifies
/// nothing: the script refuses it and writes nothing, and `pinned` refuses
/// it in the tree the script would have written.
#[test]
fn a_keyring_without_its_signing_subkey_is_refused() {
    let (good, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let gnupg = fixture("test-archive-keyring.gpg");
    let primary_only = fixture("primary-only-keyring.gpg");
    for (ring, f) in [
        (without_subkeys(&good), fpr.clone()),
        (without_subkeys(&gnupg), fingerprint_of(&gnupg)),
        (primary_only.clone(), fingerprint_of(&primary_only)),
    ] {
        assert_eq!(fingerprint_of(&ring), f);
        refused_whole(&ring, &f, "has no subkey");
    }
    use x0ne_infer::archive_key::{pinned, Pin};
    let pin_of = |ring: Vec<u8>| Pin {
        primary_fingerprint: Box::leak(fpr.clone().into_boxed_str()),
        keyring: Box::leak(ring.into_boxed_slice()),
    };
    assert!(pinned(&pin_of(good.clone())).is_ok());
    let err = pinned(&pin_of(without_subkeys(&good))).unwrap_err();
    assert!(err.contains("no signing subkey"), "{err}");
}

/// SECURITY: the subkey is the one the ceremony makes, or the keyring is
/// refused and nothing is written: one Ed25519 subkey, bound by the primary
/// for signing, signed back by the subkey, alive through PIN_DATE, never
/// revoked. GnuPG's own export of such a key passes these checks (and is
/// refused for its TEST user ID alone).
#[test]
fn the_signing_subkey_is_the_one_the_ceremony_makes() {
    use x0ne_infer::openpgp::build::subkey_revocation;
    const CREATED: u32 = 1_792_108_800; // 2026-10-16, the day before PIN_DATE
    let uid = b"x0ne archive key (fixture) <archive@invalid>";
    let primary = KeyPair::from_seed([21; 32], CREATED);
    let sub = KeyPair::from_seed([22; 32], CREATED);
    let other = KeyPair::from_seed([23; 32], CREATED);
    let fpr: String = primary
        .fingerprint()
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect();
    let with = |block: Vec<u8>| {
        let mut ring = primary_block(&primary, uid, 0);
        ring.extend(block);
        ring
    };
    let good = with(subkey_block(&primary, &primary, &sub, 0x02, 0, true));
    let mut revoked = good.clone();
    revoked.extend(subkey_revocation(&primary, &sub, CREATED + 60));
    let mut two = good.clone();
    two.extend(subkey_block(&primary, &primary, &other, 0x02, 0, true));
    // The binding's 16-bit digest prefix changed.
    let mut prefix = good.clone();
    prefix[last_digest_prefix(&good)] ^= 1;
    let gnupg_expired = fixture("expired-subkey-keyring.gpg");
    let gnupg_rotated = fixture("revoked-subkey-keyring.gpg");
    let cases: Vec<(Vec<u8>, String, &str)> = vec![
        (
            with(subkey_block(&primary, &primary, &sub, 0x02, 0, false)),
            fpr.clone(),
            "no back-signature",
        ),
        (
            with(subkey_block(&primary, &primary, &sub, 0x0c, 0, true)),
            fpr.clone(),
            "not bound for signing",
        ),
        (
            with(subkey_block(&primary, &primary, &sub, 0x02, 86_400, true)),
            fpr.clone(),
            "expires on 2026-10-17",
        ),
        (
            with(subkey_block(&other, &primary, &sub, 0x02, 0, true)),
            fpr.clone(),
            "not made by the primary",
        ),
        (prefix, fpr.clone(), "digest prefix"),
        (revoked, fpr.clone(), "revocation"),
        (two, fpr.clone(), "has 2 subkeys"),
        (
            gnupg_expired.clone(),
            fingerprint_of(&gnupg_expired),
            "expires on 2025-01-02",
        ),
        (
            gnupg_rotated.clone(),
            fingerprint_of(&gnupg_rotated),
            "has 2 subkeys",
        ),
    ];
    for (ring, f, why) in &cases {
        refused_whole(ring, f, why);
    }
    // GnuPG's export of the ceremony's shape passes every subkey check.
    let gnupg = fixture("test-archive-keyring.gpg");
    let t = tree();
    let (code, out) = pin(t.path(), &gnupg, &fingerprint_of(&gnupg));
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("says TEST"), "{out}");
    // The same subkey, well made, is pinned (when this tree pins no key yet).
    if already_pinned() {
        return;
    }
    let t = tree();
    let (code, out) = pin(t.path(), &good, &fpr);
    assert_eq!(code, 0, "{out}");
}

const CREATED: u32 = 1_792_108_800; // 2026-10-16, the day before PIN_DATE
const UID: &[u8] = b"x0ne archive key (fixture) <archive@invalid>";

/// The ceremony's primary, its subkey, another key, and the primary's
/// fingerprint.
fn three_keys() -> (KeyPair, KeyPair, KeyPair, String) {
    let primary = KeyPair::from_seed([31; 32], CREATED);
    let sub = KeyPair::from_seed([32; 32], CREATED);
    let other = KeyPair::from_seed([33; 32], CREATED);
    let fpr = primary
        .fingerprint()
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect();
    (primary, sub, other, fpr)
}

/// A subkey binding (0x18) by the primary, made at `created`, with these
/// subpackets (after its issuer and creation time) in each area.
fn binding(
    primary: &KeyPair,
    sub: &KeyPair,
    created: u32,
    hashed: Vec<u8>,
    unhashed: Vec<u8>,
) -> Vec<u8> {
    use x0ne_infer::openpgp::build::{packet, sig_body, Spec};
    let (pf, sf) = (primary.framing(), sub.framing());
    let mut spec = Spec::new(0x18, created);
    spec.hashed = hashed;
    spec.unhashed = unhashed;
    packet(2, &sig_body(primary, &spec, &[&pf, &sf]))
}

/// The subkey's back-signature (0x19), as the subkey makes it.
fn back_signature(primary: &KeyPair, sub: &KeyPair) -> Vec<u8> {
    use x0ne_infer::openpgp::build::{sig_body, Spec};
    sig_body(
        sub,
        &Spec::new(0x19, sub.created),
        &[&primary.framing(), &sub.framing()],
    )
}

fn mpi(b: &[u8]) -> Vec<u8> {
    let b = &b[b.iter().take_while(|&&x| x == 0).count()..];
    let bits = b
        .first()
        .map_or(0, |f| (b.len() - 1) * 8 + 8 - f.leading_zeros() as usize);
    let mut v = u16::try_from(bits).unwrap().to_be_bytes().to_vec();
    v.extend_from_slice(b);
    v
}

/// A back-signature that names the subkey as its issuer and carries the
/// right digest prefix, but whose Ed25519 signature is made by `by`.
fn back_signature_by(by: &KeyPair, primary: &KeyPair, sub: &KeyPair) -> Vec<u8> {
    use ed25519_dalek::Signer as _;
    use sha2::{Digest as _, Sha512};
    let honest = back_signature(primary, sub);
    let hashed = usize::from(u16::from_be_bytes([honest[4], honest[5]]));
    let prefix = &honest[..6 + hashed];
    let d = Sha512::new()
        .chain_update(primary.framing())
        .chain_update(sub.framing())
        .chain_update(prefix)
        .chain_update([4, 0xff])
        .chain_update(u32::try_from(prefix.len()).unwrap().to_be_bytes())
        .finalize();
    // No unhashed subpacket: its length (2 bytes), then the digest prefix.
    assert_eq!(d[..2], honest[6 + hashed + 2..6 + hashed + 4]);
    let s = by.sk.sign(&d[..]).to_bytes();
    let mut v = honest[..6 + hashed + 4].to_vec();
    v.extend(mpi(&s[..32]));
    v.extend(mpi(&s[32..]));
    v
}

/// `ring` with `sig`, a signature packet, right after its primary key.
fn after_primary(ring: &[u8], sig: &[u8]) -> Vec<u8> {
    let (_, at, header, len) = packets(ring)[0];
    [&ring[..at + header + len], sig, &ring[at + header + len..]].concat()
}

fn pin_of(fpr: &str, ring: &[u8]) -> x0ne_infer::archive_key::Pin {
    x0ne_infer::archive_key::Pin {
        primary_fingerprint: Box::leak(fpr.to_string().into_boxed_str()),
        keyring: Box::leak(ring.to_vec().into_boxed_slice()),
    }
}

/// SECURITY: the keyring pinned is the one exported at generation. A change
/// of expiry adds a second binding to the subkey: such a keyring is valid,
/// but not the ceremony's export, and the script refuses it and says which
/// export to pin.
#[test]
fn a_keyring_exported_after_a_change_of_expiry_is_refused() {
    use x0ne_infer::openpgp::build::subpacket;
    let (primary, sub, _, fpr) = three_keys();
    let mut ring = primary_block(&primary, UID, 0);
    ring.extend(subkey_block(&primary, &primary, &sub, 0x02, 0, true));
    let mut hashed = subpacket(27, &[0x02]);
    hashed.extend(subpacket(9, &(2 * 365 * 86_400u32).to_be_bytes()));
    ring.extend(binding(
        &primary,
        &sub,
        CREATED + 3_600,
        hashed,
        subpacket(32, &back_signature(&primary, &sub)),
    ));
    assert!(x0ne_infer::archive_key::pinned(&pin_of(&fpr, &ring)).is_ok());
    refused_whole(&ring, &fpr, "not its one binding");
    refused_whole(&ring, &fpr, "pin the export made at generation");
}

/// SECURITY: the sign flag counts in the hashed area only, where the
/// binding's signature covers it. A binding whose key flags are in its
/// unhashed area binds no signing subkey: the script refuses it, and so
/// does `pinned`.
#[test]
fn a_sign_flag_outside_the_hashed_area_binds_nothing() {
    use x0ne_infer::openpgp::build::subpacket;
    let (primary, sub, _, fpr) = three_keys();
    let mut ring = primary_block(&primary, UID, 0);
    ring.extend(x0ne_infer::openpgp::build::packet(14, &sub.body()));
    let mut unhashed = subpacket(27, &[0x02]);
    unhashed.extend(subpacket(32, &back_signature(&primary, &sub)));
    ring.extend(binding(&primary, &sub, CREATED, Vec::new(), unhashed));
    refused_whole(&ring, &fpr, "not bound for signing");
    let err = x0ne_infer::archive_key::pinned(&pin_of(&fpr, &ring)).unwrap_err();
    assert!(err.contains("no signing subkey"), "{err}");
}

/// SECURITY: before it writes anything, the script runs the Engine's own
/// check (`x0ne-engine-tlog check-archive-key`): every signature packet
/// verified, as in the test the script writes; a release build verifies
/// these three too (`pinned`).
/// A keyring whose shape and digest prefixes are right but whose signatures
/// are not is refused, and nothing is written: a back-signature naming the
/// subkey but made by another key, a binding with one byte of its Ed25519
/// signature changed, a direct-key signature (0x1f) by another key.
#[test]
fn a_keyring_whose_signatures_do_not_verify_is_refused() {
    use x0ne_infer::openpgp::build::{packet, sig_body, subpacket, Spec};
    let (primary, sub, other, fpr) = three_keys();
    let head = primary_block(&primary, UID, 0);
    let good = [
        head.clone(),
        subkey_block(&primary, &primary, &sub, 0x02, 0, true),
    ]
    .concat();
    let forged = [
        head.clone(),
        packet(14, &sub.body()),
        binding(
            &primary,
            &sub,
            CREATED,
            subpacket(27, &[0x02]),
            subpacket(32, &back_signature_by(&other, &primary, &sub)),
        ),
    ]
    .concat();
    let mut damaged = good.clone();
    *damaged.last_mut().unwrap() ^= 1;
    let direct = after_primary(
        &good,
        &packet(
            2,
            &sig_body(&other, &Spec::new(0x1f, CREATED), &[&primary.framing()]),
        ),
    );
    assert!(x0ne_infer::archive_key::pinned(&pin_of(&fpr, &good)).is_ok());
    for (ring, what) in [
        (&forged, "back-signature of subkey"),
        (&damaged, "binding of subkey"),
        (&direct, "direct-key signature"),
    ] {
        refused_whole(ring, &fpr, what);
        refused_whole(ring, &fpr, "does not verify");
        let err = x0ne_infer::archive_key::pinned(&pin_of(&fpr, ring)).unwrap_err();
        assert!(err.contains("does not verify"), "{what}: {err}");
    }
}

/// `ring` with `sig`, a signature packet, after the user IDs and their
/// signatures, before the subkey.
fn before_subkey(ring: &[u8], sig: &[u8]) -> Vec<u8> {
    let (_, at, _, _) = *packets(ring).iter().find(|p| p.0 == 14).expect("a subkey");
    [&ring[..at], sig, &ring[at..]].concat()
}

/// SECURITY: the pin check verifies every signature packet of the keyring and
/// takes none by another key, as the ceremony's export holds. A user ID
/// certification by the primary whose Ed25519 signature is broken, and a
/// certification of the user ID by another key, both of which the run-time
/// reader skips, are refused and nothing is written.
#[test]
fn a_user_id_certification_not_made_by_the_key_is_refused() {
    use x0ne_infer::openpgp::build::{packet, sig_body, uid_framing, Spec};
    let (primary, sub, other, fpr) = three_keys();
    let good = [
        primary_block(&primary, UID, 0),
        subkey_block(&primary, &primary, &sub, 0x02, 0, true),
    ]
    .concat();
    let certification = |by: &KeyPair| {
        packet(
            2,
            &sig_body(
                by,
                &Spec::new(0x10, CREATED),
                &[&primary.framing(), &uid_framing(UID)],
            ),
        )
    };
    let mut broken = certification(&primary);
    *broken.last_mut().unwrap() ^= 1;
    for (sig, why) in [
        (broken, "does not verify"),
        (certification(&other), "another key"),
    ] {
        let ring = before_subkey(&good, &sig);
        // The run-time reader skips it: such a keyring pins in a build.
        assert!(
            x0ne_infer::archive_key::pinned(&pin_of(&fpr, &ring)).is_ok(),
            "{why}"
        );
        refused_whole(&ring, &fpr, why);
        refused_whole(&ring, &fpr, "user ID");
    }
}

/// SECURITY: the keyring written is the keyring checked. The script reads
/// the keyring once and hands the Engine's check a private copy of those
/// bytes: the file replaced after that read (here by the check itself)
/// changes neither what is checked nor what is written. The copy is gone
/// once the script ends.
#[test]
fn the_keyring_checked_is_the_keyring_written() {
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let t = tree();
    let tools = tempfile::tempdir().unwrap();
    let seen = tools.path().join("seen.gpg");
    let check = fake_tlog(
        tools.path(),
        &format!(
            "printf replaced > \"$SWAP\"\ncp -- \"$2\" \"$SEEN\"\n\
             printf %s \"$2\" > \"$SEEN.path\"\n{}",
            verdict(&head(t.path()), &subkey_of(&ring))
        ),
    );
    let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
        cmd.env("X0NE_ENGINE_TLOG", &check)
            .env("SWAP", t.path().join("keyring.gpg"))
            .env("SEEN", &seen);
    });
    assert_eq!(code, 0, "{out}");
    assert_eq!(
        std::fs::read(t.path().join("keyring.gpg")).unwrap(),
        b"replaced"
    );
    assert_eq!(
        std::fs::read(&seen).unwrap(),
        ring,
        "the check read other bytes than the ones the script read"
    );
    assert_eq!(std::fs::read(t.path().join(RING)).unwrap(), ring);
    let copy = PathBuf::from(std::fs::read_to_string(seen.with_extension("gpg.path")).unwrap());
    assert!(!copy.starts_with(t.path()), "{}", copy.display());
    assert!(
        !copy.parent().unwrap().exists(),
        "{}: the private copy outlived the script",
        copy.display()
    );
}

/// SECURITY: the check that clears the keyring is this tree's: the script
/// runs the x0ne-engine-tlog built in the tree, or the build
/// X0NE_ENGINE_TLOG names, never one found on the PATH, and takes only a
/// verdict that names the fingerprint and the date given. A missing binary,
/// one that prints no verdict (`/bin/true`), one whose verdict names
/// another key, and none named (while one that would clear the key waits on
/// the PATH) are each refused, and nothing is written.
#[test]
fn only_a_verdict_of_this_trees_check_clears_the_keyring() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let other = keyring("x0ne archive key (fixture) <archive@invalid>", 8).1;
    for (case, why) in [
        "not an executable file",
        "verdict",
        "verdict",
        "no x0ne-engine-tlog built from this tree",
    ]
    .into_iter()
    .enumerate()
    {
        let t = tree();
        let clears = verdict(&head(t.path()), &subkey_of(&ring));
        let (liar_dir, path_dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        fake_tlog(path_dir.path(), &clears);
        let path = format!(
            "{}:{}",
            path_dir.path().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let named = match case {
            0 => Some(liar_dir.path().join("missing")),
            1 => Some(PathBuf::from("/bin/true")),
            2 => Some(fake_tlog(liar_dir.path(), &clears.replace("$3", &other))),
            _ => None,
        };
        let before = snapshot(t.path());
        let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
            match &named {
                Some(tlog) => cmd.env("X0NE_ENGINE_TLOG", tlog),
                None => cmd.env_remove("X0NE_ENGINE_TLOG"),
            };
            cmd.env("PATH", &path);
        });
        assert_eq!(code, 1, "{why}: {out}");
        assert!(
            out.contains(why) && out.contains("nothing written"),
            "{why}: {out}"
        );
        assert_eq!(snapshot(t.path()), before, "{why}");
    }
}

/// SECURITY: the verdict is about the keyring given, not an echo of the
/// script's arguments. It names the signing subkey the check found live,
/// and the script takes it only if that is the subkey it read in the
/// keyring itself: a verdict right in every other word that names another
/// subkey, or none (zeros), is refused and nothing is written.
#[test]
fn a_verdict_for_another_subkey_is_refused() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let another = subkey_of(&keyring("x0ne archive key (fixture) <archive@invalid>", 8).0);
    assert_ne!(another, subkey_of(&ring));
    for named in [another, "0".repeat(40)] {
        let t = tree();
        let tools = tempfile::tempdir().unwrap();
        let check = fake_tlog(tools.path(), &verdict(&head(t.path()), &named));
        let before = snapshot(t.path());
        let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
            cmd.env("X0NE_ENGINE_TLOG", &check);
        });
        assert_eq!(code, 1, "{named}: {out}");
        assert!(
            out.contains(&format!("signing subkey {named}"))
                && out.contains(&subkey_of(&ring))
                && out.contains("nothing written"),
            "{named}: {out}"
        );
        assert_eq!(snapshot(t.path()), before, "{named}");
    }
    if already_pinned() {
        return;
    }
    // The same stand-in naming the keyring's own subkey clears it.
    let t = tree();
    let tools = tempfile::tempdir().unwrap();
    let check = fake_tlog(tools.path(), &verdict(&head(t.path()), &subkey_of(&ring)));
    let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
        cmd.env("X0NE_ENGINE_TLOG", &check);
    });
    assert_eq!(code, 0, "{out}");
}

/// SECURITY: a name without a directory in X0NE_ENGINE_TLOG is a file of
/// the current directory, never a program looked up on the PATH. With a
/// file of that name in the current directory and another on the PATH, the
/// one that runs is the current directory's: a PATH copy that would clear
/// the key does not, and nothing is written; with none in the current
/// directory, the PATH copy is not run either.
#[test]
fn a_bare_name_never_reaches_the_path() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    const SILENT: &str = "exit 0";
    // (in the current directory, on the PATH, the refusal or none)
    for (here, on_path, why) in [
        (Some(false), true, Some("verdict")),
        (None, true, Some("not an executable file")),
        (Some(true), false, None),
    ] {
        let t = tree();
        let clears = verdict(&head(t.path()), &subkey_of(&ring));
        let body = |clear: bool| if clear { clears.as_str() } else { SILENT };
        let (cwd, path_dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        if let Some(clear) = here {
            fake_tlog(cwd.path(), body(clear));
        }
        fake_tlog(path_dir.path(), body(on_path));
        let path = format!(
            "{}:{}",
            path_dir.path().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let before = snapshot(t.path());
        let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
            cmd.env("X0NE_ENGINE_TLOG", "x0ne-engine-tlog")
                .env("PATH", &path)
                .current_dir(cwd.path());
        });
        let Some(why) = why else {
            if !already_pinned() {
                assert_eq!(code, 0, "{out}");
            }
            continue;
        };
        assert_eq!(code, 1, "{why}: {out}");
        let ran = cwd.path().canonicalize().unwrap().join("x0ne-engine-tlog");
        assert!(
            out.contains(why)
                && out.contains(ran.to_str().unwrap())
                && out.contains("nothing written"),
            "{why}: {out}"
        );
        assert_eq!(snapshot(t.path()), before, "{why}");
    }
}

/// SECURITY: a tree with its own build (target/release/x0ne-engine-tlog)
/// is checked by that build and no other. It runs when X0NE_ENGINE_TLOG
/// names nothing, or names that same file; X0NE_ENGINE_TLOG naming another
/// file, even one that would clear the key while the tree's own would not,
/// is refused, and nothing is written.
#[test]
fn the_trees_own_build_is_the_check_that_runs() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let own_of = |t: &Path, body: &str| {
        let dir = t.join("target/release");
        std::fs::create_dir_all(&dir).unwrap();
        fake_tlog(&dir, body)
    };
    let refused = |t: &Path, named: Option<&Path>, why: &str| {
        let before = snapshot(t);
        let (code, out) = run_pin(t, &ring, &fpr, |cmd| {
            match named {
                Some(tlog) => cmd.env("X0NE_ENGINE_TLOG", tlog),
                None => cmd.env_remove("X0NE_ENGINE_TLOG"),
            };
        });
        assert_eq!(code, 1, "{why}: {out}");
        assert!(
            out.contains(why) && out.contains("nothing written"),
            "{why}: {out}"
        );
        assert_eq!(snapshot(t), before, "{why}");
    };
    // Its own build prints no verdict: it is the one asked, whatever else
    // is named. A build elsewhere that would clear the key is refused as
    // another file; the tree's own, named through a link, is run and its
    // silence refused.
    let t = tree();
    let clears = verdict(&head(t.path()), &subkey_of(&ring));
    let own = own_of(t.path(), "exit 0");
    let tools = tempfile::tempdir().unwrap();
    let elsewhere = fake_tlog(tools.path(), &clears);
    let link = tools.path().join("link");
    std::os::unix::fs::symlink(&own, &link).unwrap();
    refused(t.path(), None, "not the verdict of this tree's check");
    refused(t.path(), Some(&elsewhere), "this tree has its own build");
    refused(
        t.path(),
        Some(&link),
        "not the verdict of this tree's check",
    );
    // Its own build clears the key: another file named is still refused,
    // a copy of the same program included.
    let t = tree();
    let own = own_of(t.path(), &verdict(&head(t.path()), &subkey_of(&ring)));
    let copy = tools.path().join("copy");
    std::fs::copy(&own, &copy).unwrap();
    refused(t.path(), Some(&copy), "this tree has its own build");
    refused(
        t.path(),
        Some(&fake_tlog(tools.path(), "exit 0")),
        "this tree has its own build",
    );
    if already_pinned() {
        return;
    }
    // Named through a link, or not named: the tree's own build pins.
    for through_link in [true, false] {
        let t = tree();
        let own = own_of(t.path(), &verdict(&head(t.path()), &subkey_of(&ring)));
        let link = tools.path().join(format!("link-{through_link}"));
        std::os::unix::fs::symlink(&own, &link).unwrap();
        let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
            if through_link {
                cmd.env("X0NE_ENGINE_TLOG", &link);
            } else {
                cmd.env_remove("X0NE_ENGINE_TLOG");
            }
        });
        assert_eq!(code, 0, "{through_link}: {out}");
    }
}

/// A tree that already pins a key is told so last: every other refusal
/// comes first, so each one is still what a pinned tree gets (and what
/// these tests get, run in a tree after its pin). In a pinned and committed
/// tree, a keyring the Engine's check refuses, a check that names no
/// commit and a changed tracked file are refused for that reason; with
/// nothing else to refuse, the tree already pins a key.
#[test]
fn a_pinned_tree_is_told_so_after_every_other_refusal() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let t = tree();
    if !already_pinned() {
        let (code, out) = pin(t.path(), &ring, &fpr);
        assert_eq!(code, 0, "{out}");
        // Not committed yet: the second run names both states.
        let (code, out) = pin(t.path(), &ring, &fpr);
        assert_eq!(code, 1, "{out}");
        assert!(
            out.contains("differ from HEAD") && out.contains("already pins a key"),
            "{out}"
        );
        std::fs::remove_file(t.path().join("keyring.gpg")).unwrap();
        pinned_tree::commit_all(t.path(), "pinned");
    }
    // (the keyring, the check named, the refusal, whether the pin is said)
    let refused = |ring: &[u8], check: Option<&Path>, why: &str, pinned_said: bool| {
        let before = snapshot(t.path());
        let (code, out) = run_pin(t.path(), ring, &fpr, |cmd| {
            if let Some(check) = check {
                cmd.env("X0NE_ENGINE_TLOG", check);
            }
        });
        assert_eq!(code, 1, "{why}: {out}");
        assert!(
            out.contains(why) && out.contains("nothing written"),
            "{why}: {out}"
        );
        assert_eq!(
            out.contains("already pins a key"),
            pinned_said,
            "{why}: {out}"
        );
        assert!(!out.contains("pin again"), "{why}: {out}");
        assert_eq!(snapshot(t.path()), before, "{why}");
        out
    };
    // The Engine's check refuses a binding whose signature has a byte changed.
    let mut damaged = ring.clone();
    *damaged.last_mut().unwrap() ^= 1;
    refused(&damaged, None, "does not verify", false);
    let tools = tempfile::tempdir().unwrap();
    let unstamped = check_saying(tools.path(), "built without a commit");
    refused(&ring, Some(&unstamped), "names no commit", false);
    let out = refused(&ring, None, "this tree already pins a key", true);
    assert!(!out.contains("differ from HEAD"), "{out}");
    let readme = t.path().join("README.md");
    let text = std::fs::read_to_string(&readme).unwrap();
    std::fs::write(&readme, format!("{text}\nA line HEAD does not have.\n")).unwrap();
    refused(&ring, None, "differ from HEAD", true);
}

/// The script asks git about the tree and writes nothing through it: the
/// index file is byte for byte the one it found, although a tracked file
/// was touched since (git would refresh its recorded times and rewrite the
/// index), whether the pin is refused for a changed file or goes through.
#[test]
fn the_index_of_the_tree_is_not_rewritten() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    for changed in [true, false] {
        if !changed && already_pinned() {
            continue;
        }
        let t = tree();
        let touched = Command::new("touch")
            .args(["-d", "2001-01-01T00:00:00Z"])
            .arg(t.path().join("CHANGELOG.md"))
            .status()
            .expect("touch");
        assert!(touched.success());
        if changed {
            let readme = t.path().join("README.md");
            let text = std::fs::read_to_string(&readme).unwrap();
            std::fs::write(&readme, format!("{text}\nA line HEAD does not have.\n")).unwrap();
        }
        let index = t.path().join(".git/index");
        let before = std::fs::read(&index).unwrap();
        let (code, out) = pin(t.path(), &ring, &fpr);
        assert_eq!(code, i32::from(changed), "{out}");
        assert_eq!(changed, out.contains("differ from HEAD"), "{out}");
        assert!(
            std::fs::read(&index).unwrap() == before,
            "changed {changed}: the script's git calls rewrote .git/index"
        );
    }
}

/// SECURITY: the script asks git about the tree it pins, whatever git
/// variables it inherits. With GIT_DIR naming another repository that holds
/// the same files under another commit, the verdict is the one without it:
/// a check built from this tree's HEAD clears the key, and a check built
/// from the other repository's HEAD is refused, with nothing written.
#[test]
fn an_inherited_git_dir_does_not_change_the_verdict() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let other = tree();
    let other_head = pinned_tree::commit_all(other.path(), "another commit");
    let tools = tempfile::tempdir().unwrap();
    let of_other = check_saying(tools.path(), &format!("built from git {other_head}"));
    let t = tree();
    assert_ne!(head(t.path()), other_head);
    let before = snapshot(t.path());
    let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
        cmd.env("X0NE_ENGINE_TLOG", &of_other)
            .env("GIT_DIR", other.path().join(".git"));
    });
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains(&format!("built from git {other_head}"))
            && out.contains(&head(t.path()))
            && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
    // This tree's own check, with the same variables and an index and a
    // work tree named elsewhere too.
    let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
        cmd.env("GIT_DIR", other.path().join(".git"))
            .env("GIT_WORK_TREE", other.path())
            .env("GIT_INDEX_FILE", other.path().join(".git/index"));
    });
    if already_pinned() {
        assert_eq!(code, 1, "{out}");
        assert!(out.contains("already pins a key"), "{out}");
        assert!(!out.contains("built from git"), "{out}");
    } else {
        assert_eq!(code, 0, "{out}");
    }
    assert_eq!(head(other.path()), other_head);
}

/// SECURITY: a tracked file git was told not to look at (assume-unchanged,
/// skip-worktree) is one `git status` says nothing of. The script reads
/// every tracked file itself: with either mark, a changed file is refused
/// and nothing is written, and a tree whose files are those of HEAD pins.
#[test]
fn a_tracked_file_hidden_from_git_status_is_compared() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let home = tempfile::tempdir().unwrap();
    for mark in ["--assume-unchanged", "--skip-worktree"] {
        let t = tree();
        pinned_tree::git(t.path(), &["update-index", mark, "README.md"]);
        if !already_pinned() {
            let (code, out) = pin(t.path(), &ring, &fpr);
            assert_eq!(code, 0, "{mark}, unchanged: {out}");
        }
        let t = tree();
        pinned_tree::git(t.path(), &["update-index", mark, "README.md"]);
        let readme = t.path().join("README.md");
        let text = std::fs::read_to_string(&readme).unwrap();
        std::fs::write(&readme, format!("{text}\nA line HEAD does not have.\n")).unwrap();
        assert_eq!(status(t.path(), home.path()), "", "{mark}: git sees it");
        let before = snapshot(t.path());
        let (code, out) = pin(t.path(), &ring, &fpr);
        assert_eq!(code, 1, "{mark}: {out}");
        assert!(
            out.contains("differ from HEAD")
                && out.contains("README.md")
                && out.contains("nothing written"),
            "{mark}: {out}"
        );
        assert_eq!(
            out.contains("already pins a key"),
            already_pinned(),
            "{mark}: {out}"
        );
        assert_eq!(snapshot(t.path()), before, "{mark}");
    }
}

/// `git status` of the tracked files of `t`, as a user whose home is `home`.
fn status(t: &Path, home: &Path) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(t)
        .args(["status", "--porcelain", "--untracked-files=no"])
        .env("HOME", home)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .output()
        .expect("git");
    assert!(out.status.success(), "{out:?}");
    String::from_utf8(out.stdout).unwrap()
}

/// README.md of `t` with its first byte changed: the same size.
fn change_a_byte_of_the_readme(t: &Path) {
    let readme = t.join("README.md");
    let mut bytes = std::fs::read(&readme).unwrap();
    bytes[0] = if bytes[0] == b'=' { b'#' } else { b'=' };
    std::fs::write(&readme, bytes).unwrap();
}

/// SECURITY: the tree is compared with HEAD's own commit, not with one git
/// was told to read in its place. A replace ref on HEAD makes `git status`
/// compare the files with another commit, and say nothing of a file that
/// differs from HEAD; and the repository's own configuration can turn
/// replace refs back on for a git told to leave them (core.useReplaceRefs,
/// before git 2.43). A repository that holds a replace ref is refused, with
/// that setting or without, and nothing is written.
#[test]
fn a_replace_ref_on_head_is_refused() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    for set_in_config in [true, false] {
        let t = tree();
        let first = head(t.path());
        let readme = t.path().join("README.md");
        let text = std::fs::read_to_string(&readme).unwrap();
        std::fs::write(&readme, format!("{text}\nA line HEAD does not have.\n")).unwrap();
        let second = pinned_tree::commit_all(t.path(), "a line");
        // HEAD is the first commit again, the files and the index stay those
        // of the second, and git reads the second wherever the first is named.
        pinned_tree::git(t.path(), &["reset", "-q", "--soft", &first]);
        pinned_tree::git(t.path(), &["replace", &first, &second]);
        if set_in_config {
            pinned_tree::git(t.path(), &["config", "core.useReplaceRefs", "true"]);
        }
        assert_eq!(head(t.path()), first);
        let home = tempfile::tempdir().unwrap();
        assert_eq!(status(t.path(), home.path()), "", "git sees a difference");
        let before = snapshot(t.path());
        let (code, out) = pin(t.path(), &ring, &fpr);
        assert_eq!(code, 1, "in config {set_in_config}: {out}");
        assert!(
            out.contains("holds replace refs")
                && out.contains(&format!("refs/replace/{first}"))
                && out.contains("nothing written"),
            "in config {set_in_config}: {out}"
        );
        assert!(!out.contains("already pins a key"), "{out}");
        assert_eq!(snapshot(t.path()), before);
    }
}

/// SECURITY: a file is compared, and written, where its path says. A
/// tracked directory replaced by a symbolic link to a copy of it gives the
/// same bytes under the same names, and the pin would be written through
/// the link; so would the keyring, through a link in place of the
/// directory it goes to. Each is refused, and nothing is written.
#[test]
fn a_link_in_the_path_of_a_file_is_refused() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let elsewhere = tempfile::tempdir().unwrap();
    let copy_of = |dir: &Path, to: &Path| {
        std::fs::create_dir_all(to).unwrap();
        for e in std::fs::read_dir(dir).unwrap() {
            let e = e.unwrap();
            assert!(e.file_type().unwrap().is_file(), "{:?}", e.path());
            std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
        }
    };
    // docs/, a tracked directory two of whose files the pin rewrites.
    let t = tree();
    let docs = t.path().join("docs");
    let copy = elsewhere.path().join("docs");
    copy_of(&docs, &copy);
    std::fs::remove_dir_all(&docs).unwrap();
    std::os::unix::fs::symlink(&copy, &docs).unwrap();
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &ring, &fpr);
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("differ from HEAD")
            && out.contains("docs/cloud.md")
            && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(
        out.contains("already pins a key"),
        already_pinned(),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
    assert!(std::fs::symlink_metadata(&docs).unwrap().is_symlink());
    if already_pinned() {
        return;
    }
    // The keyring's directory, which git does not track before the pin.
    let t = tree();
    let aside = elsewhere.path().join("archive-key");
    std::fs::create_dir(&aside).unwrap();
    std::os::unix::fs::symlink(&aside, t.path().join("x0ne-infer/archive-key")).unwrap();
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &ring, &fpr);
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("x0ne-infer/archive-key is a symbolic link")
            && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
    assert_eq!(std::fs::read_dir(&aside).unwrap().count(), 0);
}

/// SECURITY: each file is written through a new temporary beside it,
/// `<file>.pin-tmp`, which git does not track. A symbolic link planted
/// under that name would take the new text out of the tree, and the
/// rename would put the link in the file's place: a temporary that exists
/// is refused and named, and nothing is written, there or in the tree.
#[test]
fn a_planted_temporary_is_refused() {
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let elsewhere = tempfile::tempdir().unwrap();
    let target = elsewhere.path().join("x");
    let t = tree();
    let planted = t.path().join("docs/cloud.md.pin-tmp");
    std::os::unix::fs::symlink(&target, &planted).unwrap();
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &ring, &fpr);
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

/// scripts/pin-tree.pl loaded by a few lines of perl, `body`, with `args`
/// in @ARGV: its exit code and what it printed. `refuse` exits 1, as in the
/// pin scripts.
fn pin_tree_perl(body: &str, args: &[&Path]) -> (i32, String) {
    pin_tree_perl_after("", body, args)
}

/// `pin_tree_perl`, with `first` compiled before scripts/pin-tree.pl is
/// loaded: what it defines there, pin-tree.pl is compiled against.
fn pin_tree_perl_after(first: &str, body: &str, args: &[&Path]) -> (i32, String) {
    let out = Command::new("perl")
        .arg("-w")
        .arg("-e")
        .arg(format!(
            "use strict; {first} sub refuse {{ print STDERR \"refused: $_[0]\\n\"; exit 1 }} \
             require shift; {body}"
        ))
        .arg(workspace().join("scripts/pin-tree.pl"))
        .args(args)
        .output()
        .expect("perl");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code().unwrap_or(-1), text)
}

/// SECURITY: a file is written where the check saw it. A directory swapped
/// for a symbolic link after the check of the paths, before the write, is
/// looked at again when the file is written: nothing goes through the link.
#[test]
fn a_directory_swapped_after_the_check_takes_no_file() {
    let t = tempfile::tempdir().unwrap();
    let elsewhere = tempfile::tempdir().unwrap();
    let root = t.path().canonicalize().unwrap();
    std::fs::create_dir(root.join("docs")).unwrap();
    pinned_tree::owner_only_dirs(&root);
    pinned_tree::git(&root, &["init", "-q"]);
    std::fs::write(root.join("docs/a.md"), "old\n").unwrap();
    let (code, out) = pin_tree_perl(
        "my ($root, $else) = @ARGV; pin_lock($root); through_no_link($root, 'docs/a.md'); \
         rename \"$root/docs\", \"$root/aside\" or die; symlink $else, \"$root/docs\" or die; \
         write_file($root, 'docs/a.md', \"new\\n\"); print \"written\\n\";",
        &[&root, elsewhere.path()],
    );
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("docs is a symbolic link"), "{out}");
    assert_eq!(std::fs::read_dir(elsewhere.path()).unwrap().count(), 0);
    assert_eq!(
        std::fs::read_to_string(root.join("aside/a.md")).unwrap(),
        "old\n"
    );
}

/// A write that fails leaves no temporary of its own behind, which would
/// stop the next run, and says it removed it; a temporary that is not its
/// own is never removed.
#[test]
fn a_failed_write_leaves_no_temporary() {
    let t = tempfile::tempdir().unwrap();
    let root = t.path().canonicalize().unwrap();
    // The file to replace is a directory with a file in it: the rename fails.
    std::fs::create_dir_all(root.join("d/f")).unwrap();
    pinned_tree::owner_only_dirs(&root);
    pinned_tree::git(&root, &["init", "-q"]);
    std::fs::write(root.join("d/f/kept"), "kept\n").unwrap();
    let (code, out) = pin_tree_perl(
        "my ($root) = @ARGV; pin_lock($root); through_no_link($root, 'd/f'); \
         write_file($root, 'd/f', \"new\\n\"); print \"written\\n\";",
        &[&root],
    );
    assert_ne!(code, 0, "{out}");
    assert!(!out.contains("written\n"), "{out}");
    assert!(
        out.contains("removed") && out.contains("d/f.pin-tmp"),
        "{out}"
    );
    assert!(
        std::fs::symlink_metadata(root.join("d/f.pin-tmp")).is_err(),
        "the temporary is left: {out}"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("d/f/kept")).unwrap(),
        "kept\n"
    );

    // The same failure, and the temporary is another file by then (the
    // rename is replaced by one that puts a foreign file under its name and
    // fails): that file is not this run's, it is left and named.
    std::fs::write(root.join("foreign"), "foreign\n").unwrap();
    let (code, out) = pin_tree_perl_after(
        "BEGIN { *CORE::GLOBAL::rename = sub { \
             CORE::rename(\"$ARGV[0]/foreign\", $_[0]) or die \"plant: $!\"; \
             $! = 18; return 0 } }",
        "my ($root) = @ARGV; pin_lock($root); through_no_link($root, 'd/f'); \
         write_file($root, 'd/f', \"new\\n\"); print \"written\\n\";",
        &[&root],
    );
    assert_ne!(code, 0, "{out}");
    assert!(!out.contains("written\n"), "{out}");
    assert!(!out.contains("removed"), "{out}");
    assert!(
        out.contains("d/f.pin-tmp") && out.contains("is no longer the file this run made"),
        "{out}"
    );
    assert_eq!(
        std::fs::read_to_string(root.join("d/f.pin-tmp")).unwrap(),
        "foreign\n",
        "{out}"
    );
}

/// SECURITY: the lock of a pin run is a file in the tree's git directory:
/// that directory is held to the rule of the directories written in. One
/// that group or others can write to is refused and named before the lock
/// is opened: whoever can write there can take the lock file away and let
/// two runs through.
#[test]
fn a_git_directory_others_can_write_to_is_refused() {
    use std::os::unix::fs::PermissionsExt as _;
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    for mode in [0o775, 0o757] {
        let t = tree();
        let git = t.path().join(".git");
        std::fs::set_permissions(&git, std::fs::Permissions::from_mode(mode)).unwrap();
        let before = snapshot(t.path());
        let (code, out) = pin(t.path(), &ring, &fpr);
        assert_eq!(code, 1, "{mode:o}: {out}");
        assert!(
            out.contains("writable by group or others")
                && out.contains(&format!("{} (mode 0{mode:o})", git.display()))
                && out.contains("nothing written"),
            "{mode:o}: {out}"
        );
        assert!(
            !git.join("pin.lock").exists(),
            "{mode:o}: the lock was opened"
        );
        assert_eq!(snapshot(t.path()), before, "{mode:o}");
    }
}

/// SECURITY: a file the script writes can be changed by its owner alone,
/// whatever the umask of the shell that runs it: under a umask of 002 a new
/// file is 0644, not 0664, and so is a file replaced.
#[test]
fn files_written_are_closed_to_group_and_others_whatever_the_umask() {
    use std::os::unix::fs::PermissionsExt as _;
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let t = tree();
    let file = t.path().join("keyring.gpg");
    std::fs::write(&file, &ring).unwrap();
    let tools = tempfile::tempdir().unwrap();
    let check = pinned_tree::check_built_from(tools.path(), TLOG, &head(t.path()));
    let out = Command::new("bash")
        .arg("-c")
        .arg("umask 002; exec bash \"$@\"")
        .arg("bash")
        .arg(t.path().join("scripts/pin-archive-key.sh"))
        .arg(&file)
        .arg(&fpr)
        .env("PIN_DATE", "2026-10-17")
        .env("X0NE_ENGINE_TLOG", check)
        .env_remove("ALLOW_REHEARSAL_KEY")
        .output()
        .expect("bash");
    assert!(out.status.success(), "{out:?}");
    for rel in [RING, "README.md", "docs/cloud.md"] {
        let mode = std::fs::metadata(t.path().join(rel))
            .unwrap()
            .permissions()
            .mode()
            & 0o7777;
        assert_eq!(mode, 0o644, "{rel}: {mode:o}");
    }
    let dir = std::fs::metadata(t.path().join("x0ne-infer/archive-key")).unwrap();
    assert_eq!(dir.permissions().mode() & 0o7777, 0o755);
}

/// SECURITY: a file the script reads and rewrites is one its owner alone
/// can change: one that its group or others can write to is refused, each
/// named with its mode in one refusal that gives the command closing them,
/// and nothing is written. Closed, the same tree pins.
#[test]
fn a_file_others_can_write_to_is_refused() {
    use std::os::unix::fs::PermissionsExt as _;
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let t = tree();
    let before = snapshot(t.path());
    let open = [("README.md", 0o664), ("docs/cloud.md", 0o646)];
    for (rel, mode) in open {
        std::fs::set_permissions(t.path().join(rel), std::fs::Permissions::from_mode(mode))
            .unwrap();
    }
    let (code, out) = pin(t.path(), &ring, &fpr);
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("2 files this pin reads are writable by group or others")
            && out.contains("README.md (mode 0664)")
            && out.contains("docs/cloud.md (mode 0646)")
            && out.contains("chmod go-w -- 'README.md' 'docs/cloud.md'")
            && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
    for (rel, _) in open {
        std::fs::set_permissions(t.path().join(rel), std::fs::Permissions::from_mode(0o644))
            .unwrap();
    }
    let (code, out) = pin(t.path(), &ring, &fpr);
    assert_eq!(code, 0, "{out}");
}

/// SECURITY: a file is read once. The bytes compared with HEAD are the
/// bytes the script edits: a file changed on disk after it was read is not
/// read again, and a file not read before the comparison is refused after
/// it, since the comparison did not cover the bytes it would give.
#[test]
fn a_file_is_read_once_for_its_comparison_and_its_rewriting() {
    let t = tempfile::tempdir().unwrap();
    let root = t.path().canonicalize().unwrap();
    std::fs::create_dir_all(root.join("d")).unwrap();
    std::fs::write(root.join("d/f"), "of HEAD\n").unwrap();
    std::fs::write(root.join("d/g"), "of HEAD too\n").unwrap();
    pinned_tree::owner_only_dirs(&root);
    let head = pinned_tree::commit_all(&root, "tree");
    let head = Path::new(&head);
    let body = "my ($root, $head) = @ARGV; pin_lock($root, 'd/f'); \
         read_once($root, 'd/f', 1); \
         open(my $h, '>', \"$root/d/f\") or die; print $h \"foreign\\n\"; close $h; \
         my $bytes = read_once($root, 'd/f'); \
         tree_is_head($root, 'a build', $head, undef); \
         print \"compared, and edits: $bytes\"; \
         read_once($root, 'd/g'); print \"read late\\n\";";
    // The file changed on disk since it was read: the bytes read are those
    // of HEAD, the comparison passes on them, and they are what is edited.
    let (code, out) = pin_tree_perl(body, &[&root, head]);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("compared, and edits: of HEAD\n"), "{out}");
    assert!(
        out.contains("refused: d/g: asked for after the tree was compared with HEAD")
            && !out.contains("read late"),
        "{out}"
    );
    // The change made before the file is read is what the comparison sees.
    let (code, out) = pin_tree_perl(
        "my ($root, $head) = @ARGV; pin_lock($root, 'd/f'); read_once($root, 'd/f', 1); \
         tree_is_head($root, 'a build', $head, undef); print \"compared\\n\";",
        &[&root, head],
    );
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("tracked files of this tree differ from HEAD") && !out.contains("compared\n"),
        "{out}"
    );
}

/// A run that cannot make one of its temporaries writes nothing: with the
/// directory of archive_key.rs read-only, the temporaries made before it,
/// the keyring's and its new directory among them, are removed, the run
/// fails and the tree is as it was, byte for byte; with the directory
/// writable again, the same run pins. As root no directory is read-only,
/// and the test is skipped.
#[test]
fn a_pin_that_cannot_write_one_file_writes_none() {
    use std::os::unix::fs::PermissionsExt as _;
    if already_pinned() {
        return;
    }
    // SAFETY: geteuid has no preconditions.
    if unsafe { libc::geteuid() } == 0 {
        eprintln!("skipped: root writes in a read-only directory");
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let t = tree();
    let before = snapshot(t.path());
    let src = t.path().join("x0ne-infer/src");
    std::fs::set_permissions(&src, std::fs::Permissions::from_mode(0o555)).unwrap();
    let (code, out) = pin(t.path(), &ring, &fpr);
    std::fs::set_permissions(&src, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("archive_key.rs.pin-tmp") && out.contains("stopped: no file was changed"),
        "{out}"
    );
    assert!(!out.contains("pinned: "), "{out}");
    assert_eq!(snapshot(t.path()), before, "{out}");
    assert!(!t.path().join("x0ne-infer/archive-key").exists(), "{out}");
    // keyring.gpg, the file given to pin, is the one file git does not track.
    assert_eq!(
        pinned_tree::git(t.path(), &["status", "--porcelain"]),
        "?? keyring.gpg",
        "{out}"
    );
    let (code, out) = pin(t.path(), &ring, &fpr);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains(&format!("pinned: {RING}")), "{out}");
}

/// The tests' git starts no maintenance in the background. From git 2.55, the
/// maintenance a commit starts holds `.git/objects/maintenance.lock` for a
/// moment after the commit returns, so a walk of the tree just after it can
/// list the lock and find it gone: `owner_only_dirs` failed that way on
/// git 2.56.1 (2026-12-02).
#[test]
fn the_tests_git_starts_no_maintenance_in_the_background() {
    let t = tempfile::tempdir().unwrap();
    pinned_tree::git(t.path(), &["init", "-q"]);
    assert_eq!(
        pinned_tree::git(t.path(), &["config", "--get", "maintenance.auto"]),
        "false"
    );
    assert_eq!(
        pinned_tree::git(t.path(), &["config", "--get", "gc.auto"]),
        "0"
    );
}

/// A tree for the tests of write_files: `d/a` and `d/c` tracked and
/// committed, closed to group and others.
fn tree_of_two_tracked_files() -> (tempfile::TempDir, PathBuf) {
    let t = tempfile::tempdir().unwrap();
    let root = t.path().canonicalize().unwrap();
    std::fs::create_dir_all(root.join("d")).unwrap();
    for f in ["a", "c"] {
        std::fs::write(root.join("d").join(f), "old\n").unwrap();
    }
    pinned_tree::git(&root, &["init", "-q"]);
    pinned_tree::git(&root, &["add", "d/a", "d/c"]);
    pinned_tree::git(&root, &["commit", "-q", "-m", "two files"]);
    pinned_tree::owner_only_dirs(&root);
    (t, root)
}

/// The commands a run printed to put the tree at `root` back, run by sh in
/// `root`: then git sees no change and no temporary is left.
fn undo_as_printed(root: &Path, out: &str) {
    let said = format!("To have the tree as it was, in {}: ", root.display());
    let line = out
        .lines()
        .find_map(|l| l.split_once(said.as_str()).map(|(_, c)| c))
        .unwrap_or_else(|| panic!("no commands to put the tree back: {out}"));
    let ran = Command::new("sh")
        .arg("-c")
        .arg(line)
        .current_dir(root)
        .output()
        .expect("sh");
    assert!(
        ran.status.success(),
        "{line}: {}",
        String::from_utf8_lossy(&ran.stderr)
    );
    assert_eq!(
        pinned_tree::git(root, &["status", "--porcelain", "--untracked-files=all"]),
        "",
        "{line}"
    );
    assert_eq!(std::fs::read_to_string(root.join("d/a")).unwrap(), "old\n");
    assert_eq!(std::fs::read_to_string(root.join("d/c")).unwrap(), "old\n");
}

/// A rename that fails after another was made cannot be undone by the
/// run: it stops, names the files already replaced, and gives the commands
/// that put the tree back, a checkout of the tracked ones and the removal
/// of the new ones, joined for one shell, which do put it back; the
/// temporaries not renamed are removed.
#[test]
fn a_rename_that_fails_midway_names_what_was_replaced_and_how_to_restore() {
    let (_t, root) = tree_of_two_tracked_files();
    let (code, out) = pin_tree_perl_after(
        "my $renames; BEGIN { *CORE::GLOBAL::rename = sub { \
             return CORE::rename($_[0], $_[1]) if ++$renames < 3; $! = 18; return 0 } }",
        "my ($root) = @ARGV; pin_lock($root); through_no_link($root, $_) for 'd/a', 'd/b', 'd/c'; \
         write_files($root, ['d/a', \"new\\n\"], ['d/b', \"new\\n\"], ['d/c', \"new\\n\"]); \
         print \"written\\n\";",
        &[&root],
    );
    assert_eq!(code, 1, "{out}");
    assert!(!out.contains("written\n"), "{out}");
    assert!(
        out.contains("stopped: d/a, d/b already replaced, the rest not")
            && out.contains("git checkout -- 'd/a' && rm -- 'd/b'"),
        "{out}"
    );
    assert_eq!(
        out.matches("To have the tree as it was").count(),
        1,
        "{out}"
    );
    assert!(
        out.contains("removed its temporary") && out.contains("d/c.pin-tmp"),
        "{out}"
    );
    assert_eq!(std::fs::read_to_string(root.join("d/a")).unwrap(), "new\n");
    assert_eq!(std::fs::read_to_string(root.join("d/b")).unwrap(), "new\n");
    assert_eq!(std::fs::read_to_string(root.join("d/c")).unwrap(), "old\n");
    assert!(std::fs::symlink_metadata(root.join("d/c.pin-tmp")).is_err());
    undo_as_printed(&root, &out);
    assert!(std::fs::symlink_metadata(root.join("d/b")).is_err());
}

/// A signal while the temporaries are written stops the run with the tree
/// as it was: every temporary made is removed, and so is the directory the
/// run made for a new file.
#[test]
fn a_signal_before_the_first_rename_leaves_the_tree_as_it_was() {
    let (_t, root) = tree_of_two_tracked_files();
    let (code, out) = pin_tree_perl_after(
        "my $modes; BEGIN { *CORE::GLOBAL::chmod = sub { \
             kill 'TERM', $$ if ++$modes == 2; CORE::chmod(@_) } }",
        "my ($root) = @ARGV; pin_lock($root); make_dir($root, 'n'); \
         through_no_link($root, $_) for 'd/a', 'n/b', 'd/c'; \
         write_files($root, ['d/a', \"new\\n\"], ['n/b', \"new\\n\"], ['d/c', \"new\\n\"]); \
         print \"written\\n\";",
        &[&root],
    );
    assert_eq!(code, 130, "{out}");
    assert!(!out.contains("written\n"), "{out}");
    assert!(
        out.contains("pin: removed the directory n it made"),
        "{out}"
    );
    assert!(!out.contains("To have the tree as it was"), "{out}");
    assert!(std::fs::symlink_metadata(root.join("n")).is_err(), "{out}");
    assert_eq!(
        pinned_tree::git(&root, &["status", "--porcelain", "--untracked-files=all"]),
        "",
        "{out}"
    );
}

/// A signal while the files are renamed is held until the last rename:
/// the tree is then pinned whole, never in part, and the run stops, says
/// so, and gives the commands that put the tree back, which do.
#[test]
fn a_signal_during_the_renames_waits_for_the_last_one() {
    let (_t, root) = tree_of_two_tracked_files();
    let (code, out) = pin_tree_perl_after(
        "my $renames; BEGIN { *CORE::GLOBAL::rename = sub { \
             kill 'TERM', $$ if ++$renames == 1; CORE::rename($_[0], $_[1]) } }",
        "my ($root) = @ARGV; pin_lock($root); make_dir($root, 'n'); \
         through_no_link($root, $_) for 'd/a', 'n/b', 'd/c'; \
         write_files($root, ['d/a', \"new\\n\"], ['n/b', \"new\\n\"], ['d/c', \"new\\n\"]); \
         print \"written\\n\";",
        &[&root],
    );
    assert_eq!(code, 130, "{out}");
    assert!(!out.contains("written\n"), "{out}");
    for f in ["d/a", "n/b", "d/c"] {
        assert_eq!(
            std::fs::read_to_string(root.join(f)).unwrap(),
            "new\n",
            "{f}: {out}"
        );
    }
    assert!(
        out.contains("pin: stopped by SIGTERM after every file was replaced (d/a, n/b, d/c)")
            && out.contains("git checkout -- 'd/a' 'd/c' && rm -- 'n/b' && rmdir -- 'n'"),
        "{out}"
    );
    undo_as_printed(&root, &out);
    assert!(std::fs::symlink_metadata(root.join("n")).is_err());
}

/// The temporaries left under `root/d` and `root/n`, by name.
fn temporaries_in(root: &Path) -> Vec<String> {
    let mut left = Vec::new();
    for d in ["d", "n"] {
        let Ok(entries) = std::fs::read_dir(root.join(d)) else {
            continue;
        };
        for e in entries {
            let name = e.unwrap().file_name().to_string_lossy().into_owned();
            if name.ends_with(".pin-tmp") {
                left.push(format!("{d}/{name}"));
            }
        }
    }
    left
}

/// A signal that comes as a directory is made, before the run has noted
/// it, is held until it is noted: the run stops and removes it.
#[test]
fn a_signal_as_a_directory_is_made_leaves_no_directory() {
    let (_t, root) = tree_of_two_tracked_files();
    let (code, out) = pin_tree_perl_after(
        "BEGIN { *CORE::GLOBAL::mkdir = sub { \
             my $made = CORE::mkdir($_[0], $_[1]); kill 'TERM', $$ if $_[0] =~ m{/n\\z}; $made } }",
        "my ($root) = @ARGV; pin_lock($root); make_dir($root, 'n'); print \"after make_dir\\n\";",
        &[&root],
    );
    assert_eq!(code, 130, "{out}");
    assert!(!out.contains("after make_dir"), "{out}");
    assert!(
        out.contains("pin: removed the directory n it made"),
        "{out}"
    );
    assert!(std::fs::symlink_metadata(root.join("n")).is_err(), "{out}");
    assert_eq!(
        pinned_tree::git(&root, &["status", "--porcelain", "--untracked-files=all"]),
        "",
        "{out}"
    );
}

/// A signal that comes as a temporary is made, before the run has noted
/// it, is held until it is noted: the run stops and removes every
/// temporary, and then the directory it made for one of them.
#[test]
fn a_signal_as_a_temporary_is_made_leaves_no_temporary() {
    let (_t, root) = tree_of_two_tracked_files();
    let (code, out) = pin_tree_perl_after(
        "my $opens; BEGIN { *CORE::GLOBAL::sysopen = sub (*$$;$) { \
             my $made = @_ > 3 ? CORE::sysopen($_[0], $_[1], $_[2], $_[3]) : CORE::sysopen($_[0], $_[1], $_[2]); \
             kill 'TERM', $$ if $_[1] =~ /\\.pin-tmp\\z/ && ++$opens == 2; $made } }",
        "my ($root) = @ARGV; pin_lock($root); make_dir($root, 'n'); \
         through_no_link($root, $_) for 'd/a', 'n/b', 'd/c'; \
         write_files($root, ['d/a', \"new\\n\"], ['n/b', \"new\\n\"], ['d/c', \"new\\n\"]); \
         print \"written\\n\";",
        &[&root],
    );
    assert_eq!(code, 130, "{out}");
    assert!(!out.contains("written\n"), "{out}");
    assert_eq!(
        out.matches("pin: removed its temporary").count(),
        2,
        "{out}"
    );
    assert!(
        out.contains("pin: removed the directory n it made"),
        "{out}"
    );
    assert_eq!(temporaries_in(&root), Vec::<String>::new(), "{out}");
    assert!(std::fs::symlink_metadata(root.join("n")).is_err(), "{out}");
    assert_eq!(
        pinned_tree::git(&root, &["status", "--porcelain", "--untracked-files=all"]),
        "",
        "{out}"
    );
}

/// A directory the run made, moved away and replaced by another under its
/// name before the run stops, is not the one it made: the run names it and
/// leaves it, and leaves the one it made where it was moved.
#[test]
fn a_directory_made_then_replaced_is_left() {
    let (_t, root) = tree_of_two_tracked_files();
    let (code, out) = pin_tree_perl(
        "my ($root) = @ARGV; pin_lock($root); make_dir($root, 'n'); \
         rename \"$root/n\", \"$root/n-moved\" or die \"move: $!\"; \
         mkdir \"$root/n\", 0755 or die \"mkdir: $!\"; exit 1;",
        &[&root],
    );
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("pin: n is no longer the directory this run made (another file has its name): left as it is"),
        "{out}"
    );
    assert!(
        std::fs::symlink_metadata(root.join("n")).unwrap().is_dir(),
        "{out}"
    );
    assert!(
        std::fs::symlink_metadata(root.join("n-moved"))
            .unwrap()
            .is_dir(),
        "{out}"
    );
}

/// A directory the run made in a tree moved away, when the directory the
/// run holds can no longer be entered, is left there and named: the run
/// never removes, by the old path, the directory of that name in the tree
/// that took it. The entry is refused by an override of chdir, whoever
/// runs the test (root would enter a directory of mode 0).
#[test]
fn a_directory_made_in_a_tree_moved_away_is_never_removed_by_its_old_path() {
    let t = tempfile::tempdir().unwrap();
    let outer = t.path().canonicalize().unwrap();
    let root = outer.join("tree");
    std::fs::create_dir_all(root.join("d")).unwrap();
    pinned_tree::owner_only_dirs(&outer);
    pinned_tree::git(&root, &["init", "-q"]);
    let aside = outer.join("aside");
    let (code, out) = pin_tree_perl_after(
        "our $NO_ENTRY; BEGIN { *CORE::GLOBAL::chdir = sub (;$) { \
             if ($NO_ENTRY) { $! = 13; return 0 } @_ ? CORE::chdir($_[0]) : CORE::chdir() } }",
        "my ($root, $aside) = @ARGV; pin_lock($root); make_dir($root, 'n'); \
         rename $root, $aside or die \"move: $!\"; mkdir $root, 0755 or die \"mkdir: $!\"; \
         mkdir \"$root/n\", 0755 or die \"mkdir: $!\"; $NO_ENTRY = 1; exit 1;",
        &[&root, &aside],
    );
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("pin: the directory n it made is left: the directory this run holds cannot be entered: Permission denied"),
        "{out}"
    );
    assert!(
        std::fs::symlink_metadata(root.join("n")).unwrap().is_dir(),
        "the directory n of the tree now at the path is removed: {out}"
    );
    assert!(
        std::fs::symlink_metadata(aside.join("n")).unwrap().is_dir(),
        "{out}"
    );
}

/// A second signal while the run removes what it made, after a first one
/// stopped it, does not cut that short: every temporary and the directory
/// it made are removed.
#[test]
fn a_second_signal_does_not_cut_short_the_removal() {
    let (_t, root) = tree_of_two_tracked_files();
    let (code, out) = pin_tree_perl_after(
        "my ($modes, $drops); BEGIN { \
             *CORE::GLOBAL::chmod = sub { kill 'TERM', $$ if ++$modes == 2; CORE::chmod(@_) }; \
             *CORE::GLOBAL::unlink = sub { kill 'TERM', $$ if grep(/\\.pin-tmp\\z/, @_) && !$drops++; \
                 CORE::unlink(@_) } }",
        "my ($root) = @ARGV; pin_lock($root); make_dir($root, 'n'); \
         through_no_link($root, $_) for 'd/a', 'n/b', 'd/c'; \
         write_files($root, ['d/a', \"new\\n\"], ['n/b', \"new\\n\"], ['d/c', \"new\\n\"]); \
         print \"written\\n\";",
        &[&root],
    );
    assert_eq!(code, 130, "{out}");
    assert_eq!(
        out.matches("pin: removed its temporary").count(),
        2,
        "{out}"
    );
    assert!(
        out.contains("pin: removed the directory n it made"),
        "{out}"
    );
    assert_eq!(temporaries_in(&root), Vec::<String>::new(), "{out}");
    assert!(std::fs::symlink_metadata(root.join("n")).is_err(), "{out}");
    assert_eq!(
        pinned_tree::git(&root, &["status", "--porcelain", "--untracked-files=all"]),
        "",
        "{out}"
    );
}

/// A signal while the run removes what it made after a failure does not
/// cut that short either: every temporary and the directory it made are
/// removed, and the run ends as the failure ends it (exit 1).
#[test]
fn a_signal_does_not_cut_short_the_removal_after_a_failure() {
    let (_t, root) = tree_of_two_tracked_files();
    let (code, out) = pin_tree_perl_after(
        "my ($modes, $drops); BEGIN { \
             *CORE::GLOBAL::chmod = sub { if (++$modes == 2) { $! = 1; return 0 } CORE::chmod(@_) }; \
             *CORE::GLOBAL::unlink = sub { kill 'TERM', $$ if grep(/\\.pin-tmp\\z/, @_) && !$drops++; \
                 CORE::unlink(@_) } }",
        "my ($root) = @ARGV; pin_lock($root); make_dir($root, 'n'); \
         through_no_link($root, $_) for 'd/a', 'n/b', 'd/c'; \
         write_files($root, ['d/a', \"new\\n\"], ['n/b', \"new\\n\"], ['d/c', \"new\\n\"]); \
         print \"written\\n\";",
        &[&root],
    );
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("chmod") && out.contains("stopped: no file was changed"),
        "{out}"
    );
    assert_eq!(
        out.matches("pin: removed its temporary").count(),
        2,
        "{out}"
    );
    assert!(
        out.contains("pin: removed the directory n it made"),
        "{out}"
    );
    assert_eq!(temporaries_in(&root), Vec::<String>::new(), "{out}");
    assert!(std::fs::symlink_metadata(root.join("n")).is_err(), "{out}");
    assert_eq!(
        pinned_tree::git(&root, &["status", "--porcelain", "--untracked-files=all"]),
        "",
        "{out}"
    );
}

/// An exit that is not a stop of the run (a refusal of the caller, a die)
/// leaves the removal to the END blocks, where perl no longer runs the
/// handlers of the signals (<https://github.com/Perl/perl5/issues/15485>):
/// a signal there does not cut the removal short either, and the run ends
/// with its own status.
#[test]
fn a_signal_in_the_end_blocks_does_not_cut_short_the_removal() {
    let (_t, root) = tree_of_two_tracked_files();
    let (code, out) = pin_tree_perl_after(
        "BEGIN { *CORE::GLOBAL::rmdir = sub { kill 'TERM', $$; CORE::rmdir($_[0]) } }",
        "my ($root) = @ARGV; pin_lock($root); make_dir($root, 'n'); make_dir($root, 'm'); exit 1;",
        &[&root],
    );
    assert_eq!(code, 1, "{out}");
    for d in ["n", "m"] {
        assert!(
            out.contains(&format!("pin: removed the directory {d} it made")),
            "{d}: {out}"
        );
        assert!(
            std::fs::symlink_metadata(root.join(d)).is_err(),
            "{d}: {out}"
        );
    }
}

/// A signal perl has taken, but not yet handed to its handler, when the
/// run blocks the signals to clean up, is held as the others: the removal
/// is not cut short, and the run ends as the failure ends it.
#[test]
fn a_signal_taken_as_the_run_blocks_the_signals_is_held() {
    let (_t, root) = tree_of_two_tracked_files();
    let (code, out) = pin_tree_perl_after(
        "my ($modes, $blocks); BEGIN { \
             *CORE::GLOBAL::chmod = sub { if (++$modes == 2) { $! = 1; return 0 } CORE::chmod(@_) }; \
             require POSIX; my $block = \\&POSIX::sigprocmask; no warnings 'redefine'; \
             *POSIX::sigprocmask = sub { kill 'TERM', $$ unless $blocks++; $block->(@_) } }",
        "my ($root) = @ARGV; pin_lock($root); make_dir($root, 'n'); \
         through_no_link($root, $_) for 'd/a', 'n/b', 'd/c'; \
         write_files($root, ['d/a', \"new\\n\"], ['n/b', \"new\\n\"], ['d/c', \"new\\n\"]); \
         print \"written\\n\";",
        &[&root],
    );
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("stopped: no file was changed"), "{out}");
    assert_eq!(
        out.matches("pin: removed its temporary").count(),
        2,
        "{out}"
    );
    assert!(
        out.contains("pin: removed the directory n it made"),
        "{out}"
    );
    assert_eq!(temporaries_in(&root), Vec::<String>::new(), "{out}");
    assert!(std::fs::symlink_metadata(root.join("n")).is_err(), "{out}");
}

/// SECURITY: the files are written in directories only the user running
/// the script can change: one that its group or others can write to is
/// refused and named, and nothing is written.
#[test]
fn a_directory_others_can_write_to_is_refused() {
    use std::os::unix::fs::PermissionsExt as _;
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    for mode in [0o775, 0o757] {
        let t = tree();
        let docs = t.path().join("docs");
        std::fs::set_permissions(&docs, std::fs::Permissions::from_mode(mode)).unwrap();
        let before = snapshot(t.path());
        let (code, out) = pin(t.path(), &ring, &fpr);
        assert_eq!(code, 1, "{mode:o}: {out}");
        assert!(
            out.contains("writable by group or others")
                && out.contains(&format!("{} (mode 0{mode:o})", docs.display()))
                && out.contains("nothing written"),
            "{mode:o}: {out}"
        );
        assert_eq!(snapshot(t.path()), before, "{mode:o}");
    }
}

/// SECURITY: one pin at a time. A second run of the script on the tree
/// while the first is at work is refused at its start and writes nothing;
/// the first one pins. The second is started by the stand-in for the
/// first's check, which runs in the middle of it.
#[test]
fn two_pins_at_once_are_one_pin() {
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let t = tree();
    let tools = tempfile::tempdir().unwrap();
    let real = tools.path().join("real");
    std::fs::create_dir(&real).unwrap();
    let check = pinned_tree::check_built_from(&real, TLOG, &head(t.path()));
    let said = tools.path().join("second.out");
    let second = fake_tlog(
        tools.path(),
        &format!(
            "if [ -z \"$SECOND\" ]; then\n  SECOND=1 bash '{script}' '{ring}' {fpr} > '{said}' 2>&1\n  \
             echo \"exit $?\" >> '{said}'\nfi\nexec '{check}' \"$@\"",
            script = t.path().join("scripts/pin-archive-key.sh").display(),
            ring = t.path().join("keyring.gpg").display(),
            said = said.display(),
            check = check.display(),
        ),
    );
    let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
        cmd.env("X0NE_ENGINE_TLOG", &second).env_remove("SECOND");
    });
    let said = std::fs::read_to_string(&said).unwrap();
    assert!(
        said.contains("another pin run")
            && said.contains("nothing written")
            && said.ends_with("exit 1\n"),
        "the second run: {said}"
    );
    assert_eq!(code, 0, "the first run: {out}");
    assert!(t.path().join(RING).is_file());
}

/// A copy of `tree()` at `<dir>/<name>/tree`, with its commit: a clone
/// under a directory of its own, which a test can rename or open to others.
fn tree_under(dir: &Path, name: &str) -> PathBuf {
    let t = tree();
    let to = dir.join(name);
    std::fs::create_dir(&to).unwrap();
    pinned_tree::owner_only_dirs(&to);
    let ok = Command::new("cp")
        .arg("-a")
        .arg(t.path())
        .arg(to.join("tree"))
        .status()
        .unwrap();
    assert!(ok.success());
    to.join("tree")
}

/// SECURITY: the pin lands in the tree that was checked. A directory above
/// the tree swapped, in the middle of the run, for a link to a directory
/// that holds another clone of the same commit, or for that directory
/// itself (no link on the way, every directory as the rule wants it): the
/// run sees that the path no longer leads to the directory it holds,
/// stops, and neither clone is written. The swap is made by the stand-in
/// for the Engine's check.
#[test]
fn a_directory_above_the_tree_swapped_in_the_run_takes_no_pin() {
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    for by_link in [true, false] {
        let outer = tempfile::tempdir().unwrap();
        let outer_path = outer.path().canonicalize().unwrap();
        let first = tree_under(&outer_path, "job");
        let second = tree_under(&outer_path, "other");
        std::fs::write(second.join("keyring.gpg"), &ring).unwrap();
        let tools = tempfile::tempdir().unwrap();
        let real = tools.path().join("real");
        std::fs::create_dir(&real).unwrap();
        let check = pinned_tree::check_built_from(&real, TLOG, &head(&first));
        let swap = fake_tlog(
            tools.path(),
            &format!(
                "out=$('{check}' \"$@\") || exit $?\nmv '{job}' '{aside}' && {put} '{other}' '{job}' || exit 9\n\
                 printf '%s\\n' \"$out\"",
                check = check.display(),
                put = if by_link { "ln -s" } else { "mv" },
                job = outer_path.join("job").display(),
                aside = outer_path.join("aside").display(),
                other = outer_path.join("other").display(),
            ),
        );
        let before = snapshot(&second);
        let (code, out) = run_pin(&first, &ring, &fpr, |cmd| {
            cmd.env("X0NE_ENGINE_TLOG", &swap);
        });
        assert!(
            outer_path.join("aside/tree").is_dir(),
            "no swap was made: {out}"
        );
        assert_eq!(code, 1, "{out}");
        if by_link {
            assert!(
                out.contains("is no longer the directory this run holds")
                    || out.contains("is a symbolic link"),
                "{out}"
            );
        } else {
            // Only the look at the directory held tells the two clones apart.
            assert!(
                out.contains("is no longer the directory this run holds"),
                "{out}"
            );
        }
        assert!(out.contains("nothing written"), "{out}");
        assert_eq!(
            snapshot(&outer_path.join("job/tree")),
            before,
            "the other clone is pinned: {out}"
        );
        assert_eq!(snapshot(&outer_path.join("aside/tree")), before, "{out}");
    }
}

/// One refusal names every directory to close, with the one command that
/// closes them: the directory above the tree, the tree, its git directory
/// and the directories of the files a pin writes, all left writable by
/// their group as a clone made under a umask of 002 is. Nothing is
/// written; the command run as printed, the same pin passes.
#[test]
fn every_directory_to_close_is_named_in_one_refusal_with_its_command() {
    use std::os::unix::fs::PermissionsExt as _;
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let outer = tempfile::tempdir().unwrap();
    let outer_path = outer.path().canonicalize().unwrap();
    // A name the shell would split or expand, were it not quoted.
    let t = tree_under(&outer_path, "job it's $HOME");
    let open = [
        outer_path.join("job it's $HOME"),
        t.clone(),
        t.join(".git"),
        t.join("docs"),
        t.join("x0ne-infer"),
        t.join("x0ne-infer/src"),
        t.join("x0ne-engine-cloud/tests/golden"),
    ];
    for dir in &open {
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o775)).unwrap();
    }
    let before = snapshot(&t);
    let (code, out) = pin(&t, &ring, &fpr);
    assert_eq!(code, 1, "{out}");
    assert!(out.contains("nothing written"), "{out}");
    assert_eq!(snapshot(&t), before);
    assert!(
        !t.join(".git/pin.lock").exists(),
        "the lock was opened: {out}"
    );
    for dir in &open {
        assert!(
            out.contains(&format!("{} (mode 0775)", dir.display())),
            "{} is not named: {out}",
            dir.display()
        );
    }
    assert!(out.contains("umask 022"), "{out}");
    let commands: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("chmod go-w -- "))
        .collect();
    assert_eq!(commands.len(), 1, "{out}");
    let ok = Command::new("sh")
        .arg("-c")
        .arg(commands[0])
        .status()
        .unwrap();
    assert!(ok.success(), "{}", commands[0]);
    let (code, out) = pin(&t, &ring, &fpr);
    assert_eq!(code, 0, "after {}: {out}", commands[0]);
}

/// SECURITY: the lock of a pin run is in the git directory, and that
/// directory is the tree's own .git. A linked worktree, whose git
/// directory is under another tree, is refused, and told to pin in a
/// standalone clone: the directories above that git directory are not on
/// the way to the tree, and nothing holds them to its rule.
#[test]
fn a_git_directory_outside_the_tree_is_refused() {
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let outer = tempfile::tempdir().unwrap();
    let outer_path = outer.path().canonicalize().unwrap();
    let main = tree_under(&outer_path, "main");
    let linked = outer_path.join("linked");
    pinned_tree::git(
        &main,
        &[
            "worktree",
            "add",
            "-q",
            "--detach",
            linked.to_str().unwrap(),
        ],
    );
    pinned_tree::owner_only_dirs(&linked);
    pinned_tree::owner_only_dirs(&main.join(".git"));
    let before = snapshot(&linked);
    let (code, out) = pin(&linked, &ring, &fpr);
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("outside the tree")
            && out.contains("standalone clone")
            && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(&linked), before);
    assert!(
        !main.join(".git/worktrees/linked/pin.lock").exists(),
        "the lock was opened: {out}"
    );
}

/// A linked worktree left writable by its group is refused as a linked
/// worktree, and for that alone: it is not told first to close its
/// directories, which would leave it refused all the same at the next run.
#[test]
fn an_open_linked_worktree_is_refused_as_a_worktree_alone() {
    use std::os::unix::fs::PermissionsExt as _;
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let outer = tempfile::tempdir().unwrap();
    let outer_path = outer.path().canonicalize().unwrap();
    let main = tree_under(&outer_path, "main");
    let linked = outer_path.join("linked");
    pinned_tree::git(
        &main,
        &[
            "worktree",
            "add",
            "-q",
            "--detach",
            linked.to_str().unwrap(),
        ],
    );
    for dir in [
        linked.clone(),
        linked.join("docs"),
        linked.join("x0ne-infer"),
    ] {
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o775)).unwrap();
    }
    let before = snapshot(&linked);
    let (code, out) = pin(&linked, &ring, &fpr);
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("linked worktree")
            && out.contains("standalone clone")
            && out.contains("nothing written"),
        "{out}"
    );
    assert!(
        !out.contains("writable by group or others") && !out.contains("chmod"),
        "{out}"
    );
    assert_eq!(snapshot(&linked), before);
}

/// SECURITY: the git directory of a pin is the tree's own .git, a
/// directory. A .git that is a symbolic link to a git directory elsewhere
/// is refused and called a link, not a linked worktree. A tree whose .git
/// is a directory git does not use, the repository being one above that
/// names the tree as its work tree, is refused once git has said where its
/// git directory is: outside the tree.
#[test]
fn a_git_directory_that_is_not_the_trees_own_is_refused() {
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let outer = tempfile::tempdir().unwrap();
    let outer_path = outer.path().canonicalize().unwrap();

    let t = tree_under(&outer_path, "link");
    let moved = outer_path.join("link/moved.git");
    std::fs::rename(t.join(".git"), &moved).unwrap();
    std::os::unix::fs::symlink(&moved, t.join(".git")).unwrap();
    let before = snapshot(&t);
    let (code, out) = pin(&t, &ring, &fpr);
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains(".git is a symbolic link")
            && out.contains("standalone clone")
            && out.contains("nothing written"),
        "{out}"
    );
    assert!(!out.contains("linked worktree"), "{out}");
    assert_eq!(snapshot(&t), before);
    assert!(!moved.join("pin.lock").exists(), "{out}");

    let t = tree_under(&outer_path, "above");
    let above = outer_path.join("above/.git");
    std::fs::rename(t.join(".git"), &above).unwrap();
    pinned_tree::git(
        &outer_path.join("above"),
        &["config", "core.worktree", t.to_str().unwrap()],
    );
    std::fs::create_dir(t.join(".git")).unwrap();
    pinned_tree::owner_only_dirs(&t);
    let before = snapshot(&t);
    let (code, out) = pin(&t, &ring, &fpr);
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains(&format!("is {}, outside the tree", above.display()))
            && out.contains("standalone clone")
            && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(&t), before);
    assert!(!above.join("pin.lock").exists(), "{out}");
    assert!(!t.join(".git/pin.lock").exists(), "{out}");
}

/// The tree is taken by its physical path. Run through a link to a
/// directory above it, the script pins the tree itself (the rule on the
/// directories is held on the real path, which has no link). A tree whose
/// own directory name ends with a newline is refused under that name: the
/// newline is not dropped to find a neighbour without it.
#[test]
fn the_tree_is_taken_by_its_physical_path() {
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let outer = tempfile::tempdir().unwrap();
    let outer_path = outer.path().canonicalize().unwrap();
    let t = tree_under(&outer_path, "job");
    std::os::unix::fs::symlink(outer_path.join("job"), outer_path.join("link")).unwrap();
    let (code, out) = pin(&outer_path.join("link/tree"), &ring, &fpr);
    assert_eq!(code, 0, "{out}");
    assert!(t.join(RING).is_file(), "{out}");

    let odd = tree_under(&outer_path, "odd");
    let named = outer_path.join("odd/tree\n");
    std::fs::rename(&odd, &named).unwrap();
    // The neighbour the name leads to once its newline is dropped.
    let ok = Command::new("cp")
        .arg("-a")
        .arg(&named)
        .arg(&odd)
        .status()
        .unwrap();
    assert!(ok.success());
    let before = snapshot(&odd);
    let (code, out) = pin(&named, &ring, &fpr);
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("newline") && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(&odd), before, "the neighbour is pinned: {out}");
    assert_eq!(snapshot(&named), before, "{out}");
}

/// A tree moved away by its own user between the temporary of a write and
/// its rename: the write stops, and the temporary, which the path no
/// longer reaches, is removed through the directory the run holds, and
/// named. It would otherwise stay in the moved tree and stop its next pin.
#[test]
fn a_temporary_in_a_tree_moved_away_is_removed_and_named() {
    let t = tempfile::tempdir().unwrap();
    let outer = t.path().canonicalize().unwrap();
    let root = outer.join("tree");
    std::fs::create_dir_all(root.join("d")).unwrap();
    pinned_tree::owner_only_dirs(&outer);
    pinned_tree::git(&root, &["init", "-q"]);
    std::fs::write(root.join("d/f"), "old\n").unwrap();
    let aside = outer.join("aside");
    // The second look of write_file at the tree, after its temporary, is
    // preceded by the move; a new directory takes the name.
    let (code, out) = pin_tree_perl(
        "my ($root, $aside) = @ARGV; pin_lock($root); through_no_link($root, 'd/f'); \
         { no warnings 'redefine'; my ($look, $n) = (\\&held_root, 0); \
           *held_root = sub { if (++$n == 2) { rename $root, $aside or die \"move: $!\"; \
             mkdir $root, 0755 or die \"mkdir: $!\"; chmod 0755, $root; } $look->(@_) }; } \
         write_file($root, 'd/f', \"new\\n\"); print \"written\\n\";",
        &[&root, &aside],
    );
    assert_eq!(code, 1, "{out}");
    assert!(!out.contains("written\n"), "{out}");
    assert!(
        out.contains("is no longer the directory this run holds"),
        "{out}"
    );
    assert!(
        std::fs::symlink_metadata(aside.join("d/f.pin-tmp")).is_err(),
        "the temporary is left in the moved tree: {out}"
    );
    assert!(
        out.contains("removed") && out.contains("d/f.pin-tmp") && out.contains("holds open"),
        "{out}"
    );
    assert_eq!(std::fs::read_to_string(aside.join("d/f")).unwrap(), "old\n");
}

/// SECURITY: a directory above the tree that group or others can write to
/// lets them put another directory in the place of the next one: the run
/// is refused and names it, unless it is sticky and the next directory
/// belongs to the user or to root (as a tree under /tmp does: every test
/// of this file runs there).
#[test]
fn a_directory_above_the_tree_others_can_write_to_is_refused() {
    use std::os::unix::fs::PermissionsExt as _;
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    for (mode, taken) in [
        (0o775, false),
        (0o757, false),
        (0o1777, true),
        (0o755, true),
    ] {
        let outer = tempfile::tempdir().unwrap();
        let outer_path = outer.path().canonicalize().unwrap();
        let t = tree_under(&outer_path, "job");
        let job = outer_path.join("job");
        std::fs::set_permissions(&job, std::fs::Permissions::from_mode(mode)).unwrap();
        let before = snapshot(&t);
        let (code, out) = pin(&t, &ring, &fpr);
        if taken {
            assert_eq!(code, 0, "{mode:o}: {out}");
            continue;
        }
        assert_eq!(code, 1, "{mode:o}: {out}");
        assert!(
            out.contains("writable by group or others")
                && out.contains(&format!("{} (mode 0{mode:o})", job.display()))
                && out.contains("nothing written"),
            "{mode:o}: {out}"
        );
        assert_eq!(snapshot(&t), before, "{mode:o}");
    }
}

/// SECURITY: no pin without the lock. A tree whose path holds a newline,
/// which made the answer of git unreadable and the lock silently skipped,
/// is refused; so is a directory git does not answer for; and the checks
/// and writes of scripts/pin-tree.pl refuse to run when no lock is held.
#[test]
fn no_lock_no_pin() {
    if already_pinned() {
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let outer = tempfile::tempdir().unwrap();
    let outer_path = outer.path().canonicalize().unwrap();
    let t = tree_under(&outer_path, "a\nb");
    let before = snapshot(&t);
    let (code, out) = pin(&t, &ring, &fpr);
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("newline") && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(&t), before);
    assert!(!t.join(".git/pin.lock").exists(), "{out}");

    // Not a git tree: pin_lock refuses, it does not return without a lock.
    let plain = tempfile::tempdir().unwrap();
    let root = plain.path().canonicalize().unwrap();
    let (code, out) = pin_tree_perl(
        "my ($root) = @ARGV; pin_lock($root); print \"went on\\n\";",
        &[&root],
    );
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("is not a git tree") && !out.contains("went on"),
        "{out}"
    );

    // No lock taken: neither a check of the paths nor a write runs.
    std::fs::create_dir(root.join("d")).unwrap();
    pinned_tree::owner_only_dirs(&root);
    for body in [
        "my ($root) = @ARGV; through_no_link($root, 'd/f'); print \"went on\\n\";",
        "my ($root) = @ARGV; write_file($root, 'd/f', \"new\\n\"); print \"went on\\n\";",
        "my ($root) = @ARGV; tree_is_head($root, 'tlog', 'abc', undef); print \"went on\\n\";",
    ] {
        let (code, out) = pin_tree_perl(body, &[&root]);
        assert_eq!(code, 1, "{body}: {out}");
        assert!(
            out.contains("no pin lock is held") && !out.contains("went on"),
            "{body}: {out}"
        );
        assert!(!root.join("d/f").exists(), "{body}: {out}");
    }
}

/// A tree that belongs to another user is one git refuses to read (its
/// "dubious ownership"), since the user's safe.directory is not read
/// here: the script says so, not that there is no git tree. Run as root
/// only, which can give a tree away.
#[test]
fn a_tree_of_another_user_is_refused_for_its_ownership() {
    // SAFETY: geteuid has no preconditions.
    if unsafe { libc::geteuid() } != 0 {
        eprintln!("skipped: not root, no tree can be given to another user");
        return;
    }
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let t = tree();
    let tools = tempfile::tempdir().unwrap();
    let check = pinned_tree::check_built_from(tools.path(), TLOG, &head(t.path()));
    let file = t.path().join("keyring.gpg");
    std::fs::write(&file, &ring).unwrap();
    let chown = Command::new("chown")
        .args(["-R", "65534:65534"])
        .arg(t.path())
        .status()
        .unwrap();
    assert!(chown.success());
    let before = snapshot(t.path());
    // Not `run_pin`, which asks git for the HEAD of the tree.
    let out = Command::new("bash")
        .arg(t.path().join("scripts/pin-archive-key.sh"))
        .arg(&file)
        .arg(&fpr)
        .env("PIN_DATE", "2026-10-17")
        .env("X0NE_ENGINE_TLOG", check)
        .env_remove("ALLOW_REHEARSAL_KEY")
        .output()
        .expect("bash");
    let text = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{text}");
    assert!(
        text.contains("dubious ownership")
            && text.contains("safe.directory is not read")
            && text.contains("nothing written"),
        "{text}"
    );
    assert!(!text.contains("is not a git tree"), "{text}");
    assert_eq!(snapshot(t.path()), before);
}

/// SECURITY: the bytes of each tracked file are compared, not what git's
/// configuration makes of them. A clean filter (set in the repository's
/// configuration and attributes, or in the user's) makes `git status` take
/// a changed file as unchanged, and so does core.fileMode for a file made
/// executable; each such tree is refused and nothing is written.
#[test]
fn a_change_hidden_by_gits_configuration_is_refused() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let empty_home = tempfile::tempdir().unwrap();
    // A filter of the repository: its configuration, its attributes.
    let t = tree();
    let kept = t.path().join(".git/readme-of-head");
    std::fs::copy(t.path().join("README.md"), &kept).unwrap();
    let clean = format!("cat '{}'", kept.display());
    pinned_tree::git(t.path(), &["config", "filter.hide.clean", &clean]);
    std::fs::create_dir_all(t.path().join(".git/info")).unwrap();
    std::fs::write(
        t.path().join(".git/info/attributes"),
        "/README.md filter=hide\n",
    )
    .unwrap();
    change_a_byte_of_the_readme(t.path());
    assert_eq!(status(t.path(), empty_home.path()), "", "git sees it");
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &ring, &fpr);
    assert_eq!(code, 1, "repository filter: {out}");
    assert!(
        out.contains("differ from HEAD") && out.contains("README.md"),
        "repository filter: {out}"
    );
    assert_eq!(snapshot(t.path()), before);

    // The same filter in the user's configuration, attributes included.
    let t = tree();
    let home = tempfile::tempdir().unwrap();
    let kept = home.path().join("readme-of-head");
    std::fs::copy(t.path().join("README.md"), &kept).unwrap();
    let attributes = home.path().join("attributes");
    std::fs::write(&attributes, "/README.md filter=hide\n").unwrap();
    std::fs::write(
        home.path().join(".gitconfig"),
        format!(
            "[filter \"hide\"]\n\tclean = cat '{}'\n[core]\n\tattributesFile = {}\n",
            kept.display(),
            attributes.display()
        ),
    )
    .unwrap();
    change_a_byte_of_the_readme(t.path());
    assert_eq!(status(t.path(), home.path()), "", "git sees it");
    let before = snapshot(t.path());
    let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
        cmd.env("HOME", home.path()).env_remove("XDG_CONFIG_HOME");
    });
    assert_eq!(code, 1, "user filter: {out}");
    assert!(
        out.contains("differ from HEAD") && out.contains("README.md"),
        "user filter: {out}"
    );
    assert_eq!(snapshot(t.path()), before);

    // A file made executable, in a repository told not to look at modes.
    use std::os::unix::fs::PermissionsExt as _;
    let t = tree();
    pinned_tree::git(t.path(), &["config", "core.fileMode", "false"]);
    let readme = t.path().join("README.md");
    std::fs::set_permissions(&readme, std::fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(status(t.path(), empty_home.path()), "", "git sees it");
    let before = snapshot(t.path());
    let (code, out) = pin(t.path(), &ring, &fpr);
    assert_eq!(code, 1, "file mode: {out}");
    assert!(
        out.contains("differ from HEAD") && out.contains("README.md"),
        "file mode: {out}"
    );
    assert_eq!(snapshot(t.path()), before);

    // A tracked file replaced by a link to a file of the same bytes.
    let t = tree();
    let readme = t.path().join("README.md");
    let aside = t.path().join("aside.md");
    std::fs::rename(&readme, &aside).unwrap();
    std::os::unix::fs::symlink("aside.md", &readme).unwrap();
    let (code, out) = pin(t.path(), &ring, &fpr);
    assert_eq!(code, 1, "link: {out}");
    assert!(
        out.contains("differ from HEAD") && out.contains("README.md"),
        "link: {out}"
    );
    assert!(std::fs::symlink_metadata(&readme).unwrap().is_symlink());
}

/// The names of the entries made in `dir` (created, or moved into it)
/// while `run` ran, as inotify reports them: one made and removed since is
/// named too.
fn made_in(dir: &Path, run: impl FnOnce()) -> Vec<String> {
    use std::os::unix::ffi::OsStrExt as _;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).unwrap();
    // SAFETY: inotify_init1 takes flags only; `path` is a NUL-terminated
    // string alive for the call.
    let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
    assert!(fd >= 0, "inotify_init1");
    let watch =
        unsafe { libc::inotify_add_watch(fd, path.as_ptr(), libc::IN_CREATE | libc::IN_MOVED_TO) };
    assert!(watch >= 0, "inotify_add_watch {}", dir.display());
    run();
    let mut names = Vec::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        // SAFETY: `buf` is writable for its length; `fd` is the open
        // inotify descriptor, non-blocking.
        let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
        let Ok(n) = usize::try_from(n) else { break };
        if n == 0 {
            break;
        }
        // An event: wd (4 bytes), mask (4), cookie (4), len (4), then
        // `len` bytes of name, NUL-padded.
        let mut at = 0;
        while at + 16 <= n {
            let len = u32::from_ne_bytes(buf[at + 12..at + 16].try_into().unwrap()) as usize;
            let name = &buf[at + 16..at + 16 + len];
            let end = name.iter().position(|b| *b == 0).unwrap_or(len);
            names.push(String::from_utf8_lossy(&name[..end]).into_owned());
            at += 16 + len;
        }
    }
    // SAFETY: `fd` is open and owned here.
    unsafe { libc::close(fd) };
    names
}

/// SECURITY: no byte of a keyring the script refuses reaches a file. A
/// secret export, binary or armored, and a keyring refused for its user ID
/// are refused without one entry made in the temporary directory, where
/// the copy the Engine's check reads goes once the script's own refusals
/// are passed. Only the shell's copy of the script's text is made there
/// (`sh-thd`, its here-document).
#[test]
fn a_keyring_refused_reaches_no_file() {
    let (good, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let (test, test_fpr) = keyring("x0ne archive key TEST <test@invalid>", 9);
    let mut secret = good.clone();
    secret[0] = 0xC5; // a secret-key packet in place of the primary
    let mut secret_sub = good.clone();
    secret_sub.extend_from_slice(&[0xC7, 0x01, 0x04]); // a secret subkey packet, last
    let mut armored = b"-----BEGIN PGP PRIVATE KEY BLOCK-----\n\n".to_vec();
    armored.extend_from_slice(&secret);
    let cases: [(&[u8], &str, &str); 4] = [
        (&secret, &fpr, "holds secret key material"),
        (&secret_sub, &fpr, "holds secret key material"),
        (&armored, &fpr, "ASCII-armored"),
        (&test, &test_fpr, "says TEST"),
    ];
    let not_the_shells = |names: Vec<String>| -> Vec<String> {
        names
            .into_iter()
            .filter(|n| !n.starts_with("sh-thd"))
            .collect()
    };
    for (ring, f, why) in cases {
        let t = tree();
        let tmp = tempfile::tempdir().unwrap();
        let before = snapshot(t.path());
        let made = made_in(tmp.path(), || {
            let (code, out) = run_pin(t.path(), ring, f, |cmd| {
                cmd.env("TMPDIR", tmp.path());
            });
            assert_eq!(code, 1, "{why}: {out}");
            assert!(
                out.contains(why) && out.contains("nothing written"),
                "{why}: {out}"
            );
        });
        assert_eq!(not_the_shells(made), [] as [&str; 0], "{why}");
        assert_eq!(snapshot(t.path()), before, "{why}");
    }
    // The watch sees the private copy when one is made: a keyring that
    // passes the script's refusals, and that the Engine's check reads.
    let t = tree();
    let tmp = tempfile::tempdir().unwrap();
    let made = made_in(tmp.path(), || {
        let other = "ab".repeat(20);
        let tools = tempfile::tempdir().unwrap();
        let (code, out) = run_pin(t.path(), &good, &fpr, |cmd| {
            cmd.env("TMPDIR", tmp.path()).env(
                "X0NE_ENGINE_TLOG",
                check_saying(tools.path(), &format!("built from git {other}")),
            );
        });
        assert_eq!(code, 1, "{out}");
        assert!(out.contains(&format!("built from git {other}")), "{out}");
    });
    let made = not_the_shells(made);
    assert_eq!(made.len(), 1, "{made:?}");
    assert!(made[0].starts_with("pin-archive-key."), "{made:?}");
    assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 0);
}

/// This build's check saying `built` of itself, in `dir`.
fn check_saying(dir: &Path, built: &str) -> PathBuf {
    pinned_tree::check_saying(dir, TLOG, built)
}

/// SECURITY: the check that clears the keyring is built from the commit the
/// tree is at. A check binary names the commit it was built from
/// (X0NE_GIT_SHA at build time), and the script takes it only from this
/// tree's HEAD: another commit, a directory that is not a git tree, and a
/// copy of the files inside another git tree (whose HEAD the check names)
/// are each refused and nothing is written; HEAD's own build pins.
#[test]
fn a_check_built_from_another_commit_is_refused() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let tools = tempfile::tempdir().unwrap();
    let other = "ab".repeat(20);
    let named_other = check_saying(tools.path(), &format!("built from git {other}"));
    // Not a git tree: there is no HEAD to compare with.
    let t = bare_tree();
    let before = snapshot(t.path());
    let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
        cmd.env("X0NE_ENGINE_TLOG", &named_other);
    });
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("not a git tree") && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
    // A git tree, and a check built from another commit.
    let t = tree();
    let before = snapshot(t.path());
    let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
        cmd.env("X0NE_ENGINE_TLOG", &named_other);
    });
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains(&format!("built from git {other}"))
            && out.contains(&head(t.path()))
            && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
    // The files copied into a directory of another git tree: git answers
    // there with the outer tree's HEAD, which is not this tree's.
    let outer = tempfile::tempdir().unwrap();
    let inner = outer.path().join("copy");
    copy_edited(&inner);
    let outer_head = pinned_tree::commit_all(outer.path(), "outer");
    let before = snapshot(&inner);
    let (code, out) = run_pin(&inner, &ring, &fpr, |cmd| {
        cmd.env(
            "X0NE_ENGINE_TLOG",
            pinned_tree::check_built_from(tools.path(), TLOG, &outer_head),
        );
    });
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("not a git tree") && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(&inner), before);
    if already_pinned() {
        return;
    }
    // HEAD's own build pins (`run_pin` names it).
    let (code, out) = pin(t.path(), &ring, &fpr);
    assert_eq!(code, 0, "{out}");
}

/// SECURITY: a check that does not name its commit clears nothing. A build
/// made without X0NE_GIT_SHA could be of any commit, this tree's or not:
/// the script refuses it, and nothing is written.
#[test]
fn a_check_that_names_no_commit_is_refused() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let tools = tempfile::tempdir().unwrap();
    // This build's own binary when it names no commit, as cargo test makes
    // it; else the same check with the commit taken off its verdict.
    let unstamped = if option_env!("X0NE_GIT_SHA").is_none() {
        PathBuf::from(TLOG)
    } else {
        check_saying(tools.path(), "built without a commit")
    };
    let t = tree();
    let before = snapshot(t.path());
    let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
        cmd.env("X0NE_ENGINE_TLOG", &unstamped);
    });
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains("names no commit") && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
}

/// SECURITY: the check is "the binary built from this tree" only if the
/// tree is the commit it names. A tracked file that differs from HEAD, in
/// the working tree or staged, is refused before anything is written; a
/// file git does not track (the keyring given, a build directory) is not
/// compared. Once the change is committed, the check built from the commit
/// before is refused, and the new HEAD's pins.
#[test]
fn a_tree_that_differs_from_its_head_is_refused() {
    let (ring, fpr) = keyring("x0ne archive key (fixture) <archive@invalid>", 7);
    let t = tree();
    let first = head(t.path());
    let tools = tempfile::tempdir().unwrap();
    let of_first = check_saying(tools.path(), &format!("built from git {first}"));
    let readme = t.path().join("README.md");
    let text = std::fs::read_to_string(&readme).unwrap();
    std::fs::write(&readme, format!("{text}\nA line HEAD does not have.\n")).unwrap();
    for staged in [false, true] {
        if staged {
            pinned_tree::git(t.path(), &["add", "README.md"]);
        }
        let before = snapshot(t.path());
        let (code, out) = pin(t.path(), &ring, &fpr);
        assert_eq!(code, 1, "staged {staged}: {out}");
        assert!(
            out.contains("differ from HEAD")
                && out.contains("README.md")
                && out.contains("nothing written"),
            "staged {staged}: {out}"
        );
        assert_eq!(snapshot(t.path()), before, "staged {staged}");
    }
    let second = pinned_tree::commit_all(t.path(), "a line");
    assert_ne!(first, second);
    let before = snapshot(t.path());
    let (code, out) = run_pin(t.path(), &ring, &fpr, |cmd| {
        cmd.env("X0NE_ENGINE_TLOG", &of_first);
    });
    assert_eq!(code, 1, "{out}");
    assert!(
        out.contains(&format!("built from git {first}")) && out.contains("nothing written"),
        "{out}"
    );
    assert_eq!(snapshot(t.path()), before);
    if already_pinned() {
        return;
    }
    // `commit_all` added the keyring file of the runs above: it is tracked
    // now, and unchanged, since `run_pin` writes the same bytes.
    let (code, out) = pin(t.path(), &ring, &fpr);
    assert_eq!(code, 0, "{out}");
}

/// SECURITY: the primary's expiry is the one its newest self-signature
/// gives, a direct-key signature (0x1f) included, as the Engine's reader
/// judges it. A direct-key signature newer than the user ID's that expires
/// the primary before the end of PIN_DATE is refused, and nothing is
/// written: the release relay would refuse every reference it signs.
#[test]
fn a_direct_key_expiry_before_pin_date_is_refused() {
    use x0ne_infer::openpgp::build::{packet, sig_body, subpacket, Spec};
    let (primary, sub, _, fpr) = three_keys();
    let good = [
        primary_block(&primary, UID, 0),
        subkey_block(&primary, &primary, &sub, 0x02, 0, true),
    ]
    .concat();
    let direct = |expires: u32| {
        let mut spec = Spec::new(0x1f, CREATED + 10);
        spec.hashed = subpacket(9, &expires.to_be_bytes());
        after_primary(
            &good,
            &packet(2, &sig_body(&primary, &spec, &[&primary.framing()])),
        )
    };
    // One day after its creation: 2026-10-17 00:00 UTC, within PIN_DATE.
    refused_whole(&direct(86_400), &fpr, "expired on 2026-10-17");
    // Two days: through PIN_DATE, it pins (when this tree pins no key yet).
    if already_pinned() {
        return;
    }
    let t = tree();
    let (code, out) = pin(t.path(), &direct(2 * 86_400), &fpr);
    assert_eq!(code, 0, "{out}");
}

/// A direct-key signature by the primary, newer than its self-signature on
/// the user ID, sets the primary's expiry: what the key signs stops
/// verifying then, as for an expiry on the user ID.
#[test]
fn a_direct_key_signature_by_the_primary_sets_its_expiry() {
    use x0ne_infer::openpgp::build::{detached, packet, sig_body, subpacket, Spec};
    let (primary, sub, _, fpr) = three_keys();
    let mut spec = Spec::new(0x1f, CREATED + 10);
    spec.hashed = subpacket(9, &(30 * 86_400u32).to_be_bytes());
    let good = [
        primary_block(&primary, UID, 0),
        subkey_block(&primary, &primary, &sub, 0x02, 0, true),
    ]
    .concat();
    let ring = after_primary(
        &good,
        &packet(2, &sig_body(&primary, &spec, &[&primary.framing()])),
    );
    let cert = x0ne_infer::archive_key::pinned(&pin_of(&fpr, &ring)).unwrap();
    let sig = detached(&sub, b"reference", CREATED + 60);
    let day = 86_400;
    assert!(cert
        .verify_detached(b"reference", &sig, u64::from(CREATED) + day)
        .is_ok());
    let err = cert
        .verify_detached(b"reference", &sig, u64::from(CREATED) + 31 * day)
        .unwrap_err();
    assert!(err.contains("expired"), "{err}");
}

/// The subpackets the script lets through when critical are the ones the
/// Engine's reader understands (`openpgp::KNOWN`): one list, kept in two
/// files, held equal here.
#[test]
fn the_script_knows_the_subpackets_the_reader_knows() {
    let script = std::fs::read_to_string(workspace().join("scripts/pin-archive-key.sh")).unwrap();
    let head = "my %KNOWN = map { $_ => 1 } ";
    let line = script
        .lines()
        .find_map(|l| l.strip_prefix(head))
        .expect("the script's %KNOWN line");
    let list: Vec<u8> = line
        .trim_end_matches(';')
        .split(", ")
        .map(|n| n.parse().unwrap())
        .collect();
    assert_eq!(list, x0ne_infer::openpgp::KNOWN);
}
