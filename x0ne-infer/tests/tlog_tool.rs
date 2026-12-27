//! `x0ne-engine-tlog`, the tool that runs the log of image references, end
//! to end on keys it makes here (never a real key): a log key and a witness
//! key, two references appended, cosigned through the witness protocol's
//! request, proven, and accepted by the check the relay runs
//! (`transparency::check`) against a pin of that log. Each refusal leaves
//! the log as it was.

use sha2::{Digest, Sha256};
use std::io::Write as _;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use x0ne_infer::tlog::{KeyKind, NoteKey};
use x0ne_infer::transparency::{self, pinned_shape, DirTiles, Pin};

const BIN: &str = env!("CARGO_BIN_EXE_x0ne-engine-tlog");
const ORIGIN: &str = "rehearsal.x0ne.invalid/engine/tlog";
const WITNESS: &str = "rehearsal.x0ne.invalid/witness";

struct Out {
    code: i32,
    stdout: String,
    stderr: String,
}

fn run(args: &[&str], stdin: &str) -> Out {
    let mut child = Command::new(BIN)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the tool runs");
    // The tool refuses some commands before it reads its input, and may
    // exit before this write: the pipe is then closed, and its exit, read
    // below, is what the test judges.
    match child.stdin.take().unwrap().write_all(stdin.as_bytes()) {
        Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => panic!("stdin: {e}"),
        _ => {}
    }
    let out = child.wait_with_output().unwrap();
    Out {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn ok(args: &[&str], stdin: &str) -> String {
    let o = run(args, stdin);
    assert_eq!(o.code, 0, "{args:?}: {}{}", o.stdout, o.stderr);
    o.stdout
}

fn refused(args: &[&str], stdin: &str, why: &str) {
    let o = run(args, stdin);
    assert_eq!(
        o.code, 1,
        "{args:?} should refuse: {}{}",
        o.stdout, o.stderr
    );
    assert!(
        o.stderr.contains(why),
        "{args:?}: {:?} lacks {why:?}",
        o.stderr
    );
}

fn p(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// A command refused before it reads its input (`cosign` and
/// `add-cosignatures` on their keys alone) exits with the input unread, and
/// is seen refused, not as a broken pipe. 1 MiB is more than a pipe holds:
/// the write meets the closed pipe every time, as a short one does whenever
/// the tool exits first, which a loaded machine allows.
#[test]
fn a_command_refused_before_its_input_is_read_is_seen_refused() {
    let t = tempfile::tempdir().unwrap();
    let missing = t.path().join("missing-REHEARSAL.key");
    let state = t.path().join("state");
    let o = run(
        &["cosign", p(&missing), "x", p(&state)],
        &"x".repeat(1 << 20),
    );
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains(p(&missing)), "{}", o.stderr);
    assert!(!state.exists());
}

/// The value after `<label> ` on a line of the tool's output.
fn field(out: &str, label: &str) -> String {
    out.lines()
        .find_map(|l| l.strip_prefix(&format!("{label} ")))
        .unwrap_or_else(|| panic!("no {label} line in {out:?}"))
        .to_string()
}

/// SHA-256 of the key line, 40 hex digits in groups of four: the paper form.
fn fingerprint(vkey: &str) -> String {
    let h: String = Sha256::digest(vkey.as_bytes())
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect();
    h[..40]
        .as_bytes()
        .chunks(4)
        .map(|c| std::str::from_utf8(c).unwrap())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Every file under `dir`, with its bytes: what a refusal must not change.
fn snapshot(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd {
            let e = e.unwrap();
            let (path, kind) = (e.path(), e.file_type().unwrap());
            if kind.is_dir() {
                stack.push(path);
            } else if kind.is_file() {
                out.push((path.clone(), std::fs::read(&path).unwrap()));
            } else {
                // A link or a pipe: what it names, never read through.
                let what = std::fs::read_link(&path).map_or_else(
                    |_| b"(not a file)".to_vec(),
                    |l| l.into_os_string().into_encoded_bytes(),
                );
                out.push((path, what));
            }
        }
    }
    out.sort();
    out
}

struct Keys {
    log_secret: PathBuf,
    log_vkey: String,
    witness_secret: PathBuf,
    witness_vkey: String,
}

fn keys(dir: &Path) -> Keys {
    let log_secret = dir.join("log-REHEARSAL.key");
    let witness_secret = dir.join("witness-REHEARSAL.key");
    let log = ok(&["keygen", "log", ORIGIN, p(&log_secret)], "");
    let witness = ok(&["keygen", "witness", WITNESS, p(&witness_secret)], "");
    Keys {
        log_secret,
        log_vkey: field(&log, "vkey"),
        witness_secret,
        witness_vkey: field(&witness, "vkey"),
    }
}

/// One witness round: the add-checkpoint request from the log's last
/// cosigned size, the witness's cosignature, added to the checkpoint.
fn cosign_round(k: &Keys, log: &Path, state: &Path, old: u64) {
    let request = ok(&["witness-request", p(log), &old.to_string()], "");
    let line = ok(
        &["cosign", p(&k.witness_secret), &k.log_vkey, p(state)],
        &request,
    );
    ok(&["add-cosignatures", p(log), &k.witness_vkey], &line);
}

fn pin_text(k: &Keys) -> String {
    format!(
        "# the rehearsal log\norigin {ORIGIN}\nlog {}\nwitness {}\nquorum 1\nmax-age 86400\n\
         tiles https://rehearsal.x0ne.invalid/engine/tlog/\n",
        k.log_vkey, k.witness_vkey
    )
}

fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

/// The check the relay runs, with the log's files read from `log`.
fn relay_check(k: &Keys, log: &Path, reference: &Path, state: &Path) -> Result<u64, String> {
    let pin = Pin {
        origin: ORIGIN,
        log_key: leak(&k.log_vkey),
        witnesses: Box::leak(vec![leak(&k.witness_vkey)].into_boxed_slice()),
        quorum: 1,
        max_age_s: 86400,
        tiles: "https://rehearsal.x0ne.invalid/engine/tlog/",
    };
    // A rehearsal's own check: a build would refuse this REHEARSAL log.
    let policy = pinned_shape(&pin)?;
    let bytes = std::fs::read(reference).unwrap();
    let proof = std::fs::read_to_string(transparency::proof_path(reference))
        .map_err(|e| format!("no proof: {e}"))?;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    transparency::check(&bytes, &proof, &policy, &DirTiles(log.into()), state, now).map(|l| l.index)
}

#[test]
fn keygen_writes_a_private_secret_and_prints_the_key_for_paper() {
    let t = tempfile::tempdir().unwrap();
    let secret = t.path().join("log-REHEARSAL.key");
    let out = ok(&["keygen", "log", ORIGIN, p(&secret)], "");
    let vkey = field(&out, "vkey");
    let key = NoteKey::parse(&vkey).unwrap();
    assert_eq!((key.name.as_str(), key.kind), (ORIGIN, KeyKind::Ed25519));
    assert_eq!(field(&out, "fingerprint"), fingerprint(&vkey));
    let mode = std::fs::metadata(&secret).unwrap().permissions().mode();
    assert_eq!(mode & 0o777, 0o600, "the secret is readable by others");
    let text = std::fs::read_to_string(&secret).unwrap();
    assert!(
        text.starts_with(&format!("PRIVATE+KEY+{ORIGIN}+{:08x}+", key.id)),
        "not the signed-note secret key form: {text:?}"
    );
    assert!(!out.contains(text.trim()), "the secret is printed");
    // Never over an existing file: the first key stays.
    refused(&["keygen", "log", ORIGIN, p(&secret)], "", "already exists");
    assert_eq!(std::fs::read_to_string(&secret).unwrap(), text);
    // A witness key is a cosignature/v1 key; two keys are never the same.
    let w = ok(
        &["keygen", "witness", WITNESS, p(&t.path().join("w.key"))],
        "",
    );
    assert_eq!(
        NoteKey::parse(&field(&w, "vkey")).unwrap().kind,
        KeyKind::CosignatureV1
    );
    let other = ok(
        &["keygen", "log", ORIGIN, p(&t.path().join("other.key"))],
        "",
    );
    assert_ne!(field(&other, "vkey"), vkey);
    assert_eq!(
        ok(&["fingerprint", &vkey], "").trim(),
        fingerprint(&vkey),
        "fingerprint of a key read from elsewhere"
    );
    refused(
        &["keygen", "log", "a name", p(&t.path().join("x.key"))],
        "",
        "name",
    );
    refused(
        &["keygen", "root", ORIGIN, p(&t.path().join("y.key"))],
        "",
        "log or witness",
    );
}

/// A directory that can be searched but not listed (mode 0311, or 0711 for
/// another user) still leads to the key: the path is walked without
/// reading any directory. As root, the tool runs as another user, whom the
/// modes bind.
#[test]
fn keygen_goes_through_a_directory_it_cannot_list() {
    use std::os::unix::process::CommandExt as _;
    let t = tempfile::tempdir().unwrap();
    let root = t.path().canonicalize().unwrap();
    let mode = |p: &Path, m: u32| {
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
    };
    let (search, out) = (root.join("search"), root.join("search/out"));
    std::fs::create_dir_all(&out).unwrap();
    mode(&out, 0o777);
    mode(&search, 0o311);
    mode(&root, 0o711);
    let file = out.join("w.key");
    let mut cmd = Command::new(BIN);
    cmd.args(["keygen", "witness", WITNESS, p(&file)]);
    // SAFETY: geteuid has no preconditions.
    if unsafe { libc::geteuid() } == 0 {
        cmd.uid(65534).gid(65534);
    }
    let o = cmd.output().unwrap();
    mode(&search, 0o755);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(file.is_file());
}

/// A secret key goes where its path says, through no symbolic link: on a
/// medium used before, a directory that is a link to another place would
/// take the unencrypted seed off the medium.
#[test]
fn keygen_writes_through_no_symbolic_link() {
    let t = tempfile::tempdir().unwrap();
    let root = t.path().canonicalize().unwrap();
    let (medium, plain) = (root.join("medium"), root.join("plain"));
    std::fs::create_dir_all(plain.join("sub")).unwrap();
    std::fs::create_dir(&medium).unwrap();
    let link = medium.join("tlog");
    std::os::unix::fs::symlink(&plain, &link).unwrap();
    let no_link = |file: &str, named: &str| {
        format!(
            "x0ne-engine-tlog: {file}: {named} is a symbolic link; a secret key is written \
             through no link: name the directory itself\n"
        )
    };
    // The directory of the key is a link; a directory above it is one.
    for file in [link.join("log.key"), link.join("sub/log.key")] {
        let o = run(&["keygen", "log", ORIGIN, p(&file)], "");
        assert_eq!((o.code, o.stdout.as_str()), (1, ""), "{}", o.stderr);
        assert_eq!(o.stderr, no_link(p(&file), p(&link)));
        assert_eq!(snapshot(&plain), [], "a key went through the link");
    }
    // The same through a relative path, named as it was given.
    let out = Command::new(BIN)
        .args(["keygen", "witness", WITNESS, "tlog/w.key"])
        .current_dir(&medium)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&out.stderr),
        no_link("tlog/w.key", "tlog")
    );
    assert_eq!(snapshot(&plain), [], "a key went through the link");
    // A link in place of the key itself, to a file that does not exist.
    std::fs::create_dir(medium.join("real")).unwrap();
    let dangling = medium.join("real/log.key");
    std::os::unix::fs::symlink(plain.join("log.key"), &dangling).unwrap();
    refused(
        &["keygen", "log", ORIGIN, p(&dangling)],
        "",
        "already exists",
    );
    assert_eq!(snapshot(&plain), [], "a key went through the link");
    // Real directories, `..` among them, take the key.
    let through = medium.join("real/../real/w.key");
    ok(&["keygen", "witness", WITNESS, p(&through)], "");
    let mode = std::fs::metadata(medium.join("real/w.key"))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600);
    let out = Command::new(BIN)
        .args(["keygen", "witness", WITNESS, "w2.key"])
        .current_dir(&medium)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    assert!(medium.join("w2.key").is_file());
}

#[test]
fn a_reference_logged_cosigned_and_proven_passes_the_relays_check() {
    let t = tempfile::tempdir().unwrap();
    let k = keys(t.path());
    let log = t.path().join("log");
    let wstate = t.path().join("witness-state");
    let relay_state = t.path().join("relay-state");
    let r1 = t.path().join("x0ne-cvm-0.2.4.json");
    let r2 = t.path().join("x0ne-cvm-0.2.5.json");
    std::fs::write(&r1, b"{\"schema\":\"x0ne-engine/reference/v2\",\"v\":1}\n").unwrap();
    std::fs::write(&r2, b"{\"schema\":\"x0ne-engine/reference/v2\",\"v\":2}\n").unwrap();

    let out = ok(&["append", p(&log), p(&k.log_secret), p(&r1)], "");
    assert!(out.contains("index 0"), "{out}");
    // The log's files are the tlog-tiles layout: one hash, one entry bundle.
    let entry = transparency::entry(&std::fs::read(&r1).unwrap());
    let bundle = std::fs::read(log.join("tile/entries/000.p/1")).unwrap();
    let mut want = (entry.len() as u16).to_be_bytes().to_vec();
    want.extend_from_slice(&entry);
    assert_eq!(bundle, want, "entry bundle");
    assert_eq!(std::fs::read(log.join("tile/0/000.p/1")).unwrap().len(), 32);
    // Signed by the log alone, the proof is not written: no witness yet.
    refused(&["prove", p(&log), p(&r1)], "", "no cosignature");

    cosign_round(&k, &log, &wstate, 0);
    ok(&["prove", p(&log), p(&r1)], "");
    assert_eq!(relay_check(&k, &log, &r1, &relay_state), Ok(0));
    ok(
        &[
            "verify",
            p(&write(t.path(), "log.pin", &pin_text(&k))),
            p(&r1),
            p(&log),
        ],
        "",
    );

    // A second reference: the witness checks the log grew from what it cosigned.
    let out = ok(&["append", p(&log), p(&k.log_secret), p(&r2)], "");
    assert!(out.contains("index 1"), "{out}");
    cosign_round(&k, &log, &wstate, 1);
    ok(&["prove", p(&log), p(&r2)], "");
    assert_eq!(relay_check(&k, &log, &r2, &relay_state), Ok(1));
    // The first proof still holds against the state the relay kept.
    assert_eq!(relay_check(&k, &log, &r1, &relay_state), Ok(0));
}

const SERVICE: &str = "rehearsal.invalid/service/inference";

fn sha256(bytes: &[u8]) -> String {
    x0ne_infer::tlog::hex(&Sha256::digest(bytes))
}

/// `service-pins-<serial>.json` in `dir`, which lists the image of each reference, and its
/// signature by the TEST archive key beside it, as the tool reads both.
fn signed_pins(dir: &Path, serial: u64, references: &[&Path]) -> PathBuf {
    let images = references.iter().map(|r| {
        let reference = sha256(&std::fs::read(r).unwrap());
        serde_json::json!({ "version": "0.2.17", "reference_sha256": reference,
            "machine_types": ["a3-highgpu-1g"] })
    });
    let document = serde_json::json!({
        "schema": "x0ne-engine/service-pins/v1", "service": SERVICE, "serial": serial,
        "images": images.collect::<Vec<_>>(),
        "models": [{ "name": "qwen3:8b", "digest_hex": sha256(b"weights") }],
    });
    let path = dir.join(format!("service-pins-{serial}.json"));
    sign(&path, document.to_string().as_bytes());
    path
}

/// `bytes` at `path`, and their signature by the TEST archive key beside them.
fn sign(path: &Path, bytes: &[u8]) {
    let signature = x0ne_infer::archive_key::test_key::sign(bytes, now() as u32);
    std::fs::write(path, bytes).unwrap();
    std::fs::write(path.with_extension("json.sig"), signature).unwrap();
}

const REFERENCE: &str = include_str!("reference/x0ne-cvm-0.2.17.json");

/// `reference` signed in `dir`, laid out as it is served.
fn serve(dir: &Path, reference: &str) -> PathBuf {
    let name = format!("references/{}.json", sha256(reference.as_bytes()));
    let path = dir.join(name);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    sign(&path, reference.as_bytes());
    path
}

/// A log of one reference, `r`, served signed in `dir`, and what logs a document there.
fn pins_log(dir: &Path) -> (Keys, PathBuf, PathBuf) {
    let (k, log, r) = (keys(dir), dir.join("log"), serve(dir, REFERENCE));
    ok(&["append", p(&log), p(&k.log_secret), p(&r)], "");
    (k, log, r)
}

/// Two documents logged and cosigned: a client that reads the log's own files finds the last
/// one, from nothing or from where it stopped, and takes it. In a debug build, whose archive key
/// is the TEST one these documents are signed by.
#[cfg(debug_assertions)]
#[test]
fn documents_of_service_pins_are_logged_and_a_client_takes_the_last() {
    use x0ne_infer::tlog_ops::{Log, PinFile};
    use x0ne_infer::{archive_key, log_range, service_pins};
    let t = tempfile::tempdir().unwrap();
    let (k, log, r) = pins_log(t.path());
    let policy = PinFile::parse(&pin_text(&k)).unwrap().policy().unwrap();
    let client = |state: &service_pins::State| {
        let size = Log::open(&log).unwrap().entries.len() as u64;
        let served = |(i, w)| std::fs::read(log.join(log_range::bundle_path(i, w))).unwrap();
        let bundles: Vec<_> = log_range::bundles(state.size(), size).map(served).collect();
        let note = std::fs::read_to_string(log.join("checkpoint")).unwrap();
        service_pins::advance(state, &note, &bundles, &policy, now()).unwrap()
    };
    let mut state = service_pins::State::first(SERVICE);
    for serial in 1..=2 {
        let document = signed_pins(t.path(), serial, &[&r]);
        let said = ok(&["check-service-pins", p(&log), SERVICE, p(&document)], "");
        assert!(
            said.contains(&format!("document {serial} of {SERVICE}")),
            "{said}"
        );
        assert!(said.contains("image 0.2.17 on a3-highgpu-1g") && said.contains("model qwen3:8b"));
        let before = snapshot(&log);
        let dir = p(t.path());
        let args = [
            "check-signed-service-pins",
            p(&log),
            dir,
            SERVICE,
            p(&document),
        ];
        assert!(ok(&args, "").contains("so is the reference of every image"));
        assert_eq!(snapshot(&log), before);
        let args = [
            "append-service-pins",
            p(&log),
            p(&k.log_secret),
            dir,
            SERVICE,
            p(&document),
        ];
        let said = ok(&args, "");
        assert!(said.contains(&format!("index {serial}")), "{said}");
        cosign_round(
            &k,
            &log,
            &t.path().join("witness-state"),
            if serial == 1 { 0 } else { 2 },
        );
        // What is served, read as a client's first visit reads it: this document, and no
        // longer the one before.
        let pin = write(t.path(), "log.pin", &pin_text(&k));
        let served = |d: &Path| {
            let args = ["verify-service-pins", p(&pin), p(&log), dir, SERVICE, p(d)];
            run(&args, "")
        };
        let verified = served(&document);
        assert_eq!(verified.code, 0, "{}", verified.stderr);
        assert!(verified
            .stdout
            .starts_with(&format!("document {serial} of ")));
        // The document alone is not enough: clients leave out an image whose reference is not
        // served, or not signed, and the log's owner hears of it here.
        let digest = sha256(REFERENCE.as_bytes());
        for lost in [r.clone(), r.with_extension("json.sig")] {
            let bytes = std::fs::read(&lost).unwrap();
            std::fs::remove_file(&lost).unwrap();
            let without = served(&document);
            assert_eq!(without.code, 1, "{}", without.stdout);
            let why = format!("the reference {digest} of image 0.2.17: ");
            assert!(without.stderr.contains(&why), "{}", without.stderr);
            assert!(without.stderr.contains(p(&lost)), "{}", without.stderr);
            std::fs::write(&lost, bytes).unwrap();
        }
        if serial == 2 {
            let before = served(&t.path().join("service-pins-1.json"));
            assert_eq!(before.code, 1);
            assert!(
                before.stderr.contains("not the bytes the log names"),
                "{}",
                before.stderr
            );
        }
        let bytes = std::fs::read(&document).unwrap();
        let read = client(&state);
        assert_eq!(read, client(&service_pins::State::first(SERVICE)));
        assert_eq!(read.passed_over, [""; 0]);
        state = read.state;
        let latest = state.latest().unwrap();
        assert_eq!(latest.serial, serial);
        let signature = std::fs::read(document.with_extension("json.sig")).unwrap();
        let key = archive_key::Anchor::production();
        let taken = service_pins::read(&bytes, &signature, latest, &key, now()).unwrap();
        let reference = std::fs::read(&r).unwrap();
        assert!(taken.image(&reference, "a3-highgpu-1g", now()).is_ok());
    }
}

/// SECURITY: a release build logs no document signed by the TEST archive key.
#[cfg(not(debug_assertions))]
#[test]
fn a_release_build_logs_no_document_of_the_test_key() {
    let t = tempfile::tempdir().unwrap();
    let (k, log, r) = pins_log(t.path());
    let document = signed_pins(t.path(), 1, &[&r]);
    let before = snapshot(&log);
    let (log, secret, document) = (p(&log), p(&k.log_secret), p(&document));
    let dir = p(t.path());
    // What it says is well said: the check is made before the signature, and looks at none.
    ok(&["check-service-pins", log, SERVICE, document], "");
    const WHY: &str = "which is not a subkey of the archive key";
    let args = ["check-signed-service-pins", log, dir, SERVICE, document];
    refused(&args, "", WHY);
    let args = ["append-service-pins", log, secret, dir, SERVICE, document];
    refused(&args, "", WHY);
    assert_eq!(snapshot(Path::new(log)), before);
}

/// SECURITY: a document that clients would pass over or refuse is not logged: an entry cannot
/// be taken back, and a withdrawal they pass over leaves the image accepted without a word.
#[cfg(debug_assertions)]
#[test]
fn a_document_clients_would_not_take_is_not_logged() {
    let t = tempfile::tempdir().unwrap();
    let (k, log, r) = pins_log(t.path());
    let dir = p(t.path());
    let append = |service, document: &Path, why: &str| {
        let before = snapshot(&log);
        let (l, secret, document) = (p(&log), p(&k.log_secret), p(document));
        let args = ["check-signed-service-pins", l, dir, service, document];
        refused(&args, "", why);
        let args = ["append-service-pins", l, secret, dir, service, document];
        refused(&args, "", why);
        assert_eq!(snapshot(&log), before, "{why}");
    };
    let check = |service, document: &Path, why: &str| {
        refused(
            &["check-service-pins", p(&log), service, p(document)],
            "",
            why,
        );
        append(service, document, why);
    };
    let first = signed_pins(t.path(), 1, &[&r]);
    // What is on its way out says when, to the second.
    let until = "\"accepted_until_unix\":1798653601,\"machine_types\"";
    let text = std::fs::read_to_string(&first).unwrap();
    let out = write(
        t.path(),
        "out.json",
        &text.replacen("\"machine_types\"", until, 1),
    );
    let said = ok(&["check-service-pins", p(&log), SERVICE, p(&out)], "");
    assert!(
        said.contains("on a3-highgpu-1g, until 2026-12-30 18:00:01 UTC: "),
        "{said}"
    );
    check(
        "rehearsal.invalid/service/other",
        &first,
        "not for rehearsal.invalid/service/other",
    );
    check(
        SERVICE,
        &signed_pins(t.path(), 2, &[&r]),
        "its number is 2, not 1",
    );
    let unlogged = write(t.path(), "unlogged.json", "{}");
    check(
        SERVICE,
        &signed_pins(t.path(), 1, &[&r, &unlogged]),
        "is not in the log",
    );
    let text = std::fs::read_to_string(signed_pins(t.path(), 1, &[&r])).unwrap();
    sign(&first, text.replacen("models", "model", 1).as_bytes());
    check(SERVICE, &first, "unknown field");
    // A name no entry can carry: said before the document is signed.
    let odd = SERVICE.replacen('/', " ", 1);
    sign(&first, text.replace(SERVICE, &odd).as_bytes());
    check(&odd, &first, "would pass over the entry of document 1");
    // Good, and not signed: by no one, or over other bytes. It is read before it is signed.
    sign(&first, format!("{text}\n").as_bytes());
    std::fs::write(&first, &text).unwrap();
    ok(&["check-service-pins", p(&log), SERVICE, p(&first)], "");
    append(SERVICE, &first, "signature");
    std::fs::remove_file(first.with_extension("json.sig")).unwrap();
    append(SERVICE, &first, "json.sig");
    // Logged, then given again: its number is taken.
    let first = signed_pins(t.path(), 1, &[&r]);
    let args = [
        "append-service-pins",
        p(&log),
        p(&k.log_secret),
        dir,
        SERVICE,
        p(&first),
    ];
    ok(&args, "");
    check(SERVICE, &first, "its number is 1, not 2");
}

/// SECURITY: a document is not logged while a client would refuse the reference of one of its
/// images: that client leaves the image out and tells its user alone. The reference is named by
/// its SHA-256, and the folder it is read in is always asked for.
#[cfg(debug_assertions)]
#[test]
fn a_document_whose_references_clients_would_refuse_is_not_logged() {
    let t = tempfile::tempdir().unwrap();
    let (k, log, _) = pins_log(t.path());
    let dir = p(t.path());
    let logged = |reference: &str| {
        let r = serve(t.path(), reference);
        ok(&["append", p(&log), p(&k.log_secret), p(&r)], "");
        r
    };
    let refuse = |r: &Path, digest: &str, why: &str| {
        let document = signed_pins(t.path(), 1, &[r]);
        let text = std::fs::read_to_string(&document).unwrap();
        let digest_now = sha256(&std::fs::read(r).unwrap());
        sign(&document, text.replace(&digest_now, digest).as_bytes());
        let document = p(&document);
        // Before it is signed, only what it says is looked at.
        ok(&["check-service-pins", p(&log), SERVICE, document], "");
        let before = snapshot(&log);
        let said = format!("the reference {digest} of image 0.2.17: ");
        for args in [
            &["check-signed-service-pins", p(&log), dir, SERVICE, document][..],
            &[
                "append-service-pins",
                p(&log),
                p(&k.log_secret),
                dir,
                SERVICE,
                document,
            ],
        ] {
            refused(args, "", &said);
            refused(args, "", why);
        }
        assert_eq!(snapshot(&log), before, "{why}");
    };
    // A reference that says something else than the document, or that every client refuses.
    let changed = |from: &str, to: &str| {
        assert!(REFERENCE.contains(from), "{from}");
        logged(&REFERENCE.replace(from, to))
    };
    let of = |r: &Path| sha256(&std::fs::read(r).unwrap());
    let r = changed("\"0.2.17\"", "\"0.2.16\"");
    refuse(&r, &of(&r), "it is the one of image 0.2.16");
    let r = changed("a3-highgpu-1g", "a3-highgpu-8g");
    refuse(&r, &of(&r), "it pins no machine type \"a3-highgpu-1g\"");
    let r = changed("\"0.2.17\"", "\"0.0.9\"");
    refuse(&r, &of(&r), "below 0.1, the oldest image");
    let unpinned = include_str!("reference/x0ne-cvm-0.2.4.json");
    let r = logged(&unpinned.replace("\"0.2.4\"", "\"0.2.17\""));
    refuse(&r, &of(&r), "RTMR0 not pinned");
    let r = logged("{\"schema\":\"x0ne-engine/reference/v2\"}");
    refuse(&r, &of(&r), "missing field");
    // The right one, but not served, not signed, signed over other bytes, or others in its place.
    let r = logged(&format!("{REFERENCE}\n"));
    let (digest, signature) = (of(&r), r.with_extension("json.sig"));
    let (bytes, signed) = (
        std::fs::read(&r).unwrap(),
        std::fs::read(&signature).unwrap(),
    );
    std::fs::remove_file(&signature).unwrap();
    refuse(&r, &digest, p(&signature));
    let other = t.path().join("other.json");
    sign(&other, b"other");
    std::fs::copy(other.with_extension("json.sig"), &signature).unwrap();
    refuse(&r, &digest, "its signature: ");
    sign(&r, REFERENCE.as_bytes());
    refuse(&r, &digest, "other bytes are in its place");
    std::fs::write(&r, bytes).unwrap();
    std::fs::write(&signature, signed).unwrap();
    // Served and signed, it is taken; and a command that is given no folder is not run.
    let document = signed_pins(t.path(), 1, &[&r]);
    let (log, secret, document) = (p(&log), p(&k.log_secret), p(&document));
    for args in [
        &["check-signed-service-pins", log, SERVICE, document][..],
        &["append-service-pins", log, secret, SERVICE, document],
        &["verify-service-pins", "log.pin", log, SERVICE, document],
    ] {
        assert_eq!(run(args, "").code, 2, "{args:?}");
    }
    let args = ["append-service-pins", log, secret, dir, SERVICE, document];
    ok(&args, "");
}

/// The name of a log is the log's alone. A cosignature/v1 key named as the
/// origin, with a key and an id of its own, is refused wherever a witness
/// key is taken: by `check-log-pin` on a policy that names it, by `cosign`
/// when it is the witness's own key, by `add-cosignatures` on a line it
/// signed. The tool tells the log's signature from a cosignature by the
/// name, so a checkpoint that held both would meet its quorum and give no
/// proof. One that holds such a line already is said to, by `prove` and by
/// `witness-request`, not that it has no cosignature.
#[test]
fn a_witness_named_as_the_log_is_refused_from_policy_to_proof() {
    const WHY: &str = "carries the log's name";
    let t = tempfile::tempdir().unwrap();
    let k = keys(t.path());
    let log = t.path().join("log");
    let r1 = write(t.path(), "r1.json", "{\"v\":1}\n");
    let namesake_secret = t.path().join("namesake-REHEARSAL.key");
    let namesake = field(
        &ok(&["keygen", "witness", ORIGIN, p(&namesake_secret)], ""),
        "vkey",
    );
    assert_ne!(namesake, k.log_vkey);

    // The policy: one witness, named as the log, quorum 1.
    let pin = write(
        t.path(),
        "log.pin",
        &pin_text(&k).replace(&k.witness_vkey, &namesake),
    );
    refused(&["check-log-pin", p(&pin)], "", WHY);

    ok(&["append", p(&log), p(&k.log_secret), p(&r1)], "");
    let request = ok(&["witness-request", p(&log), "0"], "");
    let state = t.path().join("namesake-state");
    refused(
        &["cosign", p(&namesake_secret), &k.log_vkey, p(&state)],
        &request,
        WHY,
    );
    assert!(!state.exists(), "the refused witness kept a state");

    // A cosignature of that key all the same, valid for this checkpoint,
    // as a witness outside this tool would make it.
    let note = std::fs::read_to_string(log.join("checkpoint")).unwrap();
    let text = note.split_once("\n\n").unwrap().0;
    let signing = ed25519_dalek::SigningKey::from_bytes(&[9; 32]);
    let outside = NoteKey::new(
        ORIGIN,
        KeyKind::CosignatureV1,
        signing.verifying_key().to_bytes(),
    )
    .unwrap();
    let line = x0ne_infer::tlog::sign_line(&format!("{text}\n"), &outside, &signing, 1_800_000_000);
    let line = format!("{}\n", line.trim_end());
    let before = snapshot(&log);
    refused(&["add-cosignatures", p(&log), &outside.vkey()], &line, WHY);
    // Named among other witnesses, with no line of its own: refused too.
    refused(
        &["add-cosignatures", p(&log), &k.witness_vkey, &namesake],
        "",
        WHY,
    );
    assert_eq!(snapshot(&log), before, "a refusal changed the log");
    refused(&["prove", p(&log), p(&r1)], "", "no cosignature");

    // A checkpoint that holds the line already: said for what it is.
    std::fs::write(log.join("checkpoint"), format!("{note}{line}")).unwrap();
    refused(&["prove", p(&log), p(&r1)], "", WHY);
    refused(&["witness-request", p(&log), "0"], "", WHY);
    assert!(
        !transparency::proof_path(&r1).exists(),
        "a proof was written"
    );
}

/// Runs the tool with its standard input left open and nothing written to
/// it, and expects the refusal `why` (exit 1) all the same. A tool that
/// waits for its input instead is killed after 20 s and the test fails.
fn refused_with_input_left_open(args: &[&str], why: &str) {
    use std::time::{Duration, Instant};
    let mut child = Command::new(BIN)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the tool runs");
    // Held until the tool has exited: its input never reaches its end.
    let open = child.stdin.take().unwrap();
    let until = Instant::now() + Duration::from_secs(20);
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= until {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("{args:?} waited on its standard input instead of refusing");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let out = child.wait_with_output().unwrap();
    drop(open);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{args:?}: {stderr}");
    assert!(stderr.contains(why), "{args:?}: {stderr:?} lacks {why:?}");
}

/// A witness key named as the log is refused by `cosign` and by
/// `add-cosignatures` before they read their standard input: the keys on
/// the command line decide it, so on an input left open (a terminal, a
/// pipe whose writer waits) the command answers and exits 1, and does not
/// wait for a request it would refuse. Nothing is written.
#[test]
fn a_witness_named_as_the_log_is_refused_before_the_input_is_read() {
    const WHY: &str = "carries the log's name";
    let t = tempfile::tempdir().unwrap();
    let k = keys(t.path());
    let log = t.path().join("log");
    let r1 = write(t.path(), "r1.json", "{\"v\":1}\n");
    let namesake_secret = t.path().join("namesake-REHEARSAL.key");
    let namesake = field(
        &ok(&["keygen", "witness", ORIGIN, p(&namesake_secret)], ""),
        "vkey",
    );
    ok(&["append", p(&log), p(&k.log_secret), p(&r1)], "");
    let before = snapshot(&log);
    let state = t.path().join("namesake-state");
    refused_with_input_left_open(
        &["cosign", p(&namesake_secret), &k.log_vkey, p(&state)],
        WHY,
    );
    assert!(!state.exists(), "the refused witness kept a state");
    refused_with_input_left_open(
        &["add-cosignatures", p(&log), &k.witness_vkey, &namesake],
        WHY,
    );
    assert_eq!(snapshot(&log), before, "a refusal changed the log");
}

fn write(dir: &Path, name: &str, text: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path
}

#[test]
fn the_tool_refuses_and_leaves_the_log_as_it_was() {
    let t = tempfile::tempdir().unwrap();
    let k = keys(t.path());
    let log = t.path().join("log");
    let wstate = t.path().join("witness-state");
    let r1 = write(t.path(), "r1.json", "{\"v\":1}\n");
    let r2 = write(t.path(), "r2.json", "{\"v\":2}\n");
    ok(&["append", p(&log), p(&k.log_secret), p(&r1)], "");
    cosign_round(&k, &log, &wstate, 0);
    let before = snapshot(&log);
    let wbefore = std::fs::read(&wstate).unwrap();

    // A secret others can read is not used.
    std::fs::set_permissions(&k.log_secret, std::fs::Permissions::from_mode(0o644)).unwrap();
    refused(
        &["append", p(&log), p(&k.log_secret), p(&r2)],
        "",
        "readable",
    );
    std::fs::set_permissions(&k.log_secret, std::fs::Permissions::from_mode(0o600)).unwrap();
    // A witness key does not sign the log; another log key does not sign this one.
    refused(
        &["append", p(&log), p(&k.witness_secret), p(&r2)],
        "",
        "not a log key",
    );
    let other = t.path().join("other-REHEARSAL.key");
    ok(
        &["keygen", "log", "rehearsal.x0ne.invalid/other", p(&other)],
        "",
    );
    refused(&["append", p(&log), p(&other), p(&r2)], "", "origin");
    // The same reference twice.
    refused(
        &["append", p(&log), p(&k.log_secret), p(&r1)],
        "",
        "already in the log",
    );
    refused(
        &["append", p(&log), p(&k.log_secret), p(&r2), p(&r2)],
        "",
        "twice",
    );
    // Not in the log: no proof.
    refused(&["prove", p(&log), p(&r2)], "", "not in the log");
    assert_eq!(snapshot(&log), before, "a refusal changed the log");

    // The witness: a request from a size it has not cosigned (409 in tlog-witness).
    let request = ok(&["witness-request", p(&log), "0"], "");
    refused(
        &["cosign", p(&k.witness_secret), &k.log_vkey, p(&wstate)],
        &request,
        "last cosigned size is 1",
    );
    // A checkpoint the pinned log did not sign.
    let fresh = t.path().join("fresh-state");
    let other_vkey = NoteKey::parse(&k.witness_vkey).unwrap();
    let wrong_log = NoteKey::new(ORIGIN, KeyKind::Ed25519, other_vkey.public_key())
        .unwrap()
        .vkey();
    refused(
        &["cosign", p(&k.witness_secret), &wrong_log, p(&fresh)],
        &ok(&["witness-request", p(&log), "0"], ""),
        "log",
    );
    assert!(
        !fresh.exists(),
        "a refused cosignature left a witness state"
    );
    // A consistency proof that does not lead to the checkpoint.
    ok(&["append", p(&log), p(&k.log_secret), p(&r2)], "");
    let before = snapshot(&log);
    let request = ok(&["witness-request", p(&log), "1"], "");
    let tampered = tamper_proof_line(&request);
    refused(
        &["cosign", p(&k.witness_secret), &k.log_vkey, p(&wstate)],
        &tampered,
        "consistency",
    );
    assert_eq!(std::fs::read(&wstate).unwrap(), wbefore);
    // A cosignature line that does not verify under the key it names.
    let line = ok(
        &["cosign", p(&k.witness_secret), &k.log_vkey, p(&wstate)],
        &request,
    );
    let forged = forge(&line);
    refused(
        &["add-cosignatures", p(&log), &k.witness_vkey],
        &forged,
        "does not verify",
    );
    // A line of a witness not named on the command line.
    let w2 = t.path().join("w2-REHEARSAL.key");
    let w2v = field(
        &ok(
            &["keygen", "witness", "rehearsal.x0ne.invalid/w2", p(&w2)],
            "",
        ),
        "vkey",
    );
    refused(&["add-cosignatures", p(&log), &w2v], &line, "not named");
    assert_eq!(snapshot(&log), before, "a refusal changed the log");

    // Entries that do not give the checkpoint's root: the log is not used.
    ok(&["add-cosignatures", p(&log), &k.witness_vkey], &line);
    let bundle = log.join("tile/entries/000.p/2");
    let mut b = std::fs::read(&bundle).unwrap();
    let last = b.len() - 2;
    b[last] ^= 1;
    std::fs::write(&bundle, &b).unwrap();
    let r3 = write(t.path(), "r3.json", "{\"v\":3}\n");
    refused(&["append", p(&log), p(&k.log_secret), p(&r3)], "", "root");
    refused(&["prove", p(&log), p(&r2)], "", "root");
}

/// The add-checkpoint request with the first proof hash changed.
fn tamper_proof_line(request: &str) -> String {
    let mut lines: Vec<String> = request.split('\n').map(String::from).collect();
    assert!(lines[0].starts_with("old "), "{request}");
    assert!(!lines[1].is_empty(), "no consistency proof in {request:?}");
    let mut raw = base64_decode(&lines[1]);
    raw[0] ^= 1;
    lines[1] = base64_encode(&raw);
    lines.join("\n")
}

/// A cosignature line with one byte of its signature changed.
fn forge(line: &str) -> String {
    let (head, sig) = line.trim_end().rsplit_once(' ').unwrap();
    let mut raw = base64_decode(sig);
    let last = raw.len() - 1;
    raw[last] ^= 1;
    format!("{head} {}\n", base64_encode(&raw))
}

fn base64_decode(s: &str) -> Vec<u8> {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.decode(s).unwrap()
}

fn base64_encode(b: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(b)
}

#[test]
fn verify_refuses_a_reference_the_pinned_log_does_not_show() {
    let t = tempfile::tempdir().unwrap();
    let k = keys(t.path());
    let log = t.path().join("log");
    let r1 = write(t.path(), "r1.json", "{\"v\":1}\n");
    ok(&["append", p(&log), p(&k.log_secret), p(&r1)], "");
    cosign_round(&k, &log, &t.path().join("ws"), 0);
    ok(&["prove", p(&log), p(&r1)], "");
    let pin = write(t.path(), "log.pin", &pin_text(&k));
    ok(&["verify", p(&pin), p(&r1), p(&log)], "");
    // The same bytes changed: the proof leads from another entry.
    let proof = std::fs::read(transparency::proof_path(&r1)).unwrap();
    let r1b = write(t.path(), "r1b.json", "{\"v\":9}\n");
    std::fs::write(transparency::proof_path(&r1b), proof).unwrap();
    refused(
        &["verify", p(&pin), p(&r1b), p(&log)],
        "",
        "not shown in the log",
    );
    // A pin of another witness: the cosignature does not count.
    let other = t.path().join("w9-REHEARSAL.key");
    let w9 = field(&ok(&["keygen", "witness", WITNESS, p(&other)], ""), "vkey");
    let pin9 = write(
        t.path(),
        "log9.pin",
        &pin_text(&k).replace(&k.witness_vkey, &w9),
    );
    refused(&["verify", p(&pin9), p(&r1), p(&log)], "", "cosign");
    // A pin the relay would not take.
    let bad = write(
        t.path(),
        "bad.pin",
        &pin_text(&k).replace("quorum 1", "quorum 2"),
    );
    refused(&["verify", p(&bad), p(&r1), p(&log)], "", "quorum");
}

/// `verify … --tlog-proof <file>`: the proof is read there, as the relay's
/// flag reads it, and nowhere else; a link named there is refused, and an
/// error names the file read. Without it, `<reference>.tlog-proof`.
#[test]
fn verify_reads_the_proof_named_by_tlog_proof() {
    let t = tempfile::tempdir().unwrap();
    let k = keys(t.path());
    let log = t.path().join("log");
    let r1 = write(t.path(), "r1.json", "{\"v\":1}\n");
    ok(&["append", p(&log), p(&k.log_secret), p(&r1)], "");
    cosign_round(&k, &log, &t.path().join("ws"), 0);
    ok(&["prove", p(&log), p(&r1)], "");
    let pin = write(t.path(), "log.pin", &pin_text(&k));
    let beside = transparency::proof_path(&r1);
    let elsewhere = t.path().join("proofs").join("r1.json.tlog-proof");
    std::fs::create_dir_all(elsewhere.parent().unwrap()).unwrap();
    std::fs::rename(&beside, &elsewhere).unwrap();
    refused(&["verify", p(&pin), p(&r1), p(&log)], "", p(&beside));
    let out = ok(
        &[
            "verify",
            p(&pin),
            p(&r1),
            p(&log),
            "--tlog-proof",
            p(&elsewhere),
        ],
        "",
    );
    assert!(out.starts_with("logged: "), "{out}");
    // The log's directory is optional before the flag too.
    let missing = t.path().join("proofs").join("absent.tlog-proof");
    refused(
        &["verify", p(&pin), p(&r1), "--tlog-proof", p(&missing)],
        "",
        p(&missing),
    );
    let link = t.path().join("proofs").join("link.tlog-proof");
    std::os::unix::fs::symlink(&elsewhere, &link).unwrap();
    refused(
        &["verify", p(&pin), p(&r1), p(&log), "--tlog-proof", p(&link)],
        "",
        "not a regular file",
    );
}

/// The refresh a log runs before its cosignatures pass the pinned maximum
/// age: the same checkpoint sent again (`old` = its size, no proof), and
/// each witness's newer cosignature replaces its older one. No log key.
#[test]
fn a_newer_cosignature_replaces_the_older_one_of_the_same_witness() {
    use x0ne_infer::tlog_ops::{cosign, Log, Secret};
    let t = tempfile::tempdir().unwrap();
    let k = keys(t.path());
    let log_dir = t.path().join("log");
    let r1 = write(t.path(), "r1.json", "{\"v\":1}\n");
    ok(&["append", p(&log_dir), p(&k.log_secret), p(&r1)], "");
    let witness = Secret::read(&k.witness_secret).unwrap();
    let log_key = NoteKey::parse(&k.log_vkey).unwrap();
    let wkey = NoteKey::parse(&k.witness_vkey).unwrap();
    let state = t.path().join("ws");
    let mut log = Log::open(&log_dir).unwrap();
    let request = log.witness_request(0).unwrap();
    let old = cosign(&witness, &log_key, &state, &request, 1_000).unwrap();
    assert_eq!(
        log.add_cosignatures(std::slice::from_ref(&wkey), &old),
        Ok(1)
    );
    let request = log.witness_request(1).unwrap();
    assert!(request.starts_with("old 1\n\n"), "{request}");
    let new = cosign(&witness, &log_key, &state, &request, 2_000).unwrap();
    assert_eq!(
        log.add_cosignatures(std::slice::from_ref(&wkey), &new),
        Ok(1)
    );
    // An older one never replaces a newer one.
    assert_eq!(
        log.add_cosignatures(std::slice::from_ref(&wkey), &old),
        Ok(0)
    );
    let note = std::fs::read_to_string(log_dir.join("checkpoint")).unwrap();
    let n = x0ne_infer::tlog::parse_note(&note).unwrap();
    let times: Vec<Option<u64>> = x0ne_infer::tlog::open_note(&n, &[log_key, wkey])
        .unwrap()
        .into_iter()
        .map(|v| v.time)
        .collect();
    assert_eq!(times, vec![None, Some(2_000)], "{note}");
}

/// Every file under `from`, copied under `to`.
fn copy_tree(from: &Path, to: &Path) {
    for (path, bytes) in snapshot(from) {
        let dest = to.join(path.strip_prefix(from).unwrap());
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::write(dest, bytes).unwrap();
    }
}

/// SECURITY: a witness cosigns one history of a log. Two add-checkpoint
/// requests from the size it last cosigned, each growing the log by a
/// different entry, reach it at the same instant: one is cosigned, the other
/// refused with 409, round after round, and the state it keeps is the
/// checkpoint it cosigned.
#[test]
fn a_witness_cosigns_one_of_two_forks_sent_at_once() {
    use std::sync::Barrier;
    use x0ne_infer::tlog_ops::{cosign, Log, Secret};
    let t = tempfile::tempdir().unwrap();
    let log_key = Secret::generate(ORIGIN, KeyKind::Ed25519).unwrap();
    let witness = Secret::generate(WITNESS, KeyKind::CosignatureV1).unwrap();
    let base = t.path().join("base");
    let mut log = Log::open(&base).unwrap();
    log.append(&log_key, &[b"r1".to_vec()]).unwrap();
    let state = t.path().join("witness/state");
    std::fs::create_dir_all(state.parent().unwrap()).unwrap();
    let request = log.witness_request(0).unwrap();
    cosign(&witness, &log_key.key, &state, &request, 1).unwrap();
    let cosigned = std::fs::read(&state).unwrap();
    // (the add-checkpoint request from size 1, the checkpoint text) of a fork.
    let fork = |name: &str, entry: &[u8]| {
        let dir = t.path().join(name);
        copy_tree(&base, &dir);
        let mut l = Log::open(&dir).unwrap();
        l.append(&log_key, &[entry.to_vec()]).unwrap();
        let note = l.note.clone().unwrap();
        let (text, _) = note.split_once("\n\n").unwrap();
        (l.witness_request(1).unwrap(), format!("{text}\n"))
    };
    let forks = [fork("a", b"r2-a"), fork("b", b"r2-b")];
    assert_ne!(forks[0].1, forks[1].1);
    const ROUNDS: usize = 100;
    let (mut both, mut neither, mut other_state) = (0, 0, 0);
    let mut not_409: Vec<String> = Vec::new();
    for _ in 0..ROUNDS {
        std::fs::write(&state, &cosigned).unwrap();
        let barrier = Barrier::new(2);
        let results: Vec<Result<String, String>> = std::thread::scope(|s| {
            let handles: Vec<_> = forks
                .iter()
                .map(|(request, _)| {
                    let (barrier, witness, log_key, state) = (&barrier, &witness, &log_key, &state);
                    s.spawn(move || {
                        barrier.wait();
                        cosign(witness, &log_key.key, state, request, 2)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        match results.iter().position(Result::is_ok) {
            None => neither += 1,
            Some(_) if results.iter().all(Result::is_ok) => both += 1,
            Some(w) => {
                let lost = results[1 - w].as_ref().unwrap_err();
                if !lost.contains("409") {
                    not_409.push(lost.clone());
                }
                if std::fs::read_to_string(&state).unwrap() != forks[w].1 {
                    other_state += 1;
                }
            }
        }
    }
    not_409.truncate(3);
    assert_eq!(
        (both, neither, other_state, not_409.len()),
        (0, 0, 0, 0),
        "of {ROUNDS} rounds: {both} with both forks cosigned, {neither} with neither, \
         {other_state} with a state other than the checkpoint cosigned; losers refused \
         other than with 409: {not_409:?}"
    );
}

/// SECURITY: a log is signed by one key. A second key made under the log's
/// origin, in another file, does not append to it: the checkpoint on disk
/// does not verify under that key, and nothing is written. The log's own
/// key appends after that refusal.
#[test]
fn another_key_under_the_logs_origin_does_not_append() {
    let t = tempfile::tempdir().unwrap();
    let k = keys(t.path());
    let log = t.path().join("log");
    let r1 = write(t.path(), "r1.json", "{\"v\":1}\n");
    let r2 = write(t.path(), "r2.json", "{\"v\":2}\n");
    ok(&["append", p(&log), p(&k.log_secret), p(&r1)], "");
    cosign_round(&k, &log, &t.path().join("ws"), 0);
    let twin = t.path().join("twin-REHEARSAL.key");
    let twin_vkey = field(&ok(&["keygen", "log", ORIGIN, p(&twin)], ""), "vkey");
    assert_ne!(twin_vkey, k.log_vkey);
    let before = snapshot(&log);
    refused(
        &["append", p(&log), p(&twin), p(&r2)],
        "",
        "does not verify under this key",
    );
    assert_eq!(snapshot(&log), before, "a refusal changed the log");
    let out = ok(&["append", p(&log), p(&k.log_secret), p(&r2)], "");
    assert!(out.contains("index 1"), "{out}");
}

/// A log of one entry, its key and a witness key, in a new directory.
fn one_entry_log() -> (
    tempfile::TempDir,
    x0ne_infer::tlog_ops::Log,
    x0ne_infer::tlog_ops::Secret,
    x0ne_infer::tlog_ops::Secret,
) {
    use x0ne_infer::tlog_ops::{Log, Secret};
    let t = tempfile::tempdir().unwrap();
    let log_key = Secret::generate(ORIGIN, KeyKind::Ed25519).unwrap();
    let witness = Secret::generate(WITNESS, KeyKind::CosignatureV1).unwrap();
    let mut log = Log::open(&t.path().join("log")).unwrap();
    log.append(&log_key, &[b"r1".to_vec()]).unwrap();
    (t, log, log_key, witness)
}

/// The checkpoint text of the log's signed note.
fn checkpoint_text(log: &x0ne_infer::tlog_ops::Log) -> String {
    let note = log.note.clone().unwrap();
    format!("{}\n", note.split_once("\n\n").unwrap().0)
}

/// SECURITY: a witness's state, and a log's checkpoint, are written through
/// no link planted beside them: a symbolic link at `<state>.tmp` or
/// `<log>/checkpoint.tmp`, naming another file, is not followed (the log
/// removes its own; the witness writes through a temporary of a name of its
/// own), and that file is left as it was. A state in directories that do
/// not exist yet is written once they are made.
#[test]
fn a_planted_temporary_is_not_followed() {
    use std::os::unix::fs::symlink;
    use x0ne_infer::tlog_ops::cosign;
    let (t, mut log, log_key, witness) = one_entry_log();
    let victim = t.path().join("victim");
    std::fs::write(&victim, "not the witness's\n").unwrap();
    let state = t.path().join("w/state");
    std::fs::create_dir_all(state.parent().unwrap()).unwrap();
    symlink(&victim, t.path().join("w/state.tmp")).unwrap();
    let request = log.witness_request(0).unwrap();
    cosign(&witness, &log_key.key, &state, &request, 1).unwrap();
    assert_eq!(
        std::fs::read_to_string(&victim).unwrap(),
        "not the witness's\n",
        "the state was written through <state>.tmp"
    );
    assert!(std::fs::symlink_metadata(&state).unwrap().is_file());
    assert_eq!(
        std::fs::read_to_string(&state).unwrap(),
        checkpoint_text(&log)
    );

    let dir = t.path().join("log");
    symlink(&victim, dir.join("checkpoint.tmp")).unwrap();
    log.append(&log_key, &[b"r2".to_vec()]).unwrap();
    assert_eq!(
        std::fs::read_to_string(&victim).unwrap(),
        "not the witness's\n",
        "the checkpoint was written through checkpoint.tmp"
    );
    assert!(std::fs::symlink_metadata(dir.join("checkpoint"))
        .unwrap()
        .is_file());

    let deep = t.path().join("new/a/b/state");
    let request = log.witness_request(0).unwrap();
    cosign(&witness, &log_key.key, &deep, &request, 2).unwrap();
    assert_eq!(
        std::fs::read_to_string(&deep).unwrap(),
        checkpoint_text(&log)
    );
}

/// SECURITY: one state file, one lock. A state named through a symbolic
/// link is refused and nothing changes: its lock would be the link's, beside
/// the state's own, and its new state would replace the link, so two
/// requests from the same size, one by each name, would both be cosigned.
#[test]
fn a_state_named_through_a_link_is_refused() {
    use std::os::unix::fs::symlink;
    use x0ne_infer::tlog_ops::cosign;
    let (t, mut log, log_key, witness) = one_entry_log();
    let state = t.path().join("w/state");
    let request = log.witness_request(0).unwrap();
    cosign(&witness, &log_key.key, &state, &request, 1).unwrap();
    log.append(&log_key, &[b"r2".to_vec()]).unwrap();
    let link = t.path().join("w/link");
    symlink("state", &link).unwrap();
    let before = std::fs::read(&state).unwrap();
    let request = log.witness_request(1).unwrap();
    let got = cosign(&witness, &log_key.key, &link, &request, 2);
    assert!(
        got.as_ref().is_err_and(|e| e.contains("symbolic link")),
        "{got:?}"
    );
    assert!(std::fs::symlink_metadata(&link)
        .unwrap()
        .file_type()
        .is_symlink());
    assert_eq!(std::fs::read(&state).unwrap(), before);
    assert!(!t.path().join("w/link.lock").exists());
    cosign(&witness, &log_key.key, &state, &request, 2).unwrap();
    assert_eq!(
        std::fs::read_to_string(&state).unwrap(),
        checkpoint_text(&log)
    );
}

/// SECURITY: the lock is a regular file. Anything else at `<state>.lock`
/// (here a named pipe, which opens and locks) is refused, and no state is
/// written.
#[test]
fn a_lock_that_is_not_a_regular_file_is_refused() {
    use x0ne_infer::tlog_ops::cosign;
    let (t, log, log_key, witness) = one_entry_log();
    let state = t.path().join("w/state");
    std::fs::create_dir_all(state.parent().unwrap()).unwrap();
    let made = Command::new("mkfifo")
        .arg(t.path().join("w/state.lock"))
        .status()
        .unwrap();
    assert!(made.success());
    let request = log.witness_request(0).unwrap();
    let got = cosign(&witness, &log_key.key, &state, &request, 1);
    assert!(
        got.as_ref()
            .is_err_and(|e| e.contains("not a regular file")),
        "{got:?}"
    );
    assert!(!state.exists());
}

/// SECURITY: a log is written from the state on disk, never from an older
/// copy. Two handles opened at the same size: once one has appended, the
/// other's append and its addition of a cosignature of the older
/// checkpoint are refused, and the log stays as the first left it.
#[test]
fn a_log_handle_older_than_the_log_writes_nothing() {
    use x0ne_infer::tlog_ops::{cosign, Log};
    let (t, log, log_key, witness) = one_entry_log();
    let dir = t.path().join("log");
    let line = cosign(
        &witness,
        &log_key.key,
        &t.path().join("w/state"),
        &log.witness_request(0).unwrap(),
        1,
    )
    .unwrap();
    let mut a = Log::open(&dir).unwrap();
    let mut b = Log::open(&dir).unwrap();
    b.append(&log_key, &[b"r2".to_vec()]).unwrap();
    let after = snapshot(&dir);
    let got = a.add_cosignatures(std::slice::from_ref(&witness.key), &line);
    assert!(
        got.as_ref().is_err_and(|e| e.contains("changed since")),
        "a cosignature of the older checkpoint: {got:?}"
    );
    let got = a.append(&log_key, &[b"x".to_vec(), b"y".to_vec()]);
    assert!(
        got.as_ref().is_err_and(|e| e.contains("changed since")),
        "an append from the older size: {got:?}"
    );
    assert_eq!(snapshot(&dir), after, "the log changed");
    assert_eq!(Log::open(&dir).unwrap().size(), 2);
}

/// SECURITY: of two appends from one size sent at the same instant, with
/// batches of different sizes, one is written and the other refused, round
/// after round; the log then opens, and its checkpoint is the winner's.
#[test]
fn two_appends_sent_at_once_one_is_written() {
    use std::sync::Barrier;
    use x0ne_infer::tlog_ops::Log;
    let (t, _, log_key, _) = one_entry_log();
    let base = t.path().join("log");
    const ROUNDS: usize = 50;
    let (mut both, mut neither, mut broken) = (0, 0, Vec::new());
    for round in 0..ROUNDS {
        let dir = t.path().join(format!("round-{round}"));
        copy_tree(&base, &dir);
        let batches: [Vec<Vec<u8>>; 2] =
            [vec![b"a2".to_vec()], vec![b"b2".to_vec(), b"b3".to_vec()]];
        let barrier = Barrier::new(2);
        let results: Vec<Result<(Vec<u64>, String), String>> = std::thread::scope(|s| {
            let handles: Vec<_> = batches
                .iter()
                .map(|batch| {
                    let (barrier, log_key, dir) = (&barrier, &log_key, &dir);
                    s.spawn(move || {
                        let mut log = Log::open(dir).unwrap();
                        barrier.wait();
                        log.append(log_key, batch)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        match results.iter().filter(|r| r.is_ok()).count() {
            0 => neither += 1,
            2 => both += 1,
            _ => {
                let won = results.iter().find_map(|r| r.as_ref().ok()).unwrap();
                match Log::open(&dir) {
                    Ok(l) if l.note.as_deref() == Some(won.1.as_str()) => {}
                    Ok(_) => {
                        broken.push(format!("round {round}: the checkpoint is not the winner's"))
                    }
                    Err(e) => broken.push(format!("round {round}: {e}")),
                }
            }
        }
    }
    broken.truncate(3);
    assert_eq!(
        (both, neither, broken.len()),
        (0, 0, 0),
        "of {ROUNDS} rounds: {both} with both appends written, {neither} with neither; {broken:?}"
    );
}

/// SECURITY: `add-cosignatures` waiting on its standard input while the log
/// grows does not take it back: the cosignature of the older checkpoint is
/// refused, and the checkpoint stays the newer one.
#[test]
fn add_cosignatures_does_not_take_the_log_back() {
    let t = tempfile::tempdir().unwrap();
    let k = keys(t.path());
    let log = t.path().join("log");
    let r1 = write(t.path(), "r1.json", "{\"v\":1}\n");
    let r2 = write(t.path(), "r2.json", "{\"v\":2}\n");
    ok(&["append", p(&log), p(&k.log_secret), p(&r1)], "");
    let request = ok(&["witness-request", p(&log), "0"], "");
    let line = ok(
        &[
            "cosign",
            p(&k.witness_secret),
            &k.log_vkey,
            p(&t.path().join("ws")),
        ],
        &request,
    );
    let mut child = Command::new(BIN)
        .args(["add-cosignatures", p(&log), &k.witness_vkey])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // It opens the log, then waits on its standard input.
    wait_reading_stdin(child.id());
    ok(&["append", p(&log), p(&k.log_secret), p(&r2)], "");
    let after = snapshot(&log);
    child
        .stdin
        .take()
        .unwrap()
        .write_all(line.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(
        out.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(snapshot(&log), after, "the checkpoint went back");
}

/// Waits until `pid` is blocked reading its standard input, as
/// `/proc/<pid>/syscall` shows it (`read` on descriptor 0):
/// `add-cosignatures` reads the log before its input, so it has read the
/// log by then. Elsewhere than Linux on x86_64 or aarch64, half a second.
fn wait_reading_stdin(pid: u32) {
    use std::time::{Duration, Instant};
    let read = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "0 0x0 "
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        "63 0x0 "
    } else {
        std::thread::sleep(Duration::from_millis(500));
        return;
    };
    let path = format!("/proc/{pid}/syscall");
    let until = Instant::now() + Duration::from_secs(30);
    loop {
        let now = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        if now.starts_with(read) {
            return;
        }
        assert!(
            Instant::now() < until,
            "{pid} never read its standard input: {now}"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// SECURITY: the log's lock is a regular file of the user running the
/// tool, opened without following a link. A `<log>/.lock` that is a
/// symbolic link, a named pipe or a file of another owner refuses `append`
/// and `add-cosignatures`, and nothing is written, the link's target
/// included.
#[test]
fn a_log_lock_that_is_not_the_users_regular_file_is_refused() {
    use std::os::unix::fs::MetadataExt as _;
    let t = tempfile::tempdir().unwrap();
    let k = keys(t.path());
    let log = t.path().join("log");
    let r1 = write(t.path(), "r1.json", "{\"v\":1}\n");
    let r2 = write(t.path(), "r2.json", "{\"v\":2}\n");
    ok(&["append", p(&log), p(&k.log_secret), p(&r1)], "");
    let request = ok(&["witness-request", p(&log), "0"], "");
    let line = ok(
        &[
            "cosign",
            p(&k.witness_secret),
            &k.log_vkey,
            p(&t.path().join("ws")),
        ],
        &request,
    );
    let target = write(t.path(), "target", "untouched\n");
    let me = std::fs::metadata(&target).unwrap().uid();
    let lock = log.join(".lock");
    for (kind, why) in [
        ("link", "symbolic link"),
        ("pipe", "not a regular file"),
        ("owner", "not by this user"),
    ] {
        std::fs::remove_file(&lock).unwrap();
        match kind {
            "link" => std::os::unix::fs::symlink(&target, &lock).unwrap(),
            "pipe" => assert!(Command::new("mkfifo")
                .arg(&lock)
                .status()
                .unwrap()
                .success()),
            _ => {
                std::fs::write(&lock, b"").unwrap();
                if let Err(e) = std::os::unix::fs::chown(&lock, Some(me + 1), None) {
                    // Only root makes a file of another owner.
                    assert_ne!(me, 0, "chown as root: {e}");
                    eprintln!("chown: {e}: a lock of another owner is not exercised here");
                    continue;
                }
            }
        }
        let before = snapshot(&log);
        refused(&["append", p(&log), p(&k.log_secret), p(&r2)], "", why);
        refused(&["add-cosignatures", p(&log), &k.witness_vkey], &line, why);
        assert_eq!(snapshot(&log), before, "{kind}");
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "untouched\n",
            "{kind}"
        );
    }
}

/// `check-log-pin` refuses a pin file whose location the HTTP client would
/// refuse: a build that pinned it could never read its log.
#[test]
fn check_log_pin_refuses_a_location_no_client_can_ask() {
    let t = tempfile::tempdir().unwrap();
    let k = keys(t.path());
    let file = t.path().join("log.pin");
    let good = pin_text(&k);
    std::fs::write(&file, &good).unwrap();
    let out = ok(&["check-log-pin", p(&file)], "");
    assert!(out.starts_with("check-log-pin: SHA-256 "), "{out}");
    for port in [":99999", ":0", ":65536"] {
        let bad = good.replace(
            "https://rehearsal.x0ne.invalid/",
            &format!("https://rehearsal.x0ne.invalid{port}/"),
        );
        assert_ne!(bad, good);
        std::fs::write(&file, bad).unwrap();
        let o = run(&["check-log-pin", p(&file)], "");
        assert_eq!(o.code, 1, "{port}: {}{}", o.stdout, o.stderr);
        assert!(
            o.stderr.contains("pinned log: ") && o.stderr.contains("port"),
            "{port}: {}",
            o.stderr
        );
        assert_eq!(o.stdout, "", "{port}");
    }
}

/// `check-log-pin` reads the location with the parser of the client that
/// asks the log: a host that parser refuses, or reads as another host, is
/// refused; an IPv4 address and a name are taken.
#[test]
fn check_log_pin_reads_the_host_as_the_client_does() {
    let t = tempfile::tempdir().unwrap();
    let k = keys(t.path());
    let file = t.path().join("log.pin");
    let good = pin_text(&k);
    let at = |host: &str| {
        let text = good.replace(
            "https://rehearsal.x0ne.invalid/",
            &format!("https://{host}/"),
        );
        assert_ne!(text, good);
        text
    };
    for host in ["192.0.2.7", "203.0.113.255:8443", "log-1.x0ne.example"] {
        std::fs::write(&file, at(host)).unwrap();
        let out = ok(&["check-log-pin", p(&file)], "");
        assert!(out.starts_with("check-log-pin: SHA-256 "), "{host}: {out}");
    }
    for host in ["256.0.0.1", "999999999999", "log.09", "0x7f.1"] {
        std::fs::write(&file, at(host)).unwrap();
        let o = run(&["check-log-pin", p(&file)], "");
        assert_eq!(o.code, 1, "{host}: {}{}", o.stdout, o.stderr);
        assert!(
            o.stderr.contains("pinned log: ") && o.stderr.contains("host"),
            "{host}: {}",
            o.stderr
        );
        assert_eq!(o.stdout, "", "{host}");
    }
}

// ---- consistency: the add-checkpoint bodies of a client that kept a smaller checkpoint.

/// The reference of the 2026-10-18 run with RTMR0 pinned: one the SDK admits.
const SDK_REFERENCE: &[u8] = include_bytes!("run_fixtures/x0ne-cvm-0.2.3-rtmr0-pinned.json");

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

/// The secret file of a TEST key of `transparency::test_log`: its seed is
/// derived from a public string, so anyone can sign with it. Never a real key.
fn test_secret(dir: &Path, key: &NoteKey, label: &str) -> PathBuf {
    let kind = match key.kind {
        KeyKind::Ed25519 => x0ne_infer::tlog::SIG_ED25519,
        KeyKind::CosignatureV1 => x0ne_infer::tlog::SIG_COSIGNATURE_V1,
    };
    let mut raw = vec![kind];
    raw.extend_from_slice(transparency::test_log::secret(label).as_bytes());
    let text = format!(
        "PRIVATE+KEY+{}+{:08x}+{}\n",
        key.name,
        key.id,
        base64_encode(&raw)
    );
    let path = write(dir, &format!("{label}-TEST.key"), &text);
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    path
}

/// The TEST log, the one x0ne-sdk pins with `test-anchor`, run by this tool
/// in `<dir>/log`: appended, cosigned by the TEST witness through the
/// witness protocol's request, and the first reference proven against each
/// new checkpoint, as the operator runs the real one.
struct TestLogRun {
    keys: Keys,
    log: PathBuf,
    state: PathBuf,
    pin: PathBuf,
    /// The first reference logged: its `.tlog-proof` is against the
    /// current checkpoint.
    reference: PathBuf,
    /// The cosigned checkpoint of each size: `notes[k - 1]` has size k.
    notes: Vec<String>,
}

impl TestLogRun {
    fn new(dir: &Path) -> Self {
        use transparency::test_log;
        std::fs::create_dir_all(dir).unwrap();
        let (log_key, witness_key) = (test_log::log_key(), test_log::witness_key());
        let keys = Keys {
            log_secret: test_secret(dir, &log_key, "log"),
            log_vkey: log_key.vkey(),
            witness_secret: test_secret(dir, &witness_key, "witness"),
            witness_vkey: witness_key.vkey(),
        };
        let pin = write(
            dir,
            "log.pin",
            &format!(
                "# the TEST log\norigin {}\nlog {}\nwitness {}\nquorum 1\nmax-age {}\n\
                 tiles https://test.invalid/x0ne-engine/tlog/\n",
                test_log::ORIGIN,
                keys.log_vkey,
                keys.witness_vkey,
                test_log::MAX_AGE_S
            ),
        );
        TestLogRun {
            keys,
            log: dir.join("log"),
            state: dir.join("witness-state"),
            pin,
            reference: dir.join("reference-1.json"),
            notes: Vec::new(),
        }
    }

    fn size(&self) -> u64 {
        self.notes.len() as u64
    }

    /// One more reference, cosigned; the first reference proven again.
    fn grow(&mut self, bytes: &[u8]) {
        let dir = self.log.parent().unwrap().to_path_buf();
        let file = dir.join(format!("reference-{}.json", self.size() + 1));
        std::fs::write(&file, bytes).unwrap();
        ok(
            &["append", p(&self.log), p(&self.keys.log_secret), p(&file)],
            "",
        );
        cosign_round(&self.keys, &self.log, &self.state, self.size());
        ok(&["prove", p(&self.log), p(&self.reference)], "");
        self.notes
            .push(std::fs::read_to_string(self.log.join("checkpoint")).unwrap());
    }
}

/// The SDK's admission of a reference against the checkpoint a client kept
/// (`attest::admit_reference_under_test_keys`: what OP_VERIFY_KEY runs for
/// `"reference_keys": "test"`, `memory` its `tlog_checkpoint`, `consistency`
/// its `tlog_consistency`). The sizes remembered before and kept after.
fn sdk_admits(
    reference: &Path,
    memory: &str,
    consistency: Option<&str>,
) -> Result<(Option<u64>, u64), x0ne_sdk::attest::Refusal> {
    use x0ne_sdk::attest::{self, LogMemory, SignedReference};
    let json = std::fs::read(reference).unwrap();
    let proof = std::fs::read_to_string(transparency::proof_path(reference)).unwrap();
    let at = now();
    let (signature, _) = attest::sign_reference_under_test_keys(&json, at);
    let mut kept = LogMemory::from_note(memory);
    let a = attest::admit_reference_under_test_keys(
        &SignedReference {
            json: &json,
            signature: &signature,
            tlog_proof: &proof,
        },
        &mut kept,
        consistency,
        at,
    )?;
    let m = &a.provenance()["log"]["memory"];
    Ok((m["before"].as_u64(), m["kept"].as_u64().unwrap()))
}

/// The sizes `consistency/` holds a body for, in order.
fn bodies_in(out: &Path) -> Vec<u64> {
    let Ok(rd) = std::fs::read_dir(out.join("consistency")) else {
        return Vec::new();
    };
    let mut sizes: Vec<u64> = rd
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .map(|n| {
            n.parse()
                .unwrap_or_else(|_| panic!("{n:?} in consistency/"))
        })
        .collect();
    sizes.sort_unstable();
    sizes
}

fn body(out: &Path, k: u64) -> String {
    std::fs::read_to_string(out.join(format!("consistency/{k}"))).unwrap()
}

/// SECURITY: a client of the log keeps the last checkpoint it verified (the
/// SDK's `LogMemory`: the gateway, the chat in the browser), and once the log
/// has grown past it admits the newer one only on a consistency proof from
/// the size it kept. `consistency` writes that proof for every size a client
/// can hold: `consistency/<k>`, the tlog-witness add-checkpoint body from k
/// to the current checkpoint N, for 1 <= k < N, and none for k = N. Run on
/// the TEST log after each growth from 1 to 5 entries: each body is the RFC
/// 6962 proof and the checkpoint as the log serves it, byte for byte; the
/// SDK admits the reference on it and keeps N, and refuses the same growth
/// without it (100, `log-consistency`).
#[test]
fn consistency_writes_for_each_smaller_size_the_body_the_sdk_admits() {
    use x0ne_infer::tlog;
    let t = tempfile::tempdir().unwrap();
    let mut log = TestLogRun::new(&t.path().join("a"));
    let out = t.path().join("served");
    let mut leaves = Vec::new();
    for n in 1..=5u64 {
        let bytes = if n == 1 {
            SDK_REFERENCE.to_vec()
        } else {
            format!("{{\"entry\":{n}}}\n").into_bytes()
        };
        log.grow(&bytes);
        leaves.push(tlog::leaf_hash(&transparency::entry(&bytes)));
        let said = ok(&["consistency", p(&log.pin), p(&log.log), p(&out)], "");
        assert!(
            said.starts_with(&format!(
                "consistency: {} size {n} root ",
                transparency::test_log::ORIGIN
            )),
            "{said}"
        );
        assert_eq!(bodies_in(&out), (1..n).collect::<Vec<_>>(), "{said}");
        let checkpoint = &log.notes[n as usize - 1];
        for k in 1..n {
            let proof = tlog::consistency_proof(&mut tlog::Leaves(&leaves), k, n).unwrap();
            let body = body(&out, k);
            assert_eq!(
                body,
                tlog::format_add_checkpoint(k, &proof, checkpoint),
                "the body from {k} to {n}"
            );
            let memory = &log.notes[k as usize - 1];
            let e = sdk_admits(&log.reference, memory, None).unwrap_err();
            assert_eq!((e.step, e.code), ("log-consistency", 100), "{e}");
            assert!(
                e.reason.contains(&format!("the log grew from {k} to {n}")),
                "{e}"
            );
            assert_eq!(
                sdk_admits(&log.reference, memory, Some(&body)),
                Ok((Some(k), n)),
                "from {k} to {n}"
            );
        }
        // The client that kept the current checkpoint needs no body.
        assert_eq!(
            sdk_admits(&log.reference, checkpoint, None),
            Ok((Some(n), n))
        );
    }
}

/// SECURITY: a fork gives no body, and nothing is written. The head the
/// bodies already in `consistency/` were made for is the one clients took:
/// a history that does not extend it is refused, at the same size (two
/// roots) or at a larger one, as is a log that went back from it, and a
/// history that does not extend a checkpoint named on the command line. The
/// SDK would refuse a body of the other history, which this shows too.
#[test]
fn consistency_refuses_a_fork_and_writes_nothing() {
    let t = tempfile::tempdir().unwrap();
    let mut a = TestLogRun::new(&t.path().join("a"));
    let mut b = TestLogRun::new(&t.path().join("b"));
    for (log, other) in [(&mut a, "a"), (&mut b, "b")] {
        log.grow(SDK_REFERENCE);
        log.grow(format!("{{\"{other}\":2}}\n").as_bytes());
        log.grow(format!("{{\"{other}\":3}}\n").as_bytes());
    }
    assert_ne!(a.notes[2], b.notes[2]);
    let out = t.path().join("served");
    ok(&["consistency", p(&a.pin), p(&a.log), p(&out)], "");
    assert_eq!(bodies_in(&out), [1, 2]);
    let before = snapshot(&out);
    let fork = |log: &TestLogRun, out: &Path, seen: &[&Path]| {
        let mut args = vec!["consistency", p(&log.pin), p(&log.log), p(out)];
        args.extend(seen.iter().map(|s| p(s)));
        let o = run(&args, "");
        assert_eq!((o.code, o.stdout.as_str()), (1, ""), "{}", o.stderr);
        assert!(o.stderr.contains("fork"), "{}", o.stderr);
    };
    // B at the size of A's head: two signed roots for size 3.
    fork(&b, &out, &[]);
    assert_eq!(snapshot(&out), before, "a refusal changed the bodies");
    // B grown past it: A's head of size 3 is not a prefix of B's of 4.
    b.grow(b"{\"b\":4}\n");
    fork(&b, &out, &[]);
    assert_eq!(snapshot(&out), before, "a refusal changed the bodies");
    // A checkpoint of A named on the command line, into a new directory.
    let fresh = t.path().join("fresh");
    let seen_a = write(t.path(), "seen-a-2", &a.notes[1]);
    fork(&b, &fresh, &[&seen_a]);
    assert!(!fresh.exists(), "a refusal made the output directory");
    // B's own head of size 3 is a prefix of its head of 4.
    let seen_b = write(t.path(), "seen-b-3", &b.notes[2]);
    ok(
        &["consistency", p(&b.pin), p(&b.log), p(&fresh), p(&seen_b)],
        "",
    );
    assert_eq!(bodies_in(&fresh), [1, 2, 3]);
    // The SDK, holding A's checkpoint of size 3, refuses B's body from 3.
    let e = sdk_admits(&b.reference, &a.notes[2], Some(&body(&fresh, 3))).unwrap_err();
    assert_eq!((e.step, e.code), ("log-consistency", 100), "{e}");
    // A log that went back from the head of the bodies: A again, at 3,
    // against the bodies of A grown to 4.
    let older = t.path().join("a-at-3");
    copy_tree(&a.log, &older);
    a.grow(b"{\"a\":4}\n");
    ok(&["consistency", p(&a.pin), p(&a.log), p(&out)], "");
    assert_eq!(bodies_in(&out), [1, 2, 3]);
    let before = snapshot(&out);
    refused(
        &["consistency", p(&a.pin), p(&older), p(&out)],
        "",
        "went back",
    );
    assert_eq!(snapshot(&out), before, "a refusal changed the bodies");
}

/// SECURITY: tiles that do not lead to the checkpoint's root give no body,
/// and nothing is written: a hash changed, a tile cut short, a tile missing,
/// the tiles of another history under this checkpoint. Nor does a checkpoint
/// that the pinned log did not sign, or that lacks the pinned quorum of
/// cosignatures.
#[test]
fn consistency_refuses_tiles_that_do_not_lead_to_the_checkpoint() {
    let t = tempfile::tempdir().unwrap();
    let mut a = TestLogRun::new(&t.path().join("a"));
    let mut b = TestLogRun::new(&t.path().join("b"));
    for (log, other) in [(&mut a, "a"), (&mut b, "b")] {
        log.grow(SDK_REFERENCE);
        for i in 2..=5 {
            log.grow(format!("{{\"{other}\":{i}}}\n").as_bytes());
        }
    }
    let out = t.path().join("served");
    let tile = "tile/0/000.p/5";
    let damaged = |name: &str, damage: &dyn Fn(&Path)| {
        let dir = t.path().join(name);
        copy_tree(&a.log, &dir);
        damage(&dir.join(tile));
        let o = run(&["consistency", p(&a.pin), p(&dir), p(&out)], "");
        assert_eq!((o.code, o.stdout.as_str()), (1, ""), "{name}: {}", o.stderr);
        assert!(
            !out.exists(),
            "{name}: a refusal wrote {:?}",
            snapshot(&out)
        );
        o.stderr
    };
    let e = damaged("flipped", &|f| {
        let mut bytes = std::fs::read(f).unwrap();
        bytes[40] ^= 1;
        std::fs::write(f, bytes).unwrap();
    });
    assert!(e.contains("root"), "{e}");
    let e = damaged("short", &|f| {
        let bytes = std::fs::read(f).unwrap();
        std::fs::write(f, &bytes[..bytes.len() - 1]).unwrap();
    });
    assert!(e.contains(tile), "{e}");
    let e = damaged("missing", &|f| std::fs::remove_file(f).unwrap());
    assert!(e.contains(tile), "{e}");
    // B's checkpoint over A's tiles: both size 5, signed by the same key.
    let e = damaged("mixed", &|f| {
        let dir = f.ancestors().nth(4).unwrap();
        std::fs::copy(b.log.join("checkpoint"), dir.join("checkpoint")).unwrap();
    });
    assert!(e.contains("root"), "{e}");
    // The log's own tiles pass.
    ok(&["consistency", p(&a.pin), p(&a.log), p(&out)], "");
    assert_eq!(bodies_in(&out), [1, 2, 3, 4]);
    let before = snapshot(&out);
    // A pin of another key under the log's origin: the checkpoint is not
    // signed by the log it pins.
    let twin = field(
        &ok(
            &[
                "keygen",
                "log",
                transparency::test_log::ORIGIN,
                p(&t.path().join("twin-REHEARSAL.key")),
            ],
            "",
        ),
        "vkey",
    );
    let pin = write(
        t.path(),
        "twin.pin",
        &std::fs::read_to_string(&a.pin)
            .unwrap()
            .replace(&a.keys.log_vkey, &twin),
    );
    refused(
        &["consistency", p(&pin), p(&a.log), p(&out)],
        "",
        "not signed by the pinned log",
    );
    // Appended, not yet cosigned: short of the quorum.
    let r6 = write(t.path(), "r6.json", "{\"a\":6}\n");
    ok(&["append", p(&a.log), p(&a.keys.log_secret), p(&r6)], "");
    refused(
        &["consistency", p(&a.pin), p(&a.log), p(&out)],
        "",
        "quorum",
    );
    assert_eq!(snapshot(&out), before, "a refusal changed the bodies");
}

/// SECURITY: the bodies go where the output directory says, through no
/// symbolic link: a link in place of `consistency/`, or of a body, is
/// refused with nothing written, and what it names is left as it was; a
/// link planted as a body's temporary is removed, not followed.
#[test]
fn consistency_writes_through_no_symbolic_link() {
    use std::os::unix::fs::symlink;
    let t = tempfile::tempdir().unwrap();
    let mut a = TestLogRun::new(&t.path().join("a"));
    a.grow(SDK_REFERENCE);
    a.grow(b"{\"a\":2}\n");
    a.grow(b"{\"a\":3}\n");
    let elsewhere = t.path().join("elsewhere");
    std::fs::create_dir(&elsewhere).unwrap();
    let target = write(&elsewhere, "target", "left as it was\n");
    let args = |out: &Path| -> Vec<String> {
        vec![
            "consistency".into(),
            p(&a.pin).into(),
            p(&a.log).into(),
            p(out).into(),
        ]
    };
    let run_in = |out: &Path| {
        let args = args(out);
        run(&args.iter().map(String::as_str).collect::<Vec<_>>(), "")
    };
    // The directory of the bodies is a link.
    let out = t.path().join("out-1");
    std::fs::create_dir(&out).unwrap();
    symlink(&elsewhere, out.join("consistency")).unwrap();
    let o = run_in(&out);
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("symbolic link"), "{}", o.stderr);
    // A body is a link.
    let out = t.path().join("out-2");
    std::fs::create_dir_all(out.join("consistency")).unwrap();
    symlink(&target, out.join("consistency/1")).unwrap();
    let o = run_in(&out);
    assert_eq!(o.code, 1, "{}{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("consistency/1"), "{}", o.stderr);
    assert_eq!(
        snapshot(&elsewhere),
        [(target.clone(), b"left as it was\n".to_vec())],
        "a write went through a link"
    );
    // A link planted as the temporary of a body.
    let out = t.path().join("out-3");
    std::fs::create_dir_all(out.join("consistency")).unwrap();
    symlink(&target, out.join("consistency/1.tmp")).unwrap();
    let o = run_in(&out);
    assert_eq!(o.code, 0, "{}{}", o.stdout, o.stderr);
    assert!(std::fs::symlink_metadata(out.join("consistency/1"))
        .unwrap()
        .is_file());
    assert!(!out.join("consistency/1.tmp").exists());
    assert_eq!(
        snapshot(&elsewhere),
        [(target, b"left as it was\n".to_vec())],
        "a write went through a link"
    );
}

/// SECURITY: every check is made before the first body is written, the
/// names of the temporaries included: a directory planted as
/// `consistency/2.tmp`, which no write could remove, is refused before
/// `consistency/1` is written, and the output directory is left as it was,
/// with no lock made in it.
#[test]
fn consistency_checks_every_name_before_the_first_body() {
    let t = tempfile::tempdir().unwrap();
    let mut a = TestLogRun::new(&t.path().join("a"));
    a.grow(SDK_REFERENCE);
    a.grow(b"{\"a\":2}\n");
    a.grow(b"{\"a\":3}\n");
    let out = t.path().join("out");
    std::fs::create_dir_all(out.join("consistency/2.tmp")).unwrap();
    let o = run(&["consistency", p(&a.pin), p(&a.log), p(&out)], "");
    assert_eq!((o.code, o.stdout.as_str()), (1, ""), "{}", o.stderr);
    assert!(o.stderr.contains("consistency/2.tmp"), "{}", o.stderr);
    assert!(
        !out.join("consistency/1").exists(),
        "a body was written before the refusal"
    );
    assert!(!out.join(".lock").exists(), "a refusal made the lock");
    std::fs::remove_dir(out.join("consistency/2.tmp")).unwrap();
    ok(&["consistency", p(&a.pin), p(&a.log), p(&out)], "");
    assert_eq!(bodies_in(&out), [1, 2]);
}

/// SECURITY: a symbolic link anywhere in the path of the output directory
/// is refused before anything is made, and what it names is left as it
/// was. Each body has mode 0644 whatever the umask: the log's server
/// publishes it.
#[test]
fn consistency_follows_no_link_above_the_output_and_writes_bodies_0644() {
    use std::os::unix::fs::symlink;
    let t = tempfile::tempdir().unwrap();
    let mut a = TestLogRun::new(&t.path().join("a"));
    a.grow(SDK_REFERENCE);
    a.grow(b"{\"a\":2}\n");
    a.grow(b"{\"a\":3}\n");
    let elsewhere = t.path().join("elsewhere");
    std::fs::create_dir(&elsewhere).unwrap();
    symlink(&elsewhere, t.path().join("link")).unwrap();
    let out = t.path().join("link/served");
    let o = run(&["consistency", p(&a.pin), p(&a.log), p(&out)], "");
    assert_eq!((o.code, o.stdout.as_str()), (1, ""), "{}", o.stderr);
    assert!(o.stderr.contains("symbolic link"), "{}", o.stderr);
    assert_eq!(
        std::fs::read_dir(&elsewhere).unwrap().count(),
        0,
        "a write went through the link"
    );
    let out = t.path().join("served");
    let o = Command::new("sh")
        .args(["-c", "umask 077 && exec \"$0\" \"$@\"", BIN, "consistency"])
        .args([p(&a.pin), p(&a.log), p(&out)])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    for k in [1, 2] {
        let mode = std::fs::metadata(out.join(format!("consistency/{k}")))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o644, "consistency/{k}");
    }
}

/// SECURITY: a `.` or `..` in the path of the output directory is refused
/// before anything is made. With `base/link` a symbolic link and
/// `base/missing` absent, `base/missing/../link/served` would have made
/// `base/missing` on the way to the link it then refuses.
#[test]
fn consistency_refuses_a_dot_in_the_output_path_before_anything_is_made() {
    use std::os::unix::fs::symlink;
    let t = tempfile::tempdir().unwrap();
    let mut a = TestLogRun::new(&t.path().join("a"));
    a.grow(SDK_REFERENCE);
    a.grow(b"{\"a\":2}\n");
    let base = t.path().join("base");
    let elsewhere = t.path().join("elsewhere");
    std::fs::create_dir_all(&base).unwrap();
    std::fs::create_dir(&elsewhere).unwrap();
    symlink(&elsewhere, base.join("link")).unwrap();
    for out in ["missing/../link/served", "./served", "new/./served"] {
        let o = run(
            &["consistency", p(&a.pin), p(&a.log), p(&base.join(out))],
            "",
        );
        assert_eq!((o.code, o.stdout.as_str()), (1, ""), "{out}: {}", o.stderr);
        assert!(o.stderr.contains(". or .."), "{out}: {}", o.stderr);
    }
    let made: Vec<_> = std::fs::read_dir(&base)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(made, ["link"], "a refusal made a directory");
    assert_eq!(std::fs::read_dir(&elsewhere).unwrap().count(), 0);
}
