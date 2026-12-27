//! `x0ne-engine-tlog`: runs the transparency log of image references on
//! the operator's machine (`x0ne_infer::tlog_ops`), and checks an archive
//! keyring and a log's pin file before they are pinned (`check-archive-key`,
//! `check-log-pin`). Nothing here talks to
//! the network: the witness request is sent with any HTTP client, and its
//! answer read back on standard input.
//!
//! `consistency` is for the clients that keep the log's last checkpoint
//! between two admissions, x0ne-sdk's `attest::LogMemory`: the gateway, a
//! Rust caller of `attest::admit_reference`, and the chat in the browser,
//! through `js/x0ne-sdk.mjs` (`localStorage` by default). Once the
//! log has grown past the size a client kept, the SDK admits a reference
//! proven against the newer checkpoint only with a consistency proof from
//! that size (`transparency::remember`), and refuses it otherwise with 100
//! at `log-consistency`. The operator, after each new cosigned checkpoint
//! and the `prove` of each reference against it, runs
//!
//! ```text
//! x0ne-engine-tlog consistency <log.pin> <log-dir> <log-dir>
//! ```
//!
//! and publishes `consistency/` with `checkpoint` and `tile/`, so that
//! `https://inference.x0ne.co/tlog/engine/consistency/<k>` serves the body
//! from size `k` to the current checkpoint, one file per size a client can
//! hold. A client picks the file by the size of the checkpoint it kept
//! (the second line of the note; `LogMemory::checkpoint` reads it), only
//! when the reference's checkpoint is larger, and hands its text over
//! unchanged:
//!
//! - the gateway: `admit_reference(&signed, &mut memory, Some(&body), now)`,
//!   then keeps `memory.note()` for the next admission;
//! - the chat: `connect(sdk, baseUrl, policy, { consistency })` with
//!   `consistency = async (oldSize) => (await fetch(tiles + "consistency/" +
//!   oldSize)).text()`; `connect` passes it to OP_VERIFY_KEY as
//!   `tlog_consistency` and stores the returned `tlog_checkpoint`.
//!
//! A body is from `k` to the checkpoint the tool last ran on, so each
//! reference's proof must be against that same checkpoint: a proof made
//! before the last append is refused by a client that kept a larger size
//! (`log-rollback`), and a body to another size than the proof's is refused
//! (`log-consistency`). The body is not trusted by the client: it is
//! checked against the checkpoint the client kept and the reference's, so
//! any carrier may serve it. One file is written per size, from 1 to N-1:
//! the log of image references grows by a few entries per release.

use std::io::Read as _;
use std::os::unix::fs::DirBuilderExt as _;
use std::path::Path;
use x0ne_infer::service_pins;
use x0ne_infer::tlog::{KeyKind, NoteKey};
use x0ne_infer::tlog_ops::{self, Consistency, Log, PinFile, Secret};
use x0ne_infer::transparency;

const USAGE: &str = "\
x0ne-engine-tlog — run the transparency log of x0ne image references.

USAGE:
  x0ne-engine-tlog keygen log|witness <name> <secret-file>
      A new key: the secret goes to <secret-file> (created, mode 0600, never
      replaced); the verifier key and its fingerprint are printed, for paper.
      A symbolic link anywhere in the path of <secret-file> is refused: the
      key is written where the path says, through real directories only.
  x0ne-engine-tlog fingerprint <verifier-key>
  x0ne-engine-tlog append <log-dir> <log-secret-file> <reference>...
      Logs each reference (its SHA-256, x0ne-engine/image-reference/v1),
      writes the tiles, then the checkpoint signed by the log alone.
  x0ne-engine-tlog check-service-pins <log-dir> <service> <document>
      For the images and models <service> may answer with, one JSON document
      (x0ne-engine/service-pins/v1) its clients follow: what it says, a line
      each, to read before it is signed. Refused: what its clients would
      refuse, a number that is not the next one in the log, an image whose
      reference is not logged.
  x0ne-engine-tlog check-signed-service-pins <log-dir> <signed-dir> <service> <document>
      The same once it is signed, and nothing is logged: <document>.sig is
      the pinned archive key's, and so is the signature of each image's
      reference, read in <signed-dir> as it is served: references/<its
      SHA-256>.json and .json.sig. Refused too: a reference of another
      version, or that pins none of a machine type the document gives it.
  x0ne-engine-tlog append-service-pins <log-dir> <log-secret-file> <signed-dir> <service> <document>
      Logs that document (its number and its SHA-256), as append does, once
      check-signed-service-pins passes on it. Serve the references, the
      document and their signatures before this: a client that reads the
      entry asks for them, and stops without them.
  x0ne-engine-tlog verify-service-pins <log.pin> <log-dir> <signed-dir> <service> <document>
      What a client's first visit to the log served from <log-dir> takes, on
      its cosigned checkpoint and every entry: <document> as the last one
      named, <document>.sig, what it says, and the entries passed over; then
      the reference of each image, in <signed-dir> as above. Refused if
      clients would not take the document or an image of it. Run it on what
      is served.
  x0ne-engine-tlog witness-request <log-dir> <old-size>
      Prints the tlog-witness add-checkpoint body, from the size the witness
      last cosigned (0 the first time). POST it to <witness>/add-checkpoint.
  x0ne-engine-tlog cosign <witness-secret-file> <log-verifier-key> <state-file>
      A witness: reads an add-checkpoint body on standard input, prints its
      cosignature line. For a witness x0ne runs, or a rehearsal. A witness
      key named as the log is refused: a witness is named by its own key,
      and a signature under the log's name is the log's. The state
      is read and replaced under a lock on <state-file>.lock, created next
      to it, and is on disk before the line is printed. <state-file> names
      the file itself: a symbolic link is refused. It is kept as the relay
      keeps its own: the state and its lock yours, the state writable and
      the lock open by no one else; its directory yours alone; every
      directory above it, and every link on the way, root's or yours, and
      a directory writable by no one else unless root's and sticky.
  x0ne-engine-tlog add-cosignatures <log-dir> <witness-verifier-key>...
      Reads cosignature lines on standard input; each must verify under one
      of the keys given, or nothing is added. A key named as the log is
      refused, as by cosign. A witness's newer cosignature
      replaces its older one (the refresh: witness-request <dir> <size>).
  x0ne-engine-tlog prove <log-dir> <reference>
      Writes <reference>.tlog-proof against the cosigned checkpoint: one
      that carries a signature line under another name than the log's.
  x0ne-engine-tlog verify <log.pin> <reference> [<log-dir>] [--tlog-proof <file>]
      The relay's check of <reference>.tlog-proof under the pin file, the
      log's files read from <log-dir> or from the pinned https location.
      With --tlog-proof, the proof is read from <file> instead, as the
      relay's --tlog-proof reads it: a regular file, never through a link.
  x0ne-engine-tlog consistency <log.pin> <log-dir> <out-dir> [<checkpoint>...]
      For the clients that keep the last checkpoint they verified (the
      SDK): writes <out-dir>/consistency/<k> for each size k from 1 to N-1,
      N the size of <log-dir>/checkpoint, the tlog-witness add-checkpoint
      body from k to N that the SDK takes as tlog_consistency: old <k>, the
      consistency proof, a blank line, the checkpoint as served. Reads only
      checkpoint and tile/ in <log-dir>, the layout the log is served in.
      Refused before anything is written: a checkpoint not signed by the
      pin's log or short of its quorum of cosignatures, tiles that do not
      lead to its root, a fork or a log that went back (a head this
      checkpoint does not extend: the one of the bodies already in
      <out-dir>/consistency, or of a <checkpoint> file given), a symbolic
      link, a . or a .. in the path of <out-dir>, a name in
      <out-dir>/consistency that a body or its temporary could not
      replace, a proof longer than the 63 hashes of a tlog-witness body
      (past 2^62 entries). Checked again under
      <out-dir>/.lock, made with the directories if missing; then each body
      is built, its proof verified against the signed root, written to a
      new temporary of mode 0644 and renamed over the old one, through the
      directory checked, never its path again. A failure while writing
      leaves complete bodies only, each verified. Run it after each new
      cosigned checkpoint, once prove has written each reference's proof
      against it.
  x0ne-engine-tlog check-archive-key <keyring.gpg> <primary-fingerprint> <YYYY-MM-DD>
      The check of an archive key before it is pinned, stricter than the
      release relay's reader, which skips a user ID certification made by
      another key or that does not verify: every signature packet of the
      binary public keyring verified and none by another key, and the
      back-signature embedded in the binding of a signing subkey (an
      embedded signature anywhere else is not read); the primary the
      fingerprint given, not a TEST key, and a signature made at the end
      of that day (UTC) verifiable as the relay judges it: primary
      neither revoked nor expired, a signing subkey live. Prints one
      verdict line, with the commit of this build when X0NE_GIT_SHA was
      set at build time. scripts/pin-archive-key.sh runs it, and takes
      the verdict only of a build that names the HEAD of the tree it pins.
  x0ne-engine-tlog check-log-pin <log.pin>
      The check of a log's pin file before it is pinned: the reader of the
      shape of a pinned log, which a build that pins the file runs first
      (a REHEARSAL name is taken here and refused by a build; a log key
      named by its origin, witness keys of
      distinct names and keys, each key a point of the curve, a quorum, an
      age, an https location parsed as the client that reads the log
      parses it, with a host read as it is written, a port from 1 to 65535
      when one is given, no credentials, query or fragment). Prints one
      verdict line, with the SHA-256 of the file and the commit of this
      build when X0NE_GIT_SHA was set at build time.
      scripts/pin-transparency-log.sh runs it, and takes the verdict only
      of a build that names the HEAD of the tree it pins.

Every write of a log holds <log-dir>/.lock, and is refused if another
write changed the log since this one read it. That file is not part of
the published log: serve or copy the directory without it.

EXIT: 0 done, 1 refused (the reason on standard error, nothing written;
consistency once it writes: see above), 2 usage.
";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match run(&words) {
        Ok(out) => print!("{out}"),
        Err(Fail::Usage) => {
            eprint!("{USAGE}");
            std::process::exit(2);
        }
        Err(Fail::Refused(e)) => {
            eprintln!("x0ne-engine-tlog: {e}");
            std::process::exit(1);
        }
    }
}

enum Fail {
    Usage,
    Refused(String),
}

impl From<String> for Fail {
    fn from(e: String) -> Self {
        Fail::Refused(e)
    }
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn stdin() -> Result<String, String> {
    let mut s = String::new();
    std::io::stdin()
        .take(transparency::MAX_PROOF_BYTES)
        .read_to_string(&mut s)
        .map_err(|e| format!("standard input: {e}"))?;
    Ok(s)
}

fn reference_entry(path: &str) -> Result<Vec<u8>, String> {
    let bytes = x0ne_infer::fsread::read_capped(Path::new(path), x0ne_infer::reference::MAX_BYTES)
        .map_err(|e| format!("{path}: {e}"))?;
    Ok(transparency::entry(&bytes))
}

fn pin_file(path: &str) -> Result<PinFile, String> {
    let text = x0ne_infer::fsread::read_capped(Path::new(path), 64 * 1024)
        .map_err(|e| format!("{path}: {e}"))?;
    PinFile::parse(&String::from_utf8_lossy(&text))
}

/// `<path>` and its signature, `<path>.sig`.
fn signed_file(path: &Path, cap: u64) -> Result<(Vec<u8>, Vec<u8>), String> {
    let read = |path: &Path, cap| {
        let bytes = x0ne_infer::fsread::read_capped(path, cap);
        bytes.map_err(|e| format!("{}: {e}", path.display()))
    };
    let signature = x0ne_infer::reference::signature_path(path);
    let signature = read(&signature, x0ne_infer::openpgp::MAX_SIGNATURE_BYTES)?;
    Ok((read(path, cap)?, signature))
}

fn signed_service_pins(path: &str) -> Result<(Vec<u8>, Vec<u8>), String> {
    signed_file(Path::new(path), service_pins::MAX_DOCUMENT_BYTES as u64)
}

/// The references of `<signed-dir>`, by SHA-256, laid out as clients ask for them.
fn references(signed_dir: &str) -> impl Fn(&str) -> Result<(Vec<u8>, Vec<u8>), String> + '_ {
    move |digest| {
        let path = Path::new(signed_dir).join(format!("references/{digest}.json"));
        signed_file(&path, x0ne_infer::reference::MAX_BYTES)
    }
}

/// The last line of a document whose signatures were looked at.
const SIGNED: &str = "signed by the pinned archive key, and so is the reference of every image\n";

fn service_pins_file(path: &str) -> Result<Vec<u8>, String> {
    x0ne_infer::fsread::read_capped(Path::new(path), service_pins::MAX_DOCUMENT_BYTES as u64)
        .map_err(|e| format!("{path}: {e}"))
}

/// All that a document of service pins says, a line each: what is read before it is signed.
fn said_of(document: &service_pins::Document, service: &str) -> String {
    let mut out = format!("document {} of {service}\n", document.serial());
    for i in document.images() {
        let on = i.machine_types.join(", ");
        let until = i.accepted_until_unix.map_or_else(String::new, |t| {
            let (day, s) = (x0ne_infer::openpgp::utc_date(t), t % 86_400);
            let (h, m, s) = (s / 3600, s / 60 % 60, s % 60);
            format!(", until {day} {h:02}:{m:02}:{s:02} UTC")
        });
        out.push_str(&format!(
            "image {} on {on}{until}: reference {}\n",
            i.version, i.reference_sha256
        ));
    }
    for m in document.models() {
        out.push_str(&format!("model {}: digest {}\n", m.name, m.digest_hex));
    }
    out.push_str("no other image is accepted, no other model is served\n");
    out
}

/// The commit this binary says it was built from (X0NE_GIT_SHA at build
/// time), as the end of a verdict line.
fn built() -> String {
    option_env!("X0NE_GIT_SHA").map_or_else(
        || "built without a commit".into(),
        |s| format!("built from git {s}"),
    )
}

fn run(args: &[&str]) -> Result<String, Fail> {
    match args {
        ["keygen", kind, name, file] => {
            let kind = match *kind {
                "log" => KeyKind::Ed25519,
                "witness" => KeyKind::CosignatureV1,
                _ => return Err(Fail::Refused(format!("{kind:?}: log or witness"))),
            };
            let secret = Secret::generate(name, kind)?;
            secret.write_new(Path::new(file))?;
            let vkey = secret.key.vkey();
            Ok(format!(
                "vkey {vkey}\nfingerprint {}\nsecret {file} (mode 0600)\n",
                tlog_ops::fingerprint(&vkey)
            ))
        }
        ["fingerprint", vkey] => {
            NoteKey::parse(vkey)?;
            Ok(format!("{}\n", tlog_ops::fingerprint(vkey)))
        }
        ["append", dir, secret, refs @ ..] if !refs.is_empty() => {
            let secret = Secret::read(Path::new(secret))?;
            let mut log = Log::open(Path::new(dir))?;
            let entries = refs
                .iter()
                .map(|r| reference_entry(r))
                .collect::<Result<Vec<_>, _>>()?;
            let (indexes, note) = log.append(&secret, &entries).map_err(|e| {
                let named = refs.iter().enumerate().fold(e, |e, (i, r)| {
                    e.replace(&format!("entry {} ", i + 1), &format!("{r} "))
                });
                Fail::Refused(named)
            })?;
            let mut out = String::new();
            for (r, i) in refs.iter().zip(indexes) {
                out.push_str(&format!("{r}: index {i}\n"));
            }
            out.push_str(&format!("checkpoint, signed by the log alone:\n{note}"));
            Ok(out)
        }
        ["check-service-pins", dir, service, document] => {
            let bytes = service_pins_file(document)?;
            let log = Log::open(Path::new(dir))?;
            let read = log
                .check_service_pins(service, &bytes)
                .map_err(|e| format!("{document}: {e}"))?;
            Ok(said_of(&read, service) + "the reference of every image is in the log\n")
        }
        ["check-signed-service-pins", dir, signed_dir, service, document] => {
            let (bytes, signature) = signed_service_pins(document)?;
            let log = Log::open(Path::new(dir))?;
            let key = x0ne_infer::archive_key::Anchor::production();
            let (signed, references) = ((&bytes[..], &signature[..]), references(signed_dir));
            let read = log
                .check_signed_service_pins(service, signed, &references, &key, now())
                .map_err(|e| format!("{document}: {e}"))?;
            Ok(said_of(&read, service) + SIGNED)
        }
        ["append-service-pins", dir, secret, signed_dir, service, document] => {
            let (bytes, signature) = signed_service_pins(document)?;
            let secret = Secret::read(Path::new(secret))?;
            let mut log = Log::open(Path::new(dir))?;
            let key = x0ne_infer::archive_key::Anchor::production();
            let (signed, references) = ((&bytes[..], &signature[..]), references(signed_dir));
            let (at, note) = log
                .append_service_pins(&secret, service, signed, &references, &key, now())
                .map_err(|e| format!("{document}: {e}"))?;
            Ok(format!(
                "{document}: index {at}\ncheckpoint, signed by the log alone:\n{note}"
            ))
        }
        ["verify-service-pins", pin, dir, signed_dir, service, document] => {
            let (bytes, signature) = signed_service_pins(document)?;
            let key = x0ne_infer::archive_key::Anchor::production();
            let (signed, references) = ((&bytes[..], &signature[..]), references(signed_dir));
            let (pin, log) = (pin_file(pin)?, Path::new(dir));
            let (read, reading) =
                tlog_ops::verify_service_pins(&pin, log, service, signed, &references, &key, now())
                    .map_err(|e| format!("{document}: {e}"))?;
            let mut out = said_of(&read, service) + SIGNED;
            for entry in reading.passed_over {
                out.push_str(&format!("passed over: {entry}\n"));
            }
            Ok(out)
        }
        ["witness-request", dir, old] => {
            let old = x0ne_infer::tlog::decimal(old)?;
            Ok(Log::open(Path::new(dir))?.witness_request(old)?)
        }
        ["cosign", secret, log_vkey, state] => {
            let secret = Secret::read(Path::new(secret))?;
            let log = NoteKey::parse(log_vkey)?;
            // What the keys alone refuse is refused before the request is
            // read: the command does not wait on an input left open.
            tlog_ops::may_cosign(&secret, &log)?;
            Ok(tlog_ops::cosign(
                &secret,
                &log,
                Path::new(state),
                &stdin()?,
                now(),
            )?)
        }
        ["add-cosignatures", dir, keys @ ..] if !keys.is_empty() => {
            let keys = keys
                .iter()
                .map(|k| NoteKey::parse(k))
                .collect::<Result<Vec<_>, _>>()?;
            let mut log = Log::open(Path::new(dir))?;
            // As for `cosign`: a witness key named as the log is refused
            // before a line is read.
            log.witnesses_named_apart(&keys)?;
            let n = log.add_cosignatures(&keys, &stdin()?)?;
            Ok(format!("{n} cosignature(s) added\n"))
        }
        ["prove", dir, reference] => {
            let log = Log::open(Path::new(dir))?;
            let (index, proof) = log.proof(&reference_entry(reference)?)?;
            let path = transparency::proof_path(Path::new(reference));
            std::fs::write(&path, proof).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(format!("{}: index {index}\n", path.display()))
        }
        ["check-archive-key", keyring, fpr, date] => {
            use x0ne_infer::openpgp::{utc_date, utc_day_start, MAX_KEYRING_BYTES};
            let at = utc_day_start(date)
                .ok_or_else(|| format!("{date:?}: not a YYYY-MM-DD date"))?
                + 86_399;
            let ring =
                x0ne_infer::fsread::read_capped(Path::new(keyring), MAX_KEYRING_BYTES as u64)
                    .map_err(|e| format!("{keyring}: {e}"))?;
            let pin = x0ne_infer::archive_key::Pin {
                primary_fingerprint: Box::leak(fpr.to_string().into_boxed_str()),
                keyring: Box::leak(ring.into_boxed_slice()),
            };
            let (cert, sub) = x0ne_infer::archive_key::pinned_at(&pin, at)?;
            // The one line scripts/pin-archive-key.sh takes as a verdict.
            Ok(format!(
                "check-archive-key: {}: every signature packet verified, none by another key; \
                 valid at the end of {} (UTC); signing subkey {sub}; {}\n",
                cert.primary_fingerprint(),
                utc_date(at),
                built()
            ))
        }
        ["check-log-pin", pin] => {
            use sha2::{Digest as _, Sha256};
            let bytes = x0ne_infer::fsread::read_capped(Path::new(pin), 64 * 1024)
                .map_err(|e| format!("{pin}: {e}"))?;
            let text = std::str::from_utf8(&bytes).map_err(|_| format!("{pin}: not UTF-8"))?;
            let file = PinFile::parse(text).map_err(|e| format!("{pin}: {e}"))?;
            let policy = file.policy().map_err(|e| format!("{pin}: {e}"))?;
            let digest: String = Sha256::digest(&bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            // The one line scripts/pin-transparency-log.sh takes as a verdict.
            Ok(format!(
                "check-log-pin: SHA-256 {digest}: origin {}, the log key and {} witness keys \
                 valid, quorum {}, max-age {} s; {}\n",
                policy.origin,
                policy.witnesses.len(),
                policy.quorum,
                policy.max_age_s,
                built()
            ))
        }
        ["consistency", pin, dir, out, seen @ ..] => {
            let text = x0ne_infer::fsread::read_capped(Path::new(pin), 64 * 1024)
                .map_err(|e| format!("{pin}: {e}"))?;
            let policy = PinFile::parse(&String::from_utf8_lossy(&text))
                .and_then(|f| f.policy())
                .map_err(|e| format!("{pin}: {e}"))?;
            let tiles = transparency::DirTiles(dir.into());
            let c = Consistency::of(&policy, &tiles).map_err(|e| format!("{dir}: {e}"))?;
            for file in seen {
                let note = x0ne_infer::fsread::read_capped(
                    Path::new(file),
                    x0ne_infer::tlog::MAX_NOTE_BYTES as u64,
                )
                .map_err(|e| format!("{file}: {e}"))?;
                c.extends(&policy, &String::from_utf8_lossy(&note))
                    .map_err(|e| format!("{file}: {e}"))?;
            }
            let written = c.write(&policy, Path::new(out))?;
            let head = format!(
                "consistency: {} size {} root {}, cosigned by {}",
                c.origin,
                c.size,
                x0ne_infer::tlog::hex(&c.root),
                c.cosigned_by
                    .iter()
                    .map(|(w, t)| format!("{w} at {t}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let dir = Path::new(out).join(tlog_ops::CONSISTENCY_DIR);
            Ok(if written == 0 {
                format!("{head}; no body: no client holds a smaller checkpoint\n")
            } else {
                format!(
                    "{head}; {written} bodies written, {} to {}\n",
                    dir.join("1").display(),
                    dir.join(written.to_string()).display()
                )
            })
        }
        ["verify", pin, reference, rest @ ..] => {
            let (rest, proof) = match rest {
                [rest @ .., "--tlog-proof", file] => (rest, Some(Path::new(*file))),
                _ => (rest, None),
            };
            if rest.len() > 1 || rest.iter().any(|a| a.starts_with("--")) {
                return Err(Fail::Usage);
            }
            let pin = pin_file(pin)?;
            // A new private directory: the relay's last-seen state, empty.
            let state = std::env::temp_dir().join(format!(
                "x0ne-engine-tlog-verify.{}.{}",
                std::process::id(),
                now()
            ));
            std::fs::DirBuilder::new()
                .mode(0o700)
                .create(&state)
                .map_err(|e| format!("{}: {e}", state.display()))?;
            let logged = tlog_ops::verify(
                &pin,
                Path::new(reference),
                rest.first().map(Path::new),
                &state,
                now(),
                proof,
            );
            let _ = std::fs::remove_dir_all(&state);
            let l = logged.map_err(|e| format!("not logged: {e}"))?;
            Ok(format!(
                "logged: {} index {} of {}, root {}, cosigned by {}{}\n",
                l.origin,
                l.index,
                l.size,
                l.root_hex,
                l.cosigned_by
                    .iter()
                    .map(|(w, t)| format!("{w} at {t}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                if l.refreshed { " (refreshed)" } else { "" }
            ))
        }
        _ => Err(Fail::Usage),
    }
}
