//! `x0ne-engine-tlog`: runs the transparency log of image references on
//! the operator's machine (`x0ne_infer::tlog_ops`), and checks an archive
//! keyring and a log's pin file before they are pinned (`check-archive-key`,
//! `check-log-pin`). Nothing here talks to
//! the network: the witness request is sent with any HTTP client, and its
//! answer read back on standard input.

use std::io::Read as _;
use std::os::unix::fs::DirBuilderExt as _;
use std::path::Path;
use x0ne_infer::tlog::{KeyKind, NoteKey};
use x0ne_infer::tlog_ops::{self, Log, PinFile, Secret};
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
      the file itself: a symbolic link is refused.
  x0ne-engine-tlog add-cosignatures <log-dir> <witness-verifier-key>...
      Reads cosignature lines on standard input; each must verify under one
      of the keys given, or nothing is added. A key named as the log is
      refused, as by cosign. A witness's newer cosignature
      replaces its older one (the refresh: witness-request <dir> <size>).
  x0ne-engine-tlog prove <log-dir> <reference>
      Writes <reference>.tlog-proof against the cosigned checkpoint: one
      that carries a signature line under another name than the log's.
  x0ne-engine-tlog verify <log.pin> <reference> [<log-dir>]
      The relay's check of <reference>.tlog-proof under the pin file, the
      log's files read from <log-dir> or from the pinned https location.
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

EXIT: 0 done, 1 refused (the reason on standard error, nothing written),
2 usage.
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
        ["verify", pin, reference, rest @ ..] if rest.len() <= 1 => {
            let text = x0ne_infer::fsread::read_capped(Path::new(pin), 64 * 1024)
                .map_err(|e| format!("{pin}: {e}"))?;
            let pin = PinFile::parse(&String::from_utf8_lossy(&text))?;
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
