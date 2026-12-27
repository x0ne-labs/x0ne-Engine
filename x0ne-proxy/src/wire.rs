//! What the client's end and the gateway must agree on: the shape of an API
//! key, the reference of a request, the usage record check, the error shape,
//! and the one read of a body both make of the other end, within a bound.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Write as _;
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// An API key is `x0ne-sk-<id>.<secret>`.
pub const KEY_PREFIX: &str = "x0ne-sk-";
/// The caller's nonce, 64 lowercase hex digits: fresh for every request, or the same for every
/// sending of one call the caller names (x0ne-proxy's `call_nonce`).
pub const NONCE_HEADER: &str = "x0ne-request-nonce";
/// The code of the gateway's 409 for a nonce a line was billed under.
pub const NONCE_REUSED: &str = "request_nonce_reused";
/// The code of the gateway's 409 for a nonce a request in flight holds.
pub const NONCE_IN_FLIGHT: &str = "request_nonce_in_flight";
const REFERENCE_DOMAIN: &[u8] = b"x0ne-service/reference/v1\0";
/// The largest key document, collateral or GPU evidence handed over: by a relay to the gateway,
/// by the gateway to its client.
pub const MAX_PROOF_BYTES: usize = 4 << 20;
/// The largest log proof of a reference (c2sp.org/tlog-proof) the gateway serves and its client
/// reads: the most x0ne-sdk's verifier takes of one, a signed note of 64 KiB and 4 KiB before it
/// (x0ne-infer `transparency::MAX_PROOF_BYTES`, Engine as of 2026-11-19: `reference::admit_offline`).
pub const TLOG_PROOF_MAX: usize = 64 * 1024 + 4096;
/// The largest refusal read: of a node by the gateway, of the gateway by its client.
pub const ERROR_BODY_MAX: usize = 64 * 1024;
/// The largest usage page (`GET /v1/usage`): the gateway shows the 1 000 newest lines of a month
/// at most, 1.4 kB a line at its longest (measured 2026-12-02; a test of the gateway's holds its
/// longest page under this bound).
pub const USAGE_MAX: usize = 4 << 20;
/// The largest sealed answer: the largest message x0ne-sdk pads, its response nonce before it
/// and its tag after. A TD seals no more and a client opens no more (`e2e::Pending::open`).
pub const SEALED_MAX: usize =
    x0ne_sdk::e2e::MAX_PADDED + x0ne_sdk::ohttp::RESPONSE_NONCE_LEN + x0ne_sdk::ohttp::CHUNK_TAG;

/// The id of an API key, `x0ne-sk-<id>.<secret>`: the part that is not secret.
pub fn key_id(api_key: &str) -> Result<&str, String> {
    api_key
        .strip_prefix(KEY_PREFIX)
        .and_then(|rest| rest.split_once('.'))
        .map(|(id, _)| id)
        .ok_or_else(|| "the key file does not hold an x0ne-sk key".to_string())
}

/// The reference of one request: what the gateway asks the TD to sign, and
/// what the caller seals inside its request to bind the gateway to it.
pub fn reference_of(key_id: &str, nonce: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(REFERENCE_DOMAIN);
    h.update(key_id.as_bytes());
    h.update(nonce);
    h.finalize().into()
}

/// What the caller checks of a sealed answer once it is open: the usage
/// record under the attested key, for the caller's reference and model, and
/// that it bills this very answer.
pub fn check_record(
    record_header: &str,
    answer: &[u8],
    attested_key: &[u8; 32],
    reference: &[u8; 32],
    model_digest_hex: &str,
) -> Result<x0ne_sdk::usage::UsageRecord, String> {
    let record = x0ne_sdk::usage::check(
        record_header,
        attested_key,
        reference,
        Some(model_digest_hex),
    )?;
    x0ne_sdk::usage::matches_answer(&record, answer)?;
    Ok(record)
}

#[cfg(test)]
thread_local! {
    /// The directories this thread synced, for the tests.
    static DIR_SYNCS: std::cell::RefCell<Vec<std::path::PathBuf>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Syncs the directory `dir`: the names created, renamed or removed in it then hold across
/// a power cut. Syncing a file does not sync its name. fsync(2): "Calling fsync() does not
/// necessarily ensure that the entry in the directory containing the file has also reached
/// disk. For that an explicit fsync() on a file descriptor for the directory is also needed."
pub fn sync_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()?;
    #[cfg(test)]
    DIR_SYNCS.with(|d| d.borrow_mut().push(dir.to_path_buf()));
    Ok(())
}

/// Syncs the directory that holds `path`.
pub fn sync_parent(path: &Path) -> std::io::Result<()> {
    match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => sync_dir(dir),
        _ => sync_dir(Path::new(".")),
    }
}

/// A write `write_private` made: the path holds the new bytes, for every reader, from now.
#[must_use = "a write that is not known to hold is in the file all the same: say what follows"]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Written {
    /// The directory is synced: the new bytes are what a power cut leaves.
    Durable,
    /// The rename passed and the directory's sync failed, as it says: the new bytes are
    /// read from now on, and a power cut may bring back the ones before. They hold once
    /// the directory is synced: by the next write, or by whoever syncs it.
    NotDurable(String),
}

impl Written {
    /// For a caller that takes a write not known to hold for a failure: the error, which
    /// says the file changed.
    pub fn durable(self) -> Result<(), String> {
        match self {
            Written::Durable => Ok(()),
            Written::NotDurable(why) => Err(format!(
                "{why}: the file is written, and a power cut may bring back the one before"
            )),
        }
    }
}

/// O_NONBLOCK | O_NOCTTY on Linux, x86_64 and aarch64 (asm-generic/fcntl.h): std names neither,
/// and this crate links no libc of its own. Neither changes a regular file's reads and writes
/// (open(2)). On macOS the same numbers are O_EXCL | O_NOFOLLOW: no other system compiles.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const NEVER_WAIT: i32 = 0o4000 | 0o400;
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
compile_error!(
    "x0ne-proxy opens its files with Linux's numbers for O_NONBLOCK and O_NOCTTY (x86_64, \
     aarch64): on another system they are other flags. Build for Linux."
);

/// Opens `path` with `options` without waiting, and refuses all but a regular file: a FIFO there
/// held its opener for good (review of 2026-11-21). So a pipe is refused: `--config <(...)`, or
/// `/dev/stdin` fed by one. Limit: a file under a lease (F_SETLEASE) is refused, EWOULDBLOCK.
pub fn open_regular_with(
    options: &mut std::fs::OpenOptions,
    path: &Path,
) -> std::io::Result<std::fs::File> {
    let f = options.custom_flags(NEVER_WAIT).open(path)?;
    if !f.metadata()?.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
    Ok(f)
}

/// The regular file at `path`, opened to read ([`open_regular_with`]).
pub fn open_regular(path: &Path) -> std::io::Result<std::fs::File> {
    open_regular_with(std::fs::OpenOptions::new().read(true), path)
}

/// The regular file at `path` ([`open_regular`]), whole.
pub fn read_regular(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    std::io::Read::read_to_end(&mut open_regular(path)?, &mut bytes)?;
    Ok(bytes)
}

/// The regular file at `path` ([`open_regular`]), whole, as text.
pub fn read_regular_to_string(path: &Path) -> std::io::Result<String> {
    let mut text = String::new();
    std::io::Read::read_to_string(&mut open_regular(path)?, &mut text)?;
    Ok(text)
}

/// Writes `bytes` to `path` through a temporary file of mode 0600, renamed over it, and
/// syncs the directory: after a power cut the path holds these bytes, not the ones before.
///
/// Two failures, which no caller may take for one another. An error: nothing was renamed,
/// the path holds what it held, and the temporary file is removed. `Written::NotDurable`:
/// the path holds the new bytes, and only the sync of its directory failed; what the
/// caller changed is changed, and it answers for that.
///
/// The writers of one path in this process take turns here (`turn_of`), from the temporary
/// file's removal to the directory's sync. Writers in two processes have two temporary names.
pub fn write_private(path: &Path, bytes: &[u8]) -> Result<Written, String> {
    write_in_turn(path, bytes, false).map_err(|refused| refused.why)
}

/// A write refused before its rename ([`write_private_left`]): why, and whether its temporary
/// file was left where the write, the sync or the rename failed.
#[derive(Debug)]
pub struct Unwritten {
    pub why: String,
    pub left: bool,
}

/// [`write_private`], its temporary file left when it is refused ([`Unwritten::left`]): for a
/// caller with something to do before one more step in a directory that just failed, which
/// then removes it ([`remove_left`]).
pub fn write_private_left(path: &Path, bytes: &[u8]) -> Result<Written, Unwritten> {
    write_in_turn(path, bytes, true)
}

/// [`write_private`] for a caller that goes on past a refusal: the temporary file it left is
/// removed on a thread of its own ([`remove_left`]), not waited for. Removed in place, a mount that
/// hung there held a gateway's start before its on-demand's recovery (review of 2026-11-23).
pub fn write_private_apart(path: &Path, bytes: &[u8]) -> Result<Written, String> {
    write_private_left(path, bytes).map_err(|refused| {
        if refused.left {
            let path = path.to_path_buf();
            // A thread refused leaves the file to the next write, which removes it first.
            let _ = std::thread::Builder::new().spawn(move || remove_left(&path));
        }
        refused.why
    })
}

/// Removes the temporary file a refused [`write_private_left`] of `path` left, in the turn of
/// the path's writers. A removal that fails is left to the next write, which removes it first.
pub fn remove_left(path: &Path) {
    #[cfg(test)]
    hold::here(path, hold::REMOVING);
    let turn = turn_of(path);
    let _turn = turn.lock().unwrap_or_else(|e| e.into_inner());
    for left in left_beside(path) {
        let _ = std::fs::remove_file(left);
    }
}

/// Where the temporary files of this process's writes of `path` are made, and how each one's
/// name begins: the path's own name, `.tmp-`, the pid. What follows is drawn for each write.
fn tmp_place(path: &Path) -> Option<(PathBuf, std::ffi::OsString)> {
    let mut begins = path.file_name()?.to_os_string();
    begins.push(format!(".tmp-{}-", std::process::id()));
    let dir = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    Some((dir.to_path_buf(), begins))
}

/// The temporary files beside `path` that a refused write of this process left, or a process
/// that had its pid and stopped before its rename. None where the directory cannot be listed.
fn left_beside(path: &Path) -> Vec<PathBuf> {
    let Some((dir, begins)) = tmp_place(path) else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let ours = |name: &std::ffi::OsStr| {
        name.as_encoded_bytes()
            .starts_with(begins.as_encoded_bytes())
    };
    let left = entries.flatten().filter(|e| ours(&e.file_name()));
    left.map(|e| e.path()).collect()
}

/// The temporary file a refused write of `path` left ([`write_private_left`]), while it is there.
pub fn left_of(path: &Path) -> Option<PathBuf> {
    left_beside(path).into_iter().next()
}

/// [`write_private`] in the turn of the path's writers; refused before its rename, the temporary
/// file is left if `keep`, else removed before the turn ends.
fn write_in_turn(path: &Path, bytes: &[u8], keep: bool) -> Result<Written, Unwritten> {
    use std::os::unix::fs::PermissionsExt as _;
    let turn = turn_of(path);
    let _turn = turn.lock().unwrap_or_else(|e| e.into_inner());
    let unmade = |at: &Path, e: std::io::Error| Unwritten {
        why: format!("{}: {e}", at.display()),
        left: false,
    };
    let Some((dir, mut name)) = tmp_place(path) else {
        let no_name = std::io::Error::new(std::io::ErrorKind::InvalidInput, "no file name");
        return Err(unmade(path, no_name));
    };
    // What a refused write left, or a process that had this pid: removed first, as when one
    // name served every write. Removing a link removes the link, never what it points to.
    for left in left_beside(path) {
        match std::fs::remove_file(&left) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(unmade(&left, e)),
            _ => {}
        }
    }
    // A name nobody knows before the write (2026-12-22). create_new follows no link
    // (O_EXCL, open(2)): a link planted under the name is refused, not written through.
    name.push(crate::hex(&crate::random_bytes::<16>()));
    let tmp = dir.join(name);
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)
        .map_err(|e| unmade(&tmp, e))?;
    #[cfg(test)]
    hold::here(path, hold::MADE);
    // The mode asked above loses what the umask takes; set on the descriptor, it is 0600.
    let written = f
        .set_permissions(std::fs::Permissions::from_mode(0o600))
        .and_then(|_| f.write_all(bytes))
        .and_then(|_| f.sync_all())
        .map_err(|e| format!("{}: {e}", tmp.display()))
        .and_then(|_| {
            #[cfg(test)]
            hold::here(path, hold::RENAMING);
            std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
        });
    if let Err(why) = written {
        if !keep {
            let _ = std::fs::remove_file(&tmp);
        }
        return Err(Unwritten { why, left: keep });
    }
    Ok(match sync_parent(path) {
        Ok(()) => Written::Durable,
        Err(e) => Written::NotDurable(format!("{}: its directory: {e}", path.display())),
    })
}

/// The turn of the writers of `path`, as given, in this process: sharing `tmp-<pid>`, a second
/// removed the first's file and made its own, empty, which the first renamed over the path (review
/// of 2026-11-22). One entry per path, kept for the process's life: a fixed set of files.
fn turn_of(path: &Path) -> Arc<Mutex<()>> {
    static TURNS: Mutex<BTreeMap<PathBuf, Arc<Mutex<()>>>> = Mutex::new(BTreeMap::new());
    let mut all = TURNS.lock().unwrap_or_else(|e| e.into_inner());
    all.entry(path.to_path_buf()).or_default().clone()
}

/// Points where a write waits for a test, kept by path: once its temporary file is made
/// (`MADE`), before its rename (`RENAMING`), a read (`READING`), a removal apart (`REMOVING`).
#[cfg(test)]
pub(crate) mod hold {
    use std::path::{Path, PathBuf};
    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::sync::Mutex;

    pub const MADE: &str = "made";
    pub const RENAMING: &str = "renaming";
    pub const READING: &str = "reading";
    pub const REMOVING: &str = "removing";

    type At = (PathBuf, &'static str, Sender<()>, Receiver<()>);
    static AT: Mutex<Vec<At>> = Mutex::new(Vec::new());

    /// The next pass at `point` for `path` waits: told on the receiver given, let go by the
    /// sender, or by its drop.
    pub fn arm(path: &Path, point: &'static str) -> (Receiver<()>, Sender<()>) {
        let (reached, told) = channel();
        let (go, wait) = channel();
        let mut all = AT.lock().unwrap_or_else(|e| e.into_inner());
        all.push((path.to_path_buf(), point, reached, wait));
        (told, go)
    }

    /// The hold armed for `path` at `point`, once: told, then waited for.
    pub fn here(path: &Path, point: &'static str) {
        let armed = {
            let mut all = AT.lock().unwrap_or_else(|e| e.into_inner());
            let i = all
                .iter()
                .position(|(p, at, _, _)| p == path && *at == point);
            i.map(|i| all.remove(i))
        };
        if let Some((_, _, reached, wait)) = armed {
            let _ = reached.send(());
            let _ = wait.recv();
        }
    }
}

/// A body read whole within `max`, `None` past it: on the length it announces, else at the
/// first piece that passes it. An error when it did not arrive.
pub async fn bounded(
    mut resp: reqwest::Response,
    max: usize,
) -> Result<Option<bytes::Bytes>, String> {
    if resp.content_length().is_some_and(|n| n > max as u64) {
        return Ok(None);
    }
    let mut out = bytes::BytesMut::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| e.to_string())? {
        if out.len() + chunk.len() > max {
            return Ok(None);
        }
        out.extend_from_slice(&chunk);
    }
    Ok(Some(out.freeze()))
}

/// A body read whole, refused past `max` ([`bounded`]).
pub async fn capped(resp: reqwest::Response, max: usize) -> Result<bytes::Bytes, String> {
    let body = bounded(resp, max).await?;
    body.ok_or_else(|| format!("over {max} bytes"))
}

/// A JSON body, read whole within `max` before anything of it is parsed.
pub async fn capped_json(resp: reqwest::Response, max: usize) -> Result<Value, String> {
    let body = capped(resp, max).await?;
    serde_json::from_slice(&body).map_err(|e| e.to_string())
}

/// An error in OpenAI's shape. Its `code` rides along as an extension of the answer
/// ([`ErrorCode`]): the gateway's /metrics counts refusals by it, the body unread.
pub fn error(status: StatusCode, kind: &str, code: &str, message: impl Into<String>) -> Response {
    let body = error_body(kind, code, &message.into());
    let mut r = (status, Json(body)).into_response();
    r.extensions_mut().insert(ErrorCode(code.to_string()));
    r
}

/// The body of [`error`], also the event that ends a stream refused.
pub fn error_body(kind: &str, code: &str, message: &str) -> Value {
    // Every refusal of this proxy is made here, and its message may quote another machine.
    let message = crate::say::line(message, crate::say::LINE_MAX);
    json!({ "error": { "message": message, "type": kind, "param": null, "code": code } })
}

/// The `code` of an answer [`error`] made, as an extension of that answer: never sent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorCode(pub String);

#[cfg(test)]
mod tests {
    use super::*;

    /// A rename holds across a power cut once its directory is synced, at each write.
    #[test]
    fn a_file_written_through_a_rename_syncs_its_directory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state.json");
        let synced = || DIR_SYNCS.with(|d| d.borrow().clone());
        assert_eq!(write_private(&path, b"1"), Ok(Written::Durable));
        assert_eq!(synced(), [dir.path()]);
        assert_eq!(write_private(&path, b"2"), Ok(Written::Durable));
        assert_eq!(synced(), [dir.path(), dir.path()]);
        assert_eq!(std::fs::read(&path).unwrap(), b"2");
    }

    /// The thirteenth review's 4: a rename that passed and a directory's sync that failed
    /// were one error among the others, and a caller took the file for unchanged. The two
    /// are told apart: an error leaves the bytes before, and a write not known to hold
    /// has the new ones in the file.
    #[test]
    fn a_write_renamed_and_not_synced_is_told_apart_from_one_that_failed() {
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
        if std::fs::metadata("/proc/self").map_or(0, |m| m.uid()) == 0 {
            eprintln!("skipped under root: a directory that cannot be synced");
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("d");
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("state.json");
        write_private(&path, b"1").unwrap().durable().unwrap();
        let chmod = |mode| {
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        // Entered and written, not read: the rename passes, the directory is not synced.
        chmod(0o300);
        let written = write_private(&path, b"2");
        chmod(0o700);
        let Ok(Written::NotDurable(why)) = &written else {
            panic!("{written:?}");
        };
        assert!(why.contains("its directory"), "{why}");
        assert_eq!(std::fs::read(&path).unwrap(), b"2");
        let told = written.unwrap().durable().unwrap_err();
        assert!(told.contains("the file is written"), "{told}");
        // Entered, not written: nothing is renamed, and the bytes before are in place.
        chmod(0o500);
        let written = write_private(&path, b"3");
        chmod(0o700);
        assert!(written.is_err(), "{written:?}");
        assert_eq!(std::fs::read(&path).unwrap(), b"2");
        let names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["state.json"]);
    }

    /// Review of 2026-11-22: two writers of one path in one process shared a temporary name, and
    /// the first renamed over the path the file the second had just made, empty. The first held
    /// before its rename, the second given 300 ms: each renames its own bytes, in turn.
    #[test]
    fn two_writers_of_one_path_each_rename_their_own_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("log-memory.note");
        let (first_at, first_go) = hold::arm(&path, hold::RENAMING);
        let first = {
            let p = path.clone();
            std::thread::spawn(move || write_private(&p, b"first"))
        };
        first_at
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the first write reached its rename");
        let (second_made, second_go) = hold::arm(&path, hold::MADE);
        let second = {
            let p = path.clone();
            std::thread::spawn(move || write_private(&p, b"second"))
        };
        // In turn, the second waits for the first; side by side, it makes its file meanwhile.
        let side = second_made
            .recv_timeout(std::time::Duration::from_millis(300))
            .is_ok();
        drop(first_go);
        assert_eq!(
            first.join().unwrap(),
            Ok(Written::Durable),
            "side by side: {side}"
        );
        let held = std::fs::read(&path).unwrap();
        assert_eq!(held, b"first", "side by side: {side}");
        drop(second_go);
        assert_eq!(second.join().unwrap(), Ok(Written::Durable));
        assert_eq!(std::fs::read(&path).unwrap(), b"second");
        let names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["log-memory.note"]);
    }

    #[test]
    fn a_key_id_is_the_part_before_the_secret() {
        assert_eq!(key_id("x0ne-sk-abc.def").unwrap(), "abc");
        for bad in ["", "sk-abc.def", "x0ne-sk-abcdef"] {
            let e = key_id(bad).unwrap_err();
            assert!(!e.contains("abc"), "the refusal shows the key: {e}");
        }
    }

    #[test]
    fn a_reference_names_one_key_and_one_nonce() {
        let n = [7u8; 32];
        assert_eq!(reference_of("k1", &n), reference_of("k1", &n));
        assert_ne!(reference_of("k1", &n), reference_of("k2", &n));
        assert_ne!(reference_of("k1", &n), reference_of("k1", &[8u8; 32]));
    }

    #[test]
    fn a_private_file_is_written_0600() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("note");
        assert_eq!(write_private(&f, b"x"), Ok(Written::Durable));
        let mode = std::fs::metadata(&f).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }

    /// Run by the test below under a umask that takes the owner's read bit: the mode asked
    /// when the file is made loses it, the mode set on the descriptor does not.
    #[test]
    #[ignore = "run by the test below, in a process of its own under another umask"]
    fn written_under_the_umask_of_this_process() {
        use std::os::unix::fs::PermissionsExt as _;
        let Some(dir) = std::env::var_os("X0NE_TEST_UMASK_DIR") else {
            return;
        };
        let f = Path::new(&dir).join("note");
        let _ = write_private(&f, b"x").expect("written");
        let mode = std::fs::metadata(&f).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "mode {mode:o}");
    }

    /// 2026-12-22: the mode was asked when the temporary file was made, and a umask that takes
    /// an owner's bit left a file its next start could not read.
    #[test]
    fn a_private_file_is_0600_whatever_the_umask() {
        let dir = tempfile::tempdir().unwrap();
        let run = std::process::Command::new("sh")
            .arg("-c")
            .arg("umask 0477 && exec \"$0\" \"$@\"")
            .arg(std::env::current_exe().unwrap())
            .args(["--exact", "--ignored", "--nocapture"])
            .arg("wire::tests::written_under_the_umask_of_this_process")
            .env("X0NE_TEST_UMASK_DIR", dir.path())
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&run.stdout);
        assert!(
            run.status.success() && said.contains("1 passed"),
            "{said}\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
    }

    /// 2026-12-22: the temporary name was the path's and the pid's, known before the write.
    #[test]
    fn each_write_draws_its_temporary_name() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("note");
        let name_once_made = || {
            let (made, go) = hold::arm(&path, hold::MADE);
            let p = path.clone();
            let writing = std::thread::spawn(move || write_private(&p, b"x"));
            made.recv_timeout(std::time::Duration::from_secs(10))
                .expect("the temporary file was made");
            let mut names: Vec<_> = std::fs::read_dir(dir.path())
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .filter(|n| n != "note")
                .collect();
            drop(go);
            assert_eq!(writing.join().unwrap(), Ok(Written::Durable));
            assert_eq!(names.len(), 1, "{names:?}");
            names.remove(0)
        };
        let (first, second) = (name_once_made(), name_once_made());
        assert_ne!(first, second, "two writes under one temporary name");
        let pid = format!("tmp-{}", std::process::id());
        assert!(!first.to_string_lossy().ends_with(&pid), "{first:?}");
    }

    /// A link at the path is replaced, never followed: what it named keeps its bytes.
    #[test]
    fn a_link_at_the_path_is_replaced_and_what_it_named_is_left_as_it_was() {
        let dir = tempfile::tempdir().unwrap();
        let (path, other) = (dir.path().join("note"), dir.path().join("other"));
        std::fs::write(&other, b"theirs").unwrap();
        std::os::unix::fs::symlink(&other, &path).unwrap();
        assert_eq!(write_private(&path, b"mine"), Ok(Written::Durable));
        assert_eq!(std::fs::read(&other).unwrap(), b"theirs");
        assert!(std::fs::symlink_metadata(&path).unwrap().is_file());
        assert_eq!(std::fs::read(&path).unwrap(), b"mine");
    }

    /// The gateway saves its billing state and its keys with this, in one process: a write
    /// that failed once must not refuse the next ones, nor leave a copy of the data behind.
    #[test]
    fn a_failed_write_leaves_nothing_behind_and_the_next_one_lands() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("state.json");
        // A directory in the file's place: the data is written, then the rename fails.
        std::fs::create_dir(&f).unwrap();
        assert!(write_private(&f, b"{}\n").is_err());
        assert_eq!(left_of(&f), None, "a copy of the data left behind");
        std::fs::remove_dir(&f).unwrap();
        let written = write_private(&f, b"{\"a\":1}\n").expect("the write after a failed one");
        assert_eq!(written, Written::Durable);
        assert_eq!(std::fs::read(&f).unwrap(), b"{\"a\":1}\n");
        // Left by a crash before the rename, met by a process with the same pid (a container's).
        let left = dir
            .path()
            .join(format!("state.json.tmp-{}-0a", std::process::id()));
        std::fs::write(&left, b"half").unwrap();
        let written = write_private(&f, b"{\"a\":2}\n").expect("the write over a leftover");
        assert_eq!(written, Written::Durable);
        assert_eq!(std::fs::read(&f).unwrap(), b"{\"a\":2}\n");
        let names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["state.json"]);
    }

    /// Review of 2026-11-22: the gateway's writers leave the temporary file of a refused write
    /// until its stop is asked, then remove it. Left where the rename failed, named by the
    /// refusal; nothing was left where the file could not be made, and nothing is removed.
    #[test]
    fn a_refused_write_leaves_its_temporary_file_to_a_caller_that_asks_for_it() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("state.json");
        std::fs::create_dir(&f).unwrap();
        let refused = write_private_left(&f, b"{}\n").unwrap_err();
        assert!(refused.left, "{refused:?}");
        let left = left_of(&f).expect("its temporary file is left");
        assert_eq!(std::fs::read(&left).unwrap(), b"{}\n");
        remove_left(&f);
        assert!(!left.exists());
        assert_eq!(left_of(&f), None);
        // A directory under a name of this process's temporary files cannot be removed: nothing
        // is made, nothing is left.
        let held = format!("state.json.tmp-{}-held", std::process::id());
        let held = dir.path().join(held);
        std::fs::create_dir(&held).unwrap();
        let refused = write_private_left(&f, b"{}\n").unwrap_err();
        assert!(!refused.left, "{refused:?}");
        assert!(held.is_dir());
    }

    /// A listener that writes `answer` to every connection, as it is, and keeps the connection.
    fn answering(answer: Vec<u8>) -> String {
        use std::io::{Read as _, Write as _};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut kept = Vec::new();
            for s in l.incoming() {
                let mut s = s.unwrap();
                let _ = s.read(&mut [0u8; 2048]);
                let _ = s.write_all(&answer);
                kept.push(s);
            }
        });
        url
    }

    /// A 200 that announces `announced` bytes of body and sends `body`.
    fn sized(announced: usize, body: &[u8]) -> Vec<u8> {
        let mut answer =
            format!("HTTP/1.1 200 OK\r\nContent-Length: {announced}\r\n\r\n").into_bytes();
        answer.extend_from_slice(body);
        answer
    }

    /// A 200 that sends `body` without its length, in pieces of `piece` bytes.
    fn unsized_in(piece: usize, body: &[u8]) -> Vec<u8> {
        let mut answer = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        for part in body.chunks(piece) {
            answer.extend_from_slice(format!("{:x}\r\n", part.len()).as_bytes());
            answer.extend_from_slice(part);
            answer.extend_from_slice(b"\r\n");
        }
        answer.extend_from_slice(b"0\r\n\r\n");
        answer
    }

    /// `capped` of what `answer` is, with 10 s to say it: a read that waits for bytes fails here.
    async fn read_within(answer: Vec<u8>, max: usize) -> Result<bytes::Bytes, String> {
        let r = reqwest::Client::new()
            .get(answering(answer))
            .send()
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(10), capped(r, max))
            .await
            .expect("the read ended")
    }

    /// The one bounded read of both ends: a body is read whole up to `max` bytes, its length
    /// announced or not. One byte more is refused under the bound's number: on the length it
    /// announces, before any byte of it comes, or at the piece that passes the bound.
    #[tokio::test]
    async fn a_body_is_read_whole_within_its_bound_and_refused_one_byte_past() {
        const MAX: usize = 1000;
        let at = vec![b'x'; MAX];
        let past = vec![b'x'; MAX + 1];
        assert_eq!(read_within(sized(MAX, &at), MAX).await.unwrap(), at);
        assert_eq!(read_within(unsized_in(64, &at), MAX).await.unwrap(), at);
        let refused = Err("over 1000 bytes".to_string());
        // Announced and never sent: refused on its length alone.
        assert_eq!(read_within(sized(MAX + 1, b""), MAX).await, refused);
        assert_eq!(read_within(unsized_in(64, &past), MAX).await, refused);
        assert_eq!(read_within(unsized_in(MAX + 1, &past), MAX).await, refused);
    }

    /// Nothing of a JSON body is parsed before it is whole within its bound.
    #[tokio::test]
    async fn a_json_body_past_its_bound_is_refused_unparsed() {
        let doc = br#"{"a":[1,2,3]}"#;
        let read = |max| async move {
            let r = reqwest::Client::new()
                .get(answering(unsized_in(4, doc)))
                .send()
                .await
                .unwrap();
            capped_json(r, max).await
        };
        assert_eq!(read(doc.len()).await, Ok(json!({ "a": [1, 2, 3] })));
        assert_eq!(read(doc.len() - 1).await, Err("over 12 bytes".to_string()));
        let r = reqwest::Client::new()
            .get(answering(sized(3, b"{]}")))
            .send()
            .await
            .unwrap();
        let e = capped_json(r, 64).await.unwrap_err();
        assert!(!e.contains("over "), "{e}");
    }

    /// The bounds both ends read under, as numbers: a change of one is a change of the format.
    #[test]
    fn the_bounds_both_ends_share_are_these() {
        assert_eq!(MAX_PROOF_BYTES, 4 << 20);
        assert_eq!(ERROR_BODY_MAX, 64 << 10);
        assert_eq!(SEALED_MAX, (4 << 20) + 16 + 16);
        assert_eq!(USAGE_MAX, 4 << 20);
    }

    /// The two flags' numbers are Linux's on x86_64 and aarch64. On another system they are
    /// other flags (macOS: O_EXCL and O_NOFOLLOW): there the crate does not compile. Read in
    /// the source: this machine builds for Linux only.
    #[test]
    fn the_open_flags_are_numbers_of_the_systems_they_are_compiled_for() {
        // Compared without its white space: the layout is rustfmt's to choose.
        let flat = |s: &str| s.split_whitespace().collect::<String>();
        let code = flat(
            include_str!("wire.rs")
                .split("\nmod tests {")
                .next()
                .unwrap(),
        );
        let on = "all(target_os=\"linux\",any(target_arch=\"x86_64\",target_arch=\"aarch64\"))";
        let held = format!("#[cfg({on})]constNEVER_WAIT:i32=0o4000|0o400;");
        assert!(code.contains(&held), "NEVER_WAIT is not held to Linux");
        let refused = format!("#[cfg(not({on}))]compile_error!(");
        assert!(code.contains(&refused), "another system compiles");
    }
}
