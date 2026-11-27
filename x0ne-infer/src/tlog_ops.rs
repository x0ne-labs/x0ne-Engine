//! Running the log of image references (`x0ne-engine-tlog`): the log's and
//! a witness's keys, a log of static files in the tlog-tiles layout signed
//! by one key, the tlog-witness `add-checkpoint` request and a witness that
//! answers it, the cosignatures added to the checkpoint, and the
//! `c2sp.org/tlog-proof@v1` file of each reference.
//!
//! The log's directory is its whole state: `checkpoint`, `tile/<L>/...` and
//! `tile/entries/...`, served as they are, and `.lock`, an empty file that
//! every write of the log holds locked; a write made from a copy older than
//! the checkpoint on disk is refused. `.lock` is not part of the published
//! log: the directory is served or copied without it. Opening it reads every entry
//! again and refuses one whose root is not the checkpoint's. A tile already
//! written is never rewritten with other bytes, and the checkpoint is
//! written last, so a reader never sees a checkpoint without its tiles.
//! Each file goes through a new temporary beside it, never through a
//! symbolic link, that is synced, renamed, and its directory synced (and a
//! directory just made for it, in its parent), before the next file is
//! written.
//!
//! Secret keys are files of mode 0600, in the signed-note form
//! `PRIVATE+KEY+<name>+<id>+<base64(type || seed)>` (Go's `note` package
//! for type 0x01; the same form with type 0x04 for a witness). The tool
//! refuses one that others can read and never prints one.

use crate::tlog::{self, Checkpoint, Hash, KeyKind, NoteKey};
use crate::transparency::{self, DirTiles};
use base64::Engine as _;
use ed25519_dalek::SigningKey;
use sha2::{Digest, Sha256};
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use zeroize::Zeroizing;

const SECRET_PREFIX: &str = "PRIVATE+KEY+";
const MAX_SECRET_BYTES: u64 = 1024;
const MAX_ENTRY_BYTES: usize = u16::MAX as usize;

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// A key name the pin script takes: letters, digits and `._~:/-`.
pub fn check_name(name: &str) -> Result<(), String> {
    let ok = (1..=255).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._~:/-".contains(&b));
    if ok {
        Ok(())
    } else {
        Err(format!(
            "key name {name:?}: 1 to 255 letters, digits and ._~:/- only"
        ))
    }
}

/// SHA-256 of the verifier key's line, its first 40 hex digits in groups of
/// four: what is written on paper when the key is made, and compared when it
/// is pinned (`scripts/pin-transparency-log.sh` prints the same).
pub fn fingerprint(vkey: &str) -> String {
    let h = tlog::hex(&Sha256::digest(vkey.as_bytes())).to_uppercase();
    h.as_bytes()[..40]
        .chunks(4)
        .map(|c| String::from_utf8_lossy(c).into_owned())
        .collect::<Vec<_>>()
        .join(" ")
}

/// A secret key and its verifier key.
pub struct Secret {
    pub key: NoteKey,
    signing: SigningKey,
}

impl Secret {
    /// A new key from the kernel CSPRNG.
    pub fn generate(name: &str, kind: KeyKind) -> Result<Self, String> {
        use std::io::Read as _;
        check_name(name)?;
        let mut seed = Zeroizing::new([0u8; 32]);
        std::fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(seed.as_mut()))
            .map_err(|e| format!("/dev/urandom: {e}"))?;
        let signing = SigningKey::from_bytes(&seed);
        let key = NoteKey::new(name, kind, signing.verifying_key().to_bytes())?;
        Ok(Secret { key, signing })
    }

    /// `PRIVATE+KEY+<name>+<id>+<base64(type || seed)>`.
    fn text(&self) -> Zeroizing<String> {
        let mut raw = Zeroizing::new(vec![match self.key.kind {
            KeyKind::Ed25519 => tlog::SIG_ED25519,
            KeyKind::CosignatureV1 => tlog::SIG_COSIGNATURE_V1,
        }]);
        raw.extend_from_slice(self.signing.as_bytes());
        Zeroizing::new(format!(
            "{SECRET_PREFIX}{}+{:08x}+{}\n",
            self.key.name,
            self.key.id,
            b64(&raw)
        ))
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let body = text.strip_suffix('\n').unwrap_or(text);
        let rest = body
            .strip_prefix(SECRET_PREFIX)
            .ok_or("secret key: not PRIVATE+KEY+<name>+<id>+<key>")?;
        let mut parts = rest.splitn(3, '+');
        let (Some(name), Some(id), Some(key)) = (parts.next(), parts.next(), parts.next()) else {
            return Err("secret key: not PRIVATE+KEY+<name>+<id>+<key>".into());
        };
        let raw = Zeroizing::new(tlog::b64_canonical(key).map_err(|_| "secret key: bad base64")?);
        let kind = match raw.first() {
            Some(&tlog::SIG_ED25519) => KeyKind::Ed25519,
            Some(&tlog::SIG_COSIGNATURE_V1) => KeyKind::CosignatureV1,
            _ => return Err(format!("secret key {name}: unknown type")),
        };
        let seed: Zeroizing<[u8; 32]> = Zeroizing::new(
            raw[1..]
                .try_into()
                .map_err(|_| format!("secret key {name}: not 32 bytes"))?,
        );
        let signing = SigningKey::from_bytes(&seed);
        let key = NoteKey::new(name, kind, signing.verifying_key().to_bytes())?;
        if format!("{:08x}", key.id) != id {
            return Err(format!("secret key {name}: key ID {id} is not the key's"));
        }
        Ok(Secret { key, signing })
    }

    /// Read from a file only its owner can read.
    pub fn read(path: &Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if meta.permissions().mode() & 0o077 != 0 {
            return Err(format!(
                "{}: readable by others (mode {:o}); chmod 600 it, and treat the key as exposed",
                path.display(),
                meta.permissions().mode() & 0o777
            ));
        }
        let bytes = Zeroizing::new(
            crate::fsread::read_capped(path, MAX_SECRET_BYTES)
                .map_err(|e| format!("{}: {e}", path.display()))?,
        );
        let text =
            std::str::from_utf8(&bytes).map_err(|_| format!("{}: not UTF-8", path.display()))?;
        Self::parse(text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Written to a new file of mode 0600; an existing file is never
    /// replaced, a symbolic link in its place included. The file is made in
    /// its directory as `open_dir_no_link` opens it: through no symbolic
    /// link, so that the key lands where its path says.
    pub fn write_new(&self, path: &Path) -> Result<(), String> {
        use std::io::Write as _;
        use std::os::fd::{AsRawFd as _, FromRawFd as _};
        use std::os::unix::ffi::OsStrExt as _;
        let err = |e: std::io::Error| format!("{}: {e}", path.display());
        let name = path
            .file_name()
            .ok_or_else(|| format!("{}: not a file name", path.display()))?;
        let name = std::ffi::CString::new(name.as_bytes())
            .map_err(|_| format!("{}: a NUL byte in the name", path.display()))?;
        let dir = open_dir_no_link(dir_of(path)).map_err(|e| format!("{}: {e}", path.display()))?;
        let (flags, mode): (libc::c_int, libc::c_uint) = (
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o600,
        );
        // SAFETY: `dir` is an open directory and `name` a NUL-terminated
        // string, both alive for the call; a descriptor returned is owned
        // by nothing else.
        let fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), flags, mode) };
        if fd < 0 {
            let e = std::io::Error::last_os_error();
            return Err(match e.kind() {
                std::io::ErrorKind::AlreadyExists => format!(
                    "{}: already exists; a key is never overwritten",
                    path.display()
                ),
                _ => err(e),
            });
        }
        // SAFETY: `fd` was just opened and is owned by nothing else.
        let mut f = unsafe { std::fs::File::from_raw_fd(fd) };
        f.write_all(self.text().as_bytes())
            .and_then(|()| f.sync_all())
            .map_err(err)
    }

    fn sign(&self, text: &str, time: u64) -> String {
        tlog::sign_line(text, &self.key, &self.signing, time)
    }
}

/// `path` with `suffix` appended to its file name.
fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// The directory a file is in; `.` for a bare file name.
fn dir_of(path: &Path) -> &Path {
    match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    }
}

/// `dir` opened one name at a time from the root (or from the current
/// directory, for a relative path), each with O_NOFOLLOW: a symbolic link
/// anywhere in the path is refused and named, never followed. The error
/// lacks the path asked for, which the caller says.
fn open_dir_no_link(dir: &Path) -> Result<std::fs::File, String> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::ffi::OsStrExt as _;
    use std::path::Component;
    // O_PATH: a directory is walked through, never read, so one that can
    // be searched but not listed still leads on.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let walk = libc::O_PATH;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let walk = libc::O_RDONLY;
    let flags = walk | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    let start = if dir.has_root() { "/" } else { "." };
    let mut at = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(flags)
        .open(start)
        .map_err(|e| format!("{start}: {e}"))?;
    let mut walked = PathBuf::new();
    for c in dir.components() {
        walked.push(c);
        let name = match c {
            Component::Normal(_) | Component::ParentDir => c.as_os_str(),
            Component::RootDir | Component::CurDir | Component::Prefix(_) => continue,
        };
        let name = std::ffi::CString::new(name.as_bytes())
            .map_err(|_| "a NUL byte in the path".to_string())?;
        // SAFETY: `at` is an open directory and `name` a NUL-terminated
        // string, both alive for the call; a descriptor returned is owned
        // by nothing else.
        let fd = unsafe { libc::openat(at.as_raw_fd(), name.as_ptr(), flags) };
        if fd < 0 {
            let e = std::io::Error::last_os_error();
            // O_NOFOLLOW on a link: ELOOP, or ENOTDIR with O_DIRECTORY.
            let link = std::fs::symlink_metadata(&walked).is_ok_and(|m| m.file_type().is_symlink());
            return Err(if link {
                format!(
                    "{} is a symbolic link; a secret key is written through no link: name the \
                     directory itself",
                    walked.display()
                )
            } else {
                format!("{}: {e}", walked.display())
            });
        }
        // SAFETY: `fd` was just opened and is owned by nothing else.
        at = unsafe { std::fs::File::from_raw_fd(fd) };
    }
    Ok(at)
}

/// `dir`, made with any missing directory above it if it is missing; each
/// one made is synced in its parent, so that a file synced in it later
/// cannot be lost with the directory's own entry.
fn create_dir_synced(dir: &Path) -> Result<(), String> {
    let err = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    let mut made = Vec::new();
    let mut d = dir;
    while !d.try_exists().map_err(|e| err(d, e))? {
        made.push(d);
        let up = dir_of(d);
        if up == d {
            break;
        }
        d = up;
    }
    if made.is_empty() {
        return Ok(());
    }
    std::fs::create_dir_all(dir).map_err(|e| err(dir, e))?;
    for d in made.iter().rev() {
        let up = dir_of(d);
        std::fs::File::open(up)
            .and_then(|f| f.sync_all())
            .map_err(|e| err(up, e))?;
    }
    Ok(())
}

/// Written to a new `<path>.tmp` (one left there is removed first, a
/// symbolic link included, and never followed), synced, renamed over
/// `path`, then its directory synced, and each directory made for it synced
/// in its parent: when it returns, the new bytes are on disk under `path`.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write as _;
    let dir = dir_of(path);
    let err = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    create_dir_synced(dir)?;
    let tmp = sibling(path, ".tmp");
    match std::fs::remove_file(&tmp) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(err(&tmp, e)),
    }
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(&tmp)
        .map_err(|e| err(&tmp, e))?;
    f.write_all(bytes)
        .and_then(|()| f.sync_all())
        .map_err(|e| err(&tmp, e))?;
    drop(f);
    std::fs::rename(&tmp, path).map_err(|e| err(path, e))?;
    std::fs::File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(|e| err(dir, e))
}

/// A witness's state file, named through the real path of its directory
/// (made if missing), so that every spelling of one path takes one lock. A
/// state file that is a symbolic link, or not a regular file, is refused:
/// its lock would be the link's, beside the state's own, and its new state
/// would replace the link.
fn state_path(state: &Path) -> Result<PathBuf, String> {
    let name = state
        .file_name()
        .ok_or_else(|| format!("{}: not a file name", state.display()))?;
    let dir = dir_of(state);
    create_dir_synced(dir)?;
    let path = std::fs::canonicalize(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .join(name);
    match std::fs::symlink_metadata(&path) {
        Ok(m) if m.file_type().is_symlink() => Err(format!(
            "{}: a symbolic link; name the state file itself",
            path.display()
        )),
        Ok(m) if !m.is_file() => Err(format!("{}: not a regular file", path.display())),
        Ok(_) => Ok(path),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(path),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// The state's checkpoint text, `None` before the first cosignature; read
/// without following a symbolic link, from a regular file only.
fn read_state(state: &Path) -> Result<Option<String>, String> {
    use std::io::Read as _;
    let err = |e: std::io::Error| format!("{}: {e}", state.display());
    let mut f = match std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(state)
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
            return Err(format!(
                "{}: a symbolic link; name the state file itself",
                state.display()
            ))
        }
        Err(e) => return Err(err(e)),
    };
    if !f.metadata().map_err(err)?.is_file() {
        return Err(format!("{}: not a regular file", state.display()));
    }
    let mut text = String::new();
    f.read_to_string(&mut text).map_err(err)?;
    Ok(Some(text))
}

/// An exclusive lock on a witness's state: `<state>.lock`, created next to
/// it (mode 0600, never through a symbolic link) and kept, locked with
/// flock(2). Refused unless it is a regular file owned by the user running
/// the tool: another user's could be held by its owner for ever. Another
/// holder makes this wait. Released when the file is dropped.
fn lock_state(state: &Path) -> Result<std::fs::File, String> {
    // SAFETY: geteuid has no preconditions.
    lock_file_as(&sibling(state, ".lock"), unsafe { libc::geteuid() })
}

/// An exclusive lock on a log: `<dir>/.lock`, an empty file created in the
/// log's directory (made if missing) and kept, opened and checked as
/// `lock_state` does. Every write of the log holds it, and checks under it
/// that the checkpoint on disk is still the one it read (`Log::unchanged`).
fn lock_log(dir: &Path) -> Result<std::fs::File, String> {
    create_dir_synced(dir)?;
    // SAFETY: geteuid has no preconditions.
    lock_file_as(&dir.join(".lock"), unsafe { libc::geteuid() })
}

/// The lock file at `path` for the user `uid`: created (mode 0600, never
/// through a symbolic link) or reused if it is a regular file `uid` owns,
/// then locked, waiting for another holder.
fn lock_file_as(path: &Path, uid: u32) -> Result<std::fs::File, String> {
    use std::os::unix::fs::MetadataExt as _;
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .map_err(err)?;
    let m = f.metadata().map_err(err)?;
    if !m.is_file() {
        return Err(format!("{}: not a regular file", path.display()));
    }
    if m.uid() != uid {
        return Err(format!(
            "{}: owned by uid {}, not by this user ({uid})",
            path.display(),
            m.uid()
        ));
    }
    f.lock().map_err(err)?;
    Ok(f)
}

/// The name of a log is the log's alone: a signature line under the
/// origin's name is the log's, and that is how this tool tells it from a
/// cosignature (`witness_request`, `proof`). A witness key that carries
/// that name is refused wherever one is taken, as a pin that names it is
/// (`transparency::pinned_shape`): its cosignature would be read as a
/// signature of the log and never counted.
pub fn witness_named_apart(witness: &NoteKey, origin: &str) -> Result<(), String> {
    if witness.name == origin {
        return Err(format!(
            "the witness key {} {:08x} carries the log's name: a witness is named by its own key, \
             and a signature under the log's name is the log's",
            witness.name, witness.id
        ));
    }
    Ok(())
}

/// Refuses a checkpoint that holds, under the log's name, a line that is
/// not an Ed25519 signature (64 bytes): a cosignature, which carries its
/// time before the signature, made by a witness named as the log.
fn no_cosignature_under_the_logs_name(n: &tlog::Note, origin: &str) -> Result<(), String> {
    match n
        .sigs
        .iter()
        .find(|s| s.name == origin && s.bytes.len() != 64)
    {
        Some(s) => Err(format!(
            "the checkpoint holds a line of {} {:08x} that is not a signature of the log: a \
             cosignature whose witness carries the log's name. A witness is named by its own key; \
             this line is counted by no one, remove it from the checkpoint",
            s.name, s.id
        )),
        None => Ok(()),
    }
}

/// The time a cosignature/v1 signature carries (its first 8 bytes).
fn cosigned_at(sig: &tlog::NoteSig) -> u64 {
    sig.bytes
        .first_chunk::<8>()
        .map_or(0, |t| u64::from_be_bytes(*t))
}

/// A tile is written once: the same bytes again are fine, others are refused.
fn write_tile(path: &Path, bytes: &[u8]) -> Result<(), String> {
    match std::fs::read(path) {
        Ok(old) if old == bytes => Ok(()),
        Ok(_) => Err(format!(
            "{}: already written with other bytes; the log would rewrite its history",
            path.display()
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => write_atomic(path, bytes),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// `tile/entries/<N>[.p/<W>]`.
fn bundle_path(index: u64, width: u64) -> String {
    let base = format!("tile/entries/{}", tlog::tile_index_path(index));
    if width == tlog::TILE_WIDTH {
        base
    } else {
        format!("{base}.p/{width}")
    }
}

/// A log of static files: its entries, their leaf hashes, its checkpoint.
pub struct Log {
    pub dir: PathBuf,
    /// The origin of its checkpoint; None for a log never published.
    pub origin: Option<String>,
    pub entries: Vec<Vec<u8>>,
    pub leaves: Vec<Hash>,
    /// The checkpoint as a signed note, cosignatures included.
    pub note: Option<String>,
}

/// The checkpoint file of the log in `dir`, `None` when there is none.
fn read_note(dir: &Path) -> Result<Option<String>, String> {
    let cp_path = dir.join("checkpoint");
    match crate::fsread::read_capped(&cp_path, tlog::MAX_NOTE_BYTES as u64) {
        Ok(b) => String::from_utf8(b)
            .map(Some)
            .map_err(|_| format!("{}: not UTF-8", cp_path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", cp_path.display())),
    }
}

impl Log {
    /// The log in `dir`, every entry read again and checked against the
    /// checkpoint's root. A directory without a checkpoint is an empty log.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let cp_path = dir.join("checkpoint");
        let Some(note) = read_note(dir)? else {
            if dir.join("tile").exists() {
                return Err(format!(
                    "{}: tiles without a checkpoint; not a log this tool wrote",
                    dir.display()
                ));
            }
            return Ok(Log {
                dir: dir.into(),
                origin: None,
                entries: Vec::new(),
                leaves: Vec::new(),
                note: None,
            });
        };
        let n = tlog::parse_note(&note).map_err(|e| format!("{}: {e}", cp_path.display()))?;
        let cp =
            tlog::parse_checkpoint(&n.text).map_err(|e| format!("{}: {e}", cp_path.display()))?;
        let mut entries = Vec::with_capacity(cp.size as usize);
        let mut index = 0u64;
        while (entries.len() as u64) < cp.size {
            let width = (cp.size - index * tlog::TILE_WIDTH).min(tlog::TILE_WIDTH);
            let rel = bundle_path(index, width);
            let path = dir.join(&rel);
            let bytes =
                crate::fsread::read_capped(&path, tlog::TILE_WIDTH * (2 + MAX_ENTRY_BYTES as u64))
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            let mut rest = bytes.as_slice();
            for _ in 0..width {
                let (len, tail) = rest
                    .split_first_chunk::<2>()
                    .ok_or_else(|| format!("{rel}: fewer than {width} entries"))?;
                let len = u16::from_be_bytes(*len) as usize;
                if tail.len() < len {
                    return Err(format!("{rel}: an entry runs past the bundle"));
                }
                entries.push(tail[..len].to_vec());
                rest = &tail[len..];
            }
            if !rest.is_empty() {
                return Err(format!("{rel}: bytes after its {width} entries"));
            }
            index += 1;
        }
        let leaves: Vec<Hash> = entries.iter().map(|e| tlog::leaf_hash(e)).collect();
        let root = tlog::mth_of(&leaves);
        if root != cp.root {
            return Err(format!(
                "{}: its entries give the root {}, the checkpoint says {}; the log is not used",
                dir.display(),
                tlog::hex(&root),
                tlog::hex(&cp.root)
            ));
        }
        Ok(Log {
            dir: dir.into(),
            origin: Some(cp.origin),
            entries,
            leaves,
            note: Some(note),
        })
    }

    pub fn size(&self) -> u64 {
        self.leaves.len() as u64
    }

    /// Under the log's lock: refused unless the checkpoint on disk is still
    /// the one this handle read. A write from an older copy would take the
    /// log back, or fork it from the size that copy had.
    fn unchanged(&self) -> Result<(), String> {
        if read_note(&self.dir)? != self.note {
            return Err(format!(
                "{}: the log changed since it was opened (another write came first); \
                 nothing written, open it again",
                self.dir.display()
            ));
        }
        Ok(())
    }

    /// The index of an entry, if the log holds it.
    pub fn find(&self, entry: &[u8]) -> Option<u64> {
        let leaf = tlog::leaf_hash(entry);
        self.leaves
            .iter()
            .position(|l| *l == leaf)
            .map(|i| i as u64)
    }

    /// Append entries, write their bundles and tiles, then the checkpoint
    /// signed by the log key alone. Returns the indexes and the note. The
    /// key must be the one whose signature the current checkpoint carries;
    /// nothing is written otherwise. The writes hold the log's lock
    /// (`lock_log`), and nothing is written if another write changed the
    /// log since this handle read it.
    pub fn append(
        &mut self,
        secret: &Secret,
        new: &[Vec<u8>],
    ) -> Result<(Vec<u64>, String), String> {
        if secret.key.kind != KeyKind::Ed25519 {
            return Err(format!(
                "{} is not a log key (a witness's cosignature/v1 key)",
                secret.key.name
            ));
        }
        if let Some(origin) = &self.origin {
            if *origin != secret.key.name {
                return Err(format!(
                    "the log's origin is {origin:?}, this key is named {:?}: a log is signed by the key named by its origin",
                    secret.key.name
                ));
            }
        }
        // A name is not a key: another key made under the log's origin would
        // sign a checkpoint the witnesses and the pinned relays refuse. The
        // checkpoint on disk must verify under the key given.
        if let Some(note) = &self.note {
            let n = tlog::parse_note(note)?;
            tlog::open_note(&n, std::slice::from_ref(&secret.key)).map_err(|e| {
                format!(
                    "the log's checkpoint does not verify under this key ({} {:08x}): {e}; \
                     a log is appended to with the key that signed its checkpoint",
                    secret.key.name, secret.key.id
                )
            })?;
        }
        if new.is_empty() {
            return Err("nothing to append".into());
        }
        for (i, e) in new.iter().enumerate() {
            if e.len() > MAX_ENTRY_BYTES {
                return Err(format!("an entry of {} bytes", e.len()));
            }
            if let Some(at) = self.find(e) {
                return Err(format!(
                    "entry {} is already in the log at index {at}",
                    i + 1
                ));
            }
            if new[..i].contains(e) {
                return Err(format!("entry {} is given twice", i + 1));
            }
        }
        let first = self.size();
        let mut entries = self.entries.clone();
        entries.extend(new.iter().cloned());
        let leaves: Vec<Hash> = entries.iter().map(|e| tlog::leaf_hash(e)).collect();
        // Everything is computed before anything is written.
        let mut files: Vec<(String, Vec<u8>)> = Vec::new();
        for (n, chunk) in entries.chunks(tlog::TILE_WIDTH as usize).enumerate() {
            let mut b = Vec::new();
            for e in chunk {
                b.extend_from_slice(&(e.len() as u16).to_be_bytes());
                b.extend_from_slice(e);
            }
            files.push((bundle_path(n as u64, chunk.len() as u64), b));
        }
        let mut level = leaves.clone();
        let mut lvl = 0u32;
        while !level.is_empty() {
            for (n, chunk) in level.chunks(tlog::TILE_WIDTH as usize).enumerate() {
                files.push((
                    tlog::tile_path(lvl, n as u64, chunk.len() as u64),
                    chunk.iter().flatten().copied().collect(),
                ));
            }
            level = level
                .as_chunks::<{ tlog::TILE_WIDTH as usize }>()
                .0
                .iter()
                .map(|c| tlog::mth_of(c.as_slice()))
                .collect();
            lvl += 1;
        }
        let _held = lock_log(&self.dir)?;
        self.unchanged()?;
        for (rel, bytes) in &files {
            let path = self.dir.join(rel);
            if let Ok(old) = std::fs::read(&path) {
                if old != *bytes {
                    return Err(format!(
                        "{}: already written with other bytes; the log would rewrite its history",
                        path.display()
                    ));
                }
            }
        }
        for (rel, bytes) in &files {
            write_tile(&self.dir.join(rel), bytes)?;
        }
        let text = Checkpoint {
            origin: secret.key.name.clone(),
            size: leaves.len() as u64,
            root: tlog::mth_of(&leaves),
            extensions: vec![],
        }
        .text();
        let note = format!("{text}\n{}", secret.sign(&text, 0));
        write_atomic(&self.dir.join("checkpoint"), note.as_bytes())?;
        self.entries = entries;
        self.leaves = leaves;
        self.origin = Some(secret.key.name.clone());
        self.note = Some(note.clone());
        Ok(((first..self.size()).collect(), note))
    }

    fn checkpoint(&self) -> Result<(String, tlog::Note, Checkpoint), String> {
        let note = self
            .note
            .clone()
            .ok_or_else(|| format!("{}: an empty log, nothing appended yet", self.dir.display()))?;
        let n = tlog::parse_note(&note)?;
        let cp = tlog::parse_checkpoint(&n.text)?;
        Ok((note, n, cp))
    }

    /// The tlog-witness `add-checkpoint` body: `old <size>`, the consistency
    /// proof from that size to the checkpoint's, a blank line, the
    /// checkpoint as the log signed it (cosignatures left out).
    pub fn witness_request(&self, old: u64) -> Result<String, String> {
        let (_, n, cp) = self.checkpoint()?;
        if old > cp.size {
            return Err(format!(
                "old size {old} is past the checkpoint's {}",
                cp.size
            ));
        }
        let origin = self.origin.as_deref().unwrap_or_default();
        no_cosignature_under_the_logs_name(&n, origin)?;
        let log_sigs: Vec<&tlog::NoteSig> = n.sigs.iter().filter(|s| s.name == origin).collect();
        if log_sigs.is_empty() {
            return Err("the checkpoint has no signature of its log".into());
        }
        let proof = if old == 0 || old == cp.size {
            Vec::new()
        } else {
            tlog::consistency_proof(&mut tlog::Leaves(&self.leaves), old, cp.size)?
        };
        let mut s = format!("old {old}\n");
        for h in &proof {
            s.push_str(&b64(h));
            s.push('\n');
        }
        s.push('\n');
        s.push_str(&n.text);
        s.push('\n');
        for sig in log_sigs {
            let mut raw = sig.id.to_be_bytes().to_vec();
            raw.extend_from_slice(&sig.bytes);
            s.push_str(&format!("\u{2014} {} {}\n", sig.name, b64(&raw)));
        }
        Ok(s)
    }

    /// Refuses a witness key named as this log (`witness_named_apart`). The
    /// tool asks this of the keys it is given before it reads a line, so
    /// the refusal does not wait on its standard input.
    pub fn witnesses_named_apart(&self, witnesses: &[NoteKey]) -> Result<(), String> {
        let origin = self.origin.as_deref().unwrap_or_default();
        for key in witnesses {
            witness_named_apart(key, origin)?;
        }
        Ok(())
    }

    /// Add witness signature lines to the checkpoint: each must verify under
    /// one of `witnesses`, for this checkpoint's text, or nothing is added.
    /// A witness key named as the log is refused (`witness_named_apart`).
    /// The write holds the log's lock, and nothing is written if another
    /// write changed the log since this handle read it.
    pub fn add_cosignatures(
        &mut self,
        witnesses: &[NoteKey],
        lines: &str,
    ) -> Result<usize, String> {
        let (_, n, _) = self.checkpoint()?;
        self.witnesses_named_apart(witnesses)?;
        let mut sigs = n.sigs.clone();
        let mut count = 0;
        for line in lines.lines().filter(|l| !l.trim().is_empty()) {
            let one = tlog::parse_note(&format!("{}\n{line}\n", n.text))
                .map_err(|e| format!("cosignature line {line:?}: {e}"))?;
            let sig = &one.sigs[0];
            let Some(key) = witnesses
                .iter()
                .find(|k| k.name == sig.name && k.id == sig.id)
            else {
                return Err(format!(
                    "a cosignature of {} {:08x}, a witness not named on the command line",
                    sig.name, sig.id
                ));
            };
            if key.kind != KeyKind::CosignatureV1 {
                return Err(format!("{}: not a cosignature/v1 key", key.name));
            }
            tlog::open_note(&one, std::slice::from_ref(key))
                .map_err(|e| format!("the cosignature of {} does not verify: {e}", key.name))?;
            // One line per witness: a newer cosignature replaces an older one.
            match sigs
                .iter_mut()
                .find(|s| s.name == sig.name && s.id == sig.id)
            {
                Some(have) if cosigned_at(have) < cosigned_at(sig) => {
                    *have = sig.clone();
                    count += 1;
                }
                Some(_) => {}
                None => {
                    sigs.push(sig.clone());
                    count += 1;
                }
            }
        }
        if count > 0 {
            let mut note = format!("{}\n", n.text);
            for s in &sigs {
                let mut raw = s.id.to_be_bytes().to_vec();
                raw.extend_from_slice(&s.bytes);
                note.push_str(&format!("\u{2014} {} {}\n", s.name, b64(&raw)));
            }
            tlog::parse_note(&note)?;
            let _held = lock_log(&self.dir)?;
            self.unchanged()?;
            write_atomic(&self.dir.join("checkpoint"), note.as_bytes())?;
            self.note = Some(note);
        }
        Ok(count)
    }

    /// The `c2sp.org/tlog-proof@v1` file of an entry against the current
    /// checkpoint, which must carry at least one cosignature: a line under
    /// another name than the log's. A checkpoint with a cosignature under
    /// the log's name is refused and said to hold one.
    pub fn proof(&self, entry: &[u8]) -> Result<(u64, String), String> {
        let (note, n, cp) = self.checkpoint()?;
        let index = self
            .find(entry)
            .ok_or("this reference is not in the log: append it first")?;
        let origin = self.origin.as_deref().unwrap_or_default();
        no_cosignature_under_the_logs_name(&n, origin)?;
        if !n.sigs.iter().any(|s| s.name != origin) {
            return Err(
                "the checkpoint has no cosignature yet: witness-request, cosign, add-cosignatures first"
                    .into(),
            );
        }
        let hashes = tlog::inclusion_proof(&mut tlog::Leaves(&self.leaves), index, cp.size)?;
        Ok((index, tlog::format_tlog_proof(index, &hashes, &note)))
    }
}

/// What `cosign` refuses of the two keys alone, whatever the request: a
/// secret that is not a witness key, and a witness key named as the log
/// (`witness_named_apart`). The tool asks this before it reads a request,
/// so a refusal the keys decide does not wait on its standard input.
pub fn may_cosign(witness: &Secret, log: &NoteKey) -> Result<(), String> {
    if witness.key.kind != KeyKind::CosignatureV1 {
        return Err(format!("{} is not a witness key", witness.key.name));
    }
    witness_named_apart(&witness.key, &log.name).map_err(|e| format!("refused: {e}"))
}

/// A witness answering a tlog-witness `add-checkpoint` request for one log:
/// the checkpoint signed by `log`, `old` equal to the size it last cosigned
/// (kept in `state`, the checkpoint text), the consistency proof from that
/// checkpoint to this one. Returns its cosignature line at `time`.
///
/// The state is read, checked against and replaced under an exclusive lock
/// on `<state>.lock` (`lock_state`): of two requests from the same size, the
/// second waits, reads the state the first wrote, and is refused with 409.
/// The state is named through its directory's real path, and one that is a
/// symbolic link is refused (`state_path`), so one state has one lock. The
/// new state is on disk, file and directory synced, before the cosignature
/// is returned.
pub fn cosign(
    witness: &Secret,
    log: &NoteKey,
    state: &Path,
    request: &str,
    time: u64,
) -> Result<String, String> {
    may_cosign(witness, log)?;
    let tlog::AddCheckpoint {
        old,
        hashes: proof,
        checkpoint: note,
    } = tlog::parse_add_checkpoint(request)?;
    let n = tlog::parse_note(&note)?;
    tlog::open_note(&n, std::slice::from_ref(log)).map_err(|e| {
        format!(
            "refused: the checkpoint is not signed by the log {}: {e}",
            log.name
        )
    })?;
    let cp = tlog::parse_checkpoint(&n.text)?;
    if cp.origin != log.name {
        return Err(format!(
            "refused: a checkpoint of {:?}, this witness serves {:?}",
            cp.origin, log.name
        ));
    }
    let state = &state_path(state)?;
    let _held = lock_state(state)?;
    let last = read_state(state)?
        .map(|t| tlog::parse_checkpoint(&t).map_err(|e| format!("{}: {e}", state.display())))
        .transpose()?;
    let last_size = last.as_ref().map_or(0, |c| c.size);
    if let Some(l) = &last {
        if l.origin != cp.origin {
            return Err(format!(
                "{}: the state of another log, {:?}",
                state.display(),
                l.origin
            ));
        }
    }
    if old != last_size {
        return Err(format!(
            "refused (409 Conflict): old size {old}, this witness's last cosigned size is {last_size}"
        ));
    }
    if cp.size < old {
        return Err(format!(
            "refused: the log went back from {old} to {}",
            cp.size
        ));
    }
    match &last {
        None if !proof.is_empty() => {
            return Err("refused: a consistency proof from the empty tree is not empty".into())
        }
        None => {}
        Some(l) => tlog::verify_consistency(l.size, cp.size, &proof, &l.root, &cp.root)
            .map_err(|e| format!("refused (422): consistency proof: {e}"))?,
    }
    write_atomic(state, n.text.as_bytes())?;
    Ok(witness.sign(&n.text, time))
}

/// A pin file (`scripts/pin-transparency-log.sh`): origin, log, witnesses,
/// quorum, max-age, tiles; '#' comments.
pub struct PinFile {
    pub origin: String,
    pub log: String,
    pub witnesses: Vec<String>,
    pub quorum: usize,
    pub max_age_s: u64,
    pub tiles: String,
}

impl PinFile {
    pub fn parse(text: &str) -> Result<Self, String> {
        let (mut origin, mut log, mut quorum, mut age, mut tiles) = (None, None, None, None, None);
        let mut witnesses = Vec::new();
        for line in text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            let (k, v) = line
                .split_once(' ')
                .ok_or_else(|| format!("pin line {line:?}"))?;
            let v = v.trim().to_string();
            let slot = match k {
                "origin" => &mut origin,
                "log" => &mut log,
                "quorum" => &mut quorum,
                "max-age" => &mut age,
                "tiles" => &mut tiles,
                "witness" => {
                    witnesses.push(v);
                    continue;
                }
                _ => return Err(format!("pin: unknown line {k:?}")),
            };
            if slot.replace(v).is_some() {
                return Err(format!("pin: {k} twice"));
            }
        }
        let need = |v: Option<String>, k: &str| v.ok_or_else(|| format!("pin: no {k} line"));
        Ok(PinFile {
            origin: need(origin, "origin")?,
            log: need(log, "log")?,
            witnesses,
            quorum: need(quorum, "quorum")?
                .parse()
                .map_err(|_| "pin: quorum is not a number")?,
            max_age_s: tlog::decimal(&need(age, "max-age")?)
                .map_err(|e| format!("pin: max-age {e}"))?,
            tiles: need(tiles, "tiles")?,
        })
    }

    /// The policy of this file, as a build that pins it reads it, less one
    /// refusal: a REHEARSAL name is taken here (`transparency::pinned_shape`)
    /// and refused by a build (`transparency::pinned`).
    pub fn policy(&self) -> Result<transparency::Policy, String> {
        fn leak(s: &str) -> &'static str {
            Box::leak(s.to_string().into_boxed_str())
        }
        let witnesses: Vec<&'static str> = self.witnesses.iter().map(|w| leak(w)).collect();
        transparency::pinned_shape(&transparency::Pin {
            origin: leak(&self.origin),
            log_key: leak(&self.log),
            witnesses: Box::leak(witnesses.into_boxed_slice()),
            quorum: self.quorum,
            max_age_s: self.max_age_s,
            tiles: leak(&self.tiles),
        })
    }
}

/// The relay's check of a reference and its `.tlog-proof` against a pin
/// file, the log's files read from `tiles_dir` or from the pinned location.
/// `state_dir` holds the last checkpoint verified, as the relay keeps it.
pub fn verify(
    pin: &PinFile,
    reference: &Path,
    tiles_dir: Option<&Path>,
    state_dir: &Path,
    now: u64,
) -> Result<transparency::Logged, String> {
    let policy = pin.policy()?;
    let bytes = crate::fsread::read_capped(reference, crate::reference::MAX_BYTES)
        .map_err(|e| format!("{}: {e}", reference.display()))?;
    let proof_path = transparency::proof_path(reference);
    let proof = crate::fsread::read_capped(&proof_path, transparency::MAX_PROOF_BYTES)
        .map_err(|e| format!("{}: {e}", proof_path.display()))?;
    let proof =
        String::from_utf8(proof).map_err(|_| format!("{}: not UTF-8", proof_path.display()))?;
    let source: Box<dyn tlog::TileSource> = match tiles_dir {
        Some(d) => Box::new(DirTiles(d.into())),
        None => policy.source(reference),
    };
    transparency::check(&bytes, &proof, &policy, source.as_ref(), state_dir, now)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SECURITY: a lock file owned by another user is refused, before it is
    /// locked: its owner could hold it for ever, and no request would be
    /// cosigned.
    #[test]
    fn a_lock_file_of_another_user_is_refused() {
        let t = tempfile::tempdir().unwrap();
        let state = t.path().join("state");
        // SAFETY: geteuid has no preconditions.
        let me = unsafe { libc::geteuid() };
        let lock = sibling(&state, ".lock");
        assert!(lock_file_as(&lock, me).is_ok());
        let err = lock_file_as(&lock, me.wrapping_add(1)).unwrap_err();
        assert!(err.contains("owned by uid"), "{err}");
    }

    /// Every directory made for a file is there once the file is written,
    /// and no temporary is left.
    #[test]
    fn missing_directories_are_made() {
        let t = tempfile::tempdir().unwrap();
        let file = t.path().join("a/b/c/file");
        write_atomic(&file, b"x").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"x");
        write_atomic(&file, b"y").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"y");
        assert!(!t.path().join("a/b/c/file.tmp").exists());
    }
}
