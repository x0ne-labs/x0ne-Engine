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

use crate::log_range::{self, bundle_path, MAX_ENTRY_BYTES};
use crate::service_pins::{self, Document, Latest};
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
    walk_no_link(dir, false, "a secret key is written through no link")?.map_err(|missing| {
        format!(
            "{}: {}",
            missing.display(),
            std::io::Error::from_raw_os_error(libc::ENOENT)
        )
    })
}

/// `dir` opened as `open_dir_no_link` opens it, `why` ending the message
/// that names a link. With `make`, each directory missing on the way is
/// made (`step_no_link`); without, the first one missing is returned, as
/// the inner `Err`.
fn walk_no_link(
    dir: &Path,
    make: bool,
    why: &str,
) -> Result<Result<std::fs::File, PathBuf>, String> {
    use std::path::Component;
    let start = if dir.has_root() { "/" } else { "." };
    let mut at = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(WALK_FLAGS)
        .open(start)
        .map_err(|e| format!("{start}: {e}"))?;
    let mut walked = PathBuf::new();
    for c in dir.components() {
        walked.push(c);
        let name = match c {
            Component::Normal(_) | Component::ParentDir => c.as_os_str(),
            Component::RootDir | Component::CurDir | Component::Prefix(_) => continue,
        };
        match step_no_link(&at, name, make, &walked, why)? {
            Some(next) => at = next,
            None => return Ok(Err(walked)),
        }
    }
    Ok(Ok(at))
}

/// O_PATH: a directory is walked through, never read, so one that can be
/// searched but not listed still leads on.
#[cfg(any(target_os = "linux", target_os = "android"))]
const WALK_FLAGS: libc::c_int =
    libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
#[cfg(not(any(target_os = "linux", target_os = "android")))]
const WALK_FLAGS: libc::c_int =
    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;

/// One step of a walk through no link: the directory `name` in the one open
/// as `at`, opened with O_NOFOLLOW; `walked` is its path, for messages, and
/// `why` ends the one that names a link. A missing one is made with `make`
/// (mode 0755 before the umask, `at` synced after, so that its entry is on
/// disk), and is None without.
fn step_no_link(
    at: &std::fs::File,
    name: &std::ffi::OsStr,
    make: bool,
    walked: &Path,
    why: &str,
) -> Result<Option<std::fs::File>, String> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::ffi::OsStrExt as _;
    let name = std::ffi::CString::new(name.as_bytes())
        .map_err(|_| "a NUL byte in the path".to_string())?;
    // SAFETY: `at` is an open directory and `name` a NUL-terminated string,
    // both alive for the call; a descriptor returned is owned by nothing
    // else.
    let open = || unsafe { libc::openat(at.as_raw_fd(), name.as_ptr(), WALK_FLAGS) };
    let mut fd = open();
    if fd < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOENT) {
        if !make {
            return Ok(None);
        }
        // SAFETY: as for `open`.
        if unsafe { libc::mkdirat(at.as_raw_fd(), name.as_ptr(), 0o755) } != 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(format!("{}: {e}", walked.display()));
            }
        }
        sync_dir(at).map_err(|e| format!("{}: {e}", dir_of(walked).display()))?;
        fd = open();
    }
    if fd < 0 {
        let e = std::io::Error::last_os_error();
        // O_NOFOLLOW on a link: ELOOP, or ENOTDIR with O_DIRECTORY.
        let link = std::fs::symlink_metadata(walked).is_ok_and(|m| m.file_type().is_symlink());
        return Err(if link {
            format!(
                "{} is a symbolic link; {why}: name the directory itself",
                walked.display()
            )
        } else {
            format!("{}: {e}", walked.display())
        });
    }
    // SAFETY: `fd` was just opened and is owned by nothing else.
    Ok(Some(unsafe { std::fs::File::from_raw_fd(fd) }))
}

/// The directory open as `dir` opened again for reading: one opened O_PATH
/// can be neither listed nor synced.
fn reopen_dir(dir: &std::fs::File) -> std::io::Result<std::fs::File> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    // SAFETY: `dir` is an open directory and "." a NUL-terminated string,
    // both alive for the call; a descriptor returned is owned by nothing
    // else.
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            c".".as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `fd` was just opened and is owned by nothing else.
    Ok(unsafe { std::fs::File::from_raw_fd(fd) })
}

/// The directory open as `dir` synced: the entries made or renamed in it
/// are on disk when it returns.
fn sync_dir(dir: &std::fs::File) -> std::io::Result<()> {
    reopen_dir(dir)?.sync_all()
}

/// The entries of the directory open as `dir`, read one at a time through
/// its descriptor, none kept: `/proc/self/fd/<n>` opens the directory the
/// descriptor holds, not the path it was opened by, which may name another
/// one by now.
fn entries_of(dir: &std::fs::File) -> std::io::Result<std::fs::ReadDir> {
    use std::os::fd::AsRawFd as _;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let held = format!("/proc/self/fd/{}", dir.as_raw_fd());
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let held = format!("/dev/fd/{}", dir.as_raw_fd());
    std::fs::read_dir(held)
}

/// A path with a `.` or `..` among its names: refused as the output of
/// `consistency` before anything is done with it. The walk through no link
/// stops at the first name missing, and a `..` after it could lead to a
/// link it never saw, once the walk that makes what is missing has made
/// a directory.
fn dotted(path: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt as _;
    path.as_os_str()
        .as_bytes()
        .split(|&b| b == b'/')
        .any(|name| name == b"." || name == b"..")
}

/// `name` as a C string, `shown` the path it stands for.
fn c_name(name: &str, shown: &Path) -> Result<std::ffi::CString, String> {
    std::ffi::CString::new(name).map_err(|_| format!("{}: a NUL byte in the name", shown.display()))
}

/// The type of `name` in the directory open as `dir` (`S_IFREG`, `S_IFLNK`,
/// ...), the name itself, never what a link names; None if it is missing.
fn kind_at(dir: &std::fs::File, name: &str, shown: &Path) -> Result<Option<libc::mode_t>, String> {
    use std::os::fd::AsRawFd as _;
    let c = c_name(name, shown)?;
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `dir` is an open directory, `c` a NUL-terminated string and
    // `st` room for one stat, all alive for the call.
    let r = unsafe {
        libc::fstatat(
            dir.as_raw_fd(),
            c.as_ptr(),
            st.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if r != 0 {
        let e = std::io::Error::last_os_error();
        return if e.kind() == std::io::ErrorKind::NotFound {
            Ok(None)
        } else {
            Err(format!("{}: {e}", shown.display()))
        };
    }
    // SAFETY: fstatat returned 0: it filled `st`.
    Ok(Some(unsafe { st.assume_init() }.st_mode & libc::S_IFMT))
}

/// The regular file `name` in the directory open as `dir`, read whole if it
/// is at most `cap` bytes: opened with O_NOFOLLOW, and O_NONBLOCK so that a
/// FIFO does not hang the read; `shown` is its path, for messages.
fn read_at(dir: &std::fs::File, name: &str, cap: u64, shown: &Path) -> Result<Vec<u8>, String> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    let err = |e: std::io::Error| format!("{}: {e}", shown.display());
    let c = c_name(name, shown)?;
    // SAFETY: `dir` is an open directory and `c` a NUL-terminated string,
    // both alive for the call; a descriptor returned is owned by nothing
    // else.
    let fd = unsafe {
        libc::openat(
            dir.as_raw_fd(),
            c.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        let e = std::io::Error::last_os_error();
        return Err(if e.raw_os_error() == Some(libc::ELOOP) {
            format!(
                "{} is a symbolic link; the bodies are read and written through no link",
                shown.display()
            )
        } else {
            err(e)
        });
    }
    // SAFETY: `fd` was just opened and is owned by nothing else.
    let f = unsafe { std::fs::File::from_raw_fd(fd) };
    let m = f.metadata().map_err(err)?;
    if !m.is_file() {
        return Err(format!("{}: not a regular file", shown.display()));
    }
    crate::fsread::read_opened(f, m.len(), cap, shown).map_err(|e| {
        if e.kind() == std::io::ErrorKind::FileTooLarge {
            e.to_string()
        } else {
            err(e)
        }
    })
}

/// `bytes` written to `name` in the directory open as `dir`, by its
/// descriptor alone: through a new `<name>.tmp` there (one left there is
/// removed first, a symbolic link included, never followed), of mode 0644
/// whatever the umask, synced, then renamed over `name`. `shown` is its
/// path, for messages. The caller syncs the directory.
fn write_at(dir: &std::fs::File, name: &str, bytes: &[u8], shown: &Path) -> Result<(), String> {
    use std::io::Write as _;
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    let tmp_shown = sibling(shown, ".tmp");
    let err = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    let to = c_name(name, shown)?;
    let tmp = c_name(&format!("{name}.tmp"), shown)?;
    // SAFETY: `dir` is an open directory and `tmp` a NUL-terminated string,
    // both alive for the call.
    if unsafe { libc::unlinkat(dir.as_raw_fd(), tmp.as_ptr(), 0) } != 0 {
        let e = std::io::Error::last_os_error();
        if e.kind() != std::io::ErrorKind::NotFound {
            return Err(err(&tmp_shown, e));
        }
    }
    let (flags, mode): (libc::c_int, libc::c_uint) = (
        libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        0o644,
    );
    // SAFETY: as for unlinkat; a descriptor returned is owned by nothing
    // else.
    let fd = unsafe { libc::openat(dir.as_raw_fd(), tmp.as_ptr(), flags, mode) };
    if fd < 0 {
        return Err(err(&tmp_shown, std::io::Error::last_os_error()));
    }
    // SAFETY: `fd` was just opened and is owned by nothing else.
    let mut f = unsafe { std::fs::File::from_raw_fd(fd) };
    // The umask is the operator's; the mode is the server's, which reads it.
    let written = f
        .set_permissions(std::fs::Permissions::from_mode(0o644))
        .and_then(|()| f.write_all(bytes))
        .and_then(|()| f.sync_all())
        .map_err(|e| err(&tmp_shown, e));
    drop(f);
    let renamed = written.and_then(|()| {
        // SAFETY: `dir` is an open directory, `tmp` and `to` NUL-terminated
        // strings, all alive for the call.
        let r =
            unsafe { libc::renameat(dir.as_raw_fd(), tmp.as_ptr(), dir.as_raw_fd(), to.as_ptr()) };
        if r == 0 {
            Ok(())
        } else {
            Err(err(shown, std::io::Error::last_os_error()))
        }
    });
    if renamed.is_err() {
        // The temporary goes with the failure: what stays is the old body.
        // SAFETY: as for the first unlinkat.
        unsafe { libc::unlinkat(dir.as_raw_fd(), tmp.as_ptr(), 0) };
    }
    renamed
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

/// A witness's state `state`: the directory that holds it, reached and
/// checked as the relay's state directory is (`transparency::StateDir`:
/// walked from `/` through no link but root's or this user's, every
/// directory on the way root's or this user's and writable by no one else
/// unless root's and sticky, the directory itself this user's alone, a
/// missing one made 0700), and the state's name in it. Each file is then
/// opened relative to that directory, never through a link, and must be
/// this user's: the state writable by no one else, its lock `<state>.lock`
/// open to no one else. A witness that loses the size it cosigned cosigns,
/// from size 0, a checkpoint its log signed for another history.
fn witness_state(state: &Path) -> Result<(transparency::StateDir, String), String> {
    let name = state
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("{}: not a file name in UTF-8", state.display()))?;
    let dir = transparency::StateDir::open_dir(dir_of(state), transparency::STATE_WAIT)
        .map_err(|e| e.to_string())?;
    Ok((dir, name.to_string()))
}

/// An exclusive lock on a log: `<dir>/.lock`, an empty file created in the
/// log's directory (made if missing, mode 0600, never through a symbolic
/// link) and kept, locked with flock(2), refused unless it is a regular file
/// owned by the user running the tool. Every write of the log holds it, and
/// checks under it that the checkpoint on disk is still the one it read
/// (`Log::unchanged`).
fn lock_log(dir: &Path) -> Result<std::fs::File, String> {
    create_dir_synced(dir)?;
    // SAFETY: geteuid has no preconditions.
    lock_file_as(&dir.join(".lock"), unsafe { libc::geteuid() })
}

/// The lock file at `path` for the user `uid`: created (mode 0600, never
/// through a symbolic link) or reused if it is a regular file `uid` owns,
/// then locked, waiting for another holder.
fn lock_file_as(path: &Path, uid: u32) -> Result<std::fs::File, String> {
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    hold_lock(f, path, uid)
}

/// `.lock` in the directory open as `dir` (`out` its path), created or
/// reused as `lock_file_as` does at a path, by the descriptor alone, for the
/// user running the tool; held until the file is dropped.
fn lock_in(dir: &std::fs::File, out: &Path) -> Result<std::fs::File, String> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    let path = out.join(".lock");
    let (flags, mode): (libc::c_int, libc::c_uint) = (
        libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        0o600,
    );
    // SAFETY: `dir` is an open directory and ".lock" a NUL-terminated
    // string, both alive for the call; a descriptor returned is owned by
    // nothing else.
    let fd = unsafe { libc::openat(dir.as_raw_fd(), c".lock".as_ptr(), flags, mode) };
    if fd < 0 {
        return Err(format!(
            "{}: {}",
            path.display(),
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `fd` was just opened and is owned by nothing else.
    let f = unsafe { std::fs::File::from_raw_fd(fd) };
    // SAFETY: geteuid has no preconditions.
    hold_lock(f, &path, unsafe { libc::geteuid() })
}

/// The lock file `f`, opened at `path`: refused unless it is a regular file
/// `uid` owns, then locked, waiting for another holder.
fn hold_lock(f: std::fs::File, path: &Path, uid: u32) -> Result<std::fs::File, String> {
    use std::os::unix::fs::MetadataExt as _;
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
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
            let bytes = crate::fsread::read_capped(&path, log_range::MAX_BUNDLE_BYTES as u64)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let held = log_range::entries_of(&bytes, width).map_err(|e| format!("{rel}: {e}"))?;
            entries.extend(held.into_iter().map(<[u8]>::to_vec));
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

    /// `document` read as the next one of `service` that this log may name: written as its
    /// clients read one, its number the one after the last they take here, and each image it
    /// lists by a reference logged here, under an entry its clients do not pass over. Its
    /// signature is not looked at: x0ne asks this of a document before it signs it.
    pub fn check_service_pins(&self, service: &str, document: &[u8]) -> Result<Document, String> {
        let next =
            service_pins::last_of(service, self.entries.iter()).map_or(1, |last| last.serial + 1);
        let read = Document::parse(document, next, service)?;
        for image in read.images() {
            let digest = &image.reference_sha256;
            if self.find(&transparency::entry_of(digest)).is_none() {
                let version = &image.version;
                return Err(format!(
                    "the reference {digest} of image {version} is not in the log"
                ));
            }
        }
        let named = Latest::of(service, next, document);
        let entry = named.entry();
        if service_pins::last_of(service, self.entries.iter().chain([&entry])) != Some(named) {
            return Err(format!(
                "the clients of {service:?} would pass over the entry of document {next}"
            ));
        }
        Ok(read)
    }

    /// [`Self::check_service_pins`] and every check a client makes of the document, its
    /// signature and the references of its images included, but for the log's cosignatures.
    /// Nothing is logged: x0ne asks this of the files before it serves them.
    pub fn check_signed_service_pins(
        &self,
        service: &str,
        (document, signature): (&[u8], &[u8]),
        references: SignedReferences<'_>,
        key: &crate::archive_key::Anchor,
        now: u64,
    ) -> Result<Document, String> {
        let serial = self.check_service_pins(service, document)?.serial();
        let named = Latest::of(service, serial, document);
        let read = service_pins::read(document, signature, &named, key, now)?;
        check_references(&read, references, key, now)?;
        Ok(read)
    }

    /// Logs a document of service pins under the entry that names it, once it passes
    /// [`Self::check_signed_service_pins`]. An entry cannot be taken back, and clients pass over
    /// one that does not count: a withdrawal written that way would leave the image accepted,
    /// without a word to x0ne.
    pub fn append_service_pins(
        &mut self,
        secret: &Secret,
        service: &str,
        signed: (&[u8], &[u8]),
        references: SignedReferences<'_>,
        key: &crate::archive_key::Anchor,
        now: u64,
    ) -> Result<(u64, String), String> {
        let read = self.check_signed_service_pins(service, signed, references, key, now)?;
        let named = Latest::of(service, read.serial(), signed.0);
        let (at, note) = self.append(secret, &[named.entry()])?;
        Ok((at[0], note))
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
/// The state is kept as the relay keeps its own (`witness_state`). It is
/// read, checked against and replaced under an exclusive lock on
/// `<state>.lock`, waited for `transparency::STATE_WAIT` at most: of two
/// requests from the same size, the second waits, reads the state the first
/// wrote, and is refused with 409. Both are opened relative to the
/// directory checked, and a state that is a symbolic link is refused before
/// its lock is made, so one state has one lock. The new state is on disk,
/// file and directories synced, before the cosignature is returned.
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
    let (dir, name) = witness_state(state)?;
    let text = |e: transparency::Refused| e.to_string();
    // A link or another file at the state is refused before its lock is made.
    dir.read(&name, false).map_err(text)?;
    let _held = dir.lock(&format!("{name}.lock")).map_err(text)?;
    let state = dir.file(&name);
    let last = dir
        .read(&name, true)
        .map_err(text)?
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
    dir.write_atomic(&name, n.text.as_bytes()).map_err(text)?;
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
/// `proof` is read instead of `<reference>.tlog-proof` when given, as the
/// relay's `--tlog-proof` reads it: a regular file, never through a link.
pub fn verify(
    pin: &PinFile,
    reference: &Path,
    tiles_dir: Option<&Path>,
    state_dir: &Path,
    now: u64,
    proof: Option<&Path>,
) -> Result<transparency::Logged, String> {
    let policy = pin.policy()?;
    let bytes = crate::fsread::read_capped(reference, crate::reference::MAX_BYTES)
        .map_err(|e| format!("{}: {e}", reference.display()))?;
    let proof_path = proof.map_or_else(|| transparency::proof_path(reference), Path::to_path_buf);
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

/// What gives a reference and its signature by the reference's SHA-256 (hex).
pub type SignedReferences<'a> = &'a dyn Fn(&str) -> Result<(Vec<u8>, Vec<u8>), String>;

/// The reference of each image of `document` held to what its clients hold it to but for the
/// log, to the version and to the machine types the document gives. A client leaves out an image
/// whose reference it refuses, and says so to its user alone.
fn check_references(
    document: &Document,
    references: SignedReferences<'_>,
    key: &crate::archive_key::Anchor,
    now: u64,
) -> Result<(), String> {
    for image in document.images() {
        let (digest, version) = (&image.reference_sha256, &image.version);
        let refused = |e: String| format!("the reference {digest} of image {version}: {e}");
        let (bytes, signature) = references(digest).map_err(refused)?;
        if tlog::hex(&Sha256::digest(&bytes)) != *digest {
            return Err(refused("other bytes are in its place".into()));
        }
        let on = &image.machine_types;
        let reference =
            crate::reference::check_signed(&bytes, &signature, on, key, now).map_err(refused)?;
        if reference.image.version != *version {
            let of = &reference.image.version;
            return Err(refused(format!("it is the one of image {of}")));
        }
    }
    Ok(())
}

/// What a client takes on its first visit to the log served from `log_dir`: every entry read,
/// `document` the last one named, its signature, what it says, and the references of its images.
/// Asked of what is served, after a document is logged.
pub fn verify_service_pins(
    pin: &PinFile,
    log_dir: &Path,
    service: &str,
    (document, signature): (&[u8], &[u8]),
    references: SignedReferences<'_>,
    key: &crate::archive_key::Anchor,
    now: u64,
) -> Result<(Document, service_pins::Reading), String> {
    let served = |path: &str, cap: usize| {
        let path = log_dir.join(path);
        crate::fsread::read_capped(&path, cap as u64)
            .map_err(|e| format!("{}: {e}", path.display()))
    };
    let (policy, state) = (pin.policy()?, service_pins::State::first(service));
    let note = String::from_utf8(served("checkpoint", tlog::MAX_NOTE_BYTES)?)
        .map_err(|_| "the checkpoint is not UTF-8")?;
    let asked = service_pins::to_ask(&state, &note, &policy, now).map_err(|e| e.to_string())?;
    let bundles = asked
        .iter()
        .map(|path| served(path, log_range::MAX_BUNDLE_BYTES))
        .collect::<Result<Vec<_>, _>>()?;
    let read =
        service_pins::advance(&state, &note, &bundles, &policy, now).map_err(|e| e.to_string())?;
    let latest = read.state.latest().ok_or("the log names no document")?;
    let document = service_pins::read(document, signature, latest, key, now)?;
    check_references(&document, references, key, now)?;
    Ok((document, read))
}

/// The directory of the consistency bodies, under the directory they are
/// written to: `consistency/<k>`.
pub const CONSISTENCY_DIR: &str = "consistency";

/// A signed checkpoint of the pinned log: the log's signature verified (a
/// pinned witness's cosignature that does not verify refuses it too), its
/// origin the pinned one, no cosignature under the log's name. Returns the
/// checkpoint and the cosignatures of pinned witnesses, with their times.
fn open_pinned(
    policy: &transparency::Policy,
    note: &str,
) -> Result<(Checkpoint, Vec<(String, u64)>), String> {
    let n = tlog::parse_note(note)?;
    let keys: Vec<NoteKey> = std::iter::once(policy.log.clone())
        .chain(policy.witnesses.iter().cloned())
        .collect();
    let verified = tlog::open_note(&n, &keys)
        .map_err(|e| format!("not signed by the pinned log {}: {e}", policy.log.name))?;
    if !verified.iter().any(|v| v.key == policy.log) {
        return Err(format!("not signed by the pinned log {}", policy.log.name));
    }
    let cp = tlog::parse_checkpoint(&n.text)?;
    if cp.origin != policy.origin {
        return Err(format!(
            "a checkpoint of {:?}, the pinned log is {:?}",
            cp.origin, policy.origin
        ));
    }
    no_cosignature_under_the_logs_name(&n, &policy.origin)?;
    let cosigned = verified
        .into_iter()
        .filter_map(|v| v.time.map(|t| (v.key.name, t)))
        .collect();
    Ok((cp, cosigned))
}

/// What a client that kept a smaller checkpoint of the log needs to move to
/// the current one: for each size `k`, `1 <= k < size`, the tlog-witness
/// `add-checkpoint` body from `k`, which x0ne-sdk takes as
/// `tlog_consistency` (`transparency::remember`). Built from the log's
/// checkpoint and tiles alone, as the log serves them, one body at a time:
/// nothing grows with the log but the time it takes.
pub struct Consistency<'a> {
    pub origin: String,
    pub size: u64,
    pub root: Hash,
    /// The pinned witnesses whose cosignature the checkpoint carries, with its time.
    pub cosigned_by: Vec<(String, u64)>,
    /// The checkpoint as the log serves it, its cosignatures included.
    note: String,
    /// Where the checkpoint and the tiles were read, every one of them held
    /// to its root.
    log: &'a dyn tlog::TileSource,
}

impl<'a> Consistency<'a> {
    /// The log's current checkpoint, read from `log`: signed by the pinned
    /// log and cosigned by a quorum of its pinned witnesses (their age is
    /// not judged here: a client judges the reference's checkpoint, and the
    /// body only extends it). Its tiles must lead to its root, and every
    /// full tile hash to its entry in the level above
    /// (`tlog::TileHashes::check_tiles`): a tile missing, short or changed,
    /// or the tiles of another history, are refused before any body is
    /// built; so is a size past 2^62 whose proofs a tlog-witness body
    /// cannot all carry (63 hashes at most), from the sizes alone.
    pub fn of(
        policy: &transparency::Policy,
        log: &'a dyn tlog::TileSource,
    ) -> Result<Self, String> {
        use tlog::Subtrees as _;
        let note = log.checkpoint()?;
        let (cp, cosigned_by) =
            open_pinned(policy, &note).map_err(|e| format!("checkpoint: {e}"))?;
        if cosigned_by.len() < policy.quorum {
            return Err(format!(
                "checkpoint of size {}: cosigned by {} of the pinned witnesses, the quorum is {}; \
                 witness-request, cosign and add-cosignatures first",
                cp.size,
                cosigned_by.len(),
                policy.quorum
            ));
        }
        let mut t = tlog::TileHashes::new(log, cp.size);
        let root = if cp.size == 0 {
            tlog::empty_root()
        } else {
            t.mth(0, cp.size)
                .map_err(|e| format!("the tiles of size {}: {e}", cp.size))?
        };
        if root != cp.root {
            return Err(format!(
                "the tiles lead to the root {} at size {}, the checkpoint says {}: damaged tiles, \
                 or the tiles of another history",
                tlog::hex(&root),
                cp.size,
                tlog::hex(&cp.root)
            ));
        }
        t.check_tiles()
            .map_err(|e| format!("the tiles of size {}: {e}", cp.size))?;
        // C2SP tlog-witness: a body carries 63 proof lines at most, and
        // past 2^62 entries some proofs need 64 (RFC 6962 PROOF); known
        // from the sizes alone, before a body is written.
        for k in 1..cp.size {
            let len = tlog::consistency_proof_len(k, cp.size)?;
            if len > tlog::MAX_PROOF_HASHES {
                return Err(format!(
                    "the proof from size {k} to {} has {len} hashes; an add-checkpoint body \
                     carries {} at most (c2sp.org/tlog-witness)",
                    cp.size,
                    tlog::MAX_PROOF_HASHES
                ));
            }
        }
        Ok(Consistency {
            origin: cp.origin,
            size: cp.size,
            root: cp.root,
            cosigned_by,
            note,
            log,
        })
    }

    /// The body from size `k`, `0 < k < size`: its proof built from the
    /// tiles `t` reads and verified (RFC 9162 §2.1.4.2) from the root of
    /// size `k` they give to the signed root, then read back by the parser
    /// x0ne-sdk reads it with.
    fn body(&self, t: &mut tlog::TileHashes<'_>, k: u64) -> Result<String, String> {
        use tlog::Subtrees as _;
        let proof = tlog::consistency_proof(t, k, self.size)?;
        let root_k = t
            .mth(0, k)
            .map_err(|e| format!("the tiles of size {k}: {e}"))?;
        tlog::verify_consistency(k, self.size, &proof, &root_k, &self.root)
            .map_err(|e| format!("the proof from size {k} to {}: {e}", self.size))?;
        let body = tlog::format_add_checkpoint(k, &proof, &self.note);
        let back = tlog::parse_add_checkpoint(&body)?;
        if back.old != k || back.hashes != proof || back.checkpoint != self.note {
            return Err(format!(
                "the body from size {k} does not read back as it was written"
            ));
        }
        Ok(body)
    }

    /// A checkpoint a client may hold, refused unless this one extends it:
    /// signed by the pinned log, no larger than this one, the same root at
    /// the same size, and at a smaller size the proof from it, built from
    /// the tiles, verifies against its root. Two signed roots for one size,
    /// or a proof that does not verify, are a fork.
    pub fn extends(&self, policy: &transparency::Policy, note: &str) -> Result<(), String> {
        let (seen, _) = open_pinned(policy, note)?;
        let here = format!("size {} root {}", self.size, tlog::hex(&self.root));
        let there = format!("size {} root {}", seen.size, tlog::hex(&seen.root));
        if seen.size > self.size {
            return Err(format!(
                "the log went back: a checkpoint of {there} was seen, the log's is {here}"
            ));
        }
        if seen.size == self.size {
            if seen.root != self.root {
                return Err(format!(
                    "the log forked: two signed checkpoints, {there} and {here}"
                ));
            }
            return Ok(());
        }
        let proof = if seen.size == 0 {
            Vec::new()
        } else {
            let mut t = tlog::TileHashes::new(self.log, self.size);
            tlog::consistency_proof(&mut t, seen.size, self.size)
                .map_err(|e| format!("the proof from size {}: {e}", seen.size))?
        };
        tlog::verify_consistency(seen.size, self.size, &proof, &seen.root, &self.root)
            .map_err(|e| format!("the log forked: {there} is not a prefix of {here}: {e}"))
    }

    /// The log's checkpoint read again: still the one the bodies are to.
    fn unchanged(&self) -> Result<(), String> {
        if self.log.checkpoint()? != self.note {
            return Err(
                "the log's checkpoint changed since it was read; no body written, run again".into(),
            );
        }
        Ok(())
    }

    /// The names in the directory of the bodies, open as `dir` (`shown` its
    /// path), read one at a time through its descriptor alone, none kept.
    /// Each body already there is held to `extends`, as it is read, by the
    /// checkpoint it carries: the head the clients were served; only the
    /// SHA-256 of the last head held is kept, for the bodies of one run
    /// share it. A name of digits that is not a regular file, or not a
    /// body of the pinned log, is refused, as is the temporary of a body to
    /// be written that a write could not remove (a directory, a device, a
    /// FIFO); other names are left alone.
    fn check_served(
        &self,
        policy: &transparency::Policy,
        dir: &std::fs::File,
        shown: &Path,
    ) -> Result<(), String> {
        let listed = |e: std::io::Error| format!("{}: {e}", shown.display());
        let mut last: Option<[u8; 32]> = None;
        for entry in entries_of(dir).map_err(listed)? {
            let name = entry.map_err(listed)?.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            let path = shown.join(name);
            if let Some(k) = name.strip_suffix(".tmp") {
                if tlog::decimal(k).is_ok_and(|k| (1..self.size).contains(&k)) {
                    let kind = kind_at(dir, name, &path)?;
                    if kind.is_some_and(|t| t != libc::S_IFREG && t != libc::S_IFLNK) {
                        return Err(format!(
                            "{} is not a file a write can remove; no body written: remove it",
                            path.display()
                        ));
                    }
                }
                continue;
            }
            if tlog::decimal(name).is_err() {
                continue;
            }
            let bytes = read_at(dir, name, tlog::MAX_ADD_CHECKPOINT_BYTES as u64, &path)?;
            let body = tlog::parse_add_checkpoint(&String::from_utf8_lossy(&bytes))
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let head: [u8; 32] = Sha256::digest(body.checkpoint.as_bytes()).into();
            if last != Some(head) {
                self.extends(policy, &body.checkpoint).map_err(|e| {
                    format!(
                        "{}, the head of the bodies already served: {e}",
                        path.display()
                    )
                })?;
                last = Some(head);
            }
        }
        Ok(())
    }

    /// Writes `<out>/consistency/<k>` for each `k` from 1 to `size - 1`;
    /// returns how many. Every check comes before anything is made or
    /// written, and a refusal there writes nothing: no `.` or `..` and no
    /// symbolic link in the path of `<out>`, none as `consistency/`, every
    /// proof of 63 hashes at most (`Consistency::of`), this checkpoint extends the
    /// head of every body already there, no name there that a body or its
    /// temporary could not replace, the log's checkpoint still the one
    /// read. The same checks are made again under `<out>/.lock`, held for
    /// the writes; the lock and the directories are made first if missing,
    /// and stay if something changed in between. Then each body is built,
    /// its proof verified against the signed root, written to a new
    /// temporary of mode 0644, synced and renamed over the old one, and let
    /// go before the next, through the descriptor of the directory checked,
    /// never its path looked up again: a failure there leaves complete
    /// bodies only, each verified against the signed root. Nothing is
    /// written for a size of 1: no client holds a smaller checkpoint.
    pub fn write(&self, policy: &transparency::Policy, out: &Path) -> Result<u64, String> {
        const WHY: &str = "the bodies are written through no link";
        if dotted(out) {
            return Err(format!(
                "{}: a . or .. in the path of the output directory; name it without them",
                out.display()
            ));
        }
        let shown = out.join(CONSISTENCY_DIR);
        let name = std::ffi::OsStr::new(CONSISTENCY_DIR);
        // A directory missing on the way: no body was served yet.
        if let Ok(o) = walk_no_link(out, false, WHY)? {
            if let Some(dir) = step_no_link(&o, name, false, &shown, WHY)? {
                self.check_served(policy, &dir, &shown)?;
            }
        }
        self.unchanged()?;
        if self.size < 2 {
            return Ok(0);
        }
        let missing = |p: PathBuf| format!("{}: missing", p.display());
        let o = walk_no_link(out, true, WHY)?.map_err(missing)?;
        let _held = lock_in(&o, out)?;
        let dir =
            step_no_link(&o, name, true, &shown, WHY)?.ok_or_else(|| missing(shown.clone()))?;
        self.check_served(policy, &dir, &shown)?;
        self.unchanged()?;
        let mut t = tlog::TileHashes::new(self.log, self.size);
        for k in 1..self.size {
            let body = self.body(&mut t, k)?;
            let k = k.to_string();
            write_at(&dir, &k, body.as_bytes(), &shown.join(&k))?;
        }
        sync_dir(&dir).map_err(|e| format!("{}: {e}", shown.display()))?;
        Ok(self.size - 1)
    }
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

    /// An entry longer than its readers take is not written: one alone would leave a log that
    /// none of them reads again. The longest they take is written, and read back.
    #[test]
    fn an_entry_its_readers_would_refuse_is_not_written() {
        let t = tempfile::tempdir().unwrap();
        let key = Secret::generate("log.invalid/tlog", KeyKind::Ed25519).unwrap();
        let mut log = Log::open(t.path()).unwrap();
        let of = |len| vec![b'e'; len];
        let err = log.append(&key, &[of(1), of(MAX_ENTRY_BYTES + 1)]);
        assert_eq!(err.unwrap_err(), "an entry of 1025 bytes");
        assert_eq!(Log::open(t.path()).unwrap().entries.len(), 0);
        log.append(&key, &[of(MAX_ENTRY_BYTES)]).unwrap();
        assert_eq!(Log::open(t.path()).unwrap().entries, [of(MAX_ENTRY_BYTES)]);
    }

    /// A log of one entry in `dir`, its key and a witness key: the
    /// add-checkpoint request from size 0, then, a second entry appended,
    /// the request from size 1.
    fn witnessed(dir: &Path) -> (Secret, Secret, String, String) {
        let log_key =
            Secret::generate("rehearsal.x0ne.invalid/engine/tlog", KeyKind::Ed25519).unwrap();
        let witness =
            Secret::generate("rehearsal.x0ne.invalid/witness", KeyKind::CosignatureV1).unwrap();
        let mut log = Log::open(&dir.join("log")).unwrap();
        log.append(&log_key, &[b"r1".to_vec()]).unwrap();
        let first = log.witness_request(0).unwrap();
        log.append(&log_key, &[b"r2".to_vec()]).unwrap();
        let second = log.witness_request(1).unwrap();
        (log_key, witness, first, second)
    }

    /// SECURITY: a witness keeps its state as the relay keeps its own. A
    /// witness that loses the size it cosigned cosigns, from size 0, a
    /// checkpoint its log signed for another history. Refused, "tlog state
    /// refused", nothing cosigned and the state left as found: a state
    /// others, or a group with another member, can write, a lock open to its
    /// group or to others, its directory writable by a group with another
    /// member, a directory above it others can write in (not sticky;
    /// nothing is made in it), and, as root only, where they can be made, a
    /// state of another user's and a link of another user's on the way to
    /// it. The state is said to be kept, never removed: removed, the witness
    /// would begin again from size 0. Its directory in 0775 and the state in
    /// 0664, their group this user's alone, but an access ACL naming another
    /// user, whose mask the group bits are: refused. Without it (a umask of
    /// 002 under Debian's defaults), no one else's: the witness cosigns.
    #[test]
    fn a_witness_state_not_this_users_alone_is_refused() {
        use crate::transparency::tests::{
            given_away, listed, set_mode, with_accounts, with_acl, Team,
        };
        let t = tempfile::tempdir().unwrap();
        let (log_key, witness, first, second) = witnessed(t.path());
        let w = t.path().join("w");
        let state = w.join("state");
        cosign(&witness, &log_key.key, &state, &first, 1).unwrap();
        let kept = std::fs::read(&state).unwrap();
        let refused = |at: &Path, what: &str| {
            let got = with_accounts(Team(vec!["mallory"]), || {
                cosign(&witness, &log_key.key, at, &second, 2)
            });
            assert!(
                got.as_ref()
                    .is_err_and(|e| e.contains("tlog state refused") && e.contains(what)),
                "{what}: {got:?}"
            );
            assert_eq!(std::fs::read(&state).unwrap(), kept, "{what}");
        };
        for m in [0o664, 0o646] {
            set_mode(&state, m);
            refused(&state, &format!("{}: mode {m:o}", state.display()));
            let said = with_accounts(Team(vec!["mallory"]), || {
                cosign(&witness, &log_key.key, &state, &second, 2)
            })
            .unwrap_err();
            assert!(
                said.contains("never delete it") && !said.contains("remove"),
                "{said}"
            );
        }
        set_mode(&state, 0o600);
        let lock = sibling(&state, ".lock");
        set_mode(&lock, 0o640);
        refused(&state, &format!("{}: mode 640", lock.display()));
        set_mode(&lock, 0o600);
        set_mode(&w, 0o770);
        refused(
            &state,
            &format!("{}: writable by its group (mode 770)", w.display()),
        );
        refused(&state, "has another member: mallory");
        set_mode(&w, 0o700);
        let open = t.path().join("open");
        std::fs::create_dir(&open).unwrap();
        set_mode(&open, 0o777);
        refused(
            &open.join("w").join("state"),
            &format!("{}: writable by others (mode 777)", open.display()),
        );
        assert!(listed(&open).is_empty(), "{:?}", listed(&open));
        let theirs = w.join("theirs");
        std::fs::copy(&state, &theirs).unwrap();
        if given_away(&theirs) {
            refused(
                &theirs,
                &format!("{}: owned by uid 65534", theirs.display()),
            );
        }
        let sticky = t.path().join("sticky");
        std::fs::create_dir(&sticky).unwrap();
        set_mode(&sticky, 0o1777);
        let link = sticky.join("theirs");
        std::os::unix::fs::symlink(t.path(), &link).unwrap();
        if given_away(&link) {
            refused(
                &link.join("w").join("state"),
                &format!("{}: a symbolic link of uid 65534", link.display()),
            );
        }
        set_mode(&w, 0o775);
        set_mode(&state, 0o664);
        let named = with_accounts(Team(vec![]), || {
            with_acl(
                |_| Ok(Some(crate::private_group::acl_naming(65534))),
                || cosign(&witness, &log_key.key, &state, &second, 2),
            )
        });
        assert!(
            named
                .as_ref()
                .is_err_and(|e| e.contains("tlog state refused")
                    && e.contains(&format!(
                        "{}: writable by its group (mode 775), and its access ACL",
                        w.display()
                    ))
                    && e.contains("user 65534 rwx")),
            "{named:?}"
        );
        assert_eq!(std::fs::read(&state).unwrap(), kept);
        with_accounts(Team(vec![]), || {
            cosign(&witness, &log_key.key, &state, &second, 2)
        })
        .unwrap();
        assert_ne!(std::fs::read(&state).unwrap(), kept);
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

    /// The TEST log of `n` entries in memory, as its directory serves it:
    /// the checkpoint, cosigned, and the tiles; a `TileSource` that runs a
    /// hook once, at its `at`-th read of the checkpoint.
    struct Served<'a> {
        note: String,
        tiles: std::collections::HashMap<String, Vec<u8>>,
        at: u32,
        reads: std::cell::Cell<u32>,
        hook: std::cell::RefCell<Option<Box<dyn FnOnce() + 'a>>>,
    }

    impl<'a> Served<'a> {
        fn new(n: u64) -> Self {
            let mut log = transparency::test_log::MemoryLog::new();
            let mut level = Vec::new();
            for i in 0..n {
                let e = format!("{{\"entry\":{i}}}\n");
                log.append(e.as_bytes());
                level.push(tlog::leaf_hash(&transparency::entry(e.as_bytes())));
            }
            let mut tiles = std::collections::HashMap::new();
            let mut l = 0u32;
            while !level.is_empty() {
                for (i, c) in level.chunks(256).enumerate() {
                    tiles.insert(tlog::tile_path(l, i as u64, c.len() as u64), c.concat());
                }
                level = level
                    .as_chunks::<256>()
                    .0
                    .iter()
                    .map(|c| tlog::mth_of(c.as_slice()))
                    .collect();
                l += 1;
            }
            Served {
                note: log.checkpoint_note(1_800_000_000),
                tiles,
                at: 0,
                reads: std::cell::Cell::new(0),
                hook: std::cell::RefCell::new(None),
            }
        }

        fn hooked(mut self, at: u32, hook: impl FnOnce() + 'a) -> Self {
            self.at = at;
            self.hook = std::cell::RefCell::new(Some(Box::new(hook)));
            self
        }
    }

    impl tlog::TileSource for Served<'_> {
        fn checkpoint(&self) -> Result<String, String> {
            self.reads.set(self.reads.get() + 1);
            if self.reads.get() == self.at {
                if let Some(hook) = self.hook.borrow_mut().take() {
                    hook();
                }
            }
            Ok(self.note.clone())
        }
        fn read(&self, path: &str) -> Result<Vec<u8>, String> {
            self.tiles
                .get(path)
                .cloned()
                .ok_or_else(|| format!("{path}: absent"))
        }
    }

    /// SECURITY: the bodies go to the directory that was checked, whatever
    /// its path names by the time they are written. `consistency/` is moved
    /// away and a symbolic link to another directory put in its place, at
    /// the second read of the log's checkpoint (the check made before the
    /// lock is taken) or at the third (under the lock, the directory open):
    /// the first is turned down, the second writes into the directory
    /// moved; the other directory is left as it was either way.
    #[test]
    fn a_directory_swapped_for_a_link_after_its_check_takes_no_body() {
        use std::os::unix::fs::symlink;
        let policy = transparency::test_log::policy();
        for at in [2u32, 3] {
            let t = tempfile::tempdir().unwrap();
            let out = t.path().join("out");
            let dir = out.join(CONSISTENCY_DIR);
            let moved = out.join("moved");
            let elsewhere = t.path().join("elsewhere");
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::create_dir(&elsewhere).unwrap();
            std::fs::write(elsewhere.join("1"), "left as it was\n").unwrap();
            let log = Served::new(3).hooked(at, || {
                std::fs::rename(&dir, &moved).unwrap();
                symlink(&elsewhere, &dir).unwrap();
            });
            let c = Consistency::of(&policy, &log).unwrap();
            let r = c.write(&policy, &out);
            assert!(log.reads.get() >= at, "the hook did not run at {at}");
            let names: Vec<_> = std::fs::read_dir(&elsewhere)
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .collect();
            assert_eq!(names, ["1"], "a write went through the link at {at}");
            assert_eq!(
                std::fs::read_to_string(elsewhere.join("1")).unwrap(),
                "left as it was\n"
            );
            if at == 2 {
                let e = r.unwrap_err();
                assert!(e.contains("symbolic link"), "{e}");
            } else {
                r.unwrap();
                assert!(moved.join("1").is_file() && moved.join("2").is_file());
            }
        }
    }

    /// SECURITY: a hash changed in a full tile under the tiles the root is
    /// computed from (`tile/0/001` of 600 entries: the root reads
    /// `tile/1/000.p/2` for it) is found before anything is written.
    #[test]
    fn a_tile_below_the_roots_tiles_is_checked_before_anything_is_written() {
        let policy = transparency::test_log::policy();
        let mut log = Served::new(600);
        log.tiles.get_mut("tile/0/001").unwrap()[44 * 32] ^= 1;
        let t = tempfile::tempdir().unwrap();
        let out = t.path().join("out");
        let e = Consistency::of(&policy, &log)
            .and_then(|c| c.write(&policy, &out).map(|_| ()))
            .unwrap_err();
        assert!(e.contains("tile/0/001"), "{e}");
        assert!(!out.exists(), "a refusal made {}", out.display());
    }
}
