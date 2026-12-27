//! `x0ne chat` and `x0ne proxy`: x0ne replaces itself with x0ne-proxy, the sibling, checked
//! like the others, and gives it what it needs and the user did not give: the gateway, the
//! key file, the pins installed next to x0ne and the directory of the log memory. x0ne reads
//! no pins file, verifies no reference and opens no connection: x0ne-proxy does.
//!
//! The API key is never an argument nor a variable: x0ne-proxy reads it from a file of mode
//! 600. When that file is missing x0ne asks for it on the terminal, which does not show it,
//! and saves it in that file, the one x0ne-run reads by default.

use super::{chmod_advice, dir_advice, ours, quoted, runnable, sys, Refusal, PROXY};
use std::ffi::{OsStr, OsString};
use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, IsTerminal, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// The gateway of x0ne's inference service, when `--gateway` is not given: x0ne-run's default.
const GATEWAY: &str = "https://inference.x0ne.co";
/// What the name of an image's pins directory starts with; three numbers follow.
const IMAGE: &str = "x0ne-cvm-";
/// What an API key starts with (x0ne-proxy, `wire::KEY_PREFIX`).
const KEY_PREFIX: &str = "x0ne-sk-";
/// The longest line taken for a key: x0ne-proxy reads 4096 bytes of a key file at most.
const KEY_MAX: usize = 1024;

/// What `x0ne chat --help` and `x0ne proxy --help` print before x0ne-proxy's own help.
const HELP: &str = "\
x0ne chat and x0ne proxy run x0ne-proxy, the program next to x0ne: proxy as it
is, chat with --chat first. x0ne adds each of these that you did not give,
but no --pins when you give --follow:

  --gateway https://inference.x0ne.co
  --key-file <config>/x0ne/key
        your API key; <config> is $XDG_CONFIG_HOME, or ~/.config
  --pins <the pins of the newest image installed next to x0ne>
        proxy/pins/x0ne-cvm-<n>.<n>.<n>/pins.toml, refused unless you and root
        alone can write its files and each directory from x0ne's own down
  --log-memory-dir <state>/x0ne/log-memory
        made with mode 700; <state> is $XDG_STATE_HOME, or ~/.local/state

With no key file there yet, x0ne asks for the key on the terminal,
without showing it, and saves it in that file with mode 600. A key is never
an argument. To change the key, remove the file. Without a terminal, write
the key into the file yourself.

The pins come with the release x0ne was installed from. A node of another
image is refused: if x0ne announced a new one, install the release that names
it, or give your own pins with --pins.

Every other argument goes to x0ne-proxy as it is. Its own help follows.

";

/// `x0ne chat` (`chat`) or `x0ne proxy`, with the arguments after the command. Returns only
/// when x0ne-proxy did not start. x0ne-proxy is checked first: nothing is asked, read or
/// made for a program that is missing or refused.
pub fn command(chat: bool, rest: &[OsString]) -> ExitCode {
    let (path, file) = match runnable(PROXY) {
        Ok(checked) => checked,
        Err(r) => return said(&r),
    };
    let mut held = None;
    // Wherever it is: who asks for help is not asked for a key.
    let help = |a: &OsString| a == "-h" || a == "--help";
    let args = match rest.first().and_then(|a| a.to_str()) {
        // x0ne-proxy answers these itself when they come first, and needs nothing for them.
        _ if rest.iter().any(help) => {
            let mut out = io::stdout().lock();
            let _ = out.write_all(HELP.as_bytes());
            let _ = out.flush();
            if rest.first().is_some_and(help) {
                rest.to_vec()
            } else {
                vec![OsString::from("--help")]
            }
        }
        Some("-V" | "--version") => rest.to_vec(),
        _ => match prepared(chat, rest, &path) {
            Ok((args, pins)) => {
                held = pins;
                args
            }
            Err(r) => return said(&r),
        },
    };
    let e = sys::exec(&file, &path, &args);
    if let Some(fd) = held {
        sys::not_inherited(fd);
    }
    eprintln!("x0ne: could not run {}: {e}.", quoted(&path));
    ExitCode::from(126)
}

fn said(r: &Refusal) -> ExitCode {
    eprintln!("x0ne: {}", r.sentence);
    ExitCode::from(r.code)
}

/// A refusal of exit code `code` whose sentence is `sentence`.
fn refusal(code: u8, sentence: String) -> Refusal {
    Refusal {
        code,
        short: sentence.clone(),
        sentence,
    }
}

/// The arguments of x0ne-proxy, `program`: `--chat` for `chat`, each of the four options the
/// user did not give, then the user's own, as they are. `--follow` counts as `--pins`. An option counts as given when one
/// argument is its name: x0ne-proxy takes no other spelling, and refuses a name given twice.
/// With them, the descriptor the pins are read through, if x0ne chose them.
///
/// What is installed is looked at first, then the key, then the log memory: nothing is asked
/// or made under the user's directories for pins that are missing or refused.
fn prepared(
    chat: bool,
    rest: &[OsString],
    program: &Path,
) -> Result<(Vec<OsString>, Option<i32>), Refusal> {
    let given = |flag: &str| rest.iter().any(|a| a == flag);
    // `--follow` takes the place of `--pins`: x0ne-proxy refuses the two together.
    let chosen = given("--pins") || given("--follow");
    let pins = match (chosen, program.parent()) {
        (true, _) => None,
        (false, Some(dir)) => Some(pins(dir)?),
        (false, None) => return Err(refusal(126, "x0ne-proxy has no directory".to_string())),
    };
    let key = if given("--key-file") {
        None
    } else {
        Some(key_file()?)
    };
    let memory = if given("--log-memory-dir") {
        None
    } else {
        Some(log_memory()?)
    };
    let mut args: Vec<OsString> = Vec::new();
    if chat {
        args.push(OsString::from("--chat"));
    }
    if !given("--gateway") {
        args.extend([OsString::from("--gateway"), OsString::from(GATEWAY)]);
    }
    if let Some(key) = key {
        args.extend([OsString::from("--key-file"), key.into_os_string()]);
    }
    let mut held = None;
    if let Some(pins) = pins {
        eprintln!(
            "x0ne: pins of image x0ne-cvm {}, installed with this x0ne. A node of another \
             image is refused (\"x0ne-proxy could not verify that the node runs the image your \
             pins name\"): if x0ne announced a new one, install the release that names it, or give \
             your own pins with --pins.",
            pins.version
        );
        args.extend([OsString::from("--pins"), pins.arg]);
        held = Some(pins.fd);
    }
    if let Some(memory) = memory {
        args.extend([OsString::from("--log-memory-dir"), memory.into_os_string()]);
    }
    args.extend(rest.iter().cloned());
    Ok((args, held))
}

// ── The pins installed next to x0ne ──────────────────────────────────────────────────────

/// The pins x0ne chose: the value of `--pins`, the image's three numbers, and the
/// descriptor of the image's directory that x0ne-proxy inherits.
struct Pins {
    arg: OsString,
    version: String,
    fd: i32,
}

/// Why pins are refused: what another account could change, or what is no file or directory.
fn refused(path: &Path, why: &str) -> Refusal {
    refusal(126, format!("refused the pins {}: {why}.", quoted(path)))
}

/// The path that leads into the directory `dir` is open on, whatever its name now leads to.
fn through(dir: &File) -> PathBuf {
    Path::new("/proc/self/fd").join(dir.as_raw_fd().to_string())
}

/// What a file of type `kind` is, in words.
fn what(kind: fs::FileType) -> &'static str {
    if kind.is_symlink() {
        "a symbolic link"
    } else if kind.is_dir() {
        "a directory"
    } else if kind.is_file() {
        "a regular file"
    } else {
        "a special file"
    }
}

/// `meta`, of the directory `path`, if no other account can change what it holds: the
/// user's or root's, without write permission for group or others. The rule of a sibling's
/// directory (`checked`).
fn closed(path: &Path, meta: &fs::Metadata) -> Result<(), Refusal> {
    if meta.mode() & 0o022 != 0 {
        let advice = dir_advice(path, meta.mode(), meta.uid(), sys::euid());
        return Err(refused(
            path,
            &format!("group or others can write to it; {advice}"),
        ));
    }
    if !ours(meta.uid()) {
        return Err(refused(
            path,
            &format!(
                "it belongs to UID {}, neither you nor root; install x0ne yourself",
                meta.uid()
            ),
        ));
    }
    Ok(())
}

/// x0ne's own directory `dir`, open (O_PATH), if no other account can change what it holds.
fn own(dir: &Path) -> Result<File, Refusal> {
    let unreadable = |e: io::Error| refused(dir, &format!("cannot read it ({e}); run x0ne again"));
    let opened = OpenOptions::new()
        .read(true)
        .custom_flags(sys::O_PATH | sys::O_DIRECTORY)
        .open(dir)
        .map_err(unreadable)?;
    closed(dir, &opened.metadata().map_err(unreadable)?)?;
    Ok(opened)
}

/// The directory `name` of the directory `parent` is open on (`at` names it), open in turn,
/// if it is a directory, never a link, that no other account can change (`closed`); None if
/// no such name is there. Looked up through `parent`'s descriptor, and its type, owner and
/// mode read on the directory opened.
fn below(parent: &File, at: &Path, name: &OsStr) -> Result<Option<(PathBuf, File)>, Refusal> {
    let path = at.join(name);
    let inside = through(parent).join(name);
    let unreadable =
        |e: io::Error| refused(&path, &format!("cannot read it ({e}); run x0ne again"));
    let named = match fs::symlink_metadata(&inside) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(unreadable(e)),
    };
    if !named.is_dir() {
        let is = what(named.file_type());
        return Err(refused(&path, &format!("it is {is}, not a directory")));
    }
    let opened = OpenOptions::new()
        .read(true)
        .custom_flags(sys::O_PATH | sys::O_DIRECTORY | sys::O_NOFOLLOW)
        .open(&inside)
        .map_err(unreadable)?;
    let meta = opened.metadata().map_err(unreadable)?;
    if (meta.dev(), meta.ino()) != (named.dev(), named.ino()) {
        return Err(refused(
            &path,
            "it changed while x0ne checked it; run x0ne again",
        ));
    }
    closed(&path, &meta)?;
    Ok(Some((path, opened)))
}

/// The names in the directory `dir` is open on (`at` names it), sorted.
fn names(dir: &File, at: &Path) -> Result<Vec<OsString>, Refusal> {
    let unreadable = |e: io::Error| refused(at, &format!("cannot list it ({e}); run x0ne again"));
    let mut names = fs::read_dir(through(dir))
        .map_err(unreadable)?
        .map(|entry| entry.map(|e| e.file_name()))
        .collect::<io::Result<Vec<_>>>()
        .map_err(unreadable)?;
    names.sort();
    Ok(names)
}

/// Whether `name`, in the directory `parent` is open on, is a directory (true) or a regular
/// file that no other account can write (false); anything else is refused. The file is
/// never opened: a pipe there holds nothing up.
fn is_directory(parent: &File, at: &Path, name: &OsStr) -> Result<bool, Refusal> {
    let path = at.join(name);
    let meta = fs::symlink_metadata(through(parent).join(name))
        .map_err(|e| refused(&path, &format!("cannot read it ({e}); run x0ne again")))?;
    if meta.is_dir() {
        return Ok(true);
    }
    if !meta.is_file() {
        let is = what(meta.file_type());
        return Err(refused(&path, &format!("it is {is}, not a regular file")));
    }
    if meta.mode() & 0o022 != 0 {
        let advice = chmod_advice(&path);
        return Err(refused(
            &path,
            &format!("group or others can write to it; {advice}"),
        ));
    }
    if !ours(meta.uid()) {
        return Err(refused(
            &path,
            &format!(
                "it belongs to UID {}, neither you nor root; install x0ne yourself",
                meta.uid()
            ),
        ));
    }
    Ok(false)
}

/// The three numbers of an image's pins directory, `x0ne-cvm-<n>.<n>.<n>`, each of digits
/// alone and written without a zero before it; None for any other name.
fn image_version(name: &OsStr) -> Option<[u64; 3]> {
    let mut parts = name.to_str()?.strip_prefix(IMAGE)?.split('.');
    let mut number = || {
        let n = parts.next()?;
        let plain = (1..=9).contains(&n.len())
            && n.bytes().all(|b| b.is_ascii_digit())
            && (n == "0" || !n.starts_with('0'));
        plain.then(|| n.parse::<u64>().ok())?
    };
    let version = [number()?, number()?, number()?];
    parts.next().is_none().then_some(version)
}

/// The pins of the newest image installed next to x0ne, in `dir`/proxy/pins: the directory
/// `x0ne-cvm-<n>.<n>.<n>` with the highest three numbers. Every directory from `dir` down to
/// it and under it, and every file there, must be the user's or root's, without write
/// permission for group or others, and none a link: the pins say which image and which model
/// x0ne-proxy takes, and it verifies the image's reference only. A directory under an image
/// holds the files of one model, and no directory.
///
/// x0ne-proxy is given `pins.toml` through a descriptor of that directory, which it
/// inherits: the files it reads are those of the directory checked, whatever is renamed
/// above it since.
fn pins(dir: &Path) -> Result<Pins, Refusal> {
    let root = dir.join("proxy").join("pins");
    let none = |more: &str| {
        refusal(
            127,
            format!(
                "no pins are installed in {}{more}: install x0ne with its installer, or give \
                 --pins <file>.",
                quoted(&root)
            ),
        )
    };
    let dir_open = own(dir)?;
    let Some((proxy_at, proxy)) = below(&dir_open, dir, OsStr::new("proxy"))? else {
        return Err(none(""));
    };
    let Some((pins_at, pins)) = below(&proxy, &proxy_at, OsStr::new("pins"))? else {
        return Err(none(""));
    };
    let newest = names(&pins, &pins_at)?
        .into_iter()
        .filter_map(|name| image_version(&name).map(|v| (v, name)))
        .max();
    let Some((version, name)) = newest else {
        return Err(none(" (of no image)"));
    };
    let version = version.map(|n| n.to_string()).join(".");
    let Some((image_at, image)) = below(&pins, &pins_at, &name)? else {
        return Err(refused(
            &pins_at.join(&name),
            "it changed while x0ne checked it; run x0ne again",
        ));
    };
    let mut pins_file = false;
    for entry in names(&image, &image_at)? {
        if !is_directory(&image, &image_at, &entry)? {
            pins_file |= entry == "pins.toml";
            continue;
        }
        let Some((model_at, model)) = below(&image, &image_at, &entry)? else {
            continue;
        };
        for file in names(&model, &model_at)? {
            if is_directory(&model, &model_at, &file)? {
                return Err(refused(
                    &model_at.join(&file),
                    "it is a directory, where the pins of a model are files",
                ));
            }
        }
    }
    if !pins_file {
        return Err(none(&format!(
            " (its newest image, x0ne-cvm {version}, has no pins.toml)"
        )));
    }
    let fd = sys::inherited(&image)
        .map_err(|e| refused(&image_at, &format!("cannot hold it open ({e})")))?;
    Ok(Pins {
        arg: OsString::from(format!("/proc/self/fd/{fd}/pins.toml")),
        version,
        fd,
    })
}

// ── The user's own: the key file and the log memory ──────────────────────────────────────

/// `$<var>` when it is an absolute path (the XDG Base Directory specification ignores a
/// relative one), else `$HOME/<fallback>` when HOME is one: x0ne-run's rule.
fn users_dir(var: &str, fallback: &str) -> Result<PathBuf, Refusal> {
    let absolute = |name: &str| {
        std::env::var_os(name)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    match (absolute(var), absolute("HOME")) {
        (Some(dir), _) => Ok(dir),
        (None, Some(home)) => Ok(home.join(fallback)),
        (None, None) => Err(refusal(
            2,
            "HOME is not an absolute path, and the key file and the log memory go under it: \
             set HOME, or give --key-file and --log-memory-dir."
                .to_string(),
        )),
    }
}

/// The directory `dir`, of the user's own (`what_for` says what it keeps), if it is a
/// directory of theirs that group and others cannot write: another account could put a key
/// or a log memory of its own there. A link the user put there is followed: the directory it
/// leads to is the one held to this.
fn users_own(dir: &Path, what_for: &str) -> Result<(), Refusal> {
    let no = |why: String| {
        refusal(
            126,
            format!("refused to keep {what_for} in {}: {why}.", quoted(dir)),
        )
    };
    let meta = fs::metadata(dir).map_err(|e| no(format!("cannot read it ({e})")))?;
    if !meta.is_dir() {
        return Err(no(format!(
            "it is {}, not a directory",
            what(meta.file_type())
        )));
    }
    if meta.uid() != sys::euid() {
        return Err(no(format!("it belongs to UID {}, not to you", meta.uid())));
    }
    if meta.mode() & 0o022 != 0 {
        let advice = dir_advice(dir, meta.mode(), meta.uid(), sys::euid());
        return Err(no(format!("group or others can write to it; {advice}")));
    }
    Ok(())
}

/// `<state>/x0ne/log-memory`, where x0ne-proxy keeps what it last saw of x0ne's transparency
/// log (x0ne-run's default too), made with mode 700 when missing: x0ne-proxy does not make it.
fn log_memory() -> Result<PathBuf, Refusal> {
    let dir = users_dir("XDG_STATE_HOME", ".local/state")?
        .join("x0ne")
        .join("log-memory");
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(&dir)
        .map_err(|e| {
            refusal(
                126,
                format!("could not make {} for the log memory ({e}).", quoted(&dir)),
            )
        })?;
    users_own(&dir, "the log memory")?;
    Ok(dir)
}

/// `<config>/x0ne/key`, the file x0ne-proxy reads the API key from (x0ne-run's default too).
/// A file, or anything else, at that name is left as it is: x0ne-proxy reads it, and refuses
/// what is no regular file of mode 600. With nothing there, the key is asked for on the
/// terminal, which does not show it, and saved; without a terminal, refused.
fn key_file() -> Result<PathBuf, Refusal> {
    let dir = users_dir("XDG_CONFIG_HOME", ".config")?.join("x0ne");
    let key = dir.join("key");
    match fs::symlink_metadata(&key) {
        Ok(_) => return Ok(key),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(refusal(
                126,
                format!("cannot look for the API key in {} ({e}).", quoted(&key)),
            ))
        }
    }
    // Before a key is asked for: a directory that would get none.
    if fs::symlink_metadata(&dir).is_ok() {
        users_own(&dir, "the API key")?;
    }
    // Asked only where the question is seen and the answer typed: both on a terminal.
    if !(io::stdin().is_terminal() && io::stderr().is_terminal()) {
        return Err(refusal(
            2,
            format!(
                "no API key in {} and no terminal to ask for it on: run this from a terminal \
                 once, or write the key into that file, of mode 600 (a key is never an \
                 argument).",
                quoted(&key)
            ),
        ));
    }
    let question = format!(
        "x0ne: no API key in {} yet.\nPaste your x0ne API key, then Enter (it is not shown): ",
        quoted(&key)
    );
    let line = sys::hidden_line(&question, KEY_MAX).map_err(|e| {
        refusal(
            2,
            format!("could not read the API key from the terminal ({e}); nothing was saved."),
        )
    })?;
    let Some(api_key) = key_of(&line) else {
        return Err(refusal(
            2,
            "what was typed is not an x0ne API key (x0ne-sk-<id>.<secret>, on one line): \
             nothing was saved."
                .to_string(),
        ));
    };
    save(&dir, &key, api_key)?;
    eprintln!(
        "x0ne: the key is saved in {}, mode 600. To change it, remove that file.",
        quoted(&key)
    );
    Ok(key)
}

/// The key a line holds, spaces around it left out: `x0ne-sk-<id>.<secret>`, of ASCII that
/// prints and no space, `KEY_MAX` bytes at most. Anything else is no key, and is never
/// repeated: it may be another secret.
fn key_of(line: &[u8]) -> Option<&str> {
    let text = std::str::from_utf8(line).ok()?.trim();
    let (id, secret) = text.strip_prefix(KEY_PREFIX)?.split_once('.')?;
    let shaped = text.len() <= KEY_MAX
        && !id.is_empty()
        && !secret.is_empty()
        && text.bytes().all(|b| b.is_ascii_graphic());
    shaped.then_some(text)
}

/// Saves `api_key` as the file `key` of `dir`, made with mode 700 when missing: written to a
/// new file of mode 600 beside it, whatever the file mode mask, which gets the name `key`
/// only once whole (a hard link, which replaces no file that came there since), and is
/// removed under its first name. No file of that name is ever partly written.
fn save(dir: &Path, key: &Path, api_key: &str) -> Result<(), Refusal> {
    let failed = |e: io::Error| {
        refusal(
            126,
            format!(
                "could not save the API key in {} ({e}); nothing was saved.",
                quoted(key)
            ),
        )
    };
    DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .map_err(failed)?;
    users_own(dir, "the API key")?;
    let new = dir.join(format!(".key.{}.new", std::process::id()));
    // A signal that ends x0ne waits until the first name, which holds the key too, is gone.
    let written = sys::without_ending(|| {
        let written = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&new)?;
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
            file.write_all(api_key.as_bytes())?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            fs::hard_link(&new, key)
        })();
        let _ = fs::remove_file(&new);
        written
    });
    written.map_err(failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only `x0ne-cvm-<n>.<n>.<n>` names an image, and its numbers compare as numbers.
    #[test]
    fn an_image_is_named_by_three_plain_numbers() {
        let v = |name: &str| image_version(OsStr::new(name));
        assert_eq!(v("x0ne-cvm-0.2.17"), Some([0, 2, 17]));
        assert_eq!(v("x0ne-cvm-10.0.0"), Some([10, 0, 0]));
        assert!(v("x0ne-cvm-0.10.0") > v("x0ne-cvm-0.9.99"));
        for other in [
            "x0ne-cvm-0.2",
            "x0ne-cvm-0.2.17.1",
            "x0ne-cvm-0.2.17-rc1",
            "x0ne-cvm-0.02.17",
            "x0ne-cvm-0.2.+17",
            "x0ne-cvm-0.2.",
            "x0ne-cvm-..",
            "x0ne-cvm-0.2.1234567890",
            "x0ne-cvm-",
            "x0ne-cvm",
            "other-0.2.17",
            "0.2.17",
            "",
        ] {
            assert_eq!(v(other), None, "{other}");
        }
    }

    /// A key is `x0ne-sk-<id>.<secret>` on one line, without a space in it.
    #[test]
    fn only_the_shape_of_a_key_is_taken_for_one() {
        assert_eq!(key_of(b"x0ne-sk-id.secret"), Some("x0ne-sk-id.secret"));
        assert_eq!(key_of(b"  x0ne-sk-id.secret\r"), Some("x0ne-sk-id.secret"));
        let longest = format!("x0ne-sk-a.{}", "b".repeat(KEY_MAX - 10));
        assert_eq!(key_of(longest.as_bytes()), Some(&*longest));
        let too_long = format!("{longest}b");
        for other in [
            &b""[..],
            b"x0ne-sk-",
            b"x0ne-sk-.secret",
            b"x0ne-sk-id.",
            b"x0ne-sk-idsecret",
            b"x0ne-sk-id .secret",
            b"x0ne-sk-id.sec\tret",
            b"x0ne-sk-id.secr\xe9t",
            b"X0NE-SK-id.secret",
            b"sk-id.secret",
            too_long.as_bytes(),
        ] {
            assert_eq!(key_of(other), None, "{other:?}");
        }
    }
}
