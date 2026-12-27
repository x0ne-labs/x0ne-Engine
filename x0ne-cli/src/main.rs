//! `x0ne`: the one command of x0ne Engine. It replaces its own process (exec) with the
//! program of the command, `x0ne-engine`, `x0ne-run`, `x0ne-code` or `x0ne-proxy`,
//! taken from the directory x0ne is installed in, never from `$PATH`, and only when that
//! program is an ELF program for the processor x0ne was built for, in a file that no one but
//! its owner can change, in a directory no one else can write either. One other place, under
//! the same checks: `x0ne-code`, which x0ne Harness installs, is looked for in `~/.local/bin`
//! when x0ne is in `~/.local/lib/x0ne/<version>`, as install.sh puts it (`users_bin`).
//!
//! For x0ne-proxy alone it does one thing more (`proxy.rs`): it gives it the options it
//! needs and the user did not give, and asks for the API key the first time.

mod proxy;
mod sys;

use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const ENGINE: &str = "x0ne-engine";
const RUN: &str = "x0ne-run";
const CODE: &str = "x0ne-code";
const PROXY: &str = "x0ne-proxy";
/// The siblings, in the order `x0ne --version` lists them.
const SIBLINGS: [&str; 4] = [ENGINE, RUN, CODE, PROXY];
/// The commands of x0ne-engine, which gets the whole command line (`argv[1..]`).
const ENGINE_COMMANDS: [&str; 8] = [
    "pull", "list", "ls", "catalog", "verify", "rm", "path", "cloud",
];
/// How long `x0ne --version` waits for the `--version` of each sibling.
const VERSION_TIMEOUT: Duration = Duration::from_secs(5);
/// Set to 1 in the environment of each `--version` x0ne runs. An x0ne that finds it was
/// installed under a sibling's name: it gives its own line and runs nothing, or each x0ne
/// would run the next.
const PROBE: &str = "X0NE_VERSION_PROBE";
/// What every ELF file starts with.
const ELF_MAGIC: &[u8] = b"\x7fELF";
/// The ELF header bytes x0ne reads: the identification (16 bytes), e_type and e_machine.
const ELF_HEAD: usize = 20;
/// An ELF program for the processor x0ne was built for: 64-bit (EI_CLASS ELFCLASS64),
/// little-endian (EI_DATA ELFDATA2LSB), its machine (e_machine), an executable or a
/// position-independent one (e_type ET_EXEC or ET_DYN). sys.rs refuses any other target.
const ELF_CLASS64: u8 = 2;
const ELF_DATA_LSB: u8 = 1;
#[cfg(target_arch = "x86_64")]
const ELF_MACHINE: u16 = 62; // EM_X86_64
#[cfg(target_arch = "aarch64")]
const ELF_MACHINE: u16 = 183; // EM_AARCH64
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;

const USAGE: &str = "\
x0ne: one command for x0ne Engine. It replaces itself with the program of the
command, taken from the directory x0ne is installed in, never from $PATH.
An x0ne of ~/.local/lib/x0ne also looks for x0ne-code in ~/.local/bin.

USAGE:
  x0ne <command> [arguments]

COMMANDS of x0ne-engine, which gets the whole command line:
  pull <name>        download, verify (sha256), install
  list               installed models
  ls                 the same as list
  catalog            models this build can pull
  verify <name>      re-hash an installed model
  rm <name>          remove an installed model
  path <name>        print an installed model's directory
  cloud <command>    a confidential GPU VM for one session, its proof checked
                     on this machine (x0ne cloud --help)

COMMANDS of their own program, which gets the arguments after the command:
  run [arguments]    x0ne-run
  code [arguments]   x0ne-code

COMMANDS of x0ne-proxy, which gets the arguments after the command, after the
options it needs and you did not give (x0ne chat --help):
  chat [options]     x0ne-proxy --chat: an OpenAI-compatible API on 127.0.0.1,
                     over x0ne's sealed path only, and its chat page for a
                     browser on this machine
  proxy [options]    x0ne-proxy: that API alone

OPTIONS:
  -h, --help         this text
  --version          the version of x0ne and of each program above

A program is refused when it is not an ELF program for this processor in a
regular file that x0ne can read, when group or others can write to it or to its
directory, when either belongs to an account other than yours and root's, or
when it is x0ne itself.

EXIT CODES:
  the program's own · 2 unknown or no command, or no API key given to chat or
  proxy · 126 a program, pins or a directory refused, or a program that cannot
  run · 127 a program or pins not installed
";

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().collect();
    let Some(command) = args.get(1) else {
        eprint!("{USAGE}");
        return ExitCode::from(2);
    };
    let (sibling, rest) = match command.to_str() {
        Some("-h" | "--help") => return answer(USAGE),
        Some("--version") => return version(),
        Some("run") => (RUN, &args[2..]),
        Some("code") => (CODE, &args[2..]),
        Some("chat") => return proxy::command(true, &args[2..]),
        Some("proxy") => return proxy::command(false, &args[2..]),
        Some(c) if ENGINE_COMMANDS.contains(&c) => (ENGINE, &args[1..]),
        _ => {
            eprintln!(
                "x0ne: unknown command {}; x0ne --help lists the commands.",
                shown(command)
            );
            return ExitCode::from(2);
        }
    };
    let (path, file) = match runnable(sibling) {
        Ok(checked) => checked,
        Err(r) => {
            eprintln!("x0ne: {}", r.sentence);
            return ExitCode::from(r.code);
        }
    };
    // Returns only if the exec failed. The file run is `file`, the one checked. The sibling
    // keeps x0ne's PID and gets its environment unchanged, and the signal mask and
    // dispositions of x0ne's caller, but SIGPIPE back to its default: what std's
    // Command::exec does since Rust 1.66 (rust-lang/rust#101077). Descriptors 0 to 2 are
    // x0ne's, which the Rust runtime reopened on /dev/null at startup if they were closed;
    // x0ne's own descriptors, `file` included, close on exec.
    let e = sys::exec(&file, &path, rest);
    eprintln!("x0ne: could not run {}: {e}.", quoted(&path));
    ExitCode::from(126)
}

/// Why a sibling is not run.
#[derive(Clone, Debug)]
struct Refusal {
    /// 127: not installed; 126: refused.
    code: u8,
    /// What `x0ne --version` prints after `<sibling>: `.
    short: String,
    /// The sentence on stderr after `x0ne: `: what is wrong, where, and what to do.
    sentence: String,
}

impl Refusal {
    fn missing(name: &str, path: &Path) -> Refusal {
        Refusal {
            code: 127,
            short: "not installed".to_string(),
            sentence: format!("{name} is not installed: install it as {}.", quoted(path)),
        }
    }

    /// x0ne itself is in doubt: no sibling is looked for.
    fn own(why: String) -> Refusal {
        Refusal {
            code: 126,
            short: format!("refused ({why})"),
            sentence: format!("refused: {why}."),
        }
    }

    fn refused(path: &Path, why: String) -> Refusal {
        Refusal {
            code: 126,
            short: format!("refused ({why})"),
            sentence: format!("refused to run {}: {why}.", quoted(path)),
        }
    }

    /// An ELF program for another processor: the kernel would refuse it, or hand it to an
    /// emulator (binfmt_misc). Neither the command nor --version runs it.
    fn foreign(path: &Path, name: &str) -> Refusal {
        Refusal {
            code: 126,
            short: "refused (built for another processor)".to_string(),
            sentence: format!(
                "refused to run {}: built for another processor; install the {} build of {name}.",
                quoted(path),
                std::env::consts::ARCH
            ),
        }
    }
}

/// The file the kernel runs as x0ne, symbolic links resolved; never `argv[0]` nor `$PATH`.
fn own_file() -> Result<PathBuf, Refusal> {
    fs::read_link("/proc/self/exe")
        .map_err(|e| Refusal::own(format!("cannot read /proc/self/exe ({e})")))
}

/// The directory x0ne is installed in: that of its own file.
fn install_dir() -> Result<PathBuf, Refusal> {
    let exe = own_file()?;
    dir_of_exe(&exe).map(Path::to_path_buf)
}

/// The sibling `name`, checked and open, for a command: never x0ne itself. A copy of x0ne
/// under a program's name, or a hard link to its file, would replace x0ne with x0ne and the
/// same command line, on the same PID, without end. A copy is known by its name, before any
/// program is looked for; a hard link by the device and inode of the file opened.
fn runnable(name: &str) -> Result<(PathBuf, File), Refusal> {
    let exe = own_file()?;
    let dir = dir_of_exe(&exe)?;
    if exe
        .file_name()
        .is_some_and(|own| SIBLINGS.iter().any(|s| own == OsStr::new(s)))
    {
        return Err(Refusal::own(format!(
            "its own file {} has the name of a program x0ne runs, so it would run itself; \
             install x0ne as {} and the program itself there",
            quoted(&exe),
            quoted(dir.join("x0ne"))
        )));
    }
    let (path, file) = sibling(dir, name)?;
    // Both were just read, the link and the open file. Should either fail now, this check is
    // skipped and the name check stops the next x0ne: the file it runs as is the one opened,
    // under the program's name.
    let id = |m: io::Result<fs::Metadata>| m.ok().map(|m| (m.dev(), m.ino()));
    let own = id(fs::metadata("/proc/self/exe"));
    if own.is_some() && id(file.metadata()) == own {
        return Err(Refusal::refused(
            &path,
            "it is x0ne's own file, which would run itself again; install the program itself there"
                .to_string(),
        ));
    }
    Ok((path, file))
}

/// The directory of the target of /proc/self/exe. A target that ends in " (deleted)" is a
/// file replaced or removed since x0ne started, as an update does: the programs now next to
/// it may not be the ones installed with it.
fn dir_of_exe(exe: &Path) -> Result<&Path, Refusal> {
    if exe.as_os_str().as_bytes().ends_with(b" (deleted)") {
        return Err(Refusal::own(format!(
            "its own file {} was replaced or deleted while it ran; run x0ne again",
            quoted(exe)
        )));
    }
    match exe.parent() {
        Some(dir) if exe.is_absolute() => Ok(dir),
        _ => Err(Refusal::own(format!(
            "its own file {} has no directory",
            quoted(exe)
        ))),
    }
}

/// `~/.local/bin`, for x0ne in `~/.local/lib/x0ne/<version>`: read from x0ne's own directory,
/// never from `$HOME` or `$PATH`. install.sh puts the link to x0ne there, so whoever can
/// write there chooses what `x0ne` is already.
fn users_bin(dir: &Path) -> Option<PathBuf> {
    let releases = dir.parent()?;
    let local = releases.parent()?.parent()?;
    releases
        .ends_with(".local/lib/x0ne")
        .then(|| local.join("bin"))
}

/// The sibling `name` of x0ne's directory `dir`, checked and open. x0ne-code alone has a
/// second place, `users_bin`, and only when `dir` has no file of that name: one refused in
/// `dir` is refused.
fn sibling(dir: &Path, name: &str) -> Result<(PathBuf, File), Refusal> {
    let own = checked(dir, name);
    match (&own, users_bin(dir)) {
        (Err(r), Some(bin)) if name == CODE && r.code == 127 => {
            if bin.is_dir() {
                checked(&bin, name)
            } else {
                Err(Refusal::missing(name, &bin.join(name)))
            }
        }
        _ => own,
    }
}

/// `dir/name`, and that file open, if it may be run: a regular file (a symbolic link could
/// point anywhere) that holds an ELF program for this processor (a script names an
/// interpreter x0ne does not check; a foreign program would go to an emulator), which group
/// and others cannot write, in a directory they cannot write either, both the user's or
/// root's (another account could have put the program there, or could put one). Its type,
/// mode, owner and ELF header are those of the file returned open, which is the one run; the
/// directory's are those of the directory open, the one the file is looked up in.
fn checked(dir: &Path, name: &str) -> Result<(PathBuf, File), Refusal> {
    let path = dir.join(name);
    let refused = |why: String| Refusal::refused(&path, why);
    let unreadable = |e: io::Error| {
        let gesture = if e.kind() == io::ErrorKind::PermissionDenied {
            readable_advice(&path)
        } else {
            "run x0ne again".to_string()
        };
        refused(format!("cannot read it ({e}); {gesture}"))
    };
    // Open (O_PATH: a directory x0ne may search but not list will do), and the file looked
    // up through that descriptor: a directory renamed or put in its place since is not the
    // one looked in.
    let (opened, d) = OpenOptions::new()
        .read(true)
        .custom_flags(sys::O_PATH | sys::O_DIRECTORY)
        .open(dir)
        .and_then(|d| d.metadata().map(|meta| (d, meta)))
        .map_err(|e| refused(format!("cannot read {} ({e}); run x0ne again", quoted(dir))))?;
    if d.mode() & 0o022 != 0 {
        let advice = dir_advice(dir, d.mode(), d.uid(), sys::euid());
        return Err(refused(format!(
            "group or others can write to {}; {advice}",
            quoted(dir)
        )));
    }
    if !ours(d.uid()) {
        return Err(refused(format!(
            "{} belongs to UID {}, neither you nor root; {}",
            quoted(dir),
            d.uid(),
            dir_advice(dir, d.mode(), d.uid(), sys::euid())
        )));
    }
    let inside = Path::new("/proc/self/fd")
        .join(opened.as_raw_fd().to_string())
        .join(name);
    let named = match fs::symlink_metadata(&inside) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(Refusal::missing(name, &path)),
        Err(e) => return Err(unreadable(e)),
    };
    if !named.is_file() {
        return Err(refused(not_a_file(named.file_type())));
    }
    // Not through a symbolic link, never blocked by a FIFO: if either was swapped in since
    // the lstat, the open fails or the dev/ino below differ.
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(sys::O_NOFOLLOW | sys::O_NONBLOCK)
        .open(&inside)
        .map_err(unreadable)?;
    let meta = file.metadata().map_err(unreadable)?;
    if (meta.dev(), meta.ino()) != (named.dev(), named.ino()) {
        return Err(refused(
            "it changed while x0ne checked it; run x0ne again".to_string(),
        ));
    }
    if meta.mode() & 0o022 != 0 {
        return Err(refused(format!(
            "group or others can write to it; {}",
            chmod_advice(&path)
        )));
    }
    if !ours(meta.uid()) {
        return Err(refused(format!(
            "it belongs to UID {}, neither you nor root; remove it and install the program \
             yourself",
            meta.uid()
        )));
    }
    let mut head = Vec::with_capacity(ELF_HEAD);
    (&file)
        .take(ELF_HEAD as u64)
        .read_to_end(&mut head)
        .map_err(unreadable)?;
    match elf_kind(&head) {
        Elf::Program => Ok((path, file)),
        Elf::Foreign => Err(Refusal::foreign(&path, name)),
        Elf::NotProgram => Err(refused(
            "it is an ELF file but not a program; install the program itself there".to_string(),
        )),
        Elf::No => {
            let what = if head.starts_with(b"#!") {
                "a script, not"
            } else {
                "not"
            };
            Err(refused(format!(
                "it is {what} an ELF program; install the program itself there"
            )))
        }
    }
}

/// Whether a file of owner `uid` may be run: the user's own, or root's, as the system's
/// programs are.
fn ours(uid: u32) -> bool {
    uid == sys::euid() || uid == 0
}

/// What the first ELF_HEAD bytes of a file say it is.
#[derive(Debug, PartialEq, Eq)]
enum Elf {
    /// An ELF program for this processor.
    Program,
    /// An ELF file for another processor: another class, byte order or machine.
    Foreign,
    /// An ELF file for this processor that is not a program (an object file, a core dump).
    NotProgram,
    /// Not an ELF file: no magic, too short, or no valid class or byte order.
    No,
}

fn elf_kind(head: &[u8]) -> Elf {
    if !head.starts_with(ELF_MAGIC) || head.len() < ELF_HEAD {
        return Elf::No;
    }
    let (class, data) = (head[4], head[5]);
    if !matches!(class, 1 | 2) || !matches!(data, 1 | 2) {
        return Elf::No;
    }
    let half = |at: usize| u16::from_le_bytes([head[at], head[at + 1]]);
    if class != ELF_CLASS64 || data != ELF_DATA_LSB || half(18) != ELF_MACHINE {
        Elf::Foreign
    } else if matches!(half(16), ET_EXEC | ET_DYN) {
        Elf::Program
    } else {
        Elf::NotProgram
    }
}

/// Why a file of type `kind`, not a regular file, is refused.
fn not_a_file(kind: fs::FileType) -> String {
    let what = if kind.is_symlink() {
        "a symbolic link"
    } else if kind.is_dir() {
        "a directory"
    } else {
        "a special file"
    };
    format!("it is {what}, not a regular file; install the program itself there")
}

/// What to do about a directory that group or others can write, of mode `mode` and owner
/// `owner`, for the user `me`. chmod, in the user's own directory; not in a sticky one, as
/// /tmp is, nor in another user's, where it would fail or take a right from others.
fn dir_advice(dir: &Path, mode: u32, owner: u32, me: u32) -> String {
    if mode & 0o1000 != 0 || owner != me {
        "move x0ne and its programs to a directory only you can write".to_string()
    } else {
        chmod_advice(dir)
    }
}

/// `run chmod go-w '<path>'`, or in words when the path cannot be shown as it is
/// (`shell_quoted`).
fn chmod_advice(path: &Path) -> String {
    match shell_quoted(path) {
        Some(p) => format!("run chmod go-w {p}"),
        None => "remove the write permission of group and others".to_string(),
    }
}

/// `make it readable (chmod 0755 '<path>')`, the mode x0ne's own install gives.
fn readable_advice(path: &Path) -> String {
    match shell_quoted(path) {
        Some(p) => format!("make it readable (chmod 0755 {p})"),
        None => "make it readable (mode 0755)".to_string(),
    }
}

/// `path` between single quotes for a POSIX shell, when `quoted` shows it as it is (but its
/// double quotes and backslashes, which single quotes keep as they are); None otherwise: a
/// path that is not UTF-8, or that holds a character `quoted` escapes, is not given raw in an
/// advice either.
fn shell_quoted(path: &Path) -> Option<String> {
    let p = path.to_str()?;
    let as_is = format!("\"{}\"", p.replace('\\', r"\\").replace('"', r#"\""#));
    (quoted(p) == as_is).then(|| format!("'{}'", p.replace('\'', r"'\''")))
}

/// How x0ne names an unknown command, as every program of the Engine names an unknown
/// argument: a `--flag` by its name, a `--flag=value` by its name only, anything else not at
/// all, since it may be a secret typed in the wrong place.
fn shown(arg: &OsStr) -> String {
    let flag = arg.to_str().and_then(|a| a.strip_prefix("--")).map(|rest| {
        rest.split_once('=')
            .map_or((rest, false), |(name, _)| (name, true))
    });
    match flag {
        Some((name, false)) if is_flag_name(name) => format!("\"--{name}\""),
        Some((name, true)) if is_flag_name(name) => format!("\"--{name}=\" (value not printed)"),
        _ => "(not printed: not a --flag, it may be a secret)".to_string(),
    }
}

/// A flag name: 1 to 32 characters, lowercase ASCII letters, digits and '-', a letter first.
fn is_flag_name(name: &str) -> bool {
    (1..=32).contains(&name.len())
        && name.starts_with(|c: char| c.is_ascii_lowercase())
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Characters escaped whatever the Unicode tables of the toolchain say: controls (Cc), bidi
/// marks, embeddings, overrides and isolates, zero-width characters, line and paragraph
/// separators, the soft hyphen, U+180E, the invisible operators, the deprecated format
/// characters, the interlinear annotations, tags, the Hangul fillers (letters that show as
/// nothing).
fn is_hidden(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{00ad}'
                | '\u{061c}'
                | '\u{115f}'
                | '\u{1160}'
                | '\u{180e}'
                | '\u{200b}'..='\u{200f}'
                | '\u{2028}'..='\u{202e}'
                | '\u{2060}'..='\u{2064}'
                | '\u{2066}'..='\u{206f}'
                | '\u{3164}'
                | '\u{feff}'
                | '\u{ffa0}'
                | '\u{fff9}'..='\u{fffb}'
                | '\u{e0001}'
                | '\u{e0020}'..='\u{e007f}'
        )
}

/// How x0ne writes a path, a command or a line it did not write itself, the one escaping of
/// x0ne: between double quotes, as Rust's Debug does. A character is written as it is only if
/// `char::escape_debug` leaves it so (it escapes controls, format characters, separators,
/// spaces but ' ', combining marks, private use and unassigned characters) and it is not
/// `is_hidden`; `'` is written as it is too. The others are escaped (`\n`, `\"`, `\u{ad}`),
/// and each byte that is not UTF-8 as `\xFF`.
fn quoted(s: impl AsRef<OsStr>) -> String {
    let mut out = String::from('"');
    for chunk in s.as_ref().as_bytes().utf8_chunks() {
        for c in chunk.valid().chars() {
            let debug = c.escape_debug();
            if c == '\'' || (!is_hidden(c) && debug.len() == 1) {
                out.push(c);
            } else if debug.len() == 1 {
                out.extend(c.escape_unicode());
            } else {
                out.extend(debug);
            }
        }
        for b in chunk.invalid() {
            let _ = write!(out, "\\x{b:02X}");
        }
    }
    out.push('"');
    out
}

/// `text` on stdout, exit 0. A stdout closed early (`x0ne --help | head -1`) is no error.
fn answer(text: &str) -> ExitCode {
    let _ = io::stdout().write_all(text.as_bytes());
    ExitCode::SUCCESS
}

/// `x0ne <version>`, then one line per sibling: the first line of its `--version`, or why
/// there is none. Exit 0.
fn version() -> ExitCode {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "x0ne {}{}", env!("CARGO_PKG_VERSION"), git_suffix());
    if std::env::var_os(PROBE).is_some() {
        return ExitCode::SUCCESS;
    }
    let _probing = sys::Probing::start();
    // Every sibling checked, and kept open, before any is run: what a probe does to the
    // directory changes none of the files the next probes run.
    let dir = install_dir();
    let siblings = SIBLINGS.map(|name| dir.clone().and_then(|d| sibling(&d, name)));
    for (name, sibling) in SIBLINGS.into_iter().zip(siblings) {
        let line = match sibling {
            Ok((path, file)) => {
                version_line(name, &path, &file).unwrap_or_else(|why| format!("{name}: {why}"))
            }
            Err(r) => format!("{name}: {}", r.short),
        };
        let _ = writeln!(out, "{line}");
    }
    ExitCode::SUCCESS
}

/// The first line `path --version` prints, if it is `<name> ` and printable ASCII: run with
/// that one argument, PROBE set, stdin on /dev/null, stderr dropped, in a process group of
/// its own, killed with that group if it has not exited within VERSION_TIMEOUT, or when a
/// signal ends x0ne (sys::Probing). The file run is `file`, the one checked, through its
/// descriptor (`/proc/self/fd/<n>`, as glibc's fexecve does without execveat): no path is
/// looked up again. `argv[0]` is `path`, as for a command.
fn version_line(name: &str, path: &Path, file: &File) -> Result<String, String> {
    let mut command = Command::new(format!("/proc/self/fd/{}", file.as_raw_fd()));
    command
        .arg0(path)
        .arg("--version")
        .env(PROBE, "1")
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child = sys::spawn_probe(&mut command).map_err(|e| format!("cannot run it ({e})"))?;
    // Read by a thread: a sibling that keeps its stdout open cannot hold x0ne past the
    // deadline. The first 4 KiB are kept, the rest drained. The thread blocks the signals
    // that end x0ne (sys::without_ending): on_signal runs on this thread only.
    let mut stdout = child.stdout.take().expect("stdout is piped");
    let (tx, rx) = mpsc::channel();
    sys::without_ending(|| {
        thread::spawn(move || {
            let mut head = Vec::new();
            let _ = stdout.by_ref().take(4096).read_to_end(&mut head);
            let _ = io::copy(&mut stdout, &mut io::sink());
            let _ = tx.send(head);
        })
    });
    let deadline = Instant::now() + VERSION_TIMEOUT;
    let head = rx.recv_timeout(VERSION_TIMEOUT).ok();
    // Its stdout closed, the sibling is exiting: its status, until the deadline.
    let status = loop {
        if head.is_none() {
            break None;
        }
        match sys::try_reap(&mut child) {
            Ok(Some(status)) => break Some(status),
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
            Ok(None) => break None,
            Err(e) => return Err(format!("no version ({e})")),
        }
    };
    let (Some(status), Some(head)) = (status, head) else {
        sys::kill_probe(&mut child);
        return Err(format!(
            "no answer to --version within {} s",
            VERSION_TIMEOUT.as_secs()
        ));
    };
    match String::from_utf8_lossy(&head)
        .lines()
        .next()
        .map(str::trim_end)
    {
        Some(line) if status.success() && !line.is_empty() => {
            let named = line.strip_prefix(name).is_some_and(|v| v.starts_with(' '));
            if named && line.bytes().all(|b| (b' '..=b'~').contains(&b)) {
                Ok(line.to_string())
            } else {
                Err(format!("unexpected version line {}", quoted(line)))
            }
        }
        _ => Err(format!("no version ({status})")),
    }
}

/// The commit, when the build was given one (`X0NE_GIT_SHA`, as for x0ne-engine).
fn git_suffix() -> String {
    option_env!("X0NE_GIT_SHA")
        .map(|s| format!(" (git {s})"))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An x0ne replaced while it ran is refused before any sibling is looked for: the
    /// directory of its old path may hold the programs of another version.
    #[test]
    fn a_replaced_or_deleted_x0ne_is_refused() {
        assert_eq!(
            dir_of_exe(Path::new("/opt/x0ne/bin/x0ne")).ok(),
            Some(Path::new("/opt/x0ne/bin"))
        );
        let Err(r) = dir_of_exe(Path::new("/opt/x0ne/bin/x0ne (deleted)")) else {
            panic!("a deleted x0ne was accepted");
        };
        assert_eq!(r.code, 126);
        assert!(
            r.sentence.contains("/opt/x0ne/bin/x0ne (deleted)"),
            "{}",
            r.sentence
        );
        // Only the file's own name says so; a directory that ends that way is a name.
        assert_eq!(
            dir_of_exe(Path::new("/opt/v1 (deleted)/x0ne")).ok(),
            Some(Path::new("/opt/v1 (deleted)"))
        );
        // The kernel gives an absolute path; anything else is no directory to trust.
        assert!(dir_of_exe(Path::new("x0ne")).is_err());
        assert!(dir_of_exe(Path::new("/")).is_err());
    }

    /// chmod is the advice for the user's own directory only: not for a sticky one, nor for
    /// another user's.
    #[test]
    fn chmod_is_advised_only_for_the_users_own_directory() {
        let dir = Path::new("/home/me/it's bin");
        let chmod = r"run chmod go-w '/home/me/it'\''s bin'";
        let moving = "move x0ne and its programs to a directory only you can write";
        assert_eq!(dir_advice(dir, 0o40775, 1000, 1000), chmod);
        assert_eq!(dir_advice(dir, 0o40777, 1000, 1000), chmod);
        assert_eq!(dir_advice(dir, 0o41777, 1000, 1000), moving);
        assert_eq!(dir_advice(dir, 0o40775, 0, 1000), moving);
        assert_eq!(dir_advice(dir, 0o40777, 1001, 1000), moving);
        assert_eq!(
            dir_advice(Path::new("/a\tb"), 0o40775, 1000, 1000),
            "remove the write permission of group and others"
        );
    }

    /// The characters that hide or move text on a terminal, or show as nothing or as a space,
    /// never reach it raw: escaped in a quoted path, and the chmod and readable advice in
    /// words. Controls, bidi marks, zero-width characters, separators; the soft hyphen,
    /// U+180E, the invisible operators, the deprecated format characters, the interlinear
    /// annotations, tags, spaces other than ' ', a combining overlay, private use, unassigned;
    /// the Hangul fillers, letters that show as nothing.
    #[test]
    fn hidden_characters_never_reach_the_terminal_raw() {
        let hidden = [
            '\u{115f}',
            '\u{1160}',
            '\u{3164}',
            '\u{ffa0}',
            '\u{1b}',
            '\u{7f}',
            '\u{85}',
            '\u{61c}',
            '\u{200b}',
            '\u{200e}',
            '\u{200f}',
            '\u{2028}',
            '\u{2029}',
            '\u{202a}',
            '\u{202e}',
            '\u{2060}',
            '\u{2066}',
            '\u{2069}',
            '\u{feff}',
            '\u{ad}',
            '\u{180e}',
            '\u{2061}',
            '\u{2062}',
            '\u{2063}',
            '\u{2064}',
            '\u{206a}',
            '\u{206f}',
            '\u{fff9}',
            '\u{fffa}',
            '\u{fffb}',
            '\u{e0001}',
            '\u{e0020}',
            '\u{e0041}',
            '\u{e007f}',
            '\u{a0}',
            '\u{2007}',
            '\u{202f}',
            '\u{3000}',
            '\u{338}',
            '\u{e000}',
            '\u{378}',
        ];
        for c in hidden {
            let path = PathBuf::from(format!("/opt/a{c}b"));
            let shown = quoted(&path);
            assert!(!shown.contains(c), "{c:?} raw in {shown}");
            assert!(
                shown.contains(&c.escape_unicode().to_string()),
                "{c:?} not escaped in {shown}"
            );
            assert_eq!(
                chmod_advice(&path),
                "remove the write permission of group and others",
                "{c:?}"
            );
            assert_eq!(
                readable_advice(&path),
                "make it readable (mode 0755)",
                "{c:?}"
            );
        }
    }

    /// The Hangul fillers are escaped by `is_hidden` itself, not only because the Unicode
    /// tables of this toolchain make `escape_debug` escape them: an older or newer table must
    /// not print them raw.
    #[test]
    fn the_hangul_fillers_are_hidden_whatever_the_toolchain() {
        for c in ['\u{115f}', '\u{1160}', '\u{3164}', '\u{ffa0}'] {
            assert!(is_hidden(c), "{c:?} is left to the toolchain's tables");
        }
    }

    /// For what Rust's Debug already escapes, `quoted` writes what Debug writes.
    #[test]
    fn quoted_writes_what_debug_writes_for_the_usual_cases() {
        let cases: [&[u8]; 11] = [
            b"/opt/x0ne/bin/x0ne-run",
            b"it's a dir",
            b"a\"b\\c",
            b"a\nb\tc\rd\0e",
            b"in\nst\x1b[31mall",
            b"\x7f",
            "caf\u{e9} \u{202e}".as_bytes(),
            b"pu\xffll",
            b"\xe9\x80",
            b"",
            b" pull",
        ];
        for bytes in cases {
            let s = OsStr::from_bytes(bytes);
            assert_eq!(quoted(s), format!("{s:?}"), "{bytes:?}");
        }
    }

    /// Only an ELF program for this processor passes: 64-bit, little-endian, its machine, an
    /// executable or a position-independent one. Another processor, another type, or a header
    /// that is no ELF header is told apart.
    #[test]
    fn only_an_elf_program_for_this_processor_passes() {
        let mut native = b"\x7fELF".to_vec();
        native.extend_from_slice(&[ELF_CLASS64, ELF_DATA_LSB, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        native.extend_from_slice(&ET_DYN.to_le_bytes());
        native.extend_from_slice(&ELF_MACHINE.to_le_bytes());
        let with = |at: usize, bytes: &[u8]| {
            let mut head = native.clone();
            head[at..at + bytes.len()].copy_from_slice(bytes);
            head
        };
        let other: u16 = if cfg!(target_arch = "x86_64") {
            183
        } else {
            62
        };
        let cases: [(usize, Vec<u8>, Elf); 13] = [
            (16, ET_DYN.to_le_bytes().to_vec(), Elf::Program),
            (16, ET_EXEC.to_le_bytes().to_vec(), Elf::Program),
            (18, other.to_le_bytes().to_vec(), Elf::Foreign),
            (18, 3u16.to_le_bytes().to_vec(), Elf::Foreign), // EM_386
            (4, vec![1], Elf::Foreign),                      // ELFCLASS32
            (5, vec![2], Elf::Foreign),                      // ELFDATA2MSB
            (16, 1u16.to_le_bytes().to_vec(), Elf::NotProgram), // ET_REL
            (16, 4u16.to_le_bytes().to_vec(), Elf::NotProgram), // ET_CORE
            (16, 0u16.to_le_bytes().to_vec(), Elf::NotProgram), // ET_NONE
            (4, vec![0], Elf::No),
            (4, vec![b'\n'], Elf::No),
            (5, vec![0], Elf::No),
            (0, vec![0], Elf::No),
        ];
        for (at, bytes, want) in cases {
            assert_eq!(elf_kind(&with(at, &bytes)), want, "{at}: {bytes:?}");
        }
        assert_eq!(elf_kind(&native[..ELF_HEAD - 1]), Elf::No);
        assert_eq!(elf_kind(b"#!/bin/sh\n"), Elf::No);
    }
}
