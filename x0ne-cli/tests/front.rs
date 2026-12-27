//! The `x0ne` front, run as a user runs it: the built binary copied into an install
//! directory of its own, next to fake siblings that record how they were started: their
//! arguments, their PID, their environment and their stdin. The fakes are the ELF program of
//! tests/fake_sibling.rs, copied under the siblings' names, since x0ne runs nothing else.
//!
//! Every x0ne is started by the launcher (`LAUNCH`), with each signal at its default and
//! none blocked unless the test says otherwise: the tests do not depend on how `cargo test`
//! was started (nohup, `&`, a CI runner).
//!
//! A failure means that `x0ne` ran another program than the one of its own directory, gave
//! it other arguments, another environment or another signal state, ran one it should have
//! refused, or left a process of its own between the user and the program, or behind it.

use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant, SystemTime};

/// The commands x0ne hands to x0ne-engine with the whole command line (`argv[1..]`).
const ENGINE_COMMANDS: [&str; 8] = [
    "pull", "list", "ls", "catalog", "verify", "rm", "path", "cloud",
];
/// The siblings, in the order `x0ne --version` lists them.
const SIBLINGS: [&str; 4] = ["x0ne-engine", "x0ne-run", "x0ne-code", "x0ne-proxy"];
/// One command line per sibling. x0ne-proxy's is the one `proxy` hands on as it is: with any
/// other, x0ne adds what x0ne-proxy needs (the tests at the end of this file).
const CASES: [(&str, [&str; 2]); 4] = [
    ("x0ne-engine", ["pull", "m"]),
    ("x0ne-run", ["run", "m"]),
    ("x0ne-code", ["code", "m"]),
    ("x0ne-proxy", ["proxy", "--version"]),
];
/// What every fake prints after its name, on stdout.
const FAKE_VERSION: &str = "9.9.9-test";
/// The PATH every test gives x0ne, unless it says otherwise.
const PATH: &str = "/usr/bin:/bin";
/// What x0ne advises for a directory that chmod should not touch.
const MOVE: &str = "move x0ne and its programs to a directory only you can write";
/// The signals that end x0ne, which must end the probe of `x0ne --version` too.
const SIGHUP: i32 = 1;
const SIGINT: i32 = 2;
const SIGQUIT: i32 = 3;
const SIGTERM: i32 = 15;
const SIGUSR1: i32 = 10;
const SIGUSR2: i32 = 12;
const SIGPIPE: i32 = 13;
const SIGCHLD: i32 = 17;
const SIGCONT: i32 = 18;
const SIGSTOP: i32 = 19;
const SIGTSTP: i32 = 20;
/// The signal state of x0ne's caller where a test sets one: SIGHUP, which x0ne catches while
/// it probes, and SIGUSR1 ignored; SIGINT, which it catches too, and SIGUSR2 blocked.
const IGNORED: [i32; 2] = [SIGHUP, SIGUSR1];
const BLOCKED: [i32; 2] = [SIGINT, SIGUSR2];
/// argv[0] that makes the fake the launcher of every x0ne the tests start (fake_sibling.rs):
/// each signal at its default and none blocked, then those a test names ignored or blocked.
const LAUNCH: &str = "x0ne-test-launch";
/// e_machine of another processor than the tests': aarch64 (183) on x86_64, x86_64 (62) on
/// aarch64.
const OTHER_MACHINE: u16 = if cfg!(target_arch = "x86_64") {
    183
} else {
    62
};

// To signal x0ne as a terminal or a supervisor would, and to know whether the tests run as
// root. No pointer.
unsafe extern "C" {
    safe fn kill(pid: i32, signal: i32) -> i32;
    safe fn geteuid() -> u32;
}

/// Held while a test writes a file that a test will run, and while it starts a process. A
/// process forked by another test holds, until its exec, every descriptor open at that
/// moment: a file still open for writing in it cannot be run (ETXTBSY, "Text file busy").
static FILES: Mutex<()> = Mutex::new(());

fn files() -> MutexGuard<'static, ()> {
    FILES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The fake sibling, built by cargo next to this test binary (the test target `fake_sibling`):
/// the newest `fake_sibling-<hash>` of this profile's `deps`, which must be newer than its
/// source. `cargo test -p x0ne-cli --test front` alone does not build it.
fn fake_program() -> &'static Path {
    static FAKE: OnceLock<PathBuf> = OnceLock::new();
    FAKE.get_or_init(|| {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fake_sibling.rs");
        let written = fs::metadata(&source).and_then(|m| m.modified()).unwrap();
        let deps = std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let newest = fs::read_dir(&deps)
            .unwrap()
            .filter_map(|e| {
                let e = e.ok()?;
                let name = e.file_name().into_string().ok()?;
                let built = name.starts_with("fake_sibling-") && !name.contains('.');
                built.then(|| {
                    let at = e.metadata().and_then(|m| m.modified());
                    (at.unwrap_or(SystemTime::UNIX_EPOCH), e.path())
                })
            })
            .max();
        match newest {
            Some((built, path)) if built >= written => path,
            _ => panic!(
                "no fake_sibling-* in {} newer than {}: run `cargo test -p x0ne-cli`, \
                 which builds every test target",
                deps.display(),
                source.display()
            ),
        }
    })
}

fn chmod(path: &Path, mode: u32) {
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}

fn mkdir(path: &Path) -> PathBuf {
    fs::create_dir(path).unwrap();
    chmod(path, 0o755);
    path.to_path_buf()
}

/// `bytes` as the file `path`, mode 0755.
fn write_exe(path: &Path, bytes: &[u8]) -> PathBuf {
    {
        let _g = files();
        fs::write(path, bytes).unwrap();
    }
    chmod(path, 0o755);
    path.to_path_buf()
}

/// `from` copied to `to`, mode 0755.
fn copy_exe(from: &Path, to: &Path) -> PathBuf {
    {
        let _g = files();
        fs::copy(from, to).unwrap();
    }
    chmod(to, 0o755);
    to.to_path_buf()
}

/// `path` as x0ne names it in a message: Rust's Debug quoting, which is what the test checks.
#[allow(clippy::unnecessary_debug_formatting)]
fn q(path: &Path) -> String {
    format!("{path:?}")
}

/// The first 20 bytes of the fake: the ELF header of a program for this processor
/// (identification, type, machine).
fn native_header() -> Vec<u8> {
    let mut head = vec![0; 20];
    fs::File::open(fake_program())
        .unwrap()
        .read_exact(&mut head)
        .unwrap();
    head
}

/// The fake as `to`, mode 0755, its bytes at `at` replaced by `bytes`: an ELF header changed.
fn patched_fake(to: &Path, at: usize, bytes: &[u8]) -> PathBuf {
    let mut elf = fs::read(fake_program()).unwrap();
    elf[at..at + bytes.len()].copy_from_slice(bytes);
    let _ = fs::remove_file(to);
    write_exe(to, &elf)
}

/// A signal state, as /proc/<pid>/status shows it (bit n-1 for signal n), but signals 32
/// and 33 (`GLIBC_OWN`).
#[derive(PartialEq, Eq)]
struct Signals {
    blocked: u64,
    ignored: u64,
    caught: u64,
}

impl fmt::Debug for Signals {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "blocked {:#x}, ignored {:#x}, caught {:#x}",
            self.blocked, self.ignored, self.caught
        )
    }
}

impl Signals {
    /// From the SigBlk, SigIgn and SigCgt lines of `status`, signals 32 and 33 left out.
    fn parse(status: &str) -> Signals {
        let field = |key: &str| {
            status
                .lines()
                .find_map(|l| l.strip_prefix(key))
                .and_then(|v| u64::from_str_radix(v.trim(), 16).ok())
                .map(|mask| mask & !GLIBC_OWN)
                .unwrap_or_else(|| panic!("no {key} in {status:?}"))
        };
        Signals {
            blocked: field("SigBlk:"),
            ignored: field("SigIgn:"),
            caught: field("SigCgt:"),
        }
    }

    /// The state of the process `pid` now.
    fn of(pid: u32) -> Signals {
        Signals::parse(&fs::read_to_string(format!("/proc/{pid}/status")).unwrap())
    }
}

/// The bits of `signals` in a mask.
fn bits(signals: &[i32]) -> u64 {
    signals.iter().fold(0, |mask, &s| mask | 1 << (s - 1))
}

/// The number of read(2): 0 on x86_64, 63 on aarch64.
const SYS_READ: &str = if cfg!(target_arch = "x86_64") {
    "0"
} else {
    "63"
};

/// Whether the thread `tid` of `tasks` (/proc/<pid>/task) waits in read(2): the first field
/// of its `syscall` file, a number while it sleeps in a system call, "running" otherwise (a
/// thread not scheduled yet included). The file is read under ptrace's rules, which Yama may
/// narrow to a process's descendants (ptrace_scope 1): x0ne is this test's child, as the
/// launcher execs it.
fn waits_in_read(tasks: &str, tid: u32) -> bool {
    let path = format!("{tasks}/{tid}/syscall");
    let syscall = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    syscall.split_whitespace().next() == Some(SYS_READ)
}

/// Signals 32 and 33, glibc's own, which the tests leave out: neither the launcher nor x0ne can
/// set them through glibc (its signal() refuses them, its pthread_sigmask() never blocks them),
/// and its posix_spawn gives a child SIG_IGN for each one its parent handles. Measured in the
/// CI container: the test thread has 32 ignored and 33 caught; the fakes start with both
/// ignored.
const GLIBC_OWN: u64 = 0b11 << 31;

/// The signal state the launcher gives x0ne with `ignore` ignored and `block` blocked, which a
/// sibling or a probe must start with too: nothing caught, as no handler survives execve.
fn launched(ignore: &[i32], block: &[i32]) -> Signals {
    Signals {
        blocked: bits(block),
        ignored: bits(ignore),
        caught: 0,
    }
}

/// Whether the tests run as root, which can read any file: a test of a permission x0ne lacks
/// then proves nothing, and says so on stderr, past the test harness's capture.
fn skipped_as_root(test: &str) -> bool {
    let root = geteuid() == 0;
    if root {
        let _ = writeln!(
            std::io::stderr(),
            "{test}: skipped: the tests run as root (effective UID 0), \
             which reads a file of mode 0111"
        );
    }
    root
}

/// A program of the system, root's on this machine: the first of /usr/bin/true and /bin/true.
fn system_program() -> &'static Path {
    ["/usr/bin/true", "/bin/true"]
        .into_iter()
        .map(Path::new)
        .find(|p| p.is_file())
        .expect("no /usr/bin/true nor /bin/true")
}

/// The UID a user namespace shows for an account it does not map.
fn overflow_uid() -> String {
    fs::read_to_string("/proc/sys/kernel/overflowuid")
        .expect("/proc/sys/kernel/overflowuid")
        .trim()
        .to_string()
}

/// Whether the tests can stage a file of another account: in a user and mount namespace of
/// their own (`unshare -rm`), which maps their account alone, to root, every other account,
/// root's included, shows as the overflow UID, and a bind mount puts such a file in place.
/// Not as root (root's files would show as its own), nor where the namespace or the mount
/// is refused (a CI runner's AppArmor): the test is then skipped, said on stderr.
fn namespaced(test: &str) -> bool {
    static CAN: OnceLock<bool> = OnceLock::new();
    let can = *CAN.get_or_init(|| {
        let program = system_program();
        let mut c = Command::new("unshare");
        c.args(["-rm", "--", "mount", "--bind"])
            .arg(program)
            .arg(program)
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        geteuid() != 0 && run(c).status.success()
    });
    if !can {
        let _ = writeln!(
            std::io::stderr(),
            "{test}: skipped: no user and mount namespace here (unshare -rm), or run as root"
        );
    }
    can
}

/// How a fake was started.
struct Record {
    args: Vec<OsString>,
    pid: u32,
    environ: BTreeSet<Vec<u8>>,
    stdin: String,
}

/// An install directory with x0ne in it, in a temporary directory of its own.
struct Install {
    _tmp: tempfile::TempDir,
    /// The temporary directory, for other directories a test needs.
    root: PathBuf,
    /// The install directory: x0ne and its siblings.
    dir: PathBuf,
    /// Where the fakes write.
    records: PathBuf,
}

impl Install {
    /// x0ne and the three fake siblings, labelled "real".
    fn new() -> Install {
        let i = Install::bare();
        i.fakes();
        i
    }

    /// x0ne alone, in a directory `bin` of mode 0755.
    fn bare() -> Install {
        Install::bare_in(OsStr::new("bin"))
    }

    /// x0ne alone, in a directory of mode 0755 named `name`.
    fn bare_in(name: &OsStr) -> Install {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_path_buf();
        let dir = mkdir(&root.join(name));
        let records = mkdir(&root.join("records"));
        copy_exe(Path::new(env!("CARGO_BIN_EXE_x0ne")), &dir.join("x0ne"));
        Install {
            _tmp: tmp,
            root,
            dir,
            records,
        }
    }

    /// The three fake siblings in the install directory, labelled "real", answering.
    fn fakes(&self) {
        for name in SIBLINGS {
            self.fake(&self.dir, name, "real");
        }
    }

    /// A fake `name` in `dir`, which records under `label` and answers.
    fn fake(&self, dir: &Path, name: &str, label: &str) -> PathBuf {
        self.fake_acting(dir, name, label, "answer")
    }

    /// A fake `name` in `dir`, which records under `label` and does `act` (fake_sibling.rs).
    fn fake_acting(&self, dir: &Path, name: &str, label: &str, act: &str) -> PathBuf {
        let path = dir.join(name);
        let _ = fs::remove_file(&path);
        copy_exe(fake_program(), &path);
        let prefix = self.records.join(format!("{label}.{name}"));
        let mut conf = path.clone().into_os_string();
        conf.push(".fake");
        fs::write(conf, format!("record={}\nact={act}\n", prefix.display())).unwrap();
        path
    }

    fn x0ne(&self) -> PathBuf {
        self.dir.join("x0ne")
    }

    /// `program args`, started by the launcher with each signal at its default and none
    /// blocked, a known environment, stdin on /dev/null, in the temporary directory: a file
    /// handed to /bin/sh by mistake writes nothing in the source tree.
    fn command<S: AsRef<OsStr>>(&self, program: &Path, args: &[S]) -> Command {
        self.command_with(&[], &[], program, args)
    }

    /// `command`, the signals `ignore` ignored and `block` blocked.
    fn command_with<S: AsRef<OsStr>>(
        &self,
        ignore: &[i32],
        block: &[i32],
        program: &Path,
        args: &[S],
    ) -> Command {
        let mut c = Command::new(fake_program());
        c.arg0(LAUNCH)
            .args(ignore.iter().map(|s| format!("ignore={s}")))
            .args(block.iter().map(|s| format!("block={s}")))
            .arg("--")
            .arg(program)
            .args(args)
            .current_dir(&self.root)
            .env_clear()
            .env("PATH", PATH)
            .env("X0NE_FRONT_TEST", "from-the-test")
            .stdin(Stdio::null());
        if let Some(profile) = profile_file() {
            c.env("LLVM_PROFILE_FILE", profile);
        }
        c
    }

    fn run<S: AsRef<OsStr>>(&self, args: &[S]) -> Output {
        run(self.command(&self.x0ne(), args))
    }

    /// `program args` in a user and mount namespace of its own (`namespaced`), after each
    /// `(from, over)` is bind-mounted: `from` shows at `over`, owner included. The environment
    /// and directory of `command`; no launcher, the signal state does not matter here.
    fn in_namespace(&self, mounts: &[(&Path, &Path)], program: &Path, args: &[&str]) -> Command {
        let mut script = String::from("set -e");
        for k in 0..mounts.len() {
            script.push_str(&format!(
                "; mount --bind \"${}\" \"${}\"",
                2 * k + 1,
                2 * k + 2
            ));
        }
        script.push_str(&format!("; shift {}; exec \"$@\"", 2 * mounts.len()));
        let mut c = Command::new("unshare");
        c.args(["-rm", "--", "sh", "-c", &script, "sh"]);
        for (from, over) in mounts {
            c.arg(from).arg(over);
        }
        c.arg(program)
            .args(args)
            .current_dir(&self.root)
            .env_clear()
            .env("PATH", PATH)
            .env("X0NE_FRONT_TEST", "from-the-test")
            .stdin(Stdio::null());
        if let Some(profile) = profile_file() {
            c.env("LLVM_PROFILE_FILE", profile);
        }
        c
    }

    /// The fakes that ran, as "<label>.<name>".
    fn ran(&self) -> BTreeSet<String> {
        fs::read_dir(&self.records)
            .unwrap()
            .filter_map(|e| {
                let name = e.unwrap().file_name().to_string_lossy().into_owned();
                name.strip_suffix(".pid").map(str::to_string)
            })
            .collect()
    }

    /// Forgets what the fakes recorded.
    fn clear(&self) {
        for e in fs::read_dir(&self.records).unwrap() {
            fs::remove_file(e.unwrap().path()).unwrap();
        }
    }

    /// The signal state the fake `name` labelled `label` started with; it must have run.
    fn signals(&self, label: &str, name: &str) -> Signals {
        let p = self.records.join(format!("{label}.{name}.signals"));
        Signals::parse(&fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
    }

    /// What the fake `name` labelled `label` recorded; it must have run.
    fn record(&self, label: &str, name: &str) -> Record {
        let read = |ext: &str| {
            let p = self.records.join(format!("{label}.{name}.{ext}"));
            fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        };
        let mut args: Vec<OsString> = read("args")
            .split(|&b| b == b'\n')
            .map(|a| OsString::from_vec(a.to_vec()))
            .collect();
        args.pop(); // after the last newline
        let environ = read("environ")
            .split(|&b| b == 0)
            .filter(|e| !e.is_empty())
            .map(<[u8]>::to_vec)
            .collect();
        Record {
            args,
            pid: String::from_utf8(read("pid"))
                .unwrap()
                .trim()
                .parse()
                .unwrap(),
            environ,
            stdin: String::from_utf8(read("stdin")).unwrap().trim().to_string(),
        }
    }
}

/// Starts `c` under the lock (see FILES).
fn spawn(c: &mut Command) -> Child {
    let _g = files();
    c.spawn().unwrap()
}

/// The PID the fake `name` labelled `label` records when it starts, waited for up to 4 s.
fn started(i: &Install, label: &str, name: &str) -> String {
    let at = i.records.join(format!("{label}.{name}.pid"));
    let t0 = Instant::now();
    loop {
        if let Some(pid) = fs::read_to_string(&at).ok().filter(|s| s.ends_with('\n')) {
            return pid.trim().to_string();
        }
        assert!(
            t0.elapsed() < Duration::from_secs(4),
            "{name} did not start"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Starts `c` (under the lock: see FILES) and waits for it, stdout and stderr captured.
fn run(mut c: Command) -> Output {
    c.stdout(Stdio::piped()).stderr(Stdio::piped());
    let child = {
        let _g = files();
        c.spawn().unwrap()
    };
    child.wait_with_output().unwrap()
}

/// `run`, but `c` is killed if it has not exited within `limit`: then Err, what it printed.
fn run_within(mut c: Command, limit: Duration) -> Result<Output, Output> {
    c.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = {
        let _g = files();
        c.spawn().unwrap()
    };
    let t0 = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if t0.elapsed() > limit {
            let _ = child.kill();
            return Err(child.wait_with_output().unwrap());
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(child.wait_with_output().unwrap())
}

fn os(args: &[&str]) -> Vec<OsString> {
    args.iter().map(OsString::from).collect()
}

fn set<const N: usize>(items: [&str; N]) -> BTreeSet<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn code(out: &Output) -> i32 {
    out.status
        .code()
        .unwrap_or_else(|| panic!("killed: {:?}, stderr {}", out.status, stderr(out)))
}

/// Exit 0, nothing on stderr.
fn assert_ok(out: &Output, what: &str) {
    assert_eq!(code(out), 0, "{what}: stderr {}", stderr(out));
    assert_eq!(stderr(out), "", "{what}");
}

/// A refusal: exit `want`, nothing on stdout, one line on stderr that holds each of `holds`.
fn assert_refused(out: &Output, want: i32, holds: &[&str], what: &str) {
    let err = stderr(out);
    assert_eq!(code(out), want, "{what}: stderr {err}");
    assert_eq!(stdout(out), "", "{what}");
    assert_eq!(err.lines().count(), 1, "{what}: not one line: {err}");
    assert!(err.starts_with("x0ne: "), "{what}: {err}");
    for h in holds {
        assert!(err.contains(h), "{what}: {err:?} does not hold {h:?}");
    }
}

/// Whether the process `pid` still runs a program whose command line holds `what`: not
/// gone, not a zombie.
fn runs(pid: &str, what: &str) -> bool {
    let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return false;
    };
    let zombie = stat
        .rsplit_once(") ")
        .is_some_and(|(_, rest)| rest.starts_with('Z'));
    let cmdline = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    !zombie && String::from_utf8_lossy(&cmdline).contains(what)
}

/// Whether `pid` still runs `what` after up to 2 s: a SIGKILL takes effect when the process
/// is next scheduled.
fn still_runs(pid: &str, what: &str) -> bool {
    let t0 = Instant::now();
    while runs(pid, what) {
        if t0.elapsed() > Duration::from_secs(2) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

/// The PIDs of the processes whose program is a file of `dir`.
fn running_from(dir: &Path) -> Vec<String> {
    fs::read_dir("/proc")
        .unwrap()
        .filter_map(|e| {
            let e = e.ok()?;
            let pid = e.file_name().into_string().ok()?;
            pid.parse::<u32>().ok()?;
            let exe = fs::read_link(e.path().join("exe")).ok()?;
            exe.starts_with(dir).then_some(pid)
        })
        .collect()
}

// 1. Each of the 8 commands of the engine runs x0ne-engine with argv[1..], exactly.
#[test]
fn each_engine_command_runs_x0ne_engine_with_the_whole_command_line() {
    let i = Install::new();
    for cmd in ENGINE_COMMANDS {
        i.clear();
        let args = [cmd, "a", "--b", "c d", ""];
        let out = i.run(&args);
        assert_ok(&out, cmd);
        assert_eq!(i.ran(), set(["real.x0ne-engine"]), "{cmd}");
        assert_eq!(i.record("real", "x0ne-engine").args, os(&args), "{cmd}");
        // The sibling's stdout is x0ne's.
        assert_eq!(
            stdout(&out),
            format!("x0ne-engine {FAKE_VERSION}\n"),
            "{cmd}"
        );
    }
}

// 2. `run` and `code` run their sibling with argv[2..].
#[test]
fn run_and_code_run_their_sibling_with_what_follows_them() {
    let cases: [(&[&str], &str, &[&str]); 6] = [
        (&["run", "a", "b"], "x0ne-run", &["a", "b"]),
        (&["code", "a"], "x0ne-code", &["a"]),
        (&["run"], "x0ne-run", &[]),
        (&["code"], "x0ne-code", &[]),
        // A command name after `run` is an argument of x0ne-run.
        (&["run", "pull", "--help"], "x0ne-run", &["pull", "--help"]),
        (&["code", "--version"], "x0ne-code", &["--version"]),
    ];
    let i = Install::new();
    for (args, name, want) in cases {
        i.clear();
        let out = i.run(args);
        assert_ok(&out, &format!("{args:?}"));
        assert_eq!(i.ran(), set([&*format!("real.{name}")]), "{args:?}");
        assert_eq!(i.record("real", name).args, os(want), "{args:?}");
    }
}

// 3. The sibling has the PID of the process the test started: an exec, not a fork.
#[test]
fn the_sibling_takes_over_the_process_of_x0ne() {
    let i = Install::new();
    for (name, args) in CASES {
        let mut c = i.command(&i.x0ne(), &args);
        c.stdout(Stdio::piped()).stderr(Stdio::piped());
        let child = {
            let _g = files();
            c.spawn().unwrap()
        };
        let pid = child.id();
        let out = child.wait_with_output().unwrap();
        assert_ok(&out, name);
        assert_eq!(i.record("real", name).pid, pid, "{name}");
    }
}

// 3 bis. With an exec, the sibling's exit code is x0ne's, whatever it is.
#[test]
fn the_exit_code_of_the_sibling_is_the_exit_code_of_x0ne() {
    let i = Install::bare();
    for name in SIBLINGS {
        i.fake_acting(&i.dir, name, "real", "exit:42");
    }
    for (name, args) in CASES {
        let out = i.run(&args);
        assert_eq!(code(&out), 42, "{name}");
        assert_eq!(stderr(&out), "its own words\n", "{name}");
    }
}

// 4. The environment reaches the sibling unchanged: the same entries, a value that is not
// UTF-8 and an empty one included, and none added.
#[test]
fn the_environment_reaches_the_sibling_unchanged() {
    let i = Install::new();
    for (name, args) in CASES {
        let mut c = i.command(&i.x0ne(), &args);
        c.env("X0NE_ODD", OsStr::from_bytes(b"caf\xe9 \x01"))
            .env("X0NE_EMPTY", "");
        let out = run(c);
        assert_ok(&out, name);
        let mut want: BTreeSet<Vec<u8>> = [
            &b"PATH=/usr/bin:/bin"[..],
            b"X0NE_FRONT_TEST=from-the-test",
            b"X0NE_ODD=caf\xe9 \x01",
            b"X0NE_EMPTY=",
        ]
        .iter()
        .map(|e| e.to_vec())
        .collect();
        if let Some(profile) = profile_file() {
            want.insert([&b"LLVM_PROFILE_FILE="[..], profile.as_bytes()].concat());
        }
        let mut environ = i.record("real", name).environ;
        if instrumented(&i.x0ne()) {
            environ.remove(PROFILE_RT_ENTRY);
        }
        assert_eq!(environ, want, "{name}");
    }
}

/// Where a coverage build writes its profiles, when the tests run under one: the one variable
/// of the test's own environment that every x0ne they start gets too. Without it, x0ne's
/// profiles land in the temporary directory of the test, removed after it, and the coverage of
/// the crate counts its unit tests alone.
fn profile_file() -> Option<OsString> {
    std::env::var_os("LLVM_PROFILE_FILE")
}

/// The entry LLVM's profile runtime adds to the environment of a program built with
/// `-C instrument-coverage` when it starts (compiler-rt, lib/profile/InstrProfilingFile.c,
/// truncateCurrentFile): the runtime's, not x0ne's, so test 4 leaves it out of a measured
/// build, and of that build only.
const PROFILE_RT_ENTRY: &[u8] = b"__LLVM_PROFILE_RT_INIT_ONCE=__LLVM_PROFILE_RT_INIT_ONCE";

/// Whether `program` carries LLVM's profile runtime: the name of that entry is in its file.
fn instrumented(program: &Path) -> bool {
    let name = &PROFILE_RT_ENTRY[..PROFILE_RT_ENTRY.iter().position(|&b| b == b'=').unwrap()];
    fs::read(program)
        .unwrap()
        .windows(name.len())
        .any(|w| w == name)
}

// 5. A fake x0ne-engine, x0ne-run or x0ne-code earlier in PATH is never run.
#[test]
fn a_sibling_earlier_in_path_is_never_run() {
    let i = Install::new();
    let path_dir = mkdir(&i.root.join("path"));
    for name in SIBLINGS {
        i.fake(&path_dir, name, "path");
    }
    for (name, args) in CASES {
        let mut c = i.command(&i.x0ne(), &args);
        c.env("PATH", format!("{}:{PATH}", path_dir.display()));
        assert_ok(&run(c), name);
    }
    assert_eq!(
        i.ran(),
        set([
            "real.x0ne-engine",
            "real.x0ne-run",
            "real.x0ne-code",
            "real.x0ne-proxy"
        ])
    );
}

// 6. A symbolic link to x0ne, in a directory with fakes of its own: only the siblings of
// x0ne's real directory run, whether the link is run by its path or by its name through PATH.
#[test]
fn a_symbolic_link_to_x0ne_runs_the_siblings_of_its_real_directory() {
    let i = Install::new();
    let other = mkdir(&i.root.join("other"));
    symlink(i.x0ne(), other.join("x0ne")).unwrap();
    for name in SIBLINGS {
        i.fake(&other, name, "link");
    }
    for (name, args) in CASES {
        assert_ok(&run(i.command(&other.join("x0ne"), &args)), name);
        // By name, as a shell finds it: argv[0] is then "x0ne" alone.
        let mut c = i.command(Path::new("x0ne"), &args);
        c.env("PATH", format!("{}:{PATH}", other.display()));
        assert_ok(&run(c), name);
    }
    assert_eq!(
        i.ran(),
        set([
            "real.x0ne-engine",
            "real.x0ne-run",
            "real.x0ne-code",
            "real.x0ne-proxy"
        ])
    );
}

/// x0ne as install.sh lays it out: its file in `home/.local/lib/x0ne/v9`, with `x0ne-engine`
/// and no other sibling, and a link to it in `home/.local/bin`, returned.
fn user_install() -> (Install, PathBuf) {
    user_install_at(&[".local", "lib", "x0ne", "v9"])
}

/// `user_install`, x0ne's file in the directory `home/<below>`.
fn user_install_at(below: &[&str]) -> (Install, PathBuf) {
    let mut i = Install::bare();
    let home = mkdir(&i.root.join("home"));
    let bin = mkdir(&mkdir(&home.join(".local")).join("bin"));
    let mut dir = home;
    for name in below {
        dir = dir.join(name);
        if !dir.exists() {
            mkdir(&dir);
        }
    }
    copy_exe(&i.x0ne(), &dir.join("x0ne"));
    i.dir = dir;
    i.fake(&i.dir, "x0ne-engine", "real");
    symlink(i.x0ne(), bin.join("x0ne")).unwrap();
    (i, bin)
}

// 6a. x0ne Harness installs x0ne-code in ~/.local/bin, where install.sh puts the link to
// x0ne: found there when x0ne's own directory has none. The place comes from x0ne's own
// file: $PATH and $HOME, set here to directories with fakes of their own, choose nothing.
#[test]
fn x0ne_code_of_the_users_bin_runs_when_x0ne_s_directory_has_none() {
    let (i, bin) = user_install();
    i.fake(&bin, "x0ne-code", "bin");
    let path_dir = mkdir(&i.root.join("path"));
    i.fake(&path_dir, "x0ne-code", "path");
    let other = mkdir(&i.root.join("other"));
    let other_bin = mkdir(&mkdir(&other.join(".local")).join("bin"));
    i.fake(&other_bin, "x0ne-code", "home");
    for x0ne in [i.x0ne(), bin.join("x0ne")] {
        i.clear();
        let mut c = i.command(&x0ne, &["code", "m", "--flag"]);
        c.env("PATH", format!("{}:{PATH}", path_dir.display()))
            .env("HOME", &other);
        assert_ok(&run(c), "x0ne code");
        assert_eq!(i.ran(), set(["bin.x0ne-code"]));
        assert_eq!(i.record("bin", "x0ne-code").args, os(&["m", "--flag"]));
    }
    let lines = version_lines(&i);
    assert_eq!(lines[3], format!("x0ne-code {FAKE_VERSION}"), "{lines:?}");
}

// 6b. x0ne-code alone: another program of x0ne's in ~/.local/bin is not run.
#[test]
fn no_other_sibling_is_looked_for_in_the_users_bin() {
    let (i, bin) = user_install();
    fs::remove_file(i.dir.join("x0ne-engine")).unwrap();
    for name in ["x0ne-engine", "x0ne-run", "x0ne-proxy"] {
        i.fake(&bin, name, "bin");
    }
    for (name, args) in [
        ("x0ne-engine", ["pull", "m"]),
        ("x0ne-run", ["run", "m"]),
        ("x0ne-proxy", ["proxy", "--version"]),
        ("x0ne-proxy", ["chat", "--version"]),
    ] {
        let own = q(&i.dir.join(name));
        assert_refused(&i.run(&args), 127, &[&own], name);
    }
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

// 6c. x0ne's own directory comes first, and one refused there is refused: the other place
// does not make up for it.
#[test]
fn x0ne_code_of_x0ne_s_own_directory_comes_first() {
    let (i, bin) = user_install();
    i.fake(&bin, "x0ne-code", "bin");
    let own = i.fake(&i.dir, "x0ne-code", "real");
    assert_ok(&i.run(&["code"]), "both");
    assert_eq!(i.ran(), set(["real.x0ne-code"]));
    i.clear();
    chmod(&own, 0o775);
    assert_refused(&i.run(&["code"]), 126, &[&q(&own)], "its own, writable");
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

// 6d. The checks of x0ne's own directory hold for ~/.local/bin and what is there.
#[test]
fn x0ne_code_of_the_users_bin_passes_the_same_checks() {
    let (i, bin) = user_install();
    let code = i.fake(&bin, "x0ne-code", "bin");
    let refused = |holds: &str, what: &str| {
        assert_refused(&i.run(&["code"]), 126, &[&q(&code), holds], what);
        assert!(i.ran().is_empty(), "{what}: {:?}", i.ran());
    };
    chmod(&code, 0o775);
    refused("group or others can write to it", "writable");
    chmod(&code, 0o755);
    chmod(&bin, 0o775);
    refused("group or others can write to", "in a writable directory");
    chmod(&bin, 0o755);
    fs::remove_file(&code).unwrap();
    let elsewhere = mkdir(&i.root.join("elsewhere"));
    symlink(i.fake(&elsewhere, "x0ne-code", "target"), &code).unwrap();
    refused("symbolic link", "a link");
    fs::remove_file(&code).unwrap();
    fs::hard_link(i.x0ne(), &code).unwrap();
    refused("x0ne's own file", "x0ne itself");
    fs::remove_file(&code).unwrap();
    write_exe(&code, b"#!/bin/sh\nexit 0\n");
    refused("a script", "a script");
}

// 6e. Another layout has no second place: only a directory of ~/.local/lib/x0ne has one.
#[test]
fn x0ne_elsewhere_looks_in_no_other_directory() {
    for below in [
        &["x0ne"][..],
        &[".local", "lib", "x0ne"],
        &[".local", "lib", "other", "v9"],
        &[".local", "share", "x0ne", "v9"],
        &[".local", "lib", "x0ne", "v9", "bin"],
    ] {
        let (i, bin) = user_install_at(below);
        i.fake(&bin, "x0ne-code", "bin");
        let own = q(&i.dir.join("x0ne-code"));
        assert_refused(&i.run(&["code"]), 127, &[&own], &below.join("/"));
        assert!(i.ran().is_empty(), "{below:?}: {:?}", i.ran());
    }
}

// 6f. In neither place: the sentence names ~/.local/bin, which outlives a version of x0ne,
// whether or not that directory is there.
#[test]
fn x0ne_code_in_neither_place_is_named_in_the_users_bin() {
    let (i, bin) = user_install();
    let named = q(&bin.join("x0ne-code"));
    assert_refused(&i.run(&["code"]), 127, &[&named], "no x0ne-code");
    fs::remove_file(bin.join("x0ne")).unwrap();
    fs::remove_dir(&bin).unwrap();
    assert_refused(&i.run(&["code"]), 127, &[&named], "no ~/.local/bin");
    assert_eq!(version_lines(&i)[3], "x0ne-code: not installed");
}

// 7. A sibling that group or others can write is refused, and nothing runs.
#[test]
fn a_sibling_writable_by_group_or_others_is_refused() {
    let i = Install::new();
    for mode in [0o775, 0o757, 0o777, 0o4757] {
        for (name, args) in CASES {
            let path = i.dir.join(name);
            chmod(&path, mode);
            let what = format!("{name} {mode:o}");
            let advice = format!("run chmod go-w '{}'", path.display());
            assert_refused(&i.run(&args), 126, &[&q(&path), &advice], &what);
            assert!(i.ran().is_empty(), "{what}: {:?}", i.ran());
            chmod(&path, 0o755);
        }
    }
}

// 7. The directory of x0ne and its siblings, writable by group or others: refused, nothing
// runs. chmod is the advice for the user's own directory; for a sticky one, as /tmp is, it
// is to move.
#[test]
fn a_directory_writable_by_group_or_others_is_refused() {
    let i = Install::new();
    let advice = format!("run chmod go-w '{}'", i.dir.display());
    for (mode, advice) in [
        (0o775, &*advice),
        (0o757, &*advice),
        (0o777, &*advice),
        (0o1777, MOVE),
    ] {
        for (name, args) in CASES {
            chmod(&i.dir, mode);
            let what = format!("{name} {mode:o}");
            let out = i.run(&args);
            chmod(&i.dir, 0o755);
            assert_refused(&out, 126, &[&q(&i.dir), advice], &what);
            if advice == MOVE {
                assert!(!stderr(&out).contains("chmod"), "{what}: {}", stderr(&out));
            }
            assert!(i.ran().is_empty(), "{what}: {:?}", i.ran());
        }
    }
}

// 7. A sibling, or its directory, that belongs to an account other than the user's and
// root's: refused, by a command and by --version, nothing run. A group member who planted a
// program in a directory group could write, before its owner took that right back, owns it.
// Staged in a namespace (`namespaced`): a program of the system bind-mounted over a sibling;
// x0ne bind-mounted over a program of the system, whose directory holds its siblings.
#[test]
fn a_sibling_or_a_directory_of_another_account_is_refused() {
    if !namespaced("a_sibling_or_a_directory_of_another_account_is_refused") {
        return;
    }
    let i = Install::new();
    let other = format!("belongs to UID {}, neither you nor root", overflow_uid());
    for (name, args) in CASES {
        let path = i.dir.join(name);
        let out = run(i.in_namespace(&[(system_program(), &path)], &i.x0ne(), &args));
        let advice = "remove it and install the program yourself";
        assert_refused(
            &out,
            126,
            &[&q(&path), &format!("it {other}"), advice],
            name,
        );
        assert!(i.ran().is_empty(), "{name}: {:?}", i.ran());
    }
    let run_path = i.dir.join("x0ne-run");
    let out = run(i.in_namespace(&[(system_program(), &run_path)], &i.x0ne(), &["--version"]));
    assert_ok(&out, "--version");
    let text = stdout(&out);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
    assert_eq!(lines[1], format!("x0ne-engine {FAKE_VERSION}"));
    assert!(
        lines[2].starts_with(&format!("x0ne-run: refused (it {other};")),
        "{lines:?}"
    );
    assert_eq!(lines[3], format!("x0ne-code {FAKE_VERSION}"));
    assert_eq!(
        i.ran(),
        set(["real.x0ne-engine", "real.x0ne-code", "real.x0ne-proxy"])
    );

    // x0ne in a directory of the system: the directory of its siblings is another account's.
    let program = system_program();
    let sys_dir = program.parent().unwrap();
    let what = format!("x0ne as {}", program.display());
    let out = run(i.in_namespace(&[(&i.x0ne(), program)], program, &["list"]));
    let engine = q(&sys_dir.join("x0ne-engine"));
    let owner = format!("{} {other}", q(sys_dir));
    assert_refused(&out, 126, &[&engine, &owner, MOVE], &what);
    let out = run(i.in_namespace(&[(&i.x0ne(), program)], program, &["--version"]));
    assert_ok(&out, &what);
    let text = stdout(&out);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{what}: {lines:?}");
    for (n, line) in SIBLINGS.iter().zip(&lines[1..]) {
        assert!(
            line.starts_with(&format!("{n}: refused ({owner};")),
            "{what}: {lines:?}"
        );
    }
}

// 7. A sibling that is a symbolic link (even to a file that would pass), or a directory:
// refused, nothing runs.
#[test]
fn a_sibling_that_is_a_symbolic_link_or_a_directory_is_refused() {
    let i = Install::new();
    let elsewhere = mkdir(&i.root.join("elsewhere"));
    for (name, args) in CASES {
        let target = i.fake(&elsewhere, name, "target");
        let path = i.dir.join(name);
        fs::remove_file(&path).unwrap();
        symlink(&target, &path).unwrap();
        assert_refused(&i.run(&args), 126, &[&q(&path), "symbolic link"], name);
        assert!(i.ran().is_empty(), "{name}: {:?}", i.ran());

        fs::remove_file(&path).unwrap();
        mkdir(&path);
        assert_refused(&i.run(&args), 126, &[&q(&path), "directory"], name);
        assert!(i.ran().is_empty(), "{name}: {:?}", i.ran());
        fs::remove_dir(&path).unwrap();
        i.fake(&i.dir, name, "real");
    }
}

// A sibling that is not an ELF program is refused and never run: a script, whose
// interpreter (`#!/usr/bin/env X`) would be found where x0ne does not look, a file with no
// `#!`, which glibc's execvp would hand to /bin/sh, and the ELF magic with no ELF header after
// it. The same before a --version probe.
#[test]
fn a_sibling_that_is_not_an_elf_program_is_refused_and_never_run() {
    let i = Install::new();
    let ran = i.records.join("not-elf.ran");
    let touch = format!("touch '{}'\n", ran.display());
    for (text, kind) in [
        (format!("#!/bin/sh\n{touch}"), "a script"),
        (touch.clone(), "no #!"),
        (format!("\x7fELF\n{touch}"), "the ELF magic alone"),
    ] {
        for (name, args) in CASES {
            let path = write_exe(&i.dir.join(name), text.as_bytes());
            let what = format!("{name}, {kind}");
            assert_refused(
                &i.run(&args),
                126,
                &[&q(&path), "not an ELF program"],
                &what,
            );
            assert!(!ran.exists(), "{what}: it ran");
        }
        let lines = version_lines(&i);
        assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{kind}: {lines:?}");
        for (n, line) in SIBLINGS.iter().zip(&lines[1..]) {
            assert!(
                line.starts_with(&format!("{n}: refused (")) && line.contains("not an ELF program"),
                "{kind}: {lines:?}"
            );
        }
        assert!(!ran.exists(), "{kind}: it ran under --version");
    }
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

// A sibling the system cannot execute (no x bit): 126, the path named.
#[test]
fn a_sibling_that_cannot_be_executed_exits_126() {
    let i = Install::new();
    for (name, args) in CASES {
        let path = i.dir.join(name);
        chmod(&path, 0o644);
        assert_refused(&i.run(&args), 126, &[&q(&path)], name);
        assert!(i.ran().is_empty(), "{name}: {:?}", i.ran());
        chmod(&path, 0o755);
    }
}

// 8. A missing sibling: 127, one sentence that names it and its path; a fake of the same
// name in PATH is not run instead.
#[test]
fn a_missing_sibling_exits_127_with_one_sentence_that_names_it() {
    let i = Install::new();
    let path_dir = mkdir(&i.root.join("path"));
    for name in SIBLINGS {
        i.fake(&path_dir, name, "path");
    }
    for (name, args) in CASES {
        let path = i.dir.join(name);
        fs::remove_file(&path).unwrap();
        let mut c = i.command(&i.x0ne(), &args);
        c.env("PATH", format!("{}:{PATH}", path_dir.display()));
        assert_refused(&run(c), 127, &[name, &q(&path)], name);
        assert!(i.ran().is_empty(), "{name}: {:?}", i.ran());
        i.fake(&i.dir, name, "real");
    }
}

// 9. An unknown command: 2, nothing runs, the command not printed (9b). No command: 2, the
// list on stderr.
#[test]
fn an_unknown_command_or_none_exits_2_and_runs_nothing() {
    let i = Install::new();
    for cmd in [
        "foo",
        "--foo",
        "start",
        "serve",
        "version",
        "-V",
        "help",
        "",
        "RUN",
        "pull2",
        " pull",
        "-",
        // The siblings' own names, and paths: no command names a program.
        "x0ne-engine",
        "x0ne-run",
        "x0ne-code",
        "x0ne-proxy",
        "../x0ne-run",
        "/bin/sh",
    ] {
        let out = i.run(&[cmd, "x"]);
        if cmd == "--foo" {
            assert_refused(&out, 2, &["\"--foo\"", "x0ne --help"], cmd);
        } else {
            let not_printed = "(not printed: not a --flag, it may be a secret)";
            assert_refused(&out, 2, &[not_printed, "x0ne --help"], cmd);
            assert!(!stderr(&out).contains(&format!("{cmd:?}")), "{cmd}");
        }
    }
    let out = i.run(&[OsStr::from_bytes(b"pu\xffll")]);
    assert_refused(&out, 2, &["(not printed: not a --flag"], "not UTF-8");

    let none = i.run::<&str>(&[]);
    assert_eq!(code(&none), 2);
    assert_eq!(stdout(&none), "");
    let help = i.run(&["--help"]);
    assert_eq!(
        stderr(&none),
        stdout(&help),
        "no command: the list of --help, on stderr"
    );
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

// 9b. An unknown command is not printed, as every program of the Engine treats an unknown
// argument: it may be a secret typed in the wrong place. A --flag is named, a --flag=value by
// its name only; anything else, a flag name longer than 32 characters or one that is not
// UTF-8 too, is not printed at all.
#[test]
fn an_unknown_command_is_named_only_if_it_is_a_flag() {
    let i = Install::new();
    // A stand-in for a key typed in the wrong place, built here: no key-shaped text in the source.
    let secret = format!("sk-{}", "0123456789abcdef".repeat(2));
    let not_printed = "(not printed: not a --flag, it may be a secret)";
    let cases: [(Vec<u8>, &str); 7] = [
        (secret.clone().into_bytes(), not_printed),
        (
            format!("--token={secret}").into(),
            "\"--token=\" (value not printed)",
        ),
        (format!("--{secret}").into(), not_printed),
        (format!("-{secret}").into(), not_printed),
        (format!("--Token={secret}").into(), not_printed),
        (format!("--to\u{202e}ken={secret}").into(), not_printed),
        ("--foo-2".into(), "\"--foo-2\""),
    ];
    for (arg, shown) in cases {
        let what = String::from_utf8_lossy(&arg).into_owned();
        let out = i.run(&[OsStr::from_bytes(&arg)]);
        assert_refused(&out, 2, &[shown, "x0ne --help"], &what);
        assert!(
            !stderr(&out).contains("0123456789"),
            "{what}: {}",
            stderr(&out)
        );
    }
    let out = i.run(&[OsStr::from_bytes(b"--fo\xffo=0123456789")]);
    assert_refused(&out, 2, &[not_printed], "not UTF-8");
    assert!(!stderr(&out).contains("0123456789"), "{}", stderr(&out));
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

// 10. --help and -h: 0, the 12 commands listed, one per line.
#[test]
fn help_lists_the_twelve_commands() {
    let i = Install::new();
    for flag in ["--help", "-h"] {
        let out = i.run(&[flag]);
        assert_ok(&out, flag);
        let text = stdout(&out);
        for cmd in ENGINE_COMMANDS
            .iter()
            .chain(&["run", "code", "chat", "proxy"])
        {
            assert!(
                text.lines()
                    .any(|l| l.split_whitespace().next() == Some(*cmd)),
                "{flag}: {cmd} is not listed:\n{text}"
            );
        }
    }
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

/// The lines of `x0ne --version`, after its exit code 0 and an empty stderr were checked.
fn version_lines(i: &Install) -> Vec<String> {
    let out = i.run(&["--version"]);
    assert_ok(&out, "--version");
    stdout(&out).lines().map(str::to_string).collect()
}

/// `x0ne <version of the workspace>`, with the commit when the build was given one.
fn assert_x0ne_line(line: &str) {
    let want = format!("x0ne {}", env!("CARGO_PKG_VERSION"));
    assert!(
        line == want || line.starts_with(&format!("{want} (git ")),
        "{line:?} is not {want:?}"
    );
}

// 11. --version: x0ne's line, then one line per sibling, `not installed` for a missing one.
#[test]
fn version_names_x0ne_then_each_sibling() {
    let i = Install::new();
    fs::remove_file(i.dir.join("x0ne-code")).unwrap();
    let lines = version_lines(&i);
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
    assert_x0ne_line(&lines[0]);
    assert_eq!(lines[1], format!("x0ne-engine {FAKE_VERSION}"));
    assert_eq!(lines[2], format!("x0ne-run {FAKE_VERSION}"));
    assert_eq!(lines[3], "x0ne-code: not installed");
    assert_eq!(lines[4], format!("x0ne-proxy {FAKE_VERSION}"));
}

// 11 and 8. --version of x0ne alone: each sibling `not installed`, and none of the fakes
// of PATH is run instead.
#[test]
fn version_of_x0ne_alone_runs_nothing_from_path() {
    let i = Install::bare();
    let path_dir = mkdir(&i.root.join("path"));
    for name in SIBLINGS {
        i.fake(&path_dir, name, "path");
    }
    let mut c = i.command(&i.x0ne(), &["--version"]);
    c.env("PATH", format!("{}:{PATH}", path_dir.display()));
    let out = run(c);
    assert_ok(&out, "--version");
    let text = stdout(&out);
    let lines: Vec<&str> = text.lines().collect();
    assert_x0ne_line(lines[0]);
    assert_eq!(
        lines[1..],
        SIBLINGS.map(|n| format!("{n}: not installed")),
        "{lines:?}"
    );
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

// 11. --version runs each sibling with "--version" alone, whatever follows on x0ne's command
// line, with stdin on /dev/null, not x0ne's, and with X0NE_VERSION_PROBE=1 added to its
// environment, by which an x0ne installed under a sibling's name answers with its own line
// and runs nothing; the exec of a command adds nothing (test 4).
#[test]
fn version_runs_each_sibling_with_one_argument_and_no_stdin() {
    let i = Install::new();
    let mut c = i.command(&i.x0ne(), &["--version", "extra", "--help"]);
    c.stdin(Stdio::piped());
    let out = run(c);
    assert_ok(&out, "--version");
    for name in SIBLINGS {
        let r = i.record("real", name);
        assert_eq!(r.args, os(&["--version"]), "{name}");
        assert_eq!(r.stdin, "/dev/null", "{name}");
        assert!(
            r.environ.contains(&b"X0NE_VERSION_PROBE=1"[..]),
            "{name}: no X0NE_VERSION_PROBE=1"
        );
    }
}

// 11. --version holds each sibling to the checks a command does: a refused one is named with
// its reason and never run.
#[test]
fn version_never_runs_a_sibling_it_would_refuse() {
    let i = Install::new();
    chmod(&i.dir.join("x0ne-run"), 0o775);
    let elsewhere = mkdir(&i.root.join("elsewhere"));
    let target = i.fake(&elsewhere, "x0ne-code", "target");
    fs::remove_file(i.dir.join("x0ne-code")).unwrap();
    symlink(&target, i.dir.join("x0ne-code")).unwrap();
    let lines = version_lines(&i);
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
    assert_eq!(lines[1], format!("x0ne-engine {FAKE_VERSION}"));
    let run_path = i.dir.join("x0ne-run").display().to_string();
    assert!(
        lines[2].starts_with("x0ne-run: refused (")
            && lines[2].contains(&format!("chmod go-w '{run_path}'")),
        "{lines:?}"
    );
    assert!(
        lines[3].starts_with("x0ne-code: refused (") && lines[3].contains("symbolic link"),
        "{lines:?}"
    );
    assert_eq!(lines[4], format!("x0ne-proxy {FAKE_VERSION}"));
    assert_eq!(i.ran(), set(["real.x0ne-engine", "real.x0ne-proxy"]));

    // A directory that group or others can write: every sibling refused, none run.
    let i = Install::new();
    chmod(&i.dir, 0o775);
    let lines = version_lines(&i);
    assert_x0ne_line(&lines[0]);
    for (n, line) in SIBLINGS.iter().zip(&lines[1..]) {
        assert!(line.starts_with(&format!("{n}: refused (")), "{lines:?}");
    }
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

// 11. --version runs the very files it checked, by their descriptors, as a command does: once
// x0ne has checked its siblings, their directory renamed away and another put in its place,
// with siblings of its own, changes nothing it probes.
#[test]
fn version_probes_the_files_it_checked_even_if_their_directory_is_swapped() {
    let i = Install::new();
    i.fake_acting(&i.dir, "x0ne-engine", "real", "wait-go");
    let mut c = i.command(&i.x0ne(), &["--version"]);
    c.stdout(Stdio::piped()).stderr(Stdio::piped());
    let x0ne = spawn(&mut c);
    started(&i, "real", "x0ne-engine");
    fs::rename(&i.dir, i.root.join("bin-checked")).unwrap();
    let swapped = mkdir(&i.dir);
    for name in SIBLINGS {
        i.fake(&swapped, name, "swapped");
    }
    fs::write(i.records.join("real.x0ne-engine.go"), "").unwrap();
    let out = x0ne.wait_with_output().unwrap();
    assert_ok(&out, "--version");
    let text = stdout(&out);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
    for (n, line) in SIBLINGS.iter().zip(&lines[1..]) {
        assert_eq!(*line, format!("{n} {FAKE_VERSION}"));
    }
    assert_eq!(
        i.ran(),
        set([
            "real.x0ne-engine",
            "real.x0ne-run",
            "real.x0ne-code",
            "real.x0ne-proxy"
        ])
    );
}

// 11. A sibling whose --version fails or prints nothing: named, x0ne still exits 0.
#[test]
fn version_names_a_sibling_that_gives_no_version() {
    let i = Install::new();
    i.fake_acting(&i.dir, "x0ne-engine", "real", "print:3:");
    i.fake_acting(&i.dir, "x0ne-run", "real", "print:1:x0ne-run 1.0");
    let lines = version_lines(&i);
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
    assert!(
        lines[1].starts_with("x0ne-engine: no version ("),
        "{lines:?}"
    );
    assert!(lines[2].starts_with("x0ne-run: no version ("), "{lines:?}");
    assert_eq!(lines[3], format!("x0ne-code {FAKE_VERSION}"));
}

// A sibling's line is taken only if it starts with "<its name> " and is printable ASCII;
// another line is shown, escaped, as unexpected: nothing a sibling prints reaches the
// terminal raw, no control, bidi or zero-width character.
#[test]
fn version_takes_only_a_line_that_starts_with_the_siblings_name() {
    let cases = [
        ("x0ne-engine", "x0ne-run 1.0", r#""x0ne-run 1.0""#),
        ("x0ne-run", "x0ne-runner 1.0", r#""x0ne-runner 1.0""#),
        (
            "x0ne-code",
            "x0ne-code\u{1b}[2J 1.0",
            r#""x0ne-code\u{1b}[2J 1.0""#,
        ),
        (
            "x0ne-code",
            "x0ne-code 1.0\u{202e}",
            r#""x0ne-code 1.0\u{202e}""#,
        ),
        (
            "x0ne-code",
            "x0ne-code 1.0\u{200b}",
            r#""x0ne-code 1.0\u{200b}""#,
        ),
        (
            "x0ne-code",
            "x0ne-code 1.0 \u{e9}",
            "\"x0ne-code 1.0 \u{e9}\"",
        ),
    ];
    let i = Install::new();
    for (name, line, shown) in cases {
        i.fakes();
        i.fake_acting(&i.dir, name, "real", &format!("print:0:{line}"));
        let lines = version_lines(&i);
        assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{line:?}: {lines:?}");
        let k = 1 + SIBLINGS.iter().position(|n| *n == name).unwrap();
        assert_eq!(
            lines[k],
            format!("{name}: unexpected version line {shown}"),
            "{line:?}"
        );
    }
}

// x0ne never runs itself. A hard link to x0ne's own file under a program's name is the file
// x0ne runs from: refused before any exec, 126, one sentence. Run, it would replace x0ne with
// x0ne and the same command line, on the same PID, without end.
#[test]
fn a_hard_link_to_x0ne_under_a_program_s_name_is_refused() {
    let i = Install::new();
    let link = i.dir.join("x0ne-engine");
    fs::remove_file(&link).unwrap();
    {
        let _g = files();
        fs::hard_link(i.x0ne(), &link).unwrap();
    }
    let out = run_within(i.command(&i.x0ne(), &["list"]), Duration::from_secs(5))
        .unwrap_or_else(|o| panic!("still running after 5 s, stderr {:?}", stderr(&o)));
    assert_eq!(code(&out), 126, "{}", stderr(&out));
    assert_eq!(
        stderr(&out),
        format!(
            "x0ne: refused to run {}: it is x0ne's own file, which would run itself again; \
             install the program itself there.\n",
            q(&link)
        )
    );
    assert!(stdout(&out).is_empty());
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

// A copy of x0ne installed under a program's name never runs itself without end: given a
// command, it refuses before it looks for one, 126, one sentence. Started by x0ne for that
// command, it would look for itself under that name and run itself, without end. Its
// --version still answers (test below).
#[test]
fn a_copy_of_x0ne_under_a_program_s_name_never_runs_itself() {
    let i = Install::new();
    for (sibling, args) in [
        ("x0ne-engine", ["list", "--all"]),
        ("x0ne-run", ["run", "run"]),
        ("x0ne-code", ["code", "code"]),
    ] {
        let copy = copy_exe(&i.x0ne(), &i.dir.join(sibling));
        let out =
            run_within(i.command(&i.x0ne(), &args), Duration::from_secs(5)).unwrap_or_else(|o| {
                panic!(
                    "{sibling}: still running after 5 s, stderr {:?}",
                    stderr(&o)
                )
            });
        assert_eq!(code(&out), 126, "{sibling}: {}", stderr(&out));
        assert_eq!(
            stderr(&out),
            format!(
                "x0ne: refused: its own file {} has the name of a program x0ne runs, \
                 so it would run itself; install x0ne as {} and the program itself there.\n",
                q(&copy),
                q(&i.x0ne())
            ),
            "{sibling}"
        );
        assert!(i.ran().is_empty(), "{sibling}: {:?}", i.ran());
        i.fake(&i.dir, sibling, "real");
    }
}

// x0ne installed under a sibling's name (a copy; a hard link is the same): its --version
// answers with its own line and probes nothing, so --version ends at once and leaves no
// process behind.
#[test]
fn version_does_not_recurse_into_a_copy_of_x0ne() {
    let i = Install::new();
    copy_exe(&i.x0ne(), &i.dir.join("x0ne-code"));
    let t0 = Instant::now();
    let lines = version_lines(&i);
    let took = t0.elapsed();
    assert!(took < Duration::from_secs(10), "took {took:?}");
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
    assert_x0ne_line(&lines[0]);
    assert_eq!(lines[1], format!("x0ne-engine {FAKE_VERSION}"));
    assert_eq!(lines[2], format!("x0ne-run {FAKE_VERSION}"));
    assert!(
        lines[3].starts_with("x0ne-code: unexpected version line \"x0ne "),
        "{lines:?}"
    );
    let left = running_from(&i.dir);
    assert!(left.is_empty(), "still running from the install: {left:?}");
}

// 11. A sibling that does not answer --version within 5 s is killed, and x0ne goes on.
#[test]
fn version_kills_a_sibling_that_does_not_answer_within_5_s() {
    let i = Install::new();
    i.fake_acting(&i.dir, "x0ne-run", "real", "sleep");
    let t0 = Instant::now();
    let lines = version_lines(&i);
    let took = t0.elapsed();
    assert!(
        (Duration::from_secs(5)..Duration::from_secs(20)).contains(&took),
        "took {took:?}"
    );
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
    assert_eq!(lines[1], format!("x0ne-engine {FAKE_VERSION}"));
    assert_eq!(lines[2], "x0ne-run: no answer to --version within 5 s");
    assert_eq!(lines[3], format!("x0ne-code {FAKE_VERSION}"));
    let pid = i.record("real", "x0ne-run").pid.to_string();
    let cmdline = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    assert!(
        !String::from_utf8_lossy(&cmdline).contains("x0ne-run"),
        "the sibling {pid} still runs"
    );
}

// The kill at 5 s reaches what the sibling started: each probe is a process group.
#[test]
fn version_kills_what_a_sibling_started_with_it() {
    let i = Install::new();
    i.fake_acting(&i.dir, "x0ne-run", "real", "fork-sleep");
    let lines = version_lines(&i);
    assert_eq!(lines[2], "x0ne-run: no answer to --version within 5 s");
    let child = fs::read_to_string(i.records.join("real.x0ne-run.child")).unwrap();
    assert!(
        !still_runs(child.trim(), "sleep"),
        "the sibling's child {} still runs",
        child.trim()
    );
}

// An x0ne whose file was deleted while it ran (/proc/self/exe ends in " (deleted)"):
// refused before any sibling is looked for, exit 126; --version names each refused.
#[test]
fn an_x0ne_deleted_while_it_runs_is_refused_and_runs_nothing() {
    let i = Install::new();
    let file = fs::File::open(i.x0ne()).unwrap();
    fs::remove_file(i.x0ne()).unwrap();
    // The kernel runs the deleted file through the test's descriptor.
    let via_fd = PathBuf::from(format!(
        "/proc/{}/fd/{}",
        std::process::id(),
        file.as_raw_fd()
    ));
    for (name, args) in CASES {
        let out = run(i.command(&via_fd, &args));
        assert_refused(&out, 126, &["(deleted)", "run x0ne again"], name);
    }
    let out = run(i.command(&via_fd, &["--version"]));
    assert_ok(&out, "--version");
    let text = stdout(&out);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
    assert_x0ne_line(lines[0]);
    for (n, line) in SIBLINGS.iter().zip(&lines[1..]) {
        assert!(
            line.starts_with(&format!("{n}: refused (")) && line.contains("(deleted)"),
            "{lines:?}"
        );
    }
    assert!(i.ran().is_empty(), "{:?}", i.ran());
    drop(file);
}

// A path is escaped in a message as the unknown command is: a directory name with a
// newline and an escape sequence keeps the refusal on one line, and the chmod advice, which
// a shell could not take on one line, becomes words.
#[test]
fn a_refusal_stays_one_line_whatever_the_path() {
    let i = Install::bare_in(OsStr::from_bytes(b"in\nst\x1b[31mall"));
    i.fakes();
    let path = i.dir.join("x0ne-run");
    chmod(&path, 0o775);
    let out = i.run(&["run", "m"]);
    assert_refused(
        &out,
        126,
        &[
            "in\\nst\\u{1b}[31mall",
            "remove the write permission of group and others",
        ],
        "odd directory",
    );
    assert!(!out.stderr.contains(&0x1b), "{:?}", stderr(&out));
    assert!(!stderr(&out).contains("chmod"), "{:?}", stderr(&out));
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

// The chmod advice is quoted for a POSIX shell: a space and a single quote survive.
#[test]
fn the_chmod_advice_is_quoted_for_a_shell() {
    let i = Install::bare_in(OsStr::new("it's my dir"));
    i.fakes();
    let quoted = |p: &Path| format!("'{}'", p.display().to_string().replace('\'', r"'\''"));
    let path = i.dir.join("x0ne-run");
    chmod(&path, 0o775);
    let advice = format!("run chmod go-w {}", quoted(&path));
    assert_refused(&i.run(&["run", "m"]), 126, &[&advice], "file");
    chmod(&path, 0o755);
    chmod(&i.dir, 0o775);
    let advice = format!("run chmod go-w {}", quoted(&i.dir));
    let out = i.run(&["run", "m"]);
    chmod(&i.dir, 0o755);
    assert_refused(&out, 126, &[&advice], "directory");
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

// 12. An argument that is not UTF-8 passes byte for byte.
#[test]
fn an_argument_that_is_not_utf8_passes_byte_for_byte() {
    let odd: [&OsStr; 3] = [
        OsStr::from_bytes(b"caf\xe9"),
        OsStr::from_bytes(b"\xff\xfe-\x01"),
        OsStr::new("ok"),
    ];
    let i = Install::new();
    // Not x0ne-proxy's commands, to which x0ne adds arguments: their own test is
    // `chat_and_proxy_hand_on_the_users_arguments_byte_for_byte`.
    for (name, [cmd, _]) in CASES.into_iter().filter(|(n, _)| *n != "x0ne-proxy") {
        let mut args: Vec<&OsStr> = vec![OsStr::new(cmd)];
        args.extend(odd);
        let out = i.run(&args);
        assert_ok(&out, name);
        let want: Vec<OsString> = if name == "x0ne-engine" {
            &args[..]
        } else {
            &args[1..]
        }
        .iter()
        .map(|a| a.to_os_string())
        .collect();
        assert_eq!(i.record("real", name).args, want, "{name}");
    }
}

// A sibling with the ELF header of a program for this processor, but that the kernel will
// not run (here: a shell line after the 20 bytes, no program header) is never handed to
// /bin/sh, as glibc's execvp would: 126, the errno named, the line never run. By command and
// by --version.
#[test]
fn a_sibling_the_kernel_will_not_run_never_reaches_a_shell() {
    let i = Install::new();
    let marker = i.root.join("shell-ran");
    let mut text = native_header();
    text.extend_from_slice(format!("\ntouch '{}'\n", marker.display()).as_bytes());
    for (name, args) in CASES {
        let path = write_exe(&i.dir.join(name), &text);
        let out = i.run(&args);
        assert_refused(&out, 126, &[&q(&path), "Exec format error"], name);
        assert!(!marker.exists(), "{name}: a shell ran it");
    }
    let lines = version_lines(&i);
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
    for (n, line) in SIBLINGS.iter().zip(&lines[1..]) {
        assert!(
            line.starts_with(&format!("{n}: cannot run it ("))
                && line.contains("Exec format error"),
            "{lines:?}"
        );
    }
    assert!(!marker.exists(), "--version: a shell ran it");
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

/// crt1.o of the C library: a real ELF object file, which the Rust linker needs too.
fn object_file() -> PathBuf {
    let candidates = [
        format!("/usr/lib/{}-linux-gnu/crt1.o", std::env::consts::ARCH),
        "/usr/lib64/crt1.o".to_string(),
        "/usr/lib/crt1.o".to_string(),
    ];
    candidates
        .iter()
        .map(PathBuf::from)
        .find(|p| p.is_file())
        .unwrap_or_else(|| panic!("no crt1.o in {candidates:?}"))
}

// An ELF file for this processor that is not a program (e_type neither ET_EXEC nor
// ET_DYN): a real object file, crt1.o, and the fake made ET_REL. Refused before any exec: 126,
// one sentence; the same under --version.
#[test]
fn an_elf_object_file_as_a_sibling_is_refused() {
    let i = Install::new();
    let object = object_file();
    for kind in ["crt1.o", "ET_REL"] {
        for (name, args) in CASES {
            let to = i.dir.join(name);
            let path = if kind == "crt1.o" {
                let _ = fs::remove_file(&to);
                copy_exe(&object, &to)
            } else {
                patched_fake(&to, 16, &1u16.to_le_bytes())
            };
            let what = format!("{name}, {kind}");
            assert_refused(
                &i.run(&args),
                126,
                &[&q(&path), "an ELF file but not a program"],
                &what,
            );
        }
        let lines = version_lines(&i);
        assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{kind}: {lines:?}");
        for (n, line) in SIBLINGS.iter().zip(&lines[1..]) {
            assert!(
                line.starts_with(&format!("{n}: refused ("))
                    && line.contains("an ELF file but not a program"),
                "{kind}: {lines:?}"
            );
        }
    }
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

// A sibling whose ELF header is for another processor (another machine, 32-bit,
// big-endian) is refused before any exec: 126 and one sentence, the same under --version. No
// sibling reaches an emulator through binfmt_misc, on either path.
#[test]
fn a_sibling_built_for_another_processor_is_refused() {
    let machine = OTHER_MACHINE.to_le_bytes();
    let cases: [(&str, usize, &[u8]); 3] = [
        ("another machine", 18, &machine),
        ("32-bit", 4, &[1]),
        ("big-endian", 5, &[2]),
    ];
    let i = Install::new();
    for (kind, at, bytes) in cases {
        for (name, args) in CASES {
            let path = patched_fake(&i.dir.join(name), at, bytes);
            let what = format!("{name}, {kind}");
            let install = format!("install the {} build of {name}", std::env::consts::ARCH);
            assert_refused(
                &i.run(&args),
                126,
                &[&q(&path), "built for another processor", &install],
                &what,
            );
        }
        let lines = version_lines(&i);
        assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{kind}: {lines:?}");
        assert_eq!(
            lines[1..],
            SIBLINGS.map(|n| format!("{n}: refused (built for another processor)")),
            "{kind}"
        );
        assert!(i.ran().is_empty(), "{kind}: {:?}", i.ran());
    }
}

// A probe that left its process group (here: for x0ne's own) is still killed at 5 s.
#[test]
fn version_kills_a_probe_that_left_its_group() {
    let i = Install::new();
    i.fake_acting(&i.dir, "x0ne-run", "real", "leave-group");
    let t0 = Instant::now();
    let lines = version_lines(&i);
    let took = t0.elapsed();
    assert!(took < Duration::from_secs(20), "took {took:?}");
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
    assert_eq!(lines[2], "x0ne-run: no answer to --version within 5 s");
    let pid = i.record("real", "x0ne-run").pid.to_string();
    assert!(!still_runs(&pid, "x0ne-run"), "the probe {pid} still runs");
}

// While a probe hangs, x0ne catches SIGHUP, SIGINT, SIGQUIT and SIGTERM (SigCgt);
// ended by SIGHUP, SIGINT or SIGTERM, it ends the probe too, and ends by that signal. SIGQUIT
// goes to the same handler but is never sent: it would dump core, a record in the host's
// journal for each run.
#[test]
fn a_signal_that_ends_x0ne_during_version_ends_the_probe() {
    let i = Install::new();
    i.fake_acting(&i.dir, "x0ne-engine", "real", "sleep");
    let ending = bits(&[SIGHUP, SIGINT, SIGQUIT, SIGTERM]);
    let mut wrong = Vec::new();
    for sig in [SIGHUP, SIGINT, SIGTERM] {
        i.clear();
        let mut c = i.command(&i.x0ne(), &["--version"]);
        c.stdout(Stdio::null()).stderr(Stdio::null());
        let mut x0ne = spawn(&mut c);
        let probe = started(&i, "real", "x0ne-engine");
        let state = Signals::of(x0ne.id());
        if state.caught & ending != ending {
            wrong.push(format!(
                "signal {sig}: x0ne probing does not catch all four: {state:?}"
            ));
        }
        kill(i32::try_from(x0ne.id()).unwrap(), sig);
        let status = x0ne.wait().unwrap();
        let probe_runs = still_runs(&probe, "x0ne-engine");
        if status.signal() != Some(sig) || probe_runs {
            wrong.push(format!(
                "signal {sig}: x0ne {status:?}, probe {probe} runs: {probe_runs}"
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

// Started with SIGHUP ignored (nohup), x0ne keeps it ignored while it probes: a hangup
// during --version ends neither x0ne nor its probe.
#[test]
fn a_signal_the_caller_ignores_stays_ignored_during_version() {
    let i = Install::new();
    i.fake_acting(&i.dir, "x0ne-engine", "real", "wait-go");
    let mut c = i.command_with(&[SIGHUP], &[], &i.x0ne(), &["--version"]);
    c.stdout(Stdio::piped()).stderr(Stdio::piped());
    let x0ne = spawn(&mut c);
    started(&i, "real", "x0ne-engine");
    let state = Signals::of(x0ne.id());
    kill(i32::try_from(x0ne.id()).unwrap(), SIGHUP);
    std::thread::sleep(Duration::from_millis(200));
    fs::write(i.records.join("real.x0ne-engine.go"), "").unwrap();
    let out = x0ne.wait_with_output().unwrap();
    assert_ne!(
        state.ignored & bits(&[SIGHUP]),
        0,
        "x0ne probing: {state:?}"
    );
    assert_ok(&out, "--version");
    let text = stdout(&out);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
    assert_eq!(lines[1], format!("x0ne-engine {FAKE_VERSION}"));
}

// The sibling starts with the signal state of x0ne's caller, as std's Command::exec
// gives it since Rust 1.66 (rust-lang/rust#101077): the same mask, the same signals ignored,
// SIGPIPE at its default (std's runtime ignores it in x0ne), nothing caught (no handler
// survives execve).
#[test]
fn the_sibling_starts_with_the_signal_state_of_x0nes_caller() {
    let i = Install::new();
    let want = launched(&IGNORED, &BLOCKED);
    for (name, args) in CASES {
        let out = run(i.command_with(&IGNORED, &BLOCKED, &i.x0ne(), &args));
        assert_ok(&out, name);
        let got = i.signals("real", name);
        assert_eq!(
            got.ignored & bits(&[SIGPIPE]),
            0,
            "{name}: SIGPIPE ignored: {got:?}"
        );
        assert_eq!(got, want, "{name}");
    }
}

// Each probe of --version starts with the signal state of x0ne's caller too: x0ne
// blocks nothing around the spawn, SIGHUP and SIGINT, which it catches while it probes, stay
// ignored and blocked as the caller left them, SIGPIPE at its default.
#[test]
fn each_probe_starts_with_the_signal_state_of_x0nes_caller() {
    let i = Install::new();
    let out = run(i.command_with(&IGNORED, &BLOCKED, &i.x0ne(), &["--version"]));
    assert_ok(&out, "--version");
    let text = stdout(&out);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[1..],
        SIBLINGS.map(|n| format!("{n} {FAKE_VERSION}")),
        "{lines:?}"
    );
    let want = launched(&IGNORED, &BLOCKED);
    for name in SIBLINGS {
        assert_eq!(i.signals("real", name), want, "{name}");
    }
}

// Item 4. Started with SIGCHLD ignored (a caller may do so, and an ignored signal stays
// ignored across execve), x0ne --version still reads each sibling's answer: the kernel would
// otherwise reap the probes before x0ne gets their status.
#[test]
fn version_answers_when_x0ne_starts_with_sigchld_ignored() {
    let i = Install::new();
    // The launcher does ignore SIGCHLD, or this test proves nothing. (dash's `trap '' CHLD`
    // leaves it at its default: measured, SigIgn 80000000.)
    let cat = run(i.command_with(&[SIGCHLD], &[], Path::new("cat"), &["/proc/self/status"]));
    let state = Signals::parse(&stdout(&cat));
    assert_ne!(state.ignored & bits(&[SIGCHLD]), 0, "{state:?}");
    let out = run(i.command_with(&[SIGCHLD], &[], &i.x0ne(), &["--version"]));
    assert_ok(&out, "--version");
    let text = stdout(&out);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
    assert_eq!(
        lines[1..],
        SIBLINGS.map(|n| format!("{n} {FAKE_VERSION}")),
        "{lines:?}"
    );
}

// While x0ne probes, only its main thread takes the signals that end it: the thread
// that reads a probe's answer blocks all four, the main thread keeps its caller's mask. A
// handler run on the reader could kill a probe number the main thread has just reaped.
//
// The masks are read once the reader waits in read(2) for the probe's answer, not as soon as
// the main thread has its mask back: glibc's pthread_create blocks every signal around
// clone(), so a new thread starts with all of them blocked, more than its creator's mask and
// never fewer, and takes that mask only when it first runs, which may come after the main
// thread has put its own back. Measured in the CI container under load, sampling as soon as
// the main thread's mask was back: 34 runs of 1992 read the reader with SigBlk
// fffffffffffbfeff; in a run that also read its schedstat, 11 such readers of 11 had never
// been scheduled ("0 0 0").
#[test]
fn only_the_main_thread_of_x0ne_takes_the_signals_that_end_it() {
    let i = Install::new();
    i.fake_acting(&i.dir, "x0ne-engine", "real", "wait-go");
    let mut c = i.command_with(&[], &[SIGUSR2], &i.x0ne(), &["--version"]);
    c.stdout(Stdio::piped()).stderr(Stdio::piped());
    let x0ne = spawn(&mut c);
    started(&i, "real", "x0ne-engine");
    // The reader starts right after the probe and waits in read(2) until the probe answers,
    // which this test lets it do once the masks are read; the main thread takes its mask back
    // right after pthread_create returns. Both waited for, up to 4 s.
    let pid = x0ne.id();
    let tasks = format!("/proc/{pid}/task");
    let callers = bits(&[SIGUSR2]);
    let ending = bits(&[SIGHUP, SIGINT, SIGQUIT, SIGTERM]);
    let t0 = Instant::now();
    let (states, settled): (Vec<(u32, Signals)>, bool) = loop {
        let tids: Vec<u32> = fs::read_dir(&tasks)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
            .collect();
        // Before the masks: a thread seen in read(2) has run its start, so the mask read
        // after is the one it keeps.
        let reading = tids
            .iter()
            .filter(|&&tid| tid != pid)
            .all(|&tid| waits_in_read(&tasks, tid));
        let states: Vec<(u32, Signals)> = tids
            .into_iter()
            .map(|tid| {
                let status = fs::read_to_string(format!("{tasks}/{tid}/status")).unwrap();
                (tid, Signals::parse(&status))
            })
            .collect();
        let main_back = states
            .iter()
            .any(|(tid, state)| *tid == pid && state.blocked == callers);
        let settled = states.len() > 1 && reading && main_back;
        if settled || t0.elapsed() > Duration::from_secs(4) {
            break (states, settled);
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    fs::write(i.records.join("real.x0ne-engine.go"), "").unwrap();
    let out = x0ne.wait_with_output().unwrap();
    assert_ok(&out, "--version");
    assert!(states.len() > 1, "no reader thread: {states:?}");
    assert!(
        settled,
        "within 4 s, no moment with the reader in read(2) and the main thread's mask back: \
         {states:?}"
    );
    for (tid, state) in states {
        let want = if tid == pid {
            callers
        } else {
            callers | ending
        };
        assert_eq!(state.blocked, want, "thread {tid} of x0ne {pid}: {state:?}");
    }
}

// A sibling x0ne cannot read (execute only) is refused with the gesture: make it readable.
// As root, which reads it anyway, the test says it is skipped instead of passing silently.
#[test]
fn a_sibling_x0ne_cannot_read_is_refused_with_the_gesture() {
    if skipped_as_root("a_sibling_x0ne_cannot_read_is_refused_with_the_gesture") {
        return;
    }
    let i = Install::new();
    for (name, args) in CASES {
        i.clear();
        let path = i.dir.join(name);
        chmod(&path, 0o111);
        let gesture = format!("make it readable (chmod 0755 '{}')", path.display());
        let out = i.run(&args);
        let lines = version_lines(&i);
        chmod(&path, 0o755);
        assert_refused(&out, 126, &[&q(&path), "cannot read it", &gesture], name);
        assert_eq!(lines.len(), 1 + SIBLINGS.len(), "{lines:?}");
        assert!(
            lines
                .iter()
                .any(|l| l.starts_with(&format!("{name}: refused (")) && l.contains(&gesture)),
            "{lines:?}"
        );
        assert!(!i.ran().contains(&format!("real.{name}")), "{name} ran");
    }
}

// A path with a bidi override (U+202E) is escaped in every message, and the chmod
// advice, which would carry it raw, becomes words.
#[test]
fn a_path_with_a_bidi_character_is_escaped() {
    let i = Install::bare_in(OsStr::new("in\u{202e}stall"));
    i.fakes();
    let path = i.dir.join("x0ne-run");
    chmod(&path, 0o775);
    let file = i.run(&["run", "m"]);
    chmod(&path, 0o755);
    chmod(&i.dir, 0o775);
    let dir = i.run(&["run", "m"]);
    let version = i.run(&["--version"]);
    chmod(&i.dir, 0o755);
    for (out, want) in [(&file, 126), (&dir, 126), (&version, 0)] {
        let text = format!("{}{}", stdout(out), stderr(out));
        assert_eq!(code(out), want, "{text}");
        assert!(!text.contains('\u{202e}'), "raw U+202E: {text:?}");
    }
    assert_refused(
        &file,
        126,
        &[
            "in\\u{202e}stall",
            "remove the write permission of group and others",
        ],
        "file",
    );
    assert_refused(
        &dir,
        126,
        &[
            "in\\u{202e}stall",
            "remove the write permission of group and others",
        ],
        "directory",
    );
    assert!(i.ran().is_empty(), "{:?}", i.ran());
}

// A path with a character that shows as nothing, or as a space (soft hyphen, invisible
// operator, tag, no-break space, combining overlay), is escaped in the refusal, and the chmod
// advice, which would carry it raw, becomes words.
#[test]
fn a_path_with_an_invisible_character_gets_the_advice_in_words() {
    for c in ['\u{ad}', '\u{2064}', '\u{e0041}', '\u{a0}', '\u{338}'] {
        let i = Install::bare_in(OsStr::new(&format!("in{c}stall")));
        i.fakes();
        chmod(&i.dir.join("x0ne-run"), 0o775);
        let out = i.run(&["run", "m"]);
        let what = format!("{c:?}");
        assert!(!stderr(&out).contains(c), "{what} raw: {:?}", stderr(&out));
        assert_refused(
            &out,
            126,
            &[
                &format!("in{}stall", c.escape_unicode()),
                "remove the write permission of group and others",
            ],
            &what,
        );
        assert!(i.ran().is_empty(), "{what}: {:?}", i.ran());
    }
}

// ── x0ne chat and x0ne proxy ─────────────────────────────────────────────────────────────
// x0ne-proxy, the fourth sibling, with what it needs and the user did not give: the gateway,
// the key file, the pins installed next to x0ne and the directory of the log memory. A
// failure below means that x0ne gave x0ne-proxy another argument than these, showed or lost
// the API key, took pins another account could change, or asked or wrote something for a
// program it then refused.

use std::os::fd::FromRawFd;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::sync::Arc;

/// The gateway x0ne names when the user names none.
const GATEWAY: &str = "https://inference.x0ne.co";
/// A key of the shape x0ne-proxy reads (`x0ne-sk-<id>.<secret>`); no key of any account.
const TEST_KEY: &str = "x0ne-sk-test0001.notasecretnotasecretnotasecret00";
/// What the question for the key ends with.
const ASKED: &str = "(it is not shown): ";
const O_RDWR: i32 = 2;
const O_NOCTTY: i32 = 0o400;
const O_CLOEXEC: i32 = 0o2_000_000;

// A pseudo-terminal, which std does not offer.
unsafe extern "C" {
    safe fn posix_openpt(flags: i32) -> i32;
    safe fn grantpt(fd: i32) -> i32;
    safe fn unlockpt(fd: i32) -> i32;
    fn ptsname_r(fd: i32, name: *mut std::ffi::c_char, len: usize) -> i32;
    safe fn setsid() -> i32;
}

/// An install as install.sh lays it out under a HOME: x0ne, x0ne-engine and x0ne-proxy in
/// `home/.local/lib/x0ne/v9`, the pins of two images in `proxy/pins` there. HOME holds no key
/// and no directory for one yet. The fake x0ne-proxy reads the pins it is given.
struct Proxied {
    i: Install,
    /// The user's home directory.
    users: PathBuf,
    /// `proxy/pins` in the install directory.
    pins: PathBuf,
}

fn proxied() -> Proxied {
    let (i, _bin) = user_install();
    i.fake_acting(&i.dir, "x0ne-proxy", "real", "read-pins");
    let users = i.root.join("home");
    let pins = mkdir(&mkdir(&i.dir.join("proxy")).join("pins"));
    for image in ["x0ne-cvm-0.2.9", "x0ne-cvm-0.2.17"] {
        pins_of(&pins, image);
    }
    Proxied { i, users, pins }
}

/// `text` as the file `path`, mode 0644.
fn write_file(path: &Path, text: &str) {
    fs::write(path, text).unwrap();
    chmod(path, 0o644);
}

/// The pins of `image` in `pins`, as a release packs them: pins.toml, and the reference of
/// one model in a directory of its own.
fn pins_of(pins: &Path, image: &str) -> PathBuf {
    let dir = mkdir(&pins.join(image));
    write_file(&dir.join("pins.toml"), &format!("# pins of {image}\n"));
    let model = mkdir(&dir.join("m"));
    write_file(
        &model.join("reference.json"),
        &format!("reference of {image}\n"),
    );
    dir
}

impl Proxied {
    /// `x0ne args`, HOME set, stdin on /dev/null.
    fn command<S: AsRef<OsStr>>(&self, args: &[S]) -> Command {
        let mut c = self.i.command(&self.i.x0ne(), args);
        c.env("HOME", &self.users);
        c
    }

    fn run<S: AsRef<OsStr>>(&self, args: &[S]) -> Output {
        run(self.command(args))
    }

    fn config(&self) -> PathBuf {
        self.users.join(".config")
    }

    fn key(&self) -> PathBuf {
        self.config().join("x0ne").join("key")
    }

    fn state(&self) -> PathBuf {
        self.users.join(".local").join("state")
    }

    fn memory(&self) -> PathBuf {
        self.state().join("x0ne").join("log-memory")
    }

    /// The key file as a first launch leaves it.
    fn save_key(&self) {
        let dir = self.config().join("x0ne");
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)
            .unwrap();
        fs::write(self.key(), format!("{TEST_KEY}\n")).unwrap();
        chmod(&self.key(), 0o600);
    }

    /// What the fake x0ne-proxy was given; it must have run.
    fn given(&self) -> Vec<OsString> {
        self.i.record("real", "x0ne-proxy").args
    }

    /// What the fake x0ne-proxy read through its `--pins` argument: the pins file, and the
    /// reference next to it.
    fn read(&self) -> (String, String) {
        let of = |ext: &str| {
            let p = self.i.records.join(format!("real.x0ne-proxy.{ext}"));
            fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        };
        (of("pins"), of("pinned"))
    }

    /// The arguments x0ne adds when the user gives none of the four, `--chat` first for
    /// `chat`; the value of `--pins`, a path through a descriptor x0ne holds, as `pins`.
    fn defaults(&self, chat: bool, pins: &OsStr) -> Vec<OsString> {
        let mut want = Vec::new();
        if chat {
            want.push(OsString::from("--chat"));
        }
        want.extend(os(&["--gateway", GATEWAY, "--key-file"]));
        want.push(self.key().into_os_string());
        want.push(OsString::from("--pins"));
        want.push(pins.to_os_string());
        want.push(OsString::from("--log-memory-dir"));
        want.push(self.memory().into_os_string());
        want
    }
}

/// The value after `flag` in `args`.
fn value_of<'a>(args: &'a [OsString], flag: &str) -> &'a OsStr {
    let at = args
        .iter()
        .position(|a| a == flag)
        .unwrap_or_else(|| panic!("no {flag} in {args:?}"));
    &args[at + 1]
}

fn mode_of(path: &Path) -> u32 {
    fs::symlink_metadata(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .permissions()
        .mode()
        & 0o7777
}

/// A terminal for one x0ne: what x0ne and its sibling write there is read from the other
/// end and kept, and what is written at that end is what a person types.
struct Terminal {
    master: fs::File,
    slave: fs::File,
    seen: Arc<Mutex<Vec<u8>>>,
}

impl Terminal {
    /// None where no pseudo-terminal can be made, said on stderr.
    fn open(test: &str) -> Option<Terminal> {
        let fd = posix_openpt(O_RDWR | O_NOCTTY | O_CLOEXEC);
        if fd < 0 || grantpt(fd) != 0 || unlockpt(fd) != 0 {
            let _ = writeln!(
                std::io::stderr(),
                "{test}: skipped: no pseudo-terminal here (posix_openpt)"
            );
            return None;
        }
        // SAFETY: `fd` is a descriptor posix_openpt just returned, owned by nothing else.
        let master = unsafe { fs::File::from_raw_fd(fd) };
        let mut name: [std::ffi::c_char; 128] = [0; 128];
        // SAFETY: `name` is a buffer of the length given, which outlives the call.
        assert_eq!(unsafe { ptsname_r(fd, name.as_mut_ptr(), name.len()) }, 0);
        // SAFETY: ptsname_r wrote a NUL-terminated string into `name`.
        let name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) };
        let slave = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(O_NOCTTY)
            .open(OsStr::from_bytes(name.to_bytes()))
            .unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (mut from, to) = (master.try_clone().unwrap(), seen.clone());
        std::thread::spawn(move || {
            let mut buf = [0; 4096];
            while let Ok(n) = from.read(&mut buf) {
                if n == 0 {
                    break;
                }
                to.lock().unwrap().extend_from_slice(&buf[..n]);
            }
        });
        Some(Terminal {
            master,
            slave,
            seen,
        })
    }

    /// `c` with this terminal as its stdin, stdout and stderr, started.
    fn spawn(&self, mut c: Command) -> Child {
        let end = || Stdio::from(self.slave.try_clone().unwrap());
        c.stdin(end()).stdout(end()).stderr(end());
        spawn(&mut c)
    }

    fn seen(&self) -> String {
        String::from_utf8_lossy(&self.seen.lock().unwrap()).into_owned()
    }

    /// Whether `text` shows on the terminal, looked at 500 times, 10 ms apart.
    fn shows(&self, text: &str) -> bool {
        for _ in 0..500 {
            if self.seen().contains(text) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        false
    }

    /// Whether the question for the key shows `times` times, looked at as `shows` does.
    fn asked(&self, times: usize) -> bool {
        (0..500).any(|_| {
            let all = self.seen().matches(ASKED).count() == times;
            if !all {
                std::thread::sleep(Duration::from_millis(10));
            }
            all
        })
    }

    /// Puts the echo of the terminal on, as a shell does before it continues a job.
    fn echo_on(&self) {
        let mut c = Command::new("stty");
        c.arg("echo").stdin(self.slave.try_clone().unwrap());
        assert!(spawn(&mut c).wait().unwrap().success(), "stty echo");
    }

    /// `line`, typed, then Enter.
    fn types(&self, line: &str) {
        (&self.master)
            .write_all(format!("{line}\n").as_bytes())
            .unwrap();
    }

    /// Whether the terminal shows what is typed: a word typed now comes back.
    fn echoes(&self) -> bool {
        self.types("zq-typed-after");
        self.shows("zq-typed-after")
    }
}

/// The status `child` ended with, looked at 1000 times, 10 ms apart, then killed.
fn ended(mut child: Child) -> std::process::ExitStatus {
    for _ in 0..1000 {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let _ = child.kill();
    panic!("still running after 1000 looks, 10 ms apart");
}

// `chat` and `proxy` replace x0ne with x0ne-proxy, given the gateway, the key file, the pins
// of the newest image installed next to x0ne and the directory of the log memory, made 0700;
// `chat` adds `--chat` first. x0ne says which pins it took, in one line, and nothing else.
#[test]
fn chat_and_proxy_run_x0ne_proxy_with_what_it_needs() {
    let p = proxied();
    p.save_key();
    for (cmd, chat) in [("chat", true), ("proxy", false)] {
        p.i.clear();
        let mut c = p.command(&[cmd]);
        c.stdout(Stdio::piped()).stderr(Stdio::piped());
        let child = spawn(&mut c);
        let pid = child.id();
        let out = child.wait_with_output().unwrap();
        assert_eq!(code(&out), 0, "{cmd}: {}", stderr(&out));
        assert_eq!(
            stdout(&out),
            format!("x0ne-proxy {FAKE_VERSION}\n"),
            "{cmd}"
        );
        let err = stderr(&out);
        assert_eq!(err.lines().count(), 1, "{cmd}: {err}");
        assert!(
            err.starts_with("x0ne: pins of image x0ne-cvm 0.2.17, installed with this x0ne."),
            "{cmd}: {err}"
        );
        assert_eq!(p.i.ran(), set(["real.x0ne-proxy"]), "{cmd}");
        assert_eq!(p.i.record("real", "x0ne-proxy").pid, pid, "{cmd}: an exec");
        let given = p.given();
        let pins = value_of(&given, "--pins").to_os_string();
        assert_eq!(given, p.defaults(chat, &pins), "{cmd}");
        // The pins are given by a descriptor x0ne holds on the directory it checked.
        let pins = pins.to_str().unwrap();
        assert!(
            pins.starts_with("/proc/self/fd/") && pins.ends_with("/pins.toml"),
            "{cmd}: {pins}"
        );
        assert_eq!(
            p.read(),
            (
                "# pins of x0ne-cvm-0.2.17\n".to_string(),
                "reference of x0ne-cvm-0.2.17\n".to_string()
            ),
            "{cmd}"
        );
        assert_eq!(mode_of(&p.memory()), 0o700, "{cmd}");
        assert_eq!(mode_of(&p.state()), 0o700, "{cmd}");
    }
    assert_eq!(
        fs::read_to_string(p.key()).unwrap(),
        format!("{TEST_KEY}\n")
    );
}

// An option the user gives is not given a second time, and its value is not looked at. With
// the four given, x0ne adds nothing but `--chat`, says nothing, and needs no HOME.
#[test]
fn an_option_the_user_gives_is_never_added() {
    let p = proxied();
    p.save_key();
    // A fake that reads no pins: the user's are a name here.
    p.i.fake(&p.i.dir, "x0ne-proxy", "real");
    let all = ["--gateway", "--key-file", "--pins", "--log-memory-dir"];
    for flag in all {
        p.i.clear();
        let user = [flag, "./theirs", "--listen", "127.0.0.1:1"];
        let out = p.run(&[&["proxy"][..], &user[..]].concat());
        assert_eq!(code(&out), 0, "{flag}: {}", stderr(&out));
        let given = p.given();
        assert_eq!(given[given.len() - 4..], os(&user), "{flag}");
        assert_eq!(
            given.iter().filter(|a| *a == flag).count(),
            1,
            "{flag}: {given:?}"
        );
        for other in all.iter().filter(|o| **o != flag) {
            assert_eq!(
                given.iter().filter(|a| a == other).count(),
                1,
                "{flag}: {given:?}"
            );
        }
    }
    let user = [
        "--gateway",
        "http://127.0.0.1:9",
        "--key-file",
        "k",
        "--pins",
        "p",
        "--log-memory-dir",
        "d",
    ];
    for (cmd, first) in [("chat", &["--chat"][..]), ("proxy", &[][..])] {
        p.i.clear();
        let mut c = p.i.command(&p.i.x0ne(), &[&[cmd][..], &user[..]].concat());
        c.env_remove("HOME");
        let out = run(c);
        assert_ok(&out, cmd);
        assert_eq!(p.given(), os(&[first, &user[..]].concat()), "{cmd}");
    }
    assert!(!p.i.root.join("d").exists() && !p.i.root.join("k").exists());
}

// `--follow` takes the place of `--pins`, and x0ne-proxy refuses the two together: with it, x0ne
// adds no pins and names none, installed or not. The other three are added as ever.
#[test]
fn a_service_followed_is_given_no_pins() {
    let p = proxied();
    p.save_key();
    // A fake that reads no pins.
    p.i.fake(&p.i.dir, "x0ne-proxy", "real");
    let user = ["--follow", "x0ne.co/service/inference"];
    for (cmd, chat) in [("chat", true), ("proxy", false)] {
        for installed in [true, false] {
            if !installed && p.pins.exists() {
                fs::rename(&p.pins, p.i.root.join("pins-away")).unwrap();
            }
            p.i.clear();
            let out = p.run(&[&[cmd][..], &user[..]].concat());
            assert_ok(&out, cmd);
            assert_eq!(stderr(&out), "", "{cmd}: no pins to name");
            let mut want = p.defaults(chat, OsStr::new("theirs"));
            let at = want.iter().position(|a| a == "--pins").unwrap();
            want.drain(at..at + 2);
            want.extend(os(&user));
            assert_eq!(p.given(), want, "{cmd}, pins installed: {installed}");
        }
        if !p.pins.exists() {
            fs::rename(p.i.root.join("pins-away"), &p.pins).unwrap();
        }
    }
}

// What the user gives after the command reaches x0ne-proxy byte for byte, after what x0ne adds.
#[test]
fn chat_and_proxy_hand_on_the_users_arguments_byte_for_byte() {
    let p = proxied();
    p.save_key();
    let odd: [&OsStr; 4] = [
        OsStr::from_bytes(b"caf\xe9"),
        OsStr::from_bytes(b"\xff\xfe-\x01"),
        OsStr::new(""),
        OsStr::new("--chat"),
    ];
    for cmd in ["chat", "proxy"] {
        p.i.clear();
        let mut args: Vec<&OsStr> = vec![OsStr::new(cmd)];
        args.extend(odd);
        let out = p.run(&args);
        assert_eq!(code(&out), 0, "{cmd}: {}", stderr(&out));
        let given = p.given();
        let want: Vec<OsString> = odd.iter().map(|a| a.to_os_string()).collect();
        assert_eq!(given[given.len() - odd.len()..], want, "{cmd}");
    }
}

// `--help` and `--version` first: x0ne-proxy gets the arguments as they are, and answers
// itself. Before its help, x0ne says on stdout what it adds; before its version, nothing.
// Neither needs a key, pins or a HOME.
#[test]
fn help_and_version_of_chat_and_proxy_are_x0ne_proxys() {
    let p = proxied();
    p.i.fake(&p.i.dir, "x0ne-proxy", "real");
    fs::remove_dir_all(p.i.dir.join("proxy")).unwrap();
    for cmd in ["chat", "proxy"] {
        for flag in ["--help", "-h"] {
            p.i.clear();
            let mut c = p.i.command(&p.i.x0ne(), &[cmd, flag, "more"]);
            c.env_remove("HOME");
            let out = run(c);
            assert_ok(&out, cmd);
            assert_eq!(p.given(), os(&[flag, "more"]), "{cmd} {flag}");
            let text = stdout(&out);
            for word in [
                "--gateway https://inference.x0ne.co",
                "--key-file",
                "--pins",
                "--log-memory-dir",
                "without showing it",
            ] {
                assert!(text.contains(word), "{cmd} {flag}: no {word:?} in:\n{text}");
            }
            assert!(
                text.ends_with(&format!("x0ne-proxy {FAKE_VERSION}\n")),
                "{cmd} {flag}: x0ne-proxy's own words come last:\n{text}"
            );
        }
        for flag in ["--version", "-V"] {
            p.i.clear();
            let mut c = p.i.command(&p.i.x0ne(), &[cmd, flag]);
            c.env_remove("HOME");
            let out = run(c);
            assert_ok(&out, cmd);
            assert_eq!(p.given(), os(&[flag]), "{cmd} {flag}");
            assert_eq!(stdout(&out), format!("x0ne-proxy {FAKE_VERSION}\n"));
        }
    }
}

// The first launch, on a terminal: x0ne asks for the key once, shows none of it, and saves it
// where x0ne-proxy reads it, in a file of mode 600 in a directory of mode 700, whatever the
// file mode mask. The terminal shows what is typed again afterwards. The next launch asks
// nothing.
#[test]
fn the_first_launch_asks_for_the_key_without_showing_it() {
    let test = "the_first_launch_asks_for_the_key_without_showing_it";
    let Some(term) = Terminal::open(test) else {
        return;
    };
    let p = proxied();
    let mut c = Command::new(fake_program());
    c.arg0(LAUNCH)
        .args(["umask=0", "--"])
        .arg(p.i.x0ne())
        .arg("chat")
        .current_dir(&p.i.root)
        .env_clear()
        .env("PATH", PATH)
        .env("HOME", &p.users);
    if let Some(profile) = profile_file() {
        c.env("LLVM_PROFILE_FILE", profile);
    }
    let child = term.spawn(c);
    assert!(term.shows(ASKED), "no question: {:?}", term.seen());
    assert!(!p.key().exists(), "a key file before any key");
    assert!(p.i.ran().is_empty(), "x0ne-proxy before the key");
    term.types(TEST_KEY);
    let status = ended(child);
    assert_eq!(status.code(), Some(0), "{:?}", term.seen());
    assert!(term.shows(&format!("x0ne-proxy {FAKE_VERSION}")));
    let seen = term.seen();
    assert!(!seen.contains(TEST_KEY), "the key was shown: {seen:?}");
    assert!(!seen.contains("notasecret"), "part of the key: {seen:?}");
    assert!(
        seen.contains(&q(&p.key())),
        "the file is not named: {seen:?}"
    );
    assert_eq!(
        fs::read_to_string(p.key()).unwrap(),
        format!("{TEST_KEY}\n")
    );
    assert_eq!(mode_of(&p.key()), 0o600);
    assert_eq!(mode_of(&p.config().join("x0ne")), 0o700);
    assert_eq!(mode_of(&p.config()), 0o700);
    let left: Vec<_> = fs::read_dir(p.config().join("x0ne"))
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(left, [OsString::from("key")], "only the key file is left");
    let given = p.given();
    assert_eq!(value_of(&given, "--key-file"), p.key().as_os_str());
    assert!(given.iter().all(|a| a != TEST_KEY), "{given:?}");
    let environ = p.i.record("real", "x0ne-proxy").environ;
    assert!(
        !environ
            .iter()
            .any(|e| e.windows(8).any(|w| w == b"x0ne-sk-")),
        "the key is in x0ne-proxy's environment"
    );
    assert!(term.echoes(), "the terminal no longer shows what is typed");

    // The next launch: the key is there, nothing is asked, with or without a terminal.
    p.i.clear();
    let out = p.run(&["chat"]);
    assert_eq!(code(&out), 0, "{}", stderr(&out));
    assert!(!stderr(&out).contains("API key"), "{}", stderr(&out));
    assert_eq!(value_of(&p.given(), "--key-file"), p.key().as_os_str());
}

// A signal that ends x0ne while it waits for the key: the terminal shows what is typed
// again, x0ne ends by that signal, no key file is left and x0ne-proxy does not run.
#[test]
fn a_signal_during_the_question_gives_the_terminal_back() {
    let test = "a_signal_during_the_question_gives_the_terminal_back";
    for sig in [SIGINT, SIGTERM, SIGHUP, SIGQUIT] {
        let Some(term) = Terminal::open(test) else {
            return;
        };
        let p = proxied();
        let child = term.spawn(p.command(&["proxy"]));
        assert!(term.shows(ASKED), "{sig}: no question: {:?}", term.seen());
        kill(i32::try_from(child.id()).unwrap(), sig);
        let status = ended(child);
        assert_eq!(status.signal(), Some(sig), "{sig}: {status:?}");
        assert!(term.echoes(), "{sig}: the terminal stayed silent");
        assert!(!p.key().exists(), "{sig}");
        assert!(p.i.ran().is_empty(), "{sig}: {:?}", p.i.ran());
    }
}

/// Waits until process `pid` is stopped, or runs again (`stopped` false): the state letter
/// of /proc/<pid>/stat, looked at 500 times, 10 ms apart.
fn is_stopped(pid: u32, stopped: bool) -> bool {
    (0..500).any(|_| {
        let stat = fs::read_to_string(format!("/proc/{pid}/stat")).unwrap_or_default();
        let state = stat
            .rsplit(')')
            .next()
            .and_then(|s| s.trim().chars().next());
        let seen = (state == Some('T')) == stopped;
        if !seen {
            std::thread::sleep(Duration::from_millis(10));
        }
        seen
    })
}

// x0ne stopped while it waits for the key, by Ctrl-Z or by SIGSTOP, twice, then continued
// by a shell that put the echo back, as bash does: the terminal shows what is typed while
// x0ne is stopped by Ctrl-Z, then x0ne hides it and asks again. The key never shows.
#[test]
fn a_stop_during_the_question_never_shows_the_key() {
    let test = "a_stop_during_the_question_never_shows_the_key";
    for sig in [SIGTSTP, SIGSTOP] {
        let Some(term) = Terminal::open(test) else {
            return;
        };
        let p = proxied();
        let mut c = p.command(&["chat"]);
        // A group of its own, as a shell gives a job: only such a group stops on SIGTSTP.
        c.process_group(0);
        let child = term.spawn(c);
        let pid = i32::try_from(child.id()).unwrap();
        for asked in 1..3 {
            assert!(term.asked(asked), "{sig}: {asked}: {:?}", term.seen());
            kill(pid, sig);
            assert!(is_stopped(child.id(), true), "{sig}: not stopped");
            if sig == SIGTSTP {
                assert!(term.echoes(), "{sig}: silent while x0ne is stopped");
            }
            term.echo_on();
            kill(pid, SIGCONT);
        }
        assert!(term.asked(3), "{sig}: not asked again: {:?}", term.seen());
        term.types(TEST_KEY);
        let status = ended(child);
        let seen = term.seen();
        assert_eq!(status.code(), Some(0), "{sig}: {seen:?}");
        assert!(!seen.contains("notasecret"), "{sig}: the key: {seen:?}");
        let saved = fs::read_to_string(p.key()).unwrap();
        assert_eq!(saved, format!("{TEST_KEY}\n"), "{sig}");
        assert!(term.echoes(), "{sig}: the terminal stayed silent");
    }
}

// Ctrl-Z where nothing can continue x0ne (its group has no parent in its session, the first
// program of a terminal for one): the kernel does not stop it. The key does not show either.
#[test]
fn a_stop_that_does_not_stop_never_shows_the_key() {
    let test = "a_stop_that_does_not_stop_never_shows_the_key";
    let Some(term) = Terminal::open(test) else {
        return;
    };
    let p = proxied();
    let mut c = p.command(&["chat"]);
    // SAFETY: setsid is async-signal-safe and touches no memory.
    unsafe {
        c.pre_exec(|| match setsid() {
            -1 => Err(std::io::Error::last_os_error()),
            _ => Ok(()),
        })
    };
    let child = term.spawn(c);
    assert!(term.asked(1), "no question: {:?}", term.seen());
    kill(i32::try_from(child.id()).unwrap(), SIGTSTP);
    assert!(term.asked(2), "not asked again: {:?}", term.seen());
    term.types(TEST_KEY);
    let status = ended(child);
    let seen = term.seen();
    assert_eq!(status.code(), Some(0), "{seen:?}");
    assert!(!seen.contains("notasecret"), "the key: {seen:?}");
}

// --help after other options is an answer too: x0ne's help, then x0ne-proxy's, and no key
// asked for or needed.
#[test]
fn help_after_other_options_asks_for_no_key() {
    let p = proxied();
    p.i.fake(&p.i.dir, "x0ne-proxy", "real");
    for flag in ["--help", "-h"] {
        p.i.clear();
        let out = p.run(&["chat", "--listen", "127.0.0.1:8627", flag]);
        assert_eq!(code(&out), 0, "{flag}: {}", stderr(&out));
        assert!(
            stdout(&out).contains("--key-file"),
            "{flag}: {}",
            stdout(&out)
        );
        assert_eq!(p.given(), [OsString::from("--help")], "{flag}");
        assert!(!p.config().exists(), "{flag}: made {:?}", p.config());
    }
}

// A signal that ends x0ne while it saves the key: the file it writes first, which holds the
// key under another name, is not left behind.
#[test]
fn a_signal_while_the_key_is_saved_leaves_no_second_file() {
    let test = "a_signal_while_the_key_is_saved_leaves_no_second_file";
    let names = |dir: &Path| -> Vec<OsString> {
        let all = fs::read_dir(dir).into_iter().flatten();
        all.filter_map(|e| Some(e.ok()?.file_name())).collect()
    };
    for round in 0..100 {
        let Some(term) = Terminal::open(test) else {
            return;
        };
        let p = proxied();
        let dir = p.config().join("x0ne");
        let child = term.spawn(p.command(&["chat"]));
        assert!(term.shows(ASKED), "no question: {:?}", term.seen());
        term.types(TEST_KEY);
        // Looked at without a pause: the file written first is renamed at once.
        let written = (0..2_000_000).any(|_| !names(&dir).is_empty());
        assert!(written, "round {round}: nothing was written");
        kill(i32::try_from(child.id()).unwrap(), SIGTERM);
        ended(child);
        let left = names(&dir);
        assert_eq!(left, [OsString::from("key")], "round {round}");
    }
}

// What is typed and is no key (another word, two words, nothing, a line too long) is not
// saved, not shown and not repeated: exit 2, one sentence, x0ne-proxy not run.
#[test]
fn what_is_typed_and_is_no_key_is_neither_saved_nor_shown() {
    let test = "what_is_typed_and_is_no_key_is_neither_saved_nor_shown";
    // Longer than a key is, shorter than a line of a terminal (4095 characters).
    let long = format!("x0ne-sk-a.{}", "b".repeat(2000));
    for typed in [
        "hunter2-my-password",
        "x0ne-sk-test0001 notasecret.x",
        "x0ne-sk-nodotinthisone",
        "",
        &long,
    ] {
        let Some(term) = Terminal::open(test) else {
            return;
        };
        let p = proxied();
        let child = term.spawn(p.command(&["chat"]));
        assert!(term.shows(ASKED), "no question: {:?}", term.seen());
        term.types(typed);
        let status = ended(child);
        assert_eq!(status.code(), Some(2), "{typed:?}: {:?}", term.seen());
        assert!(term.shows("nothing was saved"), "{:?}", term.seen());
        let seen = term.seen();
        if !typed.is_empty() {
            assert!(!seen.contains(typed), "{typed:?} was shown: {seen:?}");
        }
        assert!(!p.key().exists(), "{typed:?}");
        assert!(p.i.ran().is_empty(), "{typed:?}: {:?}", p.i.ran());
        assert!(term.echoes(), "{typed:?}: the terminal stayed silent");
    }
}

// No key yet and no terminal: nothing is read from stdin, nothing is written under HOME,
// x0ne-proxy does not run; exit 2, one sentence that names the file.
#[test]
fn without_a_terminal_a_missing_key_is_refused_in_one_sentence() {
    let p = proxied();
    for cmd in ["chat", "proxy"] {
        let mut c = p.command(&[cmd]);
        c.stdin(Stdio::piped());
        c.stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = spawn(&mut c);
        // A key on a pipe is not taken.
        let _ = writeln!(child.stdin.take().unwrap(), "{TEST_KEY}");
        let out = child.wait_with_output().unwrap();
        let named = q(&p.key());
        assert_refused(&out, 2, &[&named, "no terminal", "mode 600"], cmd);
        assert!(!p.config().exists(), "{cmd}: made {:?}", p.config());
        assert!(p.i.ran().is_empty(), "{cmd}: {:?}", p.i.ran());
    }
    // A terminal to type on, and the question sent elsewhere (2>file): not asked either.
    let test = "without_a_terminal_a_missing_key_is_refused_in_one_sentence";
    let Some(term) = Terminal::open(test) else {
        return;
    };
    let mut c = p.command(&["chat"]);
    c.stdin(Stdio::from(term.slave.try_clone().unwrap()));
    let out = run_within(c, Duration::from_secs(5))
        .unwrap_or_else(|o| panic!("waits for a key nobody is asked for: {:?}", stderr(&o)));
    assert_refused(&out, 2, &[&q(&p.key()), "no terminal"], "stderr elsewhere");
    assert!(!p.config().exists() && p.i.ran().is_empty());
    assert!(term.echoes(), "the terminal no longer shows what is typed");
}

// A key file that is there is x0ne-proxy's to read and to refuse: x0ne does not ask, and
// changes neither the file nor its mode.
#[test]
fn a_key_file_that_is_there_is_left_as_it_is() {
    let p = proxied();
    p.save_key();
    chmod(&p.key(), 0o644);
    let out = p.run(&["proxy"]);
    assert_eq!(code(&out), 0, "{}", stderr(&out));
    assert_eq!(value_of(&p.given(), "--key-file"), p.key().as_os_str());
    assert_eq!(mode_of(&p.key()), 0o644);
    // A link there too: x0ne-proxy opens no link, and says so itself.
    fs::remove_file(p.key()).unwrap();
    symlink("/nowhere", p.key()).unwrap();
    p.i.clear();
    let out = p.run(&["proxy"]);
    assert_eq!(code(&out), 0, "{}", stderr(&out));
    assert_eq!(value_of(&p.given(), "--key-file"), p.key().as_os_str());
    assert!(fs::symlink_metadata(p.key()).unwrap().is_symlink());
}

// The directory of the key, or of the log memory, that another account can write: no key is
// asked for or saved there, x0ne-proxy does not run; 126, the chmod named.
#[test]
fn a_directory_of_the_users_that_others_can_write_is_refused() {
    let p = proxied();
    let dir = p.config().join("x0ne");
    fs::create_dir_all(&dir).unwrap();
    chmod(&dir, 0o777);
    let fix = format!("chmod go-w '{}'", dir.display());
    assert_refused(&p.run(&["chat"]), 126, &[&q(&dir), &fix], "the key's");
    assert!(!p.key().exists());

    let p = proxied();
    p.save_key();
    fs::create_dir_all(p.memory()).unwrap();
    chmod(&p.memory(), 0o775);
    let fix = format!("chmod go-w '{}'", p.memory().display());
    let named = q(&p.memory());
    assert_refused(&p.run(&["chat"]), 126, &[&named, &fix], "the log memory's");
    assert!(p.i.ran().is_empty(), "{:?}", p.i.ran());
}

// XDG_CONFIG_HOME and XDG_STATE_HOME, when absolute, take the place of ~/.config and
// ~/.local/state, as for x0ne-run; a relative one is not read. Without them and without an
// absolute HOME, the two paths have no place: exit 2, the two options named.
#[test]
fn the_key_and_the_log_memory_go_where_xdg_says_or_under_home() {
    let p = proxied();
    let (config, state) = (p.i.root.join("xc"), p.i.root.join("xs"));
    fs::create_dir_all(config.join("x0ne")).unwrap();
    chmod(&config.join("x0ne"), 0o700);
    fs::write(config.join("x0ne/key"), format!("{TEST_KEY}\n")).unwrap();
    chmod(&config.join("x0ne/key"), 0o600);
    let mut c = p.command(&["proxy"]);
    c.env("XDG_CONFIG_HOME", &config)
        .env("XDG_STATE_HOME", &state);
    let out = run(c);
    assert_eq!(code(&out), 0, "{}", stderr(&out));
    let given = p.given();
    assert_eq!(value_of(&given, "--key-file"), config.join("x0ne/key"));
    assert_eq!(
        value_of(&given, "--log-memory-dir"),
        state.join("x0ne/log-memory")
    );
    assert!(!p.config().exists() && !p.state().exists());

    p.i.clear();
    p.save_key();
    let mut c = p.command(&["proxy"]);
    c.env("XDG_CONFIG_HOME", "xc").env("XDG_STATE_HOME", "xs");
    let out = run(c);
    assert_eq!(code(&out), 0, "{}", stderr(&out));
    assert_eq!(value_of(&p.given(), "--key-file"), p.key().as_os_str());
    assert_eq!(
        value_of(&p.given(), "--log-memory-dir"),
        p.memory().as_os_str()
    );

    for home in [None, Some(""), Some("home")] {
        p.i.clear();
        let mut c = p.i.command(&p.i.x0ne(), &["chat"]);
        match home {
            Some(h) => c.env("HOME", h),
            None => c.env_remove("HOME"),
        };
        let out = run(c);
        assert_refused(&out, 2, &["HOME", "--key-file"], &format!("{home:?}"));
        assert!(p.i.ran().is_empty(), "{home:?}: {:?}", p.i.ran());
    }
}

// The pins x0ne takes are those of the newest image installed: the directory
// x0ne-cvm-<n>.<n>.<n> of proxy/pins with the highest three numbers, read as numbers. A name
// of another form is not an image's, and is not looked at.
#[test]
fn the_pins_are_those_of_the_newest_image_installed() {
    let p = proxied();
    p.save_key();
    pins_of(&p.pins, "x0ne-cvm-0.10.0");
    for other in [
        "x0ne-cvm-0.10.1-rc1",
        "x0ne-cvm-9",
        "x0ne-cvm-9.9",
        "x0ne-cvm-9.9.9.9",
        "x0ne-cvm-9.9.x",
        "x0ne-cvm-+9.9.9",
        "other-9.9.9",
        "notes",
    ] {
        let dir = pins_of(&p.pins, other);
        // Not looked at: one that x0ne would refuse changes nothing.
        chmod(&dir, 0o777);
    }
    write_file(&p.pins.join("README"), "a file among the images\n");
    let out = p.run(&["proxy"]);
    assert_eq!(code(&out), 0, "{}", stderr(&out));
    assert!(
        stderr(&out).starts_with("x0ne: pins of image x0ne-cvm 0.10.0, installed with this x0ne."),
        "{}",
        stderr(&out)
    );
    assert_eq!(p.read().0, "# pins of x0ne-cvm-0.10.0\n");
    assert_eq!(p.read().1, "reference of x0ne-cvm-0.10.0\n");
}

// Pins that another account could change are refused, each directory from x0ne's own down
// to the files: 126, one sentence that names what is wrong, and x0ne-proxy does not run. A
// link is never followed.
#[test]
fn pins_that_another_account_could_change_are_refused() {
    let image = "x0ne-cvm-0.2.17";
    let cases: [(&str, u32, &str); 6] = [
        ("proxy", 0o775, "chmod go-w"),
        ("proxy/pins", 0o757, "chmod go-w"),
        ("proxy/pins/x0ne-cvm-0.2.17", 0o775, "chmod go-w"),
        ("proxy/pins/x0ne-cvm-0.2.17/pins.toml", 0o664, "chmod go-w"),
        ("proxy/pins/x0ne-cvm-0.2.17/m", 0o777, "chmod go-w"),
        (
            "proxy/pins/x0ne-cvm-0.2.17/m/reference.json",
            0o646,
            "chmod go-w",
        ),
    ];
    for (below, mode, fix) in cases {
        let p = proxied();
        p.save_key();
        let path = p.i.dir.join(below);
        chmod(&path, mode);
        let out = p.run(&["chat"]);
        assert_refused(&out, 126, &[&q(&path), "group or others", fix], below);
        assert!(p.i.ran().is_empty(), "{below}: {:?}", p.i.ran());
    }
    // A link where a directory or a file of the pins goes, even to pins that would pass.
    for below in [
        "proxy",
        "proxy/pins",
        image,
        "pins.toml",
        "m",
        "m/reference.json",
    ] {
        let p = proxied();
        p.save_key();
        let path = match below {
            "proxy" | "proxy/pins" => p.i.dir.join(below),
            _ if below == image => p.pins.join(image),
            _ => p.pins.join(image).join(below),
        };
        let kept = p.i.root.join("kept");
        fs::rename(&path, &kept).unwrap();
        symlink(&kept, &path).unwrap();
        let out = p.run(&["chat"]);
        assert_refused(&out, 126, &[&q(&path), "symbolic link"], below);
        assert!(p.i.ran().is_empty(), "{below}: {:?}", p.i.ran());
    }
    // A directory deeper than a model's, and a file that is no regular file.
    let p = proxied();
    p.save_key();
    let deep = mkdir(&p.pins.join(image).join("m").join("deeper"));
    assert_refused(
        &p.run(&["chat"]),
        126,
        &[&q(&deep), "a directory"],
        "deeper",
    );
    fs::remove_dir(&deep).unwrap();
    let fifo = p.pins.join(image).join("m").join("pipe");
    assert!(Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .unwrap()
        .success());
    let out = run_within(p.command(&["chat"]), Duration::from_secs(5))
        .unwrap_or_else(|o| panic!("held by a pipe: {:?}", stderr(&o)));
    assert_refused(&out, 126, &[&q(&fifo), "not a regular file"], "a pipe");
    assert!(p.i.ran().is_empty(), "{:?}", p.i.ran());
}

// No pins next to x0ne (an install without x0ne-proxy's files, or pins of no image): 127,
// one sentence that names the directory and `--pins`; nothing asked, nothing made under HOME.
#[test]
fn no_pins_installed_is_said_in_one_sentence() {
    for gone in ["proxy", "proxy/pins", "images", "pins.toml"] {
        let p = proxied();
        match gone {
            "images" => {
                for image in ["x0ne-cvm-0.2.9", "x0ne-cvm-0.2.17"] {
                    fs::remove_dir_all(p.pins.join(image)).unwrap();
                }
            }
            "pins.toml" => fs::remove_file(p.pins.join("x0ne-cvm-0.2.17/pins.toml")).unwrap(),
            _ => fs::remove_dir_all(p.i.dir.join(gone)).unwrap(),
        }
        let out = p.run(&["chat"]);
        assert_refused(&out, 127, &[&q(&p.pins), "--pins"], gone);
        assert!(!p.config().exists() && !p.state().exists(), "{gone}");
        assert!(p.i.ran().is_empty(), "{gone}: {:?}", p.i.ran());
    }
}

// x0ne-proxy is checked before anything else: one that is missing or refused is said first,
// and nothing is asked, read or made for it.
#[test]
fn x0ne_proxy_is_checked_before_anything_is_asked_or_made() {
    let p = proxied();
    let program = p.i.dir.join("x0ne-proxy");
    chmod(&program, 0o775);
    for cmd in ["chat", "proxy"] {
        let out = p.run(&[cmd]);
        assert_refused(&out, 126, &[&q(&program), "chmod go-w"], cmd);
    }
    fs::remove_file(&program).unwrap();
    for cmd in ["chat", "proxy"] {
        let out = p.run(&[cmd]);
        assert_refused(&out, 127, &[&q(&program), "is not installed"], cmd);
        let out = p.run(&[cmd, "--help"]);
        assert_refused(&out, 127, &[&q(&program)], cmd);
    }
    assert!(!p.config().exists() && !p.state().exists());
    assert!(p.i.ran().is_empty(), "{:?}", p.i.ran());
}

// A copy of x0ne under x0ne-proxy's name is given an option first, never a command: it
// answers and ends, and never runs itself again.
#[test]
fn a_copy_of_x0ne_as_x0ne_proxy_ends() {
    let p = proxied();
    p.save_key();
    copy_exe(&p.i.x0ne(), &p.i.dir.join("x0ne-proxy"));
    for args in [&["chat"][..], &["proxy"], &["proxy", "--version"]] {
        let out = run_within(p.command(args), Duration::from_secs(5))
            .unwrap_or_else(|o| panic!("{args:?}: still running: {:?}", stderr(&o)));
        assert!(matches!(code(&out), 0 | 2), "{args:?}: {}", stderr(&out));
    }
    let left = running_from(&p.i.dir);
    assert!(left.is_empty(), "still running from the install: {left:?}");
}
