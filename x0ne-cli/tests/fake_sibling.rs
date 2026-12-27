//! A fake sibling for tests/front.rs. x0ne runs only ELF programs, so the fakes are this
//! program, copied under a sibling's name. Run under a name that starts with `x0ne-`, it does
//! what the file `<its own path>.fake` says; run by `cargo test` under its own name, it does
//! nothing and exits 0. Run with `x0ne-test-launch` as argv[0], it is the launcher of the
//! tests (`launch`).
//!
//! No Rust runtime runs before `main` (`#![no_main]`): std's would set SIGPIPE to ignored and
//! catch SIGSEGV and SIGBUS, and the signal state the fake records would then be partly its
//! own. (std still collects the arguments: glibc hands them to its `.init_array` function.)
//!
//! `<its own path>.fake`, one `key=value` per line:
//! - `record=<prefix>`: writes `<prefix>.args` (one argument per line), `.environ`, `.stdin`
//!   (the target of its fd 0), `.signals` (the SigBlk, SigIgn and SigCgt lines of
//!   /proc/self/status, as it started), then `.pid`, before anything else;
//! - `act=answer` (the default): prints `<name> 9.9.9-test`, exits 0;
//! - `act=exit:<code>`: prints `its own words` on stderr, exits `<code>`;
//! - `act=print:<code>:<line>`: prints `<line>` (nothing if empty), exits `<code>`;
//! - `act=sleep`: sleeps 60 s;
//! - `act=fork-sleep`: starts `sleep 60`, writes its PID to `<prefix>.child`, waits for it;
//! - `act=leave-group`: joins the process group of its parent, then sleeps 60 s;
//! - `act=wait-go`: waits up to 20 s for the file `<prefix>.go` to exist, then answers;
//! - `act=read-pins`: reads the file its `--pins` argument names, and `m/reference.json` next
//!   to it, as x0ne-proxy reads a pins file and the files it names; writes them as
//!   `<prefix>.pins` and `<prefix>.pinned`, then answers.
#![no_main]

use std::ffi::{c_char, c_int, OsString};
use std::fs;
use std::io::Write;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Command;
use std::ptr;
use std::time::{Duration, Instant};

/// argv[0] that makes this program the launcher.
const LAUNCH: &str = "x0ne-test-launch";
const SIGKILL: i32 = 9;
const SIGSTOP: i32 = 19;
const SIG_DFL: usize = 0;
const SIG_IGN: usize = 1;
const SIG_SETMASK: i32 = 2;

/// glibc's sigset_t: 1024 bits.
#[repr(C)]
struct SigSet([u64; 16]);

unsafe extern "C" {
    // Process groups, which std does not offer. No pointer.
    safe fn getppid() -> i32;
    safe fn getpgid(pid: i32) -> i32;
    safe fn setpgid(pid: i32, pgid: i32) -> i32;
    // The launcher's `umask=<octal>`. No pointer.
    safe fn umask(mask: u32) -> u32;
    // These take a handler or a pointer: unsafe.
    fn signal(sig: i32, handler: usize) -> usize;
    fn sigemptyset(set: *mut SigSet) -> i32;
    fn sigaddset(set: *mut SigSet, sig: i32) -> i32;
    fn pthread_sigmask(how: i32, set: *const SigSet, old: *mut SigSet) -> i32;
}

/// The C entry point, called by glibc with nothing of Rust's run before it. A panic must not
/// unwind out of it (that aborts, and an abort dumps core): it ends the fake with 101.
#[unsafe(no_mangle)]
pub extern "C" fn main(_argc: c_int, _argv: *const *const c_char) -> c_int {
    // Read before anything else runs.
    let signals = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let code = std::panic::catch_unwind(|| fake(&signals)).unwrap_or(101);
    let _ = std::io::stdout().flush();
    code
}

fn fake(status: &str) -> c_int {
    let mut args = std::env::args_os();
    if args.next().is_some_and(|a| a == LAUNCH) {
        launch(args);
    }
    let exe = fs::read_link("/proc/self/exe").expect("/proc/self/exe");
    let name = exe
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if !name.starts_with("x0ne-") {
        return 0;
    }
    let mut conf_path = exe.into_os_string();
    conf_path.push(".fake");
    let conf = fs::read_to_string(&conf_path).unwrap_or_default();
    let get = |key: &str| {
        conf.lines()
            .find_map(|l| l.strip_prefix(key)?.strip_prefix('='))
    };
    let record = get("record");
    if let Some(prefix) = record {
        let write = |ext: &str, bytes: &[u8]| {
            fs::write(format!("{prefix}.{ext}"), bytes)
                .unwrap_or_else(|e| panic!("{prefix}.{ext}: {e}"));
        };
        let mut args = Vec::new();
        for a in std::env::args_os().skip(1) {
            args.extend_from_slice(a.as_bytes());
            args.push(b'\n');
        }
        write("args", &args);
        write(
            "environ",
            &fs::read("/proc/self/environ").unwrap_or_default(),
        );
        let stdin = fs::read_link("/proc/self/fd/0")
            .map(|p| p.into_os_string().into_vec())
            .unwrap_or_default();
        write("stdin", &stdin);
        let signals: String = status
            .lines()
            .filter(|l| {
                ["SigBlk:", "SigIgn:", "SigCgt:"]
                    .iter()
                    .any(|k| l.starts_with(k))
            })
            .map(|l| format!("{l}\n"))
            .collect();
        write("signals", signals.as_bytes());
        // Last: the tests wait for it.
        write("pid", format!("{}\n", std::process::id()).as_bytes());
    }
    let act = get("act").unwrap_or("answer");
    let answer = || {
        println!("{name} 9.9.9-test");
        0
    };
    if act == "answer" {
        answer()
    } else if let Some(code) = act.strip_prefix("exit:") {
        eprintln!("its own words");
        code.parse::<c_int>().expect("exit:<code>")
    } else if let Some(rest) = act.strip_prefix("print:") {
        let (code, line) = rest.split_once(':').expect("print:<code>:<line>");
        if !line.is_empty() {
            println!("{line}");
        }
        code.parse::<c_int>().expect("print:<code>")
    } else if act == "leave-group" {
        assert_eq!(setpgid(0, getpgid(getppid())), 0, "setpgid");
        std::thread::sleep(Duration::from_secs(60));
        0
    } else if act == "sleep" {
        std::thread::sleep(Duration::from_secs(60));
        0
    } else if act == "fork-sleep" {
        let mut child = Command::new("sleep").arg("60").spawn().expect("sleep");
        let prefix = record.expect("fork-sleep needs record=");
        fs::write(format!("{prefix}.child"), format!("{}\n", child.id())).expect("child");
        let _ = child.wait();
        0
    } else if act == "read-pins" {
        let prefix = record.expect("read-pins needs record=");
        let mut args = std::env::args_os().skip(1);
        let pins = args
            .by_ref()
            .skip_while(|a| a != "--pins")
            .nth(1)
            .expect("read-pins: no --pins");
        let pins = Path::new(&pins);
        let read = |p: &Path| fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        fs::write(format!("{prefix}.pins"), read(pins)).expect("pins");
        let named = pins.parent().expect("a directory").join("m/reference.json");
        fs::write(format!("{prefix}.pinned"), read(&named)).expect("pinned");
        answer()
    } else if act == "wait-go" {
        let go = format!("{}.go", record.expect("wait-go needs record="));
        let t0 = Instant::now();
        while !Path::new(&go).exists() && t0.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(10));
        }
        answer()
    } else {
        panic!("unknown act={act}");
    }
}

/// `x0ne-test-launch [ignore=<n>|block=<n>|umask=<octal>]... -- <program> [args]`: every
/// signal at its default and none blocked, the state of a shell started from a terminal; then
/// the signals named ignored, and blocked, and the file mode mask set; then an exec of `program` (which keeps both, as std's exec
/// keeps the signal mask and an ignored signal stays ignored across execve). The tests then do
/// not depend on how they were started (nohup, `&`, a CI runner).
fn launch(mut args: impl Iterator<Item = OsString>) -> ! {
    let mut ignore = Vec::new();
    let mut block = Vec::new();
    for a in args.by_ref() {
        let a = a.into_string().expect("launch: a UTF-8 option");
        if a == "--" {
            break;
        }
        let (key, n) = a.split_once('=').expect("launch: ignore=<n> or block=<n>");
        if key == "umask" {
            umask(u32::from_str_radix(n, 8).expect("launch: an octal mask"));
            continue;
        }
        let n: i32 = n.parse().expect("launch: a signal number");
        match key {
            "ignore" => ignore.push(n),
            "block" => block.push(n),
            _ => panic!("launch: {a}"),
        }
    }
    for sig in (1..=64).filter(|s| ![SIGKILL, SIGSTOP].contains(s)) {
        // SAFETY: SIG_DFL is a disposition any signal may take; glibc refuses its own two
        // (32 and 33) with EINVAL, which changes nothing.
        unsafe { signal(sig, SIG_DFL) };
    }
    for &sig in &ignore {
        // SAFETY: SIG_IGN is a disposition the signals the tests name may take.
        unsafe { signal(sig, SIG_IGN) };
    }
    let mut set = SigSet([0; 16]);
    // SAFETY: `set` is a sigset_t that outlives the calls; a null `old` is allowed.
    unsafe {
        sigemptyset(&mut set);
        for &sig in &block {
            sigaddset(&mut set, sig);
        }
        pthread_sigmask(SIG_SETMASK, &set, ptr::null_mut());
    }
    let program = args.next().expect("launch: no program after --");
    let e = Command::new(program).args(args).exec();
    panic!("launch: {e}");
}
