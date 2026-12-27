//! What x0ne needs from the C library and std does not offer: run the very file it checked
//! (`fexecve`), signal a process group, end the probe of `x0ne --version` with x0ne when a
//! signal ends x0ne, read one line from a terminal that does not show it, and hand a
//! descriptor on to the program it becomes. The constants are those of Linux on x86_64 and
//! aarch64, 64-bit and little-endian; any other target fails to build.
//!
//! x0ne hands its caller's signal state on to a sibling and to a probe as std's Command does
//! since Rust 1.66 (rust-lang/rust#101077): the signal mask unchanged, SIGPIPE back to its
//! default (std's runtime ignores it in x0ne), every other disposition as the caller left it,
//! but SIGCHLD, at its default for a probe (`Probing`). No signal is blocked around a spawn or
//! an exec; `Probing::start` blocks four for an instant, before any probe exists, and
//! `without_ending` blocks them on the main thread for an instant, once the probe is spawned,
//! around the start of the thread that reads it, which keeps them blocked, and while x0ne
//! saves a key, before it becomes x0ne-proxy.

use std::ffi::{c_char, CString, OsString};
use std::fs::File;
use std::io::{self, BufRead, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::process::{Child, Command, ExitStatus};
use std::ptr;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicUsize, Ordering::SeqCst,
};

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    target_pointer_width = "64",
    target_endian = "little"
)))]
compile_error!(
    "x0ne knows the C constants of Linux on x86_64 and aarch64 only, 64-bit and little-endian"
);

/// open(2): no blocking on a FIFO swapped in for the sibling.
pub const O_NONBLOCK: i32 = 0o4000;
/// open(2): a symbolic link swapped in for the sibling is not followed.
#[cfg(target_arch = "x86_64")]
pub const O_NOFOLLOW: i32 = 0o400_000;
#[cfg(target_arch = "aarch64")]
pub const O_NOFOLLOW: i32 = 0o100_000;
/// open(2): the directory of the siblings, held to look them up in, never read.
pub const O_PATH: i32 = 0o10_000_000;
/// open(2): that descriptor is a directory's.
#[cfg(target_arch = "x86_64")]
pub const O_DIRECTORY: i32 = 0o200_000;
#[cfg(target_arch = "aarch64")]
pub const O_DIRECTORY: i32 = 0o40_000;

const SIGHUP: i32 = 1;
const SIGINT: i32 = 2;
const SIGQUIT: i32 = 3;
const SIGKILL: i32 = 9;
const SIGPIPE: i32 = 13;
const SIGTERM: i32 = 15;
const SIGCHLD: i32 = 17;
const SIGCONT: i32 = 18;
const SIGTSTP: i32 = 20;
/// Dispositions of signal(2).
const SIG_DFL: usize = 0;
const SIG_IGN: usize = 1;
/// Operations of pthread_sigmask(3).
const SIG_BLOCK: i32 = 0;
const SIG_UNBLOCK: i32 = 1;
const SIG_SETMASK: i32 = 2;

/// The signals that end x0ne, by a terminal (Ctrl-C, Ctrl-\, hangup) or a supervisor.
const ENDING: [i32; 4] = [SIGHUP, SIGINT, SIGQUIT, SIGTERM];
/// The signals `hidden_line` handles: those, a stop by the terminal (Ctrl-Z), and the
/// signal that continues x0ne after any stop.
const ASKING: [i32; 6] = [SIGHUP, SIGINT, SIGQUIT, SIGTERM, SIGTSTP, SIGCONT];

/// c_lflag of termios(3): show what is typed; show a line feed even so.
const ECHO: u32 = 0o10;
const ECHONL: u32 = 0o100;
/// When tcsetattr(3) applies: now; or once what was written is sent, what was typed and not
/// read dropped.
const TCSANOW: i32 = 0;
const TCSAFLUSH: i32 = 2;

/// glibc's struct termios on Linux: four flag words, the line discipline, 32 control
/// characters, two speeds.
#[repr(C)]
#[derive(Clone, Copy)]
struct Termios {
    iflag: u32,
    oflag: u32,
    cflag: u32,
    lflag: u32,
    line: u8,
    cc: [u8; 32],
    ispeed: u32,
    ospeed: u32,
}

impl Termios {
    /// What tcgetattr(3) fills.
    const BLANK: Termios = Termios {
        iflag: 0,
        oflag: 0,
        cflag: 0,
        lflag: 0,
        line: 0,
        cc: [0; 32],
        ispeed: 0,
        ospeed: 0,
    };
}

/// glibc's sigset_t: 1024 bits.
#[repr(C)]
struct SigSet([u64; 16]);

unsafe extern "C" {
    safe fn geteuid() -> u32;
    safe fn kill(pid: i32, sig: i32) -> i32;
    safe fn raise(sig: i32) -> i32;
    safe fn dup(fd: i32) -> i32;
    safe fn close(fd: i32) -> i32;
    // These take a pointer, or a handler: each call says why it is sound.
    fn signal(sig: i32, handler: usize) -> usize;
    fn sigemptyset(set: *mut SigSet) -> i32;
    fn sigaddset(set: *mut SigSet, sig: i32) -> i32;
    fn pthread_sigmask(how: i32, set: *const SigSet, old: *mut SigSet) -> i32;
    fn fexecve(fd: i32, argv: *const *const c_char, envp: *const *const c_char) -> i32;
    fn tcgetattr(fd: i32, termios: *mut Termios) -> i32;
    fn tcsetattr(fd: i32, when: i32, termios: *const Termios) -> i32;
    fn write(fd: i32, from: *const u8, len: usize) -> isize;
    safe fn __errno_location() -> *mut i32;
    // Mutable: glibc's setenv may replace it (nothing in x0ne calls it).
    static mut environ: *const *const c_char;
}

/// The effective user ID.
pub fn euid() -> u32 {
    geteuid()
}

impl SigSet {
    fn of(signals: &[i32]) -> SigSet {
        let mut set = SigSet([0; 16]);
        // SAFETY: `set` is a sigset_t that outlives both calls; each number is a signal.
        unsafe {
            sigemptyset(&mut set);
            for &sig in signals {
                sigaddset(&mut set, sig);
            }
        }
        set
    }
}

/// Applies `how` with `set` to this thread's signal mask; returns the mask it replaced. Used
/// by `Probing::start` and `without_ending`, which put the mask back.
fn mask(how: i32, set: &SigSet) -> SigSet {
    let mut old = SigSet([0; 16]);
    // SAFETY: `set` and `old` are sigset_t values that outlive the call.
    unsafe { pthread_sigmask(how, set, &mut old) };
    old
}

/// Replaces x0ne with the program open as `file`, the one x0ne checked: by `fexecve`, so no
/// other file can take its place, and nothing goes to /bin/sh (glibc's execvp does that with
/// a file the kernel refuses). argv is `path` then `args`; the environment is x0ne's, as it
/// is. As std's Command::exec does since Rust 1.66 (rust-lang/rust#101077), the program
/// starts with x0ne's signal mask, which is its caller's (x0ne never changes it on this path),
/// and SIGPIPE back to its default: std's runtime ignores SIGPIPE before `main`, and an
/// ignored signal stays ignored across execve. Every other disposition is the caller's: a
/// signal ignored stays ignored, and the handlers std's runtime installed (SIGSEGV, SIGBUS)
/// do not survive execve. Returns only if the exec failed, with SIGPIPE put back.
pub fn exec(file: &File, path: &Path, args: &[OsString]) -> io::Error {
    let words = std::iter::once(path.as_os_str()).chain(args.iter().map(OsString::as_os_str));
    let Ok(argv) = words
        .map(|w| CString::new(w.as_bytes()))
        .collect::<Result<Vec<CString>, _>>()
    else {
        return io::Error::new(io::ErrorKind::InvalidInput, "an argument holds a NUL byte");
    };
    let mut argv_ptrs: Vec<*const c_char> = argv.iter().map(|w| w.as_ptr()).collect();
    argv_ptrs.push(ptr::null());
    // SAFETY: SIG_DFL is a disposition SIGPIPE may take.
    let old_pipe = unsafe { signal(SIGPIPE, SIG_DFL) };
    // SAFETY: `argv_ptrs` is a null-terminated array of NUL-terminated strings that `argv`
    // owns until the call returns; `environ` is this process's environment, null-terminated,
    // which nothing in x0ne changes; the descriptor is `file`'s, open.
    unsafe { fexecve(file.as_raw_fd(), argv_ptrs.as_ptr(), environ) };
    let e = io::Error::last_os_error();
    // SAFETY: `old_pipe` is the disposition signal() returned for SIGPIPE.
    unsafe { signal(SIGPIPE, old_pipe) };
    e
}

/// What `on_signal` knows of the probe in progress: its process group (its PID: the probe
/// leads it), NONE, or BUSY while x0ne starts or reaps a probe and its number is in doubt.
static PROBE: AtomicI32 = AtomicI32::new(NONE);
const NONE: i32 = 0;
const BUSY: i32 = -1;
/// The last signal `on_signal` took, 0 if none: the one x0ne ends by once a BUSY section is
/// over (`settle`).
static PENDING: AtomicI32 = AtomicI32::new(0);

/// The handler of ENDING while x0ne probes. It records the signal, then reads PROBE: a probe
/// known, or none, it ends both (`end`); BUSY, it returns, and the main thread ends them once
/// the probe is known (`settle`). Async-signal-safe: atomics, kill, signal and raise.
extern "C" fn on_signal(sig: i32) {
    PENDING.store(sig, SeqCst);
    let group = PROBE.load(SeqCst);
    if group != BUSY {
        end(sig, group);
    }
}

/// Kills the probe of process group `group`, if there is one, and the probe itself, which
/// may have left that group; then ends x0ne by `sig`, as the caller expects of that signal.
fn end(sig: i32, group: i32) {
    if group > 1 {
        kill(-group, SIGKILL);
        kill(group, SIGKILL);
    }
    // SAFETY: SIG_DFL is a disposition any of ENDING may take.
    unsafe { signal(sig, SIG_DFL) };
    // In on_signal, `sig` is blocked until the handler returns, then delivered; on the main
    // thread, which does not block it (it blocks nothing its caller did not; only the reader
    // threads, which run nothing, block more, `without_ending`), it is delivered now.
    //
    // Either way x0ne ends, unless it is the init of a PID namespace, where a default
    // disposition is ignored: it then carries on, the probe killed.
    raise(sig);
    PENDING.store(0, SeqCst);
}

/// Ends a BUSY section: `group` becomes what on_signal knows, then a signal on_signal took
/// during the section ends the probe and x0ne. Both sides write, then read the other's
/// variable, all SeqCst: on_signal sees `group`, or this sees the signal, or both. None is
/// lost.
fn settle(group: i32) {
    PROBE.store(group, SeqCst);
    let sig = PENDING.swap(0, SeqCst);
    if sig != 0 {
        end(sig, group);
    }
}

/// While it lives, x0ne is probing: SIGCHLD is at its default (a caller may leave it ignored,
/// and the kernel would then reap each probe before x0ne reads its status), and ENDING goes
/// to `on_signal`, except a signal the caller ignores (nohup, a background job), which stays
/// ignored. Dropped, ENDING is put back as it was.
pub struct Probing {
    previous: [usize; 4],
}

impl Probing {
    pub fn start() -> Probing {
        // Blocked during the change, then the caller's mask back, before any probe exists: a
        // signal the caller ignores cannot reach on_signal in between.
        let callers = mask(SIG_BLOCK, &SigSet::of(&ENDING));
        // SAFETY: SIG_DFL is a disposition SIGCHLD may take.
        unsafe { signal(SIGCHLD, SIG_DFL) };
        let previous = ENDING.map(|sig| {
            // SAFETY: on_signal is an extern "C" fn(i32) that calls async-signal-safe
            // functions only.
            let old = unsafe { signal(sig, on_signal as extern "C" fn(i32) as usize) };
            if old == SIG_IGN {
                // SAFETY: SIG_IGN is a disposition any of ENDING may take. A signal that
                // came while blocked is discarded, as an ignored one.
                unsafe { signal(sig, SIG_IGN) };
            }
            old
        });
        mask(SIG_SETMASK, &callers);
        Probing { previous }
    }
}

impl Drop for Probing {
    fn drop(&mut self) {
        for (sig, old) in ENDING.into_iter().zip(self.previous) {
            // SAFETY: `old` is the disposition signal() returned for `sig`.
            unsafe { signal(sig, old) };
        }
    }
}

/// Runs `start` with ENDING blocked on the calling thread, then puts its mask back, even if
/// `start` panics. A thread `start` creates keeps the block (a new thread starts with its
/// creator's mask), so a signal sent to x0ne, which the kernel hands to any thread that does
/// not block it, reaches on_signal on the main thread only: on_signal then interrupts the
/// thread that reaps the probes, never runs beside it, and cannot kill by the number of a
/// probe that thread has just reaped. Called once the probe is spawned: a probe starts with
/// the caller's mask.
pub fn without_ending<T>(start: impl FnOnce() -> T) -> T {
    struct Back(SigSet);
    impl Drop for Back {
        fn drop(&mut self) {
            mask(SIG_SETMASK, &self.0);
        }
    }
    let _back = Back(mask(SIG_BLOCK, &SigSet::of(&ENDING)));
    start()
}

/// Starts `command`, a probe in a process group of its own, with the caller's signal mask (no
/// signal is blocked around the spawn: std passes the calling thread's mask on). A signal that
/// comes while its number is not known yet ends it, and x0ne, as soon as it is (`settle`).
pub fn spawn_probe(command: &mut Command) -> io::Result<Child> {
    PROBE.store(BUSY, SeqCst);
    let spawned = command.spawn();
    let group = spawned
        .as_ref()
        .ok()
        .and_then(|child| i32::try_from(child.id()).ok())
        .filter(|&p| p > 1)
        .unwrap_or(NONE);
    settle(group);
    spawned
}

/// `child.try_wait()`, in a BUSY section: once the probe is reaped, its number may go to
/// another process, so on_signal never kills by it while it may be reaped, and forgets it
/// once it is.
pub fn try_reap(child: &mut Child) -> io::Result<Option<ExitStatus>> {
    let group = PROBE.swap(BUSY, SeqCst);
    let reaped = child.try_wait();
    settle(if matches!(reaped, Ok(None)) {
        group
    } else {
        NONE
    });
    reaped
}

/// Kills the probe's process group, and the probe itself, which may have left that group;
/// then reaps it. on_signal forgets it before the reap: until then, its number is its own.
pub fn kill_probe(child: &mut Child) {
    let group = PROBE.load(SeqCst);
    if group > 1 {
        kill(-group, SIGKILL);
    }
    let _ = child.kill();
    PROBE.store(NONE, SeqCst);
    let _ = child.wait();
}

/// A descriptor of what `file` is open on that the program x0ne becomes inherits: a
/// duplicate, which is not closed on exec as `file` is (dup(2)). The program then reaches
/// what x0ne checked through `/proc/self/fd/<n>`, and no path is looked up again.
pub fn inherited(file: &File) -> io::Result<i32> {
    match dup(file.as_raw_fd()) {
        fd if fd >= 0 => Ok(fd),
        _ => Err(io::Error::last_os_error()),
    }
}

/// Closes a descriptor of `inherited` that no program inherited.
pub fn not_inherited(fd: i32) {
    close(fd);
}

/// Whether the terminal of descriptor 0 has its echo off by `hidden_line`, and the c_lflag
/// to give it back: what `shown_again` reads, in a handler too.
static HIDDEN: AtomicBool = AtomicBool::new(false);
static SHOWN_LFLAG: AtomicU32 = AtomicU32::new(0);

/// Gives the terminal of descriptor 0 the c_lflag it had before `hidden_line`, once.
/// Async-signal-safe: atomics, tcgetattr and tcsetattr (POSIX lists both).
fn shown_again(when: i32) {
    if HIDDEN.swap(false, SeqCst) {
        let mut t = Termios::BLANK;
        // SAFETY: `t` is a termios that outlives both calls.
        unsafe {
            if tcgetattr(0, &mut t) == 0 {
                t.lflag = SHOWN_LFLAG.load(SeqCst);
                tcsetattr(0, when, &t);
            }
        }
    }
}

/// The handler of ENDING while x0ne waits for a hidden line: the terminal shows what is
/// typed again, then x0ne ends by `sig`, as its caller expects of that signal.
extern "C" fn on_signal_hidden(sig: i32) {
    shown_again(TCSANOW);
    // SAFETY: SIG_DFL is a disposition any of ENDING may take.
    unsafe { signal(sig, SIG_DFL) };
    // `sig` is blocked until the handler returns, then delivered.
    raise(sig);
}

/// Turns the echo of the terminal of descriptor 0 off, what was typed and not read dropped.
/// Marked hidden first, so that a signal of ENDING in between gives the echo back.
/// Async-signal-safe, as `shown_again`.
fn hide() -> io::Result<()> {
    HIDDEN.store(true, SeqCst);
    let mut t = Termios::BLANK;
    // SAFETY: `t` is a termios that outlives both calls.
    let set = unsafe {
        tcgetattr(0, &mut t) == 0 && {
            t.lflag = (t.lflag & !ECHO) | ECHONL;
            tcsetattr(0, TCSAFLUSH, &t) == 0
        }
    };
    if set {
        return Ok(());
    }
    let e = io::Error::last_os_error();
    HIDDEN.store(false, SeqCst);
    Err(e)
}

/// The question `hidden_line` waits on an answer to, for a handler to write it again.
static QUESTION: AtomicPtr<u8> = AtomicPtr::new(ptr::null_mut());
static QUESTION_LEN: AtomicUsize = AtomicUsize::new(0);

/// In a handler: hides what is typed and writes the question again.
fn ask_again() {
    if hide().is_ok() {
        // SAFETY: `hidden_line` handles a signal only while the question it was given, which
        // these two describe, is borrowed.
        unsafe { write(2, QUESTION.load(SeqCst), QUESTION_LEN.load(SeqCst)) };
    }
}

/// Runs `f` in a handler that returns, and leaves errno as the code it interrupted had it.
fn errno_kept(f: impl FnOnce()) {
    let errno = __errno_location();
    // SAFETY: errno's address is valid for as long as the thread is.
    let before = unsafe { *errno };
    f();
    // SAFETY: the same.
    unsafe { *errno = before };
}

/// The handler of SIGTSTP while x0ne waits for a hidden line: the terminal shows what is
/// typed again, then x0ne stops. Continued, or not stopped at all (the kernel stops no
/// process of an orphaned group), it hides and asks again, unless on_continue just did.
extern "C" fn on_stop(sig: i32) {
    errno_kept(|| {
        shown_again(TCSANOW);
        // SAFETY: SIG_DFL is a disposition SIGTSTP may take.
        unsafe { signal(sig, SIG_DFL) };
        raise(sig);
        // `sig` is blocked in its handler: x0ne stops here, once it no longer is.
        mask(SIG_UNBLOCK, &SigSet::of(&[sig]));
        // SAFETY: on_stop is an extern "C" fn(i32) that calls async-signal-safe functions
        // only.
        unsafe { signal(sig, on_stop as extern "C" fn(i32) as usize) };
        if !HIDDEN.load(SeqCst) {
            ask_again();
        }
    });
}

/// The handler of SIGCONT while x0ne waits for a hidden line. Whatever stopped x0ne, SIGSTOP
/// too, the shell may have put the echo back before it continued it.
extern "C" fn on_continue(_: i32) {
    errno_kept(ask_again);
}

/// Writes `question` on stderr, then reads one line from descriptor 0, a terminal, which
/// does not show it: the line without its line feed, or its first `max` + 2 bytes if it is
/// longer than `max`, which the caller tells by that length. The
/// echo is off before the question is written and back on before this returns, and when a
/// signal of ENDING ends x0ne in between (one its caller ignores stays ignored), or a stop
/// suspends it: continued, x0ne hides and asks again. What was typed ahead of the question,
/// or after the line, is dropped, never left for a shell.
/// An error if descriptor 0 is no terminal.
pub fn hidden_line(question: &str, max: usize) -> io::Result<Vec<u8>> {
    let mut t = Termios::BLANK;
    // SAFETY: `t` is a termios that outlives the call.
    if unsafe { tcgetattr(0, &mut t) } != 0 {
        return Err(io::Error::last_os_error());
    }
    SHOWN_LFLAG.store(t.lflag, SeqCst);
    QUESTION.store(question.as_ptr().cast_mut(), SeqCst);
    QUESTION_LEN.store(question.len(), SeqCst);
    // Blocked while the handlers and the terminal change: a signal finds both or neither.
    let callers = mask(SIG_BLOCK, &SigSet::of(&ASKING));
    let previous = ASKING.map(|sig| {
        let handler: extern "C" fn(i32) = match sig {
            SIGTSTP => on_stop,
            SIGCONT => on_continue,
            _ => on_signal_hidden,
        };
        // SAFETY: each handler is an extern "C" fn(i32) that calls async-signal-safe
        // functions only.
        let old = unsafe { signal(sig, handler as usize) };
        if old == SIG_IGN {
            // SAFETY: SIG_IGN is a disposition any of ASKING may take.
            unsafe { signal(sig, SIG_IGN) };
        }
        old
    });
    let hidden = hide();
    mask(SIG_SETMASK, &callers);
    let line = hidden.and_then(|()| {
        let _ = io::stderr().write_all(question.as_bytes());
        let mut line = Vec::new();
        io::stdin()
            .lock()
            .take(max as u64 + 2)
            .read_until(b'\n', &mut line)
            .map(|_| {
                if line.last() == Some(&b'\n') {
                    line.pop();
                }
                line
            })
    });
    let callers = mask(SIG_BLOCK, &SigSet::of(&ASKING));
    shown_again(TCSAFLUSH);
    for (sig, old) in ASKING.into_iter().zip(previous) {
        // SAFETY: `old` is the disposition signal() returned for `sig`.
        unsafe { signal(sig, old) };
    }
    mask(SIG_SETMASK, &callers);
    line
}
