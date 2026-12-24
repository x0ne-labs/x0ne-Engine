//! How long a thread of the tests has waited for a CPU, as the kernel counts
//! it: the second field of `/proc/<pid>/task/<tid>/schedstat`, the time the
//! thread spent runnable on a run queue, not running. On a host whose CPUs
//! are all taken a thread waits for one as long as the host makes it, which
//! the served code neither asks nor can shorten. A test that holds served
//! code to a bound on the host's clock takes that time out of what it
//! reads; what is left is the code's own: what it runs, and what it waits
//! for, a sleep among them.

use std::cell::Cell;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// A thread whose waits for a CPU any thread of the process can read.
#[derive(Debug, Clone)]
pub(crate) struct CpuWaits(Option<PathBuf>);

impl CpuWaits {
    /// The thread that calls this.
    pub(crate) fn of_this_thread() -> Self {
        // `/proc/thread-self` names the thread as `<pid>/task/<tid>`.
        let task = std::fs::read_link("/proc/thread-self").ok();
        Self(task.map(|task| PathBuf::from("/proc").join(task).join("schedstat")))
    }

    /// The counts read from `schedstat`, a file of that form: for the tests
    /// of a kernel that counts nothing.
    fn at(schedstat: PathBuf) -> Self {
        Self(Some(schedstat))
    }

    /// Whether the kernel counts the thread's time at all: where it does
    /// not, `schedstat` is missing or reads `0 0 0` (a thread that ran has
    /// run some time, in one slice at least).
    pub(crate) fn counts(&self) -> bool {
        let Some(Ok(stat)) = self.0.as_ref().map(std::fs::read_to_string) else {
            return false;
        };
        stat.split_whitespace()
            .any(|n| n.parse::<u64>().is_ok_and(|n| n > 0))
    }

    /// Its waits for a CPU so far. Zero where the kernel counts none (no
    /// `/proc`, or a kernel built without its scheduler statistics): a test
    /// then holds the host's clock whole, as it did before it took them
    /// out.
    pub(crate) fn so_far(&self) -> Duration {
        let Some(Ok(stat)) = self.0.as_ref().map(std::fs::read_to_string) else {
            return Duration::ZERO;
        };
        let waited = stat.split_whitespace().nth(1).and_then(|w| w.parse().ok());
        Duration::from_nanos(waited.unwrap_or(0))
    }
}

/// One reading of a thread's clock and of its waits for a CPU, at a bound
/// of a span of its time: its waits read before the clock and after it,
/// all three again while the two counts differ (three times at most). A
/// wait of the thread among the readings then falls before the clock or
/// after it, as both counts agree; three readings that never agree are
/// taken as they are, each bound using the count on its safe side
/// ([`Span`]). `T`: what is counted, one count or several read together.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reading<T = Duration> {
    /// The waits read before the clock.
    pub(crate) before: T,
    /// The clock.
    pub(crate) at: Instant,
    /// The waits read after it.
    pub(crate) after: T,
}

impl<T: PartialEq + Copy> Reading<T> {
    pub(crate) fn of(clock: impl Fn() -> Instant, waits: impl Fn() -> T) -> Self {
        let once = || {
            let before = waits();
            let at = clock();
            let after = waits();
            Self { before, at, after }
        };
        let mut read = once();
        for _ in 0..2 {
            if read.before == read.after {
                break;
            }
            read = once();
        }
        read
    }
}

/// What a span of a thread's work took of its own: on the host's clock,
/// less that thread's waits for a CPU within it.
///
/// Read so that no wait outside the span is taken out of it ([`Reading`]):
/// at its start the clock, then the waits; at its end the waits, then the
/// clock. A wait among two readings that did not agree then falls within
/// the span on the clock and is not taken out: it can make the span's own
/// time longer, never shorter (the second pass of the second audit of the
/// tests made to hold on a loaded host, finding 2: the clock was read
/// before the waits at the end, and a wait after the span was taken out of
/// it).
pub(crate) struct Span {
    from: Instant,
    waited: Duration,
}

impl Span {
    /// The span begins: `clock` reads the host's clock, `waits` the
    /// thread's waits for a CPU so far ([`CpuWaits::so_far`]).
    pub(crate) fn begins(clock: impl Fn() -> Instant, waits: impl Fn() -> Duration) -> Self {
        let read = Reading::of(clock, waits);
        Self {
            from: read.at,
            waited: read.after,
        }
    }

    /// The span ends: what it took of its own.
    pub(crate) fn own(
        &self,
        clock: impl Fn() -> Instant,
        waits: impl Fn() -> Duration,
    ) -> Duration {
        let read = Reading::of(clock, waits);
        let took = read.at.saturating_duration_since(self.from);
        took.saturating_sub(read.before.saturating_sub(self.waited))
    }
}

/// A host whose clock and count of waits for a CPU a test sets, for the
/// tests of how those are read: a reading changes nothing, except that a
/// wait the test arms comes right after the next reading, of either, as
/// when the thread is preempted between two readings.
pub(crate) struct FakeHost {
    origin: Instant,
    now: Cell<Duration>,
    waited: Cell<Duration>,
    armed: Cell<Option<Duration>>,
}

impl Default for FakeHost {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
            now: Cell::new(Duration::ZERO),
            waited: Cell::new(Duration::ZERO),
            armed: Cell::new(None),
        }
    }
}

impl FakeHost {
    /// Its clock.
    pub(crate) fn clock(&self) -> Instant {
        let at = self.origin + self.now.get();
        self.preempts();
        at
    }

    /// Its count of the thread's waits for a CPU.
    pub(crate) fn waits(&self) -> Duration {
        let waited = self.waited.get();
        self.preempts();
        waited
    }

    /// The thread's own time passes: its code runs, sleeps or blocks.
    pub(crate) fn runs(&self, took: Duration) {
        self.now.set(self.now.get() + took);
    }

    /// The thread waits `waits` for a CPU right after the next reading.
    pub(crate) fn preempted_after_next_reading(&self, waits: Duration) {
        self.armed.set(Some(waits));
    }

    fn preempts(&self) {
        if let Some(waits) = self.armed.take() {
            self.now.set(self.now.get() + waits);
            self.waited.set(self.waited.get() + waits);
        }
    }
}

/// The second audit of the tests made to hold on a loaded host, finding 2
/// of its second pass: what a span reads of its own is never less than
/// what its code took, wherever the thread is preempted between two
/// readings. A busy answer blocks its thread 150 ms; the thread is then
/// preempted 100 ms between the two readings that end the span: those
/// 100 ms are not within what the span read on the clock, or are and are
/// counted there; either way the span's own time is 150 ms at the least.
/// Likewise for a preemption between the two readings that begin it. A
/// failure is a block of 150 ms read as 50, under a tick: a busy answer
/// that holds its thread, let through.
#[test]
fn a_wait_between_two_readings_never_hides_what_a_span_took() {
    let block = Duration::from_millis(150);
    for at_its_start in [false, true] {
        let host = FakeHost::default();
        if at_its_start {
            host.preempted_after_next_reading(Duration::from_millis(100));
        }
        let span = Span::begins(|| host.clock(), || host.waits());
        host.runs(block);
        if !at_its_start {
            host.preempted_after_next_reading(Duration::from_millis(100));
        }
        let own = span.own(|| host.clock(), || host.waits());
        assert!(
            own >= block,
            "a block of {block:?} read as {own:?} (preempted at its start: {at_its_start})"
        );
        // Read again until its counts agree, the preemption falls on one
        // side of the reading's instant: what the span took, exactly.
        assert_eq!(own, block, "preempted at its start: {at_its_start}");
    }
}

/// A kernel that counts no wait for a CPU (`schedstat` reads `0 0 0`, as
/// the kernel writes it then): the tests that take the count out hold the
/// host's clock whole, as documented ([`CpuWaits::so_far`]), and the test
/// above says so and does not hold the counts to waits they cannot show. A
/// failure is that test failing on such a kernel, on a quiet host.
#[cfg(target_os = "linux")]
#[test]
fn a_kernel_that_counts_nothing_is_said_and_not_held() {
    let dir = tempfile::tempdir().unwrap();
    let stat = dir.path().join("schedstat");
    std::fs::write(&stat, "0 0 0\n").unwrap();
    let of = move || CpuWaits::at(stat.clone());
    let held = holds_waits_for_a_cpu_and_no_sleep(of, Duration::ZERO);
    assert!(!held, "a kernel that counts nothing held to its counts");
}

/// The test above, its threads' counts read by `of`, called on each
/// thread, the second thread started `apart` after the first: whether the
/// counts were held to the waits.
#[cfg(target_os = "linux")]
fn holds_waits_for_a_cpu_and_no_sleep(
    of: impl Fn() -> CpuWaits + Clone + Send + 'static,
    apart: Duration,
) -> bool {
    let me = of();
    if !me.counts() {
        eprintln!(
            "cpu_waits: the kernel counts no time of this thread: the timing tests hold the \
             host's clock whole, and the counts are not checked here"
        );
        return false;
    }
    let (from, before) = (Instant::now(), me.so_far());
    let sleep = Duration::from_millis(100);
    std::thread::sleep(sleep);
    // Woken, the thread may wait for a CPU, never longer than the time it
    // did not sleep.
    let (waited, awake) = (
        me.so_far().saturating_sub(before),
        from.elapsed().saturating_sub(sleep),
    );
    assert!(
        waited <= awake + Duration::from_millis(5),
        "a sleep of {sleep:?} counted: {waited:?} waited, {awake:?} awake"
    );
    // Two threads that never sleep, held to one CPU: each waits for it
    // about half the time.
    let one_cpu = |cpu| {
        // SAFETY: a zeroed cpu_set_t is the empty set; CPU_SET writes within
        // it; sched_setaffinity reads it, for this thread (0).
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(cpu, &mut set);
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        }
    };
    // SAFETY: sched_getcpu takes nothing and returns this thread's CPU.
    let cpu = usize::try_from(unsafe { libc::sched_getcpu() }).unwrap_or(0);
    let spin = |me: &CpuWaits| {
        let (from, waited) = (Instant::now(), me.so_far());
        while from.elapsed() < Duration::from_millis(300) {
            std::hint::spin_loop();
        }
        me.so_far().saturating_sub(waited)
    };
    // Both begin their 300 ms together, however apart they were started.
    let together = std::sync::Arc::new(std::sync::Barrier::new(2));
    let (theirs_of, other_together) = (of.clone(), together.clone());
    let other = std::thread::spawn(move || {
        std::thread::sleep(apart);
        let pinned = one_cpu(cpu);
        other_together.wait();
        pinned.then(|| spin(&theirs_of()))
    });
    let pinned = one_cpu(cpu);
    together.wait();
    let mine = pinned.then(|| spin(&me));
    let theirs = other.join().unwrap();
    if let (Some(mine), Some(theirs)) = (mine, theirs) {
        assert!(
            mine + theirs >= Duration::from_millis(100),
            "two threads on one CPU for 300 ms waited {mine:?} and {theirs:?}: a wait for a \
             CPU not counted"
        );
    }
    true
}

/// The tests on the host's clock run alone, in every build that skips them,
/// as far as the tree shows it ([`crate::timing_partition`]): the inventory,
/// ci/host-clock-tests.txt, is the tests of the modules `host_clock` of the
/// workspace, both ways; each step of `make ci` that skips them (`test`,
/// `test-all`, `test-release`) reads its output through the checker and is
/// followed, after the lanes, by a step of `ALONE` that runs its own command
/// for them, one at a time, through the checker; each step of the GitHub
/// workflow that skips them runs under the checker and is followed in its job
/// by its own command for them, under the checker. The checker,
/// ci/host-clock-ran.py, proves the rest in each run: there, each test of the
/// inventory ran once and passed, or none ran. A failure is an inventory the
/// modules do not match, or a step that skips them with no such step after it,
/// or one whose output no checker reads; the guard's own cases are in
/// `timing_partition`.
#[test]
fn the_tests_on_the_host_clock_run_alone_in_their_own_step() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the workspace's root");
    let errors = crate::timing_partition::errors(root);
    assert!(
        errors.is_empty(),
        "the tests on the host's clock do not run alone:\n{}",
        errors.join("\n")
    );
}

/// The tests of this module held on the host's clock: `make ci` runs them
/// alone, in its steps of `ALONE` (ci/host-clock-tests.txt).
#[cfg(target_os = "linux")]
mod host_clock {
    use super::*;

    /// The count moves as the thread waits for a CPU, and only then: a thread
    /// that sleeps adds nothing to it, one that cannot get a CPU adds the time
    /// it waits. A failure is a count that holds a sleep, which would hide a
    /// served thread that sleeps, or a count that misses a wait for a CPU,
    /// which would hold a loaded host's waits against the code. A kernel that
    /// counts nothing is said, not failed
    /// ([`a_kernel_that_counts_nothing_is_said_and_not_held`]).
    #[cfg(target_os = "linux")]
    #[test]
    fn a_thread_s_count_holds_its_waits_for_a_cpu_and_no_sleep() {
        holds_waits_for_a_cpu_and_no_sleep(CpuWaits::of_this_thread, Duration::ZERO);
    }

    /// The test above, its second thread started 400 ms after the first, past
    /// the first one's 300 ms on the CPU they share: the two are held to the
    /// time they share it all the same, as they begin their 300 ms together.
    /// A failure is two threads measured one after the other, each alone on
    /// the CPU, and correct counts failed (the third pass of the second audit
    /// of the tests made to hold on a loaded host, its low finding).
    #[cfg(target_os = "linux")]
    #[test]
    fn two_threads_started_apart_share_their_cpu_all_the_same() {
        let apart = Duration::from_millis(400);
        holds_waits_for_a_cpu_and_no_sleep(CpuWaits::of_this_thread, apart);
    }
}
